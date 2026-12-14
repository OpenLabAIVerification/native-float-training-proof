//! Device masked 3-operand round (`sumcheck3_resident_dev_masked_d`) against 2 separate-author
//! references: MREF2 `mref2_kat_msc_v2.txt` class `hadamard_d3` (sha256 7906fd37...) and RCOPY
//! `c2p_kat_formB_d3r4_honest_v1.txt` (sha256 73d471c6...). Lane MSCDEV, P-CLAIM-78. DEV check.
//! The blake2b of the toy transcript is copied from `zkml-reduction/tests/msc_kat.rs`
//! (MSCKAT-owned); the texts of the 2 references are read here, no reference code runs.
//! A missing dir, file or sha, or 0 checks, is a FAIL. `KAT_CH` (test builds) injects the
//! challenges, so the production round loop is what runs.
//! Run: MSC_KAT_DIR=<MREF2/kat> RCOPY_KAT_DIR=<kat_formB_d3r4> cargo test --ignored msc_dev_kat::
use super::*;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use zkml_reduction::fasr_next::field::B;
use zkml_reduction::skel::msc_prove::{block_cells, degree_table_groups, eff_from_block_d, mask_counter, mask_value_in, MaskGroup, MaskedSc};

const P: u64 = 0xFFFF_FFFF_0000_0001;

// ---- blake2b, RFC 7693: copied from zkml-reduction/tests/msc_kat.rs ----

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

fn sha_hex(b: &[u8]) -> String {
    hex(Sha256::digest(b).as_slice())
}

fn ext3(c: [u64; 3]) -> Ext {
    ext_of_u64s(&c)
}

fn ebytes(e: &Ext) -> Vec<u8> {
    ext_u64s(e).iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn ehex(e: &Ext) -> String {
    let c = ext_u64s(e);
    format!("({:016x},{:016x},{:016x})", c[0], c[1], c[2])
}

/// 3 coordinates of 16 hex digits (RCOPY) or `(a,b,c)` (MREF2).
fn parse_ext(s: &str) -> Ext {
    let t: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    assert_eq!(t.len(), 48, "ext text {s}: FAIL");
    ext3(core::array::from_fn(|i| u64::from_str_radix(&t[16 * i..16 * i + 16], 16).unwrap()))
}

struct Toy {
    frames: Vec<u8>,
    events: Vec<String>,
}

impl Toy {
    fn absorb(&mut self, tag: &str, payload: &[u8]) {
        self.frames.push(0xA5);
        self.frames.push(tag.len() as u8);
        self.frames.extend_from_slice(tag.as_bytes());
        self.frames.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        self.frames.extend_from_slice(payload);
        self.events.push(format!("a5:{tag}"));
    }
    fn absorb_e(&mut self, tag: &str, vals: &[Ext]) {
        let p: Vec<u8> = vals.iter().flat_map(ebytes).collect();
        self.absorb(tag, &p);
    }
    fn squeeze(&mut self, tag: &str) -> Ext {
        self.frames.push(0x5A);
        self.frames.push(tag.len() as u8);
        self.frames.extend_from_slice(tag.as_bytes());
        self.frames.extend_from_slice(&0u64.to_le_bytes());
        self.events.push(format!("5a:{tag}"));
        let mut m = b"mref2.toy.fs".to_vec();
        m.extend_from_slice(&self.frames);
        let d = blake2b(&m, 24);
        let w = |i: usize| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()) % P;
        ext3([w(0), w(1), w(2)])
    }
}

struct ChGuard;
impl Drop for ChGuard {
    fn drop(&mut self) {
        KAT_CH.with(|c| *c.borrow_mut() = None);
    }
}

#[derive(Default)]
struct Res {
    checks: usize,
    fails: Vec<String>,
    /// round values or hashes compared byte-equal against the reference
    equal: usize,
    /// round lengths compared
    lens: usize,
    /// device round lengths of the last mm run
    rlen: Vec<usize>,
}

impl Res {
    fn chk(&mut self, ok: bool, what: impl FnOnce() -> String) {
        self.checks += 1;
        if !ok {
            self.fails.push(what());
        }
    }
}

/// The production device round, with the reference's eps and challenges.
fn run_device(
    eq: &[Ext],
    a: &[Ext],
    b: &[Ext],
    effs: Vec<Vec<Ext>>,
    mut pre: Box<dyn FnMut(Ext) -> Ext>,
    mut chal: Box<dyn FnMut(usize, &[Ext]) -> Ext>,
) -> MaskedRunD {
    let len = eq.len();
    let (er, ar, br) = (register_ext(eq).expect("eq"), register_ext(a).expect("a"), register_ext(b).expect("b"));
    let _g = ChGuard;
    KAT_CH.with(|c| *c.borrow_mut() = Some(Box::new(move |j: usize, w: &[Ext]| chal(j, w))));
    let mut t = crate::transcript::Transcript::new(b"msc-dev-kat");
    sumcheck3_resident_dev_masked_d(&er, &ar, &br, len, &mut t, effs, Sc3Open { a: true, b: true }, &mut |_t, m| pre(m))
        .unwrap_or_else(|e| panic!("device 3-operand masked round refused: {e}"))
}

fn kat_file(var: &str, name: &str, sha_prefix: &str) -> String {
    let dir = match std::env::var(var) {
        Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
        _ => panic!("{var} is not set: FAIL (no skip, R-295)"),
    };
    let raw = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("cannot read {name}: {e}: FAIL"));
    let sha = sha_hex(&raw);
    assert!(sha.starts_with(sha_prefix), "{name}: sha256 {sha} does not start with {sha_prefix}: FAIL");
    String::from_utf8(raw).expect("utf8")
}

fn kv(l: &str) -> BTreeMap<&str, &str> {
    l.split_whitespace().filter_map(|t| t.split_once('=')).collect()
}

fn usizes(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

fn tab(s: u64, n: usize) -> Vec<u64> {
    (0..n as u64).map(|i| (s * 2_654_435_761 + i * 7919 + 13) % 1_000_003).collect()
}

fn embed(t: &[u64]) -> Vec<Ext> {
    t.iter().map(|&x| ext3([x, 0, 0])).collect()
}

// ------------------------------------------------------------ MREF2 hadamard_d3

fn mref2(eps_plus_one: bool) -> Res {
    let txt = kat_file("MSC_KAT_DIR", "mref2_kat_msc_v2.txt", "7906fd37");
    let mut it = txt.lines().skip_while(|l| !l.starts_with("CLASS hadamard_d3"));
    let head = it.next().expect("hadamard_d3 class: FAIL").to_string();
    let block: Vec<&str> = it.take_while(|l| !l.starts_with("CLASS")).collect();
    let field = |key: &str| -> String {
        block.iter().find_map(|l| l.strip_prefix(key).map(|r| r.trim().to_string())).unwrap_or_else(|| panic!("no {key} line: FAIL"))
    };
    let h = kv(&head);
    let (k, m) = (h["k"].parse::<usize>().unwrap(), h["m"].parse::<usize>().unwrap());
    let dprime = usizes(h["dprime"]);
    let rounds: Vec<(usize, usize, String)> = block
        .iter()
        .filter(|l| l.starts_with("ROUND "))
        .map(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            (t[1].parse().unwrap(), kv(l)["n"].parse().unwrap(), t[t.len() - 1].to_string())
        })
        .collect();
    let root6: Vec<u8> = {
        let s = field("ROOT6 ");
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    };
    let (kat_mu, kat_mut, kat_events) = (field("MU "), field("MU_T "), field("EVENTS "));
    let mut r = Res::default();
    assert_eq!((k, m, rounds.len()), (3, 3, 3), "hadamard_d3 shape: FAIL");
    r.chk(degree_table_groups(3, k, &[MaskGroup::Atom, MaskGroup::Atom]) == Ok(dprime.clone()), || "degree table != KAT dprime".into());
    // D7 counters (own enumeration) and the mask words
    let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
    let mut next = 0u64;
    let mut effs: Vec<Vec<Ext>> = Vec::new();
    for (j, &dj) in dprime.iter().enumerate() {
        let mut ej = Vec::new();
        for e in 0..=dj {
            let mut w3 = [0u64; 3];
            for (t, w) in w3.iter_mut().enumerate() {
                let want = next;
                next += 1;
                r.chk(mask_counter(&dprime, j, e, t) == Ok(want), || format!("D7 counter ({j},{e},{t}) != {want}"));
                *w = mask_value_in(&seed, 0, 5, want);
            }
            ej.push(ext3(w3));
        }
        effs.push(ej);
    }
    r.chk(next == 3 * dprime.iter().map(|&d| d as u64 + 1).sum::<u64>(), || "counter total".into());
    r.chk(dprime.iter().all(|&d| block_cells(d) == Ok(if d <= 3 { 16 } else { 32 })), || "D13 block cells".into());
    let n = 1usize << k;
    let (eq, a, b) = (embed(&tab(1, n)), embed(&tab(2, n)), embed(&tab(3, n)));
    let toy = Rc::new(RefCell::new(Toy { frames: Vec::new(), events: Vec::new() }));
    let (t1, t2) = (toy.clone(), toy.clone());
    let pre = Box::new(move |mu_t: Ext| {
        let mut t = t1.borrow_mut();
        t.absorb("msc/root6", &root6);
        t.absorb_e("msc/mu_t", &[mu_t]);
        let e = t.squeeze("msc/eps");
        if eps_plus_one {
            e + Ext::from(1u64)
        } else {
            e
        }
    });
    let chal = Box::new(move |_j: usize, w: &[Ext]| {
        let mut t = t2.borrow_mut();
        t.absorb_e("sc/round", w);
        t.squeeze("sc/round")
    });
    let dev = run_device(&eq, &a, &b, effs, pre, chal);
    r.chk(dev.degs == dprime, || format!("device degree table {:?} != KAT {:?}", dev.degs, dprime));
    r.chk(ehex(&dev.mu) == kat_mu, || format!("MU {} != KAT {kat_mu}", ehex(&dev.mu)));
    r.chk(ehex(&dev.mu_t) == kat_mut, || format!("MU_T {} != KAT {kat_mut}", ehex(&dev.mu_t)));
    for (j, (kj, kn, kh)) in rounds.iter().enumerate() {
        let w = &dev.rounds[j];
        r.lens += 1;
        r.chk(*kj == j && *kn == w.len(), || format!("round {j}: device n={} != KAT n={kn}", w.len()));
        let bytes: Vec<u8> = w.iter().flat_map(ebytes).collect();
        let hh = sha_hex(&bytes);
        r.chk(hh == *kh, || format!("round {j}: device hash {hh} != KAT {kh}"));
        if hh == *kh {
            r.equal += 1;
        }
    }
    let ev = toy.borrow().events.join(",");
    r.chk(ev == kat_events, || format!("events {ev} != KAT {kat_events}"));
    r
}

// ------------------------------------------------------------ RCOPY formB_d3r4

fn splitmix_canon(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    z % P
}

fn find_line<'a>(lines: &[&'a str], p: &str) -> &'a str {
    lines.iter().copied().find(|l| l.starts_with(p)).unwrap_or_else(|| panic!("no {p} line: FAIL"))
}

fn rcopy(eps_plus_one: bool, drop_atoms: bool) -> Res {
    rcopy_ctl(eps_plus_one, drop_atoms, None, false)
}

/// `only`: drop 1 atom (0 = m0 on t 3, 1 = m1 on t 2); `plant`: add 1 to limb 0 of a KAT round value.
fn rcopy_ctl(eps_plus_one: bool, drop_atoms: bool, only: Option<usize>, plant: bool) -> Res {
    let txt = kat_file("RCOPY_KAT_DIR", "c2p_kat_formB_d3r4_honest_v1.txt", "73d471c6");
    let lines: Vec<&str> = txt.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
    let line = |p: &str| find_line(&lines, p);
    let unit = kv(line("UNIT "));
    let k: usize = unit["k"].parse().unwrap();
    assert_eq!(unit["form"], "b");
    let offs: Vec<u64> = unit["fac"].split(',').filter_map(|f| f.strip_prefix("atom@")).map(|o| o.parse().unwrap()).collect();
    assert_eq!(offs.len(), 2, "two atom data tables: FAIL");
    let wire = kv(line("WIRE "));
    let (kat_mu, kat_mut, eps) = (parse_ext(wire["mu"]), parse_ext(wire["mut"]), parse_ext(wire["eps"]));
    let rounds_l = kv(line("ROUNDS "));
    let (dprime, sent) = (usizes(rounds_l["dprime"]), usizes(rounds_l["sent"]));
    let kinds: Vec<&str> = rounds_l["kinds"].split(',').collect();
    let mut gs: Vec<Ext> = vec![Ext::zero(); k];
    let mut vals: Vec<Vec<Ext>> = vec![Vec::new(); k];
    for l in lines.iter().filter(|l| l.starts_with("RND ")) {
        let m = kv(l);
        let j: usize = m["j"].parse().unwrap();
        gs[j] = parse_ext(m["g"]);
        vals[j] = m["vals"].split(',').map(parse_ext).collect();
    }
    let mut cells: BTreeMap<u64, u64> = BTreeMap::new();
    let mut mask_base = u64::MAX;
    let mut sc_off: Option<u64> = None;
    for l in lines.iter().filter(|l| l.starts_with("CELLS ")) {
        let m = kv(l);
        let (off, n): (u64, usize) = (m["off"].parse().unwrap(), m["n"].parse().unwrap());
        let v: Vec<u64> = m["v"].split(',').map(|x| u64::from_str_radix(x, 16).unwrap()).collect();
        assert_eq!(v.len(), n, "CELLS length: FAIL");
        for (i, &x) in v.iter().enumerate() {
            cells.insert(off + i as u64, x);
        }
        if off >= 1 << 30 && n != 8 {
            mask_base = mask_base.min(off);
        }
        if off >= 1 << 30 && n == 8 {
            sc_off = Some(off);
        }
    }
    let mut r = Res::default();
    assert_eq!((k, dprime.len(), sent.len()), (4, 4, 4), "formB_d3r4 shape: FAIL");
    assert_ne!(mask_base, u64::MAX, "no mask cells: FAIL");
    r.chk(degree_table_groups(3, k, &[MaskGroup::Atom, MaskGroup::Atom]) == Ok(dprime.clone()), || "degree table != KAT dprime".into());
    for (j, &d) in dprime.iter().enumerate() {
        let want = if kinds[j] == "B16" { 16 } else { 32 };
        r.chk(block_cells(d) == Ok(want), || format!("D13 block kind {} for d' {d}", kinds[j]));
    }
    // effective coefficients from the KAT cells: the project reader and an own mapping
    let mut effs: Vec<Vec<Ext>> = Vec::new();
    for (j, &d) in dprime.iter().enumerate() {
        let off = mask_base + 32 * j as u64;
        let n = if d <= 3 { 16 } else { 32 };
        let blk: Vec<B> = (0..n as u64)
            .map(|c| B::from(*cells.get(&(off + c)).unwrap_or_else(|| panic!("no cell {} of block {j}: FAIL", off + c))))
            .collect();
        let stride = if d <= 3 { 4u64 } else { 8u64 };
        let own: Vec<Ext> = (0..=d as u64).map(|e| ext3(core::array::from_fn(|t| cells[&(off + e + stride * t as u64)]))).collect();
        let proj = eff_from_block_d::<Ext>(d, &blk);
        r.chk(proj.as_ref() == Ok(&own), || format!("block {j}: eff_from_block_d != own mapping"));
        effs.push(own);
    }
    // tables: 2 atoms from the KAT cells, the clear table from the generator's splitmix stream
    let n = 1usize << k;
    let at = |o: u64| -> Vec<u64> { (0..n as u64).map(|x| cells[&(o + x)]).collect() };
    let (ta, tb) = (at(offs[0]), at(offs[1]));
    let mut st = 0x5EED_0002u64;
    let draws: Vec<u64> = (0..3 * n).map(|_| splitmix_canon(&mut st)).collect();
    r.chk(draws[..n] == ta[..] && draws[n..2 * n] == tb[..], || "splitmix stream does not reproduce the atom tables".into());
    let clear = draws[2 * n..].to_vec();
    let host_mu_t = MaskedSc::<Ext>::mu_t_d(&effs);
    r.chk(host_mu_t == kat_mut, || "host mu_t_d(effs from cells) != WIRE mut".into());
    let eps_used = if eps_plus_one { eps + Ext::from(1u64) } else { eps };
    let gs2 = gs.clone();
    // atom scalars m0, m1: the 8-cell scalar group (3 words + pad per atom); atom a on t = 3, b on t = 2
    let sc_off = sc_off.expect("no atom scalar group: FAIL");
    let mm = |q: u64| ext3(core::array::from_fn(|t| cells[&(sc_off + 4 * q + t as u64)]));
    let (m0, m1) = (mm(0), mm(1));
    r.chk(m0 != Ext::zero() && m1 != Ext::zero(), || "KAT atom scalar is zero: FAIL".into());
    let z = Ext::zero();
    let (z0, z1) = (drop_atoms || only == Some(0), drop_atoms || only == Some(1));
    // operand map as the production caller reduce.rs:2419-2420 builds it: m0 on t = k-1, m1 on t = k-2
    let atoms = vec![MscAtom { t: 3, op: 1, m: if z0 { z } else { m0 } }, MscAtom { t: 2, op: 2, m: if z1 { z } else { m1 } }];
    r.chk(atoms[0].t as usize == k - 1 && atoms[1].t as usize == k - 2 && atoms[0].op + 1 == atoms[1].op, || "atom operand map != reduce.rs:2419-2420 / mm_masked.rs:137-138 order".into());
    set_msc_atoms(atoms);
    let dev = run_device(&embed(&clear), &embed(&ta), &embed(&tb), effs, Box::new(move |_| eps_used), Box::new(move |j, _| gs2[j]));
    r.chk(dev.degs == dprime, || format!("device degree table {:?} != KAT {:?}", dev.degs, dprime));
    clear_msc_atoms();
    r.chk(dev.mu == kat_mu, || format!("MU {} != KAT {}", ehex(&dev.mu), ehex(&kat_mu)));
    r.chk(dev.mu_t == kat_mut, || format!("MU_T {} != KAT {}", ehex(&dev.mu_t), ehex(&kat_mut)));
    for j in 0..k {
        r.lens += 1;
        r.chk(dev.rounds[j].len() == sent[j], || format!("round {j}: device n={} != KAT sent {}", dev.rounds[j].len(), sent[j]));
        // Every round compares by value: the device rounds carry the atom term m kappa(x_t).
        let mut want = vals[j].clone();
        if plant && j == 1 {
            want[0] = want[0] + Ext::from(1u64);
        }
        r.chk(dev.rounds[j] == want, || format!("round {j}: device values != KAT vals"));
        if dev.rounds[j] == want {
            r.equal += 1;
        }
    }
    r
}

fn report(tag: &str, r: &Res) {
    eprintln!("{tag} checks={} round_values_or_hashes_equal={} round_lengths={} fails={}", r.checks, r.equal, r.lens, r.fails.len());
    for f in &r.fails {
        eprintln!("{tag}_FAIL {f}");
    }
}

#[test]
#[ignore = "device gate: needs a GPU and the KAT dirs; run with --ignored on a box"]
fn msc3_device_equals_mref2_hadamard_d3() {
    let r = mref2(false);
    report("MSC3_KAT_MREF2", &r);
    assert!(r.checks > 0 && r.lens == 3, "0 checks or rounds: FAIL");
    assert!(r.fails.is_empty(), "{} mismatches (first: {})", r.fails.len(), r.fails[0]);
    assert_eq!(r.equal, 3, "round hashes");
    // control: eps + 1 must break every round hash
    let c = mref2(true);
    report("MSC3_KAT_MREF2_CTL_eps_plus_one", &c);
    assert!(c.fails.len() >= 3 && c.equal == 0, "control did not fail: {} fails, {} equal", c.fails.len(), c.equal);
}

#[test]
#[ignore = "device gate: needs a GPU and the KAT dirs; run with --ignored on a box"]
fn msc3_device_equals_rcopy_formb_d3r4() {
    let r = rcopy(false, false);
    report("MSC3_KAT_RCOPY", &r);
    assert!(r.checks > 0 && r.lens == 4, "0 checks or rounds: FAIL");
    assert!(r.fails.is_empty(), "{} mismatches (first: {})", r.fails.len(), r.fails[0]);
    assert_eq!(r.equal, 4, "round values of every round");
    let c = rcopy(true, false);
    report("MSC3_KAT_RCOPY_CTL_eps_plus_one", &c);
    assert!(c.fails.len() >= 2 && c.equal == 0, "control did not fail: {} fails, {} equal", c.fails.len(), c.equal);
    // control: atoms dropped (m = 0) must fail rounds 2 and 3 by value and keep rounds 0 and 1
    let d = rcopy(false, true);
    report("MSC3_KAT_RCOPY_CTL_atoms_dropped", &d);
    assert!(d.equal == 2 && d.fails.len() == 2 && d.fails[0].starts_with("round 2:") && d.fails[1].starts_with("round 3:"), "atom-drop control: {} equal, fails {:?} (want rounds 2 and 3 only)", d.equal, d.fails);
}

#[test]
#[ignore = "device gate: needs a GPU and the KAT dirs; run with --ignored on a box"]
fn msc3_rcopy_one_atom_and_one_limb_controls() {
    // Production frame: set_msc_atoms as reduce.rs:2419-2420 (m0 t=k-1 op1, m1 t=k-2 op2), run_device as
    // msc_dev_kat.rs run_device; matmul order mm_masked.rs:91-92,137-138.
    // KREAD12 Y3: each control must fail exactly the rounds it touches and keep the others.
    let h = rcopy_ctl(false, false, None, false);
    assert!(h.checks > 0 && h.fails.is_empty() && h.equal == 4, "honest arm: {:?}", h.fails);
    let a = rcopy_ctl(false, false, Some(0), false);
    report("MSC3_KAT_RCOPY_CTL_m0_only", &a);
    assert!(a.fails.len() == 1 && a.fails[0].starts_with("round 3:") && a.equal == 3, "m0-only mutant: {} equal, {:?}", a.equal, a.fails);
    let b = rcopy_ctl(false, false, Some(1), false);
    report("MSC3_KAT_RCOPY_CTL_m1_only", &b);
    // m1 sits on t = k-2: its term is in round 2 and, as a bound factor, in round 3 (printed fails of the run).
    assert!(b.fails.len() == 2 && b.fails[0].starts_with("round 2:") && b.fails[1].starts_with("round 3:") && b.equal == 2, "m1-only mutant: {} equal, {:?}", b.equal, b.fails);
    let l = rcopy_ctl(false, false, None, true);
    report("MSC3_KAT_RCOPY_CTL_one_limb_round1", &l);
    assert!(l.fails.len() == 1 && l.fails[0].starts_with("round 1:") && l.equal == 3, "1-limb plant: {} equal, {:?}", l.equal, l.fails);
}

// ------------------------------------------------------------ MREF3 Z-L7 atom term
/// Gate (b) of M-X146: the device rounds with the atom term against the MREF3 text. m_g, EPS and
/// CHAL are read from the KAT, never recomputed. Form B drops p(1) from the wire. Returns
/// (classes run, classes skipped by name, checks, rounds equal, fails).
fn mref3(eps_plus_one: bool) -> (usize, Vec<String>, Res) {
    mref3_mode(eps_plus_one, false)
}

/// `drop_atoms` runs the device with every atom scalar forced to 0 (the atom-drop control).
fn mref3_mode(eps_plus_one: bool, drop_atoms: bool) -> (usize, Vec<String>, Res) {
    let txt = kat_file("MREF3_KAT_DIR", "mref3_kat_msc_zl7_v1.txt", "563a9be5");
    let all: Vec<&str> = txt.lines().collect();
    let starts: Vec<usize> = (0..all.len()).filter(|&i| all[i].starts_with("CLASS ")).collect();
    let mut r = Res::default();
    let (mut ran, mut skipped) = (0usize, Vec::new());
    for (ci, &s) in starts.iter().enumerate() {
        let e = starts.get(ci + 1).copied().unwrap_or(all.len());
        // the CTL lines belong to the control of the KAT itself, not to the honest class
        let block: Vec<&str> = all[s + 1..e].iter().copied().filter(|l| !l.starts_with("CTL ") && !l.starts_with("CONTROL")).collect();
        let h = kv(all[s]);
        let name = all[s].split_whitespace().nth(1).unwrap().to_string();
        if h["form"] != "B" {
            skipped.push(format!("{name}: form {} has no device wire form yet (named skip)", h["form"]));
            continue;
        }
        let (k, m, natoms) = (h["k"].parse::<usize>().unwrap(), h["m"].parse::<usize>().unwrap(), h["natoms"].parse::<usize>().unwrap());
        let dprime = usizes(h["dprime"]);
        let seed: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&h["seed"][2 * i..2 * i + 2], 16).unwrap()).collect();
        let seed: [u8; 32] = seed.try_into().unwrap();
        let field = |key: &str| -> String { block.iter().find_map(|l| l.strip_prefix(key).map(|x| x.trim().to_string())).unwrap_or_else(|| panic!("{name}: no {key} line: FAIL")) };
        let exts = |s: &str| -> Vec<Ext> { s.split("),(").map(parse_ext).collect() };
        let atoms: Vec<(u32, u32, Ext)> = block
            .iter()
            .filter(|l| l.starts_with("ATOM "))
            .map(|l| {
                let a = kv(l);
                (a["t"].parse().unwrap(), a["table"].parse().unwrap(), parse_ext(a["m"].split_once(')').unwrap().0))
            })
            .collect();
        r.chk(atoms.len() == natoms, || format!("{name}: ATOM lines {} != natoms {natoms}", atoms.len()));
        let (kat_eps, chal, sigma, sr, fin0) = (parse_ext(&field("EPS ")), exts(&field("CHAL ")), parse_ext(&field("SIGMA ")), parse_ext(&field("SR ")), parse_ext(&field("FINAL0 ")));
        let kat_mu = field("MU ");
        let polys: Vec<Vec<Ext>> = block.iter().filter(|l| l.starts_with("POLY ")).map(|l| exts(l.rsplit_once(' ').unwrap().1)).collect();
        r.chk(polys.len() == k && chal.len() == k, || format!("{name}: POLY/CHAL count"));
        let mut next = 0u64;
        let mut effs: Vec<Vec<Ext>> = Vec::new();
        for &dj in dprime.iter() {
            let mut ej = Vec::new();
            for _ in 0..=dj {
                let w3: [u64; 3] = core::array::from_fn(|_| {
                    next += 1;
                    mask_value_in(&seed, 0, 5, next - 1)
                });
                ej.push(ext3(w3));
            }
            effs.push(ej);
        }
        let n = 1usize << k;
        let arm = if m == 3 { 3 } else if natoms == 2 { 4 } else { 2 };
        let nops = if arm == 3 { 3 } else { 2 };
        let regs: Vec<GpuMatrix> = (0..nops).map(|i| register_ext(&embed(&tab(1 + i as u64, n))).expect("reg")).collect();
        set_msc_atoms(atoms.iter().map(|&(t, op, m)| MscAtom { t, op, m: if drop_atoms { Ext::zero() } else { m } }).collect());
        let _g = ChGuard;
        let ch = chal.clone();
        KAT_CH.with(|c| *c.borrow_mut() = Some(Box::new(move |j: usize, _w: &[Ext]| ch[j])));
        let mut tp = crate::transcript::Transcript::new(b"msc-dev-kat3");
        let mut pre = move |_t: &mut crate::transcript::Transcript, _mu_t: Ext| if eps_plus_one { kat_eps + Ext::from(1u64) } else { kat_eps };
        let dev = match arm {
            2 => sumcheck_resident_dev_masked_d(&regs[0], &regs[1], n, &mut tp, effs, &mut pre),
            4 => sumcheck_resident_dev_masked_open_d(&regs[0], &regs[1], n, &mut tp, effs, &mut pre),
            _ => sumcheck3_resident_dev_masked_d(&regs[0], &regs[1], &regs[2], n, &mut tp, effs, Sc3Open { a: true, b: true }, &mut pre),
        };
        clear_msc_atoms();
        let dev = dev.unwrap_or_else(|e| panic!("{name}: device refused: {e}"));
        r.chk(dev.degs == dprime, || format!("{name}: degree table {:?} != KAT {dprime:?}", dev.degs));
        r.chk(ehex(&dev.mu).starts_with(&kat_mu[..kat_mu.len().min(19)]), || format!("{name}: MU {} != KAT {kat_mu}", ehex(&dev.mu)));
        for j in 0..k.min(polys.len()) {
            let want: Vec<Ext> = core::iter::once(polys[j][0]).chain(polys[j][2..].iter().copied()).collect();
            r.lens += 1;
            r.chk(dev.rounds[j].len() == want.len(), || format!("{name}: round {j} n={} != {}", dev.rounds[j].len(), want.len()));
            let eq = dev.rounds[j] == want;
            r.chk(eq, || format!("{name}: round {j} wire != KAT POLY"));
            if eq {
                r.equal += 1;
            }
        }
        r.chk(dev.v == sigma && sigma == sr, || format!("{name}: sigma {} != KAT SIGMA/SR", ehex(&dev.v)));
        r.chk(dev.f_final == fin0, || format!("{name}: f final != KAT FINAL0"));
        ran += 1;
    }
    (ran, skipped, r)
}

#[test]
#[ignore = "device gate: needs a GPU and the KAT dir; run with --ignored on a box"]
fn msc_atom_device_equals_mref3_zl7() {
    let (ran, skipped, r) = mref3(false);
    for s in &skipped {
        eprintln!("MSC_KAT_MREF3_SKIP {s}");
    }
    report("MSC_KAT_MREF3", &r);
    assert!(r.checks > 0 && ran == 7 && r.lens == 21, "classes run {ran}, rounds {}: FAIL", r.lens);
    assert_eq!(skipped.len(), 3, "named skips (requant, exp, requant_m0)");
    assert!(r.fails.is_empty(), "{} mismatches (first: {})", r.fails.len(), r.fails[0]);
    assert_eq!(r.equal, 21, "round wires");
    let (_, _, c) = mref3(true);
    report("MSC_KAT_MREF3_CTL_eps_plus_one", &c);
    assert!(c.fails.len() >= 7 && c.equal == 0, "control did not fail: {} fails, {} equal", c.fails.len(), c.equal);
}

/// YELLOW-1: the MREF3 expected values (separate author) with a control aimed at the atom term:
/// the same device run with every atom scalar 0 must differ from the reference on the classes
/// that carry a nonzero m, and only there (the m = 0 and atom-free classes stay equal).
#[test]
#[ignore = "device gate: needs a GPU and the KAT dir; run with --ignored on a box"]
fn msc_atom_drop_control_fails_the_mref3_classes_with_nonzero_m() {
    let (ran, _, honest) = mref3_mode(false, false);
    assert!(ran == 7 && honest.fails.is_empty() && honest.equal == 21, "honest run: {} fails, {} equal", honest.fails.len(), honest.equal);
    let (_, _, d) = mref3_mode(false, true);
    report("MSC_KAT_MREF3_CTL_atoms_dropped", &d);
    assert!(!d.fails.is_empty(), "atom-drop control did not fail: FAIL");
    assert!(d.equal > 0 && d.equal < 21, "atom-drop must move some rounds and keep the m = 0 ones: {} equal", d.equal);
}

// ------------------------------------------------------------ RCOPY2 msc_rounds_mm (2-operand mm unit)
const MM_SHA: [(&str, usize, &str); 6] = [
    ("honest", 4, "c1b174a3"),
    ("c1_clear", 4, "c01e8760"),
    ("c3_nocross", 4, "310dab67"),
    ("honest", 5, "8398cb94"),
    ("c1_clear", 5, "70e9631c"),
    ("c3_nocross", 5, "a833a647"),
];

fn mm_file(variant: &str, k: usize) -> String {
    let pre = MM_SHA.iter().find(|x| x.0 == variant && x.1 == k).expect("mm variant: FAIL").2;
    kat_file("MM_KAT_DIR", &format!("c2p_kat_msc_rounds_mm_k{k}_{variant}_v1.txt"), pre)
}

/// Device mm unit (2 operands, 2 atoms) driven by the HONEST file (inputs, atoms, eps, challenges),
/// every round compared BY VALUE with the `expect` variant file. Returns the result and the
/// rounds whose values differ. Lengths are compared apart (a length compare cannot see c1, c3).
fn mm_rounds(k: usize, expect: &str) -> (Res, Vec<usize>) {
    mm_rounds_mut(k, expect, None, None)
}

/// [`mm_rounds`] with a control: `plant` adds 1 to limb 0 of value `i` of round `j` after the
/// device run; `zero_atom` zeroes the scalar m of that atom (0 = f, 1 = g) before the run.
fn mm_rounds_mut(k: usize, expect: &str, plant: Option<(usize, usize)>, zero_atom: Option<usize>) -> (Res, Vec<usize>) {
    let hon = mm_file("honest", k);
    let hl: Vec<&str> = hon.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
    let line = |p: &str| find_line(&hl, p);
    let exp_txt = mm_file(expect, k);
    let el: Vec<&str> = exp_txt.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
    let unit = kv(line("UNIT "));
    assert_eq!(unit["k"].parse::<usize>().unwrap(), k);
    let offs: Vec<u64> = unit["fac"].split(',').filter_map(|f| f.strip_prefix("atom@")).map(|o| o.parse().unwrap()).collect();
    assert_eq!(offs.len(), 2, "two operand tables: FAIL");
    let wire = kv(line("WIRE "));
    let (kat_mu, kat_mut, eps) = (parse_ext(wire["mu"]), parse_ext(wire["mut"]), parse_ext(wire["eps"]));
    let deg = kv(line("DEGREES "));
    let dprime = usizes(deg["dprime"]);
    let atom_t = usizes(deg["atom_t"]);
    assert_eq!((dprime.len(), atom_t.len(), deg["G"]), (k, 2, "2"), "mm shape: FAIL");
    let fin = kv(line("FINTERM "));
    let mut ms = [parse_ext(fin["m0"]), parse_ext(fin["m1"])];
    if let Some(a) = zero_atom {
        ms[a] = Ext::zero();
    }
    // Operand map of the production caller (resident/reduce/mm_masked.rs:137-138): atom 0 on f
    // (op 0) at t = n-1, atom 1 on g (op 1) at t = n-2.
    assert_eq!(atom_t, vec![k - 1, k - 2], "KAT atom_t != production mm_masked.rs t map: FAIL");
    let mut gs: Vec<Ext> = vec![Ext::zero(); k];
    let mut want: Vec<Vec<Ext>> = vec![Vec::new(); k];
    for l in hl.iter().filter(|l| l.starts_with("RND ")) {
        let m = kv(l);
        gs[m["j"].parse::<usize>().unwrap()] = parse_ext(m["g"]);
    }
    for l in el.iter().filter(|l| l.starts_with("RND ")) {
        let m = kv(l);
        want[m["j"].parse::<usize>().unwrap()] = m["vals"].split(',').map(parse_ext).collect();
    }
    let mut cells: BTreeMap<u64, u64> = BTreeMap::new();
    let mut mask_base = u64::MAX;
    for l in hl.iter().filter(|l| l.starts_with("CELLS ")) {
        let m = kv(l);
        let (off, n): (u64, usize) = (m["off"].parse().unwrap(), m["n"].parse().unwrap());
        let v: Vec<u64> = m["v"].split(',').map(|x| u64::from_str_radix(x, 16).unwrap()).collect();
        assert_eq!(v.len(), n, "CELLS length: FAIL");
        for (i, &x) in v.iter().enumerate() {
            cells.insert(off + i as u64, x);
        }
        if off >= 1 << 30 && n != 8 {
            mask_base = mask_base.min(off);
        }
    }
    assert_ne!(mask_base, u64::MAX, "no mask cells: FAIL");
    let mut effs: Vec<Vec<Ext>> = Vec::new();
    for (j, &d) in dprime.iter().enumerate() {
        let off = mask_base + 32 * j as u64;
        let nc = block_cells(d).expect("block kind") as u64;
        let blk: Vec<B> = (0..nc).map(|c| B::from(*cells.get(&(off + c)).unwrap_or_else(|| panic!("no cell {} of block {j}: FAIL", off + c)))).collect();
        effs.push(eff_from_block_d::<Ext>(d, &blk).expect("eff_from_block_d"));
    }
    let n = 1usize << k;
    let at = |o: u64| -> Vec<u64> { (0..n as u64).map(|x| cells[&(o + x)]).collect() };
    let (ta, tb) = (at(offs[0]), at(offs[1]));
    let regs = [register_ext(&embed(&ta)).expect("reg f"), register_ext(&embed(&tb)).expect("reg g")];
    set_msc_atoms(vec![MscAtom { t: atom_t[0] as u32, op: 0, m: ms[0] }, MscAtom { t: atom_t[1] as u32, op: 1, m: ms[1] }]);
    let _g = ChGuard;
    KAT_CH.with(|c| *c.borrow_mut() = Some(Box::new(move |j: usize, _w: &[Ext]| gs[j])));
    let mut tp = crate::transcript::Transcript::new(b"msc-dev-kat-mm");
    let mut pre = move |_t: &mut crate::transcript::Transcript, _mu_t: Ext| eps;
    let dev = sumcheck_resident_dev_masked_open_d(&regs[0], &regs[1], n, &mut tp, effs, &mut pre);
    clear_msc_atoms();
    let mut dev = dev.unwrap_or_else(|e| panic!("mm: device refused: {e}"));
    if let Some((j, i)) = plant {
        dev.rounds[j][i] = dev.rounds[j][i] + Ext::from(1u64);
    }
    let mut r = Res::default();
    r.rlen = dev.rounds.iter().map(|w| w.len()).collect();
    let mut diff = Vec::new();
    r.chk(dev.degs == dprime, || format!("mm k={k}: degree table {:?} != KAT {dprime:?}", dev.degs));
    r.chk(dev.mu == kat_mu, || format!("mm k={k}: MU {} != KAT {}", ehex(&dev.mu), ehex(&kat_mu)));
    r.chk(dev.mu_t == kat_mut, || format!("mm k={k}: MU_T {} != KAT {}", ehex(&dev.mu_t), ehex(&kat_mut)));
    for j in 0..k {
        r.lens += 1;
        r.chk(dev.rounds[j].len() == want[j].len(), || format!("mm k={k}: round {j} device n={} != {}", dev.rounds[j].len(), want[j].len()));
        let eq = dev.rounds[j] == want[j];
        r.chk(eq, || format!("mm k={k}: round {j} values != {expect} file"));
        if eq {
            r.equal += 1;
        } else {
            diff.push(j);
        }
    }
    (r, diff)
}

/// Y3 (a): a planted 1-limb change of any value of any round fails exactly that round, by value.
#[test]
#[ignore = "device gate: needs a GPU and MM_KAT_DIR; run with --ignored on a box"]
fn msc_mm_planted_limb_in_every_round_value_fails_that_round_only() {
    let mut planted = 0;
    for k in [4usize, 5] {
        let (h, _) = mm_rounds_mut(k, "honest", None, None);
        assert_eq!(h.rlen.len(), k);
        for j in 0..k {
            for i in 0..h.rlen[j] {
                let (r, diff) = mm_rounds_mut(k, "honest", Some((j, i)), None);
                assert_eq!(diff, vec![j], "k={k} planted round {j} index {i}: differing rounds {diff:?}");
                assert!(r.fails.iter().all(|f| !f.contains("device n=")), "a length fail: the control must be by value");
                planted += 1;
            }
        }
    }
    eprintln!("MSC_MM_PLANT_CTL planted={planted}");
    assert!(planted > 0);
}

/// Y3 (b): one atom's m zeroed fails exactly the rounds that atom touches (f: n-1; g: n-2, n-1).
#[test]
#[ignore = "device gate: needs a GPU and MM_KAT_DIR; run with --ignored on a box"]
fn msc_mm_one_atom_m_mutant_fails_exactly_that_atoms_rounds() {
    for k in [4usize, 5] {
        let (_, d0) = mm_rounds_mut(k, "honest", None, Some(0));
        assert_eq!(d0, vec![k - 1], "k={k} atom f zeroed: differing rounds");
        let (_, d1) = mm_rounds_mut(k, "honest", None, Some(1));
        assert_eq!(d1, vec![k - 2, k - 1], "k={k} atom g zeroed: differing rounds");
        let (h, dh) = mm_rounds_mut(k, "honest", None, None);
        assert!(dh.is_empty() && h.fails.is_empty() && h.equal == k, "honest control must pass: {:?}", h.fails);
    }
}

/// R-201: restores the value compare of the device mm rounds (rounds n-2 and n-1 included).
#[test]
#[ignore = "device gate: needs a GPU and MM_KAT_DIR; run with --ignored on a box"]
fn msc_mm_rounds_device_equals_rcopy2_by_value_k4_k5() {
    for k in [4usize, 5] {
        let (r, diff) = mm_rounds(k, "honest");
        report(&format!("MSC_KAT_MM_k{k}"), &r);
        assert!(r.checks > 0 && r.lens == k, "0 checks or wrong round count: FAIL");
        assert!(r.fails.is_empty() && diff.is_empty(), "{} mismatches (first: {:?})", r.fails.len(), r.fails.first());
        assert_eq!(r.equal, k, "rounds equal by value");
    }
}

#[test]
#[ignore = "device gate: needs a GPU and MM_KAT_DIR; run with --ignored on a box"]
fn msc_mm_control_c1_clear_fails_by_value_in_round_n_minus_2() {
    for k in [4usize, 5] {
        let (r, diff) = mm_rounds(k, "c1_clear");
        report(&format!("MSC_KAT_MM_CTL_c1_clear_k{k}"), &r);
        assert!(r.checks > 0 && r.lens == k, "0 checks: FAIL");
        assert_eq!(diff.first().copied(), Some(k - 2), "c1_clear k={k}: first differing round {diff:?}");
        assert_eq!(diff, vec![k - 2, k - 1], "c1_clear k={k}: differing rounds");
        assert!(!r.fails.iter().any(|f| f.contains("device n=")), "a length compare would read EQUAL: lengths differ: {:?}", r.fails);
    }
}

#[test]
#[ignore = "device gate: needs a GPU and MM_KAT_DIR; run with --ignored on a box"]
fn msc_mm_control_c3_nocross_fails_by_value_in_round_n_minus_1() {
    for k in [4usize, 5] {
        let (r, diff) = mm_rounds(k, "c3_nocross");
        report(&format!("MSC_KAT_MM_CTL_c3_nocross_k{k}"), &r);
        assert!(r.checks > 0 && r.lens == k, "0 checks: FAIL");
        assert_eq!(diff, vec![k - 1], "c3_nocross k={k}: differing rounds");
        assert!(!r.fails.iter().any(|f| f.contains("device n=")), "lengths differ: {:?}", r.fails);
    }
}

// ------------------------------------------------------------ LAWREF law KAT (gate (e))

struct LawCfg {
    kind: String,
    n: usize,
    atoms: usize,
    dp: Vec<usize>,
    t: Vec<usize>,
    clear: Vec<usize>,
    p: Vec<Ext>,
    claim: [Ext; 2],
    v: [Vec<Vec<Ext>>; 2],
}

fn law_inputs(txt: &str) -> Vec<LawCfg> {
    let mut out: Vec<LawCfg> = Vec::new();
    for l in txt.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty() && l.trim() != "end") {
        if let Some(rest) = l.strip_prefix("cfg ") {
            let h = kv(rest);
            let clear = if h["clear"] == "-" { vec![] } else { usizes(h["clear"]) };
            out.push(LawCfg {
                kind: h["kind"].to_string(),
                n: h["n"].parse().unwrap(),
                atoms: h["atoms"].parse().unwrap(),
                dp: usizes(h["dp"]),
                t: usizes(h["t"]),
                clear,
                p: vec![],
                claim: [Ext::zero(); 2],
                v: [vec![], vec![]],
            });
            continue;
        }
        let c = out.last_mut().expect("line before the first cfg: FAIL");
        let (key, val) = l.split_once(' ').expect("input line");
        let tbl = |s: &str| -> Vec<Ext> { s.split(',').map(parse_ext).collect() };
        match key {
            "P" => c.p = tbl(val),
            "W0.claim" => c.claim[0] = parse_ext(val),
            "W1.claim" => c.claim[1] = parse_ext(val),
            k if k.starts_with('W') && k[3..].starts_with('V') => {
                let w: usize = k[1..2].parse().unwrap();
                let g: usize = k[4..].parse().unwrap();
                assert_eq!(c.v[w].len(), g, "atom table order: FAIL");
                c.v[w].push(tbl(val));
            }
            other => panic!("unknown inputs key {other}: FAIL"),
        }
    }
    out
}

/// The harness layout of 1 kind (refuses a cfg line that differs): (atoms, P is a table, d, clear).
fn law_layout(kind: &str) -> (usize, bool, usize, Vec<usize>) {
    match kind {
        "mm" => (2, false, 2, vec![]),
        "av_mm" => (2, false, 2, vec![0]),
        "hadamard" => (2, true, 3, vec![]),
        "swiglu" => (2, true, 3, vec![0, 1]),
        "rowscale" | "batch" | "rope" => (1, true, 2, vec![]),
        k => panic!("kind {k} has no harness layout: FAIL"),
    }
}

fn law_fold(t: &[Ext], r: &[Ext]) -> Ext {
    let mut cur = t.to_vec();
    for &ri in r {
        cur = (0..cur.len() / 2).map(|k| cur[2 * k] + ri * (cur[2 * k + 1] - cur[2 * k])).collect();
    }
    assert_eq!(cur.len(), 1);
    cur[0]
}

fn law_horner(c: &[Ext], x: Ext) -> Ext {
    c.iter().rev().fold(Ext::zero(), |acc, &k| acc * x + k)
}

fn law_e(e: &Ext) -> String {
    let c = ext_u64s(e);
    format!("{:016x}:{:016x}:{:016x}", c[0], c[1], c[2])
}

fn law_list(v: &[Ext]) -> String {
    v.iter().map(law_e).collect::<Vec<_>>().join(",")
}

fn law_stream(tag: &str, c: &LawCfg, w: usize, i: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(tag.as_bytes());
    h.update(format!("|{}|{}|W{w}|{i}", c.kind, c.n).as_bytes());
    h.finalize().into()
}

fn law_coin(c: &LawCfg, w: usize, i: usize, ctr: u64) -> Ext {
    let mut h = Sha256::new();
    h.update(law_stream("lawkat-coin", c, w, i));
    h.update(ctr.to_le_bytes());
    let d = h.finalize();
    ext3(core::array::from_fn(|k| u64::from_le_bytes(d[8 * k..8 * k + 8].try_into().unwrap()) % P))
}

fn law_sample(c: &LawCfg, w: usize, i: usize) -> String {
    let n = c.n;
    let len = 1usize << n;
    let (na, pnc, _, _) = law_layout(&c.kind);
    let kappa = |y: Ext| y * (Ext::from(1u64) - y);
    let eps = law_coin(c, w, i, 0);
    let r: Vec<Ext> = (0..n).map(|j| law_coin(c, w, i, 1 + j as u64)).collect();
    assert!(eps != Ext::zero() && c.t.iter().all(|&t| kappa(r[t]) != Ext::zero()), "coin in the BooleanT set: refuse");
    let mseed = law_stream("lawkat-mask", c, w, i);
    let mut ctr = 0u64;
    let next_e = |space: u32, inst: u32, ctr: &mut u64| -> Ext {
        let x = ext3(core::array::from_fn(|k| mask_value_in(&mseed, space, inst, *ctr * 3 + k as u64)));
        *ctr += 1;
        x
    };
    let effs: Vec<Vec<Ext>> = c.dp.iter().map(|&d| (0..=d).map(|_| next_e(1, 0, &mut ctr)).collect()).collect();
    let mut mctr = 0u64;
    let ms: Vec<Ext> = (0..na).map(|g| next_e(2, g as u32, &mut mctr)).collect();
    let s_copy = effs.clone();
    // operands in device order; the public table first when it is a table
    let mut ops: Vec<&Vec<Ext>> = Vec::new();
    if pnc {
        ops.push(&c.p);
    }
    for g in 0..na {
        ops.push(&c.v[w][g]);
    }
    let regs: Vec<GpuMatrix> = ops.iter().map(|t| register_ext(t).expect("register")).collect();
    let off = usize::from(pnc);
    set_msc_atoms((0..na).map(|g| MscAtom { t: c.t[g] as u32, op: (off + g) as u32, m: ms[g] }).collect());
    let _g = ChGuard;
    let rr = r.clone();
    KAT_CH.with(|k| *k.borrow_mut() = Some(Box::new(move |j: usize, _w: &[Ext]| rr[j])));
    let mut tp = crate::transcript::Transcript::new(b"msc-law-kat");
    let mut pre = move |_t: &mut crate::transcript::Transcript, _mu_t: Ext| eps;
    let (ctx, arm) = unsafe {
        if pnc && na == 2 {
            (zkml_gl2_sc3_init_dev(regs[0].ptr as *const u64, regs[1].ptr as *const u64, regs[2].ptr as *const u64, len), MscArm::Three(Sc3Open { a: true, b: true }))
        } else {
            (zkml_gl2_sc_init_dev(regs[0].ptr as *const u64, regs[1].ptr as *const u64, len), MscArm::TwoBoth)
        }
    };
    assert!(!ctx.is_null(), "device context init failed");
    let res = sc_run_from_ctx_masked_dev_arm(ctx, len, &mut tp, effs.into(), &mut pre, None, None, arm);
    clear_msc_atoms();
    let (run, hs) = res.unwrap_or_else(|e| panic!("{} n={} W{w} i={i}: device refused: {e}", c.kind, n));
    assert_eq!(run.mu, c.claim[w], "{} n={n} W{w} i={i}: device claim != statement claim: FAIL", c.kind);
    assert_eq!(run.point, r, "challenge injection: FAIL");
    assert_eq!(run.degs, c.dp, "degree table: FAIL");
    let (pr, a): (Ext, Vec<Ext>) = if pnc && na == 2 {
        (run.f_final, vec![run.a_final.expect("a open"), run.b_final.expect("b open")])
    } else if pnc {
        (run.f_final, vec![run.b_final.expect("b open")])
    } else {
        (Ext::from(1u64), vec![run.f_final, run.b_final.expect("b open")])
    };
    if pnc {
        assert_eq!(pr, law_fold(&c.p, &r), "{} n={n}: device P(r) != fold of P: FAIL", c.kind);
    }
    let prod = a.iter().fold(Ext::from(1u64), |x, &y| x * y);
    let sigma = run.v - eps * pr * prod;
    let sr = (0..n).fold(Ext::zero(), |acc, j| acc + law_horner(&s_copy[j], r[j]));
    let mut l = format!("s kind={} n={n} W=W{w} i={i} eps={} r={} mu_t={}", c.kind, law_e(&eps), law_list(&r), law_e(&run.mu_t));
    for (j, h) in hs.iter().enumerate() {
        assert_eq!(h.len(), c.dp[j] + 1, "round {j} length: FAIL");
        l += &format!(" h{j}={}", law_list(h));
    }
    l += &format!(" a={} sigma={} SR={}", law_list(&a), law_e(&sigma), law_e(&sr));
    for (j, s) in s_copy.iter().enumerate() {
        l += &format!(" mask_s{j}={}", law_list(s));
    }
    l += &format!(" mask_m={}", law_list(&ms));
    if !c.clear.is_empty() {
        let vf: Vec<Ext> = c.clear.iter().map(|&g| law_fold(&c.v[w][g], &r)).collect();
        l += &format!(" vf={}", law_list(&vf));
    }
    l
}

#[test]
#[ignore = "device gate (e): needs a GPU, LAWKAT_INPUTS and LAWKAT_OUT; writes the law_spec 6.2 dump"]
fn msc_law_kat_dump_zl7() {
    let inputs = kat_file("LAWKAT_INPUTS", "law_kat_inputs.txt", "2216ac2d3f82");
    let sha = sha_hex(inputs.as_bytes());
    let nn: usize = std::env::var("LAWKAT_N").ok().and_then(|s| s.parse().ok()).expect("LAWKAT_N not set: FAIL");
    assert!(nn >= 300 || std::env::var("LAWKAT_SMOKE").is_ok(), "N {nn} < 300: FAIL (LAWKAT_SMOKE=1 for a harness smoke only)");
    let out = std::env::var("LAWKAT_OUT").expect("LAWKAT_OUT not set: FAIL");
    let cfgs = law_inputs(&inputs);
    assert_eq!(cfgs.len(), 14, "configs in the inputs: FAIL");
    for c in &cfgs {
        let (na, pnc, d, clear) = law_layout(&c.kind);
        let t: Vec<usize> = (0..na).map(|g| c.n - 1 - g).collect();
        let dp: Vec<usize> = (0..c.n).map(|j| d + t.iter().filter(|&&x| x == j).count()).collect();
        assert!(c.atoms == na && c.t == t && c.dp == dp && c.clear == clear, "{} n={}: cfg line differs from the harness layout: FAIL", c.kind, c.n);
        assert_eq!(c.p.len(), 1 << c.n, "P length: FAIL");
        if !pnc {
            assert!(c.p.iter().all(|&x| x == Ext::from(1u64)), "{}: P is not the all-ones table: FAIL", c.kind);
        }
        for w in 0..2 {
            assert!(c.v[w].len() == na && c.v[w].iter().all(|t| t.len() == 1 << c.n), "atom tables: FAIL");
        }
    }
    let (hi, lo) = crate::gpu_dispatch::device_capability().expect("no device: FAIL");
    let arch = format!("sm_{hi}{lo}");
    let mut dump = format!("# inputs_sha256={sha} form=zl7 arch={arch} N={nn}\n");
    let mut lines = 0usize;
    for c in &cfgs {
        for w in 0..2 {
            for i in 0..nn {
                dump += &law_sample(c, w, i);
                dump.push('\n');
                lines += 1;
            }
        }
    }
    assert_eq!(lines, 28 * nn, "sample count: FAIL");
    std::fs::write(&out, dump.as_bytes()).expect("write dump");
    let gpu = std::process::Command::new("nvidia-smi").args(["--query-gpu=name,uuid", "--format=csv,noheader", "-i", "0"]).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| "unset".into());
    eprintln!(
        "LAWKAT_DUMP sha256={} gpu=[{gpu}] arch={arch} cap_id={} box={} build_commit={} samples={lines} configs={} file={out}",
        sha_hex(dump.as_bytes()), env("CAP_ID"), env("LAWKAT_BOX"), env("LAWKAT_BUILD_COMMIT"), cfgs.len()
    );
}
