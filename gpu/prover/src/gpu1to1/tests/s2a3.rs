#![cfg(test)]
//! Wide-exp twin device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! The oracle is the host reference `zkml_reduction::cast_exact_ref::exp`
//! (another author) and its exp KAT file `s2a3_kats_exp_v122.txt` (sha256
//! 5478f702). Equality here is "equal to D1's reference", not an agreed
//! argument. The 3 `#[test]` functions are pinned (`test_census`); add cases
//! to the tables.

use crate::gpu1to1::k2::slab;
use crate::gpu1to1::s2a3::{self, E2w, ExpWork, HeadOut, Shape, TwinStream, capture as cap};
use zkml_reduction::cast_exact_ref::epilogue::E2;
use zkml_reduction::cast_exact_ref::exp as r;

type Case = (&'static str, fn() -> Result<usize, String>);

const CASES: &[Case] = &[
    ("cover_equals_reference", case_cover),
    ("kat_expa_expb_expc", case_kats),
    ("random_shapes_equal_reference", case_random),
    ("refusals", case_refusals),
    ("shape_refusals", case_shape_refusals),
    ("canonical_outputs", case_canonical),
    ("workspace_bytes", case_workspace),
    ("errors_stick_across_a_batch", case_sticky),
    ("capture_replays_equal_eager", case_capture),
    ("capture_voided_by_a_host_sync", case_capture_voided),
    ("slab_verdict_ok_after_cases", case_verdict_after_cases),
];

#[cfg(feature = "gk_test")]
const FALLBACK: &[Case] = &[("flag_off_is_host", case_flag_off), ("forced_faults", case_faults)];

const CENSUS: &[Case] = &[("census", case_census)];

const KATS: &str = include_str!("s2a3_kats_exp_v122.txt");
const P: u64 = zkml_reduction::cast_exact_ref::P;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn e2(&mut self) -> E2 {
        E2([self.below(P), self.below(P)])
    }
}

fn w(e: E2) -> E2w {
    e.0
}

fn first_diff<T: PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) -> Result<usize, String> {
    if a.len() != b.len() {
        return Err(format!("{what}: len {} vs {}", a.len(), b.len()));
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Err(format!("{what}: first diff at {i}: {:?} vs {:?}", a[i], b[i])),
        None => Ok(a.len()),
    }
}

fn st() -> TwinStream {
    TwinStream::compute().unwrap_or_else(|e| panic!("stream {e:?}"))
}

fn de<T, E: std::fmt::Debug>(r: Result<T, E>, at: &str) -> Result<T, String> {
    r.map_err(|e| format!("{at}: {e:?}"))
}

/// A config, its tables and D1's shape record.
struct Cfg {
    rs: r::ExpShape,
    tab: r::TabExp,
}

fn cfg(c: r::ExpCfg, nd: usize) -> Result<Cfg, String> {
    let tables = de(r::ExpTables::build(c), "tables")?;
    let tab = de(r::TabExp::build(&tables), "TabExp")?;
    let rs = de(r::ExpShape::new(c, nd, tab.lb), "shape")?;
    Ok(Cfg { rs, tab })
}

fn toy() -> Result<Cfg, String> {
    cfg(r::ExpCfg { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 }, 2)
}

fn prod() -> Result<Cfg, String> {
    cfg(de(r::ExpCfg::attention(6), "attention cfg")?, 6)
}

/// D1's honest layer: per head the witness, `r_e`, and per block `rho_b`
/// and the betas.
struct RefLayer {
    heads: Vec<r::HeadWitness>,
    re: Vec<Vec<E2>>,
    rho: Vec<Vec<Vec<E2>>>,
    beta: Vec<Vec<(E2, E2)>>,
}

/// The twin's run of a layer: per head its output and its block parts.
struct DevLayer {
    heads: Vec<HeadOut>,
    parts: Vec<Vec<E2w>>,
    out: s2a3::LayerOut,
}

fn run_dev(sh: &Shape, c: &Cfg, scores: &[Vec<i64>], rl: &RefLayer, s: TwinStream) -> Result<(DevLayer, u32), String> {
    let mut ws = de(ExpWork::alloc(sh), "alloc")?;
    de(ws.load_table(&c.tab.t, s), "table")?;
    de(ws.begin_layer(s), "begin")?;
    let (mut heads, mut parts) = (Vec::new(), Vec::new());
    for (h, sc) in scores.iter().enumerate() {
        de(ws.load_scores(&s2a3::field_scores(sc), s), "scores")?;
        de(ws.witness(h as u32, s), "witness")?;
        heads.push(de(ws.head_out(h as u32, s), "head_out")?);
        de(ws.load_re(&rl.re[h].iter().map(|&e| w(e)).collect::<Vec<_>>(), s), "re")?;
        de(ws.split(s), "split")?;
        parts.push(de(ws.parts(s), "parts")?);
        let rho: Vec<Vec<E2w>> = rl.rho[h].iter().map(|v| v.iter().map(|&e| w(e)).collect()).collect();
        let beta: Vec<(E2w, E2w)> = rl.beta[h].iter().map(|&(a, b)| (w(a), w(b))).collect();
        de(ws.load_points(&rho, &beta, s), "points")?;
        de(ws.push(s), "push")?;
    }
    let e = de(ws.err_word(s), "err")?;
    let out = de(ws.layer_out(s), "layer_out")?;
    Ok((DevLayer { heads, parts, out }, e))
}

/// Byte equality of a device layer with D1's reference functions.
fn compare(sh: &Shape, c: &Cfg, dl: &DevLayer, rl: &RefLayer, what: &str) -> Result<usize, String> {
    let mut k = 0;
    let ns = sh.ns as usize;
    for (h, hw) in rl.heads.iter().enumerate() {
        for (b, bw) in hw.blocks.iter().enumerate() {
            k += first_diff(&format!("{what} h{h} b{b} stack"), &dl.heads[h].stacks[b], &r::block_stack(bw))?;
            let v = w(r::v_block(ns, bw, &rl.re[h]));
            k += first_diff(&format!("{what} h{h} b{b} v_b"), &dl.parts[h][b..b + 1], &[v])?;
        }
    }
    let mut col = r::smax_column(&rl.heads);
    col.resize(sh.smax_len(), 0);
    k += first_diff(&format!("{what} smax column"), &dl.out.smax, &col)?;
    let pay = r::denom_payload(0, &rl.heads);
    let mut mine = 0u16.to_le_bytes().to_vec();
    dl.out.denoms.iter().for_each(|d| mine.extend_from_slice(&d.to_le_bytes()));
    k += first_diff(&format!("{what} exp/denom payload"), &mine, &pay)?;
    let mut ls = Vec::new();
    for (h, hw) in rl.heads.iter().enumerate() {
        for (b, bw) in hw.blocks.iter().enumerate() {
            ls.push(r::LsBlock { w: bw, rho: &rl.rho[h][b], beta_lo: rl.beta[h][b].0, beta_hi: rl.beta[h][b].1 });
        }
    }
    let ylo: Vec<E2w> = r::dense(&de(r::y_lo(&c.rs, &ls), "y_lo")?, c.rs.lb).into_iter().map(w).collect();
    let yhi: Vec<E2w> = r::dense(&de(r::y_hi(&c.rs, &ls), "y_hi")?, c.rs.hb).into_iter().map(w).collect();
    k += first_diff(&format!("{what} Y_lo"), &dl.out.y_lo, &ylo)?;
    k += first_diff(&format!("{what} Y_hi"), &dl.out.y_hi, &yhi)?;
    Ok(k)
}

// ---------------------------------------------------------------- cover

fn case_cover() -> Result<usize, String> {
    let mut k = 0;
    for ns in 1..=16u32 {
        let mine = s2a3::cover(ns).ok_or(format!("ns {ns}: no cover"))?;
        let theirs = de(r::cover(ns as usize, 2), "cover")?;
        let t: Vec<(u32, u32, u32)> = theirs.iter().map(|b| (b.nr as u32, b.nc as u32, b.row_lo as u32)).collect();
        let m: Vec<(u32, u32, u32)> = mine.iter().map(|b| (b.nr, b.nc, b.row_lo)).collect();
        k += first_diff(&format!("ns {ns} cover"), &m, &t)?;
    }
    if s2a3::cover(0).is_some() {
        return Err("ns 0 has a cover".into());
    }
    Ok(k)
}

// ---------------------------------------------------------------- KATs

fn unhex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return Err(format!("odd hex length {}", s.len()));
    }
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| format!("{e}"))).collect()
}

fn u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn e2s(b: &[u8]) -> Vec<E2> {
    u64s(b).chunks_exact(2).map(|c| E2([c[0], c[1]])).collect()
}

struct Kat<'a> {
    name: &'a str,
    lines: Vec<&'a str>,
}

impl<'a> Kat<'a> {
    fn get(&self, key: &str) -> Result<&'a str, String> {
        let pre = format!("{} {key}", self.name);
        let l = self.lines.iter().find(|l| l.starts_with(&pre)).ok_or(format!("{}: no line {key}", self.name))?;
        Ok(l[pre.len()..].split_once(": ").ok_or(format!("{}: {key} has no value", self.name))?.1)
    }
    fn has(&self, key: &str) -> bool {
        self.get(key).is_ok()
    }
}

fn kats() -> Vec<(String, Kat<'static>)> {
    let mut v: Vec<(String, Kat<'static>)> = Vec::new();
    for l in KATS.lines() {
        if let Some(h) = l.strip_prefix("## ") {
            let name = &h[..h.find(':').unwrap_or(h.len())];
            v.push((h.to_string(), Kat { name, lines: Vec::new() }));
        } else if let Some((_, k)) = v.last_mut() {
            if l.starts_with(k.name) {
                k.lines.push(l);
            }
        }
    }
    v
}

fn num_after(h: &str, key: &str) -> Result<u32, String> {
    h.split(key).nth(1).and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()).and_then(|s| s.parse().ok()).ok_or(format!("{h}: no {key}"))
}

fn case_kats() -> Result<usize, String> {
    let all = kats();
    let names: Vec<&str> = all.iter().map(|(_, k)| k.name).collect();
    if names != ["EXPA", "EXPB", "EXPC"] {
        return Err(format!("KAT sections {names:?}"));
    }
    let s = st();
    let mut k = 0;
    for (head, kat) in &all {
        let (ns, heads, nd) = (num_after(head, "ns = ")?, num_after(head, "H = ")?, num_after(head, "nd = ")? as usize);
        let cv: Vec<u32> =
            kat.get("CFG (db, nd, frac, out)")?.trim_matches(|c| c == '(' || c == ')').split(", ").map(|x| x.parse().unwrap()).collect();
        let c = cfg(r::ExpCfg { digit_bits: cv[0], num_digits: cv[1], frac_bits: cv[2], out_frac_bits: cv[3] }, nd)?;
        let lhso = format!("{} {} {} {}", c.rs.lb, c.rs.hb, c.rs.span, c.rs.off());
        if kat.get("LB HB SPAN OFF")? != lhso {
            return Err(format!("{}: LB HB SPAN OFF {lhso}", kat.name));
        }
        let dg: String = c.tab.digest().iter().map(|b| format!("{b:02x}")).collect();
        if kat.get("TABEXP digest")? != dg {
            return Err(format!("{}: TabExp digest {dg}", kat.name));
        }
        let sh = de(Shape::of(&c.rs, ns, heads), "shape")?;
        let mut scores = Vec::new();
        let mut rl = RefLayer { heads: Vec::new(), re: Vec::new(), rho: Vec::new(), beta: Vec::new() };
        for h in 0..heads {
            let sc: Vec<i64> = kat.get(&format!("H{h} SCORES (i 2^ns + j)"))?.split(',').map(|x| x.trim().parse().unwrap()).collect();
            rl.heads.push(de(r::build_head(&c.rs, &c.tab, ns as usize, &sc), "build_head")?);
            scores.push(sc);
            rl.re.push(e2s(&unhex(kat.get(&format!("H{h} R_E (col bits, then row bits)"))?)?));
            let (mut rho, mut beta) = (Vec::new(), Vec::new());
            for b in 0..sh.blocks.len() {
                rho.push(e2s(&unhex(kat.get(&format!("H{h} B{b} RHO"))?)?));
                let bb = kat.get(&format!("H{h} B{b} BETA_LO BETA_HI"))?;
                let (lo, hi) = bb.split_once(' ').ok_or("betas")?;
                beta.push((e2s(&unhex(lo)?)[0], e2s(&unhex(hi)?)[0]));
            }
            rl.rho.push(rho);
            rl.beta.push(beta);
        }
        let (dl, e) = run_dev(&sh, &c, &scores, &rl, s)?;
        if e != 0 {
            return Err(format!("{}: device error word {e:#x}", kat.name));
        }
        // The KAT bytes themselves.
        for h in 0..heads as usize {
            for b in 0..sh.blocks.len() {
                let want = u64s(&unhex(kat.get(&format!("H{h} B{b} STACK (lo, hi, att, 0)"))?)?);
                k += first_diff(&format!("{} H{h} B{b} STACK", kat.name), &dl.heads[h].stacks[b], &want)?;
                let v = e2s(&unhex(kat.get(&format!("H{h} B{b} V_b at R_E"))?)?)[0];
                k += first_diff(&format!("{} H{h} B{b} V_b", kat.name), &dl.parts[h][b..b + 1], &[w(v)])?;
                let db = u64s(&unhex(kat.get(&format!("H{h} B{b} D_b"))?)?);
                let o = sh.blocks[b].row_lo as usize;
                k += first_diff(&format!("{} H{h} B{b} D_b", kat.name), &dl.heads[h].denoms[o..o + db.len()], &db)?;
            }
        }
        let col = u64s(&unhex(kat.get("SMAX column (row + S h)")?)?);
        k += first_diff(&format!("{} SMAX", kat.name), &dl.out.smax[..col.len()], &col)?;
        if dl.out.smax[col.len()..].iter().any(|&x| x != 0) {
            return Err(format!("{}: smax tail not zero", kat.name));
        }
        let mut pay = 0u16.to_le_bytes().to_vec();
        dl.out.denoms.iter().for_each(|d| pay.extend_from_slice(&d.to_le_bytes()));
        k += first_diff(&format!("{} EXP_DENOM", kat.name), &pay, &unhex(kat.get("EXP_DENOM payload")?)?)?;
        for (key, y) in [("Y_LO", &dl.out.y_lo), ("Y_HI", &dl.out.y_hi)] {
            let mut sp = Vec::new();
            for (j, e) in y.iter().enumerate() {
                if *e != [0, 0] {
                    sp.extend_from_slice(&(j as u64).to_le_bytes());
                    sp.extend_from_slice(&e[0].to_le_bytes());
                    sp.extend_from_slice(&e[1].to_le_bytes());
                }
            }
            let nz: usize = kat.get(&format!("{key} nonzero"))?.trim().parse().unwrap();
            if sp.len() != 24 * nz {
                return Err(format!("{} {key}: {} nonzero, KAT {nz}", kat.name, sp.len() / 24));
            }
            k += first_diff(&format!("{} {key} sparse", kat.name), &sp, &unhex(kat.get(&format!("{key} sparse (u64 j ++ E)"))?)?)?;
        }
        if kat.has("Y_LO dense (E x 2^LB)") {
            let d: Vec<E2w> = e2s(&unhex(kat.get("Y_LO dense (E x 2^LB)")?)?).into_iter().map(w).collect();
            k += first_diff(&format!("{} Y_LO dense", kat.name), &dl.out.y_lo, &d)?;
        }
        k += compare(&sh, &c, &dl, &rl, kat.name)?;
        eprintln!("S2A3_KAT {} ns={ns} H={heads} lb={} equal_to_d1_reference=1", kat.name, c.rs.lb);
    }
    Ok(k)
}

// ---------------------------------------------------------------- random

/// Scores near each row max (so `hi = 0` and ties occur), and far ones.
fn scores(rs: &r::ExpShape, ns: u32, g: &mut Lcg) -> Vec<i64> {
    let s = 1usize << ns;
    let lim = (1i64 << (rs.span - 1)) - 1;
    let near = 1u64 << (rs.lb + 1);
    let mut v = vec![0i64; s * s];
    for i in 0..s {
        let m = g.below(lim as u64) as i64 - lim / 2;
        for j in 0..s {
            v[i * s + j] = match g.below(8) {
                0 | 1 => m,
                2..=5 => m - g.below(near) as i64,
                _ => g.below(2 * lim as u64) as i64 - lim,
            }
            .clamp(-lim, lim);
        }
    }
    v
}

fn ref_layer(sh: &Shape, c: &Cfg, sc: &[Vec<i64>], g: &mut Lcg) -> Result<RefLayer, String> {
    let mut rl = RefLayer { heads: Vec::new(), re: Vec::new(), rho: Vec::new(), beta: Vec::new() };
    for s in sc {
        rl.heads.push(de(r::build_head(&c.rs, &c.tab, sh.ns as usize, s), "build_head")?);
        rl.re.push((0..2 * sh.ns).map(|_| g.e2()).collect());
        rl.rho.push(sh.blocks.iter().map(|b| (0..b.n()).map(|_| g.e2()).collect()).collect());
        rl.beta.push(sh.blocks.iter().map(|_| (g.e2(), g.e2())).collect());
    }
    Ok(rl)
}

fn case_random() -> Result<usize, String> {
    let s = st();
    let mut k = 0;
    let mut g = Lcg(0x5A3E_0001);
    let (t, p) = (toy()?, prod()?);
    let mut runs = 0;
    let shapes: Vec<(&Cfg, u32, u32)> = [(1u32, 1u32), (1, 3), (2, 1), (2, 2), (3, 3), (4, 1), (5, 2), (6, 1), (7, 1)]
        .iter()
        .map(|&(ns, h)| (&t, ns, h))
        .chain([(1u32, 1u32), (2, 3), (3, 2), (5, 1), (8, 2)].iter().map(|&(ns, h)| (&p, ns, h)))
        .collect();
    for (c, ns, heads) in shapes {
        for rep in 0..2 {
            let sh = de(Shape::of(&c.rs, ns, heads), "shape")?;
            let sc: Vec<Vec<i64>> = (0..heads).map(|_| scores(&c.rs, ns, &mut g)).collect();
            let rl = ref_layer(&sh, c, &sc, &mut g)?;
            let (dl, e) = run_dev(&sh, c, &sc, &rl, s)?;
            let what = format!("lb={} ns={ns} H={heads} rep={rep}", c.rs.lb);
            if e != 0 {
                return Err(format!("{what}: device error word {e:#x}"));
            }
            k += compare(&sh, c, &dl, &rl, &what)?;
            runs += 1;
        }
    }
    eprintln!("S2A3_RANDOM runs={runs} equal_to_d1_reference=1");
    Ok(k)
}

// ---------------------------------------------------------------- refusals

fn one_head(c: &Cfg, ns: u32, seed: u64) -> Result<(Shape, Vec<i64>, RefLayer), String> {
    let mut g = Lcg(seed);
    let sh = de(Shape::of(&c.rs, ns, 1), "shape")?;
    let sc = scores(&c.rs, ns, &mut g);
    let rl = ref_layer(&sh, c, std::slice::from_ref(&sc), &mut g)?;
    Ok((sh, sc, rl))
}

/// The device refuses what D1's reference refuses, with the named bit.
fn case_refusals() -> Result<usize, String> {
    let s = st();
    let c = toy()?;
    let mut k = 0;
    let (sh, sc, rl) = one_head(&c, 3, 0x5A3E_0002)?;
    let lim = 1i64 << (c.rs.span - 1);
    for (name, v, bit) in [("score = 2^(span-1)", lim, s2a3::E_RANGE), ("score = -2^(span-1)", -lim, s2a3::E_RANGE)] {
        let mut bad = sc.clone();
        bad[9] = v;
        if r::build_head(&c.rs, &c.tab, 3, &bad) != Err(r::ExpRefuse::ScoreRange) {
            return Err(format!("{name}: the reference accepts it"));
        }
        let (_, e) = run_dev(&sh, &c, &[bad], &rl, s)?;
        if e & bit == 0 {
            return Err(format!("{name}: device error word {e:#x}"));
        }
        k += 1;
    }
    let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
    de(ws.load_table(&c.tab.t, s), "table")?;
    let mut f = s2a3::field_scores(&sc);
    f[5] = P;
    de(ws.begin_layer(s), "begin")?;
    de(ws.load_scores(&f, s), "scores")?;
    de(ws.witness(0, s), "witness")?;
    let e = de(ws.err_word(s), "err")?;
    if e & s2a3::E_NONCANON == 0 {
        return Err(format!("non-canonical score: {e:#x}"));
    }
    k += 1;
    // An index outside its table, planted in the stack after an honest witness.
    let rho: Vec<Vec<E2w>> = rl.rho[0].iter().map(|v| v.iter().map(|&e| w(e)).collect()).collect();
    let beta: Vec<(E2w, E2w)> = rl.beta[0].iter().map(|&(a, b)| (w(a), w(b))).collect();
    let re: Vec<E2w> = rl.re[0].iter().map(|&e| w(e)).collect();
    for (name, x, v) in [("lo = 2^LB", 0usize, 1u64 << c.rs.lb), ("hi = 2^HB", sh.blocks[0].cells(), 1u64 << c.rs.hb)] {
        for op in ["push", "split"] {
            de(ws.begin_layer(s), "begin")?;
            de(ws.load_scores(&s2a3::field_scores(&sc), s), "scores")?;
            de(ws.witness(0, s), "witness")?;
            de(cap::set_lo(&mut ws, x, v, s), "plant")?;
            if op == "push" {
                de(ws.load_points(&rho, &beta, s), "points")?;
                de(ws.push(s), "push")?;
            } else {
                de(ws.load_re(&re, s), "re")?;
                de(ws.split(s), "split")?;
            }
            let e = de(ws.err_word(s), "err")?;
            if e != s2a3::E_INDEX {
                return Err(format!("{name} {op}: error word {e:#x}"));
            }
            k += 1;
        }
    }
    let mut hw = rl.heads[0].clone();
    hw.blocks[0].lo[0] = 1 << c.rs.lb;
    let lsb = [r::LsBlock { w: &hw.blocks[0], rho: &rl.rho[0][0], beta_lo: E2::ONE, beta_hi: E2::ONE }];
    if r::y_lo(&c.rs, &lsb) != Err(r::ExpRefuse::IndexRange) {
        return Err("the reference accepts lo = 2^LB".into());
    }
    // A point coordinate >= p.
    for op in ["push", "split"] {
        de(ws.begin_layer(s), "begin")?;
        de(ws.load_scores(&s2a3::field_scores(&sc), s), "scores")?;
        de(ws.witness(0, s), "witness")?;
        if op == "push" {
            let mut rb = rho.clone();
            rb[1][0][1] = P;
            de(ws.load_points(&rb, &beta, s), "points")?;
            de(ws.push(s), "push")?;
        } else {
            let mut rb = re.clone();
            rb[2][0] = P + 5;
            de(ws.load_re(&rb, s), "re")?;
            de(ws.split(s), "split")?;
        }
        let e = de(ws.err_word(s), "err")?;
        if e != s2a3::E_POINT {
            return Err(format!("point >= p {op}: error word {e:#x}"));
        }
        k += 1;
    }
    eprintln!("S2A3_REFUSALS range=2 noncanon=1 index=4 point=2");
    Ok(k)
}

fn case_shape_refusals() -> Result<usize, String> {
    let c = toy()?;
    let (lb, hb, span) = (c.rs.lb, c.rs.hb, c.rs.span);
    let bad = [
        ("ns = 0", Shape::new(0, 1, lb, hb, span)),
        ("ns = 16 (2^31 block elements)", Shape::new(16, 1, lb, hb, span)),
        ("H = 0", Shape::new(3, 0, lb, hb, span)),
        ("LB + HB != span + 1", Shape::new(3, 1, lb, hb + 1, span)),
        ("LB = 26", Shape::new(3, 1, 26, 18, 43)),
    ];
    let ok: Vec<&str> = bad.iter().filter(|(_, r)| r.is_ok()).map(|(n, _)| *n).collect();
    if !ok.is_empty() {
        return Err(format!("accepted: {ok:?}"));
    }
    for ns in 1..=s2a3::NS_MAX {
        de(Shape::new(ns, 32, lb, hb, span), "a shape the device takes")?;
    }
    Ok(bad.len() + 15)
}

fn case_canonical() -> Result<usize, String> {
    let s = st();
    let c = prod()?;
    let mut g = Lcg(0x5A3E_0003);
    let sh = de(Shape::of(&c.rs, 4, 3), "shape")?;
    let sc: Vec<Vec<i64>> = (0..3).map(|_| scores(&c.rs, 4, &mut g)).collect();
    let rl = ref_layer(&sh, &c, &sc, &mut g)?;
    let (dl, e) = run_dev(&sh, &c, &sc, &rl, s)?;
    if e != 0 {
        return Err(format!("error word {e:#x}"));
    }
    let mut n = 0;
    let mut all: Vec<u64> = dl.out.smax.clone();
    all.extend(&dl.out.denoms);
    all.extend(dl.out.y_lo.iter().flatten());
    all.extend(dl.out.y_hi.iter().flatten());
    for h in &dl.heads {
        h.stacks.iter().for_each(|v| all.extend(v));
    }
    dl.parts.iter().for_each(|p| all.extend(p.iter().flatten()));
    for &x in &all {
        if x >= P {
            return Err(format!("non-canonical output word {x:#x}"));
        }
        n += 1;
    }
    for hd in &dl.heads {
        for (b, v) in hd.stacks.iter().enumerate() {
            let m = sh.blocks[b].cells();
            if v[..m].iter().any(|&x| x >= 1 << c.rs.lb) || v[m..2 * m].iter().any(|&x| x >= 1 << c.rs.hb) || v[2 * m..].iter().any(|&x| x > 1) {
                return Err(format!("block {b}: a column outside its range"));
            }
        }
    }
    Ok(n)
}

/// R-3 / R-10: the held bytes equal `workspace_bytes`, and the 1x4096x1
/// layer workspace is stated.
fn case_workspace() -> Result<usize, String> {
    let c = prod()?;
    let mut k = 0;
    for (ns, h) in [(1u32, 1u32), (4, 3), (8, 2)] {
        let sh = de(Shape::of(&c.rs, ns, h), "shape")?;
        let ws = de(ExpWork::alloc(&sh), "alloc")?;
        let want = de(s2a3::workspace_bytes(&sh), "workspace_bytes")?;
        if ws.held_bytes() != want {
            return Err(format!("ns {ns} H {h}: held {} vs workspace_bytes {want}", ws.held_bytes()));
        }
        k += 1;
    }
    let sh = de(Shape::of(&c.rs, 12, 32), "shape")?;
    let (f, t) = (s2a3::fixed_bytes(&sh), de(s2a3::temp_bytes(&sh), "temp")?);
    eprintln!("S2A3_WORKSPACE ns=12 H=32 lb=25 hb=19 n_elems={} fixed_bytes={f} temp_bytes={t} total={}", sh.n_elems(), f + t);
    Ok(k + 1)
}

/// R-2: one error word per batch; a refused head keeps its bits through a
/// later honest head, and `begin_layer` clears them.
fn case_sticky() -> Result<usize, String> {
    let s = st();
    let c = toy()?;
    let (sh, sc, _) = one_head(&c, 3, 0x5A3E_0004)?;
    let mut bad = s2a3::field_scores(&sc);
    bad[3] = P;
    let good = s2a3::field_scores(&sc);
    let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
    de(ws.load_table(&c.tab.t, s), "table")?;
    let (_, want) = de(s2a3::host_head(&c.rs, &c.tab, 3, &sc), "host")?;
    let mut k = 0;
    for (order, a, b, bits) in [("bad, good", &bad, &good, s2a3::E_NONCANON), ("good, bad", &good, &bad, s2a3::E_NONCANON), ("good, good", &good, &good, 0)] {
        de(ws.begin_layer(s), "begin")?;
        for x in [a, b] {
            de(ws.load_scores(x, s), "scores")?;
            de(ws.witness(0, s), "witness")?;
        }
        let e = de(ws.err_word(s), "err")?;
        if e & s2a3::E_NONCANON != bits {
            return Err(format!("batch ({order}): error word {e:#x}"));
        }
        if b == &good {
            let o = de(ws.head_out(0, s), "out")?;
            k += first_diff(&format!("batch ({order}) stacks"), &o.stacks, &want.stacks)?;
        }
    }
    de(ws.begin_layer(s), "begin")?;
    if de(ws.err_word(s), "err")? != 0 {
        return Err("begin_layer left error bits".into());
    }
    Ok(k + 1)
}

// ---------------------------------------------------------------- capture

/// Captures one layer region (zero, witness, split, push) on `s`.
fn capture_layer(ws: &mut ExpWork, s: TwinStream) -> Result<cap::Graph, String> {
    de(cap::begin(s), "begin")?;
    let r = (|| {
        cap::zero_layer(ws, s)?;
        ws.witness(0, s)?;
        ws.split(s)?;
        ws.push(s)
    })();
    let a = cap::status(s);
    let g = cap::end(s);
    r.map_err(|e| format!("captured call {e:?}"))?;
    if a.ok() != Some(1) {
        return Err(format!("capture status {a:?}"));
    }
    let g = de(g, "end")?;
    if g.nodes < 6 {
        return Err(format!("graph has {} nodes", g.nodes));
    }
    Ok(g)
}

type Snap = (HeadOut, Vec<E2w>, s2a3::LayerOut, u32);

fn snap(ws: &ExpWork, s: TwinStream) -> Result<Snap, String> {
    Ok((de(ws.head_out(0, s), "head")?, de(ws.parts(s), "parts")?, de(ws.layer_out(s), "layer")?, de(ws.err_word(s), "err")?))
}

/// R-11: capture, replay twice over poisoned outputs, compare with eager;
/// R-12 (f): no K2 call inside the captured region.
fn case_capture() -> Result<usize, String> {
    let os = de(cap::OwnStream::new(), "stream")?;
    let s = os.st();
    let mut k = 0;
    for (c, ns) in [(toy()?, 3u32), (prod()?, 5u32)] {
        let (sh, sc, rl) = one_head(&c, ns, 0x5A3E_0005 + ns as u64)?;
        let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
        de(ws.load_table(&c.tab.t, s), "table")?;
        de(ws.load_scores(&s2a3::field_scores(&sc), s), "scores")?;
        de(ws.load_re(&rl.re[0].iter().map(|&e| w(e)).collect::<Vec<_>>(), s), "re")?;
        let rho: Vec<Vec<E2w>> = rl.rho[0].iter().map(|v| v.iter().map(|&e| w(e)).collect()).collect();
        let beta: Vec<(E2w, E2w)> = rl.beta[0].iter().map(|&(a, b)| (w(a), w(b))).collect();
        de(ws.load_points(&rho, &beta, s), "points")?;
        de(ws.begin_layer(s), "begin")?;
        de(ws.witness(0, s), "witness")?;
        de(ws.split(s), "split")?;
        de(ws.push(s), "push")?;
        let eager = snap(&ws, s)?;
        if eager.3 != 0 {
            return Err(format!("eager error word {:#x}", eager.3));
        }
        let c0 = (slab::counts2().0, slab::counts());
        let g = capture_layer(&mut ws, s)?;
        let c1 = (slab::counts2().0, slab::counts());
        if c1 != c0 {
            return Err(format!("K2 counters moved over the capture: {c0:?} to {c1:?}"));
        }
        for (rep, byte) in [(1, 0xA5u8), (2, 0x5A)] {
            de(cap::poison(&mut ws, byte, s), "poison")?;
            de(g.launch(s), "launch")?;
            let got = snap(&ws, s)?;
            k += first_diff(&format!("ns {ns} replay {rep} stacks"), &got.0.stacks, &eager.0.stacks)?;
            k += first_diff(&format!("ns {ns} replay {rep} parts"), &got.1, &eager.1)?;
            k += first_diff(&format!("ns {ns} replay {rep} y_lo"), &got.2.y_lo, &eager.2.y_lo)?;
            k += first_diff(&format!("ns {ns} replay {rep} y_hi"), &got.2.y_hi, &eager.2.y_hi)?;
            k += first_diff(&format!("ns {ns} replay {rep} smax"), &got.2.smax, &eager.2.smax)?;
            k += first_diff(&format!("ns {ns} replay {rep} denoms"), &got.2.denoms, &eager.2.denoms)?;
            if got.3 != 0 {
                return Err(format!("ns {ns} replay {rep}: error word {:#x}", got.3));
            }
        }
        eprintln!("S2A3_R11 lb={} ns={ns} nodes={} replays=2 eager=match k2_counters=unchanged", c.rs.lb, g.nodes);
    }
    Ok(k)
}

/// The capture check fails closed: a host sync inside the region voids it,
/// and the stream works again after the failed end.
fn case_capture_voided() -> Result<usize, String> {
    let os = de(cap::OwnStream::new(), "stream")?;
    let s = os.st();
    let c = toy()?;
    let (sh, sc, _) = one_head(&c, 2, 0x5A3E_0006)?;
    let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
    de(ws.load_table(&c.tab.t, s), "table")?;
    de(ws.load_scores(&s2a3::field_scores(&sc), s), "scores")?;
    de(cap::begin(s), "begin")?;
    let b = ws.witness(0, s);
    let sy = s.sync();
    let a = cap::status(s);
    let g = cap::end(s);
    if b.is_err() || sy.is_ok() || g.is_ok() {
        return Err(format!("witness {:?} sync {sy:?} status {a:?} end ok {}", b.err(), g.is_ok()));
    }
    de(ws.begin_layer(s), "begin")?;
    de(ws.witness(0, s), "eager witness after a voided capture")?;
    let (_, want) = de(s2a3::host_head(&c.rs, &c.tab, 2, &sc), "host")?;
    let got = de(ws.head_out(0, s), "out")?;
    if de(ws.err_word(s), "err")? != 0 || got != want {
        return Err("after a voided capture: the output differs".into());
    }
    eprintln!("S2A3_R11 voided_by_sync sync_refused=1 end_refused=1 status={a:?} recovered=1");
    Ok(3)
}

fn case_verdict_after_cases() -> Result<usize, String> {
    slab::verdict()?;
    crate::gpu1to1::residency::verdict()?;
    eprintln!("S2A3_SLAB_VERDICT after_cases=ok");
    Ok(1)
}

// ---------------------------------------------------------------- fallback

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

#[cfg(feature = "gk_test")]
fn case_flag_off() -> Result<usize, String> {
    let c = toy()?;
    let (sh, sc, rl) = one_head(&c, 3, 0x5A3E_0007)?;
    let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
    s2a3::test_flag::set(Some(false));
    let v0: Vec<u64> = s2a3::KEYS.iter().map(|k| counts(k).visits()).collect();
    let none = s2a3::hook_witness(&mut ws, 0, &s2a3::field_scores(&sc)).is_none()
        && s2a3::hook_split(&mut ws, &[]).is_none()
        && s2a3::hook_push(&mut ws, &[], &[]).is_none();
    let out = s2a3::head(Some(&mut ws), 0, &c.rs, &c.tab, 3, &sc);
    let v1: Vec<u64> = s2a3::KEYS.iter().map(|k| counts(k).visits()).collect();
    s2a3::test_flag::set(None);
    if !none || v0 != v1 {
        return Err("flag off: the twin ran".into());
    }
    let want: Vec<Vec<u64>> = rl.heads[0].blocks.iter().map(r::block_stack).collect();
    let got = out.ok_or("flag off: no host output")?;
    first_diff("flag off stacks", &got.stacks, &want)
}

#[cfg(feature = "gk_test")]
fn case_faults() -> Result<usize, String> {
    use crate::gpu1to1::s2a3::{Stage, fault};
    let c = toy()?;
    let (sh, sc, _) = one_head(&c, 3, 0x5A3E_0008)?;
    let (_, want) = de(s2a3::host_head(&c.rs, &c.tab, 3, &sc), "host")?;
    let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
    de(ws.load_table(&c.tab.t, st()), "table")?;
    s2a3::test_flag::set(Some(true));
    let mut out = Ok(0);
    for stage in [Stage::Launch, Stage::Check, Stage::Download] {
        let c0 = counts(s2a3::KEY_WITNESS);
        fault::set(Some(stage));
        let got = s2a3::head(Some(&mut ws), 0, &c.rs, &c.tab, 3, &sc);
        fault::set(None);
        let c1 = counts(s2a3::KEY_WITNESS);
        let (d, f) = (c1.device - c0.device, c1.launch_failed - c0.launch_failed);
        if got.as_ref() != Some(&want) || (d, f) != (0, 1) {
            out = Err(format!("fault {stage:?}: device +{d} launch_failed +{f}, host bytes {}", got.as_ref() == Some(&want)));
            break;
        }
        if crate::gpu1to1::s2a3_ffi::clear_error() != 0 {
            out = Err(format!("{stage:?}: a stale CUDA error after the fallback"));
            break;
        }
        out = out.map(|k| k + 1);
    }
    if out.is_ok() {
        fault::set(Some(Stage::Alloc));
        let a = ExpWork::alloc(&sh);
        fault::set(None);
        if a.is_ok() {
            out = Err("the forced alloc fault was not seen".into());
        }
    }
    s2a3::test_flag::set(None);
    out
}

// ---------------------------------------------------------------- census

fn case_census() -> Result<usize, String> {
    let c = toy()?;
    let (sh, sc, rl) = one_head(&c, 4, 0x5A3E_0009)?;
    let mut ws = de(ExpWork::alloc(&sh), "alloc")?;
    let s = st();
    de(ws.load_table(&c.tab.t, s), "table")?;
    de(ws.begin_layer(s), "begin")?;
    let c0: Vec<_> = s2a3::KEYS.iter().map(|k| counts(k)).collect();
    s2a3::test_flag::set(Some(true));
    let o = s2a3::hook_witness(&mut ws, 0, &s2a3::field_scores(&sc));
    let re: Vec<E2w> = rl.re[0].iter().map(|&e| w(e)).collect();
    let p = s2a3::hook_split(&mut ws, &re);
    let rho: Vec<Vec<E2w>> = rl.rho[0].iter().map(|v| v.iter().map(|&e| w(e)).collect()).collect();
    let beta: Vec<(E2w, E2w)> = rl.beta[0].iter().map(|&(a, b)| (w(a), w(b))).collect();
    let y = s2a3::hook_push(&mut ws, &rho, &beta);
    s2a3::test_flag::set(None);
    let c1: Vec<_> = s2a3::KEYS.iter().map(|k| counts(k)).collect();
    let mut k = 0;
    let want: Vec<Vec<u64>> = rl.heads[0].blocks.iter().map(r::block_stack).collect();
    match o {
        Some(Ok(o)) => k += first_diff("census stacks", &o.stacks, &want)?,
        x => return Err(format!("hook_witness {:?}", x.map(|r| r.err()))),
    }
    let vb: Vec<E2w> = rl.heads[0].blocks.iter().map(|b| w(r::v_block(4, b, &rl.re[0]))).collect();
    match p {
        Some(Ok(p)) => k += first_diff("census parts", &p, &vb)?,
        x => return Err(format!("hook_split {:?}", x.map(|r| r.err()))),
    }
    if y != Some(Ok(())) {
        return Err(format!("hook_push {y:?}"));
    }
    for (i, key) in s2a3::KEYS.iter().enumerate() {
        let d = (c1[i].device - c0[i].device, c1[i].launch_failed - c0[i].launch_failed, c1[i].not_resident - c0[i].not_resident);
        eprintln!("S2A3_CENSUS {key} device=+{} launch_failed=+{} not_resident=+{}", d.0, d.1, d.2);
        if d != (1, 0, 0) {
            return Err(format!("census {key} {d:?}, want (1, 0, 0)"));
        }
        k += 1;
    }
    Ok(k)
}

// ---------------------------------------------------------------- runner

fn run_table(name: &str, t: &[Case]) {
    assert!(!t.is_empty(), "s2a3: no {name} cases");
    let mut fails = Vec::new();
    let mut total = 0;
    for (case, f) in t {
        let t0 = std::time::Instant::now();
        match f() {
            Ok(k) => {
                total += k;
                eprintln!("[S2A3-GK] {name} {case} ok elements={k} {:.2}s", t0.elapsed().as_secs_f64());
            }
            Err(e) => {
                eprintln!("[S2A3-GK] {name} {case} FAIL {e}");
                fails.push(format!("{case}: {e}"));
            }
        }
    }
    println!("GK_CASES {total}");
    assert!(fails.is_empty(), "s2a3 {name}: {} failed:\n{}", fails.len(), fails.join("\n"));
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a3_gk_edges() {
    run_table("edges", CASES);
}

#[cfg(feature = "gk_test")]
#[test]
fn s2a3_gk_fallback() {
    run_table("fallback", FALLBACK);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a3_census_fires() {
    run_table("census", CENSUS);
}
