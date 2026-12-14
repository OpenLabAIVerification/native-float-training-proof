//! Full-layer exp tests: the exp argument as the harness prover and
//! `verify_layer` run it, then per block the E5 consumer of today's call
//! site and the scores matmul. Shapes: the D1 KAT shapes (scores from the
//! KAT file) and one shape whose scores are a real `Q K^T`.
//!
//! Each block's scores matmul runs right after its E5, on the same chain,
//! before the next block's E2 (spec 9.7 R-f (1), the proof's order). Every
//! input of an E5 claim is absorbed before the first matmul challenge.
//! Under field_k3: forgery and refusal tests with controls, no KAT (the R_E
//! points are a fixed-seed draw over 3 coordinates, not D1's).

use super::*;
use crate::cast_exact_ref::exp as d1;
use crate::fasr_next::cast_exact::{BodyEvent, verify_layer_hooked};
use crate::fasr_next::fs::Tag;
use crate::fasr_next::harness::prove_layer_hooked;
use crate::fasr_next::site::suspend;
use crate::fasr_next::sumcheck::verify_rounds;
use crate::matmul::EvalClaim;
use crate::resident::attn::sound::{block_point, causal_mask_mle};
use crate::resident::reduce::{MatmulReduceProof, verify_matmul_reduce};
use crate::sumcheck_ext::{SumcheckExtProof, interp3};
use crate::transcript::Transcript;
use std::collections::HashMap;

/// The port field: GF(p^2) by default, GF(p^3) under field_k3 (1 field per run).
type E = crate::goldilocks::Ext;

/// D1 KAT file (sha256 5478f702); `FASR_EXP_KAT` overrides it.
const KAT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/fasr_next/harness/exp_tests/kats_exp_v122.txt"
);
/// `CAUSAL_MASK_MAGNITUDE_LOG2`.
const M26: u32 = 26;

fn kat() -> HashMap<String, String> {
    let path = std::env::var("FASR_EXP_KAT").unwrap_or_else(|_| KAT.to_string());
    let text = std::fs::read_to_string(&path).expect("KAT file");
    let mut m = HashMap::new();
    for l in text.lines() {
        if let Some(rest) = l.strip_prefix("## ") {
            let (k, v) = rest.split_once(": ").unwrap();
            m.insert(format!("{k} HEADER"), v.to_string());
        } else if !l.starts_with('#') {
            if let Some((k, v)) = l.split_once(": ") {
                m.insert(k.to_string(), v.to_string());
            }
        }
    }
    m
}

fn pt_of(s: &str) -> Vec<E> {
    let b: Vec<u8> = (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    b.chunks(16)
        .map(|w| {
            let c: Vec<B> = w
                .chunks(8)
                .map(|x| B::from(u64::from_le_bytes(x.try_into().unwrap())))
                .collect();
            E::from_coords(&c).unwrap()
        })
        .collect()
}

/// One exp shape: statement, witness, the raw scores and the dense claims.
struct Shape {
    name: String,
    ns: usize,
    nd: usize,
    f: u32,
    st: LayerStmt,
    ew: ExpWitness,
    tab: std::sync::Arc<[u64]>,
    scores: Vec<Vec<i64>>,
    claims: Vec<CastClaim<E>>,
}

fn cfg_of(v: &[u32]) -> d1::ExpCfg {
    d1::ExpCfg {
        digit_bits: v[0],
        num_digits: v[1],
        frac_bits: v[2],
        out_frac_bits: v[3],
    }
}

/// Exp statement and witness from raw scores, by the first author's builder.
fn build_exp(
    cfg: d1::ExpCfg,
    tab: &d1::TabExp,
    ns: usize,
    nd: usize,
    scores: &[Vec<i64>],
) -> Result<(ExpLayer, ExpWitness), d1::ExpRefuse> {
    let sh = d1::ExpShape::new(cfg, nd, tab.lb)?;
    let hws: Vec<d1::HeadWitness> = scores
        .iter()
        .map(|s| d1::build_head(&sh, tab, ns, s))
        .collect::<Result<_, _>>()?;
    let ex = ExpLayer {
        log_s: ns,
        depth: d1::BLOCK_DEPTH,
        lb: sh.lb,
        hb: sh.hb,
        span: sh.span,
        frac: cfg.frac_bits,
        max_d: 1 << 32,
        tab: tab.t.iter().map(|&v| B::from(v)).collect(),
        d: hws
            .iter()
            .map(|hw| hw.blocks.iter().map(|w| w.denom.clone()).collect())
            .collect(),
    };
    let to_b = |m: i64| B::from(crate::cast_exact_ref::to_field(m as i128));
    let heads = hws
        .iter()
        .map(|hw| ExpHeadWit {
            smax: hw.smax.iter().map(|&m| to_b(m)).collect(),
            blocks: hw
                .blocks
                .iter()
                .map(|w| ExpBlockWit {
                    lo: w.lo.clone(),
                    hi: w.hi.clone(),
                    att: w.att.clone(),
                    a: w.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect(),
                    bz: w.hi.iter().map(|&i| B::from((i == 0) as u64)).collect(),
                })
                .collect(),
        })
        .collect();
    Ok((ex, ExpWitness { heads }))
}

/// Witness and statement from raw scores, by the first author's builder.
fn build(
    name: &str,
    cfg: d1::ExpCfg,
    tab: &d1::TabExp,
    ns: usize,
    nd: usize,
    scores: Vec<Vec<i64>>,
    r_e: Vec<Vec<E>>,
) -> Result<Shape, d1::ExpRefuse> {
    let (ex, ew) = build_exp(cfg, tab, ns, nd, &scores)?;
    let mut st = stmt(ex, 0);
    st.layer = 0;
    let claims = claims_at(&st, &ew, &r_e);
    Ok(Shape {
        name: name.into(),
        ns,
        nd,
        f: cfg.frac_bits,
        st,
        ew,
        tab: std::sync::Arc::from(tab.t.as_slice()),
        scores,
        claims,
    })
}

/// The dense exp claims `(r_e, e~(r_e))` of the witness.
fn claims_at(st: &LayerStmt, ew: &ExpWitness, r_e: &[Vec<E>]) -> Vec<CastClaim<E>> {
    let ex = st.exp.as_ref().unwrap();
    (0..ew.heads.len())
        .map(|h| CastClaim {
            y: mle(&lift::<E>(&exp_prove::dense_e(ex, &ew.heads[h])), &r_e[h]),
            r_out: r_e[h].clone(),
        })
        .collect()
}

fn cached_tab_exp(cfg: d1::ExpCfg) -> d1::TabExp {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<Vec<(d1::ExpCfg, d1::TabExp)>>> = OnceLock::new();
    {
        let g = CACHE.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
        if let Some((_, t)) = g.iter().find(|(c, _)| *c == cfg) {
            return t.clone();
        }
    }
    let t = d1::TabExp::build(&d1::ExpTables::build(cfg).unwrap()).unwrap();
    // Keep only toy tables cached so 2^25 EXPC tables drop before FT peaks.
    if t.lb <= 16 {
        let mut g = CACHE.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
        if !g.iter().any(|(c, _)| *c == cfg) {
            g.push((cfg, t.clone()));
        }
    }
    t
}

fn kat_shape(
    k: &HashMap<String, String>,
    name: &str,
    tab: Option<&d1::TabExp>,
) -> (Shape, d1::TabExp) {
    let hdr = &k[&format!("{name} HEADER")];
    let num = |key: &str| -> usize {
        let i = hdr.find(key).unwrap() + key.len();
        hdr[i..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let (ns, nh, nd) = (num("ns = "), num("H = "), num("nd = "));
    let cfgv: Vec<u32> = k[&format!("{name} CFG (db, nd, frac, out)")]
        .trim_matches(|c| c == '(' || c == ')')
        .split(", ")
        .map(|x| x.parse().unwrap())
        .collect();
    let cfg = cfg_of(&cfgv);
    let tab = match tab {
        Some(t) if t.cfg == cfg => t.clone(),
        _ => cached_tab_exp(cfg),
    };
    let scores: Vec<Vec<i64>> = (0..nh)
        .map(|h| {
            k[&format!("{name} H{h} SCORES (i 2^ns + j)")]
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect()
        })
        .collect();
    let r_e = (0..nh).map(|h| r_e_of(k, name, h, ns)).collect();
    let s = build(name, cfg, &tab, ns, nd, scores, r_e).expect("KAT shape builds");
    let ex = s.st.exp.as_ref().unwrap();
    println!(
        "CONFIG {name}: S = {}, H = {nh}, nd {nd}, f {}, LB {}, HB {}, span {}, RT {}",
        1usize << ns,
        ex.frac,
        ex.lb,
        ex.hb,
        ex.span,
        s.st.rt
    );
    (s, tab)
}

/// The R_E claim points: the D1 KAT's at k = 2; at k = 3 a fixed-seed draw
/// over all 3 coordinates (2-coordinate points would leave c2 = 0).
fn r_e_of(k: &HashMap<String, String>, name: &str, h: usize, ns: usize) -> Vec<E> {
    if E::DEGREE == 2 {
        return pt_of(&k[&format!("{name} H{h} R_E (col bits, then row bits)")]);
    }
    let seed = name.bytes().fold(0x4b33_u64, |a, b| a.wrapping_mul(131).wrapping_add(u64::from(b)));
    let p = pts::<E>(seed.wrapping_add(h as u64), 2 * ns);
    full_coords(&p).expect("k = 3 R_E point");
    p
}

/// At k = 3 the coordinates c1 and c2 of every point are nonzero.
fn full_coords<C: ChallengeField>(p: &[C]) -> Result<(), String> {
    let zero = B::from(0u64);
    match p.iter().position(|x| {
        let c = x.coords();
        c.len() == 3 && (c[1] == zero || c[2] == zero)
    }) {
        Some(i) => Err(format!("point coordinate {i}: c1 or c2 is zero")),
        None => Ok(()),
    }
}

/// D-3 control: k = 3 points pass the check; the same point with c2 = 0 fails.
#[test]
fn k3_claim_points_use_3_coordinates_and_a_c2_zero_point_is_caught() {
    use crate::fasr_next::field::gl3::Gl3;
    let p = pts::<Gl3>(0x4b33, 12);
    let mut m = p.clone();
    let c = m[5].coords();
    m[5] = Gl3::from_coords(&[c[0], c[1], B::from(0u64)]).unwrap();
    let (ok, bad) = (full_coords(&p), full_coords(&m));
    println!("D-3 control: E is GF(p^{}); honest {ok:?}; c2 = 0 at coordinate 5: {bad:?}", E::DEGREE);
    assert_eq!(E::DEGREE, if cfg!(feature = "field_k3") { 3 } else { 2 }, "E is the build's port field");
    assert_eq!(ok, Ok(()));
    assert_eq!(bad, Err("point coordinate 5: c1 or c2 is zero".to_string()));
}

// ---- the scores matmul: today's `Q K^T` reduction

/// `Q` (`S x 2^kv`, element `k + 2^kv i`) and `K^T` (`2^kv x S`, element
/// `j + S k`) over the field, with `Q K^T = score 2^-f c_inv` entry by entry.
struct Mats {
    kv: usize,
    q: Vec<E>,
    kt: Vec<E>,
}

/// `c_scale = 2^-(nd / 2)`, as `c_scale_spec`.
fn c_scale(nd: usize) -> B {
    crate::wide::pow2::<B>(-((nd / 2) as i32))
}

/// `2^-(f - nd/2)`: the factor from a raw score to `Q K^T`.
fn qk_unit(f: u32, nd: usize) -> E {
    requant::pow2::<E>(-(f as i64 - (nd / 2) as i64))
}

/// `Q` the identity on the first `S` columns, `K^T` the scaled scores.
fn mats_selector(s: &Shape, h: usize) -> Mats {
    let sz = 1usize << s.ns;
    let kv = s.nd.max(s.ns);
    let w = 1usize << kv;
    let unit = qk_unit(s.f, s.nd);
    let mut q = vec![E::from(0u64); sz * w];
    let mut kt = vec![E::from(0u64); w * sz];
    for i in 0..sz {
        q[i + w * i] = E::from(1u64);
    }
    for k in 0..sz {
        for j in 0..sz {
            kt[j + sz * k] = embed::<E>(s.scores[h][k * sz + j] as i128) * unit;
        }
    }
    Mats { kv, q, kt }
}

/// `Q` and `K` from integer matrices (`S x 2^nd` each, row-major).
fn mats_qk(ns: usize, nd: usize, f: u32, qi: &[i64], ki: &[i64]) -> Mats {
    let (sz, w) = (1usize << ns, 1usize << nd);
    let unit = qk_unit(f, nd);
    let q = qi.iter().map(|&v| embed::<E>(v as i128)).collect();
    let mut kt = vec![E::from(0u64); w * sz];
    for j in 0..sz {
        for k in 0..w {
            kt[j + sz * k] = embed::<E>(ki[j * w + k] as i128) * unit;
        }
    }
    Mats { kv: nd, q, kt }
}

/// The E5 consumer of today's call site: lift to the dense point,
/// subtract `causal_mask_mle`, scale by `c_inv`.
fn consume(ns: usize, nd: usize, blk: (usize, usize, usize), sc: &EvalClaim<E>) -> EvalClaim<E> {
    let point = block_point(ns, blk, &sc.point);
    let mask_at = causal_mask_mle(ns, &point);
    let c_inv = E::from_base(c_scale(nd).inverse().unwrap());
    EvalClaim {
        value: (sc.value - mask_at) * c_inv,
        point,
    }
}

/// What the consumer reads as the E5 value: `v5` as sent, or one of the 2
/// R-g forgeries formed from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum E5 {
    V5,
    /// The bracket `smax~ - lo~ - 2^LB hi~ + OFF mm~` alone.
    Bracket,
    /// The bracket times `2^-f`, without `- 2^26 mm~`.
    NoMask,
}

fn e5_as(s: &Shape, how: E5) -> impl Fn(usize, &EvalClaim<E>) -> E + '_ {
    move |b, sc| {
        let mm = mask_mle(s.st.exp.as_ref().unwrap().blocks()[b], &sc.point);
        let no_mask = sc.value + requant::pow2::<E>(M26 as i64) * mm;
        match how {
            E5::V5 => sc.value,
            E5::NoMask => no_mask,
            E5::Bracket => no_mask * requant::pow2::<E>(s.f as i64),
        }
    }
}

/// One `FORGERY` line: the full-layer verdict of a forgery at block `b`.
fn forgery_line(name: &str, r: &Run, b: usize) -> bool {
    let ok = tamper_refused_at_matmul(r, 0, b);
    let v = if ok {
        format!("REJECTED at the scores matmul of block (h 0, b {b}); slice ACCEPT")
    } else if all_accept(r) {
        "ACCEPTED".to_string()
    } else {
        "NOT AT THE EXPECTED SITE (see FULL lines)".to_string()
    };
    println!("FORGERY {name} (full layer): {v}");
    ok
}

/// One R-g forgery (`Bracket` or `NoMask`) on the honest witness: must pass
/// the slice and fail at the scores matmul of block `(0, 0)`, where `mm~ != 0`.
fn rg_forgery_one(s: &Shape, mats: &[Mats], how: E5) -> Vec<String> {
    let mut fails = Vec::new();
    let name = format!("{} R-g forgery {how:?}", s.name);
    let e5 = e5_as(s, how);
    let (r, k) = run_full_all_and_kill(s, &s.ew, mats, &e5, Cheat::default());
    print_run(&name, &r);
    if !forgery_line(&name, &r, 0) {
        fails.push(name.clone());
    }
    if !report_binder_kill(&k, &name) {
        fails.push(format!("{name} kill"));
    }
    fails
}

/// The 2 R-g forgeries on the honest witness: each must pass the slice and
/// fail at the scores matmul of block `(0, 0)`, where `mm~ != 0`.
fn rg_forgeries(s: &Shape, mats: &[Mats]) -> Vec<String> {
    let mut fails = Vec::new();
    for how in [E5::Bracket, E5::NoMask] {
        fails.extend(rg_forgery_one(s, mats, how));
    }
    fails
}

/// How the matmul prover behaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mm {
    /// Rounds from the true `Q`, `K`.
    Honest,
    /// Each round shifted by a constant so its sum meets the running claim.
    Shift,
    /// `Shift`, and the `Q` final set so the product check passes.
    ShiftFinal,
}

/// One matmul challenge source: the D2 chain or today's transcript.
trait MmChan {
    fn round(&mut self, rp: &[E; 3]) -> E;
}

struct D2Chan<'a, F: FsChain>(&'a mut F);

impl<F: FsChain> MmChan for D2Chan<'_, F> {
    fn round(&mut self, rp: &[E; 3]) -> E {
        absorb_ext(self.0, SC_ROUND, &rp[..]);
        E::challenge(self.0, SC_CH)
    }
}

struct PortChan<'a>(&'a mut Transcript);

impl MmChan for PortChan<'_> {
    fn round(&mut self, rp: &[E; 3]) -> E {
        crate::sumcheck_ext::absorb_ext(self.0, rp);
        crate::goldilocks::challenge_goldilocks2(self.0)
    }
}

struct MmProof {
    rounds: Vec<[E; 3]>,
    a_final: E,
    b_final: E,
    /// The round challenges (prover side; never sent).
    kpt: Vec<E>,
}

/// The rows of `Q` folded at `r_i` and the columns of `K^T` at `r_j`.
fn fold_ab(m: &Mats, ns: usize, pt: &[E]) -> (Vec<E>, Vec<E>) {
    let (sz, w) = (1usize << ns, 1usize << m.kv);
    let (ej, ei) = (eq_table(&pt[..ns]), eq_table(&pt[ns..]));
    let mut a = vec![E::from(0u64); w];
    let mut b = vec![E::from(0u64); w];
    for k in 0..w {
        for i in 0..sz {
            a[k] += ei[i] * m.q[k + w * i];
        }
        for j in 0..sz {
            b[k] += ej[j] * m.kt[j + sz * k];
        }
    }
    (a, b)
}

fn prove_mm_exact(m: &Mats, ns: usize, cl: &EvalClaim<E>, how: Mm, ch: &mut dyn MmChan) -> (MmProof, bool) {
    let (mut a, mut b) = fold_ab(m, ns, &cl.point);
    let half = E::from(2u64).inverse().unwrap();
    let mut expected = cl.value;
    let mut exact = true;
    let mut rounds = Vec::with_capacity(m.kv);
    let mut kpt = Vec::with_capacity(m.kv);
    while a.len() > 1 {
        let h = a.len() / 2;
        let mut s = [E::from(0u64); 3];
        for y in 0..h {
            for (t, st) in s.iter_mut().enumerate() {
                let tt = E::from(t as u64);
                let av = a[2 * y] + tt * (a[2 * y + 1] - a[2 * y]);
                let bv = b[2 * y] + tt * (b[2 * y + 1] - b[2 * y]);
                *st += av * bv;
            }
        }
        let d = (expected - s[0] - s[1]) * half;
        if d != E::from(0u64) {
            exact = false;
        }
        if how != Mm::Honest {
            s.iter_mut().for_each(|v| *v += d);
        }
        let r = ch.round(&s);
        kpt.push(r);
        expected = interp3(&s, r);
        let fold = |t: &mut Vec<E>| {
            *t = t
                .chunks_exact(2)
                .map(|p| p[0] + r * (p[1] - p[0]))
                .collect()
        };
        fold(&mut a);
        fold(&mut b);
        rounds.push(s);
    }
    if expected != a[0] * b[0] || b[0] == E::from(0u64) {
        exact = false;
    }
    let a_final = match how {
        Mm::ShiftFinal => expected * b[0].inverse().unwrap(),
        _ => a[0],
    };
    (
        MmProof {
            rounds,
            a_final,
            b_final: b[0],
            kpt,
        },
        exact,
    )
}

fn prove_mm(m: &Mats, ns: usize, cl: &EvalClaim<E>, how: Mm, ch: &mut dyn MmChan) -> MmProof {
    prove_mm_exact(m, ns, cl, how, ch).0
}

/// `Q~` and `K^T~` at the matmul's operand points. This is the oracle PCS
/// opening of the operands (as every opening in this harness); in the
/// proof the `q` join and the `q_roped` cast bind `Q` (verdict "oracle").
fn operand_check(m: &Mats, a: &EvalClaim<E>, b: &EvalClaim<E>) -> Result<(), String> {
    if mle(&m.q, &a.point) != a.value {
        return Err("Q claim (operand oracle)".into());
    }
    if mle(&m.kt, &b.point) != b.value {
        return Err("K claim (operand oracle)".into());
    }
    Ok(())
}

/// Counts `sc/round` frames, to name the matmul round that refused.
struct Count<'a, F: FsChain>(&'a mut F, usize);

impl<F: FsChain> FsChain for Count<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.1 += (tag == SC_ROUND) as usize;
        self.0.absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        self.0.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.0.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.0.digest()
    }
}

/// The scores matmul of one block on the D2 chain, in place.
fn mm_d2_one<F: FsChain>(
    m: &Mats,
    ns: usize,
    (h, b): (usize, usize),
    cl: &EvalClaim<E>,
    pr: &MmProof,
    ch: &mut F,
) -> Result<(), String> {
    let rounds: Vec<Vec<E>> = pr.rounds.iter().map(|r| r.to_vec()).collect();
    clear_reject();
    let mut cc = Count(ch, 0);
    let Some((kpt, want)) = verify_rounds(cl.value, m.kv, 2, &rounds, &mut cc) else {
        return Err(format!(
            "block (h {h}, b {b}): {:?} in round {} of the scores matmul",
            last_reject(),
            cc.1.saturating_sub(1)
        ));
    };
    if want != pr.a_final * pr.b_final {
        return Err(format!("block (h {h}, b {b}): scores matmul final product"));
    }
    let (r_j, r_i) = cl.point.split_at(ns);
    let a = EvalClaim {
        point: kpt.iter().chain(r_i).copied().collect(),
        value: pr.a_final,
    };
    let bb = EvalClaim {
        point: r_j.iter().chain(&kpt).copied().collect(),
        value: pr.b_final,
    };
    operand_check(m, &a, &bb).map_err(|e| format!("block (h {h}, b {b}): {e}"))
}

/// The same matmul through today's `verify_matmul_reduce`, unchanged, on a
/// side transcript seeded with the chain digest at this block.
fn mm_port_one(
    m: &Mats,
    ns: usize,
    (h, b): (usize, usize),
    cl: &EvalClaim<E>,
    how: Mm,
    seed: &[u8; 32],
) -> Result<(), String> {
    let new_t = || {
        let mut t = Transcript::new(b"fasr-d2-scores-mm");
        t.absorb_bytes(seed);
        t
    };
    let (mut pt, mut vt) = (new_t(), new_t());
    let pr = prove_mm(m, ns, cl, how, &mut PortChan(&mut pt));
    let r0 = pr.rounds[0][0] + pr.rounds[0][1] == cl.value;
    let mp = MatmulReduceProof {
        sumcheck: SumcheckExtProof {
            round_polys: pr.rounds,
        },
        a_final: pr.a_final,
        b_final: pr.b_final,
        mu_t: None,
        masked: None,
    };
    let Some((a, bb)) = verify_matmul_reduce(ns, m.kv, ns, cl, &mut vt, &mp) else {
        let why = if r0 {
            "a later round or the final product"
        } else {
            "round 0 sum"
        };
        return Err(format!(
            "block (h {h}, b {b}): verify_matmul_reduce None ({why})"
        ));
    };
    operand_check(m, &a, &bb).map_err(|e| format!("block (h {h}, b {b}): {e}"))
}

/// The verdict of one composed run.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Verdict {
    Accept,
    /// The slice refused: site, the verifier's last tags, `exp/batch` count.
    Slice(Option<Site>, String, usize),
    /// A block's scores matmul refused: block, D2-chain and port reasons.
    Matmul(usize, usize, String, String),
}

/// What a run turns off: a slice site (the matmuls keep all their checks)
/// or the matmul round-sum check (D2 chain; the port check is skipped).
#[derive(Clone, Copy, Debug, Default)]
struct Kill {
    slice: Option<Site>,
    binder: bool,
}

/// Prover modes, the slice prover's cheat, and the kill.
#[derive(Clone, Debug)]
struct Opts {
    modes: Vec<Mm>,
    cheat: Cheat,
    kill: Kill,
}

impl Opts {
    fn all() -> Self {
        Opts {
            modes: vec![Mm::Honest, Mm::Shift, Mm::ShiftFinal],
            cheat: Cheat::default(),
            kill: Kill::default(),
        }
    }
    fn honest_mm(cheat: Cheat, kill: Kill) -> Self {
        Opts {
            modes: vec![Mm::Honest],
            cheat,
            kill,
        }
    }
}

/// One layer run per matmul mode, in the proof's order (spec 9.7 R-f (1)):
/// each block's E5 claim goes through the call-site consumer and its
/// scores matmul runs at once, on the chain, before the next block's E2.
struct Run {
    modes: Vec<(Mm, Verdict)>,
    /// The verifier's event tags of the last mode (kind, tag).
    tags: Vec<(u8, &'static [u8])>,
}

fn run_full(
    s: &Shape,
    ew: &ExpWitness,
    mats: &[Mats],
    e5: &dyn Fn(usize, &EvalClaim<E>) -> E,
    o: &Opts,
) -> Run {
    run_full_t(s, ew, mats, e5, o, None)
}

/// What the prover half of one mode of [`run_full_t`] leaves for the verifier,
/// so a forgery, its kill, and any post-prove tamper (or honest Shift/ShiftFinal
/// when every matmul block has zero shift) share 1 proof.
struct FullLayerProved<'a> {
    s: &'a Shape,
    ew: &'a ExpWitness,
    mats: &'a [Mats],
    e5: &'a dyn Fn(usize, &EvalClaim<E>) -> E,
    how: Mm,
    cheat: Cheat,
    inner: Option<FullLayerInner>,
    state: (u128, u8, u64),
    asked: u128,
}

struct FullLayerInner {
    claims: Vec<CastClaim<E>>,
    ph: Phase1,
    proofs: Vec<MmProof>,
    proof: LayerProof<E>,
    p_digest: [u8; 32],
    mark: (usize, usize),
    exact_mm: bool,
}

fn run_full_prove<'a>(
    s: &'a Shape,
    ew: &'a ExpWitness,
    mats: &'a [Mats],
    e5: &'a dyn Fn(usize, &EvalClaim<E>) -> E,
    how: Mm,
    cheat: Cheat,
) -> FullLayerProved<'a> {
    let state = crate::fasr_next::site::mutation_state();
    crate::fasr_next::site::reset_on_asked();
    let inner = full_layer_prove_inner(s, ew, mats, e5, how, cheat);
    let asked = crate::fasr_next::site::on_asked();
    FullLayerProved {
        s,
        ew,
        mats,
        e5,
        how,
        cheat,
        inner: Some(inner),
        state,
        asked,
    }
}

fn full_layer_prove_inner(
    s: &Shape,
    ew: &ExpWitness,
    mats: &[Mats],
    e5: &dyn Fn(usize, &EvalClaim<E>) -> E,
    how: Mm,
    cheat: Cheat,
) -> FullLayerInner {
    let st = &s.st;
    let mut claims = s.claims.clone();
    if let Some((h, add)) = cheat.exp_claim_add {
        claims[h].y += E::from(add);
    }
    let ex = st.exp.as_ref().unwrap();
    let blocks = ex.blocks();
    let eat = |b: usize, c: &EvalClaim<E>| {
        let v = EvalClaim {
            point: c.point.clone(),
            value: e5(b, c),
        };
        consume(s.ns, s.nd, blocks[b], &v)
    };
    let mut ph = phase1_c(st, &[], &[], Some(ew), &cheat);
    let mut pch = chain_for(E::FIELD_ID, st.policy);
    if cheat.exp_order == ExpOrder::IndexRootLate {
        let ids = ph.exp_ids.clone();
        absorb_p2_skip(st, &ph, &ids, &mut pch);
    } else {
        absorb_p2(st, &ph, &mut pch);
    }
    let mut proofs: Vec<MmProof> = Vec::new();
    let mut exact_mm = how == Mm::Honest;
    let mut phook = |ev: BodyEvent<'_, E>, ch: &mut dyn FsChain| {
        if let BodyEvent::ExpBlock(h, b, c) = ev {
            let mut ch = ch;
            let (mp, ex_ok) = prove_mm_exact(&mats[h], s.ns, &eat(b, c), how, &mut D2Chan(&mut ch));
            exact_mm &= ex_ok;
            proofs.push(mp);
        }
    };
    let proof = prove_layer_hooked(
        st,
        &mut ph,
        &[],
        &[],
        Some(ew),
        &[],
        &[],
        &claims,
        cheat,
        &mut pch,
        &mut phook,
    );
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    FullLayerInner {
        claims,
        ph,
        proofs,
        proof,
        p_digest,
        mark,
        exact_mm,
    }
}

impl FullLayerProved<'_> {
    fn exact_mm(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.exact_mm)
    }

    fn verify_one(
        &mut self,
        how: Mm,
        kill: Kill,
        tamper: Option<XTamper<E>>,
        t0: std::time::Instant,
    ) -> (Verdict, Vec<(u8, &'static [u8])>) {
        let now = crate::fasr_next::site::mutation_state();
        let (t, a) = (self.state.1, self.state.2);
        let reuse = now.1 == t && now.2 == a && (now.0 ^ self.state.0) & self.asked == 0;
        if !reuse {
            self.inner = None;
            *self = run_full_prove(self.s, self.ew, self.mats, self.e5, self.how, self.cheat);
        }
        let (s, mats, e5) = (self.s, self.mats, self.e5);
        let st = &s.st;
        let blocks = st.exp.as_ref().unwrap().blocks();
        let eat = |b: usize, c: &EvalClaim<E>| {
            let v = EvalClaim {
                point: c.point.clone(),
                value: e5(b, c),
            };
            consume(s.ns, s.nd, blocks[b], &v)
        };
        let FullLayerInner {
            claims,
            ph,
            proofs,
            proof: proof0,
            p_digest,
            mark,
            ..
        } = self.inner.as_mut().expect("the prover half");
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let mut proof = proof0.clone();
        let (mut vcl, mut vst) = (claims.clone(), st.clone());
        if let Some(t) = tamper {
            t(&mut proof, &mut vcl, &mut vst);
        }
        let edit = ORACLE_EDIT.with(|e| e.get());
        if let Some((id, x)) = edit {
            ph.oracle.msgs.get_mut(&id).expect("an edited commitment exists").0[x] += B::from(1u64);
        }
        let mut vch = RecordingChain::new(chain_for(E::FIELD_ID, st.policy));
        absorb_p2(st, ph, &mut vch);
        let (mut k, mut mm_err) = (0usize, None);
        let mut vhook = |ev: BodyEvent<'_, E>, ch: &mut dyn FsChain| -> Option<()> {
            let BodyEvent::ExpBlock(h, b, c) = ev else {
                return Some(());
            };
            let cl = eat(b, c);
            let _keep = kill.slice.map(|_| suspend());
            let _off = kill.binder.then(|| mutate(Site::ScRoundSum));
            let port = if kill.binder {
                Ok(())
            } else {
                mm_port_one(&mats[h], s.ns, (h, b), &cl, how, &ch.digest())
            };
            let mut ch = ch;
            let d2 = mm_d2_one(&mats[h], s.ns, (h, b), &cl, &proofs[k], &mut ch);
            k += 1;
            if d2.is_ok() && port.is_ok() {
                return Some(());
            }
            let why = |r: Result<(), String>| r.err().unwrap_or_else(|| "ACCEPT".into());
            mm_err = Some(Verdict::Matmul(h, b, why(d2), why(port)));
            None
        };
        let _slice = kill.slice.map(mutate);
        clear_reject();
        let r = verify_layer_hooked(
            &vst,
            &[],
            &[],
            &vcl,
            &proof,
            &mut vch,
            &mut ph.oracle,
            &mut vhook,
        );
        if let Some((id, x)) = edit {
            ph.oracle.msgs.get_mut(&id).expect("an edited commitment exists").0[x] -= B::from(1u64);
        }
        let v = match (r, mm_err) {
            (Some(_), _) => {
                assert_eq!(*p_digest, vch.digest(), "layer transcripts agree");
                Verdict::Accept
            }
            (None, Some(m)) => m,
            (None, None) => {
                let nb = vch.events.iter().filter(|e| e.tag == b"exp/batch").count();
                Verdict::Slice(last_reject(), last_tags(&vch.events), nb)
            }
        };
        println!(
            "FULL   layer run {how:?} {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        let tags = vch.events.iter().map(|e| (e.kind, e.tag)).collect();
        (v, tags)
    }

    fn verify_run(&mut self, kill: Kill, tamper: Option<XTamper<E>>) -> Run {
        let t0 = std::time::Instant::now();
        let (v, tags) = self.verify_one(self.how, kill, tamper, t0);
        Run {
            modes: vec![(self.how, v)],
            tags,
        }
    }
}

/// Run all 3 matmul modes (`Honest`, `Shift`, `ShiftFinal`) plus the binder-off
/// kill on `Mm::Honest`, keeping at most one `Phase1` live at a time so peak
/// RAM stays at single-prove level (~10.7 GiB on EXPC) while reusing the honest
/// proof for the kill (and for Shift/ShiftFinal whenever `exact_mm()` holds).
fn run_full_all_and_kill(
    s: &Shape,
    ew: &ExpWitness,
    mats: &[Mats],
    e5: &dyn Fn(usize, &EvalClaim<E>) -> E,
    cheat: Cheat,
) -> (Run, Run) {
    let mut run = Run {
        modes: Vec::new(),
        tags: Vec::new(),
    };
    let t0 = std::time::Instant::now();
    let mut hp = run_full_prove(s, ew, mats, e5, Mm::Honest, cheat);
    let (v, tags) = hp.verify_one(Mm::Honest, Kill::default(), None, t0);
    run.modes.push((Mm::Honest, v));
    run.tags = tags;
    let exact = hp.exact_mm();
    let kill_run = hp.verify_run(Kill { slice: None, binder: true }, None);
    if exact {
        for how in [Mm::Shift, Mm::ShiftFinal] {
            let t0 = std::time::Instant::now();
            let (v, tags) = hp.verify_one(how, Kill::default(), None, t0);
            run.modes.push((how, v));
            run.tags = tags;
        }
        drop(hp);
    } else {
        // Drop the Honest Phase1 before proving Shift / ShiftFinal to halve peak RAM.
        drop(hp);
        for how in [Mm::Shift, Mm::ShiftFinal] {
            let t0 = std::time::Instant::now();
            let mut mp = run_full_prove(s, ew, mats, e5, how, cheat);
            let (v, tags) = mp.verify_one(how, Kill::default(), None, t0);
            run.modes.push((how, v));
            run.tags = tags;
        }
    }
    (run, kill_run)
}

/// [`run_full`] with a message tamper applied to what the verifier reads.
fn run_full_t(
    s: &Shape,
    ew: &ExpWitness,
    mats: &[Mats],
    e5: &dyn Fn(usize, &EvalClaim<E>) -> E,
    o: &Opts,
    tamper: Option<XTamper<E>>,
) -> Run {
    let mut run = Run {
        modes: Vec::new(),
        tags: Vec::new(),
    };
    let mut honest_exact: Option<FullLayerProved<'_>> = None;
    for &how in &o.modes {
        let t0 = std::time::Instant::now();
        let (v, tags) = if how != Mm::Honest && honest_exact.is_some() {
            honest_exact.as_mut().unwrap().verify_one(how, o.kill, tamper, t0)
        } else {
            let mut fp = run_full_prove(s, ew, mats, e5, how, o.cheat);
            let res = fp.verify_one(how, o.kill, tamper, t0);
            if how == Mm::Honest && fp.exact_mm() && o.modes.len() > 1 {
                honest_exact = Some(fp);
            }
            res
        };
        run.modes.push((how, v));
        run.tags = tags;
    }
    run
}

fn print_run(name: &str, r: &Run) {
    for (how, v) in &r.modes {
        let line = match v {
            Verdict::Accept => "full layer ACCEPT".to_string(),
            Verdict::Slice(site, at, nb) => {
                format!("verify_layer REJECT {site:?} ({at}; exp/batch #{nb})")
            }
            Verdict::Matmul(_, _, d2, port) => {
                format!(
                    "verify_layer ACCEPT up to the block; scores matmul D2 chain: REJECT {d2}; today's verifier: REJECT {port}"
                )
            }
        };
        println!("FULL {name}, prover {how:?}: {line}");
    }
}

/// The full layer accepts in every mode.
fn all_accept(r: &Run) -> bool {
    !r.modes.is_empty() && r.modes.iter().all(|(_, v)| *v == Verdict::Accept)
}

/// The expected refusals of a witness tamper at block `(h, b)`: the slice
/// accepts; the honest matmul refuses at round 0, the shifted one at the
/// final product, the shifted one with a fitted final at the `Q` claim.
fn tamper_refused_at_matmul(r: &Run, h: usize, b: usize) -> bool {
    let tag = format!("block (h {h}, b {b}): ");
    let want = |how: Mm| -> (String, String) {
        match how {
            Mm::Honest => (
                format!("{tag}Some(ScRoundSum) in round 0 of the scores matmul"),
                format!("{tag}verify_matmul_reduce None (round 0 sum)"),
            ),
            Mm::Shift => (
                format!("{tag}scores matmul final product"),
                format!("{tag}verify_matmul_reduce None (a later round or the final product)"),
            ),
            Mm::ShiftFinal => (
                format!("{tag}Q claim (operand oracle)"),
                format!("{tag}Q claim (operand oracle)"),
            ),
        }
    };
    !r.modes.is_empty()
        && r.modes.iter().all(|(how, v)| {
            let (d2, port) = want(*how);
            *v == Verdict::Matmul(h, b, d2, port)
        })
}

/// The agreement test's cell: the first unmasked `att = 0` cell of the
/// last block of head 0.
fn first_cell(s: &Shape) -> (usize, usize) {
    let ex = s.st.exp.as_ref().unwrap();
    let b = ex.blocks().len() - 1;
    let bw = &s.ew.heads[0].blocks[b];
    let mm = exp_prove::mask_col(ex.blocks()[b]);
    let x = (0..bw.lo.len())
        .find(|&x| canon(mm[x]) == 0 && bw.att[x] == 0)
        .unwrap();
    (b, x)
}

/// A cell of the last block of head 0: unmasked, `att = 0`, and either in
/// the `TabExp` zero tail (`hi = 0`, `TabExp[lo] = TabExp[lo ^ 1] = 0`) or
/// with `hi > 0`.
fn cell_of(hw: &d1::HeadWitness, tab: &[u64], zero_tail: bool) -> Option<(usize, usize)> {
    let b = hw.blocks.len() - 1;
    let w = &hw.blocks[b];
    (0..w.lo.len())
        .find(|&x| {
            let lo = w.lo[x] as usize;
            w.mm[x] == 0
                && w.att[x] == 0
                && if zero_tail {
                    w.hi[x] == 0 && tab[lo] == 0 && tab[lo ^ 1] == 0
                } else {
                    w.hi[x] > 0
                }
        })
        .map(|x| (b, x))
}

/// [`cell_of`] on a shape's own witness.
fn shape_cell(s: &Shape, zero_tail: bool) -> Option<(usize, usize)> {
    let ex = s.st.exp.as_ref().unwrap();
    let b = ex.blocks().len() - 1;
    let w = &s.ew.heads[0].blocks[b];
    let mm = exp_prove::mask_col(ex.blocks()[b]);
    (0..w.lo.len())
        .find(|&x| {
            let lo = w.lo[x] as usize;
            canon(mm[x]) == 0
                && w.att[x] == 0
                && if zero_tail {
                    w.hi[x] == 0 && s.tab[lo] == 0 && s.tab[lo ^ 1] == 0
                } else {
                    w.hi[x] > 0
                }
        })
        .map(|x| (b, x))
}

/// The `hi > 0` index tamper (`lo` flipped, `A` refit): the exp argument
/// cannot see it, the full layer must.
fn hi_tamper(
    s: &Shape,
    mats: &[Mats],
    e5: &dyn Fn(usize, &EvalClaim<E>) -> E,
    cell: (usize, usize),
) -> Option<String> {
    let name = format!("{} index tamper (hi > 0, A refit)", s.name);
    println!("FULL {name} cell: {}", describe(s, cell.0, cell.1));
    let r = run_full(s, &flip_lo(s, cell.0, cell.1, true), mats, e5, &Opts::all());
    print_run(&name, &r);
    (!forgery_line(&name, &r, cell.0)).then_some(name)
}

/// Describe a cell: block, row, column, `lo`, `hi`, `u`, `smax`, score.
fn describe(s: &Shape, b: usize, x: usize) -> String {
    let ex = s.st.exp.as_ref().unwrap();
    let (_, nc, row_lo) = ex.blocks()[b];
    let bw = &s.ew.heads[0].blocks[b];
    let (row, col) = (row_lo + (x >> nc), x & ((1 << nc) - 1));
    let lo = bw.lo[x];
    let u = lo + (bw.hi[x] << ex.lb);
    let sz = 1usize << s.ns;
    format!(
        "h 0, b {b}, x {x} (row {row}, col {col}): lo {lo}, hi {}, u {u}, TabExp[lo] {}, TabExp[lo^1] {}, att {}, score {}",
        bw.hi[x],
        s.tab[lo as usize],
        s.tab[(lo ^ 1) as usize],
        bw.att[x],
        s.scores[0][row * sz + col]
    )
}

/// The index tamper: bit 0 of `lo` at `(b, x)` of head 0; `A` kept (as the
/// agreement test) or set to `TabExp[lo ^ 1]`.
fn flip_lo(s: &Shape, b: usize, x: usize, refit_a: bool) -> ExpWitness {
    let mut w = s.ew.clone();
    let bw = &mut w.heads[0].blocks[b];
    bw.lo[x] ^= 1;
    if refit_a {
        bw.a[x] = B::from(s.tab[bw.lo[x] as usize]);
    }
    w
}

/// Honest run, then the tamper at `cell`; returns pass/fail per check.
fn honest_and_tamper(
    s: &Shape,
    mats: &[Mats],
    e5: &dyn Fn(usize, &EvalClaim<E>) -> E,
    cell: (usize, usize),
    refit_a: bool,
    label: &str,
) -> Vec<String> {
    let mut fails = Vec::new();
    let r = run_full(s, &s.ew, mats, e5, &Opts::all());
    print_run(&format!("{} honest", s.name), &r);
    if !all_accept(&r) {
        fails.push(format!("{} honest", s.name));
    }
    let (b, x) = cell;
    println!("FULL {} {label} cell: {}", s.name, describe(s, b, x));
    let fw = flip_lo(s, b, x, refit_a);
    let (r, k) = run_full_all_and_kill(s, &fw, mats, e5, Cheat::default());
    let name = format!("{} {label}", s.name);
    print_run(&name, &r);
    if !forgery_line(&name, &r, b) {
        fails.push(name.clone());
    }
    // Kill: with the matmul's round sum off the slice accepts to the end.
    if !report_binder_kill(&k, &name) {
        fails.push(format!("{name} kill"));
    }
    fails
}

/// Print and check the result of a binder-only kill run.
fn report_binder_kill(k: &Run, name: &str) -> bool {
    let ok = all_accept(k);
    println!(
        "KILL {name} (full layer), matmul round sum off: {} [{}]",
        if ok { "the full layer accepts (slice ACCEPT to the end)" } else { "UNEXPECTED" },
        kill_v(k)
    );
    ok
}

/// `s` with the witness `fw`, `D` restated from it and the dense claims at
/// the same `r_e`; the scores (the binder's truth) stay.
fn restated(s: &Shape, fw: &ExpWitness) -> Shape {
    let st = restate(&s.st, fw);
    let r_e: Vec<Vec<E>> = s.claims.iter().map(|c| c.r_out.clone()).collect();
    let claims = claims_at(&st, fw, &r_e);
    Shape {
        name: s.name.clone(),
        ns: s.ns,
        nd: s.nd,
        f: s.f,
        st,
        ew: fw.clone(),
        tab: std::sync::Arc::clone(&s.tab),
        scores: s.scores.clone(),
        claims,
    }
}

/// A KAT shape with a tie (`score = max`) and a near tie (`max - 1`)
/// planted in row 0 of the last block of head 0, rebuilt by the first
/// author's builder; and the class row of it.
fn planted_kat(s: &Shape, tab: &d1::TabExp) -> (Shape, e3_classes::Row) {
    let ex = s.st.exp.as_ref().unwrap();
    let b = ex.blocks().len() - 1;
    let (_, nc, row_lo) = ex.blocks()[b];
    let sz = 1usize << s.ns;
    let mut sc = s.scores.clone();
    let rowv = &mut sc[0][row_lo * sz..row_lo * sz + sz];
    let max = *rowv[..=row_lo].iter().max().unwrap();
    let star0 = rowv[..=row_lo].iter().position(|&v| v == max).unwrap();
    let mut others = (0..=row_lo).filter(|&c| c != star0);
    let (tie, near) = (others.next().unwrap(), others.next().unwrap());
    rowv[tie] = max;
    rowv[near] = max - 1;
    let r_e: Vec<Vec<E>> = s.claims.iter().map(|c| c.r_out.clone()).collect();
    let name = format!("{}-tie", s.name);
    let q = build(&name, tab.cfg, tab, s.ns, s.nd, sc, r_e).expect("planted shape builds");
    let bw = &q.ew.heads[0].blocks[b];
    let star = (0..1usize << nc).find(|&c| bw.att[c] == 1).unwrap();
    let tie = if star == tie { star0 } else { tie };
    let qx = q.st.exp.as_ref().unwrap();
    let u = |c: usize| bw.lo[c] + (bw.hi[c] << qx.lb);
    assert_eq!((u(star), u(tie), u(near)), (0, 0, 1), "planted cells");
    let row = e3_classes::Row {
        h: 0,
        b,
        r: 0,
        star,
        tie,
        near,
        masked: row_lo + 1,
    };
    (q, row)
}

/// One composed verdict line; `true` when `got` is what the class wants.
fn class_line(kind: &str, name: &str, ok: bool, r: &Run, what: &str) -> bool {
    let v = if ok {
        what.to_string()
    } else if all_accept(r) {
        "ACCEPTED".to_string()
    } else {
        "NOT AT THE EXPECTED SITE (see FULL lines)".to_string()
    };
    println!("{kind} {name} (full layer): {v}");
    ok
}

/// The E3 and row-max classes on the composed layer. `s` is a planted twin
/// (tie and near tie in `row`); `mats` hold its true scores.
fn e3_composed(s: &Shape, mats: &[Mats], row: e3_classes::Row) -> Vec<String> {
    e3_composed_sel(s, mats, row, None)
}

/// [`e3_composed`], or only class number `only` of `CLASSES`; the planted
/// twin runs with class 0 (or with all).
fn e3_composed_sel(s: &Shape, mats: &[Mats], row: e3_classes::Row, only: Option<usize>) -> Vec<String> {
    use e3_classes::{CLASSES, Class, Want, e3_violations, forge_class};
    let mut fails = Vec::new();
    let e5 = e5_as(s, E5::V5);
    let ex = s.st.exp.as_ref().unwrap();
    let flat = row.h * ex.blocks().len() + row.b;
    if only.map_or(true, |o| o == 0) {
        let r = run_full(s, &s.ew, mats, &e5, &Opts::all());
        print_run(&format!("{} planted twin", s.name), &r);
        if !all_accept(&r) {
            fails.push(format!("{} planted twin", s.name));
        }
    }
    for (ci, class) in CLASSES.into_iter().enumerate() {
        if !in_shard(ci) || only.is_some_and(|o| o != ci) {
            continue;
        }
        let fw = forge_class(ex, &s.ew, row, class);
        let fs = restated(s, &fw);
        let fex = fs.st.exp.as_ref().unwrap();
        let viol = e3_violations(fex, &fw, row.h, row.b);
        assert_eq!(viol, class.violations(), "{}", class.name());
        let name = format!("{} E3 {}", s.name, class.name());
        let mut check = |ok: bool, nm: &str| {
            if !ok {
                fails.push(nm.to_string());
            }
        };
        match class.want() {
            Want::E3 => {
                for adaptive in [false, true] {
                    let cheat = Cheat {
                        exp_fit: adaptive.then_some((row.h, row.b)),
                        ..Default::default()
                    };
                    let (site, at, how) = if adaptive {
                        (
                            Site::ExpFinal,
                            "last absorb sc/finals, last squeeze sc/ch",
                            "adaptive",
                        )
                    } else {
                        (
                            Site::ScRoundSum,
                            "last absorb sc/round, last squeeze exp/batch",
                            "honest",
                        )
                    };
                    let nm = format!("{name}, {how} continuation");
                    let mut fp = run_full_prove(&fs, &fs.ew, mats, &e5, Mm::Honest, cheat);
                    let r = fp.verify_run(Kill::default(), None);
                    print_run(&nm, &r);
                    let ok = matches!(&r.modes[0].1,
                        Verdict::Slice(Some(x), t, nb) if *x == site && t.starts_with(at) && *nb == 6 * (flat + 1));
                    let what = format!(
                        "REJECTED at {site:?} in block {flat} (slice site, before its matmul)"
                    );
                    check(class_line("FORGERY", &nm, ok, &r, &what), &nm);
                    // Kill: the slice site off, the matmuls live.
                    let kill = Kill {
                        slice: Some(site),
                        binder: false,
                    };
                    let k = fp.verify_run(kill, None);
                    print_run(&format!("{nm} kill"), &k);
                    let (ok, what) = if class == Class::MaskedAttU0 {
                        let ok = matches!(&k.modes[0].1, Verdict::Matmul(h, b, d2, _)
                            if (*h, *b) == (row.h, row.b) && d2.ends_with("in round 0 of the scores matmul"));
                        (
                            ok,
                            "with the site off the scores matmul still refuses (a 2nd defence)",
                        )
                    } else {
                        (
                            all_accept(&k),
                            "with the site off the full layer accepts (the only defence)",
                        )
                    };
                    println!(
                        "KILL {nm} (full layer), {site:?} off in the slice: {} [{}]",
                        if ok { what } else { "UNEXPECTED" },
                        kill_v(&k)
                    );
                    check(ok, &format!("{nm} kill"));
                }
            }
            Want::Ls => {
                let mut fp = run_full_prove(&fs, &fs.ew, mats, &e5, Mm::Honest, Cheat::default());
                let r = fp.verify_run(Kill::default(), None);
                print_run(&name, &r);
                let ok = matches!(
                    &r.modes[0].1,
                    Verdict::Slice(Some(Site::ExpLsIdentity), _, _)
                );
                check(
                    class_line("FORGERY", &name, ok, &r, "REJECTED at ExpLsIdentity"),
                    &name,
                );
                let kill = Kill {
                    slice: Some(Site::ExpLsIdentity),
                    binder: false,
                };
                let k = fp.verify_run(kill, None);
                let ok = all_accept(&k);
                println!(
                    "KILL {name} (full layer), ExpLsIdentity off: {} [{}]",
                    if ok {
                        "the full layer accepts (the only defence)"
                    } else {
                        "UNEXPECTED"
                    },
                    kill_v(&k)
                );
                check(ok, &format!("{name} kill"));
            }
            Want::Binder => {
                let (r, k) = run_full_all_and_kill(&fs, &fs.ew, mats, &e5, Cheat::default());
                print_run(&name, &r);
                check(forgery_line(&name, &r, row.b), &name);
                let ok = all_accept(&k);
                println!(
                    "KILL {name} (full layer), matmul round sum off: {} [{}]",
                    if ok {
                        "the full layer accepts (the matmul is the only defence)"
                    } else {
                        "UNEXPECTED"
                    },
                    kill_v(&k)
                );
                check(ok, &format!("{name} kill"));
            }
        }
    }
    fails
}

/// Where a composed class must be refused.
#[derive(Clone, Copy, Debug)]
enum Want2 {
    /// A slice site, with the verifier's last tags starting so.
    Slice(Site, &'static str),
    /// The scores matmul of block `(0, b)`, at its round 0.
    Matmul(usize),
}

/// The D2 exp classes of `exp_tests.rs` replayed on the composed layer in
/// the proof's order. Some sites move: a tamper that moves the E5 bracket
/// meets its block's scores matmul before the epilogue checks.
/// The composed exp classes over field `C`: name, restated shape, cheat,
/// message tamper, where it must be refused.
fn exp_cases<C: ChallengeField>(s: &Shape) -> Vec<Case<C>> {
    let ex = s.st.exp.as_ref().unwrap();
    let nbh = ex.blocks().len();
    let b = nbh - 1;
    let blk = ex.blocks()[b];
    let bw = &s.ew.heads[0].blocks[b];
    let mm = exp_prove::mask_col(blk);
    let free = |x: usize| canon(mm[x]) == 0 && bw.att[x] == 0;
    let lbm = 1u64 << ex.lb;
    let hi0 = (0..bw.lo.len()).find(|&x| {
        free(x)
            && bw.hi[x] == 0
            && bw.lo[x] + 1 < lbm
            && s.tab[bw.lo[x] as usize + 1] != s.tab[bw.lo[x] as usize]
    });
    let hip = (0..bw.lo.len()).find(|&x| free(x) && bw.hi[x] > 0);
    // Every shape must hold both cells: no class is skipped without a trace.
    let hi0 = Some(hi0.expect("a free hi = 0 cell where TabExp moves at lo + 1"));
    let hip = Some(hip.expect("a free hi > 0 cell"));
    let one = C::one();
    fn ep<C: ChallengeField>(p: &mut LayerProof<C>) -> &mut crate::fasr_next::exp::ExpProof<C> {
        p.exp.as_mut().unwrap()
    }
    let reps = if C::DEGREE == 2 { 2 } else { 1 };
    let ftw =
        s.st.epilogue_trees(reps)
            .iter()
            .position(|(_, t)| t.iter().any(|x| matches!(x, Tree::ExpWit { .. })))
            .unwrap();
    let sl = |site: Site, at: &'static str| Want2::Slice(site, at);
    const E3: &str = "last absorb sc/round, last squeeze exp/batch";
    const FTB: &str = "last absorb sc/round, last squeeze ft/batch";
    const TAB: &str = "last absorb sc/round, last squeeze ls/ip_batch";
    let mut cases: Vec<Case<C>> = Vec::new();
    let c = |f: &dyn Fn(&mut Cheat)| {
        let mut ch = Cheat::default();
        f(&mut ch);
        ch
    };
    // Build only this shard's cases (the runners skip the others) so a census
    // shard stays small.
    let next = std::cell::Cell::new(0usize);
    let keep = || {
        let i = next.get();
        next.set(i + 1);
        in_shard(100 + i)
    };
    let light = || Shape {
        name: s.name.clone(),
        ns: s.ns,
        nd: s.nd,
        f: s.f,
        st: LayerStmt {
            layer: s.st.layer,
            rt: s.st.rt,
            policy: s.st.policy,
            casts: Vec::new(),
            reqs: Vec::new(),
            exp: None,
            c2p: false,
            version: zkml_verifier::fasr_next::STMT_V2,
        },
        ew: ExpWitness { heads: Vec::new() },
        tab: std::sync::Arc::from([]),
        scores: Vec::new(),
        claims: Vec::new(),
    };
    let same = || if keep() { restated(s, &s.ew) } else { light() };
    // Pushforwards, split, claim, weight point, order (Cheat).
    for (nm, ch, w) in [
        (
            "pushforward Y_lo[3] + 1",
            c(&|x| x.exp_y_add = Some((3, 1, false))),
            sl(Site::ExpLsIdentity, ""),
        ),
        (
            "pushforward Y_hi[0] + 1",
            c(&|x| x.exp_y_add = Some((0, 1, true))),
            sl(Site::ExpLsIdentity, ""),
        ),
        (
            "pushforward Y_hi[1] + 1",
            c(&|x| x.exp_y_add = Some((1, 1, true))),
            sl(Site::ExpLsIdentity, ""),
        ),
        (
            "pushforward Y_lo from lo + 1",
            c(&|x| x.exp_y_shift = true),
            sl(Site::ExpLsIdentity, ""),
        ),
        (
            "split v_0 + 1",
            c(&|x| x.exp_split_add = Some((0, 0, 1))),
            sl(Site::ExpSplit, ""),
        ),
        (
            "split v_1 + 5, v_0 - 5 (sums)",
            c(&|x| {
                x.exp_split_add = Some((0, 1, 5));
                x.exp_split_balance = true;
            }),
            sl(Site::ScRoundSum, E3),
        ),
        (
            "claim v + 1, honest split",
            c(&|x| x.exp_claim_add = Some((0, 1))),
            sl(Site::ExpSplit, ""),
        ),
        (
            "weight point = zero point",
            c(&|x| x.exp_weight_zero = true),
            sl(Site::ExpLeafP, ""),
        ),
        (
            "order: index root late",
            c(&|x| x.exp_order = ExpOrder::IndexRootLate),
            sl(Site::ScRoundSum, E3),
        ),
        (
            "order: gamma_LS before Y roots",
            c(&|x| x.exp_order = ExpOrder::GammaBeforeY),
            sl(Site::ScRoundSum, FTB),
        ),
        (
            "order: row point before exp/split",
            c(&|x| x.exp_order = ExpOrder::RowPointBeforeSplit),
            sl(Site::ScRoundSum, E3),
        ),
    ] {
        cases.push((nm.into(), same(), ch, None, w));
    }
    // Witness classes (head 0, last block); D and the claims follow.
    let wcase = |f: &dyn Fn(&mut ExpBlockWit, usize), x: usize| {
        if !keep() {
            return light();
        }
        let mut w = s.ew.clone();
        f(&mut w.heads[0].blocks[b], x);
        restated(s, &w)
    };
    if let Some(x) = hi0 {
        cases.push((
            format!("wrong value A = TabExp[lo] + 1 at hi = 0 (x {x})"),
            wcase(&|w, x| w.a[x] += B::from(1u64), x),
            Cheat::default(),
            None,
            sl(Site::ScRoundSum, TAB),
        ));
        cases.push((
            format!("wrong index lo + 1, A kept (x {x})"),
            wcase(&|w, x| w.lo[x] += 1, x),
            Cheat::default(),
            None,
            Want2::Matmul(b),
        ));
    }
    if let Some(x) = hip {
        let lb = ex.lb;
        let hb = ex.hb;
        let tab = ex.tab.clone();
        cases.push((
            format!("wrong value Bz = 1 at hi > 0 (x {x})"),
            wcase(&|w, x| w.bz[x] = B::from(1u64), x),
            Cheat::default(),
            None,
            sl(Site::ExpHiZero, ""),
        ));
        cases.push((
            format!("wrong index lo = u >= 2^LB, hi = 0 (x {x})"),
            wcase(
                &|w, x| {
                    let u = w.lo[x] + (w.hi[x] << lb);
                    w.lo[x] = u;
                    w.hi[x] = 0;
                    w.a[x] = tab[(u % (1 << lb)) as usize];
                    w.bz[x] = B::from(1u64);
                },
                x,
            ),
            Cheat::default(),
            None,
            sl(Site::ExpLsIdentity, ""),
        ));
        // G3 (exp twin of the cast lie_range_root): the same index, and the
        // first lo witness root set so the LS identity holds.
        cases.push((
            format!("G3 lying lo witness root meets the LS identity, lo = u >= 2^LB (x {x})"),
            wcase(
                &|w, x| {
                    let u = w.lo[x] + (w.hi[x] << lb);
                    w.lo[x] = u;
                    w.hi[x] = 0;
                    w.a[x] = tab[(u % (1 << lb)) as usize];
                    w.bz[x] = B::from(1u64);
                },
                x,
            ),
            Cheat {
                exp_lie_root: true,
                ..Cheat::default()
            },
            None,
            sl(Site::FtLayerRelation, ""),
        ));
        cases.push((
            format!("wrong index hi + 2^HB (x {x})"),
            wcase(&|w, x| w.hi[x] += 1 << hb, x),
            Cheat::default(),
            None,
            Want2::Matmul(b),
        ));
    }
    // R2 (Z98): bit 0 of lo at a free hi > 0 cell where TabExp does not
    // move (every cell at f = 21), A refit: the slice cannot see it.
    let r2 = (0..bw.lo.len()).find(|&x| {
        free(x) && bw.hi[x] > 0 && s.tab[(bw.lo[x] ^ 1) as usize] == s.tab[bw.lo[x] as usize]
    });
    assert!(ex.frac != 21 || r2.is_some(), "at f = 21 every cell has the R2 pair");
    if let Some(x) = r2 {
        let tab = ex.tab.clone();
        cases.push((
            format!("R2 index: bit 0 of lo at hi > 0, TabExp unchanged, A refit (x {x})"),
            wcase(
                &|w, x| {
                    w.lo[x] ^= 1;
                    w.a[x] = tab[w.lo[x] as usize];
                },
                x,
            ),
            Cheat::default(),
            None,
            Want2::Matmul(b),
        ));
    }
    // Spec 9.7 R-i obligation (2): lo at a MASKED cell, A refit to
    // TabExp[lo'] (e stays 0 there), refused at the same scores matmul.
    {
        let tab = ex.tab.clone();
        let xm = (0..bw.lo.len())
            .find(|&x| canon(mm[x]) == 1)
            .expect("a masked cell");
        cases.push((
            format!("wrong index lo ^ 2 at a masked cell, A refit (x {xm})"),
            wcase(
                &|w, x| {
                    w.lo[x] ^= 2;
                    w.a[x] = tab[w.lo[x] as usize];
                },
                xm,
            ),
            Cheat::default(),
            None,
            Want2::Matmul(b),
        ));
    }
    // One changed message.
    let msgs: Vec<(&str, Tm<C>, Want2)> = vec![
        (
            "exp/claim r_e[0] + 1",
            Box::new(move |_, cl, _| cl[0].r_out[0] += one),
            sl(Site::ScRoundSum, E3),
        ),
        (
            "exp/split v_0 + 1",
            Box::new(move |p, _, _| ep(p).heads[0].split[0] += one),
            sl(Site::ExpSplit, ""),
        ),
        (
            "block DS round 1 value 3 + 1",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[b].rounds[1][3] += one),
            sl(Site::ScRoundSum, "last absorb sc/round, last squeeze sc/ch"),
        ),
        (
            "block final lo + 1",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[b].finals[0] += one),
            sl(Site::ExpFinal, ""),
        ),
        (
            "block final att + 1",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[b].finals[2] += one),
            sl(Site::ExpFinal, ""),
        ),
        (
            "block final smax_b + 1",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[b].finals[5] += one),
            Want2::Matmul(b),
        ),
        (
            "X0 smax final + 1",
            Box::new(move |p, _, _| ep(p).epi.x0_final += one),
            sl(Site::SmaxFinal, ""),
        ),
        (
            "X0 round 0 + 1",
            Box::new(move |p, _, _| ep(p).epi.x0_rounds[0][1] += one),
            sl(
                Site::ScRoundSum,
                "last absorb sc/round, last squeeze sc/claim_batch",
            ),
        ),
        (
            "Y_lo root byte",
            Box::new(move |p, _, _| ep(p).epi.y_lo_root[5] ^= 1),
            sl(Site::ScRoundSum, FTB),
        ),
        (
            "Y_hi root byte",
            Box::new(move |p, _, _| ep(p).epi.y_hi_root[0] ^= 1),
            sl(Site::ScRoundSum, FTB),
        ),
        (
            "Y_lo slot value at zeta + 1",
            Box::new(move |p, _, _| ep(p).epi.y_lo_zeta[1] += one),
            sl(Site::ExpTabLeafP, ""),
        ),
        (
            "Y_hi slot value at zeta + 1",
            Box::new(move |p, _, _| ep(p).epi.y_hi_zeta[0] += one),
            sl(Site::ExpTabLeafP, ""),
        ),
        (
            "TabExp DS round 1 + 1",
            Box::new(move |p, _, _| ep(p).epi.tab_rounds[1][0] += one),
            sl(Site::ScRoundSum, "last absorb sc/round, last squeeze sc/ch"),
        ),
        (
            "TabExp final + 1",
            Box::new(move |p, _, _| ep(p).epi.tab_final += one),
            sl(Site::ExpIpFinal, ""),
        ),
        (
            "Y_lo slot value at rho_T + 1",
            Box::new(move |p, _, _| ep(p).epi.y_lo_rho[0] += one),
            sl(Site::ExpIpSlotCombine, ""),
        ),
        (
            "Y_hi slot value at zero + 1",
            Box::new(move |p, _, _| ep(p).epi.y_hi_zero[1] += one),
            sl(Site::ExpHiZero, ""),
        ),
        (
            "an exp witness-tree root + 1",
            Box::new(move |p, _, _| p.epilogue[ftw].roots[0][0] += one),
            sl(Site::FtLayerRelation, ""),
        ),
        (
            "statement D_b[0] of head 0 + 1",
            Box::new(move |_, _, st| st.exp.as_mut().unwrap().d[0][0][0] += 1),
            sl(Site::ScRoundSum, E3),
        ),
        // SC4, SC5 (D2 design 2.3): a round too few; d + 2 evaluations.
        (
            "SC4 block DS one round too few",
            Box::new(move |p, _, _| {
                ep(p).heads[0].blocks[b].rounds.pop();
            }),
            sl(Site::ProofShape, ""),
        ),
        (
            "SC5 block DS round 0 with d + 2 evaluations",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[b].rounds[0].push(one)),
            sl(Site::ProofShape, ""),
        ),
        // G5: a fraction-tree root with Q = 0.
        (
            "G5 exp witness-tree root Q = 0",
            Box::new(move |p, _, _| p.epilogue[ftw].roots[0][1] = C::zero()),
            sl(Site::FtRootZero, ""),
        ),
    ];
    for (nm, t, w) in msgs {
        cases.push((
            format!("message: {nm}"),
            same(),
            Cheat::default(),
            Some(t),
            w,
        ));
    }
    cases
}

type Case<C> = (String, Shape, Cheat, Option<Tm<C>>, Want2);
type Tm<C> = Box<dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>;

fn exp_classes_composed(s: &Shape, mats: &[Mats]) -> Vec<String> {
    exp_classes_composed_only(s, mats, None)
}

/// [`exp_classes_composed`], or only the classes whose name starts `only`.
fn exp_classes_composed_only(s: &Shape, mats: &[Mats], only: Option<&str>) -> Vec<String> {
    exp_classes_composed_sel(s, mats, only.map_or(Sel::All, Sel::Prefix))
}

/// [`exp_classes_composed`] on the cases `sel` keeps.
fn exp_classes_composed_sel(s: &Shape, mats: &[Mats], sel: Sel) -> Vec<String> {
    let mut cases = exp_cases::<E>(s);
    let want_n = select(&mut cases, sel);
    let mut fails = Vec::new();
    let mut ran = 0usize;
    let e5 = e5_as(s, E5::V5);
    let n = cases.len();
    for (ci, (nm, fs, cheat, t, want)) in cases.into_iter().enumerate() {
        if !in_shard(100 + ci) {
            continue;
        }
        ran += 1;
        let name = format!("{} exp {nm}", s.name);
        let e5f = e5_as(&fs, E5::V5);
        let mut fp = run_full_prove(&fs, &fs.ew, mats, &e5f, Mm::Honest, cheat);
        let r = fp.verify_run(Kill::default(), t.as_deref());
        print_run(&name, &r);
        let (ok, what) = match (want, &r.modes[0].1) {
            (Want2::Slice(site, at), Verdict::Slice(Some(got), tags, _)) => (
                *got == site && tags.starts_with(at),
                format!("REJECTED at {site:?} ({tags})"),
            ),
            (Want2::Matmul(bb), Verdict::Matmul(h, b2, d2, port)) => (
                (*h, *b2) == (0, bb)
                    && d2.ends_with("in round 0 of the scores matmul")
                    && port.ends_with("(round 0 sum)"),
                format!("REJECTED at the scores matmul of block (h 0, b {bb}), round 0"),
            ),
            _ => (false, String::new()),
        };
        if !class_line("FORGERY", &name, ok, &r, &what) {
            fails.push(name.clone());
        }
        // A binder class: the 2 forged matmul provers (a witness forgery
        // only: a message tamper comes after proving) and the kill (matmul
        // round sum off). A witness forgery is then refused by a later slice
        // site (a 2nd defence) or not at all; a changed message by the
        // matmul's final product.
        if let Want2::Matmul(bb) = want {
            let kill = Kill {
                slice: None,
                binder: true,
            };
            let k = fp.verify_run(kill, t.as_deref());
            drop(fp);
            let ok3 = if t.is_none() {
                let o3 = Opts {
                    modes: vec![Mm::Shift, Mm::ShiftFinal],
                    cheat,
                    kill: Kill::default(),
                };
                let r3 = run_full_t(&fs, &fs.ew, mats, &e5f, &o3, None);
                print_run(&format!("{name} forged matmul provers"), &r3);
                let ok3 = tamper_refused_at_matmul(&r3, 0, bb);
                println!(
                    "MODES {name}: Shift and ShiftFinal {}",
                    if ok3 { "refused at the final product and the Q claim" } else { "UNEXPECTED" }
                );
                ok3
            } else {
                true
            };
            let (okk, how) = match (t.is_some(), &k.modes[0].1) {
                (_, Verdict::Accept) => (true, "the full layer accepts (the matmul is the only defence)"),
                (false, Verdict::Slice(Some(_), ..)) => (true, "a later slice site refuses (a 2nd defence)"),
                (true, Verdict::Matmul(_, b2, d2, _)) => (
                    *b2 == bb && d2.ends_with("scores matmul final product"),
                    "the matmul's final product refuses (slice ACCEPT)",
                ),
                _ => (false, "UNEXPECTED"),
            };
            println!(
                "KILL {name} (full layer), matmul round sum off: {} [{}]",
                if okk { how } else { "UNEXPECTED" },
                kill_v(&k)
            );
            if !(ok3 && okk) {
                fails.push(format!("{name} modes or kill"));
            }
        }
    }
    let _ = e5;
    println!(
        "FULL {} exp classes composed: {n} classes, {ran} run in this shard, {} failed",
        s.name,
        fails.len()
    );
    assert_eq!(n, want_n, "every exp class ran");
    fails
}

/// The same 37 classes at k = 3: each E5 claim meets a block binder (a
/// selector of the honest twin's masked scaled block) on the chain; the
/// port's scores matmul is GF(p^2) only. A binder class also runs with the
/// binder's round sum off (the kill: the layer accepts).
fn exp_classes_k3_only(s: &Shape, only: Option<&str>) -> Vec<String> {
    exp_classes_k3_sel(s, only.map_or(Sel::All, Sel::Prefix))
}

/// The stable key of an exp case: its name without the trailing cell index
/// " (x N)", which depends on the shape.
fn case_key(name: &str) -> &str {
    match name.rfind(" (x ") {
        Some(i) if name.ends_with(')') && name[i + 4..name.len() - 1].bytes().all(|c| c.is_ascii_digit()) => {
            &name[..i]
        }
        _ => name,
    }
}

/// Which exp cases a runner runs: all, the names that start with a prefix,
/// or the cases whose keys are in `.0` after a check that the full key list
/// equals the split's table `.1` (no case dropped or added).
#[derive(Clone, Copy)]
enum Sel<'a> {
    All,
    Prefix(&'a str),
    Keys(&'a [&'a str], &'a [&'a str]),
    /// [`Sel::Keys`] on a shape that may lack the R2 cell: the table is read
    /// without its R2 rows when the shape has none, and a picked R2 key then
    /// runs nothing. Any other picked key must name 1 case.
    Present(&'a [&'a str], &'a [&'a str]),
}

/// Keeps the selected cases; returns the number that must run.
fn select<C: ChallengeField>(cases: &mut Vec<Case<C>>, sel: Sel) -> usize {
    let want_n = 39 + cases.iter().any(|c| c.0.starts_with("R2 ")) as usize;
    match sel {
        Sel::All => want_n,
        Sel::Prefix(o) => {
            cases.retain(|c| c.0.starts_with(o));
            assert!(!cases.is_empty(), "class {o} exists");
            cases.len()
        }
        Sel::Keys(pick, keys) => {
            let all: Vec<&str> = cases.iter().map(|c| case_key(&c.0)).collect();
            assert_eq!(all, keys, "the exp case table equals the runner's list");
            assert_eq!(all.len(), want_n, "every exp class is listed");
            cases.retain(|c| pick.contains(&case_key(&c.0)));
            assert_eq!(cases.len(), pick.len(), "each selected key names 1 case");
            cases.len()
        }
        Sel::Present(pick, keys) => {
            let all: Vec<&str> = cases.iter().map(|c| case_key(&c.0)).collect();
            let want: Vec<&str> =
                keys.iter().copied().filter(|k| !k.starts_with("R2 ") || all.contains(k)).collect();
            assert_eq!(all, want, "the exp case table equals the runner's list");
            assert_eq!(all.len(), want_n, "every exp class is listed");
            cases.retain(|c| pick.contains(&case_key(&c.0)));
            let absent_r2 = cases.is_empty() && pick.iter().all(|k| k.starts_with("R2 "));
            assert!(cases.len() == pick.len() || absent_r2, "each selected key names 1 case");
            cases.len()
        }
    }
}

fn exp_classes_k3_sel(s: &Shape, sel: Sel) -> Vec<String> {
    use crate::fasr_next::field::gl3::Gl3;
    let mut cases = exp_cases::<Gl3>(s);
    let want_n = select(&mut cases, sel);
    let mut fails = Vec::new();
    let mut ran = 0usize;
    for (ci, (nm, fs, cheat, t, want)) in cases.iter().enumerate() {
        if !in_shard(100 + ci) {
            continue;
        }
        ran += 1;
        let name = format!("{} exp {nm} composed with block binders (k = 3)", s.name);
        let mut bp = e3_classes::run_bound_prove::<Gl3>(&fs.st, &fs.ew, &s.ew, *cheat);
        let r = bp.verify(None, false, t.as_deref());
        let (ok, what) = match (want, &r) {
            (Want2::Slice(site, _), Err(Some(got))) => {
                (got == site, format!("REJECTED at {got:?} (slice)"))
            }
            (Want2::Matmul(_), Err(None)) => {
                (true, "REJECTED at the block binder (slice ACCEPT)".to_string())
            }
            _ => (false, format!("NOT AT THE EXPECTED SITE ({want:?}): {r:?}")),
        };
        println!("FORGERY {name}: {what}");
        if !ok {
            fails.push(name.clone());
        }
        if let Want2::Matmul(_) = want {
            e3_classes::BINDER_WHY.with(|w| w.borrow_mut().clear());
            let k = bp.verify(None, true, t.as_deref());
            let why = e3_classes::BINDER_WHY.with(|w| w.borrow().clone());
            // A message tamper with the round sum off must meet the final
            // product (a round-0 refusal would mean the kill did not act).
            let okk = match (t.is_some(), &k) {
                (_, Ok(())) | (false, Err(Some(_))) => true,
                (true, Err(None)) => why.contains("final product"),
                _ => false,
            };
            let how = match &k {
                Ok(()) => "accepted (the binder is the only defence)".to_string(),
                Err(Some(s)) => format!("a later slice site refuses: {s:?} (a 2nd defence)"),
                Err(None) => format!("the binder refuses: {why} (slice ACCEPT)"),
            };
            println!("KILL {name}, binder round sum off: {how}");
            if !okk {
                fails.push(format!("{name} kill"));
            }
        }
    }
    println!(
        "FULL {} exp classes k = 3: {} classes, {ran} run in this shard, {} failed",
        s.name,
        cases.len(),
        fails.len()
    );
    assert_eq!(cases.len(), want_n, "every exp class ran");
    fails
}

/// A kill run's verdict, without the word a forgery gate counts.
fn kill_v(k: &Run) -> String {
    match &k.modes[0].1 {
        Verdict::Accept => "full layer ACCEPT".into(),
        Verdict::Slice(s, at, _) => format!("slice {s:?} ({at})"),
        Verdict::Matmul(h, b, d2, _) => format!("matmul (h {h}, b {b}): {d2}"),
    }
}

/// Integer `Q`, `K` (`S x 2^nd`) with entries in `[-2^11, 2^11]`.
fn qk_ints(seed: u64, ns: usize, nd: usize) -> (Vec<i64>, Vec<i64>) {
    let n = (1usize << ns) * (1usize << nd);
    let draw = |o: u64| -> Vec<i64> {
        (0..n as u64)
            .map(|i| (rnd(seed, o + i) % 4097) as i64 - 2048)
            .collect()
    };
    (draw(0), draw(1 << 20))
}

fn raw_scores(ns: usize, nd: usize, qi: &[i64], ki: &[i64]) -> Vec<i64> {
    let (sz, w) = (1usize << ns, 1usize << nd);
    (0..sz * sz)
        .map(|ij| {
            let (i, j) = (ij / sz, ij % sz);
            (0..w).map(|k| qi[i * w + k] * ki[j * w + k]).sum()
        })
        .collect()
}

#[test]
#[ignore = "needs the D1 KAT file; run with --ignored"]
fn full_layer_expb() {
    let k = kat();
    let mut fails = Vec::new();
    for name in ["EXPA", "EXPB"] {
        let (s, _) = kat_shape(&k, name, None);
        let mats: Vec<Mats> = (0..s.ew.heads.len())
            .map(|h| mats_selector(&s, h))
            .collect();
        let r = run_full(&s, &s.ew, &mats, &e5_as(&s, E5::V5), &Opts::all());
        print_run(&format!("{name} honest"), &r);
        if !all_accept(&r) {
            fails.push(format!("{name} honest"));
        }
        if let Some(c) = shape_cell(&s, false) {
            fails.extend(hi_tamper(&s, &mats, &e5_as(&s, E5::V5), c));
        } else {
            println!("FULL {name}: no hi > 0 cell in the last block");
        }
        fails.extend(rg_forgeries(&s, &mats));
    }
    // The E3 and row-max classes on EXPB with a planted tie.
    let (s, tab) = kat_shape(&k, "EXPB", None);
    let (q, row) = planted_kat(&s, &tab);
    let mats: Vec<Mats> = (0..q.ew.heads.len())
        .map(|h| mats_selector(&q, h))
        .collect();
    fails.extend(e3_composed(&q, &mats, row));
    fails.extend(exp_classes_composed(&q, &mats));
    println!("FULL EXPA EXPB RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

/// The 5 sections of `full_layer_expc_index_tamper`, split so each runs <= 4
/// full-layer proves under 5 min while preserving 100% of cases and FORGERY >= 1.
const EXPC_INDEX_TAMPER_SECTIONS: [&str; 5] = [
    "expc_agreement",
    "qk_zero_tail",
    "qk_hi_tamper",
    "expc_rg_bracket",
    "expc_rg_nomask",
];

/// Real `Q K^T` shape at the EXPC config with both a zero-tail and a `hi > 0` cell.
fn qk_expc_shape(s: &Shape, tab: &d1::TabExp) -> (Shape, Vec<Mats>, (usize, usize), (usize, usize)) {
    let cfg = tab.cfg;
    let sh = d1::ExpShape::new(cfg, s.nd, tab.lb).unwrap();
    let mut found = None;
    for seed in 1..400u64 {
        let (qi, ki) = qk_ints(seed, s.ns, s.nd);
        let sc = raw_scores(s.ns, s.nd, &qi, &ki);
        let Ok(hw) = d1::build_head(&sh, tab, s.ns, &sc) else {
            continue;
        };
        if let (Some(z), Some(hp)) = (cell_of(&hw, &tab.t, true), cell_of(&hw, &tab.t, false)) {
            println!("FULL QK seed {seed}");
            found = Some((sc, qi, ki, z, hp));
            break;
        }
    }
    let (sc, qi, ki, z, hp) = found.expect("a Q K^T shape with both cells");
    let r_e = vec![s.claims[0].r_out.clone()];
    let q = build("QK", cfg, tab, s.ns, s.nd, vec![sc], r_e).unwrap();
    let mats = vec![mats_qk(q.ns, q.nd, q.f, &qi, &ki)];
    (q, mats, z, hp)
}

fn run_expc_index_tamper_section(section: &str) {
    assert!(
        EXPC_INDEX_TAMPER_SECTIONS.contains(&section),
        "unknown EXPC index tamper section {section}"
    );
    let k = kat();
    let (s, tab) = kat_shape(&k, "EXPC", None);
    let mut fails = Vec::new();
    match section {
        "expc_agreement" => {
            drop(tab);
            let mats = vec![mats_selector(&s, 0)];
            let cell = first_cell(&s);
            let bw = &s.ew.heads[0].blocks[cell.0];
            let lo = bw.lo[cell.1] as usize;
            let class = match (bw.hi[cell.1], s.tab[lo] == s.tab[lo ^ 1]) {
                (0, true) if s.tab[lo] == 0 => "zero tail",
                (0, _) => "hi = 0, outside the zero tail",
                (_, true) => "hi > 0, TabExp[lo] = TabExp[lo ^ 1]",
                (_, false) => "hi > 0, TabExp[lo] != TabExp[lo ^ 1]",
            };
            println!("FULL EXPC agreement cell class: {class}");
            fails.extend(honest_and_tamper(
                &s,
                &mats,
                &e5_as(&s, E5::V5),
                cell,
                false,
                "agreement index tamper (A kept)",
            ));
        }
        "qk_zero_tail" => {
            let (q, mats, z, _) = qk_expc_shape(&s, &tab);
            drop((s, tab));
            fails.extend(honest_and_tamper(
                &q,
                &mats,
                &e5_as(&q, E5::V5),
                z,
                false,
                "index tamper (zero tail, A kept)",
            ));
        }
        "qk_hi_tamper" => {
            let (q, mats, _, hp) = qk_expc_shape(&s, &tab);
            drop((s, tab));
            fails.extend(hi_tamper(&q, &mats, &e5_as(&q, E5::V5), hp));
        }
        "expc_rg_bracket" => {
            drop(tab);
            fails.extend(rg_forgery_one(&s, &[mats_selector(&s, 0)], E5::Bracket));
        }
        "expc_rg_nomask" => {
            drop(tab);
            fails.extend(rg_forgery_one(&s, &[mats_selector(&s, 0)], E5::NoMask));
        }
        _ => unreachable!(),
    }
    println!("FULL EXPC {section} RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn full_layer_expc_index_tamper_split_covers_all_five_sections() {
    assert_eq!(
        EXPC_INDEX_TAMPER_SECTIONS,
        ["expc_agreement", "qk_zero_tail", "qk_hi_tamper", "expc_rg_bracket", "expc_rg_nomask"]
    );
}

#[test]
#[ignore = "needs the D1 KAT file and about 10 GB; run with --ignored on a box"]
fn full_layer_expc_index_tamper_expc_agreement() {
    run_expc_index_tamper_section("expc_agreement");
}

#[test]
#[ignore = "needs the D1 KAT file and about 10 GB; run with --ignored on a box"]
fn full_layer_expc_index_tamper_qk_zero_tail() {
    run_expc_index_tamper_section("qk_zero_tail");
}

#[test]
#[ignore = "needs the D1 KAT file and about 10 GB; run with --ignored on a box"]
fn full_layer_expc_index_tamper_qk_hi_tamper() {
    run_expc_index_tamper_section("qk_hi_tamper");
}

#[test]
#[ignore = "needs the D1 KAT file and about 10 GB; run with --ignored on a box"]
fn full_layer_expc_index_tamper_expc_rg_bracket() {
    run_expc_index_tamper_section("expc_rg_bracket");
}

#[test]
#[ignore = "needs the D1 KAT file and about 10 GB; run with --ignored on a box"]
fn full_layer_expc_index_tamper_expc_rg_nomask() {
    run_expc_index_tamper_section("expc_rg_nomask");
}

/// Box tests, 1 per row: `name => [keys]` runs `$run(&[keys])`. `$tab` is
/// the const table of every row's keys in order; the runner checks it
/// against its full case list, so no case is dropped or added by a split.
macro_rules! case_tests {
    ($tab:ident, $run:path, [$($name:ident => [$($key:literal),+]),+ $(,)?]) => {
        const $tab: &[&str] = &[$($($key),+),+];
        $(
            #[test]
            #[ignore = "box: EXPC tables (2^25)"]
            fn $name() {
                $run(&[$($key),+]);
            }
        )+
    };
}

/// The planted EXPC-tie shape and its class row (the 2 builds are dropped).
fn expc_tie() -> (Shape, e3_classes::Row) {
    let k = kat();
    let (s, tab) = kat_shape(&k, "EXPC", None);
    planted_kat(&s, &tab)
}

/// The C1 class census at production parameters, 1 class per box test
/// (the former full_layer_expc_e3_k3): the 9 E3 and row-max classes (e) and
/// the replayed exp classes (x) at the production exp config (EXPC-tie:
/// f 21, LB 25, HB 19) at k = 3, each E5 claim bound by a block binder (a
/// selector of the honest twin's masked scaled block) on the chain. The
/// planted twin runs with e00.
fn e3k3_e(sel: &[&str]) {
    use crate::fasr_next::field::gl3::Gl3;
    let (q, row) = expc_tie();
    let key = sel[0];
    let n = e3_classes::run_bound_classes_sel::<Gl3>(3, "EXPC-tie ", &q.st, &q.ew, row, Some((key, E3K3_E_KEYS)));
    println!("FULL EXPC k = 3 E3 {key} RESULT run={n} fails=0 []");
    assert_eq!(n, 1, "class {key} ran");
}

fn e3k3_x(sel: &[&str]) {
    let (q, _) = expc_tie();
    let fails = exp_classes_k3_sel(&q, Sel::Keys(sel, E3K3_X_KEYS));
    println!("FULL EXPC k = 3 {} RESULT fails={} {fails:?}", sel[0], fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

case_tests!(E3K3_E_KEYS, e3k3_e, [
    full_layer_expc_e3_k3_e00_masked_att => ["MaskedAtt"],
    full_layer_expc_e3_k3_e01_masked_att_u0 => ["MaskedAttU0"],
    full_layer_expc_e3_k3_e02_two_minus_one => ["TwoMinusOne"],
    full_layer_expc_e3_k3_e03_one_one => ["OneOne"],
    full_layer_expc_e3_k3_e04_no_att => ["NoAtt"],
    full_layer_expc_e3_k3_e05_smax_up => ["SmaxUp"],
    full_layer_expc_e3_k3_e06_smax_up_no_att => ["SmaxUpNoAtt"],
    full_layer_expc_e3_k3_e07_smax_down_wrap => ["SmaxDownWrap"],
    full_layer_expc_e3_k3_e08_smax_down_lie => ["SmaxDownLie"],
]);

case_tests!(E3K3_X_KEYS, e3k3_x, [
    full_layer_expc_e3_k3_x00_pushforward_ylo3 => ["pushforward Y_lo[3] + 1"],
    full_layer_expc_e3_k3_x01_pushforward_yhi0 => ["pushforward Y_hi[0] + 1"],
    full_layer_expc_e3_k3_x02_pushforward_yhi1 => ["pushforward Y_hi[1] + 1"],
    full_layer_expc_e3_k3_x03_pushforward_ylo_shift => ["pushforward Y_lo from lo + 1"],
    full_layer_expc_e3_k3_x04_split_v0 => ["split v_0 + 1"],
    full_layer_expc_e3_k3_x05_split_sums => ["split v_1 + 5, v_0 - 5 (sums)"],
    full_layer_expc_e3_k3_x06_claim_v => ["claim v + 1, honest split"],
    full_layer_expc_e3_k3_x07_weight_point_zero => ["weight point = zero point"],
    full_layer_expc_e3_k3_x08_order_index_root_late => ["order: index root late"],
    full_layer_expc_e3_k3_x09_order_gamma_before_y => ["order: gamma_LS before Y roots"],
    full_layer_expc_e3_k3_x10_order_row_point_before_split => ["order: row point before exp/split"],
    full_layer_expc_e3_k3_x11_value_a_hi0 => ["wrong value A = TabExp[lo] + 1 at hi = 0"],
    full_layer_expc_e3_k3_x12_index_lo_plus_1 => ["wrong index lo + 1, A kept"],
    full_layer_expc_e3_k3_x13_value_bz_hi => ["wrong value Bz = 1 at hi > 0"],
    full_layer_expc_e3_k3_x14_index_lo_u => ["wrong index lo = u >= 2^LB, hi = 0"],
    full_layer_expc_e3_k3_x15_g3_lying_lo_root => ["G3 lying lo witness root meets the LS identity, lo = u >= 2^LB"],
    full_layer_expc_e3_k3_x16_index_hi_plus_2hb => ["wrong index hi + 2^HB"],
    full_layer_expc_e3_k3_x17_r2_index_bit0 => ["R2 index: bit 0 of lo at hi > 0, TabExp unchanged, A refit"],
    full_layer_expc_e3_k3_x18_index_lo_xor2_masked => ["wrong index lo ^ 2 at a masked cell, A refit"],
    full_layer_expc_e3_k3_x19_msg_claim_re0 => ["message: exp/claim r_e[0] + 1"],
    full_layer_expc_e3_k3_x20_msg_split_v0 => ["message: exp/split v_0 + 1"],
    full_layer_expc_e3_k3_x21_msg_block_ds_round1 => ["message: block DS round 1 value 3 + 1"],
    full_layer_expc_e3_k3_x22_msg_block_final_lo => ["message: block final lo + 1"],
    full_layer_expc_e3_k3_x23_msg_block_final_att => ["message: block final att + 1"],
    full_layer_expc_e3_k3_x24_msg_block_final_smax => ["message: block final smax_b + 1"],
    full_layer_expc_e3_k3_x25_msg_x0_final => ["message: X0 smax final + 1"],
    full_layer_expc_e3_k3_x26_msg_x0_round0 => ["message: X0 round 0 + 1"],
    full_layer_expc_e3_k3_x27_msg_ylo_root => ["message: Y_lo root byte"],
    full_layer_expc_e3_k3_x28_msg_yhi_root => ["message: Y_hi root byte"],
    full_layer_expc_e3_k3_x29_msg_ylo_zeta => ["message: Y_lo slot value at zeta + 1"],
    full_layer_expc_e3_k3_x30_msg_yhi_zeta => ["message: Y_hi slot value at zeta + 1"],
    full_layer_expc_e3_k3_x31_msg_tab_ds_round1 => ["message: TabExp DS round 1 + 1"],
    full_layer_expc_e3_k3_x32_msg_tab_final => ["message: TabExp final + 1"],
    full_layer_expc_e3_k3_x33_msg_ylo_rho => ["message: Y_lo slot value at rho_T + 1"],
    full_layer_expc_e3_k3_x34_msg_yhi_zero => ["message: Y_hi slot value at zero + 1"],
    full_layer_expc_e3_k3_x35_msg_wit_root => ["message: an exp witness-tree root + 1"],
    full_layer_expc_e3_k3_x36_msg_stmt_d => ["message: statement D_b[0] of head 0 + 1"],
    full_layer_expc_e3_k3_x37_msg_sc4_round_short => ["message: SC4 block DS one round too few"],
    full_layer_expc_e3_k3_x38_msg_sc5_round0_long => ["message: SC5 block DS round 0 with d + 2 evaluations"],
    full_layer_expc_e3_k3_x39_msg_g5_root_q0 => ["message: G5 exp witness-tree root Q = 0"],
]);

/// The split tables equal their runners' lists on the toy shapes, where
/// the R2 cell may not exist; the box tests check the same at EXPC-tie.
#[test]
fn the_split_case_tables_equal_their_runners_on_toy_shapes() {
    use crate::fasr_next::field::gl3::Gl3;
    let all: Vec<String> = e3_classes::CLASSES.iter().map(|c| format!("{c:?}")).collect();
    assert_eq!(all, E3K3_E_KEYS);
    let (st, ew) = std_slice();
    let s = slice_shape(&st, &ew);
    let ex = s.st.exp.as_ref().unwrap();
    let row = e3_classes::pick_row(ex, &s.ew);
    let q = restated(&s, &e3_classes::plant(ex, &s.ew, row));
    let got: Vec<String> = exp_cases::<Gl3>(&q).iter().map(|c| case_key(&c.0).to_string()).collect();
    let want: Vec<&str> =
        E3K3_X_KEYS.iter().copied().filter(|k| !k.starts_with("R2 ") || got.iter().any(|g| g == k)).collect();
    assert_eq!(got, want);
    assert_eq!(case_key("a (x 12)"), "a");
    assert_eq!(case_key("a (sums)"), "a (sums)");
}

/// The G3 class (added after the a24525cf census) at EXPC-tie, k = 2 with
/// the scores matmul and k = 3 with block binders.
#[test]
#[ignore = "box: EXPC tables (2^25)"]
fn full_layer_expc_g3() {
    let k = kat();
    let (s, tab) = kat_shape(&k, "EXPC", None);
    let (q, _) = planted_kat(&s, &tab);
    drop((s, tab));
    let mut fails = exp_classes_composed_only(&q, &[mats_selector(&q, 0)], Some("G3 "));
    fails.extend(exp_classes_k3_only(&q, Some("G3 ")));
    println!("FULL EXPC G3 RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

/// RT c1exit2_code Y3 at EXPC-tie: the k = 3 kill of "block final smax_b
/// + 1" must meet the binder's final product (the kill acted).
#[test]
#[ignore = "box: EXPC tables (2^25)"]
fn full_layer_expc_k3_smax_kill() {
    let k = kat();
    let (s, tab) = kat_shape(&k, "EXPC", None);
    let (q, _) = planted_kat(&s, &tab);
    drop((s, tab));
    let fails = exp_classes_k3_only(&q, Some("message: block final smax_b"));
    println!("FULL EXPC k = 3 SMAX KILL RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

/// The k = 3 class `key` runs on the small D2 slice shape (Mac).
fn d2_slice_exp_k3(key: &str) {
    let (st, ew) = std_slice();
    let s = slice_shape(&st, &ew);
    let ex = s.st.exp.as_ref().unwrap();
    let row = e3_classes::pick_row(ex, &s.ew);
    let pw = e3_classes::plant(ex, &s.ew, row);
    let q = restated(&s, &pw);
    let fails = exp_classes_k3_sel(&q, Sel::Present(&[key], E3K3_X_KEYS));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn the_composed_exp_class_x00_pushforward_ylo3_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("pushforward Y_lo[3] + 1");
}

#[test]
fn the_composed_exp_class_x01_pushforward_yhi0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("pushforward Y_hi[0] + 1");
}

#[test]
fn the_composed_exp_class_x02_pushforward_yhi1_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("pushforward Y_hi[1] + 1");
}

#[test]
fn the_composed_exp_class_x03_pushforward_ylo_shift_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("pushforward Y_lo from lo + 1");
}

#[test]
fn the_composed_exp_class_x04_split_v0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("split v_0 + 1");
}

#[test]
fn the_composed_exp_class_x05_split_sums_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("split v_1 + 5, v_0 - 5 (sums)");
}

#[test]
fn the_composed_exp_class_x06_claim_v_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("claim v + 1, honest split");
}

#[test]
fn the_composed_exp_class_x07_weight_point_zero_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("weight point = zero point");
}

#[test]
fn the_composed_exp_class_x08_order_index_root_late_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("order: index root late");
}

#[test]
fn the_composed_exp_class_x09_order_gamma_before_y_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("order: gamma_LS before Y roots");
}

#[test]
fn the_composed_exp_class_x10_order_row_point_before_split_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("order: row point before exp/split");
}

#[test]
fn the_composed_exp_class_x11_value_a_hi0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("wrong value A = TabExp[lo] + 1 at hi = 0");
}

#[test]
fn the_composed_exp_class_x12_index_lo_plus_1_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("wrong index lo + 1, A kept");
}

#[test]
fn the_composed_exp_class_x13_value_bz_hi_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("wrong value Bz = 1 at hi > 0");
}

#[test]
fn the_composed_exp_class_x14_index_lo_u_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("wrong index lo = u >= 2^LB, hi = 0");
}

#[test]
fn the_composed_exp_class_x15_g3_lying_lo_root_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("G3 lying lo witness root meets the LS identity, lo = u >= 2^LB");
}

#[test]
fn the_composed_exp_class_x16_index_hi_plus_2hb_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("wrong index hi + 2^HB");
}

#[test]
fn the_composed_exp_class_x17_r2_index_bit0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("R2 index: bit 0 of lo at hi > 0, TabExp unchanged, A refit");
}

#[test]
fn the_composed_exp_class_x18_index_lo_xor2_masked_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("wrong index lo ^ 2 at a masked cell, A refit");
}

#[test]
fn the_composed_exp_class_x19_msg_claim_re0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: exp/claim r_e[0] + 1");
}

#[test]
fn the_composed_exp_class_x20_msg_split_v0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: exp/split v_0 + 1");
}

#[test]
fn the_composed_exp_class_x21_msg_block_ds_round1_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: block DS round 1 value 3 + 1");
}

#[test]
fn the_composed_exp_class_x22_msg_block_final_lo_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: block final lo + 1");
}

#[test]
fn the_composed_exp_class_x23_msg_block_final_att_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: block final att + 1");
}

#[test]
fn the_composed_exp_class_x24_msg_block_final_smax_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: block final smax_b + 1");
}

#[test]
fn the_composed_exp_class_x25_msg_x0_final_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: X0 smax final + 1");
}

#[test]
fn the_composed_exp_class_x26_msg_x0_round0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: X0 round 0 + 1");
}

#[test]
fn the_composed_exp_class_x27_msg_ylo_root_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: Y_lo root byte");
}

#[test]
fn the_composed_exp_class_x28_msg_yhi_root_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: Y_hi root byte");
}

#[test]
fn the_composed_exp_class_x29_msg_ylo_zeta_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: Y_lo slot value at zeta + 1");
}

#[test]
fn the_composed_exp_class_x30_msg_yhi_zeta_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: Y_hi slot value at zeta + 1");
}

#[test]
fn the_composed_exp_class_x31_msg_tab_ds_round1_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: TabExp DS round 1 + 1");
}

#[test]
fn the_composed_exp_class_x32_msg_tab_final_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: TabExp final + 1");
}

#[test]
fn the_composed_exp_class_x33_msg_ylo_rho_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: Y_lo slot value at rho_T + 1");
}

#[test]
fn the_composed_exp_class_x34_msg_yhi_zero_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: Y_hi slot value at zero + 1");
}

#[test]
fn the_composed_exp_class_x35_msg_wit_root_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: an exp witness-tree root + 1");
}

#[test]
fn the_composed_exp_class_x36_msg_stmt_d_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: statement D_b[0] of head 0 + 1");
}

#[test]
fn the_composed_exp_class_x37_msg_sc4_round_short_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: SC4 block DS one round too few");
}

#[test]
fn the_composed_exp_class_x38_msg_sc5_round0_long_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: SC5 block DS round 0 with d + 2 evaluations");
}

#[test]
fn the_composed_exp_class_x39_msg_g5_root_q0_runs_at_k3_with_a_block_binder() {
    d2_slice_exp_k3("message: G5 exp witness-tree root Q = 0");
}

#[test]
#[ignore = "needs the D1 KAT file, about 10 GB and about 60 min; run with --ignored on a box"]
fn full_layer_expc_census() {
    let k = kat();
    let (s, tab) = kat_shape(&k, "EXPC", None);
    let mut fails = Vec::new();
    // The E3 and row-max classes and the exp class replay on EXPC-tie.
    let (q, row) = planted_kat(&s, &tab);
    drop((s, tab));
    fails.extend(e3_composed(&q, &[mats_selector(&q, 0)], row));
    fails.extend(exp_classes_composed(&q, &[mats_selector(&q, 0)]));
    // The composed cast and requant classes at RT = 24, qb = 31, dmb = 32.
    if in_shard(0) {
        fails.extend(crate::fasr_next::harness::tests::composed::full_scale_cast_req());
    }
    println!("FULL EXPC CENSUS RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

/// A shape from one of D2's own slices: scores from the witness bracket,
/// `nd = 2`; cells outside the cover are 0 (no claim reads them).
fn slice_shape(st: &LayerStmt, ew: &ExpWitness) -> Shape {
    let ex = st.exp.as_ref().unwrap();
    let (ns, sz) = (ex.log_s, 1usize << ex.log_s);
    let off = 1i64 << ex.span;
    let scores = ew
        .heads
        .iter()
        .map(|hw| {
            let mut sc = vec![0i64; sz * sz];
            for (&(nr, nc, row_lo), bw) in ex.blocks().iter().zip(&hw.blocks) {
                for x in 0..1usize << (nr + nc) {
                    let (row, col) = (row_lo + (x >> nc), x & ((1 << nc) - 1));
                    let u = (bw.lo[x] + (bw.hi[x] << ex.lb)) as i64;
                    let m = (col > row) as i64;
                    sc[row * sz + col] = canon(hw.smax[row]) as i64 - u + off * m;
                }
            }
            sc
        })
        .collect();
    Shape {
        name: "D2 slice".into(),
        ns,
        nd: 2,
        f: ex.frac,
        st: st.clone(),
        ew: ew.clone(),
        tab: ex.tab.iter().map(|&t| canon(t)).collect(),
        scores,
        claims: exp_claims::<E>(ex, ew),
    }
}

fn d2_slice_std() -> (Shape, Vec<Mats>) {
    let (st, ew) = std_slice();
    let s = slice_shape(&st, &ew);
    let mats: Vec<Mats> = (0..ew.heads.len()).map(|h| mats_selector(&s, h)).collect();
    (s, mats)
}

#[test]
fn the_full_layer_accepts_v5_and_refuses_hi_tamper() {
    let (s, mats) = d2_slice_std();
    let r = run_full(&s, &s.ew, &mats, &e5_as(&s, E5::V5), &Opts::all());
    print_run("D2 slice honest", &r);
    assert!(all_accept(&r), "honest full layer");
    let c = shape_cell(&s, false).expect("a hi > 0 cell");
    let fails: Vec<String> = hi_tamper(&s, &mats, &e5_as(&s, E5::V5), c).into_iter().collect();
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn the_full_layer_refuses_rg_bracket_forgery() {
    let (s, mats) = d2_slice_std();
    let fails = rg_forgery_one(&s, &mats, E5::Bracket);
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn the_full_layer_refuses_rg_nomask_forgery() {
    let (s, mats) = d2_slice_std();
    let fails = rg_forgery_one(&s, &mats, E5::NoMask);
    assert!(fails.is_empty(), "{fails:?}");
}

/// The D2 slice with its planted E3 twin: the shape, its true-score
/// matmuls and the planted row.
fn d2_slice_planted() -> (Shape, Vec<Mats>, e3_classes::Row) {
    let (st, ew) = std_slice();
    let ex = st.exp.as_ref().unwrap();
    let row = e3_classes::pick_row(ex, &ew);
    let pw = e3_classes::plant(ex, &ew, row);
    let s = slice_shape(&restate(&st, &pw), &pw);
    let mats: Vec<Mats> = (0..pw.heads.len()).map(|h| mats_selector(&s, h)).collect();
    (s, mats, row)
}

/// The E3 class `ci` on the D2 slice, composed (1 of the 9 tests below).
fn d2_slice_e3(ci: usize) {
    assert_eq!(e3_classes::CLASSES.len(), E3K3_E_KEYS.len(), "every E3 class has its test");
    let (s, mats, row) = d2_slice_planted();
    let fails = e3_composed_sel(&s, &mats, row, Some(ci));
    println!("FULL D2 slice E3 class {ci} RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

/// The exp class `key` on the D2 slice, composed (1 of the 40 tests below).
fn d2_slice_exp(key: &str) {
    let (s, mats, _) = d2_slice_planted();
    let fails = exp_classes_composed_sel(&s, &mats, Sel::Present(&[key], E3K3_X_KEYS));
    println!("FULL D2 slice exp class {key} RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn the_full_layer_refuses_the_e3_class_e00_masked_att() {
    d2_slice_e3(0);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e01_masked_att_u0() {
    d2_slice_e3(1);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e02_two_minus_one() {
    d2_slice_e3(2);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e03_one_one() {
    d2_slice_e3(3);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e04_no_att() {
    d2_slice_e3(4);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e05_smax_up() {
    d2_slice_e3(5);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e06_smax_up_no_att() {
    d2_slice_e3(6);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e07_smax_down_wrap() {
    d2_slice_e3(7);
}

#[test]
fn the_full_layer_refuses_the_e3_class_e08_smax_down_lie() {
    d2_slice_e3(8);
}

#[test]
fn the_full_layer_refuses_the_exp_class_x00_pushforward_ylo3() {
    d2_slice_exp("pushforward Y_lo[3] + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x01_pushforward_yhi0() {
    d2_slice_exp("pushforward Y_hi[0] + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x02_pushforward_yhi1() {
    d2_slice_exp("pushforward Y_hi[1] + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x03_pushforward_ylo_shift() {
    d2_slice_exp("pushforward Y_lo from lo + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x04_split_v0() {
    d2_slice_exp("split v_0 + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x05_split_sums() {
    d2_slice_exp("split v_1 + 5, v_0 - 5 (sums)");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x06_claim_v() {
    d2_slice_exp("claim v + 1, honest split");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x07_weight_point_zero() {
    d2_slice_exp("weight point = zero point");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x08_order_index_root_late() {
    d2_slice_exp("order: index root late");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x09_order_gamma_before_y() {
    d2_slice_exp("order: gamma_LS before Y roots");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x10_order_row_point_before_split() {
    d2_slice_exp("order: row point before exp/split");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x11_value_a_hi0() {
    d2_slice_exp("wrong value A = TabExp[lo] + 1 at hi = 0");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x12_index_lo_plus_1() {
    d2_slice_exp("wrong index lo + 1, A kept");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x13_value_bz_hi() {
    d2_slice_exp("wrong value Bz = 1 at hi > 0");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x14_index_lo_u() {
    d2_slice_exp("wrong index lo = u >= 2^LB, hi = 0");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x15_g3_lying_lo_root() {
    d2_slice_exp("G3 lying lo witness root meets the LS identity, lo = u >= 2^LB");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x16_index_hi_plus_2hb() {
    d2_slice_exp("wrong index hi + 2^HB");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x17_r2_index_bit0() {
    d2_slice_exp("R2 index: bit 0 of lo at hi > 0, TabExp unchanged, A refit");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x18_index_lo_xor2_masked() {
    d2_slice_exp("wrong index lo ^ 2 at a masked cell, A refit");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x19_msg_claim_re0() {
    d2_slice_exp("message: exp/claim r_e[0] + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x20_msg_split_v0() {
    d2_slice_exp("message: exp/split v_0 + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x21_msg_block_ds_round1() {
    d2_slice_exp("message: block DS round 1 value 3 + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x22_msg_block_final_lo() {
    d2_slice_exp("message: block final lo + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x23_msg_block_final_att() {
    d2_slice_exp("message: block final att + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x24_msg_block_final_smax() {
    d2_slice_exp("message: block final smax_b + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x25_msg_x0_final() {
    d2_slice_exp("message: X0 smax final + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x26_msg_x0_round0() {
    d2_slice_exp("message: X0 round 0 + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x27_msg_ylo_root() {
    d2_slice_exp("message: Y_lo root byte");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x28_msg_yhi_root() {
    d2_slice_exp("message: Y_hi root byte");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x29_msg_ylo_zeta() {
    d2_slice_exp("message: Y_lo slot value at zeta + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x30_msg_yhi_zeta() {
    d2_slice_exp("message: Y_hi slot value at zeta + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x31_msg_tab_ds_round1() {
    d2_slice_exp("message: TabExp DS round 1 + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x32_msg_tab_final() {
    d2_slice_exp("message: TabExp final + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x33_msg_ylo_rho() {
    d2_slice_exp("message: Y_lo slot value at rho_T + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x34_msg_yhi_zero() {
    d2_slice_exp("message: Y_hi slot value at zero + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x35_msg_wit_root() {
    d2_slice_exp("message: an exp witness-tree root + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x36_msg_stmt_d() {
    d2_slice_exp("message: statement D_b[0] of head 0 + 1");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x37_msg_sc4_round_short() {
    d2_slice_exp("message: SC4 block DS one round too few");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x38_msg_sc5_round0_long() {
    d2_slice_exp("message: SC5 block DS round 0 with d + 2 evaluations");
}

#[test]
fn the_full_layer_refuses_the_exp_class_x39_msg_g5_root_q0() {
    d2_slice_exp("message: G5 exp witness-tree root Q = 0");
}

/// The composed run is in the proof's order (spec 9.7 R-f (1)): per head,
/// `exp/claim`, `exp/split`, then per block E2-E4 and at once its scores
/// matmul (`kv` rounds), before the next block's row point; X0 after all.
#[test]
fn the_composed_run_puts_each_scores_matmul_right_after_its_block() {
    let (st, ew) = std_slice();
    let s = slice_shape(&st, &ew);
    let mats: Vec<Mats> = (0..ew.heads.len()).map(|h| mats_selector(&s, h)).collect();
    let o = Opts::honest_mm(Cheat::default(), Kill::default());
    let r = run_full(&s, &s.ew, &mats, &e5_as(&s, E5::V5), &o);
    assert!(all_accept(&r));
    let ex = st.exp.as_ref().unwrap();
    let kv = mats[0].kv;
    let mut want: Vec<(u8, &[u8])> = Vec::new();
    let (ab, sq) = (KIND_ABSORB, 0x5Au8);
    for _h in 0..ex.heads() {
        want.push((ab, b"exp/claim"));
        want.push((ab, b"exp/split"));
        for &(nr, nc, _) in &ex.blocks() {
            want.extend(std::iter::repeat_n((sq, &b"sc/row_point"[..]), nr));
            want.extend(std::iter::repeat_n((sq, &b"sc/zc_point"[..]), nr + nc));
            want.extend(std::iter::repeat_n((sq, &b"exp/batch"[..]), 6));
            for _ in 0..nr + nc {
                want.push((ab, b"sc/round"));
                want.push((sq, b"sc/ch"));
            }
            want.push((ab, b"sc/finals"));
            want.push((sq, b"sc/slot_point"));
            want.push((sq, b"sc/slot_point"));
            for _ in 0..kv {
                want.push((ab, b"sc/round"));
                want.push((sq, b"sc/ch"));
            }
        }
    }
    want.push((sq, b"sc/claim_batch"));
    let i = r.tags.iter().position(|t| t.1 == b"exp/claim").unwrap();
    let got: Vec<(u8, &[u8])> = r.tags[i..i + want.len()]
        .iter()
        .map(|&(k, t)| (k, t))
        .collect();
    let show = |v: &[(u8, &[u8])]| -> Vec<String> {
        v.iter()
            .map(|(k, t)| format!("{k:02x} {}", String::from_utf8_lossy(t)))
            .collect()
    };
    println!(
        "RF1 order: {} events from exp/claim to the first X0 squeeze",
        want.len()
    );
    assert_eq!(show(&got), show(&want), "R-f (1) order");
}

mod coverage;
mod head4096;
mod variants;

// ---- one layer's attention heads chained in the proof's order (R-f (1))

/// The `av` matmul `num = e V4` of one head: `e` is the dense `S x S` exp
/// matrix (element `k + S i`), `V4` is `4 V'` (`S x 2^nc`, element `j + 2^nc k`),
/// so `z = num 2^(out_frac - num_frac) = e V'` is an integer.
struct Av {
    nc: usize,
    e: Vec<E>,
    v4: Vec<E>,
}

/// The av matmul prover on the chain: rounds and the 2 finals; the `e`
/// final is the dense exp claim at `(kpt, r_i)`.
fn prove_av<F: FsChain>(av: &Av, ns: usize, cl: &EvalClaim<E>, ch: &mut F) -> (MmProof, Vec<E>) {
    let (r_j, r_i) = cl.point.split_at(av.nc);
    let s = 1usize << ns;
    let (ei, ej) = (eq_table(r_i), eq_table(r_j));
    let a: Vec<E> = (0..s)
        .map(|k| (0..s).fold(E::from(0u64), |acc, i| acc + ei[i] * av.e[k + s * i]))
        .collect();
    let b: Vec<E> = (0..s)
        .map(|k| {
            (0..1usize << av.nc).fold(E::from(0u64), |acc, j| {
                acc + ej[j] * av.v4[j + (k << av.nc)]
            })
        })
        .collect();
    let (rounds, kpt, fin) = prove_rounds(vec![a, b], 2, &|v: &[E]| v[0] * v[1], ch);
    let pr = MmProof {
        rounds: rounds.iter().map(|r| [r[0], r[1], r[2]]).collect(),
        a_final: fin[0],
        b_final: fin[1],
        kpt: kpt.clone(),
    };
    (pr, kpt)
}

/// The av matmul verifier: round sums, the product, `V4` by the oracle;
/// returns the dense exp claim `(kpt ++ r_i, a_final)` for E1.
fn verify_av<F: FsChain>(
    av: &Av,
    ns: usize,
    cl: &EvalClaim<E>,
    pr: &MmProof,
    ch: &mut F,
) -> Result<CastClaim<E>, String> {
    let rounds: Vec<Vec<E>> = pr.rounds.iter().map(|r| r.to_vec()).collect();
    clear_reject();
    let Some((kpt, want)) = verify_rounds(cl.value, ns, 2, &rounds, ch) else {
        return Err(format!("{:?} in the av matmul rounds", last_reject()));
    };
    if want != pr.a_final * pr.b_final {
        return Err("av matmul final product".into());
    }
    let (r_j, r_i) = cl.point.split_at(av.nc);
    let vpt: Vec<E> = r_j.iter().chain(&kpt).copied().collect();
    if mle(&av.v4, &vpt) != pr.b_final {
        return Err("V claim (operand oracle)".into());
    }
    Ok(CastClaim {
        r_out: kpt.iter().chain(r_i).copied().collect(),
        y: pr.a_final,
    })
}

/// What the chain test changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Chain {
    Honest,
    /// Requant `z + 1` at one element of head 0, `q` kept, legs refit.
    ReqZ,
    /// Bit 0 of `lo` at a `hi > 0` cell of head 0, `A` refit (R2 shape).
    ExpIndex,
}

/// The units in [`rf1_order`]: per head requant (Q0-Q5), its av matmul, exp
/// E1-E5 with each block's scores matmul; then the casts; the epilogue
/// last. Prover `LayerP`, verifier `LayerV`, one chain. `Err` names the
/// refusal.
fn head_chain(what: Chain) -> Result<(), String> {
    use crate::fasr_next::cast_exact::{LayerV, Unit};
    use crate::fasr_next::harness::{LayerP, req_witness};
    let (st, wits, _, ew0, _, _) = mixed_slice();
    // The cast claims of mixed_slice (same points), at this file's field E.
    let cclaims: Vec<CastClaim<E>> = st
        .casts
        .iter()
        .zip(&wits)
        .enumerate()
        .map(|(i, (c, w))| {
            let r_out = pts(100 + i as u64, c.n());
            let val: Vec<E> = w
                .codes
                .iter()
                .map(|&k| E::from_base(embed_i128(c.table.rows[k].val as i128)))
                .collect();
            let inv = E::from_base(B::from(1u64 << c.p.q.f)).inverse().unwrap();
            CastClaim {
                y: inv * mle(&val, &r_out),
                r_out,
            }
        })
        .collect();
    let ex = st.exp.as_ref().unwrap().clone();
    let (ns, s) = (ex.log_s, 1usize << ex.log_s);
    let sh = slice_shape(&st, &ew0);
    let mats: Vec<Mats> = (0..ex.heads()).map(|h| mats_selector(&sh, h)).collect();
    let nc = st.reqs[0].col_vars();
    // V' small, e from the witness; z = e V' exactly.
    let mut avs = Vec::new();
    let mut zs: Vec<Vec<i128>> = Vec::new();
    for (h, hw) in ew0.heads.iter().enumerate() {
        let e: Vec<i128> = exp_prove::dense_e(&ex, hw)
            .iter()
            .map(|&b| canon(b) as i128)
            .collect();
        let vp: Vec<i128> = (0..s << nc)
            .map(|t| (rnd(h as u64 + 9, t as u64) % 11) as i128 - 5)
            .collect();
        let z: Vec<i128> = (0..s << nc)
            .map(|x| {
                let (i, j) = (x >> nc, x & ((1 << nc) - 1));
                (0..s).map(|k| e[k + s * i] * vp[j + (k << nc)]).sum()
            })
            .collect();
        avs.push(Av {
            nc,
            e: e.iter().map(|&v| embed::<E>(v)).collect(),
            v4: vp.iter().map(|&v| embed::<E>(4 * v)).collect(),
        });
        zs.push(z);
    }
    let mut ew = ew0.clone();
    let mut fz = zs.clone();
    match what {
        Chain::Honest => {}
        Chain::ReqZ => {
            let d = &st.reqs[0].d;
            let q = |z: i128, d: u64| {
                let (sg, m) = honest_sigma_m(z, d);
                (1 - 2 * sg as i128) * m as i128
            };
            let x = (0..fz[0].len())
                .find(|&x| q(fz[0][x] + 1, d[x >> nc]) == q(fz[0][x], d[x >> nc]))
                .unwrap();
            fz[0][x] += 1;
        }
        Chain::ExpIndex => {
            let (b, x) = shape_cell(&sh, false).expect("a hi > 0 cell");
            let bw = &mut ew.heads[0].blocks[b];
            bw.lo[x] ^= 1;
            bw.a[x] = ex.tab[bw.lo[x] as usize];
        }
    }
    let rws: Vec<ReqWitness> = st
        .reqs
        .iter()
        .zip(&fz)
        .map(|(ri, z)| req_witness(ri, rt_t(), z, &ri.d, &|_, z, d| honest_sigma_m(z, d)))
        .collect();
    // The wo matmul's claim on q (harness input), from the requant witness.
    let rcl: Vec<CastClaim<E>> = st
        .reqs
        .iter()
        .zip(&rws)
        .enumerate()
        .map(|(h, (ri, rw))| {
            let r_out = pts(200 + h as u64, ri.n());
            let two_s = pow2::<E>(rt_t() as i64);
            let q: Vec<E> = (0..1usize << ri.n())
                .map(|x| {
                    let c = |k: usize| E::from_base(rw.cols[k][x]);
                    (E::from(1u64) - c(0) - c(0)) * (c(1) + two_s * c(2))
                })
                .collect();
            CastClaim {
                y: pow2::<E>(-(ri.p.out_frac as i64)) * mle(&q, &r_out),
                r_out,
            }
        })
        .collect();
    let order: Vec<Unit> = rf1_order(&st);
    let nbh = ex.blocks().len();
    let eat = |b: usize, c: &EvalClaim<E>| consume(ns, sh.nd, ex.blocks()[b], c);
    // Prover.
    let mut ph = phase1_x(&st, &wits, &rws, Some(&ew));
    let mut pch = chain_for(E::FIELD_ID, 0);
    absorb_p2(&st, &ph, &mut pch);
    let mut avp: Vec<MmProof> = Vec::new();
    let mut smp: Vec<MmProof> = Vec::new();
    let pr = {
        let mut lp = LayerP::begin(
            &st,
            &mut ph,
            &wits,
            &rws,
            Some(&ew),
            Cheat::default(),
            &mut pch,
        );
        let mut ecl: Option<CastClaim<E>> = None;
        for u in &order {
            match *u {
                Unit::Cast(i) => {
                    lp.cast(i, &cclaims[i], &mut pch);
                }
                Unit::Req(h) => {
                    let q5 = lp.req(h, &rcl[h], &mut pch);
                    let (p, kpt) = prove_av(&avs[h], ns, &q5, &mut pch);
                    let (_, r_i) = q5.point.split_at(nc);
                    ecl = Some(CastClaim {
                        r_out: kpt.iter().chain(r_i).copied().collect(),
                        y: p.a_final,
                    });
                    avp.push(p);
                }
                Unit::Exp(h) => {
                    let cl = ecl.take().unwrap();
                    let mut hook = |b: usize, c: &EvalClaim<E>, ch: &mut dyn FsChain| {
                        let mut ch = ch;
                        smp.push(prove_mm(
                            &mats[h],
                            ns,
                            &eat(b, c),
                            Mm::Honest,
                            &mut D2Chan(&mut ch),
                        ));
                    };
                    lp.exp_head(h, &cl, &mut pch, &mut hook);
                }
            }
        }
        lp.finish(&mut pch)
    };
    // Verifier.
    let mut vch = RecordingChain::new(chain_for(E::FIELD_ID, 0));
    absorb_p2(&st, &ph, &mut vch);
    let mut why: Option<String> = None;
    let r = (|| {
        let mut v = LayerV::begin(&st, &pr, &mut vch)?;
        let mut ecl: Option<CastClaim<E>> = None;
        let (mut ka, mut ks) = (0usize, 0usize);
        for u in &order {
            match *u {
                Unit::Cast(i) => {
                    v.cast(i, &cclaims[i], &mut ph.oracle)?;
                }
                Unit::Req(h) => {
                    let q5 = v.req(h, &rcl[h], &mut ph.oracle)?;
                    let mut ch = v.chain();
                    match verify_av(&avs[h], ns, &q5, &avp[ka], &mut ch) {
                        Ok(c) => ecl = Some(c),
                        Err(e) => {
                            why = Some(format!("av matmul of head {h}: {e}"));
                            return None;
                        }
                    }
                    ka += 1;
                }
                Unit::Exp(h) => {
                    let cl = ecl.take()?;
                    let mut hook = |b: usize, c: &EvalClaim<E>, ch: &mut dyn FsChain| {
                        let mut ch = ch;
                        let r = mm_d2_one(&mats[h], ns, (h, b), &eat(b, c), &smp[ks], &mut ch);
                        ks += 1;
                        r.map_err(|e| why = Some(e)).ok()
                    };
                    v.exp_head(h, &cl, &mut ph.oracle, &mut hook)?;
                }
            }
        }
        v.finish(&mut ph.oracle)
    })();
    let _ = nbh;
    match r {
        Some(_) => {
            assert_eq!(pch.digest(), vch.digest(), "chain transcripts agree");
            Ok(())
        }
        None => Err(why
            .unwrap_or_else(|| format!("slice {:?} ({})", last_reject(), last_tags(&vch.events)))),
    }
}

#[test]
fn heads_chained_in_the_proofs_order_accept_and_refuse_at_their_binders() {
    let r = head_chain(Chain::Honest);
    println!("CHAIN honest (R-f (1): per head requant, av matmul, exp + scores matmuls; casts): {r:?}");
    assert_eq!(r, Ok(()));
    let r = head_chain(Chain::ReqZ);
    let v = match &r {
        Err(e) if e.starts_with("av matmul of head 0: Some(ScRoundSum)") => {
            format!("REJECTED at {e}")
        }
        _ => format!("NOT AT THE EXPECTED SITE: {r:?}"),
    };
    println!("FORGERY chain requant z + 1, q kept, legs refit: {v}");
    assert!(v.starts_with("REJECTED"));
    let r = head_chain(Chain::ExpIndex);
    let v = match &r {
        Err(e) if e.ends_with("Some(ScRoundSum) in round 0 of the scores matmul") => {
            format!("REJECTED at {e}")
        }
        _ => format!("NOT AT THE EXPECTED SITE: {r:?}"),
    };
    println!("FORGERY chain exp index bit 0 of lo at hi > 0, A refit: {v}");
    assert!(v.starts_with("REJECTED"));
}
