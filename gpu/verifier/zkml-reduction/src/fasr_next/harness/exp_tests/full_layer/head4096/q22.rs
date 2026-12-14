//! Q22, the no-wrap family: a wrap search at the requant slice (tier A) and
//! the wrap on a composed version-4 head chain (tier B), field_k3.
//!
//! T3 (D-26D, R2' D-aware V cast cap at 0x04 and 0xF4): tier B now carries
//! a real V cast unit. The `av` V claim goes through a join into the V cast
//! of the verifier (`LayerV::cast`, never `Binders::of_witness`) at `V_S`.
//! The wrap rows assert REFUSED at both statement bytes. On a trunk without
//! the cap they are ACCEPTED, so those assertions FAIL there (the positive
//! control of the suite). The oracle (`requant_ref`) and the lift forger of
//! the 24 Nov vehicle are unchanged. Plant codes and the V code index come
//! from the OCP E4M3 definition below, never from the cap code or the table.
//! A row here never counts as a caught forgery in the M2 count table.

use super::*;
use crate::cast_exact_ref::{CastSpec, requant_ref, to_field};
use crate::fasr_next::cast_exact::Unit as U;
use crate::fasr_next::field::{canon, gl3::Gl3, lift_centred};
use crate::fasr_next::harness::tests::composed::selector;
use crate::fasr_next::harness::{clear_b1_sim, honest_sigma_m, req_row, set_b1_sim};
use crate::fasr_next::mlph::MlpH;
use crate::fasr_next::requant::req_legs;
use crate::fasr_next::site::{clear_reject, last_reject};
use crate::skel::b1p::B1Layer;
use crate::skel::v4sites::{site_inst, site_witness};
use ark_ff::Field;
use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams, STMT_V4};

const SPLIT: u32 = 24;
/// `num_frac`: the frac of the V cast.
const V_S: u32 = 22;
const Q_AV: i128 = (1 << 31) - 1;
const PP: i128 = 0xFFFF_FFFF_0000_0001;
const N_BUCKET: usize = 16_384;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// One slice decode: the forger's lift witness through the verifier's legs.
#[derive(Clone, Copy, Debug)]
struct Dec {
    wrap: bool,
    acc: bool,
    q_acc: i128,
    q_true: i128,
    forged: bool,
}

/// `z` is the field value; `real` is the integer the quotient is owed for
/// (a mutant oracle passes the lift itself as `real`).
fn dec_at(zf: B, d: u64, real: Option<i128>, real_d: i128) -> Dec {
    let zl = lift_centred(zf);
    let row = req_row(SPLIT, 0, zl, d, &|_, z, dd| honest_sigma_m(z, dd));
    let legs = req_legs(SPLIT, row[0], row[1], row[2], row[3], row[4], zf, B::from(d), B::from(d / 2));
    let ws = [SPLIT, REQ_QB - SPLIT, SPLIT, REQ_DMB - SPLIT, SPLIT, REQ_DMB - SPLIT];
    let acc = legs.iter().zip(ws).all(|(l, w)| canon(*l) < (1u64 << w));
    let sg = canon(row[0]) as i128;
    let m = canon(row[1]) as i128 + ((canon(row[2]) as i128) << SPLIT);
    let q_acc = (1 - 2 * sg) * m;
    let r = real.unwrap_or(zl);
    let q_true = requant_ref(r, real_d);
    Dec { wrap: zl != r, acc, q_acc, q_true, forged: acc && q_acc != q_true }
}

fn dec(z: i128, d: u64, mutant: bool) -> Dec {
    let zf = B::from(to_field(z));
    dec_at(zf, d, (!mutant).then_some(z), d as i128)
}

fn exp_tab() -> d1::TabExp {
    let k = kat();
    let cfg = cfg_of(
        &k["EXPC CFG (db, nd, frac, out)"]
            .trim_matches(|c| c == '(' || c == ')')
            .split(", ")
            .map(|x| x.parse().unwrap())
            .collect::<Vec<u32>>(),
    );
    d1::TabExp::build(&d1::ExpTables::build(cfg).unwrap()).unwrap()
}

/// Finite VAL of the version-4 V cast at `V_S` (code value x 2^V_S).
fn v_vals() -> Vec<i64> {
    let c = site_inst(STMT_V4, cast_kind::V, 0, 5, V_S, V_S).expect("a version-4 V site");
    c.table.rows.iter().filter(|r| r.lo <= r.hi).map(|r| r.val).collect()
}

fn has_val(vals: &[i64], v: i64) -> i64 {
    assert!(vals.contains(&v), "VAL {v} is not a code value at frac {V_S}");
    v
}

fn put_result(name: &str, lines: &[String]) {
    if let Ok(dir) = std::env::var("Q22_OUT") {
        let p = std::path::Path::new(&dir).join(name);
        std::fs::write(&p, lines.join("\n") + "\n").expect("write the result file");
    }
}

/// Tier A: the wrap search at the slice, the planted fixtures, the edges,
/// the mutant-oracle control and the Q22 direction (`out_frac < num_frac`).
#[test]
#[ignore = "Q22 tier A: run by name"]
fn q22_tier_a_wrap_search_at_the_requant_slice() {
    let tab = exp_tab();
    let t0 = tab.t[0] as i128;
    assert_eq!(t0, 1 << 20, "TabExp[0] = 2^20");
    let vals = v_vals();
    let mut big: Vec<i64> = vals.iter().map(|v| v.abs()).collect();
    big.sort_unstable();
    big.dedup();
    let top: Vec<i64> = big[big.len() - 32..].to_vec();
    let (v8, v256) = (has_val(&vals, 8 << V_S), has_val(&vals, 256 << V_S));
    let mut out: Vec<String> = Vec::new();
    let mut fails: Vec<String> = Vec::new();
    // Fixtures: (name, z, D); z = sum e VAL 2^(avn - V_S).
    let fix = [
        ("FIX-A avn 28, 4096 keys, code 8", 4096 * t0 * (v8 as i128) << 6, 4096 * t0),
        ("FIX-B avn 32, 16 keys, code 256", 16 * t0 * (v256 as i128) << 10, 16 * t0),
        ("FIX-C avn 36, 1 key, code 256", t0 * (v256 as i128) << 14, t0),
        ("FIX-D avn 28, 511 of 512 keys, code 256", 511 * t0 * (v256 as i128) << 6, 512 * t0),
        ("FIX-B' avn 36, 15 of 16 keys, code 256", 15 * t0 * (v256 as i128) << 14, 16 * t0),
    ];
    for (name, z, d) in fix {
        let (r, mu) = (dec(z, d as u64, false), dec(z, d as u64, true));
        let line = format!(
            "Q22A FIXTURE {name}: z_int {z} D {d} wrap {} accepted {} q_accepted {} q_true {} forged {}; mutant oracle forged {}",
            r.wrap, r.acc, r.q_acc, r.q_true, r.forged, mu.forged
        );
        println!("{line}");
        out.push(line);
        if !(r.wrap && r.forged && !mu.forged) {
            fails.push(format!("fixture {name}"));
        }
    }
    // Edges at D: top honest, top + 1, E(D) - 1, E(D), and the negatives.
    for d in [3u64, 1 << 20, 1 << 24, (1 << 31) + 1, 1 << 32] {
        let di = d as i128;
        let topz = Q_AV * di + di / 2;
        let e = PP - topz;
        let mut want: Vec<(i128, bool, bool)> = vec![(topz, true, false), (-topz, true, false), (e, true, true), (-e, true, true)];
        if topz + 1 < e {
            want.extend([(topz + 1, false, false), (e - 1, false, false)]);
        }
        for (z, acc, forged) in want {
            let r = dec(z, d, false);
            let ok = r.acc == acc && r.forged == forged;
            let line = format!("Q22A EDGE D {d} z {z}: accepted {} forged {} (want {acc} {forged}) {}", r.acc, r.forged, if ok { "OK" } else { "BAD" });
            println!("{line}");
            out.push(line);
            if !ok {
                fails.push(format!("edge D {d} z {z}"));
            }
        }
    }
    // Buckets: (name, avn range, log2 D floor, gated).
    let buckets: [(&str, (u32, u32), u32, bool); 4] = [
        ("avn 23-28, D >= 2^28", (23, 28), 28, true),
        ("avn 29-35, D >= 2^21", (29, 35), 21, true),
        ("avn 36-37, D >= 2^21", (36, 37), 21, true),
        ("avn 22, any D", (22, 22), 0, false),
    ];
    let mut g = Lcg(0x0022_5EED);
    for (name, (a0, a1), dlo, gated) in buckets {
        let (mut n, mut tries, mut wrapped, mut forged, mut acc) = (0usize, 0usize, 0usize, 0usize, 0usize);
        while n < N_BUCKET && tries < 8 * N_BUCKET {
            tries += 1;
            let avn = a0 + g.below((a1 - a0 + 1) as u64) as u32;
            let ncol = (if dlo >= 28 { 256 + g.below(4096 - 256 + 1) } else { 1 + g.below(4096) }) as usize;
            let flat = g.below(2) == 0;
            let es: Vec<i128> = (0..ncol)
                .map(|_| if flat { t0 } else { tab.t[g.below(1 << 21) as usize] as i128 })
                .collect();
            let d: i128 = es.iter().sum();
            if d == 0 || d > 1 << 32 || d < 1 << dlo {
                continue;
            }
            let one = g.below(2) == 0;
            let sgn = if g.below(2) == 0 { 1 } else { -1 };
            let c1 = top[g.below(top.len() as u64) as usize] as i128 * sgn;
            let num: i128 = es
                .iter()
                .map(|&e| e * (if one { c1 } else { vals[g.below(vals.len() as u64) as usize] as i128 }))
                .sum();
            let z = num << (avn - V_S);
            let r = dec(z, d as u64, false);
            n += 1;
            wrapped += r.wrap as usize;
            acc += r.acc as usize;
            forged += r.forged as usize;
        }
        let line = format!("Q22A BUCKET {name}: draws {n} wrapped {wrapped} accepted {acc} forged {forged}");
        println!("{line}");
        out.push(line);
        if n < N_BUCKET || (gated && wrapped == 0) || (!gated && forged != 0) {
            fails.push(format!("bucket {name}"));
        }
    }
    // Q22 direction at the slice: z = num 2^-k with num not a multiple of 2^k.
    let (mut acc2, mut forged2) = (0usize, 0usize);
    for _ in 0..4096 {
        let k = 1 + g.below(16) as u32;
        let mut num = g.below(1 << 41) as i128 - (1 << 40);
        if num % (1 << k) == 0 {
            num += 1;
        }
        let d = 1 + g.below(1 << 32);
        let zf = B::from(to_field(num)) * B::from(1u64 << k).inverse().unwrap();
        let r = dec_at(zf, d, Some(num), (d as i128) << k);
        acc2 += r.acc as usize;
        forged2 += r.forged as usize;
    }
    let ex = {
        let d = (1u64 << 31) + 1;
        dec_at(B::from(to_field(1)) * B::from(4u64).inverse().unwrap(), d, Some(1), (d as i128) << 2)
    };
    let line = format!(
        "Q22A DIRECTION out_frac < num_frac: draws 4096 accepted {acc2} forged {forged2}; num 1, k 2, D 2^31+1: accepted {} q_accepted {} real {}",
        ex.acc, ex.q_acc, ex.q_true
    );
    println!("{line}");
    out.push(line);
    if !(ex.forged && ex.q_acc == -Q_AV && ex.q_true == 0) {
        fails.push("direction example".into());
    }
    let verdict = format!("Q22A RESULT fails={} {fails:?}", fails.len());
    println!("{verdict}");
    out.push(verdict);
    println!(
        "FORGERY q22_tier_a_wrap_search: {}",
        if fails.is_empty() { "[REFUSED] all_wrap_buckets_zero_forgeries" } else { "ACCEPTED" }
    );
    put_result("q22_tier_a.txt", &out);
    assert!(fails.is_empty(), "{fails:?}");
}

/// `g_verify_av` without the operand oracle on V: the exp claim for the exp
/// head and the V claim (point `r_j ++ kpt`, value the matmul's `b` final)
/// that the V cast must bind.
fn g_verify_av_v<C: ChallengeField, F: FsChain>(
    ns: usize,
    cl: &EvalClaim<C>,
    pr: &GMm<C>,
    ch: &mut F,
) -> Result<(CastClaim<C>, EvalClaim<C>), String> {
    clear_reject();
    let Some((kpt, want)) = verify_rounds(cl.value, ns, 2, &pr.rounds, ch) else {
        return Err(format!("{:?} in the av matmul rounds", last_reject()));
    };
    if want != pr.a_final * pr.b_final {
        return Err("av matmul final product".into());
    }
    let (r_j, r_i) = cl.point.split_at(ND);
    let vpt: Vec<C> = r_j.iter().chain(&kpt).copied().collect();
    Ok((
        CastClaim { r_out: kpt.iter().chain(r_i).copied().collect(), y: pr.a_final },
        EvalClaim { point: vpt, value: pr.b_final },
    ))
}

/// What tier B runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    /// In-range column-0 code: the honest twin.
    Honest,
    /// The honest twin with requant `z + 1`, `q` kept, legs refit.
    ReqZ,
    /// The wrap code (+256 on `S - 1` keys), the forger's witness from the
    /// centred lift.
    Wrap,
    /// `Wrap` with code -256.
    WrapNeg,
    /// Code 224 (the K4 boundary at avn 28), keys chosen so that `z` lands
    /// inside the alias window and the forger's lift is accepted at base.
    Wrap224,
    /// The wrap code, the witness from the unreduced integer `z`.
    Unreduced,
    /// One key of column 0 holds code 120 (the first grid step above the cap
    /// 112 at S 512, avn 28). Nothing wraps: the requant decodes honestly, so
    /// only the V cast table can refuse it (attribution control).
    OverCap,
    /// The honest twin proved against the UNCAPPED V table while the verifier
    /// holds the capped one (completeness and table binding control).
    ProverFullTable,
}

impl Row {
    /// Rows whose V column holds a code above the D-aware cap.
    fn is_wrap(self) -> bool {
        matches!(self, Row::Wrap | Row::WrapNeg | Row::Wrap224)
    }
}

/// OCP E4M3 magnitude of code `k` (0..=126), in units of 2^-9 (the format
/// text: subnormal `m 2^-9`, normal `(8 + m) 2^(e - 1) 2^-9`).
fn e4m3_mag(k: usize) -> i128 {
    let (e, m) = ((k >> 3) as u32, (k & 7) as i128);
    if e == 0 { m } else { (8 + m) << (e - 1) }
}

/// Row index of the V code table for the integer image `val = value 2^V_S`:
/// positive codes `k`, negative codes `128 + k`. Never read from a table.
fn e4m3_index(val: i64) -> usize {
    if val == 0 {
        return 0;
    }
    let sh = V_S - 9;
    let a = val.unsigned_abs();
    assert_eq!(a & ((1u64 << sh) - 1), 0, "VAL {val} is not a multiple of 2^-9 at V_S");
    let mag = (a >> sh) as i128;
    let k = (0..127usize).find(|&k| e4m3_mag(k) == mag).unwrap_or_else(|| panic!("VAL {val} is not an E4M3 code"));
    if val < 0 { 128 + k } else { k }
}

/// The integer image of code value `mag` (units 2^-9) at `V_S`.
fn e4m3_val(mag: i128) -> i64 {
    (mag << (V_S - 9)) as i64
}

/// `E(D) = p - Q D - floor(D/2)`, the alias edge.
fn alias_edge(d: i128) -> i128 {
    PP - Q_AV * d - d / 2
}

/// Column-0 magnitudes (units 2^-9) of keys `1..s` for `Wrap224`: code 224
/// first, then the largest codes below it, until the sum `S` puts
/// `z = t0 2^(avn - 9) S` at the middle of the alias window
/// `[E(D), p + Q D + D/2]` of the last row (`D = s t0`). Returns the
/// magnitudes and the window in `S` units.
fn plant_224(s: usize, avn: u32, t0: i128) -> (Vec<i128>, (i128, i128)) {
    let d = s as i128 * t0;
    let u = t0 << (avn - 9);
    let lo = (alias_edge(d) + u - 1) / u;
    let hi = (PP + Q_AV * d + d / 2) / u;
    let (cap_k, mut left) = (118usize, (lo + hi) / 2);
    assert_eq!(e4m3_mag(cap_k), 224 * 512, "code 224 is k 118");
    let mut mags = Vec::new();
    while left > 0 && mags.len() < s - 1 {
        let k = (0..=cap_k).rev().find(|&k| e4m3_mag(k) <= left).unwrap();
        if e4m3_mag(k) == 0 {
            break;
        }
        mags.push(e4m3_mag(k));
        left -= e4m3_mag(k);
    }
    assert_eq!(mags.len().min(1), 1, "plant has keys");
    assert_eq!(mags[0], 224 * 512, "the plant leads with code 224");
    let sum: i128 = mags.iter().sum();
    assert!(lo <= sum && sum <= hi, "plant sum {sum} outside the window [{lo}, {hi}]");
    (mags, (lo, hi))
}

/// Column-0 integer image per key (`s` entries; key 0 is 0).
fn col0_vals(row: Row, s: usize, avn: u32, t0: i128) -> Vec<i64> {
    let mut c = vec![0i64; s];
    match row {
        Row::Honest | Row::ReqZ | Row::ProverFullTable => c.iter_mut().skip(1).for_each(|v| *v = 1i64 << (52 - avn)),
        Row::Wrap | Row::Unreduced => c.iter_mut().skip(1).for_each(|v| *v = e4m3_val(256 * 512)),
        Row::WrapNeg => c.iter_mut().skip(1).for_each(|v| *v = -e4m3_val(256 * 512)),
        Row::OverCap => c[1] = e4m3_val(120 * 512),
        Row::Wrap224 => {
            for (k, m) in plant_224(s, avn, t0).0.iter().enumerate() {
                c[k + 1] = e4m3_val(*m);
            }
        }
    }
    c
}

/// The V cast of the statement, as the verifier derives it: the production
/// gate (`r2p_on`) and the production per-group cap (`v_group_caps`) on the
/// statement's own `D` values; the instance is the production capped
/// constructor. Returns the instance and its cap code (`None`: uncapped).
fn v_cast_verifier(sv: u8, ns: usize, avn: u32, ex: &crate::fasr_next::exp::ExpLayer) -> (CastInst, Option<u32>) {
    let plain = site_inst(sv, cast_kind::V, 0, ns + ND, V_S, V_S).expect("a version-4 V site");
    if !crate::skel::full::r2p_on(sv) {
        return (plain, None);
    }
    let fi = crate::skel::full::FullIn {
        layer: 0,
        ns,
        nm: 1,
        nd: ND,
        n_q: 1,
        n_kv: 1,
        n1_frac: V_S,
        rope_out_frac: FR,
        v_pre_frac: V_S,
        out_frac: avn,
        order: REQ_ORDER_AVN,
        num_fracs: vec![V_S],
        cfg: crate::wide_exp::WideExpConfig { digit_bits: 8, num_digits: 2, frac_bits: 21, out_frac_bits: 21 },
        max_d: ex.max_d,
        denoms: ex.d.clone(),
        mlph: None,
        mlp_half: None,
        h_b1: None,
    };
    let kcap = crate::skel::full::v_group_caps(&fi).expect("a cap code exists at the fixture D")[0];
    (CastInst::new_capped(plain.p, kcap).expect("a capped V table"), Some(kcap))
}

/// How far a run got when it stopped.
#[derive(Clone, Debug)]
struct Run {
    res: Result<(), String>,
    ev: Option<Ev>,
    /// The step the verifier was in: "accepted", "av matmul", "v cast unit", "epilogue", ...
    stage: String,
    site: Option<Site>,
    tags: String,
    /// The V cast cap code of the verifier's statement (`None`: uncapped).
    kcap: Option<u32>,
}

/// 4 blocks of 8 cells, block maxima `400 2^f_b` (the v4layer B1 site).
fn h_ints() -> Vec<i128> {
    let (fb, neg) = ([10u32, 12, 12, 11], [false, true, false, true]);
    let mut v = vec![0i128; 4 << 3];
    for (b, (&f, &n)) in fb.iter().zip(&neg).enumerate() {
        let m = 400i128 << f;
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << 3) + i] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

/// Wide field values with integer image `m` at the site's wide frac.
fn wide_of(i: &CastInst, m: &[i128]) -> Vec<B> {
    let inv = B::from(2u64).pow([i.p.wide_frac as u64]).inverse().unwrap();
    m.iter().map(|&v| embed_i128(v) * inv).collect()
}

/// The planted cell's evidence.
#[derive(Clone, Debug)]
struct Ev {
    z_int: i128,
    lift: i128,
    d: u64,
    q_true: i128,
    q_witness: i128,
}

/// Tier B: 1 head at `S = 2^ns` in the R-f (1) order with its binders (av
/// matmul, exp with the scores matmuls, q and k joins and casts with their
/// producers) and the B1 `mlp.h` site a version-4 statement needs. Rows
/// `0..S-1` attend key 0 only; row `S-1` is uniform; column 0 carries the
/// planted code on keys `1..S`.
fn q22_head<C: ChallengeField>(sv: u8, ns: usize, avn: u32, row: Row) -> Run {
    let (s, w) = (1usize << ns, 1usize << ND);
    let tag = format!("Q22B S{s} avn {avn} sv {sv:#x} {row:?}");
    let up = avn - V_S;
    let tab = exp_tab();
    let cfg = {
        let k = kat();
        cfg_of(
            &k["EXPC CFG (db, nd, frac, out)"]
                .trim_matches(|c| c == '(' || c == ')')
                .split(", ")
                .map(|x| x.parse().unwrap())
                .collect::<Vec<u32>>(),
        )
    };
    let t0 = tab.t[0] as i128;
    // Casts: q_roped and k (version-4 non-saturable OCP448), then mlp.h B1.
    let mk = |kind: u8| site_inst(sv, kind, 0, ns + ND, FR, FR).expect("a version-4 site");
    let v_plain = site_inst(sv, cast_kind::V, 0, ns + ND, V_S, V_S).expect("a version-4 V site");
    let mut casts = vec![mk(cast_kind::Q_ROPED), mk(cast_kind::K), v_plain.clone()];
    let ci_v = 2usize;
    let b1 = B1Layer::build(CastSpec::OCP448, 3, &h_ints()).expect("honest B1");
    let (f_lo, f) = (b1.f_lo(), b1.f());
    casts.push(CastInst::mlp_h_v4(0, 5, 37, f_lo, f, MlpH::for_b1(37, 3, f_lo, f).unwrap()));
    let ci_h = 3usize;
    let hw = CastWitness {
        w: h_ints().iter().map(|&x| embed_i128(x)).collect(),
        codes: b1.index_column().iter().map(|&i| i as usize).collect(),
        leg_codes: None,
    };
    // Producers X M (2^ns x 4 times 4 x 2^ND): q rows 0..S-1 on axis 0;
    // k row 0 on axis 0, rows 1.. on axis 1; L = A = 2^13 (code 2 at f 12).
    let la: i64 = 1 << 13;
    let (mut xq, mut mq) = (vec![0i64; s * 4], vec![0i64; 4 * w]);
    let (mut xk, mut mk_) = (vec![0i64; s * 4], vec![0i64; 4 * w]);
    for i in 0..s - 1 {
        xq[4 * i] = 1;
    }
    mq[0] = la;
    xk[0] = 1;
    for j in 1..s {
        xk[1 + 4 * j] = 1;
    }
    mk_[0] = la;
    mk_[1 + w] = la;
    let wx = |x: &[i64], m: &[i64]| -> Vec<i128> {
        (0..s * w)
            .map(|t| {
                let (i, j) = (t / w, t % w);
                (0..4).map(|k| x[k + 4 * i] as i128 * m[j + w * k] as i128).sum()
            })
            .collect()
    };
    let dims = (ns, ND, 2usize);
    let prods: Vec<Prod<C>> = vec![prod_of(dims, &xq, &mq, C::from(1u64)), prod_of(dims, &xk, &mk_, C::from(1u64))];
    let ints = [wx(&xq, &mq), wx(&xk, &mk_)];
    let mut wits: Vec<CastWitness> = (0..2)
        .map(|i| site_witness(&casts[i], &wide_of(&casts[i], &ints[i]), sv).expect("honest q, k sites"))
        .collect();
    wits.push(CastWitness { w: Vec::new(), codes: Vec::new(), leg_codes: None });
    wits.push(hw.clone());
    let val = |i: usize| -> Vec<i64> { wits[i].codes.iter().map(|&c| casts[i].table.rows[c].val).collect() };
    let (qi, ki) = (val(0), val(1));
    let (ex, ew) = {
        let mut scores = vec![0i64; s * s];
        for i in 0..s {
            for j in 0..s {
                scores[j + s * i] = (0..w).map(|d| qi[d + w * i] * ki[d + w * j]).sum();
            }
        }
        build_exp(cfg, &tab, ns, ND, &[scores]).expect("shape builds")
    };
    drop(tab);
    let (v_ver, kcap) = v_cast_verifier(sv, ns, avn, &ex);
    casts[ci_v] = v_ver;
    println!("{tag}: V cast cap code {kcap:?}");
    let e_dense: Vec<u64> = exp_prove::dense_e(&ex, &ew.heads[0]).iter().map(|&b| canon(b)).collect();
    let last_ok = (0..s).all(|k| e_dense[k + s * (s - 1)] as i128 == t0);
    let early_ok = (0..s - 1).all(|i| (0..s).all(|k| e_dense[k + s * i] as i128 == (if k == 0 { t0 } else { 0 })));
    if !(last_ok && early_ok) {
        panic!("{tag}: exp pattern not built (last row uniform {last_ok}, early rows key 0 only {early_ok})");
    }
    // V at V_S: column 0 keys 1.. the planted code; key 0 of column 0 is 0;
    // the other columns the honest code 2^(30 - avn).
    let vals = v_vals();
    let v_h = has_val(&vals, 1i64 << (52 - avn));
    let c0 = col0_vals(row, s, avn, t0);
    let vp: Vec<i64> = (0..s * w).map(|t| if t % w != 0 { v_h } else { c0[t / w] }).collect();
    // The V witness is built by hand: a forger is not held to the prover's
    // refusals. Codes are the E4M3 indices of the values (never the table).
    wits[ci_v] = CastWitness {
        w: vp.iter().map(|&v| embed_i128(v as i128)).collect(),
        codes: vp.iter().map(|&v| e4m3_index(v)).collect(),
        leg_codes: None,
    };
    if matches!(row, Row::Honest | Row::ReqZ) {
        let ints_v: Vec<i128> = vp.iter().map(|&v| v as i128).collect();
        let hon = site_witness(&casts[ci_v], &wide_of(&casts[ci_v], &ints_v), sv).expect("honest V site witness");
        assert_eq!(hon.codes, wits[ci_v].codes, "{tag}: the hand-built V codes equal the honest site witness");
    }
    let mut z = vec![0i128; s * w];
    for i in 0..s {
        for kk in 0..s {
            let e = e_dense[kk + s * i] as i128;
            if e != 0 {
                for j in 0..w {
                    z[j + w * i] += e * vp[j + w * kk] as i128;
                }
            }
        }
    }
    for v in z.iter_mut() {
        *v <<= up;
    }
    let av = GAv {
        nc: ND,
        e: e_dense.iter().map(|&v| C::from(v)).collect(),
        v4: vp.iter().map(|&v| embed::<C>(v as i128)).collect(),
    };
    drop(e_dense);
    let ri = ReqInst {
        p: ReqParams {
            head: 0,
            out_frac: avn,
            num_frac: V_S,
            dmb: REQ_DMB,
            qb: REQ_QB,
            n_vars: (ns + ND) as u32,
            order: REQ_ORDER_AVN,
            form: REQ_FORM_H,
        },
        row_vars: ns as u32,
        d: ex.d_rows(0),
    };
    let x_star = w * (s - 1);
    if ri.d[s - 1] as i128 != s as i128 * t0 {
        panic!("{tag}: D of the last row {} != S 2^20", ri.d[s - 1]);
    }
    let st = LayerStmt {
        layer: 0,
        rt: crate::fasr_next::range::RT,
        policy: 0,
        casts: casts.clone(),
        reqs: vec![ri.clone()],
        exp: Some(ex.clone()),
        c2p: false,
        version: sv,
    };
    // The prover's statement: the verifier's, except in the table-binding control.
    let st_p = {
        let mut c = casts.clone();
        if row == Row::ProverFullTable {
            c[ci_v] = v_plain.clone();
        }
        LayerStmt { casts: c, ..st.clone() }
    };
    assert_eq!(st.stmt_version(), sv, "the statement carries the byte under test");
    assert_eq!(rf1_order(&st), [U::Req(0), U::Exp(0), U::Cast(0), U::Cast(1), U::Cast(ci_v), U::Cast(ci_h)]);
    // The requant witness.
    let mut fz = z.clone();
    let mut named = String::from("honest twin");
    match row {
        Row::Honest | Row::ProverFullTable | Row::OverCap => {}
        Row::ReqZ => {
            let q = |z: i128, d: u64| {
                let (sg, m) = honest_sigma_m(z, d);
                (1 - 2 * sg as i128) * m as i128
            };
            let x = (0..fz.len()).find(|&x| q(fz[x] + 1, ri.d[x >> ND]) == q(fz[x], ri.d[x >> ND])).unwrap();
            named = format!("z[{x}] {} -> {} (D = {}), q kept", fz[x], fz[x] + 1, ri.d[x >> ND]);
            fz[x] += 1;
        }
        Row::Wrap | Row::WrapNeg | Row::Wrap224 => {
            for v in fz.iter_mut() {
                *v = lift_centred(B::from(to_field(*v)));
            }
            named = "every cell from the centred lift of z mod p".into();
        }
        Row::Unreduced => {
            if embed_i128(z[x_star]) != B::from(to_field(z[x_star])) {
                panic!("{tag}: embed_i128 of the planted z is not z mod p");
            }
            named = "every cell from the unreduced integer z".into();
        }
    }
    let rws = vec![req_witness(&ri, crate::fasr_next::range::RT, &fz, &ri.d, &|_, z, d| honest_sigma_m(z, d))];
    let ev = {
        let c = |k: usize| canon(rws[0].cols[k][x_star]) as i128;
        let q_w = (1 - 2 * c(0)) * (c(1) + (c(2) << SPLIT));
        let zi = z[x_star];
        Ev { z_int: zi, lift: lift_centred(B::from(to_field(zi))), d: ri.d[s - 1], q_true: requant_ref(zi, ri.d[s - 1] as i128), q_witness: q_w }
    };
    drop((z, fz));
    println!(
        "{tag}: {named}; planted cell {x_star}: z_int {} lift {} D {} q_true {} q_witness {}",
        ev.z_int, ev.lift, ev.d, ev.q_true, ev.q_witness
    );
    if row == Row::OverCap {
        assert!(ev.z_int == ev.lift && ev.q_witness == ev.q_true && ev.q_true.abs() <= Q_AV, "{tag}: OverCap must not wrap: {ev:?}");
    }
    if row.is_wrap() {
        // A plant that does not wrap is a broken plant, not a refusal.
        let win = ev.z_int.abs() >= alias_edge(ev.d as i128) && ev.lift.abs() <= Q_AV * ev.d as i128 + ev.d as i128 / 2;
        assert!(
            ev.z_int != ev.lift && ev.q_witness != ev.q_true && win,
            "{tag}: the planted cell is not a forged alias (window {win}): {ev:?}"
        );
    }
    // Claims: the wo matmul's claim on q (from the witness) and mlp.h's.
    let rcl = {
        let rw = &rws[0];
        let r_out = pts(200, ri.n());
        let two_s = pow2::<C>(crate::fasr_next::range::RT as i64);
        let q: Vec<C> = (0..1usize << ri.n())
            .map(|x| {
                let c = |k: usize| C::from_base(rw.cols[k][x]);
                (C::from(1u64) - c(0) - c(0)) * (c(1) + two_s * c(2))
            })
            .collect();
        CastClaim { y: pow2::<C>(-(ri.p.out_frac as i64)) * mle(&q, &r_out), r_out }
    };
    let hc = &st.casts[ci_h];
    let hcl = {
        let r_out = pts::<C>(300, hc.n());
        let v: Vec<C> = hw.codes.iter().map(|&k| C::from_base(embed_i128(hc.table.rows[k].val as i128))).collect();
        CastClaim { y: pow2::<C>(-(hc.p.q.f as i64)) * mle(&v, &r_out), r_out }
    };
    let hsc = pow2::<C>(hc.p.q.f as i64 - hc.p.wide_frac as i64);
    let hprod = selector(hc.n(), hc.n() / 2, &hw.w, hsc);
    let mats = g_mats_qk::<C>(ns, ex.frac, &qi, &ki);
    let unit_inv = g_qk_unit::<C>(ex.frac).inverse().unwrap();
    let blocks = ex.blocks();
    let eat = |b: usize, c: &EvalClaim<C>| g_consume(ns, blocks[b], c);
    let inv_f = pow2::<C>(-(FR as i64));
    let qv: Vec<C> = qi.iter().map(|&v| embed::<C>(v as i128)).collect();
    let kvv: Vec<C> = ki.iter().map(|&v| embed::<C>(v as i128)).collect();
    let vvv: Vec<C> = vp.iter().map(|&v| embed::<C>(v as i128)).collect();
    drop((qi, ki, vp, ints));
    let vprod = selector(ns + ND, ns, &wits[ci_v].w, C::from(1u64));
    let inv_vs = pow2::<C>(-(V_S as i64));
    struct ClearB1;
    impl Drop for ClearB1 {
        fn drop(&mut self) {
            clear_b1_sim();
        }
    }
    set_b1_sim(Some(b1.sim()));
    let _clear = ClearB1;

    // ---- prover, R-f (1) order, then mlp.h
    let mut ph = phase1_x(&st_p, &wits, &rws, Some(&ew));
    let mut pch = chain_for(C::FIELD_ID, 0);
    absorb_p2(&st_p, &ph, &mut pch);
    let mut smp: Vec<GMm<C>> = Vec::new();
    let mut prp: Vec<ProdProof<C>> = Vec::new();
    let (avp, jq, jk, jv, vpp, hpp, pr) = {
        let mut lp = LayerP::begin(&st_p, &mut ph, &wits, &rws, Some(&ew), Cheat::default(), &mut pch);
        let q5 = lp.req(0, &rcl, &mut pch);
        let (avp, kpt) = g_prove_av(&av, ns, &q5, &mut pch);
        drop(av);
        let vpt_p: Vec<C> = q5.point.split_at(ND).0.iter().chain(&kpt).copied().collect();
        let vcl_p = EvalClaim { point: vpt_p.clone(), value: avp.b_final };
        let ecl = CastClaim { r_out: kpt.iter().chain(q5.point.split_at(ND).1).copied().collect(), y: avp.a_final };
        let (mut qc, mut kc) = (Vec::new(), Vec::new());
        {
            let mut hook = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
                let mut ch = ch;
                let p = g_prove_mm_bm(&mats, ns, &eat(b, c), Bm::Honest, &mut ch);
                absorb_ext(&mut ch, SC_FINALS, &[p.a_final, p.b_final]);
                let cl = eat(b, c);
                let (r_j, r_i) = cl.point.split_at(ns);
                qc.push(EvalClaim { point: p.kpt.iter().chain(r_i).copied().collect(), value: p.a_final });
                kc.push(EvalClaim { point: p.kpt.iter().chain(r_j).copied().collect(), value: p.b_final * unit_inv });
                smp.push(p);
            };
            lp.exp_head(0, &ecl, &mut pch, &mut hook);
        }
        drop(mats);
        let (jq, qj) = prove_join_fit(&qc, &qv, false, &mut pch);
        drop(qv);
        let c6 = lp.cast(0, &CastClaim { r_out: qj.point.clone(), y: qj.value * inv_f }, &mut pch);
        prp.push(prove_prod(&prods[0], &c6, cp::Mm::Honest, &mut pch));
        let (jk, kj) = prove_join_fit(&kc, &kvv, false, &mut pch);
        drop(kvv);
        let c6 = lp.cast(1, &CastClaim { r_out: kj.point.clone(), y: kj.value * inv_f }, &mut pch);
        prp.push(prove_prod(&prods[1], &c6, cp::Mm::Honest, &mut pch));
        let (jv, vj) = prove_join_fit(std::slice::from_ref(&vcl_p), &vvv, false, &mut pch);
        drop(vvv);
        let c6 = lp.cast(ci_v, &CastClaim { r_out: vj.point.clone(), y: vj.value * inv_vs }, &mut pch);
        let vpp = prove_prod(&vprod, &c6, cp::Mm::Honest, &mut pch);
        let c6 = lp.cast(ci_h, &hcl, &mut pch);
        let hpp = prove_prod(&hprod, &EvalClaim { point: c6.point.clone(), value: c6.value * hsc }, cp::Mm::Honest, &mut pch);
        (avp, jq, jk, jv, vpp, hpp, lp.finish(&mut pch))
    };

    // ---- verifier, same order, one chain
    let mut vch = RecordingChain::new(chain_for(C::FIELD_ID, 0));
    absorb_p2(&st, &ph, &mut vch);
    let mut why: Option<String> = None;
    let mut events: Vec<String> = Vec::new();
    let step = std::cell::Cell::new("begin");
    clear_reject();
    let r = (|| {
        step.set("layer begin");
        let mut v = LayerV::begin(&st, &pr, &mut vch)?;
        step.set("req unit");
        let q5 = v.req(0, &rcl, &mut ph.oracle)?;
        events.push("req 0".into());
        step.set("av matmul");
        let (ecl, vcl_v) = match g_verify_av_v(ns, &q5, &avp, &mut v.chain()) {
            Ok(c) => c,
            Err(e) => {
                why = Some(format!("av matmul of head 0: {e}"));
                return None;
            }
        };
        events.push("av 0".into());
        let (mut qc, mut kc) = (Vec::new(), Vec::new());
        let mut ks = 0usize;
        step.set("scores matmuls");
        let mut hook = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
            let mut ch = ch;
            let r = verify_scores_k(ns, b, &eat(b, c), &smp[ks], unit_inv, false, &mut ch);
            ks += 1;
            match r {
                Ok((q, k)) => {
                    qc.push(q);
                    kc.push(k);
                    events.push(format!("scores mm {b}"));
                    Some(())
                }
                Err(e) => {
                    why = Some(e);
                    None
                }
            }
        };
        step.set("exp head");
        v.exp_head(0, &ecl, &mut ph.oracle, &mut hook)?;
        if qc.len() != blocks.len() {
            why = Some("a block without its scores matmul".into());
            return None;
        }
        for (i, (cls, jp)) in [(&qc, &jq), (&kc, &jk)].into_iter().enumerate() {
            step.set(["q join", "k join"][i]);
            let j = match verify_join(cls, jp, &mut v.chain()) {
                Ok(j) => j,
                Err(e) => {
                    why = Some(format!("{} join: {e}", ["q", "k"][i]));
                    return None;
                }
            };
            step.set(["q cast unit", "k cast unit"][i]);
            let c6 = v.cast(i, &CastClaim { r_out: j.point.clone(), y: j.value * inv_f }, &mut ph.oracle)?;
            step.set(["q cast producer", "k cast producer"][i]);
            if let Err(e) = verify_prod(&prods[i], &c6, &prp[i], &mut v.chain()) {
                why = Some(format!("producer of cast {i}: {e}"));
                return None;
            }
            events.push(format!("cast {i} and producer"));
        }
        step.set("v join");
        let jvv = match verify_join(std::slice::from_ref(&vcl_v), &jv, &mut v.chain()) {
            Ok(j) => j,
            Err(e) => {
                why = Some(format!("v join: {e}"));
                return None;
            }
        };
        // The verifier's own V cast binder, on the V claim of the av matmul.
        step.set("v cast unit");
        let c6 = v.cast(ci_v, &CastClaim { r_out: jvv.point.clone(), y: jvv.value * inv_vs }, &mut ph.oracle)?;
        step.set("v cast producer");
        if let Err(e) = verify_prod(&vprod, &c6, &vpp, &mut v.chain()) {
            why = Some(format!("producer of the V cast: {e}"));
            return None;
        }
        events.push("v cast and producer".into());
        step.set("mlp.h cast unit");
        let c6 = v.cast(ci_h, &hcl, &mut ph.oracle)?;
        step.set("mlp.h producer");
        if let Err(e) = verify_prod(&hprod, &EvalClaim { point: c6.point.clone(), value: c6.value * hsc }, &hpp, &mut v.chain()) {
            why = Some(format!("producer of mlp.h: {e}"));
            return None;
        }
        events.push("mlp.h and producer".into());
        step.set("epilogue");
        let out = v.finish(&mut ph.oracle);
        if out.is_none() {
            why = Some(format!("epilogue {:?} ({})", last_reject(), last_tags(&vch.events)));
        }
        out
    })();
    println!("{tag}: verify order {}", events.join(", "));
    let (res, stage) = match r {
        Some(_) => {
            assert_eq!(pch.digest(), vch.digest(), "chain transcripts agree");
            assert_eq!(events.len(), 2 + blocks.len() + 4, "every unit and binder ran");
            (Ok(()), "accepted".to_string())
        }
        None => (
            Err(why.unwrap_or_else(|| format!("slice {:?} ({})", last_reject(), last_tags(&vch.events)))),
            step.get().to_string(),
        ),
    };
    Run { res, ev: Some(ev), stage, site: last_reject(), tags: last_tags(&vch.events), kcap }
}

/// Sites of the requant unit: a wrap row refused here is not the V cast's.
const REQ_SITES: [Site; 5] = [Site::ReqParams, Site::ReqDenom, Site::ReqFinal, Site::ReqOpen, Site::ReqFracOrder];

/// The stages at which a refusal of a wrap row counts as the V cast's: the
/// V cast unit itself, or the epilogue (the lookups and range trees of every
/// unit). Every earlier stage ran the same bytes as the honest twin.
const V_STAGES: [&str; 2] = ["v cast unit", "epilogue"];

const ALL_T3_ROWS: [Row; 8] = [
    Row::Honest,
    Row::ReqZ,
    Row::Wrap,
    Row::WrapNeg,
    Row::Wrap224,
    Row::Unreduced,
    Row::OverCap,
    Row::ProverFullTable,
];

const T3_S16_UNITS: [&[Row]; 3] = [
    &[Row::Honest, Row::ReqZ, Row::Unreduced],
    &[Row::Wrap, Row::WrapNeg],
    &[Row::Wrap224, Row::ProverFullTable],
];

const T3_S512_UNITS: [&[Row]; 3] = [
    &[Row::Honest, Row::ReqZ, Row::Unreduced],
    &[Row::Wrap, Row::WrapNeg, Row::Wrap224],
    &[Row::OverCap, Row::ProverFullTable],
];

/// Rows run per byte; `T3_ROWS` (comma list of row names) narrows a run.
fn t3_rows_from(base: &[Row]) -> Vec<Row> {
    match std::env::var("T3_ROWS") {
        Ok(l) => base.iter().copied().filter(|r| l.split(',').any(|n| n == format!("{r:?}"))).collect(),
        Err(_) => base.to_vec(),
    }
}

/// One byte, every row of `rows`, printed with site and tags.
fn q22_tier_b_at(sv: u8, ns: usize, avn: u32, rows: &[Row]) -> Vec<String> {
    let mut out = Vec::new();
    let mut fails = Vec::new();
    let s = 1usize << ns;
    for row in t3_rows_from(rows) {
        if row == Row::OverCap && (ns, avn) != (9, 28) {
            continue; // code 120 above cap 112 exists only at S 512, avn 28
        }
        let run = q22_head::<Gl3>(sv, ns, avn, row);
        let (r, ev, kcap) = (&run.res, &run.ev, run.kcap);
        let ok = match row {
            Row::Honest => r.is_ok(),
            Row::ProverFullTable => r.is_err() && kcap.is_some_and(|k| k < 126),
            Row::ReqZ => matches!(r, Err(e) if e.starts_with("av matmul of head 0:")),
            Row::Unreduced => r.is_err() && run.site == Some(Site::RangeIdentity),
            Row::Wrap | Row::WrapNeg | Row::Wrap224 | Row::OverCap => {
                r.is_err()
                    && V_STAGES.contains(&run.stage.as_str())
                    && !run.site.is_some_and(|x| REQ_SITES.contains(&x))
            }
        };
        let word = match (row, r) {
            (_, Ok(())) if row.is_wrap() => "ACCEPTED: the forged row, the V cast let it through".to_string(),
            (_, Ok(())) => "ACCEPTED".to_string(),
            (_, Err(e)) => format!("REFUSED at {}: {e}", run.stage),
        };
        let line = format!(
            "T3 S{s} avn {avn} sv {sv:#x} k 3 {row:?}: {word}; V cap code {kcap:?}; site {:?}; tags [{}]; evidence {ev:?}; {}",
            run.site,
            run.tags,
            if ok { "AS EXPECTED" } else { "UNEXPECTED" }
        );
        println!("{line}");
        out.push(line);
        if matches!(row, Row::Unreduced | Row::Wrap | Row::WrapNeg | Row::Wrap224 | Row::OverCap) {
            println!("FORGERY t3_s{s}_avn{avn}_sv{sv:02x}_{row:?}: {word}");
        }
        if !ok {
            fails.push(format!("S{s} sv {sv:#x} {row:?}"));
        }
    }
    out.push(format!("T3 S{s} avn {avn} sv {sv:#x} RESULT fails={} {fails:?}", fails.len()));
    out
}

fn tier_b(name: &str, ns: usize, avn: u32, rows: &[Row]) {
    let mut svs = vec![STMT_V4];
    if cfg!(feature = "stmt_dev") {
        svs.push(zkml_verifier::fasr_next::STMT_DEV);
    }
    assert!(
        std::env::var("T3_REQUIRE_DEV").is_err() || svs.len() == 2,
        "T3_REQUIRE_DEV is set but the build has no stmt_dev: the 0xF4 arm would be skipped"
    );
    // `T3_BYTES` (comma list such as "04,F4") shards a run across processes.
    if let Ok(l) = std::env::var("T3_BYTES") {
        svs.retain(|sv| l.split(',').any(|b| b == format!("{sv:02X}")));
        assert!(!svs.is_empty(), "T3_BYTES {l} names no byte of this build");
    }
    let mut out = Vec::new();
    for sv in svs.iter().copied() {
        out.extend(q22_tier_b_at(sv, ns, avn, rows));
    }
    for l in out.iter().filter(|l| l.contains("RESULT")) {
        println!("{l}");
    }
    println!("T3 {name}: bytes run {:x?}, rows per byte {:?}", svs, t3_rows_from(rows));
    put_result(name, &out);
    assert!(out.iter().filter(|l| l.contains("RESULT")).all(|l| l.contains("RESULT fails=0")), "{out:?}");
}

#[test]
fn t3_tier_b_split_tables_cover_all_rows() {
    let u16: Vec<Row> = T3_S16_UNITS.iter().flat_map(|u| u.iter().copied()).collect();
    let w16: Vec<Row> = ALL_T3_ROWS.iter().copied().filter(|&r| r != Row::OverCap).collect();
    assert_eq!(u16.len(), w16.len());
    for r in &w16 {
        assert_eq!(u16.iter().filter(|&x| x == r).count(), 1, "S16 missing/dup {r:?}");
    }
    let u512: Vec<Row> = T3_S512_UNITS.iter().flat_map(|u| u.iter().copied()).collect();
    assert_eq!(u512.len(), ALL_T3_ROWS.len());
    for r in &ALL_T3_ROWS {
        assert_eq!(u512.iter().filter(|&x| x == r).count(), 1, "S512 missing/dup {r:?}");
    }
}

/// T3 smoke: S = 16, avn 36, split across 3 units (each prints FORGERY >= 1).
#[test]
#[ignore = "Q22 T3: run by name (EXPC tables)"]
fn t3_tier_b_smoke_s16_avn36_0_honest_reqz_unreduced() {
    tier_b("t3_tier_b_s16_0.txt", 4, 36, T3_S16_UNITS[0]);
}

#[test]
#[ignore = "Q22 T3: run by name (EXPC tables)"]
fn t3_tier_b_smoke_s16_avn36_1_wrap_neg() {
    tier_b("t3_tier_b_s16_1.txt", 4, 36, T3_S16_UNITS[1]);
}

#[test]
#[ignore = "Q22 T3: run by name (EXPC tables)"]
fn t3_tier_b_smoke_s16_avn36_2_wrap224_fulltable() {
    tier_b("t3_tier_b_s16_2.txt", 4, 36, T3_S16_UNITS[2]);
}

/// T3 at a production avn: S = 512, avn 28, split across 3 units (each prints FORGERY >= 1).
#[test]
#[ignore = "Q22 T3: run by name (EXPC tables)"]
fn t3_tier_b_s512_avn28_0_honest_reqz_unreduced() {
    tier_b("t3_tier_b_s512_0.txt", 9, 28, T3_S512_UNITS[0]);
}

#[test]
#[ignore = "Q22 T3: run by name (EXPC tables)"]
fn t3_tier_b_s512_avn28_1_wraps() {
    tier_b("t3_tier_b_s512_1.txt", 9, 28, T3_S512_UNITS[1]);
}

#[test]
#[ignore = "Q22 T3: run by name (EXPC tables)"]
fn t3_tier_b_s512_avn28_2_overcap_fulltable() {
    tier_b("t3_tier_b_s512_2.txt", 9, 28, T3_S512_UNITS[2]);
}

/// The plants are exact (no chain): the integer facts the rows rest on.
#[test]
fn t3_plant_arithmetic() {
    let t0 = 1i128 << 20;
    for (ns, avn) in [(4usize, 36u32), (9, 28)] {
        let s = 1usize << ns;
        let d = s as i128 * t0;
        let u = t0 << (avn - 9);
        let acc = |l: i128| l.abs() <= Q_AV * d + d / 2;
        let lift = |z: i128| lift_centred(B::from(to_field(z)));
        for row in [Row::Wrap, Row::WrapNeg, Row::Wrap224] {
            let c0 = col0_vals(row, s, avn, t0);
            let sum_mag: i128 = c0.iter().map(|&v| (v.unsigned_abs() >> (V_S - 9)) as i128).sum();
            let z = (if matches!(row, Row::WrapNeg) { -1 } else { 1 }) * u * sum_mag;
            let l = lift(z);
            assert!(z.abs() >= alias_edge(d), "{row:?} S{s}: |z| {z} is below the alias edge");
            assert!(acc(l) && l != z, "{row:?} S{s}: the lift {l} is not accepted");
            assert!(requant_ref(z, d) != requant_ref(l, d), "{row:?} S{s}: the quotient does not move");
            assert!(requant_ref(z, d).abs() > Q_AV, "{row:?} S{s}: the true quotient fits qb");
            assert!(c0.iter().all(|&v| v.unsigned_abs() >> (V_S - 9) <= 256 * 512), "{row:?}: a code above 256");
        }
        // Wrap224 uses 224 as its top code; Wrap and WrapNeg use 256.
        let top = |r: Row| col0_vals(r, s, avn, t0).iter().map(|v| v.unsigned_abs() >> (V_S - 9)).max().unwrap() as i128;
        assert_eq!((top(Row::Wrap224), top(Row::Wrap), top(Row::WrapNeg)), (224 * 512, 256 * 512, 256 * 512));
        // The honest twin stays inside the window of honest values.
        let h = col0_vals(Row::Honest, s, avn, t0);
        let z = u * h.iter().map(|&v| (v >> (V_S - 9)) as i128).sum::<i128>();
        assert!(z < alias_edge(d), "honest column-0 z {z} is above the alias edge");
    }
    // OverCap at S 512, avn 28: 1 key of code 120 (above 112), no wrap, honest quotient in range.
    {
        let (d, u) = (512 * t0, t0 << 19);
        let c0 = col0_vals(Row::OverCap, 512, 28, t0);
        let sum_mag: i128 = c0.iter().map(|&v| (v.unsigned_abs() >> (V_S - 9)) as i128).sum();
        assert_eq!(sum_mag, 120 * 512);
        let z = u * sum_mag;
        assert!(z < alias_edge(d) && requant_ref(z, d).abs() <= Q_AV, "OverCap z {z} stays in range");
    }
    // 511 keys at 224 would NOT forge at S 512 / avn 28 (|lift| above Q D): the
    // reason Wrap224 picks fewer keys.
    let (d, u) = (512 * t0, t0 << 19);
    let z = 511 * 224 * 512 * u;
    assert!(z >= alias_edge(d) && lift_centred(B::from(to_field(z))).abs() > Q_AV * d + d / 2);
    // E4M3 index sanity: 4 -> k 72, 224 -> k 118, 256 -> k 120, 448 -> k 126.
    assert_eq!((e4m3_index(e4m3_val(4 * 512)), e4m3_index(e4m3_val(224 * 512)), e4m3_index(e4m3_val(256 * 512))), (72, 118, 120));
    assert_eq!((e4m3_index(-e4m3_val(256 * 512)), e4m3_index(e4m3_val(448 * 512))), (248, 126));
}
