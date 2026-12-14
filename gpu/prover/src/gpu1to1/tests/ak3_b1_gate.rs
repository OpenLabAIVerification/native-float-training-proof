// Gate of the B1 witness and the mlp.h cast DS on the device against D1's KAT
// files (separate author: this file reads only the spec and the KAT text).
use crate::gpu1to1::ak3::{Class, DevBuf, E3, Eng};
use crate::gpu1to1::ak3_b1::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

const KAT_B1: &str = "ak3b1_kat_b1_v1.txt";
const KAT_B1_SHA: &str = "e09563f5a2e6342165c5c5d042b30e6f014c673c6596d9df9ebec0e7c76cdbe4";
const KAT_MLPH: &str = "ak3b1_kat_mlph_v4_v1.txt";
const KAT_MLPH_SHA: &str = "64e92f7086e9a1f6e297a0b69498d12f882e918223f7cf98105a973bc9d5a8f6";
const P: u64 = 0xFFFF_FFFF_0000_0001;

fn kat_text(file: &str, sha: &str) -> String {
    let dir = std::env::var_os("FASR_AK3B1_KAT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1/tests"));
    let t = std::fs::read_to_string(dir.join(file)).expect("kat file");
    let got: String = Sha256::digest(t.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(got, sha, "{file}: the KAT file differs from the pinned sha256");
    t
}

type Line = Vec<String>;

fn lines(t: &str) -> Vec<Line> {
    t.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|s| s.to_string()).collect())
        .collect()
}

fn hx(s: &str) -> i128 {
    let (neg, r) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let v = i128::from_str_radix(r.trim_start_matches("0x"), 16).expect("hex");
    if neg { -v } else { v }
}

fn fe(v: i128) -> u64 {
    (v.rem_euclid(P as i128)) as u64
}

fn e3(s: &str) -> E3 {
    let v: Vec<u64> = s.split(':').map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).expect("e3")).collect();
    assert_eq!(v.len(), 3, "E3 with 3 coordinates: {s}");
    [v[0], v[1], v[2]]
}

fn kv(s: &str) -> HashMap<String, String> {
    s.split_whitespace().filter_map(|x| x.split_once('=')).map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

#[derive(Clone, Debug)]
struct Case {
    n_c: u32,
    n_b: u32,
    f_lo: u32,
    f: u32,
    w: Vec<i64>,
    fb: Vec<u32>,
    xstar: Vec<u32>,
    cols: HashMap<String, Vec<u64>>,
    code: Vec<u32>,
    idx: Vec<u32>,
    cast: HashMap<String, Vec<i128>>,
    cast_ell: Vec<Vec<u64>>,
}

fn cases(ls: &[Line]) -> HashMap<String, Case> {
    let mut m: HashMap<String, Case> = HashMap::new();
    for l in ls {
        if l[0] != "CASE" {
            continue;
        }
        let p = kv(&l[2..].join(" "));
        let n_c: u32 = p["n_c"].parse().unwrap();
        let n_b: u32 = p["n_b"].parse().unwrap();
        let n = 1usize << (n_c + n_b);
        m.insert(
            l[1].clone(),
            Case {
                n_c,
                n_b,
                f_lo: p["F_lo"].parse().unwrap(),
                f: p["F"].parse().unwrap(),
                w: vec![0; n],
                fb: vec![],
                xstar: vec![],
                cols: HashMap::new(),
                code: vec![0; n],
                idx: vec![0; n],
                cast: HashMap::new(),
                cast_ell: vec![],
            },
        );
    }
    for l in ls {
        let Some(c) = m.get_mut(l.get(1).map(|s| s.as_str()).unwrap_or("")) else { continue };
        let cells = 1usize << c.n_c;
        match l[0].as_str() {
            "W" | "CODE" | "IDX" => {
                let b: usize = l[2].parse().unwrap();
                for (i, v) in l[3].split(',').enumerate() {
                    let x = b * cells + i;
                    match l[0].as_str() {
                        "W" => c.w[x] = hx(v) as i64,
                        "CODE" => c.code[x] = hx(v) as u32,
                        _ => c.idx[x] = v.parse().unwrap(),
                    }
                }
            }
            "FB" => c.fb = l[2].split(',').map(|v| v.parse().unwrap()).collect(),
            "XSTAR" => c.xstar = l[2].split(',').map(|v| v.parse().unwrap()).collect(),
            "COL" => {
                c.cols.insert(l[2].clone(), l[3].split(',').map(|v| hx(v) as u64).collect());
            }
            "CAST_L" | "CAST_H" | "CAST_G1" | "CAST_G2" => {
                let b: usize = l[2].parse().unwrap();
                let e = c.cast.entry(l[0].clone()).or_insert_with(|| vec![0; cells << c.n_b]);
                for (i, v) in l[3].split(',').enumerate() {
                    e[b * cells + i] = hx(v);
                }
            }
            "CAST_ELL" => {
                // CAST_ELL name t=<t> committed|top <block> v0,v1,..
                let t: usize = l[2].trim_start_matches("t=").parse().unwrap();
                let b: usize = l[4].parse().unwrap();
                while c.cast_ell.len() <= t {
                    c.cast_ell.push(vec![0; cells << c.n_b]);
                }
                for (i, v) in l[5].split(',').enumerate() {
                    c.cast_ell[t][b * cells + i] = hx(v) as u64;
                }
            }
            _ => {}
        }
    }
    m
}

fn up(eng: &Eng, w: &[i64]) -> DevBuf<u64> {
    let v: Vec<u64> = w.iter().map(|&x| x as u64).collect();
    DevBuf::<u64>::upload_on(&v, Class::Secret, eng.stream()).expect("upload")
}

fn dl(eng: &Eng, b: &crate::gpu1to1::ak3::ScrubBuf, n: usize) -> Vec<u64> {
    let mut w = b.download_on(eng.stream()).expect("download");
    w.truncate(n);
    w
}

/// Witness columns, legs, codes and POW rows of every KAT case against the
/// device, byte for byte.
fn witness_kat(ls: &[Line], what: &str) -> usize {
    let eng = Eng::new().expect("engine");
    let cs = cases(ls);
    let mut checked = 0;
    for (name, c) in &cs {
        let w = up(&eng, &c.w);
        let cols = b1_witness(&eng, &w, c.n_c, c.n_b).unwrap_or_else(|e| panic!("{what} {name}: {e:?}"));
        assert_eq!((cols.f_lo, cols.f), (c.f_lo, c.f), "{what} {name}: F_lo, F");
        let (n, nb) = (1usize << (c.n_c + c.n_b), 1usize << c.n_b);
        assert_eq!(u32s(&dl(&eng, &cols.fb, nb.div_ceil(2)), nb), c.fb, "{what} {name}: FB");
        assert_eq!(u32s(&dl(&eng, &cols.xs, nb.div_ceil(2)), nb), c.xstar, "{what} {name}: XSTAR");
        let got: Vec<(&str, Vec<u64>)> = vec![
            ("OH", dl(&eng, &cols.oh, n)),
            ("SIG", dl(&eng, &cols.sig, nb)),
            ("V", dl(&eng, &cols.v, nb)),
            ("T", dl(&eng, &cols.t, nb)),
            ("L0", dl(&eng, &cols.l0, nb)),
            ("L1", dl(&eng, &cols.l1, nb)),
            ("L2", dl(&eng, &cols.l2, nb)),
            ("PHI", dl(&eng, &cols.phi, nb)),
            ("PLO", dl(&eng, &cols.plo, nb)),
        ];
        for (cn, g) in &got {
            assert_eq!(g, &c.cols[*cn], "{what} {name}: column {cn}");
            assert!(g.iter().all(|&v| v < P), "{what} {name}: {cn} not canonical");
        }
        let cl = cast_legs(&eng, &w, &cols).unwrap_or_else(|e| panic!("{what} {name}: legs {e:?}"));
        assert_eq!(u32s(&dl(&eng, &cl.code, n.div_ceil(2)), n), c.code, "{what} {name}: CODE");
        assert_eq!(u32s(&dl(&eng, &cl.idx, n.div_ceil(2)), n), c.idx, "{what} {name}: IDX");
        if !c.cast.is_empty() {
            let (lf, hf, wf) = (dl(&eng, &cl.lf, n), dl(&eng, &cl.hf, n), dl(&eng, &cl.wf, n));
            for x in 0..n {
                assert_eq!(wf[x], fe(c.w[x] as i128), "{what} {name}: W field image at {x}");
                assert_eq!(lf[x], fe(c.cast["CAST_L"][x]), "{what} {name}: CAST_L at {x}");
                assert_eq!(hf[x], fe(c.cast["CAST_H"][x]), "{what} {name}: CAST_H at {x}");
                assert_eq!(c.cast["CAST_G1"][x], c.w[x] as i128 - c.cast["CAST_L"][x], "{what} {name}: KAT G1");
            }
            let k = cl.k as usize;
            assert_eq!(c.cast_ell.len(), 2 * k, "{what} {name}: CAST_ELL count");
            let ell = dl(&eng, &cl.ell, 2 * k * n);
            for t in 0..2 * k {
                assert_eq!(&ell[t * n..(t + 1) * n], &c.cast_ell[t][..], "{what} {name}: CAST_ELL t={t}");
            }
        }
        checked += 1;
    }
    checked
}

fn refusal_name(e: B1Err) -> &'static str {
    match e {
        B1Err::Refused(n) => n,
        other => panic!("not a named refusal: {other:?}"),
    }
}

/// The REFUSE and OPF lines of kat_b1_v1.txt.
fn refusal_kat(ls: &[Line]) {
    let eng = Eng::new().expect("engine");
    for l in ls.iter().filter(|l| l[0] == "OPF") {
        let m = hx(l[1].trim_start_matches("m=")) as u64;
        let f: u32 = l[2].trim_start_matches("f=").parse().unwrap();
        assert_eq!(opf(m), f, "OPF m={m:#x}");
    }
    // 2 blocks of 4 cells; block 0 has max 300 << 20 (f = 20).
    let run = |b1: [i64; 4]| {
        let w = up(&eng, &[300i64 << 20, 7, -9, 0, b1[0], b1[1], b1[2], b1[3]]);
        b1_witness(&eng, &w, 2, 1)
    };
    let name = |r: B1Res<B1Cols>| refusal_name(r.err().expect("refused"));
    assert_eq!(name(run([0, 0, 0, 0])), NAME_LOW, "ALLZERO");
    assert_eq!(name(run([448 << 9, 0, 0, 0])), NAME_LOW, "MAX_448_9");
    assert_eq!(name(run([(448i64 << 53) + 1, 0, 0, 0])), NAME_HIGH, "MAX_ABOVE_53");
    assert!(run([(448i64 << 9) + 1, 0, 0, 0]).is_ok(), "448 << 9 + 1 has f_b = 10");
    assert!(run([448i64 << 53, 0, 0, 0]).is_ok(), "448 << 53 has f_b = 53");
    assert_eq!(screen(9, 20), Err(NAME_LOW), "SCREEN_9_20");
    assert_eq!(screen(20, 54), Err(NAME_HIGH), "SCREEN_20_54");
    assert_eq!(screen(40, 30), Err(NAME_ORDER), "SCREEN_40_30");
    assert_eq!(screen(9, 54), Err(NAME_LOW), "SCREEN_9_54: the first screen wins");
    assert_eq!(screen(10, 53), Ok(()));
    // a word at or above 2^62 is out of range
    let w = up(&eng, &[1i64 << 62, 0, 0, 0, 5, 0, 0, 0]);
    assert!(matches!(b1_witness(&eng, &w, 2, 1), Err(B1Err::Range)));
}

/// POW rows of kat_b1_v1.txt.
fn pow_kat(ls: &[Line]) -> usize {
    let eng = Eng::new().expect("engine");
    let mut n = 0;
    for l in ls.iter().filter(|l| l[0] == "POW_ROW") {
        let p = kv(&l[1..].join(" "));
        let f_lo: u32 = p["f_lo"].parse().unwrap();
        let i: usize = p["i"].parse().unwrap();
        let want = hx(&p["value"]) as u64;
        let t = pow_col(&eng, f_lo).expect("pow");
        let got = t.download_on(eng.stream()).expect("download");
        assert_eq!(got.len(), 1 << 16);
        assert_eq!(got[i], want, "POW f_lo={f_lo} i={i}");
        assert!(got.iter().all(|&v| v < P));
        n += 1;
    }
    n
}

// ---------------------------------------------------------------------------
// The DS transcripts.
// ---------------------------------------------------------------------------

struct Tr {
    name: String,
    zeta: Vec<E3>,
    delta: Vec<E3>,
    lambda_t: Vec<E3>,
    lambda: Vec<E3>,
    claim: E3,
    rounds: Vec<(Vec<E3>, E3)>, // s0..s3 and rho
    finals: Vec<E3>,
}

fn transcripts(ls: &[Line]) -> Vec<(Tr, String)> {
    let mut out: Vec<(Tr, String)> = Vec::new();
    for l in ls {
        if l[0] == "TRANSCRIPT" && l[2].starts_with("k=3") {
            let attrs = kv(&l[2..].join(" "));
            let base = attrs.get("base").cloned().unwrap_or_default();
            out.push((
                Tr {
                    name: l[1].clone(),
                    zeta: vec![],
                    delta: vec![],
                    lambda_t: vec![],
                    lambda: vec![],
                    claim: [0; 3],
                    rounds: vec![],
                    finals: vec![],
                },
                base,
            ));
        }
    }
    for (t, _) in out.iter_mut() {
        for l in ls {
            if l.get(1) != Some(&t.name) {
                continue;
            }
            match l[0].as_str() {
                "ZETA" => t.zeta.push(e3(&l[3])),
                "DELTA" => t.delta.push(e3(&l[3])),
                "LAMBDA_T" => t.lambda_t.push(e3(&l[3])),
                "LAMBDA" => t.lambda.push(e3(&l[3])),
                "CLAIM" => t.claim = e3(&l[2]),
                "ROUND" => {
                    let m = kv(&l[3..].join(" "));
                    let s: Vec<E3> = ["s0", "s1", "s2", "s3"].iter().map(|k| e3(&m[*k])).collect();
                    t.rounds.push((s, e3(&m["rho"])));
                }
                "FINAL" => t.finals.push(e3(l.last().unwrap())),
                _ => {}
            }
        }
    }
    out
}

/// BAD_DELTA lines of one bad index: (column, cell or block, new value), and
/// the public (F, F_lo) override.
fn bad_edits(ls: &[Line], i: &str) -> (Vec<(String, usize, u64)>, Option<(u32, u32)>) {
    let mut e = Vec::new();
    let mut p = None;
    for l in ls {
        if l[0] == "BAD_DELTA" && l[1] == i {
            if l[2] == "PUBLIC" {
                let m = kv(&l[3..].join(" "));
                p = Some((m["F"].parse().unwrap(), m["F_lo"].parse().unwrap()));
            } else {
                e.push((l[2].clone(), l[3].parse().unwrap(), hx(&l[4]) as u64));
            }
        }
    }
    (e, p)
}

/// Which BAD index a transcript name carries (BAD3, BADB3), if any.
fn bad_index(name: &str) -> Option<String> {
    let r = name.strip_prefix("BADB").or_else(|| name.strip_prefix("BAD"))?;
    r.chars().all(|c| c.is_ascii_digit()).then(|| r.to_string())
}

fn s_pick(s: &[E3]) -> [E3; 4] {
    [s[0], s[1], s[2], s[3]]
}

/// Runs the DS of one transcript on the device and compares claim, round
/// values (s0, s2, s3 as sent; s1 as the claim relation) and finals.
fn run_ds(ls: &[Line], cs: &HashMap<String, Case>, t: &Tr, base: &str, with_cast: bool, what: &str) {
    let eng = Eng::new().expect("engine");
    let bi = bad_index(&t.name);
    let cname = if t.name.starts_with("BAD") { base.to_string() } else { t.name.clone() };
    let cname = if cname.is_empty() { "TIES".to_string() } else { cname };
    let c = &cs[&cname];
    let w = up(&eng, &c.w);
    let mut cols = b1_witness(&eng, &w, c.n_c, c.n_b).expect("witness");
    let legs = cast_legs(&eng, &w, &cols).expect("legs");
    let (mut f, mut f_lo) = (c.f, c.f_lo);
    if let Some(i) = &bi {
        let (edits, public) = bad_edits(ls, i);
        if let Some((pf, pl)) = public {
            f = pf;
            f_lo = pl;
        }
        let (n, nb) = (1usize << (c.n_c + c.n_b), 1usize << c.n_b);
        let mut oh = dl(&eng, &cols.oh, n);
        let mut sg = dl(&eng, &cols.sig, nb);
        let mut v = dl(&eng, &cols.v, nb);
        let mut l0 = dl(&eng, &cols.l0, nb);
        let mut l1 = dl(&eng, &cols.l1, nb);
        let mut l2 = dl(&eng, &cols.l2, nb);
        let mut phi = dl(&eng, &cols.phi, nb);
        let mut plo = dl(&eng, &cols.plo, nb);
        for (col, at, val) in &edits {
            match col.as_str() {
                "OH" => oh[*at] = *val,
                "SIG" => sg[*at] = *val,
                "V" => v[*at] = *val,
                "L0" => l0[*at] = *val,
                "L1" => l1[*at] = *val,
                "L2" => l2[*at] = *val,
                "PHI" => phi[*at] = *val,
                "PLO" => plo[*at] = *val,
                other => panic!("{what}: column {other}"),
            }
        }
        cols.oh = eng.upload(&oh).unwrap();
        cols.sig = eng.upload(&sg).unwrap();
        cols.v = eng.upload(&v).unwrap();
        cols.l0 = eng.upload(&l0).unwrap();
        cols.l1 = eng.upload(&l1).unwrap();
        cols.l2 = eng.upload(&l2).unwrap();
        cols.phi = eng.upload(&phi).unwrap();
        cols.plo = eng.upload(&plo).unwrap();
    }
    let lam: [E3; 11] = t.lambda.clone().try_into().expect("11 lambdas");
    let inp = DsIn {
        zeta: &t.zeta,
        delta: if with_cast { &t.delta } else { &[] },
        lambda: &lam,
        f,
        f_lo,
        wf: &legs.wf,
        cast: if with_cast { Some(&legs) } else { None },
        bump: t.name.strip_prefix("BADC").and_then(|r| r.parse::<usize>().ok()).map(|i| i - 1),
    };
    let mut rho = |j: usize, _s: &[E3; 4]| t.rounds[j].1;
    let o = mlph_ds(&eng, &cols, &inp, &mut rho).unwrap_or_else(|e| panic!("{what} {}: {e:?}", t.name));
    // The dense form (every table at 2^n_h) must give the same bytes.
    let mut rho2 = |j: usize, _s: &[E3; 4]| t.rounds[j].1;
    let od = mlph_ds_dense(&eng, &cols, &inp, &mut rho2).unwrap_or_else(|e| panic!("{what} {} dense: {e:?}", t.name));
    assert_eq!((&o.claim, &o.lambda_t, &o.rounds, &o.finals), (&od.claim, &od.lambda_t, &od.rounds, &od.finals), "{what} {}: folded vs dense", t.name);
    if with_cast && !t.lambda_t.is_empty() && !t.name.starts_with("BADC") {
        assert_eq!(o.lambda_t, t.lambda_t, "{what} {}: LAMBDA_T", t.name);
    }
    assert_eq!(o.claim, t.claim, "{what} {}: CLAIM", t.name);
    assert_eq!(o.rounds.len(), t.rounds.len(), "{what} {}: round count", t.name);
    let mut claim_j = o.claim;
    for (j, (s, _)) in t.rounds.iter().enumerate() {
        let d = &o.rounds[j];
        assert_eq!([d[0], d[2], d[3]], [s[0], s[2], s[3]], "{what} {}: round {j} sent values", t.name);
        let honest = !t.name.starts_with("BAD");
        if honest {
            assert_eq!(e_sub(claim_j, s[0]), s[1], "{what} {}: round {j} s1 = claim - s0 (file)", t.name);
            assert_eq!(d[1], s[1], "{what} {}: round {j} device s1", t.name);
        } else {
            // a bad-column prover: s(1) is the polynomial's own value, not claim - s(0)
            assert_eq!(d[1], s[1], "{what} {}: round {j} device s1 (bad column)", t.name);
        }
        claim_j = e_eval3(&s_pick(s), t.rounds[j].1);
        let _ = &bi;
    }
    assert_eq!(o.finals, t.finals, "{what} {}: finals", t.name);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_witness_and_legs_kat() {
    let l1 = lines(&kat_text(KAT_B1, KAT_B1_SHA));
    let l2 = lines(&kat_text(KAT_MLPH, KAT_MLPH_SHA));
    let a = witness_kat(&l1, "kat_b1");
    let b = witness_kat(&l2, "kat_mlph");
    refusal_kat(&l1);
    let p = pow_kat(&l1);
    println!("AK3B1_WITNESS_PASS cases_b1={a} cases_mlph={b} pow_rows={p}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_ds_kat() {
    let l1 = lines(&kat_text(KAT_B1, KAT_B1_SHA));
    let l2 = lines(&kat_text(KAT_MLPH, KAT_MLPH_SHA));
    let (c1, c2) = (cases(&l1), cases(&l2));
    let mut n = 0;
    for (t, base) in transcripts(&l1) {
        run_ds(&l1, &c1, &t, &base, false, "kat_b1");
        n += 1;
    }
    for (t, base) in transcripts(&l2) {
        run_ds(&l2, &c2, &t, &base, true, "kat_mlph");
        n += 1;
    }
    println!("AK3B1_DS_PASS transcripts={n}");
}

/// S-6: the KAT transcripts and the folded-against-dense run at n_c = 7 with
/// every fold in place (threshold 0), so the low rounds read the folded tables
/// at both halves of the buffer (the reference: the KAT oracle and the dense form).
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_ds_with_every_fold_in_place() {
    use crate::gpu1to1::ak3::fold_test;
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            fold_test::MIN.with(|c| c.set(None));
            fold_test::COUNT.with(|c| c.set((0, 0)));
        }
    }
    let _g = Reset;
    fold_test::MIN.with(|c| c.set(Some(0)));
    fold_test::COUNT.with(|c| c.set((0, 0)));
    ak3_b1_ds_kat();
    let (f1, l1) = fold_test::COUNT.with(|c| c.get());
    assert!(f1 > 0, "KAT run: in-place folds ran: first {f1} later {l1}");
    fold_test::COUNT.with(|c| c.set((0, 0)));
    ak3_b1_fold_scale();
    let (f2, l2) = fold_test::COUNT.with(|c| c.get());
    assert!(f2 > 0 && l2 >= 2, "scale run: first {f2} later {l2}: rounds read the other half");
    println!("AK3B1_DS_IN_PLACE_PASS kat_first={f1} kat_later={l1} scale_first={f2} scale_later={l2}");
}

// ---------------------------------------------------------------------------
// Folded block columns at the shape of the 1x128x1 mlp.h (n_c = 7) and larger:
// byte equality with the dense form, T-SC1 launch lists, device bytes.
// ---------------------------------------------------------------------------

fn sm64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Cells of `2^n_h` honest words: block `b` draws magnitudes below `2^bits_b`
/// (`bits_b` in `[lo, hi]`), so each block frac is at least 10.
fn rand_cells(seed: u64, n_c: u32, n_b: u32, lo: u32, hi: u32) -> Vec<i64> {
    let mut st = seed;
    let (nb, cells) = (1usize << n_b, 1usize << n_c);
    let mut w = Vec::with_capacity(nb * cells);
    for _ in 0..nb {
        let bits = lo + (sm64(&mut st) % u64::from(hi - lo + 1)) as u32;
        for i in 0..cells {
            let r = sm64(&mut st);
            let mut m = (r >> (64 - bits)) as i64;
            if i == 0 {
                m = (1i64 << bits) - 1;
            }
            w.push(if r & 1 == 1 { -m } else { m });
        }
    }
    w
}

fn rand_e3(st: &mut u64) -> E3 {
    [sm64(st) % P, sm64(st) % P, sm64(st) % P]
}

/// Peak of the device bytes in use (cudaMemGetInfo, 2 ms polls) while `f` runs.
fn with_peak<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let used = || crate::gpu1to1::ak3_mem::device_used_bytes().unwrap_or(0);
    let base = used();
    let (stop, peak) = (std::sync::Arc::new(AtomicBool::new(false)), std::sync::Arc::new(AtomicUsize::new(base)));
    let (s2, p2) = (stop.clone(), peak.clone());
    let th = std::thread::spawn(move || {
        while !s2.load(Ordering::Relaxed) {
            if let Some(u) = crate::gpu1to1::ak3_mem::device_used_bytes() {
                p2.fetch_max(u, Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
    let r = f();
    stop.store(true, Ordering::Relaxed);
    th.join().unwrap();
    (r, base, peak.load(Ordering::Relaxed))
}

struct Pipe {
    f: u32,
    f_lo: u32,
    k: u32,
    out: DsOut,
    log: Vec<u32>,
    live_gib: f64,
}

/// 1 pass: witness, POW, legs and the DS, with the launch log on. The
/// challenges come from the sent values, so both forms see the same ones.
fn pipe(eng: &Eng, w: &DevBuf<u64>, n_c: u32, n_b: u32, seed: u64, dense: bool) -> (Pipe, B1Cols, CastLegs) {
    // The B1 log is process-wide: other threads' B1 entries wait out this pass.
    let _log = crate::gpu1to1::ak3_b1::log_iso::hold();
    launch_log(true).expect("log on");
    let cols = b1_witness(eng, w, n_c, n_b).expect("witness");
    let _pow = pow_col(eng, cols.f_lo).expect("pow");
    let legs = cast_legs(eng, w, &cols).expect("legs");
    let nh = (n_c + n_b) as usize;
    let mut st = seed ^ 0xA5A5;
    let zeta: Vec<E3> = (0..nh).map(|_| rand_e3(&mut st)).collect();
    let delta: Vec<E3> = (0..2 * legs.k as usize).map(|_| rand_e3(&mut st)).collect();
    let lambda: [E3; 11] = std::array::from_fn(|_| rand_e3(&mut st));
    let inp = DsIn { zeta: &zeta, delta: &delta, lambda: &lambda, f: cols.f, f_lo: cols.f_lo, wf: &legs.wf, cast: Some(&legs), bump: None };
    let mut rho = |j: usize, s: &[E3; 4]| {
        let mut h = Sha256::new();
        h.update((j as u64).to_le_bytes());
        for e in s {
            for c in e {
                h.update(c.to_le_bytes());
            }
        }
        let d = h.finalize();
        let q = |i: usize| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()) % P;
        [q(0), q(1), q(2)]
    };
    let live_gib = crate::gpu1to1::ak3_mem::live_bytes() as f64 / (1u64 << 30) as f64;
    let out = if dense { mlph_ds_dense(eng, &cols, &inp, &mut rho) } else { mlph_ds(eng, &cols, &inp, &mut rho) }.expect("ds");
    let log = launch_log_read().expect("log read");
    launch_log(false).expect("log off");
    (Pipe { f: cols.f, f_lo: cols.f_lo, k: legs.k, out, log, live_gib }, cols, legs)
}

/// Others' B1 launches wait out a log hold; control: a bypassing one lands.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_log_hold_excludes_other_threads() {
    use crate::gpu1to1::ak3_b1::log_iso;
    let g = log_iso::hold();
    launch_log(true).expect("log on");
    std::thread::spawn(|| {
        log_iso::bypass(true);
        let eng = Eng::new().expect("engine");
        pow_col(&eng, 10).expect("pow");
    })
    .join()
    .expect("control thread");
    let ctl = launch_log_read().expect("log read");
    assert!(ctl.len() == 4 && ctl[0] == 5, "control: a launch without the lock lands in the held log: {ctl:?}");
    let (tx, rx) = std::sync::mpsc::channel();
    let other = std::thread::spawn(move || {
        let eng = Eng::new().expect("engine");
        pow_col(&eng, 10).expect("pow");
        let _ = tx.send(());
    });
    let early = rx.recv_timeout(std::time::Duration::from_millis(1500));
    assert!(early.is_err(), "a B1 launch of another thread ran inside the hold");
    assert_eq!(launch_log_read().expect("log read"), ctl, "the held log is unchanged");
    launch_log(false).expect("log off");
    drop(g);
    other.join().expect("other thread");
    assert!(rx.try_recv().is_ok(), "after the hold the launch runs");
    eprintln!("AK3B1_LOG_HOLD control_landed=1 waited=1 after_ok=1");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_fold_scale() {
    let nh: u32 = std::env::var("AK3B1_NH").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let n_c = 7u32;
    let n_b = nh - n_c;
    let eng = Eng::new().expect("engine");
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let (wa, wb) = (rand_cells(1, n_c, n_b, 19, 44), rand_cells(2, n_c, n_b, 24, 40));
    let (da, db) = (up(&eng, &wa), up(&eng, &wb));
    drop((wa, wb));
    // Device bytes in use: the baseline (both weight sets, engine) and the peak of each pass.
    let ((a, ca, la), base_a, peak_a) = with_peak(|| pipe(&eng, &da, n_c, n_b, 1, false));
    let ((b, cb, lb), _, peak_b) = with_peak(|| pipe(&eng, &db, n_c, n_b, 2, false));
    // T-SC1: 2 honest weight sets, same public shape and limb count, 1 launch list.
    assert_eq!(a.k, b.k, "the 2 weight sets must share the limb count");
    assert_ne!((a.f, a.f_lo), (b.f, b.f_lo), "the 2 weight sets must differ in F or F_lo");
    assert_eq!(a.log, b.log, "T-SC1: launch lists differ");
    let rounds = a.log.chunks(4).filter(|r| r[0] == 8).count();
    assert_eq!(rounds, n_c as usize, "low rounds launched");
    drop((cb, lb, db));
    // Dense form on A: byte equal.
    let ((d, cd, ld), _, peak_d) = with_peak(|| pipe(&eng, &da, n_c, n_b, 1, true));
    assert_eq!((&a.out.claim, &a.out.lambda_t, &a.out.rounds, &a.out.finals), (&d.out.claim, &d.out.lambda_t, &d.out.rounds, &d.out.finals), "folded vs dense");
    let (tb, tf) = ds_table_bytes(nh, n_c, a.k, true);
    drop((ca, la, cd, ld));
    println!(
        "AK3B1_FOLD_PASS n_h={nh} n_c={n_c} k={} F={}/{} launches={} (T-SC1 equal for F={}/{}); device used GiB: before A {:.2}, peak folded A {:.2}, folded B {:.2}, dense A {:.2}; tables only dense {:.2} folded {:.2}",
        a.k, a.f, a.f_lo, a.log.len() / 4, b.f, b.f_lo, gib(base_a), gib(peak_a), gib(peak_b), gib(peak_d), tb as f64 / (1u64 << 30) as f64, tf as f64 / (1u64 << 30) as f64
    );
    let _ = (d.live_gib, b.live_gib);
}

/// The memory pattern of the wired cast unit at `n_h` (default 25, `AK3B1_NH`):
/// the generic committed limb columns stay resident (they are the DS limbs),
/// then `w` is uploaded, the witness and the legs (no `ell` copy) are built,
/// the DS runs, and the unit's buffers drop. Reports the device bytes in use
/// (cudaMemGetInfo, 2 ms polls) and the AK3 allocator's peak.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_wired_pass_peak() {
    let nh: u32 = std::env::var("AK3B1_NH").ok().and_then(|v| v.parse().ok()).unwrap_or(25);
    let n_c = 7u32;
    let n_b = nh - n_c;
    let n = 1usize << nh;
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    for (name, seed, lo, hi) in [("k2", 5u64, 19u32, 40u32), ("k3", 6, 30, 53)] {
        let eng = Eng::new().expect("engine");
        let wh = rand_cells(seed, n_c, n_b, lo, hi);
        // Stand-in for the layer's resident limb columns: the true values.
        let (limbs, k, f, f_lo) = {
            let w = up(&eng, &wh);
            let cols = b1_witness(&eng, &w, n_c, n_b).expect("witness");
            let legs = cast_legs(&eng, &w, &cols).expect("legs");
            let k = legs.k as usize;
            let ell = legs.ell.download_on(eng.stream()).expect("ell");
            let l: Vec<crate::gpu1to1::ak3::ScrubBuf> =
                (0..2 * k).map(|t| eng.upload(&ell[t * n..(t + 1) * n]).expect("limb")).collect();
            (l, k, cols.f, cols.f_lo)
        };
        let ext: Vec<*const u64> = limbs.iter().map(|b| b.ptr()).collect();
        let live0 = crate::gpu1to1::ak3_mem::live_bytes();
        let (out, base, peak) = with_peak(|| {
            let w = up(&eng, &wh);
            let cols = b1_witness(&eng, &w, n_c, n_b).expect("witness");
            let legs = cast_legs_ext(&eng, &w, &cols, &ext).expect("legs");
            drop(w);
            let mut st = seed ^ 0xA5A5;
            let zeta: Vec<E3> = (0..nh as usize).map(|_| rand_e3(&mut st)).collect();
            let delta: Vec<E3> = (0..2 * k).map(|_| rand_e3(&mut st)).collect();
            let lambda: [E3; 11] = std::array::from_fn(|_| rand_e3(&mut st));
            let inp = DsIn { zeta: &zeta, delta: &delta, lambda: &lambda, f: cols.f, f_lo: cols.f_lo, wf: &legs.wf, cast: Some(&legs), bump: None };
            let mut rho = |j: usize, _s: &[E3; 4]| [(j as u64 + 3) * 7919, 5, 11];
            mlph_ds(&eng, &cols, &inp, &mut rho).expect("ds")
        });
        let pk = crate::gpu1to1::ak3_mem::peak_bytes();
        println!(
            "AK3B1_WIRED_PEAK {name} n_h={nh} k={k} F={f} F_lo={f_lo}: device used GiB before {:.2} (resident limbs {:.2}), peak {:.2}, pass adds {:.2}; AK3 allocator live before {:.2}, peak so far {:.2}; rounds {}",
            gib(base),
            gib(2 * k * n * 8),
            gib(peak),
            gib(peak.saturating_sub(base)),
            gib(live0),
            gib(pk),
            out.rounds.len()
        );
        drop(limbs);
    }
}

/// A base column word at or above p (lo or hi of a round-0 pair) is refused
/// by name in the folded DS (k_fold0): `B1Err::Range`, never a wrong proof.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_fold0_refuses_noncanonical_words() {
    let (n_c, n_b) = (4u32, 3u32);
    let n = 1usize << (n_c + n_b);
    let eng = Eng::new().expect("engine");
    let wh = rand_cells(9, n_c, n_b, 20, 30);
    let w = up(&eng, &wh);
    let run = |at: Option<(usize, u64)>| -> Result<(), String> {
        let mut cols = b1_witness(&eng, &w, n_c, n_b).expect("witness");
        let legs = cast_legs(&eng, &w, &cols).expect("legs");
        if let Some((x, v)) = at {
            let mut oh = dl(&eng, &cols.oh, n);
            oh[x] = v;
            cols.oh = eng.upload(&oh).expect("upload");
        }
        let mut st = 77u64;
        let zeta: Vec<E3> = (0..(n_c + n_b) as usize).map(|_| rand_e3(&mut st)).collect();
        let delta: Vec<E3> = (0..2 * legs.k as usize).map(|_| rand_e3(&mut st)).collect();
        let lambda: [E3; 11] = std::array::from_fn(|_| rand_e3(&mut st));
        let inp = DsIn { zeta: &zeta, delta: &delta, lambda: &lambda, f: cols.f, f_lo: cols.f_lo, wf: &legs.wf, cast: Some(&legs), bump: None };
        let mut rho = |j: usize, _s: &[E3; 4]| [(j as u64 + 3) * 7919, 5, 11];
        match mlph_ds(&eng, &cols, &inp, &mut rho) {
            Ok(_) => Ok(()),
            Err(B1Err::Range) => Err("range".into()),
            Err(e) => Err(format!("{e:?}")),
        }
    };
    assert_eq!(run(None), Ok(()), "control: canonical words");
    for (name, at) in [("hi at p", (1usize, P)), ("hi all ones", (1, u64::MAX)), ("lo at p", (0, P)), ("lo at p + 5", (6, P + 5)), ("hi at last pair", (n - 1, P))] {
        assert_eq!(run(Some(at)), Err("range".to_string()), "{name}: a non-canonical base word must be refused by name");
    }
    println!("AK3B1_FOLD0_RANGE_PASS cases=5");
}
