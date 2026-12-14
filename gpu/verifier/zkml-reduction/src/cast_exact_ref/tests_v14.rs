//! V14-C and V14-D: tests and the KAT text of the D1 version-4 references.
//! `D1_KAT_V14_OUT=<path>` writes the text; the pin is checked without it.

use super::v14::*;
use super::*;
use std::fmt::Write as _;

const OCP: CastSpec = CastSpec::OCP448;

fn gname(s: CastSpec) -> &'static str {
    match s.grid {
        Grid::Ocp448 => "ocp448",
        Grid::Pierre480 => unreachable!("grid retired 9 Nov"),
    }
}

fn sh(x: i128) -> String {
    if x < 0 { format!("-0x{:x}", -x) } else { format!("0x{x:x}") }
}

fn e3h(e: E3) -> String {
    format!("0x{:016x} 0x{:016x} 0x{:016x}", e.0[0], e.0[1], e.0[2])
}

fn list<T>(v: &[T], f: impl Fn(&T) -> String) -> String {
    v.iter().map(f).collect::<Vec<_>>().join(",")
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 11
}

fn rand_e3(s: &mut u64) -> E3 {
    let mut c = || ((lcg(s) << 32) ^ lcg(s)) % P;
    E3([c(), c(), c()])
}

fn rand_pt(s: &mut u64, n: usize) -> Vec<E3> {
    (0..n).map(|_| rand_e3(s)).collect()
}

fn pts(z: &[E3]) -> String {
    z.iter().map(|e| e3h(*e)).collect::<Vec<_>>().join(" ")
}

fn dedup(mut v: Vec<i128>) -> Vec<i128> {
    v.sort_unstable();
    v.dedup();
    v
}

/// Edge integers for an fp8 site: zeros, the tie points of chosen ladder
/// steps and their neighbours, `T` and its neighbours.
fn fp8_edges(spec: CastSpec, f: u32, saturable: bool) -> Vec<i128> {
    let sc = 1i128 << (f - 10);
    let maxc = spec.max_code();
    let mut v = vec![0, 1, -1, sc, -sc, sc - 1, 1 - sc, sc + 1, 2 * sc];
    for k in [0u8, 1, 2, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 100, maxc - 2, maxc - 1] {
        if k >= maxc {
            continue;
        }
        let b = (mag10(k) + mag10(k + 1)) as i128 / 2 * sc;
        for d in [-1, 0, 1] {
            v.push(b + d);
            v.push(-(b + d));
        }
    }
    let t = spec.t(f);
    for d in [-1, 0, 1] {
        v.push(t + d);
        v.push(-(t + d));
    }
    if saturable {
        for x in [t * 2, t * 3 + 7, (1i128 << 61), (1i128 << 62) - 1, 1i128 << 62] {
            v.push(x);
            v.push(-x);
        }
    }
    dedup(v)
}

/// Edge integers for a bf16 site: the flush edge and AWAY ties at several
/// binades, plus ones and big values.
fn bf16_edges(f: u32, s: &mut u64) -> Vec<i128> {
    let mut v = vec![0, 1, -1, 2, 1 << 20, (1i128 << 62) - 1, 1i128 << 62];
    let ftz = if f >= 14 { 1i128 << (f - 14) } else { 0 };
    if ftz > 0 {
        for d in [-2, -1, 0, 1, 2] {
            v.push(ftz + d);
            v.push(-(ftz + d));
        }
    }
    for e in [-14i32, -13, -1, 0, 1, 5, 20] {
        let sft = e + f as i32 - 8;
        if sft < 0 {
            continue;
        }
        for k in [0i128, 1, 2, 63, 126, 127] {
            let w = (256 + 2 * k + 1) << sft;
            if w >= 1 << 62 {
                continue;
            }
            for d in [-1, 0, 1] {
                v.push(w + d);
                v.push(-(w + d));
            }
        }
        // top of the binade: the tie with the next power of two
        let w = 511i128 << sft;
        if w < 1 << 62 {
            for d in [-1, 0, 1] {
                v.push(w + d);
                v.push(-(w + d));
            }
        }
    }
    for _ in 0..12 {
        let sh = lcg(s) % 40 + 1;
        let x = (lcg(s) as i128) >> sh;
        v.push(x);
        v.push(-x);
    }
    dedup(v)
}

fn verdict_fp8(r: Result<u8, CastRefuse>) -> String {
    match r {
        Ok(c) => format!("code=0x{c:02x}"),
        Err(CastRefuse::AboveT) => "REFUSE above_t".into(),
        Err(CastRefuse::Frac) => "REFUSE frac".into(),
        Err(CastRefuse::Domain) => "OUT_OF_DOMAIN".into(),
    }
}

fn verdict_bf16(r: Result<u16, CastRefuse>) -> String {
    match r {
        Ok(c) => format!("code=0x{c:04x}"),
        Err(CastRefuse::Frac) => "REFUSE frac".into(),
        Err(_) => "OUT_OF_DOMAIN".into(),
    }
}

const LEDGERS: [Ledger; 6] = [
    Ledger { n1: 24, rope: 20, v_pre: 18, attn: 22, normed: 22, normed_op: 18, gate: 26, h: 37, h_op: 33, out: 40 },
    Ledger { n1: 10, rope: 10, v_pre: 10, attn: 10, normed: 10, normed_op: 10, gate: 10, h: 12, h_op: 12, out: 10 },
    Ledger { n1: 53, rope: 45, v_pre: 12, attn: 46, normed: 53, normed_op: 49, gate: 49, h: 30, h_op: 30, out: 53 },
    Ledger { n1: 22, rope: 22, v_pre: 22, attn: 22, normed: 22, normed_op: 18, gate: 50, h: 37, h_op: 33, out: 40 },
    Ledger { n1: 9, rope: 11, v_pre: 40, attn: 9, normed: 22, normed_op: 22, gate: 5, h: 37, h_op: 41, out: 30 },
    Ledger { n1: 14, rope: 53, v_pre: 54, attn: 30, normed: 20, normed_op: 22, gate: 14, h: 10, h_op: 40, out: 4 },
];

const SITES: [(Site, &str); 10] = [
    (Site::AttnN1Wide, "attn.n1_wide"),
    (Site::AttnQRoped, "attn.q_roped"),
    (Site::AttnK, "attn.k"),
    (Site::AttnV, "attn.v"),
    (Site::AttnX2, "attn.x2"),
    (Site::MlpNormed, "mlp.normed"),
    (Site::MlpGate, "mlp.gate"),
    (Site::MlpH, "mlp.h"),
    (Site::MlpOut, "layer.mlp_out"),
    (Site::LayerX3, "layer.x3"),
];

fn ledger_str(l: &Ledger) -> String {
    format!(
        "n1={} rope={} v_pre={} attn={} normed={} normed_op={} gate={} h={} h_op={} out={}",
        l.n1, l.rope, l.v_pre, l.attn, l.normed, l.normed_op, l.gate, l.h, l.h_op, l.out
    )
}

fn site_text(r: Result<SiteParams, SiteRefuse>) -> String {
    match r {
        Ok(p) => format!(
            "ty={} wide={} f={} sat={} committed={}",
            if p.ty == Ty::Fp8 { "fp8" } else { "bf16" },
            p.wide,
            p.f,
            p.saturable as u8,
            p.committed as u8
        ),
        Err(SiteRefuse::Frac(f)) => format!("REFUSE frac f={f}"),
        Err(SiteRefuse::BlockFracBelow10) => "REFUSE block_frac_below_10".into(),
        Err(SiteRefuse::HFracOutside) => "REFUSE h_frac_outside".into(),
        Err(SiteRefuse::NoBlocks) => "REFUSE no_blocks".into(),
    }
}

const FB_SETS: [&[u32]; 7] =
    [&[37], &[34, 37, 34, 36], &[10, 53], &[11, 12, 13, 14], &[9, 20], &[20, 54], &[10, 10, 10]];

pub fn kat_text() -> String {
    let mut o = String::new();
    let mut s = 0x14_0000_0000_0001u64;
    let _ = writeln!(o, "# D1 KATs, statement version 4: 11.2 SiLU swap, 11.3 and 10.18 MLP-half casts. Spec of record v1.4.3 (8ed22e66);");
    let _ = writeln!(o, "# the 5 non-saturable fp8 kinds (n1_wide, q_roped, k, v, gate: T-5, T = 448 << f, SP = SN = 0) are v1.4.4-pending.");
    let _ = writeln!(o, "# Written by cast_exact_ref::tests_v14::kat_text; the oracle is check_kats_v14.py (Python big ints).");
    let _ = writeln!(o, "# Integers w, m: signed hex. Codes and field words: hex. E3 = 3 canonical u64 words c0 c1 c2 of");
    let _ = writeln!(o, "# GF(p)[X]/(X^3 - 7), coordinate 0 first. Points: variable 0 first (lowest index bit). 1 case per line.");
    let _ = writeln!(o, "# grid: ocp448 (OCP E4M3, ties to EVEN, max 448; the only grid).");
    let _ = writeln!(o, "# Table row (9.3): VAL LO HI SP SN per code, integers at frac f; empty row = VAL 0, LO 1, HI 0, SP 0, SN 0.");
    let _ = writeln!(o, "# GATE_LS term = sum over codes c of Y1[c] * (LO[c] + e0 HI[c] + e1 SP[c] + e2 SN[c]) + e3 * Y2[c] * SILU_code[c],");
    let _ = writeln!(o, "# e0..e3 = the 4 E3 values of the eps= field in order (eps' to eps''''); SP = SN = 0 at version 4, so the e1, e2 terms vanish.");
    let _ = writeln!(o, "# H_LS term = sum over rows i of Y1[i] * (LO[i] + e0 HI[i] + e1 SEG[i]) + e2 * Y2[i] * VAL[i]; e0..e2 = eps= in order.");
    let _ = writeln!(o, "# OUT_OF_DOMAIN: |w| >= 2^62, not an honest case (A-1); do not test an outcome.");

    let _ = writeln!(o, "## SILU: rank order (digest order), code order, rank map, MLE, digest (11.2 (c), 10.12)");
    for spec in [OCP] {
        let codes = silu_rank_codes(spec);
        let rk = silu_rank(spec);
        let sc = silu_code(spec);
        for i in 0..256 {
            let _ = writeln!(o, "SILU_RANK {} {i} code=0x{:02x} field=0x{:016x}", gname(spec), codes[i], rk[i]);
        }
        for c in 0..256 {
            let _ = writeln!(o, "SILU_CODE {} 0x{c:02x} field=0x{:016x}", gname(spec), sc[c]);
        }
        let tab: Vec<crate::goldilocks::Goldilocks> = rk.iter().map(|&x| crate::goldilocks::Goldilocks::from(x)).collect();
        let d = crate::stmt_v13::silu_digest(&tab);
        let _ = writeln!(o, "SILU_DIGEST {} {}", gname(spec), d.iter().map(|b| format!("{b:02x}")).collect::<String>());
        for _ in 0..3 {
            let z = rand_pt(&mut s, 8);
            let _ = writeln!(o, "SILU_CODE_MLE {} z={} = {}", gname(spec), pts(&z), e3h(silu_code_mle(spec, &z)));
        }
    }
    for c in 0..256u32 {
        let _ = writeln!(o, "RANK 0x{c:02x} {}", rank(c as u8));
    }

    let _ = writeln!(o, "## SITE: ledger to CastInst parameters (1.6.5, 10.18); fb = the P2 hfracs per block");
    for l in &LEDGERS {
        for (site, name) in SITES {
            let fbs: &[&[u32]] = if site == Site::MlpH { &FB_SETS } else { &[&[]] };
            for fb in fbs {
                let fbt = if site == Site::MlpH { format!(" fb={}", list(fb, |x| x.to_string())) } else { String::new() };
                let _ = writeln!(o, "SITE {name} {}{fbt} -> {}", ledger_str(l), site_text(site_params(site, l, fb)));
            }
        }
        let (xc, oc, x3) = ledger_reads(l);
        let _ = writeln!(o, "LEDGER_READS {} -> xc_rec={xc} out_c_rec={oc} x3={x3} next_in={}", ledger_str(l), bfa(x3));
    }
    for (out, shift) in [(40u32, 8i64), (10, -4), (2, -4), (0, -7), (5, 0), (20, -25), (53, 0)] {
        let (w, t) = out_cast_fracs(out, shift);
        let _ = writeln!(o, "OUTFRACS out={out} shift={shift} -> wide={w} target={t}");
    }
    for f in [0u32, 3, 14, 15, 21, 22, 53] {
        let _ = writeln!(o, "BFA {f} -> {}", bfa(f));
    }
    for fb in FB_SETS {
        let r = h_fset(fb);
        let t = match r {
            Ok(v) => format!("fset={} F={}", list(&v, |x| x.to_string()), v.last().unwrap()),
            Err(e) => site_text(Err(e)),
        };
        let _ = writeln!(o, "HFSET fb={} -> {t}", list(fb, |x| x.to_string()));
    }

    let _ = writeln!(o, "## CT_DIGEST_OCP448: code_table_digest of the OCP448 EVEN fp8 table at every f (9.3)");
    for f in 10..=53u32 {
        for sat in [false, true] {
            let t = FracTable::build(OCP, f, sat).unwrap();
            let d = fs::code_table_digest(&t);
            let _ = writeln!(o, "CT_DIGEST_OCP448 f={f} sat={} {}", sat as u8, d.iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
    }

    let _ = writeln!(o, "## CT_ROW: table rows (9.3) of the non-saturable OCP448 table; VAL LO HI SP SN, hex integers");
    for f in [10u32, 22, 53] {
        let t = FracTable::build(OCP, f, false).unwrap();
        for c in [0x00usize, 0x01, 0x08, 0x7e, 0x7f, 0x80, 0xfe, 0xff] {
            let r = t.rows[c];
            let _ = writeln!(o, "CT_ROW sat=0 f={f} code=0x{c:02x} -> val={} lo={} hi={} sp={} sn={}", sh(r.val as i128), sh(r.lo as i128), sh(r.hi as i128), r.sp, r.sn);
        }
    }

    let _ = writeln!(o, "## CAST: Q_f(w) per site; sat=0 at every site (version 4); every fp8 site refuses |w| > T (T-5)");
    let fp8_cases: [(&str, CastSpec, u32, u32, bool); 20] = [
        ("attn.n1_wide", OCP, 22, 22, false),
        ("attn.n1_wide", OCP, 10, 10, false),
        ("attn.n1_wide", OCP, 53, 53, false),
        ("attn.q_roped", OCP, 20, 20, false),
        ("attn.q_roped", OCP, 11, 11, false),
        ("attn.k", OCP, 20, 20, false),
        ("attn.k", OCP, 53, 53, false),
        ("attn.v", OCP, 18, 18, false),
        ("attn.v", OCP, 10, 10, false),
        ("mlp.normed", OCP, 22, 18, false),
        ("mlp.normed", OCP, 22, 10, false),
        ("mlp.normed", OCP, 60, 53, false),
        ("mlp.gate", OCP, 26, 30, false),
        ("mlp.gate", OCP, 10, 10, false),
        ("mlp.gate", OCP, 49, 53, false),
        ("mlp.gate", OCP, 26, 11, false),
        ("mlp.h", OCP, 37, 14, false),
        ("mlp.h", OCP, 37, 37, false),
        ("mlp.h", OCP, 37, 53, false),
        ("mlp.h", OCP, 37, 10, false),
    ];
    for (name, spec, wide, f, sat) in fp8_cases {
        for w in fp8_edges(spec, f, sat) {
            let _ = writeln!(
                o,
                "CAST {name} {} wide={wide} f={f} sat={} w={} -> {}",
                gname(spec),
                sat as u8,
                sh(w),
                verdict_fp8(cast_fp8(spec, f, sat, w))
            );
        }
    }
    for (name, wide, f) in [
        ("attn.x2", 22u32, 22u32),
        ("attn.x2", 10, 10),
        ("attn.x2", 14, 14),
        ("layer.mlp_out", 41, 30),
        ("layer.mlp_out", 53, 53),
        ("layer.x3", 21, 21),
        ("layer.x3", 30, 30),
    ] {
        for w in bf16_edges(f, &mut s) {
            let _ = writeln!(o, "CAST {name} bf16 wide={wide} f={f} sat=0 w={} -> {}", sh(w), verdict_bf16(cast_bf16(f, w)));
        }
    }
    for f in [9i64, 54] {
        let _ = writeln!(o, "CAST mlp.gate ocp448 wide=26 f={f} sat=0 w=0x1 -> REFUSE frac");
        let _ = writeln!(o, "CAST attn.x2 bf16 wide=26 f={f} sat=0 w=0x1 -> REFUSE frac");
    }

    let _ = writeln!(o, "## GATE_CELL: the gate cast and its table value (11.2); f = gate_frac + sigma");
    for spec in [OCP] {
        for (gf, sg) in [(26u32, 4i64), (10, 0), (49, 4), (22, 0), (30, 4), (5, 4), (50, 4)] {
            let f = gf as i64 + sg;
            let ws: Vec<i128> = if (10..=53).contains(&f) { fp8_edges(spec, f as u32, false) } else { vec![1, -1] };
            for m in ws {
                let t = match gate_cell(spec, gf, sg, m) {
                    Ok(g) => format!("f={} code=0x{:02x} rank={} silu=0x{:016x}", g.f, g.code, rank(g.code), g.silu),
                    Err(CastRefuse::Frac) => "REFUSE frac".into(),
                    Err(CastRefuse::AboveT) => "REFUSE above_t".into(),
                    Err(_) => "OUT_OF_DOMAIN".into(),
                };
                let _ = writeln!(o, "GATE_CELL {} gate_frac={gf} sigma={sg} m={} -> {t}", gname(spec), sh(m));
            }
        }
    }

    let _ = writeln!(o, "## GATE_LS: 2^n cells; Y1 at rho_D, Y2 at r_h; term and v_s (11.2 (b) X7); Y sparse code:E3 pairs");
    let mut gate_cases: Vec<(CastSpec, u32, Vec<i128>)> = Vec::new();
    for (spec, f) in [(OCP, 30u32), (OCP, 10), (OCP, 53), (OCP, 22)] {
        let ed: Vec<i128> = fp8_edges(spec, f, false).into_iter().filter(|x| x.abs() <= spec.t(f)).collect();
        let mut w: Vec<i128> = (0..16).map(|i| ed[(i * 7 + f as usize) % ed.len()]).collect();
        w[0] = 0;
        w[1] = -1;
        gate_cases.push((spec, f, w));
    }
    // all-saturated row; only -0 and +0 codes
    gate_cases.push((OCP, 30, vec![spec_t(OCP, 30); 8].into_iter().enumerate().map(|(i, x)| if i % 2 == 0 { x } else { -x }).collect()));
    gate_cases.push((OCP, 10, vec![0, -1, 0, -1, 0, 0, -1, -1]));
    for (spec, f, w) in gate_cases {
        let n = w.len().trailing_zeros() as usize;
        let rho = rand_pt(&mut s, n);
        let rh = rand_pt(&mut s, n);
        let e = [rand_e3(&mut s), rand_e3(&mut s), rand_e3(&mut s), rand_e3(&mut s)];
        let g = gate_ls(spec, f, &w, &rho, &rh, e).unwrap();
        let sp = |y: &[E3]| {
            y.iter()
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .map(|(c, v)| format!("0x{c:02x}:{}", e3h(*v).replace(' ', "/")))
                .collect::<Vec<_>>()
                .join(",")
        };
        let _ = writeln!(
            o,
            "GATE_LS {} f={f} n={n} w={} rho={} rh={} eps={} -> codes={} y1={} y2={} v_s={} term={}",
            gname(spec),
            list(&w, |x| sh(*x)),
            pts(&rho).replace(' ', "/"),
            pts(&rh).replace(' ', "/"),
            pts(&e).replace(' ', "/"),
            list(&g.codes, |c| format!("0x{c:02x}")),
            sp(&g.y1),
            sp(&g.y2),
            e3h(g.v_s).replace(' ', "/"),
            e3h(g.term).replace(' ', "/"),
        );
    }

    let _ = writeln!(o, "## HTAB_MLE: the mlp.h table of 2^16 rows at a point of E^16: VAL LO HI SEG (10.18 (c3))");
    for spec in [OCP] {
        for fset in [vec![22u32], vec![10, 53], vec![14, 15, 30], (10..=53).collect::<Vec<u32>>()] {
            let t = HTable::build(spec, &fset).unwrap();
            let z = rand_pt(&mut s, 16);
            assert_eq!(t.closed(&z), t.direct(&z));
            let m = t.closed(&z);
            let _ = writeln!(
                o,
                "HTAB_MLE {} fset={} z={} -> val={} lo={} hi={} seg={}",
                gname(spec),
                list(&fset, |x| x.to_string()),
                pts(&z).replace(' ', "/"),
                e3h(m[0]).replace(' ', "/"),
                e3h(m[1]).replace(' ', "/"),
                e3h(m[2]).replace(' ', "/"),
                e3h(m[3]).replace(' ', "/"),
            );
        }
    }

    let _ = writeln!(o, "## HROW: rows of the mlp.h table by index i = 256 j + c: VAL LO HI SEG");
    for fset in [vec![10u32, 53], vec![14, 15, 30]] {
        let t = HTable::build(OCP, &fset).unwrap();
        let top = 256 * fset.len();
        for i in [0usize, 1, 0x7e, 0x7f, 0x80, 0xfe, 0xff, 256, 256 + 0x7e, top - 1, top, top + 1, 0xffff] {
            if i >= H_ROWS {
                continue;
            }
            let r = t.rows[i];
            let _ = writeln!(
                o,
                "HROW ocp448 fset={} i=0x{i:04x} -> val={} lo={} hi={} seg={}",
                list(&fset, |x| x.to_string()),
                sh(r.val as i128),
                sh(r.lo as i128),
                sh(r.hi as i128),
                t.seg[i]
            );
        }
    }

    let _ = writeln!(o, "## HCAST: mlp.h cells at their block frac; I = 256 j_b + c; blocks of blen cells, in-block index low");
    let blen = 4usize;
    let h_cases: [(CastSpec, Vec<u32>); 5] =
        [(OCP, vec![14, 22, 14, 53]), (OCP, vec![10, 10]), (OCP, vec![37, 36, 38, 10, 53, 37, 12, 14]), (OCP, vec![22, 11]), (OCP, vec![53, 14])];
    for (k, (spec, fb)) in h_cases.iter().enumerate() {
        let mut w: Vec<i128> = Vec::new();
        for (b, &f) in fb.iter().enumerate() {
            let ed = fp8_edges(*spec, f, false);
            let ed: Vec<i128> = ed.into_iter().filter(|x| x.abs() <= spec.t(f)).collect();
            for i in 0..blen {
                w.push(ed[(i * 11 + b * 5 + k) % ed.len()]);
            }
        }
        let c = h_index(*spec, fb, blen, &w).unwrap();
        let _ = writeln!(
            o,
            "HCAST {} blen={blen} fb={} w={} -> fset={} jb={} codes={} idx={}",
            gname(*spec),
            list(fb, |x| x.to_string()),
            list(&w, |x| sh(*x)),
            list(&c.fset, |x| x.to_string()),
            list(&c.jb, |x| x.to_string()),
            list(&c.codes, |x| format!("0x{x:02x}")),
            list(&c.idx, |x| format!("0x{x:04x}")),
        );
        // one cell above T in the first block, and a block with no live cell
        let mut bad = w.clone();
        bad[1] = spec.t(fb[0]) + 1;
        let r = h_index(*spec, fb, blen, &bad);
        let _ = writeln!(
            o,
            "HCAST_REFUSE {} blen={blen} fb={} w={} -> {}",
            gname(*spec),
            list(fb, |x| x.to_string()),
            list(&bad, |x| sh(*x)),
            if matches!(r, Err(HRefuse::AboveT { cell: 1 })) { "REFUSE above_t cell=1" } else { "WRONG" }
        );
    }

    let _ = writeln!(o, "## H_LS: SEG(I(x)) = j_b, Y1 at rho_D, Y2 at r_out; ip1 = <L + e1 H + e2 SEG, Y1>, ip2 = <VAL, Y2>");
    for (k, (spec, fb)) in h_cases.iter().enumerate() {
        let mut w: Vec<i128> = Vec::new();
        for (b, &f) in fb.iter().enumerate() {
            let ed: Vec<i128> = fp8_edges(*spec, f, false).into_iter().filter(|x| x.abs() <= spec.t(f)).collect();
            for i in 0..blen {
                w.push(ed[(i * 13 + b * 3 + k) % ed.len()]);
            }
        }
        let n = w.len().trailing_zeros() as usize;
        let rho = rand_pt(&mut s, n);
        let rout = rand_pt(&mut s, n);
        let e = [rand_e3(&mut s), rand_e3(&mut s), rand_e3(&mut s)];
        let g = h_ls(*spec, fb, blen, &w, &rho, &rout, e).unwrap();
        let sp = |y: &[E3]| {
            y.iter()
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .map(|(c, v)| format!("0x{c:04x}:{}", e3h(*v).replace(' ', "/")))
                .collect::<Vec<_>>()
                .join(",")
        };
        let _ = writeln!(
            o,
            "H_LS {} blen={blen} fb={} w={} rho={} rout={} eps={} -> y1={} y2={} seg_val={} seg_ip={} term={}",
            gname(*spec),
            list(fb, |x| x.to_string()),
            list(&w, |x| sh(*x)),
            pts(&rho).replace(' ', "/"),
            pts(&rout).replace(' ', "/"),
            pts(&e).replace(' ', "/"),
            sp(&g.y1),
            sp(&g.y2),
            e3h(g.seg_val).replace(' ', "/"),
            e3h(g.seg_ip).replace(' ', "/"),
            e3h(g.term).replace(' ', "/"),
        );
    }

    let _ = writeln!(o, "## PROVER_SCAN: the 5 non-saturable fp8 kinds at version 4; first element with |w| > T = 448 << f stops the prover");
    for site in ["attn.n1_wide", "attn.k", "attn.v", "attn.q_roped", "mlp.gate"] {
        for f in [10u32, 22, 53] {
            let t = OCP.t(f);
            for (tag, w) in [("at_t", vec![0, t, -t, 1]), ("above_t", vec![0, 5, -(t + 1), t + 1]), ("above_t_first", vec![t + 1]), ("zero", vec![0, 0])] {
                let r = prover_scan(site, OCP, f, &w);
                let _ = writeln!(
                    o,
                    "PROVER_SCAN {site} f={f} case={tag} w={} -> {}",
                    list(&w, |x| sh(*x)),
                    match r {
                        Ok(()) => "ACCEPT".to_string(),
                        Err(m) => format!("REFUSE {m} first={}", first_above_t(OCP, f, &w).unwrap()),
                    }
                );
            }
        }
    }

    let _ = writeln!(o, "## KB1: the port's forward SiLU bin (silu_index) on synthetic gate cells; bin = rank of the cast code");
    {
        use crate::fp8::{Fp8Grid, Fp8GridOverride};
        use crate::goldilocks::Goldilocks;
        use crate::resident::mlp::sound::silu_index;
        for spec in [OCP] {
            let _g = Fp8GridOverride::set(Fp8Grid::Ocp448);
            for (gf, sg) in [(26u32, 4i64), (10, 0), (49, 4)] {
                let ed = fp8_edges(spec, gf + sg as u32, false);
                for m in ed.into_iter().filter(|x| x.abs() <= spec.t(gf + sg as u32)).step_by(5) {
                    let a = Goldilocks::from(m.unsigned_abs() as u64) * crate::wide::pow2::<Goldilocks>(-(gf as i32));
                    let v = if m < 0 { -a } else { a };
                    let _ = writeln!(o, "KB1 {} gate_frac={gf} sigma={sg} m={} -> bin={}", gname(spec), sh(m), silu_index(v, gf, sg));
                }
            }
        }
    }
    o
}

fn spec_t(s: CastSpec, f: u32) -> i128 {
    s.t(f)
}

const KAT_V14_HASH: &str = "d771813474591feb8aa54e5be62dbf14a8fa942fd2f4115241a557b619925491";

#[test]
fn kat_file_v14() {
    let k = kat_text();
    if let Ok(path) = std::env::var("D1_KAT_V14_OUT") {
        std::fs::write(path, &k).unwrap();
        return;
    }
    let h = blake3::hash(k.as_bytes()).to_hex().to_string();
    eprintln!("KAT v14 text BLAKE3: {h} ({} lines)", k.lines().count());
    assert_eq!(h, KAT_V14_HASH);
}

#[test]
fn silu_tables_and_rank_map() {
    for spec in [OCP] {
        let (r, c) = (silu_rank(spec), silu_code(spec));
        let diff = (0..256).filter(|&i| r[i] != c[i]).count();
        assert_eq!(diff, 254, "254 of 256 entries differ between rank and code order");
        assert_eq!(c[0x00], c[0x80], "+0 and -0 meet the same value");
        assert_eq!(r[127], r[128]);
        for i in 0..=255u8 {
            assert_eq!(code_of_rank(rank(i)), i);
            assert_eq!(rank(code_of_rank(i)), i);
        }
        assert_eq!((rank(0x00), rank(0x7f), rank(0x80), rank(0xff)), (128, 255, 127, 0));
    }
    // ST's sha256 of the rank-order table (v1.3 10.12)
    use sha2::{Digest, Sha256};
    let hex = |spec| {
        let mut h = Sha256::new();
        for e in silu_rank(spec) {
            h.update(e.to_le_bytes());
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>()
    };
    assert_eq!(hex(OCP), "307e15e40df28b8b8a3a18544346f500c1a4147ec4403c17bf5fc866be49ca80");
}

#[test]
fn site_parameters() {
    let l = LEDGERS[0];
    let get = |s| site_params(s, &l, &[34, 37]).unwrap();
    assert_eq!(get(Site::AttnN1Wide), SiteParams { ty: Ty::Fp8, wide: 24, f: 24, saturable: false, committed: true });
    assert_eq!(get(Site::AttnV).f, 18);
    assert_eq!(prover_scan("attn.k", OCP, 10, &[448 << 10]), Ok(()));
    assert_eq!(prover_scan("attn.k", OCP, 10, &[(448 << 10) + 1]), Err("cast value above the non-saturable bound at attn.k".to_string()));
    assert_eq!(get(Site::MlpGate), SiteParams { ty: Ty::Fp8, wide: 26, f: 30, saturable: false, committed: false });
    assert_eq!(get(Site::MlpNormed), SiteParams { ty: Ty::Fp8, wide: 22, f: 18, saturable: false, committed: true });
    assert_eq!(get(Site::MlpH).f, 37);
    assert!(!get(Site::MlpH).saturable);
    assert_eq!(site_params(Site::MlpH, &l, &[9]), Err(SiteRefuse::BlockFracBelow10));
    assert_eq!(site_params(Site::MlpH, &l, &[54]), Err(SiteRefuse::HFracOutside));
    assert_eq!(out_cast_fracs(2, -4), (4, 0));
    assert_eq!(bfa(14), 21);
    assert_eq!(bfa(3), 10);
}

#[test]
fn cast_matches_the_table_rows() {
    // every edge integer lies in exactly the row of its code (tiling), and a
    // non-saturable site refuses exactly |w| > T
    let mut s = 7u64;
    for spec in [OCP] {
        for f in [10u32, 11, 22, 53] {
            for sat in [false, true] {
                let t = FracTable::build(spec, f, sat).unwrap();
                for w in fp8_edges(spec, f, sat) {
                    match cast_fp8(spec, f, sat, w) {
                        Ok(c) => assert!(t.row(c).holds(w, WB), "{} f={f} w={w} c={c:#x}", gname(spec)),
                        Err(CastRefuse::AboveT) => {
                            assert!(!sat && w.abs() > spec.t(f));
                            assert!((0..256).all(|c| !t.row(c as u8).holds(w, WB)), "T+ has no row");
                        }
                        Err(CastRefuse::Domain) => assert!(w.unsigned_abs() >= 1 << 62),
                        Err(e) => panic!("{e:?}"),
                    }
                }
            }
        }
    }
    for f in [10u32, 14, 22, 53] {
        let t = super::bf16::Bf16Table::build(f, false).unwrap();
        for w in bf16_edges(f, &mut s) {
            if let Ok(c) = cast_bf16(f, w) {
                assert!(t.row(c).holds(w, WB), "bf16 f={f} w={w} c={c:#x}");
            }
        }
    }
}

#[test]
fn h_table_closed_form_equals_direct_mle() {
    let mut s = 99u64;
    for spec in [OCP] {
        for fset in [vec![22u32], vec![10, 53], vec![14, 15, 30], (10..=53).collect::<Vec<u32>>()] {
            let t = HTable::build(spec, &fset).unwrap();
            let z = rand_pt(&mut s, 16);
            assert_eq!(t.closed(&z), t.direct(&z), "{} {fset:?}", gname(spec));
        }
    }
    // the plant: SEG = 0 on the padding rows breaks the closed form
    let t = HTable::build(OCP, &[10, 53]).unwrap();
    let mut bad = t.clone();
    for i in 512..H_ROWS {
        bad.seg[i] = 0;
    }
    let z = rand_pt(&mut s, 16);
    assert_ne!(t.closed(&z), bad.direct(&z));
}

#[test]
fn gate_and_h_ls_identities() {
    let mut s = 5u64;
    for (spec, f) in [(OCP, 30u32), (OCP, 10), (OCP, 22)] {
        let ed: Vec<i128> = fp8_edges(spec, f, false).into_iter().filter(|x| x.abs() <= spec.t(f)).collect();
        let w: Vec<i128> = (0..16).map(|i| ed[(i * 5 + 1) % ed.len()]).collect();
        let (rho, rh) = (rand_pt(&mut s, 4), rand_pt(&mut s, 4));
        let e = [rand_e3(&mut s), rand_e3(&mut s), rand_e3(&mut s), rand_e3(&mut s)];
        let g = gate_ls(spec, f, &w, &rho, &rh, e).unwrap();
        assert_eq!(g.term, g.rhs, "X7 gate term = L~ + e H~ + e SP~ + e SN~ + e v_s");
        // a rank-order table at the code index breaks it
        let mut y = E3::ZERO;
        let r = silu_rank(spec);
        for c in 0..256 {
            y = y.add(g.y2[c].scale(r[c]));
        }
        assert_ne!(y, g.v_s, "rank order at the code index is wrong");
    }
    for (spec, fb) in [(OCP, vec![14u32, 22, 14, 53]), (OCP, vec![10, 10]), (OCP, vec![22, 11])] {
        let mut w = Vec::new();
        for (b, &f) in fb.iter().enumerate() {
            let ed: Vec<i128> = fp8_edges(spec, f, false).into_iter().filter(|x| x.abs() <= spec.t(f)).collect();
            for i in 0..4 {
                w.push(ed[(i * 3 + b) % ed.len()]);
            }
        }
        let n = w.len().trailing_zeros() as usize;
        let (rho, rout) = (rand_pt(&mut s, n), rand_pt(&mut s, n));
        let e = [rand_e3(&mut s), rand_e3(&mut s), rand_e3(&mut s)];
        let g = h_ls(spec, &fb, 4, &w, &rho, &rout, e).unwrap();
        assert_eq!(g.seg_ip, g.seg_val, "<SEG, Y1> = j~(rho_D)");
        assert_eq!(g.term, g.rhs);
    }
}

/// KB-1, Mac part, on synthetic tensors: the forward's SiLU bin (the port's
/// `silu_index`) equals the rank of the cast code from the table fibers, and
/// the table values agree, at every cell; both grids.
#[test]
fn kb1_forward_bin_equals_cast_code() {
    use crate::fp8::{Fp8Grid, Fp8GridOverride};
    use crate::goldilocks::Goldilocks;
    use crate::resident::mlp::sound::silu_index;
    let mut s = 0xCB1u64;
    let mut cells = 0u64;
    for spec in [OCP] {
        let _g = Fp8GridOverride::set(Fp8Grid::Ocp448);
        let sc = silu_rank(spec);
        for (gf, sg) in [(10u32, 0i64), (18, 0), (18, 4), (26, 4), (30, 4), (40, 4), (49, 4), (22, 0), (36, 8)] {
            let f = gf + sg as u32;
            if !(10..=53).contains(&f) {
                continue;
            }
            let t = FracTable::build(spec, f, false).unwrap();
            let tt = spec.t(f);
            let mut ms: Vec<i128> = fp8_edges(spec, f, false).into_iter().filter(|x| x.abs() <= tt).collect();
            for c in 0..256usize {
                let r = t.rows[c];
                if r.is_empty() {
                    continue;
                }
                for x in [r.lo as i128, r.hi as i128] {
                    if (r.sp == 1 && x == r.hi as i128) || (r.sn == 1 && x == r.lo as i128) {
                        continue;
                    }
                    for d in [-1, 0, 1] {
                        if (x + d).abs() <= tt {
                            ms.push(x + d);
                        }
                    }
                }
            }
            for _ in 0..3000 {
                let sh = lcg(&mut s) % (f as u64 + 12);
                let x = ((lcg(&mut s) as i128) >> (30 + sh.min(30))) << (sh / 2);
                ms.push(if lcg(&mut s) & 1 == 0 { x } else { -x });
            }
            assert_eq!(gate_cell(spec, gf, sg, tt + 1), Err(CastRefuse::AboveT));
            for m in ms {
                if m.abs() > tt {
                    continue;
                }
                let a = Goldilocks::from(m.unsigned_abs() as u64) * crate::wide::pow2::<Goldilocks>(-(gf as i32));
                let v = if m < 0 { -a } else { a };
                let bin = silu_index(v, gf, sg);
                let cell = gate_cell(spec, gf, sg, m).unwrap();
                assert_eq!(bin, rank(cell.code) as usize, "code: {} gf={gf} sg={sg} m={m}", gname(spec));
                assert_eq!(sc[bin], cell.silu, "value: {} gf={gf} sg={sg} m={m}", gname(spec));
                cells += 1;
            }
        }
    }
    eprintln!("KB-1 Mac: {cells} synthetic cells, 0 code mismatches, 0 value mismatches");
}
