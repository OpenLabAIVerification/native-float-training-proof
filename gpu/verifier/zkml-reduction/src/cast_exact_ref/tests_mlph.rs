//! Tests and the KAT text of the full `mlp.h` cast DS (mlph.rs).
//! `D1_KAT_MLPH_OUT=<path>` writes the text; the pin is checked without it.

use super::b1::*;
use super::epilogue::E2;
use super::mlph::*;
use super::tests_b1::*;
use super::v14::E3;
use super::*;
use std::fmt::Write as _;

/// 4 blocks of 4 cells at fracs 10 to 14: `R = F + 6 = 20`, 1 limb per leg.
fn lowf() -> Inst {
    let w = blocks(
        2,
        &[
            vec![(300 << 14) + 5, -77, 3, 0],
            vec![-((224 << 10) + 1), 6, -2, 9],
            vec![448 << 12, 448 << 12, -5, 0],
            vec![(300 << 11) - 3, 1 << 9, 0, -1],
        ],
    );
    Inst { name: "LOWF", n_c: 2, w }
}

fn insts() -> Vec<Inst> {
    let mut v = vec![lowf()];
    v.extend(all_honest());
    v
}

fn setup(i: &Inst) -> (B1Wit, CastCols) {
    let wit = build(OCP, i.n_c, &i.w).unwrap();
    let cc = cast_cols(OCP, &wit);
    (wit, cc)
}

fn point<E: Ext>(seed: u64, n: usize) -> Vec<E> {
    pt3(seed, n).iter().map(|e| E::from_coords(&e.coords()[..E::K])).collect()
}

fn fpub<E: Ext>(c: &B1Cols, cc: &CastCols, seed: u64) -> FullPub<E> {
    let b1 = pubs_of::<E>(c, seed);
    let delta = point::<E>(seed + 100, cc.n_trees());
    let lam_t = honest_lambda_t(cc, &b1.zeta);
    FullPub { b1, k: cc.k, delta, lam_t }
}

fn fixed_rho<E: Ext>(rho: Vec<E>) -> impl FnMut(&[E; 3]) -> E {
    let mut j = 0;
    move |_| {
        j += 1;
        rho[j - 1]
    }
}

fn verdict<E: Ext>(p: &FullPub<E>, lam: &[E; N_TERMS], pr: &FullProof<E>) -> Result<(), DsFail> {
    let sent: Vec<[E; 3]> = (0..pr.evals.len()).map(|j| pr.sent(j)).collect();
    ds_verify_full(p, lam, &sent, &pr.rho, &pr.finals)
}

fn round0_ok<E: Ext>(pr: &FullProof<E>) -> bool {
    pr.evals[0][0].add(pr.evals[0][1]) == pr.claim
}

#[test]
fn limb_counts_of_the_shapes() {
    let k = |i: &Inst| setup(i).1.k;
    assert_eq!((k(&lowf()), k(&ties()), k(&edges()), k(&same())), (1, 2, 3, 2));
}

#[test]
fn limb_counts_at_the_boundaries() {
    for (f, k) in [(10, 1), (18, 1), (19, 2), (42, 2), (43, 3), (53, 3)] {
        assert_eq!(limbs_per_leg(f), k, "F = {f}");
    }
    // honest DS at F = 19 (R = 25) and F = 43 (R = 49): the first shape of 2 and of 3 limbs
    for (flo, f, k) in [(19u32, 19u32, 2usize), (19, 43, 3)] {
        let w = blocks(2, &[vec![300i128 << f, -7, 3, 0], vec![-(300i128 << flo), 5, 0, 1]]);
        let wit = build(OCP, 2, &w).unwrap();
        assert_eq!((wit.cols.f_lo, wit.cols.f), (flo, f));
        let cc = cast_cols(OCP, &wit);
        assert_eq!(cc.k, k);
        let (p, lam) = (fpub::<E3>(&wit.cols, &cc, 81), lam_of::<E3>(23));
        let a = ds_prove_full(&p, &wit.cols, &cc, &lam, None, &mut chal::<E3>(6));
        assert_eq!(verdict(&p, &lam, &a), Ok(()));
    }
}

#[test]
fn cast_columns_are_honest() {
    for i in insts() {
        let (wit, cc) = setup(&i);
        for x in 0..i.w.len() {
            assert_eq!(cc.g1[x] as i128 + cc.lo[x] as i128, i.w[x], "{}: g1 = w - L", i.name);
            assert_eq!(cc.hi[x] as i128 - cc.g2[x] as i128, i.w[x], "{}: g2 = H - w", i.name);
            assert!(i.w[x] >= cc.lo[x] as i128 && i.w[x] <= cc.hi[x] as i128);
        }
        let _ = wit;
    }
}

fn honest_full<E: Ext>() {
    for i in insts() {
        let (wit, cc) = setup(&i);
        let c = &wit.cols;
        let (p, lam) = (fpub::<E>(c, &cc, 21), lam_of::<E>(5));
        let a = ds_prove_full_naive(&p, c, &cc, &lam, None, None, &mut chal::<E>(1));
        let b = ds_prove_full(&p, c, &cc, &lam, None, &mut chal::<E>(1));
        assert_eq!(a, b, "{}: structured prover = direct prover", i.name);
        assert!(round0_ok(&a), "{}", i.name);
        assert_eq!(verdict(&p, &lam, &a), Ok(()), "{}", i.name);
        // finals: OH, w at rho; L, H, limbs at rho; block columns at rho_hi
        let (b1, cast) = split_finals(&a.finals, cc.k);
        let atoms = cast_atom_cols(c, &cc);
        for (k, col) in atoms.iter().enumerate() {
            assert_eq!(cast[k], mle_base(col, &a.rho), "{}: cast atom {k}", i.name);
        }
        assert_eq!(b1[1], cast[0]);
        assert_eq!(b1[0], mle_base(&c.oh, &a.rho));
        assert_eq!(b1[2], mle_base(&c.sig, &a.rho[c.n_c..]));
        assert_eq!(a.finals.len(), atom_names(cc.k).len());
        // a wrong cast final and a wrong lambda_t are refused
        for k in [2, 3, 3 + cc.k - 1] {
            if k < a.finals.len() {
                let mut bad = a.finals.clone();
                bad[k] = bad[k].add(E::one());
                assert_eq!(verdict(&p, &lam, &FullProof { finals: bad, ..a.clone() }), Err(DsFail::Final), "{} final {k}", i.name);
            }
        }
        for t in 0..2 * cc.k {
            let mut q = p.clone();
            q.lam_t[t] = q.lam_t[t].add(E::one());
            assert_eq!(verdict(&q, &lam, &a), Err(DsFail::Final), "{}: lambda_t {t}", i.name);
        }
    }
}

#[test]
fn honest_full_ds_k2() {
    honest_full::<E2>();
}

#[test]
fn honest_full_ds_k3() {
    honest_full::<E3>();
}

#[test]
fn each_cast_term_mutated_alone_fails() {
    for i in [lowf(), ties(), edges()] {
        let (wit, cc) = setup(&i);
        let c = &wit.cols;
        let (p, lam) = (fpub::<E3>(c, &cc, 31), lam_of::<E3>(7));
        for t in 0..cc.n_trees() {
            let a = ds_prove_full_naive(&p, c, &cc, &lam, None, Some(t), &mut chal::<E3>(2));
            let b = ds_prove_full(&p, c, &cc, &lam, Some(t), &mut chal::<E3>(2));
            assert_eq!(a, b, "{} term {t}: structured = direct", i.name);
            assert!(!round0_ok(&a), "{} cast term {t}: round 0 sum", i.name);
            assert_eq!(verdict(&p, &lam, &a), Err(DsFail::Final), "{} cast term {t}", i.name);
            // the term rides its own delta: with delta_t = 0 the mutant is inert
            let mut q = p.clone();
            q.delta[t] = E3::ZERO;
            let z = ds_prove_full(&q, c, &cc, &lam, Some(t), &mut chal::<E3>(2));
            assert_eq!(verdict(&q, &lam, &z), Ok(()), "{} delta_{t} = 0", i.name);
        }
    }
}

#[test]
fn each_b1_term_mutated_alone_fails_in_the_full_ds() {
    for i in [lowf(), ties()] {
        let (wit, cc) = setup(&i);
        let c = &wit.cols;
        let (p, lam) = (fpub::<E3>(c, &cc, 33), lam_of::<E3>(9));
        for m in 0..N_TERMS {
            let a = ds_prove_full_naive(&p, c, &cc, &lam, Some(m), None, &mut chal::<E3>(3));
            assert!(!round0_ok(&a), "{} B1 term {}: round 0 sum", i.name, m + 1);
            assert_eq!(verdict(&p, &lam, &a), Err(DsFail::Final), "{} B1 term {}", i.name, m + 1);
        }
    }
}

#[test]
fn witness_violations_of_the_cast_are_refused() {
    for i in [ties(), edges()] {
        let (wit, cc) = setup(&i);
        let c = &wit.cols;
        let (p, lam) = (fpub::<E3>(c, &cc, 35), lam_of::<E3>(11));
        let run = |c2: &B1Cols, cc2: &CastCols| {
            let a = ds_prove_full(&p, c2, cc2, &lam, None, &mut chal::<E3>(4));
            (round0_ok(&a), verdict(&p, &lam, &a))
        };
        assert_eq!(run(c, &cc), (true, Ok(())));
        // a committed limb of g1 (and of g2) moved by 1 at a cell
        for leg in 0..2 {
            let mut c2 = cc.clone();
            c2.ell[leg * cc.k][3] += 1;
            assert_eq!(run(c, &c2), (false, Err(DsFail::Final)), "{} limb leg {leg}", i.name);
        }
        // L, H moved by 1 at a cell (a wrong table row)
        let mut c2 = cc.clone();
        c2.lo[5] += 1;
        assert_eq!(run(c, &c2), (false, Err(DsFail::Final)), "{} L", i.name);
        let mut c2 = cc.clone();
        c2.hi[5] -= 1;
        assert_eq!(run(c, &c2), (false, Err(DsFail::Final)), "{} H", i.name);
        // w moved by 1 at a cell with OH = 0
        let x = (0..c.w.len()).find(|&x| c.oh[x] == 0).unwrap();
        let mut c3 = c.clone();
        c3.w[x] = add_mod(c3.w[x], 1);
        assert_eq!(run(&c3, &cc), (false, Err(DsFail::Final)), "{} w", i.name);
    }
}

fn parts<E: Ext>(
    sc: &FullScripted<E>,
    cols: &B1Cols,
    cc: &CastCols,
    mt_cast: Option<usize>,
) -> (Vec<[E; 4]>, Vec<[E; 4]>) {
    let rho = sc.proof.rho.clone();
    let b = ds_prove(&sc.pubs.b1, cols, &sc.lam, &mut fixed_rho(rho.clone()));
    let zero = [E::zero(); N_TERMS];
    let c = ds_prove_full(&sc.pubs, cols, cc, &zero, mt_cast, &mut fixed_rho(rho));
    (b.evals, c.evals)
}

fn b1_only_equals_full_with_cast_zeroed<E: Ext>() {
    for i in insts() {
        let (wit, cc) = setup(&i);
        let c = &wit.cols;
        let (p, lam) = (fpub::<E>(c, &cc, 41), lam_of::<E>(13));
        let rho = point::<E>(55, c.n_c + c.n_b);
        // the cast terms zeroed: every delta_t = 0 (the lambda_t terms leave the claim too)
        let mut z = p.clone();
        z.delta = vec![E::zero(); cc.n_trees()];
        let full = ds_prove_full(&z, c, &cc, &lam, None, &mut fixed_rho(rho.clone()));
        let only = ds_prove(&z.b1, c, &lam, &mut fixed_rho(rho.clone()));
        assert_eq!(full.claim, only.claim, "{}", i.name);
        assert_eq!(full.evals, only.evals, "{}: round messages", i.name);
        assert_eq!(full.rho, only.rho);
        assert_eq!(split_finals(&full.finals, cc.k).0, only.finals, "{}: B1 finals", i.name);
        // the 2 parts add round by round for any delta
        let full = ds_prove_full(&p, c, &cc, &lam, None, &mut fixed_rho(rho.clone()));
        let b = ds_prove(&p.b1, c, &lam, &mut fixed_rho(rho.clone()));
        let zero = [E::zero(); N_TERMS];
        let co = ds_prove_full(&p, c, &cc, &zero, None, &mut fixed_rho(rho));
        for j in 0..full.evals.len() {
            for x in 0..4 {
                assert_eq!(full.evals[j][x], b.evals[j][x].add(co.evals[j][x]), "{} round {j} x {x}", i.name);
            }
        }
    }
}

#[test]
fn b1_only_ds_equals_full_ds_with_cast_zeroed_k2() {
    b1_only_equals_full_with_cast_zeroed::<E2>();
}

#[test]
fn b1_only_ds_equals_full_ds_with_cast_zeroed_k3() {
    b1_only_equals_full_with_cast_zeroed::<E3>();
}

#[test]
fn full_ds_at_the_production_block_size() {
    // n_c = 7 (128 cells per block), 4 blocks
    let nc = 128usize;
    let bl: Vec<Vec<i128>> = (0..4i128)
        .map(|b| (0..nc as i128).map(|i| ((i * 7919 + b * 31) % 2001 - 1000) << (20 + 3 * b)).collect())
        .collect();
    let w = blocks(7, &bl);
    let wit = build(OCP, 7, &w).unwrap();
    let cc = cast_cols(OCP, &wit);
    let c = &wit.cols;
    let (p, lam) = (fpub::<E3>(c, &cc, 61), lam_of::<E3>(17));
    let a = ds_prove_full_naive(&p, c, &cc, &lam, None, None, &mut chal::<E3>(5));
    let b = ds_prove_full(&p, c, &cc, &lam, None, &mut chal::<E3>(5));
    assert_eq!(a, b);
    assert_eq!(verdict(&p, &lam, &b), Ok(()));
}

// ---------------------------------------------------------------------------
// The KAT text.

fn full_transcript<E: Ext>(
    out: &mut String,
    case: &str,
    label: &str,
    c: &B1Cols,
    cc: &CastCols,
    mt_cast: Option<usize>,
    base_note: &str,
) {
    let sc = run_full_scripted::<E>(label, c, cc, mt_cast);
    let _ = writeln!(out, "TRANSCRIPT {case} k={} label={label} field_id=0x{:08x}{base_note}", E::K, E::FIELD_ID);
    for (j, z) in sc.pubs.b1.zeta.iter().enumerate() {
        let _ = writeln!(out, "ZETA {case} {j} {}", eh(*z));
    }
    for (t, d) in sc.pubs.delta.iter().enumerate() {
        let _ = writeln!(out, "DELTA {case} {t} {}", eh(*d));
    }
    for (t, l) in sc.pubs.lam_t.iter().enumerate() {
        let _ = writeln!(out, "LAMBDA_T {case} {t} {}", eh(*l));
    }
    for (j, l) in sc.lam.iter().enumerate() {
        let _ = writeln!(out, "LAMBDA {case} {} {}", j + 1, eh(*l));
    }
    let _ = writeln!(out, "CLAIM {case} {}", eh(sc.proof.claim));
    let (pb, pc) = parts(&sc, c, cc, mt_cast);
    for (j, s) in sc.proof.evals.iter().enumerate() {
        let _ = writeln!(
            out,
            "ROUND {case} {j} s0={} s1={} s2={} s3={} rho={}",
            eh(s[0]),
            eh(s[1]),
            eh(s[2]),
            eh(s[3]),
            eh(sc.proof.rho[j])
        );
        let _ = writeln!(out, "PART_B1 {case} {j} {}", pb[j].iter().map(|e| eh(*e)).collect::<Vec<_>>().join(" "));
        let _ = writeln!(out, "PART_CAST {case} {j} {}", pc[j].iter().map(|e| eh(*e)).collect::<Vec<_>>().join(" "));
        for x in 0..4 {
            assert_eq!(s[x], pb[j][x].add(pc[j][x]));
        }
    }
    for (k, n) in atom_names(cc.k).iter().enumerate() {
        let _ = writeln!(out, "FINAL {case} {k} {n} {}", eh(sc.proof.finals[k]));
    }
    let _ = writeln!(out, "DIGEST {case} 0x{}", sc.digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let ok = verdict(&sc.pubs, &sc.lam, &sc.proof).is_ok();
    let _ = writeln!(out, "VERDICT {case} {}", if ok { "ACCEPT" } else { "REJECT CastFinal" });
}

fn cast_case_lines(out: &mut String, i: &Inst) {
    let (wit, cc) = setup(i);
    let n = i.name;
    let nc = 1usize << wit.cols.n_c;
    let _ = writeln!(out, "CAST {n} R={} limbs_per_leg={} trees={}", cc.r, cc.k, cc.n_trees());
    for b in 0..1usize << wit.cols.n_b {
        let r = b * nc..(b + 1) * nc;
        let j = |v: &[i64]| v[r.clone()].iter().map(|&x| sh(x as i128)).collect::<Vec<_>>().join(",");
        let _ = writeln!(out, "CAST_L {n} {b} {}", j(&cc.lo));
        let _ = writeln!(out, "CAST_H {n} {b} {}", j(&cc.hi));
        let _ = writeln!(out, "CAST_G1 {n} {b} {}", lh(&cc.g1[r.clone()]));
        let _ = writeln!(out, "CAST_G2 {n} {b} {}", lh(&cc.g2[r.clone()]));
        for (t, col) in cc.ell.iter().enumerate() {
            let kind = if t % cc.k + 1 == cc.k { "top" } else { "committed" };
            let _ = writeln!(out, "CAST_ELL {n} t={t} {kind} {b} {}", lh(&col[r.clone()]));
        }
    }
}

pub fn kat_text() -> String {
    let mut o = String::new();
    o.push_str(
        "# D1 KATs, the FULL mlp.h cast DS at statement version 4 (spec v1.4.4 1.6.4 C3 and 11.3 (e5), form B1, k = 2 and 3).\n\
# Written by cast_exact_ref::tests_mlph::kat_text; oracle: check_kat_mlph.py (Python big ints, own E2/E3, INT/ct_tables.py rows).\n\
# Cases, witness columns, the 11 B1 terms, integers, points, E2/E3 and the chain: as kat_b1_v1.txt (same lines CASE, W, CODE, IDX,\n\
#   FB, XSTAR, COL, RELATION). Cell x = block * 2^n_c + i; variable 0 = lowest index bit; the n_c cell variables come first.\n\
# The cast legs (1.6.3, non-saturable, 11.3 (c4)): L(x) = LO[I(x)], H(x) = HI[I(x)] of the table [F_lo, F] (rows 256 j + code);\n\
#   g1 = W - L, g2 = H - W; width R = F + 6; k = ceil(R / 24) limbs per leg: limb i < k-1 is a committed 24-bit column,\n\
#   the top limb is virtual: top = 2^(-24 (k-1)) (g - sum_(i<k-1) 2^(24 i) limb_i) (1.5.5). CAST_ELL lists ell_t, t = 0 .. 2k-1:\n\
#   t = leg k + limb (g1 limbs first, then g2); 'top' lines hold the integer top limb. R = 20, 44, 59 gives k = 1, 2, 3.\n\
# DS (1.6.4 C3 and 11.3 (e5)), 1 lambda for both parts:\n\
#   G(x) = eq(zeta,x) [ sum_t delta_t ell_t(x) + l1 OH (OH-1) ] + eq(zeta_hi,x_hi) [ ... B1 terms of kat_b1_v1.txt ... ] + c [ ... ]\n\
#   claim = sum_t delta_t lambda_t + l8 + l9 2^F + l10 + l11 2^F_lo, lambda_t = ell_t~(zeta) (LAMBDA_T: the value the verifier\n\
#   derives from the range trees, 1.6.4 C2; here the honest MLE). Degree 3, round form (b): the prover sends s(0), s(2), s(3).\n\
#   Each round message is the sum of 2 parts: PART_B1 j (the 11 B1 terms, = the DS of kat_b1_v1.txt at the same zeta, lambda and\n\
#   rho) and PART_CAST j (the cast terms): s = PART_B1 + PART_CAST, 4 values s(0..3) each.\n\
#   B1-only DS = full DS with every delta_t = 0 (the cast terms and their lambda_t leave the claim): then every round message and\n\
#   every B1 final equal the B1 DS at the same zeta, lambda and rho. Only a fixed rho makes this a message equality (the chain\n\
#   squeezes differ), see the ZEROCAST lines.\n\
#   FINAL order (spec 1.6.4 atom table; OH before w by the lead ruling of 9 Nov, v1.4.5 erratum item 6): OH, w, L, H,\n\
#   g1 committed limbs, g2 committed limbs, sig, v, t, l0, l1, l2, P_hi, P_lo. OH, w, L, H and the limbs are MLEs at rho;\n\
#   the 8 block columns are MLEs at rho_hi = rho[n_c..]. The top limbs are not final atoms: the verifier derives them.\n\
#   Final check: [B1 summand at (eq(zeta, rho), eq(zeta_hi, rho_hi), FINAL)] + eq(zeta, rho) sum_t delta_t ell_t(FINAL) = the\n\
#   value after the last round.\n\
# Transcript: D1 fs.rs Chain init(label, policy 0, field_id, 32 zero bytes); ZETA = n_h squeezes under tag d1/zeta (test only);\n\
#   DELTA = 2k squeezes under cast/batch (g1 limbs then g2 limbs); LAMBDA = 11 squeezes under cast/hb1; per round absorb\n\
#   sc/round of the 3 sent E values (K u64 LE each), squeeze sc/ch; then absorb sc/finals of ALL FINAL values in order.\n\
#   DIGEST = chain state after that. cast/params and cast/claim are not absorbed here: a harness that absorbs them draws other\n\
#   values; use the explicit ZETA, DELTA, LAMBDA and RHO then.\n\
# BADC t: the honest columns with the prover's polynomial of cast term t (ell_t) moved by +1; BADB i: the B1 BAD i columns of\n\
#   kat_b1_v1.txt (TIES) inside the full DS. All REJECT CastFinal; the round-0 sum already fails.\n",
    );
    for i in [lowf(), ties(), edges()] {
        let (wit, cc) = setup(&i);
        case_lines(&mut o, &i);
        cast_case_lines(&mut o, &i);
        let c = &wit.cols;
        full_transcript::<E3>(&mut o, i.name, &format!("d1-mlph-kat/{}/k3", i.name), c, &cc, None, "");
        if i.name == "TIES" {
            full_transcript::<E2>(&mut o, "TIES_K2", "d1-mlph-kat/TIES/k2", c, &cc, None, "");
        }
        // the zero-cast equality at a fixed rho
        let p = fpub::<E3>(c, &cc, 71);
        let lam = lam_of::<E3>(19);
        let rho = point::<E3>(73, c.n_c + c.n_b);
        let mut z = p.clone();
        z.delta = vec![E3::ZERO; cc.n_trees()];
        let full = ds_prove_full(&z, c, &cc, &lam, None, &mut fixed_rho(rho.clone()));
        let only = ds_prove(&z.b1, c, &lam, &mut fixed_rho(rho.clone()));
        let eq = full.evals == only.evals && split_finals(&full.finals, cc.k).0 == only.finals;
        assert!(eq);
        let _ = writeln!(
            o,
            "ZEROCAST {} zeta={} lambda={} rho={} equal={eq}",
            i.name,
            z.b1.zeta.iter().map(|e| eh(*e)).collect::<Vec<_>>().join(","),
            lam.iter().map(|e| eh(*e)).collect::<Vec<_>>().join(","),
            rho.iter().map(|e| eh(*e)).collect::<Vec<_>>().join(",")
        );
        for (j, s) in only.evals.iter().enumerate() {
            let _ = writeln!(o, "ZEROCAST_ROUND {} {j} {}", i.name, s.iter().map(|e| eh(*e)).collect::<Vec<_>>().join(" "));
        }
    }
    let (wit, cc) = setup(&ties());
    for t in 0..cc.n_trees() {
        full_transcript::<E3>(
            &mut o,
            &format!("BADC{}", t + 1),
            &format!("d1-mlph-kat/BADC{}/k3", t + 1),
            &wit.cols,
            &cc,
            Some(t),
            &format!(" base=TIES mut=cast_term:{t}"),
        );
    }
    let h = &wit.cols;
    for (i, (desc, _, c)) in bad_cases().into_iter().enumerate() {
        let _ = writeln!(o, "BAD {} base=TIES desc=\"{desc}\"", i + 1);
        for (name, a, b) in [
            ("OH", &h.oh, &c.oh),
            ("SIG", &h.sig, &c.sig),
            ("V", &h.v, &c.v),
            ("L0", &h.l0, &c.l0),
            ("L1", &h.l1, &c.l1),
            ("L2", &h.l2, &c.l2),
            ("PHI", &h.p_hi, &c.p_hi),
            ("PLO", &h.p_lo, &c.p_lo),
        ] {
            for k in 0..a.len() {
                if a[k] != b[k] {
                    let _ = writeln!(o, "BAD_DELTA {} {name} {k} 0x{:x}", i + 1, b[k]);
                }
            }
        }
        if (c.f, c.f_lo) != (h.f, h.f_lo) {
            let _ = writeln!(o, "BAD_DELTA {} PUBLIC F={} F_lo={}", i + 1, c.f, c.f_lo);
        }
        full_transcript::<E3>(
            &mut o,
            &format!("BADB{}", i + 1),
            &format!("d1-mlph-kat/BADB{}/k3", i + 1),
            &c,
            &cc,
            None,
            &format!(" base=TIES b1_bad={}", i + 1),
        );
    }
    o
}

const KAT_MLPH_HASH: &str = "601d9f6abdce03c005999176c72b9a1bfd0768714715d966a2cfca3086f98f3f";

#[test]
fn kat_file_mlph() {
    let k = kat_text();
    if let Ok(path) = std::env::var("D1_KAT_MLPH_OUT") {
        std::fs::write(path, &k).unwrap();
        return;
    }
    let h = blake3::hash(k.as_bytes()).to_hex().to_string();
    eprintln!("KAT mlph text BLAKE3: {h} ({} lines)", k.lines().count());
    assert_eq!(h, KAT_MLPH_HASH);
}

#[test]
fn kat_verdicts() {
    let k = kat_text();
    let v: Vec<&str> = k.lines().filter(|l| l.starts_with("VERDICT ")).collect();
    for l in &v {
        let want = if l.starts_with("VERDICT BAD") { "REJECT CastFinal" } else { "ACCEPT" };
        assert!(l.ends_with(want), "{l}");
    }
    assert_eq!(v.iter().filter(|l| l.starts_with("VERDICT BADC")).count(), 4);
    assert_eq!(v.iter().filter(|l| l.starts_with("VERDICT BADB")).count(), 11);
    assert_eq!(v.iter().filter(|l| l.ends_with("ACCEPT")).count(), 4);
}
