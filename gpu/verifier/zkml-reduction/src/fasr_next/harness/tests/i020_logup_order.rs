//! I-020 (2611.29188): LogUp multiplicity-after-challenge forgery tests at
//! GF(p^3) (`Gl3`). Verifies that `M_R` (O-4 range LogUp) and `Y` /
//! `Y_lo,Y_hi` (LS-1 cast and exp LogUp) are committed BEFORE their lookup
//! challenges are drawn, with failing positive controls where deferred
//! commitment lets an out-of-range non-member or forged claim pass.

use super::*;
use ark_ff::{Field, Zero};
use crate::fasr_next::cast_exact::{LayerStmt, LayerV, Unit, c2p_main_frame_id};
use crate::fasr_next::mlph::MlpH;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::fs::FsChain;
use crate::fasr_next::harness::exp_tests::exp_claims;
use crate::fasr_next::site::{Site, clear_reject, last_reject, mutate, set_late_x1, set_late_x3};
use zkml_verifier::fasr_next::{GRID_OCP448, TIE_EVEN, TYPE_FP8, ZERO_Z1};

/// RAII guard that resets thread-local late-X1/X3 flags on drop or panic.
struct LateGuard;
impl Drop for LateGuard {
    fn drop(&mut self) {
        set_late_x1(false);
        set_late_x3(false);
    }
}

/// Solve `A * x = rhs` for 3x3 matrix `A` over base field `B` (Goldilocks).
/// Returns `None` if `A` is singular.
fn solve_3x3_fp(cols: [[B; 3]; 3], rhs: [B; 3]) -> Option<[B; 3]> {
    let mut m = [[B::zero(); 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = cols[c][r];
        }
        m[r][3] = rhs[r];
    }
    for col in 0..3 {
        let piv = (col..3).find(|&r| m[r][col] != B::zero())?;
        m.swap(col, piv);
        let inv = m[col][col].inverse()?;
        for k in col..4 {
            m[col][k] *= inv;
        }
        for r in 0..3 {
            if r == col || m[r][col] == B::zero() {
                continue;
            }
            let f = m[r][col];
            for k in col..4 {
                let v = m[col][k];
                m[r][k] -= f * v;
            }
        }
    }
    Some([m[0][3], m[1][3], m[2][3]])
}

fn gl3_coords(x: Gl3) -> [B; 3] {
    let c = x.coords();
    [c[0], c[1], c[2]]
}

fn ocp_fp8q(f: u32, saturable: u8) -> CastQuantizer {
    CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_OCP448,
        tie: TIE_EVEN,
        zero: ZERO_Z1,
        f,
        saturable,
    }
}

/// Companion option-(c) `mlp.h` instance required by STMT_V3 (OCP E4M3).
fn v3_mlph() -> (CastInst, CastWitness) {
    let m = MlpH::new(20, 8, 2, vec![12; 4]).expect("valid v3 MlpH");
    let h_an = m.h_an;
    let ci = CastInst::mlp_h_v3(0, NV, h_an, m);
    let mh = ci.mlph.as_ref().unwrap();
    let n = 1usize << ci.n();
    let c0 = code(&mh.subs[0], 0).expect("code for 0");
    let codes = (0..n).map(|x| mh.index(x, c0)).collect();
    let w = CastWitness {
        w: vec![B::zero(); n],
        codes,
        leg_codes: None,
    };
    (ci, w)
}

fn v3_layer(mut casts: Vec<CastInst>, mh: CastInst) -> LayerStmt {
    casts.push(mh);
    LayerStmt {
        layer: 3,
        rt: rt_t(),
        policy: 0,
        casts,
        reqs: Vec::new(),
        exp: None,
        c2p: false,
        version: 3,
    }
}

/// Find 3 distinct range-table indices whose inverse denominators form a
/// nonsingular 3x3 F_p-basis of `Gl3`, and solve for pure base-field deltas.
fn solve_base_field_mr_deltas(tab_q: &[Gl3], gap: Gl3) -> ([usize; 3], [B; 3]) {
    let rhs = gl3_coords(gap);
    for j0 in 0..tab_q.len().min(32) {
        let u0 = gl3_coords(tab_q[j0].inverse().expect("q0 != 0"));
        for j1 in (j0 + 1)..tab_q.len().min(32) {
            let u1 = gl3_coords(tab_q[j1].inverse().expect("q1 != 0"));
            for j2 in (j1 + 1)..tab_q.len().min(32) {
                let u2 = gl3_coords(tab_q[j2].inverse().expect("q2 != 0"));
                if let Some(dm) = solve_3x3_fp([u0, u1, u2], rhs) {
                    return ([j0, j1, j2], dm);
                }
            }
        }
    }
    panic!("I-020: no nonsingular 3-row F_p basis found in range table");
}

/// Build a forged `Gl3` proof with an out-of-range non-member limb, solving
/// pure base-field `M_R'` deltas AFTER `rg/mu` and `rg/gamma` are drawn and
/// optionally re-committing `M_R'` into `oracle`.
#[allow(clippy::too_many_arguments)]
fn build_late_mr_forgery(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<Gl3>],
    rclaims: &[CastClaim<Gl3>],
    eclaims: &[CastClaim<Gl3>],
    skip_p2: &[u32],
    commit_forged_mr_in_oracle: bool,
) -> (Phase1, LayerProof<Gl3>, [u8; 32]) {
    let mut ph = phase1_x(st, wits, rws, ew);
    let mut pch = chain_for(Gl3::FIELD_ID, st.policy);
    absorb_p2_skip(st, &ph, skip_p2, &mut pch);

    // Phase A: draw rg/mu and rg/gamma and prove prologue range witness trees.
    let mut lp = LayerP::<Gl3>::begin(st, &mut ph, wits, rws, ew, Cheat::default(), &mut pch);
    let mu = lp.mu[0];
    let gam_r = lp.gam_r[0];

    // Compute exact witness sum from prologue roots.
    let pro_t = st.prologue_trees(1);
    let mut wsum = Gl3::zero();
    for ((_, trees), b) in pro_t.iter().zip(&lp.prologue) {
        for (t, r) in trees.iter().zip(&b.roots) {
            if t.is_range_wit(0) {
                wsum += r[0] * r[1].inverse().expect("wit denom != 0");
            }
        }
    }
    let widths = st.widths();
    let entries = range::table_entries(st.rt, &widths);
    let tab_q: Vec<Gl3> = entries
        .iter()
        .map(|&(v, b)| gam_r - (Gl3::from_base(B::from(v)) + mu * embed::<Gl3>(b as i128)))
        .collect();
    let tsum = lp
        .ph
        .mr
        .iter()
        .zip(&tab_q)
        .fold(Gl3::zero(), |a, (&m, &q)| {
            a + Gl3::from_base(B::from(m)) * q.inverse().expect("tab denom != 0")
        });
    let gap = wsum - tsum;
    assert_ne!(gap, Gl3::zero(), "non-member limb must create nonzero LogUp gap");

    // Solve 3x3 F_p linear system for pure base-field multiplicity deltas.
    let (idx, dm) = solve_base_field_mr_deltas(&tab_q, gap);
    for t in 0..3 {
        let cur = B::from(lp.ph.mr[idx[t]]);
        lp.ph.mr[idx[t]] = canon(cur + dm[t]);
    }
    // Check exact cancellation in Gl3 using pure base-field multiplicities.
    let tsum_forged = lp
        .ph
        .mr
        .iter()
        .zip(&tab_q)
        .fold(Gl3::zero(), |a, (&m, &q)| {
            a + Gl3::from_base(B::from(m)) * q.inverse().expect("tab denom != 0")
        });
    assert_eq!(tsum_forged, wsum, "I-020: base-field M_R' must cancel gap in Gl3");

    if commit_forged_mr_in_oracle {
        let mrb: Vec<B> = lp.ph.mr.iter().map(|&m| B::from(m)).collect();
        lp.ph.oracle.commit_one(CommitId::Mr, mrb, st.rt as usize + 1);
    }

    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                lp.cast(i, &claims[i], &mut pch);
            }
            Unit::Req(h) => {
                lp.req(h, &rclaims[h], &mut pch);
            }
            Unit::Exp(h) => {
                let mut noop = |_: usize, _: &EvalClaim<Gl3>, _: &mut dyn FsChain| {};
                lp.exp_head(h, &eclaims[h], &mut pch, &mut noop);
            }
        }
    }
    let proof = lp.finish(&mut pch);
    let dig = pch.digest();
    (ph, proof, dig)
}

#[allow(clippy::too_many_arguments)]
fn verify_gl3_layer(
    st: &LayerStmt,
    ph: &Phase1,
    claims: &[CastClaim<Gl3>],
    rclaims: &[CastClaim<Gl3>],
    eclaims: &[CastClaim<Gl3>],
    proof: &LayerProof<Gl3>,
    use_p2_guard: bool,
    skip_p2: &[u32],
) -> Result<[u8; 32], Option<Site>> {
    let mut vch = chain_for(Gl3::FIELD_ID, st.policy);
    let mut oracle = ph.oracle.clone();
    clear_reject();
    let res = (|| {
        let mut lv = if use_p2_guard {
            let lp2 = LayerV::<Gl3, _>::p2(st, &mut vch, &mut |g| absorb_p2_skip(st, ph, skip_p2, g))?;
            lp2.begin(proof)?
        } else {
            absorb_p2_skip(st, ph, skip_p2, &mut vch);
            LayerV::<Gl3, _>::begin(st, proof, &mut vch)?
        };
        for u in st.units() {
            match u {
                Unit::Cast(i) => {
                    lv.cast(i, &claims[i], &mut oracle)?;
                }
                Unit::Req(h) => {
                    lv.req(h, &rclaims[h], &mut oracle)?;
                }
                Unit::Exp(h) => {
                    let mut noop = |_: usize, _: &EvalClaim<Gl3>, _: &mut dyn FsChain| Some(());
                    lv.exp_head(h, &eclaims[h], &mut oracle, &mut noop)?;
                }
            }
        }
        lv.finish(&mut oracle)?;
        Some(())
    })();
    match res {
        Some(()) => Ok(vch.digest()),
        None => Err(last_reject()),
    }
}

/// I-020 (O-4 range LogUp): forging a non-member limb via a pure base-field
/// `M_R'` chosen after `rg/gamma` is refused under honest P2 (`Site::MrOpen`)
/// and refused if `M_R` is deferred (`Site::TranscriptOrder`), while a control
/// bypassing P2 order ACCEPTS the non-member with `RangeIdentity`+`MrOpen` on.
#[test]
fn i020_range_logup_base_field_mult_after_challenge_forgery_with_control() {
    // Arm 1: STMT_V3 OCP E4M3 (c2p = false), omit ONLY CommitId::Mr from P2.
    let b = inst(cast_kind::NORMED, 0, ocp_fp8q(22, 0), WMODE_COMMITTED);
    let (mh, mhw) = v3_mlph();
    let st_v3 = v3_layer(vec![b.clone()], mh);
    let target_code = 0x20usize;
    let w_nonmember = (b.table.rows[target_code].hi as i128) + 1;
    assert_ne!(code(&b.table, w_nonmember), Some(target_code));
    let wits_v3 = vec![wit(&b, &[w_nonmember], &[(0, target_code)]), mhw];
    let cl_v3 = claims_for::<Gl3>(&st_v3, &wits_v3);
    let mr_id_v3 = commit_ids(&st_v3)
        .unwrap()
        .into_iter()
        .find(|x| x.0 == CommitId::Mr)
        .expect("Mr frame id")
        .1;

    // Arm 2: C2' full layer (c2p = true), omit C2P_MAIN(l) carrying M_R.
    let mut f = super::c2p::full_layer();
    f.st.layer = 0;
    f.st.c2p = true;
    let c0 = &f.st.casts[0];
    let w_nm_c2p = (c0.table.rows[target_code].hi as i128) + 1;
    assert_ne!(code(&c0.table, w_nm_c2p), Some(target_code));
    let mut wits_c2p = f.wits.clone();
    wits_c2p[0] = wit(c0, &[w_nm_c2p], &[(0, target_code)]);
    let ex = f.st.exp.as_ref().expect("full_layer has exp");
    let cl_c2p = claims_for::<Gl3>(&f.st, &wits_c2p);
    let rcl_c2p = req_claims_for::<Gl3>(&f.st, &f.rws);
    let ecl_c2p = exp_claims::<Gl3>(ex, &f.ew);
    let main_id_c2p = c2p_main_frame_id(f.st.layer).expect("C2' main id");

    let configs: [(&str, &LayerStmt, &[CastWitness], &[ReqWitness], Option<&ExpWitness>, &[CastClaim<Gl3>], &[CastClaim<Gl3>], &[CastClaim<Gl3>], u32); 2] = [
        ("v3_ocp_mr", &st_v3, &wits_v3, &[], None, &cl_v3, &[], &[], mr_id_v3),
        ("c2p_main_mr", &f.st, &wits_c2p, &f.rws, Some(&f.ew), &cl_c2p, &rcl_c2p, &ecl_c2p, main_id_c2p),
    ];

    let mut arms = 0usize;
    for (name, st, wits, rws, ew, cl, rcl, ecl, skip_id) in configs {
        // Baseline: without late M_R', non-member fails RangeIdentity.
        let mut ph0 = phase1_x(st, wits, rws, ew);
        let mut pch0 = chain_for(Gl3::FIELD_ID, st.policy);
        absorb_p2(st, &ph0, &mut pch0);
        let mut nohook = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| {};
        let pr0 = prove_layer_hooked(
            st, &mut ph0, wits, rws, ew, cl, rcl, ecl, Cheat::default(), &mut pch0, &mut nohook,
        );
        assert_eq!(
            verify_gl3_layer(st, &ph0, cl, rcl, ecl, &pr0, true, &[]).err(),
            Some(Some(Site::RangeIdentity)),
            "{name}: baseline non-member must fail RangeIdentity"
        );

        // Arm A: honest P2 root before rg/gamma, forged base-field M_R' in FT.
        // RangeIdentity PASSES; verifier refuses at Site::MrOpen.
        let (ph_a, pr_a, _) = build_late_mr_forgery(st, wits, rws, ew, cl, rcl, ecl, &[], false);
        assert_eq!(
            verify_gl3_layer(st, &ph_a, cl, rcl, ecl, &pr_a, true, &[]).err(),
            Some(Some(Site::MrOpen)),
            "{name}: Arm A must fail at Site::MrOpen"
        );
        {
            let _g = mutate(Site::MrOpen);
            assert!(
                verify_gl3_layer(st, &ph_a, cl, rcl, ecl, &pr_a, true, &[]).is_ok(),
                "{name}: Arm A control (MrOpen off) must accept forged non-member"
            );
        }

        // Arm B: omit M_R/main root from P2, commit forged base-field M_R'
        // after rg/gamma so BOTH RangeIdentity and MrOpen pass.
        let (ph_b, pr_b, dig_b) =
            build_late_mr_forgery(st, wits, rws, ew, cl, rcl, ecl, &[skip_id], true);

        // Real verifier (LayerV::p2 OrderGuard) refuses at TranscriptOrder.
        assert_eq!(
            verify_gl3_layer(st, &ph_b, cl, rcl, ecl, &pr_b, true, &[skip_id]).err(),
            Some(Some(Site::TranscriptOrder)),
            "{name}: deferred M_R commitment must fail Site::TranscriptOrder"
        );

        // Positive control: bypass P2 OrderGuard with ALL verifier checks on
        // (RangeIdentity + MrOpen both active) -> non-member ACCEPTS!
        let ctl_dig = verify_gl3_layer(st, &ph_b, cl, rcl, ecl, &pr_b, false, &[skip_id])
            .expect("CONTROL: deferred base-field M_R' must pass RangeIdentity+MrOpen");
        assert_eq!(ctl_dig, dig_b, "{name}: CONTROL transcripts match");
        arms += 1;
    }
    assert_eq!(arms, 2);
    println!("I020_RANGE_MR_PASS arms={arms} p2_guard=TranscriptOrder mr_open=MrOpen control=ACCEPTED");
}

/// I-020 (LS-1 cast Y sites): post-challenge `ls/batch` forgery on cast `Y`
/// multiplicities is refused in spec order and by `OrderGuard` under late-X1,
/// with failing positive control + base-field 3-row cubic identity check.
#[test]
fn i020_ls1_cast_y_after_challenge_forgery_with_control() {
    // Config 1: STMT_V3 OCP E4M3 (sat N1_WIDE, nonsat NORMED, BF16 X3).
    let a = inst(cast_kind::N1_WIDE, 0, ocp_fp8q(22, 1), WMODE_COMMITTED);
    let b = inst(cast_kind::NORMED, 0, ocp_fp8q(22, 0), WMODE_COMMITTED);
    let c = inst(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL);
    let (mh, mhw) = v3_mlph();
    let st_v3 = v3_layer(vec![a.clone(), b.clone(), c.clone()], mh);
    let wits_v3 = vec![
        wit(&a, &[5, -9, 1 << 30], &[]),
        wit(&b, &[126_976, -1], &[]),
        wit(&c, &[257, -256], &[]),
        mhw,
    ];
    assert_eq!(run_g::<Gl3>(&st_v3, &wits_v3, Cheat::default(), None), Ok(()));

    let mut cases = 0usize;
    for cast_idx in 0..3 {
        let ch_ls1 = Cheat {
            ls1: Some((cast_idx, 13)),
            ..Cheat::default()
        };
        assert_eq!(
            run_g::<Gl3>(&st_v3, &wits_v3, ch_ls1, None),
            Err(Some(Site::ScRoundSum)),
            "v3 cast={cast_idx}: spec order must refuse post-beta Y"
        );

        // Late-X1: OrderGuard catches LS_ROOT after LS_BATCH.
        let _lg = LateGuard;
        set_late_x1(true);
        assert_eq!(
            run_g::<Gl3>(&st_v3, &wits_v3, ch_ls1, None),
            Err(Some(Site::TranscriptOrder)),
            "v3 cast={cast_idx}: OrderGuard must refuse late Y root"
        );

        let _mg = mutate(Site::TranscriptOrder);
        assert_eq!(
            run_g::<Gl3>(&st_v3, &wits_v3, ch_ls1, None),
            Ok(()),
            "v3 cast={cast_idx}: CONTROL late Y without OrderGuard must accept"
        );
        drop(_mg);
        drop(_lg);
        cases += 1;
    }

    // Config 2: C2' full layer (c2p = true) at Gl3.
    let mut f = super::c2p::full_layer();
    f.st.layer = 0;
    f.st.c2p = true;
    let ex = f.st.exp.as_ref().expect("full_layer has exp");
    let rcl = req_claims_for::<Gl3>(&f.st, &f.rws);
    let ecl = exp_claims::<Gl3>(ex, &f.ew);
    let run_c2p = |cheat: Cheat| -> Result<(), Option<Site>> {
        let mut cl = claims_for::<Gl3>(&f.st, &f.wits);
        if let Some((i, d)) = cheat.ls1 {
            let inv = Gl3::from_base(B::from(1u64 << f.st.casts[i].p.q.f))
                .inverse()
                .unwrap();
            cl[i].y += Gl3::from(d) * inv;
        }
        let mut ph = phase1_x(&f.st, &f.wits, &f.rws, Some(&f.ew));
        let mut pch = chain_for(Gl3::FIELD_ID, f.st.policy);
        absorb_p2(&f.st, &ph, &mut pch);
        let mut nohook = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| {};
        let pr = prove_layer_hooked(
            &f.st, &mut ph, &f.wits, &f.rws, Some(&f.ew), &cl, &rcl, &ecl, cheat, &mut pch, &mut nohook,
        );
        verify_gl3_layer(&f.st, &ph, &cl, &rcl, &ecl, &pr, true, &[]).map(|_| ())
    };
    assert_eq!(run_c2p(Cheat::default()), Ok(()));
    let ch_c2p = Cheat {
        ls1: Some((0, 13)),
        ..Cheat::default()
    };
    assert_eq!(run_c2p(ch_c2p), Err(Some(Site::ScRoundSum)));
    {
        let _lg = LateGuard;
        set_late_x1(true);
        assert_eq!(run_c2p(ch_c2p), Err(Some(Site::TranscriptOrder)));
        let _mg = mutate(Site::TranscriptOrder);
        assert_eq!(run_c2p(ch_c2p), Ok(()));
    }
    cases += 1;

    // Algebraic check: over Gl3, a non-member code c* = 300 >= 256 is forged
    // with 3 pure base-field multiplicity deltas once gamma_ls is known.
    let gam_ls = Gl3::from_coords(&[B::from(17u64), B::from(41u64), B::from(97u64)]).unwrap();
    let non_member_term = (gam_ls - Gl3::from_base(B::from(300u64))).inverse().unwrap();
    let tab_q: Vec<Gl3> = (0u64..256)
        .map(|j| gam_ls - Gl3::from_base(B::from(j)))
        .collect();
    let (idx, dm) = solve_base_field_mr_deltas(&tab_q, non_member_term);
    let lhs = (0..3).fold(Gl3::zero(), |acc, t| {
        acc + Gl3::from_base(dm[t]) * tab_q[idx[t]].inverse().unwrap()
    });
    assert_eq!(lhs, non_member_term, "I-020: 3-row F_p Y delta cancels non-member code");
    assert_eq!(cases, 4);
    println!("I020_LS1_CAST_Y_PASS cases={cases} cubic_fp_nonmember=SOLVED");
}

/// I-020 (LS-1 exp Y_lo/Y_hi): drawing `ls/gamma` before absorbing the exp
/// pre-combined Y root is refused in spec order and by `OrderGuard`, while the
/// positive control with late-X3 and disabled `TranscriptOrder` accepts.
#[test]
fn i020_ls1_exp_y_after_challenge_forgery_with_control() {
    let mut f = super::c2p::full_layer();
    f.st.layer = 0;
    f.st.c2p = true;
    let ex = f.st.exp.as_ref().expect("full_layer has exp");
    let cl = claims_for::<Gl3>(&f.st, &f.wits);
    let rcl = req_claims_for::<Gl3>(&f.st, &f.rws);
    let ecl = exp_claims::<Gl3>(ex, &f.ew);

    let run_exp = |cheat: Cheat| -> Result<(), Option<Site>> {
        let mut ph = phase1_x(&f.st, &f.wits, &f.rws, Some(&f.ew));
        let mut pch = chain_for(Gl3::FIELD_ID, f.st.policy);
        absorb_p2(&f.st, &ph, &mut pch);
        let mut nohook = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| {};
        let proof = prove_layer_hooked(
            &f.st, &mut ph, &f.wits, &f.rws, Some(&f.ew), &cl, &rcl, &ecl, cheat, &mut pch, &mut nohook,
        );
        verify_gl3_layer(&f.st, &ph, &cl, &rcl, &ecl, &proof, true, &[]).map(|_| ())
    };

    assert_eq!(run_exp(Cheat::default()), Ok(()), "honest exp layer accepts at Gl3");

    let ch_exp = Cheat {
        exp_order: ExpOrder::GammaBeforeY,
        ..Cheat::default()
    };
    assert!(
        matches!(run_exp(ch_exp), Err(Some(_))),
        "spec order must refuse GammaBeforeY"
    );

    let _lg = LateGuard;
    set_late_x3(true);
    assert_eq!(
        run_exp(ch_exp),
        Err(Some(Site::TranscriptOrder)),
        "OrderGuard must refuse late X3 exp Y root after ls/gamma"
    );

    let _mg = mutate(Site::TranscriptOrder);
    assert_eq!(
        run_exp(ch_exp),
        Ok(()),
        "CONTROL: late X3 without OrderGuard must accept GammaBeforeY"
    );
    println!("I020_LS1_EXP_Y_PASS order_guard=TranscriptOrder control=ACCEPTED");
}
