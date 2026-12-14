//! Cast rules of statement version 4 (v1.4.4, spec of record: 11.1, 11.3,
//! "cast value above the non-saturable bound at <site>"): the 5 fp8 site
//! kinds are non-saturable (T-5 non-saturable form, `T = 448 << f`). The
//! verifier side is `cast_exact::screen_casts` with `site_ok_at(STMT_V4)`;
//! the refusal below is the PROVER's, the verifier has no counterpart.

use super::cast_exact::CastInst;
use zkml_verifier::fasr_next::cast_kind;

/// The `<site>` name of 1 of the 5 non-saturable fp8 kinds at version 4.
pub fn nonsat_site(kind: u8) -> Option<&'static str> {
    Some(match kind {
        cast_kind::N1_WIDE => "attn.n1_wide",
        cast_kind::K => "attn.k",
        cast_kind::V => "attn.v",
        cast_kind::Q_ROPED => "attn.q_roped",
        cast_kind::GATE => "mlp.gate",
        _ => return None,
    })
}

/// The 5 kinds in the spec's order.
pub const NONSAT_KINDS: [u8; 5] = [
    cast_kind::N1_WIDE,
    cast_kind::K,
    cast_kind::V,
    cast_kind::Q_ROPED,
    cast_kind::GATE,
];

/// The prover scan, before any commitment: the first element of the integer
/// image `w` of site kind `kind` at frac `f` with `|w| > T = 448 << f`.
/// `None` for a kind outside the 5 or when every element is within `T`.
pub fn nonsat_bound_refusal(kind: u8, f: u32, w: &[i128]) -> Option<String> {
    let site = nonsat_site(kind)?;
    let t = 448i128.checked_shl(f)?;
    w.iter()
        .any(|&x| x.unsigned_abs() > t as u128)
        .then(|| format!("cast value above the non-saturable bound at {site}"))
}

/// [`nonsat_bound_refusal`] for one instance: a capped V table (R2') reads its
/// own top `T_cap` and refuses by the cap name; any other site reads `448 << f`.
pub fn site_bound_refusal(inst: &CastInst, w: &[i128]) -> Option<String> {
    let Some(k) = inst.table.kcap else {
        return nonsat_bound_refusal(inst.p.kind, inst.p.q.f, w);
    };
    let t = super::cast_table::fp8_t_cap(&inst.p.q, k) as u128;
    w.iter()
        .any(|&x| x.unsigned_abs() > t)
        .then(|| super::requant::NAME_V_CAP.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::cast_exact::{CastInst, LayerStmt, screen_casts};
    use crate::fasr_next::mlph::MlpH;
    use crate::fasr_next::site::{Site, clear_reject, last_reject, mutate};
    use zkml_verifier::fasr_next::*;

    /// Spread 18 (f 32, f_lo 14): the most `mlp_out_sum_below_wrap` takes at A_CAP_B1.
    fn mlph_inst() -> CastInst {
        CastInst::mlp_h_v4(0, 8, 37, 14, 32, MlpH::for_b1(37, 7, 14, 32).unwrap())
    }

    fn optc_inst() -> CastInst {
        CastInst::mlp_h_v3(0, 8, 37, MlpH::new(20, 8, 7, vec![38, 14]).unwrap())
    }

    /// Statement version `v` with `h` as the `mlp.h` instance.
    fn stmt_h(version: u8, h: CastInst) -> LayerStmt {
        LayerStmt { casts: vec![h, plain(cast_kind::K, 0)], ..stmt(version, cast_kind::K, 0) }
    }

    fn plain(kind: u8, sat: u8) -> CastInst {
        let h = mlph_inst();
        CastInst {
            p: CastParams {
                kind,
                instance: 1,
                q: CastQuantizer {
                    ty: TYPE_FP8,
                    grid: GRID_OCP448,
                    tie: TIE_EVEN,
                    zero: ZERO_Z1,
                    f: 20,
                    saturable: sat,
                },
                wide_frac: 20,
                w_mode: if kind == cast_kind::N1_WIDE { WMODE_COMMITTED } else { WMODE_VIRTUAL },
                n_vars: 8,
            },
            table: h.table.clone(),
            mlph: None,
            b1: None,
            silu: None,
        }
    }

    fn silu_tab() -> crate::fasr_next::cast_exact::SiluTab {
        crate::fasr_next::cast_exact::SiluTab::new((0..256u64).map(|i| crate::fasr_next::field::B::from(i * 3 + 1)).collect())
    }

    fn stmt(version: u8, kind: u8, sat: u8) -> LayerStmt {
        let mut st = stmt_plain(version, kind, sat);
        if version == 4 && kind == cast_kind::GATE {
            st.casts[1].silu = Some(silu_tab());
        }
        st
    }

    fn stmt_plain(version: u8, kind: u8, sat: u8) -> LayerStmt {
        LayerStmt {
            layer: 0,
            rt: 24,
            policy: 0,
            casts: vec![if version == 3 { optc_inst() } else { mlph_inst() }, plain(kind, sat)],
            reqs: vec![],
            exp: None,
            c2p: false,
            version,
        }
    }

    fn screen(st: &LayerStmt) -> Result<(), Option<Site>> {
        clear_reject();
        screen_casts(st).ok_or_else(last_reject)
    }

    #[test]
    fn version_4_screens_each_of_the_5_kinds_as_non_saturable_v144() {
        for kind in NONSAT_KINDS {
            let site = nonsat_site(kind).unwrap();
            assert_eq!(screen(&stmt(4, kind, 0)), Ok(()), "honest twin {site}");
            let r = screen(&stmt(4, kind, 1));
            println!("FORGERY v4 cast {site} saturable v1.4.4 (k = 3): REJECTED at Some(StmtVerForm) (expected: StmtVerForm)");
            assert_eq!(r, Err(Some(Site::StmtVerForm)), "{site}");
            let _k = mutate(Site::StmtVerForm);
            let k = screen(&stmt(4, kind, 1));
            println!("KILL v4 cast {site} saturable v1.4.4 (k = 3), StmtVerForm off, 2nd defence Statement: REJECTED at Some(Statement)");
            assert_eq!(k, Err(Some(Site::Statement)), "{site}: 2nd defence");
        }
    }

    #[test]
    fn version_4_refuses_option_c_and_accepts_form_b1_v144() {
        for (name, h, want) in [
            ("form B1", mlph_inst(), Ok(())),
            ("option (c) with hfracs", optc_inst(), Err(Some(Site::StmtVerForm))),
        ] {
            let r = screen(&stmt_h(4, h));
            println!("v4 mlp.h {name}: {r:?} (expected {want:?})");
            assert_eq!(r, want, "{name}");
        }
        // The kill: StmtVerForm off lets option (c) through this screen.
        let _k = mutate(Site::StmtVerForm);
        let r = screen(&stmt_h(4, optc_inst()));
        println!("KILL v4 option (c), StmtVerForm off: {r:?} (expected Ok)");
        assert_eq!(r, Ok(()));
    }

    #[test]
    fn version_3_refuses_form_b1_and_keeps_option_c_v144() {
        assert_eq!(screen(&stmt(3, cast_kind::K, 1)), Ok(()), "version 3 option (c) unchanged");
        let b1_at_3 = LayerStmt { casts: vec![mlph_inst(), plain(cast_kind::K, 1)], ..stmt(3, cast_kind::K, 1) };
        let r = screen(&b1_at_3);
        println!("FORGERY form B1 under a version-3 statement: {r:?} (expected StmtVerForm)");
        assert_eq!(r, Err(Some(Site::StmtVerForm)));
        let _k = mutate(Site::StmtVerForm);
        assert_eq!(screen(&b1_at_3), Ok(()), "kill: StmtVerForm off accepts");
    }

    #[test]
    fn form_b1_screens_name_their_site_before_any_challenge_v144() {
        for (name, lo, f, want) in [
            ("F_lo = 9", 9, 38, Site::MlpHBlockFrac),
            ("F = 54", 14, 54, Site::MlpHFracF),
            ("F_lo > F", 40, 38, Site::MlpHFracOrder),
        ] {
            let h = CastInst::mlp_h_v4(0, 8, 37, lo, f, MlpH::for_b1(37, 7, lo, f).unwrap());
            let r = screen(&stmt_h(4, h.clone()));
            println!("FORGERY form B1 screen {name}: {r:?} (expected {want:?})");
            assert_eq!(r, Err(Some(want)), "{name}");
            let _k = mutate(want);
            let k = screen(&stmt_h(4, h));
            println!("KILL form B1 screen {name}, {want:?} off: {k:?}");
            assert!(k != Err(Some(want)), "{name}: kill leaves the site");
        }
        // Edges accept: F_lo = F, F_lo = 10, F = 53 (spread 18).
        for (lo, f) in [(20, 20), (10, 10), (10, 28), (35, 53), (53, 53)] {
            let h = CastInst::mlp_h_v4(0, 8, 37, lo, f, MlpH::for_b1(37, 7, lo, f).unwrap());
            assert_eq!(screen(&stmt_h(4, h)), Ok(()), "edge {lo} {f}");
        }
    }

    #[test]
    fn version_3_screen_is_unchanged_and_other_versions_stay_refused_v144() {
        for kind in NONSAT_KINDS {
            assert_eq!(screen(&stmt(3, kind, 1)), Ok(()), "v3 keeps the saturable kind {kind}");
            assert_eq!(screen(&stmt(3, kind, 0)), Err(Some(Site::StmtVerForm)), "v3 refuses non-saturable {kind}");
            assert_eq!(screen(&stmt(5, kind, 0)), Err(Some(Site::StmtVersion)));
            assert_eq!(screen(&stmt(0, kind, 0)), Err(Some(Site::StmtVersion)));
        }
        // v4 still needs exactly 1 mlp.h (form B1) and no plain kind-H cast
        let mut st = stmt(4, cast_kind::K, 0);
        st.casts.remove(0);
        assert_eq!(screen(&st), Err(Some(Site::StmtVerForm)));
        let mut st = stmt(4, cast_kind::K, 0);
        st.casts.push(plain(cast_kind::H, 0));
        assert_eq!(screen(&st), Err(Some(Site::StmtVerForm)));
    }

    #[test]
    fn the_prover_refuses_a_value_above_448_shl_f_at_each_of_the_5_sites_v144() {
        let f = 20u32;
        let t = 448i128 << f;
        for kind in NONSAT_KINDS {
            let site = nonsat_site(kind).unwrap();
            let want = format!("cast value above the non-saturable bound at {site}");
            let mut w = vec![0, 5, -7, t - 1, -t];
            assert_eq!(nonsat_bound_refusal(kind, f, &w), None, "{site}: T itself passes");
            w.push(t + 1);
            assert_eq!(nonsat_bound_refusal(kind, f, &w), Some(want.clone()), "{site}: T + 1");
            let neg = vec![1, -(t + 1)];
            assert_eq!(nonsat_bound_refusal(kind, f, &neg), Some(want), "{site}: -(T + 1)");
        }
        for kind in [cast_kind::X2, cast_kind::NORMED, cast_kind::H, cast_kind::MLP_OUT, cast_kind::X3] {
            assert_eq!(nonsat_bound_refusal(kind, f, &[i128::MAX]), None, "kind {kind} is not one of the 5");
        }
        assert_eq!(nonsat_bound_refusal(cast_kind::K, 53, &[448i128 << 53]), None);
        assert!(nonsat_bound_refusal(cast_kind::K, 53, &[(448i128 << 53) + 1]).is_some());
    }
}
