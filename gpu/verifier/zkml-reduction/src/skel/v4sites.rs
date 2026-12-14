//! Version-4 cast sites of the MLP half (spec 11.3, 10.18 rule L6): the
//! statement entries of `x2`, `normed`, `gate`, `mlp_out` and `x3`, and the
//! prover's witness of any site with the non-saturable bound scan. Pure host
//! code: the root crate feeds it the port's wide tensors.

use zkml_verifier::fasr_next::{
    cast_kind, CastParams, CastQuantizer, GRID_OCP448, GRID_PIERRE_BF16, STMT_V4, TIE_AWAY, TIE_EVEN, TYPE_BF16,
    TYPE_FP8, WMODE_COMMITTED, WMODE_VIRTUAL, ZERO_Z1,
};

use crate::fasr_next::cast_exact::CastInst;

/// Public inputs of the 5 MLP-half sites besides `mlp.h` (rule L6 reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlpHalfIn {
    /// `gate` and `h` have `2^(ns + n_ff)` cells.
    pub n_ff: usize,
    /// `attn.x2`: `(attn, attn)`.
    pub x2: u32,
    /// `mlp.normed`: `(normed_frac, normed_op_frac)`.
    pub normed: (u32, u32),
    /// `mlp.gate`: `(gate_frac, gate_frac + sigma)`.
    pub gate: (u32, u32),
    /// `layer.mlp_out`: `(out_wide_f, out_target)`.
    pub out: (u32, u32),
    /// `layer.x3`: `(x3, x3)`.
    pub x3: u32,
}

/// The quantizer of a version-3 or 4 site: OCP E4M3 non-saturable at 4
/// (every fp8 kind), bf16 never saturable.
pub fn quantizer(sv: u8, kind: u8, f: u32) -> CastQuantizer {
    let bf = matches!(kind, cast_kind::X2 | cast_kind::MLP_OUT | cast_kind::X3);
    let exhibit = kind == cast_kind::NORMED || kind == cast_kind::H;
    if bf {
        CastQuantizer { ty: TYPE_BF16, grid: GRID_PIERRE_BF16, tie: TIE_AWAY, zero: ZERO_Z1, f, saturable: 0 }
    } else {
        CastQuantizer {
            ty: TYPE_FP8,
            grid: GRID_OCP448,
            tie: TIE_EVEN,
            zero: ZERO_Z1,
            f,
            saturable: (zkml_verifier::fasr_next::base_version(sv) != STMT_V4 && !exhibit) as u8,
        }
    }
}

/// One site of the layer statement at version `sv`; `None` off the site rules.
pub fn site_inst(sv: u8, kind: u8, instance: u16, n_vars: usize, f: u32, wide_frac: u32) -> Option<CastInst> {
    let committed = kind == cast_kind::N1_WIDE || kind == cast_kind::NORMED;
    let p = CastParams {
        kind,
        instance,
        q: quantizer(sv, kind, f),
        wide_frac,
        w_mode: if committed { WMODE_COMMITTED } else { WMODE_VIRTUAL },
        n_vars: u32::try_from(n_vars).ok()?,
    };
    if !p.site_ok_at(sv) {
        return None;
    }
    let c = CastInst::new(p)?;
    // The version-4 gate meets the SiLU table (11.2); no other site carries it.
    Some(if zkml_verifier::fasr_next::base_version(sv) == 4 && kind == cast_kind::GATE {
        c.with_silu(crate::fasr_next::cast_exact::SiluTab::new(crate::fasr_next::silu::silu_rank_table()))
    } else {
        c
    })
}

/// `2^wide_frac`: the scale of the integer image `w = scale x` of a wide
/// tensor. The cast quantizes at `f`; the two differ at the version-4 sites.
pub fn witness_scale(inst: &CastInst) -> crate::fasr_next::field::B {
    crate::fasr_next::field::B::from(1u64 << inst.p.wide_frac)
}

/// The 5 MLP-half sites in table order `x2, normed, gate, mlp_out, x3` for
/// rows `ns`; `mlp.h` is not here (form B1 at version 4, 11.3 (e)).
pub fn mlp_half_insts(sv: u8, ns: usize, nm: usize, m: &MlpHalfIn) -> Option<[CastInst; 5]> {
    let k = |kind, n, (w, f): (u32, u32)| site_inst(sv, kind, 0, n, f, w);
    Some([
        k(cast_kind::X2, ns + nm, (m.x2, m.x2))?,
        k(cast_kind::NORMED, ns + nm, m.normed)?,
        k(cast_kind::GATE, ns + m.n_ff, m.gate)?,
        k(cast_kind::MLP_OUT, ns + nm, m.out)?,
        k(cast_kind::X3, ns + nm, (m.x3, m.x3))?,
    ])
}

#[cfg(any(test, feature = "test-support"))]
mod witness {
    use super::*;
    use crate::cast_exact_ref::bf16::quantize_bf16_ref;
    use crate::cast_exact_ref::{quantize_ref, CastSpec};
    use crate::fasr_next::field::{lift_centred, B};
    use crate::fasr_next::harness::CastWitness;
    use rayon::prelude::*;

    /// The witness of one site from the wide field values `x`: `w = 2^wide_frac x`
    /// (the integer image of the wide buffer; the cast quantizes it at `f`).
    /// At version 4 the scan of the 5 non-saturable kinds runs first and names
    /// the site (11.3 (b)); an element in no fiber is refused by name too.
    pub fn site_witness(inst: &CastInst, x: &[B], sv: u8) -> Result<CastWitness, String> {
        let (f, n) = (inst.p.q.f, inst.n());
        if x.len() != 1usize << n {
            return Err(format!("wide shape at {:#x}/{}", inst.p.kind, inst.p.instance));
        }
        if inst.p.wide_frac >= 63 {
            return Err(format!("wide frac above 62 at {:#x}/{}", inst.p.kind, inst.p.instance));
        }
        let two_w = witness_scale(inst);
        let w: Vec<B> = x.par_iter().map(|&v| v * two_w).collect();
        let wi: Vec<i128> = w.par_iter().map(|&v| lift_centred(v)).collect();
        if zkml_verifier::fasr_next::base_version(sv) == STMT_V4 {
            if let Some(e) = crate::fasr_next::v4cast::site_bound_refusal(inst, &wi) {
                return Err(e);
            }
        }
        let spec = if inst.p.q.grid == GRID_OCP448 { CastSpec::OCP448 } else { CastSpec::PIERRE };
        let bf = inst.p.q.ty == TYPE_BF16;
        let codes: Vec<usize> = wi
            .par_iter()
            .map(|&v| {
                if bf {
                    if v.unsigned_abs() >= 1u128 << 62 {
                        return usize::MAX;
                    }
                    quantize_bf16_ref(v, f) as usize
                } else {
                    quantize_ref(spec, v, f) as usize
                }
            })
            .collect();
        let bad = codes
            .par_iter()
            .zip(wi.par_iter())
            .position_first(|(&c, &v)| c >= inst.table.rows.len() || !inst.table.rows[c].holds(v));
        if let Some(x) = bad {
            return Err(format!("cast value in no fiber at {:#x}/{} element {x}", inst.p.kind, inst.p.instance));
        }
        Ok(CastWitness { w, codes, leg_codes: None })
    }
}

#[cfg(any(test, feature = "test-support"))]
pub use witness::site_witness;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast_exact_ref::bf16::quantize_bf16_ref;
    use crate::fasr_next::field::{embed_i128, B};

    const NS: usize = 2;
    const NM: usize = 3;

    fn half() -> MlpHalfIn {
        MlpHalfIn { n_ff: 4, x2: 21, normed: (22, 18), gate: (30, 33), out: (40, 21), x3: 21 }
    }

    fn name(kind: u8) -> &'static str {
        crate::fasr_next::v4cast::nonsat_site(kind).unwrap_or("none")
    }

    /// Wide field values whose integer image at the wide frac is `m`.
    fn wide(i: &CastInst, m: &[i128]) -> Vec<B> {
        use ark_ff::Field;
        let inv = B::from(2u64).pow([i.p.wide_frac as u64]).inverse().unwrap();
        m.iter().map(|&v| embed_i128(v) * inv).collect()
    }

    #[test]
    fn five_sites_build_at_version_4_with_bf16_and_fp8_arms() {
        let s = mlp_half_insts(STMT_V4, NS, NM, &half()).expect("the 5 sites");
        let kinds: Vec<u8> = s.iter().map(|c| c.p.kind).collect();
        assert_eq!(
            kinds,
            [cast_kind::X2, cast_kind::NORMED, cast_kind::GATE, cast_kind::MLP_OUT, cast_kind::X3]
        );
        assert!(s.iter().all(|c| !c.sat()), "no saturable site at version 4");
        assert_eq!(s[1].p.w_mode, WMODE_COMMITTED);
        assert_eq!((s[1].p.wide_frac, s[1].p.q.f), (22, 18));
        assert_eq!(s[2].n(), NS + 4);
        assert_eq!(s[0].p.q.ty, TYPE_BF16);
        // version 3 keeps the gate saturable (not in this module's remit): the
        // site rules of version 3 still build the same list.
        assert!(mlp_half_insts(zkml_verifier::fasr_next::STMT_V3, NS, NM, &half()).unwrap()[2].sat());
        // a frac off the domain is refused
        let mut bad = half();
        bad.x3 = 9;
        assert!(mlp_half_insts(STMT_V4, NS, NM, &bad).is_none());
    }

    #[test]
    fn a_planted_element_at_t_plus_1_is_refused_by_the_gate_name_and_t_passes() {
        let g = mlp_half_insts(STMT_V4, NS, NM, &half()).unwrap()[2].clone();
        let (f, n) = (g.p.q.f, g.n());
        let t = 448i128 << f;
        let mut m: Vec<i128> = (0..1usize << n).map(|i| (i as i128 * 37 - 100) << (f - 12)).collect();
        let ok = site_witness(&g, &wide(&g, &m), STMT_V4).expect("honest twin");
        assert_eq!(ok.codes.len(), 1 << n);
        m[5] = t;
        assert!(site_witness(&g, &wide(&g, &m), STMT_V4).is_ok(), "T itself passes");
        m[5] = t + 1;
        let e = site_witness(&g, &wide(&g, &m), STMT_V4).unwrap_err();
        assert_eq!(e, "cast value above the non-saturable bound at mlp.gate");
        assert_eq!(name(cast_kind::GATE), "mlp.gate");
        m[5] = -t - 1;
        assert_eq!(site_witness(&g, &wide(&g, &m), STMT_V4).unwrap_err(), e);
    }

    #[test]
    fn bf16_sites_take_their_codes_from_the_reference_and_refuse_a_value_in_no_fiber() {
        let s = mlp_half_insts(STMT_V4, NS, NM, &half()).unwrap();
        let x3 = &s[4];
        let f = x3.p.q.f;
        let m: Vec<i128> = (0..1usize << x3.n()).map(|i| (i as i128 - 9) * 1_000_003).collect();
        let w = site_witness(x3, &wide(x3, &m), STMT_V4).expect("bf16 honest");
        for (c, &v) in w.codes.iter().zip(&m) {
            assert_eq!(*c, quantize_bf16_ref(v, f) as usize);
        }
        let mut huge = m.clone();
        huge[2] = 1i128 << 62;
        let e = site_witness(x3, &wide(x3, &huge), STMT_V4).unwrap_err();
        assert!(e.starts_with("cast value in no fiber at 0xa/0"), "{e}");
    }

    #[test]
    fn witness_scale_is_2_pow_wide_frac_not_2_pow_f() {
        use crate::fasr_next::field::B;
        // gate: wide 30, f 33; mlp_out: wide 40, f 21; x2: both 21.
        let h = MlpHalfIn { n_ff: 4, x2: 21, normed: (22, 18), gate: (30, 33), out: (40, 21), x3: 21 };
        let s = mlp_half_insts(4, 2, 3, &h).unwrap();
        for (c, w, f) in [(&s[2], 30u32, 33u32), (&s[3], 40, 21), (&s[0], 21, 21)] {
            assert_eq!((c.p.wide_frac, c.p.q.f), (w, f));
            assert_eq!(witness_scale(c), B::from(1u64 << w));
            assert_eq!(witness_scale(c) == B::from(1u64 << f), w == f);
        }
    }
}
