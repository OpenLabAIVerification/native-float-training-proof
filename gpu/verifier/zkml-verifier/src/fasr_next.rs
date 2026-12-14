//! Statement types for the Sprint 2 arguments (exact cast first).
//!
//! Plain owned integers only, so this module keeps the crate's two rules: an
//! empty `[dependencies]` table and `#![forbid(unsafe_code)]`. The reduction
//! that consumes these types lives in `zkml_reduction::fasr_next`.
//!
//! Byte values follow spec v1.2.1 section 9.1 (the normative interface
//! table).
//! The code table is NOT here: the auditor derives it from
//! `(type, grid, tie, zero rule, f, saturable)`.

/// `CastKind` (u8), P2 order.
pub mod cast_kind {
    pub const N1_WIDE: u8 = 0x01;
    pub const Q_ROPED: u8 = 0x02;
    pub const K: u8 = 0x03;
    pub const V: u8 = 0x04;
    pub const X2: u8 = 0x05;
    pub const NORMED: u8 = 0x06;
    pub const GATE: u8 = 0x07;
    pub const H: u8 = 0x08;
    pub const MLP_OUT: u8 = 0x09;
    pub const X3: u8 = 0x0A;
}

/// `CastType` (u8).
pub const TYPE_FP8: u8 = 0x01;
pub const TYPE_BF16: u8 = 0x02;

/// Grid id (u8).
pub const GRID_PIERRE480: u8 = 0x01;
/// OCP E4M3: the fp8 grid at statement version 3; refused at version 2.
pub const GRID_OCP448: u8 = 0x02;
pub const GRID_PIERRE_BF16: u8 = 0x03;

/// Tie rule (u8). `0x00` is refused.
pub const TIE_AWAY: u8 = 0x01;
/// The OCP448 tie rule (statement version 3).
pub const TIE_EVEN: u8 = 0x02;

/// Zero rule Z1 (u8). `0x00` is refused.
pub const ZERO_Z1: u8 = 0x01;

/// `WMode` (u8).
pub const WMODE_VIRTUAL: u8 = 0x01;
pub const WMODE_COMMITTED: u8 = 0x02;

/// The site frac domain for fp8 and bf16.
pub const CAST_FRAC_MIN: u32 = 10;
pub const CAST_FRAC_MAX: u32 = 53;
/// Largest element count of one cast domain, as log2.
pub const CAST_MAX_VARS: u32 = 2 * crate::sound_inference::MAX_LOG2_DIM as u32;

/// The quantizer of one cast site (the registry entry plus the site frac).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CastQuantizer {
    pub ty: u8,
    pub grid: u8,
    pub tie: u8,
    pub zero: u8,
    pub f: u32,
    pub saturable: u8,
}

impl CastQuantizer {
    /// Screen of the enumerations and the frac domain. Tests may use OCP448 and
    /// EVEN; [`Self::v3_ok`] is the production screen.
    pub fn shape_ok(&self) -> bool {
        let grid_ok = match self.ty {
            TYPE_FP8 => self.grid == GRID_PIERRE480 || self.grid == GRID_OCP448,
            TYPE_BF16 => self.grid == GRID_PIERRE_BF16,
            _ => false,
        };
        grid_ok
            && (self.tie == TIE_AWAY || self.tie == TIE_EVEN)
            && self.zero == ZERO_Z1
            && self.saturable <= 1
            && !(self.ty == TYPE_BF16 && self.saturable == 1)
            && (CAST_FRAC_MIN..=CAST_FRAC_MAX).contains(&self.f)
    }

    /// Cast version 3 registry: fp8 (PIERRE480, AWAY, Z1), bf16 (PIERRE_BF16,
    /// AWAY, Z1).
    pub fn v3_ok(&self) -> bool {
        self.shape_ok() && self.tie == TIE_AWAY && self.grid != GRID_OCP448
    }

    /// The cast version 3 registry at statement version `sv` (spec v1.3.5
    /// 9.3, 10.15): at 2 [`Self::v3_ok`]; at 3 fp8 is (OCP448, EVEN, Z1) and
    /// bf16 (PIERRE_BF16, AWAY, Z1). Any other version is refused.
    pub fn registry_ok(&self, sv: u8) -> bool {
        match base_version(sv) {
            STMT_V2 => self.v3_ok(),
            STMT_V3 | STMT_V4 => {
                self.shape_ok()
                    && match self.ty {
                        TYPE_FP8 => self.grid == GRID_OCP448 && self.tie == TIE_EVEN,
                        _ => self.tie == TIE_AWAY,
                    }
            }
            _ => false,
        }
    }
}

/// Statement versions (spec v1.3.5 10.1): 2 is v1.2.5, 3 is v1.3.
pub const STMT_V2: u8 = 2;
pub const STMT_V3: u8 = 3;
/// v1.4.4 (spec of record): statement version 4 (the 5 fp8 site kinds are
/// non-saturable, 11.1; the registry is version 3's).
pub const STMT_V4: u8 = 4;
/// DEV statement byte (SB14 byte 8) of the first masked rows (C1a); never of record.
pub const STMT_DEV: u8 = 0xF4;
/// DEV statement byte of the C1b rows (Z2-A1, D-27F, Opus G1): same Part F forms as 0xF4, with
/// the per-part clear list `CLEAR_AT_C1B` that shrinks slice by slice; never of record.
pub const STMT_DEV_C1B: u8 = 0xF5;
/// Refusal text of a record build at the C1a DEV byte (site Statement).
pub const NAME_DEV_NOT_OF_RECORD: &str = "statement version 0xF4 is DEV, not of record";
/// Refusal text of a record build at the C1b DEV byte (site Statement).
pub const NAME_DEV_C1B_NOT_OF_RECORD: &str = "statement version 0xF5 is DEV, not of record";
/// Is this a DEV build (feature `stmt_dev`)? A record build is not.
pub const DEV_BUILD: bool = cfg!(feature = "stmt_dev");
/// `Some(name)` when a record build meets a DEV byte (0xF4 or 0xF5, each by its own name).
pub fn dev_refusal(stmt: u8) -> Option<&'static str> {
    if DEV_BUILD {
        return None;
    }
    match stmt {
        STMT_DEV => Some(NAME_DEV_NOT_OF_RECORD),
        STMT_DEV_C1B => Some(NAME_DEV_C1B_NOT_OF_RECORD),
        _ => None,
    }
}
/// The Record door line at the Statement site, before any proof byte is read.
pub fn dev_statement_refusal_line(stmt: u8) -> Option<String> {
    dev_refusal(stmt).map(|n| format!("REFUSED {n} (site Statement)"))
}
/// True at both Part F DEV statement bytes, 0xF4 (C1a) and 0xF5 (C1b): masked arms key on it.
pub fn is_part_f(stmt: u8) -> bool {
    stmt == STMT_DEV || stmt == STMT_DEV_C1B
}
/// True only at the C1a DEV byte 0xF4: its clear lists are frozen (CLEAR_AT_C1A and the C1a lists).
pub fn is_c1a(stmt: u8) -> bool {
    stmt == STMT_DEV
}
/// True only at the C1b DEV byte 0xF5: its clear list is CLEAR_AT_C1B (one per Part F part).
pub fn is_c1b(stmt: u8) -> bool {
    stmt == STMT_DEV_C1B
}
/// Version-4 forms for a DEV byte; every other value is returned as is.
pub fn base_version(stmt: u8) -> u8 {
    if is_part_f(stmt) { STMT_V4 } else { stmt }
}

/// Layer design bit selecting declared weight fracs (`9 + s_T`) over tightened.
pub const LD_DECLARED_WEIGHT_FRACS: u8 = 0x01;
/// Backward-chain design byte with declared weight fracs `9 + s_T` (`0xB9`).
pub const DESIGN_M1_CHAIN_DECLARED: u8 =
    crate::statement_v14::DESIGN_M1_CHAIN | LD_DECLARED_WEIGHT_FRACS;
/// Full joined step design byte with declared weight fracs `9 + s_T` (`0xF9`).
pub const DESIGN_M1_STEP_DECLARED: u8 =
    crate::statement_v14::DESIGN_M1_STEP | LD_DECLARED_WEIGHT_FRACS;
/// OCP E4M3 declared weight-frac bias (`9 + s_T`).
pub const DECLARED_WEIGHT_FRAC_BIAS: i32 = 9;
/// Minimum valid per-tensor export scale `s_T` (`9 + (-9) = 0`).
pub const DECLARED_SCALE_MIN: i32 = -9;
/// Maximum valid per-tensor export scale `s_T` (`9 + 126 = 135`).
pub const DECLARED_SCALE_MAX: i32 = 126;

/// Policy selecting how per-tensor weight leaf fracs are defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightFracs {
    /// Tightened dyadic leaf frac (`9 + s_T - tz`, legacy `0xB8` / `0xF8`).
    Tightened,
    /// Declared exact scale frac (`9 + s_T`, `0xB9` / `0xF9`, `PubST == A17`).
    Declared,
}

impl WeightFracs {
    /// Policy implied by a layer design byte (unknown bytes default fail-closed).
    pub const fn from_design_byte(design: u8) -> Self {
        match design {
            DESIGN_M1_CHAIN_DECLARED | DESIGN_M1_STEP_DECLARED => WeightFracs::Declared,
            _ => WeightFracs::Tightened,
        }
    }

    /// True when declared `9 + s_T` weight fracs are active.
    pub const fn is_declared(self) -> bool {
        matches!(self, WeightFracs::Declared)
    }
}

/// True for either M1 backward-chain design byte (`0xB8` or `0xB9`).
pub const fn is_m1_chain_design(design: u8) -> bool {
    design == crate::statement_v14::DESIGN_M1_CHAIN || design == DESIGN_M1_CHAIN_DECLARED
}

/// True for either full joined M1 step design byte (`0xF8` or `0xF9`).
pub const fn is_m1_step_design(design: u8) -> bool {
    design == crate::statement_v14::DESIGN_M1_STEP || design == DESIGN_M1_STEP_DECLARED
}

/// True for `0xB9` or `0xF9` (declared weight fracs `9 + s_T`).
pub const fn is_declared_weight_fracs_design(design: u8) -> bool {
    matches!(design, DESIGN_M1_CHAIN_DECLARED | DESIGN_M1_STEP_DECLARED)
}

/// Exact declared leaf frac `9 + s` for `s in [-9, 126]`; `None` outside range.
pub const fn declared_weight_frac(s: i32) -> Option<u32> {
    if s < DECLARED_SCALE_MIN || s > DECLARED_SCALE_MAX {
        None
    } else {
        Some((s + DECLARED_WEIGHT_FRAC_BIAS) as u32)
    }
}

/// Extract the layer design byte (row 12) from a framed `SB14` block.
pub fn sb14_design_byte(sb14: &[u8]) -> Option<u8> {
    if sb14.len() >= 11 && &sb14[..8] == crate::statement_v14::SB14_MAGIC {
        Some(sb14[sb14.len() - 3])
    } else {
        None
    }
}

/// Weight-frac policy carried by an optional `SB14` block (`None` = tightened).
pub fn weight_fracs_from_sb14(sb14: Option<&[u8]>) -> WeightFracs {
    sb14.and_then(sb14_design_byte)
        .map(WeightFracs::from_design_byte)
        .unwrap_or(WeightFracs::Tightened)
}

/// The `mlp.normed` operand frac where the normed cast is committed (spec
/// 10.18 rule L6: `9`), and the most it can be on any arm. The value of a
/// layer is data-driven (10.18 (c0), v1.4.4): `revealed_frac` of
/// the edge, at most this; `OPERAND_F` is only the
/// committed-arm default.
pub const OPERAND_F: u32 = 9;
/// Variables of the `mlp.h` table under option (c) (spec 10.18 (c3)).
pub const MLPH_TABLE_BITS: u32 = 16;

/// One cast instance: the `cast/params` fields plus the domain size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastParams {
    pub kind: u8,
    pub instance: u16,
    pub q: CastQuantizer,
    pub wide_frac: u32,
    pub w_mode: u8,
    /// log2 of the element count.
    pub n_vars: u32,
}

impl CastParams {
    /// Total screen. Every verifier entry runs it before any index or shift.
    pub fn shape_ok(&self) -> bool {
        (cast_kind::N1_WIDE..=cast_kind::X3).contains(&self.kind)
            && self.q.shape_ok()
            && self.wide_frac <= 62
            && (self.w_mode == WMODE_VIRTUAL || self.w_mode == WMODE_COMMITTED)
            && (1..=CAST_MAX_VARS).contains(&self.n_vars)
    }

    /// Cast version 3 site rules (spec 1.6.5): the v3 registry; `saturable`
    /// false for bf16 and at the exhibit sites `normed` and `h`, true at every
    /// other fp8 site; `w` committed at `n1_wide` and `normed` only.
    pub fn v3_site_ok(&self) -> bool {
        self.site_ok_at(STMT_V2)
    }

    /// [`Self::v3_site_ok`] with the registry of statement version `sv`.
    pub fn site_ok_at(&self, sv: u8) -> bool {
        let exhibit = self.kind == cast_kind::NORMED || self.kind == cast_kind::H;
        // version 4: no fp8 site is saturable (v1.4.4)
        let sat = crate::fasr_next::base_version(sv) != STMT_V4 && self.q.ty == TYPE_FP8 && !exhibit;
        let committed = self.kind == cast_kind::N1_WIDE || self.kind == cast_kind::NORMED;
        let w_mode = if committed {
            WMODE_COMMITTED
        } else {
            WMODE_VIRTUAL
        };
        self.shape_ok()
            && self.q.registry_ok(sv)
            && self.q.saturable == sat as u8
            && self.w_mode == w_mode
    }

    /// The 14-byte `cast/params` payload (spec 9.4).
    pub fn to_bytes(&self) -> [u8; 14] {
        let mut b = [0u8; 14];
        b[0] = self.kind;
        b[1..3].copy_from_slice(&self.instance.to_le_bytes());
        b[3] = self.q.ty;
        b[4..8].copy_from_slice(&self.q.f.to_le_bytes());
        b[8..12].copy_from_slice(&self.wide_frac.to_le_bytes());
        b[12] = self.q.saturable;
        b[13] = self.w_mode;
        b
    }
}

/// Requant order (u8): `avn = Some` or `avn = None`.
pub const REQ_ORDER_AVN: u8 = 0x01;
pub const REQ_ORDER_NONE: u8 = 0x02;
/// Requant form H (u8). `0x01` (form S) is refused.
pub const REQ_FORM_H: u8 = 0x02;
/// Production requant widths: `dmb` (denominator) and `qb` (quotient).
pub const REQ_DMB: u32 = 32;
pub const REQ_QB: u32 = 31;
/// Width of the requant low limbs (`m_lo`, `A'_lo`, `B'_lo`); equals `RT`.
pub const REQ_SPLIT: u32 = 24;

/// `(p - 1) / 2` for the Goldilocks prime.
const HALF_P: u128 = (0xFFFF_FFFF_0000_0001u128 - 1) / 2;

/// One requant head: the `req/params` fields (spec 1.7.2 Q0, 9.4). Both
/// sides derive every field from the parameter digest, the ledger and the
/// dims; none comes from the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqParams {
    pub head: u16,
    pub out_frac: u32,
    pub num_frac: u32,
    pub dmb: u32,
    pub qb: u32,
    /// log2 of the element count.
    pub n_vars: u32,
    pub order: u8,
    pub form: u8,
}

impl ReqParams {
    /// Enumerations and the domain size.
    pub fn shape_ok(&self) -> bool {
        (self.order == REQ_ORDER_AVN || self.order == REQ_ORDER_NONE)
            && self.form == REQ_FORM_H
            && (1..=CAST_MAX_VARS).contains(&self.n_vars)
    }

    /// [`Self::shape_ok`] at statement version `sv`: at version 4 and later
    /// (5, 6, DEV 0xF4, 0xF5) the requant domain is the head domain (`avn = Some`), so order NONE is
    /// refused (a U-domain requant is outside the v4 bounds).
    pub fn shape_ok_at(&self, sv: u8) -> bool {
        self.shape_ok() && (crate::fasr_next::base_version(sv) < STMT_V4 || self.order == REQ_ORDER_AVN)
    }

    /// Form H screen with low-limb width `split` (24 in production): refuse
    /// unless `split < qb`, `split < dmb <= 32`, each high limb fits one
    /// range check, and `(2^qb - 1) 2^dmb + 2^(dmb-1) <= (p - 1) / 2`.
    pub fn form_h_ok(&self, split: u32) -> bool {
        let (qb, dmb) = (self.qb, self.dmb);
        if !(split < qb && split < dmb && dmb <= 32 && qb <= 64) {
            return false;
        }
        if qb - split > split || dmb - split > split {
            return false;
        }
        let top = ((1u128 << qb) - 1) * (1u128 << dmb) + (1u128 << (dmb - 1));
        top <= HALF_P
    }

    /// The 24-byte `req/params` payload (spec 9.4).
    pub fn to_bytes(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..2].copy_from_slice(&self.head.to_le_bytes());
        b[2..6].copy_from_slice(&self.out_frac.to_le_bytes());
        b[6..10].copy_from_slice(&self.num_frac.to_le_bytes());
        b[10..14].copy_from_slice(&self.dmb.to_le_bytes());
        b[14..18].copy_from_slice(&self.qb.to_le_bytes());
        b[18..22].copy_from_slice(&self.n_vars.to_le_bytes());
        b[22] = self.order;
        b[23] = self.form;
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "stmt_dev"))]
    #[test]
    fn tdev9_record_build_refuses_0xf4_and_0xf5_at_the_statement_site_and_not_version_4() {
        assert!(!DEV_BUILD, "the shipped verifier has stmt_dev off");
        let l = dev_statement_refusal_line(STMT_DEV).expect("0xF4 refused");
        assert!(l.starts_with("REFUSED ") && l.ends_with("(site Statement)") && l.contains(NAME_DEV_NOT_OF_RECORD), "{l}");
        // Z2-A1: 0xF5 is refused by its own name, not by the 0xF4 name.
        let l5 = dev_statement_refusal_line(STMT_DEV_C1B).expect("0xF5 refused");
        assert!(l5.starts_with("REFUSED ") && l5.ends_with("(site Statement)") && l5.contains(NAME_DEV_C1B_NOT_OF_RECORD), "{l5}");
        assert!(l5.contains("0xF5") && !l5.contains("0xF4"), "{l5}");
        assert_ne!(NAME_DEV_NOT_OF_RECORD, NAME_DEV_C1B_NOT_OF_RECORD);
        // 0xF3 and 0xF6 stay non-DEV (never refused as DEV, never Part F).
        for v in [0u8, 2, 3, 4, 5, 0xF3, 0xF6] {
            assert!(dev_statement_refusal_line(v).is_none(), "{v}");
        }
    }

    /// Z2-A1: 0xF5 is a DEV byte (Part F, base version 4, C1b only); 0xF3 and 0xF6 are not DEV.
    #[test]
    fn tc1b_byte_keys_split_the_two_dev_bytes() {
        assert_eq!((STMT_DEV, STMT_DEV_C1B), (0xF4, 0xF5));
        let (mut f, mut a, mut b) = (0, 0, 0);
        for v in 0..=255u8 {
            f += is_part_f(v) as u32;
            a += is_c1a(v) as u32;
            b += is_c1b(v) as u32;
            assert_eq!(is_part_f(v), v == 0xF4 || v == 0xF5, "{v:#x}");
            assert_eq!(base_version(v), if is_part_f(v) { STMT_V4 } else { v }, "{v:#x}");
            assert!(!(is_c1a(v) && is_c1b(v)), "{v:#x}");
            if is_part_f(v) {
                assert!(is_c1a(v) || is_c1b(v), "{v:#x}");
            }
        }
        assert_eq!((f, a, b), (2, 1, 1), "counts of Part F, C1a-only and C1b-only bytes over 256 values");
        assert!(is_c1a(0xF4) && !is_c1b(0xF4) && is_c1b(0xF5) && !is_c1a(0xF5));
        assert_eq!((base_version(0xF4), base_version(0xF5)), (4, 4));
        for v in [0xF3u8, 0xF6] {
            assert!(!is_part_f(v) && !is_c1a(v) && !is_c1b(v) && base_version(v) == v, "{v:#x} is not a DEV byte");
        }
    }

    /// Z2-A1: a DEV build never refuses either DEV byte as not of record.
    #[cfg(feature = "stmt_dev")]
    #[test]
    fn tc1b_dev_build_refuses_neither_dev_byte() {
        assert!(DEV_BUILD);
        for v in [STMT_DEV, STMT_DEV_C1B] {
            assert_eq!(dev_refusal(v), None, "{v:#x}");
            assert_eq!(dev_statement_refusal_line(v), None, "{v:#x}");
        }
    }

    fn req(qb: u32, dmb: u32) -> ReqParams {
        ReqParams {
            head: 3,
            out_frac: 22,
            num_frac: 24,
            dmb,
            qb,
            n_vars: 18,
            order: REQ_ORDER_AVN,
            form: REQ_FORM_H,
        }
    }

    #[test]
    fn the_form_h_screen_refuses_each_bound_at_the_production_split() {
        let s = REQ_SPLIT;
        assert!(req(REQ_QB, REQ_DMB).form_h_ok(s), "production (31, 32)");
        // No-wrap holds with equality at (31, 32).
        let top = ((1u128 << 31) - 1) * (1u128 << 32) + (1u128 << 31);
        assert_eq!(top, HALF_P);
        for (qb, dmb, why) in [
            (24, 32, "qb = 24: the m_hi width is 0"),
            (20, 32, "qb below the split"),
            (31, 24, "dmb = 24: the A'_hi width is 0"),
            (31, 33, "dmb above 32"),
            (32, 32, "no-wrap fails at qb = 32"),
            (49, 32, "qb = 49: m_hi wider than one range check"),
        ] {
            assert!(!req(qb, dmb).form_h_ok(s), "{why}");
        }
        assert!(req(25, 25).form_h_ok(s), "smallest legal widths");
        assert!(
            !req(31, 32).form_h_ok(31),
            "the split is part of the screen"
        );
        let bad = [
            ReqParams {
                order: 0,
                ..req(31, 32)
            },
            ReqParams {
                form: 0x01,
                ..req(31, 32)
            },
            ReqParams {
                n_vars: 0,
                ..req(31, 32)
            },
        ];
        for r in bad {
            assert!(!r.shape_ok(), "{r:?}");
        }
        assert!(req(31, 32).shape_ok());
        // v4 refuses order NONE; v2 and v3 keep it; honest v4 AVN accepted.
        let none = ReqParams { order: REQ_ORDER_NONE, ..req(31, 32) };
        assert!(none.shape_ok());
        assert!(!none.shape_ok_at(STMT_V4), "v4 + order NONE");
        assert!(none.shape_ok_at(STMT_V3) && none.shape_ok_at(STMT_V2));
        assert!(req(31, 32).shape_ok_at(STMT_V4), "honest v4 AVN");
        assert!(!ReqParams { order: 0, ..req(31, 32) }.shape_ok_at(STMT_V4));
        let b = req(31, 32).to_bytes();
        assert_eq!(&b[0..2], &3u16.to_le_bytes());
        assert_eq!(&b[10..14], &32u32.to_le_bytes());
        assert_eq!(&b[14..18], &31u32.to_le_bytes());
        assert_eq!((b[22], b[23]), (0x01, 0x02));
    }

    fn honest() -> CastParams {
        CastParams {
            kind: cast_kind::N1_WIDE,
            instance: 0,
            q: CastQuantizer {
                ty: TYPE_FP8,
                grid: GRID_PIERRE480,
                tie: TIE_AWAY,
                zero: ZERO_Z1,
                f: 22,
                saturable: 1,
            },
            wide_frac: 24,
            w_mode: WMODE_COMMITTED,
            n_vars: 20,
        }
    }

    #[test]
    fn the_cast_params_bytes_match_the_worked_example() {
        // Spec 9.6 "Frames", last row.
        let hex: String = honest()
            .to_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, "0100000116000000180000000102");
    }

    #[test]
    fn the_screen_refuses_each_out_of_range_field() {
        assert!(honest().shape_ok() && honest().q.v3_ok());
        let q = honest().q;
        let bad = [
            CastParams {
                kind: 0,
                ..honest()
            },
            CastParams {
                kind: 0x0B,
                ..honest()
            },
            CastParams {
                w_mode: 0,
                ..honest()
            },
            CastParams {
                n_vars: 0,
                ..honest()
            },
            CastParams {
                n_vars: CAST_MAX_VARS + 1,
                ..honest()
            },
            CastParams {
                q: CastQuantizer { ty: 3, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    grid: GRID_PIERRE_BF16,
                    ..q
                },
                ..honest()
            },
            CastParams {
                q: CastQuantizer { tie: 0, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer { zero: 0, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer { saturable: 2, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    f: CAST_FRAC_MIN - 1,
                    ..q
                },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    f: CAST_FRAC_MAX + 1,
                    ..q
                },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    ty: TYPE_BF16,
                    grid: GRID_PIERRE_BF16,
                    saturable: 1,
                    ..q
                },
                ..honest()
            },
        ];
        for s in bad {
            assert!(!s.shape_ok(), "{s:?}");
        }
        assert!(honest().v3_site_ok());
        let h = CastParams {
            kind: cast_kind::H,
            w_mode: WMODE_VIRTUAL,
            ..honest()
        };
        assert!(!h.v3_site_ok(), "h is an exhibit site: saturable must be 0");
        assert!(
            CastParams {
                q: CastQuantizer { saturable: 0, ..q },
                ..h
            }
            .v3_site_ok()
        );
        assert!(
            !CastParams {
                w_mode: WMODE_VIRTUAL,
                ..honest()
            }
            .v3_site_ok(),
            "n1_wide commits w"
        );
        assert!(
            !CastParams {
                q: CastQuantizer { saturable: 0, ..q },
                ..honest()
            }
            .v3_site_ok()
        );
        assert!(!CastQuantizer { tie: TIE_EVEN, ..q }.v3_ok());
        assert!(
            !CastQuantizer {
                grid: GRID_OCP448,
                ..q
            }
            .v3_ok()
        );
    }

    #[test]
    fn statement_version_3_takes_the_ocp_registry_for_fp8_only() {
        let q = honest().q;
        let ocp = CastQuantizer {
            grid: GRID_OCP448,
            tie: TIE_EVEN,
            ..q
        };
        assert!(q.registry_ok(STMT_V2) && !q.registry_ok(STMT_V3));
        assert!(ocp.registry_ok(STMT_V3) && !ocp.registry_ok(STMT_V2));
        assert!(!CastQuantizer { tie: TIE_AWAY, ..ocp }.registry_ok(STMT_V3));
        let b = CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            saturable: 0,
            ..q
        };
        assert!(b.registry_ok(STMT_V2) && b.registry_ok(STMT_V3));
        assert!(!b.registry_ok(1) && !q.registry_ok(4));
        let h = CastParams {
            kind: cast_kind::H,
            w_mode: WMODE_VIRTUAL,
            q: CastQuantizer { saturable: 0, ..ocp },
            ..honest()
        };
        assert!(h.site_ok_at(STMT_V3) && !h.site_ok_at(STMT_V2));
        assert_eq!(honest().site_ok_at(STMT_V2), honest().v3_site_ok());
    }

    #[test]
    fn declared_design_bytes_extend_chain_and_step_fail_closed() {
        use crate::statement_v13::LayerDesign;
        use crate::statement_v14::{DESIGN_M1, DESIGN_M1_CHAIN, DESIGN_M1_STEP, DESIGN_V14, SB14_MAGIC};

        assert_eq!(LD_DECLARED_WEIGHT_FRACS, 0x01);
        assert_eq!(DESIGN_M1_CHAIN_DECLARED, 0xB9);
        assert_eq!(DESIGN_M1_STEP_DECLARED, 0xF9);
        assert_eq!(DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_CHAIN | LD_DECLARED_WEIGHT_FRACS);
        assert_eq!(DESIGN_M1_STEP_DECLARED, DESIGN_M1_STEP | LD_DECLARED_WEIGHT_FRACS);

        assert_eq!(WeightFracs::from_design_byte(DESIGN_M1_CHAIN_DECLARED), WeightFracs::Declared);
        assert_eq!(WeightFracs::from_design_byte(DESIGN_M1_STEP_DECLARED), WeightFracs::Declared);
        assert!(WeightFracs::Declared.is_declared());
        assert!(!WeightFracs::Tightened.is_declared());
        for old in [DESIGN_V14, DESIGN_M1, DESIGN_M1_CHAIN, DESIGN_M1_STEP, 0x19, 0x39, 0x00, 0xFF] {
            assert_eq!(WeightFracs::from_design_byte(old), WeightFracs::Tightened, "byte {old:#04x}");
            assert!(!is_declared_weight_fracs_design(old), "byte {old:#04x}");
        }
        assert!(is_m1_chain_design(DESIGN_M1_CHAIN) && is_m1_chain_design(DESIGN_M1_CHAIN_DECLARED));
        assert!(!is_m1_chain_design(DESIGN_M1_STEP_DECLARED));
        assert!(is_m1_step_design(DESIGN_M1_STEP) && is_m1_step_design(DESIGN_M1_STEP_DECLARED));
        assert!(!is_m1_step_design(DESIGN_M1_CHAIN_DECLARED));

        // Legacy statement versions refuse 0xB9 and 0xF9 fail-closed.
        for sv in [STMT_V2, STMT_V3, STMT_V4] {
            assert!(LayerDesign(DESIGN_M1_CHAIN_DECLARED).allowed_at(sv).is_err());
            assert!(LayerDesign(DESIGN_M1_STEP_DECLARED).allowed_at(sv).is_err());
        }
        assert!(LayerDesign(DESIGN_M1_CHAIN).allowed_at(STMT_DEV).is_ok());
        assert!(LayerDesign(DESIGN_M1_CHAIN).allowed_at(STMT_DEV_C1B).is_ok());

        // Exact 9 + s_T domain checks.
        assert_eq!(declared_weight_frac(DECLARED_SCALE_MIN), Some(0));
        assert_eq!(declared_weight_frac(0), Some(9));
        assert_eq!(declared_weight_frac(DECLARED_SCALE_MAX), Some(135));
        assert_eq!(declared_weight_frac(DECLARED_SCALE_MIN - 1), None);
        assert_eq!(declared_weight_frac(DECLARED_SCALE_MAX + 1), None);

        // SB14 row 12 extraction.
        let mk_sb14 = |design: u8| {
            let mut b = SB14_MAGIC.to_vec();
            b.extend_from_slice(&[design, 1, 0]);
            b
        };
        assert_eq!(weight_fracs_from_sb14(None), WeightFracs::Tightened);
        assert_eq!(weight_fracs_from_sb14(Some(b"FASRSB13\xB9\x01\x00")), WeightFracs::Tightened);
        assert_eq!(weight_fracs_from_sb14(Some(&mk_sb14(DESIGN_M1_CHAIN))), WeightFracs::Tightened);
        assert_eq!(weight_fracs_from_sb14(Some(&mk_sb14(DESIGN_M1_CHAIN_DECLARED))), WeightFracs::Declared);
        assert_eq!(weight_fracs_from_sb14(Some(&mk_sb14(DESIGN_M1_STEP_DECLARED))), WeightFracs::Declared);
    }
}
