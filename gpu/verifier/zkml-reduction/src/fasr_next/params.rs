//! The parameter digest bytes `PD` of spec v1.2.1 9.2, field by field.

use super::fs::{CTX_PARAMS, FsChain, SPEC_MAJOR, SPEC_MINOR};

/// Statement versions (spec v1.3 S-V). The default is the v1.2.5 statement.
pub const STMT_V125: u8 = 2;
pub const STMT_V13: u8 = 3;
pub const STMT_V14: u8 = 4;

/// One quantizer registry entry (9.2 rows 5 and 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registry {
    pub ty: u8,
    pub grid: u8,
    pub tie: u8,
    pub zero: u8,
    pub sat_m: u32,
    pub sat_k: i32,
    /// `i32::MIN` = no FTZ edge.
    pub ftz: i32,
    pub f_min: u32,
    pub f_max: u32,
    /// `0x01` = "f + r", `0x02` = fixed.
    pub r_kind: u8,
    pub r: u32,
}

impl Registry {
    fn put(&self, b: &mut Vec<u8>) {
        b.extend_from_slice(&[self.ty, self.grid, self.tie, self.zero]);
        b.extend_from_slice(&self.sat_m.to_le_bytes());
        b.extend_from_slice(&self.sat_k.to_le_bytes());
        b.extend_from_slice(&self.ftz.to_le_bytes());
        b.extend_from_slice(&self.f_min.to_le_bytes());
        b.extend_from_slice(&self.f_max.to_le_bytes());
        b.push(self.r_kind);
        b.extend_from_slice(&self.r.to_le_bytes());
    }
}

/// The v1 registries: fp8 (PIERRE480, AWAY, Z1), bf16 (PIERRE_BF16, AWAY, Z1).
pub const FP8_V3: Registry = Registry {
    ty: 0x01,
    grid: 0x01,
    tie: 0x01,
    zero: 0x01,
    sat_m: 15,
    sat_k: 5,
    ftz: i32::MIN,
    f_min: 10,
    f_max: 53,
    r_kind: 0x01,
    r: 6,
};
/// OCP E4M3 (max 448, ties to even, NaN codes empty): legal only at `STMT_V13`.
pub const FP8_OCP448: Registry = Registry {
    ty: 0x01,
    grid: 0x02,
    tie: 0x02,
    zero: 0x01,
    sat_m: 7,
    sat_k: 6,
    ftz: i32::MIN,
    f_min: 10,
    f_max: 53,
    r_kind: 0x01,
    r: 6,
};
pub const BF16_V3: Registry = Registry {
    ty: 0x02,
    grid: 0x03,
    tie: 0x01,
    zero: 0x01,
    sat_m: 255,
    sat_k: 120,
    ftz: -14,
    f_min: 10,
    f_max: 53,
    r_kind: 0x02,
    r: 55,
};

/// Every field of `PD`, in order.
#[derive(Clone, Debug)]
pub struct ProofParams {
    /// `L, S, d, H, KV, d_h, d_ff`.
    pub dims: [u32; 7],
    /// `T, K, RT, reps, cast version, NMIN`.
    pub pcs: [u32; 6],
    pub fp8: Registry,
    pub bf16: Registry,
    pub wb: u32,
    pub req_dmb: u32,
    pub req_qb: u32,
    pub req_form: u8,
    /// `LB, HB, digit_bits, num_digits, frac_bits, out_frac_bits`.
    pub exp: [u32; 6],
    pub tab_exp_digest: [u8; 32],
    pub causal_block_depth: u32,
    pub pow_bits: u32,
    pub flags: u32,
    /// `STMT_V125` or `STMT_V13`; it is the `spec_minor` of `PD` and of init.
    pub stmt_version: u8,
}

impl ProofParams {
    pub fn pd_bytes(&self) -> Vec<u8> {
        let mut b = b"FASRPD".to_vec();
        b.extend_from_slice(&SPEC_MAJOR.to_le_bytes());
        b.extend_from_slice(&spec_minor(self.stmt_version).to_le_bytes());
        for v in self.dims.iter().chain(&self.pcs) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.fp8.put(&mut b);
        self.bf16.put(&mut b);
        b.extend_from_slice(&self.wb.to_le_bytes());
        b.extend_from_slice(&self.req_dmb.to_le_bytes());
        b.extend_from_slice(&self.req_qb.to_le_bytes());
        b.push(self.req_form);
        for v in &self.exp {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.tab_exp_digest);
        b.extend_from_slice(&self.causal_block_depth.to_le_bytes());
        b.extend_from_slice(&self.pow_bits.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        b
    }

    /// `param_digest = derive_key(params, PD)`.
    pub fn digest(&self) -> [u8; 32] {
        blake3::derive_key(CTX_PARAMS, &self.pd_bytes())
    }
}

/// The init and `PD` minor of a statement version; panics on any other value.
pub fn spec_minor(stmt_version: u8) -> u32 {
    match stmt_version {
        STMT_V125 => SPEC_MINOR,
        STMT_V13 => 3,
        STMT_V14 => 4,
        zkml_verifier::fasr_next::STMT_DEV => zkml_verifier::fasr_next::STMT_DEV as u32,
        zkml_verifier::fasr_next::STMT_DEV_C1B => zkml_verifier::fasr_next::STMT_DEV_C1B as u32,
        v => panic!("statement version {v} is not 2 (v1.2.5), 3 (v1.3) or 4 (v1.4)"),
    }
}

/// Is `field_id` legal for the new arguments under this statement version?
pub fn field_allowed(stmt_version: u8, field_id: u32) -> bool {
    match stmt_version {
        STMT_V125 => field_id == 0x474C0207,
        STMT_V13 => field_id == 0x474C0207 || field_id == 0x474C0307,
        STMT_V14 => field_id == 0x474C0307,
        zkml_verifier::fasr_next::STMT_DEV | zkml_verifier::fasr_next::STMT_DEV_C1B => field_id == 0x474C0307,
        _ => false,
    }
}

/// The v1.3 statement block `SB13` (spec v1.3 S-V.3), absorbed only at `STMT_V13`.
#[derive(Clone, Debug, PartialEq)]
pub struct StatementV13 {
    pub fp8: Registry,
    pub rope_theta: f64,
    /// `factor, low_freq_factor, high_freq_factor, original_max_position`; `None` = plain RoPE.
    pub llama3: Option<(f64, f64, f64, u32)>,
    pub weights_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub chat_template_sha256: [u8; 32],
    pub date_string: Vec<u8>,
    pub rope_table_digest: [u8; 32],
    pub silu_table_digest: [u8; 32],
}

impl StatementV13 {
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = b"FASRSB13".to_vec();
        b.extend_from_slice(&[STMT_V13, self.fp8.grid, self.fp8.tie]);
        b.extend_from_slice(&self.rope_theta.to_bits().to_le_bytes());
        match self.llama3 {
            None => b.extend_from_slice(&[0u8; 29]),
            Some((f, lo, hi, omp)) => {
                b.push(0x01);
                for x in [f, lo, hi] {
                    b.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                b.extend_from_slice(&omp.to_le_bytes());
            }
        }
        for d in [&self.weights_sha256, &self.tokenizer_sha256, &self.chat_template_sha256] {
            b.extend_from_slice(d);
        }
        b.extend_from_slice(&(self.date_string.len() as u64).to_le_bytes());
        b.extend_from_slice(&self.date_string);
        b.extend_from_slice(&self.rope_table_digest);
        b.extend_from_slice(&self.silu_table_digest);
        b
    }

    /// `SB14` (spec v1.4.1 11.1): magic `FASRSB14`, row 2 = 4, row 12 = the
    /// design byte `0x18` after row 11, row 13 = `n_g` (u16 LE; v1.4.3 pending).
    pub fn bytes14(&self, n_g: u16) -> Vec<u8> {
        self.bytes14_v(n_g, STMT_V14)
    }

    /// [`Self::bytes14`] with SB14 byte 8 = `ver` (4, or a DEV byte 0xF4 or 0xF5).
    pub fn bytes14_v(&self, n_g: u16, ver: u8) -> Vec<u8> {
        let mut b = self.bytes();
        b[..8].copy_from_slice(b"FASRSB14");
        b[8] = ver;
        b.push(0x18);
        b.extend_from_slice(&n_g.to_le_bytes());
        b
    }
}

/// The first event after init: nothing at `STMT_V125`, `global/statement` at
/// `STMT_V13` (`SB13`) and `STMT_V14` (`SB14`).
pub fn absorb_statement<F: FsChain>(ch: &mut F, stmt_version: u8, sb: Option<&StatementV13>) {
    // Version 4 binds `n_g`: a caller that forgets it must not absorb 1.
    assert!(zkml_verifier::fasr_next::base_version(stmt_version) != STMT_V14, "statement version 4 needs absorb_statement_ng (n_g is bound)");
    absorb_statement_ng(ch, stmt_version, sb, 1)
}

/// [`absorb_statement`] with the `SB14` row 13 `n_g` (read only at version 4).
pub fn absorb_statement_ng<F: FsChain>(ch: &mut F, stmt_version: u8, sb: Option<&StatementV13>, n_g: u16) {
    match (zkml_verifier::fasr_next::base_version(stmt_version), sb) {
        (STMT_V125, None) => {}
        (STMT_V13, Some(sb)) => ch.absorb(super::tags::GLOBAL_STATEMENT, &sb.bytes()),
        (STMT_V14, Some(sb)) => ch.absorb(super::tags::GLOBAL_STATEMENT, &sb.bytes14_v(n_g, stmt_version)),
        _ => panic!("statement version {stmt_version} with the wrong statement block"),
    }
}

/// Why a statement cannot start a chain (spec v1.3.1 S-V).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StmtError {
    /// Not 2 (v1.2.5) or 3 (v1.3).
    Version(u8),
    /// `field_id` not legal at this version.
    Field(u8, u32),
    /// `SB13` present at 2 or missing at 3.
    Block(u8),
    /// The fp8 grid of `SB13` row 3 is not `PD` row 5, or OCP448 at 2.
    Fp8,
}

/// The 1 way to start a proof chain from a statement (spec v1.3.1 S-V):
/// init with `spec_minor` from `pp.stmt_version`, then `SB13` at 3.
pub fn chain_for_statement(
    label: &[u8],
    hiding_policy: u8,
    field_id: u32,
    pp: &ProofParams,
    sb: Option<&StatementV13>,
) -> Result<super::fs::Blake3Chain, StmtError> {
    if zkml_verifier::fasr_next::base_version(pp.stmt_version) == STMT_V14 {
        // Version 4 binds `n_g`: use `chain_for_statement_ng`.
        return Err(StmtError::Block(STMT_V14));
    }
    chain_for_statement_ng(label, hiding_policy, field_id, pp, sb, 1)
}

/// [`chain_for_statement`] with the `SB14` row 13 `n_g` (version 4 only; 0 is refused).
pub fn chain_for_statement_ng(
    label: &[u8],
    hiding_policy: u8,
    field_id: u32,
    pp: &ProofParams,
    sb: Option<&StatementV13>,
    n_g: u16,
) -> Result<super::fs::Blake3Chain, StmtError> {
    if zkml_verifier::fasr_next::base_version(pp.stmt_version) == STMT_V14 && n_g == 0 {
        return Err(StmtError::Block(STMT_V14));
    }
    let v = pp.stmt_version;
    if v != STMT_V125 && v != STMT_V13 && zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
        return Err(StmtError::Version(v));
    }
    if !field_allowed(v, field_id) {
        return Err(StmtError::Field(v, field_id));
    }
    match (zkml_verifier::fasr_next::base_version(v), sb) {
        (STMT_V125, None) if pp.fp8.grid == FP8_OCP448.grid => return Err(StmtError::Fp8),
        (STMT_V125, None) => {}
        (STMT_V13 | STMT_V14, Some(s)) if (s.fp8.grid, s.fp8.tie) != (pp.fp8.grid, pp.fp8.tie) => {
            return Err(StmtError::Fp8);
        }
        (STMT_V14, Some(s)) if s.fp8.grid != FP8_OCP448.grid => return Err(StmtError::Fp8),
        (STMT_V13 | STMT_V14, Some(_)) => {}
        _ => return Err(StmtError::Block(v)),
    }
    let mut ch = super::fs::Blake3Chain::new_versioned(spec_minor(v), label, hiding_policy, field_id, &pp.digest());
    absorb_statement_ng(&mut ch, v, sb, n_g);
    Ok(ch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pp() -> ProofParams {
        ProofParams {
            dims: [16, 4096, 2048, 32, 8, 64, 8192],
            pcs: [342, 6, 24, 2, 3, 20],
            fp8: FP8_V3,
            bf16: BF16_V3,
            wb: 62,
            req_dmb: 32,
            req_qb: 31,
            req_form: 0x02,
            exp: [1, 2, 3, 4, 5, 6],
            tab_exp_digest: [9; 32],
            causal_block_depth: 3,
            pow_bits: 0,
            flags: 0x3F,
            stmt_version: STMT_V125,
        }
    }

    fn sb13() -> StatementV13 {
        StatementV13 {
            fp8: FP8_OCP448,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [1; 32],
            tokenizer_sha256: [2; 32],
            chat_template_sha256: [3; 32],
            date_string: b"26 Jul 2024".to_vec(),
            rope_table_digest: [4; 32],
            silu_table_digest: [5; 32],
        }
    }

    #[test]
    fn the_pd_layout_has_the_9_2_field_widths() {
        let b = pp().pd_bytes();
        // 6 + 8 + 28 + 24 + 2 x 29 + 4 + 9 + 24 + 32 + 8 + 4.
        assert_eq!(b.len(), 6 + 8 + 28 + 24 + 2 * 29 + 4 + 9 + 24 + 32 + 8 + 4);
        assert_eq!(&b[..6], b"FASRPD");
        assert_eq!(&b[66..70], &[0x01, 0x01, 0x01, 0x01], "fp8 registry bytes");
        assert_eq!(&b[78..82], &i32::MIN.to_le_bytes(), "fp8: no FTZ edge");
        assert_eq!(&b[b.len() - 4..], &0x3Fu32.to_le_bytes());
        let mut q = pp();
        q.pcs[3] = 1;
        assert_ne!(q.digest(), pp().digest(), "reps is bound");
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// The v1.2.5 bytes: PD digest and chain init at the test parameters.
    #[test]
    fn the_v125_pd_and_init_bytes_are_pinned() {
        let d = pp().digest();
        let s = super::super::fs::Blake3Chain::new(b"test", 0, 0x474C0207, &d);
        use super::super::fs::FsChain;
        assert_eq!(hex(&d), "cfc251dcb02ce54fa5b98d00b02cb22bd69fd3249819f7ba75aad907aa687df2", "PD digest at v1.2.5");
        assert_eq!(hex(&s.digest()), "3dbe1a0c06fd3266d02c40f296a65cbb45949fd0983bb8adb19a3797fef11980", "chain init at v1.2.5");
        let v = super::super::fs::Blake3Chain::new_versioned(2, b"test", 0, 0x474C0207, &d);
        assert_eq!(v.digest(), s.digest(), "new_versioned(2) is new");
        let mut a = v.clone();
        absorb_statement(&mut a, STMT_V125, None);
        assert_eq!(a.digest(), s.digest(), "v1.2.5 absorbs no statement block");
    }

    #[test]
    fn the_v13_statement_moves_pd_init_and_adds_one_absorb() {
        use super::super::fs::{Blake3Chain, FsChain};
        let mut q = pp();
        q.stmt_version = STMT_V13;
        assert_ne!(q.digest(), pp().digest(), "the version is in PD");
        assert_eq!(q.pd_bytes().len(), pp().pd_bytes().len(), "same PD layout");
        assert_eq!(&q.pd_bytes()[10..14], &3u32.to_le_bytes());
        let c2 = Blake3Chain::new_versioned(2, b"test", 0, 0x474C0307, &q.digest());
        let c3 = Blake3Chain::new_versioned(3, b"test", 0, 0x474C0307, &q.digest());
        assert_ne!(c2.digest(), c3.digest(), "the version is in init");
        let sb = sb13().bytes();
        assert_eq!(sb.len(), 8 + 3 + 8 + 29 + 96 + 8 + 11 + 64);
        assert_eq!(&sb[8..11], &[3, 0x02, 0x02]);
        let mut a = c3.clone();
        absorb_statement(&mut a, STMT_V13, Some(&sb13()));
        assert_ne!(a.digest(), c3.digest());
        let mut t = sb13();
        t.rope_theta = 10_000.0;
        let mut b = c3.clone();
        absorb_statement(&mut b, STMT_V13, Some(&t));
        assert_ne!(a.digest(), b.digest(), "theta is bound");
        let mut q4 = pp();
        q4.stmt_version = STMT_V13;
        q4.fp8 = FP8_OCP448;
        assert_ne!(q4.digest(), q.digest(), "the grid is in PD");
    }

    #[test]
    fn the_field_and_version_rules() {
        assert!(field_allowed(STMT_V125, 0x474C0207));
        assert!(!field_allowed(STMT_V125, 0x474C0307), "GF(p^3) needs v1.3");
        assert!(field_allowed(STMT_V13, 0x474C0307) && field_allowed(STMT_V13, 0x474C0207));
        assert!(field_allowed(STMT_V14, 0x474C0307) && !field_allowed(STMT_V14, 0x474C0207), "GF(p^3) only");
        assert!(!field_allowed(5, 0x474C0307));
        assert_eq!((spec_minor(STMT_V125), spec_minor(STMT_V13), spec_minor(STMT_V14)), (2, 3, 4));
        assert!(std::panic::catch_unwind(|| spec_minor(5)).is_err());
        let mut c = super::super::fs::Blake3Chain::new(b"t", 0, 0x474C0207, &[0; 32]);
        let r = std::panic::catch_unwind(move || absorb_statement(&mut c, STMT_V13, None));
        assert!(r.is_err(), "v1.3 without its block is refused");
    }

    #[test]
    fn chain_for_statement_checks_version_field_block_and_grid() {
        use super::super::fs::{Blake3Chain, FsChain};
        let d = pp().digest();
        let c2 = chain_for_statement(b"test", 0, 0x474C0207, &pp(), None).unwrap();
        assert_eq!(c2.digest(), Blake3Chain::new(b"test", 0, 0x474C0207, &d).digest(), "v1.2.5 bytes kept");
        let mut q = pp();
        q.stmt_version = STMT_V13;
        q.fp8 = FP8_OCP448;
        let c3 = chain_for_statement(b"test", 0, 0x474C0307, &q, Some(&sb13())).unwrap();
        let mut want = Blake3Chain::new_versioned(3, b"test", 0, 0x474C0307, &q.digest());
        absorb_statement(&mut want, STMT_V13, Some(&sb13()));
        assert_eq!(c3.digest(), want.digest());
        let e = |pp: &ProofParams, f: u32, sb: Option<&StatementV13>| chain_for_statement(b"test", 0, f, pp, sb).err();
        assert_eq!(e(&pp(), 0x474C0307, None), Some(StmtError::Field(2, 0x474C0307)));
        assert_eq!(e(&q, 0x474C0307, None), Some(StmtError::Block(3)));
        assert_eq!(e(&pp(), 0x474C0207, Some(&sb13())), Some(StmtError::Block(2)));
        let mut p480 = q.clone();
        p480.fp8 = FP8_V3;
        assert_eq!(e(&p480, 0x474C0307, Some(&sb13())), Some(StmtError::Fp8), "SB13 row 3 = PD row 5");
        let mut o2 = pp();
        o2.fp8 = FP8_OCP448;
        assert_eq!(e(&o2, 0x474C0207, None), Some(StmtError::Fp8), "OCP448 at version 2");
        let mut v5 = pp();
        v5.stmt_version = 5;
        assert_eq!(e(&v5, 0x474C0207, None), Some(StmtError::Version(5)));
    }

    #[test]
    fn version_4_wrappers_without_n_g_refuse_and_the_ng_forms_work() {
        use super::super::fs::{Blake3Chain, FsChain};
        let mut q = pp();
        q.stmt_version = STMT_V14;
        q.fp8 = FP8_OCP448;
        let e = chain_for_statement(b"test", 0, 0x474C0307, &q, Some(&sb13())).err();
        assert_eq!(e, Some(StmtError::Block(STMT_V14)), "no silent n_g = 1");
        let mut c = Blake3Chain::new_versioned(4, b"t", 0, 0x474C0307, &[0; 32]);
        assert!(std::panic::catch_unwind(move || absorb_statement(&mut c, STMT_V14, Some(&sb13()))).is_err());
        // The honest twin: the _ng forms bind n_g, and n_g changes the chain.
        let a = chain_for_statement_ng(b"test", 0, 0x474C0307, &q, Some(&sb13()), 1).unwrap();
        let b = chain_for_statement_ng(b"test", 0, 0x474C0307, &q, Some(&sb13()), 8).unwrap();
        assert_ne!(a.digest(), b.digest());
        // Versions 2 and 3 are unchanged.
        let mut q3 = pp();
        q3.stmt_version = STMT_V13;
        q3.fp8 = FP8_OCP448;
        assert!(chain_for_statement(b"test", 0, 0x474C0307, &q3, Some(&sb13())).is_ok());
    }

    #[test]
    fn tdev6_the_dev_transcript_differs_from_version_4_at_the_first_absorb() {
        use super::super::fs::Blake3Chain;
        use zkml_verifier::fasr_next::STMT_DEV;
        assert_eq!((spec_minor(STMT_V14), spec_minor(STMT_DEV)), (4, 0xF4));
        assert!(field_allowed(STMT_DEV, 0x474C0307) && !field_allowed(STMT_DEV, 0x474C0207));
        let b = sb13();
        let (b4, bf) = (b.bytes14_v(1, STMT_V14), b.bytes14_v(1, STMT_DEV));
        assert_eq!(b4.iter().zip(&bf).filter(|(x, y)| x != y).count(), 1, "byte 8 only");
        assert_eq!((b4[8], bf[8]), (4, 0xF4));
        let run = |v: u8, minor: u32| {
            let mut c = Blake3Chain::new_versioned(minor, b"tdev", 0, 0x474C0307, &[7; 32]);
            let init = c.digest();
            absorb_statement_ng(&mut c, v, Some(&b), 1);
            (init, c.digest())
        };
        let (i4, d4) = run(STMT_V14, 4);
        let (if_, df) = run(STMT_DEV, spec_minor(STMT_DEV));
        assert_ne!(i4, if_, "init differs: spec_minor 0xF4");
        assert_ne!(d4, df, "the statement absorb differs");
        // Control: the same inputs twice are equal (the compare can say equal).
        assert_eq!(run(STMT_DEV, 0xF4), (if_, df));
        // Mutant guard: a transcript at 0xF4 with minor 4 would share init with version 4.
        assert_eq!(run(STMT_DEV, 4).0, i4);
    }
}
