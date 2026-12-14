//! **THE STATEMENT VERSION, PORT SIDE** (spec v1.3 10.1, S-V).
//!
//! `stmt_version` 2 is the v1.2.5 statement, retired for new proofs: nothing here adds
//! a byte to its transcript, its `.zkp` or its expectation file. Version 3 is
//! the v1.3 statement: the auditor holds an [`StatementBlock13`] (in its
//! expectation file, never in the proof), and both sides absorb its bytes
//! `SB13` once, first after the transcript is created from the label.
//!
//! Bytes (S-V.3 (c)): all integers LE, floats as IEEE-754 binary64 bits LE:
//! `"FASRSB13" || u8 3 || u8 grid || u8 tie || f64 theta || u8 kind ||
//! f64 factor || f64 low || f64 high || u32 omp || 32 weights || 32 tokenizer ||
//! 32 template || u64 len || date || 32 rope digest || 32 silu digest`,
//! with `kind = 0` writing 28 zero bytes. Length `216 + len(date)`.

use crate::statement_v14::{
    sb14_bytes_v, sb14_bytes_vd, sb14_from_bytes_for, DESIGN_M1, DESIGN_M1_CHAIN, DESIGN_M1_STEP, DESIGN_V14,
    NAME_LAYER_DESIGN, NAME_PORT_LIGERO, STMT_V14,
};
use crate::wire::{Reader, WireError};

/// The v1.2.5 statement (an absent field means it; retired for new proofs).
pub const STMT_V125: u8 = 2;
/// The v1.3 statement.
pub const STMT_V13: u8 = 3;
/// Magic of the block.
pub const SB13_MAGIC: &[u8; 8] = b"FASRSB13";
/// fp8 grid ids (spec 9.1): PIERRE480 and OCP E4M3.
pub const GRID_PIERRE480: u8 = 0x01;
pub const GRID_OCP448: u8 = 0x02;
/// Tie rules (spec 9.1): away from zero, to even.
pub const TIE_AWAY: u8 = 0x01;
pub const TIE_EVEN: u8 = 0x02;
/// Bound on `date_string` (a date, not a payload).
pub const DATE_MAX: usize = 64;

/// The v1.3 statement block `SB13`.
#[derive(Clone, Debug, PartialEq)]
pub struct StatementBlock13 {
    pub fp8_grid: u8,
    pub fp8_tie: u8,
    pub rope_theta: f64,
    /// `(factor, low_freq_factor, high_freq_factor, original_max_position)`.
    pub llama3: Option<(f64, f64, f64, u32)>,
    pub weights_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub chat_template_sha256: [u8; 32],
    pub date_string: Vec<u8>,
    pub rope_table_digest: [u8; 32],
    pub silu_table_digest: [u8; 32],
}

impl StatementBlock13 {
    /// The `SB13` bytes of S-V.3 (c).
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(216 + self.date_string.len());
        b.extend_from_slice(SB13_MAGIC);
        b.extend_from_slice(&[STMT_V13, self.fp8_grid, self.fp8_tie]);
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

    /// Inverse of [`Self::bytes`]; total, and refuses any non-canonical block.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &SB13_MAGIC[..] || r.u8()? != STMT_V13 {
            return Err(WireError::BadFraming);
        }
        let (fp8_grid, fp8_tie) = (r.u8()?, r.u8()?);
        let rope_theta = f64::from_bits(r.u64()?);
        let llama3 = match r.u8()? {
            0 => {
                if r.take(28)?.iter().any(|&x| x != 0) {
                    return Err(WireError::BadFraming);
                }
                None
            }
            1 => {
                let f = f64::from_bits(r.u64()?);
                let lo = f64::from_bits(r.u64()?);
                let hi = f64::from_bits(r.u64()?);
                Some((f, lo, hi, r.u32()?))
            }
            _ => return Err(WireError::BadFraming),
        };
        let (weights_sha256, tokenizer_sha256, chat_template_sha256) =
            (r.arr32()?, r.arr32()?, r.arr32()?);
        let n = r.u64()?;
        if n > DATE_MAX as u64 {
            return Err(WireError::BadFraming);
        }
        let date_string = r.take(n as usize)?.to_vec();
        let out = StatementBlock13 {
            fp8_grid,
            fp8_tie,
            rope_theta,
            llama3,
            weights_sha256,
            tokenizer_sha256,
            chat_template_sha256,
            date_string,
            rope_table_digest: r.arr32()?,
            silu_table_digest: r.arr32()?,
        };
        r.finish()?;
        if !out.shape_ok() {
            return Err(WireError::BadFraming);
        }
        Ok(out)
    }

    /// Registry screen: a known grid and tie pair, finite RoPE values, an
    /// ASCII date. The port proves PIERRE480 AWAY; the new design OCP448 EVEN.
    pub fn shape_ok(&self) -> bool {
        let grid_ok = matches!(
            (self.fp8_grid, self.fp8_tie),
            (GRID_PIERRE480, TIE_AWAY) | (GRID_OCP448, TIE_EVEN)
        );
        let rope_ok = self.rope_theta.is_finite()
            && self.rope_theta > 1.0
            && self.llama3.is_none_or(|(f, lo, hi, omp)| {
                f.is_finite() && lo.is_finite() && hi.is_finite() && f >= 1.0 && hi > lo
                    && lo > 0.0 && omp > 0
            });
        grid_ok
            && rope_ok
            && self.date_string.len() <= DATE_MAX
            && self.date_string.iter().all(|c| c.is_ascii() && !c.is_ascii_control())
    }
}

/// Field ids (spec 9.1): GF(p^2) and GF(p^3) over Goldilocks.
pub const FIELD_GL2: u32 = 0x474C_0207;
pub const FIELD_GL3: u32 = 0x474C_0307;
/// Magic of the auditor-held version record in an expectation file.
pub const SV_MAGIC: &[u8; 8] = b"FASRSV13";

/// Is `field_id` legal at this statement version (spec v1.3.1 S-V.3 (d))?
pub fn field_allowed(stmt_version: u8, field_id: u32) -> bool {
    match stmt_version {
        STMT_V125 => field_id == FIELD_GL2,
        STMT_V13 => field_id == FIELD_GL2 || field_id == FIELD_GL3,
        STMT_V14 => field_id == FIELD_GL3,
        crate::fasr_next::STMT_DEV | crate::fasr_next::STMT_DEV_C1B => field_id == FIELD_GL3,
        _ => false,
    }
}

/// **THE AUDITOR-HELD VERSION RECORD** (spec v1.3.1 S-V.1, S-V.2, field id):
/// `stmt_version`, `field_id` and the `SB13` block, never read from the proof.
/// Written by every v1.3 tool; a file without it (pre-v1.3 schema) means
/// version 2 at GF(p^2) with no block.
#[derive(Clone, Debug, PartialEq)]
pub struct StatementVersion {
    pub stmt_version: u8,
    pub field_id: u32,
    pub sb13: Option<StatementBlock13>,
    /// `SB14` row 13 (layers per deferred group): `Some` exactly at version 4.
    pub n_g: Option<u16>,
}

impl StatementVersion {
    /// The meaning of an absent record.
    pub fn v125() -> Self {
        StatementVersion { stmt_version: STMT_V125, field_id: FIELD_GL2, sb13: None, n_g: None }
    }

    /// `"FASRSV13" || u8 version || u32 field_id || u8 has_block || [SB13]`.
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = SV_MAGIC.to_vec();
        b.push(self.stmt_version);
        b.extend_from_slice(&self.field_id.to_le_bytes());
        match &self.sb13 {
            None => b.push(0),
            Some(sb) => {
                b.push(1);
                match crate::fasr_next::base_version(self.stmt_version) {
                    STMT_V14 => b.extend_from_slice(&sb14_bytes_v(sb, self.n_g.unwrap_or(0), self.stmt_version)),
                    _ => b.extend_from_slice(&sb.bytes()),
                }
            }
        }
        b
    }

    /// Inverse of [`Self::bytes`]; refuses a record that fails [`Self::screen`].
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &SV_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        let (stmt_version, field_id) = (r.u8()?, r.u32()?);
        let mut n_g = None;
        let sb13 = match r.u8()? {
            0 => {
                r.finish()?;
                None
            }
            1 => {
                let rest = r.take(r.remaining())?;
                Some(match crate::fasr_next::base_version(stmt_version) {
                    STMT_V14 => {
                        let (b, n) = sb14_from_bytes_for(rest, stmt_version)?;
                        n_g = Some(n);
                        b
                    }
                    _ => StatementBlock13::from_bytes(rest)?,
                })
            }
            _ => return Err(WireError::BadFraming),
        };
        let out = StatementVersion { stmt_version, field_id, sb13, n_g };
        out.screen().map_err(|_| WireError::BadFraming)?;
        Ok(out)
    }

    /// Version known, field legal at it, block present exactly at version 3.
    pub fn screen(&self) -> Result<(), &'static str> {
        if !field_allowed(self.stmt_version, self.field_id) {
            return Err("statement version and field id are not a legal pair");
        }
        if crate::fasr_next::base_version(self.stmt_version) == STMT_V14 {
            return first_absorb_v14_for(self.sb13.as_ref(), self.n_g, self.stmt_version).map(|_| ());
        }
        if self.n_g.is_some() {
            return Err("n_g (SB14 row 13) exists at statement version 4 only");
        }
        first_absorb(self.stmt_version, self.sb13.as_ref()).map(|_| ())
    }

    /// The port path proves the field of this build only (GF(p^2), or GF(p^3)
    /// under `field_k3`): any other auditor field id is a shape refusal before
    /// the first challenge (its `E` elements would not parse).
    pub fn port_ok(&self) -> Result<(), &'static str> {
        if let Some(name) = crate::fasr_next::dev_refusal(self.stmt_version) {
            return Err(name);
        }
        if crate::fasr_next::base_version(self.stmt_version) == STMT_V125 {
            return Err(crate::statement_v14::NAME_V2_RETIRED);
        }
        self.screen()?;
        // Version 4 has no port Ligero root: `skel::v4v::open_v4` refuses a
        // file that carries one (V-M1, site Shape).
        if self.field_id != FIELD_BUILD {
            return Err(if FIELD_BUILD == FIELD_GL2 {
                "this build proves GF(p^2) (field id 0x474C0207) only"
            } else {
                "this field_k3 build proves GF(p^3) (field id 0x474C0307) only"
            });
        }
        Ok(())
    }
}

/// The field id of this build's port path (`field_k3` = GF(p^3)).
pub const FIELD_BUILD: u32 = if cfg!(feature = "field_k3") { FIELD_GL3 } else { FIELD_GL2 };

/// Magic of the auditor-held layer-design record in an expectation file.
pub const LD_MAGIC: &[u8; 8] = b"FASRLD13";
/// Layer-design bits: the per-site skeleton stages, and the full new layer.
pub const LD_CAST: u8 = 0x01;
pub const LD_REQUANT: u8 = 0x02;
pub const LD_EXP: u8 = 0x04;
pub const LD_FULL: u8 = 0x08;
/// With `LD_FULL`: the layer's phase-1 columns on C2' (main commitment).
pub const LD_C2P: u8 = 0x10;
/// With `LD_FULL | LD_C2P`: the backward of 1 training step in the same
/// proof (TV M1, design `0x38`; DEV statement bytes 0xF4 and 0xF5 only).
pub const LD_BWD: u8 = 0x20;
/// With `LD_FULL | LD_C2P | LD_BWD | LD_CHAIN`: the Stage C optimizer step
/// (`DESIGN_M1_STEP = 0xF8`; DEV statement bytes 0xF4 and 0xF5 only).
pub const LD_OPT: u8 = 0x40;
/// With `LD_FULL | LD_C2P | LD_BWD`: the Stage B.2 chained backward section
/// (`TVBWDCH2`, design `0xB8`; DEV statement bytes 0xF4 and 0xF5 only).
pub const LD_CHAIN: u8 = 0x80;

/// **THE LAYER DESIGN** the auditor's statement fixes: which new-design
/// arguments replace the port's at their plug points. `0` is the port (the
/// meaning of an absent record). Never read from the proof or the prover's
/// environment; legal only at statement version 3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerDesign(pub u8);

impl LayerDesign {
    pub const PORT: LayerDesign = LayerDesign(0);

    pub fn is_port(&self) -> bool {
        self.0 == 0
    }

    /// The port or the full new-design layer. The per-site stages are the
    /// k = 2 walking skeleton v0, never a statement's design.
    pub fn screen(&self) -> Result<(), &'static str> {
        let all = LD_CAST | LD_REQUANT | LD_EXP | LD_FULL | LD_C2P | LD_BWD | LD_OPT | LD_CHAIN;
        if self.0 & !all != 0 {
            return Err("layer design has an unknown bit");
        }
        // 0xB9 and 0xF9 carry bit 0 as declared weight fracs: exact bytes only.
        if crate::fasr_next::is_declared_weight_fracs_design(self.0) {
            return Ok(());
        }
        if self.0 & LD_OPT != 0 && self.0 != DESIGN_M1_STEP {
            return Err("layer design `opt` needs `full`, `c2p`, `bwd` and `chain` and no other stage");
        }
        if self.0 & LD_CHAIN != 0 && self.0 != DESIGN_M1_CHAIN && self.0 != DESIGN_M1_STEP {
            return Err("layer design `chain` needs `full`, `c2p` and `bwd` and no other stage");
        }
        if self.0 & LD_BWD != 0 && self.0 != DESIGN_M1 && self.0 != DESIGN_M1_CHAIN && self.0 != DESIGN_M1_STEP {
            return Err("layer design `bwd` needs `full` and `c2p` and no other stage");
        }
        let d = self.0 & !(LD_BWD | LD_OPT | LD_CHAIN);
        if d & LD_C2P != 0 && d != LD_FULL | LD_C2P {
            return Err("layer design `c2p` needs `full` and no other stage");
        }
        if d & LD_FULL != 0 && d & !(LD_FULL | LD_C2P) != 0 {
            return Err("layer design `full` takes no other stage");
        }
        if d != 0 && d & LD_FULL == 0 {
            return Err("the per-site stages (k = 2 walking skeleton v0) are not a statement design; use full");
        }
        Ok(())
    }

    /// A new-design layer needs statement version 3 (lead ruling, 8 Nov).
    pub fn allowed_at(&self, stmt_version: u8) -> Result<(), &'static str> {
        if crate::fasr_next::base_version(stmt_version) == STMT_V14 {
            // Version 4: 0x18; bwd 0x38, chained 0xB8/0xB9, step 0xF8/0xF9 at DEV 0xF4/0xF5 only.
            let m1 = (self.0 == DESIGN_M1
                || crate::fasr_next::is_m1_chain_design(self.0)
                || crate::fasr_next::is_m1_step_design(self.0))
                && crate::fasr_next::is_part_f(stmt_version);
            return if self.0 == DESIGN_V14 || m1 { Ok(()) } else { Err(NAME_LAYER_DESIGN) };
        }
        self.screen()?;
        if self.0 & (LD_BWD | LD_OPT | LD_CHAIN) != 0 {
            return Err(NAME_LAYER_DESIGN);
        }
        if !self.is_port() && crate::fasr_next::base_version(stmt_version) != STMT_V13 {
            return Err("a new-design layer needs statement version 3, not the v1.2.5 statement");
        }
        Ok(())
    }

    /// `"FASRLD13" || u8 bits`.
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = LD_MAGIC.to_vec();
        b.push(self.0);
        b
    }

    /// Inverse of [`Self::bytes`]; a port record (0) is not written, so refused.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &LD_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        let d = LayerDesign(r.u8()?);
        r.finish()?;
        if d.is_port() || d.screen().is_err() {
            return Err(WireError::BadFraming);
        }
        Ok(d)
    }
}

/// The bytes absorbed first after the label: none at version 2, `SB13` at 3,
/// `SB14` at 4.
/// `Err` for any other value, or a version without (or with) its block.
pub fn first_absorb(
    stmt_version: u8,
    sb: Option<&StatementBlock13>,
) -> Result<Option<Vec<u8>>, &'static str> {
    match (stmt_version, sb) {
        (STMT_V125, None) => Ok(None),
        (STMT_V13, Some(b)) if b.shape_ok() => Ok(Some(b.bytes())),
        (STMT_V13, Some(_)) => Err("statement block fails its registry screen"),
        (STMT_V125, Some(_)) => Err("statement version 2 carries no statement block"),
        (STMT_V13, None) => Err("statement version 3 needs its statement block"),
        (STMT_V14, _) => Err("statement version 4 absorbs SB14: use first_absorb_v14"),
        _ => Err("statement version is not 2 (v1.2.5), 3 (v1.3) or 4 (v1.4)"),
    }
}

/// `SB14` for version 4: the block and `n_g` (row 13, `n_g >= 1`).
pub fn first_absorb_v14(sb: Option<&StatementBlock13>, n_g: Option<u16>) -> Result<Option<Vec<u8>>, &'static str> {
    first_absorb_v14_for(sb, n_g, STMT_V14)
}

/// The first absorbed bytes for any statement version: `SB14` with byte 8 =
/// the auditor's version at 4, 0xF4 and 0xF5, `SB13` at 3, none at 2.
pub fn first_absorb_any(ver: u8, sb: Option<&StatementBlock13>, n_g: Option<u16>) -> Result<Option<Vec<u8>>, &'static str> {
    if crate::fasr_next::base_version(ver) == STMT_V14 {
        first_absorb_v14_for(sb, n_g, ver)
    } else {
        Ok(sb.map(|b| b.bytes()))
    }
}

/// [`first_absorb_v14`] with SB14 byte 8 = `ver` (4 or a DEV byte, 0xF4 or 0xF5).
pub fn first_absorb_v14_for(sb: Option<&StatementBlock13>, n_g: Option<u16>, ver: u8) -> Result<Option<Vec<u8>>, &'static str> {
    match (sb, n_g) {
        (Some(b), Some(n)) if n >= 1 && b.shape_ok() && b.fp8_grid == GRID_OCP448 => Ok(Some(sb14_bytes_v(b, n, ver))),
        (Some(_), Some(0)) => Err("n_g is at least 1"),
        (Some(_), Some(_)) => Err("statement block fails its registry screen"),
        (_, None) => Err("statement version 4 needs n_g (SB14 row 13)"),
        (None, _) => Err("statement version 4 needs its statement block"),
    }
}

/// [`first_absorb_any`] with `SB14` row 12 = the design in force: `0x38` for
/// the bwd design, `0xB8`/`0xB9` for the chained bwd design, `0xF8`/`0xF9` for
/// the full step design (0xF4 and 0xF5 only), else the bytes of [`first_absorb_any`].
pub fn first_absorb_any_design(
    ver: u8,
    sb: Option<&StatementBlock13>,
    n_g: Option<u16>,
    design: LayerDesign,
) -> Result<Option<Vec<u8>>, &'static str> {
    if !design.is_port() {
        design.allowed_at(ver)?;
    }
    let m1 = design.0 == DESIGN_M1
        || crate::fasr_next::is_m1_chain_design(design.0)
        || crate::fasr_next::is_m1_step_design(design.0);
    if !m1 {
        return first_absorb_any(ver, sb, n_g);
    }
    first_absorb_v14_for(sb, n_g, ver)?;
    match (sb, n_g) {
        (Some(b), Some(n)) => Ok(Some(sb14_bytes_vd(b, n, ver, design.0))),
        _ => Err("statement version 4 needs its statement block and n_g"),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn tdev8_first_absorb_carries_the_auditor_version_byte_at_4_and_0xf4() {
        let sb = sample();
        let a4 = first_absorb_any(STMT_V14, Some(&sb), Some(2)).unwrap().unwrap();
        let af = first_absorb_any(crate::fasr_next::STMT_DEV, Some(&sb), Some(2)).unwrap().unwrap();
        assert_eq!(a4.len(), af.len());
        let diff: Vec<usize> = (0..a4.len()).filter(|&i| a4[i] != af[i]).collect();
        assert_eq!(diff, vec![8], "only SB14 byte 8 differs");
        assert_eq!((a4[8], af[8]), (STMT_V14, 0xF4));
        assert_eq!(first_absorb_any(STMT_V14, Some(&sb), Some(2)).unwrap().unwrap(), first_absorb_v14(Some(&sb), Some(2)).unwrap().unwrap());
        assert_eq!(first_absorb_any(STMT_V13, Some(&sb), None).unwrap(), Some(sb.bytes()));
        assert!(first_absorb_any(crate::fasr_next::STMT_DEV, Some(&sb), None).is_err());
        // Z2-A1: 0xF5 carries its own byte; only byte 8 differs from version 4.
        let a5 = first_absorb_any(crate::fasr_next::STMT_DEV_C1B, Some(&sb), Some(2)).unwrap().unwrap();
        let diff5: Vec<usize> = (0..a4.len()).filter(|&i| a4[i] != a5[i]).collect();
        assert_eq!((diff5, a5[8]), (vec![8], 0xF5));
        assert!(first_absorb_any(crate::fasr_next::STMT_DEV_C1B, Some(&sb), None).is_err());
    }

    pub(crate) fn sample() -> StatementBlock13 {
        StatementBlock13 {
            fp8_grid: GRID_OCP448,
            fp8_tie: TIE_EVEN,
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
    fn sb13_layout_length_and_round_trip() {
        let b = sample().bytes();
        assert_eq!(b.len(), 216 + 11, "spec S-V.3 (c): 227 B at an 11-byte date");
        assert_eq!(&b[..8], b"FASRSB13");
        assert_eq!(&b[8..11], &[3, 0x02, 0x02]);
        assert_eq!(&b[11..19], &500_000.0f64.to_bits().to_le_bytes());
        assert_eq!(b[19], 0x01);
        assert_eq!(&b[44..48], &8192u32.to_le_bytes());
        assert_eq!(StatementBlock13::from_bytes(&b).unwrap(), sample());
        let plain = StatementBlock13 { llama3: None, ..sample() };
        let pb = plain.bytes();
        assert_eq!(pb.len(), b.len());
        assert!(pb[19..48].iter().all(|&x| x == 0), "kind 0 writes 29 zero bytes");
        assert_eq!(StatementBlock13::from_bytes(&pb).unwrap(), plain);
    }

    #[test]
    fn sb13_decoder_refuses_non_canonical_blocks() {
        let b = sample().bytes();
        let mut v = b.clone();
        v[8] = 2;
        assert!(StatementBlock13::from_bytes(&v).is_err(), "version byte");
        let mut v = b.clone();
        v[9] = 0x01;
        assert!(StatementBlock13::from_bytes(&v).is_err(), "grid and tie mismatch");
        let mut v = b.clone();
        v.push(0);
        assert!(StatementBlock13::from_bytes(&v).is_err(), "trailing byte");
        assert!(StatementBlock13::from_bytes(&b[..b.len() - 1]).is_err(), "truncated");
        let mut z = StatementBlock13 { llama3: None, ..sample() }.bytes();
        z[30] = 1;
        assert!(StatementBlock13::from_bytes(&z).is_err(), "nonzero pad under kind 0");
    }

    #[test]
    fn first_absorb_rules() {
        assert_eq!(first_absorb(STMT_V125, None), Ok(None));
        assert_eq!(first_absorb(STMT_V13, Some(&sample())), Ok(Some(sample().bytes())));
        assert!(first_absorb(STMT_V13, None).is_err());
        assert!(first_absorb(STMT_V125, Some(&sample())).is_err());
        assert!(first_absorb(4, None).is_err());
        let bad = StatementBlock13 { fp8_tie: TIE_AWAY, ..sample() };
        assert!(first_absorb(STMT_V13, Some(&bad)).is_err());
    }

    #[test]
    fn version_record_round_trips_and_screens() {
        let v2 = StatementVersion::v125();
        assert_eq!(StatementVersion::from_bytes(&v2.bytes()).unwrap(), v2);
        let v3 = StatementVersion { stmt_version: STMT_V13, field_id: FIELD_GL2, sb13: Some(sample()), n_g: None };
        assert_eq!(StatementVersion::from_bytes(&v3.bytes()).unwrap(), v3);
        let g3 = StatementVersion { field_id: FIELD_GL3, ..v3.clone() };
        if FIELD_BUILD == FIELD_GL2 {
            assert!(v3.port_ok().is_ok());
            assert_eq!(v2.port_ok(), Err(crate::statement_v14::NAME_V2_RETIRED));
            assert!(g3.screen().is_ok() && g3.port_ok().is_err(), "GF(p^3) is legal at 3, not on a k = 2 port");
        } else {
            assert!(v3.port_ok().is_err() && v2.port_ok().is_err(), "a field_k3 build refuses GF(p^2)");
            assert!(g3.port_ok().is_ok(), "a field_k3 build proves GF(p^3) at version 3");
        }
        let bad = StatementVersion { field_id: FIELD_GL3, ..v2.clone() };
        assert!(bad.screen().is_err() && StatementVersion::from_bytes(&bad.bytes()).is_err());
        let nob = StatementVersion { sb13: None, ..v3.clone() };
        assert!(StatementVersion::from_bytes(&nob.bytes()).is_err(), "version 3 without its block");
        let mut tail = v2.bytes();
        tail.push(0);
        assert!(StatementVersion::from_bytes(&tail).is_err(), "trailing byte");
        assert!(!field_allowed(4, FIELD_GL2));
    }

    #[test]
    fn layer_design_record_round_trips_and_needs_version_3() {
        let full = LayerDesign(LD_FULL);
        assert_eq!(full.bytes(), b"FASRLD13\x08".to_vec());
        assert_eq!(LayerDesign::from_bytes(&full.bytes()).unwrap(), full);
        let sites = LayerDesign(LD_CAST | LD_EXP);
        assert!(LayerDesign::from_bytes(&sites.bytes()).is_err(), "per-site v0 stages");
        assert!(LayerDesign::from_bytes(&LayerDesign(LD_REQUANT).bytes()).is_err());
        assert!(LayerDesign::from_bytes(&LayerDesign::PORT.bytes()).is_err(), "port is the absent record");
        assert!(LayerDesign::from_bytes(&LayerDesign(LD_FULL | LD_CAST).bytes()).is_err(), "full is alone");
        assert!(LayerDesign::from_bytes(&LayerDesign(0x10).bytes()).is_err(), "unknown bit");
        let mut tail = full.bytes();
        tail.push(0);
        assert!(LayerDesign::from_bytes(&tail).is_err(), "trailing byte");
        let mut magic = full.bytes();
        magic[0] ^= 1;
        assert!(LayerDesign::from_bytes(&magic).is_err(), "magic");
        let c2p = LayerDesign(LD_FULL | LD_C2P);
        assert_eq!(LayerDesign::from_bytes(&c2p.bytes()).unwrap(), c2p);
        assert!(LayerDesign::from_bytes(&LayerDesign(LD_C2P).bytes()).is_err(), "c2p needs full");
        assert!(c2p.allowed_at(STMT_V125).is_err() && c2p.allowed_at(STMT_V13).is_ok());
        assert!(full.allowed_at(STMT_V13).is_ok());
        assert!(full.allowed_at(STMT_V125).is_err(), "new design under the v1.2.5 statement");
        assert!(sites.allowed_at(STMT_V125).is_err() && sites.allowed_at(STMT_V13).is_err());
        assert!(LayerDesign::PORT.allowed_at(STMT_V125).is_ok() && LayerDesign::PORT.allowed_at(STMT_V13).is_ok());
    }
}
