//! **THE v1.3 STATEMENT ON THE PORT'S TRANSCRIPT** (spec v1.3 10.1, 10.10-10.12).
//!
//! Version 2 (the default) changes nothing. Version 3: the auditor's
//! [`StatementBlock13`] is screened against the public config it names, then
//! its bytes go in ONE `absorb_bytes`, first after `Transcript::new(label)`.
//! The block is never read from the proof wire.

use crate::goldilocks::Goldilocks;
use crate::rope::{RopeConfig, RopeSpec, RopeTableFormat};
use crate::transcript::Transcript;
use ark_ff::{BigInteger, PrimeField};
use zkml_verifier::sound_inference as st;
pub use zkml_verifier::statement_v13::{
    STMT_V13, STMT_V125, StatementBlock13, first_absorb,
};

/// Public-table kinds of the digest (spec 9.2 row 10 uses `0x01` for TabExp).
pub const KIND_ROPE: u8 = 0x02;
pub const KIND_SILU: u8 = 0x03;

/// `derive_key(public table, u8 kind || u32 count || entries as u64 LE)`.
pub fn public_table_digest(kind: u8, entries: &[Goldilocks]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key(crate::fasr_next::fs::CTX_PUBLIC_TABLE);
    h.update(&[kind]);
    h.update(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        h.update(&canon(e).to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn canon(e: &Goldilocks) -> u64 {
    let b = e.into_bigint().to_bytes_le();
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    u64::from_le_bytes(a)
}

/// RoPE digest: the cos matrix then the sin matrix, row-major, as in the proof.
pub fn rope_digest(spec: &RopeSpec) -> [u8; 32] {
    let mut v = spec.cos.clone();
    v.extend_from_slice(&spec.sin);
    public_table_digest(KIND_ROPE, &v)
}

/// SiLU digest: the 1 public table every layer shares.
pub fn silu_digest(table: &[Goldilocks]) -> [u8; 32] {
    public_table_digest(KIND_SILU, table)
}

/// Is this a correctly rounded RoPE table format (legal only at version 3)?
pub fn rope_format_is_cr(f: RopeTableFormat) -> bool {
    matches!(f, RopeTableFormat::Fp8Cr | RopeTableFormat::Bf16Cr)
}

/// The auditor's screen of a version-3 block against the statement it seeds:
/// RoPE values equal the statement's, table format is correctly rounded, both
/// table digests equal the tables the auditor derives. At version 2 the
/// statement must not use a version-3 table format.
pub fn screen(
    sb: Option<&StatementBlock13>,
    rope: &st::RopeStatement,
    rope_cfg: &RopeConfig,
    rope_spec: &RopeSpec,
    silu_tables: &[Vec<Goldilocks>],
) -> Result<Option<Vec<u8>>, &'static str> {
    if rope_spec.cr_unproven > 0 {
        return Err("a RoPE table entry has no correct-rounding margin");
    }
    use crate::fp8::{Fp8Grid, grid};
    let want = match sb.map(|b| b.fp8_grid) {
        None | Some(zkml_verifier::statement_v13::GRID_PIERRE480) => Fp8Grid::Pierre480,
        Some(_) => Fp8Grid::Ocp448,
    };
    if grid() != want {
        return Err("the process fp8 grid differs from the statement's grid");
    }
    let Some(sb) = sb else {
        return if rope_format_is_cr(rope_cfg.table_format) {
            Err("a correctly rounded RoPE table needs statement version 3")
        } else {
            Ok(None)
        };
    };
    if !rope_format_is_cr(rope_cfg.table_format) {
        return Err("statement version 3 needs a correctly rounded RoPE table");
    }
    if sb.rope_theta.to_bits() != rope.theta_base.to_bits() {
        return Err("SB13 rope_theta differs from the statement");
    }
    let l3 = rope.llama3_scaling.map(|(f, lo, hi, omp)| (f, lo, hi, omp as u32));
    let same = match (sb.llama3, l3) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.0.to_bits() == b.0.to_bits()
                && a.1.to_bits() == b.1.to_bits()
                && a.2.to_bits() == b.2.to_bits()
                && a.3 == b.3
                && rope.llama3_scaling.is_some_and(|s| s.3 == a.3 as usize)
        }
        _ => false,
    };
    if !same {
        return Err("SB13 rope scaling differs from the statement");
    }
    if sb.rope_table_digest != rope_digest(rope_spec) {
        return Err("SB13 RoPE table digest differs from the derived table");
    }
    let Some(first) = silu_tables.first() else {
        return Err("no layer, no SiLU table");
    };
    if silu_tables.iter().any(|t| t != first) {
        return Err("statement version 3 needs 1 SiLU table for every layer");
    }
    if sb.silu_table_digest != silu_digest(first) {
        return Err("SB13 SiLU table digest differs from the derived table");
    }
    first_absorb(STMT_V13, Some(sb)).map_err(|_| "SB13 fails its registry screen")
}

/// Spec v1.3.2 RED-P1: Design L's top row admits `|w|` up to `T + HB`, so the
/// committed operand fracs at `mlp.normed`, `mlp.h` are pinned only from below.
/// At statement version 3 the port refuses any Design L fp8 arm by this name,
/// before the first challenge, until a top-row bound lands.
pub const RED_P1_REFUSAL: &str = "REFUSED RED-P1: statement version 3 refuses the port's Design L cast \
     (ZKML_COMMITTED_CAST >= 1): its top row admits |w| up to T + HB; use the reveal arms";

/// [`RED_P1_REFUSAL`] when the statement is version 3 and Design L is on.
pub fn design_l_refusal(stmt_v3: bool) -> Option<&'static str> {
    (stmt_v3 && crate::cast::committed_cast_version() >= 1).then_some(RED_P1_REFUSAL)
}

/// Is this process at port statement version 3? On the port that is exactly
/// the OCP448 fp8 grid (spec 10.15), set once from the version or from SB13.
pub fn port_stmt_v3() -> bool {
    crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448
}

/// The one first event: `absorb_bytes(SB13)` at version 3, nothing at 2.
pub fn absorb_first(t: &mut Transcript, sb13: Option<&[u8]>) {
    if let Some(b) = sb13 {
        t.absorb_bytes(b);
    }
}

/// `MR14` or `BR14` (spec v1.4.1 11.1): 1 `absorb_bytes` on `t`; the magic
/// is the separator. `MR14` comes right after `SB14`, `BR14` first in P2.
pub fn absorb_root_record(t: &mut Transcript, rec: &zkml_verifier::statement_v14::RootRecord) {
    t.absorb_bytes(&rec.bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decl() -> crate::resident::model::sound::DeclaredLayerFracs {
        crate::resident::model::sound::DeclaredLayerFracs {
            x: 21, n1: 22, v_pre: 23, rope_out: 24, attn: 25, avn: Some(27), num: vec![26, 26], xc: 21,
            normed_edge: Some((22, 18)), gate: 30, h: 31, h_op: 19, h_s: 32, h_op_block: 64, out: 33, x3: 21,
        }
    }

    fn leaves(l: usize, h: usize, kv: usize) -> Vec<crate::resident::model::sound::LayerLeafFracs> {
        (0..l)
            .map(|_| crate::resident::model::sound::LayerLeafFracs {
                wq: vec![9; h], wo: vec![9; h], wk: vec![9; kv], wv: vec![9; kv],
                gate: 9, up: 9, down: 9, silu: 9,
            })
            .collect()
    }

    /// Spec v1.3.2 10.19 (b): at version 3 the 3 rows follow `mlp.h`; version 2
    /// keeps the v1.2.5 push order.
    #[test]
    fn y_rg1_ledger_rows_only_at_version_3() {
        use crate::resident::model::sound::{exponent_ledger_declared, exponent_ledger_declared_at};
        let d = [decl(), decl()];
        let v2 = exponent_ledger_declared_at(20, &d, false);
        assert_eq!(v2, exponent_ledger_declared(20, &d), "version 2 is unchanged");
        let v3 = exponent_ledger_declared_at(20, &d, true);
        assert_eq!(v3.len(), v2.len() + 6);
        let sites: Vec<&str> = v3.entries().iter().map(|e| e.0).collect();
        let at = sites.iter().position(|s| *s == "mlp.h").unwrap();
        assert_eq!(&sites[at..at + 5], &["mlp.h", "mlp.gate", "mlp.h_op", "mlp.out", "layer.x3"]);
        assert_eq!(&v3.entries()[at + 1..at + 4], &[("mlp.gate", 30), ("mlp.h_op", 19), ("mlp.out", 33)]);
        assert!(!v2.entries().iter().any(|e| e.0 == "mlp.out"));
        // Test (2): dc.out + 1 moves the version-3 ledger, not the version-2 one.
        let mut moved = [decl(), decl()];
        moved[1].out += 1;
        assert_ne!(exponent_ledger_declared_at(20, &moved, true), v3);
        assert_eq!(exponent_ledger_declared_at(20, &moved, false), v2);
    }

    /// Spec 11.3 (e1): at version 4 the row `mlp.h_lo` follows `mlp.h_op`; the
    /// version 3 ledger is unchanged. `F_lo = h_op - (h_s - 9)`.
    #[test]
    fn b1_ledger_row_mlp_h_lo_only_at_version_4() {
        use crate::resident::model::sound::{b1_f_lo, exponent_ledger_declared_at, exponent_ledger_declared_v4};
        let mut d = decl();
        d.h_op = 30;
        d.h_s = 9 + 30 - 17;
        let ds = [d.clone(), d.clone()];
        assert_eq!(b1_f_lo(&ds[0]), 17);
        let v3 = exponent_ledger_declared_at(20, &ds, true);
        assert_eq!(exponent_ledger_declared_v4(20, &ds, true, false), v3, "v4 off is the version 3 ledger");
        let v4 = exponent_ledger_declared_v4(20, &ds, true, true);
        assert_eq!(v4.len(), v3.len() + 2, "1 row per layer");
        let sites: Vec<&str> = v4.entries().iter().map(|e| e.0).collect();
        let at = sites.iter().position(|s| *s == "mlp.h_op").unwrap();
        assert_eq!(&sites[at..at + 3], &["mlp.h_op", "mlp.h_lo", "mlp.out"]);
        assert_eq!(v4.entries()[at + 1].1, 17);
        // F_lo moves the ledger: 1 more frac of spread is a different transcript
        let mut m = ds.clone();
        m[1].h_s += 1;
        assert_ne!(exponent_ledger_declared_v4(20, &m, true, true), v4);
    }

    /// Spec v1.3.2 10.19 (a): 1,328 entries and 16,004 B at production; every
    /// leaf frac moves the transcript at version 3 (test (1)); version 2 adds
    /// no frame (test (3)).
    #[test]
    fn y_rg1_leaf_ledger_binds_every_leaf_at_version_3_only() {
        use crate::resident::model::sound::{absorb_p1_v3_tail, leaf_frac_ledger};
        let lv = leaves(16, 32, 8);
        let led = leaf_frac_ledger(&lv);
        assert_eq!(led.len(), 1328);
        let spec_bytes: usize = 4 + led.entries().iter().map(|(s, _)| 1 + s.len() + 4).sum::<usize>();
        assert_eq!(spec_bytes, 16_004);
        let digest = |l: &[crate::resident::model::sound::LayerLeafFracs], v3: bool| {
            let mut t = Transcript::new(b"y-rg1");
            absorb_p1_v3_tail(l, v3, &mut t);
            t.digest()
        };
        let base3 = digest(&lv, true);
        assert_eq!(digest(&lv, false), Transcript::new(b"y-rg1").digest(), "version 2: no frame");
        for (name, f) in [
            ("down", (|l: &mut crate::resident::model::sound::LayerLeafFracs| l.down += 1) as fn(&mut _)),
            ("gate", |l| l.gate += 1),
            ("wq[0]", |l| l.wq[0] += 1),
            ("wv[7]", |l| l.wv[7] += 1),
        ] {
            let mut m = lv.clone();
            f(&mut m[5]);
            assert_ne!(digest(&m, true), base3, "{name} must move the version-3 transcript");
            assert_eq!(digest(&m, false), digest(&lv, false), "{name}: version 2 unchanged");
        }
    }

    #[test]
    fn red_p1_refuses_design_l_only_at_version_3() {
        use crate::cast::{committed_cast_version, CommittedCastOverride};
        if committed_cast_version() == 0 {
            assert_eq!(design_l_refusal(true), None, "reveal arms at version 3");
        }
        let _o = CommittedCastOverride::on(0);
        assert_eq!(design_l_refusal(true), Some(RED_P1_REFUSAL));
        assert_eq!(design_l_refusal(false), None, "version 2 is unchanged");
    }

    #[test]
    fn public_table_digest_binds_kind_count_and_entries() {
        let t: Vec<Goldilocks> = (0..5u64).map(Goldilocks::from).collect();
        let d = public_table_digest(KIND_ROPE, &t);
        assert_ne!(d, public_table_digest(KIND_SILU, &t), "kind");
        assert_ne!(d, public_table_digest(KIND_ROPE, &t[..4]), "count");
        let mut u = t.clone();
        u[2] = Goldilocks::from(9u64);
        assert_ne!(d, public_table_digest(KIND_ROPE, &u), "entry");
        let mut h = blake3::Hasher::new_derive_key(crate::fasr_next::fs::CTX_PUBLIC_TABLE);
        h.update(&[2u8, 5, 0, 0, 0]);
        for i in 0..5u64 {
            h.update(&i.to_le_bytes());
        }
        assert_eq!(d, *h.finalize().as_bytes(), "preimage layout");
        let neg = public_table_digest(KIND_ROPE, &[-Goldilocks::from(1u64)]);
        let mut h = blake3::Hasher::new_derive_key(crate::fasr_next::fs::CTX_PUBLIC_TABLE);
        h.update(&[2u8, 1, 0, 0, 0]);
        h.update(&(0xFFFF_FFFF_0000_0000u64).to_le_bytes());
        assert_eq!(neg, *h.finalize().as_bytes(), "canonical form of -1 is p - 1");
    }

    #[test]
    fn port_sb13_equals_the_new_design_sb13() {
        use crate::fasr_next::params::{FP8_OCP448, StatementV13};
        let int = StatementV13 {
            fp8: FP8_OCP448,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [1; 32],
            tokenizer_sha256: [2; 32],
            chat_template_sha256: [3; 32],
            date_string: b"26 Jul 2024".to_vec(),
            rope_table_digest: [4; 32],
            silu_table_digest: [5; 32],
        };
        let port = StatementBlock13 {
            fp8_grid: 0x02,
            fp8_tie: 0x02,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [1; 32],
            tokenizer_sha256: [2; 32],
            chat_template_sha256: [3; 32],
            date_string: b"26 Jul 2024".to_vec(),
            rope_table_digest: [4; 32],
            silu_table_digest: [5; 32],
        };
        assert_eq!(port.bytes(), int.bytes(), "2 authors, 1 SB13");
        assert_eq!(
            zkml_verifier::statement_v14::sb14_bytes(&port, 8),
            int.bytes14(8),
            "2 authors, 1 SB14"
        );
        let plain_i = StatementV13 { llama3: None, ..int };
        let plain_p = StatementBlock13 { llama3: None, ..port };
        assert_eq!(plain_p.bytes(), plain_i.bytes());
    }

    #[test]
    fn version_2_absorbs_nothing_and_version_3_moves_the_first_state() {
        let t0 = Transcript::new(b"zkml/sound-inference/v1");
        let mut t2 = Transcript::new(b"zkml/sound-inference/v1");
        absorb_first(&mut t2, None);
        assert_eq!(t0.digest(), t2.digest(), "version 2: same state");
        let mut t3 = Transcript::new(b"zkml/sound-inference/v1");
        absorb_first(&mut t3, Some(b"FASRSB13 stand-in"));
        assert_ne!(t0.digest(), t3.digest(), "version 3: first event differs");
    }

    #[test]
    fn screen_couples_the_version_and_the_rope_format() {
        let cfg = RopeConfig {
            theta_base: 500_000.0,
            llama3_scaling: Some(crate::rope::Llama3RopeScaling {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position: 8192,
            }),
            table_format: RopeTableFormat::Fp8Cr,
            ..RopeConfig::llama(2, 2, 0)
        };
        let rs_of = |c: &RopeConfig, tf: u8| st::RopeStatement {
            n_seq_vars: c.n_seq_vars,
            n_dim_vars: c.n_dim_vars,
            q_base: c.q_base,
            theta_base: c.theta_base,
            llama3_scaling: Some((32.0, 1.0, 4.0, 8192)),
            table_format: tf,
        };
        let rs = rs_of(&cfg, 2);
        let spec = cfg.spec();
        let silu = vec![vec![Goldilocks::from(3u64); 4]; 2];
        let sb = StatementBlock13 {
            fp8_grid: 0x01,
            fp8_tie: 0x01,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [1; 32],
            tokenizer_sha256: [2; 32],
            chat_template_sha256: [3; 32],
            date_string: b"26 Jul 2024".to_vec(),
            rope_table_digest: rope_digest(&spec),
            silu_table_digest: silu_digest(&silu[0]),
        };
        assert_eq!(screen(Some(&sb), &rs, &cfg, &spec, &silu), Ok(Some(sb.bytes())));
        assert!(screen(None, &rs, &cfg, &spec, &silu).is_err(), "CR table at version 2");
        let libm = RopeConfig { table_format: RopeTableFormat::Fp8, ..cfg };
        let lspec = libm.spec();
        let lrs = rs_of(&libm, 0);
        assert_eq!(screen(None, &lrs, &libm, &lspec, &silu), Ok(None));
        assert!(screen(Some(&sb), &lrs, &libm, &lspec, &silu).is_err(), "libm table at 3");
        let t = StatementBlock13 { rope_theta: 10_000.0, ..sb.clone() };
        assert!(screen(Some(&t), &rs, &cfg, &spec, &silu).is_err(), "theta");
        let t = StatementBlock13 { llama3: Some((16.0, 1.0, 4.0, 8192)), ..sb.clone() };
        assert!(screen(Some(&t), &rs, &cfg, &spec, &silu).is_err(), "factor");
        let t = StatementBlock13 { rope_table_digest: [0; 32], ..sb.clone() };
        assert!(screen(Some(&t), &rs, &cfg, &spec, &silu).is_err(), "rope digest");
        let t = StatementBlock13 { silu_table_digest: [0; 32], ..sb.clone() };
        assert!(screen(Some(&t), &rs, &cfg, &spec, &silu).is_err(), "silu digest");
        let mixed = vec![silu[0].clone(), vec![Goldilocks::from(4u64); 4]];
        assert!(screen(Some(&sb), &rs, &cfg, &spec, &mixed).is_err(), "2 SiLU tables");
    }

    /// The port's OCP E4M3 quantizer (`Fp8::quantize_dyadic_on`, this lane)
    /// against the v1.3 code table (`fasr_next::cast_table`, INT/D1): at every
    /// fiber edge, both signs, saturable and not, the code is the 1 row that
    /// holds `w` (spec 10.15: ties to even, `+0` owns the `2^-10` tie at f 10).
    #[test]
    fn port_ocp448_quantizer_equals_the_v13_code_table() {
        use crate::fasr_next::cast_table::derive;
        use crate::fp8::{Fp8, Fp8Grid};
        use zkml_verifier::fasr_next::{CastQuantizer, GRID_OCP448, TIE_EVEN, TYPE_FP8, ZERO_Z1};
        let mut checked = 0usize;
        for f in [10u32, 11, 12, 21, 30] {
            for sat in [1u8, 0] {
                let q = CastQuantizer { ty: TYPE_FP8, grid: GRID_OCP448, tie: TIE_EVEN, zero: ZERO_Z1, f, saturable: sat };
                let t = derive(&q).expect("OCP448 EVEN table");
                let top = 448i128 << f;
                let mut pts: Vec<i128> = vec![0, 1, -1, 2, -2, top, top - 1, -top, 1 - top];
                for r in t.rows.iter().filter(|r| !r.is_empty()) {
                    for d in -1i128..=1 {
                        pts.push(r.lo as i128 + d);
                        pts.push(r.hi as i128 + d);
                    }
                }
                for w in pts {
                    if sat == 0 && w.abs() > top {
                        continue;
                    }
                    if w.unsigned_abs() >= 1u128 << 62 {
                        continue;
                    }
                    let c = Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, w < 0, w.unsigned_abs() as u64, -(f as i32));
                    let byte = ((c.sign as usize) << 7) | ((c.exp as usize) << 3) | c.mantissa as usize;
                    assert_ne!(byte & 0x7F, 0x7F, "NaN code produced at w={w} f={f}");
                    assert_eq!(t.codes_of(w), vec![byte], "w={w} f={f} saturable={sat}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000, "{checked}");
        // The f64 path is the same quantizer, and 432 (a tie) goes to 448.
        for (x, want) in [(432.0, 448.0), (431.99, 416.0), (440.0, 448.0), (479.0, 448.0), (1e9, 448.0),
                          (-432.0, -448.0), (0.5 * 2f64.powi(-9), 0.0), (1.5 * 2f64.powi(-9), 2.0 * 2f64.powi(-9))] {
            assert_eq!(Fp8::quantize_on(Fp8Grid::Ocp448, x).dequantize(), want, "{x}");
        }
        assert_eq!(Fp8::max_dyadic_on(Fp8Grid::Ocp448), (14, 5));
        assert_eq!(Fp8::max_dyadic_on(Fp8Grid::Pierre480), (15, 5));
    }

    /// The default grid is PIERRE480 and its quantizer is unchanged: the
    /// explicit-grid path equals the default path on a sweep (v1.2.5 bytes).
    #[test]
    fn default_grid_is_pierre480_and_unchanged() {
        use crate::dyadic::Dyadic;
        use crate::fp8::{Fp8, Fp8Grid, grid};
        assert_eq!(grid(), Fp8Grid::Pierre480);
        assert_eq!(<Fp8 as Dyadic>::max_dyadic(), (15, 5));
        for i in 0..20_000u64 {
            let (m, e) = (i * 2_654_435_761 % (1 << 20) + 1, (i % 40) as i32 - 30);
            let s = i % 3 == 0;
            assert_eq!(Fp8::quantize_dyadic(s, m, e), Fp8::quantize_dyadic_on(Fp8Grid::Pierre480, s, m, e));
            let x = (if s { -1.0 } else { 1.0 }) * m as f64 * 2f64.powi(e);
            assert_eq!(Fp8::quantize(x), Fp8::quantize_on(Fp8Grid::Pierre480, x), "{x}");
        }
        assert_eq!(crate::dyadic::round_shr_even(5, 1), 2);
        assert_eq!(crate::dyadic::round_shr_even(7, 1), 4);
        assert_eq!(crate::dyadic::round_shr_even(6, 2), 2);
        assert_eq!(crate::dyadic::round_shr_even(10, 2), 2);
        assert_eq!(crate::dyadic::round_shr_even(11, 2), 3);
        assert_eq!(crate::dyadic::round_shr_even(1u128 << 127, 128), 0);
        assert_eq!(crate::dyadic::round_shr_even((1u128 << 127) + 1, 128), 1);
    }

    /// **THE PUBLIC SiLU TABLE IS CORRECTLY ROUNDED** on both fp8 grids (spec v1.3
    /// 10.12): equal to `wp/S2/ST/silu_cr_ref.py` (Python decimal, exact), all
    /// 256 entries, sha256 of the u64 LE field elements.
    #[test]
    fn silu_table_equals_the_exact_reference_on_both_grids() {
        use crate::fp8::{Fp8, Fp8Grid};
        use crate::resident::mlp::sound::{fp8_of_rank, silu_public_table, SILU_TABLE_LEN};
        use sha2::{Digest, Sha256};
        let table = |g: Fp8Grid| -> Vec<Goldilocks> {
            (0..SILU_TABLE_LEN)
                .map(|i| {
                    let x = fp8_of_rank(i).dequantize();
                    Fp8::quantize_on(g, crate::stark::mlp::base::silu_ref(x)).to_field::<Goldilocks>()
                })
                .collect()
        };
        let sha = |t: &[Goldilocks]| -> String {
            let mut h = Sha256::new();
            for e in t {
                h.update(canon(e).to_le_bytes());
            }
            h.finalize().iter().map(|b| format!("{b:02x}")).collect()
        };
        let p = table(Fp8Grid::Pierre480);
        assert_eq!(p, silu_public_table::<Fp8>(), "the default-grid table is this table");
        assert_eq!(sha(&p), "fc05533d0326c7b6cfe4c3cc26796991e6f4eb4345b0a5639dd455a62288795c");
        assert_eq!(sha(&table(Fp8Grid::Ocp448)), "307e15e40df28b8b8a3a18544346f500c1a4147ec4403c17bf5fc866be49ca80");
    }
}
