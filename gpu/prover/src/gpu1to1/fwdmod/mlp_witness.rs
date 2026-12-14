//! Module M's adapter: a finished layer's MLP regions as a `MlpHalfWitness`.
//!
//! `mlp_witness_from` builds the struct the proof reads from `LayerOut`:
//! device fields adopt a borrowed view of the arena (no copy, no free), host
//! `Vec` fields come from counted downloads of the code regions, and the
//! exponents come from the declared `Fracs`. F1 and F2 only (`Fracs.known`):
//! the F0 pass keeps the host forward and has no declared fracs to read.
//!
//! Sources by field (see the field table in `FWD4/STATE.txt`):
//!   device   xc, normed, normed_edge.op, gate, up, silu, h, h_op, out
//!   download xc_q (attn.x2_q), normed_edge.q (mlp.normed_q), h_q (mlp.h_q)
//!   fracs    xc_frac, gate_frac, h_frac, h_op_frac, normed_edge.frac/op_frac
//!   words    h_s (min block frac word), normed_edge.s (from the codes)
//!   public   table (the caller's SiLU table at gate_frac and sigma)
//! No module source (refused by name, tasks): the F0 pass; `h_s` on the reveal
//! arm (needs the per-block fracs, no capture field); `normed_edge.stats` is a
//! diagnostic no code reads, so only `n` is set.

use super::capture::Field;
use super::mlp::SC_H_MIN_FB;
use super::step::{LayerOut, RunErr};
use crate::bf16::Bf16;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use zkml_reduction::fp8::Fp8;
use crate::resident::mlp::sound::{MlpHalfWitness, NormedEdge, OperandEdgeStats};
use zkml_reduction::resident::mlp::sound::SiluIndexSpec;

type B = crate::goldilocks::Goldilocks;

/// Public inputs of one MLP half call that the arena does not hold.
pub struct MlpWitnessCfg<'a> {
    /// The caller's public SiLU table (`LayerWeights::silu_table`).
    pub silu_table: &'a [B],
    /// The h operand block size (`scale::operand_block(rows * d_ff)`).
    pub block: usize,
}

fn refused(what: impl std::fmt::Display) -> RunErr {
    RunErr::Refused(format!("mlp_witness: {what}"))
}

fn dev(out: &LayerOut, p: &mut GpuPipeline, f: Field) -> Result<DeviceResident<B>, RunErr> {
    let r = out.cap.get(f, 0).map_err(|e| refused(e))?;
    Ok(p.adopt_device(out.view(&r), Vec::new(), true))
}

fn codes(out: &LayerOut, f: Field) -> Result<Vec<u8>, RunErr> {
    let r = out.cap.get(f, 0).map_err(|e| refused(e))?;
    out.read(&r)
}

/// fp8 code bytes (sign 7, exp 6..3, mantissa 2..0) as `Fp8`.
pub fn fp8_of_codes(b: &[u8]) -> Vec<Fp8> {
    b.iter().map(|&c| Fp8 { sign: c >> 7 != 0, exp: (c >> 3) & 15, mantissa: c & 7 }).collect()
}

/// bf16 code words (2 bytes little endian: sign 15, exp 14..7, mantissa 6..0).
pub fn bf16_of_codes(b: &[u8]) -> Vec<Bf16> {
    b.chunks_exact(2)
        .map(|w| {
            let c = u16::from_le_bytes([w[0], w[1]]);
            Bf16 { sign: c >> 15 != 0, exp: ((c >> 7) & 0xff) as u8, mantissa: (c & 0x7f) as u8 }
        })
        .collect()
}

/// `h_s` on the committed arm: the spread to the lowest block frac plus the
/// fp8 alphabet width. The reveal arm needs the full block fracs: refused.
pub fn h_s_of(min_fb: u32, h_op_frac: u32, n_h: usize) -> Result<u32, RunErr> {
    let n_vars = n_h.trailing_zeros() as usize;
    if zkml_reduction::skel::silu_swap_on() || zkml_reduction::resident::mlp::sound::committed_h_arm(n_vars, h_op_frac) {
        Ok(zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&[min_fb], h_op_frac))
    } else {
        Err(refused("h_s on the reveal arm needs the per-block fracs (no capture field)"))
    }
}

/// `normed_edge.s`: the alphabet frac the ledger reads.
pub fn normed_s_of(q: &[Fp8]) -> u32 {
    if zkml_reduction::resident::mlp::sound::committed_normed_arm() {
        zkml_reduction::resident::model::sound::committed_alphabet_frac().get()
    } else {
        zkml_reduction::scale::quantized_frac(q).get()
    }
}

pub fn mlp_witness_from(
    out: &LayerOut,
    p: &mut GpuPipeline,
    cfg: &MlpWitnessCfg<'_>,
) -> Result<MlpHalfWitness, RunErr> {
    let f = out.cap.fracs;
    if !f.known {
        return Err(refused("F0 fracs are not declared (the host forward runs first)"));
    }
    let xc = dev(out, p, Field::Xc)?;
    let normed = dev(out, p, Field::Normed)?;
    let normed_edge = if out.cap.get(Field::NormedOp, 0).is_ok() {
        let q = fp8_of_codes(&codes(out, Field::NormedQ)?);
        let s = normed_s_of(&q);
        let stats = OperandEdgeStats { n: q.len(), ..Default::default() };
        Some(NormedEdge { op: dev(out, p, Field::NormedOp)?, q, frac: f.normed, op_frac: f.normed_op, s, stats })
    } else {
        None
    };
    let gate = dev(out, p, Field::Gate)?;
    let up = dev(out, p, Field::Up)?;
    let silu = dev(out, p, Field::Silu)?;
    let h = dev(out, p, Field::H)?;
    let h_op = dev(out, p, Field::HOp)?;
    let o = dev(out, p, Field::Out)?;
    let h_q = fp8_of_codes(&codes(out, Field::HQ)?);
    let xc_q = bf16_of_codes(&codes(out, Field::X2Q)?);
    let min_fb = out.scalars.get(SC_H_MIN_FB) as u32;
    let h_s = h_s_of(min_fb, f.h_op, h_q.len())?;
    let sigma = f.sigma;
    let table = zkml_reduction::resident::mlp::sound::public_gate_table(
        &zkml_reduction::resident::mlp::sound::silu_spec_of(cfg.silu_table, SiluIndexSpec { gate_frac: f.gate, gate_shift: sigma }),
        sigma,
    )
    .ok_or_else(|| refused("the public gate table is not derivable at this gate_shift"))?;
    Ok(MlpHalfWitness {
        xc,
        xc_q,
        xc_frac: f.xc,
        normed,
        normed_edge,
        gate,
        gate_frac: f.gate,
        up,
        silu,
        h,
        h_op,
        h_q,
        h_frac: f.h,
        h_op_frac: f.h_op,
        h_op_block: cfg.block,
        h_s,
        out: o,
        table,
    })
}

fn words(d: &DeviceResident<B>) -> Option<Vec<u64>> {
    match d.device_handle() {
        Some(h) => h.download_u64().ok(),
        None => Some(d.host_view().iter().map(|&x| crate::gpu_ntt::to_u64(x)).collect()),
    }
}

fn same_dev(a: &DeviceResident<B>, b: &DeviceResident<B>) -> bool {
    matches!((words(a), words(b)), (Some(x), Some(y)) if x == y)
}

fn fp8_bits(v: &[Fp8]) -> Vec<(bool, u8, u8)> {
    v.iter().map(|c| (c.sign, c.exp, c.mantissa)).collect()
}

/// The name of the first field in which two witnesses differ, `None` if equal.
/// Device fields compare by their words (a download per field: a gate check,
/// never on the proving path).
pub fn witness_diff(a: &MlpHalfWitness, b: &MlpHalfWitness) -> Option<&'static str> {
    let scalars: [(&'static str, i64, i64); 7] = [
        ("xc_frac", a.xc_frac as i64, b.xc_frac as i64),
        ("gate_frac", a.gate_frac as i64, b.gate_frac as i64),
        ("h_frac", a.h_frac as i64, b.h_frac as i64),
        ("h_op_frac", a.h_op_frac as i64, b.h_op_frac as i64),
        ("h_op_block", a.h_op_block as i64, b.h_op_block as i64),
        ("h_s", a.h_s as i64, b.h_s as i64),
        ("normed_edge.present", a.normed_edge.is_some() as i64, b.normed_edge.is_some() as i64),
    ];
    if let Some(x) = scalars.iter().find(|x| x.1 != x.2) {
        return Some(x.0);
    }
    if let (Some(x), Some(y)) = (&a.normed_edge, &b.normed_edge) {
        if (x.frac, x.op_frac, x.s) != (y.frac, y.op_frac, y.s) {
            return Some("normed_edge.frac/op_frac/s");
        }
        if fp8_bits(&x.q) != fp8_bits(&y.q) {
            return Some("normed_edge.q");
        }
        if !same_dev(&x.op, &y.op) {
            return Some("normed_edge.op");
        }
    }
    let devs: [(&'static str, &DeviceResident<B>, &DeviceResident<B>); 8] = [
        ("xc", &a.xc, &b.xc),
        ("normed", &a.normed, &b.normed),
        ("gate", &a.gate, &b.gate),
        ("up", &a.up, &b.up),
        ("silu", &a.silu, &b.silu),
        ("h", &a.h, &b.h),
        ("h_op", &a.h_op, &b.h_op),
        ("out", &a.out, &b.out),
    ];
    if let Some(x) = devs.iter().find(|x| !same_dev(x.1, x.2)) {
        return Some(x.0);
    }
    if fp8_bits(&a.h_q) != fp8_bits(&b.h_q) {
        return Some("h_q");
    }
    let bf = |v: &[Bf16]| v.iter().map(|c| (c.sign, c.exp, c.mantissa)).collect::<Vec<_>>();
    if bf(&a.xc_q) != bf(&b.xc_q) {
        return Some("xc_q");
    }
    let w = |v: &[B]| v.iter().map(|&x| crate::gpu_ntt::to_u64(x)).collect::<Vec<_>>();
    if w(&a.table.inputs) != w(&b.table.inputs) {
        return Some("table.inputs");
    }
    if w(&a.table.outputs) != w(&b.table.outputs) {
        return Some("table.outputs");
    }
    None
}

#[cfg(test)]
#[cfg(feature = "cuda_kernels")]
mod tests {
    use super::*;

    #[test]
    fn fp8_codes_round_trip_the_layout() {
        let v = fp8_of_codes(&[0b1_0111_101, 0, 0b0_0001_000]);
        assert_eq!((v[0].sign, v[0].exp, v[0].mantissa), (true, 0b0111, 0b101));
        assert_eq!((v[1].sign, v[1].exp, v[1].mantissa), (false, 0, 0));
        assert_eq!((v[2].exp, v[2].mantissa), (1, 0));
    }

    #[test]
    fn bf16_codes_are_little_endian_pairs() {
        let c: u16 = (1 << 15) | (0x7e << 7) | 0x25;
        let v = bf16_of_codes(&c.to_le_bytes());
        assert_eq!((v[0].sign, v[0].exp, v[0].mantissa), (true, 0x7e, 0x25));
    }
}
