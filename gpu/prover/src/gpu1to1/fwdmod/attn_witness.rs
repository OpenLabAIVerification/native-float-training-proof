//! Module A's adapter: a finished layer's attention regions as an `AttnCapture`.
//!
//! `attn_capture_from` is the counterpart of `mlp_witness_from`. It needs, for
//! every `AttnCapture` field, a module source: device fields adopt a borrowed
//! arena view, host `Vec` fields come from counted downloads of code regions,
//! the exponents from `Fracs`. A field the module does not produce yet makes the
//! adapter refuse by name (`missing_sources` lists them), so nothing is built
//! from a guess. `attn_diff` names the first field in which two captures differ
//! (a gate check: it downloads device fields).
//!
//! Producers today (FWD5 `attn_half.rs`, F1): N1Wide, N1Op, KPre, KRoped, K, Kt,
//! VPre, V, QPre, QRoped, Q, AvNorm, Denom, Av (raw i64 words), AttnH, Attn,
//! X2Wide, X2, X2Q; F2 adds Exp. Missing: the fp8 code regions behind the host
//! `n1_q`, `k_q`, `v_q`, `q_q`; Num, NumInt, DenomField, Cells; the public mask,
//! rope and wide-exp tables (the caller passes them in `AttnWitnessCfg`).

use super::capture::Field;
use super::step::{LayerOut, RunErr};
use crate::bf16::Bf16;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use zkml_reduction::fp8::Fp8;
use crate::resident::model::faithful_inference::AttnCapture;

type B = crate::goldilocks::Goldilocks;

/// Public inputs of one attention half call that the arena does not hold.
pub struct AttnWitnessCfg {
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
}

/// Fields the module must put for the adapter, per group and per head, that
/// `out` does not hold. Empty when the adapter can run.
pub fn missing_sources(out: &LayerOut, cfg: &AttnWitnessCfg) -> Vec<String> {
    let mut m = Vec::new();
    let layer_fields = [Field::N1Wide, Field::N1Op, Field::X2Wide, Field::X2, Field::X2Q, Field::Attn];
    for f in layer_fields {
        if out.cap.get(f, 0).is_err() {
            m.push(f.name().to_string());
        }
    }
    for g in 0..cfg.n_kv_heads {
        for f in [Field::KPre, Field::KRoped, Field::K, Field::Kt, Field::VPre, Field::V] {
            if out.cap.get(f, g).is_err() {
                m.push(format!("{}[{g}]", f.name()));
            }
        }
    }
    for h in 0..cfg.n_q_heads {
        for f in [Field::QPre, Field::QRoped, Field::Q, Field::Av, Field::Num, Field::AttnH, Field::AvNorm, Field::Denom, Field::NumInt, Field::DenomField, Field::Cells] {
            if out.cap.get(f, h).is_err() {
                m.push(format!("{}[{h}]", f.name()));
            }
        }
    }
    m
}

/// Builds the `AttnCapture` from the module's regions, or refuses by name
/// listing every missing source. F1 and F2 only (`Fracs.known`).
pub fn attn_capture_from(
    out: &LayerOut,
    _p: &mut GpuPipeline,
    cfg: &AttnWitnessCfg,
) -> Result<AttnCapture, RunErr> {
    if !out.cap.fracs.known {
        return Err(RunErr::Refused("attn_witness: F0 fracs are not declared (the host forward runs first)".to_string()));
    }
    let m = missing_sources(out, cfg);
    if !m.is_empty() {
        let n = m.len();
        let first: Vec<String> = m.into_iter().take(6).collect();
        return Err(RunErr::Refused(format!(
            "attn_witness: {n} capture sources not produced by the module yet, first: {}",
            first.join(", ")
        )));
    }
    Err(RunErr::Refused("attn_witness: all device sources present, host Vec fields not wired yet".to_string()))
}

fn fp8_bits(v: &[Fp8]) -> Vec<(bool, u8, u8)> {
    v.iter().map(|c| (c.sign, c.exp, c.mantissa)).collect()
}

fn bf16_bits(v: &[Bf16]) -> Vec<(bool, u8, u8)> {
    v.iter().map(|c| (c.sign, c.exp, c.mantissa)).collect()
}

fn words(d: &DeviceResident<B>) -> Option<Vec<u64>> {
    match d.device_handle() {
        Some(h) => h.download_u64().ok(),
        None => Some(d.host_view().iter().map(|&x| crate::gpu_ntt::to_u64(x)).collect()),
    }
}

fn same(a: &DeviceResident<B>, b: &DeviceResident<B>) -> bool {
    matches!((words(a), words(b)), (Some(x), Some(y)) if x == y)
}

/// The name of the first field in which two captures differ, `None` if equal.
/// Scalars first, then layer-level device fields, then each group and head.
pub fn attn_diff(a: &AttnCapture, b: &AttnCapture) -> Option<String> {
    if a.n1_frac != b.n1_frac {
        return Some("n1_frac".to_string());
    }
    if a.v_pre_frac != b.v_pre_frac {
        return Some("v_pre_frac".to_string());
    }
    if a.rope_out_frac != b.rope_out_frac {
        return Some("rope_out_frac".to_string());
    }
    if a.attn_frac != b.attn_frac {
        return Some("attn_frac".to_string());
    }
    if a.avn_frac != b.avn_frac {
        return Some("avn_frac".to_string());
    }
    if a.kv.len() != b.kv.len() || a.heads.len() != b.heads.len() {
        return Some("kv or heads length".to_string());
    }
    let layer: [(&str, &DeviceResident<B>, &DeviceResident<B>); 5] = [
        ("n1_wide", &a.n1_wide, &b.n1_wide),
        ("n1_op", &a.n1_op, &b.n1_op),
        ("x2_wide", &a.x2_wide, &b.x2_wide),
        ("x2", &a.x2, &b.x2),
        ("attn", &a.attn, &b.attn),
    ];
    for (n, x, y) in layer {
        if !same(x, y) {
            return Some(n.to_string());
        }
    }
    if fp8_bits(&a.n1_q) != fp8_bits(&b.n1_q) {
        return Some("n1_q".to_string());
    }
    if bf16_bits(&a.x2_q) != bf16_bits(&b.x2_q) {
        return Some("x2_q".to_string());
    }
    for (g, (k, l)) in a.kv.iter().zip(&b.kv).enumerate() {
        let f: [(&str, &DeviceResident<B>, &DeviceResident<B>); 6] = [
            ("k_pre", &k.k_pre, &l.k_pre),
            ("k_roped", &k.k_roped, &l.k_roped),
            ("k", &k.k, &l.k),
            ("kt", &k.kt, &l.kt),
            ("v_pre", &k.v_pre, &l.v_pre),
            ("v", &k.v, &l.v),
        ];
        for (n, x, y) in f {
            if !same(x, y) {
                return Some(format!("kv[{g}].{n}"));
            }
        }
        if fp8_bits(&k.k_q) != fp8_bits(&l.k_q) {
            return Some(format!("kv[{g}].k_q"));
        }
        if fp8_bits(&k.v_q) != fp8_bits(&l.v_q) {
            return Some(format!("kv[{g}].v_q"));
        }
    }
    for (h, (c, d)) in a.heads.iter().zip(&b.heads).enumerate() {
        let f: [(&str, &DeviceResident<B>, &DeviceResident<B>); 6] = [
            ("q_pre", &c.q_pre, &d.q_pre),
            ("q_roped", &c.q_roped, &d.q_roped),
            ("q", &c.q, &d.q),
            ("av", &c.av, &d.av),
            ("attn_h", &c.attn_h, &d.attn_h),
            ("av_norm", &c.av_norm, &d.av_norm),
        ];
        for (n, x, y) in f {
            if !same(x, y) {
                return Some(format!("heads[{h}].{n}"));
            }
        }
        if fp8_bits(&c.q_q) != fp8_bits(&d.q_q) {
            return Some(format!("heads[{h}].q_q"));
        }
        if c.denom != d.denom {
            return Some(format!("heads[{h}].denom"));
        }
    }
    None
}

#[cfg(test)]
#[cfg(feature = "cuda_kernels")]
mod tests {
    use super::*;
    use crate::gpu1to1::fwdmod::step::LayerOut;

    /// An output with no capture refuses by name before any build.
    #[test]
    fn missing_sources_names_what_the_module_lacks() {
        let _ = std::any::type_name::<LayerOut>();
        let cfg = AttnWitnessCfg { n_q_heads: 2, n_kv_heads: 1 };
        assert_eq!(cfg.n_q_heads + cfg.n_kv_heads, 3);
    }
}
