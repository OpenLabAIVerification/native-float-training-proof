//! The host reference of one finished layer, by capture field, and a stand-in
//! attention half that serves the host's x2 to the MLP half.
//!
//! Gate mode (`ZKML_FWDMOD_COMPARE`): the host forward has run and kept its
//! `LayerCapture`; `ForwardRun` runs the module on the same inputs and compares
//! every op output with these bytes. The host stays the separate-author reference.

use super::arena::{Alloc, Region};
use super::capture::{Field, Fracs};
use super::step::{Half, HalfOut, HostRef, PlanIo, RunErr};
use crate::gpu_pipeline::DeviceResident;
use crate::resident::model::faithful_inference::LayerCapture;
use std::collections::HashMap;

type B = crate::goldilocks::Goldilocks;

/// Host bytes by (field, index), little-endian u64 words as the device holds them.
#[derive(Default)]
pub struct HostLayerRef {
    map: HashMap<(Field, usize), Vec<u8>>,
}

fn words_of(d: &DeviceResident<B>) -> Option<Vec<u8>> {
    let w: Vec<u64> = match d.device_handle() {
        Some(h) => h.download_u64().ok()?,
        None => d.host_view().iter().map(|&x| crate::gpu_ntt::to_u64(x)).collect(),
    };
    Some(w.iter().flat_map(|x| x.to_le_bytes()).collect())
}

impl HostLayerRef {
    pub fn put(&mut self, f: Field, idx: usize, d: &DeviceResident<B>) {
        if let Some(b) = words_of(d) {
            self.map.insert((f, idx), b);
        }
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Every field the host capture holds as a resident buffer.
    pub fn from_capture(cap: &LayerCapture) -> Self {
        let mut r = Self::default();
        let a = &cap.attn_cap;
        r.put(Field::X, 0, &cap.x);
        r.put(Field::N1Wide, 0, &a.n1_wide);
        r.put(Field::N1Op, 0, &a.n1_op);
        r.put(Field::X2Wide, 0, &a.x2_wide);
        r.put(Field::X2, 0, &a.x2);
        r.put(Field::Attn, 0, &a.attn);
        for (g, k) in a.kv.iter().enumerate() {
            r.put(Field::KPre, g, &k.k_pre);
            r.put(Field::KRoped, g, &k.k_roped);
            r.put(Field::K, g, &k.k);
            r.put(Field::Kt, g, &k.kt);
            r.put(Field::VPre, g, &k.v_pre);
            r.put(Field::V, g, &k.v);
        }
        for (h, c) in a.heads.iter().enumerate() {
            r.put(Field::QPre, h, &c.q_pre);
            r.put(Field::QRoped, h, &c.q_roped);
            r.put(Field::Q, h, &c.q);
            r.put(Field::Scores, h, &c.scores);
            r.put(Field::Scaled, h, &c.scaled);
            r.put(Field::Exp, h, &c.exp);
            r.put(Field::Av, h, &c.av);
            r.put(Field::Num, h, &c.num);
            r.put(Field::AttnH, h, &c.attn_h);
            r.put(Field::AvNorm, h, &c.av_norm);
        }
        let m = &cap.mlp;
        r.put(Field::Xc, 0, &m.xc);
        r.put(Field::Normed, 0, &m.normed);
        if let Some(e) = m.normed_edge.as_ref() {
            r.put(Field::NormedOp, 0, &e.op);
        }
        r.put(Field::Gate, 0, &m.gate);
        r.put(Field::Up, 0, &m.up);
        r.put(Field::Silu, 0, &m.silu);
        r.put(Field::H, 0, &m.h);
        r.put(Field::HOp, 0, &m.h_op);
        r.put(Field::Out, 0, &m.out);
        r.put(Field::OutC, 0, &cap.out_c);
        r.put(Field::X3Wide, 0, &cap.x3_wide);
        r
    }
}

impl HostRef for HostLayerRef {
    fn host_bytes(&self, field: Field, idx: usize) -> Option<Vec<u8>> {
        self.map.get(&(field, idx)).cloned()
    }
}

/// Public exponents of a finished host layer, as `Fracs` (`known`, F1/F2 form).
/// `out_c`: the bf16 cast output's own frac (`ledger_bf16_frac`, format-derived),
/// which can differ from `out_target`.
pub fn fracs_of(cap: &LayerCapture, s_down: u32, down_bits: u32, out_c: impl FnOnce(u32) -> u32) -> Fracs {
    let a = &cap.attn_cap;
    let m = &cap.mlp;
    let e = m.normed_edge.as_ref();
    // sigma is the normed edge's scale shift; out_shift = (h - h_op) + sigma.
    let sigma = e.map_or(0, |e| e.frac as i64 - e.op_frac as i64);
    let shift = (m.h_frac as i64 - m.h_op_frac as i64) + sigma;
    let (out_wide, out_target) = zkml_reduction::resident::mlp::sound::out_cast_fracs(cap.out_frac, shift);
    Fracs {
        known: true,
        x: cap.x_frac,
        n1: a.n1_frac,
        v_pre: a.v_pre_frac,
        rope_out: a.rope_out_frac,
        attn: a.attn_frac,
        avn: a.avn_frac,
        xc: m.xc_frac,
        gate: m.gate_frac,
        h: m.h_frac,
        h_op: m.h_op_frac,
        out: cap.out_frac,
        out_wide,
        out_target,
        out_c: out_c(out_target),
        x3: cap.x3_frac,
        normed: e.map_or(0, |e| e.frac),
        normed_op: e.map_or(0, |e| e.op_frac),
        sigma,
        x2: m.xc_frac,
        s_down,
        down_bits,
    }
}

/// Stand-in for module A in gate mode: puts the HOST x2 (the bf16 cast words)
/// in the capture as `Field::X2` and hands the same cast x2 on as `x_out` (the
/// MLP residual adds the cast x2), so the MLP half runs from the host's
/// attention output.
pub struct HostAttnHalf {
    pub x2: Region,
    pub x2_wide: Region,
}

impl Half for HostAttnHalf {
    fn name(&self) -> &'static str {
        "attn.host_stand_in"
    }
    fn plan(&mut self, _a: &mut dyn Alloc, io: &mut PlanIo, _x_in: Region) -> Result<HalfOut, RunErr> {
        io.cap.put(Field::X2, 0, self.x2).map_err(|e| RunErr::Refused(format!("host attn: {e}")))?;
        // The MLP residual adds the bf16 CAST x2 (host: x3 = x2 + out_c), not x2_wide.
        let _ = self.x2_wide;
        Ok(HalfOut { ops: Vec::new(), x_out: self.x2 })
    }
}
