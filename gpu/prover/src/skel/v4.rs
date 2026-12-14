//! Statement version 4 driver, proof-end side (spec v1.4.4 candidate 11.4,
//! 11.5): the registered layouts `PE(1, S, L)`, the claim sink `Lambda` of
//! the model (oracle 5) and boundary (oracle 6) slots, the root records
//! `MR14` / `BR14` and the proof-end opening `O_end` through the GPU API.
//!
//! The layers fill the sink; nothing here reads the port's Ligero weights.

use zkml_reduction::fasr_next::c2p::pcs::{Claim, Subcube};
use zkml_reduction::goldilocks::Goldilocks3 as E;
use zkml_verifier::statement_v14::{RootKind, RootRecord, MODE_7, MODE_OPEN};

use crate::resident::model::faithful_inference::InferenceDims;

/// May a version-4 file be written when the in-process mirror says not
/// verified? Only with the debug flag `ZKML_V4_WRITE_UNVERIFIED=1`.
pub fn write_unverified_allowed(verified: bool, v4: bool, flag: Option<&str>) -> bool {
    verified || (v4 && flag == Some("1"))
}

/// Oracle ids of `O_end` (11.4 (d)).
pub const ORACLE_MODEL: u32 = 5;
pub const ORACLE_BOUNDARY: u32 = 6;
/// Pads per row of a mode-7 commitment: the 1 source is the prover crate.
fn pads_m7(oracle: u32) -> u64 {
    zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(oracle) as u64
}
/// Refusal name of a proof-end layout whose dims differ from the dims of the
/// statement (`PD`: `L, S, d, H, KV, d_h, d_ff`).
pub const NAME_PE_DIMS: &str = "proof-end layout dims differ from the statement dims (PD)";
/// Most layers of 1 layout (`C2P_MAIN(l)` has 8 layer bits).
const MAX_END_LAYERS: usize = 256;
/// Largest `log_size` of 1 slot this driver derives (oracle sizes stay below 2^41).
const MAX_SLOT_LOG: u32 = 40;

/// 1 slot of oracle 5 or 6: cells `[offset, offset + 2^log_size)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndSlot {
    pub oracle: u32,
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

fn ceil_log2(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

/// A registered proof-end layout (11.4 (a), (c), (l)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndLayout {
    pub layers: u32,
    pub seq: u32,
    pub slots: Vec<EndSlot>,
    /// `(log_n, log_m)` of oracles 5 and 6.
    pub model: (u32, u32),
    pub boundary: (u32, u32),
    /// The model dims the slots derive from (`None` only in test fixtures).
    pub dims: Option<InferenceDims>,
    /// Oracle 6 also holds the backward slots (`g_*`, `tgt`, `drms_dot_*`).
    pub bwd: bool,
    /// Oracle 5 holds the norm gains (G-b); with `bwd`, oracle 6 holds their gradients.
    pub gains: bool,
}

/// The dims of the registered 1B layouts `PE(1, S, L)` (Llama 3.2 1B shape).
pub fn dims_1b(seq: u32, layers: u32) -> InferenceDims {
    InferenceDims {
        n_layers: layers as usize,
        n_s_vars: ceil_log2(seq as u64) as usize,
        n_model_vars: 11,
        n_ff_vars: 13,
        n_dim_vars: 6,
        n_q_heads: 32,
        n_kv_heads: 8,
        n_vocab_vars: 17,
    }
}

/// The dims of Llama Nano 8M: `d` 256, `d_ff` 1024, 4 q heads, 1 kv head,
/// `d_h` 64, vocab 4096 (the spec table 1.1 of TV M1).
pub fn dims_nano(seq: u32, layers: u32) -> InferenceDims {
    InferenceDims {
        n_layers: layers as usize,
        n_s_vars: ceil_log2(seq as u64) as usize,
        n_model_vars: 8,
        n_ff_vars: 10,
        n_dim_vars: 6,
        n_q_heads: 4,
        n_kv_heads: 1,
        n_vocab_vars: 12,
    }
}

/// `L, S, d, H, KV, d_h, d_ff` of `PD` (`ProofParams.dims`) for these dims.
pub fn pd_dims(d: &InferenceDims) -> [u32; 7] {
    [d.n_layers as u32, d.s() as u32, d.dm() as u32, d.n_q_heads as u32, d.n_kv_heads as u32, d.dh() as u32, d.df() as u32]
}

/// Name of the slot of a gradient: `g_embedding`, `g_gate_3`, `g_final_norm`.
/// `kind` is a weight kind (`gate`, `up`, `down`, `wq`, `wo`, `wk`, `wv`) or a
/// gain (`attn_norm`, `mlp_norm`) with `Some(layer)`; `embedding` and
/// `final_norm` take `None`.
pub fn grad_slot_name(kind: &str, layer: Option<u32>) -> String {
    match layer {
        Some(l) => format!("g_{kind}_{l}"),
        None => format!("g_{kind}"),
    }
}

impl EndLayout {
    /// `PE(batch, seq, layers)` at the 1B shape: only the layouts of the
    /// verifier's list (`c2p_verify::pe_shapes`) are registered; any other is
    /// refused by name. An exact wrapper of [`EndLayout::pe_dims`] at
    /// [`dims_1b`]; other dims go through [`EndLayout::pe_dims_registered`].
    pub fn pe(batch: u32, seq: u32, layers: u32) -> Result<EndLayout, String> {
        let reg = zkml_reduction::fasr_next::c2p_verify::pe_shapes((batch, seq, layers));
        if reg.is_none() {
            return Err(format!("proof-end layout PE({batch}, {seq}, {layers}) is not registered"));
        }
        let lay = EndLayout::pe_dims(&dims_1b(seq, layers), false)?;
        if reg != Some((lay.model, lay.boundary)) {
            return Err(format!(
                "proof-end layout PE({batch}, {seq}, {layers}) is registered for other dims than the 1B shape; use EndLayout::pe_dims_registered"
            ));
        }
        Ok(lay)
    }

    /// The layout of these dims, as the verifier registry holds it
    /// (`bwd` takes the gains with it: the M1 step of the registry).
    pub fn pe_dims_registered(dims: &InferenceDims, bwd: bool) -> Result<EndLayout, String> {
        EndLayout::pe_dims_registered_opts(dims, bwd, bwd)
    }

    /// [`EndLayout::pe_dims_registered`] with the gains chosen apart from `bwd`
    /// (rung C3 of the spec is `bwd` without gains). Both shapes must equal the
    /// registry entry of `(1, S, L)` at these options; else refused by name.
    pub fn pe_dims_registered_opts(dims: &InferenceDims, bwd: bool, gains: bool) -> Result<EndLayout, String> {
        EndLayout::pe_dims_registered_ex(dims, bwd, gains, false)
    }

    /// [`EndLayout::pe_dims_registered_opts`] with `chain = true` for Stage B.2
    /// (`PeOpts::M1_BWD_CHAIN`, 130 Oracle-6 slots, `o6_msc_base = 4,718,592` at Nano).
    pub fn pe_dims_registered_ex(dims: &InferenceDims, bwd: bool, gains: bool, chain: bool) -> Result<EndLayout, String> {
        use zkml_reduction::fasr_next::c2p_verify::v4::{pe_shapes_opts, PeOpts, PeOptsEx};
        if chain && (!bwd || !gains) {
            return Err("proof-end layout: M1_BWD_CHAIN requires both bwd and gains".into());
        }
        let lay = EndLayout::pe_dims_opts_ex(dims, bwd, gains, chain)?;
        let (s, l) = (lay.seq, lay.layers);
        let opts = PeOptsEx { pe: PeOpts { bwd, gains }, chain };
        let reg = pe_shapes_opts((1, s, l), opts);
        if reg != Some((lay.model, lay.boundary)) {
            return Err(match reg {
                None => format!("proof-end layout PE(1, {s}, {l}) is not registered (bwd {bwd}, gains {gains}, chain {chain})"),
                Some(r) => format!(
                    "proof-end layout PE(1, {s}, {l}) is not registered for these dims: registry {r:?}, derived {:?}",
                    (lay.model, lay.boundary)
                ),
            });
        }
        Ok(lay)
    }

    /// Every slot log, offset and shape of `dims` (11.4 (b), (c), (l)), for any
    /// Llama 3.2 shape; `bwd` adds the oracle-6 slots of the backward pass
    /// (TV M1 spec 2.5) and, as in the registry's `M1_BWD`, the norm gains of
    /// oracle 5 (`bwd` implies gains). No registry check: see
    /// [`EndLayout::pe_dims_registered`]. [`EndLayout::pe_dims_opts`] takes
    /// the gains apart.
    ///
    /// Oracle 5 (model), in order: `embedding`, `unembedding` (`2^(nv+nm)`
    /// each), then layer-major per group `gate_l, up_l, down_l` (`2^(nm+nf)`),
    /// `wq_l, wo_l` (`2^(nm+nd+ceil_log2 H)`), `wk_l, wv_l` (the same with KV);
    /// with gains, then `attn_norm_l, mlp_norm_l` per layer and `final_norm`
    /// (`2^nm` each).
    ///
    /// Oracle 6 (boundary), listed in this order and sorted by decreasing size
    /// (the listed order decides ties): `x0` (`2^(ns+nm)`), `rowscale_mult` 19,
    /// `msc` 18, `logit_col_0..4` (`2^nv`), `logit_limb_mult` 15,
    /// `rowscale_vec_0..2L` (`2^ns`); with `bwd`, then `g_embedding`
    /// (`2^(nv+nm)`), the gradients in the order of oracle 5 (`g_gate_l`,
    /// `g_up_l`, `g_down_l`, then `g_wq_l`, `g_wo_l`, then `g_wk_l`, `g_wv_l`),
    /// `g_attn_norm_l`, `g_mlp_norm_l` per layer and `g_final_norm` (`2^nm`;
    /// with gains only), `tgt` (`2^(ns+nv)`) and `drms_dot_0..2L` (`2^ns`).
    /// With `bwd` the sort moves the forward slots, so `msc_base` differs from
    /// the forward layout. Shapes use the mode-7 pads of each oracle
    /// (`pad_coeffs_e`), as the registry does.
    pub fn pe_dims(dims: &InferenceDims, bwd: bool) -> Result<EndLayout, String> {
        EndLayout::pe_dims_opts(dims, bwd, bwd)
    }

    /// [`EndLayout::pe_dims`] with `gains` chosen apart from `bwd`.
    pub fn pe_dims_opts(dims: &InferenceDims, bwd: bool, gains: bool) -> Result<EndLayout, String> {
        EndLayout::pe_dims_opts_ex(dims, bwd, gains, false)
    }

    /// [`EndLayout::pe_dims_opts`] with `chain = true` adding the 11 Stage B.2
    /// oracle-6 slots (`grad_x_1..=L`, `dlogits`, `normed_final`, `ce_probs`).
    pub fn pe_dims_opts_ex(dims: &InferenceDims, bwd: bool, gains: bool, chain: bool) -> Result<EndLayout, String> {
        if chain && !bwd {
            return Err("proof-end layout: chain slots require bwd".into());
        }
        let d = dims;
        if d.n_layers == 0 || d.n_layers > MAX_END_LAYERS {
            return Err(format!("proof-end layout: {} layers (1 to {MAX_END_LAYERS})", d.n_layers));
        }
        if d.n_q_heads == 0 || d.n_kv_heads == 0 || d.n_q_heads % d.n_kv_heads != 0 {
            return Err(format!("proof-end layout: {} q heads, {} kv heads", d.n_q_heads, d.n_kv_heads));
        }
        let (nm, nf, nd, nv, ns) =
            (d.n_model_vars as u32, d.n_ff_vars as u32, d.n_dim_vars as u32, d.n_vocab_vars as u32, d.n_s_vars as u32);
        let (hq, hk) = (ceil_log2(d.n_q_heads as u64), ceil_log2(d.n_kv_heads as u64));
        let (vlog, glog, qlog, klog) = (nv + nm, nm + nf, nm + nd + hq, nm + nd + hk);
        for (what, log) in [("vocab", vlog + 1), ("gate", glog), ("wq", qlog), ("wk", klog), ("x0", ns + nm), ("tgt", ns + nv)] {
            if log > MAX_SLOT_LOG {
                return Err(format!("proof-end layout: slot {what} of 2^{log} cells (limit 2^{MAX_SLOT_LOG})"));
            }
        }
        let mut slots = Vec::new();
        let mut put = |oracle: u32, name: String, offset: u64, log_size: u32| {
            slots.push(EndSlot { oracle, name, offset, log_size });
        };
        let l = d.n_layers as u64;
        put(ORACLE_MODEL, "embedding".into(), 0, vlog);
        put(ORACLE_MODEL, "unembedding".into(), 1 << vlog, vlog);
        let gate0 = 1u64 << (vlog + 1);
        for i in 0..l {
            for (j, n) in ["gate", "up", "down"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), gate0 + ((3 * i + j as u64) << glog), glog);
            }
        }
        let wq0 = gate0 + ((3 * l) << glog);
        for i in 0..l {
            for (j, n) in ["wq", "wo"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), wq0 + ((2 * i + j as u64) << qlog), qlog);
            }
        }
        let wk0 = wq0 + ((2 * l) << qlog);
        for i in 0..l {
            for (j, n) in ["wk", "wv"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), wk0 + ((2 * i + j as u64) << klog), klog);
            }
        }
        if gains {
            for i in 0..l {
                for n in ["attn_norm", "mlp_norm"] {
                    put(ORACLE_MODEL, format!("{n}_{i}"), wk0 + ((2 * l) << klog) + ((2 * i + (n == "mlp_norm") as u64) << nm), nm);
                }
            }
            put(ORACLE_MODEL, "final_norm".into(), wk0 + ((2 * l) << klog) + ((2 * l) << nm), nm);
        }
        // Boundary: decreasing size, listed order on ties.
        let mut b: Vec<(String, u32)> = vec![("x0".into(), ns + nm), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
        b.extend((0..5).map(|j| (format!("logit_col_{j}"), nv)));
        b.push(("logit_limb_mult".into(), 15));
        b.extend((0..2 * l + 1).map(|r| (format!("rowscale_vec_{r}"), ns)));
        if bwd {
            b.push((grad_slot_name("embedding", None), vlog));
            for i in 0..l as u32 {
                b.extend(["gate", "up", "down"].iter().map(|n| (grad_slot_name(n, Some(i)), glog)));
            }
            for i in 0..l as u32 {
                b.extend(["wq", "wo"].iter().map(|n| (grad_slot_name(n, Some(i)), qlog)));
            }
            for i in 0..l as u32 {
                b.extend(["wk", "wv"].iter().map(|n| (grad_slot_name(n, Some(i)), klog)));
            }
            if gains {
                for i in 0..l as u32 {
                    b.extend(["attn_norm", "mlp_norm"].iter().map(|n| (grad_slot_name(n, Some(i)), nm)));
                }
                b.push((grad_slot_name("final_norm", None), nm));
            }
            b.push(("tgt".into(), ns + nv));
            b.extend((0..2 * l + 1).map(|r| (format!("drms_dot_{r}"), ns)));
            b.push(("ce_denom".into(), ns));
            if chain {
                b.extend((1..=l as u32).map(|i| (format!("grad_x_{i}"), ns + nm)));
                b.push(("dlogits".into(), ns + nv));
                b.push(("normed_final".into(), ns + nm));
                b.push(("ce_probs".into(), ns + nv));
            }
        }
        b.sort_by_key(|s| std::cmp::Reverse(s.1));
        let mut at = 0u64;
        for (n, ls) in b {
            put(ORACLE_BOUNDARY, n, at, ls);
            at += 1 << ls;
        }
        if let Some(s) = slots.iter().find(|s| s.offset % (1u64 << s.log_size) != 0) {
            return Err(format!("proof-end layout: slot {} at {} is not aligned to 2^{}", s.name, s.offset, s.log_size));
        }
        let cells = |o: u32| slots.iter().filter(|s| s.oracle == o).map(|s| s.offset + (1 << s.log_size)).max().unwrap_or(0);
        let mut lm = 6u32;
        let mut ln = ceil_log2(cells(ORACLE_MODEL) + (pads_m7(ORACLE_MODEL) << lm));
        if ln.saturating_sub(25) > lm {
            lm = ln - 25;
            ln = ceil_log2(cells(ORACLE_MODEL) + (pads_m7(ORACLE_MODEL) << lm));
        }
        let b3 = chain.then(|| (1u64 << ceil_log2(cells(ORACLE_BOUNDARY)), wk0 + ((2 * l) << klog)));
        let bend = b3.map_or(cells(ORACLE_BOUNDARY), |(base, n)| base + n);
        let bl = (ceil_log2(bend + (pads_m7(ORACLE_BOUNDARY) << 3)), 3);
        let (model, boundary) = ((ln, lm), bl);
        Ok(EndLayout { layers: d.n_layers as u32, seq: d.s() as u32, slots, model, boundary, dims: Some(*d), bwd, gains })
    }

    /// True when this layout carries the Stage B.2 chained oracle-6 slots (`M1_BWD_CHAIN`).
    pub fn is_chain(&self) -> bool {
        self.bwd && self.slot("ce_probs", ORACLE_BOUNDARY).is_some()
    }

    /// The chained layout's oracle-6 B3 gradient region `(base, cells)`: cell
    /// `base + o` holds the B3 gradient of the weight at oracle-5 cell `o`
    /// (the verifier's `pe_b3_region`). `None` off the chained layouts.
    pub fn b3_region(&self) -> Option<(u64, u64)> {
        if !self.is_chain() {
            return None;
        }
        let w = self.slots.iter().filter(|s| s.oracle == ORACLE_MODEL && !s.name.ends_with("norm") && !s.name.contains("norm_"));
        let end = w.map(|s| s.offset + (1u64 << s.log_size)).max()?;
        Some((1u64 << ceil_log2(self.cells(ORACLE_BOUNDARY)), end))
    }

    /// Is `[at, at + len)` inside the B3 region?
    pub fn in_b3_region(&self, at: u64, len: u64) -> bool {
        self.b3_region().is_some_and(|(base, n)| at >= base && at.checked_add(len).is_some_and(|e| e <= base + n))
    }

    /// The slot options of this layout (the (c2) builder's slot table).
    pub fn pe_opts(&self) -> zkml_reduction::fasr_next::c2p_verify::v4::PeOpts {
        zkml_reduction::fasr_next::c2p_verify::v4::PeOpts { bwd: self.bwd, gains: self.gains }
    }

    /// Extended slot options including the Stage B.2 `chain` flag (`PeOpts::M1_BWD_CHAIN`).
    pub fn pe_opts_ex(&self) -> zkml_reduction::fasr_next::c2p_verify::v4::PeOptsEx {
        zkml_reduction::fasr_next::c2p_verify::v4::PeOptsEx { pe: self.pe_opts(), chain: self.is_chain() }
    }

    /// The slots, shapes and sizes are the derivation of the layout's own dims
    /// (a layout with a wrong slot log, as a 1B log at Nano, is refused).
    /// Test fixtures without dims pass.
    pub fn validate_for_dims(&self) -> Result<(), String> {
        let Some(d) = &self.dims else { return Ok(()) };
        let want = EndLayout::pe_dims_opts_ex(d, self.bwd, self.gains, self.is_chain())?;
        if let Some((g, w)) = self.slots.iter().zip(&want.slots).find(|(g, w)| g != w) {
            return Err(format!(
                "proof-end layout is not the derivation of its dims: slot {} (oracle {}, offset {}, log {}) against {} (oracle {}, offset {}, log {})",
                g.name, g.oracle, g.offset, g.log_size, w.name, w.oracle, w.offset, w.log_size
            ));
        }
        if self.slots.len() != want.slots.len() || (self.layers, self.seq, self.model, self.boundary) != (want.layers, want.seq, want.model, want.boundary) {
            return Err(format!(
                "proof-end layout is not the derivation of its dims: {} slots, shapes {:?} against {} slots, {:?}",
                self.slots.len(),
                (self.model, self.boundary),
                want.slots.len(),
                (want.model, want.boundary)
            ));
        }
        Ok(())
    }

    /// The layout's dims equal the statement's `PD` dims (`L, S, d, H, KV,
    /// d_h, d_ff`); else refused by [`NAME_PE_DIMS`]. A layout with no dims is
    /// refused too.
    pub fn check_pd_dims(&self, pd: [u32; 7]) -> Result<(), String> {
        match &self.dims {
            Some(d) if pd_dims(d) == pd => Ok(()),
            Some(d) => Err(format!("{NAME_PE_DIMS}: layout {:?}, PD {pd:?}", pd_dims(d))),
            None => Err(format!("{NAME_PE_DIMS}: the layout carries no dims")),
        }
    }

    /// Mode 7 only at the layouts H1-ZK-E covers (the verifier's rule).
    pub fn check_mode(&self, mode: EndMode) -> Result<(), String> {
        self.validate_for_dims()?;
        let ok = zkml_reduction::fasr_next::c2p_verify::pe_mode7_ok((1, self.seq, self.layers));
        if mode == EndMode::Private && !ok {
            return Err(format!("{}: PE(1, {}, {})", zkml_reduction::fasr_next::c2p_verify::NAME_PE_MODE7, self.seq, self.layers));
        }
        Ok(())
    }

    /// First cell of the MSC slot of oracle 6 in this layout.
    pub fn msc_base(&self) -> u64 {
        self.slot("msc", ORACLE_BOUNDARY).expect("every layout has an msc slot").offset
    }

    pub fn slot(&self, name: &str, oracle: u32) -> Option<&EndSlot> {
        self.slots.iter().find(|s| s.oracle == oracle && s.name == name)
    }

    /// `(log_n, log_m)` of oracle 5 or 6.
    pub fn shape(&self, oracle: u32) -> (u32, u32) {
        if oracle == ORACLE_MODEL { self.model } else { self.boundary }
    }

    /// `ell_max` of the 2 data commitments (the mask is `(ell_max + 1, 1)`).
    pub fn ell_max(&self) -> u32 {
        (self.model.0 - self.model.1).max(self.boundary.0 - self.boundary.1)
    }

    /// First cell of the mode-7 pad slot of oracle 5 or 6.
    pub fn pad_start(&self, oracle: u32) -> u64 {
        let (n, m) = self.shape(oracle);
        (1u64 << n) - (pads_m7(oracle) << m)
    }

    /// Cells of oracle 5 or 6 in slots.
    pub fn cells(&self, oracle: u32) -> u64 {
        self.slots.iter().filter(|s| s.oracle == oracle).map(|s| 1u64 << s.log_size).sum()
    }
}

/// The proof-end mode: 0 (open profile) or 7 (private profile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndMode {
    Open,
    Private,
}

impl EndMode {
    pub fn byte(self) -> u8 {
        if self == EndMode::Private { MODE_7 } else { MODE_OPEN }
    }
}

/// `MR14` or `BR14` for a root of this layout (11.1).
pub fn root_record(lay: &EndLayout, mode: EndMode, oracle: u32, root: [u8; 32]) -> RootRecord {
    let (log_n, log_m) = lay.shape(oracle);
    let kind = if oracle == ORACLE_MODEL { RootKind::Model } else { RootKind::Boundary };
    RootRecord { kind, root, log_n, log_m, mode: mode.byte() }
}

/// `Lambda` (11.4 (g)): the single claims on oracle 5 and oracle 6 slots, in
/// the order the producers made them. Built from the layers' own claims.
pub struct EndClaims {
    lay: EndLayout,
    mode: EndMode,
    singles: [Vec<Claim<E>>; 2],
    closed: bool,
}

impl EndClaims {
    pub fn new(lay: EndLayout, mode: EndMode) -> EndClaims {
        EndClaims { lay, mode, singles: [Vec::new(), Vec::new()], closed: false }
    }

    /// 1 claim `MLE(slot)(point) = value`; `point` has the slot's own
    /// `log_size` coordinates (the H-2b zero suffix dropped).
    pub fn add(&mut self, oracle: u32, slot: &str, point: Vec<E>, value: E) -> Result<(), String> {
        if self.closed {
            return Err("claim after the proof-end opening".into());
        }
        let Some(s) = self.lay.slot(slot, oracle) else {
            return Err(format!("no slot {slot} in oracle {oracle}"));
        };
        if point.len() != s.log_size as usize {
            return Err(format!("claim point of {} coordinates on slot {slot} of log_size {}", point.len(), s.log_size));
        }
        if self.mode == EndMode::Private && oracle == ORACLE_MODEL {
            return Err("weight claim in clear".into());
        }
        let x = (oracle - ORACLE_MODEL) as usize;
        self.singles[x].push(Claim { slot: Subcube { offset: s.offset, log_size: s.log_size }, point, value });
        Ok(())
    }

    pub fn counts(&self) -> (usize, usize) {
        (self.singles[0].len(), self.singles[1].len())
    }

    /// The claim lists, closing the sink: a later `add` is refused.
    pub fn close(&mut self) -> &[Vec<Claim<E>>; 2] {
        self.closed = true;
        &self.singles
    }
}

/// Port claim routing at statement version 4 (spec 11.1, 11.4 (g)): the port
/// prover's weight, `x0` and embedding claims go to `Lambda` in place of a
/// Ligero opening. Off at version 3: no byte moves.
pub mod route {
    use super::*;
    use std::cell::RefCell;
    use zkml_reduction::goldilocks::Ext;

    struct State {
        claims: EndClaims,
        layer: Option<u32>,
        /// 11.4 (c2) linear claims of the private profile (row scales, logit row).
        lin: Vec<zkml_reduction::fasr_next::c2p_verify::verify::LinClaim>,
    }

    // The prover's opening sites run on the proving thread; per thread keeps
    // parallel tests apart.
    thread_local! {
        static ROUTE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    #[cfg(feature = "field_k3")]
    fn e3(x: Ext) -> E {
        x
    }
    #[cfg(not(feature = "field_k3"))]
    fn e3(_: Ext) -> E {
        unreachable!("statement version 4 needs a field_k3 build")
    }

    /// Start routing for 1 proof: the port prover reads [`on`] at each former
    /// opening site.
    pub fn begin(lay: EndLayout, mode: EndMode) {
        assert!(cfg!(feature = "field_k3"), "statement version 4 needs a field_k3 build");
        lay.check_mode(mode).unwrap_or_else(|e| panic!("{e}"));
        ROUTE.with(|r| *r.borrow_mut() = Some(State { claims: EndClaims::new(lay, mode), layer: None, lin: Vec::new() }));
    }

    pub fn on() -> bool {
        ROUTE.with(|r| r.borrow().is_some())
    }

    /// The layer the next weight claims belong to (the prover runs `L - 1 .. 0`).
    pub fn set_layer(l: u32) {
        ROUTE.with(|r| {
            if let Some(s) = r.borrow_mut().as_mut() {
                s.layer = Some(l);
            }
        });
    }

    /// Offset and log size of the oracle-5 slot of a weight kind at the current layer;
    /// `head = Some((h, n))` gives the sub-slot of head (or group) `h` of `n`.
    pub fn weight_slot(kind: &str, head: Option<(usize, usize)>) -> Option<(u64, u32)> {
        ROUTE.with(|r| {
            let g = r.borrow();
            let st = g.as_ref()?;
            let s = st.claims.lay.slot(&slot_name(kind, st.layer), ORACLE_MODEL)?;
            Some(match head {
                None => (s.offset, s.log_size),
                Some((h, n)) => {
                    let sub = s.log_size - n.trailing_zeros();
                    (s.offset + ((h as u64) << sub), sub)
                }
            })
        })
    }

    /// The slot of a port weight kind: per layer for the 7 projections.
    fn slot_name(kind: &str, layer: Option<u32>) -> String {
        match kind {
            "embedding" | "unembedding" | "x0" => kind.to_string(),
            _ => format!("{kind}_{}", layer.expect("a layer weight claim before set_layer")),
        }
    }

    /// 1 single claim on a slot of oracle 5 (`embedding`, `unembedding`,
    /// `wq`, `wo`, `wk`, `wv`, `gate`, `up`, `down`) or of oracle 6 (`x0`).
    /// The point has the slot's own `log_size` coordinates. A claim the sink
    /// refuses stops the proof (prover refusal, as a failed assert).
    pub fn claim(kind: &str, point: &[Ext], value: Ext) {
        ROUTE.with(|r| {
            let mut g = r.borrow_mut();
            let s = g.as_mut().expect("route::claim without route::begin");
            let oracle = if kind == "x0" { ORACLE_BOUNDARY } else { ORACLE_MODEL };
            let name = slot_name(kind, s.layer);
            let pt: Vec<E> = point.iter().map(|&c| e3(c)).collect();
            if let Err(e) = s.claims.add(oracle, &name, pt, e3(value)) {
                panic!("statement version 4: claim on {name} refused: {e}");
            }
        });
    }

    /// Offset and log size of a named oracle-6 slot (`g_*`, `tgt`, `drms_dot_*`, ...).
    pub fn slot6(name: &str) -> Option<(u64, u32)> {
        ROUTE.with(|r| {
            let g = r.borrow();
            let s = g.as_ref()?.claims.lay.slot(name, ORACLE_BOUNDARY)?;
            Some((s.offset, s.log_size))
        })
    }

    /// 1 single claim on a named oracle-6 slot of the private profile
    /// (`rowscale_mult`, `logit_limb_mult`); refused by the sink like [`claim`].
    pub fn claim6(slot: &str, point: &[Ext], value: Ext) {
        ROUTE.with(|r| {
            let mut g = r.borrow_mut();
            let s = g.as_mut().expect("route::claim6 without route::begin");
            let pt: Vec<E> = point.iter().map(|&c| e3(c)).collect();
            if let Err(e) = s.claims.add(ORACLE_BOUNDARY, slot, pt, e3(value)) {
                panic!("statement version 4: claim on {slot} refused: {e}");
            }
        });
    }

    /// 1 linear claim of 11.4 (c2) into `Lambda` (built by the shared (c2) builder).
    pub fn lin_claim(c: zkml_reduction::fasr_next::c2p_verify::verify::LinClaim) {
        ROUTE.with(|r| r.borrow_mut().as_mut().expect("route::lin_claim without route::begin").lin.push(c));
    }

    /// The (c2) linear claims, drained (call before [`take`]).
    pub fn take_lin() -> Vec<zkml_reduction::fasr_next::c2p_verify::verify::LinClaim> {
        ROUTE.with(|r| r.borrow_mut().as_mut().map(|s| std::mem::take(&mut s.lin)).unwrap_or_default())
    }

    /// A claim of a hiding-profile site: no registered slot decomposition yet.
    pub fn refuse_private(site: &str) {
        if on() {
            panic!("statement version 4: {site} is a hiding-profile claim, not routed (open profile only)");
        }
    }

    /// Claims of the open profile at `layers` layers (11.4 (g), public-id
    /// arm): 4 head + 3 matmul per layer, the unembedding and the embedding on
    /// oracle 5; the chained `x0` claim on oracle 6.
    pub fn schedule_open(layers: u32) -> (usize, usize) {
        (7 * layers as usize + 2, 1)
    }

    /// The routed claims, in producer order, closing the sink.
    pub fn take() -> Option<EndClaims> {
        ROUTE.with(|r| r.borrow_mut().take()).map(|s| s.claims)
    }
}

/// Label layer field of every `O_end` commitment (11.4 (d)); `c2p_gpu::END_LAYER`.
pub const END_LAYER_FIELD: u32 = 0x0001_0000;

/// The commitment config of oracle 5 or 6 at `O_end`: salted with pads in mode 7 only.
pub fn end_cfg(mode: EndMode, oracle: u32) -> zkml_reduction::fasr_next::c2p::pcs::CommitCfg {
    let h = mode == EndMode::Private;
    zkml_reduction::fasr_next::c2p::pcs::CommitCfg { layer: END_LAYER_FIELD, oracle, salted: h, zk: h, zk_e: h }
}

/// C10/K9 on the prover side: a mode-7 `O_end` has the mask commitment and salted,
/// padded data commitments; a mode-0 `O_end` has neither.
pub fn mode7_complete(mode: EndMode, has_mask: bool) -> Result<(), String> {
    let pads = [ORACLE_MODEL, ORACLE_BOUNDARY].map(|o| end_cfg(mode, o)).iter().all(|c| c.salted && c.zk && c.zk_e);
    match (mode, has_mask, pads) {
        (EndMode::Private, true, true) | (EndMode::Open, false, false) => Ok(()),
        (EndMode::Private, false, _) => Err("mode 7 without the mask commitment (oracle 7)".into()),
        (EndMode::Private, _, false) => Err("mode 7 with an unpadded data commitment".into()),
        (EndMode::Open, ..) => Err("mode 0 with a mask or a padded commitment".into()),
    }
}

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub use gpu::*;

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
mod gpu {
    use super::*;
    use crate::c2p_gpu::{self, DevSlot, GpuCommitment, GpuSeed, Slot, END_LAYER};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{CommitCfg, Shape};
    use zkml_reduction::fasr_next::fs::FsChain;

    /// The 2 data commitments and the opening of `O_end`, 1 proof, 1 seed.
    pub struct EndProver<'s> {
        seed: &'s GpuSeed,
        p: Params,
        pub lay: EndLayout,
        pub mode: EndMode,
        model: Option<GpuCommitment<'s>>,
        boundary: Option<GpuCommitment<'s>>,
        b3_reserved_spans: Vec<(u64, u64)>,
        pub claims: EndClaims,
        /// Linear claims of the private profile (11.6 (b)); MSC fills them.
        pub lin: Vec<c2p_gpu::LinClaim<E>>,
    }

    /// What `O_end` leaves in the proof: the opening wire and the roots.
    pub struct EndProof {
        pub model_root: [u8; 32],
        pub boundary_root: [u8; 32],
        pub mask_root: Option<[u8; 32]>,
        pub wire: Vec<u8>,
    }

    const _: () = assert!(END_LAYER == super::END_LAYER_FIELD);

    fn cfg(mode: EndMode, oracle: u32) -> CommitCfg {
        super::end_cfg(mode, oracle)
    }

    impl<'s> EndProver<'s> {
        pub fn new(seed: &'s GpuSeed, p: Params, lay: EndLayout, mode: EndMode) -> EndProver<'s> {
            lay.check_mode(mode).unwrap_or_else(|e| panic!("{e}"));
            let claims = EndClaims::new(lay.clone(), mode);
            EndProver { seed, p, lay, mode, model: None, boundary: None, b3_reserved_spans: Vec::new(), claims, lin: Vec::new() }
        }

        fn shape(&self, oracle: u32) -> Shape {
            let (log_n, log_m) = self.lay.shape(oracle);
            Shape { log_n, log_m }
        }

        pub(super) fn allow_b3_span(&mut self, bridge: bool) -> Result<(u64, u64), String> {
            #[cfg(feature = "field_k3")]
            {
                use zkml_reduction::tv::b3_gradient_bridge::FLOOR_BR14_BASE;
                use zkml_reduction::tv::b3_mlp_up::UP_BR14_BASE;
                use zkml_reduction::tv::b3_dgrad::DGRAD_BR14_END;
                use zkml_reduction::tv::b3_gemm_ver::{
                    BR14_B3_BASE, BR14_B3_CELLS, BR14_LOG_N, BR14_WGRAD_MASK_LIMIT,
                };
                let (off, end) = if bridge { (FLOOR_BR14_BASE, DGRAD_BR14_END) } else { (UP_BR14_BASE, BR14_WGRAD_MASK_LIMIT) };
                let overlaps = self.lay.slots.iter().any(|slot| {
                    slot.oracle == ORACLE_BOUNDARY
                        && slot.offset < end
                        && off < slot.offset + (1u64 << slot.log_size)
                });
                if self.mode == EndMode::Private
                    && self.lay.b3_region() == Some((BR14_B3_BASE, BR14_B3_CELLS))
                    && self.lay.shape(ORACLE_BOUNDARY) == (BR14_LOG_N, 3)
                    && !overlaps
                {
                    let span = (off, end - off);
                    self.b3_reserved_spans.push(span);
                    return Ok(span);
                }
            }
            let _ = bridge;
            Err("BR14 extensions require the private Nano chained proof-end layout".into())
        }

        /// The run `[offset, offset + len)` lies inside 1 slot of the oracle
        /// (a fused head matrix is written as 1 run per head).
        fn slot_ok(&self, oracle: u32, offset: u64, len: u64) -> Result<(), String> {
            let inside = |s: &&EndSlot| s.oracle == oracle && s.offset <= offset && offset + len <= s.offset + (1u64 << s.log_size);
            match self.lay.slots.iter().find(inside) {
                Some(_) => Ok(()),
                None if oracle == ORACLE_BOUNDARY && self.lay.in_b3_region(offset, len) => Ok(()),
                None if oracle == ORACLE_BOUNDARY && self.b3_reserved_spans.contains(&(offset, len)) => Ok(()),
                None => Err(format!("no slot of oracle {oracle} holds {len} cells at offset {offset}")),
            }
        }

        /// Commit oracle 5 or 6 from host slots; returns `MR14` / `BR14`.
        /// Oracle 5 first (O-D1), at the point `MR14` is absorbed.
        pub fn commit_host(&mut self, oracle: u32, slots: &[Slot<'_>]) -> Result<RootRecord, String> {
            for s in slots {
                self.slot_ok(oracle, s.offset, s.cells.len() as u64)?;
            }
            let c = GpuCommitment::commit_slots(self.seed, slots, self.shape(oracle), cfg(self.mode, oracle), &self.p)
                .map_err(|e| format!("commit oracle {oracle}: {e:?}"))?;
            Ok(self.keep(oracle, c))
        }

        /// [`EndProver::commit_host`] from resident device slots (Montgomery words).
        ///
        /// # Safety
        /// As [`GpuCommitment::commit_dev_slots`].
        pub unsafe fn commit_dev(&mut self, oracle: u32, slots: &[DevSlot]) -> Result<RootRecord, String> {
            for s in slots {
                self.slot_ok(oracle, s.offset, s.len)?;
            }
            let c = unsafe {
                GpuCommitment::commit_dev_slots(self.seed, slots, true, self.shape(oracle), cfg(self.mode, oracle), &self.p)
            }
            .map_err(|e| format!("commit oracle {oracle}: {e:?}"))?;
            Ok(self.keep(oracle, c))
        }

        /// Restore an already-committed oracle from saved host Merkle state and slot cells (L4).
        pub fn restore_host(
            &mut self,
            oracle: u32,
            mut kept: GpuCommitment<'s>,
            slots: &[Slot<'_>],
        ) -> Result<RootRecord, String> {
            for s in slots {
                self.slot_ok(oracle, s.offset, s.cells.len() as u64)?;
            }
            kept.restore_rows_slots(slots, &self.p)
                .map_err(|e| format!("restore oracle {oracle}: {e:?}"))?;
            Ok(self.keep(oracle, kept))
        }

        /// Drop the device row buffer and hand back the host Merkle state for `restore_host` (L4).
        pub fn take_dropped(&mut self, oracle: u32) -> Result<GpuCommitment<'s>, String> {
            let slot = if oracle == ORACLE_MODEL { &mut self.model } else { &mut self.boundary };
            let mut c = slot.take().ok_or_else(|| format!("missing oracle {oracle}"))?;
            c.drop_rows().map_err(|e| format!("drop_rows oracle {oracle}: {e:?}"))?;
            Ok(c)
        }

        fn keep(&mut self, oracle: u32, c: GpuCommitment<'s>) -> RootRecord {
            let rec = root_record(&self.lay, self.mode, oracle, c.root());
            if oracle == ORACLE_MODEL {
                self.model = Some(c);
            } else {
                self.boundary = Some(c);
            }
            rec
        }

        /// `O_end` keeping live `ORACLE_MODEL` (`MR14`) and `ORACLE_BOUNDARY`
        /// (`BR14`) commitments on device for a same-process handoff proof:
        /// each handle may be opened twice in all (this `O_end` and 1 more).
        pub fn finish_retaining<F: FsChain>(
            self,
            tr: &mut F,
        ) -> Result<(EndProof, GpuCommitment<'s>, GpuCommitment<'s>), String> {
            self.finish_capped(tr, 2)
        }

        fn finish_capped<F: FsChain>(
            mut self,
            tr: &mut F,
            cap: u32,
        ) -> Result<(EndProof, GpuCommitment<'s>, GpuCommitment<'s>), String> {
            let (Some(mut m), Some(mut b)) = (self.model.take(), self.boundary.take()) else {
                return Err("O_end before the model and boundary commitments".into());
            };
            m.cap_opens(cap);
            b.cap_opens(cap);
            let claims = self.claims.close().clone();
            let mask = match self.mode {
                EndMode::Private => Some(
                    GpuCommitment::commit_zk_mask_e(self.seed, self.lay.ell_max(), END_LAYER, &self.p)
                        .map_err(|e| format!("mask: {e:?}"))?,
                ),
                EndMode::Open => None,
            };
            let mut refs: Vec<&GpuCommitment<'_>> = vec![&m, &b];
            let mut cl = claims.to_vec();
            if let Some(k) = &mask {
                refs.push(k);
                cl.push(Vec::new());
            }
            let wire = c2p_gpu::open_end(&refs, &cl, &self.lin, &self.p, tr).map_err(|e| format!("open_end: {e:?}"))?;
            let ep = EndProof {
                model_root: m.root(),
                boundary_root: b.root(),
                mask_root: mask.as_ref().map(|k| k.root()),
                wire,
            };
            // The guarded drop reports a failed scrub of the mask rows.
            if let Some(mut k) = mask {
                k.drop_rows().map_err(|e| format!("O_end mask scrub: {e:?}"))?;
            }
            Ok((ep, m, b))
        }

        /// `O_end`: once, after the last claim (O-D5). Mode 7 commits the
        /// mask (oracle 7) here, before T1.
        pub fn finish<F: FsChain>(self, tr: &mut F) -> Result<EndProof, String> {
            self.finish_capped(tr, 1).map(|(ep, _m, _b)| ep)
        }
    }
}

/// The proof-end of 1 version-4 proof (mode 0): the heads `MR14` and `BR14`
/// committed before the proof, `O_end` after the last claim, and the bytes
/// the container writer reads. State is per proving thread.
pub mod end {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use crate::resident::model::sound::LayerFieldWeights;
    use crate::transcript::Transcript;
    use std::cell::RefCell;

    /// Slot cells as `(first cell, cells)`, sorted, no overlap.
    pub type SlotData = Vec<(u64, Vec<B>)>;

    fn put(out: &mut SlotData, lay: &EndLayout, oracle: u32, name: &str, at: u64, data: &[B]) -> Result<(), String> {
        let s = lay.slot(name, oracle).ok_or_else(|| format!("no slot {name} in oracle {oracle}"))?;
        if at + data.len() as u64 > s.offset + (1u64 << s.log_size) {
            return Err(format!("slot {name}: {} cells, the slot holds 2^{}", data.len(), s.log_size));
        }
        out.push((at, data.to_vec()));
        Ok(())
    }

    /// Fused head matrix: head `h` fills `[offset + h per, ..)` (11.4 (b)).
    /// The slot log must be `log2(per) + ceil_log2(heads)`: at Nano `wq` and
    /// `wo` are 4 heads of 2^14 in 2^16, `wk` and `wv` 1 head of 2^14 in 2^14.
    pub fn fused(out: &mut SlotData, lay: &EndLayout, name: &str, heads: &[Vec<B>]) -> Result<(), String> {
        let s = lay.slot(name, ORACLE_MODEL).ok_or_else(|| format!("no slot {name}"))?;
        let hv = heads.len().next_power_of_two().trailing_zeros();
        let per = heads.first().map_or(0, Vec::len);
        if heads.iter().any(|h| h.len() != per) || !per.is_power_of_two() || per.trailing_zeros() + hv != s.log_size {
            return Err(format!("slot {name}: the fused head matrix is not 2^{} cells", s.log_size));
        }
        for (h, e) in heads.iter().enumerate() {
            put(out, lay, ORACLE_MODEL, name, s.offset + (h * per) as u64, e)?;
        }
        Ok(())
    }

    /// The cells of oracle 5 as sparse slots, from the port's field tensors.
    pub fn model_slot_data(lay: &EndLayout, w_embed: &[B], w_unemb: &[B], fw: &[LayerFieldWeights]) -> Result<SlotData, String> {
        let mut out = SlotData::new();
        let at = |n: &str| lay.slot(n, ORACLE_MODEL).map(|s| s.offset).ok_or_else(|| format!("no slot {n}"));
        put(&mut out, lay, ORACLE_MODEL, "embedding", at("embedding")?, w_embed)?;
        put(&mut out, lay, ORACLE_MODEL, "unembedding", at("unembedding")?, w_unemb)?;
        if fw.len() != lay.layers as usize {
            return Err(format!("{} layers do not fit the layout of {}", fw.len(), lay.layers));
        }
        for (i, lw) in fw.iter().enumerate() {
            for (n, d) in [("gate", &lw.gate), ("up", &lw.up), ("down", &lw.down)] {
                let n = format!("{n}_{i}");
                put(&mut out, lay, ORACLE_MODEL, &n, at(&n)?, d)?;
            }
            for (n, h) in [("wq", &lw.wq), ("wo", &lw.wo), ("wk", &lw.wk), ("wv", &lw.wv)] {
                fused(&mut out, lay, &format!("{n}_{i}"), h)?;
            }
        }
        if lay.gains {
            // The norm gains are folded into the weights: each gain slot holds ones.
            let names = (0..lay.layers).flat_map(|l| [format!("attn_norm_{l}"), format!("mlp_norm_{l}")]);
            for n in names.chain(std::iter::once("final_norm".to_string())) {
                let s = lay.slot(&n, ORACLE_MODEL).ok_or_else(|| format!("no slot {n}"))?;
                let ones = vec![B::from(1u64); 1usize << s.log_size];
                put(&mut out, lay, ORACLE_MODEL, &n, s.offset, &ones)?;
            }
        }
        out.sort_by_key(|x| x.0);
        Ok(out)
    }

    /// The cells of oracle 6 in the open profile: `x0` only (11.4 (c)).
    pub fn boundary_slot_data_open(lay: &EndLayout, x0: &[B]) -> Result<SlotData, String> {
        let mut out = SlotData::new();
        let s = lay.slot("x0", ORACLE_BOUNDARY).ok_or("no slot x0")?;
        put(&mut out, lay, ORACLE_BOUNDARY, "x0", s.offset, x0)?;
        Ok(out)
    }

    /// Named cells of oracle 6 as sorted sparse slots (the private profile's
    /// `commit_boundary` extras and the backward slots `g_*`, `tgt`,
    /// `drms_dot_*`); each is refused when it exceeds its slot.
    pub fn boundary_extra(lay: &EndLayout, named: &[(&str, &[B])]) -> Result<SlotData, String> {
        let mut out = SlotData::new();
        for (name, data) in named {
            let s = lay.slot(name, ORACLE_BOUNDARY).ok_or_else(|| format!("no slot {name} in oracle {ORACLE_BOUNDARY}"))?;
            put(&mut out, lay, ORACLE_BOUNDARY, name, s.offset, data)?;
        }
        out.sort_by_key(|x| x.0);
        Ok(out)
    }

    /// What `O_end` leaves for the writer.
    pub struct EndOut {
        pub model_root: [u8; 32],
        pub boundary_root: [u8; 32],
        pub wire: Vec<u8>,
        /// Claims routed to `Lambda`: oracle 5, oracle 6.
        pub counts: (usize, usize),
        /// Mode 7: the root of the `O_end` mask (oracle 7), also in the container (11.7 (b)).
        pub mask_root: Option<[u8; 32]>,
    }

    struct State {
        lay: EndLayout,
        mr: RootRecord,
        br: RootRecord,
        /// Private profile: the oracle-6 root is computed after the forward (`commit_boundary`).
        br_pending: bool,
        head: u8,
        mode: EndMode,
        out: Option<EndOut>,
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        gpu: Gpu,
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    struct Gpu {
        seed: *const crate::c2p_gpu::GpuSeed,
        external_seed: bool,
        sb14: Vec<u8>,
        hiding: u8,
        model: SlotData,
        boundary: SlotData,
        has_wgrad_masks: bool,
        has_gradient_bridge: bool,
        kept_model: Option<crate::c2p_gpu::GpuCommitment<'static>>,
        kept_boundary: Option<crate::c2p_gpu::GpuCommitment<'static>>,
        retained_model: Option<crate::c2p_gpu::GpuCommitment<'static>>,
        retained_boundary: Option<crate::c2p_gpu::GpuCommitment<'static>>,
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    impl Gpu {
        /// A reborrow of the seed for 1 use.
        fn seed<'a>(&self) -> &'a crate::c2p_gpu::GpuSeed {
            // SAFETY: the attempt seed lives until its wipe in `o_end` or
            // `clear` (no use after it); a shared seed outlives `END`, which
            // the `with_shared_end_seed` guard clears.
            unsafe { &*self.seed }
        }
    }

    thread_local! {
        static END: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    thread_local! {
        static SHARED_SEED: RefCell<Option<*const crate::c2p_gpu::GpuSeed>> = const { RefCell::new(None) };
    }

    /// Live `MR14` (`ORACLE_MODEL`) and `BR14` (`ORACLE_BOUNDARY`) commitments
    /// retained across an in-process `0xB8`/`0xB9` proof under a shared `GpuSeed`.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub struct RetainedEnd<'s> {
        pub mr14_root: [u8; 32],
        pub br14_root: [u8; 32],
        pub mr14: crate::c2p_gpu::GpuCommitment<'s>,
        pub br14: crate::c2p_gpu::GpuCommitment<'s>,
    }

    /// Scoped capability token inside [`with_shared_end_seed`] binding retained
    /// `MR14`/`BR14` handles to the caller's `&'s GpuSeed` lifetime.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub struct EndSeedScope<'s> {
        _seed: std::marker::PhantomData<&'s crate::c2p_gpu::GpuSeed>,
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    impl<'s> EndSeedScope<'s> {
        /// Take ownership of the live GPU `MR14` and `BR14` commitments after `o_end`.
        pub fn take_retained(&self) -> Result<RetainedEnd<'s>, String> {
            END.with(|e| {
                let mut g = e.borrow_mut();
                let st = g.as_mut().ok_or_else(|| "take_retained: no active end state".to_string())?;
                if !st.gpu.external_seed {
                    return Err("take_retained: proof did not run under with_shared_end_seed".into());
                }
                let mr14_static = st
                    .gpu
                    .retained_model
                    .take()
                    .ok_or_else(|| "take_retained: MR14 commitment missing or already taken".to_string())?;
                let br14_static = st
                    .gpu
                    .retained_boundary
                    .take()
                    .ok_or_else(|| "take_retained: BR14 commitment missing or already taken".to_string())?;
                let mr14_root = st.mr.root;
                let br14_root = st.br.root;
                if mr14_static.root() != mr14_root || br14_static.root() != br14_root {
                    return Err("take_retained: retained root disagrees with MR14/BR14 record".into());
                }
                // Covariant lifetime narrowing from `'static` to `'s` (guarded by scope).
                let mr14: crate::c2p_gpu::GpuCommitment<'s> = mr14_static;
                let br14: crate::c2p_gpu::GpuCommitment<'s> = br14_static;
                Ok(RetainedEnd { mr14_root, br14_root, mr14, br14 })
            })
        }

        /// Take `MR14` and `BR14` after dropping their device row buffers (host
        /// Merkle state kept for later `restore_rows_slots`).
        pub fn take_retained_dropped(&self) -> Result<RetainedEnd<'s>, String> {
            let mut r = self.take_retained()?;
            r.mr14.drop_rows().map_err(|e| format!("drop_rows MR14: {e:?}"))?;
            r.br14.drop_rows().map_err(|e| format!("drop_rows BR14: {e:?}"))?;
            Ok(r)
        }
    }

    /// Run `f` with `end::begin` / `commit_boundary` / `o_end` committing `MR14`
    /// and `BR14` under `seed` and retaining their live GPU handles after `o_end`.
    /// Clears `END` and `SHARED_SEED` unconditionally on return or panic unwind.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub fn with_shared_end_seed<'s, R, F>(
        seed: &'s crate::c2p_gpu::GpuSeed,
        f: F,
    ) -> Result<R, String>
    where
        F: FnOnce(&EndSeedScope<'s>) -> Result<R, String>,
    {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                SHARED_SEED.with(|s| *s.borrow_mut() = None);
                END.with(|e| {
                    if e.borrow().as_ref().is_some_and(|st| st.gpu.external_seed) {
                        *e.borrow_mut() = None;
                    }
                });
                // A scope that failed before `o_end` leaves no route behind.
                let _ = route::take();
                if crate::skel::msc_route::on() {
                    let _ = crate::skel::msc_route::take_chain();
                }
                crate::skel::full::set_bwd_tail(None);
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                crate::tv::bwd_engine::clear_state();
                zkml_reduction::skel::v4port::set_heads(None);
                RS14_DONE.with(|d| d.set(false));
                crate::v4_route::clear_staged();
                crate::resident::head::sound::clear_staged_logit();
            }
        }
        let busy = SHARED_SEED.with(|s| s.borrow().is_some());
        if busy {
            return Err("with_shared_end_seed: nested shared end seed scope refused".into());
        }
        SHARED_SEED.with(|s| *s.borrow_mut() = Some(seed as *const crate::c2p_gpu::GpuSeed));
        let _guard = Guard;
        let scope = EndSeedScope { _seed: std::marker::PhantomData };
        f(&scope)
    }

    pub fn on() -> bool {
        END.with(|e| e.borrow().is_some())
    }

    /// The proof-end layout of this proof (after `begin`).
    pub fn layout() -> Option<EndLayout> {
        END.with(|e| e.borrow().as_ref().map(|s| s.lay.clone()))
    }

    /// Self-check only: `n` committed oracle-6 cells from cell `at` (0 off a slot).
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub fn boundary_cells(at: u64, n: usize) -> Option<Vec<B>> {
        END.with(|e| {
            let e = e.borrow();
            let st = e.as_ref().filter(|s| !s.br_pending)?;
            let mut out = vec![B::from(0u64); n];
            for (off, c) in st.gpu.boundary.iter() {
                let (lo, hi) = (at.max(*off), (at + n as u64).min(off + c.len() as u64));
                for i in lo..hi {
                    out[(i - at) as usize] = c[(i - off) as usize];
                }
            }
            Some(out)
        })
    }

    /// Private profile: is the oracle-6 root still to be committed (`commit_boundary`)?
    pub fn boundary_pending() -> bool {
        END.with(|e| e.borrow().as_ref().is_some_and(|s| s.br_pending))
    }

    /// `MR14` and `BR14` of the committed heads (mode 0), once `begin` ran.
    pub fn records() -> Option<(RootRecord, RootRecord)> {
        END.with(|e| e.borrow().as_ref().map(|s| (s.mr.clone(), s.br.clone())))
    }

    /// `MR14`: right after `SB14` on `t`, before P1 (O-D1).
    pub fn absorb_mr14(t: &mut Transcript) {
        END.with(|e| {
            if let Some(s) = e.borrow_mut().as_mut() {
                assert_eq!(s.head, 0, "version 4: MR14 out of order");
                s.head = 1;
                t.absorb_bytes(&s.mr.bytes());
            }
        });
    }

    /// `BR14`: the first P2 event on `t` (O-D1).
    pub fn absorb_br14(t: &mut Transcript) {
        END.with(|e| {
            if let Some(s) = e.borrow_mut().as_mut() {
                assert!(!s.br_pending, "version 4: BR14 before commit_boundary (private profile)");
                assert_eq!(s.head, 1, "version 4: BR14 out of order");
                s.head = 2;
                t.absorb_bytes(&s.br.bytes());
                if s.mode == EndMode::Private {
                    // E-11: `msc/root6` is 1 frame on `t` right after BR14 (private profile).
                    use zkml_reduction::fasr_next::fs::FsChain;
                    zkml_reduction::fasr_next::tview::TView::new(t).absorb(zkml_reduction::fasr_next::tags::MSC_ROOT6, &s.br.root);
                }
            }
        });
    }

    /// The row-scale vectors bound by RS14 (E-14): every row-scale reduce of the proof takes its
    /// operand from this copy (1 source).
    pub struct Rs14 {
        pub final_rf: Vec<B>,
        pub attn_r: Vec<Vec<B>>,
        pub mlp_rf: Vec<Vec<B>>,
    }

    thread_local! {
        static RS14_DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Did this proof absorb RS14? (The writer refuses a version-4 open file without it.)
    pub fn rs14_done() -> bool {
        RS14_DONE.with(|d| d.get())
    }

    /// RS14 (erratum E-14, RED-FS1): at statement version 4, open profile, ONE `absorb_bytes` on `t`
    /// right after BR14 and before the seeding of `C_0`: `"FASRRS14" ++ u32 n_vec ++ u32 rows ++` the
    /// `2 L + 1` vectors in port slot order (`final_rf`, then `attn_r[l]`, `mlp_rf[l]` per layer), each
    /// value 1 canonical base element, `u64` LE. `None` when no version-4 proof-end runs or in the
    /// private profile (RS14 is absent there: the row scales are slots of oracle 6).
    pub fn absorb_rs14(
        t: &mut Transcript,
        final_rf: &[B],
        attn_r: &[Vec<B>],
        mlp_rf: &[Vec<B>],
    ) -> Result<Option<Rs14>, String> {
        const SHAPE: &str = "row-scale vectors not of the statement's shape";
        let lay = END.with(|e| e.borrow().as_ref().map(|s| (s.lay.layers as usize, s.lay.seq as usize, s.br.mode)));
        let Some((layers, rows, mode)) = lay else { return Ok(None) };
        if mode != MODE_OPEN {
            return Ok(None);
        }
        let ok = |v: &[B]| v.len() == rows && zkml_reduction::resident::attn::sound::row_scales_are_positive_dyadics(v);
        if attn_r.len() != layers || mlp_rf.len() != layers || !ok(final_rf) || !attn_r.iter().all(|v| ok(v)) || !mlp_rf.iter().all(|v| ok(v)) {
            return Err(SHAPE.to_string());
        }
        let n_vec = 2 * layers + 1;
        let mut rec = Vec::with_capacity(16 + 8 * n_vec * rows);
        rec.extend_from_slice(b"FASRRS14");
        rec.extend_from_slice(&(n_vec as u32).to_le_bytes());
        rec.extend_from_slice(&(rows as u32).to_le_bytes());
        let mut put = |v: &[B]| {
            for x in v {
                rec.extend_from_slice(&zkml_reduction::fasr_next::field::canon(*x).to_le_bytes());
            }
        };
        put(final_rf);
        for l in 0..layers {
            put(&attn_r[l]);
            put(&mlp_rf[l]);
        }
        t.absorb_bytes(&rec);
        RS14_DONE.with(|d| d.set(true));
        Ok(Some(Rs14 { final_rf: final_rf.to_vec(), attn_r: attn_r.to_vec(), mlp_rf: mlp_rf.to_vec() }))
    }

    /// A copy of the finished proof-end bytes: model root, boundary root and
    /// the `O_end` wire (the writer runs twice: self check and file).
    pub fn out_parts() -> Option<([u8; 32], [u8; 32], Vec<u8>)> {
        END.with(|e| {
            let g = e.borrow();
            let o = g.as_ref()?.out.as_ref()?;
            Some((o.model_root, o.boundary_root, o.wire.clone()))
        })
    }

    /// The boundary root already absorbed by the training proof.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    pub(crate) fn boundary_root() -> Option<[u8; 32]> {
        END.with(|e| e.borrow().as_ref().filter(|s| s.head == 2 && !s.br_pending).map(|s| s.br.root))
    }

    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    pub(crate) fn model_root() -> Option<[u8; 32]> {
        END.with(|e| e.borrow().as_ref().filter(|s| s.head == 2).map(|s| s.mr.root))
    }

    /// Mode 7: the `O_end` mask root for the container (after `o_end`).
    pub fn out_mask_root() -> Option<[u8; 32]> {
        END.with(|e| e.borrow().as_ref()?.out.as_ref()?.mask_root)
    }

    /// The finished proof-end (after `o_end`); the writer takes it once.
    pub fn take_out() -> Option<EndOut> {
        END.with(|e| e.borrow_mut().as_mut().and_then(|s| s.out.take()))
    }

    /// Overwrite the slot cells (parallel explicit_bzero / volatile), then drop them.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn zero_slots(d: &mut SlotData) {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 19; // 4 MiB of 8-byte B words
        debug_assert_eq!(std::mem::size_of::<B>(), 8);
        debug_assert_eq!(unsafe { *(&B::from(0u64) as *const B as *const u64) }, 0u64);
        let zero_chunk = |ch: &mut [B]| {
            #[cfg(target_os = "linux")]
            {
                unsafe extern "C" {
                    fn explicit_bzero(s: *mut core::ffi::c_void, n: usize);
                }
                // SAFETY: `ch` is contiguous plain 8-byte `B` cells where 0 == `B::from(0u64)`.
                unsafe { explicit_bzero(ch.as_mut_ptr() as *mut core::ffi::c_void, std::mem::size_of_val(ch)) };
            }
            #[cfg(not(target_os = "linux"))]
            for c in ch.iter_mut() {
                // SAFETY: `c` is a valid, aligned `&mut` cell.
                unsafe { std::ptr::write_volatile(c, B::from(0u64)) };
            }
        };
        if std::thread::panicking() {
            // No rayon fan-out during unwind.
            for (_, cells) in d.iter_mut() {
                for ch in cells.chunks_mut(CHUNK) {
                    zero_chunk(ch);
                }
            }
        } else {
            d.par_iter_mut().for_each(|(_, cells)| {
                cells.par_chunks_mut(CHUNK).for_each(|ch| zero_chunk(ch));
            });
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        *d = Vec::new();
    }

    /// Zero passes run since start (the open profile must leave it at 0).
    pub static ZERO_PASSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Private: zero then drop. Open: the weights are public, drop only.
    fn release_slots(mode: EndMode, d: &mut SlotData) {
        if mode == EndMode::Private {
            ZERO_PASSES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            zero_slots(d);
        } else {
            *d = Vec::new();
        }
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn drop_state_slots(mode: EndMode, model: &mut SlotData, boundary: &mut SlotData) {
        if !model.is_empty() {
            release_slots(mode, model);
        }
        if !boundary.is_empty() {
            release_slots(mode, boundary);
        }
    }

    /// Scrubs any remaining private model and boundary slots on error or unwind.
    impl Drop for State {
        fn drop(&mut self) {
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            drop_state_slots(self.mode, &mut self.gpu.model, &mut self.gpu.boundary);
        }
    }

    /// Scrubs a `SlotData` buffer on early error or unwind unless disarmed.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    struct SlotDataGuard {
        mode: EndMode,
        data: SlotData,
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    impl SlotDataGuard {
        fn new(mode: EndMode, data: SlotData) -> Self {
            Self { mode, data }
        }

        fn into_inner(mut self) -> SlotData {
            std::mem::take(&mut self.data)
        }
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    impl Drop for SlotDataGuard {
        fn drop(&mut self) {
            if !self.data.is_empty() {
                release_slots(self.mode, &mut self.data);
            }
        }
    }

    #[cfg(test)]
    mod release_tests {
        use super::*;
        use std::sync::atomic::Ordering::SeqCst;
        use std::sync::Mutex;

        static ZERO_LOCK: Mutex<()> = Mutex::new(());

        #[test]
        fn the_open_profile_runs_no_zero_pass_and_the_private_profile_does() {
            let _g = ZERO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mk = || -> SlotData { vec![(0, vec![B::from(7u64); 4])] };
            let (mut open, mut prv) = (mk(), mk());
            let c0 = ZERO_PASSES.load(SeqCst);
            release_slots(EndMode::Open, &mut open);
            assert_eq!(ZERO_PASSES.load(SeqCst), c0, "open: the zero pass must not run");
            assert!(open.is_empty(), "open: the cells are dropped");
            release_slots(EndMode::Private, &mut prv);
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 1, "private: the zero pass runs");
            assert!(prv.is_empty(), "private: the cells are dropped after the pass");
        }

        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        #[test]
        fn state_drop_and_slot_guard_scrub_private_slots_on_drop_and_unwind() {
            let _g = ZERO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mk = || -> SlotData { vec![(0, vec![B::from(9u64); 8])] };
            let c0 = ZERO_PASSES.load(SeqCst);

            // Both non-empty private slots scrub on drop; empty slots are a no-op.
            let (mut m, mut b) = (mk(), mk());
            drop_state_slots(EndMode::Private, &mut m, &mut b);
            assert!(m.is_empty() && b.is_empty());
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 2, "private: model and boundary both scrubbed");
            drop_state_slots(EndMode::Private, &mut m, &mut b);
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 2, "already-released slots are not double-counted");

            // Open mode drops without running a zero pass.
            let (mut mo, mut bo) = (mk(), mk());
            drop_state_slots(EndMode::Open, &mut mo, &mut bo);
            assert!(mo.is_empty() && bo.is_empty());
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 2, "open: no zero pass");

            // Disarmed SlotDataGuard does not run a zero pass; armed guard does on panic unwind.
            let disarmed = SlotDataGuard::new(EndMode::Private, mk());
            let mut moved = disarmed.into_inner();
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 2, "disarmed guard skips scrub");
            release_slots(EndMode::Private, &mut moved);
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 3);

            let res = std::panic::catch_unwind(|| {
                let _armed = SlotDataGuard::new(EndMode::Private, mk());
                panic!("forced unwind with private SlotData");
            });
            assert!(res.is_err());
            assert_eq!(ZERO_PASSES.load(SeqCst), c0 + 4, "armed guard scrubs on panic unwind");
        }
    }

    /// Drop kept host-side `O_end` commitments while preserving `out` on normal completion (G-14).
    pub fn drop_kept_commitments() {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        END.with(|e| {
            if let Some(st) = e.borrow_mut().as_mut() {
                st.gpu.kept_model = None;
                st.gpu.kept_boundary = None;
            }
        });
    }

    /// Clear `END` (dropping any kept `O_end` commitments) before a seed wipe (G-14).
    pub fn drop_state() {
        END.with(|e| *e.borrow_mut() = None);
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        crate::tv::bwd_engine::clear_state();
    }

    /// Drop the state (the next proof starts clean) and wipe the seed.
    pub fn clear() {
        // Drop kept O_end commitments, PinRing, dcache, and front-cache before seed wipe (G-3/G-10/G-14).
        END.with(|e| *e.borrow_mut() = None);
        crate::skel::full::set_bwd_tail(None);
        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        crate::tv::bwd_engine::clear_state();
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::c2p_gpu::drain_dcache();
        }
        crate::skel::full::evict_front_cache();
        if let Err(e) = crate::skel::attempt::wipe() {
            eprintln!("[SEED] {e}");
        }
        zkml_reduction::skel::v4port::set_heads(None);
        RS14_DONE.with(|d| d.set(false));
        crate::v4_route::clear_staged();
        crate::resident::head::sound::clear_staged_logit();
    }

    /// Verify `SB14` row 12 matches `lay` (`0xB8`/`0xB9` for chain layouts);
    /// refused when the `SB14` magic or row 12 is absent.
    pub(crate) fn check_sb14_row12(lay: &EndLayout, sb14: &[u8]) -> Result<(), String> {
        let row12 = zkml_verifier::fasr_next::sb14_design_byte(sb14)
            .ok_or("end::begin: SB14 magic or row 12 absent")?;
        let ok = if lay.is_chain() {
            zkml_verifier::fasr_next::is_m1_chain_design(row12)
        } else if lay.bwd {
            row12 == zkml_verifier::statement_v14::DESIGN_M1
        } else {
            row12 == zkml_verifier::statement_v14::DESIGN_V14
        };
        if !ok {
            let want = if lay.is_chain() {
                "0xb8/0xb9"
            } else if lay.bwd {
                "0x38"
            } else {
                "0x18"
            };
            return Err(format!(
                "end::begin: SB14 row 12 ({row12:#04x}) disagrees with layout ({want})"
            ));
        }
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    mod gpu_impl {
        use super::*;
        use crate::c2p_gpu::{GpuSeed, Slot};
        use zkml_reduction::fasr_next::c2p::params::Params;
        use zkml_reduction::fasr_next::c2p_verify::{self as cv, Statement};
        use zkml_reduction::fasr_next::fs::FsChain;
        use zkml_reduction::skel::v4v::{end_chain, SYNC};

        fn slots(d: &SlotData) -> Vec<Slot<'_>> {
            d.iter().map(|(o, c)| Slot { offset: *o, cells: c }).collect()
        }

        /// Commit oracle 5, then oracle 6, for their roots only: the device
        /// state is freed at once and `o_end` redoes both (11.4 (k)). Under
        /// the attempt seed; refused inside [`with_shared_end_seed`].
        pub fn begin(lay: EndLayout, mode: EndMode, sb14: Vec<u8>, hiding: u8, model: SlotData, boundary: SlotData) -> Result<(), String> {
            let model = SlotDataGuard::new(mode, model);
            let boundary = SlotDataGuard::new(mode, boundary);
            if SHARED_SEED.with(|s| s.borrow().is_some()) {
                return Err("end::begin inside a shared end seed scope: call begin_shared".into());
            }
            if mode == EndMode::Private || zkml_verifier::fasr_next::sb14_design_byte(&sb14).is_some() {
                check_sb14_row12(&lay, &sb14)?;
            }
            let seed: *const GpuSeed = crate::skel::attempt::seed().map_err(|e| format!("seed: {e}"))?;
            begin_at(seed, false, lay, mode, sb14, hiding, model, boundary)
        }

        /// [`begin`] under the seed of the enclosing [`with_shared_end_seed`]
        /// scope; refused without one (no fallback to the attempt seed).
        pub fn begin_shared(lay: EndLayout, mode: EndMode, sb14: Vec<u8>, hiding: u8, model: SlotData, boundary: SlotData) -> Result<(), String> {
            let model = SlotDataGuard::new(mode, model);
            let boundary = SlotDataGuard::new(mode, boundary);
            let seed = SHARED_SEED
                .with(|s| *s.borrow())
                .ok_or("end::begin_shared outside a shared end seed scope")?;
            check_sb14_row12(&lay, &sb14)?;
            begin_at(seed, true, lay, mode, sb14, hiding, model, boundary)
        }

        #[allow(clippy::too_many_arguments)]
        fn begin_at(
            seed_ptr: *const GpuSeed,
            external_seed: bool,
            lay: EndLayout,
            mode: EndMode,
            sb14: Vec<u8>,
            hiding: u8,
            model: SlotDataGuard,
            boundary: SlotDataGuard,
        ) -> Result<(), String> {
            lay.check_mode(mode)?;
            // SAFETY: the attempt seed or the scope's seed, live for this call.
            let seed: &GpuSeed = unsafe { &*seed_ptr };
            // Private profile: oracle 6 holds the row scales and the logit row, known only after
            // the forward, so its root is computed later by `commit_boundary`, still before the
            // BR14 event (O-D1: MR14 before P1, BR14 the first P2 event).
            let pending = mode == EndMode::Private;
            let (mr, br, kept_model, kept_boundary) = {
                let mut pr = EndProver::new(seed, Params::SETTLED, lay.clone(), mode);
                let mr = pr.commit_host(ORACLE_MODEL, &slots(&model.data))?;
                let km = Some(pr.take_dropped(ORACLE_MODEL)?);
                let (br, kb) = if pending {
                    (root_record(&lay, mode, ORACLE_BOUNDARY, [0u8; 32]), None)
                } else {
                    let br = pr.commit_host(ORACLE_BOUNDARY, &slots(&boundary.data))?;
                    (br, Some(pr.take_dropped(ORACLE_BOUNDARY)?))
                };
                (mr, br, km, kb)
            };
            if !pending {
                zkml_reduction::skel::v4port::set_heads(Some((mr.bytes(), br.bytes())));
            }
            let st = State {
                lay,
                mr,
                br,
                br_pending: pending,
                head: 0,
                mode,
                out: None,
                gpu: Gpu {
                    seed: seed_ptr,
                    external_seed,
                    sb14,
                    hiding,
                    model: model.into_inner(),
                    boundary: boundary.into_inner(),
                    has_wgrad_masks: false,
                    has_gradient_bridge: false,
                    kept_model,
                    kept_boundary,
                    retained_model: None,
                    retained_boundary: None,
                },
            };
            END.with(|e| *e.borrow_mut() = Some(st));
            Ok(())
        }

        /// M1 step: the D-s mask book of the backward units in the MSC slot buffer.
        /// Self-check only: each `O_end` claim that reads oracle 6, against the slot data.
        #[cfg(feature = "field_k3")]
        fn lin_selfcheck(lay: &EndLayout, lin: &[crate::c2p_gpu::LinClaim<crate::goldilocks::Ext>], model: &SlotData, boundary: &SlotData) {
            use crate::goldilocks::{lift, Ext};
            use ark_ff::{One, Zero};
            let mle = |d: &SlotData, at: u64, point: &[Ext]| -> Ext {
                let n = 1u64 << point.len();
                let mut t = vec![Ext::one()];
                for &r in point {
                    let hi: Vec<Ext> = t.iter().map(|&v| v * r).collect();
                    let lo: Vec<Ext> = t.iter().zip(&hi).map(|(&v, &h)| v - h).collect();
                    t = lo.into_iter().chain(hi).collect();
                }
                let mut s = Ext::zero();
                for (off, c) in d.iter() {
                    let (lo, hi) = (at.max(*off), (at + n).min(off + c.len() as u64));
                    for i in lo..hi {
                        s += t[(i - at) as usize] * lift(c[(i - off) as usize]);
                    }
                }
                s
            };
            let (mut seen, mut bad) = (0usize, 0usize);
            for (i, c) in lin.iter().enumerate() {
                if !c.terms.iter().any(|t| t.x == 1) {
                    continue;
                }
                seen += 1;
                let s = c.terms.iter().fold(Ext::zero(), |s, t| s + t.coef * mle(if t.x == 0 { model } else { boundary }, t.offset, &t.point));
                if s != c.value {
                    bad += 1;
                    if bad <= 12 {
                        eprintln!("[V4] LINCHECK FAIL claim {i}: {} terms", c.terms.len());
                        for t in &c.terms {
                            let o = ORACLE_MODEL + t.x as u32;
                            let s = lay.slots.iter().find(|s| s.oracle == o && t.offset >= s.offset && t.offset < s.offset + (1u64 << s.log_size));
                            let nm = s.map_or("?".to_string(), |s| format!("{}+{} (2^{})", s.name, t.offset - s.offset, s.log_size));
                            let y = mle(if t.x == 0 { model } else { boundary }, t.offset, &t.point);
                            eprintln!("[V4]   x{} {nm} 2^{} mle zero {}", t.x, t.log_size, y.is_zero());
                        }
                    }
                }
            }
            eprintln!("[V4] LINCHECK {seen} claims on oracle 6 of {}, {bad} false", lin.len());
        }

        #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
        fn fill_bwd_cells(cells: &mut [u64], lay: &EndLayout) -> Result<(), String> {
            if lay.is_chain() {
                crate::tv::bwd_engine::fill_chain_mask_cells(cells, lay.seq, lay.layers, lay.msc_base())
            } else {
                crate::tv::bwd_engine::fill_mask_cells(cells, lay.seq, lay.layers, lay.msc_base())
            }
        }

        #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
        fn fill_bwd_cells(_: &mut [u64], _: &EndLayout) -> Result<(), String> {
            Err("commit_boundary: an M1 step needs a cuda_kernels and field_k3 build".into())
        }

        /// Private profile: commit oracle 6 with the slots staged from the forward (row scales, logit
        /// row; `extra`, sorted, no overlap) and the MSC mask cells (from the layout and the seed),
        /// right before the BR14 event. The slot list is the layout's.
        pub fn commit_boundary(extra: SlotData) -> Result<(), String> {
            commit_boundary_inner(extra, None, None)
        }

        /// Commit the complete canonical BR14 mask span from the same secret
        /// mask sets that will be used for the GEMM reductions.
        #[cfg(feature = "field_k3")]
        pub fn commit_boundary_with_wgrad_masks(
            extra: SlotData,
            masks: &[crate::tv::b3_gemm_gpu::B3GemmMasks],
            bridge: Option<zkml_reduction::wipe::SecretVec<B>>,
            mut up_and_masks: zkml_reduction::wipe::SecretVec<B>,
        ) -> Result<(), String> {
            use zkml_reduction::tv::b3_gemm_ver::BR14_WGRAD_MASK_BASE;
            use zkml_reduction::tv::b3_mlp_up::UP_BR14_BASE;
            let extra = SlotDataGuard::new(EndMode::Private, extra);
            let packed = crate::tv::b3_gemm_gpu::pack_br14_wgrad_masks(masks)?;
            let off = (BR14_WGRAD_MASK_BASE - UP_BR14_BASE) as usize;
            let tail = up_and_masks.get_mut(off..).filter(|tail| tail.len() == packed.len())
                .ok_or("invalid BR14 weight-gradient mask tail")?;
            tail.copy_from_slice(&packed);
            commit_boundary_inner(extra.into_inner(), Some(up_and_masks), bridge)
        }

        fn commit_boundary_inner(
            extra: SlotData,
            wgrad_masks: Option<zkml_reduction::wipe::SecretVec<B>>,
            gradient_bridge: Option<zkml_reduction::wipe::SecretVec<B>>,
        ) -> Result<(), String> {
            let mut extra = SlotDataGuard::new(EndMode::Private, extra);
            let mut st = END.with(|e| e.borrow_mut().take()).ok_or("commit_boundary before begin")?;
            extra.mode = st.mode;
            let res = (|| -> Result<(), String> {
                if !st.br_pending {
                    return Err("commit_boundary: the boundary is already committed".into());
                }
                // Z2-B: at 0xF5 the buffer is allocated once at the whole slot (the head units' round
                // blocks and home scalars go after the weight rounds), so no growth frees a mask buffer
                let mut slot = crate::skel::msc_route::head_slot_cells(st.lay.seq, st.lay.layers)?;
                // M1 step: the whole slot, for the D-s blocks and the backward scalar region
                if st.lay.bwd {
                    slot = Some(st.lay.slot("msc", ORACLE_BOUNDARY).map(|s| 1usize << s.log_size).ok_or("commit_boundary: no msc slot")?);
                }
                // `cells` scrubs itself on drop: every `?` below and every unwind
                let mut cells = match &st.lay.dims {
                    Some(d) => {
                        let sd = zkml_reduction::skel::msc_prove::SchedDims {
                            layers: d.n_layers as u32,
                            n_q_heads: d.n_q_heads as u32,
                            n_kv_heads: d.n_kv_heads as u32,
                            nm: d.n_model_vars as u32,
                            nd: d.n_dim_vars as u32,
                            nf: d.n_ff_vars as u32,
                            nvocab: d.n_vocab_vars as u32,
                        };
                        if st.lay.is_chain() {
                            // Stage B.2 chained mode: 106 forward + 105 raised backward W-DS blocks.
                            crate::skel::msc_route::mask_slot_cells_m1_chain(&sd, slot)?
                        } else {
                            // Stage A / forward: forward weight blocks only.
                            crate::skel::msc_route::mask_slot_cells_dims(&sd, false, slot)?
                        }
                    }
                    None => crate::skel::msc_route::mask_slot_cells(st.lay.layers, slot)?,
                };
                crate::skel::msc_route::head_slot_fill(st.lay.seq, st.lay.layers, &mut cells)?;
                if st.lay.bwd {
                    fill_bwd_cells(&mut cells, &st.lay)?;
                }
                let msc = st.lay.msc_base();
                let b_guard = SlotDataGuard::new(st.mode, vec![(msc, cells.iter().map(|&x| B::from(x)).collect())]);
                drop(cells);
                for (off, cells) in extra.data.iter() {
                    let s = st.lay.slots.iter().find(|s| s.oracle == ORACLE_BOUNDARY && *off >= s.offset && *off < s.offset + (1u64 << s.log_size));
                    if (s.is_none() && !st.lay.in_b3_region(*off, cells.len() as u64)) || *off == msc {
                        return Err(format!("commit_boundary: slot data at cell {off} is not a slot of the layout ({} cells)", cells.len()));
                    }
                }
                st.gpu.boundary.extend(extra.into_inner());
                st.gpu.boundary.extend(b_guard.into_inner());
                st.gpu.boundary.sort_by_key(|x| x.0);
                let mut pr = EndProver::new(st.gpu.seed(), Params::SETTLED, st.lay.clone(), st.mode);
                let mut boundary = slots(&st.gpu.boundary);
                let mut extensions = Vec::new();
                for (bridge, cells) in [(false, wgrad_masks), (true, gradient_bridge)] {
                    if let Some(cells) = cells {
                        let (offset, len) = pr.allow_b3_span(bridge)?;
                        if cells.len() as u64 != len || boundary.iter().any(|slot| slot.offset == offset) {
                            return Err("invalid or duplicate BR14 extension span".into());
                        }
                        extensions.push((bridge, offset, cells));
                    }
                }
                boundary.extend(extensions.iter().map(|(_, offset, cells)| Slot { offset: *offset, cells }));
                boundary.sort_by_key(|slot| slot.offset);
                let br = pr.commit_host(ORACLE_BOUNDARY, &boundary)?;
                st.gpu.kept_boundary = Some(pr.take_dropped(ORACLE_BOUNDARY)?);
                drop(boundary);
                for (bridge, offset, cells) in extensions {
                    st.gpu.boundary.push((offset, cells.into_inner()));
                    if bridge {
                        st.gpu.has_gradient_bridge = true;
                    } else {
                        st.gpu.has_wgrad_masks = true;
                    }
                }
                st.gpu.boundary.sort_by_key(|slot| slot.0);
                st.br = br;
                st.br_pending = false;
                eprintln!("[V4] BR14 (private, after the forward): root {}..", st.br.root.iter().take(8).map(|x| format!("{x:02x}")).collect::<String>());
                zkml_reduction::skel::v4port::set_heads(Some((st.mr.bytes(), st.br.bytes())));
                Ok(())
            })();
            END.with(|e| *e.borrow_mut() = Some(st));
            res
        }

        /// `O_end` (11.4 (f)): after the last claim on oracle 5 or 6. The
        /// claims come from the route sink; `C_end` is built from `t`.
        pub fn o_end(t: &mut Transcript) {
            let Some(mut st) = END.with(|e| e.borrow_mut().take()) else { return };
            crate::skel::attempt::abort_point("before_o_end");
            assert_eq!(st.head, 2, "version 4: O_end before MR14 and BR14");
            let c2_lin = route::take_lin();
            let claims = route::take().expect("version 4: O_end without the claim sink");
            let counts = claims.counts();
            if st.mode == EndMode::Open {
                let want = route::schedule_open(st.lay.layers);
                assert_eq!(counts, want, "claim count differs from the schedule: got {counts:?}, schedule {want:?}");
            }
            let (km, kb) = (st.gpu.kept_model.take(), st.gpu.kept_boundary.take());
            let g = &st.gpu;
            let mut pr = EndProver::new(g.seed(), Params::SETTLED, st.lay.clone(), st.mode);
            if g.has_wgrad_masks {
                pr.allow_b3_span(false).unwrap_or_else(|e| panic!("O_end restore boundary masks: {e}"));
            }
            if g.has_gradient_bridge {
                pr.allow_b3_span(true).unwrap_or_else(|e| panic!("O_end restore gradient bridge: {e}"));
            }
            let mr = match km {
                Some(kept) => pr.restore_host(ORACLE_MODEL, kept, &slots(&g.model)),
                None => pr.commit_host(ORACLE_MODEL, &slots(&g.model)),
            }
            .unwrap_or_else(|e| panic!("O_end restore model: {e}"));
            let br = match kb {
                Some(kept) => pr.restore_host(ORACLE_BOUNDARY, kept, &slots(&g.boundary)),
                None => pr.commit_host(ORACLE_BOUNDARY, &slots(&g.boundary)),
            }
            .unwrap_or_else(|e| panic!("O_end restore boundary: {e}"));
            assert_eq!((&mr, &br), (&st.mr, &st.br), "version 4: the redone model or boundary root differs");
            pr.claims = claims;
            if st.mode == EndMode::Private {
                // The closing claims of the masked weight sum-checks (11.6 (b), (d)) and the
                // (c2) claims, terms and claims sorted by their T2 bytes (11.6 (b) canonical order).
                let mut msc = if st.lay.is_chain() {
                    let (lin_c, _msgs, _raised) = crate::skel::msc_route::take_chain().unwrap_or_else(|e| panic!("O_end: {e}"));
                    lin_c
                } else {
                    let (lin_c, _msgs) = crate::skel::msc_route::take().unwrap_or_else(|e| panic!("O_end: {e}"));
                    lin_c
                };
                // Z2-B: 1 sigma claim per masked head unit joins the oracle 6 list (0xF5 only)
                msc.extend(crate::skel::msc_route::head_sigma_claims().unwrap_or_else(|e| panic!("O_end: {e}")));
                // M1 step: 1 closing claim per backward D-s unit (empty without `bwd`)
                msc.extend(crate::skel::msc_route::take_bwd_lin());
                #[cfg(feature = "field_k3")]
                msc.extend(crate::tv::bwd_engine::take_nano_wgrad_end().unwrap_or_else(|e| panic!("O_end: {e}")));
                #[cfg(feature = "field_k3")]
                if g.has_gradient_bridge {
                    msc.extend(crate::tv::b3_attention_numerator_run::take_forward().unwrap_or_else(|e| panic!("O_end: {e}")));
                    msc.extend(crate::tv::b3_mlp_up_run::take_forward().unwrap_or_else(|e| panic!("O_end: {e}")));
                }
                let mut lin: Vec<cv::verify::LinClaim> = msc.iter().map(super::super::c2::msc_to_cv).collect();
                lin.extend(c2_lin);
                for c in lin.iter_mut() {
                    c.terms.sort_by_key(|t| t.bytes());
                }
                lin.sort_by_key(|c| c.bytes());
                pr.lin = lin
                    .iter()
                    .map(|c| crate::c2p_gpu::LinClaim {
                        terms: c
                            .terms
                            .iter()
                            .map(|t| crate::c2p_gpu::LinTerm {
                                x: (t.oracle - ORACLE_MODEL) as usize,
                                offset: t.offset,
                                log_size: t.log_size,
                                point: t.point.iter().map(super::super::c2::from_gf).collect(),
                                coef: super::super::c2::from_gf(&t.coef),
                            })
                            .collect(),
                        value: super::super::c2::from_gf(&c.value),
                    })
                    .collect();
                #[cfg(feature = "field_k3")]
                if st.lay.bwd && zkml_reduction::runtime::flag("ZKML_BWD_SELFCHECK") {
                    lin_selfcheck(&st.lay, &pr.lin, &g.model, &g.boundary);
                }
            }
            let cst = Statement::proof_end_at(st.lay.model, st.lay.boundary, st.mode.byte());
            let mut ch = end_chain(&t.digest(), &cst, &cv::verify::SETTLED, g.hiding, &g.sb14);
            let external = st.gpu.external_seed;
            let (ep, retained) = if external {
                let (ep, mr_live, br_live) = pr.finish_retaining(&mut ch).unwrap_or_else(|e| panic!("O_end: {e}"));
                (ep, Some((mr_live, br_live)))
            } else {
                (pr.finish(&mut ch).unwrap_or_else(|e| panic!("O_end: {e}")), None)
            };
            if let Some((mr_live, br_live)) = retained {
                let seed = st.gpu.seed();
                assert!(
                    mr_live.committed_under(seed) && br_live.committed_under(seed),
                    "O_end: a retained MR14/BR14 handle is not under the shared seed"
                );
                st.gpu.retained_model = Some(mr_live);
                st.gpu.retained_boundary = Some(br_live);
            }
            crate::skel::v4::mode7_complete(st.mode, ep.mask_root.is_some()).unwrap_or_else(|e| panic!("O_end: {e}"));
            t.absorb_bytes(SYNC);
            t.absorb_bytes(&ch.digest());
            eprintln!("[V4] O_end: wire {} B, claims model {} boundary {}", ep.wire.len(), counts.0, counts.1);
            st.out = Some(EndOut { model_root: ep.model_root, boundary_root: ep.boundary_root, wire: ep.wire, counts, mask_root: ep.mask_root });
            release_slots(st.mode, &mut st.gpu.model);
            release_slots(st.mode, &mut st.gpu.boundary);
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::skel::mask_audit::print();
            // The opening wire is complete: the attempt's seed is wiped here (L5).
            // Its dangling check counts only commitments under that seed, so
            // retained handles under a shared seed are not counted.
            fn wipe_attempt() -> Result<(), String> {
                #[cfg(feature = "seed_probe")]
                let r = crate::skel::attempt::wipe_strict();
                #[cfg(not(feature = "seed_probe"))]
                let r = crate::skel::attempt::wipe();
                r
            }
            let attempt_key = if crate::skel::attempt::live() {
                crate::skel::attempt::seed().ok().map(crate::c2p_gpu::seed_key)
            } else {
                None
            };
            let wiped = match attempt_key {
                Some(k) => crate::c2p_gpu::with_wipe_target(k, wipe_attempt),
                None => wipe_attempt(),
            };
            if let Err(e) = wiped {
                panic!("O_end: {e}");
            }
            crate::skel::attempt::report("o_end");
            crate::skel::attempt::abort_point("after_o_end");
            END.with(|e| *e.borrow_mut() = Some(st));
        }
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub use gpu_impl::{begin, begin_shared, commit_boundary, o_end};
    #[cfg(all(any(feature = "cuda", feature = "cuda_kernels"), feature = "field_k3"))]
    pub use gpu_impl::commit_boundary_with_wgrad_masks;

    /// Without a GPU build there is no proof-end: the sink stays and the
    /// caller refuses by name.
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    pub fn o_end(_: &mut Transcript) {}

    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    pub fn commit_boundary(_: SlotData) -> Result<(), String> {
        Err("statement version 4 needs a build with cuda_kernels".into())
    }

    /// The prover's `absorb_rs14` and the verifier's `rs14_record` give the same bytes on `t`.
    #[cfg(all(test, not(any(feature = "cuda", feature = "cuda_kernels"))))]
    mod rs14_bytes {
        use super::*;
        use zkml_reduction::skel::v4port::rs14_record;

        fn vecs(layers: usize, rows: usize) -> (Vec<B>, Vec<Vec<B>>, Vec<Vec<B>>) {
            let one = |slot: usize| -> Vec<B> {
                (0..rows).map(|i| B::from((1 + (i * 7 + slot * 13) % 97) as u64) * zkml_reduction::wide::pow2::<B>(-6)).collect()
            };
            (one(0), (0..layers).map(|l| one(1 + 2 * l)).collect(), (0..layers).map(|l| one(2 + 2 * l)).collect())
        }

        fn install(layers: u32) {
            let lay = EndLayout::pe(1, 128, layers).unwrap();
            let rec = |kind| RootRecord { kind, root: [3; 32], log_n: 21, log_m: 3, mode: MODE_OPEN };
            let st = State { lay, mr: rec(RootKind::Model), br: rec(RootKind::Boundary), br_pending: false, head: 2, mode: EndMode::Open, out: None };
            END.with(|e| *e.borrow_mut() = Some(st));
        }

        fn digest_of(bytes: &[u8]) -> [u8; 32] {
            let mut t = Transcript::new(b"rs14-bytes");
            t.absorb_bytes(bytes);
            t.digest()
        }

        #[test]
        fn the_provers_record_and_the_verifiers_rs14_record_are_the_same_bytes() {
            for layers in [1usize, 2] {
                install(layers as u32);
                let (f, a, m) = vecs(layers, 128);
                let mut tp = Transcript::new(b"rs14-bytes");
                absorb_rs14(&mut tp, &f, &a, &m).unwrap().expect("open profile at a registered layout");
                let rec = rs14_record(layers, 128, &f, &a, &m).unwrap();
                assert_eq!(rec.len(), 16 + 8 * (2 * layers + 1) * 128, "L = {layers}");
                assert_eq!(tp.digest(), digest_of(&rec), "L = {layers}: prover bytes = verifier bytes");
                // mutant: 2 slots reordered (attention and MLP vectors of layer 0 swapped) must differ
                let mut a2 = a.clone();
                let mut m2 = m.clone();
                std::mem::swap(&mut a2[0], &mut m2[0]);
                let swapped = rs14_record(layers, 128, &f, &a2, &m2).unwrap();
                assert_ne!(tp.digest(), digest_of(&swapped), "L = {layers}: reordered slots differ");
                clear();
            }
        }
    }
}

/// 11.4 (c2), private profile: the port's committed row-scale and logit-row columns and their
/// multiplicities as oracle-6 slots (staged from the forward, before BR14), and the joined
/// openings as linear claims built by the shared (c2) builder from the prover's own `(z*, y)`.
pub mod c2 {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use zkml_reduction::fasr_next::field::canon;

    fn slot(lay: &EndLayout, name: &str) -> Result<(u64, u32), String> {
        lay.slot(name, ORACLE_BOUNDARY).map(|s| (s.offset, s.log_size)).ok_or_else(|| format!("(c2): no oracle-6 slot {name}"))
    }

    /// Port slot of row-scale vector `v` (`v = 2 l` attention norm, `2 l + 1` MLP norm, `2 L` final).
    pub fn rowscale_port_slot(v: usize, layers: usize) -> usize {
        if v == 2 * layers { 0 } else { v + 1 }
    }

    /// The `2 L + 1` mantissa vectors of the port message (`msg[p 2^ns + i]`) into `rowscale_vec_v`.
    pub fn rowscale_slots(lay: &EndLayout, msg: &[B], ns: usize) -> Result<Vec<(u64, Vec<B>)>, String> {
        let l = lay.layers as usize;
        (0..2 * l + 1)
            .map(|v| {
                let (off, log) = slot(lay, &format!("rowscale_vec_{v}"))?;
                if log as usize != ns {
                    return Err(format!("(c2): rowscale_vec_{v} holds 2^{log} rows, the port 2^{ns}"));
                }
                let p = rowscale_port_slot(v, l) << ns;
                let cells = msg.get(p..p + (1 << ns)).ok_or("(c2): row-scale message shorter than its slots")?;
                Ok((off, cells.to_vec()))
            })
            .collect()
    }

    /// Port slot of logit column `k` (`k = 0` mantissas, `k = 1 .. 4` limbs `k - 1`).
    pub fn logit_port_slot(k: usize) -> usize {
        if k == 0 { 0 } else { 3 + k }
    }

    /// The 5 live logit columns (row `i = 0`; `R = 1`) into `logit_col_k`; rows `i >= 1` must be 0.
    pub fn logit_slots(lay: &EndLayout, msg: &[B], n_v: usize, n_r: usize) -> Result<Vec<(u64, Vec<B>)>, String> {
        (0..5)
            .map(|k| {
                let (off, log) = slot(lay, &format!("logit_col_{k}"))?;
                if log as usize != n_v {
                    return Err(format!("(c2): logit_col_{k} holds 2^{log} cells, the port row 2^{n_v}"));
                }
                let p = logit_port_slot(k) << (n_v + n_r);
                let all = msg.get(p..p + (1 << (n_v + n_r))).ok_or("(c2): logit message shorter than its slots")?;
                if all[1 << n_v..].iter().any(|x| canon(*x) != 0) {
                    return Err("(c2): a logit row other than i = 0 is nonzero (R = 1 only at statement version 4)".into());
                }
                Ok((off, all[..1 << n_v].to_vec()))
            })
            .collect()
    }

    /// Multiplicities of the integer values `vals` over the table `{0 .. 2^log - 1}` into slot `name`.
    pub fn mult_slot(lay: &EndLayout, name: &str, vals: impl Iterator<Item = u64>) -> Result<(u64, Vec<B>), String> {
        let (off, log) = slot(lay, name)?;
        let mut m = vec![0u64; 1 << log];
        for x in vals {
            *m.get_mut(x as usize).ok_or_else(|| format!("(c2): {name}: value {x} outside 2^{log}"))? += 1;
        }
        Ok((off, m.into_iter().map(B::from).collect()))
    }

    /// Row-scale range-table index `(u - 1) / 2` of each committed mantissa (ones filler included).
    pub fn rowscale_range_vals(msg: &[B]) -> impl Iterator<Item = u64> + '_ {
        msg.iter().map(|u| (canon(*u) - 1) / 2)
    }

    use zkml_reduction::fasr_next::c2p_verify::{gf, verify as cvv};

    /// The prover's GF(p^3) element in the (c2) builder's field type (same bytes).
    pub fn to_gf(x: E) -> gf::E {
        use zkml_reduction::fasr_next::field::ChallengeField;
        let mut b = [0u8; 24];
        x.write_le(&mut b);
        gf::E::from_bytes(&b).expect("a canonical GF(p^3) element")
    }

    pub fn from_gf(x: &gf::E) -> E {
        use zkml_reduction::fasr_next::field::ChallengeField;
        E::read_le(&(*x).to_bytes()).expect("a canonical GF(p^3) element")
    }

    /// An MSC closing claim in the T2 claim type (same terms, same bytes).
    pub fn msc_to_cv(c: &zkml_reduction::fasr_next::msc::LinClaim<zkml_reduction::goldilocks::Ext>) -> cvv::LinClaim {
        let e = |x: &zkml_reduction::goldilocks::Ext| to_gf(route_e(*x));
        cvv::LinClaim {
            terms: c
                .terms
                .iter()
                .map(|t| cvv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point: t.point.iter().map(e).collect(), coef: e(&t.coef) })
                .collect(),
            value: e(&c.value),
        }
    }

    #[cfg(feature = "field_k3")]
    fn route_e(x: zkml_reduction::goldilocks::Ext) -> E {
        x
    }
    #[cfg(not(feature = "field_k3"))]
    fn route_e(_: zkml_reduction::goldilocks::Ext) -> E {
        unreachable!("statement version 4 needs a field_k3 build")
    }

    #[cfg(feature = "field_k3")]
    fn route_ext(x: E) -> zkml_reduction::goldilocks::Ext {
        x
    }
    #[cfg(not(feature = "field_k3"))]
    fn route_ext(_: E) -> zkml_reduction::goldilocks::Ext {
        unreachable!("statement version 4 needs a field_k3 build")
    }

    /// The row-scale joined opening as 1 linear claim (rule 1 (a)): value `y - c0`.
    pub fn rowscale_joined(lay: &EndLayout, z: &[E], y: E) -> Result<(), String> {
        let zg: Vec<gf::E> = z.iter().map(|x| to_gf(*x)).collect();
        let mut c = zkml_reduction::fasr_next::c2p_verify::v4::rowscale_claim_opts((1, lay.seq, lay.layers), lay.pe_opts_ex(), &zg, to_gf(y))
            .map_err(|e| format!("(c2) row scales: {e:?}"))?;
        head_term(&mut c, crate::skel::msc_route::HEAD_SITE_ROWSCALE, y)?;
        route::lin_claim(c);
        Ok(())
    }

    /// Z2-B (E-32 form A): at a masked head unit the joined claim carries the masked final `y` and
    /// gets the scalar-group term of the unit's closing (see `V4Verifier::head_final`). Other sites
    /// and bytes: the claim as is.
    fn head_term(c: &mut cvv::LinClaim, site: &str, y: E) -> Result<(), String> {
        let Some(t) = crate::skel::msc_route::head_final_term(site, route_ext(y))? else { return Ok(()) };
        c.terms.push(cvv::LinTerm {
            oracle: t.oracle,
            offset: t.offset,
            log_size: t.log_size,
            point: t.point.iter().map(|x| to_gf(route_e(*x))).collect(),
            coef: to_gf(route_e(t.coef)),
        });
        Ok(())
    }

    /// The logit-row joined opening as 1 linear claim (rule 1 (b)): value `y`.
    pub fn logit_joined(lay: &EndLayout, z: &[E], y: E) -> Result<(), String> {
        let zg: Vec<gf::E> = z.iter().map(|x| to_gf(*x)).collect();
        let mut c = zkml_reduction::fasr_next::c2p_verify::v4::logit_claim_opts((1, lay.seq, lay.layers), lay.pe_opts_ex(), &zg, to_gf(y))
            .map_err(|e| format!("(c2) logit row: {e:?}"))?;
        head_term(&mut c, crate::skel::msc_route::HEAD_SITE_LOGIT, y)?;
        route::lin_claim(c);
        Ok(())
    }

    /// A port joined opening (`rowscale` or `logit`) as its linear claim, on this proof's layout.
    pub fn joined(which: &str, point: &[zkml_reduction::goldilocks::Ext], value: zkml_reduction::goldilocks::Ext) -> Result<(), String> {
        let lay = end::layout().ok_or("(c2): no proof-end layout")?;
        let z: Vec<E> = point.iter().map(|x| route_e(*x)).collect();
        match which {
            "rowscale" => rowscale_joined(&lay, &z, route_e(value)),
            "logit" => logit_joined(&lay, &z, route_e(value)),
            _ => Err(format!("(c2): no joined opening {which}")),
        }
    }
}

/// Host-staged `mlp.h` cast DS at statement version 4 (spec 11.3 (e)): the
/// witness of D1's reference, refused by name before any commitment, and the
/// full DS (cast `delta_t` terms and the 11 B1 terms under 1 lambda).
pub mod mlph_v4 {
    use zkml_reduction::cast_exact_ref::b1::{self, B1Wit, Ext, DsFail, N_TERMS};
    use zkml_reduction::cast_exact_ref::mlph::{self, CastCols, FullProof, FullPub};
    use zkml_reduction::cast_exact_ref::CastSpec;
    use zkml_reduction::fasr_next::field::lift_centred;
    use zkml_reduction::goldilocks::Goldilocks as B;

    /// `w = h 2^h_an` as signed integers of the cells (`h` base elements).
    pub fn w_ints(h: &[B], h_an: u32) -> Vec<i128> {
        h.iter().map(|&x| lift_centred(x * B::from(1u64 << h_an))).collect()
    }

    /// The B1 witness and the cast columns; `Err` is the refusal name.
    pub fn stage(spec: CastSpec, n_c: usize, w: &[i128]) -> Result<(B1Wit, CastCols), &'static str> {
        let wit = b1::build(spec, n_c, w).map_err(|e| e.name())?;
        let cc = mlph::cast_cols(spec, &wit);
        Ok((wit, cc))
    }

    /// The statement of the DS from the challenges the caller squeezed after
    /// `zeta` (`cast/batch` x 2k for `delta`).
    pub fn full_pub<E: Ext>(wit: &B1Wit, cc: &CastCols, zeta: Vec<E>, delta: Vec<E>) -> FullPub<E> {
        let c = &wit.cols;
        let lam_t = mlph::honest_lambda_t(cc, &zeta);
        let b1 = b1::B1Pub { n_c: c.n_c, n_b: c.n_b, zeta, f: c.f, f_lo: c.f_lo };
        FullPub { b1, k: cc.k, delta, lam_t }
    }

    /// The DS prover; `ch` absorbs each `[s(0), s(2), s(3)]` and squeezes.
    pub fn prove<E: Ext>(
        p: &FullPub<E>,
        wit: &B1Wit,
        cc: &CastCols,
        lam: &[E; N_TERMS],
        ch: &mut dyn FnMut(&[E; 3]) -> E,
    ) -> FullProof<E> {
        mlph::ds_prove_full(p, &wit.cols, cc, lam, None, ch)
    }

    pub fn verify<E: Ext>(p: &FullPub<E>, lam: &[E; N_TERMS], pr: &FullProof<E>) -> Result<(), DsFail> {
        let sent: Vec<[E; 3]> = (0..pr.evals.len()).map(|j| pr.sent(j)).collect();
        mlph::ds_verify_full(p, lam, &sent, &pr.rho, &pr.finals)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_unverified_v4_file_is_refused_unless_the_debug_flag_is_1() {
        use super::write_unverified_allowed as ok;
        assert!(!ok(false, true, None), "default refuses");
        assert!(!ok(false, true, Some("0")));
        assert!(!ok(false, false, Some("1")), "version 3 never");
        assert!(ok(false, true, Some("1")));
        assert!(ok(true, true, None));
    }

    use super::*;
    use zkml_reduction::fasr_next::field::ChallengeField;

    #[test]
    fn c2_staging_maps_the_port_slots_by_name() {
        use crate::goldilocks::Goldilocks as B;
        let lay = EndLayout::pe(1, 128, 1).unwrap();
        // row scales: v = 0 attention norm (port slot 1), v = 1 MLP norm (2), v = 2 final (0)
        assert_eq!([0, 1, 2].map(|v| c2::rowscale_port_slot(v, 1)), [1, 2, 0]);
        assert_eq!([0, 1, 4].map(c2::logit_port_slot), [0, 4, 7]);
        let ns = 7;
        let msg: Vec<B> = (0..4u64 << ns).map(|i| B::from(2 * (i >> ns) + 1)).collect();
        let rs = c2::rowscale_slots(&lay, &msg, ns).unwrap();
        let want = |name: &str| lay.slot(name, ORACLE_BOUNDARY).unwrap().offset;
        assert_eq!(rs[0], (want("rowscale_vec_0"), vec![B::from(3u64); 1 << ns]));
        assert_eq!(rs[2], (want("rowscale_vec_2"), vec![B::from(1u64); 1 << ns]));
        assert!(c2::rowscale_slots(&lay, &msg, ns + 1).is_err(), "rows of another shape");
        let (off, m) = c2::mult_slot(&lay, "rowscale_mult", c2::rowscale_range_vals(&msg)).unwrap();
        assert_eq!(off, want("rowscale_mult"));
        assert_eq!((m[0], m[3], m[4]), (B::from(1u64 << ns), B::from(1u64 << ns), B::from(0u64)));
        assert!(c2::mult_slot(&lay, "logit_limb_mult", [1u64 << 15].into_iter()).is_err(), "value outside the table");
        let (n_v, n_r) = (17, 1);
        let mut lm = vec![B::from(0u64); 8 << (n_v + n_r)];
        lm[5] = B::from(9u64);
        lm[(4 << (n_v + n_r)) + 6] = B::from(2u64);
        let ls = c2::logit_slots(&lay, &lm, n_v, n_r).unwrap();
        assert_eq!((ls[0].1[5], ls[1].1[6]), (B::from(9u64), B::from(2u64)));
        lm[1 << n_v] = B::from(1u64);
        assert!(c2::logit_slots(&lay, &lm, n_v, n_r).is_err(), "row i = 1 nonzero: R > 1");
    }

    #[test]
    fn the_open_only_device_paths_keep_the_open_only_guard() {
        // These paths have no private-safe form yet: their guard must stay open_profile_ok().
        let g = "zkml_reduction::skel::open_profile_ok()";
        for (f, src, n) in [
            ("faithful_inference.rs", include_str!("../resident/model/faithful_inference.rs"), 1),
        ] {
            assert!(src.matches(g).count() >= n, "{f}: the open-only guard is gone");
            assert!(!src.contains("skel::layer_profile_ok()"), "{f}: the layer gate admits private v4");
            // Positive control: a copy with the guard removed fails the same check.
            assert!(src.replace(g, "REMOVED").matches(g).count() < n, "{f}: the scan cannot see a removed guard");
        }
        // req_dev.rs: lifted in v4_route::LIFTED; private_lift_ok_at replaced open_profile_ok().
        let rq = include_str!("../gpu1to1/req_dev.rs");
        let rqg = "crate::v4_route::private_lift_ok_at(FLAG, p, table)";
        assert_eq!(rq.matches(rqg).count(), 1, "req_dev.rs: the private_lift_ok_at guard is gone");
        assert_eq!(rq.replacen(rqg, "", 1).matches(rqg).count(), 0, "the scan cannot see req_dev guard removed");
        assert!(!rq.contains("skel::layer_profile_ok()"), "req_dev.rs: the layer gate admits private v4");
        #[cfg(feature = "cuda_kernels")]
        {
            use crate::gpu1to1::req_dev::allowed_at;
            use zkml_verifier::profile::Profile;
            let e = allowed_at(Profile::PrivateWeights, &[]).expect_err("empty lift table refuses");
            assert!(e.contains("ZKML_REQDEV refused:"), "req_dev empty table: {e}");
            assert!(allowed_at(Profile::Open, &[]).is_ok(), "req_dev open passes");
        }
        // wit_dev.rs: the T-SC1 gate replaced its open-only guard at both sites.
        let w = include_str!("../gpu1to1/wit_dev.rs");
        for site in ["tsc1_gate(1)?;", "tsc1_gate(2)?;"] {
            assert_eq!(w.matches(site).count(), 1, "wit_dev.rs: the T-SC1 gate {site} is gone");
            // Positive control: a copy without the site fails the same check.
            assert_eq!(w.replacen(site, "", 1).matches(site).count(), 0, "the scan cannot see {site} removed");
        }
        assert!(!w.contains("skel::layer_profile_ok()"), "wit_dev.rs: the layer gate admits private v4");
        #[cfg(feature = "cuda_kernels")]
        {
            use crate::gpu1to1::wit_dev::{tsc1_gate_at, T_SC1_REFUSAL};
            use zkml_verifier::profile::Profile;
            for mode in [1u8, 2] {
                let e = tsc1_gate_at(mode, false, Profile::PrivateWeights, &crate::v4_route::LIFTED).expect_err("switch off");
                assert!(e.contains(T_SC1_REFUSAL), "mode {mode}: {e}");
                assert!(tsc1_gate_at(mode, false, Profile::Open, &crate::v4_route::LIFTED).is_ok(), "mode {mode}: open");
            }
        }
        // W0b: the profile-independent guards of all 9 open-only names, with a control per site.
        crate::v4_route::open_only_tests::scan_open_only_sites_with_control();
    }

    #[test]
    fn mode_7_needs_the_mask_and_padded_commitments() {
        assert!(mode7_complete(EndMode::Private, true).is_ok());
        assert!(mode7_complete(EndMode::Open, false).is_ok());
        let e = mode7_complete(EndMode::Private, false).unwrap_err();
        assert!(e.contains("without the mask commitment"), "{e}");
        assert!(mode7_complete(EndMode::Open, true).is_err(), "mode 0 with a mask");
        for o in [ORACLE_MODEL, ORACLE_BOUNDARY] {
            let c = end_cfg(EndMode::Private, o);
            assert!(c.salted && c.zk && c.zk_e && c.oracle == o, "oracle {o}");
            let c = end_cfg(EndMode::Open, o);
            assert!(!c.salted && !c.zk && !c.zk_e, "oracle {o}");
        }
    }

    #[test]
    fn registered_layouts_match_the_spec_table() {
        let a = EndLayout::pe(1, 128, 1).unwrap();
        assert_eq!((a.model, a.boundary, a.ell_max()), ((30, 6), (21, 3), 24));
        assert_eq!((a.cells(5), a.cells(6)), (597_688_320, 1_737_088));
        let b = EndLayout::pe(1, 128, 16).unwrap();
        assert_eq!((b.model, b.boundary, b.ell_max()), ((31, 6), (21, 3), 25));
        assert_eq!((b.cells(5), b.cells(6)), (1_509_949_440, 1_740_928));
        let c = EndLayout::pe(1, 4096, 16).unwrap();
        assert_eq!((c.model, c.boundary, c.ell_max()), ((31, 6), (24, 3), 25));
        assert_eq!((c.cells(5), c.cells(6)), (1_509_949_440, 9_998_336));
        let at = |l: &EndLayout, n: &str, o| l.slot(n, o).map(|s| s.offset);
        assert_eq!(at(&a, "gate_0", 5), Some(536_870_912));
        assert_eq!(at(&a, "wv_0", 5), Some(596_639_744));
        assert_eq!(at(&a, "rowscale_vec_0", 6), Some(1_736_704));
        assert_eq!(at(&c, "rowscale_vec_0", 6), Some(9_863_168));
        assert_eq!(at(&c, "msc", 6), Some(8_912_896));
        assert_eq!(c.msc_base(), 8_912_896);
        assert_eq!(EndLayout::pe(1, 128, 1).unwrap().msc_base(), 786_432, "the 1x128 layouts differ from 1x4096");
        assert_eq!(a.pad_start(5), (1 << 30) - (1 << 25));
        assert!(a.cells(5) <= a.pad_start(5) && a.cells(6) <= a.pad_start(6));
    }

    #[test]
    fn pe_is_the_1b_wrapper_of_pe_dims() {
        for (s, l) in [(128, 1), (128, 16), (4096, 16)] {
            let a = EndLayout::pe(1, s, l).unwrap();
            assert_eq!(a, EndLayout::pe_dims(&dims_1b(s, l), false).unwrap(), "PE(1, {s}, {l})");
            assert!(a.validate_for_dims().is_ok());
            assert!(a.check_pd_dims([l, s, 2048, 32, 8, 64, 8192]).is_ok());
        }
    }

    #[test]
    fn the_nano_layout_derives_the_spec_table_1_1() {
        // Cells as spec 1.1; the shapes carry the mode-7 pads (2^19 per model row).
        let f = EndLayout::pe_dims(&dims_nano(256, 8), false).unwrap();
        assert_eq!((f.cells(5), f.model), (9_699_328, (26, 6)));
        assert_eq!((f.cells(6), f.boundary), (909_568, (20, 3)));
        let log = |n: &str, o| f.slot(n, o).map(|s| s.log_size);
        assert_eq!((log("embedding", 5), log("gate_0", 5), log("wq_7", 5), log("wk_7", 5)), (Some(20), Some(18), Some(16), Some(14)));
        assert_eq!((log("x0", 6), log("logit_col_4", 6)), (Some(16), Some(12)));
        let w = EndLayout::pe_dims(&dims_nano(256, 8), true).unwrap();
        assert_eq!((w.cells(5), w.cells(6), w.boundary), (9_699_328 + 17 * 256, 909_568 + 8_655_104 + (1 << 20) + 17 * 256, (24, 3)));
        assert!(f.validate_for_dims().is_ok() && w.validate_for_dims().is_ok());
        let c3 = EndLayout::pe_dims_opts(&dims_nano(256, 8), true, false).unwrap();
        assert_eq!((c3.cells(5), c3.cells(6)), (9_699_328, 909_568 + 8_650_752 + (1 << 20) + 17 * 256));
    }

    #[test]
    fn the_chain_layout_holds_the_b3_region_at_25_3() {
        use zkml_reduction::fasr_next::c2p_verify::v4::{pe_b3_region, PeOpts};
        let d = dims_nano(256, 8);
        let ch = EndLayout::pe_dims_registered_ex(&d, true, true, true).unwrap();
        let w = EndLayout::pe_dims(&d, true).unwrap();
        assert_eq!((ch.cells(6), ch.boundary, ch.ell_max()), (13_304_832, (25, 3), 22));
        assert_eq!(ch.b3_region(), Some((1 << 24, 9_699_328)));
        assert_eq!(ch.b3_region(), pe_b3_region((1, 256, 8), PeOpts::M1_BWD_CHAIN));
        assert_eq!(ch.pad_start(6), 33_521_664);
        assert!((w.boundary, w.b3_region()) == ((24, 3), None), "Stage A keeps (24, 3)");
        assert!(ch.in_b3_region(1 << 24, 9_699_328) && !ch.in_b3_region((1 << 24) - 1, 2) && !ch.in_b3_region(26_476_544, 1));
        let b6: Vec<_> = ch.slots.iter().filter(|s| s.oracle == 6).collect();
        assert_eq!(b6.len(), 130);
        assert!(b6.iter().all(|s| s.offset + (1u64 << s.log_size) <= 13_304_832), "every slot below the region");
        let msc = ch.slot("msc", 6).map(|s| s.offset);
        assert_eq!(msc, Some(4_718_592), "the chain msc base does not move");
    }

    #[test]
    fn registered_shapes_fit_the_mode7_pads() {
        let mut n = 0;
        for (s, l) in [(128, 1), (128, 16), (4096, 16)] {
            let lay = EndLayout::pe(1, s, l).unwrap();
            for o in [5u32, 6] {
                let (ln, lm) = lay.shape(o);
                assert_eq!(ceil_log2(lay.cells(o) + (pads_m7(o) << lm)), ln, "PE(1, {s}, {l}) oracle {o}: mode-7 sizing moves the shape");
                assert!(lay.cells(o) <= lay.pad_start(o));
                n += 1;
            }
        }
        assert_eq!(n, 6);
    }

    #[test]
    fn an_unregistered_layout_is_refused_by_name() {
        let bad = [(2, 128, 1), (1, 64, 1), (1, 4096, 0), (1, 4096, 17), (1, 128, 0), (1, 128, 5), (1, 128, 17), (2, 4096, 16)];
        for (b, s, l) in bad {
            let e = EndLayout::pe(b, s, l).unwrap_err();
            assert_eq!(e, format!("proof-end layout PE({b}, {s}, {l}) is not registered"));
            assert!(crate::expect_v14::Layout14::registered(b, s, l).unwrap_err().contains("is not registered"));
            assert!(zkml_reduction::skel::v4v::pe_layout((b, s, l)).is_none());
        }
    }

    #[test]
    fn mode_7_is_refused_by_name_at_the_new_layouts_only() {
        use zkml_reduction::fasr_next::c2p_verify::{pe_registered, NAME_PE_MODE7};
        for ((b, s, l), _, _) in pe_registered().into_iter().filter(|((_, s, _), _, _)| matches!(*s, 128 | 4096)) {
            let lay = EndLayout::pe(b, s, l).unwrap();
            assert!(lay.check_mode(EndMode::Open).is_ok());
            let old = matches!((s, l), (128, 1) | (128, 16) | (4096, 16));
            match lay.check_mode(EndMode::Private) {
                Ok(()) => assert!(old, "PE(1, {s}, {l}) must refuse mode 7"),
                Err(e) => assert!(!old && e.contains(NAME_PE_MODE7), "PE(1, {s}, {l}): {e}"),
            }
            let a = crate::expect_v14::mode7_layout_check(b, s, l);
            assert_eq!(a.is_ok(), old, "auditor PE(1, {s}, {l})");
        }
    }

    /// `name`, `offset`, `log_size` per slot with the shapes, 1 line each.
    fn render(l: &EndLayout) -> String {
        let mut o = format!("PE 1 {} {} model {} {} boundary {} {}\n", l.seq, l.layers, l.model.0, l.model.1, l.boundary.0, l.boundary.1);
        for s in &l.slots {
            o += &format!("{} {} {} {}\n", s.oracle, s.name, s.offset, s.log_size);
        }
        o
    }

    /// The tables of the 3 first layouts, dumped at 9da02bf6 (before the
    /// rule covered more shapes), are byte-identical.
    #[test]
    fn the_first_3_layouts_keep_their_slot_tables() {
        let want = include_str!("testdata/pe_slots_9da02bf6.txt");
        let got: String = [(128, 1), (128, 16), (4096, 16)].iter().map(|&(s, l)| render(&EndLayout::pe(1, s, l).unwrap())).collect();
        assert_eq!(got, want);
    }

    /// Every registered layout: slots aligned, disjoint and inside the
    /// oracle below the pad slot; the prover's table, the auditor's, the
    /// verifier's and the reference's (RPCS) are the same derivation.
    #[test]
    fn every_registered_layout_has_disjoint_slots_and_one_derivation() {
        use zkml_reduction::fasr_next::c2p::oend;
        use zkml_reduction::fasr_next::c2p_verify::{pe_registered, pe_shapes};
        use zkml_reduction::skel::v4v;
        let reg: Vec<_> = pe_registered().into_iter().filter(|((_, s, _), _, _)| matches!(*s, 128 | 4096)).collect();
        assert_eq!(reg.len(), 16 + 5, "S = 4096 at L = 1..16 and S = 128 at L = 1, 2, 3, 4, 16");
        for ((b, s, l), model, boundary) in reg {
            let lay = EndLayout::pe(b, s, l).unwrap();
            assert_eq!((lay.model, lay.boundary), (model, boundary), "PE(1, {s}, {l}) shapes");
            assert_eq!(pe_shapes((b, s, l)), Some((model, boundary)));
            for o in [ORACLE_MODEL, ORACLE_BOUNDARY] {
                let mut v: Vec<&EndSlot> = lay.slots.iter().filter(|x| x.oracle == o).collect();
                v.sort_by_key(|x| x.offset);
                let mut end = 0u64;
                for x in &v {
                    assert!(x.offset >= end, "PE(1, {s}, {l}): slot {} overlaps", x.name);
                    assert_eq!(x.offset % (1u64 << x.log_size), 0, "aligned {}", x.name);
                    end = x.offset + (1u64 << x.log_size);
                }
                assert!(end <= lay.pad_start(o), "PE(1, {s}, {l}) oracle {o}: slots inside the oracle below the pad slot");
            }
            assert_eq!(lay.slots.len() as u32, (2 + 7 * l) + (10 + 2 * l), "slot count");
            // The auditor's tool (own copy of the rule).
            let a = crate::expect_v14::Layout14::registered(b, s, l).unwrap();
            let pn: Vec<_> = lay.slots.iter().map(|x| (x.oracle, x.name.clone(), x.offset, x.log_size)).collect();
            let an: Vec<_> = a.slots.iter().map(|x| (x.oracle, x.name.clone(), x.offset, x.log_size)).collect();
            assert_eq!((an, a.model, a.boundary), (pn.clone(), lay.model, lay.boundary), "auditor PE(1, {s}, {l})");
            // The verifier's slot tables (model_slots, boundary_slots).
            let vn: Vec<_> = v4v::model_slots(l)
                .into_iter()
                .chain(v4v::boundary_slots(s, l).unwrap())
                .map(|x| (x.oracle, x.name, x.offset, x.log_size))
                .collect();
            assert_eq!(vn, pn, "verifier PE(1, {s}, {l})");
            // The reference (RPCS, a separate author).
            let rn: Vec<_> = oend::model_slots(l)
                .into_iter()
                .chain(oend::boundary_slots_pe(s, l))
                .map(|x| (x.oracle, x.name, x.offset, x.log_size))
                .collect();
            assert_eq!(rn, pn, "reference PE(1, {s}, {l})");
            // The model is the larger oracle: ell_max 24 up to L = 8, else 25.
            assert_eq!(lay.ell_max(), if l <= 8 { 24 } else { 25 }, "ell_max PE(1, {s}, {l})");
        }
    }

    #[test]
    fn the_sink_checks_slot_point_mode_and_order() {
        let lay = EndLayout::pe(1, 128, 1).unwrap();
        let z = E::from_base(zkml_reduction::goldilocks::Goldilocks::from(0u64));
        let mut open = EndClaims::new(lay.clone(), EndMode::Open);
        assert!(open.add(5, "gate_0", vec![z; 24], z).is_ok());
        assert!(open.add(5, "gate_0", vec![z; 23], z).unwrap_err().contains("23 coordinates"));
        assert!(open.add(5, "gate_9", vec![z; 24], z).unwrap_err().contains("no slot"));
        assert!(open.add(6, "x0", vec![z; 18], z).is_ok());
        assert_eq!(open.counts(), (1, 1));
        open.close();
        assert_eq!(open.add(6, "x0", vec![z; 18], z).unwrap_err(), "claim after the proof-end opening");
        let mut prv = EndClaims::new(lay, EndMode::Private);
        assert_eq!(prv.add(5, "gate_0", vec![z; 24], z).unwrap_err(), "weight claim in clear");
        assert!(prv.add(6, "x0", vec![z; 18], z).is_ok());
    }

    #[test]
    fn root_records_carry_the_layout_shape() {
        let lay = EndLayout::pe(1, 128, 1).unwrap();
        let r = root_record(&lay, EndMode::Private, 5, [7; 32]);
        assert_eq!((r.log_n, r.log_m, r.mode, r.bytes().len()), (30, 6, 7, 53));
        let r = root_record(&lay, EndMode::Open, 6, [7; 32]);
        assert_eq!((r.log_n, r.log_m, r.mode, &r.bytes()[..8]), (21, 3, 0, &b"FASRBR14"[..]));
    }

    /// The heads are ST's records byte for byte (ST/kat/root_records_kat_v1.txt).
    #[test]
    fn mr14_and_br14_equal_the_st_kat_records() {
        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        let root = |h: &str| -> [u8; 32] {
            let v: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect();
            v.try_into().unwrap()
        };
        let m = EndLayout::pe(1, 128, 16).unwrap();
        let r = root_record(&m, EndMode::Open, 5, root("9f5b597566e8a96f756890757e6837d3384b6620f86e6912ce78310041bad458"));
        assert_eq!(hex(&r.bytes()), "464153524d523134050000c29f5b597566e8a96f756890757e6837d3384b6620f86e6912ce78310041bad4581f0000000600000000");
        let b = EndLayout::pe(1, 4096, 16).unwrap();
        let r = root_record(&b, EndMode::Open, 6, root("66351a261ba48a9c4f2109d165de9249cb56b8945ded3ea6a6b04c88519fe1ce"));
        assert_eq!(hex(&r.bytes()), "4641535242523134060000c266351a261ba48a9c4f2109d165de9249cb56b8945ded3ea6a6b04c88519fe1ce180000000300000000");
    }

    #[test]
    fn mlph_v4_stage_refuses_by_name_and_proves() {
        use super::mlph_v4::*;
        use zkml_reduction::cast_exact_ref::b1::{N_TERMS, NAME_BLOCK_LOW};
        use zkml_reduction::cast_exact_ref::v14::E3;
        use zkml_reduction::cast_exact_ref::CastSpec;
        let spec = CastSpec::OCP448;
        let blk = |f: u32, v: i128| [v << f, -7, 3, 0];
        let mut w = Vec::new();
        for (f, v) in [(14u32, 300i128), (10, 448), (12, 448), (11, 300)] {
            w.extend(blk(f, v));
        }
        let (wit, cc) = stage(spec, 2, &w).expect("honest tensor");
        let e = |i: u64| E3([i * 0x9e37_79b9 % 0xffff_fffe, i + 3, i * 7 + 1]);
        let n = wit.cols.n_c + wit.cols.n_b;
        let zeta: Vec<E3> = (0..n as u64).map(|i| e(i + 1)).collect();
        let delta: Vec<E3> = (0..cc.n_trees() as u64).map(|i| e(i + 40)).collect();
        let lam: [E3; N_TERMS] = std::array::from_fn(|i| e(i as u64 + 80));
        let p = full_pub(&wit, &cc, zeta, delta);
        let mut j = 0u64;
        let pr = prove(&p, &wit, &cc, &lam, &mut |_| {
            j += 1;
            e(j + 200)
        });
        assert!(verify(&p, &lam, &pr).is_ok());
        let mut bad = pr.clone();
        bad.finals[0] = bad.finals[0].add(E3::ONE);
        assert!(verify(&p, &lam, &bad).is_err());
        let mut low = w.clone();
        low[0] = 3;
        low[1] = 1;
        low[2] = 0;
        low[3] = 0;
        assert_eq!(stage(spec, 2, &low).err(), Some(NAME_BLOCK_LOW));
    }
}

/// The port prover's routing at toy dims (CPU): each routed claim is the MLE of
/// its slot's cells.
#[cfg(all(test, feature = "field_k3"))]
mod v4_route_tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use crate::resident::model::faithful_inference::InferenceDims;
    use crate::resident::model::sound::tests::sound_fx_inputs;
    use crate::toy_model::fp8_field;
    use zkml_reduction::sumcheck_ext::eval_base_at_ext;

    /// A toy layout in the registered order: model slots then `x0`.
    fn toy_layout(d: InferenceDims) -> (EndLayout, Vec<(String, u32)>) {
        let hv = |h: usize| crate::resident::attn::sound::n_head_vars(h);
        let (nm, nd, nf, nv) = (d.n_model_vars, d.n_dim_vars, d.n_ff_vars, d.n_vocab_vars);
        let kinds: Vec<(&str, usize)> = vec![
            ("embedding", nm + nv),
            ("unembedding", nm + nv),
            ("gate_0", nm + nf),
            ("up_0", nm + nf),
            ("down_0", nm + nf),
            ("wq_0", nm + nd + hv(d.n_q_heads)),
            ("wo_0", nm + nd + hv(d.n_q_heads)),
            ("wk_0", nm + nd + hv(d.n_kv_heads)),
            ("wv_0", nm + nd + hv(d.n_kv_heads)),
        ];
        let mut slots = Vec::new();
        let mut at = 0u64;
        for (n, ls) in &kinds {
            slots.push(EndSlot { oracle: 5, name: n.to_string(), offset: at, log_size: *ls as u32 });
            at += 1u64 << 6;
        }
        slots.push(EndSlot { oracle: 6, name: "x0".into(), offset: 0, log_size: (d.n_s_vars + nm) as u32 });
        let lay = EndLayout { layers: 1, seq: d.s() as u32, slots, model: (8, 6), boundary: (8, 3), dims: None, bwd: false, gains: false };
        (lay, kinds.iter().map(|(n, l)| (n.to_string(), *l as u32)).collect())
    }

    #[test]
    fn the_port_prover_routes_its_claims_to_lambda_at_version_4() {
        let fx = sound_fx_inputs();
        let (lay, _) = toy_layout(fx.dims);
        route::begin(lay.clone(), EndMode::Open);
        let out = fx.prove();
        let mut lam: EndClaims = route::take().expect("the sink was installed");
        assert!(!route::on(), "take closes the sink");
        assert_eq!(lam.counts(), route::schedule_open(1));
        // No Ligero opening was made: the placeholders carry no column.
        assert!(out.proof.x0_open.cols().is_empty());
        // No Ligero commit was made: the roots are the zero placeholder.
        assert_eq!(out.x0_c.root, [0u8; 32]);
        assert_eq!(out.w_embed_c.root, [0u8; 32]);
        // Each claim equals the MLE of its slot's cells at its point.
        let lw = fx.field_weights().remove(0);
        let h = |v: &Vec<Vec<B>>| -> Vec<B> { v.iter().flatten().copied().collect() };
        let cells = |name: &str| -> Vec<B> {
            match name {
                "embedding" => fp8_field(&fx.w_embed),
                "unembedding" => fp8_field(&fx.w_unemb),
                "gate_0" => lw.gate.clone(),
                "up_0" => lw.up.clone(),
                "down_0" => lw.down.clone(),
                "wq_0" => h(&lw.wq),
                "wo_0" => h(&lw.wo),
                "wk_0" => h(&lw.wk),
                "wv_0" => h(&lw.wv),
                "x0" => fx.x0.clone(),
                n => panic!("{n}"),
            }
        };
        let lists = lam.close().clone();
        let mut order = Vec::new();
        for (x, list) in lists.iter().enumerate() {
            for c in list {
                let s = lay.slots.iter().find(|s| s.oracle == 5 + x as u32 && s.offset == c.slot.offset).unwrap();
                let v = eval_base_at_ext(&cells(&s.name), &c.point);
                assert_eq!(v, c.value, "claim on {} is not the MLE of its slot", s.name);
                order.push(s.name.clone());
            }
        }
        eprintln!("[V4] claim order: {order:?}");
        assert_eq!(order.first().map(String::as_str), Some("unembedding"));
        assert_eq!(order.len(), 10);
        // Every port claim lands once: 10 distinct slots.
        let mut once = order.clone();
        once.sort();
        once.dedup();
        assert_eq!(once.len(), 10, "a slot got 2 claims: {order:?}");
    }

    /// The prover's sparse slots equal the auditor's dense oracle-5 and
    /// oracle-6 cells (`expect_v14`, ST) cell for cell.
    #[test]
    fn the_prover_slot_data_equals_the_auditors_cells() {
        use crate::expect_v14::{boundary_cells_open, model_cells, Layout14, Slot14};
        use ark_ff::PrimeField;
        let m = crate::toy_model::ToyModel::from_env();
        let (mut lay, _) = toy_layout(m.dims);
        // Non-overlapping offsets (the toy layout of the route test overlaps).
        let mut at = [0u64; 2];
        for s in lay.slots.iter_mut() {
            let x = (s.oracle - 5) as usize;
            s.offset = at[x];
            at[x] += 1u64 << s.log_size;
        }
        lay.model = (ceil_log2(at[0]) + 1, 6);
        lay.boundary = (ceil_log2(at[1]) + 1, 3);
        let slots: Vec<Slot14> = lay
            .slots
            .iter()
            .map(|s| Slot14 { oracle: s.oracle, name: s.name.clone(), offset: s.offset, log_size: s.log_size })
            .collect();
        let a = Layout14 { slots, model: lay.model, boundary: lay.boundary };
        let want = model_cells(&a, &m).expect("auditor cells");
        let fw = m.field_weights();
        let got = end::model_slot_data(&lay, &m.w_embed, &m.w_unemb, &fw).expect("prover slots");
        let mut dense = vec![0u64; want.len()];
        for (at, cells) in &got {
            for (i, c) in cells.iter().enumerate() {
                dense[*at as usize + i] = c.into_bigint().0[0];
            }
        }
        assert!(dense == want, "model cells differ");
        let wb = boundary_cells_open(&a, &m.x0).expect("auditor boundary");
        let gb = end::boundary_slot_data_open(&lay, &m.x0).expect("prover boundary");
        let mut db = vec![0u64; wb.len()];
        for (at, cells) in &gb {
            for (i, c) in cells.iter().enumerate() {
                db[*at as usize + i] = c.into_bigint().0[0];
            }
        }
        assert!(db == wb, "boundary cells differ");
    }

    #[test]
    fn a_proof_without_a_sink_makes_ligero_openings() {
        let fx = sound_fx_inputs();
        assert!(!route::on());
        let out = fx.prove();
        assert!(!out.proof.x0_open.cols().is_empty());
    }

    #[test]
    fn sb14_row12_admits_b8_and_b9_for_chain_layout() {
        use zkml_verifier::fasr_next::{DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_STEP_DECLARED};
        use zkml_verifier::statement_v14::{DESIGN_M1, DESIGN_M1_CHAIN, DESIGN_V14, SB14_MAGIC};

        let mk = |row12: u8| {
            let mut b = SB14_MAGIC.to_vec();
            b.extend_from_slice(&[row12, 1, 0]);
            b
        };
        let d = dims_nano(256, 8);
        let chain = EndLayout::pe_dims_opts_ex(&d, true, true, true).expect("chain lay");
        assert!(end::check_sb14_row12(&chain, &mk(DESIGN_M1_CHAIN)).is_ok());
        assert!(end::check_sb14_row12(&chain, &mk(DESIGN_M1_CHAIN_DECLARED)).is_ok());
        for bad in [DESIGN_V14, DESIGN_M1, DESIGN_M1_STEP_DECLARED, 0x19, 0x39, 0xF8] {
            assert!(end::check_sb14_row12(&chain, &mk(bad)).is_err(), "chain must refuse {bad:#04x}");
        }
        let fwd = EndLayout::pe_dims_opts_ex(&d, false, false, false).expect("fwd lay");
        assert!(end::check_sb14_row12(&fwd, &mk(DESIGN_V14)).is_ok());
        assert!(end::check_sb14_row12(&fwd, &mk(DESIGN_M1_CHAIN_DECLARED)).is_err());
        // No SB14 magic or no row 12: refused, where the twin with magic passes.
        let honest = mk(DESIGN_M1_CHAIN);
        let mut flipped = honest.clone();
        flipped[0] ^= 1;
        let absent = [vec![0u8; 32], flipped, honest[..10].to_vec(), Vec::new()];
        for sb in &absent {
            let e = end::check_sb14_row12(&chain, sb).expect_err("absent SB14 magic must refuse");
            assert!(e.contains("magic"), "{e}");
        }
        println!("SB14_ROW12_ABSENT refused={} of {}", absent.len(), absent.len());
    }
}
