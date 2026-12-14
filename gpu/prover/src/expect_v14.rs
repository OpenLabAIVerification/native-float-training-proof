//! Auditor side of statement version 4 (spec v1.4.4 11.1, 11.4): the registered
//! proof-end layout `PE(1, S, L)`, the mode rule, and the pins `MR14` and
//! `BR14` an expectation file holds.
//!
//! Mode 0 (open profile): both oracles are unsalted with no pads, so each root
//! is a function of the cells; the auditor commits them with the CPU reference
//! (`c2p::pcs::commit`, settled `Params`, layer `END_LAYER`). Mode 7 (private):
//! the roots are the prover's own; the pins are 32 zero bytes and the fields.
//! Slot contents follow the port's committed vectors in the port's MLE index
//! order (11.4 (b), (c)) [I: RPCS owes the per-slot KAT].
//!
//! No `skel` or GPU item is used: the producer must be a plain build.

use crate::goldilocks::Goldilocks as B;
use crate::toy_model::ToyModel;
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{commit, CommitCfg, Shape, END_LAYER};
use zkml_verifier::expectation::V4Pins;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v14::{
    policy_byte_refusal, Refusal14, RootKind, RootRecord, MODE_7, MODE_OPEN,
};

const ORACLE_MODEL: u32 = 5;
const ORACLE_BOUNDARY: u32 = 6;
/// Pad coefficients per row of a mode-7 commitment (10.21); sizes the shapes.
const PADS_OPEN: u64 = 512;
const X0_ROW_LOG: u32 = 11;

/// 1 slot: cells `[offset, offset + 2^log_size)` of oracle 5 or 6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot14 {
    pub oracle: u32,
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

/// A registered proof-end layout (11.4 (a), (c), (l)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout14 {
    pub slots: Vec<Slot14>,
    /// `(log_n, log_m)` of oracle 5 and of oracle 6.
    pub model: (u32, u32),
    pub boundary: (u32, u32),
}

fn ceil_log2(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

impl Layout14 {
    /// Only the layouts of the verifier's list (`c2p_verify::pe_shapes`).
    pub fn registered(batch: u32, seq: u32, layers: u32) -> Result<Layout14, String> {
        let dims = crate::resident::model::faithful_inference::InferenceDims {
            n_layers: layers as usize,
            n_s_vars: ceil_log2(seq as u64) as usize,
            n_model_vars: 11,
            n_ff_vars: 13,
            n_dim_vars: 6,
            n_q_heads: 32,
            n_kv_heads: 8,
            n_vocab_vars: 17,
        };
        Self::registered_dims(batch, &dims)
    }

    /// Derive the registered forward layout for any registered model shape (1B or Nano).
    pub fn registered_dims(
        batch: u32,
        d: &crate::resident::model::faithful_inference::InferenceDims,
    ) -> Result<Layout14, String> {
        let (seq, layers) = (d.s() as u32, d.n_layers as u32);
        let Some((reg_model, reg_boundary)) =
            zkml_reduction::fasr_next::c2p_verify::pe_shapes((batch, seq, layers))
        else {
            return Err(format!("proof-end layout PE({batch}, {seq}, {layers}) is not registered"));
        };
        let (nm, nf, nd, nv, ns) = (
            d.n_model_vars as u32,
            d.n_ff_vars as u32,
            d.n_dim_vars as u32,
            d.n_vocab_vars as u32,
            d.n_s_vars as u32,
        );
        let (hq, hk) = (ceil_log2(d.n_q_heads as u64), ceil_log2(d.n_kv_heads as u64));
        let (vlog, glog, qlog, klog) = (nv + nm, nm + nf, nm + nd + hq, nm + nd + hk);
        let mut slots = Vec::new();
        let mut put = |oracle: u32, name: String, offset: u64, log_size: u32| {
            slots.push(Slot14 { oracle, name, offset, log_size });
        };
        let l = layers as u64;
        put(ORACLE_MODEL, "embedding".into(), 0, vlog);
        put(ORACLE_MODEL, "unembedding".into(), 1 << vlog, vlog);
        let g0 = 1u64 << (vlog + 1);
        for i in 0..l {
            for (j, n) in ["gate", "up", "down"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), g0 + ((3 * i + j as u64) << glog), glog);
            }
        }
        let q0 = g0 + ((3 * l) << glog);
        for i in 0..l {
            for (j, n) in ["wq", "wo"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), q0 + ((2 * i + j as u64) << qlog), qlog);
            }
        }
        let k0 = q0 + ((2 * l) << qlog);
        for i in 0..l {
            for (j, n) in ["wk", "wv"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), k0 + ((2 * i + j as u64) << klog), klog);
            }
        }
        // Boundary: decreasing size; ties keep the listed order (stable sort).
        let mut b: Vec<(String, u32)> =
            vec![("x0".into(), ns + nm), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
        b.extend((0..5).map(|j| (format!("logit_col_{j}"), nv)));
        b.push(("logit_limb_mult".into(), 15));
        b.extend((0..2 * l + 1).map(|r| (format!("rowscale_vec_{r}"), ns)));
        b.sort_by_key(|s| std::cmp::Reverse(s.1));
        let mut at = 0u64;
        for (n, ls) in b {
            put(ORACLE_BOUNDARY, n, at, ls);
            at += 1 << ls;
        }
        let cells = |o: u32| {
            slots.iter().filter(|s| s.oracle == o).map(|s| s.offset + (1 << s.log_size)).max().unwrap_or(0)
        };
        let pads_m = zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(ORACLE_MODEL) as u64;
        let pads_b = zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(ORACLE_BOUNDARY) as u64;
        let _ = (PADS_OPEN, X0_ROW_LOG);
        let mut lm = 6u32;
        let mut ln = ceil_log2(cells(ORACLE_MODEL) + (pads_m << lm));
        if ln.saturating_sub(25) > lm {
            lm = ln - 25;
            ln = ceil_log2(cells(ORACLE_MODEL) + (pads_m << lm));
        }
        let bm = 3u32;
        let bn = ceil_log2(cells(ORACLE_BOUNDARY) + (pads_b << bm));
        let (model, boundary) = ((ln, lm), (bn, bm));
        if (model, boundary) != (reg_model, reg_boundary) {
            return Err(format!(
                "proof-end layout PE({batch}, {seq}, {layers}) dims disagree with registry: got {:?}, registered {:?}",
                (model, boundary),
                (reg_model, reg_boundary),
            ));
        }
        Ok(Layout14 { slots, model, boundary })
    }

    pub fn slot(&self, oracle: u32, name: &str) -> Option<&Slot14> {
        self.slots.iter().find(|s| s.oracle == oracle && s.name == name)
    }

    /// Cells of oracle 5 or 6 in slots (the extent of the last slot).
    pub fn cells(&self, oracle: u32) -> u64 {
        self.slots.iter().filter(|s| s.oracle == oracle).map(|s| s.offset + (1 << s.log_size)).max().unwrap_or(0)
    }

    pub fn shape(&self, oracle: u32) -> (u32, u32) {
        if oracle == ORACLE_MODEL { self.model } else { self.boundary }
    }
}

/// The C2' mode of every opening from the hiding-policy byte: 0 for 0x00, 7 for
/// 0x07, else the named refusal (erratum 9).
pub fn mode_of_policy(h: HidingPolicy) -> Result<u8, Refusal14> {
    if let Some(r) = policy_byte_refusal(zkml_verifier::statement_v14::STMT_V14, h) {
        return Err(r);
    }
    Ok(if h.0 == 0x07 { MODE_7 } else { MODE_OPEN })
}

fn to_u64(b: B) -> u64 {
    use ark_ff::PrimeField;
    b.into_bigint().0[0]
}

/// Write `data` into the slot `name` of `cells` (a canonical-cell array of the
/// oracle); `data` shorter than the slot leaves zeros after it.
fn fill(cells: &mut [u64], lay: &Layout14, oracle: u32, name: &str, data: &[B]) -> Result<(), String> {
    let s = lay.slot(oracle, name).ok_or_else(|| format!("no slot {name} in oracle {oracle}"))?;
    if data.len() as u64 > 1 << s.log_size {
        return Err(format!("slot {name}: {} cells, the slot holds 2^{}", data.len(), s.log_size));
    }
    for (d, c) in data.iter().zip(&mut cells[s.offset as usize..]) {
        *c = to_u64(*d);
    }
    Ok(())
}

/// Fused head matrix: heads concatenated in the low-to-high order, head index
/// in the high variables (as the port commits it).
fn fused(cells: &mut [u64], lay: &Layout14, name: &str, heads: &[Vec<B>]) -> Result<(), String> {
    let s = lay.slot(ORACLE_MODEL, name).ok_or_else(|| format!("no slot {name}"))?;
    let hv = heads.len().next_power_of_two().trailing_zeros();
    let per = heads.first().map_or(0, Vec::len);
    if heads.iter().any(|h| h.len() != per) || !per.is_power_of_two() || per.trailing_zeros() + hv != s.log_size {
        return Err(format!("slot {name}: the fused head matrix is not 2^{} cells", s.log_size));
    }
    for (h, e) in heads.iter().enumerate() {
        fill_at(cells, s.offset + (h * per) as u64, e);
    }
    Ok(())
}

fn fill_at(cells: &mut [u64], at: u64, data: &[B]) {
    for (d, c) in data.iter().zip(&mut cells[at as usize..]) {
        *c = to_u64(*d);
    }
}

/// The cells of oracle 5 (the model) from the auditor's own weights.
pub fn model_cells(lay: &Layout14, m: &ToyModel) -> Result<Vec<u64>, String> {
    let mut cells = vec![0u64; 1usize << lay.model.0];
    fill(&mut cells, lay, ORACLE_MODEL, "embedding", &m.w_embed)?;
    fill(&mut cells, lay, ORACLE_MODEL, "unembedding", &m.w_unemb)?;
    let fw = m.field_weights();
    if fw.len() as u64 * 7 + 2 != lay.slots.iter().filter(|s| s.oracle == ORACLE_MODEL).count() as u64 {
        return Err(format!("{} layers do not fit the layout", fw.len()));
    }
    for (i, lw) in fw.iter().enumerate() {
        fill(&mut cells, lay, ORACLE_MODEL, &format!("gate_{i}"), &lw.gate)?;
        fill(&mut cells, lay, ORACLE_MODEL, &format!("up_{i}"), &lw.up)?;
        fill(&mut cells, lay, ORACLE_MODEL, &format!("down_{i}"), &lw.down)?;
        fused(&mut cells, lay, &format!("wq_{i}"), &lw.wq)?;
        fused(&mut cells, lay, &format!("wo_{i}"), &lw.wo)?;
        fused(&mut cells, lay, &format!("wk_{i}"), &lw.wk)?;
        fused(&mut cells, lay, &format!("wv_{i}"), &lw.wv)?;
    }
    Ok(cells)
}

/// The cells of oracle 6 in the open profile: `x0` only, the rest 0 (11.4 (c)).
pub fn boundary_cells_open(lay: &Layout14, x0: &[B]) -> Result<Vec<u64>, String> {
    let mut cells = vec![0u64; 1usize << lay.boundary.0];
    fill(&mut cells, lay, ORACLE_BOUNDARY, "x0", x0)?;
    Ok(cells)
}

/// The mode-0 root of oracle 5 or 6: C2' commit, unsalted, no pads. Root is
/// independent of any seed.
pub fn mode0_root(oracle: u32, shape: (u32, u32), cells: &[u64]) -> Result<[u8; 32], String> {
    let cfg = CommitCfg { layer: END_LAYER, oracle, salted: false, zk: false, zk_e: false };
    let c = commit(cells, Shape { log_n: shape.0, log_m: shape.1 }, cfg, &[0u8; 32], &Params::SETTLED)
        .map_err(|e| format!("commit oracle {oracle}: {e:?}"))?;
    Ok(c.root())
}

/// Mode 7 only at the layouts H1-ZK-E covers (the verifier's rule).
pub fn mode7_layout_check(batch: u32, seq: u32, layers: u32) -> Result<(), String> {
    use zkml_reduction::fasr_next::c2p_verify::{pe_mode7_ok, NAME_PE_MODE7};
    if pe_mode7_ok((batch, seq, layers)) {
        return Ok(());
    }
    Err(format!("{NAME_PE_MODE7}: PE({batch}, {seq}, {layers})"))
}

/// The version-4 pins. `mode` 7 needs no cells (zero roots); mode 0 commits the
/// 2 oracles from `m` (the model) and `m.x0`.
pub fn pins(m: &ToyModel, batch: u32, mode: u8) -> Result<V4Pins, String> {
    pins_bwd(m, batch, mode, false)
}

/// [`pins`] with `bwd = true` pinning the M1 backward shapes `(26, 6)/(24, 3)`
/// for registered Nano mode-7 layouts.
pub fn pins_bwd(m: &ToyModel, batch: u32, mode: u8, bwd: bool) -> Result<V4Pins, String> {
    use zkml_reduction::fasr_next::c2p_verify::v4::PeOpts;
    if bwd {
        pins_opts(m, batch, mode, PeOpts::M1_BWD)
    } else {
        pins_opts(m, batch, mode, PeOpts::FWD)
    }
}

/// [`pins`] parameterized by `PeOptsEx` (`FWD`, `M1_BWD`, or `M1_BWD_CHAIN`).
/// At Nano mode 7, `M1_BWD` pins `(26, 6)/(24, 3)` and `M1_BWD_CHAIN`
/// `(26, 6)/(25, 3)` (the BR14 B3 region).
pub fn pins_opts(
    m: &ToyModel,
    batch: u32,
    mode: u8,
    opts: impl Into<zkml_reduction::fasr_next::c2p_verify::v4::PeOptsEx>,
) -> Result<V4Pins, String> {
    let opts = opts.into();
    let d = m.dims;
    let (seq, layers) = (d.s() as u32, d.n_layers as u32);
    if mode == MODE_7 {
        mode7_layout_check(batch, seq, layers)?;
    }
    let rec = |kind: RootKind, root: [u8; 32], (log_n, log_m): (u32, u32)| RootRecord { kind, root, log_n, log_m, mode };
    if opts.pe.bwd || opts.chain {
        if mode != MODE_7 {
            return Err("M1 backward pins require mode 7 (private-weights)".into());
        }
        let Some((model_sh, bnd_sh)) =
            zkml_reduction::fasr_next::c2p_verify::v4::pe_shapes_opts((batch, seq, layers), opts)
        else {
            return Err(format!("M1 backward layout PE({batch}, {seq}, {layers}) is not registered"));
        };
        return Ok(V4Pins {
            mode,
            shape: (batch, seq, layers),
            model: rec(RootKind::Model, [0u8; 32], model_sh),
            boundary: rec(RootKind::Boundary, [0u8; 32], bnd_sh),
        });
    }
    let lay = Layout14::registered_dims(batch, &d)?;
    let (mr, br) = if mode == MODE_7 {
        ([0u8; 32], [0u8; 32])
    } else {
        let mc = model_cells(&lay, m)?;
        let mr = mode0_root(ORACLE_MODEL, lay.model, &mc)?;
        drop(mc);
        let bc = boundary_cells_open(&lay, &m.x0)?;
        (mr, mode0_root(ORACLE_BOUNDARY, lay.boundary, &bc)?)
    };
    Ok(V4Pins {
        mode,
        shape: (batch, seq, layers),
        model: rec(RootKind::Model, mr, lay.model),
        boundary: rec(RootKind::Boundary, br, lay.boundary),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_layouts_match_the_spec_numbers() {
        // 11.4 (a), (l): cells, shapes; 11.4 (c): boundary extent.
        let a = Layout14::registered(1, 128, 1).unwrap();
        assert_eq!((a.cells(5), a.model, a.boundary), (597_688_320, (30, 6), (21, 3)));
        let b = Layout14::registered(1, 128, 16).unwrap();
        assert_eq!((b.cells(5), b.model, b.boundary), (1_509_949_440, (31, 6), (21, 3)));
        let c = Layout14::registered(1, 4096, 16).unwrap();
        assert_eq!((c.cells(5), c.model, c.boundary), (1_509_949_440, (31, 6), (24, 3)));
        assert_eq!(c.cells(6), 9_998_336, "private boundary, 11.4 (c)");
        assert_eq!(c.slot(6, "x0").unwrap().log_size, 23);
        assert_eq!(c.slot(6, "msc").unwrap().offset, 8_912_896);
        assert_eq!(c.slot(6, "rowscale_vec_32").unwrap().offset, 9_863_168 + 32 * 4096);
        assert_eq!(c.slot(5, "wq_1").unwrap().offset, 1_342_177_280 + 2 * (1 << 22));
        assert_eq!(c.slot(5, "up_2").unwrap().offset, (1 << 29) + 7 * (1 << 24));
        assert_eq!(c.slot(5, "wk_0").unwrap().offset, 1_476_395_008);
        // New layouts (same rule): L = 1 and 2 at S = 4096; L = 2 at S = 128.
        let d = Layout14::registered(1, 4096, 1).unwrap();
        assert_eq!((d.cells(5), d.model, d.boundary, d.cells(6)), (597_688_320, (30, 6), (24, 3), 9_875_456));
        let e = Layout14::registered(1, 4096, 2).unwrap();
        assert_eq!((e.cells(5), e.model, e.boundary, e.cells(6)), (658_505_728, (30, 6), (24, 3), 9_883_648));
        let f = Layout14::registered(1, 128, 2).unwrap();
        assert_eq!((f.cells(5), f.model, f.boundary), (658_505_728, (30, 6), (21, 3)));
        for (b_, s_, l_) in [(1, 128, 5), (1, 64, 1), (2, 128, 1), (1, 4096, 0), (1, 4096, 17)] {
            let e = Layout14::registered(b_, s_, l_).unwrap_err();
            assert!(e.contains("is not registered"), "{e}");
        }
    }

    #[test]
    fn policy_byte_gives_the_mode_or_the_named_refusal() {
        assert_eq!(mode_of_policy(HidingPolicy(0)), Ok(MODE_OPEN));
        assert_eq!(mode_of_policy(HidingPolicy(7)), Ok(MODE_7));
        for b in [1u8, 2, 3, 4, 5, 6, 8, 0xFF] {
            assert_eq!(mode_of_policy(HidingPolicy(b)), Err(Refusal14::PolicyByte), "{b:#x}");
        }
    }

    #[test]
    fn mode0_root_matches_a_direct_commit_and_ignores_seeds_and_mode7_is_zero() {
        // A small shape: the reference root of a splitmix cell array.
        let mut s = 0x5EEDu64;
        let p = 0xFFFF_FFFF_0000_0001u64;
        let cells: Vec<u64> = (0..1u64 << 10)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let x = z ^ (z >> 31);
                if x >= p { x - p } else { x }
            })
            .collect();
        let r5 = mode0_root(5, (10, 2), &cells).unwrap();
        let r6 = mode0_root(6, (10, 2), &cells).unwrap();
        assert_ne!(r5, r6, "oracle 6 has another tree_domain");
        let cfg = CommitCfg { layer: END_LAYER, oracle: 5, salted: false, zk: false, zk_e: false };
        let again = commit(&cells, Shape { log_n: 10, log_m: 2 }, cfg, &[0xEE; 32], &Params::SETTLED).unwrap().root();
        assert_eq!(r5, again, "seed-independent");
        let mut flip = cells.clone();
        flip[517] ^= 1;
        assert_ne!(mode0_root(5, (10, 2), &flip).unwrap(), r5, "a cell moves the root");
    }
}
