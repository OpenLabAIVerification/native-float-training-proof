//! Stage B.3 generic table-driven scaled GEMM masked sum-check verifier
//! (`TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6 Theorems 2.1 and 2.1b). Author:
//! Deepak Buddha.
//!
//! Covers all Llama Nano 8M backward GEMMs:
//! * `WgradDeg4` (Theorem 2.1, degree 4): `dU` and per-layer `g_down`,
//!   `g_gate`, `g_up`, `g_wo`, `g_wq`, `g_wk`, `g_wv` (`57` trainable slots on
//!   `BR14`).
//! * `DgradDeg3` (Theorem 2.1b, degree 3): `gnf` and per-layer `gh`, `gn_a`,
//!   `gn_b`, `gavn`, `gn1_q`, `gn1_k`, `gn1_v` (`57` per-tensor `MR14` weight
//!   dgrads).
//! * `DgradDeg4` (Theorem 2.1, degree 4): per-layer batched-head attention
//!   dgrads `gp` (feeds softmax VJP to `gsc`), `gqr`, `gkr`, `gv` (`32` total).
//!
//! Relation over `x = (u, t, i, [j], [h])` with `k = (t << tile_log) | u`:
//! * Deg4: `N~(r_j, r_i, r_h) = sum eq(r_h, h) eq(r_i, i) eq(r_j, j)
//!   * (m0_A(k,i,h) * tmul_A(t,i,h)) * (m0_B(k,j,h_b) * tmul_B(t,j,h_b))`
//! * Deg3: `N~(r_j, r_i, r_h) = weight_scale * sum eq(r_h, h) eq(r_i, i)
//!   * (m0_A(k, i, h) * tmul_A(t, i, h)) * W_field~(r_j, k)`
//!
//! Every atom `a` is blinded by `m_a * kappa(r_{t_a})` on a distinct raised
//! round `t_a`, and every round carries an independent `R-B` block mask. When
//! `out_claim.mask_home` is set, `N~(point)` is blinded by `kappa_out * m_out`
//! with `2^{-total_rounds} * eps * kappa_out * m_out` folded into `sigma_claim`
//! so zero secret evaluations appear in the clear on the wire.

#![forbid(unsafe_code)]
#![cfg(feature = "field_k3")]

use std::collections::BTreeSet;

use ark_ff::{Field, One, Zero};

#[cfg(test)]
use crate::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, PeOpts};
use crate::fasr_next::c2p_verify::verify::ZK_PAD_COEFFS_BOUNDARY;
use crate::fasr_next::field::{embed_i128, ChallengeField, B};
use crate::fasr_next::fs::{absorb_ext, FsChain, Tag};
use crate::fasr_next::msc::{eval_term, CellSource, LinClaim, LinTerm};
use crate::fasr_next::site::{self, Site};
use crate::fasr_next::tags::SC_FINALS;
use crate::goldilocks::{lift, Ext as E};
use crate::resident::reduce::masked_arm::block;
use crate::resident::reduce::masked_port as mp;
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::masked_arm::{verify_unit, MaskedUnit};
use crate::skel::v4v::{Refused, V4Site};
use crate::tv::f8_contract::{
    Mr14Layout, TensorKind, N_LAYERS, ORACLE_BR14, ORACLE_HEAD_BWD, ORACLE_LAYER_CAST_Y,
    ORACLE_LAYER_MAIN, ORACLE_MR14, UNEMB_OFF,
};
use crate::tv::head_bwd_oracle::HeadArm;
use crate::tv::layer_bwd_oracle::{m0_claim, CastSite, NormSite, O2_LOG_N, O2_SITE_CELLS};

const _: () = assert!(<E as ChallengeField>::DEGREE == 3);

/// Domain tag binding one Stage B.3 GEMM statement and output claim.
pub const B3_GEMM_STMT: Tag = Tag::new(b"tv/b3_gemm_stmt");
/// Encoding magic for [`encode_b3_gemm_statement`].
pub const B3_GEMM_MAGIC: u64 = u64::from_le_bytes(*b"B3GEMMv1");
/// Maximum variable count for a single linear-claim term (`msc::MAX_LOG`).
pub const B3_GEMM_MAX_VARS: u32 = 26;
/// Minimum round mask degree (avoids Form-D degree-2 site switches).
pub const B3_GEMM_DEG_MIN: usize = 3;
/// Maximum round mask degree (`MASK_DEGREE_MAX`).
pub const B3_GEMM_DEG_MAX: usize = 7;

/// Head B.3 GEMM count in Llama Nano 8M (`gnf`, `dU`).
pub const NANO_HEAD_GEMMS: usize = 2;
/// Per-layer B.3 GEMM count in Llama Nano 8M (`7` wgrad + `7` deg3 + `4` attn).
pub const NANO_LAYER_GEMMS: usize = 18;
/// Total Llama Nano 8M B.3 GEMMs (`2 + 8 * 18 = 146`: `57` wgrad + `89` dgrad).
pub const NANO_TOTAL_GEMMS: usize = NANO_HEAD_GEMMS + N_LAYERS * NANO_LAYER_GEMMS;
/// `log_n` of the chained `BR14` (`(25, 3)`, `pe_shapes_opts` of `M1_BWD_CHAIN`).
pub const BR14_LOG_N: u32 = 25;
/// First cell of the `BR14` B3 region (`pe_b3_region`): cell `BR14_B3_BASE + o`
/// holds the B3 gradient `N` of the weight at `MR14` cell `o`.
pub const BR14_B3_BASE: u64 = 1 << 24;
/// Cells of the `BR14` B3 region (the 57 wgrads and the scatter leg).
pub const BR14_B3_CELLS: u64 = 9_699_328;
/// Start of the `BR14` `(25, 3)` pad slot (`2^25 - 4096 * 8 = 33,521,664`).
pub const BR14_PAD_START: u64 = (1u64 << BR14_LOG_N) - (ZK_PAD_COEFFS_BOUNDARY << 3);
const _: () = assert!(BR14_B3_BASE + BR14_B3_CELLS <= BR14_PAD_START);
/// `log2(dh)` for Llama Nano 8M (`wq [4, d, dh]` head-grouped layout).
pub const LOG_HEAD_DIM: u32 = 6;

pub const NAME_GEMM_SPEC: &str = "b3 gemm: invalid spec";
pub const NAME_GEMM_LAYOUT: &str = "b3 gemm: invalid layout";
pub const NAME_GEMM_POINT: &str = "b3 gemm: output point arity";
pub const NAME_GEMM_OUT_MASK: &str = "b3 gemm: zero output mask weight";
pub const NAME_GEMM_SHAPE: &str = "b3 gemm: proof shape";
pub const NAME_GEMM_ROUNDS: &str = "b3 gemm: round count or degree";
pub const NAME_GEMM_ZERO: &str = "b3 gemm: zero challenge";
pub const NAME_GEMM_TABLE: &str = "b3 gemm: overlapping or invalid table";
pub const NAME_GEMM_CLOSE: &str = "b3 gemm: closing claim off opened cells";

fn refuse(site: V4Site, why: impl Into<String>) -> Refused {
    Refused {
        site,
        why: why.into(),
    }
}

fn put_u64(o: &mut Vec<u8>, x: u64) {
    o.extend_from_slice(&x.to_le_bytes());
}

fn put_e(o: &mut Vec<u8>, x: &E) {
    let n = o.len();
    o.resize(n + 8 * E::DEGREE, 0);
    x.write_le(&mut o[n..]);
}

/// `2^n` in `GF(p^3)`.
pub fn pow2_e(n: usize) -> E {
    E::from_base(B::from(2u64)).pow([n as u64])
}

/// Multilinear `eq(a, b)` over `GF(p^3)`; panics if slice lengths differ.
pub fn eval_eq(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len(), "eval_eq length mismatch");
    let one = E::one();
    a.iter().zip(b).fold(one, |acc, (&x, &y)| {
        let term = x.mul_fast(y) + (one - x).mul_fast(one - y);
        acc.mul_fast(term)
    })
}

/// Evaluates round mask block `s_j(y)`: cell `e + 2^ne t` weighs `y^e X^t`.
pub fn block_value(cells: &[B], ne: usize, y: E) -> E {
    cells.iter().enumerate().fold(E::zero(), |acc, (i, &c)| {
        acc + block::cell_weight(y, ne, i).mul_base(c)
    })
}

/// Evaluates a 4-cell home group `c_0 + c_1 X + c_2 X^2 + c_3 X^3`.
pub fn home_value(h: &[B; 4]) -> E {
    let x = <E as ChallengeField>::basis(1);
    h.iter().rev().fold(E::zero(), |acc, &c| acc * x + lift(c))
}

/// Number of mask cells for a round block of degree `d` (`16` or `32`).
pub fn block_cells(d: usize) -> Result<u64, Refused> {
    block::block_shape(d)
        .map(|(_, n)| n as u64)
        .map_err(|w| refuse(V4Site::Shape, format!("{NAME_GEMM_ROUNDS}: deg {d}: {w}")))
}

/// Algebraic family of one Stage B.3 scaled GEMM sum-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum B3GemmKind {
    /// Theorem 2.1 degree-4 weight-gradient GEMM writing `BR14` `g_*`.
    WgradDeg4,
    /// Theorem 2.1b deg-3 linear-weight dgrad against `MR14` (`2^{9 + s_T}`).
    DgradDeg3,
    /// Theorem 2.1 degree-4 activation-activation dgrad (attention backward).
    DgradDeg4,
}

impl B3GemmKind {
    /// Number of masked sum-check atoms (`4` for Deg4, `3` for Deg3).
    pub const fn n_atoms(self) -> usize {
        match self {
            B3GemmKind::WgradDeg4 | B3GemmKind::DgradDeg4 => 4,
            B3GemmKind::DgradDeg3 => 3,
        }
    }

    /// True iff operand B carries its own `tile_mul` atom.
    pub const fn has_tmul_b(self) -> bool {
        matches!(self, B3GemmKind::WgradDeg4 | B3GemmKind::DgradDeg4)
    }

    /// True for weight-gradient GEMMs whose output sits in `BR14`.
    pub const fn is_wgrad(self) -> bool {
        matches!(self, B3GemmKind::WgradDeg4)
    }

    const fn tag(self) -> u64 {
        match self {
            B3GemmKind::WgradDeg4 => 1,
            B3GemmKind::DgradDeg3 => 2,
            B3GemmKind::DgradDeg4 => 3,
        }
    }
}

/// Declarative source of one GEMM operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B3OperandSrc {
    /// Layer cast site: `m_0(code)` via `O2` `Y2(c)`, `tile_mul` on Layer `O1`.
    LayerCast { layer: u32, site: CastSite },
    /// Head cast site: `m_0` and `tile_mul` committed directly on `O_head_bwd`.
    HeadCast { arm: HeadArm },
    /// Committed weight on `MR14` (`ORACLE_MR14 = 5`), single scale `s_T`.
    Mr14Weight {
        kind: TensorKind,
        layer: u32,
        /// True for `W_unemb` at `UNEMB_OFF` (tied copy of `Embedding`).
        unemb: bool,
        /// True when stored `[K, N]` row-major (evaluation point `[r_j, r_k]`).
        k_major: bool,
    },
}

impl B3OperandSrc {
    fn encode_to(&self, o: &mut Vec<u8>) {
        match *self {
            B3OperandSrc::LayerCast { layer, site } => {
                put_u64(o, 1);
                put_u64(o, u64::from(layer));
                put_u64(o, site.id());
            }
            B3OperandSrc::HeadCast { arm } => {
                put_u64(o, 2);
                put_u64(o, arm as u64);
            }
            B3OperandSrc::Mr14Weight {
                kind,
                layer,
                unemb,
                k_major,
            } => {
                put_u64(o, 3);
                put_u64(o, kind as u64);
                put_u64(o, u64::from(layer));
                put_u64(o, u64::from(unemb));
                put_u64(o, u64::from(k_major));
            }
        }
    }
}

/// Declarative destination slot for one GEMM output tensor `N`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum B3OutSlot {
    /// `BR14` (`ORACLE_BR14 = 6`) wgrad slot (`g_embedding`, `g_down_l`, ...).
    Br14Wgrad { name: String, log_size: u32 },
    /// Layer `O1` (`ORACLE_LAYER_MAIN = 1`) normalizer leg `N` slot.
    LayerNorm {
        layer: u32,
        site: NormSite,
        leg: u32,
        log_size: u32,
    },
    /// `O_head_bwd` (`ORACLE_HEAD_BWD = 11`) normalizer leg `N` slot (`HN1`).
    HeadNorm {
        arm: HeadArm,
        leg: u32,
        log_size: u32,
    },
}

impl B3OutSlot {
    /// Oracle id holding the output tensor.
    pub const fn oracle(&self) -> u32 {
        match self {
            B3OutSlot::Br14Wgrad { .. } => ORACLE_BR14,
            B3OutSlot::LayerNorm { .. } => ORACLE_LAYER_MAIN,
            B3OutSlot::HeadNorm { .. } => ORACLE_HEAD_BWD,
        }
    }

    /// Declared `log2` cell count of the output slot.
    pub const fn log_size(&self) -> u32 {
        match self {
            B3OutSlot::Br14Wgrad { log_size, .. }
            | B3OutSlot::LayerNorm { log_size, .. }
            | B3OutSlot::HeadNorm { log_size, .. } => *log_size,
        }
    }

    /// Unique canonical slot key for disjointness checks across a table.
    pub fn slot_key(&self) -> String {
        match self {
            B3OutSlot::Br14Wgrad { name, .. } => format!("br14:{name}"),
            B3OutSlot::LayerNorm {
                layer, site, leg, ..
            } => {
                format!("l{layer}:norm:{:?}:leg{leg}", site)
            }
            B3OutSlot::HeadNorm { arm, leg, .. } => format!("head:norm:{:?}:leg{leg}", arm),
        }
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        match self {
            B3OutSlot::Br14Wgrad { name, log_size } => {
                put_u64(o, 1);
                put_u64(o, name.len() as u64);
                o.extend_from_slice(name.as_bytes());
                put_u64(o, u64::from(*log_size));
            }
            B3OutSlot::LayerNorm {
                layer,
                site,
                leg,
                log_size,
            } => {
                put_u64(o, 2);
                put_u64(o, u64::from(*layer));
                put_u64(o, site.id());
                put_u64(o, u64::from(*leg));
                put_u64(o, u64::from(*log_size));
            }
            B3OutSlot::HeadNorm { arm, leg, log_size } => {
                put_u64(o, 3);
                put_u64(o, *arm as u64);
                put_u64(o, u64::from(*leg));
                put_u64(o, u64::from(*log_size));
            }
        }
    }
}

/// Declarative specification of one Stage B.3 scaled GEMM unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3GemmSpec {
    pub name: String,
    pub layer: Option<u32>,
    pub kind: B3GemmKind,
    /// `log2(M)` output rows (per head when `log_batch > 0`).
    pub log_m: u32,
    /// `log2(K)` contraction length.
    pub log_k: u32,
    /// `log2(N)` output columns (per head when `log_batch > 0`).
    pub log_n: u32,
    /// `log2` tile width along `K` (`7` for `128`, `6` for `64`).
    pub tile_log: u32,
    /// `log2` query-head batch on operand A and output (`0` or `2` in Nano).
    pub log_batch: u32,
    /// `log2` head batch on operand B (`0` for GQA `KV=1`, `2` for per-head).
    pub log_b_batch: u32,
    /// High `M` bits moved above `h` in block normalizers (`1` on `N7..N11`).
    pub out_block_bits: u32,
    pub op_a: B3OperandSrc,
    pub op_b: B3OperandSrc,
    pub out_slot: B3OutSlot,
}

/// Storage index order of a committed weight (`MR14`) or wgrad (`BR14`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum B3MatrixOrder {
    /// Row-major `[M, N]` (`[out, in]`) or `[K, N]` (`k_major: true`).
    RowMajor,
    /// Transposed `[N, M]` (`[in, out]`) or `[N, K]` (`k_major: false`).
    Transposed,
    /// Head-grouped `[H, N, dh]` (`wq [4, d, dh]`), low bits `dh = 2^dh_bits`.
    HeadGrouped { dh_bits: u32 },
}

/// Deterministic sum-check round degree and atom-masking schedule for one GEMM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3GemmPlan {
    pub total_rounds: usize,
    /// Mask degree `d'_j in 3..=7` for each round `j`.
    pub degs: Vec<usize>,
    /// Distinct raised round `t_a` for each atom (`4` for Deg4, `3` for Deg3).
    pub ts: Vec<usize>,
}

impl B3GemmSpec {
    /// `log2(B_k)` tiles per contraction row (`log_k - tile_log`).
    pub const fn bk(&self) -> u32 {
        self.log_k - self.tile_log
    }

    /// `log2` cells of output `N`: `log_batch + log_m + log_n`.
    pub const fn out_log_size(&self) -> u32 {
        self.log_batch + self.log_m + self.log_n
    }

    /// `log2` cells of operand A `m_0`: `log_batch + log_m + log_k`.
    pub const fn a_m0_log_size(&self) -> u32 {
        self.log_batch + self.log_m + self.log_k
    }

    /// `log2` cells of operand A `tile_mul`: `log_batch + log_m + bk`.
    pub const fn a_tmul_log_size(&self) -> u32 {
        self.log_batch + self.log_m + self.bk()
    }

    /// `log2` cells of operand B `m_0` / `MR14`: `log_b_batch + log_n + log_k`.
    pub const fn b_m0_log_size(&self) -> u32 {
        self.log_b_batch + self.log_n + self.log_k
    }

    /// `log2` cells of operand B `tile_mul`, when present (`Deg4` only).
    pub const fn b_tmul_log_size(&self) -> Option<u32> {
        if self.kind.has_tmul_b() {
            Some(self.log_b_batch + self.log_n + self.bk())
        } else {
            None
        }
    }

    /// `BR14` wgrad storage order matching `Mr14Layout::nano` and `opt19`.
    pub fn br14_wgrad_order(&self) -> Option<B3MatrixOrder> {
        let B3OutSlot::Br14Wgrad { name, .. } = &self.out_slot else {
            return None;
        };
        if name.starts_with("g_wq_") && self.log_m > LOG_HEAD_DIM {
            Some(B3MatrixOrder::HeadGrouped {
                dh_bits: LOG_HEAD_DIM,
            })
        } else {
            Some(B3MatrixOrder::Transposed)
        }
    }

    /// `MR14` weight storage order for `DgradDeg3` operand B.
    pub const fn mr14_weight_order(&self) -> Option<B3MatrixOrder> {
        let B3OperandSrc::Mr14Weight { kind, k_major, .. } = self.op_b else {
            return None;
        };
        if k_major {
            Some(B3MatrixOrder::RowMajor)
        } else if matches!(kind, TensorKind::Wq) && self.log_k > LOG_HEAD_DIM {
            Some(B3MatrixOrder::HeadGrouped {
                dh_bits: LOG_HEAD_DIM,
            })
        } else {
            Some(B3MatrixOrder::Transposed)
        }
    }

    /// Maps `(hv, iv, jv)` to the committed output slot cell index.
    pub fn out_slot_index(&self, hv: usize, iv: usize, jv: usize) -> usize {
        let (lm, ln, lb) = (
            self.log_m as usize,
            self.log_n as usize,
            self.log_batch as usize,
        );
        if lb == 0 {
            if let Some(order) = self.br14_wgrad_order() {
                return match order {
                    B3MatrixOrder::RowMajor => (iv << ln) | jv,
                    B3MatrixOrder::Transposed => (jv << lm) | iv,
                    B3MatrixOrder::HeadGrouped { dh_bits } => {
                        let dh = dh_bits as usize;
                        let h = iv >> dh;
                        let d_lo = iv & ((1usize << dh) - 1);
                        (h << (ln + dh)) | (jv << dh) | d_lo
                    }
                };
            }
        }
        if self.out_block_bits > 0 && lb > 0 {
            let b = self.out_block_bits as usize;
            let lo_mask = (1usize << (lm - b)) - 1;
            let i_lo = iv & lo_mask;
            let i_hi = iv >> (lm - b);
            ((((i_hi << lb) | hv) << (lm - b)) | i_lo) << ln | jv
        } else {
            (((hv << lm) | iv) << ln) | jv
        }
    }

    /// Maps `(kv, jv)` to the committed `MR14` weight cell index.
    pub const fn mr14_weight_index(&self, kv: usize, jv: usize) -> Option<usize> {
        let Some(order) = self.mr14_weight_order() else {
            return None;
        };
        let (lk, ln) = (self.log_k as usize, self.log_n as usize);
        Some(match order {
            B3MatrixOrder::RowMajor => (kv << ln) | jv,
            B3MatrixOrder::Transposed => (jv << lk) | kv,
            B3MatrixOrder::HeadGrouped { dh_bits } => {
                let dh = dh_bits as usize;
                let h = kv >> dh;
                let d_lo = kv & ((1usize << dh) - 1);
                (h << (ln + dh)) | (jv << dh) | d_lo
            }
        })
    }

    /// Maps `(r_k, r_j)` to the `MR14` weight MLE evaluation point.
    pub fn mr14_weight_point(&self, r_k: &[E], r_j: &[E]) -> Option<Vec<E>> {
        let order = self.mr14_weight_order()?;
        let mut pt = Vec::with_capacity(r_k.len() + r_j.len());
        match order {
            B3MatrixOrder::RowMajor => {
                pt.extend_from_slice(r_j);
                pt.extend_from_slice(r_k);
            }
            B3MatrixOrder::Transposed => {
                pt.extend_from_slice(r_k);
                pt.extend_from_slice(r_j);
            }
            B3MatrixOrder::HeadGrouped { dh_bits } => {
                let dh = dh_bits as usize;
                pt.extend_from_slice(&r_k[..dh]);
                pt.extend_from_slice(r_j);
                pt.extend_from_slice(&r_k[dh..]);
            }
        }
        Some(pt)
    }

    /// Maps canonical `[r_j, r_i, r_h]` to output slot coordinate order.
    pub fn out_slot_point(&self, out_point: &[E]) -> Vec<E> {
        let n = self.log_n as usize;
        let m = self.log_m as usize;
        if self.log_batch == 0 {
            if let Some(order) = self.br14_wgrad_order() {
                let r_j = &out_point[..n];
                let r_i = &out_point[n..n + m];
                let mut pt = Vec::with_capacity(out_point.len());
                match order {
                    B3MatrixOrder::RowMajor => {
                        pt.extend_from_slice(r_j);
                        pt.extend_from_slice(r_i);
                    }
                    B3MatrixOrder::Transposed => {
                        pt.extend_from_slice(r_i);
                        pt.extend_from_slice(r_j);
                    }
                    B3MatrixOrder::HeadGrouped { dh_bits } => {
                        let dh = dh_bits as usize;
                        pt.extend_from_slice(&r_i[..dh]);
                        pt.extend_from_slice(r_j);
                        pt.extend_from_slice(&r_i[dh..]);
                    }
                }
                return pt;
            }
        }
        if self.log_batch == 0 || self.out_block_bits == 0 {
            return out_point.to_vec();
        }
        let b = self.out_block_bits as usize;
        let h = self.log_batch as usize;
        let r_j = &out_point[..n];
        let r_i_lo = &out_point[n..n + m - b];
        let r_i_hi = &out_point[n + m - b..n + m];
        let r_h = &out_point[n + m..n + m + h];
        let mut pt = Vec::with_capacity(out_point.len());
        pt.extend_from_slice(r_j);
        pt.extend_from_slice(r_i_lo);
        pt.extend_from_slice(r_h);
        pt.extend_from_slice(r_i_hi);
        pt
    }

    /// Strict spec check before any transcript event.
    pub fn validate(&self) -> Result<(), Refused> {
        let bad = |msg: String| {
            Err(refuse(
                V4Site::Statement,
                format!("{NAME_GEMM_SPEC}: {}: {msg}", self.name),
            ))
        };
        if self.name.is_empty() {
            return bad("empty name".into());
        }
        if self.log_k < 2 || self.log_m == 0 || self.log_n == 0 {
            return bad(format!(
                "dims (m={}, k={}, n={}) need k>=2, m>=1, n>=1",
                self.log_m, self.log_k, self.log_n
            ));
        }
        if self.tile_log > self.log_k {
            return bad(format!("tile_log {} > log_k {}", self.tile_log, self.log_k));
        }
        if self.log_b_batch > self.log_batch {
            return bad(format!(
                "log_b_batch {} > log_batch {}",
                self.log_b_batch, self.log_batch
            ));
        }
        if self.out_block_bits > self.log_m || (self.log_batch == 0 && self.out_block_bits != 0) {
            return bad(format!(
                "out_block_bits {} off (log_m={}, log_batch={})",
                self.out_block_bits, self.log_m, self.log_batch
            ));
        }
        let max_log = self
            .out_log_size()
            .max(self.a_m0_log_size())
            .max(self.b_m0_log_size());
        if max_log > B3_GEMM_MAX_VARS {
            return bad(format!("log size {max_log} exceeds {B3_GEMM_MAX_VARS}"));
        }
        if self.out_slot.log_size() != self.out_log_size() {
            return bad(format!(
                "out_slot log_size {} != {}",
                self.out_slot.log_size(),
                self.out_log_size()
            ));
        }
        match self.kind {
            B3GemmKind::WgradDeg4 => {
                if !matches!(self.out_slot, B3OutSlot::Br14Wgrad { .. }) {
                    return bad("WgradDeg4 requires Br14Wgrad out_slot".into());
                }
                if matches!(self.op_a, B3OperandSrc::Mr14Weight { .. })
                    || matches!(self.op_b, B3OperandSrc::Mr14Weight { .. })
                {
                    return bad("WgradDeg4 operands must be cast sites".into());
                }
            }
            B3GemmKind::DgradDeg3 => {
                if matches!(self.out_slot, B3OutSlot::Br14Wgrad { .. }) {
                    return bad("DgradDeg3 requires norm out_slot".into());
                }
                if self.log_b_batch != 0 {
                    return bad("DgradDeg3 requires log_b_batch == 0".into());
                }
                if matches!(self.op_a, B3OperandSrc::Mr14Weight { .. }) {
                    return bad("DgradDeg3 op_a must be a cast site".into());
                }
                if !matches!(self.op_b, B3OperandSrc::Mr14Weight { .. }) {
                    return bad("DgradDeg3 op_b must be Mr14Weight".into());
                }
            }
            B3GemmKind::DgradDeg4 => {
                if matches!(self.out_slot, B3OutSlot::Br14Wgrad { .. }) {
                    return bad("DgradDeg4 requires norm out_slot".into());
                }
                if matches!(self.op_a, B3OperandSrc::Mr14Weight { .. })
                    || matches!(self.op_b, B3OperandSrc::Mr14Weight { .. })
                {
                    return bad("DgradDeg4 operands must be cast sites".into());
                }
            }
        }
        if let B3OperandSrc::LayerCast { layer, .. } = self.op_a {
            if self.layer != Some(layer) {
                return bad("op_a layer mismatch".into());
            }
        }
        if let B3OperandSrc::LayerCast { layer, .. } = self.op_b {
            if self.layer != Some(layer) {
                return bad("op_b layer mismatch".into());
            }
        }
        if let B3OutSlot::LayerNorm { layer, .. } = self.out_slot {
            if self.layer != Some(layer) {
                return bad("out_slot layer mismatch".into());
            }
        }
        Ok(())
    }

    /// Computes deterministic round degrees and distinct raised rounds `ts`.
    pub fn plan(&self) -> Result<B3GemmPlan, Refused> {
        self.validate()?;
        let lk = self.log_k as usize;
        let lm = self.log_m as usize;
        let ln = self.log_n as usize;
        let tl = self.tile_log as usize;
        let lb = self.log_batch as usize;
        let lbb = self.log_b_batch as usize;
        let gqa_shift = lb - lbb;
        let deg4 = self.kind.has_tmul_b();

        let total_rounds = if deg4 {
            lk + lm + ln + lb
        } else {
            lk + lm + lb
        };
        let ts = if deg4 {
            let t0 = lk + lm - 1;
            let t1 = if lm >= 2 { lk + lm - 2 } else { lk - 1 };
            let t2 = lk + lm + ln - 1;
            let t3 = if ln >= 2 { lk + lm + ln - 2 } else { lk - 2 };
            vec![t0, t1, t2, t3]
        } else {
            let t0 = lk + lm - 1;
            let t1 = if lm >= 2 { lk + lm - 2 } else { lk - 2 };
            let t2 = lk - 1;
            vec![t0, t1, t2]
        };
        if (0..ts.len()).any(|a| ts[a] >= total_rounds || ts[..a].contains(&ts[a])) {
            return Err(refuse(
                V4Site::Shape,
                format!(
                    "{NAME_GEMM_ROUNDS}: {}: raised rounds {ts:?} invalid",
                    self.name
                ),
            ));
        }

        let j_start = lk + lm;
        let h_start = if deg4 { lk + lm + ln } else { lk + lm };

        let atom_deg = |atom: usize, r: usize| -> usize {
            if r < lk {
                match (deg4, atom) {
                    (_, 0) => 1,
                    (_, 1) => usize::from(r >= tl),
                    (true, 2) => 1,
                    (true, 3) => usize::from(r >= tl),
                    (false, 2) => 1,
                    _ => 0,
                }
            } else if r < j_start {
                usize::from(atom == 0 || atom == 1)
            } else if deg4 && r < h_start {
                usize::from(atom == 2 || atom == 3)
            } else {
                let hb = r - h_start;
                match (deg4, atom) {
                    (_, 0 | 1) => 1,
                    (true, 2 | 3) => usize::from(hb >= gqa_shift),
                    _ => 0,
                }
            }
        };

        let mut degs = Vec::with_capacity(total_rounds);
        for r in 0..total_rounds {
            let base = if r < lk {
                if r < tl {
                    2
                } else if deg4 {
                    4
                } else {
                    3
                }
            } else if r < j_start {
                3
            } else if deg4 && r < h_start {
                3
            } else {
                let hb = r - h_start;
                if deg4 && hb >= gqa_shift {
                    5
                } else {
                    3
                }
            };
            let mut d = base;
            for (a, &ta) in ts.iter().enumerate() {
                if ta == r {
                    d += 2 - atom_deg(a, r);
                }
            }
            d = d.max(B3_GEMM_DEG_MIN);
            if d > B3_GEMM_DEG_MAX {
                return Err(refuse(
                    V4Site::Shape,
                    format!(
                        "{NAME_GEMM_ROUNDS}: {}: round {r} deg {d} > {B3_GEMM_DEG_MAX}",
                        self.name
                    ),
                ));
            }
            degs.push(d);
        }
        Ok(B3GemmPlan {
            total_rounds,
            degs,
            ts,
        })
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        put_u64(o, self.name.len() as u64);
        o.extend_from_slice(self.name.as_bytes());
        match self.layer {
            Some(l) => {
                put_u64(o, 1);
                put_u64(o, u64::from(l));
            }
            None => put_u64(o, 0),
        }
        put_u64(o, self.kind.tag());
        for v in [
            self.log_m,
            self.log_k,
            self.log_n,
            self.tile_log,
            self.log_batch,
            self.log_b_batch,
            self.out_block_bits,
        ] {
            put_u64(o, u64::from(v));
        }
        self.op_a.encode_to(o);
        self.op_b.encode_to(o);
        self.out_slot.encode_to(o);
    }
}

/// Concrete oracle placement for an `m_0` (or `MR14` weight) operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B3M0Placement {
    /// Layer `O2` factored LogUp*: `Y1` at `y1`, `Y2` at `y1 + 768` on O2,
    /// mask home at `home_cell` on `home_oracle` (`ORACLE_LAYER_MAIN = 1`).
    LayerO2Y2 {
        y1: u64,
        home_oracle: u32,
        home_cell: u64,
    },
    /// Direct committed column (`O_head_bwd` `CastCol::M0` or `MR14` weight).
    DirectCol {
        oracle: u32,
        offset: u64,
        home_oracle: u32,
        home_cell: u64,
    },
}

impl B3M0Placement {
    pub const fn home(&self) -> (u32, u64) {
        match *self {
            B3M0Placement::LayerO2Y2 {
                home_oracle,
                home_cell,
                ..
            }
            | B3M0Placement::DirectCol {
                home_oracle,
                home_cell,
                ..
            } => (home_oracle, home_cell),
        }
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        match *self {
            B3M0Placement::LayerO2Y2 {
                y1,
                home_oracle,
                home_cell,
            } => {
                put_u64(o, 1);
                put_u64(o, y1);
                put_u64(o, u64::from(home_oracle));
                put_u64(o, home_cell);
            }
            B3M0Placement::DirectCol {
                oracle,
                offset,
                home_oracle,
                home_cell,
            } => {
                put_u64(o, 2);
                put_u64(o, u64::from(oracle));
                put_u64(o, offset);
                put_u64(o, u64::from(home_oracle));
                put_u64(o, home_cell);
            }
        }
    }
}

/// Concrete oracle placement for a `tile_mul` column and its 4-cell home group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B3ColPlacement {
    pub oracle: u32,
    pub offset: u64,
    pub home_oracle: u32,
    pub home_cell: u64,
}

impl B3ColPlacement {
    fn encode_to(&self, o: &mut Vec<u8>) {
        put_u64(o, u64::from(self.oracle));
        put_u64(o, self.offset);
        put_u64(o, u64::from(self.home_oracle));
        put_u64(o, self.home_cell);
    }
}

/// Complete committed oracle cell placement for one Stage B.3 GEMM unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3GemmLayout {
    /// Mask oracle holding the `R-B` round blocks.
    pub mask_oracle: u32,
    /// Base cell of each round block on `mask_oracle` (`16`- or `32`-aligned).
    pub blocks: Vec<u64>,
    /// Output tensor base cell on `spec.out_slot.oracle()`.
    pub out_offset: u64,
    /// Operand A `m_0` placement.
    pub m0_a: B3M0Placement,
    /// Operand A `tile_mul` placement.
    pub tmul_a: B3ColPlacement,
    /// Operand B `m_0` (Deg4) or `MR14` `W_field` (Deg3) placement.
    pub m0_b: B3M0Placement,
    /// Operand B `tile_mul` placement (`Some` for Deg4, `None` for Deg3).
    pub tmul_b: Option<B3ColPlacement>,
    /// Public weight scale `2^{9 + s_T}` for `DgradDeg3` (`1` for Deg4).
    pub weight_scale: E,
}

/// Packs aligned `R-B` blocks and `n_homes` 4-cell home groups from `base`.
pub fn pack_mask_cells(
    base: u64,
    degs: &[usize],
    n_homes: usize,
) -> Result<(Vec<u64>, Vec<u64>, u64), Refused> {
    let mut cur = base;
    let mut blocks = Vec::with_capacity(degs.len());
    for &d in degs {
        let n = block_cells(d)?;
        let at = cur.div_ceil(n) * n;
        blocks.push(at);
        cur = at.checked_add(n).ok_or_else(|| {
            refuse(
                V4Site::Shape,
                format!("{NAME_GEMM_LAYOUT}: mask block overflow"),
            )
        })?;
    }
    let home0 = cur.div_ceil(4) * 4;
    let mut homes = Vec::with_capacity(n_homes);
    for i in 0..n_homes as u64 {
        let h = home0.checked_add(4 * i).ok_or_else(|| {
            refuse(
                V4Site::Shape,
                format!("{NAME_GEMM_LAYOUT}: home cell overflow"),
            )
        })?;
        homes.push(h);
    }
    let end = home0.checked_add(4 * n_homes as u64).ok_or_else(|| {
        refuse(
            V4Site::Shape,
            format!("{NAME_GEMM_LAYOUT}: mask end overflow"),
        )
    })?;
    Ok((blocks, homes, end))
}

impl B3GemmLayout {
    /// Strict check: alignment, oracle kinds, nonzero scale, zero overlap.
    pub fn check(&self, spec: &B3GemmSpec, plan: &B3GemmPlan) -> Result<(), Refused> {
        let bad = |msg: String| {
            Err(refuse(
                V4Site::Shape,
                format!("{NAME_GEMM_LAYOUT}: {}: {msg}", spec.name),
            ))
        };
        if self.blocks.len() != plan.degs.len() {
            return bad(format!(
                "{} mask blocks for {} rounds",
                self.blocks.len(),
                plan.degs.len()
            ));
        }
        if self.weight_scale.is_zero() {
            return bad("zero weight_scale".into());
        }
        if spec.kind.has_tmul_b() && self.weight_scale != E::one() {
            return bad("Deg4 requires unit weight_scale".into());
        }
        if self.tmul_b.is_some() != spec.kind.has_tmul_b() {
            return bad("tmul_b presence disagrees with GEMM kind".into());
        }
        let mut mask_spans: Vec<(u32, u64, u64)> = Vec::new();
        let mut data_spans: Vec<(u32, u64, u64)> = Vec::new();
        let push_span = |spans: &mut Vec<(u32, u64, u64)>,
                         o: u32,
                         at: u64,
                         len: u64,
                         align: u64,
                         what: &str|
         -> Result<(), Refused> {
            if len == 0 || align == 0 || at % align != 0 {
                return Err(refuse(
                    V4Site::Shape,
                    format!(
                        "{NAME_GEMM_LAYOUT}: {}: {what} at {at} not aligned to {align}",
                        spec.name
                    ),
                ));
            }
            let end = at.checked_add(len).ok_or_else(|| {
                refuse(
                    V4Site::Shape,
                    format!("{NAME_GEMM_LAYOUT}: {}: {what} overflow", spec.name),
                )
            })?;
            spans.push((o, at, end));
            Ok(())
        };

        let out_len = 1u64 << spec.out_log_size();
        push_span(
            &mut data_spans,
            spec.out_slot.oracle(),
            self.out_offset,
            out_len,
            out_len,
            "out_slot",
        )?;

        for (j, (&b, &d)) in self.blocks.iter().zip(&plan.degs).enumerate() {
            let n = block_cells(d)?;
            push_span(
                &mut mask_spans,
                self.mask_oracle,
                b,
                n,
                n,
                &format!("round_block[{j}]"),
            )?;
        }

        let check_m0 = |src: B3OperandSrc,
                        pl: B3M0Placement,
                        log_sz: u32,
                        label: &str,
                        ms: &mut Vec<(u32, u64, u64)>,
                        ds: &mut Vec<(u32, u64, u64)>|
         -> Result<(), Refused> {
            match (src, pl) {
                (
                    B3OperandSrc::LayerCast { .. },
                    B3M0Placement::LayerO2Y2 {
                        y1,
                        home_oracle,
                        home_cell,
                    },
                ) => {
                    if home_oracle != ORACLE_LAYER_MAIN {
                        return bad(format!(
                            "{label} LayerO2Y2 home_oracle {home_oracle} != {ORACLE_LAYER_MAIN}"
                        ));
                    }
                    if y1 % 256 != 0
                        || !y1
                            .checked_add(O2_SITE_CELLS)
                            .is_some_and(|e| e <= 1 << O2_LOG_N)
                    {
                        return bad(format!("{label} O2 y1 {y1} misaligned or past O2"));
                    }
                    push_span(
                        ds,
                        ORACLE_LAYER_CAST_Y,
                        y1 + 768,
                        768,
                        256,
                        &format!("{label}.y2"),
                    )?;
                    push_span(ms, home_oracle, home_cell, 4, 4, &format!("{label}.home"))?;
                }
                (
                    B3OperandSrc::HeadCast { .. },
                    B3M0Placement::DirectCol {
                        oracle,
                        offset,
                        home_oracle,
                        home_cell,
                    },
                ) => {
                    if oracle != ORACLE_HEAD_BWD {
                        return bad(format!(
                            "{label} HeadCast oracle {oracle} != {ORACLE_HEAD_BWD}"
                        ));
                    }
                    let sz = 1u64 << log_sz;
                    push_span(ds, oracle, offset, sz, sz, &format!("{label}.col"))?;
                    push_span(ms, home_oracle, home_cell, 4, 4, &format!("{label}.home"))?;
                }
                (
                    B3OperandSrc::Mr14Weight { .. },
                    B3M0Placement::DirectCol {
                        oracle,
                        offset,
                        home_oracle,
                        home_cell,
                    },
                ) => {
                    if oracle != ORACLE_MR14 {
                        return bad(format!(
                            "{label} Mr14Weight oracle {oracle} != {ORACLE_MR14}"
                        ));
                    }
                    let sz = 1u64 << log_sz;
                    push_span(ds, oracle, offset, sz, sz, &format!("{label}.weight"))?;
                    push_span(ms, home_oracle, home_cell, 4, 4, &format!("{label}.home"))?;
                }
                _ => return bad(format!("{label} placement disagrees with operand source")),
            }
            Ok(())
        };

        check_m0(
            spec.op_a,
            self.m0_a,
            spec.a_m0_log_size(),
            "m0_a",
            &mut mask_spans,
            &mut data_spans,
        )?;
        check_m0(
            spec.op_b,
            self.m0_b,
            spec.b_m0_log_size(),
            "m0_b",
            &mut mask_spans,
            &mut data_spans,
        )?;

        let check_tmul = |src: B3OperandSrc,
                          pl: B3ColPlacement,
                          log_sz: u32,
                          label: &str,
                          ms: &mut Vec<(u32, u64, u64)>,
                          ds: &mut Vec<(u32, u64, u64)>|
         -> Result<(), Refused> {
            let want_oracle = match src {
                B3OperandSrc::LayerCast { .. } => ORACLE_LAYER_MAIN,
                B3OperandSrc::HeadCast { .. } => ORACLE_HEAD_BWD,
                B3OperandSrc::Mr14Weight { .. } => {
                    return bad(format!("{label} unexpected on Mr14Weight"))
                }
            };
            if pl.oracle != want_oracle {
                return bad(format!("{label} oracle {} != {want_oracle}", pl.oracle));
            }
            let sz = 1u64 << log_sz;
            push_span(ds, pl.oracle, pl.offset, sz, sz, &format!("{label}.col"))?;
            push_span(
                ms,
                pl.home_oracle,
                pl.home_cell,
                4,
                4,
                &format!("{label}.home"),
            )?;
            Ok(())
        };

        check_tmul(
            spec.op_a,
            self.tmul_a,
            spec.a_tmul_log_size(),
            "tmul_a",
            &mut mask_spans,
            &mut data_spans,
        )?;
        if let (Some(tb), Some(log_tb)) = (self.tmul_b, spec.b_tmul_log_size()) {
            check_tmul(
                spec.op_b,
                tb,
                log_tb,
                "tmul_b",
                &mut mask_spans,
                &mut data_spans,
            )?;
        }

        // Mask blocks and homes must be pairwise disjoint and off data spans.
        let mut all = mask_spans;
        all.extend(data_spans);
        all.sort_unstable();
        if let Some(w) = all.windows(2).find(|w| w[0].0 == w[1].0 && w[1].1 < w[0].2) {
            return bad(format!(
                "oracle {} [{}, {}) overlaps [{}, {})",
                w[0].0, w[0].1, w[0].2, w[1].1, w[1].2
            ));
        }
        Ok(())
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        put_u64(o, u64::from(self.mask_oracle));
        put_u64(o, self.blocks.len() as u64);
        for &b in &self.blocks {
            put_u64(o, b);
        }
        put_u64(o, self.out_offset);
        self.m0_a.encode_to(o);
        self.tmul_a.encode_to(o);
        self.m0_b.encode_to(o);
        match self.tmul_b {
            Some(tb) => {
                put_u64(o, 1);
                tb.encode_to(o);
            }
            None => put_u64(o, 0),
        }
        put_e(o, &self.weight_scale);
    }
}

/// Output mask blinding `out_claim.value = N~(point) + kappa * m_out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B3OutMask {
    /// Home group in the output slot's opening scope (for `out_lin_claim`).
    pub out_home_oracle: u32,
    pub out_home_cell: u64,
    /// Home group on `layout.mask_oracle` (mirrored if cross-scope).
    pub rb_home_oracle: u32,
    pub rb_home_cell: u64,
    /// Nonzero mask weight `kappa_out` in `GF(p^3)`.
    pub kappa: E,
}

impl B3OutMask {
    /// Same-oracle mask home when `out_slot` and `R-B` share one opening scope.
    pub const fn same_oracle(oracle: u32, cell: u64, kappa: E) -> Self {
        B3OutMask {
            out_home_oracle: oracle,
            out_home_cell: cell,
            rb_home_oracle: oracle,
            rb_home_cell: cell,
            kappa,
        }
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        put_u64(o, u64::from(self.out_home_oracle));
        put_u64(o, self.out_home_cell);
        put_u64(o, u64::from(self.rb_home_oracle));
        put_u64(o, self.rb_home_cell);
        put_e(o, &self.kappa);
    }
}

/// Output tensor claim entering `verify_b3_gemm_unit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3OutClaim {
    /// Canonical GEMM point `[r_j (log_n), r_i (log_m), r_h (log_batch)]`.
    pub point: Vec<E>,
    /// `N~(point)` if unmasked, or `N~(point) + kappa * m_out` if masked.
    pub value: E,
    /// Optional mask home blinding `value` so zero secret evaluations leak.
    pub mask_home: Option<B3OutMask>,
}

impl B3OutClaim {
    fn encode_to(&self, o: &mut Vec<u8>) {
        put_u64(o, self.point.len() as u64);
        for p in &self.point {
            put_e(o, p);
        }
        put_e(o, &self.value);
        match self.mask_home {
            Some(m) => {
                put_u64(o, 1);
                m.encode_to(o);
            }
            None => put_u64(o, 0),
        }
    }
}

/// Prover wire message for one Stage B.3 scaled GEMM sum-check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3GemmProof {
    pub mu_t: E,
    /// Form (b) round messages: `[h(0), h(2), .., h(d_j)]` per round.
    pub rounds: Vec<Vec<E>>,
    /// Masked finals: `[m0_A, tmul_A, m0_B, tmul_B]` or `[m0_A, tmul_A, W]`.
    pub finals: Vec<E>,
}

/// Consumer point `rho2` and closing `LinClaim` for an `m_0` or weight operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3M0Claim {
    /// Consumer evaluation point `rho2` (`O2` `Y2(c)` tie or direct column).
    pub rho2: Vec<E>,
    /// Nonzero mask weight `kappa(r_{t_a})` on the operand's home scalar.
    pub kappa: E,
    /// Masked evaluation `m0(rho2) + kappa * m_home`.
    pub value: E,
    /// Closing `LinClaim`: `m0_claim` on `O2` `Y2` or direct col + home term.
    pub claim: LinClaim<E>,
}

/// Verified challenges and all closing claims of one Stage B.3 GEMM unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3GemmOut {
    pub eps: E,
    /// Full sum-check point `[r_k, r'_i, (r'_j), (r'_h)]`.
    pub point: Vec<E>,
    pub r_k: Vec<E>,
    pub r_i_prime: Vec<E>,
    pub r_j_prime: Vec<E>,
    pub r_h_prime: Vec<E>,
    pub sigma: E,
    pub kappas: Vec<E>,
    pub plan: B3GemmPlan,
    /// Closing claim on `R-B` blocks (plus `rb_home` when output is masked).
    pub sigma_claim: LinClaim<E>,
    /// Closing claim on output slot (`BR14` `g_*` or `O1`/`O_head_bwd` `N`).
    pub out_lin_claim: LinClaim<E>,
    /// Operand A `m_0` point `rho2_A` and `O2` `Y2` / `O_head_bwd` claim.
    pub m0_a: B3M0Claim,
    /// Operand A `tile_mul` linear claim on `O1` / `O_head_bwd` + home term.
    pub tmul_a_claim: LinClaim<E>,
    /// Operand B `m_0` consumer point `rho2_B` or `MR14` weight opening claim.
    pub m0_b: B3M0Claim,
    /// Operand B `tile_mul` claim on `O1` / `O_head_bwd` (`None` on Deg3).
    pub tmul_b_claim: Option<LinClaim<E>>,
    /// Number of round and final checks executed (strictly nonzero).
    pub checked: usize,
}

impl B3GemmOut {
    /// Collects all emitted closing claims in canonical verifier order.
    pub fn all_claims(&self) -> Vec<&LinClaim<E>> {
        let mut v = vec![
            &self.sigma_claim,
            &self.out_lin_claim,
            &self.m0_a.claim,
            &self.tmul_a_claim,
            &self.m0_b.claim,
        ];
        if let Some(tb) = &self.tmul_b_claim {
            v.push(tb);
        }
        v
    }
}

/// Canonical statement encoding absorbed under [`B3_GEMM_STMT`].
pub fn encode_b3_gemm_statement(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    plan: &B3GemmPlan,
    out_claim: &B3OutClaim,
) -> Vec<u8> {
    let mut o = Vec::new();
    put_u64(&mut o, B3_GEMM_MAGIC);
    spec.encode_to(&mut o);
    layout.encode_to(&mut o);
    put_u64(&mut o, plan.degs.len() as u64);
    for &d in &plan.degs {
        put_u64(&mut o, d as u64);
    }
    put_u64(&mut o, plan.ts.len() as u64);
    for &t in &plan.ts {
        put_u64(&mut o, t as u64);
    }
    out_claim.encode_to(&mut o);
    o
}

fn check_out_claim(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    plan: &B3GemmPlan,
    out_claim: &B3OutClaim,
) -> Result<(), Refused> {
    let want = spec.out_log_size() as usize;
    if out_claim.point.len() != want {
        return Err(refuse(
            V4Site::Input,
            format!(
                "{NAME_GEMM_POINT}: {}: got {}, want {want}",
                spec.name,
                out_claim.point.len()
            ),
        ));
    }
    if let Some(om) = out_claim.mask_home {
        if om.kappa.is_zero() {
            return Err(refuse(
                V4Site::Input,
                format!("{NAME_GEMM_OUT_MASK}: {}", spec.name),
            ));
        }
        if om.out_home_cell % 4 != 0 || om.rb_home_cell % 4 != 0 {
            return Err(refuse(
                V4Site::Shape,
                format!(
                    "{NAME_GEMM_LAYOUT}: {}: out mask home not 4-aligned",
                    spec.name
                ),
            ));
        }
        if om.rb_home_oracle != layout.mask_oracle {
            return Err(refuse(
                V4Site::Shape,
                format!(
                    "{NAME_GEMM_LAYOUT}: {}: rb_home_oracle {} != mask_oracle {}",
                    spec.name, om.rb_home_oracle, layout.mask_oracle
                ),
            ));
        }
        // Check rb_home and out_home do not overlap blocks, homes, or out_slot.
        let mut check_free = |o: u32, cell: u64, what: &str| -> Result<(), Refused> {
            let end = cell.checked_add(4).ok_or_else(|| {
                refuse(
                    V4Site::Shape,
                    format!("{NAME_GEMM_LAYOUT}: {}: {what} overflow", spec.name),
                )
            })?;
            let out_end = layout.out_offset + (1u64 << spec.out_log_size());
            if o == spec.out_slot.oracle() && cell < out_end && layout.out_offset < end {
                return Err(refuse(
                    V4Site::Shape,
                    format!(
                        "{NAME_GEMM_LAYOUT}: {}: {what} overlaps out_slot",
                        spec.name
                    ),
                ));
            }
            if o == layout.mask_oracle {
                for (&b, &d) in layout.blocks.iter().zip(&plan.degs) {
                    let bn = block_cells(d)?;
                    if cell < b + bn && b < end {
                        return Err(refuse(
                            V4Site::Shape,
                            format!(
                                "{NAME_GEMM_LAYOUT}: {}: {what} overlaps round block {b}",
                                spec.name
                            ),
                        ));
                    }
                }
            }
            let atom_homes = [
                Some(layout.m0_a.home()),
                Some((layout.tmul_a.home_oracle, layout.tmul_a.home_cell)),
                Some(layout.m0_b.home()),
                layout.tmul_b.map(|tb| (tb.home_oracle, tb.home_cell)),
            ];
            for (ho, hc) in atom_homes.into_iter().flatten() {
                if o == ho && cell < hc + 4 && hc < end {
                    return Err(refuse(
                        V4Site::Shape,
                        format!(
                            "{NAME_GEMM_LAYOUT}: {}: {what} overlaps atom home {hc}",
                            spec.name
                        ),
                    ));
                }
            }
            Ok(())
        };
        check_free(om.rb_home_oracle, om.rb_home_cell, "rb_home")?;
        check_free(om.out_home_oracle, om.out_home_cell, "out_home")?;
    }
    Ok(())
}

fn live_chal(what: &str, x: E) -> Result<(), Refused> {
    match site::check(Site::DsWeight, !x.is_zero()) {
        Some(()) => Ok(()),
        None => Err(refuse(V4Site::Input, format!("{NAME_GEMM_ZERO}: {what}"))),
    }
}

/// Evaluates the public closing relation `Phi(point, finals)` for one GEMM.
pub fn eval_b3_gemm_phi(
    spec: &B3GemmSpec,
    weight_scale: E,
    out_point: &[E],
    sc_point: &[E],
    finals: &[E],
) -> E {
    let ln = spec.log_n as usize;
    let lm = spec.log_m as usize;
    let lk = spec.log_k as usize;
    let lb = spec.log_batch as usize;

    let r_j = &out_point[..ln];
    let r_i = &out_point[ln..ln + lm];
    let r_h = &out_point[ln + lm..ln + lm + lb];

    let r_i_p = &sc_point[lk..lk + lm];
    if spec.kind.has_tmul_b() {
        let r_j_p = &sc_point[lk + lm..lk + lm + ln];
        let r_h_p = &sc_point[lk + lm + ln..];
        eval_eq(r_i, r_i_p)
            .mul_fast(eval_eq(r_j, r_j_p))
            .mul_fast(eval_eq(r_h, r_h_p))
            .mul_fast(finals[0])
            .mul_fast(finals[1])
            .mul_fast(finals[2])
            .mul_fast(finals[3])
    } else {
        let r_h_p = &sc_point[lk + lm..];
        weight_scale
            .mul_fast(eval_eq(r_i, r_i_p))
            .mul_fast(eval_eq(r_h, r_h_p))
            .mul_fast(finals[0])
            .mul_fast(finals[1])
            .mul_fast(finals[2])
    }
}

fn build_m0_claim(
    pl: &B3M0Placement,
    rho2: Vec<E>,
    kappa: E,
    value: E,
) -> Result<B3M0Claim, Refused> {
    let claim = match *pl {
        B3M0Placement::LayerO2Y2 { y1, home_cell, .. } => m0_claim(y1, home_cell, kappa, value)?,
        B3M0Placement::DirectCol {
            oracle,
            offset,
            home_oracle,
            home_cell,
        } => {
            let data = LinTerm {
                oracle,
                offset,
                log_size: rho2.len() as u32,
                point: rho2.clone(),
                coef: E::one(),
            };
            let home = home_term(home_oracle, home_cell, kappa)?;
            LinClaim {
                terms: vec![data, home],
                value,
            }
            .canonical()
        }
    };
    Ok(B3M0Claim {
        rho2,
        kappa,
        value,
        claim,
    })
}

/// Builds the canonical closing claims from verified sum-check outputs.
#[allow(clippy::too_many_arguments)]
pub fn build_b3_gemm_out(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    plan: B3GemmPlan,
    out_claim: &B3OutClaim,
    eps: E,
    point: Vec<E>,
    sigma: E,
    kappas: Vec<E>,
    finals: &[E],
    checked: usize,
) -> Result<B3GemmOut, Refused> {
    let lk = spec.log_k as usize;
    let lm = spec.log_m as usize;
    let ln = spec.log_n as usize;
    let tl = spec.tile_log as usize;
    let gqa_shift = (spec.log_batch - spec.log_b_batch) as usize;

    let r_k = point[..lk].to_vec();
    let r_i_prime = point[lk..lk + lm].to_vec();
    let (r_j_prime, r_h_prime) = if spec.kind.has_tmul_b() {
        (
            point[lk + lm..lk + lm + ln].to_vec(),
            point[lk + lm + ln..].to_vec(),
        )
    } else {
        (Vec::new(), point[lk + lm..].to_vec())
    };
    let r_t = &r_k[tl..];
    let r_h_b = &r_h_prime[gqa_shift..];

    // 1. Sigma claim over R-B round blocks (+ output mask home if masked).
    let mut kc = None;
    let mut sigma_terms = Vec::new();
    for (j, &r) in point.iter().enumerate() {
        let bt = mp::round_block_with(&mut kc, r, plan.degs[j], layout.blocks[j])
            .map_err(|why| refuse(V4Site::Input, why))?;
        sigma_terms.extend(bt.into_iter().map(|t| LinTerm {
            oracle: layout.mask_oracle,
            ..t
        }));
    }
    if let Some(om) = out_claim.mask_home {
        let inv_2n = pow2_e(plan.total_rounds)
            .inverse()
            .ok_or_else(|| refuse(V4Site::Statement, "pow2 not invertible"))?;
        let w = eps.mul_fast(inv_2n).mul_fast(om.kappa);
        sigma_terms.push(home_term(om.rb_home_oracle, om.rb_home_cell, w)?);
    }
    let sigma_claim = LinClaim {
        terms: sigma_terms,
        value: sigma,
    }
    .canonical();

    // 2. Output slot claim on BR14 (wgrad) or O1 / O_head_bwd (dgrad).
    let mut out_terms = vec![LinTerm {
        oracle: spec.out_slot.oracle(),
        offset: layout.out_offset,
        log_size: spec.out_log_size(),
        point: spec.out_slot_point(&out_claim.point),
        coef: E::one(),
    }];
    if let Some(om) = out_claim.mask_home {
        out_terms.push(home_term(om.out_home_oracle, om.out_home_cell, om.kappa)?);
    }
    let out_lin_claim = LinClaim {
        terms: out_terms,
        value: out_claim.value,
    }
    .canonical();

    // 3. Operand A m0 consumer point rho2_A = [r_k, r'_i, r'_h].
    let mut rho2_a = Vec::with_capacity(spec.a_m0_log_size() as usize);
    rho2_a.extend_from_slice(&r_k);
    rho2_a.extend_from_slice(&r_i_prime);
    rho2_a.extend_from_slice(&r_h_prime);
    let m0_a = build_m0_claim(&layout.m0_a, rho2_a, kappas[0], finals[0])?;

    // 4. Operand A tile_mul at [r_k[tile_log..], r'_i, r'_h].
    let mut pt_ta = Vec::with_capacity(spec.a_tmul_log_size() as usize);
    pt_ta.extend_from_slice(r_t);
    pt_ta.extend_from_slice(&r_i_prime);
    pt_ta.extend_from_slice(&r_h_prime);
    let tmul_a_claim = LinClaim {
        terms: vec![
            LinTerm {
                oracle: layout.tmul_a.oracle,
                offset: layout.tmul_a.offset,
                log_size: spec.a_tmul_log_size(),
                point: pt_ta,
                coef: E::one(),
            },
            home_term(
                layout.tmul_a.home_oracle,
                layout.tmul_a.home_cell,
                kappas[1],
            )?,
        ],
        value: finals[1],
    }
    .canonical();

    // 5. Operand B m0 (Deg4) or MR14 weight (Deg3).
    let (m0_b, tmul_b_claim) = if spec.kind.has_tmul_b() {
        let mut rho2_b = Vec::with_capacity(spec.b_m0_log_size() as usize);
        rho2_b.extend_from_slice(&r_k);
        rho2_b.extend_from_slice(&r_j_prime);
        rho2_b.extend_from_slice(r_h_b);
        let m0_b = build_m0_claim(&layout.m0_b, rho2_b, kappas[2], finals[2])?;

        let tb = layout.tmul_b.expect("checked in layout.check");
        let log_tb = spec.b_tmul_log_size().expect("Deg4 has tmul_b");
        let mut pt_tb = Vec::with_capacity(log_tb as usize);
        pt_tb.extend_from_slice(r_t);
        pt_tb.extend_from_slice(&r_j_prime);
        pt_tb.extend_from_slice(r_h_b);
        let tb_claim = LinClaim {
            terms: vec![
                LinTerm {
                    oracle: tb.oracle,
                    offset: tb.offset,
                    log_size: log_tb,
                    point: pt_tb,
                    coef: E::one(),
                },
                home_term(tb.home_oracle, tb.home_cell, kappas[3])?,
            ],
            value: finals[3],
        }
        .canonical();
        (m0_b, Some(tb_claim))
    } else {
        let r_j = &out_claim.point[..ln];
        let rho2_w = spec.mr14_weight_point(&r_k, r_j).ok_or_else(|| {
            refuse(
                V4Site::Statement,
                format!("{NAME_GEMM_SPEC}: {}: Deg3 missing MR14 weight", spec.name),
            )
        })?;
        let m0_b = build_m0_claim(&layout.m0_b, rho2_w, kappas[2], finals[2])?;
        (m0_b, None)
    };

    Ok(B3GemmOut {
        eps,
        point,
        r_k,
        r_i_prime,
        r_j_prime,
        r_h_prime,
        sigma,
        kappas,
        plan,
        sigma_claim,
        out_lin_claim,
        m0_a,
        tmul_a_claim,
        m0_b,
        tmul_b_claim,
        checked,
    })
}

/// Verifies one Stage B.3 degree-3 or degree-4 masked GEMM sum-check on `t`.
///
/// Refuses every structural, shape, layout, degree, round-count, arity, and
/// zero-challenge violation before emitting closing claims; zero waivers.
pub fn verify_b3_gemm_unit<F: FsChain>(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    out_claim: &B3OutClaim,
    t: &mut F,
    proof: &B3GemmProof,
) -> Result<B3GemmOut, Refused> {
    let plan = spec.plan()?;
    layout.check(spec, &plan)?;
    check_out_claim(spec, layout, &plan, out_claim)?;

    if proof.rounds.len() != plan.degs.len() {
        return Err(refuse(
            V4Site::Shape,
            format!(
                "{NAME_GEMM_ROUNDS}: {}: got {} rounds, want {}",
                spec.name,
                proof.rounds.len(),
                plan.degs.len()
            ),
        ));
    }
    let widths: Vec<usize> = proof.rounds.iter().map(Vec::len).collect();
    if widths != plan.degs {
        return Err(refuse(
            V4Site::Shape,
            format!(
                "{NAME_GEMM_ROUNDS}: {}: round widths {widths:?}, want {:?}",
                spec.name, plan.degs
            ),
        ));
    }
    let want_finals = spec.kind.n_atoms();
    if proof.finals.len() != want_finals {
        return Err(refuse(
            V4Site::Shape,
            format!(
                "{NAME_GEMM_SHAPE}: {}: got {} finals, want {want_finals}",
                spec.name,
                proof.finals.len()
            ),
        ));
    }

    t.absorb(
        B3_GEMM_STMT,
        &encode_b3_gemm_statement(spec, layout, &plan, out_claim),
    );

    let unit = MaskedUnit {
        mu_t: Some(proof.mu_t),
        rounds: &proof.rounds,
        finals: &proof.finals,
    };
    let phi =
        |p: &[E], f: &[E]| eval_b3_gemm_phi(spec, layout.weight_scale, &out_claim.point, p, f);
    let out = verify_unit(t, true, out_claim.value, &plan.degs, &plan.ts, &unit, phi)?;
    live_chal("eps", out.eps)?;
    absorb_ext(t, SC_FINALS, &proof.finals);

    build_b3_gemm_out(
        spec,
        layout,
        plan,
        out_claim,
        out.eps,
        out.point,
        out.sigma,
        out.kappas,
        &proof.finals,
        out.checked,
    )
}

/// Checks every emitted closing claim of `out` against opened cells `src`.
pub fn check_b3_gemm_closings<S: CellSource + ?Sized>(
    src: &S,
    out: &B3GemmOut,
) -> Result<(), Refused> {
    let check_one = |label: &str, cl: &LinClaim<E>| -> Result<(), Refused> {
        let mut s = E::zero();
        for t in &cl.terms {
            let v = eval_term(src, t).ok_or_else(|| {
                refuse(
                    V4Site::Input,
                    format!("{NAME_GEMM_CLOSE}: {label}: term eval failed"),
                )
            })?;
            s += v;
        }
        if s != cl.value {
            return Err(refuse(V4Site::Input, format!("{NAME_GEMM_CLOSE}: {label}")));
        }
        Ok(())
    };
    check_one("sigma_claim", &out.sigma_claim)?;
    check_one("out_lin_claim", &out.out_lin_claim)?;
    check_one("m0_a", &out.m0_a.claim)?;
    check_one("tmul_a", &out.tmul_a_claim)?;
    check_one("m0_b", &out.m0_b.claim)?;
    if let Some(tb) = &out.tmul_b_claim {
        check_one("tmul_b", tb)?;
    }
    Ok(())
}

// ---------------------------------------------------------------- Nano tables

/// Declarative table of the `2` Llama Nano 8M head B.3 GEMMs (`gnf`, `dU`).
pub fn nano_head_gemm_table() -> Vec<B3GemmSpec> {
    vec![
        B3GemmSpec {
            name: "head.gnf".into(),
            layer: None,
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 12,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: B3OperandSrc::HeadCast { arm: HeadArm::H2 },
            op_b: B3OperandSrc::Mr14Weight {
                kind: TensorKind::Embedding,
                layer: 0,
                unemb: true,
                k_major: false,
            },
            out_slot: B3OutSlot::HeadNorm {
                arm: HeadArm::Hn1,
                leg: 0,
                log_size: 16,
            },
        },
        B3GemmSpec {
            name: "head.dU".into(),
            layer: None,
            kind: B3GemmKind::WgradDeg4,
            log_m: 12,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: B3OperandSrc::HeadCast { arm: HeadArm::H3 },
            op_b: B3OperandSrc::HeadCast { arm: HeadArm::H4 },
            out_slot: B3OutSlot::Br14Wgrad {
                name: "g_embedding".into(),
                log_size: 20,
            },
        },
    ]
}

/// Declarative table of all `18` Llama Nano 8M Stage B.3 GEMMs for `layer`.
///
/// Covers `7` `WgradDeg4` (`g_down`, `g_gate`, `g_up`, `g_wo`, `g_wq`, `g_wk`,
/// `g_wv`), `7` `DgradDeg3` (`gh`, `gn_a`, `gn_b`, `gavn`, `gn1_q`, `gn1_k`,
/// `gn1_v`), and `4` batched-head attention `DgradDeg4` (`gp`, `gqr`, `gkr`,
/// `gv`).
pub fn nano_layer_gemm_table(layer: u32) -> Vec<B3GemmSpec> {
    let lc = |site: CastSite| B3OperandSrc::LayerCast { layer, site };
    let wt = |kind: TensorKind| B3OperandSrc::Mr14Weight {
        kind,
        layer,
        unemb: false,
        k_major: false,
    };
    let ln = |site: NormSite, leg: u32, log_size: u32| B3OutSlot::LayerNorm {
        layer,
        site,
        leg,
        log_size,
    };
    let wg = |slot: &str, log_size: u32| B3OutSlot::Br14Wgrad {
        name: format!("{slot}_{layer}"),
        log_size,
    };
    let nm = |s: &str| format!("l{layer}.{s}");

    vec![
        // MLP dgrads (Theorem 2.1b, Deg3).
        B3GemmSpec {
            name: nm("gh"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 8,
            log_n: 10,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L1),
            op_b: wt(TensorKind::Down),
            out_slot: ln(NormSite::N1, 0, 18),
        },
        B3GemmSpec {
            name: nm("gn_a"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 10,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L3),
            op_b: wt(TensorKind::Gate),
            out_slot: ln(NormSite::N2N3, 0, 16),
        },
        B3GemmSpec {
            name: nm("gn_b"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 10,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L5),
            op_b: wt(TensorKind::Up),
            out_slot: ln(NormSite::N2N3, 1, 16),
        },
        // MLP wgrads (Theorem 2.1, Deg4).
        B3GemmSpec {
            name: nm("g_down"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 8,
            log_k: 8,
            log_n: 10,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L2),
            op_b: lc(CastSite::L23),
            out_slot: wg("g_down", 18),
        },
        B3GemmSpec {
            name: nm("g_gate"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 10,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L4),
            op_b: lc(CastSite::L24),
            out_slot: wg("g_gate", 18),
        },
        B3GemmSpec {
            name: nm("g_up"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 10,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L6),
            op_b: lc(CastSite::L24),
            out_slot: wg("g_up", 18),
        },
        // Attention output projection (dgrad Deg3 + wgrad Deg4).
        B3GemmSpec {
            name: nm("gavn"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L8),
            op_b: wt(TensorKind::Wo),
            out_slot: ln(NormSite::N6, 0, 16),
        },
        B3GemmSpec {
            name: nm("g_wo"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 8,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L9),
            op_b: lc(CastSite::L25),
            out_slot: wg("g_wo", 16),
        },
        // Attention core dgrads (Theorem 2.1, batched 4-head Deg4).
        // `gp` (`N7`, `gavn @ V^T`) feeds softmax VJP producing `gsc`.
        B3GemmSpec {
            name: nm("gp"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg4,
            log_m: 8,
            log_k: 6,
            log_n: 8,
            tile_log: 6,
            log_batch: 2,
            log_b_batch: 0,
            out_block_bits: 1,
            op_a: lc(CastSite::L10),
            op_b: lc(CastSite::L29),
            out_slot: ln(NormSite::N7, 0, 18),
        },
        B3GemmSpec {
            name: nm("gqr"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg4,
            log_m: 8,
            log_k: 8,
            log_n: 6,
            tile_log: 7,
            log_batch: 2,
            log_b_batch: 0,
            out_block_bits: 1,
            op_a: lc(CastSite::L14),
            op_b: lc(CastSite::L27),
            out_slot: ln(NormSite::N9, 0, 16),
        },
        B3GemmSpec {
            name: nm("gkr"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg4,
            log_m: 8,
            log_k: 8,
            log_n: 6,
            tile_log: 7,
            log_batch: 2,
            log_b_batch: 2,
            out_block_bits: 1,
            op_a: lc(CastSite::L15),
            op_b: lc(CastSite::L28),
            out_slot: ln(NormSite::N10, 0, 16),
        },
        B3GemmSpec {
            name: nm("gv"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg4,
            log_m: 8,
            log_k: 8,
            log_n: 6,
            tile_log: 7,
            log_batch: 2,
            log_b_batch: 2,
            out_block_bits: 1,
            op_a: lc(CastSite::L13),
            op_b: lc(CastSite::L11),
            out_slot: ln(NormSite::N11, 0, 16),
        },
        // QKV dgrads into `gn1` (`N12N14`, Theorem 2.1b, Deg3).
        B3GemmSpec {
            name: nm("gn1_q"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 8,
            log_n: 8,
            tile_log: 6,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L16),
            op_b: wt(TensorKind::Wq),
            out_slot: ln(NormSite::N12N14, 0, 16),
        },
        B3GemmSpec {
            name: nm("gn1_k"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 6,
            log_n: 8,
            tile_log: 6,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L18),
            op_b: wt(TensorKind::Wk),
            out_slot: ln(NormSite::N12N14, 1, 16),
        },
        B3GemmSpec {
            name: nm("gn1_v"),
            layer: Some(layer),
            kind: B3GemmKind::DgradDeg3,
            log_m: 8,
            log_k: 6,
            log_n: 8,
            tile_log: 6,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L20),
            op_b: wt(TensorKind::Wv),
            out_slot: ln(NormSite::N12N14, 2, 16),
        },
        // QKV wgrads (Theorem 2.1, Deg4).
        B3GemmSpec {
            name: nm("g_wq"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 8,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L17),
            op_b: lc(CastSite::L26),
            out_slot: wg("g_wq", 16),
        },
        B3GemmSpec {
            name: nm("g_wk"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 6,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L19),
            op_b: lc(CastSite::L26),
            out_slot: wg("g_wk", 14),
        },
        B3GemmSpec {
            name: nm("g_wv"),
            layer: Some(layer),
            kind: B3GemmKind::WgradDeg4,
            log_m: 6,
            log_k: 8,
            log_n: 8,
            tile_log: 7,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: lc(CastSite::L21),
            op_b: lc(CastSite::L26),
            out_slot: wg("g_wv", 14),
        },
    ]
}

/// Complete Llama Nano 8M Stage B.3 GEMM table in reverse backward order.
pub fn nano_all_gemm_table() -> Vec<B3GemmSpec> {
    let mut v = Vec::with_capacity(NANO_TOTAL_GEMMS);
    v.extend(nano_head_gemm_table());
    for l in (0..N_LAYERS as u32).rev() {
        v.extend(nano_layer_gemm_table(l));
    }
    v
}

/// Validates every spec in `specs` and checks disjoint output/weight slots.
pub fn validate_gemm_table(specs: &[B3GemmSpec]) -> Result<(), Refused> {
    let mut names = BTreeSet::new();
    let mut outs = BTreeSet::new();
    let mut weights = BTreeSet::new();
    for s in specs {
        s.plan()?;
        if !names.insert(s.name.as_str()) {
            return Err(refuse(
                V4Site::Statement,
                format!("{NAME_GEMM_TABLE}: duplicate gemm name {}", s.name),
            ));
        }
        let key = s.out_slot.slot_key();
        if !outs.insert(key.clone()) {
            return Err(refuse(
                V4Site::Statement,
                format!(
                    "{NAME_GEMM_TABLE}: overlapping out_slot {key} at {}",
                    s.name
                ),
            ));
        }
        if let B3OperandSrc::Mr14Weight {
            kind, layer, unemb, ..
        } = s.op_b
        {
            let wk = (kind as u8, layer, unemb);
            if !weights.insert(wk) {
                return Err(refuse(
                    V4Site::Statement,
                    format!(
                        "{NAME_GEMM_TABLE}: duplicate MR14 dgrad read {:?} l{layer} at {}",
                        kind, s.name
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Resolves `(offset, log_len)` of a Nano weight matrix on `MR14`.
pub fn mr14_weight_offset(
    kind: TensorKind,
    layer: u32,
    unemb: bool,
) -> Result<(u64, u32), Refused> {
    if unemb {
        if kind != TensorKind::Embedding || layer != 0 {
            return Err(refuse(
                V4Site::Statement,
                format!("{NAME_GEMM_SPEC}: unemb requires Embedding layer 0"),
            ));
        }
        return Ok((UNEMB_OFF, kind.log_len()));
    }
    let mr = Mr14Layout::nano().map_err(|e| refuse(V4Site::Statement, e.line()))?;
    let slot = mr
        .slots
        .iter()
        .find(|s| s.kind == kind && u32::from(s.layer) == layer)
        .ok_or_else(|| {
            refuse(
                V4Site::Statement,
                format!("{NAME_GEMM_SPEC}: missing MR14 {kind:?} l{layer}"),
            )
        })?;
    Ok((slot.mr14_off, slot.log_len))
}

/// B3's host weight view is output-major. OR14 and MR14 share the
/// training tensor order, so apply the dgrad verifier's coordinate map
/// when importing FP32 masters into that host view.
pub fn nano_layer_b3_weight_words(
    spec: &B3GemmSpec,
    masters: &[u32],
) -> Result<crate::wipe::SecretVec<u32>, Refused> {
    let B3OperandSrc::Mr14Weight { unemb: false, .. } = spec.op_b else {
        return Err(refuse(V4Site::Shape, "expected a Nano layer weight"));
    };
    let (out, input) = (1usize << spec.log_k, 1usize << spec.log_n);
    if masters.len() != out * input {
        return Err(refuse(V4Site::Shape, format!("{}: weight length differs from its dgrad shape", spec.name)));
    }
    let mut words = crate::wipe::SecretVec::with_capacity(masters.len());
    for k in 0..out {
        for j in 0..input {
            let index = spec.mr14_weight_index(k, j)
                .ok_or_else(|| refuse(V4Site::Shape, "missing dgrad weight coordinate"))?;
            words.push(*masters.get(index).ok_or_else(|| refuse(V4Site::Shape, "invalid dgrad weight coordinate"))?);
        }
    }
    Ok(words)
}

/// The weight `(kind, layer)` of a Nano wgrad name (`g_embedding`, `g_wq_3`).
pub fn br14_wgrad_kind(slot: &str) -> Option<(TensorKind, u32)> {
    if slot == "g_embedding" {
        return Some((TensorKind::Embedding, 0));
    }
    let (kind, l) = slot.strip_prefix("g_")?.rsplit_once('_')?;
    let l: u32 = l.parse().ok().filter(|&l| (l as usize) < N_LAYERS)?;
    let k = match kind {
        "gate" => TensorKind::Gate,
        "up" => TensorKind::Up,
        "down" => TensorKind::Down,
        "wq" => TensorKind::Wq,
        "wo" => TensorKind::Wo,
        "wk" => TensorKind::Wk,
        "wv" => TensorKind::Wv,
        _ => return None,
    };
    Some((k, l))
}

fn br14_b3_span(name: &str, off: u64, log: u32) -> Result<(u64, u32), Refused> {
    let at = BR14_B3_BASE + off;
    if off + (1u64 << log) > BR14_B3_CELLS || at % (1u64 << log) != 0 {
        return Err(refuse(
            V4Site::Statement,
            format!("{NAME_GEMM_SPEC}: BR14 B3 {name} at {at}+2^{log} off the region [{BR14_B3_BASE}, +{BR14_B3_CELLS})"),
        ));
    }
    Ok((at, log))
}

/// Resolves `(offset, log_size)` of a Nano wgrad on `BR14`: the B3 region
/// image of its weight's `MR14` slot (`g_embedding`: the embedding slot).
pub fn br14_wgrad_offset(slot_name: &str) -> Result<(u64, u32), Refused> {
    let (kind, layer) = br14_wgrad_kind(slot_name)
        .ok_or_else(|| refuse(V4Site::Statement, format!("{NAME_GEMM_SPEC}: missing BR14 slot {slot_name}")))?;
    let (off, log) = mr14_weight_offset(kind, layer, false)?;
    br14_b3_span(slot_name, off, log)
}

/// `(offset, log_size)` of the tied embedding's scatter leg on `BR14`: the
/// B3 region image of the `MR14` unembedding slot, `[d, V]` order.
pub fn br14_b3_scatter_offset() -> Result<(u64, u32), Refused> {
    let (off, log) = mr14_weight_offset(TensorKind::Embedding, 0, true)?;
    br14_b3_span("emb.scatter", off, log)
}

// ------------------------------------------------------------ BR14 wgrad tie

/// Error prefix of the BR14 wgrad tie site.
pub const NAME_BR14_TIE: &str = "b3 br14 tie: BR14 cells off the B3 wgrad output";
/// Domain tag of the out point of 1 BR14 wgrad tie unit.
pub const BR14_TIE_POINT: Tag = Tag::new(b"tv/b3_br14_tie_point");
/// Domain tag binding the BR14 root before the tie units.
pub const BR14_TIE_ROOT: Tag = Tag::new(b"tv/b3_br14_tie_root");
/// The `57` Nano wgrad slots of `BR14` (`7` per layer and `g_embedding`).
pub const NANO_BR14_WGRADS: usize = 7 * N_LAYERS + 1;
/// One output, one round-mask, and four operand claims per Nano wgrad slot.
pub const NANO_BR14_WGRAD_CLAIMS: usize = NANO_BR14_WGRADS * 6;

/// BR14 data reserved for gradient round blocks and shared output homes.
/// The optimizer's padded gradient reads end before this span.
pub const BR14_WGRAD_MASK_BASE: u64 = 28 << 20;
pub const BR14_WGRAD_MASK_LIMIT: u64 = BR14_WGRAD_MASK_BASE + (1 << 16);
const _: () = assert!(BR14_B3_BASE + BR14_B3_CELLS <= BR14_WGRAD_MASK_BASE);
const _: () = assert!(BR14_WGRAD_MASK_LIMIT <= BR14_PAD_START);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Br14WgradMaskSlots {
    pub blocks: Vec<u64>,
    pub out_home: u64,
}

pub fn nano_br14_wgrad_mask_slots() -> Result<Vec<Br14WgradMaskSlots>, Refused> {
    let mut cursor = BR14_WGRAD_MASK_BASE;
    let rows = nano_br14_wgrad_rows()?;
    let mut slots = Vec::with_capacity(rows.len());
    for row in rows {
        let plan = row.spec.plan()?;
        let (blocks, homes, end) = pack_mask_cells(cursor, &plan.degs, 1)?;
        if end > BR14_WGRAD_MASK_LIMIT {
            return Err(refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: round masks exceed the BR14 reservation")));
        }
        slots.push(Br14WgradMaskSlots { blocks, out_home: homes[0] });
        cursor = end;
    }
    Ok(slots)
}

/// The B3 gradient whose `N` a Nano BR14 wgrad slot holds: `g_wq_3` is
/// `l3.wq`; `g_embedding` is leg A (`dU`) of `embedding`, without the scatter.
pub fn br14_wgrad_tensor(slot: &str) -> Option<String> {
    if slot == "g_embedding" {
        return Some("embedding".into());
    }
    let (kind, l) = slot.strip_prefix("g_")?.rsplit_once('_')?;
    let l: usize = l.parse().ok().filter(|&l| l < N_LAYERS)?;
    let t = match kind {
        "wq" | "wk" | "wv" | "wo" => kind,
        "gate" => "w_gate",
        "up" => "w_up",
        "down" => "w_down",
        _ => return None,
    };
    Some(format!("l{l}.{t}"))
}

/// 1 row of the Nano BR14 wgrad tie: the GEMM, its BR14 slot and B3 tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Br14WgradRow {
    pub spec: B3GemmSpec,
    pub slot: String,
    pub tensor: String,
    pub offset: u64,
    pub log_size: u32,
}

/// The `57` wgrad rows in [`nano_all_gemm_table`] order; refuses a slot
/// whose size, place or tensor disagrees with its GEMM.
pub fn nano_br14_wgrad_rows() -> Result<Vec<Br14WgradRow>, Refused> {
    let bad = |m: String| refuse(V4Site::Statement, format!("{NAME_GEMM_TABLE}: {m}"));
    let mut rows = Vec::with_capacity(NANO_BR14_WGRADS);
    for spec in nano_all_gemm_table() {
        let B3OutSlot::Br14Wgrad { name, log_size } = &spec.out_slot else {
            continue;
        };
        let (offset, ls) = br14_wgrad_offset(name)?;
        let tensor = br14_wgrad_tensor(name).ok_or_else(|| bad(format!("{name}: no B3 tensor")))?;
        let end = offset.checked_add(1u64 << ls);
        if ls != *log_size
            || spec.kind != B3GemmKind::WgradDeg4
            || spec.br14_wgrad_order().is_none()
            || offset % (1u64 << ls) != 0
            || end.is_none_or(|e| e > BR14_PAD_START)
        {
            return Err(bad(format!("{name}: BR14 slot 2^{ls} at {offset}, GEMM 2^{log_size}")));
        }
        rows.push(Br14WgradRow { slot: name.clone(), tensor, offset, log_size: ls, spec });
    }
    if rows.len() != NANO_BR14_WGRADS {
        return Err(bad(format!("{} wgrad rows, owed {NANO_BR14_WGRADS}", rows.len())));
    }
    let (scatter, scatter_log) = br14_b3_scatter_offset()?;
    let mut spans: Vec<_> = rows.iter().map(|r| (r.offset, 1u64 << r.log_size)).collect();
    spans.push((scatter, 1u64 << scatter_log));
    spans.sort_unstable();
    let mut next = BR14_B3_BASE;
    for (offset, cells) in spans {
        if offset != next {
            return Err(bad(format!("B3 gradient and scatter spans: expected cell {next}, got {offset}")));
        }
        next += cells;
    }
    if next != BR14_B3_BASE + BR14_B3_CELLS {
        return Err(bad(format!("B3 gradient and scatter spans end at {next}, outside the canonical layout")));
    }
    Ok(rows)
}

/// The BR14 cells of 1 wgrad: `from_i64(N)`, the CastIn word of `N`, in
/// the GEMM output order `N[out, in]` row-major.
pub fn br14_wgrad_cells(n: &[i64]) -> Vec<B> {
    n.iter().map(|&x| embed_i128(i128::from(x))).collect()
}

/// Maps GEMM `[out, in]` wgrad cells to `BR14` (`[in, out]` / `wq [4, d, dh]`).
pub fn br14_wgrad_cells_for_spec(spec: &B3GemmSpec, n_out_in: &[i64]) -> Result<Vec<B>, Refused> {
    spec.validate()?;
    if spec.br14_wgrad_order().is_none() || spec.log_batch != 0 {
        return Err(refuse(
            V4Site::Statement,
            format!("{NAME_GEMM_SPEC}: {}: not a BR14 wgrad spec", spec.name),
        ));
    }
    let len = 1usize << spec.out_log_size();
    if n_out_in.len() != len {
        return Err(refuse(
            V4Site::Shape,
            format!(
                "{NAME_GEMM_SHAPE}: {}: got {} wgrad cells, want {len}",
                spec.name,
                n_out_in.len()
            ),
        ));
    }
    let (m, n, ln) = (1usize << spec.log_m, 1usize << spec.log_n, spec.log_n as usize);
    let mut out = vec![B::zero(); len];
    for iv in 0..m {
        for jv in 0..n {
            out[spec.out_slot_index(0, iv, jv)] = embed_i128(i128::from(n_out_in[(iv << ln) | jv]));
        }
    }
    Ok(out)
}

/// Opened cells of 1 or more oracles as dense regions.
#[derive(Default)]
pub struct CellRegions(pub Vec<(u32, u64, Vec<B>)>);

impl CellSource for CellRegions {
    fn cell(&self, oracle: u32, idx: u64) -> B {
        for (o, base, v) in &self.0 {
            if *o == oracle && idx >= *base && idx - base < v.len() as u64 {
                return v[(idx - base) as usize];
            }
        }
        B::zero()
    }
}

/// 1 unit of the BR14 tie section: the GEMM proof of 1 wgrad row, with its
/// claimed (masked) value of `N~` at the drawn out point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Br14TieUnit {
    pub layout: B3GemmLayout,
    pub value: E,
    pub mask_home: Option<B3OutMask>,
    pub proof: B3GemmProof,
}

/// The out point of the next tie unit of `spec` (after the BR14 root).
pub fn br14_tie_point<F: FsChain>(t: &mut F, spec: &B3GemmSpec) -> Vec<E> {
    (0..spec.out_log_size()).map(|_| E::challenge(t, BR14_TIE_POINT)).collect()
}

/// The BR14 wgrad tie section: for each row, the out point from `t`, the
/// GEMM unit, then the tie (`out_lin_claim` on the opened `br14` cells).
/// The operand and mask closings of each returned unit go to the caller.
pub fn verify_br14_wgrad_section<F: FsChain, S: CellSource + ?Sized>(
    t: &mut F,
    br14_root: &[u8; 32],
    rows: &[Br14WgradRow],
    units: &[Br14TieUnit],
    br14: &S,
) -> Result<Vec<B3GemmOut>, Refused> {
    br14_section_inner(t, br14_root, rows, units, br14, false)
}

/// The paired mutant of [`verify_br14_wgrad_section`]: the tie is skipped.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_br14_wgrad_section_skip_tie<F: FsChain, S: CellSource + ?Sized>(
    t: &mut F,
    br14_root: &[u8; 32],
    rows: &[Br14WgradRow],
    units: &[Br14TieUnit],
    br14: &S,
) -> Result<Vec<B3GemmOut>, Refused> {
    br14_section_inner(t, br14_root, rows, units, br14, true)
}

fn br14_section_inner<F: FsChain, S: CellSource + ?Sized>(
    t: &mut F,
    br14_root: &[u8; 32],
    rows: &[Br14WgradRow],
    units: &[Br14TieUnit],
    br14: &S,
    skip_tie: bool,
) -> Result<Vec<B3GemmOut>, Refused> {
    let want = nano_br14_wgrad_rows()?;
    if rows != want.as_slice() || units.len() != rows.len() {
        return Err(refuse(V4Site::Statement, format!("{NAME_BR14_TIE}: {} units for the {} Nano wgrad rows", units.len(), want.len())));
    }
    t.absorb(BR14_TIE_ROOT, br14_root);
    let mut outs = Vec::with_capacity(units.len());
    let mut ties = 0usize;
    for (row, u) in rows.iter().zip(units) {
        if u.layout.out_offset != row.offset {
            return Err(refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: {}: out at {}, slot at {}", row.slot, u.layout.out_offset, row.offset)));
        }
        let point = br14_tie_point(t, &row.spec);
        let claim = B3OutClaim { point, value: u.value, mask_home: u.mask_home };
        let out = verify_b3_gemm_unit(&row.spec, &u.layout, &claim, t, &u.proof)?;
        if !skip_tie {
            let terms_ok = out.out_lin_claim.terms.iter().try_fold(E::zero(), |s, tm| eval_term(br14, tm).map(|v| s + v));
            if terms_ok != Some(out.out_lin_claim.value) {
                return Err(refuse(V4Site::Input, format!("{NAME_BR14_TIE}: {}: out_lin_claim", row.slot)));
            }
            ties += 1;
        }
        outs.push(out);
    }
    if !skip_tie && ties != NANO_BR14_WGRADS {
        return Err(refuse(V4Site::Statement, format!("{NAME_BR14_TIE}: {ties} ties checked")));
    }
    Ok(outs)
}

/// Verifies the 57-unit masked `BR14` wgrad reduction, emitting the C2'
/// `LinClaim`s. The caller must authenticate every claim against its assigned
/// producer commitment. The returned claims alone are not an opening verdict.
pub fn verify_br14_wgrad_section_c2p<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    rows: &[Br14WgradRow],
    units: &[Br14TieUnit],
) -> Result<(Vec<B3GemmOut>, Vec<LinClaim<E>>), Refused> {
    br14_section_c2p_inner(t, br14_root, rows, units, false)
}

/// BR14-owned closings from the masked GEMMs. Include these claims in the
/// existing proof-end opening of this exact BR14 root.
pub struct Br14WgradEndClaims {
    root: [u8; 32],
    claims: Vec<LinClaim<E>>,
}

impl Br14WgradEndClaims {
    pub(crate) fn into_opening(self) -> ([u8; 32], Vec<LinClaim<E>>) {
        (self.root, self.claims)
    }
}

/// The canonical Wgrad table starts at the head and then runs layers in
/// backward order. The head owns one row and each Nano layer owns seven.
pub fn nano_wgrad_scope_rows(layer: Option<u32>) -> Result<std::ops::Range<usize>, Refused> {
    match layer {
        None => Ok(0..1),
        Some(layer) if (layer as usize) < N_LAYERS => {
            let first = 1 + 7 * (N_LAYERS - 1 - layer as usize);
            Ok(first..first + 7)
        }
        Some(layer) => Err(refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: no Nano producer for layer {layer}"))),
    }
}

/// Verified GEMMs for one producer against the same BR14 commitment.
pub struct NanoBr14WgradSubset {
    root: [u8; 32],
    first_row: usize,
    outputs: Vec<B3GemmOut>,
}

impl NanoBr14WgradSubset {
    pub fn indexed_outputs(&self) -> impl Iterator<Item = (usize, &B3GemmOut)> {
        (self.first_row..).zip(&self.outputs)
    }
}

/// Verify the head (`None`) or one layer's canonical Wgrad units on a fork
/// already bound to that producer's commitments. The caller derives each
/// unit's operand layout from those producer commitments and must discharge
/// the operand claims in the matching opening.
pub fn verify_nano_br14_wgrad_subset<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    layer: Option<u32>,
    units: &[Br14TieUnit],
) -> Result<NanoBr14WgradSubset, Refused> {
    let rows = nano_br14_wgrad_rows()?;
    let masks = nano_br14_wgrad_mask_slots()?;
    let scope = nano_wgrad_scope_rows(layer)?;
    if units.len() != scope.len() || rows[scope.clone()].iter().any(|row| row.spec.layer != layer) {
        return Err(refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: producer {layer:?} owes {} canonical units", scope.len())));
    }
    for ((unit, mask), row) in units.iter().zip(&masks[scope.clone()]).zip(&rows[scope.clone()]) {
        check_br14_wgrad_masks(unit, mask, row)?;
    }
    t.absorb(BR14_TIE_ROOT, br14_root);
    let first_row = scope.start;
    let outputs = rows[scope].iter().zip(units)
        .map(|(row, unit)| verify_br14_wgrad_unit(t, row, unit)).collect::<Result<Vec<_>, _>>()?;
    Ok(NanoBr14WgradSubset { root: *br14_root, first_row, outputs })
}

/// Collect the proof-end claims in canonical order after every producer's
/// GEMMs have been verified. Each subset must be bound to the same BR14 root.
pub fn br14_wgrad_end_from_outputs(
    br14_root: &[u8; 32],
    subsets: Vec<NanoBr14WgradSubset>,
) -> Result<(Br14WgradEndClaims, Vec<B3GemmOut>), Refused> {
    let bad = |why| refuse(V4Site::Input, format!("{NAME_BR14_TIE}: {why}"));
    let mut ordered = vec![None; NANO_BR14_WGRADS];
    for subset in subsets {
        if &subset.root != br14_root {
            return Err(bad("a producer used a different BR14 commitment"));
        }
        for (index, output) in (subset.first_row..).zip(subset.outputs) {
            let slot = ordered.get_mut(index).ok_or_else(|| bad("a producer row is outside the canonical table"))?;
            if slot.replace(output).is_some() {
                return Err(bad("a producer row was verified twice"));
            }
        }
    }
    let outputs = ordered.into_iter().collect::<Option<Vec<_>>>()
        .ok_or_else(|| bad("the end opening is missing a weight-gradient producer"))?;
    #[cfg(all(test, feature = "field_k3", feature = "stmt_dev"))]
    let outputs = crate::nano_boundary_tests::expected_optimizer_inputs(outputs);
    Ok((br14_wgrad_end_claims(br14_root, &outputs)?, outputs))
}

fn check_br14_wgrad_masks(unit: &Br14TieUnit, mask: &Br14WgradMaskSlots, row: &Br14WgradRow) -> Result<(), Refused> {
    let home_ok = unit.mask_home.is_some_and(|home| {
        home.out_home_oracle == ORACLE_BR14 && home.rb_home_oracle == ORACLE_BR14
            && home.out_home_cell == mask.out_home && home.rb_home_cell == mask.out_home
    });
    if unit.layout.mask_oracle != ORACLE_BR14 || unit.layout.blocks != mask.blocks || !home_ok {
        return Err(refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: {} does not use its dedicated BR14 masks", row.slot)));
    }
    Ok(())
}

/// Derive the 114 proof-end claims and return the GEMM outputs that own the
/// other 228 claims. The head and layer openings must check the operand claims.
pub fn prepare_br14_wgrad_end<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    units: &[Br14TieUnit],
) -> Result<(Br14WgradEndClaims, Vec<B3GemmOut>), Refused> {
    let rows = nano_br14_wgrad_rows()?;
    let masks = nano_br14_wgrad_mask_slots()?;
    if units.len() != masks.len() {
        return Err(refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: incomplete wgrad section")));
    }
    for ((unit, mask), row) in units.iter().zip(&masks).zip(&rows) {
        check_br14_wgrad_masks(unit, mask, row)?;
    }
    let (outs, _) = verify_br14_wgrad_section_c2p(t, br14_root, &rows, units)?;
    Ok((br14_wgrad_end_claims(br14_root, &outs)?, outs))
}

fn br14_wgrad_end_claims(br14_root: &[u8; 32], outs: &[B3GemmOut]) -> Result<Br14WgradEndClaims, Refused> {
    let mut claims: Vec<_> = outs.iter().flat_map(|o| [o.out_lin_claim.clone(), o.sigma_claim.clone()]).collect();
    claims.sort_by_cached_key(LinClaim::encode);
    if claims.iter().flat_map(|c| &c.terms).any(|term| term.oracle != ORACLE_BR14)
        || crate::fasr_next::msc::check_forms_in(crate::fasr_next::msc::OpeningKind::End, &claims).is_none()
    {
        return Err(refuse(V4Site::Input, format!("{NAME_BR14_TIE}: claims outside the BR14 proof-end opening")));
    }
    Ok(Br14WgradEndClaims { root: *br14_root, claims })
}

/// Paired mutant of [`verify_br14_wgrad_section_c2p`]: omits `out_lin_claim`.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_br14_wgrad_section_c2p_skip_out_claims<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    rows: &[Br14WgradRow],
    units: &[Br14TieUnit],
) -> Result<(Vec<B3GemmOut>, Vec<LinClaim<E>>), Refused> {
    br14_section_c2p_inner(t, br14_root, rows, units, true)
}

fn br14_section_c2p_inner<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    rows: &[Br14WgradRow],
    units: &[Br14TieUnit],
    skip_out_claims: bool,
) -> Result<(Vec<B3GemmOut>, Vec<LinClaim<E>>), Refused> {
    let want = nano_br14_wgrad_rows()?;
    if rows != want.as_slice() || units.len() != rows.len() {
        return Err(refuse(
            V4Site::Statement,
            format!(
                "{NAME_BR14_TIE}: {} units for the {} Nano wgrad rows",
                units.len(),
                want.len()
            ),
        ));
    }
    t.absorb(BR14_TIE_ROOT, br14_root);
    let mut outs = Vec::with_capacity(units.len());
    let expected_claims = NANO_BR14_WGRAD_CLAIMS - if skip_out_claims { NANO_BR14_WGRADS } else { 0 };
    let mut claims = Vec::with_capacity(expected_claims);
    for (row, u) in rows.iter().zip(units) {
        let out = verify_br14_wgrad_unit(t, row, u)?;
        if !skip_out_claims {
            claims.push(out.out_lin_claim.clone());
        }
        claims.push(out.sigma_claim.clone());
        claims.push(out.m0_a.claim.clone());
        claims.push(out.tmul_a_claim.clone());
        claims.push(out.m0_b.claim.clone());
        let tb = out.tmul_b_claim.as_ref().ok_or_else(|| {
            refuse(V4Site::Statement, format!("{NAME_BR14_TIE}: {}: missing operand B tile claim", row.slot))
        })?;
        claims.push(tb.clone());
        outs.push(out);
    }
    if outs.len() != NANO_BR14_WGRADS || claims.len() != expected_claims {
        return Err(refuse(
            V4Site::Statement,
            format!(
                "{NAME_BR14_TIE}: {} units / {} claims, owed {NANO_BR14_WGRADS} / {expected_claims}",
                outs.len(),
                claims.len()
            ),
        ));
    }
    Ok((outs, claims))
}

fn verify_br14_wgrad_unit<F: FsChain>(t: &mut F, row: &Br14WgradRow, unit: &Br14TieUnit) -> Result<B3GemmOut, Refused> {
    if unit.layout.out_offset != row.offset {
        return Err(refuse(V4Site::Shape, format!(
            "{NAME_BR14_TIE}: {}: out at {}, slot at {}", row.slot, unit.layout.out_offset, row.offset
        )));
    }
    let end = unit.layout.out_offset.checked_add(1u64 << row.log_size);
    if end.is_none_or(|e| e > BR14_PAD_START) {
        return Err(refuse(V4Site::Shape, format!(
            "{NAME_BR14_TIE}: {}: out {}+2^{} overlaps BR14 pad {BR14_PAD_START}", row.slot, unit.layout.out_offset, row.log_size
        )));
    }
    let mask_home = unit.mask_home.ok_or_else(|| {
        refuse(V4Site::Shape, format!("{NAME_BR14_TIE}: {}: masked output required", row.slot))
    })?;
    let claim = B3OutClaim {
        point: br14_tie_point(t, &row.spec),
        value: unit.value,
        mask_home: Some(mask_home),
    };
    let out = verify_b3_gemm_unit(&row.spec, &unit.layout, &claim, t, &unit.proof)?;
    if !out.out_lin_claim.terms.iter().any(|term| {
        term.oracle == ORACLE_BR14 && term.offset == row.offset && term.log_size == row.log_size
    }) {
        return Err(refuse(V4Site::Statement, format!(
            "{NAME_BR14_TIE}: {}: out_lin_claim misses BR14 slot {} 2^{}", row.slot, row.offset, row.log_size
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::fasr_next::b1_k17::m0_of;
    use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
    use crate::fasr_next::field::embed_i128;
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::msc::{check_rows, CellSource};
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
    use crate::resident::reduce::masked_arm::{
        kappa, NAME_BOOLEAN_T, NAME_FINAL_RELATION, NAME_LEN_OFF_TABLE, NAME_ROUND_COUNT,
    };
    use crate::tv::deg5_zc::{eq_table, fold};
    use crate::tv::f8_contract::N_TRAINABLE;
    use crate::tv::SplitMix;

    struct MemOracles(BTreeMap<(u32, u64), B>);

    impl MemOracles {
        fn new() -> Self {
            MemOracles(BTreeMap::new())
        }
        fn put_slice(&mut self, oracle: u32, base: u64, vals: &[B]) {
            for (i, &v) in vals.iter().enumerate() {
                self.0.insert((oracle, base + i as u64), v);
            }
        }
    }

    impl CellSource for MemOracles {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            self.0.get(&(oracle, idx)).copied().unwrap_or(B::zero())
        }
    }

    fn chain(seed: u8) -> Blake3Chain {
        Blake3Chain::new(b"b3-gemm-ver-test", MODE_H1K3E, FIELD_GF3, &[seed; 32])
    }

    fn rand_b(rng: &mut SplitMix) -> B {
        B::from(rng.next_u64() % 0xFFFF_FFFF_0000_0001u64)
    }

    fn rand_e(rng: &mut SplitMix) -> E {
        E::from_coords(&[rand_b(rng), rand_b(rng), rand_b(rng)]).unwrap()
    }

    /// Reference CPU prover (separate from `b3_gemm_gpu`) for verifier tests.
    fn ref_prove(
        spec: &B3GemmSpec,
        layout: &B3GemmLayout,
        out_claim: &B3OutClaim,
        m0_a: &[B],
        tmul_a: &[B],
        m0_b: &[B],
        tmul_b: Option<&[B]>,
        blocks: &[Vec<B>],
        homes: &[[B; 4]],
        out_home: Option<[B; 4]>,
        t: &mut Blake3Chain,
    ) -> B3GemmProof {
        let plan = spec.plan().unwrap();
        let lk = spec.log_k as usize;
        let lm = spec.log_m as usize;
        let ln = spec.log_n as usize;
        let tl = spec.tile_log as usize;
        let lb = spec.log_batch as usize;
        let lbb = spec.log_b_batch as usize;
        let gqa_shift = lb - lbb;
        let deg4 = spec.kind.has_tmul_b();

        let (m, n, k, tt, h_cnt, hb_cnt) = (
            1usize << lm,
            1 << ln,
            1 << lk,
            1 << (lk - tl),
            1 << lb,
            1 << lbb,
        );
        let r_j = &out_claim.point[..ln];
        let r_i = &out_claim.point[ln..ln + lm];
        let r_h = &out_claim.point[ln + lm..ln + lm + lb];
        let eq_i = eq_table(r_i);
        let eq_j = eq_table(r_j);
        let eq_h = eq_table(r_h);

        let m_vals: Vec<E> = homes.iter().map(home_value).collect();
        let nes: Vec<usize> = plan
            .degs
            .iter()
            .map(|&d| block::block_shape(d).unwrap().0)
            .collect();
        let s_sum: Vec<E> = blocks
            .iter()
            .zip(&nes)
            .map(|(b, &ne)| block_value(b, ne, E::zero()) + block_value(b, ne, E::one()))
            .collect();
        let mu_t = pow2_e(plan.total_rounds - 1)
            .mul_fast(s_sum.iter().copied().fold(E::zero(), |a, x| a + x));

        let c_out = match (out_claim.mask_home, out_home) {
            (Some(om), Some(oh)) => om.kappa.mul_fast(home_value(&oh)),
            (None, None) => E::zero(),
            _ => panic!("out_home mismatch"),
        };

        t.absorb(
            B3_GEMM_STMT,
            &encode_b3_gemm_statement(spec, layout, &plan, out_claim),
        );
        absorb_ext(t, MSC_MU_T, &[mu_t]);
        let eps = E::challenge(t, MSC_EPS);

        // Precompute full hypercube tables for small test shapes.
        let n_tot = 1usize << plan.total_rounds;
        let mut a0: Vec<E> = Vec::with_capacity(n_tot);
        let mut a1: Vec<E> = Vec::with_capacity(n_tot);
        let mut a2: Vec<E> = Vec::with_capacity(n_tot);
        let mut a3: Vec<E> = if deg4 {
            Vec::with_capacity(n_tot)
        } else {
            Vec::new()
        };
        let mut w_eq: Vec<E> = Vec::with_capacity(n_tot);

        // For Deg3, pre-restrict W_field along j.
        let w_vec: Vec<E> = if deg4 {
            Vec::new()
        } else {
            (0..k)
                .map(|kv| {
                    (0..n).fold(E::zero(), |acc, jv| {
                        let idx = spec.mr14_weight_index(kv, jv).unwrap();
                        acc + eq_j[jv].mul_base(m0_b[idx])
                    })
                })
                .collect()
        };

        for x in 0..n_tot {
            let kv = x & (k - 1);
            let tv = kv >> tl;
            let iv = (x >> lk) & (m - 1);
            if deg4 {
                let jv = (x >> (lk + lm)) & (n - 1);
                let hv = x >> (lk + lm + ln);
                let hbv = hv >> gqa_shift;
                let a_row = (hv << lm) | iv;
                let b_row = (hbv << ln) | jv;
                a0.push(lift(m0_a[(a_row << lk) | kv]));
                a1.push(lift(tmul_a[(a_row << (lk - tl)) | tv]));
                a2.push(lift(m0_b[(b_row << lk) | kv]));
                a3.push(lift(tmul_b.unwrap()[(b_row << (lk - tl)) | tv]));
                w_eq.push(eq_h[hv].mul_fast(eq_i[iv]).mul_fast(eq_j[jv]));
            } else {
                let hv = x >> (lk + lm);
                let a_row = (hv << lm) | iv;
                a0.push(lift(m0_a[(a_row << lk) | kv]));
                a1.push(lift(tmul_a[(a_row << (lk - tl)) | tv]));
                a2.push(w_vec[kv]);
                w_eq.push(layout.weight_scale.mul_fast(eq_h[hv]).mul_fast(eq_i[iv]));
            }
        }
        let _ = (tt, h_cnt, hb_cnt);

        let mut rounds = Vec::with_capacity(plan.total_rounds);
        let mut mask_prefix = E::zero();
        for r in 0..plan.total_rounds {
            let d = plan.degs[r];
            let rem = plan.total_rounds - 1 - r;
            let half = 1usize << rem;
            let suf = if rem > 0 {
                pow2_e(rem - 1)
                    .mul_fast(s_sum[r + 1..].iter().copied().fold(E::zero(), |a, x| a + x))
            } else {
                E::zero()
            };
            let p2_rem = pow2_e(rem);
            let c_rnd = c_out.mul_fast(pow2_e(r + 1).inverse().unwrap());

            let eval_at = |x_val: E| -> E {
                let kap = kappa(x_val);
                let one_m = E::one() - x_val;
                let mut sum = E::zero();
                for idx in 0..half {
                    let (i0, i1) = (2 * idx, 2 * idx + 1);
                    let wv = one_m.mul_fast(w_eq[i0]) + x_val.mul_fast(w_eq[i1]);
                    let mut v0 = one_m.mul_fast(a0[i0]) + x_val.mul_fast(a0[i1]);
                    let mut v1 = one_m.mul_fast(a1[i0]) + x_val.mul_fast(a1[i1]);
                    let mut v2 = one_m.mul_fast(a2[i0]) + x_val.mul_fast(a2[i1]);
                    if plan.ts[0] == r {
                        v0 += m_vals[0].mul_fast(kap);
                    }
                    if plan.ts[1] == r {
                        v1 += m_vals[1].mul_fast(kap);
                    }
                    if plan.ts[2] == r {
                        v2 += m_vals[2].mul_fast(kap);
                    }
                    let mut prod = wv.mul_fast(v0).mul_fast(v1).mul_fast(v2);
                    if deg4 {
                        let mut v3 = one_m.mul_fast(a3[i0]) + x_val.mul_fast(a3[i1]);
                        if plan.ts[3] == r {
                            v3 += m_vals[3].mul_fast(kap);
                        }
                        prod = prod.mul_fast(v3);
                    }
                    sum += prod;
                }
                let s_r =
                    p2_rem.mul_fast(mask_prefix + block_value(&blocks[r], nes[r], x_val)) + suf;
                eps.mul_fast(sum + c_rnd) + s_r
            };

            let mut msg = Vec::with_capacity(d);
            msg.push(eval_at(E::zero()));
            for pt in 2..=d {
                msg.push(eval_at(lift(B::from(pt as u64))));
            }
            absorb_ext(t, SC_ROUND, &msg);
            let ch = E::challenge(t, SC_CH);
            rounds.push(msg);

            mask_prefix += block_value(&blocks[r], nes[r], ch);
            let kap_r = kappa(ch);
            fold(&mut w_eq, ch);
            fold(&mut a0, ch);
            fold(&mut a1, ch);
            fold(&mut a2, ch);
            if deg4 {
                fold(&mut a3, ch);
            }
            if plan.ts[0] == r {
                a0.iter_mut().for_each(|v| *v += m_vals[0].mul_fast(kap_r));
            }
            if plan.ts[1] == r {
                a1.iter_mut().for_each(|v| *v += m_vals[1].mul_fast(kap_r));
            }
            if plan.ts[2] == r {
                a2.iter_mut().for_each(|v| *v += m_vals[2].mul_fast(kap_r));
            }
            if deg4 && plan.ts[3] == r {
                a3.iter_mut().for_each(|v| *v += m_vals[3].mul_fast(kap_r));
            }
        }

        let finals = if deg4 {
            vec![a0[0], a1[0], a2[0], a3[0]]
        } else {
            vec![a0[0], a1[0], a2[0]]
        };
        absorb_ext(t, SC_FINALS, &finals);
        B3GemmProof {
            mu_t,
            rounds,
            finals,
        }
    }

    fn make_masks(
        plan: &B3GemmPlan,
        nf: usize,
        with_out: bool,
        rng: &mut SplitMix,
    ) -> (Vec<Vec<B>>, Vec<[B; 4]>, Option<[B; 4]>) {
        let blocks = plan
            .degs
            .iter()
            .map(|&d| {
                let (ne, n) = block::block_shape(d).unwrap();
                (0..n)
                    .map(|i| {
                        if i % (1 << ne) <= d {
                            rand_b(rng)
                        } else {
                            B::zero()
                        }
                    })
                    .collect()
            })
            .collect();
        let homes = (0..nf)
            .map(|_| [rand_b(rng), rand_b(rng), rand_b(rng), rand_b(rng)])
            .collect();
        let out_home = with_out.then(|| [rand_b(rng), rand_b(rng), rand_b(rng), rand_b(rng)]);
        (blocks, homes, out_home)
    }

    fn build_o2_y2(codes: &[u8], rho2: &[E]) -> Vec<B> {
        let eq = eq_table(rho2);
        let mut y2 = vec![E::zero(); 256];
        for (&c, &w) in codes.iter().zip(&eq) {
            y2[usize::from(c)] += w;
        }
        let mut cells = vec![B::zero(); 768];
        for c in 0..256 {
            let cs = y2[c].coords();
            for i in 0..3 {
                cells[i * 256 + c] = cs[i];
            }
        }
        cells
    }

    fn dense_gemm_out(
        spec: &B3GemmSpec,
        weight_scale: E,
        m0_a: &[B],
        tmul_a: &[B],
        m0_b: &[B],
        tmul_b: Option<&[B]>,
    ) -> Vec<B> {
        let (lk, lm, ln, tl, lb, lbb) = (
            spec.log_k as usize,
            spec.log_m as usize,
            spec.log_n as usize,
            spec.tile_log as usize,
            spec.log_batch as usize,
            spec.log_b_batch as usize,
        );
        let (m, n, k, h_cnt, bk, gqa) =
            (1usize << lm, 1 << ln, 1 << lk, 1 << lb, lk - tl, lb - lbb);
        let ws = weight_scale.coords()[0];
        let mut out = vec![B::zero(); 1usize << spec.out_log_size()];
        for hv in 0..h_cnt {
            let hbv = hv >> gqa;
            for iv in 0..m {
                let a_row = (hv << lm) | iv;
                for jv in 0..n {
                    let b_row = (hbv << ln) | jv;
                    let mut acc = B::zero();
                    for kv in 0..k {
                        let tv = kv >> tl;
                        let av = m0_a[(a_row << lk) | kv] * tmul_a[(a_row << bk) | tv];
                        let bv = if let Some(tb) = tmul_b {
                            m0_b[(b_row << lk) | kv] * tb[(b_row << bk) | tv]
                        } else {
                            let idx = spec.mr14_weight_index(kv, jv).unwrap();
                            m0_b[idx] * ws
                        };
                        acc += av * bv;
                    }
                    let dst = spec.out_slot_index(hv, iv, jv);
                    out[dst] = acc;
                }
            }
        }
        out
    }

    fn eval_mle(vals: &[B], pt: &[E]) -> E {
        let eq = eq_table(pt);
        eq.iter()
            .zip(vals)
            .fold(E::zero(), |a, (&w, &v)| a + w.mul_base(v))
    }

    /// Tiny Layer WgradDeg4 fixture (O2 Y2 + masked BR14) for tests.
    struct Fixture {
        spec: B3GemmSpec,
        layout: B3GemmLayout,
        out_claim: B3OutClaim,
        proof: B3GemmProof,
        oracles: MemOracles,
        codes_a: Vec<u8>,
        codes_b: Vec<u8>,
        m0_a: Vec<B>,
        tmul_a: Vec<B>,
        m0_b: Vec<B>,
        tmul_b: Option<Vec<B>>,
        blocks: Vec<Vec<B>>,
        homes: Vec<[B; 4]>,
        out_home: Option<[B; 4]>,
    }

    fn make_deg4_layer_fixture(
        seed: u64,
        masked_out: bool,
        batched: bool,
        gqa_kv1: bool,
    ) -> Fixture {
        let mut rng = SplitMix(seed);
        let (log_m, log_k, log_n, tile_log) = (2, 3, 2, 2);
        let (log_batch, log_b_batch, out_block_bits) = if batched {
            (2, if gqa_kv1 { 0 } else { 2 }, 1)
        } else {
            (0, 0, 0)
        };
        let out_log = log_batch + log_m + log_n;
        let spec = B3GemmSpec {
            name: if batched {
                "l0.gp_tiny".into()
            } else {
                "l0.g_down_tiny".into()
            },
            layer: Some(0),
            kind: if batched {
                B3GemmKind::DgradDeg4
            } else {
                B3GemmKind::WgradDeg4
            },
            log_m,
            log_k,
            log_n,
            tile_log,
            log_batch,
            log_b_batch,
            out_block_bits,
            op_a: B3OperandSrc::LayerCast {
                layer: 0,
                site: if batched { CastSite::L10 } else { CastSite::L2 },
            },
            op_b: B3OperandSrc::LayerCast {
                layer: 0,
                site: if batched {
                    CastSite::L29
                } else {
                    CastSite::L23
                },
            },
            out_slot: if batched {
                B3OutSlot::LayerNorm {
                    layer: 0,
                    site: NormSite::N7,
                    leg: 0,
                    log_size: out_log,
                }
            } else {
                B3OutSlot::Br14Wgrad {
                    name: "g_down_0".into(),
                    log_size: out_log,
                }
            },
        };
        let plan = spec.plan().unwrap();
        let (blocks, homes, out_home) = make_masks(&plan, 4, masked_out, &mut rng);

        // Place data and masks without overlap on O1, BR14, and O2.
        let out_offset = 0u64;
        let tmul_a_off = 1024u64;
        let tmul_b_off = 2048u64;
        let (rb_offs, home_offs, next) =
            pack_mask_cells(4096, &plan.degs, 4 + usize::from(masked_out)).unwrap();
        let _ = next;
        let y1_a = 0u64;
        let y1_b = 2048u64;

        let layout = B3GemmLayout {
            mask_oracle: ORACLE_LAYER_MAIN,
            blocks: rb_offs.clone(),
            out_offset,
            m0_a: B3M0Placement::LayerO2Y2 {
                y1: y1_a,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[0],
            },
            tmul_a: B3ColPlacement {
                oracle: ORACLE_LAYER_MAIN,
                offset: tmul_a_off,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[1],
            },
            m0_b: B3M0Placement::LayerO2Y2 {
                y1: y1_b,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[2],
            },
            tmul_b: Some(B3ColPlacement {
                oracle: ORACLE_LAYER_MAIN,
                offset: tmul_b_off,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[3],
            }),
            weight_scale: E::one(),
        };

        // Pick valid E4M3 codes (avoid NaN 0x7F/0xFF).
        let pick_code = |r: &mut SplitMix| -> u8 {
            loop {
                let c = (r.next_u64() & 0xFF) as u8;
                if c & 0x7F != 0x7F {
                    return c;
                }
            }
        };
        let codes_a: Vec<u8> = (0..1usize << spec.a_m0_log_size())
            .map(|_| pick_code(&mut rng))
            .collect();
        let codes_b: Vec<u8> = (0..1usize << spec.b_m0_log_size())
            .map(|_| pick_code(&mut rng))
            .collect();
        let m0_a: Vec<B> = codes_a.iter().map(|&c| embed_i128(m0_of(c))).collect();
        let m0_b: Vec<B> = codes_b.iter().map(|&c| embed_i128(m0_of(c))).collect();
        let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
            .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
            .collect();
        let tmul_b: Vec<B> = (0..1usize << spec.b_tmul_log_size().unwrap())
            .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
            .collect();

        let out_dense = dense_gemm_out(&spec, E::one(), &m0_a, &tmul_a, &m0_b, Some(&tmul_b));
        let out_point: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let raw_val = eval_mle(&out_dense, &spec.out_slot_point(&out_point));
        let (value, mask_home) = if let Some(oh) = out_home {
            let ko = rand_e(&mut rng);
            let om = if batched {
                B3OutMask::same_oracle(ORACLE_LAYER_MAIN, home_offs[4], ko)
            } else {
                B3OutMask {
                    out_home_oracle: ORACLE_BR14,
                    out_home_cell: 8192,
                    rb_home_oracle: ORACLE_LAYER_MAIN,
                    rb_home_cell: home_offs[4],
                    kappa: ko,
                }
            };
            (raw_val + ko.mul_fast(home_value(&oh)), Some(om))
        } else {
            (raw_val, None)
        };
        let out_claim = B3OutClaim {
            point: out_point,
            value,
            mask_home,
        };

        let mut ch = chain(0x41);
        let proof = ref_prove(
            &spec,
            &layout,
            &out_claim,
            &m0_a,
            &tmul_a,
            &m0_b,
            Some(&tmul_b),
            &blocks,
            &homes,
            out_home,
            &mut ch,
        );

        let mut oracles = MemOracles::new();
        oracles.put_slice(spec.out_slot.oracle(), out_offset, &out_dense);
        oracles.put_slice(ORACLE_LAYER_MAIN, tmul_a_off, &tmul_a);
        oracles.put_slice(ORACLE_LAYER_MAIN, tmul_b_off, &tmul_b);
        for (&b_off, b_cells) in rb_offs.iter().zip(&blocks) {
            oracles.put_slice(ORACLE_LAYER_MAIN, b_off, b_cells);
        }
        for i in 0..4 {
            oracles.put_slice(ORACLE_LAYER_MAIN, home_offs[i], &homes[i]);
        }
        if let (Some(om), Some(oh)) = (mask_home, out_home) {
            oracles.put_slice(om.rb_home_oracle, om.rb_home_cell, &oh);
            oracles.put_slice(om.out_home_oracle, om.out_home_cell, &oh);
        }

        Fixture {
            spec,
            layout,
            out_claim,
            proof,
            oracles,
            codes_a,
            codes_b,
            m0_a,
            tmul_a,
            m0_b,
            tmul_b: Some(tmul_b),
            blocks,
            homes,
            out_home,
        }
    }

    fn make_deg3_fixture(seed: u64, masked_out: bool, head_mode: bool) -> Fixture {
        let mut rng = SplitMix(seed);
        let (log_m, log_k, log_n, tile_log) = (2, 3, 2, 2);
        let spec = B3GemmSpec {
            name: if head_mode {
                "head.gnf_tiny".into()
            } else {
                "l0.gh_tiny".into()
            },
            layer: if head_mode { None } else { Some(0) },
            kind: B3GemmKind::DgradDeg3,
            log_m,
            log_k,
            log_n,
            tile_log,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: if head_mode {
                B3OperandSrc::HeadCast { arm: HeadArm::H2 }
            } else {
                B3OperandSrc::LayerCast {
                    layer: 0,
                    site: CastSite::L1,
                }
            },
            op_b: B3OperandSrc::Mr14Weight {
                kind: if head_mode {
                    TensorKind::Embedding
                } else {
                    TensorKind::Down
                },
                layer: 0,
                unemb: head_mode,
                k_major: true,
            },
            out_slot: if head_mode {
                B3OutSlot::HeadNorm {
                    arm: HeadArm::Hn1,
                    leg: 0,
                    log_size: 4,
                }
            } else {
                B3OutSlot::LayerNorm {
                    layer: 0,
                    site: NormSite::N1,
                    leg: 0,
                    log_size: 4,
                }
            },
        };
        let plan = spec.plan().unwrap();
        let (blocks, homes, out_home) = make_masks(&plan, 3, masked_out, &mut rng);

        let a_oracle = if head_mode {
            ORACLE_HEAD_BWD
        } else {
            ORACLE_LAYER_MAIN
        };
        let (rb_offs, home_offs, _) =
            pack_mask_cells(4096, &plan.degs, 3 + usize::from(masked_out)).unwrap();
        let weight_scale = pow2_e(14);
        let layout = B3GemmLayout {
            mask_oracle: a_oracle,
            blocks: rb_offs.clone(),
            out_offset: 0,
            m0_a: if head_mode {
                B3M0Placement::DirectCol {
                    oracle: ORACLE_HEAD_BWD,
                    offset: 512,
                    home_oracle: ORACLE_HEAD_BWD,
                    home_cell: home_offs[0],
                }
            } else {
                B3M0Placement::LayerO2Y2 {
                    y1: 0,
                    home_oracle: ORACLE_LAYER_MAIN,
                    home_cell: home_offs[0],
                }
            },
            tmul_a: B3ColPlacement {
                oracle: a_oracle,
                offset: 1024,
                home_oracle: a_oracle,
                home_cell: home_offs[1],
            },
            m0_b: B3M0Placement::DirectCol {
                oracle: ORACLE_MR14,
                offset: 0,
                home_oracle: ORACLE_BR14,
                home_cell: 8192,
            },
            tmul_b: None,
            weight_scale,
        };

        let codes_a: Vec<u8> = (0..1usize << spec.a_m0_log_size())
            .map(|_| {
                let c = (rng.next_u64() & 0x7E) as u8;
                c
            })
            .collect();
        let m0_a: Vec<B> = codes_a.iter().map(|&c| embed_i128(m0_of(c))).collect();
        let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
            .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
            .collect();
        let w_field: Vec<B> = (0..1usize << spec.b_m0_log_size())
            .map(|_| rand_b(&mut rng))
            .collect();

        let out_dense = dense_gemm_out(&spec, weight_scale, &m0_a, &tmul_a, &w_field, None);
        let out_point: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let raw_val = eval_mle(&out_dense, &out_point);
        let (value, mask_home) = if let Some(oh) = out_home {
            let ko = rand_e(&mut rng);
            let om = B3OutMask::same_oracle(a_oracle, home_offs[3], ko);
            (raw_val + ko.mul_fast(home_value(&oh)), Some(om))
        } else {
            (raw_val, None)
        };
        let out_claim = B3OutClaim {
            point: out_point,
            value,
            mask_home,
        };

        let mut ch = chain(0x41);
        let proof = ref_prove(
            &spec, &layout, &out_claim, &m0_a, &tmul_a, &w_field, None, &blocks, &homes, out_home,
            &mut ch,
        );

        let mut oracles = MemOracles::new();
        oracles.put_slice(spec.out_slot.oracle(), 0, &out_dense);
        if head_mode {
            oracles.put_slice(ORACLE_HEAD_BWD, 512, &m0_a);
        }
        oracles.put_slice(a_oracle, 1024, &tmul_a);
        oracles.put_slice(ORACLE_MR14, 0, &w_field);
        for (&b_off, b_cells) in rb_offs.iter().zip(&blocks) {
            oracles.put_slice(a_oracle, b_off, b_cells);
        }
        oracles.put_slice(a_oracle, home_offs[0], &homes[0]);
        oracles.put_slice(a_oracle, home_offs[1], &homes[1]);
        oracles.put_slice(ORACLE_BR14, 8192, &homes[2]);
        if let (Some(om), Some(oh)) = (mask_home, out_home) {
            oracles.put_slice(om.rb_home_oracle, om.rb_home_cell, &oh);
        }

        Fixture {
            spec,
            layout,
            out_claim,
            proof,
            oracles,
            codes_a,
            codes_b: Vec::new(),
            m0_a,
            tmul_a,
            m0_b: w_field,
            tmul_b: None,
            blocks,
            homes,
            out_home,
        }
    }

    fn verify_and_check_rows(fx: &mut Fixture) -> B3GemmOut {
        let mut ch = chain(0x41);
        let out =
            verify_b3_gemm_unit(&fx.spec, &fx.layout, &fx.out_claim, &mut ch, &fx.proof).unwrap();
        assert!(out.checked > 0);
        // Populate O2 Y2 tables at the consumer points rho2_A / rho2_B.
        if let B3M0Placement::LayerO2Y2 { y1, .. } = fx.layout.m0_a {
            let y2 = build_o2_y2(&fx.codes_a, &out.m0_a.rho2);
            fx.oracles.put_slice(ORACLE_LAYER_CAST_Y, y1 + 768, &y2);
        }
        if let B3M0Placement::LayerO2Y2 { y1, .. } = fx.layout.m0_b {
            let y2 = build_o2_y2(&fx.codes_b, &out.m0_b.rho2);
            fx.oracles.put_slice(ORACLE_LAYER_CAST_Y, y1 + 768, &y2);
        }
        let claims: Vec<LinClaim<E>> = out.all_claims().into_iter().cloned().collect();
        assert!(
            check_rows(&fx.oracles, &claims).is_some(),
            "all closing claims must hold on opened cells"
        );
        check_b3_gemm_closings(&fx.oracles, &out).unwrap();
        out
    }

    #[test]
    fn nano_tables_census_shapes_and_disjointness() {
        let head = nano_head_gemm_table();
        assert_eq!(head.len(), NANO_HEAD_GEMMS);
        validate_gemm_table(&head).unwrap();

        let all = nano_all_gemm_table();
        assert_eq!(all.len(), NANO_TOTAL_GEMMS);
        validate_gemm_table(&all).unwrap();

        let n_wgrad = all
            .iter()
            .filter(|s| s.kind == B3GemmKind::WgradDeg4)
            .count();
        let n_deg3 = all
            .iter()
            .filter(|s| s.kind == B3GemmKind::DgradDeg3)
            .count();
        let n_attn = all
            .iter()
            .filter(|s| s.kind == B3GemmKind::DgradDeg4)
            .count();
        assert_eq!(n_wgrad, N_TRAINABLE);
        assert_eq!(n_deg3, N_TRAINABLE);
        assert_eq!(n_attn, 4 * N_LAYERS);

        // Check all 26 CastSites, NormSites, MR14 weights, and BR14 wgrads.
        let mut seen_casts = BTreeSet::new();
        for s in nano_layer_gemm_table(0) {
            let plan = s.plan().unwrap();
            assert!(plan
                .degs
                .iter()
                .all(|&d| (B3_GEMM_DEG_MIN..=B3_GEMM_DEG_MAX).contains(&d)));
            if let B3OperandSrc::LayerCast { site, .. } = s.op_a {
                seen_casts.insert(site);
                let cs = site.nano_shape();
                assert_eq!(cs.n_c, s.tile_log, "{}: op_a n_c", s.name);
                assert_eq!(cs.bk, s.bk(), "{}: op_a bk", s.name);
                assert_eq!(cs.rbits, s.log_batch + s.log_m, "{}: op_a rbits", s.name);
            }
            if let B3OperandSrc::LayerCast { site, .. } = s.op_b {
                seen_casts.insert(site);
                let cs = site.nano_shape();
                assert_eq!(cs.n_c, s.tile_log, "{}: op_b n_c", s.name);
                assert_eq!(cs.bk, s.bk(), "{}: op_b bk", s.name);
                assert_eq!(cs.rbits, s.log_b_batch + s.log_n, "{}: op_b rbits", s.name);
            }
            if let B3OperandSrc::Mr14Weight {
                kind, layer, unemb, ..
            } = s.op_b
            {
                let (_, log_len) = mr14_weight_offset(kind, layer, unemb).unwrap();
                assert_eq!(log_len, s.b_m0_log_size(), "{}: MR14 len", s.name);
            }
            match &s.out_slot {
                B3OutSlot::Br14Wgrad { name, log_size } => {
                    let (_, sz) = br14_wgrad_offset(name).unwrap();
                    assert_eq!(sz, *log_size, "{}: BR14 len", s.name);
                }
                B3OutSlot::LayerNorm {
                    layer,
                    site,
                    leg,
                    log_size,
                } => {
                    let gs = site.nano_shape(*layer, 0).unwrap();
                    assert!((*leg as usize) < gs.legs.len(), "{}: leg index", s.name);
                    assert_eq!(gs.nb + gs.rib + gs.nj, *log_size, "{}: norm len", s.name);
                }
                B3OutSlot::HeadNorm { .. } => unreachable!(),
            }
        }
        assert_eq!(
            seen_casts.len(),
            CastSite::ALL.len(),
            "all 26 layer cast sites covered"
        );

        // Positive control: duplicate slot must be refused by name.
        let mut dup = nano_head_gemm_table();
        let mut copy = dup[0].clone();
        copy.name = "head.gnf_dup".into();
        dup.push(copy);
        let err = validate_gemm_table(&dup).unwrap_err();
        assert!(err.why.contains(NAME_GEMM_TABLE), "got: {}", err.why);
    }

    #[test]
    fn honest_deg4_wgrad_masked_and_clear_roundtrip() {
        let mut fx_m = make_deg4_layer_fixture(0x101, true, false, false);
        let out_m = verify_and_check_rows(&mut fx_m);
        assert!(out_m.tmul_b_claim.is_some());

        let mut fx_c = make_deg4_layer_fixture(0x102, false, false, false);
        verify_and_check_rows(&mut fx_c);
    }

    #[test]
    fn honest_deg4_batched_attention_gqa_and_per_head_roundtrip() {
        let mut fx_gqa = make_deg4_layer_fixture(0x201, true, true, true);
        verify_and_check_rows(&mut fx_gqa);

        let mut fx_per_head = make_deg4_layer_fixture(0x202, true, true, false);
        verify_and_check_rows(&mut fx_per_head);
    }

    #[test]
    fn honest_deg3_layer_and_head_roundtrip() {
        let mut fx_layer = make_deg3_fixture(0x301, true, false);
        let out_l = verify_and_check_rows(&mut fx_layer);
        assert!(out_l.tmul_b_claim.is_none());

        let mut fx_head = make_deg3_fixture(0x302, true, true);
        let out_h = verify_and_check_rows(&mut fx_head);
        assert!(out_h.tmul_b_claim.is_none());
    }

    #[test]
    fn forgery_out_claim_plus_one_refused() {
        // N + 1 wgrad tamper breaks sigma_claim on honest proof.
        let fx = make_deg4_layer_fixture(0x401, true, false, false);
        let mut bad_claim = fx.out_claim.clone();
        bad_claim.value += E::one();
        let mut ch = chain(0x41);
        let out =
            verify_b3_gemm_unit(&fx.spec, &fx.layout, &bad_claim, &mut ch, &fx.proof).unwrap();
        // Form (b) derives s(1) = expected - s(0), so tamper breaks sigma.
        let mut oracles = fx.oracles;
        if let B3M0Placement::LayerO2Y2 { y1, .. } = fx.layout.m0_a {
            oracles.put_slice(
                ORACLE_LAYER_CAST_Y,
                y1 + 768,
                &build_o2_y2(&fx.codes_a, &out.m0_a.rho2),
            );
        }
        if let B3M0Placement::LayerO2Y2 { y1, .. } = fx.layout.m0_b {
            oracles.put_slice(
                ORACLE_LAYER_CAST_Y,
                y1 + 768,
                &build_o2_y2(&fx.codes_b, &out.m0_b.rho2),
            );
        }
        assert!(
            check_rows(&oracles, std::slice::from_ref(&out.sigma_claim)).is_none(),
            "N + 1 wgrad tamper must fail sigma_claim opening"
        );
        let err = check_b3_gemm_closings(&oracles, &out).unwrap_err();
        assert!(
            err.why.contains(NAME_GEMM_CLOSE) && err.why.contains("sigma_claim"),
            "got: {}",
            err.why
        );
        // And re-proving with out_claim + 1 fails out_lin_claim on committed N!
        let mut ch2 = chain(0x41);
        let forged_pf = ref_prove(
            &fx.spec,
            &fx.layout,
            &bad_claim,
            &fx.m0_a,
            &fx.tmul_a,
            &fx.m0_b,
            fx.tmul_b.as_deref(),
            &fx.blocks,
            &fx.homes,
            fx.out_home,
            &mut ch2,
        );
        let mut ch3 = chain(0x41);
        let out2 =
            verify_b3_gemm_unit(&fx.spec, &fx.layout, &bad_claim, &mut ch3, &forged_pf).unwrap();
        assert!(
            check_rows(&oracles, std::slice::from_ref(&out2.out_lin_claim)).is_none(),
            "re-proved N + 1 tamper must fail out_lin_claim opening"
        );
        let err2 = check_b3_gemm_closings(&oracles, &out2).unwrap_err();
        assert!(err2.why.contains(NAME_GEMM_CLOSE), "got: {}", err2.why);
    }

    #[test]
    fn forgery_wrong_round_poly_coeff_refused() {
        let mut fx = make_deg4_layer_fixture(0x402, true, false, false);
        fx.proof.rounds[0][0] += E::one();
        let mut ch = chain(0x41);
        let out =
            verify_b3_gemm_unit(&fx.spec, &fx.layout, &fx.out_claim, &mut ch, &fx.proof).unwrap();
        assert!(
            check_rows(&fx.oracles, std::slice::from_ref(&out.sigma_claim)).is_none(),
            "tampered round poly coeff must fail sigma_claim opening"
        );
        let err = check_b3_gemm_closings(&fx.oracles, &out).unwrap_err();
        assert!(
            err.why.contains(NAME_GEMM_CLOSE) && err.why.contains("sigma_claim"),
            "got: {}",
            err.why
        );
    }

    #[test]
    fn forgery_tampered_finals_and_mask_refused() {
        // Tampered m0_A, tmul_A, m0_B, tmul_B, and mu_t break closing claims.
        for (idx, label) in [(0, "m0_A"), (1, "tmul_A"), (2, "m0_B"), (3, "tmul_B")] {
            let mut fx = make_deg4_layer_fixture(0x410 + idx as u64, true, false, false);
            fx.proof.finals[idx] += E::one();
            let mut ch = chain(0x41);
            let out = verify_b3_gemm_unit(&fx.spec, &fx.layout, &fx.out_claim, &mut ch, &fx.proof)
                .unwrap();
            if let B3M0Placement::LayerO2Y2 { y1, .. } = fx.layout.m0_a {
                fx.oracles.put_slice(
                    ORACLE_LAYER_CAST_Y,
                    y1 + 768,
                    &build_o2_y2(&fx.codes_a, &out.m0_a.rho2),
                );
            }
            if let B3M0Placement::LayerO2Y2 { y1, .. } = fx.layout.m0_b {
                fx.oracles.put_slice(
                    ORACLE_LAYER_CAST_Y,
                    y1 + 768,
                    &build_o2_y2(&fx.codes_b, &out.m0_b.rho2),
                );
            }
            let claims: Vec<LinClaim<E>> = out.all_claims().into_iter().cloned().collect();
            assert!(
                check_rows(&fx.oracles, &claims).is_none(),
                "tampered final {label} must fail closing claims"
            );
            let err = check_b3_gemm_closings(&fx.oracles, &out).unwrap_err();
            assert!(
                err.why.contains(NAME_GEMM_CLOSE),
                "{label}: got {}",
                err.why
            );
        }

        // Tampered Deg3 W_field final breaks sigma_claim and MR14 m0_b claim.
        let mut fx3 = make_deg3_fixture(0x420, true, false);
        fx3.proof.finals[2] += E::one();
        let mut ch3 = chain(0x41);
        let out3 =
            verify_b3_gemm_unit(&fx3.spec, &fx3.layout, &fx3.out_claim, &mut ch3, &fx3.proof)
                .unwrap();
        assert!(check_rows(&fx3.oracles, std::slice::from_ref(&out3.m0_b.claim)).is_none());
        assert!(check_rows(&fx3.oracles, std::slice::from_ref(&out3.sigma_claim)).is_none());
        let err3 = check_b3_gemm_closings(&fx3.oracles, &out3).unwrap_err();
        assert!(err3.why.contains(NAME_GEMM_CLOSE), "got: {}", err3.why);

        // Tampered mask scalar mu_t breaks sigma_claim.
        let mut fxm = make_deg4_layer_fixture(0x430, true, false, false);
        fxm.proof.mu_t += E::one();
        let mut chm = chain(0x41);
        let outm =
            verify_b3_gemm_unit(&fxm.spec, &fxm.layout, &fxm.out_claim, &mut chm, &fxm.proof)
                .unwrap();
        assert!(check_rows(&fxm.oracles, std::slice::from_ref(&outm.sigma_claim)).is_none());
        let errm = check_b3_gemm_closings(&fxm.oracles, &outm).unwrap_err();
        assert!(
            errm.why.contains(NAME_GEMM_CLOSE) && errm.why.contains("sigma_claim"),
            "got: {}",
            errm.why
        );

        // Tampered mask home cell breaks m0_a closing claim.
        let mut fxh = make_deg4_layer_fixture(0x431, true, false, false);
        let (ho, hc) = fxh.layout.m0_a.home();
        let cur = fxh.oracles.cell(ho, hc);
        fxh.oracles.put_slice(ho, hc, &[cur + B::one()]);
        let mut chh = chain(0x41);
        let outh =
            verify_b3_gemm_unit(&fxh.spec, &fxh.layout, &fxh.out_claim, &mut chh, &fxh.proof)
                .unwrap();
        if let B3M0Placement::LayerO2Y2 { y1, .. } = fxh.layout.m0_a {
            fxh.oracles.put_slice(
                ORACLE_LAYER_CAST_Y,
                y1 + 768,
                &build_o2_y2(&fxh.codes_a, &outh.m0_a.rho2),
            );
        }
        if let B3M0Placement::LayerO2Y2 { y1, .. } = fxh.layout.m0_b {
            fxh.oracles.put_slice(
                ORACLE_LAYER_CAST_Y,
                y1 + 768,
                &build_o2_y2(&fxh.codes_b, &outh.m0_b.rho2),
            );
        }
        assert!(check_rows(&fxh.oracles, std::slice::from_ref(&outh.m0_a.claim)).is_none());
        let errh = check_b3_gemm_closings(&fxh.oracles, &outh).unwrap_err();
        assert!(
            errh.why.contains(NAME_GEMM_CLOSE) && errh.why.contains("m0_a"),
            "got: {}",
            errh.why
        );
    }

    #[test]
    fn forgery_structural_degree_rounds_finals_and_layout_refused_by_name() {
        let fx = make_deg4_layer_fixture(0x501, true, false, false);

        // 1. Wrong round degree (extra coeff in round 0).
        let mut bad_deg = fx.proof.clone();
        bad_deg.rounds[0].push(E::zero());
        let err = verify_b3_gemm_unit(
            &fx.spec,
            &fx.layout,
            &fx.out_claim,
            &mut chain(0x41),
            &bad_deg,
        )
        .unwrap_err();
        assert_eq!(err.site, V4Site::Shape);
        assert!(err.why.contains(NAME_GEMM_ROUNDS), "got: {}", err.why);

        // 2. Wrong round count (missing last round).
        let mut bad_cnt = fx.proof.clone();
        bad_cnt.rounds.pop();
        let err = verify_b3_gemm_unit(
            &fx.spec,
            &fx.layout,
            &fx.out_claim,
            &mut chain(0x41),
            &bad_cnt,
        )
        .unwrap_err();
        assert_eq!(err.site, V4Site::Shape);
        assert!(err.why.contains(NAME_GEMM_ROUNDS), "got: {}", err.why);

        // 3. Wrong finals count.
        let mut bad_fin = fx.proof.clone();
        bad_fin.finals.pop();
        let err = verify_b3_gemm_unit(
            &fx.spec,
            &fx.layout,
            &fx.out_claim,
            &mut chain(0x41),
            &bad_fin,
        )
        .unwrap_err();
        assert_eq!(err.site, V4Site::Shape);
        assert!(err.why.contains(NAME_GEMM_SHAPE), "got: {}", err.why);

        // 4. Wrong output point arity.
        let mut bad_pt = fx.out_claim.clone();
        bad_pt.point.pop();
        let err = verify_b3_gemm_unit(&fx.spec, &fx.layout, &bad_pt, &mut chain(0x41), &fx.proof)
            .unwrap_err();
        assert_eq!(err.site, V4Site::Input);
        assert!(err.why.contains(NAME_GEMM_POINT), "got: {}", err.why);

        // 5. Zero output mask weight kappa_out = 0.
        let mut zero_k = fx.out_claim.clone();
        zero_k.mask_home.as_mut().unwrap().kappa = E::zero();
        let err = verify_b3_gemm_unit(&fx.spec, &fx.layout, &zero_k, &mut chain(0x41), &fx.proof)
            .unwrap_err();
        assert_eq!(err.site, V4Site::Input);
        assert!(err.why.contains(NAME_GEMM_OUT_MASK), "got: {}", err.why);

        // 6. Zero weight_scale on Deg3 refused.
        let fx3 = make_deg3_fixture(0x502, true, false);
        let mut bad_ws = fx3.layout.clone();
        bad_ws.weight_scale = E::zero();
        let err = verify_b3_gemm_unit(
            &fx3.spec,
            &bad_ws,
            &fx3.out_claim,
            &mut chain(0x41),
            &fx3.proof,
        )
        .unwrap_err();
        assert_eq!(err.site, V4Site::Shape);
        assert!(err.why.contains(NAME_GEMM_LAYOUT), "got: {}", err.why);

        // 7. Overlapping mask home cell refused.
        let mut bad_ov = fx.layout.clone();
        bad_ov.tmul_a.home_cell = bad_ov.m0_a.home().1;
        let err = verify_b3_gemm_unit(
            &fx.spec,
            &bad_ov,
            &fx.out_claim,
            &mut chain(0x41),
            &fx.proof,
        )
        .unwrap_err();
        assert_eq!(err.site, V4Site::Shape);
        assert!(err.why.contains(NAME_GEMM_LAYOUT), "got: {}", err.why);

        // 7b. Invalid spec dims (log_k < 2) refused by NAME_GEMM_SPEC.
        let mut bad_spec = fx.spec.clone();
        bad_spec.log_k = 1;
        let err = verify_b3_gemm_unit(
            &bad_spec,
            &fx.layout,
            &fx.out_claim,
            &mut chain(0x41),
            &fx.proof,
        )
        .unwrap_err();
        assert_eq!(err.site, V4Site::Statement);
        assert!(err.why.contains(NAME_GEMM_SPEC), "got: {}", err.why);

        // 8. Boolean raised challenge and zero eps refused by exact name.
        struct MockChain {
            inner: Blake3Chain,
            force_zero_eps: bool,
            force_bool_round: Option<usize>,
            round_idx: usize,
        }
        impl FsChain for MockChain {
            fn absorb(&mut self, tag: Tag, payload: &[u8]) {
                self.inner.absorb(tag, payload);
            }
            fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
                let mut v = self.inner.squeeze_coords(tag, k);
                if self.force_zero_eps && tag == MSC_EPS {
                    return vec![B::zero(); k as usize];
                }
                if tag == SC_CH {
                    let cur = self.round_idx;
                    self.round_idx += 1;
                    if self.force_bool_round == Some(cur) {
                        v.fill(B::zero());
                        v[0] = B::one();
                        return v;
                    }
                }
                v
            }
            fn index(&mut self, tag: Tag, n: u64) -> u64 {
                self.inner.index(tag, n)
            }
            fn digest(&self) -> [u8; 32] {
                self.inner.digest()
            }
        }
        let mut mc_eps = MockChain {
            inner: chain(0x41),
            force_zero_eps: true,
            force_bool_round: None,
            round_idx: 0,
        };
        let err = verify_b3_gemm_unit(&fx.spec, &fx.layout, &fx.out_claim, &mut mc_eps, &fx.proof)
            .unwrap_err();
        assert_eq!(err.site, V4Site::Input);
        assert!(err.why.contains(NAME_GEMM_ZERO), "got: {}", err.why);

        let plan = fx.spec.plan().unwrap();
        let mut mc_bool = MockChain {
            inner: chain(0x41),
            force_zero_eps: false,
            force_bool_round: Some(plan.ts[0]),
            round_idx: 0,
        };
        let err = verify_b3_gemm_unit(&fx.spec, &fx.layout, &fx.out_claim, &mut mc_bool, &fx.proof)
            .unwrap_err();
        assert_eq!(err.site, V4Site::Shape);
        assert!(err.why.contains(NAME_BOOLEAN_T), "got: {}", err.why);

        let _ = (NAME_FINAL_RELATION, NAME_LEN_OFF_TABLE, NAME_ROUND_COUNT);
    }

    #[test]
    fn nano_br14_wgrad_rows_cover_the_57_slots_once() {
        let rows = nano_br14_wgrad_rows().unwrap();
        assert_eq!(rows.len(), NANO_BR14_WGRADS);
        let mut spans: Vec<(u64, u64)> = rows.iter().map(|r| (r.offset, r.offset + (1u64 << r.log_size))).collect();
        spans.sort_unstable();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "BR14 wgrad slots overlap");
        assert!(spans[0].0 >= BR14_B3_BASE && spans.last().unwrap().1 <= BR14_PAD_START, "a wgrad off the B3 region");
        let (so, sl) = br14_b3_scatter_offset().unwrap();
        assert_eq!((so, sl), (BR14_B3_BASE + UNEMB_OFF, 20));
        assert!(spans.iter().all(|&(a, b)| b <= so || so + (1 << sl) <= a), "the scatter leg overlaps a wgrad");
        let cells: u64 = spans.iter().map(|&(a, b)| b - a).sum::<u64>() + (1 << sl);
        assert_eq!(cells, BR14_B3_CELLS);
        assert_eq!(
            Some((BR14_B3_BASE, BR14_B3_CELLS)),
            crate::fasr_next::c2p_verify::v4::pe_b3_region((1, 256, N_LAYERS as u32), PeOpts::M1_BWD_CHAIN)
        );
        assert_eq!(BR14_PAD_START, 33_521_664);
        assert_eq!(br14_wgrad_offset("g_gate_0").unwrap(), (BR14_B3_BASE + (1 << 21), 18));
        assert!(br14_wgrad_offset("g_attn_norm_0").is_err() && br14_wgrad_kind("g_wq_8").is_none());
        let names: BTreeSet<&str> = rows.iter().map(|r| r.tensor.as_str()).collect();
        assert_eq!(names.len(), NANO_BR14_WGRADS);
        assert_eq!(br14_wgrad_tensor("g_down_7").as_deref(), Some("l7.w_down"));
        assert_eq!(br14_wgrad_tensor("g_wo_0").as_deref(), Some("l0.wo"));
        assert_eq!(br14_wgrad_tensor("g_embedding").as_deref(), Some("embedding"));
        for bad in ["g_wq_8", "g_attn_norm_0", "x0", "g_wq_x"] {
            assert!(br14_wgrad_tensor(bad).is_none(), "{bad} maps to a wgrad");
        }
        assert_eq!(br14_wgrad_cells(&[-1, 0, 5]), vec![-B::one(), B::zero(), B::from(5u64)]);
    }

    fn slot_to_mr14_kind(slot: &str) -> (TensorKind, u32, bool) {
        if slot == "g_embedding" {
            return (TensorKind::Embedding, 0, true);
        }
        let (k, l) = slot.strip_prefix("g_").unwrap().rsplit_once('_').unwrap();
        let layer: u32 = l.parse().unwrap();
        let kind = match k {
            "wq" => TensorKind::Wq,
            "wk" => TensorKind::Wk,
            "wv" => TensorKind::Wv,
            "wo" => TensorKind::Wo,
            "gate" => TensorKind::Gate,
            "up" => TensorKind::Up,
            "down" => TensorKind::Down,
            other => panic!("unexpected wgrad slot {other}"),
        };
        (kind, layer, false)
    }

    /// Expected `opt19` / `MR14` `(in_bits, out_bits, head_grouped)` per kind.
    fn expected_opt19_shape(kind: TensorKind) -> (u32, u32, Option<u32>) {
        match kind {
            TensorKind::Embedding => (8, 12, None),
            TensorKind::Gate | TensorKind::Up => (8, 10, None),
            TensorKind::Down => (10, 8, None),
            TensorKind::Wq => (8, 8, Some(LOG_HEAD_DIM)),
            TensorKind::Wo => (8, 8, None),
            TensorKind::Wk | TensorKind::Wv => (8, 6, None),
            TensorKind::AttnNorm | TensorKind::MlpNorm | TensorKind::FinalNorm => {
                unreachable!("gains have no GEMM wgrad")
            }
        }
    }

    #[test]
    fn cross_boundary_parity_br14_mr14_and_opt19_layouts() {
        let mr = Mr14Layout::nano().unwrap();
        let chain_tab = boundary_slot_table_opts(256, N_LAYERS as u32, PeOpts::M1_BWD_CHAIN)
            .expect("M1_BWD_CHAIN table");
        assert_eq!(chain_tab.len(), 130);
        assert!(chain_tab.iter().all(|slot| {
            slot.offset + (1 << slot.log_size) <= BR14_WGRAD_MASK_BASE
                || slot.offset >= BR14_WGRAD_MASK_LIMIT
        }));
        let rows = nano_br14_wgrad_rows().unwrap();
        assert_eq!(rows.len(), NANO_BR14_WGRADS);
        let wgrad_names: BTreeSet<&str> = rows.iter().map(|r| r.slot.as_str()).collect();

        // Separate the 57 wgrad slots from all 73 non-wgrad M1_BWD_CHAIN slots.
        let non_wgrad: Vec<(String, u64, u64)> = chain_tab
            .iter()
            .filter(|s| !wgrad_names.contains(s.name.as_str()))
            .map(|s| (s.name.clone(), s.offset, s.offset + (1u64 << s.log_size)))
            .collect();
        assert_eq!(non_wgrad.len(), chain_tab.len() - NANO_BR14_WGRADS);
        for required in [
            "dlogits",
            "ce_probs",
            "rowscale_mult",
            "msc",
            "x0",
            "grad_x_1",
            "normed_final",
        ] {
            assert!(
                non_wgrad.iter().any(|(n, _, _)| n == required),
                "missing non-wgrad M1_BWD_CHAIN slot {required}"
            );
        }

        // Check every wgrad against M1_BWD_CHAIN, D37 pad, Mr14Layout, opt19.
        let all = nano_all_gemm_table();
        let mut checked = 0usize;
        for row in &rows {
            let start = row.offset;
            let end = start + (1u64 << row.log_size);
            assert!(
                end <= BR14_PAD_START,
                "{}: [{start}, {end}) past BR14 pad {BR14_PAD_START}",
                row.slot
            );
            for (other, os, oe) in &non_wgrad {
                assert!(
                    end <= *os || *oe <= start,
                    "collision: {} [{start}, {end}) vs {other} [{os}, {oe})",
                    row.slot
                );
            }

            let (kind, layer, unemb) = slot_to_mr14_kind(&row.slot);
            let (mr_off, mr_log) = mr14_weight_offset(kind, layer, unemb).unwrap();
            assert_eq!(mr_log, row.log_size, "{}: BR14 vs MR14 log_size", row.slot);
            if !unemb {
                let ms = mr
                    .slots
                    .iter()
                    .find(|s| s.kind == kind && u32::from(s.layer) == layer)
                    .unwrap();
                assert_eq!((ms.mr14_off, ms.log_len), (mr_off, row.log_size));
            }
            let (want_in, want_out, want_dh) = expected_opt19_shape(kind);
            assert_eq!(row.spec.log_n, want_in, "{}: in dim", row.slot);
            assert_eq!(row.spec.log_m, want_out, "{}: out dim", row.slot);
            let want_order = match want_dh {
                Some(dh_bits) => B3MatrixOrder::HeadGrouped { dh_bits },
                None => B3MatrixOrder::Transposed,
            };
            assert_eq!(row.spec.br14_wgrad_order(), Some(want_order), "{}", row.slot);

            // Matching DgradDeg3 spec must share the exact same MR14 order.
            let dgrad = all
                .iter()
                .find(|s| {
                    matches!(
                        s.op_b,
                        B3OperandSrc::Mr14Weight { kind: k, layer: l, unemb: u, .. }
                            if k == kind && l == layer && u == unemb
                    )
                })
                .expect("matching DgradDeg3");
            assert_eq!(dgrad.log_n, want_in, "{}: dgrad in dim", dgrad.name);
            assert_eq!(dgrad.log_k, want_out, "{}: dgrad out dim", dgrad.name);
            assert_eq!(dgrad.mr14_weight_order(), Some(want_order), "{}", dgrad.name);

            // Sample index parity: opt19 formula == out_slot_index == mr14_weight_index.
            for (iv, jv) in [(0, 0), (1, 0), (0, 1), (3, 5), (65, 17)] {
                let iv = iv & ((1usize << want_out) - 1);
                let jv = jv & ((1usize << want_in) - 1);
                let opt19_idx = match want_dh {
                    Some(dh) => {
                        let h = iv >> dh;
                        let d_lo = iv & ((1usize << dh) - 1);
                        (h << (want_in + dh)) | (jv << dh) | d_lo
                    }
                    None => (jv << want_out) | iv,
                };
                assert_eq!(row.spec.out_slot_index(0, iv, jv), opt19_idx);
                assert_eq!(dgrad.mr14_weight_index(iv, jv), Some(opt19_idx));
            }
            checked += 1;
        }
        assert_eq!(checked, NANO_BR14_WGRADS);

        // Paired negative control 1: old M1_BWD offsets collide with M1_BWD_CHAIN!
        let old_tab = boundary_slot_table_opts(256, N_LAYERS as u32, PeOpts::M1_BWD).unwrap();
        let mut old_collisions = 0usize;
        for row in &rows {
            let old = old_tab.iter().find(|s| s.name == row.slot).unwrap();
            let (os, oe) = (old.offset, old.offset + (1u64 << old.log_size));
            if non_wgrad.iter().any(|(_, ns, ne)| oe > *ns && *ne > os) {
                old_collisions += 1;
            }
        }
        assert!(
            old_collisions > 0,
            "positive control: old M1_BWD wgrad slots must collide with M1_BWD_CHAIN"
        );

        // Paired negative control 2: unpermuted [out, in] breaks out_slot_point MLE.
        let mut rng = SplitMix(0xB302_C0DE);
        let wk_spec = rows.iter().find(|r| r.slot == "g_wk_0").unwrap().spec.clone();
        let raw_i64: Vec<i64> = (0..1usize << wk_spec.out_log_size())
            .map(|i| (i as i64 * 17 + 3) % 97 - 48)
            .collect();
        let canonical = br14_wgrad_cells(&raw_i64);
        let permuted = br14_wgrad_cells_for_spec(&wk_spec, &raw_i64).unwrap();
        let pt: Vec<E> = (0..wk_spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let want_val = eval_mle(&canonical, &pt);
        let mapped_pt = wk_spec.out_slot_point(&pt);
        assert_eq!(eval_mle(&permuted, &mapped_pt), want_val);
        assert_ne!(
            eval_mle(&canonical, &mapped_pt),
            want_val,
            "positive control: unpermuted [out, in] cells must fail BR14 [in, out] MLE"
        );
    }

    #[test]
    fn honest_head_grouped_wq_wgrad_and_dgrad_roundtrip() {
        let mut rng = SplitMix(0xB307_0001);
        // Compact head-grouped WgradDeg4: log_m=7 (2 heads x 64 dh), log_k=2, log_n=2.
        let wq_wgrad = B3GemmSpec {
            name: "l0.g_wq_tiny".into(),
            layer: Some(0),
            kind: B3GemmKind::WgradDeg4,
            log_m: 7,
            log_k: 2,
            log_n: 2,
            tile_log: 2,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: B3OperandSrc::LayerCast { layer: 0, site: CastSite::L17 },
            op_b: B3OperandSrc::LayerCast { layer: 0, site: CastSite::L26 },
            out_slot: B3OutSlot::Br14Wgrad { name: "g_wq_0".into(), log_size: 9 },
        };
        assert_eq!(
            wq_wgrad.br14_wgrad_order(),
            Some(B3MatrixOrder::HeadGrouped { dh_bits: LOG_HEAD_DIM })
        );
        let plan = wq_wgrad.plan().unwrap();
        let (blocks, homes, out_home) = make_masks(&plan, 4, true, &mut rng);
        let (rb_offs, home_offs, _) = pack_mask_cells(4096, &plan.degs, 5).unwrap();
        let layout = B3GemmLayout {
            mask_oracle: ORACLE_LAYER_MAIN,
            blocks: rb_offs.clone(),
            out_offset: 0,
            m0_a: B3M0Placement::LayerO2Y2 {
                y1: 0,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[0],
            },
            tmul_a: B3ColPlacement {
                oracle: ORACLE_LAYER_MAIN,
                offset: 1024,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[1],
            },
            m0_b: B3M0Placement::LayerO2Y2 {
                y1: 2048,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[2],
            },
            tmul_b: Some(B3ColPlacement {
                oracle: ORACLE_LAYER_MAIN,
                offset: 2048,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: home_offs[3],
            }),
            weight_scale: E::one(),
        };
        let pick = |r: &mut SplitMix| loop {
            let c = (r.next_u64() & 0xFF) as u8;
            if c & 0x7F != 0x7F {
                return c;
            }
        };
        let codes_a: Vec<u8> = (0..1 << wq_wgrad.a_m0_log_size()).map(|_| pick(&mut rng)).collect();
        let codes_b: Vec<u8> = (0..1 << wq_wgrad.b_m0_log_size()).map(|_| pick(&mut rng)).collect();
        let m0_a: Vec<B> = codes_a.iter().map(|&c| embed_i128(m0_of(c))).collect();
        let m0_b: Vec<B> = codes_b.iter().map(|&c| embed_i128(m0_of(c))).collect();
        let tmul_a: Vec<B> = (0..1 << wq_wgrad.a_tmul_log_size()).map(|_| B::from(1u64 << (rng.next_u64() % 5))).collect();
        let tmul_b: Vec<B> = (0..1 << wq_wgrad.b_tmul_log_size().unwrap()).map(|_| B::from(1u64 << (rng.next_u64() % 5))).collect();
        let out_dense = dense_gemm_out(&wq_wgrad, E::one(), &m0_a, &tmul_a, &m0_b, Some(&tmul_b));
        let out_point: Vec<E> = (0..wq_wgrad.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let ko = rand_e(&mut rng);
        let om = B3OutMask {
            out_home_oracle: ORACLE_BR14,
            out_home_cell: 8192,
            rb_home_oracle: ORACLE_LAYER_MAIN,
            rb_home_cell: home_offs[4],
            kappa: ko,
        };
        let raw_val = eval_mle(&out_dense, &wq_wgrad.out_slot_point(&out_point));
        let out_claim = B3OutClaim {
            point: out_point,
            value: raw_val + ko.mul_fast(home_value(&out_home.unwrap())),
            mask_home: Some(om),
        };
        let proof = ref_prove(
            &wq_wgrad, &layout, &out_claim, &m0_a, &tmul_a, &m0_b, Some(&tmul_b), &blocks, &homes, out_home, &mut chain(0x77),
        );
        let out = verify_b3_gemm_unit(&wq_wgrad, &layout, &out_claim, &mut chain(0x77), &proof).unwrap();
        let mut oracles = MemOracles::new();
        oracles.put_slice(ORACLE_BR14, 0, &out_dense);
        oracles.put_slice(ORACLE_LAYER_MAIN, 1024, &tmul_a);
        oracles.put_slice(ORACLE_LAYER_MAIN, 2048, &tmul_b);
        for (&bo, bc) in rb_offs.iter().zip(&blocks) {
            oracles.put_slice(ORACLE_LAYER_MAIN, bo, bc);
        }
        for i in 0..4 {
            oracles.put_slice(ORACLE_LAYER_MAIN, home_offs[i], &homes[i]);
        }
        oracles.put_slice(om.rb_home_oracle, om.rb_home_cell, &out_home.unwrap());
        oracles.put_slice(om.out_home_oracle, om.out_home_cell, &out_home.unwrap());
        oracles.put_slice(ORACLE_LAYER_CAST_Y, 768, &build_o2_y2(&codes_a, &out.m0_a.rho2));
        oracles.put_slice(ORACLE_LAYER_CAST_Y, 2048 + 768, &build_o2_y2(&codes_b, &out.m0_b.rho2));
        check_b3_gemm_closings(&oracles, &out).unwrap();

        // Compact head-grouped DgradDeg3 (Wq): log_m=2, log_k=7, log_n=2, tile_log=6.
        let wq_dgrad = B3GemmSpec {
            name: "l0.gn1_q_tiny".into(),
            layer: Some(0),
            kind: B3GemmKind::DgradDeg3,
            log_m: 2,
            log_k: 7,
            log_n: 2,
            tile_log: 6,
            log_batch: 0,
            log_b_batch: 0,
            out_block_bits: 0,
            op_a: B3OperandSrc::LayerCast { layer: 0, site: CastSite::L16 },
            op_b: B3OperandSrc::Mr14Weight {
                kind: TensorKind::Wq,
                layer: 0,
                unemb: false,
                k_major: false,
            },
            out_slot: B3OutSlot::LayerNorm {
                layer: 0,
                site: NormSite::N12N14,
                leg: 0,
                log_size: 4,
            },
        };
        assert_eq!(
            wq_dgrad.mr14_weight_order(),
            Some(B3MatrixOrder::HeadGrouped { dh_bits: LOG_HEAD_DIM })
        );
        let plan3 = wq_dgrad.plan().unwrap();
        let (blocks3, homes3, out_home3) = make_masks(&plan3, 3, true, &mut rng);
        let (rb3, ho3, _) = pack_mask_cells(8192, &plan3.degs, 4).unwrap();
        let layout3 = B3GemmLayout {
            mask_oracle: ORACLE_LAYER_MAIN,
            blocks: rb3.clone(),
            out_offset: 0,
            m0_a: B3M0Placement::LayerO2Y2 {
                y1: 0,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: ho3[0],
            },
            tmul_a: B3ColPlacement {
                oracle: ORACLE_LAYER_MAIN,
                offset: 1024,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: ho3[1],
            },
            m0_b: B3M0Placement::DirectCol {
                oracle: ORACLE_MR14,
                offset: 0,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: ho3[2],
            },
            tmul_b: None,
            weight_scale: lift(B::from(1u64 << 3)),
        };
        let codes3: Vec<u8> = (0..1 << wq_dgrad.a_m0_log_size()).map(|_| pick(&mut rng)).collect();
        let m0_a3: Vec<B> = codes3.iter().map(|&c| embed_i128(m0_of(c))).collect();
        let tmul_a3: Vec<B> = (0..1 << wq_dgrad.a_tmul_log_size()).map(|_| B::from(1u64 << (rng.next_u64() % 5))).collect();
        let w_mr14: Vec<B> = (0..1 << wq_dgrad.b_m0_log_size()).map(|_| rand_b(&mut rng)).collect();
        let out3 = dense_gemm_out(&wq_dgrad, layout3.weight_scale, &m0_a3, &tmul_a3, &w_mr14, None);
        let pt3: Vec<E> = (0..wq_dgrad.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let ko3 = rand_e(&mut rng);
        let om3 = B3OutMask::same_oracle(ORACLE_LAYER_MAIN, ho3[3], ko3);
        let claim3 = B3OutClaim {
            point: pt3.clone(),
            value: eval_mle(&out3, &pt3) + ko3.mul_fast(home_value(&out_home3.unwrap())),
            mask_home: Some(om3),
        };
        let pf3 = ref_prove(
            &wq_dgrad, &layout3, &claim3, &m0_a3, &tmul_a3, &w_mr14, None, &blocks3, &homes3, out_home3, &mut chain(0x78),
        );
        let ver3 = verify_b3_gemm_unit(&wq_dgrad, &layout3, &claim3, &mut chain(0x78), &pf3).unwrap();
        let mut or3 = MemOracles::new();
        or3.put_slice(ORACLE_LAYER_MAIN, 0, &out3);
        or3.put_slice(ORACLE_LAYER_MAIN, 1024, &tmul_a3);
        or3.put_slice(ORACLE_MR14, 0, &w_mr14);
        for (&bo, bc) in rb3.iter().zip(&blocks3) {
            or3.put_slice(ORACLE_LAYER_MAIN, bo, bc);
        }
        for i in 0..3 {
            or3.put_slice(ORACLE_LAYER_MAIN, ho3[i], &homes3[i]);
        }
        or3.put_slice(ORACLE_LAYER_MAIN, ho3[3], &out_home3.unwrap());
        or3.put_slice(ORACLE_LAYER_CAST_Y, 768, &build_o2_y2(&codes3, &ver3.m0_a.rho2));
        check_b3_gemm_closings(&or3, &ver3).unwrap();

        // Positive control: writing transposed (non-head-grouped) Wq fails m0_b!
        let mut bad_w = vec![B::zero(); w_mr14.len()];
        for kv in 0..(1usize << wq_dgrad.log_k) {
            for jv in 0..(1usize << wq_dgrad.log_n) {
                bad_w[(jv << wq_dgrad.log_k) | kv] = w_mr14[wq_dgrad.mr14_weight_index(kv, jv).unwrap()];
            }
        }
        or3.put_slice(ORACLE_MR14, 0, &bad_w);
        assert!(check_b3_gemm_closings(&or3, &ver3).is_err());
    }

    /// O(total_rounds) exact prover for constant-tensor WgradDeg4 with real masks.
    #[allow(clippy::too_many_arguments)]
    fn ref_prove_const_wgrad(
        spec: &B3GemmSpec,
        layout: &B3GemmLayout,
        out_claim: &B3OutClaim,
        vals: [B; 4],
        blocks: &[Vec<B>],
        homes: &[[B; 4]],
        out_home: Option<[B; 4]>,
        t: &mut Blake3Chain,
    ) -> B3GemmProof {
        let plan = spec.plan().unwrap();
        let (lk, lm, ln) = (spec.log_k as usize, spec.log_m as usize, spec.log_n as usize);
        let r_j = &out_claim.point[..ln];
        let r_i = &out_claim.point[ln..ln + lm];
        let m_vals: Vec<E> = homes.iter().map(home_value).collect();
        let nes: Vec<usize> = plan.degs.iter().map(|&d| block::block_shape(d).unwrap().0).collect();
        let s_sum: Vec<E> = blocks
            .iter()
            .zip(&nes)
            .map(|(b, &ne)| block_value(b, ne, E::zero()) + block_value(b, ne, E::one()))
            .collect();
        let mu_t = pow2_e(plan.total_rounds - 1)
            .mul_fast(s_sum.iter().copied().fold(E::zero(), |a, x| a + x));
        let c_out = match (out_claim.mask_home, out_home) {
            (Some(om), Some(oh)) => om.kappa.mul_fast(home_value(&oh)),
            (None, None) => E::zero(),
            _ => panic!("out_home mismatch"),
        };
        t.absorb(B3_GEMM_STMT, &encode_b3_gemm_statement(spec, layout, &plan, out_claim));
        absorb_ext(t, MSC_MU_T, &[mu_t]);
        let eps = E::challenge(t, MSC_EPS);

        let mut a_cur = vals.map(lift);
        let mut w_cur = E::one();
        let mut rounds = Vec::with_capacity(plan.total_rounds);
        let mut mask_prefix = E::zero();
        let eq1 = |r_coord: E, x: E| (E::one() - r_coord) * (E::one() - x) + r_coord * x;
        for r in 0..plan.total_rounds {
            let d = plan.degs[r];
            let rem = plan.total_rounds - 1 - r;
            let suf = if rem > 0 {
                pow2_e(rem - 1).mul_fast(s_sum[r + 1..].iter().copied().fold(E::zero(), |a, x| a + x))
            } else {
                E::zero()
            };
            let p2_rem = pow2_e(rem);
            let c_rnd = c_out.mul_fast(pow2_e(r + 1).inverse().unwrap());
            let eval_at = |x_val: E| -> E {
                let kap = kappa(x_val);
                let wv = if r < lk {
                    pow2_e(lk - 1 - r)
                } else if r < lk + lm {
                    w_cur.mul_fast(eq1(r_i[r - lk], x_val))
                } else {
                    w_cur.mul_fast(eq1(r_j[r - lk - lm], x_val))
                };
                let mut prod = wv;
                for a in 0..4 {
                    let mut va = a_cur[a];
                    if plan.ts[a] == r {
                        va += m_vals[a].mul_fast(kap);
                    }
                    prod = prod.mul_fast(va);
                }
                let s_r = p2_rem.mul_fast(mask_prefix + block_value(&blocks[r], nes[r], x_val)) + suf;
                eps.mul_fast(prod + c_rnd) + s_r
            };
            let mut msg = Vec::with_capacity(d);
            msg.push(eval_at(E::zero()));
            for pt in 2..=d {
                msg.push(eval_at(lift(B::from(pt as u64))));
            }
            absorb_ext(t, SC_ROUND, &msg);
            let ch = E::challenge(t, SC_CH);
            rounds.push(msg);
            mask_prefix += block_value(&blocks[r], nes[r], ch);
            let kap_r = kappa(ch);
            if r >= lk && r < lk + lm {
                w_cur = w_cur.mul_fast(eq1(r_i[r - lk], ch));
            } else if r >= lk + lm {
                w_cur = w_cur.mul_fast(eq1(r_j[r - lk - lm], ch));
            }
            for a in 0..4 {
                if plan.ts[a] == r {
                    a_cur[a] += m_vals[a].mul_fast(kap_r);
                }
            }
        }
        let finals = a_cur.to_vec();
        absorb_ext(t, SC_FINALS, &finals);
        B3GemmProof { mu_t, rounds, finals }
    }

    struct ConstOracles {
        /// `(oracle, start, len, value)` constant regions.
        regions: Vec<(u32, u64, u64, B)>,
        /// Point overrides for mask homes, blocks, O2 Y2, and single-cell tampers.
        overrides: BTreeMap<(u32, u64), B>,
    }

    impl ConstOracles {
        fn new() -> Self {
            Self { regions: Vec::new(), overrides: BTreeMap::new() }
        }
        fn put_const(&mut self, oracle: u32, start: u64, len: u64, val: B) {
            self.regions.push((oracle, start, len, val));
        }
        fn put_slice(&mut self, oracle: u32, base: u64, vals: &[B]) {
            for (i, &v) in vals.iter().enumerate() {
                self.overrides.insert((oracle, base + i as u64), v);
            }
        }
    }

    impl CellSource for ConstOracles {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            if let Some(&v) = self.overrides.get(&(oracle, idx)) {
                return v;
            }
            for &(o, start, len, val) in &self.regions {
                if o == oracle && idx >= start && idx - start < len {
                    return val;
                }
            }
            B::zero()
        }
    }

    struct WgradFixture {
        rows: Vec<Br14WgradRow>,
        root: [u8; 32],
        units: Vec<Br14TieUnit>,
        oracles: ConstOracles,
        digests: Vec<[u8; 32]>,
    }

    fn fixture_scope_chain(layer: Option<u32>) -> Blake3Chain {
        let roots = [[0xA1; 32], [0xB2; 32], [0xC3; 32]];
        let count = if layer.is_some() { 3 } else { 2 };
        crate::tv::b3_wgrad_schedule::nano_wgrad_chain(&[0xC2; 32], layer, &roots[..count])
    }

    fn fixture_scope_index(layer: Option<u32>) -> usize {
        layer.map_or(0, |layer| layer as usize + 1)
    }

    fn br14_wgrad_fixture(scoped: bool) -> WgradFixture {
        let rows = nano_br14_wgrad_rows().unwrap();
        assert_eq!(rows.len(), NANO_BR14_WGRADS);
        let root = [0x5Au8; 32];
        let mut rng = SplitMix(0xC200_0057);
        let code_a = 0x38u8; // +1.0 in E4M3 (non-NaN, nonzero)
        let code_b = 0x40u8; // +2.0 in E4M3
        let (ma, mb) = (embed_i128(m0_of(code_a)), embed_i128(m0_of(code_b)));
        let (ta, tb) = (B::from(4u64), B::from(8u64));
        let vals = [ma, ta, mb, tb];

        let mut chains: Vec<_> = if scoped {
            std::iter::once(None).chain((0..N_LAYERS as u32).map(Some)).map(fixture_scope_chain).collect()
        } else {
            vec![chain(0xC2)]
        };
        for ch in &mut chains {
            ch.absorb(BR14_TIE_ROOT, &root);
        }
        let mut units = Vec::with_capacity(rows.len());
        let mut oracles = ConstOracles::new();
        // Shared O2 Y2 for constant code_a (y1=0) and code_b (y1=2048): y2[code]=1.
        oracles.put_slice(ORACLE_LAYER_CAST_Y, 768 + u64::from(code_a), &[B::one()]);
        oracles.put_slice(ORACLE_LAYER_CAST_Y, 2048 + 768 + u64::from(code_b), &[B::one()]);
        let mut mask_cur = 1u64 << 20;
        let end_slots = nano_br14_wgrad_mask_slots().unwrap();
        for (idx, row) in rows.iter().enumerate() {
            let plan = row.spec.plan().unwrap();
            let (blocks, homes, out_home) = make_masks(&plan, 4, true, &mut rng);
            let (_, home_offs, next) = pack_mask_cells(mask_cur, &[], 4).unwrap();
            mask_cur = next;
            let mask_oracle = if row.spec.layer.is_none() {
                ORACLE_HEAD_BWD
            } else {
                ORACLE_LAYER_MAIN
            };
            let (m0_a, m0_b) = if row.spec.layer.is_none() {
                (
                    B3M0Placement::DirectCol {
                        oracle: ORACLE_HEAD_BWD,
                        offset: 0,
                        home_oracle: mask_oracle,
                        home_cell: home_offs[0],
                    },
                    B3M0Placement::DirectCol {
                        oracle: ORACLE_HEAD_BWD,
                        offset: 1 << 21,
                        home_oracle: mask_oracle,
                        home_cell: home_offs[2],
                    },
                )
            } else {
                (
                    B3M0Placement::LayerO2Y2 {
                        y1: 0,
                        home_oracle: mask_oracle,
                        home_cell: home_offs[0],
                    },
                    B3M0Placement::LayerO2Y2 {
                        y1: 2048,
                        home_oracle: mask_oracle,
                        home_cell: home_offs[2],
                    },
                )
            };
            let layout = B3GemmLayout {
                mask_oracle: ORACLE_BR14,
                blocks: end_slots[idx].blocks.clone(),
                out_offset: row.offset,
                m0_a,
                tmul_a: B3ColPlacement {
                    oracle: mask_oracle,
                    offset: 1 << 22,
                    home_oracle: mask_oracle,
                    home_cell: home_offs[1],
                },
                m0_b,
                tmul_b: Some(B3ColPlacement {
                    oracle: mask_oracle,
                    offset: 1 << 23,
                    home_oracle: mask_oracle,
                    home_cell: home_offs[3],
                }),
                weight_scale: E::one(),
            };
            let v_n = B::from(1u64 << row.spec.log_k) * ma * ta * mb * tb;
            oracles.put_const(ORACLE_BR14, row.offset, 1u64 << row.log_size, v_n);
            if idx == 0 {
                oracles.put_const(ORACLE_HEAD_BWD, 0, 1u64 << row.spec.a_m0_log_size(), ma);
                oracles.put_const(ORACLE_HEAD_BWD, 1 << 21, 1u64 << row.spec.b_m0_log_size(), mb);
                oracles.put_const(ORACLE_HEAD_BWD, 1 << 22, 1u64 << 14, ta);
                oracles.put_const(ORACLE_HEAD_BWD, 1 << 23, 1u64 << 14, tb);
                oracles.put_const(ORACLE_LAYER_MAIN, 1 << 22, 1u64 << 14, ta);
                oracles.put_const(ORACLE_LAYER_MAIN, 1 << 23, 1u64 << 14, tb);
            }
            for (&bo, bc) in layout.blocks.iter().zip(&blocks) {
                oracles.put_slice(ORACLE_BR14, bo, bc);
            }
            for i in 0..4 {
                oracles.put_slice(mask_oracle, home_offs[i], &homes[i]);
            }
            let ko = if scoped { E::one() } else { rand_e(&mut rng) };
            let oh = out_home.unwrap();
            let om = B3OutMask::same_oracle(ORACLE_BR14, end_slots[idx].out_home, ko);
            oracles.put_slice(om.out_home_oracle, om.out_home_cell, &oh);
            let scope = if scoped { fixture_scope_index(row.spec.layer) } else { 0 };
            let ch_p = &mut chains[scope];
            let point = br14_tie_point(ch_p, &row.spec);
            let value = lift(v_n) + ko.mul_fast(home_value(&oh));
            let claim = B3OutClaim { point, value, mask_home: Some(om) };
            let proof = ref_prove_const_wgrad(
                &row.spec, &layout, &claim, vals, &blocks, &homes, out_home, ch_p,
            );
            units.push(Br14TieUnit { layout, value, mask_home: Some(om), proof });
        }

        let digests = chains.iter().map(FsChain::digest).collect();
        WgradFixture { rows, root, units, oracles, digests }
    }

    #[test]
    fn verify_nano_br14_wgrad_scopes_assemble_the_exact_end_claims() {
        let f = br14_wgrad_fixture(true);
        let mut subsets = Vec::new();
        // Assemble in producer order other than the canonical row order.
        for layer in (0..N_LAYERS as u32).map(Some).chain(std::iter::once(None)) {
            let scope = nano_wgrad_scope_rows(layer).unwrap();
            let mut ch = fixture_scope_chain(layer);
            let subset = verify_nano_br14_wgrad_subset(&mut ch, &f.root, layer, &f.units[scope.clone()]).unwrap();
            assert_eq!(ch.digest(), f.digests[fixture_scope_index(layer)]);
            assert!(subset.indexed_outputs().map(|(row, _)| row).eq(scope));
            subsets.push(subset);
        }
        let (end, outputs) = br14_wgrad_end_from_outputs(&f.root, subsets).unwrap();
        let (root, claims) = end.into_opening();
        assert_eq!(root, f.root);
        assert_eq!(outputs.len(), NANO_BR14_WGRADS);
        assert_eq!(claims.len(), 2 * NANO_BR14_WGRADS);
        assert!(claims.iter().flat_map(|c| &c.terms).all(|term| term.oracle == ORACLE_BR14));
        for (output, row) in outputs.iter().zip(&f.rows) {
            assert!(output.out_lin_claim.terms.iter().any(|term| term.offset == row.offset && term.log_size == row.log_size));
        }
        assert!(check_rows(&f.oracles, &claims).is_some());
    }

    #[test]
    fn verify_br14_wgrad_section_c2p_emits_all_claims_and_refuses_tamper() {
        let WgradFixture { rows, root, mut units, oracles, digests } = br14_wgrad_fixture(false);
        // Honest C2' verification: nonzero claims, exact BR14 offsets, all hold.
        let mut ch_v = chain(0xC2);
        let (outs, claims) = verify_br14_wgrad_section_c2p(&mut ch_v, &root, &rows, &units).unwrap();
        assert_eq!(outs.len(), NANO_BR14_WGRADS);
        assert_eq!(claims.len(), NANO_BR14_WGRAD_CLAIMS);
        assert_eq!(ch_v.digest(), digests[0]);
        let (end, operands) = prepare_br14_wgrad_end(&mut chain(0xC2), &root, &units).unwrap();
        let (end_root, end_claims) = end.into_opening();
        assert_eq!(end_root, root);
        assert_eq!(end_claims.len(), 2 * NANO_BR14_WGRADS);
        assert_eq!(operands.len() * 4, NANO_BR14_WGRAD_CLAIMS - end_claims.len());
        assert!(crate::fasr_next::msc::check_rows(&oracles, &end_claims).is_some());
        for (i, row) in rows.iter().enumerate() {
            let oc = &claims[i * 6];
            assert!(
                oc.terms.iter().any(|tm| {
                    tm.oracle == ORACLE_BR14
                        && tm.offset == row.offset
                        && tm.log_size == row.log_size
                        && tm.offset + (1u64 << tm.log_size) <= BR14_PAD_START
                }),
                "{}: out_lin_claim off ORACLE_BR14 M1_BWD_CHAIN slot",
                row.slot
            );
        }
        let saved_mask_home = units[0].mask_home.take();
        let err = verify_br14_wgrad_section_c2p(&mut chain(0xC2), &root, &rows, &units).unwrap_err();
        assert!(err.why.contains("masked output required"), "{}", err.why);
        units[0].mask_home = saved_mask_home;
        // Check all 6 claims on g_wk_0 (compact 2^14) plus all 57 sigma_claims.
        let wk_idx = rows.iter().position(|r| r.slot == "g_wk_0").unwrap();
        assert!(check_rows(&oracles, &claims[wk_idx * 6..wk_idx * 6 + 6]).is_some());
        let all_sigmas: Vec<LinClaim<E>> = outs.iter().map(|o| o.sigma_claim.clone()).collect();
        assert!(check_rows(&oracles, &all_sigmas).is_some());

        // Refusal 1: tampered Br14TieUnit out_offset refused immediately.
        let mut bad_off = units.clone();
        bad_off[wk_idx].layout.out_offset += 1u64 << rows[wk_idx].log_size;
        let err = verify_br14_wgrad_section_c2p(&mut chain(0xC2), &root, &rows, &bad_off).unwrap_err();
        assert!(err.why.contains(NAME_BR14_TIE), "got: {}", err.why);

        // Refusal 2: tampered Br14TieUnit proof round count refused immediately.
        let mut bad_rd = units.clone();
        bad_rd[wk_idx].proof.rounds.pop();
        let err = verify_br14_wgrad_section_c2p(&mut chain(0xC2), &root, &rows, &bad_rd).unwrap_err();
        assert!(err.why.contains(NAME_GEMM_ROUNDS), "got: {}", err.why);

        // Refusal 3: tampered Br14TieUnit round coeff breaks sigma_claim.
        let mut bad_val = units.clone();
        bad_val[wk_idx].proof.rounds[0][0] += E::one();
        let (_, bad_claims) = verify_br14_wgrad_section_c2p(&mut chain(0xC2), &root, &rows, &bad_val).unwrap();
        assert!(check_rows(&oracles, &bad_claims[wk_idx * 6..wk_idx * 6 + 6]).is_none());

        // Refusal 4 + paired mutant: 1-cell forged BR14 gradient caught by C2' claims,
        // missed by verify_br14_wgrad_section_c2p_skip_out_claims!
        let mut forged_oracles = oracles;
        let victim = rows[wk_idx].offset + 13;
        let cur = forged_oracles.cell(ORACLE_BR14, victim);
        forged_oracles.put_slice(ORACLE_BR14, victim, &[cur + B::one()]);
        assert!(
            check_rows(&forged_oracles, &claims[wk_idx * 6..wk_idx * 6 + 6]).is_none(),
            "forged BR14 cell must fail verify_br14_wgrad_section_c2p claims"
        );
        let (_, mut_claims) = verify_br14_wgrad_section_c2p_skip_out_claims(
            &mut chain(0xC2), &root, &rows, &units,
        )
        .unwrap();
        assert_eq!(mut_claims.len(), NANO_BR14_WGRADS * 5);
        assert!(
            check_rows(&forged_oracles, &mut_claims[wk_idx * 5..wk_idx * 5 + 5]).is_some(),
            "paired mutant skipping out_lin_claim must accept forged BR14 cell"
        );
    }
}
