//! Training verification (Lane 3): masked backward reduction primitives (MSC form D,
//! MSC form D-s, and masked port units).
//! Author: Deepak Buddha
//!
//! Private-safe from line 1:
//! - Zero reveal of residual split legs (`split_port`: home-scalar masked split).
//! - Zero reveal of `sum_sq`, `r_magnitude`, `dot`, or `t1` (`drms_port`: committed
//!   `drms_dot_i` + forward `rowscale_vec_i` in oracle 6, Term1 - Term2 cancellation).
//! - Zero reveal of softmax `dot` or `t1` (`dsoftmax_port`: per causal block,
//!   Term1 - Term2 cancellation + form-(b) dot binding).
//! - Zero reveal of `g_W(rho)` (`outer_reduce_ds`: MSC form D-s with `input_claim = 0`
//!   and oracle-6 closing term `LinTerm { oracle: 6, offset: g_W, log_size, point: rho, coef: -w }`).
//! - Zero reveal of weight finals (`matmul_reduce_bt_w`: reuses `masked_weight_ds`
//!   on oracle 5 with transposed weight axis restriction).
//! - Zero reveal of d-SiLU gather `perm` (`dsilu_port`: 3-op masked hadamard +
//!   home-scalar masked fold tying `silu_prime` and `gate` for LogUp-GKR).
//! - Single-oracle closing invariant: every closing `LinClaim<E>` has all terms in
//!   one commitment space (layer oracle 1, or `O_end` oracles 5/6).
//! - Device-first: no host fallbacks on any masked device path.

use super::*;
use ark_ff::{Field, One, Zero};
use zkml_reduction::fasr_next::field::ChallengeField;
use zkml_reduction::fasr_next::msc::{
    LinClaim, LinTerm, MscRaisedProof, ORACLE_BOUNDARY, ORACLE_MODEL,
};
use zkml_reduction::resident::attn::sound::{block_point, block_subpoint, causal_blocks};
use zkml_reduction::resident::reduce::masked_port::MaskedPort;
use zkml_reduction::skel::mask_slot::{
    bwd_space, BwdSpaceKind, MaskAudit, MaskDomain, BWD_RS_BASE_GROUP,
};
use zkml_reduction::skel::v4v::bwd_layer::LayerBwdFrames;
#[cfg(feature = "field_k3")]
use zkml_reduction::tv::m1_bwd_section::{WireMaskedUnit, WireRaisedWds};

/// An oracle-5 or oracle-6 slot coordinate `(offset, log_size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotDesc {
    pub offset: u64,
    pub log_size: u32,
}

/// An evaluation claim whose value may carry an additive mask `delta = claim.value - V(claim.point)`
/// tracked as linear terms over committed home scalars (form (b) edge propagation).
#[derive(Clone, Debug)]
pub struct MaskedClaim {
    pub claim: EvalClaim<E>,
    /// Linear terms summing to `claim.value - V(claim.point)`. Empty iff clear.
    pub mask_terms: Vec<LinTerm<E>>,
}

impl MaskedClaim {
    /// Wrap a clear (unmasked) claim.
    pub fn clear(claim: EvalClaim<E>) -> Self {
        Self { claim, mask_terms: Vec::new() }
    }

    /// Wrap a masked claim backed by one home-scalar linear term.
    pub fn masked(claim: EvalClaim<E>, term: LinTerm<E>) -> Self {
        Self { claim, mask_terms: vec![term] }
    }

    /// Multiply both the claim value and every mask term by a public field scalar `c`.
    pub fn scale(&self, c: E) -> Self {
        let mut terms = self.mask_terms.clone();
        for t in &mut terms {
            t.coef *= c;
        }
        Self {
            claim: EvalClaim { point: self.claim.point.clone(), value: self.claim.value * c },
            mask_terms: terms,
        }
    }

    /// Public power-of-two unscale `2^shift` (fp8 cast VJP / sqrt(d) scale).
    pub fn unscale_pow2(&self, shift: i32) -> Self {
        if shift == 0 {
            return self.clone();
        }
        let c = lift(crate::wide::pow2::<B>(shift));
        self.scale(c)
    }

    /// True iff this claim carries at least one additive mask term.
    pub fn is_masked(&self) -> bool {
        !self.mask_terms.is_empty()
    }
}

/// Orientation of a masked 2-operand activation matmul (`bwd_mm_port`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BwdMmOrient {
    /// `C = A * B`, `A: r x k`, `B: k x c`, `C: r x c`, `C_pt = [c || r]`.
    Normal,
    /// `C = A * B^T`, `A: r x k`, `B: c x k`, `C: r x c`, `C_pt = [c || r]`.
    TransposeRight,
    /// `C = A^T * B`, `A: k x r`, `B: k x c`, `C: r x c`, `C_pt = [c || r]`.
    TransposeLeft,
}

/// Build the `LinTerm<E>` for a committed home scalar `s = w0 + w1*X + w2*X^2`
/// stored in 4 cells `[w0, w1, w2, 0]` at `offset` (`log_size = 2`) in `oracle`,
/// scaled by `weight`. Evaluates to `weight * s`.
pub fn home_scalar_lin_term(oracle: u32, offset: u64, weight: E) -> Result<LinTerm<E>, String> {
    if <E as ChallengeField>::DEGREE != 3 {
        return Err("bwd_masked: home_scalar_lin_term requires GF(p^3) (field_k3)".into());
    }
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("bwd_masked: 1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("bwd_masked: 1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    Ok(LinTerm {
        oracle,
        offset,
        log_size: 2,
        point: vec![z1, z2],
        coef: weight * tail,
    })
}

/// Evaluate `kappa(r) = r * (1 - r)` for a raised-round atom coordinate.
#[inline]
pub fn kappa_at(r: E) -> E {
    r * (E::one() - r)
}

/// Build block terms for rounds `0..point.len()` at `block_offsets` on `oracle`.
pub fn round_block_terms(
    oracle: u32,
    point: &[E],
    degs: &[usize],
    block_offsets: &[u64],
) -> Result<Vec<LinTerm<E>>, String> {
    if point.len() != degs.len() || point.len() != block_offsets.len() {
        return Err(format!(
            "bwd_masked: round_block_terms length mismatch (pt={}, degs={}, offs={})",
            point.len(),
            degs.len(),
            block_offsets.len()
        ));
    }
    let mut terms = Vec::new();
    for j in 0..point.len() {
        let mut blk = zkml_reduction::resident::reduce::masked_port::round_block(
            point[j],
            degs[j],
            block_offsets[j],
        )?;
        for t in &mut blk {
            t.oracle = oracle;
        }
        terms.extend(blk);
    }
    Ok(terms)
}

/// Verify that all terms in `claim` belong to one C2' opening space:
/// either `O_end` (`{5, 6}`) or the layer commitment (`oracle == 1`).
fn check_claim_oracle(oracle: u32, claim: &LinClaim<E>, site: &str) -> Result<(), String> {
    let ok = if oracle == ORACLE_BOUNDARY || oracle == ORACLE_MODEL {
        claim.terms.iter().all(|t| t.oracle == ORACLE_BOUNDARY || t.oracle == ORACLE_MODEL)
    } else {
        claim.terms.iter().all(|t| t.oracle == oracle)
    };
    if !ok {
        let found: Vec<u32> = claim.terms.iter().map(|t| t.oracle).collect();
        return Err(format!(
            "bwd_masked({site}): cross-oracle LinClaim (expected space {oracle}, got {found:?})"
        ));
    }
    if claim.terms.len() < 2 {
        return Err(format!(
            "bwd_masked({site}): LinClaim has {} term(s), must be >= 2 (LinFewTerms/LinInClear)",
            claim.terms.len()
        ));
    }
    Ok(())
}

/// Add scaled terms `scale * term` into `dst`.
fn push_scaled_terms(dst: &mut Vec<LinTerm<E>>, src: &[LinTerm<E>], scale: E) {
    for t in src {
        let mut c = t.clone();
        c.coef *= scale;
        dst.push(c);
    }
}

/// Invert `2^k` in `E`.
fn inv_pow2(k: usize) -> Result<E, String> {
    E::from(1u64 << k).inverse().ok_or_else(|| format!("bwd_masked: 2^{k} not invertible"))
}

// ---------------------------------------------------------------------------
// Mask and closing-claim provider for backward port + D-s units
// ---------------------------------------------------------------------------

/// Mask grant for one masked sum-check unit (layer port or O_end D-s).
/// Round mask blocks live in `block_oracle`, while each opened atom `a` may place
/// its home scalar in `atom_oracles[a]` so cross-space handoffs (e.g. O_end D-s
/// feeding a layer batch, or a layer unit feeding O_end `rowscale_vec_i`) keep
/// every single closing `LinClaim<E>` homogeneous in one commitment space.
/// Home scalars are zeroed with volatile stores when dropped (R-SC3).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub struct BwdUnitGrant {
    pub site: &'static str,
    pub block_oracle: u32,
    pub atom_oracles: Vec<u32>,
    pub degs: Vec<usize>,
    pub effs: crate::skel::msc_route::MaskEffs,
    pub block_offsets: Vec<u64>,
    pub scalar_offsets: Vec<u64>,
    pub home_scalars: Vec<E>,
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl Drop for BwdUnitGrant {
    fn drop(&mut self) {
        for s in &mut self.home_scalars {
            unsafe { std::ptr::write_volatile(s as *mut E, E::zero()) };
        }
    }
}

/// One secret home scalar `(oracle, committed_offset, value)` for `split_port` or `dsilu_port`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub struct SplitScalarGrant {
    pub oracle: u32,
    pub offset: u64,
    pub value: E,
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl Drop for SplitScalarGrant {
    fn drop(&mut self) {
        unsafe { std::ptr::write_volatile(&mut self.value as *mut E, E::zero()) };
    }
}

/// Provider of masks, home scalars, and closing-claim sinks for masked backward units.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub trait BwdMaskSink {
    /// Allocate round masks in `block_oracle` and one home scalar per entry of `atom_oracles`.
    fn next_unit(
        &mut self,
        site: &'static str,
        block_oracle: u32,
        degs: &[usize],
        atom_oracles: &[u32],
    ) -> Result<BwdUnitGrant, String>;

    /// Allocate `count` home scalars in `oracle` (for `split_port` or `dsilu_port`).
    fn next_split_scalars(
        &mut self,
        site: &'static str,
        oracle: u32,
        count: usize,
    ) -> Result<Vec<SplitScalarGrant>, String>;

    /// Allocate one home scalar in `oracle` for a raised degree-3 backward weight-DS output
    /// (closes R-05: no clear activation final). Default delegates to `next_split_scalars`.
    fn next_wds_out_scalar(
        &mut self,
        site: &'static str,
        oracle: u32,
    ) -> Result<SplitScalarGrant, String> {
        let mut v = self.next_split_scalars(site, oracle, 1)?;
        v.pop().ok_or_else(|| format!("bwd_masked({site}): empty raised wds output scalar"))
    }

    /// Record a completed closing `LinClaim<E>` in `oracle` (`6` -> O_end, `1` -> layer).
    fn push_closing(&mut self, oracle: u32, claim: LinClaim<E>);

    /// Record an `O_end` input-mask adjustment attached to a `matmul_reduce_bt_w`
    /// oracle-5 weight-DS instance when its incoming gradient claim was masked.
    fn push_weight_ds_input_shift(&mut self, site: &'static str, terms: Vec<LinTerm<E>>);
}

/// One recorded round-block scatter descriptor for `LayerBwdChainSink`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BwdLayerBlockUnit {
    pub site: &'static str,
    pub space: u32,
    pub inst: u32,
    pub degs: Vec<u32>,
    /// Slot-relative base cell of each round (starting at `BWD_RB_BASE = 12_672` for Layer O1).
    pub slot_bases: Vec<u32>,
}

/// Stage B.2 per-layer chained backward mask & scalar sink (Phase 0 contracts 3 & 7).
///
/// Places all backward Layer `l` round blocks at `BWD_RB_BASE = 12_672` (stride `32`) in
/// `bwd_space(BwdSpaceKind::LayerBlocks(l))` (`1024 + l`) and all backward Layer `l` home
/// scalars at `BWD_RS_BASE_GROUP = 60` (`R_S_START + 4 * (60 + rel_q)`) in
/// `bwd_space(BwdSpaceKind::LayerScalars(l))` (`1536 + l`). Zero overlap with forward
/// `R_B`/`R_S` or forward spaces `0` and `1..=8`, enforced live by `MaskAudit`.
pub struct LayerBwdChainSink {
    pub layer: u32,
    pub layer_slot_base: u64,
    pub frames: LayerBwdFrames,
    pub block_space: u32,
    pub scal_space: u32,
    pub o6_ds_block_space: u32,
    pub o6_bridge_space: u32,
    pub o6_scal_space: u32,
    pub o6_block_cursor: u64,
    pub o6_scal_cursor: u64,
    pub layer_block_inst: u32,
    pub o6_ds_inst: u32,
    pub o6_bridge_inst: u32,
    pub o6_scal_q: u32,
    pub layer_block_units: Vec<BwdLayerBlockUnit>,
    pub o6_block_units: Vec<BwdLayerBlockUnit>,
    pub audit: MaskAudit,
    pub oend_lin: Vec<LinClaim<E>>,
    pub layer_lin: Vec<LinClaim<E>>,
    pub weight_ds_shifts: Vec<(&'static str, Vec<LinTerm<E>>)>,
}

impl LayerBwdChainSink {
    /// Create a chained backward sink for `layer`.
    /// `layer_slot_base` is added to slot-relative `bwd_rb_frame` / `bwd_rs_cell` offsets
    /// when emitting `LinTerm`s on Layer `layer` Oracle 1 (`0` for slot-relative tests).
    pub fn new(
        layer: u32,
        layer_slot_base: u64,
        o6_block_base: u64,
        o6_scal_base: u64,
    ) -> Result<Self, String> {
        Ok(Self {
            layer,
            layer_slot_base,
            frames: LayerBwdFrames::default(),
            block_space: bwd_space(BwdSpaceKind::LayerBlocks(layer))?,
            scal_space: bwd_space(BwdSpaceKind::LayerScalars(layer))?,
            o6_ds_block_space: bwd_space(BwdSpaceKind::DsBlocks)?,
            o6_bridge_space: bwd_space(BwdSpaceKind::Bridge)?,
            o6_scal_space: bwd_space(BwdSpaceKind::DsScalars)?,
            o6_block_cursor: o6_block_base,
            o6_scal_cursor: o6_scal_base,
            layer_block_inst: 0,
            o6_ds_inst: 0,
            o6_bridge_inst: 0,
            o6_scal_q: 0,
            layer_block_units: Vec::new(),
            o6_block_units: Vec::new(),
            audit: MaskAudit::default(),
            oend_lin: Vec::new(),
            layer_lin: Vec::new(),
            weight_ds_shifts: Vec::new(),
        })
    }

    /// Number of Layer `l` backward scalar groups drawn in `R_S` from `BWD_RS_BASE_GROUP`.
    pub fn layer_scal_count(&self) -> u32 {
        self.frames.groups() as u32
    }

    /// Allocate `degs.len()` round frames in Layer `l` Oracle 1 `R_B` from `BWD_RB_BASE`
    /// in `bwd_space(LayerBlocks(l))` (`1024 + l`). Returns `(space, inst, global_block_offsets)`.
    pub fn alloc_layer_rounds(
        &mut self,
        site: &'static str,
        degs: &[usize],
    ) -> Result<(u32, u32, Vec<u64>), String> {
        zkml_reduction::skel::msc_prove::check_degrees(degs)?;
        let inst = self.layer_block_inst;
        self.layer_block_inst =
            self.layer_block_inst.checked_add(1).ok_or("bwd_chain: layer block inst overflow")?;
        let rel_bases = self.frames.alloc_rounds(degs.len())?;
        self.audit.draw(MaskDomain::Sc, self.block_space, inst)?;
        let slot_bases: Vec<u32> = rel_bases.iter().map(|&b| b as u32).collect();
        let global_offs: Vec<u64> = rel_bases.iter().map(|&b| self.layer_slot_base + b).collect();
        self.layer_block_units.push(BwdLayerBlockUnit {
            site,
            space: self.block_space,
            inst,
            degs: degs.iter().map(|&d| d as u32).collect(),
            slot_bases,
        });
        Ok((self.block_space, inst, global_offs))
    }

    /// Allocate 1 scalar group in Layer `l` Oracle 1 `R_S` from `BWD_RS_BASE_GROUP` (`60`)
    /// in `bwd_space(LayerScalars(l))` (`1536 + l`). Returns `(space, abs_q, global_cell_offset)`.
    pub fn alloc_layer_scalar(&mut self, reads: u32) -> Result<(u32, u32, u64), String> {
        let rel_q = self.frames.groups() as u32;
        let abs_q = BWD_RS_BASE_GROUP + rel_q;
        let slot_cell = self.frames.alloc_scalar(reads)?;
        self.audit.draw(MaskDomain::Scal, self.scal_space, abs_q)?;
        Ok((self.scal_space, abs_q, self.layer_slot_base + slot_cell))
    }

    /// Allocate `degs.len()` round blocks on Oracle 6 `DsFrames` in `Bridge` (`2049`) or
    /// `DsBlocks` (`2052`), aligned per `block_cells(d)`. Returns `(space, inst, o6_offsets)`.
    pub fn alloc_o6_rounds(
        &mut self,
        site: &'static str,
        is_bridge: bool,
        degs: &[usize],
    ) -> Result<(u32, u32, Vec<u64>), String> {
        zkml_reduction::skel::msc_prove::check_degrees(degs)?;
        let (space, inst) = if is_bridge {
            let i = self.o6_bridge_inst;
            self.o6_bridge_inst =
                self.o6_bridge_inst.checked_add(1).ok_or("bwd_chain: o6 bridge inst overflow")?;
            (self.o6_bridge_space, i)
        } else {
            let i = self.o6_ds_inst;
            self.o6_ds_inst =
                self.o6_ds_inst.checked_add(1).ok_or("bwd_chain: o6 ds inst overflow")?;
            (self.o6_ds_block_space, i)
        };
        let mut offs = Vec::with_capacity(degs.len());
        for &d in degs {
            let cells = zkml_reduction::skel::msc_prove::block_cells(d)? as u64;
            let rem = self.o6_block_cursor % cells;
            if rem != 0 {
                self.o6_block_cursor += cells - rem;
            }
            offs.push(self.o6_block_cursor);
            self.o6_block_cursor += cells;
        }
        self.audit.draw(MaskDomain::Sc, space, inst)?;
        self.o6_block_units.push(BwdLayerBlockUnit {
            site,
            space,
            inst,
            degs: degs.iter().map(|&d| d as u32).collect(),
            slot_bases: offs.iter().map(|&o| o as u32).collect(),
        });
        Ok((space, inst, offs))
    }

    /// Allocate 1 scalar group on Oracle 6 `bwd_scal_region` in `DsScalars` (`2053`).
    pub fn alloc_o6_scalar(&mut self) -> Result<(u32, u32, u64), String> {
        let q = self.o6_scal_q;
        self.o6_scal_q = self.o6_scal_q.checked_add(1).ok_or("bwd_chain: o6 scal overflow")?;
        let rem = self.o6_scal_cursor % 4;
        if rem != 0 {
            self.o6_scal_cursor += 4 - rem;
        }
        let off = self.o6_scal_cursor;
        self.o6_scal_cursor += 4;
        self.audit.draw(MaskDomain::Scal, self.o6_scal_space, q)?;
        Ok((self.o6_scal_space, q, off))
    }

    /// Scatter all recorded Layer `l` backward round blocks (`BWD_RB_BASE..`) and scalar groups
    /// (`BWD_RS_BASE_GROUP..`) directly into the device `MaskSlot` from `seed` (device-first).
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    pub fn scatter_into_layer_slot(
        &self,
        seed: &crate::c2p_gpu::GpuSeed,
        slot: &crate::c2p_gpu::MaskSlot,
    ) -> Result<(), String> {
        for u in &self.layer_block_units {
            seed.msc_scatter(slot, u.space, u.inst, &u.degs, &u.slot_bases)
                .map_err(|e| format!("bwd_chain scatter {}: {e:?}", u.site))?;
        }
        let nq = self.layer_scal_count();
        if nq > 0 {
            seed.scal_scatter(slot, self.scal_space, BWD_RS_BASE_GROUP as u32, nq)
                .map_err(|e| format!("bwd_chain scal_scatter layer {}: {e:?}", self.layer))?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn draw_seed_scalar_ext(
    seed: &crate::c2p_gpu::GpuSeed,
    space: u32,
    q: u32,
) -> Result<E, String> {
    let words = crate::skel::msc_route::HostSecret::new(
        seed.scal_words(space, q, 1)
            .map_err(|e| format!("bwd_chain scal_words({space}, {q}): {e:?}"))?,
    );
    if words.len() < 3 {
        return Err(format!("bwd_chain scal_words({space}, {q}): len {} < 3", words.len()));
    }
    E::from_coords(&[B::from(words[0]), B::from(words[1]), B::from(words[2])])
        .ok_or_else(|| "bwd_chain: GF(p^3) scalar lift failed".into())
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl BwdMaskSink for LayerBwdChainSink {
    fn next_unit(
        &mut self,
        site: &'static str,
        block_oracle: u32,
        degs: &[usize],
        atom_oracles: &[u32],
    ) -> Result<BwdUnitGrant, String> {
        let seed = crate::skel::attempt::seed()?;
        let (space, inst, block_offsets) = if block_oracle == ORACLE_BOUNDARY {
            self.alloc_o6_rounds(site, site.starts_with("eval_bridge"), degs)?
        } else {
            self.alloc_layer_rounds(site, degs)?
        };
        let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
        let buf = seed
            .msc_masks_dev(space, inst, 0, nw)
            .map_err(|e| format!("bwd_chain({site}) msc_masks_dev: {e:?}"))?;
        let effs = crate::gpu_ntt::MaskEffs::Dev { buf, degs: degs.to_vec() };

        let mut scalar_offsets = Vec::with_capacity(atom_oracles.len());
        let mut home_scalars = Vec::with_capacity(atom_oracles.len());
        for &o in atom_oracles {
            let (sp, q, off) = if o == ORACLE_BOUNDARY {
                self.alloc_o6_scalar()?
            } else {
                self.alloc_layer_scalar(1)?
            };
            let val = draw_seed_scalar_ext(&seed, sp, q)?;
            scalar_offsets.push(off);
            home_scalars.push(val);
        }

        Ok(BwdUnitGrant {
            site,
            block_oracle,
            atom_oracles: atom_oracles.to_vec(),
            effs,
            degs: degs.to_vec(),
            block_offsets,
            scalar_offsets,
            home_scalars,
        })
    }

    fn next_split_scalars(
        &mut self,
        _site: &'static str,
        oracle: u32,
        count: usize,
    ) -> Result<Vec<SplitScalarGrant>, String> {
        let seed = crate::skel::attempt::seed()?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let (sp, q, off) = if oracle == ORACLE_BOUNDARY {
                self.alloc_o6_scalar()?
            } else {
                self.alloc_layer_scalar(2)?
            };
            let val = draw_seed_scalar_ext(&seed, sp, q)?;
            out.push(SplitScalarGrant { oracle, offset: off, value: val });
        }
        Ok(out)
    }

    fn next_wds_out_scalar(
        &mut self,
        _site: &'static str,
        oracle: u32,
    ) -> Result<SplitScalarGrant, String> {
        let seed = crate::skel::attempt::seed()?;
        let (sp, q, off) = if oracle == ORACLE_BOUNDARY {
            self.alloc_o6_scalar()?
        } else {
            self.alloc_layer_scalar(1)?
        };
        let value = draw_seed_scalar_ext(&seed, sp, q)?;
        Ok(SplitScalarGrant { oracle, offset: off, value })
    }

    fn push_closing(&mut self, oracle: u32, claim: LinClaim<E>) {
        if oracle == ORACLE_BOUNDARY {
            self.oend_lin.push(claim);
        } else {
            self.layer_lin.push(claim);
        }
    }

    fn push_weight_ds_input_shift(&mut self, site: &'static str, terms: Vec<LinTerm<E>>) {
        self.weight_ds_shifts.push((site, terms));
    }
}

/// Concrete mask/closing sink for one layer's backward pass, deriving masks and
/// home scalars from a caller-provided secret generator (in production,
/// `crate::skel::attempt::seed()`). Holds all emitted `O_end` and layer
/// `LinClaim<E>`s for handover to `EndProver::lin` / `v4::route::lin_claim` and
/// the layer commitment closer.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub struct LayerBwdSink<F> {
    pub layer: u32,
    pub oend_block_cursor: u64,
    pub oend_scal_cursor: u64,
    pub layer_block_cursor: u64,
    pub layer_scal_cursor: u64,
    pub unit_counter: u32,
    pub oend_lin: Vec<LinClaim<E>>,
    pub layer_lin: Vec<LinClaim<E>>,
    pub weight_ds_shifts: Vec<(&'static str, Vec<LinTerm<E>>)>,
    /// Secret-word generator `(oracle, unit_id, n_words) -> Result<Vec<u64>, String>`.
    gen_words: F,
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl<F> LayerBwdSink<F>
where
    F: FnMut(u32, u32, usize) -> Result<Vec<u64>, String>,
{
    pub fn new(
        layer: u32,
        oend_block_base: u64,
        oend_scal_base: u64,
        layer_block_base: u64,
        layer_scal_base: u64,
        gen_words: F,
    ) -> Self {
        Self {
            layer,
            oend_block_cursor: oend_block_base,
            oend_scal_cursor: oend_scal_base,
            layer_block_cursor: layer_block_base,
            layer_scal_cursor: layer_scal_base,
            unit_counter: 0,
            oend_lin: Vec::new(),
            layer_lin: Vec::new(),
            weight_ds_shifts: Vec::new(),
            gen_words,
        }
    }

    fn alloc_blocks(&mut self, oracle: u32, degs: &[usize]) -> Result<Vec<u64>, String> {
        let cursor = if oracle == ORACLE_BOUNDARY {
            &mut self.oend_block_cursor
        } else {
            &mut self.layer_block_cursor
        };
        let mut offs = Vec::with_capacity(degs.len());
        for &d in degs {
            let cells = zkml_reduction::skel::msc_prove::block_cells(d)? as u64;
            let rem = *cursor % cells;
            if rem != 0 {
                *cursor += cells - rem;
            }
            offs.push(*cursor);
            *cursor += cells;
        }
        Ok(offs)
    }

    fn alloc_one_scalar(&mut self, oracle: u32) -> u64 {
        let cursor = if oracle == ORACLE_BOUNDARY {
            &mut self.oend_scal_cursor
        } else {
            &mut self.layer_scal_cursor
        };
        let rem = *cursor % 4;
        if rem != 0 {
            *cursor += 4 - rem;
        }
        let off = *cursor;
        *cursor += 4;
        off
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
impl<F> BwdMaskSink for LayerBwdSink<F>
where
    F: FnMut(u32, u32, usize) -> Result<Vec<u64>, String>,
{
    fn next_unit(
        &mut self,
        site: &'static str,
        block_oracle: u32,
        degs: &[usize],
        atom_oracles: &[u32],
    ) -> Result<BwdUnitGrant, String> {
        zkml_reduction::skel::msc_prove::check_degrees(degs)?;
        let uid = self.unit_counter;
        self.unit_counter = self.unit_counter.checked_add(1).ok_or("bwd_masked: unit id overflow")?;
        let block_offsets = self.alloc_blocks(block_oracle, degs)?;
        let scalar_offsets: Vec<u64> = atom_oracles.iter().map(|&o| self.alloc_one_scalar(o)).collect();

        let n_atoms = atom_oracles.len();
        let mask_words_needed: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
        let total_words = mask_words_needed + 3 * n_atoms;
        let words = crate::skel::msc_route::HostSecret::new((self.gen_words)(block_oracle, uid, total_words)?);
        if words.len() != total_words {
            return Err(format!(
                "bwd_masked({site}): generator returned {} words, expected {total_words}",
                words.len()
            ));
        }

        let mut eff_rows = Vec::with_capacity(degs.len());
        let mut pos = 0usize;
        for &d in degs {
            let need = 3 * (d + 1);
            let row = zkml_reduction::skel::msc_prove::eff_from_words_d::<E>(d, &words[pos..pos + need])?;
            eff_rows.push(row);
            pos += need;
        }
        let mut home_scalars = Vec::with_capacity(n_atoms);
        for _ in 0..n_atoms {
            let tri = [words[pos], words[pos + 1], words[pos + 2]];
            home_scalars.push(zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&tri));
            pos += 3;
        }

        Ok(BwdUnitGrant {
            site,
            block_oracle,
            atom_oracles: atom_oracles.to_vec(),
            degs: degs.to_vec(),
            effs: eff_rows.into(),
            block_offsets,
            scalar_offsets,
            home_scalars,
        })
    }

    fn next_split_scalars(
        &mut self,
        site: &'static str,
        oracle: u32,
        count: usize,
    ) -> Result<Vec<SplitScalarGrant>, String> {
        let uid = self.unit_counter;
        self.unit_counter = self.unit_counter.checked_add(1).ok_or("bwd_masked: unit id overflow")?;
        let offs: Vec<u64> = (0..count).map(|_| self.alloc_one_scalar(oracle)).collect();
        let words = crate::skel::msc_route::HostSecret::new((self.gen_words)(oracle, uid, 3 * count)?);
        if words.len() != 3 * count {
            return Err(format!(
                "bwd_masked({site}): split generator returned {} words, expected {}",
                words.len(),
                3 * count
            ));
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let tri = [words[3 * i], words[3 * i + 1], words[3 * i + 2]];
            out.push(SplitScalarGrant {
                oracle,
                offset: offs[i],
                value: zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&tri),
            });
        }
        Ok(out)
    }

    fn push_closing(&mut self, oracle: u32, claim: LinClaim<E>) {
        if oracle == ORACLE_BOUNDARY || oracle == ORACLE_MODEL {
            self.oend_lin.push(claim);
        } else {
            self.layer_lin.push(claim);
        }
    }

    fn push_weight_ds_input_shift(&mut self, site: &'static str, terms: Vec<LinTerm<E>>) {
        if !terms.is_empty() {
            self.weight_ds_shifts.push((site, terms));
        }
    }
}

// ---------------------------------------------------------------------------
// Proof records (unconditional, zero secret fields, zero reveal vectors)
// ---------------------------------------------------------------------------

/// Proof record for `matmul_reduce_bt_w` (dgrad on oracle-5 weight slot).
#[derive(Clone, Debug)]
pub struct MatmulBtMaskedProof {
    pub sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof,
    pub grad_out_final: E,
    pub mu_t: E,
}

/// Proof record for `outer_reduce_ds` (wgrad, MSC form D-s on oracle-6 gradient slot).
/// `g_W(rho)` is never present anywhere in this struct.
#[derive(Clone, Debug)]
pub struct OuterDsProof {
    pub masked: MaskedPort,
    pub closing: LinClaim<E>,
}

/// Proof record for `bwd_mm_port` (masked 2-operand activation matmul).
#[derive(Clone, Debug)]
pub struct BwdMmProof {
    pub orient: BwdMmOrient,
    pub masked: MaskedPort,
}

/// Proof record for `split_port` (home-scalar masked split, zero leg reveals).
#[derive(Clone, Debug)]
pub struct SplitPortProof {
    /// Masked leg evaluations `a_i = leg_i(rho) + s_i` (one-time-pad masked).
    pub masked_legs: Vec<E>,
    /// Closing linear relation `sum_i w_i * s_i - delta_in = sum_i w_i * a_i - y_val`.
    pub closing: Option<LinClaim<E>>,
}

/// Proof record for `dmul_port` (VJP of `h = silu * up`: two 3-op masked hadamards + masked batch).
#[derive(Clone, Debug)]
pub struct DmulPortProof {
    pub grad_silu_had: MaskedPort,
    pub grad_up_had: MaskedPort,
    pub grad_h_batch: MaskedPort,
}

/// Proof record for `dsilu_port` (3-op masked hadamard + zero-`perm` masked lookup fold).
#[derive(Clone, Debug)]
pub struct DsiluPortProof {
    pub grad_gate_had: MaskedPort,
    /// Folding challenge `lambda` binding `w = gate + lambda * silu_prime` (zero `perm` reveal).
    pub lookup_lambda: E,
    /// Masked `gate(sp_point) + s_g` scalar paired with `sp_claim` for the e1ft/LogUp table check.
    pub masked_gate_at_sp: E,
    /// Masked 2-op unit re-randomizing `gate` from `sp_point` to `gate_claim.point`.
    pub lookup_fold: MaskedPort,
}

/// Proof record for `drms_port` (zero `sum_sq`, `r_magnitude`, `dot`, or `t1` reveals).
#[derive(Clone, Debug)]
pub struct DrmsPortProof {
    pub term1: MaskedPort,
    pub term2: MaskedPort,
    pub coef_had: MaskedPort,
    pub r_cube_had: MaskedPort,
    pub r_sq_had: MaskedPort,
    pub rowscale_batch: MaskedPort,
    pub dot_check: MaskedPort,
    pub grad_n_batch: MaskedPort,
    pub x_batch: MaskedPort,
    /// O_end closing claims tying `drms_dot_i` and `rowscale_vec_i` on oracle 6.
    pub oend_closings: Vec<LinClaim<E>>,
}

/// Proof record for one causal block of `dsoftmax_port`.
#[derive(Clone, Debug)]
pub struct DsoftmaxBlockProof {
    pub blk: (usize, usize, usize),
    pub term1: MaskedPort,
    pub term2: MaskedPort,
    pub dot_check: MaskedPort,
}

/// Proof record for `dsoftmax_port` (per causal block, zero `dot` or `t1` reveals).
#[derive(Clone, Debug)]
pub struct DsoftmaxPortProof {
    pub blocks: Vec<DsoftmaxBlockProof>,
    pub p_batch: MaskedPort,
    pub grad_p_batch: MaskedPort,
}

/// Device-resident causal-block slices for `dsoftmax_port` (no host extraction).
pub struct CausalBlockBwd<'a> {
    pub blk: (usize, usize, usize),
    pub p_blk: &'a DeviceResident<B>,
    pub grad_p_blk: &'a DeviceResident<B>,
    pub dot_blk: &'a DeviceResident<B>,
}

/// Device-resident auxiliary buffers for `drms_port` (committed in oracle 6, never revealed).
pub struct DrmsAuxResident<'a> {
    /// Forward committed per-row inverse RMS vector `r_vec` (`rowscale_vec_i`, len `S`).
    pub r_vec: &'a DeviceResident<B>,
    /// `r_sq[r] = r_vec[r]^2` (len `S`, device-resident).
    pub r_sq: &'a DeviceResident<B>,
    /// `r_cube[r] = r_vec[r]^3` (len `S`, device-resident).
    pub r_cube: &'a DeviceResident<B>,
    /// Committed per-row dot `drms_dot_i[r] = <grad_n[r], x[r]>` (len `S`, oracle 6).
    pub drms_dot: &'a DeviceResident<B>,
    /// `coef[r] = (r_cube[r] / N) * drms_dot[r]` (len `S`, device-resident).
    pub coef_vec: &'a DeviceResident<B>,
    /// Oracle-6 slot of `rowscale_vec_i`.
    pub rowscale_slot: SlotDesc,
    /// Oracle-6 slot of `drms_dot_i`.
    pub drms_dot_slot: SlotDesc,
}

// ---------------------------------------------------------------------------
// Internal device residency guard (zero silent host fallback)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[inline]
fn require_device_base(buf: &DeviceResident<B>, name: &str) {
    assert!(
        buf.device_handle().is_some(),
        "bwd_masked: operand `{name}` is not device-resident (no host fallback)"
    );
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn device_eval_secret(p: &mut GpuPipeline, buf: &DeviceResident<B>, point: &[E], name: &str) -> E {
    require_device_base(buf, name);
    let eq = p.eq_ext_resident(point);
    let fe = p.lift_ext_resident(buf);
    p.product_sum(&fe, &eq)
}

// ---------------------------------------------------------------------------
// 1. matmul_reduce_bt_w (dgrad, oracle-5 weight DS: reuses masked_weight_ds)
// ---------------------------------------------------------------------------

/// Masked backward input matmul (dgrad): `grad_in = grad_out * W^T` where `W`
/// lives on oracle 5 at `w_slot` (`dm x v`, row-major `[col || row]`).
///
/// Reuses [`super::masked_weight_ds`] directly with transposed weight-axis
/// restriction (`collapse_rows = true` on `W` at `r_k`), so `w_point(j) = [j || r_k]`.
/// Never opens or reveals `W(w_point)`. If `grad_in_claim` carries form-(b)
/// mask terms (e.g. from `split_port` in oracle 6), sets `input_claim` on device
/// and records the `(eps / 2^k) * mask_terms` shift on `sink`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_bt_w(
    p: &mut GpuPipeline,
    grad_out: &DeviceResident<B>,
    w: &DeviceResident<B>,
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &MaskedClaim,
    w_slot: SlotDesc,
    site: &'static str,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MatmulBtMaskedProof), String> {
    require_device_base(grad_out, "matmul_reduce_bt_w.grad_out");
    require_device_base(w, "matmul_reduce_bt_w.w");
    let (s, v, dm) = (1usize << n_s_vars, 1usize << n_v_vars, 1usize << n_w_row_vars);
    if grad_out.len() != s * v || w.len() != dm * v {
        return Err(format!("matmul_reduce_bt_w({site}): buffer shape mismatch"));
    }
    if grad_in_claim.claim.point.len() != n_w_row_vars + n_s_vars {
        return Err(format!("matmul_reduce_bt_w({site}): grad_in point arity mismatch"));
    }
    if w_slot.log_size as usize != n_v_vars + n_w_row_vars {
        return Err(format!(
            "matmul_reduce_bt_w({site}): oracle-5 slot log_size {} != {}",
            w_slot.log_size,
            n_v_vars + n_w_row_vars
        ));
    }

    let (r_k, r_i) = grad_in_claim.claim.point.split_at(n_w_row_vars);
    let f = p.restrict_dev_point(grad_out, r_i, s, v, true);
    // Transposed axis vs forward `matmul_reduce_w`: collapse W's `dm` rows by `r_k`.
    let g = p.restrict_dev_point(w, r_k, dm, v, true);
    let rk: Vec<E> = r_k.to_vec();

    if grad_in_claim.is_masked() {
        crate::gpu_ntt::set_msc_input_claim(grad_in_claim.claim.value);
    }
    // Transposed oracle-5 point orientation: `[j_point || r_k]` (row-major `dm x v`).
    let run = super::masked_weight_ds(p, &f, &g, t, w_slot.offset, w_slot.log_size, &|j_pt: &[E]| {
        j_pt.iter().chain(&rk).copied().collect()
    });
    debug_assert_eq!(
        run.mu, grad_in_claim.claim.value,
        "matmul_reduce_bt_w({site}): must discharge incoming grad_in claim"
    );

    if grad_in_claim.is_masked() {
        let scale = run.eps * inv_pow2(n_v_vars)?;
        let mut shifted = Vec::with_capacity(grad_in_claim.mask_terms.len());
        push_scaled_terms(&mut shifted, &grad_in_claim.mask_terms, scale);
        sink.push_weight_ds_input_shift(site, shifted);
    }

    let go_point: Vec<E> = run.point.iter().chain(r_i).copied().collect();
    let proof = MatmulBtMaskedProof {
        sumcheck: run.proof,
        grad_out_final: run.f_final,
        mu_t: run.mu_t,
    };
    Ok((MaskedClaim::clear(EvalClaim { point: go_point, value: run.f_final }), proof))
}

// ---------------------------------------------------------------------------
// 2. outer_reduce_ds (wgrad, MSC form D-s on oracle-6 gradient slot)
// ---------------------------------------------------------------------------

/// Core prover math for MSC form D-s weight-gradient reduction `g_W = 2^{-s} * (A^T * G)`.
///
/// Never reveals `v = g_W(rho)`. Runs masked 2-operand sum-check over `n_s_vars`
/// tokens with public input claim `0` (`set_msc_input_claim(0)`) and 2 device atoms
/// (`f` at `t = n_s - 1`, `g` at `t = n_s - 2`), opening both masked activation
/// finals `A_f`, `A_g`. Emits the canonical oracle-6 closing `LinClaim<E>`:
///
/// ```text
///   sum_j s_j(r_j) - (eps * w_scale / 2^{n_s}) * g_W(rho) = v - eps * (A_f * A_g)
/// ```
///
/// The 2 output atoms' home scalars live in `grant.atom_oracles[0..2]` (the layer
/// oracle `1`), keeping the D-s closing purely on oracle 6 and downstream layer
/// batches purely on oracle 1.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn outer_reduce_ds_with(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    g: &DeviceResident<B>,
    n_s_vars: usize,
    n_a_col_vars: usize,
    n_g_col_vars: usize,
    rho: &[E],
    scale_pow2: i32,
    gw_slot: SlotDesc,
    grant: &mut BwdUnitGrant,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, OuterDsProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(a, "outer_reduce_ds.a");
    require_device_base(g, "outer_reduce_ds.g");
    let (s, dm, dv) = (1usize << n_s_vars, 1usize << n_a_col_vars, 1usize << n_g_col_vars);
    if a.len() != s * dm || g.len() != s * dv {
        return Err(format!("outer_reduce_ds({}): buffer shape mismatch", grant.site));
    }
    if rho.len() != n_g_col_vars + n_a_col_vars {
        return Err(format!("outer_reduce_ds({}): rho arity mismatch", grant.site));
    }
    if gw_slot.log_size as usize != n_g_col_vars + n_a_col_vars {
        return Err(format!("outer_reduce_ds({}): oracle-6 slot log_size mismatch", grant.site));
    }
    let want_degs = matmul_masked_degs(n_s_vars)?;
    if grant.degs != want_degs || grant.home_scalars.len() != 2 || grant.atom_oracles.len() != 2 {
        return Err(format!("outer_reduce_ds({}): bad grant degrees or atom count", grant.site));
    }

    let (r_j, r_k) = rho.split_at(n_g_col_vars);
    let f_dev = p.restrict_dev_point(a, r_k, s, dm, false);
    let g_dev = p.restrict_dev_point(g, r_j, s, dv, false);

    // Form D-s: input claim is public 0 so g_W(rho) never enters the transcript.
    crate::gpu_ntt::set_msc_input_claim(E::zero());
    crate::gpu_ntt::set_msc_atoms_at(
        "outer_ds",
        vec![
            crate::gpu_ntt::MscAtom { t: (n_s_vars - 1) as u32, op: 0, m: grant.home_scalars[0] },
            crate::gpu_ntt::MscAtom { t: (n_s_vars - 2) as u32, op: 1, m: grant.home_scalars[1] },
        ],
    );
    let effs = std::mem::take(&mut grant.effs);
    let run = p
        .sumcheck_resident_masked_open_d(&f_dev, &g_dev, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let (fa, fb) = match (run.f_final, run.b_final) {
        (va, Some(vb)) => (va, vb),
        _ => return Err(format!("outer_reduce_ds({}): closing finals not opened", grant.site)),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);

    // Build pure oracle-6 closing LinClaim: block terms + `-w * g_W(rho)`.
    let mut terms = round_block_terms(ORACLE_BOUNDARY, &run.point, &grant.degs, &grant.block_offsets)?;
    let w_scale = if scale_pow2 == 0 { E::one() } else { lift(crate::wide::pow2::<B>(scale_pow2)) };
    let w = run.eps * w_scale * inv_pow2(n_s_vars)?;
    terms.push(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: gw_slot.offset,
        log_size: gw_slot.log_size,
        point: rho.to_vec(),
        coef: E::zero() - w,
    });
    let phi = fa * fb;
    let closing = LinClaim { terms, value: run.v - run.eps * phi }.canonical();
    check_claim_oracle(ORACLE_BOUNDARY, &closing, grant.site)?;

    let a_term = home_scalar_lin_term(
        grant.atom_oracles[0],
        grant.scalar_offsets[0],
        kappa_at(run.point[n_s_vars - 1]),
    )?;
    let g_term = home_scalar_lin_term(
        grant.atom_oracles[1],
        grant.scalar_offsets[1],
        kappa_at(run.point[n_s_vars - 2]),
    )?;
    let a_point: Vec<E> = r_k.iter().chain(&run.point).copied().collect();
    let g_point: Vec<E> = r_j.iter().chain(&run.point).copied().collect();

    let masked = MaskedPort { mu_t: run.mu_t, rounds: run.rounds, finals: vec![fa, fb] };
    Ok((
        MaskedClaim::masked(EvalClaim { point: a_point, value: fa }, a_term),
        MaskedClaim::masked(EvalClaim { point: g_point, value: fb }, g_term),
        OuterDsProof { masked, closing },
    ))
}

/// Scheduled `outer_reduce_ds` entry point: round blocks on oracle 6 (`O_end`),
/// output activation home scalars on `out_oracle` (typically `ORACLE_LAYER_MAIN = 1`).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn outer_reduce_ds(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    g: &DeviceResident<B>,
    n_s_vars: usize,
    n_a_col_vars: usize,
    n_g_col_vars: usize,
    rho: &[E],
    scale_pow2: i32,
    gw_slot: SlotDesc,
    site: &'static str,
    out_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, OuterDsProof), String> {
    let degs = matmul_masked_degs(n_s_vars)?;
    let mut grant = sink.next_unit(site, ORACLE_BOUNDARY, &degs, &[out_oracle, out_oracle])?;
    let (ac, gc, proof) = outer_reduce_ds_with(
        p, a, g, n_s_vars, n_a_col_vars, n_g_col_vars, rho, scale_pow2, gw_slot, &mut grant, t,
    )?;
    sink.push_closing(ORACLE_BOUNDARY, proof.closing.clone());
    Ok((ac, gc, proof))
}

// ---------------------------------------------------------------------------
// 3. bwd_mm_port (masked 2-operand activation matmul: Normal / TransposeRight / TransposeLeft)
// ---------------------------------------------------------------------------

/// Masked activation x activation matmul unit for backward attention
/// (`grad_scores` #1/#2, `grad_av` #1, `P` #2/#3, `av_norm`).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn bwd_mm_port(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    orient: BwdMmOrient,
    n_row_vars: usize,
    n_k_vars: usize,
    n_col_vars: usize,
    c_claim: &MaskedClaim,
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, BwdMmProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(a, "bwd_mm_port.a");
    require_device_base(b, "bwd_mm_port.b");
    let (rows, k, cols) = (1usize << n_row_vars, 1usize << n_k_vars, 1usize << n_col_vars);
    if c_claim.claim.point.len() != n_col_vars + n_row_vars {
        return Err(format!("bwd_mm_port({site}): C claim point arity mismatch"));
    }
    let (r_j, r_i) = c_claim.claim.point.split_at(n_col_vars);
    let (f_dev, g_dev) = match orient {
        BwdMmOrient::Normal => {
            if a.len() != rows * k || b.len() != k * cols {
                return Err(format!("bwd_mm_port({site}): Normal shape mismatch"));
            }
            (
                p.restrict_dev_point(a, r_i, rows, k, true),
                p.restrict_dev_point(b, r_j, k, cols, false),
            )
        }
        BwdMmOrient::TransposeRight => {
            if a.len() != rows * k || b.len() != cols * k {
                return Err(format!("bwd_mm_port({site}): TransposeRight shape mismatch"));
            }
            (
                p.restrict_dev_point(a, r_i, rows, k, true),
                p.restrict_dev_point(b, r_j, cols, k, true),
            )
        }
        BwdMmOrient::TransposeLeft => {
            if a.len() != k * rows || b.len() != k * cols {
                return Err(format!("bwd_mm_port({site}): TransposeLeft shape mismatch"));
            }
            (
                p.restrict_dev_point(a, r_i, k, rows, false),
                p.restrict_dev_point(b, r_j, k, cols, false),
            )
        }
    };

    let degs = matmul_masked_degs(n_k_vars)?;
    let mut grant = sink.next_unit(site, oracle, &degs, &[oracle, oracle])?;
    if c_claim.is_masked() {
        crate::gpu_ntt::set_msc_input_claim(c_claim.claim.value);
    }
    crate::gpu_ntt::set_msc_atoms_at(
        "bwd_mm",
        vec![
            crate::gpu_ntt::MscAtom { t: (n_k_vars - 1) as u32, op: 0, m: grant.home_scalars[0] },
            crate::gpu_ntt::MscAtom { t: (n_k_vars - 2) as u32, op: 1, m: grant.home_scalars[1] },
        ],
    );
    let effs = std::mem::take(&mut grant.effs);
    let run = p
        .sumcheck_resident_masked_open_d(&f_dev, &g_dev, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let (fa, fb) = match (run.f_final, run.b_final) {
        (va, Some(vb)) => (va, vb),
        _ => return Err(format!("bwd_mm_port({site}): closing finals not opened")),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);
    debug_assert_eq!(run.mu, c_claim.claim.value, "bwd_mm_port({site}): claim mismatch");

    let mut terms = round_block_terms(oracle, &run.point, &grant.degs, &grant.block_offsets)?;
    if c_claim.is_masked() {
        let scale = run.eps * inv_pow2(n_k_vars)?;
        push_scaled_terms(&mut terms, &c_claim.mask_terms, scale);
    }
    let phi = fa * fb;
    let closing = LinClaim { terms, value: run.v - run.eps * phi }.canonical();
    check_claim_oracle(oracle, &closing, site)?;
    sink.push_closing(oracle, closing);

    let a_term = home_scalar_lin_term(oracle, grant.scalar_offsets[0], kappa_at(run.point[n_k_vars - 1]))?;
    let b_term = home_scalar_lin_term(oracle, grant.scalar_offsets[1], kappa_at(run.point[n_k_vars - 2]))?;
    let (a_point, b_point): (Vec<E>, Vec<E>) = match orient {
        BwdMmOrient::Normal => (
            run.point.iter().chain(r_i).copied().collect(),
            r_j.iter().chain(&run.point).copied().collect(),
        ),
        BwdMmOrient::TransposeRight => (
            run.point.iter().chain(r_i).copied().collect(),
            run.point.iter().chain(r_j).copied().collect(),
        ),
        BwdMmOrient::TransposeLeft => (
            r_i.iter().chain(&run.point).copied().collect(),
            r_j.iter().chain(&run.point).copied().collect(),
        ),
    };
    let masked = MaskedPort { mu_t: run.mu_t, rounds: run.rounds, finals: vec![fa, fb] };
    Ok((
        MaskedClaim::masked(EvalClaim { point: a_point, value: fa }, a_term),
        MaskedClaim::masked(EvalClaim { point: b_point, value: fb }, b_term),
        BwdMmProof { orient, masked },
    ))
}

// ---------------------------------------------------------------------------
// 4. split_port (home-scalar masked split, ZERO leg reveal!)
// ---------------------------------------------------------------------------

/// Masked split of `Y = sum_i w_i * leg_i` (`m >= 1` legs) with ZERO leg reveals.
///
/// For `m == 1` with weight `1`, passes `y_claim` straight through.
/// For `m >= 2`, allocates `m` fresh committed home scalars `s_0..s_{m-1}` in
/// `oracle`, evaluates `v_i = leg_i(rho)` on device, masks `a_i = v_i + s_i`
/// (scrubbing `v_i` immediately), absorbs `a_0..a_{m-1}` under `SC_FINALS`,
/// and emits the closing `LinClaim`:
///
/// ```text
///   sum_i w_i * s_i - delta_in = sum_i w_i * a_i - y_claim.value
/// ```
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn split_port_weighted(
    p: &mut GpuPipeline,
    legs: &[&DeviceResident<B>],
    weights: &[E],
    y_claim: &MaskedClaim,
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(Vec<MaskedClaim>, SplitPortProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    if legs.is_empty() || legs.len() != weights.len() {
        return Err(format!("split_port({site}): legs/weights length mismatch"));
    }
    if legs.len() == 1 && weights[0] == E::one() {
        return Ok((
            vec![y_claim.clone()],
            SplitPortProof { masked_legs: Vec::new(), closing: None },
        ));
    }

    let grants = sink.next_split_scalars(site, oracle, legs.len())?;
    let mut masked_legs = Vec::with_capacity(legs.len());
    let mut out_claims = Vec::with_capacity(legs.len());
    let mut terms = Vec::with_capacity(legs.len() + y_claim.mask_terms.len());
    let mut weighted_a_sum = E::zero();

    for (i, (&leg, &w)) in legs.iter().zip(weights).enumerate() {
        let mut v_i = device_eval_secret(p, leg, &y_claim.claim.point, site);
        let a_i = v_i + grants[i].value;
        unsafe { std::ptr::write_volatile(&mut v_i as *mut E, E::zero()) };
        masked_legs.push(a_i);
        weighted_a_sum += w * a_i;

        let leg_term = home_scalar_lin_term(oracle, grants[i].offset, E::one())?;
        let weighted_term = home_scalar_lin_term(oracle, grants[i].offset, w)?;
        terms.push(weighted_term);
        out_claims.push(MaskedClaim::masked(
            EvalClaim { point: y_claim.claim.point.clone(), value: a_i },
            leg_term,
        ));
    }
    absorb_ext(&mut TView::new(t), SC_FINALS, &masked_legs);

    let neg_one = E::zero() - E::one();
    push_scaled_terms(&mut terms, &y_claim.mask_terms, neg_one);
    let closing = LinClaim { terms, value: weighted_a_sum - y_claim.claim.value }.canonical();
    check_claim_oracle(oracle, &closing, site)?;
    sink.push_closing(oracle, closing.clone());

    Ok((out_claims, SplitPortProof { masked_legs, closing: Some(closing) }))
}

/// Unweighted `split_port` for `Y = sum_i leg_i` (`w_i = 1` for every leg).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn split_port(
    p: &mut GpuPipeline,
    legs: &[&DeviceResident<B>],
    y_claim: &MaskedClaim,
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(Vec<MaskedClaim>, SplitPortProof), String> {
    let weights = vec![E::one(); legs.len()];
    split_port_weighted(p, legs, &weights, y_claim, site, oracle, sink, t)
}

// ---------------------------------------------------------------------------
// 5. Masked 3-operand Hadamard & Masked Batch (form (b) edge aware)
// ---------------------------------------------------------------------------

/// Internal masked 3-operand hadamard `sum_i eq(pt, i) * a[i] * b[i] = h_claim`
/// with explicit `atom_oracles = [oracle_a, oracle_b]`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
fn hadamard_bwd_port_oracles(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_vars: usize,
    h_claim: &MaskedClaim,
    site: &'static str,
    block_oracle: u32,
    atom_oracles: [u32; 2],
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, MaskedPort), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(a, "hadamard_bwd_port.a");
    require_device_base(b, "hadamard_bwd_port.b");
    let n = 1usize << n_vars;
    if a.len() != n || b.len() != n || h_claim.claim.point.len() != n_vars {
        return Err(format!("hadamard_bwd_port({site}): shape mismatch"));
    }
    let degs = hadamard_masked_degs(n_vars)?;
    let mut grant = sink.next_unit(site, block_oracle, &degs, &atom_oracles)?;

    let eq = p.eq_ext_resident(&h_claim.claim.point);
    let ae = p.lift_ext_resident(a);
    let be = p.lift_ext_resident(b);
    if h_claim.is_masked() {
        crate::gpu_ntt::set_msc_input_claim(h_claim.claim.value);
    }
    crate::gpu_ntt::set_msc_atoms_at(
        "hadamard",
        vec![
            crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 1, m: grant.home_scalars[0] },
            crate::gpu_ntt::MscAtom { t: (n_vars - 2) as u32, op: 2, m: grant.home_scalars[1] },
        ],
    );
    let effs = std::mem::take(&mut grant.effs);
    let run = p
        .sumcheck3_resident_masked_d(
            &eq,
            &ae,
            &be,
            t,
            effs,
            crate::gpu_ntt::Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let (fa, fb) = match (run.a_final, run.b_final) {
        (Some(va), Some(vb)) => (va, vb),
        _ => return Err(format!("hadamard_bwd_port({site}): closing finals not opened")),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);
    debug_assert_eq!(run.mu, h_claim.claim.value, "hadamard_bwd_port({site}): claim mismatch");

    let mut terms = round_block_terms(block_oracle, &run.point, &grant.degs, &grant.block_offsets)?;
    if h_claim.is_masked() {
        let scale = run.eps * inv_pow2(n_vars)?;
        push_scaled_terms(&mut terms, &h_claim.mask_terms, scale);
    }
    let phi = eq_at(&h_claim.claim.point, &run.point) * fa * fb;
    let closing = LinClaim { terms, value: run.v - run.eps * phi }.canonical();
    check_claim_oracle(block_oracle, &closing, site)?;
    sink.push_closing(block_oracle, closing);

    let a_term = home_scalar_lin_term(atom_oracles[0], grant.scalar_offsets[0], kappa_at(run.point[n_vars - 1]))?;
    let b_term = home_scalar_lin_term(atom_oracles[1], grant.scalar_offsets[1], kappa_at(run.point[n_vars - 2]))?;
    let masked = MaskedPort { mu_t: run.mu_t, rounds: run.rounds, finals: vec![fa, fb] };
    Ok((
        MaskedClaim::masked(EvalClaim { point: run.point.clone(), value: fa }, a_term),
        MaskedClaim::masked(EvalClaim { point: run.point, value: fb }, b_term),
        masked,
    ))
}

/// Masked batching of `claims` on one device-resident tensor `buf` (`n_vars` vars)
/// with round blocks in `block_oracle` and output atom scalar in `out_oracle`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn batch_bwd_port_oracles(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[MaskedClaim],
    site: &'static str,
    block_oracle: u32,
    out_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, Option<MaskedPort>), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(buf, site);
    if claims.is_empty() {
        return Err(format!("batch_bwd_port({site}): empty claims"));
    }
    if claims.len() == 1 && block_oracle == out_oracle {
        return Ok((claims[0].clone(), None));
    }
    if buf.len() != 1usize << n_vars {
        return Err(format!("batch_bwd_port({site}): shape mismatch"));
    }
    let raw_claims: Vec<EvalClaim<E>> = claims.iter().map(|c| c.claim.clone()).collect();
    absorb_claims(t, &raw_claims);
    let alpha = challenge_goldilocks2(t);

    let mut target = E::zero();
    let mut pw = E::one();
    let mut any_masked = false;
    let mut powers = Vec::with_capacity(claims.len());
    for c in claims {
        target += pw * c.claim.value;
        powers.push(pw);
        any_masked |= c.is_masked();
        pw *= alpha;
    }

    let w = rlc_eq_resident(p, n_vars, &raw_claims, alpha, site);
    let fe = p.lift_ext_resident(buf);
    let degs = degs_with_raise(n_vars, 2, &[n_vars.saturating_sub(1)]);
    let mut grant = sink.next_unit(site, block_oracle, &degs, &[out_oracle])?;
    if any_masked {
        crate::gpu_ntt::set_msc_input_claim(target);
    }
    crate::gpu_ntt::set_msc_atoms_at(
        "batch",
        vec![crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 0, m: grant.home_scalars[0] }],
    );
    let effs = std::mem::take(&mut grant.effs);
    let run = p
        .sumcheck_resident_masked_d(&fe, &w, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let a_r = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_r]);
    debug_assert_eq!(run.mu, target, "batch_bwd_port({site}): RLC target mismatch");

    let mut terms = round_block_terms(block_oracle, &run.point, &grant.degs, &grant.block_offsets)?;
    if any_masked {
        let base_scale = run.eps * inv_pow2(n_vars)?;
        for (c, &pwi) in claims.iter().zip(&powers) {
            if c.is_masked() {
                push_scaled_terms(&mut terms, &c.mask_terms, base_scale * pwi);
            }
        }
    }
    let mut wp = E::zero();
    for (c, &pwi) in raw_claims.iter().zip(&powers) {
        wp += pwi * eq_at(&c.point, &run.point);
    }
    let phi = wp * a_r;
    let closing = LinClaim { terms, value: run.v - run.eps * phi }.canonical();
    check_claim_oracle(block_oracle, &closing, site)?;
    sink.push_closing(block_oracle, closing);

    let out_term = home_scalar_lin_term(out_oracle, grant.scalar_offsets[0], kappa_at(run.point[n_vars - 1]))?;
    let masked = MaskedPort { mu_t: run.mu_t, rounds: run.rounds, finals: vec![a_r] };
    Ok((MaskedClaim::masked(EvalClaim { point: run.point, value: a_r }, out_term), Some(masked)))
}

/// Same-oracle convenience wrapper for [`batch_bwd_port_oracles`].
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn batch_bwd_port(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[MaskedClaim],
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, Option<MaskedPort>), String> {
    batch_bwd_port_oracles(p, buf, n_vars, claims, site, oracle, oracle, sink, t)
}

// ---------------------------------------------------------------------------
// 6. dmul_port (masked 3-operand VJP of h = silu * up)
// ---------------------------------------------------------------------------

/// Masked VJP of SwiGLU product `h = silu * up`:
/// `grad_silu = grad_h * up`, `grad_up = grad_h * silu`.
/// Reduces `(grad_silu_claim, grad_up_claim)` to `(grad_h_claim, silu_claim, up_claim)`.
/// `grad_h_out_oracle` lets `grad_h_claim` hand off cleanly to `matmul_reduce_bt_w`
/// (`ORACLE_BOUNDARY = 6`) while `silu_claim` and `up_claim` stay on `oracle`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn dmul_port(
    p: &mut GpuPipeline,
    grad_h: &DeviceResident<B>,
    silu: &DeviceResident<B>,
    up: &DeviceResident<B>,
    n_vars: usize,
    grad_silu_claim: &MaskedClaim,
    grad_up_claim: &MaskedClaim,
    oracle: u32,
    grad_h_out_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, MaskedClaim, DmulPortProof), String> {
    let (gh_1, up_claim, grad_silu_had) = hadamard_bwd_port_oracles(
        p, grad_h, up, n_vars, grad_silu_claim, "bwd_dmul_silu", oracle, [oracle, oracle], sink, t,
    )?;
    let (gh_2, silu_claim, grad_up_had) = hadamard_bwd_port_oracles(
        p, grad_h, silu, n_vars, grad_up_claim, "bwd_dmul_up", oracle, [oracle, oracle], sink, t,
    )?;
    let (grad_h_claim, gh_batch) = batch_bwd_port_oracles(
        p, grad_h, n_vars, &[gh_1, gh_2], "bwd_dmul_gh_batch", oracle, grad_h_out_oracle, sink, t,
    )?;
    let grad_h_batch = gh_batch.ok_or("dmul_port: expected 2-claim batch proof on grad_h")?;
    Ok((
        grad_h_claim,
        silu_claim,
        up_claim,
        DmulPortProof { grad_silu_had, grad_up_had, grad_h_batch },
    ))
}

// ---------------------------------------------------------------------------
// 7. dsilu_port (masked 3-op grad_gate = grad_silu * silu_prime + zero-perm lookup)
// ---------------------------------------------------------------------------

/// Masked d-SiLU unit:
/// 1. 3-operand masked hadamard reducing `grad_gate = grad_silu * silu_prime`
///    to `(grad_silu_claim, sp_claim)`.
/// 2. Zero-`perm`-reveal home-scalar fold tying `silu_prime` and `gate` at
///    `sp_claim.point`: evaluates `gate(sp_point)` on device, masks immediately
///    with a fresh home scalar `s_g` (`a_g = gate(sp_point) + s_g`, scrubbing
///    the clear scalar), squeezes `lambda` for the layer LogUp-GKR table check,
///    and discharges `a_g` via a masked 2-op sum-check on `gate` against
///    `eq(sp_point)` with exact closing `S(r) + (eps / 2^n) * s_g = v - eps * phi`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn dsilu_port(
    p: &mut GpuPipeline,
    grad_silu: &DeviceResident<B>,
    silu_prime: &DeviceResident<B>,
    gate: &DeviceResident<B>,
    n_vars: usize,
    grad_gate_claim: &MaskedClaim,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, DsiluPortProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    let (grad_silu_claim, sp_claim, grad_gate_had) = hadamard_bwd_port_oracles(
        p,
        grad_silu,
        silu_prime,
        n_vars,
        grad_gate_claim,
        "bwd_dsilu_had",
        oracle,
        [oracle, oracle],
        sink,
        t,
    )?;

    require_device_base(gate, "dsilu_port.gate");
    if gate.len() != 1usize << n_vars {
        return Err("dsilu_port: gate shape mismatch".into());
    }

    // Mask gate(sp_point) with a fresh home scalar s_g (zero reveal of gate or perm).
    let sg_grants = sink.next_split_scalars("bwd_dsilu_gate_mask", oracle, 1)?;
    let mut gate_at_sp = device_eval_secret(p, gate, &sp_claim.claim.point, "dsilu_port.gate");
    let masked_gate_at_sp = gate_at_sp + sg_grants[0].value;
    unsafe { std::ptr::write_volatile(&mut gate_at_sp as *mut E, E::zero()) };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[masked_gate_at_sp]);
    let sg_term = home_scalar_lin_term(oracle, sg_grants[0].offset, E::one())?;

    // Squeeze folding challenge lambda for the LogUp-GKR derivative-table check
    // over `w = gate_q + lambda * silu_prime` (binds sp_claim + masked_gate_at_sp).
    let lookup_lambda = challenge_goldilocks2(t);
    let _ = &sp_claim;

    // Discharge `masked_gate_at_sp = gate(sp_point) + s_g` via masked 2-op sum-check.
    let eq_sp = p.eq_ext_resident(&sp_claim.claim.point);
    let gate_e = p.lift_ext_resident(gate);
    let degs = degs_with_raise(n_vars, 2, &[n_vars.saturating_sub(1)]);
    let mut grant = sink.next_unit("bwd_dsilu_lookup", oracle, &degs, &[oracle])?;
    crate::gpu_ntt::set_msc_input_claim(masked_gate_at_sp);
    crate::gpu_ntt::set_msc_atoms_at(
        "dsilu_lookup",
        vec![crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 0, m: grant.home_scalars[0] }],
    );
    let effs = std::mem::take(&mut grant.effs);
    let run = p
        .sumcheck_resident_masked_d(&gate_e, &eq_sp, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let gate_a = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[gate_a]);

    let mut terms = round_block_terms(oracle, &run.point, &grant.degs, &grant.block_offsets)?;
    let mut sg_shifted = sg_term;
    sg_shifted.coef *= run.eps * inv_pow2(n_vars)?;
    terms.push(sg_shifted);
    let phi = eq_at(&sp_claim.claim.point, &run.point) * gate_a;
    let closing = LinClaim { terms, value: run.v - run.eps * phi }.canonical();
    check_claim_oracle(oracle, &closing, "bwd_dsilu_lookup")?;
    sink.push_closing(oracle, closing);

    let gate_term = home_scalar_lin_term(oracle, grant.scalar_offsets[0], kappa_at(run.point[n_vars - 1]))?;
    let gate_claim = MaskedClaim::masked(EvalClaim { point: run.point, value: gate_a }, gate_term);
    let lookup_fold = MaskedPort { mu_t: run.mu_t, rounds: run.rounds, finals: vec![gate_a] };
    Ok((
        grad_silu_claim,
        gate_claim,
        DsiluPortProof { grad_gate_had, lookup_lambda, masked_gate_at_sp, lookup_fold },
    ))
}

// ---------------------------------------------------------------------------
// 8. drms_port (committed drms_dot_i + rowscale_vec_i in oracle 6, ZERO sum_sq/dot/t1 reveal!)
// ---------------------------------------------------------------------------

/// Masked d-RMSNorm unit:
/// `grad_x[r, c] = r_r * grad_n[r, c] - (r_r^3 / N) * dot_r * x[r, c]`,
/// where `r_r` is forward's committed `rowscale_vec_i` (oracle 6) and
/// `dot_r = <grad_n[r], x[r]>` is committed in `drms_dot_i` (oracle 6).
///
/// Oracle hygiene:
/// - Layer port units (`t1`, `t2`, `coef`, `r_cube`, `r_sq`, `rs_batch`, `gn_batch`,
///   `x_batch`) place their round blocks in `oracle` (`ORACLE_LAYER_MAIN = 1`),
///   matching incoming `grad_x_claim`.
/// - `coef`'s `dot_claim`, `rs_batch`'s `rs_joined`, and `dot_ds`'s round blocks
///   live in `ORACLE_BOUNDARY = 6`, so all 3 `O_end` closings are pure oracle 6.
/// - `gn_batch` places its output atom in `gn_out_oracle` (typically `ORACLE_BOUNDARY = 6`
///   when `grad_normed` splits directly into oracle-5 weight-DS projections).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn drms_port(
    p: &mut GpuPipeline,
    grad_n: &DeviceResident<B>,
    x: &DeviceResident<B>,
    aux: &DrmsAuxResident<'_>,
    n_row_vars: usize,
    n_col_vars: usize,
    grad_x_claim: &MaskedClaim,
    oracle: u32,
    gn_out_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, DrmsPortProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(grad_n, "drms_port.grad_n");
    require_device_base(x, "drms_port.x");
    require_device_base(aux.r_vec, "drms_port.r_vec");
    require_device_base(aux.r_sq, "drms_port.r_sq");
    require_device_base(aux.r_cube, "drms_port.r_cube");
    require_device_base(aux.drms_dot, "drms_port.drms_dot");
    require_device_base(aux.coef_vec, "drms_port.coef_vec");

    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n_vars = n_row_vars + n_col_vars;
    if grad_n.len() != rows * cols || x.len() != rows * cols {
        return Err("drms_port: matrix shape mismatch".into());
    }
    if aux.r_vec.len() != rows
        || aux.r_sq.len() != rows
        || aux.r_cube.len() != rows
        || aux.drms_dot.len() != rows
        || aux.coef_vec.len() != rows
    {
        return Err("drms_port: row vector length mismatch".into());
    }
    if grad_x_claim.claim.point.len() != n_vars {
        return Err("drms_port: grad_x point arity mismatch".into());
    }

    let (rho_c, rho_r) = grad_x_claim.claim.point.split_at(n_col_vars);
    let eq_r = p.eq_ext_resident(rho_r);
    let gn_rc = p.restrict_dev_point(grad_n, rho_c, rows, cols, false);
    let x_rc = p.restrict_dev_point(x, rho_c, rows, cols, false);
    let r_e = p.lift_ext_resident(aux.r_vec);
    let coef_e = p.lift_ext_resident(aux.coef_vec);

    let row_degs = hadamard_masked_degs(n_row_vars)?;
    let open_both = crate::gpu_ntt::Sc3Open { a: true, b: true };

    // Term 1: sum_r eq(rho_r, r) * r[r] * gn_rc[r], input_claim = grad_x_claim.value.
    let mut g1 = sink.next_unit("bwd_drms_t1", oracle, &row_degs, &[oracle, oracle])?;
    crate::gpu_ntt::set_msc_input_claim(grad_x_claim.claim.value);
    crate::gpu_ntt::set_msc_atoms_at(
        "drms_t1",
        vec![
            crate::gpu_ntt::MscAtom { t: (n_row_vars - 1) as u32, op: 1, m: g1.home_scalars[0] },
            crate::gpu_ntt::MscAtom { t: (n_row_vars - 2) as u32, op: 2, m: g1.home_scalars[1] },
        ],
    );
    let effs1 = std::mem::take(&mut g1.effs);
    let run1 = p
        .sumcheck3_resident_masked_d(&eq_r, &r_e, &gn_rc, t, effs1, open_both, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let (r1_a, gn1_a) = match (run1.a_final, run1.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("drms_port: term1 finals not opened".into()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[r1_a, gn1_a]);

    // Term 2: sum_r eq(rho_r, r) * coef[r] * x_rc[r], input_claim = 0.
    let mut g2 = sink.next_unit("bwd_drms_t2", oracle, &row_degs, &[oracle, oracle])?;
    crate::gpu_ntt::set_msc_input_claim(E::zero());
    crate::gpu_ntt::set_msc_atoms_at(
        "drms_t2",
        vec![
            crate::gpu_ntt::MscAtom { t: (n_row_vars - 1) as u32, op: 1, m: g2.home_scalars[0] },
            crate::gpu_ntt::MscAtom { t: (n_row_vars - 2) as u32, op: 2, m: g2.home_scalars[1] },
        ],
    );
    let effs2 = std::mem::take(&mut g2.effs);
    let run2 = p
        .sumcheck3_resident_masked_d(&eq_r, &coef_e, &x_rc, t, effs2, open_both, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let (coef_a, x2_a) = match (run2.a_final, run2.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("drms_port: term2 finals not opened".into()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[coef_a, x2_a]);

    // Combined Term1 - Term2 closing LinClaim in `oracle`: cancels T1 and T2 identically.
    let two_k = E::from(1u64 << n_row_vars);
    let c1 = two_k * run1.eps.inverse().ok_or("drms_port: eps1 zero")?;
    let c2 = two_k * run2.eps.inverse().ok_or("drms_port: eps2 zero")?;
    let phi1 = eq_at(rho_r, &run1.point) * r1_a * gn1_a;
    let phi2 = eq_at(rho_r, &run2.point) * coef_a * x2_a;
    let b1 = round_block_terms(oracle, &run1.point, &g1.degs, &g1.block_offsets)?;
    let b2 = round_block_terms(oracle, &run2.point, &g2.degs, &g2.block_offsets)?;
    let mut t12_terms = Vec::with_capacity(b1.len() + b2.len() + grad_x_claim.mask_terms.len());
    push_scaled_terms(&mut t12_terms, &b1, c1);
    push_scaled_terms(&mut t12_terms, &b2, E::zero() - c2);
    t12_terms.extend(grad_x_claim.mask_terms.iter().cloned());
    let t12_val = c1 * (run1.v - run1.eps * phi1) - c2 * (run2.v - run2.eps * phi2);
    let t12_closing = LinClaim { terms: t12_terms, value: t12_val }.canonical();
    check_claim_oracle(oracle, &t12_closing, "bwd_drms_t12")?;
    sink.push_closing(oracle, t12_closing);

    let r_claim_1 = MaskedClaim::masked(
        EvalClaim { point: run1.point.clone(), value: r1_a },
        home_scalar_lin_term(oracle, g1.scalar_offsets[0], kappa_at(run1.point[n_row_vars - 1]))?,
    );
    let gn_claim_1 = MaskedClaim::masked(
        EvalClaim { point: rho_c.iter().chain(&run1.point).copied().collect(), value: gn1_a },
        home_scalar_lin_term(oracle, g1.scalar_offsets[1], kappa_at(run1.point[n_row_vars - 2]))?,
    );
    let coef_claim = MaskedClaim::masked(
        EvalClaim { point: run2.point.clone(), value: coef_a },
        home_scalar_lin_term(oracle, g2.scalar_offsets[0], kappa_at(run2.point[n_row_vars - 1]))?,
    );
    let x_claim_2 = MaskedClaim::masked(
        EvalClaim { point: rho_c.iter().chain(&run2.point).copied().collect(), value: x2_a },
        home_scalar_lin_term(oracle, g2.scalar_offsets[1], kappa_at(run2.point[n_row_vars - 2]))?,
    );

    // Unpack N * coef = r_cube * drms_dot: dot_claim scalar placed in ORACLE_BOUNDARY (6).
    let coef_scaled = coef_claim.scale(E::from(cols as u64));
    let (r_cube_claim, dot_claim, coef_had) = hadamard_bwd_port_oracles(
        p,
        aux.r_cube,
        aux.drms_dot,
        n_row_vars,
        &coef_scaled,
        "bwd_drms_coef",
        oracle,
        [oracle, ORACLE_BOUNDARY],
        sink,
        t,
    )?;
    let (r_sq_claim, r_claim_2, r_cube_had) = hadamard_bwd_port_oracles(
        p, aux.r_sq, aux.r_vec, n_row_vars, &r_cube_claim, "bwd_drms_rcube", oracle, [oracle, oracle], sink, t,
    )?;
    let (r_claim_3a, r_claim_3b, r_sq_had) = hadamard_bwd_port_oracles(
        p, aux.r_vec, aux.r_vec, n_row_vars, &r_sq_claim, "bwd_drms_rsq", oracle, [oracle, oracle], sink, t,
    )?;

    // Batch all 4 claims on `rowscale_vec_i` (round blocks in `oracle`, output atom in oracle 6).
    let (rs_joined, rs_batch_opt) = batch_bwd_port_oracles(
        p,
        aux.r_vec,
        n_row_vars,
        &[r_claim_1, r_claim_2, r_claim_3a, r_claim_3b],
        "bwd_drms_rs_batch",
        oracle,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;
    let rowscale_batch = rs_batch_opt.ok_or("drms_port: expected 4-claim rowscale batch")?;

    let mut oend_closings = Vec::with_capacity(3);
    // Pure oracle-6 closing tying `rs_joined` to `rowscale_vec_i`.
    let mut rs_terms = vec![LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: aux.rowscale_slot.offset,
        log_size: aux.rowscale_slot.log_size,
        point: rs_joined.claim.point.clone(),
        coef: E::one(),
    }];
    rs_terms.extend(rs_joined.mask_terms.iter().cloned());
    let rs_closing = LinClaim { terms: rs_terms, value: rs_joined.claim.value }.canonical();
    check_claim_oracle(ORACLE_BOUNDARY, &rs_closing, "bwd_drms_rs_oend")?;
    sink.push_closing(ORACLE_BOUNDARY, rs_closing.clone());
    oend_closings.push(rs_closing);

    // Pure oracle-6 closing tying `dot_claim` to `drms_dot_i`.
    let dot_pt = dot_claim.claim.point.clone();
    let mut dot_val_terms = vec![LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: aux.drms_dot_slot.offset,
        log_size: aux.drms_dot_slot.log_size,
        point: dot_pt.clone(),
        coef: E::one(),
    }];
    dot_val_terms.extend(dot_claim.mask_terms.iter().cloned());
    let dot_val_closing = LinClaim { terms: dot_val_terms, value: dot_claim.claim.value }.canonical();
    check_claim_oracle(ORACLE_BOUNDARY, &dot_val_closing, "bwd_drms_dot_oend")?;
    sink.push_closing(ORACLE_BOUNDARY, dot_val_closing.clone());
    oend_closings.push(dot_val_closing);

    // Pure oracle-6 D-s row-RLC binding `drms_dot_i(dot_pt)` to `(grad_n, x)` on device.
    // Output activation scalars placed in `oracle` for homogeneous `gn_batch`/`x_batch`.
    let half = E::from(2u64).inverse().ok_or("drms_port: 2 not invertible")?;
    let mut eq_pt = Vec::with_capacity(n_vars);
    eq_pt.resize(n_col_vars, half);
    eq_pt.extend_from_slice(&dot_pt);
    let eq_dot_dev = p.eq_ext_resident(&eq_pt);
    let gn_e = p.lift_ext_resident(grad_n);
    let x_e = p.lift_ext_resident(x);

    let full_degs = hadamard_masked_degs(n_vars)?;
    let mut g_dot = sink.next_unit("bwd_drms_dot_ds", ORACLE_BOUNDARY, &full_degs, &[oracle, oracle])?;
    crate::gpu_ntt::set_msc_input_claim(E::zero());
    crate::gpu_ntt::set_msc_atoms_at(
        "drms_dot",
        vec![
            crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 1, m: g_dot.home_scalars[0] },
            crate::gpu_ntt::MscAtom { t: (n_vars - 2) as u32, op: 2, m: g_dot.home_scalars[1] },
        ],
    );
    let effs_dot = std::mem::take(&mut g_dot.effs);
    let run_dot = p
        .sumcheck3_resident_masked_d(&eq_dot_dev, &gn_e, &x_e, t, effs_dot, open_both, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let (gn_dot_a, x_dot_a) = match (run_dot.a_final, run_dot.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("drms_port: dot D-s finals not opened".into()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[gn_dot_a, x_dot_a]);

    let mut dot_ds_terms = round_block_terms(ORACLE_BOUNDARY, &run_dot.point, &g_dot.degs, &g_dot.block_offsets)?;
    let w_dot = run_dot.eps * inv_pow2(n_col_vars)? * inv_pow2(n_vars)?;
    dot_ds_terms.push(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: aux.drms_dot_slot.offset,
        log_size: aux.drms_dot_slot.log_size,
        point: dot_pt,
        coef: E::zero() - w_dot,
    });
    let phi_dot = eq_at(&eq_pt, &run_dot.point) * gn_dot_a * x_dot_a;
    let dot_ds_closing = LinClaim { terms: dot_ds_terms, value: run_dot.v - run_dot.eps * phi_dot }.canonical();
    check_claim_oracle(ORACLE_BOUNDARY, &dot_ds_closing, "bwd_drms_dot_ds")?;
    sink.push_closing(ORACLE_BOUNDARY, dot_ds_closing.clone());
    oend_closings.push(dot_ds_closing);

    let gn_claim_dot = MaskedClaim::masked(
        EvalClaim { point: run_dot.point.clone(), value: gn_dot_a },
        home_scalar_lin_term(oracle, g_dot.scalar_offsets[0], kappa_at(run_dot.point[n_vars - 1]))?,
    );
    let x_claim_dot = MaskedClaim::masked(
        EvalClaim { point: run_dot.point.clone(), value: x_dot_a },
        home_scalar_lin_term(oracle, g_dot.scalar_offsets[1], kappa_at(run_dot.point[n_vars - 2]))?,
    );

    // Batch {gn_claim_1, gn_claim_dot} -> `gn_out_oracle`; batch {x_claim_2, x_claim_dot} -> `oracle`.
    let (grad_n_claim, gn_batch_opt) = batch_bwd_port_oracles(
        p, grad_n, n_vars, &[gn_claim_1, gn_claim_dot], "bwd_drms_gn_batch", oracle, gn_out_oracle, sink, t,
    )?;
    let (x_claim, x_batch_opt) = batch_bwd_port_oracles(
        p, x, n_vars, &[x_claim_2, x_claim_dot], "bwd_drms_x_batch", oracle, oracle, sink, t,
    )?;

    let term1 = MaskedPort { mu_t: run1.mu_t, rounds: run1.rounds, finals: vec![r1_a, gn1_a] };
    let term2 = MaskedPort { mu_t: run2.mu_t, rounds: run2.rounds, finals: vec![coef_a, x2_a] };
    let dot_check = MaskedPort { mu_t: run_dot.mu_t, rounds: run_dot.rounds, finals: vec![gn_dot_a, x_dot_a] };
    Ok((
        grad_n_claim,
        x_claim,
        DrmsPortProof {
            term1,
            term2,
            coef_had,
            r_cube_had,
            r_sq_had,
            rowscale_batch,
            dot_check,
            grad_n_batch: gn_batch_opt.ok_or("drms_port: expected grad_n batch")?,
            x_batch: x_batch_opt.ok_or("drms_port: expected x batch")?,
            oend_closings,
        },
    ))
}

// ---------------------------------------------------------------------------
// 9. dsoftmax_port (per causal block, ZERO dot or t1 reveal!)
// ---------------------------------------------------------------------------

/// Masked softmax VJP per causal block (`causal_blocks(ns, nd)`, 4 blocks at Nano):
/// `grad_z[r, c] = P[r, c] * (grad_P[r, c] - dot[r])`, `dot[r] = <P[r], grad_P[r]>`.
///
/// Zero reveals of `dot` or `t1`, zero oracle-6 slot needed.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn dsoftmax_port(
    p: &mut GpuPipeline,
    p_full: &DeviceResident<B>,
    grad_p_full: &DeviceResident<B>,
    blocks_dev: &[CausalBlockBwd<'_>],
    n_s_vars: usize,
    n_dim_vars: usize,
    grad_z_claim: &MaskedClaim,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedClaim, DsoftmaxPortProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(p_full, "dsoftmax_port.p_full");
    require_device_base(grad_p_full, "dsoftmax_port.grad_p_full");
    let expected_blocks = causal_blocks(n_s_vars, n_dim_vars);
    if blocks_dev.len() != expected_blocks.len() {
        return Err(format!(
            "dsoftmax_port: got {} causal blocks, expected {}",
            blocks_dev.len(),
            expected_blocks.len()
        ));
    }
    if grad_z_claim.claim.point.len() != 2 * n_s_vars {
        return Err("dsoftmax_port: grad_z point arity mismatch".into());
    }

    let half = E::from(2u64).inverse().ok_or("dsoftmax_port: 2 not invertible")?;
    let open_both = crate::gpu_ntt::Sc3Open { a: true, b: true };

    let mut comb_terms = grad_z_claim.mask_terms.clone();
    let mut comb_rhs = grad_z_claim.claim.value;
    let mut p_claims = Vec::with_capacity(3 * expected_blocks.len());
    let mut gp_claims = Vec::with_capacity(2 * expected_blocks.len());
    let mut block_proofs = Vec::with_capacity(expected_blocks.len());

    for (blk_in, &blk) in blocks_dev.iter().zip(&expected_blocks) {
        if blk_in.blk != blk {
            return Err(format!("dsoftmax_port: block {:?} != expected {:?}", blk_in.blk, blk));
        }
        require_device_base(blk_in.p_blk, "dsoftmax_port.p_blk");
        require_device_base(blk_in.grad_p_blk, "dsoftmax_port.grad_p_blk");
        require_device_base(blk_in.dot_blk, "dsoftmax_port.dot_blk");

        let (nrv, ncv, _row_lo) = blk;
        let (b_rows, b_cols) = (1usize << nrv, 1usize << ncv);
        let n_b = nrv + ncv;
        if blk_in.p_blk.len() != b_rows * b_cols
            || blk_in.grad_p_blk.len() != b_rows * b_cols
            || blk_in.dot_blk.len() != b_rows
        {
            return Err("dsoftmax_port: block buffer shape mismatch".into());
        }

        let (sub_pt, w_b) = block_subpoint(n_s_vars, blk, &grad_z_claim.claim.point);
        let (sub_c, sub_r) = sub_pt.split_at(ncv);

        let eq_sub = p.eq_ext_resident(&sub_pt);
        let eq_r = p.eq_ext_resident(sub_r);
        let p_e = p.lift_ext_resident(blk_in.p_blk);
        let gp_e = p.lift_ext_resident(blk_in.grad_p_blk);
        let dot_e = p.lift_ext_resident(blk_in.dot_blk);
        let p_rc = p.restrict_dev_point(blk_in.p_blk, sub_c, b_rows, b_cols, false);

        // Block Term 1: sum_i eq(sub_pt, i) * P_b[i] * grad_P_b[i], input_claim = 0.
        let degs_b = hadamard_masked_degs(n_b)?;
        let mut g1 = sink.next_unit("bwd_dsoftmax_t1", oracle, &degs_b, &[oracle, oracle])?;
        crate::gpu_ntt::set_msc_input_claim(E::zero());
        crate::gpu_ntt::set_msc_atoms_at(
            "dsm_t1",
            vec![
                crate::gpu_ntt::MscAtom { t: (n_b - 1) as u32, op: 1, m: g1.home_scalars[0] },
                crate::gpu_ntt::MscAtom { t: (n_b - 2) as u32, op: 2, m: g1.home_scalars[1] },
            ],
        );
        let effs1 = std::mem::take(&mut g1.effs);
        let run1 = p
            .sumcheck3_resident_masked_d(&eq_sub, &p_e, &gp_e, t, effs1, open_both, &mut |t, mu_t| {
                zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
            })
            .inspect_err(|_| {
                crate::gpu_ntt::clear_msc_input_claim();
                crate::gpu_ntt::clear_msc_atoms();
            })?;
        let (p1_a, gp1_a) = match (run1.a_final, run1.b_final) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("dsoftmax_port: term1 finals not opened".into()),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &[p1_a, gp1_a]);

        // Block Term 2: sum_r eq(sub_r, r) * dot_b[r] * p_rc[r], input_claim = 0.
        let degs_r = hadamard_masked_degs(nrv)?;
        let mut g2 = sink.next_unit("bwd_dsoftmax_t2", oracle, &degs_r, &[oracle, oracle])?;
        crate::gpu_ntt::set_msc_input_claim(E::zero());
        crate::gpu_ntt::set_msc_atoms_at(
            "dsm_t2",
            vec![
                crate::gpu_ntt::MscAtom { t: (nrv - 1) as u32, op: 1, m: g2.home_scalars[0] },
                crate::gpu_ntt::MscAtom { t: (nrv - 2) as u32, op: 2, m: g2.home_scalars[1] },
            ],
        );
        let effs2 = std::mem::take(&mut g2.effs);
        let run2 = p
            .sumcheck3_resident_masked_d(&eq_r, &dot_e, &p_rc, t, effs2, open_both, &mut |t, mu_t| {
                zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
            })
            .inspect_err(|_| {
                crate::gpu_ntt::clear_msc_input_claim();
                crate::gpu_ntt::clear_msc_atoms();
            })?;
        let (dot_a, p2_a) = match (run2.a_final, run2.b_final) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("dsoftmax_port: term2 finals not opened".into()),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &[dot_a, p2_a]);

        let c1 = E::from(1u64 << n_b) * run1.eps.inverse().ok_or("dsoftmax_port: eps1 zero")?;
        let c2 = E::from(1u64 << nrv) * run2.eps.inverse().ok_or("dsoftmax_port: eps2 zero")?;
        let phi1 = eq_at(&sub_pt, &run1.point) * p1_a * gp1_a;
        let phi2 = eq_at(sub_r, &run2.point) * dot_a * p2_a;
        let b1 = round_block_terms(oracle, &run1.point, &g1.degs, &g1.block_offsets)?;
        let b2 = round_block_terms(oracle, &run2.point, &g2.degs, &g2.block_offsets)?;
        push_scaled_terms(&mut comb_terms, &b1, w_b * c1);
        push_scaled_terms(&mut comb_terms, &b2, E::zero() - w_b * c2);
        comb_rhs += w_b * (c1 * (run1.v - run1.eps * phi1) - c2 * (run2.v - run2.eps * phi2));

        // Form-(b) dot binding on `(P_b, grad_P_b)` via `eq([1/2; ncv] || pt2)` on device.
        let dot_term = home_scalar_lin_term(oracle, g2.scalar_offsets[0], kappa_at(run2.point[nrv - 1]))?;
        let inv_bcols = inv_pow2(ncv)?;
        let dot_target = dot_a * inv_bcols;
        let mut eq_dot_pt = Vec::with_capacity(n_b);
        eq_dot_pt.resize(ncv, half);
        eq_dot_pt.extend_from_slice(&run2.point);
        let eq_dot_dev = p.eq_ext_resident(&eq_dot_pt);

        let mut gd = sink.next_unit("bwd_dsoftmax_dot", oracle, &degs_b, &[oracle, oracle])?;
        crate::gpu_ntt::set_msc_input_claim(dot_target);
        crate::gpu_ntt::set_msc_atoms_at(
            "dsm_dot",
            vec![
                crate::gpu_ntt::MscAtom { t: (n_b - 1) as u32, op: 1, m: gd.home_scalars[0] },
                crate::gpu_ntt::MscAtom { t: (n_b - 2) as u32, op: 2, m: gd.home_scalars[1] },
            ],
        );
        let effs_d = std::mem::take(&mut gd.effs);
        let run_d = p
            .sumcheck3_resident_masked_d(&eq_dot_dev, &p_e, &gp_e, t, effs_d, open_both, &mut |t, mu_t| {
                zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
            })
            .inspect_err(|_| {
                crate::gpu_ntt::clear_msc_input_claim();
                crate::gpu_ntt::clear_msc_atoms();
            })?;
        let (pd_a, gpd_a) = match (run_d.a_final, run_d.b_final) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("dsoftmax_port: dot_check finals not opened".into()),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &[pd_a, gpd_a]);

        let mut dot_terms = round_block_terms(oracle, &run_d.point, &gd.degs, &gd.block_offsets)?;
        let mut dot_edge = dot_term;
        dot_edge.coef *= run_d.eps * inv_bcols * inv_pow2(n_b)?;
        dot_terms.push(dot_edge);
        let phi_d = eq_at(&eq_dot_pt, &run_d.point) * pd_a * gpd_a;
        let dot_closing = LinClaim { terms: dot_terms, value: run_d.v - run_d.eps * phi_d }.canonical();
        check_claim_oracle(oracle, &dot_closing, "bwd_dsoftmax_dot")?;
        sink.push_closing(oracle, dot_closing);

        let p2_local: Vec<E> = sub_c.iter().chain(&run2.point).copied().collect();
        p_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &run1.point), value: p1_a },
            home_scalar_lin_term(oracle, g1.scalar_offsets[0], kappa_at(run1.point[n_b - 1]))?,
        ));
        p_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &p2_local), value: p2_a },
            home_scalar_lin_term(oracle, g2.scalar_offsets[1], kappa_at(run2.point[nrv - 2]))?,
        ));
        p_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &run_d.point), value: pd_a },
            home_scalar_lin_term(oracle, gd.scalar_offsets[0], kappa_at(run_d.point[n_b - 1]))?,
        ));
        gp_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &run1.point), value: gp1_a },
            home_scalar_lin_term(oracle, g1.scalar_offsets[1], kappa_at(run1.point[n_b - 2]))?,
        ));
        gp_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &run_d.point), value: gpd_a },
            home_scalar_lin_term(oracle, gd.scalar_offsets[1], kappa_at(run_d.point[n_b - 2]))?,
        ));

        block_proofs.push(DsoftmaxBlockProof {
            blk,
            term1: MaskedPort { mu_t: run1.mu_t, rounds: run1.rounds, finals: vec![p1_a, gp1_a] },
            term2: MaskedPort { mu_t: run2.mu_t, rounds: run2.rounds, finals: vec![dot_a, p2_a] },
            dot_check: MaskedPort { mu_t: run_d.mu_t, rounds: run_d.rounds, finals: vec![pd_a, gpd_a] },
        });
    }

    let comb_closing = LinClaim { terms: comb_terms, value: comb_rhs }.canonical();
    check_claim_oracle(oracle, &comb_closing, "bwd_dsoftmax_comb")?;
    sink.push_closing(oracle, comb_closing);

    let (p_claim, p_batch_opt) = batch_bwd_port(
        p, p_full, 2 * n_s_vars, &p_claims, "bwd_dsoftmax_p_batch", oracle, sink, t,
    )?;
    let (gp_claim, gp_batch_opt) = batch_bwd_port(
        p, grad_p_full, 2 * n_s_vars, &gp_claims, "bwd_dsoftmax_gp_batch", oracle, sink, t,
    )?;

    Ok((
        gp_claim,
        p_claim,
        DsoftmaxPortProof {
            blocks: block_proofs,
            p_batch: p_batch_opt.ok_or("dsoftmax_port: expected P batch")?,
            grad_p_batch: gp_batch_opt.ok_or("dsoftmax_port: expected grad_P batch")?,
        },
    ))
}

// ---------------------------------------------------------------------------
// 10. rope_vjp_port (reuses rope_masked with swapped sin table S'[i] = S[i^1])
// ---------------------------------------------------------------------------

/// Masked RoPE VJP port unit: `grad_x = R^T(grad_y)` where
/// `grad_x[i] = c[i] * grad_y[i] + s[i ^ 1] * grad_y[i ^ 1]`.
///
/// Reuses [`super::rope_masked::rope_masked_with`] directly with `swap_lsb(s)`,
/// keeping `grad_y` resident on device (zero host copy).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rope_vjp_port(
    p: &mut GpuPipeline,
    grad_y: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_vars: usize,
    grad_x_claim: &MaskedClaim,
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MaskedPort), String> {
    require_device_base(grad_y, site);
    let s_vjp = zkml_reduction::stark::attn::backward_ext::swap_lsb(s);
    let degs = super::rope_masked::rope_masked_degs(n_vars);
    let mut grant = sink.next_unit(site, oracle, &degs, &[oracle])?;
    if grad_x_claim.is_masked() {
        crate::gpu_ntt::set_msc_input_claim(grad_x_claim.claim.value);
    }
    let effs = std::mem::take(&mut grant.effs);
    let (out, run) = super::rope_masked::rope_masked_with(
        p,
        grad_y,
        c,
        &s_vjp,
        n_vars,
        &grad_x_claim.claim,
        t,
        effs,
        grant.home_scalars[0],
    )
    .inspect_err(|_| {
        crate::gpu_ntt::clear_msc_input_claim();
        crate::gpu_ntt::clear_msc_atoms();
    })?;

    let w_final = run.b_final.ok_or_else(|| format!("rope_vjp_port({site}): missing public weight final"))?;
    let mut terms = round_block_terms(oracle, &run.point, &grant.degs, &grant.block_offsets)?;
    if grad_x_claim.is_masked() {
        let scale = run.eps * inv_pow2(n_vars)?;
        push_scaled_terms(&mut terms, &grad_x_claim.mask_terms, scale);
    }
    let phi = w_final * out.claim.value;
    let closing = LinClaim { terms, value: run.v - run.eps * phi }.canonical();
    check_claim_oracle(oracle, &closing, site)?;
    sink.push_closing(oracle, closing);

    let gy_term = home_scalar_lin_term(oracle, grant.scalar_offsets[0], kappa_at(run.point[n_vars - 1]))?;
    Ok((MaskedClaim::masked(out.claim, gy_term), out.masked))
}

// ---------------------------------------------------------------------------
// 11. Stage B.2: Wire Converters, Raised Degree-3 W-DS, Eval Bridge, Causal Split
// ---------------------------------------------------------------------------

#[cfg(feature = "field_k3")]
/// Convert a [`MaskedPort`] into wire v2 [`WireMaskedUnit`].
pub fn wire_unit_from_masked_port(p: &MaskedPort) -> WireMaskedUnit {
    WireMaskedUnit {
        mu_t: p.mu_t,
        round_polys: p.rounds.clone(),
        finals: p.finals.clone(),
    }
}

#[cfg(feature = "field_k3")]
/// Convert a raised backward weight-DS [`MscRaisedProof`] into wire v2 [`WireRaisedWds`].
pub fn wire_raised_wds(p: &MscRaisedProof<E>) -> WireRaisedWds {
    WireRaisedWds {
        mu_t: p.mu_t,
        rounds: p.rounds.clone(),
        a: p.a,
    }
}

/// Degree table for a 1-atom raised unit (`[2; n_vars - 1] ++ [3]`, used by raised W-DS and `eval_bridge_ds`).
pub fn raised_single_atom_degs(n_vars: usize) -> Result<Vec<usize>, String> {
    if n_vars == 0 {
        return Err("bwd_masked: raised unit requires n_vars >= 1".into());
    }
    let mut degs = vec![2usize; n_vars];
    degs[n_vars - 1] = 3;
    Ok(degs)
}

/// Raised degree-3 masked backward input matmul (dgrad, Stage B.2 spec 2.5, closes R-05):
/// `grad_in = grad_out * W^T` where `W` lives on oracle 5 at `w_slot` (`dm x v`, row-major).
///
/// Runs round `k - 1` raised to degree 3 via [`super::masked_weight_ds_raised`] drawing masks
/// from `bwd_space(BwdSpaceKind::WdsBwd)` (`2051`), returning a **masked** `grad_out` claim
/// backed by a home scalar in `out_oracle` (Layer `l` Oracle 1 `R_S` for layer W-DS, Oracle 6
/// for Head `unembed_t`) and an [`MscRaisedProof`] that verifies 100% against
/// `zkml_reduction::fasr_next::msc::verify_instance_raised`. Never calls `MaskedClaim::clear`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_bt_w_raised(
    p: &mut GpuPipeline,
    grad_out: &DeviceResident<B>,
    w: &DeviceResident<B>,
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &MaskedClaim,
    w_slot: SlotDesc,
    site: &'static str,
    layer: Option<u32>,
    head: u32,
    out_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, MscRaisedProof<E>), String> {
    require_device_base(grad_out, "matmul_reduce_bt_w_raised.grad_out");
    require_device_base(w, "matmul_reduce_bt_w_raised.w");
    let (s, v, dm) = (1usize << n_s_vars, 1usize << n_v_vars, 1usize << n_w_row_vars);
    if grad_out.len() != s * v || w.len() != dm * v {
        return Err(format!("matmul_reduce_bt_w_raised({site}): buffer shape mismatch"));
    }
    if grad_in_claim.claim.point.len() != n_w_row_vars + n_s_vars {
        return Err(format!("matmul_reduce_bt_w_raised({site}): grad_in point arity mismatch"));
    }
    if w_slot.log_size as usize != n_v_vars + n_w_row_vars {
        return Err(format!(
            "matmul_reduce_bt_w_raised({site}): oracle-5 slot log_size {} != {}",
            w_slot.log_size,
            n_v_vars + n_w_row_vars
        ));
    }

    let (r_k, r_i) = grad_in_claim.claim.point.split_at(n_w_row_vars);
    let f = p.restrict_dev_point(grad_out, r_i, s, v, true);
    let g = p.restrict_dev_point(w, r_k, dm, v, true);
    let rk: Vec<E> = r_k.to_vec();

    let out_scal = sink.next_wds_out_scalar(site, out_oracle)?;
    let run = super::masked_weight_ds_raised(
        p,
        &f,
        &g,
        t,
        site,
        layer,
        head,
        w_slot.offset,
        w_slot.log_size,
        &|j_pt: &[E]| j_pt.iter().chain(&rk).copied().collect(),
        grad_in_claim.is_masked().then_some(grad_in_claim.claim.value),
        &grad_in_claim.mask_terms,
        out_scal.value,
    )?;
    debug_assert_eq!(
        run.mu, grad_in_claim.claim.value,
        "matmul_reduce_bt_w_raised({site}): must discharge incoming grad_in claim"
    );

    let go_point: Vec<E> = run.point.iter().chain(r_i).copied().collect();
    let out_term = home_scalar_lin_term(out_oracle, out_scal.offset, run.kappa)?;
    let out_claim = MaskedClaim::masked(
        EvalClaim { point: go_point, value: run.proof.a },
        out_term,
    );
    Ok((out_claim, run.proof))
}

/// Device-free CPU reference for one raised degree-3 backward weight-DS instance
/// (`degs = [2; k - 1] ++ [3]`), twin of [`matmul_reduce_bt_w_raised`] and verified
/// directly against `zkml_reduction::fasr_next::msc::verify_instance_raised`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_bt_w_raised_cpu_ref<Ch: zkml_reduction::fasr_next::fs::FsChain>(
    f_vals: &[E],
    g_vals: &[E],
    effs: Vec<Vec<E>>,
    first_round: u64,
    msc_base: u64,
    w_offset: u64,
    w_log: u32,
    w_point: &dyn Fn(&[E]) -> Vec<E>,
    grad_in_claim: &MaskedClaim,
    input_delta: E,
    out_home_scalar: E,
    out_oracle: u32,
    out_scalar_offset: u64,
    ch: &mut Ch,
) -> Result<(MaskedClaim, MscRaisedProof<E>, LinClaim<E>), String> {
    use zkml_reduction::fasr_next::field::interp_at;
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::msc::{BLOCK_CELLS, NAME_BOOLEAN_T};
    use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
    use zkml_reduction::skel::msc_prove::MaskedSc;

    let n = f_vals.len();
    if n == 0 || !n.is_power_of_two() || g_vals.len() != n {
        return Err("matmul_reduce_bt_w_raised_cpu_ref: length mismatch".into());
    }
    let k = n.trailing_zeros() as usize;
    let degs = raised_single_atom_degs(k)?;
    let inv_2k = E::from(1u64 << k).inverse().ok_or("2^-k not invertible")?;
    let shift = input_delta * inv_2k;

    let mu_t = MaskedSc::<E>::mu_t_d(&effs);
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = E::challenge(ch, MSC_EPS);
    let mut sc = MaskedSc::new_d(&degs, effs, eps)?;

    let (mut ff, mut gg) = (f_vals.to_vec(), g_vals.to_vec());
    let (mut rounds, mut pt, mut v) = (Vec::with_capacity(k), Vec::with_capacity(k), E::zero());
    for (j, &d) in degs.iter().enumerate() {
        let half = ff.len() / 2;
        let rest = E::from(1u64 << (k - j - 1));
        let gv: Vec<E> = (0..=d as u64)
            .map(|t_idx| {
                let tt = E::from(t_idx);
                let mut s = E::zero();
                for p in 0..half {
                    let mut a = ff[2 * p] + tt * (ff[2 * p + 1] - ff[2 * p]);
                    if j + 1 == k {
                        a += out_home_scalar * tt * (E::one() - tt);
                    }
                    s += a * (gg[2 * p] + tt * (gg[2 * p + 1] - gg[2 * p]));
                }
                s + shift * rest
            })
            .collect();
        let h = sc.round_d(&gv)?;
        let wire = MaskedSc::<E>::form_b(&h)?;
        absorb_ext(ch, SC_ROUND, &wire);
        let r = E::challenge(ch, SC_CH);
        v = interp_at(&h, r).ok_or("interp_at failed")?;
        sc.fold(r);
        ff = (0..half).map(|p| ff[2 * p] + r * (ff[2 * p + 1] - ff[2 * p])).collect();
        gg = (0..half).map(|p| gg[2 * p] + r * (gg[2 * p + 1] - gg[2 * p])).collect();
        rounds.push(wire);
        pt.push(r);
    }

    let kappa = kappa_at(pt[k - 1]);
    if kappa.is_zero() {
        return Err(NAME_BOOLEAN_T.into());
    }
    let a = ff[0] + out_home_scalar * kappa;
    absorb_ext(ch, SC_FINALS, &[a]);

    let offs: Vec<u64> = (0..k as u64).map(|j| msc_base + BLOCK_CELLS * (first_round + j)).collect();
    let mut closing = MaskedSc::<E>::closing_d(eps, &pt, a, v, &degs, &offs, w_offset, w_log, w_point)?;
    if !grad_in_claim.mask_terms.is_empty() {
        let scale = eps * inv_2k;
        for t_in in &grad_in_claim.mask_terms {
            closing.terms.push(LinTerm { coef: scale * t_in.coef, ..t_in.clone() });
        }
        closing = closing.canonical();
    }
    let out_term = home_scalar_lin_term(out_oracle, out_scalar_offset, kappa)?;
    let out_claim = MaskedClaim::masked(EvalClaim { point: pt, value: a }, out_term);
    let proof = MscRaisedProof { mu_t, rounds, a };
    Ok((out_claim, proof, closing))
}

/// Proof record for one masked inter-layer `eval_bridge` unit (`16` rounds at Nano,
/// `degs = [2; n_vars - 1] ++ [3]`, `1` final), connecting Layer `l` Oracle 1 and
/// Oracle 6 `grad_x_l` without revealing `grad_x_l(rho)`.
#[derive(Clone, Debug)]
pub struct EvalBridgeProof {
    pub rho: Vec<E>,
    pub unit: MaskedPort,
}

#[cfg(feature = "field_k3")]
impl EvalBridgeProof {
    /// Convert to wire v2 [`WireMaskedUnit`] for `M1BwdChainPayload::aux_units`.
    pub fn to_wire(&self) -> WireMaskedUnit {
        wire_unit_from_masked_port(&self.unit)
    }
}

/// Masked `16`-round (`n_vars = ls + nm`) inter-layer bridge unit (`eval_bridge_read_l` /
/// `eval_bridge_write_l`): connects Layer `l` Oracle 1 (`grad_x`) to Oracle 6 (`o6_slot`)
/// at point `rho` with `degs = [2; n_vars - 1] ++ [3]`, `set_msc_input_claim(0)`,
/// `O_end` closing `(-eps * 2^-k) * grad_x(rho) + round_blocks = v - eps * eq(rho, pt) * A`,
/// and a masked Layer `l` output claim `A = grad_x(pt) + m * kappa(pt_{k-1})` in `layer_oracle`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn eval_bridge_ds(
    p: &mut GpuPipeline,
    grad_x: &DeviceResident<B>,
    n_vars: usize,
    rho: &[E],
    o6_slot: SlotDesc,
    site: &'static str,
    layer_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, EvalBridgeProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::msc::NAME_BOOLEAN_T;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(grad_x, "eval_bridge_ds.grad_x");
    let n = 1usize << n_vars;
    if grad_x.len() != n || rho.len() != n_vars || o6_slot.log_size as usize != n_vars {
        return Err(format!("eval_bridge_ds({site}): shape mismatch"));
    }

    let degs = raised_single_atom_degs(n_vars)?;
    let mut grant = sink.next_unit(site, ORACLE_BOUNDARY, &degs, &[layer_oracle])?;
    let gx_e = p.lift_ext_resident(grad_x);
    let eq_e = p.eq_ext_resident(rho);

    crate::gpu_ntt::set_msc_input_claim(E::zero());
    crate::gpu_ntt::set_msc_atoms_at(
        site,
        vec![crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 0, m: grant.home_scalars[0] }],
    );
    let effs = std::mem::take(&mut grant.effs);
    let run = p
        .sumcheck_resident_masked_d(&gx_e, &eq_e, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            crate::gpu_ntt::clear_msc_input_claim();
            crate::gpu_ntt::clear_msc_atoms();
        })?;
    let kappa = kappa_at(run.point[n_vars - 1]);
    if kappa.is_zero() {
        return Err(format!("{NAME_BOOLEAN_T}: eval_bridge_ds({site}) boolean last challenge"));
    }
    let a = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a]);

    let inv_2k = inv_pow2(n_vars)?;
    let o6_term = LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: o6_slot.offset,
        log_size: o6_slot.log_size,
        point: rho.to_vec(),
        coef: E::zero() - run.eps * inv_2k,
    };
    let mut terms = round_block_terms(ORACLE_BOUNDARY, &run.point, &grant.degs, &grant.block_offsets)?;
    terms.push(o6_term);
    let rhs = run.v - run.eps * eq_at(rho, &run.point) * a;
    let closing = LinClaim { terms, value: rhs }.canonical();
    check_claim_oracle(ORACLE_BOUNDARY, &closing, site)?;
    sink.push_closing(ORACLE_BOUNDARY, closing);

    let out_term = home_scalar_lin_term(layer_oracle, grant.scalar_offsets[0], kappa)?;
    let out_claim = MaskedClaim::masked(EvalClaim { point: run.point, value: a }, out_term);
    let proof = EvalBridgeProof {
        rho: rho.to_vec(),
        unit: MaskedPort { mu_t: run.mu_t, rounds: run.rounds, finals: vec![a] },
    };
    Ok((out_claim, proof))
}

/// [`eval_bridge_ds`] squeezing fresh `rho` on demand from `t` under `tv/ds_rho`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn eval_bridge_ds_on_demand(
    p: &mut GpuPipeline,
    grad_x: &DeviceResident<B>,
    n_vars: usize,
    o6_slot: SlotDesc,
    site: &'static str,
    layer_oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MaskedClaim, EvalBridgeProof), String> {
    use zkml_reduction::fasr_next::fs::challenges;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::v4v::bwd::DS_RHO;
    let rho = challenges::<E, _>(&mut TView::new(t), DS_RHO, n_vars);
    eval_bridge_ds(p, grad_x, n_vars, &rho, o6_slot, site, layer_oracle, sink, t)
}

/// Device-free CPU reference for [`eval_bridge_ds`], producing the exact Oracle-6 closing
/// `LinClaim`, masked Layer `l` output `MaskedClaim`, and [`EvalBridgeProof`].
#[allow(clippy::too_many_arguments)]
pub fn eval_bridge_ds_cpu_ref<Ch: zkml_reduction::fasr_next::fs::FsChain>(
    grad_x: &[E],
    rho: &[E],
    o6_slot: SlotDesc,
    effs: Vec<Vec<E>>,
    block_offsets: &[u64],
    out_home_scalar: E,
    layer_oracle: u32,
    out_scalar_offset: u64,
    ch: &mut Ch,
) -> Result<(MaskedClaim, EvalBridgeProof, LinClaim<E>), String> {
    use zkml_reduction::fasr_next::field::interp_at;
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::msc::NAME_BOOLEAN_T;
    use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
    use zkml_reduction::skel::msc_prove::MaskedSc;

    let k = rho.len();
    let n = 1usize << k;
    if grad_x.len() != n || block_offsets.len() != k || o6_slot.log_size as usize != k {
        return Err("eval_bridge_ds_cpu_ref: shape mismatch".into());
    }
    let degs = raised_single_atom_degs(k)?;
    let eq_vals = eq_weights_ext(rho);
    let truth: E = grad_x.iter().zip(&eq_vals).fold(E::zero(), |acc, (&a, &b)| acc + a * b);
    let inv_2k = E::from(1u64 << k).inverse().ok_or("2^-k not invertible")?;
    let shift = (E::zero() - truth) * inv_2k;

    let mu_t = MaskedSc::<E>::mu_t_d(&effs);
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = E::challenge(ch, MSC_EPS);
    let mut sc = MaskedSc::new_d(&degs, effs, eps)?;

    let (mut ff, mut gg) = (grad_x.to_vec(), eq_vals);
    let (mut rounds, mut pt, mut v) = (Vec::with_capacity(k), Vec::with_capacity(k), E::zero());
    for (j, &d) in degs.iter().enumerate() {
        let half = ff.len() / 2;
        let rest = E::from(1u64 << (k - j - 1));
        let gv: Vec<E> = (0..=d as u64)
            .map(|t_idx| {
                let tt = E::from(t_idx);
                let mut s = E::zero();
                for p in 0..half {
                    let mut a = ff[2 * p] + tt * (ff[2 * p + 1] - ff[2 * p]);
                    if j + 1 == k {
                        a += out_home_scalar * tt * (E::one() - tt);
                    }
                    s += a * (gg[2 * p] + tt * (gg[2 * p + 1] - gg[2 * p]));
                }
                s + shift * rest
            })
            .collect();
        let h = sc.round_d(&gv)?;
        let wire = MaskedSc::<E>::form_b(&h)?;
        absorb_ext(ch, SC_ROUND, &wire);
        let r = E::challenge(ch, SC_CH);
        v = interp_at(&h, r).ok_or("interp_at failed")?;
        sc.fold(r);
        ff = (0..half).map(|p| ff[2 * p] + r * (ff[2 * p + 1] - ff[2 * p])).collect();
        gg = (0..half).map(|p| gg[2 * p] + r * (gg[2 * p + 1] - gg[2 * p])).collect();
        rounds.push(wire);
        pt.push(r);
    }
    let kappa = kappa_at(pt[k - 1]);
    if kappa.is_zero() {
        return Err(NAME_BOOLEAN_T.into());
    }
    let a = ff[0] + out_home_scalar * kappa;
    absorb_ext(ch, SC_FINALS, &[a]);

    let mut terms = round_block_terms(ORACLE_BOUNDARY, &pt, &degs, block_offsets)?;
    terms.push(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: o6_slot.offset,
        log_size: o6_slot.log_size,
        point: rho.to_vec(),
        coef: E::zero() - eps * inv_2k,
    });
    let rhs = v - eps * eq_at(rho, &pt) * a;
    let closing = LinClaim { terms, value: rhs }.canonical();
    let out_term = home_scalar_lin_term(layer_oracle, out_scalar_offset, kappa)?;
    let out_claim = MaskedClaim::masked(EvalClaim { point: pt, value: a }, out_term);
    let proof = EvalBridgeProof {
        rho: rho.to_vec(),
        unit: MaskedPort { mu_t, rounds, finals: vec![a] },
    };
    Ok((out_claim, proof, closing))
}

/// For an `S x dh` matrix (`[r_d || r_s]` layout) partitioned into disjoint causal row blocks
/// `blk = (nrv, _ncv, row_lo)`, return `(block_pt = [r_d || r_s[0..nrv]], row_weight)`.
/// Exact identity: `M(r_d, r_s) == sum_b w_b * M_b(block_pt_b)`.
pub fn causal_row_block_subpoint(
    n_s_vars: usize,
    n_d_vars: usize,
    blk: (usize, usize, usize),
    full_pt: &[E],
) -> (Vec<E>, E) {
    let (nrv, _ncv, row_lo) = blk;
    assert_eq!(full_pt.len(), n_d_vars + n_s_vars, "causal_row_block_subpoint arity");
    let (r_d, r_s) = full_pt.split_at(n_d_vars);
    let one = E::one();
    let mut sub = Vec::with_capacity(n_d_vars + nrv);
    sub.extend_from_slice(r_d);
    sub.extend_from_slice(&r_s[..nrv]);
    let mut w = one;
    for (b, &x) in r_s[nrv..].iter().enumerate() {
        w *= if (row_lo >> (nrv + b)) & 1 == 1 { x } else { one - x };
    }
    (sub, w)
}

/// Lift a block-local `[r_d || r_row_local]` (`n_d_vars + nrv`) point to a full `S x dh` point
/// (`n_d_vars + n_s_vars`) by placing `row_lo`'s fixed high bits in `nrv..n_s_vars`.
pub fn lift_row_block_point(
    n_s_vars: usize,
    n_d_vars: usize,
    blk: (usize, usize, usize),
    local_pt: &[E],
) -> Vec<E> {
    let (nrv, _ncv, row_lo) = blk;
    assert_eq!(local_pt.len(), n_d_vars + nrv, "lift_row_block_point arity");
    let (r_d, r_row) = local_pt.split_at(n_d_vars);
    let (zero, one) = (E::zero(), E::one());
    let mut pt = Vec::with_capacity(n_d_vars + n_s_vars);
    pt.extend_from_slice(r_d);
    pt.extend_from_slice(r_row);
    pt.extend((nrv..n_s_vars).map(|b| if (row_lo >> b) & 1 == 1 { one } else { zero }));
    pt
}

/// For a `2^ncv x dh` prefix slice (`rows 0..2^ncv`) of an `S x dh` matrix, return
/// `(prefix_pt = [r_d || r_s[0..ncv]], prefix_weight = prod_{b=ncv..ns} (1 - r_s[b]))`.
pub fn causal_col_prefix_subpoint(
    n_s_vars: usize,
    n_d_vars: usize,
    ncv: usize,
    full_pt: &[E],
) -> (Vec<E>, E) {
    assert_eq!(full_pt.len(), n_d_vars + n_s_vars, "causal_col_prefix_subpoint arity");
    let (r_d, r_s) = full_pt.split_at(n_d_vars);
    let one = E::one();
    let mut sub = Vec::with_capacity(n_d_vars + ncv);
    sub.extend_from_slice(r_d);
    sub.extend_from_slice(&r_s[..ncv]);
    let w = r_s[ncv..].iter().fold(one, |acc, &x| acc * (one - x));
    (sub, w)
}

/// Lift a prefix-local `[r_d || r_col_local]` (`n_d_vars + ncv`) point to a full `S x dh` point
/// (`n_d_vars + n_s_vars`) by zero-padding high row bits `ncv..n_s_vars`.
pub fn lift_col_prefix_point(
    n_s_vars: usize,
    n_d_vars: usize,
    ncv: usize,
    local_pt: &[E],
) -> Vec<E> {
    assert_eq!(local_pt.len(), n_d_vars + ncv, "lift_col_prefix_point arity");
    let mut pt = Vec::with_capacity(n_d_vars + n_s_vars);
    pt.extend_from_slice(local_pt);
    pt.resize(n_d_vars + n_s_vars, E::zero());
    pt
}

/// Zero-reveal masked row-block split of a claim on `S x dh` across `causal_blocks(ns, nd)`
/// using home scalars in `oracle`: `Y(r_d, r_s) = sum_b w_b * Y_b(r_d, r_s[0..nrv])`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn split_row_blocks_port(
    p: &mut GpuPipeline,
    row_blocks: &[(&DeviceResident<B>, (usize, usize, usize))],
    n_s_vars: usize,
    n_d_vars: usize,
    y_claim: &MaskedClaim,
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(Vec<MaskedClaim>, SplitPortProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    let grants = sink.next_split_scalars(site, oracle, row_blocks.len())?;
    let mut masked_legs = Vec::with_capacity(row_blocks.len());
    let mut out_claims = Vec::with_capacity(row_blocks.len());
    let mut terms = Vec::with_capacity(row_blocks.len() + y_claim.mask_terms.len());
    let mut weighted_a_sum = E::zero();

    for (i, &(blk_buf, blk)) in row_blocks.iter().enumerate() {
        let (sub_pt, w_b) = causal_row_block_subpoint(n_s_vars, n_d_vars, blk, &y_claim.claim.point);
        let mut v_i = device_eval_secret(p, blk_buf, &sub_pt, site);
        let a_i = v_i + grants[i].value;
        unsafe { std::ptr::write_volatile(&mut v_i as *mut E, E::zero()) };
        masked_legs.push(a_i);
        weighted_a_sum += w_b * a_i;

        terms.push(home_scalar_lin_term(oracle, grants[i].offset, w_b)?);
        out_claims.push(MaskedClaim::masked(
            EvalClaim { point: sub_pt, value: a_i },
            home_scalar_lin_term(oracle, grants[i].offset, E::one())?,
        ));
    }
    absorb_ext(&mut TView::new(t), SC_FINALS, &masked_legs);

    let neg_one = E::zero() - E::one();
    push_scaled_terms(&mut terms, &y_claim.mask_terms, neg_one);
    let closing = LinClaim { terms, value: weighted_a_sum - y_claim.claim.value }.canonical();
    check_claim_oracle(oracle, &closing, site)?;
    sink.push_closing(oracle, closing.clone());
    Ok((out_claims, SplitPortProof { masked_legs, closing: Some(closing) }))
}

/// Zero-reveal masked prefix-block split of `grad_k_contrib = sum_b pad_to_S(grad_k_contrib_b)`
/// across `causal_blocks(ns, nd)` in `oracle`: `Y(r_d, r_s) = sum_b w_col(b) * Y_b(r_d, r_s[0..ncv])`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn split_col_prefix_blocks_port(
    p: &mut GpuPipeline,
    prefix_blocks: &[(&DeviceResident<B>, (usize, usize, usize))],
    n_s_vars: usize,
    n_d_vars: usize,
    y_claim: &MaskedClaim,
    site: &'static str,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(Vec<MaskedClaim>, SplitPortProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    let grants = sink.next_split_scalars(site, oracle, prefix_blocks.len())?;
    let mut masked_legs = Vec::with_capacity(prefix_blocks.len());
    let mut out_claims = Vec::with_capacity(prefix_blocks.len());
    let mut terms = Vec::with_capacity(prefix_blocks.len() + y_claim.mask_terms.len());
    let mut weighted_a_sum = E::zero();

    for (i, &(blk_buf, blk)) in prefix_blocks.iter().enumerate() {
        let (_nrv, ncv, _row_lo) = blk;
        let (sub_pt, w_b) = causal_col_prefix_subpoint(n_s_vars, n_d_vars, ncv, &y_claim.claim.point);
        let mut v_i = device_eval_secret(p, blk_buf, &sub_pt, site);
        let a_i = v_i + grants[i].value;
        unsafe { std::ptr::write_volatile(&mut v_i as *mut E, E::zero()) };
        masked_legs.push(a_i);
        weighted_a_sum += w_b * a_i;

        terms.push(home_scalar_lin_term(oracle, grants[i].offset, w_b)?);
        out_claims.push(MaskedClaim::masked(
            EvalClaim { point: sub_pt, value: a_i },
            home_scalar_lin_term(oracle, grants[i].offset, E::one())?,
        ));
    }
    absorb_ext(&mut TView::new(t), SC_FINALS, &masked_legs);

    let neg_one = E::zero() - E::one();
    push_scaled_terms(&mut terms, &y_claim.mask_terms, neg_one);
    let closing = LinClaim { terms, value: weighted_a_sum - y_claim.claim.value }.canonical();
    check_claim_oracle(oracle, &closing, site)?;
    sink.push_closing(oracle, closing.clone());
    Ok((out_claims, SplitPortProof { masked_legs, closing: Some(closing) }))
}

/// Proof record for [`dsoftmax_port_per_block`], exporting one per-block `grad_P` batch
/// per causal block so `grad_av_1` runs per causal block (`16` units at Nano).
#[derive(Clone, Debug)]
pub struct DsoftmaxPerBlockProof {
    pub blocks: Vec<DsoftmaxBlockProof>,
    pub p_batch: MaskedPort,
    pub gp_block_batches: Vec<MaskedPort>,
}

/// [`dsoftmax_port`] variant for Stage B.2 chained layer port units: returns per-causal-block
/// `gp_block_claims` (`nrv + ncv` vars each) alongside the full `P` claim, keeping every
/// block's `dsoftmax` unit (`16` units = `4` heads x `4` blocks, `2` finals each) aligned
/// with `bwd_layer::bwd_port_units`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn dsoftmax_port_per_block(
    p: &mut GpuPipeline,
    p_full: &DeviceResident<B>,
    blocks_dev: &[CausalBlockBwd<'_>],
    n_s_vars: usize,
    n_dim_vars: usize,
    grad_z_claim: &MaskedClaim,
    oracle: u32,
    sink: &mut dyn BwdMaskSink,
    t: &mut Transcript,
) -> Result<(Vec<MaskedClaim>, MaskedClaim, DsoftmaxPerBlockProof), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    require_device_base(p_full, "dsoftmax_port_per_block.p_full");
    let expected_blocks = causal_blocks(n_s_vars, n_dim_vars);
    if blocks_dev.len() != expected_blocks.len() {
        return Err(format!(
            "dsoftmax_port_per_block: got {} causal blocks, expected {}",
            blocks_dev.len(),
            expected_blocks.len()
        ));
    }
    if grad_z_claim.claim.point.len() != 2 * n_s_vars {
        return Err("dsoftmax_port_per_block: grad_z point arity mismatch".into());
    }

    let half = E::from(2u64).inverse().ok_or("dsoftmax_port_per_block: 2 not invertible")?;
    let open_both = crate::gpu_ntt::Sc3Open { a: true, b: true };

    let mut comb_terms = grad_z_claim.mask_terms.clone();
    let mut comb_rhs = grad_z_claim.claim.value;
    let mut p_claims = Vec::with_capacity(3 * expected_blocks.len());
    let mut gp_block_claims = Vec::with_capacity(expected_blocks.len());
    let mut gp_block_batches = Vec::with_capacity(expected_blocks.len());
    let mut block_proofs = Vec::with_capacity(expected_blocks.len());

    for (blk_in, &blk) in blocks_dev.iter().zip(&expected_blocks) {
        if blk_in.blk != blk {
            return Err(format!("dsoftmax_port_per_block: block {:?} != expected {:?}", blk_in.blk, blk));
        }
        require_device_base(blk_in.p_blk, "dsoftmax_port_per_block.p_blk");
        require_device_base(blk_in.grad_p_blk, "dsoftmax_port_per_block.grad_p_blk");
        require_device_base(blk_in.dot_blk, "dsoftmax_port_per_block.dot_blk");

        let (nrv, ncv, _row_lo) = blk;
        let (b_rows, b_cols) = (1usize << nrv, 1usize << ncv);
        let n_b = nrv + ncv;
        if blk_in.p_blk.len() != b_rows * b_cols
            || blk_in.grad_p_blk.len() != b_rows * b_cols
            || blk_in.dot_blk.len() != b_rows
        {
            return Err("dsoftmax_port_per_block: block buffer shape mismatch".into());
        }

        let (sub_pt, w_b) = block_subpoint(n_s_vars, blk, &grad_z_claim.claim.point);
        let (sub_c, sub_r) = sub_pt.split_at(ncv);

        let eq_sub = p.eq_ext_resident(&sub_pt);
        let eq_r = p.eq_ext_resident(sub_r);
        let p_e = p.lift_ext_resident(blk_in.p_blk);
        let gp_e = p.lift_ext_resident(blk_in.grad_p_blk);
        let dot_e = p.lift_ext_resident(blk_in.dot_blk);
        let p_rc = p.restrict_dev_point(blk_in.p_blk, sub_c, b_rows, b_cols, false);

        let degs_b = hadamard_masked_degs(n_b)?;
        let mut g1 = sink.next_unit("bwd_dsoftmax_t1", oracle, &degs_b, &[oracle, oracle])?;
        crate::gpu_ntt::set_msc_input_claim(E::zero());
        crate::gpu_ntt::set_msc_atoms_at(
            "dsm_t1",
            vec![
                crate::gpu_ntt::MscAtom { t: (n_b - 1) as u32, op: 1, m: g1.home_scalars[0] },
                crate::gpu_ntt::MscAtom { t: (n_b - 2) as u32, op: 2, m: g1.home_scalars[1] },
            ],
        );
        let effs1 = std::mem::take(&mut g1.effs);
        let run1 = p
            .sumcheck3_resident_masked_d(&eq_sub, &p_e, &gp_e, t, effs1, open_both, &mut |t, mu_t| {
                zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
            })
            .inspect_err(|_| {
                crate::gpu_ntt::clear_msc_input_claim();
                crate::gpu_ntt::clear_msc_atoms();
            })?;
        let (p1_a, gp1_a) = match (run1.a_final, run1.b_final) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("dsoftmax_port_per_block: term1 finals not opened".into()),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &[p1_a, gp1_a]);

        let degs_r = hadamard_masked_degs(nrv)?;
        let mut g2 = sink.next_unit("bwd_dsoftmax_t2", oracle, &degs_r, &[oracle, oracle])?;
        crate::gpu_ntt::set_msc_input_claim(E::zero());
        crate::gpu_ntt::set_msc_atoms_at(
            "dsm_t2",
            vec![
                crate::gpu_ntt::MscAtom { t: (nrv - 1) as u32, op: 1, m: g2.home_scalars[0] },
                crate::gpu_ntt::MscAtom { t: (nrv - 2) as u32, op: 2, m: g2.home_scalars[1] },
            ],
        );
        let effs2 = std::mem::take(&mut g2.effs);
        let run2 = p
            .sumcheck3_resident_masked_d(&eq_r, &dot_e, &p_rc, t, effs2, open_both, &mut |t, mu_t| {
                zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
            })
            .inspect_err(|_| {
                crate::gpu_ntt::clear_msc_input_claim();
                crate::gpu_ntt::clear_msc_atoms();
            })?;
        let (dot_a, p2_a) = match (run2.a_final, run2.b_final) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("dsoftmax_port_per_block: term2 finals not opened".into()),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &[dot_a, p2_a]);

        let c1 = E::from(1u64 << n_b) * run1.eps.inverse().ok_or("dsoftmax_port_per_block: eps1 zero")?;
        let c2 = E::from(1u64 << nrv) * run2.eps.inverse().ok_or("dsoftmax_port_per_block: eps2 zero")?;
        let phi1 = eq_at(&sub_pt, &run1.point) * p1_a * gp1_a;
        let phi2 = eq_at(sub_r, &run2.point) * dot_a * p2_a;
        let b1 = round_block_terms(oracle, &run1.point, &g1.degs, &g1.block_offsets)?;
        let b2 = round_block_terms(oracle, &run2.point, &g2.degs, &g2.block_offsets)?;
        push_scaled_terms(&mut comb_terms, &b1, w_b * c1);
        push_scaled_terms(&mut comb_terms, &b2, E::zero() - w_b * c2);
        comb_rhs += w_b * (c1 * (run1.v - run1.eps * phi1) - c2 * (run2.v - run2.eps * phi2));

        let dot_term = home_scalar_lin_term(oracle, g2.scalar_offsets[0], kappa_at(run2.point[nrv - 1]))?;
        let inv_bcols = inv_pow2(ncv)?;
        let dot_target = dot_a * inv_bcols;
        let mut eq_dot_pt = Vec::with_capacity(n_b);
        eq_dot_pt.resize(ncv, half);
        eq_dot_pt.extend_from_slice(&run2.point);
        let eq_dot_dev = p.eq_ext_resident(&eq_dot_pt);

        let mut gd = sink.next_unit("bwd_dsoftmax_dot", oracle, &degs_b, &[oracle, oracle])?;
        crate::gpu_ntt::set_msc_input_claim(dot_target);
        crate::gpu_ntt::set_msc_atoms_at(
            "dsm_dot",
            vec![
                crate::gpu_ntt::MscAtom { t: (n_b - 1) as u32, op: 1, m: gd.home_scalars[0] },
                crate::gpu_ntt::MscAtom { t: (n_b - 2) as u32, op: 2, m: gd.home_scalars[1] },
            ],
        );
        let effs_d = std::mem::take(&mut gd.effs);
        let run_d = p
            .sumcheck3_resident_masked_d(&eq_dot_dev, &p_e, &gp_e, t, effs_d, open_both, &mut |t, mu_t| {
                zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
            })
            .inspect_err(|_| {
                crate::gpu_ntt::clear_msc_input_claim();
                crate::gpu_ntt::clear_msc_atoms();
            })?;
        let (pd_a, gpd_a) = match (run_d.a_final, run_d.b_final) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("dsoftmax_port_per_block: dot_check finals not opened".into()),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &[pd_a, gpd_a]);

        let mut dot_terms = round_block_terms(oracle, &run_d.point, &gd.degs, &gd.block_offsets)?;
        let mut dot_edge = dot_term;
        dot_edge.coef *= run_d.eps * inv_bcols * inv_pow2(n_b)?;
        dot_terms.push(dot_edge);
        let phi_d = eq_at(&eq_dot_pt, &run_d.point) * pd_a * gpd_a;
        let dot_closing = LinClaim { terms: dot_terms, value: run_d.v - run_d.eps * phi_d }.canonical();
        check_claim_oracle(oracle, &dot_closing, "bwd_dsoftmax_dot")?;
        sink.push_closing(oracle, dot_closing);

        let p2_local: Vec<E> = sub_c.iter().chain(&run2.point).copied().collect();
        p_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &run1.point), value: p1_a },
            home_scalar_lin_term(oracle, g1.scalar_offsets[0], kappa_at(run1.point[n_b - 1]))?,
        ));
        p_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &p2_local), value: p2_a },
            home_scalar_lin_term(oracle, g2.scalar_offsets[1], kappa_at(run2.point[nrv - 2]))?,
        ));
        p_claims.push(MaskedClaim::masked(
            EvalClaim { point: block_point(n_s_vars, blk, &run_d.point), value: pd_a },
            home_scalar_lin_term(oracle, gd.scalar_offsets[0], kappa_at(run_d.point[n_b - 1]))?,
        ));

        let gp_blk_1 = MaskedClaim::masked(
            EvalClaim { point: run1.point.clone(), value: gp1_a },
            home_scalar_lin_term(oracle, g1.scalar_offsets[1], kappa_at(run1.point[n_b - 2]))?,
        );
        let gp_blk_d = MaskedClaim::masked(
            EvalClaim { point: run_d.point.clone(), value: gpd_a },
            home_scalar_lin_term(oracle, gd.scalar_offsets[1], kappa_at(run_d.point[n_b - 2]))?,
        );
        let (gp_b_claim, gp_b_batch) = batch_bwd_port(
            p,
            blk_in.grad_p_blk,
            n_b,
            &[gp_blk_1, gp_blk_d],
            "bwd_dsoftmax_gp_blk_batch",
            oracle,
            sink,
            t,
        )?;
        gp_block_claims.push(gp_b_claim);
        gp_block_batches.push(gp_b_batch.ok_or("dsoftmax_port_per_block: expected block gp batch")?);

        block_proofs.push(DsoftmaxBlockProof {
            blk,
            term1: MaskedPort { mu_t: run1.mu_t, rounds: run1.rounds, finals: vec![p1_a, gp1_a] },
            term2: MaskedPort { mu_t: run2.mu_t, rounds: run2.rounds, finals: vec![dot_a, p2_a] },
            dot_check: MaskedPort { mu_t: run_d.mu_t, rounds: run_d.rounds, finals: vec![pd_a, gpd_a] },
        });
    }

    let comb_closing = LinClaim { terms: comb_terms, value: comb_rhs }.canonical();
    check_claim_oracle(oracle, &comb_closing, "bwd_dsoftmax_comb")?;
    sink.push_closing(oracle, comb_closing);

    let (p_claim, p_batch_opt) = batch_bwd_port(
        p, p_full, 2 * n_s_vars, &p_claims, "bwd_dsoftmax_p_batch", oracle, sink, t,
    )?;

    Ok((
        gp_block_claims,
        p_claim,
        DsoftmaxPerBlockProof {
            blocks: block_proofs,
            p_batch: p_batch_opt.ok_or("dsoftmax_port_per_block: expected P batch")?,
            gp_block_batches,
        },
    ))
}

#[cfg(test)]
mod stage_b2_raised_tests {
    use super::*;
    use std::collections::HashMap;
    use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain};
    use zkml_reduction::fasr_next::msc::{
        self, check_rows, eval_term, CellSource, MscCtx, MscLayout, MscSpec, BLOCK_CELLS,
        NAME_DROP_RAISE,
    };
    use zkml_reduction::fasr_next::tags::MSC_ROOT6;
    use zkml_reduction::resident::reduce::masked_port::ORACLE_LAYER_MAIN;
    use zkml_reduction::skel::mask_slot::{
        layer_space, BWD_RB_BASE, BWD_RS_BASE_GROUP, NAME_MASK_REUSE, R_S_START,
    };
    use zkml_reduction::skel::msc_prove::{block_cells, cell_in_block, eff_from_block_d};

    #[derive(Default)]
    struct TestStore(HashMap<(u32, u64), B>);

    impl CellSource for TestStore {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            self.0.get(&(oracle, idx)).copied().unwrap_or(B::from(0u64))
        }
    }

    fn det_u64(tag: u64, idx: u64) -> u64 {
        let mut z = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(idx.wrapping_add(1));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % 0xFFFF_FFFF_0000_0001
    }

    fn det_ext(tag: u64) -> E {
        E::from_coords(&[
            B::from(det_u64(tag, 0)),
            B::from(det_u64(tag, 1)),
            B::from(det_u64(tag, 2)),
        ])
        .unwrap()
    }

    fn insert_scalar_cells(store: &mut TestStore, oracle: u32, offset: u64, val: E) {
        let c = val.coords();
        store.0.insert((oracle, offset), c[0]);
        store.0.insert((oracle, offset + 1), c[1]);
        store.0.insert((oracle, offset + 2), c[2]);
        store.0.insert((oracle, offset + 3), B::from(0u64));
    }

    #[test]
    fn matmul_reduce_bt_w_raised_verifies_and_catches_drop_raise() {
        const K: usize = 6; // Nano nd = 6 (wq_t / wk_t / wv_t)
        const FIRST: u64 = 12;
        const MSC_BASE: u64 = 2048;
        const IN_SCAL_OFF: u64 = 8192;
        const OUT_SCAL_OFF: u64 = R_S_START + 4 * BWD_RS_BASE_GROUP as u64;
        let n = 1usize << K;
        let degs = raised_single_atom_degs(K).unwrap();

        let mut store = TestStore::default();
        let f: Vec<E> = (0..n as u64).map(|i| E::from(det_u64(101, i))).collect();
        for i in 0..n as u64 {
            store.0.insert((ORACLE_MODEL, i), B::from(det_u64(202, i)));
        }
        let g: Vec<E> = (0..n as u64).map(|i| E::from_base(store.cell(ORACLE_MODEL, i))).collect();

        // Populate committed Oracle-6 W-DS round blocks (deg 2 for 0..K-2, deg 3 for K-1).
        let mut effs = Vec::with_capacity(K);
        for (j, &d) in degs.iter().enumerate() {
            let off = MSC_BASE + BLOCK_CELLS * (FIRST + j as u64);
            let mut blk = vec![B::from(0u64); block_cells(d).unwrap()];
            for coeff_idx in 0..=d {
                for t in 0..3 {
                    blk[cell_in_block(d, coeff_idx, t).unwrap()] =
                        B::from(det_u64(300 + j as u64, (3 * coeff_idx + t) as u64));
                }
            }
            for (idx, &v) in blk.iter().enumerate() {
                store.0.insert((ORACLE_BOUNDARY, off + idx as u64), v);
            }
            effs.push(eff_from_block_d::<E>(d, &blk).unwrap());
        }

        // Masked incoming claim (Oracle 6 input shift) + masked output home scalar (Layer O1).
        let m_in = det_ext(401);
        insert_scalar_cells(&mut store, ORACLE_BOUNDARY, IN_SCAL_OFF, m_in);
        let kappa_in = det_ext(402);
        let in_term = home_scalar_lin_term(ORACLE_BOUNDARY, IN_SCAL_OFF, kappa_in).unwrap();
        let delta = eval_term(&store, &in_term).unwrap();
        assert_eq!(delta, kappa_in * m_in);

        let truth = f.iter().zip(&g).fold(E::zero(), |s, (&a, &b)| s + a * b);
        let mu = truth + delta;
        let grad_in_claim = MaskedClaim::masked(EvalClaim { point: vec![], value: mu }, in_term.clone());

        let m_out = det_ext(501);
        insert_scalar_cells(&mut store, ORACLE_LAYER_MAIN, OUT_SCAL_OFF, m_out);

        let mut ch_p = Blake3Chain::new(b"b2-raised-wds-test", 0, E::FIELD_ID, &[0u8; 32]);
        ch_p.absorb(MSC_ROOT6, &[9u8; 32]);
        let (out_claim, proof, prover_closing) = matmul_reduce_bt_w_raised_cpu_ref(
            &f,
            &g,
            effs,
            FIRST,
            MSC_BASE,
            0,
            K as u32,
            &|pt: &[E]| pt.to_vec(),
            &grad_in_claim,
            delta,
            m_out,
            ORACLE_LAYER_MAIN,
            OUT_SCAL_OFF,
            &mut ch_p,
        )
        .unwrap();

        // Output claim MUST be masked (closes R-05, never MaskedClaim::clear).
        assert!(out_claim.is_masked(), "output claim must be masked");
        let f_at_pt = f
            .iter()
            .zip(&eq_weights_ext(&out_claim.claim.point))
            .fold(E::zero(), |s, (&a, &w)| s + a * w);
        let out_mask_val = eval_term(&store, &out_claim.mask_terms[0]).unwrap();
        assert_eq!(out_claim.claim.value, f_at_pt + out_mask_val);

        // Verify 100% against frozen msc::verify_instance_raised (0 mismatches).
        let mut ch_v = Blake3Chain::new(b"b2-raised-wds-test", 0, E::FIELD_ID, &[0u8; 32]);
        ch_v.absorb(MSC_ROOT6, &[9u8; 32]);
        let lay = MscLayout::test_slot(MSC_BASE, 512);
        let mut ctx = MscCtx::resumed(&mut ch_v, lay);
        let sp = MscSpec {
            first_round: FIRST,
            k: K,
            mu,
            w_offset: 0,
            w_log: K as u32,
            w_point: &|pt: &[E]| pt.to_vec(),
        };
        let vout = msc::verify_instance_raised(&mut ctx, &sp, &[in_term.clone()], &proof).unwrap();
        assert_eq!(vout.claim, prover_closing, "prover and verifier closing claims must match bit-for-bit");
        assert_eq!(vout.g, out_claim.claim.point);
        assert_eq!(vout.kappa, kappa_at(vout.g[K - 1]));
        assert!(check_rows(&store, &[vout.claim.clone()]).is_some(), "closing claim must hold on committed cells");

        // Positive control 1: planted drop-raise (truncate last round from 3 to 2) MUST fail with NAME_DROP_RAISE.
        let mut dropped = proof.clone();
        dropped.rounds[K - 1].truncate(2);
        let mut ch_drop = Blake3Chain::new(b"b2-raised-wds-test", 0, E::FIELD_ID, &[0u8; 32]);
        ch_drop.absorb(MSC_ROOT6, &[9u8; 32]);
        let mut ctx_drop = MscCtx::resumed(&mut ch_drop, lay);
        let err = msc::verify_instance_raised(&mut ctx_drop, &sp, &[in_term.clone()], &dropped).unwrap_err();
        assert!(err.contains(NAME_DROP_RAISE), "drop-raise control must fail with NAME_DROP_RAISE: {err}");

        // Positive control 2: sending clear activation final (forged `a = f(pt)`) fails check_rows.
        let mut clear_pf = proof.clone();
        clear_pf.a = f_at_pt;
        let mut ch_clr = Blake3Chain::new(b"b2-raised-wds-test", 0, E::FIELD_ID, &[0u8; 32]);
        ch_clr.absorb(MSC_ROOT6, &[9u8; 32]);
        let mut ctx_clr = MscCtx::resumed(&mut ch_clr, lay);
        let vclr = msc::verify_instance_raised(&mut ctx_clr, &sp, &[in_term], &clear_pf).unwrap();
        assert!(check_rows(&store, &[vclr.claim]).is_none(), "clear final must fail check_rows");
    }

    #[test]
    fn eval_bridge_ds_closes_on_o6_and_masks_layer_o1() {
        // Check Nano 16-round degree table matches aux_schedule ([2; 15] ++ [3]).
        let nano_degs = raised_single_atom_degs(16).unwrap();
        assert_eq!(nano_degs.len(), 16);
        assert!(nano_degs[..15].iter().all(|&d| d == 2));
        assert_eq!(nano_degs[15], 3);

        // Full algebraic test at k = 6.
        const K: usize = 6;
        const O6_GRAD_OFF: u64 = 16_384;
        const O6_BLK_BASE: u64 = 32_768;
        const LAYER_SCAL_OFF: u64 = R_S_START + 4 * BWD_RS_BASE_GROUP as u64;
        let n = 1usize << K;
        let degs = raised_single_atom_degs(K).unwrap();

        let mut store = TestStore::default();
        let gx: Vec<E> = (0..n as u64)
            .map(|i| {
                let v = B::from(det_u64(601, i));
                store.0.insert((ORACLE_BOUNDARY, O6_GRAD_OFF + i), v);
                E::from_base(v)
            })
            .collect();
        let rho: Vec<E> = (0..K as u64).map(|j| det_ext(650 + j)).collect();

        let mut effs = Vec::with_capacity(K);
        let mut offs = Vec::with_capacity(K);
        for (j, &d) in degs.iter().enumerate() {
            let off = O6_BLK_BASE + BLOCK_CELLS * j as u64;
            offs.push(off);
            let mut blk = vec![B::from(0u64); block_cells(d).unwrap()];
            for coeff_idx in 0..=d {
                for t in 0..3 {
                    blk[cell_in_block(d, coeff_idx, t).unwrap()] =
                        B::from(det_u64(700 + j as u64, (3 * coeff_idx + t) as u64));
                }
            }
            for (idx, &v) in blk.iter().enumerate() {
                store.0.insert((ORACLE_BOUNDARY, off + idx as u64), v);
            }
            effs.push(eff_from_block_d::<E>(d, &blk).unwrap());
        }

        let m_out = det_ext(801);
        insert_scalar_cells(&mut store, ORACLE_LAYER_MAIN, LAYER_SCAL_OFF, m_out);

        let mut ch = Blake3Chain::new(b"b2-eval-bridge-test", 0, E::FIELD_ID, &[0u8; 32]);
        let (out_claim, bridge_pf, closing) = eval_bridge_ds_cpu_ref(
            &gx,
            &rho,
            SlotDesc { offset: O6_GRAD_OFF, log_size: K as u32 },
            effs,
            &offs,
            m_out,
            ORACLE_LAYER_MAIN,
            LAYER_SCAL_OFF,
            &mut ch,
        )
        .unwrap();

        assert_eq!(bridge_pf.unit.finals.len(), 1);
        assert_eq!(bridge_pf.unit.rounds.len(), K);
        assert_eq!(bridge_pf.unit.rounds[K - 1].len(), 3);
        assert!(out_claim.is_masked());
        assert!(closing.terms.iter().all(|t| t.oracle == ORACLE_BOUNDARY));
        assert!(check_rows(&store, &[closing.clone()]).is_some(), "eval_bridge O6 closing must hold");

        let gx_at_pt = gx
            .iter()
            .zip(&eq_weights_ext(&out_claim.claim.point))
            .fold(E::zero(), |s, (&a, &w)| s + a * w);
        assert_eq!(
            out_claim.claim.value,
            gx_at_pt + eval_term(&store, &out_claim.mask_terms[0]).unwrap()
        );

        // Positive control: tampering 1 cell of Oracle-6 grad_x fails check_rows.
        let mut bad_store = TestStore(store.0.clone());
        bad_store.0.insert((ORACLE_BOUNDARY, O6_GRAD_OFF), store.cell(ORACLE_BOUNDARY, O6_GRAD_OFF) + B::from(1u64));
        assert!(check_rows(&bad_store, &[closing]).is_none(), "tampered O6 grad_x must fail check_rows");
    }

    #[test]
    fn layer_bwd_chain_sink_frames_and_spaces_disjoint() {
        for l in 0..8u32 {
            let mut sink = LayerBwdChainSink::new(l, 0, 25_344, 65_536).unwrap();
            assert_eq!(sink.block_space, 1024 + l);
            assert_eq!(sink.scal_space, 1536 + l);
            assert_ne!(sink.block_space, layer_space(l));
            assert_ne!(sink.scal_space, layer_space(l));

            let (sp, inst, offs) = sink.alloc_layer_rounds("drms_mlp", &[3, 3, 4]).unwrap();
            assert_eq!((sp, inst), (1024 + l, 0));
            assert_eq!(offs, vec![BWD_RB_BASE, BWD_RB_BASE + 32, BWD_RB_BASE + 64]);

            let (ssp, q, cell) = sink.alloc_layer_scalar(1).unwrap();
            assert_eq!(ssp, 1536 + l);
            assert_eq!(q, BWD_RS_BASE_GROUP);
            assert_eq!(cell, R_S_START + 4 * BWD_RS_BASE_GROUP as u64);

            // Positive control: re-drawing the same (Sc, block_space, 0) fails with NAME_MASK_REUSE.
            let err = sink.audit.draw(MaskDomain::Sc, sp, 0).unwrap_err();
            assert!(err.contains(NAME_MASK_REUSE), "reuse must fail with NAME_MASK_REUSE: {err}");
        }
    }

    #[test]
    fn causal_row_block_and_col_prefix_identities() {
        let (ns, nd) = (8usize, 6usize);
        let blks = causal_blocks(ns, nd);
        assert_eq!(blks.len(), 4);
        let (s, d) = (1usize << ns, 1usize << nd);
        let mat: Vec<E> = (0..(s * d) as u64).map(|i| E::from(det_u64(901, i))).collect();
        let pt: Vec<E> = (0..(nd + ns) as u64).map(|j| det_ext(950 + j)).collect();
        let full_val: E = mat
            .iter()
            .zip(&eq_weights_ext(&pt))
            .fold(E::zero(), |acc, (&v, &w)| acc + v * w);

        let mut sum_row_blks = E::zero();
        for &blk in &blks {
            let (nrv, _ncv, row_lo) = blk;
            let b_rows = 1usize << nrv;
            let slice = &mat[row_lo * d..(row_lo + b_rows) * d];
            let (sub_pt, w_b) = causal_row_block_subpoint(ns, nd, blk, &pt);
            let sub_val: E = slice
                .iter()
                .zip(&eq_weights_ext(&sub_pt))
                .fold(E::zero(), |acc, (&v, &w)| acc + v * w);
            sum_row_blks += w_b * sub_val;
        }
        assert_eq!(sum_row_blks, full_val, "row-block cover must reconstruct full MLE exactly");
    }
}
