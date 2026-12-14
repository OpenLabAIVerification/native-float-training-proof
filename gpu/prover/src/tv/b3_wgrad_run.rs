//! Prover state for the Nano step's scoped weight-gradient reductions.

use ark_ff::{One, Zero};

use crate::c2p_gpu::GpuSeed;
use crate::tv::b3_attention_numerator_run::AttentionNumeratorRun;
use crate::tv::b3_dlogits_a17_gpu::{PreparedA17, PreparedGnfA17};
use crate::tv::b3_hn1_bridge::Hn1Run;
use crate::tv::b3_interlayer_run::InterlayerRun;
use crate::tv::b3_mlp_up_run::MlpUpRun;
use zkml_reduction::tv::b3_ce_denom::{CE_DENOM_BR14_HOME, CE_DENOM_MASK_SPACE};
use zkml_reduction::tv::b3_hn2_bridge::{HN2_BR14_HOME, HN2_MASK_SPACE};
use zkml_reduction::tv::b3_interlayer_handoff::INTERLAYER_LIMIT;
use zkml_reduction::tv::b3_attention_numerator::ATTENTION_BR14_LIMIT;
use zkml_reduction::tv::b3_layer_row_scale::{ROW_SCALE_END, ROW_SCALE_VALUES, row_scale_home};
use crate::tv::b3_scatter_bridge::{SCATTER_MASK_DRAWS, ScatterMasks};
use zkml_reduction::tv::b3_h6_exponent::{exponent_claims, exponent_value};
use zkml_reduction::tv::b3_h6_handoff::{H6_DRAW_SPACE, H6_TIES, H6Part, h6_opening};
use zkml_reduction::tv::b3_h6_integer::{integer_claims, integer_value};
use zkml_reduction::tv::b3_head_tail::{
    HEAD_TAIL_LAYER, HEAD_TAIL_TIES, HeadTailClaims, HeadTailContext, head_tail_claims_with_activity, head_tail_values_with_activity,
};
use zkml_reduction::tv::head_bwd_oracle::OHeadBwdLayout;
use zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout;
use crate::tv::b3_gemm_gpu::{
    B3GemmMasks, B3GemmWitness, CastOperand, cast_operand, prove_nano_br14_wgrad_subset, trace_cast,
};
use zkml_reduction::fasr_next::field::B;
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::{Ext as E, lift};
use zkml_reduction::tv::b3_floor_bridge::pack_floor_blocks;
use zkml_reduction::tv::b3_gradient_bridge::{
    BR14_SCATTER_ROUND_BASE, FLOOR_BLOCK_CELLS, FLOOR_BLOCKS, FLOOR_BR14_BASE, FLOOR_BR14_HOMES,
    GRADIENT_BR14_LIMIT, SCATTER_BR14_HOME, floor_end_claim, floor_point,
};
use zkml_reduction::tv::b3_gemm_ver::{
    B3GemmLayout, B3GemmOut, B3OperandSrc, B3OutMask, Br14TieUnit, NANO_BR14_WGRADS,
    nano_br14_wgrad_mask_slots, nano_br14_wgrad_rows, nano_wgrad_scope_rows,
};
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::b3_wgrad_schedule::{nano_wgrad_chain, nano_wgrad_operands};
use zkml_reduction::tv::b3_wgrad_wire::B3WgradPayload;
use zkml_reduction::tv::deg5_zc::eq_table;
use zkml_reduction::tv::f8_contract::ORACLE_BR14;
use zkml_reduction::tv::head_bwd_oracle::HeadArm;
use zkml_reduction::wipe::SecretVec;

const PRF_SPACE: u32 = 0x4233_5747;
const GRADIENT_BRIDGE_PRF_SPACE: u32 = 0x4233_464c;
const HEAD_TAIL_PRF_SPACE: u32 = 0x484e_5437;

pub struct H6Reduction {
    pub values: [E; H6_TIES],
    pub layer: [LinClaim<E>; H6_TIES],
    pub head: [LinClaim<E>; H6_TIES],
}

pub struct HeadTailRun {
    words: SecretVec<i64>,
    grid: SecretVec<i32>,
    activity: SecretVec<u8>,
    homes: SecretVec<[B; 4]>,
}

impl HeadTailRun {
    fn from_trace(trace: &B3Trace, seed: &GpuSeed) -> Result<Self, String> {
        let layer = trace.layers.get(HEAD_TAIL_LAYER as usize)
            .filter(|layer| layer.layer == HEAD_TAIL_LAYER as usize)
            .ok_or("missing layer 7 backward capture")?;
        let l1 = layer.casts.iter().find(|cast| cast.site == "L1")
            .ok_or("missing layer 7 L1 capture")?;
        let flags = &trace.head.hn2.blk_nz;
        let n5 = layer.norms.iter().find(|g| g.site == "N4+N5").and_then(|g| g.legs.get(1))
            .ok_or("missing layer 7 residual activity")?;
        if !n5.block_meta || flags.len() != 2 || flags.iter().any(|&flag| flag > 1) || n5.row_nz[..] != flags[..] {
            return Err("layer 7 residual activity differs from HN2".into());
        }
        let raw = seed.msc_masks_in(HEAD_TAIL_PRF_SPACE, 0, 0, 4 * HEAD_TAIL_TIES)
            .map(SecretVec::new)
            .map_err(|why| format!("Nano HN2 handoff masks: {why:?}"))?;
        if raw.len() != 4 * HEAD_TAIL_TIES {
            return Err("Nano HN2 handoff mask draw count".into());
        }
        Ok(Self {
            words: SecretVec::new(l1.w.to_vec()),
            grid: SecretVec::new(l1.grid.to_vec()),
            activity: SecretVec::new(flags.to_vec()),
            homes: SecretVec::new(raw.chunks_exact(4).map(|row| std::array::from_fn(|i| B::from(row[i]))).collect()),
        })
    }

    pub fn homes(&self) -> Result<&[[B; 4]; HEAD_TAIL_TIES], String> {
        self.homes[..].try_into().map_err(|_| "Nano HN2 handoff home count".into())
    }

    pub fn prove(
        &self,
        head: &OHeadBwdLayout,
        layer: &LayerBwdLayout,
        context: &HeadTailContext,
    ) -> Result<([E; HEAD_TAIL_TIES], HeadTailClaims), String> {
        let values = head_tail_values_with_activity(context, &self.words, &self.grid, Some(&self.activity), self.homes()?).map_err(|why| why.why)?;
        let claims = head_tail_claims_with_activity(head, layer, context, &values).map_err(|why| why.why)?;
        Ok((values, claims))
    }
}

pub struct NanoGradientBridgeRun {
    pub dgrad: Option<super::b3_dgrad_run::DgradRun>,
    pub floor_homes: SecretVec<[B; 4]>,
    pub hn1: Hn1Run,
    pub head_tail: HeadTailRun,
    pub interlayer: InterlayerRun,
    pub(super) a17: PreparedA17,
    pub(super) gnf_a17: PreparedGnfA17,
    pub(super) x0_fraction: super::head_bwd_gpu::x0_fraction::X0FractionRun,
    pub attention: AttentionNumeratorRun,
    pub up: MlpUpRun,
    pub w_unemb_frac: u32,
    hn2_home: SecretVec<B>,
    ce_denom_home: SecretVec<B>,
    row_scale_homes: SecretVec<[B; 4]>,
    floors: SecretVec<B>,
    pub scatter_operand: CastOperand,
    pub scatter_masks: ScatterMasks,
    h6_words: SecretVec<i64>,
    h6_grid: SecretVec<i32>,
    h6_homes: SecretVec<[B; 4]>,
}

impl NanoGradientBridgeRun {
    pub fn from_trace(trace: &B3Trace, seed: &GpuSeed, w_unemb_frac: u32) -> Result<Self, String> {
        let floors = pack_floor_blocks(trace).map_err(|r| r.why)?;
        let draw = |stream, count| seed.msc_masks_in(GRADIENT_BRIDGE_PRF_SPACE, stream, 0, count)
            .map(SecretVec::new).map_err(|e| format!("Nano gradient bridge masks: {e:?}"));
        let floor_words = draw(0, FLOOR_BLOCKS * 4)?;
        if floor_words.len() != FLOOR_BLOCKS * 4 {
            return Err("Nano floor mask draw count".into());
        }
        let floor_homes = SecretVec::new(floor_words.chunks_exact(4).map(|words| {
            std::array::from_fn(|i| B::from(words[i]))
        }).collect());
        let scatter_words = draw(1, SCATTER_MASK_DRAWS)?;
        if scatter_words.len() != SCATTER_MASK_DRAWS {
            return Err("Nano scatter mask draw count".into());
        }
        let mut words = scatter_words.iter().copied();
        let scatter_masks = ScatterMasks::from_fn(|| B::from(words.next().expect("checked scatter mask draws")))?;
        let h6 = trace_cast(trace, &B3OperandSrc::HeadCast { arm: HeadArm::H6 })?;
        let scatter_operand = cast_operand(h6)?;
        let raw = seed.msc_masks_in(H6_DRAW_SPACE, 0, 0, 4 * H6_TIES)
            .map(SecretVec::new).map_err(|e| format!("Nano H6 handoff masks: {e:?}"))?;
        if raw.len() != 4 * H6_TIES {
            return Err("Nano H6 handoff mask draw count".into());
        }
        let h6_homes = SecretVec::new(raw.chunks_exact(4).map(|row| {
            std::array::from_fn(|i| B::from(row[i]))
        }).collect());
        let hn2_words = seed.msc_masks_in(HN2_MASK_SPACE, 0, 0, 4)
            .map(SecretVec::new)
            .map_err(|e| format!("Nano HN2 row scale mask: {e:?}"))?;
        let hn2_home = SecretVec::new(hn2_words.iter().copied().map(B::from).collect());
        let ce_denom_words = seed.msc_masks_in(CE_DENOM_MASK_SPACE, 0, 0, 4)
            .map(SecretVec::new)
            .map_err(|e| format!("Nano CE denominator mask: {e:?}"))?;
        let ce_denom_home = SecretVec::new(ce_denom_words.iter().copied().map(B::from).collect());
        let row_scale_words = draw(2, ROW_SCALE_VALUES * 4)?;
        if row_scale_words.len() != ROW_SCALE_VALUES * 4 {
            return Err("Nano row scale mask draw count".into());
        }
        let row_scale_homes = SecretVec::new(row_scale_words.chunks_exact(4).map(|row| {
            std::array::from_fn(|i| B::from(row[i]))
        }).collect());
        Ok(Self {
            dgrad: Some(super::b3_dgrad_run::DgradRun::from_trace(trace, seed)?),
            floor_homes,
            hn1: Hn1Run::from_trace(&trace.head, seed)?,
            head_tail: HeadTailRun::from_trace(trace, seed)?,
            interlayer: InterlayerRun::from_trace(trace, seed)?,
            a17: PreparedA17::prepare(seed)?,
            gnf_a17: PreparedGnfA17::prepare(seed)?,
            x0_fraction: super::head_bwd_gpu::x0_fraction::X0FractionRun::prepare(seed)?,
            attention: AttentionNumeratorRun::from_trace(trace, seed)?,
            up: MlpUpRun::from_trace(trace, seed)?,
            w_unemb_frac,
            hn2_home,
            ce_denom_home,
            row_scale_homes,
            floors,
            scatter_operand,
            scatter_masks,
            h6_words: SecretVec::new(h6.w.to_vec()),
            h6_grid: SecretVec::new(h6.grid.to_vec()),
            h6_homes,
        })
    }

    pub fn h6_homes(&self) -> Result<&[[B; 4]; H6_TIES], String> {
        self.h6_homes[..].try_into().map_err(|_| "Nano H6 handoff home count".into())
    }

    pub fn prove_h6(
        &self,
        context: &[u8; 32],
        br14: &[u8; 32],
        head: &OHeadBwdLayout,
        head_roots: &[[u8; 32]; 2],
        layer: &LayerBwdLayout,
        layer_roots: &[[u8; 32]; 3],
    ) -> Result<H6Reduction, String> {
        let mut integer = h6_opening(H6Part::Integer, context, br14, head_roots, layer_roots, E::zero()).map_err(|r| r.why)?;
        let mut exponent = h6_opening(H6Part::Exponent, context, br14, head_roots, layer_roots, E::zero()).map_err(|r| r.why)?;
        let homes = self.h6_homes()?;
        integer.value = integer_value(&self.h6_words, &integer, &homes[H6Part::Integer.index()]).map_err(|r| r.why)?;
        exponent.value = exponent_value(&self.h6_grid, head, &exponent, &homes[H6Part::Exponent.index()]).map_err(|r| r.why)?;
        let (integer_layer, integer_head) = integer_claims(layer, head, &integer).map_err(|r| r.why)?;
        let (exponent_layer, exponent_head) = exponent_claims(layer, head, &exponent).map_err(|r| r.why)?;
        Ok(H6Reduction {
            values: [integer.value, exponent.value],
            layer: [integer_layer, exponent_layer],
            head: [integer_head, exponent_head],
        })
    }

    pub fn hn2_home(&self) -> Result<&[B; 4], String> {
        self.hn2_home[..].try_into().map_err(|_| "Nano HN2 row-scale home width".into())
    }

    pub fn ce_denom_home(&self) -> Result<&[B; 4], String> {
        self.ce_denom_home[..].try_into().map_err(|_| "Nano CE denominator home width".into())
    }

    pub fn row_scale_homes(&self) -> Result<&[[B; 4]; ROW_SCALE_VALUES], String> {
        self.row_scale_homes[..].try_into().map_err(|_| "Nano row scale home count".into())
    }

    pub fn row_scale_home(&self, index: usize) -> Result<&[B; 4], String> {
        self.row_scale_homes.get(index).ok_or_else(|| "Nano row scale home index".into())
    }

    pub fn pack_br14(&self) -> Result<SecretVec<B>, String> {
        let end = zkml_reduction::tv::b3_dgrad::DGRAD_BR14_END;
        let mut words = SecretVec::new(vec![B::zero(); (end - FLOOR_BR14_BASE) as usize]);
        let expected = FLOOR_BLOCKS * FLOOR_BLOCK_CELLS as usize;
        if self.floors.len() != expected {
            return Err("Nano BR14 floor block count".into());
        }
        words[..expected].copy_from_slice(&self.floors);
        for (i, home) in self.floor_homes.iter().enumerate() {
            let at = (FLOOR_BR14_HOMES - FLOOR_BR14_BASE) as usize + 4 * i;
            words[at..at + 4].copy_from_slice(home);
        }
        let at = (SCATTER_BR14_HOME - FLOOR_BR14_BASE) as usize;
        words[at..at + 4].copy_from_slice(self.scatter_masks.br14_home());
        let at = (BR14_SCATTER_ROUND_BASE - FLOOR_BR14_BASE) as usize;
        let rounds = self.scatter_masks.br14_words();
        let model_at = (GRADIENT_BR14_LIMIT - FLOOR_BR14_BASE) as usize;
        if rounds.len() != model_at - at {
            return Err("Nano BR14 scatter mask span".into());
        }
        words[at..model_at].copy_from_slice(rounds);
        words[model_at..model_at + 4].copy_from_slice(self.hn1.model_pad()?);
        let hn2_at = (HN2_BR14_HOME - FLOOR_BR14_BASE) as usize;
        words[hn2_at..hn2_at + 4].copy_from_slice(self.hn2_home()?);
        let ce_denom_at = (CE_DENOM_BR14_HOME - FLOOR_BR14_BASE) as usize;
        words[ce_denom_at..ce_denom_at + 4].copy_from_slice(self.ce_denom_home()?);
        let interlayer_end = (INTERLAYER_LIMIT - FLOOR_BR14_BASE) as usize;
        self.interlayer.pack_br14(FLOOR_BR14_BASE, &mut words[..interlayer_end])?;
        self.a17.pack_br14(FLOOR_BR14_BASE, &mut words)?;
        self.gnf_a17.pack_br14(FLOOR_BR14_BASE, &mut words)?;
        self.x0_fraction.pack_br14(FLOOR_BR14_BASE, &mut words)?;
        let attention_end = (ATTENTION_BR14_LIMIT - FLOOR_BR14_BASE) as usize;
        self.attention.pack_br14(FLOOR_BR14_BASE, &mut words[..attention_end])?;
        for (index, pad) in self.row_scale_homes()?.iter().enumerate() {
            let at = (row_scale_home(index) - FLOOR_BR14_BASE) as usize;
            words[at..at + 4].copy_from_slice(pad);
        }
        self.dgrad.as_ref().ok_or("missing Nano dgrad masks")?
            .write_br14_homes(FLOOR_BR14_BASE, &mut words)?;
        Ok(words)
    }

    pub fn prove_floor(
        &self, context: &[u8; 32], root: &[u8; 32], block: usize, roots: &[[u8; 32]],
    ) -> Result<(Vec<E>, E, LinClaim<E>), String> {
        use zkml_reduction::tv::b3_gemm_ver::home_value;
        let (point, lambda) = floor_point(context, root, block, roots).map_err(|r| r.why)?;
        let width = FLOOR_BLOCK_CELLS as usize;
        let cells = &self.floors[block * width..(block + 1) * width];
        let value = eq_table(&point).iter().zip(cells).map(|(weight, cell)| *weight * lift(*cell)).sum::<E>()
            + lambda * home_value(&self.floor_homes[block]);
        let end = floor_end_claim(block, &point, lambda, value).map_err(|r| r.why)?;
        Ok((point, lambda, end))
    }
}

pub struct NanoWgradRun {
    /// Independent round and output masks packed into BR14 before commitment.
    pub masks: Vec<B3GemmMasks>,
    casts: Vec<(B3OperandSrc, CastOperand)>,
    units: Vec<Option<Br14TieUnit>>,
    end_claims: Vec<LinClaim<E>>,
    binding: Option<([u8; 32], [u8; 32])>,
}

impl NanoWgradRun {
    pub fn from_trace(trace: &B3Trace, seed: &GpuSeed) -> Result<Self, String> {
        let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
        let mut masks = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let plan = row.spec.plan().map_err(|e| e.why)?;
            let n_atoms = row.spec.kind.n_atoms();
            let mut count = 0;
            B3GemmMasks::from_fn(&plan, n_atoms, true, || {
                count += 1;
                B::zero()
            })?;
            let raw = SecretVec::new(
                seed.msc_masks_in(PRF_SPACE, i as u32, 0, count)
                    .map_err(|e| format!("Nano wgrad masks for {}: {e:?}", row.slot))?,
            );
            if raw.len() != count {
                return Err(format!(
                    "wrong number of Nano wgrad mask words for {}",
                    row.slot
                ));
            }
            let mut words = raw.iter().copied();
            let masks_for_row = B3GemmMasks::from_fn(&plan, n_atoms, true, || {
                B::from(words.next().expect("mask draw count checked"))
            })?;
            masks.push(masks_for_row);
        }
        let mut casts = Vec::new();
        for operand in nano_wgrad_operands().map_err(|e| e.why)? {
            if !casts.iter().any(|(source, _)| *source == operand.source) {
                let cast = trace_cast(trace, &operand.source)?;
                casts.push((operand.source, cast_operand(cast)?));
            }
        }
        Ok(Self {
            masks,
            casts,
            units: vec![None; rows.len()],
            end_claims: Vec::with_capacity(2 * rows.len()),
            binding: None,
        })
    }

    pub fn head_homes(&self) -> Result<&[[B; 4]; 4], String> {
        self.masks
            .first()
            .and_then(|mask| mask.homes.as_slice().try_into().ok())
            .ok_or_else(|| "expected four head wgrad mask homes".into())
    }

    /// Prove just the rows whose source commitments are fixed at this point.
    /// Layer masks already live in O1. The head uses its masks from this run.
    pub fn prove_scope(
        &mut self,
        context: &[u8; 32],
        br14: &[u8; 32],
        layer: Option<u32>,
        roots: &[[u8; 32]],
        layouts: &[B3GemmLayout],
        layer_homes: Option<&[[B; 4]]>,
    ) -> Result<Vec<B3GemmOut>, String> {
        let range = nano_wgrad_scope_rows(layer).map_err(|e| e.why)?;
        let binding = (*context, *br14);
        let n_roots = if layer.is_some() { 3 } else { 2 };
        if self.binding.is_some_and(|old| old != binding)
            || roots.len() != n_roots
            || layouts.len() != range.len()
            || self.units[range.clone()].iter().any(Option::is_some)
        {
            return Err(format!(
                "Nano wgrad reductions for producer {layer:?} off the step schedule"
            ));
        }
        let local_masks = self
            .masks
            .get_mut(range.clone())
            .ok_or_else(|| format!("missing BR14 masks for producer {layer:?}"))?;
        match (layer, layer_homes) {
            (Some(_), Some(homes))
                if homes.len() == 4 * range.len()
                    && local_masks.iter().all(|mask| mask.homes.len() == 4) =>
            {
                for (mask, homes) in local_masks.iter_mut().zip(homes.chunks_exact(4)) {
                    mask.homes.copy_from_slice(homes);
                }
            }
            (None, None) => {}
            _ => {
                return Err(format!(
                    "Nano wgrad operand masks for producer {layer:?} off the step schedule"
                ));
            }
        }

        let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
        let find_cast = |src| {
            self.casts
                .iter()
                .find(|(key, _)| *key == src)
                .map(|(_, cast)| cast)
                .ok_or_else(|| format!("missing Nano wgrad cast {src:?}"))
        };
        let witnesses = rows[range.clone()]
            .iter()
            .map(|row| {
                let a = find_cast(row.spec.op_a)?;
                let b = find_cast(row.spec.op_b)?;
                Ok(B3GemmWitness {
                    m0_a: &a.m0,
                    tmul_a: &a.tmul,
                    m0_b: &b.m0,
                    tmul_b: Some(&b.tmul),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let slots = nano_br14_wgrad_mask_slots().map_err(|e| e.why)?;
        let out_masks: Vec<_> = slots[range.clone()]
            .iter()
            .map(|slot| B3OutMask::same_oracle(ORACLE_BR14, slot.out_home, E::one()))
            .collect();
        let mut chain = nano_wgrad_chain(context, layer, roots);
        let (units, outputs) = prove_nano_br14_wgrad_subset(
            &mut chain,
            br14,
            layer,
            layouts,
            &witnesses,
            local_masks,
            &out_masks,
        )?;
        for (destination, unit) in self.units[range].iter_mut().zip(units) {
            *destination = Some(unit);
        }
        for output in &outputs {
            self.end_claims
                .extend([output.out_lin_claim.clone(), output.sigma_claim.clone()]);
        }
        self.binding = Some(binding);
        self.casts.retain(|(source, _)| match source {
            B3OperandSrc::HeadCast { .. } => layer.is_some(),
            B3OperandSrc::LayerCast { layer: owner, .. } => layer != Some(*owner),
            B3OperandSrc::Mr14Weight { .. } => true,
        });
        Ok(outputs)
    }

    /// Finish only after the head and every layer supplied their reductions.
    pub fn finish(self) -> Result<(B3WgradPayload, Vec<LinClaim<E>>), String> {
        let units = self
            .units
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("incomplete Nano wgrad reductions")?;
        if !self.casts.is_empty() || self.end_claims.len() != 2 * NANO_BR14_WGRADS {
            return Err("incomplete Nano wgrad claim inventory".into());
        }
        let payload =
            B3WgradPayload::from_units(&units).map_err(|e| format!("Nano wgrad payload: {e}"))?;
        let mut claims = self.end_claims;
        claims.sort_by_cached_key(LinClaim::encode);
        Ok((payload, claims))
    }
}
