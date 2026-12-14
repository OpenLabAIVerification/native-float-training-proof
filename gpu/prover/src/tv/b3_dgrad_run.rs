//! Prepared masks, cast witnesses, and closures for Nano layer dgrads.

use ark_ff::Zero;

use crate::c2p_gpu::GpuSeed;
use crate::resident::model::sound::LayerFieldWeights;
use crate::tv::b3_gemm_gpu::{
    B3GemmMasks, B3GemmWitness, CastOperand, cast_operand, eval_b3_gemm_out_at, prove_b3_gemm_unit,
    trace_cast,
};
use zkml_reduction::fasr_next::field::{B, canon};
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::b3_dgrad::{
    B3DgradPayload, DGRAD_BR14_END, DGRAD_BR14_START, DGRAD_READS_PER_LAYER, DGRADS_PER_LAYER,
    DgradContext, DgradLayer, DgradMessage, NANO_DGRAD_MODEL_CLAIMS, VerifiedDgrads, specs,
    weight_home,
};
use zkml_reduction::tv::b3_gemm_ver::{B3OperandSrc, home_value};
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::f8_contract::{N_LAYERS, TensorKind};
use zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout;
use zkml_reduction::wipe::SecretVec;

const MASK_SPACE: u32 = 0x44334752;

pub struct DgradRun {
    fracs: [[u32; 7]; N_LAYERS],
    masks: Vec<Vec<B3GemmMasks>>,
    casts: Vec<Vec<(B3OperandSrc, CastOperand)>>,
    proofs: Vec<Option<Vec<DgradMessage>>>,
    end: Vec<LinClaim<E>>,
}

pub struct DgradProver<'a> {
    pub run: &'a mut DgradRun,
    pub mr14: [u8; 32],
    pub br14: [u8; 32],
    pub step: [u8; 32],
    pub weights: &'a [LayerFieldWeights],
}

impl DgradRun {
    pub fn from_trace(trace: &B3Trace, seed: &GpuSeed) -> Result<Self, String> {
        if trace.layers.len() != N_LAYERS || trace.pub_st.len() != N_LAYERS * 7 + 1 {
            return Err("Nano dgrad: incorrect trace dimensions".into());
        }
        let mut fracs = [[0; 7]; N_LAYERS];
        let mut masks = Vec::with_capacity(N_LAYERS);
        let mut casts = Vec::with_capacity(N_LAYERS);
        for layer in 0..N_LAYERS {
            for (frac, &st) in fracs[layer]
                .iter_mut()
                .zip(&trace.pub_st[7 * layer..7 * (layer + 1)])
            {
                *frac = st
                    .checked_add(9)
                    .and_then(|frac| u32::try_from(frac).ok())
                    .filter(|&f| f <= 135)
                    .ok_or("Nano dgrad: out-of-domain recorded weight scale")?;
            }
            let mut layer_masks = Vec::with_capacity(DGRADS_PER_LAYER);
            let mut layer_casts = Vec::with_capacity(DGRAD_READS_PER_LAYER);
            for (index, spec) in specs(layer as u32).enumerate() {
                let plan = spec.plan().map_err(|e| e.why)?;
                let n = spec.kind.n_atoms();
                let mut count = 0;
                B3GemmMasks::from_fn(&plan, n, true, || {
                    count += 1;
                    B::zero()
                })?;
                let raw = SecretVec::new(
                    seed.msc_masks_in(
                        MASK_SPACE,
                        (layer * DGRADS_PER_LAYER + index) as u32,
                        0,
                        count,
                    )
                    .map_err(|e| format!("Nano dgrad mask stream: {e:?}"))?,
                );
                if raw.len() != count {
                    return Err("Nano dgrad: wrong mask stream length".into());
                }
                let mut next = raw.iter().copied();
                layer_masks.push(B3GemmMasks::from_fn(&plan, n, true, || {
                    B::from(next.next().expect("mask draw count checked"))
                })?);
                for source in [spec.op_a, spec.op_b] {
                    if matches!(source, B3OperandSrc::LayerCast { .. }) {
                        layer_casts.push((source, cast_operand(trace_cast(trace, &source)?)?));
                    }
                }
            }
            masks.push(layer_masks);
            casts.push(layer_casts);
        }
        Ok(Self {
            fracs,
            masks,
            casts,
            proofs: vec![None; N_LAYERS],
            end: Vec::with_capacity(NANO_DGRAD_MODEL_CLAIMS),
        })
    }

    pub fn write_br14_homes(&self, base: u64, words: &mut [B]) -> Result<(), String> {
        if base > DGRAD_BR14_START
            || DGRAD_BR14_END
                .checked_sub(base)
                .is_none_or(|end| end > words.len() as u64)
        {
            return Err("Nano dgrad BR14 mask range outside committed span".into());
        }
        for (layer, masks) in self.masks.iter().enumerate() {
            for (spec, mask) in specs(layer as u32).zip(masks) {
                if let B3OperandSrc::Mr14Weight { kind, .. } = spec.op_b {
                    let home = weight_home(layer as u32, kind)
                        .ok_or("Nano dgrad BR14 weight mask home")?;
                    let at = (home - base) as usize;
                    words[at..at + 4].copy_from_slice(&mask.homes[2]);
                }
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<(B3DgradPayload, Vec<LinClaim<E>>), String> {
        if self.end.len() != NANO_DGRAD_MODEL_CLAIMS {
            return Err("Nano dgrad: incomplete model opening inventory".into());
        }
        let layers = self
            .proofs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("Nano dgrad: incomplete layer proof inventory")?;
        Ok((B3DgradPayload { layers }, self.end))
    }
}

impl DgradProver<'_> {
    pub fn plan(&self, lay: &LayerBwdLayout) -> Result<DgradLayer, String> {
        let fracs = self
            .run
            .fracs
            .get(lay.map.layer as usize)
            .ok_or("Nano dgrad layer fraction")?;
        DgradLayer::new(lay, fracs).map_err(|e| e.why)
    }

    /// Round and output masks must be installed before the proof issues
    /// any challenges. Cast homes are installed by the joint read scheduler.
    pub fn write_o1_masks(
        &self,
        layer: u32,
        layout: &DgradLayer,
        words: &mut [u64],
    ) -> Result<(), String> {
        let mut put = |offset: u64, values: &[B]| -> Result<(), String> {
            let start = offset as usize;
            let cells = words
                .get_mut(start..start + values.len())
                .ok_or("Nano dgrad O1 mask range")?;
            if cells.iter().any(|&word| word != 0) {
                return Err("Nano dgrad O1 mask range was already populated".into());
            }
            for (out, &x) in cells.iter_mut().zip(values) {
                *out = canon(x);
            }
            Ok(())
        };
        for (unit, mask) in layout.units.iter().zip(&self.run.masks[layer as usize]) {
            for (&offset, cells) in unit.gemm.blocks.iter().zip(&mask.blocks) {
                put(offset, cells)?;
            }
            put(
                unit.out_home,
                &mask.out_home().ok_or("Nano dgrad O1 output mask")?,
            )?;
        }
        Ok(())
    }

    /// Prove the layer after its roots are fixed and before constructing O2
    /// at the resulting GEMM consumer points.
    pub fn prove_layer(
        &mut self,
        lay: &LayerBwdLayout,
        schedule: &DgradLayer,
        roots: &[[u8; 32]; 3],
        homes: &[[B; 4]],
    ) -> Result<VerifiedDgrads, String> {
        let layer = lay.map.layer as usize;
        let Some(proofs) = self.run.proofs.get_mut(layer) else {
            return Err("Nano dgrad: invalid proof layer".into());
        };
        if proofs.is_some() || homes.len() != 2 * DGRAD_READS_PER_LAYER {
            return Err("Nano dgrad: repeated layer or wrong cast-home inventory".into());
        }
        let ctx = DgradContext {
            step: self.step,
            mr14: self.mr14,
            br14: self.br14,
            weight_fracs: self.run.fracs,
        };
        let weights = self
            .weights
            .get(layer)
            .ok_or("Nano dgrad: missing field weights")?;
        let casts = &self.run.casts[layer];
        let find_cast = |source| {
            casts
                .iter()
                .find_map(|(key, cast)| (*key == source).then_some(cast))
                .ok_or_else(|| format!("Nano dgrad: missing cast {source:?}"))
        };
        let mut read = 0;
        let mut messages = Vec::with_capacity(DGRADS_PER_LAYER);
        for (unit, mask) in schedule.units.iter().zip(&mut self.run.masks[layer]) {
            let a = find_cast(unit.spec.op_a)?;
            mask.homes[..2].copy_from_slice(&homes[2 * read..2 * (read + 1)]);
            read += 1;
            let owned_weight;
            let (right, tmul) = match unit.spec.op_b {
                source @ B3OperandSrc::LayerCast { .. } => {
                    let b = find_cast(source)?;
                    mask.homes[2..4].copy_from_slice(&homes[2 * read..2 * (read + 1)]);
                    read += 1;
                    (&b.m0[..], Some(&b.tmul[..]))
                }
                B3OperandSrc::Mr14Weight { kind, .. } => {
                    owned_weight = field_weight(weights, kind)?;
                    (&owned_weight[..], None)
                }
                _ => return Err("Nano dgrad: unrecognized right operand".into()),
            };
            let witness = B3GemmWitness {
                m0_a: &a.m0,
                tmul_a: &a.tmul,
                m0_b: right,
                tmul_b: tmul,
            };
            let (mut ch, mut claim, _) =
                unit.challenge(&ctx, roots, E::zero()).map_err(|e| e.why)?;
            claim.value =
                eval_b3_gemm_out_at(&unit.spec, unit.gemm.weight_scale, &witness, &claim.point)?
                    + claim
                        .mask_home
                        .ok_or("Nano dgrad output mask placement")?
                        .kappa
                        * home_value(&mask.out_home().ok_or("Nano dgrad output mask")?);
            let (proof, _) =
                prove_b3_gemm_unit(&unit.spec, &unit.gemm, &claim, &witness, mask, &mut ch)?;
            messages.push(DgradMessage {
                value: claim.value,
                proof,
            });
        }
        if read != DGRAD_READS_PER_LAYER {
            return Err("Nano dgrad: incomplete cast-home inventory".into());
        }
        let verified = schedule
            .verify(lay, &ctx, roots, &messages)
            .map_err(|e| e.why)?;
        self.run.end.extend(verified.model.iter().cloned());
        *proofs = Some(messages);
        Ok(verified)
    }
}

fn field_weight(weights: &LayerFieldWeights, kind: TensorKind) -> Result<SecretVec<B>, String> {
    let flat = |parts: &[Vec<B>]| SecretVec::new(parts.iter().flatten().copied().collect());
    Ok(match kind {
        TensorKind::Wq => flat(&weights.wq),
        TensorKind::Wk => flat(&weights.wk),
        TensorKind::Wv => flat(&weights.wv),
        TensorKind::Wo => flat(&weights.wo),
        TensorKind::Gate => SecretVec::new(weights.gate.clone()),
        TensorKind::Up => SecretVec::new(weights.up.clone()),
        TensorKind::Down => SecretVec::new(weights.down.clone()),
        _ => return Err("Nano dgrad: unsupported field weight".into()),
    })
}
