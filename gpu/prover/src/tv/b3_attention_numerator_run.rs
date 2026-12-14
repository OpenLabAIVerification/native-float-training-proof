//! Private BR14 mirrors of the Nano L12 attention numerators.

use ark_ff::Zero;
use std::cell::RefCell;

use crate::c2p_gpu::GpuSeed;
use zkml_reduction::fasr_next::field::B;
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::b3_attention_numerator::{
    ATTENTION_BR14_BASE, ATTENTION_BR14_LIMIT, BLOCK_WIDTH, HEADS_PER_LAYER, MIRROR_CELLS,
    NUMERATOR_HEADS, SEQUENCE, causal_blocks, forward_claim, head_index, mask_offset,
    mirror_offset, source_opening,
};
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::f8_contract::N_LAYERS;
use zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout;
use zkml_reduction::wipe::SecretVec;

const MASK_SPACE: u32 = 0x4233_414e;

thread_local! {
    static FORWARD_CLAIMS: RefCell<Option<[Option<LinClaim<E>>; NUMERATOR_HEADS]>> = const { RefCell::new(None) };
}

pub fn start_forward() -> Result<(), String> {
    FORWARD_CLAIMS.with(|claims| {
        let mut claims = claims.borrow_mut();
        if claims.is_some() {
            return Err("Nano attention numerators: forward inventory already started".into());
        }
        *claims = Some(std::array::from_fn(|_| None));
        Ok(())
    })
}

pub fn record_forward(layer: u32, head: usize, point: &[E], value: E) -> Result<(), String> {
    FORWARD_CLAIMS.with(|claims| {
        let mut claims = claims.borrow_mut();
        let Some(claims) = claims.as_mut() else {
            return Ok(());
        };
        let index = head_index(layer, head).map_err(|why| why.why)?;
        if claims[index].is_some() {
            return Err("Nano attention numerators: duplicate forward claim".into());
        }
        claims[index] = Some(forward_claim(layer, head, point, value).map_err(|why| why.why)?);
        Ok(())
    })
}

pub fn take_forward() -> Result<Vec<LinClaim<E>>, String> {
    FORWARD_CLAIMS.with(|claims| {
        claims
            .borrow_mut()
            .take()
            .and_then(|claims| claims.into_iter().collect())
            .ok_or_else(|| "Nano attention numerators: incomplete forward inventory".into())
    })
}

pub fn clear_forward() {
    FORWARD_CLAIMS.with(|claims| *claims.borrow_mut() = None);
}

pub struct AttentionNumeratorRun {
    words: SecretVec<B>,
    pads: SecretVec<[B; 4]>,
}

pub struct AttentionLayerClaims {
    pub values: [E; HEADS_PER_LAYER],
    pub layer: Vec<LinClaim<E>>,
    pub end: Vec<LinClaim<E>>,
}

impl AttentionNumeratorRun {
    pub fn from_trace(trace: &B3Trace, seed: &GpuSeed) -> Result<Self, String> {
        if trace.layers.len() != N_LAYERS {
            return Err("Nano attention numerators: wrong layer count".into());
        }
        let mut words = SecretVec::with_capacity(NUMERATOR_HEADS * MIRROR_CELLS);
        for (index, layer) in trace.layers.iter().enumerate() {
            if layer.layer != index || layer.div.e.len() != HEADS_PER_LAYER * SEQUENCE * SEQUENCE {
                return Err(format!(
                    "Nano attention numerators: wrong capture layout at layer {index}"
                ));
            }
            for head in layer.div.e.chunks_exact(SEQUENCE * SEQUENCE) {
                if head
                    .chunks_exact(SEQUENCE)
                    .enumerate()
                    .any(|(q, row)| row[q + 1..].iter().any(|&n| n != 0))
                {
                    return Err(format!(
                        "Nano attention numerators: causal pad at layer {index}"
                    ));
                }
                for (row, col) in causal_blocks() {
                    for q in row * BLOCK_WIDTH..(row + 1) * BLOCK_WIDTH {
                        let at = q * SEQUENCE + col * BLOCK_WIDTH;
                        for &n in &head[at..at + BLOCK_WIDTH] {
                            words.push(B::from(n));
                        }
                    }
                }
            }
        }
        let raw = seed
            .msc_masks_in(MASK_SPACE, 0, 0, NUMERATOR_HEADS * 4)
            .map(SecretVec::new)
            .map_err(|why| format!("Nano attention numerators: masks: {why:?}"))?;
        if raw.len() != NUMERATOR_HEADS * 4 {
            return Err("Nano attention numerators: mask draw count".into());
        }
        let pads = SecretVec::new(
            raw.chunks_exact(4)
                .map(|group| std::array::from_fn(|i| B::from(group[i])))
                .collect(),
        );
        Ok(Self { words, pads })
    }

    pub fn layer_pads(&self, layer: u32) -> Result<&[[B; 4]], String> {
        let start = head_index(layer, 0).map_err(|why| why.why)?;
        Ok(&self.pads[start..start + HEADS_PER_LAYER])
    }

    pub fn pack_br14(&self, base: u64, words: &mut [B]) -> Result<(), String> {
        if base > ATTENTION_BR14_BASE || base + words.len() as u64 != ATTENTION_BR14_LIMIT {
            return Err("Nano attention numerators: BR14 pack bounds".into());
        }
        let at = (ATTENTION_BR14_BASE - base) as usize;
        words[at..at + self.words.len()].copy_from_slice(&self.words);
        for (index, pad) in self.pads.iter().enumerate() {
            let at = (mask_offset(index) - base) as usize;
            words[at..at + 4].copy_from_slice(pad);
        }
        Ok(())
    }

    pub fn prove_layer(
        &self,
        step: &[u8; 32],
        br14: &[u8; 32],
        layout: &LayerBwdLayout,
        roots: &[[u8; 32]; 3],
    ) -> Result<AttentionLayerClaims, String> {
        let layer = layout.map.layer;
        let mut claims = AttentionLayerClaims {
            values: [E::zero(); HEADS_PER_LAYER],
            layer: Vec::with_capacity(HEADS_PER_LAYER),
            end: Vec::with_capacity(HEADS_PER_LAYER),
        };
        for (head, value) in claims.values.iter_mut().enumerate() {
            let index = head_index(layer, head).map_err(|why| why.why)?;
            let at = (mirror_offset(index) - ATTENTION_BR14_BASE) as usize;
            let mut opening =
                source_opening(step, br14, roots, layer, head, E::zero()).map_err(|why| why.why)?;
            opening.value = opening
                .evaluate(&self.words[at..at + MIRROR_CELLS], &self.pads[index])
                .map_err(|why| why.why)?;
            let (source, mirror) = opening.claims(layout).map_err(|why| why.why)?;
            *value = opening.value;
            claims.layer.push(source);
            claims.end.push(mirror);
        }
        Ok(claims)
    }
}
