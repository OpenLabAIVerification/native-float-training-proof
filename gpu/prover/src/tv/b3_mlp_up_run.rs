//! Private Nano MLP Up columns for the early source and late P4 openings.

use ark_ff::Zero;
use std::cell::RefCell;

use crate::c2p_gpu::GpuSeed;
use zkml_reduction::fasr_next::field::{B, embed_i128};
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::b3_gemm_ver::BR14_WGRAD_MASK_LIMIT;
use zkml_reduction::tv::b3_mlp_up::{
    UP_BR14_BASE, UP_LAYER_CELLS, UP_VALUES, forward_claim, mirror_home, source_opening,
};
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout;
use zkml_reduction::wipe::SecretVec;

const UP_MASK_SPACE: u32 = 0x4233_4d55;

struct ForwardUp {
    weight_fracs: [u32; UP_VALUES],
    claims: [Option<LinClaim<E>>; UP_VALUES],
}

thread_local! {
    static FORWARD_UP: RefCell<Option<ForwardUp>> = const { RefCell::new(None) };
}

pub fn record_forward(layer: u32, point: &[E], value: E) -> Result<(), String> {
    FORWARD_UP.with(|state| {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        let index = layer as usize;
        let slot = state
            .claims
            .get_mut(index)
            .ok_or("Nano Up: invalid forward layer")?;
        if slot.is_some() {
            return Err("Nano Up: duplicate forward opening".into());
        }
        *slot =
            Some(forward_claim(layer, state.weight_fracs[index], point, value).map_err(|r| r.why)?);
        Ok(())
    })
}

pub fn take_forward() -> Result<Vec<LinClaim<E>>, String> {
    FORWARD_UP.with(|state| {
        state
            .borrow_mut()
            .take()
            .and_then(|state| state.claims.into_iter().collect())
            .ok_or_else(|| "Nano Up: incomplete forward opening inventory".into())
    })
}

pub fn clear_forward() {
    FORWARD_UP.with(|state| *state.borrow_mut() = None);
}

pub struct MlpUpRun {
    words: SecretVec<B>,
    pads: SecretVec<[B; 4]>,
    weight_fracs: [u32; UP_VALUES],
}

impl MlpUpRun {
    pub fn from_trace(trace: &B3Trace, seed: &GpuSeed) -> Result<Self, String> {
        if trace.layers.len() != UP_VALUES {
            return Err("Nano Up: wrong layer count".into());
        }
        let mut words = SecretVec::with_capacity(UP_VALUES * UP_LAYER_CELLS);
        let mut weight_fracs = [0; UP_VALUES];
        for (index, layer) in trace.layers.iter().enumerate() {
            let up = layer
                .norms
                .iter()
                .find(|norm| norm.site == "N1b")
                .and_then(|norm| norm.legs.first())
                .and_then(|leg| leg.up.as_ref())
                .filter(|up| layer.layer == index && up.len() == UP_LAYER_CELLS)
                .ok_or_else(|| format!("Nano Up: invalid capture at layer {index}"))?;
            for &u in up.iter() {
                words.push(embed_i128(i128::from(u)));
            }
            weight_fracs[index] = u32::try_from(layer.op_fracs.up - layer.op_fracs.normed)
                .map_err(|_| format!("Nano Up: invalid weight frac at layer {index}"))?;
        }
        let raw = seed
            .msc_masks_in(UP_MASK_SPACE, 0, 0, UP_VALUES * 4)
            .map(SecretVec::new)
            .map_err(|r| format!("Nano Up: mask draw: {r:?}"))?;
        if raw.len() != UP_VALUES * 4 {
            return Err("Nano Up: wrong mask draw count".into());
        }
        let pads = SecretVec::new(
            raw.chunks_exact(4)
                .map(|row| std::array::from_fn(|i| B::from(row[i])))
                .collect(),
        );
        Ok(Self {
            words,
            pads,
            weight_fracs,
        })
    }

    pub fn pad(&self, layer: u32) -> Result<&[B; 4], String> {
        self.pads
            .get(layer as usize)
            .ok_or_else(|| "Nano Up: invalid mask layer".into())
    }

    /// Include the reserved wgrad-mask tail in the allocation so the
    /// proof-end setup can install both nonoverlapping spans in one write.
    pub fn pack_br14(&self) -> Result<SecretVec<B>, String> {
        let mut words = SecretVec::new(vec![
            B::zero();
            (BR14_WGRAD_MASK_LIMIT - UP_BR14_BASE) as usize
        ]);
        words[..self.words.len()].copy_from_slice(&self.words);
        for (index, pad) in self.pads.iter().enumerate() {
            let offset = mirror_home(index as u32).map_err(|r| r.why)?;
            let at = (offset - UP_BR14_BASE) as usize;
            words[at..at + 4].copy_from_slice(pad);
        }
        Ok(words)
    }

    pub fn prove_layer(
        &self,
        context: &[u8; 32],
        br14: &[u8; 32],
        layout: &LayerBwdLayout,
        roots: &[[u8; 32]; 3],
    ) -> Result<(LinClaim<E>, LinClaim<E>), String> {
        let l = layout.map.layer;
        let at = l as usize * UP_LAYER_CELLS;
        let mut opening = source_opening(context, br14, roots, l, E::zero()).map_err(|r| r.why)?;
        opening.value = opening
            .evaluate(&self.words[at..at + UP_LAYER_CELLS], self.pad(l)?)
            .map_err(|r| r.why)?;
        opening.claims(layout).map_err(|r| r.why)
    }

    pub fn start_forward(&self) -> Result<(), String> {
        FORWARD_UP.with(|state| {
            let mut state = state.borrow_mut();
            if state.is_some() {
                return Err("Nano Up: forward inventory already started".into());
            }
            *state = Some(ForwardUp {
                weight_fracs: self.weight_fracs,
                claims: std::array::from_fn(|_| None),
            });
            Ok(())
        })
    }
}
