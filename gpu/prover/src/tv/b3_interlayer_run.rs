//! Committed inter-layer gradient mirrors and masked opening witnesses.

use ark_ff::Zero;

use crate::c2p_gpu::GpuSeed;
use zkml_reduction::fasr_next::field::{B, embed_i128};
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::b3_interlayer_handoff::{
    INTERLAYER_LIMIT, LINKS, LinkPart, LinkSide, link_activity_column, link_br14_home, link_claims,
    link_column, link_opening_with_activity, link_value_index, link_value_with_activity,
};
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout;
use zkml_reduction::wipe::SecretVec;

const INTERLAYER_MASK_SPACE: u32 = 0x4233_494c;

pub struct InterlayerRun {
    mirrors: Vec<[SecretVec<B>; 2]>,
    activity: SecretVec<[B; 2]>,
    pads: SecretVec<[B; 4]>,
}

pub struct InterlayerLayerClaims {
    pub layer: Vec<LinClaim<E>>,
    pub end: Vec<LinClaim<E>>,
    pub values: Vec<(usize, E)>,
}

pub fn layer_links(layer: u32) -> impl Iterator<Item = (u32, LinkSide, LinkPart)> {
    let producer = layer.checked_sub(1).filter(|&consumer| consumer < LINKS);
    let consumer = (layer < LINKS).then_some(layer);
    [
        (producer, LinkSide::Producer),
        (consumer, LinkSide::Consumer),
    ]
    .into_iter()
    .filter_map(|(layer, side)| layer.map(|layer| (layer, side)))
    .flat_map(|(layer, side)| LinkPart::ALL.map(|part| (layer, side, part)))
}

impl InterlayerRun {
    pub fn from_trace(trace: &B3Trace, seed: &GpuSeed) -> Result<Self, String> {
        let mut mirrors = Vec::with_capacity(LINKS as usize);
        let mut activity = SecretVec::with_capacity(LINKS as usize);
        for consumer in 0..LINKS as usize {
            let layer = trace
                .layers
                .get(consumer)
                .filter(|layer| layer.layer == consumer)
                .ok_or("missing inter-layer consumer capture")?;
            let cast = layer
                .casts
                .iter()
                .find(|cast| cast.site == "L1")
                .ok_or("missing inter-layer L1 capture")?;
            if (cast.rows, cast.k, cast.tile) != (256, 256, 128)
                || cast.w.len() != 256 * 256
                || cast.grid.len() != 256 * 2
                || cast
                    .grid
                    .chunks_exact(256)
                    .any(|group| group.iter().any(|&g| g != group[0]))
            {
                return Err(format!(
                    "inter-layer L1 layout differs for layer {consumer}"
                ));
            }
            let flags = trace
                .layers
                .get(consumer + 1)
                .filter(|layer| layer.layer == consumer + 1)
                .and_then(|layer| layer.norms.iter().find(|norm| norm.site == "N15+N16"))
                .map(|norm| &norm.blk_nz[..])
                .filter(|flags| flags.len() == 2 && flags.iter().all(|&flag| flag <= 1))
                .ok_or("missing inter-layer producer activity")?;
            let n5 = layer
                .norms
                .iter()
                .find(|g| g.site == "N4+N5")
                .and_then(|g| g.legs.get(1))
                .ok_or("missing inter-layer residual consumer")?;
            if !n5.block_meta || n5.row_nz[..] != *flags {
                return Err(format!(
                    "inter-layer residual activity differs for layer {consumer}"
                ));
            }
            activity.push(std::array::from_fn(|i| B::from(u64::from(flags[i]))));
            mirrors.push([
                SecretVec::new(
                    cast.w
                        .iter()
                        .map(|&word| embed_i128(i128::from(word)))
                        .collect(),
                ),
                SecretVec::new(
                    cast.grid
                        .chunks_exact(256)
                        .map(|rows| embed_i128(i128::from(rows[0])))
                        .collect(),
                ),
            ]);
        }
        let count = LINKS as usize * LinkSide::ALL.len() * LinkPart::ALL.len() * 4;
        let raw = seed
            .msc_masks_in(INTERLAYER_MASK_SPACE, 0, 0, count)
            .map(SecretVec::new)
            .map_err(|why| format!("inter-layer handoff masks: {why:?}"))?;
        if raw.len() != count {
            return Err("inter-layer handoff mask draw count".into());
        }
        let pads = SecretVec::new(
            raw.chunks_exact(4)
                .map(|group| std::array::from_fn(|i| B::from(group[i])))
                .collect(),
        );
        Ok(Self {
            mirrors,
            activity,
            pads,
        })
    }

    pub fn home(&self, consumer: u32, side: LinkSide, part: LinkPart) -> &[B; 4] {
        &self.pads[link_value_index(consumer, side, part)]
    }

    /// Write only the mirror and mask spans at the offsets used by O_end.
    pub fn pack_br14(&self, base: u64, words: &mut [B]) -> Result<(), String> {
        if base + words.len() as u64 != INTERLAYER_LIMIT {
            return Err("inter-layer BR14 pack bounds".into());
        }
        for consumer in 0..LINKS {
            let activity = link_activity_column(consumer).map_err(|why| why.why)?;
            let at = activity
                .offset
                .checked_sub(base)
                .ok_or("inter-layer BR14 activity base")? as usize;
            words
                .get_mut(at..at + 2)
                .ok_or("inter-layer BR14 activity range")?
                .copy_from_slice(&self.activity[consumer as usize]);
            for part in LinkPart::ALL {
                let source = &self.mirrors[consumer as usize][part.index()];
                let a = link_column(consumer, part).map_err(|why| why.why)?;
                let at = (a.offset - base) as usize;
                if source.len() != 1 << a.log_size {
                    return Err("inter-layer BR14 mirror shape".into());
                }
                words[at..at + source.len()].copy_from_slice(source);
                for side in LinkSide::ALL {
                    let at = (link_br14_home(consumer, side, part).map_err(|why| why.why)? - base)
                        as usize;
                    words[at..at + 4].copy_from_slice(self.home(consumer, side, part));
                }
            }
        }
        Ok(())
    }

    pub fn prove_layer(
        &self,
        context: &[u8; 32],
        br14: &[u8; 32],
        layout: &LayerBwdLayout,
        roots: &[[u8; 32]; 3],
    ) -> Result<InterlayerLayerClaims, String> {
        let mut proofs = InterlayerLayerClaims {
            layer: Vec::new(),
            end: Vec::new(),
            values: Vec::new(),
        };
        for (consumer, side, part) in layer_links(layout.map.layer) {
            let mut opening =
                link_opening_with_activity(context, br14, roots, consumer, side, part, E::zero())
                    .map_err(|why| why.why)?;
            let activity =
                (part == LinkPart::Exponent).then_some(&self.activity[consumer as usize][..]);
            opening.value = link_value_with_activity(
                &opening,
                &self.mirrors[consumer as usize][part.index()],
                activity,
                self.home(consumer, side, part),
            )
            .map_err(|why| why.why)?;
            let (layer, end) = link_claims(layout, &opening).map_err(|why| why.why)?;
            proofs
                .values
                .push((link_value_index(consumer, side, part), opening.value));
            proofs.layer.push(layer);
            proofs.end.push(end);
        }
        Ok(proofs)
    }
}
