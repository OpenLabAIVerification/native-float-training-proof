//! V8 proof schedule for the 88 Nano layer input-gradient GEMMs.

use ark_ff::{One, Zero};
use zkml_verifier::wire::{Reader, WireError};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site};

use super::b3_gemm_ver::{
    B3GemmKind, B3GemmLayout, B3GemmOut, B3GemmPlan, B3GemmProof, B3GemmSpec, B3M0Placement,
    B3OperandSrc, B3OutClaim, B3OutMask, B3OutSlot, BR14_PAD_START, mr14_weight_offset,
    nano_layer_gemm_table, pack_mask_cells, pow2_e, verify_b3_gemm_unit,
};
use super::b3_wgrad_schedule::{WgradOperand, WgradOperandSide, nano_layer_wgrad_slots};
use super::deg5_zc::AtomSpec;
use super::f8_contract::{N_LAYERS, ORACLE_BR14, ORACLE_LAYER_MAIN, ORACLE_MR14, TensorKind};
use super::layer_bwd_oracle::{
    CastSite, LCol, LayerBwdLayout, LayerCastReadSlot, LayerConsumerRead, StarSite,
    append_layer_cast_reads,
};

pub const DGRADS_PER_LAYER: usize = 11;
pub const DGRAD_READS_PER_LAYER: usize = 15;
pub const NANO_DGRAD_MODEL_CLAIMS: usize = 7 * N_LAYERS;
pub const DGRAD_BR14_START: u64 = super::b3_ce_numerators::scope::SOURCE_HOMES[1] + 4;
pub const DGRAD_BR14_END: u64 = DGRAD_BR14_START + 4 * NANO_DGRAD_MODEL_CLAIMS as u64;
const _: () = assert!(DGRAD_BR14_END <= BR14_PAD_START);

const MAGIC: &[u8; 8] = b"TVB3DG01";
const FE_BYTES: usize = 24;

fn bad(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Shape,
        why: format!("Nano dgrad: {}", why.into()),
    }
}

pub fn specs(layer: u32) -> impl Iterator<Item = B3GemmSpec> {
    nano_layer_gemm_table(layer)
        .into_iter()
        .filter(|s| !s.kind.is_wgrad())
}

pub fn weight_index(kind: TensorKind) -> Option<usize> {
    Some(match kind {
        TensorKind::Wq => 0,
        TensorKind::Wk => 1,
        TensorKind::Wv => 2,
        TensorKind::Wo => 3,
        TensorKind::Gate => 4,
        TensorKind::Up => 5,
        TensorKind::Down => 6,
        _ => return None,
    })
}

pub fn weight_home(layer: u32, kind: TensorKind) -> Option<u64> {
    if layer as usize >= N_LAYERS {
        return None;
    }
    Some(DGRAD_BR14_START + 4 * (layer as u64 * 7 + weight_index(kind)? as u64))
}

#[derive(Clone, Copy)]
pub struct DgradContext {
    pub step: [u8; 32],
    pub mr14: [u8; 32],
    pub br14: [u8; 32],
    pub weight_fracs: [[u32; 7]; N_LAYERS],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DgradMessage {
    pub value: E,
    pub proof: B3GemmProof,
}

/// Challenges, column layouts, and row counts come from the compiled plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3DgradPayload {
    pub layers: Vec<Vec<DgradMessage>>,
}

impl B3DgradPayload {
    pub fn encoded_len() -> usize {
        // Each unit carries its masked value, mu, one field per round degree,
        // and one masked evaluation per atom.
        MAGIC.len()
            + FE_BYTES
                * (0..N_LAYERS as u32)
                    .flat_map(specs)
                    .map(|spec| {
                        let plan = spec.plan().expect("compiled Nano dgrad plan");
                        2 + spec.kind.n_atoms() + plan.degs.into_iter().sum::<usize>()
                    })
                    .sum::<usize>()
    }

    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        if self.layers.len() != N_LAYERS {
            return Err(WireError::BadLength);
        }
        let mut out = Vec::with_capacity(Self::encoded_len());
        out.extend_from_slice(MAGIC);
        let mut put = |word: E| {
            let mut bytes = [0; FE_BYTES];
            word.write_le(&mut bytes);
            out.extend_from_slice(&bytes);
        };
        for (layer, messages) in self.layers.iter().enumerate() {
            if messages.len() != DGRADS_PER_LAYER {
                return Err(WireError::BadLength);
            }
            for (spec, message) in specs(layer as u32).zip(messages) {
                let plan = spec.plan().map_err(|_| WireError::BadFraming)?;
                let p = &message.proof;
                if p.finals.len() != spec.kind.n_atoms()
                    || p.rounds.iter().map(Vec::len).ne(plan.degs.into_iter())
                {
                    return Err(WireError::BadLength);
                }
                put(message.value);
                put(p.mu_t);
                for &x in p.rounds.iter().flatten().chain(&p.finals) {
                    put(x);
                }
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() != Self::encoded_len() {
            return Err(WireError::BadLength);
        }
        let mut r = Reader::new(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return Err(WireError::BadFraming);
        }
        let mut get = || E::read_le(r.take(FE_BYTES)?).ok_or(WireError::NonCanonical);
        let mut layers = Vec::with_capacity(N_LAYERS);
        for layer in 0..N_LAYERS as u32 {
            let mut messages = Vec::with_capacity(DGRADS_PER_LAYER);
            for spec in specs(layer) {
                let plan = spec.plan().map_err(|_| WireError::BadFraming)?;
                let value = get()?;
                let mu_t = get()?;
                let rounds = plan
                    .degs
                    .into_iter()
                    .map(|n| (0..n).map(|_| get()).collect())
                    .collect::<Result<Vec<_>, _>>()?;
                let finals = (0..spec.kind.n_atoms())
                    .map(|_| get())
                    .collect::<Result<Vec<_>, _>>()?;
                messages.push(DgradMessage {
                    value,
                    proof: B3GemmProof {
                        mu_t,
                        rounds,
                        finals,
                    },
                });
            }
            layers.push(messages);
        }
        r.finish()?;
        Ok(Self { layers })
    }
}

fn site_for(source: B3OperandSrc, layer: u32) -> Result<CastSite, Refused> {
    match source {
        B3OperandSrc::LayerCast { layer: owner, site } if owner == layer => Ok(site),
        _ => Err(bad("cast belongs to a different layer")),
    }
}

fn spill_base(layout: &LayerBwdLayout) -> Result<u64, Refused> {
    Ok(super::b3_mlp_up::layer_home(layout)? + 4 + 64)
}

pub fn joint_cast_slots(
    lay: &LayerBwdLayout,
) -> Result<(Vec<WgradOperand>, Vec<LayerCastReadSlot>), Refused> {
    let (wgrad, mut slots) = nano_layer_wgrad_slots(lay)?;
    let layer = lay.map.layer;
    let mut sites = Vec::with_capacity(DGRAD_READS_PER_LAYER);
    for spec in specs(layer) {
        sites.push(site_for(spec.op_a, layer)?);
        if spec.kind.has_tmul_b() {
            sites.push(site_for(spec.op_b, layer)?);
        }
    }
    if sites.len() != DGRAD_READS_PER_LAYER {
        return Err(bad("unexpected cast read count"));
    }
    append_layer_cast_reads(lay, &mut slots, &sites, wgrad.len(), spill_base(lay)?).map_err(bad)?;
    Ok((wgrad, slots))
}

pub struct DgradUnit {
    pub spec: B3GemmSpec,
    pub plan: B3GemmPlan,
    pub gemm: B3GemmLayout,
    pub out_home: u64,
    pub weight_frac: Option<u32>,
    a: Operand,
    b: Option<Operand>,
}

struct Operand {
    request: WgradOperand,
    slot: LayerCastReadSlot,
}

pub struct DgradLayer {
    pub slots: Vec<LayerCastReadSlot>,
    pub units: Vec<DgradUnit>,
}

pub struct VerifiedDgrads {
    pub reads: Vec<LayerConsumerRead>,
    pub claims: Vec<LinClaim<E>>,
    pub model: Vec<LinClaim<E>>,
    outputs: Vec<B3GemmOut>,
}

impl DgradLayer {
    pub fn new(lay: &LayerBwdLayout, fracs: &[u32; 7]) -> Result<Self, Refused> {
        let (wgrad, slots) = joint_cast_slots(lay)?;
        let layer = lay.map.layer;
        let mut next = wgrad.len();
        let mut at = spill_base(lay)? + 4 * DGRAD_READS_PER_LAYER as u64;
        let mut units = Vec::with_capacity(DGRADS_PER_LAYER);
        for (row, spec) in specs(layer).enumerate() {
            let plan = spec.plan()?;
            let mut cast = |side, source, log_size| {
                let slot = slots
                    .iter()
                    .copied()
                    .find(|s| s.consumer == Some(next))
                    .ok_or_else(|| bad("missing scheduled cast read"))?;
                next += 1;
                let request = WgradOperand {
                    row,
                    side,
                    source,
                    point_width: log_size as usize,
                    occurrence: 0,
                };
                let (m0, tmul) = request.layer_placements(lay, &slot)?;
                Ok::<_, Refused>((Operand { request, slot }, m0, tmul))
            };
            let (a, m0_a, tmul_a) = cast(WgradOperandSide::A, spec.op_a, spec.a_m0_log_size())?;
            let (b, m0_b, tmul_b, weight_frac) = match spec.op_b {
                B3OperandSrc::Mr14Weight {
                    kind,
                    layer: owner,
                    unemb: false,
                    ..
                } if owner == layer && spec.kind == B3GemmKind::DgradDeg3 => {
                    let i = weight_index(kind).ok_or_else(|| bad("non-matrix weight"))?;
                    let frac = fracs[i];
                    if frac > 135 {
                        return Err(bad("weight fraction exceeds the declared scale domain"));
                    }
                    let (offset, log) = mr14_weight_offset(kind, layer, false)?;
                    if log != spec.b_m0_log_size() {
                        return Err(bad("MR14 matrix width differs from the GEMM"));
                    }
                    let home_cell =
                        weight_home(layer, kind).ok_or_else(|| bad("weight mask home"))?;
                    (
                        None,
                        B3M0Placement::DirectCol {
                            oracle: ORACLE_MR14,
                            offset,
                            home_oracle: ORACLE_BR14,
                            home_cell,
                        },
                        None,
                        Some(frac),
                    )
                }
                B3OperandSrc::LayerCast { .. } if spec.kind == B3GemmKind::DgradDeg4 => {
                    let (b, m0, tmul) = cast(WgradOperandSide::B, spec.op_b, spec.b_m0_log_size())?;
                    (Some(b), m0, Some(tmul), None)
                }
                _ => return Err(bad("unexpected right operand")),
            };
            let (out, _, _) = destination(&spec, lay)?;
            let (blocks, homes, end) = pack_mask_cells(at, &plan.degs, 1)?;
            at = end;
            if end > lay.map.plan.mask_hi {
                return Err(bad("O1 dgrad masks exceed the reserved region"));
            }
            let gemm = B3GemmLayout {
                mask_oracle: ORACLE_LAYER_MAIN,
                blocks,
                out_offset: out.offset,
                m0_a,
                tmul_a,
                m0_b,
                tmul_b,
                weight_scale: weight_frac.map_or(E::one(), |frac| pow2_e(frac as usize)),
            };
            gemm.check(&spec, &plan)?;
            units.push(DgradUnit {
                spec,
                plan,
                gemm,
                out_home: homes[0],
                weight_frac,
                a,
                b,
            });
        }
        if next != wgrad.len() + DGRAD_READS_PER_LAYER || units.len() != DGRADS_PER_LAYER {
            return Err(bad("incomplete per-layer plan"));
        }
        Ok(Self { slots, units })
    }

    pub fn verify(
        &self,
        lay: &LayerBwdLayout,
        context: &DgradContext,
        roots: &[[u8; 32]; 3],
        messages: &[DgradMessage],
    ) -> Result<VerifiedDgrads, Refused> {
        if messages.len() != self.units.len() {
            return Err(bad("incomplete per-layer proofs"));
        }
        let mut verified = VerifiedDgrads {
            reads: Vec::with_capacity(DGRAD_READS_PER_LAYER),
            claims: Vec::new(),
            model: Vec::new(),
            outputs: Vec::with_capacity(DGRADS_PER_LAYER),
        };
        for (unit, message) in self.units.iter().zip(messages) {
            let (mut chain, out_claim, rows) = unit.challenge(context, roots, message.value)?;
            let out = verify_b3_gemm_unit(
                &unit.spec,
                &unit.gemm,
                &out_claim,
                &mut chain,
                &message.proof,
            )?;
            verified
                .claims
                .extend([out.sigma_claim.clone(), out.out_lin_claim.clone()]);
            verified.claims.extend(unit.row_claims(lay, &rows)?);
            unit.a.request.check_layer_tmul(lay, &unit.a.slot, &out)?;
            verified.reads.push(unit.a.request.layer_read(&out)?);
            verified.claims.push(out.tmul_a_claim.clone());
            if let Some(b) = &unit.b {
                b.request.check_layer_tmul(lay, &b.slot, &out)?;
                verified.reads.push(b.request.layer_read(&out)?);
                verified.claims.push(
                    out.tmul_b_claim
                        .clone()
                        .ok_or_else(|| bad("missing right tile read"))?,
                );
            } else {
                verified.model.push(out.m0_b.claim.clone());
            }
            verified.outputs.push(out);
        }
        Ok(verified)
    }

    /// Check every factorized code read against the producer's own LogUp*.
    pub fn check_stars(
        &self,
        lay: &LayerBwdLayout,
        stars: &[StarSite],
        proof: &VerifiedDgrads,
    ) -> Result<(), Refused> {
        if stars.len() != self.slots.len() || self.units.len() != proof.outputs.len() {
            return Err(bad("incomplete layer cast opening"));
        }
        for (unit, output) in self.units.iter().zip(&proof.outputs) {
            for operand in std::iter::once(&unit.a).chain(unit.b.iter()) {
                let index = self
                    .slots
                    .iter()
                    .position(|s| *s == operand.slot)
                    .ok_or_else(|| bad("cast read is missing from the authenticated schedule"))?;
                operand.request.check_layer_m0(
                    lay.map.layer,
                    &stars[index],
                    operand.request.m0(output),
                )?;
            }
        }
        Ok(())
    }
}

fn destination(
    spec: &B3GemmSpec,
    lay: &LayerBwdLayout,
) -> Result<(AtomSpec, (AtomSpec, i64), AtomSpec), Refused> {
    let B3OutSlot::LayerNorm {
        layer,
        site,
        leg,
        log_size,
    } = spec.out_slot
    else {
        return Err(bad("missing normalizer destination"));
    };
    if layer != lay.map.layer {
        return Err(bad("destination belongs to another layer"));
    }
    let normalizer = lay
        .norms
        .iter()
        .find(|g| g.site == site)
        .and_then(|g| g.legs.get(leg as usize))
        .ok_or_else(|| bad("unknown normalizer leg"))?;
    let [(1, atoms)] = normalizer.n.as_slice() else {
        return Err(bad("normalizer requires a direct GEMM result"));
    };
    let [n] = atoms.as_slice() else {
        return Err(bad("normalizer result is not a contiguous column"));
    };
    let rows = spec.log_m + spec.log_batch;
    if n.log_size != log_size
        || log_size != spec.out_log_size()
        || [normalizer.e_in.0, normalizer.rnz]
            .iter()
            .any(|a| a.log_size != rows)
        || [*n, normalizer.e_in.0, normalizer.rnz]
            .iter()
            .any(|a| a.oracle != ORACLE_LAYER_MAIN)
    {
        return Err(bad(
            "normalizer input geometry differs from the compiled GEMM",
        ));
    }
    Ok((*n, normalizer.e_in, normalizer.rnz))
}

impl DgradUnit {
    pub fn challenge(
        &self,
        ctx: &DgradContext,
        roots: &[[u8; 32]; 3],
        value: E,
    ) -> Result<(Blake3Chain, B3OutClaim, Vec<E>), Refused> {
        let mut ch = Blake3Chain::new(b"tv/b3/dgrad-v8", MODE_H1K3E, FIELD_GF3, &ctx.step);
        ch.absorb(Tag::new(b"dgrad/name"), self.spec.name.as_bytes());
        ch.absorb(Tag::new(b"dgrad/mr14"), &ctx.mr14);
        ch.absorb(Tag::new(b"dgrad/br14"), &ctx.br14);
        for root in roots {
            ch.absorb(Tag::new(b"dgrad/layer-root"), root);
        }
        let point = challenges(
            &mut ch,
            Tag::new(b"dgrad/out"),
            self.spec.out_log_size() as usize,
        );
        let rows = challenges(
            &mut ch,
            Tag::new(b"dgrad/rows"),
            (self.spec.log_m + self.spec.log_batch) as usize,
        );
        let kappa = E::challenge(&mut ch, Tag::new(b"dgrad/out-mask"));
        if kappa.is_zero() {
            return Err(bad("zero dgrad output mask coefficient"));
        }
        let claim = B3OutClaim {
            point,
            value,
            mask_home: Some(B3OutMask::same_oracle(
                ORACLE_LAYER_MAIN,
                self.out_home,
                kappa,
            )),
        };
        Ok((ch, claim, rows))
    }

    fn row_claims(&self, lay: &LayerBwdLayout, rows: &[E]) -> Result<[LinClaim<E>; 2], Refused> {
        let (_, (e_in, offset), active) = destination(&self.spec, lay)?;
        let head_start = self.spec.log_m as usize;
        let rows_len = head_start + self.spec.log_batch as usize;
        if rows.len() != rows_len {
            return Err(bad("row challenge width"));
        }
        let block_bits = self.spec.out_block_bits as usize;
        let split = head_start - block_bits;
        // Cast A is [head, token]. Norm legs pack [token_block, head, token_in_block].
        let out_rows = [
            &rows[..split],
            &rows[head_start..],
            &rows[split..head_start],
        ]
        .concat();
        let term = |col: AtomSpec, point: &[E], coef| {
            if col.log_size as usize != point.len() || col.oracle != ORACLE_LAYER_MAIN {
                return Err(bad("row metadata opening geometry"));
            }
            Ok(LinTerm {
                oracle: col.oracle,
                offset: col.offset,
                log_size: col.log_size,
                point: point.to_vec(),
                coef,
            })
        };
        let a = &lay.casts[self.a.slot.cast_index];
        let mut exponent = vec![
            term(e_in, &out_rows, E::one())?,
            term(a.need(LCol::EFloor).map_err(bad)?, rows, -E::one())?,
        ];
        let shift = if let Some(b) = &self.b {
            let b_floor = lay.casts[b.slot.cast_index]
                .need(LCol::EFloor)
                .map_err(bad)?;
            // B uses one floor per KV head (constant for shared K/V).
            exponent.push(term(
                b_floor,
                &rows[rows_len - self.spec.log_b_batch as usize..],
                -E::one(),
            )?);
            -18
        } else {
            -9 - i128::from(
                self.weight_frac
                    .ok_or_else(|| bad("missing dgrad weight exponent"))?,
            )
        };
        let exponent = LinClaim {
            terms: exponent,
            value: lift(embed_i128(shift - i128::from(offset))),
        }
        .canonical();
        let active = LinClaim {
            terms: vec![
                term(active, &out_rows, E::one())?,
                term(a.need(LCol::RowNz).map_err(bad)?, rows, -E::one())?,
            ],
            value: E::zero(),
        }
        .canonical();
        Ok([exponent, active])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in};
    use crate::tv::m1_bwd_chain::layers_b3::{layers_b3_layout_ops, layers_b3_stacks_for_reads};
    use std::collections::BTreeSet;

    #[test]
    fn compiled_dgrad_slots_stay_disjoint_on_all_eight_layers() {
        let mut model_homes = BTreeSet::new();
        for layer in 0..N_LAYERS as u32 {
            let layout = layers_b3_layout_ops(layer, &[1; 1024], [6, 5]).unwrap();
            let (_, original) = nano_layer_wgrad_slots(&layout).unwrap();
            let plan = DgradLayer::new(&layout, &[15; 7])
                .unwrap_or_else(|e| panic!("layer {layer}: {}", e.why));
            layers_b3_stacks_for_reads(&layout, &plan.slots).unwrap();
            assert_eq!(plan.slots.len(), original.len());
            assert_eq!(plan.units.len(), DGRADS_PER_LAYER);
            let mut homes = BTreeSet::new();
            let mut reserve = |base: u64, cells: u64| {
                assert!(base >= layout.map.plan.mask_lo && base + cells <= layout.map.plan.mask_hi);
                for word in base..base + cells {
                    assert!(homes.insert(word), "layer {layer}: overlapping cell {word}");
                }
            };
            let mut reads = 0;
            for (old, new) in original.iter().zip(&plan.slots) {
                assert_eq!((new.y1, new.home), (old.y1, old.home));
                if old.consumer.is_some() {
                    assert_eq!(new, old);
                }
                if new.consumer != old.consumer {
                    reads += 1;
                    assert!(
                        new.tile_home
                            .is_some_and(|at| at >= spill_base(&layout).unwrap())
                    );
                }
                reserve(new.home, 4);
                if let Some(home) = new.tile_home {
                    reserve(home, 4);
                }
            }
            assert_eq!(reads, DGRAD_READS_PER_LAYER);
            let mut row_claims = Vec::new();
            for unit in &plan.units {
                assert!(
                    unit.out_home
                        >= spill_base(&layout).unwrap() + 4 * DGRAD_READS_PER_LAYER as u64
                );
                reserve(unit.out_home, 4);
                for (&base, &degree) in unit.gemm.blocks.iter().zip(&unit.plan.degs) {
                    reserve(
                        base,
                        super::super::b3_gemm_ver::block_cells(degree).unwrap(),
                    );
                }
                if let B3OperandSrc::Mr14Weight { kind, .. } = unit.spec.op_b {
                    let at = weight_home(layer, kind).unwrap();
                    assert!((DGRAD_BR14_START..DGRAD_BR14_END).contains(&at));
                    assert!(model_homes.insert(at));
                }
                let rows = (0..unit.spec.log_m + unit.spec.log_batch)
                    .map(|i| lift((i as u64 + 3).into()))
                    .collect::<Vec<_>>();
                row_claims.extend(unit.row_claims(&layout, &rows).unwrap());
            }
            row_claims.sort_by_cached_key(LinClaim::encode);
            assert!(check_forms_in(OpeningKind::Layer, &row_claims).is_some());
        }
        assert_eq!(model_homes.len(), NANO_DGRAD_MODEL_CLAIMS);
    }

    #[test]
    fn compiled_dgrad_payload_round_trips_exact_inventory() {
        let layers = (0..N_LAYERS as u32)
            .map(|layer| {
                specs(layer)
                    .enumerate()
                    .map(|(index, spec)| {
                        let plan = spec.plan().unwrap();
                        DgradMessage {
                            value: lift((100 * u64::from(layer) + index as u64).into()),
                            proof: B3GemmProof {
                                mu_t: E::one(),
                                rounds: plan.degs.into_iter().map(|n| vec![E::one(); n]).collect(),
                                finals: vec![E::one(); spec.kind.n_atoms()],
                            },
                        }
                    })
                    .collect()
            })
            .collect();
        let payload = B3DgradPayload { layers };
        let bytes = payload.encode().unwrap();
        assert_eq!(bytes.len(), B3DgradPayload::encoded_len());
        assert_eq!(B3DgradPayload::decode(&bytes), Ok(payload));
        assert_eq!(
            B3DgradPayload::decode(&bytes[..bytes.len() - 1]),
            Err(WireError::BadLength)
        );
    }
}
