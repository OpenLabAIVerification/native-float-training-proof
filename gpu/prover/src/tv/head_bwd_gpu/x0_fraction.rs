//! Masked proof of the initial BF16 embedding format fraction.

use super::{
    A17DevBuf, B, E, GpuCommitment, HEAD_CELLS, Img, LEAF_WORDS, LeafPlanDev, LuChalDev, MftIn,
    ORACLE_HEAD_BWD, Params, Wiped, arm_masks, canon, eval_logup_leaves_gpu, fill_ft,
    ft_mask_words, gpu_claim, open_head_bwd_lin, pad_zero_dev, stack, upload_at,
};
use ark_ff::Zero;

use crate::c2p_gpu::GpuSeed;
use crate::tv::deg5_zc_gpu::{Kc2HostStatement, Kc2ZcPlanDev, ZcDevOracle, replay_on_host_chain};
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::lift;
use zkml_reduction::tv::b3_gemm_ver::home_value;
use zkml_reduction::tv::deg5_zc::eq_table;
use zkml_reduction::tv::x0_fraction::{
    Context, JOIN_HOME, Proof, SOURCE_HOME, Scope, lookup_challenges,
};
use zkml_reduction::wipe::SecretVec;

const SOURCE_MASK_SPACE: u32 = 0x5830_5041;
const ZC_MASK_SPACE: u32 = 0x5830_5a43;
const FT_MASK_SPACE: u32 = 0x5830_4654;

/// The BR14-side mask must be fixed before committing the existing boundary.
pub(crate) struct X0FractionRun {
    home: SecretVec<[B; 4]>,
}

impl X0FractionRun {
    pub(crate) fn prepare(seed: &GpuSeed) -> Result<Self, String> {
        let words = SecretVec::new(
            seed.msc_masks_in(SOURCE_MASK_SPACE, 0, 0, 4)
                .map_err(|e| format!("Nano x0 fraction source mask: {e:?}"))?,
        );
        let raw: &[u64; 4] = (&words[..])
            .try_into()
            .map_err(|_| "Nano x0 fraction source mask width")?;
        Ok(Self {
            home: SecretVec::new(vec![raw.map(B::from)]),
        })
    }

    pub(crate) fn pack_br14(&self, base: u64, cells: &mut [B]) -> Result<(), String> {
        let at = SOURCE_HOME
            .checked_sub(base)
            .ok_or("Nano x0 fraction mask precedes BR14 extension")? as usize;
        cells
            .get_mut(at..at + 4)
            .ok_or("Nano x0 fraction mask lies outside the BR14 extension")?
            .copy_from_slice(&self.home[0]);
        Ok(())
    }

    pub(crate) fn prove(
        &self,
        context: &Context,
        values: &[B],
    ) -> Result<(Proof, LinClaim<E>), String> {
        let scope = Scope::nano(context.frac, context.embedding_frac)?;
        let seed =
            GpuSeed::fresh().map_err(|e| format!("Nano x0 fraction commitment seed: {e:?}"))?;
        let mut device = A17DevBuf::<u64>::alloc(HEAD_CELLS, true)?;
        device.memset_prefix(HEAD_CELLS, 0)?;
        scope.write_witness(values, |offset, column| {
            let words = Wiped(column.iter().map(|&word| canon(word)).collect());
            upload_at(
                &mut device,
                offset as usize,
                &words.0,
                "Nano x0 fraction witness column",
            )
        })?;
        let home_words = Wiped(self.home[0].iter().map(|&word| canon(word)).collect());
        upload_at(
            &mut device,
            JOIN_HOME as usize,
            &home_words.0,
            "Nano x0 fraction join mask",
        )?;
        commit_masks(&scope, &seed, &mut device)?;
        pad_zero_dev(&device)?;
        // SAFETY: the whole auxiliary oracle is initialized. The allocation
        // remains live with the commitment until the opening has completed.
        let commitment = unsafe {
            GpuCommitment::commit_head_bwd_device(&seed, device.as_ptr(), &Params::SETTLED)
        }
        .map_err(|e| format!("Nano x0 fraction auxiliary commitment: {e:?}"))?;
        let roots = [commitment.data.root(), commitment.mask.root()];
        let mut chain = scope.chain(context, &roots);
        let (point, lambda) = scope.join_point(&mut chain.clone());
        let source_value = values
            .iter()
            .zip(eq_table(&point))
            .map(|(&word, eq)| lift(word) * eq)
            .sum::<E>()
            + lambda * home_value(&self.home[0]);
        let [source, auxiliary] = scope.source_join(&mut chain, source_value)?;
        let attainment = scope
            .attainment
            .as_ref()
            .map(|st| {
                let oracles = [ZcDevOracle {
                    oracle: ORACLE_HEAD_BWD,
                    cells: &device,
                }];
                let mut plan =
                    Kc2ZcPlanDev::from_host(&Kc2HostStatement::from_uniform(st)?, &oracles)?;
                let (proof, state) = plan.prove_to_rust_proof(&chain)?;
                let out = replay_on_host_chain(&mut chain, st, &proof, &state)?;
                Ok::<_, String>((proof, out))
            })
            .transpose()?;

        let lu = lookup_challenges(&mut chain)?;
        let challenge = LuChalDev::from_host(&lu)?;
        let mut stacks = Vec::with_capacity(scope.stacks.len());
        let mut finals = Vec::with_capacity(scope.stacks.len());
        for layout in &scope.stacks {
            let plan = LeafPlanDev::new(&layout.lookups, &layout.tables, &[ORACLE_HEAD_BWD])?;
            let nleaf = plan.nleaf() as usize;
            if nleaf != layout.n_trees() << layout.depth {
                return Err("Nano x0 fraction lookup leaf count".into());
            }
            let mut leaves = A17DevBuf::<u64>::alloc(LEAF_WORDS * nleaf, true)?;
            eval_logup_leaves_gpu(&plan, &[&device], &challenge, &mut leaves)?;
            let input = MftIn {
                t: layout.n_trees() as u32,
                depth: layout.depth as u32,
                leaves: leaves.as_ptr(),
                slot: device.as_ptr(),
                slot_cells: scope.cells_end,
                tail: std::ptr::null(),
                tail_cells: 0,
                rb: layout.geom.rb,
                rf: layout.geom.rf,
                rc: layout.geom.rc,
            };
            let (proof, out, _) = stack(&mut chain, &input, layout, &lu)?;
            stacks.push(proof);
            finals.push(out);
        }
        let claims =
            scope.closing_claims(auxiliary, attainment.as_ref().map(|(_, out)| out), &finals)?;
        let claims = claims
            .iter()
            .map(gpu_claim)
            .collect::<Result<Vec<_>, _>>()?;
        let opening = open_head_bwd_lin(&commitment, &claims, &Params::SETTLED, &mut chain)
            .map_err(|e| format!("Nano x0 fraction auxiliary opening: {e:?}"))?;
        Ok((
            Proof {
                roots,
                source_value,
                stacks,
                attainment: attainment.map(|(proof, _)| proof),
                opening,
            },
            source,
        ))
    }
}

fn commit_masks(scope: &Scope, seed: &GpuSeed, device: &mut A17DevBuf<u64>) -> Result<(), String> {
    let first = scope
        .stacks
        .first()
        .ok_or("Nano x0 fraction has no lookup stacks")?;
    let last = scope
        .stacks
        .last()
        .ok_or("Nano x0 fraction has no lookup stacks")?;
    let start = scope
        .attainment
        .as_ref()
        .and_then(|st| st.layout.blocks.first())
        .copied()
        .map_or(first.geom.rb, |block| block.min(first.geom.rb));
    let mut raw = Wiped(vec![0u64; (scope.cells_end - start) as usize]);
    let mut img = Img {
        w: &mut raw.0,
        base: start,
    };
    if let Some(st) = &scope.attainment {
        let plan = st.resolve().map_err(|e| e.why)?;
        let masks = arm_masks(seed, &plan, st.nf, ZC_MASK_SPACE)?;
        super::put_masks(&mut img, &st.layout, &masks)?;
    }
    let mut csum = super::Guard([B::zero(); 3]);
    for (i, layout) in scope.stacks.iter().enumerate() {
        let masks = Wiped(
            seed.msc_masks_in(FT_MASK_SPACE, i as u32, 0, ft_mask_words(layout)?)
                .map_err(|e| format!("Nano x0 fraction lookup masks: {e:?}"))?,
        );
        fill_ft(&mut img, layout, &masks.0, &mut csum)?;
    }
    for c in 0..3u64 {
        let at = last
            .geom
            .rc_cell(last.k(), (last.n_trees() - 1) as u64, 0, c);
        let word = &mut img.span(at, 1)?[0];
        *word = canon(B::from(*word) - csum[c as usize]);
    }
    upload_at(
        device,
        start as usize,
        &raw.0,
        "Nano x0 fraction masking cells",
    )
}
