//! Four hiding CUDA proofs of exact A17 scales on the committed B.2 dlogits.

use crate::c2p_gpu::{GpuCommitment, GpuSeed, open_head_bwd_lin};
use crate::tv::deg5_zc_gpu::{Kc2HostStatement, Kc2ZcPlanDev, ZcDevOracle, ZcTxState};
use crate::tv::scale_a17_gpu::A17DevBuf;
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p_verify::v4::PeOpts;
use zkml_reduction::fasr_next::c2p_verify::verify::HEAD_BWD_SHAPE;
use zkml_reduction::fasr_next::field::{B, canon};
use zkml_reduction::fasr_next::fs::Blake3Chain;
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::b3_dlogits_a17::exact::prover::{scratch_home, write_auxiliary_cells};
use zkml_reduction::tv::b3_dlogits_a17::exact::{
    A17_END_HOME_BASE, A17_SLICE_LOG, A17_SLICES, A17Proof, A17SliceLayout, A17SliceProof,
    GNF_A17_HOME, GNF_A17_LOG_LEN, GNF_A17_SOURCE, GnfA17Proof, a17_layouts, gnf_a17_layout,
};
use zkml_reduction::tv::deg5_zc::prover::ZcMasks;
use zkml_reduction::tv::deg5_zc::{ZcProof, ZcStatement};
use zkml_reduction::tv::f8_contract::ORACLE_BR14;
use zkml_reduction::tv::head_bwd_oracle::ORACLE_HEAD_BWD;
use zkml_reduction::wipe::{SecretVec, scrub_vec};

const A17_SOURCE_MASK_SPACE: u32 = 0x4131_3744;
const A17_ZC_MASK_SPACE: u32 = 0x4131_375a;
const GNF_A17_SOURCE_MASK_SPACE: u32 = 0x4131_3747;

pub(super) struct PreparedA17 {
    homes: SecretVec<B>,
}

pub(super) struct PreparedGnfA17 {
    homes: SecretVec<B>,
    words: Option<SecretVec<B>>,
}

impl PreparedGnfA17 {
    pub(super) fn prepare(seed: &GpuSeed) -> Result<Self, String> {
        let raw = seed
            .msc_masks_in(GNF_A17_SOURCE_MASK_SPACE, 0, 0, 4)
            .map(SecretVec::new)
            .map_err(|why| format!("Nano GNF A17 source mask: {why:?}"))?;
        if raw.len() != 4 {
            return Err("Nano GNF A17 source mask count".into());
        }
        Ok(Self {
            homes: SecretVec::new(raw.iter().copied().map(B::from).collect()),
            words: None,
        })
    }

    pub(super) fn capture(&mut self, gnf: &[B]) -> Result<(), String> {
        if gnf.len() != 1 << GNF_A17_LOG_LEN || self.words.is_some() {
            return Err("Nano GNF A17 operand shape or duplicate capture".into());
        }
        self.words = Some(SecretVec::new(gnf.to_vec()));
        Ok(())
    }

    pub(super) fn pack_br14(&self, base: u64, words: &mut [B]) -> Result<(), String> {
        let gnf = self.words.as_deref().ok_or("Nano GNF A17 operand was not captured")?;
        let at = GNF_A17_SOURCE
            .checked_sub(base)
            .ok_or("Nano GNF A17 operand before BR14 region")? as usize;
        let home = GNF_A17_HOME
            .checked_sub(base)
            .ok_or("Nano GNF A17 source home before BR14 region")? as usize;
        words
            .get_mut(at..at + gnf.len())
            .ok_or("Nano GNF A17 operand off BR14")?
            .copy_from_slice(gnf);
        words
            .get_mut(home..home + self.homes.len())
            .ok_or("Nano GNF A17 source home off BR14")?
            .copy_from_slice(&self.homes);
        Ok(())
    }

    pub(super) fn prove(
        &self,
        shape: (u32, u32, u32),
        context: &[u8; 32],
        br14: &[u8; 32],
    ) -> Result<(GnfA17Proof, LinClaim<E>), String> {
        let gnf = self.words.as_deref().ok_or("Nano GNF A17 operand was not captured")?;
        let layout = gnf_a17_layout(shape, PeOpts::M1_BWD_CHAIN).map_err(|r| r.why)?;
        let home = (&self.homes[..]).try_into().map_err(|_| "Nano GNF A17 source mask shape")?;
        let (proof, claim) = prove_slice(&layout, context, br14, gnf, home)?;
        Ok((GnfA17Proof(proof), claim))
    }
}

impl PreparedA17 {
    pub(super) fn prepare(seed: &GpuSeed) -> Result<Self, String> {
        let raw = seed
            .msc_masks_in(A17_SOURCE_MASK_SPACE, 0, 0, 4 * A17_SLICES)
            .map(SecretVec::new)
            .map_err(|why| format!("Nano A17 source masks: {why:?}"))?;
        if raw.len() != 4 * A17_SLICES {
            return Err("Nano A17 source mask count".into());
        }
        Ok(Self {
            homes: SecretVec::new(raw.iter().copied().map(B::from).collect()),
        })
    }

    pub(super) fn pack_br14(&self, base: u64, words: &mut [B]) -> Result<(), String> {
        let at = A17_END_HOME_BASE
            .checked_sub(base)
            .ok_or("Nano A17 source home before BR14 region")? as usize;
        let span = words
            .get_mut(at..at + self.homes.len())
            .ok_or("Nano A17 source homes off BR14")?;
        span.copy_from_slice(&self.homes);
        Ok(())
    }

    pub(super) fn prove(
        &self,
        shape: (u32, u32, u32),
        context: &[u8; 32],
        br14: &[u8; 32],
        values: &[B],
    ) -> Result<(A17Proof, [LinClaim<E>; A17_SLICES]), String> {
        const SLICE_LEN: usize = 1 << A17_SLICE_LOG;
        if values.len() != A17_SLICES * SLICE_LEN {
            return Err("Nano A17 dlogits shape".into());
        }
        let layouts = a17_layouts(shape, PeOpts::M1_BWD_CHAIN).map_err(|r| r.why)?;
        let mut proofs = Vec::with_capacity(A17_SLICES);
        let mut end = Vec::with_capacity(A17_SLICES);
        for (i, (layout, input)) in layouts
            .iter()
            .zip(values.chunks_exact(SLICE_LEN))
            .enumerate()
        {
            let home = self.homes[4 * i..4 * i + 4]
                .try_into()
                .map_err(|_| "Nano A17 source mask shape")?;
            let (proof, claim) = prove_slice(layout, context, br14, input, home)?;
            proofs.push(proof);
            end.push(claim);
        }
        Ok((
            A17Proof(
                proofs
                    .try_into()
                    .map_err(|_| "Nano A17 proof slice count")?,
            ),
            end.try_into().map_err(|_| "Nano A17 claims slice count")?,
        ))
    }
}

struct Masks([ZcMasks; 2]);

impl Drop for Masks {
    fn drop(&mut self) {
        for masks in &mut self.0 {
            for block in &mut masks.blocks {
                scrub_vec(block);
            }
            scrub_vec(&mut masks.homes);
        }
    }
}

fn zc_masks(seed: &GpuSeed, st: &ZcStatement, instance: u32) -> Result<ZcMasks, String> {
    let plan = st.resolve().map_err(|r| r.why)?;
    let mut n = 0;
    ZcMasks::from_fn(&plan, st.nf, || {
        n += 1;
        B::from(0u64)
    })?;
    let raw = seed
        .msc_masks_in(A17_ZC_MASK_SPACE, instance, 0, n)
        .map(SecretVec::new)
        .map_err(|why| format!("Nano A17 ZC masks: {why:?}"))?;
    if raw.len() != n {
        return Err("Nano A17 ZC mask count".into());
    }
    let mut cells = raw.iter().copied();
    ZcMasks::from_fn(&plan, st.nf, || {
        B::from(cells.next().expect("checked draw count"))
    })
}

fn upload(buffer: &mut A17DevBuf<u64>, offset: u64, cells: &[B]) -> Result<(), String> {
    let raw = SecretVec::new(cells.iter().map(|&b| canon(b)).collect());
    buffer.upload_at(offset as usize, &raw)
}

fn prove_zc(
    st: &ZcStatement,
    oracles: &[ZcDevOracle<'_>],
    chain: &Blake3Chain,
) -> Result<(ZcProof, ZcTxState), String> {
    Kc2ZcPlanDev::from_host(&Kc2HostStatement::from_uniform(st)?, oracles)?
        .prove_to_rust_proof(chain)
}

fn prove_slice(
    layout: &A17SliceLayout,
    context: &[u8; 32],
    br14: &[u8; 32],
    input: &[B],
    home: &[B; 4],
) -> Result<(A17SliceProof, LinClaim<E>), String> {
    // Head and A17 openings use the same C2 geometry. Distinct fresh seed
    // per slice prevents any reuse of a head opening's salts and pads.
    let seed = GpuSeed::fresh().map_err(|why| format!("Nano A17 commitment seed: {why:?}"))?;
    let [max_st, scale_st] = layout.statements();
    let mut masks = Masks([zc_masks(&seed, max_st, 0)?, zc_masks(&seed, scale_st, 1)?]);
    masks.0[0].homes[0].copy_from_slice(home);

    let n = 1 << HEAD_BWD_SHAPE.log_n;
    let mut aux = A17DevBuf::<u64>::alloc(n, true)?;
    aux.memset_prefix(n, 0)?;
    write_auxiliary_cells(layout, input, &masks.0, |at, col| upload(&mut aux, at, col))?;
    let commit = unsafe {
        // SAFETY: aux has exactly 2^26 initialized canonical device words,
        // and remains live and unchanged throughout the commitment call.
        GpuCommitment::commit_head_bwd_device(&seed, aux.as_ptr(), &Params::SETTLED)
    }
    .map_err(|why| format!("Nano A17 auxiliary commitment: {why:?}"))?;
    let roots = [commit.data.root(), commit.mask.root()];

    // Reset only the workspace after committing. This home is opened at its
    // precommitted location on BR14. No auxiliary opening asks for it.
    upload(&mut aux, scratch_home(layout), home)?;
    let source_n = layout.source.offset as usize + input.len();
    let mut source = A17DevBuf::<u64>::alloc(source_n, true)?;
    source.memset_prefix(source_n, 0)?;
    upload(&mut source, layout.source.offset, input)?;
    let oracles = [
        ZcDevOracle {
            oracle: ORACLE_BR14,
            cells: &source,
        },
        ZcDevOracle {
            oracle: ORACLE_HEAD_BWD,
            cells: &aux,
        },
    ];

    let mut chain = layout.chain(context, br14, &roots);
    let (maxima, max_tx) = prove_zc(max_st, &oracles, &chain)?;
    let mut replay = chain.clone();
    crate::tv::deg5_zc_gpu::replay_on_host_chain(&mut replay, max_st, &maxima, &max_tx)?;
    let (end, mut claims) = layout
        .check_maxima(&mut chain, &maxima)
        .map_err(|r| r.why)?;
    let (scales, scale_tx) = prove_zc(scale_st, &oracles, &chain)?;
    let mut replay = chain.clone();
    crate::tv::deg5_zc_gpu::replay_on_host_chain(&mut replay, scale_st, &scales, &scale_tx)?;
    claims.extend(
        layout
            .check_scales(&mut chain, &scales)
            .map_err(|r| r.why)?,
    );
    let gpu_claims = claims
        .iter()
        .map(crate::tv::head_bwd_gpu::gpu_claim)
        .collect::<Result<Vec<_>, _>>()?;
    let opening = open_head_bwd_lin(&commit, &gpu_claims, &Params::SETTLED, &mut chain)
        .map_err(|why| format!("Nano A17 auxiliary opening: {why:?}"))?;
    Ok((
        A17SliceProof {
            roots,
            maxima,
            scales,
            opening,
        },
        end,
    ))
}
