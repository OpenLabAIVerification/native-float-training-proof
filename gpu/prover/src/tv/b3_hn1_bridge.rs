//! Host preparation for the masked Nano HN1 matmul check.
use ark_ff::Zero;

#[cfg(feature = "cuda_kernels")]
use crate::c2p_gpu::GpuSeed;
#[cfg(feature = "cuda_kernels")]
use crate::tv::b3_gemm_gpu::cast_operand;
use crate::tv::b3_gemm_gpu::{B3GemmMasks, B3GemmWitness, CastOperand, prove_b3_gemm_unit};
use zkml_reduction::fasr_next::field::B;
#[cfg(feature = "cuda_kernels")]
use zkml_reduction::fasr_next::field::embed_i128;
use zkml_reduction::goldilocks::{Ext as E, lift};
use zkml_reduction::tv::b3_gemm_ver::home_value;
use zkml_reduction::tv::b3_hn1_bridge::{
    HN1_A_M0_HOME, HN1_A_TILE_HOME, HN1_OUT_HOME, Hn1Claims, Hn1Context, Hn1Message, hn1_challenge,
    hn1_layout, hn1_round_cells, hn1_spec, verify_hn1,
};
#[cfg(feature = "cuda_kernels")]
use zkml_reduction::tv::b3_trace::HeadTrace;
use zkml_reduction::tv::deg5_zc::eq_table;
use zkml_reduction::tv::head_bwd_oracle::OHeadBwdLayout;
use zkml_reduction::wipe::SecretVec;

pub const HN1_MASK_PRF_SPACE: u32 = 0x484E_3153;

pub struct Hn1Run {
    a: CastOperand,
    output: SecretVec<B>,
    masks: B3GemmMasks,
    output_home: SecretVec<B>,
}

impl Hn1Run {
    #[cfg(feature = "cuda_kernels")]
    pub fn from_trace(trace: &HeadTrace, seed: &GpuSeed) -> Result<Self, String> {
        let (spec, plan) = hn1_spec().map_err(|e| e.why)?;
        let cast = trace
            .casts
            .iter()
            .find(|cast| cast.site == "H2")
            .ok_or("missing H2 capture")?;
        let a = cast_operand(cast)?;
        let [leg] = trace.hn1.legs.as_slice() else {
            return Err("expected one HN1 leg".into());
        };
        if leg.n.len() != 1 << spec.out_log_size() {
            return Err("wrong HN1 matmul output length".into());
        }
        let output = SecretVec::new(leg.n.iter().copied().map(embed_i128).collect());
        let mut count = 0;
        B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), true, || {
            count += 1;
            B::zero()
        })?;
        let raw = SecretVec::new(
            seed.msc_masks_in(HN1_MASK_PRF_SPACE, 0, 0, count)
                .map_err(|e| format!("HN1 mask draw: {e:?}"))?,
        );
        if raw.len() != count {
            return Err("wrong HN1 mask draw count".into());
        }
        let mut words = raw.iter().copied();
        let masks = B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), true, || {
            B::from(words.next().expect("checked HN1 mask draw count"))
        })?;
        Self::from_parts(a, output, masks)
    }

    #[cfg(any(feature = "cuda_kernels", feature = "test-support"))]
    pub fn from_parts(
        a: CastOperand,
        output: SecretVec<B>,
        masks: B3GemmMasks,
    ) -> Result<Self, String> {
        let output_home =
            SecretVec::new(masks.out_home().ok_or("missing HN1 output mask")?.to_vec());
        Ok(Self {
            a,
            output,
            masks,
            output_home,
        })
    }

    pub fn head_mask_cells(&self) -> Result<Vec<(u64, &[B])>, String> {
        let (_, plan) = hn1_spec().map_err(|e| e.why)?;
        let blocks = hn1_round_cells(&plan).map_err(|e| e.why)?;
        let [m0, tmul, _] = self.masks.homes.as_slice() else {
            return Err("wrong HN1 operand mask count".into());
        };
        let mut cells = vec![
            (HN1_A_M0_HOME, &m0[..]),
            (HN1_A_TILE_HOME, &tmul[..]),
            (HN1_OUT_HOME, &self.output_home[..]),
        ];
        cells.extend(
            blocks
                .into_iter()
                .zip(self.masks.blocks.iter().map(Vec::as_slice)),
        );
        Ok(cells)
    }

    pub fn model_pad(&self) -> Result<&[B; 4], String> {
        self.masks
            .homes
            .get(2)
            .ok_or_else(|| "missing HN1 model mask".into())
    }

    pub fn prove(
        &self,
        head: &OHeadBwdLayout,
        context: &Hn1Context,
        w_unemb: &[B],
    ) -> Result<(Hn1Message, Hn1Claims), String> {
        let (spec, plan) = hn1_spec().map_err(|e| e.why)?;
        let layout = hn1_layout(head, context.w_unemb_frac, &spec, &plan).map_err(|e| e.why)?;
        let (mut chain, _, mut output) =
            hn1_challenge(context, &spec, E::zero()).map_err(|e| e.why)?;
        let mask = output
            .mask_home
            .ok_or("missing HN1 output mask placement")?;
        let home = self.output_home[..]
            .try_into()
            .map_err(|_| "wrong HN1 output mask length")?;
        output.value = self
            .output
            .iter()
            .zip(eq_table(&output.point))
            .fold(E::zero(), |acc, (&x, w)| acc + w * lift(x))
            + mask.kappa * home_value(home);
        let witness = B3GemmWitness {
            m0_a: &self.a.m0,
            tmul_a: &self.a.tmul,
            m0_b: w_unemb,
            tmul_b: None,
        };
        let (proof, _) =
            prove_b3_gemm_unit(&spec, &layout, &output, &witness, &self.masks, &mut chain)?;
        let message = Hn1Message {
            value: output.value,
            proof,
        };
        let claims = verify_hn1(head, context, &message).map_err(|e| e.why)?;
        Ok((message, claims))
    }
}
