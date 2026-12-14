//! Separate hiding commitment and GPU proving scope for Nano loss numerators.

use super::{
    B, BzcHostStatement, E, GpuCommitment, HEAD_CELLS, HeadBwdCommit, Img, LuChalDev, MftIn,
    ORACLE_HEAD_BWD, Params, Wiped, ZcDevOracle, arm_masks, canon, eval_logup_leaves_gpu, fill_ft,
    ft_mask_words, gpu_claim, open_head_bwd_lin, pad_zero_dev, prove_bzc_gpu,
    range_mults_dev, stack, upload_at,
};
use ark_ff::Zero;

use crate::c2p_gpu::GpuSeed;
use crate::tv::scale_a17_gpu::A17DevBuf;
use zkml_reduction::fasr_next::msc::LinClaim;
use zkml_reduction::transcript::Transcript;
use zkml_reduction::tv::b3_ce_numerators::scope::{
    CeScope, CeWire, lookup_challenges, scope_chain,
};
use zkml_reduction::tv::b3_ce_numerators::{CeJoin, CeJoinContext, Witness};
use zkml_reduction::tv::m1_bwd_chain::head_b3::{head_b3_layout, head_b3_targets};
use zkml_reduction::wipe::SecretVec;

const ARM_PRF: u32 = 0x4345_5a43;
const FT_PRF: u32 = 0x4345_4654;
const JOIN_PRF: u32 = 0x4345_4a4e;

pub struct CeRun<'s> {
    commit: HeadBwdCommit<'s>,
    buf: A17DevBuf<u64>,
    scope: CeScope,
    witness: Witness,
    homes: SecretVec<[B; 4]>,
}

impl<'s> CeRun<'s> {
    pub fn commit(
        seed: &'s GpuSeed,
        logits: &[B],
        logit_frac: u32,
        normed_frac: u32,
        tokens: &[u32],
    ) -> Result<Self, String> {
        let head = head_b3_layout(normed_frac, head_b3_targets(tokens)?)?;
        let scope = CeScope::nano(logit_frac, &head)?;
        let witness = scope.layout.witness(logits)?;
        let words = Wiped(
            seed.msc_masks_in(JOIN_PRF, 0, 0, 12)
                .map_err(|e| format!("CE join masks: {e:?}"))?,
        );
        let homes = SecretVec::new(
            words
                .0
                .chunks_exact(4)
                .map(|x| std::array::from_fn(|i| B::from(x[i])))
                .collect(),
        );
        drop(words);
        let mut buf = A17DevBuf::<u64>::alloc(HEAD_CELLS, true)?;
        buf.memset_prefix(HEAD_CELLS, 0)?;
        for (a, col) in scope.layout.aux_atoms().iter().zip(&witness.cols) {
            let words = Wiped(col.iter().map(|&v| canon(v)).collect());
            upload_at(&mut buf, a.offset as usize, &words.0, "CE witness column")?;
        }
        let plan = scope.layout.statement.resolve().map_err(|r| r.why)?;
        let masks = arm_masks(seed, &plan, scope.layout.statement.nf, ARM_PRF)?;
        let base = *scope
            .layout
            .statement
            .layout
            .blocks
            .first()
            .ok_or("CE round blocks")?;
        let mut cells = Wiped(vec![0u64; (scope.cells_end - base) as usize]);
        let mut img = Img {
            w: &mut cells.0,
            base,
        };
        super::put_masks(&mut img, &scope.layout.statement.layout, &masks)?;
        for kind in CeJoin::ALL {
            img.put(scope.layout.join_home(kind), &homes[kind.index()])?;
        }
        let mut csum = super::Guard([B::zero(); 3]);
        for (j, arg) in scope.stacks.iter().enumerate() {
            let n = ft_mask_words(arg)?;
            let words = Wiped(
                seed.msc_masks_in(FT_PRF, j as u32, 0, n)
                    .map_err(|e| format!("CE lookup masks: {e:?}"))?,
            );
            fill_ft(&mut img, arg, &words.0, &mut csum)?;
        }
        let last = scope.stacks.last().ok_or("CE lookup stacks")?;
        for c in 0..3u64 {
            let at = last.geom.rc_cell(last.k(), last.n_trees() as u64 - 1, 0, c);
            let x = &mut img.span(at, 1)?[0];
            *x = canon(B::from(*x) - csum[c as usize]);
        }
        upload_at(&mut buf, base as usize, &cells.0, "CE masking cells")?;
        drop((cells, masks, csum));
        range_mults_dev(
            &mut buf,
            &scope.layout.lookups,
            std::slice::from_ref(&scope.layout.range_table),
        )?;
        // The CE witness already visits every input to the public exp table.
        // Commit those counts with the tuple values for the same LogUp proof.
        upload_at(
            &mut buf,
            scope.layout.exp_table.mult.offset as usize,
            &witness.exp_multiplicities,
            "CE exp multiplicities",
        )?;
        pad_zero_dev(&buf)?;
        // SAFETY: buf owns the full HEAD_CELLS range and the scoped commitment
        // cannot borrow the distinct CE seed beyond this run.
        let commit =
            unsafe { GpuCommitment::commit_head_bwd_device(seed, buf.as_ptr(), &Params::SETTLED) }
                .map_err(|e| format!("CE scoped commitment: {e:?}"))?;
        Ok(Self {
            commit,
            buf,
            scope,
            witness,
            homes,
        })
    }

    pub fn roots(&self) -> [[u8; 32]; 2] {
        [self.commit.data.root(), self.commit.mask.root()]
    }

    pub fn source_home(&self, kind: CeJoin) -> &[B; 4] {
        &self.homes[kind.index()]
    }

    pub fn joins(
        &self,
        context: &CeJoinContext,
        source_homes: [u64; 3],
    ) -> Result<([E; 3], [LinClaim<E>; 3]), String> {
        if context.ce_roots != self.roots() {
            return Err("CE scope roots differ from the joined statement".into());
        }
        let mut joins = [E::zero(); 3];
        for kind in CeJoin::ALL {
            joins[kind.index()] = self.scope.layout.join_value(
                context,
                kind,
                &self.witness,
                self.source_home(kind),
            )?;
        }
        let (_, claims) = self.scope.join_claims(context, joins, source_homes)?;
        Ok((joins, claims))
    }

    pub fn prove(
        self,
        t: &Transcript,
        context: &CeJoinContext,
        joins: [E; 3],
        source_homes: [u64; 3],
        logit_point: &[E],
        logit_value: E,
    ) -> Result<CeWire, String> {
        let roots = self.roots();
        let Self {
            buf,
            commit,
            scope,
            witness,
            homes,
        } = self;
        drop((witness, homes));
        let mut ch = scope_chain(t, context, joins);
        let arm = BzcHostStatement::from_deg5(&scope.layout.statement, &[])?;
        let oracles = [ZcDevOracle {
            oracle: ORACLE_HEAD_BWD,
            cells: &buf,
        }];
        let (zc, zc_out) = prove_bzc_gpu(&mut ch, &arm, &oracles)?;
        let lu = lookup_challenges(&mut ch)?;
        let chal = LuChalDev::from_host(&lu)?;
        let mut stacks = Vec::with_capacity(scope.stacks.len());
        let mut stack_claims = Vec::with_capacity(stacks.capacity());
        for s in &scope.stacks {
            let plan = super::LeafPlanDev::new(&s.lookups, &s.tables, &[ORACLE_HEAD_BWD])?;
            let nl = plan.nleaf() as usize;
            if nl != s.n_trees() << s.depth {
                return Err("CE lookup leaves do not match the committed layout".into());
            }
            let mut leaves = A17DevBuf::<u64>::alloc(super::LEAF_WORDS * nl, true)?;
            eval_logup_leaves_gpu(&plan, &[&buf], &chal, &mut leaves)?;
            let g = &s.geom;
            let input = MftIn {
                t: s.n_trees() as u32,
                depth: s.depth as u32,
                leaves: leaves.as_ptr(),
                slot: buf.as_ptr(),
                slot_cells: scope.cells_end,
                tail: std::ptr::null(),
                tail_cells: 0,
                rb: g.rb,
                rf: g.rf,
                rc: g.rc,
            };
            let (proof, out, _) = stack(&mut ch, &input, s, &lu)?;
            stacks.push(proof);
            stack_claims.push(out);
        }
        let (claims, _) = scope.closing_claims(
            &mut ch,
            context,
            joins,
            source_homes,
            logit_point,
            logit_value,
            &zc_out,
            &stack_claims,
        )?;
        let lin = claims
            .iter()
            .map(gpu_claim)
            .collect::<Result<Vec<_>, _>>()?;
        let opening = open_head_bwd_lin(&commit, &lin, &Params::SETTLED, &mut ch)
            .map_err(|e| format!("CE scoped opening: {e:?}"))?;
        Ok(CeWire {
            roots,
            joins,
            zc,
            stacks,
            opening,
        })
    }
}
