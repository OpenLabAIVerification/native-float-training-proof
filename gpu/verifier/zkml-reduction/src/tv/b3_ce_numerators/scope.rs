//! Scoped proof of the Nano CE relation, using the masked head PCS format on
//! a separate pair of commitments and independently derived transcript.

use std::cell::{Cell, RefCell};

use ark_ff::{One, Zero};

use super::{CeJoin, CeJoinContext, CeLayout, CeSources, NANO_ROW_LOG, NANO_VOCAB_LOG};
use crate::fasr_next::c2p_verify::v4::{PeOpts, boundary_slot_table_opts};
use crate::fasr_next::c2p_verify::verify::{
    Claim as VClaim, FIELD_GF3, MODE_H1K3E, SETTLED, verify_head_bwd_opening,
};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::ft::masked::{
    FTM_GROUP_CELLS, FTM_LEVEL_CELLS, FTM_RC_UNIT_CELLS, FTM_ROUND_FRAME, FtmGeom,
};
use crate::fasr_next::ft_stack::Public;
use crate::fasr_next::ft_stack::masked::{
    FtmLeaf, FtmStackOut, FtmStackProof, ftm_c_sum_terms, ftm_frames, ftm_k, verify_ft_stack_masked,
};
use crate::fasr_next::msc::LinClaim;
use crate::fasr_next::nonneg_div::leaf::{LuChal, Rd, encode_zc, put_e, read_zc};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Ext as E;
use crate::transcript::Transcript;
use crate::tv::b3_ce_denom::CE_DENOM_HEAD_HOME;
use crate::tv::b3_layer_row_scale::ROW_SCALE_END;
use crate::tv::deg5_zc::{AtomSpec, ZcOut, ZcProof};
use crate::tv::f8_contract::ORACLE_BR14;
use crate::tv::head_bwd_oracle::{OHeadBwdLayout, ORACLE_HEAD_BWD};
use crate::tv::m1_bwd_chain::head_b3::{HeadStack, get_stack, head_b3_c2p, head_b3_gf, put_stack};

const MAGIC: &[u8; 8] = b"B3CEPF01";
pub const MAX_PROOF_BYTES: usize = 512 << 20;
const RANGE_LOG: usize = 24;
const CELL_LIMIT: u64 = (1 << 26) - (1 << 17);
/// The first two belong to BR14, the last to the ordinary O11 scope.
pub const SOURCE_HOMES: [u64; 3] = [ROW_SCALE_END, ROW_SCALE_END + 4, CE_DENOM_HEAD_HOME + 4];
const _: () = assert!(SOURCE_HOMES[1] + 4 <= crate::tv::b3_gemm_ver::BR14_PAD_START);
const _: () = assert!(SOURCE_HOMES[2] + 4 <= crate::tv::head_bwd_oracle::HEAD_RF_BASE);

pub struct CeScope {
    pub layout: CeLayout,
    pub stacks: Vec<HeadStack>,
    pub cells_end: u64,
}

impl CeScope {
    pub fn nano(frac: u32, head: &OHeadBwdLayout) -> Result<Self, String> {
        let slots = boundary_slot_table_opts(1 << NANO_ROW_LOG, 8, PeOpts::M1_BWD_CHAIN)
            .ok_or("missing Nano CE boundary layout")?;
        let find = |name, log| {
            slots
                .iter()
                .find(|s| s.name == name && s.log_size == log && s.private)
                .map(|s| AtomSpec {
                    oracle: ORACLE_BR14,
                    offset: s.offset,
                    log_size: log,
                })
                .ok_or_else(|| format!("no private {name} slot with log-size {log}"))
        };
        let sources = CeSources {
            field_prob: find("ce_probs", (NANO_ROW_LOG + NANO_VOCAB_LOG) as u32)?,
            denominator: find("ce_denom", NANO_ROW_LOG as u32)?,
            head_numerator: head.inputs.ce_e,
        };
        if sources.head_numerator.oracle != ORACLE_HEAD_BWD {
            return Err("Nano CE numerator source is not in the head commitment".into());
        }
        let range = AtomSpec::column(ORACLE_HEAD_BWD, 0, RANGE_LOG);
        let layout = CeLayout::nano(frac, ORACLE_HEAD_BWD, 1 << RANGE_LOG, sources, range)?;
        Self::with_stacks(layout)
    }

    fn with_stacks(layout: CeLayout) -> Result<Self, String> {
        let tables = [layout.exp_table.clone(), layout.range_table.clone()];
        let mut depths: Vec<_> = layout
            .lookups
            .iter()
            .map(|l| l.k)
            .chain(tables.iter().map(|t| t.log_rows()))
            .collect();
        depths.sort_unstable();
        depths.dedup();
        let mut at = layout.cells_end;
        let mut stacks = Vec::with_capacity(depths.len());
        for depth in depths {
            let lookups: Vec<_> = layout
                .lookups
                .iter()
                .filter(|l| l.k == depth)
                .cloned()
                .collect();
            let tables: Vec<_> = tables
                .iter()
                .filter(|t| t.log_rows() == depth)
                .cloned()
                .collect();
            let k = ftm_k(lookups.len() + tables.len());
            let frames = ftm_frames(k, depth);
            let levels = 2 + depth as u64;
            let rb = at.next_multiple_of(FTM_ROUND_FRAME);
            let rf = rb + FTM_ROUND_FRAME * frames;
            let rc =
                (rf + FTM_LEVEL_CELLS * levels).next_multiple_of((1u64 << k).max(FTM_GROUP_CELLS));
            let geom = FtmGeom::single(ORACLE_HEAD_BWD, rb, rf, rc);
            geom.check(frames, (0, levels), Some(k))
                .map_err(|r| format!("CE lookup depth {depth}: {}", r.why))?;
            at = rc + FTM_RC_UNIT_CELLS * (1 << k) + 2 * FTM_GROUP_CELLS;
            stacks.push(HeadStack {
                depth,
                lookups,
                tables,
                geom,
            });
        }
        if at > CELL_LIMIT {
            return Err("CE auxiliary commitment exceeds the scoped head shape".into());
        }
        Ok(Self {
            layout,
            stacks,
            cells_end: at,
        })
    }

    pub fn join_claims(
        &self,
        context: &CeJoinContext,
        values: [E; 3],
        homes: [u64; 3],
    ) -> Result<(Vec<LinClaim<E>>, [LinClaim<E>; 3]), String> {
        let mut aux = Vec::with_capacity(3);
        let mut src = Vec::with_capacity(3);
        for kind in CeJoin::ALL {
            let i = kind.index();
            let pair = self
                .layout
                .join_claims(context, kind, homes[i], values[i])?;
            aux.push(pair.auxiliary);
            src.push(pair.consumer);
        }
        Ok((aux, src.try_into().map_err(|_| "CE join count")?))
    }

    pub fn verify(
        &self,
        wire: &CeWire,
        context: &CeJoinContext,
        verified_head_transcript: &Transcript,
        logit_point: &[E],
        logit_value: E,
        source_homes: [u64; 3],
    ) -> Result<[LinClaim<E>; 3], String> {
        if wire.roots != context.ce_roots {
            return Err("CE roots changed after the authenticated head challenge".into());
        }
        if wire.stacks.len() != self.stacks.len() {
            return Err("CE lookup stack count".into());
        }
        let mut ch = scope_chain(verified_head_transcript, context, wire.joins);
        let zc = self
            .layout
            .verify_relation(&mut ch, &wire.zc)
            .map_err(|r| r.why)?;
        let lu = lookup_challenges(&mut ch)?;
        let mut ft = Vec::with_capacity(self.stacks.len());
        for (stack, proof) in self.stacks.iter().zip(&wire.stacks) {
            ft.push(check_stack(&mut ch, stack, proof, &lu)?);
        }
        let (claims, consumers) = self.closing_claims(
            &mut ch,
            context,
            wire.joins,
            source_homes,
            logit_point,
            logit_value,
            &zc,
            &ft,
        )?;
        let (statement, commitments) = head_b3_c2p(&wire.roots);
        let vlin = claims
            .iter()
            .map(head_b3_gf)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|r| r.why)?;
        let none: [Vec<VClaim>; 2] = [Vec::new(), Vec::new()];
        verify_head_bwd_opening(
            &mut ch,
            &statement,
            &SETTLED,
            &commitments,
            &none,
            &vlin,
            &[(ORACLE_HEAD_BWD, wire.roots[0])],
            &wire.opening,
        )
        .map_err(|r| format!("CE auxiliary commitment opening: {r:?}"))?;
        Ok(consumers)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn closing_claims(
        &self,
        ch: &mut Blake3Chain,
        context: &CeJoinContext,
        values: [E; 3],
        source_homes: [u64; 3],
        logit_point: &[E],
        logit_value: E,
        zc: &ZcOut,
        ft: &[FtmStackOut],
    ) -> Result<(Vec<LinClaim<E>>, [LinClaim<E>; 3]), String> {
        if ft.len() != self.stacks.len() || ft.iter().map(|s| s.blinded_sum).sum::<E>() != E::zero()
        {
            return Err("CE lookup fraction balance".into());
        }
        let (joins, sources) = self.join_claims(context, values, source_homes)?;
        let mut claims = vec![zc.sigma_claim.clone()];
        claims.extend(zc.atom_claims.iter().cloned());
        claims.extend(ft.iter().flat_map(|s| s.claims.iter().cloned()));
        let center = self
            .stacks
            .iter()
            .flat_map(|s| ftm_c_sum_terms(&s.geom, s.n_trees()))
            .collect();
        claims.push(
            LinClaim {
                terms: center,
                value: E::zero(),
            }
            .canonical(),
        );
        claims.extend(joins);
        let attained: Vec<E> = challenges(ch, Tag::new(b"ce-scope/max-rows"), NANO_ROW_LOG);
        let denominator: Vec<E> = challenges(ch, Tag::new(b"ce-scope/den-rows"), NANO_ROW_LOG);
        let batching = E::challenge(ch, Tag::new(b"ce-scope/head-batch"));
        claims.push(
            self.layout
                .head_claim(logit_point, logit_value, &attained, batching)?,
        );
        claims.push(self.layout.denominator_claim(&denominator)?.canonical());
        Ok((claims, sources))
    }
}

/// Place before the forward head's no-argmax r_v and r_s challenges.
pub fn absorb_scope_roots(t: &mut Transcript, roots: &[[u8; 32]; 2]) {
    let mut bytes = [0u8; 64];
    bytes[..32].copy_from_slice(&roots[0]);
    bytes[32..].copy_from_slice(&roots[1]);
    TView::new(t).absorb(Tag::new(b"tv/b3/ce-scope-roots"), &bytes);
}

pub fn scope_chain(t: &Transcript, context: &CeJoinContext, values: [E; 3]) -> Blake3Chain {
    let mut chain = Blake3Chain::new(b"tv/b3/ce-scope", MODE_H1K3E, FIELD_GF3, &t.digest());
    chain.absorb(Tag::new(b"ce-scope/step"), &context.step);
    chain.absorb(Tag::new(b"ce-scope/br14"), &context.br14);
    for root in &context.head_roots {
        chain.absorb(Tag::new(b"ce-scope/head"), root);
    }
    for root in &context.ce_roots {
        chain.absorb(Tag::new(b"ce-scope/loss"), root);
    }
    let mut encoded = Vec::new();
    for v in values {
        put_e(&mut encoded, &v);
    }
    chain.absorb(Tag::new(b"ce-scope/joins"), &encoded);
    chain
}

pub fn lookup_challenges(ch: &mut Blake3Chain) -> Result<LuChal, String> {
    let lu = LuChal::squeeze(ch);
    if lu.gamma.is_zero() || lu.mu.is_zero() || lu.beta.is_zero() || lu.beta.is_one() {
        return Err("degenerate CE lookup challenges".into());
    }
    Ok(lu)
}

pub fn check_stack(
    ch: &mut Blake3Chain,
    stack: &HeadStack,
    proof: &FtmStackProof,
    lu: &LuChal,
) -> Result<FtmStackOut, String> {
    let error = RefCell::new(None);
    let leaf = |u, z: &[E]| {
        stack.leaf(lu, u, z).unwrap_or_else(|why| {
            error.borrow_mut().get_or_insert(why);
            FtmLeaf {
                public: Public::Num(E::zero()),
                private_const: E::zero(),
                private_terms: vec![],
            }
        })
    };
    let out = verify_ft_stack_masked(stack.n_trees(), stack.depth, &stack.geom, proof, &leaf, ch)
        .map_err(|r| format!("CE lookup depth {}: {}", stack.depth, r.why))?;
    if let Some(why) = error.into_inner() {
        return Err(why);
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct CeWire {
    pub roots: [[u8; 32]; 2],
    pub joins: [E; 3],
    pub zc: ZcProof,
    pub stacks: Vec<FtmStackProof>,
    pub opening: Vec<u8>,
}

impl CeWire {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        if self.opening.is_empty()
            || self.opening.len() > MAX_PROOF_BYTES
            || !(1..=3).contains(&self.stacks.len())
        {
            return Err("CE wire exceeds its format bounds".into());
        }
        let mut out = MAGIC.to_vec();
        for root in self.roots {
            out.extend_from_slice(&root);
        }
        for value in &self.joins {
            put_e(&mut out, value);
        }
        out.extend(encode_zc(&self.zc));
        out.extend_from_slice(&(self.stacks.len() as u32).to_le_bytes());
        for proof in &self.stacks {
            put_stack(&mut out, proof);
        }
        out.extend_from_slice(&(self.opening.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.opening);
        if out.len() > MAX_PROOF_BYTES {
            return Err("CE wire too large".into());
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > MAX_PROOF_BYTES {
            return None;
        }
        let mut r = Rd::new(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return None;
        }
        let roots = [r.take(32)?.try_into().ok()?, r.take(32)?.try_into().ok()?];
        let joins = [r.e()?, r.e()?, r.e()?];
        let zc = read_zc(&mut r)?;
        let count = r.u32()? as usize;
        if !(1..=3).contains(&count) {
            return None;
        }
        let stacks = (0..count)
            .map(|_| get_stack(&mut r))
            .collect::<Option<Vec<_>>>()?;
        let len = r.u32()? as usize;
        if len == 0 {
            return None;
        }
        let opening = r.take(len)?.to_vec();
        r.done().then_some(Self {
            roots,
            joins,
            zc,
            stacks,
            opening,
        })
    }
}

/// The verifier stages the joins before processing the ordinary backward
/// scopes, then checks this complete CE proof after the forward head claim.
struct Pending {
    scope: CeScope,
    context: CeJoinContext,
    wire: CeWire,
}

thread_local! {
    static PINNED: RefCell<Option<([[u8; 32]; 2], bool)>> = const { RefCell::new(None) };
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
    static CHECKED: Cell<bool> = const { Cell::new(false) };
}

pub fn clear_pending() {
    PINNED.with(|state| state.borrow_mut().take());
    PENDING.with(|state| state.borrow_mut().take());
    CHECKED.with(|state| state.set(false));
}

pub fn checked() -> bool {
    CHECKED.with(Cell::get)
}

/// Stage only the roots before the head challenges. The caller later decodes
/// the same wire when it assembles the ordinary backward openings.
pub fn pin_roots(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err("CE wire too large".into());
    }
    let mut r = Rd::new(bytes);
    let tag = r.take(MAGIC.len()).ok_or("missing CE proof tag")?;
    if tag != MAGIC {
        return Err("invalid CE proof tag".into());
    }
    let root = |r: &mut Rd<'_>| {
        r.take(32)
            .and_then(|b| b.try_into().ok())
            .ok_or("missing CE root")
    };
    let roots = [root(&mut r)?, root(&mut r)?];
    PINNED.with(|state| {
        if state.borrow().is_some() {
            return Err("a CE commitment is already pinned".into());
        }
        *state.borrow_mut() = Some((roots, false));
        Ok(())
    })
}

/// Stage the consumer claims during the normal head tie. The CE proof itself
/// is checked after the authenticated forward head claim returns.
pub fn stage(
    wire: CeWire,
    context: CeJoinContext,
    frac: u32,
    head: &OHeadBwdLayout,
) -> Result<[LinClaim<E>; 3], String> {
    if wire.roots != context.ce_roots
        || !PINNED.with(|state| *state.borrow() == Some((wire.roots, true)))
    {
        return Err("CE scopes do not match the roots bound before the forward head".into());
    }
    let scope = CeScope::nano(frac, head)?;
    let (_, consumers) = scope.join_claims(&context, wire.joins, SOURCE_HOMES)?;
    PENDING.with(|state| {
        if state.borrow().is_some() {
            return Err("a CE proof is already awaiting its forward claim".into());
        }
        *state.borrow_mut() = Some(Pending {
            scope,
            context,
            wire,
        });
        Ok(consumers)
    })
}

/// Called immediately before the forward head challenges. No legacy proof
/// absorbs this frame. Root dispatch separately requires CE for its new edition.
pub fn absorb_pending_roots(t: &mut Transcript) -> Result<(), String> {
    PINNED.with(|state| {
        if let Some((roots, bound)) = state.borrow_mut().as_mut() {
            if *bound {
                return Err("CE roots absorbed more than once".into());
            }
            absorb_scope_roots(t, roots);
            *bound = true;
        }
        Ok(())
    })
}

pub fn finish_pending(
    t: &Transcript,
    point: &[E],
    value: E,
    declared_frac: Option<u32>,
) -> Result<(), String> {
    let pinned = PINNED.with(|state| state.borrow_mut().take());
    let pending = PENDING.with(|state| state.borrow_mut().take());
    let pending = match (pinned, pending) {
        (None, None) => return Ok(()),
        (Some((roots, true)), Some(pending)) if roots == pending.context.ce_roots => pending,
        _ => return Err("CE proof did not reach the verified head with its original roots".into()),
    };
    if Some(pending.scope.layout.frac) != declared_frac {
        return Err("CE logit exponent differs from the verified forward head ledger".into());
    }
    pending.scope.verify(
        &pending.wire,
        &pending.context,
        t,
        point,
        value,
        SOURCE_HOMES,
    )?;
    CHECKED.with(|state| state.set(true));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::m1_bwd_chain::head_b3::head_b3_layout;

    #[test]
    fn nano_ce_scope_fits_all_three_commitment_lookups() {
        let head = head_b3_layout(24, vec![0; 1 << NANO_ROW_LOG]).unwrap();
        for frac in [0, 12, 38, 60] {
            let scope = CeScope::nano(frac, &head).unwrap();
            assert_eq!(scope.stacks.len(), 3);
            assert_eq!(scope.stacks[2].depth, 24);
            assert!(scope.stacks[1].lookups.len() >= 7);
            assert!(scope.cells_end <= CELL_LIMIT);
            assert_eq!(scope.layout.range_table.mult.offset, 0);
            assert_eq!(scope.layout.exp_table.width(), 2);
            assert_eq!(scope.layout.logit.offset, 1 << 24);
        }
    }

    #[test]
    fn pinned_ce_requires_its_completed_head_verification() {
        clear_pending();
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&[1; 32]);
        bytes.extend_from_slice(&[2; 32]);
        pin_roots(&bytes).unwrap();
        let mut transcript = Transcript::new(b"nano-ce-test");
        absorb_pending_roots(&mut transcript).unwrap();
        assert!(absorb_pending_roots(&mut transcript).is_err());
        assert!(finish_pending(&transcript, &[], E::zero(), None).is_err());
        assert!(finish_pending(&transcript, &[], E::zero(), None).is_ok());
    }

    #[test]
    fn ce_roots_affect_the_forward_head_transcript() {
        let mut first = Transcript::new(b"nano-ce-test");
        let mut second = Transcript::new(b"nano-ce-test");
        absorb_scope_roots(&mut first, &[[1; 32], [2; 32]]);
        absorb_scope_roots(&mut second, &[[3; 32], [2; 32]]);
        assert_ne!(first.digest(), second.digest());
    }
}
