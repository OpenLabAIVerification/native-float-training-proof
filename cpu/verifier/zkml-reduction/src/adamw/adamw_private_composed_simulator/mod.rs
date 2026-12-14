//! Public-input-only simulator for the current arithmetic proof vocabulary.
//!
//! Test-only mathematical ROM model: simulated bytes verify with programmed
//! Keccak and are rejected by immutable production verification. No honest
//! witness, training capture, native pad, source seed or private path is input.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::{
    adamw_gkr_masking as masking, adamw_native_sumcheck as sc, adamw_ssa_gkr as kernel,
    goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_eval, lift},
    hash_pcs::{LigeroCommitment, challenge_index, rs_encode_ext_to},
    transcript::Transcript,
};
use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
use ark_std::rand::{RngCore, SeedableRng, rngs::StdRng};
use std::collections::{BTreeMap, BTreeSet};

mod algebra;
mod coupling;
mod inverse;
pub(super) mod oracle_scope;
mod packet;
mod pcs_model;
mod statement;
mod statement_tests;
mod tests;

type SimResult<T> = Result<T, &'static str>;

/// One state for every arithmetic layer, endpoint, scratch/view and handoff.
/// All field values stored here are simulator coins or public statements.
struct Simulator {
    pcs: pcs_model::PcsSimulator,
    mode: pcs::OpeningMode,
    bundle: pcs::OpeningBundle,
    physical: BTreeSet<[u8; 32]>,
    native_calls: usize,
    poisoned: bool,
}
impl Simulator {
    /// Generic model entry point. The caller supplies a fresh secret256-bit
    /// seed; its CSPRNG expansion is separate from the ideal-uniform argument.
    /// Two full-width child seeds separate oracle answers and sampler coins.
    fn from_seed(seed: [u8; 32], mode: pcs::OpeningMode) -> Self {
        let mut expand = StdRng::from_seed(seed);
        let mut oracle_seed = [0; 32];
        let mut sampler_seed = [0; 32];
        expand.fill_bytes(&mut oracle_seed);
        expand.fill_bytes(&mut sampler_seed);
        Self {
            pcs: pcs_model::PcsSimulator::from_seeds(oracle_seed, sampler_seed),
            mode,
            bundle: pcs::OpeningBundle::default(),
            physical: BTreeSet::new(),
            native_calls: 0,
            poisoned: false,
        }
    }
    /// Deterministic synthetic-test convenience, not an honest private seed.
    fn new(seed: u64, mode: pcs::OpeningMode) -> Self {
        Self {
            pcs: pcs_model::PcsSimulator::new(seed),
            mode,
            bundle: pcs::OpeningBundle::default(),
            physical: BTreeSet::new(),
            native_calls: 0,
            poisoned: false,
        }
    }
    fn root(&mut self, variables: usize) -> SimResult<Root> {
        let label = self.pcs.label();
        if label == [0; 32] || !self.physical.insert(label) {
            return Err("fresh opaque-root collision");
        }
        let root = Root {
            variables,
            commitment: LigeroCommitment::with_hiding(label, true),
        };
        pcs::geometry(&root).map_err(|_| "approved root geometry")?;
        Ok(root)
    }
    fn adopt_unopened(&mut self, root: &Root) -> SimResult<()> {
        pcs::geometry(root).map_err(|_| "approved root geometry")?;
        if root.commitment.root == [0; 32] || !self.physical.insert(root.commitment.root) {
            return Err("given-root identity collision");
        }
        Ok(())
    }
    fn open(
        &mut self,
        roots: &[Root],
        forms: &[Functional],
        claim: E,
        context: &[u8],
        transcript: &mut Transcript,
    ) -> SimResult<pcs::Proof> {
        if self.poisoned {
            return Err("poisoned composed simulator");
        }
        self.poisoned = true;
        let mut proof = self.pcs.open(roots, forms, claim, context, transcript)?;
        for response in &proof.responses {
            for label in [response.mask_root, response.code_blind_root] {
                if label == [0; 32] || !self.physical.insert(label) {
                    return Err("native auxiliary identity collision");
                }
            }
        }
        if self.mode == pcs::OpeningMode::Multiproof {
            let mut call = Vec::new();
            for (root, response) in roots.iter().zip(&mut proof.responses) {
                let encoded = pcs::geometry(root).map_err(|_| "native geometry")?.2;
                let positions = pcs::multiproof::frontier_positions(
                    &response.queries.iter().map(|q| q.index).collect::<Vec<_>>(),
                    encoded,
                )
                .map_err(|_| "canonical native frontier")?;
                let collect =
                    |select: fn(&pcs::Query) -> &Vec<[u8; 32]>| -> SimResult<Vec<[u8; 32]>> {
                        let mut known = BTreeMap::new();
                        for query in &response.queries {
                            for (height, &hash) in select(query).iter().enumerate() {
                                let key = (height, (query.index >> height) ^ 1);
                                if known.insert(key, hash).is_some_and(|old| old != hash) {
                                    return Err("inconsistent prior Merkle path");
                                }
                            }
                        }
                        positions
                            .iter()
                            .map(|p| known.get(p).copied().ok_or("missing canonical frontier"))
                            .collect()
                    };
                call.push(pcs::multiproof::Frontiers {
                    original: collect(|q| &q.original_path)?,
                    mask: collect(|q| &q.mask_path)?,
                    code_blind: collect(|q| &q.code_blind_path)?,
                });
                for query in &mut response.queries {
                    query.original_path.clear();
                    query.mask_path.clear();
                    query.code_blind_path.clear();
                }
            }
            self.bundle.calls.push(call);
        }
        self.native_calls += 1;
        self.poisoned = false;
        Ok(proof)
    }
}
