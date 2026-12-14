//! Native prover for the experimental joint-functional PCS argument.
//! Fresh native commitments, full-extension OS-backed masks, one aggregate
//! claim and the original RS/Merkle checks. This component is not full AdamW ZK.
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use crate::hash_pcs::{LigeroPcs, LigeroProverState, MultilinearPcs};
use crate::transcript::Transcript;
use ark_ff::{Field, UniformRand, Zero};
use ark_std::rand::RngCore;
use ark_std::rand::SeedableRng;
use rayon::prelude::*;
use zkml_reduction::adamw_native_private_pcs::{
    self as shared, Error, Functional, Proof, Query, Response, Root,
};
use zkml_reduction::hash_pcs::{challenge_index, rs_encode_ext_to};

#[path = "adamw_native_private_pcs/buffers.rs"]
mod buffers;
use buffers::{path, tree};
#[path = "adamw_native_private_pcs/backend.rs"]
mod backend;
#[path = "adamw_native_private_pcs/encoding.rs"]
mod encoding;
pub use backend::ProverBackend;
pub use shared::{OpeningBundle, OpeningMode};

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[path = "adamw_native_private_pcs/cuda.rs"]
pub mod cuda;

#[cfg(any(test, feature = "cuda", feature = "cuda_kernels"))]
#[path = "adamw_native_private_pcs/cuda_frontier.rs"]
mod cuda_frontier;

/// Native hiding layout for one tensor shard. Larger tapes must be partitioned
/// and linked by the step relation rather than relaxing the admitted geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeLigeroGeometry {
    pub variables: usize,
    pub rows: usize,
    pub columns: usize,
    pub encoded: usize,
    pub padding: usize,
}

pub fn geometry_for_words(words: usize) -> Result<NativeLigeroGeometry, Error> {
    if words == 0 || words > 1 << shared::MAX_VARIABLES {
        return Err(Error::Shape);
    }
    let variables =
        (words.next_power_of_two().trailing_zeros() as usize).max(shared::MIN_VARIABLES);
    let (rows, columns, encoded, padding) = shared::geometry(&Root {
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding([0; 32], true),
        variables,
    })?;
    Ok(NativeLigeroGeometry {
        variables,
        rows,
        columns,
        encoded,
        padding,
    })
}

/// Owns the actual original PCS allocation. No clone, secret export or debug
/// implementation; every opening uses its existing atomic lifetime counter.
pub struct FreshCommitment {
    state: CommitmentState,
    root: Root,
}

enum CommitmentState {
    Cpu(LigeroProverState<B>),
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    Cuda(cuda::CudaFreshCommitment),
}

impl FreshCommitment {
    /// Small tensors buy the native minimum hiding geometry. Storage zeros
    /// remain distinct from the freshly sampled secret RS padding.
    pub fn commit(values: &[B]) -> Result<Self, Error> {
        let variables = geometry_for_words(values.len())?.variables;
        let mut message = values.to_vec();
        message.resize(1 << variables, B::zero());
        // The original registered scope can be process-global. If active it
        // causes the guarded import below to REFUSE, never a seeded fallback.
        // A fresh root is a deliberate policy, not proof of historical entropy.
        std::thread::spawn(move || {
            let pcs = LigeroPcs {
                queries: shared::QUERIES,
            };
            let pad = crate::hash_pcs::pad_len(variables, shared::QUERIES, true);
            let (state, commitment) = pcs.commit_owned_with_pad(message, variables, Some(pad));
            Self::from_fresh_native(
                state,
                Root {
                    commitment,
                    variables,
                },
            )
        })
        .join()
        .map_err(|_| Error::Entropy)?
    }

    /// Takes ownership of a live original commitment, preserving its original
    /// root/format. Historical, registered, exempt or already opened states are
    /// refused. It is an honest-client lifecycle policy, not an entropy proof.
    pub fn from_fresh_native(mut state: LigeroProverState<B>, root: Root) -> Result<Self, Error> {
        let expected = shared::geometry(&root)?;
        if state.private_linear_geometry() != expected
            || state.private_linear_root() != Some(root.commitment.root)
            || state.private_linear_registered()
            || state.private_linear_open_count() != 0
            || state.msg().len() != (1 << root.variables)
        {
            return Err(Error::Hiding);
        }
        if !state.restrict_native_adamw_budget() {
            return Err(Error::Hiding);
        }
        Ok(Self {
            state: CommitmentState::Cpu(state),
            root,
        })
    }

    /// Create the same hiding commitment with its original PCS storage on CUDA.
    pub fn commit_cuda(values: &[B]) -> Result<Self, Error> {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            let state = cuda::CudaFreshCommitment::commit(values)?;
            let root = state.public_root();
            Ok(Self {
                state: CommitmentState::Cuda(state),
                root,
            })
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            let _ = values;
            Err(Error::Encoding)
        }
    }

    fn cpu_state(&self) -> Result<&LigeroProverState<B>, Error> {
        match &self.state {
            CommitmentState::Cpu(state) => Ok(state),
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            CommitmentState::Cuda(_) => Err(Error::Context),
        }
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn cuda_state(&self) -> Result<&cuda::CudaFreshCommitment, Error> {
        match &self.state {
            CommitmentState::Cpu(_) => Err(Error::Context),
            CommitmentState::Cuda(state) => Ok(state),
        }
    }

    pub fn public_root(&self) -> Root {
        self.root.clone()
    }
    pub fn openings_used(&self) -> usize {
        match &self.state {
            CommitmentState::Cpu(state) => state.private_linear_open_count(),
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            CommitmentState::Cuda(state) => state.openings_used(),
        }
    }
    /// Move a live CPU allocation into the native CPU consumer, preserving
    /// its root, hiding pad and already-spent opening counter.
    pub fn into_native_parts(
        self,
    ) -> Result<(LigeroProverState<B>, crate::hash_pcs::LigeroCommitment), Error> {
        match self.state {
            CommitmentState::Cpu(state) => Ok((state, self.root.commitment)),
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            CommitmentState::Cuda(_) => Err(Error::Context),
        }
    }
}

fn encode_vectors(values: &[Vec<E>], roots: &[Root]) -> Vec<Vec<E>> {
    values
        .par_iter()
        .zip(roots.par_iter())
        .map(|(v, r)| {
            encoding::rs_encode_ext_to_owned(v, shared::geometry(r).expect("validated root").2)
        })
        .collect()
}

fn salted_tree(code: &[E], nonces: &[[u8; shared::MASK_NONCE_BYTES]]) -> Vec<Vec<[u8; 32]>> {
    tree(
        code.par_iter()
            .zip(nonces.par_iter())
            .with_min_len(256)
            .map(|(v, n)| shared::hash_private_mask_leaf(v, n))
            .collect(),
    )
}
/// Samples masks uniformly conditioned on ONE global functional, not separate
/// per-root equations. Solving one nonzero E pivot is a bijection from all
/// remaining freely sampled E coordinates onto that hyperplane.
fn orthogonal_masks(
    forms: &[Functional],
    lengths: &[usize],
    rng: &mut impl ark_std::rand::Rng,
) -> Result<Vec<Vec<E>>, Error> {
    let pivot = forms
        .iter()
        .enumerate()
        .find_map(|(i, f)| f.column.iter().position(|a| !a.is_zero()).map(|j| (i, j)))
        .ok_or(Error::ZeroFunctional)?;
    let mut masks: Vec<Vec<E>> = lengths
        .iter()
        .map(|&n| (0..n).map(|_| E::rand(rng)).collect())
        .collect();
    let total = forms.iter().zip(&masks).fold(E::zero(), |sum, (f, mask)| {
        sum + f
            .column
            .iter()
            .zip(mask)
            .fold(E::zero(), |s, (a, b)| s + *a * b)
    });
    masks[pivot.0][pivot.1] -= total
        * forms[pivot.0].column[pivot.1]
            .inverse()
            .ok_or(Error::ZeroFunctional)?;
    Ok(masks)
}

#[derive(Clone, Copy)]
enum Emission {
    Paths,
    Multiproof,
}
fn fresh_rng() -> Result<ark_std::rand::rngs::StdRng, Error> {
    let mut seed = [0u8; 32];
    getrandom::getrandom(&mut seed).map_err(|_| Error::Entropy)?;
    Ok(ark_std::rand::rngs::StdRng::from_seed(seed))
}
/// Original path-producing API and entropy/transcript order remain unchanged.
pub fn prove(
    states: &[&FreshCommitment],
    forms: &[Functional],
    context: &[u8],
    t: &mut Transcript,
) -> Result<(E, Proof), Error> {
    let (claim, data, _) = prove_core(states, forms, context, t, Emission::Paths, fresh_rng)?;
    Ok((claim, data))
}
/// Explicit native profile: emit canonical frontiers from the three live trees.
/// This does not generate expanded paths or convert a previously built proof.
pub fn prove_multiproof(
    states: &[&FreshCommitment],
    forms: &[Functional],
    context: &[u8],
    t: &mut Transcript,
) -> Result<(E, shared::multiproof::Proof), Error> {
    let (claim, data, frontiers) =
        prove_core(states, forms, context, t, Emission::Multiproof, fresh_rng)?;
    Ok((claim, shared::multiproof::Proof { data, frontiers }))
}
fn prove_core(
    states: &[&FreshCommitment],
    forms: &[Functional],
    context: &[u8],
    t: &mut Transcript,
    emission: Emission,
    entropy: impl FnOnce() -> Result<ark_std::rand::rngs::StdRng, Error>,
) -> Result<(E, Proof, Vec<shared::multiproof::Frontiers>), Error> {
    let roots: Vec<_> = states.iter().map(|s| s.public_root()).collect();
    let states = states
        .iter()
        .map(|state| state.cpu_state())
        .collect::<Result<Vec<_>, _>>()?;
    shared::validate(&roots, forms, context)?;
    if matches!(emission, Emission::Multiproof) {
        shared::multiproof::legacy_expanded_len(&roots).map_err(|_| Error::Shape)?;
    }
    // Reserve EVERY occurrence, including repeated uses of the same root in
    // this argument. Failed later work conservatively spends these reservations.
    for state in &states {
        if !state.charge_native_adamw_open() {
            return Err(Error::OpeningBudget);
        }
    }
    // Borrow only immutable scalar slices across workers. Original allocations
    // and their atomic lifetime counters remain owned by FreshCommitment.
    let inputs: Vec<_> = states
        .iter()
        .zip(&roots)
        .map(|(state, root)| {
            let (rows, columns, _, pad) = shared::geometry(root)?;
            buffers::Rows::new(state.msg(), state.private_linear_pad(), rows, columns, pad)
        })
        .collect::<Result<_, _>>()?;
    let messages = buffers::combined_messages(&inputs, forms)?;
    let claim = forms.iter().zip(&messages).fold(E::zero(), |sum, (f, m)| {
        sum + f
            .column
            .iter()
            .zip(m)
            .fold(E::zero(), |s, (a, b)| s + *a * b)
    });
    shared::bind_statement(&roots, forms, claim, context, t)?;
    let mut rng = entropy()?;
    let masks = orthogonal_masks(
        forms,
        &messages.iter().map(Vec::len).collect::<Vec<_>>(),
        &mut rng,
    )?;
    // Random sampling remains in the original serial order. Only deterministic
    // encoding and hashing work is scheduled across workers.
    let codes = encode_vectors(&masks, &roots);
    let nonces: Vec<Vec<[u8; shared::MASK_NONCE_BYTES]>> = codes
        .iter()
        .map(|code| {
            code.iter()
                .map(|_| {
                    let mut n = [0; shared::MASK_NONCE_BYTES];
                    rng.fill_bytes(&mut n);
                    n
                })
                .collect()
        })
        .collect();
    let trees: Vec<_> = codes
        .par_iter()
        .zip(nonces.par_iter())
        .map(|(code, salts)| salted_tree(code, salts))
        .collect();
    let mask_roots: Vec<_> = trees.iter().map(|l| l.last().unwrap()[0]).collect();
    // Independent full-E RS blinders protect the full random-row codeword
    // tester. They are committed before rho AND every full-row coefficient.
    let code_blinders: Vec<Vec<E>> = messages
        .iter()
        .map(|m| (0..m.len()).map(|_| E::rand(&mut rng)).collect())
        .collect();
    let code_blind_codes = encode_vectors(&code_blinders, &roots);
    let code_blind_nonces: Vec<Vec<[u8; shared::MASK_NONCE_BYTES]>> = code_blind_codes
        .iter()
        .map(|code| {
            code.iter()
                .map(|_| {
                    let mut n = [0; shared::MASK_NONCE_BYTES];
                    rng.fill_bytes(&mut n);
                    n
                })
                .collect()
        })
        .collect();
    let code_blind_trees: Vec<_> = code_blind_codes
        .par_iter()
        .zip(code_blind_nonces.par_iter())
        .map(|(code, nonces)| salted_tree(code, nonces))
        .collect();
    let code_blind_roots: Vec<_> = code_blind_trees
        .iter()
        .map(|levels| levels.last().unwrap()[0])
        .collect();
    let (rho, mixing) = shared::bind_masks(&mask_roots, &code_blind_roots, &roots, t)?;
    // Blinders' original uses are complete: codes and salted trees own their
    // derived buffers. Transform each original blinder in place, in root order.
    let code_tests = buffers::code_tests(&inputs, &mixing, &masks, code_blinders)?;
    let mut responses: Vec<_> = messages
        .iter()
        .zip(&masks)
        .zip(&mask_roots)
        .zip(code_tests)
        .enumerate()
        .map(|(i, (((m, r), root), code_test))| Response {
            mask_root: *root,
            blended: m.iter().zip(r).map(|(a, b)| rho * a + b).collect(),
            code_blind_root: code_blind_roots[i],
            code_test,
            queries: Vec::new(),
        })
        .collect();
    shared::bind_responses(&responses, t);
    let mut frontiers = Vec::new();
    for (i, ((state, root), response)) in states.iter().zip(&roots).zip(&mut responses).enumerate()
    {
        let (_, _, encoded, _) = shared::geometry(root)?;
        for _ in 0..shared::QUERIES {
            let index = challenge_index::<B>(t, encoded);
            let (original, original_path) = match emission {
                Emission::Paths => state
                    .private_linear_column_and_path(index)
                    .ok_or(Error::Shape)?,
                Emission::Multiproof => (
                    state.private_linear_column(index).ok_or(Error::Shape)?,
                    Vec::new(),
                ),
            };
            response.queries.push(Query {
                index,
                original,
                original_path,
                mask: codes[i][index],
                mask_nonce: nonces[i][index],
                mask_path: match emission {
                    Emission::Paths => path(&trees[i], index),
                    Emission::Multiproof => Vec::new(),
                },
                code_blind: code_blind_codes[i][index],
                code_blind_nonce: code_blind_nonces[i][index],
                code_blind_path: match emission {
                    Emission::Paths => path(&code_blind_trees[i], index),
                    Emission::Multiproof => Vec::new(),
                },
            });
        }
        if matches!(emission, Emission::Multiproof) {
            let indices = response.queries.iter().map(|q| q.index).collect::<Vec<_>>();
            let positions = shared::multiproof::frontier_positions(&indices, encoded)?;
            let original = positions
                .iter()
                .map(|&(height, index)| {
                    state
                        .private_linear_merkle_node(height, index)
                        .ok_or(Error::Shape)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let collect = |levels: &[Vec<[u8; 32]>]| {
                positions
                    .iter()
                    .map(|&(height, index)| {
                        levels
                            .get(height)
                            .and_then(|level| level.get(index))
                            .copied()
                            .ok_or(Error::Shape)
                    })
                    .collect::<Result<Vec<_>, _>>()
            };
            frontiers.push(shared::multiproof::Frontiers {
                original,
                mask: collect(&trees[i])?,
                code_blind: collect(&code_blind_trees[i])?,
            });
        }
    }
    Ok((claim, Proof { responses }, frontiers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::lift;
    use ark_ff::One;
    use shared::{coefficient_functional, mle_functional, verify};
    use zkml_reduction::hash_pcs::hash_pair;

    #[test]
    fn nano_tensor_layouts_keep_the_existing_native_hiding_profile() {
        for (words, variables) in [
            (1, 15),
            (1024 * 256, 18),
            (4096 * 256, 20),
            (8192 * 256, 21),
            (1 << 23, 23),
        ] {
            let layout = geometry_for_words(words).unwrap();
            assert_eq!(layout.variables, variables);
            assert_eq!(layout.rows * layout.columns, 1 << variables);
            assert_eq!(layout.encoded, 2 * layout.columns);
            assert!(layout.padding >= shared::QUERIES * shared::MAX_NATIVE_OPENINGS);
        }
        assert_eq!(geometry_for_words(0), Err(Error::Shape));
        // Neither the flat parameter state nor the dense logits fit a single
        // native root. Both require authenticated partitions.
        assert_eq!(geometry_for_words(8_655_104), Err(Error::Shape));
        assert_eq!(geometry_for_words(8192 * 4096), Err(Error::Shape));
    }

    /// Private deterministic entropy is used only to compare two encodings of
    /// one genuine proof computation. Production entry points always use OS entropy.
    #[test]
    fn direct_multiproof_matches_legacy_live_trees_transcript_and_opening_budget() {
        use shared::multiproof as mp;
        let a = FreshCommitment::commit(&[B::from(3u64), B::from(5u64), B::from(8u64)]).unwrap();
        let b = FreshCommitment::commit(&[B::from(7u64), B::from(11u64)]).unwrap();
        let roots = vec![a.public_root(), b.public_root()];
        let forms = vec![
            coefficient_functional(&roots[0], &[E::from(2u64), E::from(3u64)]).unwrap(),
            coefficient_functional(&roots[1], &[E::from(5u64), E::from(7u64)]).unwrap(),
        ];
        let entropy = || Ok(ark_std::rand::rngs::StdRng::from_seed([91; 32]));
        let mut legacy_t = Transcript::new(b"native-direct-multiproof-equivalence-v1");
        let (claim, legacy, no_frontiers) = prove_core(
            &[&a, &b],
            &forms,
            b"same-direct-statement",
            &mut legacy_t,
            Emission::Paths,
            entropy,
        )
        .unwrap();
        assert!(no_frontiers.is_empty());
        let mut direct_t = Transcript::new(b"native-direct-multiproof-equivalence-v1");
        let (direct_claim, data, frontiers) = prove_core(
            &[&a, &b],
            &forms,
            b"same-direct-statement",
            &mut direct_t,
            Emission::Multiproof,
            entropy,
        )
        .unwrap();
        let direct = mp::Proof { data, frontiers };
        assert_eq!(claim, direct_claim);
        assert_eq!((a.openings_used(), b.openings_used()), (2, 2));
        assert_eq!(legacy.responses.len(), direct.data.responses.len());
        for response in &direct.data.responses {
            assert_eq!(response.queries.len(), shared::QUERIES);
            assert!(response.queries.iter().all(|q| q.original_path.is_empty()
                && q.mask_path.is_empty()
                && q.code_blind_path.is_empty()));
        }
        let converted = mp::from_legacy(&roots, &legacy).unwrap();
        let direct_bytes = mp::to_bytes(&roots, &direct).unwrap();
        assert_eq!(direct_bytes, mp::to_bytes(&roots, &converted).unwrap());
        let parsed = mp::from_bytes(&roots, &direct_bytes).unwrap();
        // Data framing is distinct from authentication strategy: old codecs
        // round-trip empty path vectors, while old semantic verification rejects.
        for encoding in [
            zkml_reduction::adamw_pcs_wire::PcsEncoding::LegacyV3,
            zkml_reduction::adamw_pcs_wire::PcsEncoding::CompactV4,
        ] {
            let data_bytes = zkml_reduction::adamw_pcs_wire::joint_to_bytes_with_encoding(
                &direct.data,
                encoding,
            );
            let data = zkml_reduction::adamw_pcs_wire::joint_from_bytes_with_encoding(
                &data_bytes,
                roots.len(),
                encoding,
            )
            .unwrap();
            mp::verify_parts(
                &roots,
                &forms,
                claim,
                b"same-direct-statement",
                &data,
                &direct.frontiers,
                &mut Transcript::new(b"native-direct-multiproof-equivalence-v1"),
            )
            .unwrap();
        }
        let mut verify_legacy_t = Transcript::new(b"native-direct-multiproof-equivalence-v1");
        shared::verify(
            &roots,
            &forms,
            claim,
            b"same-direct-statement",
            &legacy,
            &mut verify_legacy_t,
        )
        .unwrap();
        let mut verify_direct_t = Transcript::new(b"native-direct-multiproof-equivalence-v1");
        let stats = mp::verify_with_stats(
            &roots,
            &forms,
            claim,
            b"same-direct-statement",
            &parsed,
            &mut verify_direct_t,
        )
        .unwrap();
        assert_eq!(stats.query_occurrences, roots.len() * shared::QUERIES);
        let next = zkml_reduction::goldilocks::challenge_goldilocks2(&mut legacy_t);
        for t in [&mut direct_t, &mut verify_legacy_t, &mut verify_direct_t] {
            assert_eq!(next, zkml_reduction::goldilocks::challenge_goldilocks2(t));
        }
        assert!(
            shared::verify(
                &roots,
                &forms,
                claim,
                b"same-direct-statement",
                &direct.data,
                &mut Transcript::new(b"native-direct-multiproof-equivalence-v1")
            )
            .is_err()
        );
        assert!(
            mp::verify(
                &roots,
                &forms,
                claim + E::one(),
                b"same-direct-statement",
                &parsed,
                &mut Transcript::new(b"native-direct-multiproof-equivalence-v1")
            )
            .is_err()
        );
        let mut changed = parsed.clone();
        changed.data.responses[0].queries[0].mask_nonce[0] ^= 1;
        let changed = mp::from_bytes(&roots, &mp::to_bytes(&roots, &changed).unwrap()).unwrap();
        assert!(
            mp::verify(
                &roots,
                &forms,
                claim,
                b"same-direct-statement",
                &changed,
                &mut Transcript::new(b"native-direct-multiproof-equivalence-v1")
            )
            .is_err()
        );
        // The explicit backend retains an ordered, borrowable frontier bundle.
        let mut backend = ProverBackend::new(OpeningMode::Multiproof);
        let start = backend.call_count();
        let mut t = Transcript::new(b"native-direct-backend-v1");
        let (backend_claim, backend_data) = backend
            .open(&[&a], &forms[..1], b"backend", &mut t)
            .unwrap();
        assert_eq!(backend.call_count(), start + 1);
        assert_eq!(backend.mode(), OpeningMode::Multiproof);
        {
            let mut verifier = backend.verifier_since(start).unwrap();
            verifier
                .verify(
                    &roots[..1],
                    &forms[..1],
                    backend_claim,
                    b"backend",
                    &backend_data,
                    &mut Transcript::new(b"native-direct-backend-v1"),
                )
                .unwrap();
            verifier.finish().unwrap();
        }
        let bundle = backend.finish().unwrap();
        let limits = shared::BundleLimits {
            max_calls: 1,
            max_responses: 1,
            max_bytes: 64 << 20,
        };
        let bundle = OpeningBundle::from_bytes(&bundle.to_bytes(limits).unwrap(), limits).unwrap();
        let mut verifier = shared::VerifierBackend::new(OpeningMode::Multiproof, &bundle).unwrap();
        verifier
            .verify(
                &roots[..1],
                &forms[..1],
                backend_claim,
                b"backend",
                &backend_data,
                &mut Transcript::new(b"native-direct-backend-v1"),
            )
            .unwrap();
        verifier.finish().unwrap();
        assert!(
            shared::VerifierBackend::new(OpeningMode::Multiproof, &bundle)
                .unwrap()
                .finish()
                .is_err()
        );
        assert!(shared::VerifierBackend::new(OpeningMode::Paths, &bundle).is_err());
        let empty = OpeningBundle::default();
        let mut missing = shared::VerifierBackend::new(OpeningMode::Multiproof, &empty).unwrap();
        assert!(
            missing
                .verify(
                    &roots[..1],
                    &forms[..1],
                    backend_claim,
                    b"backend",
                    &backend_data,
                    &mut Transcript::new(b"native-direct-backend-v1")
                )
                .is_err()
        );
        assert!(missing.finish().is_err());
        // Actual allocations, not codec conversions, consume the same cap.
        for _ in 3..shared::MAX_NATIVE_OPENINGS {
            let mut t = Transcript::new(b"native-direct-budget-v1");
            prove_multiproof(&[&a], &forms[..1], b"budget", &mut t).unwrap();
        }
        assert_eq!(a.openings_used(), shared::MAX_NATIVE_OPENINGS);
        assert!(matches!(
            prove_multiproof(
                &[&a],
                &forms[..1],
                b"budget",
                &mut Transcript::new(b"native-direct-budget-v1")
            ),
            Err(Error::OpeningBudget)
        ));
        assert_eq!(a.openings_used(), shared::MAX_NATIVE_OPENINGS);
    }
    fn e(a: u64, b: u64) -> E {
        E::new(B::from(a), B::from(b))
    }
    fn serial_tree(mut level: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
        let mut levels = vec![level.clone()];
        while level.len() > 1 {
            level = level
                .chunks_exact(2)
                .map(|p| hash_pair(&p[0], &p[1]))
                .collect();
            levels.push(level.clone());
        }
        levels
    }
    #[test]
    fn deterministic_parallel_mask_encoding_and_trees_match_serial_reference() {
        let roots: Vec<_> = (0..2)
            .map(|i| Root {
                variables: shared::MIN_VARIABLES + i,
                commitment: crate::hash_pcs::LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
            })
            .collect();
        let values: Vec<Vec<E>> = roots
            .iter()
            .enumerate()
            .map(|(j, root)| {
                let (_, columns, _, pad) = shared::geometry(root).unwrap();
                (0..columns + pad)
                    .map(|i| e((i as u64 + 3) * (j as u64 + 7), i as u64 * 11 + 5))
                    .collect()
            })
            .collect();
        let reference_codes: Vec<_> = values
            .iter()
            .zip(&roots)
            .map(|(v, root)| rs_encode_ext_to(v, shared::geometry(root).unwrap().2))
            .collect();
        let nonces: Vec<Vec<_>> = reference_codes
            .iter()
            .enumerate()
            .map(|(j, code)| {
                (0..code.len())
                    .map(|i| {
                        let mut nonce = [0; shared::MASK_NONCE_BYTES];
                        nonce[..8].copy_from_slice(&(i as u64).to_le_bytes());
                        nonce[8..].copy_from_slice(&(j as u64 + 29).to_le_bytes());
                        nonce
                    })
                    .collect()
            })
            .collect();
        let reference_trees: Vec<_> = reference_codes
            .iter()
            .zip(&nonces)
            .map(|(code, salts)| {
                serial_tree(
                    code.iter()
                        .zip(salts)
                        .map(|(v, n)| shared::hash_private_mask_leaf(v, n))
                        .collect(),
                )
            })
            .collect();
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let codes = pool.install(|| encode_vectors(&values, &roots));
            assert_eq!(codes, reference_codes, "RS encoding with {workers} workers");
            for ((code, salts), expected) in codes.iter().zip(&nonces).zip(&reference_trees) {
                let levels = pool.install(|| salted_tree(code, salts));
                assert_eq!(&levels, expected, "Merkle levels with {workers} workers");
                for index in [0, 1, code.len() / 2, code.len() - 1] {
                    assert_eq!(path(&levels, index), path(expected, index));
                }
            }
        }
    }
    #[test]
    fn native_multirow_and_small_root_one_aggregate_claim() {
        let message: Vec<_> = (0..1usize << shared::MIN_VARIABLES)
            .map(|i| B::from((i % 97) as u64))
            .collect();
        let a = FreshCommitment::commit(&message).unwrap();
        let b = FreshCommitment::commit(&[B::from(7u64), B::from(11u64)]).unwrap();
        let roots = [a.public_root(), b.public_root()];
        assert_eq!(shared::geometry(&roots[0]).unwrap().0, 2);
        let point = vec![e(2, 3); shared::MIN_VARIABLES];
        let forms = [
            mle_functional(&roots[0], &point).unwrap(),
            coefficient_functional(&roots[1], &[e(5, 7), e(13, 17)]).unwrap(),
        ];
        let (value, proof) = prove(
            &[&a, &b],
            &forms,
            b"aggregate",
            &mut Transcript::new(b"joint-test"),
        )
        .unwrap();
        let expected = crate::sumcheck_ext::eval_base_at_ext(&message, &point)
            + e(5, 7) * lift(B::from(7u64))
            + e(13, 17) * lift(B::from(11u64));
        assert_eq!(value, expected);
        let mut bad_nonce = proof.clone();
        bad_nonce.responses[1].queries[0].mask_nonce[0] ^= 1;
        assert_eq!(
            verify(
                &roots,
                &forms,
                value,
                b"aggregate",
                &bad_nonce,
                &mut Transcript::new(b"joint-test")
            ),
            Err(Error::Merkle)
        );
        assert_eq!(
            verify(
                &roots,
                &forms,
                value,
                b"aggregate",
                &proof,
                &mut Transcript::new(b"joint-test")
            ),
            Ok(())
        );
        assert_eq!(a.openings_used(), 1);
        assert_eq!(b.openings_used(), 1);
        assert!(
            verify(
                &roots,
                &forms,
                value + E::one(),
                b"aggregate",
                &proof,
                &mut Transcript::new(b"joint-test")
            )
            .is_err()
        );
        assert!(
            verify(
                &roots,
                &forms,
                value,
                b"wrong-context",
                &proof,
                &mut Transcript::new(b"joint-test")
            )
            .is_err()
        );
        let mut changed = proof.clone();
        changed.responses[1].blended[0] += E::one();
        assert!(
            verify(
                &roots,
                &forms,
                value,
                b"aggregate",
                &changed,
                &mut Transcript::new(b"joint-test")
            )
            .is_err()
        );
        let mut changed = proof.clone();
        changed.responses[1].queries[0].mask += E::one();
        assert!(
            verify(
                &roots,
                &forms,
                value,
                b"aggregate",
                &changed,
                &mut Transcript::new(b"joint-test")
            )
            .is_err()
        );
        let mut changed = proof.clone();
        changed.responses[0].queries[0].original[0] += B::one();
        assert!(
            verify(
                &roots,
                &forms,
                value,
                b"aggregate",
                &changed,
                &mut Transcript::new(b"joint-test")
            )
            .is_err()
        );
        let mut changed = roots.clone();
        changed[0].commitment.hide = false;
        assert_eq!(
            verify(
                &changed,
                &forms,
                value,
                b"aggregate",
                &proof,
                &mut Transcript::new(b"joint-test")
            ),
            Err(Error::Hiding)
        );
        let mut changed = forms.clone();
        changed[1].column[0] += E::one();
        assert!(
            verify(
                &roots,
                &changed,
                value,
                b"aggregate",
                &proof,
                &mut Transcript::new(b"joint-test")
            )
            .is_err()
        );
    }
    #[test]
    fn native_joint_openings_are_fresh_and_share_original_lifetime_budget() {
        let state = FreshCommitment::commit(&[B::from(23u64)]).unwrap();
        let root = state.public_root();
        let form = coefficient_functional(&root, &[E::one()]).unwrap();
        let mut previous = None;
        for _ in 0..shared::MAX_NATIVE_OPENINGS {
            let (value, proof) = prove(
                &[&state],
                &[form.clone()],
                b"fresh",
                &mut Transcript::new(b"joint-test"),
            )
            .unwrap();
            assert_eq!(
                verify(
                    &[root.clone()],
                    &[form.clone()],
                    value,
                    b"fresh",
                    &proof,
                    &mut Transcript::new(b"joint-test")
                ),
                Ok(())
            );
            if let Some(before) = previous {
                assert_ne!(before, proof.responses[0].mask_root);
            }
            previous = Some(proof.responses[0].mask_root);
        }
        assert_eq!(
            prove(
                &[&state],
                &[form.clone()],
                b"fresh",
                &mut Transcript::new(b"joint-test")
            )
            .err(),
            Some(Error::OpeningBudget)
        );
        let zero = coefficient_functional(&root, &[E::zero()]).unwrap();
        assert_eq!(
            prove(
                &[&state],
                &[zero],
                b"fresh",
                &mut Transcript::new(b"joint-test")
            )
            .err(),
            Some(Error::ZeroFunctional)
        );
    }

    #[test]
    fn native_cap_and_opening_policy_survive_original_state_transfer() {
        use crate::hash_pcs::MultilinearPcsProve;
        let state = FreshCommitment::commit(&[B::from(23u64)]).unwrap();
        let root = state.public_root();
        let (original, commitment) = state.into_native_parts().unwrap();
        assert_eq!(
            original.private_linear_open_limit(),
            shared::MAX_NATIVE_OPENINGS
        );
        assert_eq!(original.private_linear_open_count(), 0);
        let pcs = LigeroPcs {
            queries: shared::QUERIES,
        };
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pcs.open_ext(
                    &original,
                    &vec![E::zero(); root.variables],
                    &mut Transcript::new(b"legacy-consumer"),
                );
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || original.exempt_from_k_rule()
            ))
            .is_err()
        );
        assert_eq!(commitment.root, root.commitment.root);
    }
    #[test]
    fn global_masks_hide_individual_claims_algebraic_counterexample_guard() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(7);
        let forms = [
            Functional {
                row: vec![E::one()],
                column: vec![E::one()],
            },
            Functional {
                row: vec![E::one()],
                column: vec![E::one()],
            },
        ];
        let masks = orthogonal_masks(&forms, &[5, 5], &mut rng).unwrap();
        assert!(!masks[0][0].is_zero());
        assert_eq!(masks[0][0] + masks[1][0], E::zero());
        assert!(masks.iter().flatten().any(|x| !x.c1.is_zero()));
    }
}
