//! CUDA-backed prover for one native private Ligero opening. Coefficients,
//! codewords, and Merkle levels remain device-resident between commitment and
//! opening. The host still runs transcript, entropy, masking scalar work and
//! serializes the usual proof. The CUDA verifier keeps the fixed native
//! transcript and moves the opening's field and Merkle checks to the device.
use super::{B, E, Error, Functional, Query, Response, Root, fresh_rng, orthogonal_masks, shared};
use crate::{
    gpu_ntt::{to_u64, twiddles},
    hash_pcs::LigeroCommitment,
    transcript::Transcript,
};
use ark_ff::{UniformRand, Zero};
use ark_std::rand::RngCore;
use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicUsize, Ordering},
};
use zkml_reduction::hash_pcs::challenge_index;

const _: () = assert!(shared::MASK_NONCE_BYTES == 16);

#[repr(C)]
struct VerifyInput {
    originals: *const u64,
    masks: *const u64,
    nonces: *const u8,
    indices: *const u32,
    coefficients: *const u64,
    weights: *const u64,
    leaves: *const u32,
    frontier: *const u8,
    children: *const u32,
    level_counts: *const u32,
    rows: usize,
    width: usize,
    encoded: usize,
    queries: usize,
    leaf_count: usize,
    frontier_count: usize,
    parent_count: usize,
    level_count: usize,
}

unsafe extern "C" {
    fn cudaGetDevice(device: *mut i32) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
    fn zkml_ligero_native_verify_opening(
        input: *const VerifyInput,
        twiddles: *const u64,
        roots: *mut u8,
        claim: *mut u64,
        failed: *mut u32,
    ) -> i32;
    fn zkml_ligero_native_resident_commit(
        coefficients: *const u64,
        twiddles: *const u64,
        rows: usize,
        width: usize,
        encoded: usize,
        nonces: *const u8,
        root: *mut u8,
        status: *mut i32,
    ) -> *mut c_void;
    fn zkml_ligero_native_resident_free(state: *mut c_void);
    fn zkml_ligero_native_resident_combine(
        state: *const c_void,
        weights: *const u64,
        output: *mut u64,
    ) -> i32;
    fn zkml_ligero_native_resident_columns(
        state: *const c_void,
        indices: *const u32,
        count: usize,
        output: *mut u64,
    ) -> i32;
    fn zkml_ligero_native_resident_nodes(
        state: *const c_void,
        offsets: *const u32,
        count: usize,
        output: *mut u8,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaPcsError {
    Protocol(Error),
    Device(i32),
}

impl From<Error> for CudaPcsError {
    fn from(error: Error) -> Self {
        Self::Protocol(error)
    }
}

impl From<CudaPcsError> for Error {
    fn from(error: CudaPcsError) -> Self {
        match error {
            CudaPcsError::Protocol(error) => error,
            CudaPcsError::Device(_) => Error::Encoding,
        }
    }
}

fn checked(status: i32) -> Result<(), CudaPcsError> {
    if status == 0 {
        Ok(())
    } else {
        Err(CudaPcsError::Device(status))
    }
}

fn field_words(elements: &[E]) -> Vec<u64> {
    elements
        .iter()
        .flat_map(|value| [to_u64(value.c0), to_u64(value.c1)])
        .collect()
}

fn extension(words: &[u64]) -> E {
    E::new(B::from(words[0]), B::from(words[1]))
}

fn active_device() -> Result<i32, CudaPcsError> {
    let mut device = 0;
    checked(unsafe { cudaGetDevice(&mut device) })?;
    Ok(device)
}

struct DeviceGuard(Option<i32>);

impl DeviceGuard {
    fn activate(device: i32) -> Result<Self, CudaPcsError> {
        let previous = active_device()?;
        if device == previous {
            return Ok(Self(None));
        }
        checked(unsafe { cudaSetDevice(device) })?;
        Ok(Self(Some(previous)))
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            unsafe { cudaSetDevice(previous) };
        }
    }
}

/// An initialized, immutable CUDA allocation. Each FFI call reads this
/// allocation on its original device and synchronizes before returning.
struct DeviceRows {
    state: NonNull<c_void>,
    ordinal: i32,
    root: [u8; 32],
    rows: usize,
    width: usize,
    encoded: usize,
}

// CUDA runtime device selection is thread-local. Shared calls reselect the
// owning device and use independent temporary buffers. Destruction needs
// exclusive ownership and runs on the owning device as well.
unsafe impl Send for DeviceRows {}
unsafe impl Sync for DeviceRows {}

impl DeviceRows {
    fn commit(
        coefficients: &[u64],
        rows: usize,
        width: usize,
        encoded: usize,
        nonces: Option<&[[u8; shared::MASK_NONCE_BYTES]]>,
    ) -> Result<Self, CudaPcsError> {
        if rows == 0
            || width == 0
            || width > encoded
            || rows.checked_mul(width) != Some(coefficients.len())
            || encoded < 2
            || !encoded.is_power_of_two()
            || nonces.is_some_and(|salts| rows != 2 || salts.len() != encoded)
        {
            return Err(Error::Shape.into());
        }
        let ordinal = active_device()?;
        let twiddles = twiddles(encoded);
        let mut root = [0; 32];
        let mut status = 0;
        // The runtime copies all host buffers before returning. None is
        // borrowed by the CUDA handle.
        let raw = unsafe {
            zkml_ligero_native_resident_commit(
                coefficients.as_ptr(),
                twiddles.as_ptr(),
                rows,
                width,
                encoded,
                nonces.map_or(std::ptr::null(), |bytes| bytes.as_ptr().cast()),
                root.as_mut_ptr(),
                &mut status,
            )
        };
        checked(status)?;
        let state = NonNull::new(raw).ok_or(CudaPcsError::Device(status))?;
        Ok(Self {
            state,
            ordinal,
            root,
            rows,
            width,
            encoded,
        })
    }

    fn combine(&self, weights: &[E]) -> Result<Vec<E>, CudaPcsError> {
        if weights.len() != self.rows {
            return Err(Error::Shape.into());
        }
        let weights = field_words(weights);
        let mut output = vec![0; 2 * self.width];
        let _device = DeviceGuard::activate(self.ordinal)?;
        let status = unsafe {
            zkml_ligero_native_resident_combine(
                self.state.as_ptr(),
                weights.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        checked(status)?;
        Ok(output.chunks_exact(2).map(extension).collect())
    }

    /// Only the queried original columns, in the verifier's query order.
    fn columns(&self, indices: &[usize]) -> Result<Vec<u64>, CudaPcsError> {
        let indices = indices
            .iter()
            .map(|&index| {
                if index < self.encoded {
                    u32::try_from(index).map_err(|_| Error::Shape)
                } else {
                    Err(Error::Shape)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let words = self.rows.checked_mul(indices.len()).ok_or(Error::Shape)?;
        let mut output = vec![0; words];
        let _device = DeviceGuard::activate(self.ordinal)?;
        let status = unsafe {
            zkml_ligero_native_resident_columns(
                self.state.as_ptr(),
                indices.as_ptr(),
                indices.len(),
                output.as_mut_ptr(),
            )
        };
        checked(status)?;
        Ok(output)
    }

    fn frontier(&self, positions: &[(usize, usize)]) -> Result<Vec<[u8; 32]>, CudaPcsError> {
        let offsets = positions
            .iter()
            .map(|&(height, index)| {
                if height > self.encoded.trailing_zeros() as usize {
                    return Err(Error::Shape);
                }
                let nodes = self.encoded >> height;
                if index >= nodes {
                    return Err(Error::Shape);
                }
                // The device tree is packed as leaves, parents, ..., root.
                u32::try_from(2 * (self.encoded - nodes) + index).map_err(|_| Error::Shape)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut output = vec![[0u8; 32]; offsets.len()];
        let _device = DeviceGuard::activate(self.ordinal)?;
        let status = unsafe {
            zkml_ligero_native_resident_nodes(
                self.state.as_ptr(),
                offsets.as_ptr(),
                offsets.len(),
                output.as_mut_ptr().cast(),
            )
        };
        checked(status)?;
        Ok(output)
    }
}

impl Drop for DeviceRows {
    fn drop(&mut self) {
        let _device = DeviceGuard::activate(self.ordinal);
        unsafe { zkml_ligero_native_resident_free(self.state.as_ptr()) }
    }
}

/// Fresh 896-query hiding commitment for a single tensor shard. The device
/// backend has its own live opening counter and never falls back to CPU PCS.
pub struct CudaFreshCommitment {
    device: DeviceRows,
    root: Root,
    opens: AtomicUsize,
}

impl CudaFreshCommitment {
    pub fn commit(values: &[B]) -> Result<Self, CudaPcsError> {
        let geometry = super::geometry_for_words(values.len())?;
        let mut rng = fresh_rng()?;
        let width = geometry.columns + geometry.padding;
        let mut coefficients = vec![0; geometry.rows * width];
        for (r, row) in coefficients.chunks_exact_mut(width).enumerate() {
            let offset = r * geometry.columns;
            let available = values.len().saturating_sub(offset).min(geometry.columns);
            if available != 0 {
                for (target, &value) in row.iter_mut().zip(&values[offset..offset + available]) {
                    *target = to_u64(value);
                }
            }
            for pad in &mut row[geometry.columns..] {
                *pad = to_u64(B::rand(&mut rng));
            }
        }
        let device =
            DeviceRows::commit(&coefficients, geometry.rows, width, geometry.encoded, None)?;
        Ok(Self {
            root: Root {
                commitment: LigeroCommitment::with_hiding(device.root, true),
                variables: geometry.variables,
            },
            device,
            opens: AtomicUsize::new(0),
        })
    }

    pub fn public_root(&self) -> Root {
        self.root.clone()
    }

    pub fn openings_used(&self) -> usize {
        self.opens.load(Ordering::Relaxed)
    }

    fn charge_opening(&self) -> Result<(), CudaPcsError> {
        self.opens
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                (used < shared::MAX_NATIVE_OPENINGS).then_some(used + 1)
            })
            .map(|_| ())
            .map_err(|_| Error::OpeningBudget.into())
    }
}

struct SaltedMask {
    device: DeviceRows,
    nonces: Vec<[u8; shared::MASK_NONCE_BYTES]>,
}

impl SaltedMask {
    fn commit(message: &[E], encoded: usize, rng: &mut impl RngCore) -> Result<Self, CudaPcsError> {
        let mut nonces = vec![[0; shared::MASK_NONCE_BYTES]; encoded];
        for nonce in &mut nonces {
            rng.fill_bytes(nonce);
        }
        // Two planar coefficient rows share the base-field NTT routine, while
        // the mask-leaf kernel hashes each extension value's two components.
        let coefficients = message
            .iter()
            .map(|value| to_u64(value.c0))
            .chain(message.iter().map(|value| to_u64(value.c1)))
            .collect::<Vec<_>>();
        let device = DeviceRows::commit(&coefficients, 2, message.len(), encoded, Some(&nonces))?;
        Ok(Self { device, nonces })
    }
}

/// Native masked joint opening with the unchanged proof wire and CPU-verifier
/// semantics. Device work includes row combinations, both blinded codeword
/// encodes and Merkle trees, and every original/mask query and frontier gather.
pub fn prove_multiproof(
    states: &[&CudaFreshCommitment],
    forms: &[Functional],
    context: &[u8],
    t: &mut Transcript,
) -> Result<(E, shared::multiproof::Proof), CudaPcsError> {
    let roots: Vec<_> = states.iter().map(|state| state.public_root()).collect();
    shared::validate(&roots, forms, context)?;
    shared::multiproof::legacy_expanded_len(&roots).map_err(|_| Error::Shape)?;
    let ordinal = states.first().ok_or(Error::Shape)?.device.ordinal;
    if states.iter().any(|state| state.device.ordinal != ordinal) {
        return Err(Error::Context.into());
    }
    let _device = DeviceGuard::activate(ordinal)?;
    for state in states {
        state.charge_opening()?;
    }

    let messages = states
        .iter()
        .zip(forms)
        .map(|(state, form)| state.device.combine(&form.row))
        .collect::<Result<Vec<_>, _>>()?;
    let claim = forms
        .iter()
        .zip(&messages)
        .fold(E::zero(), |sum, (form, message)| {
            sum + form
                .column
                .iter()
                .zip(message)
                .map(|(a, b)| *a * b)
                .sum::<E>()
        });
    shared::bind_statement(&roots, forms, claim, context, t)?;
    let mut rng = fresh_rng()?;
    let lengths: Vec<_> = messages.iter().map(Vec::len).collect();
    let masks = orthogonal_masks(forms, &lengths, &mut rng)?;
    let mask_trees = states
        .iter()
        .zip(&masks)
        .map(|(state, mask)| SaltedMask::commit(mask, state.device.encoded, &mut rng))
        .collect::<Result<Vec<_>, _>>()?;
    let mut blinders: Vec<Vec<E>> = lengths
        .iter()
        .map(|&len| (0..len).map(|_| E::rand(&mut rng)).collect())
        .collect();
    let blinder_trees = states
        .iter()
        .zip(&blinders)
        .map(|(state, blinder)| SaltedMask::commit(blinder, state.device.encoded, &mut rng))
        .collect::<Result<Vec<_>, _>>()?;
    let mask_roots: Vec<_> = mask_trees.iter().map(|tree| tree.device.root).collect();
    let blinder_roots: Vec<_> = blinder_trees.iter().map(|tree| tree.device.root).collect();
    let (rho, mixing) = shared::bind_masks(&mask_roots, &blinder_roots, &roots, t)?;
    let mut responses = Vec::with_capacity(states.len());
    for (i, (state, code_test)) in states.iter().zip(&mut blinders).enumerate() {
        let rows = state.device.rows;
        let alpha = &mixing[i];
        let combined = state.device.combine(&alpha[..rows])?;
        for ((item, mask), row_dot) in code_test.iter_mut().zip(&masks[i]).zip(combined) {
            *item += alpha[rows] * mask + row_dot;
        }
        responses.push(Response {
            mask_root: mask_roots[i],
            code_blind_root: blinder_roots[i],
            blended: messages[i]
                .iter()
                .zip(&masks[i])
                .map(|(a, b)| rho * a + b)
                .collect(),
            code_test: std::mem::take(code_test),
            queries: Vec::new(),
        });
    }
    shared::bind_responses(&responses, t);

    let mut frontiers = Vec::with_capacity(states.len());
    for (i, (state, response)) in states.iter().zip(&mut responses).enumerate() {
        let encoded = state.device.encoded;
        let indices: Vec<_> = (0..shared::QUERIES)
            .map(|_| challenge_index::<B>(t, encoded))
            .collect();
        let originals = state.device.columns(&indices)?;
        let mask = &mask_trees[i];
        let blinder = &blinder_trees[i];
        let mask_values = mask.device.columns(&indices)?;
        let blinder_values = blinder.device.columns(&indices)?;
        let positions = shared::multiproof::frontier_positions(&indices, encoded)?;
        frontiers.push(shared::multiproof::Frontiers {
            original: state.device.frontier(&positions)?,
            mask: mask.device.frontier(&positions)?,
            code_blind: blinder.device.frontier(&positions)?,
        });
        for (query, (&index, original)) in indices
            .iter()
            .zip(originals.chunks_exact(state.device.rows))
            .enumerate()
        {
            response.queries.push(Query {
                index,
                original: original.iter().map(|&word| B::from(word)).collect(),
                original_path: Vec::new(),
                mask: extension(&mask_values[2 * query..2 * query + 2]),
                mask_nonce: mask.nonces[index],
                mask_path: Vec::new(),
                code_blind: extension(&blinder_values[2 * query..2 * query + 2]),
                code_blind_nonce: blinder.nonces[index],
                code_blind_path: Vec::new(),
            });
        }
    }
    Ok((
        claim,
        shared::multiproof::Proof {
            data: shared::Proof { responses },
            frontiers,
        },
    ))
}

/// Verify the existing native multiproof format using CUDA for the extension
/// dot product, response NTTs, column checks and all three Merkle trees. Shape,
/// the Fiat–Shamir transcript and aggregate scalar comparison remain on the
/// host. Failure never falls back to the CPU verifier; discard the transcript
/// on any error.
pub fn verify_multiproof(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &shared::multiproof::Proof,
    t: &mut Transcript,
) -> Result<(), CudaPcsError> {
    verify_multiproof_parts(
        roots,
        forms,
        claim,
        context,
        &proof.data,
        &proof.frontiers,
        t,
    )
}

pub fn verify_multiproof_parts(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    data: &shared::Proof,
    frontiers: &[shared::multiproof::Frontiers],
    t: &mut Transcript,
) -> Result<(), CudaPcsError> {
    shared::validate(roots, forms, context)?;
    shared::multiproof::encoded_len_parts(roots, data, frontiers).map_err(|_| Error::Shape)?;
    let responses = &data.responses;
    shared::bind_statement(roots, forms, claim, context, t)?;
    let mask_roots: Vec<_> = responses
        .iter()
        .map(|response| response.mask_root)
        .collect();
    let blinder_roots: Vec<_> = responses
        .iter()
        .map(|response| response.code_blind_root)
        .collect();
    let (rho, mixing) = shared::bind_masks(&mask_roots, &blinder_roots, roots, t)?;
    shared::bind_responses(responses, t);

    let mut aggregate = E::zero();
    for ((((root, form), response), frontier), alpha) in roots
        .iter()
        .zip(forms)
        .zip(responses)
        .zip(frontiers)
        .zip(&mixing)
    {
        let (_, _, encoded, _) = shared::geometry(root)?;
        for q in &response.queries {
            if q.index != challenge_index::<B>(t, encoded) {
                return Err(Error::Queries.into());
            }
        }
        aggregate += verify_response(root, form, response, frontier, alpha, rho)?;
    }
    if aggregate != rho * claim {
        return Err(Error::Claim.into());
    }
    Ok(())
}

pub(crate) fn verifier_accelerator() -> shared::VerifierAccelerator {
    shared::VerifierAccelerator {
        multiproof: verify_parts_for_backend,
        sumcheck_rounds: crate::adamw_native_sumcheck::verify_rounds_cuda,
    }
}

fn verify_parts_for_backend(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    data: &shared::Proof,
    frontiers: &[shared::multiproof::Frontiers],
    t: &mut Transcript,
) -> Result<(), Error> {
    verify_multiproof_parts(roots, forms, claim, context, data, frontiers, t).map_err(Error::from)
}

fn verify_response(
    root: &Root,
    form: &Functional,
    response: &Response,
    frontier: &shared::multiproof::Frontiers,
    alpha: &[E],
    rho: E,
) -> Result<E, CudaPcsError> {
    use super::cuda_frontier::FrontierPlan;
    use std::collections::BTreeMap;

    let (rows, columns, encoded, pad) = shared::geometry(root)?;
    if alpha.len() != rows + 1 {
        return Err(Error::Shape.into());
    }
    let width = columns + pad;
    let indices: Vec<_> = response.queries.iter().map(|q| q.index).collect();
    let plan = FrontierPlan::new(&indices, encoded)?;
    let indices = indices
        .into_iter()
        .map(|index| u32::try_from(index).map_err(|_| Error::Shape))
        .collect::<Result<Vec<_>, _>>()?;

    // As in the CPU verifier, repeated query positions must have the same
    // content, not just a matching index. Hash each unique leaf once.
    let mut first = BTreeMap::<usize, &Query>::new();
    let mut originals = Vec::with_capacity(rows * response.queries.len());
    let mut masks = Vec::with_capacity(4 * response.queries.len());
    let mut nonces = Vec::with_capacity(2 * shared::MASK_NONCE_BYTES * response.queries.len());
    for q in &response.queries {
        if let Some(previous) = first.get(&q.index) {
            if previous.original != q.original
                || previous.mask != q.mask
                || previous.mask_nonce != q.mask_nonce
                || previous.code_blind != q.code_blind
                || previous.code_blind_nonce != q.code_blind_nonce
            {
                return Err(Error::Merkle.into());
            }
        } else {
            first.insert(q.index, q);
        }
        originals.extend(q.original.iter().map(|&value| to_u64(value)));
        masks.extend([
            to_u64(q.mask.c0),
            to_u64(q.mask.c1),
            to_u64(q.code_blind.c0),
            to_u64(q.code_blind.c1),
        ]);
        nonces.extend_from_slice(&q.mask_nonce);
        nonces.extend_from_slice(&q.code_blind_nonce);
    }
    let mut coefficients = Vec::with_capacity(4 * width);
    for codeword in [&response.blended, &response.code_test] {
        coefficients.extend(codeword.iter().map(|value| to_u64(value.c0)));
        coefficients.extend(codeword.iter().map(|value| to_u64(value.c1)));
    }
    let mut weights = field_words(&form.row);
    weights.extend(field_words(alpha));
    weights.extend([to_u64(rho.c0), to_u64(rho.c1)]);
    weights.extend(field_words(&form.column));
    // Hiding pad contributes to the RS response, never to the column claim.
    weights.resize(2 * (2 * rows + 2 + width), 0);

    let mut frontier_words = Vec::with_capacity(96 * frontier.original.len());
    for ((original, mask), blind) in frontier
        .original
        .iter()
        .zip(&frontier.mask)
        .zip(&frontier.code_blind)
    {
        frontier_words.extend_from_slice(original);
        frontier_words.extend_from_slice(mask);
        frontier_words.extend_from_slice(blind);
    }
    let twiddles = twiddles(encoded);
    let input = VerifyInput {
        originals: originals.as_ptr(),
        masks: masks.as_ptr(),
        nonces: nonces.as_ptr(),
        indices: indices.as_ptr(),
        coefficients: coefficients.as_ptr(),
        weights: weights.as_ptr(),
        leaves: plan.leaves.as_ptr(),
        frontier: frontier_words.as_ptr(),
        children: plan.children.as_ptr(),
        level_counts: plan.level_counts.as_ptr(),
        rows,
        width,
        encoded,
        queries: indices.len(),
        leaf_count: plan.leaves.len(),
        frontier_count: frontier.original.len(),
        parent_count: plan.children.len() / 2,
        level_count: plan.level_counts.len(),
    };
    let mut actual: [[u8; 32]; 3] = [[0; 32]; 3];
    let mut column_value = [0; 2];
    let mut failed = 0;
    let status = unsafe {
        zkml_ligero_native_verify_opening(
            &input,
            twiddles.as_ptr(),
            actual.as_mut_ptr().cast(),
            column_value.as_mut_ptr(),
            &mut failed,
        )
    };
    checked(status)?;
    if actual
        != [
            root.commitment.root,
            response.mask_root,
            response.code_blind_root,
        ]
    {
        return Err(Error::Merkle.into());
    }
    if failed != 0 {
        return Err(Error::Encoding.into());
    }
    Ok(extension(&column_value))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compile this gate now, run it only when the Nano CUDA validation is
    // authorized. Synthetic values exercise the 1024x256 Nano gate shape.
    #[test]
    #[ignore = "requires CUDA and runs a Nano-shaped PCS parity check"]
    fn cuda_and_cpu_verify_each_others_native_opening_at_nano_gate_shape() {
        use crate::adamw_native_private_pcs::{FreshCommitment, prove_multiproof as prove_cpu};
        let values: Vec<_> = (0..1024 * 256)
            .map(|i| B::from(1_000_003u64 * i + 7u64))
            .collect();
        let gpu = CudaFreshCommitment::commit(&values).unwrap();
        let cpu = FreshCommitment::commit(&values).unwrap();
        let gpu_root = gpu.public_root();
        let cpu_root = cpu.public_root();
        assert_eq!(gpu_root.variables, 18);
        assert_eq!(gpu_root.variables, cpu_root.variables);
        let point = vec![E::new(B::from(7u64), B::from(11u64)); gpu_root.variables];
        let form = shared::mle_functional(&gpu_root, &point).unwrap();
        let forms = &[form];
        let gpu_roots = &[gpu_root];
        let cpu_roots = &[cpu_root];
        let label = b"nano-gate-pcs-parity";
        let context = b"synthetic-gate-1024x256";
        let (gpu_claim, gpu_proof) =
            prove_multiproof(&[&gpu], forms, context, &mut Transcript::new(label)).unwrap();
        shared::multiproof::verify(
            gpu_roots,
            forms,
            gpu_claim,
            context,
            &gpu_proof,
            &mut Transcript::new(label),
        )
        .unwrap();
        verify_multiproof(
            gpu_roots,
            forms,
            gpu_claim,
            context,
            &gpu_proof,
            &mut Transcript::new(label),
        )
        .unwrap();
        let (cpu_claim, cpu_proof) =
            prove_cpu(&[&cpu], forms, context, &mut Transcript::new(label)).unwrap();
        assert_eq!(gpu_claim, cpu_claim);
        verify_multiproof(
            cpu_roots,
            forms,
            cpu_claim,
            context,
            &cpu_proof,
            &mut Transcript::new(label),
        )
        .unwrap();
    }
}
