//! **The verifier half of the lookup argument** (TCB_SPLIT_MAP.md §5.2 step 2).
//!
//! In the commit-nothing chaining both vectors are virtual, and revealing the
//! gather permutation `perm` determines BOTH of them against the PUBLIC table:
//! `values[i] = table.inputs[perm[i]]`, `outputs[i] = table.outputs[perm[i]]`.
//! So there is nothing to bind — the verifier RECOMPUTES both vectors and checks
//! the incoming out-claim against its own reconstruction.
//!
//! That is why [`Table`] is `S` and had to cross with the verifier: the whole
//! argument is "the outputs are what the public table says", and a table the
//! auditor does not hold is a table the prover chose. (`TCB_SPLIT_MAP.md` §6.1
//! is the live instance of exactly that failure one level up, at
//! `LayerStatement::silu_table` — the type crossing here does not fix it, but it
//! is the seat the fix has to be applied from.)
//!
//! [`post_reveal_lookup_point_generic`] is the other `S`: the values-claim point
//! is squeezed AFTER `perm` is absorbed, so `perm` is fixed before the point
//! exists and Schwartz–Zippel pins the whole gathered vector. Two copies of that
//! derivation could drift; there is one.
//!
//! The table CONSTRUCTORS (`relu_table`, `silu_table`, `silu_bf16_table`, the
//! specs), the BN254-era committed `prove`/`verify`, `prove_chained`,
//! `table_perm` and `table_index` stayed in `zkml_proto::lookup`, which
//! re-exports this module.

use crate::matmul::EvalClaim;
use crate::pcs::PcsError;
use crate::sumcheck::SumcheckError;
use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

/// A public lookup table: `outputs[i] = f(inputs[i])` for the argument's `f`.
#[derive(Clone, Debug)]
pub struct Table<F: PrimeField> {
    pub inputs: Vec<F>,
    pub outputs: Vec<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum LookupError {
    PermIndexOutOfRange,
    ValuesSumcheck(SumcheckError),
    ValuesFinalEvalMismatch,
    ValuesPcs(PcsError),
    OutputsSumcheck(SumcheckError),
    OutputsFinalEvalMismatch,
    OutputsPcs(PcsError),
    RhsMismatch,
}

/// **Bytes per index for a lookup table of `table_len` entries** — the fewest
/// that can hold `table_len - 1`, between 1 and 8.
///
/// The alphabet decides the width, and it is not always 256. The PUBLIC SiLU
/// tables are the 256-entry fp8 alphabet (`resident::mlp::sound::SILU_TABLE_LEN`)
/// and index in ONE byte, but the table the resident MLP actually gathers
/// against is `resident::mlp::sound::silu_table_for`'s — the DEDUPLICATED gate
/// values of that block — and `reveal_projection` prices its worst case at all
/// `s·d_ff` distinct. So the win is `8/width`: 8× at an fp8 alphabet, 4× at a
/// bf16 one, 2× at that worst case. Deriving the width instead of fixing it
/// takes whatever is available at each shape and never over-claims.
pub fn perm_index_bytes(table_len: usize) -> usize {
    let max = table_len.saturating_sub(1) as u64;
    let bits = (u64::BITS - max.leading_zeros()).max(1) as usize;
    bits.div_ceil(8).clamp(1, 8)
}

/// **Absorb a lookup permutation, packed to the table's own width.**
///
/// [`perm_index_bytes`] bytes per index instead of eight — a cut on
/// `arg.lookup`, the ONE reveal family the 2026-08-19 compaction round did not
/// reach (4.00 GiB, 3.5 % of the FS image at L=16 seq 4096).
///
/// # Why a length-dependent encoding is not an ambiguity
///
/// `table_len` is absorbed FIRST, so the width is a function of a value already
/// in the record: two widths cannot be read as one another, and a prover and a
/// verifier holding tables of different sizes diverge HERE rather than
/// disagreeing silently about how to parse the same bytes. (The table length
/// was bound by nothing before this; that is a small side win.)
///
/// # The bound, stated: no index can silently truncate
///
/// `width` is derived from `table_len`, and EVERY caller — `verify_chained`,
/// `stark::attn::ext::verify_lookup_chained_ext`, and the BN254-era
/// `lookup::verify` — range-checks `perm[i] < table.inputs.len()` BEFORE
/// calling this, so an absorbed index is always below `table_len` and therefore
/// always inside `width` bytes. On a prover, `table_perm` returns positions in
/// the table by construction. If either invariant ever breaks,
/// [`Transcript::absorb_indices_packed`] REFUSES (asserts) rather than wrapping.
pub fn absorb_perm(t: &mut Transcript, perm: &[usize], table_len: usize) {
    t.absorb_u64s(&[table_len as u64]);
    t.absorb_indices_packed(perm, perm_index_bytes(table_len));
}

/// Bytes one packed index reveal puts in the Fiat-Shamir image, for the
/// accounting `LookupReduceProof::reveal_bytes` reports.
pub fn perm_reveal_bytes(n: usize, table_len: usize) -> usize {
    n * perm_index_bytes(table_len)
}

/// MLE evaluation at a point. `S`: prover and verifier must agree on it.
pub fn evaluate_mle<F: PrimeField>(mle: &DenseMultilinearExtension<F>, point: &[F]) -> F {
    use ark_poly::Polynomial;
    mle.evaluate(&point.to_vec())
}

#[derive(Clone, Debug)]
pub struct ChainedLookupProof {
    pub perm: Vec<usize>,
}

/// The point a chained lookup emits its values-claim at: squeezed AFTER the
/// `perm` reveal and the incoming out-claim are absorbed. At the CALLER's point
/// the reveal is not binding — the prover knows it before choosing `perm`, and
/// the executed class-swap forgery used exactly that. Field-generic twin of
/// `stark::attn::ext::post_reveal_lookup_point`, which is built from
/// `cast::absorb_claims_ext` / `cast::post_reveal_point`.
pub fn post_reveal_lookup_point_generic<F: PrimeField>(
    transcript: &mut Transcript,
    out_claim: &EvalClaim<F>,
    n_vars: usize,
) -> Vec<F> {
    transcript.absorb_field_elements(&out_claim.point);
    transcript.absorb_field_element(&out_claim.value);
    (0..n_vars).map(|_| transcript.challenge_field_element::<F>()).collect()
}

/// Verifier for `prove_chained`: range-checks perm, recomputes both vectors
/// from the public table + perm, checks the outputs-claim at the caller's
/// point, and returns the values-claim at the POST-REVEAL point.
pub fn verify_chained<F: PrimeField>(
    out_claim: &EvalClaim<F>,
    table: &Table<F>,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Result<EvalClaim<F>, LookupError> {
    if proof.perm.len() != (1usize << n_vars) {
        return Err(LookupError::PermIndexOutOfRange);
    }
    if proof.perm.iter().any(|&p| p >= table.inputs.len()) {
        return Err(LookupError::PermIndexOutOfRange);
    }
    absorb_perm(transcript, &proof.perm, table.inputs.len());
    let rho = post_reveal_lookup_point_generic(transcript, out_claim, n_vars);

    let outputs_recomp: Vec<F> = proof.perm.iter().map(|&p| table.outputs[p]).collect();
    let o_eval = evaluate_mle(&DenseMultilinearExtension::from_evaluations_vec(n_vars, outputs_recomp), &out_claim.point);
    if o_eval != out_claim.value {
        return Err(LookupError::OutputsFinalEvalMismatch);
    }
    let values_recomp: Vec<F> = proof.perm.iter().map(|&p| table.inputs[p]).collect();
    let v_value = evaluate_mle(&DenseMultilinearExtension::from_evaluations_vec(n_vars, values_recomp), &rho);
    Ok(EvalClaim { point: rho, value: v_value })
}

#[cfg(test)]
mod perm_pack_tests {
    use super::*;

    fn image(f: impl FnOnce(&mut Transcript)) -> [u8; 32] {
        let mut t = Transcript::new(b"perm-pack-gate");
        f(&mut t);
        t.digest()
    }

    /// The width is the fewest bytes that hold `table_len - 1`, at every
    /// boundary. A width that was one too small would truncate; one too large
    /// gives the reveal back the bytes this exists to remove.
    #[test]
    fn the_width_is_the_fewest_bytes_the_table_needs() {
        for (len, want) in [
            (0usize, 1usize), (1, 1), (2, 1), (256, 1), (257, 2),
            (1 << 16, 2), ((1 << 16) + 1, 3), (1 << 24, 3), ((1 << 24) + 1, 4),
            (usize::MAX, 8),
        ] {
            assert_eq!(perm_index_bytes(len), want, "table_len={len}");
            // …and it is exactly wide enough for the largest INDEX, which is
            // `len - 1`: every caller range-checks `perm[i] < len` first.
            let w = perm_index_bytes(len);
            assert!(len.saturating_sub(1) as u128 <= (1u128 << (8 * w)) - 1, "table_len={len}");
        }
    }

    /// **THE PACKING ROUND-TRIPS, over the WHOLE 8-bit domain** (and at the
    /// wider widths). The absorbed bytes are exactly the index's little-endian
    /// prefix in order, so they decode back to the permutation — the property
    /// that makes a narrow reveal a reveal and not a lossy summary. Boundary
    /// indices included explicitly.
    #[test]
    fn the_packed_perm_is_its_own_bytes_and_decodes_back() {
        let full: Vec<usize> = (0..256).collect();
        for (perm, w) in [
            (vec![], 1usize),
            (vec![0], 1),
            (vec![255], 1),
            (vec![0, 255, 0, 255], 1),
            (full.clone(), 1),
            (vec![0, 256, 65535], 2),
            (vec![0, 65536, (1 << 24) - 1], 3),
            (vec![0, 1 << 24, u32::MAX as usize], 4),
        ] {
            let bytes: Vec<u8> =
                perm.iter().flat_map(|&p| (p as u64).to_le_bytes()[..w].to_vec()).collect();
            assert_eq!(
                image(|t| t.absorb_indices_packed(&perm, w)),
                image(|t| t.absorb_bytes(&bytes)),
                "width {w}: the packed absorb is not the byte string it claims to be"
            );
            let back: Vec<usize> = bytes
                .chunks_exact(w)
                .map(|c| {
                    let mut b = [0u8; 8];
                    b[..w].copy_from_slice(c);
                    u64::from_le_bytes(b) as usize
                })
                .collect();
            assert_eq!(back, perm, "width {w}: the packed bytes do not decode back to the perm");
        }
        // Width 8 IS the encoding it replaces, byte for byte.
        let p: Vec<usize> = (0..37).map(|i| i * 7 + 1).collect();
        assert_eq!(image(|t| t.absorb_indices_packed(&p, 8)), image(|t| t.absorb_indices(&p)));
    }

    /// …and it is INJECTIVE: moving any one index moves the image. A packing
    /// that collided would be a reveal that reveals nothing.
    #[test]
    fn moving_one_index_moves_the_packed_image() {
        let base: Vec<usize> = (0..64).map(|i| (i * 7 + 3) % 256).collect();
        let b0 = image(|t| t.absorb_indices_packed(&base, 1));
        for i in [0usize, 1, 31, 63] {
            let mut m = base.clone();
            m[i] = (m[i] + 1) % 256;
            assert_ne!(b0, image(|t| t.absorb_indices_packed(&m, 1)), "index {i} does not move it");
        }
    }

    /// **NO INDEX CAN SILENTLY TRUNCATE.** 256 is the first value with no 1-byte
    /// encoding; the packing refuses it rather than wrapping it to 0, which
    /// would give two different perms one transcript image.
    #[test]
    #[should_panic(expected = "MUST NOT be truncated")]
    fn an_index_past_the_width_refuses_rather_than_wraps() {
        let mut t = Transcript::new(b"perm-pack-gate");
        t.absorb_indices_packed(&[256], 1);
    }

    /// The dispatch: the width comes from the table length, that length is
    /// absorbed FIRST, and two widths can never be read as one another.
    #[test]
    fn the_encoding_is_a_function_of_the_absorbed_table_length() {
        let perm: Vec<usize> = (0..32).map(|i| i % 200).collect();
        let narrow = image(|t| absorb_perm(t, &perm, 256));
        let wide = image(|t| absorb_perm(t, &perm, 300));
        assert_ne!(narrow, wide, "the two widths must not share an image");
        assert_eq!(
            narrow,
            image(|t| {
                t.absorb_u64s(&[256u64]);
                t.absorb_indices_packed(&perm, 1);
            }),
            "the absorb is length-then-packed-bytes"
        );
        assert_eq!(perm_reveal_bytes(1000, 256), 1000);
        assert_eq!(perm_reveal_bytes(1000, 300), 2000);
        assert_eq!(perm_reveal_bytes(1000, usize::MAX), 8000, "the worst case is what it was");
    }

    /// The 8× arm is not hypothetical: the PUBLIC SiLU tables are the 256-entry
    /// fp8 alphabet and index in one byte. Recorded next to the reminder that
    /// the RESIDENT path gathers against `silu_table_for`'s deduplicated gate
    /// values instead, whose width is whatever that alphabet needs.
    #[test]
    fn the_public_silu_tables_index_in_one_byte() {
        use crate::bf16::Bf16;
        use crate::fp8::Fp8;
        for (name, len) in [
            ("SILU_TABLE_LEN", crate::resident::mlp::sound::SILU_TABLE_LEN),
            ("silu fp8", crate::resident::mlp::sound::silu_public_table::<Fp8>().len()),
            ("silu bf16", crate::resident::mlp::sound::silu_public_table::<Bf16>().len()),
            ("silu' fp8", crate::resident::mlp::sound::silu_prime_public_table::<Fp8>().len()),
        ] {
            assert_eq!(perm_index_bytes(len), 1, "{name} has {len} entries");
        }
    }
}
