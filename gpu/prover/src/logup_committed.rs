//! Committed-LogUp increment #1 (PoC): the BATCHED (multi-column) fractional-sum
//! identity over GF(p²) — the α-sharing mechanism that lets every reveal site in
//! the model collapse into ONE lookup instance.
//!
//! `src/logup.rs` already implements Haböck's *single*-column committed LogUp
//! (fractional identity + two sum-checks + Ligero-committed helper, plus the
//! fixed-ulp cast composition — all TDD'd). What it does NOT yet cover — and what
//! `COMMITTED_LOGUP_DESIGN.md` §1 relies on ("batching multiple lookups under one
//! challenge", LIT_REVIEW §9 "all lookup families share one instance via α-RLC")
//! — is the MERGED identity across many witness columns that share a public
//! table:
//!
//!   Σ_c Σ_i 1/(α − w_{c,i})  =  Σ_j M_j/(α − t_j),   M_j = Σ_c mult_j(column c)
//!
//! i.e. every column that draws from the SAME table T contributes to ONE summed
//! multiplicity vector M (size |T|, small) and ONE grand LHS. A single random α
//! (drawn AFTER all columns are bound) certifies the whole family by
//! Schwartz–Zippel: equal rational functions ⇒ equal poles-with-multiplicity ⇒
//! every w_{c,i} ∈ T with the claimed total counts. This is the identity a
//! whole-model prover checks once instead of hashing 256 MiB of per-entry
//! reveals.
//!
//! This module is a pure-field PoC of that identity (no sum-check / PCS — those
//! are already proven single-column in `logup.rs` and extend column-wise). It is
//! the smallest testable primitive on the path from the built single-column core
//! to the live reveal-replacement: it pins the batching algebra and its reject
//! behaviour (tampered multiplicity, out-of-table value) so the wiring layer can
//! be built against a known-good reference.

use crate::goldilocks::{Goldilocks as B, Ext as E};
use crate::logup::{prove_committed_lookup, verify_committed_lookup, CommittedLookupProof};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use std::collections::HashMap;

use crate::goldilocks::lift;

/// Summed multiplicities of `table` entries across ALL `columns` (every column
/// drawn from the same public `table`). `None` if any value in any column is not
/// in the table — an honest prover cannot then build the merged argument.
pub fn merged_multiplicities(columns: &[&[B]], table: &[B]) -> Option<Vec<u64>> {
    let idx: HashMap<B, usize> = table.iter().enumerate().map(|(j, &t)| (t, j)).collect();
    let mut m = vec![0u64; table.len()];
    for col in columns {
        for &w in col.iter() {
            let j = *idx.get(&w)?;
            m[j] += 1;
        }
    }
    Some(m)
}

/// Grand LHS Σ_c Σ_i 1/(α − w_{c,i}) over every entry of every column. `None`
/// only if α coincides with a witness value (negligible probability for a random
/// α over GF(p²)).
pub fn merged_lhs(alpha: E, columns: &[&[B]]) -> Option<E> {
    let mut s = E::zero();
    for col in columns {
        for &w in col.iter() {
            s += (alpha - lift(w)).inverse()?;
        }
    }
    Some(s)
}

/// RHS Σ_j M_j/(α − t_j) from the public table and the summed multiplicities.
/// `None` only if α coincides with a table entry (negligible probability).
pub fn merged_rhs(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
    if m.len() != table.len() {
        return None;
    }
    let mut s = E::zero();
    for (&tj, &mj) in table.iter().zip(m) {
        let inv = (alpha - lift(tj)).inverse()?;
        s += crate::goldilocks::lift(B::from(mj)) * inv;
    }
    Some(s)
}

/// The merged-lookup identity check at a random `alpha`: `true` iff the batched
/// LHS over all columns equals the RHS built from the claimed summed
/// multiplicities. This is the O(entries) prover-side identity whose SUCCINCT
/// (O(log n) + O(|table|)) discharge is exactly the two committed sum-checks
/// already built per-column in `logup.rs`.
pub fn check_merged_identity(columns: &[&[B]], table: &[B], m: &[u64], alpha: E) -> bool {
    match (merged_lhs(alpha, columns), merged_rhs(alpha, table, m)) {
        (Some(lhs), Some(rhs)) => lhs == rhs,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Increment 2 — batched committed lookup (SUCCINCT discharge of §1).
//
// Increment 1 (above) proves the batched fractional-sum IDENTITY over GF(p²) by
// pure field arithmetic. This layer discharges it SUCCINCTLY: it realizes the
// α-shared multi-column identity as a SINGLE committed LogUp on the concatenated
// witness. The concatenation's multiplicity vector IS the summed
// M_j = Σ_c mult_j(column c) — one α, one Ligero helper commit, TWO sum-checks
// certify EVERY column that shares the table, instead of one instance per column
// (the LIT_REVIEW §9 "all lookup families share one instance via α-RLC" win).
//
// Soundness is inherited verbatim from `logup::{prove,verify}_committed_lookup`:
// sum-check A ties Σ h to the verifier-computed public S over the summed M;
// sum-check B pins h(x)(α−w(x))=1 pointwise; the helper/witness openings are
// checked against binding Ligero commitments. A tampered summed multiplicity,
// an out-of-table value in ANY column, or a tampered helper opening are all
// rejected (the batched reject gates below), exactly as single-column.
//
// Constraint: Σ_c len_c must be a power of two (the sum-check arity). Model-wide
// batching groups equally-shaped reveal sites, so this is met in practice; the
// design's general per-length case is the RLC-over-per-column-A/B variant, a
// later refinement of this concatenated form.
// ---------------------------------------------------------------------------

/// Prove the BATCHED membership `{⋃_c columns[c]} ⊆ table` as one succinct
/// committed LogUp. `Σ_c columns[c].len()` must be a power of two. The returned
/// proof's `multiplicities` are the summed M (== [`merged_multiplicities`]).
/// `None` if any value in any column is out of table.
pub fn prove_committed_batch_lookup(
    columns: &[&[B]],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    let concat: Vec<B> = columns.iter().flat_map(|c| c.iter().copied()).collect();
    assert!(
        concat.len().is_power_of_two(),
        "batched witness length (Σ column lengths) must be a power of two"
    );
    prove_committed_batch_lookup_concat(&concat, table, transcript)
}

/// Batched committed lookup over an ALREADY-concatenated witness (the flat
/// `Σ_c len_c`-length column). `total_len` must be a power of two.
pub fn prove_committed_batch_lookup_concat(
    concat: &[B],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    prove_committed_lookup(concat, table, transcript)
}

/// Verify a [`prove_committed_batch_lookup`] proof. `total_len_log2` is log2 of
/// the concatenated length `Σ_c columns[c].len()`.
pub fn verify_committed_batch_lookup(
    table: &[B],
    total_len_log2: usize,
    transcript: &mut Transcript,
    proof: &CommittedLookupProof,
) -> bool {
    verify_committed_lookup(table, total_len_log2, transcript, proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::{rand::Rng, test_rng};

    /// The signed range table [−2^(bits−1), 2^(bits−1)) embedded into the field —
    /// the shape a residual/output range-check lookup uses.
    fn signed_range_table(bits: u32) -> Vec<B> {
        let half = 1i64 << (bits - 1);
        (-half..half)
            .map(|v| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) })
            .collect()
    }

    fn random_column(len: usize, table: &[B], rng: &mut impl Rng) -> Vec<B> {
        (0..len).map(|_| table[rng.gen_range(0..table.len())]).collect()
    }

    /// A random-but-fixed α standing in for the transcript challenge (the identity
    /// is what a real α certifies; drawing it here keeps the PoC self-contained).
    fn sample_alpha() -> E {
        crate::test_ext::ext(B::from(0x9e37_79b9_7f4a_7c15u64), B::from(0x1234_5678_9abc_def0u64))
    }

    #[test]
    fn merged_identity_holds_for_in_table_columns() {
        let mut rng = test_rng();
        let table = signed_range_table(5); // 32 entries
        // Several columns of DIFFERENT lengths all sharing the one table — the
        // model-wide picture (many reveal sites, one instance).
        let c0 = random_column(64, &table, &mut rng);
        let c1 = random_column(16, &table, &mut rng);
        let c2 = random_column(100, &table, &mut rng);
        let columns: Vec<&[B]> = vec![&c0, &c1, &c2];

        let m = merged_multiplicities(&columns, &table).expect("all values in table");
        // Total multiplicity accounts for every entry across every column.
        assert_eq!(m.iter().sum::<u64>(), (64 + 16 + 100) as u64);

        let alpha = sample_alpha();
        assert!(check_merged_identity(&columns, &table, &m, alpha), "honest merged identity must hold");
    }

    #[test]
    fn merged_identity_rejects_tampered_multiplicity() {
        let mut rng = test_rng();
        let table = signed_range_table(5);
        let c0 = random_column(48, &table, &mut rng);
        let c1 = random_column(48, &table, &mut rng);
        let columns: Vec<&[B]> = vec![&c0, &c1];

        let mut m = merged_multiplicities(&columns, &table).expect("in table");
        // Move one count between buckets: the RHS rational function changes its
        // residues, so it can no longer equal the (unchanged) LHS.
        let src = m.iter().position(|&x| x > 0).unwrap();
        m[src] -= 1;
        m[(src + 1) % table.len()] += 1;

        let alpha = sample_alpha();
        assert!(!check_merged_identity(&columns, &table, &m, alpha), "tampered multiplicity must break the identity");
    }

    #[test]
    fn merged_identity_rejects_out_of_table_value() {
        let mut rng = test_rng();
        let table = signed_range_table(5);
        let mut c0 = random_column(32, &table, &mut rng);
        c0[0] = B::from(1_000_000u64); // far outside the table
        let columns: Vec<&[B]> = vec![&c0];

        // The honest prover cannot even build multiplicities for it.
        assert!(merged_multiplicities(&columns, &table).is_none());

        // And if a cheater fabricates multiplicities for a DIFFERENT (in-table)
        // multiset, the LHS over the real (out-of-table) column will not match.
        let decoy: Vec<B> = random_column(32, &table, &mut rng);
        let m = merged_multiplicities(&[decoy.as_slice()], &table).expect("decoy in table");
        let alpha = sample_alpha();
        assert!(!check_merged_identity(&columns, &table, &m, alpha), "out-of-table column cannot match a fabricated RHS");
    }

    #[test]
    fn single_column_matches_the_logup_core_convention() {
        // Sanity: the batched identity with ONE column is the same relation the
        // built single-column `logup::prove_lookup` proves succinctly.
        let mut rng = test_rng();
        let table = signed_range_table(4);
        let w = random_column(128, &table, &mut rng);
        let columns: Vec<&[B]> = vec![&w];
        let m = merged_multiplicities(&columns, &table).unwrap();
        let alpha = sample_alpha();
        assert!(check_merged_identity(&columns, &table, &m, alpha));
    }

    // --- Increment 2: batched committed lookup (succinct discharge) ---

    #[test]
    fn batch_committed_lookup_verifies_and_summed_multiplicities_match() {
        let mut rng = test_rng();
        let table = signed_range_table(5); // 32 entries
        // Columns of DIFFERENT lengths whose TOTAL is a power of two (256): the
        // model-wide picture — many reveal sites, one committed instance.
        let c0 = random_column(64, &table, &mut rng);
        let c1 = random_column(64, &table, &mut rng);
        let c2 = random_column(128, &table, &mut rng);
        let columns: Vec<&[B]> = vec![&c0, &c1, &c2];
        let total_log2 = (64 + 64 + 128usize).trailing_zeros() as usize;

        let mut pt = Transcript::new(b"logup-batch");
        let proof = prove_committed_batch_lookup(&columns, &table, &mut pt).expect("prove");

        // The proof's multiplicities ARE the summed M (Increment-1 reference).
        let summed = merged_multiplicities(&columns, &table).expect("in table");
        assert_eq!(proof.multiplicities, summed, "committed batched M must equal Σ_c mult_c");

        let mut vt = Transcript::new(b"logup-batch");
        assert!(
            verify_committed_batch_lookup(&table, total_log2, &mut vt, &proof),
            "honest batched committed lookup must verify"
        );
    }

    #[test]
    fn batch_committed_lookup_rejects_tampered_multiplicity() {
        let mut rng = test_rng();
        let table = signed_range_table(5);
        let c0 = random_column(96, &table, &mut rng);
        let c1 = random_column(160, &table, &mut rng); // total 256
        let columns: Vec<&[B]> = vec![&c0, &c1];
        let total_log2 = 8;

        let mut pt = Transcript::new(b"logup-batch");
        let mut proof = prove_committed_batch_lookup(&columns, &table, &mut pt).expect("prove");
        // Move one summed count between buckets: RHS S changes → sum-check A rejects.
        let src = proof.multiplicities.iter().position(|&x| x > 0).unwrap();
        let tlen = proof.multiplicities.len();
        proof.multiplicities[src] -= 1;
        proof.multiplicities[(src + 1) % tlen] += 1;

        let mut vt = Transcript::new(b"logup-batch");
        assert!(
            !verify_committed_batch_lookup(&table, total_log2, &mut vt, &proof),
            "tampered summed multiplicity must reject"
        );
    }

    #[test]
    fn batch_committed_lookup_rejects_out_of_table_value() {
        let mut rng = test_rng();
        let table = signed_range_table(5);
        let mut c0 = random_column(128, &table, &mut rng);
        c0[3] = B::from(1_000_000u64); // out of table in ONE column
        let c1 = random_column(128, &table, &mut rng);
        let columns: Vec<&[B]> = vec![&c0, &c1];
        // Honest prover cannot even build the batched argument.
        assert!(prove_committed_batch_lookup(&columns, &table, &mut Transcript::new(b"logup-batch")).is_none());
    }

    #[test]
    fn batch_committed_lookup_rejects_tampered_helper_opening() {
        let mut rng = test_rng();
        let table = signed_range_table(5);
        let c0 = random_column(128, &table, &mut rng);
        let c1 = random_column(128, &table, &mut rng);
        let columns: Vec<&[B]> = vec![&c0, &c1];
        let total_log2 = 8;

        let mut pt = Transcript::new(b"logup-batch");
        let mut proof = prove_committed_batch_lookup(&columns, &table, &mut pt).expect("prove");
        // Corrupt a committed helper opening: sum-check B's product no longer
        // matches the (binding) Ligero opening.
        proof.h0_b += E::one();

        let mut vt = Transcript::new(b"logup-batch");
        assert!(
            !verify_committed_batch_lookup(&table, total_log2, &mut vt, &proof),
            "tampered helper opening must reject"
        );
    }
}
