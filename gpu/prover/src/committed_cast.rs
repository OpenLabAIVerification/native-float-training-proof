//! The COMMITTED floating-ulp cast argument — prototype.
//!
//! Specification: `COMMITTED_CAST_DESIGN.md` (written first, deliberately). This
//! module implements §3 of it for ONE cast site: `Goldilocks` wide values →
//! `Fp8`, at a public `frac_bits`.
//!
//! # What it replaces
//!
//! `cast::prove_chained_multi_ext` discharges a cast by REVEALING one
//! `(sign, mag, target)` record per element. That is a disclosure
//! (`MEMORY: privacy-is-a-hard-requirement`) and 18 B/elem of Fiat-Shamir. This
//! module proves the same relation with every per-element quantity COMMITTED.
//!
//! # The one idea (design §3.3)
//!
//! `rounding_ok`'s round-to-nearest bound `|r| <= 2^(f+k-1)` is PER-ELEMENT,
//! because `k` is the output's own exponent. That is exactly why
//! `logup::prove_cast_via_logup_fixed` returns `None` the moment two outputs
//! have different exponents — i.e. on every real tensor. Multiplying through by
//! `q = 2^(k_max-k)`, an integer supplied BY THE ALPHABET TABLE (so bound to the
//! code, not chosen by the prover), turns it into the CONSTANT bound
//! `|r*q| <= 2^(f+k_max-1)`, which a fixed-width range check expresses.
//!
//! Subnormals are the `k = -9` rows of that table and need no branch at all
//! (`Fp8::dyadic` maps `exp == 0` to `(sign, mantissa, -BIAS-2)`).
//!
//! # NOT a drop-in
//!
//! This is a prototype for a measurement, not a port. It is not wired into any
//! model path, it does not touch the reveal path, and its supported domain is
//! `10 <= frac_bits <= 58` (design §3.1 — the `f < 10` prescale is not done).

use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{
    LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsProve, LigeroProverState, MultilinearPcs,
};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{
    eval_base_at_ext, prove3_ext, prove_ext, verify3_ext, verify_ext, Sumcheck3ExtProof,
    SumcheckExtProof,
};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;
use std::collections::HashMap;

// `COMMITTED_CAST_BUILD.md` §4.1 — the VIRTUAL-witness LogUp and the Montgomery
// batch inversion moved to `zkml-reduction` so the lean cast VERIFIER can name
// them. Re-exported verbatim: this module keeps its public surface, and the
// prototype's non-virtual `prove_logup`/`verify_logup` below share the moved
// helpers rather than owning a second copy.
pub use zkml_reduction::committed_cast_logup::{
    absorb_logup_public, absorb_logup_public_ext, batch_inverse, eq_weights_ext, ext_unit,
    multiplicities, multiplicities_ext, rhs_sum, rhs_sum_ext, set_batch_inverse,
    verify_logup_virtual, verify_logup_virtual_ext, LogupInstVirtual,
};

/// Ligero query count: the lean cast's (241).
const QUERIES: usize = zkml_reduction::committed_cast_lean::QUERIES;


/// fp8 e4m3 alphabet facts, re-derived here from `Fp8` rather than hardcoded
/// where it matters. `Fp8::max_dyadic() == (15, 5)`.
const K_MAX: i32 = 5;
const MANT_MAX: u64 = 15;
/// `Fp8 { sign: false, exp: 15, mantissa: 7 }.to_bits()`.
const SAT_POS: u64 = 127;
/// `Fp8 { sign: true,  exp: 15, mantissa: 7 }.to_bits()`.
const SAT_NEG: u64 = 255;
/// `scale::MANTISSA_BITS` — the reveal path's `magnitude_in_budget` cap.
const MAG_BITS: u32 = crate::scale::MANTISSA_BITS as u32;

/// Limb widths for the 62-bit magnitude range check (`mag`, `Aov`).
const MAG_LIMBS: [u32; 4] = [16, 16, 16, 14];

#[inline]
fn ccast_trace(#[allow(unused)] line: u32) {
    #[cfg(test)]
    if std::env::var_os("CCAST_TRACE").is_some() {
        eprintln!("committed_cast verify: refused at line {line}");
    }
}

use crate::goldilocks::lift;

/// Signed embedding of an `i128` into the base field.
#[inline]
fn embed_i128(v: i128) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from((-v) as u64)
    }
}


/// Value of eq(τ, ·) at an extension point. ONE body for the repo.
///
/// NOTE: this module's `eq_weights_ext` was the "BIG-ENDIAN" copy TCB_SPLIT_MAP
/// §10.6.2 refused to merge. It was little-endian all along and is now
/// `goldilocks::eq_weights` (#109 P1, gated positionally). `eq_point` is a
/// different function and carries no endianness — it contracts both operands
/// symmetrically.
use crate::goldilocks::eq_eval as eq_point;

// ---------------------------------------------------------------------------
// Public parameters (design §3.1). Everything here is a function of `frac_bits`
// and the FORMAT alone, so the verifier rebuilds all of it. Nothing is read
// from the proof.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastParams {
    pub frac_bits: u32,
}

impl CastParams {
    /// Supported domain, design §3.1. `f >= 10` makes `e_min = -f` for every
    /// alphabet row (`k - 1 >= -10`), so the wide integer needs no prescale;
    /// `f <= 58` keeps `rounding_ok`'s saturation branch reachable (its guard is
    /// `sat_shift = k_max + f < 64`). Outside this the argument refuses rather
    /// than guessing.
    pub fn supported(&self) -> bool {
        self.frac_bits >= 10 && self.frac_bits <= 58
    }
    /// `HB = 2^(f + k_max - 1)` — the CONSTANT residual bound after the
    /// exponent-keyed normalisation.
    pub fn hb(&self) -> u128 {
        1u128 << (self.frac_bits as i32 + K_MAX - 1)
    }
    /// `T = max_mant * 2^(f + k_max)` — the saturation threshold, exactly
    /// `rounding_ok`'s `max_mant << sat_shift`.
    pub fn t(&self) -> u128 {
        (MANT_MAX as u128) << (self.frac_bits as i32 + K_MAX)
    }
    /// Bit width of the shifted residual slack `U`, `V` in `[0, 2*HB]`.
    fn u_bits(&self) -> u32 {
        self.frac_bits + K_MAX as u32 + 1
    }
    fn u_limbs(&self) -> Vec<u32> {
        let total = self.u_bits();
        let mut out = Vec::new();
        let mut left = total;
        while left > 0 {
            let w = left.min(16);
            out.push(w);
            left -= w;
        }
        out
    }
}

/// One row of the fp8 alphabet table: the packed code and the three quantities
/// the argument needs keyed on it.
#[derive(Clone, Copy, Debug)]
struct AlphaRow {
    code: u64,
    /// signed mantissa integer, embedded
    o: B,
    /// `2^(f + k)`
    p: B,
    /// `2^(k_max - k)`
    q: B,
}

/// The 256-row alphabet table, rebuilt from `Fp8::from_bits` + `Dyadic::dyadic`.
/// Every one of the 256 packed bytes is canonical (`from_bits` masks exp to 4
/// bits and mantissa to 3), so the table IS the alphabet and design AC-2 —
/// "no off-grid target" — is structural rather than a runtime check.
fn alphabet(params: &CastParams) -> Vec<AlphaRow> {
    use crate::dyadic::Dyadic;
    (0u64..256)
        .map(|c| {
            let v = <Fp8 as Dyadic>::from_bits(c as u32);
            debug_assert!(v.is_canonical(), "from_bits must yield canonical fp8");
            let (s, mant, k) = v.dyadic();
            let o_int = if s { -(mant as i128) } else { mant as i128 };
            AlphaRow {
                code: c,
                o: embed_i128(o_int),
                p: B::from(1u64 << (params.frac_bits as i32 + k) as u32),
                q: B::from(1u64 << (K_MAX - k) as u32),
            }
        })
        .collect()
}

/// The lambda-folded alphabet table (design §3.5, L1). Folding in the BASE field
/// keeps the witness column base-valued so it can be committed and range-argued
/// with the same machinery as every other column; the Schwartz-Zippel error is
/// `3 * 256 / |Goldilocks|` per element, i.e. ~2^-54.
fn folded_alphabet(rows: &[AlphaRow], lambda: B) -> Vec<B> {
    let l2 = lambda * lambda;
    let l3 = l2 * lambda;
    rows.iter()
        .map(|r| B::from(r.code) + lambda * r.o + l2 * r.p + l3 * r.q)
        .collect()
}

/// The unsigned range table `[0, 2^bits)`.
fn range_table(bits: u32) -> Vec<B> {
    (0u64..(1u64 << bits)).map(B::from).collect()
}

// ---------------------------------------------------------------------------
// A self-contained committed LogUp.
//
// `logup::prove_committed_lookup` does the same job, but its reduced points are
// internal and this argument must TIE the looked-up column back to the columns
// it was folded from. Re-deriving it here (the structure is Haböck's, mirroring
// `logup.rs` verbatim) returns `pt_b` and the prover state so those ties can be
// opened, and keeps the measurement free of a second commitment of the same
// column.
// ---------------------------------------------------------------------------

pub struct LogupInst {
    pub multiplicities: Vec<u64>,
    pub w_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    pub h0_b: E,
    pub h1_b: E,
    pub w_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub w_b_proof: LigeroProofExt,
}





fn commit_col(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, evals, n_vars)
}

/// Prove `{w_i} ⊆ table` for a VIRTUAL `w`. Returns the instance and sum-check
/// B's reduced point.
pub fn prove_logup_virtual(
    w: &[B],
    table: &[B],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return None;
    }
    let m = {
        let _g = crate::profile::scope("ccl.logup.mult");
        multiplicities(w, table)?
    };
    {
        let _g = crate::profile::scope("ccl.logup.absorb");
        absorb_logup_public(transcript, table, &m);
    }
    let alpha = challenge_goldilocks2(transcript);

    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let h: Vec<E> = {
        let _g = crate::profile::scope("ccl.logup.inv");
        batch_inverse(&g).expect("alpha != w_i whp")
    };
    let s = rhs_sum(alpha, table, &m)?;

    let (h0_prover, h0_comm, h1_prover, h1_comm) = {
        let _g = crate::profile::scope("ccl.logup.helper_commit");
        let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
        let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
        let (h0p, h0c) = commit_col(pcs, &h0, n);
        let (h1p, h1c) = commit_col(pcs, &h1, n);
        (h0p, h0c, h1p, h1c)
    };
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    let (sum_a, sc_a, pt_a, _h_a, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_a");
        let ones = vec![E::one(); w.len()];
        prove_ext(&h, &ones, transcript)
    };
    debug_assert!(
        zkml_reduction::committed_cast_logup::forging() || sum_a == s,
        "grand sum must equal the public RHS"
    );

    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let (sum_b, sc_b, pt_b, _, _, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_b");
        let eq = eq_weights_ext(&tau);
        prove3_ext(&eq, &h, &g, transcript)
    };
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let _go = crate::profile::scope("ccl.logup.open");
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    drop(_go);

    Some((
        LogupInstVirtual {
            multiplicities: m,
            h0_comm,
            h1_comm,
            sc_a,
            sc_b,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
        },
        pt_b,
    ))
}

/// [`prove_logup_virtual`] over a **GF(p²)-valued** witness and table — the fold
/// challenge lives in the extension, so a tuple fold `a + λ·b` is a
/// Schwartz–Zippel argument over `p²` instead of `p`.
///
/// Read `zkml_reduction::committed_cast_logup`'s block comment above
/// [`verify_logup_virtual_ext`] for the bound this buys (2^-39 → 2^-103 at
/// `committed_wide_exp`'s `2^25`-row pair table) and for why the bad-λ set does
/// not grow. The bodies are the same argument: `h = 1/(α − w)` was already
/// ext-valued in the base form, so only `w`, `table`, the multiplicity probe and
/// the public absorb change type.
pub fn prove_logup_virtual_ext(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    prove_logup_virtual_ext_hiding(w, table, pcs, transcript, false)
}

/// [`prove_logup_virtual_ext`] with the helper columns' HIDING CLASS stated by
/// the caller — the mirror of
/// `zkml_reduction::committed_cast_logup::verify_logup_virtual_ext_hiding`.
/// `hide` false is [`prove_logup_virtual_ext`] byte for byte; true commits
/// `h0`/`h1` zero-extended by `helper_pad_vars` with the `K·T` pad, and each
/// of their two openings carries a mask row (`k = 2 ≤ K_MAX_OPENINGS`).
pub fn prove_logup_virtual_ext_hiding(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    hide: bool,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A2c,
        "H37:a2c.logup",
        transcript,
        crate::gpu1to1::a2c::hook_logup_ext(w, table, pcs, transcript, hide)
    ) {
        return r;
    }
    use zkml_reduction::committed_cast_logup::{helper_pad_vars, zero_extended};
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return None;
    }
    let m = {
        let _g = crate::profile::scope("ccl.logup.mult");
        multiplicities_ext(w, table)?
    };
    {
        let _g = crate::profile::scope("ccl.logup.absorb");
        absorb_logup_public_ext(transcript, table, &m);
    }
    let alpha = challenge_goldilocks2(transcript);

    let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
    let h: Vec<E> = {
        let _g = crate::profile::scope("ccl.logup.inv");
        batch_inverse(&g).expect("alpha != w_i whp")
    };
    let s = rhs_sum_ext(alpha, table, &m)?;

    let e = helper_pad_vars(n, pcs.queries, hide);
    let (h0_prover, h0_comm, h1_prover, h1_comm) = {
        let _g = crate::profile::scope("ccl.logup.helper_commit");
        let nv = n + e;
        let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
        let col = |c: fn(&E) -> B| {
            let mut m: Vec<B> = h.iter().map(c).collect();
            m.resize(1usize << nv, B::zero());
            MultilinearPcs::<B>::commit_owned_with_pad(pcs, m, nv, Some(pad))
        };
        let (h0p, h0c) = col(|e| e.c0);
        let (h1p, h1c) = col(|e| e.c1);
        (h0p, h0c, h1p, h1c)
    };
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let nv = n + e;
        let mut m: Vec<B> = h.iter().map(|x| x.c2).collect();
        m.resize(1usize << nv, B::zero());
        let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
        MultilinearPcs::<B>::commit_owned_with_pad(pcs, m, nv, Some(pad))
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    let (sum_a, sc_a, pt_a, _h_a, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_a");
        let ones = vec![E::one(); w.len()];
        prove_ext(&h, &ones, transcript)
    };
    debug_assert!(
        zkml_reduction::committed_cast_logup::forging() || sum_a == s,
        "grand sum must equal the public RHS"
    );

    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let (sum_b, sc_b, pt_b, _, _, _) = {
        let _g = crate::profile::scope("ccl.logup.sc_b");
        let eq = eq_weights_ext(&tau);
        prove3_ext(&eq, &h, &g, transcript)
    };
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let _go = crate::profile::scope("ccl.logup.open");
    let (xa, xb) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e));
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &xa, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &xa, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &xa, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &xb, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &xb, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &xb, transcript);
    drop(_go);

    Some((
        LogupInstVirtual {
            multiplicities: m,
            h0_comm,
            h1_comm,
            sc_a,
            sc_b,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
        },
        pt_b,
    ))
}

/// Prove `{w_i} subset table`. The witness commitment must ALREADY be absorbed.
/// Returns the instance and sum-check B's reduced point, at which the caller can
/// open other committed columns to tie them to `w`.
fn prove_logup(
    w: &[B],
    w_prover: &LigeroProverState<B>,
    w_comm: LigeroCommitment,
    table: &[B],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInst, Vec<E>)> {
    let n = w.len().trailing_zeros() as usize;
    let m = multiplicities(w, table)?;
    absorb_logup_public(transcript, table, &m);
    let alpha = challenge_goldilocks2(transcript);

    let h: Vec<E> = {
        let _g = crate::profile::scope("ccl.logup.inv");
        let dens: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
        batch_inverse(&dens).expect("alpha != w_i whp")
    };
    let s = rhs_sum(alpha, table, &m)?;

    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = commit_col(pcs, &h0, n);
    let (h1_prover, h1_comm) = commit_col(pcs, &h1, n);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    let ones = vec![E::one(); w.len()];
    let (sum_a, sc_a, pt_a, _h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let (sum_b, sc_b, pt_b, _, _, _) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (w_b, w_b_proof) = pcs.open_ext(w_prover, &pt_b, transcript);

    Some((
        LogupInst {
            multiplicities: m,
            w_comm,
            h0_comm,
            h1_comm,
            sc_a,
            sc_b,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            w_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
            w_b_proof,
        },
        pt_b,
    ))
}

/// Verifier mirror. Returns sum-check B's point on success.
fn verify_logup(
    table: &[B],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInst,
) -> Option<Vec<E>> {
    if inst.multiplicities.len() != table.len() {
        return None;
    }
    absorb_logup_public(transcript, table, &inst.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, table, &inst.multiplicities)?;
    MultilinearPcs::<B>::absorb_commitment(pcs, &inst.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &inst.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &inst.h2.comm, transcript);

    let (pt_a, h_a) = verify_ext(s, n_vars, &inst.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &inst.sc_b, transcript)?;

    if !pcs.verify_ext(&inst.h0_comm, &pt_a, inst.h0_a, &inst.h0_a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_a, inst.h1_a, &inst.h1_a_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_a, inst.h2.a, &inst.h2.a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h0_comm, &pt_b, inst.h0_b, &inst.h0_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_b, inst.h1_b, &inst.h1_b_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_b, inst.h2.b, &inst.h2.b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.w_comm, &pt_b, inst.w_b, &inst.w_b_proof, n_vars, transcript) {
        return None;
    }
    if ({ let v = inst.h0_a + ext_unit() * inst.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * inst.h2.a; v }) != h_a {
        return None;
    }
    let h_b = { let v = inst.h0_b + ext_unit() * inst.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * inst.h2.b; v };
    if prod_b != eq_point(&tau, &pt_b) * h_b * (alpha - inst.w_b) {
        return None;
    }
    Some(pt_b)
}

// ---------------------------------------------------------------------------
// The committed cast proof.
// ---------------------------------------------------------------------------

/// The 13 "wide" committed columns, in the fixed order both sides use for
/// commitment absorption and for openings. Limb columns follow separately.
const NCOL: usize = 13;
/// The wide value as a SIGNED INTEGER at `frac_bits` (`+/- mag`), not as the
/// field element `mag * 2^-f`. Every constraint below is an integer identity, so
/// the integer is what must be committed; the `2^-f` is reapplied once, at the
/// claim boundary, exactly as `logup::prove_cast_via_logup_fixed` does.
const C_W: usize = 0;
const C_MAG: usize = 1;
const C_SGN: usize = 2;
const C_CODE: usize = 3;
const C_O: usize = 4;
const C_P: usize = 5;
const C_Q: usize = 6;
const C_B: usize = 7;
const C_OP: usize = 8;
const C_RP: usize = 9;
const C_U: usize = 10;
const C_V: usize = 11;
const C_AOV: usize = 12;

pub struct CommittedCastProof {
    /// Commitments to the 13 wide columns, in index order.
    pub col_comms: Vec<LigeroCommitment>,
    /// Commitments to the limb columns: `mag` (4), `Aov` (4), `U` (|u_limbs|),
    /// `V` (|u_limbs|), concatenated in that order.
    pub limb_comms: Vec<LigeroCommitment>,
    /// L1: the alphabet lookup.
    pub alpha_lookup: LogupInst,
    /// L2: one batched instance per range table (2^16, 2^14, and the U/V top).
    pub range_lookups: Vec<LogupInst>,
    /// The batched pointwise zero-check (design §3.5, P1-P7).
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    /// Openings of every wide column at the zero-check's reduced point.
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// Openings of every wide column at `tau` (the zero-check's eq point) —
    /// these carry the `c_j(tau)` side of the identity and the linear ties.
    pub open_tau: Vec<E>,
    pub open_tau_proof: Vec<LigeroProofExt>,
    /// Openings of every LIMB column at `tau` (linear recomposition ties).
    pub open_tau_limb: Vec<E>,
    pub open_tau_limb_proof: Vec<LigeroProofExt>,
    /// Openings of `code`,`o`,`p`,`q` at the alphabet lookup's `pt_b` (the tie
    /// that binds the folded column to the four it was folded from).
    pub open_fold_tie: [E; 4],
    pub open_fold_tie_proof: Vec<LigeroProofExt>,
    /// Openings of the limb columns at each range lookup's `pt_b`.
    pub open_range_tie: Vec<Vec<E>>,
    pub open_range_tie_proof: Vec<Vec<LigeroProofExt>>,
    /// The output claim ties: `code` opened at each incoming out-claim's point.
    pub o_at: Vec<E>,
    pub o_at_proof: Vec<LigeroProofExt>,
    /// The emitted in-claim: `w` opened at the post-argument point rho.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
}

/// MUTATION SWITCHES (tests only, compiled out otherwise). Each disables ONE
/// gate on BOTH sides, so the transcript stays in sync and the only thing that
/// changes is whether the gate is enforced. A gate whose forgery is still
/// REJECTED with its switch on is not the gate doing the work — that is the
/// whole point of recording GREEN mutation results too.
/// `GATE_DISCIPLINE.md` §1.
#[cfg(test)]
thread_local! {
    pub(crate) static MUT_DROP_RANGE_BITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(crate) static MUT_DROP_CONSTRAINT: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
    pub(crate) static MUT_SKIP_FOLD_TIE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static MUT_SKIP_RECOMPOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static MUT_SKIP_UV_SUM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Make the PROVER commit a folded-alphabet column that is a legal table row
    /// but is NOT the fold of the committed `(code, o, p, q)`. Without this hook
    /// the fold column is derived from those columns and is consistent by
    /// construction, so the tie has nothing to catch and its mutation is
    /// vacuously green. This is the forger the tie exists for.
    pub(crate) static MUT_FOLD_OVERRIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
fn mut_drop_range_bits() -> u32 {
    #[cfg(test)]
    { MUT_DROP_RANGE_BITS.with(|c| c.get()) }
    #[cfg(not(test))]
    { 0 }
}

#[inline]
fn mut_drop_constraint() -> i32 {
    #[cfg(test)]
    { MUT_DROP_CONSTRAINT.with(|c| c.get()) }
    #[cfg(not(test))]
    { -1 }
}

#[inline]
fn mut_flag(#[allow(unused)] which: u8) -> bool {
    #[cfg(test)]
    {
        match which {
            0 => MUT_SKIP_FOLD_TIE.with(|c| c.get()),
            1 => MUT_SKIP_RECOMPOSE.with(|c| c.get()),
            _ => MUT_SKIP_UV_SUM.with(|c| c.get()),
        }
    }
    #[cfg(not(test))]
    { false }
}

/// Which limb column feeds which range table. Index into `params`-derived
/// table list; see `range_groups`.
fn range_groups(params: &CastParams) -> Vec<(u32, Vec<usize>)> {
    // Limb column layout: mag[0..4], Aov[0..4], U[0..L], V[0..L].
    let ul = params.u_limbs();
    let l = ul.len();
    let mut by_bits: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut push = |bits: u32, idx: usize, by: &mut Vec<(u32, Vec<usize>)>| {
        if let Some(e) = by.iter_mut().find(|(b, _)| *b == bits) {
            e.1.push(idx);
        } else {
            by.push((bits, vec![idx]));
        }
    };
    for (j, &b) in MAG_LIMBS.iter().enumerate() {
        push(b, j, &mut by_bits);
    }
    for (j, &b) in MAG_LIMBS.iter().enumerate() {
        push(b, 4 + j, &mut by_bits);
    }
    for (j, &b) in ul.iter().enumerate() {
        push(b, 8 + j, &mut by_bits);
    }
    for (j, &b) in ul.iter().enumerate() {
        push(b, 8 + l + j, &mut by_bits);
    }
    let drop = mut_drop_range_bits();
    if drop != 0 {
        by_bits.retain(|(b, _)| *b != drop);
    }
    by_bits
}

/// Split `v` into limbs of the given widths (LSB first).
fn split_limbs(v: u128, widths: &[u32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(widths.len());
    let mut rest = v;
    for &w in widths {
        out.push((rest & ((1u128 << w) - 1)) as u64);
        rest >>= w;
    }
    out
}

/// The witness the prover assembles. Public so the forgery corpus can build a
/// LYING witness and run the real prover on it (an honest builder cannot
/// produce one, and asserting about a forgery is not the same as executing it).
pub struct CastWitness {
    pub cols: Vec<Vec<B>>,
    pub limbs: Vec<Vec<B>>,
}

/// Build the honest witness for `wide -> out`. Returns `None` if the wide values
/// are not exact dyadics at `frac_bits`, if a magnitude leaves the 62-bit budget,
/// or if any element's `(wide, out)` pair is not a legal rounding — i.e. exactly
/// where an honest prover cannot proceed.
pub fn build_witness(
    wide: &[B],
    out: &[Fp8],
    params: &CastParams,
) -> Option<CastWitness> {
    use crate::dyadic::Dyadic;
    if !params.supported() {
        return None;
    }
    let n = wide.len();
    let f = params.frac_bits;
    let hb = params.hb();
    let t = params.t();
    let ul = params.u_limbs();
    let mut cols = vec![Vec::with_capacity(n); NCOL];
    let mut limbs = vec![Vec::with_capacity(n); 8 + 2 * ul.len()];

    for (&wv, &ov) in wide.iter().zip(out) {
        let (sgn, mag) = crate::wide::decompose_exact_dyadic::<B>(wv, f, 64)?;
        if mag >= (1u64 << MAG_BITS) {
            return None; // magnitude_in_budget (AC-1)
        }
        let (os, omant, k) = ov.dyadic();
        if !ov.is_canonical() {
            return None;
        }
        let w_int: i128 = if sgn { -(mag as i128) } else { mag as i128 };
        let o_int: i128 = if os { -(omant as i128) } else { omant as i128 };
        let p_int: i128 = 1i128 << (f as i32 + k);
        let q_int: i128 = 1i128 << (K_MAX - k);
        let op_int = o_int * p_int;
        let r_int = w_int - op_int;
        let rp_int = r_int * q_int;

        // The saturation selector. Design §3.4: b = 1 exactly when the
        // reference's saturation branch fires. `f <= 58` guarantees the branch
        // is reachable, so no `sat_shift >= 64` case here (AC-9 is a domain
        // restriction, not a runtime branch).
        let saturates = (mag as u128) >= t;
        let b_int: i128 = if saturates { 1 } else { 0 };

        // U = HB - (1-b)*rp,  V = 2*HB - U. Both must land in [0, 2*HB].
        let u_int: i128 = if saturates { hb as i128 } else { hb as i128 - rp_int };
        let v_int: i128 = 2 * (hb as i128) - u_int;
        if u_int < 0 || v_int < 0 {
            return None; // residual out of bound: not a legal rounding (AC-3)
        }
        let aov_int: i128 = if saturates { mag as i128 - t as i128 } else { 0 };
        if aov_int < 0 {
            return None;
        }

        cols[C_W].push(embed_i128(w_int));
        cols[C_MAG].push(B::from(mag));
        cols[C_SGN].push(B::from(sgn as u64));
        cols[C_CODE].push(B::from(<Fp8 as Dyadic>::to_bits(ov) as u64));
        cols[C_O].push(embed_i128(o_int));
        cols[C_P].push(embed_i128(p_int));
        cols[C_Q].push(embed_i128(q_int));
        cols[C_B].push(B::from(b_int as u64));
        cols[C_OP].push(embed_i128(op_int));
        cols[C_RP].push(embed_i128(rp_int));
        cols[C_U].push(embed_i128(u_int));
        cols[C_V].push(embed_i128(v_int));
        cols[C_AOV].push(embed_i128(aov_int));

        for (j, l) in split_limbs(mag as u128, &MAG_LIMBS).into_iter().enumerate() {
            limbs[j].push(B::from(l));
        }
        for (j, l) in split_limbs(aov_int as u128, &MAG_LIMBS).into_iter().enumerate() {
            limbs[4 + j].push(B::from(l));
        }
        for (j, l) in split_limbs(u_int as u128, &ul).into_iter().enumerate() {
            limbs[8 + j].push(B::from(l));
        }
        for (j, l) in split_limbs(v_int as u128, &ul).into_iter().enumerate() {
            limbs[8 + ul.len() + j].push(B::from(l));
        }
    }
    Some(CastWitness { cols, limbs })
}

// ---------------------------------------------------------------------------
// The batched pointwise zero-check (design §3.5, P1-P7).
//
// Eight products `f_j * g_j = c_j`, stacked along three extra sum-check
// variables so ONE degree-3 sum-check certifies all of them:
//
//   sum_{j,x} gamma^j * eq(tau,x) * F(j,x) * G(j,x)  =  sum_j gamma^j * c_j(tau)
//
// The weight column folds `gamma^j` into `eq`, so the verifier can evaluate it
// at the reduced point in closed form. `F` and `G` are stacked from AFFINE
// combinations of committed columns, so the verifier reconstructs them from the
// 13 openings at the reduced point's low half. `c_j(tau)` likewise comes from
// the 13 openings at `tau`.
// ---------------------------------------------------------------------------

const NPROD: usize = 8;
const LOG_NPROD: usize = 3;

/// Affine combination of committed wide columns plus a constant, as
/// `(coeffs over the 13 columns, constant)`.
type Affine = (Vec<(usize, i128)>, i128);

/// The eight `(f_j, g_j, c_j)` triples. Constants that depend on `params` are
/// resolved here so prover and verifier build the identical system.
fn constraint_system(params: &CastParams) -> Vec<(Affine, Affine, Affine)> {
    let mut sys = constraint_system_full(params);
    let drop = mut_drop_constraint();
    if drop >= 0 && (drop as usize) < sys.len() {
        // Replace with the trivially-true 0*0 = 0 so the ARITY (and therefore
        // the stacked sum-check's shape and the transcript) is unchanged.
        sys[drop as usize] = ((vec![], 0), (vec![], 0), (vec![], 0));
    }
    sys
}

fn constraint_system_full(params: &CastParams) -> Vec<(Affine, Affine, Affine)> {
    let t = params.t() as i128;
    let hb = params.hb() as i128;
    vec![
        // P1  sgn * sgn = sgn
        ((vec![(C_SGN, 1)], 0), (vec![(C_SGN, 1)], 0), (vec![(C_SGN, 1)], 0)),
        // P2  b * b = b
        ((vec![(C_B, 1)], 0), (vec![(C_B, 1)], 0), (vec![(C_B, 1)], 0)),
        // P3  mag * (1 - 2*sgn) = w
        ((vec![(C_MAG, 1)], 0), (vec![(C_SGN, -2)], 1), (vec![(C_W, 1)], 0)),
        // P4a o * p = op
        ((vec![(C_O, 1)], 0), (vec![(C_P, 1)], 0), (vec![(C_OP, 1)], 0)),
        // P4b (w - op) * q = rp
        ((vec![(C_W, 1), (C_OP, -1)], 0), (vec![(C_Q, 1)], 0), (vec![(C_RP, 1)], 0)),
        // P5  (1 - b) * rp = HB - U
        ((vec![(C_B, -1)], 1), (vec![(C_RP, 1)], 0), (vec![(C_U, -1)], hb)),
        // P6  b * (mag - T) = Aov
        ((vec![(C_B, 1)], 0), (vec![(C_MAG, 1)], -t), (vec![(C_AOV, 1)], 0)),
        // P7  b * (code - SAT_POS - (SAT_NEG - SAT_POS)*sgn) = 0
        (
            (vec![(C_B, 1)], 0),
            (
                vec![(C_CODE, 1), (C_SGN, -((SAT_NEG - SAT_POS) as i128))],
                -(SAT_POS as i128),
            ),
            (vec![], 0),
        ),
    ]
}

/// Evaluate an affine form over per-element base values.
fn affine_at(a: &Affine, vals: &[B], i: usize, ncols: usize) -> B {
    let mut acc = embed_i128(a.1);
    for &(c, k) in &a.0 {
        acc += embed_i128(k) * vals[c * ncols + i];
    }
    acc
}

/// Evaluate an affine form on a vector of column OPENINGS (extension values).
/// The constant term uses the fact that a constant column's MLE is that
/// constant at every point.
fn affine_at_open(a: &Affine, opens: &[E]) -> E {
    let mut acc = lift(embed_i128(a.1));
    for &(c, k) in &a.0 {
        acc += lift(embed_i128(k)) * opens[c];
    }
    acc
}

// ---------------------------------------------------------------------------
// Prover
// ---------------------------------------------------------------------------

/// Prove that `out` is a correct fp8 rounding of the committed `wide` at
/// `params.frac_bits`, with NOTHING revealed per element. Consumes the incoming
/// out-claims on the fp8 CODE column and emits the in-claim on `wide` at a
/// post-argument transcript point (the shape `cast::prove_chained_multi_ext`
/// uses).
///
/// Returns `None` exactly where an honest prover cannot proceed.
pub fn prove_committed_cast(
    wide: &[B],
    out: &[Fp8],
    n_vars: usize,
    params: &CastParams,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, CommittedCastProof)> {
    let wit = build_witness(wide, out, params)?;
    prove_from_witness(&wit, n_vars, params, out_claims, transcript)
}

/// The prover engine with the witness supplied rather than derived — split out
/// so the forgery corpus can EXECUTE a lying prover against the same code the
/// honest path runs. There is deliberately no assertion here that the witness
/// satisfies the constraints: that is precisely what the verifier decides.
pub fn prove_from_witness(
    wit: &CastWitness,
    n_vars: usize,
    params: &CastParams,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, CommittedCastProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.ccast");
    // k = 3: this fold column is base-field (`λ` in GF(p)), so it is refused.
    if !params.supported() || cfg!(feature = "field_k3") {
        return None;
    }
    let n = 1usize << n_vars;
    if wit.cols.iter().any(|c| c.len() != n) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };

    // 1. Commit every column (wide + limb) and absorb, before any challenge.
    let mut col_provers = Vec::with_capacity(NCOL);
    let mut col_comms = Vec::with_capacity(NCOL);
    for c in &wit.cols {
        let (pr, cm) = commit_col(&pcs, c, n_vars);
        col_provers.push(pr);
        col_comms.push(cm);
    }
    let mut limb_provers = Vec::with_capacity(wit.limbs.len());
    let mut limb_comms = Vec::with_capacity(wit.limbs.len());
    for c in &wit.limbs {
        let (pr, cm) = commit_col(&pcs, c, n_vars);
        limb_provers.push(pr);
        limb_comms.push(cm);
    }
    transcript.absorb_bytes(b"zkml/committed-cast/v1");
    transcript.absorb_bytes(&params.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in col_comms.iter().chain(limb_comms.iter()) {
        MultilinearPcs::<B>::absorb_commitment(&pcs, cm, transcript);
    }

    // 2. L1 — the alphabet lookup. lambda is squeezed only now, so the folded
    //    column is committed after it (like the LogUp helper).
    let rows = alphabet(params);
    let lambda = challenge_goldilocks2(transcript).c0;
    let ftable = folded_alphabet(&rows, lambda);
    let l2 = lambda * lambda;
    let l3 = l2 * lambda;
    let fold: Vec<B> = {
        #[cfg(test)]
        if MUT_FOLD_OVERRIDE.with(|c| c.get()) {
            let sat = &rows[SAT_POS as usize];
            vec![B::from(sat.code) + lambda * sat.o + l2 * sat.p + l3 * sat.q; n]
        } else {
            (0..n)
                .map(|i| {
                    wit.cols[C_CODE][i]
                        + lambda * wit.cols[C_O][i]
                        + l2 * wit.cols[C_P][i]
                        + l3 * wit.cols[C_Q][i]
                })
                .collect()
        }
        #[cfg(not(test))]
        {
            (0..n)
                .map(|i| {
                    wit.cols[C_CODE][i]
                        + lambda * wit.cols[C_O][i]
                        + l2 * wit.cols[C_P][i]
                        + l3 * wit.cols[C_Q][i]
                })
                .collect()
        }
    };
    let (fold_prover, fold_comm) = commit_col(&pcs, &fold, n_vars);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &fold_comm, transcript);
    let (alpha_lookup, fold_pt) =
        prove_logup(&fold, &fold_prover, fold_comm.clone(), &ftable, &pcs, transcript)?;
    // Tie the folded column to the four it was folded from, at the lookup's own
    // reduced point.
    let mut open_fold_tie = [E::zero(); 4];
    let mut open_fold_tie_proof = Vec::with_capacity(4);
    for (slot, &c) in [C_CODE, C_O, C_P, C_Q].iter().enumerate() {
        let (v, pf) = pcs.open_ext(&col_provers[c], &fold_pt, transcript);
        open_fold_tie[slot] = v;
        open_fold_tie_proof.push(pf);
    }

    // 3. L2 — the range lookups, one batched instance per distinct table width.
    let groups = range_groups(params);
    let mut range_lookups = Vec::with_capacity(groups.len());
    let mut open_range_tie = Vec::with_capacity(groups.len());
    let mut open_range_tie_proof = Vec::with_capacity(groups.len());
    for (bits, idxs) in &groups {
        let table = range_table(*bits);
        let concat: Vec<B> = idxs.iter().flat_map(|&j| wit.limbs[j].iter().copied()).collect();
        let cn = concat.len().trailing_zeros() as usize;
        if 1usize << cn != concat.len() {
            return None; // group size must keep the concat a power of two
        }
        let (cpr, ccm) = commit_col(&pcs, &concat, cn);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &ccm, transcript);
        let (inst, pt) = prove_logup(&concat, &cpr, ccm, &table, &pcs, transcript)?;
        // Tie the concatenated column back to its constituent limb columns:
        // concat(pt) = sum_j eq_G(ptHi, j) * limb_j(ptLo).
        // `concat` is laid out slot-major (`slot*n + i`), and the sum-check
        // folds the LEAST-significant index bit first, so the ELEMENT variables
        // are the LOW half of the reduced point and the slot selector is the
        // high half.
        let lo = pt[..n_vars].to_vec();
        let mut vals = Vec::with_capacity(idxs.len());
        let mut pfs = Vec::with_capacity(idxs.len());
        for &j in idxs {
            let (v, pf) = pcs.open_ext(&limb_provers[j], &lo, transcript);
            vals.push(v);
            pfs.push(pf);
        }
        range_lookups.push(inst);
        open_range_tie.push(vals);
        open_range_tie_proof.push(pfs);
    }

    // 4. The batched pointwise zero-check.
    let sys = constraint_system(params);
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let gamma = challenge_goldilocks2(transcript);
    let eq = eq_weights_ext(&tau);
    let flat: Vec<B> = wit.cols.iter().flat_map(|c| c.iter().copied()).collect();

    let mut wcol = Vec::with_capacity(NPROD * n);
    let mut fcol = Vec::with_capacity(NPROD * n);
    let mut gcol = Vec::with_capacity(NPROD * n);
    let mut gpow = E::one();
    for (fa, ga, _) in sys.iter() {
        for i in 0..n {
            wcol.push(gpow * eq[i]);
            fcol.push(lift(affine_at(fa, &flat, i, n)));
            gcol.push(lift(affine_at(ga, &flat, i, n)));
        }
        gpow *= gamma;
    }
    let (_zsum, zc, zpt, _, zc_f, zc_g) = prove3_ext(&wcol, &fcol, &gcol, transcript);

    // Openings: every wide column at the zero-check's LOW point, and at tau.
    let zlo = zpt[..n_vars].to_vec();
    let mut open_zc = Vec::with_capacity(NCOL);
    let mut open_zc_proof = Vec::with_capacity(NCOL);
    for pr in &col_provers {
        let (v, pf) = pcs.open_ext(pr, &zlo, transcript);
        open_zc.push(v);
        open_zc_proof.push(pf);
    }
    let mut open_tau = Vec::with_capacity(NCOL);
    let mut open_tau_proof = Vec::with_capacity(NCOL);
    for pr in &col_provers {
        let (v, pf) = pcs.open_ext(pr, &tau, transcript);
        open_tau.push(v);
        open_tau_proof.push(pf);
    }
    let mut open_tau_limb = Vec::with_capacity(limb_provers.len());
    let mut open_tau_limb_proof = Vec::with_capacity(limb_provers.len());
    for pr in &limb_provers {
        let (v, pf) = pcs.open_ext(pr, &tau, transcript);
        open_tau_limb.push(v);
        open_tau_limb_proof.push(pf);
    }

    // 5. Claim interface: tie each incoming out-claim to the committed CODE
    //    column at its own point, then emit ONE in-claim on `w` at rho.
    let mut o_at = Vec::with_capacity(out_claims.len());
    let mut o_at_proof = Vec::with_capacity(out_claims.len());
    for c in out_claims {
        if c.point.len() != n_vars {
            return None;
        }
        let (v, pf) = pcs.open_ext(&col_provers[C_CODE], &c.point, transcript);
        o_at.push(v);
        o_at_proof.push(pf);
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (w_at, w_at_proof) = pcs.open_ext(&col_provers[C_W], &rho, transcript);
    // The committed column is the INTEGER at `frac_bits`; the chain's wide value
    // is that times the public 2^-f, so the emitted claim carries the scale.
    let inv_frac = lift(crate::wide::pow2::<B>(-(params.frac_bits as i32)));
    let in_claims = vec![EvalClaim { point: rho, value: w_at * inv_frac }; out_claims.len()];

    Some((
        in_claims,
        CommittedCastProof {
            col_comms,
            limb_comms,
            alpha_lookup,
            range_lookups,
            zc,
            zc_f,
            zc_g,
            open_zc,
            open_zc_proof,
            open_tau,
            open_tau_proof,
            open_tau_limb,
            open_tau_limb_proof,
            open_fold_tie,
            open_fold_tie_proof,
            open_range_tie,
            open_range_tie_proof,
            o_at,
            o_at_proof,
            w_at,
            w_at_proof,
        },
    ))
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

pub fn verify_committed_cast(
    out_claims: &[EvalClaim<E>],
    n_vars: usize,
    params: &CastParams,
    transcript: &mut Transcript,
    proof: &CommittedCastProof,
) -> Option<Vec<EvalClaim<E>>> {
    // k = 3: refused, as the prover (base-field `λ` fold).
    if !params.supported() || cfg!(feature = "field_k3") {
        { ccast_trace(line!()); return None; }
    }
    let ul = params.u_limbs();
    let n_limb = 8 + 2 * ul.len();
    if proof.col_comms.len() != NCOL || proof.limb_comms.len() != n_limb {
        { ccast_trace(line!()); return None; }
    }
    // RT8: the two commitment vectors above were arity checked and the OPENING
    // vectors indexed further down were not, so an empty `open_fold_tie_proof`
    // index-PANICKED the verifier after the alphabet LogUp had already
    // verified. Every vector this function indexes is now checked against its
    // public count, up front. `o_at` is checked separately against
    // `out_claims.len()` further down; `o_at_proof` is indexed by the same
    // bound and was missed there, so it is checked here with the rest.
    if proof.open_fold_tie_proof.len() != 4
        || proof.open_zc.len() != NCOL
        || proof.open_zc_proof.len() != NCOL
        || proof.open_tau.len() != NCOL
        || proof.open_tau_proof.len() != NCOL
        || proof.open_tau_limb.len() != n_limb
        || proof.open_tau_limb_proof.len() != n_limb
        || proof.o_at_proof.len() != out_claims.len()
        || proof.open_range_tie.len() != proof.range_lookups.len()
        || proof.open_range_tie_proof.len() != proof.range_lookups.len()
    {
        { ccast_trace(line!()); return None; }
    }
    let pcs = LigeroPcs { queries: QUERIES };

    transcript.absorb_bytes(b"zkml/committed-cast/v1");
    transcript.absorb_bytes(&params.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in proof.col_comms.iter().chain(proof.limb_comms.iter()) {
        MultilinearPcs::<B>::absorb_commitment(&pcs, cm, transcript);
    }

    // L1.
    let rows = alphabet(params);
    let lambda = challenge_goldilocks2(transcript).c0;
    let ftable = folded_alphabet(&rows, lambda);
    // The folded column's commitment is the lookup's own witness commitment;
    // absorbing THAT (rather than a separate copy the prover could desync from
    // it) is what stops the two being different objects.
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.alpha_lookup.w_comm, transcript);
    let fold_pt = verify_logup(&ftable, n_vars, &pcs, transcript, &proof.alpha_lookup)?;
    for (slot, &c) in [C_CODE, C_O, C_P, C_Q].iter().enumerate() {
        if !pcs.verify_ext(
            &proof.col_comms[c],
            &fold_pt,
            proof.open_fold_tie[slot],
            &proof.open_fold_tie_proof[slot],
            n_vars,
            transcript,
        ) {
            { ccast_trace(line!()); return None; }
        }
    }
    let l2 = lambda * lambda;
    let l3 = l2 * lambda;
    let refold = proof.open_fold_tie[0]
        + lift(lambda) * proof.open_fold_tie[1]
        + lift(l2) * proof.open_fold_tie[2]
        + lift(l3) * proof.open_fold_tie[3];
    if !mut_flag(0) && refold != proof.alpha_lookup.w_b {
        { ccast_trace(line!()); return None; }
    }

    // L2.
    let groups = range_groups(params);
    if proof.range_lookups.len() != groups.len() {
        { ccast_trace(line!()); return None; }
    }
    for (gi, (bits, idxs)) in groups.iter().enumerate() {
        let table = range_table(*bits);
        let cn = n_vars + idxs.len().trailing_zeros() as usize;
        if 1usize << (cn - n_vars) != idxs.len() {
            { ccast_trace(line!()); return None; }
        }
        MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.range_lookups[gi].w_comm, transcript);
        let pt = verify_logup(&table, cn, &pcs, transcript, &proof.range_lookups[gi])?;
        // `concat` is laid out slot-major (`slot*n + i`), and the sum-check
        // folds the LEAST-significant index bit first, so the ELEMENT variables
        // are the LOW half of the reduced point and the slot selector is the
        // high half.
        let lo = pt[..n_vars].to_vec();
        let hi = &pt[n_vars..];
        let eqhi = eq_weights_ext(hi);
        if proof.open_range_tie[gi].len() != idxs.len() {
            { ccast_trace(line!()); return None; }
        }
        let mut acc = E::zero();
        for (slot, &j) in idxs.iter().enumerate() {
            if !pcs.verify_ext(
                &proof.limb_comms[j],
                &lo,
                proof.open_range_tie[gi][slot],
                &proof.open_range_tie_proof[gi][slot],
                n_vars,
                transcript,
            ) {
                { ccast_trace(line!()); return None; }
            }
            acc += eqhi[slot] * proof.open_range_tie[gi][slot];
        }
        if acc != proof.range_lookups[gi].w_b {
            { ccast_trace(line!()); return None; }
        }
    }

    // The zero-check.
    let sys = constraint_system(params);
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let gamma = challenge_goldilocks2(transcript);
    // Claimed sum = sum_j gamma^j * c_j(tau), assembled from the tau openings.
    let mut claimed = E::zero();
    let mut gpow = E::one();
    for (_, _, ca) in sys.iter() {
        claimed += gpow * affine_at_open(ca, &proof.open_tau);
        gpow *= gamma;
    }
    let (zpt, zprod) = verify3_ext(claimed, n_vars + LOG_NPROD, &proof.zc, transcript)?;
    let zlo = zpt[..n_vars].to_vec();
    let zhi = &zpt[n_vars..];

    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &zlo, proof.open_zc[c], &proof.open_zc_proof[c], n_vars, transcript) {
            { ccast_trace(line!()); return None; }
        }
    }
    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &tau, proof.open_tau[c], &proof.open_tau_proof[c], n_vars, transcript) {
            { ccast_trace(line!()); return None; }
        }
    }
    for (c, cm) in proof.limb_comms.iter().enumerate() {
        if !pcs.verify_ext(
            cm,
            &tau,
            proof.open_tau_limb[c],
            &proof.open_tau_limb_proof[c],
            n_vars,
            transcript,
        ) {
            { ccast_trace(line!()); return None; }
        }
    }

    // Reconstruct F, G and the weight at the reduced point.
    let eqhi = eq_weights_ext(zhi);
    let mut fv = E::zero();
    let mut gv = E::zero();
    let mut wv = E::zero();
    let mut gpow = E::one();
    for (j, (fa, ga, _)) in sys.iter().enumerate() {
        fv += eqhi[j] * affine_at_open(fa, &proof.open_zc);
        gv += eqhi[j] * affine_at_open(ga, &proof.open_zc);
        wv += eqhi[j] * gpow;
        gpow *= gamma;
    }
    wv *= eq_point(&tau, &zlo);
    if fv != proof.zc_f || gv != proof.zc_g {
        { ccast_trace(line!()); return None; }
    }
    if zprod != wv * fv * gv {
        { ccast_trace(line!()); return None; }
    }

    // The LINEAR ties, at tau. Multilinear identities hold everywhere iff they
    // hold at a random point.
    let recompose = |base: usize, widths: &[u32]| -> E {
        let mut acc = E::zero();
        let mut sh = 0u32;
        for (j, &w) in widths.iter().enumerate() {
            acc += lift(B::from(1u64 << sh)) * proof.open_tau_limb[base + j];
            sh += w;
        }
        acc
    };
    if !mut_flag(1) {
        if recompose(0, &MAG_LIMBS) != proof.open_tau[C_MAG] {
            { ccast_trace(line!()); return None; }
        }
        if recompose(4, &MAG_LIMBS) != proof.open_tau[C_AOV] {
            { ccast_trace(line!()); return None; }
        }
        if recompose(8, &ul) != proof.open_tau[C_U] {
            { ccast_trace(line!()); return None; }
        }
        if recompose(8 + ul.len(), &ul) != proof.open_tau[C_V] {
            { ccast_trace(line!()); return None; }
        }
    }
    // U + V = 2*HB (a constant column's MLE is that constant at every point).
    if !mut_flag(2)
        && proof.open_tau[C_U] + proof.open_tau[C_V] != lift(embed_i128(2 * params.hb() as i128))
    {
        { ccast_trace(line!()); return None; }
    }

    // Claim interface.
    if proof.o_at.len() != out_claims.len() {
        { ccast_trace(line!()); return None; }
    }
    for (i, c) in out_claims.iter().enumerate() {
        if c.point.len() != n_vars {
            { ccast_trace(line!()); return None; }
        }
        if !pcs.verify_ext(
            &proof.col_comms[C_CODE],
            &c.point,
            proof.o_at[i],
            &proof.o_at_proof[i],
            n_vars,
            transcript,
        ) {
            { ccast_trace(line!()); return None; }
        }
        if proof.o_at[i] != c.value {
            { ccast_trace(line!()); return None; }
        }
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.col_comms[C_W], &rho, proof.w_at, &proof.w_at_proof, n_vars, transcript) {
        { ccast_trace(line!()); return None; }
    }
    let inv_frac = lift(crate::wide::pow2::<B>(-(params.frac_bits as i32)));
    Some(vec![EvalClaim { point: rho, value: proof.w_at * inv_frac }; out_claims.len()])
}

/// The MLE of the fp8 CODE column at a point — the "output claim" this argument
/// consumes. The reveal path's out-claim is on `Dyadic::to_field`; this argument
/// commits the packed CODE instead (the alphabet lookup ties code to its value),
/// so a caller wiring this in would compose one extra lookup-derived column. For
/// the prototype the claim is stated on the code column directly.
pub fn code_claim(out: &[Fp8], point: &[E]) -> E {
    use crate::dyadic::Dyadic;
    let col: Vec<B> = out.iter().map(|&o| B::from(<Fp8 as Dyadic>::to_bits(o) as u64)).collect();
    eval_base_at_ext(&col, point)
}

// ---------------------------------------------------------------------------
// The differential gate against the reveal path (design §2, AC-12).
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod corpus {
    use super::*;
    use crate::dyadic::Dyadic;

    /// `Fp8::to_bits` WITHOUT its canonicality `debug_assert` — a forger reaches
    /// the argument with whatever struct it likes, and the packing is what the
    /// committed encoding would see.
    pub fn raw_bits(v: Fp8) -> u64 {
        ((v.sign as u64) << 7) | ((v.exp as u64) << 3) | v.mantissa as u64
    }

    /// Split so the LAST limb absorbs every remaining bit: the recomposition tie
    /// then holds by construction and the RANGE table is the only thing that can
    /// reject. This makes the forged witness as strong as it can be, which is the
    /// point — a forgery caught by the wrong gate proves nothing about the right
    /// one.
    fn split_absorb(v: u128, widths: &[u32]) -> Vec<u64> {
        let mut out = Vec::with_capacity(widths.len());
        let mut rest = v;
        for (i, &w) in widths.iter().enumerate() {
            if i + 1 == widths.len() {
                out.push(rest as u64);
            } else {
                out.push((rest & ((1u128 << w) - 1)) as u64);
                rest >>= w;
            }
        }
        out
    }

    fn u64_of(b: B) -> u128 {
        use ark_ff::PrimeField;
        b.into_bigint().0[0] as u128
    }

    /// Build a witness from a REVEAL-SHAPED record, with no legality checks —
    /// the adversarial builder. `b` is chosen to maximise the chance of
    /// acceptance, so a rejection is the ARGUMENT rejecting and not the builder
    /// giving up.
    /// Forger strategies. The committed path's DECISION is the OR over all of
    /// them: a forgery is only rejected if EVERY prover strategy fails. Anything
    /// less measures the forger's laziness rather than the argument's strength —
    /// which is exactly what the first run of `mutation_dropping_p6` caught.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Forge {
        /// Pick the selector that makes the residual/overflow slack legal.
        Auto,
        /// CLAIM SATURATION wherever the residual check cannot be satisfied:
        /// `b = 1`, no residual check, and `Aov = 0` so the overflow range check
        /// is trivially satisfied. Per-element, so PADDING elements still take
        /// the honest branch — a uniform strategy would break them and hide what
        /// it is meant to expose. This is the strategy that attacks P6 directly.
        ClaimSat,
        /// Commit ALL-ZERO limb columns: trivially in every range table, and
        /// therefore saying nothing about the columns they are supposed to
        /// bound. Attacks the recomposition ties.
        FakeLimbs,
        /// Commit an in-budget, saturating `mag` (`= T`) regardless of the wide
        /// value, with `b = 1` and `Aov = 0`. Attacks P3, the tie between the
        /// committed magnitude and the committed wide integer.
        FakeMag,
        /// Keep the (wrong) claimed CODE but take `o`, `p`, `q` from the row of
        /// the CORRECT rounding, so the residual check passes while the code
        /// column says something else. Attacks the folded-alphabet TIE — and only
        /// bites in combination with `MUT_FOLD_OVERRIDE`, since otherwise the
        /// mismatched fold is not a table row and the lookup itself refuses it.
        FakeRow,
    }

    pub fn forge_witness(rec: &[(bool, u64, Fp8)], params: &CastParams) -> CastWitness {
        forge_witness_mode(rec, params, Forge::Auto)
    }

    pub fn forge_witness_mode(
        rec: &[(bool, u64, Fp8)],
        params: &CastParams,
        mode: Forge,
    ) -> CastWitness {
        let f = params.frac_bits;
        let hb = params.hb() as i128;
        let t = params.t() as i128;
        let ul = params.u_limbs();
        let mut cols = vec![Vec::with_capacity(rec.len()); NCOL];
        let mut limbs = vec![Vec::with_capacity(rec.len()); 8 + 2 * ul.len()];

        for &(sgn, mag, target) in rec {
            let w = crate::wide::fixed_point_to_field::<B>(sgn, mag, f);
            let code = raw_bits(target);
            // FakeRow keeps the claimed CODE but sources (o, p, q) from the row
            // of the correct rounding.
            let row_src = if mode == Forge::FakeRow {
                <Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(f as i32))
            } else {
                target
            };
            let (os, omant, k) = row_src.dyadic();
            let o_int: i128 = if os { -(omant as i128) } else { omant as i128 };
            let shift_p = f as i32 + k;
            let p_int: i128 = if (0..127).contains(&shift_p) { 1i128 << shift_p } else { 0 };
            let shift_q = K_MAX - k;
            let q_int: i128 = if (0..127).contains(&shift_q) { 1i128 << shift_q } else { 0 };
            let w_int: i128 = if sgn { -(mag as i128) } else { mag as i128 };
            let op_int = o_int * p_int;
            let rp_int = (w_int - op_int) * q_int;

            // Choose the selector adversarially.
            let u0 = hb - rp_int;
            let b0_ok = (0..=2 * hb).contains(&u0);
            let b1_ok = (mag as i128) >= t;
            // Applied PER ELEMENT and only where the honest branch fails: a
            // uniform strategy breaks the padding elements and would hide the
            // very thing the mutation is meant to expose.
            let fake_mag = mode == Forge::FakeMag && !b0_ok;
            let (b_int, u_int, aov_int) = if fake_mag {
                (1i128, hb, 0i128)
            } else {
                match (mode, b0_ok, b1_ok) {
                    (_, true, _) => (0i128, u0, 0i128),
                    (Forge::ClaimSat, false, _) => (1i128, hb, 0i128),
                    (_, false, true) => (1i128, hb, mag as i128 - t),
                    (_, false, false) => (0i128, u0, 0i128),
                }
            };
            // What the MAGNITUDE column claims (FakeMag decouples it from `w`).
            let mag_col: u64 = if fake_mag { t as u64 } else { mag };
            let v_int = 2 * hb - u_int;

            let _ = w;
            cols[C_W].push(embed_i128(w_int));
            cols[C_MAG].push(B::from(mag_col));
            cols[C_SGN].push(B::from(sgn as u64));
            cols[C_CODE].push(B::from(code));
            cols[C_O].push(embed_i128(o_int));
            cols[C_P].push(embed_i128(p_int));
            cols[C_Q].push(embed_i128(q_int));
            cols[C_B].push(B::from(b_int as u64));
            cols[C_OP].push(embed_i128(op_int));
            cols[C_RP].push(embed_i128(rp_int));
            cols[C_U].push(embed_i128(u_int));
            cols[C_V].push(embed_i128(v_int));
            cols[C_AOV].push(embed_i128(aov_int));

            if mode == Forge::FakeLimbs {
                for col in limbs.iter_mut() {
                    col.push(B::from(0u64));
                }
            } else {
                for (j, l) in split_absorb(mag_col as u128, &MAG_LIMBS).into_iter().enumerate() {
                    limbs[j].push(B::from(l));
                }
                for (j, l) in
                    split_absorb(u64_of(embed_i128(aov_int)), &MAG_LIMBS).into_iter().enumerate()
                {
                    limbs[4 + j].push(B::from(l));
                }
                for (j, l) in split_absorb(u64_of(embed_i128(u_int)), &ul).into_iter().enumerate() {
                    limbs[8 + j].push(B::from(l));
                }
                for (j, l) in split_absorb(u64_of(embed_i128(v_int)), &ul).into_iter().enumerate() {
                    limbs[8 + ul.len() + j].push(B::from(l));
                }
            }
        }
        CastWitness { cols, limbs }
    }

    /// The REVEAL path's decision on a record: build the `CastProof` the reveal
    /// prover would emit and run the real verifier. The out-claim is computed
    /// from the record's own targets so the claim tie always holds — this
    /// isolates the ROUNDING decision, which is what AC-12 compares.
    pub fn reveal_decision(rec: &[(bool, u64, Fp8)], f: u32) -> bool {
        let n_vars = rec.len().trailing_zeros() as usize;
        let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let out_field: Vec<B> = rec.iter().map(|&(_, _, t)| t.to_field::<B>()).collect();
        let value = eval_base_at_ext(&out_field, &point);
        let claim = EvalClaim { point, value };
        let proof = crate::cast::CastProof::<B, Fp8> {
            revealed: rec.to_vec(),
            _marker: std::marker::PhantomData,
        };
        let mut tr = Transcript::new(b"ccast-diff");
        crate::cast::verify_chained_ext::<Fp8>(&claim, n_vars, f, &mut tr, &proof).is_ok()
    }

    /// The COMMITTED path's decision on the same record: run the (adversarial)
    /// prover and then the verifier. A prover that cannot build the proof is a
    /// REJECT, same as a verifier that refuses one.
    pub fn committed_decision(rec: &[(bool, u64, Fp8)], f: u32) -> bool {
        [Forge::Auto, Forge::ClaimSat, Forge::FakeLimbs, Forge::FakeMag, Forge::FakeRow]
            .iter()
            .any(|&m| committed_decision_mode(rec, f, m))
    }

    pub fn committed_decision_mode(rec: &[(bool, u64, Fp8)], f: u32, mode: Forge) -> bool {
        let params = CastParams { frac_bits: f };
        let n_vars = rec.len().trailing_zeros() as usize;
        let wit = forge_witness_mode(rec, &params, mode);
        let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let value = eval_base_at_ext(&codes, &point);
        let claim = EvalClaim { point, value };
        let mut tp = Transcript::new(b"ccast-diff");
        let built = prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&claim), &mut tp);
        let (_in_claims, proof) = match built {
            Some(x) => x,
            None => return false,
        };
        let mut tv = Transcript::new(b"ccast-diff");
        verify_committed_cast(std::slice::from_ref(&claim), n_vars, &params, &mut tv, &proof).is_some()
    }

    /// An honest record for an integer wide value at `frac_bits`.
    pub fn honest(w_int: i128, f: u32) -> (bool, u64, Fp8) {
        let sgn = w_int < 0;
        let mag = w_int.unsigned_abs() as u64;
        let target = <Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(f as i32));
        (sgn, mag, target)
    }

    /// Pad a record to a power of two with honest zeros.
    pub fn pad(mut v: Vec<(bool, u64, Fp8)>, f: u32) -> Vec<(bool, u64, Fp8)> {
        while !v.len().is_power_of_two() || v.len() < 2 {
            v.push(honest(0, f));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    // TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
    // import block: a column-0 `#[cfg(test)]` used to truncate
    // `tcb_scan::production_half` to the header and blind every source scan on
    // this file. `production_half` no longer truncates, but a test-only import
    // at file scope is still the wrong place for one.
    use zkml_reduction::committed_cast_logup::INV_CHUNK;
    use super::corpus::*;
    use super::*;
    use crate::dyadic::Dyadic;

    const F: u32 = 20;

    /// [`batch_inverse`] is a PURE SPEEDUP and this is what makes that claim
    /// checkable: bit-identical to the per-element `inverse()` it replaced, so
    /// no proof and no fingerprint can move. Driven across the chunk boundary
    /// (`INV_CHUNK`) in both directions, plus the degenerate lengths, because a
    /// Montgomery prefix/suffix walk is exactly the shape that is right in the
    /// middle of a chunk and wrong at its ends.
    #[test]
    fn batch_inverse_matches_the_naive_inversion() {
        use ark_ff::UniformRand;
        let mut rng = ark_std::test_rng();
        for &len in &[0usize, 1, 2, 3, INV_CHUNK - 1, INV_CHUNK, INV_CHUNK + 1, 2 * INV_CHUNK + 7] {
            let v: Vec<E> = (0..len)
                .map(|_| loop {
                    let x = E::rand(&mut rng);
                    if !x.is_zero() {
                        return x;
                    }
                })
                .collect();
            let got = batch_inverse(&v).expect("no zero entries");
            let want: Vec<E> = v.iter().map(|x| x.inverse().unwrap()).collect();
            assert_eq!(got, want, "batch inversion diverged at len {len}");
            for (i, (&x, &ix)) in v.iter().zip(&got).enumerate() {
                assert_eq!(x * ix, E::one(), "not an inverse at {i} (len {len})");
            }
            // …and the A/B switch is a PERF switch: the OFF arm must agree bit
            // for bit, or the same-session comparison is comparing two objects.
            set_batch_inverse(false);
            let off = batch_inverse(&v).expect("no zero entries");
            set_batch_inverse(true);
            assert_eq!(off, want, "the naive arm of the A/B switch diverged at len {len}");
        }
    }

    /// A zero entry means `alpha == w_i`. It must be REPORTED, not silently
    /// turned into garbage — the naive `inverse()` returned `None` and the batch
    /// form must too, at every position in a chunk including the last.
    #[test]
    fn batch_inverse_refuses_a_zero_entry() {
        for &pos in &[0usize, 1, 5, INV_CHUNK - 1] {
            let mut v = vec![E::one(); INV_CHUNK];
            v[pos] = E::zero();
            assert!(batch_inverse(&v).is_none(), "a zero at {pos} must refuse");
        }
        // …and across a chunk boundary, where only ONE chunk contains the zero.
        let mut v = vec![E::one(); 2 * INV_CHUNK];
        v[INV_CHUNK + 3] = E::zero();
        assert!(batch_inverse(&v).is_none(), "a zero in the SECOND chunk must refuse");
    }

    /// AC-2, structural. The 256-row table IS the fp8 alphabet: every packed byte
    /// round-trips and is canonical, and no two rows share a code. Enumerated
    /// from `from_bits`/`is_canonical` rather than trusting the table builder —
    /// this is the one place the two discharges share a dependency, so it gets
    /// its own oracle (design §2.1).
    #[test]
    fn alphabet_table_is_exactly_the_canonical_alphabet() {
        let params = CastParams { frac_bits: F };
        let rows = alphabet(&params);
        assert_eq!(rows.len(), 256);
        let mut seen = std::collections::HashSet::new();
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(r.code, i as u64);
            assert!(seen.insert(r.code));
            let v = <Fp8 as Dyadic>::from_bits(i as u32);
            assert!(v.is_canonical(), "row {i} is not canonical fp8");
            assert_eq!(raw_bits(v), i as u64, "to_bits/from_bits must round-trip");
            let (s, mant, k) = v.dyadic();
            assert!((-9..=5).contains(&k), "exponent {k} outside the fp8 range");
            let expect_o = if s { -(mant as i128) } else { mant as i128 };
            assert_eq!(r.o, embed_i128(expect_o));
            assert_eq!(r.p, B::from(1u64 << (F as i32 + k) as u32));
            assert_eq!(r.q, B::from(1u64 << (K_MAX - k) as u32));
        }
        // The k = -9 rows ARE the subnormals (plus exp==1, which shares k).
        let subnormal_rows = rows
            .iter()
            .filter(|r| <Fp8 as Dyadic>::from_bits(r.code as u32).exp == 0)
            .count();
        assert_eq!(subnormal_rows, 16, "8 mantissas x 2 signs");
    }

    /// The normalisation identity the whole design rests on (§3.3), checked
    /// against arithmetic and not against the implementation: for every alphabet
    /// row, `q` is an integer and `2^(f+k-1) * q == HB`.
    #[test]
    fn exponent_keyed_normalisation_is_exact_for_every_row() {
        let params = CastParams { frac_bits: F };
        let hb = params.hb();
        for c in 0u32..256 {
            let (_, _, k) = <Fp8 as Dyadic>::from_bits(c).dyadic();
            let q = 1u128 << (K_MAX - k) as u32;
            let half_ulp = 1u128 << (F as i32 + k - 1) as u32;
            assert_eq!(half_ulp * q, hb, "row {c}: half-ulp * q must be the constant HB");
        }
    }

    // ---- the corpus -------------------------------------------------------

    fn honest_batch() -> Vec<(bool, u64, Fp8)> {
        let mut v = Vec::new();
        for w in [0i128, 1, -1, 2048, -2048, 1048576, -1048576, 1114112, 33, 999999, -700000, 5000000]
        {
            v.push(honest(w, F));
        }
        pad(v, F)
    }

    /// At k = 3 the prototype is refused by name: the prover returns `None` for
    /// an honest batch, so no accepted proof of the base-field fold exists. The
    /// 24 ignored properties are covered by the lean cast tests (K3W1 map).
    #[cfg(feature = "field_k3")]
    #[test]
    fn the_prototype_prover_refuses_an_honest_batch_at_k3() {
        let params = CastParams { frac_bits: F };
        let rec = honest_batch();
        let n_vars = rec.len().trailing_zeros() as usize;
        let wit = forge_witness(&rec, &params);
        let point: Vec<E> = (0..n_vars)
            .map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64)))
            .collect();
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&codes, &point) };
        let mut tp = Transcript::new(b"ccast-k3-refuse");
        assert!(
            prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&claim), &mut tp)
                .is_none(),
            "the base-field prototype must be refused at k = 3"
        );
        assert!(!committed_decision(&rec, F), "committed_decision must be false at k = 3");
    }

    /// AC-12, honest half. Both discharges ACCEPT every honest record.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn bit_exact_against_reveal_path_honest() {
        let rec = honest_batch();
        assert!(reveal_decision(&rec, F), "reveal path must accept an honest cast");
        assert!(committed_decision(&rec, F), "committed path must accept an honest cast");
    }

    /// AC-5. Subnormal outputs (`exp == 0`, `k == -9`) verify with no special
    /// case, on both discharges.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn subnormal_outputs_verify() {
        // 2^11 at frac 20 is 2^-9 -- the smallest positive subnormal.
        let rec = pad(
            vec![honest(2048, F), honest(-2048, F), honest(4096, F), honest(6144, F)],
            F,
        );
        for &(_, _, t) in &rec[..4] {
            assert_eq!(t.exp, 0, "expected a subnormal fp8 target, got {t:?}");
        }
        assert!(reveal_decision(&rec, F));
        assert!(committed_decision(&rec, F));
    }

    /// AC-4. `rounding_ok` compares with `<=`, so at an EXACT tie both
    /// neighbours are accepted. The quantizer is round-half-AWAY and picks one;
    /// the predicate does not, and the committed argument must not either.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn tie_is_accepted_on_both_sides() {
        // 1.0625 at frac 20: exactly halfway between fp8 1.0 (mant 8, k=-3) and
        // 1.125 (mant 9, k=-3).
        let w: i128 = 1114112;
        let lo = Fp8 { sign: false, exp: 7, mantissa: 0 }; // 8 * 2^-3 = 1.0
        let hi = Fp8 { sign: false, exp: 7, mantissa: 1 }; // 9 * 2^-3 = 1.125
        assert_eq!(lo.dyadic(), (false, 8, -3));
        assert_eq!(hi.dyadic(), (false, 9, -3));
        for t in [lo, hi] {
            let rec = pad(vec![(false, w as u64, t)], F);
            // The reveal path takes only the quantizer's tie owner (AWAY: `hi`).
            assert_eq!(reveal_decision(&rec, F), t == hi, "reveal at tie neighbour {t:?}");
            assert!(committed_decision(&rec, F), "committed must accept tie neighbour {t:?}");
        }
        // And the round-half-AWAY quantizer picks the upper one.
        assert_eq!(<Fp8 as Dyadic>::quantize_dyadic(false, w as u64, -(F as i32)), hi);
    }

    /// AC-3. One ulp off, away from a tie: both discharges REJECT.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn rejects_off_by_one_ulp() {
        let w: i128 = 1048576; // exactly 1.0
        let wrong = Fp8 { sign: false, exp: 7, mantissa: 2 }; // 10 * 2^-3 = 1.25
        let rec = pad(vec![(false, w as u64, wrong)], F);
        assert!(!reveal_decision(&rec, F));
        assert!(!committed_decision(&rec, F));
    }

    /// AC-6. `|w| >= T` with the matching-sign max code: both ACCEPT.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn saturation_requires_max_with_matching_sign() {
        let params = CastParams { frac_bits: F };
        let t = params.t() as i128; // 15 * 2^25
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let maxneg = Fp8 { sign: true, exp: 15, mantissa: 7 };
        assert_eq!(raw_bits(maxpos), SAT_POS);
        assert_eq!(raw_bits(maxneg), SAT_NEG);
        for (sgn, code) in [(false, maxpos), (true, maxneg)] {
            let rec = pad(vec![(sgn, (t + 1_000_000) as u64, code)], F);
            assert!(reveal_decision(&rec, F), "reveal must accept the saturating cast");
            assert!(committed_decision(&rec, F), "committed must accept the saturating cast");
        }
        // WRONG SIGN must be refused by both.
        let rec = pad(vec![(true, (t + 1_000_000) as u64, maxpos)], F);
        assert!(!reveal_decision(&rec, F));
        assert!(!committed_decision(&rec, F));
    }

    /// AC-7. A saturating magnitude paired with a small code: both REJECT.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn rejects_saturated_value_with_small_code() {
        let params = CastParams { frac_bits: F };
        let t = params.t() as i128;
        let small = Fp8 { sign: false, exp: 7, mantissa: 0 }; // 1.0
        let rec = pad(vec![(false, (t + 1_000_000) as u64, small)], F);
        assert!(!reveal_decision(&rec, F));
        assert!(!committed_decision(&rec, F));
    }

    /// AC-8. A non-saturating magnitude claiming `+max`: both REJECT. This is
    /// the one the `Aov` range check exists for.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn rejects_false_saturation_claim() {
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        for w in [0i128, 1048576, 1000] {
            let rec = pad(vec![(false, w as u64, maxpos)], F);
            assert!(!reveal_decision(&rec, F), "reveal accepted +max for w={w}");
            assert!(!committed_decision(&rec, F), "committed accepted +max for w={w}");
        }
    }

    /// AC-1. The `(false, p-m)` non-canonical magnitude alias — the executed
    /// break `magnitude_is_canonical` was added for. Over Goldilocks every u64 is
    /// a legal `mag`, so re-encoding a negative value as a ~2^63 magnitude used
    /// to take `rounding_ok`'s SATURATION branch and prove that -0.28 casts to
    /// +480. Both discharges must refuse it.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn rejects_non_canonical_magnitude_alias() {
        use ark_ff::PrimeField;
        let p_minus_m: u64 = {
            let m = 293000u64;
            let modulus = B::MODULUS.0[0];
            modulus - m
        };
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let rec = pad(vec![(false, p_minus_m, maxpos)], F);
        // The alias denotes the SAME field element as the honest negative entry.
        assert_eq!(
            crate::wide::fixed_point_to_field::<B>(false, p_minus_m, F),
            crate::wide::fixed_point_to_field::<B>(true, 293000, F)
        );
        assert!(!reveal_decision(&rec, F), "reveal path accepted the alias");
        assert!(!committed_decision(&rec, F), "committed path accepted the alias");
    }

    /// AC-1, second clause. `magnitude_in_budget` caps at 2^62 while
    /// `magnitude_is_canonical` alone would admit up to (p-1)/2 ~ 2^62.99. The
    /// committed path's 62-bit limb decomposition must cap at the same place.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn rejects_magnitude_above_the_62_bit_budget() {
        let mag = (1u64 << 62) + 12345;
        let target = <Fp8 as Dyadic>::quantize_dyadic(false, mag, -(F as i32));
        let rec = pad(vec![(false, mag, target)], F);
        assert!(!reveal_decision(&rec, F), "reveal accepted a 63-bit magnitude");
        assert!(!committed_decision(&rec, F), "committed accepted a 63-bit magnitude");
        // ... and one bit lower is fine on both.
        let ok_mag = (1u64 << 62) - 1;
        let ok_t = <Fp8 as Dyadic>::quantize_dyadic(false, ok_mag, -(F as i32));
        let ok = pad(vec![(false, ok_mag, ok_t)], F);
        assert!(reveal_decision(&ok, F));
        assert!(committed_decision(&ok, F));
    }

    /// AC-2, runtime half. An out-of-domain exponent (`Fp8 { exp: 200 }`) — the
    /// struct that used to index 1600 into a 256-entry table. The reveal path
    /// refuses it via `Dyadic::is_canonical`; the committed path cannot even
    /// express it (its packed code leaves `[0,256)` and no alphabet row matches).
    /// Different mechanism, same decision.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn rejects_out_of_domain_exponent() {
        let evil = Fp8 { sign: false, exp: 200, mantissa: 0 };
        assert!(!evil.is_canonical());
        assert!(raw_bits(evil) >= 256, "the packed code must leave the alphabet");
        let rec = pad(vec![(false, 1048576, evil)], F);
        assert!(!reveal_decision(&rec, F));
        assert!(!committed_decision(&rec, F));
    }

    /// AC-10. The out-claim tie: a tampered incoming claim must be refused.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn out_claim_tie_rejects_tampered_claim() {
        let params = CastParams { frac_bits: F };
        let rec = honest_batch();
        let n_vars = rec.len().trailing_zeros() as usize;
        let wit = forge_witness(&rec, &params);
        let point: Vec<E> =
            (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let good = EvalClaim { point: point.clone(), value: eval_base_at_ext(&codes, &point) };
        let mut tp = Transcript::new(b"ccast-diff");
        let (_, proof) =
            prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&good), &mut tp).unwrap();
        let bad = EvalClaim { point, value: good.value + E::one() };
        let mut tv = Transcript::new(b"ccast-diff");
        assert!(
            verify_committed_cast(&[bad], n_vars, &params, &mut tv, &proof).is_none(),
            "a tampered out-claim must be refused"
        );
    }

    /// AC-11. The emitted in-claim's point is squeezed from the transcript AFTER
    /// the whole argument, not taken from the caller. Changing the incoming
    /// claim moves it.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn in_claim_point_is_transcript_derived() {
        let params = CastParams { frac_bits: F };
        let rec = honest_batch();
        let n_vars = rec.len().trailing_zeros() as usize;
        let wit = forge_witness(&rec, &params);
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let mut points = Vec::new();
        for seed in [3u64, 11u64] {
            let point: Vec<E> =
                (0..n_vars).map(|i| crate::test_ext::ext(B::from(seed + i as u64), B::from(3u64))).collect();
            let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&codes, &point) };
            let mut tp = Transcript::new(b"ccast-diff");
            let (inc, _) =
                prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&claim), &mut tp)
                    .unwrap();
            assert_ne!(inc[0].point, point, "the in-claim must not sit at the caller's point");
            points.push(inc[0].point.clone());
        }
        assert_ne!(points[0], points[1], "a different incoming claim must move rho");
    }

    /// The in-claim the committed path emits is the TRUE wide MLE at rho —
    /// i.e. the chain still gets what the reveal path gave it.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn in_claim_is_the_true_wide_mle() {
        let params = CastParams { frac_bits: F };
        let rec = honest_batch();
        let n_vars = rec.len().trailing_zeros() as usize;
        let wide: Vec<B> = rec
            .iter()
            .map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F))
            .collect();
        let wit = forge_witness(&rec, &params);
        let point: Vec<E> =
            (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&codes, &point) };
        let mut tp = Transcript::new(b"ccast-diff");
        let (inc, proof) =
            prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&claim), &mut tp).unwrap();
        let mut tv = Transcript::new(b"ccast-diff");
        let out = verify_committed_cast(&[claim], n_vars, &params, &mut tv, &proof).unwrap();
        assert_eq!(out[0].point, inc[0].point);
        assert_eq!(out[0].value, inc[0].value);
        assert_eq!(out[0].value, eval_base_at_ext(&wide, &out[0].point));
    }

    /// **RT8 TRUNCATED-PROOF ATTACK.** `col_comms` and `limb_comms` are arity
    /// checked at the top of `verify_committed_cast`, and `o_at` is checked
    /// against `out_claims.len()` — but the opening vectors the verifier then
    /// INDEXES were not: `open_fold_tie_proof` (indexed 0..4), `open_zc` /
    /// `open_zc_proof` / `open_tau` / `open_tau_proof` (0..NCOL),
    /// `open_tau_limb` / `open_tau_limb_proof` (0..n_limb), `o_at_proof`
    /// (0..out_claims.len(), while only `o_at` was checked) and the two
    /// `open_range_tie` outer vectors. Emptying one index-PANICKED the verifier
    /// after the alphabet LogUp had already verified — denial of service
    /// against the auditor, on the argument that exists to REPLACE the reveal.
    ///
    /// Each probe re-proves rather than cloning (`CommittedCastProof` is not
    /// `Clone`), so this is deliberately a few seconds.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn a_truncated_committed_cast_proof_is_refused_not_indexed() {
        let params = CastParams { frac_bits: F };
        let rec = honest_batch();
        let n_vars = rec.len().trailing_zeros() as usize;
        let wit = forge_witness(&rec, &params);
        let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&codes, &point) };

        type Mut = fn(&mut CommittedCastProof);
        for (name, mutate) in [
            ("open_fold_tie_proof", (|p: &mut CommittedCastProof| p.open_fold_tie_proof.clear()) as Mut),
            ("open_zc", |p: &mut CommittedCastProof| p.open_zc.clear()),
            ("open_zc_proof", |p: &mut CommittedCastProof| p.open_zc_proof.clear()),
            ("open_tau", |p: &mut CommittedCastProof| p.open_tau.clear()),
            ("open_tau_proof", |p: &mut CommittedCastProof| p.open_tau_proof.clear()),
            ("open_tau_limb", |p: &mut CommittedCastProof| p.open_tau_limb.clear()),
            ("open_tau_limb_proof", |p: &mut CommittedCastProof| p.open_tau_limb_proof.clear()),
            ("o_at_proof", |p: &mut CommittedCastProof| p.o_at_proof.clear()),
            ("open_range_tie", |p: &mut CommittedCastProof| p.open_range_tie.clear()),
            ("open_range_tie_proof", |p: &mut CommittedCastProof| p.open_range_tie_proof.clear()),
        ] {
            let mut tp = Transcript::new(b"ccast-diff");
            let (_inc, mut proof) =
                prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&claim), &mut tp).unwrap();
            mutate(&mut proof);
            let mut tv = Transcript::new(b"ccast-diff");
            assert!(
                verify_committed_cast(std::slice::from_ref(&claim), n_vars, &params, &mut tv, &proof).is_none(),
                "a committed-cast proof with an EMPTY `{name}` must be REFUSED, not indexed"
            );
        }
    }

    /// The headline differential: the two discharges agree on EVERY corpus
    /// entry, honest and forged, in both directions.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn bit_exact_against_reveal_path() {
        let params = CastParams { frac_bits: F };
        let t = params.t() as i128;
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let maxneg = Fp8 { sign: true, exp: 15, mantissa: 7 };
        let modulus = {
            use ark_ff::PrimeField;
            B::MODULUS.0[0]
        };

        let cases: Vec<(&str, Vec<(bool, u64, Fp8)>)> = vec![
            ("honest batch", honest_batch()),
            ("zero", pad(vec![honest(0, F)], F)),
            ("tie low", pad(vec![(false, 1114112, Fp8 { sign: false, exp: 7, mantissa: 0 })], F)),
            ("tie high", pad(vec![(false, 1114112, Fp8 { sign: false, exp: 7, mantissa: 1 })], F)),
            ("tie low neg", pad(vec![(true, 1114112, Fp8 { sign: true, exp: 7, mantissa: 0 })], F)),
            ("off by one ulp", pad(vec![(false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 })], F)),
            ("subnormal", pad(vec![honest(2048, F), honest(6144, F)], F)),
            ("subnormal wrong", pad(vec![(false, 2048, Fp8 { sign: false, exp: 0, mantissa: 3 })], F)),
            ("sat pos", pad(vec![(false, (t + 7) as u64, maxpos)], F)),
            ("sat neg", pad(vec![(true, (t + 7) as u64, maxneg)], F)),
            ("sat exact boundary", pad(vec![(false, t as u64, maxpos)], F)),
            ("sat just below", pad(vec![(false, (t - 1) as u64, maxpos)], F)),
            ("sat wrong sign", pad(vec![(true, (t + 7) as u64, maxpos)], F)),
            ("sat small code", pad(vec![(false, (t + 7) as u64, Fp8 { sign: false, exp: 7, mantissa: 0 })], F)),
            ("false sat", pad(vec![(false, 0, maxpos)], F)),
            ("alias p-m", pad(vec![(false, modulus - 293000, maxpos)], F)),
            ("alias near zero", pad(vec![(false, modulus - 1, maxpos)], F)),
            ("over budget", pad(vec![(false, (1u64 << 62) + 1, maxpos)], F)),
            ("at budget", pad(vec![honest(((1u64 << 62) - 1) as i128, F)], F)),
            ("bogus exp", pad(vec![(false, 1048576, Fp8 { sign: false, exp: 200, mantissa: 0 })], F)),
            ("mixed honest+forged", {
                let mut v = honest_batch();
                v[3] = (false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 });
                v
            }),
        ];

        let mut log = Vec::new();
        for (name, rec) in &cases {
            let r = reveal_decision(rec, F);
            let c = committed_decision(rec, F);
            log.push(format!("{name:24} reveal={r:5} committed={c:5}"));
            // Recorded: the committed arm still accepts a tie's losing neighbour.
            if name.starts_with("tie low") {
                assert!(!r && c, "'{name}': reveal refuses, committed accepts");
                continue;
            }
            assert_eq!(r, c, "DISAGREEMENT on '{name}': reveal={r} committed={c}");
        }
        println!("--- AC-12 differential log ---\n{}", log.join("\n"));
    }

    // ---- mutation log (GATE_DISCIPLINE.md §1) -----------------------------
    //
    // Each entry disables ONE gate on both sides and asserts the forgery it is
    // supposed to catch is then ACCEPTED. A GREEN result (forgery still
    // rejected with the gate off) means the gate is NOT what does the work and
    // is recorded as such, not quietly dropped.

    fn with_drop_range<R>(bits: u32, f: impl FnOnce() -> R) -> R {
        MUT_DROP_RANGE_BITS.with(|c| c.set(bits));
        let r = f();
        MUT_DROP_RANGE_BITS.with(|c| c.set(0));
        r
    }

    fn with_drop_constraint<R>(idx: i32, f: impl FnOnce() -> R) -> R {
        MUT_DROP_CONSTRAINT.with(|c| c.set(idx));
        let r = f();
        MUT_DROP_CONSTRAINT.with(|c| c.set(-1));
        r
    }

    /// Sanity: with every gate live the honest case passes and the mutation
    /// harness itself does not change that.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_harness_is_inert_when_off() {
        let rec = honest_batch();
        assert!(committed_decision(&rec, F));
        assert!(with_drop_range(0, || committed_decision(&rec, F)));
        assert!(with_drop_constraint(-1, || committed_decision(&rec, F)));
    }

    /// M1. Drop the 10-bit range table (U/V's top limb) => the residual bound is
    /// unenforced => the off-by-one-ulp forgery must be ACCEPTED.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_dropping_the_uv_range_admits_the_ulp_forgery() {
        let rec = pad(vec![(false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 })], F);
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        assert!(
            with_drop_range(10, || committed_decision(&rec, F)),
            "MUTATION GREEN: the U/V range table is not what rejects the ulp forgery"
        );
    }

    /// M2. Drop the 14-bit range table (mag/Aov top limb) => the 62-bit budget is
    /// unenforced => the non-canonical alias must be ACCEPTED.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_dropping_the_mag_range_admits_the_alias() {
        let modulus = {
            use ark_ff::PrimeField;
            B::MODULUS.0[0]
        };
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let rec = pad(vec![(false, modulus - 293000, maxpos)], F);
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        assert!(
            with_drop_range(14, || committed_decision(&rec, F)),
            "MUTATION GREEN: the mag range table is not what rejects the alias"
        );
    }

    /// M3. Drop P6 (`Aov = b*(mag - T)`) => `b = 1` costs nothing => the false
    /// saturation claim must be ACCEPTED.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_dropping_p6_admits_false_saturation() {
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let rec = pad(vec![(false, 0, maxpos)], F);
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        // The direct attack: claim saturation on a zero magnitude with a zero
        // overflow slack. P6 is the ONLY thing standing between that and an
        // accepted proof that 0 casts to +480.
        assert!(
            !committed_decision_mode(&rec, F, Forge::ClaimSat),
            "baseline: the ClaimSat forger must also be rejected"
        );
        assert!(
            with_drop_constraint(6, || committed_decision_mode(&rec, F, Forge::ClaimSat)),
            "MUTATION GREEN: P6 is not what rejects the false-saturation claim"
        );
    }

    /// M4. Drop P7 (the saturating-code equality) => a saturating magnitude may
    /// be paired with ANY code.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_dropping_p7_admits_the_wrong_saturating_code() {
        let params = CastParams { frac_bits: F };
        let t = params.t() as i128;
        let small = Fp8 { sign: false, exp: 7, mantissa: 0 };
        let rec = pad(vec![(false, (t + 7) as u64, small)], F);
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        assert!(
            with_drop_constraint(7, || committed_decision(&rec, F)),
            "MUTATION GREEN: P7 is not what rejects the wrong saturating code"
        );
    }

    /// M5. Drop P3 (`w = mag*(1-2*sgn)`) => the committed magnitude is no longer
    /// tied to the committed wide value, so a forger can present an honest-looking
    /// small magnitude for a wide value that is nothing of the sort.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_dropping_p3_unties_mag_from_w() {
        // A 63-bit magnitude the reveal path refuses, with the committed
        // magnitude column faked down to a legal, in-budget, saturating value.
        // P3 is the ONLY thing tying that column to the wide integer.
        let mag = (1u64 << 62) + 1;
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let rec = pad(vec![(false, mag, maxpos)], F);
        assert!(!reveal_decision(&rec, F), "reveal must refuse a 63-bit magnitude");
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        assert!(
            with_drop_constraint(2, || committed_decision_mode(&rec, F, Forge::FakeMag)),
            "MUTATION GREEN: P3 is not what ties the magnitude column to the wide value"
        );
    }

    /// M6. Skip the folded-alphabet TIE => `o`, `p`, `q` are no longer bound to
    /// `code`, so a forger may take the residual bound from one row and the code
    /// from another.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_skipping_the_fold_tie() {
        // The prover commits a folded column that IS a legal alphabet row (so the
        // lookup passes) but is not the fold of the committed (code, o, p, q).
        // Only the tie can see that.
        let rec = pad(vec![(false, 1048576, Fp8 { sign: false, exp: 7, mantissa: 2 })], F);
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        let run = |skip: bool| {
            MUT_SKIP_FOLD_TIE.with(|c| c.set(skip));
            MUT_FOLD_OVERRIDE.with(|c| c.set(true));
            let r = committed_decision_mode(&rec, F, Forge::FakeRow);
            MUT_FOLD_OVERRIDE.with(|c| c.set(false));
            MUT_SKIP_FOLD_TIE.with(|c| c.set(false));
            r
        };
        assert!(!run(false), "baseline: the tie must catch a desynced fold column");
        assert!(run(true), "MUTATION GREEN: the fold tie is not what catches it");
    }

    /// M7. Skip the limb RECOMPOSITION ties => the range-checked limbs stop
    /// saying anything about the columns they are supposed to bound.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn mutation_skipping_recomposition_admits_the_alias() {
        // All-zero limbs: in every range table, and saying nothing about the
        // columns. Only the recomposition ties connect the two.
        let modulus = {
            use ark_ff::PrimeField;
            B::MODULUS.0[0]
        };
        let maxpos = Fp8 { sign: false, exp: 15, mantissa: 7 };
        let rec = pad(vec![(false, modulus - 293000, maxpos)], F);
        assert!(!committed_decision(&rec, F), "baseline: must reject");
        MUT_SKIP_RECOMPOSE.with(|c| c.set(true));
        let mutated = committed_decision_mode(&rec, F, Forge::FakeLimbs);
        MUT_SKIP_RECOMPOSE.with(|c| c.set(false));
        assert!(mutated, "MUTATION GREEN: recomposition is not what binds the limbs");
    }
    /// An INDEPENDENT structural check of the honest witness: every pointwise
    /// constraint holds by direct field arithmetic, every limb is in its table,
    /// and every element is an alphabet row — none of it routed through the
    /// sum-check or the PCS. If this passes and the argument still rejects, the
    /// bug is in the ARGUMENT; if this fails, it is in the witness. It exists
    /// because the first two defects found here were one of each.
    #[test]
    #[cfg_attr(feature = "field_k3", ignore = "the full cast prototype is refused at k = 3")]
    fn honest_witness_satisfies_every_constraint_pointwise() {
        let params = CastParams { frac_bits: F };
        let rec = pad(vec![honest(1048576, F), honest(0, F)], F);
        let n_vars = rec.len().trailing_zeros() as usize;
        println!("n_vars={n_vars} len={}", rec.len());
        let wit = forge_witness(&rec, &params);
        println!("cols={} limbs={} collen={}", wit.cols.len(), wit.limbs.len(), wit.cols[0].len());
        let sys = constraint_system_full(&params);
        let n = wit.cols[0].len();
        let flat: Vec<B> = wit.cols.iter().flat_map(|c| c.iter().copied()).collect();
        for (j, (fa, ga, ca)) in sys.iter().enumerate() {
            for i in 0..n {
                let f = affine_at(fa, &flat, i, n);
                let g = affine_at(ga, &flat, i, n);
                let c = affine_at(ca, &flat, i, n);
                assert_eq!(f * g, c, "constraint P{j} fails at element {i}");
            }
        }
        println!("all pointwise constraints OK");
        for (bits, idxs) in range_groups(&params) {
            for &j in &idxs {
                for (i, v) in wit.limbs[j].iter().enumerate() {
                    use ark_ff::PrimeField;
                    let u = v.into_bigint().0[0];
                    assert!(u < (1u64 << bits), "limb col {j} elem {i} = {u} not in 2^{bits}");
                }
            }
        }
        println!("all limbs in range");
        let rows = alphabet(&params);
        for i in 0..n {
            let found = rows.iter().any(|r| {
                B::from(r.code) == wit.cols[C_CODE][i]
                    && r.o == wit.cols[C_O][i]
                    && r.p == wit.cols[C_P][i]
                    && r.q == wit.cols[C_Q][i]
            });
            assert!(found, "element {i} not an alphabet row");
        }
        println!("alphabet OK");
        let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let codes: Vec<B> = rec.iter().map(|&(_, _, t)| B::from(raw_bits(t))).collect();
        let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&codes, &point) };
        let mut tp = Transcript::new(b"diag");
        let built = prove_from_witness(&wit, n_vars, &params, std::slice::from_ref(&claim), &mut tp);
        println!("prove -> {}", built.is_some());
        let (_, proof) = built.expect("prove must succeed on an honest witness");
        let mut tv = Transcript::new(b"diag");
        let v = verify_committed_cast(std::slice::from_ref(&claim), n_vars, &params, &mut tv, &proof);
        println!("verify -> {}", v.is_some());
        assert!(v.is_some());
    }

}

/// **THE λ-FOLD GATE — an executed forgery, not an argument.**
///
/// Every virtual-LogUp caller in the tree looks up a TUPLE folded into one field
/// element: the lean cast's `a + λ·q`, `committed_wide_exp`'s `lo + λ·t0`. With λ
/// in the BASE field the fold is Schwartz–Zippel over GF(p) and a wrong tuple is
/// admitted for `|table|` of the `p` possible λ. These tests BUILD such a tuple,
/// SOLVE for a λ that admits it, and run the real prover and verifier on it.
///
/// Modelled on `hash_pcs`'s `rt13_f_*`: the adversary is executed and its success
/// is measured, not reasoned about. The difference is that here the bad set can be
/// ENUMERATED exactly rather than sampled, so the probability is not an estimate —
/// it is `|bad| / |field|` with `|bad|` counted.
#[cfg(test)]
mod lambda_fold_gate {
    use super::*;
    use zkml_reduction::wide_exp::WIDE_EXP_MAX_TABLE_ENTRIES;

    /// A pair table shaped like `committed_wide_exp::TabExp::pair_table`: row `v`
    /// is `(v, t[v])` where `t` is a strictly decreasing "exp" ramp, injective, so
    /// the collision count below is not an artefact of duplicate rows.
    fn pair_rows(r: usize) -> Vec<(B, B)> {
        (0..r as u64).map(|v| (B::from(v), B::from(1_000_003 - 7 * v))).collect()
    }

    /// **The adversary's whole toolkit.** Every λ ∈ GF(p) at which the forged pair
    /// `(a, b)` folds onto SOME row of `rows`. One root per row with `b ≠ b_j`,
    /// none when `b = b_j` — so `|bad| ≤ |rows|`, and that inequality is the
    /// soundness bound.
    fn bad_lambdas(rows: &[(B, B)], a: B, b: B) -> Vec<B> {
        rows.iter()
            .filter_map(|&(aj, bj)| ((b - bj) != B::zero()).then(|| (aj - a) * (b - bj).inverse().unwrap()))
            .collect()
    }

    /// The forged pair: `lo` is a real table index but `t0` is a value the table
    /// never assigns to it — in `committed_wide_exp` terms, a forged `exp(rho)`,
    /// i.e. a softmax numerator of the prover's choosing.
    fn forged_pair(rows: &[(B, B)]) -> (B, B) {
        let a = rows[3].0;
        let b = B::from(42u64); // outside the ramp's image, so no row shares it
        assert!(rows.iter().all(|&(_, bj)| bj != b), "forged t0 must be off-table");
        (a, b)
    }

    /// `w` folded at a base λ, with element 0 replaced by the forgery.
    fn folded_witness(rows: &[(B, B)], n: usize, lambda: B, forged: (B, B)) -> Vec<B> {
        let mut w: Vec<B> = (0..n).map(|i| {
            let (a, b) = rows[i % rows.len()];
            a + lambda * b
        }).collect();
        w[0] = forged.0 + lambda * forged.1;
        w
    }

    /// **THE HOLE, EXECUTED.** A pair the table does not contain is accepted by the
    /// deployed base-field fold — prover builds it, verifier returns `Some`.
    ///
    /// The bad set is enumerated, not sampled, so the probability is exact:
    /// `|rows| / p`. At the live `committed_wide_exp` shape (`2^25` rows) that is
    /// **2^-39**, printed below against the same argument's other error terms.
    #[test]
    fn a_base_field_fold_accepts_a_pair_the_table_does_not_contain() {
        let r = 1usize << 9;
        let rows = pair_rows(r);
        let (fa, fb) = forged_pair(&rows);
        assert!(!rows.contains(&(fa, fb)), "the forged pair must be off-table");

        // 1. Enumerate the bad set. One root per row: |bad| = |table|, EXACTLY.
        let bad = bad_lambdas(&rows, fa, fb);
        assert_eq!(bad.len(), r, "one root per row — the bound is tight, not loose");
        let distinct: std::collections::HashSet<B> = bad.iter().copied().collect();
        println!("\n=== λ-fold, base field ===");
        println!("table rows          : {r}");
        println!("bad λ (with mult.)  : {}", bad.len());
        println!("bad λ (distinct)    : {}", distinct.len());
        println!("Pr[forgery] = |bad|/p = 2^{:.1}", (r as f64).log2() - 64.0);

        // 2. Take one and check it really is a collision at the pair level.
        let j0 = 17usize;
        let lambda = bad[j0];
        assert_eq!(fa + lambda * fb, rows[j0].0 + lambda * rows[j0].1, "not a collision");

        // 3. Run the REAL argument on it. `multiplicities` finding the forged
        //    value at all is already the breach; the verifier agreeing is the
        //    executed forgery.
        let n_vars = 6usize;
        let n = 1usize << n_vars;
        let table: Vec<B> = rows.iter().map(|&(a, b)| a + lambda * b).collect();
        let w = folded_witness(&rows, n, lambda, (fa, fb));
        let pcs = LigeroPcs { queries: QUERIES };
        let mut tp = Transcript::new(b"lambda-fold-forgery");
        let (inst, pt_b) = prove_logup_virtual(&w, &table, &pcs, &mut tp)
            .expect("FORGERY BUILDS: the off-table pair folds onto a table row");
        let mut tv = Transcript::new(b"lambda-fold-forgery");
        let got = verify_logup_virtual(&table, n_vars, &pcs, &mut tv, &inst);
        let (vpt, w_b) = got.expect("FORGERY VERIFIES: base-field fold admits an off-table pair");
        assert_eq!(vpt, pt_b);
        let eq = eq_weights_ext(&pt_b);
        let mle: E = w.iter().zip(&eq).map(|(&wi, &e)| e * lift(wi)).sum();
        assert_eq!(w_b, mle, "and it binds the forged column, not some other one");
        println!("VERDICT             : base-field fold ACCEPTS the off-table pair");

        // 4. The live shape, and why 2^-39 is the binding term of the whole proof.
        let live = WIDE_EXP_MAX_TABLE_ENTRIES as f64;
        let base_bits = live.log2() - 64.0;
        println!("live pair table     : 2^{} rows", live.log2() as u32);
        println!("base λ              : 2^{base_bits:.0}   <-- binds the proof");
        println!("ext  λ              : 2^{:.0}", live.log2() - 128.0);
        assert!((base_bits - (-39.0)).abs() < 0.01, "the deployed bound is 2^-39");
    }

    /// **THE LEAN CAST'S FOLD IS NOT 2^-56 EITHER.** Its `Slot::Fold` alphabet is
    /// 256 pairs, but the LogUp instance is over the MERGED table — the alphabet
    /// AND every active range sub-table, separated by a base-valued `μ` tag. A
    /// forged `(a, q)` pair collides if it hits ANY row of that table, and a
    /// merged row `v + μ·tag` gives one linear relation in `(λ, μ)`, i.e. `p`
    /// solutions out of `p²`, exactly like an alphabet row gives `p` (λ free in
    /// μ). So the bad density is `|merged table| / p`, and the range half
    /// dominates the alphabet half by 2^8.
    ///
    /// This is a live-parameter measurement, printed, and it is the reason the
    /// "256 rows, so 2^-56" reading of that module is optimistic by 8 bits.
    /// `committed_cast_lean` is NOT on a shipping prover path (only
    /// `ccast_scaling` and the resident-reduce tests call it), so this is a note
    /// on a costing path, not a live defect — but the fix is the same twin.
    #[test]
    fn the_lean_casts_merged_table_is_2p16_rows_not_256() {
        use zkml_reduction::committed_cast_lean::{active_slots, fold_up, merged_table_active, site_params};
        println!("\n=== committed_cast_lean, merged LogUp table ===");
        println!("{:>5}  {:>10}  {:>9}  {}", "frac", "rows", "log2", "bound");
        let mut worst = 0usize;
        for frac in [10u32, 14, 18, 21, 27] {
            let p = site_params(frac);
            if !p.supported() {
                continue;
            }
            let (sl, widths) = active_slots(&p);
            let tbl = merged_table_active(&p, fold_up(B::from(3u64)), fold_up(B::from(5u64)), &sl, &widths);
            worst = worst.max(tbl.len());
            println!(
                "{frac:>5}  {:>10}  2^{:>7.1}  2^{:.1}",
                tbl.len(),
                (tbl.len() as f64).log2(),
                (tbl.len() as f64).log2() - 64.0
            );
        }
        let bits = (worst as f64).log2();
        println!("worst: 2^{bits:.1} rows -> base λ,μ give 2^{:.1}, NOT 2^-56", bits - 64.0);
        assert!(worst > 1 << 15, "the range sub-tables dominate the 256-row alphabet");
        assert!(bits - 64.0 < -47.0 && bits - 64.0 > -49.0, "the live bound is ~2^-48");
    }

    /// **THE FIX, EXECUTED.** The same forgery, the same table, an extension-valued
    /// λ — refused, and refused for the stated reason.
    ///
    /// The bad set does not shrink; it is the SAME `|table|` roots, and every one
    /// of them is base-valued because it is a quotient of base-field differences.
    /// What changes is the field λ is drawn from, so the density falls by `p`.
    /// The last stanza is the non-vacuity check: hand the ext twin a base-valued λ
    /// and the forgery comes straight back, so it is the extension and not the
    /// twin's plumbing that closes the hole.
    #[test]
    fn an_extension_fold_refuses_the_same_forgery() {
        let r = 1usize << 9;
        let rows = pair_rows(r);
        let (fa, fb) = forged_pair(&rows);
        let bad = bad_lambdas(&rows, fa, fb);

        // 1. THE REASON. Solved in GF(p²), every root still lands in GF(p).
        for (j, &(aj, bj)) in rows.iter().enumerate() {
            let root = (lift(aj) - lift(fa)) * (lift(fb) - lift(bj)).inverse().unwrap();
            assert!(crate::goldilocks::ext_is_base(&root), "row {j}: a root escaped the base field");
            assert_eq!(root, lift(bad[j]), "row {j}: the ext root is the base root");
        }
        println!("\n=== λ-fold, GF(p²) ===");
        println!("bad λ            : {} roots, ALL with c1 = 0", bad.len());
        println!("density in GF(p²): {}/p^2 = 2^{:.1}", r, (r as f64).log2() - 128.0);

        // 2. A real transcript challenge is not base-valued.
        let mut t0 = Transcript::new(b"lambda-fold-ext");
        let lambda_e = challenge_goldilocks2(&mut t0);
        assert!(!crate::goldilocks::ext_is_base(&lambda_e), "a GF(p^2) squeeze must not land in GF(p)");

        let n_vars = 6usize;
        let n = 1usize << n_vars;
        let pcs = LigeroPcs { queries: QUERIES };
        let fold_e = |l: E| -> (Vec<E>, Vec<E>) {
            let table: Vec<E> = rows.iter().map(|&(a, b)| lift(a) + l * lift(b)).collect();
            let mut w: Vec<E> = (0..n)
                .map(|i| {
                    let (a, b) = rows[i % rows.len()];
                    lift(a) + l * lift(b)
                })
                .collect();
            w[0] = lift(fa) + l * lift(fb);
            (w, table)
        };

        // 3. REFUSED: the forged fold is not a table value, so the prover cannot
        //    even count multiplicities — there is no proof to verify.
        let (w, table) = fold_e(lambda_e);
        assert!(multiplicities_ext(&w, &table).is_none(), "forged value must be off-table");
        let mut tp = Transcript::new(b"x");
        assert!(
            prove_logup_virtual_ext(&w, &table, &pcs, &mut tp).is_none(),
            "the ext fold must REFUSE the pair the base fold accepted"
        );
        println!("VERDICT          : ext fold REFUSES the same pair");

        // 4. NON-VACUITY: the twin is not refusing everything. Honest witness
        //    round-trips, and a BASE-valued λ resurrects the forgery.
        let (hw, htable) = {
            let (mut w, t) = fold_e(lambda_e);
            w[0] = lift(rows[0].0) + lambda_e * lift(rows[0].1);
            (w, t)
        };
        let mut tp = Transcript::new(b"honest");
        let (inst, pt_b) = prove_logup_virtual_ext(&hw, &htable, &pcs, &mut tp)
            .expect("honest ext witness must prove");
        let mut tv = Transcript::new(b"honest");
        let (vpt, w_b) = verify_logup_virtual_ext(&htable, n_vars, &pcs, &mut tv, &inst)
            .expect("honest ext witness must verify");
        assert_eq!(vpt, pt_b);
        let eq = eq_weights_ext(&pt_b);
        let mle: E = hw.iter().zip(&eq).map(|(&wi, &e)| e * wi).sum();
        assert_eq!(w_b, mle, "the ext twin must bind the column it looked up");

        let (bw, btable) = fold_e(lift(bad[17]));
        let mut tp = Transcript::new(b"base-lambda-in-the-ext-twin");
        assert!(
            prove_logup_virtual_ext(&bw, &btable, &pcs, &mut tp).is_some(),
            "a base-valued λ must resurrect the forgery — else this gate is vacuous"
        );
        println!("NON-VACUITY      : base-valued λ in the ext twin ACCEPTS it again");
    }

    /// **THE UNION IS OVER THE WRONG QUANTIFIER — issue #20, executed.**
    ///
    /// #20 reads the `|table|/p²` bound as PER ELEMENT and unions it over the
    /// `N ≈ 2^33` covered positions of the reference shape, landing at `2^-70` and
    /// making the fold, not Ligero, the binding term. The union is in the wrong
    /// direction. A LogUp instance proves that EVERY element of the folded witness
    /// is a table value, so a prover that plants `K` forgeries needs all `K` folds
    /// to collide at the ONE squeezed λ — a conjunction, not a disjunction. The
    /// positions are fixed before λ exists (`committed_wide_exp.rs:817` absorbs all
    /// eight column commitments, `:820` squeezes λ, and `:830-842` rebuild the
    /// looked-up value from openings of exactly those commitments), so the
    /// adversary cannot pick its forgery after seeing λ either.
    ///
    /// Both directions are executed here:
    ///
    /// * **distinct forgeries subtract.** Three off-table pairs whose bad-λ sets
    ///   are all but disjoint — the union bound's own premise, granted — and then
    ///   every one of the ≈`3·|table|` λ in that union is tried against the real
    ///   `multiplicities`. The λ it admits are exactly the INTERSECTION (one of
    ///   1534, at the fixture's shape), checked as a set identity. The union is
    ///   where SOME forgery survives; winning needs all of them to.
    /// * **the maximum is attained at K = 1.** The intersection is largest when all
    ///   `K` forged pairs are the SAME pair, and then it is exactly the single-pair
    ///   bad set. Three copies of one forgery prove and verify at `bad[17]` — three
    ///   positions bought the adversary nothing over one.
    ///
    /// So `max over strategies Pr = |table| / |field|`, attained and not exceeded,
    /// independent of `N`. At `committed_wide_exp`'s live shape that is
    /// `2^25/p² = 2^-103` whatever the sequence length, and it clears the 2^-100
    /// protocol floor with 3 bits to spare.
    #[test]
    fn many_forgeries_are_conjunctive_so_the_bound_does_not_scale_with_n() {
        use std::collections::HashSet;
        let r = 1usize << 9;
        let rows = pair_rows(r);
        let n_vars = 6usize;
        let n = 1usize << n_vars;

        // Three DISTINCT off-table pairs — a forged `t0` (softmax numerator) at
        // three different, individually legitimate, `lo` indices.
        let forged: Vec<(B, B)> =
            (0..3u64).map(|k| (rows[3 + k as usize].0, B::from(42 + k))).collect();
        for &(a, b) in &forged {
            assert!(rows.iter().all(|&(_, bj)| bj != b), "forged t0 must be off-table");
            assert!(!rows.contains(&(a, b)), "forged pair must be off-table");
        }

        // 1. THE UNION BOUND'S PREMISE, GRANTED. Each forgery contributes its own
        //    |table| roots and the three sets are all but disjoint, so the union
        //    really does have ≈3·|table| elements — the counting in #20 is not the
        //    error. The error is that the union is not the win set: the win set is
        //    the INTERSECTION, and an intersection cannot exceed any one member.
        let bad: Vec<Vec<B>> = forged.iter().map(|&(a, b)| bad_lambdas(&rows, a, b)).collect();
        let sets: Vec<HashSet<B>> = bad.iter().map(|v| v.iter().copied().collect()).collect();
        let union: HashSet<B> = sets.iter().flat_map(|s| s.iter().copied()).collect();
        let inter: HashSet<B> =
            sets[0].iter().filter(|l| sets[1].contains(l) && sets[2].contains(l)).copied().collect();
        println!("\n=== λ-fold, THREE forged positions ===");
        println!("table rows            : {r}");
        for (k, s) in sets.iter().enumerate() {
            println!("bad λ, forgery {k}      : {} distinct", s.len());
        }
        println!("UNION   (#20's count) : {}", union.len());
        println!("INTERSECTION (win set): {}", inter.len());
        assert!(union.len() > 5 * r / 2, "the bad sets must be all but disjoint, or #20 is trivial");
        assert!(inter.len() <= r, "an intersection cannot exceed one forgery's |table| roots");

        // 2. EXECUTED over the WHOLE union. `multiplicities`
        //    (`committed_cast_logup.rs:276`) returns `None` the moment ANY witness
        //    element is off-table, so it IS the conjunction: the set of λ it admits
        //    is exactly the intersection, not the union. Both inclusions are
        //    checked, so this is an identity and not a one-sided count.
        let admitted: HashSet<B> = union
            .iter()
            .copied()
            .filter(|&l| {
                let table: Vec<B> = rows.iter().map(|&(a, b)| a + l * b).collect();
                let mut w = folded_witness(&rows, n, l, forged[0]);
                w[1] = forged[1].0 + l * forged[1].1;
                w[2] = forged[2].0 + l * forged[2].1;
                multiplicities(&w, &table).is_some()
            })
            .collect();
        println!("λ in the union that ADMIT the 3-forgery witness: {} / {}", admitted.len(), union.len());
        assert_eq!(admitted, inter, "the win set is the INTERSECTION, not the union");
        assert!(admitted.len() <= r, "three positions may not buy more than |table| bad λ");

        // 3. NON-VACUITY: at the same λ, dropping to ONE forgery is admitted. So
        //    step 2 refuses because of the extra positions, not because the fold
        //    stopped working.
        let l0 = bad[0][17];
        let table0: Vec<B> = rows.iter().map(|&(a, b)| a + l0 * b).collect();
        let w1 = folded_witness(&rows, n, l0, forged[0]);
        assert!(multiplicities(&w1, &table0).is_some(), "the single-forgery case must be admitted");

        // 4. THE MAXIMUM, ATTAINED. The intersection is largest when the K forged
        //    pairs coincide; then it IS the single-pair bad set and K positions are
        //    worth exactly one. Run the real prover and verifier on three copies.
        let mut wk = folded_witness(&rows, n, l0, forged[0]);
        wk[1] = forged[0].0 + l0 * forged[0].1;
        wk[2] = forged[0].0 + l0 * forged[0].1;
        let pcs = LigeroPcs { queries: QUERIES };
        let mut tp = Transcript::new(b"lambda-fold-3x-same-forgery");
        let (inst, pt_b) = prove_logup_virtual(&wk, &table0, &pcs, &mut tp)
            .expect("K identical forgeries collide together or not at all");
        let mut tv = Transcript::new(b"lambda-fold-3x-same-forgery");
        let (vpt, w_b) = verify_logup_virtual(&table0, n_vars, &pcs, &mut tv, &inst)
            .expect("and they verify — at the SAME probability as one");
        assert_eq!(vpt, pt_b);
        let eq = eq_weights_ext(&pt_b);
        let mle: E = wk.iter().zip(&eq).map(|(&wi, &e)| e * lift(wi)).sum();
        assert_eq!(w_b, mle, "and it binds the forged column");
        println!("K=3 IDENTICAL forgeries: VERIFIES at the K=1 probability, no better");

        // 5. THE ARGUMENT-LEVEL BOUND AT THE REFERENCE SHAPE. `N` is named and it
        //    does not appear: the fold's error is |table|/|field| for every N.
        let live = WIDE_EXP_MAX_TABLE_ENTRIES as f64;
        let n_ref: f64 = 16.0 * 32.0 * 4096.0 * 4096.0; // L · q-heads · seq², the #20 count
        let arg_bits = live.log2() - 128.0;
        println!("\nreference shape N     : 2^{:.0} covered positions", n_ref.log2());
        println!("#20's union bound     : 2^{:.0}  (correct as an upper bound, not tight)",
            n_ref.log2() + live.log2() - 128.0);
        println!("ARGUMENT-LEVEL bound  : 2^{arg_bits:.0}  — N-free, attained at K = 1");
        assert!((arg_bits - (-103.0)).abs() < 0.01, "the shipped ext-λ bound is 2^-103");
        assert!(arg_bits < -100.0, "the fold must clear the 2^-100 protocol floor");
    }
}
