//! **The VERIFIER half of the Ligero hash-based PCS — the TERMINAL binding every
//! proof in this repo anchors on.**
//!
//! `TCB_SPLIT_MAP.md` §5.2 puts this first in the remaining split, and the reason
//! is not size: a commit-nothing argument reduces every claim it makes to a
//! handful of polynomial openings, and this module is what decides whether an
//! opening is real. If it is wrong, nothing above it matters.
//!
//! What lives here is the auditor's side and the items BOTH sides must produce
//! bit-identically:
//!
//! * [`LigeroPcs`] (the public parameter `T = queries`), [`LigeroCommitment`]
//!   (a Merkle root), [`LigeroProof`] and [`LigeroProofExt`] (the wire objects);
//! * [`LigeroPcs::verify_base`] and [`LigeroPcs::verify_ext`];
//! * the Merkle leaf/pair hashes and [`verify_path`], the RS encode, the `eq`
//!   tensor weights, and — `S` by force — [`absorb_opening`],
//!   [`absorb_opening_ext`] and [`challenge_index`], which ARE the Fiat-Shamir
//!   image of an opening. The moment prover and verifier own separate copies of
//!   those three, the transcript can drift and nothing in the type system
//!   notices.
//!
//! What deliberately did NOT come across: `LigeroProverState`, `commit`, `open`,
//! `open_ext`, `RsEncoder`, `build_tree`, `merkle_path`, `colmajor_par` and every
//! `*_gpu` path. They stay in `zkml-proto` behind `hash_pcs::MultilinearPcsProve`, an
//! extension trait — the commit path is the sole reason that module still names
//! `crate::gpu_ntt`, and dragging it here would put a device driver in the
//! auditor's trusted computing base.

use crate::goldilocks::{Goldilocks, Ext};
use crate::transcript::Transcript;
use ark_ff::{BigInteger, FftField, PrimeField, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
use rayon::prelude::*;
// Keccak-256 (Ethereum-style padding) matches the GPU Merkle kernel
// (cuda/keccak_merkle.cu), so CPU-built and GPU-built roots are identical.
use sha3::{Digest, Keccak256};

/// eq(z, ·) weights, z[0] = LSB. A full tensor product, so it factors at any
/// prefix/suffix split -- what lets Ligero reshape the poly into a matrix.
pub use crate::goldilocks::eq_weights;

pub fn dot<F: PrimeField>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::zero(), |s, (x, y)| s + *x * *y)
}

/// **THE REFERENCE RS ENCODE.** Rate-1/2 Reed–Solomon: the size-`2m` DFT of the
/// zero-padded message, in natural order.
///
/// Kept as the definition `zkml_proto::hash_pcs::RsEncoder` is gated against —
/// see `the_precomputed_encoder_is_bit_exact_with_the_reference`. The commit path
/// no longer calls it; [`LigeroPcs::verify_base`] still does (once per opening, on
/// a single row, where the setup cost is the whole cost and there is nothing to
/// amortize it over).
pub fn rs_encode<F: FftField>(msg: &[F]) -> Vec<F> {
    let domain = Radix2EvaluationDomain::<F>::new(msg.len() * 2).unwrap();
    domain.fft(msg)
}

/// [`rs_encode`] with the codeword length given EXPLICITLY rather than implied by
/// the message length.
///
/// Needed because a hiding message ([`pad_len`]) is `m_cols + pad` long and is
/// still encoded over the SAME size-`n_enc = 2·m_cols` domain the commitment was
/// built on — the pad is spent on RATE, not on transform size, which is the whole
/// reason the mitigation is cheap. `rs_encode(msg)` is `rs_encode_to(msg,
/// 2·msg.len())`.
pub fn rs_encode_to<F: FftField>(msg: &[F], n_enc: usize) -> Vec<F> {
    assert!(msg.len() <= n_enc, "message ({}) longer than the codeword ({n_enc})", msg.len());
    let domain = Radix2EvaluationDomain::<F>::new(n_enc).unwrap();
    let mut m = msg.to_vec();
    m.resize(n_enc, F::zero());
    domain.fft(&m)
}

/// [`rs_encode_to`] for a GF(p²) message: `encode(v)[j] = P_v(gʲ)` at every
/// `j < n_enc`, the value [`horner_ext`] computes at one `j`.
///
/// Two BASE-field DFTs, one per coordinate, over the same
/// `Radix2EvaluationDomain::<Goldilocks>` (natural order) `verify_ext` takes
/// `gʲ` from. Exact because every twiddle is base: `gʲ·(a + b·X) = gʲ·a +
/// gʲ·b·X`, so `P_v(gʲ) = P_{v.c0}(gʲ) + P_{v.c1}(gʲ)·X`. Not `fft` over
/// `Goldilocks2` itself: it agrees today (ark-ff 0.6 lifts the base two-adic
/// root) but pays a full GF(p²) multiply per butterfly and rests the domain on
/// that library choice. Gated by
/// `the_encoded_row_agrees_with_horner_at_every_query`.
pub fn rs_encode_ext_to(v: &[Ext], n_enc: usize) -> Vec<Ext> {
    use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE};
    use rayon::prelude::*;
    let enc: Vec<Vec<Goldilocks>> = (0..EXT_DEGREE)
        .into_par_iter()
        .map(|i| rs_encode_to(&v.iter().map(|e| ext_coords(e)[i]).collect::<Vec<_>>(), n_enc))
        .collect();
    (0..enc[0].len()).map(|j| ext_from_coords(core::array::from_fn(|i| enc[i][j]))).collect()
}

/// **THE HIDING PAD — the channel-C mitigation.** How many uniformly random
/// coefficients each message row carries past its `m_cols` real ones.
///
/// A function of `(n_vars, queries)`, both PUBLIC, and of `hide` — a property of
/// THIS COMMITMENT, not of the process. Zero when hiding is off.
///
/// # Where `hide` comes from, and why it is not an environment variable
///
/// It used to be `pcs_hiding()`: one `ZKML_PCS_HIDE` read once per process, with
/// a thread-local override for the tests. That was unshippable for two reasons,
/// and the second is why this signature changed rather than just moving the read.
///
/// * **An out-of-process auditor learned the pad from its own environment
///   rather than from the proof.** A hiding proof and a non-hiding auditor
///   disagree about `v.len()` and the auditor refuses — a clean failure, not a
///   forgery, but a real gap. The bit now travels as
///   `zkml_verifier::sound_inference::HidingPolicy` on `SoundInferenceStatement`,
///   and the auditor DERIVES this argument from it
///   (`crate::verifier_boundary::verify_sound_inference_layers`).
/// * **One global bit cannot say what has to be said.** Hiding and the auditor's
///   expectation channel are mutually exclusive ON THE SAME COMMITMENT, by
///   definition: an expectation works by RECOGNISING a re-derived root, and a
///   hiding commitment absorbs fresh OS entropy so it cannot be recognised. The
///   resolution is per-commitment — hide what is private, leave recognisable
///   what the auditor must pin — which a process-wide flag cannot express. See
///   `HidingPolicy` and `LIGERO_HIDING_STATUS.md`.
///
/// **The prover is still free to choose its own policy from its own
/// environment**; that was never the defect. What the verifier may not do is
/// learn the shape of the object it is checking from anywhere but the statement.
///
/// # The prover cannot widen the pad
///
/// `hide` is a BIT, not a width. The width is this function, of the public
/// `(n_vars, T)`, so a prover that declares hiding gets exactly `K*T` (capped)
/// and a `v` of any other length is refused by the `v.len()` equality in
/// [`LigeroPcs::verify_base`] / `verify_ext`. What declaring hiding DOES buy a
/// prover is a worse rate and so fewer conjecture-free bits
/// ([`pcs_soundness_bits`]), which is why both verifiers re-price the declared
/// shape against [`MIN_SOUNDNESS_BITS`] instead of trusting that `T` was chosen
/// for it.
///
/// # What the pad DOES hand the prover, and why it is priced rather than closed
///
/// The pad is the only prover-chosen entropy that reaches the transcript: it
/// enters `v`, and `v` is absorbed BEFORE the query squeeze, so redrawing it
/// redraws the whole query set. That is ordinary Fiat–Shamir grinding, accounted
/// for the ordinary way — `2^k` redraws cost `2^k` full commit+open rounds and
/// buy `k` of the [`MIN_SOUNDNESS_BITS`]. It is NOT the shape of the deleted
/// `transcript_label` field, where four labels gave four accepted proofs of four
/// different claims: that handle re-seeded the stream for a prover doing no other
/// work. Unchanged by this signature, and noted here because per-commitment
/// hiding is what lets a SHIPPED proof reach the padded arm at all.
///
/// # Why a pad closes the channel and re-committing does not
///
/// The code is non-systematic COEFFICIENT form ([`rs_encode`]), so a row of
/// `m_cols` message symbols is a polynomial of degree `m_cols − 1` and any
/// `m_cols` of its `n_enc = 2·m_cols` evaluations determine it. An opening
/// discloses `T` of them verbatim, the query set is fresh per proof, and the
/// commitment is deterministic — so positions ACCUMULATE and the tensor falls in
/// ⌈`n_enc`·ln2/`T`⌉ honest proofs (24 at `n_vars = 17`, 754 at the unembedding;
/// `zkml_proto::hash_pcs::tests::channel_c_*` executes this).
///
/// With `pad` uniform coefficients appended, any set of `pad` codeword positions
/// is uniformly distributed and independent of the message — for any candidate
/// message there is a pad making those positions come out as observed. So `k`
/// proofs against ONE commitment leak nothing iff `k·T <= pad`. Two ways to
/// satisfy that:
///
/// * **`pad >= k·T` against a fixed commitment** — a LIFETIME CAP on how many
///   proofs a commitment may serve, and `pad` is bounded by `n_enc − m_cols =
///   m_cols`, so `k` is bounded too. Its own accounting, a counter that must be
///   persisted, and a re-commit schedule.
/// * **`pad >= T` with FRESH randomness per commitment** — `k = 1`, unbounded
///   proofs. Each proof's `T` observations are of an INDEPENDENT codeword, so
///   `j` proofs give `j·T` equations in `m_cols + j·pad` unknowns and the system
///   is never determined.
///
/// **The second is what this implements**, because it is strictly simpler and
/// because it is nearly free where the first is not: the pad does not move the
/// FFT size, the leaf count or the tree depth, so `setup.commit` costs the same
/// per commitment. What it costs is the AMORTIZATION — a commitment may serve one
/// proof, so `setup.commit` can no longer be booked at ~0 per token.
///
/// # The cap, and what it means
///
/// `min(queries, m_cols/2)` — not `queries` flat. The pad is spent on rate
/// (`ρ = (m_cols + pad)/n_enc`), so an unbounded pad drives the code's distance to
/// zero; at `m_cols/2` the rate is capped at 3/4. Every SHIPPED width is far above
/// that cap and gets the full `pad = T` (gated by
/// `shipped_shapes_clear_100_bits_in_both_modes`); the cap only binds on unit-test
/// widths, where hiding is not a promise anyway.
///
/// # And no pad at all below the protocol floor
///
/// `queries < MIN_PCS_QUERIES` is not a shipped parameter set — an auditor
/// refuses such a proof on `shape_ok` before it reaches any arithmetic — so there
/// is no promise to keep and the pad is 0. Not a convenience: a pad at `T = 40`
/// masks 40 positions of a proof nobody may verify, while making every
/// argument-level unit test non-deterministic (the pad enters `v`, and `v` is
/// absorbed BEFORE the query squeeze, so every challenge downstream moves) and
/// costing them their bit-exactness references for nothing. MEASURED: this
/// clause alone takes a hiding-on `--workspace --lib` from 310 failures to 158.
///
/// It also makes `pad > 0` IMPLY a shipped `T`, which is what retires the
/// separate "a padded opening declaring the unpadded `T`" clause the verifiers
/// used to carry: a prover cannot build such a proof through this function, and
/// a prover that builds one by hand is refused by the `v.len()` equality because
/// the auditor derives `pad = 0` for a sub-floor `T`. Gated by
/// `zkml_proto::hash_pcs::tests::a_padded_opening_at_the_unpadded_t_is_refused`.
pub fn pad_len(n_vars: usize, queries: usize, hide: bool) -> usize {
    if hide && queries >= zkml_verifier::sound_inference::MIN_PCS_QUERIES {
        hiding_pad_len(n_vars, queries)
    } else {
        0
    }
}

/// **THE CONJECTURE-FREE FLOOR A SHIPPED OPENING MUST CLEAR**, in bits.
///
/// [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES) is the
/// `T` side of the same promise and `K_MAX_OPENINGS` derives the pair
/// `(K, T) = (6, 342)` so that the PADDED arm still clears this. Spelled as its
/// own constant because, with the pad now declared per commitment, the two are
/// no longer pinned to each other by construction: a proof may declare hiding at
/// a `T` that was only ever priced unpadded, which is the shape of the hole
/// [`LigeroPcs::shipped`]'s doc records (declare 241, ship padded, be accepted at
/// 93.27 bits). Both verifiers re-price rather than assume — see
/// [`LigeroPcs::verify_base`].
pub const MIN_SOUNDNESS_BITS: f64 = 100.0;

/// **A COMMITMENT THAT DECLARES HIDING MUST ACTUALLY GET IT.** `true` if `hide`
/// is a promise this shape can keep; both verifiers refuse the opening otherwise.
///
/// Nothing to check when `hide` is false — an unpadded opening is today's
/// protocol and its floor is `pcs_queries >= MIN_PCS_QUERIES`, enforced once, in
/// `SoundInferenceStatement::shape_ok`.
///
/// When `hide` is true there are two ways the promise lapses, and BOTH used to
/// lapse silently:
///
/// * **`T` below the shipped floor** — [`pad_len`] declines to pad there, so the
///   declaration buys a pad of zero. That is the "declare 241, ship padded" hole
///   in [`LigeroPcs::shipped`]'s doc with the sign flipped: with the pad
///   declared per commitment, `T` and the pad are no longer pinned to each other
///   by a single constructor, so the auditor has to re-price.
/// * **A tensor too small for the pad** — [`lc_split`] has no legal split below
///   `n_vars = 13` at the shipped parameters, falls back to the byte optimum, and
///   [`hiding_pad_len`]'s `m_cols/2` cap then truncates the pad below `K·T`. The
///   commitment verifies perfectly well and masks fewer than `K` openings. The
///   pad is spent on the code's RATE, so a truncated pad is also a soundness
///   loss, and [`pcs_soundness_bits`] sees both failures at once: at `n_vars = 12`
///   and `T = 342` the padded arm is worth 65.9 bits, not 100.
///
/// Both are checked, and the second does NOT subsume the first: at `T = 241` a
/// hiding declaration gets a pad of zero and the UNPADDED shape is worth exactly
/// 100.0 bits, so a bits-only predicate accepts it — a commitment that declares
/// hiding, hides nothing, and passes. Measured; it is what the first draft of this
/// function did.
pub fn hiding_is_a_promise_here(n_vars: usize, queries: usize, hide: bool) -> bool {
    if !hide {
        return true;
    }
    let pad = pad_len(n_vars, queries, true);
    // THE FULL `K·T`, not merely "some pad": the promise `k·T <= pad` is what
    // [`K_MAX_OPENINGS`] means, and a truncated pad masks fewer openings than the
    // commitment is allowed to serve.
    pad == K_MAX_OPENINGS * queries
        && pcs_soundness_bits(n_vars, queries, pad) >= MIN_SOUNDNESS_BITS
}

/// [`pad_len`] as a PURE function of the shape — what the pad would be if hiding
/// were on. Exists so the soundness gate can price both arms in one process.
pub fn hiding_pad_len(n_vars: usize, queries: usize) -> usize {
    let m_cols = 1usize << lc_split(n_vars, queries);
    (K_MAX_OPENINGS * queries).min(m_cols / 2)
}

/// **The conjecture-free soundness of one Ligero opening, in bits**, at the shape
/// `(n_vars, queries)` and its [`pad_len`].
///
/// `pad` is passed rather than read from [`pad_len`] so that both arms can be
/// priced in one process — a soundness gate has to quote the hiding arm's bits
/// whether or not anything in the run is hiding.
///
/// The two error terms of
/// [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES), restated
/// as a function of the RATE rather than pinned at 1/2, which is what the pad
/// makes necessary:
///
/// * **(A) proximity**, unique-decoding radius `d/2` — the only row that needs no
///   proximity theorem past the MDS distance and the only one that survives this
///   implementation's TENSOR combination unconditionally. Per-query miss
///   `1 − δ/2 = (1+ρ)/2`.
/// * **(B) consistency** — a forged row-combination differs by a nonzero codeword
///   of the PADDED code, which vanishes on at most `m_cols + pad − 1` positions.
///
/// The shipped error is the max of the two, so the bits are the min. At `pad = 0`
/// this reproduces the constant's own table exactly: `241 · log2(2/1.5) = 100.0`.
pub fn pcs_soundness_bits(n_vars: usize, queries: usize, pad: usize) -> f64 {
    let m_cols = 1usize << lc_split(n_vars, queries);
    let n_enc = 2.0 * m_cols as f64;
    let msg = (m_cols + pad) as f64;
    let rho = msg / n_enc;
    let t = queries as f64;
    let bits_a = t * (2.0 / (1.0 + rho)).log2();
    let bits_b = t * (n_enc / (msg - 1.0).max(1.0)).log2();
    bits_a.min(bits_b)
}

/// **THE LIGERO LEAF.** Keccak-256 over a column's field elements in their
/// canonical little-endian limb encoding.
///
/// # The allocation that was here
///
/// The body used to be `h.update(x.into_bigint().to_bytes_le())` — one HEAP
/// ALLOCATION per element, discarded immediately, over `T·m_rows` elements per
/// opening on the verify path and the whole codeword on the commit path. It was
/// costed at 1.4 × 10¹⁰ guest cycles per verify, 17 % of the wrapper's floor.
///
/// It is the same defect [`crate::transcript::encode_fe`] already removed from
/// the transcript's per-element absorb, and it takes the same fix: stage the
/// limbs in a stack buffer sized by the field and reuse it. `BigInt<N>`'s
/// `to_bytes_le` writes exactly `8·N` bytes, LE limb by LE limb, which is
/// precisely what `encode_fe` writes — so the Keccak PREIMAGE is byte-identical
/// and every Merkle root, every CPU↔CUDA root agreement and every proof is
/// unchanged. Gated by `tests::the_leaf_hash_preimage_is_unchanged`.
pub fn hash_col<F: PrimeField>(col: &[F]) -> [u8; 32] {
    // The census counter: one element hashed WAS one heap allocation, so this is
    // the count of allocations the stack buffer below deletes. Read by
    // `zkml_proto::verifier_boundary::f64_census`; a no-op unless `ZKML_PROFILE=1`.
    crate::profile::hist("hash_col.elems", 0, col.len() as u128);
    let mut h = Keccak256::new();
    let w = crate::transcript::fe_bytes::<F>();
    let mut buf = [0u8; crate::transcript::MAX_FE_BYTES];
    for x in col {
        crate::transcript::encode_fe(x, &mut buf[..w]);
        h.update(&buf[..w]);
    }
    h.finalize().into()
}

pub fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}

pub fn verify_path(mut h: [u8; 32], mut idx: usize, path: &[[u8; 32]], root: &[u8; 32]) -> bool {
    for s in path {
        h = if idx & 1 == 0 { hash_pair(&h, s) } else { hash_pair(s, &h) };
        idx >>= 1;
    }
    &h == root
}

/// Absorb the row-combination `v` a Ligero opening claims, BEFORE the query
/// indices are squeezed.
///
/// This is what binds the opening, and leaving it out is fatal. The query set is
/// drawn from the transcript; if only the Merkle ROOT has been absorbed, that set
/// is a function of the COMMITMENT ALONE and is therefore fixed at commit time —
/// known to the prover before it chooses `v`. It can then take the degree-`|Q|`
/// polynomial `d(X) = prod_{j in Q} (X - g^j)`, whose RS encoding vanishes at
/// exactly the queried positions, and submit `v' = v + c·d` for any `c`. Every
/// column check, Merkle path and consistency check still passes — the queried
/// positions are untouched — while `<v', eq_col>` is ANY value the prover wants.
/// At real weight dims (n_vars = 24 => m_cols = 4096, 40 queries) the space of
/// such `d` is ~4055-dimensional, so this is not a probabilistic attack, it is a
/// linear-algebra one. It was demonstrated by execution.
///
/// Absorbing `v` (and hence the claimed value, which is a public function of `v`
/// and the point) first makes the query set depend on the opening being claimed,
/// which is the property the Ligero proximity argument assumes.
pub fn absorb_opening<F: PrimeField>(t: &mut Transcript, v: &[F]) {
    t.absorb_field_elements(v);
}

/// [`absorb_opening`] for a GF(p²) row-combination — both coordinates, so the
/// whole claimed opening is fixed before the query set is drawn.
pub fn absorb_opening_ext(t: &mut Transcript, v: &[Ext]) {
    t.absorb_ext_slice(v);
}

/// **THE MASK ROW'S FIAT–SHAMIR STEP — channel B** (`HIDING_PCS_SPIKE.md`
/// §3.1(ii), corrected here). For a HIDING commitment only. Absorbs the mask
/// root, then the CLAIMED VALUE, and squeezes the blend `ρ ∈ GF(p²)` — all after
/// the commitment root and BEFORE `v'` is absorbed and the queries are drawn.
///
/// # The channel
///
/// An opening ships the combined row `v = eq_row(z)ᵀ·M` in the clear. The
/// hiding pad (`pad_len`) only APPENDS columns to it, so `v[..m_cols]` is a
/// public linear functional of every column of the tensor, and `⌈m_rows/2⌉`
/// honest openings of fresh hiding commitments recover the tensor bit-exactly
/// (`zkml_proto::hash_pcs::tests::channel_b_*`; 32 proofs for the fused Wk/Wv).
///
/// # The construction, as built
///
/// After the point `z` is fixed (so `eq_col`, `eq_row` are known) the prover
/// draws a mask row `r ∈ GF(p²)^{m_cols+pad}` UNIFORM on the hyperplane
/// `⟨eq_col, r[..m_cols]⟩ = 0` (fresh OS entropy, per opening), RS-encodes it
/// over the commitment's own `n_enc` domain, Merkle-commits the `n_enc` symbols
/// ([`hash_mask_leaf`]) and absorbs that root; the claimed value is absorbed;
/// `ρ` is squeezed; the prover ships `v' = ρ·v + r` and, at every queried `j`,
/// `Enc(r)[j]` with its path. The verifier checks `⟨eq_col, v'[..m_cols]⟩ =
/// ρ·value` and, per query, `Enc(v')[j] = ρ·eq_rowᵀ·col_j + Enc(r)[j]`.
///
/// # Privacy — what `v'` reveals
///
/// `r` is uniform on `eq_col^⊥`, so `v' = ρ·v + r` is uniform on the affine
/// hyperplane `{x : ⟨eq_col, x[..m_cols]⟩ = ρ·value}`, which is a function of
/// PUBLIC data (`ρ`, `value`) alone: `v'` reveals exactly the value. The `T`
/// mask symbols are `Enc(r)[j] = Enc(v')[j] − ρ·eq_rowᵀ·col_j`, a function of
/// `v'` and the queried columns the observer already has, so they add nothing;
/// and the queried columns themselves are simulatable by the PAD's argument
/// (channel C, `pad_len`), which this does not replace. A simulator draws `v'`
/// on the hyperplane, the `T` columns uniformly, sets each mask symbol by the
/// identity above and roots a tree over them. `r` is fresh per opening, so the
/// mask needs no pad of its own and `K_MAX_OPENINGS` is unchanged: the `k ≤ K`
/// rule is about the columns of ONE codeword being served `k·T` times, and each
/// opening's mask is a different codeword.
///
/// **Not covered:** channel C (the pad's job, `k ≤ K` still required), the
/// value itself, the shape channels, and every channel outside the PCS.
///
/// # Soundness — and why §3.1(ii) as written is NOT sound
///
/// The spike's mask row has no `ρ`: `v' = v + r`, checked as `⟨eq_col, v'⟩ =
/// value`. But `eq_col` is KNOWN to the prover when `r` is drawn — that is the
/// whole reason the mask cannot be pre-committed — and the verifier never sees
/// `r`, so it cannot check `⟨eq_col, r⟩ = 0`. A prover draws `r` with
/// `⟨eq_col, r⟩ = δ`, commits its honest encoding, and the verifier reads
/// `value + δ` for any `δ` it likes: a wrong-output-VERIFIES, and the
/// mitigation would have installed it. Executed as
/// `zkml_proto::hash_pcs::tests::the_spikes_mask_row_without_rho_accepts_a_shifted_value`.
///
/// The repair is AHIV17's own linear-test structure (Ames–Hazay–Ishai–
/// Venkitasubramaniam 2017, §4, the zero-knowledge linear test): the mask is
/// bound BEFORE a random blend, so its inner product `s = ⟨eq_col, r⟩` is a
/// fixed field element by the time `ρ` exists. Consistency at the `T` queries
/// forces (the affine variant of the Ligero proximity argument, the committed
/// matrix's rows with random coefficients `ρ·eq_row` plus one committed row
/// with coefficient `1`; two accepting points cancel the fixed row, so the
/// matrix's proximity follows as today and the mask row's from either point)
/// `v' = ρ·v + r` as messages, hence `⟨eq_col, v'⟩ = ρ·M(z) + s`. The check
/// passes iff `ρ·(value − M(z)) = s`: for `value ≠ M(z)` and `s` fixed, exactly
/// one `ρ` in `|GF(p²)| ≈ 2^128`. The value is absorbed before `ρ` for the same
/// reason — without it, the prover reads `ρ` and then CLAIMS `M(z) + s/ρ`,
/// which is the same break one step later (`..._the_claim_is_bound_before_rho`
/// in the same test module). The query soundness is the existing `T`-query
/// argument over the codeword `ρ·eq_rowᵀC + Enc(r)`, unchanged in `T`.
///
/// Grinding (spike §8.3): choosing `r` after `z` is a fresh prover-side handle
/// on the transcript, but every use of it costs at least one absorb and `T`
/// squeezes — the floor `rt13_f_the_query_set_can_be_ground...` already prices
/// at the exponent — and here also an `n_enc`-symbol encode and tree. Nothing
/// gets cheaper than what was priced.
///
/// **Open commitments never call this.** `ρ = 1`, nothing is absorbed, and the
/// opening's bytes and transcript are those of v16 — the six
/// `fs_transcript_fingerprint_golden*` are the gate.
pub fn absorb_mask_root_and_claim(
    t: &mut Transcript,
    mask_root: &[u8; 32],
    value: Ext,
) -> Ext {
    t.absorb_bytes(mask_root);
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&value));
    crate::goldilocks::challenge_goldilocks2(t)
}

/// Leaf of the mask tree: one GF(p²) codeword symbol, hashed as the two-element
/// base column `[c0, c1]` so [`hash_col`] and [`verify_path`] serve both trees.
pub fn hash_mask_leaf(e: &Ext) -> [u8; 32] {
    hash_col(&crate::goldilocks::ext_coords(e))
}

pub fn challenge_index<F: PrimeField>(t: &mut Transcript, n: usize) -> usize {
    let f: F = t.challenge_field_element();
    (f.into_bigint().as_ref()[0] as usize) % n
}

pub use crate::goldilocks::lift as lift2;

/// eq(z, ·) weights over GF(p²), z[0] = LSB (matches the base [`eq_weights`]).
pub use crate::goldilocks::eq_weights as eq_weights_gl2;

/// Horner evaluation of the polynomial with GF(p²) coefficients `coeffs` at a
/// BASE point `x` — i.e. `encode(coeffs)[j]` for `x = gʲ`, since RS-encode(msg)
/// evaluates the coeff-poly `msg` over the domain (`fft` output `[j] = P(gʲ)`).
pub fn horner_ext(coeffs: &[Ext], x: Goldilocks) -> Ext {
    let xe = lift2(x);
    coeffs.iter().rev().fold(Ext::zero(), |acc, &c| acc * xe + c)
}

/// The row/column split of the Ligero matrix: `m_cols = 2^lc`,
/// `m_rows = 2^(n_vars − lc)`.
///
/// **A function of `(n_vars, queries)`, both PUBLIC, and of nothing else.** The
/// verifier derives it exactly as the prover does; it is never read off a proof
/// (see [`FS-ordering`](crate::hash_pcs::LigeroPcs::verify_base) — anything the
/// verifier is handed rather than derives is the defect class this avoids).
///
/// The protocol used to use the balanced `n_vars / 2`, which is NOT size-optimal.
/// An opening pays, in bytes:
///
/// - `8 · T · m_rows` for the `T` queried codeword columns (base elements), and
/// - `16 · m_cols` for the row-combination `v` (GF(p²) elements).
///
/// At `T = 40` that is a 20:1 cost asymmetry the balanced split ignores.
/// Minimising `16·2^lc + 8·T·2^(n_vars−lc)` gives the continuous optimum
/// `lc = (n_vars + log₂(T/2)) / 2`, and the cost grows as `√T` rather than `T`
/// once the split moves with it — which is why raising the soundness parameter
/// is not a byte tax. See [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`]
/// for what `T` buys.
///
/// Implemented as a direct integer minimisation rather than the closed form:
/// `lc` must be *bit-identical* between prover and verifier, and `f64::log2` is
/// not a value the protocol should depend on. 30 iterations of integer
/// arithmetic also state the cost model in the code instead of in a comment.
pub fn lc_split(n_vars: usize, queries: usize) -> usize {
    // Cost in units of 8 B: `2·m_cols` for the GF(p²) row-combination, plus
    // `T·m_rows` for the queried base columns. Merkle paths are under 1% of an
    // opening (MEASURED) and are omitted — they would only push `lc` the same way.
    let byte_cost = |lc: &usize| (2u128 << lc) + (queries as u128) * (1u128 << (n_vars - lc));
    // **AND IT MUST LEAVE ROOM FOR THE PAD.** [`hiding_pad_len`] is capped at
    // `m_cols/2` — past that the rate exceeds 3/4 and the code's distance
    // collapses — so a split chosen on bytes ALONE can leave no room for
    // `K_MAX_OPENINGS·T` coefficients and silently truncate the pad below what a
    // single opening reveals, i.e. hide nothing. Filtering the candidates is
    // integer-only, which matters: `lc` must be bit-identical between prover and
    // verifier and `f64::log2` is not a value the protocol may depend on.
    //
    // **A PURE FUNCTION OF `(n_vars, queries)`, and that is load-bearing.**
    // Deliberately NOT a function of the hiding bit, even though the pad it makes
    // room for is. `lc_split` has 36 call sites across the two `hash_pcs`
    // modules, several inside rayon regions; when the bit was an ambient
    // thread-local a flag-dependent split would have let prover and verifier — or
    // two halves of one commit — disagree about the matrix shape depending on
    // which thread ran, silently. The bit is a per-commitment VALUE now
    // ([`LigeroCommitment::hide`]) rather than an ambient read, but the rule
    // stands for a second reason that outlives the thread-local: the matrix
    // shape is what the Merkle tree is built over, so a hidden and an open
    // commitment of the same tensor must still be the same shape, or the two
    // cases stop being comparable at all. The unpadded arm pays a slightly larger
    // `lc` for that.
    let need = K_MAX_OPENINGS * queries;
    (0..=n_vars)
        .filter(|&lc| queries < MIN_SHIPPED_QUERIES || (1usize << lc) / 2 >= need)
        .min_by_key(byte_cost)
        // No legal split: the tensor is smaller than the pad it would need
        // (`n_vars < 13` at the shipped parameters). Fall back to the byte
        // optimum; the pad then caps and the hiding promise LAPSES for that
        // commitment. Stated, not hidden — `the_hiding_pad_is_never_capped_at_a_shipped_width`
        // asserts it never happens at a width the model actually commits.
        .unwrap_or_else(|| (0..=n_vars).min_by_key(byte_cost).unwrap_or(0))
}

/// **HOW MANY TIMES ONE COMMITMENT MAY BE OPENED.** The pad is `K·T` wide, and
/// [`pad_len`] closes the queried-column channel iff `k·T <= pad`.
///
/// `k = 1` was the original design and it is FALSE of this tree.
/// `logup::prove_committed_lookup_core` opens `h0`, `h1`, `o` and `v` at two
/// points each in one proof; `committed_requant::prove_from_witness` reaches
/// `committed_cast::prove_logup_virtual_ext` twice, and it is on the INFERENCE
/// path via `resident::attn::sound::requant_arm`. MEASURED by instrumenting
/// `LigeroProverState::charge_open` over `--workspace --lib`: the maximum is 5.
///
/// **6 and not 5, because the constrained split above is NOT monotone in `K`.**
/// At `K = 5` the byte-optimal legal `lc` at `n_vars = 17` is 12, whose
/// `m_cols/2` barely admits the pad and leaves the rate at 0.71, so `T` would
/// have to be 410. Demanding room for 6 forces `lc = 13` and `T = 342`
/// suffices — asking for more pad buys a better rate. Re-derived against this
/// exact `lc_split`, summed over the six shipped widths, against `T = 241`
/// unpadded:
///
/// | `K` | `T` | opening bytes | verify work |
/// |---|---|---|---|
/// | 4 | 513 | 1.427× | 4.374× |
/// | 5 | 410 | 1.281× | 3.248× |
/// | **6** | **342** | **1.185×** | **2.709×** |
/// | 7 | 370 | 1.230× | 2.953× |
///
/// **This is not a cost/benefit call.** The two privacy mechanisms are mutually
/// exclusive without it: committed arguments close the activation reveals but
/// open a commitment more than once, which is exactly what makes a `K = 1` pad
/// impossible — so the work that closes the reveals is what keeps the Ligero
/// extraction channel open. Committed arguments alone leave the checkpoint 100%
/// recoverable through channel C (754 proofs at the unembedding, 24 at the
/// attention projections); hiding alone leaves the activation reveals at 79%.
/// `K = 6` is the precondition for weight privacy existing at all.
pub const K_MAX_OPENINGS: usize = 6;

/// The `T` at or above which a parameter set is a SHIPPED one, and therefore the
/// point at which [`lc_split`] starts reserving room for the pad.
///
/// Spelled here rather than read from
/// [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES) because
/// they are the same number and must stay so — `the_shipped_floor_is_the_split_threshold`
/// asserts it — but `lc_split` is on the hot path of every opening and a
/// cross-crate constant read here would invite someone to make it a function.
const MIN_SHIPPED_QUERIES: usize = 342;

/// The Ligero public parameter set. `queries` is `T`, the soundness parameter —
/// PUBLIC, and never read off a proof (see [`LigeroPcs::verify_base`]).
pub struct LigeroPcs {
    pub queries: usize,
}

impl LigeroPcs {
    /// **The shipped parameter set — the only `T` a production prover may use.**
    ///
    /// Every producer whose output is checked against an auditor's `pcs_queries`
    /// floor must construct through here, so the prover's `T` and the floor are
    /// literally the same constant and cannot drift. Before this existed, ~180
    /// sites wrote the literal `40` and the floor was a separate constant that
    /// merely happened to agree with them.
    ///
    /// Unit tests of individual arguments deliberately keep their own small `T`:
    /// there the query count is a test parameter, not a shipped promise.
    ///
    /// # `T` IS 342, AND IT DOES NOT MOVE WITH THE HIDING FLAG
    ///
    /// [`pad_len`] spends its pad on the code's RATE, and the conjecture-free
    /// proximity term is `(1+rho)/2` per query, so a padded opening buys fewer
    /// bits at the same `T`. [`K_MAX_OPENINGS`] derives the pair
    /// `(K, T) = (6, 342)`.
    ///
    /// **This used to branch on [`pcs_hiding`], and that was a live hole** —
    /// the auditor's floor was a fixed 241 while `pcs_queries` is prover-written
    /// and reaches `LigeroPcs` unfiltered, so a prover could declare `241`, ship
    /// a PADDED proof, and be accepted at 93.27 bits under a floor promising
    /// 100. The prover's `T` and the auditor's floor are now the SAME CONSTANT,
    /// which is the drift this constructor exists to prevent.
    pub fn shipped() -> Self {
        LigeroPcs { queries: zkml_verifier::sound_inference::MIN_PCS_QUERIES }
    }
}

/// Retained spelling of the shipped `T` for call sites that mean "the padded
/// parameter set" specifically. Identical to
/// [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES) — there
/// is only one `T` now — and gated as such by
/// `the_shipped_floor_is_the_split_threshold`.
pub const HIDING_PCS_QUERIES: usize = 342;

/// A Ligero commitment: a Merkle root, **and whether this particular commitment
/// carries a hiding pad**.
///
/// # Why the bit lives here and not on [`LigeroPcs`]
///
/// The decision is per COMMITMENT, not per parameter set: the three cases the
/// privacy programme has to express are "open weights + public prompt" (nothing
/// hidden — what ships), "private prompt" (`x0` hidden, weights recognisable so
/// the auditor can still pin WHICH MODEL RAN) and "closed weights" (weights
/// hidden). One `LigeroPcs` is threaded through a whole-model verify by
/// reference and reaches every opening, so a bit on it could not tell those
/// apart; a commitment object is already per tensor and already travels to all
/// 35 `verify_ext` sites on the sound-inference path, next to the point and the
/// opening.
///
/// # Who sets it, on each side
///
/// * **Prover** — [`MultilinearPcs::commit`](../../zkml_proto/hash_pcs/trait.MultilinearPcs.html)
///   sets it from the pad it actually drew, so the object cannot claim one thing
///   and hold another, and `verifier_boundary::statement_of` reads the published
///   policy back off these commitments rather than off a parameter that could
///   drift from them.
/// * **Auditor** — `verifier_boundary::verify_sound_inference_layers` builds
///   every commitment it checks from `stmt.hiding`, so the bit is DERIVED from
///   the statement. Nothing reads it off the wire.
/// * **Decoded from a proof** ([`crate::proof_wire`]) — `false`. The
///   intermediate commitments inside a `ModelSoundProof` (the SiLU anchor, the
///   LogUp helper columns, the committed requant/wide-exp/cast columns) are the
///   ACTIVATION class; where `HidingPolicy::ACTIVATIONS` governs one (the fused
///   wide-exp column, the MLP gate LogUp) the auditor rebuilds the commitment
///   from its root with the DERIVED class. Silence would be the wrong answer
///   here — see the `Default` note.
///
/// **NO `Default`, deliberately.** A defaulted `hide` is exactly the
/// "flag-looks-on-but-is-not" defect this change exists to remove: every
/// construction site must say which case it is in, and the compiler is what
/// makes it say so.
#[derive(Clone)]
pub struct LigeroCommitment {
    pub root: [u8; 32],
    /// Does this commitment's message carry [`pad_len`]'s uniform coefficients?
    pub hide: bool,
}

impl LigeroCommitment {
    /// A commitment with NO hiding pad — the open-weights, public-prompt case
    /// that ships today, and the only thing a bare root can honestly mean.
    pub fn open(root: [u8; 32]) -> Self {
        LigeroCommitment { root, hide: false }
    }

    /// A commitment whose class the caller has just read off a
    /// `HidingPolicy`. Spelled out so the call sites read as the policy lookup
    /// they are.
    pub fn with_hiding(root: [u8; 32], hide: bool) -> Self {
        LigeroCommitment { root, hide }
    }
}

/// A base-field Ligero opening: the claimed row-combination `v` plus `T` queried
/// codeword columns with their Merkle paths.
///
/// Fields are private and there is no `&mut` accessor: an opening cannot be
/// edited in place. It CAN be built from parts ([`LigeroProof::from_parts`]) —
/// which is what a deserializer and a forgery gate both need, and neither is a
/// trust boundary, because [`LigeroPcs::verify_base`] validates every shape it
/// depends on against the PUBLIC `n_vars` and `T`.
pub struct LigeroProof<F: FftField> {
    v: Vec<F>,
    cols: Vec<(usize, Vec<F>, Vec<[u8; 32]>)>,
}

impl<F: FftField> LigeroProof<F> {
    pub fn from_parts(v: Vec<F>, cols: Vec<(usize, Vec<F>, Vec<[u8; 32]>)>) -> Self {
        LigeroProof { v, cols }
    }
    pub fn v(&self) -> &Vec<F> {
        &self.v
    }
    #[allow(clippy::type_complexity)]
    pub fn cols(&self) -> &Vec<(usize, Vec<F>, Vec<[u8; 32]>)> {
        &self.cols
    }
}

/// [`LigeroProof`] for a base-committed poly opened at a GF(p²) point — the shape
/// the resident sound prover produces for EVERY weight.
pub struct LigeroProofExt {
    v: Vec<Ext>,
    cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
    /// **THE MASK ROW** (channel B, [`absorb_mask_root_and_claim`]): the root
    /// of `Enc(r)`, `Some` iff the commitment hides. `None` on an open
    /// commitment, whose opening is byte-identical to v16.
    mask_root: Option<[u8; 32]>,
    /// `(Enc(r)[j], path)` for `j = cols[k].0`, aligned with `cols`. Empty iff
    /// `mask_root` is `None`.
    mask_cols: Vec<(Ext, Vec<[u8; 32]>)>,
}

impl LigeroProofExt {
    /// No row, no column, no mask: the only opening a statement version 4
    /// proof may carry at a port site (11.1, "port Ligero at statement
    /// version 4").
    pub fn is_empty(&self) -> bool {
        self.v.is_empty() && self.cols.is_empty() && self.mask_root.is_none() && self.mask_cols.is_empty()
    }

    /// The mask row's parts — `(root, per-query symbol + path)`.
    #[allow(clippy::type_complexity)]
    pub fn mask_parts(&self) -> (Option<&[u8; 32]>, &Vec<(Ext, Vec<[u8; 32]>)>) {
        (self.mask_root.as_ref(), &self.mask_cols)
    }

    /// [`Self::from_wire_parts`] with a mask row. Same NO-VALIDATION contract:
    /// `verify_ext` refuses a mask on an open commitment, a missing mask on a
    /// hiding one, and a `mask_cols` of any length but `cols.len()`.
    #[allow(clippy::type_complexity)]
    pub fn from_wire_parts_masked(
        v: Vec<Ext>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
        mask_root: Option<[u8; 32]>,
        mask_cols: Vec<(Ext, Vec<[u8; 32]>)>,
    ) -> Self {
        LigeroProofExt { v, cols, mask_root, mask_cols }
    }

    /// Read access for the byte codec, and for the forgery gates.
    ///
    /// `archive:verifier-boundary` §8 named these private fields as blocker (1) for
    /// serialization: "an out-of-crate serializer physically cannot read the
    /// terminal PCS openings". Right about the symptom, wrong about the cure —
    /// the fields do not need to become `pub`. An accessor is enough, and being
    /// an accessor it can be read-only: there is no `&mut` twin, so nothing
    /// outside this module can edit an opening in place.
    #[allow(clippy::type_complexity)]
    pub fn wire_parts(
        &self,
    ) -> (&Vec<Ext>, &Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>) {
        (&self.v, &self.cols)
    }

    /// Rebuild from decoded parts. Used by `zkml_proto::proof_wire` and by the
    /// forgery gates that construct deliberately malformed openings.
    ///
    /// NO VALIDATION, deliberately, and this is worth stating because it bounds
    /// what the byte boundary buys: `v.len()`, `cols.len()` and the Merkle path
    /// depths are only meaningful against an `n_vars` and a query count that the
    /// proof does not carry. [`LigeroPcs::verify_ext`] is what checks them —
    /// `self.queries == 0 || proof.cols.len() != self.queries` is the guard that
    /// closed the empty-columns forgery — and it runs on a decoded proof exactly
    /// as on a live one. A decoded proof is untrusted data, like any received
    /// proof; the codec's job is to make malformed BYTES a clean `Err` instead of
    /// a panic, not to pre-empt the verifier.
    pub fn from_wire_parts(
        v: Vec<Ext>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
    ) -> Self {
        LigeroProofExt { v, cols, mask_root: None, mask_cols: Vec::new() }
    }

    /// [`LigeroProof::v`] / [`LigeroProof::cols`] for the extension opening.
    pub fn v(&self) -> &Vec<Ext> {
        &self.v
    }
    #[allow(clippy::type_complexity)]
    pub fn cols(&self) -> &Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> {
        &self.cols
    }

    /// Serialized-size accounting for proof-size deltas (Goldilocks = 8 B,
    /// Goldilocks2 = 16 B, Merkle node = 32 B, query index = 8 B). Not the FS
    /// preimage — a size metric only.
    ///
    /// SUPERSEDED as a size oracle by `zkml_proto::proof_wire`, which produces the
    /// bytes; kept because it is the historical accounting and
    /// `proof_wire::tests` pins the two against each other.
    /// Since the wire deduplicates the Merkle path nodes, the structural
    /// accounting has to as well, or the two drift by more than an order of
    /// magnitude. A distinct node costs 32 B ONCE, in the per-opening table; each
    /// of its appearances costs a varint index. The query index is a varint too.
    pub fn proof_bytes(&self) -> usize {
        fn varint(v: usize) -> usize {
            (usize::BITS - v.leading_zeros()).max(1).div_ceil(7) as usize
        }
        let e_bytes = 8 * crate::goldilocks::EXT_DEGREE;
        let row = self.v.len() * e_bytes;
        // The mask paths share the per-opening node table (`proof_wire`).
        let distinct: std::collections::HashSet<[u8; 32]> = self
            .cols
            .iter()
            .flat_map(|(_, _, path)| path.iter().copied())
            .chain(self.mask_cols.iter().flat_map(|(_, path)| path.iter().copied()))
            .collect();
        let idx_width = varint(distinct.len().saturating_sub(1));
        let cols: usize = self
            .cols
            .iter()
            .map(|(idx, c, path)| varint(*idx) + c.len() * 8 + path.len() * idx_width)
            .sum();
        // Mask row: the root, then per query one ext symbol and a path — and
        // the path's own length prefix, which the codec writes and this branch
        // omitted (MEASURED: exactly `T` bytes short at n_vars 16, T 342;
        // `proof_bytes_counts_the_mask_as_the_codec_writes_it`).
        let mask: usize = match self.mask_root {
            None => 0,
            Some(_) => {
                32 + self
                    .mask_cols
                    .iter()
                    .map(|(_, path)| e_bytes + varint(path.len()) + path.len() * idx_width)
                    .sum::<usize>()
            }
        };
        row + distinct.len() * 32 + cols + mask
    }
}

/// **THE VERIFIER HALF OF THE PCS SEAM, over GF(p²) — the production path.**
///
/// `zkml_proto::hash_pcs::MultilinearPcs` abstracts commit / open / verify over a
/// single field `F`. That covers the BASE-field path only, and the base-field
/// `open`/`verify` have no production caller: everything the resident sound
/// prover and the auditor actually run commits in base Goldilocks and opens at a
/// GF(p²) point (`open_ext` / `verify_ext`). Those two were an extension trait
/// returning a concrete `LigeroProofExt` and an INHERENT method on `LigeroPcs`
/// respectively, so the abstraction stopped exactly where the production traffic
/// starts. This trait is the missing half.
///
/// **It lives in `zkml-reduction`, not beside `MultilinearPcs`, and that is
/// forced.** The 162 `verify_ext` call sites straddle both crates — 26 of them
/// are inside the auditor's own crates, which cannot name anything in
/// `zkml-proto` (`tcb_scan::banned_prover_names`). A verifier-side seam must
/// therefore be declared on the verifier's side. For the same reason the trait
/// mentions no prover state: `open_ext` is on
/// [`MultilinearPcsProve`](../../zkml_proto/hash_pcs/trait.MultilinearPcsProve.html)
/// in the prover crate, which takes this trait as a supertrait so
/// `open_ext`/`verify_ext` share ONE `ProofExt`.
///
/// **This is a pure containment refactor.** Every method body below is the body
/// that was inherent on `LigeroPcs`, moved verbatim; not a byte of the
/// Fiat–Shamir record moves (`resident::model::sound::tests::
/// fs_transcript_fingerprint_golden` is the gate).
pub trait MultilinearPcsExt {
    /// The base-field commitment the extension opening is against. Same object
    /// as `MultilinearPcs::Commitment`; restated here because this crate cannot
    /// name that trait.
    type Commitment;
    /// An opening of a BASE-committed multilinear at an EXTENSION point.
    type ProofExt;

    /// Absorb a commitment into the transcript. MUST be called (by both prover
    /// and verifier) BEFORE any Fiat-Shamir challenge that should bind it.
    fn absorb_commitment_root(&self, commitment: &Self::Commitment, transcript: &mut Transcript);

    /// Verify an opening produced by `MultilinearPcsProve::open_ext`.
    fn verify_ext(
        &self,
        c: &Self::Commitment,
        point: &[Ext],
        value: Ext,
        proof: &Self::ProofExt,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool;
}

impl LigeroPcs {
    /// Verify a BASE-field Ligero opening.
    ///
    /// This is the body of `zkml_proto::hash_pcs::MultilinearPcs::verify` for
    /// `LigeroPcs`; the trait impl in the prover crate delegates here and does
    /// nothing else, so the auditor and the in-process caller run the same code.
    pub fn verify_base<F: FftField + PrimeField>(
        &self,
        c: &LigeroCommitment,
        point: &[F],
        value: F,
        proof: &LigeroProof<F>,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        if crate::skel::v4port::active() {
            return false;
        }
        let lc = lc_split(n_vars, self.queries);
        let m_cols = 1usize << lc;
        let m_rows = 1usize << (n_vars - lc);
        let n_enc = 2 * m_cols;
        // The opening POINT is public, but its length is what fixes the row/column
        // split; a point of the wrong length would index `eq_row` out of the
        // weights actually derived from it. Reject rather than panic.
        if point.len() != n_vars {
            return false;
        }
        // NO BASE-FIELD OPENING OF A HIDING COMMITMENT. The mask row (channel B,
        // [`absorb_mask_root_and_claim`]) is built on the GF(p²) path, the only
        // path a production hiding commitment takes (the base `open`/`verify`
        // have no production caller). A second, UNMASKED way to open a hiding
        // commitment would be the channel-B defect kept alive on a side door, so
        // this path refuses the commitment outright; the prover's `open` panics
        // on the same state.
        if c.hide {
            return false;
        }
        // T IS NOT A PROVER CHOICE. `proof.cols` is prover-supplied, and the query
        // loop below is the ONLY place the Merkle-path and codeword-consistency
        // checks live. Without this equality the prover picks the soundness
        // parameter: `cols = []` skips the loop entirely and leaves
        // `dot(v, eq_col) == value` as the sole constraint — with `v` prover-supplied
        // too, that is satisfiable for ANY claimed value. Executed: an empty-cols
        // proof was ACCEPTED for a forged opening on both this path and
        // `verify_ext`. See `empty_cols_ligero_opening_is_refused_base`.
        if self.queries == 0 || proof.cols.len() != self.queries {
            return false;
        }
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);
        // THE HIDING PAD IS DERIVED, NOT READ ([`pad_len`]). `v` carries the
        // eq_row-combination of the pad block after the `m_cols` real coefficients;
        // the evaluation is the combination of the REAL block alone, which is what
        // makes the pad invisible to the multilinear claim. A proof whose `v` is the
        // wrong length for the public `(n_vars, T)` is refused here, as before.
        //
        // `c.hide` is the only new input, and it is not the prover's word: the
        // auditor builds `c` from `stmt.hiding` (`verifier_boundary`), so this
        // is still derived-from-the-statement, and the `v.len()` equality below
        // is what SPENDS it — exactly as `proof.cols.len() != queries` spends
        // `pcs_queries`.
        let pad = pad_len(n_vars, self.queries, c.hide);
        if !hiding_is_a_promise_here(n_vars, self.queries, c.hide) {
            return false;
        }
        if proof.v.len() != m_cols + pad || dot(&proof.v[..m_cols], &eq_col) != value {
            return false;
        }
        // Merkle depth over `n_enc` leaves. NOT soundness-load-bearing, and said so
        // honestly: a wrong-length path already fails the root comparison inside
        // `verify_path` (a short path stops early on a non-root digest, a long one
        // folds past it), and the mutation confirms it — deleting this clause leaves
        // the whole suite green. It is kept as a WORK BOUND: without it the
        // per-query hashing cost is set by the PROOF (a prover can ship an
        // arbitrarily long path and make the verifier fold all of it) rather than by
        // the public shape. The arm-4 assertions in the gate below are regression
        // guards on wrong-length paths in general, not gates on this clause.
        let depth = n_enc.trailing_zeros() as usize;
        // `rs_encode_to`, not `rs_encode`: with a pad the message is longer than
        // `m_cols` but the domain is still the commitment's `n_enc`.
        let v_enc = rs_encode_to(&proof.v, n_enc);
        transcript.absorb_bytes(&c.root);
        absorb_opening(transcript, &proof.v);
        for (jq, col, path) in &proof.cols {
            // `q` is squeezed FRESH per position, in order, so `*jq == q` pins each
            // index to the transcript-derived query set. Duplicates are therefore
            // impossible unless the transcript itself repeats an index (an honest
            // collision): the prover cannot satisfy the count with T copies of one
            // cheap column, because positions 1..T would each fail `*jq != q`.
            let q = challenge_index::<F>(transcript, n_enc);
            if *jq != q || col.len() != m_rows || path.len() != depth {
                return false;
            }
            if !verify_path(hash_col(col), *jq, path, &c.root) {
                return false;
            }
            let combined = (0..m_rows).fold(F::zero(), |s, i| s + eq_row[i] * col[i]);
            if v_enc[*jq] != combined {
                return false;
            }
        }
        true
    }
}

impl MultilinearPcsExt for LigeroPcs {
    type Commitment = LigeroCommitment;
    type ProofExt = LigeroProofExt;

    /// Body moved verbatim from the former inherent `LigeroPcs::absorb_commitment_root`.
    /// It is a transcript image, `S` by force, which is why it lives on the
    /// auditor's side.
    fn absorb_commitment_root(&self, commitment: &Self::Commitment, transcript: &mut Transcript) {
        transcript.absorb_bytes(&commitment.root);
    }

    /// Verify an `open_ext`: the row-combination binds to `value`, and each queried
    /// base codeword column, eq_row-combined in GF(p²), matches `encode(v)` at that
    /// position.
    ///
    /// **This is the terminal binding of the sound inference path** — every weight
    /// opening in a whole-model proof lands here.
    fn verify_ext(
        &self,
        c: &Self::Commitment,
        point: &[Ext],
        value: Ext,
        proof: &Self::ProofExt,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        // No Ligero opening is ever verified at statement version 4.
        if crate::skel::v4port::active() {
            return false;
        }
        let lc = lc_split(n_vars, self.queries);
        let m_cols = 1usize << lc;
        let m_rows = 1usize << (n_vars - lc);
        let n_enc = 2 * m_cols;
        if point.len() != n_vars {
            return false;
        }
        // T IS NOT A PROVER CHOICE — see the twin in `verify_base`. This is the path
        // the resident sound prover calls for EVERY weight, so the empty-cols
        // forgery broke here first. `empty_cols_ligero_opening_is_refused_ext` is
        // the gate.
        if self.queries == 0 || proof.cols.len() != self.queries {
            return false;
        }
        let eq_col = eq_weights_gl2(&point[..lc]);
        let eq_row = eq_weights_gl2(&point[lc..]);
        // The hiding pad — DERIVED from the public `(n_vars, T)` and from the
        // commitment's OWN `hide` (which the auditor built from `stmt.hiding`),
        // never read off the proof. See the twin in `verify_base`. `rs_encode_ext_to`
        // below encodes the whole of `v`, pad included, which is exactly right: the
        // pad IS part of the committed codeword. Only the EVALUATION claim
        // ignores it.
        let pad = pad_len(n_vars, self.queries, c.hide);
        if !hiding_is_a_promise_here(n_vars, self.queries, c.hide) {
            return false;
        }
        if proof.v.len() != m_cols + pad {
            return false;
        }
        // THE MASK ROW IS DERIVED FROM `c.hide` TOO, never read off the proof: a
        // hiding commitment's opening MUST carry one (else `v` is the bare
        // functional channel B reads), an open commitment's MUST NOT (else the
        // codec has two spellings of one proof), and it is one symbol per query.
        let mask_root = match (c.hide, proof.mask_root) {
            (false, None) if proof.mask_cols.is_empty() => None,
            (true, Some(r)) if proof.mask_cols.len() == proof.cols.len() => Some(r),
            _ => return false,
        };
        // Refuse, not panic: `rs_encode_ext_to` below unwraps the same domain.
        if Radix2EvaluationDomain::<Goldilocks>::new(n_enc).is_none() {
            return false;
        }
        let depth = n_enc.trailing_zeros() as usize;
        transcript.absorb_bytes(&c.root);
        // FS ORDER: root, [mask root, claimed value → ρ], v', queries. `ρ = 1` on
        // an open commitment and nothing is absorbed — the v16 transcript.
        let rho = match &mask_root {
            Some(r) => absorb_mask_root_and_claim(transcript, r, value),
            None => <Ext as ark_ff::One>::one(),
        };
        // The evaluation claim reads `ρ·value`: `v' = ρ·v + r` with `r ⊥ eq_col`.
        let dotv =
            eq_col.iter().zip(&proof.v[..m_cols]).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        if dotv != rho * value {
            return false;
        }
        absorb_opening_ext(transcript, &proof.v);
        // KEYED. `TRAIN_PORT_PLAN.md` R15: verify is O(model) and PER STEP, paid
        // by the checker — and the whole verify phase measured 0.0% keyed, so the
        // one bucket a checker most needs a breakdown of had none at all. `vfy.*`
        // is a leaf family (no keyed scope nests inside these).
        crate::profile::timed("vfy.pcs.queries", || {
            // SPLIT IN TWO, and the split is the whole point.
            //
            // The transcript is the one part of this loop that is IRREDUCIBLY
            // SEQUENTIAL: `challenge_index` squeezes position `i`'s index out of
            // a state that position `i-1` advanced, so the query SET is defined
            // by the order. Squeeze it here, in order, exactly as the serial loop
            // did — the per-query CHECKS that follow read only `(jq, col, path)`,
            // the squeezed `q`, and shared immutables (`eq_row`, `v_enc`,
            // `c.root`), so they are independent of each other and of the
            // transcript.
            //
            // This is `T` cheap squeezes hoisted out of `T` expensive checks:
            // each check hashes an `m_rows`-element column (Keccak), folds
            // `depth` Merkle pairs, does an `m_rows`-long GF(p²) inner product
            // and (before vfy-horner-1003) a `|v|`-long Horner. At the
            // unembedding's `n_vars = 28` that is 16 384 elements per query, forty times over, and it was
            // **47.9–50% of the whole `verify` phase at a 0.85× parallel factor**.
            // This is AUDITOR cost, not prover throughput: `verify` is O(#params)
            // and is re-paid by whoever checks the work, every step.
            let qs: Vec<usize> =
                proof.cols.iter().map(|_| challenge_index::<Goldilocks>(transcript, n_enc)).collect();
            // ENCODE `v` ONCE, INDEX IT `T` TIMES. `v_enc[j] = P_v(gʲ)` is the
            // value `horner_ext(&proof.v, domain.element(j))` computed per query
            // (`|v|` multiply-adds each, `T = 342` per opening — 71 s of the
            // 253 s reference verify). Same polynomial, pad included, same
            // natural-order base domain; equality gated by
            // `the_encoded_row_agrees_with_horner_at_every_query`. A pure
            // function of `proof.v` and the public `n_enc`; nothing is absorbed.
            let v_enc = rs_encode_ext_to(&proof.v, n_enc);
            // REJECTION IS PRESERVED, ACCEPTANCE IS BIT-IDENTICAL.
            //
            // `all` returns false iff SOME query fails, which is precisely the
            // serial loop's condition — the serial version merely learned it at
            // the FIRST failure. The set of accepted proofs is therefore
            // unchanged, and that is the direction that carries soundness: a
            // verifier that accepted something it used to reject would be a
            // soundness bug, and no clause below is weakened or reordered
            // relative to any other clause it guards.
            //
            // The one observable difference is on the REJECT path: all `T`
            // challenges are now squeezed even when query 3 is the offender, so
            // the transcript is further advanced than it used to be when this
            // returns false. Nothing reads it — `verify_ext` returning false
            // aborts the whole verification at every call site — and a rejected
            // transcript has no continuation to be consistent with.
            //
            // Nothing is REASSOCIATED: the `fold` over `m_rows` inside each query
            // keeps its original order, and only the index over QUERIES is
            // parallel. Gated by `parallel_pcs_queries_match_the_serial_loop`,
            // which re-implements the original loop verbatim and demands the same
            // answer AND the same transcript state on the accept path, plus a
            // tamper of each of the four rejection clauses.
            (0..proof.cols.len())
                .into_par_iter()
                .zip(qs.par_iter())
                .all(|(k, q)| {
                    let (jq, col, path) = &proof.cols[k];
                    // `path.len() != depth` is NOT decoration and must not be
                    // dropped when this loop is re-wrapped: `verify_path` walks
                    // the path it is GIVEN, so a short path is a shallow re-root
                    // — the F2 opening forgery. Same clause as the base
                    // `verify_base` twin.
                    if *jq != *q || col.len() != m_rows || path.len() != depth {
                        return false;
                    }
                    if !verify_path(hash_col(col), *jq, path, &c.root) {
                        return false;
                    }
                    let combined =
                        (0..m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(col[i]));
                    // encode(v)[jq] = P_v(g^jq). `jq < n_enc`: `*jq == *q` above
                    // and `challenge_index` reduces mod `n_enc`.
                    let enc_j = v_enc[*jq];
                    match &mask_root {
                        None => enc_j == combined,
                        // `Enc(v')[j] = ρ·eq_rowᵀ·col_j + Enc(r)[j]`, the mask
                        // symbol bound to its own root at the SAME index — the
                        // same three clauses as the main column.
                        Some(mroot) => {
                            let (m, mpath) = &proof.mask_cols[k];
                            mpath.len() == depth
                                && verify_path(hash_mask_leaf(m), *jq, mpath, mroot)
                                && enc_j == rho * combined + *m
                        }
                    }
                })
        })
    }
}

// ---------------------------------------------------------------------------
// THE TERMINAL BINDING, GATED FROM INSIDE THE TCB
// ---------------------------------------------------------------------------

/// **F6 — THE AUDITOR'S OWN SUITE COULD NOT CERTIFY THE AUDITOR'S OWN CODE.**
///
/// `archive:redteam-auditor-crate` §4, executed three times: mutants deleting the
/// query-count check and the RS codeword-consistency check *from this file* left
/// `cargo test -p zkml-reduction -p zkml-verifier` entirely green (148 tests).
/// Every gate that killed them lived in `zkml-proto` — the crate the split exists
/// to make untrusted — because they need `commit` and `open`, and the commit path
/// deliberately did NOT cross (it names the GPU NTT; dragging it here would put a
/// device driver in the auditor's trusted computing base).
///
/// # Why a REFERENCE COMMITTER rather than a moved fixture
///
/// The honest options were: (a) move `commit`/`open` into the TCB — rejected, it
/// is the one thing the split's own module doc says must not cross; (b) leave the
/// gates in the prover and write the gap down — that is what §4 already did, and
/// it is why this finding is HIGH; (c) build the fixture from the primitives the
/// TCB already owns.
///
/// (c) is what is here, and it is stronger than a move would have been. The
/// committer below is ~40 lines over `rs_encode`, `hash_col` and `hash_pair` —
/// all of which are in this crate BECAUSE prover and verifier must agree on them
/// bit-exactly — so it is an INDEPENDENT second implementation of the commit
/// schedule, not the prover's. Its correctness is not assumed: every gate asserts
/// the honest opening VERIFIES before it forges anything, so a wrong reference
/// committer is a red test and not a vacuous one.
///
/// Cost, stated rather than papered over: this crate now carries ~40 lines of
/// prover-shaped test code, and if the commit SCHEDULE ever changes (leaf order,
/// tree arity, row-major reshape) these fixtures must change with it. That is a
/// real maintenance edge. `zkml_proto::hash_pcs::tests` keeps its own gates on
/// the real prover, and the pair pins the two schedules against each other.
#[cfg(test)]
mod tests {
    use super::*;
    // `One` left the file-level imports along with the duplicate `eq_weights`
    // body (`goldilocks::eq_weights` is the one definition now); the tamper
    // cases below still need it.
    use ark_ff::One;
    use ark_std::{test_rng, UniformRand};

    /// **ONE ENCODE PER OPENING EQUALS ONE HORNER PER QUERY, SYMBOL FOR SYMBOL.**
    ///
    /// `verify_ext` used to evaluate `P_v(gʲ)` by Horner once per queried `j`
    /// (`T = 342` times, each `|v|` long); it now indexes [`rs_encode_ext_to`]
    /// once. The check compares the same quantity only if the two agree at every
    /// position the transcript can squeeze, so this pins it at the reference
    /// width (`n_vars = 23`, `n_enc = 2^16`, `m_rows = 2^8`) and the fixture
    /// widths, with and without the hiding pad, at random `j` AND at the edges
    /// `0, 1, n_enc/2, n_enc − 1` (a bit-reversed or conjugated domain agrees
    /// with natural order at `0` only). The base-field arm pins [`rs_encode_to`]
    /// — what `verify_base` indexes — against the same oracle.
    #[test]
    fn the_encoded_row_agrees_with_horner_at_every_query() {
        let mut rng = test_rng();
        let t = LigeroPcs::shipped().queries;
        for n_vars in [6usize, 13, 17, 23] {
            let lc = lc_split(n_vars, t);
            let (m_cols, n_enc) = (1usize << lc, 2usize << lc);
            if n_vars == 23 {
                assert_eq!((n_enc, 1usize << (n_vars - lc)), (1 << 16, 1 << 8), "reference width moved");
            }
            let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).unwrap();
            for pad in [0, hiding_pad_len(n_vars, t)] {
                let len = m_cols + pad;
                let v: Vec<Ext> = (0..len).map(|_| Ext::rand(&mut rng)).collect();
                let vb: Vec<Goldilocks> = (0..len).map(|_| Goldilocks::rand(&mut rng)).collect();
                let enc = rs_encode_ext_to(&v, n_enc);
                let encb = rs_encode_to(&vb, n_enc);
                assert_eq!((enc.len(), encb.len()), (n_enc, n_enc));
                let vbl: Vec<Ext> = vb.iter().map(|&x| lift2(x)).collect();
                let mut js: Vec<usize> = vec![0, 1, n_enc / 2, n_enc - 1];
                js.extend((0..t).map(|_| (u64::rand(&mut rng) as usize) % n_enc));
                for j in js {
                    let x = domain.element(j);
                    assert_eq!(enc[j], horner_ext(&v, x), "ext n_vars={n_vars} pad={pad} j={j}");
                    assert_eq!(lift2(encb[j]), horner_ext(&vbl, x), "base n_vars={n_vars} pad={pad} j={j}");
                }
            }
        }
    }

    /// **MEASURED, not gated: the `v` side of one opening's query check, old vs
    /// new.** Old = `T` Horner evaluations, one rayon task per query exactly as
    /// the pre-vfy-horner-1003 loop ran them; new = one [`rs_encode_ext_to`]
    /// plus `T` indexings. In-process, alternating, min of 5. The Merkle hash and
    /// the `m_rows` inner product per query are untouched by the change and not
    /// timed here. `cargo test --release -p zkml-reduction --lib
    /// bench_vfy_horner_vs_encode -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_vfy_horner_vs_encode_per_opening() {
        use std::time::Instant;
        let mut rng = test_rng();
        let t = LigeroPcs::shipped().queries;
        for n_vars in [6usize, 9, 12, 14, 17, 20, 23] {
            let n_enc = 2usize << lc_split(n_vars, t);
            let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).unwrap();
            for pad in [0, hiding_pad_len(n_vars, t)] {
                let v: Vec<Ext> =
                    (0..n_enc / 2 + pad).map(|_| Ext::rand(&mut rng)).collect();
                let qs: Vec<usize> = (0..t).map(|_| (u64::rand(&mut rng) as usize) % n_enc).collect();
                let (mut old, mut new) = (f64::MAX, f64::MAX);
                for _ in 0..5 {
                    let s = Instant::now();
                    let a: Vec<Ext> =
                        qs.par_iter().map(|&j| horner_ext(&v, domain.element(j))).collect();
                    old = old.min(s.elapsed().as_secs_f64());
                    let s = Instant::now();
                    let e = rs_encode_ext_to(&v, n_enc);
                    let b: Vec<Ext> = qs.iter().map(|&j| e[j]).collect();
                    new = new.min(s.elapsed().as_secs_f64());
                    assert_eq!(a, b);
                }
                println!(
                    "VFY_HORNER n_vars={n_vars} n_enc={n_enc} |v|={} T={t} old_horner={:.3}ms \
                     new_encode={:.3}ms old/new={:.1}x (new faster)",
                    v.len(),
                    old * 1e3,
                    new * 1e3,
                    old / new
                );
            }
        }
    }

    /// **The split must be the size-optimal one, and it must be derived from `T`.**
    ///
    /// Reproduces the `n_vars = 23` row of the table on
    /// [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`] and asserts the
    /// property that makes raising `T` affordable: the optimal `lc` MOVES with
    /// `T` (up by one per 4× in `T`, since `lc = (n_vars + log₂(T/2))/2`), and
    /// the resulting cost grows as `√T` rather than `T`.
    ///
    /// A regression to `n_vars / 2` would be silent otherwise — the proof would
    /// still verify, just three times larger.
    #[test]
    fn the_ligero_split_is_size_optimal_and_tracks_t() {
        // Bytes per opening, ignoring Merkle paths (<1% MEASURED): the queried
        // columns plus the GF(p²) row-combination.
        let cost = |n_vars: usize, t: usize, lc: usize| -> u128 {
            8 * (t as u128) * (1u128 << (n_vars - lc)) + 16 * (1u128 << lc)
        };

        // The measured table: T, and the split it must choose at n_vars = 23.
        for &(t, want_lc) in &[(40usize, 14usize), (60, 14), (100, 14), (241, 15)] {
            let lc = lc_split(23, t);
            assert_eq!(lc, want_lc, "T={t}: split moved off the size-optimal point");
            // It is optimal, not merely the documented value.
            for cand in 0..=23 {
                assert!(
                    cost(23, t, lc) <= cost(23, t, cand),
                    "T={t}: lc={cand} is cheaper than the chosen lc={lc}"
                );
            }
        }

        // The point of the whole change: T = 241 at its own split is CHEAPER
        // than the T = 40 proof it replaces at the old balanced split.
        let old = cost(23, 40, 23 / 2);
        let new = cost(23, 241, lc_split(23, 241));
        assert!(new < old, "T=241 optimal ({new} B) must beat T=40 balanced ({old} B)");

        // sqrt(T), not T: 6x the queries must not be 6x the bytes.
        let ratio = new as f64 / cost(23, 40, lc_split(23, 40)) as f64;
        assert!(ratio < 3.0, "6.0x in T bought {ratio:.2}x in bytes — the split is not tracking T");

        // Derived from PUBLIC inputs only, so prover and verifier agree by
        // construction — no float, no env var, no value read off a proof.
        assert_eq!(lc_split(23, 241), lc_split(23, 241));
        for n in 1..=28 {
            let lc = lc_split(n, super::LigeroPcs::shipped().queries);
            assert!(lc <= n, "n_vars={n}: split ran past the polynomial");
        }
    }

    /// **THE LEAF PREIMAGE DID NOT MOVE.** [`hash_col`] stopped heap-allocating
    /// a `Vec<u8>` per element and stages the limbs in a stack buffer instead.
    /// Every Merkle root in the tree — and the CPU↔CUDA root agreement
    /// `Cargo.toml:25-26` makes a build gate — rests on the Keccak PREIMAGE being
    /// byte-for-byte what it was, so that is what is asserted, not just the
    /// digest: the bytes first, the digest second.
    ///
    /// Both fields, because the two have different limb counts (Goldilocks 1,
    /// bn254 4) and a width bug would show in exactly one of them. Edge values
    /// included: `0`, `1`, `-1` (the widest canonical encoding there is).
    #[test]
    fn the_leaf_hash_preimage_is_unchanged() {
        /// Verbatim copy of the pre-optimization body.
        fn legacy_preimage<F: PrimeField>(col: &[F]) -> Vec<u8> {
            let mut b = Vec::new();
            for x in col {
                b.extend_from_slice(&x.into_bigint().to_bytes_le());
            }
            b
        }
        fn staged_preimage<F: PrimeField>(col: &[F]) -> Vec<u8> {
            let w = crate::transcript::fe_bytes::<F>();
            let mut buf = [0u8; crate::transcript::MAX_FE_BYTES];
            let mut b = Vec::new();
            for x in col {
                crate::transcript::encode_fe(x, &mut buf[..w]);
                b.extend_from_slice(&buf[..w]);
            }
            b
        }
        fn legacy_hash<F: PrimeField>(col: &[F]) -> [u8; 32] {
            let mut h = Keccak256::new();
            for x in col {
                h.update(x.into_bigint().to_bytes_le());
            }
            h.finalize().into()
        }
        fn arm<F: PrimeField>(tag: &str) {
            let mut rng = test_rng();
            for n in [0usize, 1, 2, 3, 7, 64, 257] {
                let mut col: Vec<F> = (0..n).map(|_| F::rand(&mut rng)).collect();
                if n >= 3 {
                    col[0] = F::zero();
                    col[1] = F::one();
                    col[2] = -F::one();
                }
                assert_eq!(
                    staged_preimage(&col),
                    legacy_preimage(&col),
                    "{tag}: the Keccak PREIMAGE moved at n={n}"
                );
                assert_eq!(hash_col(&col), legacy_hash(&col), "{tag}: the leaf DIGEST moved at n={n}");
            }
            // The staged width IS the encoding width — a `MAX_FE_BYTES` that
            // silently truncated a wide field would pass the digest arm above
            // only by matching a truncated legacy, which it cannot, but state it
            // directly anyway.
            assert_eq!(
                crate::transcript::fe_bytes::<F>(),
                F::zero().into_bigint().to_bytes_le().len(),
                "{tag}: fe_bytes disagrees with to_bytes_le's width"
            );
            assert!(crate::transcript::fe_bytes::<F>() <= crate::transcript::MAX_FE_BYTES);
        }
        arm::<crate::goldilocks::Goldilocks>("goldilocks");
        arm::<ark_bn254::Fr>("bn254");
    }

    /// A Ligero commitment built from the TCB's own primitives. Returns the
    /// commitment, the encoded rows, and the Merkle levels.
    #[allow(clippy::type_complexity)]
    fn ref_commit(
        evals: &[Goldilocks],
        n_vars: usize,
        queries: usize,
    ) -> (LigeroCommitment, Vec<Vec<Goldilocks>>, Vec<Vec<[u8; 32]>>) {
        // The reference committer must pick the split the same way the real one
        // does — it is a function of `T`, so the commitment SHAPE depends on `T`.
        let lc = lc_split(n_vars, queries);
        let (m_cols, m_rows, n_enc) = (1usize << lc, 1usize << (n_vars - lc), 2usize << lc);
        let enc: Vec<Vec<Goldilocks>> =
            (0..m_rows).map(|i| rs_encode(&evals[i * m_cols..(i + 1) * m_cols])).collect();
        let leaves: Vec<[u8; 32]> = (0..n_enc)
            .map(|j| hash_col(&(0..m_rows).map(|i| enc[i][j]).collect::<Vec<_>>()))
            .collect();
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let cur = levels.last().unwrap();
            let next: Vec<[u8; 32]> = cur.chunks(2).map(|p| hash_pair(&p[0], &p[1])).collect();
            levels.push(next);
        }
        let root = levels.last().unwrap()[0];
        // The reference committer pads nothing, so the commitment it returns says
        // so: `open`, not a default.
        (LigeroCommitment::open(root), enc, levels)
    }

    fn ref_path(levels: &[Vec<[u8; 32]>], mut idx: usize) -> Vec<[u8; 32]> {
        let mut path = Vec::new();
        for level in &levels[..levels.len() - 1] {
            path.push(level[idx ^ 1]);
            idx >>= 1;
        }
        path
    }

    fn ref_col(enc: &[Vec<Goldilocks>], j: usize) -> Vec<Goldilocks> {
        enc.iter().map(|row| row[j]).collect()
    }

    /// The honest opening: `v` = eq_row-combination of the committed rows, and
    /// the `T` transcript-derived query columns with their paths.
    #[allow(clippy::type_complexity)]
    fn ref_open(
        evals: &[Goldilocks],
        enc: &[Vec<Goldilocks>],
        levels: &[Vec<[u8; 32]>],
        root: &[u8; 32],
        point: &[Goldilocks],
        n_vars: usize,
        queries: usize,
    ) -> (Goldilocks, Vec<Goldilocks>, Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>) {
        let lc = lc_split(n_vars, queries);
        let (m_cols, m_rows, n_enc) = (1usize << lc, 1usize << (n_vars - lc), 2usize << lc);
        let eq_row = eq_weights(&point[lc..]);
        let v: Vec<Goldilocks> = (0..m_cols)
            .map(|c| {
                (0..m_rows).fold(Goldilocks::zero(), |s, i| s + eq_row[i] * evals[i * m_cols + c])
            })
            .collect();
        let value = dot(&v, &eq_weights(&point[..lc]));
        let mut t = Transcript::new(b"tcb-ligero");
        t.absorb_bytes(root);
        absorb_opening(&mut t, &v);
        let cols = (0..queries)
            .map(|_| {
                let jq = challenge_index::<Goldilocks>(&mut t, n_enc);
                (jq, ref_col(enc, jq), ref_path(levels, jq))
            })
            .collect();
        (value, v, cols)
    }

    struct Fixture {
        pcs: LigeroPcs,
        c: LigeroCommitment,
        enc: Vec<Vec<Goldilocks>>,
        levels: Vec<Vec<[u8; 32]>>,
        point: Vec<Goldilocks>,
        value: Goldilocks,
        v: Vec<Goldilocks>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
        n_vars: usize,
    }

    /// Build the fixture AND prove it is honest. Every forgery below is measured
    /// against this control, so a reference committer that disagreed with
    /// `verify_base` would be a RED test rather than a vacuous one.
    fn fixture() -> Fixture {
        let n_vars = 6usize;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries: 8 };
        let (c, enc, levels) = ref_commit(&evals, n_vars, pcs.queries);
        let (value, v, cols) =
            ref_open(&evals, &enc, &levels, &c.root, &point, n_vars, pcs.queries);

        let mut vt = Transcript::new(b"tcb-ligero");
        assert!(
            pcs.verify_base(&c, &point, value, &LigeroProof::from_parts(v.clone(), cols.clone()), n_vars, &mut vt),
            "THE REFERENCE COMMITTER DISAGREES WITH `verify_base`. Every forgery arm below is \
             measured against this control, so this failing means the fixture is wrong — not \
             that the verifier is."
        );
        assert_eq!(cols.len(), pcs.queries, "fixture went vacuous: T columns expected");
        Fixture { pcs, c, enc, levels, point, value, v, cols, n_vars }
    }

    fn accepts(
        f: &Fixture,
        value: Goldilocks,
        v: Vec<Goldilocks>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
    ) -> bool {
        let mut t = Transcript::new(b"tcb-ligero");
        f.pcs.verify_base(&f.c, &f.point, value, &LigeroProof::from_parts(v, cols), f.n_vars, &mut t)
    }

    // -----------------------------------------------------------------------
    // THE EXTENSION OPENING, AND THE GATE ON ITS PARALLEL QUERY LOOP
    // -----------------------------------------------------------------------
    //
    // `verify_ext` is what the module doc calls the terminal binding — every
    // weight opening in a whole-model proof lands there, and its query loop is
    // `vfy.pcs.queries`, measured at half of the whole `verify` phase. It had NO
    // gate in this crate at all: `empty_cols_ligero_opening_is_refused_ext` lives
    // in `zkml-proto`, which is the crate the TCB split exists to make untrusted.
    // Parallelising the loop is the occasion; the fixture below is built from the
    // TCB's own primitives for the same reason `ref_commit` is (F6).

    /// The honest EXT opening: `v` is the eq_row-combination of the committed
    /// BASE rows taken in GF(p²), and the query columns are the same base columns
    /// `ref_open` serves.
    #[allow(clippy::type_complexity)]
    fn ref_open_ext(
        evals: &[Goldilocks],
        enc: &[Vec<Goldilocks>],
        levels: &[Vec<[u8; 32]>],
        root: &[u8; 32],
        point: &[Ext],
        n_vars: usize,
        queries: usize,
    ) -> (Ext, Vec<Ext>, Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>) {
        let lc = lc_split(n_vars, queries);
        let (m_cols, m_rows, n_enc) = (1usize << lc, 1usize << (n_vars - lc), 2usize << lc);
        let eq_row = eq_weights_gl2(&point[lc..]);
        let v: Vec<Ext> = (0..m_cols)
            .map(|c| {
                (0..m_rows).fold(Ext::zero(), |s, i| {
                    s + eq_row[i] * lift2(evals[i * m_cols + c])
                })
            })
            .collect();
        let eq_col = eq_weights_gl2(&point[..lc]);
        let value = eq_col.iter().zip(&v).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        let mut t = Transcript::new(b"tcb-ligero-ext");
        t.absorb_bytes(root);
        absorb_opening_ext(&mut t, &v);
        let cols = (0..queries)
            .map(|_| {
                let jq = challenge_index::<Goldilocks>(&mut t, n_enc);
                (jq, ref_col(enc, jq), ref_path(levels, jq))
            })
            .collect();
        (value, v, cols)
    }

    struct ExtFixture {
        pcs: LigeroPcs,
        c: LigeroCommitment,
        enc: Vec<Vec<Goldilocks>>,
        levels: Vec<Vec<[u8; 32]>>,
        point: Vec<Ext>,
        value: Ext,
        v: Vec<Ext>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
        n_vars: usize,
    }

    impl ExtFixture {
        /// The query columns a GIVEN `v` induces — the verifier's own transcript,
        /// REPLAYED. Serving honest columns at the query set that a forged `v'`
        /// selects is what makes a codeword-consistency forgery isolating: the
        /// index check, the path check and the `dot` check all pass, so the only
        /// clause left to refuse it is `enc_j != combined`.
        #[allow(clippy::type_complexity)]
        fn cols_for(
            &self,
            v: &[Ext],
        ) -> Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> {
            let n_enc = 2usize << lc_split(self.n_vars, self.pcs.queries);
            let mut t = Transcript::new(b"tcb-ligero-ext");
            t.absorb_bytes(&self.c.root);
            absorb_opening_ext(&mut t, v);
            (0..self.pcs.queries)
                .map(|_| {
                    let jq = challenge_index::<Goldilocks>(&mut t, n_enc);
                    (jq, ref_col(&self.enc, jq), ref_path(&self.levels, jq))
                })
                .collect()
        }
    }

    fn ext_fixture() -> ExtFixture {
        let n_vars = 6usize;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point: Vec<Ext> =
            (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries: 8 };
        let (c, enc, levels) = ref_commit(&evals, n_vars, pcs.queries);
        let (value, v, cols) =
            ref_open_ext(&evals, &enc, &levels, &c.root, &point, n_vars, pcs.queries);
        assert_eq!(cols.len(), pcs.queries, "fixture went vacuous: T columns expected");
        ExtFixture { pcs, c, enc, levels, point, value, v, cols, n_vars }
    }

    /// **`verify_ext` AS IT WAS BEFORE THE QUERY LOOP WAS PARALLELISED** — copied
    /// verbatim, serial `for` with early `return false` and all. The gate below
    /// demands the production verifier agree with this on every arm, so a
    /// parallel body that accepted one extra proof is a red test.
    fn serial_verify_ext(
        pcs: &LigeroPcs,
        c: &LigeroCommitment,
        point: &[Ext],
        value: Ext,
        proof: &LigeroProofExt,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        let lc = lc_split(n_vars, pcs.queries);
        let m_cols = 1usize << lc;
        let m_rows = 1usize << (n_vars - lc);
        let n_enc = 2 * m_cols;
        if point.len() != n_vars {
            return false;
        }
        if pcs.queries == 0 || proof.cols.len() != pcs.queries {
            return false;
        }
        let eq_col = eq_weights_gl2(&point[..lc]);
        let eq_row = eq_weights_gl2(&point[lc..]);
        if proof.v.len() != m_cols {
            return false;
        }
        let dotv = eq_col.iter().zip(&proof.v).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        if dotv != value {
            return false;
        }
        let domain = match Radix2EvaluationDomain::<Goldilocks>::new(n_enc) {
            Some(d) => d,
            None => return false,
        };
        let depth = n_enc.trailing_zeros() as usize;
        transcript.absorb_bytes(&c.root);
        absorb_opening_ext(transcript, &proof.v);
        for (jq, col, path) in &proof.cols {
            let q = challenge_index::<Goldilocks>(transcript, n_enc);
            if *jq != q || col.len() != m_rows || path.len() != depth {
                return false;
            }
            if !verify_path(hash_col(col), *jq, path, &c.root) {
                return false;
            }
            let combined =
                (0..m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(col[i]));
            let enc_j = horner_ext(&proof.v, domain.element(*jq));
            if enc_j != combined {
                return false;
            }
        }
        true
    }

    /// **THE PARALLEL `vfy.pcs.queries` LOOP DECIDES EXACTLY WHAT THE SERIAL ONE
    /// DID — on the ACCEPT path and, the part that carries soundness, on every
    /// REJECT path.**
    ///
    /// `vfy.pcs.queries` was 47.9–50% of the `verify` phase at a 0.85× parallel
    /// factor: flat against thread count, i.e. a serial loop paying rayon's
    /// overhead. Parallelising it is an AUDITOR-cost win, and the risk it carries
    /// is entirely one-directional — a verifier that accepts something it used to
    /// reject is a soundness bug, not a perf regression.
    ///
    /// So the arms below are mostly rejections, one per clause of the loop body,
    /// and each is checked against `serial_verify_ext` (the pre-change code,
    /// verbatim) rather than against a hand-written expectation:
    ///
    /// 1. honest — both ACCEPT, and the transcripts they leave are byte-equal;
    /// 2. a query index that does not track the transcript sequence (`*jq != q`);
    /// 3. a short column (`col.len() != m_rows`);
    /// 4. a truncated Merkle path (`path.len() != depth`) — the shallow-re-root
    ///    forgery the clause exists to stop;
    /// 5. honest column values, one WRONG Merkle sibling of the right length —
    ///    isolating for `verify_path`;
    /// 6. a forged `v'` served at the query set `v'` itself induces — isolating
    ///    for the codeword-consistency check, the terminal binding.
    ///
    /// **Arms 5 and 6 are isolating by construction and that is not decoration.**
    /// The first draft of this gate tampered a column CELL, which fails the path
    /// check and the codeword check at once; deleting either clause from the
    /// parallel body alone therefore left the other to reject it, both verifiers
    /// still agreed, and two mutants SURVIVED. Re-run after any edit here:
    /// deleting `verify_path` or the `enc_j == combined` comparison from the
    /// parallel loop must each turn this test red on its own.
    /// **THE SEAM IS A BOUND, NOT JUST A METHOD TABLE.**
    ///
    /// Moving `verify_ext` off an inherent impl and onto [`MultilinearPcsExt`]
    /// would be cosmetic if the only thing it bought were method resolution:
    /// every call site would still work, and every one of them would still be
    /// pinned to `LigeroPcs`. What makes it a seam is that a caller can be
    /// written against `P: MultilinearPcsExt` and know NOTHING about Ligero —
    /// not the proof type, not the commitment type.
    ///
    /// This function is that caller, and it is the gate: it compiles only while
    /// the whole terminal-binding signature is expressible in associated types.
    /// Re-concretise any parameter of `verify_ext` — to `&LigeroCommitment`, to
    /// `&LigeroProofExt` — and this stops compiling, which is the earliest
    /// possible warning that the containment has been undone. It is used by
    /// [`parallel_pcs_queries_match_the_serial_loop`] below, so it is real
    /// coverage rather than a compile-only stub.
    fn through_the_seam<P: MultilinearPcsExt>(
        pcs: &P,
        c: &P::Commitment,
        point: &[Ext],
        value: Ext,
        proof: &P::ProofExt,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        pcs.verify_ext(c, point, value, proof, n_vars, transcript)
    }

    /// At statement version 4 no Ligero opening verifies, an honest one
    /// included (the 1 refusal that covers every unconverted site); version 3
    /// is unchanged.
    #[test]
    fn no_ligero_opening_verifies_at_statement_version_4() {
        let f = ext_fixture();
        let proof = LigeroProofExt::from_wire_parts(f.v.clone(), f.cols.clone());
        let run = || {
            let mut t = Transcript::new(b"tcb-ligero-ext");
            f.pcs.verify_ext(&f.c, &f.point, f.value, &proof, f.n_vars, &mut t)
        };
        crate::skel::v4port::force(Some(false));
        let v3 = run();
        crate::skel::v4port::force(Some(true));
        let v4 = run();
        crate::skel::v4port::force(None);
        assert!(v3, "honest twin: the opening verifies at version 3");
        assert!(!v4, "the same opening is refused at version 4");
        assert!(!LigeroProofExt::from_wire_parts(f.v.clone(), f.cols.clone()).is_empty());
        assert!(LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()).is_empty());
    }

    #[test]
    fn parallel_pcs_queries_match_the_serial_loop() {
        let f = ext_fixture();
        let m_rows = 1usize << (f.n_vars - lc_split(f.n_vars, f.pcs.queries));

        // Run both verifiers on the same input and demand the same verdict; on
        // an ACCEPT also demand the same transcript state afterwards, since the
        // parallel body hoisted the challenge squeezes out of the loop.
        let both = |value: Ext,
                    v: Vec<Ext>,
                    cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
                    what: &str| {
            let proof = LigeroProofExt::from_wire_parts(v, cols);
            let mut tp = Transcript::new(b"tcb-ligero-ext");
            // Through the TRAIT BOUND, not through `LigeroPcs` — see
            // `through_the_seam`.
            let got = through_the_seam(&f.pcs, &f.c, &f.point, value, &proof, f.n_vars, &mut tp);
            let mut ts = Transcript::new(b"tcb-ligero-ext");
            let want =
                serial_verify_ext(&f.pcs, &f.c, &f.point, value, &proof, f.n_vars, &mut ts);
            assert_eq!(
                got, want,
                "PARALLEL/SERIAL DIVERGENCE on `{what}`: the parallel query loop decided \
                 {got} where the loop it replaced decided {want}"
            );
            if got {
                assert_eq!(
                    challenge_index::<Goldilocks>(&mut tp, 1 << 20),
                    challenge_index::<Goldilocks>(&mut ts, 1 << 20),
                    "`{what}` VERIFIED under both, but the parallel loop left a DIFFERENT \
                     transcript state — every downstream challenge would drift"
                );
            }
            got
        };

        // 1. The control. A gate whose honest arm does not verify is vacuous.
        assert!(
            both(f.value, f.v.clone(), f.cols.clone(), "honest"),
            "THE REFERENCE EXT COMMITTER DISAGREES WITH `verify_ext` — the fixture is wrong, \
             not the verifier, and every rejection arm below would be vacuous"
        );

        // 2. `*jq != q`: keep every column honest, permute the ORDER so the
        //    indices no longer track the transcript's query sequence.
        let mut rotated = f.cols.clone();
        rotated.rotate_left(1);
        assert!(!both(f.value, f.v.clone(), rotated, "rotated query order"));

        // 3. `col.len() != m_rows`.
        let mut short_col = f.cols.clone();
        short_col[3].1.pop();
        assert!(!both(f.value, f.v.clone(), short_col, "short column"));

        // 4. `path.len() != depth` — the shallow re-root.
        let mut short_path = f.cols.clone();
        short_path[5].2.pop();
        assert!(!both(f.value, f.v.clone(), short_path, "truncated Merkle path"));

        // 4b. A column cell tampered in the LAST query — right lengths, wrong
        //     contents. Not isolating (both the path and the codeword check fire),
        //     kept because it is the shape a corrupted wire actually takes, and
        //     because it forces a first-failure-only verifier to walk the whole
        //     loop before it can say no.
        let mut bad_cell = f.cols.clone();
        let last = bad_cell.len() - 1;
        bad_cell[last].1[m_rows - 1] += Goldilocks::one();
        assert!(!both(f.value, f.v.clone(), bad_cell, "tampered column cell"));

        // 5. ISOLATING FOR `verify_path`: honest column values, one sibling of the
        //    right length replaced. The codeword check passes on this proof, so
        //    only the Merkle check can refuse it.
        let mut bad_sibling = f.cols.clone();
        bad_sibling[2].2[0] = [0u8; 32];
        assert!(!both(f.value, f.v.clone(), bad_sibling, "wrong Merkle sibling"));

        // 6. ISOLATING FOR THE CODEWORD-CONSISTENCY CHECK — the terminal binding.
        //    A shifted `v'` with the correspondingly shifted value passes `dot`,
        //    and serving the honest columns at the query set `v'` ITSELF induces
        //    (`cols_for`) passes the index check and every Merkle path. What is
        //    left is `enc_j != combined`, and that is what must refuse it.
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let eq_col = eq_weights_gl2(&f.point[..lc]);
        assert!(!eq_col[0].is_zero(), "probe carries no signal: eq_col[0] == 0");
        let mut v2 = f.v.clone();
        v2[0] += Ext::one();
        let cols2 = f.cols_for(&v2);
        assert_ne!(
            cols2.iter().map(|c| c.0).collect::<Vec<_>>(),
            f.cols.iter().map(|c| c.0).collect::<Vec<_>>(),
            "the forged v must MOVE the query set, else this arm is the honest one"
        );
        assert!(!both(f.value + eq_col[0], v2, cols2, "forged v at its own query set"));
    }

    /// **`T` IS A PUBLIC PARAMETER AND IS NOT READ OFF THE PROOF.**
    ///
    /// `proof.cols` is prover-supplied and the query loop is the ONLY place the
    /// Merkle-path and codeword-consistency checks live. Without
    /// `proof.cols.len() != self.queries`, `cols = []` skips the loop entirely
    /// and leaves `dot(v, eq_col) == value` as the sole constraint — with `v`
    /// prover-supplied too, that is satisfiable for ANY claimed value.
    ///
    /// The MUTANT this gate exists to kill — delete that clause — survived
    /// `cargo test -p zkml-reduction -p zkml-verifier` with all 148 tests green.
    #[test]
    fn the_ligero_query_count_is_public_and_not_a_prover_choice() {
        let f = fixture();
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let eq_col = eq_weights(&f.point[..lc]);
        assert!(!eq_col[0].is_zero(), "probe carries no signal: eq_col[0] == 0");

        // v'[0] = v[0] + 1  =>  <v', eq_col> = value + eq_col[0].
        let mut v2 = f.v.clone();
        v2[0] += Goldilocks::one();
        let forged_value = f.value + eq_col[0];
        assert_ne!(forged_value, f.value, "the forgery must claim a DIFFERENT value");

        assert!(
            !accepts(&f, forged_value, v2, Vec::new()),
            "BREAK: an empty-cols Ligero proof was accepted for a forged opening value"
        );
        assert!(
            !accepts(&f, f.value, f.v.clone(), Vec::new()),
            "T is a public parameter: an under-queried proof must be refused even when honest"
        );
        let mut short = f.cols.clone();
        short.pop();
        assert!(
            !accepts(&f, f.value, f.v.clone(), short),
            "BREAK: a proof with T-1 query columns was accepted"
        );
        // The count is met, with T duplicates of one honest column: the indices
        // must track the transcript-derived query sequence position by position.
        let dup = vec![f.cols[0].clone(); f.pcs.queries];
        assert!(
            !accepts(&f, f.value, f.v.clone(), dup),
            "BREAK: T duplicate columns satisfied the count"
        );
        // Honest everything, one Merkle path truncated. A regression guard, not
        // an isolating gate: `verify_path`'s root comparison already refuses it.
        let mut short_path = f.cols.clone();
        short_path[0].2.pop();
        assert!(
            !accepts(&f, f.value, f.v.clone(), short_path),
            "BREAK: a truncated Merkle path was accepted"
        );
    }

    /// **THE RS CODEWORD-CONSISTENCY CHECK IS WHAT TIES `v` TO THE COMMITTED
    /// ROWS — the terminal binding of the sound inference path.**
    ///
    /// The isolating construction is a genuinely well-formed forgery: pick a
    /// wrong `v'` and the correspondingly shifted value, REPLAY the verifier's
    /// own transcript to learn the query set `Q'` that `v'` induces, and serve
    /// the HONEST committed columns and Merkle paths at `Q'`. It passes the count
    /// check, every index check and every Merkle path — the test asserts each
    /// path verifies independently, so the gate cannot silently degrade into "some
    /// other check caught it". The only thing false about it is that `v'` is not
    /// the eq_row-combination of the committed message.
    ///
    /// The MUTANT — delete `v_enc[*jq] != combined` — survived
    /// `cargo test -p zkml-reduction -p zkml-verifier` with all 148 tests green.
    #[test]
    fn ligero_codeword_consistency_binds_v_to_the_committed_rows() {
        let f = fixture();
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let n_enc = 2usize << lc;
        let eq_col = eq_weights(&f.point[..lc]);
        assert!(!eq_col[0].is_zero(), "probe carries no signal: eq_col[0] == 0");

        let mut v2 = f.v.clone();
        v2[0] += Goldilocks::one();
        let forged_value = f.value + eq_col[0];
        assert_ne!(forged_value, f.value);

        // Replay the verifier's transcript under v2 to learn Q', then serve
        // HONEST committed columns and paths at Q'.
        let mut ft = Transcript::new(b"tcb-ligero");
        ft.absorb_bytes(&f.c.root);
        absorb_opening(&mut ft, &v2);
        let cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> = (0..f.pcs.queries)
            .map(|_| {
                let jq = challenge_index::<Goldilocks>(&mut ft, n_enc);
                (jq, ref_col(&f.enc, jq), ref_path(&f.levels, jq))
            })
            .collect();
        assert_eq!(cols.len(), f.pcs.queries, "the forgery must satisfy the query-count check");
        for (jq, col, path) in &cols {
            assert!(
                verify_path(hash_col(col), *jq, path, &f.c.root),
                "the forgery must carry REAL committed columns — otherwise this gate is just \
                 re-testing the Merkle path"
            );
        }
        assert!(
            !accepts(&f, forged_value, v2, cols),
            "BREAK: a row-combination `v` that is not the committed message's, served with \
             genuine committed columns at its own query set, was accepted"
        );
    }

    /// **RT13-F — THE GRINDING BOUND, EXECUTED RATHER THAN ASSERTED.**
    ///
    /// The gate above shows that ONE forged `v` is refused. It does not show what
    /// happens to a prover who tries again, and red-team round 12 left "a stated
    /// grinding bound" open precisely because no document in this tree says what
    /// the transcript admits. This measures it.
    ///
    /// # The attack, and why it is cheap
    ///
    /// `verify_base` checks `⟨eq_col, v⟩ == value` BEFORE it absorbs `v`, so a
    /// forger has `m_cols − 1` free coordinates while still hitting any value it
    /// likes. It spends them on a polynomial `w` that VANISHES on a chosen set
    /// `S` of `m_cols − 1` domain points, scaled so that `⟨eq_col, w⟩ = δ ≠ 0`.
    /// Then `v' = v + w` opens the honest commitment to `value + δ` — a FALSE
    /// claim — and every codeword-consistency check at a queried column `j ∈ S`
    /// passes identically, because `encode(w)[j] = w(x_j) = 0` there.
    ///
    /// So the forgery succeeds exactly when the `T` transcript-derived query
    /// indices all land in `S`, which is `|S| / n_enc = (m_cols − 1) / 2·m_cols
    /// → 1/2` per query. The forger re-rolls `S` and tries again, and **an
    /// attempt costs one absorb of `m_cols` field elements plus `T` index
    /// squeezes** — no re-proving, because the query challenges are squeezed
    /// immediately after `v` and nothing else stands between them. This is what
    /// makes the exponent the whole security story: the work per attempt is a few
    /// microseconds.
    ///
    /// # What is measured
    ///
    /// The empirical success rate at `T ∈ {2, 4, 6}` over a fixed 2000 attempts.
    /// The break is asserted (accepts > 0 at every `T`, against a control that
    /// shows a single un-ground attempt is refused), and the rate is asserted to
    /// FALL with `T` — which is the claim `~2^-T` makes and the only part of it a
    /// test at these sizes can carry.
    ///
    /// # Why this is a finding and not a restatement of textbook Ligero
    ///
    /// `archive:soundness` §(b) prices this scheme at "~2^-T at T≈100" and
    /// `examples/stark_compose.rs` says "production: ~100+", while every
    /// production caller wrote the literal `LigeroPcs { queries: 40 }` —
    /// `src/bin/zkml_prove_to_file.rs`, `src/bin/zkml_train_run_prove.rs` and
    /// every headline bench. That was 2^-40 against an adversary who grinds, and
    /// the round-12 salt re-roll is a second, coarser handle on the same
    /// transcript. Nothing in the tree stated a grinding budget, so nothing said
    /// 40 was enough — and by its own documents it was not.
    ///
    /// **CLOSED 2026-08-31.** This test is what priced the exponent, and the
    /// exponent is what [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`] now
    /// sets to 241 for a conjecture-free `2^-100`. Production callers no longer
    /// write a literal at all — they construct through [`LigeroPcs::shipped`],
    /// so this exponent and the auditor's floor are one value. The test stays,
    /// and stays at small `T`: it measures the SHAPE of the curve, not the
    /// shipped point on it.
    #[test]
    fn rt13_f_the_query_set_can_be_ground_and_the_cost_is_exactly_the_exponent() {
        const ATTEMPTS: usize = 2000;
        let n_vars = 6usize;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let delta = Goldilocks::one();

        let mut rates = Vec::new();
        for &queries in &[2usize, 4, 6] {
            let pcs = LigeroPcs { queries };
            // `lc_split` moves the split with `T`, so the commitment shape is
            // T-dependent and cannot be hoisted out of this sweep.
            let lc = lc_split(n_vars, queries);
            let (m_cols, n_enc) = (1usize << lc, 2usize << lc);
            let (c, enc, levels) = ref_commit(&evals, n_vars, queries);
            let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).expect("the RS domain");
            let eq_col = eq_weights(&point[..lc]);

            // The vanishing polynomial of `S`, as `m_cols` coefficients.
            let vanish = |s: &[usize]| -> Vec<Goldilocks> {
                let mut co = vec![Goldilocks::zero(); m_cols];
                co[0] = Goldilocks::one();
                for (k, &j) in s.iter().enumerate() {
                    let r = domain.element(j);
                    for i in (1..=k + 1).rev() {
                        co[i] = co[i - 1] - r * co[i];
                    }
                    co[0] = -r * co[0];
                }
                co
            };

            let (value, v, honest_cols) =
                ref_open(&evals, &enc, &levels, &c.root, &point, n_vars, queries);
            let f = Fixture {
                pcs,
                c: c.clone(),
                enc: enc.clone(),
                levels: levels.clone(),
                point: point.clone(),
                value,
                v: v.clone(),
                cols: honest_cols,
                n_vars,
            };
            assert!(
                accepts(&f, f.value, f.v.clone(), f.cols.clone()),
                "control: the honest opening verifies at T={queries}"
            );

            let mut wins = 0usize;
            for _ in 0..ATTEMPTS {
                // A random `S` of `m_cols - 1` distinct domain points.
                let mut s: Vec<usize> = Vec::with_capacity(m_cols - 1);
                while s.len() < m_cols - 1 {
                    let j = (u64::rand(&mut rng) as usize) % n_enc;
                    if !s.contains(&j) {
                        s.push(j);
                    }
                }
                let w = vanish(&s);
                let d = eq_col.iter().zip(&w).fold(Goldilocks::zero(), |a, (x, y)| a + *x * *y);
                if d.is_zero() {
                    continue;
                }
                let scale = delta / d;
                let v2: Vec<Goldilocks> =
                    v.iter().zip(&w).map(|(a, b)| *a + *b * scale).collect();
                // The verifier's own transcript, replayed to learn the query set
                // THIS `v2` selects, then served the HONEST committed columns.
                let mut ft = Transcript::new(b"tcb-ligero");
                ft.absorb_bytes(&c.root);
                absorb_opening(&mut ft, &v2);
                let cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> = (0..queries)
                    .map(|_| {
                        let jq = challenge_index::<Goldilocks>(&mut ft, n_enc);
                        (jq, ref_col(&enc, jq), ref_path(&levels, jq))
                    })
                    .collect();
                if accepts(&f, value + delta, v2, cols) {
                    wins += 1;
                }
            }
            println!(
                "RT13-F  T={queries}: {wins}/{ATTEMPTS} forged openings accepted \
                 (predicted rate ((m_cols-1)/n_enc)^T = {:.4})",
                ((m_cols - 1) as f64 / n_enc as f64).powi(queries as i32)
            );
            assert!(
                wins > 0,
                "BREAK NOT REPRODUCED at T={queries}: grinding the query set must eventually \
                 open the honest commitment to a value it does not hold"
            );
            rates.push(wins);
        }
        // The exponent is the security. If this ever stops falling, the query
        // count has stopped buying anything.
        assert!(
            rates[0] > rates[1] && rates[1] > rates[2],
            "the success rate must fall with T: {rates:?}"
        );
    }

    /// **F-LEN — AN OVER-LONG ROW-COMBINATION IS A COMPLETE FORGERY, AND ONLY
    /// THE LENGTH EQUALITY REFUSES IT.**
    ///
    /// Mutation-found while gating the hiding pad: relaxing
    /// `proof.v.len() != m_cols + pad` to `proof.v.len() < m_cols` — in
    /// `verify_base` and `verify_ext` alike — left `-p zkml-reduction --lib
    /// hash_pcs` and `-p zkml-proto --lib hash_pcs` **entirely green**. A first
    /// attempt to kill it by appending ZEROS to `v` does NOT work:
    /// [`absorb_opening`] takes the whole of `v`, so a longer `v` moves the
    /// query set and the `*jq != q` clause refuses it. The length clause looked
    /// redundant. It is not.
    ///
    /// **The break.** Term (B) of
    /// [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES)
    /// rests on the difference `encode(v') − encode(v)` being a nonzero codeword
    /// of a code with message length `m_cols + pad`, so it vanishes on at most
    /// `m_cols + pad − 1` of the `n_enc` positions and a query catches it with
    /// probability `> 1/2`. Let `v` run to `n_enc` coefficients and that stops
    /// being true: the Lagrange polynomial `L_{j0}` of the evaluation domain
    /// vanishes at every position EXCEPT `j0`, so `v' = v + c·L_{j0}` matches
    /// the committed codeword everywhere but one place while opening to a
    /// DIFFERENT value. No grinding is needed — the prover fixes `v'` before the
    /// queries exist, and the forgery survives unless a query lands exactly on
    /// `j0`: probability `1 − (1 − 1/n_enc)^T`, which at the shipped `T = 241`
    /// and the fused `Wq`/`Wo` shape is under 1 %.
    ///
    /// Every OTHER clause is asserted to PASS below before the verdict is taken,
    /// so this cannot go green for the wrong reason. Both the base and the EXT
    /// path are forged: they are two copies of the clause, and killing one says
    /// nothing about the other.
    #[test]
    fn f_len_an_over_long_row_combination_is_a_forgery_and_is_refused() {
        use ark_ff::{Field, UniformRand};
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let (n_vars, queries) = (8usize, 12usize);
        let lc = lc_split(n_vars, queries);
        let (m_cols, m_rows, n_enc) = (1usize << lc, 1usize << (n_vars - lc), 2usize << lc);
        let mut rng = StdRng::seed_from_u64(41);
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (c, enc, levels) = ref_commit(&evals, n_vars, queries);
        let (honest_value, v, _) =
            ref_open(&evals, &enc, &levels, &c.root, &point, n_vars, queries);
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);

        // `L_{j0}[k] = (g^-j0)^k / n_enc`, so `encode(L)[j] = 1` at `j0` and 0
        // elsewhere — asserted, not assumed.
        let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).unwrap();
        let j0 = 3usize;
        let ginv = domain.element(j0).inverse().unwrap();
        let ninv = Goldilocks::from(n_enc as u64).inverse().unwrap();
        let lag: Vec<Goldilocks> = {
            let mut p = ninv;
            (0..n_enc)
                .map(|_| {
                    let out = p;
                    p *= ginv;
                    out
                })
                .collect()
        };
        let lag_enc = rs_encode_to(&lag, n_enc);
        for (j, e) in lag_enc.iter().enumerate() {
            let want = if j == j0 { Goldilocks::from(1u64) } else { Goldilocks::from(0u64) };
            assert_eq!(*e, want, "the Lagrange polynomial is wrong at {j}");
        }

        // The forged row-combination: FULL LENGTH, agreeing with the honest one
        // everywhere on the codeword except position `j0`.
        let scale = Goldilocks::from(7u64);
        let mut vf = v.clone();
        vf.resize(n_enc, Goldilocks::from(0u64));
        for (x, l) in vf.iter_mut().zip(&lag) {
            *x += scale * *l;
        }
        let forged_value = dot(&vf[..m_cols], &eq_col);
        assert_ne!(forged_value, honest_value, "the forgery claims the honest value");

        // Serve the HONEST committed columns at whatever the forged transcript
        // draws, exactly as a cheating prover would.
        let mut t = Transcript::new(b"f-len");
        t.absorb_bytes(&c.root);
        absorb_opening(&mut t, &vf);
        let qs: Vec<usize> =
            (0..queries).map(|_| challenge_index::<Goldilocks>(&mut t, n_enc)).collect();
        assert!(!qs.contains(&j0), "this seed's query set hits j0; the forgery would be caught");
        let cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> =
            qs.iter().map(|&j| (j, ref_col(&enc, j), ref_path(&levels, j))).collect();

        // EVERY OTHER CLAUSE PASSES. Stated as assertions so the refusal below
        // can only be the length equality.
        let vf_enc = rs_encode_to(&vf, n_enc);
        for (jq, col, path) in &cols {
            assert_eq!(col.len(), m_rows);
            assert_eq!(path.len(), n_enc.trailing_zeros() as usize);
            assert!(verify_path(hash_col(col), *jq, path, &c.root), "Merkle path fails at {jq}");
            let combined = (0..m_rows).fold(Goldilocks::from(0u64), |s, i| s + eq_row[i] * col[i]);
            assert_eq!(vf_enc[*jq], combined, "codeword consistency fails at {jq}");
        }

        // And the verifier REFUSES it, on the length alone.
        let pcs = LigeroPcs { queries };
        let proof = LigeroProof::from_parts(vf, cols);
        let mut vt = Transcript::new(b"f-len");
        assert!(
            !pcs.verify_base(&c, &point, forged_value, &proof, n_vars, &mut vt),
            "AN OVER-LONG `v` OPENED THE COMMITMENT TO A VALUE IT DOES NOT HOLD"
        );

        // ------------------------------------------------------------------
        // THE EXT TWIN — the path every weight opening in a whole-model proof
        // lands on, and a SEPARATE copy of the same clause.
        // ------------------------------------------------------------------
        let epoint: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let (ehonest, ev, _) =
            ref_open_ext(&evals, &enc, &levels, &c.root, &epoint, n_vars, queries);
        let eeq_col = eq_weights_gl2(&epoint[..lc]);
        let eeq_row = eq_weights_gl2(&epoint[lc..]);
        let mut evf = ev.clone();
        evf.resize(n_enc, Ext::zero());
        for (x, l) in evf.iter_mut().zip(&lag) {
            *x += lift2(scale * *l);
        }
        let eforged =
            eeq_col.iter().zip(&evf[..m_cols]).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        assert_ne!(eforged, ehonest, "the ext forgery claims the honest value");
        // The fixture needs a query set that misses j0; label 0 is the k = 2 one.
        let label = |k: u32| if k == 0 { b"f-len-ext".to_vec() } else { format!("f-len-ext-{k}").into_bytes() };
        let mut tag = 0u32;
        let eqs: Vec<usize> = loop {
            let mut et = Transcript::new_from_label(&label(tag));
            et.absorb_bytes(&c.root);
            absorb_opening_ext(&mut et, &evf);
            let eqs: Vec<usize> =
                (0..queries).map(|_| challenge_index::<Goldilocks>(&mut et, n_enc)).collect();
            if !eqs.contains(&j0) {
                break eqs;
            }
            tag += 1;
            assert!(tag < 64, "no label gives an ext query set that misses j0");
        };
        let ecols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> =
            eqs.iter().map(|&j| (j, ref_col(&enc, j), ref_path(&levels, j))).collect();
        for (jq, col, path) in &ecols {
            assert!(verify_path(hash_col(col), *jq, path, &c.root));
            let combined =
                (0..m_rows).fold(Ext::zero(), |s, i| s + eeq_row[i] * lift2(col[i]));
            assert_eq!(horner_ext(&evf, domain.element(*jq)), combined, "ext consistency at {jq}");
        }
        let eproof = LigeroProofExt::from_wire_parts(evf, ecols);
        let mut evt = Transcript::new_from_label(&label(tag));
        assert!(
            !pcs.verify_ext(&c, &epoint, eforged, &eproof, n_vars, &mut evt),
            "AN OVER-LONG EXT `v` OPENED THE COMMITMENT TO A VALUE IT DOES NOT HOLD"
        );
    }

    /// **THE HIDING PAD IS A SOUNDNESS CHANGE, AND THIS IS THE LEDGER.**
    ///
    /// [`pad_len`] spends its pad on the code's RATE, and the conjecture-free
    /// proximity term is a function of the rate — so turning hiding on at a fixed
    /// `T` LOWERS the soundness of every opening. That is why
    /// [`LigeroPcs::shipped`] returns a different `T` in the two modes, and this
    /// is the assertion that the different `T` is enough.
    ///
    /// Both arms priced in one process, so nothing here depends on which way
    /// `ZKML_PCS_HIDE` happens to be set when the suite runs.
    #[test]
    fn shipped_shapes_clear_100_bits_in_both_modes() {
        // Every width the sound inference path commits at real Llama-3.2-1B:
        // fused Wk/Wv (8 heads x 2^17), fused Wq/Wo (32 heads x 2^17), the x0
        // activation at seq 4096, the MLP triple, and the embedding/unembedding.
        // 17 is the PRE-batching per-head slice, kept as the narrowest case any
        // shipped configuration has used.
        const SHIPPED: [usize; 6] = [17, 20, 22, 23, 24, 28];
        let plain = zkml_verifier::sound_inference::MIN_PCS_QUERIES;
        for n_vars in SHIPPED {
            let b0 = pcs_soundness_bits(n_vars, plain, 0);
            let hidden = HIDING_PCS_QUERIES;
            let pad = hiding_pad_len(n_vars, hidden);
            let b1 = pcs_soundness_bits(n_vars, hidden, pad);
            // What the pad would have cost had `T` NOT moved with it — the number
            // that makes the `T` bump non-optional.
            println!(
                "[M] n_vars={n_vars:2}: T={plain} unpadded -> {b0:6.2} bits | \
                 T={hidden} K={K_MAX_OPENINGS} pad={pad} -> {b1:6.2} bits"
            );
            assert_eq!(pad, K_MAX_OPENINGS * hidden, "n_vars={n_vars}: the pad is not K*T wide");
            assert!(b0 >= 100.0, "n_vars={n_vars}: the UNPADDED arm lost bits");
            assert!(b1 >= 100.0, "n_vars={n_vars}: the hiding arm is below 2^-100");
        }
        // 342 IS SMALLEST at K = 6 — otherwise the bump would be cargo cult. The
        // narrowest shipped width is the binding one, and neither the 241 this
        // replaced nor the 260 a K = 1 pad would have needed survives.
        for t_low in [241usize, 260, 341] {
            let b = pcs_soundness_bits(17, t_low, K_MAX_OPENINGS * t_low);
            assert!(b < 100.0, "T={t_low} at K={K_MAX_OPENINGS} already clears 100 bits ({b:.2})");
        }
    }

    /// **HOW FAR DOES `K` GO, AND WHAT DOES IT BUY?** The costing sweep behind the
    /// amortisation window for a stable public model signature.
    ///
    /// # Why this exists
    ///
    /// A public signature `H` for a private checkpoint wants ONE commitment that
    /// never changes. Hiding wants the opposite: [`pad_len`] closes the queried
    /// column channel iff `k·T <= pad`, so a commitment reused across `N` proofs
    /// needs a pad `N` times wider. The resolution is to rotate the commitment
    /// every [`K_MAX_OPENINGS`] proofs and prove separately that the rotated
    /// commitment still holds the checkpoint `H` names — at which point `K` is the
    /// AMORTISATION DENOMINATOR of that second proof, and the question "how big
    /// can `K` be" stops being academic.
    ///
    /// Plain whole-model inference measures `k = 1` per proof and one proof covers
    /// a whole context, so the window is `K · S` tokens.
    ///
    /// # The replicas, and what pins them
    ///
    /// [`lc_split`] and [`pcs_soundness_bits`] both hardcode [`K_MAX_OPENINGS`]
    /// (deliberately — see `lc_split`'s note on why it must not be a function of
    /// anything thread-local), so a sweep over `K` needs parameterised copies. A
    /// copy that drifts would price a protocol we do not run, so this asserts the
    /// replicas reproduce **four independently published rows** of
    /// [`K_MAX_OPENINGS`]'s own table (`K` = 4, 5, 6, 7 ⇒ `T` = 513, 410, 342,
    /// 370) and agree with the real functions elementwise at the shipped point.
    ///
    /// # One deliberate deviation, stated
    ///
    /// The real [`lc_split`] waives the pad-room filter below
    /// `MIN_SHIPPED_QUERIES`, because [`pad_len`] returns 0 there and there is no
    /// promise to keep. The sweep applies the filter at every `T`, since it is
    /// asking what `T` a *shipped* parameter set would need. That is the same
    /// convention the published table used — it is what makes `K = 1` come out at
    /// 260 rather than at the unpadded 241.
    #[test]
    fn the_k_ladder_prices_the_amortisation_window() {
        const SHIPPED: [usize; 6] = [17, 20, 22, 23, 24, 28];
        /// Opening bytes in units of 8 B — `lc_split`'s own cost model:
        /// `2·m_cols` for the GF(p²) row-combination plus `T·m_rows` for the
        /// queried base columns.
        fn byte_cost(n_vars: usize, lc: usize, t: usize) -> u128 {
            (2u128 << lc) + (t as u128) * (1u128 << (n_vars - lc))
        }
        fn lc_split_k(n_vars: usize, t: usize, k: usize) -> usize {
            let need = k * t;
            (0..=n_vars)
                .filter(|&lc| (1usize << lc) / 2 >= need)
                .min_by_key(|&lc| byte_cost(n_vars, lc, t))
                .unwrap_or_else(|| {
                    (0..=n_vars).min_by_key(|&lc| byte_cost(n_vars, lc, t)).unwrap_or(0)
                })
        }
        fn bits_k(n_vars: usize, t: usize, k: usize) -> f64 {
            let m_cols = 1usize << lc_split_k(n_vars, t, k);
            let n_enc = 2.0 * m_cols as f64;
            let msg = (m_cols + (k * t).min(m_cols / 2)) as f64;
            let rho = msg / n_enc;
            let tf = t as f64;
            (tf * (2.0 / (1.0 + rho)).log2()).min(tf * (n_enc / (msg - 1.0).max(1.0)).log2())
        }

        // PIN 1 — at the shipped point the replicas ARE the shipped functions.
        for n_vars in SHIPPED {
            assert_eq!(
                lc_split_k(n_vars, HIDING_PCS_QUERIES, K_MAX_OPENINGS),
                lc_split(n_vars, HIDING_PCS_QUERIES),
                "n_vars={n_vars}: the lc_split replica drifted"
            );
            let real = pcs_soundness_bits(
                n_vars,
                HIDING_PCS_QUERIES,
                hiding_pad_len(n_vars, HIDING_PCS_QUERIES),
            );
            let mine = bits_k(n_vars, HIDING_PCS_QUERIES, K_MAX_OPENINGS);
            assert!(
                (real - mine).abs() < 1e-9,
                "n_vars={n_vars}: the soundness replica drifted ({real} vs {mine})"
            );
        }

        // The smallest `T` at which EVERY shipped width clears 2^-100.
        let min_t = |k: usize| -> Option<usize> {
            (1..=200_000usize).find(|&t| SHIPPED.iter().all(|&n| bits_k(n, t, k) >= 100.0))
        };

        // PIN 2 — four published rows of `K_MAX_OPENINGS`'s table, reproduced.
        for (k, want) in [(4usize, 513usize), (5, 410), (6, 342), (7, 370)] {
            assert_eq!(min_t(k), Some(want), "K={k}: the published T is not reproduced");
        }

        // The baseline both ratio columns are denominated in, and it is named:
        // ONE opening at each shipped width under the PRE-HIDING protocol,
        // `T = 241`, `pad = 0`, at that protocol's own byte-optimal split.
        const T_PLAIN: usize = 241;
        let base_lc = |n: usize| {
            (0..=n).min_by_key(|&lc| byte_cost(n, lc, T_PLAIN)).unwrap()
        };
        let base_bytes: u128 =
            SHIPPED.iter().map(|&n| byte_cost(n, base_lc(n), T_PLAIN)).sum();
        let base_verify: u128 =
            SHIPPED.iter().map(|&n| (T_PLAIN as u128) * (1u128 << base_lc(n))).sum();

        println!(
            "\n[M] THE K LADDER — T is the smallest query count clearing 2^-100 at every\n\
             shipped width; bytes and verify work are summed over the six widths and\n\
             denominated in ONE opening at the pre-hiding T={T_PLAIN}, pad=0.\n\
             `window` is K*S tokens: one consistency proof covers that many.\n"
        );
        // **THE COLUMN THAT DECIDES THE CEILING, and it is not `T`.** `m_rows` at
        // the narrowest shipped width. Ligero's opening reveals ONE random linear
        // combination of the `m_rows` rows; at `m_rows = 1` that combination IS
        // the message, so a single opening hands over the whole tensor and the
        // pad is masking nothing that was ever hidden. `m_rows = 2` is barely
        // better. Growing `K` forces `lc` up to make pad room, and `lc` is capped
        // at `n_vars` — so the narrow widths run out of ROWS long before they run
        // out of query budget. Any row below the floor is not a `K = k` row.
        const MIN_ROWS: usize = 4;
        println!(
            "   K |      T | lc@17 | rows@17 |  bytes |  verify | capped | window S=4096 | window S=32768"
        );
        println!(
            "-----|--------|-------|---------|--------|---------|--------|---------------|---------------"
        );
        for k in (1usize..=8).chain([12, 16, 24, 32, 48, 64, 96, 128, 192, 256]) {
            let Some(t) = min_t(k) else {
                println!("{k:4} |      — no legal T under 200 000 at every shipped width");
                continue;
            };
            let bytes: u128 =
                SHIPPED.iter().map(|&n| byte_cost(n, lc_split_k(n, t, k), t)).sum();
            let verify: u128 = SHIPPED
                .iter()
                .map(|&n| {
                    let m = 1u128 << lc_split_k(n, t, k);
                    (t as u128) * (m + ((k * t) as u128).min(m / 2))
                })
                .sum();
            // Does the `m_cols/2` cap bind at any shipped width? Where it does,
            // the pad masks fewer than `k` openings and the promise LAPSES — the
            // row is then not a `K = k` row at all, whatever `T` says.
            let capped = SHIPPED.iter().any(|&n| {
                let m = 1usize << lc_split_k(n, t, k);
                (k * t).min(m / 2) < k * t
            });
            let lc17 = lc_split_k(17, t, k);
            let rows17 = 1usize << (17 - lc17);
            println!(
                "{k:4} | {t:6} | {lc17:5} | {rows17:7} | {:5.3}× | {:6.3}× | {:6} | {:13} | {:13}{}",
                bytes as f64 / base_bytes as f64,
                verify as f64 / base_verify as f64,
                if capped { "YES" } else { "no" },
                k * 4096,
                k * 32768,
                if rows17 < MIN_ROWS || capped { "   <- NOT A REAL ROW" } else { "" },
            );
        }

        // THE CEILING, found rather than assumed: the largest `K` at which every
        // shipped width keeps a full `K·T` pad AND the narrowest keeps at least
        // `MIN_ROWS` rows to combine.
        let ceiling = (1usize..=256)
            .filter(|&k| {
                min_t(k).is_some_and(|t| {
                    let legal = SHIPPED.iter().all(|&n| {
                        let m = 1usize << lc_split_k(n, t, k);
                        (k * t).min(m / 2) == k * t
                    });
                    legal && (1usize << (17 - lc_split_k(17, t, k))) >= MIN_ROWS
                })
            })
            .max()
            .expect("some K is legal");
        let t_ceiling = min_t(ceiling).unwrap();
        println!(
            "\n[M] CEILING: K = {ceiling} at T = {t_ceiling} (rows@17 = {}, pad uncapped at every \n\
             shipped width). That is a {:.0}x wider amortisation window than K = {}, \n\
             for {:.3}x the opening bytes.\n",
            1usize << (17 - lc_split_k(17, t_ceiling, ceiling)),
            ceiling as f64 / K_MAX_OPENINGS as f64,
            K_MAX_OPENINGS,
            SHIPPED.iter().map(|&n| byte_cost(n, lc_split_k(n, t_ceiling, ceiling), t_ceiling)).sum::<u128>() as f64
                / SHIPPED.iter().map(|&n| byte_cost(n, lc_split_k(n, HIDING_PCS_QUERIES, K_MAX_OPENINGS), HIDING_PCS_QUERIES)).sum::<u128>() as f64,
        );
        // The ceiling is set by ROWS at the narrow width, not by queries: the
        // next K up still has a legal T. If this ever fails, the binding
        // constraint moved and the paragraph above is stale.
        assert!(
            min_t(ceiling + 1).is_some(),
            "K={} has no legal T — the ceiling is set by queries, not rows, and the \
             doc comment on MIN_ROWS is wrong",
            ceiling + 1
        );

        // **AND THE NARROWEST WIDTH IS A LEVER, NOT A CONSTANT.** `n_vars = 17` is
        // the PRE-batching per-head slice; the fused Wq/Wo commitment is already
        // 2^20. If the narrow slice stopped being committed on its own, the
        // ceiling moves — so this prices the ladder against the narrowest width
        // rather than treating 17 as given.
        println!("[M] THE CEILING AS A FUNCTION OF THE NARROWEST COMMITTED WIDTH\n");
        println!(" narrowest | max K | T at that K | window S=4096 | window S=32768");
        println!("-----------|-------|-------------|---------------|---------------");
        for narrow in 17..=23usize {
            let widths: Vec<usize> =
                std::iter::once(narrow).chain(SHIPPED.iter().copied().filter(|&n| n > narrow)).collect();
            let min_t_w = |k: usize| -> Option<usize> {
                (1..=200_000usize).find(|&t| widths.iter().all(|&n| bits_k(n, t, k) >= 100.0))
            };
            let Some(kmax) = (1usize..=4096)
                .filter(|&k| {
                    min_t_w(k).is_some_and(|t| {
                        widths.iter().all(|&n| {
                            let m = 1usize << lc_split_k(n, t, k);
                            (k * t).min(m / 2) == k * t
                        }) && (1usize << (narrow - lc_split_k(narrow, t, k))) >= MIN_ROWS
                    })
                })
                .max()
            else {
                println!("{narrow:10} |     — no legal K");
                continue;
            };
            let t = min_t_w(kmax).unwrap();
            println!(
                "{narrow:10} | {kmax:5} | {t:11} | {:13} | {:13}",
                kmax * 4096,
                kmax * 32768
            );
        }
        println!();
    }

    /// The pad is the FULL `K*T` at every shipped width — the `m_cols/2` cap in
    /// [`hiding_pad_len`] must never bind on a real one, because a capped pad
    /// masks fewer than `K` openings and so is not the promise
    /// [`K_MAX_OPENINGS`] makes.
    #[test]
    fn the_hiding_pad_is_never_capped_at_a_shipped_width() {
        let t = HIDING_PCS_QUERIES;
        for n_vars in 13..=28 {
            assert_eq!(
                hiding_pad_len(n_vars, t),
                K_MAX_OPENINGS * t,
                "n_vars={n_vars}: the pad is capped, so it masks fewer than K openings"
            );
        }
        // And it DOES bind below n_vars = 13, which is the honest statement of
        // where hiding stops being a promise: no split of a tensor that small
        // leaves room for `K*T` coefficients, so `lc_split` falls back to the
        // byte optimum and the pad truncates. No shipped weight is that small —
        // the narrowest is the 2^17 per-head slice.
        assert!(hiding_pad_len(12, t) < K_MAX_OPENINGS * t);
    }

    /// **THE PAD IS A PER-COMMITMENT ARGUMENT, AND NOTHING AMBIENT REMAINS.**
    ///
    /// Replaces `hiding_is_on_by_default_and_the_override_flips_it` and
    /// `set_default_yields_to_an_explicit_override_but_applies_otherwise`, which
    /// gated `ZKML_PCS_HIDE` and its thread-local override. Both are gone: the bit
    /// is an argument, so there is no default to assert and no thread for it to be
    /// local to.
    ///
    /// **Both arms are asserted in one call**, which is the shape the old
    /// `commit_many` gate got wrong — it set the value that EQUALLED the default,
    /// so fixed and broken code were indistinguishable. Here neither value is a
    /// default, because the parameter has none.
    #[test]
    fn the_pad_is_a_per_commitment_argument_with_no_ambient_default() {
        let t = HIDING_PCS_QUERIES;
        assert_eq!(pad_len(22, t, false), 0, "an OPEN commitment must not be padded");
        assert_eq!(pad_len(22, t, true), K_MAX_OPENINGS * t, "a HIDING commitment lost its pad");
        // Two commitments, one process, one thread, opposite answers — the thing a
        // process-wide flag could not say. This is the private-prompt row of
        // `HidingPolicy`'s table: `x0` hidden at `n_vars = 22`, a weight open at
        // `n_vars = 17`.
        assert_eq!(pad_len(17, t, false), 0);
        assert_eq!(pad_len(22, t, true), K_MAX_OPENINGS * t);
        // `T` does not move with the bit — the "declare 241 beside a padded proof"
        // hole. `shipped()` is one constant for both arms.
        assert_eq!(LigeroPcs::shipped().queries, t, "T must NOT move with the hiding bit");
        // Below the protocol floor there is no promise, so no pad — and see
        // `a_declared_pad_the_shape_cannot_deliver_is_refused` for why that is a
        // REFUSAL now rather than a silent zero.
        assert_eq!(pad_len(22, 241, true), 0, "a sub-floor T must not be padded");
    }

    /// **A COMMITMENT THAT DECLARES HIDING AND CANNOT GET IT IS REFUSED**, not
    /// silently unpadded. [`hiding_is_a_promise_here`] is the predicate both
    /// verifiers run; this is its law.
    ///
    /// The old behaviour at both of these was to accept: `pad_len` returned 0 at a
    /// sub-floor `T`, and `lc_split` fell back to the byte optimum below
    /// `n_vars = 13` so the pad truncated. Neither was visible in the verdict,
    /// which is exactly what "a commitment that opts OUT gets no promise and that
    /// must be visible" forbids.
    #[test]
    fn a_declared_pad_the_shape_cannot_deliver_is_refused() {
        let t = HIDING_PCS_QUERIES;
        // An OPEN commitment is never re-priced here — its floor is `shape_ok`'s
        // `pcs_queries >= MIN_PCS_QUERIES`, and unit-test widths must keep working.
        for n_vars in [7usize, 12, 13, 17, 22, 28] {
            assert!(hiding_is_a_promise_here(n_vars, 40, false), "n_vars={n_vars}");
            assert!(hiding_is_a_promise_here(n_vars, t, false), "n_vars={n_vars}");
        }
        // A HIDING commitment at a sub-floor `T` gets no pad at all.
        assert!(!hiding_is_a_promise_here(22, 40, true), "T=40 hiding must be refused");
        assert!(!hiding_is_a_promise_here(22, 241, true), "T=241 hiding must be refused");
        // …and a tensor too small for the pad gets a TRUNCATED one, which masks
        // fewer than `K` openings and costs bits with it: 65.9 at `n_vars = 12`.
        assert!(
            !hiding_is_a_promise_here(12, t, true),
            "a capped pad was accepted; it is worth {:.1} bits",
            pcs_soundness_bits(12, t, hiding_pad_len(12, t))
        );
        // 13 is the first width with a legal split, and it clears the floor.
        for n_vars in 13..=28 {
            assert!(
                hiding_is_a_promise_here(n_vars, t, true),
                "n_vars={n_vars}: a shipped hiding width was refused ({:.2} bits)",
                pcs_soundness_bits(n_vars, t, hiding_pad_len(n_vars, t))
            );
        }
    }

    /// [`lc_split`]'s pad reservation threshold and the auditor's floor are the
    /// same number, and must stay so: the split reserves room exactly for the
    /// parameter sets an auditor will accept.
    #[test]
    fn the_shipped_floor_is_the_split_threshold() {
        assert_eq!(MIN_SHIPPED_QUERIES, zkml_verifier::sound_inference::MIN_PCS_QUERIES);
        assert_eq!(HIDING_PCS_QUERIES, zkml_verifier::sound_inference::MIN_PCS_QUERIES);
    }
}
