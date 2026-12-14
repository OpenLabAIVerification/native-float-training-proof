//! **The byte-level half of the boundary.** A tiny, total, dependency-free codec.
//!
//! `VERIFIER_BOUNDARY.md` §6.2 recorded that the boundary achieved was TYPE-level
//! and not BYTE-level: the statement was wire-SHAPED (plain owned data) but there
//! was no wire. This module is the wire, and it lives HERE — in the crate with an
//! empty `[dependencies]` table — for three reasons:
//!
//! 1. **The format is the auditor's, not the prover's.** An auditor who can parse
//!    these bytes needs no prover code to know what it is being asked to believe.
//! 2. **It costs no dependency.** `boundary_crate_has_no_dependencies` is a
//!    mutation-tested enforcement gate (`verifier_boundary.rs`); adding `serde`
//!    here — even as a "neutral" dependency — turns it red and voids the
//!    handle-free property it protects. So the codec is ~200 lines of `std` and
//!    the gate stays green. That is not asceticism: the *reason* the gate is worth
//!    keeping is that a crate which cannot name `LigeroProverState` cannot
//!    accidentally serialize one.
//! 3. **It can be stricter than a general-purpose serializer.** See below.
//!
//! # Hostile input is the design constraint, not an afterthought
//!
//! A verifier that panics on a malformed proof has a denial-of-service bug at
//! best and an exploitable one at worst, and this repo has already found a
//! truncation that reached an out-of-bounds panic. Every function here returns
//! [`WireError`]; nothing indexes, nothing unwraps, nothing slices without a
//! bound check.
//!
//! The sharp edge in ANY length-prefixed format is the length prefix itself: a
//! tampered `Vec` length of `u64::MAX` makes a naive decoder try to allocate
//! 2^64 elements before it discovers there is no data. [`Reader::read_len`]
//! refuses any length exceeding the bytes actually remaining in the buffer — a
//! valid bound because every encodable element occupies at least one byte — so a
//! forged prefix is a clean `Err`, never an allocation. `Vec::with_capacity` is
//! then called on an already-bounded number.
//!
//! # Canonicality is the caller's job, and the caller is told so
//!
//! This module encodes `u64`s. It does not know what a field element is (naming
//! one would be the dependency the crate refuses). A decoder for a field element
//! must therefore reject non-canonical limbs itself — `zkml_proto::proof_wire`'s
//! `get_b` refuses any limb `>= p`, because two distinct byte strings decoding to
//! the same field element is exactly the malleability that makes a
//! "bit-exact round trip" claim vacuous.

use core::fmt;

/// Every way a byte string can fail to be a value of the requested type.
///
/// Deliberately an enum and not a string: the tamper gates assert on the VARIANT,
/// so "rejected for the right reason" is checkable and a decoder that starts
/// returning `Truncated` where it used to return `NonCanonical` is visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    /// Fewer bytes remain than the type needs.
    Truncated,
    /// A length prefix claims more elements than the remaining bytes could hold.
    /// The OOM guard: see the module docs.
    BadLength,
    /// A discriminant byte (`Option` tag, enum tag) is not a value the type uses.
    BadTag,
    /// A field limb is not the canonical representative (`>= p`), a `bool` byte is
    /// not 0 or 1, or a bounded integer is out of range.
    NonCanonical,
    /// The buffer decoded successfully but bytes remain. A proof with a payload
    /// stapled to the end is not the proof it decodes to.
    TrailingBytes,
    /// The framing magic or version does not match.
    BadFraming,
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            WireError::Truncated => "truncated input",
            WireError::BadLength => "length prefix exceeds the remaining bytes",
            WireError::BadTag => "unknown discriminant",
            WireError::NonCanonical => "non-canonical encoding",
            WireError::TrailingBytes => "trailing bytes after a complete value",
            WireError::BadFraming => "bad magic or version",
        };
        f.write_str(s)
    }
}

impl std::error::Error for WireError {}

/// The up-front reservation of a decoded `Vec`: at most `n`, and at most
/// the bytes left over `size_of::<T>()`, so an element whose memory exceeds
/// its wire bytes cannot make a crafted count reserve more than the input.
pub fn reserve_for<T>(n: usize, remaining: usize) -> usize {
    n.min(remaining / std::mem::size_of::<T>().max(1))
}

/// A bounds-checked cursor over a byte slice. The only way to read.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    /// Bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// The ONLY primitive that advances the cursor. Everything else goes through
    /// it, so "can this decoder read out of bounds?" is answered by reading one
    /// function.
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        if n > self.remaining() {
            return Err(WireError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8, WireError> {
        Ok(self.take(1)?[0])
    }

    pub fn bool(&mut self) -> Result<bool, WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            // A `bool` whose byte is 2 is not a `bool`. Accepting it would make
            // the encoding non-injective, so a "bit-exact round trip" gate could
            // pass while two byte strings meant the same proof.
            _ => Err(WireError::NonCanonical),
        }
    }

    pub fn u32(&mut self) -> Result<u32, WireError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self) -> Result<u64, WireError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    pub fn i64(&mut self) -> Result<i64, WireError> {
        Ok(self.u64()? as i64)
    }

    /// A LEB128 varint, **refusing every non-minimal encoding**.
    ///
    /// The reveal layer ships hundreds of millions of small integers — an
    /// exponent digit is 8 bits wide and a revealed magnitude was measured at
    /// under 2^29 — and a fixed `u64` slot spends 8 bytes on each of them. A
    /// varint spends as many bytes as the value needs.
    ///
    /// Minimality is not an optimisation here, it is the injectivity of the
    /// format. LEB128 admits arbitrarily many trailing `0x80` bytes for the same
    /// value, so a permissive decoder would let one proof be written as
    /// unboundedly many distinct byte strings — exactly the malleability
    /// [`Reader::bool`] and `get_b` already refuse, and it would make every
    /// bit-exact round-trip gate in this repo vacuous. Two rules enforce it: a
    /// multi-byte encoding may not end in a zero payload group, and no group may
    /// carry a bit past position 63.
    pub fn varint(&mut self) -> Result<u64, WireError> {
        let mut out: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.u8()?;
            let payload = u64::from(b & 0x7f);
            // Past 63 bits there is nowhere for the value to go, and at exactly
            // 63 only one bit remains — anything else would silently wrap.
            if shift >= 64 || (shift == 63 && payload > 1) {
                return Err(WireError::NonCanonical);
            }
            out |= payload << shift;
            if b & 0x80 == 0 {
                if shift > 0 && payload == 0 {
                    return Err(WireError::NonCanonical);
                }
                return Ok(out);
            }
            shift += 7;
        }
    }

    /// `n` packed bits, LSB-first within each byte, as written by
    /// [`put_bits`]. The unused high bits of the final byte MUST be zero, for
    /// the same injectivity reason [`Reader::varint`] refuses a non-minimal
    /// encoding: otherwise 2^k byte strings would decode to one bit vector.
    pub fn bits(&mut self, n: usize) -> Result<Vec<bool>, WireError> {
        let bytes = self.take(n.div_ceil(8))?.to_vec();
        if let Some(&last) = bytes.last() {
            let used = n % 8;
            if used != 0 && (last >> used) != 0 {
                return Err(WireError::NonCanonical);
            }
        }
        Ok((0..n).map(|i| bytes[i / 8] >> (i % 8) & 1 == 1).collect())
    }

    pub fn u128(&mut self) -> Result<u128, WireError> {
        let b = self.take(16)?;
        let mut a = [0u8; 16];
        a.copy_from_slice(b);
        Ok(u128::from_le_bytes(a))
    }

    /// `f64` travels as its IEEE-754 bit pattern, so the round trip is bit-exact
    /// for every value including `-0.0` and the NaN payloads (`to_bits`/
    /// `from_bits`, never a decimal formatting round trip).
    pub fn f64(&mut self) -> Result<f64, WireError> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A `usize` on the wire is a `u64`. A value that does not fit the running
    /// platform's `usize` is refused rather than truncated.
    pub fn usize(&mut self) -> Result<usize, WireError> {
        usize::try_from(self.u64()?).map_err(|_| WireError::BadLength)
    }

    pub fn arr32(&mut self) -> Result<[u8; 32], WireError> {
        let b = self.take(32)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(a)
    }

    /// **THE OOM GUARD.** Reads a length prefix and refuses any value larger than
    /// the bytes that remain.
    ///
    /// Sound because every element of every encodable type occupies at least one
    /// byte, so a sequence of `n` elements needs at least `n` bytes. A forged
    /// `u64::MAX` prefix therefore costs one comparison, not an allocation — the
    /// difference between a clean rejection and the process dying.
    pub fn read_len(&mut self) -> Result<usize, WireError> {
        let n = self.u64()?;
        let n = usize::try_from(n).map_err(|_| WireError::BadLength)?;
        if n > self.remaining() {
            return Err(WireError::BadLength);
        }
        Ok(n)
    }

    /// A length-prefixed byte string.
    pub fn bytes(&mut self) -> Result<Vec<u8>, WireError> {
        let n = self.read_len()?;
        Ok(self.take(n)?.to_vec())
    }

    /// A length-prefixed sequence, each element decoded by `f`.
    pub fn vec<T, F>(&mut self, mut f: F) -> Result<Vec<T>, WireError>
    where
        F: FnMut(&mut Reader<'a>) -> Result<T, WireError>,
    {
        let n = self.read_len()?;
        let mut out = Vec::with_capacity(reserve_for::<T>(n, self.remaining()));
        #[cfg(test)]
        tests::RESERVED.with(|c| c.set((out.capacity(), self.remaining())));
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }

    /// An `Option`, tagged `0` / `1`.
    pub fn opt<T, F>(&mut self, f: F) -> Result<Option<T>, WireError>
    where
        F: FnOnce(&mut Reader<'a>) -> Result<T, WireError>,
    {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            _ => Err(WireError::BadTag),
        }
    }

    /// Assert the value consumed the whole buffer.
    pub fn finish(&self) -> Result<(), WireError> {
        if self.is_empty() { Ok(()) } else { Err(WireError::TrailingBytes) }
    }
}

// ---------------------------------------------------------------------------
// writing — free functions over a `Vec<u8>`, mirroring `Reader` one for one
// ---------------------------------------------------------------------------

pub fn put_u8(w: &mut Vec<u8>, v: u8) {
    w.push(v);
}
pub fn put_bool(w: &mut Vec<u8>, v: bool) {
    w.push(v as u8);
}
pub fn put_u32(w: &mut Vec<u8>, v: u32) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_i64(w: &mut Vec<u8>, v: i64) {
    w.extend_from_slice(&(v as u64).to_le_bytes());
}
pub fn put_u128(w: &mut Vec<u8>, v: u128) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_f64(w: &mut Vec<u8>, v: f64) {
    put_u64(w, v.to_bits());
}
pub fn put_usize(w: &mut Vec<u8>, v: usize) {
    put_u64(w, v as u64);
}
/// Minimal LEB128. The decoder ([`Reader::varint`]) refuses anything else, so
/// this is the only encoding of `v` that will ever be accepted.
pub fn put_varint(w: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            w.push(b);
            return;
        }
        w.push(b | 0x80);
    }
}
/// Bits packed LSB-first, eight to a byte, high bits of the final byte zeroed.
/// The length is NOT written — the caller already knows it, and writing it twice
/// is how a length and its payload get to disagree.
pub fn put_bits(w: &mut Vec<u8>, v: &[bool]) {
    let mut byte = 0u8;
    for (i, &b) in v.iter().enumerate() {
        byte |= (b as u8) << (i % 8);
        if i % 8 == 7 {
            w.push(byte);
            byte = 0;
        }
    }
    if v.len() % 8 != 0 {
        w.push(byte);
    }
}
pub fn put_arr32(w: &mut Vec<u8>, v: &[u8; 32]) {
    w.extend_from_slice(v);
}
pub fn put_len(w: &mut Vec<u8>, n: usize) {
    put_u64(w, n as u64);
}
pub fn put_bytes(w: &mut Vec<u8>, v: &[u8]) {
    put_len(w, v.len());
    w.extend_from_slice(v);
}
pub fn put_vec<T, F: FnMut(&mut Vec<u8>, &T)>(w: &mut Vec<u8>, v: &[T], mut f: F) {
    put_len(w, v.len());
    for x in v {
        f(w, x);
    }
}
pub fn put_opt<T, F: FnOnce(&mut Vec<u8>, &T)>(w: &mut Vec<u8>, v: &Option<T>, f: F) {
    match v {
        None => w.push(0),
        Some(x) => {
            w.push(1);
            f(w, x);
        }
    }
}

// ---------------------------------------------------------------------------
// framing
// ---------------------------------------------------------------------------

/// Magic for a `(statement, proof)` container. Present so that pointing the
/// verifier at the wrong file is a `BadFraming`, not a confusing decode error
/// three levels deep.
#[cfg(not(feature = "field_k3"))]
pub const MAGIC: &[u8; 8] = b"ZKMLPRF1";
/// A `field_k3` (GF(p^3)) container: the other build refuses it at byte 0.
#[cfg(feature = "field_k3")]
pub const MAGIC: &[u8; 8] = b"ZKMLPRF3";

/// Bump on ANY encoding change. The decoder refuses anything else, because a
/// silently-reinterpreted proof is worse than an unreadable one.
///
/// * `2` — `BREAK3_RIDERS.md` rider 2: `LayerStatement::heads` (the per-row
///   softmax denominators) left the statement. The reader is POSITIONAL, so a
///   v1 file read as v2 would misparse every field after it; the version is
///   what turns that into a `BadFraming` instead.
/// * `3` — **FINGERPRINT BREAK #3**, both halves in ONE bump
///   (`COMMITTED_CAST_BUILD.md` §3.3: "one version bump between them, not
///   two"). `CastReduceProof` gained the committed (Design L) discharge and
///   `AttnHalfProof` / `MlpHalfProof` / `SoundHeadProof` gained the row-scale
///   certificate — every one of them an `Option` written with `put_opt_pw`, so
///   a v2 file read as v3 shifts by one presence byte at the FIRST cast and
///   misparses everything after it. The version is what makes that a refusal.
/// * `4` — `BREAK3_RIDERS.md` §2.7, the STATEMENT RELOCATION. The three RMSNorm
///   row-scale vectors left `SoundInferenceStatement` / `LayerStatement` for
///   `ModelSoundProof`. **The Fiat–Shamir image did not move one byte** — the
///   same vectors reach the same `absorb_row_scales` calls at the same points in
///   the stream — but the FILE layout did, on both sides of the frame, so a v3
///   file read as v4 would parse a Merkle root out of the middle of a row-scale
///   vector. Same reasoning as `2`: a positional reader makes the version the
///   only thing standing between a layout change and a silent misparse.
/// * `5` — **OPENING BATCHING**, a DECLARED FINGERPRINT BREAK. The `2·n_q +
///   2·n_kv` per-head attention weight openings (80 of a layer's 83 at
///   Llama-3.2-1B) became FOUR fused ones: `HeadProof` lost `wq_open`/`wo_open`,
///   `KvGroupProof` lost `wk_open`/`wv_open`, `AttnHalfProof` gained
///   `w_open`, and `LayerRoots`'s four attention fields carry ONE root each on
///   the inference path instead of one per head. Unlike `4` the Fiat–Shamir
///   image DID move: fewer openings, a batching sum-check and a squeezed `ρ`
///   per projection, and the absorbs now land after the kv loop rather than
///   inside the head loop. Both the statement and the proof are relaid out, so
///   a v4 file read as v5 misparses from the first head onwards.
/// * `6` — **THE `f64` TABLE DIGEST**, a DECLARED FINGERPRINT BREAK. The
///   wide-exp digit tables are now absorbed as COMMITTED PUBLIC INPUT: every
///   wide-exp absorb leads with `WideExpTables::absorb`, which is the config
///   (as before) FOLLOWED BY a Keccak digest of the config-plus-entries blob.
///   The file layout is unchanged — the tables are not on the wire, they are
///   derived from the config on both sides — but the Fiat–Shamir image moves at
///   the first softmax of the first layer, so a v5 proof cannot verify under a
///   v6 verifier and the version is what turns that into a refusal instead of a
///   sum-check that simply fails. Companion change with no wire effect at all:
///   `WideExpTables::new`, `silu_ref`, `silu_prime_ref` and the three
///   quantizers no longer call libm, so a verifier's accept/reject predicate no
///   longer depends on which `exp`/`log2` it links (measured: not one table
///   entry moves).
///
///   **`6` carries a SECOND transcript move, deliberately in the same bump**
///   (red team round 16, exposure 1): `verify_fused_head_opening` now absorbs
///   `c[0].root` before the batching sum-check, so the four fused attention
///   weight openings squeeze `r` and `ρ` from a record that already contains
///   the commitment they open. Also layout-neutral, also a refusal rather than
///   a misparse, and it moves only the RESIDENT inference goldens — the
///   training path runs `AttnWeightSide::Virtual` and the `_ext` faithful
///   family is not resident.
///
///   **and a THIRD: the lookup permutation is PACKED to its table's width.**
///   `arg.lookup` — one index per MLP activation, `L·S·d_ff` of them, 4.00 GiB
///   and 3.5 % of the Fiat-Shamir image at L=16 seq 4096 — carried every index
///   in a little-endian `u64` regardless of how few entries the table had. It
///   is now `lookup::perm_index_bytes(table_len)` bytes, preceded by the table
///   length (which decides the width and was bound by nothing before): 8× at an
///   fp8 alphabet, 4× at bf16, 2× at the all-distinct worst case this repo's
///   own projection assumes. The reveal image is MEASURED linear in `N`, so it
///   does not wash out with scale. Layout-neutral again — the perm on the WIRE
///   is unchanged, this is the absorbed side.
///
///   One bump for one declared break; no artefact exists between the commits.
///
/// * **7 — THE TOKENS ARE BOUND, AT BOTH ENDS** (2026-08-22). Not
///   layout-neutral, and not a re-absorb: this adds STATEMENT FIELDS
///   (`w_embed_root`, `token_ids`, `prompt_len`, `response`) and PROOF FIELDS (the
///   head's revealed logits row, the embedding-gather sum-check and its
///   opening), and it changes what the head's Fiat-Shamir point IS. Every `.zkp`
///   written before this commit is undecodable, deliberately: reading a v6 file
///   under the v7 layout would present an unbound proof as a bound one, which is
///   the exact confusion `--expect` exists to prevent.
///
/// * **8 — THE CAUSAL BLOCK COVER** (2026-08-25). The wide-exp reveal is no
///   longer ONE `s × s` record per head: it is one record per block of the
///   cover `zkml_reduction::resident::attn::sound::causal_blocks` derives from
///   `n_s_vars`, and the Q·Kᵀ reduction is one per block beside it. The strict
///   upper triangle outside the cover — 32.8 % of the score matrix at
///   `CAUSAL_BLOCK_DEPTH = 3` — is neither witnessed, revealed, absorbed, nor
///   chained; the verifier writes `exp = 0` there because the public additive
///   mask admits nothing else. NOT layout-neutral (a v7 reader would read one
///   head's first block as the whole matrix) and NOT transcript-neutral (the
///   absorb image shrinks and the challenge chain re-derives), so the four
///   resident FS goldens move by intent.
///
/// * **8 — THE REQUANT DOMAIN IS DECLARED** (2026-08-24). `DeclaredFracs` gains
///   `avn: Option<u32>`, one `put_opt` in the middle of the layer statement, so
///   the layout MOVES for every file — including `U`-domain ones, which write the
///   `None` byte. That is deliberate and it is the cheap half of the bump: the
///   alternative is a verifier that infers the requant domain from the SHAPE of a
///   proof field it was handed, which is the FS-ordering defect class this repo
///   has now found eleven times.
///
///   Nothing else moves. With `ZKML_REQUANT_HEAD_DOMAIN` unset — which at v8 meant
///   the `U` domain; since 2026-09-17 unset is the HEAD domain — `avn` is `None`,
///   the `attn.avn` exponent-ledger row is ABSENT, and every FS fingerprint is
///   byte-identical to v7's. Only the file layout breaks — v7 `.zkp` artefacts are
///   refused, not misread.
///
/// * **9 — TWO BREAKS, ONE VERSION** (2026-08-31). Both move the Fiat–Shamir
///   image and both re-pin the same golden tables, so they share a number: one
///   migration for a downstream reader beats two. `integration-0901` merged them
///   and re-harvested every golden ONCE on the combined tree — the digests in
///   the source are the combined ones, and neither branch's individually
///   re-pinned values survive.
///
///   **9a — THE PUBLIC CAUSAL MASK IS FACTORED OUT OF THE WIDE-EXP REVEAL.**
///   `WideExpMatrixProofExt` and `WideExpChainedProofExt` carry `rho: Vec<i64>`
///   in place of `deltas: Vec<u64>`: the residual after the public
///   `2^(CAUSAL_MASK_MAGNITUDE_LOG2 + frac)` mask term is subtracted at the
///   positions the index says are masked. The verifier re-adds it
///   (`zkml_reduction::stark::wide_exp_ext::verify_wide_exp_block_ext`) and
///   writes the masked `exp` itself, so the exp matrix and every downstream
///   claim are BIT-IDENTICAL — asserted elementwise on a real proof by
///   `resident::model::sound::tests::a_masked_position_cannot_carry_attention_weight`.
///
///   Not layout-neutral: the field is now a sign bitmap plus a `put_mags` run
///   (`proof_wire::put_is_packed`) rather than a varint per element, and a v8
///   reader would mis-parse it. Not transcript-neutral either, but only where
///   the mask bites: `Transcript::absorb_i64s` is byte-for-byte `absorb_u64s`
///   on a non-negative value, so the sites with no causal mask — the LM head /
///   CE softmax, the decode row, the training backward — keep their image
///   exactly under THIS half of the bump.
///
///   **9b — THE SOUNDNESS PARAMETER IS HONEST.**
///   [`crate::sound_inference::MIN_PCS_QUERIES`] goes `40 → 241`, and
///   `zkml_reduction::hash_pcs::lc_split` becomes a function of `(n_vars, T)`
///   instead of `n_vars` alone. Read that constant's doc for the derivation; the
///   short version is that `T = 40` bought about **17** conjecture-free bits, not
///   40, and `T = 241` buys 100 — while costing **0.81×** the bytes, because the
///   size-optimal row/column split makes the price of `T` grow as `√T`.
///
///   Layout-neutral, and transcript-breaking anyway: no field is added, moved or
///   removed, but every Ligero commitment is over a differently-shaped matrix, so
///   every Merkle root moves and every downstream challenge with it. A v8 reader
///   would derive `lc = n_vars / 2`, rebuild the wrong matrix shape, and REFUSE a
///   v9 proof rather than misread it — but it is the bump, not the arithmetic,
///   that makes that refusal explicit.
///
///   **Which goldens move, and a correction the merge forced.** On `maskfac-0828`
///   alone, `FS_GOLDEN_FAITHFUL_EXT` was the control that did NOT move — the
///   evidence that 9a was confined to the mask. Measured against v8 that control
///   is gone: 9b reaches every Ligero commitment in the tree, mask or no mask, so
///   **all six tables move**.
///
///   It survives as a narrower control, and the merge is what proved it: on the
///   combined tree `FS_GOLDEN_FAITHFUL_EXT` holds `tquery-0831`'s value
///   UNCHANGED, while the other five moved again when the two halves met. 9a
///   still demonstrably does not reach the mask-free sites — it just can no
///   longer demonstrate it by leaving a digest alone.
///
/// * **10 — THE COMMITTED WIDE-EXP IS ON THE WIRE** (2026-09-03).
///   `zkml_reduction::resident::attn::sound::HeadProof::wide_exp_c` gains a codec
///   (`zkml_reduction::proof_wire`), so a run under `ZKML_COMMITTED_WIDE_EXP=1`
///   can be written to a `.zkp` and verified BY ANOTHER PROCESS. Before this it
///   could not: `put` skipped the field, `get` reconstructed it empty, and the
///   arity screen at `resident/attn/sound.rs:872` then refused its own file.
///   Every number ever measured on that arm was an in-process number.
///
///   **Fiat–Shamir-neutral, and layout-breaking by 8 bytes per head.** The two
///   arms are mutually exclusive by that arity screen, so with the flag off —
///   the default, and every artefact this repo has shipped — the new field is
///   an empty `put_vec_pw`: an 8-byte length prefix of zero, no absorb, no
///   challenge. All six `fs_transcript_fingerprint_golden*` hold their v9
///   digests, which is the property that says the default path did not move.
///   A v9 reader handed a v10 file would take that prefix for the `scores_mm`
///   block count, so the bump is mandatory anyway.
///
///   Classified [`Break::Soundness`], and the empty-vector paragraph above is
///   exactly why that needs an argument. The classification is not about the
///   bytes, it is about what an accepting verifier ESTABLISHES, and the class
///   of files this bump makes expressible is the whole of it: **no v9 verifier
///   can accept a committed-arm proof at all**, so for that class v9
///   establishes nothing and v10 establishes the softmax over a COMMITTED exp
///   matrix — a different argument, with its own LogUp, its own commitments and
///   its own openings. That is version 3's grounds verbatim ("two arguments a
///   v2 verifier cannot check at all") and version 6's.
///
///   Two objections, both of which lose. **(a) "The verifier code already
///   shipped in v9."** It did — `verify_committed_wide_exp` and its call site
///   are v9 code — but a protocol version governs ARTEFACTS, and no v9 artefact
///   could carry the argument. An in-process arm is not a protocol. **(b) "The
///   committed arm is not STRICTER than the reveal arm, so a monotone soundness
///   floor over it is wrong-signed"** — the objection [`SOUNDNESS_EPOCH`] makes
///   below against a floor on the committed CAST version. It is right about
///   that floor and does not reach this classification: the epoch says which
///   fixes a BINARY has, not which arm a proof took, and an auditor at epoch 10
///   is not thereby asking for the committed arm. Which arm ran is still read
///   off the process on both sides and a mismatch is a refusal, never an
///   accept.
///
/// * **11 — `s_max` IS COMMITTED** (2026-09-04).
///   `CommittedWideExpProof::s_max`, one exact scalar per query row, is gone
///   from the committed arm; three row-arity column roots and five openings
///   stand where it was. It was the last exact function of `Q·Kᵀ` a fully
///   committed proof published — `docs/findings/complete-commitment.md` §2c
///   measured `s_max[0] = scaled[0,0]` bit-exactly against the control's GEMM,
///   eight entries per proof at `S = 32`.
///
///   **Fiat–Shamir-neutral with the flag off**, on the same grounds as 10: the
///   arity screen makes the two arms mutually exclusive, the reveal arm's
///   `WideExpMatrixProofExt` is untouched, and all six
///   `fs_transcript_fingerprint_golden*` hold their v10 digests. With the flag
///   ON the transcript moves at `absorb_statement` (three roots replace a
///   field-element run), the LogUp goes from two slots to four, and a v10
///   reader would take `sm_comms`'s length prefix for `s_max`'s.
///
///   Classified [`Break::Soundness`]. The clause the reveal arm spent on
///   `s_max` — `smax_ok`, an exact dyadic below `2^MAX_SMAX_BITS`, screened on
///   a published value — has no published value left to screen, so it is
///   enforced by construction instead: `s_max` is only ever READ as
///   `(SM_LO + 2^live·SM_HI − OFF)·2^-frac`, which is exact at `frac_bits` for
///   any limbs at all, and the two new LogUp slots bound the limbs to
///   `span + 1` bits, which a width screen in `verify_committed_wide_exp` keeps
///   inside the old one. A v10 verifier cannot check either of those slots, so
///   for the class of files this bump makes expressible v10 establishes
///   nothing — version 3's grounds, and version 10's own.
/// * **12 — THE MLP GATHER TABLE STOPS BEING THE DATA** (2026-09-04).
///   `MlpHalfProof` gains `gate_cast` and `gate_logup`, the two shapes
///   `ZKML_COMMITTED_MLP_LOOKUP`'s versions 1 and 2 demand
///   (`resident::mlp::sound::committed_mlp_lookup_version`). At version 0 the
///   gather table is `table_from_witness`'s — the DEDUPLICATED pre-activations,
///   in the statement, so `table.inputs[perm[i]]` IS `gate[i]` — and
///   `docs/findings/mlp-residual.md` §1 shows that is the observation side of
///   `Wgate`'s linear solve. Version 1 derives a 255-row table and moves the
///   rounding into a cast on `gate`; version 2 replaces the `perm` reveal with a
///   committed LogUp anchored on a Ligero commitment of `silu`.
///
///   **Fiat–Shamir-neutral with the flag off**, on the same grounds as 10 and
///   11: the two `Option`s are `None`, the dispatch refuses every shape
///   mismatch before a transcript operation, and all six
///   `fs_transcript_fingerprint_golden*` hold their v11 digests. Off, the file
///   grows by two `Option` tags — which is the whole reason the bump is
///   mandatory rather than optional.
///
///   Classified [`Break::Soundness`]. Both versions are arguments a v11 verifier
///   cannot run: version 1's gate cast is a rounding claim that has no v11
///   expression at that site, and version 2's LogUp plus anchor replaces a
///   revealed permutation with a multiset argument and two openings. A v11
///   reader handed either file would take `gate_cast`'s tag for
///   `gate_join`'s — version 3's grounds, and 10's and 11's.
///
///   What it does NOT establish, stated because the epoch is a claim about a
///   BINARY and not about an arm: version 1 still reveals `perm`, which on the
///   derived table is the fp8 rank, so `silu` remains exact there. Only version
///   2 removes it. Which version ran is read off the process on both sides and a
///   mismatch is a refusal, never an accept.
/// * **13 — THE MLP OPERAND EDGE CAN BE COMMITTED** (2026-09-05).
///   `MlpHalfProof` gains `h_committed`, the shape `ZKML_COMMITTED_MLP_H`
///   demands. Off, `cast_reduce_blocked` publishes every element of the SwiGLU
///   product and `out = h_op·Wdown` recovers `Wdown`; on, the site runs one
///   Design L instance at the tensor frac over a pre-shifted buffer, between two
///   public per-block `rowscale` calls, with one exhibited element per block.
///
///   **Fiat–Shamir-neutral with the flag off**, on the same grounds as 10, 11
///   and 12: the `Option` is `None`, the dispatch refuses both shape mismatches
///   before a transcript operation, and the six
///   `fs_transcript_fingerprint_golden*` hold their v12 digests. Off, the file
///   grows by one `Option` tag — which is why the bump is mandatory.
///
///   Classified [`Break::Soundness`]. A v12 verifier cannot run the arm at all,
///   and would take `h_committed`'s tag for `swiglu`'s first byte — version 3's
///   grounds.
///
///   What it does NOT yet establish, stated because the epoch is a claim about a
///   BINARY: the arm is validated at the MLP half only. Three exponent-ledger
///   rows still read the reveal, so a whole-model proof with the flag on does
///   not verify — `the_three_ledger_rows_and_where_their_numbers_come_from` measures
///   which and why. The flag is default off and the shape check refuses every
///   mismatch, so nothing accepts anything it should not; the arm is simply not
///   reachable end to end yet. **Superseded by 14**, which reaches it.
/// * **14 — THE COMMITTED MLP OPERAND EDGE REACHES THE WHOLE MODEL**
///   (2026-09-05). `HCommittedProof` gains one field, `odd`: the block, the
///   index, the sign and the magnitude of ONE element of `h` whose magnitude is
///   odd, fused into the same `exhibit_join` the per-block exhibit rides.
///
///   It exists for the exponent ledger's `mlp.h` row. `check_tightened_tz` pins
///   `h_frac` to `scale::tighten`'s answer from below by demanding
///   `min_i tz(m_i) == 0`, and on the committed arm there is no reveal to
///   minimise over; the per-block exhibit cannot stand in, because its elements
///   are argmaxes and a subset's minimum can only OVER-state the tightening
///   (MEASURED: 6 at the half fixture, 4 at the whole-model one, where the
///   buffer's own is 0). A minimum being zero is an EXISTENTIAL, so one odd
///   magnitude settles it exactly — this row is TIGHT, not a bound.
///
///   Two rows moved with it and neither is on the wire: `mlp.h_op` is now read
///   off the largest exhibited magnitude (free — `operand_frac(max_b mx_b)` IS
///   the tensor frac `verify_committed_h` already derives), and `mlp.h_op_s` off
///   `resident::mlp::sound::committed_blocked_operand_frac`, the FORMAT bound
///   `max_b(F − f_b) − K_MIN`. That last one is the only row here that is not
///   tight, and it is not a new policy: it is `committed_alphabet_frac` — red
///   team round 14's exposure 3 — with the public per-block residual added.
///   MEASURED at the multi-block whole-model fixture: `h_s` 22 against a bound
///   of 25, so `mlp.out` is declared at 34 rather than 31 of 62 mantissa bits,
///   and **the logits are bit-identical**. An exponent is not a value.
///
///   `committed_h_arm` also joins the flag to the cast discharge it is built on.
///   At 13 the arm fired on `ZKML_COMMITTED_MLP_H` alone, and where
///   `committed_cast_discharge` declined, the pre-shifted column fell back to the
///   reveal — producing a proof that carried `h_committed` AND a full reveal,
///   which `verify_committed_h` refuses. Fail-closed, but it is why the arm
///   never reached the whole-model path; the prover now refuses loudly instead.
///
///   **Fiat–Shamir-neutral with the flag off** — `h_committed` is `None`, so the
///   new field is not written and no transcript operation moved; the six
///   `fs_transcript_fingerprint_golden*` hold their v13 digests. Classified
///   [`Break::Soundness`]: with the flag on, a v13 reader would misparse
///   `HCommittedProof` from `odd` onwards, and an accepting v14 verifier
///   establishes a tightening row a v13 one could not have checked at all.
/// * **15 — THE HIDING PAD LEAVES THE ENVIRONMENT AND BECOMES PER-COMMITMENT**
///   (2026-09-14). `SoundInferenceStatement` gains one byte, `hiding`: a
///   [`HidingPolicy`](crate::sound_inference::HidingPolicy) mask saying which
///   CLASSES of commitment in this proof carry a Ligero hiding pad.
///
///   It exists because the pad width was `ZKML_PCS_HIDE`, a process environment
///   variable read by BOTH sides. That is coherent in process and unshippable out
///   of it: an out-of-process auditor learned the shape of the object it was
///   checking from its own environment rather than from the proof, so a hiding
///   proof met a non-hiding auditor, the two disagreed about `v.len()`, and the
///   auditor refused an honest proof. MEASURED: setting the flag on the prover
///   alone took `tests/out_of_process_verify.rs` from two failures to four,
///   because `lc_split` is deliberately flag-independent and `pad_len` was not.
///
///   A mask and not a bit, because hiding and the auditor's expectation channel
///   are mutually exclusive ON THE SAME COMMITMENT, by definition: an expectation
///   works by re-deriving a root and RECOGNISING it, and a hiding commitment
///   absorbs fresh OS entropy. A single global bit can only choose between
///   "everything hidden, nothing pinnable" and "nothing hidden"; a private PROMPT
///   wants `x0` hidden and the weights recognisable, which is a per-class
///   statement. `ModelExpectation::check` now refuses a proof that hides a class
///   it pins, naming the collision instead of reporting a root mismatch.
///
///   **Fiat–Shamir-neutral.** `hiding` is SPENT, not absorbed — exactly like
///   `pcs_queries`: the auditor derives each commitment's pad width from it and
///   `LigeroPcs::verify_ext` refuses any `v` of another length. No transcript
///   operation moved and the six `fs_transcript_fingerprint_golden*` hold their
///   v14 digests. Classified [`Break::Soundness`] on two grounds: a v14 reader
///   misparses the statement from `dims` onwards, and an accepting v15 verifier
///   establishes a pad width it used to be told by its environment — plus it
///   re-prices the declared shape against 100 conjecture-free bits, which closes
///   the "declare a `T` priced unpadded, ship a padded proof" hole that only
///   `LigeroPcs::shipped` being the sole constructor had been holding shut.
/// * **16 — THE FRACTION-TREE ARMS AND THE COMMITTED REQUANT REACH THE WIRE**
///   (2026-09-14). Three objects that verified IN PROCESS ONLY gain codecs:
///   `LeanCastProof::lookup` and `CommittedRequantProof::lookup` are written as
///   one discriminant byte (`0` LogUp, `1` fraction tree) then the arm, where the
///   LogUp arm used to be written bare and `put` PANICKED on the tree; and
///   `HeadProof::requant_c` travels as an `Option` where it used to be skipped on
///   write and rebuilt `None` on read. A `ZKML_CAST_FTREE=1`, `ZKML_REQUANT_FTREE=1`
///   or `ZKML_COMMITTED_REQUANT=1` file is therefore a `.zkp` an auditor can check.
///
///   **The discriminant is a parse guide, not a policy input.** Which lookup arm
///   is acceptable is still read from the verifier's own process
///   (`cast_ftree_on`, `requant_ftree_on`), and both verifiers refuse the arm they
///   did not ask for — so a prover writing the other byte gets a decode error or
///   a refusal, never a different argument accepted. Same contract as
///   `wide_exp_c` at version 10.
///
///   **Fiat–Shamir-neutral, and that is the check.** A codec moves no transcript
///   operation; the six `fs_transcript_fingerprint_golden*` digests hold their
///   v15 values at every flag setting, and a golden that MOVED under this bump
///   would be a defect, not a re-pin. Classified [`Break::Soundness`] on version
///   3's grounds: two arguments a v15 verifier cannot check at all, and a v15
///   reader misparses every committed cast from the tag byte onwards.
/// * **17 — THE LIGERO MASK ROW CLOSES CHANNEL B** (2026-09-15). A HIDING
///   commitment's opening shipped the combined row `v = eq_row(z)ᵀ·M` in the
///   clear; the v15 pad only appends columns to it, so `⌈m_rows/2⌉` honest
///   openings of FRESH hiding commitments recovered the tensor bit-exactly (32
///   proofs for the fused Wk/Wv — `hash_pcs::tests::channel_b_*`, executed). The
///   opening of a hiding commitment now carries a mask row: after the point, the
///   prover commits `Enc(r)` for `r ⊥ eq_col` (fresh per opening), the mask root
///   and the CLAIMED VALUE are absorbed, a blend `ρ ∈ GF(p²)` is squeezed, and
///   `v' = ρ·v + r` is shipped with the `T` mask symbols and their paths
///   (`LigeroProofExt::mask_root` / `mask_cols`). `v'` is uniform on the
///   hyperplane `⟨eq_col, ·⟩ = ρ·value` and reveals the value alone.
///
///   **The spike's construction was not sound and `ρ` is the repair**: with
///   `eq_col` known when `r` is drawn and `r` never seen, the verifier cannot
///   check `⟨eq_col, r⟩ = 0`, so `v' = v + r` reads `value + δ` for a `δ` of the
///   prover's choosing; binding the mask and the claim BEFORE `ρ` leaves one
///   `ρ` in `2^128` that shifts the value (`hash_pcs::absorb_mask_root_and_claim`,
///   the argument and the executed shift). The base-field `open`/`verify_base`
///   refuse a hiding commitment rather than offer an unmasked second door.
///
///   **Open commitments are byte- and transcript-identical to v16.** No mask,
///   `ρ = 1`, nothing absorbed; the six `fs_transcript_fingerprint_golden*` hold
///   their v15 digests, and a golden that MOVED would be a defect. The codec
///   gates the mask section on a length it already reads — a padded row is
///   strictly between two powers of two, an open one exactly `2^lc` — so a v16
///   auditor misparses a hiding proof from the mask root onwards and accepts an
///   open one unchanged. Classified [`Break::Soundness`]: an accepting v17
///   verifier establishes, of a hiding opening, that the shipped row is a
///   blend the prover could not steer — a binding a v16 verifier does not have,
///   because a v16 verifier cannot check a hiding opening at all.
/// * **18 — THE ROW SCALES ARE COMMITTED** (2026-09-16,
///   `ZKML_COMMITTED_ROWSCALE`, class S, default 0). `ModelSoundProof::attn_r` /
///   `mlp_rf` / `final_rf` published `(2L+1)·S` RMSNorm row scales in PLAINTEXT
///   — 1.031 MiB/proof at the reference shape
///   (`zkml-reduction/src/resident/model/sound.rs`, the `final_rf` doc). Layer 0's are
///   `round(2^k/rms(E[ids[i]]))|1`, a function of the token at position `i`
///   ALONE, MEASURED reproducible bit-exactly from the public embedding table
///   with all six committed arms AND `ZKML_HIDE=x0,weights` on
///   (`private-prompt.md` §A row 3 — the one prompt channel no flag in this tree
///   closed). On the new arm the vectors are empty and the proof carries instead
///   ONE Ligero commitment over their slot-major concatenation, the `2L+2`
///   per-site claims reduced by ONE `BatchClaimsProof`, ONE opening, and the
///   `2L+1` DECLARED leaf exponents `leaf_frac` can no longer be read off a
///   vector. The head additionally declares `final_rf[out.pos]`, the one entry
///   the argmax claim is stated in, tied to the commitment at a boolean point.
///
///   **The commitment root stands EXACTLY where the vector stood.**
///   `committed_rowscale::absorb_row_scale_root` writes the same
///   `ROWSCALE_TAG`, the same length framing, and the 32-byte root in place of
///   `8·len` bytes of vector, at the same three sites in the same order. So the
///   FLAG-OFF transcript is byte-identical to v17 and the six
///   `fs_transcript_fingerprint_golden*` do not move; flag-on it differs at
///   exactly those `2L+1` absorbs, plus the one batch and the one opening.
///   **Flag-off BYTES are not identical**: the section rides as an `Option` tag,
///   a `Vec` length and two more `Option` tags, so a flag-off proof is exactly
///   11 bytes longer and no pre-existing byte changes.
///
///   Hiding is DERIVED, not declared: the row scales are a function of the
///   PROMPT, so the commitment hides iff `x0` does (`HidingPolicy::X0`), read
///   off the `x0` commitment the auditor already built from `hiding`. `k = 1`
///   opening, so the pad is nowhere near `K_MAX_OPENINGS`.
///
///   Classified [`Break::Soundness`] on version 3's grounds: a v17 verifier
///   cannot check the committed arm at all — it has no batch, no opening and no
///   declared exponents to validate, and would read the section's bytes as the
///   `x0` opening. What the arm did NOT establish was named rather than implied:
///   `row_scales_are_positive_dyadics` is an O(2ⁿ) read of the plaintext and
///   does not survive commitment, so at versions 18-20 zero / negative /
///   non-dyadic entries were refused on the plaintext arm and NOT on this one.
///   **That hole is closed at version 21**; the flag stays class S and default 0
///   for the reasons the flag's own doc gives, not for that one.
/// * **19 — `token_ids` LEAVE THE STATEMENT** (2026-09-16,
///   `docs/findings/private-prompt.md` §B). `SoundInferenceStatement::token_ids`
///   became an `Option`, written behind a one-byte tag, and the embedding gather
///   grew a second arm. On the private arm nothing replaces the ids: `x0_root`
///   under `HidingPolicy::X0` IS the prompt commitment (`shape_ok` REQUIRES that
///   bit when the ids are absent), the head absorbs no ids, and
///   `embed_scatter::verify_embed_membership` proves the strictly weaker
///   statement "every row of `x0` is SOME row of the committed embedding table"
///   — a fraction-tree lookup of `2^n_s_vars` eq-folded rows into the `2^n_vocab_vars`
///   eq-folded table, with BOTH sides discharged by one Ligero opening each
///   (`x0_root` at `[r_λ ‖ ζ_w]`, `w_embed_root` at `[ζ_t ‖ r_λ]`) and the
///   multiplicity column COMMITTED rather than revealed, because revealing it
///   publishes the prompt's token multiset.
///
///   **The public arm is byte- and transcript-identical to v17 except for the
///   one tag byte**: the six `fs_transcript_fingerprint_golden*` digests hold
///   their v15 values, and a golden that MOVED under this bump would be a
///   defect. Classified [`Break::Soundness`] on version 3's grounds: a v17
///   verifier cannot check the membership argument at all, and it misparses
///   every v19 statement from the prompt tag onwards.
/// * **20 — A SECOND FOLD POINT FOR THE MEMBERSHIP ARGUMENT** (2026-09-16,
///   `docs/findings/private-prompt.md` §G step 1b). v19's argument was
///   `2^(n_s_vars+n_vocab_vars)·n_model_vars/p²` = **`2^-95.5`** at the reference
///   shape (`S = 2^12`, vocab `2^17`, `d_model = 2^11`) — BELOW this repo's
///   `2^-100` floor (`hash_pcs::MIN_SOUNDNESS_BITS`), because the union runs over
///   every (witness row, table row) PAIR. The private arm now ships
///   `embed_scatter::MEMBERSHIP_FOLDS` = 2 independent instances, both required
///   to accept, whose second fold point is squeezed after the whole of the first
///   instance's transcript; the union then runs over witness rows ONLY and the
///   per-row term is squared: `2^-202.8` at the reference shape, `2^-229.9` at
///   the gate fixture, COMPUTED by `embed_scatter::membership_soundness_bits` and
///   gated against the floor rather than asserted in prose. A `β`-folded pair of
///   points would have been `2^-99` and is not what is built.
///
///   **The instance count is NOT on the wire** — no length prefix, no declared
///   `folds`. It is a property of the protocol, and a prover that could write it
///   could write `1`.
///
///   **The public arm does not move.** Only `EmbedGatherProof::Private`'s bytes
///   change, so a public-prompt `.zkp` is byte-identical to its v19 self and the
///   six `fs_transcript_fingerprint_golden*` digests hold their v15 values.
///   Classified [`Break::Soundness`], and it is the cleanest instance of that
///   class in this table: **a v19 verifier accepts an argument below the floor**
///   — it reads the first instance, stops, and calls a `2^-95.5` statement
///   verified. It also misparses the second instance's bytes as whatever follows
///   the gather.
/// * **21 — THE COMMITTED ROW SCALES ARE RANGE-CHECKED** (2026-09-16,
///   `committed_rowscale::verify_rowscale_range`). Version 18 committed the
///   `2L+1` row-scale vectors and, in doing so, dropped the structural screen
///   `resident::attn::sound::row_scales_are_positive_dyadics` — an O(2ⁿ) read of a
///   vector that is no longer on the wire. **A v20 verifier accepts a committed
///   ZERO row scale**, i.e. a proof in which one token row's RMSNorm
///   normalization has simply been deleted, and equally a negative one, a
///   non-dyadic one, or a mantissa with an inflated declared `leaf_frac`.
///
///   The committed column becomes the INTEGER MANTISSA `u = r·2^k_slot` rather
///   than `r` itself (`k_slot` is the already-declared, already-ledger-validated
///   `ModelSoundProof::rowscale_fracs`; every consumer reads `u·2^-k_slot`, a
///   public rescaling of an opened value). Every entry of that column — padding
///   included, which is why the padding is ONES — is then looked up under the
///   affine map `w = (u−1)/2` in the public table `{0, …, 2^(B−1)−1}`,
///   `B = committed_rowscale::ROW_SCALE_MAG_BITS = 20`, by a LogUp-GKR fraction
///   tree through the same `logup_ftree_verify::verify_ftree_virtual_with` seam
///   the committed cast, the committed requant and the private-prompt membership
///   argument already use. Positive, non-zero, integral, ODD and bounded, in one
///   argument; the oddness is what pins the declared `leaf_frac`, which the
///   plaintext arm got for free by DERIVING it.
///
///   **Still ONE commitment and ONE opening.** The tree's witness is the
///   committed column itself under a public affine map, so its witness-side tie
///   is the single claim `ũ(ζ) = 2·w(ζ) + 1`, folded into the
///   `BatchClaimsProof` that already discharged the `2L+2` site claims — `2L+3`
///   now. The table is a compiled-in range, so nothing about it is HANDED to the
///   verifier: `absorb_table` binds the tag and `B`, and the table's MLE is the
///   closed form `Σ_b 2^b·ζ_b` rather than a `2^19`-entry scan.
///
///   **Flag-off is one byte longer** (the range argument's `None` tag) and the
///   flag-off TRANSCRIPT does not move at all, so the six
///   `fs_transcript_fingerprint_golden*` hold their v15 values; one that moved
///   would be the defect. Classified [`Break::Soundness`] in its plainest form:
///   **a v20 verifier accepts a zero row scale on the committed arm.**
/// * **22 — THE COMMITTED WIDE-EXP GETS ITS FRACTION-TREE LOOKUP ARM**
///   (2026-09-16, `ZKML_WEXP_FTREE`, `committed_wide_exp::WexpLookup`). The
///   third and last of the reveal families to get one, and the one with the most
///   at stake: the LogUp arm publishes a `|table|`-row multiplicity vector PER
///   CAUSAL BLOCK per head per layer, and `|table|` is `2^live_delta_bits +
///   2^hi_bits` — `2^25 + 2^hi` at the production attention config. That single
///   term is why a committed wide-exp proof is 39.3× the reveal's bytes at
///   §8.8 and 2 731× at the toy shape. The tree commits the multiplicity column
///   instead: one 32-byte root and one opening, flat in `|table|`.
///
///   `CommittedWideExpProof::lookup` becomes a TAGGED enum — one discriminant
///   byte then the arm, the same `LOOKUP_TAG_LOGUP`/`LOOKUP_TAG_FTREE` byte
///   `CastLookup` and `RequantLookup` have carried since v16 — so **a v21
///   reader misparses every committed wide-exp block from `denom` onwards**, and
///   a v21 verifier cannot check the tree arm at all. Version 3's grounds.
///
///   **Flag-off, the `.zkp` moves by EXACTLY ONE BYTE AND IT IS THIS FIELD.**
///   MEASURED, not reasoned: `zkml_prove_to_file` at the default shape under
///   `9de6ff7` and under this commit, `cmp -l` — same length, one differing
///   position, offset 9, `21 -> 22`. The committed block vector is empty on the
///   reveal arm so there is no tag to write, and the six
///   `fs_transcript_fingerprint_golden*` hold their v15 values unchanged. That
///   is a stronger statement than v21's, which grew an `Option` tag. With the
///   family flag ON and `ZKML_WEXP_FTREE=0` the file grows by exactly one byte
///   per committed block and the transcript not at all.
/// * **23 — THE PERM INDICES ARE VARINTS** (2026-09-16,
///   `docs/findings/sequence-flat-attention.md` F2). `ChainedLookupProof::perm`
///   — the MLP gather permutation, one index per row of the SiLU table — was
///   written with `put_usize`, a fixed 8 bytes per entry, when an index is
///   `< 2^n_vars` and three bytes at the deployed widths. The census put
///   `lookup_perm` at 4 294 967 424 B of the 51 880 075 123 B reference `.zkp`
///   (8.3 %), almost all of it that fixed width. `put_varint` is the LEB128
///   every other small integer on this wire already uses. Nothing absorbed
///   moves — `perm` enters the transcript as field elements, not as these
///   bytes — so the six `fs_transcript_fingerprint_golden*` hold. Classified
///   [`Break::Layout`]: the bytes moved and the claim did not; a v22 reader
///   misparses every proof from the first perm entry on, and a v23 verifier
///   establishes exactly what a v22 one did.
///
/// * **NOT A BUMP — 2026-09-17, THE HEAD-DOMAIN REQUANT BECOMES THE DEFAULT**
///   (F1, `docs/findings/sequence-flat-attention.md` §7). Recorded here because
///   "no bump" is a JUDGEMENT and an unrecorded one is indistinguishable from an
///   oversight.
///
///   `resident::model::faithful_inference::requant_head_domain` now defaults ON, so a
///   default-configuration `.zkp` requants `av` at `S × d_head` before the `Wo`
///   projection instead of `U` at `S × d_model` after it. Three things it does
///   NOT do, and each of them is what a bump would be for:
///
///   1. **No byte of the layout moves.** `avn: Option<u32>` has been in
///      `DeclaredFracs` since v8 and `HeadProof::requant` keeps its type; only
///      its ELEMENT COUNT changes, and the wire has always read that off the
///      declared shape. A v23 reader parses a post-F1 file and a post-F1 reader
///      parses a v23 file.
///   2. **The accept set does not move.** BOTH requant domains have been
///      accepted since v8. The verifier does not read a flag or a version to
///      decide which one ran: it derives the arm from the VALIDATED exponent
///      ledger row `attn.avn` (`resident/attn/sound.rs`, `pubp.avn`), which is
///      exactly the "derives rather than is handed" discipline a bump would
///      otherwise be recording.
///   3. **Neither [`Break`] variant fits.** Not `Layout` — no bytes moved. Not
///      `Soundness` — an accepting verifier establishes precisely what it
///      established before, about whichever domain the ledger declares.
///
///   What DID move is the CODE DEFAULT, i.e. the model arithmetic a
///   default-configured PROVER runs, so all five resident
///   `fs_transcript_fingerprint_golden*` tables re-pinned (and
///   `FS_GOLDEN_FAITHFUL_EXT`, the non-resident control, did not). A transcript
///   that moves because the prover chose a different (already-accepted) arm is
///   not a fingerprint BREAK: the same binary run under
///   `ZKML_REQUANT_HEAD_DOMAIN=0` reproduces every pre-F1 digest exactly, which
///   a real break could not do. The fidelity price is a KL one and it is quoted
///   with the goldens: `KL(U ‖ head) = 1.3954·10⁻² nats` at L=16, seq 512, real
///   Llama-3.2-1B width.
/// * **24 — ONE α PER LAYER: THE FRACTION TREE'S TABLE SIDE IS PAID 16× PER
///   PROOF INSTEAD OF 2 048×** (2026-09-17, `ZKML_WEXP_SHARED_ALPHA`,
///   `docs/findings/exp-chain-lookup.md` §5/§7 decision Q1). The tree's table
///   side is `O(|table|)` per lookup INSTANCE — `arg.ftree.gkr` 5.9 s +
///   `arg.ftree.mcommit` 2.9 s over `2^26` leaves, `DISCHARGE_FLOOR.md` §8.11.6 —
///   and there was one instance per causal block, because α was squeezed per
///   block: `4 blocks × 32 heads × 16 layers = 2 048` per reference proof.
///   LogUp/ftree is LINEAR in the witness multiset, so `B` blocks over one table
///   are ONE identity with `B` witness sides and ONE table side:
///   `Σ_b Σ_{i∈W_b} 1/(α−w_i) = Σ_j (Σ_b m_b[j])/(α−t_j)`.
///
///   `committed_wide_exp::WexpLookup` gains a third discriminant
///   (`LOOKUP_TAG_FTREE_SHARED = 2`) carrying the block's WITNESS SIDE alone, and
///   `AttnHalfProof` gains `wexp_shared: Option<FTreeSharedTableProof>` — the
///   layer's one table side, aggregated multiplicity commitment and its opening.
///   A v23 reader misparses every attention half from `kv` onwards, and a v23
///   verifier cannot check the arm at all. Classified [`Break::Soundness`] on
///   version 3's grounds, and on a second: what an accepting verifier
///   ESTABLISHES about the lookup is now a statement over the UNION of the
///   layer's blocks, bound to a single α squeezed after every block's columns.
///   That is the same conjunction — a witness value not in the table has no
///   column position to be counted in, in any block — at a union
///   Schwartz–Zippel bound, `(Σ_b N_b + |table|)/p²` = `2^-97.4` at the
///   reference layer against the per-block `2^-101.3`.
///
///   **Flag-off, the `.zkp` grows by EXACTLY ONE BYTE PER ATTENTION HALF and it
///   is the new `Option` tag** — v21's shape, not v22's. MEASURED, not reasoned:
///   `zkml_prove_to_file` at the default shape under `cd7d458` and under this
///   commit, `cmp -l` — `123 961 → 123 962 B`, and the differences are the
///   version field at offset 9 (`23 → 24`), the enclosing length prefix at
///   offset 860 (`214 → 215`), and a `0` tag inserted at offset 54 678 after
///   which everything shifts by one. The transcript does not move at all with
///   the flag off (nothing is absorbed and no challenge is squeezed), so the six
///   `fs_transcript_fingerprint_golden*` hold their v15 values; one that moved
///   would be the defect.
///
/// * **NOT A BUMP — 2026-09-17, THE `s_max` LIMB COLUMNS HIDE UNDER A PRIVATE
///   PROFILE** (`committed_wide_exp::sm_n_vars`,
///   `docs/findings/activation-commitment-hiding.md` §0.3–4 / §6.1). Recorded
///   here because "no bump" is a JUDGEMENT and an unrecorded one is
///   indistinguishable from an oversight.
///
///   The committed wide-exp's three `s_max` limb columns are the one committed
///   ACTIVATION family that ONE honest proof over-determines: `m_rows` is 1–4 at
///   their natural `n_row_vars`, so channel B's `⌈m_rows/2⌉` openings are
///   already served and `open_ext` ships `eq_rowᵀ·M` in the clear. They are now
///   committed at `n_row_vars + committed_rowscale::n_pad_vars(.., QUERIES,
///   private)` — zero-extended to 13, the first width
///   `hash_pcs::hiding_is_a_promise_here` accepts at `T = 342` — and padded,
///   iff `AttnPublic::private_run`. Three things it does NOT do:
///
///   1. **No flag-off byte moves.** `n_pad_vars` returns 0 when `hide` is false,
///      so an `open` run commits and opens at exactly the width it did before.
///      MEASURED, not reasoned: `zkml_prove_to_file` at the default shape under
///      `57da71c` and under this commit, `cmp` — **byte-identical, 123 964 B**,
///      and `the_open_profile_is_byte_identical_to_a_flag_off_run` holds. The
///      six `fs_transcript_fingerprint_golden*` therefore do not move; one that
///      did would be the defect.
///   2. **Nothing is added to, or removed from, the wire.** The codec is
///      unchanged — `sm_comms` is still three roots and the openings are still
///      length-prefixed `LigeroProofExt`s. What changes under a private profile
///      is the LENGTH of `v` and the presence of the mask row, both of which the
///      auditor DERIVES from the statement's `HidingPolicy`. A v24 verifier
///      handed a private v24 proof from this commit parses it and REFUSES it at
///      `verify_ext`, loudly; it does not misparse and it cannot accept.
///   3. **Neither [`Break`] variant fits.** Not `Layout` — no flag-off byte and
///      no flag-off transcript byte moved. Not `Soundness` — an accepting
///      verifier establishes precisely what it established before; the pad and
///      the mask row are a ZERO-KNOWLEDGE property, not a binding one, and the
///      zero-extension names the same multilinear on the same cube.
///
///   **This is version 24's own precedent, one commit earlier.** `9c8e6b8` gave
///   the four fraction-tree MULTIPLICITY columns the same treatment — derived
///   class, private-only byte move, `VERSION` unchanged, "the hide bit is not on
///   the wire" — and this is the same class of change on the same policy bit.
///
/// * **25 — TWO INDEPENDENT α's: THE SHARED-α ARM'S FLOOR IS A GATE**
///   (2026-09-21, `shared-alpha-floor-0921`, RED TEAM `redteam-shared-alpha-0921`
///   finding H1). Version 24's union Schwartz–Zippel bound
///   `(Σ_b N_b + |table|)/p²` is **`2^-97.5`** at the reference layer
///   (`B = 128`, `Σ_b N_b = 2^30.4`, `|table| = 2^26`) — BELOW this repo's
///   `2^-100` floor (`hash_pcs::MIN_SOUNDNESS_BITS`) — and nothing computed or
///   checked it; the number lived in a doc comment, exactly as v19's `2^-95.5`
///   did. The arm now runs `logup_ftree_verify::SHARED_ALPHA_INSTANCES` = 2
///   independent instances, ALL required to accept, whose second α is squeezed
///   after the whole of the first instance's transcript (its `B` witness sides,
///   its table side, its `m` opening). The polynomial is the same one for both
///   — the committed columns and the aggregated `M` are bound before the first
///   α, and every instance's per-block leaf claim is discharged against those
///   same columns — so the per-instance probability simply squares:
///   **`2^-195.0`** at the reference layer, `2^-220.0` at the gate fixture,
///   COMPUTED by `logup_ftree_verify::shared_alpha_soundness_bits` and REFUSED
///   below the floor by `committed_wide_exp::verify_wexp_shared_lookup` rather
///   than asserted in prose. A narrower α scope (4 heads, `2^-100.4`) was priced
///   and not taken: 0.4 bits of margin is one sequence-length doubling from
///   being negative again.
///
///   `WexpLookup::FTreeShared` carries `SHARED_ALPHA_INSTANCES` witness sides
///   per block and `FTreeSharedTableProof` that many table sides, `m_at`s and
///   `m_at` openings — against ONE `m_comm`, because `M = Σ_b m_b` is
///   α-independent (two openings against `hash_pcs::K_MAX_OPENINGS` = 6). Each
///   block also pays ONE EXTRA SET of lookup-point column openings, and that is
///   not overhead: a witness side's leaves are virtual, so without an opening at
///   instance `k`'s own `ζ_k` that instance is an argument about a multiset the
///   prover may pick after seeing α₂, and the bound would not square.
///
///   **The instance count is NOT on the wire** — no length prefix, no declared
///   count, v20's rule: a prover that could write it could write `1`.
///
///   **It composes with the `s_max` width fix above.** Those limb columns are
///   opened at the lookup point, so they are opened ONCE PER INSTANCE, at
///   `sm_point(ζ_k^row, ..)` and against the derived hiding class — the claim is
///   a function of `ζ_k` and one opening cannot serve both α's. They HIDE under
///   a private profile, so `hash_pcs::K_MAX_OPENINGS` is live on them for the
///   first time: `SM_LO`/`SM_HI` reach 3 of 6 and `SM_T0` 2. The privacy bit
///   rides on `committed_wide_exp::StagedBlock`, derived from
///   `AttnPublic::private_run` in phase 1 and read in phase 3, so the class a
///   column was STAGED under and the class it is OPENED under cannot differ.
///
///   Shipped in the same commit: phase 1 returns a
///   `committed_wide_exp::StagedBlock` token that nothing outside that module
///   can construct, phase 2 takes `&[StagedBlock]` and screens its length
///   against the PUBLIC block count, and phase 3 CONSUMES it (finding H2 — the
///   "block staged after α" forgery is now unconstructible rather than one
///   moved line away, and H3, the unconstrained `M`, is voided by the same
///   ordering).
///
///   **The public arm does not move.** `wexp_shared` is `None` and
///   `WexpLookup::FTreeShared` is never written with the flag off, so a
///   default-arm `.zkp` is byte-identical to its v24 self apart from the version
///   field, and the six `fs_transcript_fingerprint_golden*` digests hold their
///   v15 values; one that moved would be the defect. Classified
///   [`Break::Soundness`] in v20's exact words: **a v24 verifier accepts an
///   argument below the floor** — it reads the first instance, stops, and calls
///   a `2^-97.5` statement verified.
/// * **26 — THE COMMITTED WIDE-EXP FUSES ITS COLUMNS AND BATCHES ITS OPENINGS**
///   (2026-09-21, `ZKML_WEXP_FUSED`, `committed_wide_exp::FusedWexpArm`,
///   `docs/findings/polylog-pcs.md` §VERDICT/§9). A block used to carry ELEVEN
///   Ligero roots (8 element-arity columns + 3 `s_max` limbs) and TWENTY-NINE
///   separate openings at eight distinct points. It now carries TWO roots — the
///   columns concatenated slot-major, one fusion per arity/hiding class — and
///   TWO openings, every claim having been reduced to one point by a
///   `verify_batch_claims` sum-check. The layout is `committed_rowscale`'s:
///   `msg[slot·2^n + i]`, so a claim on slot `s` at `z` is a claim on the fusion
///   at `[z ‖ bin(s)]` and the constraint arithmetic does not move at all.
///
///   MEASURED (`examples/ligero_aspect_probe -- layer`, `T = 342`, real
///   `lc_split`, private profile): one reference layer's wide-exp opening bucket
///   **2 713 859 840 B → 293 786 976 B, 9.24× SMALLER**; at the gate fixture on
///   the real codec, a block is **3 940 846 B → 1 717 343 B, 2.29× SMALLER**.
///   Fusing WITHOUT batching is a 3.6× REGRESSION, which is why the two halves
///   are one flag.
///
///   **[`Break::Soundness`], and not for a byte reason.** The accept set MOVES:
///   a v25 verifier cannot check the fused arm at all (it has no batch
///   sum-check to run and no slot algebra to check the openings against), and
///   what an accepting verifier establishes changes — 29 direct PCS openings
///   become ONE opening plus a Schwartz–Zippel reduction over a random `α`, so
///   the statement is a union bound where it was a conjunction. Version 3's
///   grounds, the same grounds v24 took for the shared `α`.
///
///   **What moves flag-off.** `CommittedWideExpProof` gains a discriminant byte
///   (`FUSED_TAG_OFF`/`ON`, the `WexpLookup` shape) and `e_at_proof` becomes a
///   length-prefixed vector like the seven `*_proof` fields beside it, so a
///   committed block grows by NINE bytes with `ZKML_WEXP_FUSED=0`. Under
///   `ZKML_PRIVACY_PROFILE=open` there are no committed wide-exp blocks at all,
///   so the open-profile file does not move IN LENGTH and the only byte that
///   differs is `wire::VERSION` itself at offset 9 — the same statement v22 and
///   v24 made, and the strongest one available, since the version number is in
///   the file. MEASURED: `zkml_prove_to_file` at the default shape under this
///   commit is **123 964 B**, the figure `tests/out_of_process_verify.rs`'s
///   reveal control prints and the one v24's paragraph quotes. The six
///   `fs_transcript_fingerprint_golden*` hold their v15 values; one that moved
///   would be the defect.
///
/// * **28 — THE LOGIT ROWS ARE COMMITTED** (2026-09-22,
///   `ZKML_COMMITTED_LOGIT_ROW`, class S, default 0,
///   `zkml_reduction::committed_logit_row`,
///   `docs/findings/committed-logit-row-built.md`). `SoundHeadProof::logit_rows`
///   published `R·2^n_vocab_vars` field elements — with the public operand
///   `normed[p]`, `vocab` EXACT linear equations in `W_unemb` per claimed
///   position, so the unembedding fell bit-exactly in `⌈d_model/R⌉` honest
///   proofs (**4 at `R = 513`**, `docs/findings/whole-response-statement.md`
///   §2.6). On the arm the rows ship EMPTY and the head carries ONE Ligero
///   commitment over the decoded MANTISSAS and the argmax difference limbs, the
///   `R` declared maxima, two evaluation scalars, a SHARED-α fraction-tree range
///   lookup, one `BatchClaimsProof` and ONE opening.
///
///   **[`Break::Soundness`], and on two independent grounds.** A v27 verifier
///   cannot parse the head's new section and has no range argument to run; and
///   what an accepting verifier ESTABLISHES moves in both directions — the index
///   tie stops being a plaintext comparison over every entry and becomes a
///   committed lookup, which is version 21's exact situation one argument later.
///   The `MAX_LOGIT_BITS` screen on every ENTRY is not reproduced (only the `R`
///   declared maxima are screened); it is fail-closed liveness by its own doc,
///   and the range argument pins every entry to a window the integer order is
///   the field order on, but the accept set is not the same set.
///
///   **What moves flag-off: NOTHING.** The committed section is written exactly
///   when `logit_rows` is EMPTY — a plaintext head always writes
///   `R·2^n_vocab_vars ≥ 2` elements there — so an open-profile `.zkp` is the
///   v27 file byte for byte and the only byte that differs is `wire::VERSION`
///   itself at offset 9. That is v22's, v24's and v26's statement, and the
///   strongest one available. The six `fs_transcript_fingerprint_golden*` hold:
///   the root is absorbed where the rows were, under the SAME domain tag and at
///   the same point in the stream (`absorb_output_claim_root`), so flag-off the
///   transcript is byte-identical too.
///
///   `EXPECT_VERSION` is UNCHANGED. The auditor does not need to be told the
///   arm: it reads it off the proof's profile bundle, exactly as it does for
///   `ZKML_COMMITTED_ROWSCALE`, and the arm screen refuses a shape its own flag
///   did not ask for.
///
/// * **30 — THE SUFFIX TIE** (2026-09-23, `docs/findings/suffix-gather-design-2026-09-23.md`
///   construction (a), decided by Pierre the same day). The private-prompt arm
///   could not express teacher forcing — no `token_ids`, and the membership
///   gather proves only "every `x0` row is SOME row of `E`" — so `shape_ok` and
///   the head refused `prompt_len < 2^n_s_vars` there and the arm proved ONE
///   position. `EmbedGatherProof::Private` now carries an `Option<SuffixTieProof>`
///   after its two folds: one fold point, two degree-2 sum-checks and one opening
///   each of `x0` and `E`, tying every row of the public run
///   `[prompt_len, 2^n_s_vars)` to the table row its PUBLIC id names —
///   `response[0..R-1]`, then pad id 0 (`embed_scatter::verify_embed_suffix`).
///   Its presence is the STATEMENT's: required iff `prompt_len < 2^n_s_vars`,
///   refused otherwise, in `verify_model_sound_views`' arm screen.
///
///   **[`Break::Soundness`].** What an accepting verifier establishes moves in
///   the strengthening direction: a private-prompt accept can now be a whole
///   RESPONSE with its fed tokens and its pad bound, where v29 could only say
///   one argmax. A v29 reader misparses every v30 private-arm proof (one more
///   tag byte after the folds). Version 27's grounds, on the arm v27 left out.
///
///   **What moves on the other arms: NOTHING.** The public gather's bytes are
///   untouched and the tie absorbs only on the private arm with a short prompt,
///   under its own tag `zkml/embed/suffix-tie/v1`, so an `open` or
///   `private-weights` `.zkp` differs from its v29 self in the version field
///   alone, and the six `fs_transcript_fingerprint_golden*` hold. A
///   full-window private-prompt proof grows by exactly one byte (the `None`
///   tag). `EXPECT_VERSION` is UNCHANGED: every field the expectation compares
///   (`prompt_len`, `response`, `eos_ids`, the arm, the roots) is the same field
///   with the same meaning, and `x0_root` is still `0` and still unpinned under
///   `--private-prompt`.
/// * **31 — `s_max` IS LOOKED UP ONCE PER ROW** (2026-10-01, issue #100 lever A,
///   `docs/findings/leaf-count-scope-2026-10-01.md` §2.1). The committed
///   wide-exp's SHARED-α arm proved one virtual witness per block per α of
///   `4·2^n_vars` leaves, two of whose four slots were the row-arity `s_max`
///   limbs BROADCAST over every column of their row. Each block now carries TWO
///   witness sides per instance (`committed_wide_exp::SplitSides`): an element
///   side over `{lo + λ·t0, hi + μ}` (`n_vars + 1` variables) and a row side over
///   `{SM_LO + λ·SM_T0, SM_HI + μ}` (`n_row_vars + 1`), both in the SAME layer
///   identity against the same table and `M`. The row claims move from the row
///   half of `ζ` to the row side's own `ζ_row`; the claim and opening counts per
///   block do not move. Wexp witness leaves `172·L·S²` → `86.03·L·S²`.
///
///   **[`Break::Layout`].** What an accepting verifier establishes is the SAME
///   statement — every residual limb and every `s_max` limb is a table entry —
///   since membership does not see multiplicity. The bytes and the Fiat–Shamir
///   image move (one more side per block per α, the element side one variable
///   shorter), and the computed bound moves in the strengthening direction only
///   (`2^-195.0` → `2^-196.9` at the reference layer, `shared_alpha_soundness_
///   bits`), so a policy pinned at epoch 30 loses nothing by accepting it. The
///   per-block `Logup` / `FTree` arms keep the broadcast form and their bytes.
///
/// * **NOT A BUMP — 2026-10-02, `HidingPolicy::ACTIVATIONS` (issue #99).** The
///   statement's `hiding` byte gains bit 2: the committed wide-exp's FUSED
///   element-arity column hides, a conjunction with `weights`/`x0`, and every
///   private bundle sets it. The CLASS existed since v26 (`ZKML_HIDE=
///   activations`, read from the environment on both sides); what moves is
///   WHERE the auditor learns it — from the statement, so an `--expect`
///   auditor can derive the pad width. No layout byte moves: `hiding` was
///   already a `u8` and `HidingPolicy::well_formed` already refused undefined
///   bits, so a v30 reader handed a proof with the bit REFUSES it at
///   `shape_ok`, loudly, and cannot accept. `open` is untouched (the bit is
///   never set there), so the six `fs_transcript_fingerprint_golden*` hold.
///   Neither `Break` fits — the pad and mask row are a zero-knowledge property,
///   and an accepting verifier establishes what it established before — which
///   is this file's own 2026-09-17 precedent for the `s_max` limbs.
///
/// * **32 — THE SLOT-COLLAPSED FUSED BATCH** (2026-10-02, #109 P2,
///   `docs/findings/softmax-argument-floor-2026-10-02.md` §8). The fused
///   wide-exp arm's ELEMENT-ARITY claim batch (`FusedWexpArm::col_batch`) ran one
///   sum-check over the whole `2^(n_vars + 3)` fusion. It now runs over `2^n_vars`:
///   after the claims, the prover sends the slot values at each claim point that
///   no claim names (`FusedWexpArm::col_extra`, 24 `GF(p²)` per block), the
///   verifier absorbs them under `zkml/claimbatch/slot-collapse/v1`, squeezes a
///   slot point `ρ`, collapses each point's 8 slot values to
///   `Σ_s eq(ρ,s)·Y[k][s]`, batches those `m` claims, and opens the SAME fused
///   root at `r ‖ ρ ‖ 0^pad`. The row-arity batch is unchanged.
///
///   **[`Break::Layout`].** The bytes and the Fiat–Shamir image move — a v31
///   reader misparses the fused arm at `col_extra` — but what an accepting
///   verifier ESTABLISHES does not: the same claims on the same committed
///   multilinear, discharged by one opening of the same root. The
///   Schwartz–Zippel error of the reduction moves from `(N − 1 + 2(n + 3))/p²` to
///   `(3 + m − 1 + 2n)/p²` (`N` 32 claims, `m` 7 points on the shared arm),
///   i.e. TIGHTER, and both are below `2^-120` per block. Version 5's grounds
///   (a different batching of the same openings), not version 26's (which
///   replaced direct openings by a reduction for the first time).
///
///   **What moves on the other arms: NOTHING.** Only `ZKML_WEXP_FUSED` reaches
///   the batch, so a default-arm `.zkp` differs from its v31 self in the
///   version field alone and the six `fs_transcript_fingerprint_golden*` hold.
///   `EXPECT_VERSION` and [`SOUNDNESS_EPOCH`] are UNCHANGED. Composes with v31's
///   split sides: the row side's `ζ_row` claims land in the ROW-arity batch, so
///   the element batch keeps its 7 points (`COL_POINTS_MAX`).
///
/// * **NOT A BUMP — 2026-10-03, THE MLP GATE LOGUP HIDES UNDER
///   `HidingPolicy::ACTIVATIONS`** (issue #99 D2, `docs/findings/activation-
///   hiding-2026-10-02.md` §8). The `silu` anchor and the LogUp's `h0`/`h1`
///   (`resident::mlp::sound::GateLogupProof`, `ZKML_COMMITTED_MLP_LOOKUP=2`)
///   commit with the `K·T` pad and each of their six openings carries a mask
///   row, iff the run is private and the statement carries the bit. The 2026-
///   09-17 `s_max` grounds, point for point: (1) **no layout byte moves** —
///   `GateLogupProof`'s codec is unchanged; what changes is the LENGTH of each
///   opening's `v` and the presence of its mask row, which the codec already
///   signals by that length and the auditor DERIVES from the statement; (2)
///   **`open` is untouched** — the bit is never set there, so the open arm
///   commits and opens exactly as before and the seven
///   `fs_transcript_fingerprint_golden*` hold (measured); (3) **no mixed pair
///   accepts** — a pre-D2 auditor handed a D2 private proof derives the
///   family OPEN and `verify_ext` refuses the `v.len()`/mask mismatch, and a
///   D2 auditor handed a pre-D2 private proof refuses the same way with the
///   sign flipped. The bit existed (v31); a new class reading it is a
///   zero-knowledge property and the accepted statement is unchanged, so
///   neither `Break` fits. **Recorded here rather than taking a number**:
///   the brief reserved 35 (#115 32, P6 33, #122 34) for the Layout case,
///   which this is not.
///
/// * **33 — THE PUBLIC MASK COLUMN IS NOT COMMITTED** (2026-10-03, #109 P6,
///   `docs/findings/softmax-argument-floor-2026-10-02.md` §11). The committed
///   wide-exp block committed EIGHT element-arity columns; the eighth, `mm`, is
///   the causal block mask, a public function of the block's position. It is
///   gone from the committed set (`N_COLS` 8 → 7): the as-built arm ships one
///   root and its openings fewer, every `open_lk` / `open_zc` set is 7 values
///   long, `out_at` is `[lo, hi]`, and the fused arm's eighth slot is zero
///   filler that is neither claimed nor shipped as a hole (`slot_layout`'s
///   `n_live`; 21 holes per block, not 24). The verifier evaluates
///   `block_mask_mle` at the zero-check point and at the emitted point instead
///   of reading an opening, and the zero-check's `mm·(mm−1) = 0` slot is a pad.
///
///   **[`Break::Layout`].** The bytes and the Fiat–Shamir image move on the
///   committed wide-exp arms. What an accepting verifier ESTABLISHES does not:
///   until v32 the committed `mm` column was pinned to the same closed form by
///   one opening at the emitted point, so it was the public indicator up to a
///   Schwartz–Zippel term `n_vars/p²`; now it is the public indicator exactly,
///   and that term is gone (TIGHTER, the v32 grounds). Nothing the verifier
///   was HANDED unchecked is now derived — the value was handed AND tied; this
///   is not version 22-class. **What moves on the other arms: NOTHING** —
///   `ZKML_COMMITTED_WIDE_EXP` is default off, so a default-arm `.zkp` differs
///   from its v32 self in the version field alone and the six
///   `fs_transcript_fingerprint_golden*` hold. `EXPECT_VERSION` and
///   [`SOUNDNESS_EPOCH`] are UNCHANGED. Numbering: 31 = #108, 32 = #115 (P2),
///   33 = this, 34 = #122, 35 reserved.
///
/// * **34 — THE REQUANT COLUMNS ARE FUSED AND HIDE** (2026-10-03, issue #99 D3,
///   `docs/findings/activation-hiding-2026-10-02.md` §7). Stacked on #129
///   (P6, v33).**
///   Under `HidingPolicy::ACTIVATIONS` (every private bundle) the committed
///   softmax requant's 14 per-head columns are ONE hiding Ligero commitment
///   (`committed_requant::FusedRequantArm`) and its 44 openings one batch plus
///   one opening, carrying the pad and the mask row. `CommittedRequantProof`
///   gains `fused: Option<..>` and its two terminal openings become `Vec`s
///   (one as built, none fused), so EVERY committed-requant proof's bytes move
///   (two length prefixes and a `None` tag on the as-built arm). **[`Break::
///   Layout`]**: the constraint system and the claims it discharges are the
///   same; the batch adds `≤ 2^-121.5` (`FusedRequantArm`'s doc) beside
///   Ligero's own error, and the pad is a zero-knowledge property. `open` runs
///   no committed requant, so the six `fs_transcript_fingerprint_golden*` hold.
/// * **35 — `mlp.normed` IS COMMITTED UNDER THE PRIVATE CAST VERSION** (2026-10-04,
///   issue #123, `docs/findings/cast-size-gate-privacy-2026-10-03.md`).
///   `MlpHalfProof` gains `normed_exhibit: Option<(u32, bool, u64)>` after
///   `normed_wide_join` — one tag byte when `None`. Under `ZKML_COMMITTED_CAST=2`
///   (every private bundle) site B3 runs Design L instead of the reveal, which
///   published `S × d_model` elements per layer at EVERY shape, and ships the
///   argmax of the wide `normed` in their place, fused with the wide claim in
///   `normed_wide_join`. The `mlp.normed_op` ledger row reads the exhibit's
///   magnitude; Design L's empty exception list bounds the max from above.
///   **[`Break::Soundness`]**, version 10's grounds: an argument no v34 verifier
///   can check. `open` (versions 0/1) differs from its v34 self in the version
///   field and one `None` byte per layer, and the FS goldens (version 1, pinned
///   by `CommittedCastOverride`) hold.
pub const VERSION: u32 = 35;

/// What one [`VERSION`] bump changed. See [`SOUNDNESS_EPOCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Break {
    /// The bytes moved and the claim did not. A file written under the previous
    /// version misparses (or the Fiat–Shamir image differs), so the bump is
    /// mandatory — but a verifier at the previous version, given a proof it CAN
    /// read, establishes exactly the same thing about the run.
    Layout,
    /// The bump changed what an accepting verifier ESTABLISHES: a binding that
    /// did not exist, a Fiat–Shamir ordering that was exploitable, a value the
    /// verifier used to be handed and now derives, a soundness parameter.
    Soundness,
}

/// One entry per [`VERSION`], `VERSION_BREAKS[v - 1]` describing version `v`.
/// Each is a judgement over that version's paragraph above, and it is written
/// HERE AND NOWHERE ELSE — a prose table restating the classifications would be
/// the same value in two places, which is how `FTREE_QUERIES` and two
/// `LOOKUP_QUERIES` were still `40` after the `T = 241` sweep.
///
/// **The length is enforced by the TYPE, not by a test.** `[Break; VERSION as
/// usize]` makes a bump with no classification a compile error, which is why
/// there is no `VERSION_BREAKS.len() == VERSION` assertion anywhere: it could
/// never fail, and an assertion that cannot fail is decoration standing where an
/// auditor expects a gate.
pub const VERSION_BREAKS: [Break; VERSION as usize] = [
    // 1 — the origin. A shipped protocol establishes something, so the epoch is
    // never 0 and `min_soundness_epoch: 1` is a real (weakest) policy.
    Break::Soundness,
    // 2 — the per-row denominators left the statement, and the verifier ALWAYS
    // computed them; the copy existed only to be compared against them.
    Break::Layout,
    // 3 — the committed-cast discharge and the row-scale certificate: two
    // arguments a v2 verifier cannot check at all.
    Break::Soundness,
    // 4 — the relocation. "The Fiat–Shamir image did not move one byte."
    Break::Layout,
    // 5 — opening batching. The FS image DID move and nothing more or less is
    // established: the entry that proves a floor on `VERSION` is the wrong
    // instrument.
    Break::Layout,
    // 6 — the wide-exp tables became committed public input, and
    // `verify_fused_head_opening` absorbs before it squeezes (red team round 16).
    Break::Soundness,
    // 7 — the tokens are bound at both ends. A v6 accept named no input and no
    // output.
    Break::Soundness,
    // 8 — the requant domain is DECLARED rather than inferred from the shape of a
    // proof field: the eleven-times defect class, named as such in that paragraph.
    Break::Soundness,
    // 9 — 9b, the soundness parameter. (9a is bit-identical and would be `Layout`
    // on its own.)
    Break::Soundness,
    // 10 — the committed wide-exp reaches the wire. Eight bytes with the flag
    // off, and an argument no v9 verifier can check with it on: version 3's
    // grounds. The justification, and the two objections to it, are in that
    // version's paragraph above.
    Break::Soundness,
    // 11 — `s_max` leaves the wire. A clause the verifier used to make on a
    // value it was HANDED is now made on a committed column by two LogUp slots
    // no v10 verifier runs.
    Break::Soundness,
    // 12 — the MLP gather table stops being the data. Two arms a v11 verifier
    // cannot run, and at version 2 the `perm` reveal is replaced by a LogUp plus
    // an anchor rather than narrowed. Version 3's grounds.
    Break::Soundness,
    // 13 — the MLP operand edge can be committed. An arm a v12 verifier cannot
    // run; validated at the MLP half, not yet whole-model.
    Break::Soundness,
    // 14 — …and now whole-model. One more field in `HCommittedProof` (the odd
    // witness), and with it a tightening row a v13 verifier could not check at
    // all on this arm. Layout AND establishment: version 3's grounds.
    Break::Soundness,
    // 15 — the hiding pad stops being an environment variable and becomes a
    // per-commitment statement field. A v14 auditor read the pad width off its
    // own environment; a v15 one derives it from the proof and re-prices it.
    Break::Soundness,
    // 16 — the fraction-tree lookup arms and the committed requant reach the
    // wire. Two arguments a v15 verifier cannot run at all, and the cast's
    // lookup gains a discriminant byte a v15 reader misparses. Version 3's
    // grounds.
    Break::Soundness,
    // 17 — the Ligero mask row. A hiding opening's row is now a blend the
    // prover cannot steer, bound before `ρ`; a v16 verifier misparses every
    // hiding opening from the mask root onwards. Open commitments unchanged.
    Break::Soundness,
    // 18 — the committed row scales. A v17 verifier cannot check the arm at
    // all: no batch, no opening, no declared exponents, and it reads the new
    // section as the `x0` opening. Version 3's grounds.
    Break::Soundness,
    // 19 — the prompt left the statement. A v17/v18 verifier cannot check the
    // embedding MEMBERSHIP argument at all and misparses every v19 statement
    // from the prompt tag onwards.
    Break::Soundness,
    // 20 — the membership argument's SECOND fold point. A v19 verifier accepts
    // the one-point argument, which is 2^-95.5 at the reference shape and below
    // the 2^-100 floor: not a misparse but an acceptance of something weaker
    // than the floor, which is what `Break::Soundness` is for.
    Break::Soundness,
    // 21 — the range argument over the committed row scales. A v20 verifier
    // accepts a committed ZERO row scale: one token row's normalization deleted,
    // with nothing on the wire to screen it. Not a misparse, an acceptance.
    Break::Soundness,
    // 22 — the committed wide-exp's fraction-tree lookup arm. An argument a v21
    // verifier cannot run, and `CommittedWideExpProof::lookup` gains a
    // discriminant byte a v21 reader misparses. Version 3's and version 16's
    // grounds, on the third family.
    Break::Soundness,
    // 23 — the MLP perm indices become varints. Bytes moved, claim did not:
    // version 2's grounds.
    Break::Layout,
    // 24 — ONE α per layer for the committed wide-exp's tree. An argument a v23
    // verifier cannot run (two new proof shapes it cannot parse), and what an
    // accepting verifier establishes moves: a union statement at a union
    // Schwartz-Zippel bound, on one α bound to every block's columns. Version
    // 3's grounds.
    Break::Soundness,
    // 25 — the shared-α arm's SECOND independent α. A v24 verifier accepts the
    // one-α argument, which is 2^-97.5 at the reference layer and below the
    // 2^-100 floor: not a misparse but an acceptance of something weaker than
    // the floor, which is what `Break::Soundness` is for. Version 20's grounds,
    // on the second argument to need them.
    Break::Soundness,
    // 26 — the committed wide-exp fuses its columns and batches its openings.
    // A v25 verifier cannot check the fused arm, and 29 direct PCS openings
    // become one opening plus a Schwartz-Zippel reduction: the accept set
    // moves. Version 3's grounds.
    Break::Soundness,
    // 27 — THE WHOLE-RESPONSE OUTPUT STATEMENT. `out_pos`/`out_token` become
    // `prompt_len` + `response`, the head reveals R rows instead of one under a
    // NEW transcript domain tag, and one batched sum-check ties them to the
    // logits multilinear. What an accepting verifier establishes MOVES in both
    // directions: it now binds R positions and the teacher-forcing chain
    // between them, and the single claimed row is no longer pinned at a binary
    // point. A v26 verifier cannot parse the head, and a v26 statement read as
    // v27 would be an R it did not choose. Version 3's grounds.
    Break::Soundness,
    // 28 — THE LOGIT ROWS ARE COMMITTED. A v27 verifier cannot parse the head's
    // committed section and has no range argument to run, and what an accepting
    // verifier establishes MOVES: the index tie was a plaintext comparison over
    // every entry of every claimed row and is now a committed lookup over the
    // differences. Version 21's grounds — a screen that does not survive
    // commitment, re-expressed as a lookup — on the argument that publishes the
    // unembedding.
    Break::Soundness,
    // 29 — THE EOS STOP. The statement carries a PUBLIC end-of-sequence set and
    // the claimed span may end before the window end only when its last claimed
    // token is in it. A v28 verifier accepts a span that stops ANYWHERE — that
    // relaxation shipped with v27 and was licensed only by the auditor's own
    // expectation — so what an accepting verifier establishes moves in the
    // strengthening direction: a truncation is now a claim the statement itself
    // conditions, not a freedom the prover has. Version 21's grounds — a rule
    // that was nowhere, made a refusal.
    Break::Soundness,
    // 30 — THE SUFFIX TIE. The private-prompt arm gains teacher forcing as an
    // argument: every public row `[prompt_len, S)` of `x0` is the table row its
    // public id names, response then pad. A private accept can now be a whole
    // response with its fed tokens bound, where v29 bound one argmax; a v29
    // reader misparses every v30 private-arm proof. Version 27's grounds.
    Break::Soundness,
    // 31 — `s_max` looked up once per ROW on the shared-α wide-exp arm. Same
    // statement (membership is blind to multiplicity), new bytes and FS image,
    // and a bound that only strengthens (195.0 -> 196.9 bits). Version 2's
    // grounds.
    Break::Layout,
    // 32 — THE SLOT-COLLAPSED FUSED BATCH. Same claims, same root, one opening;
    // the reduction runs over `n` after a slot point squeezed behind every value
    // it weighs, at a TIGHTER Schwartz-Zippel bound. Bytes moved, the claim did
    // not: version 5's grounds.
    Break::Layout,
    // 33 — #109 P6: the public mask column `mm` leaves the committed set; the
    // verifier evaluates `block_mask_mle` where it opened the column, and the
    // Schwartz–Zippel tie that pinned the column to it is gone with it. Same
    // statement, one error term fewer: version 32's grounds.
    Break::Layout,
    // 34 — the committed requant's columns FUSED (one hiding commitment per
    // head, one batched opening) under `HidingPolicy::ACTIVATIONS`. Same
    // statement, same constraints; new bytes and FS image. Version 2's
    // grounds.
    Break::Layout,
    // 35 — `mlp.normed` committed under cast version 2, with a one-element
    // argmax exhibit the `mlp.normed_op` row reads: an argument no v34 verifier
    // can check. Version 10's grounds.
    Break::Soundness,
];

/// The highest version in `breaks` whose bump was [`Break::Soundness`]. Split out
/// of [`SOUNDNESS_EPOCH`] so a test can assert the DERIVATION — that appending a
/// layout-only bump does not move the answer and appending a soundness one does —
/// instead of only noticing the number change.
pub const fn soundness_epoch(breaks: &[Break]) -> u32 {
    let (mut i, mut last) = (0, 0);
    while i < breaks.len() {
        if matches!(breaks[i], Break::Soundness) {
            last = i as u32 + 1;
        }
        i += 1;
    }
    last
}

/// **THE PROTOCOL FLOOR AN AUDITOR CAN NAME**, and the reason it is not
/// [`VERSION`].
///
/// [`crate::expectation::ModelExpectation::min_soundness_epoch`] is compared
/// against THIS constant — a compile-time property of the verifying code, never a
/// field read off the proof. A version number the verifier is HANDED and then uses
/// to decide how to check the thing that handed it over is the defect this repo
/// has found eleven-plus times, not the fix for it. Nothing a prover writes can
/// move this value.
///
/// # Why not just floor on `VERSION`
///
/// Because [`unframe`] already exact-matches it. A v9 binary refuses a v8 `.zkp`
/// outright, so "I accept v9 and refuse v8" is not the statement that is missing —
/// it is already unconditionally true of any v9 binary. What is missing is the
/// other direction: WHICH VERIFIER the auditor's policy requires. The expectation
/// file is the durable artefact; the binary is whatever is on the machine, and
/// until this constant the same file rendered `VERIFIED (BOUND)` from a verifier at
/// any protocol level.
///
/// # Why a monotone floor and not a set of capability flags
///
/// Because the floor is over an ORDER that actually exists — versions ship one at a
/// time and each is a superset of the last — and because a flag set is config for
/// values that never vary independently: nothing can ship 9's `T` without 9's mask
/// factorisation, they are one commit. One number, one comparison, one refusal.
///
/// # Why it is not `VERSION` ITSELF, restated as the operational point
///
/// Three of ten bumps (2, 4, 5) established nothing new — 4 did not move one
/// Fiat–Shamir byte. An auditor whose floor tracked `VERSION` would have to reissue
/// every expectation file it holds for a pure relocation, and an auditor that
/// learns its floor churns for nothing sets it low, which is how a floor becomes
/// decoration. `VERSION_BREAKS` is what keeps a layout bump from spending the
/// auditor's attention.
///
/// # THE OTHER HALF OF THE DEFECT, AND WHY IT IS NOT A FIELD HERE
///
/// `FORWARD_ONLY.md`'s "protocol-version dispatch is read from the ENVIRONMENT"
/// row is a SECOND, live way the accept set escapes the auditor's file:
/// `zkml_reduction::rowscale_certify::rowscale_cert_version` and
/// `zkml_reduction::cast::committed_cast_version` read `ZKML_ROWSCALE_CERT` /
/// `ZKML_COMMITTED_CAST`, defaulting to 0, and the verifier's `match` arms are
/// exact — so two auditors of the same bytes can legitimately disagree because
/// their SHELLS differ. That is not fixed here, and the reason is not that it does
/// not matter:
///
/// * **This crate cannot see either function.** `zkml-verifier` has an empty
///   `[dependencies]` table, which is what makes "a statement cannot hold a prover
///   handle" a compile error. `SOUNDNESS_EPOCH` is a constant in this crate;
///   `rowscale_cert_version()` is a function in `zkml-reduction`. A floor on it has
///   to be passed IN, and a screen that trusts its caller for half its inputs is a
///   different, weaker design than one that reads a constant.
/// * **The older plan's name for this field was `min_cast_protocol`, and a floor
///   over the CAST version would have been WRONG-SIGNED.**
///   `zkml_reduction::cast::takes_committed_discharge`'s own doc: the fallback to
///   the reveal "is the stricter argument". Committed cast v1 is a size and privacy
///   lever, not a soundness upgrade, so "I require at least version 1" would be an
///   auditor demanding the WEAKER discharge. Only `rowscale_cert` is monotone in
///   soundness (v1 certifies `r = 1/√(mean x²)`; v0 certifies nothing about it).
/// * **`rowscale_cert` defaults to 0 on every shipped path**, so a floor of 1 today
///   refuses every proof this repo produces. It becomes worth an auditor's field
///   when the certificate is on by default, and the entry it wants then is a floor
///   on that ONE version — not on the cast.
///
/// # What it does NOT buy
///
/// A verifier at epoch `N` is not thereby correct; the epoch says which FIXES ARE
/// PRESENT, which is a claim about this repo's history and not about the absence
/// of the twelfth instance of the defect class. And it says nothing about
/// soundness LEVEL: that is a NUMBER, and an auditor names it directly with
/// [`crate::expectation::ModelExpectation::min_pcs_queries`]. Version 9's `T`
/// change is classified above for completeness, but an auditor should pin
/// [`crate::sound_inference::MIN_PCS_QUERIES`] rather than that version — the
/// number binds the PROOF, the epoch only binds the binary. Naming the constant
/// and not the digits is the same discipline as the entry list: `241` written a
/// second time is `241` that can go stale where `40` already did.
pub const SOUNDNESS_EPOCH: u32 = soundness_epoch(&VERSION_BREAKS);

/// Write `MAGIC | VERSION | len(statement) | statement | len(proof) | proof`.
pub fn frame(statement: &[u8], proof: &[u8]) -> Vec<u8> {
    let mut w = Vec::with_capacity(statement.len() + proof.len() + 32);
    w.extend_from_slice(MAGIC);
    put_u32(&mut w, VERSION);
    put_bytes(&mut w, statement);
    put_bytes(&mut w, proof);
    w
}

/// Inverse of [`frame`]. Rejects bad magic, an unknown version, a length prefix
/// that overruns the buffer, and trailing bytes.
pub fn unframe(buf: &[u8]) -> Result<(Vec<u8>, Vec<u8>), WireError> {
    let mut r = Reader::new(buf);
    if r.take(8)? != &MAGIC[..] {
        return Err(WireError::BadFraming);
    }
    if r.u32()? != VERSION {
        return Err(WireError::BadFraming);
    }
    let s = r.bytes()?;
    let p = r.bytes()?;
    r.finish()?;
    Ok((s, p))
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_crafted_count_cannot_reserve_more_than_the_input() {
        // 64 KiB elements; a count equal to the bytes left (2^20) used to
        // reserve 2^36 bytes up front.
        type Big = [u64; 8192];
        assert_eq!(reserve_for::<Big>(1 << 20, 1 << 20), 16);
        assert_eq!(reserve_for::<u8>(7, 100), 7);
        assert_eq!(reserve_for::<()>(5, 5), 5);
        let mut buf = (1u64 << 20).to_le_bytes().to_vec();
        buf.resize(8 + (1 << 20), 0xAB);
        let mut r = Reader::new(&buf);
        let mut k = 0usize;
        let got = r.vec(|r| {
            k += 1;
            if k > 2 {
                return Err(WireError::BadTag);
            }
            Ok(Box::new([r.u8()? as u64; 8192]) as Box<Big>)
        });
        assert!(got.is_err(), "clean refusal, no abort");
        let mut r = Reader::new(&buf);
        let _: Result<Vec<Big>, _> = r.vec(|_| Err(WireError::BadTag));
        // Allocation probe: the up-front capacity of that decode, inline T.
        let (cap, left) = RESERVED.with(|c| c.get());
        assert!(cap <= left / std::mem::size_of::<Big>(), "reserved {cap} Big for {left} bytes");
    }

    thread_local! {
        /// `(capacity, bytes left)` of the last [`Reader::vec`] reservation.
        pub(super) static RESERVED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }
    use super::*;

    #[test]
    fn primitives_round_trip_bit_exactly() {
        let mut w = Vec::new();
        put_bool(&mut w, true);
        put_u32(&mut w, 0xdead_beef);
        put_u64(&mut w, u64::MAX);
        put_i64(&mut w, -7);
        put_u128(&mut w, u128::MAX - 3);
        put_f64(&mut w, -0.0);
        put_f64(&mut w, core::f64::consts::PI);
        put_arr32(&mut w, &[7u8; 32]);
        put_bytes(&mut w, b"hello");
        let mut r = Reader::new(&w);
        assert!(r.bool().unwrap());
        assert_eq!(r.u32().unwrap(), 0xdead_beef);
        assert_eq!(r.u64().unwrap(), u64::MAX);
        assert_eq!(r.i64().unwrap(), -7);
        assert_eq!(r.u128().unwrap(), u128::MAX - 3);
        // `-0.0 == 0.0` in IEEE comparison, so assert on the BITS: this is what
        // "bit-exact" has to mean for a float.
        assert_eq!(r.f64().unwrap().to_bits(), (-0.0f64).to_bits());
        assert_eq!(r.f64().unwrap(), core::f64::consts::PI);
        assert_eq!(r.arr32().unwrap(), [7u8; 32]);
        assert_eq!(r.bytes().unwrap(), b"hello");
        assert_eq!(r.finish(), Ok(()));
    }

    /// THE OOM GUARD, executed. An 8-byte buffer whose length prefix claims
    /// `u64::MAX` elements must cost one comparison, not 2^64 allocations.
    #[test]
    fn a_forged_length_prefix_is_rejected_not_allocated() {
        let mut w = Vec::new();
        put_u64(&mut w, u64::MAX);
        let mut r = Reader::new(&w);
        assert_eq!(r.read_len(), Err(WireError::BadLength));

        // …and the merely-optimistic case: 4 elements claimed, 3 bytes left.
        let mut w = Vec::new();
        put_len(&mut w, 4);
        w.extend_from_slice(&[1, 2, 3]);
        let mut r = Reader::new(&w);
        assert_eq!(r.read_len(), Err(WireError::BadLength));
    }

    #[test]
    fn truncation_at_every_position_is_an_error_and_never_a_panic() {
        let mut w = Vec::new();
        put_bytes(&mut w, b"abcdefgh");
        put_u64(&mut w, 42);
        for cut in 0..w.len() {
            let mut r = Reader::new(&w[..cut]);
            // Whatever it returns, it must RETURN. The gate is that this loop
            // completes; a panic here is the defect class this module exists for.
            let _ = r.bytes().and_then(|_| r.u64());
        }
    }

    #[test]
    fn a_non_binary_bool_byte_is_refused() {
        let w = vec![2u8];
        assert_eq!(Reader::new(&w).bool(), Err(WireError::NonCanonical));
    }

    #[test]
    fn an_unknown_option_tag_is_refused() {
        let w = vec![9u8];
        assert_eq!(Reader::new(&w).opt(|r| r.u32()), Err(WireError::BadTag));
    }

    #[test]
    fn trailing_bytes_are_refused() {
        let mut w = Vec::new();
        put_u32(&mut w, 1);
        w.push(0);
        let mut r = Reader::new(&w);
        assert_eq!(r.u32(), Ok(1));
        assert_eq!(r.finish(), Err(WireError::TrailingBytes));
    }

    #[test]
    fn framing_round_trips_and_rejects_tampering() {
        let f = frame(b"stmt", b"proof");
        assert_eq!(unframe(&f), Ok((b"stmt".to_vec(), b"proof".to_vec())));

        let mut bad = f.clone();
        bad[0] ^= 1;
        assert_eq!(unframe(&bad), Err(WireError::BadFraming));

        let mut badv = f.clone();
        badv[8] ^= 0xff;
        assert_eq!(unframe(&badv), Err(WireError::BadFraming));

        // A STALE file, not a corrupted one. `LayerStatement::heads` — the per-row
        // softmax denominators — left the statement in `BREAK3_RIDERS.md` rider 2,
        // and the statement reader is POSITIONAL: a v1 file decoded as v2 would
        // read `attn_r` out of the middle of a denominator vector and every
        // subsequent field out of garbage. The version prefix is the only thing
        // standing between that and a silent misparse.
        //
        // EVERY superseded version, not just the last one. A single arm pinned
        // at `1` went stale the moment VERSION moved to 3 — it kept passing and
        // stopped saying anything about the version the tree had just left. The
        // loop cannot go stale: it refuses every value below the current one and
        // accepts exactly the current one.
        for stale in 1..VERSION {
            let mut old = f.clone();
            old[8..12].copy_from_slice(&stale.to_le_bytes());
            assert_eq!(
                unframe(&old),
                Err(WireError::BadFraming),
                "a v{stale} .zkp must be REFUSED, never reinterpreted under the v{VERSION} layout"
            );
        }
        // …and a FUTURE version too, which the `!=` in `unframe` gives for free
        // and which a `<` would not: a v4 file is as unreadable here as a v1.
        let mut future = f.clone();
        future[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert_eq!(unframe(&future), Err(WireError::BadFraming));

        // A tampered inner LENGTH PREFIX (the statement's) must be a clean error.
        let mut badlen = f.clone();
        badlen[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(unframe(&badlen), Err(WireError::BadLength));

        for cut in 0..f.len() {
            assert!(unframe(&f[..cut]).is_err(), "truncation at {cut} must reject");
        }
        let mut extra = f.clone();
        extra.push(0);
        assert_eq!(unframe(&extra), Err(WireError::TrailingBytes));
    }

    /// **RED TEAM ROUND 9 — the varint codec is injective, by EXHAUSTION.**
    ///
    /// `the_packed_codec_admits_exactly_one_encoding_of_each_value` drives four
    /// hand-picked non-minimal encodings. That pins the cases someone thought
    /// of. This enumerates EVERY byte string of length 1 and 2 and a random
    /// sample of longer ones, and asserts the round-trip law that injectivity
    /// actually is: a string that decodes must re-encode to itself, and the
    /// decode must have consumed the whole string.
    #[test]
    fn every_short_byte_string_that_decodes_as_a_varint_re_encodes_to_itself() {
        let mut check = |bytes: &[u8]| {
            let mut r = Reader::new(bytes);
            if let Ok(v) = r.varint() {
                let used = bytes.len() - r.remaining();
                let mut w = Vec::new();
                put_varint(&mut w, v);
                assert_eq!(
                    &w[..],
                    &bytes[..used],
                    "{bytes:?} decodes to {v} but {v} encodes to {w:?} — two spellings of one value"
                );
            }
        };
        for a in 0u16..=255 {
            check(&[a as u8]);
            for b in 0u16..=255 {
                check(&[a as u8, b as u8]);
            }
        }
        // Longer strings, deterministically pseudo-random (no dependency): a
        // 64-bit xorshift is enough to cover the continuation-bit patterns that
        // matter, and every accepted string still has to satisfy the same law.
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut buf = [0u8; 12];
        for _ in 0..200_000 {
            for b in buf.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = (x >> 24) as u8;
            }
            for len in 3..=12 {
                check(&buf[..len]);
            }
        }
    }

    /// **RED TEAM ROUND 9 — the bit packing is injective, by EXHAUSTION.**
    ///
    /// Every bit count from 0 to 16 against every one- and two-byte string.
    /// A string that decodes must re-encode to itself, which is the property the
    /// zero-tail rule exists to give and which one hand-written case cannot pin.
    #[test]
    fn every_short_byte_string_that_decodes_as_a_bitmap_re_encodes_to_itself() {
        for n in 0usize..=16 {
            let need = n.div_ceil(8);
            for a in 0u16..=255 {
                for b in 0u16..=255 {
                    let bytes = [a as u8, b as u8];
                    if need > 2 {
                        continue;
                    }
                    let mut r = Reader::new(&bytes[..need]);
                    if let Ok(v) = r.bits(n) {
                        assert_eq!(v.len(), n);
                        let mut w = Vec::new();
                        put_bits(&mut w, &v);
                        assert_eq!(&w[..], &bytes[..need], "two spellings of one {n}-bit vector");
                        assert!(r.is_empty(), "a bitmap must consume exactly its bytes");
                    }
                }
            }
        }
    }

    /// **RED TEAM ROUND 9 — truncating a varint or a bitmap is an error, never a
    /// panic and never a short value.**
    #[test]
    fn a_truncated_varint_or_bitmap_is_an_error() {
        // A continuation byte with nothing after it.
        assert_eq!(Reader::new(&[0x80]).varint(), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[0xFF, 0xFF]).varint(), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).varint(), Err(WireError::Truncated));
        // A bitmap wanting two bytes and given one.
        assert_eq!(Reader::new(&[0u8]).bits(9), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).bits(1), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).bits(0), Ok(vec![]));
    }
}
