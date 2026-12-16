//! **Bytes for the headline path.** `ModelSoundProof` <-> `Vec<u8>`.
//!
//! `archive:verifier-boundary` §6.2 recorded that the boundary was TYPE-level and not
//! BYTE-level: the statement was wire-shaped, the proof was not. §8 recorded the
//! consequence — **no proof in this repository had ever been serialized, and
//! every quoted proof size was a structural count.** This module closes both.
//!
//! # What crosses
//!
//! [`ModelSoundProof`] and everything it transitively owns. That is 25 local
//! types, enumerated by walking the field graph from the root:
//!
//! ```text
//!   ModelSoundProof
//!     SoundHeadProof          SumcheckExtProof, LigeroProofExt
//!     Vec<LayerProof>
//!       LayerMlpProof         CastReduceProof<Bf16>, MlpHalfProof, BatchClaimsProof
//!         MlpHalfProof        MatmulReduceProof, HadamardReduceProof,
//!                             LookupReduceProof (-> ChainedLookupProof),
//!                             CastReduceProof<Fp8>, RowscaleReduceProof,
//!                             Option<LigeroProofExt> x4
//!       AttnHalfProof         HeadProof x n_q, KvGroupProof x n_kv
//!         HeadProof           SoftmaxRequantProofExt, WideExpMatrixProofExt,
//!                             GenRopeProofExt, MatmulReduceProof x4
//!     LigeroProofExt          (the x0 opening)
//!     EvalClaim<Goldilocks2>
//! ```
//!
//! Every leaf is a field element, a `bool`, an integer, a `[u8; 32]`, a `Vec` or
//! an `Option`. No `DeviceResident`, no closure, no borrow — the proof types were
//! always structurally serializable; what was missing was the code and the
//! accessor on `LigeroProofExt`.
//!
//! # Why not `ark-serialize`
//!
//! `ark-serialize` is declared in `Cargo.toml` and unused, and deriving
//! `CanonicalSerialize` on 25 structs would have been shorter. Three reasons not
//! to:
//!
//! 1. **The format would then be owned by the prover crate.** The whole point of
//!    the boundary is that an auditor can parse the statement without linking a
//!    prover. `zkml_verifier::wire` — in the crate with an empty `[dependencies]`
//!    table — owns the primitives, and this module is a client of them. The proof
//!    and the statement speak the same wire.
//! 2. **The length-prefix hazard.** `Vec<T>::deserialize` reads a `u64` length and
//!    collects that many elements; the iterator's exact `size_hint` makes the
//!    collect reserve first, so a tampered prefix is an allocation, not an error.
//!    [`zkml_verifier::wire::Reader::read_len`] refuses any length exceeding the
//!    bytes remaining. That is requirement (3) — "a tampered length prefix must
//!    reject, not panic" — enforced structurally rather than hoped for.
//! 3. **Canonicality.** [`get_b`] refuses any limb `>= p`. Arkworks' Montgomery
//!    deserialization also rejects out-of-range values, but doing it here makes
//!    the rule visible next to the reason: two byte strings decoding to one field
//!    element would make "bit-exact round trip" a vacuous claim.
//!
//! # What this does NOT make sound
//!
//! Decoding is not verifying. A decoded proof is untrusted input; the tamper
//! gates below check that a flipped byte changes the VERDICT, and the verdict is
//! still produced by `verifier_boundary::verify_sound_inference`. Nothing here
//! validates a shape, a length against `n_vars`, or a Merkle path — that is the
//! verifier's job and it runs unchanged.
//!
//! # The metering fields NO LONGER ride along
//!
//! `CastReduceProof::reveal_bytes`, `LookupReduceProof::reveal_bytes`,
//! `AttnHalfProof::reveal_bytes`, `LayerMlpProof::reveal_bytes` and
//! `MlpHalfProof::reveal_bytes` are prover-DECLARED counters that no verifier
//! reads (`archive:verifier-boundary` finding #12). **They are no longer encoded**,
//! and decode to zero.
//!
//! They used to ride along on the argument that a bit-exact round trip needed
//! every field of the struct as it exists. That argument was backwards: the
//! round trip is over BYTES, and a field nobody reads is a field whose bytes are
//! unbound. Measured, they were 120 of the proof's bytes that could be flipped
//! and still verify — the entire tamper surface of the proof region — for 152 B
//! of a figure the prover asserts about itself. Dropping them makes "flip any
//! byte of the proof and it rejects" true without a footnote, and the counters
//! remain available in memory to whatever benchmark computed them.

use std::io;
use std::path::{Path, PathBuf};

use ark_ff::PrimeField;
use rayon::prelude::*;
use zkml_verifier::sound_inference::SoundInferenceStatement;
use zkml_verifier::wire::{self, Reader, WireError};

use crate::bf16::Bf16;
use crate::cast::CastProof;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::LigeroProofExt;
use crate::lookup::ChainedLookupProof;
use crate::matmul::EvalClaim;
use crate::resident::attn::sound::{AttnHalfProof, HeadProof, KvGroupProof};
use crate::resident::layer_sound::{LayerMlpProof, LayerProof};
use crate::resident::mlp::sound::MlpHalfProof;
use crate::resident::model::sound::{layer_exp_probe, LayerExpProbe, ModelSoundProof};
use crate::resident::reduce::{
    BatchClaimsProof, CastReduceProof, HadamardReduceProof, LookupReduceProof, MatmulReduceProof,
    RowscaleReduceProof,
};
use crate::resident::head::sound::SoundHeadProof;
use crate::stark::attn::ext::GenRopeProofExt;
use crate::stark::requant_ext::SoftmaxRequantProofExt;
use crate::stark::wide_exp_ext::WideExpMatrixProofExt;
use crate::sumcheck_ext::{Sumcheck3ExtProof, SumcheckExtProof};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// VISIBILITY: `get_b`, `put_bs`, `put_es` and `proof_to_bytes_of` are `pub` where
/// they were private
/// in the single-crate file. Their gates — the canonical-limb refusal and the
/// length-prefix round trips — live in `zkml_proto::proof_wire`, because the
/// same module's other gates need a `resident::model::sound::tests` fixture that
/// owns device handles. The other five codec helpers have no caller outside this
/// module and stay private. Nothing here accepts or rejects a proof; `get_b` is
/// a total decoder that returns `Err` on a non-canonical limb.
///
/// `p = 2^64 - 2^32 + 1`. A limb must be `< p` to be a canonical encoding.
pub const GOLDILOCKS_MODULUS: u64 = 0xFFFF_FFFF_0000_0001;

// ---------------------------------------------------------------------------
// field elements
// ---------------------------------------------------------------------------

pub fn put_b(w: &mut Vec<u8>, v: B) {
    wire::put_u64(w, v.into_bigint().0[0]);
}

/// Decode one base-field limb, **refusing non-canonical representatives**.
///
/// `Goldilocks::from(u64)` reduces mod `p`, so without this check the limbs `k`
/// and `k + p` would both decode to the same element and the encoding would not
/// be injective — which would quietly make the bit-exact round-trip gate
/// meaningless (it would still pass; the second byte string just never appears
/// in an honest encoding). Malleable proof bytes are also a real hazard wherever
/// a proof is hashed or deduplicated by digest.
pub fn get_b(r: &mut Reader<'_>) -> Result<B, WireError> {
    let v = r.u64()?;
    if v >= GOLDILOCKS_MODULUS {
        return Err(WireError::NonCanonical);
    }
    Ok(B::from(v))
}

pub fn put_e(w: &mut Vec<u8>, v: E) {
    for c in crate::goldilocks::ext_coords(&v) {
        put_b(w, c);
    }
}
pub fn get_e(r: &mut Reader<'_>) -> Result<E, WireError> {
    let mut c = [B::from(0u64); crate::goldilocks::EXT_DEGREE];
    for x in c.iter_mut() {
        *x = get_b(r)?;
    }
    Ok(crate::goldilocks::ext_from_coords(c))
}

pub fn put_bs(w: &mut Vec<u8>, v: &[B]) {
    wire::put_len(w, v.len());
    for x in v {
        put_b(w, *x);
    }
}
pub fn get_bs(r: &mut Reader<'_>) -> Result<Vec<B>, WireError> {
    r.vec(get_b)
}
// ---------------------------------------------------------------------------
// the PACKED reveal encoding
// ---------------------------------------------------------------------------
//
// The reveal layer is the largest part of the proof, and it was spending a full
// `u64` on every small integer in it. A census over the three reveal buckets
// measured the waste directly: a wide-exponent digit is 8 BITS wide and cost 8
// bytes plus an 8-byte `Vec` length prefix per element; `rem_sign` cost one BYTE
// per bit; revealed magnitudes never exceeded 2^29 at any shape measured. Packed,
// the three buckets fall by 8.28x, 5.36x and 1.95x respectively — 45.6% of the
// whole proof.
//
// **This changes no soundness property.** The same values are revealed, the
// verifier's obligations are untouched, and the Fiat-Shamir image does not move
// one byte: `absorb_revealed` and `absorb_deltas` build their own image from the
// VALUES via `write_reveal_record` / `absorb_records`, and have never read the
// wire codec. What changes is the file, and therefore every stored proof
// fingerprint.
//
// Three devices do the work, and all three are chosen to keep the encoding
// INJECTIVE, because a format where two byte strings mean one proof makes every
// bit-exact round-trip gate in this repo vacuous:
//
//  * `wire::put_varint` / `Reader::varint` — minimal LEB128, non-minimal refused.
//  * `wire::put_bits` / `Reader::bits` — one bit per bool, unused tail bits must
//    be zero.
//  * the sign fold below — a field element `v > p/2` is a small NEGATIVE number
//    whose canonical limb is nearly 2^64. Costing it as `v` would report the
//    packing as useless; storing it as `(sign, p - v)` costs a bit and a byte or
//    two. Only one of the two representations is accepted for any element.

/// Half the modulus, rounded down: the boundary between the elements stored as
/// themselves and the ones stored as their negatives.
const GOLDILOCKS_HALF: u64 = (GOLDILOCKS_MODULUS - 1) / 2;

// ---------------------------------------------------------------------------
// a run of magnitudes: LEB128, or bit-packed at the width the data needs
// ---------------------------------------------------------------------------
//
// LEB128 is the right encoding for a run whose values differ in width by orders
// of magnitude, and the wrong one for a run whose values are all the same size.
// The requant reveal is the second kind and it is the proof's #2 bucket at real
// 1B widths: MEASURED there, all 2 097 152 revealed quotients are EXACTLY three
// bytes (magnitudes in `[2^14, 2^21)`, max 249 600 = 2^17.9) and all 2 097 152
// remainders are zero. A varint spends 24 bits to carry 18, and a full byte to
// carry a zero. `REQUANT_REVEAL.md` §1, §4.
//
// So the run carries a one-byte MODE and then whichever arm is shorter:
//
//  * `MAGS_VARINT` (0xFF) — minimal LEB128, exactly as before.
//  * `w` in `0..=64` — every magnitude bit-packed at `w` bits, LSB-first across
//    the whole run, `w` being the width the WIDEST value needs. `w = 0` is the
//    all-zero run and its payload is empty.
//
// **Injectivity, which is the whole reason this is not just "pick the smaller".**
// A format with two arms that can both express the same vector has two byte
// strings per proof. So the arm is a FUNCTION of the data — fixed-width iff it
// is strictly shorter — and `get_mags` re-derives that function from what it
// decoded and refuses a run that took the other arm. It also refuses a `w` that
// is not minimal and a non-zero tail bit, for the reasons `Reader::varint` and
// `Reader::bits` refuse their own slack.
//
// It cannot lose: the encoder measures both arms. The floor is today's size.
//
// **One assumption it breaks.** `read_len`'s OOM guard refuses a length prefix
// larger than the bytes that remain, which quietly assumed at least one byte per
// element — true of a varint, false of a bit-packed run (a zero-width run is
// zero bytes for any count). A record encoded this way therefore decodes only
// when something follows it. Every requant record in a real proof is followed by
// its head's Wo matmul and the rest of the layer, so nothing reachable is
// affected, and a guard that errs towards refusal is the safe direction — but
// the assumption is load-bearing now and
// `the_packed_codec_admits_exactly_one_encoding_of_each_value` pins it.

/// Mode byte for the LEB128 arm. Not a legal bit width (widths are `0..=64`).
const MAGS_VARINT: u8 = 0xFF;

/// Bits the widest magnitude in the run needs; 0 for an all-zero (or empty) run.
fn mags_width(mags: &[u64]) -> u32 {
    mags.iter().map(|&m| 64 - m.leading_zeros()).max().unwrap_or(0)
}

/// Payload bytes of the two arms, so the encoder and the decoder pick the arm by
/// the same rule.
fn mags_arm_bytes(mags: &[u64]) -> (usize, usize) {
    let (fixed, vari, _) = mags_arm_bytes_width(mags);
    (fixed, vari)
}

/// [`mags_arm_bytes`] and [`mags_width`] in ONE pass over the run.
///
/// The three used to be three passes, and at the reference shape the run is
/// gigabytes: `put_mags` alone read the magnitudes three times before writing a
/// byte. Same arithmetic, same arm rule — `leb_bytes(m)` is
/// `(64 - m.leading_zeros()).div_ceil(7).max(1)`, which is what the `vari`
/// accumulator adds.
fn mags_arm_bytes_width(mags: &[u64]) -> (usize, usize, u32) {
    let fold = |(w, v): (u32, usize), &m: &u64| {
        let bits = 64 - m.leading_zeros();
        (w.max(bits), v + (bits as usize).div_ceil(7).max(1))
    };
    let (width, vari) = if mags.len() >= PAR_MIN {
        mags.par_iter()
            .fold(|| (0u32, 0usize), fold)
            .reduce(|| (0u32, 0usize), |a, b| (a.0.max(b.0), a.1 + b.1))
    } else {
        mags.iter().fold((0u32, 0usize), fold)
    };
    ((mags.len() * width as usize).div_ceil(8), vari, width)
}

/// Elements below which the packed encoders stay single-threaded.
///
/// Rayon is worth its scheduling only against a run big enough to see it. The
/// runs that matter here are the reveal families — millions of elements each at
/// the reference shape — and everything else in the proof (claims, framing, a
/// sum-check round) is tens of elements and pays nothing.
const PAR_MIN: usize = 1 << 14;

/// Elements after which a fixed-width run restarts on a BYTE boundary, so a
/// parallel packer can cut it there: element `i` begins at bit `i*width`, which
/// is a multiple of 8 exactly when `i` is a multiple of this.
fn byte_align_unit(width: u32) -> usize {
    8 >> width.trailing_zeros().min(3)
}

/// The fixed arm's inner loop: `mags` LSB-first at `width` bits each, filling
/// `out` exactly. Serial, and called either once or once per parallel chunk.
fn pack_fixed(mags: &[u64], out: &mut [u8], width: u32) {
    let mut acc: u128 = 0;
    let mut nbits: u32 = 0;
    let mut p = 0usize;
    for &m in mags {
        acc |= (m as u128) << nbits;
        nbits += width;
        while nbits >= 8 {
            out[p] = acc as u8;
            p += 1;
            acc >>= 8;
            nbits -= 8;
        }
    }
    // The tail byte's unused high bits are zero because `acc` only ever received
    // `width`-bit values — the same slack the decoder refuses to see set.
    if nbits > 0 {
        out[p] = acc as u8;
    }
}

/// Write a run of magnitudes (see the block comment above). `pub` so the
/// injectivity gates, which live in `zkml_proto`, can hand-build a run.
pub fn put_mags(w: &mut Vec<u8>, mags: &[u64]) {
    let (fixed, vari, width) = mags_arm_bytes_width(mags);
    if fixed >= vari {
        w.push(MAGS_VARINT);
        // PR #49 parallelised the FIXED arm below and left this one serial,
        // because the runs that pick it are the small ones. They are not always:
        // the arm is chosen per run by width, so a wide, sparse reveal takes it
        // at full size. [`put_chunked`] costs nothing under [`PAR_MIN`].
        put_chunked(w, mags, |w, m| wire::put_varint(w, *m));
        return;
    }
    w.push(width as u8);
    // SHIFT-ACCUMULATE. This used to be bit-at-a-time — `w` bit tests and
    // read-modify-writes per element — under a `ponytail:` note saying it was
    // "noise next to the sum-checks" and to come back "if it ever shows up".
    // It showed up: `docs/analysis/l16-profile.md` measures the leaf that
    // contains it, `prove.layer_spill`, at 56.6 % of prove-only at L=16 seq
    // 4096.
    //
    // The layout is unchanged and that is the whole point: the fixed arm is one
    // LSB-first bitstream with element `i` occupying bits `[i*w, (i+1)*w)`, so
    // emitting it a byte at a time out of a sliding window writes exactly the
    // bytes the bit loop wrote. `the_fast_mags_packer_is_byte_identical_to_the_
    // bit_loop` in `zkml-proto` pins that against the original code.
    //
    // `u128`, not `u64`, because `width` reaches 64 and up to 7 bits are already
    // pending: 71 bits have to live in the window at once.
    //
    // …AND IT SPLITS. Every `byte_align_unit(width)` elements the stream restarts
    // on a byte boundary, so cutting the run there gives chunks that write
    // DISJOINT byte ranges and never see each other's carry. Each chunk is the
    // same serial packer over its own slice, so the concatenation is the byte
    // string the one-threaded packer produced — which
    // `the_parallel_packers_agree_with_the_serial_ones` differences directly.
    let base = w.len();
    w.resize(base + fixed, 0);
    let out = &mut w[base..];
    let unit = byte_align_unit(width);
    if mags.len() < PAR_MIN || mags.len() <= unit {
        pack_fixed(mags, out, width);
        return;
    }
    let per = mags.len().div_ceil(rayon::current_num_threads()).next_multiple_of(unit);
    // `per * width` is a whole number of bytes because `per` is a multiple of
    // `unit`, so the input and output chunkings line up element for byte.
    mags.par_chunks(per)
        .zip(out.par_chunks_mut(per * width as usize / 8))
        .for_each(|(mc, oc)| pack_fixed(mc, oc, width));
}

/// Read a run of `n` magnitudes, refusing every non-canonical spelling.
fn get_mags(r: &mut Reader<'_>, n: usize) -> Result<Vec<u64>, WireError> {
    let mode = r.u8()?;
    let out = if mode == MAGS_VARINT {
        let mut v = Vec::with_capacity(n.min(r.remaining()));
        for _ in 0..n {
            v.push(r.varint()?);
        }
        v
    } else {
        let width = usize::from(mode);
        if width > 64 {
            return Err(WireError::NonCanonical);
        }
        let used = n * width;
        let bytes = r.take(used.div_ceil(8))?;
        // The unused high bits of the last byte must be zero, or 2^k byte
        // strings decode to one run.
        if used % 8 != 0 && bytes[used / 8] >> (used % 8) != 0 {
            return Err(WireError::NonCanonical);
        }
        // The mirror of `pack_fixed`: slide a window instead of testing a bit.
        //
        // The decoder is not a footnote to the encoder here. At L=16 seq 4096
        // `docs/analysis/l16-profile.md` puts VERIFY at 867 s — the second
        // largest bucket — and derives ~535 s of it as spill decode, which is
        // this loop. Strictness is untouched: the tail-slack refusal above and
        // the arm re-derivation below both still run, on the same bytes.
        //
        // Reading a byte past `bytes` is possible on the last element (the
        // window wants eight bits and the run ended mid-byte) and reads as zero,
        // which cannot change a value: `used = n*width` bits is exactly what the
        // `n` elements consume, so every bit past it is discarded either way.
        let mask: u64 = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
        let mut v = Vec::with_capacity(n);
        let mut acc: u128 = 0;
        let mut have = 0usize;
        let mut p = 0usize;
        for _ in 0..n {
            while have < width {
                acc |= u128::from(bytes.get(p).copied().unwrap_or(0)) << have;
                p += 1;
                have += 8;
            }
            v.push(acc as u64 & mask);
            acc >>= width;
            have -= width;
        }
        v
    };
    // The arm is a function of the values. Re-derive it and refuse the other one:
    // a proof that could be spelled two ways is a proof whose bytes are not its
    // identity, and every bit-exact round-trip gate in this tree assumes they are.
    let (fixed, vari) = mags_arm_bytes(&out);
    let took_fixed = mode != MAGS_VARINT;
    if took_fixed != (fixed < vari) || (took_fixed && usize::from(mode) != mags_width(&out) as usize)
    {
        return Err(WireError::NonCanonical);
    }
    Ok(out)
}

/// A base-field vector, sign-folded: a length, a sign bitmap, then the run of
/// magnitudes ([`put_mags`]).
///
/// ONE pass, and one `Vec`. It used to be two of each: the sign map and the
/// magnitudes were two `map(..).collect()` chains over the same slice, so every
/// element paid `into_bigint` — a Montgomery reduction, not a load — TWICE, and
/// a `Vec<bool>` the width of the vector was allocated to be immediately folded
/// into a bitmap. At the reference shape these runs are the bulk of the layer
/// proof, and `docs/analysis/l16-profile.md` measures the encode that contains
/// them at 56 % of prove-only.
pub fn put_bs_packed(w: &mut Vec<u8>, v: &[B]) {
    wire::put_len(w, v.len());
    let mags = fold_signs(w, v, |x| {
        let raw = x.into_bigint().0[0];
        if raw > GOLDILOCKS_HALF { (true, GOLDILOCKS_MODULUS - raw) } else { (false, raw) }
    });
    put_mags(w, &mags);
}

/// The sign-fold pass both packed vector encoders share: append the sign bitmap
/// to `w` and hand back the magnitudes.
///
/// One pass over `v`, parallel above [`PAR_MIN`]. It replaces two
/// `map(..).collect()` chains per encoder, which meant every element paid its
/// fold TWICE — for `B` that fold is `into_bigint`, a Montgomery reduction, not
/// a load — and allocated a `Vec<bool>` the width of the vector purely to be
/// folded into a bitmap eight lines later.
///
/// The chunking is by EIGHT because that is one bitmap byte: each chunk owns one
/// `u8` of the map and its own eight magnitudes, so nothing is shared and the
/// bytes land exactly where [`wire::put_bits`] put them — bit `i` at byte `i/8`,
/// position `i%8`.
fn fold_signs<T: Sync>(
    w: &mut Vec<u8>,
    v: &[T],
    fold: impl Fn(&T) -> (bool, u64) + Sync,
) -> Vec<u64> {
    let bits_at = w.len();
    w.resize(bits_at + v.len().div_ceil(8), 0);
    let bits = &mut w[bits_at..];
    let mut mags: Vec<u64> = vec![0; v.len()];
    let run = |vc: &[T], mc: &mut [u64], bb: &mut u8| {
        let mut b = 0u8;
        for (j, x) in vc.iter().enumerate() {
            let (neg, m) = fold(x);
            b |= (neg as u8) << j;
            mc[j] = m;
        }
        *bb = b;
    };
    if v.len() >= PAR_MIN {
        v.par_chunks(8)
            .zip(mags.par_chunks_mut(8))
            .zip(bits.par_iter_mut())
            .for_each(|((vc, mc), bb)| run(vc, mc, bb));
    } else {
        v.chunks(8)
            .zip(mags.chunks_mut(8))
            .zip(bits.iter_mut())
            .for_each(|((vc, mc), bb)| run(vc, mc, bb));
    }
    mags
}

/// A per-element run, encoded across the rayon pool and concatenated.
///
/// **Byte-identical to `for x in v { f(w, x) }` by construction, and that is the
/// whole argument.** `f` writes element `i`'s bytes and nothing else — it carries
/// no state from the elements before it — so the serial loop's output IS the
/// concatenation of the per-element encodings, and cutting `v` anywhere cuts the
/// byte string at the corresponding boundary. Each chunk therefore produces
/// exactly the sub-string the serial loop would have written between those two
/// indices, and appending them in chunk order reassembles it.
///
/// This is what [`put_mags`]' fixed arm does without the temporaries — but that
/// arm can pre-size its output because every element is the same WIDTH. A varint
/// run and a dyadic run cannot, so the chunk buffers stand in for a prefix sum;
/// the extra copy is one `memcpy` over the run, against an encode that goes from
/// serial to `current_num_threads()`-way.
///
/// Callers: the cast reveal's magnitude and target runs — **53 % of
/// `prove.layer_spill.encode`** measured at L=4 seq 512 — and the chained
/// lookup's permutation (15 %). Both were the last fully serial `put_*` paths
/// left after PR #49 did [`put_mags`] and [`fold_signs`].
fn put_chunked<T: Sync>(w: &mut Vec<u8>, v: &[T], f: impl Fn(&mut Vec<u8>, &T) + Sync) {
    if v.len() < PAR_MIN {
        for x in v {
            f(w, x);
        }
        return;
    }
    let per = v.len().div_ceil(rayon::current_num_threads());
    let parts: Vec<Vec<u8>> = v
        .par_chunks(per)
        .map(|c| {
            // 3 B/element is the dyadic run exactly and an over-estimate for the
            // varint runs at real widths; a short guess costs a doubling, a long
            // one costs memory that is freed at the end of this call.
            let mut b = Vec::with_capacity(c.len() * 3);
            for x in c {
                f(&mut b, x);
            }
            b
        })
        .collect();
    // …and the concatenation is parallel too. Measured, a serial
    // `extend_from_slice` loop over the parts was ~30 % of the new `wire.cast`:
    // the run is hundreds of MB and one thread memcpys it at ~5 GB/s. The part
    // lengths are a prefix sum, so `w` can be sized once and the copies given a
    // disjoint destination each.
    let base = w.len();
    w.resize(base + parts.iter().map(Vec::len).sum::<usize>(), 0);
    let mut rest = &mut w[base..];
    let mut dsts: Vec<&mut [u8]> = Vec::with_capacity(parts.len());
    for p in &parts {
        let (a, b) = rest.split_at_mut(p.len());
        dsts.push(a);
        rest = b;
    }
    parts.par_iter().zip(dsts).for_each(|(p, d)| d.copy_from_slice(p));
}

/// [`put_bs_packed`] for a SIGNED INTEGER vector — same three parts (length,
/// sign bitmap, [`put_mags`] run), on `i64` instead of a balanced field element.
///
/// This is the wide-exp mask residual's encoding. A bias offset would have
/// re-widened the value and given back the byte win, so the sign travels as one
/// bit and the magnitude joins a run `put_mags` bit-packs at the run's own
/// width.
///
/// One pass and one `Vec`, through the same [`fold_signs`] [`put_bs_packed`] uses.
pub fn put_is_packed(w: &mut Vec<u8>, v: &[i64]) {
    wire::put_len(w, v.len());
    let mags = fold_signs(w, v, |&x| (x < 0, x.unsigned_abs()));
    put_mags(w, &mags);
}

/// Inverse of [`put_is_packed`], refusing the two non-canonical spellings
/// [`get_bs_packed`] refuses: `(negative, 0)`, and a magnitude past `i64::MAX`
/// (which no `i64` can produce, so accepting it would make the codec
/// non-injective).
fn get_is_packed(r: &mut Reader<'_>) -> Result<Vec<i64>, WireError> {
    let n = r.read_len()?;
    let signs = r.bits(n)?;
    let mags = get_mags(r, n)?;
    signs
        .into_iter()
        .zip(mags)
        .map(|(sign, mag)| {
            if mag > i64::MAX as u64 || (sign && mag == 0) {
                return Err(WireError::NonCanonical);
            }
            Ok(if sign { -(mag as i64) } else { mag as i64 })
        })
        .collect()
}

/// Inverse of [`put_bs_packed`], refusing both non-canonical representations.
///
/// `mag > p/2` would be a second spelling of an element the unsigned branch
/// already covers, and `(negative, 0)` would be a second spelling of zero. Either
/// one accepted makes the encoding non-injective.
fn get_bs_packed(r: &mut Reader<'_>) -> Result<Vec<B>, WireError> {
    let n = r.read_len()?;
    let signs = r.bits(n)?;
    let mags = get_mags(r, n)?;
    signs
        .into_iter()
        .zip(mags)
        .map(|(sign, mag)| {
            if mag > GOLDILOCKS_HALF || (sign && mag == 0) {
                return Err(WireError::NonCanonical);
            }
            Ok(B::from(if sign { GOLDILOCKS_MODULUS - mag } else { mag }))
        })
        .collect()
}

pub fn put_es(w: &mut Vec<u8>, v: &[E]) {
    wire::put_len(w, v.len());
    for x in v {
        put_e(w, *x);
    }
}
pub fn get_es(r: &mut Reader<'_>) -> Result<Vec<E>, WireError> {
    r.vec(get_e)
}

// ---------------------------------------------------------------------------
// the trait
// ---------------------------------------------------------------------------

/// One proof type's byte encoding. Total in both directions.
pub trait ProofWire: Sized {
    fn put(&self, w: &mut Vec<u8>);
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError>;
}

pub fn put_opt_pw<T: ProofWire>(w: &mut Vec<u8>, v: &Option<T>) {
    wire::put_opt(w, v, |w, x| x.put(w));
}
pub fn get_opt_pw<T: ProofWire>(r: &mut Reader<'_>) -> Result<Option<T>, WireError> {
    r.opt(T::get)
}
pub fn put_vec_pw<T: ProofWire>(w: &mut Vec<u8>, v: &[T]) {
    wire::put_len(w, v.len());
    for x in v {
        x.put(w);
    }
}
pub fn get_vec_pw<T: ProofWire>(r: &mut Reader<'_>) -> Result<Vec<T>, WireError> {
    r.vec(T::get)
}

// ---------------------------------------------------------------------------
// the dyadic targets a cast reveals
// ---------------------------------------------------------------------------

/// The cast reveal's target type, on the wire. `Fp8` and `Bf16` are the only two.
///
/// Both are `{ sign: bool, exp: u8, mantissa: u8 }` — 3 bytes — and both carry
/// RANGE INVARIANTS their constructors maintain (`Fp8`: `exp <= 15`,
/// `mantissa <= 7`; `Bf16`: `exp <= 254`). The decoder enforces them: a decoded
/// `Fp8 { exp: 200 }` is not an `Fp8`, and letting one exist would put a value
/// into the verifier's `to_field` path that no prover can produce.
pub trait WireDyadic: Sized + crate::dyadic::Dyadic {
    fn put_d(&self, w: &mut Vec<u8>);
    fn get_d(r: &mut Reader<'_>) -> Result<Self, WireError>;
}

impl WireDyadic for Fp8 {
    fn put_d(&self, w: &mut Vec<u8>) {
        wire::put_bool(w, self.sign);
        wire::put_u8(w, self.exp);
        wire::put_u8(w, self.mantissa);
    }
    fn get_d(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let sign = r.bool()?;
        let exp = r.u8()?;
        let mantissa = r.u8()?;
        if exp > 15 || mantissa > 7 {
            return Err(WireError::NonCanonical);
        }
        Ok(Fp8 { sign, exp, mantissa })
    }
}

impl WireDyadic for Bf16 {
    fn put_d(&self, w: &mut Vec<u8>) {
        wire::put_bool(w, self.sign);
        wire::put_u8(w, self.exp);
        wire::put_u8(w, self.mantissa);
    }
    fn get_d(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let sign = r.bool()?;
        let exp = r.u8()?;
        let mantissa = r.u8()?;
        if exp > 254 || mantissa > 127 {
            return Err(WireError::NonCanonical);
        }
        Ok(Bf16 { sign, exp, mantissa })
    }
}

// ---------------------------------------------------------------------------
// leaves
// ---------------------------------------------------------------------------

/// Round messages of the port DS under the statement's round form (spec
/// v1.4.4 11.9b (b)): below version 4 every round writes `s(0), s(1), s(2)`
/// (`s(0), .., s(3)`); at version 4 `s(1)` is not written (the form is the
/// auditor's, never the proof's) and reads back as 0, which no verifier uses.
fn put_round<const N: usize>(w: &mut Vec<u8>, rp: &[E; N]) {
    let b = crate::skel::v4port::round_form_b();
    for (i, e) in rp.iter().enumerate() {
        if !(b && i == 1) {
            put_e(w, *e);
        }
    }
}

fn get_round<const N: usize>(r: &mut Reader<'_>) -> Result<[E; N], WireError> {
    let b = crate::skel::v4port::round_form_b();
    let mut rp = [<E as ark_ff::Zero>::zero(); N];
    for (i, x) in rp.iter_mut().enumerate() {
        if !(b && i == 1) {
            *x = get_e(r)?;
        }
    }
    Ok(rp)
}

impl ProofWire for SumcheckExtProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.round_polys.len());
        for rp in &self.round_polys {
            put_round(w, rp);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let round_polys = r.vec(get_round::<3>)?;
        Ok(SumcheckExtProof { round_polys })
    }
}

impl ProofWire for Sumcheck3ExtProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.round_polys.len());
        for rp in &self.round_polys {
            put_round(w, rp);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let round_polys = r.vec(get_round::<4>)?;
        Ok(Sumcheck3ExtProof { round_polys })
    }
}

impl ProofWire for crate::rowscale_certify::RowScaleCertProof {
    /// `BREAK3_RIDERS.md` §5.3: `8·rows` for `sum_sq` + `64·n_vars` for the
    /// degree-3 rounds + 16 B for `x_final` — 1 296 B at seq 32, 34 256 B at
    /// seq 4096, per site. `sum_sq` is a plain `Vec<B>` with no sign folding, so
    /// there is no alias for the byte-flip sweep to find (§2.9 gate 3 — which is
    /// exactly the kind of expectation `REQUANT_REVEAL_REDUCTION.md` §8.4
    /// records this repo getting wrong twice, so the sweep still runs).
    fn put(&self, w: &mut Vec<u8>) {
        put_bs(w, &self.sum_sq);
        self.sumsq3.put(w);
        put_e(w, self.x_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::rowscale_certify::RowScaleCertProof {
            sum_sq: get_bs(r)?,
            sumsq3: Sumcheck3ExtProof::get(r)?,
            x_final: get_e(r)?,
        })
    }
}


// ---------------------------------------------------------------------------
// THE COMMITTED CAST DISCHARGE — `COMMITTED_CAST_BUILD.md` §3.3's codec, in the
// SAME version bump as the row-scale certificate's. One break, batched.
// ---------------------------------------------------------------------------

impl ProofWire for crate::committed_cast_logup::LogupInstVirtual {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.multiplicities.len());
        for m in &self.multiplicities {
            wire::put_u64(w, *m);
        }
        self.h0_comm.put(w);
        self.h1_comm.put(w);
        self.sc_a.put(w);
        self.sc_b.put(w);
        put_e(w, self.h0_a);
        put_e(w, self.h1_a);
        self.h0_a_proof.put(w);
        self.h1_a_proof.put(w);
        put_e(w, self.h0_b);
        put_e(w, self.h1_b);
        self.h0_b_proof.put(w);
        self.h1_b_proof.put(w);
        #[cfg(feature = "field_k3")]
        {
            self.h2.comm.put(w);
            put_e(w, self.h2.a);
            self.h2.a_proof.put(w);
            put_e(w, self.h2.b);
            self.h2.b_proof.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::committed_cast_logup::LogupInstVirtual {
            multiplicities: r.vec(|r| r.u64())?,
            h0_comm: crate::hash_pcs::LigeroCommitment::get(r)?,
            h1_comm: crate::hash_pcs::LigeroCommitment::get(r)?,
            sc_a: SumcheckExtProof::get(r)?,
            sc_b: Sumcheck3ExtProof::get(r)?,
            h0_a: get_e(r)?,
            h1_a: get_e(r)?,
            h0_a_proof: LigeroProofExt::get(r)?,
            h1_a_proof: LigeroProofExt::get(r)?,
            h0_b: get_e(r)?,
            h1_b: get_e(r)?,
            h0_b_proof: LigeroProofExt::get(r)?,
            h1_b_proof: LigeroProofExt::get(r)?,
            #[cfg(feature = "field_k3")]
            h2: crate::committed_cast_logup::HelperCol2 {
                comm: crate::hash_pcs::LigeroCommitment::get(r)?,
                a: get_e(r)?,
                a_proof: LigeroProofExt::get(r)?,
                b: get_e(r)?,
                b_proof: LigeroProofExt::get(r)?,
            },
        })
    }
}

// ---------------------------------------------------------------------------
// the LogUp-GKR fraction tree, and the two lookup-arm enums that carry it
// ---------------------------------------------------------------------------

impl ProofWire for crate::logup_ftree_verify::FTreeLayerProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.sc.put(w);
        put_e(w, self.a0);
        put_e(w, self.b0);
        put_e(w, self.a1);
        put_e(w, self.b1);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::logup_ftree_verify::FTreeLayerProof {
            sc: Sumcheck3ExtProof::get(r)?,
            a0: get_e(r)?,
            b0: get_e(r)?,
            a1: get_e(r)?,
            b1: get_e(r)?,
        })
    }
}

impl ProofWire for crate::logup_ftree_verify::FTreeSideProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_e(w, self.root_p);
        put_e(w, self.root_q);
        put_vec_pw(w, &self.layers);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::logup_ftree_verify::FTreeSideProof {
            root_p: get_e(r)?,
            root_q: get_e(r)?,
            layers: get_vec_pw(r)?,
        })
    }
}

impl ProofWire for crate::logup_ftree_verify::FTreeVirtualProof {
    /// **THE FRACTION TREE, ON THE WIRE** — `wire::VERSION` 16. Field order is
    /// the struct's and every part already had a codec: one Merkle root, two
    /// `(root_p, root_q, layers)` sides whose layers are a degree-3 sum-check
    /// plus four extension finals, and the one terminal opening of the
    /// COMMITTED multiplicity column. Nothing decoded here is validated against
    /// a shape, on `LeanCastProof`'s grounds: `verify_ftree_virtual` checks
    /// `layers.len()` against `n_vars` / the table's log-size itself, and a
    /// decoder cannot know either.
    fn put(&self, w: &mut Vec<u8>) {
        self.m_comm.put(w);
        self.wit.put(w);
        self.tab.put(w);
        put_e(w, self.m_at);
        self.m_at_proof.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::logup_ftree_verify::FTreeVirtualProof {
            m_comm: crate::hash_pcs::LigeroCommitment::get(r)?,
            wit: crate::logup_ftree_verify::FTreeSideProof::get(r)?,
            tab: crate::logup_ftree_verify::FTreeSideProof::get(r)?,
            m_at: get_e(r)?,
            m_at_proof: LigeroProofExt::get(r)?,
        })
    }
}

/// The lookup-arm discriminant, shared by [`CastLookup`] and [`RequantLookup`]:
/// `0` = the committed-helper LogUp, `1` = the fraction tree, anything else is
/// [`WireError::BadTag`]. **It is a parse guide, not a policy input**: both
/// verifiers refuse the arm their own process did not select
/// (`verify_lean_cast`, `verify_committed_requant`), so a prover cannot pick the
/// argument by writing a byte, and a flipped tag either fails to decode or is
/// refused by that screen.
const LOOKUP_TAG_LOGUP: u8 = 0;
const LOOKUP_TAG_FTREE: u8 = 1;
/// The wide-exp's SHARED-α tree — `wire::VERSION` 24, two instances since 25.
/// The block carries its witness sides alone; the table sides are the layer's
/// [`crate::logup_ftree_verify::FTreeSharedTableProof`], written once on
/// `AttnHalfProof`. Only [`crate::committed_wide_exp::WexpLookup`] ever writes
/// this tag.
const LOOKUP_TAG_FTREE_SHARED: u8 = 2;

/// Read `SHARED_ALPHA_INSTANCES` of something, with NO COUNT PREFIX — the
/// `embed_scatter::MEMBERSHIP_FOLDS` rule: the instance count is a property of
/// the PROTOCOL, and a prover that could write it could write `1` and ship the
/// `2^-97.5` argument a v24 verifier accepted.
fn get_instances<T: ProofWire>(
    r: &mut Reader<'_>,
) -> Result<[T; crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES], WireError> {
    let mut v = Vec::with_capacity(crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES);
    for _ in 0..crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES {
        v.push(T::get(r)?);
    }
    v.try_into().map_err(|_| WireError::BadTag)
}

/// The committed wide-exp's COMMITMENT structure — `wire::VERSION` 26,
/// [`crate::committed_wide_exp::wexp_fused_on`]. Same shape as the lookup tag
/// above and for the same reason: a parse guide the verifier does not trust.
const FUSED_TAG_OFF: u8 = 0;
const FUSED_TAG_ON: u8 = 1;

impl ProofWire for crate::logup_ftree_verify::FTreeSharedTableProof {
    /// **THE SHARED TABLE SIDES, ON THE WIRE** — `wire::VERSION` 24, and
    /// `SHARED_ALPHA_INSTANCES` of each α-dependent part since 25.
    /// [`crate::logup_ftree_verify::FTreeVirtualProof`]'s codec minus the
    /// witness side, which moved to the blocks. Field order is the struct's, and
    /// the ONE `m_comm` is written once because `M` is α-independent.
    fn put(&self, w: &mut Vec<u8>) {
        self.m_comm.put(w);
        for t in &self.tab {
            t.put(w);
        }
        for &v in &self.m_at {
            put_e(w, v);
        }
        for pf in &self.m_at_proof {
            pf.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let m_comm = crate::hash_pcs::LigeroCommitment::get(r)?;
        let tab = get_instances::<crate::logup_ftree_verify::FTreeSideProof>(r)?;
        let mut m_at = [crate::goldilocks::Ext::default();
            crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES];
        for v in m_at.iter_mut() {
            *v = get_e(r)?;
        }
        let m_at_proof = get_instances::<LigeroProofExt>(r)?;
        Ok(crate::logup_ftree_verify::FTreeSharedTableProof { m_comm, tab, m_at, m_at_proof })
    }
}

/// **ONE INSTANCE'S TWO WITNESS SIDES** — `wire::VERSION` 31, issue #100 lever
/// A. Element side then row side, no tag and no count: the split is the
/// protocol's, and each side's layer count is screened against the arity the
/// verifier DERIVES (`committed_wide_exp::split_side_vars`).
impl ProofWire for crate::committed_wide_exp::SplitSides {
    fn put(&self, w: &mut Vec<u8>) {
        self.elem.put(w);
        self.row.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let elem = crate::logup_ftree_verify::FTreeSideProof::get(r)?;
        let row = crate::logup_ftree_verify::FTreeSideProof::get(r)?;
        Ok(crate::committed_wide_exp::SplitSides { elem, row })
    }
}

impl ProofWire for crate::committed_cast_lean::CastLookup {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            crate::committed_cast_lean::CastLookup::Logup(inst) => {
                wire::put_u8(w, LOOKUP_TAG_LOGUP);
                inst.put(w);
            }
            crate::committed_cast_lean::CastLookup::FTree(f) => {
                wire::put_u8(w, LOOKUP_TAG_FTREE);
                f.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        match r.u8()? {
            LOOKUP_TAG_LOGUP => Ok(crate::committed_cast_lean::CastLookup::Logup(
                crate::committed_cast_logup::LogupInstVirtual::get(r)?,
            )),
            LOOKUP_TAG_FTREE => Ok(crate::committed_cast_lean::CastLookup::FTree(
                crate::logup_ftree_verify::FTreeVirtualProof::get(r)?,
            )),
            _ => Err(WireError::BadTag),
        }
    }
}

impl ProofWire for crate::committed_requant::RequantLookup {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            crate::committed_requant::RequantLookup::Logup(inst) => {
                wire::put_u8(w, LOOKUP_TAG_LOGUP);
                inst.put(w);
            }
            crate::committed_requant::RequantLookup::FTree(f) => {
                wire::put_u8(w, LOOKUP_TAG_FTREE);
                f.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        match r.u8()? {
            LOOKUP_TAG_LOGUP => Ok(crate::committed_requant::RequantLookup::Logup(
                crate::committed_cast_logup::LogupInstVirtual::get(r)?,
            )),
            LOOKUP_TAG_FTREE => Ok(crate::committed_requant::RequantLookup::FTree(
                crate::logup_ftree_verify::FTreeVirtualProof::get(r)?,
            )),
            _ => Err(WireError::BadTag),
        }
    }
}

impl ProofWire for crate::committed_wide_exp::WexpLookup {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            crate::committed_wide_exp::WexpLookup::Logup(inst) => {
                wire::put_u8(w, LOOKUP_TAG_LOGUP);
                inst.put(w);
            }
            crate::committed_wide_exp::WexpLookup::FTree(f) => {
                wire::put_u8(w, LOOKUP_TAG_FTREE);
                f.put(w);
            }
            crate::committed_wide_exp::WexpLookup::FTreeShared(sides) => {
                wire::put_u8(w, LOOKUP_TAG_FTREE_SHARED);
                for side in sides {
                    side.put(w);
                }
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        match r.u8()? {
            LOOKUP_TAG_LOGUP => Ok(crate::committed_wide_exp::WexpLookup::Logup(
                crate::committed_cast_logup::LogupInstVirtual::get(r)?,
            )),
            LOOKUP_TAG_FTREE => Ok(crate::committed_wide_exp::WexpLookup::FTree(
                crate::logup_ftree_verify::FTreeVirtualProof::get(r)?,
            )),
            LOOKUP_TAG_FTREE_SHARED => Ok(crate::committed_wide_exp::WexpLookup::FTreeShared(
                get_instances::<crate::committed_wide_exp::SplitSides>(r)?,
            )),
            _ => Err(WireError::BadTag),
        }
    }
}

impl ProofWire for crate::committed_requant::CommittedRequantProof {
    /// **THE COMMITTED SOFTMAX DIVISION-REQUANT, ON THE WIRE** — `wire::VERSION`
    /// 16. Field order is the struct's; the shape is `CommittedWideExpProof`'s
    /// (column roots, one lookup, openings at the lookup point and at `τ`, the
    /// stacked zero-check and its openings, two terminal openings). Nothing here
    /// is validated against a shape: `verify_committed_requant` checks
    /// `col_comms.len()` against `arg_layout(p).n_cols` and every opening count
    /// against it, and a decoder cannot know `p`.
    fn put(&self, w: &mut Vec<u8>) {
        put_vec_pw(w, &self.col_comms);
        self.lookup.put(w);
        put_es(w, &self.open_lk);
        put_vec_pw(w, &self.open_lk_proof);
        put_es(w, &self.open_tau);
        put_vec_pw(w, &self.open_tau_proof);
        self.zc.put(w);
        put_e(w, self.zc_f);
        put_e(w, self.zc_g);
        put_es(w, &self.open_zc);
        put_vec_pw(w, &self.open_zc_proof);
        put_e(w, self.q_at);
        put_vec_pw(w, &self.q_at_proof);
        put_e(w, self.z_at);
        put_vec_pw(w, &self.z_at_proof);
        put_opt_pw(w, &self.fused);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::committed_requant::CommittedRequantProof {
            col_comms: get_vec_pw(r)?,
            lookup: crate::committed_requant::RequantLookup::get(r)?,
            open_lk: get_es(r)?,
            open_lk_proof: get_vec_pw(r)?,
            open_tau: get_es(r)?,
            open_tau_proof: get_vec_pw(r)?,
            zc: Sumcheck3ExtProof::get(r)?,
            zc_f: get_e(r)?,
            zc_g: get_e(r)?,
            open_zc: get_es(r)?,
            open_zc_proof: get_vec_pw(r)?,
            q_at: get_e(r)?,
            q_at_proof: get_vec_pw(r)?,
            z_at: get_e(r)?,
            z_at_proof: get_vec_pw(r)?,
            fused: get_opt_pw(r)?,
        })
    }
}

/// The fused requant arm (issue #99 D3, `wire::VERSION` 34): the batch, then
/// the one opening — the verifier's order.
impl ProofWire for crate::committed_requant::FusedRequantArm {
    fn put(&self, w: &mut Vec<u8>) {
        self.batch.put(w);
        self.open.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::committed_requant::FusedRequantArm {
            batch: BatchClaimsProof::get(r)?,
            open: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::committed_cast_lean::LeanCastProof {
    /// Design L's payload. `COMMITTED_CAST_BUILD.md` §7.2 owed this number and
    /// could not quote it: `n_cols` roots at 32 B plus `QUERIES = 40` Ligero
    /// column openings per opened column, each `O(√N)`. The codec is what makes
    /// it measurable — run the census on a wired proof rather than projecting.
    ///
    /// **The exception list is written as `u32` indices and read back
    /// UNVALIDATED here.** That is deliberate: `verify_lean_cast` checks
    /// ascending order and `< 2^n_vars` itself (a decoder that also checked
    /// would be a second body for one rule), and a decoder cannot know `n_vars`.
    ///
    /// **BOTH LOOKUP ARMS TRAVEL — `wire::VERSION` 16.** `lookup` is written
    /// through [`CastLookup`]'s codec, one discriminant byte then the arm. Before
    /// v16 the LogUp arm was written bare and `put` PANICKED on the tree arm, so
    /// a `ZKML_CAST_FTREE=1` run verified in process only. The byte does NOT let
    /// the prover choose the argument: `verify_lean_cast` still refuses the arm
    /// its own process did not ask for, so the discriminant is a parse guide,
    /// never a policy input — a flipped one is a decode error or a refusal.
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.col_comms.len());
        for c in &self.col_comms {
            c.put(w);
        }
        wire::put_len(w, self.exceptions.len());
        for i in &self.exceptions {
            wire::put_u32(w, *i);
        }
        wire::put_len(w, self.exc_open.len());
        for [a, b, c] in &self.exc_open {
            put_e(w, *a);
            put_e(w, *b);
            put_e(w, *c);
        }
        wire::put_len(w, self.exc_proof.len());
        for [a, b, c] in &self.exc_proof {
            a.put(w);
            b.put(w);
            c.put(w);
        }
        self.lookup.put(w);
        put_es(w, &self.open_lk);
        wire::put_len(w, self.open_lk_proof.len());
        for p in &self.open_lk_proof {
            p.put(w);
        }
        self.zc.put(w);
        put_e(w, self.zc_f);
        put_e(w, self.zc_g);
        put_es(w, &self.open_zc);
        wire::put_len(w, self.open_zc_proof.len());
        for p in &self.open_zc_proof {
            p.put(w);
        }
        put_es(w, &self.a_at);
        wire::put_len(w, self.a_at_proof.len());
        for p in &self.a_at_proof {
            p.put(w);
        }
        put_e(w, self.w_at);
        self.w_at_proof.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::committed_cast_lean::LeanCastProof {
            col_comms: r.vec(|r| crate::hash_pcs::LigeroCommitment::get(r))?,
            exceptions: r.vec(|r| r.u32())?,
            exc_open: r.vec(|r| Ok([get_e(r)?, get_e(r)?, get_e(r)?]))?,
            exc_proof: r.vec(|r| {
                Ok([LigeroProofExt::get(r)?, LigeroProofExt::get(r)?, LigeroProofExt::get(r)?])
            })?,
            lookup: crate::committed_cast_lean::CastLookup::get(r)?,
            open_lk: get_es(r)?,
            open_lk_proof: r.vec(|r| LigeroProofExt::get(r))?,
            zc: Sumcheck3ExtProof::get(r)?,
            zc_f: get_e(r)?,
            zc_g: get_e(r)?,
            open_zc: get_es(r)?,
            open_zc_proof: r.vec(|r| LigeroProofExt::get(r))?,
            a_at: get_es(r)?,
            a_at_proof: r.vec(|r| LigeroProofExt::get(r))?,
            w_at: get_e(r)?,
            w_at_proof: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::cast::CommittedCastProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.lean.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::cast::CommittedCastProof::new(
            crate::committed_cast_lean::LeanCastProof::get(r)?,
        ))
    }
}

impl ProofWire for EvalClaim<E> {
    fn put(&self, w: &mut Vec<u8>) {
        put_es(w, &self.point);
        put_e(w, self.value);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(EvalClaim { point: get_es(r)?, value: get_e(r)? })
    }
}

impl ProofWire for LigeroProofExt {
    /// **The Merkle path nodes are DEDUPLICATED on the wire.**
    ///
    /// An opening carries `queries` independent root-to-leaf paths over ONE
    /// tree, so the upper levels are re-sent up to `queries` times: measured at
    /// the mid shape, 3680 path nodes over 17 openings of which only 282 are
    /// distinct, i.e. 117 760 B carrying 9 024 B of information. That was
    /// 19% of the whole proof after the reveal packing.
    ///
    /// This writes each distinct node ONCE into a per-opening table and replaces
    /// every path entry with a varint index into it. The 32-byte digests are
    /// incompressible; the redundancy is entirely in the repetition.
    ///
    /// **Nothing about verification changes, and that is the point.** The
    /// decoded proof is the same `Vec<(idx, col, path)>` it always was, so
    /// `verify_ext`, `verify_base` and `verify_path` are untouched, and every
    /// soundness gate over them — the `path.len() != depth` shallow-re-root
    /// refusal, the `cols.len() != queries` empty-columns refusal, the root
    /// comparison — keeps exactly the strength it had. A true Merkle multiproof
    /// would save the remaining ~5 KB by dropping the index list too, but it
    /// would rewrite the path loop those gates guard, which is a much larger
    /// change against a much worse risk.
    ///
    /// An out-of-range index is a clean `NonCanonical`, and so — since red team
    /// round 9 — is any table that is not the one the encoder would have
    /// written. The first version of this said a table entry nothing references
    /// was "legal but pointless, and cannot help a prover". The second half is
    /// true: every node still has to hash to the committed root. The first half
    /// was the defect. A padded table makes the encoding NON-INJECTIVE — round 9
    /// appended one unreferenced digest to a real proof and got a byte string 32
    /// bytes longer that decodes to the same proof and VERIFIES — which falsifies
    /// the injectivity the packed codec is built around and makes a proof digest
    /// stop being a proof identity. See [`Self::get`] for the three rules that
    /// pin the canonical form.
    fn put(&self, w: &mut Vec<u8>) {
        let _g = crate::profile::scope("wire.ligero");
        let (v, cols) = self.wire_parts();
        let (mask_root, mask_cols) = self.mask_parts();
        put_es(w, v);
        // First appearance order, so the encoder needs no sort and the decoder
        // needs no ordering assumption. The mask paths (channel B) join the SAME
        // table, after every main path — first appearance over the whole
        // encoding, which is the order `get` reads.
        let mut table: Vec<[u8; 32]> = Vec::new();
        let mut index: std::collections::HashMap<[u8; 32], usize> = std::collections::HashMap::new();
        let main_paths = cols.iter().map(|(_, _, path)| path);
        for path in main_paths.chain(mask_cols.iter().map(|(_, path)| path)) {
            for n in path {
                if !index.contains_key(n) {
                    index.insert(*n, table.len());
                    table.push(*n);
                }
            }
        }
        wire::put_len(w, table.len());
        for n in &table {
            wire::put_arr32(w, n);
        }
        wire::put_len(w, cols.len());
        for (idx, col, path) in cols {
            // The column index is a varint too: it is bounded by the encoded
            // width, and the verifier re-derives it from the transcript anyway
            // (`*jq != q` is a refusal), so eight bytes for it was pure framing.
            wire::put_varint(w, *idx as u64);
            put_bs(w, col);
            wire::put_varint(w, path.len() as u64);
            for n in path {
                wire::put_varint(w, index[n] as u64);
            }
        }
        // THE MASK ROW (channel B, `hash_pcs::absorb_mask_root_and_claim`),
        // written iff present. The decoder has no `hide` bit, so presence rides
        // on a length it already reads: a hiding `v` is `m_cols + pad` long with
        // `0 < pad ≤ m_cols/2` (`hiding_pad_len`), i.e. STRICTLY between two
        // consecutive powers of two, while an open `v` is exactly `m_cols = 2^lc`.
        // An open commitment's opening is therefore byte-for-byte the v16
        // encoding, and `verify_ext` refuses the two mixed cases either way. The
        // count is `cols.len()`, which `verify_ext` demands, so no second prefix.
        if let Some(root) = mask_root {
            wire::put_arr32(w, root);
            for (m, path) in mask_cols {
                put_e(w, *m);
                wire::put_varint(w, path.len() as u64);
                for n in path {
                    wire::put_varint(w, index[n] as u64);
                }
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        /// One path: a varint count bounded by the bytes left, then indices into
        /// `table` that obey the restricted-growth rule (`high` is the number of
        /// slots introduced so far).
        fn read_path(r: &mut Reader<'_>, table: &[[u8; 32]], high: &mut usize) -> Result<Vec<[u8; 32]>, WireError> {
            // Every path entry is at least one byte, so bounding the count by the
            // bytes remaining is the same OOM guard `read_len` gives a `u64`
            // prefix.
            let n = usize::try_from(r.varint()?).map_err(|_| WireError::BadLength)?;
            if n > r.remaining() {
                return Err(WireError::BadLength);
            }
            let mut path = Vec::with_capacity(n);
            for _ in 0..n {
                let k = usize::try_from(r.varint()?).map_err(|_| WireError::NonCanonical)?;
                if k > *high {
                    return Err(WireError::NonCanonical);
                }
                if k == *high {
                    *high += 1;
                }
                path.push(*table.get(k).ok_or(WireError::NonCanonical)?);
            }
            Ok(path)
        }
        let v = get_es(r)?;
        let nt = r.read_len()?;
        // `read_len` bounds `nt` by the bytes remaining, which is the OOM guard;
        // a table claiming more entries than 32-byte reads can satisfy fails on
        // the first short `arr32`.
        let mut table = Vec::with_capacity(nt);
        for _ in 0..nt {
            table.push(r.arr32()?);
        }
        // CANONICAL TABLE, rule 1 of 3: no digest appears twice. A table holding
        // `[a, a]` lets a path point at slot 1 where the encoder pointed at slot
        // 0, which is a second spelling of one proof.
        let mut seen = std::collections::HashSet::with_capacity(nt);
        for n in &table {
            if !seen.insert(*n) {
                return Err(WireError::NonCanonical);
            }
        }
        // Rule 2: FIRST-APPEARANCE ORDER. The encoder assigns slots in the order
        // the nodes are first seen, so the index stream is a restricted-growth
        // string — the first reference to slot `k` cannot precede a reference to
        // slot `k - 1`. `high` is the number of slots introduced so far.
        let mut high: usize = 0;
        let cols = r.vec(|r| {
            let idx = usize::try_from(r.varint()?).map_err(|_| WireError::NonCanonical)?;
            let col = get_bs(r)?;
            let path = read_path(r, &table, &mut high)?;
            Ok((idx, col, path))
        })?;
        // The mask row, iff `v` is a padded row — see `put`: `m_cols + pad` with
        // `m_cols ≥ 1` is at least 2 and strictly between two powers of two. An
        // EMPTY `v` (a hand-built or truncated opening) is not one, and decodes
        // as before. `cols.len()` symbols.
        let (mask_root, mask_cols) = if v.is_empty() || v.len().is_power_of_two() {
            (None, Vec::new())
        } else {
            let root = r.arr32()?;
            let mut mcols = Vec::with_capacity(cols.len());
            for _ in 0..cols.len() {
                let m = get_e(r)?;
                let path = read_path(r, &table, &mut high)?;
                mcols.push((m, path));
            }
            (Some(root), mcols)
        };
        // Rule 3: every entry is referenced. A table with a digest no path uses
        // is 32 bytes of a serialized proof that can be edited freely.
        if high != nt {
            return Err(WireError::NonCanonical);
        }
        Ok(LigeroProofExt::from_wire_parts_masked(v, cols, mask_root, mask_cols))
    }
}

impl ProofWire for ChainedLookupProof {
    fn put(&self, w: &mut Vec<u8>) {
        let _g = crate::profile::scope("wire.perm");
        // VARINT since `wire::VERSION` 23. A perm index is `< 2^n_vars`, three
        // bytes at the deployed MLP widths, and `put_usize` spent eight on it:
        // `lookup_perm` was 4 294 967 424 B of the reference `.zkp` (8.3 %),
        // 4.03 GB of it the fixed width (`docs/findings/sequence-flat-attention.md`
        // F2). The decoder accepts any LEB128 the reader accepts; the verifier
        // still range-checks every index against the table.
        // …and ACROSS THE POOL ([`put_chunked`]) since it was measured: the run
        // is one varint per MLP lookup row, `S·d_ff` of them per layer, and the
        // `wire::put_vec` loop that wrote it was single-threaded — 15 % of
        // `prove.layer_spill.encode` at L=4 seq 512. Same length prefix, same
        // LEB128, same bytes.
        wire::put_len(w, self.perm.len());
        put_chunked(w, &self.perm, |w, x| wire::put_varint(w, *x as u64));
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(ChainedLookupProof { perm: r.vec(|r| r.varint().map(|v| v as usize))? })
    }
}

impl<T: WireDyadic> ProofWire for CastProof<B, T> {
    /// PACKED (see "the PACKED reveal encoding" above). The record was
    /// `bool + u64 + dyadic` = 12 fixed bytes; it is now a sign BIT, a minimal
    /// varint magnitude and the same 3-byte dyadic, laid out as three parallel
    /// runs so the bitmap is contiguous. Measured 12 B/element -> 6.14.
    ///
    /// **All three runs are now parallel, and the layout is untouched.** This was
    /// the last fully serial encoder in the proof and it is the biggest bucket on
    /// the wire after F1 took the requant reveal out — `cast_reveal` is 65.8 % of
    /// the `.zkp` at L=4 seq 512 real width
    /// (`docs/analysis/l16-profile.md` §12, `[PROOFCSV]`), and F1 leaves it the
    /// largest reference-shape bucket too (`docs/findings/sequence-flat-attention.md`
    /// §1.2 + §7.6). `wire.cast` measured **53 % of
    /// `prove.layer_spill.encode`** there, against a `wide_exp` run four times
    /// its size per second because that one had been through PR #49.
    ///
    /// Three things went, in order of what they cost:
    ///
    /// 1. the `Vec<bool>` — `n` bytes allocated to carry `n` bits into
    ///    `wire::put_bits`, which then read them one at a time. [`fold_signs`]
    ///    (the pass [`put_bs_packed`] already shared) writes the same bitmap
    ///    eight bits per chunk across the pool and hands back the magnitudes from
    ///    the SAME pass, so the tuple array is read once instead of three times;
    /// 2. the varint loop, serial `Vec::push` per byte — [`put_chunked`];
    /// 3. the dyadic loop, three pushes per element — [`put_chunked`] again, with
    ///    `put_d` unchanged, so the range invariants and their decoder refusals
    ///    are exactly where they were.
    fn put(&self, w: &mut Vec<u8>) {
        let _g = crate::profile::scope("wire.cast");
        wire::put_len(w, self.revealed.len());
        let mags = fold_signs(w, &self.revealed, |&(s, m, _)| (s, m));
        put_chunked(w, &mags, |w, m| wire::put_varint(w, *m));
        put_chunked(w, &self.revealed, |w, (_, _, t)| t.put_d(w));
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let n = r.read_len()?;
        let signs = r.bits(n)?;
        let mut mags = Vec::with_capacity(n);
        for _ in 0..n {
            mags.push(r.varint()?);
        }
        // `(negative, 0)` is a SECOND SPELLING OF ZERO, and since the reveal
        // record became `value ‖ target` the two spellings hash to the same
        // Fiat-Shamir image — so without this the wire carries a bit the
        // transcript does not, and a relayer can re-spell a valid proof into a
        // different valid byte string. (The 18-byte record put the sign in
        // `buf[0]`, which is what used to bind it; `not_one_byte_of_a_serialized_
        // proof_can_be_flipped_and_still_verify` found the byte the moment that
        // stopped being true.) The prover cannot emit it —
        // `decompose_exact_dyadic` returns `sign = false` for zero — so nothing
        // honest is refused. Same refusal `get_bs_packed` makes for a
        // sign-folded vector.
        if signs.iter().zip(&mags).any(|(&s, &m)| s && m == 0) {
            return Err(WireError::NonCanonical);
        }
        let mut revealed = Vec::with_capacity(n);
        for i in 0..n {
            revealed.push((signs[i], mags[i], T::get_d(r)?));
        }
        Ok(CastProof { revealed, _marker: std::marker::PhantomData })
    }
}

impl ProofWire for SoftmaxRequantProofExt {
    /// PACKED, and now ONE vector: the recombination `z = q·D + rem`,
    /// sign-folded through [`put_bs_packed`] (a scaled numerator is routinely
    /// negative, and a negative field element's canonical limb is nearly 2^64)
    /// with the magnitudes bit-packed by [`put_mags`].
    ///
    /// This is where the reveal reduction is CHEAPEST TO GET WRONG, so the
    /// honest statement (REQUANT_REVEAL_REDUCTION.md §2.5): `z`'s packed width
    /// is `bits(q) + bits(D_row)`, which is what `(q, rem)` already costs when
    /// the remainder is nonzero — a WASH at real-checkpoint widths (~5.75 B
    /// either way, 51% of cells live), and a regression only on the degenerate
    /// power-of-two-`D` fixture where every remainder is zero. The Fiat-Shamir
    /// image, which is what the proof is priced in, falls 3x unconditionally.
    ///
    /// Two wire-level aliases retire with the pair: `rem_sign` and `rem_mag`
    /// were two INDEPENDENT length-prefixed runs (a mismatch was decodable), and
    /// `(rem_sign = true, rem_mag = 0)` was a second spelling of zero.
    /// `get_bs_packed` refuses both classes for one vector by construction.
    fn put(&self, w: &mut Vec<u8>) {
        let _g = crate::profile::scope("wire.requant");
        put_bs_packed(w, &self.z);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(SoftmaxRequantProofExt { z: get_bs_packed(r)? })
    }
}

impl ProofWire for WideExpMatrixProofExt {
    /// PACKED and SIGN-FOLDED ([`put_is_packed`]). The reveal used to be
    /// `num_digits` separate values per element behind a per-element length
    /// prefix, then ONE varint of the delta — and at a masked position that
    /// delta carried the whole `2^(26 + frac)` causal-mask term, i.e. a
    /// SEVEN-BYTE varint restating an index. Half of `S²` is masked. The mask is
    /// now factored out of the value (`WideExpMatrixProofExt::rho`), leaving a
    /// residual whose magnitudes share one `put_mags` width across the block.
    fn put(&self, w: &mut Vec<u8>) {
        let _g = crate::profile::scope("wire.wide_exp");
        put_bs_packed(w, &self.s_max);
        put_is_packed(w, &self.rho);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(WideExpMatrixProofExt { s_max: get_bs_packed(r)?, rho: get_is_packed(r)? })
    }
}

impl ProofWire for GenRopeProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.x_final);
        put_masked_port(w, &self.masked);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(GenRopeProofExt { sumcheck: SumcheckExtProof::get(r)?, x_final: get_e(r)?, masked: get_masked_port(r)? })
    }
}

// ---------------------------------------------------------------------------
// resident::reduce
// ---------------------------------------------------------------------------

/// Masked port unit block (MV2a, DEV; D23 wire order): `mu_t`, the rounds,
/// the masked finals. Written only when present, so flag-off bytes are
/// unchanged; read only when the masked-port statement is on (the auditor's
/// statement decides, never the bytes).
fn put_masked_port(w: &mut Vec<u8>, m: &Option<crate::resident::reduce::masked_port::MaskedPort>) {
    if let Some(m) = m {
        put_e(w, m.mu_t);
        wire::put_len(w, m.rounds.len());
        for rd in &m.rounds {
            wire::put_len(w, rd.len());
            for v in rd {
                put_e(w, *v);
            }
        }
        wire::put_len(w, m.finals.len());
        for v in &m.finals {
            put_e(w, *v);
        }
    }
}

/// The closed list of units whose tail the statement decides (P-CLAIM-291, P-CLAIM-293):
/// a masked unit reads its tail; the B1 stub and a C1a clear site read none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TailUnit {
    Masked,
    Stub(&'static str),
    Clear(&'static str),
}

/// Reader: does a tail follow this unit? Public statement and unit kind only.
fn tail_read(u: TailUnit) -> bool {
    use crate::resident::reduce::masked_port as mp;
    mp::statement()
        && match u {
            TailUnit::Masked => true,
            TailUnit::Stub(_) => !mp::stub_decode(),
            TailUnit::Clear(s) => !mp::clear_decode(s),
        }
}

/// Writer: a tail added or omitted against the closed list is refused by name.
fn tail_put_check(m: &Option<crate::resident::reduce::masked_port::MaskedPort>, u: TailUnit) {
    use crate::resident::reduce::masked_port as mp;
    if !mp::put_armed() {
        return;
    }
    match u {
        // Z2-B: a head unit of a part off CLEAR_AT_C1B (0xF5) carries its tail, never a clear form
        TailUnit::Clear(s) if mp::head_masked(s) => assert!(m.is_some(), "{}: {s}", mp::NAME_TAIL_OMITTED),
        TailUnit::Clear(s) => assert!(m.is_none(), "{}: {s}", mp::NAME_MASKED_AT_CLEAR_SITE),
        TailUnit::Stub(s) => assert!(
            m.is_none() || !crate::skel::silu_swap_on(),
            "{}: {s}",
            crate::resident::mlp::sound::NAME_B1_STUB
        ),
        TailUnit::Masked => assert!(m.is_some() || !mp::adopted_part_f(), "{}", mp::NAME_TAIL_OMITTED),
    }
}

pub(crate) fn put_batch_unit(w: &mut Vec<u8>, b: &BatchClaimsProof, u: TailUnit) {
    b.sumcheck.put(w);
    put_e(w, b.f_final);
    tail_put_check(&b.masked, u);
    put_masked_port(w, &b.masked);
}

pub(crate) fn get_batch_unit(r: &mut Reader<'_>, u: TailUnit) -> Result<BatchClaimsProof, WireError> {
    Ok(BatchClaimsProof { sumcheck: SumcheckExtProof::get(r)?, f_final: get_e(r)?, masked: get_masked_port_as(r, u)? })
}

pub(crate) fn put_rowscale_unit(w: &mut Vec<u8>, b: &RowscaleReduceProof, u: TailUnit) {
    b.sumcheck.put(w);
    put_e(w, b.u_final);
    put_e(w, b.x_final);
    tail_put_check(&b.masked, u);
    put_masked_port(w, &b.masked);
}

pub(crate) fn get_rowscale_unit(r: &mut Reader<'_>, u: TailUnit) -> Result<RowscaleReduceProof, WireError> {
    Ok(RowscaleReduceProof {
        sumcheck: SumcheckExtProof::get(r)?,
        u_final: get_e(r)?,
        x_final: get_e(r)?,
        masked: get_masked_port_as(r, u)?,
    })
}

fn get_masked_port(
    r: &mut Reader<'_>,
) -> Result<Option<crate::resident::reduce::masked_port::MaskedPort>, WireError> {
    get_masked_port_as(r, TailUnit::Masked)
}

fn get_masked_port_as(
    r: &mut Reader<'_>,
    u: TailUnit,
) -> Result<Option<crate::resident::reduce::masked_port::MaskedPort>, WireError> {
    if !tail_read(u) {
        return Ok(None);
    }
    let mu_t = get_e(r)?;
    let rounds = r.vec(|r| r.vec(get_e))?;
    let finals = r.vec(get_e)?;
    Ok(Some(crate::resident::reduce::masked_port::MaskedPort { mu_t, rounds, finals }))
}

impl ProofWire for BatchClaimsProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_batch_unit(w, self, TailUnit::Masked);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        get_batch_unit(r, TailUnit::Masked)
    }
}

impl<T: WireDyadic> ProofWire for CastReduceProof<T> {
    fn put(&self, w: &mut Vec<u8>) {
        // The committed discharge rides the wire in the SAME version bump as the
        // row-scale certificate — `COMMITTED_CAST_BUILD.md` §3.3's "one version
        // bump between them, not two". It replaced a prover-side panic that
        // existed only while this codec did not.
        //
        // `reveal_bytes` still does NOT travel (it is an accounting value, and
        // `get` reconstructs it as 0), which is the precedent this field follows.
        self.cast.put(w);
        put_opt_pw(w, &self.committed);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(CastReduceProof {
            cast: CastProof::<B, T>::get(r)?,
            reveal_bytes: 0,
            committed: get_opt_pw(r)?,
        })
    }
}

impl ProofWire for HadamardReduceProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.a_final);
        put_e(w, self.b_final);
        put_masked_port(w, &self.masked);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(HadamardReduceProof {
            sumcheck: Sumcheck3ExtProof::get(r)?,
            a_final: get_e(r)?,
            b_final: get_e(r)?,
            masked: get_masked_port(r)?,
        })
    }
}

/// The committed `mlp.h`: the public per-block fracs, the exhibited elements
/// that pin them, and the three reductions that replace the blocked reveal. The
/// Design L cast itself rides `MlpHalfProof::h_cast`.
impl ProofWire for crate::resident::mlp::sound::HCommittedProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_usize(w, self.fracs.len());
        for &f in &self.fracs {
            wire::put_u32(w, f);
        }
        wire::put_usize(w, self.exhibit.len());
        for &(i, s, m) in &self.exhibit {
            wire::put_u32(w, i);
            w.push(u8::from(s));
            wire::put_u64(w, m);
        }
        let (ob, oi, os, om) = self.odd;
        wire::put_u32(w, ob);
        wire::put_u32(w, oi);
        w.push(u8::from(os));
        wire::put_u64(w, om);
        put_batch_unit(w, &self.exhibit_join, TailUnit::Stub("mlp.h.exhibit_join"));
        put_rowscale_unit(w, &self.down, TailUnit::Stub("mlp.h.down"));
        put_rowscale_unit(w, &self.up, TailUnit::Stub("mlp.h.up"));
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::resident::mlp::sound::HCommittedProof {
            fracs: r.vec(|r| r.u32())?,
            exhibit: r.vec(|r| Ok((r.u32()?, r.u8()? != 0, r.u64()?)))?,
            odd: (r.u32()?, r.u32()?, r.u8()? != 0, r.u64()?),
            exhibit_join: get_batch_unit(r, TailUnit::Stub("mlp.h.exhibit_join"))?,
            down: get_rowscale_unit(r, TailUnit::Stub("mlp.h.down"))?,
            up: get_rowscale_unit(r, TailUnit::Stub("mlp.h.up"))?,
        })
    }
}

/// Version 2's committed lookup: the `silu` anchor (commitment + two openings)
/// and the LogUp instance. The `silu(pt_b)` scalar is the only handed value and
/// the opening beside it is what binds it.
impl ProofWire for crate::resident::mlp::sound::GateLogupProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.silu_comm.put(w);
        self.silu_at_in.put(w);
        put_e(w, self.silu_at_b);
        self.silu_at_b_proof.put(w);
        self.logup.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::resident::mlp::sound::GateLogupProof {
            silu_comm: crate::hash_pcs::LigeroCommitment::get(r)?,
            silu_at_in: LigeroProofExt::get(r)?,
            silu_at_b: get_e(r)?,
            silu_at_b_proof: LigeroProofExt::get(r)?,
            logup: crate::committed_cast_logup::LogupInstVirtual::get(r)?,
        })
    }
}

/// The committed MLP-lookup arm's gate cast: the wide gate exponent, then the
/// cast. Present exactly when that arm is on, and its `Option` tag is the only
/// thing about the arm the wire carries — the verifier's own predicate decides
/// which shape it demands, and refuses both mismatches.
impl ProofWire for crate::resident::mlp::sound::GateCastProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_u32(w, self.frac);
        self.cast.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::resident::mlp::sound::GateCastProof {
            frac: r.u32()?,
            cast: CastReduceProof::<Fp8>::get(r)?,
        })
    }
}

impl ProofWire for LookupReduceProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.lookup.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LookupReduceProof { lookup: ChainedLookupProof::get(r)?, reveal_bytes: 0 })
    }
}

impl ProofWire for MatmulReduceProof {
    // Masked DS (11.6 (h), ruling E-17): `mu_t`, the rounds, the activation final; no weight final.
    fn put(&self, w: &mut Vec<u8>) {
        match self.mu_t {
            Some(m) => {
                put_e(w, m);
                self.sumcheck.put(w);
                put_e(w, self.a_final);
            }
            None => {
                self.sumcheck.put(w);
                put_e(w, self.a_final);
                put_e(w, self.b_final);
            }
        }
        put_masked_port(w, &self.masked);
    }
    /// Activation-side reader (scores, av): the masked port tail follows when
    /// the statement says Part F; the weight side reads `get_plain`.
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let mut p = Self::get_plain(r)?;
        p.masked = get_masked_port(r)?;
        Ok(p)
    }
}

impl MatmulReduceProof {
    /// The clear body with no masked tail (weight operands).
    pub fn get_plain(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(MatmulReduceProof {
            sumcheck: SumcheckExtProof::get(r)?,
            a_final: get_e(r)?,
            b_final: get_e(r)?,
            mu_t: None,
            masked: None,
        })
    }
    /// A masked weight DS (spec 11.6 (h), v1.4.7 E-17): `mu_t`, the rounds,
    /// the activation final; no weight-side final.
    pub fn get_masked(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let mu_t = Some(get_e(r)?);
        let sumcheck = SumcheckExtProof::get(r)?;
        Ok(MatmulReduceProof { sumcheck, a_final: get_e(r)?, b_final: <E as ark_ff::Zero>::zero(), mu_t, masked: None })
    }

    /// Reader of a WEIGHT-side DS (wq, wo, wk, wv, gate, up, down): the
    /// masked layout under a private-weights statement, else [`Self::get`].
    /// The activation-side DS (scores, av) always read with `get`. The
    /// auditor's statement decides, never the bytes.
    pub fn get_w(r: &mut Reader<'_>) -> Result<Self, WireError> {
        if masked_weights() {
            Self::get_masked(r)
        } else {
            Self::get_plain(r)
        }
    }
}

/// Is a weight DS on the wire in the masked form (E-17)? The private-weights
/// statement at version 4 decides, never the bytes.
fn masked_weights() -> bool {
    crate::skel::v4v::msc_ds::active() || crate::skel::private_v4()
}

impl ProofWire for RowscaleReduceProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_rowscale_unit(w, self, TailUnit::Masked);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        get_rowscale_unit(r, TailUnit::Masked)
    }
}

// ---------------------------------------------------------------------------
// attention half
// ---------------------------------------------------------------------------

impl ProofWire for crate::committed_wide_exp::CommittedWideExpProof {
    /// **THE COMMITTED WIDE-EXP, ON THE WIRE** — `wire::VERSION` 10.
    ///
    /// Field order is the struct's, and every part already had a codec: the
    /// column roots, the merged LogUp instance
    /// (`committed_cast_logup::LogupInstVirtual`, above), the degree-3
    /// zero-check, and the terminal `LigeroProofExt` openings. Nothing new was
    /// invented here; the shape is `LeanCastProof`'s, which is the argument this
    /// one was built from.
    ///
    /// Two encoding choices worth naming:
    ///
    /// * **`s_max` NO LONGER TRAVELS — `wire::VERSION` 11.** The `put_bs_packed`
    ///   run that used to carry one value per query row is gone; what replaces it
    ///   is three row-arity `LigeroCommitment` roots and five openings, none of
    ///   which is a function of `Q·Kᵀ` an attacker can read. The census is
    ///   unaffected: a committed block has always been charged WHOLE by
    ///   `part_bytes`, and `cen_wide_exp`'s `s_max` run is the REVEAL arm's,
    ///   which does not move.
    /// * `denom` is plain `u64`. It is `O(S)` per block and it is a softmax
    ///   denominator — a sum of `S` numerators, so it is WIDE, and `put_mags`
    ///   would spend a mode byte to discover that. It exists only on this arm:
    ///   the reveal verifier derives it from the revealed matrix, and with the
    ///   matrix committed it has to travel (`CommittedWideExpProof::denom`).
    /// * **BOTH LOOKUP ARMS TRAVEL — `wire::VERSION` 22.** `lookup` used to be a
    ///   bare `LogupInstVirtual`; it is now written through
    ///   [`crate::committed_wide_exp::WexpLookup`]'s codec, one discriminant
    ///   byte (`LOOKUP_TAG_LOGUP` / `LOOKUP_TAG_FTREE`) then the arm — the
    ///   third instance of the shape `CastLookup` and `RequantLookup` already
    ///   have. With `ZKML_COMMITTED_WIDE_EXP=0` the committed vector is empty,
    ///   so the flag-off file does not move at all; with it on and
    ///   `ZKML_WEXP_FTREE=0` the file grows by exactly ONE BYTE PER BLOCK and
    ///   nothing else. The byte is a parse guide, not a policy input:
    ///   `verify_committed_wide_exp` refuses the arm its own process did not
    ///   select, so a prover cannot pick the argument by writing a byte.
    ///
    /// Nothing decoded here is validated against a shape, deliberately and on
    /// the same grounds as `LeanCastProof`'s codec: a decoder cannot know
    /// `n_vars`, and [`crate::committed_wide_exp::verify_committed_wide_exp`]
    /// checks every length it depends on against the PUBLIC
    /// [`crate::committed_wide_exp::WexpParams`]. A second body for one rule is
    /// the divergence `GATE_DISCIPLINE.md` §6 is about.
    fn put(&self, w: &mut Vec<u8>) {
        put_vec_pw(w, &self.col_comms);
        put_vec_pw(w, &self.sm_comms);
        put_es(w, &self.open_sm_lk);
        put_vec_pw(w, &self.open_sm_lk_proof);
        put_es(w, &self.sm_at);
        put_vec_pw(w, &self.sm_at_proof);
        wire::put_len(w, self.denom.len());
        for d in &self.denom {
            wire::put_u64(w, *d);
        }
        self.lookup.put(w);
        put_es(w, &self.open_lk);
        put_vec_pw(w, &self.open_lk_proof);
        put_es(w, &self.open_d1);
        put_vec_pw(w, &self.open_d1_proof);
        self.zc.put(w);
        put_e(w, self.zc_f);
        put_e(w, self.zc_g);
        put_es(w, &self.open_zc);
        put_vec_pw(w, &self.open_zc_proof);
        put_e(w, self.e_at);
        put_vec_pw(w, &self.e_at_proof);
        for v in &self.out_at {
            put_e(w, *v);
        }
        put_vec_pw(w, &self.out_at_proof);
        // **THE FUSED ARM — `wire::VERSION` 26.** One discriminant byte then the
        // arm, the shape `WexpLookup` / `CastLookup` / `RequantLookup` already
        // have. A parse guide, not a policy input: `verify_wexp_stage` refuses
        // the arm its own process did not select, so a prover cannot pick the
        // argument by writing a byte.
        match &self.fused {
            None => wire::put_u8(w, FUSED_TAG_OFF),
            Some(f) => {
                wire::put_u8(w, FUSED_TAG_ON);
                f.col_batch.put(w);
                put_es(w, &f.col_extra);
                f.col_open.put(w);
                f.sm_batch.put(w);
                f.sm_open.put(w);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::committed_wide_exp::CommittedWideExpProof {
            col_comms: get_vec_pw(r)?,
            sm_comms: get_vec_pw(r)?,
            open_sm_lk: get_es(r)?,
            open_sm_lk_proof: get_vec_pw(r)?,
            sm_at: get_es(r)?,
            sm_at_proof: get_vec_pw(r)?,
            denom: r.vec(|r| r.u64())?,
            lookup: crate::committed_wide_exp::WexpLookup::get(r)?,
            open_lk: get_es(r)?,
            open_lk_proof: get_vec_pw(r)?,
            open_d1: get_es(r)?,
            open_d1_proof: get_vec_pw(r)?,
            zc: Sumcheck3ExtProof::get(r)?,
            zc_f: get_e(r)?,
            zc_g: get_e(r)?,
            open_zc: get_es(r)?,
            open_zc_proof: get_vec_pw(r)?,
            e_at: get_e(r)?,
            e_at_proof: get_vec_pw(r)?,
            out_at: [get_e(r)?, get_e(r)?],
            out_at_proof: get_vec_pw(r)?,
            fused: match r.u8()? {
                FUSED_TAG_OFF => None,
                FUSED_TAG_ON => Some(crate::committed_wide_exp::FusedWexpArm {
                    col_batch: BatchClaimsProof::get(r)?,
                    col_extra: get_es(r)?,
                    col_open: LigeroProofExt::get(r)?,
                    sm_batch: BatchClaimsProof::get(r)?,
                    sm_open: LigeroProofExt::get(r)?,
                }),
                _ => return Err(WireError::BadTag),
            },
        })
    }
}

impl ProofWire for HeadProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.requant.put(w);
        self.wo_mm.put(w);
        self.av_mm.put(w);
        put_vec_pw(w, &self.wide_exp);
        // BOTH ARMS TRAVEL. Exactly one of these two vectors is non-empty and
        // which one is a property of the PROCESS, so the empty one costs its
        // 8-byte length prefix and nothing else — the `wire::VERSION` 10 break.
        //
        // The comment this replaced said `wide_exp_c` was absent on "the same
        // precedent as `CastReduceProof::committed`", and that precedent does
        // not exist: `CastReduceProof::committed` IS on the wire, thirty lines
        // up (`put_opt_pw(w, &self.committed)`). The field that actually rides
        // nowhere is `reveal_bytes`, an accounting counter no verifier reads.
        put_vec_pw(w, &self.wide_exp_c);
        // THE COMMITTED REQUANT ARM — `wire::VERSION` 16. Same two-arm contract
        // as `wide_exp_c` above: which arm ran is a property of the PROCESS, the
        // arity screen in `verify_attn_half_sound_general` refuses a mismatch,
        // and on the shipping (reveal) arm this is the 1-byte `None` tag. Before
        // v16 this field rode nowhere and a `ZKML_COMMITTED_REQUANT=1` file came
        // back `None`, so the arm verified in process only.
        put_opt_pw(w, &self.requant_c);
        put_vec_pw(w, &self.scores_mm);
        put_opt_pw(w, &self.q_join);
        self.q_cast.put(w);
        self.q_rope.put(w);
        self.q_mm.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(HeadProof {
            requant: SoftmaxRequantProofExt::get(r)?,
            wo_mm: MatmulReduceProof::get_w(r)?,
            av_mm: MatmulReduceProof::get(r)?,
            wide_exp: get_vec_pw(r)?,
            wide_exp_c: get_vec_pw(r)?,
            // Struct-literal fields are evaluated in SOURCE order, so this line's
            // position is the read position: after `wide_exp_c`, as written.
            requant_c: get_opt_pw(r)?,
            scores_mm: get_vec_pw(r)?,
            q_join: get_opt_pw(r)?,
            q_cast: CastReduceProof::<Fp8>::get(r)?,
            q_rope: GenRopeProofExt::get(r)?,
            q_mm: MatmulReduceProof::get_w(r)?,
        })
    }
}

impl ProofWire for KvGroupProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_opt_pw(w, &self.k_batch);
        self.k_cast.put(w);
        self.k_rope.put(w);
        self.k_mm.put(w);
        put_opt_pw(w, &self.v_batch);
        self.v_cast.put(w);
        self.v_mm.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(KvGroupProof {
            k_batch: get_opt_pw(r)?,
            k_cast: CastReduceProof::<Fp8>::get(r)?,
            k_rope: GenRopeProofExt::get(r)?,
            k_mm: MatmulReduceProof::get_w(r)?,
            v_batch: get_opt_pw(r)?,
            v_cast: CastReduceProof::<Fp8>::get(r)?,
            v_mm: MatmulReduceProof::get_w(r)?,
        })
    }
}

impl ProofWire for crate::resident::attn::sound::FusedHeadOpening {
    fn put(&self, w: &mut Vec<u8>) {
        self.batch.put(w);
        self.open.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::resident::attn::sound::FusedHeadOpening {
            batch: crate::stark::attn::ext::BatchNMultiProofExt::get(r)?,
            open: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::resident::attn::sound::FusedWeightOpenings {
    fn put(&self, w: &mut Vec<u8>) {
        self.wq.put(w);
        self.wo.put(w);
        self.wk.put(w);
        self.wv.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        use crate::resident::attn::sound::FusedHeadOpening as F;
        Ok(crate::resident::attn::sound::FusedWeightOpenings {
            wq: F::get(r)?,
            wo: F::get(r)?,
            wk: F::get(r)?,
            wv: F::get(r)?,
        })
    }
}

impl ProofWire for AttnHalfProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.x2_cast.put(w);
        put_e(w, self.attn_at);
        put_es(w, &self.head_ats);
        put_vec_pw(w, &self.heads);
        put_opt_pw(w, &self.wexp_shared);
        put_vec_pw(w, &self.kv);
        put_opt_pw(w, &self.w_open);
        self.n1_batch.put(w);
        self.n1_cast.put(w);
        self.n1_norm.put(w);
        put_opt_pw(w, &self.n1_rowscale_cert);
        self.x_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(AttnHalfProof {
            x2_cast: CastReduceProof::<Bf16>::get(r)?,
            attn_at: get_e(r)?,
            head_ats: get_es(r)?,
            heads: get_vec_pw(r)?,
            wexp_shared: get_opt_pw(r)?,
            kv: get_vec_pw(r)?,
            w_open: get_opt_pw(r)?,
            n1_batch: BatchClaimsProof::get(r)?,
            n1_cast: CastReduceProof::<Fp8>::get(r)?,
            n1_norm: RowscaleReduceProof::get(r)?,
            n1_rowscale_cert: get_opt_pw(r)?,
            x_batch: BatchClaimsProof::get(r)?,
            reveal_bytes: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// MLP half + layer
// ---------------------------------------------------------------------------

impl ProofWire for MlpHalfProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_opt_pw(w, &self.xc_rowscale_cert);
        self.down.put(w);
        put_opt_pw(w, &self.down_open);
        put_opt_pw(w, &self.h_op_join);
        self.h_cast.put(w);
        wire::put_u32(w, self.h_frac);
        wire::put_u32(w, self.h_op_frac);
        wire::put_usize(w, self.h_op_block);
        put_opt_pw(w, &self.h_committed);
        self.swiglu.put(w);
        put_opt_pw(w, &self.silu_join);
        self.lookup.put(w);
        put_opt_pw(w, &self.gate_cast);
        put_opt_pw(w, &self.gate_logup);
        put_opt_pw(w, &self.gate_join);
        put_opt_pw(w, &self.up_join);
        self.gate_mm.put(w);
        put_opt_pw(w, &self.gate_open);
        self.up_mm.put(w);
        put_opt_pw(w, &self.up_open);
        self.normed_batch.put(w);
        put_opt_pw(w, &self.normed_cast);
        wire::put_u32(w, self.normed_frac);
        wire::put_u32(w, self.normed_op_frac);
        put_opt_pw(w, &self.normed_wide_join);
        // ISSUE #123 (wire v35): the committed B3 arm's one exhibited element.
        wire::put_u8(w, self.normed_exhibit.is_some() as u8);
        if let Some((i, sign, mag)) = self.normed_exhibit {
            wire::put_u32(w, i);
            wire::put_bool(w, sign);
            wire::put_u64(w, mag);
        }
        self.norm.put(w);
        put_opt_pw(w, &self.xc_join);
        self.cast.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(MlpHalfProof {
            xc_rowscale_cert: get_opt_pw(r)?,
            down: MatmulReduceProof::get_w(r)?,
            down_open: get_opt_pw(r)?,
            h_op_join: get_opt_pw(r)?,
            h_cast: CastReduceProof::<Fp8>::get(r)?,
            h_frac: r.u32()?,
            h_op_frac: r.u32()?,
            h_op_block: r.usize()?,
            h_committed: get_opt_pw(r)?,
            swiglu: HadamardReduceProof::get(r)?,
            silu_join: get_opt_pw(r)?,
            lookup: LookupReduceProof::get(r)?,
            gate_cast: get_opt_pw(r)?,
            gate_logup: get_opt_pw(r)?,
            gate_join: get_opt_pw(r)?,
            up_join: get_opt_pw(r)?,
            gate_mm: MatmulReduceProof::get_w(r)?,
            gate_open: get_opt_pw(r)?,
            up_mm: MatmulReduceProof::get_w(r)?,
            up_open: get_opt_pw(r)?,
            normed_batch: BatchClaimsProof::get(r)?,
            normed_cast: get_opt_pw(r)?,
            normed_frac: r.u32()?,
            normed_op_frac: r.u32()?,
            normed_wide_join: get_opt_pw(r)?,
            normed_exhibit: r.opt(|r| Ok((r.u32()?, r.bool()?, r.u64()?)))?,
            norm: RowscaleReduceProof::get(r)?,
            xc_join: get_opt_pw(r)?,
            cast: CastReduceProof::<Bf16>::get(r)?,
            reveal_bytes: 0,
        })
    }
}

impl ProofWire for LayerMlpProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.x3_cast.put(w);
        put_e(w, self.m_at);
        self.out_cast.put(w);
        wire::put_u32(w, self.out_frac);
        self.mlp.put(w);
        self.x2_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerMlpProof {
            x3_cast: CastReduceProof::<Bf16>::get(r)?,
            m_at: get_e(r)?,
            out_cast: CastReduceProof::<Bf16>::get(r)?,
            out_frac: r.u32()?,
            mlp: MlpHalfProof::get(r)?,
            x2_batch: BatchClaimsProof::get(r)?,
            reveal_bytes: 0,
        })
    }
}

impl ProofWire for LayerProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.mlp.put(w);
        self.attn.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerProof { mlp: LayerMlpProof::get(r)?, attn: AttnHalfProof::get(r)? })
    }
}

// ---------------------------------------------------------------------------
// head + root
// ---------------------------------------------------------------------------

impl ProofWire for crate::embed_scatter::EmbedGatherProof {
    /// **THE ARM TAG IS A PARSE GUIDE, NOT A POLICY INPUT** — the same contract
    /// as [`lookup_arm_tag`]'s. `0` = public prompt, `1` = private; anything else
    /// is [`WireError::BadTag`]. Which arm is ADMISSIBLE is decided by
    /// `SoundInferenceStatement::token_ids`, and
    /// `resident::model::sound::verify_model_sound_views` refuses a proof whose tag
    /// disagrees with the statement before either arm runs.
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            Self::Public { bt, w_open } => {
                wire::put_u8(w, 0);
                bt.put(w);
                w_open.put(w);
            }
            Self::Private(m, suffix) => {
                wire::put_u8(w, 1);
                // NO COUNT PREFIX: `MEMBERSHIP_FOLDS` is a property of the
                // PROTOCOL, not of the proof. A prover that could write the
                // number of instances could write `1` and ship the `2^-95.5`
                // argument a v19 verifier used to accept — the exact
                // `verifier-has-no-input-channel` shape, and the reason this
                // bump is `Break::Soundness`.
                for f in &m.folds {
                    f.put(w);
                }
                // WIRE v30: the suffix tie, AFTER the folds so the membership
                // bytes are the v29 bytes. Its presence tag is a parse guide
                // like the arm tag above — which presence is ADMISSIBLE is the
                // statement's (`prompt_len < 2^n_s_vars`), screened in
                // `verify_model_sound_views` in both directions.
                put_opt_pw(w, suffix);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        match r.u8()? {
            0 => Ok(Self::Public {
                bt: crate::resident::reduce::MatmulBtReduceProof::get(r)?,
                w_open: LigeroProofExt::get(r)?,
            }),
            1 => {
                let mut folds = Vec::with_capacity(crate::embed_scatter::MEMBERSHIP_FOLDS);
                for _ in 0..crate::embed_scatter::MEMBERSHIP_FOLDS {
                    folds.push(crate::embed_scatter::EmbedMembershipFold::get(r)?);
                }
                let m = crate::embed_scatter::EmbedMembershipProof {
                    folds: folds.try_into().map_err(|_| WireError::BadTag)?,
                };
                Ok(Self::Private(m, get_opt_pw(r)?))
            }
            _ => Err(WireError::BadTag),
        }
    }
}

impl ProofWire for crate::embed_scatter::SuffixTieProof {
    /// Field order is the struct's, which is also the Fiat–Shamir order the two
    /// sides run it in: `sum`, the `x0` side and its opening, the `E` side and
    /// its opening. Every part already had a codec.
    fn put(&self, w: &mut Vec<u8>) {
        put_e(w, self.sum);
        self.x0_side.put(w);
        put_e(w, self.x0_at);
        self.x0_open.put(w);
        self.e_side.put(w);
        put_e(w, self.e_at);
        self.e_open.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::embed_scatter::SuffixTieProof {
            sum: get_e(r)?,
            x0_side: SumcheckExtProof::get(r)?,
            x0_at: get_e(r)?,
            x0_open: LigeroProofExt::get(r)?,
            e_side: SumcheckExtProof::get(r)?,
            e_at: get_e(r)?,
            e_open: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::embed_scatter::EmbedMembershipFold {
    fn put(&self, w: &mut Vec<u8>) {
        self.ftree.put(w);
        self.x0_fold.put(w);
        self.e_fold.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::embed_scatter::EmbedMembershipFold {
            ftree: crate::logup_ftree_verify::FTreeVirtualProof::get(r)?,
            x0_fold: LigeroProofExt::get(r)?,
            e_fold: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::committed_logit_row::CommittedLogitRowProof {
    /// **THE COMMITTED LOGIT ROWS, ON THE WIRE** — `wire::VERSION` 28,
    /// `ZKML_COMMITTED_LOGIT_ROW`. Field order is the struct's and every part
    /// already had a codec: one Merkle root, the `R` declared maxima, two
    /// evaluation scalars, `SHARED_ALPHA_INSTANCES` witness sides with NO COUNT
    /// PREFIX (`get_instances`' rule — the instance count is a property of the
    /// protocol), the shared table half, the batch and the one opening.
    ///
    /// Nothing decoded here is validated against a shape, on
    /// [`crate::committed_cast_lean::LeanCastProof`]'s grounds: the verifier
    /// checks `max.len()` against `R` and every side's layer count against the
    /// derived arity itself, and a decoder knows neither.
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_arr32(w, &self.root);
        put_bs(w, &self.max);
        put_e(w, self.rho_at);
        put_e(w, self.xi_at);
        for s in &self.sides {
            s.put(w);
        }
        self.shared.put(w);
        put_batch_unit(w, &self.batch, TailUnit::Clear("logit_row_batch"));
        self.open.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::committed_logit_row::CommittedLogitRowProof {
            root: r.arr32()?,
            max: get_bs(r)?,
            rho_at: get_e(r)?,
            xi_at: get_e(r)?,
            sides: get_instances::<crate::logup_ftree_verify::FTreeSideProof>(r)?,
            shared: crate::logup_ftree_verify::FTreeSharedTableProof::get(r)?,
            batch: get_batch_unit(r, TailUnit::Clear("logit_row_batch"))?,
            open: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for SoundHeadProof {
    fn put(&self, w: &mut Vec<u8>) {
        // THE REVEALED LOGITS ROW. Written LAST inside the head so that every
        // offset the size accounting hand-sums from the FRONT of `head`
        // (`first_node_table_offset`) keeps its meaning.
        put_opt_pw(w, &self.rowscale_cert);
        put_opt_pw(w, &self.x_final_batch);
        if let Some(m) = self.mu_t {
            put_e(w, m);
        }
        self.unembed.put(w);
        put_e(w, self.normed_final);
        if self.mu_t.is_none() {
            put_e(w, self.w_final);
        }
        self.w_open.put(w);
        self.norm.put(w);
        put_e(w, self.u_final);
        put_e(w, self.x_final_final);
        // WIRE v18: `final_rf[out.pos]` on the committed row-scale arm. An
        // `Option` tag, so a v17-shaped (flag-off) proof grows by exactly ONE
        // byte here — see the v18 paragraph in `zkml_verifier::wire`.
        wire::put_opt(w, &self.rowscale_out, |w, v| put_bs(w, v));
        // WIRE v27: the batched tie — one sum-check and its terminal logits
        // evaluation, whatever R is. Before the rows, which stay LAST.
        self.tie.put(w);
        put_e(w, self.logits_final);
        put_bs(w, &self.logit_rows);
        // WIRE v28: the COMMITTED rows. **Presence is keyed on the rows being
        // EMPTY, not on an `Option` tag**, so an OPEN-profile proof is byte-for-
        // byte the v27 one — the strongest statement available, and the one
        // `zkml_verifier::wire`'s v28 paragraph makes. It is unambiguous: the
        // plaintext arm writes `R·2^n_vocab_vars >= 2` elements here and the
        // committed arm writes none, and the verifier's arm screen refuses the
        // pair (rows AND commitment, or neither) on its own flag regardless of
        // what the bytes suggested.
        if self.logit_rows.is_empty() {
            put_opt_pw(w, &self.logit_rows_c);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let rowscale_cert = get_opt_pw(r)?;
        let x_final_batch = get_opt_pw(r)?;
        // Masked unembed (E-17): mu_t, rounds, normed_final; no w_final.
        let mu_t = if masked_weights() { Some(get_e(r)?) } else { None };
        let unembed = SumcheckExtProof::get(r)?;
        let normed_final = get_e(r)?;
        let w_final = if mu_t.is_some() { <E as ark_ff::Zero>::zero() } else { get_e(r)? };
        let mut p = SoundHeadProof {
            rowscale_cert,
            x_final_batch,
            mu_t,
            unembed,
            normed_final,
            w_final,
            w_open: LigeroProofExt::get(r)?,
            norm: SumcheckExtProof::get(r)?,
            u_final: get_e(r)?,
            x_final_final: get_e(r)?,
            rowscale_out: r.opt(get_bs)?,
            tie: SumcheckExtProof::get(r)?,
            logits_final: get_e(r)?,
            logit_rows: get_bs(r)?,
            logit_rows_c: None,
        };
        // …and the v28 section, present exactly when the rows are not. See
        // [`Self::put`].
        if p.logit_rows.is_empty() {
            p.logit_rows_c = get_opt_pw(r)?;
        }
        Ok(p)
    }
}

/// **WIRE v18 — the committed row-scale section**, written as ONE unit by all
/// three writers (the `ProofWire` impl, the streaming writer and the streaming
/// reader's twin below) so the three cannot drift.
///
/// `Option` tag + `Vec` length prefix, so a FLAG-OFF proof is **not** byte-identical
/// to v17: it is exactly `1 + 8 + 1 + 1 = 11` bytes longer (root tag, fracs
/// length, batch tag, opening tag) and v17's bytes are otherwise untouched. The
/// TRANSCRIPT is byte-identical — nothing here is absorbed off the wire, the root
/// is absorbed at the sites where the vector used to be — so the six
/// `fs_transcript_fingerprint_golden*` do NOT move, and one that moved would be
/// the defect.
///
/// **v21 appends the RANGE ARGUMENT** — one more `Option`, so flag-off is one
/// further byte (its `None` tag) and nothing else moves. The transcript is again
/// untouched flag-off, for the same reason.
type RowScaleSection = (
    Option<[u8; 32]>,
    Vec<u32>,
    Option<crate::logup_ftree_verify::FTreeVirtualProof>,
    Option<BatchClaimsProof>,
    Option<LigeroProofExt>,
);

fn put_rowscale_commitment(w: &mut Vec<u8>, p: &ModelSoundProof) {
    wire::put_opt(w, &p.rowscale_root, |w, r| wire::put_arr32(w, r));
    wire::put_vec(w, &p.rowscale_fracs, |w, &v| wire::put_u32(w, v));
    put_opt_pw(w, &p.rowscale_range);
    wire::put_opt(w, &p.rowscale_batch, |w, b| put_batch_unit(w, b, TailUnit::Clear("rowscale_batch")));
    put_opt_pw(w, &p.rowscale_open);
}

fn get_rowscale_commitment(r: &mut Reader<'_>) -> Result<RowScaleSection, WireError> {
    Ok((
        r.opt(|r| r.arr32())?,
        r.vec(|r| r.u32())?,
        get_opt_pw(r)?,
        r.opt(|r| get_batch_unit(r, TailUnit::Clear("rowscale_batch")))?,
        get_opt_pw(r)?,
    ))
}

impl ProofWire for ModelSoundProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.head.put(w);
        put_vec_pw(w, &self.layers);
        // §2.7's relocation, written AFTER `layers` on purpose: everything a gate
        // hand-sums an offset into (`first_node_table_offset`) lives at the FRONT
        // of `head`, and §9.7 already paid for one layout change there. Plain
        // `put_bs`, not the packed reveal encoding, so this stays a pure MOVE:
        // the statement encoded them at 8 B/element with an 8-byte length prefix
        // (`sound_inference::put_fev`) and so does this.
        put_bs(w, &self.final_rf);
        wire::put_len(w, self.attn_r.len());
        for v in &self.attn_r {
            put_bs(w, v);
        }
        wire::put_len(w, self.mlp_rf.len());
        for v in &self.mlp_rf {
            put_bs(w, v);
        }
        put_rowscale_commitment(w, self);
        self.x0_open.put(w);
        self.x0_claim.put(w);
        self.embed_gather.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(ModelSoundProof {
            head: SoundHeadProof::get(r)?,
            layers: get_vec_pw(r)?,
            final_rf: get_bs(r)?,
            attn_r: r.vec(get_bs)?,
            mlp_rf: r.vec(get_bs)?,
            rowscale_root: r.opt(|r| r.arr32())?,
            rowscale_fracs: r.vec(|r| r.u32())?,
            rowscale_range: get_opt_pw(r)?,
            rowscale_batch: r.opt(|r| get_batch_unit(r, TailUnit::Clear("rowscale_batch")))?,
            rowscale_open: get_opt_pw(r)?,
            x0_open: LigeroProofExt::get(r)?,
            x0_claim: EvalClaim::<E>::get(r)?,
            embed_gather: crate::embed_scatter::EmbedGatherProof::get(r)?,
        })
    }
}

// ---------------------------------------------------------------------------
// top level
// ---------------------------------------------------------------------------

/// **THE REAL PROOF SIZE.** Serialize a sound-inference proof to bytes.
///
/// `buf.len()` is the number `archive:verifier-boundary` §8 says has never existed in
/// this repository: every published figure was a structural count, and the two
/// conventions in use (12 B/elem for inference, 18 B/elem for training) disagree
/// by 1.5x on the cast terms. This produces bytes.
pub fn proof_to_bytes(p: &ModelSoundProof) -> Vec<u8> {
    let mut w = Vec::new();
    p.put(&mut w);
    w
}

/// **The same bytes as [`proof_to_bytes`], one top-level part at a time**, into a
/// buffer that is REUSED between parts instead of a `Vec` that grows to the whole
/// proof.
///
/// # Why this exists
///
/// At the reference shape the proof is tens of gigabytes — **38.15 GB MEASURED
/// at L=10 seq 4096**, real Llama-3.2-1B checkpoint, `ZKML_CKPT=1`,
/// `ZKML_REQUANT_HEAD_DOMAIN` unset — the `U` domain, i.e. what unset meant before
/// 2026-09-17 (`i2-L10s4096-ckpt.log`, off-repo,
/// `zkp 38148258106 B`) — and it is already resident once, as the struct. Every
/// caller that wanted its SIZE materialised a second full copy: `census` for its
/// `total` row, the resident bench for its `[BATCH]` table and its own
/// `proof.wire` census row, and [`write_proof_file`] for the bytes it was about
/// to hand to `fs::write`. That doubling lands on `VmHWM`, and L=16 seq 4096
/// misses a 175.09 GiB cap by roughly 0.3 GiB.
///
/// (unsourced: the next sentence is the POST-MORTEM of a number, not a claim
/// of one — the whole point is that it has no source.)
/// (An earlier revision of this comment said "42.17 GB measured at L=15 seq
/// 4096". **No such run exists** — nothing at L=15 or L=16 has ever been proven
/// at seq 4096, the deepest real-1B seq-4096 run on record is the L=10 above,
/// and 42.17 GB sits between that ladder's L=11 and L=12. The figure was quoted
/// onward as if measured; `archive:forward-only` §3.2 is now the canonical accounting
/// and the per-layer law lives there.)
///
/// The peak transient here is the LARGEST SINGLE PART — one `LayerProof`, which
/// that ladder's L=8→L=10 slope puts at **3.82 GB = 3.56 GiB** at seq 4096 —
/// because `buf.clear()` keeps the capacity but not the length. So the walk
/// costs `O(largest layer)` where the `Vec` cost `O(whole proof)`.
///
/// # It mirrors `ModelSoundProof::put`, and a gate pins that
///
/// This is the one place in the tree that restates the top-level field order, and
/// restating a layout is the defect class this file's own census doc warns about
/// ("some `put` writes bytes `census` does not walk"). The mirror is exact rather
/// than trusted: `the_streaming_walk_is_byte_identical_to_proof_to_bytes`
/// concatenates the parts and compares against `proof_to_bytes`, so adding a
/// field to `put` without adding it here fails immediately, and REORDERING two
/// fields fails too. Only the top level is mirrored; everything nested is the
/// codec's own `put`.
pub fn for_each_proof_part(p: &ModelSoundProof, sink: &mut dyn FnMut(&[u8])) {
    for_each_proof_part_spilled(p, None, sink)
        .expect("a resident `layers` reads no file, so the walk cannot fail");
}

/// [`for_each_proof_part`] with the layer bodies taken from a [`LayerSpill`]
/// instead of `p.layers`.
///
/// The spill holds the SAME BYTES `l.put(..)` would have produced — that is what
/// [`LayerSpill::push`] writes — so the parts this emits are the parts
/// `for_each_proof_part` would emit for the same proof, and the gate
/// `a_spilled_file_is_byte_identical_to_a_resident_one` pins that end to end.
/// The layers are COPIED, never decoded: this is a file-to-buffer read, not a
/// round trip through `LayerProof`.
///
/// `layers: None` is exactly `for_each_proof_part`.
pub fn for_each_proof_part_spilled(
    p: &ModelSoundProof,
    layers: Option<&LayerSpill>,
    sink: &mut dyn FnMut(&[u8]),
) -> io::Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    // Hand the part over and reset the LENGTH, keeping the CAPACITY — that is
    // what bounds the peak at the widest single part rather than the sum.
    let mut emit = |buf: &mut Vec<u8>| {
        sink(buf);
        buf.clear();
    };
    // EXACTLY `ModelSoundProof::put`'s order. `put_vec_pw` is inlined as its
    // length prefix followed by its elements so each layer is its own part —
    // which is the whole point, since the layers are the `O(L)` population.
    p.head.put(&mut buf);
    emit(&mut buf);
    match layers {
        None => {
            wire::put_len(&mut buf, p.layers.len());
            emit(&mut buf);
            for l in &p.layers {
                l.put(&mut buf);
                emit(&mut buf);
            }
        }
        Some(s) => {
            wire::put_len(&mut buf, s.len());
            emit(&mut buf);
            for i in 0..s.len() {
                s.raw_into(i, &mut buf)?;
                emit(&mut buf);
            }
        }
    }
    put_bs(&mut buf, &p.final_rf);
    emit(&mut buf);
    wire::put_len(&mut buf, p.attn_r.len());
    emit(&mut buf);
    for v in &p.attn_r {
        put_bs(&mut buf, v);
        emit(&mut buf);
    }
    wire::put_len(&mut buf, p.mlp_rf.len());
    emit(&mut buf);
    for v in &p.mlp_rf {
        put_bs(&mut buf, v);
        emit(&mut buf);
    }
    put_rowscale_commitment(&mut buf, p);
    emit(&mut buf);
    p.x0_open.put(&mut buf);
    emit(&mut buf);
    p.x0_claim.put(&mut buf);
    emit(&mut buf);
    p.embed_gather.put(&mut buf);
    emit(&mut buf);
    Ok(())
}

/// `proof_to_bytes(p).len()` without the `proof_to_bytes(p)`.
///
/// The number is identical by construction — see [`for_each_proof_part`] — and
/// the memory is `O(largest layer)` instead of `O(whole proof)`.
pub fn proof_len(p: &ModelSoundProof) -> usize {
    let mut n = 0usize;
    for_each_proof_part(p, &mut |b| n += b.len());
    n
}

/// [`proof_len`] for a proof whose layers are spilled — and it reads no layer
/// bytes at all, because [`LayerSpill`] recorded each encoded length as it wrote
/// it.
pub fn proof_len_spilled(p: &ModelSoundProof, layers: Option<&LayerSpill>) -> usize {
    let Some(s) = layers else { return proof_len(p) };
    assert!(p.layers.is_empty(), "a spilled proof must not also retain its layers");
    // The walk over the EMPTY `layers` already contributes the layer-count
    // prefix, and `wire::put_len` is a fixed eight bytes whatever the count, so
    // the only thing missing is the layer bodies — whose encoded lengths the
    // spill recorded as it wrote them. Nothing re-reads the file.
    let mut n = usize::try_from(s.total_bytes()).expect("a spill that fits the disk fits a usize");
    for_each_proof_part(p, &mut |b| n += b.len());
    n
}

/// Parse bytes produced by [`proof_to_bytes`]. Total: never panics.
pub fn proof_from_bytes(buf: &[u8]) -> Result<ModelSoundProof, WireError> {
    let mut r = Reader::new(buf);
    let p = ModelSoundProof::get(&mut r)?;
    r.finish()?;
    Ok(p)
}

/// Statement + proof in one framed buffer (`zkml_verifier::wire::frame`).
pub fn to_file_bytes(stmt: &SoundInferenceStatement, proof: &ModelSoundProof) -> Vec<u8> {
    wire::frame(&stmt.to_bytes(), &proof_to_bytes(proof))
}

/// Inverse of [`to_file_bytes`].
pub fn from_file_bytes(
    buf: &[u8],
) -> Result<(SoundInferenceStatement, ModelSoundProof), WireError> {
    let (s, p) = wire::unframe(buf)?;
    Ok((SoundInferenceStatement::from_bytes(&s)?, proof_from_bytes(&p)?))
}

/// Write a `(statement, proof)` pair to a file. Returns the byte count.
/// **Streams**, part by part, rather than building the whole file in memory.
///
/// `to_file_bytes` is still the definition of the format; this writes exactly the
/// bytes it would produce (`streamed_file_is_byte_identical_to_to_file_bytes`)
/// without ever holding them. At the reference shape that is tens of gigabytes
/// of `VmHWM` the prover no longer pays on top of the proof struct it already
/// holds — see [`for_each_proof_part`].
///
/// ponytail: two serialization passes, because `frame` needs the proof's LENGTH
/// in the header before its bytes. If the CPU ever matters (it is seconds against
/// a prove measured in hundreds), write a placeholder length and `seek` back.
pub fn write_proof_file(
    path: impl AsRef<Path>,
    stmt: &SoundInferenceStatement,
    proof: &ModelSoundProof,
) -> io::Result<usize> {
    write_proof_file_spilled(path, stmt, proof, None)
}

/// [`write_proof_file`] for a proof whose layers are in a [`LayerSpill`] rather
/// than in `proof.layers`.
///
/// The output is the same file — `a_spilled_file_is_byte_identical_to_a_resident_one`
/// proves the same run written both ways gives the same bytes — so nothing
/// downstream of the `.zkp` can tell which way the prover held its layers.
pub fn write_proof_file_spilled(
    path: impl AsRef<Path>,
    stmt: &SoundInferenceStatement,
    proof: &ModelSoundProof,
    layers: Option<&LayerSpill>,
) -> io::Result<usize> {
    use std::io::Write;

    let stmt_bytes = stmt.to_bytes();
    let plen = proof_len_spilled(proof, layers);

    // The frame header, byte for byte as `wire::frame` writes it: magic,
    // version, the statement as a length-prefixed blob, then the proof's length
    // prefix. Only the proof's PAYLOAD is streamed; everything above it is small.
    let mut header = Vec::with_capacity(stmt_bytes.len() + 32);
    header.extend_from_slice(wire::MAGIC);
    wire::put_u32(&mut header, wire::VERSION);
    wire::put_bytes(&mut header, &stmt_bytes);
    wire::put_len(&mut header, plen);

    let mut w = io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
    w.write_all(&header)?;
    // The sink cannot return, so the first error is captured and re-raised after
    // the walk. Later parts are still serialized into the reused buffer, which is
    // bounded work on an already-failing path — not worth threading a `?` through
    // a `FnMut` for.
    let mut first_err: Option<io::Error> = None;
    for_each_proof_part_spilled(proof, layers, &mut |b| {
        if first_err.is_none() {
            if let Err(e) = w.write_all(b) {
                first_err = Some(e);
            }
        }
    })?;
    if let Some(e) = first_err {
        return Err(e);
    }
    w.flush()?;
    Ok(header.len() + plen)
}

/// Read a `(statement, proof)` pair from a file.
///
/// Malformed content is an `io::Error` with `InvalidData`, never a panic — the
/// caller here is a CLI reading whatever it is pointed at.
///
/// **The auditor should not call this.** `std::fs::read` materialises the WHOLE
/// file and then `proof_from_bytes` builds the decoded structs on top of it, so
/// the raw bytes and the structs are resident at the same time — 3.65x the `.zkp`
/// in peak RSS (`logs/streamvfy-0828/verify-peak-rss.log`), and the `.zkp` is tens
/// of gigabytes at the reference shape. [`open_proof_file`] is the streaming
/// reader; this one stays because the tamper gates compare the two, and because a
/// caller holding a small proof has no reason to open a cursor.
pub fn read_proof_file(
    path: impl AsRef<Path>,
) -> io::Result<(SoundInferenceStatement, ModelSoundProof)> {
    let bytes = std::fs::read(path)?;
    from_file_bytes(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

// ---------------------------------------------------------------------------
// THE WRITE PATH, STREAMED — layer proofs that never accumulate
// ---------------------------------------------------------------------------

/// **Layer proofs written out as they are produced, so the prover's peak is one
/// layer instead of `L`.**
///
/// # What this is for
///
/// The reverse chain in `resident::model::sound` pushed every `LayerProof` into a
/// `Vec` that lived until the whole proof was serialized, and issue #29 measured
/// what that costs: peak RSS is reached inside `PROVE`, 98-99% of the way
/// through it, and the floor rises with depth on a **zero intercept**, which is
/// an accumulation and not a transient.
///
/// Measured in an earlier run (unsourced: the original memory log is outside this release).
/// At L=3 seq 512 on a laptop, `proof.wire` used 0.308 GiB/layer against
/// `capture.view` 0.051 GiB/layer — the proof is 6x the views it sits beside,
/// and the ratio grows with sequence length because the packed reveal families
/// are the ones that scale in `S`. `ARCHITECTURE.md:305` carries the
/// consequence at the reference shape: L=14 OOMs against the box's 175.1 GiB
/// cgroup cap and L=16 needs about 197 GiB, so the real 16-layer model cannot be
/// proven at seq 4096 at all.
///
/// (unsourced: issue #36 quotes 6.197 GiB/layer for the two populations
/// together at seq 4096, and that figure is issue #29's FIT against the box
/// ladder, not a reading off any log in this tree — no seq-4096 run deeper than
/// L=11 exists to take it from. It is repeated here only to say where the
/// project's estimate came from. What THIS type does is measured by the
/// before/after in the pull request that added it, at the depth a laptop
/// reaches, and the L=16 consequence stays `[D]` until a box run confirms it.)
///
/// # The box run has now happened, and it did not confirm it
///
/// `logs/L16/L16_spill.log` is the complete 16-layer model at seq 4096, spilled,
/// `VERIFIED=true`. It measures `prove.layer_spill` at 981.531 s — 56.6 % of
/// prove-only, 61.35 s per layer, and 4.17x the +32.4 % allowance issue #36 fit
/// at the L=6 seq-512 rung. `Self::push` below is single-threaded on both of its
/// steps and moves 48.317 GiB at 50.4 MiB/s; the verify side pays again in
/// `Self::layer`, which is unkeyed. `docs/analysis/l16-profile.md` has the
/// decomposition, and reports that once this leaf is removed the rest of the
/// prover matches the L=11 rung's s/layer to 3.7 %.
///
/// Nothing reads a previously proved layer back — the chain carries only `claim`
/// and the transcript from one iteration to the next — so the layer can leave
/// RAM the moment it exists.
///
/// # What stays resident
///
/// [`Self::buf`], one layer's WIRE bytes, kept for its capacity so the encode
/// does not re-allocate a gigabyte per layer. So this is a one-layer retention
/// window, in the smaller of the two representations: the wire form is the
/// packed one (`logs/issue29/` measures the resident struct at 1.59x it at
/// S=1024).
///
/// # Why a file and not a bounded in-RAM window
///
/// Because there is nowhere else for an evicted layer to go. Every layer must
/// reach the `.zkp`, so a "window" is this plus a cache, and the cache has no
/// reader: the only consumer of a layer after it is produced is the verify at
/// the end, which walks all of them once, in one direction.
///
/// # What it is NOT
///
/// Not the `.zkp`. The frame header needs the STATEMENT, which the prover does
/// not build, so this holds the layer bodies alone and
/// [`write_proof_file_spilled`] splices them under the header the caller's
/// statement produces — copying bytes, never re-encoding them.
///
/// Not a protocol change either. A `LayerProof` is finished when it is pushed
/// here; encoding it absorbs nothing, so no Fiat-Shamir byte can move.
pub struct LayerSpill {
    path: PathBuf,
    f: std::fs::File,
    /// `(absolute offset, encoded length)` per layer, in WIRE order.
    parts: Vec<(u64, usize)>,
    end: u64,
    /// The reused encode buffer — see the type docs: this IS the retention
    /// window, and it is exactly one layer wide.
    buf: Vec<u8>,
    /// `LayerProof::reveal_bytes()` summed AS THE LAYERS WENT PAST.
    ///
    /// It has to be taken here and cannot be recovered later: `reveal_bytes` is a
    /// prover-declared accounting counter that deliberately does NOT travel on
    /// the wire (see this file's header), so a layer decoded back off the spill
    /// reports zero. Summing the decoded layers is how the first version of this
    /// printed `reveal=0.00 MiB` in a real run.
    reveal_bytes: usize,
    /// The exponent probe of each layer, in WIRE order, taken AS IT WENT PAST.
    ///
    /// Same trick as [`StreamedProof::probes`], on the other side of the file and
    /// for the same reason. [`crate::resident::model::sound::LayerSource::probe`]
    /// falls back to fetching and decoding a whole layer when its `probes` slice
    /// is empty, so the in-process verify at the end of a spilled prove decoded
    /// every layer TWICE — once for its body, once for a hundred bytes of
    /// exponent metadata. The box log behind `docs/analysis/verify-leaves.md`
    /// records `vfy.spill_decode` at 32 calls for 16 layers, which is exactly
    /// that: `2·L`, one per fetch site.
    ///
    /// Free to take here, and only here. [`Self::push`] is already holding the
    /// finished `LayerProof`; a hundred bytes against a layer of hundreds of
    /// megabytes retains nothing (`buf` is still the retention window), and the
    /// caller drops the layer on return, so after that the only way back to these
    /// fields is a decode.
    ///
    /// Not a semantic, an optimisation. `LayerSource::probe`'s two arms return
    /// the same value by construction — both call
    /// [`crate::resident::model::sound::layer_exp_probe`], which is the only reader
    /// of those fields anywhere — and `src/proof_wire.rs`'s streamed-verify test
    /// asserts the same verdict with the probes supplied and withheld.
    probes: Vec<LayerExpProbe>,
}

impl LayerSpill {
    /// Create a spill beside `path`, under a name unique to this process and call.
    ///
    /// The file is `<stem>.<pid>.<nanos>.<n>.spill`, opened with `create_new`, so
    /// it never truncates or shares another run's file; a name that exists is
    /// retried, then refused by name. [`Self::path`] returns the real path.
    pub fn create(path: impl Into<PathBuf>) -> io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let base = path.into();
        let stem = base.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let mut last = None;
        let mut found = None;
        for _ in 0..16 {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path =
                base.with_file_name(format!("{stem}.{}.{nanos}.{n}.spill", std::process::id()));
            match std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Ok(f) => {
                    found = Some((path, f));
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(path),
                Err(e) => return Err(e),
            }
        }
        let Some((path, f)) = found else {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("REFUSED: no unique spill name free after 16 tries, last {last:?}"),
            ));
        };
        Ok(LayerSpill {
            path,
            f,
            parts: Vec::new(),
            end: 0,
            buf: Vec::new(),
            reveal_bytes: 0,
            probes: Vec::new(),
        })
    }

    /// Encode one layer and append it. The caller drops the `LayerProof` after
    /// this returns; that is the whole point.
    ///
    /// The two halves are timed separately (`prove.layer_spill.encode` and
    /// `prove.layer_spill.write`), because `docs/analysis/l16-profile.md` §10
    /// asked for the split: the leaf's aggregate 50.4 MiB/s is the two of them
    /// together and does not say which one to attack.
    pub fn push(&mut self, l: &LayerProof) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        crate::profile::timed("prove.layer_spill.encode", || {
            self.buf.clear();
            l.put(&mut self.buf);
        });
        crate::profile::timed("prove.layer_spill.write", || {
            self.f.write_all_at(&self.buf, self.end)
        })?;
        self.parts.push((self.end, self.buf.len()));
        self.end += self.buf.len() as u64;
        self.reveal_bytes += l.reveal_bytes();
        // See the field docs: this is the second of the two things that can only
        // be taken while the layer is in hand. Not timed — it is a handful of
        // reductions over a cast reveal next to an encode of the whole layer.
        self.probes.push(layer_exp_probe(l));
        Ok(())
    }

    /// Layers spilled so far.
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Encoded bytes of all layers — what they will occupy in the `.zkp`.
    pub fn total_bytes(&self) -> u64 {
        self.end
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `ModelSoundProof::reveal_bytes()` for the spilled layers — the published
    /// reveal accumulator, taken on the way in because it cannot be taken on the
    /// way out.
    pub fn reveal_bytes(&self) -> usize {
        self.reveal_bytes
    }

    /// The per-layer exponent probes, in WIRE order — hand these to
    /// [`crate::resident::model::sound::LayerSource::Streamed`] and the exponent
    /// validator touches no layer bytes at all. Withholding them is correct and
    /// costs a whole extra decode pass per layer.
    pub fn probes(&self) -> &[LayerExpProbe] {
        &self.probes
    }

    /// Encoded length of layer `i`, recorded when it was written — no read.
    pub fn raw_len(&self, i: usize) -> Option<usize> {
        self.parts.get(i).map(|&(_, n)| n)
    }

    /// The raw encoded bytes of layer `i`, appended to `out`. Used by the file
    /// writer, which copies rather than decodes.
    pub fn raw_into(&self, i: usize, out: &mut Vec<u8>) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let (off, len) = *self
            .parts
            .get(i)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "spill index out of range"))?;
        let base = out.len();
        out.resize(base + len, 0);
        self.f.read_exact_at(&mut out[base..], off)
    }

    /// Decode layer `i`. `None` on an out-of-range index or an unreadable spill —
    /// the caller is [`crate::resident::model::sound::LayerSource::Streamed`],
    /// which is a total predicate.
    pub fn layer(&self, i: usize) -> Option<LayerProof> {
        let mut b = Vec::new();
        self.raw_into(i, &mut b).ok()?;
        let mut r = Reader::new(&b);
        let l = LayerProof::get(&mut r).ok()?;
        r.finish().ok()?;
        Some(l)
    }
}

impl Drop for LayerSpill {
    /// The spill is scratch. Leaving tens of gigabytes behind on a box whose
    /// disk is the reason this type exists would be its own incident.
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

// ---------------------------------------------------------------------------
// THE READ PATH, STREAMED — the mirror of `for_each_proof_part`
// ---------------------------------------------------------------------------

/// Bytes the first attempt at a part reads. Every part smaller than this — the
/// head, the length prefixes, the three row-scale families, the `x0` opening —
/// costs exactly one `read`; anything bigger doubles the window until it fits.
const WINDOW_MIN: usize = 1 << 20;

/// A cursor over the PROOF PAYLOAD of a `.zkp`, decoding one top-level part at a
/// time out of a window read from the file.
///
/// # Why a window and not the file
///
/// [`read_proof_file`] does `std::fs::read`, so the raw bytes and the structs
/// decoded from them are resident together and the auditor's peak is the SUM —
/// measured at 3.65x the `.zkp` (`logs/streamvfy-0828/verify-peak-rss.log`). A
/// window bounds the raw half at the LARGEST SINGLE PART — the same bound
/// [`for_each_proof_part`] gives the write path, from the other side.
///
/// # Why growing the window cannot change the verdict
///
/// This is the byte-identity argument, and it rests on one fact about
/// [`zkml_verifier::wire::Reader`]: exactly two of its errors depend on how many
/// bytes REMAIN — `Truncated` (from `Reader::take`) and `BadLength` (from
/// `Reader::read_len`, the OOM guard). Every other variant — `NonCanonical`,
/// `BadTag` — is decided by bytes the decoder has already read, and the decoder
/// only moves forward, so it fails at the same offset with the same variant
/// whatever follows.
///
/// So: those two errors, and only those two, double the window; the rest are
/// final. And a decode that SUCCEEDS inside a window read exactly the bytes it
/// would have read from the whole file (its `read_len`s passed against a SMALLER
/// remaining, so they pass against the true one too). Both directions hold, so
/// the streamed reader accepts exactly the files the buffered one accepts and
/// rejects exactly the ones it rejects — with the same `WireError`.
struct PartCursor {
    f: std::fs::File,
    /// Absolute file offset of the next part not yet decoded.
    pos: u64,
    /// Absolute file offset one past the last proof byte. `Reader::remaining()`
    /// is emulated against THIS, so the OOM guard bounds against the same number
    /// the buffered reader would use.
    end: u64,
    win: Vec<u8>,
    /// Window size to try first: the largest part seen so far plus a quarter.
    /// Layers are near-uniform, so only the first one pays the doubling.
    hint: usize,
    /// What the streaming cost, so the auditor can see it rather than infer it:
    /// successful part decodes, and the seconds spent reading + decoding
    /// (INCLUDING the laddered attempts that came to nothing).
    decodes: usize,
    decode_s: f64,
}

impl PartCursor {
    /// Decode one part at absolute offset `off`, returning it and the bytes it
    /// consumed. Does not move [`Self::pos`].
    fn at<T>(
        &mut self,
        off: u64,
        get: &dyn Fn(&mut Reader<'_>) -> Result<T, WireError>,
    ) -> Result<(T, usize), WireError> {
        if off > self.end {
            return Err(WireError::Truncated);
        }
        let left = usize::try_from(self.end - off).map_err(|_| WireError::BadLength)?;
        let mut want = self.hint.max(WINDOW_MIN).min(left);
        let t0 = std::time::Instant::now();
        loop {
            self.fill(off, want)?;
            let mut r = Reader::new(&self.win);
            match get(&mut r) {
                Ok(v) => {
                    let used = self.win.len() - r.remaining();
                    // MONOTONE. A hint that tracked the LAST part would fall back
                    // to a length prefix's eight bytes and make every layer
                    // re-ladder from `WINDOW_MIN` — which cost more than the
                    // decode it was feeding. The ladder is paid once, by layer 0,
                    // and never again.
                    self.hint = self.hint.max(used + used / 4);
                    self.decodes += 1;
                    self.decode_s += t0.elapsed().as_secs_f64();
                    return Ok((v, used));
                }
                // The two remaining-dependent variants, and only while the window
                // is short of the true end. Once `want == left` the window IS the
                // rest of the proof and the answer is the buffered reader's.
                Err(WireError::Truncated | WireError::BadLength) if want < left => {
                    want = want.saturating_mul(2).min(left);
                }
                Err(e) => {
                    self.decode_s += t0.elapsed().as_secs_f64();
                    return Err(e);
                }
            }
        }
    }

    /// Decode the next part and advance.
    fn part<T>(
        &mut self,
        get: &dyn Fn(&mut Reader<'_>) -> Result<T, WireError>,
    ) -> Result<T, WireError> {
        let (v, used) = self.at(self.pos, get)?;
        self.pos += used as u64;
        Ok(v)
    }

    fn fill(&mut self, off: u64, n: usize) -> Result<(), WireError> {
        use std::io::{Read, Seek, SeekFrom};
        if self.win.capacity() < n {
            // Free the old window BEFORE allocating the new one. At the reference
            // shape both are gigabytes, and holding two is the thing this type
            // exists to avoid.
            self.win = Vec::new();
            self.win = Vec::with_capacity(n);
        }
        self.win.clear();
        self.f.seek(SeekFrom::Start(off)).map_err(|_| WireError::Truncated)?;
        // `read_to_end` over a `take(n)`, not `read_exact` into `vec![0; n]`: the
        // latter MEMSETS gigabytes that are about to be overwritten. The `take`
        // bounds it to exactly `n`, and a short read is a file that shrank.
        (&self.f).take(n as u64).read_to_end(&mut self.win).map_err(|_| WireError::Truncated)?;
        if self.win.len() != n {
            return Err(WireError::Truncated);
        }
        Ok(())
    }
}

/// **A `.zkp` with the layer bodies left on disk.**
///
/// [`Self::proof`] is everything `ModelSoundProof` carries EXCEPT `layers`, which
/// is empty; [`Self::layer`] decodes one layer at a time from the file. That is
/// the whole memory result: the auditor's peak stops being the sum over layers
/// and becomes one layer.
pub struct StreamedProof {
    /// The proof with an EMPTY `layers`. Everything else is decoded and resident
    /// — it is under 2 MiB at the reference shape (three row-scale families, the
    /// head, the `x0` opening and the embedding gather).
    pub proof: ModelSoundProof,
    /// Absolute file offset of each layer, in WIRE order.
    offsets: Vec<u64>,
    /// The exponent probe of each layer, in WIRE order, taken DURING THE SCAN.
    /// About a hundred bytes a layer; see [`LayerExpProbe`] for why it is here and
    /// not re-derived by decoding the layer a second time.
    probes: Vec<LayerExpProbe>,
    cur: std::cell::RefCell<PartCursor>,
}

impl StreamedProof {
    /// Layers on the wire.
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// The per-layer exponent probes, in WIRE order — hand these to
    /// `LayerSource::Streamed` or the verifier decodes every layer an extra time
    /// to rebuild them.
    pub fn probes(&self) -> &[LayerExpProbe] {
        &self.probes
    }

    /// `(part decodes, seconds spent reading and decoding)` so far — the PRICE of
    /// the memory, measured rather than asserted. Each layer is decoded TWICE: once
    /// by this scan (layers carry no length prefix and the row-scale tail is
    /// written after them, so the walk has to parse every layer to reach it) and
    /// once by the reduction loop. The third pass, `validate_exponent_rows`, is
    /// paid for by [`Self::probes`].
    pub fn decode_cost(&self) -> (usize, f64) {
        let c = self.cur.borrow();
        (c.decodes, c.decode_s)
    }

    /// Decode layer `i` (WIRE order) off the file. `None` for an out-of-range
    /// index or a decode failure — the caller is a total predicate and a layer
    /// that will not decode is a refusal, not a panic.
    ///
    /// Re-reads and re-decodes every time. That is deliberate: caching would
    /// re-create the resident population this type exists to remove.
    ///
    /// # A KNOWN CEILING: the bytes are read more than once
    ///
    /// [`read_proof_file`] took ONE snapshot of the file; this re-reads each layer
    /// on every fetch, and the verifier reads each one twice (the scan, then the
    /// reduction). If the file can CHANGE between those two reads, a prover that
    /// controls the storage can show honest cast formats to the scan — whose
    /// [`LayerExpProbe`] is what `validate_exponent_rows` then checks — and
    /// different bytes to the reduction loop. That is a real difference from the
    /// buffered reader and it is not hypothetical on a network mount.
    ///
    /// `ponytail:` documented, not defended. An auditor must verify a LOCAL,
    /// immutable copy — which is what "the auditor holds the artefact" already
    /// means. The upgrade path if that stops being true is a whole-file digest
    /// taken before the walk and re-taken after it, refusing on a change: one
    /// extra sequential read at memory bandwidth, no decode, cheap against the
    /// three decode passes. Not done here because it would be defending a threat
    /// model this program does not otherwise have — the expectation file, the
    /// statement and the `.zkp` all come off the same filesystem.
    pub fn layer(&self, i: usize) -> Option<LayerProof> {
        let off = *self.offsets.get(i)?;
        self.cur.borrow_mut().at(off, &LayerProof::get).ok().map(|(l, _)| l)
    }
}

/// **THE STREAMING READ PATH.** Open a `.zkp`, decode the statement and every
/// part of the proof except the layers, and hand back a cursor for those.
///
/// # It mirrors `ModelSoundProof::get`, and a gate pins that
///
/// Same hazard and same answer as [`for_each_proof_part`] on the write side: this
/// is the second place in the tree that restates the top-level field order, and
/// `the_streamed_reader_is_identical_to_read_proof_file` decodes the same file
/// both ways and compares the RE-ENCODED bytes, so a field added to `get` and not
/// here — or two fields swapped — fails immediately. The companion gate drives
/// every truncation and a corruption sweep through both readers and asserts the
/// same `WireError` from each.
pub fn open_proof_file(
    path: impl AsRef<Path>,
) -> io::Result<(SoundInferenceStatement, StreamedProof)> {
    open_proof_file_bounded(path, None)
}

/// [`open_proof_file`] over the first `end` bytes of the file (`None`: all).
pub fn open_proof_file_bounded(
    path: impl AsRef<Path>,
    end: Option<u64>,
) -> io::Result<(SoundInferenceStatement, StreamedProof)> {
    let bad = |e: WireError| io::Error::new(io::ErrorKind::InvalidData, e);
    let f = std::fs::File::open(path)?;
    let flen = match (f.metadata()?.len(), end) {
        (n, None) => n,
        (n, Some(e)) if e <= n => e,
        (_, Some(_)) => return Err(bad(WireError::Truncated)),
    };

    let mut cur = PartCursor {
        f,
        pos: 0,
        end: flen,
        win: Vec::new(),
        hint: WINDOW_MIN,
        decodes: 0,
        decode_s: 0.0,
    };

    // --- THE WHOLE FRAME FIRST, then the statement, then the proof. That ORDER is
    // --- `from_file_bytes`'s (`unframe` runs to `finish()` before
    // --- `SoundInferenceStatement::from_bytes` is called), and it has to be, or a
    // --- file with both a bad statement and a bad frame tail would report the
    // --- statement's error here and the frame's error there. `unframe`'s reads,
    // --- with `remaining()` computed against the FILE length.
    let want = |need: u64| if flen < need { Err(WireError::Truncated) } else { Ok(()) };
    want(12).map_err(bad)?;
    let (_, _) = cur
        .at(0, &|r| {
            if r.take(8)? != &wire::MAGIC[..] {
                return Err(WireError::BadFraming);
            }
            if r.u32()? != wire::VERSION {
                return Err(WireError::BadFraming);
            }
            Ok(())
        })
        .map_err(bad)?;
    // `r.bytes()` for the statement: `read_len` (8 B) then `take(n)`.
    want(20).map_err(bad)?;
    let (slen, _) = cur.at(12, &|r| r.u64()).map_err(bad)?;
    let slen = usize::try_from(slen).map_err(|_| bad(WireError::BadLength))?;
    if slen as u64 > flen - 20 {
        return Err(bad(WireError::BadLength));
    }
    // …then `r.bytes()` for the proof, at `20 + slen`.
    want(28 + slen as u64).map_err(bad)?;
    let (plen, _) = cur.at(20 + slen as u64, &|r| r.u64()).map_err(bad)?;
    let plen = usize::try_from(plen).map_err(|_| bad(WireError::BadLength))?;
    if plen as u64 > flen - (28 + slen as u64) {
        return Err(bad(WireError::BadLength));
    }
    // `unframe` ends in `r.finish()`.
    if 28 + slen as u64 + plen as u64 != flen {
        return Err(bad(WireError::TrailingBytes));
    }

    let (stmt_bytes, _) = cur.at(20, &|r| r.take(slen).map(|b| b.to_vec())).map_err(bad)?;
    let stmt = SoundInferenceStatement::from_bytes(&stmt_bytes).map_err(bad)?;
    drop(stmt_bytes);
    cur.pos = 28 + slen as u64;

    // --- EXACTLY `ModelSoundProof::get`'s field order. `get_vec_pw` is inlined as
    // --- its length prefix followed by its elements, so each layer is its own
    // --- part — which is the whole point.
    let head = cur.part(&SoundHeadProof::get).map_err(bad)?;
    let n_layers = cur.part(&|r| r.read_len()).map_err(bad)?;
    // Seed the window from the shape instead of laddering to it. The layers ARE
    // the proof — everything else in it is small — and they are near-uniform, so
    // `plen / L` is within a few percent of one layer and the doubling (worth
    // about one extra layer decode, on the FIRST layer) is skipped. A wrong guess
    // is still only slow, never wrong.
    if n_layers > 0 {
        let each = plen / n_layers;
        cur.hint = cur.hint.max(each + each / 8);
    }
    let mut offsets = Vec::with_capacity(n_layers);
    let mut probes = Vec::with_capacity(n_layers);
    let mut unprobed = false;
    for _ in 0..n_layers {
        offsets.push(cur.pos);
        // Decoded, PROBED, and dropped. The walk has to parse a layer to learn
        // where the next one starts — layers carry no length prefix — so this pass
        // is unavoidable; taking `LayerExpProbe` here is what makes it pay for
        // `validate_exponent_rows` as well, and drops the auditor from three decode
        // passes per layer to two. The probe is ~100 bytes; the layer is not kept.
        let layer = cur.part(&LayerProof::get).map_err(bad)?;
        // No probe of an implausible block (scale.rs assert): the ledger refuses it.
        if crate::scale::h_op_block_plausible(layer.mlp.mlp.h_op_block) {
            probes.push(layer_exp_probe(&layer));
        } else {
            unprobed = true;
        }
    }
    if unprobed {
        probes.clear();
    }
    let final_rf = cur.part(&get_bs).map_err(bad)?;
    let n_attn = cur.part(&|r| r.read_len()).map_err(bad)?;
    let mut attn_r = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        attn_r.push(cur.part(&get_bs).map_err(bad)?);
    }
    let n_mlp = cur.part(&|r| r.read_len()).map_err(bad)?;
    let mut mlp_rf = Vec::with_capacity(n_mlp);
    for _ in 0..n_mlp {
        mlp_rf.push(cur.part(&get_bs).map_err(bad)?);
    }
    let (rowscale_root, rowscale_fracs, rowscale_range, rowscale_batch, rowscale_open) =
        cur.part(&get_rowscale_commitment).map_err(bad)?;
    let x0_open = cur.part(&LigeroProofExt::get).map_err(bad)?;
    let x0_claim = cur.part(&EvalClaim::<E>::get).map_err(bad)?;
    let embed_gather =
        cur.part(&crate::embed_scatter::EmbedGatherProof::get).map_err(bad)?;

    // `proof_from_bytes` ends in `r.finish()`.
    if cur.pos != flen {
        return Err(bad(WireError::TrailingBytes));
    }
    // Give the window back between the scan and the verify. The HINT stays: it is
    // the largest part the scan saw, so every `layer()` is one read and one
    // decode instead of a ladder.
    cur.win = Vec::new();

    let proof = ModelSoundProof {
        head,
        layers: Vec::new(),
        final_rf,
        attn_r,
        mlp_rf,
        rowscale_root,
        rowscale_fracs,
        rowscale_range,
        rowscale_batch,
        rowscale_open,
        x0_open,
        x0_claim,
        embed_gather,
    };
    Ok((stmt, StreamedProof { proof, offsets, probes, cur: std::cell::RefCell::new(cur) }))
}

/// A per-part byte census of one serialized proof.
///
/// Exists because "the proof is N bytes" is not actionable on its own: the whole
/// point of the 12-vs-18 B/elem finding is that the cast reveals dominate, and a
/// figure that cannot be attributed cannot be optimised or checked.
///
/// # It accounts for EVERY byte, and [`Self::unbucketed`] is the gate
///
/// It used to account for four buckets — Ligero, cast reveal, lookup perm and
/// metering — and nothing else. At the fixture that is **~48% of the proof
/// attributed to no bucket at all**, and since every proof-size claim in this
/// tree is a percentage of `total`, an unattributed half makes each of those
/// percentages a claim about an unknown denominator's numerator.
///
/// The three buckets that were missing are the ones the softmax needs: the
/// **wide-exp digit matrix** and the **requant** quotient/remainder reveals per
/// head, and the **sum-check round polynomials** of every argument. The rest —
/// terminal evaluation claims, eval points, `Option` tags, `Vec` length prefixes
/// and the handful of per-container scale integers — is [`Self::claims`].
///
/// `bucketed() == total` is asserted by
/// `zkml_proto::proof_wire::tests::the_census_accounts_for_every_proof_byte`.
/// That conservation is what makes the percentages mean something, and it cannot
/// go vacuous: there is no residual bucket, so a byte that stops being counted
/// has nowhere to hide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProofSizeCensus {
    /// Total serialized bytes of the proof (not counting the statement).
    pub total: usize,
    /// Bytes attributable to `CastProof::revealed` payloads — the reveal layer.
    pub cast_reveal: usize,
    /// Elements revealed by casts, across the whole proof.
    pub cast_elems: usize,
    /// Bytes attributable to `ChainedLookupProof::perm`.
    pub lookup_perm: usize,
    /// Bytes attributable to Ligero openings (`LigeroProofExt`).
    pub ligero: usize,
    /// How many `LigeroProofExt` objects the proof carries. On the inference
    /// path this is also the number of COMMITMENTS opened, because every
    /// `open_ext` call site opens a distinct `CommittedW` exactly once.
    pub ligero_openings: usize,
    /// `(index, column, merkle_path)` triples across every opening — `queries`
    /// per opening. This, not the opening count, is where the Ligero bytes are.
    pub ligero_cols: usize,
    /// Merkle path nodes across every column of every opening, at 32 B each.
    pub ligero_path_nodes: usize,
    /// Sum-check round polynomials, over every argument in the proof
    /// (`SumcheckExtProof` at 48 B/round, `Sumcheck3ExtProof` at 64 B/round).
    pub sumcheck: usize,
    /// `SoftmaxRequantProofExt`: the revealed quotients and remainders of the
    /// softmax requantization, one per head.
    pub requant: usize,
    /// Revealed `z` cells summed over every `SoftmaxRequantProofExt`. The
    /// ELEMENT twin of [`Self::requant`], exactly as `cast_elems` is the twin of
    /// `cast_reveal`: a re-pricing of the quantization scheme moves BYTES PER
    /// ELEMENT and leaves the element count alone, so the ratio — not the byte
    /// total — is the quantity such a costing has to divide by. Not a byte
    /// bucket; never add it to [`Self::bucketed`].
    pub requant_elems: usize,
    /// `WideExpMatrixProofExt`: the revealed per-row maxima and the exponent
    /// DELTAS, one per head. Scales as `rows x cols` — one value per element,
    /// where it used to be `rows x cols x num_digits`.
    pub wide_exp: usize,
    /// Revealed per-row maxima (`s_max`) summed over every wide-exp instance.
    /// Split from the deltas below because the two scale DIFFERENTLY — `s_max`
    /// is one per ROW, `rho` is one per CELL — and because `s_max` is the one
    /// revealed vector that saturates the varint at ten bytes (see
    /// [`Self::max_wide_exp_smax`]) while `rho` does not. An average over the
    /// union of the two is meaningless. Not a byte bucket.
    pub wide_exp_smax_elems: usize,
    /// Revealed exponent deltas (`rho`) summed over every wide-exp instance —
    /// one per attention CELL. Not a byte bucket.
    pub wide_exp_rho_elems: usize,
    /// Everything else: terminal evaluation claims and their points, `Option`
    /// tags, `Vec` length prefixes and per-container scale integers.
    pub claims: usize,
    /// **The three RMSNorm row-scale vectors** — `BREAK3_RIDERS.md` §2.7's
    /// relocation. Its own bucket rather than a widening of `claims`, because it
    /// is the number the rider is about: these are exactly the bytes that LEFT
    /// the statement, `(2L+1)·(8 + 8·S)`, and the census is where the move is
    /// checkable against the statement's own shrinkage.
    pub row_scales: usize,
    /// **THE TOKEN BINDING'S WIRE COST** — the head's revealed logits row plus
    /// the embedding gather's sum-check, its two terminal claims and its Ligero
    /// opening. (The opening's own bytes are also in `ligero`, as every opening
    /// is; this bucket holds the sum-check and the claims so `bucketed()` still
    /// totals, and `logit_rows` below is the reveal on its own.)
    ///
    /// Its own bucket because it is the number this pass has to report: the row
    /// is `2^n_vocab_vars` field elements — 128 KB at the toy vocabulary, 1.0 MB
    /// at the real one — and it is O(1) in the layer count, so its SHARE of the
    /// proof falls as `L` grows and quoting it without a depth is meaningless.
    pub token_binding: usize,
    /// Masked port tails (`mu_t`, the rounds, the masked finals) of every unit that
    /// carries one: matmul, rope, hadamard, batch-claims, rowscale. 0 when no unit
    /// is masked. Its own bucket so `unbucketed` stays 0 under 0xF4.
    pub masked_port: usize,
    /// Units that wrote a tail (a `Some` masked part).
    pub masked_units: usize,
    /// Of [`Self::masked_port`], the bytes in the head (the layers are the rest).
    pub masked_head: usize,
    /// The revealed logits rows alone, `W_LEN + 8·R·2^n_vocab_vars`. Included in
    /// [`Self::token_binding`], not added to it.
    ///
    /// **LINEAR IN `R`, the response length** — this is the one bucket the
    /// whole-response statement grows. The batched tie is `n_s_vars` round
    /// polynomials whatever `R` is, and it lands in `sumcheck`.
    pub logit_rows: usize,

    // --- Evidence that the packed encoding is doing what it claims.
    //
    // These maxima are what justify a varint over a `u64` slot. They are cheap to
    // collect during the walk and they are the thing that would change if a model
    // or a shape started producing genuinely wide values, at which point the
    // packing stops paying and someone should know.
    /// Largest magnitude actually seen in a cast reveal record — the empirical
    /// evidence for how many of that `u64`'s bytes are ever non-zero.
    pub max_cast_mag: u64,
    /// Largest revealed requant quotient / remainder magnitude. **This is now
    /// the requant's own number**; before `cen_bs_packed` returned its maximum
    /// it was the max of this and `max_wide_exp_smax`, and the wide-exp one is
    /// the larger by twelve orders of magnitude.
    pub max_requant_mag: u64,
    /// Largest revealed wide-exp DELTA — the whole `(s_max − scaled)·2^frac`
    /// integer, since the reveal is the delta and not its digits. Evidence for
    /// how many of that varint's bytes are ever non-zero, and the number that
    /// would have to be measured before the FS record could be narrowed below
    /// its `u64` (WIDE_EXP_REDUCTION.md UNKNOWN 4).
    pub max_wide_exp_delta: u64,
    /// Largest sign-folded wide-exp `s_max`. Reported separately because it is
    /// the one revealed vector in the proof that DOES saturate the varint: an
    /// `s_max` is an exact dyadic `m·2^-frac`, and a dyadic's canonical limb is
    /// pseudo-random over the whole field, so the sign fold buys nothing and
    /// every one of them costs the full ten bytes.
    pub max_wide_exp_smax: u64,
}

/// Bytes a minimal LEB128 encoding of `v` occupies (1 for zero).
pub fn leb_bytes(v: u64) -> usize {
    let bits = 64 - v.leading_zeros() as usize;
    bits.div_ceil(7).max(1)
}

impl ProofSizeCensus {
    /// Bytes per revealed cast element, MEASURED. The whole 12-vs-18 question.
    pub fn bytes_per_cast_elem(&self) -> f64 {
        if self.cast_elems == 0 { 0.0 } else { self.cast_reveal as f64 / self.cast_elems as f64 }
    }

    /// Sum of every bucket. Must equal [`Self::total`].
    pub fn bucketed(&self) -> usize {
        self.cast_reveal
            + self.lookup_perm
            + self.ligero
            + self.sumcheck
            + self.requant
            + self.wide_exp
            + self.claims
            + self.row_scales
            + self.token_binding
            + self.masked_port
    }

    /// Bytes the walk failed to attribute. MUST be zero — see the type's docs.
    pub fn unbucketed(&self) -> isize {
        self.total as isize - self.bucketed() as isize
    }

    /// The three reveal buckets together — the part of the proof that is
    /// revealed DATA rather than argument or commitment overhead.
    pub fn reveal_layer(&self) -> usize {
        self.cast_reveal + self.requant + self.wide_exp
    }
}

// The wire's fixed widths, mirroring `zkml_verifier::wire` and the `ProofWire`
// impls above. Written out here rather than re-derived by serializing each part,
// so that a change to the encoding shows up as a broken conservation assert
// instead of being silently absorbed.
const W_LEN: usize = 8; // `put_len` / `put_usize`
const W_TAG: usize = 1; // `put_opt`'s discriminant
const W_E: usize = 8 * crate::goldilocks::EXT_DEGREE; // one Ext element

fn cen_sc(c: &mut ProofSizeCensus, s: &SumcheckExtProof) {
    c.sumcheck += W_LEN + round_vals(3) * W_E * s.round_polys.len();
}
fn cen_sc3(c: &mut ProofSizeCensus, s: &Sumcheck3ExtProof) {
    c.sumcheck += W_LEN + round_vals(4) * W_E * s.round_polys.len();
}
/// Values written per round of `n` evaluations: version 4 drops `s(1)`.
fn round_vals(n: usize) -> usize {
    n - usize::from(crate::skel::v4port::round_form_b())
}
fn cen_mm(c: &mut ProofSizeCensus, p: &MatmulReduceProof) {
    cen_sc(c, &p.sumcheck);
    c.claims += 2 * W_E; // a_final, b_final
    cen_masked(c, &p.masked);
}
fn cen_rs(c: &mut ProofSizeCensus, p: &RowscaleReduceProof) {
    cen_sc(c, &p.sumcheck);
    c.claims += 2 * W_E; // u_final, x_final
    cen_masked(c, &p.masked);
}
fn cen_had(c: &mut ProofSizeCensus, p: &HadamardReduceProof) {
    cen_sc3(c, &p.sumcheck);
    c.claims += 2 * W_E; // a_final, b_final
    cen_masked(c, &p.masked);
}
/// The multi-instance batching sum-check behind a fused weight opening: the
/// α-combined degree-2 round polys, then the two per-instance final vectors.
fn cen_batch_multi(c: &mut ProofSizeCensus, p: &crate::stark::attn::ext::BatchNMultiProofExt) {
    c.sumcheck += W_LEN + round_vals(3) * W_E * p.batch.round_polys.len();
    c.claims += 2 * (W_LEN + W_E * p.batch.f_finals.len());
}
fn cen_bc(c: &mut ProofSizeCensus, p: &BatchClaimsProof) {
    cen_sc(c, &p.sumcheck);
    c.claims += W_E; // f_final
    cen_masked(c, &p.masked);
}
/// The row-scale certificate's `Option` — its presence byte always, its payload
/// when there is one. Measured by SERIALIZING, for the same reason
/// `cast_committed` is: a hand-written width for a sum-check plus `rows` field
/// elements is the census's own defect class.
fn cen_cert_opt(c: &mut ProofSizeCensus, o: &Option<crate::rowscale_certify::RowScaleCertProof>) {
    c.claims += W_TAG;
    if let Some(cert) = o {
        let mut w = Vec::new();
        cert.put(&mut w);
        c.claims += w.len();
    }
}
fn cen_bc_opt(c: &mut ProofSizeCensus, p: &Option<BatchClaimsProof>) {
    c.claims += W_TAG;
    if let Some(x) = p {
        cen_bc(c, x);
    }
}
fn cen_rope(c: &mut ProofSizeCensus, p: &GenRopeProofExt) {
    cen_sc(c, &p.sumcheck);
    c.claims += W_E; // x_final
    cen_masked(c, &p.masked);
}
/// A masked tail goes to its own bucket, by part and by unit (0 bytes when absent).
pub(crate) fn cen_masked(c: &mut ProofSizeCensus, m: &Option<crate::resident::reduce::masked_port::MaskedPort>) {
    let n = masked_tail_len(m);
    c.masked_port += n;
    c.masked_units += usize::from(m.is_some());
}
/// Bytes of a masked port tail, measured by serializing (0 when absent).
pub(crate) fn masked_tail_len(m: &Option<crate::resident::reduce::masked_port::MaskedPort>) -> usize {
    let mut w = Vec::new();
    put_masked_port(&mut w, m);
    w.len()
}
fn cen_lig(c: &mut ProofSizeCensus, o: &LigeroProofExt) {
    c.ligero += proof_to_bytes_of(o);
    c.ligero_openings += 1;
    let (_v, cols) = o.wire_parts();
    c.ligero_cols += cols.len();
    c.ligero_path_nodes += cols.iter().map(|(_, _, path)| path.len()).sum::<usize>();
}
fn cen_lig_opt(c: &mut ProofSizeCensus, o: &Option<LigeroProofExt>) {
    c.claims += W_TAG;
    if let Some(o) = o {
        cen_lig(c, o);
    }
}
/// Canonical `u64` of a base field element, folded to sign-magnitude: a small
/// NEGATIVE value is `p - |v|`, i.e. nearly `2^64`, so costing it by its raw
/// canonical width would report a packing as useless when the magnitude is tiny.
fn signed_mag(v: B) -> u64 {
    let raw = v.into_bigint().0[0];
    raw.min(GOLDILOCKS_MODULUS.wrapping_sub(raw))
}
/// Bytes a sign-folded base-field vector occupies under [`put_bs_packed`]: a
/// length, a sign bitmap, then one minimal varint per magnitude. Returns the
/// largest folded magnitude alongside, because **the two callers must not share
/// one accumulator**: this used to write straight into `max_requant_mag`, and it
/// is called for the requant `q` vector AND for the wide-exp `s_max` vector, so
/// the census reported the larger of the two under the requant's name. That
/// mis-attribution is the sole source of the "requant magnitudes saturate the
/// varint at 2^63" claim in `SHAPE_SWEEP.md` §6 and `WIDE_EXP_COSTING.md` §0.6:
/// the saturating vector is `s_max`, which is a DYADIC (`m·2^-frac`) and
/// therefore a pseudo-random field element, while a requant quotient is an exact
/// integer at frac 0 and measures 3 bytes. See `REQUANT_REVEAL.md` §2.
fn cen_bs_packed(v: &[B]) -> (usize, u64) {
    let mags: Vec<u64> = v.iter().map(|&x| signed_mag(x)).collect();
    (W_LEN + v.len().div_ceil(8) + cen_mags(&mags), mags.iter().copied().max().unwrap_or(0))
}
/// Bytes [`put_mags`] emits: the mode byte plus the arm it picks.
fn cen_mags(mags: &[u64]) -> usize {
    let (fixed, vari) = mags_arm_bytes(mags);
    1 + if fixed < vari { fixed } else { vari }
}
fn cen_requant(c: &mut ProofSizeCensus, p: &SoftmaxRequantProofExt) {
    // ONE sign-folded vector since the recombination reveal — the quotient run
    // and the two remainder runs are one `z`.
    let (z_bytes, z_max) = cen_bs_packed(&p.z);
    c.requant += z_bytes;
    c.requant_elems += p.z.len();
    c.max_requant_mag = c.max_requant_mag.max(z_max);
}
fn cen_wide_exp(c: &mut ProofSizeCensus, p: &WideExpMatrixProofExt) {
    // Two sign-folded runs since the mask factorisation: `s_max`, then `rho`.
    let (smax_bytes, smax_max) = cen_bs_packed(&p.s_max);
    c.max_wide_exp_smax = c.max_wide_exp_smax.max(smax_max);
    let mags: Vec<u64> = p.rho.iter().map(|&x| x.unsigned_abs()).collect();
    c.wide_exp_smax_elems += p.s_max.len();
    c.wide_exp_rho_elems += p.rho.len();
    c.wide_exp += smax_bytes + W_LEN + p.rho.len().div_ceil(8) + cen_mags(&mags);
    c.max_wide_exp_delta = c.max_wide_exp_delta.max(mags.iter().copied().max().unwrap_or(0));
}

/// Walk a proof and attribute its serialized bytes. **Every** byte: the buckets
/// sum to `total` exactly, and a test asserts it.
pub fn census(p: &ModelSoundProof) -> ProofSizeCensus {
    census_spilled(p, None)
}

/// [`census`] for a proof whose layers are in a [`LayerSpill`] (issue #36).
///
/// Decodes ONE layer at a time off the spill, so the census costs a layer of RAM
/// rather than `L`. It is the same walk over the same structs — a `LayerProof`
/// off the spill is the one the chain produced — so the two arms give the same
/// numbers, which `a_spilled_census_matches_the_resident_one` pins.
pub fn census_spilled(p: &ModelSoundProof, layers: Option<&LayerSpill>) -> ProofSizeCensus {
    // `proof_len`, not `proof_to_bytes(p).len()`: the census is called on
    // reference-shape proofs, where materialising a second copy to measure the
    // first is tens of GiB of peak RSS. Same number, `O(largest layer)` memory.
    let mut c = ProofSizeCensus { total: proof_len_spilled(p, layers), ..Default::default() };
    // The dyadic target: `bool(1) + u8(1) + u8(1)`. The only fixed-width part of
    // a reveal record left after the packing — the sign is a bit and the
    // magnitude is a varint.
    const DYADIC: usize = 3;
    // THE COMMITTED DISCHARGE's presence byte, and its payload when there is
    // one — WALKED, field by field, into the buckets its parts belong to.
    //
    // This used to `put` the whole `CommittedCastProof` and charge every byte
    // to `claims`. Conservation held, so no gate noticed, and every census
    // gate ran on the flag-off fixture where there is no committed payload to
    // mis-attribute. `redteam_bf16::the_census_does_not_hide_the_committed_
    // discharge_inside_claims` measured it on the Bf16 arm: 97.6 % of the
    // proof in `claims`, 2.3 % in `ligero`, with Ligero roots, O(√N) openings,
    // a lookup and two sum-checks all hiding under a bucket that names
    // something else. Now: roots and openings to `ligero`, the lookup arm
    // (whole — its own openings ride with it, as the LogUp/ftree comparison
    // wants the sub-term intact) to `lookup_perm`, the zero-check to
    // `sumcheck`, opened VALUES and length prefixes to `claims`. The walk is
    // pinned to the codec by `debug_assert!` so the two cannot drift apart
    // silently — the failure the old comment worried about.
    fn cast_committed<T: WireDyadic>(c: &mut ProofSizeCensus, p: &CastReduceProof<T>) {
        c.claims += W_TAG;
        let Some(cc) = &p.committed else { return };
        let l = &cc.lean;
        let before = c.bucketed();
        // roots
        c.claims += W_LEN;
        c.ligero += 32 * l.col_comms.len();
        // exceptions: indices, opened values, three openings each
        c.claims += W_LEN + 4 * l.exceptions.len();
        c.claims += W_LEN + 3 * W_E * l.exc_open.len();
        c.claims += W_LEN;
        for [a, b, d] in &l.exc_proof {
            cen_lig(c, a);
            cen_lig(c, b);
            cen_lig(c, d);
        }
        // the merged lookup, whole: tag byte + the arm
        c.lookup_perm += part_bytes(&l.lookup);
        // openings at the lookup point
        c.claims += W_LEN + W_E * l.open_lk.len();
        c.claims += W_LEN;
        for o in &l.open_lk_proof {
            cen_lig(c, o);
        }
        // the zero-check and its two finals
        cen_sc3(c, &l.zc);
        c.claims += 2 * W_E;
        c.claims += W_LEN + W_E * l.open_zc.len();
        c.claims += W_LEN;
        for o in &l.open_zc_proof {
            cen_lig(c, o);
        }
        // the incoming-claim ties and the wide-value opening
        c.claims += W_LEN + W_E * l.a_at.len();
        c.claims += W_LEN;
        for o in &l.a_at_proof {
            cen_lig(c, o);
        }
        c.claims += W_E;
        cen_lig(c, &l.w_at_proof);
        debug_assert_eq!(
            c.bucketed() - before,
            part_bytes(cc),
            "the committed-cast census walk drifted from `CommittedCastProof::put`"
        );
    }
    fn cast<T>(c: &mut ProofSizeCensus, r: &[(bool, u64, T)]) {
        let n = r.len();
        c.cast_elems += n;
        // A length, a sign bitmap, a varint magnitude each, and the dyadic
        // target unchanged at 3 B — it was already byte-tight.
        c.cast_reveal += W_LEN
            + n.div_ceil(8)
            + r.iter().map(|&(_, m, _)| leb_bytes(m)).sum::<usize>()
            + n * DYADIC;
        for &(_, m, _) in r {
            c.max_cast_mag = c.max_cast_mag.max(m);
        }
    }

    // --- SoundHeadProof: the two rider-1 options, two sum-checks, four terminal
    //     claims, the W_unemb open.
    cen_cert_opt(&mut c, &p.head.rowscale_cert);
    cen_bc_opt(&mut c, &p.head.x_final_batch);
    cen_sc(&mut c, &p.head.unembed);
    c.claims += 2 * W_E; // normed_final, w_final
    cen_lig(&mut c, &p.head.w_open);
    cen_sc(&mut c, &p.head.norm);
    c.claims += 2 * W_E; // u_final, x_final_final
    // WIRE v18: `final_rf[out.pos]`, declared on the committed row-scale arm.
    // Into `row_scales` with the rest of the section it belongs to.
    c.row_scales += W_TAG
        + p.head.rowscale_out.as_ref().map_or(0, |v| W_LEN + W_B * v.len());
    // WIRE v27: the batched tie. The sum-check into `sumcheck` with every other
    // sum-check; its terminal logits evaluation into `claims`.
    cen_sc(&mut c, &p.head.tie);
    c.claims += W_E; // logits_final

    c.masked_head = c.masked_port;
    // --- ModelSoundProof framing: the layers vector's prefix, the x0 opening and
    // the terminal x0 claim (point + value).
    c.claims += W_LEN;
    // --- §2.7's relocated row scales: `put_bs` is a length plus 8 B per element,
    // and the two per-layer families carry an outer length prefix each.
    const W_B: usize = 8;
    c.row_scales += W_LEN + W_B * p.final_rf.len();
    for v in p.attn_r.iter().chain(&p.mlp_rf) {
        c.row_scales += W_LEN + W_B * v.len();
    }
    c.row_scales += 2 * W_LEN; // the `attn_r` / `mlp_rf` outer length prefixes
    // --- WIRE v18's committed row-scale section, WALKED (not `put`-whole): the
    // root's tag and 32 bytes, the declared-frac vector, the batch's sum-check
    // and terminal value, and the Option tag of the one opening. All into
    // `row_scales`, because these are the bytes that REPLACE the vectors above
    // and the bucket is what makes the trade readable. The opening's own bytes
    // go to `ligero` with every other opening, exactly as the token binding's do
    // — that is the convention that keeps the two views comparable.
    c.row_scales += W_TAG + if p.rowscale_root.is_some() { 32 } else { 0 };
    c.row_scales += W_LEN + 4 * p.rowscale_fracs.len();
    // v21's range argument. The TREE WHOLE into `lookup_perm` — its own
    // multiplicity opening rides with it — exactly as the private embedding
    // gather's tree and `cast_committed`'s `l.lookup` are booked, so the
    // LogUp-vs-tree comparison keeps a sub-term it can read. Only the Option tag
    // is a row-scale byte.
    c.row_scales += W_TAG;
    if let Some(f) = &p.rowscale_range {
        c.lookup_perm += part_bytes(f);
    }
    c.row_scales += W_TAG;
    if let Some(bc) = &p.rowscale_batch {
        let (sc, cl) = (c.sumcheck, c.claims);
        cen_bc(&mut c, bc);
        c.row_scales += (c.sumcheck - sc) + (c.claims - cl);
        c.sumcheck = sc;
        c.claims = cl;
    }
    c.row_scales += W_TAG;
    if let Some(o) = &p.rowscale_open {
        cen_lig(&mut c, o);
    }
    cen_lig(&mut c, &p.x0_open);
    c.claims += W_LEN + W_E * p.x0_claim.point.len() + W_E;

    // --- THE TOKEN BINDING. The head's revealed row, and the embedding gather's
    //     sum-check + two terminal claims. The gather's Ligero opening goes in
    //     `ligero` with every other opening, so the two views stay comparable.
    c.logit_rows = W_LEN + W_B * p.head.logit_rows.len();
    // WIRE v28: the COMMITTED rows. The section is written exactly when the
    // plaintext one is empty (see `SoundHeadProof::put`), so the walk asks the
    // same question the codec does, and the bytes that REPLACE the reveal land
    // in the reveal's own bucket — the `committed_rowscale` convention, which is
    // what keeps the trade readable. Two exceptions, both conventional: the
    // range TREE goes whole into `lookup_perm` with every other lookup, and the
    // one opening into `ligero` with every other opening.
    if p.head.logit_rows.is_empty() {
        c.logit_rows += W_TAG;
        if let Some(lr) = &p.head.logit_rows_c {
            c.logit_rows += 32 + W_LEN + W_B * lr.max.len() + 2 * W_E;
            for side in &lr.sides {
                c.lookup_perm += part_bytes(side);
            }
            c.lookup_perm += part_bytes(&lr.shared);
            let (sc, cl) = (c.sumcheck, c.claims);
            cen_bc(&mut c, &lr.batch);
            c.logit_rows += (c.sumcheck - sc) + (c.claims - cl);
            c.sumcheck = sc;
            c.claims = cl;
            cen_lig(&mut c, &lr.open);
        }
    }
    c.token_binding += c.logit_rows;
    c.token_binding += W_TAG; // the gather's arm tag
    match &p.embed_gather {
        crate::embed_scatter::EmbedGatherProof::Public { bt, w_open } => {
            let before = c.sumcheck;
            cen_sc(&mut c, &bt.sumcheck);
            c.token_binding += c.sumcheck - before;
            c.sumcheck = before;
            c.token_binding += 2 * W_E; // grad_out_final, w_final
            cen_lig(&mut c, w_open);
        }
        // THE PRIVATE ARM, walked into the buckets its parts belong to rather
        // than charged whole to `token_binding`: the fraction tree is a LOOKUP
        // and goes where every other tree goes (`lookup_perm`, the bucket whose
        // whole purpose is the LogUp-vs-tree comparison), its two root fractions
        // and its terminal value to `claims`, and all three openings — the
        // multiplicity column's, `x0`'s fold, `E`'s fold — to `ligero` with every
        // other opening. `token_binding` then carries the ARM's own overhead and
        // nothing else, so the two arms' `token_binding` numbers stay comparable.
        // BOTH INSTANCES into the same buckets: the second fold point is not a
        // new kind of object, it is the same argument again.
        crate::embed_scatter::EmbedGatherProof::Private(m, suffix) => {
            for f in &m.folds {
                // The tree WHOLE — its own opening rides with it, exactly as
                // `cast_committed` books `l.lookup`, so the LogUp-vs-tree
                // comparison keeps a sub-term it can read.
                c.lookup_perm += part_bytes(&f.ftree);
                cen_lig(&mut c, &f.x0_fold);
                cen_lig(&mut c, &f.e_fold);
            }
            // WIRE v30, the suffix tie: its presence tag and its three scalars
            // are the ARM's own overhead (`token_binding`), its two sum-checks go
            // to `sumcheck` and its two openings to `ligero`, like every other
            // sum-check and opening in this walk.
            c.token_binding += W_TAG;
            if let Some(st) = suffix {
                c.token_binding += 3 * W_E; // sum, x0_at, e_at
                cen_sc(&mut c, &st.x0_side);
                cen_sc(&mut c, &st.e_side);
                cen_lig(&mut c, &st.x0_open);
                cen_lig(&mut c, &st.e_open);
            }
        }
    }

    for i in 0..layers.map_or(p.layers.len(), |s| s.len()) {
        // ONE layer resident at a time on the spilled arm — see `census_spilled`.
        let fetched = layers.map(|s| {
            s.layer(i).expect("a spill this census was handed must decode; the writer just wrote it")
        });
        let l: &LayerProof = fetched.as_ref().unwrap_or_else(|| &p.layers[i]);
        // --- LayerMlpProof
        cast(&mut c, &l.mlp.x3_cast.cast.revealed);
        cast_committed(&mut c, &l.mlp.x3_cast);
        c.claims += W_E; // m_at
        cast(&mut c, &l.mlp.out_cast.cast.revealed);
        cast_committed(&mut c, &l.mlp.out_cast);
        c.claims += 4; // out_frac: u32
        cen_bc(&mut c, &l.mlp.x2_batch);

        // --- MlpHalfProof
        let m = &l.mlp.mlp;
        cen_mm(&mut c, &m.down);
        cen_lig_opt(&mut c, &m.down_open);
        cen_bc_opt(&mut c, &m.h_op_join);
        cast(&mut c, &m.h_cast.cast.revealed);
        cast_committed(&mut c, &m.h_cast);
        c.claims += 4 + 4 + W_LEN; // h_frac, h_op_frac, h_op_block
        // The COMMITTED operand edge. Its two `rowscale` sum-checks and the
        // exhibit's fuse are claims; the public per-block fracs and the exhibited
        // elements are this arm's whole disclosure and are counted as the cast
        // reveal they replace.
        c.claims += W_TAG; // h_committed's Option tag
        if let Some(hc) = &m.h_committed {
            c.claims += W_LEN + hc.fracs.len() * 4;
            c.claims += W_LEN + hc.exhibit.len() * (4 + 1 + 8);
            c.claims += 4 + 4 + 1 + 8; // the ODD witness: block, index, sign, magnitude
            cen_bc(&mut c, &hc.exhibit_join);
            cen_rs(&mut c, &hc.down);
            cen_rs(&mut c, &hc.up);
        }
        cen_had(&mut c, &m.swiglu);
        cen_bc_opt(&mut c, &m.silu_join);
        c.lookup_perm += W_LEN + m.lookup.lookup.perm.iter().map(|&x| leb_bytes(x as u64)).sum::<usize>();
        // The committed MLP-lookup arm's gate cast — one more `CastReduceProof`,
        // counted in the same two buckets `h_cast` is.
        c.claims += W_TAG; // gate_logup's Option tag
        if let Some(gl) = &m.gate_logup {
            // The anchor and the LogUp, in the buckets their siblings use: the
            // commitment roots and openings are PCS bytes, the multiplicity
            // vector is the arm's one table-sized reveal.
            //
            // **WALKED IN `put` ORDER, because reading it in any other order is
            // how it came to be wrong.** This walk used to skip THREE COMMITMENT
            // ROOTS (`silu_comm`, `logup.h0_comm`, `logup.h1_comm`), BOTH of the
            // LogUp's sum-checks (`sc_a`, `sc_b`) and three of its five handed
            // scalars — it credited `2 * W_E` where the codec puts five — and the
            // arm is reachable only under a privacy profile, which is the only
            // configuration the census gates did not run. MEASURED at L=1, seq
            // 2^6, real 1B widths under `private-weights`: 32 + 32 + 32 roots,
            // 920 B `sc_a` and 1224 B `sc_b` at 19 rounds, 48 B of scalars —
            // 2288 B, and `zkml_prove_to_file`'s conservation assert fired AFTER
            // it had already written the `.zkp`. The `.zkp` was always right;
            // only the report was wrong.
            let before = c.bucketed();
            c.claims += W_LEN + gl.logup.multiplicities.len() * 8;
            c.ligero += part_bytes(&gl.silu_comm);
            cen_lig(&mut c, &gl.silu_at_in);
            c.claims += W_E; // silu_at_b
            cen_lig(&mut c, &gl.silu_at_b_proof);
            c.ligero += part_bytes(&gl.logup.h0_comm) + part_bytes(&gl.logup.h1_comm);
            cen_sc(&mut c, &gl.logup.sc_a);
            cen_sc3(&mut c, &gl.logup.sc_b);
            c.claims += 4 * W_E; // h0_a, h1_a, h0_b, h1_b
            for pr in [
                &gl.logup.h0_a_proof,
                &gl.logup.h1_a_proof,
                &gl.logup.h0_b_proof,
                &gl.logup.h1_b_proof,
            ] {
                cen_lig(&mut c, pr);
            }
            #[cfg(feature = "field_k3")]
            {
                c.ligero += part_bytes(&gl.logup.h2.comm);
                c.claims += 2 * W_E; // h2.a, h2.b
                cen_lig(&mut c, &gl.logup.h2.a_proof);
                cen_lig(&mut c, &gl.logup.h2.b_proof);
            }
            // The sibling of `cast_committed`'s gate, and for the same reason:
            // a hand walk and a codec cannot be kept in step by inspection.
            debug_assert_eq!(
                c.bucketed() - before,
                part_bytes(gl),
                "the gate-LogUp census walk drifted from `GateLogupProof::put`"
            );
        }
        c.claims += W_TAG; // gate_cast's Option tag
        if let Some(gc) = &m.gate_cast {
            c.claims += 4; // gate_frac: u32
            cast(&mut c, &gc.cast.cast.revealed);
            cast_committed(&mut c, &gc.cast);
        }
        cen_bc_opt(&mut c, &m.gate_join);
        cen_bc_opt(&mut c, &m.up_join);
        cen_mm(&mut c, &m.gate_mm);
        cen_lig_opt(&mut c, &m.gate_open);
        cen_mm(&mut c, &m.up_mm);
        cen_lig_opt(&mut c, &m.up_open);
        cen_bc(&mut c, &m.normed_batch);
        c.claims += W_TAG; // normed_cast's Option tag
        if let Some(nc) = &m.normed_cast {
            cast(&mut c, &nc.cast.revealed);
        cast_committed(&mut c, &nc);
        }
        c.claims += 4 + 4; // normed_frac, normed_op_frac
        cen_bc_opt(&mut c, &m.normed_wide_join);
        c.claims += W_TAG + m.normed_exhibit.map_or(0, |_| 4 + 1 + 8); // #123's exhibit
        cen_rs(&mut c, &m.norm);
        cen_cert_opt(&mut c, &m.xc_rowscale_cert);
        cen_bc_opt(&mut c, &m.xc_join);
        cast(&mut c, &m.cast.cast.revealed);
        cast_committed(&mut c, &m.cast);

        // --- AttnHalfProof
        let a = &l.attn;
        cast(&mut c, &a.x2_cast.cast.revealed);
        cast_committed(&mut c, &a.x2_cast);
        c.claims += W_E; // attn_at
        c.claims += W_LEN + W_E * a.head_ats.len();
        c.claims += W_LEN + W_LEN; // the `heads` and `kv` length prefixes
        cen_bc(&mut c, &a.n1_batch);
        cast(&mut c, &a.n1_cast.cast.revealed);
        cast_committed(&mut c, &a.n1_cast);
        cen_rs(&mut c, &a.n1_norm);
        cen_cert_opt(&mut c, &a.n1_rowscale_cert);
        cen_bc(&mut c, &a.x_batch);
        // THE FOUR FUSED WEIGHT OPENINGS. One `LigeroProofExt` and one
        // multi-instance batching sum-check per attention projection, where
        // there used to be `2·n_q + 2·n_kv` bare openings inside the loops
        // below.
        // THE SHARED-α TABLE SIDE, ONE PER LAYER — `wire::VERSION` 24. The tree
        // itself goes to `lookup_perm`, where every other tree in this census
        // goes and where the arm-versus-arm comparison is read; its ONE opening
        // of the aggregated multiplicity column goes to `ligero`, with the
        // openings it is comparable to. Conservation holds by construction:
        // `part_bytes(sh)` minus the opening is the rest of the object.
        //
        // `None` on every proof this build writes by default, so on the shipping
        // arm this is the `W_TAG` alone — and that byte is the whole flag-off
        // cost of version 24.
        c.claims += W_TAG;
        if let Some(sh) = &a.wexp_shared {
            // BOTH INSTANCES into the same buckets: the second α is not a new
            // kind of object, it is the same argument again
            // (`EmbedGatherProof::Private`'s convention for its two folds).
            let open: usize = sh.m_at_proof.iter().map(part_bytes).sum();
            c.lookup_perm += part_bytes(sh) - open;
            for pf in &sh.m_at_proof {
                cen_lig(&mut c, pf);
            }
        }
        c.claims += W_TAG;
        if let Some(wo) = &a.w_open {
            for f in [&wo.wq, &wo.wo, &wo.wk, &wo.wv] {
                cen_batch_multi(&mut c, &f.batch);
                cen_lig(&mut c, &f.open);
            }
        }

        for h in &a.heads {
            cen_requant(&mut c, &h.requant);
            // THE COMMITTED REQUANT ARM, charged WHOLE into the bucket it
            // replaces — `wide_exp_c`'s convention, and by SERIALIZING it
            // (`cast_committed`'s), so a codec change cannot drift from the
            // census. The `Option` tag is the codec's own byte, so on the
            // shipping (reveal) arm this is `W_TAG` alone.
            c.claims += W_TAG;
            if let Some(cp) = &h.requant_c {
                c.requant += part_bytes(cp);
            }
            cen_mm(&mut c, &h.wo_mm);
                cen_mm(&mut c, &h.av_mm);
            c.claims += W_LEN; // the causal-cover block count
            for we in &h.wide_exp {
                cen_wide_exp(&mut c, we);
            }
            // THE COMMITTED ARM'S BLOCK COUNT, and its blocks. Exactly one of
            // the two vectors is populated, so on the shipping (reveal) arm
            // this is the 8-byte prefix alone.
            //
            // A committed block is charged WHOLE, into the bucket it replaces —
            // its own encoded length, so conservation holds by construction
            // rather than by a hand-kept sum of its seventeen fields. It is not
            // broken out further because the interesting comparison is
            // arm-versus-arm at one shape, and `wide_exp` is the term that
            // moves; a per-opening breakdown of it belongs with #12's
            // model-wide shape, not with this one.
            //
            // ONE EXCEPTION, `wire::VERSION` 22: the merged lookup goes WHOLE to
            // `lookup_perm` — tag byte, arm, and the arm's own openings —
            // exactly as `cast_committed` books `l.lookup` and the private
            // gather books its tree. That bucket's whole purpose is the
            // LogUp-vs-tree comparison, and on THIS family it is the term that
            // moves by three orders of magnitude, so a `wide_exp` total with it
            // folded in would hide the only sub-term worth reading.
            // Conservation still holds by construction: `part_bytes(cp)` minus
            // `part_bytes(&cp.lookup)` is the rest of the block, by definition.
            c.claims += W_LEN;
            for cp in &h.wide_exp_c {
                let lk = part_bytes(&cp.lookup);
                c.lookup_perm += lk;
                c.wide_exp += part_bytes(cp) - lk;
            }
            c.claims += W_LEN;
            for mm in &h.scores_mm {
                cen_mm(&mut c, mm);
            }
            cen_bc_opt(&mut c, &h.q_join);
            cast(&mut c, &h.q_cast.cast.revealed);
        cast_committed(&mut c, &h.q_cast);
            cen_rope(&mut c, &h.q_rope);
            cen_mm(&mut c, &h.q_mm);
            }
        for g in &a.kv {
            cen_bc_opt(&mut c, &g.k_batch);
            cast(&mut c, &g.k_cast.cast.revealed);
        cast_committed(&mut c, &g.k_cast);
            cen_rope(&mut c, &g.k_rope);
            cen_mm(&mut c, &g.k_mm);
            cen_bc_opt(&mut c, &g.v_batch);
            cast(&mut c, &g.v_cast.cast.revealed);
        cast_committed(&mut c, &g.v_cast);
            cen_mm(&mut c, &g.v_mm);
        }
    }
    c
}

pub fn proof_to_bytes_of(o: &LigeroProofExt) -> usize {
    part_bytes(o)
}

/// The requant bucket with the varint-width histogram that says WHERE inside it
/// the bytes are.
///
/// It USED to split three ways (`q`, `rem_sign`, `rem_mag`), each with its own
/// cost law. The recombination reveal collapsed all three into one sign-folded
/// `z` vector, so what is left worth reporting is the magnitude distribution —
/// which is the number that decides whether the bit-packing or LEB128 wins, and
/// which REQUANT_REVEAL_REDUCTION.md §2.5 says is the one place the reveal
/// reduction can lose on the WIRE (it is a wash at real widths, a regression
/// only where every remainder was zero).
///
/// Diagnostic only — nothing in the protocol or the verifier reads it.
#[derive(Clone, Debug, Default)]
pub struct RequantSplit {
    /// `SoftmaxRequantProofExt` objects walked (one per q-head per layer).
    pub instances: usize,
    /// Revealed cells, summed over instances.
    pub elems: usize,
    /// `put_bs_packed(z)`: length prefix + sign bitmap + the magnitude run.
    pub z_bytes: usize,
    /// What `z_bytes` WOULD have been under the pure-LEB128 encoding that
    /// preceded [`put_mags`] (same framing, no mode byte). The difference is
    /// exactly what the bit-packing bought.
    pub z_varint_bytes: usize,
    /// Varint width histogram, `[width - 1] -> count`. A picture of the DATA,
    /// not of the wire: it is what says whether a run is uniform (bit-packing
    /// wins) or spread (LEB128 wins).
    pub z_hist: [usize; 10],
    pub max_z_mag: u64,
}

/// Walk every `SoftmaxRequantProofExt` in the proof and cost its bytes.
pub fn requant_split(p: &ModelSoundProof) -> RequantSplit {
    let mut s = RequantSplit::default();
    for l in &p.layers {
        for h in &l.attn.heads {
            let r = &h.requant;
            s.instances += 1;
            s.elems += r.z.len();
            let mags: Vec<u64> = r.z.iter().map(|&x| signed_mag(x)).collect();
            s.z_bytes += W_LEN + r.z.len().div_ceil(8) + cen_mags(&mags);
            s.z_varint_bytes += W_LEN + r.z.len().div_ceil(8) + mags_arm_bytes(&mags).1;
            for &m in &mags {
                s.max_z_mag = s.max_z_mag.max(m);
                s.z_hist[leb_bytes(m) - 1] += 1;
            }
        }
    }
    s
}

/// One committed cast site's EXCEPTION disclosure — issue #99 D4.
///
/// Design L ([`crate::committed_cast_lean`]) lists every fp8-SATURATING element
/// by index and opens `w`, `a`, `q` at that element's own BOOLEAN point. A
/// Ligero opening at a Boolean point has a one-hot `eq_row`, so its `v` is one
/// whole ROW of the column's matrix in the clear: `row_len` contiguous elements
/// of the pre-cast wide tensor (`w`), its fp8 image (`a`) and its scale code
/// (`q`). That — not the `(w, a, q)` triple — is what an exception discloses,
/// and `QUERIES = 40` means no pad can cover it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CastExcSite {
    /// `attn.q[h]`, `attn.k[g]`, `attn.v[g]`, `attn.n1`, `attn.x2`, `mlp.x3`,
    /// `mlp.out`, `mlp.h`, `mlp.gate`, `mlp.normed`, `mlp.xc`.
    pub site: String,
    /// `|exceptions|`.
    pub exceptions: usize,
    /// Exact codec bytes they occupy: the `u32` indices, the three opened values
    /// and the three Ligero openings per exception.
    pub bytes: usize,
    /// DISTINCT Ligero rows the exception openings hand over, per column.
    pub revealed_rows: usize,
    /// Elements per revealed row (`v.len()`; 0 when the list is empty).
    pub row_len: usize,
    /// REVEAL-arm sites only (a site below the committed size gate, e.g. the
    /// per-head q/k/v at `seq < 2^12`): every element is published, and this
    /// many of them landed on the format's TOP grid point — an UPPER bound on
    /// the exceptions the committed arm would list there (a saturating `|w|`
    /// always rounds to the top; not every top is a saturation). 0 on the
    /// committed arm.
    pub revealed_top: usize,
    /// REVEAL-arm sites only: elements published in the clear. 0 committed.
    pub revealed_elems: usize,
}

/// Every cast site of one layer: a committed (Design L) site with its exception
/// disclosure, a REVEAL-arm site with its published element count and its
/// top-of-grid count (the bound on what the committed arm would list there).
/// Skipped sites are not listed. Diagnostic only — nothing in the protocol reads it; the
/// `zkml_cast_census` binary runs it over a streamed `.zkp`.
pub fn cast_exception_census(l: &LayerProof) -> Vec<CastExcSite> {
    fn site<T: crate::dyadic::Dyadic>(
        out: &mut Vec<CastExcSite>,
        name: String,
        c: &CastReduceProof<T>,
    ) {
        let Some(cc) = &c.committed else {
            if c.cast.revealed.is_empty() {
                return; // a SKIPPED site (`mlp.xc` on the bf16 arm)
            }
            let (mm, mk) = T::max_dyadic();
            let top = mm as f64 * f64::exp2(mk as f64);
            let at_top = |t: T| {
                let (_, m, k) = t.dyadic();
                m as f64 * f64::exp2(k as f64) == top
            };
            out.push(CastExcSite {
                site: name,
                revealed_top: c.cast.revealed.iter().filter(|r| at_top(r.2)).count(),
                revealed_elems: c.cast.revealed.len(),
                ..Default::default()
            });
            return;
        };
        let lean = &cc.lean;
        let mut w = Vec::new();
        for (k, &i) in lean.exceptions.iter().enumerate() {
            wire::put_u32(&mut w, i);
            for &v in &lean.exc_open[k] {
                put_e(&mut w, v);
            }
        }
        let proofs: usize = lean.exc_proof.iter().flatten().map(part_bytes).sum();
        let row_len = lean.exc_proof.first().map_or(0, |p| p[0].v().len());
        let lc = row_len.max(1).trailing_zeros();
        let rows: std::collections::BTreeSet<u32> =
            lean.exceptions.iter().map(|&i| i >> lc).collect();
        out.push(CastExcSite {
            site: name,
            exceptions: lean.exceptions.len(),
            bytes: w.len() + proofs,
            revealed_rows: rows.len(),
            row_len,
            ..Default::default()
        });
    }
    let mut out = Vec::new();
    let a = &l.attn;
    site(&mut out, "attn.x2".into(), &a.x2_cast);
    for (h, hp) in a.heads.iter().enumerate() {
        site(&mut out, format!("attn.q[{h}]"), &hp.q_cast);
    }
    for (g, kv) in a.kv.iter().enumerate() {
        site(&mut out, format!("attn.k[{g}]"), &kv.k_cast);
        site(&mut out, format!("attn.v[{g}]"), &kv.v_cast);
    }
    site(&mut out, "attn.n1".into(), &a.n1_cast);
    let m = &l.mlp;
    site(&mut out, "mlp.x3".into(), &m.x3_cast);
    site(&mut out, "mlp.out".into(), &m.out_cast);
    site(&mut out, "mlp.h".into(), &m.mlp.h_cast);
    if let Some(g) = &m.mlp.gate_cast {
        site(&mut out, "mlp.gate".into(), &g.cast);
    }
    if let Some(n) = &m.mlp.normed_cast {
        site(&mut out, "mlp.normed".into(), n);
    }
    site(&mut out, "mlp.xc".into(), &m.mlp.cast);
    out
}

/// Serialized size of any single part of a proof.
///
/// The whole-model proof is EXACTLY `head + L x layer + x0_open + x0_claim`
/// (there is no cross-layer sharing in the encoding), so measuring one layer at a
/// real shape gives the L=16 size without proving L=16 — and
/// `PROOF_SIZE_CSV` at L=1 vs L=2 checks that additivity to the byte.
pub fn part_bytes<T: ProofWire>(p: &T) -> usize {
    let mut w = Vec::new();
    p.put(&mut w);
    w.len()
}

/// The WIRE cost of a cast reveal, MEASURED by difference over two real
/// serialized proofs instead of asserted as a constant.
///
/// # Why this exists — the 12-vs-18 B/elem question, settled by observation
///
/// Three different per-element constants circulate in this tree for the SAME
/// quantity, and every training reveal figure the repo quotes is one of them
/// multiplied by a parameter count:
///
/// | constant | value | what it actually is |
/// |---|---|---|
/// | [`crate::reveal_record::reveal_record_len`] | 9 B (FP8), 10 B (BF16/FP16), 17 B otherwise | the **Fiat–Shamir** record: `value ‖ packed target`, absorbed into the transcript |
/// | this function | 12 B | the **proof wire** record: `bool(1) + u64(8) + Fp8(3)`, what [`ProofWire::put`] emits |
/// | `cast_ram_bytes_per_elem` | 16 B | **host RAM**: `size_of::<(bool, u64, Fp8)>()` with padding |
/// | `cast_d2h_bytes_per_elem` | 12 B | the resident **D→H ledger**: `1 + 8 + size_of::<Fp8>()` |
///
/// Note the collision: the D→H ledger and the proof wire are BOTH 12 B/elem,
/// for unrelated reasons, so `master_tie_d2h_bytes` and the wire cost are the
/// same **number** (13.88 GiB at tied-1B) and not the same **quantity**. Do not
/// treat agreement between them as corroboration.
///
/// `resident::mlp::sound::CAST_PROOF_BYTES_PER_ELEM` — the constant that feeds
/// `training_reveal_projection::master_tie_proof_bytes`, the field whose doc
/// says "Master tie as PROOF bytes" — is aliased to the **Fiat–Shamir** one. At
/// tied-1B dims (1,241,513,984 padded params) these give **20.81 GiB**,
/// **13.87 GiB** and **18.50 GiB** per step respectively. They are all real
/// costs, but they are costs of three different things, and only the middle one
/// is a transmitted proof byte.
///
/// Scope: `TrainStepProof` does NOT implement [`ProofWire`], so there is no
/// whole-training-proof serializer and no total download figure. What is
/// measurable is the TIE, because `MasterTie.cast` is a [`CastProof`], which
/// does implement it — and the tie is the dominant term, not the only one.
///
/// So this does not take anybody's word for the layout: it serializes a
/// `CastProof` at two record counts and divides the difference. That also
/// cancels the container's length prefix and would expose a variable-width
/// encoding (`fixed_width == false`), which a hard-coded constant cannot.
///
/// # The probe records are DISTINCT, and that is load-bearing
///
/// Magnitudes are `u64::MAX - i` with an alternating sign, so:
/// * a **varint** encoder shows its worst case rather than its best, and
/// * a **run-length** encoder cannot collapse the sample.
///
/// The second half matters more than it looks. An earlier version used
/// `vec![identical_record; n]` — the single best input an RLE could receive.
/// Under RLE that gives `d1 == d2 == 0`, hence `bytes_per_record == 0` AND
/// `fixed_width == true`: the function would have reported "0 B/elem, fixed"
/// and every caller would have printed `0.00 GiB` with no flag raised. Hence
/// also the `bytes_per_record > 0` conjunct below — a zero marginal cost is
/// never a real measurement.
pub fn measured_cast_record_bytes<T: WireDyadic + Clone>(sample: T) -> MeasuredCastWire {
    // Since the packing the record is VARIABLE width — a varint magnitude costs
    // 1 byte at zero and 10 at `u64::MAX` — and the sign bitmap costs an EIGHTH
    // of a byte per record, which is not an integer. So "bytes per record" is no
    // longer a number this probe can honestly return. What it returns instead are
    // the two structural parts it CAN measure exactly, and a predicate saying the
    // resulting formula reproduces a real serialization at every count tried.
    let mk = |n: usize, mag: u64| -> usize {
        let p = CastProof::<B, T> {
            revealed: (0..n).map(|i| (i % 2 == 0, mag, sample.clone())).collect(),
            _marker: std::marker::PhantomData,
        };
        part_bytes(&p)
    };
    let container_overhead = mk(0, 0);
    // One record at magnitude 0: container + 1 bitmap byte + 1 varint byte + the
    // dyadic target. Everything but the target is known, so the target falls out.
    let dyadic_bytes = mk(1, 0).saturating_sub(container_overhead + 2);
    let mut m = MeasuredCastWire {
        container_overhead,
        dyadic_bytes,
        exact: false,
        fs_record_bytes: crate::reveal_record::reveal_record_len::<T>(),
    };
    // The predicate that makes every projection built on this probe legitimate:
    // the formula must reproduce the serializer BYTE FOR BYTE, at counts that
    // straddle the bitmap's byte boundary and at both ends of the varint range.
    // A previous version of this probe asserted integrality of a per-record
    // constant instead, which the bitmap's eighth-of-a-byte quietly falsified.
    m.exact = dyadic_bytes > 0
        && [0usize, 1, 7, 8, 9, 1000, 1025]
            .iter()
            .all(|&n| m.cast_bytes_at(n, 1) == mk(n, 0) && m.max_cast_bytes(n) == mk(n, u64::MAX));
    m
}

/// What [`measured_cast_record_bytes`] observed. Every field is MEASURED.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeasuredCastWire {
    /// Bytes the container costs regardless of record count (the length prefix).
    pub container_overhead: usize,
    /// Bytes of the fixed-width dyadic target inside a record — the only part of
    /// a packed record that is still a constant.
    pub dyadic_bytes: usize,
    /// Whether the formula below reproduces a real serialization EXACTLY, at
    /// counts straddling the sign bitmap's byte boundary and at both ends of the
    /// varint range. If this is false, no projection built on this probe is
    /// legitimate.
    pub exact: bool,
    /// [`crate::reveal_record::reveal_record_len`], for the side-by-side. NOT a wire cost.
    pub fs_record_bytes: usize,
}

impl MeasuredCastWire {
    /// Cheapest possible record: one bitmap bit, a one-byte varint, the target.
    pub fn min_bytes_per_record(&self) -> f64 {
        0.125 + 1.0 + self.dyadic_bytes as f64
    }
    /// Dearest possible record: a ten-byte varint. Not reachable by an honest
    /// prover — a revealed magnitude is a field element's and so is `< p` — which
    /// is what makes it a true upper bound rather than a typical figure.
    pub fn max_bytes_per_record(&self) -> f64 {
        0.125 + 10.0 + self.dyadic_bytes as f64
    }

    /// How much a figure computed with the Fiat–Shamir constant overstates the
    /// wire, at worst — i.e. even against the dearest possible record.
    pub fn fs_over_wire(&self) -> f64 {
        self.fs_record_bytes as f64 / self.max_bytes_per_record()
    }

    /// Bytes of a `CastProof` holding `n` records whose magnitudes all need
    /// `varint_bytes` each — WITHOUT allocating it.
    ///
    /// The reason this exists rather than callers using [`part_bytes`]: at real
    /// 1B dims the tied-embedding tie holds 268 M records, so serializing it
    /// merely to learn its length allocates a transient multi-GiB `Vec<u8>` — at
    /// the exact moment the prover is at peak RSS, in a harness whose job is to
    /// MEASURE peak RSS. An instrument that changes the quantity it reports by
    /// gigabytes is not an instrument.
    ///
    /// Since the packing there is no single answer, so the caller must supply the
    /// magnitude width it is claiming. [`Self::max_cast_bytes`] is the safe
    /// choice for a budget; a census of real magnitudes is the honest choice for
    /// a headline.
    pub fn cast_bytes_at(&self, n: usize, varint_bytes: usize) -> usize {
        self.container_overhead + n.div_ceil(8) + n * (varint_bytes + self.dyadic_bytes)
    }

    /// An upper bound no honest proof can exceed.
    pub fn max_cast_bytes(&self, n: usize) -> usize {
        self.cast_bytes_at(n, 10)
    }
}


// ---------------------------------------------------------------------------
// THE TRAINING BACKWARD, this crate's half
// ---------------------------------------------------------------------------
//
// `TrainStepProof` lives in `zkml-proto` and so do nine of the types under it;
// the orphan rule puts those impls in `zkml_proto::train_wire`. The fifteen
// below are the ones defined HERE, so they must live HERE — and putting them
// next to the inference codec is what keeps one wire vocabulary rather than two.
//
// The rules are the inference codec's, unchanged, and they are what make the
// encoding INJECTIVE:
//
//   * every field is written in declaration order, so the decoder's reads are a
//     transcription of the struct;
//   * `Vec` is `put_len` + elements, and `Reader::read_len` refuses a prefix
//     longer than the bytes remaining, so a forged length is an `Err` and never
//     an allocation;
//   * `Option` is a `0`/`1` tag and `Reader::opt` refuses any other byte;
//   * every field element goes through `get_b`, which refuses a limb `>= p` —
//     without that, `k` and `k + p` would be two byte strings for one proof.
//
// METERING FIELDS DO NOT CROSS, for the reason `CastReduceProof::reveal_bytes`
// does not: `reveal_bytes`, `rope_host_bytes` and `master_tie_bytes` are
// prover-declared counters that no verifier reads, so encoding them would put
// bytes on the wire that can be flipped with no effect on the verdict. They
// decode to zero and stay available in memory to whatever benchmark computed
// them.

impl ProofWire for crate::hash_pcs::LigeroCommitment {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_arr32(w, &self.root);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        // **THE HIDING BIT IS NOT ON THIS WIRE, AND MUST NOT BE.** Every
        // `LigeroCommitment` that crosses here is an INTERMEDIATE of the proof —
        // the SiLU anchor, the LogUp helper columns, the committed
        // requant/wide-exp/cast columns. A pad width read off the proof would be a
        // prover-chosen shape the verifier merely believes, which is the defect
        // class this repo has found ten times over. The two classes an auditor CAN
        // derive (`HidingPolicy::WEIGHTS`, `HidingPolicy::X0`) are rebuilt from the
        // statement in `verifier_boundary` and never decoded.
        //
        // So this decodes as `open`, and THAT IS NOT A CLAIM THAT THE COMMITMENT
        // IS OPEN — it is the absence of a claim. A consumer whose family hides
        // (`logup_ftree_verify::multiplicity_hides`,
        // `committed_wide_exp::sm_n_vars`) must THROW THIS BIT AWAY and rebuild
        // the commitment at the class it derives from the statement, exactly as
        // `verifier_boundary` does for the weights and for `x0`; comparing
        // against what is decoded here would refuse every honest hiding proof the
        // moment it crossed a file. See `HidingPolicy`'s "there is no activation
        // bit ON THIS TYPE".
        Ok(crate::hash_pcs::LigeroCommitment::open(r.arr32()?))
    }
}

impl ProofWire for crate::sumcheck_ext::BatchInstancesExtProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.round_polys.len());
        for rp in &self.round_polys {
            put_round(w, rp);
        }
        put_es(w, &self.f_finals);
        put_es(w, &self.g_finals);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::sumcheck_ext::BatchInstancesExtProof {
            round_polys: r.vec(get_round::<3>)?,
            f_finals: get_es(r)?,
            g_finals: get_es(r)?,
        })
    }
}

impl ProofWire for crate::stark::attn::ext::MatmulVirtualProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.a_final);
        put_e(w, self.b_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::attn::ext::MatmulVirtualProofExt {
            sumcheck: SumcheckExtProof::get(r)?,
            a_final: get_e(r)?,
            b_final: get_e(r)?,
        })
    }
}

impl ProofWire for crate::stark::attn::ext::BatchTwoProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.f_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::attn::ext::BatchTwoProofExt {
            sumcheck: SumcheckExtProof::get(r)?,
            f_final: get_e(r)?,
        })
    }
}

impl ProofWire for crate::stark::attn::ext::BatchNMultiProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::attn::ext::BatchNMultiProofExt {
            batch: crate::sumcheck_ext::BatchInstancesExtProof::get(r)?,
        })
    }
}

impl ProofWire for crate::hadamard::ChainedHadamardProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck_proof.put(w);
        put_e(w, self.a_final_eval);
        put_e(w, self.b_final_eval);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::hadamard::ChainedHadamardProofExt {
            sumcheck_proof: Sumcheck3ExtProof::get(r)?,
            a_final_eval: get_e(r)?,
            b_final_eval: get_e(r)?,
        })
    }
}

impl ProofWire for crate::resident::reduce::MatmulBtReduceProof {
    // Masked gather DS (11.6 (h), E-17): `mu_t`, the rounds, the activation final; no weight final.
    fn put(&self, w: &mut Vec<u8>) {
        if let Some(m) = self.mu_t {
            put_e(w, m);
        }
        self.sumcheck.put(w);
        put_e(w, self.grad_out_final);
        if self.mu_t.is_none() {
            put_e(w, self.w_final);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        // Masked (E-17): mu_t, the rounds, the activation final; no weight final.
        let mu_t = if masked_weights() { Some(get_e(r)?) } else { None };
        let sumcheck = SumcheckExtProof::get(r)?;
        let grad_out_final = get_e(r)?;
        let w_final = if mu_t.is_some() { <E as ark_ff::Zero>::zero() } else { get_e(r)? };
        Ok(crate::resident::reduce::MatmulBtReduceProof { sumcheck, grad_out_final, w_final, mu_t })
    }
}

impl ProofWire for crate::stark::train::ext::SgdUpdateProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        put_e(w, self.grad_w_at);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::train::ext::SgdUpdateProofExt { grad_w_at: get_e(r)? })
    }
}

impl ProofWire for crate::stark::train::ext::BackwardMatmulProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.matmul.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::train::ext::BackwardMatmulProofExt {
            matmul: crate::stark::attn::ext::MatmulVirtualProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::stark::train::ext::CeGradProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        put_e(w, self.onehot_at);
        self.requant.put(w);
        self.wide_exp.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::train::ext::CeGradProofExt {
            onehot_at: get_e(r)?,
            requant: SoftmaxRequantProofExt::get(r)?,
            wide_exp: WideExpMatrixProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::stark::train::ext::DsiluProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.hadamard.put(w);
        self.lookup.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::train::ext::DsiluProofExt {
            hadamard: crate::hadamard::ChainedHadamardProofExt::get(r)?,
            lookup: ChainedLookupProof::get(r)?,
        })
    }
}

impl ProofWire for crate::stark::train::ext::DmulProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.had_a.put(w);
        self.had_b.put(w);
        self.gh_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::train::ext::DmulProofExt {
            had_a: crate::hadamard::ChainedHadamardProofExt::get(r)?,
            had_b: crate::hadamard::ChainedHadamardProofExt::get(r)?,
            gh_batch: crate::stark::attn::ext::BatchTwoProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::stark::train::ext::DsoftmaxProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        put_bs(w, &self.dot);
        put_e(w, self.t1);
        self.term1_3.put(w);
        put_e(w, self.p_final_1);
        put_e(w, self.gp_final_1);
        self.term2.put(w);
        put_e(w, self.p_final_2);
        self.dot3.put(w);
        put_e(w, self.p_final_d);
        put_e(w, self.gp_final_d);
        self.pgp_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::train::ext::DsoftmaxProofExt {
            dot: get_bs(r)?,
            t1: get_e(r)?,
            term1_3: Sumcheck3ExtProof::get(r)?,
            p_final_1: get_e(r)?,
            gp_final_1: get_e(r)?,
            term2: SumcheckExtProof::get(r)?,
            p_final_2: get_e(r)?,
            dot3: Sumcheck3ExtProof::get(r)?,
            p_final_d: get_e(r)?,
            gp_final_d: get_e(r)?,
            pgp_batch: crate::stark::attn::ext::BatchNMultiProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::drmsnorm::DrmsNormMatrixProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        put_bs(w, &self.sum_sq);
        wire::put_len(w, self.r_magnitude.len());
        for m in &self.r_magnitude {
            wire::put_u64(w, *m);
        }
        put_bs(w, &self.dot);
        put_e(w, self.t1);
        self.sumsq3.put(w);
        put_e(w, self.x_final_ss);
        self.dot3.put(w);
        put_e(w, self.gn_final_dot);
        put_e(w, self.x_final_dot);
        self.t1_sumcheck.put(w);
        put_e(w, self.gn_final_t1);
        self.t2_sumcheck.put(w);
        put_e(w, self.x_final_t2);
        self.gnx_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::drmsnorm::DrmsNormMatrixProofExt {
            sum_sq: get_bs(r)?,
            // NOT a field element: `r_magnitude` is the rsqrt certificate's
            // integer magnitude and the verifier compares it as an integer, so
            // there is no canonical-limb rule to apply and every `u64` is a
            // legal value of this field.
            r_magnitude: r.vec(|r| r.u64())?,
            dot: get_bs(r)?,
            t1: get_e(r)?,
            sumsq3: Sumcheck3ExtProof::get(r)?,
            x_final_ss: get_e(r)?,
            dot3: Sumcheck3ExtProof::get(r)?,
            gn_final_dot: get_e(r)?,
            x_final_dot: get_e(r)?,
            t1_sumcheck: SumcheckExtProof::get(r)?,
            gn_final_t1: get_e(r)?,
            t2_sumcheck: SumcheckExtProof::get(r)?,
            x_final_t2: get_e(r)?,
            gnx_batch: crate::stark::attn::ext::BatchNMultiProofExt::get(r)?,
        })
    }
}

impl ProofWire for crate::stark::attn::backward_ext::AttnSoftmaxFwdCloseProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.requant.put(w);
        self.wide_exp.put(w);
        self.qk_matmul.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::stark::attn::backward_ext::AttnSoftmaxFwdCloseProofExt {
            requant: SoftmaxRequantProofExt::get(r)?,
            wide_exp: WideExpMatrixProofExt::get(r)?,
            qk_matmul: crate::stark::attn::ext::MatmulVirtualProofExt::get(r)?,
        })
    }
}

/// Tamper map of a private v4 file: field offsets, then the fields not found.
#[cfg(any(test, feature = "test-support"))]
pub fn private_v4_tamper_map(path: &str) -> Result<(Vec<(String, u64)>, Vec<String>), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (sec, end) = crate::skel::read_section_file(path).map_err(|e| e.to_string())?;
    let end = usize::try_from(end).map_err(|e| e.to_string())?;
    if !masked_weights() {
        return Err("decode needs the masked layout (msc_ds::begin or the private profile)".into());
    }
    let (_, sp) = open_proof_file_bounded(path, Some(end as u64)).map_err(|e| e.to_string())?;
    // Search the proof payload only: the statement before it may repeat a value.
    let slen = bytes.get(12..20).map(|b| u64::from_le_bytes(b.try_into().expect("8 B")) as usize).unwrap_or(0);
    let p0 = (28 + slen).min(end);
    let found = std::cell::RefCell::new((Vec::new(), Vec::new()));
    let at = |name: &str, needle: Vec<u8>, lo: usize, hi: usize, shift: i64| {
        let hay = &bytes[lo..hi];
        let hits: Vec<usize> = hay.windows(needle.len()).enumerate().filter(|(_, w)| *w == needle.as_slice()).map(|(i, _)| i).take(2).collect();
        let mut f = found.borrow_mut();
        match hits.as_slice() {
            [i] => f.0.push((name.to_string(), ((lo + i) as i64 + shift) as u64)),
            _ => f.1.push(format!("{name}: {} hits", hits.len())),
        }
    };
    let miss = |w: String| found.borrow_mut().1.push(w);
    let e = |x: E| {
        let mut b = Vec::new();
        put_e(&mut b, x);
        b
    };
    let p = &sp.proof;
    let h = &p.head;
    if let Some(m) = h.mu_t {
        at("head.unembed.mu_t", e(m), p0, end, 0);
    }
    if let Some(r0) = h.unembed.round_polys.first() {
        at("head.unembed.round0", e(r0[0]), p0, end, 0);
    }
    at("head.normed_final", e(h.normed_final), p0, end, 0);
    at("head.logits_final", e(h.logits_final), p0, end, 0);
    if let Some(c) = &h.logit_rows_c {
        // root (32) ++ max (u64 len ++ 8 R) ++ rho_at.
        let back = 32 + 8 + 8 * c.max.len() as i64;
        at("logit.root", e(c.rho_at), p0, end, -back);
        at("logit.rho_at", e(c.rho_at), p0, end, 0);
        at("logit.xi_at", e(c.xi_at), p0, end, 0);
        at("logit.limb_m_comm", e(c.shared.tab[0].root_p), p0, end, -32);
        at("logit.limb_m_at0", e(c.shared.m_at[0]), p0, end, 0);
        at("logit.limb_m_at1", e(c.shared.m_at[1]), p0, end, 0);
    }
    if let (Some(root), Some(range)) = (p.rowscale_root, p.rowscale_range.as_ref()) {
        let mut n = vec![1u8];
        n.extend_from_slice(&root);
        wire::put_vec(&mut n, &p.rowscale_fracs, |w, &v| wire::put_u32(w, v));
        at("rowscale.root", n, p0, end, 1);
        at("rowscale.range_m_comm", e(range.wit.root_p), p0, end, -32);
        at("rowscale.range_m_at", e(range.m_at), p0, end, 0);
        at("rowscale.range_wit_root_p", e(range.wit.root_p), p0, end, 0);
    }
    // x0_claim follows the row-scale section and x0_open on the wire.
    let rs_at = found.borrow().0.iter().find(|x| x.0 == "rowscale.root").map_or(p0, |x| x.1 as usize);
    at("x0_claim.value", e(p.x0_claim.value), rs_at, end, 0);
    if let crate::embed_scatter::EmbedGatherProof::Public { bt, .. } = &p.embed_gather {
        if let Some(m) = bt.mu_t {
            at("embed.mu_t", e(m), p0, end, 0);
        }
        at("embed.grad_out_final", e(bt.grad_out_final), p0, end, 0);
    }
    if let Some(l0) = sp.layer(0) {
        let mm = &l0.mlp.mlp;
        for (n, x) in [("layer0.down", &mm.down), ("layer0.gate", &mm.gate_mm), ("layer0.up", &mm.up_mm)] {
            if let Some(m) = x.mu_t {
                at(&format!("{n}.mu_t"), e(m), p0, end, 0);
            }
            at(&format!("{n}.a_final"), e(x.a_final), p0, end, 0);
        }
        if let (Some(h0), Some(k0)) = (l0.attn.heads.first(), l0.attn.kv.first()) {
            for (n, x) in [("layer0.wo0", &h0.wo_mm), ("layer0.wq0", &h0.q_mm), ("layer0.wk0", &k0.k_mm), ("layer0.wv0", &k0.v_mm)] {
                if let Some(m) = x.mu_t {
                    at(&format!("{n}.mu_t"), e(m), p0, end, 0);
                }
            }
        }
    }
    // Container 8 in mode 7: the layer mask roots, then the O_end roots.
    let mut r = Reader::new(&sec);
    let head_ok = r.u32().ok() == Some(crate::skel::v4v::FORMAT_V4);
    let count = r.u64().unwrap_or(0);
    let _ = r.take(2);
    for l in 0..count {
        if !head_ok || r.u32().ok() != Some(l as u32) || r.u32().is_err() {
            miss(format!("section entry {l}"));
            break;
        }
        match crate::skel::full::get_full_v4_body_m(&mut r, true) {
            Ok(s) => {
                if let Some(m) = s.c2p.and_then(|c| c.mask_root) {
                    at(&format!("layer{l}.mask_root"), m.to_vec(), end, end + sec.len(), 0);
                }
            }
            Err(_) => miss(format!("section entry {l} body")),
        }
    }
    if let (Ok(_), Ok(_), Ok(mask)) = (r.arr32(), r.arr32(), r.arr32()) {
        at("o_end.mask_root", mask.to_vec(), end, end + sec.len(), 0);
    }
    Ok(found.into_inner())
}

#[cfg(test)]
mod spill_unique_tests {
    use super::LayerSpill;
    use std::os::unix::fs::FileExt;

    #[test]
    fn two_spills_in_one_dir_keep_their_own_bytes() {
        let dir = std::env::temp_dir().join(format!("zkml-spill-uniq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let name = dir.join("zkml-layers-0.spill");
        let a = LayerSpill::create(&name).unwrap();
        let b = LayerSpill::create(&name).unwrap();
        assert_ne!(a.path(), b.path(), "2 spills must not share a file");
        a.f.write_all_at(&[0xAA; 64], 0).unwrap();
        b.f.write_all_at(&[0xBB; 64], 0).unwrap();
        let (mut ra, mut rb) = ([0u8; 64], [0u8; 64]);
        a.f.read_exact_at(&mut ra, 0).unwrap();
        b.f.read_exact_at(&mut rb, 0).unwrap();
        assert_eq!(ra, [0xAA; 64], "spill A lost its bytes");
        assert_eq!(rb, [0xBB; 64], "spill B lost its bytes");
        let (pa, pb) = (a.path().to_path_buf(), b.path().to_path_buf());
        drop(a);
        assert!(!pa.exists() && pb.exists(), "drop removes only its own file");
        drop(b);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
