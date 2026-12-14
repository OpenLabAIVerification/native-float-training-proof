//! Wire codecs for the field elements, PCS openings and proof components used
//! in training and inference. Each implementation pairs encoding with canonical
//! decoding over [`zkml_verifier::wire`]'s primitives.
//!
//! A decoded value still needs to pass its proof verifier.

use ark_ff::PrimeField;
use rayon::prelude::*;
use zkml_verifier::wire::{self, Reader, WireError};

use crate::bf16::Bf16;
use crate::cast::CastProof;
use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::hash_pcs::LigeroProofExt;
use crate::lookup::ChainedLookupProof;
use crate::matmul::EvalClaim;
use crate::resident::attn::sound::{AttnHalfProof, HeadProof, KvGroupProof};
use crate::resident::layer_sound::{LayerMlpProof, LayerProof};
use crate::resident::mlp::sound::MlpHalfProof;
use crate::resident::reduce::{
    BatchClaimsProof, CastReduceProof, HadamardReduceProof, LookupReduceProof, MatmulReduceProof,
    RowscaleReduceProof,
};
use crate::stark::attn::ext::GenRopeProofExt;
use crate::stark::requant_ext::SoftmaxRequantProofExt;
use crate::stark::wide_exp_ext::WideExpMatrixProofExt;
use crate::sumcheck_ext::{Sumcheck3ExtProof, SumcheckExtProof};

type B = Goldilocks;
type E = Goldilocks2;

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
    put_b(w, v.c0);
    put_b(w, v.c1);
}
pub fn get_e(r: &mut Reader<'_>) -> Result<E, WireError> {
    Ok(E::new(get_b(r)?, get_b(r)?))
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
pub(crate) fn mags_arm_bytes(mags: &[u64]) -> (usize, usize) {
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
    // It showed up: `full_zkp_training@12c5badc:docs/analysis/l16-profile.md` measures the leaf that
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
        // `full_zkp_training@12c5badc:docs/analysis/l16-profile.md` puts VERIFY at 867 s — the second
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
/// proof, and `full_zkp_training@12c5badc:docs/analysis/l16-profile.md` measures the encode that contains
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

impl ProofWire for SumcheckExtProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.round_polys.len());
        for rp in &self.round_polys {
            for e in rp {
                put_e(w, *e);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let round_polys = r.vec(|r| Ok([get_e(r)?, get_e(r)?, get_e(r)?]))?;
        Ok(SumcheckExtProof { round_polys })
    }
}

impl ProofWire for Sumcheck3ExtProof {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_len(w, self.round_polys.len());
        for rp in &self.round_polys {
            for e in rp {
                put_e(w, *e);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        let round_polys = r.vec(|r| Ok([get_e(r)?, get_e(r)?, get_e(r)?, get_e(r)?]))?;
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

/// Read `SHARED_ALPHA_INSTANCES` entries without a count prefix. The instance count is a property of
/// the PROTOCOL, and a prover that could write it could write `1` and ship the
/// `2^-97.5` argument a v24 verifier accepted.
pub(crate) fn get_instances<T: ProofWire>(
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
        let mut m_at = [crate::goldilocks::Goldilocks2::default();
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
        // 4.03 GB of it the fixed width (`full_zkp_training@8ce4b36f:cpu/docs/findings/sequence-flat-attention.md`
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
    /// (`full_zkp_training@12c5badc:docs/analysis/l16-profile.md` §12, `[PROOFCSV]`), and F1 leaves it the
    /// largest reference-shape bucket too (`full_zkp_training@8ce4b36f:cpu/docs/findings/sequence-flat-attention.md`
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
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(GenRopeProofExt { sumcheck: SumcheckExtProof::get(r)?, x_final: get_e(r)? })
    }
}

// ---------------------------------------------------------------------------
// resident::reduce
// ---------------------------------------------------------------------------

impl ProofWire for BatchClaimsProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.f_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(BatchClaimsProof { sumcheck: SumcheckExtProof::get(r)?, f_final: get_e(r)? })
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
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(HadamardReduceProof {
            sumcheck: Sumcheck3ExtProof::get(r)?,
            a_final: get_e(r)?,
            b_final: get_e(r)?,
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
        self.exhibit_join.put(w);
        self.down.put(w);
        self.up.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::resident::mlp::sound::HCommittedProof {
            fracs: r.vec(|r| r.u32())?,
            exhibit: r.vec(|r| Ok((r.u32()?, r.u8()? != 0, r.u64()?)))?,
            odd: (r.u32()?, r.u32()?, r.u8()? != 0, r.u64()?),
            exhibit_join: BatchClaimsProof::get(r)?,
            down: RowscaleReduceProof::get(r)?,
            up: RowscaleReduceProof::get(r)?,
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
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.a_final);
        put_e(w, self.b_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(MatmulReduceProof {
            sumcheck: SumcheckExtProof::get(r)?,
            a_final: get_e(r)?,
            b_final: get_e(r)?,
        })
    }
}

impl ProofWire for RowscaleReduceProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.u_final);
        put_e(w, self.x_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(RowscaleReduceProof {
            sumcheck: SumcheckExtProof::get(r)?,
            u_final: get_e(r)?,
            x_final: get_e(r)?,
        })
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
            wo_mm: MatmulReduceProof::get(r)?,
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
            q_mm: MatmulReduceProof::get(r)?,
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
            k_mm: MatmulReduceProof::get(r)?,
            v_batch: get_opt_pw(r)?,
            v_cast: CastReduceProof::<Fp8>::get(r)?,
            v_mm: MatmulReduceProof::get(r)?,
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
            down: MatmulReduceProof::get(r)?,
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
            gate_mm: MatmulReduceProof::get(r)?,
            gate_open: get_opt_pw(r)?,
            up_mm: MatmulReduceProof::get(r)?,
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

/// Bytes a minimal LEB128 encoding of `v` occupies (1 for zero).
pub fn leb_bytes(v: u64) -> usize {
    let bits = 64 - v.leading_zeros() as usize;
    bits.div_ceil(7).max(1)
}

/// Encoded size in bytes of one proof component.
pub fn part_bytes<T: ProofWire>(p: &T) -> usize {
    let mut w = Vec::new();
    p.put(&mut w);
    w.len()
}

pub fn proof_to_bytes_of(o: &LigeroProofExt) -> usize {
    part_bytes(o)
}

/// Measure the wire size of cast records for the training resource bench.
///
/// Measures the fixed part by serializing an empty and a one-record proof.
/// Checks the predicted sizes at sign bitmap boundaries and both ends of the
/// magnitude varint range.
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
// training and shared proof components
// ---------------------------------------------------------------------------
//
// The codec implementations for the training components defined in
// `zkml-proto` live in that crate's `train_wire` module. Both modules use
// the same canonical encoding rules.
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
            for e in rp {
                put_e(w, *e);
            }
        }
        put_es(w, &self.f_finals);
        put_es(w, &self.g_finals);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::sumcheck_ext::BatchInstancesExtProof {
            round_polys: r.vec(|r| Ok([get_e(r)?, get_e(r)?, get_e(r)?]))?,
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
    fn put(&self, w: &mut Vec<u8>) {
        self.sumcheck.put(w);
        put_e(w, self.grad_out_final);
        put_e(w, self.w_final);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(crate::resident::reduce::MatmulBtReduceProof {
            sumcheck: SumcheckExtProof::get(r)?,
            grad_out_final: get_e(r)?,
            w_final: get_e(r)?,
        })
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
