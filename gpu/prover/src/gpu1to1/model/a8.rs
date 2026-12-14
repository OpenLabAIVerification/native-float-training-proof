//! A8: ungated host models. They share no code with the pin oracles:
//! own Goldilocks arithmetic on `u64`/`u128`/`i128` with
//! explicit `wrapping_*` ops, so a debug laptop run and the release pin agree.
//! The tests compare each model with its oracle.
//!
//! `quantize_model` and `reembed_model` are the cast quantize host model. The
//! A2a, A2b and A2c models import them as an extra oracle.

use crate::fp8::Fp8Grid;

/// The Goldilocks prime `2^64 - 2^32 + 1`.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
const HALF_P: u64 = (P - 1) / 2;
const INV2: u64 = (P >> 1) + 1;

#[inline]
pub fn gl_add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

#[inline]
pub fn gl_mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

#[inline]
pub fn gl_neg(a: u64) -> u64 {
    let a = a % P;
    if a == 0 { 0 } else { P - a }
}

/// `2^e` in the field, `e` in `(-1024, 1024)` as the pin's cached `wide::pow2`;
/// `None` outside it (the pin asserts there).
pub fn pow2(e: i32) -> Option<u64> {
    if e <= -1024 || e >= 1024 {
        return None;
    }
    let (base, n) = if e >= 0 { (2u64, e as u32) } else { (INV2, e.unsigned_abs()) };
    let mut acc = 1u64;
    for _ in 0..n {
        acc = gl_mul(acc, base);
    }
    Some(acc)
}

/// Centred decode of `x * pow2_frac`: `(sign, |v|)` with `|v| <= (p-1)/2`;
/// `None` when `cap < 64` and `|v| >= 2^cap` (the pin's 62-bit cast cap).
pub fn decode_centred(x: u64, pow2_frac: u64, cap: u32) -> Option<(bool, u64)> {
    let t = gl_mul(x % P, pow2_frac);
    let (sign, mag) = if t <= HALF_P { (false, t) } else { (true, P - t) };
    if cap < 64 && mag >= (1u64 << cap) {
        return None;
    }
    Some((sign, mag))
}

// ---------------------------------------------------------------------------
// Cast quantize (FP8 E4M3-like, BF16), packing and re-embedding.
// ---------------------------------------------------------------------------

/// The two cast target formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QFmt {
    Fp8,
    Bf16,
}

/// Rounding geometry of one format (the pin's `dyadic::QParams` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QGeom {
    pub bias: i32,
    pub mant_bits: u32,
    pub exp_bits: u32,
    pub max_exp: u32,
    pub max_mant_field: u32,
    pub sat_mant: u64,
    pub sat_k: i32,
    pub has_subnormals: bool,
    pub ftz_exp: Option<i32>,
    /// Ties to even (the OCP448 grid) instead of ties away.
    pub ties_even: bool,
}

pub const FP8_GEOM: QGeom = QGeom {
    bias: 7,
    mant_bits: 3,
    exp_bits: 4,
    max_exp: 15,
    max_mant_field: 7,
    sat_mant: 15,
    sat_k: 5,
    has_subnormals: true,
    ftz_exp: None,
    ties_even: false,
};

/// FP8 on the OCP448 grid (statement v3): max 448 = 14 x 2^5, ties to even.
pub const FP8_OCP448_GEOM: QGeom = QGeom {
    bias: 7,
    mant_bits: 3,
    exp_bits: 4,
    max_exp: 15,
    max_mant_field: 6,
    sat_mant: 14,
    sat_k: 5,
    has_subnormals: true,
    ftz_exp: None,
    ties_even: true,
};

pub const BF16_GEOM: QGeom = QGeom {
    bias: 127,
    mant_bits: 7,
    exp_bits: 8,
    max_exp: 254,
    max_mant_field: 127,
    sat_mant: 255,
    sat_k: 120,
    has_subnormals: false,
    ftz_exp: Some(-14),
    ties_even: false,
};

impl QFmt {
    pub const fn geom(self) -> &'static QGeom {
        match self {
            QFmt::Fp8 => &FP8_GEOM,
            QFmt::Bf16 => &BF16_GEOM,
        }
    }
    /// The geometry on fp8 grid `g` (BF16 has one grid).
    pub const fn geom_on(self, g: Fp8Grid) -> &'static QGeom {
        match (self, g) {
            (QFmt::Fp8, Fp8Grid::Ocp448) => &FP8_OCP448_GEOM,
            _ => self.geom(),
        }
    }
    /// Width of the packed encoding: 8 (FP8) or 16 (BF16).
    pub const fn table_bits(self) -> u32 {
        match self {
            QFmt::Fp8 => 8,
            QFmt::Bf16 => 16,
        }
    }
}

#[inline]
fn top_bit(mag: u64) -> i32 {
    63 - mag.leading_zeros() as i32
}

/// Round half up of `num / 2^sh` (the pin's `dyadic::round_shr`).
#[inline]
pub fn round_shr_model(num: u128, sh: u32) -> u128 {
    match sh {
        0 => num,
        1..=127 => (num >> sh).wrapping_add((num >> (sh - 1)) & 1),
        128 => num >> 127,
        _ => 0,
    }
}

/// Round half to even of `num / 2^sh` (the pin's `dyadic::round_shr_even`).
#[inline]
pub fn round_shr_even_model(num: u128, sh: u32) -> u128 {
    if sh == 0 {
        return num;
    }
    if sh > 128 {
        return 0;
    }
    let (q, rem) = if sh == 128 { (0, num) } else { (num >> sh, num & ((1u128 << sh) - 1)) };
    let half = 1u128 << (sh - 1);
    if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
}

#[inline]
fn round_model(num: u128, sh: u32, g: &QGeom) -> u128 {
    if g.ties_even { round_shr_even_model(num, sh) } else { round_shr_model(num, sh) }
}

/// `mag_a * 2^e_a` against `mag_b * 2^e_b`, both magnitudes non-zero.
fn cmp_scaled(mag_a: u64, e_a: i32, mag_b: u64, e_b: i32) -> std::cmp::Ordering {
    let (ta, tb) = (top_bit(mag_a) + e_a, top_bit(mag_b) + e_b);
    if ta != tb {
        return ta.cmp(&tb);
    }
    let d = (e_a - e_b).unsigned_abs();
    if e_a >= e_b {
        ((mag_a as u128) << d).cmp(&(mag_b as u128))
    } else {
        (mag_a as u128).cmp(&((mag_b as u128) << d))
    }
}

/// `(exp_field, mant_field)` of `magnitude * 2^exp2`; `None` = +ZERO (zero or a
/// BF16 flush to zero). Same contract as the pin's `dyadic::quantize_fields`.
pub fn quantize_fields_model(magnitude: u64, exp2: i32, g: &QGeom) -> Option<(u32, u32)> {
    if magnitude == 0 {
        return None;
    }
    let l = top_bit(magnitude);
    let top = l + exp2;
    if let Some(ftz) = g.ftz_exp {
        if top < ftz {
            return None;
        }
    }
    if cmp_scaled(magnitude, exp2, g.sat_mant, g.sat_k) != std::cmp::Ordering::Less {
        return Some((g.max_exp, g.max_mant_field));
    }
    let one = 1u128 << g.mant_bits;
    if g.has_subnormals && top <= -g.bias {
        let se = exp2 + g.mant_bits as i32 + g.bias - 1;
        let mant = if se >= 0 {
            (magnitude as u128) << se as u32
        } else {
            round_model(magnitude as u128, se.unsigned_abs(), g)
        };
        return Some(if mant >= one { (1, 0) } else { (0, mant as u32) });
    }
    let mut e = top + g.bias;
    let frac = ((magnitude - (1u64 << l)) as u128) << g.mant_bits;
    let mut mant = round_model(frac, l as u32, g);
    if mant >= one {
        e += 1;
        if e > g.max_exp as i32 {
            return Some((g.max_exp, g.max_mant_field));
        }
        mant = 0;
    }
    Some((e as u32, mant as u32))
}

/// Packed bits of `fields` with `sign` (FP8 in the low 8 bits).
#[inline]
pub fn pack_bits(fmt: QFmt, sign: bool, exp_field: u32, mant_field: u32) -> u16 {
    let g = fmt.geom();
    let s = (sign as u32) << (g.exp_bits + g.mant_bits);
    let e = (exp_field & ((1 << g.exp_bits) - 1)) << g.mant_bits;
    (s | e | (mant_field & ((1 << g.mant_bits) - 1))) as u16
}

/// THE cast quantize model: the packed bits of `T::quantize_dyadic(sign,
/// magnitude, exp2)` for `T` = `Fp8` (low 8 bits) or `Bf16`. A collapse to zero
/// drops the sign, a subnormal keeps it, as the pin.
pub fn quantize_model(fmt: QFmt, sign: bool, magnitude: u64, exp2: i32) -> u16 {
    quantize_model_on(fmt, Fp8Grid::Pierre480, sign, magnitude, exp2)
}

/// [`quantize_model`] on fp8 grid `g`.
pub fn quantize_model_on(fmt: QFmt, g: Fp8Grid, sign: bool, magnitude: u64, exp2: i32) -> u16 {
    match quantize_fields_model(magnitude, exp2, fmt.geom_on(g)) {
        None => 0,
        Some((e, m)) => pack_bits(fmt, sign, e, m),
    }
}

/// The `fmt` code of `zkml_1to1_a8_cast` (`cuda/1to1/a8_cast.cu`).
pub const fn dev_fmt(fmt: QFmt, g: Fp8Grid) -> i32 {
    match (fmt, g) {
        (QFmt::Fp8, Fp8Grid::Pierre480) => 0,
        (QFmt::Bf16, _) => 1,
        (QFmt::Fp8, Fp8Grid::Ocp448) => 2,
    }
}

/// `(sign, mantissa_int, k)` of packed `bits` (the pin's `from_bits` + `dyadic`).
pub fn unpack_dyadic(fmt: QFmt, bits: u16) -> (bool, u32, i32) {
    let b = bits as u32;
    match fmt {
        QFmt::Fp8 => {
            let (s, e, m) = ((b >> 7) & 1 == 1, (b >> 3) & 0xF, b & 0x7);
            if e == 0 { (s, m, -9) } else { (s, 8 + m, e as i32 - 10) }
        }
        QFmt::Bf16 => {
            let (s, e, m) = ((b >> 15) & 1 == 1, (b >> 7) & 0xFF, b & 0x7F);
            if e == 0 && m == 0 {
                (s, 0, -13)
            } else if e == 0 {
                (s, m, -133)
            } else {
                (s, 128 + m, e as i32 - 134)
            }
        }
    }
}

/// Canonical Goldilocks embedding of packed `bits` (`v.to_field::<B>()`).
pub fn reembed_model(fmt: QFmt, bits: u16) -> u64 {
    let (s, m, k) = unpack_dyadic(fmt, bits);
    // k is in [-133, 121] for both formats, inside pow2's range.
    let v = gl_mul(m as u64, pow2(k).unwrap_or(0));
    if s { gl_neg(v) } else { v }
}

/// The embedding table of all `2^table_bits` packed patterns.
pub fn reembed_table_model(fmt: QFmt) -> Vec<u64> {
    (0..1u32 << fmt.table_bits()).map(|b| reembed_model(fmt, b as u16)).collect()
}

/// `cast_values_scaled_checked` + re-embed: per element the 62-bit decode at
/// `2^wide_frac`, then `quantize_model` at `-target_frac`. `Err(i)` = lowest
/// bad index (or `usize::MAX` if `wide_frac` is outside `pow2`'s range).
pub fn cast_model(fmt: QFmt, vals: &[u64], wide_frac: u32, target_frac: u32) -> Result<(Vec<u16>, Vec<u64>), usize> {
    cast_model_on(fmt, Fp8Grid::Pierre480, vals, wide_frac, target_frac)
}

/// [`cast_model`] on fp8 grid `g`.
pub fn cast_model_on(
    fmt: QFmt,
    g: Fp8Grid,
    vals: &[u64],
    wide_frac: u32,
    target_frac: u32,
) -> Result<(Vec<u16>, Vec<u64>), usize> {
    let p2 = pow2(i32::try_from(wide_frac).map_err(|_| usize::MAX)?).ok_or(usize::MAX)?;
    let exp2 = (target_frac as i32).wrapping_neg();
    let mut bits = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        let (s, m) = decode_centred(v, p2, 62).ok_or(i)?;
        bits.push(quantize_model_on(fmt, g, s, m, exp2));
    }
    let re = bits.iter().map(|&b| reembed_model(fmt, b)).collect();
    Ok((bits, re))
}

// ---------------------------------------------------------------------------
// Wide-exp: per-row centred decode, row max, delta, digit-table chain.
// ---------------------------------------------------------------------------

/// The 4 fields of `WideExpConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WexpCfg {
    pub digit_bits: u32,
    pub num_digits: u32,
    pub frac_bits: u32,
    pub out_frac_bits: u32,
}

/// Why a wide-exp model call refuses (the pin panics on each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WexpErr {
    /// `delta` over `2^(num_digits * digit_bits)` in a narrow config.
    Capacity { index: usize },
    /// A shape or config the pin asserts on.
    Shape(&'static str),
}

/// `exp_fixed_from_delta` on a flat table `t[j * 2^digit_bits + d]`.
pub fn exp_chain_model(delta: u64, c: &WexpCfg, t: &[u64]) -> Result<u64, WexpErr> {
    let db = c.digit_bits;
    if db == 0 || db > 63 || c.out_frac_bits >= 64 {
        return Err(WexpErr::Shape("wide-exp chain config"));
    }
    let (w, mask, shift) = (1usize << db, (1u64 << db) - 1, c.out_frac_bits);
    let mut acc: u128 = 1u128 << shift;
    for j in 0..c.num_digits as usize {
        let sh = j as u32 * db;
        let d = if sh >= 64 { 0 } else { (delta >> sh) & mask };
        let e = *t.get(j * w + d as usize).ok_or(WexpErr::Shape("wide-exp table"))?;
        acc = acc.wrapping_mul(e as u128) >> shift;
    }
    Ok(acc as u64)
}

/// The pin's wide-exp host body: `dec` is the `cfg` argument (decode and the
/// capacity assert), `chain` is `tables.cfg` (the fold). Output canonical.
pub fn wexp_model(
    scaled: &[u64],
    rows: usize,
    cols: usize,
    dec: &WexpCfg,
    chain: &WexpCfg,
    t: &[u64],
) -> Result<Vec<u64>, WexpErr> {
    if rows.checked_mul(cols) != Some(scaled.len()) {
        return Err(WexpErr::Shape("wide-exp shape"));
    }
    let p2 = pow2(dec.frac_bits as i32).ok_or(WexpErr::Shape("wide-exp frac"))?;
    let cap = dec.num_digits.wrapping_mul(dec.digit_bits);
    let mut out = Vec::with_capacity(scaled.len());
    for r in 0..rows {
        let row = &scaled[r * cols..(r + 1) * cols];
        let ints: Vec<i128> = row
            .iter()
            .map(|&s| {
                let (sg, m) = decode_centred(s, p2, 64).unwrap_or((false, 0));
                if sg { -(m as i128) } else { m as i128 }
            })
            .collect();
        let Some(&max) = ints.iter().max() else { continue };
        for (c, &m) in ints.iter().enumerate() {
            let delta = max.wrapping_sub(m) as u64;
            if cap < 64 && delta >= (1u64 << cap) {
                return Err(WexpErr::Capacity { index: r * cols + c });
            }
            out.push(exp_chain_model(delta, chain, t)? % P);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// RoPE: y[k] = c[k] * x[k] + s[k] * x[k ^ 1].
// ---------------------------------------------------------------------------

/// `rope_apply_tables` on canonical limbs. `cols` must be even (pairs per row).
pub fn rope_model(x: &[u64], c: &[u64], s: &[u64], cols: usize) -> Option<Vec<u64>> {
    if cols < 2 || cols % 2 != 0 || x.len() % cols != 0 || c.len() != x.len() || s.len() != x.len() {
        return None;
    }
    Some((0..x.len()).map(|k| gl_add(gl_mul(c[k], x[k]), gl_mul(s[k], x[k ^ 1]))).collect())
}

// ---------------------------------------------------------------------------
// Head tie, operand row L1 norm, gather operand, residual, num_int.
// ---------------------------------------------------------------------------

/// GF(p^2) as `(c0, c1)` with `X^2 = 7`, canonical limbs.
pub type Gl2 = (u64, u64);

pub fn gl2_add(a: Gl2, b: Gl2) -> Gl2 {
    (gl_add(a.0, b.0), gl_add(a.1, b.1))
}

pub fn gl2_mul(a: Gl2, b: Gl2) -> Gl2 {
    let c0 = gl_add(gl_mul(a.0, b.0), gl_mul(7, gl_mul(a.1, b.1)));
    let c1 = gl_add(gl_mul(a.0, b.1), gl_mul(a.1, b.0));
    (c0, c1)
}

/// `eq` table by doubling: bit `j` of the index is `point[j]`.
pub fn eq_model(point: &[Gl2]) -> Vec<Gl2> {
    let mut t = vec![(1u64, 0u64)];
    for &r in point {
        let one_minus = (gl_add(1, gl_neg(r.0)), gl_neg(r.1));
        let mut next: Vec<Gl2> = t.iter().map(|&e| gl2_mul(e, one_minus)).collect();
        next.extend(t.iter().map(|&e| gl2_mul(e, r)));
        t = next;
    }
    t
}

/// Per row `sum_j eq(r_v)[j] * row[j]`; `None` on a bad shape.
pub fn tie_model(logits: &[u64], r_v: &[Gl2], s: usize, vocab: usize) -> Option<Vec<Gl2>> {
    if s == 0 || vocab != 1usize.checked_shl(r_v.len() as u32)? || s.checked_mul(vocab)? != logits.len() {
        return None;
    }
    let eq = eq_model(r_v);
    Some(
        logits
            .chunks_exact(vocab)
            .map(|row| row.iter().zip(&eq).fold((0, 0), |acc, (&x, &e)| gl2_add(acc, gl2_mul(e, (x % P, 0)))))
            .collect(),
    )
}

/// `f[ids[i]] += eq(r_i)[i]` over a zero table of `2^nv`; `None` on a bad id.
pub fn gather_model(ids: &[usize], r_i: &[Gl2], n_vocab_vars: usize) -> Option<Vec<Gl2>> {
    let eq = eq_model(r_i);
    if eq.len() != ids.len() || n_vocab_vars >= 40 {
        return None;
    }
    let mut f = vec![(0u64, 0u64); 1usize << n_vocab_vars];
    for (i, &t) in ids.iter().enumerate() {
        let slot = f.get_mut(t)?;
        *slot = gl2_add(*slot, eq[i]);
    }
    Some(f)
}

pub fn residual_model(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(&x, &y)| gl_add(x % P, y % P)).collect())
}

/// `dyadic_ints`: signed exact integers at `frac`; `Err(index)` of the lowest
/// element over the 62-bit cap.
pub fn num_int_model(v: &[u64], frac: u32) -> Result<Vec<i128>, usize> {
    let p2 = pow2(i32::try_from(frac).unwrap_or(i32::MAX)).ok_or(usize::MAX)?;
    let mut out = Vec::with_capacity(v.len());
    for (i, &x) in v.iter().enumerate() {
        let (sign, mag) = decode_centred(x, p2, 62).ok_or(i)?;
        out.push(if sign { -(mag as i128) } else { mag as i128 });
    }
    Ok(out)
}

/// `operand_reading` on packed fp8 bits, release semantics written out: the
/// shift is `e mod 128` for `e > 0` (else 0) and the row sums wrap. Returns
/// `(max_mag, row_l1)`; `None` when a nonzero element has no block frac.
pub fn opedge_model(
    bits: &[u8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> Option<(u128, u128)> {
    let (mut max_m, mut max_l1, mut l1) = (0u128, 0u128, 0u128);
    for (i, &b) in bits.iter().enumerate() {
        let (_, m, k) = unpack_dyadic(QFmt::Fp8, b as u16);
        if m != 0 {
            let f = *fracs.get(i.checked_div(block)?)?;
            let e = operand_frac as i64 + k as i64 - (tensor_frac as i64 - f as i64);
            let sh = if e > 0 { (e & 127) as u32 } else { 0 };
            let mag = (m as u128) << sh;
            max_m = max_m.max(mag);
            l1 = l1.wrapping_add(mag);
        }
        if contract > 0 && (i + 1) % contract == 0 {
            max_l1 = max_l1.max(l1);
            l1 = 0;
        }
    }
    Some((max_m, max_l1.max(l1)))
}

/// The OCP448 quantize sweep `(sign, magnitude, exp2)`: each of the 256 codes
/// at 5 scalings, each midpoint of adjacent codes (both signs) and +-1 ulp at 4
/// offsets, the named edges, the shift tails and a dense grid.
#[cfg(test)]
pub(crate) fn fp8_ocp448_sweep() -> Vec<(bool, u64, i32)> {
    let mut v = Vec::new();
    for c in 0..256u16 {
        let (s, m, k) = unpack_dyadic(QFmt::Fp8, c);
        for j in [0u32, 1, 5, 20, 40] {
            v.push((s, (m as u64) << j, k - j as i32));
        }
    }
    for c in 0..127u16 {
        let (_, m0, k0) = unpack_dyadic(QFmt::Fp8, c);
        let (_, m1, k1) = unpack_dyadic(QFmt::Fp8, c + 1);
        // (v0 + v1) / 2 = mid * 2^-21.
        let mid = ((m0 as u64) << (k0 + 20)) + ((m1 as u64) << (k1 + 20));
        for s in [false, true] {
            v.push((s, mid, -21));
            for j in [0u32, 3, 10, 30] {
                v.push((s, (mid << j) - 1, -21 - j as i32));
                v.push((s, (mid << j) + 1, -21 - j as i32));
            }
        }
    }
    let named: [(u64, i32); 22] = [
        (448, 0),
        ((464 << 21) - 1, -21),
        ((464 << 40) - 1, -40),
        (464, 0),
        ((464 << 21) + 1, -21),
        (480, 0),
        (1, 20),
        (1, -9),
        (1, -10),
        (3, -10),
        ((1 << 20) - 1, -30),
        ((1 << 20) + 1, -30),
        (15, -10),
        (13, -10),
        (0, 0),
        (0, -5),
        (u64::MAX, -136),
        (u64::MAX, -137),
        (1 << 63, -137),
        (u64::MAX, -138),
        (u64::MAX >> 2, 0),
        (1, 100),
    ];
    for (m, e) in named {
        v.push((false, m, e));
        v.push((true, m, e));
    }
    for m in 0..=2048u64 {
        for e in -24..=12 {
            v.push((false, m, e));
            v.push((true, m, e));
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::dyadic::Dyadic;
    use crate::fp8::Fp8;
    use crate::goldilocks::Goldilocks as G;
    use crate::gpu_ref_models::to_u64;

    fn g(v: u64) -> G {
        G::from(v)
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = self.0;
            x ^ (x >> 29)
        }
    }

    #[test]
    fn a8_model_field_basics() {
        for e in [-1023, -133, -64, -1, 0, 1, 5, 63, 64, 121, 1023] {
            assert_eq!(pow2(e), Some(to_u64(crate::wide::pow2::<G>(e))), "pow2({e})");
        }
        assert_eq!(pow2(1024), None);
        assert_eq!(pow2(-1024), None);
        let mut r = Lcg(1);
        for _ in 0..2000 {
            let (a, b) = (r.next() % P, r.next() % P);
            assert_eq!(gl_mul(a, b), to_u64(g(a) * g(b)));
            assert_eq!(gl_add(a, b), to_u64(g(a) + g(b)));
            assert_eq!(gl_neg(a), to_u64(-g(a)));
        }
    }

    #[test]
    fn a8_model_decode_matches_pin() {
        let mut vals = vec![0, 1, 2, HALF_P - 1, HALF_P, HALF_P + 1, HALF_P + 2, P - 1, P - 2, 1 << 62, (1 << 62) - 1];
        let mut r = Lcg(7);
        vals.extend((0..500).map(|_| r.next() % P));
        for f in [0u32, 1, 6, 16, 20, 53, 62] {
            let p2 = pow2(f as i32).unwrap_or(0);
            for &v in &vals {
                for cap in [62u32, 64] {
                    let pin = crate::wide::decompose_exact_dyadic_at(g(v), crate::wide::pow2::<G>(f as i32), cap);
                    assert_eq!(decode_centred(v, p2, cap), pin, "v={v} f={f} cap={cap}");
                }
            }
        }
    }

    /// Magnitudes on the class-5 edges plus a sweep.
    fn quant_inputs() -> Vec<(u64, i32)> {
        let mut out = Vec::new();
        let mags: Vec<u64> = {
            let mut m = vec![1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 255, 256, 257, 383, 384, 385, 511];
            for b in [8u32, 9, 16, 31, 32, 52, 53, 61] {
                m.extend([(1u64 << b) - 1, 1u64 << b, (1u64 << b) + 1, (3u64 << (b - 1)), (3u64 << (b - 1)) + 1]);
            }
            m.extend([(1u64 << 62) - 1, (1u64 << 53) - 1, (1u64 << 53) + 1]);
            let mut r = Lcg(3);
            m.extend((0..300).map(|_| r.next() >> (r.next() % 63)).filter(|&v| v > 0 && v < (1 << 62)));
            m
        };
        for &m in &mags {
            for e in (-200..=140).step_by(1) {
                out.push((m, e));
            }
        }
        out
    }

    #[test]
    fn a8_model_quantize_matches_pin_fp8_bf16() {
        let mut n = 0usize;
        for (m, e) in quant_inputs() {
            for sign in [false, true] {
                let pf = Fp8::quantize_dyadic(sign, m, e);
                assert_eq!(quantize_model(QFmt::Fp8, sign, m, e), pf.to_bits() as u16, "fp8 m={m} e={e} s={sign}");
                let pb = Bf16::quantize_dyadic(sign, m, e);
                assert_eq!(quantize_model(QFmt::Bf16, sign, m, e), pb.to_bits() as u16, "bf16 m={m} e={e} s={sign}");
                n += 1;
            }
        }
        assert_eq!(quantize_model(QFmt::Fp8, true, 0, 0), Fp8::quantize_dyadic(true, 0, 0).to_bits() as u16);
        assert_eq!(quantize_model(QFmt::Bf16, true, 0, 0), Bf16::quantize_dyadic(true, 0, 0).to_bits() as u16);
        assert!(n > 100_000, "cases {n}");
    }

    #[test]
    fn a8_model_round_shr_even_matches_pin() {
        use zkml_reduction::dyadic::round_shr_even;
        let mut nums: Vec<u128> = vec![0, 1, 2, 3, 4, 5, 6, 7, u128::MAX, u128::MAX - 1, 1 << 127];
        for b in [1u32, 2, 3, 8, 31, 63, 64, 65, 100, 126, 127] {
            nums.extend([(1u128 << b) - 1, 1u128 << b, (1u128 << b) + 1, 3u128 << (b - 1)]);
        }
        let mut r = Lcg(5);
        nums.extend((0..200).map(|_| ((r.next() as u128) << 64 | r.next() as u128) >> (r.next() % 128)));
        let mut ties = 0;
        for sh in 0..=131u32 {
            let mut all = nums.clone();
            if (1..=128).contains(&sh) {
                // Exact ties q + 1/2 with q even and odd.
                for q in [0u128, 1, 2, 3, 6, 7] {
                    if sh - 1 > (2 * q + 1).leading_zeros() {
                        continue;
                    }
                    all.push((2 * q + 1) << (sh - 1));
                    ties += 1;
                }
            }
            for &x in &all {
                assert_eq!(round_shr_even_model(x, sh), round_shr_even(x, sh), "x={x} sh={sh}");
            }
        }
        assert!(ties > 750, "ties {ties}");
    }

    /// The device model on OCP448 equals the host `quantize_dyadic_on` over the
    /// whole sweep, never yields 0x7F/0xFF, and PIERRE480 is unchanged.
    #[test]
    fn a8_model_ocp448_matches_host_exhaustive() {
        use crate::fp8::Fp8Grid::{Ocp448, Pierre480};
        let mut inputs = fp8_ocp448_sweep();
        let n_sweep = inputs.len();
        for (m, e) in quant_inputs() {
            inputs.push((false, m, e));
            inputs.push((true, m, e));
        }
        let (mut differ, mut seen) = (0usize, [false; 256]);
        for &(s, m, e) in &inputs {
            let host = Fp8::quantize_dyadic_on(Ocp448, s, m, e).to_bits() as u16;
            let got = quantize_model_on(QFmt::Fp8, Ocp448, s, m, e);
            assert_eq!(got, host, "ocp448 s={s} m={m} e={e}");
            assert_ne!(got & 0x7F, 0x7F, "ocp448 NaN code s={s} m={m} e={e}");
            let pierre = Fp8::quantize_dyadic_on(Pierre480, s, m, e).to_bits() as u16;
            assert_eq!(quantize_model_on(QFmt::Fp8, Pierre480, s, m, e), pierre, "pierre s={s} m={m} e={e}");
            assert_eq!(quantize_model(QFmt::Fp8, s, m, e), pierre, "pierre default s={s} m={m} e={e}");
            differ += usize::from(got != pierre);
            seen[got as usize] = true;
        }
        // Every code but the 2 NaN codes is reached.
        let n_seen = seen.iter().filter(|&&x| x).count();
        assert!(!seen[0x7F] && !seen[0xFF] && n_seen == 254, "codes reached {n_seen}");
        eprintln!("[A8-OCP448] inputs={} sweep={n_sweep} differ_from_pierre={differ}", inputs.len());
        assert!(differ > 1000, "the 2 grids differ on {differ} inputs only");
    }

    /// The 3 device copies of the fp8 core carry this model's 2 geometries
    /// and one ties-to-even body (the box gates check the arithmetic).
    #[test]
    fn device_fp8_cores_carry_the_model_geometry() {
        const CQ: &str = concat!(include_str!("../../../cuda/quantize_core.cuh"), include_str!("../../../cuda/cast_quantize.cu"));
        const A8: &str = include_str!("../../../cuda/1to1/a8_cast.cu");
        const CB: &str = include_str!("../../../cuda/1to1/a2a_castblk.cu");
        let body = |src: &str, name: &str| -> String {
            let head = format!("u128 {name}(u128 num, unsigned sh) {{");
            let i = src.find(&head).unwrap_or_else(|| panic!("{name} missing"));
            let j = src[i..].find("\n}\n").unwrap_or_else(|| panic!("{name} unterminated"));
            src[i + head.len()..i + j].to_string()
        };
        let even = body(CQ, "round_shr_even");
        assert_eq!(body(CB, "cb_round_shr_even"), even);
        let (p, o) = (&FP8_GEOM, &FP8_OCP448_GEOM);
        assert!(!p.ties_even && o.ties_even);
        let cq = |g: &QGeom| {
            let (b, mb, me, mm, sm, sk) = (g.bias, g.mant_bits, g.max_exp, g.max_mant_field, g.sat_mant, g.sat_k);
            format!("QParams{{{b}, {mb}, {me}, {mm}, {sm}ULL, {sk}, 1, 0, 0, {}}};", u8::from(g.ties_even))
        };
        let at = |s: &str| CQ.find(s).unwrap_or_else(|| panic!("{s} missing"));
        assert!(at("case 0:") < at(&cq(p)) && at(&cq(p)) < at("case 1:"));
        assert!(at("case 3:") < at(&cq(o)) && at(&cq(o)) < at("default:"));
        assert_eq!(CQ.matches("p.ties_even ? round_shr_even(").count(), 2);
        let a8 = |g: &QGeom| {
            let (b, mb, eb, me, mm, sm, sk) =
                (g.bias, g.mant_bits, g.exp_bits, g.max_exp, g.max_mant_field, g.sat_mant, g.sat_k);
            format!("p = {{{b}, {mb}, {eb}, {me}, {mm}, {sm}ULL, {sk}, 1, 0, 0, {}}};", u8::from(g.ties_even))
        };
        let f = |code: i32, g: &QGeom| format!("(fmt == {code}) {{\n        {}", a8(g));
        assert!(A8.contains(&f(dev_fmt(QFmt::Fp8, Fp8Grid::Pierre480), p)));
        assert!(A8.contains(&f(dev_fmt(QFmt::Fp8, Fp8Grid::Ocp448), o)));
        // The A8 core is constant flow: 2 round-up calls (normal, subnormal), ties by flag.
        assert_eq!(A8.matches("a8_up(").count(), 3);
        assert!(A8.contains("ties_even ? (uint64_t)(gt | (eq & ((q & 1) != 0)))"));
        assert!(!A8.contains("table["));
        for (k, v) in [
            ("CB_BIAS", p.bias.to_string()),
            ("CB_MANT_BITS", format!("{}u", p.mant_bits)),
            ("CB_MAX_EXP", format!("{}u", p.max_exp)),
            ("CB_MAX_MANT", format!("{}u", p.max_mant_field)),
            ("CB_SAT_MANT", format!("{}ULL", p.sat_mant)),
            ("CB_SAT_K", p.sat_k.to_string()),
            ("CB_OCP_MAX_MANT", format!("{}u", o.max_mant_field)),
            ("CB_OCP_SAT_MANT", format!("{}ULL", o.sat_mant)),
        ] {
            assert!(CB.contains(&format!("#define {k} {v}\n")), "{k}");
        }
        assert_eq!((o.bias, o.mant_bits, o.max_exp, o.sat_k), (p.bias, p.mant_bits, p.max_exp, p.sat_k));
        assert_eq!(CB.matches("cb_round(").count(), 3);
    }

    #[test]
    fn a8_model_quantize_fields_edges() {
        // FP8 saturation at 15 * 2^5 and one below, subnormal carry, BF16 FTZ edge.
        assert_eq!(quantize_fields_model(15, 5, &FP8_GEOM), Some((15, 7)));
        assert_eq!(quantize_fields_model(7, 6, &FP8_GEOM), Some((15, 6)));
        assert_eq!(quantize_fields_model(29, 4, &FP8_GEOM), Some((15, 7)));
        assert_eq!(quantize_fields_model(15, -10, &FP8_GEOM), Some((1, 0)));
        assert_eq!(quantize_fields_model(1, -14, &BF16_GEOM), Some((113, 0)));
        assert_eq!(quantize_fields_model(1, -15, &BF16_GEOM), None);
        assert_eq!(quantize_fields_model(255, 120, &BF16_GEOM), Some((254, 127)));
        for (m, e) in [(15u64, 5i32), (29, 4), (7, 6), (15, -10), (1, -12), (3, -11), (7, -13)] {
            let pin = Fp8::quantize_dyadic(false, m, e);
            assert_eq!(quantize_fields_model(m, e, &FP8_GEOM), Some((pin.exp as u32, pin.mantissa as u32)), "m={m} e={e}");
        }
        // OCP448: 448 and above saturate to (15, 6); 13 x 2^-10 is a tie to 6.
        let g = &FP8_OCP448_GEOM;
        assert_eq!(quantize_fields_model(14, 5, g), Some((15, 6)));
        assert_eq!(quantize_fields_model(29, 4, g), Some((15, 6)));
        assert_eq!(quantize_fields_model(15, 5, g), Some((15, 6)));
        assert_eq!(quantize_fields_model(13, -10, g), Some((0, 6)));
        assert_eq!(quantize_fields_model(13, -10, &FP8_GEOM), Some((0, 7)));
        assert_eq!(quantize_fields_model(15, -10, g), Some((1, 0)));
        assert_eq!(quantize_fields_model(1, -10, g), Some((0, 0)));
        assert_eq!(quantize_fields_model(1, -10, &FP8_GEOM), Some((0, 1)));
    }

    #[test]
    fn a8_model_reembed_tables_exhaustive() {
        for (fmt, bits) in [(QFmt::Fp8, 8u32), (QFmt::Bf16, 16)] {
            let t = reembed_table_model(fmt);
            assert_eq!(t.len(), 1 << bits);
            for b in 0..1u32 << bits {
                let pin = match fmt {
                    QFmt::Fp8 => {
                        let v = Fp8::from_bits(b);
                        assert_eq!(v.to_bits(), b);
                        to_u64(v.to_field::<G>())
                    }
                    QFmt::Bf16 => {
                        let v = Bf16::from_bits(b);
                        assert_eq!(v.to_bits(), b);
                        to_u64(v.to_field::<G>())
                    }
                };
                assert_eq!(t[b as usize], pin, "{fmt:?} bits={b}");
            }
        }
    }

    fn pin_cast<T: Dyadic>(vals: &[u64], wf: u32, tf: u32) -> Result<(Vec<u32>, Vec<u64>), usize> {
        let gv: Vec<G> = vals.iter().map(|&v| g(v)).collect();
        match crate::cast::cast_values_scaled_checked::<G, T>(&gv, wf, tf) {
            Ok(q) => Ok((q.iter().map(|v| v.to_bits()).collect(), q.iter().map(|v| to_u64(v.to_field::<G>())).collect())),
            Err(crate::cast::CastError::RoundingViolation { index }) => Err(index),
            Err(_) => Err(usize::MAX - 1),
        }
    }

    fn cast_vals(wf: u32) -> Vec<u64> {
        let enc = |s: bool, m: u64| {
            let inv = pow2(-(wf as i32)).unwrap_or(0);
            let v = gl_mul(m % P, inv);
            if s { gl_neg(v) } else { v }
        };
        let mut v = Vec::new();
        for m in [0u64, 1, 2, 3, 7, 8, 15, (1 << 53) - 1, (1 << 53) + 1, (1 << 62) - 1, 1 << 20, 3 << 19, (3 << 19) + 1] {
            v.push(enc(false, m));
            v.push(enc(true, m));
        }
        let mut r = Lcg(11);
        for _ in 0..400 {
            let m = r.next() >> (2 + r.next() % 60);
            v.push(enc(r.next() & 1 == 1, m));
        }
        v
    }

    #[test]
    fn a8_model_cast_matches_pin() {
        for (wf, tf) in [(0u32, 0u32), (6, 6), (12, 12), (20, 6), (6, 20), (30, 14), (53, 53), (16, 0)] {
            let vals = cast_vals(wf);
            let (b8, r8) = cast_model(QFmt::Fp8, &vals, wf, tf).expect("fp8 ok");
            let (pb8, pr8) = pin_cast::<Fp8>(&vals, wf, tf).expect("pin fp8 ok");
            assert_eq!(b8.iter().map(|&b| b as u32).collect::<Vec<_>>(), pb8, "fp8 bits wf={wf} tf={tf}");
            assert_eq!(r8, pr8, "fp8 reembed wf={wf} tf={tf}");
            let (b16, r16) = cast_model(QFmt::Bf16, &vals, wf, tf).expect("bf16 ok");
            let (pb16, pr16) = pin_cast::<Bf16>(&vals, wf, tf).expect("pin bf16 ok");
            assert_eq!(b16.iter().map(|&b| b as u32).collect::<Vec<_>>(), pb16, "bf16 bits wf={wf} tf={tf}");
            assert_eq!(r16, pr16, "bf16 reembed wf={wf} tf={tf}");
        }
    }

    #[test]
    fn a8_model_cast_refusal_lowest_index() {
        let wf = 6u32;
        let inv = pow2(-(wf as i32)).unwrap_or(0);
        let bad = gl_mul(1 << 62, inv);
        let mut vals = vec![gl_mul(5, inv); 9];
        vals[6] = bad;
        vals[3] = gl_neg(bad);
        assert_eq!(cast_model(QFmt::Fp8, &vals, wf, wf).map(|_| ()), Err(3));
        assert_eq!(pin_cast::<Fp8>(&vals, wf, wf).map(|_| ()), Err(3));
        assert_eq!(cast_model(QFmt::Bf16, &vals, wf, wf).map(|_| ()), Err(3));
        assert_eq!(pin_cast::<Bf16>(&vals, wf, wf).map(|_| ()), Err(3));
    }

    fn cfgs() -> Vec<crate::wide_exp::WideExpConfig> {
        use crate::wide_exp::WideExpConfig as C;
        vec![
            zkml_reduction::stark::layer_ext::attn_exp_cfg(6),
            C { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
            C { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 },
            C { digit_bits: 4, num_digits: 8, frac_bits: 12, out_frac_bits: 30 },
            C { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 },
            C { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 },
            C { digit_bits: 8, num_digits: 8, frac_bits: 20, out_frac_bits: 48 },
        ]
    }

    fn wcfg(c: &crate::wide_exp::WideExpConfig) -> WexpCfg {
        WexpCfg { digit_bits: c.digit_bits, num_digits: c.num_digits, frac_bits: c.frac_bits, out_frac_bits: c.out_frac_bits }
    }

    fn pin_wexp(scaled: &[u64], rows: usize, cols: usize, c: &crate::wide_exp::WideExpConfig) -> Vec<u64> {
        let tabs = crate::wide_exp::WideExpTables::<G>::new(*c);
        let gv: Vec<G> = scaled.iter().map(|&v| g(v)).collect();
        let mut out = Vec::new();
        for i in 0..rows {
            let (_m, d) = crate::wide_exp::score_deltas(&gv[i * cols..(i + 1) * cols], c);
            out.extend(d.into_iter().map(|d| to_u64(G::from(tabs.exp_fixed_from_delta(d)))));
        }
        out
    }

    fn scores(rows: usize, cols: usize, c: &crate::wide_exp::WideExpConfig, seed: u64, span: u32) -> Vec<u64> {
        let inv = pow2(-(c.frac_bits as i32)).unwrap_or(0);
        let mut r = Lcg(seed);
        (0..rows * cols)
            .map(|_| {
                let m = r.next() >> (64 - span);
                let v = gl_mul(m, inv);
                if r.next() & 1 == 1 { gl_neg(v) } else { v }
            })
            .collect()
    }

    #[test]
    fn a8_model_wexp_matches_pin() {
        for c in cfgs() {
            let cap = c.num_digits * c.digit_bits;
            let tabs = crate::wide_exp::WideExpTables::<G>::new(c);
            let flat: Vec<u64> = tabs.int_tables.iter().flatten().copied().collect();
            let span = if cap < 64 { cap - 2 } else { 40 };
            for (rows, cols, seed) in [(1usize, 1usize, 1u64), (1, 128, 2), (5, 7, 3), (16, 64, 4)] {
                let s = scores(rows, cols, &c, seed, span);
                let m = wexp_model(&s, rows, cols, &wcfg(&c), &wcfg(&c), &flat).expect("model ok");
                assert_eq!(m, pin_wexp(&s, rows, cols, &c), "{c:?} {rows}x{cols}");
            }
            // All equal, and the centred sign flip around (p-1)/2.
            let eq = vec![12345u64; 10];
            assert_eq!(wexp_model(&eq, 2, 5, &wcfg(&c), &wcfg(&c), &flat).ok(), Some(pin_wexp(&eq, 2, 5, &c)));
            if cap >= 64 {
                let flip = vec![HALF_P - 1, HALF_P, HALF_P + 1, HALF_P + 2, 0, 1, P - 1, 7];
                assert_eq!(wexp_model(&flip, 2, 4, &wcfg(&c), &wcfg(&c), &flat).ok(), Some(pin_wexp(&flip, 2, 4, &c)));
            }
        }
    }

    #[test]
    fn a8_model_wexp_capacity_refusal() {
        let c = crate::wide_exp::WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 };
        let tabs = crate::wide_exp::WideExpTables::<G>::new(c);
        let flat: Vec<u64> = tabs.int_tables.iter().flatten().copied().collect();
        let inv = pow2(-16).unwrap_or(0);
        let s = vec![0u64, gl_neg(gl_mul((1 << 32) - 1, inv)), gl_neg(gl_mul(1 << 32, inv))];
        assert_eq!(wexp_model(&s, 1, 3, &wcfg(&c), &wcfg(&c), &flat), Err(WexpErr::Capacity { index: 2 }));
        let ok = &s[..2];
        assert_eq!(wexp_model(ok, 1, 2, &wcfg(&c), &wcfg(&c), &flat).ok(), Some(pin_wexp(ok, 1, 2, &c)));
    }

    fn rope_cfgs(nr: usize, nc: usize) -> Vec<crate::rope::RopeConfig> {
        use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
        let l3 = Llama3RopeScaling { factor: 32.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position: 8192 };
        let mut v = Vec::new();
        for q_base in [0usize, 5, 4095] {
            for table_format in [RopeTableFormat::Fp8, RopeTableFormat::Bf16] {
                for llama3_scaling in [None, Some(l3)] {
                    v.push(RopeConfig { n_seq_vars: nr, n_dim_vars: nc, q_base, theta_base: 500_000.0, llama3_scaling, table_format });
                }
            }
        }
        v
    }

    #[test]
    fn a8_model_rope_matches_pin() {
        let mut r = Lcg(5);
        for (nr, nc) in [(0usize, 1usize), (0, 6), (3, 6), (7, 6)] {
            for cfg in rope_cfgs(nr, nc) {
                let spec = cfg.spec();
                let n = (1 << nr) << nc;
                let mut x: Vec<u64> = (0..n).map(|_| r.next() % P).collect();
                x[0] = 0;
                x[1] = 1;
                if n > 2 {
                    x[2] = P - 1;
                }
                let c: Vec<u64> = spec.cos.iter().map(|&f| to_u64(f)).collect();
                let s: Vec<u64> = spec.sin.iter().map(|&f| to_u64(f)).collect();
                let m = rope_model(&x, &c, &s, 1 << nc).expect("model ok");
                let xm = crate::matmul::Matrix::new(x.iter().map(|&v| g(v)).collect(), nr, nc);
                let pin: Vec<u64> = crate::rope::rope_apply(&cfg, &xm).evals.iter().map(|&f| to_u64(f)).collect();
                assert_eq!(m, pin, "rope {nr}x{nc} {cfg:?}");
            }
        }
    }

    // The tie and gather models take GF(p^2) (`Gl2`) points.
    #[cfg(not(feature = "field_k3"))]
    fn ext(v: Gl2) -> crate::goldilocks::Ext {
        crate::goldilocks::Ext::new(g(v.0), g(v.1))
    }
    #[cfg(not(feature = "field_k3"))]
    fn unext(e: crate::goldilocks::Ext) -> Gl2 {
        (to_u64(e.c0), to_u64(e.c1))
    }

    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn a8_model_r4_matches_pin() {
        let mut r = Lcg(41);
        // tie: per-row MLE at an extension point.
        for (s, nv) in [(1usize, 1usize), (2, 3), (8, 6), (5, 9)] {
            let v = 1usize << nv;
            let logits: Vec<u64> = (0..s * v).map(|i| if i % 7 == 0 { P - 1 } else { r.next() % P }).collect();
            let rv: Vec<Gl2> = (0..nv).map(|_| (r.next() % P, r.next() % P)).collect();
            let lg: Vec<G> = logits.iter().map(|&x| g(x)).collect();
            let pt: Vec<_> = rv.iter().map(|&x| ext(x)).collect();
            let pin: Vec<Gl2> =
                (0..s).map(|i| unext(crate::sumcheck_ext::eval_base_at_ext(&lg[i * v..(i + 1) * v], &pt))).collect();
            assert_eq!(tie_model(&logits, &rv, s, v), Some(pin), "tie s={s} nv={nv}");
        }
        assert_eq!(tie_model(&[0; 8], &[(1, 0); 2], 2, 8), None);
        // gather: repeated ids and the last id.
        for (ns, nv) in [(1usize, 2usize), (3, 4), (6, 9)] {
            let ids: Vec<usize> = (0..1usize << ns).map(|i| if i % 3 == 0 { (1 << nv) - 1 } else { r.next() as usize % (1 << nv) }).collect();
            let ri: Vec<Gl2> = (0..ns).map(|_| (r.next() % P, r.next() % P)).collect();
            let pt: Vec<_> = ri.iter().map(|&x| ext(x)).collect();
            let eq = crate::resident::reduce::eq_weights_ext(&pt);
            let pin: Vec<Gl2> = zkml_reduction::embed_scatter::gather_operand(&ids, &eq, nv).into_iter().map(unext).collect();
            assert_eq!(gather_model(&ids, &ri, nv), Some(pin), "gather ns={ns} nv={nv}");
        }
        assert_eq!(gather_model(&[0, 4], &[(3, 0)], 2), None);
        // residual: includes the wrap at p - 1.
        let a: Vec<u64> = (0..300).map(|i| if i < 3 { P - 1 } else { r.next() % P }).collect();
        let b: Vec<u64> = (0..300).map(|i| if i < 3 { P - 1 - i } else { r.next() % P }).collect();
        let pin: Vec<u64> = a.iter().zip(&b).map(|(&x, &y)| to_u64(g(x) + g(y))).collect();
        assert_eq!(residual_model(&a, &b), Some(pin));
        // num_int: exact integers at frac, both signs, the 62-bit cap.
        for frac in [0u32, 1, 9, 40] {
            let inv = crate::wide::pow2::<G>(-(frac as i32));
            let n: Vec<i128> = (0..200).map(|i| match i { 0 => (1 << 62) - 1, 1 => -((1 << 62) - 1), 2 => 0, _ => (r.next() >> 3) as i128 - (1 << 60) }).collect();
            let v: Vec<u64> = n.iter().map(|&x| { let f = if x < 0 { -g(x.unsigned_abs() as u64) } else { g(x as u64) }; to_u64(f * inv) }).collect();
            let pin: Vec<i128> = v.iter().map(|&x| { let (s, m) = crate::wide::decompose_exact_dyadic::<G>(g(x), frac, 62).unwrap(); if s { -(m as i128) } else { m as i128 } }).collect();
            assert_eq!(pin, n, "pin decode frac={frac}");
            assert_eq!(num_int_model(&v, frac), Ok(n), "num_int frac={frac}");
        }
        assert_eq!(num_int_model(&[5, 1 << 62, 1 << 62], 0), Err(1));
        // opedge: partial rows, contract 0, operand frac at and above the honest one.
        for (n, block, contract, tf, extra) in [(64usize, 8usize, 16usize, 20u32, 0u32), (100, 7, 33, 9, 18), (90, 9, 0, 5, 0), (64, 4, 8, 0, 40)] {
            let q: Vec<Fp8> = (0..n).map(|i| Fp8::from_bits(if i % 5 == 0 { 0x7F } else { (r.next() & 0xFF) as u32 })).collect();
            let fr: Vec<u32> = (0..n.div_ceil(block)).map(|_| (r.next() % 24) as u32).collect();
            let bits: Vec<u8> = q.iter().map(|t| t.to_bits() as u8).collect();
            // honest operand frac: the pin's `blocked_operand_frac`, plus `extra`
            let of = zkml_reduction::cast::blocked_operand_frac(&q, &fr, block, tf) + extra;
            let pin =crate::resident::mlp::sound::operand_reading(&q, &fr, block, tf, of, contract);
            assert_eq!(opedge_model(&bits, &fr, block, tf, of, contract), Some((pin.max_mag, pin.row_l1)), "opedge n={n}");
        }
        assert_eq!(opedge_model(&[0x40], &[], 1, 0, 0, 0), None);
    }
}
