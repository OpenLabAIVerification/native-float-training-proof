//! A2A: ungated host model. It shares no code with the pin oracle:
//! own Goldilocks arithmetic by `u128`, own centred decode,
//! own limb split, own fp8 decode of the 8-bit code `sign|exp|mant`. The laptop
//! test compares it with `build_witness` and `zc_rows`.
//!
//! Scope: the fp8 arm of Design L with 8 padded lookup slots, scaled
//! regime only. Any other layout is `Refusal::Lane` (the pin body runs).

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// The top fp8 exponent row, `exp 15` (the pin's `K_MAX`).
pub const K_MAX: i32 = 5;
/// Fracs the pin's `LeanParams::supported` admits on the fp8 arm.
pub const FRAC_MIN: u32 = 10;
pub const FRAC_MAX: u32 = 53;
/// The padded slot count of this module.
pub const LANE_SLOTS: usize = 8;

/// One extension element `c0 + c1 X`, `X^2 = 7`, canonical limbs.
pub type F2 = (u64, u64);

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}
#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}
#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}
#[inline]
pub fn f2_add(a: F2, b: F2) -> F2 {
    (add(a.0, b.0), add(a.1, b.1))
}
#[inline]
pub fn f2_sub(a: F2, b: F2) -> F2 {
    (sub(a.0, b.0), sub(a.1, b.1))
}
#[inline]
pub fn f2_mul(a: F2, b: F2) -> F2 {
    let c0 = add(mul(a.0, b.0), mul(7, mul(a.1, b.1)));
    let c1 = add(mul(a.0, b.1), mul(a.1, b.0));
    (c0, c1)
}
#[inline]
pub fn lift(a: u64) -> F2 {
    (a, 0)
}

/// Oracle restatement of the pin `embed_i128`: `|v| >= 2^64` truncates first.
/// Device code calls `k6::embed_i128`; this copy is a model only.
#[inline]
pub fn embed(v: i128) -> u64 {
    if v >= 0 {
        (v as u64) % P
    } else {
        let m = ((v.unsigned_abs()) as u64) % P;
        if m == 0 { 0 } else { P - m }
    }
}

/// `2^e mod p`, `e >= 0`.
pub fn pow2(e: u32) -> u64 {
    let mut r = 1u64;
    for _ in 0..e {
        r = add(r, r);
    }
    r
}

/// `(sign, magnitude)` of the centred representative of `x`.
#[inline]
pub fn centred(x: u64) -> (bool, u64) {
    if x <= (P - 1) / 2 { (false, x) } else { (true, P - x) }
}

/// Own split: the low `w` bits of `v`, then shift, per width.
pub fn limbs(v: u128, widths: &[u32]) -> Vec<u64> {
    let mut rest = v;
    widths
        .iter()
        .map(|&w| {
            let l = (rest & ((1u128 << w) - 1)) as u64;
            rest >>= w;
            l
        })
        .collect()
}

/// fp8 decode of a code: `(sign, mantissa_int, k)` with value `±m 2^k`.
#[inline]
pub fn fp8_decode(code: u8) -> (bool, u32, i32) {
    let sign = code >> 7 == 1;
    let exp = ((code >> 3) & 0xF) as i32;
    let mant = (code & 7) as u32;
    if exp == 0 { (sign, mant, -9) } else { (sign, 8 + mant, exp - 10) }
}

/// The site parameters (the fields of `LeanParams`, fp8 arm).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub frac: u32,
    pub range_bits: u32,
    pub bound_w: bool,
}

/// Why the model gives no witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The pin refuses too (`build_witness` returns `None`).
    Host,
    /// Not routed to this module: the twin refuses and the pin body runs.
    Lane(&'static str),
}

/// The column layout and constants of one site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Desc {
    pub frac: u32,
    pub n_cols: usize,
    pub w_bits: u32,
    pub woff: i128,
    pub t: i128,
    pub hb: i128,
    pub pow2f: u64,
    pub u_col: Option<usize>,
    pub v_col: Option<usize>,
    pub u_limb: Option<(usize, Vec<u32>)>,
    pub v_limb: Option<(usize, Vec<u32>)>,
    pub w_limb: Option<(usize, Vec<u32>)>,
    pub slots: usize,
    /// Mantissa of the top row: 15 (PIERRE480) or 14 (OCP448).
    pub top_mant: u32,
}

fn widths(total: u32, max: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut left = total;
    while left > 0 {
        let w = left.min(max);
        out.push(w);
        left -= w;
    }
    out
}

/// The descriptor of a site, or why this module does not take it.
pub fn desc(s: Site) -> Result<Desc, Refusal> {
    desc_on(s, crate::fp8::Fp8Grid::Pierre480)
}

/// [`desc`] on fp8 grid `g`: `t = top_mant 2^(f + K_MAX)`.
pub fn desc_on(s: Site, g: crate::fp8::Fp8Grid) -> Result<Desc, Refusal> {
    let top_mant = match g {
        crate::fp8::Fp8Grid::Pierre480 => 15u32,
        crate::fp8::Fp8Grid::Ocp448 => 14,
    };
    if !(FRAC_MIN..=FRAC_MAX).contains(&s.frac) || !(10..=20).contains(&s.range_bits) {
        return Err(Refusal::Host);
    }
    let f = s.frac;
    let row = f > 40;
    let w_bits = if row { 63 } else if f > 38 { 50 } else { 48 };
    let u_bits = f + K_MAX as u32 + 1;
    let mut n = 3usize;
    let (mut u_col, mut v_col, mut u_limb, mut v_limb, mut w_limb) = (None, None, None, None, None);
    let mut ranges = 0usize;
    if u_bits <= s.range_bits {
        u_col = Some(n);
        v_col = Some(n + 1);
        n += 2;
        ranges += 2;
    } else {
        let ul = widths(u_bits, s.range_bits);
        u_limb = Some((n, ul.clone()));
        n += ul.len();
        v_limb = Some((n, ul.clone()));
        n += ul.len();
        ranges += 2 * ul.len();
    }
    if s.bound_w {
        let wl = widths(w_bits, s.range_bits);
        ranges += wl.len();
        w_limb = Some((n, wl.clone()));
        n += wl.len();
    }
    let slots = (1 + ranges).next_power_of_two();
    if slots != LANE_SLOTS {
        return Err(Refusal::Lane("slots != 8"));
    }
    if row {
        return Err(Refusal::Lane("row regime"));
    }
    let longest = [&u_limb, &v_limb, &w_limb].iter().filter_map(|g| g.as_ref()).map(|g| g.1.len()).max();
    if longest.unwrap_or(0) > 8 {
        return Err(Refusal::Lane("limb group > 8"));
    }
    Ok(Desc {
        frac: f,
        n_cols: n,
        w_bits,
        woff: 1i128 << (w_bits - 1),
        t: (top_mant as i128) << (f as i32 + K_MAX),
        hb: 1i128 << (f as i32 + K_MAX - 1),
        pow2f: pow2(f),
        u_col,
        v_col,
        u_limb,
        v_limb,
        w_limb,
        slots,
        top_mant,
    })
}

/// One element: the `n_cols` column values and the saturation flag, or `None`
/// where the pin's element body refuses.
pub fn element(d: &Desc, wide: u64, code: u8) -> Option<(Vec<u64>, bool)> {
    let (sgn, mag) = centred(mul(wide % P, d.pow2f));
    if mag >= 1u64 << (d.w_bits - 1) {
        return None;
    }
    let w: i128 = if sgn { -(mag as i128) } else { mag as i128 };
    let (cs, mant, k) = fp8_decode(code);
    if k == K_MAX && mant > d.top_mant {
        return None;
    }
    let sh = d.frac as i32 + k;
    let sq = K_MAX - k;
    if !(0..100).contains(&sh) || !(0..100).contains(&sq) {
        return None;
    }
    let am = (mant as i128) << sh;
    let a: i128 = if cs { -am } else { am };
    let q: i128 = 1i128 << sq;
    let sat = mag as i128 >= d.t;
    if sat && (a != if sgn { -d.t } else { d.t } || q != 1) {
        return None;
    }
    let u: i128 = if sat { d.hb } else { d.hb - q * (w - a) };
    let v: i128 = 2 * d.hb - u;
    if u < 0 || v < 0 {
        return None;
    }
    let mut out = vec![0u64; d.n_cols];
    out[0] = embed(w);
    out[1] = embed(a);
    out[2] = embed(q);
    if let Some(c) = d.u_col {
        out[c] = embed(u);
    }
    if let Some(c) = d.v_col {
        out[c] = embed(v);
    }
    if let Some((b, ws)) = &d.u_limb {
        for (j, l) in limbs(u as u128, ws).into_iter().enumerate() {
            out[b + j] = l;
        }
    }
    if let Some((b, ws)) = &d.v_limb {
        for (j, l) in limbs(v as u128, ws).into_iter().enumerate() {
            out[b + j] = l;
        }
    }
    if let Some((b, ws)) = &d.w_limb {
        let sh = w + d.woff;
        if sh < 0 {
            return None;
        }
        for (j, l) in limbs(sh as u128, ws).into_iter().enumerate() {
            out[b + j] = l;
        }
    }
    Some((out, sat))
}

/// The model witness: columns and the ascending exception list.
#[allow(clippy::type_complexity)]
pub fn witness(s: Site, wide: &[u64], codes: &[u8]) -> Result<(Vec<Vec<u64>>, Vec<usize>), Refusal> {
    witness_on(s, crate::fp8::Fp8Grid::Pierre480, wide, codes)
}

/// [`witness`] on fp8 grid `g`.
#[allow(clippy::type_complexity)]
pub fn witness_on(
    s: Site,
    g: crate::fp8::Fp8Grid,
    wide: &[u64],
    codes: &[u8],
) -> Result<(Vec<Vec<u64>>, Vec<usize>), Refusal> {
    let d = desc_on(s, g)?;
    if wide.len() != codes.len() {
        return Err(Refusal::Host);
    }
    let n = wide.len();
    let mut cols = vec![vec![0u64; n]; d.n_cols];
    let mut exc = Vec::new();
    for i in 0..n {
        let (vals, sat) = element(&d, wide[i], codes[i]).ok_or(Refusal::Host)?;
        for (c, v) in vals.into_iter().enumerate() {
            cols[c][i] = v;
        }
        if sat {
            exc.push(i);
        }
    }
    Ok((cols, exc))
}

/// `eq(tau, i)` for every `i < 2^len`, bit `j` of `i` paired with `tau[j]`.
pub fn eq(tau: &[F2]) -> Vec<F2> {
    let mut v = vec![(1u64, 0u64)];
    for &t in tau {
        let one_m = f2_sub((1, 0), t);
        let half = v.len();
        let mut nv = vec![(0u64, 0u64); 2 * half];
        for i in 0..half {
            nv[i] = f2_mul(v[i], one_m);
            nv[i + half] = f2_mul(v[i], t);
        }
        v = nv;
    }
    v
}

/// `U` at element `i`: the direct column, or its limbs recomposed.
pub fn u_value(d: &Desc, cols: &[Vec<u64>], i: usize) -> u64 {
    if let Some(c) = d.u_col {
        return cols[c][i];
    }
    let mut acc = 0u64;
    let mut sh = 0u32;
    if let Some((b, ws)) = &d.u_limb {
        for (j, &w) in ws.iter().enumerate() {
            acc = add(acc, mul(pow2(sh), cols[b + j][i]));
            sh += w;
        }
    }
    acc
}

/// One stacked zero-check row: `(eq_i keep_i, [[q, W - A], [U - HB, 1]])`;
/// `zero_f` is the pin's `mutf(2)` (both `f` are zero).
pub fn zc_row(d: &Desc, cols: &[Vec<u64>], eq_i: F2, keep: bool, zero_f: bool, i: usize) -> (F2, [[F2; 2]; 2]) {
    let w = f2_mul(eq_i, lift(keep as u64));
    let f0 = lift(cols[2][i]);
    let f1 = f2_sub(lift(u_value(d, cols, i)), lift(embed(d.hb)));
    let (f0, f1) = if zero_f { ((0, 0), (0, 0)) } else { (f0, f1) };
    let g0 = lift(sub(cols[0][i], cols[1][i]));
    (w, [[f0, g0], [f1, (1, 0)]])
}

/// Every zero-check row of a witness.
pub fn zc_rows(d: &Desc, cols: &[Vec<u64>], exc: &[usize], tau: &[F2], zero_f: bool) -> Vec<(F2, [[F2; 2]; 2])> {
    let e = eq(tau);
    let n = e.len();
    let mut keep = vec![true; n];
    for &i in exc {
        keep[i] = false;
    }
    (0..n).map(|i| zc_row(d, cols, e[i], keep[i], zero_f, i)).collect()
}

// ---------------------------------------------------------------------------
// Step 11: the per-block operand cast (`cast_resident_blocked`).
// ---------------------------------------------------------------------------

/// Why the blocked cast model gives no output (the pin asserts, panics in
/// `pow2`, or refuses the decode at the lowest bad index).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbRefusal {
    Arity,
    Pow2,
    Decode(usize),
}

/// `2^e mod p` for a signed `e` (own powers of 2 and of `(p + 1) / 2`).
pub fn pow2_signed(e: i32) -> u64 {
    if e >= 0 {
        return pow2(e as u32);
    }
    let inv2 = P / 2 + 1;
    let mut r = 1u64;
    for _ in 0..e.unsigned_abs() {
        r = mul(r, inv2);
    }
    r
}

/// The pin `cast_values_blocked_checked::<B, Fp8>` then `blocked_operand_field`:
/// (codes, operand). Own decode, block index and factor; the quantize is
/// `model::a8::quantize_model`.
pub fn cast_blocked(
    wide: &[u64],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> Result<(Vec<u8>, Vec<u64>), CbRefusal> {
    cast_blocked_on(crate::fp8::Fp8Grid::Pierre480, wide, wide_frac, fracs, block, tensor_frac)
}

/// The `fp8_grid` code of `zkml_1to1_a2a_cast_blocked`.
pub const fn cb_dev_grid(g: crate::fp8::Fp8Grid) -> i32 {
    match g {
        crate::fp8::Fp8Grid::Pierre480 => 0,
        crate::fp8::Fp8Grid::Ocp448 => 1,
    }
}

/// [`cast_blocked`] on fp8 grid `g`.
pub fn cast_blocked_on(
    g: crate::fp8::Fp8Grid,
    wide: &[u64],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> Result<(Vec<u8>, Vec<u64>), CbRefusal> {
    use crate::gpu1to1::model::a8::{quantize_model_on, QFmt};
    if block == 0 || fracs.len() != wide.len().div_ceil(block) {
        return Err(CbRefusal::Arity);
    }
    let lim = 1024i64;
    let bad_pow = |f: u32| i64::from(f) >= lim || (i64::from(tensor_frac) - i64::from(f)).abs() >= lim;
    if i64::from(wide_frac) >= lim || i64::from(tensor_frac) >= lim || fracs.iter().any(|&f| bad_pow(f)) {
        return Err(CbRefusal::Pow2);
    }
    let p2 = pow2(wide_frac);
    let mut codes = Vec::with_capacity(wide.len());
    for (i, &x) in wide.iter().enumerate() {
        let (sign, mag) = centred(mul(x % P, p2));
        if mag >= 1u64 << 62 {
            return Err(CbRefusal::Decode(i));
        }
        let f = fracs[i / block] as i32;
        codes.push(quantize_model_on(QFmt::Fp8, g, sign, mag, -f) as u8);
    }
    let out = codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let (s, m, k) = fp8_decode(c);
            let d = tensor_frac as i32 - fracs[i / block] as i32;
            let v = mul(m as u64, pow2_signed(k - d));
            if s && v != 0 { P - v } else { v }
        })
        .collect();
    Ok((codes, out))
}

/// Shared test fixtures (laptop tests here, device tests in `tests/a2a.rs`).
#[cfg(test)]
pub(crate) mod fixture {
    use super::*;

    /// splitmix64, so every case is reproducible.
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// `x 2^-f` in the field, for an integer `x` with `|x| < p/2`.
    pub fn wide_of(x: i128, f: u32) -> u64 {
        // 2^-1 = (p + 1) / 2.
        let inv2 = P / 2 + 1;
        let mut s = 1u64;
        for _ in 0..f {
            s = mul(s, inv2);
        }
        mul(embed(x), s)
    }

    /// `(a, half-ulp)` of a code at frac `f` (own decode).
    pub fn row(code: u8, f: u32) -> (i128, i128) {
        let (s, m, k) = fp8_decode(code);
        let a = (m as i128) << (f as i32 + k);
        let half = 1i128 << (f as i32 + k - 1);
        (if s { -a } else { a }, half)
    }

    /// The top code with the given sign (`exp 15`, `mant 7`).
    pub fn top(neg: bool) -> u8 {
        (if neg { 0x80 } else { 0 }) | 0x7F
    }

    /// An honest element for `code`: `w = a + d`, `|d| <= half-ulp`; the top
    /// code may go past `T` (a saturation, on the exception list).
    pub fn honest(r: &mut Rng, code: u8, f: u32) -> (u64, u8) {
        let (a, half) = row(code, f);
        let mut d = (r.below(2 * half as u64 + 1) as i128) - half;
        if code & 0x7F == 0x7F && r.below(4) == 0 {
            d = (r.below(1u64 << 20) as i128) * if a < 0 { -1 } else { 1 };
        }
        (wide_of(a + d, f), code)
    }

    /// `n` honest elements: every code in turn, then random codes.
    pub fn honest_buf(seed: u64, n: usize, f: u32) -> (Vec<u64>, Vec<u8>) {
        let mut r = Rng(seed);
        (0..n)
            .map(|i| {
                let c = if i < 256 { i as u8 } else { r.below(256) as u8 };
                honest(&mut r, c, f)
            })
            .unzip()
    }

    /// [`honest_buf`] on OCP448: `0x7F`/`0xFF` become the top rows `0x7E`/`0xFE`,
    /// a quarter of them past `t` (saturations).
    pub fn honest_buf_ocp448(seed: u64, n: usize, f: u32) -> (Vec<u64>, Vec<u8>) {
        let (mut wide, mut codes) = honest_buf(seed, n, f);
        let mut r = Rng(seed ^ 0x448);
        for i in 0..n {
            if codes[i] & 0x7F != 0x7F {
                continue;
            }
            let c = codes[i] - 1;
            let (a, _) = row(c, f);
            wide[i] = if r.below(4) == 0 {
                wide_of(a + (r.below(1u64 << 20) as i128) * a.signum(), f)
            } else {
                honest(&mut r, c, f).0
            };
            codes[i] = c;
        }
        (wide, codes)
    }

    /// Every site of the fp8 grid the pin supports, plus 2 unsupported fracs.
    pub fn all_sites() -> Vec<Site> {
        let mut v = Vec::new();
        for frac in (FRAC_MIN - 1)..=(FRAC_MAX + 1) {
            for range_bits in [10, 12, 16, 20] {
                for bound_w in [true, false] {
                    v.push(Site { frac, range_bits, bound_w });
                }
            }
        }
        v
    }

    /// Blocked cast edge classes (class 8) as `(name, wide, wf,
    /// fracs, block, tf)`. Shared with the device test.
    pub fn cb_classes() -> Vec<(String, Vec<u64>, u32, Vec<u32>, usize, u32)> {
        let mut v = Vec::new();
        let mut r = Rng(0xCB);
        let wf = 20u32;
        // An exact dyadic at 2^-wf with magnitude `m` and sign `s`.
        let at = |m: u64, s: bool| wide_of(if s { -(m as i128) } else { m as i128 }, wf);
        for &n in &[1usize, 2, 127, 128, 129, 300, 1000] {
            for &block in &[1usize, 3, 128, n] {
                let nb = n.div_ceil(block);
                for &d in &[0u32, 1, 5, 20] {
                    let fracs: Vec<u32> = (0..nb).map(|b| 3 + ((b as u32 * 7) % 9)).collect();
                    let tf = fracs.iter().copied().max().unwrap_or(0) + d;
                    let wide: Vec<u64> = (0..n).map(|_| at(r.below(1 << 30), r.below(2) == 1)).collect();
                    v.push((format!("n{n} b{block} d{d}"), wide, wf, fracs, block, tf));
                }
            }
        }
        // d < 0 (the pin computes it with pow2(+|d|)).
        v.push(("d<0".into(), (0..256).map(|i| at(i as u64 * 977, i % 2 == 1)).collect(), wf, vec![9, 12], 128, 10));
        // Values: zero, +-1, the largest below 2^62, 2^62 (refusal), non-dyadic.
        let top62 = (1u64 << 62) - 1;
        let fixed = [0u64, 1, P - 1, at(top62, false), at(top62, true)];
        v.push(("fixed values".into(), fixed.to_vec(), wf, vec![4], 128, 4));
        let mut w = fixed.to_vec();
        w.push(at(1u64 << 62, false));
        v.push(("2^62 (refuse)".into(), w, wf, vec![4], 128, 4));
        let mut w = fixed.to_vec();
        w.insert(2, 0x1234_5678_9ABC_DEF1);
        v.push(("non-dyadic (refuse)".into(), w, wf, vec![4], 128, 4));
        // Each code exactly, and its upper midpoint -1, 0, +1 (quantize input
        // mag 2^-f; k + f >= 1 for f >= 10). Covers subnormals and saturation.
        for f in [10u32, 16, 24] {
            let mut w = Vec::new();
            for c in 0..256u32 {
                let (s, m, k) = fp8_decode(c as u8);
                if m == 0 {
                    continue;
                }
                let e = (k + f as i32) as u32;
                let exact = (m as u64) << e;
                let tie = (2 * m as u64 + 1) << (e - 1);
                for mag in [exact, tie - 1, tie, tie + 1] {
                    w.push(at(mag, s));
                }
            }
            let nb = w.len().div_ceil(128);
            v.push((format!("grid ties f{f}"), w, wf, vec![f; nb], 128, f + 3));
        }
        v.push(("saturate".into(), (0..64).map(|i| at(15u64 << (20 + i % 30), i % 3 == 0)).collect(), wf, vec![0], 128, 2));
        // Arity: fracs one short (refusal before any work).
        v.push(("arity (refuse)".into(), vec![0; 129], wf, vec![1], 128, 1));
        v
    }

    /// Named single-element edits of an honest buffer: `(name, wide, code)`.
    pub fn edits(d: &Desc) -> Vec<(&'static str, u64, u8)> {
        let f = d.frac;
        let (t, hb) = (d.t, d.hb);
        let wtop = 1i128 << (d.w_bits - 1);
        let c6 = 0x7E; // exp 15 mant 6: the row below the top
        let (a6, h6) = row(c6, f);
        let c1 = 0x09; // exp 1 mant 1
        let (a1, h1) = row(c1, f);
        vec![
            ("zero", wide_of(0, f), 0),
            ("minus zero", wide_of(0, f), 0x80),
            ("plus one", wide_of(1, f), 0x00),
            ("t - 1 top", wide_of(t - 1, f), top(false)),
            ("-(t - 1) top", wide_of(-(t - 1), f), top(true)),
            ("t top (sat)", wide_of(t, f), top(false)),
            ("-t top (sat)", wide_of(-t, f), top(true)),
            ("t + 1 top (sat)", wide_of(t + 1, f), top(false)),
            ("mag 2^(w-1) - 1 (sat)", wide_of(wtop - 1, f), top(false)),
            ("mag -(2^(w-1) - 1) (sat)", wide_of(-(wtop - 1), f), top(true)),
            ("mag 2^(w-1) (refuse)", wide_of(wtop, f), top(false)),
            ("non-dyadic (refuse)", 0x1234_5678_9ABC_DEF1, 0),
            ("p/2 below (refuse)", (P - 1) / 2, top(false)),
            ("p/2 above (refuse)", (P - 1) / 2 + 1, top(true)),
            ("tie u = 0", wide_of(a6 + h6, f), c6),
            ("tie u = 2hb", wide_of(a6 - h6, f), c6),
            ("u = -1 (refuse)", wide_of(a6 + h6 + 1, f), c6),
            ("v = -1 (refuse)", wide_of(a6 - h6 - 1, f), c6),
            ("small tie hi", wide_of(a1 + h1, f), c1),
            ("small u < 0 (refuse)", wide_of(a1 + h1 + 1, f), c1),
            ("sat wrong sign (refuse)", wide_of(t, f), top(true)),
            ("sat wrong code (refuse)", wide_of(t + hb, f), c6),
            ("sat wrong code neg (refuse)", wide_of(-t, f), c6 | 0x80),
            ("subnormal", wide_of(row(0x03, f).0, f), 0x03),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;
    use crate::committed_cast_lean as ccl;
    use crate::fp8::Fp8;
    use crate::goldilocks::Goldilocks as B;
    #[cfg(not(feature = "field_k3"))]
    use crate::goldilocks::Ext as E;
    use crate::gpu_ref_models::to_u64;
    use zkml_reduction::dyadic::Dyadic;

    fn params(s: Site) -> ccl::LeanParams {
        ccl::LeanParams { frac_bits: s.frac, range_bits: s.range_bits, bound_w: s.bound_w, alphabet: ccl::Alphabet::Fp8 }
    }

    fn pin(s: Site, wide: &[u64], codes: &[u8]) -> Option<(Vec<Vec<u64>>, Vec<usize>)> {
        let w: Vec<B> = wide.iter().map(|&x| B::from(x)).collect();
        let o: Vec<Fp8> = codes.iter().map(|&c| <Fp8 as Dyadic>::from_bits(c as u32)).collect();
        let wit = ccl::build_witness(&w, &o, &params(s))?;
        Some((wit.cols.iter().map(|c| c.iter().map(|&x| to_u64(x)).collect()).collect(), wit.exceptions))
    }

    fn in_lane(s: Site) -> bool {
        desc(s).is_ok()
    }

    /// The model descriptor is the pin `layout` on every 8-slot site, and the
    /// model refuses exactly the sites this module does not own.
    #[test]
    fn model_desc_is_pin_layout() {
        let mut lane = 0;
        for s in all_sites() {
            let p = params(s);
            let got = desc(s);
            if !p.supported() {
                assert_eq!(got, Err(Refusal::Host), "{s:?}");
                continue;
            }
            let pin_slots = ccl::slots(&p).0.len();
            if pin_slots != 8 {
                assert_eq!(got, Err(Refusal::Lane("slots != 8")), "{s:?}");
                continue;
            }
            if p.row_halfulp() {
                assert_eq!(got, Err(Refusal::Lane("row regime")), "{s:?}");
                continue;
            }
            let d = got.unwrap_or_else(|e| panic!("{s:?}: {e:?}"));
            let lay = ccl::layout(&p);
            assert_eq!(d.n_cols, lay.n_cols, "{s:?}");
            assert_eq!((d.u_col, d.v_col), (lay.u_col, lay.v_col), "{s:?}");
            assert_eq!((&d.u_limb, &d.v_limb, &d.w_limb), (&lay.u_limb, &lay.v_limb, &lay.w_limb), "{s:?}");
            assert_eq!((d.w_bits, d.woff, d.t, d.hb), (p.w_bits(), p.woff(), p.t(), p.hb()), "{s:?}");
            assert_eq!(d.pow2f, to_u64(crate::wide::pow2::<B>(s.frac as i32)), "{s:?}");
            lane += 1;
        }
        // The layout rows: f 10 (8 columns) and f 11-26 (10).
        for f in 10..=26 {
            let d = desc(Site { frac: f, range_bits: 16, bound_w: true }).expect("production site in lane");
            assert_eq!(d.n_cols, if f == 10 { 8 } else { 10 }, "f {f}");
        }
        for f in [27, 38, 40, 43, 53] {
            assert!(desc(Site { frac: f, range_bits: 16, bound_w: true }).is_err(), "f {f} is L10's");
        }
        assert!(lane > 40, "the grid has {lane} in-lane sites");
    }

    /// OCP448: model == pin `build_witness` on every in-lane site, honest
    /// buffers with saturations at `t = 448 2^f`, and named single edits.
    #[test]
    fn model_witness_ocp448_is_pin_build_witness() {
        use crate::fp8::{Fp8Grid::Ocp448, Fp8GridOverride};
        let _g = Fp8GridOverride::set(Ocp448);
        let (mut cases, mut sats) = (0usize, 0usize);
        for s in all_sites().into_iter().filter(|&s| in_lane(s)) {
            let p = params(s);
            let d = desc_on(s, Ocp448).expect("in lane");
            assert_eq!((d.t, d.top_mant), (p.t(), 14), "{s:?}");
            assert_eq!(d.t, 448i128 << s.frac, "{s:?}");
            let (wide, codes) = honest_buf_ocp448(s.frac as u64 * 137 + s.range_bits as u64, 600, s.frac);
            assert!(codes.iter().all(|&c| c & 0x7F != 0x7F));
            let m = witness_on(s, Ocp448, &wide, &codes);
            let pw = pin(s, &wide, &codes);
            assert!(pw.is_some(), "{s:?}: the honest OCP448 fixture must build");
            assert_eq!(m.clone().ok(), pw, "{s:?} honest");
            sats += m.map(|w| w.1.len()).unwrap_or(0);
            let (t, f) = (d.t, s.frac);
            let edits: [(&str, u64, u8, bool); 9] = [
                ("t top (sat)", wide_of(t, f), 0x7E, true),
                ("-t top (sat)", wide_of(-t, f), 0xFE, true),
                ("t - 1 top", wide_of(t - 1, f), 0x7E, true),
                ("470 2^f top (sat)", wide_of(470i128 << f, f), 0x7E, true),
                ("t + 2^20 top (sat)", wide_of(t + (1 << 20), f), 0x7E, true),
                ("470 2^f code 0x7F", wide_of(470i128 << f, f), 0x7F, false),
                ("-480 2^f code 0xFF", wide_of(-(480i128 << f), f), 0xFF, false),
                ("t code 0x7F", wide_of(t, f), 0x7F, false),
                ("sat wrong sign", wide_of(t, f), 0xFE, false),
            ];
            for (name, w, c, ok) in edits {
                let (mut wd, mut cd) = (wide.clone(), codes.clone());
                wd[17] = w;
                cd[17] = c;
                let m = witness_on(s, Ocp448, &wd, &cd);
                assert_eq!(m.clone().ok(), pin(s, &wd, &cd), "{s:?} edit {name}");
                assert_eq!(m.is_ok(), ok, "{s:?} edit {name}: {m:?}");
                cases += 1;
            }
        }
        assert!(cases > 300 && sats > 40, "cases {cases} saturations {sats}");
    }

    /// Model witness == pin `build_witness` on every site routed to A2a: honest
    /// buffers over all 256 codes, then each edge as a single-element edit.
    #[test]
    fn model_witness_is_pin_build_witness() {
        let mut cases = 0;
        for s in all_sites().into_iter().filter(|&s| in_lane(s)) {
            let (wide, codes) = honest_buf(s.frac as u64 * 131 + s.range_bits as u64, 300, s.frac);
            let m = witness(s, &wide, &codes);
            let p = pin(s, &wide, &codes);
            assert!(p.is_some(), "{s:?}: the honest fixture must build");
            assert_eq!(m.ok(), p, "{s:?} honest");
            let d = desc(s).expect("in lane");
            for (name, w, c) in edits(&d) {
                let (mut wd, mut cd) = (wide.clone(), codes.clone());
                let at = 17 + (cases % 200);
                wd[at] = w;
                cd[at] = c;
                let m = witness(s, &wd, &cd);
                let p = pin(s, &wd, &cd);
                assert_eq!(m.clone().ok(), p, "{s:?} edit {name}");
                assert_eq!(m.is_err(), name.ends_with("(refuse)"), "{s:?} edit {name}: {m:?}");
                cases += 1;
            }
        }
        // Length mismatch: both refuse.
        let s = Site { frac: 22, range_bits: 16, bound_w: true };
        assert_eq!(witness(s, &[0, 0], &[0]), Err(Refusal::Host));
        assert!(pin(s, &[0, 0], &[0]).is_none());
        assert!(cases > 500, "{cases} edit cases");
    }

    /// Several `WIT_CHUNK`s with planted saturations in chunks 0, 1 and 3, as
    /// the pin's own order gate (`tests.rs`, the parallel witness gate).
    #[test]
    fn model_witness_multi_chunk_order() {
        let chunk = 1usize << 14;
        for s in [Site { frac: 10, range_bits: 16, bound_w: true }, Site { frac: 22, range_bits: 16, bound_w: true }] {
            let n = 4 * chunk + 5;
            let (mut wide, mut codes) = honest_buf(7, n, s.frac);
            // The fixture saturates some top codes itself; clear them first.
            for i in 0..n {
                if codes[i] & 0x7F == 0x7F {
                    codes[i] = 0;
                    wide[i] = 0;
                }
            }
            let t = 15i128 << (s.frac + 5);
            let planted = vec![0, 3, 7, chunk + 1, chunk + 2, 3 * chunk + 9, n - 1];
            for (k, &i) in planted.iter().enumerate() {
                wide[i] = wide_of(t + 1 + k as i128, s.frac);
                codes[i] = top(false);
            }
            let m = witness(s, &wide, &codes).expect("honest");
            assert_eq!(m.1, planted, "{s:?}");
            assert_eq!(Some(m), pin(s, &wide, &codes), "{s:?}");
        }
    }

    // The zc and eq models take GF(p^2) (`F2`) values.
    #[cfg(not(feature = "field_k3"))]
    fn e_of(x: F2) -> E {
        E::new(B::from(x.0), B::from(x.1))
    }

    /// Model zc row == pin `zc_rows` at every index, mutation off and on.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn model_zc_row_is_pin_zc_rows() {
        let sites = [
            Site { frac: 10, range_bits: 16, bound_w: true },
            Site { frac: 11, range_bits: 16, bound_w: true },
            Site { frac: 26, range_bits: 16, bound_w: true },
            Site { frac: 15, range_bits: 20, bound_w: true },
            Site { frac: 36, range_bits: 20, bound_w: false },
        ];
        for s in sites {
            let d = desc(s).expect("in lane");
            for n_vars in [1usize, 2, 5, 9] {
                let n = 1usize << n_vars;
                let (wide, codes) = honest_buf(n as u64 + s.frac as u64, n, s.frac);
                let (cols, exc) = witness(s, &wide, &codes).expect("honest");
                let p = params(s);
                let w: Vec<B> = wide.iter().map(|&x| B::from(x)).collect();
                let o: Vec<Fp8> = codes.iter().map(|&c| <Fp8 as Dyadic>::from_bits(c as u32)).collect();
                let wit = ccl::build_witness(&w, &o, &p).expect("honest");
                let mut r = Rng(99 + n as u64);
                let tau: Vec<F2> = (0..n_vars).map(|_| (r.next() % P, r.next() % P)).collect();
                let tau_e: Vec<E> = tau.iter().map(|&x| e_of(x)).collect();
                let lay = ccl::layout(&p);
                for zero_f in [false, true] {
                    zkml_reduction::committed_cast_lean::MUT_DROP_Z1.with(|c| c.set(zero_f));
                    let rows = ccl::zc_rows(&wit, &lay, &p, n, &tau_e);
                    let m = zc_rows(&d, &cols, &exc, &tau, zero_f);
                    zkml_reduction::committed_cast_lean::MUT_DROP_Z1.with(|c| c.set(false));
                    for (i, mr) in m.iter().enumerate() {
                        let (pw, pfg) = rows(i);
                        assert_eq!(pw, e_of(mr.0), "{s:?} n {n} i {i} w");
                        for sl in 0..2 {
                            for k in 0..2 {
                                assert_eq!(pfg[sl][k], e_of(mr.1[sl][k]), "{s:?} n {n} i {i} slot {sl} {k} zero_f {zero_f}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The model `eq` is the pin `eq_weights_ext` (LSB first).
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn model_eq_is_pin_eq_weights() {
        let mut r = Rng(5);
        for nv in 0..8 {
            let tau: Vec<F2> = (0..nv).map(|_| (r.next() % P, r.next() % P)).collect();
            let tau_e: Vec<E> = tau.iter().map(|&x| e_of(x)).collect();
            let pe = ccl::eq_weights_ext(&tau_e);
            let me = eq(&tau);
            assert_eq!(pe.len(), me.len());
            for (a, b) in pe.iter().zip(&me) {
                assert_eq!(*a, e_of(*b));
            }
        }
    }

    /// The pin blocked cast as (codes, operand), or its refusal.
    fn pin_cb(wide: &[u64], wf: u32, fracs: &[u32], block: usize, tf: u32) -> Option<(Vec<u8>, Vec<u64>)> {
        let w: Vec<B> = wide.iter().map(|&x| B::from(x)).collect();
        let q = crate::cast::cast_values_blocked_checked::<B, Fp8>(&w, wf, fracs, block).ok()?;
        let re = crate::cast::blocked_operand_field::<B, Fp8>(&q, fracs, block, tf);
        Some((q.iter().map(|&c| <Fp8 as Dyadic>::to_bits(c) as u8).collect(), re.iter().map(|&x| to_u64(x)).collect()))
    }

    /// OCP448: model blocked cast == host `quantize_dyadic_on` + the pin
    /// operand on every edge class; no 0x7F/0xFF; refusals as PIERRE480.
    #[test]
    fn model_cast_blocked_ocp448_is_host() {
        use crate::fp8::Fp8Grid::Ocp448;
        let (mut cases, mut differ) = (0usize, 0usize);
        for (name, wide, wf, fracs, block, tf) in cb_classes() {
            let m = cast_blocked_on(Ocp448, &wide, wf, &fracs, block, tf);
            let pierre = cast_blocked(&wide, wf, &fracs, block, tf);
            assert_eq!(m.as_ref().err(), pierre.as_ref().err(), "{name}");
            let (Ok((codes, op)), Ok((pc, _))) = (m, pierre) else { continue };
            let p2 = crate::wide::pow2::<B>(wf as i32);
            let q: Vec<Fp8> = wide
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let (s, mag) = crate::wide::decompose_exact_dyadic_at(B::from(x), p2, 62).expect("decode");
                    Fp8::quantize_dyadic_on(Ocp448, s, mag, -(fracs[i / block] as i32))
                })
                .collect();
            let want: Vec<u8> = q.iter().map(|&c| <Fp8 as Dyadic>::to_bits(c) as u8).collect();
            assert_eq!(codes, want, "{name}: codes");
            assert!(codes.iter().all(|&c| c & 0x7F != 0x7F), "{name}: NaN code");
            let re = crate::cast::blocked_operand_field::<B, Fp8>(&q, &fracs, block, tf);
            assert_eq!(op, re.iter().map(|&x| to_u64(x)).collect::<Vec<_>>(), "{name}: operand");
            differ += codes.iter().zip(&pc).filter(|(a, b)| a != b).count();
            cases += 1;
        }
        assert!(cases > 100 && differ > 100, "cases {cases} differ {differ}");
    }

    /// Model blocked cast == the pin pair on every edge class.
    #[test]
    fn model_cast_blocked_is_pin() {
        let mut cases = 0;
        for (name, wide, wf, fracs, block, tf) in cb_classes() {
            let m = cast_blocked(&wide, wf, &fracs, block, tf);
            if matches!(m, Err(CbRefusal::Arity)) {
                assert!(name.ends_with("(refuse)"), "{name}");
                continue;
            }
            let p = pin_cb(&wide, wf, &fracs, block, tf);
            assert_eq!(m.clone().ok(), p, "{name}");
            assert_eq!(m.is_err(), name.ends_with("(refuse)"), "{name}: {m:?}");
            cases += 1;
        }
        // Every code reached at least once by the grid classes.
        let mut seen = [false; 256];
        for (_, wide, wf, fracs, block, tf) in cb_classes() {
            if let Ok((c, _)) = cast_blocked(&wide, wf, &fracs, block, tf) {
                c.iter().for_each(|&x| seen[x as usize] = true);
            }
        }
        let n_seen = seen.iter().filter(|&&s| s).count();
        assert!(n_seen >= 250, "codes reached: {n_seen}");
        assert!(cases > 100, "{cases} cases");
    }

    /// An 8-slot layout in the row regime or bf16 needs `bound_w =
    /// false`. Every production `site_params_of` layout with 8 slots is fp8 and
    /// scaled, and each such edge layout of `edges::a2a` is off the site grid.
    // The edges module is GF(p^2) only.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn eight_slot_row_and_bf16_layouts_are_off_the_site_grid() {
        use crate::gpu1to1::edges::{self as ed, a2a as ea};
        let mut eight = 0;
        for f in 0..=70u32 {
            let p8 = ccl::site_params_of::<Fp8>(f);
            if p8.supported() && ccl::slots(&p8).0.len() == 8 {
                assert!(!p8.row_halfulp(), "fp8 f {f}: 8 slots in the row regime");
                assert!((10..=26).contains(&f), "fp8 f {f}: 8 slots outside f 10-26");
                eight += 1;
            }
            let pb = ccl::site_params_of::<zkml_reduction::bf16::Bf16>(f);
            if pb.supported() {
                assert_ne!(ccl::slots(&pb).0.len(), 8, "bf16 f {f}: 8 slots");
            }
        }
        assert_eq!(eight, 17, "fp8 site fracs with 8 slots");
        let mut off = Vec::new();
        for x in ea::cases().into_iter().chain(ea::big_cases()) {
            if let ea::Kind::Param { p, in_lane: true, .. } = &x.kind {
                let lp = ed::lean_params(p);
                if lp.row_halfulp() {
                    let site = match p.alphabet {
                        ed::Alphabet::Fp8 => ccl::site_params_of::<Fp8>(p.f),
                        ed::Alphabet::Bf16 => ccl::site_params_of::<zkml_reduction::bf16::Bf16>(p.f),
                    };
                    assert_ne!(lp, site, "{}: an 8-slot row layout on the site grid", x.name);
                    assert!(!p.bound_w, "{}: bound_w", x.name);
                    off.push(x.name.clone());
                }
            }
        }
        eprintln!("[A2A-Y7] off-grid 8-slot row/bf16 layouts: {} {:?}", off.len(), off);
        assert_eq!(off.len(), 15, "Y-L9-7 count");
    }

    /// The model embed is the pin `embed_i128` on the K6 edge set.
    #[test]
    fn model_embed_is_pin_embed() {
        let two64 = 1i128 << 64;
        for v in [0, 1, -1, 1i128 << 63, -(1i128 << 63), two64 - 1, -(two64 - 1), two64, -two64, two64 + 1, -(two64 + 1), 1i128 << 100, -(1i128 << 100), P as i128, -(P as i128)] {
            assert_eq!(embed(v), to_u64(ccl::embed_i128(v)), "{v}");
        }
    }
}
