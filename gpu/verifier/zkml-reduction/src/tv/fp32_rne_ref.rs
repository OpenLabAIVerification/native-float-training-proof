//! Integer-only IEEE-754 binary32 reference for the A9 gadgets (spec section
//! 4.1 to 4.6): unpack, add, mul, div, sqrt and cast-in, each with
//! round-to-nearest-even and no Inf or NaN. Author: Deepak Buddha (Lane 6).
//!
//! Every value is held as `(s, e, f, h)` with `M = f + 2^23 h` (1 limb of 24
//! bits at the shared range table, RT = 24) and `value = (-1)^s M 2^(max(e,1) -
//! 150)`. The functions use `u64`/`u128` integers only; the tests compare them
//! with the hardware `f32` operations (correctly rounded IEEE) and with hand
//! constants. Inputs with the exponent code 255 (Inf, NaN) and results above
//! the largest normal are refused by name: the recipe has no such code.
//!
//! Intermediate bounds (spec 4.3), asserted through [`Trace::max_bits`]: add
//! `N < 2^52`, mul `P < 2^48`, div `Mx 2^D < 2^51`, sqrt `N, q^2 < 2^52`; all
//! below `p = 2^64 - 2^32 + 1`, so with 1 limb nothing wraps.

use super::gl;

/// Refusals by name (4.1: "no Inf/NaN code can enter").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Exponent code 255 on an input.
    NanOrInf,
    /// A result above the largest normal.
    Overflow,
    /// Division by +-0 (spec 4.2: "y = 0 refused by name").
    DivByZero,
    /// Square root of a negative nonzero value.
    SqrtOfNegative,
    /// A cast-in value outside `|N| < 2^62`, or not canonical.
    CastRange,
    /// A negative nonzero operand of [`min_nonneg`] (the A10 clamp).
    NegativeOperand,
    /// An optimizer word outside its domain (`lr`, `eps`, `max_norm`,
    /// `clip_eps` > 0; `wd` >= 0; `beta` in [0, 1)) or the step index `t = 0`.
    HyperDomain,
}

impl Refusal {
    pub fn name(self) -> &'static str {
        match self {
            Refusal::NanOrInf => "fp32 nan or inf refused by name",
            Refusal::Overflow => "fp32 result above the largest normal refused by name",
            Refusal::DivByZero => "fp32 division by zero refused by name",
            Refusal::SqrtOfNegative => "fp32 sqrt of a negative value refused by name",
            Refusal::CastRange => "fp32 cast-in outside |N| < 2^62 refused by name",
            Refusal::NegativeOperand => "fp32 min of a negative operand refused by name",
            Refusal::HyperDomain => "fp32 optimizer word or step index outside its domain refused by name",
        }
    }
}

/// Knobs of the gadgets. [`RneCfg::SPEC`] is the design of 4.2; every other
/// value is a planted mutant of the reference, used to show that the KAT set
/// has teeth (spec 4.6: "each mutant must fail at least 1 vector").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RneCfg {
    /// `dc = min(d, clamp)`: 27 = 24 bits + guard + round + sticky.
    pub clamp: u32,
    /// Drop the sticky term `S`.
    pub drop_sticky: bool,
    /// Round ties away from zero: `inc = G`.
    pub ties_away: bool,
    /// Skip the renormalization on a carry out of the mantissa.
    pub no_carry_renorm: bool,
    /// Flush subnormal results to zero.
    pub flush_subnormal: bool,
    /// Exact cancellation gives -0 (the rule is +0).
    pub cancel_neg_zero: bool,
    /// Division and sqrt drop `[rem != 0]` from the sticky.
    pub drop_rem_sticky: bool,
}

impl RneCfg {
    pub const SPEC: RneCfg = RneCfg {
        clamp: 27,
        drop_sticky: false,
        ties_away: false,
        no_carry_renorm: false,
        flush_subnormal: false,
        cancel_neg_zero: false,
        drop_rem_sticky: false,
    };

    /// The planted mutants, by name.
    pub fn mutants() -> Vec<(&'static str, RneCfg)> {
        let b = Self::SPEC;
        vec![
            ("drop_sticky", RneCfg { drop_sticky: true, ..b }),
            ("ties_away", RneCfg { ties_away: true, ..b }),
            ("no_carry_renorm", RneCfg { no_carry_renorm: true, ..b }),
            ("clamp_16", RneCfg { clamp: 16, ..b }),
            ("flush_subnormal", RneCfg { flush_subnormal: true, ..b }),
            ("cancel_neg_zero", RneCfg { cancel_neg_zero: true, ..b }),
            ("drop_rem_sticky", RneCfg { drop_rem_sticky: true, ..b }),
        ]
    }
}

/// What one gadget run did (the witness facts of 4.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    /// Bit length of the largest intermediate integer.
    pub max_bits: u32,
    /// The right shift `D` of `RNE-ROUND(N, D)` (0 if exact).
    pub shift: u32,
    pub guard: bool,
    pub sticky: bool,
    pub lsb: bool,
    pub inc: bool,
    /// The rounding carried out of the 24-bit mantissa.
    pub carry: bool,
    /// The result differs from the exact value (IEEE inexact flag).
    pub inexact: bool,
}

/// An unpacked FP32: `value = (-1)^s M 2^(max(e,1) - 150)`, `M = f + 2^23 h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unpacked {
    pub s: u32,
    pub e: u32,
    pub f: u32,
    pub h: u32,
}

impl Unpacked {
    /// The 24-bit significand.
    pub fn mant(&self) -> u64 {
        self.f as u64 + ((self.h as u64) << 23)
    }
    /// `max(e, 1)`: the exponent code a subnormal shares with the least normal.
    pub fn exp_eff(&self) -> i32 {
        self.e.max(1) as i32
    }
    /// The 32-bit compare key of `|x|`: `(e << 23) | f`.
    pub fn key(&self) -> u32 {
        (self.e << 23) | self.f
    }
    /// The 4 committed cells with their lookup widths (4.1): `f` (23),
    /// `e` (8), `254 - e` (8), `e - h` (8).
    pub fn lookups(&self) -> [(u32, u32); 4] {
        [(self.f, 23), (self.e, 8), (254 - self.e, 8), (self.e - self.h, 8)]
    }
    /// The identities `s(1-s) = 0`, `h(1-h) = 0`, `e(1-h) = 0` over the field.
    pub fn identities_hold(&self) -> bool {
        let one = 1u64;
        let z = |a: u32, b: u32| gl::mul(a as u64, gl::sub(one, b as u64)) == 0;
        z(self.s, self.s) && z(self.h, self.h) && z(self.e, self.h)
    }
    /// The bit pattern again.
    pub fn bits(&self) -> u32 {
        (self.s << 31) | (self.e << 23) | self.f
    }
}

/// Unpack (4.1): refuses the exponent code 255; `h = 1` iff the code is nonzero.
pub fn unpack(bits: u32) -> Result<Unpacked, Refusal> {
    let (s, e, f) = (bits >> 31, (bits >> 23) & 0xFF, bits & 0x7F_FFFF);
    if e == 255 {
        return Err(Refusal::NanOrInf);
    }
    Ok(Unpacked { s, e, f, h: (e != 0) as u32 })
}

fn bit_len(n: u64) -> u32 {
    64 - n.leading_zeros()
}

fn zero(sign: u32) -> u32 {
    sign << 31
}

/// `RNE-ROUND` and the renormalization (4.2): the exact value `n 2^e2`, plus
/// `sticky_in` for a nonzero part below `n`, rounded to FP32.
fn rne_round(cfg: RneCfg, sign: u32, n: u64, e2: i32, sticky_in: bool, tr: &mut Trace) -> Result<u32, Refusal> {
    assert!(n != 0, "rne_round on 0");
    let bl = bit_len(n);
    tr.max_bits = tr.max_bits.max(bl);
    let be = bl as i32 - 1 + e2 + 127;
    let normal = be >= 1;
    // D: the least significant kept bit is 2^(top - 23), or 2^-149 below 2^-126.
    let d: i32 = if normal { bl as i32 - 24 } else { -149 - e2 };
    let (q, g, low, lsb);
    if d <= 0 {
        assert!(!sticky_in, "sticky below an exact left shift");
        q = (n as u128) << (-d) as u32;
        (g, low) = (false, false);
        lsb = q & 1 == 1;
    } else {
        let dd = d as u32;
        let n128 = n as u128;
        if dd >= 129 {
            q = 0;
            g = false;
            low = true;
        } else {
            q = if dd >= 128 { 0 } else { n128 >> dd };
            let rem = if dd >= 128 { n128 } else { n128 & ((1u128 << dd) - 1) };
            g = (rem >> (dd - 1)) & 1 == 1;
            low = rem & ((1u128 << (dd - 1)) - 1) != 0;
        }
        lsb = q & 1 == 1;
        tr.shift = dd;
    }
    let s_true = low || sticky_in;
    let s = s_true && !cfg.drop_sticky;
    let inc = if cfg.ties_away { g } else { g && (s || lsb) };
    let mut q = q + inc as u128;
    let carry = normal && q == 1 << 24;
    if carry && cfg.no_carry_renorm {
        q = 1 << 23;
    }
    tr.guard = g;
    tr.sticky = s;
    tr.lsb = lsb;
    tr.inc = inc;
    tr.carry = carry;
    tr.inexact = g || s_true;
    if !normal && cfg.flush_subnormal {
        return Ok(zero(sign));
    }
    let mag = if normal { ((be - 1) as u128) << 23 } else { 0 } + q;
    if mag >= 0x7F80_0000 {
        return Err(Refusal::Overflow);
    }
    Ok((sign << 31) | mag as u32)
}

/// `x + y` (4.2 add): swap so `|x| >= |y|`, `d = ex' - ey'`, `dc = min(d,
/// clamp)`, `N = Mx 2^dc +- My'` (`y` is the sticky marker 1 above the
/// clamp), exact `-0` rules, then `RNE-ROUND`.
pub fn add_t(cfg: RneCfg, xb: u32, yb: u32) -> Result<(u32, Trace), Refusal> {
    let (mut x, mut y) = (unpack(xb)?, unpack(yb)?);
    let mut tr = Trace::default();
    if x.mant() == 0 && y.mant() == 0 {
        return Ok((zero(x.s & y.s), tr));
    }
    if y.key() > x.key() {
        std::mem::swap(&mut x, &mut y);
    }
    let (mx, my) = (x.mant(), y.mant());
    let d = x.exp_eff() - y.exp_eff();
    assert!(d >= 0, "ordered by magnitude");
    let (dc, yi) = if my == 0 {
        (0, 0)
    } else if d <= cfg.clamp as i32 {
        (d, my)
    } else {
        (cfg.clamp as i32, 1)
    };
    let xs = mx << dc;
    let n = if x.s == y.s { xs + yi } else { xs - yi };
    tr.max_bits = bit_len(n).max(bit_len(xs));
    assert!(tr.max_bits <= 52, "add bound 2^52");
    if n == 0 {
        return Ok((zero(if cfg.cancel_neg_zero { x.s } else { 0 }), tr));
    }
    let r = rne_round(cfg, x.s, n, x.exp_eff() - dc - 150, false, &mut tr)?;
    Ok((r, tr))
}

/// `x * y` (4.2 mul): `P = Mx My < 2^48`, then `RNE-ROUND`.
pub fn mul_t(cfg: RneCfg, xb: u32, yb: u32) -> Result<(u32, Trace), Refusal> {
    let (x, y) = (unpack(xb)?, unpack(yb)?);
    let sign = x.s ^ y.s;
    let p = x.mant() * y.mant();
    let mut tr = Trace { max_bits: bit_len(p), ..Trace::default() };
    assert!(tr.max_bits <= 48, "mul bound 2^48");
    if p == 0 {
        return Ok((zero(sign), tr));
    }
    let r = rne_round(cfg, sign, p, x.exp_eff() + y.exp_eff() - 300, false, &mut tr)?;
    Ok((r, tr))
}

/// `x / y` (4.2 div): `Mx 2^D = q My + rem`, `q` in `[2^25, 2^26)`, sticky
/// `[rem != 0]`; `y = 0` is refused by name.
pub fn div_t(cfg: RneCfg, xb: u32, yb: u32) -> Result<(u32, Trace), Refusal> {
    let (x, y) = (unpack(xb)?, unpack(yb)?);
    let sign = x.s ^ y.s;
    if y.mant() == 0 {
        return Err(Refusal::DivByZero);
    }
    if x.mant() == 0 {
        return Ok((zero(sign), Trace::default()));
    }
    let (mx, my) = (x.mant(), y.mant());
    let d0 = 25 + bit_len(my) as i32 - bit_len(mx) as i32;
    assert!(d0 >= 0);
    let d = if (mx as u128) << d0 < (my as u128) << 25 { d0 + 1 } else { d0 };
    let num = (mx as u128) << d;
    assert!(num < 1 << 51, "div bound 2^51");
    let (q, rem) = ((num / my as u128) as u64, num % my as u128);
    assert!((1 << 25..1 << 26).contains(&q), "q in [2^25, 2^26)");
    let mut tr = Trace { max_bits: bit_len(num as u64), ..Trace::default() };
    let sticky = rem != 0 && !cfg.drop_rem_sticky;
    let r = rne_round(cfg, sign, q, x.exp_eff() - y.exp_eff() - d, sticky, &mut tr)?;
    tr.inexact = rem != 0 || tr.inexact;
    Ok((r, tr))
}

fn isqrt(n: u64) -> u64 {
    let (mut x, mut r, mut bit) = (n, 0u64, 1u64 << 62);
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= r + bit {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    r
}

/// `sqrt(x)` (4.2 sqrt): `N = Mx 2^k` in `[2^50, 2^52)` with `E0 - k` even,
/// `q^2 <= N < (q+1)^2`, `rem in [0, 2q]`, sticky `[rem != 0]`. `sqrt(+-0) =
/// +-0`; a negative nonzero value is refused by name.
pub fn sqrt_t(cfg: RneCfg, xb: u32) -> Result<(u32, Trace), Refusal> {
    let x = unpack(xb)?;
    if x.mant() == 0 {
        return Ok((zero(x.s), Trace::default()));
    }
    if x.s == 1 {
        return Err(Refusal::SqrtOfNegative);
    }
    let mx = x.mant();
    let e0 = x.exp_eff() - 150;
    let bx = bit_len(mx) as i32;
    let k = if (e0 - (51 - bx)) & 1 == 0 { 51 - bx } else { 52 - bx };
    let n = mx << k;
    assert!((1u64 << 50..1u64 << 52).contains(&n), "sqrt bound 2^52");
    let q = isqrt(n);
    let rem = n - q * q;
    assert!(rem <= 2 * q, "rem in [0, 2q]");
    let mut tr = Trace { max_bits: bit_len(n), ..Trace::default() };
    let sticky = rem != 0 && !cfg.drop_rem_sticky;
    let r = rne_round(cfg, 0, q, (e0 - k) / 2, sticky, &mut tr)?;
    tr.inexact = rem != 0 || tr.inexact;
    Ok((r, tr))
}

/// Cast-in (4.2): an exact wide gradient `g` (a field element holding a signed
/// integer `N`, `|N| < 2^62`: `N = g` below `2^62`, `N = g - p` above `p -
/// 2^62`) times `2^exp2`, to FP32. Zero is `+0`.
pub fn cast_in_t(cfg: RneCfg, g: u64, exp2: i32) -> Result<(u32, Trace), Refusal> {
    let lim = 1u64 << 62;
    if g >= gl::P {
        return Err(Refusal::CastRange);
    }
    let (sign, mag) = if g < lim {
        (0, g)
    } else if gl::P - g < lim {
        (1, gl::P - g)
    } else {
        return Err(Refusal::CastRange);
    };
    if mag == 0 {
        return Ok((0, Trace::default()));
    }
    let mut tr = Trace::default();
    let r = rne_round(cfg, sign, mag, exp2, false, &mut tr)?;
    Ok((r, tr))
}

pub fn add(x: u32, y: u32) -> Result<u32, Refusal> {
    add_t(RneCfg::SPEC, x, y).map(|r| r.0)
}
pub fn mul(x: u32, y: u32) -> Result<u32, Refusal> {
    mul_t(RneCfg::SPEC, x, y).map(|r| r.0)
}
pub fn div(x: u32, y: u32) -> Result<u32, Refusal> {
    div_t(RneCfg::SPEC, x, y).map(|r| r.0)
}
pub fn sqrt(x: u32) -> Result<u32, Refusal> {
    sqrt_t(RneCfg::SPEC, x).map(|r| r.0)
}
pub fn cast_in(g: u64, exp2: i32) -> Result<u32, Refusal> {
    cast_in_t(RneCfg::SPEC, g, exp2).map(|r| r.0)
}

// ---- A10 clip (TV-C07) and the C-D4 bias-correction chain

/// The FP32 bit pattern of `1.0`.
pub const ONE: u32 = 0x3F80_0000;
/// Leaves of the A10 norm tree at Llama Nano 8M (`8,655,104 <= 2^24`).
pub const NORM_TREE_LOG: u32 = 24;

/// `x - y` as `x + (-y)`: the negation flips the sign bit, which is exact.
pub fn sub(x: u32, y: u32) -> Result<u32, Refusal> {
    add(x, y ^ 0x8000_0000)
}

/// A finite word above 0 (`+0`, `-0`, negatives, Inf and NaN fail).
pub fn is_finite_pos(b: u32) -> bool {
    let k = b & 0x7FFF_FFFF;
    b >> 31 == 0 && k != 0 && k < 0x7F80_0000
}

/// A finite word with value >= 0 (`-0` passes: it equals 0).
pub fn is_finite_nonneg(b: u32) -> bool {
    let k = b & 0x7FFF_FFFF;
    (b >> 31 == 0 || k == 0) && k < 0x7F80_0000
}

/// A word with value in [0, 1) (`-0` passes; Inf and NaN fail).
pub fn is_unit_interval(b: u32) -> bool {
    let k = b & 0x7FFF_FFFF;
    (b >> 31 == 0 || k == 0) && k < ONE
}

/// `min(a, b)` of 2 non-negative finite words (the A10 clamp): on such words
/// the IEEE order is the integer order of the keys `bits & 0x7FFF_FFFF`, so
/// the result is the bit select `w ? a : b`, `w = [key a < key b]`, with no
/// FP compare and no branch. A tie returns `b`. `-0` counts as non-negative.
pub fn min_nonneg(a: u32, b: u32) -> Result<u32, Refusal> {
    let (ka, kb) = (a & 0x7FFF_FFFF, b & 0x7FFF_FFFF);
    unpack(a)?;
    unpack(b)?;
    if (a >> 31 == 1 && ka != 0) || (b >> 31 == 1 && kb != 0) {
        return Err(Refusal::NegativeOperand);
    }
    let m = 0u32.wrapping_sub((ka < kb) as u32);
    Ok((a & m) | (b & !m))
}

/// `nu = SUM g_i^2` in the declared order (A10, decision C-D2): every square
/// and every add is FP32 RNE, as 1 perfect binary tree over `2^log_n` leaves
/// (`g` padded with `+0`). Leaf `i` is `g_i^2`; node `(l, j)` adds its children
/// `(l - 1, 2j)` and `(l - 1, 2j + 1)`. An all-pad subtree sums to `+0`
/// exactly, so it is not computed. The top 6 levels split the work into
/// subtrees on threads and join them in the same tree order.
pub fn sq_tree_sum(g: &[u32], log_n: u32) -> Result<u32, Refusal> {
    assert!(log_n < 40 && g.len() <= 1usize << log_n, "the leaves fit the tree");
    fn subtree(g: &[u32], lo: usize, log: u32) -> Result<u32, Refusal> {
        if lo >= g.len() {
            return Ok(0);
        }
        if log == 0 {
            return mul(g[lo], g[lo]);
        }
        let h = 1usize << (log - 1);
        add(subtree(g, lo, log - 1)?, subtree(g, lo + h, log - 1)?)
    }
    let split = log_n.min(6);
    let lg = log_n - split;
    let parts: Vec<Result<u32, Refusal>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..1usize << split).map(|k| s.spawn(move || subtree(g, k << lg, lg))).collect();
        hs.into_iter().map(|h| h.join().expect("norm subtree thread")).collect()
    });
    let mut lvl = parts.into_iter().collect::<Result<Vec<u32>, Refusal>>()?;
    while lvl.len() > 1 {
        lvl = lvl.chunks(2).map(|p| add(p[0], p[1])).collect::<Result<_, _>>()?;
    }
    Ok(lvl[0])
}

/// The A10 tail words. No `Debug`: `c` and the norm are secret in a proof.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ClipTail {
    pub nu: u32,
    pub norm: u32,
    pub denom: u32,
    pub ratio: u32,
    pub c: u32,
}

/// The A10 tail: `norm = sqrt(nu)`, `denom = norm + clip_eps`, `ratio =
/// max_norm / denom`, `c = min(ratio, 1)` (PyTorch `clip_grad_norm_`), each
/// op FP32 RNE. `c = 1.0` exactly when `ratio >= 1`. `max_norm` and
/// `clip_eps` must be finite and above 0 ([`Refusal::HyperDomain`]).
pub fn clip_tail(nu: u32, max_norm: u32, clip_eps: u32) -> Result<ClipTail, Refusal> {
    unpack(max_norm)?;
    unpack(clip_eps)?;
    if !is_finite_pos(max_norm) || !is_finite_pos(clip_eps) {
        return Err(Refusal::HyperDomain);
    }
    let norm = sqrt(nu)?;
    let denom = add(norm, clip_eps)?;
    let ratio = div(max_norm, denom)?;
    let c = min_nonneg(ratio, ONE)?;
    Ok(ClipTail { nu, norm, denom, ratio, c })
}

/// The public A9 words of step `t` (decision C-D4), an FP32 RNE chain with
/// no `f64` and no `powi`: `b1_pow = beta1^t` by `t - 1` RNE products from
/// `beta1` (`b2_pow` likewise), `bc = 1 - b_pow`, `bc2s = sqrt(bc2)`,
/// `negstep = -(lr / bc1)`, `wdfac = 1 - lr wd`, `omb = 1 - beta`. The A9 op
/// order uses `negstep` and `bc2s`; `inv_bc1 = 1 / bc1` and `inv_sqrt_bc2 =
/// 1 / bc2s` are the same chain in reciprocal form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdamHyper {
    pub wdfac: u32,
    pub b1: u32,
    pub omb1: u32,
    pub b2: u32,
    pub omb2: u32,
    pub bc2s: u32,
    pub eps: u32,
    pub negstep: u32,
    pub b1_pow: u32,
    pub b2_pow: u32,
    pub bc1: u32,
    pub bc2: u32,
    pub inv_bc1: u32,
    pub inv_sqrt_bc2: u32,
}

impl AdamHyper {
    /// The 14 words in the device order of `tv_adam_hyper_kernel`.
    pub fn words(&self) -> [u32; 14] {
        [
            self.wdfac,
            self.b1,
            self.omb1,
            self.b2,
            self.omb2,
            self.bc2s,
            self.eps,
            self.negstep,
            self.b1_pow,
            self.b2_pow,
            self.bc1,
            self.bc2,
            self.inv_bc1,
            self.inv_sqrt_bc2,
        ]
    }
}

/// [`AdamHyper`] of step `t >= 1` from the FP32 words of the recipe. NaN or
/// Inf is [`Refusal::NanOrInf`]; `t = 0`, `lr <= 0`, `wd < 0`, `beta` outside
/// [0, 1) and `eps <= 0` are [`Refusal::HyperDomain`]. In the domain `bc1`
/// and `bc2` are above 0, so no division by 0 is reachable.
pub fn adam_hyper(t: u32, lr: u32, wd: u32, beta1: u32, beta2: u32, eps: u32) -> Result<AdamHyper, Refusal> {
    for w in [lr, wd, beta1, beta2, eps] {
        unpack(w)?;
    }
    let dom = t >= 1
        && is_finite_pos(lr)
        && is_finite_nonneg(wd)
        && is_unit_interval(beta1)
        && is_unit_interval(beta2)
        && is_finite_pos(eps);
    if !dom {
        return Err(Refusal::HyperDomain);
    }
    let (mut b1_pow, mut b2_pow) = (beta1, beta2);
    for _ in 1..t {
        b1_pow = mul(b1_pow, beta1)?;
        b2_pow = mul(b2_pow, beta2)?;
    }
    let bc1 = sub(ONE, b1_pow)?;
    let bc2 = sub(ONE, b2_pow)?;
    let bc2s = sqrt(bc2)?;
    Ok(AdamHyper {
        wdfac: sub(ONE, mul(lr, wd)?)?,
        b1: beta1,
        omb1: sub(ONE, beta1)?,
        b2: beta2,
        omb2: sub(ONE, beta2)?,
        bc2s,
        eps,
        negstep: div(lr, bc1)? ^ 0x8000_0000,
        b1_pow,
        b2_pow,
        bc1,
        bc2,
        inv_bc1: div(ONE, bc1)?,
        inv_sqrt_bc2: div(ONE, bc2s)?,
    })
}

// ---- The split relation of the RNE core (twin of the `tv_chk_core` bounds)

/// `q 2^dpos + g 2^(dpos - 1) + rlo mod p` (`dpos <= 63`), the field form of
/// the split relation of a record core. Alone it does not fix the split: for
/// `dpos >= 39` the term `q 2^dpos` (`q < 2^24`) can wrap mod p.
pub fn core_split_field(dpos: u32, q: u64, g: u64, rlo: u64) -> u64 {
    assert!(dpos <= 63, "dpos is clamped to 63");
    let half = if dpos == 0 { 0 } else { 1u64 << (dpos - 1) };
    gl::add(gl::add(gl::mul(q, 1u64 << dpos), gl::mul(g, half)), rlo)
}

/// The split relation with the bounds of `tv_chk_core`: canonical cells,
/// `l <= 62`, `dpos <= 63`, `g` a bit with `g <= [dpos != 0]`, `rlo <
/// 2^(dpos - 1)` (`rlo = 0` at `dpos = 0`), `q < 2^qbits` with `qbits =
/// min(24, max(62 - dpos, 0))`, and the field relation equal to `nsh`. The
/// bounds keep `q 2^dpos + g 2^(dpos - 1) + rlo < 2^62 < p`, so the field
/// relation is the integer one and the split of `nsh` is unique.
pub fn core_split_ok(nsh: u64, l: u32, dpos: u32, q: u64, g: u64, rlo: u64) -> bool {
    if [nsh, q, g, rlo].iter().any(|&x| x >= gl::P) || l > 62 || dpos > 63 || g > 1 {
        return false;
    }
    let half = if dpos == 0 { 0 } else { 1u64 << (dpos - 1) };
    if (dpos == 0 && (g != 0 || rlo != 0)) || (dpos != 0 && rlo >= half) {
        return false;
    }
    let qbits = (62 - dpos as i64).clamp(0, 24) as u32;
    q >> qbits == 0 && core_split_field(dpos, q, g, rlo) == nsh
}

/// The honest split `(q, g, rlo)` of `nsh` at `dpos <= 63`.
pub fn core_split(nsh: u64, dpos: u32) -> (u64, u64, u64) {
    assert!(dpos <= 63, "dpos is clamped to 63");
    if dpos == 0 {
        return (nsh, 0, 0);
    }
    let r = nsh & ((1u64 << dpos) - 1);
    (nsh >> dpos, (r >> (dpos - 1)) & 1, r & ((1u64 << (dpos - 1)) - 1))
}

/// The wrap forgery of `0.0 * 0.0` (`nsh = 0`, `l = 0`, `dpos = 63`): with
/// these cells the field relation holds and the core rounds to `2^-125`.
pub const WRAP_FORGERY_00: (u64, u64, u64) = (0x00FF_FFFF, 1, 0x3F80_0000_0080_0000);

// ---- TestFloat-form vectors (spec 4.6)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Mul,
    Div,
    Sqrt,
}

impl Op {
    pub const ALL: [Op; 4] = [Op::Add, Op::Mul, Op::Div, Op::Sqrt];
    pub fn name(self) -> &'static str {
        match self {
            Op::Add => "f32_add",
            Op::Mul => "f32_mul",
            Op::Div => "f32_div",
            Op::Sqrt => "f32_sqrt",
        }
    }
    /// `b` is ignored by sqrt.
    pub fn run(self, cfg: RneCfg, a: u32, b: u32) -> Result<(u32, Trace), Refusal> {
        match self {
            Op::Add => add_t(cfg, a, b),
            Op::Mul => mul_t(cfg, a, b),
            Op::Div => div_t(cfg, a, b),
            Op::Sqrt => sqrt_t(cfg, a),
        }
    }
    /// The hardware `f32` result as the same `Result` (the oracle of the tests):
    /// Inf is [`Refusal::Overflow`], a NaN from a finite input is the refusal of the op.
    pub fn hardware(self, a: u32, b: u32) -> Result<u32, Refusal> {
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        if !x.is_finite() || (self != Op::Sqrt && !y.is_finite()) {
            return Err(Refusal::NanOrInf);
        }
        let z = match self {
            Op::Add => x + y,
            Op::Mul => x * y,
            Op::Div => {
                if y == 0.0 {
                    return Err(Refusal::DivByZero);
                }
                x / y
            }
            Op::Sqrt => {
                if x < 0.0 {
                    return Err(Refusal::SqrtOfNegative);
                }
                x.sqrt()
            }
        };
        if z.is_infinite() {
            return Err(Refusal::Overflow);
        }
        assert!(!z.is_nan(), "finite operands, no NaN");
        Ok(z.to_bits())
    }
}

/// The edge values of 4.6, with their negatives: signed zeros, subnormals,
/// least and greatest normals, ulp neighbours of 1, `2^23` and `2^24` (carry,
/// tie and sticky families), a few ordinary values.
pub fn edge_values() -> Vec<u32> {
    let pos: [u32; 36] = [
        0x0000_0000, 0x0000_0001, 0x0000_0002, 0x0000_0003, 0x0040_0000, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x0100_0000,
        0x1A80_0000, 0x3380_0000, 0x3380_0001, 0x3300_0000, 0x3400_0000, 0x3F00_0000, 0x3F7F_FFFF, 0x3F80_0000, 0x3F80_0001,
        0x3F80_0002, 0x3FC0_0000, 0x3FFF_FFFF, 0x4000_0000, 0x4040_0000, 0x4049_0FDB, 0x3EAA_AAAB, 0x4B00_0000, 0x4B7F_FFFF,
        0x4B80_0000, 0x4B80_0001, 0x4C00_0000, 0x7E96_7699, 0x7F00_0000, 0x7F7F_FFFE, 0x7F7F_FFFF, 0x3F80_0800, 0x5F37_59DF,
    ];
    let mut v: Vec<u32> = pos.iter().flat_map(|&p| [p, p | 0x8000_0000]).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// One TestFloat-form line: `A B Z FLAGS` in hex (`A Z FLAGS` for sqrt), the
/// flags byte holding the inexact bit `0x01`; a refusal prints `REFUSE name`.
pub fn kat_line(op: Op, a: u32, b: u32) -> String {
    let head = if op == Op::Sqrt { format!("{a:08X}") } else { format!("{a:08X} {b:08X}") };
    match op.run(RneCfg::SPEC, a, b) {
        Ok((z, tr)) => format!("{head} {z:08X} {:02X}", tr.inexact as u8),
        Err(r) => format!("{head} REFUSE {}", r.name().replace(' ', "_")),
    }
}

/// Exponent-gap pairs: `x` near 1 with `y` scaled by `2^-d`, `d` in 20 ..= 32,
/// for 3 significands of `x`, both signs, a tie and a sticky-only `y`.
pub fn gap_pairs() -> Vec<(u32, u32)> {
    let mut v = Vec::new();
    for xm in [0x3F80_0000u32, 0x3FFF_FFFF, 0x3FC0_0001] {
        for d in 20..=32u32 {
            let ye = ((xm >> 23) & 0xFF) - d;
            for fm in [0u32, 1, 0x40_0000, 0x7F_FFFF] {
                for sy in [0u32, 1] {
                    v.push((xm, (sy << 31) | (ye << 23) | fm));
                }
            }
        }
    }
    v
}

/// The vectors of 1 op: the edge cross product, the gap pairs (add, mul, div),
/// NaN and Inf refusals, then `n_random` pairs from `seed` (finite values of
/// mixed magnitude, and for add a tie and a near-cancellation partner per pair).
pub fn kat_pairs(op: Op, n_random: usize, seed: u64) -> Vec<(u32, u32)> {
    let edge = edge_values();
    let mut v = Vec::new();
    if op == Op::Sqrt {
        v.extend(edge.iter().map(|&a| (a, 0)));
    } else {
        for &a in &edge {
            for &b in &edge {
                v.push((a, b));
            }
        }
        v.extend(gap_pairs());
    }
    v.extend([(0x7F80_0000, 0x3F80_0000), (0x7FC0_0000, 0x3F80_0000), (0x3F80_0000, 0xFF80_0000), (0x3F80_0000, 0x7FA0_0000)]);
    let mut r = super::SplitMix(seed);
    let finite = |x: u32| if (x >> 23) & 0xFF == 255 { x & !(1 << 23) } else { x };
    while v.len() < n_random {
        let a = finite(r.next_u64() as u32);
        let b = match r.below(4) {
            0 => finite(r.next_u64() as u32),
            // same binade neighbour: catastrophic cancellation
            1 => finite(a ^ (r.below(64) as u32) ^ 0x8000_0000),
            // exponent gap around 24 .. 28
            2 => {
                let e = (((a >> 23) & 0xFF) as i32 - 22 - r.below(9) as i32).clamp(0, 254) as u32;
                (r.below(2) as u32) << 31 | e << 23 | (r.next_u64() as u32 & 0x7F_FFFF)
            }
            // the exact half ulp of a: a tie (add)
            _ => {
                let e = (((a >> 23) & 0xFF) as i32 - 24).clamp(0, 254) as u32;
                (r.below(2) as u32) << 31 | e << 23
            }
        };
        v.push((a, b));
    }
    v
}

/// A whole KAT file of 1 op (header, then 1 line per vector).
pub fn kat_file(op: Op, n_random: usize, seed: u64) -> String {
    let pairs = kat_pairs(op, n_random, seed);
    let mut s = format!("# tv fp32 rne kat v1 op={} seed=0x{seed:X} n={} clamp=27 rnear_even\n", op.name(), pairs.len());
    for (a, b) in pairs {
        s += &kat_line(op, a, b);
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 0x7E57_0001;

    fn f(x: f32) -> u32 {
        x.to_bits()
    }

    fn all_ops_match_hardware(pairs: &[(u32, u32)], ops: &[Op]) -> usize {
        let mut n = 0;
        for &op in ops {
            for &(a, b) in pairs {
                let got = op.run(RneCfg::SPEC, a, b).map(|r| r.0);
                assert_eq!(got, op.hardware(a, b), "{} {a:08X} {b:08X}", op.name());
                n += 1;
            }
        }
        n
    }

    #[test]
    fn unpack_gives_the_cells_and_the_identities() {
        let u = unpack(0x3F80_0001).unwrap();
        assert_eq!((u.s, u.e, u.f, u.h), (0, 127, 1, 1));
        assert_eq!(u.mant(), (1 << 23) + 1);
        assert_eq!(u.lookups(), [(1, 23), (127, 8), (127, 8), (126, 8)]);
        let s = unpack(0x8000_0001).unwrap();
        assert_eq!((s.s, s.e, s.f, s.h, s.exp_eff()), (1, 0, 1, 0, 1), "subnormal: h = 0, e = 0");
        let z = unpack(0x8000_0000).unwrap();
        assert_eq!(z.mant(), 0);
        let mut n = 0;
        for x in edge_values() {
            let u = unpack(x).unwrap();
            assert!(u.identities_hold(), "{x:08X}");
            assert_eq!(u.bits(), x);
            for (v, w) in u.lookups() {
                assert!(v < (1u32 << w), "{x:08X}: {v} below 2^{w}");
            }
            n += 1;
        }
        assert!(n > 60);
        // a forged cell breaks an identity: h = 1 with e = 0 would make e - h wrap
        assert!(!Unpacked { s: 0, e: 5, f: 0, h: 0 }.identities_hold());
        assert!(!Unpacked { s: 2, e: 0, f: 0, h: 0 }.identities_hold());
    }

    #[test]
    fn nan_and_inf_are_refused_by_name_everywhere() {
        for bad in [0x7F80_0000u32, 0xFF80_0000, 0x7FC0_0000, 0x7F80_0001, 0xFFFF_FFFF] {
            assert_eq!(unpack(bad), Err(Refusal::NanOrInf));
            for op in Op::ALL {
                assert_eq!(op.run(RneCfg::SPEC, bad, f(1.0)).map(|r| r.0), Err(Refusal::NanOrInf));
                if op != Op::Sqrt {
                    assert_eq!(op.run(RneCfg::SPEC, f(1.0), bad).map(|r| r.0), Err(Refusal::NanOrInf));
                }
            }
        }
        assert!(Refusal::NanOrInf.name().contains("refused by name"));
    }

    #[test]
    fn signed_zero_and_exact_cancellation() {
        let (pz, nz) = (0x0000_0000u32, 0x8000_0000u32);
        assert_eq!(add(pz, pz), Ok(pz));
        assert_eq!(add(nz, nz), Ok(nz));
        assert_eq!(add(pz, nz), Ok(pz));
        assert_eq!(add(nz, pz), Ok(pz));
        for x in [f(1.0), f(-3.5), 0x0000_0001, 0x7F7F_FFFF, 0x0080_0000] {
            assert_eq!(add(x, x ^ 0x8000_0000), Ok(pz), "x + (-x) = +0 for {x:08X}");
            assert_eq!(add(x, nz), Ok(x));
            assert_eq!(add(pz, x), Ok(x));
        }
        assert_eq!(mul(nz, f(2.0)), Ok(nz));
        assert_eq!(mul(nz, f(-2.0)), Ok(pz));
        assert_eq!(div(nz, f(2.0)), Ok(nz));
        assert_eq!(div(pz, f(-2.0)), Ok(nz));
        assert_eq!(sqrt(nz), Ok(nz));
        assert_eq!(sqrt(pz), Ok(pz));
        // the mutant that writes -0 on cancellation is caught by this very row
        let m = RneCfg { cancel_neg_zero: true, ..RneCfg::SPEC };
        assert_eq!(add_t(m, f(-1.0), f(1.0)).map(|r| r.0), Ok(nz));
    }

    #[test]
    fn subnormal_inputs_and_outputs() {
        // the largest subnormal + the least subnormal = the least normal (a carry into e = 1)
        assert_eq!(add(0x007F_FFFF, 0x0000_0001), Ok(0x0080_0000));
        // least normal - least subnormal = the largest subnormal
        assert_eq!(add(0x0080_0000, 0x8000_0001), Ok(0x007F_FFFF));
        // subnormal result of a multiplication, and a rounded one
        assert_eq!(mul(0x0080_0000, f(0.5)), Ok(0x0040_0000));
        assert_eq!(mul(0x0000_0003, f(0.5)), Ok(0x0000_0002), "1.5 ulp ties to the even 2");
        assert_eq!(mul(0x0000_0001, f(0.5)), Ok(0x0000_0000), "0.5 ulp ties to the even 0");
        assert_eq!(mul(0x0000_0001, f(0.75)), Ok(0x0000_0001));
        assert_eq!(div(0x0080_0000, f(2.0)), Ok(0x0040_0000));
        assert_eq!(div(f(1.0), 0x0000_0001), Err(Refusal::Overflow), "1 / 2^-149 = 2^149");
        assert_eq!(div(0x0000_0004, 0x0000_0002), Ok(f(2.0)), "subnormal / subnormal");
        assert_eq!(sqrt(0x0000_0002), Ok(0x1A80_0000), "sqrt(2^-148) = 2^-74");
        let pairs: Vec<(u32, u32)> = [0u32, 1, 2, 3, 0x40_0000, 0x7F_FFFF, 0x80_0000, 0x80_0001]
            .iter()
            .flat_map(|&a| [0u32, 1, 2, 0x7F_FFFF, 0x80_0000, 0x3F80_0000, 0x4000_0000, 0x3F00_0000].iter().map(move |&b| (a, b)))
            .collect();
        all_ops_match_hardware(&pairs, &[Op::Add, Op::Mul, Op::Div]);
        let m = RneCfg { flush_subnormal: true, ..RneCfg::SPEC };
        assert_eq!(mul_t(m, 0x0080_0000, f(0.5)).map(|r| r.0), Ok(0), "mutant flushes");
    }

    #[test]
    fn overflow_and_the_largest_normal_are_refused_by_name() {
        let max = 0x7F7F_FFFFu32;
        assert_eq!(add(max, max), Err(Refusal::Overflow));
        assert_eq!(add(max, 0x7F7F_FFFE), Err(Refusal::Overflow));
        assert_eq!(add(max, f(1.0)), Ok(max), "sticky below the least kept bit");
        assert_eq!(add(max, 0x7E7F_FFFF), Err(Refusal::Overflow), "max + max/2^k rounds up: carries out");
        assert_eq!(mul(max, f(2.0)), Err(Refusal::Overflow));
        assert_eq!(mul(max, f(1.0)), Ok(max));
        assert_eq!(div(max, f(0.5)), Err(Refusal::Overflow));
        assert_eq!(div(f(1.0), f(0.0)), Err(Refusal::DivByZero));
        assert_eq!(div(f(0.0), f(0.0)), Err(Refusal::DivByZero));
        assert_eq!(sqrt(f(-1.0)), Err(Refusal::SqrtOfNegative));
        assert_eq!(sqrt(max).map(|z| f32::from_bits(z) as f64 * f32::from_bits(z) as f64 > 3.0e38), Ok(true));
        assert_eq!(Op::Add.hardware(max, max), Err(Refusal::Overflow), "the oracle agrees");
    }

    #[test]
    fn exact_ties_with_an_even_and_an_odd_lsb() {
        // 1 + 2^-24 is halfway between 1 and 1 + 2^-23: ties to the even 1.0
        assert_eq!(add(0x3F80_0000, 0x3380_0000), Ok(0x3F80_0000));
        // (1 + 2^-23) + 2^-24: halfway, the even neighbour is above
        assert_eq!(add(0x3F80_0001, 0x3380_0000), Ok(0x3F80_0002));
        // negative operands tie the same way
        assert_eq!(add(0xBF80_0001, 0xB380_0000), Ok(0xBF80_0002));
        // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24: a tie in the product, lsb even
        assert_eq!(mul(0x3F80_0800, 0x3F80_0800), Ok(0x3F80_1000));
        // sticky breaks the tie upward
        assert_eq!(add(0x3F80_0000, 0x3380_0001), Ok(0x3F80_0001));
        // a tie by a trace: guard 1, sticky 0, lsb 0 and lsb 1
        let (_, t0) = add_t(RneCfg::SPEC, 0x3F80_0000, 0x3380_0000).unwrap();
        assert_eq!((t0.guard, t0.sticky, t0.lsb, t0.inc), (true, false, false, false));
        let (_, t1) = add_t(RneCfg::SPEC, 0x3F80_0001, 0x3380_0000).unwrap();
        assert_eq!((t1.guard, t1.sticky, t1.lsb, t1.inc), (true, false, true, true));
        // the mutants round the even tie away, or drop the sticky
        let ta = RneCfg { ties_away: true, ..RneCfg::SPEC };
        assert_eq!(add_t(ta, 0x3F80_0000, 0x3380_0000).map(|r| r.0), Ok(0x3F80_0001));
        let ds = RneCfg { drop_sticky: true, ..RneCfg::SPEC };
        assert_eq!(add_t(ds, 0x3F80_0000, 0x3380_0001).map(|r| r.0), Ok(0x3F80_0000));
        // an exact division and a division rounded to even
        assert_eq!(div(f(6.0), f(3.0)), Ok(f(2.0)));
        assert_eq!(div(f(1.0), f(3.0)), Ok(f(1.0 / 3.0)));
    }

    #[test]
    fn carry_renormalization() {
        // 1.11..1 (0x3FFFFFFF) + 1 ulp = 2.0
        assert_eq!(add(0x3FFF_FFFF, 0x3400_0000), Ok(0x4000_0000));
        assert_eq!(add(0x3FFF_FFFF, 0x3380_0001), Ok(0x4000_0000), "rounding carries out of the mantissa");
        let (_, t) = add_t(RneCfg::SPEC, 0x3FFF_FFFF, 0x3380_0001).unwrap();
        assert!(t.carry && t.inc);
        let m = RneCfg { no_carry_renorm: true, ..RneCfg::SPEC };
        assert_ne!(add_t(m, 0x3FFF_FFFF, 0x3380_0001).map(|r| r.0), Ok(0x4000_0000), "mutant keeps the old exponent");
        assert_eq!(mul(0x3FFF_FFFF, 0x3FFF_FFFF), Ok(f(f32::from_bits(0x3FFF_FFFF) * f32::from_bits(0x3FFF_FFFF))));
    }

    #[test]
    fn catastrophic_cancellation_is_exact() {
        // adjacent values: x - y is exact (Sterbenz), the result has few bits (left shift)
        for (a, b) in [(0x3F80_0001u32, 0xBF80_0000u32), (0x4B80_0001, 0xCB80_0000), (0x0080_0001, 0x8080_0000), (0x3FFF_FFFF, 0xBFFF_FFFE)] {
            let (z, t) = add_t(RneCfg::SPEC, a, b).unwrap();
            assert_eq!(Ok(z), Op::Add.hardware(a, b));
            assert!(!t.inexact, "{a:08X} + {b:08X}");
        }
        assert_eq!(add(0x3F80_0001, 0xBF80_0000), Ok(0x3400_0000), "1 ulp = 2^-23");
        assert_eq!(add(0x3F80_0000, 0xBF7F_FFFF), Ok(0x3380_0000), "1 - (1 - 2^-24) = 2^-24");
    }

    #[test]
    fn sticky_only_rounding() {
        // 1 + 2^-30 rounds to 1; 1 - 2^-30 rounds to 1; both through the sticky path
        assert_eq!(add(0x3F80_0000, 0x3080_0000), Ok(0x3F80_0000));
        assert_eq!(add(0x3F80_0000, 0xB080_0000), Ok(0x3F80_0000));
        let (_, t) = add_t(RneCfg::SPEC, 0x3F80_0000, 0x3080_0000).unwrap();
        assert!(t.inexact && !t.inc);
        // 1.5 + 2^-30 (still down), -(1 - 2^-25): borrows through the sticky
        assert_eq!(add(0x3FC0_0000, 0x3080_0000), Ok(0x3FC0_0000));
        assert_eq!(add(0x3F80_0000, 0xB300_0000), Ok(0x3F80_0000), "1 - 2^-25 rounds back up to 1");
        assert_eq!(add(0x3F80_0000, 0xB380_0000), Ok(0x3F7F_FFFF), "1 - 2^-24 is exact");
        assert_eq!(add(0x3F80_0000, 0xB300_0000), Ok(0x3F80_0000), "1 - 2^-25: halfway, ties to the even 1");
        let ds = RneCfg { drop_sticky: true, ..RneCfg::SPEC };
        assert_eq!(add(0x3F80_0000, 0xB380_0001), Ok(0x3F7F_FFFF), "1 - 2^-24 - tiny: the sticky breaks the tie");
        assert_eq!(add_t(ds, 0x3F80_0000, 0xB380_0001).map(|r| r.0), Ok(0x3F7F_FFFE), "mutant ties to even");
    }

    #[test]
    fn exponent_gaps_24_to_28_and_the_clamp() {
        let xs = [0x3F80_0000u32, 0x3FFF_FFFF, 0x3FC0_0001, 0x3F80_0001];
        let mut n = 0;
        for &x in &xs {
            for gap in 20..=32u32 {
                for fm in [0u32, 1, 0x40_0000, 0x7F_FFFF] {
                    for sy in [0u32, 1] {
                        let y = (sy << 31) | ((((x >> 23) & 0xFF) - gap) << 23) | fm;
                        let (z, t) = add_t(RneCfg::SPEC, x, y).unwrap();
                        assert_eq!(Ok(z), Op::Add.hardware(x, y), "{x:08X} + {y:08X} gap {gap}");
                        assert!(t.max_bits <= 52, "bound");
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 4 * 13 * 4 * 2);
        // the clamp is 27 = 24 + guard + round + sticky: at gap 28 and above y is only the marker 1
        let (_, t) = add_t(RneCfg::SPEC, 0x3F80_0000, 0x3180_0000).unwrap();
        assert_eq!(t.max_bits, 51, "N = 2^23 2^27 + 1 has 51 bits");
        assert!(t.sticky && !t.guard);
    }

    #[test]
    fn division_exact_and_by_a_subnormal() {
        assert_eq!(div(f(1.0), f(1.0)), Ok(f(1.0)));
        assert_eq!(div(f(7.5), f(2.5)), Ok(f(3.0)));
        assert_eq!(div(f(-9.0), f(3.0)), Ok(f(-3.0)));
        let (_, t) = div_t(RneCfg::SPEC, f(6.0), f(3.0)).unwrap();
        assert!(!t.inexact, "exact: rem = 0");
        let (_, t) = div_t(RneCfg::SPEC, f(1.0), f(3.0)).unwrap();
        assert!(t.inexact);
        // divisor subnormal: the quotient has a large exponent or overflows
        assert_eq!(div(0x0000_0400, 0x0000_0200), Ok(f(2.0)));
        assert_eq!(div(0x0080_0000, 0x0000_0001), Ok(0x4B00_0000), "2^-126 / 2^-149 = 2^23");
        assert_eq!(div(0x0000_0001, 0x7F7F_FFFF), Ok(0), "underflow to +0");
        assert_eq!(div(0x8000_0001, 0x7F7F_FFFF), Ok(0x8000_0000), "underflow to -0");
        let m = RneCfg { drop_rem_sticky: true, ..RneCfg::SPEC };
        let bad = Op::Div.run(m, f(1.0), f(3.0)).map(|r| r.0);
        let good = Op::Div.hardware(f(1.0), f(3.0));
        // 1/3 has guard 0 here, so find a vector the mutant fails (sticky decides a tie-like case)
        let mut caught = bad != good;
        for a in 0x3F80_0000u32..0x3F80_0400 {
            caught |= Op::Div.run(m, a, 0x4040_0001).map(|r| r.0) != Op::Div.hardware(a, 0x4040_0001);
        }
        assert!(caught, "the dropped division sticky fails a vector");
    }

    #[test]
    fn sqrt_of_perfect_squares_and_subnormals() {
        for k in 1..=4096u32 {
            let sq = (k * k) as f32;
            assert_eq!(sqrt(f(sq)), Ok(f(k as f32)), "sqrt({k}^2)");
        }
        for (a, z) in [(f(0.25), f(0.5)), (f(2.25), f(1.5)), (f(1.0), f(1.0)), (f(4.0), f(2.0)), (0x0080_0000, 0x2000_0000)] {
            assert_eq!(sqrt(a), Ok(z), "{a:08X}");
        }
        let (_, t) = sqrt_t(RneCfg::SPEC, f(9.0)).unwrap();
        assert!(!t.inexact);
        let (_, t) = sqrt_t(RneCfg::SPEC, f(2.0)).unwrap();
        assert!(t.inexact);
        let subs: Vec<(u32, u32)> = (1u32..2000).chain([0x7F_FFFF, 0x7F_FFFE, 0x40_0000, 0x40_0001]).map(|a| (a, 0)).collect();
        assert!(all_ops_match_hardware(&subs, &[Op::Sqrt]) > 2000);
        // every N = Mx 2^k lands in [2^50, 2^52), both exponent parities
        let mut parity = [false; 2];
        for a in [0x3F80_0000u32, 0x4000_0000, 0x3F00_0000, 0x0000_0001, 0x0000_0002, 0x0080_0000, 0x0100_0000] {
            let (_, t) = sqrt_t(RneCfg::SPEC, a).unwrap();
            assert!((51..=52).contains(&t.max_bits), "{a:08X}: {}", t.max_bits);
            parity[(((a >> 23) & 0xFF) & 1) as usize] = true;
        }
        assert_eq!(parity, [true, true]);
        let m = RneCfg { drop_rem_sticky: true, ..RneCfg::SPEC };
        let mut caught = false;
        for a in 0x3F80_0000u32..0x3F80_2000 {
            caught |= Op::Sqrt.run(m, a, 0).map(|r| r.0) != Op::Sqrt.hardware(a, 0);
        }
        assert!(caught, "the dropped sqrt sticky fails a vector");
    }

    #[test]
    fn cast_in_signs_and_ranges() {
        assert_eq!(cast_in(0, 0), Ok(0));
        assert_eq!(cast_in(1, 0), Ok(f(1.0)));
        assert_eq!(cast_in(gl::P - 1, 0), Ok(f(-1.0)));
        assert_eq!(cast_in(gl::from_i64(-7), -1), Ok(f(-3.5)));
        assert_eq!(cast_in((1 << 24) + 1, 0), Ok(f(16_777_216.0)), "ties to even: 2^24 + 1 -> 2^24");
        assert_eq!(cast_in((1 << 24) + 3, 0), Ok(f(16_777_220.0)), "2^24 + 3 -> 2^24 + 4");
        assert_eq!(cast_in((1 << 62) - 1, 0).map(|z| z >> 23), Ok(0x7F + 62), "2^62 - 1 rounds up to 2^62");
        assert_eq!(cast_in(1 << 62, 0), Err(Refusal::CastRange));
        assert_eq!(cast_in(gl::P - (1 << 62), 0), Err(Refusal::CastRange));
        assert_eq!(cast_in(gl::P - (1 << 62) + 1, 0).map(|z| z >> 31), Ok(1));
        assert_eq!(cast_in(gl::P, 0), Err(Refusal::CastRange));
        assert_eq!(cast_in(u64::MAX, 0), Err(Refusal::CastRange));
        assert_eq!(cast_in(1, 128), Err(Refusal::Overflow));
        assert_eq!(cast_in(1, -149), Ok(1), "least subnormal");
        assert_eq!(cast_in(1, -150), Ok(0), "half the least subnormal ties to 0");
        let mut r = super::super::SplitMix(SEED);
        let mut n = 0;
        for _ in 0..20_000 {
            let mag = r.next_u64() >> (2 + r.below(60));
            let neg = r.below(2) == 1;
            let v = if neg { -(mag as i64) } else { mag as i64 };
            let want = (v as f32).to_bits();
            assert_eq!(cast_in(gl::from_i64(v), 0), Ok(want), "{v}");
            n += 1;
        }
        assert_eq!(n, 20_000);
    }

    #[test]
    fn every_op_matches_the_hardware_on_the_kat_sets() {
        let mut n = 0;
        for op in Op::ALL {
            let pairs = kat_pairs(op, 30_000, SEED);
            for &(a, b) in &pairs {
                let got = op.run(RneCfg::SPEC, a, b);
                let want = op.hardware(a, b);
                assert_eq!(got.map(|r| r.0), want, "{} {a:08X} {b:08X}", op.name());
                if let Ok((_, t)) = got {
                    let cap = match op {
                        Op::Add => 52,
                        Op::Mul => 48,
                        Op::Div => 51,
                        Op::Sqrt => 52,
                    };
                    assert!(t.max_bits <= cap, "{} {a:08X} {b:08X}: {} bits", op.name(), t.max_bits);
                    assert!(t.max_bits < 64, "below p");
                }
                n += 1;
            }
        }
        assert!(n >= 120_000, "tested {n}");
    }

    #[test]
    fn every_planted_mutant_fails_at_least_one_vector() {
        let ms = RneCfg::mutants();
        assert_eq!(ms.len(), 7);
        for (name, cfg) in ms {
            let mut bad = 0usize;
            for op in Op::ALL {
                for (a, b) in kat_pairs(op, 20_000, SEED) {
                    if op.run(cfg, a, b).map(|r| r.0) != op.hardware(a, b) {
                        bad += 1;
                    }
                }
            }
            assert!(bad >= 1, "mutant {name} survived the KAT set");
            println!("TV_FP32_MUTANT {name} failing_vectors={bad}");
        }
        // control: the spec config fails none
        let mut bad = 0usize;
        for op in Op::ALL {
            for (a, b) in kat_pairs(op, 20_000, SEED) {
                bad += (op.run(RneCfg::SPEC, a, b).map(|r| r.0) != op.hardware(a, b)) as usize;
            }
        }
        assert_eq!(bad, 0);
    }

    #[test]
    fn the_kat_files_are_deterministic_and_well_formed() {
        for op in Op::ALL {
            let (a, b) = (kat_file(op, 3_000, SEED), kat_file(op, 3_000, SEED));
            assert_eq!(a, b);
            let lines: Vec<&str> = a.lines().collect();
            assert!(lines[0].starts_with("# tv fp32 rne kat v1 op="));
            assert!(lines.len() > 3_000);
            let n_ok = lines.iter().filter(|l| !l.starts_with('#') && !l.contains("REFUSE")).count();
            let n_ref = lines.iter().filter(|l| l.contains("REFUSE")).count();
            assert!(n_ok > 1_000 && n_ref >= 4, "{}: ok {n_ok} refused {n_ref}", op.name());
            let words = if op == Op::Sqrt { 3 } else { 4 };
            assert!(lines.iter().skip(1).filter(|l| !l.contains("REFUSE")).all(|l| l.split(' ').count() == words));
        }
        assert_ne!(kat_file(Op::Add, 3_000, SEED), kat_file(Op::Add, 3_000, SEED + 1));
    }

    /// Writes the 4 KAT files to `$TV_KAT_DIR` (the twin's input). Run:
    /// `TV_KAT_DIR=<dir> cargo test -p zkml-reduction tv_kat_dump -- --ignored`.
    #[test]
    #[ignore]
    fn tv_kat_dump() {
        let dir = std::env::var("TV_KAT_DIR").expect("TV_KAT_DIR");
        for op in Op::ALL {
            let p = format!("{dir}/tv_fp32_{}_v1.txt", op.name());
            std::fs::write(&p, kat_file(op, 100_000, SEED)).unwrap();
            println!("TV_KAT_DUMP {p}");
        }
    }

    // ---- A10 clip and the C-D4 chain

    /// Count `bad(x)` over every 32-bit word on all cores; returns (checked, bad).
    fn sweep_u32(skip: impl Fn(u32) -> bool + Sync, bad: impl Fn(u32) -> bool + Sync) -> (u64, u64) {
        let th = std::thread::available_parallelism().map_or(8, |n| n.get()).clamp(1, 256) as u64;
        let per = (1u64 << 32).div_ceil(th);
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..th)
                .map(|k| {
                    let (skip, bad) = (&skip, &bad);
                    s.spawn(move || {
                        let (mut n, mut b) = (0u64, 0u64);
                        for x in (k * per)..((k + 1) * per).min(1 << 32) {
                            let x = x as u32;
                            if !skip(x) {
                                n += 1;
                                b += bad(x) as u64;
                            }
                        }
                        (n, b)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold((0, 0), |a, r| (a.0 + r.0, a.1 + r.1))
        })
    }

    #[test]
    fn mul_by_one_is_the_identity_on_every_finite_word() {
        let nonfinite = |x: u32| (x >> 23) & 0xFF == 255;
        let (n, bad) = sweep_u32(nonfinite, |x| mul(x, ONE) != Ok(x));
        assert_eq!(n, (1u64 << 32) - (1u64 << 24), "every finite word checked");
        assert_eq!(bad, 0);
        // controls: a flush-to-zero core fails every subnormal; 1 + 1 ulp moves 1.5
        let fl = RneCfg { flush_subnormal: true, ..RneCfg::SPEC };
        let (_, caught) = sweep_u32(nonfinite, |x| mul_t(fl, x, ONE).map(|r| r.0) != Ok(x));
        assert_eq!(caught, 2 * ((1u64 << 23) - 1));
        assert_eq!(mul(f(1.5), ONE + 1), Ok(0x3FC0_0002));
        println!("TV_FP32_CLIP_IDENTITY finite_words={n} mismatches={bad} flush_control_caught={caught}");
    }

    #[test]
    fn min_nonneg_is_the_integer_order_bit_select() {
        let mut r = crate::tv::SplitMix(SEED ^ 0xA10);
        let mut words: Vec<u32> = edge_values().into_iter().filter(|&x| x >> 31 == 0).collect();
        words.extend((0..4_000).map(|_| (r.next_u64() as u32) & 0x7F7F_FFFF));
        let mut n = 0usize;
        for &a in &words {
            for &b in words.iter().step_by(7) {
                let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                let want = if fa < fb { a } else { b };
                assert_eq!(min_nonneg(a, b), Ok(want), "{a:08X} {b:08X}");
                n += 1;
            }
        }
        assert_eq!(min_nonneg(0x8000_0000, ONE), Ok(0x8000_0000));
        assert_eq!(min_nonneg(f(-0.5), ONE), Err(Refusal::NegativeOperand));
        assert_eq!(min_nonneg(ONE, 0x7F80_0000), Err(Refusal::NanOrInf));
        assert_eq!(min_nonneg(f(2.0), ONE), Ok(ONE));
        assert_eq!(min_nonneg(f(0.25), ONE), Ok(f(0.25)));
        println!("TV_FP32_MIN pairs={n}");
    }

    /// The hardware oracle: `f32` squares and adds, padded level by level.
    fn hw_tree(g: &[u32], log_n: u32) -> u32 {
        let mut v: Vec<f32> = (0..1usize << log_n)
            .map(|i| g.get(i).map_or(0.0, |&b| f32::from_bits(b) * f32::from_bits(b)))
            .collect();
        while v.len() > 1 {
            v = v.chunks(2).map(|p| p[0] + p[1]).collect();
        }
        v[0].to_bits()
    }

    /// Gradient-like words: exponents 100 ..= 140, both signs, with edge words.
    fn grad_words(n: usize, seed: u64) -> Vec<u32> {
        let mut r = crate::tv::SplitMix(seed);
        let edge = [0u32, 0x8000_0000, 1, 0x007F_FFFF, f(1e-20), f(-3.0), f(1e-3)];
        (0..n)
            .map(|i| {
                if i % 97 == 0 {
                    edge[(i / 97) % edge.len()]
                } else {
                    let e = 100 + r.below(41) as u32;
                    ((r.below(2) as u32) << 31) | (e << 23) | (r.next_u64() as u32 & 0x7F_FFFF)
                }
            })
            .collect()
    }

    #[test]
    fn sq_tree_sum_matches_a_hardware_pairwise_tree() {
        let mut checked = 0usize;
        for (k, &(n, log_n)) in
            [(1usize, 0u32), (2, 1), (3, 2), (5, 3), (5, 6), (1000, 10), (4097, 13), (65_553, 17), (65_553, 19)].iter().enumerate()
        {
            let g = grad_words(n, SEED + k as u64);
            let got = sq_tree_sum(&g, log_n).unwrap();
            assert_eq!(got, hw_tree(&g, log_n), "n={n} log={log_n}");
            assert_eq!(sq_tree_sum(&g, log_n + 3), Ok(got), "extra +0 levels are exact");
            checked += 1;
        }
        // full Llama Nano 8M size, the gate's tree
        let n = 8_655_104;
        let g = grad_words(n, SEED ^ 0x8_6551_04);
        let got = sq_tree_sum(&g, NORM_TREE_LOG).unwrap();
        assert_eq!(got, hw_tree(&g, NORM_TREE_LOG));
        // control: the order is load-bearing (a left fold gives other bits)
        let fold = g.iter().fold(0.0f32, |a, &b| a + f32::from_bits(b) * f32::from_bits(b)).to_bits();
        assert_ne!(fold, got, "a sequential sum must differ from the tree");
        assert_eq!(sq_tree_sum(&[0x7F80_0000], 0), Err(Refusal::NanOrInf));
        assert_eq!(sq_tree_sum(&[f(2e19)], 0), Err(Refusal::Overflow));
        println!("TV_FP32_NORM_TREE vectors={} full_n={n} log={NORM_TREE_LOG} tree={got:08X} fold={fold:08X}", checked + 1);
    }

    #[test]
    fn clip_tail_matches_hardware_in_both_regimes() {
        let ce = f(1e-6);
        let mut r = crate::tv::SplitMix(SEED ^ 0xC11);
        let (mut on, mut off) = (0usize, 0usize);
        for mn in [f(1.0), f(0.5), f(5.0)] {
            let mut nus: Vec<u32> = vec![0, 1, 0x007F_FFFF, ONE, f(0.25), f(289.0), mul(mn, mn).unwrap()];
            nus.extend((0..20_000).map(|_| (r.next_u64() as u32) & 0x7EFF_FFFF));
            for nu in nus {
                let t = clip_tail(nu, mn, ce).unwrap();
                let nrm = f32::from_bits(nu).sqrt();
                let den = nrm + 1e-6f32;
                let q = f32::from_bits(mn) / den;
                let c = if q < 1.0 { q } else { 1.0 };
                assert_eq!((t.norm, t.denom, t.ratio, t.c), (f(nrm), f(den), f(q), f(c)), "nu={nu:08X} mn={mn:08X}");
                if t.c == ONE { off += 1 } else { on += 1 }
            }
        }
        assert!(on > 0 && off > 0, "both regimes: clipped {on}, identity {off}");
        // PyTorch boundary: norm == max_norm still clips (denom > max_norm)
        assert_ne!(clip_tail(ONE, ONE, ce).unwrap().c, ONE);
        assert_eq!(clip_tail(f(0.25), ONE, ce).unwrap().c, ONE);
        assert_eq!(clip_tail(f(-1.0), ONE, ce).map(|t| t.c), Err(Refusal::SqrtOfNegative));
        println!("TV_FP32_CLIP_TAIL clipped={on} identity={off}");
    }

    #[test]
    fn adam_hyper_chain_matches_hardware_f32_and_the_old_rule_at_t1() {
        let (lr, wd, b1, b2, eps) = (3e-4f32, 0.1f32, 0.9f32, 0.95f32, 1e-8f32);
        let (mut p1, mut p2) = (b1, b2);
        let mut old_differs = 0usize;
        for t in 1..=1000u32 {
            if t > 1 {
                p1 *= b1;
                p2 *= b2;
            }
            let h = adam_hyper(t, f(lr), f(wd), f(b1), f(b2), f(eps)).unwrap();
            let (bc1, bc2) = (1.0f32 - p1, 1.0f32 - p2);
            let bc2s = bc2.sqrt();
            let want = [
                f(1.0 - lr * wd),
                f(b1),
                f(1.0 - b1),
                f(b2),
                f(1.0 - b2),
                f(bc2s),
                f(eps),
                f(-(lr / bc1)),
                f(p1),
                f(p2),
                f(bc1),
                f(bc2),
                f(1.0 / bc1),
                f(1.0 / bc2s),
            ];
            assert_eq!(h.words(), want, "t={t}");
            let bc1o = (1.0f64 - (b1 as f64).powi(t as i32)) as f32;
            let bc2o = (1.0f64 - (b2 as f64).powi(t as i32)) as f32;
            let old = (f(bc2o.sqrt()), f(-(lr / bc1o)));
            if t == 1 {
                assert_eq!((h.bc1, h.bc2, h.bc2s, h.negstep), (f(bc1o), f(bc2o), old.0, old.1), "t = 1 equals the old rule");
            }
            old_differs += ((h.bc2s, h.negstep) != old) as usize;
            if [1, 2, 10, 488].contains(&t) {
                let w: Vec<String> = h.words().iter().map(|x| format!("{x:08X}")).collect();
                println!("TV_FP32_HYPER t={t} words={}", w.join(","));
            }
        }
        assert_eq!(adam_hyper(3, f(lr), f(wd), ONE, f(b2), f(eps)), Err(Refusal::HyperDomain));
        assert_eq!(adam_hyper(3, f(lr), f(wd), f(b1), ONE, f(eps)), Err(Refusal::HyperDomain));
        assert_eq!(adam_hyper(3, f(lr), f(wd), f(b1), f(1.5), f(eps)), Err(Refusal::HyperDomain));
        assert_eq!(adam_hyper(3, 0x7FC0_0000, f(wd), f(b1), f(b2), f(eps)), Err(Refusal::NanOrInf));
        println!("TV_FP32_HYPER_CHAIN steps=1000 old_rule_differs_at={old_differs}");
    }

    #[test]
    fn adam_hyper_and_clip_tail_refuse_t0_and_words_outside_the_domain() {
        let (lr, wd, b1, b2, eps) = (f(3e-4), f(0.1), f(0.9), f(0.95), f(1e-8));
        let h = |t, lr, wd, b1, b2, eps| adam_hyper(t, lr, wd, b1, b2, eps).map(|x| x.words());
        assert!(h(1, lr, wd, b1, b2, eps).is_ok(), "control: the recipe itself");
        let bad = [
            ("t=0", h(0, lr, wd, b1, b2, eps)),
            ("lr=+0", h(1, 0x0000_0000, wd, b1, b2, eps)),
            ("lr=-0", h(1, 0x8000_0000, wd, b1, b2, eps)),
            ("lr=-3e-4", h(1, f(-3e-4), wd, b1, b2, eps)),
            ("lr=-min_sub", h(1, 0x8000_0001, wd, b1, b2, eps)),
            ("wd=-0.1", h(1, lr, f(-0.1), b1, b2, eps)),
            ("b1=-0.1", h(1, lr, wd, f(-0.1), b2, eps)),
            ("b1=1", h(1, lr, wd, ONE, b2, eps)),
            ("b2=1", h(1, lr, wd, b1, ONE, eps)),
            ("b2=2", h(1, lr, wd, b1, f(2.0), eps)),
            ("eps=+0", h(1, lr, wd, b1, b2, 0)),
            ("eps=-1e-8", h(1, lr, wd, b1, b2, f(-1e-8))),
        ];
        for (name, r) in &bad {
            assert_eq!(*r, Err(Refusal::HyperDomain), "{name}");
        }
        assert_eq!(h(1, 0x7F80_0000, wd, b1, b2, eps), Err(Refusal::NanOrInf), "lr=+Inf");
        assert_eq!(h(0, 0xFFC0_0000, wd, b1, b2, eps), Err(Refusal::NanOrInf), "NaN before t");
        let edge = [
            ("lr=min_sub", h(1, 0x0000_0001, wd, b1, b2, eps)),
            ("wd=-0", h(1, lr, 0x8000_0000, b1, b2, eps)),
            ("wd=+0", h(1, lr, 0, b1, b2, eps)),
            ("b1=-0", h(1, lr, wd, 0x8000_0000, b2, eps)),
            ("b2=1-ulp", h(1, lr, wd, b1, ONE - 1, eps)),
        ];
        for (name, r) in &edge {
            assert!(r.is_ok(), "{name} is inside the domain");
        }
        let ce = f(1e-6);
        for (mn, c) in [(0x8000_0000u32, ce), (0, ce), (f(-1.0), ce), (ONE, 0), (ONE, 0x8000_0000), (ONE, f(-1e-6))] {
            assert_eq!(clip_tail(ONE, mn, c).map(|t| t.c), Err(Refusal::HyperDomain), "mn={mn:08X} ce={c:08X}");
        }
        assert_eq!(clip_tail(ONE, 0x7F80_0000, ce).map(|t| t.c), Err(Refusal::NanOrInf));
        assert!(clip_tail(ONE, ONE, ce).is_ok(), "control");
        println!("TV_FP32_HYPER_DOMAIN refused={} in_domain_edges={} clip_refused=6", bad.len(), edge.len());
    }

    #[test]
    fn core_split_bound_refuses_the_wrap_forgery() {
        // the exact forgery: the field relation holds, the bound refuses it
        let (fq, fg, frlo) = WRAP_FORGERY_00;
        let bare = core_split_field(63, fq, fg, frlo) == 0 && frlo < 1 << 62;
        assert!(bare, "positive control: the bare relation accepts the forgery");
        assert!(!core_split_ok(0, 0, 63, fq, fg, frlo));
        assert_eq!(core_split(0, 63), (0, 0, 0));
        assert!(core_split_ok(0, 0, 63, 0, 0, 0), "the honest split of 0 * 0");
        // the forged core rounds 0 * 0 to 2^-125: q + inc = 2^24 carries
        assert_eq!(fq + 1, 1 << 24);
        // every honest split passes (l <= 62, dpos >= l - 24 as the core sets it)
        let mut r = crate::tv::SplitMix(SEED ^ 0x5B17);
        let mut honest = 0u64;
        let mut vals: Vec<u64> = vec![0, 1, (1 << 24) - 1, 1 << 47, (1 << 62) - 1];
        vals.extend((0..400).map(|_| r.next_u64() >> (2 + r.next_u64() % 62)));
        for &nsh in &vals {
            let l = bit_len(nsh);
            for dpos in l.saturating_sub(24)..=63 {
                let (q, g, rlo) = core_split(nsh, dpos);
                assert!(core_split_ok(nsh, l, dpos, q, g, rlo), "nsh={nsh:#x} dpos={dpos}");
                honest += 1;
            }
        }
        // search: a q above the bound, rlo solved mod p; a hit with rlo < half
        // is a split the bare relation accepts, and the bound must refuse it
        let (mut tried, mut forged, mut refused, mut low_forged) = (0u64, 0u64, 0u64, 0u64);
        for dpos in 1..=63u32 {
            let half = 1u64 << (dpos - 1);
            for k in 0..4096 {
                let nsh = if k % 4 == 0 { 0 } else { r.next_u64() >> (2 + r.next_u64() % 62) };
                let (q, g) = (1 + r.next_u64() % ((1 << 24) - 1), r.next_u64() & 1);
                let rlo = gl::sub(nsh, gl::add(gl::mul(q, 1u64 << dpos), gl::mul(g, half)));
                tried += 1;
                if rlo < half && (q, g, rlo) != core_split(nsh, dpos) {
                    forged += 1;
                    low_forged += (dpos < 39) as u64;
                    refused += !core_split_ok(nsh, bit_len(nsh), dpos, q, g, rlo) as u64;
                }
            }
        }
        assert!(forged > 0, "positive control: wrap forgeries exist for the bare relation");
        assert_eq!(refused, forged, "the bound refuses every one");
        assert_eq!(low_forged, 0, "no wrap below dpos 39");
        println!(
            "TV_FP32_CORE_SPLIT honest={honest} tried={tried} bare_forgeries={forged} refused={refused} \
             below_dpos39={low_forged} exact_forgery_bare={bare} exact_forgery_refused=true"
        );
    }
}
