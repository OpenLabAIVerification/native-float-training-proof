//! A10: the global gradient norm and the branch-invariant clip (TV M1 spec
//! 4.4; author Deepak Buddha).
//!
//! The relation, on FP32 values held unpacked as `(s, e, f, h)` (spec 4.1):
//!
//! ```text
//! norm2 = FP32 sum of g32^2 in the declared fixed order (below)
//! norm  = sqrt(norm2);  den = norm + eps;  ratio = max_norm / den
//! c     = min(1.0, ratio)
//! g1[i] = g32[i] * c            for EVERY i, whatever c is
//! ```
//!
//! Fixed order: the flat gradient is cut into tensors (`tensor_lens`), each
//! tensor into blocks of `block` elements (the last block of a tensor is
//! short); a block sums `acc = acc + g^2` left to right from `+0.0` (the first
//! add is `0 + g^2`, so every block has the same shape); the block sums, in
//! order, go through a fixed pairwise tree (adjacent pairs, an odd last node
//! carried up unchanged). Every op rounds to nearest even; no fused ops.
//!
//! Constant flow: `g1 = g32 * c` is made for every element. At `c = 1.0` the
//! RNE product is the exact identity, so the cells, the lookups and the
//! sequence of ops are the same on both branches ([`ClipShape`] is a function
//! of the configuration only). `norm2` and `c` stay in [`ScalarCell`]s that
//! print nothing; they are the claimed values of the committed scalar cells.
//!
//! Each gadget is a witness plus a checker that reads the witness cells only
//! (never the FP32 ops of the host): the checker is what a verifier arm
//! re-evaluates. The host FP32 ops appear in the tests as an oracle.
//!
//! Scope: this file is the witness builder and the relation checker of A10.
//! It is not yet joined to the sum-check, the committed slots or the PCS, and
//! the RG lookups are tallied as counts (spec 4.2 figures, [I]), not issued.

use std::fmt;

/// Goldilocks `p = 2^64 - 2^32 + 1`.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `1.0f32`.
pub const ONE_BITS: u32 = 0x3F80_0000;
/// `1e-6f32`, the `eps` of `clip_grad_norm_`.
pub const EPS_BITS: u32 = 0x3586_37BD;
/// Elements per block of the declared reduction order.
pub const CLIP_BLOCK: usize = 1024;

const TWO23: u64 = 1 << 23;
const TWO24: u64 = 1 << 24;
const TWO52: u64 = 1 << 52;
/// Largest shift of a rounding (the pow2 table covers `D` in `0..63`).
const D_CAP: i64 = 63;
/// The signed shift `D` is stored as `D + D_OFF`.
const D_OFF: i64 = 32;
/// The signed half exponent `t` of a sqrt is stored as `t + T_OFF`.
const T_OFF: i64 = 512;

/// Named refusals.
pub const NAME_NAN_INF: &str = "A10: FP32 NaN or Inf (or an exponent above 254) is refused by name";
pub const NAME_DIV_ZERO: &str = "A10: division by zero is refused by name";
pub const NAME_SQRT_NEG: &str = "A10: square root of a negative value is refused by name";
pub const NAME_OVERFLOW: &str = "A10: an FP32 result above the largest finite value is refused by name";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipErr {
    NanOrInf,
    DivByZero,
    SqrtNegative,
    Overflow,
    /// A relation of the named gadget does not hold.
    Relation(&'static str),
    Config(String),
}

impl fmt::Display for ClipErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClipErr::NanOrInf => f.write_str(NAME_NAN_INF),
            ClipErr::DivByZero => f.write_str(NAME_DIV_ZERO),
            ClipErr::SqrtNegative => f.write_str(NAME_SQRT_NEG),
            ClipErr::Overflow => f.write_str(NAME_OVERFLOW),
            ClipErr::Relation(w) => write!(f, "A10 relation failed: {w}"),
            ClipErr::Config(w) => write!(f, "A10 configuration: {w}"),
        }
    }
}

type R<T> = Result<T, ClipErr>;

fn rel<T>(what: &'static str) -> R<T> {
    Err(ClipErr::Relation(what))
}

fn bit(x: u64, what: &'static str) -> R<()> {
    if x > 1 { rel(what) } else { Ok(()) }
}

// ---- field helpers (the identities live in Goldilocks)

fn mulm(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

fn powm(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mulm(r, a);
        }
        a = mulm(a, a);
        e >>= 1;
    }
    r
}

/// `a^-1` in Goldilocks; 0 for 0 (the inverse cell of a zero value).
fn inv(a: u64) -> u64 {
    if a == 0 { 0 } else { powm(a, P - 2) }
}

/// `v` is zero iff `z = 1`: `v z = 0` and `v v_inv = 1 - z`.
fn zero_flag_ok(v: u64, z: u64, v_inv: u64, what: &'static str) -> R<()> {
    bit(z, what)?;
    if mulm(v, z) != 0 || mulm(v, v_inv) != 1 - z { rel(what) } else { Ok(()) }
}

// ---- the unpacked FP32

/// An FP32 `x` as `(s, e, f, h)`: `M = f + 2^23 h`, value `(-1)^s M 2^(max(e,1) - 150)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Up {
    pub s: u64,
    pub e: u64,
    pub f: u64,
    pub h: u64,
}

pub const ZERO: Up = Up { s: 0, e: 0, f: 0, h: 0 };

impl Up {
    pub fn from_bits(b: u32) -> R<Up> {
        let e = ((b >> 23) & 0xff) as u64;
        if e == 255 {
            return Err(ClipErr::NanOrInf);
        }
        Ok(Up { s: (b >> 31) as u64, e, f: (b & 0x7f_ffff) as u64, h: (e != 0) as u64 })
    }

    pub fn to_bits(&self) -> u32 {
        ((self.s as u32) << 31) | ((self.e as u32) << 23) | self.f as u32
    }

    /// The mantissa `f + 2^23 h`.
    pub fn m(&self) -> u64 {
        self.f + (self.h << 23)
    }

    /// The exponent of the unit: `max(e, 1)`.
    pub fn ex(&self) -> i64 {
        self.e.max(1) as i64
    }

    /// The 31-bit magnitude key (`e 2^23 + f`), monotone in the magnitude.
    pub fn key(&self) -> u64 {
        (self.e << 23) | self.f
    }

    pub fn cells(&self) -> [u64; 4] {
        [self.s, self.e, self.f, self.h]
    }

    /// The unpack identities and ranges (spec 4.1): `s`, `h` bits, `e(1-h) = 0`,
    /// `f < 2^23`, `254 - e` and `e - h` in 8 bits.
    pub fn check(&self) -> R<()> {
        bit(self.s, "unpack: s is a bit")?;
        bit(self.h, "unpack: h is a bit")?;
        if self.e * (1 - self.h) != 0 {
            return rel("unpack: e (1 - h) = 0");
        }
        if self.f >= TWO23 {
            return rel("unpack: f below 2^23");
        }
        if self.e > 254 {
            return Err(ClipErr::NanOrInf);
        }
        if self.e < self.h {
            return rel("unpack: e - h in 8 bits");
        }
        Ok(())
    }
}

/// `s = a xor b` as the field identity `a + b - 2ab`.
fn xor_ok(s: u64, a: u64, b: u64, what: &'static str) -> R<()> {
    bit(s, what)?;
    if s != a + b - 2 * a * b { rel(what) } else { Ok(()) }
}

// ---- RNE rounding of `N 2^E` (the shared gadget of mul, add, div, sqrt)

/// Witness of `RNE(N 2^E)` to the FP32 grid: `N = q_pre 2^D + r`, `r = g 2^(D-1)
/// + rlo`, sticky `st = [rlo != 0]`, `inc = g (st or lsb)`, `q = q_pre + inc`,
/// a carry at `q = 2^24`, and the output `(e, f, h)`. A negative `D` is an
/// exact left shift. 18 cells, whatever the values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundW {
    pub n: u64,
    pub z: u64,
    pub n_inv: u64,
    /// `D + D_OFF`.
    pub dcell: u64,
    pub q_pre: u64,
    pub r: u64,
    pub g: u64,
    pub rlo: u64,
    pub st: u64,
    pub rlo_inv: u64,
    pub q2: u64,
    pub lsb: u64,
    pub inc: u64,
    pub q: u64,
    pub carry: u64,
    pub e: u64,
    pub f: u64,
    pub h: u64,
}

pub const CELLS_ROUND: u64 = 18;

impl RoundW {
    fn zero() -> RoundW {
        RoundW {
            n: 0,
            z: 1,
            n_inv: 0,
            dcell: D_OFF as u64,
            q_pre: 0,
            r: 0,
            g: 0,
            rlo: 0,
            st: 0,
            rlo_inv: 0,
            q2: 0,
            lsb: 0,
            inc: 0,
            q: 0,
            carry: 0,
            e: 0,
            f: 0,
            h: 0,
        }
    }

    pub fn cells(&self) -> [u64; 18] {
        [
            self.n, self.z, self.n_inv, self.dcell, self.q_pre, self.r, self.g, self.rlo, self.st, self.rlo_inv, self.q2, self.lsb,
            self.inc, self.q, self.carry, self.e, self.f, self.h,
        ]
    }
}

/// The smallest shift `D` of a result of unit exponent `E`: the subnormal floor.
fn floor_d(e_exp: i64) -> i64 {
    (-e_exp - 149).min(D_CAP)
}

/// The rounding witness of `n 2^e_exp` with `n < 2^52`.
pub fn round_witness(n: u64, e_exp: i64) -> R<RoundW> {
    if n >= TWO52 {
        return rel("round: n below 2^52");
    }
    if n == 0 {
        return Ok(RoundW::zero());
    }
    let bl = 64 - n.leading_zeros() as i64;
    let d = (bl - 24).max(floor_d(e_exp));
    let (q_pre, r) = if d <= 0 { (n << (-d) as u32, 0) } else { (n >> d as u32, n & ((1u64 << d) - 1)) };
    let (g, rlo) = if d >= 1 { ((r >> (d - 1) as u32) & 1, r & ((1u64 << (d - 1)) - 1)) } else { (0, 0) };
    let st = (rlo != 0) as u64;
    let (q2, lsb) = (q_pre >> 1, q_pre & 1);
    let inc = g & (st | lsb);
    let q = q_pre + inc;
    let carry = (q == TWO24) as u64;
    let (q_fin, d_fin) = if carry == 1 { (TWO23, d + 1) } else { (q, d) };
    let (e, f, h) = if q_fin >= TWO23 {
        let e = d_fin + e_exp + 150;
        if e > 254 {
            return Err(ClipErr::Overflow);
        }
        if e < 1 {
            return rel("round: exponent below 1");
        }
        (e as u64, q_fin - TWO23, 1)
    } else {
        (0, q_fin, 0)
    };
    Ok(RoundW { n, z: 0, n_inv: inv(n), dcell: (d + D_OFF) as u64, q_pre, r, g, rlo, st, rlo_inv: inv(rlo), q2, lsb, inc, q, carry, e, f, h })
}

/// The relations of [`RoundW`]; returns the unsigned result. Reads the cells only.
pub fn round_check(w: &RoundW, e_exp: i64) -> R<Up> {
    if w.n >= TWO52 {
        return rel("round: n below 2^52");
    }
    zero_flag_ok(w.n, w.z, w.n_inv, "round: zero flag")?;
    if w.z == 1 {
        return if *w == RoundW::zero() { Ok(ZERO) } else { rel("round: zero case has nonzero cells") };
    }
    let d = w.dcell as i64 - D_OFF;
    let fd = floor_d(e_exp);
    if !(-24..=D_CAP).contains(&d) || d < fd {
        return rel("round: D range");
    }
    if d >= 0 {
        let p2 = 1u128 << d;
        if (w.q_pre as u128) * p2 + w.r as u128 != w.n as u128 || (w.r as u128) >= p2 {
            return rel("round: n = q 2^D + r");
        }
    } else if (w.n as u128) << (-d) as u32 != w.q_pre as u128 || w.r != 0 {
        return rel("round: exact left shift");
    }
    if w.q_pre >= TWO24 {
        return rel("round: q below 2^24");
    }
    for (x, what) in [(w.g, "round: g"), (w.st, "round: sticky"), (w.lsb, "round: lsb"), (w.carry, "round: carry")] {
        bit(x, what)?;
    }
    if d >= 1 {
        let half = 1u128 << (d - 1);
        if (w.g as u128) * half + w.rlo as u128 != w.r as u128 || (w.rlo as u128) >= half {
            return rel("round: r = g 2^(D-1) + rlo");
        }
    } else if w.g != 0 || w.rlo != 0 {
        return rel("round: no remainder without a right shift");
    }
    if mulm(w.rlo, 1 - w.st) != 0 || mulm(w.rlo, w.rlo_inv) != w.st {
        return rel("round: sticky = [rlo != 0]");
    }
    if 2 * w.q2 + w.lsb != w.q_pre {
        return rel("round: lsb = q mod 2");
    }
    if !(w.q_pre >= TWO23 || d == fd) {
        return rel("round: normalization");
    }
    if w.inc != w.g * (w.st + w.lsb - w.st * w.lsb) {
        return rel("round: ties to even");
    }
    if w.q != w.q_pre + w.inc {
        return rel("round: q = q_pre + inc");
    }
    if w.carry == 1 {
        if w.q != TWO24 {
            return rel("round: carry only at 2^24");
        }
    } else if w.q >= TWO24 {
        return rel("round: a carry at 2^24 is missing");
    }
    let (q_fin, d_fin) = if w.carry == 1 { (TWO23, d + 1) } else { (w.q, d) };
    let (e, f, h) = if q_fin >= TWO23 {
        let e = d_fin + e_exp + 150;
        if e > 254 {
            return Err(ClipErr::Overflow);
        }
        if e < 1 {
            return rel("round: exponent below 1");
        }
        (e as u64, q_fin - TWO23, 1)
    } else {
        (0, q_fin, 0)
    };
    if (w.e, w.f, w.h) != (e, f, h) {
        return rel("round: output");
    }
    Ok(Up { s: 0, e, f, h })
}

// ---- mul

/// `x y`: `P = Mx My`, `E = ex + ey - 300`, then the rounding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MulW {
    pub x: Up,
    pub y: Up,
    pub s: u64,
    pub p: u64,
    pub round: RoundW,
}

pub const CELLS_MUL: u64 = 2 + CELLS_ROUND;
/// RG lookups per mul (spec 4.2, [I]).
pub const LOOKUPS_MUL: u64 = 10;

impl MulW {
    pub fn out(&self) -> Up {
        Up { s: self.s, e: self.round.e, f: self.round.f, h: self.round.h }
    }

    pub fn cells(&self) -> Vec<u64> {
        let mut v = vec![self.s, self.p];
        v.extend(self.round.cells());
        v
    }
}

pub fn mul_witness(x: Up, y: Up) -> R<MulW> {
    let p = x.m() * y.m();
    let e = x.ex() + y.ex() - 300;
    Ok(MulW { x, y, s: x.s ^ y.s, p, round: round_witness(p, e)? })
}

pub fn mul_check(w: &MulW) -> R<Up> {
    w.x.check()?;
    w.y.check()?;
    xor_ok(w.s, w.x.s, w.y.s, "mul: sign")?;
    if w.p != w.x.m() * w.y.m() || w.round.n != w.p {
        return rel("mul: P = Mx My");
    }
    let u = round_check(&w.round, w.x.ex() + w.y.ex() - 300)?;
    Ok(Up { s: w.s, ..u })
}

// ---- add

/// `x + y`: swap so that `|big| >= |small|` (31-bit key compare), `d = ex_big
/// - ex_small`, `dc = min(d, 27)`, `N = Mb 2^dc +- ys` (`ys = Ms`, or 1 as a
/// sticky bit when `d > 27`), `E = ex_big - 150 - dc`, then the rounding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddW {
    pub x: Up,
    pub y: Up,
    pub swap: u64,
    pub big: Up,
    pub small: Up,
    pub kdiff: u64,
    pub d: u64,
    pub far: u64,
    pub dc: u64,
    pub sub: u64,
    pub ys: u64,
    pub sgn: u64,
    pub round: RoundW,
}

pub const CELLS_ADD: u64 = 9 + CELLS_ROUND;
/// RG lookups per add (spec 4.2, [I]).
pub const LOOKUPS_ADD: u64 = 16;

impl AddW {
    pub fn out(&self) -> Up {
        Up { s: self.sgn, e: self.round.e, f: self.round.f, h: self.round.h }
    }

    pub fn cells(&self) -> Vec<u64> {
        let mut v = vec![self.swap, self.kdiff, self.d, self.far, self.dc, self.sub, self.ys, self.sgn, self.big.s ^ self.small.s];
        v.extend(self.round.cells());
        v
    }
}

fn add_n(big: Up, dc: u64, ys: u64, sub: u64) -> R<u64> {
    let top = big.m() << dc;
    let n = if sub == 1 { top.checked_sub(ys) } else { top.checked_add(ys) };
    match n {
        Some(n) if n < TWO52 => Ok(n),
        _ => rel("add: N in [0, 2^52)"),
    }
}

pub fn add_witness(x: Up, y: Up) -> R<AddW> {
    let swap = (x.key() < y.key()) as u64;
    let (big, small) = if swap == 1 { (y, x) } else { (x, y) };
    let kdiff = big.key() - small.key();
    let d = (big.ex() - small.ex()) as u64;
    let far = (d > 27) as u64;
    let dc = if far == 1 { 27 } else { d };
    let sub = big.s ^ small.s;
    let ys = if far == 1 { 1 } else { small.m() };
    let n = add_n(big, dc, ys, sub)?;
    let e = big.ex() - 150 - dc as i64;
    let round = round_witness(n, e)?;
    let sgn = if round.z == 1 { big.s * (1 - sub) } else { big.s };
    Ok(AddW { x, y, swap, big, small, kdiff, d, far, dc, sub, ys, sgn, round })
}

pub fn add_check(w: &AddW) -> R<Up> {
    w.x.check()?;
    w.y.check()?;
    bit(w.swap, "add: swap")?;
    let (big, small) = if w.swap == 1 { (w.y, w.x) } else { (w.x, w.y) };
    if w.big != big || w.small != small {
        return rel("add: big and small are the operands ordered by swap");
    }
    if big.key() < small.key() || w.kdiff != big.key() - small.key() {
        return rel("add: |big| >= |small| by the 31-bit key");
    }
    if w.d as i64 != big.ex() - small.ex() {
        return rel("add: d = ex_big - ex_small");
    }
    bit(w.far, "add: far")?;
    if w.far == 1 {
        if w.dc != 27 || w.d < 28 {
            return rel("add: dc = 27 for d > 27");
        }
    } else if w.dc != w.d || w.d > 27 {
        return rel("add: dc = d for d <= 27");
    }
    xor_ok(w.sub, big.s, small.s, "add: sub")?;
    if w.ys != if w.far == 1 { 1 } else { small.m() } {
        return rel("add: ys is Ms, or the sticky 1 when far");
    }
    let n = add_n(big, w.dc, w.ys, w.sub)?;
    if w.round.n != n {
        return rel("add: N = Mb 2^dc +- ys");
    }
    let u = round_check(&w.round, big.ex() - 150 - w.dc as i64)?;
    let sgn = if w.round.z == 1 { big.s * (1 - w.sub) } else { big.s };
    if w.sgn != sgn {
        return rel("add: sign (exact zero is +0 unless both are -0)");
    }
    Ok(Up { s: sgn, ..u })
}

// ---- div

/// `x / y`: `Mx 2^D' = q My + rem`, `rem < My`, `q` in `[2^25, 2^28)`, then
/// `N' = 2 q + [rem != 0]` at `E = ex - ey - D' - 1`. `y = 0` is refused;
/// `x = 0` takes the zero flag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DivW {
    pub x: Up,
    pub y: Up,
    pub s: u64,
    pub zx: u64,
    pub mx_inv: u64,
    pub dsh: u64,
    pub q: u64,
    pub rem: u64,
    pub st: u64,
    pub rem_inv: u64,
    pub round: RoundW,
}

pub const CELLS_DIV: u64 = 8 + CELLS_ROUND;
/// RG lookups per div (spec 4.2, [I]).
pub const LOOKUPS_DIV: u64 = 11;

impl DivW {
    pub fn out(&self) -> Up {
        Up { s: self.s, e: self.round.e, f: self.round.f, h: self.round.h }
    }

    pub fn cells(&self) -> Vec<u64> {
        let mut v = vec![self.s, self.zx, self.mx_inv, self.dsh, self.q, self.rem, self.st, self.rem_inv];
        v.extend(self.round.cells());
        v
    }
}

fn bitlen(m: u64) -> i64 {
    64 - m.leading_zeros() as i64
}

pub fn div_witness(x: Up, y: Up) -> R<DivW> {
    if y.m() == 0 {
        return Err(ClipErr::DivByZero);
    }
    let s = x.s ^ y.s;
    if x.m() == 0 {
        return Ok(DivW { x, y, s, zx: 1, mx_inv: 0, dsh: 0, q: 0, rem: 0, st: 0, rem_inv: 0, round: RoundW::zero() });
    }
    let dsh = 26 - bitlen(x.m()) + bitlen(y.m());
    let num = (x.m() as u128) << dsh;
    let (q, rem) = ((num / y.m() as u128) as u64, (num % y.m() as u128) as u64);
    let st = (rem != 0) as u64;
    let e = x.ex() - y.ex() - dsh - 1;
    let round = round_witness(2 * q + st, e)?;
    Ok(DivW { x, y, s, zx: 0, mx_inv: inv(x.m()), dsh: dsh as u64, q, rem, st, rem_inv: inv(rem), round })
}

pub fn div_check(w: &DivW) -> R<Up> {
    w.x.check()?;
    w.y.check()?;
    if w.y.m() == 0 {
        return Err(ClipErr::DivByZero);
    }
    xor_ok(w.s, w.x.s, w.y.s, "div: sign")?;
    zero_flag_ok(w.x.m(), w.zx, w.mx_inv, "div: x zero flag")?;
    if w.zx == 1 {
        let zero = DivW { x: w.x, y: w.y, s: w.s, zx: 1, mx_inv: 0, dsh: 0, q: 0, rem: 0, st: 0, rem_inv: 0, round: RoundW::zero() };
        return if *w == zero { Ok(Up { s: w.s, ..ZERO }) } else { rel("div: zero case has nonzero cells") };
    }
    if w.dsh > 52 {
        return rel("div: D' range");
    }
    let (num, my) = ((w.x.m() as u128) << w.dsh, w.y.m() as u128);
    if num != (w.q as u128) * my + w.rem as u128 || (w.rem as u128) >= my {
        return rel("div: Mx 2^D' = q My + rem");
    }
    if !((1u64 << 25)..(1u64 << 28)).contains(&w.q) {
        return rel("div: q in [2^25, 2^28)");
    }
    bit(w.st, "div: sticky")?;
    if mulm(w.rem, 1 - w.st) != 0 || mulm(w.rem, w.rem_inv) != w.st {
        return rel("div: sticky = [rem != 0]");
    }
    if w.round.n != 2 * w.q + w.st {
        return rel("div: N' = 2 q + sticky");
    }
    let u = round_check(&w.round, w.x.ex() - w.y.ex() - w.dsh as i64 - 1)?;
    Ok(Up { s: w.s, ..u })
}

// ---- sqrt

/// `sqrt(x)`: `N = M 2^k` in `[2^50, 2^52)` with `ex - 150 - k = 2 t`, `q^2 +
/// rem = N`, `rem <= 2q`, then `N' = 2 q + [rem != 0]` at `E = t - 1`. A
/// negative nonzero `x` is refused; a zero keeps its sign.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SqrtW {
    pub x: Up,
    pub zx: u64,
    pub mx_inv: u64,
    pub k: u64,
    /// `t + T_OFF`.
    pub tcell: u64,
    pub q: u64,
    pub rem: u64,
    pub st: u64,
    pub rem_inv: u64,
    pub round: RoundW,
}

pub const CELLS_SQRT: u64 = 8 + CELLS_ROUND;
/// RG lookups per sqrt (spec 4.2, [I]).
pub const LOOKUPS_SQRT: u64 = 12;

impl SqrtW {
    pub fn out(&self) -> Up {
        let s = if self.zx == 1 { self.x.s } else { 0 };
        Up { s, e: self.round.e, f: self.round.f, h: self.round.h }
    }

    pub fn cells(&self) -> Vec<u64> {
        let mut v = vec![self.zx, self.mx_inv, self.k, self.tcell, self.q, self.rem, self.st, self.rem_inv];
        v.extend(self.round.cells());
        v
    }
}

fn isqrt(n: u64) -> u64 {
    let mut q = (n as f64).sqrt() as u64;
    while q * q > n {
        q -= 1;
    }
    while (q + 1) * (q + 1) <= n {
        q += 1;
    }
    q
}

pub fn sqrt_witness(x: Up) -> R<SqrtW> {
    let m = x.m();
    if m == 0 {
        return Ok(SqrtW { x, zx: 1, mx_inv: 0, k: 0, tcell: T_OFF as u64, q: 0, rem: 0, st: 0, rem_inv: 0, round: RoundW::zero() });
    }
    if x.s == 1 {
        return Err(ClipErr::SqrtNegative);
    }
    let k0 = 51 - bitlen(m);
    let k = if (x.ex() - 150 - k0).rem_euclid(2) == 1 { k0 + 1 } else { k0 };
    let n = m << k;
    let t = (x.ex() - 150 - k) / 2;
    let q = isqrt(n);
    let rem = n - q * q;
    let st = (rem != 0) as u64;
    let round = round_witness(2 * q + st, t - 1)?;
    Ok(SqrtW { x, zx: 0, mx_inv: inv(m), k: k as u64, tcell: (t + T_OFF) as u64, q, rem, st, rem_inv: inv(rem), round })
}

pub fn sqrt_check(w: &SqrtW) -> R<Up> {
    w.x.check()?;
    zero_flag_ok(w.x.m(), w.zx, w.mx_inv, "sqrt: x zero flag")?;
    if w.zx == 1 {
        let zero = SqrtW { x: w.x, zx: 1, mx_inv: 0, k: 0, tcell: T_OFF as u64, q: 0, rem: 0, st: 0, rem_inv: 0, round: RoundW::zero() };
        return if *w == zero { Ok(Up { s: w.x.s, ..ZERO }) } else { rel("sqrt: zero case has nonzero cells") };
    }
    if w.x.s == 1 {
        return Err(ClipErr::SqrtNegative);
    }
    if w.k > 52 {
        return rel("sqrt: k range");
    }
    let n = w.x.m() << w.k;
    if !((1u64 << 50)..TWO52).contains(&n) {
        return rel("sqrt: N in [2^50, 2^52)");
    }
    let t = w.tcell as i64 - T_OFF;
    if 2 * t != w.x.ex() - 150 - w.k as i64 {
        return rel("sqrt: ex - 150 - k = 2 t");
    }
    if w.q * w.q + w.rem != n || w.rem > 2 * w.q {
        return rel("sqrt: q^2 <= N < (q+1)^2");
    }
    bit(w.st, "sqrt: sticky")?;
    if mulm(w.rem, 1 - w.st) != 0 || mulm(w.rem, w.rem_inv) != w.st {
        return rel("sqrt: sticky = [rem != 0]");
    }
    if w.round.n != 2 * w.q + w.st {
        return rel("sqrt: N' = 2 q + sticky");
    }
    round_check(&w.round, t - 1)
}

// ---- min(1, v) on a nonnegative v

/// `out = min(1.0, v)` for `v >= 0`: `lt = [key(v) < key(1)]` with a 31-bit
/// difference selected by `lt`, and `out = v` or `1.0` by `lt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinOneW {
    pub v: Up,
    pub lt: u64,
    pub diff: u64,
    pub out: Up,
}

pub const CELLS_MIN: u64 = 6;
/// RG lookups per min (1 range check of the 31-bit difference).
pub const LOOKUPS_MIN: u64 = 1;

fn one() -> Up {
    Up::from_bits(ONE_BITS).expect("1.0 is finite")
}

impl MinOneW {
    pub fn cells(&self) -> Vec<u64> {
        vec![self.lt, self.diff, self.out.s, self.out.e, self.out.f, self.out.h]
    }
}

pub fn min_one_witness(v: Up) -> R<MinOneW> {
    if v.s == 1 && v.m() != 0 {
        return rel("min: the ratio is nonnegative");
    }
    let k1 = one().key();
    let lt = (v.key() < k1) as u64;
    let diff = if lt == 1 { k1 - v.key() - 1 } else { v.key() - k1 };
    Ok(MinOneW { v, lt, diff, out: if lt == 1 { v } else { one() } })
}

pub fn min_one_check(w: &MinOneW) -> R<Up> {
    w.v.check()?;
    w.out.check()?;
    if w.v.s == 1 && w.v.m() != 0 {
        return rel("min: the ratio is nonnegative");
    }
    bit(w.lt, "min: lt")?;
    if w.diff >= (1 << 31) {
        return rel("min: difference below 2^31");
    }
    let k1 = one().key();
    if w.lt == 1 {
        if w.v.key() + w.diff + 1 != k1 || w.out != w.v {
            return rel("min: v < 1 keeps v");
        }
    } else if w.v.key() != k1 + w.diff || w.out != one() {
        return rel("min: v >= 1 gives 1.0");
    }
    Ok(w.out)
}

// ---- the tail: sqrt, add eps, div, min

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailW {
    pub sqrt: SqrtW,
    pub add: AddW,
    pub div: DivW,
    pub min: MinOneW,
}

pub fn tail_witness(norm2: Up, max_norm: Up, eps: Up) -> R<TailW> {
    let sqrt = sqrt_witness(norm2)?;
    let add = add_witness(sqrt.out(), eps)?;
    let div = div_witness(max_norm, add.out())?;
    let min = min_one_witness(div.out())?;
    Ok(TailW { sqrt, add, div, min })
}

fn same(a: Up, b: Up, what: &'static str) -> R<()> {
    if a == b { Ok(()) } else { rel(what) }
}

/// The 4 gadgets and their links; returns the scale `c`.
pub fn tail_check(w: &TailW, norm2: Up, max_norm: Up, eps: Up) -> R<Up> {
    same(w.sqrt.x, norm2, "tail: sqrt reads norm2")?;
    let norm = sqrt_check(&w.sqrt)?;
    same(w.add.x, norm, "tail: add reads sqrt")?;
    same(w.add.y, eps, "tail: add reads eps")?;
    let den = add_check(&w.add)?;
    same(w.div.x, max_norm, "tail: div reads max_norm")?;
    same(w.div.y, den, "tail: div reads norm + eps")?;
    let ratio = div_check(&w.div)?;
    same(w.min.v, ratio, "tail: min reads the ratio")?;
    min_one_check(&w.min)
}

// ---- configuration, shape, sinks

#[derive(Clone, Debug)]
pub struct ClipCfg {
    /// `max_norm` as FP32 bits.
    pub max_norm: u32,
    /// `eps` as FP32 bits.
    pub eps: u32,
    /// Elements per block of the declared order.
    pub block: usize,
    /// The tensors of the flat gradient, in order.
    pub tensor_lens: Vec<usize>,
    /// Run each gadget checker while proving (a prover self check).
    pub self_check: bool,
}

impl ClipCfg {
    pub fn new(max_norm: f32, tensor_lens: Vec<usize>) -> ClipCfg {
        ClipCfg { max_norm: max_norm.to_bits(), eps: EPS_BITS, block: CLIP_BLOCK, tensor_lens, self_check: true }
    }

    fn total(&self) -> usize {
        self.tensor_lens.iter().sum()
    }

    /// `[start, end)` of every block, tensor by tensor.
    pub fn blocks(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        for &len in &self.tensor_lens {
            let mut s = 0;
            while s < len {
                let e = (s + self.block).min(len);
                out.push((at + s, at + e));
                s = e;
            }
            at += len;
        }
        out
    }

    fn validate(&self, n: usize) -> R<(Up, Up)> {
        if self.block == 0 || self.tensor_lens.iter().any(|&l| l == 0) || self.total() != n || n == 0 {
            return Err(ClipErr::Config(format!("{} gradient values for tensors of {} cells, block {}", n, self.total(), self.block)));
        }
        let pos = |b: u32, what: &str| -> R<Up> {
            let u = Up::from_bits(b)?;
            if u.s == 1 || u.m() == 0 {
                return Err(ClipErr::Config(format!("{what} must be a positive finite FP32")));
            }
            Ok(u)
        };
        Ok((pos(self.max_norm, "max_norm")?, pos(self.eps, "eps")?))
    }
}

/// The op counts and cells of 1 clip: a function of the configuration only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClipShape {
    pub elems: u64,
    pub blocks: u64,
    pub unpack: u64,
    pub mul: u64,
    pub add: u64,
    pub div: u64,
    pub sqrt: u64,
    pub min: u64,
    pub cells: u64,
    pub lookups: u64,
}

pub const CELLS_UNPACK: u64 = 4;

/// The shape of a clip of `cfg`, without data: `n` unpacks, `2n` muls (the
/// squares and the clip), `n + blocks - 1` adds (the block adds and the tree)
/// plus 1 (`+ eps`), 1 div, 1 sqrt, 1 min.
pub fn shape_of(cfg: &ClipCfg) -> ClipShape {
    let n = cfg.total() as u64;
    let blocks = cfg.blocks().len() as u64;
    let (mul, add) = (2 * n, n + (blocks - 1) + 1);
    ClipShape {
        elems: n,
        blocks,
        unpack: n,
        mul,
        add,
        div: 1,
        sqrt: 1,
        min: 1,
        cells: n * CELLS_UNPACK + mul * CELLS_MUL + add * CELLS_ADD + CELLS_DIV + CELLS_SQRT + CELLS_MIN,
        lookups: mul * LOOKUPS_MUL + add * LOOKUPS_ADD + LOOKUPS_DIV + LOOKUPS_SQRT + LOOKUPS_MIN,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Unpack,
    Mul,
    Add,
    Div,
    Sqrt,
    Min,
}

/// Where the committed cells of the clip go.
pub trait CellSink {
    fn put(&mut self, op: Op, cells: &[u64]);
}

/// Counts ops and cells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub unpack: u64,
    pub mul: u64,
    pub add: u64,
    pub div: u64,
    pub sqrt: u64,
    pub min: u64,
    pub cells: u64,
}

impl CellSink for Tally {
    fn put(&mut self, op: Op, cells: &[u64]) {
        match op {
            Op::Unpack => self.unpack += 1,
            Op::Mul => self.mul += 1,
            Op::Add => self.add += 1,
            Op::Div => self.div += 1,
            Op::Sqrt => self.sqrt += 1,
            Op::Min => self.min += 1,
        }
        self.cells += cells.len() as u64;
    }
}

/// A claimed value of a committed scalar cell. It prints nothing; its bits go
/// to the committed slot only.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ScalarCell(u32);

impl ScalarCell {
    /// The secret FP32 bits: feed them to the committed scalar slot, nowhere else.
    pub fn secret_bits(&self) -> u32 {
        self.0
    }
}

impl fmt::Debug for ScalarCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ScalarCell(<hidden>)")
    }
}

/// What stays behind scalar commitment cells: `norm2` (the claimed sum of the
/// D-s unit on a scalar cell) and the scale `c` (its value shows the branch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipHidden {
    pub norm2: ScalarCell,
    pub scale: ScalarCell,
}

#[derive(Clone, Debug)]
pub struct ClipRun {
    /// `g1 = g32 * c`, FP32 bits.
    pub g1: Vec<u32>,
    pub hidden: ClipHidden,
    pub shape: ClipShape,
}

/// Every gadget of 1 clip, kept for the relation checker.
#[derive(Clone, Debug)]
pub struct ClipWitness {
    pub sq: Vec<MulW>,
    pub acc: Vec<AddW>,
    pub tree: Vec<AddW>,
    pub norm2: ScalarCell,
    pub tail: TailW,
    pub clip: Vec<MulW>,
}

fn run_check<T>(on: bool, r: impl FnOnce() -> R<T>) -> R<()> {
    if on { r().map(|_| ()) } else { Ok(()) }
}

/// Prove 1 clip: the witness of every gadget goes to `sink`; with `keep` the
/// gadgets are also returned for [`verify_witness`] (small inputs only).
pub fn prove<S: CellSink>(g32: &[u32], cfg: &ClipCfg, sink: &mut S, keep: bool) -> R<(ClipRun, Option<ClipWitness>)> {
    let (max_norm, eps) = cfg.validate(g32.len())?;
    let chk = cfg.self_check;
    let (mut sq_w, mut acc_w, mut tree_w, mut clip_w) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut partials: Vec<Up> = Vec::new();
    for (a, b) in cfg.blocks() {
        let mut acc = ZERO;
        for &bits in &g32[a..b] {
            let u = Up::from_bits(bits)?;
            sink.put(Op::Unpack, &u.cells());
            let sq = mul_witness(u, u)?;
            run_check(chk, || mul_check(&sq))?;
            sink.put(Op::Mul, &sq.cells());
            let ad = add_witness(acc, sq.out())?;
            run_check(chk, || add_check(&ad))?;
            sink.put(Op::Add, &ad.cells());
            acc = ad.out();
            if keep {
                sq_w.push(sq);
                acc_w.push(ad);
            }
        }
        partials.push(acc);
    }
    let mut level = partials;
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            if let [l, r] = pair {
                let ad = add_witness(*l, *r)?;
                run_check(chk, || add_check(&ad))?;
                sink.put(Op::Add, &ad.cells());
                next.push(ad.out());
                if keep {
                    tree_w.push(ad);
                }
            } else {
                next.push(pair[0]);
            }
        }
        level = next;
    }
    let root = level[0];
    let tail = tail_witness(root, max_norm, eps)?;
    run_check(chk, || tail_check(&tail, root, max_norm, eps))?;
    sink.put(Op::Sqrt, &tail.sqrt.cells());
    sink.put(Op::Add, &tail.add.cells());
    sink.put(Op::Div, &tail.div.cells());
    sink.put(Op::Min, &tail.min.cells());
    let c = tail.min.out;
    let mut g1 = Vec::with_capacity(g32.len());
    for &bits in g32 {
        // Every element, whatever c is: the shape never shows the branch.
        let w = mul_witness(Up::from_bits(bits)?, c)?;
        run_check(chk, || mul_check(&w))?;
        sink.put(Op::Mul, &w.cells());
        g1.push(w.out().to_bits());
        if keep {
            clip_w.push(w);
        }
    }
    let run = ClipRun {
        g1,
        hidden: ClipHidden { norm2: ScalarCell(root.to_bits()), scale: ScalarCell(c.to_bits()) },
        shape: shape_of(cfg),
    };
    let wit = keep.then(|| ClipWitness { sq: sq_w, acc: acc_w, tree: tree_w, norm2: run.hidden.norm2, tail, clip: clip_w });
    Ok((run, wit))
}

/// The composed relation of A10 on a kept witness: every gadget, every link
/// (squares read `g32`, the block chains, the tree, the scalar cell, the tail,
/// the clip multiplies read `c`). Returns `g1`.
pub fn verify_witness(g32: &[u32], cfg: &ClipCfg, w: &ClipWitness) -> R<Vec<u32>> {
    let (max_norm, eps) = cfg.validate(g32.len())?;
    if w.sq.len() != g32.len() || w.acc.len() != g32.len() || w.clip.len() != g32.len() {
        return rel("clip: 1 square, 1 block add and 1 clip multiply per element");
    }
    let mut partials = Vec::new();
    let mut i = 0;
    for (a, b) in cfg.blocks() {
        let mut acc = ZERO;
        for &bits in &g32[a..b] {
            let u = Up::from_bits(bits)?;
            let (sq, ad) = (&w.sq[i], &w.acc[i]);
            same(sq.x, u, "clip: square reads g")?;
            same(sq.y, u, "clip: square reads g twice")?;
            let s = mul_check(sq)?;
            same(ad.x, acc, "clip: block add reads the running sum")?;
            same(ad.y, s, "clip: block add reads the square")?;
            acc = add_check(ad)?;
            i += 1;
        }
        partials.push(acc);
    }
    let mut level = partials;
    let mut j = 0;
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            if let [l, r] = pair {
                let Some(ad) = w.tree.get(j) else { return rel("clip: tree add missing") };
                same(ad.x, *l, "clip: tree add reads the left node")?;
                same(ad.y, *r, "clip: tree add reads the right node")?;
                next.push(add_check(ad)?);
                j += 1;
            } else {
                next.push(pair[0]);
            }
        }
        level = next;
    }
    if j != w.tree.len() {
        return rel("clip: tree adds beyond the schedule");
    }
    let root = level[0];
    if w.norm2.secret_bits() != root.to_bits() {
        return rel("clip: the scalar cell holds the tree sum");
    }
    let c = tail_check(&w.tail, root, max_norm, eps)?;
    let mut g1 = Vec::with_capacity(g32.len());
    for (k, &bits) in g32.iter().enumerate() {
        let m = &w.clip[k];
        same(m.x, Up::from_bits(bits)?, "clip: multiply reads g")?;
        same(m.y, c, "clip: multiply reads c")?;
        g1.push(mul_check(m)?.to_bits());
    }
    Ok(g1)
}

/// Tensor sizes of Llama Nano 8M in flat order: embedding (tied), then per layer
/// `attn_norm, wq, wk, wv, wo, mlp_norm, gate, up, down`, then `final_norm`.
pub fn nano_tensor_lens(layers: usize) -> Vec<usize> {
    let mut v = vec![1 << 20];
    for _ in 0..layers {
        v.extend([256, 1 << 16, 1 << 14, 1 << 14, 1 << 16, 256, 1 << 18, 1 << 18, 1 << 18]);
    }
    v.push(256);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A finite FP32: a random exponent in `lo..=hi` (0 is subnormal and zero).
        fn f32_in(&mut self, lo: u32, hi: u32) -> u32 {
            let e = lo + (self.next() % (hi - lo + 1) as u64) as u32;
            (((self.next() >> 20) as u32 & 1) << 31) | (e << 23) | (self.next() as u32 & 0x7f_ffff)
        }
        fn finite(&mut self) -> u32 {
            match self.next() % 4 {
                0 => self.f32_in(0, 254),
                1 => self.f32_in(100, 150),
                2 => self.f32_in(0, 3),
                _ => self.f32_in(120, 134),
            }
        }
    }

    fn up(x: f32) -> Up {
        Up::from_bits(x.to_bits()).unwrap()
    }

    #[test]
    fn eps_and_one_are_the_f32_constants() {
        assert_eq!(EPS_BITS, 1e-6f32.to_bits());
        assert_eq!(ONE_BITS, 1.0f32.to_bits());
    }

    #[test]
    fn unpack_refuses_nan_and_inf_by_name() {
        assert_eq!(Up::from_bits(f32::INFINITY.to_bits()), Err(ClipErr::NanOrInf));
        assert_eq!(Up::from_bits(f32::NAN.to_bits()), Err(ClipErr::NanOrInf));
        assert!(Up::from_bits(f32::MAX.to_bits()).is_ok());
        assert!(NAME_NAN_INF.contains("NaN"));
    }

    /// Each gadget against the host FP32 op (RNE): bit-equal where the result is
    /// finite, refused by name where it is not.
    #[test]
    fn mul_add_div_sqrt_equal_the_host_fp32() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut ok, mut refused) = (0u32, 0u32);
        for i in 0..60_000 {
            let (a, b) = (rng.finite(), rng.finite());
            // Near-cancellation and equal-exponent pairs for the add.
            let b_add = match i % 3 {
                0 => b,
                1 => a ^ (rng.next() as u32 & 0x7) ^ 0x8000_0000,
                _ => (a & 0xff80_0000) | (b & 0x7f_ffff),
            };
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            let (ux, uy) = (Up::from_bits(a).unwrap(), Up::from_bits(b).unwrap());
            let hw = x * y;
            match mul_witness(ux, uy) {
                Ok(w) => {
                    assert!(hw.is_finite(), "mul {a:#x} {b:#x}");
                    assert_eq!(mul_check(&w).unwrap().to_bits(), hw.to_bits(), "mul {a:#x} {b:#x}");
                    assert_eq!(w.out().to_bits(), hw.to_bits());
                    ok += 1;
                }
                Err(e) => {
                    assert!(!hw.is_finite() && e == ClipErr::Overflow, "mul {a:#x} {b:#x}: {e}");
                    refused += 1;
                }
            }
            let z = f32::from_bits(b_add);
            let uz = Up::from_bits(b_add).unwrap();
            let hw = x + z;
            match add_witness(ux, uz) {
                Ok(w) => {
                    assert!(hw.is_finite(), "add {a:#x} {b_add:#x}");
                    assert_eq!(add_check(&w).unwrap().to_bits(), hw.to_bits(), "add {a:#x} {b_add:#x}");
                    ok += 1;
                }
                Err(e) => {
                    assert!(!hw.is_finite() && e == ClipErr::Overflow, "add {a:#x} {b_add:#x}: {e}");
                    refused += 1;
                }
            }
            let hw = x / y;
            match div_witness(ux, uy) {
                Ok(w) => {
                    assert!(hw.is_finite(), "div {a:#x} {b:#x}");
                    assert_eq!(div_check(&w).unwrap().to_bits(), hw.to_bits(), "div {a:#x} {b:#x}");
                    ok += 1;
                }
                Err(e) => {
                    let zero_div = y == 0.0;
                    assert!(zero_div && e == ClipErr::DivByZero || !zero_div && !hw.is_finite() && e == ClipErr::Overflow, "div {a:#x} {b:#x}: {e}");
                    refused += 1;
                }
            }
            let hw = x.sqrt();
            match sqrt_witness(ux) {
                Ok(w) => {
                    assert_eq!(sqrt_check(&w).unwrap().to_bits(), hw.to_bits(), "sqrt {a:#x}");
                    ok += 1;
                }
                Err(e) => {
                    assert!(e == ClipErr::SqrtNegative && x < 0.0 && x != 0.0, "sqrt {a:#x}: {e}");
                    refused += 1;
                }
            }
        }
        assert!(ok > 150_000 && refused > 0, "{ok} gadget runs, {refused} refusals");
    }

    #[test]
    fn exact_zero_and_sign_rules_equal_the_host() {
        let z = [0.0f32, -0.0, 1.0, -1.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-45, -1e-45];
        for &x in &z {
            for &y in &z {
                let w = add_witness(up(x), up(y)).unwrap();
                assert_eq!(add_check(&w).unwrap().to_bits(), (x + y).to_bits(), "{x:e} + {y:e}");
                let w = mul_witness(up(x), up(y)).unwrap();
                assert_eq!(mul_check(&w).unwrap().to_bits(), (x * y).to_bits(), "{x:e} * {y:e}");
                if y != 0.0 && (x / y).is_finite() {
                    let w = div_witness(up(x), up(y)).unwrap();
                    assert_eq!(div_check(&w).unwrap().to_bits(), (x / y).to_bits(), "{x:e} / {y:e}");
                } else if y != 0.0 {
                    assert_eq!(div_witness(up(x), up(y)).unwrap_err(), ClipErr::Overflow, "{x:e} / {y:e}");
                }
            }
            if x >= 0.0 || x == 0.0 {
                let w = sqrt_witness(up(x)).unwrap();
                assert_eq!(sqrt_check(&w).unwrap().to_bits(), x.sqrt().to_bits(), "sqrt {x:e}");
            }
        }
        assert_eq!(div_witness(up(1.0), up(0.0)).unwrap_err(), ClipErr::DivByZero);
        assert_eq!(div_witness(up(1.0), up(-0.0)).unwrap_err(), ClipErr::DivByZero);
        assert_eq!(sqrt_witness(up(-4.0)).unwrap_err(), ClipErr::SqrtNegative);
        assert_eq!(mul_witness(up(f32::MAX), up(2.0)).unwrap_err(), ClipErr::Overflow);
        assert_eq!(add_witness(up(f32::MAX), up(f32::MAX)).unwrap_err(), ClipErr::Overflow);
    }

    /// Ties to even and the carry into the next binade, from exact halves.
    #[test]
    fn ties_go_to_even_and_the_carry_renormalizes() {
        // (1 + 2^-23) (1 + 2^-23) = 1 + 2^-22 + 2^-46: below the half, rounds down.
        let a = 1.0f32 + f32::EPSILON;
        for (x, y) in [(a, a), (16777215.0f32, 1.0000001f32), (1.5f32, 1.0f32 + f32::EPSILON), (8388607.5f32, 2.0f32)] {
            let w = mul_witness(up(x), up(y)).unwrap();
            assert_eq!(mul_check(&w).unwrap().to_bits(), (x * y).to_bits());
        }
        // Halfway adds: 2^24 + 1 (tie to even), 2^24 + 3 (tie to even, up), and 1 + 2^-24.
        for (x, y) in [(16777216.0f32, 1.0f32), (16777218.0, 1.0), (16777218.0, 3.0), (1.0, 2f32.powi(-24)), (1.0 + f32::EPSILON, 2f32.powi(-24))] {
            let w = add_witness(up(x), up(y)).unwrap();
            assert_eq!(add_check(&w).unwrap().to_bits(), (x + y).to_bits(), "{x} + {y}");
        }
        // A carry: (2^24 - 1) + 0.5 rounds to 2^24.
        let w = add_witness(up(16777215.0), up(0.5)).unwrap();
        assert_eq!(add_check(&w).unwrap().to_bits(), 16777216.0f32.to_bits());
        assert_eq!(w.round.carry, 1);
    }

    #[test]
    fn a_tampered_cell_of_each_gadget_is_refused() {
        let (x, y) = (up(3.25), up(-0.7));
        let mut m = mul_witness(x, y).unwrap();
        m.round.q_pre ^= 1;
        assert!(mul_check(&m).is_err());
        let mut m = mul_witness(x, y).unwrap();
        m.s ^= 1;
        assert!(mul_check(&m).is_err());
        let mut a = add_witness(x, y).unwrap();
        a.round.e += 1;
        assert!(add_check(&a).is_err());
        let mut a = add_witness(x, y).unwrap();
        a.swap ^= 1;
        assert!(add_check(&a).is_err());
        let mut d = div_witness(x, y).unwrap();
        d.rem += 1;
        assert!(div_check(&d).is_err());
        let mut s = sqrt_witness(x).unwrap();
        s.q += 1;
        assert!(sqrt_check(&s).is_err());
        // A rounding that goes the wrong way on a tie (inc dropped) is refused.
        let mut a = add_witness(up(16777218.0), up(1.0)).unwrap();
        assert_eq!(a.round.inc, 1);
        a.round.inc = 0;
        a.round.q -= 1;
        assert!(add_check(&a).is_err());
    }

    fn data(seed: u64, n: usize, lo: u32, hi: u32) -> Vec<u32> {
        let mut r = Rng(seed);
        (0..n).map(|_| r.f32_in(lo, hi) & 0x7fff_ffff | (r.next() as u32 & 0x8000_0000)).collect()
    }

    /// The host FP32 reference of the declared order (the test oracle).
    fn host_norm2(g: &[u32], cfg: &ClipCfg) -> f32 {
        let mut partials: Vec<f32> = cfg
            .blocks()
            .into_iter()
            .map(|(a, b)| g[a..b].iter().fold(0.0f32, |acc, &x| acc + f32::from_bits(x) * f32::from_bits(x)))
            .collect();
        while partials.len() > 1 {
            partials = partials.chunks(2).map(|p| if p.len() == 2 { p[0] + p[1] } else { p[0] }).collect();
        }
        partials[0]
    }

    fn host_scale(norm2: f32, max_norm: f32) -> f32 {
        let ratio = max_norm / (norm2.sqrt() + 1e-6f32);
        if ratio < 1.0 { ratio } else { 1.0 }
    }

    fn small_cfg() -> ClipCfg {
        let mut c = ClipCfg::new(1.0, vec![40, 7, 130, 1]);
        c.block = 16;
        c
    }

    /// Control: `norm < 1`, c = 1.0, and g1 equals g32 bit for bit.
    #[test]
    fn identity_branch_norm_below_1() {
        let cfg = small_cfg();
        let g = data(11, 178, 100, 118);
        assert!(host_norm2(&g, &cfg).sqrt() < 1.0);
        let (run, wit) = prove(&g, &cfg, &mut Tally::default(), true).unwrap();
        assert_eq!(run.hidden.scale.secret_bits(), ONE_BITS, "c = 1.0");
        assert_eq!(run.g1, g, "g1 = g32 exactly, including signs and subnormals");
        assert_eq!(run.hidden.norm2.secret_bits(), host_norm2(&g, &cfg).to_bits());
        assert_eq!(verify_witness(&g, &cfg, wit.as_ref().unwrap()).unwrap(), g);
    }

    /// Active clipping: `norm > 1`, c < 1, and every output equals the host product.
    #[test]
    fn active_branch_norm_above_1() {
        let cfg = small_cfg();
        let g = data(12, 178, 126, 136);
        let n2 = host_norm2(&g, &cfg);
        assert!(n2.sqrt() > 1.0);
        let (run, wit) = prove(&g, &cfg, &mut Tally::default(), true).unwrap();
        let c = host_scale(n2, 1.0);
        assert!(c < 1.0 && run.hidden.scale.secret_bits() == c.to_bits(), "c = {c}");
        assert_eq!(run.hidden.norm2.secret_bits(), n2.to_bits());
        for (i, &x) in g.iter().enumerate() {
            assert_eq!(run.g1[i], (f32::from_bits(x) * c).to_bits(), "g1[{i}]");
        }
        assert_ne!(run.g1, g);
        assert_eq!(verify_witness(&g, &cfg, wit.as_ref().unwrap()).unwrap(), run.g1);
    }

    #[test]
    fn the_clip_equals_the_host_at_a_nano_layer_mix() {
        // A small tensor list with short blocks: 1 norm gain, 1 matrix, a gain.
        let mut cfg = ClipCfg::new(0.5, vec![256, 1 << 12, 256]);
        cfg.block = 1024;
        let g = data(21, 256 + (1 << 12) + 256, 112, 126);
        let (run, _) = prove(&g, &cfg, &mut Tally::default(), false).unwrap();
        let n2 = host_norm2(&g, &cfg);
        assert_eq!(run.hidden.norm2.secret_bits(), n2.to_bits());
        let c = host_scale(n2, 0.5);
        assert_eq!(run.hidden.scale.secret_bits(), c.to_bits());
        assert!(run.g1.iter().zip(&g).all(|(&o, &x)| o == (f32::from_bits(x) * c).to_bits()));
    }

    /// Constant flow: the 2 branches have the same shape, the same cell count
    /// per op and the same tally; the shape is the one `shape_of` predicts.
    #[test]
    fn both_branches_have_one_shape() {
        let cfg = small_cfg();
        let (lo, hi) = (data(31, 178, 100, 118), data(32, 178, 126, 136));
        let (mut t_lo, mut t_hi) = (Tally::default(), Tally::default());
        let (r_lo, w_lo) = prove(&lo, &cfg, &mut t_lo, true).unwrap();
        let (r_hi, w_hi) = prove(&hi, &cfg, &mut t_hi, true).unwrap();
        assert_ne!(r_lo.hidden.scale.secret_bits(), r_hi.hidden.scale.secret_bits(), "the branches differ");
        assert_eq!(t_lo, t_hi, "ops and cells do not show the branch");
        assert_eq!(r_lo.shape, r_hi.shape);
        let sh = shape_of(&cfg);
        assert_eq!((t_lo.unpack, t_lo.mul, t_lo.add, t_lo.div, t_lo.sqrt, t_lo.min), (sh.unpack, sh.mul, sh.add, sh.div, sh.sqrt, sh.min));
        assert_eq!(t_lo.cells, sh.cells);
        // Every gadget has a fixed number of cells, on both branches.
        let (a, b) = (w_lo.unwrap(), w_hi.unwrap());
        for (x, y) in a.clip.iter().zip(&b.clip).chain(a.sq.iter().zip(&b.sq)) {
            assert_eq!((x.cells().len() as u64, y.cells().len() as u64), (CELLS_MUL, CELLS_MUL));
        }
        for (x, y) in a.acc.iter().zip(&b.acc).chain(a.tree.iter().zip(&b.tree)) {
            assert_eq!((x.cells().len() as u64, y.cells().len() as u64), (CELLS_ADD, CELLS_ADD));
        }
        assert_eq!((a.tail.sqrt.cells().len() as u64, a.tail.div.cells().len() as u64, a.tail.min.cells().len() as u64), (CELLS_SQRT, CELLS_DIV, CELLS_MIN));
        // The identity multiply and an active one have the same 20 cells.
        assert_eq!(mul_witness(up(1.5), up(1.0)).unwrap().cells().len(), mul_witness(up(1.5), up(0.3)).unwrap().cells().len());
    }

    /// c = 1.0 is the exact RNE identity for every FP32, subnormals and zeros included.
    #[test]
    fn multiplying_by_one_is_the_identity() {
        let mut rng = Rng(77);
        let one = up(1.0);
        for _ in 0..30_000 {
            let b = rng.finite();
            let w = mul_witness(Up::from_bits(b).unwrap(), one).unwrap();
            assert_eq!(mul_check(&w).unwrap().to_bits(), b);
        }
        for b in [0u32, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x7f7f_ffff, 0xff7f_ffff] {
            assert_eq!(mul_check(&mul_witness(Up::from_bits(b).unwrap(), one).unwrap()).unwrap().to_bits(), b);
        }
    }

    /// Forgeries on the composed A10 relation (the F-clip class).
    #[test]
    fn f_clip_forgeries_are_refused_by_the_composed_check() {
        let cfg = small_cfg();
        let g = data(41, 178, 126, 136);
        let (run, wit) = prove(&g, &cfg, &mut Tally::default(), true).unwrap();
        let wit = wit.unwrap();
        assert!(verify_witness(&g, &cfg, &wit).is_ok(), "control: the honest witness passes");
        assert!(run.hidden.scale.secret_bits() != ONE_BITS);

        // F-clip-1: skip the clip (c = 1.0 at every multiply) while norm > 1.
        let mut f1 = wit.clone();
        for (m, &x) in f1.clip.iter_mut().zip(&g) {
            *m = mul_witness(Up::from_bits(x).unwrap(), up(1.0)).unwrap();
        }
        assert_eq!(verify_witness(&g, &cfg, &f1), Err(ClipErr::Relation("clip: multiply reads c")));
        // F-clip-1b: ... and the tail claims c = 1.0 too (lt = 0 on a ratio below 1).
        let mut f1b = f1.clone();
        f1b.tail.min.lt = 0;
        f1b.tail.min.out = up(1.0);
        f1b.tail.min.diff = f1b.tail.min.v.key().wrapping_sub(up(1.0).key());
        assert!(verify_witness(&g, &cfg, &f1b).is_err(), "the min gadget refuses c = 1.0 below the ratio");
        // F-clip-2: the scale is not the min (c = ratio >= 1 on a small norm).
        let small = data(42, 178, 100, 118);
        let (_, w2) = prove(&small, &cfg, &mut Tally::default(), true).unwrap();
        let mut w2 = w2.unwrap();
        assert!(verify_witness(&small, &cfg, &w2).is_ok());
        let ratio = w2.tail.min.v;
        assert!(ratio.key() > up(1.0).key());
        w2.tail.min.lt = 1;
        w2.tail.min.out = ratio;
        w2.tail.min.diff = 0;
        assert_eq!(verify_witness(&small, &cfg, &w2), Err(ClipErr::Relation("min: v < 1 keeps v")));
        // F-clip-3: the scalar cell holds another norm2.
        let mut f3 = wit.clone();
        f3.norm2 = ScalarCell(f3.norm2.secret_bits() ^ 1);
        assert_eq!(verify_witness(&g, &cfg, &f3), Err(ClipErr::Relation("clip: the scalar cell holds the tree sum")));
        // F-clip-4: 1 cell of 1 clip multiply.
        let mut f4 = wit.clone();
        f4.clip[17].round.f ^= 1;
        assert!(verify_witness(&g, &cfg, &f4).is_err());
        // F-clip-5: 1 square replaced by a smaller one (norm shrinks, the tree sum differs).
        let mut f5 = wit.clone();
        let z = Up::from_bits(0).unwrap();
        f5.sq[3] = mul_witness(z, z).unwrap();
        assert!(verify_witness(&g, &cfg, &f5).is_err());
        // F-clip-6: a tree node swapped.
        let mut f6 = wit.clone();
        f6.tree.swap(0, 1);
        assert!(verify_witness(&g, &cfg, &f6).is_err());
        // F-clip-7: a different gradient is not the one the squares read.
        let mut g7 = g.clone();
        g7[5] ^= 0x10;
        assert!(verify_witness(&g7, &cfg, &wit).is_err());
        // F-clip-8: a wrong tail input (norm2 not the tree sum is caught above; sqrt reads another value).
        let mut f8 = wit.clone();
        f8.tail.sqrt.x = up(f32::from_bits(f8.tail.sqrt.x.to_bits()) * 2.0);
        assert!(verify_witness(&g, &cfg, &f8).is_err());
    }

    #[test]
    fn nan_inf_and_bad_configs_are_refused() {
        let cfg = ClipCfg::new(1.0, vec![4]);
        assert_eq!(prove(&[f32::NAN.to_bits(), 0, 0, 0], &cfg, &mut Tally::default(), false).unwrap_err(), ClipErr::NanOrInf);
        assert!(matches!(prove(&[0, 0, 0], &cfg, &mut Tally::default(), false), Err(ClipErr::Config(_))), "length differs from the tensors");
        let mut bad = ClipCfg::new(0.0, vec![4]);
        assert!(matches!(prove(&[0; 4], &bad, &mut Tally::default(), false), Err(ClipErr::Config(_))), "max_norm 0");
        bad.max_norm = 1.0f32.to_bits();
        bad.eps = 0;
        assert!(matches!(prove(&[0; 4], &bad, &mut Tally::default(), false), Err(ClipErr::Config(_))), "eps 0");
        // A gradient above 2^64 squares past FP32: refused by name, not wrapped.
        let big = 1.0e20f32.to_bits();
        assert_eq!(prove(&[big, 0, 0, 0], &cfg, &mut Tally::default(), false).unwrap_err(), ClipErr::Overflow);
        // All zeros: norm 0, ratio = 1 / eps = 1e6, c = 1.0, g1 = g.
        let (run, _) = prove(&[0, 0x8000_0000, 0, 0], &cfg, &mut Tally::default(), false).unwrap();
        assert_eq!(run.g1, vec![0, 0x8000_0000, 0, 0]);
        assert_eq!(run.hidden.scale.secret_bits(), ONE_BITS);
    }

    #[test]
    fn the_hidden_cells_print_nothing() {
        let cfg = ClipCfg::new(1.0, vec![4]);
        let (run, _) = prove(&[0x4000_0000; 4], &cfg, &mut Tally::default(), false).unwrap();
        let s = format!("{:?}", run.hidden);
        assert!(s.contains("<hidden>") && !s.contains("1065353216") && !s.contains("0x"), "{s}");
        assert_eq!(s.matches("<hidden>").count(), 2);
    }

    /// The Nano 8M shape: 8,655,104 parameters, the block count of the declared
    /// order and the op counts (formulas, no data).
    #[test]
    fn nano_shape_of_the_8_655_104_parameter_clip() {
        let lens = nano_tensor_lens(8);
        assert_eq!(lens.iter().sum::<usize>(), 8_655_104);
        let cfg = ClipCfg::new(1.0, lens);
        let sh = shape_of(&cfg);
        // 1024 (embedding) + 8 x (1 + 64 + 16 + 16 + 64 + 1 + 3 x 256) + 1 (final norm).
        assert_eq!(sh.blocks, 1024 + 8 * 930 + 1);
        assert_eq!(sh.blocks, 8465);
        assert_eq!((sh.elems, sh.unpack, sh.mul), (8_655_104, 8_655_104, 2 * 8_655_104));
        assert_eq!(sh.add, 8_655_104 + 8464 + 1, "n block adds, blocks - 1 tree adds, 1 for eps");
        assert_eq!((sh.div, sh.sqrt, sh.min), (1, 1, 1));
        // Per element: unpack + 2 mul + 1 add.
        let per = CELLS_UNPACK + 2 * CELLS_MUL + CELLS_ADD;
        assert_eq!(sh.cells, 8_655_104 * per + 8464 * CELLS_ADD + CELLS_ADD + CELLS_DIV + CELLS_SQRT + CELLS_MIN);
        // The norm2 part alone (1 mul + 1 add per element) next to the spec figure of 45 cells.
        assert_eq!(CELLS_MUL + CELLS_ADD, 20 + 27);
    }

    /// Shape equals the measured tally on a mid-size run with uneven tensors.
    #[test]
    fn shape_of_matches_the_tally_with_uneven_tensors() {
        let mut cfg = ClipCfg::new(2.0, vec![300, 1, 77, 1024, 1025]);
        cfg.block = 64;
        let n: usize = cfg.tensor_lens.iter().sum();
        let g = data(51, n, 118, 134);
        let mut t = Tally::default();
        let (run, _) = prove(&g, &cfg, &mut t, false).unwrap();
        let sh = run.shape;
        assert_eq!((t.unpack, t.mul, t.add, t.div, t.sqrt, t.min, t.cells), (sh.unpack, sh.mul, sh.add, sh.div, sh.sqrt, sh.min, sh.cells));
        assert_eq!(sh.blocks as usize, cfg.blocks().len());
    }
}
