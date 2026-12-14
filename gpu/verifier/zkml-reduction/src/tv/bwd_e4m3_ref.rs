//! Stage B.3 `B.3-Core` (spec `TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6): clean-room
//! CPU reference of the E4M3-quantized backward of Llama Nano 8M and the
//! verifier-side constraint checker of its new arguments. Author: Deepak Buddha.
//!
//! Written by the separate author (D7) from the spec text, the `tv-arith` and
//! `tv-ops` skills and the helper conventions of the sibling references only.
//! Every exact path uses integers (`i64`, `i128`, Goldilocks `u64`); no float
//! touches a value. [`RecipeVer::V2_6`] is the declared recipe; `V2_2` keeps
//! the recipe of the promoted `K1-8` twin fixture for regression.
//!
//! * Forward-side helpers: the per-tensor weight scale `s_T` and its `PubST`
//!   statement (v2.6) and the per-matrix tile floor (v2.2), `CE_EXP_CFG {8, 2,
//!   12, 16}`, the rounded `2^-24` division of `ce_probs` (H1) and `P_h`
//!   (L12), the row mask `em`, and a frac-14 RMSNorm, E4M3 operands and E4M3
//!   `silu`/`silu'` for the synthetic fixture.
//! * The block normalizer of 2.3 (`HN1, HN2, N1..N16, N1b`; v2.2 adds `HN1b,
//!   N3b, N14b`): the active-row-only unique `e_blk` (P1-A), shift-0
//!   uniqueness, `NormShift` with `is_zero_row` and `far_excess` (residual
//!   flush from `sh = 24`), the symmetric `[-Qcap, +Qcap]` bound, the
//!   separable Option (a) tightness with the active-row witness and `c2_en`,
//!   and the Option (b) cross-block floor. `N1b` carries the `u_lo` range of
//!   `up`; the RMSNorm VJPs read the E4M3 forward operands (2-limb `coef2`);
//!   `HN0` makes the head operand `x_op_final`.
//! * The Form-B1-K17 E4M3 cast (3.1) with the `ShiftPair` sentinel, the
//!   collapsed 2-limb gate with its wrap-kill, `row_max_oh`, the A17 brackets
//!   on `lb_en` and `abs_vb`, the tile witness `inv_vb`, the `fs` power-table
//!   key, the explicit booleans, and the separable floor-scale Ozaki GEMM
//!   (Theorem 2.1).
//! * The whole backward ([`run_b3_backward_on_fwd_witness`]): 74 integer
//!   gradient tensors `N` (`|N| < 2^62` on every entry) with their CASTIN
//!   exponents `e_G = a_floor[i] + b_floor[j] - 18`, FP32 words and a SHA-256;
//!   under v2.6 the 17 frozen gain slots are exactly 0.
//!
//! The `check_*` functions are the checker: each argument's constraints over
//! GF(p) with named refusals and planted mutants ([`B3Mutant`]). They form a
//! reference-level checker (unit bring-up), not the composed step verifier.

use super::b3_trace::{B3Trace, Recorder, VjpTrace};
use super::bwd_ref::silu_fixed;
use super::fp32_rne_ref;
use super::scale_a17_ref;
use super::{gl, SplitMix};

/// Token block of the normalizers, and the tile width along K.
pub const BLOCK: usize = 128;
pub const TILE: usize = 128;
/// Tile width of the per-head operands (`1x64`).
pub const HEAD_TILE: usize = 64;
/// Largest E4M3 magnitude on the `2^-9` grid (`448 * 2^9`).
pub const E4M3_MAX_GRID: i64 = 229_376;
/// Per-operand floor window (`e_floor = e_max - 6`).
pub const FLOOR_BINADES: i32 = 6;
pub const UE8M0_MIN: i32 = -126;
pub const UE8M0_MAX: i32 = 126;
/// CASTIN accepts `|N| < 2^62`.
pub const N_LIMIT_BITS: u32 = 62;
pub use super::f8_contract::B3_PROBABILITY_FRAC as P_FRAC;
/// Grid of the pre-gain RMSNorm output `x_pre` (`2^-14`).
pub const PRE_GRID: i32 = -14;
pub use super::f8_contract::B3_RECIPROCAL_RMS_FRAC as K_RF;
/// Grid of the E4M3 `silu` and `silu'` values (`2^-9`).
pub const SILU_GRID: i32 = -9;
/// `W_q` of a standalone, a 2-way and a 3- or 4-way normalizer group.
pub const W_Q_SOLO: u32 = 23;
pub const W_Q_PAIR: u32 = 22;
pub const W_Q_MULTI: u32 = 21;
/// Llama Nano 8M totals; under frozen gains 57 tensors train.
pub const NANO_PARAMS: usize = 8_655_104;
pub const NANO_TENSORS: usize = 74;
pub const NANO_GAINS: usize = 4_352;
pub const NANO_TRAINABLE_TENSORS: usize = 57;
pub const NANO_TRAINABLE_PARAMS: usize = 8_650_752;
/// Rounds of the GainDyadicSpec tie (`2^13 >= 4,352` covers the final norm).
pub const GAIN_TIE_ROUNDS: u32 = 13;
/// `Qcap(N8) = 2^23 + 64`: `|dsm_dot| <= 2^23 (2^24 + 128) / 2^24`.
pub const N8_QCAP: u64 = (1 << 23) + 64;
/// `ShiftPair` key of an inactive tile (`s_w = t_b = is_neg_delta = 0`).
pub const SHIFT_PAIR_SENTINEL: u64 = 63;
/// Upper end of a per-tensor weight exponent (`s_T >= -9`).
pub const S_T_MIN: i32 = -9;
/// Step A bound of the RMSNorm VJP: `|d1| <= 2^24 - 2` (1-limb leaves).
pub const QCAP_A: u64 = (1 << 24) - 2;
/// `N1b` input range: `up_int + 2^39 = u_lo + 2^24 u_hi`, `u_lo < 2^24`,
/// `u_hi < 2^16`.
pub const UP_BITS: u32 = 39;
/// Statement range of a VJP operand frac (`N4`, `N15`, `HN2`), matching `VJP_FRAC_MAX`.
pub const OP_FRAC_MIN: i32 = 5;
pub const OP_FRAC_MAX: i32 = 16;
/// Statement range of the head frac `F = x_final_frac + final_rf_frac`.
pub const HEAD_F_MIN: i32 = 5;
pub const HEAD_F_MAX: i32 = 35;

/// Which declared recipe the backward runs. `V2_6` is the recipe of record:
/// frozen gains, `N1b` on `up_frac` with the `u_lo` range, the Option (b)
/// floor with the active-row witness, per-tensor weight `s_T`, the RMSNorm
/// VJPs on the E4M3 forward operands and the `HN0` head operand. `V2_2` is
/// the recipe of the promoted `K1-8` twin fixture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RecipeVer {
    V2_2,
    #[default]
    V2_6,
}

impl RecipeVer {
    /// The superseded v2.4 tag: callers that still name it get `V2_6`.
    pub const V2_4: RecipeVer = RecipeVer::V2_6;

    pub fn xfloor(self) -> bool {
        self == RecipeVer::V2_6
    }
    pub fn frozen_gains(self) -> bool {
        self == RecipeVer::V2_6
    }
    pub fn tag(self) -> &'static str {
        match self {
            RecipeVer::V2_2 => "v2.2",
            RecipeVer::V2_6 => "v2.6",
        }
    }
}

/// The declared Patch 2C exp-table configuration `{8, 2, 12, 16}`. Only the
/// output fraction (`0 <= e <= 2^16`, so `D <= V 2^16 = 2^28`) enters here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeExpCfg(pub [u32; 4]);

pub const CE_EXP_CFG: CeExpCfg = CeExpCfg([8, 2, 12, 16]);

impl CeExpCfg {
    pub fn out_frac(&self) -> u32 {
        self.0[3]
    }
    pub fn e_max(&self) -> u64 {
        1u64 << self.out_frac()
    }
    pub fn d_max(&self, vocab: usize) -> u64 {
        vocab as u64 * self.e_max()
    }
}

/// Model shape. `[out, in]` weight layout throughout (PyTorch convention).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub s: usize,
    pub d: usize,
    pub f: usize,
    pub h: usize,
    pub kv: usize,
    pub dh: usize,
    pub v: usize,
    pub layers: usize,
}

impl Dims {
    pub const NANO: Dims = Dims { s: 256, d: 256, f: 1024, h: 4, kv: 1, dh: 64, v: 4096, layers: 8 };
    pub const NANO_1L: Dims = Dims { layers: 1, ..Dims::NANO };
    /// Small test shape with the Nano tiling rules (not a model of record).
    pub const MICRO: Dims = Dims { s: 256, d: 128, f: 256, h: 2, kv: 1, dh: 64, v: 256, layers: 2 };

    pub fn hd(&self) -> usize {
        self.h * self.dh
    }
    pub fn kvd(&self) -> usize {
        self.kv * self.dh
    }
    pub fn n_tensors(&self) -> usize {
        9 * self.layers + 2
    }
    pub fn n_gains(&self) -> usize {
        (2 * self.layers + 1) * self.d
    }
    pub fn n_params(&self) -> usize {
        let per = 2 * self.hd() * self.d + 2 * self.kvd() * self.d + 3 * self.f * self.d + 2 * self.d;
        self.layers * per + self.d + self.v * self.d
    }
    /// `sh_d = log2(d) + k_rf` of the RMSNorm VJP (22 at `d = 256`).
    pub fn sh_d(&self) -> u32 {
        self.d.trailing_zeros() + K_RF
    }
    pub fn validate(&self) -> Result<(), B3Error> {
        let ok = self.s >= BLOCK
            && self.s % BLOCK == 0
            && self.d.is_power_of_two()
            && self.d % TILE == 0
            && self.f % TILE == 0
            && self.v % TILE == 0
            && self.dh == HEAD_TILE
            && self.hd() == self.d
            && self.kv >= 1
            && self.h % self.kv == 0
            && self.kvd() <= TILE
            && self.layers >= 1;
        if ok {
            Ok(())
        } else {
            Err(B3Error::Shape("dims"))
        }
    }
}

/// Why the reference could not compute a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum B3Error {
    Shape(&'static str),
    Domain { what: &'static str, value: i128 },
    AllMasked,
    NonFinite { bits: u32 },
    /// An input above its declared width (`|N| >= 2^62`, or `|w| > 2^B`).
    Width { site: String, bits: u32 },
    /// Check mode: the checker refused the reference's own witness.
    Refused { site: String, refusal: B3Refusal },
    Internal(&'static str),
    Serial(&'static str),
}

/// Named refusal of the checker (the spec's site and lookup names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B3Refusal {
    Shape,
    NormBlockFlags,
    NormFarFlag,
    NormShiftBind,
    NormFarRange,
    NormShiftLookup,
    NormInactiveNonzero,
    NormLsbBool,
    NormZeroRow,
    NormQcapRange,
    NormRemEq,
    NormRemRange,
    NormShift0Uniq,
    TightBool,
    TightSigBool,
    TightOneHot,
    TightExtract,
    TightCase1,
    TightSlack,
    BlockTightEdge,
    BlockXFloor,
    BlockMaxAttained,
    FixedRne,
    CastCode,
    CastWidth,
    CastInactive,
    InactiveTileZero,
    A17Ue8m0Range,
    A17ClampFloor,
    TileMulLookup,
    ShiftPairLookup,
    ShiftPairSentinel,
    NegDeltaRange,
    CastMaxSelect,
    A17LowerBracket,
    CastFinal,
    RowMaxBool,
    RowMaxSum,
    RowMaxAttained,
    RowNzFloor,
    DenomNonZero,
    NonNegDivFinal,
    QuotientRangeLogUp,
    ScaledMatmul,
    ColDot,
    ScatterSum,
    ColEgTie,
    OtailFloorTie,
    GainDyadicTie,
    CastInRange,
    BlockActiveRow,
    CastBool,
    CastLowerBracket,
    CastActiveNonZero,
    CastFloorSlack,
    UpRange,
    CoefQcapRange,
    NormVjpFrac,
    HeadOpRange,
    HeadOpFrac,
    SingleScalePerTensor,
    StLeafTie,
}

impl B3Refusal {
    pub fn name(self) -> &'static str {
        use B3Refusal::*;
        match self {
            Shape => "B3_SHAPE",
            NormBlockFlags => "NormBlockFlags",
            NormFarFlag => "NormFarFlag",
            NormShiftBind => "NormShiftBind",
            NormFarRange => "NormFarRange",
            NormShiftLookup => "NormShiftLookup",
            NormInactiveNonzero => "NormInactiveNonzero",
            NormLsbBool => "NormLsbBool",
            NormZeroRow => "NormZeroRow",
            NormQcapRange => "NormQcapRange",
            NormRemEq => "NormRemEq",
            NormRemRange => "NormRemRange",
            NormShift0Uniq => "NormShift0Uniq",
            TightBool => "TightBool",
            TightSigBool => "TightSigBool",
            TightOneHot => "TightOneHot",
            TightExtract => "TightExtract",
            TightCase1 => "TightCase1",
            TightSlack => "TightSlack",
            BlockTightEdge => "BlockTightEdge",
            BlockXFloor => "BlockXFloor",
            BlockMaxAttained => "BlockMaxAttained",
            FixedRne => "FixedRne",
            CastCode => "CastCode",
            CastWidth => "CastWidth",
            CastInactive => "CastInactive",
            InactiveTileZero => "InactiveTileZero",
            A17Ue8m0Range => "A17_UE8M0_RANGE",
            A17ClampFloor => "A17_CLAMP_FLOOR",
            TileMulLookup => "TileMulLookup",
            ShiftPairLookup => "ShiftPairLookup",
            ShiftPairSentinel => "ShiftPairSentinel",
            NegDeltaRange => "NegDeltaRange",
            CastMaxSelect => "CastMaxSelect",
            A17LowerBracket => "A17_LOWER_BRACKET",
            CastFinal => "CastFinal",
            RowMaxBool => "RowMaxBool",
            RowMaxSum => "RowMaxSum",
            RowMaxAttained => "RowMaxAttained",
            RowNzFloor => "RowNzFloor",
            DenomNonZero => "DenomNonZero",
            NonNegDivFinal => "NonNegDivFinal",
            QuotientRangeLogUp => "QuotientRangeLogUp",
            ScaledMatmul => "ScaledMatmul",
            ColDot => "ColDot",
            ScatterSum => "ScatterSum",
            ColEgTie => "COL_EG",
            OtailFloorTie => "OtailFloorTie",
            GainDyadicTie => "GainDyadicTie",
            CastInRange => "CastInRange",
            BlockActiveRow => "BlockActiveRow",
            CastBool => "CastBool",
            CastLowerBracket => "CastLowerBracket",
            CastActiveNonZero => "CastActiveNonZero",
            CastFloorSlack => "CastFloorSlack",
            UpRange => "UpRange",
            CoefQcapRange => "CoefQcapRange",
            NormVjpFrac => "NormVjpFrac",
            HeadOpRange => "HeadOpRange",
            HeadOpFrac => "HeadOpFrac",
            SingleScalePerTensor => "SingleScalePerTensor",
            StLeafTie => "StLeafTie",
        }
    }
}

// ---------------------------------------------------------------------------
// Integer and field helpers

fn bitlen(x: u128) -> u32 {
    128 - x.leading_zeros()
}

/// `RNE(n / 2^sh)` for a signed `n` (ties to even).
pub fn rne_shr(n: i128, sh: u32) -> i128 {
    if sh == 0 {
        return n;
    }
    if sh >= 126 {
        return 0;
    }
    let fl = n >> sh;
    let rem = n - (fl << sh);
    let half = 1i128 << (sh - 1);
    if rem > half || (rem == half && fl & 1 == 1) {
        fl + 1
    } else {
        fl
    }
}

/// Signed integer to its canonical field element (`|x| < p`).
fn fe(x: i128) -> u64 {
    if x >= 0 {
        gl::reduce(x as u128)
    } else {
        gl::neg(gl::reduce(x.unsigned_abs()))
    }
}

fn fbool(x: u64) -> bool {
    x <= 1
}

/// Canonical `x` lies in `[0, 2^bits)`.
fn fin(x: u64, bits: u32) -> bool {
    bits >= 64 || x < (1u64 << bits)
}

const INV2: u64 = (gl::P + 1) / 2;

fn fsum(v: &[u64]) -> u64 {
    v.iter().fold(0u64, |a, &x| gl::add(a, x))
}

fn transpose<T: Copy>(v: &[T], r: usize, c: usize) -> Vec<T> {
    let mut o = Vec::with_capacity(r * c);
    for j in 0..c {
        for i in 0..r {
            o.push(v[i * c + j]);
        }
    }
    o
}

fn take_cols(v: &[i64], r: usize, c: usize, c0: usize, w: usize) -> Vec<i64> {
    (0..r).flat_map(|i| v[i * c + c0..i * c + c0 + w].iter().copied()).collect()
}

fn n_bits_ok(x: i128) -> bool {
    x.unsigned_abs() < 1u128 << N_LIMIT_BITS
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), std only

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
const SHA_H0: [u32; 8] =
    [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

/// Streaming SHA-256.
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    n: usize,
    len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 { h: SHA_H0, buf: [0; 64], n: 0, len: 0 }
    }

    fn compress(&mut self, blk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[4 * i], blk[4 * i + 1], blk[4 * i + 2], blk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *x = x.wrapping_add(y);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        if self.n > 0 {
            let t = (64 - self.n).min(data.len());
            self.buf[self.n..self.n + t].copy_from_slice(&data[..t]);
            self.n += t;
            data = &data[t..];
            if self.n == 64 {
                let b = self.buf;
                self.compress(&b);
                self.n = 0;
            }
        }
        while data.len() >= 64 {
            let mut b = [0u8; 64];
            b.copy_from_slice(&data[..64]);
            self.compress(&b);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.n = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.n != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, x) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
        }
        out
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ---------------------------------------------------------------------------
// OCP E4M3FN on integers

/// Signed value of an E4M3FN code on the `2^-9` grid; `None` for the NaN
/// codes and for `0x80` (empty under the single zero `ZERO_Z1`).
pub fn e4m3_m0(code: u8) -> Option<i64> {
    if code & 0x7F == 0x7F || code == 0x80 {
        return None;
    }
    let (e, m) = ((code >> 3) & 0xF, (code & 7) as i64);
    let g = if e == 0 { m } else { (8 + m) << (e - 1) };
    Some(if code & 0x80 != 0 { -g } else { g })
}

/// RNE of `w * 2^d` (any `d`) onto E4M3 on the `2^-9` grid, as a code (`0x00`
/// for zero of either sign); `None` above `448` (no bracket asks for it).
pub fn e4m3_quantize(w: i128, d: i32) -> Option<u8> {
    if w == 0 {
        return Some(0);
    }
    let a = w.unsigned_abs();
    let top = bitlen(a) as i32 - 1 + d;
    if top > 17 {
        return None;
    }
    if top == 17 {
        let over = if d >= 0 {
            (a << d as u32) > E4M3_MAX_GRID as u128
        } else {
            a > (E4M3_MAX_GRID as u128) << (-d) as u32
        };
        if over {
            return None;
        }
    }
    let s = (top - 3).max(0);
    let sh = s - d;
    let m = if sh <= 0 { (a << (-sh) as u32) as i128 } else { rne_shr(a as i128, sh as u32) };
    let y = m << s;
    if y == 0 {
        return Some(0);
    }
    if y > E4M3_MAX_GRID as i128 {
        return None;
    }
    let y = y as u32;
    let mag = if y < 8 {
        y as u8
    } else {
        let e = 31 - y.leading_zeros() - 2;
        ((e << 3) | ((y >> (e - 1)) - 8)) as u8
    };
    Some(if w < 0 { mag | 0x80 } else { mag })
}

/// The RNE fiber of `code` on the `2^-10` half-ulp grid at `t_b = 1`:
/// `(M_lo, M_hi, m_lo_adj, m_hi_adj)`. An adjustment is 1 at an interior
/// midpoint next to an odd code (the tie goes to the even neighbour).
pub fn e4m3_fiber(code: u8) -> Option<(i64, i64, i64, i64)> {
    let v = e4m3_m0(code)?;
    let mag = code & 0x7F;
    let (lo, hi, la, ha) = if mag == 0 {
        (-1, 1, 0, 0)
    } else {
        let g = v.abs();
        let odd = (mag & 1) as i64;
        let lo = g + e4m3_m0(mag - 1)?;
        let (hi, ha) = if mag == 0x7E { (2 * g, 0) } else { (g + e4m3_m0(mag + 1)?, odd) };
        (lo, hi, odd, ha)
    };
    Some(if code & 0x80 != 0 { (-hi, -lo, ha, la) } else { (lo, hi, la, ha) })
}

pub fn is_e4m3_value(x: i64) -> bool {
    e4m3_quantize(x as i128, 0).and_then(e4m3_m0) == Some(x)
}

// ---------------------------------------------------------------------------
// A17 on integers

/// `ceil(log2(amax 2^g / 448))` for an integer `amax > 0` on the grid `2^g`,
/// before the clamp: the least `e` with `amax <= 7 * 2^(e + 6 - g)`.
pub fn e_raw_int_unclamped(amax: u128, g: i32) -> i32 {
    let b = bitlen(amax) as i32;
    let t = if amax * 8 <= 7u128 << b { b - 3 } else { b - 2 };
    t + g - 6
}

pub fn e_raw_int(amax: u128, g: i32) -> i32 {
    e_raw_int_unclamped(amax, g).clamp(UE8M0_MIN, UE8M0_MAX)
}

/// Oracle-5 E4M3 view of an FP32 matrix `[out, in]`: `tile_h x 128` tiles
/// (`tile_h = min(128, out)`), the A17 rule per tile, then every active tile
/// raised to the per-matrix floor `w_floor = max e_raw - 6`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightView {
    pub rows: usize,
    pub cols: usize,
    pub tile_h: usize,
    pub codes: Vec<u8>,
    pub e_w: Vec<i32>,
    pub nz: Vec<u8>,
    pub w_floor: i32,
    pub tile_mul: Vec<i32>,
}

impl WeightView {
    pub fn from_fp32(w: &[u32], rows: usize, cols: usize) -> Result<WeightView, B3Error> {
        let tile_h = rows.min(TILE);
        if rows == 0 || rows % tile_h != 0 || cols % TILE != 0 || w.len() != rows * cols {
            return Err(B3Error::Shape("weight"));
        }
        let (tr, tc) = (rows / tile_h, cols / TILE);
        let mut amax = vec![0u32; tr * tc];
        for i in 0..rows {
            for j in 0..cols {
                let x = w[i * cols + j];
                if x & 0x7F80_0000 == 0x7F80_0000 {
                    return Err(B3Error::NonFinite { bits: x });
                }
                let t = (i / tile_h) * tc + j / TILE;
                amax[t] = amax[t].max(x & 0x7FFF_FFFF);
            }
        }
        let mut e_raw = vec![0i32; tr * tc];
        let mut nz = vec![0u8; tr * tc];
        for t in 0..tr * tc {
            match scale_a17_ref::ue8m0_from_fp32_bits(amax[t]) {
                Ok(Some(e)) => {
                    e_raw[t] = e;
                    nz[t] = 1;
                }
                Ok(None) => {}
                Err(_) => return Err(B3Error::NonFinite { bits: amax[t] }),
            }
        }
        let w_floor =
            (0..tr * tc).filter(|&t| nz[t] == 1).map(|t| e_raw[t]).max().map_or(0, |m| m - FLOOR_BINADES);
        let e_w: Vec<i32> = (0..tr * tc).map(|t| if nz[t] == 1 { e_raw[t].max(w_floor) } else { 0 }).collect();
        let tile_mul = (0..tr * tc).map(|t| if nz[t] == 1 { 1 << (e_w[t] - w_floor) } else { 0 }).collect();
        let mut codes = vec![0u8; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let t = (i / tile_h) * tc + j / TILE;
                if nz[t] == 0 {
                    continue;
                }
                let x = w[i * cols + j];
                let (ec, f) = ((x >> 23) & 0xFF, x & 0x7F_FFFF);
                let m = (f | if ec > 0 { 1 << 23 } else { 0 }) as i128;
                let sm = if x >> 31 == 1 { -m } else { m };
                let d = ec.max(1) as i32 - 150 - e_w[t] + 9;
                codes[i * cols + j] = e4m3_quantize(sm, d).ok_or(B3Error::Internal("weight bracket"))?;
            }
        }
        Ok(WeightView { rows, cols, tile_h, codes, e_w, nz, w_floor, tile_mul })
    }

    /// The v2.4 view (2.1 item 5): one scale per tensor, `s_T = clamp(-e_max,
    /// -9, 126)` with `e_max` the largest A17 tile exponent, so `w_floor =
    /// e_W = -s_T` and every active tile has `tile_mul = 1`.
    pub fn from_fp32_per_tensor(w: &[u32], rows: usize, cols: usize) -> Result<WeightView, B3Error> {
        let tile_h = rows.min(TILE);
        if rows == 0 || rows % tile_h != 0 || cols % TILE != 0 || w.len() != rows * cols {
            return Err(B3Error::Shape("weight"));
        }
        let (tr, tc) = (rows / tile_h, cols / TILE);
        let mut amax = vec![0u32; tr * tc];
        for i in 0..rows {
            for j in 0..cols {
                let x = w[i * cols + j];
                if x & 0x7F80_0000 == 0x7F80_0000 {
                    return Err(B3Error::NonFinite { bits: x });
                }
                let t = (i / tile_h) * tc + j / TILE;
                amax[t] = amax[t].max(x & 0x7FFF_FFFF);
            }
        }
        let nz: Vec<u8> = amax.iter().map(|&a| (a != 0) as u8).collect();
        let e_w = -s_t_of_top(amax.iter().copied().max().unwrap_or(0))?;
        let mut codes = vec![0u8; rows * cols];
        for (x, &bits) in w.iter().enumerate() {
            if bits & 0x7FFF_FFFF == 0 {
                continue;
            }
            let (ec, f) = ((bits >> 23) & 0xFF, bits & 0x7F_FFFF);
            let m = (f | if ec > 0 { 1 << 23 } else { 0 }) as i128;
            let sm = if bits >> 31 == 1 { -m } else { m };
            codes[x] = e4m3_quantize(sm, ec.max(1) as i32 - 150 - e_w + 9)
                .ok_or(B3Error::Domain { what: "weight saturates at s_T = -9", value: bits as i128 })?;
        }
        let per_tile = |on: i32| nz.iter().map(|&z| if z == 1 { on } else { 0 }).collect::<Vec<i32>>();
        Ok(WeightView { rows, cols, tile_h, codes, e_w: per_tile(e_w), tile_mul: per_tile(1), nz, w_floor: e_w })
    }

    fn tile_of(&self, i: usize, j: usize) -> usize {
        (i / self.tile_h) * (self.cols / TILE) + j / TILE
    }
}

/// `s_T = clamp(-e_max, -9, 126)` of a tensor whose largest magnitude word
/// is `top` (`0` for an all-zero tensor).
fn s_t_of_top(top: u32) -> Result<i32, B3Error> {
    match scale_a17_ref::ue8m0_from_fp32_bits(top) {
        Ok(Some(e)) => Ok((-e).clamp(S_T_MIN, UE8M0_MAX)),
        Ok(None) => Ok(0),
        Err(_) => Err(B3Error::NonFinite { bits: top }),
    }
}

/// The `LayerLeafFracs` entry `frac(W) = 9 + s_T` of an FP32 weight.
pub fn weight_frac(w: &[u32]) -> Result<i32, B3Error> {
    s_t_of_top(w.iter().map(|&x| x & 0x7FFF_FFFF).max().unwrap_or(0)).map(|st| st + 9)
}

/// The E4M3 operand of integers `x` on `2^-x_frac`, on `2^-op_frac` (`m0` of
/// the RNE code, saturating at `448`).
pub fn e4m3_operand(x: &[i64], x_frac: i32, op_frac: i32) -> Vec<i64> {
    x.iter()
        .map(|&v| match e4m3_quantize(v as i128, op_frac - x_frac).and_then(e4m3_m0) {
            Some(m) => m,
            None => v.signum() * E4M3_MAX_GRID,
        })
        .collect()
}

impl WeightView {

    /// `m0(code) * tile_mul`, row-major `[out, in]`, on `2^(w_floor - 9)`.
    pub fn scaled(&self) -> Vec<i32> {
        (0..self.rows * self.cols)
            .map(|x| {
                let (i, j) = (x / self.cols, x % self.cols);
                e4m3_m0(self.codes[x]).unwrap_or(0) as i32 * self.tile_mul[self.tile_of(i, j)]
            })
            .collect()
    }

    /// The dgrad B operand `[in, out]`: contraction over the output rows.
    pub fn scaled_t(&self) -> Vec<i32> {
        transpose(&self.scaled(), self.rows, self.cols)
    }

    /// A view from committed codes and per-tile exponents (value `m0(code) *
    /// 2^(e - 9)`), checked against the Oracle-5 rules: `floor = max e - 6`,
    /// every active tile in `[floor, floor + 6]`, inactive tiles all zero.
    pub fn from_codes(rows: usize, cols: usize, codes: Vec<u8>, e_tile: &[i32], nz: Vec<u8>, w_floor: i32) -> Result<WeightView, B3Error> {
        let tile_h = rows.min(TILE);
        if rows == 0 || rows % tile_h != 0 || cols % TILE != 0 || codes.len() != rows * cols {
            return Err(B3Error::Shape("weight"));
        }
        let (tr, tc) = (rows / tile_h, cols / TILE);
        need(e_tile.len() == tr * tc && nz.len() == tr * tc && nz.iter().all(|&z| z <= 1), "weight tiles")?;
        let top = (0..tr * tc).filter(|&t| nz[t] == 1).map(|t| e_tile[t]).max();
        need(top.map_or(0, |m| m - FLOOR_BINADES) == w_floor, "weight floor")?;
        let mut e_w = vec![0i32; tr * tc];
        let mut tile_mul = vec![0i32; tr * tc];
        for t in 0..tr * tc {
            if nz[t] == 1 {
                let e = e_tile[t];
                if !(UE8M0_MIN..=UE8M0_MAX).contains(&e) || !(w_floor..=w_floor + FLOOR_BINADES).contains(&e) {
                    return Err(B3Error::Domain { what: "weight tile exponent", value: e as i128 });
                }
                e_w[t] = e;
                tile_mul[t] = 1 << (e - w_floor);
            }
        }
        for (x, &c) in codes.iter().enumerate() {
            let t = (x / cols / tile_h) * tc + (x % cols) / TILE;
            if e4m3_m0(c).is_none() || (nz[t] == 0 && c != 0) {
                return Err(B3Error::Domain { what: "weight code", value: c as i128 });
            }
        }
        Ok(WeightView { rows, cols, tile_h, codes, e_w, nz, w_floor, tile_mul })
    }

    /// A v2.6 per-tensor view from committed codes: every active tile on
    /// `e_W = -s_T` with `tile_mul = 1`, `s_T` in `[-9, 126]`.
    pub fn from_codes_per_tensor(rows: usize, cols: usize, codes: Vec<u8>, e_tile: &[i32], nz: Vec<u8>, s_t: i32) -> Result<WeightView, B3Error> {
        let tile_h = rows.min(TILE);
        if rows == 0 || rows % tile_h != 0 || cols % TILE != 0 || codes.len() != rows * cols {
            return Err(B3Error::Shape("weight"));
        }
        let (tr, tc) = (rows / tile_h, cols / TILE);
        need(e_tile.len() == tr * tc && nz.len() == tr * tc && nz.iter().all(|&z| z <= 1), "weight tiles")?;
        if !(S_T_MIN..=UE8M0_MAX).contains(&s_t) {
            return Err(B3Error::Domain { what: "per-tensor s_T", value: s_t as i128 });
        }
        if let Some(t) = (0..tr * tc).find(|&t| nz[t] == 1 && e_tile[t] != -s_t) {
            return Err(B3Error::Domain { what: "weight tile exponent under s_T", value: e_tile[t] as i128 });
        }
        for (x, &c) in codes.iter().enumerate() {
            let t = (x / cols / tile_h) * tc + (x % cols) / TILE;
            if e4m3_m0(c).is_none() || (nz[t] == 0 && c != 0) {
                return Err(B3Error::Domain { what: "weight code", value: c as i128 });
            }
        }
        let per_tile = |on: i32| nz.iter().map(|&z| if z == 1 { on } else { 0 }).collect::<Vec<i32>>();
        Ok(WeightView { rows, cols, tile_h, codes, e_w: per_tile(-s_t), tile_mul: per_tile(1), nz, w_floor: -s_t })
    }
}

// ---------------------------------------------------------------------------
// Rounded 2^-24 division (4.2)

/// `p = floor((2^24 e + floor(D/2)) / D)`; `p <= 2^24` when `e <= D`.
pub fn div_2p24(e: u64, d: u64) -> Result<u64, B3Error> {
    if d == 0 {
        return Err(B3Error::Domain { what: "denominator 0", value: 0 });
    }
    let p = (((e as u128) << P_FRAC) + (d as u128 / 2)) / d as u128;
    if p > 1u128 << P_FRAC {
        return Err(B3Error::Domain { what: "quotient above 2^24", value: p as i128 });
    }
    Ok(p as u64)
}

/// Witness of one division: `r_val = 2^25 e + D - 2 p D`, `s_val = 2D - 1 -
/// r_val`, `p_one = [p == 2^24]`, and `D^-1` (set only where `D` is private).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DivWitness {
    pub e: u64,
    pub d: u64,
    pub p: u64,
    pub p_one: u64,
    pub r_val: u64,
    pub d_inv: u64,
}

pub fn div_witness(e: u64, d: u64) -> Result<DivWitness, B3Error> {
    let p = div_2p24(e, d)?;
    let r = ((e as u128) << 25) + d as u128 - 2 * p as u128 * d as u128;
    Ok(DivWitness {
        e,
        d,
        p,
        p_one: (p == 1 << P_FRAC) as u64,
        r_val: r as u64,
        d_inv: 0,
    })
}

/// FP32 RNE of `1/N` for the CE mean: `mant` with the hidden bit and the
/// right shift, so the scale is `mant * 2^-shift`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeScale {
    pub n: u64,
    pub bits: u32,
    pub mant: u64,
    pub shift: u32,
}

fn int_to_fp32(n: u64) -> u32 {
    let b = 64 - n.leading_zeros();
    ((126 + b) << 23) | ((n << (24 - b)) as u32 & 0x7F_FFFF)
}

pub fn ce_scale(n: u64) -> Result<CeScale, B3Error> {
    if n == 0 {
        return Err(B3Error::AllMasked);
    }
    if n >= 1 << 24 {
        return Err(B3Error::Domain { what: "unmasked rows", value: n as i128 });
    }
    let bits = fp32_rne_ref::div(fp32_rne_ref::ONE, int_to_fp32(n)).map_err(|_| B3Error::Internal("ce scale"))?;
    let ec = (bits >> 23) & 0xFF;
    if ec == 0 {
        return Err(B3Error::Internal("ce scale subnormal"));
    }
    Ok(CeScale { n, bits, mant: ((bits & 0x7F_FFFF) | 1 << 23) as u64, shift: 150 - ec })
}

/// Row `i` keeps its loss iff `i + 1 < S` and `loss_mask[i + 1] = 1`, so the
/// last row is masked (`em = 1 - eq(s, S - 1)`).
pub fn row_mask(loss_mask: &[u8]) -> Vec<bool> {
    let s = loss_mask.len();
    (0..s).map(|i| i + 1 < s && loss_mask[i + 1] == 1).collect()
}

// ---------------------------------------------------------------------------
// Fixture helpers (declared, synthetic; not the forward prover)

fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << bitlen(n).div_ceil(2);
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Frac-14 RMSNorm of the fixture on rows of `x` (grid `2^-x_frac`): `u =
/// RNE(sqrt(d 2^(2(14 + x_frac)) / (sum x^2 + 1)))`, `x_pre = RNE(u x /
/// 2^x_frac)` on `2^-14`. Returns `(u, x_pre)`.
pub fn rmsnorm_frac14(x: &[i64], rows: usize, cols: usize, x_frac: u32) -> (Vec<i64>, Vec<i64>) {
    let mut u = Vec::with_capacity(rows);
    let mut xp = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let ss: u128 = row.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
        let num = (cols as u128) << (2 * (K_RF + x_frac));
        let ur = ((isqrt(4 * num / (ss + 1)) + 1) / 2).clamp(1, (1 << 24) - 1) as i64;
        u.push(ur);
        xp.extend(row.iter().map(|&v| rne_shr(ur as i128 * v as i128, x_frac) as i64));
    }
    (u, xp)
}

/// E4M3 `silu` and `silu'` of a gate on `2^-gate_frac`: the Q40 values of
/// `bwd_ref::silu_fixed`, each RNE-cast to E4M3 at scale 0 (`2^-9` grid).
pub fn e4m3_silu(gate: i64, gate_frac: u32) -> (i64, i64) {
    let (sv, sp) = silu_fixed(gate, gate_frac, 40);
    let q = |v: i64| {
        e4m3_quantize(v as i128, -31)
            .and_then(e4m3_m0)
            .unwrap_or(if v < 0 { -E4M3_MAX_GRID } else { E4M3_MAX_GRID })
    };
    (q(sv), q(sp))
}

/// GainDyadicSpec of an FP32 gain: `(gsm, e_c)` with `gsm = (-1)^s (f +
/// 2^23 h)` and `e_c = max(e, 1) - 150`.
pub fn gain_dyadic(bits: u32) -> Result<(i64, i32), B3Error> {
    let (s, e, f) = (bits >> 31, (bits >> 23) & 0xFF, bits & 0x7F_FFFF);
    if e == 255 {
        return Err(B3Error::NonFinite { bits });
    }
    let m = (f | if e > 0 { 1 << 23 } else { 0 }) as i64;
    Ok((if s == 1 { -m } else { m }, e.max(1) as i32 - 150))
}

/// `RNE(x_pre * gamma)` on the `2^-14` grid (the fixture's post-gain view).
pub fn apply_gain(x_pre: &[i64], gamma: &[u32], rows: usize, cols: usize) -> Result<Vec<i64>, B3Error> {
    let gd: Vec<(i64, i32)> = gamma.iter().map(|&b| gain_dyadic(b)).collect::<Result<_, _>>()?;
    Ok((0..rows * cols)
        .map(|i| {
            let (gsm, ec) = gd[i % cols];
            let p = x_pre[i] as i128 * gsm as i128;
            (if ec <= 0 { rne_shr(p, (-ec) as u32) } else { p << ec }) as i64
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Block normalizer (2.3)

/// Shape of one normalizer leg: limbs of the remainder range, the
/// `NormShift` flush row, and the residual passthrough (`sh_min = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegParams {
    pub limbs: u32,
    pub flush_at: u32,
    pub residual: bool,
}

impl LegParams {
    /// 1 limb (`N3b, N14b, HN1b`, the v2.2 gain path).
    pub const L1: LegParams = LegParams { limbs: 1, flush_at: 48, residual: false };
    /// 2 limbs, flush at `sh >= 48` (declared `B.3-Core`).
    pub const L2: LegParams = LegParams { limbs: 2, flush_at: 48, residual: false };
    /// 3 limbs, flush at `sh >= 60` (`HN1`).
    pub const L3: LegParams = LegParams { limbs: 3, flush_at: 60, residual: false };
    /// Residual passthrough (`N5`, `N16`): `NormShift_res`, active `sh` in
    /// `[1, 23]`; from `sh = 24` `|q_in| <= 2^23` rounds to 0 exactly.
    pub const RES: LegParams = LegParams { limbs: 1, flush_at: 24, residual: true };

    pub fn sh_min(&self) -> i64 {
        self.residual as i64
    }
    /// Width of the `r_val` and `s_val` ranges (the 3-limb top limb has 12 bits).
    pub fn rem_bits(&self) -> u32 {
        (24 * self.limbs).min(60)
    }
    pub fn edge_bits(&self) -> u32 {
        if self.limbs >= 3 {
            60
        } else {
            48
        }
    }
}

/// One `NormShift[0..63]` tuple, as field elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ShiftRow {
    pub s: u64,
    pub s_half: u64,
    pub qcap: u64,
    pub is_sh0: u64,
    pub is_zero_row: u64,
}

/// `NormShift[sh_cap]` of a leg; `None` outside the table (`sh_cap > 63`, or
/// `sh_cap = 0` on a residual leg).
pub fn norm_shift(p: LegParams, w_q: u32, sh_cap: u64) -> Option<ShiftRow> {
    if sh_cap > 63 || (p.residual && sh_cap == 0) {
        return None;
    }
    let sh = sh_cap as u32;
    if sh >= p.flush_at {
        return Some(ShiftRow { is_zero_row: 1, ..ShiftRow::default() });
    }
    let qe = w_q.min(62u32.saturating_sub(sh));
    Some(ShiftRow {
        s: 1u64 << sh,
        s_half: if sh == 0 { 0 } else { 1u64 << (sh - 1) },
        qcap: 1u64 << qe,
        is_sh0: (sh == 0) as u64,
        is_zero_row: 0,
    })
}

/// Input claim of one leg: `N` on the grid `2^e_in[row]`, and `row_nz_in`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegIn {
    pub params: LegParams,
    pub rows: usize,
    pub cols: usize,
    pub n: Vec<i128>,
    pub e_in: Vec<i32>,
    pub row_nz_in: Vec<u8>,
}

/// Committed witness of one leg (field elements).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormLeg {
    pub input: LegIn,
    pub q: Vec<u64>,
    pub q_lsb: Vec<u64>,
    pub r_val: Vec<u64>,
    pub sh_cap: Vec<u64>,
    pub is_far: Vec<u64>,
    pub far_excess: Vec<u64>,
    pub shift: Vec<ShiftRow>,
    pub tight_row_oh: Vec<u64>,
}

impl NormLeg {
    pub fn q_int(&self) -> Vec<i64> {
        self.q.iter().map(|&x| gl::to_i64(x)).collect()
    }
}

/// Per-block tightness witness (Option (a), separable). The row one-hot
/// (`leg_sel`, `tight_row_oh`) names an active row of every active block,
/// lifted ones included; `c2_en = a_on (1 - is_sh0)` enables Case 2.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BlockTight {
    pub leg_sel: Vec<u64>,
    pub col_oh: Vec<u64>,
    pub is_sh0: u64,
    pub is_edge_q: u64,
    pub sig: u64,
    pub c2_en: u64,
    pub q: u64,
    pub r_val: u64,
    pub s: u64,
    pub s_half: u64,
    pub abs_q: u64,
    pub slack: u64,
    pub rem_signed: u64,
    pub edge_slack: u64,
}

impl BlockTight {
    /// Recompute `c2_en` and the derived scalars from `(q, r, S, S_half,
    /// sig, flags)` under `a_on = blk_nz - xfl_tight`.
    pub fn derive(&mut self, a_on: u64, w_q: u32) {
        let sgn = gl::sub(1, gl::mul(2, self.sig));
        self.abs_q = gl::mul(sgn, self.q);
        self.rem_signed = gl::mul(sgn, gl::sub(self.r_val, self.s_half));
        self.c2_en = gl::mul(a_on, gl::sub(1, self.is_sh0));
        let half = 1u64 << (w_q - 1);
        self.slack = gl::mul(gl::mul(self.c2_en, gl::sub(1, self.is_edge_q)), gl::sub(self.abs_q, half + 1));
        let four_rem = gl::mul(4, self.rem_signed);
        self.edge_slack = gl::mul(gl::mul(self.c2_en, self.is_edge_q), gl::sub(gl::sub(four_rem, self.s), 1));
    }
}

/// Option (b) record of one site (2.3 item 5): `e_blk = max(e_blk_a,
/// e_blk_max - 6)` on active blocks; `xfl_tight` marks a lifted block.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct XFloor {
    pub any_nz: u64,
    pub e_blk_max: i32,
    pub blk_max_oh: Vec<u64>,
    pub xfl_tight: Vec<u64>,
    pub fl: Vec<u64>,
}

impl XFloor {
    /// The record of a declared `e_blk`: `blk_max_oh` on the first block
    /// attaining the max, `xfl_tight` where the choice is [`TightChoice::Lifted`].
    pub fn of(e_blk: &[i32], blk_nz: &[u64], choice: &[TightChoice]) -> XFloor {
        let active = || (0..e_blk.len()).filter(|&b| blk_nz[b] == 1);
        let top = active().map(|b| e_blk[b]).max();
        let e_blk_max = top.unwrap_or(0);
        let first = active().find(|&b| e_blk[b] == e_blk_max);
        let mut x = XFloor {
            any_nz: top.is_some() as u64,
            e_blk_max,
            blk_max_oh: (0..e_blk.len()).map(|b| (Some(b) == first) as u64).collect(),
            xfl_tight: choice.iter().map(|c| matches!(c, TightChoice::Lifted { .. }) as u64).collect(),
            fl: vec![0; e_blk.len()],
        };
        x.set_fl(e_blk, blk_nz);
        x
    }

    /// `fl = blk_nz (e_blk - e_blk_max + 6)` as field elements.
    pub fn set_fl(&mut self, e_blk: &[i32], blk_nz: &[u64]) {
        self.fl = (0..e_blk.len())
            .map(|b| gl::mul(blk_nz[b], fe(e_blk[b] as i128 - self.e_blk_max as i128 + FLOOR_BINADES as i128)))
            .collect();
    }
}

/// Committed witness of one normalizer group (legs share `e_blk`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormGroup {
    pub w_q: u32,
    pub block_rows: usize,
    pub legs: Vec<NormLeg>,
    pub e_blk: Vec<i32>,
    pub blk_nz: Vec<u64>,
    pub tight: Vec<BlockTight>,
    /// `None` on a v2.2 site and on the gain normalizer.
    pub xfloor: Option<XFloor>,
}

impl NormGroup {
    /// `sum_m q_m`, the group's output on the grid `2^e_blk[block]`.
    pub fn sum_q(&self) -> Vec<i64> {
        let mut out = vec![0i64; self.legs[0].q.len()];
        for leg in &self.legs {
            for (o, &x) in out.iter_mut().zip(&leg.q) {
                *o += gl::to_i64(x);
            }
        }
        out
    }
}

/// The tightness row and column a block's witness selects. `Lifted` is an
/// active block pinned by Option (b) (`xfl_tight = 1`): it names an active
/// row (a zero row allowed) and runs neither Option (a) case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TightChoice {
    Inactive,
    Lifted { leg: usize, row: usize },
    Case1 { leg: usize, row: usize },
    Case2 { leg: usize, row: usize, col: usize, edge: bool },
}

fn group_shape(legs: &[LegIn], block_rows: usize) -> Result<(usize, usize), B3Error> {
    let first = legs.first().ok_or(B3Error::Shape("normalizer without legs"))?;
    let (rows, cols) = (first.rows, first.cols);
    if block_rows == 0 || rows == 0 || rows % block_rows != 0 {
        return Err(B3Error::Shape("normalizer rows"));
    }
    for l in legs {
        if l.rows != rows
            || l.cols != cols
            || l.n.len() != rows * cols
            || l.e_in.len() != rows
            || l.row_nz_in.len() != rows
        {
            return Err(B3Error::Shape("normalizer leg"));
        }
    }
    Ok((rows, cols))
}

/// Fill every witness of a group for a given `e_blk` and tightness choice,
/// with the Option (b) record when `xfloor`. Used by the honest prover and
/// by tests that build forged candidates.
pub fn build_norm_witness(
    w_q: u32,
    block_rows: usize,
    legs: Vec<LegIn>,
    e_blk: Vec<i32>,
    choice: &[TightChoice],
    xfloor: bool,
) -> Result<NormGroup, B3Error> {
    let (rows, cols) = group_shape(&legs, block_rows)?;
    let nb = rows / block_rows;
    if e_blk.len() != nb || choice.len() != nb || !(2..=23).contains(&w_q) {
        return Err(B3Error::Shape("normalizer blocks"));
    }
    if !xfloor && choice.iter().any(|c| matches!(c, TightChoice::Lifted { .. })) {
        return Err(B3Error::Shape("lifted block without Option (b)"));
    }
    let mut blk_nz = vec![0u64; nb];
    for leg in &legs {
        for s in 0..rows {
            if leg.row_nz_in[s] == 1 {
                blk_nz[s / block_rows] = 1;
            }
        }
    }
    let mut out = Vec::with_capacity(legs.len());
    for input in legs {
        let mut nl = NormLeg {
            q: vec![0; rows * cols],
            q_lsb: vec![0; rows * cols],
            r_val: vec![0; rows * cols],
            sh_cap: vec![63; rows],
            is_far: vec![0; rows],
            far_excess: vec![0; rows],
            shift: vec![ShiftRow::default(); rows],
            tight_row_oh: vec![0; rows],
            input,
        };
        for s in 0..rows {
            let b = s / block_rows;
            if nl.input.row_nz_in[s] == 1 {
                let sh = e_blk[b] as i64 - nl.input.e_in[s] as i64;
                if sh < 0 {
                    return Err(B3Error::Domain { what: "shift below 0", value: sh as i128 });
                }
                if sh >= 64 {
                    nl.is_far[s] = 1;
                    nl.far_excess[s] = fe((sh - 64) as i128);
                } else {
                    nl.sh_cap[s] = sh as u64;
                }
            }
            let t = norm_shift(nl.input.params, w_q, nl.sh_cap[s])
                .ok_or(B3Error::Domain { what: "shift outside NormShift", value: nl.sh_cap[s] as i128 })?;
            nl.shift[s] = t;
            if t.is_zero_row == 1 {
                continue;
            }
            let sh = nl.sh_cap[s] as u32;
            for j in 0..cols {
                let i = s * cols + j;
                let x = nl.input.n[i];
                let q = rne_shr(x, sh);
                let ql = q & 1;
                let eff = ql * (1 - t.is_sh0 as i128);
                nl.q[i] = fe(q);
                nl.q_lsb[i] = ql as u64;
                nl.r_val[i] = fe(x - q * t.s as i128 + t.s_half as i128 - eff);
            }
        }
        out.push(nl);
    }
    let xf = xfloor.then(|| XFloor::of(&e_blk, &blk_nz, choice));
    let mut tight = Vec::with_capacity(nb);
    for b in 0..nb {
        let rb = b * block_rows..(b + 1) * block_rows;
        let mut t = BlockTight { leg_sel: vec![0; out.len()], col_oh: vec![0; cols], ..BlockTight::default() };
        match choice[b] {
            TightChoice::Inactive => {}
            TightChoice::Lifted { leg, row } => {
                if leg >= out.len() || !rb.contains(&row) {
                    return Err(B3Error::Shape("tight choice"));
                }
                t.leg_sel[leg] = 1;
                out[leg].tight_row_oh[row] = 1;
            }
            TightChoice::Case1 { leg, row } => {
                if leg >= out.len() || !rb.contains(&row) {
                    return Err(B3Error::Shape("tight choice"));
                }
                t.leg_sel[leg] = 1;
                out[leg].tight_row_oh[row] = 1;
                t.is_sh0 = 1;
            }
            TightChoice::Case2 { leg, row, col, edge } => {
                if leg >= out.len() || !rb.contains(&row) || col >= cols {
                    return Err(B3Error::Shape("tight choice"));
                }
                t.leg_sel[leg] = 1;
                out[leg].tight_row_oh[row] = 1;
                t.col_oh[col] = 1;
                t.is_edge_q = edge as u64;
            }
        }
        for nl in &out {
            for s in rb.clone() {
                let oh = nl.tight_row_oh[s];
                if oh == 0 {
                    continue;
                }
                t.s = gl::add(t.s, gl::mul(oh, nl.shift[s].s));
                t.s_half = gl::add(t.s_half, gl::mul(oh, nl.shift[s].s_half));
                for j in 0..cols {
                    let w = gl::mul(oh, t.col_oh[j]);
                    t.q = gl::add(t.q, gl::mul(w, nl.q[s * cols + j]));
                    t.r_val = gl::add(t.r_val, gl::mul(w, nl.r_val[s * cols + j]));
                }
            }
        }
        t.sig = (gl::to_i64(t.q) < 0) as u64;
        let lifted = xf.as_ref().map_or(0, |x| x.xfl_tight[b]);
        t.derive(gl::sub(blk_nz[b], lifted), w_q);
        tight.push(t);
    }
    Ok(NormGroup { w_q, block_rows, legs: out, e_blk, blk_nz, tight, xfloor: xf })
}

/// Least `sh >= 0` with `RNE(amax / 2^sh) <= 2^w_q`.
pub fn min_shift(amax: u128, w_q: u32) -> u32 {
    let lim = 1i128 << w_q;
    if amax as i128 <= lim {
        return 0;
    }
    let mut sh = bitlen(amax) - w_q - 1;
    while rne_shr(amax as i128, sh) > lim {
        sh += 1;
    }
    sh
}

fn honest_choice(
    w_q: u32,
    block_rows: usize,
    legs: &[LegIn],
    b: usize,
    e: i64,
) -> Result<TightChoice, B3Error> {
    let rb = b * block_rows..(b + 1) * block_rows;
    for (m, leg) in legs.iter().enumerate() {
        for s in rb.clone() {
            if leg.row_nz_in[s] == 1 && e - leg.e_in[s] as i64 == leg.params.sh_min() {
                return Ok(TightChoice::Case1 { leg: m, row: s });
            }
        }
    }
    let half = 1i128 << (w_q - 1);
    for (m, leg) in legs.iter().enumerate() {
        for s in rb.clone() {
            let sh = e - leg.e_in[s] as i64;
            if leg.row_nz_in[s] != 1 || sh >= leg.params.flush_at as i64 {
                continue;
            }
            for j in 0..leg.cols {
                let x = leg.n[s * leg.cols + j];
                let aq = rne_shr(x, sh as u32).abs();
                if aq > half {
                    return Ok(TightChoice::Case2 { leg: m, row: s, col: j, edge: false });
                }
                if aq == half {
                    let rem = x.abs() - aq * (1i128 << sh);
                    if 4 * rem - (1i128 << sh) - 1 >= 0 {
                        return Ok(TightChoice::Case2 { leg: m, row: s, col: j, edge: true });
                    }
                }
            }
        }
    }
    Err(B3Error::Internal("no tightness witness"))
}

/// The row witness of a lifted block: its first active row in leg order.
fn first_active_row(block_rows: usize, legs: &[LegIn], b: usize) -> Result<TightChoice, B3Error> {
    for (m, leg) in legs.iter().enumerate() {
        if let Some(s) = (b * block_rows..(b + 1) * block_rows).find(|&s| leg.row_nz_in[s] == 1) {
            return Ok(TightChoice::Lifted { leg: m, row: s });
        }
    }
    Err(B3Error::Internal("lifted block without an active row"))
}

/// The honest normalizer: `e_blk_a = max(max_active(e_in + sh_min),
/// max_active(e_in + minsh_row))` over active rows only; with `xfloor` an
/// active block below `e_blk_max - 6` is lifted to it (and only then marked
/// `xfl_tight`); then the witness.
pub fn normalize(w_q: u32, block_rows: usize, legs: Vec<LegIn>, xfloor: bool) -> Result<NormGroup, B3Error> {
    let (rows, cols) = group_shape(&legs, block_rows)?;
    let nb = rows / block_rows;
    for leg in &legs {
        for s in 0..rows {
            let row = &leg.n[s * cols..(s + 1) * cols];
            if let Some(&x) = row.iter().find(|&&x| !n_bits_ok(x)) {
                return Err(B3Error::Domain { what: "normalizer input |N| >= 2^62", value: x });
            }
            if leg.row_nz_in[s] == 0 && row.iter().any(|&x| x != 0) {
                return Err(B3Error::Domain { what: "inactive row holds a nonzero", value: s as i128 });
            }
        }
    }
    let mut e_blk_a: Vec<Option<i64>> = vec![None; nb];
    for (b, ea) in e_blk_a.iter_mut().enumerate() {
        for leg in &legs {
            for s in b * block_rows..(b + 1) * block_rows {
                if leg.row_nz_in[s] != 1 {
                    continue;
                }
                let e = leg.e_in[s] as i64;
                let amax = leg.n[s * cols..(s + 1) * cols].iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
                let need = (e + leg.params.sh_min()).max(e + min_shift(amax, w_q) as i64);
                *ea = Some(ea.map_or(need, |x| x.max(need)));
            }
        }
    }
    let lift = e_blk_a.iter().flatten().max().map(|&m| m - FLOOR_BINADES as i64).filter(|_| xfloor);
    let mut e_blk = vec![0i32; nb];
    let mut choice = vec![TightChoice::Inactive; nb];
    for b in 0..nb {
        let Some(ea) = e_blk_a[b] else { continue };
        let e = match lift {
            Some(fl) if ea < fl => fl,
            _ => ea,
        };
        e_blk[b] = i32::try_from(e).map_err(|_| B3Error::Domain { what: "e_blk", value: e as i128 })?;
        choice[b] = if e > ea { first_active_row(block_rows, &legs, b)? } else { honest_choice(w_q, block_rows, &legs, b, e)? };
    }
    build_norm_witness(w_q, block_rows, legs, e_blk, &choice, xfloor)
}

// ---------------------------------------------------------------------------
// Form-B1-K17 E4M3 cast (3.1)

/// Input of one cast: `w` (rows x k) on the per-tile grid `2^grid[row, tile]`,
/// tiles of `1 x tile` along k, and the floor group of each row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CastIn {
    pub w: Vec<i64>,
    pub rows: usize,
    pub k: usize,
    pub tile: usize,
    pub grid: Vec<i32>,
    pub group: Vec<u32>,
    pub n_groups: usize,
    pub b_bits: u32,
}

/// Committed witness of one cast: block columns per tile (`sig`, `delta_eff`,
/// `s_w`, `t_b`, `is_neg_delta`, `l0`, `l1`, `lb_en`, `abs_vb`, `inv_vb`,
/// `fs` as field elements) and element columns `code`, `oh` and the bracket
/// limbs `l_lo`, `l_top`, `h_lo`, `h_top` (`l_lo = h_lo = 0` on 1-limb sites).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CastWitness {
    pub rows: usize,
    pub k: usize,
    pub tile: usize,
    pub b_bits: u32,
    pub w: Vec<i64>,
    pub grid: Vec<i32>,
    pub group: Vec<u32>,
    pub code: Vec<u8>,
    pub oh: Vec<u8>,
    pub e_b: Vec<i32>,
    pub nz: Vec<u8>,
    pub tile_mul: Vec<i64>,
    pub row_max_oh: Vec<u8>,
    pub at_floor: Vec<u8>,
    pub at_min126: Vec<u8>,
    pub v_b: Vec<i64>,
    pub sig: Vec<u64>,
    pub delta_eff: Vec<u64>,
    pub s_w: Vec<u64>,
    pub t_b: Vec<u64>,
    pub is_neg_delta: Vec<u64>,
    pub l0: Vec<u64>,
    pub l1: Vec<u64>,
    pub lb_en: Vec<u64>,
    pub abs_vb: Vec<u64>,
    pub inv_vb: Vec<u64>,
    pub fs: Vec<u64>,
    pub l_lo: Vec<u64>,
    pub l_top: Vec<u64>,
    pub h_lo: Vec<u64>,
    pub h_top: Vec<u64>,
    pub e_floor: Vec<i32>,
    pub row_nz: Vec<u8>,
}

/// Input window of a cast site: `|w| <= 2^24` (1 limb) or `2^48 + 2^30`.
pub fn cast_window(b_bits: u32) -> u64 {
    if b_bits > 24 {
        (1 << 48) + (1 << 30)
    } else {
        1 << 24
    }
}

/// `ShiftPair[key]` of a site as `(s_w, t_b, is_neg_delta)`: active keys
/// `[0, b_bits]` (`delta_b = key - 8`), the sentinel `63`, `None` elsewhere.
/// A 1-limb table has no `is_neg_delta` column (read as 0).
pub fn shift_pair_row(key: u64, b_bits: u32) -> Option<(u64, u64, u64)> {
    if key == SHIFT_PAIR_SENTINEL {
        return Some((0, 0, 0));
    }
    if key > b_bits as u64 {
        return None;
    }
    let delta = key as i64 - 8;
    let (sw, tb) = shift_pair(delta);
    Some((1 << sw, 1 << tb, (delta < 0 && b_bits > 24) as u64))
}

/// Canonical `x < 2^48` as `(x mod 2^24, x >> 24)`; larger `x` leaves a top
/// limb at or above `2^24` (no other split fits both ranges).
fn split24(x: u64) -> (u64, u64) {
    (x & ((1 << 24) - 1), x >> 24)
}

impl CastWitness {
    /// Fill `abs_vb`, `inv_vb`, `l0, l1` and the element limbs with the only
    /// values the gates of [`check_cast`] under `k` admit (`inv_vb = 0` where
    /// no inverse exists); a value outside `[0, 2^24)` then shows that no
    /// witness exists. `lb_en` and `fs` are committed as given. On
    /// `is_neg_delta = 1` the collapsed gate frees `l_top`, so it is `w +
    /// 2^23` (wrap-kill) or 0 when `k` drops that gate.
    pub fn fill_limbs(&mut self, k: Knobs) {
        let nt = self.n_tiles();
        let two = self.b_bits > 24;
        for ti in 0..self.rows * nt {
            let (sw, tb) = (self.s_w[ti], self.t_b[ti]);
            let sgn = gl::sub(1, gl::mul(2, self.sig[ti]));
            self.abs_vb[ti] = gl::mul(sgn, fe(self.v_b[ti] as i128));
            let key = if k.inv_vb_tile_nz { self.nz[ti] } else { self.row_nz[self.group[ti / nt] as usize] };
            self.inv_vb[ti] = if key == 1 { gl::inv(self.abs_vb[ti]).unwrap_or(0) } else { 0 };
            let l = gl::sub(gl::sub(gl::mul(sw, self.abs_vb[ti]), gl::mul(224 << 10, tb)), 1);
            let l = gl::mul(self.lb_en[ti], l);
            (self.l0[ti], self.l1[ti]) = if two { split24(l) } else { (l, 0) };
            let neg = self.is_neg_delta[ti];
            let (r, t) = (ti / nt, ti % nt);
            for i in r * self.k + t * self.tile..r * self.k + (t + 1) * self.tile {
                let (lo, hi, la, ha) = e4m3_fiber(self.code[i]).unwrap_or((0, 0, 0, 0));
                let (la, ha) = if k.cast_mid_adj { (la, ha) } else { (0, 0) };
                let lo_f = gl::add(gl::mul(fe(lo as i128), tb), fe(la as i128));
                let hi_f = gl::sub(gl::mul(fe(hi as i128), tb), fe(ha as i128));
                let y = gl::mul(sw, fe(self.w[i] as i128));
                let (dl, dh) = (gl::sub(y, lo_f), gl::sub(hi_f, y));
                if two {
                    (self.l_lo[i], self.l_top[i]) = if neg == 1 {
                        (dl, if k.wrap_kill { fe(self.w[i] as i128 + (1 << 23)) } else { 0 })
                    } else {
                        split24(dl)
                    };
                    (self.h_lo[i], self.h_top[i]) = split24(dh);
                } else {
                    (self.l_lo[i], self.l_top[i], self.h_lo[i], self.h_top[i]) = (0, dl, 0, dh);
                }
            }
        }
    }

    pub fn n_tiles(&self) -> usize {
        self.k / self.tile
    }
    /// `m0(code) * tile_mul` on the grid `2^(e_floor[group] - 9)`.
    pub fn scaled(&self) -> Vec<i32> {
        let nt = self.n_tiles();
        (0..self.rows * self.k)
            .map(|i| {
                let (r, u) = (i / self.k, i % self.k);
                e4m3_m0(self.code[i]).unwrap_or(0) as i32 * self.tile_mul[r * nt + u / self.tile] as i32
            })
            .collect()
    }
    pub fn floor_rows(&self) -> Vec<i32> {
        self.group.iter().map(|&g| self.e_floor[g as usize]).collect()
    }
    pub fn row_nz_rows(&self) -> Vec<u8> {
        self.group.iter().map(|&g| self.row_nz[g as usize]).collect()
    }
}

fn shift_pair(delta: i64) -> (i64, i64) {
    ((10 - delta).clamp(0, 62), (delta - 10).clamp(0, 62))
}

/// The honest cast: A17 per tile, the group floor `e_max - 6`, codes, and the
/// bracket witnesses (`ShiftPair` with the sentinel on inactive tiles,
/// `row_max_oh`, the max one-hot, the limbs). `b_bits` is 24 or 48.
pub fn cast_e4m3(c: CastIn) -> Result<CastWitness, B3Error> {
    let CastIn { w, rows, k, tile, grid, group, n_groups, b_bits } = c;
    if tile == 0 || k % tile != 0 || w.len() != rows * k || group.len() != rows || ![24, 48].contains(&b_bits) {
        return Err(B3Error::Shape("cast"));
    }
    let nt = k / tile;
    if grid.len() != rows * nt || group.iter().any(|&g| g as usize >= n_groups) {
        return Err(B3Error::Shape("cast grid"));
    }
    if w.iter().any(|&x| x.unsigned_abs() > cast_window(b_bits)) {
        return Err(B3Error::Width { site: String::new(), bits: b_bits });
    }
    let n_t = rows * nt;
    let mut amax = vec![0u64; n_t];
    let mut arg = vec![0usize; n_t];
    for r in 0..rows {
        for t in 0..nt {
            let ti = r * nt + t;
            for u in 0..tile {
                let a = w[r * k + t * tile + u].unsigned_abs();
                if a > amax[ti] {
                    amax[ti] = a;
                    arg[ti] = u;
                }
            }
        }
    }
    let nz: Vec<u8> = amax.iter().map(|&a| (a > 0) as u8).collect();
    let e_raw: Vec<i32> =
        (0..n_t).map(|ti| if nz[ti] == 1 { e_raw_int(amax[ti] as u128, grid[ti]) } else { 0 }).collect();
    let mut e_max: Vec<Option<i32>> = vec![None; n_groups];
    for ti in 0..n_t {
        if nz[ti] == 1 {
            let g = group[ti / nt] as usize;
            e_max[g] = Some(e_max[g].map_or(e_raw[ti], |m| m.max(e_raw[ti])));
        }
    }
    let e_floor: Vec<i32> = e_max.iter().map(|m| m.map_or(0, |m| m - FLOOR_BINADES)).collect();
    let row_nz: Vec<u8> = e_max.iter().map(|m| m.is_some() as u8).collect();
    let mut wit = CastWitness {
        rows,
        k,
        tile,
        b_bits,
        code: vec![0; rows * k],
        oh: vec![0; rows * k],
        e_b: vec![0; n_t],
        nz,
        tile_mul: vec![0; n_t],
        row_max_oh: vec![0; n_t],
        at_floor: vec![0; n_t],
        at_min126: vec![0; n_t],
        v_b: vec![0; n_t],
        sig: vec![0; n_t],
        delta_eff: vec![SHIFT_PAIR_SENTINEL; n_t],
        s_w: vec![0; n_t],
        t_b: vec![0; n_t],
        is_neg_delta: vec![0; n_t],
        l0: vec![0; n_t],
        l1: vec![0; n_t],
        lb_en: vec![0; n_t],
        abs_vb: vec![0; n_t],
        inv_vb: vec![0; n_t],
        fs: vec![0; n_t],
        l_lo: vec![0; rows * k],
        l_top: vec![0; rows * k],
        h_lo: vec![0; rows * k],
        h_top: vec![0; rows * k],
        e_floor,
        row_nz,
        w,
        grid,
        group,
    };
    let mut have_max = vec![false; n_groups];
    for ti in 0..n_t {
        if wit.nz[ti] == 0 {
            continue;
        }
        let (r, t) = (ti / nt, ti % nt);
        let g = wit.group[r] as usize;
        let fl = wit.e_floor[g];
        let e = e_raw[ti].max(fl);
        wit.e_b[ti] = e;
        wit.fs[ti] = (e - fl) as u64;
        wit.tile_mul[ti] = 1i64 << (e - fl);
        wit.at_floor[ti] = (e == fl) as u8;
        wit.at_min126[ti] = (e == UE8M0_MIN) as u8;
        wit.lb_en[ti] = (e != fl && e != UE8M0_MIN) as u64;
        let delta = e as i64 - wit.grid[ti] as i64;
        let (sw, tb) = shift_pair(delta);
        wit.delta_eff[ti] = fe(delta as i128 + 8);
        wit.s_w[ti] = 1 << sw;
        wit.t_b[ti] = 1 << tb;
        wit.is_neg_delta[ti] = (delta < 0 && b_bits > 24) as u64;
        let base = r * k + t * tile;
        wit.v_b[ti] = wit.w[base + arg[ti]];
        wit.sig[ti] = (wit.v_b[ti] < 0) as u64;
        wit.oh[base + arg[ti]] = 1;
        if !have_max[g] && e == fl + FLOOR_BINADES {
            have_max[g] = true;
            wit.row_max_oh[ti] = 1;
        }
        let d = wit.grid[ti] - e + 9;
        for u in 0..tile {
            wit.code[base + u] =
                e4m3_quantize(wit.w[base + u] as i128, d).ok_or(B3Error::Internal("cast bracket"))?;
        }
    }
    wit.fill_limbs(Knobs::SPEC);
    Ok(wit)
}

/// One fixed-shift RNE (`N8` at `sh = 24`, the RMSNorm VJP `d1` and `coef2`,
/// `HN0`): `x = q 2^sh - 2^(sh-1) + q_lsb_eff + r_val` with `q_lsb_eff =
/// q_lsb (1 - is_sh0)` and `s_val = 2^sh - 2 q_lsb_eff - is_sh0 - r_val`
/// (so `sh = 0` is exact), 1-limb ranges widened by the booleans `r_one,
/// s_one` to `r_val, s_val in [0, 2^24]` (the `N8` tie).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedRne {
    pub x: i128,
    pub sh: u32,
    pub q: u64,
    pub q_lsb: u64,
    pub r_val: u64,
    pub r_one: u64,
    pub s_one: u64,
}

pub fn fixed_rne(x: i128, sh: u32) -> FixedRne {
    let q = rne_shr(x, sh);
    let ql = q & 1;
    let (half, eff, sh0) = if sh == 0 { (0, 0, 1) } else { (1i128 << (sh - 1), ql, 0) };
    let r = x - q * (1i128 << sh) + half - eff;
    let s = (1i128 << sh) - 2 * eff - sh0 - r;
    let one = |v: i128| (v == 1 << 24) as u64;
    FixedRne { x, sh, q: fe(q), q_lsb: ql as u64, r_val: fe(r), r_one: one(r), s_one: one(s) }
}

/// The symmetric quotient bound `q in [-cap, +cap]`: `q_half = (q + cap -
/// q_lsb) / 2` and `cap - q_lsb - q_half`, each in `[0, 2^bits)` (`bits =
/// 24` on 1 limb, 48 on 2); `upper = false` drops the second leaf.
fn q_bound_ok(q: u64, q_lsb: u64, cap: u64, bits: u32, upper: bool) -> bool {
    let qh = gl::mul(gl::sub(gl::add(q, cap), q_lsb), INV2);
    fin(qh, bits) && (!upper || fin(gl::sub(gl::sub(cap, q_lsb), qh), bits))
}

// ---------------------------------------------------------------------------
// Checker

/// Which constraints the checker enforces. [`Knobs::SPEC`] is v2.6; each
/// [`B3Mutant`] turns one off (or narrows the gain tie, restores the v2.3
/// residual cutoff, or restores an older gate form) to show its forgery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knobs {
    pub norm_is_sh0: bool,
    pub norm_qcap: bool,
    pub norm_shift_bind: bool,
    pub norm_far_excess: bool,
    pub tight_sig_bool: bool,
    pub edge_slack: bool,
    pub case1_res_gate: bool,
    pub res_flush_24: bool,
    pub xfl_tight_fl: bool,
    pub blk_max_attained: bool,
    /// `sum_m leg_sel = blk_nz`; `false` sums it to `a_on` (the v2.4 form).
    pub active_row_sum: bool,
    pub row_oh_active: bool,
    /// `a_on tight_row_oh is_zero_row = 0`; `false` drops the `a_on` factor.
    pub zero_row_gate_a_on: bool,
    pub n8_ones: bool,
    pub cast_mid_adj: bool,
    pub wrap_kill: bool,
    pub inactive_zero: bool,
    pub sentinel_gate: bool,
    /// The `ShiftPair` key 63 is the inactive row only (`nz = 1` refused).
    pub sentinel_active_gate: bool,
    pub row_max_attained: bool,
    pub cast_sig_bool: bool,
    pub lb_en_def: bool,
    pub inv_vb_gate: bool,
    /// `abs_vb inv_vb = nz`; `false` keys it on the row's `row_nz`.
    pub inv_vb_tile_nz: bool,
    pub fs_gate: bool,
    /// Power-table key `(fs, nz)`; `false` keys it on `e_b - e_floor` (v2.5).
    pub fs_masked_key: bool,
    pub up_lo_leaf: bool,
    /// 2-limb `coef2` leaves; `false` ranges them on 1 limb.
    pub coef2_two_limb: bool,
    pub hn0_qcap_leaf: bool,
    /// `PubST` takes the tied embedding's `w_unemb_frac - 9`; `false` builds
    /// it from the per-layer fracs alone.
    pub pub_st_emb_entry: bool,
    pub div_quot_bound: bool,
    pub div_s_range: bool,
    pub col_eg: bool,
    pub floor_mirror: bool,
    pub gain_tie_rounds: u32,
}

impl Knobs {
    pub const SPEC: Knobs = Knobs {
        norm_is_sh0: true,
        norm_qcap: true,
        norm_shift_bind: true,
        norm_far_excess: true,
        tight_sig_bool: true,
        edge_slack: true,
        case1_res_gate: true,
        res_flush_24: true,
        xfl_tight_fl: true,
        blk_max_attained: true,
        active_row_sum: true,
        row_oh_active: true,
        zero_row_gate_a_on: true,
        n8_ones: true,
        cast_mid_adj: true,
        wrap_kill: true,
        inactive_zero: true,
        sentinel_gate: true,
        sentinel_active_gate: true,
        row_max_attained: true,
        cast_sig_bool: true,
        lb_en_def: true,
        inv_vb_gate: true,
        inv_vb_tile_nz: true,
        fs_gate: true,
        fs_masked_key: true,
        up_lo_leaf: true,
        coef2_two_limb: true,
        hn0_qcap_leaf: true,
        pub_st_emb_entry: true,
        div_quot_bound: true,
        div_s_range: true,
        col_eg: true,
        floor_mirror: true,
        gain_tie_rounds: GAIN_TIE_ROUNDS,
    };

    /// The `NormShift` table parameters of a leg: a residual leg flushes from
    /// `sh = 24`, or from 25 under the v2.3 cutoff.
    pub fn table_params(&self, p: LegParams) -> LegParams {
        if p.residual {
            LegParams { flush_at: if self.res_flush_24 { 24 } else { 25 }, ..p }
        } else {
            p
        }
    }
}

/// Planted checker mutants, one per constraint the forgery suite targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B3Mutant {
    DropIsSh0,
    DropQcap,
    DropNormShiftBind,
    DropFarExcess,
    DropTightSigBool,
    DropEdgeSlack,
    UngatedCase1Residual,
    ResCutoff25,
    DropXflTightFl,
    DropBlkMaxAttained,
    NoROne,
    DropMidpointAdj,
    DropWrapKill,
    DropInactiveZero,
    DropSentinelGate,
    ActiveSentinelRow,
    DropRowMaxAttained,
    DropQuotientBound,
    DropDivSRange,
    DropColEgTie,
    DropOtailFloorTie,
    GainTie12Round,
    RowOhSumToAOn,
    DropRowOhActive,
    UngatedRowOhZeroRow,
    DropCastSigBool,
    DropLbEnDef,
    DropInvVbGate,
    InvVbOnRowNz,
    DropFsGate,
    PowKeyUnmasked,
    DropUpLoLeaf,
    Coef2OneLimb,
    DropHn0QcapLeaf,
    PubStNoEmbEntry,
}

impl B3Mutant {
    pub const ALL: [B3Mutant; 35] = [
        B3Mutant::DropIsSh0,
        B3Mutant::DropQcap,
        B3Mutant::DropNormShiftBind,
        B3Mutant::DropFarExcess,
        B3Mutant::DropTightSigBool,
        B3Mutant::DropEdgeSlack,
        B3Mutant::UngatedCase1Residual,
        B3Mutant::ResCutoff25,
        B3Mutant::DropXflTightFl,
        B3Mutant::DropBlkMaxAttained,
        B3Mutant::NoROne,
        B3Mutant::DropMidpointAdj,
        B3Mutant::DropWrapKill,
        B3Mutant::DropInactiveZero,
        B3Mutant::DropSentinelGate,
        B3Mutant::ActiveSentinelRow,
        B3Mutant::DropRowMaxAttained,
        B3Mutant::DropQuotientBound,
        B3Mutant::DropDivSRange,
        B3Mutant::DropColEgTie,
        B3Mutant::DropOtailFloorTie,
        B3Mutant::GainTie12Round,
        B3Mutant::RowOhSumToAOn,
        B3Mutant::DropRowOhActive,
        B3Mutant::UngatedRowOhZeroRow,
        B3Mutant::DropCastSigBool,
        B3Mutant::DropLbEnDef,
        B3Mutant::DropInvVbGate,
        B3Mutant::InvVbOnRowNz,
        B3Mutant::DropFsGate,
        B3Mutant::PowKeyUnmasked,
        B3Mutant::DropUpLoLeaf,
        B3Mutant::Coef2OneLimb,
        B3Mutant::DropHn0QcapLeaf,
        B3Mutant::PubStNoEmbEntry,
    ];

    pub fn knobs(self) -> Knobs {
        let mut k = Knobs::SPEC;
        match self {
            B3Mutant::DropIsSh0 => k.norm_is_sh0 = false,
            B3Mutant::DropQcap => k.norm_qcap = false,
            B3Mutant::DropNormShiftBind => k.norm_shift_bind = false,
            B3Mutant::DropFarExcess => k.norm_far_excess = false,
            B3Mutant::DropTightSigBool => k.tight_sig_bool = false,
            B3Mutant::DropEdgeSlack => k.edge_slack = false,
            B3Mutant::UngatedCase1Residual => k.case1_res_gate = false,
            B3Mutant::ResCutoff25 => k.res_flush_24 = false,
            B3Mutant::DropXflTightFl => k.xfl_tight_fl = false,
            B3Mutant::DropBlkMaxAttained => k.blk_max_attained = false,
            B3Mutant::NoROne => k.n8_ones = false,
            B3Mutant::DropMidpointAdj => k.cast_mid_adj = false,
            B3Mutant::DropWrapKill => k.wrap_kill = false,
            B3Mutant::DropInactiveZero => k.inactive_zero = false,
            B3Mutant::DropSentinelGate => k.sentinel_gate = false,
            B3Mutant::ActiveSentinelRow => k.sentinel_active_gate = false,
            B3Mutant::DropRowMaxAttained => k.row_max_attained = false,
            B3Mutant::DropQuotientBound => k.div_quot_bound = false,
            B3Mutant::DropDivSRange => k.div_s_range = false,
            B3Mutant::DropColEgTie => k.col_eg = false,
            B3Mutant::DropOtailFloorTie => k.floor_mirror = false,
            B3Mutant::GainTie12Round => k.gain_tie_rounds = 12,
            B3Mutant::RowOhSumToAOn => k.active_row_sum = false,
            B3Mutant::DropRowOhActive => k.row_oh_active = false,
            B3Mutant::UngatedRowOhZeroRow => k.zero_row_gate_a_on = false,
            B3Mutant::DropCastSigBool => k.cast_sig_bool = false,
            B3Mutant::DropLbEnDef => k.lb_en_def = false,
            B3Mutant::DropInvVbGate => k.inv_vb_gate = false,
            B3Mutant::InvVbOnRowNz => k.inv_vb_tile_nz = false,
            B3Mutant::DropFsGate => k.fs_gate = false,
            B3Mutant::PowKeyUnmasked => k.fs_masked_key = false,
            B3Mutant::DropUpLoLeaf => k.up_lo_leaf = false,
            B3Mutant::Coef2OneLimb => k.coef2_two_limb = false,
            B3Mutant::DropHn0QcapLeaf => k.hn0_qcap_leaf = false,
            B3Mutant::PubStNoEmbEntry => k.pub_st_emb_entry = false,
        }
        k
    }
}

fn norm_shapes_ok(g: &NormGroup) -> bool {
    let Some(l0) = g.legs.first() else { return false };
    let (rows, cols) = (l0.input.rows, l0.input.cols);
    if g.block_rows == 0 || rows % g.block_rows != 0 || !(2..=23).contains(&g.w_q) {
        return false;
    }
    let nb = rows / g.block_rows;
    if g.e_blk.len() != nb || g.blk_nz.len() != nb || g.tight.len() != nb {
        return false;
    }
    let legs_ok = g.legs.iter().all(|l| {
        let i = &l.input;
        let rc = rows * cols;
        i.rows == rows
            && i.cols == cols
            && i.n.len() == rc
            && i.e_in.len() == rows
            && i.row_nz_in.len() == rows
            && l.q.len() == rc
            && l.q_lsb.len() == rc
            && l.r_val.len() == rc
            && l.sh_cap.len() == rows
            && l.is_far.len() == rows
            && l.far_excess.len() == rows
            && l.shift.len() == rows
            && l.tight_row_oh.len() == rows
            && (!i.params.residual
                || (0..nb).all(|b| {
                    let rb = &i.e_in[b * g.block_rows..(b + 1) * g.block_rows];
                    rb.iter().all(|&e| e == rb[0])
                }))
    });
    let xf_ok = match &g.xfloor {
        Some(x) => [x.blk_max_oh.len(), x.xfl_tight.len(), x.fl.len()].iter().all(|&n| n == nb),
        None => true,
    };
    legs_ok && xf_ok && g.tight.iter().all(|t| t.leg_sel.len() == g.legs.len() && t.col_oh.len() == cols)
}

/// The Option (b) gates of 2.3 item 5 on a site record; returns `a_on`.
fn check_xfloor(g: &NormGroup, x: &XFloor, k: Knobs) -> Result<Vec<u64>, B3Refusal> {
    use B3Refusal as R;
    let not_any = gl::sub(1, x.any_nz);
    if !fbool(x.any_nz) || gl::mul(not_any, fe(x.e_blk_max as i128)) != 0 || fsum(&x.blk_max_oh) != x.any_nz {
        return Err(R::BlockMaxAttained);
    }
    let mut a_on = Vec::with_capacity(g.blk_nz.len());
    for (b, &bn) in g.blk_nz.iter().enumerate() {
        let (oh, xt, fl) = (x.blk_max_oh[b], x.xfl_tight[b], x.fl[b]);
        if !fbool(oh) || gl::mul(not_any, bn) != 0 || gl::mul(oh, gl::sub(1, bn)) != 0 {
            return Err(R::BlockMaxAttained);
        }
        if !fbool(xt) || gl::mul(xt, gl::sub(1, bn)) != 0 {
            return Err(R::BlockXFloor);
        }
        let want = gl::mul(bn, fe(g.e_blk[b] as i128 - x.e_blk_max as i128 + FLOOR_BINADES as i128));
        if fl != want || !fin(fl, 24) || !fin(gl::sub(FLOOR_BINADES as u64, fl), 24) {
            return Err(R::BlockXFloor);
        }
        if k.blk_max_attained && gl::mul(oh, gl::sub(fl, FLOOR_BINADES as u64)) != 0 {
            return Err(R::BlockMaxAttained);
        }
        if (k.xfl_tight_fl && gl::mul(xt, fl) != 0) || gl::mul(xt, oh) != 0 {
            return Err(R::BlockXFloor);
        }
        a_on.push(gl::sub(bn, xt));
    }
    Ok(a_on)
}

/// Every normalizer constraint of 2.3 over GF(p): block flags, the Option (b)
/// record, row metadata (`NormShift`, `is_far`, `far_excess`), the element
/// remainder with the shift-0 and `Qcap` rules, the active-row witness of
/// every active block, and the Option (a) tightness per block under `a_on =
/// blk_nz - xfl_tight` and `c2_en = a_on (1 - tight_is_sh0)`.
pub fn check_norm_group(g: &NormGroup, k: Knobs) -> Result<(), B3Refusal> {
    use B3Refusal as R;
    if !norm_shapes_ok(g) {
        return Err(R::Shape);
    }
    let (rows, cols) = (g.legs[0].input.rows, g.legs[0].input.cols);
    let nb = rows / g.block_rows;
    let edge_bits = g.legs.iter().map(|l| l.input.params.edge_bits()).max().unwrap_or(48);
    for b in 0..nb {
        let bn = g.blk_nz[b];
        if !fbool(bn) || gl::mul(gl::sub(1, bn), fe(g.e_blk[b] as i128)) != 0 {
            return Err(R::NormBlockFlags);
        }
    }
    let a_on = match &g.xfloor {
        Some(x) => check_xfloor(g, x, k)?,
        None => g.blk_nz.clone(),
    };
    for leg in &g.legs {
        let li = &leg.input;
        let rem_bits = li.params.rem_bits();
        for s in 0..rows {
            let b = s / g.block_rows;
            let rnz = li.row_nz_in[s] as u64;
            if rnz > 1 || gl::mul(gl::sub(1, g.blk_nz[b]), rnz) != 0 {
                return Err(R::NormBlockFlags);
            }
            let (far, cap) = (leg.is_far[s], leg.sh_cap[s]);
            if !fbool(far) || gl::mul(far, gl::sub(1, rnz)) != 0 {
                return Err(R::NormFarFlag);
            }
            let c63 = gl::sub(cap, 63);
            if gl::mul(gl::sub(1, rnz), c63) != 0 || gl::mul(far, c63) != 0 {
                return Err(R::NormShiftBind);
            }
            let sh_true = fe(g.e_blk[b] as i128 - li.e_in[s] as i128);
            if gl::mul(gl::mul(rnz, gl::sub(1, far)), gl::sub(cap, sh_true)) != 0 {
                return Err(R::NormShiftBind);
            }
            if leg.far_excess[s] != gl::mul(far, gl::sub(sh_true, 64)) {
                return Err(R::NormFarRange);
            }
            if k.norm_far_excess && !fin(gl::mul(1 << 14, leg.far_excess[s]), 24) {
                return Err(R::NormFarRange);
            }
            let table = norm_shift(k.table_params(li.params), g.w_q, cap).ok_or(R::NormShiftLookup)?;
            let t = leg.shift[s];
            if k.norm_shift_bind && t != table {
                return Err(R::NormShiftLookup);
            }
            let z = t.is_zero_row;
            for j in 0..cols {
                let i = s * cols + j;
                let n = fe(li.n[i]);
                if gl::mul(gl::sub(1, rnz), n) != 0 {
                    return Err(R::NormInactiveNonzero);
                }
                let (q, ql, r) = (leg.q[i], leg.q_lsb[i], leg.r_val[i]);
                if !fbool(ql) {
                    return Err(R::NormLsbBool);
                }
                if gl::mul(z, q) != 0 || gl::mul(z, ql) != 0 || gl::mul(z, r) != 0 {
                    return Err(R::NormZeroRow);
                }
                let eff = gl::mul(ql, gl::sub(1, t.is_sh0));
                if k.norm_qcap {
                    let qh = gl::mul(gl::sub(gl::add(q, t.qcap), ql), INV2);
                    if !fin(qh, 24) || !fin(gl::sub(gl::sub(t.qcap, ql), qh), 24) {
                        return Err(R::NormQcapRange);
                    }
                }
                let lhs = gl::add(gl::sub(gl::mul(gl::sub(1, z), n), gl::mul(q, t.s)), t.s_half);
                if gl::sub(lhs, gl::add(eff, r)) != 0 {
                    return Err(R::NormRemEq);
                }
                if !fin(r, rem_bits) {
                    return Err(R::NormRemRange);
                }
                let sh0 = if k.norm_is_sh0 { t.is_sh0 } else { 0 };
                let sv = gl::sub(gl::sub(gl::sub(t.s, gl::mul(2, eff)), sh0), r);
                if gl::mul(z, sv) != 0 {
                    return Err(R::NormZeroRow);
                }
                if !fin(sv, rem_bits) {
                    return Err(if t.is_sh0 == 1 { R::NormShift0Uniq } else { R::NormRemRange });
                }
            }
        }
    }
    let half = 1u64 << (g.w_q - 1);
    for b in 0..nb {
        let t = &g.tight[b];
        let (bn, a) = (g.blk_nz[b], a_on[b]);
        let rb = b * g.block_rows..(b + 1) * g.block_rows;
        if !fbool(t.is_sh0) || !fbool(t.is_edge_q) {
            return Err(R::TightBool);
        }
        if k.tight_sig_bool && !fbool(t.sig) {
            return Err(R::TightSigBool);
        }
        if t.leg_sel.iter().chain(&t.col_oh).any(|&x| !fbool(x))
            || g.legs.iter().any(|l| l.tight_row_oh[rb.clone()].iter().any(|&x| !fbool(x)))
        {
            return Err(R::TightBool);
        }
        if t.c2_en != gl::mul(a, gl::sub(1, t.is_sh0)) || fsum(&t.col_oh) != t.c2_en {
            return Err(R::TightOneHot);
        }
        if fsum(&t.leg_sel) != if k.active_row_sum { bn } else { a } {
            return Err(R::BlockActiveRow);
        }
        let zgate = if k.zero_row_gate_a_on { a } else { 1 };
        for (m, leg) in g.legs.iter().enumerate() {
            if fsum(&leg.tight_row_oh[rb.clone()]) != t.leg_sel[m] {
                return Err(R::TightOneHot);
            }
            for s in rb.clone() {
                let oh = leg.tight_row_oh[s];
                if k.row_oh_active && gl::mul(oh, gl::sub(1, leg.input.row_nz_in[s] as u64)) != 0 {
                    return Err(R::BlockActiveRow);
                }
                if gl::mul(gl::mul(zgate, oh), leg.shift[s].is_zero_row) != 0 {
                    return Err(R::TightOneHot);
                }
            }
        }
        if g.xfloor.as_ref().is_some_and(|x| gl::mul(x.xfl_tight[b], t.is_sh0) != 0) {
            return Err(R::BlockXFloor);
        }
        let (mut eq, mut er, mut es, mut eh) = (0u64, 0u64, 0u64, 0u64);
        for leg in &g.legs {
            for s in rb.clone() {
                let oh = leg.tight_row_oh[s];
                if oh == 0 {
                    continue;
                }
                es = gl::add(es, gl::mul(oh, leg.shift[s].s));
                eh = gl::add(eh, gl::mul(oh, leg.shift[s].s_half));
                for j in 0..cols {
                    let w = gl::mul(oh, t.col_oh[j]);
                    if w != 0 {
                        eq = gl::add(eq, gl::mul(w, leg.q[s * cols + j]));
                        er = gl::add(er, gl::mul(w, leg.r_val[s * cols + j]));
                    }
                }
            }
        }
        if (eq, er, es, eh) != (t.q, t.r_val, t.s, t.s_half) {
            return Err(R::TightExtract);
        }
        let sgn = gl::sub(1, gl::mul(2, t.sig));
        if t.abs_q != gl::mul(sgn, t.q) || t.rem_signed != gl::mul(sgn, gl::sub(t.r_val, t.s_half)) {
            return Err(R::TightExtract);
        }
        let res_sel =
            fsum(&g.legs.iter().zip(&t.leg_sel).filter(|(l, _)| l.input.params.residual).map(|(_, &x)| x).collect::<Vec<_>>());
        let gate = if k.case1_res_gate { gl::sub(1, res_sel) } else { 1 };
        for (m, leg) in g.legs.iter().enumerate() {
            let residual = leg.input.params.residual;
            if !residual || !k.case1_res_gate {
                for s in rb.clone() {
                    let v = gl::mul(gl::mul(t.is_sh0, gate), gl::mul(leg.tight_row_oh[s], gl::sub(1, leg.shift[s].is_sh0)));
                    if v != 0 {
                        return Err(R::TightCase1);
                    }
                }
            } else {
                let d = fe(g.e_blk[b] as i128 - leg.input.e_in[rb.start] as i128 - 1);
                if gl::mul(gl::mul(t.is_sh0, t.leg_sel[m]), d) != 0 {
                    return Err(R::TightCase1);
                }
            }
        }
        let gate2 = t.c2_en;
        let slack = gl::mul(gl::mul(gate2, gl::sub(1, t.is_edge_q)), gl::sub(t.abs_q, half + 1));
        if t.slack != slack || !fin(t.slack, 24) {
            return Err(R::TightSlack);
        }
        if gl::mul(gl::mul(gate2, t.is_edge_q), gl::sub(t.abs_q, half)) != 0 {
            return Err(R::BlockTightEdge);
        }
        let es2 = gl::mul(gl::mul(gate2, t.is_edge_q), gl::sub(gl::sub(gl::mul(4, t.rem_signed), t.s), 1));
        if t.edge_slack != es2 || (k.edge_slack && !fin(t.edge_slack, edge_bits)) {
            return Err(R::BlockTightEdge);
        }
    }
    Ok(())
}

/// Every cast constraint of 3.1 over GF(p): codes, the input window, the
/// explicit booleans, the inactive tile (sentinel key, `(1 - nz) w_int = 0`,
/// `(1 - nz) (v_b, e_b, tile_mul, inv_vb, code, oh) = 0`), the `ShiftPair`
/// key gate and lookup, the code bracket (collapsed 2-limb gate, wrap-kill,
/// midpoint adjustments), the `lb_en` and `abs_vb` definitions, the tile
/// witness `abs_vb inv_vb = nz`, the `fs` key of the power table, the A17
/// range and floor, the max one-hot, the lower bracket on `lb_en`, and the
/// group's `row_max_oh` with `row_max_oh (fs - 6) = 0`.
pub fn check_cast(c: &CastWitness, k: Knobs) -> Result<(), B3Refusal> {
    use B3Refusal as R;
    if c.tile == 0 || c.k % c.tile != 0 {
        return Err(R::Shape);
    }
    let nt = c.n_tiles();
    let (n_t, ng) = (c.rows * nt, c.e_floor.len());
    let n_e = c.rows * c.k;
    let lens_ok = c.w.len() == n_e
        && [c.code.len(), c.oh.len(), c.l_lo.len(), c.l_top.len(), c.h_lo.len(), c.h_top.len()].iter().all(|&x| x == n_e)
        && c.grid.len() == n_t
        && c.group.len() == c.rows
        && [c.e_b.len(), c.nz.len(), c.tile_mul.len(), c.row_max_oh.len(), c.at_floor.len(), c.at_min126.len()]
            .iter()
            .chain(&[c.v_b.len(), c.sig.len(), c.delta_eff.len(), c.s_w.len(), c.t_b.len(), c.is_neg_delta.len()])
            .chain(&[c.l0.len(), c.l1.len(), c.lb_en.len(), c.abs_vb.len(), c.inv_vb.len(), c.fs.len()])
            .all(|&x| x == n_t)
        && c.row_nz.len() == ng
        && c.group.iter().all(|&g| (g as usize) < ng)
        && [24, 48].contains(&c.b_bits);
    if !lens_ok {
        return Err(R::Shape);
    }
    if c.code.iter().any(|&x| e4m3_m0(x).is_none()) {
        return Err(R::CastCode);
    }
    if c.w.iter().any(|&x| x.unsigned_abs() > cast_window(c.b_bits)) {
        return Err(R::CastWidth);
    }
    let two = c.b_bits > 24;
    if c.row_nz.iter().any(|&x| !fbool(x as u64)) {
        return Err(R::CastBool);
    }
    let mut sum_rm = vec![0u64; ng];
    for ti in 0..n_t {
        let (r, t) = (ti / nt, ti % nt);
        let g = c.group[r] as usize;
        let span = r * c.k + t * c.tile..r * c.k + (t + 1) * c.tile;
        let (nz_f, rm) = (c.nz[ti] as u64, c.row_max_oh[ti] as u64);
        let (af, a126) = (c.at_floor[ti] as u64, c.at_min126[ti] as u64);
        if [nz_f, rm, af, a126, c.is_neg_delta[ti]].iter().any(|&x| !fbool(x))
            || (k.cast_sig_bool && !fbool(c.sig[ti]))
            || span.clone().any(|i| !fbool(c.oh[i] as u64))
        {
            return Err(R::CastBool);
        }
        if gl::mul(rm, gl::sub(1, nz_f)) != 0 {
            return Err(R::RowMaxBool);
        }
        sum_rm[g] = gl::add(sum_rm[g], rm);
        let rnz = c.row_nz[g] as u64;
        if gl::mul(gl::sub(1, rnz), nz_f) != 0 {
            return Err(R::RowNzFloor);
        }
        let off = gl::sub(1, nz_f);
        if k.inactive_zero && span.clone().any(|i| gl::mul(off, fe(c.w[i] as i128)) != 0) {
            return Err(R::InactiveTileZero);
        }
        if k.sentinel_gate && gl::mul(off, gl::sub(c.delta_eff[ti], SHIFT_PAIR_SENTINEL)) != 0 {
            return Err(R::ShiftPairSentinel);
        }
        let key = fe(c.e_b[ti] as i128 - c.grid[ti] as i128 + 8);
        if gl::mul(nz_f, gl::sub(c.delta_eff[ti], key)) != 0 {
            return Err(R::ShiftPairLookup);
        }
        if k.sentinel_active_gate && nz_f == 1 && c.delta_eff[ti] == SHIFT_PAIR_SENTINEL {
            return Err(R::ShiftPairLookup);
        }
        let (sw, tb, neg) = shift_pair_row(c.delta_eff[ti], c.b_bits).ok_or(R::ShiftPairLookup)?;
        if (c.s_w[ti], c.t_b[ti], c.is_neg_delta[ti]) != (sw, tb, neg) {
            return Err(R::ShiftPairLookup);
        }
        for i in span.clone() {
            let (lo, hi, la, ha) = e4m3_fiber(c.code[i]).ok_or(R::CastCode)?;
            let (la, ha) = if k.cast_mid_adj { (la, ha) } else { (0, 0) };
            let lo_f = gl::add(gl::mul(fe(lo as i128), tb), fe(la as i128));
            let hi_f = gl::sub(gl::mul(fe(hi as i128), tb), fe(ha as i128));
            let wf = fe(c.w[i] as i128);
            let y = gl::mul(sw, wf);
            let (ll, lt, hl, ht) = (c.l_lo[i], c.l_top[i], c.h_lo[i], c.h_top[i]);
            let (low, high) = if two {
                let top = gl::mul(1 << 24, gl::mul(gl::sub(1, neg), lt));
                (gl::add(gl::add(ll, top), lo_f), gl::add(gl::add(hl, gl::mul(1 << 24, ht)), y))
            } else {
                (gl::add(lt, lo_f), gl::add(ht, y))
            };
            if gl::sub(low, y) != 0 || gl::sub(high, hi_f) != 0 || (!two && (ll != 0 || hl != 0)) {
                return Err(R::CastFinal);
            }
            if two && k.wrap_kill && gl::mul(neg, gl::sub(gl::sub(lt, wf), 1 << 23)) != 0 {
                return Err(R::NegDeltaRange);
            }
            if two && neg == 1 && !fin(lt, 24) {
                return Err(R::NegDeltaRange);
            }
            if [ll, lt, hl, ht].iter().any(|&x| !fin(x, 24)) {
                return Err(R::CastFinal);
            }
        }
        if !fin(c.l0[ti], 24) || !fin(c.l1[ti], 24) || (!two && c.l1[ti] != 0) {
            return Err(R::A17LowerBracket);
        }
        let lb = gl::mul(gl::mul(gl::sub(1, af), gl::sub(1, a126)), nz_f);
        let sgn = gl::sub(1, gl::mul(2, c.sig[ti]));
        if (k.lb_en_def && c.lb_en[ti] != lb) || c.abs_vb[ti] != gl::mul(sgn, fe(c.v_b[ti] as i128)) {
            return Err(R::CastLowerBracket);
        }
        let inv_key = if k.inv_vb_tile_nz { nz_f } else { rnz };
        if (k.inv_vb_gate && gl::mul(c.abs_vb[ti], c.inv_vb[ti]) != inv_key) || gl::mul(off, c.inv_vb[ti]) != 0 {
            return Err(R::CastActiveNonZero);
        }
        let e = c.e_b[ti];
        let slack = fe(e as i128 - c.e_floor[g] as i128);
        if k.fs_gate && c.fs[ti] != gl::mul(nz_f, slack) {
            return Err(R::CastFloorSlack);
        }
        let pow_key = if k.fs_masked_key { c.fs[ti] } else { slack };
        if !pow_row_ok(pow_key, nz_f, c.tile_mul[ti]) {
            return Err(R::TileMulLookup);
        }
        if gl::mul(af, c.fs[ti]) != 0 {
            return Err(R::A17ClampFloor);
        }
        let e126 = fe(e as i128 - UE8M0_MIN as i128);
        if gl::mul(a126, e126) != 0 || !fin(e126, 24) || !fin(fe(UE8M0_MAX as i128 - e as i128), 24) {
            return Err(R::A17Ue8m0Range);
        }
        if nz_f == 0 {
            let dirty = e != 0
                || c.tile_mul[ti] != 0
                || c.v_b[ti] != 0
                || span.clone().any(|i| c.oh[i] != 0 || c.code[i] != 0);
            if dirty {
                return Err(R::CastInactive);
            }
        }
        let ohs = span.clone().fold(0u64, |a, i| gl::add(a, c.oh[i] as u64));
        let sel: i64 = span.clone().map(|i| c.oh[i] as i64 * c.w[i]).sum();
        if ohs != nz_f || sel != c.v_b[ti] {
            return Err(R::CastMaxSelect);
        }
        let lhs = gl::sub(gl::sub(gl::mul(sw, c.abs_vb[ti]), gl::mul(224 << 10, tb)), 1);
        let rhs = gl::add(c.l0[ti], gl::mul(1 << 24, c.l1[ti]));
        if gl::mul(c.lb_en[ti], gl::sub(lhs, rhs)) != 0 {
            return Err(R::A17LowerBracket);
        }
    }
    for g in 0..ng {
        if c.row_nz[g] == 0 && c.e_floor[g] != 0 {
            return Err(R::RowNzFloor);
        }
        if sum_rm[g] != c.row_nz[g] as u64 {
            return Err(R::RowMaxSum);
        }
    }
    if k.row_max_attained {
        for ti in 0..n_t {
            if gl::mul(c.row_max_oh[ti] as u64, gl::sub(c.fs[ti], FLOOR_BINADES as u64)) != 0 {
                return Err(R::RowMaxAttained);
            }
        }
    }
    Ok(())
}

/// The 8-row power table `{(f, 1, 2^f) : f in [0, 6]} + {(0, 0, 0)}` on the
/// key `(fs, nz, tile_mul)`.
fn pow_row_ok(fs: u64, nz: u64, tile_mul: i64) -> bool {
    match nz {
        1 => fs <= FLOOR_BINADES as u64 && tile_mul == 1i64 << fs,
        0 => fs == 0 && tile_mul == 0,
        _ => false,
    }
}

/// The division constraints of 4.2. `top_bits` is `d_top` (5 for the head,
/// 9 for attention); a private denominator proves `D != 0` with `D^-1`.
pub fn check_div(w: &DivWitness, private_denom: bool, top_bits: u32, k: Knobs) -> Result<(), B3Refusal> {
    use B3Refusal as R;
    let d = w.d % gl::P;
    if private_denom {
        if gl::mul(d, w.d_inv) != 1 {
            return Err(R::DenomNonZero);
        }
    } else if w.d == 0 || w.d > 1 << 32 {
        return Err(R::DenomNonZero);
    }
    if !fbool(w.p_one) || (k.div_quot_bound && !fin(gl::sub(w.p, w.p_one), P_FRAC)) {
        return Err(R::QuotientRangeLogUp);
    }
    let r = gl::sub(gl::add(gl::mul(1 << 25, w.e % gl::P), d), gl::mul(gl::mul(2, w.p), d));
    if r != w.r_val || !fin(w.r_val, 24 + top_bits) {
        return Err(R::NonNegDivFinal);
    }
    let s = gl::sub(gl::sub(gl::mul(2, d), 1), w.r_val);
    if k.div_s_range && !fin(s, 24 + top_bits) {
        return Err(R::NonNegDivFinal);
    }
    Ok(())
}

/// A fixed-shift RNE: the remainder equation, `r_val - r_one` and `s_val -
/// s_one` in `[0, 2^24)`, and for `N8` and Step A the symmetric `[-qcap,
/// +qcap]` bound on 1-limb leaves.
pub fn check_fixed_rne(w: &FixedRne, qcap: Option<u64>, k: Knobs) -> Result<(), B3Refusal> {
    if w.sh > 24 || !fbool(w.q_lsb) || !fbool(w.r_one) || !fbool(w.s_one) {
        return Err(B3Refusal::FixedRne);
    }
    let (s, is_sh0) = (1u64 << w.sh, (w.sh == 0) as u64);
    let eff = gl::mul(w.q_lsb, gl::sub(1, is_sh0));
    let rhs = gl::add(gl::sub(gl::add(gl::mul(w.q, s), eff), s / 2), w.r_val);
    let sv = gl::sub(gl::sub(gl::sub(s, gl::mul(2, eff)), is_sh0), w.r_val);
    let (ro, so) = if k.n8_ones { (w.r_one, w.s_one) } else { (0, 0) };
    if fe(w.x) != rhs || !fin(gl::sub(w.r_val, ro), 24) || !fin(gl::sub(sv, so), 24) {
        return Err(B3Refusal::FixedRne);
    }
    match qcap {
        Some(cap) if !q_bound_ok(w.q, w.q_lsb, cap, 24, true) => Err(B3Refusal::NormQcapRange),
        _ => Ok(()),
    }
}

/// Step B of the RMSNorm VJP: `coef2 = RNE(u d1 / 2^op_frac)` within
/// `Qcap_c = 2^(48 - op_frac)` on 2-limb leaves (`CoefQcapRange`).
pub fn check_coef2(w: &FixedRne, op_frac: i32, k: Knobs) -> Result<(), B3Refusal> {
    if !(OP_FRAC_MIN..=OP_FRAC_MAX).contains(&op_frac) || w.sh != op_frac as u32 {
        return Err(B3Refusal::NormVjpFrac);
    }
    check_fixed_rne(w, None, k)?;
    let bits = if k.coef2_two_limb { 48 } else { 24 };
    if !q_bound_ok(w.q, w.q_lsb, 1 << (48 - op_frac), bits, true) {
        return Err(B3Refusal::CoefQcapRange);
    }
    Ok(())
}

/// `HN0`: `sh0 = max(F - 12, 0)`, `op_frac_f = min(F, 12)` and
/// `Qcap0 = 2^(op_frac_f + 5)`; a statement with `F` outside `[5, 35]` is
/// refused.
pub fn hn0_params(f: i32) -> Result<(u32, i32, u64), B3Refusal> {
    if !(HEAD_F_MIN..=HEAD_F_MAX).contains(&f) {
        return Err(B3Refusal::HeadOpFrac);
    }
    let op_frac_f = f.min(12);
    Ok(((f - 12).max(0) as u32, op_frac_f, 1 << (op_frac_f + 5)))
}

/// One `HN0` entry: `x_op_final = RNE(normed_final / 2^sh0)` (shift-0 exact,
/// 1-limb remainder) within `[-Qcap0, +Qcap0]` on 1-limb leaves.
pub fn check_hn0(w: &FixedRne, f: i32, k: Knobs) -> Result<(), B3Refusal> {
    let (sh0, _, cap) = hn0_params(f)?;
    if w.sh != sh0 {
        return Err(B3Refusal::HeadOpFrac);
    }
    check_fixed_rne(w, None, k).map_err(|_| B3Refusal::HeadOpRange)?;
    if !q_bound_ok(w.q, w.q_lsb, cap, 24, k.hn0_qcap_leaf) {
        return Err(B3Refusal::HeadOpRange);
    }
    Ok(())
}

/// The honest `u_lo` of one `N1b` input: `(up_int + 2^39) mod 2^24`.
pub fn up_lo(up: i64) -> u64 {
    (up as i128 + (1i128 << UP_BITS)).rem_euclid(1 << 24) as u64
}

/// The `N1b` range of `up`: `u_lo in [0, 2^24)` and `u_hi =
/// 2^-24 (up_int + 2^39 - u_lo) in [0, 2^16)`, so `-2^39 <= up_int < 2^39`
/// with zero slop and `gh_norm * up_int` cannot wrap.
pub fn check_up_range(up: &[i64], u_lo: &[u64], k: Knobs) -> Result<(), B3Refusal> {
    if up.len() != u_lo.len() {
        return Err(B3Refusal::Shape);
    }
    let inv24 = gl::inv(1 << 24).expect("2^24 is a unit");
    for (&x, &lo) in up.iter().zip(u_lo) {
        let u_hi = gl::mul(gl::sub(gl::add(fe(x as i128), 1 << UP_BITS), lo), inv24);
        if !fin(lo, 24) || (k.up_lo_leaf && !fin(u_hi, 16)) {
            return Err(B3Refusal::UpRange);
        }
    }
    Ok(())
}

/// One weight matrix's `s_T` as the backward reads it: every active tile at
/// `e_W = -s_T` with `tile_mul = 1` (`SingleScalePerTensor`).
pub fn tensor_st(v: &WeightView) -> Result<i32, B3Refusal> {
    let one = v.nz.iter().zip(&v.e_w).zip(&v.tile_mul).all(|((&z, &e), &m)| z == 0 || (e == v.w_floor && m == 1));
    if one {
        Ok(-v.w_floor)
    } else {
        Err(B3Refusal::SingleScalePerTensor)
    }
}

/// `PubST` (6.3): `frac(W) - 9` per weight matrix, layer-major (`wq, wk, wv,
/// wo, w_gate, w_up, w_down`), then the tied embedding at the unembedding's
/// `w_unemb_frac - 9` (it has no `LayerLeafFracs` entry).
pub fn pub_st(layer_fracs: &[[i32; 7]], w_unemb_frac: i32, k: Knobs) -> Result<Vec<i32>, B3Refusal> {
    let mut out: Vec<i32> = layer_fracs.iter().flat_map(|f| f.iter().map(|&x| x - 9)).collect();
    if !k.pub_st_emb_entry {
        return Err(B3Refusal::StLeafTie);
    }
    out.push(w_unemb_frac - 9);
    Ok(out)
}

/// `T_ST = PubST`: the scales the backward read equal the statement's.
pub fn check_st_leaf(st: &[i32], pub_st: &[i32]) -> Result<(), B3Refusal> {
    if st == pub_st {
        Ok(())
    } else {
        Err(B3Refusal::StLeafTie)
    }
}

fn rand_fe(rng: &mut SplitMix, n: usize) -> Vec<u64> {
    (0..n).map(|_| rng.below(gl::P)).collect()
}

/// Freivalds check of `N = A B^T` over GF(p) (`A` is m x k, `B` is n x k).
pub fn check_scaled_gemm(a: &[i32], b: &[i32], c: &[i64], m: usize, n: usize, k: usize, seed: u64) -> Result<(), B3Refusal> {
    if a.len() != m * k || b.len() != n * k || c.len() != m * n {
        return Err(B3Refusal::Shape);
    }
    let mut rng = SplitMix(seed);
    let (r, t) = (rand_fe(&mut rng, m), rand_fe(&mut rng, n));
    let fold = |mat: &[i32], w: &[u64]| {
        let mut acc = vec![0u64; k];
        for (i, &wi) in w.iter().enumerate() {
            for (x, a) in acc.iter_mut().enumerate() {
                *a = gl::add(*a, gl::mul(wi, gl::from_i64(mat[i * k + x] as i64)));
            }
        }
        acc
    };
    let (ra, tb) = (fold(a, &r), fold(b, &t));
    let rhs = (0..k).fold(0u64, |s, x| gl::add(s, gl::mul(ra[x], tb[x])));
    let mut lhs = 0u64;
    for i in 0..m {
        let row = (0..n).fold(0u64, |s, j| gl::add(s, gl::mul(gl::from_i64(c[i * n + j]), t[j])));
        lhs = gl::add(lhs, gl::mul(r[i], row));
    }
    if lhs == rhs {
        Ok(())
    } else {
        Err(B3Refusal::ScaledMatmul)
    }
}

/// Exponent layout of one CASTIN tensor; [`EgKind::eval`] is `e_G`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EgKind {
    /// GEMM wgrad: `e_G(i, j) = a[i] + b[j] - 18`.
    Outer { a: Vec<i32>, b: Vec<i32> },
    /// Gain gradient: `e_G(c) = a[c] + b[c] - 18`.
    Diag { a: Vec<i32>, b: Vec<i32> },
    /// Embedding scatter leg: `e_G(v, c) = a[c] - 9`.
    Scatter { a: Vec<i32>, rows: usize },
    /// A frozen gain slot (v2.4 on): `N = 0` on `e_G = 0`.
    Frozen { len: usize },
}

impl EgKind {
    pub fn eval(&self) -> Vec<i32> {
        match self {
            EgKind::Outer { a, b } => a.iter().flat_map(|&x| b.iter().map(move |&y| x + y - 18)).collect(),
            EgKind::Diag { a, b } => a.iter().zip(b).map(|(&x, &y)| x + y - 18).collect(),
            EgKind::Scatter { a, rows } => (0..*rows).flat_map(|_| a.iter().map(|&x| x - 9)).collect(),
            EgKind::Frozen { len } => vec![0; *len],
        }
    }
}

/// `COL_EG`: the committed per-entry `e_G` equals the floors' layout.
pub fn check_col_eg(e_g: &[i32], kind: &EgKind, k: Knobs) -> Result<(), B3Refusal> {
    if k.col_eg && e_g != kind.eval().as_slice() {
        return Err(B3Refusal::ColEgTie);
    }
    Ok(())
}

/// The O_tail copy of a floor vector equals its source.
pub fn check_floor_mirror(src: &[i32], mirror: &[i32], k: Knobs) -> Result<(), B3Refusal> {
    if k.floor_mirror && src != mirror {
        return Err(B3Refusal::OtailFloorTie);
    }
    Ok(())
}

/// GainDyadicSpec tie between the Mr14 gain pairs and the FLOOR copies used
/// by the backward. A sum-check of `rounds` rounds addresses `2^rounds`
/// cells; entries past that are unbound (a 12-round check misses them).
pub fn check_gain_tie(mr14: &[(i64, i32)], floor_copy: &[(i64, i32)], k: Knobs) -> Result<(), B3Refusal> {
    if mr14.len() != floor_copy.len() {
        return Err(B3Refusal::Shape);
    }
    let cells = 1usize << k.gain_tie_rounds.min(40);
    let n = mr14.len().min(cells);
    if mr14[..n] != floor_copy[..n] {
        return Err(B3Refusal::GainDyadicTie);
    }
    Ok(())
}

/// CASTIN of one gradient entry: field element `g` on the grid `2^e_g` to
/// FP32 RNE; refuses `|N| >= 2^62`.
pub fn check_castin(g: u64, e_g: i32) -> Result<u32, B3Refusal> {
    fp32_rne_ref::cast_in(g, e_g).map_err(|_| B3Refusal::CastInRange)
}

// ---------------------------------------------------------------------------
// Forward witness (the fixture input)

/// RoPE pair map of the VJP: adjacent `(j, j ^ 1)` or half-split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairing {
    Adjacent = 0,
    Half = 1,
}

/// Power-of-2 grids of the forward operands the backward casts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grids {
    pub n1: i32,
    pub q: i32,
    pub k: i32,
    pub v: i32,
    pub av: i32,
    pub normed: i32,
    pub up: i32,
    pub h: i32,
    pub nf: i32,
    pub rope: i32,
}

impl Grids {
    pub const FIXTURE: Grids =
        Grids { n1: -14, q: -14, k: -14, v: -14, av: -14, normed: -14, up: -14, h: -14, nf: -14, rope: -15 };

    fn all(&self) -> [i32; 10] {
        [self.n1, self.q, self.k, self.v, self.av, self.normed, self.up, self.h, self.nf, self.rope]
    }
}

/// Forward witness of one layer. Weights are FP32 masters `[out, in]`;
/// activations are integers on their grid (`x_pre` on `2^-14`, `u` frac 14,
/// `silu`/`silu'` E4M3 on `2^-9`, `v_exp` the causal exp numerators).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerFwd {
    pub wq: Vec<u32>,
    pub wk: Vec<u32>,
    pub wv: Vec<u32>,
    pub wo: Vec<u32>,
    pub wg: Vec<u32>,
    pub wu: Vec<u32>,
    pub wd: Vec<u32>,
    pub gamma_attn: Vec<u32>,
    pub gamma_mlp: Vec<u32>,
    pub x_pre_attn: Vec<i64>,
    pub u_attn: Vec<i64>,
    pub n1: Vec<i64>,
    pub q_rot: Vec<i64>,
    pub k_rot: Vec<i64>,
    pub v: Vec<i64>,
    pub v_exp: Vec<u64>,
    pub av: Vec<i64>,
    pub x_pre_mlp: Vec<i64>,
    pub u_mlp: Vec<i64>,
    pub normed: Vec<i64>,
    pub up: Vec<i64>,
    pub silu: Vec<i64>,
    pub silu_p: Vec<i64>,
    pub h_op: Vec<i64>,
}

/// Serialized input of the backward: shape, grids, tokens, the tied
/// embedding, the head's forward values and every layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FwdWitness {
    pub dims: Dims,
    pub grids: Grids,
    pub rope_pairing: RopePairing,
    pub tokens: Vec<u32>,
    pub loss_mask: Vec<u8>,
    pub emb: Vec<u32>,
    pub gamma_final: Vec<u32>,
    pub rope_cos: Vec<i64>,
    pub rope_sin: Vec<i64>,
    pub x_pre_fin: Vec<i64>,
    pub u_fin: Vec<i64>,
    pub nf: Vec<i64>,
    pub ce_exp: Vec<u64>,
    pub layers: Vec<LayerFwd>,
    /// v2.6 statement, empty under v2.2: per layer the grids of `n1_op`,
    /// `normed_op` (both E4M3, in `n1`, `normed`) and `up`.
    pub op_fracs: Vec<OpFracs>,
    /// v2.6 head: `F` and the wide `normed_final` on `2^-F`.
    pub final_frac: i32,
    pub normed_final: Vec<i64>,
    /// v2.6 `LayerLeafFracs` of the weights, layer-major (`wq, wk, wv, wo,
    /// w_gate, w_up, w_down`), then `w_unemb_frac`.
    pub leaf_fracs: Vec<i32>,
}

/// One layer's v2.6 operand grids `2^-frac`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpFracs {
    pub n1: i32,
    pub normed: i32,
    pub up: i32,
}

fn need(ok: bool, what: &'static str) -> Result<(), B3Error> {
    if ok {
        Ok(())
    } else {
        Err(B3Error::Shape(what))
    }
}

fn bounded(v: &[i64], bits: u32, what: &'static str) -> Result<(), B3Error> {
    match v.iter().find(|x| x.unsigned_abs() > 1u64 << bits) {
        Some(&x) => Err(B3Error::Domain { what, value: x as i128 }),
        None => Ok(()),
    }
}

fn pre_ok(x_pre: &[i64], u: &[i64]) -> Result<(), B3Error> {
    bounded(x_pre, 20, "x_pre above 2^20")?;
    match u.iter().find(|&&x| !(1..1 << 24).contains(&x)) {
        Some(&x) => Err(B3Error::Domain { what: "u outside [1, 2^24)", value: x as i128 }),
        None => Ok(()),
    }
}

impl FwdWitness {
    pub fn validate(&self) -> Result<(), B3Error> {
        self.validate_for(RecipeVer::V2_2)
    }

    /// [`Self::validate`] for the recipe that will read the witness.
    pub fn validate_for(&self, rc: RecipeVer) -> Result<(), B3Error> {
        self.validate_acts_for(rc)?;
        self.validate_sources()?;
        if rc.frozen_gains() {
            let unit = |g: &[u32]| g.iter().all(|&b| b == fp32_rne_ref::ONE);
            need(unit(&self.gamma_final) && self.layers.iter().all(|l| unit(&l.gamma_attn) && unit(&l.gamma_mlp)), "v2.6 gains not 1.0")?;
        }
        Ok(())
    }

    /// True if a pre-gain input (`x_pre_*`, `nf`) is absent.
    pub fn pre_gain_free(&self) -> bool {
        let empty = |x: &Vec<i64>| x.is_empty();
        empty(&self.x_pre_fin) || empty(&self.nf) || self.layers.iter().any(|l| empty(&l.x_pre_attn) || empty(&l.x_pre_mlp))
    }

    pub fn validate_acts(&self) -> Result<(), B3Error> {
        self.validate_acts_for(RecipeVer::V2_2)
    }

    /// Shapes and ranges of the tokens, tables and activations. v2.6 reads
    /// no pre-gain input, so there they may be empty; a witness without them
    /// must then hold every op frac and `normed_final`.
    pub fn validate_acts_for(&self, rc: RecipeVer) -> Result<(), B3Error> {
        let dm = self.dims;
        dm.validate()?;
        let Dims { s, d, f, dh, v, layers, .. } = dm;
        let (hd, kvd) = (dm.hd(), dm.kvd());
        let opt = rc.frozen_gains();
        let pre_len = |x: &[i64]| x.len() == s * d || (opt && x.is_empty());
        if self.pre_gain_free() {
            need(opt, "pre-gain inputs absent outside v2.6")?;
        }
        if opt {
            need(self.op_fracs.len() == layers && self.normed_final.len() == s * d, "v2.6 witness without op fracs or normed_final")?;
        }
        need(self.tokens.len() == s && self.loss_mask.len() == s, "tokens")?;
        need(self.rope_cos.len() == s * dh && self.rope_sin.len() == s * dh, "rope")?;
        need(pre_len(&self.x_pre_fin) && pre_len(&self.nf) && self.u_fin.len() == s, "head acts")?;
        need(self.grids.all().iter().all(|g| (-60..=60).contains(g)), "grids")?;
        let fr_ok = |x: i32| (-60..=60).contains(&x);
        need(self.op_fracs.is_empty() || self.op_fracs.len() == layers, "op fracs")?;
        need(self.op_fracs.iter().all(|o| fr_ok(o.n1) && fr_ok(o.normed) && fr_ok(o.up)) && fr_ok(self.final_frac), "fracs")?;
        need(self.normed_final.is_empty() || self.normed_final.len() == s * d, "normed_final")?;
        bounded(&self.normed_final, 61, "normed_final above 2^61")?;
        need(self.leaf_fracs.is_empty() || self.leaf_fracs.len() == 7 * layers + 1, "leaf fracs")?;
        need(self.leaf_fracs.iter().all(|&x| (-200..=200).contains(&x)), "leaf frac")?;
        if let Some(&t) = self.tokens.iter().find(|&&t| t as usize >= v) {
            return Err(B3Error::Domain { what: "token id", value: t as i128 });
        }
        need(self.loss_mask.iter().all(|&m| m <= 1), "loss mask")?;
        bounded(&self.rope_cos, 16, "rope cos")?;
        bounded(&self.rope_sin, 16, "rope sin")?;
        pre_ok(&self.x_pre_fin, &self.u_fin)?;
        bounded(&self.nf, 24, "nf")?;
        need(self.layers.len() == layers, "layers")?;
        for lf in &self.layers {
            let sd = pre_len(&lf.x_pre_attn) && pre_len(&lf.x_pre_mlp) && lf.n1.len() == s * d && lf.normed.len() == s * d;
            let sf = [&lf.up, &lf.silu, &lf.silu_p, &lf.h_op].iter().all(|x| x.len() == s * f);
            need(
                sd && sf
                    && lf.u_attn.len() == s
                    && lf.u_mlp.len() == s
                    && lf.q_rot.len() == s * hd
                    && lf.av.len() == s * hd
                    && lf.k_rot.len() == s * kvd
                    && lf.v.len() == s * kvd,
                "layer acts",
            )?;
            pre_ok(&lf.x_pre_attn, &lf.u_attn)?;
            pre_ok(&lf.x_pre_mlp, &lf.u_mlp)?;
            for a in [&lf.n1, &lf.q_rot, &lf.k_rot, &lf.v, &lf.normed, &lf.h_op] {
                bounded(a, 24, "forward activation above 2^24")?;
            }
            bounded(&lf.av, 48, "forward av above 2^48")?;
            bounded(&lf.up, 45, "up above 2^45")?;
            bounded(&lf.silu_p, 10, "silu' above 2^10")?;
            need(lf.silu.iter().chain(&lf.silu_p).all(|&x| is_e4m3_value(x)), "silu not E4M3")?;
        }
        Ok(())
    }

    /// The sources a [`Resolved`] replaces: FP32 weight and gain words, the
    /// CE and attention exp numerators.
    fn validate_sources(&self) -> Result<(), B3Error> {
        let Dims { s, d, f, h, v, .. } = self.dims;
        let (hd, kvd) = (self.dims.hd(), self.dims.kvd());
        need(self.emb.len() == v * d && self.gamma_final.len() == d, "head weights")?;
        need(self.ce_exp.len() == s * v, "ce_exp")?;
        for row in self.ce_exp.chunks(v) {
            if row.iter().any(|&e| e > CE_EXP_CFG.e_max()) {
                return Err(B3Error::Domain { what: "ce_exp above 2^16", value: 0 });
            }
            if row.iter().sum::<u64>() == 0 {
                return Err(B3Error::Domain { what: "ce denominator 0", value: 0 });
            }
        }
        for lf in &self.layers {
            need(
                lf.wq.len() == hd * d
                    && lf.wk.len() == kvd * d
                    && lf.wv.len() == kvd * d
                    && lf.wo.len() == d * hd
                    && lf.wg.len() == f * d
                    && lf.wu.len() == f * d
                    && lf.wd.len() == d * f,
                "layer weights",
            )?;
            need(lf.gamma_attn.len() == d && lf.gamma_mlp.len() == d, "layer gains")?;
            need(lf.v_exp.len() == h * s * s, "v_exp")?;
            for hh in 0..h {
                for q in 0..s {
                    let row = &lf.v_exp[(hh * s + q) * s..(hh * s + q + 1) * s];
                    let den: u64 = row[..=q].iter().sum();
                    if row[q + 1..].iter().any(|&x| x != 0) || den == 0 || den > 1 << 32 {
                        return Err(B3Error::Domain { what: "v_exp row", value: den as i128 });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Wr(Vec::new());
        o.raw(WITNESS_MAGIC);
        let dm = self.dims;
        for x in [dm.s, dm.d, dm.f, dm.h, dm.kv, dm.dh, dm.v, dm.layers] {
            o.u32(x as u32);
        }
        for g in self.grids.all() {
            o.i32(g);
        }
        o.u8(self.rope_pairing as u8);
        o.vu32(&self.tokens);
        o.vu8(&self.loss_mask);
        o.vu32(&self.emb);
        o.vu32(&self.gamma_final);
        for a in [&self.rope_cos, &self.rope_sin, &self.x_pre_fin, &self.u_fin, &self.nf] {
            o.vi64(a);
        }
        o.vu64(&self.ce_exp);
        for lf in &self.layers {
            for a in [&lf.wq, &lf.wk, &lf.wv, &lf.wo, &lf.wg, &lf.wu, &lf.wd, &lf.gamma_attn, &lf.gamma_mlp] {
                o.vu32(a);
            }
            for a in [&lf.x_pre_attn, &lf.u_attn, &lf.n1, &lf.q_rot, &lf.k_rot, &lf.v] {
                o.vi64(a);
            }
            o.vu64(&lf.v_exp);
            for a in [&lf.av, &lf.x_pre_mlp, &lf.u_mlp, &lf.normed, &lf.up, &lf.silu, &lf.silu_p, &lf.h_op] {
                o.vi64(a);
            }
        }
        o.u64(self.op_fracs.len() as u64);
        for fr in &self.op_fracs {
            [fr.n1, fr.normed, fr.up].iter().for_each(|&x| o.i32(x));
        }
        o.i32(self.final_frac);
        o.vi64(&self.normed_final);
        o.vi64(&self.leaf_fracs.iter().map(|&x| x as i64).collect::<Vec<_>>());
        o.0
    }

    pub fn from_bytes(b: &[u8]) -> Result<FwdWitness, B3Error> {
        let mut r = Rd { b, at: 0 };
        if r.take(8)? != WITNESS_MAGIC {
            return Err(B3Error::Serial("magic"));
        }
        let mut u = [0usize; 8];
        for x in u.iter_mut() {
            *x = r.u32()? as usize;
        }
        let dims = Dims { s: u[0], d: u[1], f: u[2], h: u[3], kv: u[4], dh: u[5], v: u[6], layers: u[7] };
        let mut g = [0i32; 10];
        for x in g.iter_mut() {
            *x = r.i32()?;
        }
        let grids = Grids {
            n1: g[0],
            q: g[1],
            k: g[2],
            v: g[3],
            av: g[4],
            normed: g[5],
            up: g[6],
            h: g[7],
            nf: g[8],
            rope: g[9],
        };
        let rope_pairing = match r.u8()? {
            0 => RopePairing::Adjacent,
            1 => RopePairing::Half,
            _ => return Err(B3Error::Serial("rope pairing")),
        };
        let tokens = r.vu32()?;
        let loss_mask = r.vu8()?;
        let emb = r.vu32()?;
        let gamma_final = r.vu32()?;
        let rope_cos = r.vi64()?;
        let rope_sin = r.vi64()?;
        let x_pre_fin = r.vi64()?;
        let u_fin = r.vi64()?;
        let nf = r.vi64()?;
        let ce_exp = r.vu64()?;
        if dims.layers > 64 {
            return Err(B3Error::Serial("layers"));
        }
        let mut layers = Vec::with_capacity(dims.layers);
        for _ in 0..dims.layers {
            layers.push(LayerFwd {
                wq: r.vu32()?,
                wk: r.vu32()?,
                wv: r.vu32()?,
                wo: r.vu32()?,
                wg: r.vu32()?,
                wu: r.vu32()?,
                wd: r.vu32()?,
                gamma_attn: r.vu32()?,
                gamma_mlp: r.vu32()?,
                x_pre_attn: r.vi64()?,
                u_attn: r.vi64()?,
                n1: r.vi64()?,
                q_rot: r.vi64()?,
                k_rot: r.vi64()?,
                v: r.vi64()?,
                v_exp: r.vu64()?,
                av: r.vi64()?,
                x_pre_mlp: r.vi64()?,
                u_mlp: r.vi64()?,
                normed: r.vi64()?,
                up: r.vi64()?,
                silu: r.vi64()?,
                silu_p: r.vi64()?,
                h_op: r.vi64()?,
            });
        }
        let n_fr = r.len(12)?;
        let mut op_fracs = Vec::with_capacity(n_fr);
        for _ in 0..n_fr {
            op_fracs.push(OpFracs { n1: r.i32()?, normed: r.i32()?, up: r.i32()? });
        }
        let final_frac = r.i32()?;
        let normed_final = r.vi64()?;
        let leaf_fracs = r
            .vi64()?
            .into_iter()
            .map(|x| i32::try_from(x).map_err(|_| B3Error::Serial("leaf frac")))
            .collect::<Result<Vec<_>, _>>()?;
        if r.at != b.len() {
            return Err(B3Error::Serial("trailing bytes"));
        }
        Ok(FwdWitness {
            dims,
            grids,
            rope_pairing,
            tokens,
            loss_mask,
            emb,
            gamma_final,
            rope_cos,
            rope_sin,
            x_pre_fin,
            u_fin,
            nf,
            ce_exp,
            layers,
            op_fracs,
            final_frac,
            normed_final,
            leaf_fracs,
        })
    }
}

const WITNESS_MAGIC: &[u8; 8] = b"TVB3FWD2";

struct Wr(Vec<u8>);

impl Wr {
    fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }
    fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    fn u32(&mut self, x: u32) {
        self.raw(&x.to_le_bytes());
    }
    fn i32(&mut self, x: i32) {
        self.raw(&x.to_le_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.raw(&x.to_le_bytes());
    }
    fn vu8(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.raw(v);
    }
    fn vu32(&mut self, v: &[u32]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|&x| self.u32(x));
    }
    fn vu64(&mut self, v: &[u64]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|&x| self.u64(x));
    }
    fn vi64(&mut self, v: &[i64]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|&x| self.raw(&x.to_le_bytes()));
    }
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], B3Error> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or(B3Error::Serial("truncated"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, B3Error> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, B3Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| B3Error::Serial("u32"))?))
    }
    fn i32(&mut self) -> Result<i32, B3Error> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64, B3Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| B3Error::Serial("u64"))?))
    }
    fn len(&mut self, elem: usize) -> Result<usize, B3Error> {
        let n = self.u64()? as usize;
        if n > (self.b.len() - self.at) / elem {
            return Err(B3Error::Serial("length"));
        }
        Ok(n)
    }
    fn vu8(&mut self) -> Result<Vec<u8>, B3Error> {
        let n = self.len(1)?;
        Ok(self.take(n)?.to_vec())
    }
    fn vu32(&mut self) -> Result<Vec<u32>, B3Error> {
        let n = self.len(4)?;
        (0..n).map(|_| self.u32()).collect()
    }
    fn vu64(&mut self) -> Result<Vec<u64>, B3Error> {
        let n = self.len(8)?;
        (0..n).map(|_| self.u64()).collect()
    }
    fn vi64(&mut self) -> Result<Vec<i64>, B3Error> {
        let n = self.len(8)?;
        (0..n).map(|_| self.u64().map(|x| x as i64)).collect()
    }
}

/// Which step of the 2-step chain the synthetic fixture models: Step 1 has
/// every gain at 1.0; Step 2 perturbs the gains (one final gain is 0.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    One,
    Two,
}

fn rand_weight(r: &mut SplitMix, n: usize) -> Vec<u32> {
    (0..n)
        .map(|_| {
            let sign = (r.next_u64() >> 63) as u32;
            let e = 117 + r.below(5) as u32;
            (sign << 31) | (e << 23) | r.below(1 << 23) as u32
        })
        .collect()
}

fn step_gains(step: Step, r: &mut SplitMix, n: usize) -> Vec<u32> {
    match step {
        Step::One => vec![fp32_rne_ref::ONE; n],
        Step::Two => (0..n)
            .map(|_| match r.below(8) {
                0 => 0x3F00_0000 | r.below(1 << 23) as u32,
                1 => 0x3F80_0000 | r.below(1 << 22) as u32,
                _ => {
                    let m = r.below(1 << 18) as u32;
                    if r.below(2) == 0 {
                        0x3F80_0000 + m
                    } else {
                        0x3F7F_FFFF - m
                    }
                }
            })
            .collect(),
    }
}

fn rand_mat(r: &mut SplitMix, n: usize, bound: u64) -> Vec<i64> {
    (0..n).map(|_| r.signed(bound)).collect()
}

/// The synthetic fixture of a recipe: v2.2 as [`synth_fwd_witness`]; v2.6
/// keeps every gain at 1.0, draws Step 2 from another batch (seed) and adds
/// the v2.6 statement: E4M3 `n1_op`, `normed_op` and `up` on per-layer
/// grids, the wide `normed_final` on `2^-22`, and the `LayerLeafFracs`.
pub fn synth_fwd_witness_for(dims: Dims, seed: u64, step: Step, recipe: RecipeVer) -> Result<FwdWitness, B3Error> {
    if recipe == RecipeVer::V2_2 {
        return synth_fwd_witness(dims, seed, step);
    }
    let seed = if step == Step::Two { seed ^ 0x5EED_0000_0000_0002 } else { seed };
    let mut w = synth_fwd_witness(dims, seed, Step::One)?;
    let mut r = SplitMix(seed ^ 0x0B26_5EED_0000_0003);
    for (l, lf) in w.layers.iter_mut().enumerate() {
        let fr = OpFracs { n1: 12 + (l % 3) as i32, normed: 14 - (l % 3) as i32, up: 20 + (l % 2) as i32 };
        lf.n1 = e4m3_operand(&lf.x_pre_attn, 14, fr.n1);
        lf.normed = e4m3_operand(&lf.x_pre_mlp, 14, fr.normed);
        let lift = fr.up - 14;
        lf.up = lf.up.iter().map(|&x| (x << lift) + r.signed(1 << (lift - 1))).collect();
        for m in [&lf.wq, &lf.wk, &lf.wv, &lf.wo, &lf.wg, &lf.wu, &lf.wd] {
            w.leaf_fracs.push(weight_frac(m)?);
        }
        w.op_fracs.push(fr);
    }
    w.leaf_fracs.push(weight_frac(&w.emb)?);
    w.final_frac = 22;
    w.normed_final = w.x_pre_fin.iter().map(|&x| (x << 8) + r.signed(1 << 7)).collect();
    Ok(w)
}

/// A deterministic synthetic forward witness (structure and ranges of a real
/// step, values random). Step 1 and Step 2 share every draw but the gains.
pub fn synth_fwd_witness(dims: Dims, seed: u64, step: Step) -> Result<FwdWitness, B3Error> {
    dims.validate()?;
    let Dims { s, d, f, h, dh, v, layers, .. } = dims;
    let (hd, kvd) = (dims.hd(), dims.kvd());
    let mut r = SplitMix(seed);
    let mut gr = SplitMix(seed ^ 0x6A11_5EED_0000_0002);
    let mut lays = Vec::with_capacity(layers);
    for l in 0..layers {
        let mut wq = rand_weight(&mut r, hd * d);
        if l == 0 {
            for i in 0..TILE.min(hd) {
                for j in 0..TILE {
                    wq[i * d + j] = (wq[i * d + j] & 0x807F_FFFF) | (100 << 23);
                }
            }
        }
        let wk = rand_weight(&mut r, kvd * d);
        let wv = rand_weight(&mut r, kvd * d);
        let wo = rand_weight(&mut r, d * hd);
        let wg = rand_weight(&mut r, f * d);
        let wu = rand_weight(&mut r, f * d);
        let mut wd = rand_weight(&mut r, d * f);
        if l + 1 == layers.min(2) {
            for i in 0..TILE {
                for j in 0..TILE {
                    wd[i * f + j] = 0;
                }
            }
        }
        let gamma_attn = step_gains(step, &mut gr, d);
        let gamma_mlp = step_gains(step, &mut gr, d);
        let xa = rand_mat(&mut r, s * d, 1 << 16);
        let (u_attn, x_pre_attn) = rmsnorm_frac14(&xa, s, d, 14);
        let n1 = apply_gain(&x_pre_attn, &gamma_attn, s, d)?;
        let q_rot = rand_mat(&mut r, s * hd, 1 << 15);
        let k_rot = rand_mat(&mut r, s * kvd, 1 << 15);
        let vv = rand_mat(&mut r, s * kvd, 1 << 15);
        let mut v_exp = vec![0u64; h * s * s];
        for hh in 0..h {
            for q in 0..s {
                let dom = q % 17 == 0;
                for k in 0..=q {
                    v_exp[(hh * s + q) * s + k] = match (dom, k == q) {
                        (true, true) => 1 << 16,
                        (true, false) => 1 + r.below(16),
                        _ => 1 + r.below(1 << 16),
                    };
                }
            }
        }
        let av = rand_mat(&mut r, s * hd, 1 << 15);
        let xm = rand_mat(&mut r, s * d, 1 << 16);
        let (u_mlp, x_pre_mlp) = rmsnorm_frac14(&xm, s, d, 14);
        let normed = apply_gain(&x_pre_mlp, &gamma_mlp, s, d)?;
        let gate = rand_mat(&mut r, s * f, 4 << 12);
        let (silu, silu_p): (Vec<i64>, Vec<i64>) = gate.iter().map(|&x| e4m3_silu(x, 12)).unzip();
        let up = rand_mat(&mut r, s * f, (1 << 14) - 1);
        let h_op = (0..s * f).map(|i| rne_shr(silu[i] as i128 * up[i] as i128, 9) as i64).collect();
        lays.push(LayerFwd {
            wq,
            wk,
            wv,
            wo,
            wg,
            wu,
            wd,
            gamma_attn,
            gamma_mlp,
            x_pre_attn,
            u_attn,
            n1,
            q_rot,
            k_rot,
            v: vv,
            v_exp,
            av,
            x_pre_mlp,
            u_mlp,
            normed,
            up,
            silu,
            silu_p,
            h_op,
        });
    }
    let emb = rand_weight(&mut r, v * d);
    let mut gamma_final = step_gains(step, &mut gr, d);
    if step == Step::Two {
        gamma_final[7] = 0;
    }
    let rope_cos = rand_mat(&mut r, s * dh, 1 << 15);
    let rope_sin = rand_mat(&mut r, s * dh, 1 << 15);
    let xf = rand_mat(&mut r, s * d, 1 << 16);
    let (u_fin, x_pre_fin) = rmsnorm_frac14(&xf, s, d, 14);
    let nf = apply_gain(&x_pre_fin, &gamma_final, s, d)?;
    let tokens: Vec<u32> = (0..s).map(|_| r.below(v as u64) as u32).collect();
    let mut ce_exp = vec![0u64; s * v];
    for row in 0..s {
        let tgt = if row + 1 < s { tokens[row + 1] as usize } else { usize::MAX };
        for c in 0..v {
            ce_exp[row * v + c] = match (row == 3, c == tgt) {
                (true, true) => 1 << 16,
                (true, false) => 0,
                (false, true) => (1 << 15) + r.below(1 << 15),
                (false, false) => r.below(1 << 12),
            };
        }
    }
    Ok(FwdWitness {
        dims,
        grids: Grids::FIXTURE,
        rope_pairing: RopePairing::Adjacent,
        tokens,
        loss_mask: vec![1; s],
        emb,
        gamma_final,
        rope_cos,
        rope_sin,
        x_pre_fin,
        u_fin,
        nf,
        ce_exp,
        layers: lays,
        op_fracs: Vec::new(),
        final_frac: 0,
        normed_final: Vec::new(),
        leaf_fracs: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Resolved forward sources (twin fixtures)

/// One layer's resolved sources: the 7 E4M3 weight views (`wq, wk, wv, wo,
/// w_gate, w_up, w_down`), the normalized gains `(gamma_int, e_gamma)` and
/// the attention `P_h` `[h, s, s]` on `2^-24`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedLayer {
    pub views: [WeightView; 7],
    pub gamma_attn: (Vec<i64>, i32),
    pub gamma_mlp: (Vec<i64>, i32),
    pub p_h: Vec<u64>,
}

/// Forward values a twin fixture commits already resolved, in place of the
/// FP32 words, the gain normalizer and the exp numerators: the backward then
/// starts from the same `P_h`, CE `p`, E4M3 views and `gamma_int`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub layers: Vec<ResolvedLayer>,
    pub emb: WeightView,
    pub gamma_final: (Vec<i64>, i32),
    /// `[s, v]` on `2^-24`.
    pub ce_p: Vec<u64>,
}

fn gain_ok(g: &(Vec<i64>, i32), d: usize) -> Result<(), B3Error> {
    need(g.0.len() == d, "resolved gain")?;
    bounded(&g.0, W_Q_SOLO, "gamma_int above 2^23")?;
    need((-200..=200).contains(&g.1), "e_gamma")
}

impl Resolved {
    pub fn validate(&self, dm: Dims) -> Result<(), B3Error> {
        let Dims { s, d, f, h, v, layers, .. } = dm;
        let (hd, kvd) = (dm.hd(), dm.kvd());
        need(self.layers.len() == layers, "resolved layers")?;
        need(self.emb.rows == v && self.emb.cols == d, "resolved embedding")?;
        need(self.ce_p.len() == s * v && self.ce_p.iter().all(|&p| p <= 1 << P_FRAC), "resolved ce_p")?;
        gain_ok(&self.gamma_final, d)?;
        let shapes = [(hd, d), (kvd, d), (kvd, d), (d, hd), (f, d), (f, d), (d, f)];
        for rl in &self.layers {
            for (vw, &(r, c)) in rl.views.iter().zip(&shapes) {
                need(vw.rows == r && vw.cols == c, "resolved weight view")?;
            }
            gain_ok(&rl.gamma_attn, d)?;
            gain_ok(&rl.gamma_mlp, d)?;
            need(rl.p_h.len() == h * s * s, "resolved P_h")?;
            for (i, &p) in rl.p_h.iter().enumerate() {
                let (q, k) = ((i / s) % s, i % s);
                if p > 1 << P_FRAC || (k > q && p != 0) {
                    return Err(B3Error::Domain { what: "resolved P_h entry", value: p as i128 });
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The backward engine

/// Run options. `check` runs the checker on every witness the engine builds;
/// the 2 mutants (v2.2 only) model the substitutions the PreGainTie must
/// catch. `recipe` defaults to v2.6.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunOpts {
    pub check: bool,
    pub mutant_post_gain: bool,
    pub mutant_skip_gamma: bool,
    pub recipe: RecipeVer,
}

/// Counts of a run, including the K1-8 edge counters and the v2.6 ranges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct B3Stats {
    pub n_casts: u64,
    pub n_norm_groups: u64,
    pub n_gemms: u64,
    pub n_divs: u64,
    pub n_fixed: u64,
    pub n_checks: u64,
    pub max_n_bits: u32,
    pub cnt_q_eq_pos_qcap: u64,
    /// Active `N5`/`N16` rows at `sh >= 24` (flushed to 0 since v2.4).
    pub cnt_gout_sh_gt_24: u64,
    pub cnt_sum_ph_gt_2p24: u64,
    pub cnt_delta_b_at_min126: u64,
    pub cnt_shiftpair_out: u64,
    pub cnt_zero_row_flush: u64,
    pub cnt_far_rows: u64,
    pub cnt_inactive_tiles: u64,
    /// Inactive rows whose `e_in` would have raised their active block's pin.
    pub cnt_p1a_rows: u64,
    /// Blocks lifted by Option (b).
    pub cnt_xfl_tight: u64,
    /// `N8` rows with `r_val = 2^24` or `s_val = 2^24`.
    pub cnt_n8_tie: u64,
    /// v2.6 (5.2): the widest `N1b` input `up_int`, the VJP `op_frac` range,
    /// the head `F`, `max |x_op_final|` and `max |d1|`.
    pub max_up_bits: u32,
    pub op_frac_range: Option<(i32, i32)>,
    pub head_f: Option<i32>,
    pub max_abs_x_op_final: u64,
    pub max_abs_d1: u64,
}

/// The geometry of one cast site as the engine ran it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CastShape {
    pub site: String,
    pub rows: usize,
    pub k: usize,
    pub tile: usize,
    pub n_groups: usize,
    pub b_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradLeg {
    pub n: Vec<i64>,
    pub e_g: Vec<i32>,
    pub kind: EgKind,
}

/// One gradient tensor: integer `N` on `2^e_G` per entry, the optional
/// second leg (the embedding scatter), and the FP32 words after CASTIN.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradTensor {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n: Vec<i64>,
    pub e_g: Vec<i32>,
    pub kind: EgKind,
    pub leg_b: Option<GradLeg>,
    pub fp32: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3Output {
    pub tensors: Vec<GradTensor>,
    pub digest: String,
    pub tensor_digests: Vec<String>,
    /// GainDyadicSpec `(gsm, e_c)` of every gain the backward used, in
    /// canonical order (`l0.attn, l0.mlp, ..., final`).
    pub gain_pairs: Vec<(i64, i32)>,
    pub stats: B3Stats,
    /// v2.6 `PubST` (57 entries for Nano), empty under v2.2.
    pub pub_st: Vec<i32>,
    pub casts: Vec<CastShape>,
}

#[derive(Clone)]
struct Bn {
    q: Vec<i64>,
    e_blk: Vec<i32>,
    blk_nz: Vec<u8>,
}

impl Bn {
    fn of(g: &NormGroup) -> Bn {
        Bn { q: g.sum_q(), e_blk: g.e_blk.clone(), blk_nz: g.blk_nz.iter().map(|&x| x as u8).collect() }
    }
}

struct Ctx<'a> {
    opts: RunOpts,
    st: B3Stats,
    rng: SplitMix,
    rv: Option<&'a Resolved>,
    casts: Vec<CastShape>,
    /// Copies each witness; it changes no value and draws no randomness.
    rec: Option<&'a mut Recorder>,
}

fn site_err(site: &str, e: B3Error) -> B3Error {
    match e {
        B3Error::Width { bits, .. } => B3Error::Width { site: site.to_string(), bits },
        e => e,
    }
}

fn refused(site: &str, r: B3Refusal) -> B3Error {
    B3Error::Refused { site: site.to_string(), refusal: r }
}

fn gemm_i32(a: &[i32], b: &[i32], m: usize, n: usize, k: usize) -> Vec<i64> {
    let mut out = vec![0i64; m * n];
    if m * n == 0 {
        return out;
    }
    let threads = std::thread::available_parallelism().map_or(1, |x| x.get()).clamp(1, 8);
    let chunk = m.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ci, part) in out.chunks_mut(chunk * n).enumerate() {
            sc.spawn(move || {
                for (ri, row) in part.chunks_mut(n).enumerate() {
                    let i = ci * chunk + ri;
                    let ai = &a[i * k..(i + 1) * k];
                    for (j, o) in row.iter_mut().enumerate() {
                        let bj = &b[j * k..(j + 1) * k];
                        *o = ai.iter().zip(bj).map(|(&x, &y)| x as i64 * y as i64).sum();
                    }
                }
            });
        }
    });
    out
}

impl Ctx<'_> {
    fn cast(&mut self, site: &str, c: CastIn) -> Result<CastWitness, B3Error> {
        let (rows, k, tile, n_groups, b_bits) = (c.rows, c.k, c.tile, c.n_groups, c.b_bits);
        self.casts.push(CastShape { site: site.to_string(), rows, k, tile, n_groups, b_bits });
        let w = cast_e4m3(c).map_err(|e| site_err(site, e))?;
        if let Some(r) = self.rec.as_deref_mut() {
            r.cast(site, &w);
        }
        self.st.n_casts += 1;
        for ti in 0..w.e_b.len() {
            if w.nz[ti] == 0 {
                self.st.cnt_inactive_tiles += 1;
                continue;
            }
            let delta = w.e_b[ti] as i64 - w.grid[ti] as i64;
            if !(-8..=w.b_bits as i64 - 8).contains(&delta) {
                self.st.cnt_shiftpair_out += 1;
            }
            if w.e_b[ti] == UE8M0_MIN && w.grid[ti] > -118 {
                self.st.cnt_delta_b_at_min126 += 1;
            }
        }
        if self.opts.check {
            check_cast(&w, Knobs::SPEC).map_err(|r| refused(site, r))?;
            self.st.n_checks += 1;
        }
        Ok(w)
    }

    /// A block normalizer site (Option (b) under v2.6).
    fn norm(&mut self, site: &str, w_q: u32, block_rows: usize, legs: Vec<LegIn>) -> Result<NormGroup, B3Error> {
        let g = normalize(w_q, block_rows, legs, self.opts.recipe.xfloor()).map_err(|e| site_err(site, e))?;
        if let Some(r) = self.rec.as_deref_mut() {
            r.norm(site, &g);
        }
        self.st.n_norm_groups += 1;
        self.st.cnt_xfl_tight += g.xfloor.as_ref().map_or(0, |x| x.xfl_tight.iter().sum());
        let top = 1u64 << w_q;
        for leg in &g.legs {
            let li = &leg.input;
            for s in 0..li.rows {
                let b = s / g.block_rows;
                if li.row_nz_in[s] == 1 {
                    self.st.cnt_zero_row_flush += leg.shift[s].is_zero_row;
                    self.st.cnt_far_rows += leg.is_far[s];
                    if li.params.residual && leg.sh_cap[s] >= 24 {
                        self.st.cnt_gout_sh_gt_24 += 1;
                    }
                } else if g.blk_nz[b] == 1 && li.e_in[s] as i64 + li.params.sh_min() > g.e_blk[b] as i64 {
                    self.st.cnt_p1a_rows += 1;
                }
            }
            self.st.cnt_q_eq_pos_qcap += leg.q.iter().filter(|&&q| q == top).count() as u64;
        }
        if self.opts.check {
            check_norm_group(&g, Knobs::SPEC).map_err(|r| refused(site, r))?;
            self.st.n_checks += 1;
        }
        Ok(g)
    }

    fn bound(&mut self, site: &str, out: &[i64]) -> Result<(), B3Error> {
        let mx = out.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        if mx >= 1u64 << N_LIMIT_BITS {
            return Err(B3Error::Width { site: site.to_string(), bits: N_LIMIT_BITS });
        }
        self.st.max_n_bits = self.st.max_n_bits.max(64 - mx.leading_zeros());
        Ok(())
    }

    fn gemm(&mut self, site: &str, a: &[i32], b: &[i32], m: usize, n: usize, k: usize) -> Result<Vec<i64>, B3Error> {
        if a.len() != m * k || b.len() != n * k {
            return Err(B3Error::Shape("gemm"));
        }
        let out = gemm_i32(a, b, m, n, k);
        self.bound(site, &out)?;
        self.st.n_gemms += 1;
        if self.opts.check {
            let seed = self.rng.next_u64();
            check_scaled_gemm(a, b, &out, m, n, k, seed).map_err(|r| refused(site, r))?;
            self.st.n_checks += 1;
        }
        Ok(out)
    }

    /// `g[r] = sum_x a[r, x] b[r, x]` (the gain gradients).
    fn col_dot(&mut self, site: &str, a: &[i32], b: &[i32], rows: usize, k: usize) -> Result<Vec<i64>, B3Error> {
        let out: Vec<i64> =
            (0..rows).map(|r| (0..k).map(|x| a[r * k + x] as i64 * b[r * k + x] as i64).sum()).collect();
        self.bound(site, &out)?;
        if self.opts.check {
            let w = rand_fe(&mut self.rng, rows);
            let mut lhs = 0u64;
            let mut rhs = 0u64;
            for r in 0..rows {
                lhs = gl::add(lhs, gl::mul(w[r], gl::from_i64(out[r])));
                let dot = (0..k).fold(0u64, |s, x| {
                    gl::add(s, gl::mul(gl::from_i64(a[r * k + x] as i64), gl::from_i64(b[r * k + x] as i64)))
                });
                rhs = gl::add(rhs, gl::mul(w[r], dot));
            }
            if lhs != rhs {
                return Err(refused(site, B3Refusal::ColDot));
            }
            self.st.n_checks += 1;
        }
        Ok(out)
    }

    fn fixed(&mut self, site: &str, x: i128, sh: u32, qcap: Option<u64>) -> Result<i64, B3Error> {
        let f = fixed_rne(x, sh);
        self.st.n_fixed += 1;
        if qcap.is_some() {
            self.st.cnt_n8_tie += f.r_one | f.s_one;
        }
        if self.opts.check {
            check_fixed_rne(&f, qcap, Knobs::SPEC).map_err(|r| refused(site, r))?;
            self.st.n_checks += 1;
        }
        let q = gl::to_i64(f.q);
        if let Some(r) = self.rec.as_deref_mut() {
            r.fixed(site, x, q);
        }
        Ok(q)
    }

    fn div(&mut self, site: &str, e: u64, d: u64, d_inv: Option<u64>, top: u32) -> Result<u64, B3Error> {
        let mut w = div_witness(e, d).map_err(|e| site_err(site, e))?;
        if let Some(r) = self.rec.as_deref_mut() {
            r.div(site);
        }
        self.st.n_divs += 1;
        if let Some(inv) = d_inv {
            w.d_inv = inv;
        }
        if self.opts.check {
            check_div(&w, d_inv.is_some(), top, Knobs::SPEC).map_err(|r| refused(site, r))?;
            self.st.n_checks += 1;
        }
        Ok(w.p)
    }

    /// The gain normalizer (2L, one 256-row block): `(gamma_int, e_gamma)`.
    fn gamma(&mut self, site: &str, words: &[u32]) -> Result<(Vec<i64>, i32, Vec<(i64, i32)>), B3Error> {
        let pairs: Vec<(i64, i32)> = words.iter().map(|&b| gain_dyadic(b)).collect::<Result<_, _>>()?;
        let n = words.len();
        let leg = LegIn {
            params: LegParams::L2,
            rows: n,
            cols: 1,
            n: pairs.iter().map(|p| p.0 as i128).collect(),
            e_in: pairs.iter().map(|p| p.1).collect(),
            row_nz_in: pairs.iter().map(|p| (p.0 != 0) as u8).collect(),
        };
        let g = self.norm(site, W_Q_SOLO, n, vec![leg])?;
        Ok((g.legs[0].q_int(), g.e_blk[0], pairs))
    }

    /// The two-step RMSNorm VJP leg: `d1 = RNE(dot / 2^sh_d)`, `coef2 =
    /// RNE(u d1 / 2^14)`, `N = u g_pre - coef2 x_pre` on `2^(e_blk - 14)`.
    #[allow(clippy::too_many_arguments)]
    fn drms(&mut self, site: &str, g: &Bn, x_pre: &[i64], u: &[i64], rows: usize, cols: usize, sh_d: u32) -> Result<LegIn, B3Error> {
        let mut n = vec![0i128; rows * cols];
        for r in 0..rows {
            let gi = &g.q[r * cols..(r + 1) * cols];
            let xi = &x_pre[r * cols..(r + 1) * cols];
            let dot: i128 = gi.iter().zip(xi).map(|(&a, &b)| a as i128 * b as i128).sum();
            let d1 = self.fixed(site, dot, sh_d, None)?;
            let c2 = self.fixed(site, u[r] as i128 * d1 as i128, K_RF, None)?;
            for c in 0..cols {
                n[r * cols + c] = u[r] as i128 * gi[c] as i128 - c2 as i128 * xi[c] as i128;
            }
        }
        Ok(blk_leg(LegParams::L2, rows, cols, n, &g.e_blk, &g.blk_nz, -(K_RF as i32)))
    }

    /// The v2.6 RMSNorm VJP leg on an operand `x_op` on `2^-op_frac`: Step A
    /// `d1 = RNE(dot / 2^(log2 d + op_frac))` within `Qcap_A`, Step B `coef2 =
    /// RNE(u d1 / 2^op_frac)` within `2^(48 - op_frac)`, then `N = u g_pre -
    /// coef2 x_op` on `2^(e_blk - 14)`. A statement `op_frac` outside `[5,
    /// 15]` and an out-of-range quotient refuse by name in every mode.
    #[allow(clippy::too_many_arguments)]
    fn drms_op(&mut self, site: &str, g: &Bn, x_op: &[i64], op_frac: i32, u: &[i64], rows: usize, cols: usize) -> Result<LegIn, B3Error> {
        if !(OP_FRAC_MIN..=OP_FRAC_MAX).contains(&op_frac) {
            return Err(refused(site, B3Refusal::NormVjpFrac));
        }
        let (lo, hi) = self.st.op_frac_range.unwrap_or((op_frac, op_frac));
        self.st.op_frac_range = Some((lo.min(op_frac), hi.max(op_frac)));
        let sh_d = cols.trailing_zeros() + op_frac as u32;
        let mut n = vec![0i128; rows * cols];
        let mut tr = self.rec.is_some().then(|| VjpTrace::new(op_frac, rows));
        for r in 0..rows {
            let gi = &g.q[r * cols..(r + 1) * cols];
            let xi = &x_op[r * cols..(r + 1) * cols];
            let dot: i128 = gi.iter().zip(xi).map(|(&a, &b)| a as i128 * b as i128).sum();
            let fa = fixed_rne(dot, sh_d);
            if !q_bound_ok(fa.q, fa.q_lsb, QCAP_A, 24, true) {
                return Err(refused(site, B3Refusal::NormQcapRange));
            }
            let d1 = gl::to_i64(fa.q);
            let fb = fixed_rne(u[r] as i128 * d1 as i128, op_frac as u32);
            if !q_bound_ok(fb.q, fb.q_lsb, 1 << (48 - op_frac), 48, true) {
                return Err(refused(site, B3Refusal::CoefQcapRange));
            }
            self.st.n_fixed += 2;
            self.st.max_abs_d1 = self.st.max_abs_d1.max(d1.unsigned_abs());
            if self.opts.check {
                check_fixed_rne(&fa, Some(QCAP_A), Knobs::SPEC).map_err(|e| refused(site, e))?;
                check_coef2(&fb, op_frac, Knobs::SPEC).map_err(|e| refused(site, e))?;
                self.st.n_checks += 2;
            }
            let c2 = gl::to_i64(fb.q) as i128;
            if let Some(t) = tr.as_mut() {
                t.push(dot, u[r], d1, c2 as i64);
            }
            for c in 0..cols {
                n[r * cols + c] = u[r] as i128 * gi[c] as i128 - c2 * xi[c] as i128;
            }
        }
        if let (Some(r), Some(t)) = (self.rec.as_deref_mut(), tr) {
            r.vjp(site, t);
        }
        Ok(blk_leg(LegParams::L2, rows, cols, n, &g.e_blk, &g.blk_nz, -(K_RF as i32)))
    }

    /// `HN0`: `x_op_final = RNE(normed_final / 2^sh0)` on `2^-op_frac_f`
    /// within `Qcap0`; returns the operand and `op_frac_f`.
    fn hn0(&mut self, normed_final: &[i64], f: i32) -> Result<(Vec<i64>, i32), B3Error> {
        let (sh0, op_frac_f, cap0) = hn0_params(f).map_err(|r| refused("HN0", r))?;
        self.st.head_f = Some(f);
        let mut out = Vec::with_capacity(normed_final.len());
        for &x in normed_final {
            let w = fixed_rne(x as i128, sh0);
            if !q_bound_ok(w.q, w.q_lsb, cap0, 24, true) {
                return Err(refused("HN0", B3Refusal::HeadOpRange));
            }
            self.st.n_fixed += 1;
            if self.opts.check {
                check_hn0(&w, f, Knobs::SPEC).map_err(|r| refused("HN0", r))?;
                self.st.n_checks += 1;
            }
            let q = gl::to_i64(w.q);
            self.st.max_abs_x_op_final = self.st.max_abs_x_op_final.max(q.unsigned_abs());
            out.push(q);
        }
        Ok((out, op_frac_f))
    }
}

fn row_grid(e_blk: &[i32], rows: usize, nt: usize, off: i32) -> Vec<i32> {
    (0..rows * nt).map(|i| e_blk[(i / nt) / BLOCK] + off).collect()
}

fn col_grid(e_blk: &[i32], rows: usize, off: i32) -> Vec<i32> {
    let nt = e_blk.len();
    (0..rows * nt).map(|i| e_blk[i % nt] + off).collect()
}

fn fixed_grid(rows: usize, nt: usize, g: i32) -> Vec<i32> {
    vec![g; rows * nt]
}

#[allow(clippy::too_many_arguments)]
fn cast_rows(cx: &mut Ctx, site: &str, w: Vec<i64>, rows: usize, k: usize, tile: usize, grid: Vec<i32>, b_bits: u32) -> Result<CastWitness, B3Error> {
    let group = (0..rows as u32).collect();
    cx.cast(site, CastIn { w, rows, k, tile, grid, group, n_groups: rows, b_bits })
}

#[allow(clippy::too_many_arguments)]
fn cast_one(cx: &mut Ctx, site: &str, w: Vec<i64>, rows: usize, k: usize, tile: usize, grid: Vec<i32>, b_bits: u32) -> Result<CastWitness, B3Error> {
    cx.cast(site, CastIn { w, rows, k, tile, grid, group: vec![0; rows], n_groups: 1, b_bits })
}

fn dgrad_leg(params: LegParams, rows: usize, cols: usize, n: Vec<i64>, a: &CastWitness, b_floor: i32) -> LegIn {
    LegIn {
        params,
        rows,
        cols,
        n: n.into_iter().map(i128::from).collect(),
        e_in: a.floor_rows().iter().map(|&f| f + b_floor - 18).collect(),
        row_nz_in: a.row_nz_rows(),
    }
}

fn blk_leg(params: LegParams, rows: usize, cols: usize, n: Vec<i128>, e_blk: &[i32], blk_nz: &[u8], off: i32) -> LegIn {
    LegIn {
        params,
        rows,
        cols,
        n,
        e_in: (0..rows).map(|r| e_blk[r / BLOCK] + off).collect(),
        row_nz_in: (0..rows).map(|r| blk_nz[r / BLOCK]).collect(),
    }
}

/// `g[j] cos[j] + g[p] sin[p]` with `p` the pair of `j`; `sin` carries the
/// rotation sign (for `rot_half`, negative on the first half of each head).
fn rope_vjp(g: &[i64], rows: usize, dh: usize, cos: &[i64], sin: &[i64], pairing: RopePairing) -> Vec<i64> {
    let pr = |j: usize| match pairing {
        RopePairing::Adjacent => j ^ 1,
        RopePairing::Half => (j + dh / 2) % dh,
    };
    (0..rows * dh)
        .map(|i| {
            let (t, j) = (i / dh, i % dh);
            let p = pr(j);
            g[i] * cos[t * dh + j] + g[t * dh + p] * sin[t * dh + p]
        })
        .collect()
}

fn finish(cx: &mut Ctx, name: String, rows: usize, cols: usize, n: Vec<i64>, kind: EgKind, leg_b: Option<(Vec<i64>, EgKind)>) -> Result<GradTensor, B3Error> {
    let e_g = kind.eval();
    if e_g.len() != rows * cols || n.len() != rows * cols {
        return Err(B3Error::Shape("grad tensor"));
    }
    if cx.opts.check {
        check_col_eg(&e_g, &kind, Knobs::SPEC).map_err(|r| refused(&name, r))?;
    }
    let leg_b = match leg_b {
        Some((nb, kb)) => {
            let e = kb.eval();
            if e.len() != n.len() || nb.len() != n.len() {
                return Err(B3Error::Shape("grad leg"));
            }
            if cx.opts.check {
                check_col_eg(&e, &kb, Knobs::SPEC).map_err(|r| refused(&name, r))?;
            }
            Some(GradLeg { n: nb, e_g: e, kind: kb })
        }
        None => None,
    };
    let mut fp32 = Vec::with_capacity(n.len());
    for i in 0..n.len() {
        let a = check_castin(gl::from_i64(n[i]), e_g[i]).map_err(|r| refused(&name, r))?;
        let w = match &leg_b {
            Some(lb) => {
                let b = check_castin(gl::from_i64(lb.n[i]), lb.e_g[i]).map_err(|r| refused(&name, r))?;
                fp32_rne_ref::add(a, b).map_err(|_| B3Error::Internal("fp32 add"))?
            }
            None => a,
        };
        fp32.push(w);
    }
    Ok(GradTensor { name, rows, cols, n, e_g, kind, leg_b, fp32 })
}

/// A gain as FP32 words (through the gain normalizer) or resolved.
#[derive(Clone, Copy)]
enum GainSrc<'b> {
    Words(&'b [u32]),
    Resolved(&'b (Vec<i64>, i32)),
}

/// `N3b`, `N14b`, `HN1b`: `g_pre = RNE(g_n * gamma_int / 2^sh)` on the
/// grid `e_blk_gn + e_gamma` (1 limb, block-constant `e_in`).
fn gain_vjp(cx: &mut Ctx, site: &str, g: &Bn, rows: usize, cols: usize, src: GainSrc) -> Result<(Bn, Vec<(i64, i32)>), B3Error> {
    let (gam, e_gamma, pairs) = match src {
        GainSrc::Words(words) => cx.gamma(&format!("{site}.gamma"), words)?,
        GainSrc::Resolved((gi, e)) => (gi.clone(), *e, Vec::new()),
    };
    if cx.opts.mutant_skip_gamma {
        return Ok((g.clone(), pairs));
    }
    let n: Vec<i128> = (0..rows * cols).map(|i| g.q[i] as i128 * gam[i % cols] as i128).collect();
    let leg = blk_leg(LegParams::L1, rows, cols, n, &g.e_blk, &g.blk_nz, e_gamma);
    Ok((Bn::of(&cx.norm(site, W_Q_SOLO, BLOCK, vec![leg])?), pairs))
}

struct HeadOut {
    gx_l: Bn,
    final_norm: GradTensor,
    du: Vec<i64>,
    du_kind: EgKind,
    pairs: Vec<(i64, i32)>,
    emb_st: Option<i32>,
}

/// The E4M3 view of an FP32 weight under the recipe's scale rule.
fn weight_view(recipe: RecipeVer, w: &[u32], rows: usize, cols: usize) -> Result<WeightView, B3Error> {
    match recipe {
        RecipeVer::V2_2 => WeightView::from_fp32(w, rows, cols),
        RecipeVer::V2_6 => WeightView::from_fp32_per_tensor(w, rows, cols),
    }
}

fn frozen_slot(cx: &mut Ctx, name: String, d: usize) -> Result<GradTensor, B3Error> {
    finish(cx, name, 1, d, vec![0; d], EgKind::Frozen { len: d }, None)
}

fn head_bwd(cx: &mut Ctx, w: &FwdWitness) -> Result<HeadOut, B3Error> {
    let Dims { s, d, v, .. } = w.dims;
    let nb = s / BLOCK;
    let g = w.grids;
    let keep = row_mask(&w.loss_mask);
    let cs = ce_scale(keep.iter().filter(|&&m| m).count() as u64)?;
    let rv = cx.rv;
    let vw = match rv {
        Some(r) => r.emb.clone(),
        None => weight_view(cx.opts.recipe, &w.emb, v, d)?,
    };
    let mut dl = vec![0i64; s * v];
    for r in 0..s {
        if let Some(rp) = rv {
            if keep[r] {
                let t = w.tokens[r + 1] as usize;
                for c in 0..v {
                    let p = rp.ce_p[r * v + c] as i64;
                    dl[r * v + c] = cs.mant as i64 * (p - if c == t { 1 << P_FRAC } else { 0 });
                }
            }
            continue;
        }
        let row = &w.ce_exp[r * v..(r + 1) * v];
        let den: u64 = row.iter().sum();
        if den == 0 || den > CE_EXP_CFG.d_max(v) {
            return Err(B3Error::Domain { what: "ce denominator", value: den as i128 });
        }
        let inv = gl::inv(den).ok_or(B3Error::Internal("ce inverse"))?;
        let tgt = if keep[r] { Some(w.tokens[r + 1] as usize) } else { None };
        for c in 0..v {
            let p = cx.div("H1", row[c], den, Some(inv), 5)? as i64;
            if let Some(t) = tgt {
                dl[r * v + c] = cs.mant as i64 * (p - if c == t { 1 << P_FRAC } else { 0 });
            }
        }
    }
    let g_dl = -(P_FRAC as i32) - cs.shift as i32;
    let ch2 = cast_rows(cx, "H2", dl.clone(), s, v, TILE, fixed_grid(s, v / TILE, g_dl), 48)?;
    let nh1 = cx.gemm("HN1", &ch2.scaled(), &vw.scaled_t(), s, d, v)?;
    let gnf = Bn::of(&cx.norm("HN1", W_Q_SOLO, BLOCK, vec![dgrad_leg(LegParams::L3, s, d, nh1, &ch2, vw.w_floor)])?);
    let ch3 = cast_rows(cx, "H3", transpose(&dl, s, v), v, s, TILE, fixed_grid(v, nb, g_dl), 48)?;
    let x_op = match cx.opts.recipe {
        RecipeVer::V2_2 => None,
        RecipeVer::V2_6 => Some(cx.hn0(&w.normed_final, w.final_frac)?),
    };
    let ch4 = match &x_op {
        None => cast_rows(cx, "H4", transpose(&w.nf, s, d), d, s, TILE, fixed_grid(d, nb, g.nf), 24)?,
        Some((xo, opf)) => cast_rows(cx, "H4", transpose(xo, s, d), d, s, TILE, fixed_grid(d, nb, -opf), 24)?,
    };
    let du = cx.gemm("g_dU", &ch3.scaled(), &ch4.scaled(), v, d, s)?;
    let du_kind = EgKind::Outer { a: ch3.floor_rows(), b: ch4.floor_rows() };
    let (final_norm, gpre, pairs) = if cx.opts.recipe.frozen_gains() {
        (frozen_slot(cx, "final_norm".into(), d)?, gnf, Vec::new())
    } else {
        let ch5 = cast_rows(cx, "H5", transpose(&gnf.q, s, d), d, s, TILE, col_grid(&gnf.e_blk, d, 0), 24)?;
        let (pre, pre_g) = if cx.opts.mutant_post_gain { (&w.nf, g.nf) } else { (&w.x_pre_fin, PRE_GRID) };
        let ch7 = cast_rows(cx, "H7", transpose(pre, s, d), d, s, TILE, fixed_grid(d, nb, pre_g), 24)?;
        let gfn = cx.col_dot("g_final_norm", &ch5.scaled(), &ch7.scaled(), d, s)?;
        let fn_kind = EgKind::Diag { a: ch5.floor_rows(), b: ch7.floor_rows() };
        let final_norm = finish(cx, "final_norm".into(), 1, d, gfn, fn_kind, None)?;
        let src = rv.map_or(GainSrc::Words(&w.gamma_final), |r| GainSrc::Resolved(&r.gamma_final));
        let (gpre, pairs) = gain_vjp(cx, "HN1b", &gnf, s, d, src)?;
        (final_norm, gpre, pairs)
    };
    let nh2 = match &x_op {
        None => cx.drms("HN2", &gpre, &w.x_pre_fin, &w.u_fin, s, d, w.dims.sh_d())?,
        Some((xo, opf)) => cx.drms_op("HN2", &gpre, xo, *opf, &w.u_fin, s, d)?,
    };
    let gx_l = Bn::of(&cx.norm("HN2", W_Q_SOLO, BLOCK, vec![nh2])?);
    let emb_st = match cx.opts.recipe {
        RecipeVer::V2_2 => None,
        RecipeVer::V2_6 => Some(tensor_st(&vw).map_err(|r| refused("embedding", r))?),
    };
    Ok(HeadOut { gx_l, final_norm, du, du_kind, pairs, emb_st })
}

const LAYER_NAMES: [&str; 9] = ["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down", "attn_norm", "mlp_norm"];

fn wq_for(legs: usize) -> u32 {
    match legs {
        1 => W_Q_SOLO,
        2 => W_Q_PAIR,
        _ => W_Q_MULTI,
    }
}

type LayerOut = (Bn, Vec<GradTensor>, Vec<(i64, i32)>, Vec<i32>);

fn layer_bwd(cx: &mut Ctx, w: &FwdWitness, l: usize, gout: Bn) -> Result<LayerOut, B3Error> {
    use LegParams as LP;
    let Dims { s, d, f, h, kv, dh, .. } = w.dims;
    let (hd, kvd, nb, grp) = (h * dh, kv * dh, s / BLOCK, h / kv);
    let lf = &w.layers[l];
    let g = w.grids;
    let sh_d = w.dims.sh_d();
    let st = |x: &str| format!("l{l}.{x}");
    let rl = cx.rv.map(|r| &r.layers[l]);
    let rc = cx.opts.recipe;
    let fr = w.op_fracs.get(l).copied().unwrap_or_default();
    let (grid_normed, grid_n1) = match rc {
        RecipeVer::V2_2 => (g.normed, g.n1),
        RecipeVer::V2_6 => (-fr.normed, -fr.n1),
    };
    let [vq, vk, vv, vo, vg, vu, vd] = match rl {
        Some(r) => r.views.clone(),
        None => [
            weight_view(rc, &lf.wq, hd, d)?,
            weight_view(rc, &lf.wk, kvd, d)?,
            weight_view(rc, &lf.wv, kvd, d)?,
            weight_view(rc, &lf.wo, d, hd)?,
            weight_view(rc, &lf.wg, f, d)?,
            weight_view(rc, &lf.wu, f, d)?,
            weight_view(rc, &lf.wd, d, f)?,
        ],
    };
    // MLP dgrad: N1, (v2.6) N1b on gs = gh up, then the SwiGLU VJP into N2 + N3.
    let c1 = cast_rows(cx, &st("L1"), gout.q.clone(), s, d, TILE, row_grid(&gout.e_blk, s, d / TILE, 0), 24)?;
    let n1 = cx.gemm(&st("N1"), &c1.scaled(), &vd.scaled_t(), s, f, d)?;
    let gh = Bn::of(&cx.norm(&st("N1"), W_Q_SOLO, BLOCK, vec![dgrad_leg(LP::L2, s, f, n1, &c1, vd.w_floor)])?);
    let (ga, ga_blk, ga_off) = match rc {
        RecipeVer::V2_2 => {
            bounded(&lf.up, 24, "up above 2^24")?;
            let ga = (0..s * f).map(|i| gh.q[i] * lf.up[i] * lf.silu_p[i]).collect::<Vec<i64>>();
            (ga, gh.e_blk.clone(), g.up + SILU_GRID)
        }
        RecipeVer::V2_6 => {
            let lo: Vec<u64> = lf.up.iter().map(|&x| up_lo(x)).collect();
            check_up_range(&lf.up, &lo, Knobs::SPEC).map_err(|r| refused(&st("N1b"), r))?;
            if cx.opts.check {
                cx.st.n_checks += 1;
            }
            let top = lf.up.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
            cx.st.max_up_bits = cx.st.max_up_bits.max(64 - top.leading_zeros());
            let n: Vec<i128> = (0..s * f).map(|i| gh.q[i] as i128 * lf.up[i] as i128).collect();
            let leg = blk_leg(LP::L2, s, f, n, &gh.e_blk, &gh.blk_nz, -fr.up);
            let gs = Bn::of(&cx.norm(&st("N1b"), W_Q_SOLO, BLOCK, vec![leg])?);
            ((0..s * f).map(|i| gs.q[i] * lf.silu_p[i]).collect(), gs.e_blk, SILU_GRID)
        }
    };
    let gb: Vec<i64> = (0..s * f).map(|i| gh.q[i] * lf.silu[i]).collect();
    let gb_off = SILU_GRID;
    let c3 = cast_rows(cx, &st("L3"), ga.clone(), s, f, TILE, row_grid(&ga_blk, s, f / TILE, ga_off), 48)?;
    let c5 = cast_rows(cx, &st("L5"), gb.clone(), s, f, TILE, row_grid(&gh.e_blk, s, f / TILE, gb_off), 48)?;
    let n2 = cx.gemm(&st("N2"), &c3.scaled(), &vg.scaled_t(), s, d, f)?;
    let n3 = cx.gemm(&st("N3"), &c5.scaled(), &vu.scaled_t(), s, d, f)?;
    let legs = vec![dgrad_leg(LP::L2, s, d, n2, &c3, vg.w_floor), dgrad_leg(LP::L2, s, d, n3, &c5, vu.w_floor)];
    let gn = Bn::of(&cx.norm(&st("N2+N3"), W_Q_PAIR, BLOCK, legs)?);

    // MLP wgrads.
    let c2 = cast_rows(cx, &st("L2"), transpose(&gout.q, s, d), d, s, TILE, col_grid(&gout.e_blk, d, 0), 24)?;
    let c23 = cast_rows(cx, &st("L23"), transpose(&lf.h_op, s, f), f, s, TILE, fixed_grid(f, nb, g.h), 24)?;
    let g_down = cx.gemm(&st("g_down"), &c2.scaled(), &c23.scaled(), d, f, s)?;
    let c4 = cast_rows(cx, &st("L4"), transpose(&ga, s, f), f, s, TILE, col_grid(&ga_blk, f, ga_off), 48)?;
    let c6 = cast_rows(cx, &st("L6"), transpose(&gb, s, f), f, s, TILE, col_grid(&gh.e_blk, f, gb_off), 48)?;
    let c24 = cast_rows(cx, &st("L24"), transpose(&lf.normed, s, d), d, s, TILE, fixed_grid(d, nb, grid_normed), 24)?;
    let c24s = c24.scaled();
    let g_gate = cx.gemm(&st("g_gate"), &c4.scaled(), &c24s, f, d, s)?;
    let g_up = cx.gemm(&st("g_up"), &c6.scaled(), &c24s, f, d, s)?;

    // MLP gain, gain VJP (v2.2), RMSNorm VJP and the residual.
    let frozen = rc.frozen_gains();
    let (mlp_norm, gpre_m, gains_m) = if frozen {
        (frozen_slot(cx, format!("l{l}.{}", LAYER_NAMES[8]), d)?, gn, Vec::new())
    } else {
        let c7 = cast_rows(cx, &st("L7"), transpose(&gn.q, s, d), d, s, TILE, col_grid(&gn.e_blk, d, 0), 24)?;
        let (pre, pre_g) = if cx.opts.mutant_post_gain { (&lf.normed, g.normed) } else { (&lf.x_pre_mlp, PRE_GRID) };
        let c30 = cast_rows(cx, &st("L30"), transpose(pre, s, d), d, s, TILE, fixed_grid(d, nb, pre_g), 24)?;
        let g_mn = cx.col_dot(&st("g_mlp_norm"), &c7.scaled(), &c30.scaled(), d, s)?;
        let kind = EgKind::Diag { a: c7.floor_rows(), b: c30.floor_rows() };
        let t = finish(cx, format!("l{l}.{}", LAYER_NAMES[8]), 1, d, g_mn, kind, None)?;
        let src = rl.map_or(GainSrc::Words(&lf.gamma_mlp), |r| GainSrc::Resolved(&r.gamma_mlp));
        let (gpre_m, gains_m) = gain_vjp(cx, &st("N3b"), &gn, s, d, src)?;
        (t, gpre_m, gains_m)
    };
    let n4 = match rc {
        RecipeVer::V2_2 => cx.drms(&st("N4"), &gpre_m, &lf.x_pre_mlp, &lf.u_mlp, s, d, sh_d)?,
        RecipeVer::V2_6 => cx.drms_op(&st("N4"), &gpre_m, &lf.normed, fr.normed, &lf.u_mlp, s, d)?,
    };
    let n5 = blk_leg(LP::RES, s, d, gout.q.iter().map(|&x| x as i128).collect(), &gout.e_blk, &gout.blk_nz, 0);
    let gattn = Bn::of(&cx.norm(&st("N4+N5"), W_Q_PAIR, BLOCK, vec![n4, n5])?);

    // Attention output projection.
    let c8 = cast_rows(cx, &st("L8"), gattn.q.clone(), s, d, TILE, row_grid(&gattn.e_blk, s, d / TILE, 0), 24)?;
    let n6 = cx.gemm(&st("N6"), &c8.scaled(), &vo.scaled_t(), s, hd, d)?;
    let gavn = cx.norm(&st("N6"), W_Q_SOLO, BLOCK, vec![dgrad_leg(LP::L2, s, hd, n6, &c8, vo.w_floor)])?;
    let gavn_q = gavn.legs[0].q_int();
    let c9 = cast_rows(cx, &st("L9"), transpose(&gattn.q, s, d), d, s, TILE, col_grid(&gattn.e_blk, d, 0), 24)?;
    let c25 = cast_rows(cx, &st("L25"), transpose(&lf.av, s, hd), hd, s, TILE, fixed_grid(hd, nb, g.av), 48)?;
    let g_o = cx.gemm(&st("g_o"), &c9.scaled(), &c25.scaled(), d, hd, s)?;

    // Per KV head: V (1x64, head floor) and K^T (tiles along tokens).
    let mut c29 = Vec::with_capacity(kv);
    let mut c27 = Vec::with_capacity(kv);
    for j in 0..kv {
        let vj = take_cols(&lf.v, s, kvd, j * dh, dh);
        c29.push(cast_one(cx, &st("L29"), vj, s, dh, HEAD_TILE, fixed_grid(s, 1, g.v), 24)?);
        let kj = take_cols(&lf.k_rot, s, kvd, j * dh, dh);
        c27.push(cast_one(cx, &st("L27"), transpose(&kj, s, dh), dh, s, TILE, fixed_grid(dh, nb, g.k), 24)?);
    }

    // N7 and N9: one e_blk[b_s] over all query heads, legs not summed.
    let mut n7_legs = Vec::with_capacity(h);
    for hh in 0..h {
        let j = hh / grp;
        let gavn_h = take_cols(&gavn_q, s, hd, hh * dh, dh);
        let c10 = cast_rows(cx, &st("L10"), gavn_h, s, dh, HEAD_TILE, row_grid(&gavn.e_blk, s, 1, 0), 24)?;
        let n7 = cx.gemm(&st("N7"), &c10.scaled(), &c29[j].scaled(), s, s, dh)?;
        n7_legs.push(dgrad_leg(LP::L2, s, s, n7, &c10, c29[j].e_floor[0]));
    }
    let gp = cx.norm(&st("N7"), W_Q_SOLO, BLOCK, n7_legs)?;

    // Per query head: softmax VJP (L12, N8), the N9 leg, and the K, V legs.
    let mut dk_legs: Vec<Vec<LegIn>> = (0..kv).map(|_| Vec::new()).collect();
    let mut dv_legs: Vec<Vec<LegIn>> = (0..kv).map(|_| Vec::new()).collect();
    let mut n9_legs = Vec::with_capacity(h);
    for hh in 0..h {
        let j = hh / grp;
        let gavn_h = take_cols(&gavn_q, s, hd, hh * dh, dh);
        let gp_q = gp.legs[hh].q_int();
        let mut ph = vec![0i64; s * s];
        let mut gsc = vec![0i64; s * s];
        for q in 0..s {
            let mut sum_p = 0u64;
            match rl {
                Some(r) => {
                    for kk in 0..=q {
                        let p = r.p_h[(hh * s + q) * s + kk];
                        ph[q * s + kk] = p as i64;
                        sum_p += p;
                    }
                }
                None => {
                    let row = &lf.v_exp[(hh * s + q) * s..(hh * s + q) * s + q + 1];
                    let den: u64 = row.iter().sum();
                    for kk in 0..=q {
                        let p = cx.div(&st("L12"), row[kk], den, None, 9)?;
                        ph[q * s + kk] = p as i64;
                        sum_p += p;
                    }
                }
            }
            if sum_p > 1 << P_FRAC {
                cx.st.cnt_sum_ph_gt_2p24 += 1;
            }
            let x: i128 = (0..=q).map(|kk| gp_q[q * s + kk] as i128 * ph[q * s + kk] as i128).sum();
            let dsm = cx.fixed(&st("N8"), x, P_FRAC, Some(N8_QCAP))?;
            for kk in 0..=q {
                gsc[q * s + kk] = ph[q * s + kk] * (gp_q[q * s + kk] - dsm);
            }
        }
        let c14 = cast_rows(cx, &st("L14"), gsc.clone(), s, s, TILE, row_grid(&gp.e_blk, s, s / TILE, -27), 48)?;
        let n9 = cx.gemm(&st("N9"), &c14.scaled(), &c27[j].scaled(), s, dh, s)?;
        n9_legs.push(dgrad_leg(LP::L3, s, dh, n9, &c14, c27[j].e_floor[0]));
        let c15 = cast_rows(cx, &st("L15"), transpose(&gsc, s, s), s, s, TILE, col_grid(&gp.e_blk, s, -27), 48)?;
        let qh = take_cols(&lf.q_rot, s, hd, hh * dh, dh);
        let c28 = cast_one(cx, &st("L28"), transpose(&qh, s, dh), dh, s, TILE, fixed_grid(dh, nb, g.q), 24)?;
        let n10 = cx.gemm(&st("N10"), &c15.scaled(), &c28.scaled(), s, dh, s)?;
        dk_legs[j].push(dgrad_leg(LP::L3, s, dh, n10, &c15, c28.e_floor[0]));
        let c11 = cast_one(cx, &st("L11"), transpose(&gavn_h, s, dh), dh, s, TILE, col_grid(&gavn.e_blk, dh, 0), 24)?;
        let c13 = cast_rows(cx, &st("L13"), transpose(&ph, s, s), s, s, TILE, fixed_grid(s, nb, -(P_FRAC as i32)), 24)?;
        let n11 = cx.gemm(&st("N11"), &c13.scaled(), &c11.scaled(), s, dh, s)?;
        dv_legs[j].push(dgrad_leg(LP::L3, s, dh, n11, &c13, c11.e_floor[0]));
    }
    let gqr = cx.norm(&st("N9"), W_Q_SOLO, BLOCK, n9_legs)?;
    let mut gk = Vec::with_capacity(kv);
    let mut gvg = Vec::with_capacity(kv);
    for j in 0..kv {
        let lk = std::mem::take(&mut dk_legs[j]);
        let lv = std::mem::take(&mut dv_legs[j]);
        gk.push(cx.norm(&st("N10"), wq_for(lk.len()), BLOCK, lk)?);
        gvg.push(cx.norm(&st("N11"), wq_for(lv.len()), BLOCK, lv)?);
    }

    // RoPE VJP, then the QKV dgrads into one 3-way group.
    let mut gqp = vec![0i64; s * hd];
    let mut grid16 = vec![0i32; s * h];
    for (hh, gq) in gqr.legs.iter().enumerate() {
        let r = rope_vjp(&gq.q_int(), s, dh, &w.rope_cos, &w.rope_sin, w.rope_pairing);
        for t in 0..s {
            gqp[t * hd + hh * dh..t * hd + (hh + 1) * dh].copy_from_slice(&r[t * dh..(t + 1) * dh]);
            grid16[t * h + hh] = gqr.e_blk[t / BLOCK] + g.rope;
        }
    }
    let mut gkp = vec![0i64; s * kvd];
    let mut gv = vec![0i64; s * kvd];
    let mut grid18 = vec![0i32; s * kv];
    let mut grid20 = vec![0i32; s * kv];
    for j in 0..kv {
        let r = rope_vjp(&gk[j].sum_q(), s, dh, &w.rope_cos, &w.rope_sin, w.rope_pairing);
        let vq_j = gvg[j].sum_q();
        for t in 0..s {
            gkp[t * kvd + j * dh..t * kvd + (j + 1) * dh].copy_from_slice(&r[t * dh..(t + 1) * dh]);
            gv[t * kvd + j * dh..t * kvd + (j + 1) * dh].copy_from_slice(&vq_j[t * dh..(t + 1) * dh]);
            grid18[t * kv + j] = gk[j].e_blk[t / BLOCK] + g.rope;
            grid20[t * kv + j] = gvg[j].e_blk[t / BLOCK];
        }
    }
    let c16 = cast_rows(cx, &st("L16"), gqp.clone(), s, hd, HEAD_TILE, grid16, 48)?;
    let c18 = cast_rows(cx, &st("L18"), gkp.clone(), s, kvd, HEAD_TILE, grid18, 48)?;
    let c20 = cast_rows(cx, &st("L20"), gv.clone(), s, kvd, HEAD_TILE, grid20, 24)?;
    let n12 = cx.gemm(&st("N12"), &c16.scaled(), &vq.scaled_t(), s, d, hd)?;
    let n13 = cx.gemm(&st("N13"), &c18.scaled(), &vk.scaled_t(), s, d, kvd)?;
    let n14 = cx.gemm(&st("N14"), &c20.scaled(), &vv.scaled_t(), s, d, kvd)?;
    let legs = vec![
        dgrad_leg(LP::L2, s, d, n12, &c16, vq.w_floor),
        dgrad_leg(LP::L2, s, d, n13, &c18, vk.w_floor),
        dgrad_leg(LP::L2, s, d, n14, &c20, vv.w_floor),
    ];
    let gn1 = Bn::of(&cx.norm(&st("N12+N13+N14"), W_Q_MULTI, BLOCK, legs)?);

    // QKV wgrads (transposed casts, tiles along tokens).
    let head_grid = |rows: usize, e: &dyn Fn(usize, usize) -> i32| -> Vec<i32> {
        (0..rows * nb).map(|i| e(i / nb, i % nb)).collect()
    };
    let grid17 = head_grid(hd, &|_, t| gqr.e_blk[t] + g.rope);
    let grid19 = head_grid(kvd, &|r, t| gk[r / dh].e_blk[t] + g.rope);
    let grid21 = head_grid(kvd, &|r, t| gvg[r / dh].e_blk[t]);
    let c17 = cast_rows(cx, &st("L17"), transpose(&gqp, s, hd), hd, s, TILE, grid17, 48)?;
    let c26 = cast_rows(cx, &st("L26"), transpose(&lf.n1, s, d), d, s, TILE, fixed_grid(d, nb, grid_n1), 24)?;
    let c26s = c26.scaled();
    let g_q = cx.gemm(&st("g_q"), &c17.scaled(), &c26s, hd, d, s)?;
    let c19 = cast_rows(cx, &st("L19"), transpose(&gkp, s, kvd), kvd, s, TILE, grid19, 48)?;
    let g_k = cx.gemm(&st("g_k"), &c19.scaled(), &c26s, kvd, d, s)?;
    let c21 = cast_rows(cx, &st("L21"), transpose(&gv, s, kvd), kvd, s, TILE, grid21, 24)?;
    let g_v = cx.gemm(&st("g_v"), &c21.scaled(), &c26s, kvd, d, s)?;

    // Attention gain, gain VJP (v2.2), RMSNorm VJP and the residual.
    let (attn_norm, gpre_a, gains_a) = if frozen {
        (frozen_slot(cx, format!("l{l}.{}", LAYER_NAMES[7]), d)?, gn1, Vec::new())
    } else {
        let c22 = cast_rows(cx, &st("L22"), transpose(&gn1.q, s, d), d, s, TILE, col_grid(&gn1.e_blk, d, 0), 24)?;
        let (pre, pre_g) = if cx.opts.mutant_post_gain { (&lf.n1, g.n1) } else { (&lf.x_pre_attn, PRE_GRID) };
        let c31 = cast_rows(cx, &st("L31"), transpose(pre, s, d), d, s, TILE, fixed_grid(d, nb, pre_g), 24)?;
        let g_an = cx.col_dot(&st("g_attn_norm"), &c22.scaled(), &c31.scaled(), d, s)?;
        let kind = EgKind::Diag { a: c22.floor_rows(), b: c31.floor_rows() };
        let t = finish(cx, format!("l{l}.{}", LAYER_NAMES[7]), 1, d, g_an, kind, None)?;
        let src = rl.map_or(GainSrc::Words(&lf.gamma_attn), |r| GainSrc::Resolved(&r.gamma_attn));
        let (gpre_a, gains_a) = gain_vjp(cx, &st("N14b"), &gn1, s, d, src)?;
        (t, gpre_a, gains_a)
    };
    let n15 = match rc {
        RecipeVer::V2_2 => cx.drms(&st("N15"), &gpre_a, &lf.x_pre_attn, &lf.u_attn, s, d, sh_d)?,
        RecipeVer::V2_6 => cx.drms_op(&st("N15"), &gpre_a, &lf.n1, fr.n1, &lf.u_attn, s, d)?,
    };
    let n16 = blk_leg(LP::RES, s, d, gattn.q.iter().map(|&x| x as i128).collect(), &gattn.e_blk, &gattn.blk_nz, 0);
    let gx = Bn::of(&cx.norm(&st("N15+N16"), W_Q_PAIR, BLOCK, vec![n15, n16])?);

    let nm = |i: usize| format!("l{l}.{}", LAYER_NAMES[i]);
    let outer = |a: &CastWitness, b: &CastWitness| EgKind::Outer { a: a.floor_rows(), b: b.floor_rows() };
    let tensors = vec![
        finish(cx, nm(0), hd, d, g_q, outer(&c17, &c26), None)?,
        finish(cx, nm(1), kvd, d, g_k, outer(&c19, &c26), None)?,
        finish(cx, nm(2), kvd, d, g_v, outer(&c21, &c26), None)?,
        finish(cx, nm(3), d, hd, g_o, outer(&c9, &c25), None)?,
        finish(cx, nm(4), f, d, g_gate, outer(&c4, &c24), None)?,
        finish(cx, nm(5), f, d, g_up, outer(&c6, &c24), None)?,
        finish(cx, nm(6), d, f, g_down, outer(&c2, &c23), None)?,
        attn_norm,
        mlp_norm,
    ];
    let mut gains = gains_a;
    gains.extend(gains_m);
    let s_t = match rc {
        RecipeVer::V2_2 => Vec::new(),
        RecipeVer::V2_6 => [&vq, &vk, &vv, &vo, &vg, &vu, &vd]
            .iter()
            .enumerate()
            .map(|(i, vw)| tensor_st(vw).map_err(|r| refused(&nm(i), r)))
            .collect::<Result<_, _>>()?,
    };
    Ok((gx, tensors, gains, s_t))
}

/// `H6` and the tied embedding: leg A is `g_dU`, leg B the scatter of the
/// cast `grad_x0^T` by token (`e_G = a_floor_x0[c] - 9`).
fn embed_tensor(cx: &mut Ctx, w: &FwdWitness, gx0: &Bn, du: Vec<i64>, du_kind: EgKind) -> Result<GradTensor, B3Error> {
    let Dims { s, d, v, .. } = w.dims;
    let ch6 = cast_rows(cx, "H6", transpose(&gx0.q, s, d), d, s, TILE, col_grid(&gx0.e_blk, d, 0), 24)?;
    let sc = ch6.scaled();
    let mut scat = vec![0i64; v * d];
    for (p, &t) in w.tokens.iter().enumerate() {
        for c in 0..d {
            scat[t as usize * d + c] += sc[c * s + p] as i64;
        }
    }
    cx.bound("H6", &scat)?;
    if cx.opts.check {
        let (rv, rc) = (rand_fe(&mut cx.rng, v), rand_fe(&mut cx.rng, d));
        let mut lhs = 0u64;
        for t in 0..v {
            let row = (0..d).fold(0u64, |a, c| gl::add(a, gl::mul(rc[c], gl::from_i64(scat[t * d + c]))));
            lhs = gl::add(lhs, gl::mul(rv[t], row));
        }
        let mut rhs = 0u64;
        for (p, &t) in w.tokens.iter().enumerate() {
            let col = (0..d).fold(0u64, |a, c| gl::add(a, gl::mul(rc[c], gl::from_i64(sc[c * s + p] as i64))));
            rhs = gl::add(rhs, gl::mul(rv[t as usize], col));
        }
        if lhs != rhs {
            return Err(refused("H6", B3Refusal::ScatterSum));
        }
        cx.st.n_checks += 1;
    }
    let kind_b = EgKind::Scatter { a: ch6.floor_rows(), rows: v };
    finish(cx, "embedding".into(), v, d, du, du_kind, Some((scat, kind_b)))
}

fn digest_tensors(ts: &[GradTensor]) -> (String, Vec<String>) {
    let mut all = Sha256::new();
    all.update(b"TV-B3-CORE-GRADS-v1");
    let mut per = Vec::with_capacity(ts.len());
    for t in ts {
        let mut buf = Vec::with_capacity(t.n.len() * 16 + 64);
        buf.extend_from_slice(t.name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(t.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(t.cols as u32).to_le_bytes());
        t.n.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes()));
        t.e_g.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes()));
        match &t.leg_b {
            Some(lb) => {
                buf.push(1);
                lb.n.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes()));
                lb.e_g.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes()));
            }
            None => buf.push(0),
        }
        t.fp32.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes()));
        per.push(hex(&sha256(&buf)));
        all.update(&buf);
    }
    (hex(&all.finalize()), per)
}

/// The B.3-Core backward on one forward witness: the head (H1, H2..H4, H6,
/// HN0, HN1, HN2), every layer from the top (L1..L29, N1..N16, N1b), and the
/// tied embedding; v2.2 adds the gain path (H5, H7, HN1b, L7, L22, L30, L31,
/// N3b, N14b) and drops N1b and HN0. Returns the 74 tensors (Nano), their
/// `e_G`, FP32 words and a SHA-256 over the canonical byte stream. Under
/// v2.6 every gain word must be `1.0` (`freeze_gamma_1_rec`).
pub fn run_b3_backward_on_fwd_witness(w: &FwdWitness, opts: RunOpts) -> Result<B3Output, B3Error> {
    fwd_witness_prelude(w, opts)?;
    run_backward(w, None, opts)
}

/// [`run_b3_backward_on_fwd_witness`] with the trace of every committed arm
/// input; the output is the same, bit for bit. v2.6 only.
pub fn run_b3_backward_traced(w: &FwdWitness, opts: RunOpts) -> Result<(B3Output, B3Trace), B3Error> {
    if opts.recipe != RecipeVer::V2_6 {
        return Err(B3Error::Shape("trace: v2.6 only"));
    }
    fwd_witness_prelude(w, opts)?;
    let mut rec = Recorder::default();
    let out = run_backward_with(w, None, opts, Some(&mut rec))?;
    let tr = B3Trace::assemble(w, &out, rec)?;
    Ok((out, tr))
}

fn fwd_witness_prelude(w: &FwdWitness, opts: RunOpts) -> Result<(), B3Error> {
    w.validate_for(opts.recipe)?;
    if opts.recipe.frozen_gains() {
        let mut words = w.layers.iter().flat_map(|l| l.gamma_attn.iter().chain(&l.gamma_mlp)).chain(&w.gamma_final);
        if let Some(&b) = words.find(|&&b| b != fp32_rne_ref::ONE) {
            return Err(B3Error::Domain { what: "gain word under frozen gamma = 1", value: b as i128 });
        }
    }
    Ok(())
}

/// The same backward from resolved sources (a twin fixture): the witness's
/// FP32 words, gain words and exp numerators are not read and may be empty.
/// Under v2.6 every resolved gain must equal 1 (`gamma_int 2^e_gamma`).
pub fn run_b3_backward_resolved(w: &FwdWitness, rv: &Resolved, opts: RunOpts) -> Result<B3Output, B3Error> {
    w.validate_acts_for(opts.recipe)?;
    rv.validate(w.dims)?;
    if opts.recipe.frozen_gains() {
        let unit = |(gi, e): &(Vec<i64>, i32)| (-62..=0).contains(e) && gi.iter().all(|&x| x == 1 << -e);
        if !rv.layers.iter().all(|l| unit(&l.gamma_attn) && unit(&l.gamma_mlp)) || !unit(&rv.gamma_final) {
            return Err(B3Error::Domain { what: "resolved gain under frozen gamma = 1", value: 0 });
        }
    }
    run_backward(w, Some(rv), opts)
}

/// The v2.6 statement inputs: every operand grid, `normed_final`, the
/// `LayerLeafFracs`, and `n1_op`, `normed_op` as E4M3 values.
fn v26_statement(w: &FwdWitness) -> Result<(), B3Error> {
    let Dims { s, d, layers, .. } = w.dims;
    need(w.op_fracs.len() == layers && w.normed_final.len() == s * d, "v2.6 statement")?;
    need(w.leaf_fracs.len() == 7 * layers + 1, "v2.6 LayerLeafFracs")?;
    for lf in &w.layers {
        if let Some(&x) = lf.n1.iter().chain(&lf.normed).find(|&&x| !is_e4m3_value(x)) {
            return Err(B3Error::Domain { what: "VJP operand not E4M3", value: x as i128 });
        }
    }
    Ok(())
}

fn run_backward(w: &FwdWitness, rv: Option<&Resolved>, opts: RunOpts) -> Result<B3Output, B3Error> {
    run_backward_with(w, rv, opts, None)
}

fn run_backward_with(w: &FwdWitness, rv: Option<&Resolved>, opts: RunOpts, rec: Option<&mut Recorder>) -> Result<B3Output, B3Error> {
    let dims = w.dims;
    let v26 = opts.recipe == RecipeVer::V2_6;
    if v26 {
        v26_statement(w)?;
    }
    let rng = SplitMix(0xB3C0_4E00_F4E1_7A15);
    let mut cx = Ctx { opts, st: B3Stats::default(), rng, rv, casts: Vec::new(), rec };
    let head = head_bwd(&mut cx, w)?;
    let mut per_layer: Vec<Option<(Vec<GradTensor>, Vec<(i64, i32)>, Vec<i32>)>> = (0..dims.layers).map(|_| None).collect();
    let mut gout = head.gx_l;
    for l in (0..dims.layers).rev() {
        let (gx, ts, gains, s_t) = layer_bwd(&mut cx, w, l, gout)?;
        per_layer[l] = Some((ts, gains, s_t));
        gout = gx;
    }
    let emb = embed_tensor(&mut cx, w, &gout, head.du, head.du_kind)?;
    let mut tensors = Vec::with_capacity(dims.n_tensors());
    let mut gain_pairs = Vec::with_capacity(dims.n_gains());
    let mut s_t = Vec::new();
    for pl in per_layer {
        let (ts, gains, st) = pl.ok_or(B3Error::Internal("layer missing"))?;
        tensors.extend(ts);
        gain_pairs.extend(gains);
        s_t.extend(st);
    }
    tensors.push(head.final_norm);
    tensors.push(emb);
    gain_pairs.extend(head.pairs);
    let st_pub = match head.emb_st {
        Some(e) if v26 => {
            s_t.push(e);
            let fr: Vec<[i32; 7]> =
                w.leaf_fracs[..7 * dims.layers].chunks(7).map(|c| c.try_into().expect("7 fracs")).collect();
            let ps = pub_st(&fr, w.leaf_fracs[7 * dims.layers], Knobs::SPEC).map_err(|r| refused("O_tail", r))?;
            check_st_leaf(&s_t, &ps).map_err(|r| refused("O_tail", r))?;
            ps
        }
        _ => Vec::new(),
    };
    let (digest, tensor_digests) = digest_tensors(&tensors);
    Ok(B3Output { tensors, digest, tensor_digests, gain_pairs, stats: cx.st, pub_st: st_pub, casts: cx.casts })
}

/// A JSON summary of one run for the twin check: recipe, digest, the
/// witness hash, every tensor's name, shape and SHA-256, `PubST` and the
/// v2.6 counters.
pub fn b3_digest_json(out: &B3Output, recipe: RecipeVer, witness_sha256: &str) -> String {
    let st = &out.stats;
    let tensors: Vec<String> = out
        .tensors
        .iter()
        .zip(&out.tensor_digests)
        .map(|(t, h)| format!("{{\"name\":\"{}\",\"rows\":{},\"cols\":{},\"sha256\":\"{h}\"}}", t.name, t.rows, t.cols))
        .collect();
    let pst: Vec<String> = out.pub_st.iter().map(|x| x.to_string()).collect();
    let (of_lo, of_hi) = st.op_frac_range.unwrap_or((0, 0));
    format!(
        "{{\"recipe\":\"{}\",\"digest\":\"{}\",\"witness_sha256\":\"{witness_sha256}\",\"n_tensors\":{},\"tensors\":[{}],\"pub_st\":[{}],\"counters\":{{\"max_n_bits\":{},\"max_up_bits\":{},\"op_frac_lo\":{of_lo},\"op_frac_hi\":{of_hi},\"head_f\":{},\"max_abs_x_op_final\":{},\"max_abs_d1\":{},\"cnt_xfl_tight\":{},\"cnt_gout_sh_gt_24\":{},\"cnt_n8_tie\":{},\"cnt_inactive_tiles\":{}}}}}",
        recipe.tag(),
        out.digest,
        out.tensors.len(),
        tensors.join(","),
        pst.join(","),
        st.max_n_bits,
        st.max_up_bits,
        st.head_f.unwrap_or(0),
        st.max_abs_x_op_final,
        st.max_abs_d1,
        st.cnt_xfl_tight,
        st.cnt_gout_sh_gt_24,
        st.cnt_n8_tie,
        st.cnt_inactive_tiles,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::recast_a11_ref;
    use B3Refusal as R;
    use LegParams as LP;

    const SEED: u64 = 0xB3_1B00_0001;
    const SPEC: Knobs = Knobs::SPEC;
    const PIN_MICRO_S1: &str = "6849f5ad8005cf43bfbb361aa7ffa79eb8f4d13c5444922bcd3d11606d6fe752";
    const PIN_MICRO_S2: &str = "bb3295af185a16bcf187b92fc612cf4e65876e495509692f103e1a3d91de5d4b";
    const PIN_NANO_S1: &str = "6334fff5ed91ba924f03df4d2a888873ee7a8aee03d0807207891f9f517f7c9b";
    const PIN_NANO_S2: &str = "b45f21ff84b2c574adf30177e7c0f54df12575e78a2375a6fe5bbe8753f040ba";
    const PIN_V26_MICRO_S1: &str = "ee6b7f377910e60dea651088b9d9ac0e5a8133afaae265e495a2eb38f1fbdc44";
    const PIN_V26_MICRO_S2: &str = "586e58a52e8e2a149e068fe2cfc14700c09887e81a8cdc6932d6bbf4db83200e";
    const PIN_V26_NANO_S1: &str = "9f399b53b58c41bfe98f1797923d8c44b9a0eea69a103b7bbbf38410a36556d4";
    const PIN_V26_NANO_S2: &str = "fc80582cc68ff622949bb8b63c9086ee7c6468048d27c715cce799884b933b2d";

    type Chk = Box<dyn Fn(Knobs) -> Result<(), B3Refusal>>;

    fn leg(params: LegParams, rows: usize, cols: usize, n: Vec<i128>, e_in: Vec<i32>) -> LegIn {
        let row_nz_in = (0..rows).map(|r| n[r * cols..(r + 1) * cols].iter().any(|&x| x != 0) as u8).collect();
        LegIn { params, rows, cols, n, e_in, row_nz_in }
    }

    /// The v2.4 block normalizer (Option (b) on).
    fn norm24(w_q: u32, block_rows: usize, legs: Vec<LegIn>) -> Result<NormGroup, B3Error> {
        normalize(w_q, block_rows, legs, true)
    }

    /// Every `e` in the range at which some tightness choice yields a witness
    /// the checker accepts (single block).
    fn accepted_es(legs: &[LegIn], w_q: u32, e_range: std::ops::RangeInclusive<i32>, k: Knobs) -> Vec<i32> {
        let (rows, cols) = (legs[0].rows, legs[0].cols);
        let mut choices = Vec::new();
        for m in 0..legs.len() {
            for s in 0..rows {
                choices.push(TightChoice::Case1 { leg: m, row: s });
                for col in 0..cols {
                    for edge in [false, true] {
                        choices.push(TightChoice::Case2 { leg: m, row: s, col, edge });
                    }
                }
            }
        }
        e_range
            .filter(|&e| {
                choices.iter().any(|&c| {
                    build_norm_witness(w_q, rows, legs.to_vec(), vec![e], &[c], true)
                        .is_ok_and(|g| check_norm_group(&g, k).is_ok())
                })
            })
            .collect()
    }

    fn accepts_single(x: i128, e: i32, k: Knobs) -> bool {
        accepted_es(&[leg(LP::L2, 1, 1, vec![x], vec![0])], 23, e..=e, k) == vec![e]
    }

    #[test]
    fn sha256_known_answers() {
        assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let mut h = Sha256::new();
        for _ in 0..1000 {
            h.update(&[b'a'; 1000]);
        }
        assert_eq!(hex(&h.finalize()), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    #[test]
    fn e4m3_codes_round_trip_and_fibers_partition_the_half_ulp_grid() {
        let mut n_codes = 0;
        for c in 0u8..=255 {
            let Some(v) = e4m3_m0(c) else { continue };
            assert_eq!(e4m3_quantize(v as i128, 0), Some(c));
            n_codes += 1;
        }
        assert_eq!(n_codes, 253);
        let mut checked = 0u64;
        for y in -458_752i64..=458_752 {
            let c = e4m3_quantize(y as i128, -1).expect("in range");
            let inside = |code: u8| {
                e4m3_fiber(code).is_some_and(|(lo, hi, la, ha)| y >= lo + la && y <= hi - ha)
            };
            assert!(inside(c), "y {y} code {c:#04x}");
            for other in [c.wrapping_add(1), c.wrapping_sub(1), c ^ 0x80] {
                assert!(other == c || !inside(other), "y {y} also in {other:#04x}");
            }
            checked += 1;
        }
        assert_eq!(checked, 917_505);
        assert_eq!(e4m3_quantize(3, -1), Some(0x02), "1.5 ulp ties to the even code");
        assert_eq!(e4m3_quantize(-3, -1), Some(0x82));
        assert_eq!(e4m3_quantize(458_752, -1), Some(0x7E));
        assert_eq!(e4m3_quantize(458_753, -1), None);
        assert_eq!(e4m3_quantize(-1, -1), Some(0x00), "ZERO_Z1: no 0x80");
    }

    #[test]
    fn e4m3_quantizer_matches_the_a11_recast_on_fp32_words() {
        let mut r = SplitMix(0xA11_0001);
        let mut n = 0u64;
        for _ in 0..20_000 {
            let bits = (((r.next_u64() >> 63) as u32) << 31)
                | (((100 + r.below(40)) as u32) << 23)
                | r.below(1 << 23) as u32;
            let e0 = scale_a17_ref::ue8m0_from_fp32_bits(bits).unwrap().unwrap();
            for de in 0..10 {
                let e = e0 + de;
                if !(-126..=9).contains(&e) {
                    continue;
                }
                let rec = recast_a11_ref::recast_fp32_bits(bits, -e).unwrap();
                assert!(!rec.saturated);
                let want = if rec.code & 0x7F == 0 { 0 } else { e4m3_m0(rec.code).unwrap() };
                let (ec, f) = ((bits >> 23) & 0xFF, bits & 0x7F_FFFF);
                let m = (f | 1 << 23) as i128;
                let sm = if bits >> 31 == 1 { -m } else { m };
                let got = e4m3_m0(e4m3_quantize(sm, ec as i32 - 150 - e + 9).unwrap()).unwrap();
                assert_eq!(got, want, "bits {bits:#010x} e {e}");
                n += 1;
            }
        }
        assert!(n > 150_000);
    }

    #[test]
    fn integer_a17_rule_matches_the_fp32_rule() {
        let mut r = SplitMix(0xA17_0001);
        let mut n = 0u64;
        for _ in 0..50_000 {
            let amax = 1 + r.below((1 << 24) - 1);
            let g = r.signed(40) as i32;
            let b = 64 - amax.leading_zeros();
            let ec = 126 + b as i32 + g;
            if !(1..=254).contains(&ec) {
                continue;
            }
            let bits = ((ec as u32) << 23) | ((amax << (24 - b)) as u32 & 0x7F_FFFF);
            let want = scale_a17_ref::ue8m0_from_fp32_bits(bits).unwrap().unwrap();
            assert_eq!(e_raw_int(amax as u128, g), want, "amax {amax} g {g}");
            n += 1;
        }
        assert!(n > 40_000);
        assert_eq!(e_raw_int(448, 0), 0);
        assert_eq!(e_raw_int(449, 0), 1);
        assert_eq!(e_raw_int(448 << 20, -20), 0);
        assert_eq!(e_raw_int(1, -200), -126, "clamped at the UE8M0 floor");
    }

    #[test]
    fn weight_view_raises_far_tiles_to_the_matrix_floor() {
        let (rows, cols) = (64, 384);
        let mut r = SplitMix(0x3EE);
        let mut w = vec![0u32; rows * cols];
        for i in 0..rows {
            for j in 0..256 {
                let e = if j < 128 { 120 } else { 100 };
                w[i * cols + j] = (((r.next_u64() >> 63) as u32) << 31) | (e << 23) | r.below(1 << 23) as u32;
            }
        }
        let v = WeightView::from_fp32(&w, rows, cols).unwrap();
        assert_eq!(v.tile_h, 64);
        assert_eq!(v.nz, vec![1, 1, 0]);
        assert_eq!(v.w_floor, v.e_w[0] - 6);
        assert_eq!(v.e_w[1], v.w_floor, "the far tile sits at the floor");
        assert_eq!(v.tile_mul, vec![64, 1, 0]);
        let sc = v.scaled();
        assert!(sc.iter().all(|x| x.unsigned_abs() <= (E4M3_MAX_GRID * 64) as u32));
        assert!((0..rows).all(|i| sc[i * cols + 300] == 0));
        assert!(WeightView::from_fp32(&[0x7F80_0000; 128 * 128], 128, 128).is_err());
    }

    #[test]
    fn ce_scale_division_and_row_mask_known_answers() {
        assert_eq!(ce_scale(255).unwrap(), CeScale { n: 255, bits: 0x3B80_8081, mant: 8_421_505, shift: 31 });
        let one = ce_scale(1).unwrap();
        assert_eq!((one.mant, one.shift), (1 << 23, 23));
        assert_eq!(ce_scale(0), Err(B3Error::AllMasked));
        assert_eq!(CE_EXP_CFG.d_max(4096), 1 << 28);
        assert_eq!(row_mask(&[1, 1, 1, 1]), vec![true, true, true, false]);
        assert_eq!(row_mask(&[1, 0, 1, 1]), vec![false, true, true, false]);
        assert_eq!(div_2p24(1, 3).unwrap(), 5_592_405);
        assert_eq!(div_2p24(5, 5).unwrap(), 1 << 24);
        assert_eq!(div_2p24(0, 7).unwrap(), 0);
        let mut r = SplitMix(0xD1F);
        for _ in 0..20_000 {
            let d = 1 + r.below(1 << 28);
            let e = r.below(d + 1);
            let w = div_witness(e, d).unwrap();
            assert_eq!(check_div(&w, false, 9, SPEC), Ok(()));
            let p = w.p as i128;
            let exact2 = ((e as i128) << 25) - 2 * p * d as i128;
            assert!(exact2.abs() <= d as i128, "RNE quotient within half a step");
        }
    }

    #[test]
    fn norm_shift_table_rows() {
        let row = |p, w, sh| norm_shift(p, w, sh).unwrap();
        assert_eq!(row(LP::L2, 23, 0), ShiftRow { s: 1, s_half: 0, qcap: 1 << 23, is_sh0: 1, is_zero_row: 0 });
        assert_eq!(row(LP::L2, 23, 40), ShiftRow { s: 1 << 40, s_half: 1 << 39, qcap: 1 << 22, is_sh0: 0, is_zero_row: 0 });
        assert_eq!(row(LP::L2, 23, 48).is_zero_row, 1);
        assert_eq!(row(LP::L3, 23, 59), ShiftRow { s: 1 << 59, s_half: 1 << 58, qcap: 8, is_sh0: 0, is_zero_row: 0 });
        assert_eq!(row(LP::L3, 23, 60).is_zero_row, 1);
        assert_eq!(norm_shift(LP::RES, 22, 0), None);
        assert_eq!(row(LP::RES, 22, 23), ShiftRow { s: 1 << 23, s_half: 1 << 22, qcap: 1 << 22, is_sh0: 0, is_zero_row: 0 });
        assert_eq!(row(LP::RES, 22, 24), ShiftRow { is_zero_row: 1, ..ShiftRow::default() }, "NormShift_res flushes from 24");
        assert_eq!(row(B3Mutant::ResCutoff25.knobs().table_params(LP::RES), 22, 24).s, 1 << 24, "the v2.3 cutoff");
        assert_eq!(SPEC.table_params(LP::RES), LP::RES);
        assert_eq!(norm_shift(LP::L2, 23, 64), None);
    }

    #[test]
    fn option_a_pins_a_unique_e_blk_on_every_integer_wq4() {
        let mut n_cases = 0;
        for params in [LP::L2, LP::RES] {
            for x in -3000i128..=3000 {
                if x == 0 {
                    continue;
                }
                let l = vec![leg(params, 1, 1, vec![x], vec![0])];
                let honest = norm24(4, 1, l.clone()).unwrap();
                assert_eq!(check_norm_group(&honest, SPEC), Ok(()));
                assert_eq!(accepted_es(&l, 4, -2..=16, SPEC), vec![honest.e_blk[0]], "x {x} {params:?}");
                n_cases += 1;
            }
        }
        assert_eq!(n_cases, 12_000);
    }

    #[test]
    fn option_a_unique_on_random_multi_leg_blocks() {
        let mut r = SplitMix(0x0A_0001);
        let mut n_cases = 0;
        for case in 0..150 {
            let (rows, cols) = (3, 2);
            let nlegs = 1 + case % 2;
            let legs: Vec<LegIn> = (0..nlegs)
                .map(|m| {
                    let params = if m == 1 && case % 4 == 1 { LP::RES } else { LP::L2 };
                    let e_in: Vec<i32> = if params.residual {
                        vec![r.signed(3) as i32; rows]
                    } else {
                        (0..rows).map(|_| r.signed(3) as i32).collect()
                    };
                    let mut n: Vec<i128> = (0..rows * cols)
                        .map(|_| {
                            let bits = r.below(14);
                            r.signed(1 << bits) as i128
                        })
                        .collect();
                    if case % 5 == 0 {
                        n[..cols].iter_mut().for_each(|x| *x = 0);
                    }
                    leg(params, rows, cols, n, e_in)
                })
                .collect();
            if legs.iter().all(|l| l.row_nz_in.iter().all(|&x| x == 0)) {
                continue;
            }
            let honest = norm24(6, rows, legs.clone()).unwrap();
            assert_eq!(check_norm_group(&honest, SPEC), Ok(()));
            assert_eq!(accepted_es(&legs, 6, -6..=24, SPEC), vec![honest.e_blk[0]], "case {case}");
            n_cases += 1;
        }
        assert!(n_cases > 100);
    }

    #[test]
    fn binade_edge_2p40_boundaries() {
        for sgn in [1i128, -1] {
            let a = sgn * (1i128 << 40);
            assert!(accepts_single(a, 17, SPEC) && !accepts_single(a, 18, SPEC));
            let b = sgn * ((1i128 << 40) + (1 << 16));
            assert!(accepts_single(b, 17, SPEC) && !accepts_single(b, 18, SPEC));
            let c = sgn * ((1i128 << 40) + (1 << 16) + 1);
            assert!(!accepts_single(c, 17, SPEC) && accepts_single(c, 18, SPEC));
            for (x, e) in [(a, 17), (b, 17), (c, 18)] {
                assert_eq!(norm24(23, 1, vec![leg(LP::L2, 1, 1, vec![x], vec![0])]).unwrap().e_blk[0], e);
            }
        }
        assert!(accepts_single(1 << 40, 18, B3Mutant::DropEdgeSlack.knobs()));
    }

    #[test]
    fn p1a_zero_row_never_poisons_the_block_pin() {
        let (rows, cols) = (128, 4);
        let mut r = SplitMix(0x01A);
        let mut n: Vec<i128> = (0..rows * cols).map(|_| r.signed(1 << 30) as i128).collect();
        n[127 * cols..].iter_mut().for_each(|x| *x = 0);
        let mut e_in = vec![-60; rows];
        e_in[127] = 5;
        let l = leg(LP::L2, rows, cols, n.clone(), e_in.clone());
        assert_eq!(l.row_nz_in[127], 0);
        let g = norm24(23, rows, vec![l.clone()]).unwrap();
        assert_eq!(check_norm_group(&g, SPEC), Ok(()));
        let alone = leg(LP::L2, 127, cols, n[..127 * cols].to_vec(), e_in[..127].to_vec());
        assert_eq!(g.e_blk, norm24(23, 127, vec![alone]).unwrap().e_blk);
        assert!(g.e_blk[0] < 5);
        assert!(g.sum_q().iter().any(|&q| q != 0));
        let mut poisoned = l;
        poisoned.row_nz_in[127] = 1;
        let gp = norm24(23, rows, vec![poisoned]).unwrap();
        assert_eq!(gp.e_blk[0], 5);
        assert!(gp.sum_q().iter().all(|&q| q == 0), "an active zero row would flush the block");
    }

    #[test]
    fn sh24_ties_are_accepted_and_r_2p24_plus_1_is_refused() {
        // N5/N16 at sh = 24: NormShift_res flushes the row and every q_in rounds to 0 exactly.
        let big = leg(LP::L2, 1, 1, vec![1i128 << 46], vec![0]);
        let mut n = 0;
        for (x, old_ok) in [(1i128 << 23, false), (-(1i128 << 23), false), ((1 << 23) - 1, true), (3 << 21, true), (1, true)] {
            let res = leg(LP::RES, 1, 1, vec![x], vec![0]);
            let g = norm24(22, 1, vec![big.clone(), res.clone()]).unwrap();
            assert_eq!((g.e_blk[0], g.legs[1].sh_cap[0], g.legs[1].shift[0].is_zero_row), (24, 24, 1));
            assert_eq!((rne_shr(x, 24), g.legs[1].q[0]), (0, 0), "q_in {x}");
            assert_eq!(check_norm_group(&g, SPEC), Ok(()), "q_in {x}");
            let old = LegIn { params: LegParams { flush_at: 25, ..LP::RES }, ..res };
            let g25 = norm24(22, 1, vec![big.clone(), old]).unwrap();
            assert_eq!(g25.legs[1].shift[0].is_zero_row, 0);
            assert_eq!(check_norm_group(&g25, SPEC), Err(R::NormShiftLookup), "an active sh = 24 row is off the v2.4 table");
            let want = if old_ok { Ok(()) } else { Err(R::NormRemRange) };
            assert_eq!(check_norm_group(&g25, B3Mutant::ResCutoff25.knobs()), want, "v2.3 table, q_in {x}");
            n += 1;
        }
        // N8 at sh = 24: each tie parity needs r_one or s_one.
        for (x, q, ro, so) in [(3i128 << 23, 2, 0, 1), (5 << 23, 2, 1, 0), (-(3 << 23), -2, 1, 0), (-(5 << 23), -2, 0, 1)] {
            let f = fixed_rne(x, 24);
            assert_eq!((gl::to_i64(f.q), f.r_one, f.s_one), (q, ro, so), "x {x}");
            assert_eq!(check_fixed_rne(&f, Some(N8_QCAP), SPEC), Ok(()));
            assert_eq!(check_fixed_rne(&f, Some(N8_QCAP), B3Mutant::NoROne.knobs()), Err(R::FixedRne));
            n += 1;
        }
        // Negative controls: r_val = 2^24 + 1, a tie rounded to odd, a non-boolean r_one.
        let x = (5i128 << 23) + 1;
        let h = fixed_rne(x, 24);
        assert_eq!((gl::to_i64(h.q), check_fixed_rne(&h, Some(N8_QCAP), SPEC)), (3, Ok(())));
        let r_big = FixedRne { q: fe(2), q_lsb: 0, r_val: fe((1 << 24) + 1), r_one: 1, s_one: 0, ..h };
        assert_eq!(fe(x), gl::add(gl::sub(gl::mul(r_big.q, 1 << 24), 1 << 23), r_big.r_val), "remainder equation holds");
        assert_eq!(check_fixed_rne(&r_big, Some(N8_QCAP), SPEC), Err(R::FixedRne));
        let t = fixed_rne(3 << 23, 24);
        let odd = FixedRne { q: fe(1), q_lsb: 1, r_val: fe((1 << 24) - 1), r_one: 0, s_one: 1, ..t };
        assert_eq!(check_fixed_rne(&odd, Some(N8_QCAP), SPEC), Err(R::FixedRne));
        assert_eq!(check_fixed_rne(&FixedRne { r_one: 2, ..t }, Some(N8_QCAP), SPEC), Err(R::FixedRne));
        // Qcap(N8) = 2^23 + 64: the worst honest |dsm_dot| passes, 2 more is refused.
        for sgn in [1i128, -1] {
            let worst = fixed_rne(sgn * (((1 << 23) + 64) << 24), 24);
            assert_eq!(check_fixed_rne(&worst, Some(N8_QCAP), SPEC), Ok(()));
            let over = fixed_rne(sgn * (((1 << 23) + 66) << 24), 24);
            assert_eq!(check_fixed_rne(&over, Some(N8_QCAP), SPEC), Err(R::NormQcapRange));
            assert_eq!(check_fixed_rne(&over, None, SPEC), Ok(()));
        }
        assert_eq!(n, 9);
    }

    #[test]
    fn f_cast_wrong_code_is_refused_by_cast_final() {
        let mut r = SplitMix(0xCA57);
        let w: Vec<i64> = (0..256).map(|_| r.signed(1 << 20) as i64).collect();
        let c = cast_e4m3(CastIn { w, rows: 1, k: 256, tile: 128, grid: vec![-12, -12], group: vec![0], n_groups: 1, b_bits: 24 }).unwrap();
        assert_eq!(check_cast(&c, SPEC), Ok(()));
        let mut n = 0;
        for i in 0..256 {
            for other in [c.code[i].wrapping_add(1), c.code[i].wrapping_sub(1)] {
                if e4m3_m0(other).is_none() || (other ^ c.code[i]) & 0x80 != 0 {
                    continue;
                }
                let mut f = c.clone();
                f.code[i] = other;
                let got = check_cast(&f, SPEC);
                assert_eq!(got, Err(R::CastFinal), "element {i} code {other:#04x}");
                n += 1;
            }
        }
        assert!(n > 400);
    }

    #[test]
    fn floor_clamp_across_grids_stays_in_the_shift_pair_domain() {
        // A quiet block 25 binades below the top block, cast on 128 x 1 tiles along tokens.
        let (rows, cols) = (256, 128);
        let mut r = SplitMix(0xB5_0001);
        let n: Vec<i128> = (0..rows * cols).map(|_| r.signed(1 << 30) as i128 | 1).collect();
        let e_in: Vec<i32> = (0..rows).map(|s| if s < BLOCK { 0 } else { -25 }).collect();
        let l = leg(LP::L2, rows, cols, n, e_in);
        let a = normalize(23, BLOCK, vec![l.clone()], false).unwrap();
        let b = norm24(23, BLOCK, vec![l]).unwrap();
        assert_eq!((check_norm_group(&a, SPEC), check_norm_group(&b, SPEC)), (Ok(()), Ok(())));
        let x = b.xfloor.as_ref().unwrap();
        assert!(a.e_blk[1] < a.e_blk[0] - 6, "v2.2 grids {:?}", a.e_blk);
        assert_eq!((a.e_blk[0], b.e_blk[1], x.e_blk_max), (b.e_blk[0], b.e_blk[0] - 6, b.e_blk[0]));
        assert_eq!((x.xfl_tight.clone(), x.blk_max_oh.clone(), x.fl.clone()), (vec![0, 1], vec![1, 0], vec![6, 0]));
        let cast = |g: &NormGroup| {
            let w = transpose(&g.sum_q(), rows, cols);
            let grid = col_grid(&g.e_blk, cols, 0);
            cast_e4m3(CastIn { w, rows: cols, k: rows, tile: TILE, grid, group: (0..cols as u32).collect(), n_groups: cols, b_bits: 24 }).unwrap()
        };
        let delta = |c: &CastWitness| (0..c.e_b.len()).filter(|&t| c.nz[t] == 1).map(|t| c.e_b[t] - c.grid[t]).max().unwrap();
        let (ca, cb) = (cast(&a), cast(&b));
        assert!(delta(&ca) > 16, "v2.2 delta {}", delta(&ca));
        assert_eq!(check_cast(&ca, SPEC), Err(R::ShiftPairLookup), "v2.2 grids leave the 1-limb domain");
        assert!(delta(&cb) <= 15, "v2.4 delta {}", delta(&cb));
        assert_eq!(check_cast(&cb, SPEC), Ok(()));
        assert_eq!(cb.nz.iter().filter(|&&z| z == 1).count(), 2 * cols, "both tiles of every row are active");
    }

    #[test]
    fn option_b_pins_a_unique_e_blk_pair_on_random_two_block_inputs() {
        let mut r = SplitMix(0x0B_0002);
        let (mut n_cases, mut n_lifted, mut n_tried) = (0, 0, 0u64);
        for case in 0..120 {
            let n: Vec<i128> = (0..4)
                .map(|_| {
                    let bits = r.below(12) as u32;
                    r.signed(1 << bits) as i128
                })
                .collect();
            let e_in1 = if case % 2 == 0 { -(r.below(14) as i32) } else { r.signed(3) as i32 };
            let l = leg(LP::L2, 2, 2, n, vec![0, e_in1]);
            let honest = norm24(4, 1, vec![l.clone()]).unwrap();
            assert_eq!(check_norm_group(&honest, SPEC), Ok(()), "case {case}");
            let choices = |b: usize| {
                let mut v =
                    vec![TightChoice::Inactive, TightChoice::Lifted { leg: 0, row: b }, TightChoice::Case1 { leg: 0, row: b }];
                for col in 0..2 {
                    for edge in [false, true] {
                        v.push(TightChoice::Case2 { leg: 0, row: b, col, edge });
                    }
                }
                v
            };
            let (h0, h1) = (honest.e_blk[0], honest.e_blk[1]);
            let mut acc = Vec::new();
            for e0 in h0 - 8..=h0 + 8 {
                for e1 in h1 - 8..=h1 + 8 {
                    let ok = choices(0).iter().any(|&c0| {
                        choices(1).iter().any(|&c1| {
                            n_tried += 1;
                            build_norm_witness(4, 1, vec![l.clone()], vec![e0, e1], &[c0, c1], true)
                                .is_ok_and(|g| check_norm_group(&g, SPEC).is_ok())
                        })
                    });
                    if ok {
                        acc.push((e0, e1));
                    }
                }
            }
            assert_eq!(acc, vec![(h0, h1)], "case {case}");
            n_lifted += honest.xfloor.as_ref().unwrap().xfl_tight.iter().sum::<u64>();
            n_cases += 1;
        }
        println!("option (b) uniqueness: {n_cases} cases, {n_lifted} lifted blocks, {n_tried} witnesses tried");
        assert!(n_cases == 120 && n_lifted >= 20, "lifted {n_lifted}");
    }

    #[test]
    fn live_edges_l13_p_h_one_and_l14_gsc_window_pass_without_wrap() {
        // L13: P_h = 2^24 (1.0, 25 bits) on the grid -24, 1 limb.
        let mut w = vec![0i64; 128];
        w[0] = 1 << 24;
        w[1] = 12_345;
        let c = cast_e4m3(CastIn { w, rows: 1, k: 128, tile: 128, grid: vec![-24], group: vec![0], n_groups: 1, b_bits: 24 }).unwrap();
        assert_eq!((c.e_b[0], c.delta_eff[0], c.s_w[0], c.t_b[0], c.code[0]), (-8, 24, 1, 64, 0x78));
        assert_eq!((c.l_top[0], c.h_top[0], c.l0[0], c.l1[0]), (524_288, 1_048_576, 2_097_151, 0));
        assert_eq!(check_cast(&c, SPEC), Ok(()));
        let mut u24 = c.clone();
        u24.w[0] = 0;
        u24.fill_limbs(SPEC);
        assert_eq!(check_cast(&u24, SPEC), Err(R::CastFinal), "the u24 truncation of 2^24");
        // L14/L15: |gsc_raw| = 2^48 + 2^30 at delta_b = 40, 2 limbs.
        let big = (1i64 << 48) + (1 << 30);
        let mut w = vec![0i64; 128];
        (w[0], w[1], w[2], w[3]) = (big, -big, 1, (1 << 47) + 12_345);
        let c = cast_e4m3(CastIn { w, rows: 1, k: 128, tile: 128, grid: vec![-27], group: vec![0], n_groups: 1, b_bits: 48 }).unwrap();
        assert_eq!((c.e_b[0] - c.grid[0], c.delta_eff[0], c.s_w[0], c.t_b[0], c.is_neg_delta[0]), (40, 48, 1, 1 << 30, 0));
        assert_eq!(check_cast(&c, SPEC), Ok(()));
        for (i, &x) in c.w.iter().enumerate() {
            let y = gl::mul(c.s_w[0], gl::from_i64(x));
            assert_eq!(gl::to_i64(y), x, "element {i} wraps");
            assert!(c.l_lo[i] < 1 << 24 && c.l_top[i] < 1 << 24 && c.h_lo[i] < 1 << 24 && c.h_top[i] < 1 << 24);
        }
        assert!(c.l1[0] < 1 << 22);
        let mut over = c.clone();
        over.w[3] = big + 1;
        assert_eq!(check_cast(&over, SPEC), Err(R::CastWidth));
        let mut w = c.w.clone();
        w[3] = -(big + 1);
        let err = cast_e4m3(CastIn { w, rows: 1, k: 128, tile: 128, grid: vec![-27], group: vec![0], n_groups: 1, b_bits: 48 });
        assert!(matches!(err, Err(B3Error::Width { .. })), "{err:?}");
        // delta_b = -8 on 2 limbs: s_w = 2^18 and l_top = w + 2^23 (no wrap).
        let mut w = vec![0i64; 128];
        (w[0], w[7]) = (1, -1);
        let c = cast_e4m3(CastIn { w, rows: 1, k: 128, tile: 128, grid: vec![-20], group: vec![0], n_groups: 1, b_bits: 48 }).unwrap();
        assert_eq!((c.delta_eff[0], c.s_w[0], c.is_neg_delta[0], c.l_top[7]), (0, 1 << 18, 1, (1 << 23) - 1));
        assert_eq!(check_cast(&c, SPEC), Ok(()));
    }

    #[test]
    fn shift_pair_table_and_sentinel_rows() {
        assert_eq!(shift_pair_row(SHIFT_PAIR_SENTINEL, 24), Some((0, 0, 0)));
        assert_eq!(shift_pair_row(SHIFT_PAIR_SENTINEL, 48), Some((0, 0, 0)));
        assert_eq!(shift_pair_row(18, 24), Some((1, 1, 0)));
        assert_eq!(shift_pair_row(8, 48), Some((1 << 10, 1, 0)));
        assert_eq!(shift_pair_row(0, 24), Some((1 << 18, 1, 0)), "1 limb: no wrap-kill column");
        assert_eq!(shift_pair_row(0, 48), Some((1 << 18, 1, 1)));
        assert_eq!(shift_pair_row(7, 48), Some((1 << 11, 1, 1)));
        assert_eq!(shift_pair_row(24, 24), Some((1, 1 << 6, 0)));
        assert_eq!((shift_pair_row(25, 24), shift_pair_row(48, 48)), (None, Some((1, 1 << 30, 0))));
        assert_eq!((shift_pair_row(49, 48), shift_pair_row(62, 48)), (None, None));
        assert_eq!((cast_window(24), cast_window(48)), (1 << 24, (1 << 48) + (1 << 30)));
    }

    #[test]
    fn f_div_tamper_zero_denominator_and_p_one() {
        let w = div_witness(12_345, 70_001).unwrap();
        assert_eq!(check_div(&w, false, 9, SPEC), Ok(()));
        let plus = DivWitness { p: w.p + 1, r_val: fe(w.r_val as i128 - 140_002), ..w };
        assert_eq!(check_div(&plus, false, 9, SPEC), Err(R::NonNegDivFinal));
        let minus = DivWitness { p: w.p - 1, r_val: w.r_val + 140_002, ..w };
        assert_eq!(check_div(&minus, false, 9, SPEC), Err(R::NonNegDivFinal));
        let mut z = div_witness(0, 1).unwrap();
        z.d = 0;
        z.d_inv = 12_345;
        assert_eq!(check_div(&z, true, 5, SPEC), Err(R::DenomNonZero));
        assert_eq!(check_div(&z, false, 9, SPEC), Err(R::DenomNonZero));
        let mut hw = div_witness(9, 4096).unwrap();
        assert_eq!(check_div(&hw, true, 5, SPEC), Err(R::DenomNonZero), "missing D^-1");
        hw.d_inv = gl::inv(4096).unwrap();
        assert_eq!(check_div(&hw, true, 5, SPEC), Ok(()));
        let one = div_witness(77, 77).unwrap();
        assert_eq!((one.p, one.p_one), (1 << 24, 1));
        assert_eq!(check_div(&one, false, 9, SPEC), Ok(()));
        assert_eq!(check_div(&DivWitness { p_one: 2, ..one }, false, 9, SPEC), Err(R::QuotientRangeLogUp));
    }

    #[test]
    fn f_tie_castin_range() {
        assert!(check_castin(gl::from_i64((1i64 << 62) - 1), -40).is_ok());
        assert!(check_castin(gl::from_i64(-((1i64 << 62) - 1)), -40).is_ok());
        assert_eq!(check_castin(1u64 << 62, 0), Err(R::CastInRange));
        assert_eq!(check_castin(gl::P - (1u64 << 62), 0), Err(R::CastInRange));
        assert_eq!(check_castin(gl::inv(3).unwrap(), 0), Err(R::CastInRange));
    }

    struct Case {
        honest: Chk,
        forged: Option<Chk>,
        want: B3Refusal,
    }

    fn norm_chk(g: NormGroup) -> Chk {
        Box::new(move |k| check_norm_group(&g, k))
    }

    /// The cast gates under `k`, on the limbs a prover fills for `k`.
    fn cast_chk(c: CastWitness) -> Chk {
        Box::new(move |k| {
            let mut c = c.clone();
            c.fill_limbs(k);
            check_cast(&c, k)
        })
    }

    /// Two 128-row blocks, the second 10 binades below the first (lifted by 4).
    fn lifted_pair() -> (Vec<LegIn>, NormGroup, TightChoice) {
        let mut r = SplitMix(0xB5_0003);
        let n: Vec<i128> = (0..256 * 2).map(|_| r.signed(1 << 30) as i128 | 1).collect();
        let e_in: Vec<i32> = (0..256).map(|s| if s < BLOCK { 0 } else { -10 }).collect();
        let legs = vec![leg(LP::L2, 256, 2, n, e_in)];
        let g = norm24(23, BLOCK, legs.clone()).unwrap();
        let x = g.xfloor.as_ref().unwrap();
        assert_eq!((x.xfl_tight.clone(), x.blk_max_oh.clone(), g.e_blk[1]), (vec![0, 1], vec![1, 0], g.e_blk[0] - 6));
        let c0 = honest_choice(23, BLOCK, &legs, 0, g.e_blk[0] as i64).unwrap();
        (legs, g, c0)
    }

    /// Two 128-wide tiles of one row: the first active, the second all zero.
    fn half_zero_cast() -> CastWitness {
        let mut w = vec![0i64; 256];
        w[7] = 300;
        let c = cast_e4m3(CastIn { w, rows: 1, k: 256, tile: 128, grid: vec![0, 0], group: vec![0], n_groups: 1, b_bits: 24 }).unwrap();
        assert_eq!((c.nz.clone(), c.delta_eff[1], c.s_w[1], c.t_b[1]), (vec![1, 0], SHIFT_PAIR_SENTINEL, 0, 0));
        c
    }

    fn div_chk(w: DivWitness) -> Chk {
        Box::new(move |k| check_div(&w, false, 9, k))
    }

    fn shift_group() -> NormGroup {
        let n = vec![1 << 40, 5, 0, 0, 1 << 20, -(1 << 19), 7, 9];
        let g = norm24(23, 4, vec![leg(LP::L2, 4, 2, n, vec![0, 0, 8, 0])]).unwrap();
        assert_eq!((g.e_blk[0], g.legs[0].sh_cap[2]), (17, 9));
        g
    }

    /// The forgery each mutant fails to refuse (or, for the completeness
    /// mutant, the honest witness it wrongly refuses).
    fn case_for(m: B3Mutant) -> Case {
        use B3Mutant::*;
        match m {
            DropIsSh0 => {
                let g = norm24(23, 1, vec![leg(LP::L2, 1, 1, vec![12_345], vec![0])]).unwrap();
                assert_eq!(g.legs[0].shift[0].is_sh0, 1);
                let mut f = g.clone();
                f.legs[0].q[0] = 12_344;
                f.legs[0].q_lsb[0] = 0;
                f.legs[0].r_val[0] = 1;
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::NormShift0Uniq }
            }
            DropQcap => {
                let n = vec![(1i128 << 59) + 777, (1i128 << 40) + 3];
                let g = norm24(23, 2, vec![leg(LP::L3, 2, 1, n, vec![0, 36 - 55])]).unwrap();
                assert_eq!((g.e_blk[0], g.legs[0].sh_cap[1]), (36, 55));
                let mut f = g.clone();
                f.legs[0].q[1] = gl::sub(f.legs[0].q[1], gl::inv(1u64 << 55).unwrap());
                f.legs[0].r_val[1] = gl::add(f.legs[0].r_val[1], 1);
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::NormQcapRange }
            }
            DropNormShiftBind => {
                let g = shift_group();
                let mut f = g.clone();
                f.legs[0].shift[2] = ShiftRow { is_zero_row: 1, ..ShiftRow::default() };
                for j in 0..2 {
                    f.legs[0].q[4 + j] = 0;
                    f.legs[0].q_lsb[4 + j] = 0;
                    f.legs[0].r_val[4 + j] = 0;
                }
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::NormShiftLookup }
            }
            DropFarExcess => {
                let g = shift_group();
                let mut f = g.clone();
                let l = &mut f.legs[0];
                l.is_far[2] = 1;
                l.sh_cap[2] = 63;
                l.far_excess[2] = fe(9 - 64);
                l.shift[2] = norm_shift(LP::L2, 23, 63).unwrap();
                for j in 0..2 {
                    l.q[4 + j] = 0;
                    l.q_lsb[4 + j] = 0;
                    l.r_val[4 + j] = 0;
                }
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::NormFarRange }
            }
            DropTightSigBool => {
                let mut r = SplitMix(0x516);
                let n: Vec<i128> = (0..128 * 4).map(|_| r.signed(1 << 35) as i128).collect();
                let i_max = (0..n.len()).max_by_key(|&i| n[i].unsigned_abs()).unwrap();
                let l = leg(LP::L2, 128, 4, n, vec![0; 128]);
                let g = norm24(23, 128, vec![l.clone()]).unwrap();
                let choice = TightChoice::Case2 { leg: 0, row: i_max / 4, col: i_max % 4, edge: false };
                let mut f = build_norm_witness(23, 128, vec![l], vec![g.e_blk[0] + 1], &[choice], true).unwrap();
                assert_eq!(check_norm_group(&f, SPEC), Err(R::TightSlack));
                let target = (1u64 << 22) + 1;
                let t = &mut f.tight[0];
                t.sig = gl::mul(gl::sub(1, gl::mul(target, gl::inv(t.q).unwrap())), INV2);
                t.derive(1, 23);
                assert_eq!((t.abs_q, t.slack), (target, 0));
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::TightSigBool }
            }
            DropEdgeSlack => {
                let l = leg(LP::L2, 1, 1, vec![1i128 << 40], vec![0]);
                let g = norm24(23, 1, vec![l.clone()]).unwrap();
                assert_eq!(g.e_blk[0], 17);
                let choice = TightChoice::Case2 { leg: 0, row: 0, col: 0, edge: true };
                let f = build_norm_witness(23, 1, vec![l], vec![18], &[choice], true).unwrap();
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::BlockTightEdge }
            }
            UngatedCase1Residual => {
                let mut r = SplitMix(0x2E5);
                let n4: Vec<i128> = (0..128 * 2).map(|_| r.signed(1 << 10) as i128).collect();
                let n5: Vec<i128> = (0..128 * 2).map(|_| 1 + r.below(1 << 22) as i128).collect();
                let legs = vec![leg(LP::L2, 128, 2, n4, vec![-100; 128]), leg(LP::RES, 128, 2, n5, vec![0; 128])];
                let g = norm24(22, 128, legs).unwrap();
                assert_eq!((g.e_blk[0], g.tight[0].is_sh0, g.tight[0].leg_sel.clone()), (1, 1, vec![0, 1]));
                Case { honest: norm_chk(g), forged: None, want: R::TightCase1 }
            }
            DropMidpointAdj => {
                let mut w = vec![0i64; 128];
                w[0] = 458_752;
                w[1] = 3;
                w[2] = -3;
                w[5] = 1000;
                let c = cast_e4m3(CastIn { w, rows: 1, k: 128, tile: 128, grid: vec![-10], group: vec![0], n_groups: 1, b_bits: 24 }).unwrap();
                assert_eq!((c.e_b[0], c.code[1], c.code[2]), (0, 0x02, 0x82));
                let mut f = c.clone();
                f.code[1] = 0x01;
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::CastFinal }
            }
            DropRowMaxAttained => {
                let mut w = vec![0i64; 256];
                w[3] = 448 << 5;
                w[130] = -(448 << 2);
                let c = cast_e4m3(CastIn { w, rows: 1, k: 256, tile: 128, grid: vec![0, 0], group: vec![0], n_groups: 1, b_bits: 24 }).unwrap();
                assert_eq!((c.e_b.clone(), c.e_floor[0], c.tile_mul.clone()), (vec![5, 2], -1, vec![64, 8]));
                let mut f = c.clone();
                f.e_floor[0] = 0;
                (f.tile_mul, f.fs) = (vec![32, 4], vec![5, 2]);
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::RowMaxAttained }
            }
            DropQuotientBound => {
                let d = (1u64 << 24) + 1;
                let w = div_witness(0, d).unwrap();
                assert_eq!(w.p, 0);
                let p_fake = gl::mul(d - 1, gl::inv(2 * d).unwrap());
                assert_eq!(p_fake, 13_834_987_958_198_861_761);
                let f = DivWitness { p: p_fake, p_one: 0, r_val: 1, ..w };
                Case { honest: div_chk(w), forged: Some(div_chk(f)), want: R::QuotientRangeLogUp }
            }
            DropDivSRange => {
                let w = div_witness(500, 1000).unwrap();
                assert_eq!((w.p, w.r_val), (1 << 23, 1000));
                let f = DivWitness { p: w.p - 1, r_val: w.r_val + 2000, ..w };
                Case { honest: div_chk(w), forged: Some(div_chk(f)), want: R::NonNegDivFinal }
            }
            DropColEgTie => {
                let kind = EgKind::Outer { a: vec![-30, -31], b: vec![-20, -21, -22] };
                let e = kind.eval();
                let mut bad = e.clone();
                bad[4] += 1;
                let k2 = kind.clone();
                Case {
                    honest: Box::new(move |k| check_col_eg(&e, &kind, k)),
                    forged: Some(Box::new(move |k| check_col_eg(&bad, &k2, k))),
                    want: R::ColEgTie,
                }
            }
            DropOtailFloorTie => Case {
                honest: Box::new(|k| check_floor_mirror(&[3, -7, 12], &[3, -7, 12], k)),
                forged: Some(Box::new(|k| check_floor_mirror(&[3, -7, 12], &[3, -6, 12], k))),
                want: R::OtailFloorTie,
            },
            GainTie12Round => {
                let mut r = SplitMix(0x6A1);
                let words = step_gains(Step::Two, &mut r, NANO_GAINS);
                let mr14: Vec<(i64, i32)> = words.iter().map(|&b| gain_dyadic(b).unwrap()).collect();
                let mut bad = mr14.clone();
                bad[NANO_GAINS - 1].0 += 1;
                let m2 = mr14.clone();
                Case {
                    honest: Box::new(move |k| check_gain_tie(&mr14, &mr14, k)),
                    forged: Some(Box::new(move |k| check_gain_tie(&m2, &bad, k))),
                    want: R::GainDyadicTie,
                }
            }
            ResCutoff25 => {
                let big = leg(LP::L2, 1, 1, vec![1i128 << 46], vec![0]);
                let res = leg(LP::RES, 1, 1, vec![1i128 << 23], vec![0]);
                let old = LegIn { params: LegParams { flush_at: 25, ..LP::RES }, ..res.clone() };
                let g24 = norm24(22, 1, vec![big.clone(), res]).unwrap();
                let g25 = norm24(22, 1, vec![big, old]).unwrap();
                assert_eq!((g24.legs[1].shift[0].is_zero_row, g25.legs[1].r_val[0]), (1, 1 << 24));
                Case {
                    honest: Box::new(move |k| check_norm_group(if k.res_flush_24 { &g24 } else { &g25 }, k)),
                    forged: None,
                    want: R::NormRemRange,
                }
            }
            NoROne => {
                let f = fixed_rne(5 << 23, 24);
                assert_eq!((f.r_val, f.r_one), (1 << 24, 1));
                Case { honest: Box::new(move |k| check_fixed_rne(&f, Some(N8_QCAP), k)), forged: None, want: R::FixedRne }
            }
            DropXflTightFl => {
                let (legs, g, c0) = lifted_pair();
                let lifted = TightChoice::Lifted { leg: 0, row: BLOCK };
                let f = build_norm_witness(23, BLOCK, legs, vec![g.e_blk[0], g.e_blk[1] + 1], &[c0, lifted], true).unwrap();
                assert_eq!(f.xfloor.as_ref().unwrap().fl, vec![6, 1]);
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::BlockXFloor }
            }
            DropBlkMaxAttained => {
                let (legs, g, c0) = lifted_pair();
                let lifted = TightChoice::Lifted { leg: 0, row: BLOCK };
                let mut f =
                    build_norm_witness(23, BLOCK, legs, vec![g.e_blk[0], g.e_blk[1] + 1], &[c0, lifted], true).unwrap();
                let (e, nz) = (f.e_blk.clone(), f.blk_nz.clone());
                let x = f.xfloor.as_mut().unwrap();
                x.e_blk_max += 1;
                x.set_fl(&e, &nz);
                assert_eq!(x.fl, vec![5, 0]);
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::BlockMaxAttained }
            }
            DropWrapKill => {
                let mut w = vec![0i64; 128];
                (w[0], w[5]) = (1, -1);
                let c = cast_e4m3(CastIn { w, rows: 1, k: 128, tile: 128, grid: vec![-20], group: vec![0], n_groups: 1, b_bits: 48 }).unwrap();
                assert_eq!((c.delta_eff[0], c.s_w[0], c.is_neg_delta[0]), (0, 1 << 18, 1));
                let w_attack = ((gl::P - 1) >> 18) as i64;
                assert_eq!((w_attack, gl::mul(1 << 18, w_attack as u64)), (70_368_744_161_280, gl::P - 1));
                let mut f = c.clone();
                (f.w[9], f.code[9]) = (w_attack, 0);
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::NegDeltaRange }
            }
            DropInactiveZero => {
                let c = half_zero_cast();
                let mut f = c.clone();
                f.w[200] = 5;
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::InactiveTileZero }
            }
            DropSentinelGate => {
                let c = half_zero_cast();
                let mut f = c.clone();
                f.delta_eff[1] = 18;
                (f.s_w[1], f.t_b[1], f.is_neg_delta[1]) = shift_pair_row(18, 24).unwrap();
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::ShiftPairSentinel }
            }
            ActiveSentinelRow => {
                // e_b - grid + 8 = 63 on an active tile: s_w = t_b = 0, so code 0
                // brackets the nonzero input.
                let g = UE8M0_MIN - (SHIFT_PAIR_SENTINEL as i32 - 8);
                let c = cast_e4m3(CastIn { w: vec![0; 128], rows: 1, k: 128, tile: 128, grid: vec![g], group: vec![0], n_groups: 1, b_bits: 24 })
                    .unwrap();
                let mut f = c.clone();
                f.w[0] = 5;
                (f.nz[0], f.row_nz[0], f.e_b[0], f.e_floor[0]) = (1, 1, UE8M0_MIN, UE8M0_MIN - FLOOR_BINADES);
                (f.at_min126[0], f.at_floor[0], f.lb_en[0], f.oh[0], f.row_max_oh[0]) = (1, 0, 0, 1, 1);
                (f.fs[0], f.tile_mul[0], f.v_b[0], f.sig[0]) = (6, 64, 5, 0);
                (f.abs_vb[0], f.inv_vb[0]) = (5, gl::inv(5).unwrap());
                assert_eq!((f.delta_eff[0], f.s_w[0], f.t_b[0], f.code[0]), (SHIFT_PAIR_SENTINEL, 0, 0, 0));
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::ShiftPairLookup }
            }
            RowOhSumToAOn => {
                let (g, f) = fl6_forgery(false);
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::BlockActiveRow }
            }
            DropRowOhActive => {
                let (g, f) = fl6_forgery(true);
                Case { honest: norm_chk(g), forged: Some(norm_chk(f)), want: R::BlockActiveRow }
            }
            UngatedRowOhZeroRow => Case { honest: norm_chk(flushed_lifted_block()), forged: None, want: R::TightOneHot },
            DropCastSigBool => {
                let c = two_tile_cast();
                let mut f = lift_tile(&c, 1);
                let x = 1793u64;
                assert_eq!(f.s_w[1] * x - (224 << 10) - 1, 127, "|v_b| = 1793 clears the lower bracket");
                f.sig[1] = gl::mul(gl::sub(1, gl::mul(x, gl::inv(fe(f.v_b[1] as i128)).unwrap())), INV2);
                assert!(!fbool(f.sig[1]));
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::CastBool }
            }
            DropLbEnDef => {
                let c = two_tile_cast();
                let mut f = lift_tile(&c, 1);
                f.lb_en[1] = 0;
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::CastLowerBracket }
            }
            DropInvVbGate => {
                let c = cast_e4m3(CastIn { w: vec![0; 128], rows: 1, k: 128, tile: 128, grid: vec![-126], group: vec![0], n_groups: 1, b_bits: 24 })
                    .unwrap();
                let mut f = c.clone();
                (f.nz[0], f.row_nz[0], f.e_b[0], f.e_floor[0]) = (1, 1, UE8M0_MIN, UE8M0_MIN - FLOOR_BINADES);
                (f.at_min126[0], f.at_floor[0], f.lb_en[0], f.oh[0], f.row_max_oh[0]) = (1, 0, 0, 1, 1);
                (f.fs[0], f.tile_mul[0]) = (6, 64);
                f.delta_eff[0] = 8;
                (f.s_w[0], f.t_b[0], f.is_neg_delta[0]) = shift_pair_row(8, 24).unwrap();
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::CastActiveNonZero }
            }
            InvVbOnRowNz => {
                let c = half_zero_cast();
                assert_eq!((c.e_floor[0], c.row_nz[0], c.nz[1]), (-6, 1, 0));
                Case { honest: cast_chk(c), forged: None, want: R::CastActiveNonZero }
            }
            DropFsGate => {
                let c = two_tile_cast();
                let mut f = c.clone();
                (f.fs[1], f.tile_mul[1]) = (f.fs[1] + 1, 2 * f.tile_mul[1]);
                Case { honest: cast_chk(c), forged: Some(cast_chk(f)), want: R::CastFloorSlack }
            }
            PowKeyUnmasked => Case { honest: cast_chk(half_zero_cast()), forged: None, want: R::TileMulLookup },
            DropUpLoLeaf => {
                let ok = [-(1i64 << UP_BITS), (1 << UP_BITS) - 1, 12_345, -7];
                let bad = [13_469_017_440_256i64];
                let lo = |v: &[i64]| v.iter().map(|&x| up_lo(x)).collect::<Vec<_>>();
                let (lo_ok, lo_bad) = (lo(&ok), lo(&bad));
                Case {
                    honest: Box::new(move |k| check_up_range(&ok, &lo_ok, k)),
                    forged: Some(Box::new(move |k| check_up_range(&bad, &lo_bad, k))),
                    want: R::UpRange,
                }
            }
            Coef2OneLimb => {
                let w = fixed_rne((1i128 << 20) * (1i128 << 22), 5);
                assert_eq!(gl::to_i64(w.q), 1 << 37);
                Case { honest: Box::new(move |k| check_coef2(&w, 5, k)), forged: None, want: R::CoefQcapRange }
            }
            DropHn0QcapLeaf => {
                let ok = fixed_rne(3 * (1i128 << 22) + 12_345, 10);
                let bad = fixed_rne(((1i128 << 24) - 2) << 10, 10);
                Case {
                    honest: Box::new(move |k| check_hn0(&ok, 22, k)),
                    forged: Some(Box::new(move |k| check_hn0(&bad, 22, k))),
                    want: R::HeadOpRange,
                }
            }
            PubStNoEmbEntry => Case {
                honest: Box::new(|k| {
                    let mut st = vec![4; 14];
                    st.push(13);
                    pub_st(&[[13; 7]; 2], 22, k).and_then(|p| check_st_leaf(&st, &p))
                }),
                forged: None,
                want: R::StLeafTie,
            },
        }
    }

    /// FL6: a 2-block group whose second block is all zero, forged to claim
    /// `blk_nz = 1` lifted by Option (b) (`fl = 0`); with `row_oh` the row
    /// witness sits on one of its inactive rows (FL6b), else it has none.
    fn fl6_forgery(row_oh: bool) -> (NormGroup, NormGroup) {
        let mut r = SplitMix(0xF16);
        let n: Vec<i128> = (0..256 * 2).map(|i| if i < BLOCK * 2 { r.signed(1 << 30) as i128 | 1 } else { 0 }).collect();
        let g = norm24(23, BLOCK, vec![leg(LP::L2, 256, 2, n, vec![0; 256])]).unwrap();
        assert_eq!((g.blk_nz.clone(), g.e_blk[1]), (vec![1, 0], 0));
        let mut f = g.clone();
        (f.blk_nz[1], f.e_blk[1]) = (1, g.e_blk[0] - FLOOR_BINADES);
        let (e, nz) = (f.e_blk.clone(), f.blk_nz.clone());
        let x = f.xfloor.as_mut().unwrap();
        x.xfl_tight[1] = 1;
        x.set_fl(&e, &nz);
        assert_eq!(x.fl, vec![6, 0]);
        if row_oh {
            f.tight[1].leg_sel[0] = 1;
            f.legs[0].tight_row_oh[BLOCK] = 1;
            (f.tight[1].s, f.tight[1].s_half) = (f.legs[0].shift[BLOCK].s, f.legs[0].shift[BLOCK].s_half);
        }
        f.tight[1].derive(0, 23);
        (g, f)
    }

    /// A lifted block whose only active row is flushed (`sh = 50 >= 48`): the
    /// honest row witness sits on a zero row.
    fn flushed_lifted_block() -> NormGroup {
        let e0 = norm24(23, 1, vec![leg(LP::L2, 1, 2, vec![1 << 30, 5], vec![0])]).unwrap().e_blk[0];
        let l = leg(LP::L2, 2, 2, vec![1 << 30, 5, 1, -1], vec![0, e0 - 56]);
        let g = norm24(23, 1, vec![l]).unwrap();
        assert_eq!(g.xfloor.as_ref().unwrap().xfl_tight, vec![0, 1]);
        assert_eq!((g.e_blk[1], g.legs[0].sh_cap[1], g.legs[0].shift[1].is_zero_row), (e0 - 6, 50, 1));
        assert_eq!((g.tight[1].leg_sel.clone(), g.legs[0].tight_row_oh[1]), (vec![1], 1));
        g
    }

    /// One row, two tiles: `e_b = [5, 2]` over the floor `-1`.
    fn two_tile_cast() -> CastWitness {
        let mut w = vec![0i64; 256];
        w[3] = 448 << 5;
        w[130] = -(448 << 2);
        let c = cast_e4m3(CastIn { w, rows: 1, k: 256, tile: 128, grid: vec![0, 0], group: vec![0], n_groups: 1, b_bits: 24 }).unwrap();
        assert_eq!((c.e_b.clone(), c.e_floor[0], c.fs.clone(), c.tile_mul.clone()), (vec![5, 2], -1, vec![6, 3], vec![64, 8]));
        c
    }

    /// Tile `ti` raised one binade, every column it keys re-derived (codes,
    /// `ShiftPair`, `fs`, `tile_mul`); its lower bracket then fails.
    fn lift_tile(c: &CastWitness, ti: usize) -> CastWitness {
        let mut f = c.clone();
        let nt = f.n_tiles();
        let e = f.e_b[ti] + 1;
        let key = (e - f.grid[ti] + 8) as u64;
        f.e_b[ti] = e;
        f.delta_eff[ti] = key;
        (f.s_w[ti], f.t_b[ti], f.is_neg_delta[ti]) = shift_pair_row(key, f.b_bits).unwrap();
        f.fs[ti] = (e - f.e_floor[f.group[ti / nt] as usize]) as u64;
        f.tile_mul[ti] = 1 << f.fs[ti];
        f.at_floor[ti] = 0;
        let base = (ti / nt) * f.k + (ti % nt) * f.tile;
        for i in base..base + f.tile {
            f.code[i] = e4m3_quantize(f.w[i] as i128, f.grid[ti] - e + 9).unwrap();
        }
        let mut probe = f.clone();
        probe.fill_limbs(SPEC);
        assert_eq!(check_cast(&probe, SPEC), Err(R::A17LowerBracket), "the lifted tile fails its lower bracket");
        f
    }

    #[test]
    fn every_mutant_is_killed_and_every_honest_twin_accepted() {
        let mut kills = 0;
        for m in B3Mutant::ALL {
            let c = case_for(m);
            assert_eq!((c.honest)(SPEC), Ok(()), "{m:?}: honest under SPEC");
            match &c.forged {
                Some(f) => {
                    assert_eq!(f(SPEC), Err(c.want), "{m:?}: forgery under SPEC");
                    assert_eq!(f(m.knobs()), Ok(()), "{m:?}: forgery under its mutant");
                    assert_eq!((c.honest)(m.knobs()), Ok(()), "{m:?}: honest under its mutant");
                }
                None => assert_eq!((c.honest)(m.knobs()), Err(c.want), "{m:?}: completeness"),
            }
            println!("mutant {m:?}: killed, SPEC refusal {}", c.want.name());
            kills += 1;
        }
        assert_eq!(kills, 35);
    }

    #[test]
    fn v26_active_row_witness_fl6_and_lifted_hygiene() {
        for row_oh in [false, true] {
            let (g, f) = fl6_forgery(row_oh);
            assert_eq!(check_norm_group(&g, SPEC), Ok(()));
            assert_eq!(check_norm_group(&f, SPEC), Err(R::BlockActiveRow), "FL6 row_oh {row_oh}");
        }
        // All-flushed lifted block: honest under the a_on-gated zero-row rule.
        let g = flushed_lifted_block();
        assert_eq!(check_norm_group(&g, SPEC), Ok(()));
        let mut f = g.clone();
        f.tight[1].is_sh0 = 1;
        f.tight[1].derive(0, 23);
        assert_eq!(check_norm_group(&f, SPEC), Err(R::BlockXFloor), "xfl_tight * tight_is_sh0 = 0");
        let mut f = g.clone();
        f.legs[0].tight_row_oh[1] = 0;
        f.tight[1].leg_sel[0] = 0;
        assert_eq!(check_norm_group(&f, SPEC), Err(R::BlockActiveRow), "a lifted block keeps its row witness");
        // c2_en is the committed a_on (1 - is_sh0), not a free scalar.
        let mut r = SplitMix(0xC2E);
        let n: Vec<i128> = (0..128 * 2).map(|_| r.signed(1 << 35) as i128).collect();
        let g = norm24(23, 128, vec![leg(LP::L2, 128, 2, n, vec![0; 128])]).unwrap();
        assert_eq!((g.tight[0].is_sh0, g.tight[0].c2_en), (0, 1));
        let mut f = g.clone();
        f.tight[0].c2_en = 0;
        assert_eq!(check_norm_group(&f, SPEC), Err(R::TightOneHot));
    }

    #[test]
    fn v26_cast_tile_witness_inv_vb_fs_and_booleans() {
        // F-scale-bwd (2)(f): an all-zero tile claiming nz = 1 at e_b = -126.
        let c = case_for(B3Mutant::DropInvVbGate);
        assert_eq!(c.forged.as_ref().unwrap()(SPEC), Err(R::CastActiveNonZero));
        // Causal inactive tiles (L13 shape): every row q < 128 has an all-zero
        // second tile in an active row with e_floor != 0.
        let s = 256;
        let w: Vec<i64> = (0..s * s).map(|i| if i % s <= i / s { (1 << 24) / (1 + (i / s) as i64) } else { 0 }).collect();
        let grid = vec![-(P_FRAC as i32); s * 2];
        let ph = cast_e4m3(CastIn { w, rows: s, k: s, tile: TILE, grid, group: (0..s as u32).collect(), n_groups: s, b_bits: 24 })
            .unwrap();
        let causal = (0..128).filter(|&q| ph.nz[q * 2 + 1] == 0 && ph.row_nz[q] == 1 && ph.e_floor[q] != 0).count();
        assert_eq!(causal, 128);
        assert_eq!(check_cast(&ph, SPEC), Ok(()));
        for (m, want) in [(B3Mutant::InvVbOnRowNz, R::CastActiveNonZero), (B3Mutant::PowKeyUnmasked, R::TileMulLookup)] {
            let mut p = ph.clone();
            p.fill_limbs(m.knobs());
            assert_eq!(check_cast(&p, m.knobs()), Err(want), "{m:?} refuses an honest causal tile");
        }
        // Hygiene: inv_vb on an inactive tile, and a non-boolean is_neg_delta.
        let mut f = half_zero_cast();
        f.inv_vb[1] = 5;
        assert_eq!(check_cast(&f, SPEC), Err(R::CastActiveNonZero));
        let mut f = two_tile_cast();
        f.is_neg_delta[1] = 2;
        assert_eq!(check_cast(&f, SPEC), Err(R::CastBool));
        // fs is the committed key: a stale fs on an honest tile is refused.
        let mut f = two_tile_cast();
        f.fs[0] = 5;
        assert_eq!(check_cast(&f, SPEC), Err(R::CastFloorSlack));
    }

    #[test]
    fn v26_hn0_head_operand_bounds() {
        assert_eq!(hn0_params(5), Ok((0, 5, 1 << 10)));
        assert_eq!(hn0_params(12), Ok((0, 12, 1 << 17)));
        assert_eq!(hn0_params(13), Ok((1, 12, 1 << 17)));
        assert_eq!(hn0_params(35), Ok((23, 12, 1 << 17)));
        assert_eq!(hn0_params(36), Err(R::HeadOpFrac));
        assert_eq!(hn0_params(4), Err(R::HeadOpFrac));
        let mut r = SplitMix(0x4E0);
        let mut n = 0;
        for f in [5, 12, 13, 35] {
            let (sh0, opf, cap) = hn0_params(f).unwrap();
            for _ in 0..2000 {
                let x = r.signed(16u64 << f) as i128;
                let w = fixed_rne(x, sh0);
                assert_eq!(check_hn0(&w, f, SPEC), Ok(()), "F {f} x {x}");
                assert!(gl::to_i64(w.q).unsigned_abs() <= 16u64 << opf);
                n += 1;
            }
            for q in [cap as i128, -(cap as i128)] {
                assert_eq!(check_hn0(&fixed_rne(q << sh0, sh0), f, SPEC), Ok(()), "F {f}: q = {q} is the endpoint");
                let out = q + q.signum();
                assert_eq!(check_hn0(&fixed_rne(out << sh0, sh0), f, SPEC), Err(R::HeadOpRange), "F {f}: q = {out}");
            }
            assert_eq!(check_hn0(&fixed_rne(1 << sh0, sh0 + 1), f, SPEC), Err(R::HeadOpFrac), "a shift other than sh0");
        }
        assert_eq!(check_hn0(&fixed_rne(5, 0), 36, SPEC), Err(R::HeadOpFrac));
        // Dropping the upper leaf admits values up to about 2^25 - Qcap0, not 2^40:
        // the q_half leaf in [0, 2^24) still refuses 2^40.
        let mutant = B3Mutant::DropHn0QcapLeaf.knobs();
        let big = fixed_rne(1i128 << 50, 10);
        assert_eq!((check_hn0(&big, 22, SPEC), check_hn0(&big, 22, mutant)), (Err(R::HeadOpRange), Err(R::HeadOpRange)));
        let mid = fixed_rne(((1i128 << 24) - 2) << 10, 10);
        assert_eq!((check_hn0(&mid, 22, SPEC), check_hn0(&mid, 22, mutant)), (Err(R::HeadOpRange), Ok(())));
        println!("HN0: {n} entries over F = 5, 12, 13, 35 pass; endpoints and F = 4, 36 refused");
    }

    #[test]
    fn v26_step_a_qcap_endpoints_and_coef2_two_limbs() {
        let at = |q: i128, cap: u64| check_fixed_rne(&fixed_rne(q << 8, 8), Some(cap), SPEC);
        let qa = QCAP_A as i128;
        assert_eq!((at(qa, QCAP_A), at(-qa, QCAP_A)), (Ok(()), Ok(())));
        assert_eq!((at(qa + 1, QCAP_A), at(-qa - 1, QCAP_A)), (Err(R::NormQcapRange), Err(R::NormQcapRange)));
        let v25 = 1u64 << 24;
        assert_eq!((at(1 << 24, v25), at(-(1 << 24), v25)), (Err(R::NormQcapRange), Err(R::NormQcapRange)));
        assert_eq!((at((1 << 24) - 1, v25), at(-(1 << 24) + 1, v25)), (Ok(()), Ok(())), "the v2.5 range was 2^24 - 1");
        // Step B: |coef2| <= 2^(48 - op_frac) on 2-limb leaves, statement op_frac in [5, 16].
        for op in [5, 10, 16] {
            let cap = 1i128 << (48 - op);
            for q in [cap, -cap] {
                assert_eq!(check_coef2(&fixed_rne(q << op, op as u32), op, SPEC), Ok(()), "op_frac {op}");
                let out = q + q.signum();
                assert_eq!(check_coef2(&fixed_rne(out << op, op as u32), op, SPEC), Err(R::CoefQcapRange));
            }
        }
        assert_eq!(check_coef2(&fixed_rne(1 << 20, 17), 17, SPEC), Err(R::NormVjpFrac));
        assert_eq!(check_coef2(&fixed_rne(1 << 20, 4), 4, SPEC), Err(R::NormVjpFrac));
        // sh = 0 is exact.
        let w0 = fixed_rne(-12_345, 0);
        assert_eq!((gl::to_i64(w0.q), w0.r_val, check_fixed_rne(&w0, None, SPEC)), (-12_345, 0, Ok(())));
    }

    #[test]
    fn v26_n1b_up_range_and_the_wrap_attack() {
        let up = 13_469_017_440_256i64;
        assert_eq!(up, 256 * 229_376 * 229_376);
        assert_eq!(gl::mul(fe(4_108_706), fe(up as i128)), fe(562_640_715_773), "gh_norm * up wraps without the range");
        let chk = |x: i64| check_up_range(&[x], &[up_lo(x)], SPEC);
        let p38_8 = 478_150_656_000i64; // ~2^38.8 inside [-2^39, 2^39)
        assert_eq!(UP_BITS, 39);
        assert_eq!((chk(-(1 << UP_BITS)), chk(p38_8), chk(-p38_8), chk((1 << UP_BITS) - 1)), (Ok(()), Ok(()), Ok(()), Ok(())));
        assert_eq!(
            (chk(1 << UP_BITS), chk((1 << UP_BITS) + 1), chk(-(1 << UP_BITS) - 1), chk(up)),
            (Err(R::UpRange), Err(R::UpRange), Err(R::UpRange), Err(R::UpRange))
        );
        assert_eq!(check_up_range(&[5], &[1 << 24], SPEC), Err(R::UpRange), "u_lo in [0, 2^24)");
        assert_eq!(check_up_range(&[5], &[up_lo(5) + 1], SPEC), Err(R::UpRange), "u_lo is the low limb");
    }

    #[test]
    fn v27_qcap_62_and_n9_n11_three_limb() {
        // Exact FineWeb L4.N1b regime: rowmax = 2^61 + 2^59 < 2^62.
        let rowmax = (1i128 << 61) + (1i128 << 59);
        let vec4 = vec![
            rowmax,
            -((1i128 << 61) + (1i128 << 58) - 12_345),
            (1i128 << 60) + (1i128 << 38),
            (1i128 << 60) + (1i128 << 39) + (1i128 << 38),
        ];
        let g = norm24(23, 1, vec![leg(LP::L2, 1, 4, vec4.clone(), vec![0])]).unwrap();
        assert_eq!(g.e_blk, vec![39]);
        assert_eq!(g.legs[0].shift[0].qcap, 1 << 23);
        assert_eq!(g.legs[0].q_int(), vec![5_242_880, -4_718_592, 2_097_152, 2_097_154]);
        assert_eq!(check_norm_group(&g, SPEC), Ok(()));

        // Same rowmax at w_q = 22 (sh = 40) and lifted on L3 to sh = 55, 59.
        let g22 = norm24(22, 1, vec![leg(LP::L2, 1, 4, vec4.clone(), vec![0])]).unwrap();
        assert_eq!(g22.e_blk, vec![40]);
        assert_eq!(g22.legs[0].shift[0].qcap, 1 << 22);
        assert_eq!(g22.legs[0].q_int()[0], 2_621_440);
        assert_eq!(check_norm_group(&g22, SPEC), Ok(()));
        for (sh, want_q, want_cap) in [(55i32, 80i64, 128u64), (59, 5, 8)] {
            let l = leg(LP::L3, 2, 1, vec![1i128 << 23, rowmax], vec![sh, 0]);
            let gl = norm24(23, 2, vec![l]).unwrap();
            assert_eq!(gl.e_blk, vec![sh]);
            assert_eq!(gl.legs[0].shift[1].qcap, want_cap);
            assert_eq!(gl.legs[0].q_int()[1], want_q);
            assert_eq!(check_norm_group(&gl, SPEC), Ok(()));
        }

        // rowmax = 2^62 and 2^62 + 1 remain refused by |N| < 2^62.
        for bad in [1i128 << 62, (1i128 << 62) + 1] {
            let res = norm24(23, 1, vec![leg(LP::L2, 1, 1, vec![bad], vec![0])]);
            assert!(
                matches!(res, Err(B3Error::Domain { .. } | B3Error::Width { bits: 62, .. })),
                "must refuse {bad}, got {res:?}"
            );
        }

        // N9/N10/N11 3-limb (LP::L3) at sh = 52 stays live (no lossy flush).
        let n_sh52 = vec![1i128 << 23, 0, 7 * (1i128 << 52), -(3 * (1i128 << 52) + (1i128 << 51) + 1)];
        let g3 = norm24(23, 2, vec![leg(LP::L3, 2, 2, n_sh52.clone(), vec![52, 0])]).unwrap();
        assert_eq!(g3.e_blk, vec![52]);
        assert_eq!(g3.legs[0].shift[1].is_zero_row, 0);
        assert_eq!(&g3.legs[0].q_int()[2..4], &[7, -4]);
        assert_eq!(check_norm_group(&g3, SPEC), Ok(()));
        let g2 = norm24(23, 2, vec![leg(LP::L2, 2, 2, n_sh52, vec![52, 0])]).unwrap();
        assert_eq!(g2.legs[0].shift[1].is_zero_row, 1);
        assert_eq!(&g2.legs[0].q_int()[2..4], &[0, 0]);
    }

    #[test]
    fn v26_pub_st_57_entries_and_the_st_leaf_tie() {
        let mut fr = vec![[0i32; 7]; 8];
        for (l, f) in fr.iter_mut().enumerate() {
            *f = std::array::from_fn(|i| 10 + l as i32 + i as i32);
        }
        let ps = pub_st(&fr, 21, SPEC).unwrap();
        assert_eq!(ps.len(), NANO_TRAINABLE_TENSORS);
        assert_eq!((ps[0], ps[55], ps[56]), (1, 14, 12), "frac - 9, the embedding at w_unemb_frac - 9");
        let mut st = ps.clone();
        assert_eq!(check_st_leaf(&st, &ps), Ok(()));
        st[3] += 20;
        assert_eq!(check_st_leaf(&st, &ps), Err(R::StLeafTie));
        assert_eq!(check_st_leaf(&ps[..56], &ps), Err(R::StLeafTie), "no entry may be missing");
        // A per-tile view (tile_mul != 1) has no single s_T.
        let (rows, cols) = (128, 256);
        let mut w = vec![0u32; rows * cols];
        for i in 0..rows {
            w[i * cols] = 120 << 23;
            w[i * cols + 128] = 110 << 23;
        }
        assert_eq!(tensor_st(&WeightView::from_fp32(&w, rows, cols).unwrap()), Err(R::SingleScalePerTensor));
        let pt = WeightView::from_fp32_per_tensor(&w, rows, cols).unwrap();
        assert_eq!(tensor_st(&pt), Ok(-pt.w_floor));
        assert_eq!(weight_frac(&w).unwrap(), 9 - pt.w_floor);
        let st = -pt.w_floor;
        let re = |s: i32| WeightView::from_codes_per_tensor(rows, cols, pt.codes.clone(), &pt.e_w, pt.nz.clone(), s);
        assert_eq!(re(st).unwrap(), pt, "committed codes rebuild the per-tensor view");
        assert!(matches!(re(st + 1), Err(B3Error::Domain { what: "weight tile exponent under s_T", .. })));
        assert!(matches!(re(S_T_MIN - 1), Err(B3Error::Domain { what: "per-tensor s_T", .. })));
    }

    #[test]
    fn v26_statement_refusals_through_the_engine() {
        let base = synth_fwd_witness_for(Dims::MICRO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let top = Dims::MICRO.layers - 1;
        let refusal = |w: &FwdWitness| match run_b3_backward_on_fwd_witness(w, RunOpts::default()) {
            Err(B3Error::Refused { site, refusal }) => (site, refusal),
            other => panic!("expected a refusal, got {:?}", other.map(|o| o.digest)),
        };
        let mut w = base.clone();
        w.op_fracs[top].normed = 17;
        assert_eq!(refusal(&w), (format!("l{top}.N4"), R::NormVjpFrac));
        let mut w = base.clone();
        w.op_fracs[top].n1 = 4;
        assert_eq!(refusal(&w), (format!("l{top}.N15"), R::NormVjpFrac));
        let mut w = base.clone();
        w.final_frac = 36;
        assert_eq!(refusal(&w), ("HN0".into(), R::HeadOpFrac));
        let mut w = base.clone();
        w.normed_final[5] = 1 << 50;
        assert_eq!(refusal(&w), ("HN0".into(), R::HeadOpRange));
        let mut w = base.clone();
        w.layers[top].up[7] = 1 << UP_BITS;
        assert_eq!(refusal(&w), (format!("l{top}.N1b"), R::UpRange));
        let mut w = base.clone();
        w.leaf_fracs[3] += 20;
        assert_eq!(refusal(&w), ("O_tail".into(), R::StLeafTie));
        let mut w = base.clone();
        w.layers[0].n1[0] = 449 << 9;
        assert!(matches!(run_b3_backward_on_fwd_witness(&w, RunOpts::default()), Err(B3Error::Domain { .. })));
        // The extreme in-range up passes every check.
        let mut w = base.clone();
        (w.layers[top].up[0], w.layers[top].up[1]) = (-(1 << UP_BITS), (1 << UP_BITS) - 1);
        let out = run(&w, checked(RecipeVer::V2_6));
        assert_eq!(out.stats.max_up_bits, UP_BITS + 1);
        assert!(out.stats.max_n_bits < N_LIMIT_BITS);
    }

    #[test]
    fn gain_tie_refuses_a_forged_first_vector_at_every_width() {
        let words = step_gains(Step::Two, &mut SplitMix(0x6A2), NANO_GAINS);
        let mr14: Vec<(i64, i32)> = words.iter().map(|&b| gain_dyadic(b).unwrap()).collect();
        let mut bad = mr14.clone();
        bad[0].1 -= 1;
        for k in [SPEC, B3Mutant::GainTie12Round.knobs()] {
            assert_eq!(check_gain_tie(&mr14, &bad, k), Err(R::GainDyadicTie));
        }
        assert_eq!(1usize << GAIN_TIE_ROUNDS, 8192);
        assert!(NANO_GAINS > 1 << 12 && NANO_GAINS <= 1 << 13);
    }

    #[test]
    fn witness_serialization_round_trips() {
        let w6 = synth_fwd_witness_for(Dims::MICRO, SEED, Step::Two, RecipeVer::V2_6).unwrap();
        let b6 = w6.to_bytes();
        assert_eq!(FwdWitness::from_bytes(&b6).unwrap(), w6);
        assert_eq!((w6.op_fracs.len(), w6.leaf_fracs.len(), w6.final_frac), (2, 15, 22));
        println!("micro v2.6 step2 witness: {} bytes, sha256 {}", b6.len(), hex(&sha256(&b6)));
        let w = synth_fwd_witness(Dims::MICRO, SEED, Step::Two).unwrap();
        let b = w.to_bytes();
        assert_eq!(FwdWitness::from_bytes(&b).unwrap(), w);
        assert!(FwdWitness::from_bytes(&b[..b.len() - 1]).is_err());
        let mut longer = b.clone();
        longer.push(0);
        assert_eq!(FwdWitness::from_bytes(&longer), Err(B3Error::Serial("trailing bytes")));
        let mut bad = b.clone();
        bad[0] ^= 1;
        assert_eq!(FwdWitness::from_bytes(&bad), Err(B3Error::Serial("magic")));
        println!("micro step2 witness: {} bytes, sha256 {}", b.len(), hex(&sha256(&b)));
    }

    fn run(w: &FwdWitness, opts: RunOpts) -> B3Output {
        run_b3_backward_on_fwd_witness(w, opts).unwrap()
    }

    fn checked(recipe: RecipeVer) -> RunOpts {
        RunOpts { check: true, recipe, ..RunOpts::default() }
    }

    fn assert_run_ok(out: &B3Output, w: &FwdWitness, rc: RecipeVer) {
        let dims = w.dims;
        assert_eq!(out.tensors.len(), dims.n_tensors());
        assert_eq!(out.tensors.iter().map(|t| t.n.len()).sum::<usize>(), dims.n_params());
        if rc.frozen_gains() {
            assert!(out.gain_pairs.is_empty());
        } else {
            let mr14: Vec<(i64, i32)> = w
                .layers
                .iter()
                .flat_map(|l| l.gamma_attn.iter().chain(&l.gamma_mlp))
                .chain(&w.gamma_final)
                .map(|&b| gain_dyadic(b).unwrap())
                .collect();
            assert_eq!(check_gain_tie(&mr14, &out.gain_pairs, SPEC), Ok(()));
        }
        let mut trainable = (0usize, 0usize);
        for (i, t) in out.tensors.iter().enumerate() {
            let want = if i + 2 == out.tensors.len() {
                "final_norm".to_string()
            } else if i + 1 == out.tensors.len() {
                "embedding".to_string()
            } else {
                format!("l{}.{}", i / 9, LAYER_NAMES[i % 9])
            };
            assert_eq!(t.name, want);
            assert_eq!(check_col_eg(&t.e_g, &t.kind, SPEC), Ok(()));
            if rc.frozen_gains() && t.name.ends_with("_norm") {
                let zero = t.n.iter().all(|&x| x == 0) && t.e_g.iter().all(|&e| e == 0) && t.fp32.iter().all(|&b| b == 0);
                assert!(zero && matches!(t.kind, EgKind::Frozen { .. }), "{} is not a frozen slot", t.name);
                continue;
            }
            trainable = (trainable.0 + 1, trainable.1 + t.n.len());
            assert!(t.n.iter().all(|&x| x.unsigned_abs() < 1 << 62), "{}", t.name);
            assert!(t.n.iter().any(|&x| x != 0), "{} is all zero", t.name);
            if let Some(lb) = &t.leg_b {
                assert!(lb.n.iter().all(|&x| x.unsigned_abs() < 1 << 62));
                assert_eq!(check_col_eg(&lb.e_g, &lb.kind, SPEC), Ok(()));
            }
            assert!(t.fp32.iter().all(|&x| (x >> 23) & 0xFF != 0xFF), "{}", t.name);
        }
        if rc.frozen_gains() && dims == Dims::NANO {
            assert_eq!(trainable, (NANO_TRAINABLE_TENSORS, NANO_TRAINABLE_PARAMS));
        }
        assert!(out.stats.max_n_bits < N_LIMIT_BITS);
    }

    #[test]
    fn micro_step1_and_step2_pass_every_check() {
        for (rc, pins) in [(RecipeVer::V2_2, [PIN_MICRO_S1, PIN_MICRO_S2]), (RecipeVer::V2_6, [PIN_V26_MICRO_S1, PIN_V26_MICRO_S2])] {
            let mut got = Vec::new();
            for step in [Step::One, Step::Two] {
                let w = synth_fwd_witness_for(Dims::MICRO, SEED, step, rc).unwrap();
                let out = run(&w, checked(rc));
                assert_run_ok(&out, &w, rc);
                println!("micro {rc:?} {step:?}: digest {} stats {:?}", out.digest, out.stats);
                assert!(out.stats.n_checks > 1000);
                assert!(out.stats.cnt_p1a_rows > 0, "the masked row sits above some active pins");
                assert_eq!(run(&w, RunOpts { recipe: rc, ..RunOpts::default() }).digest, out.digest, "check mode changes no value");
                got.push(out.digest);
            }
            assert_eq!(got, pins, "{rc:?}");
        }
    }

    #[test]
    fn v2_6_refuses_gains_other_than_one() {
        let w2 = synth_fwd_witness(Dims::MICRO, SEED, Step::Two).unwrap();
        let got = run_b3_backward_on_fwd_witness(&w2, RunOpts::default());
        assert!(matches!(got, Err(B3Error::Domain { what: "gain word under frozen gamma = 1", .. })), "{:?}", got.err());
        let w1 = synth_fwd_witness_for(Dims::MICRO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let w2 = synth_fwd_witness_for(Dims::MICRO, SEED, Step::Two, RecipeVer::V2_6).unwrap();
        assert!(w2.layers.iter().all(|l| l.gamma_attn.iter().chain(&l.gamma_mlp).all(|&b| b == fp32_rne_ref::ONE)));
        assert_ne!(w1.tokens, w2.tokens, "the second step reads another batch");
        let w1_v22 = synth_fwd_witness(Dims::MICRO, SEED, Step::One).unwrap();
        let a = run(&w1_v22, RunOpts { recipe: RecipeVer::V2_2, ..RunOpts::default() });
        let b = run(&w1, RunOpts::default());
        for (ta, tb) in a.tensors.iter().zip(&b.tensors) {
            if ta.name.ends_with("_norm") {
                assert!(tb.n.iter().all(|&x| x == 0) && ta.n.iter().any(|&x| x != 0), "{}", ta.name);
            }
        }
        assert_ne!(a.digest, b.digest, "N1b, HN0, the E4M3 VJP operands and the per-tensor s_T change the step");
    }

    #[test]
    fn micro_pre_gain_and_gamma_substitution_caught_at_step2_only() {
        let base = RunOpts { recipe: RecipeVer::V2_2, ..RunOpts::default() };
        let post = RunOpts { mutant_post_gain: true, ..base };
        let skip = RunOpts { mutant_skip_gamma: true, ..base };
        let w1 = synth_fwd_witness(Dims::MICRO, SEED, Step::One).unwrap();
        let d1 = run(&w1, base).digest;
        assert_eq!(run(&w1, post).digest, d1, "gamma = 1 hides the post-gain operand");
        assert_eq!(run(&w1, skip).digest, d1, "gamma = 1 hides the skipped gain VJP");
        let w2 = synth_fwd_witness(Dims::MICRO, SEED, Step::Two).unwrap();
        let a2 = run(&w2, base);
        let b2 = run(&w2, post);
        assert_ne!(a2.digest, b2.digest);
        assert_ne!(a2.digest, run(&w2, skip).digest);
        for (ta, tb) in a2.tensors.iter().zip(&b2.tensors) {
            let changed = ta.n != tb.n || ta.e_g != tb.e_g;
            assert_eq!(changed, ta.name.ends_with("_norm"), "{}", ta.name);
        }
    }

    #[test]
    fn nano_1layer_backward_passes_every_check() {
        for rc in [RecipeVer::V2_2, RecipeVer::V2_6] {
            let w = synth_fwd_witness_for(Dims::NANO_1L, SEED, Step::Two, rc).unwrap();
            let out = run(&w, checked(rc));
            assert_run_ok(&out, &w, rc);
            assert_eq!(out.tensors.len(), 11);
            println!("nano 1-layer {rc:?} step 2: digest {} stats {:?}", out.digest, out.stats);
            // L16 token-major (P2-A): 256 token rows, 4 head tiles of 64, one floor per token.
            let l16 = out.casts.iter().find(|c| c.site == "l0.L16").expect("L16 cast");
            assert_eq!((l16.rows, l16.k, l16.tile, l16.n_groups, l16.b_bits), (256, 256, HEAD_TILE, 256, 48));
            assert_eq!(l16.rows * l16.k / l16.tile, 1024, "1,024 tile blocks");
            if rc == RecipeVer::V2_6 {
                assert_eq!(out.pub_st.len(), 8);
                assert_eq!(out.pub_st[7], w.leaf_fracs[7] - 9, "the embedding entry is w_unemb_frac - 9");
                let h4 = out.casts.iter().find(|c| c.site == "H4").expect("H4 cast");
                assert_eq!((h4.rows, h4.k, h4.b_bits), (256, 256, 24), "H4 casts x_op_final^T on 1 limb");
                assert_eq!(out.stats.head_f, Some(22));
                assert!(out.stats.max_abs_x_op_final <= 1 << 17);
                assert_eq!(out.stats.op_frac_range, Some((12, 14)));
            }
        }
    }

    #[test]
    fn nano_8m_step1_and_step2_74_tensors_below_2p62() {
        assert_eq!(Dims::NANO.n_params(), NANO_PARAMS);
        for (rc, pins) in [(RecipeVer::V2_2, [PIN_NANO_S1, PIN_NANO_S2]), (RecipeVer::V2_6, [PIN_V26_NANO_S1, PIN_V26_NANO_S2])] {
            let mut got = Vec::new();
            for step in [Step::One, Step::Two] {
                let w = synth_fwd_witness_for(Dims::NANO, SEED, step, rc).unwrap();
                let out = run(&w, checked(rc));
                assert_run_ok(&out, &w, rc);
                assert_eq!(out.tensors.len(), NANO_TENSORS);
                assert_eq!(out.gain_pairs.len(), if rc.frozen_gains() { 0 } else { NANO_GAINS });
                if rc == RecipeVer::V2_6 {
                    assert_eq!(out.pub_st.len(), NANO_TRAINABLE_TENSORS);
                    assert_eq!(out.pub_st[56], w.leaf_fracs[56] - 9);
                    println!("nano 8M v2.6 {step:?}: PubST {:?}", out.pub_st);
                }
                println!("nano 8M {rc:?} {step:?}: digest {} max |N| bits {} stats {:?}", out.digest, out.stats.max_n_bits, out.stats);
                for (t, dg) in out.tensors.iter().zip(&out.tensor_digests) {
                    println!("  {:<14} {:>4} x {:<4} {}", t.name, t.rows, t.cols, dg);
                }
                got.push(out.digest);
            }
            assert_eq!(got, pins, "{rc:?}");
        }
    }

    // The separate-author twin: Author A's shared forward witness, its
    // `.npz` members extracted byte-exact into `<dir>/npy/`.

    const TWIN_DIGEST: &str = "af865b21e473d682932e7fe6cd37563b0b1f58b160e2d9971d41a21aedcd2b54";
    const TWIN_ARRAYS: usize = 1580;

    struct Npy {
        descr: String,
        shape: Vec<usize>,
        data: Vec<u8>,
        sha: String,
    }

    /// One `.npy` file; `sha = SHA-256(name | descr | [shape] | bytes)`, the
    /// fixture's `array_sha256` framing.
    fn parse_npy(name: &str, b: &[u8]) -> Npy {
        assert!(b.len() >= 10 && &b[..6] == b"\x93NUMPY", "{name}: not npy");
        let (hl, off) = match b[6] {
            1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
            2 | 3 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
            ver => panic!("{name}: npy version {ver}"),
        };
        let hdr = std::str::from_utf8(&b[off..off + hl]).expect("npy header");
        let field = |k: &str| -> &str {
            let i = hdr.find(&format!("'{k}': ")).unwrap_or_else(|| panic!("{name}: no {k}"));
            &hdr[i + k.len() + 4..]
        };
        let ds = field("descr");
        let descr = ds[1..1 + ds[1..].find('\'').expect("descr")].to_string();
        assert!(field("fortran_order").starts_with("False"), "{name}: fortran order");
        let ss = field("shape");
        let shape: Vec<usize> = ss[1..ss.find(')').expect("shape")]
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(|x| x.parse().expect("dim"))
            .collect();
        let elem = match descr.as_str() {
            "|u1" => 1,
            "<i4" | "<f4" => 4,
            "<i8" => 8,
            other => panic!("{name}: dtype {other}"),
        };
        let data = b[off + hl..].to_vec();
        assert_eq!(data.len(), shape.iter().product::<usize>() * elem, "{name}: size");
        let dims: Vec<String> = shape.iter().map(|x| x.to_string()).collect();
        let mut h = Sha256::new();
        for part in [name.as_bytes(), descr.as_bytes(), format!("[{}]", dims.join(", ")).as_bytes()] {
            h.update(part);
            h.update(b"|");
        }
        h.update(&data);
        Npy { descr, shape, data, sha: hex(&h.finalize()) }
    }

    struct Twin(std::collections::BTreeMap<String, Npy>);

    impl Twin {
        fn load(dir: &std::path::Path) -> Twin {
            let mut m = std::collections::BTreeMap::new();
            for ent in std::fs::read_dir(dir.join("npy")).expect("npy dir") {
                let p = ent.expect("dir entry").path();
                let fname = p.file_name().and_then(|x| x.to_str()).expect("file name").to_string();
                let Some(name) = fname.strip_suffix(".npy") else { continue };
                let b = std::fs::read(&p).expect("read npy");
                m.insert(name.to_string(), parse_npy(name, &b));
            }
            Twin(m)
        }

        /// SHA-256 over the sorted `"<name> <array_sha256>\n"` lines.
        fn digest(&self) -> String {
            let mut h = Sha256::new();
            for (n, a) in &self.0 {
                h.update(format!("{n} {}\n", a.sha).as_bytes());
            }
            hex(&h.finalize())
        }

        fn get(&self, n: &str) -> &Npy {
            self.0.get(n).unwrap_or_else(|| panic!("fixture has no {n}"))
        }

        fn i64s(&self, n: &str) -> Vec<i64> {
            let a = self.get(n);
            match a.descr.as_str() {
                "<i4" => a.data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
                "<i8" => a.data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
                "|u1" => a.data.iter().map(|&x| x as i64).collect(),
                other => panic!("{n}: {other} is not an integer"),
            }
        }

        fn i32s(&self, n: &str) -> Vec<i32> {
            self.i64s(n).into_iter().map(|x| i32::try_from(x).expect("i32")).collect()
        }

        fn u8s(&self, n: &str) -> Vec<u8> {
            let a = self.get(n);
            assert_eq!(a.descr, "|u1", "{n}");
            a.data.clone()
        }

        fn scalar(&self, n: &str) -> i64 {
            assert!(self.get(n).shape.is_empty(), "{n} is not a scalar");
            self.i64s(n)[0]
        }

        fn f32_bits(&self, n: &str) -> Vec<u32> {
            let a = self.get(n);
            assert_eq!(a.descr, "<f4", "{n}");
            a.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
        }

        fn shape(&self, n: &str) -> Vec<usize> {
            self.get(n).shape.clone()
        }
    }

    /// Step `k` of the fixture as a witness plus its resolved sources.
    fn twin_inputs(tw: &Twin, k: u32) -> (FwdWitness, Resolved) {
        let dm = Dims::NANO;
        let Dims { s, d, f, h, kv, dh, v, layers } = dm;
        let p = |x: &str| format!("s{k}.{x}");
        let tokens: Vec<u32> = tw.i64s(&p("in.tok")).iter().map(|&t| u32::try_from(t).unwrap()).collect();
        let tgt = tw.i64s(&p("in.tgt"));
        let em = tw.i64s(&p("in.em"));
        assert_eq!((tokens.len(), tgt.len(), em.len()), (s, s, s));
        assert!((0..s - 1).all(|i| tgt[i] == tokens[i + 1] as i64), "tgt is the next token");
        assert_eq!(em[s - 1], 0, "row S - 1 carries no loss");
        let mut loss_mask = vec![1u8; s];
        for i in 0..s - 1 {
            loss_mask[i + 1] = u8::try_from(em[i]).unwrap();
        }
        assert_eq!(tw.shape("tab.rope_cos"), [s, dh]);
        let rope_cos = tw.i64s("tab.rope_cos");
        let rope_sin: Vec<i64> =
            tw.i64s("tab.rope_sin").iter().enumerate().map(|(i, &x)| if i % dh < dh / 2 { -x } else { x }).collect();
        let silu_t = tw.i64s("tab.silu_m0");
        let dsilu_t = tw.i64s("tab.dsilu_m0");
        let heads = |name: &str, nh: usize| -> Vec<i64> {
            assert_eq!(tw.shape(name), [1, nh, s, dh], "{name}");
            let a = tw.i64s(name);
            let mut o = vec![0i64; s * nh * dh];
            for hh in 0..nh {
                for t in 0..s {
                    for j in 0..dh {
                        o[t * nh * dh + hh * dh + j] = a[(hh * s + t) * dh + j];
                    }
                }
            }
            o
        };
        let view = |param: &str, rows: usize, cols: usize| -> WeightView {
            let b = p(&format!("w.{param}"));
            let at = |x: &str| format!("{b}.{x}");
            let (code, e_tile, nz) = (tw.u8s(&at("code")), tw.i32s(&at("e_tile")), tw.u8s(&at("nz_tile")));
            if tw.0.contains_key(&at("s_T")) {
                WeightView::from_codes_per_tensor(rows, cols, code, &e_tile, nz, tw.scalar(&at("s_T")) as i32)
            } else {
                WeightView::from_codes(rows, cols, code, &e_tile, nz, tw.scalar(&at("floor")) as i32)
            }
            .unwrap_or_else(|e| panic!("{b}: {e:?}"))
        };
        let gain = |param: &str| -> (Vec<i64>, i32) {
            let gi = p(&format!("gamma_int.{param}"));
            if !tw.0.contains_key(&gi) {
                return (vec![1 << 23; d], -23);
            }
            (tw.i64s(&gi), tw.scalar(&p(&format!("e_gamma.{param}"))) as i32)
        };
        let mut lays = Vec::with_capacity(layers);
        let mut rls = Vec::with_capacity(layers);
        for l in 0..layers {
            let fw = |n: &str| p(&format!("fwd.L{l}.{n}"));
            let a = |n: &str| tw.i64s(&fw(n));
            let gcode = tw.u8s(&fw("gcode"));
            lays.push(LayerFwd {
                wq: vec![],
                wk: vec![],
                wv: vec![],
                wo: vec![],
                wg: vec![],
                wu: vec![],
                wd: vec![],
                gamma_attn: vec![],
                gamma_mlp: vec![],
                x_pre_attn: a("n1_pre"),
                u_attn: a("u1"),
                n1: a("n1"),
                q_rot: heads(&fw("q_rot"), h),
                k_rot: heads(&fw("k_rot"), kv),
                v: heads(&fw("v"), kv),
                v_exp: vec![],
                av: a("av_norm"),
                x_pre_mlp: a("np_pre"),
                u_mlp: a("u2"),
                normed: a("nm"),
                up: a("up"),
                silu: gcode.iter().map(|&c| silu_t[c as usize]).collect(),
                silu_p: gcode.iter().map(|&c| dsilu_t[c as usize]).collect(),
                h_op: a("hop"),
            });
            let lp = |n: &str| format!("layers.{l}.{n}.weight");
            assert_eq!(tw.shape(&fw("p")), [1, h, s, s]);
            rls.push(ResolvedLayer {
                views: [
                    view(&lp("attn.wq"), h * dh, d),
                    view(&lp("attn.wk"), kv * dh, d),
                    view(&lp("attn.wv"), kv * dh, d),
                    view(&lp("attn.wo"), d, h * dh),
                    view(&lp("mlp.w_gate"), f, d),
                    view(&lp("mlp.w_up"), f, d),
                    view(&lp("mlp.w_down"), d, f),
                ],
                gamma_attn: gain(&lp("attn_norm")),
                gamma_mlp: gain(&lp("ffn_norm")),
                p_h: a("p").into_iter().map(|x| u64::try_from(x).unwrap()).collect(),
            });
        }
        let hd = |n: &str| tw.i64s(&p(&format!("fwd.head.{n}")));
        let g14 = -14;
        let w = FwdWitness {
            dims: dm,
            grids: Grids { n1: g14, q: g14, k: g14, v: g14, av: g14, normed: g14, up: g14, h: g14, nf: g14, rope: g14 },
            rope_pairing: RopePairing::Half,
            tokens,
            loss_mask,
            emb: vec![],
            gamma_final: vec![],
            rope_cos,
            rope_sin,
            x_pre_fin: hd("nf_pre"),
            u_fin: hd("uf"),
            nf: hd("nf"),
            ce_exp: vec![],
            layers: lays,
            op_fracs: vec![],
            final_frac: 0,
            normed_final: vec![],
            leaf_fracs: vec![],
        };
        let rv = Resolved {
            layers: rls,
            emb: view("tok_emb.weight", v, d),
            gamma_final: gain("final_norm.weight"),
            ce_p: hd("ce_p").into_iter().map(|x| u64::try_from(x).unwrap()).collect(),
        };
        (w, rv)
    }

    /// Author A's name of one of our tensors.
    fn twin_name(ours: &str) -> String {
        match ours {
            "final_norm" => "final_norm.weight".into(),
            "embedding" => "tok_emb.weight".into(),
            _ => {
                let (l, n) = ours[1..].split_once('.').unwrap();
                let a = match n {
                    "wq" | "wk" | "wv" | "wo" => format!("attn.{n}"),
                    "w_gate" | "w_up" | "w_down" => format!("mlp.{n}"),
                    "attn_norm" => "attn_norm".into(),
                    "mlp_norm" => "ffn_norm".into(),
                    other => panic!("tensor {other}"),
                };
                format!("layers.{l}.{a}.weight")
            }
        }
    }

    #[derive(Default)]
    struct PartCmp {
        n: u64,
        bad: u64,
        max_abs: u128,
        first: Option<(usize, i128, i128)>,
    }

    fn cmp_into(c: &mut PartCmp, theirs: &[i128], ours: &[i128]) {
        assert_eq!(theirs.len(), ours.len());
        for (i, (&a, &b)) in theirs.iter().zip(ours).enumerate() {
            c.n += 1;
            if a != b {
                c.bad += 1;
                c.max_abs = c.max_abs.max(a.abs_diff(b));
                if c.first.is_none() {
                    c.first = Some((i, a, b));
                }
            }
        }
    }

    /// FP32 words as ordered integers, so a difference is a ulp count.
    fn ulp_ord(b: u32) -> i128 {
        if b >> 31 == 1 {
            -((b & 0x7FFF_FFFF) as i128)
        } else {
            b as i128
        }
    }

    fn wide<T: Copy + Into<i128>>(v: &[T]) -> Vec<i128> {
        v.iter().map(|&x| x.into()).collect()
    }

    /// Every part of every tensor in the order the backward computes it
    /// (head and `dU`, `l7` to `l0`, then the embedding scatter and its
    /// FP32 words), as `(tensor, part, cols, compare)`.
    fn twin_compare(tw: &Twin, k: u32, out: &B3Output) -> Vec<(String, &'static str, usize, PartCmp)> {
        let mut order: Vec<usize> = vec![out.tensors.len() - 2, out.tensors.len() - 1];
        for l in (0..Dims::NANO.layers).rev() {
            order.extend(l * 9..l * 9 + 9);
        }
        let mut res = Vec::new();
        let mut late = Vec::new();
        for i in order {
            let t = &out.tensors[i];
            let an = twin_name(&t.name);
            let g = |x: &str| format!("s{k}.grad.{an}.{x}");
            let mut push = |part: &'static str, theirs: Vec<i128>, ours: Vec<i128>| {
                let mut c = PartCmp::default();
                cmp_into(&mut c, &theirs, &ours);
                let after_l0 = t.leg_b.is_some() && (part.starts_with("scat.") || part == "fp32");
                (if after_l0 { &mut late } else { &mut res }).push((an.clone(), part, t.cols, c));
            };
            let (leg_a, (fa, fb, off)) = match &t.kind {
                EgKind::Outer { a, b } | EgKind::Diag { a, b } => (if t.leg_b.is_some() { "dU." } else { "" }, (a, b, -18i128)),
                EgKind::Scatter { .. } => panic!("leg A is never a scatter"),
                EgKind::Frozen { .. } => {
                    let theirs_n = if tw.0.contains_key(&g("N")) { wide(&tw.i64s(&g("N"))) } else { vec![0; t.n.len()] };
                    push("N", theirs_n, wide(&t.n));
                    let theirs_fp = if tw.0.contains_key(&g("fp32")) {
                        tw.f32_bits(&g("fp32")).into_iter().map(ulp_ord).collect()
                    } else {
                        vec![0; t.fp32.len()]
                    };
                    push("fp32", theirs_fp, t.fp32.iter().map(|&b| ulp_ord(b)).collect());
                    continue;
                }
            };
            push("N", wide(&tw.i64s(&g(&format!("{leg_a}N")))), wide(&t.n));
            let (ta, tb) = (tw.i64s(&g(&format!("{leg_a}a_floor"))), tw.i64s(&g(&format!("{leg_a}b_floor"))));
            let toff = tw.scalar(&g(&format!("{leg_a}e_off"))) as i128;
            let their_eg: Vec<i128> = if t.rows == 1 {
                (0..t.cols).map(|c| ta[c] as i128 + tb[c] as i128 + toff).collect()
            } else {
                (0..t.rows * t.cols).map(|x| ta[x / t.cols] as i128 + tb[x % t.cols] as i128 + toff).collect()
            };
            push("e_G", their_eg, wide(&t.e_g));
            push("a_floor", wide(&ta), wide(fa));
            push("b_floor", wide(&tb), wide(fb));
            push("e_off", vec![toff], vec![off]);
            if let Some(lb) = &t.leg_b {
                let EgKind::Scatter { a: sa, .. } = &lb.kind else { panic!("leg B is the scatter") };
                push("scat.N", wide(&tw.i64s(&g("scat.N"))), wide(&lb.n));
                let sta = tw.i64s(&g("scat.a_floor"));
                let soff = tw.scalar(&g("scat.e_off")) as i128;
                let their_sg = (0..t.rows * t.cols).map(|x| sta[x % t.cols] as i128 + soff).collect();
                push("scat.e_G", their_sg, wide(&lb.e_g));
                push("scat.a_floor", wide(&sta), wide(sa));
                push("scat.e_off", vec![soff], vec![-9]);
            }
            let fp: Vec<i128> = tw.f32_bits(&g("fp32")).into_iter().map(ulp_ord).collect();
            push("fp32", fp, t.fp32.iter().map(|&b| ulp_ord(b)).collect());
        }
        res.extend(late);
        res
    }

    /// Forward-side cross-checks that need no backward: the CE scale and
    /// `dlogits` (I9), and the unscaled saturating E4M3 gate code (I7).
    fn twin_forward_checks(tw: &Twin, k: u32, w: &FwdWitness, rv: &Resolved) -> (u64, u64) {
        let Dims { s, v, .. } = w.dims;
        let p = |x: &str| format!("s{k}.{x}");
        let keep = row_mask(&w.loss_mask);
        let cs = ce_scale(keep.iter().filter(|&&m| m).count() as u64).unwrap();
        assert_eq!(tw.scalar(&p("fwd.head.mant")), cs.mant as i64);
        assert_eq!(tw.scalar(&p("fwd.head.sh_loss")), cs.shift as i64);
        assert_eq!(tw.scalar(&p("fwd.head.g_dl")), -(P_FRAC as i64) - cs.shift as i64);
        let dl = tw.i64s(&p("fwd.head.dl"));
        let mut dl_bad = 0u64;
        for r in 0..s {
            for c in 0..v {
                let want = if keep[r] {
                    let one = if c == w.tokens[r + 1] as usize { 1i64 << P_FRAC } else { 0 };
                    cs.mant as i64 * (rv.ce_p[r * v + c] as i64 - one)
                } else {
                    0
                };
                dl_bad += (dl[r * v + c] != want) as u64;
            }
        }
        let mut gc_bad = 0u64;
        for l in 0..w.dims.layers {
            let gate = tw.i64s(&p(&format!("fwd.L{l}.gate")));
            let gcode = tw.u8s(&p(&format!("fwd.L{l}.gcode")));
            for (&x, &c) in gate.iter().zip(&gcode) {
                let sat = if x < 0 { 0xFE } else { 0x7E };
                gc_bad += (e4m3_quantize(x as i128, PRE_GRID + 9).unwrap_or(sat) != c) as u64;
            }
        }
        (dl_bad, gc_bad)
    }

    /// Where a fixture lives and what it must hash to.
    struct TwinSrc {
        env: &'static str,
        default_dir: &'static str,
        json: &'static str,
        digest: &'static str,
        arrays: usize,
    }

    const TWIN_V22: TwinSrc = TwinSrc {
        env: "TV_B3_TWIN_DIR",
        default_dir: "/scratch/tv/b3_1b/twin",
        json: "b3_twin_fixture.json",
        digest: TWIN_DIGEST,
        arrays: TWIN_ARRAYS,
    };

    const TWIN_V26: TwinSrc = TwinSrc {
        env: "TV_B3_TWIN_V26_DIR",
        default_dir: "/scratch/tv/b3_1b_v26/twin_v26",
        json: "b3_twin_fixture_v26.json",
        digest: "bbc79f7420571995db3d8743eed5202f53f500ac7d527c588ad666164b3f547c",
        arrays: 1742,
    };

    /// The fixture with every `array_sha256` and the digest re-derived, or
    /// `None` (printed) where it is not on this host.
    fn twin_load(test: &str, src: &TwinSrc) -> Option<Twin> {
        let dir = std::env::var(src.env).unwrap_or_else(|_| src.default_dir.into());
        let dir = std::path::Path::new(&dir);
        if !dir.join("npy").is_dir() {
            println!("{test}: SKIPPED (no fixture at {})", dir.display());
            return None;
        }
        let t0 = std::time::Instant::now();
        let tw = Twin::load(dir);
        assert_eq!(tw.0.len(), src.arrays);
        let json = std::fs::read_to_string(dir.join(src.json)).expect("fixture json");
        assert!(json.contains(&format!("\"digest_sha256\": \"{}\"", src.digest)));
        for (n, a) in &tw.0 {
            assert!(json.contains(&format!("\"{n}\": \"{}\"", a.sha)), "{n}: array_sha256 differs");
        }
        assert_eq!(tw.digest(), src.digest);
        println!("{test}: {} arrays, every array_sha256 and the digest re-derived, {:.1} s", src.arrays, t0.elapsed().as_secs_f64());
        Some(tw)
    }

    #[test]
    fn twin_parity_against_author_a_fixture() {
        let Some(tw) = twin_load("B3_1_TWIN_PARITY", &TWIN_V22) else { return };
        let mut total_bad = 0u64;
        let mut first: Option<String> = None;
        for k in [1u32, 2] {
            let (w, rv) = twin_inputs(&tw, k);
            let (dl_bad, gc_bad) = twin_forward_checks(&tw, k, &w, &rv);
            println!("twin s{k}: dlogits mismatches {dl_bad}, gate code mismatches {gc_bad}");
            let t1 = std::time::Instant::now();
            let v22 = RunOpts { recipe: RecipeVer::V2_2, ..RunOpts::default() };
            let out = run_b3_backward_resolved(&w, &rv, v22).unwrap_or_else(|e| panic!("s{k}: {e:?}"));
            let run_s = t1.elapsed().as_secs_f64();
            let cmp = twin_compare(&tw, k, &out);
            let (mut n, mut bad, mut fp_ulp, mut tensors_bad) = (0u64, 0u64, 0u128, std::collections::BTreeSet::new());
            for (name, part, cols, c) in &cmp {
                n += c.n;
                bad += c.bad;
                if *part == "fp32" {
                    fp_ulp = fp_ulp.max(c.max_abs);
                }
                if c.bad > 0 {
                    tensors_bad.insert(name.clone());
                    let (i, a, b) = c.first.unwrap();
                    println!(
                        "  DIFF s{k} {name} {part}: {} of {} differ, max |diff| {}, first at [{}, {}] (flat {i}): Author A {a}, Author B {b}",
                        c.bad, c.n, c.max_abs, i / cols, i % cols
                    );
                    if first.is_none() {
                        first = Some(format!("s{k} {name} {part} flat {i}: A {a} vs B {b}"));
                    }
                }
            }
            let params: usize = out.tensors.iter().map(|t| t.n.len()).sum();
            println!(
                "twin s{k}: {} tensors, {params} params, {n} values compared, {bad} differ, {} tensors differ, max fp32 ulp {fp_ulp}, digest {}, run {run_s:.2} s",
                out.tensors.len(),
                tensors_bad.len(),
                out.digest
            );
            println!("twin s{k} stats {:?}", out.stats);
            assert_eq!(out.tensors.len(), NANO_TENSORS);
            assert_eq!(params, NANO_PARAMS);
            match run_b3_backward_resolved(&w, &rv, checked(RecipeVer::V2_2)) {
                Ok(chk) => {
                    assert_eq!(chk.digest, out.digest, "check mode changes no value");
                    println!("twin s{k}: v2.2 check mode passes ({} checks)", chk.stats.n_checks);
                }
                Err(e) => println!("twin s{k}: v2.2 check mode REFUSED: {e:?}"),
            }
            // v2.6 rules on Author A's v2.3 activations, gains frozen at 1.
            let (w6, rv6) = twin_v26_inputs(&w, &rv);
            if k == 2 {
                let mut rvg = rv6.clone();
                for (a, b) in rvg.layers.iter_mut().zip(&rv.layers) {
                    (a.gamma_attn, a.gamma_mlp) = (b.gamma_attn.clone(), b.gamma_mlp.clone());
                }
                rvg.gamma_final = rv.gamma_final.clone();
                assert!(run_b3_backward_resolved(&w6, &rvg, checked(RecipeVer::V2_6)).is_err(), "v2.6 refuses gains other than 1");
            }
            let v6 = run_b3_backward_resolved(&w6, &rv6, checked(RecipeVer::V2_6)).unwrap_or_else(|e| panic!("s{k} v2.6: {e:?}"));
            println!(
                "twin s{k}: v2.6 check mode passes ({} checks), cnt_shiftpair_out {}, cnt_xfl_tight {}, cnt_n8_tie {}, max |x_op_final| {}, max |d1| {}, digest {}",
                v6.stats.n_checks,
                v6.stats.cnt_shiftpair_out,
                v6.stats.cnt_xfl_tight,
                v6.stats.cnt_n8_tie,
                v6.stats.max_abs_x_op_final,
                v6.stats.max_abs_d1,
                v6.digest
            );
            assert_eq!(v6.stats.cnt_shiftpair_out, 0);
            assert_eq!(v6.pub_st.len(), NANO_TRAINABLE_TENSORS);
            total_bad += bad + dl_bad;
        }
        match first {
            None if total_bad == 0 => println!("B3_1_TWIN_PARITY: PASS (0 ulp across all 74 tensors, K1-8 df23e70f PROMOTED)"),
            f => panic!("B3_1_TWIN_PARITY: FAIL ({total_bad} values differ; first in backward order: {f:?})"),
        }
    }

    /// A per-tensor E4M3 view of the same values (FP32 words, then the v2.6
    /// scale rule).
    fn per_tensor(v: &WeightView) -> WeightView {
        let words: Vec<u32> = v.scaled().iter().map(|&x| check_castin(gl::from_i64(x as i64), v.w_floor - 9).unwrap()).collect();
        WeightView::from_fp32_per_tensor(&words, v.rows, v.cols).unwrap()
    }

    /// The v2.3 fixture read under v2.6: E4M3 VJP operands on `2^-12`, `up`
    /// on `2^-14`, `normed_final = nf_pre` at `F = 14`, per-tensor weight
    /// views and unit gains.
    fn twin_v26_inputs(w: &FwdWitness, rv: &Resolved) -> (FwdWitness, Resolved) {
        let d = w.dims.d;
        let unit = (vec![1i64 << 23; d], -23);
        let layers: Vec<ResolvedLayer> = rv
            .layers
            .iter()
            .map(|l| ResolvedLayer {
                views: std::array::from_fn(|i| per_tensor(&l.views[i])),
                gamma_attn: unit.clone(),
                gamma_mlp: unit.clone(),
                p_h: l.p_h.clone(),
            })
            .collect();
        let rv6 = Resolved { layers, emb: per_tensor(&rv.emb), gamma_final: unit, ce_p: rv.ce_p.clone() };
        let mut w6 = w.clone();
        for lf in &mut w6.layers {
            lf.n1 = e4m3_operand(&lf.x_pre_attn, 14, 12);
            lf.normed = e4m3_operand(&lf.x_pre_mlp, 14, 12);
        }
        w6.op_fracs = vec![OpFracs { n1: 12, normed: 12, up: 14 }; w.dims.layers];
        w6.final_frac = 14;
        w6.normed_final = w.x_pre_fin.clone();
        w6.leaf_fracs = rv6.layers.iter().flat_map(|l| l.views.iter().map(|v| 9 - v.w_floor)).collect();
        w6.leaf_fracs.push(9 - rv6.emb.w_floor);
        (w6, rv6)
    }

    /// Step `k` of Author A's v2.6 fixture: the v2.2 layout plus the E4M3
    /// VJP operands `n1_op` and `normed_op`, the exact `up_int` on
    /// `2^-up_frac`, the wide head input `normed_final_int` on `2^-F` and the
    /// per-tensor leaf fracs `w_frac = 9 + s_T`.
    fn twin_v26_fixture_inputs(tw: &Twin, k: u32) -> (FwdWitness, Resolved) {
        let (mut w, rv) = twin_inputs(tw, k);
        let p = |x: &str| format!("s{k}.{x}");
        let sc = |x: &str| i32::try_from(tw.scalar(&p(x))).expect("i32 scalar");
        for (l, lf) in w.layers.iter_mut().enumerate() {
            let fw = |n: &str| p(&format!("fwd.L{l}.{n}"));
            lf.n1 = tw.i64s(&fw("n1_op"));
            lf.normed = tw.i64s(&fw("normed_op"));
            lf.up = tw.i64s(&fw("up_int"));
        }
        const LEAVES: [&str; 7] = ["attn.wq", "attn.wk", "attn.wv", "attn.wo", "mlp.w_gate", "mlp.w_up", "mlp.w_down"];
        let leaf = |param: &str, v: &WeightView| -> i32 {
            let (wf, st, fl) = (sc(&format!("w.{param}.w_frac")), sc(&format!("w.{param}.s_T")), sc(&format!("w.{param}.floor")));
            assert_eq!((wf, fl, v.w_floor), (9 + st, -st, -st), "{param}: w_frac, floor and s_T");
            wf
        };
        w.leaf_fracs = Vec::with_capacity(7 * w.dims.layers + 1);
        for (l, rl) in rv.layers.iter().enumerate() {
            for (name, v) in LEAVES.iter().zip(&rl.views) {
                w.leaf_fracs.push(leaf(&format!("layers.{l}.{name}.weight"), v));
            }
        }
        w.leaf_fracs.push(leaf("tok_emb.weight", &rv.emb));
        w.op_fracs = (0..w.dims.layers)
            .map(|l| {
                let f = |n: &str| sc(&format!("fwd.L{l}.{n}"));
                let fr = OpFracs { n1: f("n1_op_frac"), normed: f("normed_op_frac"), up: f("up_frac") };
                assert_eq!(fr.up, fr.normed + w.leaf_fracs[7 * l + 5], "L{l}: up_frac = normed_op_frac + w_up_frac");
                fr
            })
            .collect();
        w.final_frac = sc("fwd.head.F");
        assert_eq!(w.final_frac, sc("fwd.head.x_final_frac") + sc("fwd.head.final_rf_frac"), "F = x_final_frac + final_rf_frac");
        w.normed_final = tw.i64s(&p("fwd.head.normed_final_int"));
        (w, rv)
    }

    /// The v2.6 twin. Author A's v2.6 fixture (`TV_B3_TWIN_V26_DIR`, default
    /// `/scratch/tv/b3_1b_v26/twin_v26`, `.npz` members in `<dir>/npy/`) runs
    /// through the declared recipe and every one of the 57 trainable weight
    /// gradients is compared at 0 ulp; the 17 frozen gain slots must be zero.
    /// With `TV_B3_DUMP_DIR` it writes the JSON digests and the serialized
    /// witness of every run it makes, synthetic Nano steps 1 and 2 included.
    #[test]
    fn twin_v26_parity_hook() {
        let dump = std::env::var("TV_B3_DUMP_DIR").ok().map(std::path::PathBuf::from);
        let write = |name: &str, w: &FwdWitness, out: &B3Output| {
            if let Some(dir) = &dump {
                let wb = w.to_bytes();
                let wsha = hex(&sha256(&wb));
                std::fs::create_dir_all(dir).expect("dump dir");
                std::fs::write(dir.join(format!("{name}.witness.bin")), &wb).expect("write witness");
                std::fs::write(dir.join(format!("{name}.json")), b3_digest_json(out, RecipeVer::V2_6, &wsha)).expect("write json");
                println!("dumped {name}: digest {}, witness sha256 {wsha}", out.digest);
            }
        };
        if dump.is_some() {
            for (k, step) in [(1, Step::One), (2, Step::Two)] {
                let w = synth_fwd_witness_for(Dims::NANO, SEED, step, RecipeVer::V2_6).unwrap();
                let out = run(&w, RunOpts::default());
                write(&format!("b3_v26_synth_nano_s{k}"), &w, &out);
            }
        }
        let Some(tw) = twin_load("B3_1_TWIN_V26_PARITY", &TWIN_V26) else { return };
        let mut total_bad = 0u64;
        let mut first: Option<String> = None;
        for k in [1u32, 2] {
            let (w, rv) = twin_v26_fixture_inputs(&tw, k);
            let (dl_bad, gc_bad) = twin_forward_checks(&tw, k, &w, &rv);
            let t1 = std::time::Instant::now();
            let out = run_b3_backward_resolved(&w, &rv, RunOpts::default()).unwrap_or_else(|e| panic!("s{k} v2.6: {e:?}"));
            let run_s = t1.elapsed().as_secs_f64();
            let (mut n, mut bad, mut fp_ulp, mut tensors_bad) = (0u64, 0u64, 0u128, std::collections::BTreeSet::new());
            for (name, part, cols, c) in &twin_compare(&tw, k, &out) {
                n += c.n;
                bad += c.bad;
                if *part == "fp32" {
                    fp_ulp = fp_ulp.max(c.max_abs);
                }
                if let Some((i, a, b)) = c.first {
                    tensors_bad.insert(name.clone());
                    println!(
                        "  DIFF v2.6 s{k} {name} {part}: {} of {} differ, max |diff| {}, first at [{}, {}] (flat {i}): Author A {a}, Author B {b}",
                        c.bad, c.n, c.max_abs, i / cols, i % cols
                    );
                    if first.is_none() {
                        first = Some(format!("s{k} {name} {part} flat {i}: A {a} vs B {b}"));
                    }
                }
            }
            let frozen = |t: &GradTensor| matches!(t.kind, EgKind::Frozen { .. });
            let train: Vec<&GradTensor> = out.tensors.iter().filter(|t| !frozen(t)).collect();
            let train_params: usize = train.iter().map(|t| t.n.len()).sum();
            let frozen_zero = out.tensors.iter().filter(|t| frozen(t)).all(|t| t.n.iter().all(|&x| x == 0) && t.fp32.iter().all(|&b| b == 0));
            println!(
                "twin v2.6 s{k}: {} trainable matrices, {train_params} params, {} frozen gain slots (all zero: {frozen_zero}), {n} values compared, {bad} differ, {} tensors differ, max fp32 ulp {fp_ulp}, dlogits mismatches {dl_bad}, gate code mismatches {gc_bad}, digest {}, run {run_s:.2} s",
                train.len(),
                out.tensors.len() - train.len(),
                tensors_bad.len(),
                out.digest
            );
            println!("twin v2.6 s{k} stats {:?}", out.stats);
            assert_eq!((train.len(), train_params), (NANO_TRAINABLE_TENSORS, NANO_TRAINABLE_PARAMS));
            assert_eq!(out.pub_st.len(), NANO_TRAINABLE_TENSORS);
            match run_b3_backward_resolved(&w, &rv, checked(RecipeVer::V2_6)) {
                Ok(chk) => {
                    assert_eq!(chk.digest, out.digest, "check mode changes no value");
                    println!("twin v2.6 s{k}: check mode passes ({} checks)", chk.stats.n_checks);
                }
                Err(e) => {
                    println!("twin v2.6 s{k}: check mode REFUSED: {e:?}");
                    total_bad += 1;
                    first.get_or_insert(format!("s{k} check mode refused: {e:?}"));
                }
            }
            write(&format!("b3_v26_twin_s{k}"), &w, &out);
            total_bad += bad + dl_bad + (!frozen_zero) as u64;
        }
        match first {
            None if total_bad == 0 => println!(
                "B3_1_TWIN_V26_PARITY: PASS (0 ulp across 57/57 trainable weight matrices, {NANO_TRAINABLE_PARAMS} params, both steps; 17 frozen gain slots zero)"
            ),
            f => panic!("B3_1_TWIN_V26_PARITY: FAIL ({total_bad} values differ; first in backward order: {f:?})"),
        }
    }
}
