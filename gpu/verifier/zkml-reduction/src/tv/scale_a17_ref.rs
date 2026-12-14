//! A17, the scale-choice argument of D12 = K1-7 (`clamped_max_abs`): the exact
//! CPU reference and the verifier arm of the power-of-2 E4M3 tile scale rule
//! (DeepSeek-V3 tile geometry with power-of-2 scales). Author: Deepak Buddha.
//!
//! The rule, for 1 tile of FP32 words (1x128 for activations and gradients,
//! 128x128 for weights) with magnitude word `amax = max_i (x_i & 0x7FFF_FFFF)`
//! (an unsigned integer max: IEEE magnitudes order like their bits):
//!
//! 1. `amax == 0`: the tile is inactive (`nz = 0`, `e = 0`). A NaN or Inf word
//!    (`amax >= 0x7F80_0000`) is refused by name.
//! 2. `e_raw = clamp(ceil(log2(amax / 448)), -126, 126)` ([`clamp_126_rec`]).
//!    The ceiling comes from the bits, with no division: a normal word gives
//!    `(exp - 135) + (man > 0x60_0000)` (`448 = 1.75 * 2^8`); a subnormal word
//!    is first normalized by its leading zeros. Its range is [`E_RAW_MIN`] to
//!    [`E_RAW_MAX`]; the clamp holds it to [`UE8M0_MIN_EXP`] to
//!    [`UE8M0_MAX_EXP`] (UE8M0 bytes 1 to 253 at bias 127, never 0x00, 0xFE or
//!    0xFF), as `compute_pow2_scale_exp` of K1. Only `amax <= 448 * 2^-127`
//!    moves (up to -126); no finite word reaches the top (120 < 126).
//! 3. Per operand row of `B_k` tiles along K: `e_max = max e_raw` over the
//!    active tiles and `e = max(e_raw, e_max - 6)`, so 1 operand spans at most
//!    6 binades and the product of 2 operands at most 12.
//!
//! The row verifier ([`verify_a17_row`]) does not call the rule: it holds the
//! claimed exponents to the magnitude words with exact integer comparisons
//! (`-126 <= c <= 126`; `amax <= 448 * 2^c`; `amax > 448 * 2^(c-1)` unless `c`
//! is the floor or -126; `c >= e_max - 6`), which pin every `c` to the rule's
//! value. The product
//! verifier ([`verify_a17_product_spread`]) bounds the exact sum of 1 output
//! entry: `K * 229_376^2 * 2^spread < 2^62` (`229_376 = 448 * 2^9`, the largest
//! E4M3 magnitude on the `2^-9` grid), that is `35.62 + log2(K) + spread < 62`.
//!
//! [`twin`] has the constant-flow formulas of `cuda/tv/scale_a17.cu` on 32-bit
//! words, so the tests hold the kernels' algebra to this reference on every
//! FP32 magnitude. [`kat`] is the deterministic KAT data that the CUDA harness
//! regenerates and must digest to the same pinned values.

use std::cmp::Ordering;

/// Tile width along the K axis.
pub const TILE: usize = 128;
/// Per-operand window: an active tile exponent is at least `e_max - 6`.
pub const CLAMP_BINADES_PER_OP: i32 = 6;
/// Largest spread of `e_A + e_B` over the K tiles of 1 output entry.
pub const MAX_PRODUCT_SPREAD_BINADES: i32 = 12;
/// Largest E4M3 magnitude as an integer on the `2^-9` grid (`448 * 2^9`).
pub const E4M3_MAX_GRID: u128 = 229_376;
/// The exact sum of 1 output entry stays strictly below `2^SUM_BUDGET_BITS`.
pub const SUM_BUDGET_BITS: u32 = 62;
/// Unclamped `e_raw` of the smallest subnormal (`2^-149`).
pub const E_RAW_MIN: i32 = -157;
/// Unclamped `e_raw` of the largest finite FP32 value.
pub const E_RAW_MAX: i32 = 120;
/// Smallest tile exponent of the rule (UE8M0 byte 1).
pub const UE8M0_MIN_EXP: i32 = -126;
/// Largest tile exponent of the rule (UE8M0 byte 253).
pub const UE8M0_MAX_EXP: i32 = 126;

const MAG: u32 = 0x7FFF_FFFF;
const EXP_ALL: u32 = 0x7F80_0000;
const MAN: u32 = 0x007F_FFFF;
/// The fraction of `1.75` in mantissa units (`448 = 1.75 * 2^8`).
const MAN_175: u32 = 0x0060_0000;

/// Refusals by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A17Error {
    /// A NaN or Inf word (`tile` is `None` for the scalar rule).
    NonFinite { tile: Option<usize>, bits: u32 },
    /// A tile magnitude word with the sign bit set.
    SignedAmax { tile: usize, bits: u32 },
    /// Lengths disagree, a row is empty, or a shape is not a tile multiple.
    Shape { what: &'static str, got: usize, want: usize },
    /// A claimed `nz` that is not `amax != 0` (or not 0 or 1).
    NzFlag { tile: usize, claimed: u8 },
    /// An inactive tile that claims an exponent other than 0.
    InactiveExponent { tile: usize, claimed: i32 },
    /// An active tile exponent outside `[-126, 126]` (no UE8M0 byte 1 to 253).
    ExponentRange { tile: usize, claimed: i32 },
    /// `amax > 448 * 2^c`: the scale is too small (the tile would saturate).
    UpperBracket { tile: usize, claimed: i32 },
    /// `amax <= 448 * 2^(c-1)` and `c` is neither the floor nor -126: the
    /// scale is loose.
    LowerBracket { tile: usize, claimed: i32, floor: i64 },
    /// `c < e_max - 6`: an active tile below the per-operand floor.
    ClampFloor { tile: usize, claimed: i32, floor: i64 },
    /// `e_A + e_B` spans more than 12 binades over the K tiles.
    ProductSpread { spread: i64 },
    /// `K * 229_376^2 * 2^spread >= 2^62`.
    SumBudget { k_terms: usize, spread: i64 },
}

impl A17Error {
    pub fn name(&self) -> &'static str {
        match self {
            A17Error::NonFinite { .. } => "A17_NONFINITE_AMAX",
            A17Error::SignedAmax { .. } => "A17_SIGNED_AMAX",
            A17Error::Shape { .. } => "A17_SHAPE",
            A17Error::NzFlag { .. } => "A17_NZ_FLAG",
            A17Error::InactiveExponent { .. } => "A17_INACTIVE_EXPONENT",
            A17Error::ExponentRange { .. } => "A17_UE8M0_RANGE",
            A17Error::UpperBracket { .. } => "A17_UPPER_BRACKET",
            A17Error::LowerBracket { .. } => "A17_LOWER_BRACKET",
            A17Error::ClampFloor { .. } => "A17_CLAMP_FLOOR",
            A17Error::ProductSpread { .. } => "A17_PRODUCT_SPREAD_EXCEEDS_12",
            A17Error::SumBudget { .. } => "SCALE_SPREAD_EXCEEDS_62BIT_BUDGET",
        }
    }
}

impl std::fmt::Display for A17Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {:?}", self.name(), self)
    }
}

impl std::error::Error for A17Error {}

/// D12 = K1-7: a tile exponent held to `[UE8M0_MIN_EXP, UE8M0_MAX_EXP]`.
pub fn clamp_126_rec(e: i32) -> i32 {
    e.clamp(UE8M0_MIN_EXP, UE8M0_MAX_EXP)
}

/// The tile exponent of the rule for the FP32 word `bits` (the sign is
/// ignored): `clamp_126_rec(ceil(log2(|x| / 448)))`. `Ok(None)` for +-0,
/// `Err(NonFinite)` for NaN and Inf.
pub fn ue8m0_from_fp32_bits(bits: u32) -> Result<Option<i32>, A17Error> {
    Ok(e_raw_unclamped(bits)?.map(clamp_126_rec))
}

/// `ceil(log2(|x| / 448))` of the FP32 word `bits` (the sign is ignored), from
/// the bits alone, before the range clamp: `Ok(None)` for +-0,
/// `Err(NonFinite)` for NaN and Inf.
pub fn e_raw_unclamped(bits: u32) -> Result<Option<i32>, A17Error> {
    let a = bits & MAG;
    if a == 0 {
        return Ok(None);
    }
    if a >= EXP_ALL {
        return Err(A17Error::NonFinite { tile: None, bits });
    }
    let exp = (a >> 23) as i32;
    let man = a & MAN;
    if exp >= 1 {
        return Ok(Some(exp - 135 + (man > MAN_175) as i32));
    }
    // man * 2^-149 = 1.f * 2^(-127 - lz), lz = leading zeros of the 23-bit field
    let lz = man.leading_zeros() as i32 - 9;
    let f = (man << (lz + 1) as u32) & MAN;
    Ok(Some((-127 - lz) - 8 + (f > MAN_175) as i32))
}

/// Exact `amax` against `448 * 2^c` for a magnitude word (sign bit ignored)
/// and any `c`. A word with the exponent code 255 reads as `m * 2^105`.
pub fn cmp_amax_448_pow2(a: u32, c: i64) -> Ordering {
    let a = a & MAG;
    let exp = (a >> 23) as i64;
    let m = ((a & MAN) | if exp > 0 { 1 << 23 } else { 0 }) as u128;
    if m == 0 {
        return Ordering::Less;
    }
    // amax = m * 2^(max(exp,1) - 150), 448 * 2^c = 7 * 2^(c + 6)
    let s = exp.max(1) - 150 - (c + 6);
    if s >= 0 {
        if s > 100 { Ordering::Greater } else { (m << s).cmp(&7) }
    } else if s < -100 {
        Ordering::Less
    } else {
        m.cmp(&(7u128 << (-s)))
    }
}

/// `k_terms * 229_376^2 * 2^spread < 2^62`, exact.
pub fn sum_fits_budget(k_terms: usize, spread: i64) -> bool {
    if !(0..SUM_BUDGET_BITS as i64).contains(&spread) {
        return false;
    }
    let bound = k_terms as u128 * E4M3_MAX_GRID * E4M3_MAX_GRID;
    bound < (1u128 << (SUM_BUDGET_BITS as i64 - spread))
}

/// The magnitude word of every tile of a `rows x k` row-major FP32 matrix:
/// tiles of `tile_rows x 128` (`tile_rows` 1 or 128), `k / 128` tiles per row
/// block, row-block major. NaN and Inf words pass through (the rule refuses
/// them).
pub fn tile_amax_bits(x: &[u32], rows: usize, k: usize, tile_rows: usize) -> Result<Vec<u32>, A17Error> {
    if tile_rows != 1 && tile_rows != TILE {
        return Err(A17Error::Shape { what: "tile_rows (1 or 128)", got: tile_rows, want: TILE });
    }
    if k == 0 || k % TILE != 0 {
        return Err(A17Error::Shape { what: "k (a nonzero multiple of 128)", got: k, want: k.div_ceil(TILE).max(1) * TILE });
    }
    if rows == 0 || rows % tile_rows != 0 {
        return Err(A17Error::Shape { what: "rows (a nonzero multiple of tile_rows)", got: rows, want: tile_rows });
    }
    if x.len() != rows * k {
        return Err(A17Error::Shape { what: "x", got: x.len(), want: rows * k });
    }
    let bk = k / TILE;
    let mut out = vec![0u32; rows / tile_rows * bk];
    for (i, &w) in x.iter().enumerate() {
        let t = (i / k / tile_rows) * bk + (i % k) / TILE;
        out[t] = out[t].max(w & MAG);
    }
    Ok(out)
}

/// The rule's output for 1 operand row of `B_k` tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A17RowWitness {
    /// `clamp_126_rec(ceil(log2(amax / 448)))` per tile, 0 on inactive tiles.
    pub e_raw: Vec<i32>,
    /// `amax != 0` per tile.
    pub nz: Vec<u8>,
    /// Largest `e_raw` over the active tiles (`None`: no active tile).
    pub e_max: Option<i32>,
    /// `max(e_raw, e_max - 6)` on active tiles, 0 on inactive tiles.
    pub e_clamped: Vec<i32>,
    /// `e_max - min e_clamped` over the active tiles (0 to 6).
    pub spread: i32,
    /// Active tiles raised to the floor.
    pub n_clamped: usize,
    /// Active tiles raised to `UE8M0_MIN_EXP` by the range clamp.
    pub n_range_clamped: usize,
}

fn check_word(tile: usize, a: u32) -> Result<(), A17Error> {
    if a & !MAG != 0 {
        return Err(A17Error::SignedAmax { tile, bits: a });
    }
    if a >= EXP_ALL {
        return Err(A17Error::NonFinite { tile: Some(tile), bits: a });
    }
    Ok(())
}

/// The rule on 1 operand row: `e_raw`, `nz`, `e_max`, `e_clamped`, `spread`.
pub fn compute_a17_row(tile_amax_bits: &[u32]) -> Result<A17RowWitness, A17Error> {
    let n = tile_amax_bits.len();
    if n == 0 {
        return Err(A17Error::Shape { what: "tiles", got: 0, want: 1 });
    }
    let mut e_raw = vec![0i32; n];
    let mut nz = vec![0u8; n];
    let mut n_range_clamped = 0usize;
    for (t, &a) in tile_amax_bits.iter().enumerate() {
        check_word(t, a)?;
        if let Some(e) = e_raw_unclamped(a).map_err(|_| A17Error::NonFinite { tile: Some(t), bits: a })? {
            e_raw[t] = clamp_126_rec(e);
            n_range_clamped += (e_raw[t] != e) as usize;
            nz[t] = 1;
        }
    }
    let e_max = (0..n).filter(|&t| nz[t] == 1).map(|t| e_raw[t]).max();
    let mut e_clamped = vec![0i32; n];
    let (mut lo, mut n_clamped) = (i32::MAX, 0usize);
    if let Some(m) = e_max {
        let floor = m - CLAMP_BINADES_PER_OP;
        for t in (0..n).filter(|&t| nz[t] == 1) {
            let c = e_raw[t].max(floor);
            n_clamped += (c != e_raw[t]) as usize;
            e_clamped[t] = c;
            lo = lo.min(c);
        }
    }
    let spread = e_max.map_or(0, |m| m - lo);
    Ok(A17RowWitness { e_raw, nz, e_max, e_clamped, spread, n_clamped, n_range_clamped })
}

/// Which checks run; [`Knobs::SPEC`] is the verifier, the rest are mutants.
#[derive(Clone, Copy, Debug)]
struct Knobs {
    upper: bool,
    lower: bool,
    floor: bool,
    finite: bool,
    nz: bool,
    inactive: bool,
    range: bool,
    cap: bool,
    budget: bool,
}

impl Knobs {
    const SPEC: Knobs = Knobs {
        upper: true,
        lower: true,
        floor: true,
        finite: true,
        nz: true,
        inactive: true,
        range: true,
        cap: true,
        budget: true,
    };
}

fn sat_i32(x: i64) -> i32 {
    x.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn verify_row(amax: &[u32], e: &[i32], nz: &[u8], k: Knobs) -> Result<i32, A17Error> {
    let n = amax.len();
    if n == 0 {
        return Err(A17Error::Shape { what: "tiles", got: 0, want: 1 });
    }
    if e.len() != n {
        return Err(A17Error::Shape { what: "claimed_e_clamped", got: e.len(), want: n });
    }
    if nz.len() != n {
        return Err(A17Error::Shape { what: "claimed_nz", got: nz.len(), want: n });
    }
    for t in 0..n {
        if k.finite {
            check_word(t, amax[t])?;
        }
        if k.nz && nz[t] != (amax[t] & MAG != 0) as u8 {
            return Err(A17Error::NzFlag { tile: t, claimed: nz[t] });
        }
        if k.inactive && nz[t] == 0 && e[t] != 0 {
            return Err(A17Error::InactiveExponent { tile: t, claimed: e[t] });
        }
    }
    let Some(e_max) = (0..n).filter(|&t| nz[t] != 0).map(|t| e[t] as i64).max() else {
        return Ok(0);
    };
    let floor = e_max - CLAMP_BINADES_PER_OP as i64;
    let mut lo = i64::MAX;
    let (lo_exp, hi_exp) = (UE8M0_MIN_EXP as i64, UE8M0_MAX_EXP as i64);
    for t in (0..n).filter(|&t| nz[t] != 0) {
        let c = e[t] as i64;
        if k.range && !(lo_exp..=hi_exp).contains(&c) {
            return Err(A17Error::ExponentRange { tile: t, claimed: e[t] });
        }
        if k.upper && cmp_amax_448_pow2(amax[t], c) == Ordering::Greater {
            return Err(A17Error::UpperBracket { tile: t, claimed: e[t] });
        }
        if k.floor && c < floor {
            return Err(A17Error::ClampFloor { tile: t, claimed: e[t], floor });
        }
        // at c == -126 the range clamp may have raised e_raw: amax <= 448 * 2^-127 is honest
        if k.lower && c != floor && c != lo_exp && cmp_amax_448_pow2(amax[t], c - 1) != Ordering::Greater {
            return Err(A17Error::LowerBracket { tile: t, claimed: e[t], floor });
        }
        lo = lo.min(c);
    }
    Ok(sat_i32(e_max - lo))
}

/// The A17 verifier arm for 1 operand row: holds the claimed exponents and
/// `nz` flags to the tile magnitude words. Returns the row spread (0 to 6).
pub fn verify_a17_row(tile_amax_bits: &[u32], claimed_e_clamped: &[i32], claimed_nz: &[u8]) -> Result<i32, A17Error> {
    verify_row(tile_amax_bits, claimed_e_clamped, claimed_nz, Knobs::SPEC)
}

fn verify_product(a_e: &[i32], a_nz: &[u8], b_e: &[i32], b_nz: &[u8], k_dim: usize, k: Knobs) -> Result<i32, A17Error> {
    let n = a_e.len();
    if n == 0 {
        return Err(A17Error::Shape { what: "tiles", got: 0, want: 1 });
    }
    for (what, len) in [("a_nz", a_nz.len()), ("b_e", b_e.len()), ("b_nz", b_nz.len())] {
        if len != n {
            return Err(A17Error::Shape { what, got: len, want: n });
        }
    }
    if k_dim == 0 || k_dim.div_ceil(TILE) != n {
        return Err(A17Error::Shape { what: "ceil(k_dim / 128) tiles", got: k_dim.div_ceil(TILE), want: n });
    }
    if k.nz {
        for t in 0..n {
            for z in [a_nz[t], b_nz[t]] {
                if z > 1 {
                    return Err(A17Error::NzFlag { tile: t, claimed: z });
                }
            }
        }
    }
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for t in (0..n).filter(|&t| a_nz[t] == 1 && b_nz[t] == 1) {
        let s = a_e[t] as i64 + b_e[t] as i64;
        lo = lo.min(s);
        hi = hi.max(s);
    }
    if hi < lo {
        return Ok(0);
    }
    let spread = hi - lo;
    if k.cap && spread > MAX_PRODUCT_SPREAD_BINADES as i64 {
        return Err(A17Error::ProductSpread { spread });
    }
    let k_terms = n * TILE;
    if k.budget && !sum_fits_budget(k_terms, spread) {
        return Err(A17Error::SumBudget { k_terms, spread });
    }
    Ok(sat_i32(spread))
}

/// The A17 verifier arm for 1 output entry of a GEMM over `k_dim`: the
/// clamped exponents of an A row and a B column along K (`B_k =
/// ceil(k_dim / 128)` tiles each). Enforces a spread of `e_A + e_B` over the
/// jointly active tiles of at most 12 binades and the exact sum budget
/// `B_k * 128 * 229_376^2 * 2^spread < 2^62` (the padded lane count, so padded
/// lanes are inside the bound). Returns the spread.
pub fn verify_a17_product_spread(
    a_e: &[i32],
    a_nz: &[u8],
    b_e: &[i32],
    b_nz: &[u8],
    k_dim: usize,
) -> Result<i32, A17Error> {
    verify_product(a_e, a_nz, b_e, b_nz, k_dim, Knobs::SPEC)
}

/// Planted mutants of the verifier arms: each turns 1 check off, and the
/// forgery suite must make each one accept a forgery that the spec refuses.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A17Mutant {
    SkipUpperBracket,
    SkipLowerBracket,
    SkipClampFloor,
    SkipFiniteCheck,
    SkipNzCheck,
    SkipInactiveCheck,
    SkipRangeCheck,
    SkipSpreadCap,
    SkipBitBudget,
}

#[cfg(any(test, feature = "test-support"))]
impl A17Mutant {
    pub const ALL: [A17Mutant; 9] = [
        A17Mutant::SkipUpperBracket,
        A17Mutant::SkipLowerBracket,
        A17Mutant::SkipClampFloor,
        A17Mutant::SkipFiniteCheck,
        A17Mutant::SkipNzCheck,
        A17Mutant::SkipInactiveCheck,
        A17Mutant::SkipRangeCheck,
        A17Mutant::SkipSpreadCap,
        A17Mutant::SkipBitBudget,
    ];

    fn knobs(self) -> Knobs {
        let mut k = Knobs::SPEC;
        match self {
            A17Mutant::SkipUpperBracket => k.upper = false,
            A17Mutant::SkipLowerBracket => k.lower = false,
            A17Mutant::SkipClampFloor => k.floor = false,
            A17Mutant::SkipFiniteCheck => k.finite = false,
            A17Mutant::SkipNzCheck => k.nz = false,
            A17Mutant::SkipInactiveCheck => k.inactive = false,
            A17Mutant::SkipRangeCheck => k.range = false,
            A17Mutant::SkipSpreadCap => k.cap = false,
            A17Mutant::SkipBitBudget => k.budget = false,
        }
        k
    }
}

/// [`verify_a17_row`] with 1 check turned off.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_a17_row_mutant(amax: &[u32], e: &[i32], nz: &[u8], m: A17Mutant) -> Result<i32, A17Error> {
    verify_row(amax, e, nz, m.knobs())
}

/// [`verify_a17_product_spread`] with 1 check turned off.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_a17_product_spread_mutant(
    a_e: &[i32],
    a_nz: &[u8],
    b_e: &[i32],
    b_nz: &[u8],
    k_dim: usize,
    m: A17Mutant,
) -> Result<i32, A17Error> {
    verify_product(a_e, a_nz, b_e, b_nz, k_dim, m.knobs())
}

/// The formulas of `cuda/tv/scale_a17.cu` on 32-bit words: no select between
/// the normal and subnormal paths, comparisons as sign bits of wrapped
/// differences, the bracket as 1 64-bit shift in a fixed window.
#[cfg(any(test, feature = "test-support"))]
pub mod twin {
    use super::{CLAMP_BINADES_PER_OP, MAG, MAN, MAN_175, UE8M0_MAX_EXP, UE8M0_MIN_EXP};

    pub const BAD_AMAX: u32 = 1;
    pub const BAD_NZ: u32 = 2;
    pub const BAD_INACTIVE_E: u32 = 4;
    pub const BAD_UPPER: u32 = 8;
    pub const BAD_FLOOR: u32 = 16;
    pub const BAD_LOWER: u32 = 32;
    pub const BAD_RANGE: u32 = 64;
    /// Below every `e_raw`; the max over a row with no active tile.
    pub const E_NONE: i32 = -(1 << 20);

    /// `max(a, b)` as a mask blend; `a - b` must fit in 31 bits.
    pub fn smax_cf(a: i32, b: i32) -> i32 {
        let lt = (a.wrapping_sub(b) as u32) >> 31;
        a ^ ((a ^ b) & (lt as i32).wrapping_neg())
    }

    /// `min(a, b)` as a mask blend; `a - b` must fit in 31 bits.
    pub fn smin_cf(a: i32, b: i32) -> i32 {
        let lt = (a.wrapping_sub(b) as u32) >> 31;
        b ^ ((a ^ b) & (lt as i32).wrapping_neg())
    }

    /// 1 when `c` is outside `[-126, 126]`: `c + 126` as a 32-bit word above 252.
    pub fn out_of_range(c: i32) -> u32 {
        let x = (c as u32).wrapping_sub(UE8M0_MIN_EXP as u32) as u64;
        (((UE8M0_MAX_EXP - UE8M0_MIN_EXP) as u64).wrapping_sub(x) >> 63) as u32
    }

    /// 1 when `c == -126`.
    pub fn at_min(c: i32) -> u32 {
        let x = (c as u32).wrapping_sub(UE8M0_MIN_EXP as u32);
        1 - ((x | x.wrapping_neg()) >> 31)
    }

    /// 1 when the word is NaN, Inf or has the sign bit set.
    pub fn is_bad(a: u32) -> u32 {
        254u32.wrapping_sub(a >> 23) >> 31
    }

    /// 1 when `a == 0`.
    pub fn is_zero(a: u32) -> u32 {
        (a.wrapping_sub(1) & !a) >> 31
    }

    /// `e_raw` of a finite nonzero magnitude word: a 5-step shift search
    /// normalizes the 24-bit significand.
    pub fn e_raw(a: u32) -> i32 {
        let ef = a >> 23;
        let m24 = (a & MAN) | (ef.min(1) << 23);
        let mut x = m24 << 8;
        let mut n = 0u32;
        for lg in [4u32, 3, 2, 1, 0] {
            let t = (x >> (32 - (1 << lg))).wrapping_sub(1) >> 31;
            n += t << lg;
            x <<= t << lg;
        }
        let f = (x >> 8) & MAN;
        let gt = MAN_175.wrapping_sub(f) >> 31;
        ef.max(1) as i32 - n as i32 - 135 + gt as i32
    }

    /// `e_raw` held to `[-126, 126]` (`clamp_126_rec`), as the clamp kernel
    /// computes it.
    pub fn e_raw_126(a: u32) -> i32 {
        smin_cf(smax_cf(e_raw(a), UE8M0_MIN_EXP), UE8M0_MAX_EXP)
    }

    /// `amax > 448 * 2^c`, exact for a finite nonzero magnitude word and
    /// `c` in `-1025 ..= 1024`: `m24 * 2^d > 7` with `d = exp - 156 - c` is
    /// fixed outside `-21 ..= 2`, and 1 64-bit shift decides inside.
    pub fn gt448(a: u32, c: i32) -> u32 {
        let ef = a >> 23;
        let m24 = ((a & MAN) | (ef.min(1) << 23)) as u64;
        let d = ef.max(1) as i32 - 156 - c;
        let hi = (2i32.wrapping_sub(d) as u32) >> 31;
        let lo = (d.wrapping_add(21) as u32) >> 31;
        let sh = (d.wrapping_add(22) as u32) & !0u32.wrapping_sub(hi | lo);
        let gt = ((7u64 << 22).wrapping_sub(m24 << sh) >> 63) as u32;
        (hi | gt) & (1 - lo)
    }

    /// The clamp kernel on 1 row: `(e, nz, status)`; status 1 (a NaN, Inf or
    /// signed word) zeroes the row.
    pub fn clamp_row(amax: &[u32]) -> (Vec<i32>, Vec<u8>, u32) {
        let mut emax = E_NONE;
        let mut bad = 0u32;
        for &a in amax {
            let skip = is_zero(a & MAG) | is_bad(a);
            bad |= is_bad(a);
            let m = (skip as i32).wrapping_neg();
            emax = emax.max((e_raw_126(a) & !m) | (E_NONE & m));
        }
        let floor = emax - CLAMP_BINADES_PER_OP;
        let keep = (bad as i32).wrapping_sub(1);
        let mut e = Vec::with_capacity(amax.len());
        let mut nz = Vec::with_capacity(amax.len());
        for &a in amax {
            let act = 1 - (is_zero(a & MAG) | is_bad(a));
            let am = (act as i32).wrapping_neg() & keep;
            e.push(smax_cf(e_raw_126(a), floor) & am);
            nz.push((act & keep as u32) as u8);
        }
        (e, nz, bad)
    }

    /// The verify kernel's flag word of 1 tile against the row floor
    /// `e_max - 6` (`e_max` over the claims of the finite nonzero tiles).
    pub fn tile_flags(a: u32, c: i32, z: u8, floor: i64) -> u32 {
        let bad = is_bad(a);
        let zero = is_zero(a);
        let d = z as u32 ^ (1 - zero);
        let ne_nz = 0u32.wrapping_sub(d) >> 31;
        let cu = c as u32;
        let c_nz = (cu | cu.wrapping_neg()) >> 31;
        let cc = c.clamp(-1024, 1024);
        let up = gt448(a, cc);
        let lo_ok = gt448(a, cc - 1);
        let dd = (c as i64 - floor) as u64;
        let below = (dd >> 63) as u32;
        let eq = 1 - ((dd | dd.wrapping_neg()) >> 63) as u32;
        let g = 1 - (zero | bad);
        let lower = (1 - lo_ok) * (1 - eq) * (1 - at_min(c));
        bad * BAD_AMAX
            | ne_nz * BAD_NZ
            | (zero & c_nz) * BAD_INACTIVE_E
            | g * (out_of_range(c) * BAD_RANGE | up * BAD_UPPER | below * BAD_FLOOR | lower * BAD_LOWER)
    }

    /// The verify kernel's flag word per tile of 1 row.
    pub fn row_flags(amax: &[u32], e: &[i32], nz: &[u8]) -> Vec<u32> {
        let good = |a: u32| 1 - (is_zero(a) | is_bad(a));
        let mut emax = E_NONE;
        for (&a, &c) in amax.iter().zip(e) {
            let m = (good(a) as i32).wrapping_neg();
            emax = emax.max((c & m) | (E_NONE & !m));
        }
        let floor = emax as i64 - CLAMP_BINADES_PER_OP as i64;
        amax.iter().zip(e).zip(nz).map(|((&a, &c), &z)| tile_flags(a, c, z, floor)).collect()
    }
}

/// Deterministic KAT data, shared with the CUDA harness (same SplitMix64
/// stream and draw order): per row group (1 row, or 128 for weight tiles) a
/// class (1/16 subnormal, 1/16 near the top binade, else typical) and a base
/// exponent code; per tile a 1/16 chance of all +-0, a top code up to 12
/// below the base, and 1 planted word at the top code with an edge mantissa;
/// the other words sit 1 to 23 binades lower with random mantissa and sign.
#[cfg(any(test, feature = "test-support"))]
pub mod kat {
    use super::{compute_a17_row, tile_amax_bits, A17RowWitness, MAN, TILE};
    use crate::tv::{digest_hex, SplitMix};

    pub const EDGES: [u32; 6] = [0x5F_FFFF, 0x60_0000, 0x60_0001, 0x7F_FFFF, 0, 1];

    /// A Llama Nano 8M operand: `rows x k`, tiles of `tile_rows x 128`.
    pub struct KatShape {
        pub name: &'static str,
        pub seed: u64,
        pub rows: usize,
        pub k: usize,
        pub tile_rows: usize,
        /// [`digest`] of the rule's output, pinned (the CUDA harness pins it too).
        pub digest: &'static str,
    }

    pub const SHAPES: [KatShape; 6] = [
        KatShape { name: "w_down_256x1024_t128", seed: 0xA17_0001, rows: 256, k: 1024, tile_rows: 128, digest: "db22e49e74d297fc0c228375bb153727" },
        KatShape { name: "act_256x1024_t1", seed: 0xA17_0002, rows: 256, k: 1024, tile_rows: 1, digest: "403d8a75d58f1e088900cf32e5ef3f3e" },
        KatShape { name: "act_8192x256_t1", seed: 0xA17_0003, rows: 8192, k: 256, tile_rows: 1, digest: "0256ca4c9a534e10afa35786fb511a15" },
        KatShape { name: "wgrad_xT_256x8192_t1", seed: 0xA17_0004, rows: 256, k: 8192, tile_rows: 1, digest: "bb9ef7b550abc0f0e9abf6639b8ee2dd" },
        KatShape { name: "w_up_1024x256_t128", seed: 0xA17_0005, rows: 1024, k: 256, tile_rows: 128, digest: "195a1b02126541a703ab2a8e7a18e893" },
        KatShape { name: "wgrad_dyT_256x8192_t1", seed: 0xA17_0006, rows: 256, k: 8192, tile_rows: 1, digest: "baca4fa6664eedd8039929bcdcf9e2b4" },
    ];

    /// The FP32 words of a `rows x k` row-major KAT matrix.
    pub fn tensor(seed: u64, rows: usize, k: usize, group: usize) -> Vec<u32> {
        assert!(k % TILE == 0 && rows % group == 0, "kat shape");
        let bk = k / TILE;
        let mut r = SplitMix(seed);
        let mut x = vec![0u32; rows * k];
        for g in 0..rows / group {
            let base = match r.below(16) {
                0 => r.below(4) as i64,
                1 => 240 + r.below(15) as i64,
                _ => 100 + r.below(40) as i64,
            };
            for b in 0..bk {
                let zero = r.below(16) == 0;
                let tt = (base - r.below(13) as i64).max(0);
                let edge = EDGES[r.below(6) as usize];
                let pick = r.below((group * TILE) as u64) as usize;
                for i in 0..group {
                    for j in 0..TILE {
                        let sign = (r.next_u64() >> 63) as u32;
                        let v = r.next_u64();
                        let drop = 1 + ((v >> 32) % 23) as i64;
                        let ef = (tt - drop).max(0) as u32;
                        let mag = if zero { 0 } else { (ef << 23) | (v as u32 & MAN) };
                        x[(g * group + i) * k + b * TILE + j] = (sign << 31) | mag;
                    }
                }
                if !zero {
                    let idx = (g * group + pick / TILE) * k + b * TILE + pick % TILE;
                    x[idx] = (x[idx] & 0x8000_0000) | ((tt as u32) << 23) | edge;
                }
            }
        }
        x
    }

    /// 1 digest word per tile: `amax | e (16 bits) << 32 | nz << 48`.
    pub fn tile_word(amax: u32, e: i32, nz: u8) -> u64 {
        amax as u64 | ((e as i16 as u16 as u64) << 32) | ((nz as u64) << 48)
    }

    /// The tile words and the rule's output per operand row of a shape.
    pub fn run(s: &KatShape) -> (Vec<u32>, Vec<A17RowWitness>) {
        let x = tensor(s.seed, s.rows, s.k, s.tile_rows);
        let amax = tile_amax_bits(&x, s.rows, s.k, s.tile_rows).expect("kat amax");
        let rows = amax.chunks(s.k / TILE).map(|r| compute_a17_row(r).expect("kat row")).collect();
        (amax, rows)
    }

    /// The digest of a shape's rule output, in tile order.
    pub fn digest(amax: &[u32], rows: &[A17RowWitness]) -> String {
        let bk = rows[0].nz.len();
        let words: Vec<u64> = (0..amax.len())
            .map(|t| {
                let w = &rows[t / bk];
                tile_word(amax[t], w.e_clamped[t % bk], w.nz[t % bk])
            })
            .collect();
        digest_hex(&words)
    }
}

#[cfg(test)]
mod tests {
    use super::kat::{self, SHAPES};
    use super::*;
    use crate::tv::SplitMix;
    use std::sync::atomic::{AtomicU32, Ordering as AtOrd};

    fn pow2(e: i32) -> f64 {
        f64::from_bits(((1023 + e as i64) as u64) << 52)
    }

    /// Oracle: `e == ceil(log2(amax / 448))`, by exact f64 comparisons.
    fn bracket_f64(a: u32, e: i32) -> bool {
        let v = f32::from_bits(a & MAG) as f64;
        v <= 448.0 * pow2(e) && v > 448.0 * pow2(e - 1)
    }

    /// The naive rule `ceil(log2(fp32(amax / 448)))` (`None`: the quotient is 0).
    fn naive(a: u32) -> Option<i32> {
        let q = (f32::from_bits(a & MAG) / 448.0f32).to_bits();
        if q == 0 {
            return None;
        }
        let (ef, man) = ((q >> 23) as i32, q & MAN);
        if ef > 0 {
            Some(ef - 127 + (man != 0) as i32)
        } else {
            let p = 31 - man.leading_zeros() as i32;
            Some(p - 149 + (man & (man - 1) != 0) as i32)
        }
    }

    /// A normal word with `e_raw = e` (fraction 1.5).
    fn word(e: i32) -> u32 {
        let ef = e + 135;
        assert!((1..=254).contains(&ef), "word({e})");
        ((ef as u32) << 23) | 0x40_0000
    }

    const NAN: u32 = 0x7FC0_0000;
    const INF: u32 = 0x7F80_0000;
    /// `amax = 448 * 2^-127`: the largest word whose unclamped `e_raw` is -127.
    const B127: u32 = (8 << 23) | 0x60_0000;

    /// The unclamped rule, its clamped form and both twins on 1 finite word.
    fn rule_checks(a: u32) -> i32 {
        let e = e_raw_unclamped(a).unwrap().unwrap();
        assert!(bracket_f64(a, e), "a={a:#010x} e={e}");
        assert_eq!(twin::e_raw(a), e, "a={a:#010x}");
        assert_eq!(ue8m0_from_fp32_bits(a), Ok(Some(clamp_126_rec(e))), "a={a:#010x}");
        assert_eq!(twin::e_raw_126(a), clamp_126_rec(e), "a={a:#010x}");
        e
    }

    #[test]
    fn rule_is_exact_on_every_mantissa_of_10_binades_and_every_subnormal() {
        let (mut n, mut moved) = (0u64, 0u64);
        for ef in [1u32, 2, 8, 9, 10, 127, 134, 135, 253, 254] {
            for man in 0..(1u32 << 23) {
                moved += (rule_checks((ef << 23) | man) < UE8M0_MIN_EXP) as u64;
                n += 1;
            }
        }
        for a in 1..(1u32 << 23) {
            moved += (rule_checks(a) < UE8M0_MIN_EXP) as u64;
            n += 1;
        }
        assert_eq!(n, 10 * (1 << 23) + (1 << 23) - 1);
        // subnormals, codes 1 and 2, and code 8 up to B127 move to -126
        assert_eq!(moved, (1 << 23) - 1 + 2 * (1 << 23) + 0x60_0001);
        eprintln!("A17_RULE mantissa_binades=10 subnormals={} checks={n} range_clamped={moved}", (1u32 << 23) - 1);
    }

    #[test]
    fn subnormal_boundaries_and_seams_are_exact() {
        let mut n = 0;
        let mut exp = |a: u32, want: i32| {
            assert_eq!(rule_checks(a), want, "a={a:#010x}");
            n += 1;
        };
        for p in 0..23u32 {
            let p_i = p as i32;
            // 2^p * 2^-149 / 448: ceil = p - 157
            exp(1 << p, p_i - 157);
            if p >= 2 {
                // 1.75 * 2^p * 2^-149 = 448 * 2^(p - 157): the upper bracket with equality
                exp(7 << (p - 2), p_i - 157);
                exp((7 << (p - 2)) + 1, p_i - 156);
                exp((7 << (p - 2)) - 1, p_i - 157);
            }
            if p >= 1 {
                // all ones below the top bit: above 1.75 from p = 3
                exp((1 << (p + 1)) - 1, p_i - 157 + (p >= 3) as i32);
            }
        }
        exp(1, E_RAW_MIN);
        exp(0x007F_FFFF, -134);
        exp(0x0080_0000, -134);
        exp(0x7F7F_FFFF, E_RAW_MAX);
        exp(448.0f32.to_bits(), 0);
        exp(448.0f32.to_bits() + 1, 1);
        exp(224.0f32.to_bits(), -1);
        // the documented naive failure: amax = (7 * 2^21 + 1) * 2^-142, exp code 8
        let doc = (8u32 << 23) | 0x60_0001;
        assert_eq!(f32::from_bits(doc) as f64, (7.0 * 2f64.powi(21) + 1.0) * 2f64.powi(-142));
        exp(doc, -126);
        assert_eq!(naive(doc), Some(-127), "fp32(amax / 448) rounds to 2^-127");
        // the range clamp: B127 is the top of the band that moves to -126
        assert_eq!(B127 + 1, doc);
        exp(B127, -127);
        exp(B127 - 1, -127);
        exp((7 << 23) | 0x60_0000, -128);
        assert_eq!(ue8m0_from_fp32_bits(B127), Ok(Some(UE8M0_MIN_EXP)));
        assert_eq!(ue8m0_from_fp32_bits(doc), Ok(Some(UE8M0_MIN_EXP)));
        assert_eq!(ue8m0_from_fp32_bits(1), Ok(Some(UE8M0_MIN_EXP)));
        assert_eq!(ue8m0_from_fp32_bits(0x7F7F_FFFF), Ok(Some(E_RAW_MAX)));
        assert!(E_RAW_MAX < UE8M0_MAX_EXP, "no finite word reaches the top clamp");
        assert_eq!(
            (clamp_126_rec(i32::MIN), clamp_126_rec(-127), clamp_126_rec(-126), clamp_126_rec(127), clamp_126_rec(i32::MAX)),
            (-126, -126, -126, 126, 126)
        );
        // the sign is ignored; zeros are inactive; NaN and Inf are refused
        assert_eq!(ue8m0_from_fp32_bits((-448.0f32).to_bits()), Ok(Some(0)));
        assert_eq!(ue8m0_from_fp32_bits(0x8000_0001), Ok(Some(UE8M0_MIN_EXP)));
        assert_eq!(ue8m0_from_fp32_bits(0), Ok(None));
        assert_eq!(ue8m0_from_fp32_bits(0x8000_0000), Ok(None));
        for bits in [NAN, 0xFFC0_0000, INF, 0xFF80_0000, 0x7F80_0001] {
            assert_eq!(ue8m0_from_fp32_bits(bits), Err(A17Error::NonFinite { tile: None, bits }));
            assert_eq!(e_raw_unclamped(bits), Err(A17Error::NonFinite { tile: None, bits }));
            n += 1;
        }
        eprintln!("A17_EDGES checks={n}");
    }

    #[derive(Default)]
    struct Sweep {
        zero: u64,
        nonfinite: u64,
        finite: u64,
        naive_bad: u64,
        naive_bad_normal_quotient: u64,
        range_clamped: u64,
        range_mutant_accepts: u64,
        minus1_by_range: u64,
        verify_calls: u64,
    }

    impl Sweep {
        fn check(&mut self, a: u32) {
            let r = e_raw_unclamped(a);
            assert_eq!(e_raw_unclamped(a | 0x8000_0000).map_err(|_| ()), r.map_err(|_| ()), "sign {a:#010x}");
            if a == 0 {
                assert_eq!((r, ue8m0_from_fp32_bits(a)), (Ok(None), Ok(None)));
                self.zero += 1;
                return;
            }
            if a >= EXP_ALL {
                assert_eq!(r, Err(A17Error::NonFinite { tile: None, bits: a }));
                assert_eq!(twin::is_bad(a), 1);
                self.nonfinite += 1;
                return;
            }
            let e = r.unwrap().unwrap();
            assert!(bracket_f64(a, e), "bracket a={a:#010x} e={e}");
            assert_eq!(twin::e_raw(a), e, "twin e_raw a={a:#010x}");
            assert_eq!((twin::gt448(a, e), twin::gt448(a, e - 1)), (0, 1), "twin gt448 a={a:#010x}");
            assert_ne!(cmp_amax_448_pow2(a, e as i64), Ordering::Greater, "cmp a={a:#010x}");
            assert_eq!(cmp_amax_448_pow2(a, e as i64 - 1), Ordering::Greater, "cmp a={a:#010x}");
            assert_eq!((twin::is_bad(a), twin::is_zero(a)), (0, 0));
            if naive(a) != Some(e) {
                self.naive_bad += 1;
                // amax >= 448 * 2^-126 (exp code 10 and up) gives a normal quotient
                if (a >> 23) >= 10 {
                    self.naive_bad_normal_quotient += 1;
                }
            }
            // the clamped exponent as a 1-tile row: c accepted, c - 1 and c + 1 refused
            let c = clamp_126_rec(e);
            assert_eq!(ue8m0_from_fp32_bits(a), Ok(Some(c)), "ue8m0 a={a:#010x}");
            assert_eq!(twin::e_raw_126(a), c, "twin e_raw_126 a={a:#010x}");
            assert_eq!(verify_a17_row(&[a], &[c], &[1]), Ok(0), "honest a={a:#010x} c={c}");
            let lo = verify_a17_row(&[a], &[c - 1], &[1]);
            assert!(lo.is_err() && verify_a17_row(&[a], &[c + 1], &[1]).is_err(), "c +- 1 a={a:#010x}");
            self.minus1_by_range += matches!(lo, Err(A17Error::ExponentRange { .. })) as u64;
            for (cl, ok) in [(c, true), (c - 1, false), (c + 1, false)] {
                let f = twin::tile_flags(a, cl, 1, cl as i64 - CLAMP_BINADES_PER_OP as i64);
                assert_eq!(f == 0, ok, "twin flags a={a:#010x} c={cl} flags={f:#x}");
            }
            self.verify_calls += 3;
            if e < UE8M0_MIN_EXP {
                // the strict lower bracket refuses -126 here; the unclamped claim needs the range check
                assert_eq!(c, UE8M0_MIN_EXP);
                assert_ne!(cmp_amax_448_pow2(a, c as i64 - 1), Ordering::Greater, "a={a:#010x}");
                assert_eq!(verify_a17_row(&[a], &[e], &[1]), Err(A17Error::ExponentRange { tile: 0, claimed: e }));
                assert_eq!(twin::tile_flags(a, e, 1, e as i64 - CLAMP_BINADES_PER_OP as i64), twin::BAD_RANGE);
                if verify_a17_row_mutant(&[a], &[e], &[1], A17Mutant::SkipRangeCheck) == Ok(0) {
                    self.range_mutant_accepts += 1;
                }
                self.verify_calls += 2;
                self.range_clamped += 1;
            }
            self.finite += 1;
        }

        fn add(mut self, o: Sweep) -> Sweep {
            self.zero += o.zero;
            self.nonfinite += o.nonfinite;
            self.finite += o.finite;
            self.naive_bad += o.naive_bad;
            self.naive_bad_normal_quotient += o.naive_bad_normal_quotient;
            self.range_clamped += o.range_clamped;
            self.range_mutant_accepts += o.range_mutant_accepts;
            self.minus1_by_range += o.minus1_by_range;
            self.verify_calls += o.verify_calls;
            self
        }
    }

    #[test]
    fn rule_twin_and_comparator_are_exact_on_every_fp32_magnitude() {
        const CHUNK_BITS: u32 = 21;
        const CHUNKS: u32 = 1 << (31 - CHUNK_BITS);
        let next = AtomicU32::new(0);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let s = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    sc.spawn(|| {
                        let mut s = Sweep::default();
                        loop {
                            let ch = next.fetch_add(1, AtOrd::Relaxed);
                            if ch >= CHUNKS {
                                break s;
                            }
                            let lo = ch << CHUNK_BITS;
                            for a in lo..lo + (1 << CHUNK_BITS) {
                                s.check(a);
                            }
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold(Sweep::default(), Sweep::add)
        });
        assert_eq!(s.zero, 1);
        assert_eq!(s.nonfinite, 1 << 23);
        assert_eq!(s.finite, (1u64 << 31) - (1 << 23) - 1);
        assert!(s.naive_bad > 0, "the naive rule should fail in the subnormal-quotient band");
        assert_eq!(s.naive_bad_normal_quotient, 0);
        // every word from 1 to B127 moves to -126, and only those
        assert_eq!(s.range_clamped, B127 as u64);
        assert_eq!(s.range_mutant_accepts, s.range_clamped);
        // c = -126 also on exact e_raw = -126: code 8 above B127 and code 9 up to 1.75
        assert_eq!(s.minus1_by_range, (B127 as u64) + (1u64 << 23));
        eprintln!(
            "A17_SWEEP words={} finite={} zero={} nonfinite={} naive_fp32_div_wrong={} (all with exp code <= 9) threads={threads}",
            s.zero + s.nonfinite + s.finite,
            s.finite,
            s.zero,
            s.nonfinite,
            s.naive_bad
        );
        eprintln!(
            "A17_SWEEP_CLAMP126 range_clamped={} range_mutant_accepts={} minus1_refused_by_range={} verify_calls={}",
            s.range_clamped, s.range_mutant_accepts, s.minus1_by_range, s.verify_calls
        );
    }

    /// `e_raw` per tile: `[10, 3, 9, 2, zero, 10, 4, -5]`.
    fn hand_row() -> Vec<u32> {
        vec![word(10), word(3), word(9), word(2), 0, word(10), word(4), word(-5)]
    }

    #[test]
    fn hand_row_clamps_like_k1_7_and_verifies() {
        let amax = hand_row();
        let w = compute_a17_row(&amax).unwrap();
        assert_eq!(w.e_raw, vec![10, 3, 9, 2, 0, 10, 4, -5]);
        assert_eq!(w.nz, vec![1, 1, 1, 1, 0, 1, 1, 1]);
        assert_eq!(w.e_max, Some(10));
        assert_eq!(w.e_clamped, vec![10, 4, 9, 4, 0, 10, 4, 4]);
        assert_eq!((w.spread, w.n_clamped, w.n_range_clamped), (6, 3, 0));
        assert_eq!(verify_a17_row(&amax, &w.e_clamped, &w.nz), Ok(6));
        assert_eq!(twin::clamp_row(&amax), (w.e_clamped.clone(), w.nz.clone(), 0));
        assert!(twin::row_flags(&amax, &w.e_clamped, &w.nz).iter().all(|&f| f == 0));
        // all +-0: inactive, spread 0
        let z = compute_a17_row(&[0, 0, 0]).unwrap();
        assert_eq!((z.e_max, z.e_clamped.clone(), z.nz.clone(), z.spread), (None, vec![0; 3], vec![0; 3], 0));
        assert_eq!(verify_a17_row(&[0, 0, 0], &[0; 3], &[0; 3]), Ok(0));
        // 1 tile: the floor never binds; the smallest subnormal moves to -126
        let one = compute_a17_row(&[1]).unwrap();
        assert_eq!((one.e_clamped[0], one.spread, one.n_clamped, one.n_range_clamped), (UE8M0_MIN_EXP, 0, 0, 1));
        // refusals of the rule
        assert_eq!(compute_a17_row(&[word(1), NAN]), Err(A17Error::NonFinite { tile: Some(1), bits: NAN }));
        assert_eq!(compute_a17_row(&[INF]), Err(A17Error::NonFinite { tile: Some(0), bits: INF }));
        let neg = word(1) | 0x8000_0000;
        assert_eq!(compute_a17_row(&[0, neg]), Err(A17Error::SignedAmax { tile: 1, bits: neg }));
        assert!(matches!(compute_a17_row(&[]), Err(A17Error::Shape { .. })));
    }

    /// Honest rows at the -126 clamp: `(amax, e_raw, e_clamped, spread,
    /// n_clamped, n_range_clamped)`.
    #[allow(clippy::type_complexity)]
    fn tiny_rows() -> Vec<(Vec<u32>, Vec<i32>, Vec<i32>, i32, usize, usize)> {
        vec![
            // all tiles below 448 * 2^-126: every one held at -126
            (vec![1, 0x007F_FFFF, B127, B127 + 1, 0], vec![-126, -126, -126, -126, 0], vec![-126, -126, -126, -126, 0], 0, 0, 3),
            // floor -128 below the range: the tiny tile sits at -126, not the floor
            (vec![word(-122), 1, word(-125)], vec![-122, -126, -125], vec![-122, -126, -125], 4, 0, 1),
            // floor -124 above the range: the tiny tile is raised to the floor
            (vec![word(-118), 1, B127], vec![-118, -126, -126], vec![-118, -124, -124], 6, 2, 2),
            // the largest finite word: 120, far from the top clamp
            (vec![0x7F7F_FFFF, word(114)], vec![120, 114], vec![120, 114], 6, 0, 0),
        ]
    }

    #[test]
    fn clamp_126_rec_rows_verify_and_the_minus_126_exemption_is_load_bearing() {
        let mut exempt = 0;
        for (amax, er, ec, spread, ncl, nrg) in tiny_rows() {
            let w = compute_a17_row(&amax).unwrap();
            assert_eq!((&w.e_raw, &w.e_clamped, w.spread, w.n_clamped, w.n_range_clamped), (&er, &ec, spread, ncl, nrg));
            assert_eq!(verify_a17_row(&amax, &w.e_clamped, &w.nz), Ok(spread));
            assert_eq!(twin::clamp_row(&amax), (w.e_clamped.clone(), w.nz.clone(), 0));
            assert!(twin::row_flags(&amax, &w.e_clamped, &w.nz).iter().all(|&f| f == 0));
            for m in A17Mutant::ALL {
                assert_eq!(verify_a17_row_mutant(&amax, &w.e_clamped, &w.nz, m), Ok(spread), "{m:?}");
            }
            let floor = w.e_max.unwrap() as i64 - CLAMP_BINADES_PER_OP as i64;
            for (t, &c) in w.e_clamped.iter().enumerate() {
                // tiles at -126 that only the exemption keeps: not the floor, amax <= 448 * 2^-127
                if c == UE8M0_MIN_EXP && c as i64 != floor && cmp_amax_448_pow2(amax[t], -127) != Ordering::Greater {
                    exempt += 1;
                }
            }
        }
        assert_eq!(exempt, 4, "the strict lower bracket would refuse these honest tiles");
        eprintln!("A17_CLAMP126_ROWS rows={} exempt_tiles={exempt}", tiny_rows().len());
    }

    /// A named forgery: the spec must refuse it with `want`; `kills`, when
    /// set, names the mutant that must accept it.
    struct Forgery {
        name: &'static str,
        amax: Vec<u32>,
        e: Vec<i32>,
        nz: Vec<u8>,
        want: A17Error,
        kills: Option<A17Mutant>,
    }

    fn scale_forgeries() -> Vec<Forgery> {
        use A17Error::*;
        use A17Mutant::*;
        let amax = hand_row();
        let w = compute_a17_row(&amax).unwrap();
        let f = |name, de: &[(usize, i32)], dz: &[(usize, u8)], want, kills| {
            let (mut e, mut nz) = (w.e_clamped.clone(), w.nz.clone());
            for &(t, v) in de {
                e[t] = v;
            }
            for &(t, v) in dz {
                nz[t] = v;
            }
            Forgery { name, amax: amax.clone(), e, nz, want, kills }
        };
        let shift = |d: i32| -> Vec<(usize, i32)> { (0..8).filter(|&t| w.nz[t] == 1).map(|t| (t, w.e_clamped[t] + d)).collect() };
        let mut v = vec![
            f("plus1_unclamped", &[(2, 10)], &[], LowerBracket { tile: 2, claimed: 10, floor: 4 }, Some(SkipLowerBracket)),
            f("minus1_unclamped", &[(2, 8)], &[], UpperBracket { tile: 2, claimed: 8 }, Some(SkipUpperBracket)),
            f("unclamped_low_tile", &[(1, 3)], &[], ClampFloor { tile: 1, claimed: 3, floor: 4 }, Some(SkipClampFloor)),
            f("deep_unclamped_tile", &[(7, -5)], &[], ClampFloor { tile: 7, claimed: -5, floor: 4 }, Some(SkipClampFloor)),
            f("overraised_tile", &[(1, 5)], &[], LowerBracket { tile: 1, claimed: 5, floor: 4 }, Some(SkipLowerBracket)),
            f("minus1_at_floor", &[(6, 3)], &[], UpperBracket { tile: 6, claimed: 3 }, None),
            f("plus1_argmax", &[(0, 11)], &[], LowerBracket { tile: 0, claimed: 11, floor: 5 }, None),
            f("minus1_argmax_twin", &[(0, 9)], &[], UpperBracket { tile: 0, claimed: 9 }, Some(SkipUpperBracket)),
            f("shift_all_plus1", &shift(1), &[], LowerBracket { tile: 0, claimed: 11, floor: 5 }, Some(SkipLowerBracket)),
            f("shift_all_minus1", &shift(-1), &[], UpperBracket { tile: 0, claimed: 9 }, Some(SkipUpperBracket)),
            f("nz_drop", &[(2, 0)], &[(2, 0)], NzFlag { tile: 2, claimed: 0 }, Some(SkipNzCheck)),
            f("nz_add_zero_tile", &[(4, 4)], &[(4, 1)], NzFlag { tile: 4, claimed: 1 }, Some(SkipNzCheck)),
            f("nz_two", &[], &[(2, 2)], NzFlag { tile: 2, claimed: 2 }, Some(SkipNzCheck)),
            f("inactive_exponent", &[(4, 7)], &[], InactiveExponent { tile: 4, claimed: 7 }, Some(SkipInactiveCheck)),
        ];
        let signed = amax[2] | 0x8000_0000;
        let mut sg = f("signed_amax", &[], &[], SignedAmax { tile: 2, bits: signed }, Some(SkipFiniteCheck));
        sg.amax[2] = signed;
        v.push(sg);
        let mut nan7 = f("nan_tile", &[], &[], NonFinite { tile: Some(7), bits: NAN }, None);
        nan7.amax[7] = NAN;
        v.push(nan7);
        for (name, bits, want) in [
            ("nan_single", NAN, NonFinite { tile: Some(0), bits: NAN }),
            ("inf_single", INF, NonFinite { tile: Some(0), bits: INF }),
            ("neg_inf_single", 0xFF80_0000, SignedAmax { tile: 0, bits: 0xFF80_0000 }),
        ] {
            // e = 120 brackets the NaN or Inf magnitude read as a number
            v.push(Forgery { name, amax: vec![bits], e: vec![120], nz: vec![1], want, kills: Some(SkipFiniteCheck) });
        }
        v.push(Forgery {
            name: "short_claims",
            amax: amax.clone(),
            e: w.e_clamped[..7].to_vec(),
            nz: w.nz.clone(),
            want: Shape { what: "claimed_e_clamped", got: 7, want: 8 },
            kills: None,
        });
        v.extend(range_forgeries());
        v
    }

    /// Forgeries at the `[-126, 126]` clamp of D12 = K1-7.
    fn range_forgeries() -> Vec<Forgery> {
        use A17Error::*;
        use A17Mutant::*;
        let g = |name, amax: Vec<u32>, e: Vec<i32>, want, kills| {
            let nz = amax.iter().map(|&a| (a & MAG != 0) as u8).collect();
            Forgery { name, amax, e, nz, want, kills }
        };
        let tiny = vec![1, 0x007F_FFFF, B127, B127 + 1, 0];
        vec![
            // the unclamped exponent: every bracket holds, only the range refuses
            g("range_lo_b127_true_bracket", vec![B127], vec![-127], ExponentRange { tile: 0, claimed: -127 }, Some(SkipRangeCheck)),
            g("range_lo_min_subnormal_unclamped", vec![1], vec![-157], ExponentRange { tile: 0, claimed: -157 }, Some(SkipRangeCheck)),
            g(
                "range_lo_at_floor",
                vec![word(-122), 1],
                vec![-122, -128],
                ExponentRange { tile: 1, claimed: -128 },
                Some(SkipRangeCheck),
            ),
            // the rule without the range clamp: e_max -134, floor -140
            g(
                "range_lo_pre_clamp_rule_row",
                vec![1, 0x007F_FFFF],
                vec![-140, -134],
                ExponentRange { tile: 0, claimed: -140 },
                Some(SkipRangeCheck),
            ),
            g(
                "range_lo_minus1_on_tiny_row",
                tiny.clone(),
                vec![-127, -126, -126, -126, 0],
                ExponentRange { tile: 0, claimed: -127 },
                None,
            ),
            g("range_hi_127_max_finite", vec![0x7F7F_FFFF], vec![127], ExponentRange { tile: 0, claimed: 127 }, None),
            g("range_hi_i32_max", vec![word(3)], vec![i32::MAX], ExponentRange { tile: 0, claimed: i32::MAX }, None),
            g("range_lo_i32_min", vec![word(3)], vec![i32::MIN], ExponentRange { tile: 0, claimed: i32::MIN }, None),
            g("hi_126_max_finite", vec![0x7F7F_FFFF], vec![126], LowerBracket { tile: 0, claimed: 126, floor: 120 }, Some(SkipLowerBracket)),
            // -126 is accepted only where amax <= 448 * 2^-126 and the floor allows it
            g("minus126_above_bracket", vec![word(-125)], vec![-126], UpperBracket { tile: 0, claimed: -126 }, Some(SkipUpperBracket)),
            g(
                "minus126_below_floor",
                vec![word(-118), 1],
                vec![-118, -126],
                ClampFloor { tile: 1, claimed: -126, floor: -124 },
                Some(SkipClampFloor),
            ),
            g(
                "minus125_on_tiny_row",
                tiny.clone(),
                vec![-125, -126, -126, -126, 0],
                LowerBracket { tile: 0, claimed: -125, floor: -131 },
                Some(SkipLowerBracket),
            ),
            g("tiny_inactive_exponent", tiny, vec![-126, -126, -126, -126, -126], InactiveExponent { tile: 4, claimed: -126 }, Some(SkipInactiveCheck)),
        ]
    }

    /// `(name, a_e, a_nz, b_e, b_nz, k_dim, want, kills)`.
    type SpreadForgery = (&'static str, Vec<i32>, Vec<u8>, Vec<i32>, Vec<u8>, usize, A17Error, Option<A17Mutant>);

    fn spread_forgeries() -> Vec<SpreadForgery> {
        use A17Error::*;
        use A17Mutant::*;
        let row = |bk: usize, t: usize, d: i32| -> Vec<i32> { (0..bk).map(|i| if i == t { d } else { 0 }).collect() };
        let ones = |bk: usize| vec![1u8; bk];
        let mut nz2 = ones(64);
        nz2[3] = 2;
        let mut a13 = row(64, 1, 13);
        a13[3] = 40;
        vec![
            ("spread13_k8192", row(64, 1, 13), ones(64), vec![0; 64], ones(64), 8192, ProductSpread { spread: 13 }, Some(SkipSpreadCap)),
            ("spread14_k8192", row(64, 1, -14), ones(64), vec![0; 64], ones(64), 8192, ProductSpread { spread: 14 }, None),
            (
                "spread13_split_across_operands",
                row(64, 5, 7),
                ones(64),
                row(64, 5, 6),
                ones(64),
                8192,
                ProductSpread { spread: 13 },
                Some(SkipSpreadCap),
            ),
            ("spread12_k32768", row(256, 1, 12), ones(256), vec![0; 256], ones(256), 32768, SumBudget { k_terms: 32768, spread: 12 }, Some(SkipBitBudget)),
            ("spread12_k21504", row(168, 9, 12), ones(168), vec![0; 168], ones(168), 21504, SumBudget { k_terms: 21504, spread: 12 }, Some(SkipBitBudget)),
            ("nz_two_product", a13, nz2, vec![0; 64], ones(64), 8192, NzFlag { tile: 3, claimed: 2 }, None),
            ("nz_two_hides_tile", row(64, 3, 40), { let mut z = ones(64); z[3] = 2; z }, vec![0; 64], ones(64), 8192, NzFlag { tile: 3, claimed: 2 }, Some(SkipNzCheck)),
            ("kdim_mismatch", vec![0; 63], ones(63), vec![0; 63], ones(63), 8192, Shape { what: "ceil(k_dim / 128) tiles", got: 64, want: 63 }, None),
        ]
    }

    #[test]
    fn f_scale_forgeries_are_refused_by_name_and_each_mutant_accepts_its_forgery() {
        let (mut kills, mut range) = (0, 0);
        let fs = scale_forgeries();
        for f in &fs {
            assert_eq!(verify_a17_row(&f.amax, &f.e, &f.nz), Err(f.want), "{} must be refused by name", f.name);
            if let Some(m) = f.kills {
                assert!(verify_a17_row_mutant(&f.amax, &f.e, &f.nz, m).is_ok(), "{}: mutant {m:?} must accept", f.name);
                kills += 1;
            }
            // the CUDA flag model refuses exactly the same rows (shape errors aside)
            if f.e.len() == f.amax.len() {
                let flags = twin::row_flags(&f.amax, &f.e, &f.nz);
                assert!(flags.iter().any(|&x| x != 0), "{}: twin flags", f.name);
                if let A17Error::ExponentRange { tile, .. } = f.want {
                    assert_ne!(flags[tile] & twin::BAD_RANGE, 0, "{}: twin BAD_RANGE", f.name);
                    range += 1;
                }
            }
        }
        assert_eq!(range, 8, "range forgeries");
        // positive control: the honest row passes the spec and every mutant
        let amax = hand_row();
        let w = compute_a17_row(&amax).unwrap();
        for m in A17Mutant::ALL {
            assert_eq!(verify_a17_row_mutant(&amax, &w.e_clamped, &w.nz, m), Ok(6), "{m:?} on the honest row");
        }
        eprintln!("A17_F_SCALE hand_forgeries={} refused={} mutant_accepts={kills} range_refused={range}", fs.len(), fs.len());
    }

    #[test]
    fn f_spread_forgeries_are_refused_by_name_and_budget_edges_are_exact() {
        let mut kills = 0;
        let fs = spread_forgeries();
        for (name, ae, an, be, bn, k, want, m) in &fs {
            assert_eq!(verify_a17_product_spread(ae, an, be, bn, *k), Err(*want), "{name} must be refused by name");
            if let Some(m) = m {
                assert!(verify_a17_product_spread_mutant(ae, an, be, bn, *k, *m).is_ok(), "{name}: {m:?} must accept");
                kills += 1;
            }
        }
        // positive controls at the edges: 61.62 bits at K = 16,384, spread 12
        let ok = |bk: usize, d: i32, k: usize| {
            let a: Vec<i32> = (0..bk).map(|i| if i == 1 { d } else { 0 }).collect();
            verify_a17_product_spread(&a, &vec![1; bk], &vec![0; bk], &vec![1; bk], k)
        };
        assert_eq!(ok(64, 12, 8192), Ok(12));
        assert_eq!(ok(64, -12, 8192), Ok(12));
        assert_eq!(ok(128, 12, 16384), Ok(12));
        assert_eq!(ok(167, 12, 21376), Ok(12));
        assert_eq!(ok(64, 12, 8100), Ok(12), "k_dim need not be a tile multiple");
        assert_eq!(ok(1, 0, 1), Ok(0));
        // the exact budget against 35.62 + log2(K) + spread < 62
        assert!(sum_fits_budget(16384, 12) && !sum_fits_budget(16384, 13));
        assert!(sum_fits_budget(8192, 13) && !sum_fits_budget(8192, 14));
        assert!(sum_fits_budget(21399, 12) && !sum_fits_budget(21400, 12));
        assert!(!sum_fits_budget(1, 62) && !sum_fits_budget(1, -1));
        // an inactive tile on either side drops out of the spread
        let mut an = vec![1u8; 64];
        an[1] = 0;
        let mut ae = vec![0i32; 64];
        ae[1] = 0;
        ae[2] = 12;
        assert_eq!(verify_a17_product_spread(&ae, &an, &vec![-30; 64], &vec![1; 64], 8192), Ok(12));
        assert_eq!(verify_a17_product_spread(&[5], &[0], &[9], &[1], 128), Ok(0));
        eprintln!("A17_F_SPREAD forgeries={} refused={} mutant_accepts={kills}", fs.len(), fs.len());
    }

    #[test]
    fn every_mutant_is_killed_by_a_forgery_the_spec_refuses() {
        let fs = scale_forgeries();
        let ss = spread_forgeries();
        for m in A17Mutant::ALL {
            let by_row = fs.iter().filter(|f| f.kills == Some(m)).count();
            let by_spread = ss.iter().filter(|s| s.7 == Some(m)).count();
            assert!(by_row + by_spread > 0, "mutant {m:?} has no killing forgery");
            for f in fs.iter().filter(|f| f.kills == Some(m)) {
                assert!(verify_a17_row(&f.amax, &f.e, &f.nz).is_err() && verify_a17_row_mutant(&f.amax, &f.e, &f.nz, m).is_ok());
            }
            for (_, ae, an, be, bn, k, _, _) in ss.iter().filter(|s| s.7 == Some(m)) {
                assert!(verify_a17_product_spread(ae, an, be, bn, *k).is_err());
                assert!(verify_a17_product_spread_mutant(ae, an, be, bn, *k, m).is_ok());
            }
            eprintln!("A17_MUTANT {m:?} killed_by={}", by_row + by_spread);
        }
        eprintln!("A17_MUTANTS killed={}/{}", A17Mutant::ALL.len(), A17Mutant::ALL.len());
    }

    #[test]
    fn kat_shapes_verify_match_the_cuda_twin_and_digest_to_the_pins() {
        let mut tiles = 0usize;
        let mut rows_n = 0usize;
        let mut clamped = 0usize;
        let mut range_clamped = 0usize;
        let mut inactive = 0usize;
        let mut wrong = Vec::new();
        for s in &SHAPES {
            let (amax, rows) = kat::run(s);
            let bk = s.k / TILE;
            for (r, w) in amax.chunks(bk).zip(&rows) {
                assert_eq!(verify_a17_row(r, &w.e_clamped, &w.nz), Ok(w.spread), "{} honest row", s.name);
                assert!(w.spread <= CLAMP_BINADES_PER_OP);
                assert!(w.e_clamped.iter().all(|&c| (UE8M0_MIN_EXP..=UE8M0_MAX_EXP).contains(&c)));
                assert_eq!(twin::clamp_row(r), (w.e_clamped.clone(), w.nz.clone(), 0), "{} twin clamp", s.name);
                assert!(twin::row_flags(r, &w.e_clamped, &w.nz).iter().all(|&f| f == 0));
                clamped += w.n_clamped;
                range_clamped += w.n_range_clamped;
                inactive += w.nz.iter().filter(|&&z| z == 0).count();
                rows_n += 1;
            }
            tiles += amax.len();
            let d = kat::digest(&amax, &rows);
            eprintln!("A17_KAT {} tiles={} digest={d}", s.name, amax.len());
            if d != s.digest {
                wrong.push(s.name);
            }
        }
        assert!(wrong.is_empty(), "pin the digests above: {wrong:?}");
        assert!(clamped > 0 && inactive > 0 && range_clamped > 0);
        eprintln!(
            "A17_KAT shapes={} rows={rows_n} tiles={tiles} clamped={clamped} range_clamped={range_clamped} inactive={inactive}",
            SHAPES.len()
        );
    }

    /// Forgeries on the KAT rows: every eligible row of each class is
    /// tampered at 1 random tile; the spec refuses by name, and the paired
    /// mutant accepts.
    #[test]
    fn f_scale_forgeries_on_every_kat_row() {
        use A17Error::*;
        use A17Mutant::*;
        let mut r = SplitMix(0xA17_F5CA);
        let mut refused = [0usize; 8];
        let mut accepted = [0usize; 5];
        for s in &SHAPES {
            let (amax, rows) = kat::run(s);
            for (a, w) in amax.chunks(s.k / TILE).zip(&rows) {
                let Some(m) = w.e_max else { continue };
                let floor = m - CLAMP_BINADES_PER_OP;
                let act: Vec<usize> = (0..a.len()).filter(|&t| w.nz[t] == 1).collect();
                let pick = |r: &mut SplitMix, f: &dyn Fn(usize) -> bool| -> Option<usize> {
                    let c: Vec<usize> = act.iter().copied().filter(|&t| f(t)).collect();
                    (!c.is_empty()).then(|| c[r.below(c.len() as u64) as usize])
                };
                let er = &w.e_raw;
                let classes: [(Option<usize>, i32, A17Mutant); 5] = [
                    (pick(&mut r, &|t| er[t] >= floor && er[t] < m), 1, SkipLowerBracket),
                    (pick(&mut r, &|t| er[t] > floor && er[t] < m && er[t] > UE8M0_MIN_EXP), -1, SkipUpperBracket),
                    (pick(&mut r, &|t| er[t] < floor), 0, SkipClampFloor),
                    (pick(&mut r, &|t| er[t] < floor), 1, SkipLowerBracket),
                    (pick(&mut r, &|t| er[t] < m), 0, SkipNzCheck),
                ];
                for (ci, &(t, d, mu)) in classes.iter().enumerate() {
                    let Some(t) = t else { continue };
                    let (mut e, mut nz) = (w.e_clamped.clone(), w.nz.clone());
                    let want = match ci {
                        0 => {
                            e[t] = er[t] + 1;
                            LowerBracket { tile: t, claimed: e[t], floor: floor as i64 }
                        }
                        1 => {
                            e[t] = er[t] - 1;
                            UpperBracket { tile: t, claimed: e[t] }
                        }
                        2 => {
                            e[t] = er[t];
                            ClampFloor { tile: t, claimed: e[t], floor: floor as i64 }
                        }
                        3 => {
                            e[t] = floor + d;
                            LowerBracket { tile: t, claimed: e[t], floor: floor as i64 }
                        }
                        _ => {
                            e[t] = 0;
                            nz[t] = 0;
                            NzFlag { tile: t, claimed: 0 }
                        }
                    };
                    assert_eq!(verify_a17_row(a, &e, &nz), Err(want), "{} class {ci}", s.name);
                    assert!(twin::row_flags(a, &e, &nz).iter().any(|&f| f != 0));
                    refused[ci] += 1;
                    assert!(verify_a17_row_mutant(a, &e, &nz, mu).is_ok(), "{} class {ci} {mu:?}", s.name);
                    accepted[ci] += 1;
                }
                // a NaN in place of a non-argmax active tile
                if let Some(t) = pick(&mut r, &|t| er[t] < m) {
                    let mut a2 = a.to_vec();
                    a2[t] = NAN | (r.next_u64() as u32 & 0x3F_FFFF);
                    assert_eq!(verify_a17_row(&a2, &w.e_clamped, &w.nz), Err(NonFinite { tile: Some(t), bits: a2[t] }));
                    refused[5] += 1;
                }
                // the range clamp: -127 on a tile held at -126, then 127 on every active tile
                if let Some(t) = pick(&mut r, &|t| w.e_clamped[t] == UE8M0_MIN_EXP) {
                    let mut e = w.e_clamped.clone();
                    e[t] = UE8M0_MIN_EXP - 1;
                    assert_eq!(verify_a17_row(a, &e, &w.nz), Err(ExponentRange { tile: t, claimed: e[t] }), "{}", s.name);
                    assert_ne!(twin::row_flags(a, &e, &w.nz)[t] & twin::BAD_RANGE, 0);
                    refused[6] += 1;
                }
                let mut e = w.e_clamped.clone();
                act.iter().for_each(|&t| e[t] = UE8M0_MAX_EXP + 1);
                let want = ExponentRange { tile: act[0], claimed: UE8M0_MAX_EXP + 1 };
                assert_eq!(verify_a17_row(a, &e, &w.nz), Err(want), "{}", s.name);
                assert!(twin::row_flags(a, &e, &w.nz).iter().zip(&w.nz).all(|(&f, &z)| z == 0 || f & twin::BAD_RANGE != 0));
                refused[7] += 1;
            }
        }
        assert!(refused.iter().all(|&n| n > 0), "every class ran: {refused:?}");
        eprintln!(
            "A17_F_SCALE_KAT plus1={} minus1={} unclamped={} overraised={} nz_drop={} nan={} range_lo={} range_hi={} mutant_accepts={}",
            refused[0],
            refused[1],
            refused[2],
            refused[3],
            refused[4],
            refused[5],
            refused[6],
            refused[7],
            accepted.iter().sum::<usize>()
        );
    }

    /// The CUDA flag model refuses exactly the rows the verifier refuses, on
    /// random rows with random tampers (honest, +-k binades, nz flips, NaN,
    /// Inf, signed words, random exponents).
    #[test]
    fn twin_flags_agree_with_the_verifier_on_random_tampers() {
        let mut r = SplitMix(0xA17_7A1F);
        let (mut n, mut rejected, mut range) = (0usize, 0usize, 0usize);
        for _ in 0..200_000 {
            let bk = 1 + r.below(12) as usize;
            let base = r.below(255) as i64;
            let amax: Vec<u32> = (0..bk)
                .map(|_| match r.below(20) {
                    0 => 0,
                    1 => r.next_u64() as u32 & MAN,
                    2 if r.below(8) == 0 => [NAN, INF, 0xFFC0_0000, word(0) | 0x8000_0000][r.below(4) as usize],
                    _ => {
                        let ef = (base - r.below(14) as i64).clamp(1, 254) as u32;
                        (ef << 23) | (r.next_u64() as u32 & MAN)
                    }
                })
                .collect();
            let (mut e, mut nz) = match compute_a17_row(&amax) {
                Ok(w) => (w.e_clamped, w.nz),
                Err(_) => ((0..bk).map(|_| r.below(300) as i32 - 160).collect(), (0..bk).map(|_| r.below(2) as u8).collect()),
            };
            let t = r.below(bk as u64) as usize;
            match r.below(8) {
                0 => {}
                1 => e[t] += r.below(5) as i32 - 2,
                2 => nz[t] = r.below(3) as u8,
                3 => e[t] = r.below(300) as i32 - 160,
                4 => e[t] = [i32::MIN, i32::MAX, -1025, 1025, -127, -126, 126, 127][r.below(8) as usize],
                5 => e.iter_mut().for_each(|x| *x += 1),
                6 => e.iter_mut().for_each(|x| *x -= 1),
                _ => {
                    e[t] -= 6;
                    nz[t] = 1;
                }
            }
            let ok = verify_a17_row(&amax, &e, &nz).is_ok();
            let flags = twin::row_flags(&amax, &e, &nz);
            assert_eq!(flags.iter().all(|&f| f == 0), ok, "amax={amax:x?} e={e:?} nz={nz:?} flags={flags:?}");
            for (&a, &c) in amax.iter().zip(&e) {
                if twin::is_bad(a) == 0 && a != 0 {
                    for d in [-30i32, -2, -1, 0, 1, 2, 30] {
                        let cc = c.clamp(-1024, 1024).saturating_add(d).clamp(-1024, 1024);
                        let exact = cmp_amax_448_pow2(a, cc as i64) == Ordering::Greater;
                        assert_eq!(twin::gt448(a, cc) == 1, exact, "gt448 a={a:#x} c={cc}");
                    }
                }
            }
            n += 1;
            rejected += (!ok) as usize;
            range += flags.iter().any(|&f| f & twin::BAD_RANGE != 0) as usize;
        }
        assert!(rejected > 0 && rejected < n && range > 0);
        eprintln!("A17_TWIN_FLAGS cases={n} rejected={rejected} accepted={} range_flagged={range}", n - rejected);
    }

    /// Llama Nano 8M GEMM operands on the KAT data: every output entry's
    /// spread is at most 12 binades and inside the 62-bit budget, and the raw
    /// (unclamped) exponents break the cap on some entries.
    #[test]
    fn llama_nano_8m_product_spreads_stay_within_12_binades() {
        let (_, xt) = kat::run(&SHAPES[3]);
        let (_, dyt) = kat::run(&SHAPES[5]);
        let (mut pairs, mut max_s, mut raw_refused, mut raw_max) = (0usize, 0i32, 0usize, 0i64);
        for a in &xt {
            for b in &dyt {
                let s = verify_a17_product_spread(&a.e_clamped, &a.nz, &b.e_clamped, &b.nz, 8192).unwrap();
                max_s = max_s.max(s);
                match verify_a17_product_spread(&a.e_raw, &a.nz, &b.e_raw, &b.nz, 8192) {
                    Err(A17Error::ProductSpread { spread }) => {
                        raw_refused += 1;
                        raw_max = raw_max.max(spread);
                    }
                    Err(e) => panic!("raw: {e}"),
                    Ok(_) => {}
                }
                pairs += 1;
            }
        }
        assert_eq!(pairs, 256 * 256);
        assert!(max_s <= MAX_PRODUCT_SPREAD_BINADES);
        assert!(raw_refused > 0, "the clamp must matter on this data");
        eprintln!("A17_NANO8M wgrad K=8192 B_k=64 pairs={pairs} max_spread={max_s} raw_refused={raw_refused} raw_max_spread={raw_max}");
        // forward: activations (1x128 tiles) against 128x128 weight row blocks
        for (ai, wi, k) in [(2usize, 4usize, 256usize), (1, 0, 1024)] {
            let (_, ar) = kat::run(&SHAPES[ai]);
            let (_, wr) = kat::run(&SHAPES[wi]);
            let (mut p, mut mx) = (0usize, 0i32);
            for a in &ar {
                for b in &wr {
                    mx = mx.max(verify_a17_product_spread(&a.e_clamped, &a.nz, &b.e_clamped, &b.nz, k).unwrap());
                    p += 1;
                }
            }
            assert!(mx <= MAX_PRODUCT_SPREAD_BINADES);
            eprintln!("A17_NANO8M fwd K={k} B_k={} pairs={p} max_spread={mx}", k / TILE);
        }
    }

    #[test]
    fn tile_amax_matches_a_direct_scan_and_refuses_bad_shapes() {
        let x = kat::tensor(7, 256, 256, 128);
        let a = tile_amax_bits(&x, 256, 256, 128).unwrap();
        assert_eq!(a.len(), 4);
        for (t, &got) in a.iter().enumerate() {
            let (rb, b) = (t / 2, t % 2);
            let want = (0..128).flat_map(|i| (0..128).map(move |j| (i, j))).map(|(i, j)| x[(rb * 128 + i) * 256 + b * 128 + j] & MAG).max().unwrap();
            assert_eq!(got, want);
        }
        let neg0 = vec![0x8000_0000u32; 128];
        assert_eq!(tile_amax_bits(&neg0, 1, 128, 1).unwrap(), vec![0]);
        assert!(matches!(tile_amax_bits(&x, 256, 255, 1), Err(A17Error::Shape { .. })));
        assert!(matches!(tile_amax_bits(&x, 256, 256, 2), Err(A17Error::Shape { .. })));
        assert!(matches!(tile_amax_bits(&x, 100, 256, 128), Err(A17Error::Shape { .. })));
        assert!(matches!(tile_amax_bits(&x[1..], 256, 256, 1), Err(A17Error::Shape { .. })));
    }
}
