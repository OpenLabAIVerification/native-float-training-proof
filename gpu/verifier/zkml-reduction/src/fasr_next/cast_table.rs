//! The exact-cast code table, DERIVED from the site quantizer (spec v1.2.1
//! 1.6.2, 9.3).
//!
//! Row `c`: `VAL` = code value x 2^f; `LO..=HI` = the fiber of `c` at frac `f`
//! (clipped to `|w| <= 2^62 - 1`); `SP`/`SN` = 1 on the saturation rows of a
//! saturable site (T-4: the unbounded side holds 0). At a non-saturable site
//! T-5 caps the top rows at `HI[+max] = T`, `LO[-max] = -T`, `T = sat << f`.
//! Empty rows are `VAL = 0, LO = 1, HI = 0, SP = SN = 0`.
//!
//! This is the auditor's derivation, from the spec text only. The tests check
//! it against a direct quantizer written separately.

use super::field::{B, embed_i128};
use super::fs::CTX_CODE_TABLE;
use zkml_verifier::fasr_next::{
    CastQuantizer, GRID_OCP448, GRID_PIERRE_BF16, GRID_PIERRE480, TIE_AWAY, TYPE_BF16, TYPE_FP8,
};

/// Clip of every endpoint: `|w| <= 2^62 - 1`.
pub const CLIP: i64 = (1i64 << 62) - 1;
/// Wide-leg width (saturable fp8 sites only).
pub const WB: u32 = 62;
/// bf16 tight-leg width.
pub const R_BF16: u32 = 55;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeRow {
    pub val: i64,
    pub lo: i64,
    pub hi: i64,
    pub sp: u8,
    pub sn: u8,
}

pub const EMPTY: CodeRow = CodeRow {
    val: 0,
    lo: 1,
    hi: 0,
    sp: 0,
    sn: 0,
};

impl CodeRow {
    pub fn is_empty(&self) -> bool {
        self.sp == 0 && self.sn == 0 && self.lo > self.hi
    }
    /// Does `w` lie in the accepted set of this row?
    pub fn holds(&self, w: i128) -> bool {
        let (lo, hi) = (self.lo as i128, self.hi as i128);
        if self.sp == 1 {
            w >= lo
        } else if self.sn == 1 {
            w <= hi
        } else {
            lo <= w && w <= hi
        }
    }
}

#[derive(Clone, Debug)]
pub struct CodeTable {
    pub q: CastQuantizer,
    pub rows: Vec<CodeRow>,
    /// Tight-leg width `R`: `f + 6` (fp8) or 55 (bf16), never from the table.
    pub r_bits: u32,
    /// R2': the top live magnitude code of a capped fp8 table (`None`: the
    /// grid's own top). Rows above it are empty and `T = T_cap`.
    pub kcap: Option<u32>,
}

/// The tight-leg width of a quantizer (spec 1.6.3).
pub fn r_bits(q: &CastQuantizer) -> u32 {
    if q.ty == TYPE_BF16 { R_BF16 } else { q.f + 6 }
}

/// Code bits of a type: 8 (fp8) or 16 (bf16).
pub fn code_bits_of(ty: u8) -> usize {
    if ty == TYPE_BF16 { 16 } else { 8 }
}

/// Magnitude of fp8 code `k` in `0..128`, in units of `2^-9`.
pub fn mag(k: u32) -> i64 {
    let (e, m) = (k >> 3, (k & 7) as i64);
    if e == 0 { m } else { (8 + m) << (e - 1) }
}

/// fp8 saturation magnitude code: 127 (480) or 126 (448).
fn kmax(grid: u8) -> u32 {
    if grid == GRID_OCP448 { 126 } else { 127 }
}

/// The top magnitude code of the grid of `q`: 126 (OCP448) or 127 (PIERRE480).
pub fn fp8_kmax(q: &CastQuantizer) -> u32 {
    kmax(q.grid)
}

/// `T = sat << f` of an fp8 quantizer.
pub fn fp8_t(q: &CastQuantizer) -> i64 {
    (2 * mag(kmax(q.grid))) << (q.f - 10)
}

/// `T_cap = value(kcap) << f` of a capped non-saturable fp8 table (R2').
pub fn fp8_t_cap(q: &CastQuantizer, kcap: u32) -> i64 {
    (2 * mag(kcap)) << (q.f - 10)
}

/// Tie bits `(tl, th)` of positive magnitude code `k`: 1 iff that midpoint is
/// NOT in the fiber.
fn tie_bits(tie: u8, k: u32) -> (i64, i64) {
    if tie == TIE_AWAY {
        (0, 1)
    } else {
        let odd = (k & 1) as i64;
        (odd, odd)
    }
}

fn derive_fp8(q: &CastQuantizer, kcap: Option<u32>) -> Vec<CodeRow> {
    let km = kcap.unwrap_or_else(|| kmax(q.grid));
    let sc: i64 = 1i64 << (q.f - 10);
    let t = (2 * mag(km)) << (q.f - 10);
    let mut pos = vec![EMPTY; 128];
    for k in 0..=km {
        let a = 2 * mag(k);
        let (tl, th) = tie_bits(q.tie, k);
        let lo = if k == 0 {
            0
        } else {
            sc * (mag(k - 1) + mag(k)) + tl
        };
        let mut row = CodeRow {
            val: sc * a,
            lo,
            hi: 0,
            sp: 0,
            sn: 0,
        };
        if k < km {
            row.hi = sc * (mag(k) + mag(k + 1)) - th;
        } else if q.saturable == 1 {
            row.sp = 1; // T-4
        } else {
            row.hi = t; // T-5
        }
        pos[k as usize] = row;
    }
    let mut rows = vec![EMPTY; 256];
    for k in 0..128usize {
        rows[k] = pos[k];
        let p = pos[k];
        rows[128 + k] = if k == 0 || p.is_empty() {
            EMPTY
        } else if p.sp == 1 {
            CodeRow {
                val: -p.val,
                lo: 0,
                hi: -p.lo,
                sp: 0,
                sn: 1,
            }
        } else {
            CodeRow {
                val: -p.val,
                lo: -p.hi,
                hi: -p.lo,
                sp: 0,
                sn: 0,
            }
        };
    }
    // Z1: a negative w whose magnitude rounds to 0 gives -0.
    let nz = CodeRow {
        val: 0,
        lo: -pos[0].hi,
        hi: -1,
        sp: 0,
        sn: 0,
    };
    rows[128] = if nz.lo > nz.hi { EMPTY } else { nz };
    rows
}

/// `LO` and `HI` candidates for a boundary `X = n * 2^sh` (spec 1.6.2 bf16).
fn bound(n: i128, sh: i32, owned: bool) -> (i128, i128) {
    if sh >= 0 {
        let x = n << sh;
        return if owned { (x, x) } else { (x + 1, x - 1) };
    }
    let d = 1i128 << (-sh);
    if n % d == 0 {
        let x = n / d;
        if owned { (x, x) } else { (x + 1, x - 1) }
    } else {
        (n.div_euclid(d) + 1, n.div_euclid(d))
    }
}

fn derive_bf16(q: &CastQuantizer) -> Option<Vec<CodeRow>> {
    let f = q.f as i32;
    let mut rows = vec![EMPTY; 1 << 16];
    // +0: |w| <= ceil(2^(f-14)) - 1.
    let m0: i64 = if f >= 14 { (1i64 << (f - 14)) - 1 } else { 0 };
    rows[0] = CodeRow {
        val: 0,
        lo: -m0,
        hi: m0,
        sp: 0,
        sn: 0,
    };
    for e in 113i32..=254 {
        if e - 127 + f >= 63 {
            break;
        }
        for m in 0i32..128 {
            let sig = (128 + m) as i128;
            let (lo, _) = if e == 113 && m == 0 {
                bound(1, -14 + f, true)
            } else if m > 0 {
                bound(2 * sig - 1, e - 135 + f, true)
            } else {
                bound(511, e - 136 + f, true)
            };
            let (_, hi) = bound(2 * sig + 1, e - 135 + f, false);
            let hi = hi.min(CLIP as i128);
            if lo > CLIP as i128 || lo > hi {
                continue;
            }
            let vsh = e - 134 + f;
            let val = if vsh >= 0 {
                sig << vsh
            } else if sig % (1i128 << -vsh) == 0 {
                sig >> -vsh
            } else {
                return None; // a live row needs an integer VAL
            };
            let c = ((e as usize) << 7) | m as usize;
            rows[c] = CodeRow {
                val: val as i64,
                lo: lo as i64,
                hi: hi as i64,
                sp: 0,
                sn: 0,
            };
            rows[c | 0x8000] = CodeRow {
                val: -val as i64,
                lo: -hi as i64,
                hi: -lo as i64,
                sp: 0,
                sn: 0,
            };
        }
    }
    Some(rows)
}

/// Derive the table; `None` if the quantizer fails its screen or a generator
/// assertion (endpoint clip, `HI - LO < 2^R`, integer `VAL`).
pub fn derive(q: &CastQuantizer) -> Option<CodeTable> {
    derive_capped(q, None)
}

/// [`derive`] with the R2' cap: `kcap = Some(k)` ends a NON-saturable fp8
/// table at magnitude code `k` (`1 <= k <= kmax`). The rows above `k` are
/// empty, row `k` takes `HI = T_cap = value(k) << f`, and the negative side
/// mirrors it. A saturable, bf16 or out-of-range cap gives `None`.
pub fn derive_capped(q: &CastQuantizer, kcap: Option<u32>) -> Option<CodeTable> {
    if !q.shape_ok() {
        return None;
    }
    if let Some(k) = kcap {
        let ok = q.ty == TYPE_FP8 && q.saturable == 0 && (1..=kmax(q.grid)).contains(&k);
        if !ok {
            return None;
        }
    }
    let rows = match (q.ty, q.grid) {
        (TYPE_FP8, GRID_PIERRE480 | GRID_OCP448) => derive_fp8(q, kcap),
        (TYPE_BF16, GRID_PIERRE_BF16) if q.tie == TIE_AWAY => derive_bf16(q)?,
        _ => return None,
    };
    let r = r_bits(q);
    for row in rows.iter().filter(|r| !r.is_empty()) {
        if row.lo.abs() > CLIP || row.hi.abs() > CLIP {
            return None;
        }
        if row.sp == 0 && row.sn == 0 && (row.hi - row.lo) as i128 >= 1i128 << r {
            return None;
        }
    }
    Some(CodeTable {
        q: *q,
        rows,
        r_bits: r,
        kcap,
    })
}

impl CodeTable {
    /// Index bits: 8 (fp8), 16 (bf16 and the option (c) `mlp.h` table).
    pub fn code_bits(&self) -> usize {
        self.rows.len().trailing_zeros() as usize
    }

    /// The 20-byte canonical header (spec 9.3).
    pub fn header(&self) -> [u8; 20] {
        let mut h = [0u8; 20];
        h[0..6].copy_from_slice(b"FASRCT");
        h[6] = 0x01;
        h[7] = self.q.ty;
        h[8] = self.q.grid;
        h[9] = self.q.tie;
        h[10] = self.q.zero;
        h[11] = self.q.saturable;
        h[12..16].copy_from_slice(&self.q.f.to_le_bytes());
        h[16..20].copy_from_slice(&(self.rows.len() as u32).to_le_bytes());
        h
    }

    /// The 26-byte canonical row.
    pub fn row_bytes(&self, c: usize) -> [u8; 26] {
        let r = self.rows[c];
        let mut b = [0u8; 26];
        b[0..8].copy_from_slice(&r.val.to_le_bytes());
        b[8..16].copy_from_slice(&r.lo.to_le_bytes());
        b[16..24].copy_from_slice(&r.hi.to_le_bytes());
        b[24] = r.sp;
        b[25] = r.sn;
        b
    }

    /// `derive_key(code table, header || rows)`.
    pub fn digest(&self) -> [u8; 32] {
        // one contiguous update (blake3 streaming is split-invariant: `digest_batched_equals_streaming`)
        let mut buf = Vec::with_capacity(20 + 26 * self.rows.len());
        buf.extend_from_slice(&self.header());
        for c in 0..self.rows.len() {
            buf.extend_from_slice(&self.row_bytes(c));
        }
        let mut h = blake3::Hasher::new_derive_key(CTX_CODE_TABLE);
        h.update(&buf);
        *h.finalize().as_bytes()
    }

    /// The row-by-row streaming form of [`Self::digest`] (the reference of its test).
    #[cfg(test)]
    fn digest_streaming(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key(CTX_CODE_TABLE);
        h.update(&self.header());
        for c in 0..self.rows.len() {
            h.update(&self.row_bytes(c));
        }
        *h.finalize().as_bytes()
    }

    pub fn col_val(&self) -> Vec<B> {
        self.rows
            .iter()
            .map(|r| embed_i128(r.val as i128))
            .collect()
    }
    pub fn col_lo(&self) -> Vec<B> {
        self.rows.iter().map(|r| embed_i128(r.lo as i128)).collect()
    }
    pub fn col_hi(&self) -> Vec<B> {
        self.rows.iter().map(|r| embed_i128(r.hi as i128)).collect()
    }
    pub fn col_sp(&self) -> Vec<B> {
        self.rows.iter().map(|r| B::from(r.sp as u64)).collect()
    }
    pub fn col_sn(&self) -> Vec<B> {
        self.rows.iter().map(|r| B::from(r.sn as u64)).collect()
    }

    /// Every code whose accepted set holds `w` (a linear scan).
    pub fn codes_of(&self, w: i128) -> Vec<usize> {
        (0..self.rows.len())
            .filter(|&c| self.rows[c].holds(w))
            .collect()
    }
}

/// `global/code_tables` payload (spec 9.3): `u32 count`, then per key sorted by
/// `(type, f, saturable)`: `u8 type || u32 f || u8 saturable || digest`.
pub fn code_tables_payload(tables: &[&CodeTable]) -> Vec<u8> {
    let mut keys: Vec<(u8, u32, u8, [u8; 32])> = tables
        .iter()
        .map(|t| (t.q.ty, t.q.f, t.q.saturable, t.digest()))
        .collect();
    keys.sort();
    keys.dedup();
    let mut out = (keys.len() as u32).to_le_bytes().to_vec();
    for (ty, f, s, d) in keys {
        out.push(ty);
        out.extend_from_slice(&f.to_le_bytes());
        out.push(s);
        out.extend_from_slice(&d);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_verifier::fasr_next::{TIE_EVEN, ZERO_Z1};

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn digest_batched_equals_streaming() {
        let mut n = 0;
        for f in [9u32, 10, 12, 17, 23] {
            for sat in [0u8, 1] {
                for q in [fp8(f, sat), ocp(f, sat)] {
                    if let Some(t) = derive(&q) {
                        assert_eq!(t.digest(), t.digest_streaming());
                        n += 1;
                    }
                }
            }
            if let Some(t) = derive(&bf16(f)) {
                assert_eq!(t.digest(), t.digest_streaming());
                n += 1;
            }
        }
        assert!(n >= 8, "tables checked: {n}");
    }

    fn fp8(f: u32, saturable: u8) -> CastQuantizer {
        CastQuantizer {
            ty: TYPE_FP8,
            grid: GRID_PIERRE480,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f,
            saturable,
        }
    }

    fn bf16(f: u32) -> CastQuantizer {
        CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f,
            saturable: 0,
        }
    }

    /// Direct fp8 quantizer, written from 1.6.1 (nearest grid value, tie rule,
    /// saturation, Z1). `None`: no code (beyond `T` at a non-saturable site).
    fn quantize_fp8(q: &CastQuantizer, w: i128) -> Option<usize> {
        let km = kmax(q.grid);
        let m = w.unsigned_abs() as i128;
        let g = |k: u32| (mag(k) as i128) << (q.f - 9);
        // Largest k <= km with g(k) <= m (g is increasing).
        let (mut k, mut hi) = (0u32, km);
        while k < hi {
            let mid = (k + hi + 1) / 2;
            if g(mid) <= m { k = mid } else { hi = mid - 1 }
        }
        let r = if k == km {
            if m > g(km) && q.saturable == 0 {
                return None;
            }
            km
        } else {
            let (two, s) = (2 * m, g(k) + g(k + 1));
            if two < s {
                k
            } else if two > s {
                k + 1
            } else if q.tie == TIE_AWAY {
                k + 1
            } else if k % 2 == 0 {
                k
            } else {
                k + 1
            }
        };
        Some(if w < 0 { 0x80 | r as usize } else { r as usize })
    }

    /// Direct bf16 quantizer: FTZ below 2^-14 to +0, 8-bit significand, AWAY.
    fn quantize_bf16(f: u32, w: i128) -> usize {
        let m = w.unsigned_abs();
        if m == 0 || (f >= 14 && m < 1u128 << (f - 14)) {
            return 0;
        }
        let b = 128 - m.leading_zeros() as i32;
        let (mut qv, mut sh) = if b <= 8 {
            (m << (8 - b), b - 8)
        } else {
            let s = b - 8;
            ((m + (1u128 << (s - 1))) >> s, s)
        };
        if qv == 256 {
            qv = 128;
            sh += 1;
        }
        let e = (sh - f as i32 + 134) as usize;
        let code = (e << 7) | (qv as usize - 128);
        if w < 0 { code | 0x8000 } else { code }
    }

    /// Sorted live intervals for a fast lookup.
    fn intervals(t: &CodeTable) -> Vec<(i128, i128, usize)> {
        let mut v: Vec<(i128, i128, usize)> = t
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.is_empty())
            .map(|(c, r)| {
                let lo = if r.sn == 1 { i128::MIN } else { r.lo as i128 };
                let hi = if r.sp == 1 { i128::MAX } else { r.hi as i128 };
                (lo, hi, c)
            })
            .collect();
        v.sort();
        v
    }

    fn lookup(iv: &[(i128, i128, usize)], w: i128) -> Option<usize> {
        let i = iv.partition_point(|x| x.0 <= w);
        if i == 0 {
            return None;
        }
        let (lo, hi, c) = iv[i - 1];
        (lo <= w && w <= hi).then_some(c)
    }

    #[test]
    fn fp8_worked_rows_match_spec_9_6() {
        // f = 10, saturable = 0 (T-5).
        let t = derive(&fp8(10, 0)).unwrap();
        assert_eq!(hex(&t.header()), "4641535243540101010101000a00000000010000");
        let rows = [
            (0x00, "0000000000000000000000000000000000000000000000000000"),
            (0x80, "0000000000000000010000000000000000000000000000000000"),
            (0x01, "0200000000000000010000000000000002000000000000000000"),
            (0x07, "0e000000000000000d000000000000000e000000000000000000"),
            (0x08, "10000000000000000f0000000000000010000000000000000000"),
            (0x0F, "1e000000000000001d000000000000001e000000000000000000"),
            (0x10, "20000000000000001f0000000000000021000000000000000000"),
            (0x90, "e0ffffffffffffffdfffffffffffffffe1ffffffffffffff0000"),
            (0x77, "00c003000000000000a0030000000000ffdf0300000000000000"),
            (0x78, "000004000000000000e0030000000000ff3f0400000000000000"),
            (0x7E, "000007000000000000c0060000000000ff3f0700000000000000"),
            (0x7F, "0080070000000000004007000000000000800700000000000000"),
            (0xFF, "0080f8ffffffffff0080f8ffffffffff00c0f8ffffffffff0000"),
        ];
        for (c, want) in rows {
            assert_eq!(hex(&t.row_bytes(c)), want, "f=10 T-5 code {c:#04x}");
        }
        // f = 10, saturable = 1 (T-4): only the top rows change.
        let s = derive(&fp8(10, 1)).unwrap();
        assert_eq!(hex(&s.header()), "4641535243540101010101010a00000000010000");
        for (c, _) in rows.iter().filter(|(c, _)| *c != 0x7F && *c != 0xFF) {
            assert_eq!(s.row_bytes(*c), t.row_bytes(*c));
        }
        assert_eq!(
            hex(&s.row_bytes(0x7F)),
            "0080070000000000004007000000000000000000000000000100"
        );
        assert_eq!(
            hex(&s.row_bytes(0xFF)),
            "0080f8ffffffffff000000000000000000c0f8ffffffffff0001"
        );
        // f = 22, both variants.
        let s22 = derive(&fp8(22, 1)).unwrap();
        let t22 = derive(&fp8(22, 0)).unwrap();
        assert_eq!(
            hex(&s22.header()),
            "4641535243540101010101011600000000010000"
        );
        assert_eq!(
            hex(&t22.header()),
            "4641535243540101010101001600000000010000"
        );
        let common = [
            (0x00, "00000000000000000000000000000000ff0f0000000000000000"),
            (0x80, "000000000000000001f0ffffffffffffffffffffffffffff0000"),
            (0x0F, "00e001000000000000d0010000000000ffef0100000000000000"),
            (0x10, "000002000000000000f0010000000000ff1f0200000000000000"),
            (0x90, "0000feffffffffff01e0fdffffffffff0010feffffffffff0000"),
            (0x7E, "00000070000000000000006c00000000ffffff73000000000000"),
        ];
        for (c, want) in common {
            assert_eq!(hex(&s22.row_bytes(c)), want, "f=22 sat code {c:#04x}");
            assert_eq!(hex(&t22.row_bytes(c)), want, "f=22 T-5 code {c:#04x}");
        }
        assert_eq!(
            hex(&s22.row_bytes(0x7F)),
            "0000007800000000000000740000000000000000000000000100"
        );
        assert_eq!(
            hex(&s22.row_bytes(0xFF)),
            "00000088ffffffff00000000000000000000008cffffffff0001"
        );
        assert_eq!(
            hex(&t22.row_bytes(0x7F)),
            "0000007800000000000000740000000000000078000000000000"
        );
        assert_eq!(
            hex(&t22.row_bytes(0xFF)),
            "00000088ffffffff00000088ffffffff0000008cffffffff0000"
        );
        // T-5 facts of 9.6.
        assert_eq!(fp8_t(&fp8(22, 0)), 480i64 << 22);
        assert_eq!(t22.rows[0x7F].hi - t22.rows[0x7F].lo, 16 << 22);
        assert_eq!(
            t22.codes_of((480i128 << 22) + 1),
            Vec::<usize>::new(),
            "w = T + 1 has no code"
        );
        assert_eq!(t22.codes_of((464i128 << 22) - 1), vec![0x7E]);
    }

    #[test]
    fn fp8_base_columns_match_spec_9_6() {
        // (code, a, Lm, Hm) at base frac 10; f = 10 gives LO = Lm + tl,
        // HI = Hm - th.
        let base = [
            (0x01, 2, 1, 3),
            (0x07, 14, 13, 15),
            (0x08, 16, 15, 17),
            (0x0F, 30, 29, 31),
            (0x10, 32, 31, 34),
            (0x77, 245_760, 237_568, 253_952),
            (0x78, 262_144, 253_952, 278_528),
            (0x7E, 458_752, 442_368, 475_136),
        ];
        let t = derive(&fp8(10, 0)).unwrap();
        for (c, a, lm, hm) in base {
            let r = t.rows[c];
            assert_eq!((r.val, r.lo, r.hi), (a, lm, hm - 1), "code {c:#04x}");
        }
        assert_eq!(t.rows[0x7F].lo, 475_136);
        // Widest tight fiber 2^(f+5) - 1 at 0x7E.
        let t30 = derive(&fp8(30, 1)).unwrap();
        assert_eq!(t30.rows[0x7E].hi - t30.rows[0x7E].lo, (1 << 35) - 1);
    }

    #[test]
    fn bf16_worked_rows_match_spec_9_6() {
        let t = derive(&bf16(22)).unwrap();
        assert_eq!(hex(&t.header()), "4641535243540102030101001600000000000100");
        let rows = [
            (
                0x0000,
                "000000000000000001ffffffffffffffff000000000000000000",
            ),
            (
                0x8000,
                "0000000000000000010000000000000000000000000000000000",
            ),
            (
                0x387F,
                "0000000000000000010000000000000000000000000000000000",
            ),
            (
                0x3880,
                "0001000000000000000100000000000000010000000000000000",
            ),
            (
                0x3881,
                "0201000000000000010100000000000002010000000000000000",
            ),
            (
                0xB880,
                "00ffffffffffffff00ffffffffffffff00ffffffffffffff0000",
            ),
            (
                0x537F,
                "000000000000c03f000000000000a03fffffffffffffdf3f0000",
            ),
            (
                0x5380,
                "0000000000000040000000000000e03fffffffffffffff3f0000",
            ),
            (
                0x5381,
                "0000000000000000010000000000000000000000000000000000",
            ),
            (
                0xD380,
                "00000000000000c001000000000000c000000000000020c00000",
            ),
        ];
        for (c, want) in rows {
            assert_eq!(hex(&t.row_bytes(c)), want, "bf16 code {c:#06x}");
        }
    }

    #[test]
    fn fp8_tables_equal_the_direct_quantizer_by_brute_force() {
        for grid in [GRID_PIERRE480, GRID_OCP448] {
            for tie in [TIE_AWAY, TIE_EVEN] {
                for sat in [0u8, 1] {
                    for f in [10u32, 11] {
                        let q = CastQuantizer {
                            grid,
                            tie,
                            saturable: sat,
                            ..fp8(f, sat)
                        };
                        let t = derive(&q).unwrap();
                        let iv = intervals(&t);
                        let lim = 482i128 << f;
                        for w in -lim..=lim {
                            assert_eq!(lookup(&iv, w), quantize_fp8(&q, w), "{q:?} w={w}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fp8_and_bf16_endpoints_equal_the_direct_quantizer_at_many_fracs() {
        for f in [10u32, 13, 18, 22, 30, 40, 53] {
            for sat in [0u8, 1] {
                let q = fp8(f, sat);
                let t = derive(&q).unwrap();
                for (c, r) in t.rows.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
                    let (lo, hi) = (r.lo as i128, r.hi as i128);
                    if r.sn == 0 {
                        assert_eq!(quantize_fp8(&q, lo), Some(c), "{f} {c:#x} lo");
                        assert_ne!(quantize_fp8(&q, lo - 1), Some(c), "{f} {c:#x} lo-1");
                    }
                    if r.sp == 0 {
                        assert_eq!(quantize_fp8(&q, hi), Some(c), "{f} {c:#x} hi");
                        assert_ne!(quantize_fp8(&q, hi + 1), Some(c), "{f} {c:#x} hi+1");
                    }
                }
            }
        }
        for f in [10u32, 14, 21, 22, 30, 53] {
            let t = derive(&bf16(f)).unwrap();
            for (c, r) in t.rows.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
                let (lo, hi) = (r.lo as i128, r.hi as i128);
                assert_eq!(quantize_bf16(f, lo), c, "{f} {c:#x} lo");
                assert_eq!(quantize_bf16(f, hi), c, "{f} {c:#x} hi");
                if lo > -(CLIP as i128) {
                    assert_ne!(quantize_bf16(f, lo - 1), c, "{f} {c:#x} lo-1");
                }
                if hi < CLIP as i128 {
                    assert_ne!(quantize_bf16(f, hi + 1), c, "{f} {c:#x} hi+1");
                }
            }
        }
        let t = derive(&bf16(22)).unwrap();
        let iv = intervals(&t);
        for w in -5000i128..=5000 {
            assert_eq!(lookup(&iv, w), Some(quantize_bf16(22, w)), "bf16 w={w}");
        }
    }

    #[test]
    fn print_the_d2_code_table_digests_for_the_q9_kat() {
        for (name, q) in [
            ("fp8 f=10 sat=0", fp8(10, 0)),
            ("fp8 f=10 sat=1", fp8(10, 1)),
            ("fp8 f=22 sat=0", fp8(22, 0)),
            ("fp8 f=22 sat=1", fp8(22, 1)),
            ("bf16 f=22", bf16(22)),
        ] {
            println!("CT_DIGEST {name}: {}", hex(&derive(&q).unwrap().digest()));
        }
    }

    #[test]
    fn the_generator_refuses_bad_quantizers_and_digests_bind_the_header() {
        assert!(
            derive(&CastQuantizer {
                tie: TIE_EVEN,
                ..bf16(22)
            })
            .is_none()
        );
        assert!(derive(&fp8(9, 0)).is_none());
        assert!(derive(&fp8(54, 0)).is_none());
        let a = derive(&fp8(22, 0)).unwrap();
        let b = derive(&fp8(22, 1)).unwrap();
        assert_ne!(a.digest(), b.digest());
        let p = code_tables_payload(&[&b, &a, &a]);
        assert_eq!(p.len(), 4 + 2 * 38);
        assert_eq!(&p[0..4], &2u32.to_le_bytes());
        assert_eq!(p[4 + 5], 0, "sorted: saturable 0 first");
    }

    fn ocp(f: u32, saturable: u8) -> CastQuantizer {
        CastQuantizer { grid: GRID_OCP448, tie: TIE_EVEN, ..fp8(f, saturable) }
    }

    /// Spec v1.3 10.15, the OCP E4M3 column, at every `f` in `[10, 53]`.
    #[test]
    fn ocp448_t5_facts_and_nan_rows_v13() {
        for f in 10u32..=53 {
            let sc = 1i64 << (f - 10);
            let t = derive(&ocp(f, 0)).unwrap();
            let top = &t.rows[0x7E];
            assert_eq!(top.hi, 448i64 << f, "T = 448 << f at f={f}");
            assert_eq!(top.lo, 432 * 1024 * sc, "LO[+max] = 432 x 2^f (the tie goes to 448)");
            assert_eq!(t.rows[0xFE].lo, -(448i64 << f), "LO[-max] = -T");
            assert!(top.hi - top.lo < 1i64 << (f + 6), "T - LO[+max] < 2^(f+6)");
            for c in [0x7Fusize, 0xFF] {
                assert!(t.rows[c].is_empty(), "NaN code {c:#x} is an empty row at f={f}");
                assert_eq!((t.rows[c].lo, t.rows[c].hi), (1, 0));
            }
            let widest = t.rows.iter().filter(|r| !r.is_empty()).map(|r| r.hi - r.lo).max().unwrap();
            assert_eq!(widest, 1i64 << (f + 5), "widest live fiber 2^(f+5)");
            assert_eq!(t.rows.iter().filter(|r| !r.is_empty()).count(), 254, "254 live codes");
            let s = derive(&ocp(f, 1)).unwrap();
            assert_eq!((s.rows[0x7E].sp, s.rows[0xFE].sn), (1, 1), "saturable: top rows open");
            assert!(s.rows[0x7F].is_empty() && s.rows[0xFF].is_empty());
        }
        let t10 = derive(&ocp(10, 0)).unwrap();
        assert_eq!((t10.rows[0x00].lo, t10.rows[0x00].hi), (0, 1), "+0 owns the 2^-10 tie at f 10");
        assert_eq!((t10.rows[0x80].lo, t10.rows[0x80].hi), (-1, -1));
        let t21 = derive(&ocp(21, 0)).unwrap();
        assert_eq!((t21.rows[0x00].lo, t21.rows[0x00].hi), (0, 2048));
        assert_eq!((t21.rows[0x80].lo, t21.rows[0x80].hi), (-2048, -1));
    }

    /// The v1.3 OCP448 code-table digests (spec 9.3 digest) for the KAT file
    /// `wp/S2/ST/kats_cast_v13.txt`; a new spec version is a new file.
    #[test]
    fn print_the_v13_ocp448_code_table_digests() {
        for f in 10u32..=24 {
            for sat in [0u8, 1] {
                println!("CT13_DIGEST fp8 OCP448 EVEN f={f} sat={sat}: {}", hex(&derive(&ocp(f, sat)).unwrap().digest()));
            }
        }
    }

    /// Row `k` (`lo`, `hi`) of the OCP E4M3 table capped at code `kc`, written
    /// from the format with ties to even, not from `derive_fp8`.
    fn exp_row(f: u32, k: u32, kc: u32) -> (i64, i64) {
        let g = |k: u32| mag(k) << (f - 9);
        let hi_of = |k: u32| {
            let m = (g(k) + g(k + 1)) / 2;
            if k % 2 == 0 { m } else { m - 1 }
        };
        let hi = if k == kc { g(kc) } else { hi_of(k) };
        let lo = if k == 0 { 0 } else { hi_of(k - 1) + 1 };
        (lo, hi)
    }

    /// The unique live row (index) whose fiber holds `w`, or `None`.
    fn row_of(t: &CodeTable, w: i64) -> Option<usize> {
        let hit: Vec<usize> = (0..t.rows.len())
            .filter(|&c| !t.rows[c].is_empty() && t.rows[c].lo <= w && w <= t.rows[c].hi)
            .collect();
        assert!(hit.len() <= 1, "fibers overlap at {w}");
        hit.first().copied()
    }

    /// R2' T2: rows above the cap are empty, the top HI is `T_cap`, the
    /// negative LO is `-T_cap`, the live fibers tile, and the codes agree
    /// with the direct quantizer inside `[-T_cap, T_cap]`.
    #[test]
    fn capped_table_top_symmetry_tiling_and_codes() {
        for f in [10u32, 17, 22, 28, 35] {
            let q = ocp(f, 0);
            let full = derive(&q).unwrap();
            for kc in [1u32, 2, 3, 8, 40, 87, 110, 118, 125, 126] {
                let t = derive_capped(&q, Some(kc)).unwrap();
                let g = |k: u32| mag(k) << (f - 9);
                let tcap = fp8_t_cap(&q, kc);
                assert_eq!(tcap, g(kc), "T_cap f={f} kc={kc}");
                for k in 0..128u32 {
                    let (p, n) = (t.rows[k as usize], t.rows[128 + k as usize]);
                    if k > kc {
                        assert!(p.is_empty() && n.is_empty(), "above the cap: f={f} kc={kc} k={k}");
                        continue;
                    }
                    let (lo, hi) = exp_row(f, k, kc);
                    assert_eq!((p.val, p.lo, p.hi, p.sp, p.sn), (g(k), lo, hi, 0, 0), "+row f={f} kc={kc} k={k}");
                    if k == 0 {
                        assert_eq!((n.val, n.lo, n.hi), (0, -hi, -1), "-0 row f={f} kc={kc}");
                    } else {
                        assert_eq!((n.val, n.lo, n.hi, n.sp, n.sn), (-g(k), -hi, -lo, 0, 0), "-row f={f} kc={kc} k={k}");
                    }
                    if k < kc {
                        assert_eq!((p, n), (full.rows[k as usize], full.rows[128 + k as usize]), "below the cap is the full table");
                    }
                }
                assert_eq!(t.rows[kc as usize].hi, tcap);
                assert_eq!(t.rows[128 + kc as usize].lo, -tcap);
                let mut live: Vec<CodeRow> = t.rows.iter().copied().filter(|r| !r.is_empty()).collect();
                assert_eq!(live.len(), 2 * kc as usize + 2, "live rows f={f} kc={kc}");
                live.sort_by_key(|r| r.lo);
                assert_eq!(live[0].lo, -tcap, "bottom of the domain");
                assert_eq!(live.last().unwrap().hi, tcap, "top of the domain");
                for w in live.windows(2) {
                    assert_eq!(w[0].hi + 1, w[1].lo, "T-1 tiling f={f} kc={kc}");
                }
                let (lo_top, _) = exp_row(f, kc, kc);
                let mut pts = vec![0i64, 1, tcap, tcap - 1, lo_top, lo_top - 1];
                pts.extend((0..kc).map(|k| exp_row(f, k, kc).1));
                pts.extend((0..kc).map(|k| exp_row(f, k, kc).1 + 1));
                for &w in &pts {
                    for w in [w, -w] {
                        let c = row_of(&t, w).unwrap_or_else(|| panic!("no row at {w} f={f} kc={kc}"));
                        assert_eq!(Some(c), quantize_fp8(&q, w as i128), "code at {w} f={f} kc={kc}");
                    }
                }
                for w in [tcap + 1, -(tcap + 1)] {
                    assert_eq!(row_of(&t, w), None, "T_cap + 1 is in no fiber f={f} kc={kc}");
                }
                if kc == 126 {
                    assert_eq!(t.digest(), full.digest(), "the top cap is the full table");
                } else {
                    assert_ne!(t.digest(), full.digest(), "a lower cap moves the digest f={f} kc={kc}");
                }
            }
        }
    }

    #[test]
    fn capped_table_refusals_and_payload_keys() {
        let q = ocp(22, 0);
        assert!(derive_capped(&q, Some(0)).is_none(), "cap 0");
        assert!(derive_capped(&q, Some(127)).is_none(), "above the OCP top");
        assert!(derive_capped(&ocp(22, 1), Some(100)).is_none(), "saturable");
        assert!(derive_capped(&bf16(22), Some(100)).is_none(), "bf16");
        assert!(derive_capped(&fp8(22, 0), Some(127)).is_some(), "PIERRE480 top is 127");
        assert!(derive_capped(&fp8(22, 0), Some(128)).is_none());
        assert_eq!(derive_capped(&q, None).unwrap().digest(), derive(&q).unwrap().digest());
        // Two capped tables with equal (ty, f, sat) and different caps are two payload keys.
        let a = derive_capped(&q, Some(110)).unwrap();
        let b = derive_capped(&q, Some(118)).unwrap();
        let p = code_tables_payload(&[&a, &b, &a]);
        assert_eq!(&p[0..4], &2u32.to_le_bytes());
    }
}
