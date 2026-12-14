//! bf16 code table at frac f (1.6.2 bf16 rule, T-3, 9.3) and a direct
//! quantizer written apart from the table.

use super::{CodeTable, Refuse, TableRow, TieRule, CLIP, F_MAX, F_MIN};

pub const CAST_TYPE_BF16: u8 = 0x02;
pub const GRID_PIERRE_BF16: u8 = 0x03;
/// Tight leg width of every bf16 site (9.1).
pub const BF16_R: u32 = 55;
/// Flush to +0 below 2^FTZ_EXP.
pub const FTZ_EXP: i32 = -14;
pub const BF16_ROWS: usize = 1 << 16;
/// First and last positive live code: 2^-14 and the largest finite value.
pub const FIRST_NORMAL: u16 = 0x3880;
pub const LAST_FINITE: u16 = 0x7F7F;

/// `n * 2^k`, exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dy {
    n: u128,
    k: i32,
}

/// Value of a positive code with exponent field 1..=254.
fn pos_value(c: u16) -> Dy {
    let e = ((c >> 7) & 0xFF) as i32;
    assert!((1..=254).contains(&e), "code {c:#06x} is not a finite normal");
    Dy { n: 128 + (c & 0x7F) as u128, k: e - 134 }
}

fn mid(a: Dy, b: Dy) -> Dy {
    let k = a.k.min(b.k);
    Dy { n: (a.n << (a.k - k)) + (b.n << (b.k - k)), k: k - 1 }
}

/// `(floor, is_integer)` of `x * 2^f`, capped at 2^64 (above every clip).
fn at_frac(x: Dy, f: u32) -> (i128, bool) {
    let s = x.k + f as i32;
    if s >= 0 {
        let bits = 128 - x.n.leading_zeros() as i32;
        if bits + s > 64 {
            return (1i128 << 64, true);
        }
        ((x.n << s) as i128, true)
    } else {
        let sh = (-s) as u32;
        let int = sh < 128 && x.n & ((1u128 << sh) - 1) == 0;
        let fl = if sh >= 128 { 0 } else { (x.n >> sh) as i128 };
        (fl, int)
    }
}

/// The table of `(bf16, f, saturable = false)`; 65,536 rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bf16Table {
    pub f: u32,
    pub rows: Vec<TableRow>,
}

impl Bf16Table {
    pub fn build(f: u32, saturable: bool) -> Result<Bf16Table, Refuse> {
        if !(F_MIN..=F_MAX).contains(&f) {
            return Err(Refuse::FracOutOfDomain);
        }
        if saturable {
            return Err(Refuse::Bf16Saturable);
        }
        let mut rows = vec![TableRow::EMPTY; BF16_ROWS];
        // +0 takes |w| <= M, M = ceil(2^(f-14)) - 1; the flush drops the sign.
        let m = if f as i32 >= -FTZ_EXP { (1i128 << (f as i32 + FTZ_EXP)) - 1 } else { 0 };
        rows[0] = TableRow { val: 0, lo: -m as i64, hi: m as i64, sp: 0, sn: 0 };
        for c in FIRST_NORMAL..=LAST_FINITE {
            let v = pos_value(c);
            // Lower boundary owned (AWAY sends the tie up); FTZ edge inclusive.
            let b_lo = if c == FIRST_NORMAL { Dy { n: 1, k: FTZ_EXP } } else { mid(pos_value(c - 1), v) };
            let (fl, int) = at_frac(b_lo, f);
            let lo = if int { fl } else { fl + 1 };
            if lo > CLIP {
                continue;
            }
            // Upper boundary not owned.
            let hi = if c == LAST_FINITE {
                CLIP
            } else {
                let (fl, int) = at_frac(mid(v, pos_value(c + 1)), f);
                (if int { fl - 1 } else { fl }).min(CLIP)
            };
            if lo > hi {
                continue;
            }
            let (val, int) = at_frac(v, f);
            assert!(int, "live row {c:#06x} at f={f} has a non-integer VAL");
            // VAL is never clipped; it reaches 2^62 at most.
            assert!(val <= 1i128 << 62, "row {c:#06x} at f={f}: VAL above 2^62");
            assert!(hi - lo < 1i128 << BF16_R, "row {c:#06x} at f={f}: width >= 2^R");
            let row = TableRow { val: val as i64, lo: lo as i64, hi: hi as i64, sp: 0, sn: 0 };
            rows[c as usize] = row;
            rows[(c | 0x8000) as usize] =
                TableRow { val: -row.val, lo: -row.hi, hi: -row.lo, sp: 0, sn: 0 };
        }
        Ok(Bf16Table { f, rows })
    }

    pub fn row(&self, c: u16) -> &TableRow {
        &self.rows[c as usize]
    }
}

impl CodeTable for Bf16Table {
    fn cast_type(&self) -> u8 {
        CAST_TYPE_BF16
    }
    fn grid_id(&self) -> u8 {
        GRID_PIERRE_BF16
    }
    fn tie_id(&self) -> u8 {
        TieRule::Away.id()
    }
    fn frac(&self) -> u32 {
        self.f
    }
    fn is_saturable(&self) -> bool {
        false
    }
    fn table_rows(&self) -> &[TableRow] {
        &self.rows
    }
    fn leg_r(&self) -> u32 {
        BF16_R
    }
}

/// `value(c) * 2^(f + 24)` as an integer, or None when above 2^100.
fn scaled(c: u16, f: u32) -> Option<u128> {
    let v = pos_value(c);
    let s = v.k + f as i32 + 24;
    assert!(s >= 0);
    if s > 92 { None } else { Some(v.n << s) }
}

/// Direct nearest rounding of `w * 2^-f` to bf16: flush first, AWAY ties.
/// A search over code values; it does not use midpoints or the table.
pub fn quantize_bf16_ref(w: i128, f: u32) -> u16 {
    assert!((F_MIN..=F_MAX).contains(&f));
    assert!(w.unsigned_abs() < 1u128 << 63, "w outside the reference domain");
    let a = w.unsigned_abs();
    // |w| 2^-f < 2^-14 flushes to +0, whatever the sign.
    if (a << 14) < (1u128 << f) {
        return 0x0000;
    }
    let sign = if w < 0 { 0x8000 } else { 0 };
    let a = a << 24;
    let (mut lo, mut hi) = (FIRST_NORMAL, LAST_FINITE + 1);
    while hi - lo > 1 {
        let m = lo + (hi - lo) / 2;
        match scaled(m, f) {
            Some(v) if v <= a => lo = m,
            _ => hi = m,
        }
    }
    let c = match (hi <= LAST_FINITE).then(|| scaled(hi, f)).flatten() {
        None => lo,
        Some(vh) => {
            let (dlo, dhi) = (a - scaled(lo, f).unwrap(), vh - a);
            if dhi <= dlo { hi } else { lo }
        }
    };
    c | sign
}
