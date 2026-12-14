//! Exact cast (fp8, bf16) and form-H requant, CPU reference. Not wired in.
//!
//! Follows spec v1.2.1: 1.5.4-1.5.5 (LS, RG), 1.6 (cast), 1.7.1 (requant),
//! 1.8 (wide-exp), 2 (transcript) and 9 (interface table).

pub mod b1;
pub mod mlph;
pub mod bf16;
pub mod epilogue;
pub mod exp;
pub mod fs;
pub mod logup;
pub mod v14;
pub mod witness;

/// Goldilocks modulus.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// The `f` domain of a cast site (spec 9.1).
pub const F_MIN: u32 = 10;
pub const F_MAX: u32 = 53;

/// Fibers are intersected with `|w| <= CLIP` (T-3).
pub const CLIP: i128 = (1i128 << 62) - 1;

/// Range table bits and the wide-leg width (9.1).
pub const RT: u32 = 24;
pub const WB: u32 = 62;

/// Largest frac `quantize_ref` accepts (keeps every shift inside i128).
pub const MAX_FRAC: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Grid {
    /// Pierre's grid: no NaN, max (exp 15, mant 7) = 480.
    Pierre480,
    /// OCP E4M3 satfinite: 0x7F and 0xFF are NaN, max 448. Tests only.
    Ocp448,
}

impl Grid {
    pub fn id(self) -> u8 {
        match self {
            Grid::Pierre480 => 0x01,
            Grid::Ocp448 => 0x02,
        }
    }

    /// The grid's largest finite value `sat` of T-5.
    pub fn sat(self) -> i128 {
        match self {
            Grid::Pierre480 => 480,
            Grid::Ocp448 => 448,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieRule {
    Away,
    Even,
}

impl TieRule {
    pub fn id(self) -> u8 {
        match self {
            TieRule::Away => 0x01,
            TieRule::Even => 0x02,
        }
    }
}

pub const CAST_TYPE_FP8: u8 = 0x01;
pub const ZERO_RULE_Z1: u8 = 0x01;
pub const TABLE_VERSION: u8 = 0x01;

/// Statement fields that fix an fp8 code table (zero rule is always Z1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CastSpec {
    pub grid: Grid,
    pub tie: TieRule,
}

impl CastSpec {
    /// The v1 registry entry (cast version 3).
    pub const PIERRE: CastSpec = CastSpec { grid: Grid::Pierre480, tie: TieRule::Away };
    pub const OCP448: CastSpec = CastSpec { grid: Grid::Ocp448, tie: TieRule::Even };

    /// Largest positive finite code.
    pub fn max_code(self) -> u8 {
        match self.grid {
            Grid::Pierre480 => 0x7F,
            Grid::Ocp448 => 0x7E,
        }
    }

    pub fn is_nan(self, c: u8) -> bool {
        matches!(self.grid, Grid::Ocp448) && (c & 0x7F) == 0x7F
    }

    /// T = sat << f (T-5), with the grid's own maximum.
    pub fn t(self, f: u32) -> i128 {
        self.grid.sat() << f
    }
}

/// |value| of a code's magnitude bits in units of 2^-10 (exact for all codes).
pub fn mag10(c: u8) -> i64 {
    let e = ((c >> 3) & 0xF) as u32;
    let m = (c & 7) as i64;
    if e == 0 { 2 * m } else { (8 + m) << e }
}

/// Signed value of code c in units of 2^-10 (the `a` column).
pub fn val10(c: u8) -> i64 {
    if c & 0x80 != 0 { -mag10(c) } else { mag10(c) }
}

/// Which of two adjacent positive codes a < a + 1 takes their midpoint.
fn tie_winner(tie: TieRule, a: u8) -> u8 {
    match tie {
        TieRule::Away => a + 1,
        TieRule::Even => if a & 1 == 0 { a } else { a + 1 },
    }
}

/// One end at base frac 10: `LO = 2^(f-10) m + t` or `HI = 2^(f-10) m - t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct End {
    pub m: i64,
    pub t: u8,
}

/// One row of the f-independent closed form `(a, Lm, tl, Hm, th)` (1.6.2).
/// `None` is the unbounded side of a saturation code (T-4 or T-5 at frac f).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseRow {
    pub code: u8,
    pub empty: bool,
    pub a: i64,
    pub lo: Option<End>,
    pub hi: Option<End>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseTable {
    pub spec: CastSpec,
    pub rows: Vec<BaseRow>,
}

impl BaseTable {
    /// Built from the grid values and the tie rule only, not from a quantizer.
    pub fn build(spec: CastSpec) -> BaseTable {
        let maxc = spec.max_code();
        let mid = |a: u8| -> i64 {
            let s = mag10(a) + mag10(a + 1);
            assert!(s % 2 == 0, "fp8 midpoints are multiples of 2^-10");
            s / 2
        };
        // Positive ladder: lower and upper end of codes 0x00 ..= maxc.
        let mut pos: Vec<(End, Option<End>)> = Vec::with_capacity(128);
        for c in 0u8..=maxc {
            let lo = if c == 0 {
                End { m: 0, t: 0 }
            } else {
                End { m: mid(c - 1), t: (tie_winner(spec.tie, c - 1) != c) as u8 }
            };
            let hi = (c < maxc).then(|| End { m: mid(c), t: (tie_winner(spec.tie, c) != c) as u8 });
            pos.push((lo, hi));
        }
        let mut rows = Vec::with_capacity(256);
        for code in 0u16..256 {
            let code = code as u8;
            let pc = code & 0x7F;
            if pc > maxc || spec.is_nan(code) {
                let e = Some(End { m: 0, t: 0 });
                rows.push(BaseRow { code, empty: true, a: 0, lo: Some(End { m: 0, t: 1 }), hi: e });
                continue;
            }
            let (plo, phi) = pos[pc as usize];
            let neg = |e: End| End { m: -e.m, t: e.t };
            let (lo, hi) = if code & 0x80 == 0 {
                (Some(plo), phi)
            } else if pc == 0 {
                // Z1: w = 0 is +0, so -0 ends at -1.
                (phi.map(neg), Some(End { m: 0, t: 1 }))
            } else {
                (phi.map(neg), Some(neg(plo)))
            };
            rows.push(BaseRow { code, empty: false, a: val10(code), lo, hi });
        }
        BaseTable { spec, rows }
    }
}

/// Why a parameter set or a table is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    FracOutOfDomain,
    /// bf16 sites are never saturable (1.6.5).
    Bf16Saturable,
}

/// One 26-byte row of the table at frac f (9.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableRow {
    pub val: i64,
    pub lo: i64,
    pub hi: i64,
    pub sp: u8,
    pub sn: u8,
}

impl TableRow {
    pub const EMPTY: TableRow = TableRow { val: 0, lo: 1, hi: 0, sp: 0, sn: 0 };

    pub fn is_empty(&self) -> bool {
        self.sp == 0 && self.sn == 0 && self.lo > self.hi
    }

    /// Does integer w satisfy the leg form of this row (1.6.3), at width wb?
    pub fn holds(&self, w: i128, wb: u32) -> bool {
        let (lo, hi) = (self.lo as i128, self.hi as i128);
        match (self.sp, self.sn) {
            (1, 0) => w >= lo && w - lo < 1i128 << wb,
            (0, 1) => w <= hi && hi - w < 1i128 << wb,
            _ => lo <= w && w <= hi,
        }
    }

    pub fn bytes(&self) -> [u8; 26] {
        let mut b = [0u8; 26];
        b[0..8].copy_from_slice(&self.val.to_le_bytes());
        b[8..16].copy_from_slice(&self.lo.to_le_bytes());
        b[16..24].copy_from_slice(&self.hi.to_le_bytes());
        b[24] = self.sp;
        b[25] = self.sn;
        b
    }
}

/// What every code table gives the witness builder, LS and the digest.
pub trait CodeTable {
    fn cast_type(&self) -> u8;
    fn grid_id(&self) -> u8;
    fn tie_id(&self) -> u8;
    fn frac(&self) -> u32;
    fn is_saturable(&self) -> bool;
    fn table_rows(&self) -> &[TableRow];
    /// Tight leg width R (9.1), never derived from the rows.
    fn leg_r(&self) -> u32;

    /// The 20-byte header of 9.3.
    fn header(&self) -> [u8; 20] {
        let mut h = [0u8; 20];
        h[0..6].copy_from_slice(b"FASRCT");
        h[6] = TABLE_VERSION;
        h[7] = self.cast_type();
        h[8] = self.grid_id();
        h[9] = self.tie_id();
        h[10] = ZERO_RULE_Z1;
        h[11] = self.is_saturable() as u8;
        h[12..16].copy_from_slice(&self.frac().to_le_bytes());
        let n = self.table_rows().len() as u32;
        h[16..20].copy_from_slice(&n.to_le_bytes());
        h
    }

    /// Header then every row: the input of the table digest (9.3).
    fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = self.header().to_vec();
        for r in self.table_rows() {
            out.extend_from_slice(&r.bytes());
        }
        out
    }

    /// Number of limb trees of one instance: the `cast/batch` count (9.5).
    fn limb_trees(&self) -> u32 {
        let k = |b: u32| limbs(b).0;
        let wide = if self.is_saturable() { k(WB) } else { 0 };
        2 * k(self.leg_r()) + wide
    }
}

/// The code table of `(fp8, f, saturable)` under one spec (1.6.2, 9.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FracTable {
    pub spec: CastSpec,
    pub f: u32,
    pub saturable: bool,
    pub rows: Vec<TableRow>,
}

/// fp8 tight leg width R (9.1); never derived from a table.
pub fn fp8_r(f: u32) -> u32 {
    f + 6
}

/// T of PIERRE480 at frac f (T-5).
pub fn fp8_t(f: u32) -> i128 {
    CastSpec::PIERRE.t(f)
}

impl FracTable {
    pub fn build(spec: CastSpec, f: u32, saturable: bool) -> Result<FracTable, Refuse> {
        if !(F_MIN..=F_MAX).contains(&f) {
            return Err(Refuse::FracOutOfDomain);
        }
        let base = BaseTable::build(spec);
        let sc = 1i128 << (f - F_MIN);
        let t = spec.t(f);
        let mut rows = Vec::with_capacity(256);
        for r in &base.rows {
            if r.empty {
                rows.push(TableRow::EMPTY);
                continue;
            }
            let lo = r.lo.map(|e| sc * e.m as i128 + e.t as i128);
            let hi = r.hi.map(|e| sc * e.m as i128 - e.t as i128);
            let (lo, hi, sp, sn) = match (lo, hi, saturable) {
                (Some(l), Some(h), _) => (l, h, 0, 0),
                (Some(l), None, true) => (l, 0, 1, 0),
                (None, Some(h), true) => (0, h, 0, 1),
                (Some(l), None, false) => (l, t, 0, 0),
                (None, Some(h), false) => (-t, h, 0, 0),
                (None, None, _) => unreachable!("every finite code has one finite end"),
            };
            let row = if sp == 0 && sn == 0 {
                let (l, h) = (lo.max(-CLIP), hi.min(CLIP));
                if l > h { None } else { Some((l, h)) }
            } else if (sp == 1 && lo > CLIP) || (sn == 1 && hi < -CLIP) {
                None
            } else {
                Some((lo, hi))
            };
            rows.push(match row {
                None => TableRow::EMPTY,
                Some((l, h)) => TableRow {
                    val: (sc * r.a as i128) as i64,
                    lo: l as i64,
                    hi: h as i64,
                    sp,
                    sn,
                },
            });
        }
        let tab = FracTable { spec, f, saturable, rows };
        // T-5: the generator asserts HI - LO < 2^R on every tight row.
        for (c, r) in tab.rows.iter().enumerate() {
            if r.sp == 0 && r.sn == 0 && !r.is_empty() {
                let w = r.hi as i128 - r.lo as i128;
                assert!(w < 1i128 << fp8_r(f), "row {c:#x} at f={f}: width {w} >= 2^R");
            }
        }
        Ok(tab)
    }

    pub fn row(&self, c: u8) -> &TableRow {
        &self.rows[c as usize]
    }
}

impl CodeTable for FracTable {
    fn cast_type(&self) -> u8 {
        CAST_TYPE_FP8
    }
    fn grid_id(&self) -> u8 {
        self.spec.grid.id()
    }
    fn tie_id(&self) -> u8 {
        self.spec.tie.id()
    }
    fn frac(&self) -> u32 {
        self.f
    }
    fn is_saturable(&self) -> bool {
        self.saturable
    }
    fn table_rows(&self) -> &[TableRow] {
        &self.rows
    }
    fn leg_r(&self) -> u32 {
        fp8_r(self.f)
    }
}

/// `(k, committed, top)` of a leg of width b: k limbs, k - 1 committed.
pub fn limbs(b: u32) -> (u32, u32, u32) {
    let k = b.div_ceil(RT);
    (k, k - 1, b - RT * (k - 1))
}

/// Little-endian limbs of v < 2^b: k - 1 of width RT, then the top limb.
pub fn limb_split(v: u64, b: u32) -> Vec<u64> {
    assert!(b >= 64 || v < 1u64 << b, "leg value above its width");
    let (k, _, _) = limbs(b);
    (0..k)
        .map(|i| {
            let s = v >> (RT * i);
            if i + 1 == k { s } else { s & ((1 << RT) - 1) }
        })
        .collect()
}

/// Limb `i` of `limb_split(v, b)`, without the vector.
pub fn limb_at(v: u64, b: u32, i: u32) -> u64 {
    let s = v >> (RT * i);
    if i + 1 == limbs(b).0 { s } else { s & ((1 << RT) - 1) }
}

/// Direct nearest rounding of w * 2^-f with Z1, written apart from the table.
pub fn quantize_ref(spec: CastSpec, w: i128, f: u32) -> u8 {
    assert!(f <= MAX_FRAC, "frac {f} above MAX_FRAC");
    assert!(w.unsigned_abs() < 1u128 << 100, "w outside the reference domain");
    if w == 0 {
        return 0x00;
    }
    let sign = if w < 0 { 0x80 } else { 0x00 };
    let maxc = spec.max_code();
    // Compare |w| * 2^10 with mag10(c) * 2^f, both exact in u128 here.
    let a = w.unsigned_abs() << 10;
    let v = |c: u8| (mag10(c) as u128) << f;
    if a >= v(maxc) {
        return maxc | sign;
    }
    let (mut lo, mut hi) = (0u8, maxc);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if v(mid) <= a { lo = mid } else { hi = mid }
    }
    let (dlo, dhi) = (a - v(lo), v(hi) - a);
    let c = if dlo < dhi {
        lo
    } else if dhi < dlo {
        hi
    } else {
        tie_winner(spec.tie, lo)
    };
    c | sign
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    G1,
    G2,
    G3,
}

/// Ground truth on the integer w: the leg form of 1.6.3 without the field.
pub fn check_int(t: &FracTable, c: u8, w: i128) -> bool {
    t.row(c).holds(w, WB)
}

/// Leg widths the argument checks; tests build mutants from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegWidths {
    pub r: u32,
    pub wb: u32,
}

impl LegWidths {
    pub fn v1(f: u32) -> LegWidths {
        LegWidths { r: fp8_r(f), wb: WB }
    }
}

/// The three legs of 1.6.3 as field elements, for code c and field w.
pub fn legs(t: &FracTable, c: u8, w: u64) -> (u64, u64, u64) {
    row_legs(t.row(c), w)
}

/// The legs of one row: `(1-SP-SN)(w-L)`, `(1-SP-SN)(H-w)`, `SP(w-L)+SN(H-w)`.
pub fn row_legs(r: &TableRow, w: u64) -> (u64, u64, u64) {
    assert!(w < P, "non-canonical field element");
    let (l, h) = (to_field(r.lo as i128), to_field(r.hi as i128));
    let tight = 1 - r.sp as u64 - r.sn as u64;
    let g1 = mul_mod(tight, sub_mod(w, l));
    let g2 = mul_mod(tight, sub_mod(h, w));
    let g3 = add_mod(mul_mod(r.sp as u64, sub_mod(w, l)), mul_mod(r.sn as u64, sub_mod(h, w)));
    (g1, g2, g3)
}

/// What the argument checks: each leg below its width (g3 only if saturable).
pub fn check_field(t: &FracTable, c: u8, w: u64, lw: LegWidths) -> Result<(), Reject> {
    let fits = |x: u64, b: u32| b >= 64 || x < (1u64 << b);
    let (g1, g2, g3) = legs(t, c, w);
    if !fits(g1, lw.r) {
        Err(Reject::G1)
    } else if !fits(g2, lw.r) {
        Err(Reject::G2)
    } else if t.saturable && !fits(g3, lw.wb) {
        Err(Reject::G3)
    } else {
        Ok(())
    }
}

/// Frame header of 9.1: `u8 kind ++ u8 len(tag) ++ tag ++ u64 len(payload)`.
pub fn frame_header(kind: u8, tag: &str, len: u64) -> Vec<u8> {
    let mut out = vec![kind, tag.len() as u8];
    out.extend_from_slice(tag.as_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out
}

pub const FRAME_ABSORB: u8 = 0xA5;
pub const FRAME_SQUEEZE: u8 = 0x5A;
pub const WMODE_VIRTUAL: u8 = 0x01;
pub const WMODE_COMMITTED: u8 = 0x02;

/// The 14-byte `cast/params` payload (1.6.4 C0, 9.4).
pub fn cast_params_payload(kind: u8, instance: u16, ty: u8, f: u32, wide_frac: u32, saturable: bool, wmode: u8) -> Vec<u8> {
    let mut out = vec![kind];
    out.extend_from_slice(&instance.to_le_bytes());
    out.push(ty);
    out.extend_from_slice(&f.to_le_bytes());
    out.extend_from_slice(&wide_frac.to_le_bytes());
    out.push(saturable as u8);
    out.push(wmode);
    out
}

pub const REQ_ORDER_AVN_SOME: u8 = 0x01;
pub const REQ_ORDER_AVN_NONE: u8 = 0x02;
pub const REQ_FORM_H: u8 = 0x02;

/// The 24-byte `req/params` payload (9.4). Both sides derive every field.
pub fn req_params_payload(
    head: u16,
    out_frac: u32,
    num_frac: u32,
    n: u32,
    order: u8,
    rp: ReqParams,
) -> Result<Vec<u8>, ReqReject> {
    let order_ok = order == REQ_ORDER_AVN_SOME || order == REQ_ORDER_AVN_NONE;
    if !order_ok || !rp.no_wrap_ok() {
        return Err(ReqReject::Params);
    }
    let mut out = head.to_le_bytes().to_vec();
    for x in [out_frac, num_frac, rp.dmb, rp.qb, n] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.push(order);
    out.push(REQ_FORM_H);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Half-open requant, form H (1.7.1).

/// `dmb`, `qb` of the requant legs (9.1: 32, 31).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqParams {
    pub dmb: u32,
    pub qb: u32,
}

impl ReqParams {
    pub const V1: ReqParams = ReqParams { dmb: 32, qb: 31 };

    /// 9.1: `24 < qb`, `24 < dmb <= 32`, and the no-wrap check
    /// `(2^qb - 1) 2^dmb + 2^(dmb-1) <= (p-1)/2`.
    pub fn no_wrap_ok(self) -> bool {
        if self.qb <= RT || self.dmb <= RT || self.dmb > 32 || self.qb > 62 {
            return false;
        }
        let y = ((1u128 << self.qb) - 1) * (1u128 << self.dmb) + (1u128 << (self.dmb - 1));
        y <= (P as u128 - 1) / 2
    }
}

/// round(z / d), half toward zero on magnitudes; written apart from form H.
pub fn requant_ref(z: i128, d: i128) -> i128 {
    assert!(d >= 1);
    let (m, r) = (z.unsigned_abs() / d as u128, z.unsigned_abs() % d as u128);
    let m = (m + (2 * r > d as u128) as u128) as i128;
    if z < 0 { -m } else { m }
}

/// The committed columns of one element: sigma, m_lo, m_hi, A'_lo, B'_lo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqWitness {
    pub sigma: u64,
    pub m_lo: u64,
    pub m_hi: u64,
    pub a_lo: u64,
    pub b_lo: u64,
}

/// `floor((d-1)/2)`, `floor(d/2)`: public per row.
fn halves(d: u64) -> (u64, u64) {
    ((d - 1) / 2, d / 2)
}

/// Field values of `A'` and `B'` for a sign, a magnitude and a field z.
pub fn req_legs(z: u64, d: u64, sigma: u64, m: u64) -> (u64, u64) {
    let (h1, h2) = halves(d);
    let sz = mul_mod(sub_mod(1, mul_mod(2, sigma)), z);
    let md = mul_mod(m % P, d % P);
    let a = add_mod(sub_mod(sz, md), h1);
    let b = sub_mod(add_mod(h2, md), sz);
    (a, b)
}

/// Honest witness for integer z: `sigma = [z < 0]`, `m = abs(q)` (1.7.1).
pub fn requant_witness(z: i128, d: u64, rp: ReqParams) -> Option<ReqWitness> {
    let q = requant_ref(z, d as i128);
    let m = q.unsigned_abs();
    if m >= 1u128 << rp.qb {
        return None;
    }
    let sigma = (z < 0) as u64;
    let (a, b) = req_legs(to_field(z), d, sigma, m as u64);
    let lo = |x: u64| x & ((1 << RT) - 1);
    Some(ReqWitness { sigma, m_lo: lo(m as u64), m_hi: (m >> RT) as u64, a_lo: lo(a), b_lo: lo(b) })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqReject {
    Params,
    Denominator,
    Sigma,
    MLo,
    MHi,
    ALo,
    AHi,
    BLo,
    BHi,
}

/// The field checks of form H; on success returns q as its centred value.
pub fn check_requant(z: u64, d: u64, w: &ReqWitness, rp: ReqParams) -> Result<i128, ReqReject> {
    if !rp.no_wrap_ok() {
        return Err(ReqReject::Params);
    }
    if d == 0 || d as u128 > 1u128 << rp.dmb {
        return Err(ReqReject::Denominator);
    }
    assert!(z < P && w.sigma < P && w.m_lo < P && w.m_hi < P && w.a_lo < P && w.b_lo < P);
    let fits = |x: u64, b: u32| x < (1u64 << b);
    if mul_mod(w.sigma, sub_mod(w.sigma, 1)) != 0 {
        return Err(ReqReject::Sigma);
    }
    if !fits(w.m_lo, RT) {
        return Err(ReqReject::MLo);
    }
    if !fits(w.m_hi, rp.qb - RT) {
        return Err(ReqReject::MHi);
    }
    let m = add_mod(w.m_lo, mul_mod(1 << RT, w.m_hi));
    let (a, b) = req_legs(z, d, w.sigma, m);
    let inv = inv_mod(1 << RT);
    let a_hi = mul_mod(sub_mod(a, w.a_lo), inv);
    let b_hi = mul_mod(sub_mod(b, w.b_lo), inv);
    if !fits(w.a_lo, RT) {
        return Err(ReqReject::ALo);
    }
    if !fits(a_hi, rp.dmb - RT) {
        return Err(ReqReject::AHi);
    }
    if !fits(w.b_lo, RT) {
        return Err(ReqReject::BLo);
    }
    if !fits(b_hi, rp.dmb - RT) {
        return Err(ReqReject::BHi);
    }
    let q = mul_mod(sub_mod(1, mul_mod(2, w.sigma)), m);
    Ok(centered(q))
}

// ---------------------------------------------------------------------------
// Goldilocks helpers (no arkworks, so the reference is self-contained).

/// Integer to its Goldilocks residue (the centred map of 9.1).
pub fn to_field(x: i128) -> u64 {
    x.rem_euclid(P as i128) as u64
}

/// Centred representative of a canonical field element.
pub fn centered(w: u64) -> i128 {
    assert!(w < P, "non-canonical field element");
    if w <= (P - 1) / 2 { w as i128 } else { w as i128 - P as i128 }
}

pub fn add_mod(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

pub fn sub_mod(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}

pub fn mul_mod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

pub fn inv_mod(a: u64) -> u64 {
    assert!(a % P != 0);
    let (mut base, mut e, mut acc) = (a % P, P - 2, 1u64);
    while e > 0 {
        if e & 1 == 1 {
            acc = mul_mod(acc, base);
        }
        base = mul_mod(base, base);
        e >>= 1;
    }
    acc
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_b2;
#[cfg(test)]
mod tests_b2b;
#[cfg(test)]
mod tests_b1;
#[cfg(test)]
mod tests_mlph;
#[cfg(test)]
mod tests_v4stage;
#[cfg(test)]
mod tests_v14;
#[cfg(test)]
// GF(p^2) reference KATs against the port: a k = 2 suite only.
#[cfg(not(feature = "field_k3"))]
mod tests_exp;
