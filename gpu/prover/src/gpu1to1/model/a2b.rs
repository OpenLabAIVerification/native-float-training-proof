//! A2B: ungated host parts.
//!
//! - `CastDesc` and `cast_desc`: the `#[repr(C)]` layout descriptor.
//! - `A2bEntry`, `code_table`, `codes_of`: the code table.
//! - `witness_model`: the per-element witness in `i128`, written
//!   fresh: it shares no code with the pin `build_witness`.
//!
//! The descriptor and table builders are host code the twin also calls, so
//! they hold no panic. They live here because `a2b.rs` is cfg `cuda_kernels`
//! and the laptop test must reach them.

use crate::committed_cast_lean::{layout, pair_of, slots, Alphabet, LeanParams};
use crate::dyadic::Dyadic;
use crate::gpu1to1::core::B;
use rayon::prelude::*;

/// The Goldilocks prime.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
/// The padded slot count of this module.
pub const A2B_SLOTS: usize = 16;
/// Most limbs in one group (U, V or w) of the class.
pub const MAX_LIMBS: usize = 4;

/// `i128` as two's complement `[lo, hi]`, the device `__int128` bytes.
pub fn i128_words(v: i128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

pub fn words_i128(w: [u64; 2]) -> i128 {
    ((w[1] as i128) << 64) | (w[0] as i128 & 0xFFFF_FFFF_FFFF_FFFF)
}

/// The layout descriptor. Same struct as `cuda/1to1/a2b_desc.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CastDesc {
    /// Canonical `pow2::<B>(frac_bits)`.
    pub pow2f: u64,
    /// fp8 saturation threshold `t` (0 on bf16).
    pub t: [u64; 2],
    /// fp8 shared half-ulp `HB` (0 on bf16).
    pub hb: [u64; 2],
    /// `2^(w_bits - 1)`.
    pub woff: [u64; 2],
    pub n_cols: u32,
    pub u_base: u32,
    pub v_base: u32,
    pub w_base: u32,
    pub nu: u32,
    pub nv: u32,
    pub nw: u32,
    pub w_bits: u32,
    /// 1: `q`-scaled regime, 0: per-row half-ulp.
    pub scaled: u32,
    /// 1: fp8 alphabet (saturation live), 0: bf16.
    pub fp8: u32,
    pub u_w: [u32; MAX_LIMBS],
    pub v_w: [u32; MAX_LIMBS],
    pub w_w: [u32; MAX_LIMBS],
}

/// Byte size and field offsets of `CastDesc`, checked against the C side.
pub const CAST_DESC_BYTES: usize = 144;

/// `[size, t, woff, n_cols, nu, scaled, u_w, w_w, entry size, entry ok]`,
/// the same list `zkml_1to1_a2b_desc_layout` returns and `a2b_desc.cuh` pins.
pub const DESC_LAYOUT: [u64; 10] = [144, 8, 40, 56, 72, 88, 96, 128, 48, 32];

pub fn rust_desc_layout() -> [u64; 10] {
    use std::mem::{offset_of, size_of};
    [
        size_of::<CastDesc>(),
        offset_of!(CastDesc, t),
        offset_of!(CastDesc, woff),
        offset_of!(CastDesc, n_cols),
        offset_of!(CastDesc, nu),
        offset_of!(CastDesc, scaled),
        offset_of!(CastDesc, u_w),
        offset_of!(CastDesc, w_w),
        size_of::<A2bEntry>(),
        offset_of!(A2bEntry, ok),
    ]
    .map(|x| x as u64)
}

fn widths4(ws: &[u32]) -> Result<[u32; MAX_LIMBS], &'static str> {
    if ws.is_empty() || ws.len() > MAX_LIMBS {
        return Err("a2b: limb count outside 1..=4");
    }
    let mut out = [0u32; MAX_LIMBS];
    out[..ws.len()].copy_from_slice(ws);
    Ok(out)
}

/// The descriptor of `p`, or the reason this twin does not take it.
pub fn cast_desc(p: &LeanParams) -> Result<CastDesc, &'static str> {
    if !p.supported() {
        return Err("a2b: unsupported params");
    }
    if p.direct() {
        return Err("a2b: direct layout");
    }
    if slots(p).0.len() != A2B_SLOTS {
        return Err("a2b: slot count is not 16");
    }
    let lay = layout(p);
    let (Some((u_base, uw)), Some((v_base, vw)), Some((w_base, ww))) =
        (lay.u_limb.as_ref(), lay.v_limb.as_ref(), lay.w_limb.as_ref())
    else {
        return Err("a2b: layout without U, V or w limbs");
    };
    if lay.u_col.is_some() || lay.v_col.is_some() {
        return Err("a2b: direct U or V column");
    }
    let w_bits = p.w_bits();
    if !(2..=63).contains(&w_bits) || p.frac_bits > 62 {
        return Err("a2b: w_bits or frac outside the device range");
    }
    let fp8 = p.alphabet == Alphabet::Fp8;
    let (t, hb) = if fp8 { (p.t(), p.hb()) } else { (0, 0) };
    Ok(CastDesc {
        pow2f: crate::spec_gl::to_u64(crate::wide::pow2::<B>(p.frac_bits as i32)),
        t: i128_words(t),
        hb: i128_words(hb),
        woff: i128_words(p.woff()),
        n_cols: lay.n_cols as u32,
        u_base: *u_base as u32,
        v_base: *v_base as u32,
        w_base: *w_base as u32,
        nu: uw.len() as u32,
        nv: vw.len() as u32,
        nw: ww.len() as u32,
        w_bits,
        scaled: u32::from(!p.row_halfulp()),
        fp8: u32::from(fp8),
        u_w: widths4(uw)?,
        v_w: widths4(vw)?,
        w_w: widths4(ww)?,
    })
}

/// One code's alphabet row: `pair_of(T::from_bits(code), p)`. 48 B, as C.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A2bEntry {
    pub a: [u64; 2],
    pub second: [u64; 2],
    pub ok: u64,
    pub pad: u64,
}

pub const A2B_ENTRY_BYTES: usize = 48;

impl A2bEntry {
    pub fn pair(&self) -> Option<(i128, i128)> {
        (self.ok == 1).then(|| (words_i128(self.a), words_i128(self.second)))
    }
}

/// The table over every code `c < 2^table_bits`. `None`: no packed encoding.
pub fn code_table<T: Dyadic>(p: &LeanParams) -> Option<Vec<A2bEntry>> {
    let bits = T::table_bits()?;
    if bits > 16 {
        return None;
    }
    Some(
        (0..1u32 << bits)
            .map(|c| match pair_of(T::from_bits(c), p) {
                Some((a, s)) => A2bEntry { a: i128_words(a), second: i128_words(s), ok: 1, pad: 0 },
                None => A2bEntry::default(),
            })
            .collect(),
    )
}

/// `to_bits` per target. `None` when a target is not canonical (the pin then
/// refuses through `pair_of`).
pub fn codes_of<T: Dyadic>(out: &[T]) -> Option<Vec<u32>> {
    T::table_bits()?;
    out.par_iter()
        .with_min_len(1 << 14)
        .map(|&t| {
            let c = t.to_bits();
            (T::from_bits(c) == t).then_some(c)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The witness model. Canonical u64 in, canonical u64 columns out.
// ---------------------------------------------------------------------------

fn mul_mod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % GL_P as u128) as u64
}

/// The pin's `embed_i128` rule, written again: low 64 bits, then mod p.
pub fn embed_model(v: i128) -> u64 {
    let lo = if v >= 0 { v as u64 } else { v.unsigned_abs() as u64 };
    let r = lo % GL_P;
    if v >= 0 || r == 0 { r } else { GL_P - r }
}

/// Low limbs of `v` by `widths`; bits above the total width are dropped.
fn limbs(v: u128, widths: &[u32], out: &mut [u64]) {
    let mut rest = v;
    for (k, &w) in widths.iter().enumerate() {
        out[k] = (rest & ((1u128 << w) - 1)) as u64;
        rest >>= w;
    }
}

/// The columns of one element, or `None` on a refusal. `.1`: saturating.
pub fn element_model(
    wide: u64,
    code: u32,
    table: &[A2bEntry],
    d: &CastDesc,
    out: &mut [u64],
) -> Option<bool> {
    let x = mul_mod(wide, d.pow2f);
    let sgn = x > (GL_P - 1) / 2;
    let mag = if sgn { GL_P - x } else { x };
    if mag >= 1u64 << (d.w_bits - 1) {
        return None;
    }
    let w: i128 = if sgn { -(mag as i128) } else { mag as i128 };
    let (a, q) = table.get(code as usize)?.pair()?;
    let scaled = d.scaled == 1;
    let hb_c = words_i128(d.hb);
    let t = words_i128(d.t);
    let sat = d.fp8 == 1 && mag as i128 >= t;
    if sat {
        let top = if scaled { 1 } else { hb_c };
        if a != (if sgn { -t } else { t }) || q != top {
            return None;
        }
    }
    let hb = if scaled { hb_c } else { q };
    let u: i128 = if sat {
        hb
    } else if scaled {
        hb - q * (w - a)
    } else {
        hb - (w - a)
    };
    let v = 2 * hb - u;
    if u < 0 || v < 0 {
        return None;
    }
    out[0] = embed_model(w);
    out[1] = embed_model(a);
    out[2] = embed_model(q);
    let (ub, vb, wb) = (d.u_base as usize, d.v_base as usize, d.w_base as usize);
    limbs(u as u128, &d.u_w[..d.nu as usize], &mut out[ub..ub + d.nu as usize]);
    limbs(v as u128, &d.v_w[..d.nv as usize], &mut out[vb..vb + d.nv as usize]);
    let shifted = w + words_i128(d.woff);
    if shifted < 0 {
        return None;
    }
    limbs(shifted as u128, &d.w_w[..d.nw as usize], &mut out[wb..wb + d.nw as usize]);
    Some(sat)
}

/// Columns (`n_cols` x n, canonical u64) and the ascending exception list.
pub fn witness_model(
    wide: &[u64],
    codes: &[u32],
    table: &[A2bEntry],
    d: &CastDesc,
) -> Option<(Vec<Vec<u64>>, Vec<usize>)> {
    if wide.len() != codes.len() {
        return None;
    }
    let nc = d.n_cols as usize;
    let rows: Option<Vec<(Vec<u64>, bool)>> = (0..wide.len())
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|i| {
            let mut r = vec![0u64; nc];
            element_model(wide[i], codes[i], table, d, &mut r).map(|s| (r, s))
        })
        .collect();
    let rows = rows?;
    let mut cols = vec![vec![0u64; wide.len()]; nc];
    let mut exc = Vec::new();
    for (i, (r, s)) in rows.iter().enumerate() {
        for c in 0..nc {
            cols[c][i] = r[c];
        }
        if *s {
            exc.push(i);
        }
    }
    Some((cols, exc))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::committed_cast_lean::{build_witness, site_params_of, LeanParams};
    use crate::fp8::Fp8;
    use crate::spec_gl::{from_u64, to_u64};

    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub(crate) fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    pub(crate) const BF16_F: [u32; 9] = [0, 13, 14, 20, 21, 22, 40, 53, 62];
    pub(crate) const FP8_F: [u32; 9] = [27, 37, 38, 39, 40, 41, 42, 43, 53];

    pub(crate) fn bf(f: u32) -> LeanParams {
        site_params_of::<Bf16>(f)
    }
    pub(crate) fn f8(f: u32) -> LeanParams {
        site_params_of::<Fp8>(f)
    }

    /// The layout table: (u_bits, U limbs, w_bits, w limbs, cols).
    fn class_row(p: &LeanParams) -> (u32, Vec<u32>, u32, Vec<u32>, u32) {
        if p.alphabet == Alphabet::Bf16 {
            return (55, vec![16, 16, 16, 7], 63, vec![16, 16, 16, 15], 15);
        }
        let f = p.frac_bits;
        let ub = f + 6;
        let ul: Vec<u32> = if ub <= 48 {
            vec![16, 16, ub - 32]
        } else {
            vec![16, 16, 16, ub - 48]
        };
        let (wb, wl) = match f {
            27..=38 => (48, vec![16, 16, 16]),
            39..=40 => (50, vec![16, 16, 16, 2]),
            _ => (63, vec![16, 16, 16, 15]),
        };
        let cols = 3 + 2 * ul.len() as u32 + wl.len() as u32;
        (ub, ul, wb, wl, cols)
    }

    #[test]
    fn a2b_desc_matches_layout_for_every_class_row() {
        assert_eq!(std::mem::size_of::<CastDesc>(), CAST_DESC_BYTES);
        assert_eq!(std::mem::size_of::<A2bEntry>(), A2B_ENTRY_BYTES);
        assert_eq!(rust_desc_layout(), DESC_LAYOUT);
        let mut ps: Vec<LeanParams> = BF16_F.iter().map(|&f| bf(f)).collect();
        ps.extend(FP8_F.iter().map(|&f| f8(f)));
        for p in &ps {
            let d = cast_desc(p).unwrap_or_else(|e| panic!("{p:?}: {e}"));
            let lay = layout(p);
            let (ub, ul, wb, wl, cols) = class_row(p);
            assert_eq!(p.u_bits(), ub, "{p:?}");
            assert_eq!(d.n_cols as usize, lay.n_cols, "{p:?}");
            assert_eq!(d.n_cols, cols, "{p:?}");
            assert_eq!(d.w_bits, wb, "{p:?}");
            let (u0, uws) = lay.u_limb.clone().unwrap();
            let (v0, vws) = lay.v_limb.clone().unwrap();
            let (w0, wws) = lay.w_limb.clone().unwrap();
            assert_eq!(uws, ul, "{p:?}");
            assert_eq!(wws, wl, "{p:?}");
            assert_eq!(uws, p.u_limbs(), "{p:?}");
            assert_eq!(wws, p.w_limbs(), "{p:?}");
            assert_eq!((d.u_base as usize, d.v_base as usize, d.w_base as usize), (u0, v0, w0));
            assert_eq!(&d.u_w[..d.nu as usize], &uws[..]);
            assert_eq!(&d.v_w[..d.nv as usize], &vws[..]);
            assert_eq!(&d.w_w[..d.nw as usize], &wws[..]);
            assert!(d.u_w[d.nu as usize..].iter().all(|&x| x == 0));
            assert_eq!(d.scaled == 1, !p.row_halfulp());
            assert_eq!(d.fp8 == 1, p.alphabet == Alphabet::Fp8);
            assert_eq!(d.pow2f, to_u64(crate::wide::pow2::<B>(p.frac_bits as i32)));
            assert_eq!(d.pow2f, 1u64 << p.frac_bits);
            assert_eq!(words_i128(d.woff), p.woff());
            if p.alphabet == Alphabet::Fp8 {
                assert_eq!(words_i128(d.t), p.t());
                assert_eq!(words_i128(d.hb), p.hb());
                assert_eq!(d.scaled == 1, p.frac_bits <= 40);
            } else {
                assert_eq!((d.t, d.hb), ([0, 0], [0, 0]));
                assert_eq!(d.scaled, 0);
            }
            assert_eq!(slots(p).0.len(), 16);
        }
    }

    #[test]
    fn a2b_desc_refuses_out_of_class() {
        // 8-slot fp8 layouts (A2a), a direct layout, unsupported params.
        for f in [18u32, 22, 26] {
            assert_eq!(slots(&f8(f)).0.len(), 8, "f {f}");
            assert!(cast_desc(&f8(f)).is_err(), "fp8 f {f}");
        }
        let direct = f8(10);
        assert!(direct.direct());
        assert!(cast_desc(&direct).is_err());
        assert!(cast_desc(&f8(54)).is_err());
        assert!(cast_desc(&bf(63)).is_err());
        let narrow = LeanParams { range_bits: 9, ..bf(21) };
        assert!(cast_desc(&narrow).is_err());
    }

    #[test]
    fn a2b_i128_words_round_trip() {
        for v in [0i128, 1, -1, i128::MAX, i128::MIN, 1 << 64, -(1 << 64), 1 << 100, -(1 << 108) + 7] {
            assert_eq!(words_i128(i128_words(v)), v);
        }
    }

    fn table_case<T: Dyadic + std::fmt::Debug>(p: &LeanParams) -> usize {
        let tab = code_table::<T>(p).unwrap();
        let bits = T::table_bits().unwrap();
        assert_eq!(tab.len(), 1 << bits);
        let mut big = 0;
        for c in 0..1u32 << bits {
            let t = T::from_bits(c);
            assert!(t.is_canonical());
            assert_eq!(t.to_bits(), c);
            assert_eq!(tab[c as usize].pair(), pair_of(t, p), "code {c} {p:?}");
            if let Some((a, s)) = tab[c as usize].pair() {
                if a.unsigned_abs() >= 1u128 << 63 || s.unsigned_abs() >= 1u128 << 63 {
                    big += 1;
                }
            }
        }
        big
    }

    #[test]
    fn a2b_code_table_is_pair_of_for_every_code() {
        for f in [0u32, 21, 53, 62] {
            let big = table_case::<Bf16>(&bf(f));
            if f >= 53 {
                assert!(big > 0, "bf16 f {f}: no entry above 2^63");
            }
        }
        for f in [27u32, 53] {
            table_case::<Fp8>(&f8(f));
        }
    }

    #[test]
    fn a2b_codes_refuse_non_canonical_structs() {
        let ok = [Bf16 { sign: true, exp: 130, mantissa: 5 }, Bf16 { sign: false, exp: 0, mantissa: 0 }];
        assert_eq!(codes_of(&ok).unwrap(), vec![(1 << 15) | (130 << 7) | 5, 0]);
        let bad_bf = [Bf16 { sign: false, exp: 127, mantissa: 128 }];
        assert!(codes_of(&bad_bf).is_none());
        let mut v = vec![Bf16 { sign: false, exp: 127, mantissa: 1 }; 40_000];
        v[39_999].mantissa = 200;
        assert!(codes_of(&v).is_none());
        for bad in [Fp8 { sign: false, exp: 16, mantissa: 0 }, Fp8 { sign: true, exp: 3, mantissa: 8 }] {
            assert!(codes_of(&[Fp8::ZERO, bad]).is_none(), "{bad:?}");
            assert!(!bad.is_canonical());
        }
    }

    #[test]
    fn a2b_embed_model_is_the_pin_embed() {
        let vs = [
            0i128,
            1,
            -1,
            1 << 63,
            -(1 << 63),
            (1 << 64) - 1,
            -((1 << 64) - 1),
            1 << 64,
            -(1 << 64),
            (1 << 64) + 1,
            -((1 << 64) + 1),
            1 << 100,
            -(1 << 100),
            GL_P as i128,
            -(GL_P as i128),
            (1 << 108) + 12345,
        ];
        for v in vs {
            assert_eq!(embed_model(v), to_u64(crate::committed_cast_lean::embed_i128(v)), "{v}");
        }
    }

    // --- witness: model == pin build_witness -----------------------------

    pub(crate) fn field_of(w: i128, f: u32) -> u64 {
        let e = crate::committed_cast_lean::embed_i128(w) * crate::wide::pow2::<B>(-(f as i32));
        to_u64(e)
    }

    /// An honest `w` for target row `(a, second)`, or `None` if none fits.
    fn honest_w(r: &mut Rng, a: i128, second: i128, p: &LeanParams, edge: u64) -> Option<i128> {
        let scaled = !p.row_halfulp();
        // |w - a| <= half: per-row half = hb; scaled half = HB / q.
        let half = if scaled { p.hb() / second } else { second };
        let lim = (1i128 << (p.w_bits() - 1)) - 1;
        let d = match edge % 4 {
            0 => half,
            1 => -half,
            2 => 0,
            _ => (r.next() as i128 % (2 * half + 1)) - half,
        };
        let w = a + d;
        (w.abs() <= lim).then_some(w)
    }

    pub(crate) struct Case {
        pub(crate) wide: Vec<B>,
        pub(crate) codes_t: Vec<u32>,
    }

    pub(crate) fn make_case<T: Dyadic>(r: &mut Rng, p: &LeanParams, n: usize, plant: &[usize], sat_all: bool) -> Case {
        let tab = code_table::<T>(p).unwrap();
        let good: Vec<u32> = (0..tab.len() as u32).filter(|&c| tab[c as usize].ok == 1).collect();
        let mut wide = Vec::with_capacity(n);
        let mut codes_t = Vec::with_capacity(n);
        let fp8 = p.alphabet == Alphabet::Fp8;
        for i in 0..n {
            let sat_here = fp8 && (sat_all || plant.contains(&i));
            loop {
                let c = if sat_here {
                    // +max or -max: exp 15, mantissa 7 (6 on OCP448).
                    let top = 0x78 | (zkml_reduction::committed_cast_lean::fp8_mant_max(crate::fp8::grid()) as u32 - 8);
                    if r.next() & 1 == 0 { top } else { 0x80 | top }
                } else {
                    good[r.below(good.len() as u64) as usize]
                };
                let (a, s) = tab[c as usize].pair().unwrap();
                let w = if sat_here {
                    let t = p.t();
                    let lim = (1i128 << (p.w_bits() - 1)) - 1;
                    let m = t + (r.next() as i128 % (lim - t + 1)).abs();
                    let m = if i % 3 == 0 { t } else { m };
                    Some(if a < 0 { -m } else { m })
                } else {
                    let e = r.next();
                    honest_w(r, a, s, p, e)
                };
                let Some(w) = w else { continue };
                if fp8 && !sat_here && w.abs() >= p.t() {
                    continue;
                }
                wide.push(from_u64(field_of(w, p.frac_bits)));
                codes_t.push(c);
                break;
            }
        }
        Case { wide, codes_t }
    }

    fn compare<T: Dyadic>(p: &LeanParams, wide: &[B], out: &[T]) -> (bool, usize) {
        let pin = build_witness(wide, out, p);
        let d = cast_desc(p).unwrap();
        let tab = code_table::<T>(p).unwrap();
        let model = codes_of(out).and_then(|codes| {
            let w: Vec<u64> = wide.iter().map(|&x| to_u64(x)).collect();
            witness_model(&w, &codes, &tab, &d)
        });
        match (pin, model) {
            (None, None) => (false, 0),
            (Some(pw), Some((cols, exc))) => {
                assert_eq!(pw.cols.len(), cols.len(), "{p:?}");
                for (c, (pc, mc)) in pw.cols.iter().zip(&cols).enumerate() {
                    for (i, (x, y)) in pc.iter().zip(mc).enumerate() {
                        assert_eq!(to_u64(*x), *y, "{p:?} col {c} elem {i}");
                    }
                }
                assert_eq!(pw.exceptions, exc, "{p:?}");
                (true, exc.len())
            }
            (pin, model) => panic!("{p:?}: pin some={} model some={}", pin.is_some(), model.is_some()),
        }
    }

    pub(crate) fn targets<T: Dyadic>(codes: &[u32]) -> Vec<T> {
        codes.iter().map(|&c| T::from_bits(c)).collect()
    }

    fn run_family<T: Dyadic>(p: &LeanParams, seed: u64) -> usize {
        let mut r = Rng(seed | 1);
        let mut cases = 0;
        let c = 1usize << 14;
        for nv in [1u32, 2, 5, 14, 15, 16] {
            let n = 1usize << nv;
            let plant: Vec<usize> = if n > 3 * c + 9 {
                vec![3, 7, c + 1, c + 2, 3 * c + 9]
            } else if n > 7 {
                vec![0, 3, 7, n - 1]
            } else {
                vec![0]
            };
            let cs = make_case::<T>(&mut r, p, n, &[], false);
            assert_eq!(compare(p, &cs.wide, &targets::<T>(&cs.codes_t)), (true, 0), "{p:?} n {n}");
            cases += 1;
            if p.alphabet == Alphabet::Fp8 {
                let cs = make_case::<T>(&mut r, p, n, &plant, false);
                let (ok, k) = compare(p, &cs.wide, &targets::<T>(&cs.codes_t));
                assert!(ok && k == plant.iter().filter(|&&i| i < n).count(), "{p:?} n {n}");
                let cs = make_case::<T>(&mut r, p, n.min(1 << 10), &[], true);
                let (ok, k) = compare(p, &cs.wide, &targets::<T>(&cs.codes_t));
                assert!(ok && k == n.min(1 << 10), "{p:?} all saturating");
                cases += 2;
            }
            // A refusal at the last element: a wide value off the dyadic grid.
            let mut cs = make_case::<T>(&mut r, p, n, &[], false);
            let last = cs.wide.len() - 1;
            cs.wide[last] = from_u64(field_of((1i128 << 62) + (r.next() % (1 << 40)) as i128, p.frac_bits));
            assert_eq!(compare(p, &cs.wide, &targets::<T>(&cs.codes_t)).0, false, "{p:?}");
            cases += 1;
        }
        cases
    }

    #[test]
    fn a2b_model_equals_pin_witness_on_every_class_row() {
        let mut cases = 0;
        for (k, &f) in BF16_F.iter().enumerate() {
            cases += run_family::<Bf16>(&bf(f), 0x9E37_79B9 + k as u64);
        }
        for (k, &f) in FP8_F.iter().enumerate() {
            cases += run_family::<Fp8>(&f8(f), 0x51A2_0001 + k as u64);
        }
        eprintln!("[A2B-GK-MODEL] witness cases={cases}");
    }

    fn one<T: Dyadic>(p: &LeanParams, w: i128, t: T) -> bool {
        compare(p, &[from_u64(field_of(w, p.frac_bits))], &[t]).0
    }

    /// OCP448: model == pin on every fp8 class row with `t = 448 2^f`; the
    /// NaN codes 0x7F/0xFF are refused by both.
    #[test]
    fn a2b_model_equals_pin_witness_on_ocp448() {
        use crate::fp8::{Fp8Grid::Ocp448, Fp8GridOverride};
        let _g = Fp8GridOverride::set(Ocp448);
        let mut cases = 0;
        for (k, &f) in FP8_F.iter().enumerate() {
            let p = f8(f);
            assert_eq!(words_i128(cast_desc(&p).expect("class row").t), 448i128 << f, "f {f}");
            cases += run_family::<Fp8>(&p, 0x0C44_8001 + k as u64);
            let top = Fp8 { sign: false, exp: 15, mantissa: 6 };
            let (t, nan) = (p.t(), Fp8 { mantissa: 7, ..top });
            assert!(one(&p, t, top) && one(&p, -t, Fp8 { sign: true, ..top }), "f {f}: top row saturates");
            assert!(!one(&p, t, nan) && !one(&p, -(480i128 << f), Fp8 { sign: true, ..nan }), "f {f}: NaN code");
            let tab = code_table::<Fp8>(&p).unwrap();
            assert!(tab[0x7F].ok == 0 && tab[0xFF].ok == 0 && tab.iter().filter(|e| e.ok == 1).count() == 254);
            cases += 5;
        }
        eprintln!("[A2B-GK-MODEL] OCP448 witness cases={cases}");
    }

    #[test]
    fn a2b_model_edges_ties_bounds_and_refusals() {
        // bf16 ties: w - a = +hb (u = 0) and -hb (v = 0); one past each refuses.
        let p = bf(21);
        let t = Bf16 { sign: false, exp: 140, mantissa: 3 }; // k = 140-134 = 6
        let (a, hb) = pair_of(t, &p).unwrap();
        assert!(hb > 0);
        for (d, ok) in [(hb, true), (-hb, true), (hb + 1, false), (-hb - 1, false), (0, true)] {
            assert_eq!(one(&p, a + d, t), ok, "bf16 d {d}");
        }
        // |w| = 2^(w_bits-1) - 1 decodes; 2^(w_bits-1) refuses (fp8 f 27, max row).
        let p = f8(27);
        let lim = (1i128 << (p.w_bits() - 1)) - 1;
        let mx = Fp8 { sign: false, exp: 15, mantissa: 7 };
        assert!(one(&p, lim, mx));
        assert!(!one(&p, lim + 1, mx));
        assert!(one(&p, -lim, Fp8 { sign: true, ..mx }));
        // saturation at mag == t exactly; wrong sign and a non-max row refuse.
        assert!(one(&p, p.t(), mx));
        assert!(!one(&p, -p.t(), mx));
        assert!(!one(&p, p.t(), Fp8 { sign: false, exp: 15, mantissa: 6 }));
        // w = 0 against zero, both regimes and both alphabets.
        for p in [f8(27), f8(41), bf(0), bf(62)] {
            if p.alphabet == Alphabet::Fp8 {
                assert!(one(&p, 0, Fp8::ZERO), "{p:?}");
            } else {
                assert!(one(&p, 0, Bf16 { sign: false, exp: 0, mantissa: 0 }), "{p:?}");
            }
        }
        // bf16 zero window: f 14 has hb_zero 1, f 13 has 0.
        assert!(one(&bf(14), 1, Bf16 { sign: false, exp: 0, mantissa: 0 }));
        assert!(!one(&bf(13), 1, Bf16 { sign: false, exp: 0, mantissa: 0 }));
        // bf16 k = -21 accepted, k = -22 refused (subnormal-free floor).
        let k21 = Bf16 { sign: false, exp: (134 - 21) as u8, mantissa: 0 };
        let k22 = Bf16 { sign: false, exp: (134 - 22) as u8, mantissa: 0 };
        let p = bf(40);
        let (a21, _) = pair_of(k21, &p).unwrap();
        assert!(one(&p, a21, k21));
        assert!(pair_of(k22, &p).is_none());
        assert!(!one(&p, 0, k22));
        // fractional bf16 target with low bits set refuses (f 0, k < 0).
        let frac = Bf16 { sign: false, exp: 130, mantissa: 1 }; // 129 * 2^-4
        assert!(pair_of(frac, &bf(0)).is_none());
        assert!(!one(&bf(0), 8, frac));
        // bf16 a above 2^62 at sh = 55: w cannot reach it, the pin refuses.
        let p = bf(62);
        let big = Bf16 { sign: false, exp: 127, mantissa: 0 }; // mant 128, k = -7, sh = 55
        let (ab, hbb) = pair_of(big, &p).unwrap();
        assert_eq!((ab, hbb), (1i128 << 62, 1i128 << 54));
        // largest w: u = hb + 1 fits; w = a - hb: u = 2^55, truncated to 0.
        assert!(one(&p, (1i128 << 62) - 1, big));
        assert!(one(&p, ab - hbb, big));
        assert!(!one(&p, ab - hbb - 1, big));
        // max exponent target refuses at every frac (sh > 100 or |a| too big).
        let top = Bf16 { sign: false, exp: 254, mantissa: 127 };
        assert!(!one(&bf(21), 0, top));
    }

    // --- edge sets (`edges::a2b`), shared with the device test --------
    // The edges module is GF(p^2) only, so this block is k = 2 only.

    #[cfg(not(feature = "field_k3"))]
    /// One checker: model == pin here, device == model == pin on a box.
    pub(crate) trait Chk {
        /// `Some(#exceptions)` when the pin accepts; asserts the twin agrees.
        fn run<T: Dyadic>(&mut self, p: &LeanParams, wide: &[B], out: &[T]) -> Option<usize>;
        /// The twin refuses `p`; the hook gives the pin body.
        fn refused<T: Dyadic>(&mut self, p: &LeanParams, wide: &[B], out: &[T]);
        /// H23 on a pin witness. `false`: no zero-check model on this side.
        fn zc<T: Dyadic>(&mut self, p: &LeanParams, n: usize, plant: &[usize], seed: u64) -> bool;
        /// `embed_i128` on the twin == the pin; the number checked.
        fn embed(&mut self, vs: &[i128]) -> usize;
    }

    #[cfg(not(feature = "field_k3"))]
    /// Model == pin.
    pub(crate) struct ModelChk;
    #[cfg(not(feature = "field_k3"))]
    impl Chk for ModelChk {
        fn run<T: Dyadic>(&mut self, p: &LeanParams, wide: &[B], out: &[T]) -> Option<usize> {
            let (ok, k) = compare(p, wide, out);
            ok.then_some(k)
        }
        fn refused<T: Dyadic>(&mut self, p: &LeanParams, _: &[B], _: &[T]) {
            assert!(cast_desc(p).is_err(), "{p:?}");
        }
        fn zc<T: Dyadic>(&mut self, _: &LeanParams, _: usize, _: &[usize], _: u64) -> bool {
            false
        }
        fn embed(&mut self, vs: &[i128]) -> usize {
            for &v in vs {
                assert_eq!(embed_model(v), to_u64(crate::committed_cast_lean::embed_i128(v)), "embed {v}");
            }
            vs.len()
        }
    }

    #[cfg(not(feature = "field_k3"))]
    #[derive(Debug, Default)]
    pub(crate) struct L15Tally {
        pub(crate) twin: usize,
        pub(crate) host: usize,
        pub(crate) zc: usize,
        pub(crate) embed: usize,
    }

    #[cfg(not(feature = "field_k3"))]
    /// Wide values and codes for `codes`, honest where a row fits `w`; the
    /// fp8 top rows saturate at `w = a`. `.2`: codes left out.
    fn codes_case<T: Dyadic>(r: &mut Rng, p: &LeanParams, codes: &[u32]) -> (Vec<B>, Vec<u32>, usize) {
        let fp8 = p.alphabet == Alphabet::Fp8;
        let lim = (1i128 << (p.w_bits() - 1)) - 1;
        let (mut wide, mut out, mut skip) = (Vec::new(), Vec::new(), 0);
        for &c in codes {
            let Some((a, s)) = pair_of(T::from_bits(c), p) else {
                skip += 1;
                continue;
            };
            let top = fp8 && a.abs() >= p.t();
            let e = r.next();
            let mut w = if top { Some(a) } else { honest_w(r, a, s, p, e) };
            if !top && (w.is_none() || (fp8 && w.is_some_and(|x| x.abs() >= p.t()))) {
                w = (a.abs() <= lim).then_some(a);
            }
            match w {
                Some(w) if w.abs() <= lim => {
                    wide.push(from_u64(field_of(w, p.frac_bits)));
                    out.push(c);
                }
                _ => skip += 1,
            }
        }
        (wide, out, skip)
    }

    #[cfg(not(feature = "field_k3"))]
    fn zeros<T: Dyadic>(n: usize) -> (Vec<B>, Vec<T>) {
        (vec![B::from(0u64); n], vec![T::from_bits(0); n])
    }

    #[cfg(not(feature = "field_k3"))]
    fn l15_param<T: Dyadic, C: Chk>(c: &mut C, p: &LeanParams, seed: u64, t: &mut L15Tally, name: &str) {
        if cast_desc(p).is_err() {
            let (w, o) = zeros::<T>(4);
            c.refused(p, &w, &o);
            t.host += 1;
            eprintln!("[A2B-L15] host body (twin refuses): {name}");
            return;
        }
        let plant: Vec<usize> = if p.alphabet == Alphabet::Fp8 { vec![0, 150, 299] } else { vec![] };
        let cs = make_case::<T>(&mut Rng(seed | 1), p, 300, &plant, false);
        assert_eq!(c.run(p, &cs.wide, &targets::<T>(&cs.codes_t)), Some(plant.len()), "{name}");
        t.twin += 1;
    }

    #[cfg(not(feature = "field_k3"))]
    fn l15_witness<T: Dyadic, C: Chk>(c: &mut C, p: &LeanParams, n: usize, plant: &[usize], all: bool, seed: u64, t: &mut L15Tally, name: &str) {
        if cast_desc(p).is_err() {
            let (w, o) = zeros::<T>(n.min(64));
            c.refused(p, &w, &o);
            t.host += 1;
            eprintln!("[A2B-L15] host body (twin refuses): {name}");
            return;
        }
        let cs = make_case::<T>(&mut Rng(seed | 1), p, n, if all { &[] } else { plant }, all);
        let want = if all { n } else { plant.len() };
        assert_eq!(c.run(p, &cs.wide, &targets::<T>(&cs.codes_t)), Some(want), "{name}");
        t.twin += 1;
    }

    #[cfg(not(feature = "field_k3"))]
    fn l15_codes<T: Dyadic + PartialEq + std::fmt::Debug, C: Chk>(c: &mut C, p: &LeanParams, codes: &[T], t: &mut L15Tally, name: &str) {
        let canon: Vec<u32> = codes.iter().filter(|x| T::from_bits(x.to_bits()) == **x).map(|x| x.to_bits()).collect();
        let (wide, cs, skip) = codes_case::<T>(&mut Rng(0xC0DE + p.frac_bits as u64), p, &canon);
        let fp8 = p.alphabet == Alphabet::Fp8;
        let tops = cs.iter().filter(|&&x| fp8 && pair_of(T::from_bits(x), p).is_some_and(|(a, _)| a.abs() >= p.t())).count();
        assert_eq!(c.run(p, &wide, &targets::<T>(&cs)), Some(tops), "{name} {p:?}");
        t.twin += 1;
        // each code alone at w = 0, and every non-canonical struct: the twin
        // must give the pin's answer.
        for x in codes {
            let ok = T::from_bits(x.to_bits()) == *x;
            let got = c.run(p, &[B::from(0u64)], std::slice::from_ref(x));
            if !ok {
                assert_eq!(got, None, "{name} {x:?}: non-canonical");
            }
            t.twin += 1;
        }
        eprintln!("[A2B-L15] codes {name} f {} kept {} skipped {skip}", p.frac_bits, cs.len());
    }

    #[cfg(not(feature = "field_k3"))]
    /// The `edges::a2b` cases, big cases, value cases and embed cases.
    pub(crate) fn l15_edges<C: Chk>(c: &mut C) -> L15Tally {
        use crate::committed_cast_lean::SITE_RANGE_BITS;
        use crate::gpu1to1::edges::{self as ed, a2b as ea, cast_common as cc};
        let mut t = L15Tally::default();
        let lane = |a: ed::Alphabet| cc::in_lane(ed::Route::A2b).into_iter().filter(move |p| p.alphabet == a && p.range_bits == SITE_RANGE_BITS && p.bound_w);
        for (k, x) in ea::cases().into_iter().chain(ea::big_cases()).enumerate() {
            let seed = 0x15A2B + k as u64;
            match &x.kind {
                ea::Kind::Param { p, in_lane, .. } => {
                    let lp = ed::lean_params(p);
                    assert_eq!(ed::route(p) == ed::Route::A2b, *in_lane, "{}: route", x.name);
                    let twin = cast_desc(&lp).is_ok();
                    if *in_lane && p.range_bits == SITE_RANGE_BITS && p.bound_w {
                        assert!(twin, "{}: a site param the twin refuses", x.name);
                    }
                    if !*in_lane {
                        assert!(!twin, "{}: out of lane, the twin accepts", x.name);
                    }
                    match p.alphabet {
                        ed::Alphabet::Fp8 => l15_param::<Fp8, C>(c, &lp, seed, &mut t, &x.name),
                        ed::Alphabet::Bf16 => l15_param::<Bf16, C>(c, &lp, seed, &mut t, &x.name),
                    }
                }
                ea::Kind::Witness { p, n, exc } => {
                    let lp = ed::lean_params(p);
                    let all = *exc == cc::ExcPlace::All;
                    let plant = exc.positions(*n);
                    match p.alphabet {
                        ed::Alphabet::Fp8 => l15_witness::<Fp8, C>(c, &lp, *n, &plant, all, seed, &mut t, &x.name),
                        ed::Alphabet::Bf16 => {
                            assert!(plant.is_empty(), "{}: bf16 has no exceptions", x.name);
                            l15_witness::<Bf16, C>(c, &lp, *n, &[], false, seed, &mut t, &x.name)
                        }
                    }
                }
                ea::Kind::ZeroCheck { p, n, exc, expect_none } => {
                    assert!(!*expect_none && *n >= 2, "{}: a2b zero-check lengths are >= 2", x.name);
                    let lp = ed::lean_params(p);
                    let plant = exc.positions(*n);
                    let ran = match p.alphabet {
                        ed::Alphabet::Fp8 => c.zc::<Fp8>(&lp, *n, &plant, seed),
                        ed::Alphabet::Bf16 => c.zc::<Bf16>(&lp, *n, &plant, seed),
                    };
                    t.zc += usize::from(ran);
                }
                ea::Kind::Fp8Codes { codes } => {
                    for p in lane(ed::Alphabet::Fp8) {
                        l15_codes::<Fp8, C>(c, &ed::lean_params(&p), codes, &mut t, &x.name);
                    }
                }
                ea::Kind::Bf16Codes { codes } => {
                    for p in lane(ed::Alphabet::Bf16) {
                        l15_codes::<Bf16, C>(c, &ed::lean_params(&p), codes, &mut t, &x.name);
                    }
                }
            }
        }
        for v in ea::value_cases() {
            let lp = ed::lean_params(&v.p);
            let wide: Vec<B> = v.wide.iter().map(|&x| from_u64(x)).collect();
            let twin = cast_desc(&lp).is_ok();
            let got = match (&v.out, twin) {
                (cc::Targets::Fp8(o), true) => c.run(&lp, &wide, &o[..]).is_some(),
                (cc::Targets::Bf16(o), true) => c.run(&lp, &wide, &o[..]).is_some(),
                (cc::Targets::Fp8(o), false) => {
                    c.refused(&lp, &wide, &o[..]);
                    build_witness(&wide, &o[..], &lp).is_some()
                }
                (cc::Targets::Bf16(o), false) => {
                    c.refused(&lp, &wide, &o[..]);
                    build_witness(&wide, &o[..], &lp).is_some()
                }
            };
            assert_eq!(got, v.expect == cc::Expect::Some, "{}: pin answer", v.name);
            if twin { t.twin += 1 } else { t.host += 1 }
        }
        // i128::MIN is not a defined pin input: `embed_i128` negates it.
        let vs: Vec<i128> = ea::embed_cases().into_iter().filter(|&v| v != i128::MIN).collect();
        t.embed = c.embed(&vs);
        assert!(t.twin > 0 && !vs.is_empty(), "a2b: edges::a2b is empty");
        t
    }

    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn a2b_model_equals_pin_on_l15_edges() {
        let t = l15_edges(&mut ModelChk);
        eprintln!("[A2B-GK-MODEL] l15 {t:?}");
    }
}
