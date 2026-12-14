//! A7 edge set: pad row-combine (H13), mask encode (H14), causal mask (H15).
//! Oracles: the serial fold of `pad_row_combine` (`src/hash_pcs.rs:717`),
//! `fresh_mask_row`'s host encode (`RsEncoder::encode_into_padded`, `:769-776`)
//! and `causal_mask_mle`. Draws are on the host: the specs hold stand-in
//! values, never a device draw.
#![allow(dead_code)]
use super::*;

/// `pad_row_combine`: `out[j] = sum_i eq_row[i] * lift(pad[i * pad_cols + j])`, E of `pad_cols`.
/// `pad_cols == 0` returns before the probe (no set value is used there but it is a case).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CombineSpec {
    pub m_rows: usize,
    pub pad_cols: usize,
    pub pad: Fill,
    pub eq_row: Fill,
    pub seed: u64,
}
impl CombineSpec {
    pub fn pad_b(&self) -> Vec<B> {
        fill_b(self.pad, self.m_rows * self.pad_cols, self.seed)
    }
    pub fn eq_row_e(&self) -> Vec<E> {
        fill_e(self.eq_row, self.m_rows, self.seed ^ 0xE0)
    }
    pub fn expect_none(&self) -> bool {
        self.pad_cols == 0
    }
    pub fn total(&self) -> usize {
        self.m_rows * self.pad_cols
    }
    /// The serial fold (the pin oracle's arithmetic), for a small case.
    pub fn serial(&self) -> Vec<E> {
        let (pad, eq) = (self.pad_b(), self.eq_row_e());
        (0..self.pad_cols)
            .map(|j| (0..self.m_rows).fold(e_of([0, 0]), |a, i| a + eq[i] * crate::goldilocks::lift(pad[i * self.pad_cols + j])))
            .collect()
    }
}

/// `fresh_mask_row` after the host draw: `r` has `m + pad_cols` E, `n_enc = 2 m`. The pin asserts
/// that the pad block is not all zero and `r` is not all zero before the hook, so those fills
/// never reach it; `real` and `pad` choose the limbs (0 and p-1 included).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskSpec {
    pub m: usize,
    pub pad_cols: usize,
    pub real: Fill,
    pub pad: Fill,
    pub seed: u64,
}
impl MaskSpec {
    pub fn n_enc(&self) -> usize {
        2 * self.m
    }
    pub fn r(&self) -> Vec<E> {
        let mut v = fill_e(self.real, self.m, self.seed);
        v.extend(fill_e(self.pad, self.pad_cols, self.seed ^ 0x9AD));
        v
    }
    /// The pin's pre-hook asserts hold: a pad block with a non-zero entry (or none), and `r != 0`.
    pub fn passes_pin_asserts(&self) -> bool {
        let r = self.r();
        let z = e_of([0, 0]);
        (self.pad_cols == 0 || r[self.m..].iter().any(|x| *x != z)) && r.iter().any(|x| *x != z)
    }
}

/// `causal_mask_mle(ns, point)`. `bad_len` gives a point of the wrong length: the twin returns
/// `None` before the probe (the pin assert fires on the host path as before).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalSpec {
    pub ns: usize,
    pub coord: CoordKind,
    pub bad_len: Option<isize>,
    pub seed: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordKind {
    Zero,
    One,
    PMinus1,
    Rand,
    /// c1 = 0 (a base point).
    C1Zero,
    /// Alternating 0 and 1 (a Boolean point).
    Bits,
}
impl CausalSpec {
    pub fn point(&self) -> Vec<E> {
        let n = (2 * self.ns as isize + self.bad_len.unwrap_or(0)).max(0) as usize;
        match self.coord {
            CoordKind::Zero => vec![e_of([0, 0]); n],
            CoordKind::One => vec![e_of([1, 0]); n],
            CoordKind::PMinus1 => vec![e_of([P - 1, 0]); n],
            CoordKind::Rand => fill_e(Fill::Rand, n, self.seed),
            CoordKind::C1Zero => fill_e(Fill::C1Zero, n, self.seed),
            CoordKind::Bits => (0..n).map(|i| e_of([(i % 2) as u64, 0])).collect(),
        }
    }
    pub fn expect_none(&self) -> bool {
        self.bad_len.is_some()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Combine(CombineSpec),
    Mask(MaskSpec),
    Causal(CausalSpec),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

/// The `pad_cols` of the pin at K = 6, T = 342: `6 * 342 + 0` rounded as `K_MAX_OPENINGS * T`.
pub const PAD_COLS_PIN: usize = 2052;

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    // combine: m_rows in {1, 2, 2^11} x pad_cols in {1, 2052}; eq_row with zeros
    for &m_rows in &[1usize, 2, 3, 16, 255, 256, 257, 1 << 11] {
        for &pad_cols in &[0usize, 1, 2, 255, 256, 257, PAD_COLS_PIN] {
            if m_rows * pad_cols > 1 << 20 {
                continue;
            }
            for (pad, eq_row) in [
                (Fill::Rand, Fill::Rand),
                (Fill::Zero, Fill::Rand),
                (Fill::PMinus1, Fill::PMinus1),
                (Fill::Rand, Fill::Zero),
                (Fill::Rand, Fill::OneAtFirst),
                (Fill::Rand, Fill::OneAtLast),
                (Fill::Rand, Fill::C1Zero),
                (Fill::Rand, Fill::C0Zero),
                (Fill::Edges, Fill::Edges),
            ] {
                if m_rows * pad_cols > 1 << 14 && !matches!((pad, eq_row), (Fill::Rand, Fill::Rand) | (Fill::PMinus1, Fill::PMinus1) | (Fill::Rand, Fill::OneAtLast)) {
                    continue;
                }
                out.push(Case {
                    name: format!("a7/combine/{m_rows}x{pad_cols}/{}-{}", pad.tag(), eq_row.tag()),
                    class: "combine",
                    kind: Kind::Combine(CombineSpec { m_rows, pad_cols, pad, eq_row, seed: s }),
                });
            }
        }
    }
    // mask: m in {2, 4, 2^10, 2^17} x pad_cols in {1, m/2}, limbs 0 and p-1
    for &m in &[2usize, 4, 8, 1 << 10, 1 << 17] {
        let mut pads = vec![1usize, m / 2];
        pads.dedup();
        for pad_cols in pads {
            for (real, pad) in [
                (Fill::Rand, Fill::Rand),
                (Fill::Zero, Fill::Rand),
                (Fill::PMinus1, Fill::PMinus1),
                (Fill::C1Zero, Fill::C0Zero),
                (Fill::C0Zero, Fill::C1Zero),
                (Fill::Rand, Fill::OneAtLast),
                (Fill::Zero, Fill::OneAtFirst),
            ] {
                let spec = MaskSpec { m, pad_cols, real, pad, seed: s };
                if !spec.passes_pin_asserts() {
                    continue;
                }
                out.push(Case { name: format!("a7/mask/m{m}/p{pad_cols}/{}-{}", real.tag(), pad.tag()), class: "mask", kind: Kind::Mask(spec) });
            }
        }
    }
    // causal: ns in {0, 1, 7, 12, 20}, coordinates 0, 1, p-1, random
    for &ns in &[0usize, 1, 2, 7, 12, 20] {
        for coord in [CoordKind::Zero, CoordKind::One, CoordKind::PMinus1, CoordKind::Rand, CoordKind::C1Zero, CoordKind::Bits] {
            out.push(Case {
                name: format!("a7/causal/ns{ns}/{coord:?}"),
                class: "causal",
                kind: Kind::Causal(CausalSpec { ns, coord, bad_len: None, seed: s }),
            });
        }
        for bad in [-1isize, 1] {
            if ns == 0 && bad < 0 {
                continue;
            }
            out.push(Case {
                name: format!("a7/causal/ns{ns}/bad_len{bad}"),
                class: "causal",
                kind: Kind::Causal(CausalSpec { ns, coord: CoordKind::Rand, bad_len: Some(bad), seed: s }),
            });
        }
    }
    out
}

/// Box only: the pad of 2^11 x 2052 (4.2M B) and a larger combine.
pub fn big_cases() -> Vec<Case> {
    let s = SEEDS[0];
    let mut out = Vec::new();
    for (pad, eq_row) in [(Fill::Rand, Fill::Rand), (Fill::PMinus1, Fill::PMinus1), (Fill::Rand, Fill::C1Zero)] {
        out.push(Case {
            name: format!("a7/combine/2048x{PAD_COLS_PIN}/{}-{}", pad.tag(), eq_row.tag()),
            class: "combine",
            kind: Kind::Combine(CombineSpec { m_rows: 1 << 11, pad_cols: PAD_COLS_PIN, pad, eq_row, seed: s }),
        });
    }
    out.push(Case {
        name: "a7/combine/2^14x2052/rand-rand".into(),
        class: "combine",
        kind: Kind::Combine(CombineSpec { m_rows: 1 << 14, pad_cols: PAD_COLS_PIN, pad: Fill::Rand, eq_row: Fill::Rand, seed: s }),
    });
    out
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 200, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        let b = big_cases();
        assert!(!b.is_empty() && b.iter().all(|x| matches!(&x.kind, Kind::Combine(s) if s.total() > 1 << 20)));
        assert!(c.iter().all(|x| !matches!(&x.kind, Kind::Combine(s) if s.total() > 1 << 20)));
        assert!(first_dup(&b.iter().map(|x| x.name.clone()).collect::<Vec<_>>()).is_none());
    }

    #[test]
    fn combine_axes_and_the_serial_fold() {
        let c = cases();
        let cs: Vec<&CombineSpec> = c.iter().filter_map(|x| if let Kind::Combine(s) = &x.kind { Some(s) } else { None }).collect();
        for m in [1usize, 2, 1 << 11] {
            assert!(cs.iter().any(|s| s.m_rows == m) || big_cases().iter().any(|x| matches!(&x.kind, Kind::Combine(s) if s.m_rows == m)), "m_rows {m}");
        }
        for p in [1usize, PAD_COLS_PIN] {
            assert!(cs.iter().any(|s| s.pad_cols == p) || big_cases().iter().any(|x| matches!(&x.kind, Kind::Combine(s) if s.pad_cols == p)));
        }
        assert!(cs.iter().any(|s| s.pad_cols == 0 && s.expect_none()));
        assert!(cs.iter().any(|s| s.eq_row == Fill::Zero) && cs.iter().any(|s| s.eq_row == Fill::OneAtFirst));
        assert!(cs.iter().any(|s| s.pad == Fill::PMinus1) && cs.iter().any(|s| s.pad == Fill::Zero));
        // shapes and the fold itself
        for s in cs.iter().filter(|s| s.total() <= 1000).take(40) {
            assert_eq!(s.pad_b().len(), s.total());
            assert_eq!(s.eq_row_e().len(), s.m_rows);
            let f = s.serial();
            assert_eq!(f.len(), s.pad_cols);
            if s.eq_row == Fill::Zero || s.pad == Fill::Zero {
                assert!(f.iter().all(|x| *x == e_of([0, 0])), "{s:?}");
            }
        }
        // a hand check: eq = (1, 0), pad rows (3, 4), (5, 6) -> (3, 4)
        let h = CombineSpec { m_rows: 2, pad_cols: 2, pad: Fill::Const(3), eq_row: Fill::OneAtFirst, seed: 1 };
        let f = h.serial();
        let e0 = h.eq_row_e()[0];
        assert!(f.iter().all(|x| *x == e0 * E::new(b_of(3), b_of(0))));
    }

    #[test]
    fn mask_axes_and_pin_asserts() {
        let c = cases();
        let ms: Vec<&MaskSpec> = c.iter().filter_map(|x| if let Kind::Mask(s) = &x.kind { Some(s) } else { None }).collect();
        for m in [2usize, 4, 1 << 10, 1 << 17] {
            assert!(ms.iter().any(|s| s.m == m && s.pad_cols == 1), "m {m} pad 1");
            assert!(ms.iter().any(|s| s.m == m && s.pad_cols == m / 2), "m {m} pad m/2");
        }
        assert!(ms.iter().all(|s| s.passes_pin_asserts() && s.n_enc() == 2 * s.m && s.pad_cols <= (s.m / 2).max(1)));
        for f in [Fill::Zero, Fill::PMinus1, Fill::C1Zero, Fill::C0Zero] {
            assert!(ms.iter().any(|s| s.real == f || s.pad == f), "{f:?}");
        }
        // the pin asserts are what excludes an all-zero pad block
        assert!(!MaskSpec { m: 4, pad_cols: 2, real: Fill::Rand, pad: Fill::Zero, seed: 1 }.passes_pin_asserts());
        assert!(!MaskSpec { m: 4, pad_cols: 0, real: Fill::Zero, pad: Fill::Zero, seed: 1 }.passes_pin_asserts());
        assert_eq!(ms[0].r().len(), ms[0].m + ms[0].pad_cols);
    }

    #[test]
    fn causal_axes_and_the_pin_oracle() {
        use zkml_reduction::resident::attn::sound::causal_mask_mle;
        let c = cases();
        let cs: Vec<&CausalSpec> = c.iter().filter_map(|x| if let Kind::Causal(s) = &x.kind { Some(s) } else { None }).collect();
        for ns in [0usize, 1, 7, 12, 20] {
            assert!(cs.iter().any(|s| s.ns == ns && s.bad_len.is_none()), "ns {ns}");
        }
        for k in [CoordKind::Zero, CoordKind::One, CoordKind::PMinus1, CoordKind::Rand] {
            assert!(cs.iter().any(|s| s.coord == k));
        }
        assert!(cs.iter().any(|s| s.expect_none()));
        let mut seen = std::collections::HashSet::new();
        for s in &cs {
            let p = s.point();
            assert_eq!(p.len() == 2 * s.ns, !s.expect_none(), "{s:?}");
            if !s.expect_none() {
                // the pin accepts every valid case
                let v = causal_mask_mle(s.ns, &p);
                seen.insert(raw_e(v));
            }
        }
        assert!(seen.len() > 10, "the cases reach many distinct values: {}", seen.len());
        // ns = 0 is the empty sum: zero
        assert_eq!(raw_e(causal_mask_mle(0, &[])), [0, 0]);
    }
}
