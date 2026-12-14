//! LogUp* rows of the cast (1.5.4, 1.6.4 C7) and the shared tagged range
//! table of a layer (1.5.5). Base-field values: an `E`-valued pushforward
//! is the same map applied to each coordinate.

use super::{add_mod, inv_mod, mul_mod, sub_mod, to_field, CodeTable, RT};
use std::collections::BTreeMap;

/// One table-side row on index `c`: the 5 public columns as field elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlphabetRow {
    pub code: u32,
    pub l: u64,
    pub h: u64,
    pub sp: u64,
    pub sn: u64,
    pub val: u64,
}

/// Every code `0 .. rows-1`, columns by the centred map (9.1).
pub fn alphabet_rows(t: &dyn CodeTable) -> Vec<AlphabetRow> {
    let f = |x: i64| to_field(x as i128);
    t.table_rows()
        .iter()
        .enumerate()
        .map(|(c, r)| AlphabetRow {
            code: c as u32,
            l: f(r.lo),
            h: f(r.hi),
            sp: r.sp as u64,
            sn: r.sn as u64,
            val: f(r.val),
        })
        .collect()
}

/// The 5 columns of the table side, in LS claim order `L, H, SP, SN, VAL`.
pub fn alphabet_columns(rows: &[AlphabetRow]) -> [Vec<u64>; 5] {
    let col = |g: fn(&AlphabetRow) -> u64| rows.iter().map(g).collect::<Vec<_>>();
    [col(|r| r.l), col(|r| r.h), col(|r| r.sp), col(|r| r.sn), col(|r| r.val)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsRefuse {
    /// `I(x) >= 2^m`: the index is outside the table.
    IndexOutOfTable,
    LengthMismatch,
    /// A leaf denominator `gamma - I(x)` or `gamma - j` is zero.
    ZeroDenominator,
}

/// `Y[j] = sum_{x : I(x) = j} weight(x)` over `m` table entries.
pub fn pushforward(index: &[u32], weight: &[u64], m: usize) -> Result<Vec<u64>, LsRefuse> {
    if index.len() != weight.len() {
        return Err(LsRefuse::LengthMismatch);
    }
    let mut y = vec![0u64; m];
    for (&i, &wt) in index.iter().zip(weight) {
        let slot = y.get_mut(i as usize).ok_or(LsRefuse::IndexOutOfTable)?;
        *slot = add_mod(*slot, wt);
    }
    Ok(y)
}

/// Multiplicities: the pushforward of all ones.
pub fn multiplicities(index: &[u32], m: usize) -> Result<Vec<u64>, LsRefuse> {
    pushforward(index, &vec![1; index.len()], m)
}

/// `eq(r, x)` for every `x`, variable 0 = the lowest index bit (9.1).
pub fn eq_weights(r: &[u64]) -> Vec<u64> {
    let mut e = vec![1u64];
    for (i, &ri) in r.iter().enumerate() {
        let mut next = vec![0u64; e.len() * 2];
        for (x, &v) in e.iter().enumerate() {
            next[x] = mul_mod(v, sub_mod(1, ri));
            next[x | (1 << i)] = mul_mod(v, ri);
        }
        e = next;
    }
    e
}

/// `sum_i p_i / q_i` as one fraction `(P, Q)`; refuses a zero `q_i`.
pub fn fraction_sum(leaves: &[(u64, u64)]) -> Result<(u64, u64), LsRefuse> {
    let mut acc = (0u64, 1u64);
    for &(p, q) in leaves {
        if q == 0 {
            return Err(LsRefuse::ZeroDenominator);
        }
        acc = (add_mod(mul_mod(acc.0, q), mul_mod(p, acc.1)), mul_mod(acc.1, q));
    }
    Ok(acc)
}

/// Witness leaves `(weight(x), gamma - I(x))`.
pub fn witness_leaves(index: &[u32], weight: &[u64], gamma: u64) -> Vec<(u64, u64)> {
    index.iter().zip(weight).map(|(&i, &w)| (w, sub_mod(gamma, i as u64))).collect()
}

/// Table leaves `(Y[j], gamma - j)`.
pub fn table_leaves(y: &[u64], gamma: u64) -> Vec<(u64, u64)> {
    y.iter().enumerate().map(|(j, &v)| (v, sub_mod(gamma, j as u64))).collect()
}

/// The rational identity of one repetition (1.5.4 step 4).
pub fn ls_identity(index: &[u32], weight: &[u64], y: &[u64], gamma: u64) -> Result<bool, LsRefuse> {
    let (pw, qw) = fraction_sum(&witness_leaves(index, weight, gamma))?;
    let (pt, qt) = fraction_sum(&table_leaves(y, gamma))?;
    Ok(mul_mod(pw, qt) == mul_mod(pt, qw))
}

/// `<T, Y>` (1.5.4 step 5).
pub fn inner(t: &[u64], y: &[u64]) -> u64 {
    assert_eq!(t.len(), y.len());
    t.iter().zip(y).fold(0, |a, (&x, &v)| add_mod(a, mul_mod(x, v)))
}

pub fn fraction_value(pq: (u64, u64)) -> u64 {
    mul_mod(pq.0, inv_mod(pq.1))
}

// ---------------------------------------------------------------------------
// Range table T_R (1.5.5).

/// Region 1 of `T_R`: widths `< RT`, sorted descending, each at an
/// offset aligned to `2^b`, the first at `2^RT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RangeLayout {
    pub widths: Vec<u32>,
    pub offsets: Vec<u64>,
}

pub const RANGE_ENTRIES: u64 = 1 << (RT + 1);

impl RangeLayout {
    /// `W'`: the layer's leg widths below `RT`; `RT` itself is region 0.
    pub fn new(widths: &[u32]) -> RangeLayout {
        let mut w: Vec<u32> = widths.iter().copied().filter(|&b| b < RT).collect();
        assert!(w.iter().all(|&b| b >= 1), "a width of 0 bits has no range tree");
        w.sort_unstable_by(|a, b| b.cmp(a));
        w.dedup();
        let mut off = 1u64 << RT;
        let mut offsets = Vec::with_capacity(w.len());
        for &b in &w {
            off = off.div_ceil(1 << b) << b;
            offsets.push(off);
            off += 1 << b;
        }
        assert!(off <= RANGE_ENTRIES, "region 1 overflows 2^(RT+1)");
        RangeLayout { widths: w, offsets }
    }

    /// Entry `j` as `(value, tag)`; the field entry is `value + mu * tag`.
    pub fn entry(&self, j: u64) -> (u64, u32) {
        assert!(j < RANGE_ENTRIES);
        if j < 1 << RT {
            return (j, RT);
        }
        for (&b, &o) in self.widths.iter().zip(&self.offsets) {
            if (o..o + (1 << b)).contains(&j) {
                return (j - o, b);
            }
        }
        (0, RT)
    }

    /// Where a leaf `(value, tag)` is counted in `M_R`; `(0, RT)` is entry 0.
    pub fn slot(&self, value: u64, tag: u32) -> Option<u64> {
        if tag == RT {
            return (value < 1 << RT).then_some(value);
        }
        let i = self.widths.iter().position(|&b| b == tag)?;
        (value < 1 << tag).then(|| self.offsets[i] + value)
    }

    /// `M_R` as a sparse map; None if a leaf is outside its range or tag.
    pub fn multiplicities(&self, leaves: &[(u64, u32)]) -> Option<BTreeMap<u64, u64>> {
        let mut m = BTreeMap::new();
        for &(v, b) in leaves {
            *m.entry(self.slot(v, b)?).or_insert(0) += 1;
        }
        Some(m)
    }
}
