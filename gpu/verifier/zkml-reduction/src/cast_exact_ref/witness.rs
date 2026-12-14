//! Honest cast witness for one instance (1.6.3, 1.6.4, 9.1 limb and slot
//! orders): codes, LS values, legs, limb trees, stack slots, multiplicities.

use super::logup::multiplicities;
use super::{inv_mod, limb_split, limbs, mul_mod, row_legs, sub_mod, to_field, CodeTable, TableRow, RT, WB};

/// Finds the code of an integer w from the table's fibers alone.
pub struct Lookup {
    tight: Vec<(i128, i128, u32)>,
    sp: Option<(TableRow, u32)>,
    sn: Option<(TableRow, u32)>,
}

impl Lookup {
    pub fn new(t: &dyn CodeTable) -> Lookup {
        let (mut tight, mut sp, mut sn) = (Vec::new(), None, None);
        for (c, r) in t.table_rows().iter().enumerate() {
            match (r.sp, r.sn) {
                (1, 0) => sp = Some((*r, c as u32)),
                (0, 1) => sn = Some((*r, c as u32)),
                _ if !r.is_empty() => tight.push((r.lo as i128, r.hi as i128, c as u32)),
                _ => {}
            }
        }
        tight.sort_unstable();
        Lookup { tight, sp, sn }
    }

    pub fn code(&self, w: i128) -> Option<u32> {
        let i = self.tight.partition_point(|&(lo, _, _)| lo <= w);
        if i > 0 {
            let (lo, hi, c) = self.tight[i - 1];
            if lo <= w && w <= hi {
                return Some(c);
            }
        }
        [self.sp, self.sn].into_iter().flatten().find(|(r, _)| r.holds(w, WB)).map(|(_, c)| c)
    }
}

/// One range tree: limb `limb` of leg `leg` (1, 2, 3), its tag and values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LimbTree {
    pub leg: u8,
    pub limb: u32,
    pub tag: u32,
    pub committed: bool,
    pub values: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessRefuse {
    NotPowerOfTwo,
    /// No code of the table takes this w (e.g. `|w| > T` at a tight site).
    OutsideTable { x: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowReject {
    /// An LS value differs from the table row of the code.
    LsValue { x: usize },
    /// A committed limb is not below `2^RT`.
    Limb { x: usize, leg: u8, limb: u32 },
    /// The virtual top limb is not below `2^tag`.
    Top { x: usize, leg: u8 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CastWitness {
    pub committed_w: bool,
    pub saturable: bool,
    pub codes: Vec<u32>,
    /// `w(x)` as canonical field elements.
    pub w: Vec<u64>,
    /// LS values at `c(x)`: `L, H, SP, SN`.
    pub ls: [Vec<u64>; 4],
    /// `(g1, g2, g3)` per element (g3 is 0 at a tight site).
    pub legs: Vec<[u64; 3]>,
    /// Range trees in limb order: g1, g2, then g3 at a saturable site.
    pub trees: Vec<LimbTree>,
    /// Multiplicity of each code (pushforward of ones on `c`).
    pub mult: Vec<u64>,
}

/// `(leg, width)` of the legs a site range-checks (1.6.3).
pub fn leg_widths(t: &dyn CodeTable) -> Vec<(u8, u32)> {
    let mut v = vec![(1, t.leg_r()), (2, t.leg_r())];
    if t.is_saturable() {
        v.push((3, WB));
    }
    v
}

impl CastWitness {
    /// `w` holds the integers `wide(x) * 2^f`; `len(w)` is `2^n`.
    pub fn build(t: &dyn CodeTable, w: &[i128], committed_w: bool) -> Result<CastWitness, WitnessRefuse> {
        if !w.len().is_power_of_two() {
            return Err(WitnessRefuse::NotPowerOfTwo);
        }
        let look = Lookup::new(t);
        let rows = t.table_rows();
        let mut codes = Vec::with_capacity(w.len());
        for (x, &wi) in w.iter().enumerate() {
            codes.push(look.code(wi).ok_or(WitnessRefuse::OutsideTable { x })?);
        }
        let wf: Vec<u64> = w.iter().map(|&v| to_field(v)).collect();
        let ls_col = |g: fn(&TableRow) -> i128| -> Vec<u64> {
            codes.iter().map(|&c| to_field(g(&rows[c as usize]))).collect()
        };
        let ls = [
            ls_col(|r| r.lo as i128),
            ls_col(|r| r.hi as i128),
            ls_col(|r| r.sp as i128),
            ls_col(|r| r.sn as i128),
        ];
        let legs: Vec<[u64; 3]> = codes
            .iter()
            .zip(&wf)
            .map(|(&c, &v)| {
                let (a, b, g) = row_legs(&rows[c as usize], v);
                [a, b, g]
            })
            .collect();
        let mut trees = Vec::new();
        for (leg, b) in leg_widths(t) {
            let (k, _, top) = limbs(b);
            let split: Vec<Vec<u64>> = legs.iter().map(|g| limb_split(g[leg as usize - 1], b)).collect();
            for i in 0..k {
                let tag = if i + 1 == k { top } else { RT };
                let values = split.iter().map(|s| s[i as usize]).collect();
                trees.push(LimbTree { leg, limb: i, tag, committed: i + 1 < k, values });
            }
        }
        let mult = multiplicities(&codes, rows.len()).expect("codes index the table");
        Ok(CastWitness { committed_w, saturable: t.is_saturable(), codes, w: wf, ls, legs, trees, mult })
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    fn committed_trees(&self) -> impl Iterator<Item = &LimbTree> {
        self.trees.iter().filter(|t| t.committed)
    }

    /// Cast stack (9.1): `w` if committed, then the committed limbs of g1,
    /// g2, g3, then zero slots to `2^sigma`. None if it has no slot.
    pub fn stack(&self) -> Option<(u32, Vec<Vec<u64>>)> {
        let mut slots: Vec<Vec<u64>> = Vec::new();
        if self.committed_w {
            slots.push(self.w.clone());
        }
        slots.extend(self.committed_trees().map(|t| t.values.clone()));
        if slots.is_empty() {
            return None;
        }
        let sigma = slots.len().next_power_of_two().trailing_zeros();
        slots.resize(1 << sigma, vec![0; self.len()]);
        Some((sigma, slots))
    }

    /// DS atoms of element x in final order (1.6.4): `w, L, H`,
    /// `SP, SN` if saturable, then the committed limbs.
    pub fn atoms(&self, x: usize) -> Vec<u64> {
        let mut a = vec![self.w[x], self.ls[0][x], self.ls[1][x]];
        if self.saturable {
            a.extend([self.ls[2][x], self.ls[3][x]]);
        }
        a.extend(self.committed_trees().map(|t| t.values[x]));
        a
    }

    /// Every range leaf `(value, tag)` of the instance, tree by tree.
    pub fn range_leaves(&self) -> Vec<(u64, u32)> {
        self.trees.iter().flat_map(|t| t.values.iter().map(move |&v| (v, t.tag))).collect()
    }

    /// The per-element checks the argument proves, from `w`, the LS values
    /// and the committed limbs; the top limb is recomputed (1.5.5).
    pub fn check_rows(&self, t: &dyn CodeTable) -> Result<(), RowReject> {
        let rows = t.table_rows();
        for x in 0..self.len() {
            let r = rows[self.codes[x] as usize];
            let want = [r.lo as i128, r.hi as i128, r.sp as i128, r.sn as i128].map(to_field);
            if (0..4).any(|i| self.ls[i][x] != want[i]) {
                return Err(RowReject::LsValue { x });
            }
            let (g1, g2, g3) = row_legs(&r, self.w[x]);
            let g = [g1, g2, g3];
            for (leg, b) in leg_widths(t) {
                let (k, _, top) = limbs(b);
                let mut rest = g[leg as usize - 1];
                for tr in self.trees.iter().filter(|tr| tr.leg == leg && tr.committed) {
                    let l = tr.values[x];
                    if l >= 1 << RT {
                        return Err(RowReject::Limb { x, leg, limb: tr.limb });
                    }
                    rest = sub_mod(rest, mul_mod(l, 1u64 << (RT * tr.limb)));
                }
                let top_v = mul_mod(rest, inv_mod(1u64 << (RT * (k - 1))));
                if top_v >= 1u64 << top {
                    return Err(RowReject::Top { x, leg });
                }
            }
        }
        Ok(())
    }
}
