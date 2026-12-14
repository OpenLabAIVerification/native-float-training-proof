//! C2' slot map of the full layer (spec v1.3.2 10.7, C3 S2a): every committed
//! column is its own aligned sub-cube slot, in decreasing size, with no gap,
//! no zero slot and no stack padding, in 3 commitments: main (phase 1), cast
//! `Y` (X1) and exp `Y` (X3). Both sides derive it from the statement.

use crate::fasr_next::cast_exact::{CommitId, LayerStmt};

/// 1 column of a stack: `(id, slot)` as in the stack's slot bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColSlot {
    pub id: CommitId,
    pub slot: usize,
    pub log_size: u32,
    pub offset: u64,
}

/// The slots of 1 commitment and its cell count `2^log_n` (rounded up).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commitment {
    pub slots: Vec<ColSlot>,
    pub cells: u64,
    pub log_n: u32,
}

impl Commitment {
    fn pack(mut cols: Vec<(CommitId, usize, u32)>) -> Commitment {
        // Stable: equal sizes keep the statement's order.
        cols.sort_by(|a, b| b.2.cmp(&a.2));
        let mut off = 0u64;
        let slots = cols
            .into_iter()
            .map(|(id, slot, log_size)| {
                let s = ColSlot { id, slot, log_size, offset: off };
                off += 1u64 << log_size;
                s
            })
            .collect();
        Commitment { slots, cells: off, log_n: off.max(1).next_power_of_two().trailing_zeros() }
    }

    /// The slot of column `slot` of stack `id`.
    pub fn find(&self, id: CommitId, slot: usize) -> Option<&ColSlot> {
        self.slots.iter().find(|s| s.id == id && s.slot == slot)
    }
}

/// The 3 commitments of 1 layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerMap {
    pub main: Commitment,
    pub cast_y: Commitment,
    pub exp_y: Commitment,
}

/// The map of `st` at challenge degree `k` (1 repetition: C2' runs at k = 3).
pub fn layer_map(st: &LayerStmt, k: usize) -> LayerMap {
    let (mut main, mut cy, mut ey) = (Vec::new(), Vec::new(), Vec::new());
    for b in st.slot_budgets(k, 1) {
        let c = (b.id, b.slot, b.n_s as u32);
        match b.id {
            CommitId::Y(_) => cy.push(c),
            CommitId::YLo | CommitId::YHi => ey.push(c),
            _ => main.push(c),
        }
    }
    LayerMap { main: Commitment::pack(main), cast_y: Commitment::pack(cy), exp_y: Commitment::pack(ey) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(c: &Commitment) {
        let mut end = 0u64;
        let mut last = u32::MAX;
        for s in &c.slots {
            assert_eq!(s.offset % (1u64 << s.log_size), 0, "aligned: {s:?}");
            assert_eq!(s.offset, end, "no gap: {s:?}");
            assert!(s.log_size <= last, "decreasing size: {s:?}");
            last = s.log_size;
            end = s.offset + (1u64 << s.log_size);
        }
        assert_eq!(end, c.cells);
        assert!(c.cells <= 1u64 << c.log_n && (c.log_n == 0 || c.cells > 1u64 << (c.log_n - 1)));
        let mut keys: Vec<(CommitId, usize)> = c.slots.iter().map(|s| (s.id, s.slot)).collect();
        let n = keys.len();
        keys.sort_by_key(|x| format!("{x:?}"));
        keys.dedup();
        assert_eq!(keys.len(), n, "each column once");
    }

    #[test]
    fn packing_is_aligned_gapless_and_decreasing() {
        let cols = vec![
            (CommitId::Mr, 0, 3),
            (CommitId::CastStack(0), 0, 5),
            (CommitId::CastStack(0), 1, 5),
            (CommitId::Smax, 0, 4),
            (CommitId::Code(8), 0, 8),
        ];
        let c = Commitment::pack(cols);
        check(&c);
        assert_eq!(c.cells, 256 + 32 + 32 + 16 + 8);
        assert_eq!(c.log_n, 9);
        assert_eq!(c.find(CommitId::CastStack(0), 1).map(|s| s.offset), Some(288));
        assert_eq!(c.find(CommitId::Mr, 0).map(|s| s.offset), Some(336));
        assert!(c.find(CommitId::Mr, 1).is_none());
    }
}
