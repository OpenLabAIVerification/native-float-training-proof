//! The ~64 scalar words of a layer call: one device array, one D2H at finish.
//!
//! Ranges: A 0..28, M 28..60, H 60..64. A half writes its own words from
//! kernels (device fracs, F, bit counts, budgets) and reads nothing back
//! inside the layer.

pub const N_WORDS: usize = 64;
pub const A_BASE: u8 = 0;
pub const M_BASE: u8 = 28;
pub const H_BASE: u8 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarId(pub u8);

impl ScalarId {
    pub const fn a(i: u8) -> ScalarId {
        ScalarId(A_BASE + i)
    }
    pub const fn m(i: u8) -> ScalarId {
        ScalarId(M_BASE + i)
    }
    pub const fn h(i: u8) -> ScalarId {
        ScalarId(H_BASE + i)
    }
    /// Byte offset of the word in the device array.
    pub const fn byte_off(self) -> usize {
        8 * self.0 as usize
    }
    pub fn in_a(self) -> bool {
        self.0 < M_BASE
    }
    pub fn in_m(self) -> bool {
        (M_BASE..H_BASE).contains(&self.0)
    }
}

/// Host copy after the layer-end read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarWords(pub [u64; N_WORDS]);

impl Default for ScalarWords {
    fn default() -> Self {
        ScalarWords([0; N_WORDS])
    }
}

impl ScalarWords {
    pub fn get(&self, id: ScalarId) -> u64 {
        self.0[id.0 as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranges_are_disjoint() {
        assert!(ScalarId::a(27).in_a() && !ScalarId::a(27).in_m());
        assert!(ScalarId::m(0).in_m() && ScalarId::m(31).in_m());
        assert_eq!(ScalarId::h(3).0, 63);
        assert_eq!(ScalarId::m(1).byte_off(), 8 * 29);
    }
}
