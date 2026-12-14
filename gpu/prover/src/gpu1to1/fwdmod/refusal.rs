//! Refusal words: one `u32` device word per named site, read once per layer.
//!
//! A kernel that finds a bad value writes `failing index + 1` with
//! `atomicMin`-after-init or `atomicOr` (0 means fine). No kernel branches on
//! the word, and the host reads the whole array once at layer end (one D2H).
//! A site name is the refusal text, the same string the host reference prints.

use super::arena::Region;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site(pub u16);

/// The device array. `base` is a `U32` region of `n_sites` words, zeroed at
/// layer start by `LayerRun`.
#[derive(Clone, Copy, Debug)]
pub struct RefusalWords {
    pub base: Region,
    pub n_sites: usize,
}

impl RefusalWords {
    /// Device address of the word for `site`, for a kernel argument.
    pub fn slot(&self, site: Site) -> *mut u32 {
        (self.base.ptr + 4 * site.0 as usize) as *mut u32
    }
}

/// One fired site read back at layer end.
///
/// Public meaning: the site fired (`word != 0`). The value `failing index + 1`
/// is secret-derived under a hiding profile (GPURES R3-1), so the module runs
/// open profile only and consumers read `fired()`; a later 0-or-1 form of the
/// word keeps every caller correct.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fired {
    pub site: &'static str,
    /// `failing index + 1` as the kernel wrote it (open profile only).
    pub word: u32,
}

impl Fired {
    pub fn fired(&self) -> bool {
        self.word != 0
    }
}

/// Names the fired sites from the read-back words. Order is site order.
pub fn decode(names: &[&'static str], words: &[u32]) -> Vec<Fired> {
    names
        .iter()
        .zip(words)
        .filter(|(_, w)| **w != 0)
        .map(|(&site, &word)| Fired { site, word })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_names_only_fired_sites() {
        let f = decode(&["a", "b", "c"], &[0, 7, 0]);
        assert_eq!(f, vec![Fired { site: "b", word: 7 }]);
    }
}
