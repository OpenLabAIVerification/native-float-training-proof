//! Test switches of `p2dev.rs` (P2A). A non-test build has `on` = false and nothing sets a switch: the file holds no
//! secret, no kernel and no prover state. The mutants plant one fault into the real path so a test can show that its check
//! fails on it. A thread-local, so parallel tests do not see each other.

/// No mutant.
pub(crate) const NONE: u8 = 0;
/// A private profile may fall back to the host columns after a twin refusal.
pub(crate) const PRIVATE_FALLBACK: u8 = 1;
/// The lift table of `build_cast` is empty (a tree that ships a row for ZKML_P2GPU still refuses in this test).
pub(crate) const LIFT_EMPTY: u8 = 2;
/// Positive control: ignore a failed device scrub in `on_scrub_result`.
pub(crate) const SILENT_SCRUB_FAIL: u8 = 3;

#[cfg(test)]
thread_local! { static M: std::cell::Cell<u8> = const { std::cell::Cell::new(NONE) }; }

#[cfg(test)]
pub(crate) struct Guard(u8);

#[cfg(test)]
pub(crate) fn set(m: u8) -> Guard {
    Guard(M.with(|c| c.replace(m)))
}

#[cfg(test)]
impl Drop for Guard {
    fn drop(&mut self) {
        M.with(|c| c.set(self.0));
    }
}

/// Is mutant `m` on (always false outside tests)?
#[cfg(test)]
pub(crate) fn on(m: u8) -> bool {
    M.with(|c| c.get() == m)
}

#[cfg(not(test))]
pub(crate) fn on(_m: u8) -> bool {
    false
}

/// The lift table that `build_cast` reads: the real one; a test may force it empty.
pub(crate) fn lift_table(real: &'static [(&'static str, &'static str, &'static str)]) -> &'static [(&'static str, &'static str, &'static str)] {
    if on(LIFT_EMPTY) { &[] } else { real }
}
