//! `ZKML_SELFCHECK`: whether the prover runs its own in-process verify.
//! Default ON. `oop` skips it and is legal only when the caller then runs an
//! out-of-process verify of the same tree (`run_row.sh` does).

/// What the prover does with its in-process self-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfCheckMode {
    /// Run the check; `verified` is its verdict (the default).
    On,
    /// Skip it; an out-of-process verify of the same tree must follow.
    SkippedOop,
}

/// Parse the knob value. Unset or `1` is `On`; `oop` is `SkippedOop`.
/// Every other value is a refusal: a bare `0` would skip the check with no
/// promise of a later verify.
pub fn parse(v: Option<&str>) -> Result<SelfCheckMode, String> {
    match v.map(str::trim) {
        None | Some("") | Some("1") => Ok(SelfCheckMode::On),
        Some("oop") => Ok(SelfCheckMode::SkippedOop),
        Some(o) => Err(format!(
            "ZKML_SELFCHECK={o:?} refused: use unset or 1 (check on) or oop (skip the \
             in-process check; an out-of-process verify of this tree must follow)"
        )),
    }
}

/// The mode of this process, read from the environment; refuses by name.
pub fn mode() -> SelfCheckMode {
    parse(std::env::var("ZKML_SELFCHECK").ok().as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_on() {
        assert_eq!(parse(None), Ok(SelfCheckMode::On));
        assert_eq!(parse(Some("")), Ok(SelfCheckMode::On));
        assert_eq!(parse(Some("1")), Ok(SelfCheckMode::On));
    }

    #[test]
    fn oop_skips_and_everything_else_is_refused() {
        assert_eq!(parse(Some("oop")), Ok(SelfCheckMode::SkippedOop));
        for bad in ["0", "off", "false", "OOP", "2"] {
            assert!(parse(Some(bad)).is_err(), "{bad} must be refused");
        }
    }
}
