//! Default flags for shared proof operations used by the CPU training experiments.
//!
//! The environment resolver in zkml-reduction lets explicit settings override
//! these defaults. The maintenance flag table is checked against this bundle.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// Use the individual flag defaults.
    #[default]
    Open,
    /// Enable the committed and hiding options used in private-weight experiments.
    PrivateWeights,
}

impl Profile {
    pub const ALL: [Self; 2] = [Self::Open, Self::PrivateWeights];

    pub fn name(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::PrivateWeights => "private-weights",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim() {
            "open" => Some(Self::Open),
            "private-weights" => Some(Self::PrivateWeights),
            _ => None,
        }
    }

    pub fn defaults(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Open => &[],
            Self::PrivateWeights => &[
                ("ZKML_COMMITTED_CAST", "2"),
                ("ZKML_COMMITTED_WIDE_EXP", "1"),
                ("ZKML_COMMITTED_REQUANT", "1"),
                ("ZKML_COMMITTED_MLP_LOOKUP", "2"),
                ("ZKML_COMMITTED_MLP_H", "1"),
                ("ZKML_COMMITTED_BF16", "1"),
                ("ZKML_CAST_FTREE", "1"),
                ("ZKML_REQUANT_FTREE", "1"),
                ("ZKML_WEXP_FTREE", "1"),
                ("ZKML_WEXP_SHARED_ALPHA", "1"),
                ("ZKML_WEXP_FUSED", "1"),
            ],
        }
    }

    pub fn default_for(self, name: &str) -> &'static str {
        self.defaults().iter().find(|(key, _)| *key == name).map(|(_, value)| *value).unwrap_or("")
    }

    pub fn bundle_vars() -> impl Iterator<Item = &'static str> {
        Self::PrivateWeights.defaults().iter().map(|(name, _)| *name)
    }
}

/// Interpret zero or an empty string as an unset profile selection.
pub fn normalised(value: &str) -> &str {
    let value = value.trim();
    if value == "0" { "" } else { value }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_profile_names_itself_and_parses_back() {
        for profile in Profile::ALL {
            assert_eq!(Profile::from_name(profile.name()), Some(profile));
        }
        for invalid in ["weights", "1", "", "private-prompt", "private-prompt-open"] {
            assert_eq!(Profile::from_name(invalid), None);
        }
    }

    #[test]
    fn the_bundles_nest_so_the_union_is_the_last_one() {
        assert!(Profile::Open.defaults().is_empty());
        for profile in Profile::ALL {
            for (name, _) in profile.defaults() {
                assert!(Profile::bundle_vars().any(|candidate| candidate == *name));
            }
        }
    }

    #[test]
    fn the_private_weights_bundle_sets_fused_openings() {
        assert_eq!(Profile::Open.default_for("ZKML_WEXP_FUSED"), "");
        let profile = Profile::PrivateWeights;
        assert_eq!(profile.default_for("ZKML_WEXP_FUSED"), "1");
        assert_eq!(profile.default_for("ZKML_COMMITTED_WIDE_EXP"), "1");
    }

    #[test]
    fn zero_and_empty_are_one_setting() {
        assert_eq!(normalised("0"), "");
        assert_eq!(normalised(" "), "");
        assert_eq!(normalised(" 1 "), "1");
    }
}
