//! Process-wide resolution for the CPU training experiments' proof settings.
//!
//! The profile is resolved on first use and shared across workers. An explicit
//! per-flag environment setting takes precedence over the profile default.

use zkml_verifier::profile::{normalised, Profile};

/// The knob. Class `S` in FLAGS.md: a wrong profile changes WHAT IS PROVEN, in
/// the most direct sense available — it decides which reveal families are
/// committed and which commitments hide.
pub const PROFILE_VAR: &str = "ZKML_PRIVACY_PROFILE";

/// Resolved ONCE. See the module docs' rayon paragraph.
static ACTIVE: std::sync::OnceLock<Profile> = std::sync::OnceLock::new();

/// **THE ACTIVE PROFILE**, resolving it from the environment on first call.
///
/// **Panics on an unrecognised value**, the same call every other `S`-class
/// reader in this tree makes: silently reading `ZKML_PRIVACY_PROFILE=privte`
/// as `open` would ship an open-weights proof for a run someone asked to be
/// private, which is the failure this module exists to remove.
pub fn active() -> Profile {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(p) = ProfileOverride::get() {
        return p;
    }
    *ACTIVE.get_or_init(from_env)
}

fn from_env() -> Profile {
    match std::env::var(PROFILE_VAR) {
        Err(_) => Profile::Open,
        Ok(v) if normalised(&v).is_empty() => Profile::Open,
        Ok(v) => Profile::from_name(&v).unwrap_or_else(|| {
            panic!(
                "{PROFILE_VAR}={v:?} is not a known profile (expected one of {}). Refused \
                 rather than defaulted: a typo here would silently ship an OPEN proof for a \
                 run you asked to be private.",
                Profile::ALL.map(Profile::name).join(", ")
            )
        }),
    }
}

/// Read an explicit environment setting, then the active profile default.
pub fn var(name: &str) -> Result<String, std::env::VarError> {
    match std::env::var(name) {
        Ok(v) => Ok(v),
        Err(e) => match active().default_for(name) {
            "" => Err(e),
            d => Ok(d.to_string()),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static PROFILE_OVERRIDE: std::cell::Cell<Option<Profile>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`active`]. RAII, and thread-local
/// for exactly the reason [`crate::committed_requant::CommittedRequantOverride`]
/// records: the suite runs in parallel and `ACTIVE` is process-global, so a
/// profile set by one test would decide what another test proves.
///
/// It sits IN FRONT of the `OnceLock`, so a test may drive both arms in one
/// process; the six per-flag overrides still sit in front of THIS, which is
/// what lets a test pin one family while the profile supplies the rest.
#[cfg(any(test, feature = "test-support"))]
pub struct ProfileOverride(Option<Profile>);

#[cfg(any(test, feature = "test-support"))]
impl ProfileOverride {
    pub fn on(p: Profile) -> Self {
        ProfileOverride(PROFILE_OVERRIDE.with(|c| c.replace(Some(p))))
    }
    pub(crate) fn get() -> Option<Profile> {
        PROFILE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for ProfileOverride {
    fn drop(&mut self) {
        PROFILE_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **THE PROFILE REACHES EVERY READER**, and that is the whole claim of this
    /// module. Nine flags, one knob, checked through the public readers rather
    /// than through [`var`] — a test of the shim alone would pass while a reader
    /// still read its own `std::env::var`.
    #[test]
    fn a_profile_drives_every_reader() {
        {
            let _p = ProfileOverride::on(Profile::Open);
            assert_eq!(crate::cast::committed_cast_version(), 0);
            assert!(!crate::cast::committed_bf16_on());
            assert!(!crate::committed_wide_exp::committed_wide_exp_on());
            assert!(!crate::committed_requant::committed_requant_on());
            assert!(!crate::committed_requant::requant_ftree_on());
            assert!(!crate::committed_cast_lean::cast_ftree_on());
            assert!(!crate::committed_wide_exp::wexp_ftree_on());
            assert!(!crate::committed_wide_exp::wexp_fused_on());
            assert_eq!(crate::resident::mlp::sound::committed_mlp_lookup_version(), 0);
            assert!(!crate::resident::mlp::sound::committed_mlp_h_on());
        }
        {
            let _p = ProfileOverride::on(Profile::PrivateWeights);
            assert_eq!(crate::cast::committed_cast_version(), 2);
            assert!(crate::cast::committed_bf16_on());
            assert!(crate::committed_wide_exp::committed_wide_exp_on());
            assert!(crate::committed_requant::committed_requant_on());
            assert!(crate::committed_requant::requant_ftree_on());
            assert!(crate::committed_cast_lean::cast_ftree_on());
            assert!(crate::committed_wide_exp::wexp_ftree_on());
            assert!(crate::committed_wide_exp::wexp_fused_on());
            assert_eq!(crate::resident::mlp::sound::committed_mlp_lookup_version(), 2);
            assert!(crate::resident::mlp::sound::committed_mlp_h_on());
        }
    }

    /// A per-flag override still wins over the profile — measurement needs it.
    #[test]
    fn an_individual_override_beats_the_profile() {
        let _p = ProfileOverride::on(Profile::PrivateWeights);
        let _f = crate::committed_requant::RequantFtreeOverride::on(false);
        assert!(!crate::committed_requant::requant_ftree_on(), "the per-flag guard wins");
        assert!(crate::committed_requant::committed_requant_on(), "and moves nothing else");
    }

    /// `open` adds NOTHING: the bundle is empty, so [`var`] is `std::env::var`.
    #[test]
    fn the_open_profile_is_the_environment_unchanged() {
        let _p = ProfileOverride::on(Profile::Open);
        for n in Profile::bundle_vars() {
            assert_eq!(var(n).ok(), std::env::var(n).ok(), "{n}");
        }
    }

    /// **FLAGS.md's PROFILES TABLE IS THE BUNDLE.** Same gate shape as
    /// `runtime::tests::every_s_and_c_flag_has_a_row_in_flags_md`: a table a
    /// human reads and a table the code obeys must not be two tables.
    ///
    /// Parses the rows of the `## PROFILES` section — `| flag |` then one
    /// column per [`Profile::ALL`], in that order — and requires each cell to be
    /// the bundle's value (or the em-dash for "not set").
    #[test]
    fn the_flags_md_profile_table_matches_the_bundle() {
        let root = crate::tcb_scan::workspace_root();
        let text = std::fs::read_to_string(root.join("docs/maintenance/FLAGS.md"))
            .expect("docs/maintenance/FLAGS.md");
        let body = text.split("## PROFILES").nth(1).expect(
            "FLAGS.md must carry a `## PROFILES` section — it is the human copy of \
             `Profile::defaults`, and this gate is what keeps the two equal",
        );
        let mut seen = 0usize;
        for line in body.lines().take_while(|l| !l.starts_with("## ")) {
            let c: Vec<&str> = line.trim().trim_matches('|').split('|').map(str::trim).collect();
            // One name column plus one per supported profile.
            if c.len() != 1 + Profile::ALL.len() {
                continue;
            }
            let name = c[0].trim_matches('`');
            if !Profile::bundle_vars().any(|n| n == name) {
                continue;
            }
            seen += 1;
            for (p, cell) in Profile::ALL.iter().zip(&c[1..]) {
                let want = p.default_for(name);
                let got = cell.trim_matches('`');
                let got = if got == "—" { "" } else { got };
                assert_eq!(
                    got,
                    want,
                    "FLAGS.md `## PROFILES` says `{name}` is {cell:?} under `{}`, the bundle \
                     says {want:?}. `Profile::defaults` is the source of truth; fix the doc.",
                    p.name()
                );
            }
        }
        assert_eq!(
            seen,
            Profile::bundle_vars().count(),
            "FLAGS.md's `## PROFILES` table has {seen} of the bundle's {} flag rows",
            Profile::bundle_vars().count()
        );
    }

    /// Shared proof readers use the resolver so profile defaults reach them.
    #[test]
    fn every_bundle_flag_is_read_through_the_profile_shim() {
        let root = crate::tcb_scan::workspace_root();
        let names: Vec<_> = Profile::bundle_vars().collect();
        let mut offences: Vec<String> = Vec::new();
        for f in crate::tcb_scan::workspace_rust_files() {
            let Ok(text) = std::fs::read_to_string(&f) else { continue };
            // This module is the ONE resolution point; it is supposed to
            // call `std::env::var`.
            if f.ends_with("privacy_profile.rs") {
                continue;
            }
            for (i, line) in text.lines().enumerate() {
                if crate::tcb_scan::is_comment(line) {
                    continue;
                }
                for n in &names {
                    if line.contains(&format!("env::var(\"{n}\")"))
                        || line.contains(&format!("env::var_os(\"{n}\")"))
                    {
                        offences.push(format!(
                            "  {}:{} reads {n} straight from the environment",
                            f.strip_prefix(&root).unwrap_or(&f).display(),
                            i + 1
                        ));
                    }
                }
            }
        }
        assert!(
            offences.is_empty(),
            "A PROFILE CANNOT REACH THESE READERS:\n{}\n\nUse \
             `zkml_reduction::privacy_profile::var` — it is signature-compatible with \
             `std::env::var`, so the conversion is one token, and without it the flag's line in \
             `Profile::defaults` sets a default nobody reads.",
            offences.join("\n")
        );
    }
}
