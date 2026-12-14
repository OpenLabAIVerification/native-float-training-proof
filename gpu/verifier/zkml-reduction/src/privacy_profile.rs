//! **THE ONE RESOLUTION POINT** for [`Profile`] — `ZKML_PRIVACY_PROFILE`.
//!
//! [`zkml_verifier::profile`] holds the bundle table (the only copy) because
//! both sides need it and that crate's dependency table is enforced empty. This
//! module is the half that touches a PROCESS: it resolves which profile is
//! active, and it is what every `*_on()` / `*_version()` reader calls instead of
//! `std::env::var`.
//!
//! ```ignore
//! // before
//! match std::env::var("ZKML_COMMITTED_REQUANT") { … }
//! // after — one token, and the bundle reaches every reader at once
//! match crate::privacy_profile::var("ZKML_COMMITTED_REQUANT") { … }
//! ```
//!
//! The readers are otherwise untouched: same value parse, same panic on an
//! unknown value, same thread-local `*Override` RAII guard in front. A profile
//! supplies a DEFAULT; an explicitly set environment variable still wins, and a
//! test override still wins over both.
//!
//! # WHY IT IS `ZKML_PRIVACY_PROFILE` AND NOT `ZKML_PROFILE`
//!
//! `ZKML_PROFILE` IS TAKEN. It is the C-class boolean that switches on the leaf
//! profiler and the `eprintln` traces (`crate::profile::enabled`, FLAGS.md's
//! `C` table), it appears in `scripts/box_session_v2.sh`, `run_box_burst.sh`,
//! `scripts/wdown_residency_ab.sh` and in the provenance line of a dozen
//! measurements in `DISCHARGE_FLOOR.md`. Overloading it would mean
//! `ZKML_PROFILE=1` had two meanings — "profiler on" to one reader and "not a
//! profile name, panic" to another — which is incident 1 of FLAGS.md with the
//! polarity replaced by a namespace. Renaming the profiler's knob instead would
//! invalidate every log that names it. So the new knob gets a new name.
//!
//! # THE RAYON HAZARD, AND WHY THIS IS A `OnceLock`
//!
//! `ZKML_PCS_HIDE` was read by both sides from their own environment and by
//! worker threads from inside parallel regions; the lesson recorded on
//! `hash_pcs`'s docs, and in `requant_ftree_on`'s ("read ONCE, on the calling
//! thread, before any parallel work"), is that a per-thread answer to a
//! process-wide question is a flake and not a failure. So the profile resolves
//! **once, process-global**, into a `OnceLock`, and every later read is that
//! same value on every worker. The thread-local part is only the TEST override,
//! which is what the six existing `*Override` guards already are and for the
//! same reason — the suite runs in parallel and `set_var` is process-global.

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

/// **THE SHIM EVERY FLAG READER CALLS.** The environment first, the active
/// profile's bundle second, `NotPresent` third.
///
/// Signature-compatible with [`std::env::var`] on purpose: converting a reader
/// is one token, so there is no window in which half of them consult the
/// profile and half do not.
///
/// An EXPLICIT setting wins, because measurement needs it — every A/B in
/// `DISCHARGE_FLOOR.md` moves one family against a fixed rest — and because a
/// profile that could not be poked at is a profile nobody can price. What keeps
/// that honest is [`print_profile_line`]: a run whose effective bundle is not
/// exactly a named profile says so on its own stdout.
pub fn var(name: &str) -> Result<String, std::env::VarError> {
    match std::env::var(name) {
        Ok(v) => Ok(v),
        Err(e) if crate::skel::V3_REVEAL_FLAGS.contains(&name) && crate::skel::private_v4() => Err(e),
        Err(e) => match active().default_for(name) {
            "" => Err(e),
            d => Ok(d.to_string()),
        },
    }
}

/// **WHERE THE ENVIRONMENT DISAGREES WITH THE ACTIVE PROFILE**, one
/// `NAME=value (profile `p` wants X)` string per flag.
///
/// Empty means the effective bundle IS exactly the named profile. `0` and the
/// empty string are one setting ([`normalised`]), so `ZKML_COMMITTED_CAST=0`
/// under `open` is not an override — it is the profile, spelled out.
pub fn overrides() -> Vec<String> {
    let p = active();
    Profile::bundle_vars()
        .filter_map(|n| {
            let got = std::env::var(n).ok()?;
            let want = p.default_for(n);
            (normalised(&got) != normalised(want)).then(|| {
                format!(
                    "{n}={got} (`{}` wants {})",
                    p.name(),
                    if want.is_empty() { "<unset>" } else { want }
                )
            })
        })
        .collect()
}

/// **THE LOUD LINE.** One `[PROFILE]` line on stdout saying which module of the
/// stack this process is, and — when the effective bundle is not exactly a
/// named profile — every flag that disagrees with it.
///
/// On stdout and not stderr because it belongs next to the verdict in the text
/// an operator pastes into a report, which is the same argument
/// `zkml_verify_file`'s "VERIFIED (UNBOUND)" line carries.
///
/// **It also carries the PARKED notice for `private-prompt-open`**, on every
/// entrypoint rather than only in `scripts/chat_prove.sh`, because the name is
/// the claim and a profile whose name over-promises must say so wherever it is
/// printed — prover, expectation writer and AUDITOR alike. The script's
/// `ACK_PROMPT_NOT_PRIVATE` refusal is the demo's door; this is the label on
/// the bottle.
pub fn print_profile_line() {
    if active() == Profile::PrivatePromptOpen {
        println!(
            "[PARKED] `private-prompt-open` DOES NOT HIDE THE PROMPT. The suffix tie's \
             `x0_at` is the MLE of the WHOLE `x0` in the clear and the weights are open, so \
             a verifier recovers the prompt at ~8.5 bits/token — EXECUTED, not argued. \
             Soundness is CLEAN. docs/findings/suffix-gather-increments-4-5-2026-09-23.md §3.2"
        );
    }
    let ov = overrides();
    if ov.is_empty() {
        println!("[PROFILE] {}", active().name());
    } else {
        println!(
            "[PROFILE] {} + overrides: {} — THIS IS NOT A NAMED PROFILE. The bundle was \
             changed by hand, so this run's cost and its privacy are both off the profile's \
             table; quote it as `{} + <the overrides>` and never as `{}`.",
            active().name(),
            ov.join(", "),
            active().name(),
            active().name()
        );
    }
}

/// **THE AUDITOR'S DOOR: TAKE THE PROFILE FROM THE EXPECTATION FILE.**
///
/// Which profile a proof is checked under must not be shell hygiene. The
/// expectation carries it ([`zkml_verifier::expectation::ModelExpectation::
/// profile`]), the auditor obtained that file independently of the prover, and
/// so **the file wins over the shell** — but a shell that DISAGREES is refused
/// by name rather than overruled in silence, because an auditor who believes it
/// is checking a closed-weights proof and is not has been told nothing.
///
/// Must be called before any [`var`] read. `Err` is a configuration error (the
/// caller exits 2), never a verdict about the proof.
pub fn adopt(p: Profile) -> Result<(), String> {
    // **AND THE FILE WINS OVER THE WHOLE BUNDLE, NOT JUST OVER ITS NAME.**
    //
    // RED TEAM 2026-09-16: until this clause, `adopt` compared `ZKML_PRIVACY_PROFILE`
    // and nothing else, so an auditor whose shell carried `ZKML_REQUANT_FTREE=0`
    // checked a `private-weights` expectation with one reveal family DOWNGRADED —
    // a different protocol from the one the file names — and was told about it
    // only by a `[PROFILE] … + overrides:` line on stdout, beside a VERIFIED
    // verdict. The arm screens fail closed against a prover who moves one family
    // alone; they cannot see an auditor who moves with it.
    //
    // SCOPED to names the adopted profile actually SETS, which is exactly
    // "`open` is unaffected": its bundle is empty, so a flag-driven `open` run —
    // every A/B in `DISCHARGE_FLOOR.md` — adopts as it always did. What is
    // refused is contradicting a value the file asked for.
    let downgraded: Vec<String> = Profile::bundle_vars()
        .filter_map(|n| {
            let want = p.default_for(n);
            if want.is_empty() {
                return None;
            }
            let got = std::env::var(n).ok()?;
            (normalised(&got) != normalised(want)).then(|| format!("{n}={got:?} (`{}` wants {want:?})", p.name()))
        })
        .collect();
    if !downgraded.is_empty() {
        return Err(format!(
            "the expectation file was produced under `{}`, and this shell contradicts its \
             bundle: {}. A profile is the whole bundle, not just its name — verifying here \
             would check a DIFFERENT protocol from the one the file asks for, and report it as \
             a verdict about the proof. Unset {} in this shell, or verify with the expectation \
             produced for the bundle you are running.",
            p.name(),
            downgraded.join(", "),
            downgraded
                .iter()
                .map(|d| d.split('=').next().unwrap_or(d))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Ok(v) = std::env::var(PROFILE_VAR) {
        if !normalised(&v).is_empty() && Profile::from_name(&v) != Some(p) {
            return Err(format!(
                "{PROFILE_VAR}={v:?} in this shell, but the expectation file was produced \
                 under `{}`. The file wins — it is the input you obtained independently of \
                 the prover — so a shell that disagrees is a configuration error and not a \
                 verdict: unset {PROFILE_VAR}, or set it to `{}`.",
                p.name(),
                p.name()
            ));
        }
    }
    match ACTIVE.set(p) {
        Ok(()) => Ok(()),
        // Already resolved. Equal is a no-op; unequal means a flag was read
        // before the expectation was, which is a bug in the caller's ordering
        // and not something to paper over.
        Err(_) if ACTIVE.get() == Some(&p) => Ok(()),
        Err(_) => Err(format!(
            "the profile was already resolved to `{}` before the expectation asked for `{}` — \
             a flag was read before the expectation file was. Adopt first.",
            ACTIVE.get().map(|q| q.name()).unwrap_or("?"),
            p.name()
        )),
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
        {
            let _p = ProfileOverride::on(Profile::PrivatePrompt);
            assert!(crate::committed_wide_exp::wexp_fused_on());
        }
        // `private-prompt-open`: every committed family ON — with public weights
        // each reveal is a function of the PROMPT — and only the weight pad off.
        {
            let _p = ProfileOverride::on(Profile::PrivatePromptOpen);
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
            assert_eq!(var("ZKML_HIDE").ok().as_deref(), Some("x0,activations"));
            assert_eq!(var("ZKML_PRIVATE_PROMPT").ok().as_deref(), Some("1"));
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
        let root = crate::tcb_scan::prover_crate().dir;
        let text = std::fs::read_to_string(root.join("FLAGS.md")).expect("FLAGS.md");
        let body = text.split("## PROFILES").nth(1).expect(
            "FLAGS.md must carry a `## PROFILES` section — it is the human copy of \
             `Profile::defaults`, and this gate is what keeps the two equal",
        );
        let mut seen = 0usize;
        for line in body.lines().take_while(|l| !l.starts_with("## ")) {
            let c: Vec<&str> = line.trim().trim_matches('|').split('|').map(str::trim).collect();
            // One name column plus one per profile. Derived, so a fifth profile
            // widens the parse with `Profile::ALL` and not by hand.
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

    /// The overrides scan reports a disagreement and stays quiet on an
    /// agreement — including the `0`-is-unset case, which is the one that would
    /// otherwise print a loud line about nothing.
    #[test]
    fn the_override_scan_normalises_zero() {
        let _p = ProfileOverride::on(Profile::Open);
        // The suite's own environment sets none of these, so `open` is clean.
        assert!(overrides().is_empty(), "{:?}", overrides());
        assert_eq!(normalised("0"), normalised(""));
    }

    // ---------------------------------------------------------------------
    // RED TEAM 2026-09-16 (`redteam-prompt-0916`)
    // ---------------------------------------------------------------------

    /// **A BUNDLE FLAG MUST BE READ THROUGH THE SHIM**, or the profile cannot
    /// reach it and the bundle line is decoration.
    ///
    /// EXECUTED: `committed_rowscale::committed_rowscale_on` and
    /// `zkml_proto::resident::embed_scatter_sound::private_prompt` both called
    /// `std::env::var` directly, so uncommenting their (already written) lines in
    /// [`Profile::defaults`] would have set a default nothing read — an operator
    /// asking for `private-prompt` would have got a public prompt and a clean
    /// `[PROFILE] private-prompt` line saying so was fine. Both now go through
    /// [`var`]; this is what stops the next one.
    ///
    /// The scan is over the two names as well as the shipped bundle, because
    /// they are the two `FLAGS.md` names its PROFILES section documents as
    /// PENDING — a name that is about to be bundled needs its reader converted
    /// BEFORE the bundle line, not after.
    #[test]
    fn every_bundle_flag_is_read_through_the_profile_shim() {
        let root = crate::tcb_scan::prover_crate().dir;
        // The shipped bundle, plus the two `FLAGS.md` PROFILES section names as
        // "commented out in `Profile::defaults`, so the merge is one uncomment".
        let mut names: Vec<&str> = Profile::bundle_vars().collect();
        names.extend(["ZKML_COMMITTED_ROWSCALE", "ZKML_PRIVATE_PROMPT"]);
        let mut offences: Vec<String> = Vec::new();
        for d in ["src", "../verifier/zkml-reduction/src", "../verifier/zkml-verifier/src", "examples", "tests"] {
            for f in crate::tcb_scan::rust_files(&root.join(d)) {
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

    /// **THE `private-prompt` PROFILE DOES NOT MAKE THE PROMPT PRIVATE** — LIVE.
    ///
    /// `ZKML_PRIVATE_PROMPT` (wire v20, `prompt-statement-0916` + `fold2-0916`)
    /// and `ZKML_COMMITTED_ROWSCALE` (`rowscale-range-0916`) have BOTH landed on
    /// this base, and both of their lines in [`Profile::defaults`] are still
    /// commented `// lands with branch X`. So an operator who sets
    /// `ZKML_PRIVACY_PROFILE=private-prompt` — the whole point of which is that
    /// they do not have to type nine flags correctly — gets:
    ///
    /// * a PUBLIC prompt: `SoundInferenceStatement::token_ids` spells it out, and
    ///   the proof proves "this prompt" rather than "some prompt";
    /// * the `(2L+1)·S` RMSNorm row scales in PLAINTEXT, i.e. channel (a) of
    ///   `docs/findings/private-prompt.md` — an exact per-position bucket oracle
    ///   on the token — wide open, which is the channel `ZKML_HIDE=weights,x0`
    ///   (which the bundle DOES set) was MEASURED not to close;
    ///
    /// and a `[PROFILE] private-prompt` line with no overrides, stating that the
    /// effective bundle IS exactly the named profile. The one consequence an
    /// auditor could check — `Profile::hiding` against the statement — agrees,
    /// because hiding is the half that did land.
    ///
    /// **FIX**: uncomment the three lines in `Profile::defaults` (two under
    /// `PrivatePrompt`, one under `PrivateWeights`), add the two rows to
    /// `FLAGS.md`'s `## PROFILES` table (`the_flags_md_profile_table_matches_the_bundle`
    /// requires them), and delete the two entries from
    /// `runtime::DOC_ONLY_ENV_VARS`, which is what their own text instructs. Not
    /// done here because it changes what every private-profile run PROVES, which
    /// is a product call and not a red-team one.
    #[test]
    fn the_private_prompt_profile_actually_asks_for_a_private_prompt() {
        assert_eq!(
            Profile::PrivatePrompt.default_for("ZKML_PRIVATE_PROMPT"),
            "1",
            "`private-prompt` must ask for the arm that takes the prompt out of the statement"
        );
        for p in [Profile::PrivateWeights, Profile::PrivatePrompt] {
            assert_eq!(
                p.default_for("ZKML_COMMITTED_ROWSCALE"),
                "1",
                "`{}` leaves the row scales — a per-token bucket oracle — on the wire",
                p.name()
            );
        }
    }

    /// **THE SHELL MAY NOT CONTRADICT THE FILE'S BUNDLE**, and `open` is
    /// untouched by that.
    ///
    /// The in-process half of the out-of-process gate
    /// `tests/out_of_process_verify.rs::
    /// the_auditors_shell_may_not_downgrade_the_expectations_bundle`: the
    /// predicate [`adopt`] applies, exercised without mutating the process
    /// environment (`set_var` is `unsafe` in edition 2024 and the suite is
    /// parallel). It is the same two lines `adopt` runs.
    #[test]
    fn a_shell_value_only_contradicts_a_name_the_profile_sets() {
        let disagrees = |p: Profile, n: &str, got: &str| {
            let want = p.default_for(n);
            !want.is_empty() && normalised(got) != normalised(want)
        };
        // `private-weights` asks for the fraction-tree arms; `0` contradicts it.
        assert!(disagrees(Profile::PrivateWeights, "ZKML_REQUANT_FTREE", "0"));
        assert!(disagrees(Profile::PrivateWeights, "ZKML_HIDE", "x0"));
        // …spelling out what the profile already wants is not a contradiction.
        assert!(!disagrees(Profile::PrivateWeights, "ZKML_REQUANT_FTREE", "1"));
        // …and `open` sets nothing, so nothing contradicts it: every
        // `DISCHARGE_FLOOR.md` A/B keeps working exactly as it did.
        for n in Profile::bundle_vars() {
            assert!(!disagrees(Profile::Open, n, "1"), "{n}");
            assert!(!disagrees(Profile::Open, n, "0"), "{n}");
        }
    }
}
