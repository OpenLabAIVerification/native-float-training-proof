//! **THE PRIVACY PROFILE — one knob, both sides.**
//!
//! Every privacy lever in this tree is an independent class-`S` environment
//! flag, read from the PROCESS by the prover and, separately, by the auditor:
//! `ZKML_COMMITTED_CAST`, `_WIDE_EXP`, `_REQUANT`, `_MLP_LOOKUP`, `_MLP_H`,
//! `_BF16`, `ZKML_CAST_FTREE`, `ZKML_REQUANT_FTREE`, `ZKML_WEXP_FTREE`,
//! `ZKML_WEXP_SHARED_ALPHA`, `ZKML_WEXP_FUSED`, `ZKML_HIDE`,
//! `ZKML_COMMITTED_ROWSCALE`, `ZKML_COMMITTED_LOGIT_ROW`, `ZKML_PRIVATE_PROMPT`.
//!
//! **Fifteen knobs** — the count is [`Profile::bundle_vars`] and nothing else,
//! and it was TEN until the five names after `ZKML_WEXP_FTREE` joined the bundle
//! (`docs/findings/doc-audit-2026-09-23.md` §4.1: the prose here and `FLAGS.md`
//! agreed with each other and disagreed with the table both render;
//! `ZKML_WEXP_FUSED` made it fifteen on 2026-09-23). Fourteen of them are
//! `private-weights` and all fifteen are `private-prompt`, which is the only
//! difference in NAMES between the two bundles.
//!
//! They only make sense set TOGETHER: a run that forgets one is not a cheaper
//! private run — it is an open run wearing a private label. The arm screens
//! catch the *prover/verifier* mismatch (they refuse a proof whose shape
//! disagrees with the reader's flag); nothing catches the operator who meant
//! "private" and typed fourteen of fifteen.
//!
//! Pierre's ask, and the shape of the answer:
//!
//! > have multiple "modules" of the stack: one for open-weight proof and one
//! > for private-weight proof, such that open weight does not pay a useless
//! > privacy cost.
//!
//! So: **a profile supplies DEFAULTS for the whole bundle, and an explicitly
//! set individual flag still wins.** Measurement needs the individual flags —
//! every `DISCHARGE_FLOOR.md` A/B is one family moved against a fixed rest —
//! but a run whose effective bundle is not exactly a named profile is not a
//! profile run, and says so on its own stdout
//! (`zkml_reduction::privacy_profile::print_profile_line`).
//!
//! # Why the table lives HERE, in the boundary crate
//!
//! Because the AUDITOR needs it. Which profile a proof is checked under must
//! not be shell hygiene: it travels in the expectation file
//! ([`crate::expectation::ModelExpectation::profile`]), and the auditor sets
//! its effective flags FROM THE FILE. `zkml-verifier` has an enforced-empty
//! dependency table and is the one crate both sides can name, so the bundle
//! table is here and the ENV RESOLUTION — the part that touches a process — is
//! in `zkml_reduction::privacy_profile`, which is the only reader.
//!
//! **There is exactly one copy of the bundle**, [`Profile::defaults`]. FLAGS.md
//! renders the same table for humans; `zkml_reduction::privacy_profile::tests::
//! the_flags_md_profile_table_matches_the_bundle` is what keeps the two equal.

/// **WHICH MODULE OF THE STACK THIS RUN IS.**
///
/// The first three are ordered by what is hidden, not by cost: each bundle is a
/// superset of the one above it. [`Profile::PrivatePromptOpen`] breaks that
/// chain BY VALUE (it hides `x0` and not the weights) but not BY NAME — every
/// name it sets is one [`Profile::PrivatePrompt`] sets — and names are all
/// [`Self::bundle_vars`] needs to be the union
/// (`the_bundles_nest_so_the_union_is_the_last_one`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// **OPEN WEIGHTS, PUBLIC PROMPT — the default, and it must pay nothing.**
    ///
    /// The bundle is EMPTY, deliberately and not as a placeholder: every flag
    /// in the table is already off-by-default in the code, so `open` resolves
    /// to the process environment unchanged. That is what makes the gate
    /// `the_open_profile_is_byte_identical_to_a_flag_off_run` a `cmp` of two
    /// `.zkp` files rather than an argument, and why the six
    /// `fs_transcript_fingerprint_golden*` digests cannot move under this
    /// change.
    #[default]
    Open,
    /// **CLOSED WEIGHTS, PUBLIC PROMPT.** Every reveal family committed and
    /// every weight commitment hiding.
    ///
    /// The reveal families are what `docs/findings/activation-reveal-extracts-
    /// weights.md` and `docs/findings/functional-extraction.md` measure as the
    /// channel that recovers the checkpoint bit-exactly from honest proofs;
    /// hiding alone does NOT close them (that is the whole finding — the
    /// commitments were never the leak, the plaintext reveals were). So the two
    /// halves ship together or neither is worth setting.
    ///
    /// **`x0` HIDES HERE TOO, since 2026-10-02 (issue #99, D1)**, and not for
    /// the prompt's sake — the prompt is public under this profile. `x0`'s rows
    /// ARE rows of the private embedding table at the public `token_ids`, so an
    /// OPEN `x0` opening is a set of linear equations in PRIVATE weights that
    /// ACCUMULATES across honest proofs (`redteam_acthide::x0_is_open_under_
    /// private_weights_and_one_proof_hands_over_the_embedding_rows`: 6 144 table
    /// entries bit-exact from one proof at the gate fixture without the bit, 0
    /// with it). The row-scale column and its range multiplicity are the same
    /// `X0` class and hide with it. A REGISTERED expectation does not pin
    /// `x0_root`, so this costs the auditor nothing; a RE-DERIVED one is refused
    /// by name (`ModelExpectation::check`, `hiding.x0`). The bundle now differs
    /// from [`Self::PrivatePrompt`]'s by `ZKML_PRIVATE_PROMPT` alone.
    /// Price at the gate fixture, alternating min-of-5: PROVE flat (0.995×),
    /// `.zkp` +549 397 B (1.017× larger, a ceiling); projected +~0.27 MB at
    /// `1×4096×16`. A genuine proof under this profile VERIFIES BOUND against a
    /// registration out of process at seq `2^10`
    /// (`a_private_weights_proof_with_a_hiding_x0_verifies_bound_against_a_registration_out_of_process`).
    PrivateWeights,
    /// **CLOSED WEIGHTS, PRIVATE PROMPT.** [`Self::PrivateWeights`] plus the
    /// `x0` commitment class.
    ///
    /// **INCOMPLETE TODAY, and the bundle says where.** `ZKML_PRIVATE_PROMPT=1`
    /// is commented out in [`Self::defaults`] because its reader is in flight
    /// on another branch; without it this profile closes channels (b) and (c)
    /// of `docs/findings/private-prompt.md` and leaves channel (a) —
    /// `ModelSoundProof::attn_r[0]`, a per-position function of the token
    /// alone — wide open. Measured, not argued:
    /// `activation_leak::tests::prompt_recovery_a_the_row_scales_survive_every_arm_and_hiding`.
    PrivatePrompt,
    /// **OPEN WEIGHTS, PRIVATE PROMPT — AND IT DOES NOT HIDE THE PROMPT.
    /// PARKED, 2026-09-24.**
    ///
    /// [`Self::PrivatePrompt`]'s bundle with ONE value changed: `ZKML_HIDE=x0,activations`
    /// instead of `weights,x0,activations`. It is SOUND (the suffix tie's bound is
    /// `2^-116.0` at the reference shape, floor-enforced in the verifier) and
    /// it runs end to end — but the name over-promises and the variant must say
    /// so where it is defined. `SuffixTieProof::x0_at` is the MLE of the WHOLE
    /// `x0`, private prefix included, in the clear; with the weights OPEN a
    /// verifier folds the public embedding table itself and confirms a
    /// candidate prefix offline at ≈ 8.5 bits per prompt token, and
    /// `prompt_len` — which this profile publishes — is the exponent. EXECUTED
    /// by `the_suffix_tie_opening_determines_the_private_prompt_even_with_x0_hiding`
    /// (`src/resident/embed_scatter_sound/tests.rs`), which recovers a 4-token
    /// prefix from 65 536 candidates.
    ///
    /// The variant, the bundle and that gate all STAY — the gate measures the
    /// leak so the claim cannot drift. What is parked is REACHABILITY:
    /// `scripts/chat_prove.sh` refuses it without `ACK_PROMPT_NOT_PRIVATE=1`
    /// and every `[PROFILE]` line is preceded by a `[PARKED]` one. One source
    /// of truth: `docs/findings/suffix-gather-increments-4-5-2026-09-23.md`
    /// §3.2-§4.
    ///
    /// The rest of this comment is what the profile IS, mechanically.
    ///
    /// **Every committed reveal family stays ON, and that is the finding, not
    /// caution.** A plaintext activation reveal is a function of (prompt,
    /// weights); with the weights PUBLIC it is a function of the prompt alone,
    /// so each family that hid the weights under `private-weights` hides the
    /// prompt here — `attn.x2 − requant` is the measured 64/64 bit-exact
    /// layer-0 lookup (`docs/findings/private-prompt.md` §A row 5), the logits
    /// row is the whole next-token distribution at the last prompt position.
    /// Only the weight commitments' hiding pad has no prompt to protect.
    ///
    /// Activation columns still hide: `AttnPublic::private_run` is
    /// `x0_c.hide || wq.hide`, a DISJUNCTION, so `x0` alone keeps it on.
    ///
    /// What it buys over `private-prompt`: the auditor pins WHICH MODEL RAN by
    /// re-deriving the roots from its own copy (`PinMode::Derived`, like
    /// `open`) — no registration, no seed, no rotation links. See
    /// `docs/findings/profile-private-prompt-open-2026-09-23.md`.
    PrivatePromptOpen,
}

impl Profile {
    /// The wire/CLI spelling. Kebab-case because it is typed into a shell and
    /// written into a file, and because `private_weights` and `private-weights`
    /// being two names for one thing is a support question nobody needs.
    pub fn name(self) -> &'static str {
        match self {
            Profile::Open => "open",
            Profile::PrivateWeights => "private-weights",
            Profile::PrivatePrompt => "private-prompt",
            Profile::PrivatePromptOpen => "private-prompt-open",
        }
    }

    /// Inverse of [`Self::name`]. `None` on anything else — the caller PANICS
    /// or REFUSES rather than falling back to `Open`, for the reason every
    /// other `S`-class read in this tree does (FLAGS.md incident 1): silently
    /// reading an unknown value as "off" lets a deployment believe it is
    /// running a protocol it is not, and here that belief is "my weights are
    /// private".
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim() {
            "open" => Some(Profile::Open),
            "private-weights" => Some(Profile::PrivateWeights),
            "private-prompt" => Some(Profile::PrivatePrompt),
            "private-prompt-open" => Some(Profile::PrivatePromptOpen),
            _ => None,
        }
    }

    /// Every spelling, for an error message that can list them. ALSO the column
    /// order of FLAGS.md's `## PROFILES` table, which
    /// `the_flags_md_profile_table_matches_the_bundle` zips against this.
    pub const ALL: [Profile; 4] = [
        Profile::Open,
        Profile::PrivateWeights,
        Profile::PrivatePrompt,
        Profile::PrivatePromptOpen,
    ];

    /// **THE BUNDLE. THE ONLY COPY.**
    ///
    /// `(flag, value)` pairs this profile supplies as DEFAULTS. A name absent
    /// here is left entirely to the process environment; a name present here is
    /// what the corresponding `*_on()` / `*_version()` reader sees unless the
    /// environment sets it explicitly.
    ///
    /// | flag | `open` | `private-weights` | `private-prompt` | `private-prompt-open` |
    /// |---|---|---|---|---|
    /// | `ZKML_COMMITTED_CAST` | — | `2` | `2` | `2` |
    /// | `ZKML_COMMITTED_WIDE_EXP` | — | `1` | `1` | `1` |
    /// | `ZKML_COMMITTED_REQUANT` | — | `1` | `1` | `1` |
    /// | `ZKML_COMMITTED_MLP_LOOKUP` | — | `2` | `2` | `2` |
    /// | `ZKML_COMMITTED_MLP_H` | — | `1` | `1` | `1` |
    /// | `ZKML_COMMITTED_BF16` | — | `1` | `1` | `1` |
    /// | `ZKML_CAST_FTREE` | — | `1` | `1` | `1` |
    /// | `ZKML_REQUANT_FTREE` | — | `1` | `1` | `1` |
    /// | `ZKML_WEXP_FTREE` | — | `1` | `1` | `1` |
    /// | `ZKML_WEXP_SHARED_ALPHA` | — | `1` | `1` | `1` |
    /// | `ZKML_WEXP_FUSED` | — | `1` | `1` | `1` |
    /// | `ZKML_COMMITTED_LOGIT_ROW` | — | `1` | `1` | `1` |
    /// | `ZKML_HIDE` | — | `weights,x0,activations` | `weights,x0,activations` | `x0,activations` |
    ///
    /// **Why the two fraction-tree arms are ON in a private profile and not a
    /// separate cost dial.** They are the cheaper AND smaller discharge of the
    /// lookup the committed arms need, so there is nothing to trade:
    /// `DISCHARGE_FLOOR.md` §8.11.5 measures the committed CAST 2.25-2.43x
    /// faster and 2.32x SMALLER on the wire under `ZKML_CAST_FTREE=1`, and
    /// §8.11.4 measures the committed REQUANT's lookup sub-term 3.4-4.2x and
    /// the family 1.56-1.71x faster under `ZKML_REQUANT_FTREE=1` — at 12.5x
    /// LARGER on the wire, which is the one cell where the two disagree and is
    /// why the requant row is quoted with its size. All three are `S`-class: the
    /// verifier refuses the arm it did not ask for, which is exactly why they
    /// belong in a bundle rather than in an operator's fingers.
    ///
    /// **`ZKML_WEXP_FTREE` is the one that makes a private profile's `.zkp`
    /// sane** (2026-09-16, `DISCHARGE_FLOOR.md` §8.11.6). The other two trade
    /// percent; this one is the whole gap. The committed wide-exp's LogUp arm
    /// publishes a `|table|`-row multiplicity vector PER CAUSAL BLOCK per head
    /// per layer, which is the term behind `private-weights` at 676× `open`'s
    /// bytes at the gate fixture; the tree commits that column instead.
    ///
    /// **`ZKML_WEXP_SHARED_ALPHA` is in the bundle because it is free** (
    /// 2026-09-17, `wire::VERSION` 24, `DISCHARGE_FLOOR.md` §8.11.6). It makes
    /// the tree above pay its `O(|table|)` table side ONCE PER LAYER instead of
    /// once per causal block, and at the gate fixture that is **5.34x faster to
    /// prove, 5.07x faster to verify and 1.63x smaller on the wire for +0.4 % of
    /// peak RSS** — the only axis it spends on, because α must be squeezed after
    /// every block's columns. There is nothing to trade, which is the test this
    /// table applies: a knob with a real trade-off belongs in an operator's
    /// fingers, and this one does not have one at any shape where the tree is
    /// already on.
    ///
    /// **`ZKML_WEXP_FUSED` is in every PRIVATE bundle since 2026-09-23**
    /// (Pierre's decision; `docs/findings/redteam-fused-shared-alpha-2026-09-23.md`).
    /// At L=16 seq 32 `private-weights` on the real 1B it made the `.zkp` 3.26x
    /// SMALLER and the out-of-process verify 5.46x FASTER (`VERIFIED … BOUND`),
    /// for 1.3 GiB MORE prover peak; eleven attacks found no hole and the
    /// family's proof-level union bound IMPROVES by 4.3 bits. It needs
    /// `ZKML_COMMITTED_WIDE_EXP=1`, which every private bundle sets. Its
    /// companion `ZKML_HIDE=activations` JOINED every private bundle on
    /// 2026-10-02 (issue #99) as the statement bit `HidingPolicy::ACTIVATIONS`:
    /// `[M]` +22.6…+59.2 ms of commit+open per causal block at the reference
    /// widths, projected +0.4…1.0 % of PROVE and +1.9 % of the `.zkp` at
    /// `1×4096×16` (`docs/findings/activation-hiding-2026-10-02.md` §3).
    ///
    /// **`ZKML_COMMITTED_LOGIT_ROW` is in BOTH private bundles because the
    /// channel it closes is the biggest one left on a closed-weights run**
    /// (2026-09-22, `wire::VERSION` 28). The head publishes `R·vocab` exact
    /// linear equations in `W_unemb` per proof against a PUBLIC operand, so the
    /// unembedding — 21.3 % of Llama-3.2-1B — falls bit-exactly in
    /// `⌈d_model/R⌉` honest proofs, **4 at `R = 513`**. Hiding does not touch
    /// it: the equations are in the plaintext rows, not in the commitments,
    /// which is `activation-reveal-extracts-weights.md`'s whole finding. A
    /// `private-weights` run without this flag is an open-weights run wearing a
    /// private label, which is exactly what this module exists to prevent.
    ///
    /// It is in `private-prompt` too because that bundle nests, and because a
    /// logits row is a function of the prompt as well: it is the softmax the
    /// user sees, at every generated position.
    ///
    /// **`ZKML_ROWSCALE_CERT` is deliberately NOT here.** It certifies
    /// `r = 1/sqrt(mean x^2)` by REVEALING `sum_sq`, a finer plaintext function
    /// of the same token than the row scale it certifies — turning it on
    /// without committing its reveal makes the prompt channel sharper, not
    /// safer (`activation_leak.rs`, channel (a)). The committed variant is the
    /// commented `ZKML_COMMITTED_ROWSCALE` line below.
    pub fn defaults(self) -> &'static [(&'static str, &'static str)] {
        match self {
            // EMPTY, and that is the requirement. See [`Profile::Open`].
            Profile::Open => &[],
            Profile::PrivateWeights => &[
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
                ("ZKML_HIDE", "weights,x0,activations"),
                ("ZKML_COMMITTED_ROWSCALE", "1"),
                ("ZKML_COMMITTED_LOGIT_ROW", "1"),
            ],
            Profile::PrivatePrompt => &[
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
                ("ZKML_HIDE", "weights,x0,activations"),
                ("ZKML_COMMITTED_ROWSCALE", "1"),
                ("ZKML_COMMITTED_LOGIT_ROW", "1"),
                ("ZKML_PRIVATE_PROMPT", "1"),
            ],
            // `private-prompt` minus the WEIGHT pad, and nothing else — gated by
            // `private_prompt_open_is_private_prompt_minus_the_weight_pad`. Every
            // committed family is here because with public weights a plaintext
            // activation reveal is a function of the PROMPT alone; see the
            // variant's doc.
            Profile::PrivatePromptOpen => &[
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
                ("ZKML_HIDE", "x0,activations"),
                ("ZKML_COMMITTED_ROWSCALE", "1"),
                ("ZKML_COMMITTED_LOGIT_ROW", "1"),
                ("ZKML_PRIVATE_PROMPT", "1"),
            ],
        }
    }

    /// This profile's value for `name`, or `""` when it does not set it.
    ///
    /// `""` and `"0"` are the same answer everywhere in this tree (`runtime::
    /// flag`, every `*_on()` reader's `"" | "0" => off` arm), which is what
    /// [`normalised`] exists to say once.
    pub fn default_for(self, name: &str) -> &'static str {
        self.defaults().iter().find(|(k, _)| *k == name).map(|(_, v)| *v).unwrap_or("")
    }

    /// **EVERY NAME ANY PROFILE SETS** — the scan list for
    /// `zkml_reduction::privacy_profile::overrides`.
    ///
    /// Read off `PrivatePrompt`'s bundle rather than written out again: the
    /// bundles nest, so that IS the union, and a second list would be the same
    /// value in two places — which is the failure `wire::VERSION_BREAKS`'
    /// doc comment names.
    pub fn bundle_vars() -> impl Iterator<Item = &'static str> {
        Profile::PrivatePrompt.defaults().iter().map(|(k, _)| *k)
    }

    /// **WHICH COMMITMENT CLASSES A PROOF UNDER THIS PROFILE HIDES**, as
    /// `(weights, x0)` — the bundle's `ZKML_HIDE`, parsed the same way
    /// `resident::model::sound::hiding_from_env` parses the environment's.
    ///
    /// This is the ONE consequence of a profile that is visible in the
    /// STATEMENT (`SoundInferenceStatement::hiding`), which is why
    /// [`crate::expectation::ModelExpectation::check`] can refuse a
    /// profile mismatch BY NAME. Everything else a profile decides is proof
    /// SHAPE, and the existing arm screens already refuse that — they just
    /// cannot say the word "profile" while doing it.
    pub fn hiding(self) -> (bool, bool) {
        let v = self.default_for("ZKML_HIDE");
        let has = |t: &str| v.split(',').map(str::trim).any(|x| x == t);
        (has("weights"), has("x0"))
    }

    /// Does this profile's bundle ask for the activation class
    /// (`HidingPolicy::ACTIVATIONS`)? Every private bundle does since
    /// 2026-10-02 (issue #99, `docs/findings/activation-hiding-2026-10-02.md`);
    /// `open` does not, because the class is a conjunction with privacy.
    pub fn hides_activations(self) -> bool {
        self.default_for("ZKML_HIDE").split(',').map(str::trim).any(|x| x == "activations")
    }
}

/// `""` and `"0"` are the same setting — OFF / unset — at every reader in this
/// tree. Comparing raw strings without this would report
/// `ZKML_COMMITTED_CAST=0` under `open` as an OVERRIDE of a profile that does
/// not set it, which is a loud line about nothing.
pub fn normalised(v: &str) -> &str {
    let t = v.trim();
    if t == "0" { "" } else { t }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round trip, and every name is distinct.
    #[test]
    fn every_profile_names_itself_and_parses_back() {
        for p in Profile::ALL {
            assert_eq!(Profile::from_name(p.name()), Some(p), "{p:?}");
        }
        assert_eq!(Profile::from_name("weights"), None);
        assert_eq!(Profile::from_name("1"), None);
        assert_eq!(Profile::from_name(""), None);
    }

    /// **THE BUNDLES NEST**, which is what makes [`Profile::bundle_vars`] the
    /// union rather than one of three lists. If a future profile sets a name
    /// the `private-prompt` bundle does not, the override scan would silently
    /// stop seeing it.
    #[test]
    fn the_bundles_nest_so_the_union_is_the_last_one() {
        for p in Profile::ALL {
            for (k, _) in p.defaults() {
                assert!(
                    Profile::bundle_vars().any(|n| n == *k),
                    "{k} is set by `{}` but is not in `bundle_vars` — the union is read off \
                     `PrivatePrompt`'s bundle, so a profile that sets a name it does not set \
                     needs `bundle_vars` widened in the same commit",
                    p.name()
                );
            }
        }
        // `open` pays NOTHING. This is the profile contract, in one assert.
        assert!(Profile::Open.defaults().is_empty());
    }

    #[test]
    fn hiding_is_read_off_the_bundle() {
        assert_eq!(Profile::Open.hiding(), (false, false));
        assert_eq!(Profile::PrivateWeights.hiding(), (true, true));
        assert_eq!(Profile::PrivatePrompt.hiding(), (true, true));
        assert_eq!(Profile::PrivatePromptOpen.hiding(), (false, true));
    }

    /// **THE FOURTH PROFILE IS `private-prompt` WITH THE WEIGHT PAD OFF, AND
    /// NOTHING ELSE.** Every other flag in the bundle closes a PROMPT channel
    /// once the weights are public (a reveal of `f(prompt, W)` with `W` known is
    /// a reveal of the prompt), so a future edit that drops one to make this
    /// profile "cheaper" re-opens a prompt channel and must fail here first.
    #[test]
    fn private_prompt_open_is_private_prompt_minus_the_weight_pad() {
        for n in Profile::bundle_vars() {
            let (want, got) =
                (Profile::PrivatePrompt.default_for(n), Profile::PrivatePromptOpen.default_for(n));
            if n == "ZKML_HIDE" {
                assert_eq!((want, got), ("weights,x0,activations", "x0,activations"));
            } else {
                assert_eq!(got, want, "{n}: `private-prompt-open` must keep every prompt-side flag");
            }
        }
        assert_eq!(
            Profile::PrivatePromptOpen.defaults().len(),
            Profile::PrivatePrompt.defaults().len(),
            "…and set no name `private-prompt` does not"
        );
    }

    /// **EVERY PRIVATE BUNDLE FUSES THE WIDE-EXP OPENINGS, AND `open` DOES NOT**
    /// (Pierre, 2026-09-23). `open` must stay flag-off so its `.zkp` stays
    /// byte-identical; a private bundle without it ships 3.26x the bytes for
    /// nothing. The fused arm panics without the committed wide-exp, so the
    /// bundle must set that too.
    #[test]
    fn every_private_bundle_fuses_the_wide_exp_openings() {
        assert_eq!(Profile::Open.default_for("ZKML_WEXP_FUSED"), "");
        for p in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            assert_eq!(p.default_for("ZKML_WEXP_FUSED"), "1", "{}", p.name());
            assert_eq!(p.default_for("ZKML_COMMITTED_WIDE_EXP"), "1", "{}", p.name());
        }
    }

    /// **EVERY PRIVATE BUNDLE ASKS FOR THE ACTIVATION CLASS, AND `open` DOES
    /// NOT** (issue #99, 2026-10-02). The class is `HidingPolicy::ACTIVATIONS`,
    /// a conjunction with privacy, defined only on the fused arm — so a bundle
    /// carrying it must carry `ZKML_WEXP_FUSED` too (asserted above).
    #[test]
    fn every_private_bundle_hides_the_fused_wide_exp_activations() {
        assert!(!Profile::Open.hides_activations());
        for p in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            assert!(p.hides_activations(), "{}", p.name());
        }
    }

    #[test]
    fn zero_and_empty_are_one_setting() {
        assert_eq!(normalised("0"), "");
        assert_eq!(normalised(" "), "");
        assert_eq!(normalised(" 1 "), "1");
    }
}
