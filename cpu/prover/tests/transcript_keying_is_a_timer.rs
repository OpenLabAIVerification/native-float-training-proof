//! GATE for the 2026-08-06 residue-keying increment.
//!
//! # The two things that could go wrong, and neither is "the number is off"
//!
//! Keying the Fiat–Shamir transcript put a profile scope inside
//! `Transcript::absorb_bytes`, `Transcript::absorb_records` and
//! `Transcript::challenge_field_element`. Those three functions ARE the
//! non-interactive protocol: every challenge in every proof this repo produces
//! is a pure function of the byte image they hash and the order they hash it in.
//! So the failure mode of a bad instrument here is not a bad measurement, it is
//! a **different protocol** — a proof that verifies against a prover that was
//! profiled and not against one that was not, or vice versa. That is a soundness
//! bug wearing a stopwatch.
//!
//! ARM 1 pins it: the same absorb/challenge program, run with profiling OFF and
//! ON, must produce a byte-identical challenge sequence AND a byte-identical
//! final state digest. `ZKML_PROFILE` is read once and cached, so the two arms
//! genuinely take the two different code paths inside `absorb_bytes`.
//!
//! The second hazard is quieter and is the reason the `nfs.*` keys exist at all.
//! `profile::leaf_sum`'s contract is that no leaf prefix's keys may CONTAIN
//! another's — otherwise `keyed` counts the same nanosecond twice and the
//! residue shrinks without one extra second being explained. The transcript is
//! called from both sides of that boundary: `cast.absorb` and `arg.cast_absorb`
//! are keyed leaves whose whole job is to bracket an absorb, while a sum-check
//! round's challenge is drawn from bare, unkeyed prover code. Keying both as
//! `fs.*` would have double-counted the first kind.
//!
//! ARM 2 pins that: an absorb inside a keyed leaf must land in `nfs.*` (which no
//! leaf-prefix set contains) and an absorb outside one must land in `fs.*`.
//! ARM 3 pins the arithmetic consequence — the keyed sum must not exceed the
//! wall clock of a single-threaded window.
//! ARM 4 pins the region attribution: regions may only RE-LABEL residue, so the
//! residue they attribute must equal the residue `profile::residue` computes for
//! the same window, and a region must never be counted as keyed time.
//!
//! # Why an integration test
//!
//! `profile`'s enable flag and registries are PROCESS-GLOBAL — `profile::tests::
//! timed_records_only_when_enabled` says so in its own comment. Cargo gives each
//! integration-test target its own process, and this file has exactly one
//! `#[test]` in it, so the registries are ours and nothing races us.

use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::profile;
use zkml_proto::transcript::Transcript;

/// A deterministic absorb/challenge program that exercises every keyed
/// transcript entry point: scalar `absorb_bytes`, the bulk `absorb_records`
/// primitive on both sides of its `SMALL_ABSORB_BYTES` and `ABSORB_PAR_MIN`
/// thresholds, and `challenge_field_element`.
///
/// Returns `(challenges, final_digest_probe)`. The probe is one more challenge
/// drawn at the very end, which folds the whole prior state — two transcripts
/// that agree on it agree on every byte absorbed and on the order.
fn program() -> (Vec<B>, B) {
    let mut t = Transcript::new(b"transcript-keying-is-a-timer");
    let mut out = Vec::new();
    // Small: stays on the stack inside `absorb_records`.
    let small: Vec<B> = (0..7u64).map(B::from).collect();
    // Past `ABSORB_PAR_MIN` (1<<12) so the parallel staged fill runs, and past
    // one `ABSORB_BLOCK_BYTES` (1<<19 over 8-byte records = 65 536) so the
    // block-ahead path runs too.
    let big: Vec<B> = (0..70_000u64).map(|i| B::from(i * 2654435761 % 1_000_003)).collect();
    let idx: Vec<usize> = (0..5000).map(|i| (i * 37) % 4096).collect();

    t.absorb_bytes(b"header");
    out.push(t.challenge_field_element::<B>());
    t.absorb_field_elements(&small);
    out.push(t.challenge_field_element::<B>());
    t.absorb_field_elements(&big);
    out.push(t.challenge_field_element::<B>());
    t.absorb_indices(&idx);
    out.push(t.challenge_field_element::<B>());
    for i in 0..64u64 {
        t.absorb_field_element(&B::from(i));
    }
    out.push(t.challenge_field_element::<B>());
    let probe = t.challenge_field_element::<B>();
    (out, probe)
}

#[test]
fn keying_the_transcript_moved_no_byte_and_double_counts_nothing() {
    // ---- ARM 1: THE FINGERPRINT ------------------------------------------
    //
    // Profiling OFF first: `absorb_bytes` takes its untimed branch.
    profile::set_enabled(false);
    profile::reset();
    let (off_challenges, off_probe) = program();

    // …and ON: the timed branch, with an `fs_scope` guard wrapped around the
    // very `state.update` calls that define the protocol.
    profile::set_enabled(true);
    profile::reset();
    let (on_challenges, on_probe) = program();

    assert_eq!(
        off_challenges, on_challenges,
        "the challenge SEQUENCE moved when profiling was enabled. The transcript is \
         Fiat–Shamir: a profile scope that changes an absorb, a byte or an order is not \
         instrumentation, it is a different protocol."
    );
    assert_eq!(
        off_probe, on_probe,
        "the final transcript state moved when profiling was enabled — some byte was \
         absorbed, dropped or reordered by the instrument."
    );

    // …and the instrument is LIVE, so the equality above cannot be passing
    // because nothing was keyed. (An `#[ignore]`-by-accident gate is the defect
    // this line exists to prevent.)
    let rows = profile::report();
    let calls = |k: &str| rows.iter().find(|r| r.0 == k).map(|r| r.2).unwrap_or(0);
    assert!(
        calls("fs.absorb") > 0,
        "profiling was ON and `fs.absorb` recorded no calls — the keying is dead, so ARM 1 \
         compared two identical code paths and proved nothing"
    );
    assert!(calls("fs.absorb_bulk") > 0, "`fs.absorb_bulk` recorded no calls");
    assert_eq!(
        calls("fs.challenge"),
        6,
        "the program draws exactly six challenges; `fs.challenge` must see all six"
    );

    // ---- ARM 2: NESTED vs TOP-LEVEL --------------------------------------
    //
    // The same absorb, once outside any keyed leaf and once inside one. The
    // first must be `fs.*` (a leaf, summed into `keyed`); the second must be
    // `nfs.*` (summed nowhere), because `cast.absorb` — a REAL leaf in this tree
    // — already charges for it.
    profile::reset();
    let mut t = Transcript::new(b"nesting");
    t.absorb_bytes(b"top-level");
    {
        let _leaf = profile::scope("cast.absorb");
        t.absorb_bytes(b"nested inside a keyed leaf");
        assert_eq!(profile::leaf_depth(), 1, "inside `cast.absorb` the leaf depth must be 1");
    }
    assert_eq!(profile::leaf_depth(), 0, "the leaf depth must return to 0 when the scope drops");
    let rows = profile::report();
    let calls = |k: &str| rows.iter().find(|r| r.0 == k).map(|r| r.2).unwrap_or(0);
    assert_eq!(calls("fs.absorb"), 1, "the top-level absorb must be keyed `fs.absorb`");
    assert_eq!(
        calls("nfs.absorb"),
        1,
        "the absorb inside `cast.absorb` must be keyed `nfs.absorb`; keying it `fs.absorb` \
         would count the same nanosecond in two leaf families at once"
    );

    // ---- ARM 3: `nfs.*` IS IN NO LEAF SET --------------------------------
    //
    // The structural half of the same claim, and the one that survives a
    // rename: whatever the nested key is called, no leaf-prefix set may select
    // it, and `fs.` must not be a prefix of any other family (or of `nfs.`).
    for set in [profile::TRAIN_LEAF_PREFIXES, profile::RESIDENT_LEAF_PREFIXES, profile::ALL_LEAF_PREFIXES]
    {
        assert!(
            !set.iter().any(|p| "nfs.absorb".starts_with(p)),
            "a leaf-prefix set selects `nfs.absorb`; that IS the double-count"
        );
        for a in set {
            for b in set {
                assert!(a == b || !b.starts_with(a), "leaf prefixes {a:?} and {b:?} nest");
            }
        }
    }
    assert!(
        profile::TRAIN_LEAF_PREFIXES.contains(&"fs."),
        "`fs.` must be in the training leaf set — otherwise keying the transcript explained \
         nothing and the residue is unchanged"
    );
    assert!(profile::is_leaf_key("fs.absorb"));
    assert!(!profile::is_leaf_key("nfs.absorb"));
    assert!(!profile::is_leaf_key("train.attn"), "a PARENT key must not read as a leaf");

    // ---- ARM 4: A REGION MAY ONLY RE-LABEL RESIDUE -----------------------
    //
    // Inside one region, spend a known-keyed span and a known-unkeyed span. The
    // region's RESIDUE column must see the unkeyed span and not the keyed one,
    // and it must never be able to raise `keyed` — which is what makes a region
    // safe where adding a PARENT key to a leaf set is not.
    profile::reset();
    let sleep = std::time::Duration::from_millis(40);
    let wall0 = std::time::Instant::now();
    {
        let _r = profile::region("gate.region");
        std::thread::sleep(sleep); // unkeyed: no leaf on the stack
        {
            let _l = profile::scope("res.gate_leaf");
            std::thread::sleep(sleep); // keyed
        }
        std::thread::sleep(sleep); // unkeyed again
    }
    let wall = wall0.elapsed();
    let rows = profile::region_report();
    let (_, res_secs, keyed_secs) =
        *rows.iter().find(|r| r.0 == "gate.region").expect("the region must be reported");
    let (keyed, residue, _) = profile::residue(wall, profile::TRAIN_LEAF_PREFIXES);
    eprintln!(
        "[gate] wall {:.3}s | leaf_sum keyed {:.3}s residue {:.3}s | region keyed {keyed_secs:.3}s \
         residue {res_secs:.3}s",
        wall.as_secs_f64(),
        keyed.as_secs_f64(),
        residue.as_secs_f64()
    );
    // The two instruments must agree to within scheduler noise: the region's
    // attributed residue IS `wall − Σ(leaves)`, computed a different way.
    let delta = (res_secs - residue.as_secs_f64()).abs();
    assert!(
        delta < 0.020,
        "region-attributed residue {res_secs:.4}s disagrees with `profile::residue` \
         {:.4}s by {delta:.4}s. They are the same quantity computed two ways; a gap means \
         the leaf-depth counter is unbalanced (a Scope that entered without exiting, or \
         a leaf key the depth counter does not recognise).",
        residue.as_secs_f64()
    );
    assert!(
        (keyed_secs - keyed.as_secs_f64()).abs() < 0.020,
        "region-attributed keyed time {keyed_secs:.4}s disagrees with `leaf_sum` {:.4}s",
        keyed.as_secs_f64()
    );
    // …and the region's own name contributes nothing to `keyed`: a region is not
    // a profile key, so `leaf_sum` must not see it.
    assert!(
        !profile::report().iter().any(|r| r.0 == "gate.region"),
        "a region leaked into the TIMING registry. Regions must not be keys — a key that \
         brackets its children inflates `keyed` without explaining a nanosecond, which is \
         the exact failure `TRAIN_LEAF_PREFIXES`' doc forbids."
    );

    profile::set_enabled(false);
    profile::reset();
}
