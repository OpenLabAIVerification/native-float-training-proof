//! **THE RUN-LEVEL VERIFIER** — the thing that turns a pile of step proofs into
//! the statement "this run happened".
//!
//! `TRAINING_CROSS_STEP.md` built the link between two adjacent steps and then
//! said, in §6.1, exactly what was missing: *"a chain of links is only a run if
//! the first input commitment is a published `C₀` and the last output commitment
//! is a published `C_N`. Neither exists… The run-level verifier does not exist.
//! Writing it is the next piece, and it is small."* This is that piece, and it
//! turned out to be small.
//!
//! # What a run is, here
//!
//! A run is a published `RunAnchor` — an initial model, a final model, and
//! optionally the dataset the run was supposed to consume — plus a sequence of
//! step statements and proofs. [`verify_run`] accepts iff:
//!
//!  1. **every step's own argument verifies**, under
//!     [`VerifyPolicy::CHAINED`](crate::resident::model::train_sound::VerifyPolicy::CHAINED)
//!     — so each step commits its OUTPUT masters and opens them at the published
//!     `W'` points. This is `TRAINING_CROSS_STEP.md` §3's half.
//!  2. **the indices are `first_step, first_step+1, …`** — one per step, no
//!     repeats, no gaps. Without this the chain is a walk: a zero-gradient step
//!     is a self-loop that can be traversed as many times as a prover likes,
//!     inflating a claimed step count or a FLOPs total.
//!  3. **each step's committed outputs are the next step's committed inputs**,
//!     root for root. [`crate::resident::model::train_sound::chains`] is the same
//!     predicate over live commitments and this citation used to read as though
//!     it were the enforcer; it is not, and it has no production caller at all —
//!     [`check_run_structure`] does the root comparison itself, over
//!     [`StepLink`]s, which is what lets the structural gates run without
//!     replaying a proof. Recorded because a check nothing calls is
//!     indistinguishable from a check that does not exist (red-team round 13).
//!  4. **the first step's inputs are `C₀` and the last step's outputs are
//!     `C_N`**. Without the anchors a prover starts wherever it likes and stops
//!     when the numbers look good, and the chain proves internal consistency
//!     about no particular model.
//!  5. **if the anchor carries a dataset**, each step's batch opens into `H_D`
//!     at the position the schedule DERIVES from `(κ, t, w, i)`
//!     ([`crate::shard_bind::verify_shard`]) — where `t` is the step index from
//!     (2). The batch the shard check is run against is the one the step's own
//!     statement commits to, because
//!     [`verify_train_step_sound`](crate::resident::model::train_sound::verify_train_step_sound)
//!     refuses an opening that does not open
//!     [`TrainStepPublic::tokens`](crate::resident::model::train_sound::TrainStepPublic::tokens).
//!     That is the join, and it is the only reason (5) says anything about the
//!     step rather than about a vector somebody handed the verifier.
//!  6. **every step describes the same MODEL** — the seven architectural var
//!     counts of [`tr::TrainStepPublic::dims`] are equal across the run. Added by
//!     red-team round 13, which found that a reshape holding `dm·dh`, `dm·df` and
//!     `voc·dm` fixed leaves EVERY published root byte-identical while changing
//!     what the model is, because a Ligero commitment is over a flat message and
//!     carries no shape. It is checked first because it is the cheapest row and
//!     the most basic: a sequence of steps of different models is not a run,
//!     whatever its roots do.
//!
//! # Why the structure is a separate function
//!
//! [`check_run_structure`] takes only roots and indices, and it is where (2),
//! (3) and (4) live. It is separate from [`verify_run`] because those three are
//! the whole of reuse / reorder / insert / delete, and they are properties of
//! *which statements are adjacent* — nothing about them needs a proof to be
//! replayed. Splitting them out is what lets the gates execute all four
//! exhaustively, at several run lengths, in milliseconds. `verify_run` is then
//! "check the structure, then check every argument, then check every shard".
//!
//! # WHAT THIS DOES NOT DO
//!
//! Read this as prominently as the list above; `CONTINUES_BINDING.md` exists
//! because a predicate's name claimed more than its body checked.
//!
//! * **It does not make the successor unique.** With no dataset binding, two
//!   different successors of the same `C_t` both verify and both chain, so a
//!   prover may explore many branches and publish the flattering one. With a
//!   dataset binding the *cheapest* fork is gone — but `lr` is still a per-step
//!   public parameter held only to wellformedness, so forking on the learning
//!   rate remains available, and the RUN-LEVEL arm of that is executed at
//!   `resident::model::train_sound::tests::rt12_l_two_runs_over_one_dataset_both_verify_against_their_own_final_model`
//!   (two branches, one `C₀`, one step index, one published dataset, both
//!   `Ok(())`). Pinning it needs a published `lr` schedule in the anchor, which
//!   is a product decision and is recorded in `archive:training-statement` rather
//!   than made here.
//! * **The DATASET BINDING BINDS MEMBERSHIP; it binds the POSITION only as far
//!   as [`RunAnchor::first_step`] and [`DatasetBinding`]'s three window fields
//!   are fixed by somebody other than the prover — and nothing here fixes them.**
//!   `shard_bind`'s position row is derived from `(κ, t, w, i)`, and `t` is
//!   `first_step + i` while `w` and `workers` are declared. A prover that solves
//!   for the phase and the stride trains on the sequences it chose, and they are
//!   all genuine members of the committed corpus. Executed at
//!   `crate::shard_bind::tests::the_schedule_phase_and_stride_are_the_provers_and_a_short_run_picks_its_data`;
//!   red-team round 12, finding #1, fix costed in `REDTEAM_ROUND12.md` §5.4.
//! * **[`RunAnchor::dataset`] is an `Option`, and `None` is SILENT.** A caller
//!   who builds an anchor and omits the dataset gets the weaker protocol with no
//!   fault and no warning — the one place in this module where forgetting
//!   something is indistinguishable from choosing it.
//! * **Obligation (6) covers the ARCHITECTURE and no other protocol parameter.**
//!   `rope_cfg`, `master_frac`, `softmax_frac`, `x0_frac`, the two SiLU specs,
//!   the RMSNorm parameters and `leaves` are per-step publics too, and NOTHING
//!   compares them between steps — so a run may change its positional encoding,
//!   its master format or its softmax precision from step to step and still
//!   verify. Executed at
//!   `crate::resident::model::train_sound::tests::rt13_a_the_rope_configuration_is_a_fork_axis_at_a_fixed_ct`
//!   (RoPE, in both the position and the frequency base). They are left free
//!   deliberately: `q_base` is the batch's position in its document and
//!   `x0_frac` is a property of this step's data, so some of them MUST move,
//!   and separating the run's protocol from the step's data is a product
//!   decision. The shape of the fix is a published protocol identifier absorbed
//!   into every step — `REDTEAM_ROUND13.md` §3 costs it.
//! * **It says nothing about wall-clock time, prover identity, or hardware.**
//!   The order is logical.
//! * **It is one worker's serial chain.** Fleet aggregation
//!   (`CODESIGN_ARCHITECTURE.md` §11-B(ii)) is designed and unbuilt; the
//!   `workers` / `worker` fields of [`DatasetBinding`] exist so the shard
//!   derivation is the fleet one from the start, but nothing here checks that
//!   the `W` workers' gradients were summed.
//! * **It does not say the steps are honest.** If a step's own statement is a
//!   forgery, the run faithfully binds a forgery into a sequence.

use crate::hash_pcs::LigeroPcs;
use crate::resident::model::faithful_inference::InferenceDims;
use crate::resident::model::train_sound as tr;
use crate::shard_bind::{verify_shard, DatasetCommitment, ShardFault, ShardOpening, TokenOpening};
use crate::transcript::Transcript;

/// The PUBLISHED endpoints of a run.
///
/// `c0` and `cn` are Merkle roots in the one canonical master order
/// ([`tr::master_commitments_flat`]) — the tied embedding, then each layer's
/// `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`. They are commitments, not weights:
/// publishing them discloses nothing, which is the whole reason the anchor can
/// be public while the model is private.
#[derive(Clone, Debug)]
pub struct RunAnchor {
    /// The initial model. Whoever publishes it is asserting "this is the
    /// checkpoint the run started from"; this verifier takes it as given.
    pub c0: Vec<[u8; 32]>,
    /// The final model.
    pub cn: Vec<[u8; 32]>,
    /// The index the run's first step declares. Normally `0`; a parameter so a
    /// SEGMENT of a long run can be verified against two intermediate anchors
    /// without renumbering (which is what an auditor sampling a run does).
    pub first_step: u64,
    /// The dataset the run was scheduled over. `None` runs the WEAKER protocol:
    /// every step is still bound to the batch its own statement commits to, but
    /// nothing says that batch was the one the schedule assigned. See
    /// `DATA_SHARD_BINDING.md`.
    pub dataset: Option<DatasetBinding>,
}

/// The published dataset and the schedule over it.
#[derive(Clone, Copy, Debug)]
pub struct DatasetBinding {
    pub dataset: DatasetCommitment,
    /// The schedule permutation key, committed once at setup.
    pub kappa: [u8; 32],
    pub workers: u32,
    pub seqs_per_worker: u32,
    /// Which worker's chain this is.
    pub worker: u32,
}

/// One step, reduced to what the run-level STRUCTURE depends on: its index and
/// the two lists of master roots.
///
/// Deliberately not a borrow of the whole statement. The structural checks are
/// exactly the ones that need no proof, and keeping them over a type this small
/// is what makes them cheap to execute exhaustively.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepLink {
    pub step: u64,
    pub inputs: Vec<[u8; 32]>,
    /// `None` is a step that committed no successor — refused, because a run's
    /// last step needs outputs too (they are `C_N`).
    pub outputs: Option<Vec<[u8; 32]>>,
}

/// Which run-level obligation failed. Named rather than boolean, for the same
/// reason [`ShardFault`] is: an operator's bug and an operator's lie should be
/// distinguishable in a log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunFault {
    /// A run with no steps proves nothing, and would otherwise vacuously satisfy
    /// every check below.
    Empty,
    /// Obligation (2). This is what a REPLAYED step looks like: presenting step
    /// `t`'s proof twice gives two statements declaring the same index.
    StepIndex { at: usize, declared: u64, expected: u64 },
    /// The run runs off the end of the index space: `first_step + at` does not
    /// fit in a `u64`.
    ///
    /// A named fault rather than an arithmetic accident, because it WAS an
    /// arithmetic accident — round 12 found `first_step + i as u64` overflowing,
    /// which panics under debug assertions and WRAPS in release. In release a
    /// run anchored at `first_step = u64::MAX - 1` would have accepted the index
    /// sequence `…, u64::MAX, 0, 1, …`, at which point the index no longer
    /// orders the chain, which is the one thing it is there for.
    IndexOverflow { at: usize },
    /// A step committed no output masters, so there is nothing to chain to.
    MissingOutputs { at: usize },
    /// Two steps disagree about how many masters the model has.
    Arity { at: usize, declared: usize, expected: usize },
    /// Obligation (3). This is what a REORDERED, INSERTED or DELETED step looks
    /// like: step `at`'s outputs are not step `at+1`'s inputs.
    Link { at: usize },
    /// Obligation (4): the run does not start at the published `C₀`.
    InitialAnchor,
    /// Obligation (4): the run does not end at the published `C_N`.
    FinalAnchor,
    /// Obligation (1): the step's own argument refused.
    Step { at: usize },
    /// **Obligation (6): step `at` describes a DIFFERENT MODEL from step 0.**
    ///
    /// A run is a sequence of steps *of one model*, and until red-team round 13
    /// nothing said so: `dims` is a per-step public, the chain compares only
    /// Merkle roots, and a root is a commitment to a FLAT message that carries no
    /// shape. `resident::model::train_sound::tests::rt13_b_*` executes the
    /// consequence — a reshape that holds `dm·dh`, `dm·df` and `voc·dm` fixed
    /// leaves every published root byte-identical while turning a `d_model = 16`
    /// model with four attention dimensions into a `d_model = 4` model with
    /// sixteen, and both are proven and accepted.
    Architecture { at: usize },
    /// The anchor carries a dataset and the step carries no shard opening.
    MissingShard { at: usize },
    /// Obligation (5).
    Shard { at: usize, fault: ShardFault },
}

/// Everything a run-level verifier needs about one step.
pub struct RunStep<'a> {
    pub commitments: &'a tr::TrainStepCommitments,
    pub public: &'a tr::TrainStepPublic<'a>,
    /// The auditor's copy of the batch. Checked against
    /// `public.tokens` by the step's own verifier — which is what makes the
    /// shard check below a statement about this step.
    pub tokens: &'a TokenOpening<'a>,
    pub proof: &'a tr::TrainStepProof,
    /// The Merkle opening of this step's batch into the published dataset.
    /// Required iff [`RunAnchor::dataset`] is `Some`.
    pub shard: Option<&'a ShardOpening>,
}

/// Do two steps describe the same MODEL?
///
/// The seven architectural var counts, and deliberately **not** `n_s_vars`. The
/// sequence length is a property of the BATCH, not of the model — an operator
/// with a ragged last batch has done nothing wrong — and where it matters it is
/// already pinned from the other side: with a published dataset the batch shape
/// is forced to `seqs_per_worker · seq_len`
/// ([`crate::shard_bind::verify_shard`]'s `SeqShape` and `BatchShape` rows), and
/// the step's own verifier frames `ids.len()` against `2^n_s_vars`. Refusing it
/// here would be a protocol decision about what a run may look like; the other
/// seven are not a decision at all, because a model that changes its width
/// mid-run is not one model.
fn same_architecture(a: &InferenceDims, b: &InferenceDims) -> bool {
    InferenceDims { n_s_vars: 0, ..*a } == InferenceDims { n_s_vars: 0, ..*b }
}

fn roots(c: &tr::TrainStepCommitments) -> Vec<[u8; 32]> {
    tr::master_commitments_flat(c).iter().map(|c| c.root).collect()
}

/// The [`StepLink`] of one step's statement.
pub fn step_link(c: &tr::TrainStepCommitments, step: u64) -> StepLink {
    StepLink {
        step,
        inputs: roots(c),
        outputs: c.next.as_ref().map(|n| n.iter().map(|c| c.root).collect()),
    }
}

/// **THE RUN'S SHAPE**: indices, links, and both anchors. No proof is replayed.
///
/// This is the whole of reuse, reorder, insert and delete. Each of the four is a
/// statement about which statements are adjacent, and each is refused here by a
/// named fault rather than by an incidental arithmetic failure three arguments
/// down.
pub fn check_run_structure(links: &[StepLink], anchor: &RunAnchor) -> Result<(), RunFault> {
    let Some(first) = links.first() else { return Err(RunFault::Empty) };
    let n_masters = anchor.c0.len();
    // A MODEL WITH NO WEIGHTS satisfies every comparison below by having nothing
    // to compare, so an anchor over an empty master list accepted any sequence of
    // empty links (round 12). `verify_run` would have caught it one obligation
    // later — no real step has zero masters — but `check_run_structure` is `pub`,
    // is documented as "the run's shape", and a vacuous `Ok` out of it is the same
    // failure `RunFault::Empty` exists to prevent one level up.
    if n_masters == 0 {
        return Err(RunFault::Arity { at: 0, declared: 0, expected: 1 });
    }
    if anchor.cn.len() != n_masters {
        return Err(RunFault::Arity { at: 0, declared: anchor.cn.len(), expected: n_masters });
    }
    for (i, l) in links.iter().enumerate() {
        let Some(expected) = anchor.first_step.checked_add(i as u64) else {
            return Err(RunFault::IndexOverflow { at: i });
        };
        if l.step != expected {
            return Err(RunFault::StepIndex { at: i, declared: l.step, expected });
        }
        if l.inputs.len() != n_masters {
            return Err(RunFault::Arity { at: i, declared: l.inputs.len(), expected: n_masters });
        }
        match &l.outputs {
            None => return Err(RunFault::MissingOutputs { at: i }),
            Some(o) if o.len() != n_masters => {
                return Err(RunFault::Arity { at: i, declared: o.len(), expected: n_masters })
            }
            Some(_) => {}
        }
    }
    if first.inputs != anchor.c0 {
        return Err(RunFault::InitialAnchor);
    }
    for (i, pair) in links.windows(2).enumerate() {
        // Unwrapped above: every `outputs` is `Some` and every list has the same
        // length by the loop over `links`.
        if pair[0].outputs.as_ref() != Some(&pair[1].inputs) {
            return Err(RunFault::Link { at: i });
        }
    }
    if links.last().and_then(|l| l.outputs.as_ref()) != Some(&anchor.cn) {
        return Err(RunFault::FinalAnchor);
    }
    Ok(())
}

/// **THE RUN-LEVEL VERIFIER.** Accepts only a genuine run: see the module doc
/// for the five obligations and, just as importantly, for the four things this
/// does not establish.
///
/// `label` is the transcript domain the steps were proved under; each step gets
/// its own fresh transcript, exactly as a standalone verifier would.
pub fn verify_run(
    pcs: &LigeroPcs,
    label: &'static [u8],
    steps: &[RunStep<'_>],
    anchor: &RunAnchor,
) -> Result<(), RunFault> {
    // OBLIGATION (6) FIRST, because it is the cheapest row here and because it
    // is the most basic: a sequence of steps that describe different models is
    // not a run of one model, whatever its roots do. See
    // [`RunFault::Architecture`] and the module doc's scope list for what this
    // does NOT close — the other per-step publics (`rope_cfg`, `master_frac`,
    // `softmax_frac`, the SiLU specs) are still unpinned between steps, and
    // pinning them is a protocol decision rather than a comparison, because some
    // of them may legitimately move from step to step.
    if let Some(first) = steps.first() {
        for (i, s) in steps.iter().enumerate().skip(1) {
            if !same_architecture(&first.public.dims, &s.public.dims) {
                return Err(RunFault::Architecture { at: i });
            }
        }
    }

    let links: Vec<StepLink> =
        steps.iter().map(|s| step_link(s.commitments, s.public.step)).collect();
    // STRUCTURE NEXT: it is the cheap half, and a run that is not a run should
    // not cost an auditor N whole-model verifications to find out.
    check_run_structure(&links, anchor)?;

    for (i, s) in steps.iter().enumerate() {
        let mut t = Transcript::new(label);
        if tr::verify_train_step_sound_with_policy(
            pcs,
            s.commitments,
            s.public,
            s.tokens,
            &mut t,
            s.proof,
            tr::VerifyPolicy::CHAINED,
        )
        .is_none()
        {
            return Err(RunFault::Step { at: i });
        }
        // The step's own verifier has now established that `s.tokens` opens
        // `s.public.tokens`, so the ids below are the statement's batch and not
        // merely a vector the caller supplied.
        if let Some(d) = &anchor.dataset {
            let Some(op) = s.shard else { return Err(RunFault::MissingShard { at: i }) };
            let seqs = s.tokens.as_sequences(d.dataset.seq_len);
            if let Err(fault) = verify_shard(
                &d.dataset,
                &d.kappa,
                d.workers,
                d.seqs_per_worker,
                s.public.step,
                d.worker,
                &seqs,
                op,
            ) {
                return Err(RunFault::Shard { at: i, fault });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(b: u8) -> [u8; 32] {
        [b; 32]
    }
    fn model(tag: u8, n: usize) -> Vec<[u8; 32]> {
        (0..n).map(|i| root(tag.wrapping_mul(16).wrapping_add(i as u8))).collect()
    }

    /// An honest three-step run: `C₀ → A → B → C_N`, four distinct models.
    fn honest(n: usize) -> (Vec<StepLink>, RunAnchor) {
        let models: Vec<Vec<[u8; 32]>> = (0..=n).map(|i| model(i as u8 + 1, 3)).collect();
        let links = (0..n)
            .map(|i| StepLink {
                step: i as u64,
                inputs: models[i].clone(),
                outputs: Some(models[i + 1].clone()),
            })
            .collect();
        let anchor = RunAnchor {
            c0: models[0].clone(),
            cn: models[n].clone(),
            first_step: 0,
            dataset: None,
        };
        (links, anchor)
    }

    /// GATE — the positive control. Without it every refusal below is consistent
    /// with a verifier that refuses everything.
    #[test]
    fn an_honest_run_of_any_length_is_accepted() {
        for n in 1..=4 {
            let (links, anchor) = honest(n);
            assert_eq!(check_run_structure(&links, &anchor), Ok(()), "honest run of {n} steps");
        }
        // …and a SEGMENT of a longer run, verified against two intermediate
        // anchors, which is what an auditor sampling a run holds.
        let (links, _) = honest(4);
        let seg = &links[1..3];
        let anchor = RunAnchor {
            c0: seg[0].inputs.clone(),
            cn: seg[1].outputs.clone().unwrap(),
            first_step: 1,
            dataset: None,
        };
        assert_eq!(check_run_structure(seg, &anchor), Ok(()), "a segment with its own anchors");
    }

    /// GATE — **REUSE.** The same step presented twice.
    ///
    /// Two refusals, and they are separate facts: a replay in the MIDDLE of a run
    /// is caught by the index (obligation 2) even though the link would also
    /// fail, and a replay of a SELF-LOOP step — one whose weights did not move,
    /// where the link is satisfied — is caught by the index and by nothing else.
    /// The self-loop arm is the reason the index had to be added at all
    /// (`TRAINING_CROSS_STEP.md` §6.2); without it the run below is a legal walk.
    #[test]
    fn a_replayed_step_is_refused_and_the_self_loop_needs_the_index() {
        let (links, anchor) = honest(2);
        let replay = vec![links[0].clone(), links[0].clone()];
        assert_eq!(
            check_run_structure(&replay, &anchor),
            Err(RunFault::StepIndex { at: 1, declared: 0, expected: 1 }),
            "presenting step 0 twice must be refused"
        );

        // THE SELF-LOOP. A step whose outputs ARE its inputs: every link holds,
        // both anchors hold, and the only thing wrong is that the prover claims
        // two steps happened.
        let m = model(1, 3);
        let loop_link = StepLink { step: 0, inputs: m.clone(), outputs: Some(m.clone()) };
        let loop_anchor =
            RunAnchor { c0: m.clone(), cn: m.clone(), first_step: 0, dataset: None };
        assert_eq!(
            check_run_structure(std::slice::from_ref(&loop_link), &loop_anchor),
            Ok(()),
            "one self-loop step is structurally a run — the chain never claimed otherwise"
        );
        let twice = vec![loop_link.clone(), loop_link];
        // WITHOUT the index this would be accepted: the link `outputs == inputs`
        // holds between the two copies and both anchors hold. Executed here as
        // the mutation arm, so the index's necessity is a measurement.
        assert!(
            twice[0].outputs.as_ref() == Some(&twice[1].inputs)
                && twice[0].inputs == loop_anchor.c0
                && twice[1].outputs.as_ref() == Some(&loop_anchor.cn),
            "the link and both anchors accept the doubled self-loop — that is the gap"
        );
        assert_eq!(
            check_run_structure(&twice, &loop_anchor),
            Err(RunFault::StepIndex { at: 1, declared: 0, expected: 1 }),
            "…and the step index is what refuses it"
        );
    }

    /// GATE — **REORDER.** Step 1 presented before step 0.
    #[test]
    fn a_reordered_run_is_refused() {
        let (links, anchor) = honest(2);
        let swapped = vec![links[1].clone(), links[0].clone()];
        assert_eq!(
            check_run_structure(&swapped, &anchor),
            Err(RunFault::StepIndex { at: 0, declared: 1, expected: 0 }),
            "the indices refuse it"
        );
        // …and so does the link, independently: renumber the swapped pair so the
        // indices are innocent and the only thing left is the weights.
        let mut renumbered = swapped;
        renumbered[0].step = 0;
        renumbered[1].step = 1;
        assert_eq!(
            check_run_structure(&renumbered, &anchor),
            Err(RunFault::InitialAnchor),
            "a renumbered reorder no longer starts at C0"
        );
        // Anchor it at the reordered head, so the ONLY remaining defect is the
        // link between the two steps.
        let anchor2 = RunAnchor {
            c0: renumbered[0].inputs.clone(),
            cn: renumbered[1].outputs.clone().unwrap(),
            first_step: 0,
            dataset: None,
        };
        assert_eq!(
            check_run_structure(&renumbered, &anchor2),
            Err(RunFault::Link { at: 0 }),
            "step 1's outputs are not step 0's inputs — the link refuses it on its own"
        );
    }

    /// GATE — **DELETE.** A step dropped from the middle, and the run truncated
    /// at either end.
    #[test]
    fn a_deleted_step_is_refused() {
        let (links, anchor) = honest(3);
        // MIDDLE: drop step 1 and renumber, so the indices are innocent and the
        // link carries the refusal.
        let mut dropped = vec![links[0].clone(), links[2].clone()];
        dropped[1].step = 1;
        assert_eq!(
            check_run_structure(&dropped, &anchor),
            Err(RunFault::Link { at: 0 }),
            "step 0's outputs are not step 2's inputs"
        );
        // TAIL: stop early. Every link holds; the final anchor does not.
        assert_eq!(
            check_run_structure(&links[..2], &anchor),
            Err(RunFault::FinalAnchor),
            "a run that stops where the numbers look good must be refused"
        );
        // HEAD: start late, renumbered so only the initial anchor objects.
        let mut late: Vec<StepLink> = links[1..].to_vec();
        for (i, l) in late.iter_mut().enumerate() {
            l.step = i as u64;
        }
        assert_eq!(
            check_run_structure(&late, &anchor),
            Err(RunFault::InitialAnchor),
            "a run that starts from weights that are not C0 must be refused"
        );
    }

    /// GATE — **INSERT.** A fabricated step spliced into the middle.
    #[test]
    fn an_inserted_step_is_refused() {
        let (links, anchor) = honest(2);
        let fake = StepLink { step: 1, inputs: model(9, 3), outputs: Some(model(10, 3)) };
        let mut spliced = vec![links[0].clone(), fake, links[1].clone()];
        spliced[2].step = 2;
        assert_eq!(
            check_run_structure(&spliced, &anchor),
            Err(RunFault::Link { at: 0 }),
            "the inserted step does not start from its predecessor's output"
        );
        // The insertion that IS structurally sound is one that chains — and that
        // is not an insertion, it is a step, which must then carry its own valid
        // proof. Stated as a control so the gate is not read as "no step may ever
        // be added".
        let ok = StepLink {
            step: 1,
            inputs: links[0].outputs.clone().unwrap(),
            outputs: Some(links[1].inputs.clone()),
        };
        let mut renum = vec![links[0].clone(), ok, links[1].clone()];
        renum[2].step = 2;
        assert_eq!(
            check_run_structure(&renum, &anchor),
            Ok(()),
            "a genuinely chained extra step is structurally a run — its ARGUMENT is what \
             must then refuse it, not its shape"
        );
    }

    /// GATE — **WRONG INPUT WEIGHTS**, at the structure level: a step that starts
    /// from weights nobody's predecessor produced.
    ///
    /// The argument-level half of this attack — a step that COMMITS output
    /// weights which are not the `W'` it published — is executed at
    /// `resident::model::train_sound::tests::a_next_commitment_that_is_not_the_post_update_weights_rejects`,
    /// and it is the load-bearing half: without it both roots here are
    /// prover-chosen and this comparison says nothing.
    #[test]
    fn a_step_that_does_not_start_from_its_predecessors_output_is_refused() {
        let (links, anchor) = honest(2);
        let mut evil = links.clone();
        evil[1].inputs = model(9, 3);
        assert_eq!(check_run_structure(&evil, &anchor), Err(RunFault::Link { at: 0 }));
        // …and the first step is anchored, so the same substitution at the head
        // is caught by C0 rather than by a link.
        let mut evil0 = links;
        evil0[0].inputs = model(9, 3);
        assert_eq!(check_run_structure(&evil0, &anchor), Err(RunFault::InitialAnchor));
    }

    /// GATE — **RT12-G (round 12): the index space has an END, and running off it
    /// is a named refusal rather than an overflow.**
    ///
    /// `first_step + i` was a plain `+`. Under debug assertions that PANICS — the
    /// auditor's process dies on a published anchor — and in release it WRAPS, so
    /// a run anchored near the top of the index space would have been accepted
    /// with the index sequence `…, u64::MAX, 0, 1, …`. At that point the indices
    /// no longer order the chain, which is the one obligation they carry.
    ///
    /// The wrapped sequence is asserted directly, so this gate records what the
    /// release build would have accepted rather than merely that a panic is gone.
    #[test]
    fn a_run_that_runs_off_the_end_of_the_index_space_is_refused() {
        let m = model(1, 3);
        let l = |step: u64| StepLink { step, inputs: m.clone(), outputs: Some(m.clone()) };
        let anchor =
            RunAnchor { c0: m.clone(), cn: m.clone(), first_step: u64::MAX, dataset: None };
        // The self-loop makes every OTHER obligation hold, so the index is the
        // only thing that can object.
        assert_eq!(check_run_structure(&[l(u64::MAX)], &anchor), Ok(()), "one step at the top");
        // WHAT RELEASE WOULD HAVE ACCEPTED: the wrapped successor.
        assert_eq!(u64::MAX.wrapping_add(1), 0, "the sequence the wrap produces");
        assert_eq!(
            check_run_structure(&[l(u64::MAX), l(0)], &anchor),
            Err(RunFault::IndexOverflow { at: 1 }),
            "a run that wraps the index space must be refused, not wrapped"
        );
        // …and the refusal is the OVERFLOW, not the index comparison: a wrapped
        // run whose second index is anything else is refused identically.
        assert_eq!(
            check_run_structure(&[l(u64::MAX), l(7)], &anchor),
            Err(RunFault::IndexOverflow { at: 1 })
        );
    }

    /// GATE — the degenerate shapes, so a run-level "accept" is never vacuous.
    #[test]
    fn an_empty_run_and_an_unlinked_step_are_refused() {
        let (links, anchor) = honest(1);
        assert_eq!(check_run_structure(&[], &anchor), Err(RunFault::Empty));
        let mut unlinked = links;
        unlinked[0].outputs = None;
        assert_eq!(
            check_run_structure(&unlinked, &anchor),
            Err(RunFault::MissingOutputs { at: 0 }),
            "the last step's outputs are C_N, so no step of a run may be unlinked"
        );
        // RT12 — **A MODEL WITH NO WEIGHTS.** Every comparison in the body is
        // over lists of roots, so an anchor with an empty master list had nothing
        // to compare and returned `Ok(())` for any sequence of empty links.
        assert_eq!(
            check_run_structure(
                &[StepLink { step: 0, inputs: vec![], outputs: Some(vec![]) }],
                &RunAnchor { c0: vec![], cn: vec![], first_step: 0, dataset: None },
            ),
            Err(RunFault::Arity { at: 0, declared: 0, expected: 1 }),
            "a run over a model with no weights is not a run"
        );
    }

    /// GATE — **ARITY, at each of the three places a master list is counted.**
    ///
    /// MUTATION: `replace match guard o.len() != n_masters with false` — which
    /// deletes the OUTPUTS arity check outright — survived the entire suite. Not
    /// because the run was then accepted: with the clause gone a wrong-length
    /// outputs list stops matching the next step's inputs and comes back as
    /// `Link`, or stops matching `C_N` and comes back as `FinalAnchor`. It
    /// survived because nothing asserted WHICH fault.
    ///
    /// That is the whole point of this function. Its doc says each of reuse,
    /// reorder, insert and delete "is refused here by a named fault rather than
    /// by an incidental arithmetic failure three arguments down", so the fault
    /// NAME is the contract and not a convenience — an auditor handed `Link`
    /// goes looking for a substituted model and finds a miscount. A test that
    /// asserts only `is_err()` cannot see the difference, and therefore does not
    /// gate this function at all.
    ///
    /// All three sites are covered in one test because they are the same clause
    /// written three times, and a mutation finding in one member of a family is
    /// a finding about the family.
    #[test]
    fn a_master_list_of_the_wrong_length_is_refused_as_arity_and_not_as_something_else() {
        let (links, anchor) = honest(2);

        // (1) THE FINAL ANCHOR's own arity, checked before the loop and reported
        // at index 0 because it is not about any particular step.
        let mut short_cn = anchor.clone();
        short_cn.cn.pop();
        assert_eq!(
            check_run_structure(&links, &short_cn),
            Err(RunFault::Arity { at: 0, declared: 2, expected: 3 }),
            "C_N declaring a different number of masters than C_0 is an arity fault"
        );

        // (2) A STEP'S INPUTS.
        let mut short_in = links.clone();
        short_in[1].inputs.pop();
        assert_eq!(
            check_run_structure(&short_in, &anchor),
            Err(RunFault::Arity { at: 1, declared: 2, expected: 3 }),
            "a step reading fewer masters than the run has is an arity fault, not a link fault"
        );

        // (3) A STEP'S OUTPUTS — the mutant's site. Without the clause this same
        // input comes back as `Link { at: 0 }`.
        let mut long_out = links;
        long_out[0].outputs.as_mut().expect("honest steps have outputs").push(root(0xEE));
        assert_eq!(
            check_run_structure(&long_out, &anchor),
            Err(RunFault::Arity { at: 0, declared: 4, expected: 3 }),
            "a step writing more masters than the run has is an arity fault, not a link fault"
        );
    }
}

