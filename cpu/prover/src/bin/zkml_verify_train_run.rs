//! **AUDITOR SIDE of the chained training run.** Read a run manifest and a list
//! of step artefacts, check the run, exit 0 or 1. No prover object is
//! constructed anywhere in this program.
//!
//! ```text
//!   cargo run --release --bin zkml_verify_train_run -- /tmp/run/run.manifest /tmp/run/step0000.artefact
//!   ... --expect-reject          # assert the run is REFUSED, and treat acceptance as the failure
//! ```
//!
//! The steps are checked IN THE ORDER GIVEN. That is deliberate: presenting them
//! in the wrong order, or presenting one twice, is an attack, and the program has
//! to be able to see it rather than sorting it away.
//!
//! # What this program establishes
//!
//! `train_run`'s five obligations — all five:
//!
//! | # | obligation | here? |
//! |---|---|---|
//! | 1 | every step's own ARGUMENT verifies | **yes**, when the step file carries a statement and a proof |
//! | 2 | the indices are `first_step, first_step+1, …` | yes |
//! | 3 | each step's committed outputs are the next step's committed inputs | yes |
//! | 4 | the first inputs are `C₀` and the last outputs are `C_N` | yes |
//! | 5 | each batch opens into `H_D` at the schedule's slot | yes |
//!
//! and one obligation that is normally the step argument's, which has to be
//! re-established here because the argument is not replayed: that the batch the
//! shard check runs against is the batch the step's STATEMENT committed to. The
//! statement's `TokenCommitment` is in the file and the ids are recomputed
//! against it ([`StepArtefact::tokens_open_their_commitment`]). Without that the
//! shard proof would say some sequence sits at the scheduled slot, about which
//! the step has said nothing.
//!
//! # What obligation (1) crossing changes, stated plainly
//!
//! It changes the answer to the sharpest question a reader could ask of the old
//! version of this program: *does anything here say a training run happened?*
//!
//! It did not. The master roots in a step file were prover-written strings bound
//! to no proof, so the structural checks — indices, links, both anchors — ran
//! over declared data and a prover that had never run a step could write a set of
//! files this program accepted (`CHAINED_RUN_ARTEFACT.md` §5.1a).
//!
//! Now, for every step whose file carries a statement and a proof, the program
//! **rebuilds the statement, decodes the proof, and replays the step argument**
//! under `VerifyPolicy::CHAINED`. Three joins make that a statement about THIS
//! run rather than about some proof:
//!
//!   * the statement's canonical master flattening must EQUAL the artefact's
//!     declared `inputs`, and its chain commitments the declared `outputs` — so
//!     the roots the structural checks compare are the roots the step's own
//!     openings verify against;
//!   * the statement's step index must equal the artefact's;
//!   * the statement's token commitment must equal the artefact's, which is the
//!     one the batch already has to open.
//!
//! What was true before is still true: the program refuses a reordered, replayed,
//! unanchored, unscheduled or mis-batched run on its own. `argument_verified_in_
//! process` is still printed, still a prover assertion, and is now printed
//! beside the auditor's own verdict rather than instead of one.
//!
//! A step file with no statement is still accepted structurally, and the program
//! says so per step and in its final line. That is deliberate: refusing it would
//! be a different program, and an auditor that cannot tell "checked" from "not
//! checked" is the failure this file's history is about.
//!
//! # This binary is NOT a minimal TCB
//!
//! `zkml_verify_file` links no prover symbol and there is a link-level gate that
//! says so. This one links `zkml-proto`, because `train_run::check_run_structure`
//! and `shard_bind::verify_shard` live there. Both are pure data logic —
//! comparisons, an index derivation and a Keccak Merkle path — and moving them
//! into `zkml-reduction` would let the same gate apply here. That is the obvious
//! next step and it is not done.

use std::process::ExitCode;

use zkml_proto::resident::model::train_sound::VerifyPolicy;
use zkml_proto::run_artefact::{manifest_from_bytes, step_from_bytes, StepArtefact};
use zkml_proto::shard_bind::{verify_shard, TokenOpening};
use zkml_proto::train_boundary::verify_train_step_statement;
use zkml_proto::train_run::check_run_structure;
use zkml_proto::train_wire::train_proof_from_bytes;
use zkml_verifier::train_step::TrainStepStatement;

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let expect_reject = args.iter().any(|a| a == "--expect-reject");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if paths.len() < 2 {
        eprintln!(
            "usage: zkml_verify_train_run <run.manifest> <step.artefact>... [--expect-reject]"
        );
        return ExitCode::from(2);
    }

    // A REFUSAL, not a crash. Every decoder below is total
    // (`zkml_verifier::wire`), so a truncated or forged file lands here.
    let verdict = (|| -> Result<bool, String> {
        let manifest =
            manifest_from_bytes(&read(paths[0])?).map_err(|e| format!("manifest: {e:?}"))?;
        let steps: Vec<StepArtefact> = paths[1..]
            .iter()
            .map(|p| {
                step_from_bytes(&read(p)?).map_err(|e| format!("{p}: {e:?}"))
            })
            .collect::<Result<_, _>>()?;

        println!(
            "run: {} steps presented, manifest declares {}, first_step {}, {} masters, dataset {}",
            steps.len(),
            manifest.n_steps,
            manifest.first_step,
            manifest.c0.len(),
            if manifest.dataset.is_some() { "published" } else { "NONE (weaker protocol)" },
        );
        for s in &steps {
            println!(
                "  step {}: {} tokens, argument {}, prover CLAIMS \
                 argument_verified_in_process={}",
                s.step,
                s.token_ids.len(),
                if s.statement.is_some() { "REPLAYED HERE" } else { "NOT PRESENT (structure only)" },
                s.argument_verified_in_process,
            );
        }

        // The manifest's own step count. Without this a prover publishes a run of
        // N and hands the auditor a prefix of it that happens to chain.
        if steps.len() as u64 != manifest.n_steps {
            return Err(format!(
                "the manifest declares {} steps and {} were presented",
                manifest.n_steps,
                steps.len()
            ));
        }

        // OBLIGATIONS 2, 3 and 4, in the order they are presented.
        let links: Vec<_> = steps.iter().map(|s| s.link()).collect();
        check_run_structure(&links, &manifest.anchor()).map_err(|f| format!("{f:?}"))?;

        for (i, s) in steps.iter().enumerate() {
            // THE JOIN. In process this is the step argument's; out of process it
            // is the only thing tying the ids below to the step's statement.
            if !s.tokens_open_their_commitment() {
                return Err(format!(
                    "step {i}: the batch does not open the token commitment its statement \
                     published"
                ));
            }
            // OBLIGATION 1 — the step's own ARGUMENT, replayed in this process.
            if let (Some(sb), Some(pb)) = (&s.statement, &s.proof) {
                let stmt = TrainStepStatement::from_bytes(sb)
                    .map_err(|e| format!("step {i}: statement: {e:?}"))?;
                let proof = train_proof_from_bytes(pb)
                    .map_err(|e| format!("step {i}: proof: {e:?}"))?;
                // THE THREE JOINS. Without them the argument would verify some
                // step, about which this run's structural checks have said
                // nothing — the same shape of gap as a shard opening that proves
                // SOME sequence sits at the scheduled slot.
                if stmt.step != s.step {
                    return Err(format!(
                        "step {i}: the statement declares step {} and the artefact {}",
                        stmt.step, s.step
                    ));
                }
                if stmt.input_roots() != s.inputs {
                    return Err(format!(
                        "step {i}: the artefact's declared INPUT masters are not the ones the \
                         statement commits to"
                    ));
                }
                if stmt.next_roots.as_deref() != Some(&s.outputs[..]) {
                    return Err(format!(
                        "step {i}: the artefact's declared OUTPUT masters are not the step's \
                         chain commitments"
                    ));
                }
                if stmt.tokens_digest != s.token_commitment.digest
                    || stmt.tokens_len != s.token_commitment.n_tokens
                {
                    return Err(format!(
                        "step {i}: the statement's token commitment is not the artefact's"
                    ));
                }
                let ids = s.ids();
                let opening = TokenOpening::new(&ids, s.token_salt);
                if !verify_train_step_statement(&stmt, &proof, &opening, VerifyPolicy::CHAINED) {
                    return Err(format!("step {i}: the step ARGUMENT does not verify"));
                }
            }

            // OBLIGATION 5.
            if let Some(d) = &manifest.dataset {
                let Some(op) = &s.shard else {
                    return Err(format!("step {i}: a published dataset needs a shard opening"));
                };
                let b = d.binding();
                // THROUGH `StepArtefact::sequences`, never chunked inline: a
                // published `seq_len == 0` used to reach `chunks(0)` here and
                // kill this process (red-team round 13). The guard lives in
                // `TokenOpening::as_sequences` and the refusal in `verify_shard`.
                let seqs = s.sequences(b.dataset.seq_len);
                verify_shard(
                    &b.dataset,
                    &b.kappa,
                    b.workers,
                    b.seqs_per_worker,
                    s.step,
                    b.worker,
                    &seqs,
                    op,
                )
                .map_err(|f| format!("step {i}: shard {f:?}"))?;
            }
        }
        Ok(!steps.is_empty() && steps.iter().all(|s| s.statement.is_some()))
    })();

    match &verdict {
        Ok(replayed) => println!(
            "RUN ACCEPTED (structure, both anchors, batch commitments, dataset schedule){}",
            if *replayed {
                ", AND every step's own ARGUMENT was replayed in this process."
            } else {
                ". The per-step ARGUMENTS were NOT replayed — no step file carried one."
            }
        ),
        Err(why) => println!("RUN REFUSED: {why}"),
    }
    match (verdict.is_ok(), expect_reject) {
        (true, false) | (false, true) => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    }
}
