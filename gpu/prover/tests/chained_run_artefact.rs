//! **THE OUT-OF-PROCESS GATE FOR A TRAINING RUN.** A run proved by one process,
//! checked by a second process that has never seen a prover object.
//!
//! Every assertion drives the REAL EXECUTABLES via `std::process::Command`,
//! exactly as `tests/out_of_process_verify.rs` does for the inference path.
//! Nothing here calls a verifier in process.
//!
//! # The negative controls are the point
//!
//! A run artefact that only shows the happy path proves nothing, so most of this
//! file is refusals: a replayed step, a reordered pair, a step whose inputs are
//! not its predecessor's outputs, both anchors, a substituted batch, a shard
//! opening that does not reach the published root, and every truncation of every
//! file. Each refusal is paired with a control that shows the same machinery
//! ACCEPTS the honest version — otherwise "refused" is consistent with a verifier
//! that refuses everything.
//!
//! # Where the artefacts come from, and where they are SYNTHESISED
//!
//! Read this before reading the assertions, because it is the honest limit of
//! what these tests demonstrate.
//!
//! The prover produces a **one-step** run, and that is not a choice: `W' = W −
//! lr·grad` is exact field arithmetic, nothing re-quantizes the master, and the
//! post-update master therefore carries the gradient's dyadic scale — past the
//! budget `cast::magnitude_in_budget` enforces, so it has no fp8 shadow and no
//! second step can be built on it. `CHAINED_RUN_ARTEFACT.md` measures this and
//! `the_driver_never_writes_a_multi_step_run_it_could_not_verify` gates the
//! behaviour.
//!
//! So the controls that need `N ≥ 2` — reorder, and the broken link — run over a
//! second step artefact this file SYNTHESISES from the real one. What is real in
//! those tests: the file format, the executable, and the refusal. What is
//! synthetic: the second step's roots. They are named `synth_*` so no reader has
//! to take that on trust.

use std::path::{Path, PathBuf};
use std::process::Command;

use zkml_proto::run_artefact::{
    manifest_from_bytes, manifest_to_bytes, step_from_bytes, step_to_bytes, DatasetBindingWire,
    RunManifest, StepArtefact,
};
use zkml_proto::shard_bind::TokenOpening;

const PROVER: &str = env!("CARGO_BIN_EXE_zkml_train_run_prove");
const VERIFIER: &str = env!("CARGO_BIN_EXE_zkml_verify_train_run");

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "zkml-run-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()
    ));
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

/// Prove a run into a fresh directory; return `(dir, stdout)`.
fn prove(tag: &str, env: &[(&str, &str)]) -> (PathBuf, String) {
    let d = tmpdir(tag);
    let mut c = Command::new(PROVER);
    c.arg(&d);
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("run the prover binary");
    assert!(out.status.success(), "prover failed: {}", String::from_utf8_lossy(&out.stderr));
    (d, String::from_utf8_lossy(&out.stdout).to_string())
}

/// Run the verifier over a manifest and a list of step files, IN THE ORDER GIVEN.
/// Returns `(accepted, stdout)`.
fn verify(manifest: &Path, steps: &[PathBuf]) -> (bool, String) {
    let mut c = Command::new(VERIFIER);
    c.arg(manifest);
    for s in steps {
        c.arg(s);
    }
    let out = c.output().expect("run the verifier binary");
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

fn read_manifest(d: &Path) -> RunManifest {
    manifest_from_bytes(&std::fs::read(d.join("run.manifest")).expect("manifest"))
        .expect("the prover's manifest decodes")
}

fn read_step(d: &Path, i: u64) -> StepArtefact {
    step_from_bytes(&std::fs::read(d.join(format!("step{i:04}.artefact"))).expect("step"))
        .expect("the prover's step artefact decodes")
}

fn write_manifest(d: &Path, name: &str, m: &RunManifest) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, manifest_to_bytes(m)).expect("write");
    p
}

fn write_step(d: &Path, name: &str, s: &StepArtefact) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, step_to_bytes(s)).expect("write");
    p
}

fn flip(r: &[u8; 32]) -> [u8; 32] {
    let mut r = *r;
    r[0] ^= 0xff;
    r
}

/// A SYNTHETIC successor to a real step: it starts from that step's outputs, so
/// the pair is a structurally valid two-step run. Its own outputs are invented.
///
/// It exists because the prover cannot build a real one — see this file's module
/// doc — and it carries `argument_verified_in_process: false` so the artefact
/// itself says so.
fn synth_successor(prev: &StepArtefact) -> StepArtefact {
    let step = prev.step + 1;
    let ids = prev.ids();
    StepArtefact {
        step,
        inputs: prev.outputs.clone(),
        outputs: prev.outputs.iter().map(flip).collect(),
        token_ids: prev.token_ids.clone(),
        token_salt: prev.token_salt,
        // The commitment binds the STEP INDEX, so it has to be recomputed: reusing
        // the predecessor's would make every test below pass for the wrong reason.
        token_commitment: TokenOpening::new(&ids, prev.token_salt).commitment(step),
        shard: None,
        argument_verified_in_process: false,
        // NO STATEMENT AND NO PROOF, and that is the honest thing for a
        // synthesised step to carry: there is no argument behind it. The auditor
        // therefore checks this step STRUCTURALLY only, prints that it did, and
        // the tests below assert refusals that are structural. Handing it the
        // predecessor's statement would be a lie the auditor would catch — the
        // three joins compare the statement's roots, index and token commitment
        // against the artefact's — but it would also make these tests about the
        // join rather than about the run's shape, which is what they are for.
        statement: None,
        proof: None,
    }
}

/// A two-step structural fixture with the dataset DROPPED, so the only thing that
/// can refuse is the run's shape. Returns `(dir, manifest path, [step0, step1])`.
fn synth_two_step(tag: &str) -> (PathBuf, RunManifest, StepArtefact, StepArtefact) {
    let (d, _) = prove(tag, &[]);
    let mut s0 = read_step(&d, 0);
    s0.shard = None;
    let s1 = synth_successor(&s0);
    let m = RunManifest {
        c0: s0.inputs.clone(),
        cn: s1.outputs.clone(),
        first_step: 0,
        n_steps: 2,
        dataset: None,
    };
    (d, m, s0, s1)
}

// ---------------------------------------------------------------------------
// THE POSITIVE CONTROLS
// ---------------------------------------------------------------------------

/// **THE GATE.** A run proved by one process is accepted by another, from bytes.
#[test]
fn a_run_proved_by_one_process_is_checked_by_another() {
    let (d, stdout) = prove("ok", &[]);
    assert!(stdout.contains("RUN_ARTEFACT"), "the prover reports where it wrote: {stdout}");

    let m = read_manifest(&d);
    assert_eq!(m.n_steps, 1, "the default run is one step; see the module doc for why");
    assert_eq!(m.first_step, 0);
    assert!(!m.c0.is_empty(), "a run anchors a non-empty model");
    assert_eq!(m.c0.len(), m.cn.len(), "the anchors describe the same model");
    assert!(m.dataset.is_some(), "the artefact publishes its corpus");
    // VACUITY: if C0 == C_N the run trained nothing and every check below holds
    // trivially.
    assert_ne!(m.c0, m.cn, "the run must MOVE the model");

    let s0 = read_step(&d, 0);
    assert_eq!(s0.inputs, m.c0, "the first step starts at C0");
    assert_eq!(s0.outputs, m.cn, "…and the last ends at C_N");
    assert!(s0.tokens_open_their_commitment(), "the batch opens its published commitment");

    // OBLIGATION (1) IS IN THE FILE. Before it was, the two fields below were
    // absent and the roots above were prover-written strings bound to no proof.
    assert!(s0.statement.is_some(), "the step file carries its statement");
    assert!(s0.proof.is_some(), "…and its proof");

    let (ok, out) = verify(&d.join("run.manifest"), &[d.join("step0000.artefact")]);
    assert!(ok, "the honest run must be accepted out of process: {out}");
    assert!(out.contains("RUN ACCEPTED"), "{out}");
    // …and the auditor says it REPLAYED the argument rather than that it did not.
    assert!(
        out.contains("ARGUMENT was replayed in this process"),
        "the verifier must say that the step argument WAS replayed: {out}"
    );
    assert!(out.contains("argument REPLAYED HERE"), "…per step, too: {out}");
}

/// **THE §5.1a ATTACK, EXECUTED — and this is the control that only became
/// possible with obligation (1).**
///
/// Every structural check this program runs compares roots. Before the step
/// argument crossed, ALL of those roots were prover-written strings bound to no
/// proof, so a prover could move a master root in the artefact AND in the
/// manifest and the pair stayed self-consistent: indices consecutive, links
/// intact, both anchors matching. `CHAINED_RUN_ARTEFACT.md` §5.1a said in as many
/// words that such a run was accepted.
///
/// It is not any more. The statement's chain commitments are the roots the step's
/// own openings verify against (obligation 7), and the auditor compares them with
/// the artefact's declared outputs.
#[test]
fn a_consistently_relabelled_output_root_is_refused_out_of_process() {
    let (d, _) = prove("relabel", &[]);
    let mut s0 = read_step(&d, 0);
    let mut m = read_manifest(&d);

    // The CONTROL, first: unmutated, this pair is accepted.
    let (ok, out) = verify(&d.join("run.manifest"), &[d.join("step0000.artefact")]);
    assert!(ok, "the control must be accepted: {out}");

    // Move ONE output master root, in BOTH places, so nothing structural can see
    // it: the link is intact (there is one step), C_N still equals the declared
    // outputs, the indices are untouched and the batch still opens.
    s0.outputs[0] = flip(&s0.outputs[0]);
    m.cn = s0.outputs.clone();
    let mp = write_manifest(&d, "relabelled.manifest", &m);
    let sp = write_step(&d, "relabelled.artefact", &s0);
    let (ok, out) = verify(&mp, &[sp]);
    assert!(!ok, "a relabelled output root must be REFUSED: {out}");
    assert!(
        out.contains("not the step's chain commitments"),
        "…and refused BY THE PROOF BINDING, not by an anchor comparison it satisfies: {out}"
    );
}

/// A step whose PROOF does not verify is refused — the obligation itself, not one
/// of its joins. Splices a byte of the encoded proof.
///
/// The `argument_verified_in_process` flag is left TRUE, which is the point: the
/// prover's own claim about its own work is now contradicted by a check.
#[test]
fn a_step_whose_argument_does_not_verify_is_refused_out_of_process() {
    let (d, _) = prove("badproof", &[]);
    let mut s0 = read_step(&d, 0);
    let p = s0.proof.as_mut().expect("the honest step carries a proof");
    // A byte a third of the way in, so the mutation lands in the argument's
    // payload rather than in a leading length prefix (which would be a DECODE
    // refusal, a weaker statement than an argument refusal).
    let i = p.len() / 3;
    p[i] ^= 0x01;
    assert!(s0.argument_verified_in_process, "the prover's claim is left as it was");
    let sp = write_step(&d, "badproof.artefact", &s0);
    let (ok, out) = verify(&d.join("run.manifest"), &[sp]);
    assert!(!ok, "a tampered proof must be REFUSED: {out}");
    assert!(
        out.contains("ARGUMENT does not verify") || out.contains("proof:"),
        "…as an argument or decode refusal: {out}"
    );
}

/// Half a crossing is not a crossing: a file carrying a statement and no proof
/// must not decode at all.
#[test]
fn a_step_file_with_a_statement_and_no_proof_does_not_decode() {
    let (d, _) = prove("halfcross", &[]);
    let mut s0 = read_step(&d, 0);
    s0.proof = None;
    // `step_to_bytes` will happily write it; `step_from_bytes` is where the
    // both-or-neither rule lives, so the auditor gets a DECODE refusal.
    let sp = write_step(&d, "halfcross.artefact", &s0);
    let (ok, out) = verify(&d.join("run.manifest"), &[sp]);
    assert!(!ok, "a half-crossed step file must be REFUSED: {out}");
}

/// **THE CONTROL FOR EVERY STRUCTURAL REFUSAL BELOW.** The synthetic two-step run
/// is accepted, so a refusal in the tests that follow is about the mutation and
/// not about the fixture.
#[test]
fn the_synthetic_two_step_control_is_accepted() {
    let (d, m, s0, s1) = synth_two_step("synth-ok");
    let mp = write_manifest(&d, "synth.manifest", &m);
    let p0 = write_step(&d, "synth0.artefact", &s0);
    let p1 = write_step(&d, "synth1.artefact", &s1);
    let (ok, out) = verify(&mp, &[p0, p1]);
    assert!(ok, "the synthetic two-step run must be structurally accepted: {out}");
}

// ---------------------------------------------------------------------------
// THE NEGATIVE CONTROLS
// ---------------------------------------------------------------------------

/// **REUSE.** The same proven step presented twice.
///
/// This one needs no synthesis: the file is the prover's own, presented twice,
/// which is exactly the attack. Refused by the step INDEX — the check
/// `TRAINING_CROSS_STEP.md` §6.2 added precisely because a zero-gradient step is
/// a self-loop the link alone would accept any number of times.
#[test]
fn a_replayed_step_is_refused_out_of_process() {
    let (d, _) = prove("reuse", &[]);
    let mut m = read_manifest(&d);
    m.n_steps = 2;
    let mp = write_manifest(&d, "reuse.manifest", &m);
    let s = d.join("step0000.artefact");
    let (ok, out) = verify(&mp, &[s.clone(), s]);
    assert!(!ok, "one proof presented twice is not two steps: {out}");
    assert!(out.contains("StepIndex"), "the INDEX must be what refuses it: {out}");
}

/// **REORDER.** Step 1 presented before step 0.
///
/// Two arms, because the indices and the link are independent obligations: as
/// presented the indices refuse it, and after renumbering — so the indices are
/// innocent — the anchor and then the link do.
#[test]
fn a_reordered_pair_is_refused_out_of_process() {
    let (d, m, s0, s1) = synth_two_step("reorder");
    let mp = write_manifest(&d, "reorder.manifest", &m);
    let p0 = write_step(&d, "r0.artefact", &s0);
    let p1 = write_step(&d, "r1.artefact", &s1);

    let (ok, out) = verify(&mp, &[p1, p0]);
    assert!(!ok, "a reordered run must be refused: {out}");
    assert!(out.contains("StepIndex"), "the indices refuse it first: {out}");

    // Renumber the swapped pair so the indices say nothing, and the structure has
    // to carry the refusal on its own.
    let mut a = s1.clone();
    a.step = 0;
    a.token_commitment = TokenOpening::new(&a.ids(), a.token_salt).commitment(0);
    let mut b = s0.clone();
    b.step = 1;
    b.token_commitment = TokenOpening::new(&b.ids(), b.token_salt).commitment(1);
    let pa = write_step(&d, "r0b.artefact", &a);
    let pb = write_step(&d, "r1b.artefact", &b);
    let (ok, out) = verify(&mp, &[pa, pb]);
    assert!(!ok, "a renumbered reorder must still be refused: {out}");
    assert!(
        out.contains("InitialAnchor") || out.contains("Link"),
        "…by the anchor or the link, not the index: {out}"
    );
}

/// **A STEP WHOSE INPUT WEIGHTS ARE NOT ITS PREDECESSOR'S OUTPUT.**
///
/// The successor's `inputs` are moved off the predecessor's `outputs` by one bit.
/// Everything else — indices, both anchors, the batch — is untouched, so `Link`
/// is the only obligation left to fail.
#[test]
fn a_step_that_does_not_start_from_its_predecessors_output_is_refused_out_of_process() {
    let (d, m, s0, s1) = synth_two_step("link");
    let mut evil = s1.clone();
    evil.inputs = s1.inputs.iter().map(flip).collect();
    let mp = write_manifest(&d, "link.manifest", &m);
    let p0 = write_step(&d, "l0.artefact", &s0);
    let p1 = write_step(&d, "l1.artefact", &evil);
    let (ok, out) = verify(&mp, &[p0, p1]);
    assert!(!ok, "a step that does not continue its predecessor must be refused: {out}");
    assert!(out.contains("Link"), "the LINK must be what refuses it: {out}");
}

/// **THE PUBLISHED ANCHORS**, both ends. Without them the chain proves internal
/// consistency about no particular model.
#[test]
fn a_run_that_starts_or_ends_somewhere_else_is_refused_out_of_process() {
    let (d, _) = prove("anchor", &[]);
    let m = read_manifest(&d);
    let s = d.join("step0000.artefact");

    let bad_c0 = RunManifest { c0: m.c0.iter().map(flip).collect(), ..m.clone() };
    let (ok, out) = verify(&write_manifest(&d, "c0.manifest", &bad_c0), &[s.clone()]);
    assert!(!ok, "a run that does not start at the published C0: {out}");
    assert!(out.contains("InitialAnchor"), "{out}");

    let bad_cn = RunManifest { cn: m.cn.iter().map(flip).collect(), ..m };
    let (ok, out) = verify(&write_manifest(&d, "cn.manifest", &bad_cn), &[s]);
    assert!(!ok, "a run that stops where the numbers look good: {out}");
    assert!(out.contains("FinalAnchor"), "{out}");
}

/// **A SUBSTITUTED BATCH.** The ids the auditor is handed are not the ids the
/// step's statement committed to.
///
/// Out of process this is the ONLY thing tying the shard proof to the step, so it
/// is load-bearing rather than belt-and-braces: without it the shard opening would
/// establish that some sequence sits at the scheduled slot, about which the step
/// has said nothing.
#[test]
fn a_batch_that_is_not_the_one_the_statement_committed_is_refused_out_of_process() {
    let (d, _) = prove("batch", &[]);
    let mut s = read_step(&d, 0);
    s.token_ids[0] ^= 1;
    let p = write_step(&d, "batch.artefact", &s);
    let (ok, out) = verify(&d.join("run.manifest"), &[p]);
    assert!(!ok, "a substituted batch must be refused: {out}");
    assert!(out.contains("token commitment"), "{out}");
}

/// **THE DATASET BINDING IS LIVE**, in both directions: a shard opening that does
/// not reach the published root is refused, and with the dataset dropped from the
/// manifest the SAME run is accepted — so the refusal is the dataset binding and
/// not something else.
#[test]
fn a_shard_opening_that_does_not_reach_the_published_root_is_refused_out_of_process() {
    let (d, _) = prove("shard", &[]);
    let m = read_manifest(&d);
    let s = read_step(&d, 0);
    let mut evil = s.clone();
    let paths = &mut evil.shard.as_mut().expect("the artefact carries an opening").paths;
    assert!(!paths[0].is_empty(), "the corpus is deeper than one leaf");
    paths[0][0] = flip(&paths[0][0]);
    let p = write_step(&d, "shard.artefact", &evil);
    let (ok, out) = verify(&d.join("run.manifest"), &[p.clone()]);
    assert!(!ok, "a shard opening that does not reach H_D must be refused: {out}");
    assert!(
        out.contains("NotAtScheduledPosition"),
        "…by the Merkle check against the published root, and named as such: {out}"
    );

    // MUTATION ARM. Same broken opening, no published dataset: accepted.
    let no_data = RunManifest { dataset: None, ..m };
    let (ok, out) = verify(&write_manifest(&d, "nodata.manifest", &no_data), &[p]);
    assert!(ok, "without a published dataset the same run is accepted: {out}");

    // …and a run WITH a dataset but WITHOUT an opening must be refused, or the
    // binding is optional in practice however it is declared.
    let mut no_shard = s;
    no_shard.shard = None;
    let p2 = write_step(&d, "noshard.artefact", &no_shard);
    let (ok, out) = verify(&d.join("run.manifest"), &[p2]);
    assert!(!ok, "a published dataset must be opened at every step: {out}");
    assert!(out.contains("needs a shard opening"), "{out}");
}

/// **RT13-C — A DEGENERATE DATASET BINDING IS A REFUSAL, NOT AN ABORT**, in the
/// binary an auditor actually runs.
///
/// Round 12's RT12-C found `DatasetCommitment { seq_len: 0 }` killing
/// `verify_run`'s process in `chunks(0)`, and fixed it where the conversion
/// lives: `TokenOpening::as_sequences` returns empty at `seq_len == 0` and lets
/// `verify_shard`'s `EmptyDataset` row do the refusing. Its doc comment names
/// "the caller that matters" as `train_run::verify_run`.
///
/// It was not the caller that mattered. `zkml_verify_train_run` — the only
/// program in this tree that reads a published run from bytes — did the chunking
/// INLINE and never called the guarded conversion, so the fixed defect was still
/// live one directory over, in the process an auditor points at an untrusted
/// file. That is the fourth time in this repository a fix has survived in a twin
/// (`fix one, grep for siblings`), and the first time the twin was the one facing
/// the adversary.
///
/// Every field of the published binding is swept, not only the one that broke:
/// the point of the gate is that no value an adversary can write into the file
/// makes the auditor's process die. Each arm asserts BOTH halves — a clean
/// refusal AND the absence of a panic — because a fix that turned the abort into
/// an acceptance would be strictly worse than the abort.
#[test]
fn a_degenerate_dataset_binding_is_refused_and_never_aborts_the_auditor() {
    let (d, _) = prove("degenerate", &[]);
    let m = read_manifest(&d);
    let step = d.join("step0000.artefact");
    let honest = m.dataset.expect("the artefact publishes its corpus");

    // The control: unmodified, this run is ACCEPTED. Without it every refusal
    // below is consistent with a verifier that refuses everything.
    let (ok, out) = verify(&d.join("run.manifest"), &[step.clone()]);
    assert!(ok, "control: the honest run is accepted: {out}");

    let cases: [(&str, zkml_proto::run_artefact::DatasetBindingWire); 6] = [
        // THE ABORT. `seq_len` frames the chunking, and `chunks(0)` panics.
        ("seq_len=0", DatasetBindingWire { seq_len: 0, ..honest }),
        ("n_seq=0", DatasetBindingWire { n_seq: 0, ..honest }),
        ("workers=0", DatasetBindingWire { workers: 0, ..honest }),
        ("seqs_per_worker=0", DatasetBindingWire { seqs_per_worker: 0, ..honest }),
        ("worker>=workers", DatasetBindingWire { worker: honest.workers, ..honest }),
        ("all at once", DatasetBindingWire { n_seq: 0, seq_len: 0, workers: 0, ..honest }),
    ];
    for (tag, dataset) in cases {
        let bad = RunManifest { dataset: Some(dataset), ..m.clone() };
        let mp = write_manifest(&d, &format!("degen-{}.manifest", tag.replace(['=', '>', ' '], "_")), &bad);
        let out = Command::new(VERIFIER)
            .arg(&mp)
            .arg(&step)
            .output()
            .expect("run the verifier binary");
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        // A PANIC is exit code 101 on unix and writes to stderr. A refusal is
        // exit code 1 with `RUN REFUSED` on stdout. They are the same "it did not
        // accept" to a shell script and completely different facts to an auditor.
        assert!(
            !stderr.contains("panicked"),
            "{tag}: a published dataset binding must not abort the auditor: {stderr}"
        );
        assert!(
            stdout.contains("RUN REFUSED"),
            "{tag}: …and it must be REFUSED, in as many words: {stdout} {stderr}"
        );
        assert_eq!(out.status.code(), Some(1), "{tag}: a refusal is exit 1, not a signal");
    }
}

/// **THE MANIFEST'S STEP COUNT.** A prover must not publish a run of `N` and hand
/// the auditor a prefix of it that happens to chain.
#[test]
fn a_prefix_of_a_longer_run_is_refused_out_of_process() {
    let (d, m, s0, s1) = synth_two_step("prefix");
    let mp = write_manifest(&d, "prefix.manifest", &m);
    let p0 = write_step(&d, "p0.artefact", &s0);
    let _p1 = write_step(&d, "p1.artefact", &s1);
    let (ok, out) = verify(&mp, &[p0]);
    assert!(!ok, "one step of a two-step run must be refused: {out}");
    assert!(out.contains("declares 2"), "{out}");
}

/// **MALFORMED INPUT IS A REFUSAL, NOT A CRASH.** Every truncation of both files,
/// plus a trailing byte, plus a manifest handed where a step belongs.
#[test]
fn malformed_artefacts_are_refused_and_never_crash_the_verifier() {
    let (d, _) = prove("malformed", &[]);
    let mbytes = std::fs::read(d.join("run.manifest")).unwrap();
    let sbytes = std::fs::read(d.join("step0000.artefact")).unwrap();

    // Truncations, sampled: every length is O(n) processes and this is a test
    // that has to finish. The exhaustive per-byte sweep is a unit gate
    // (`run_artefact::tests`), which is where it costs nothing.
    for n in (0..mbytes.len()).step_by(7).chain([mbytes.len() - 1]) {
        let p = d.join("trunc.manifest");
        std::fs::write(&p, &mbytes[..n]).unwrap();
        let (ok, out) = verify(&p, &[d.join("step0000.artefact")]);
        assert!(!ok, "a manifest truncated to {n} bytes must be refused: {out}");
    }
    for n in (0..sbytes.len()).step_by(11).chain([sbytes.len() - 1]) {
        let p = d.join("trunc.artefact");
        std::fs::write(&p, &sbytes[..n]).unwrap();
        let (ok, out) = verify(&d.join("run.manifest"), &[p]);
        assert!(!ok, "a step truncated to {n} bytes must be refused: {out}");
    }
    // THE MAGIC IS LOAD-BEARING: a manifest where a step belongs.
    let (ok, out) = verify(&d.join("run.manifest"), &[d.join("run.manifest")]);
    assert!(!ok, "a manifest is not a step artefact: {out}");
    // …and a missing file.
    let (ok, out) = verify(&d.join("nope.manifest"), &[d.join("step0000.artefact")]);
    assert!(!ok, "a missing file is a refusal: {out}");

    // `--expect-reject` inverts the verdict, so the refusals above are a real
    // exit code and not an artefact of how this test reads one.
    let p = d.join("trunc.artefact");
    std::fs::write(&p, &sbytes[..3]).unwrap();
    let out = Command::new(VERIFIER)
        .arg(d.join("run.manifest"))
        .arg(&p)
        .arg("--expect-reject")
        .output()
        .expect("run the verifier");
    assert!(out.status.success(), "--expect-reject must SUCCEED on a refused run");
}

/// **THE DRIVER NEVER WRITES A RUN IT COULD NOT VERIFY.**
///
/// Asked for two steps, the prover must either produce a two-step run that the
/// second process accepts, or stop with the wall report and write nothing. What
/// it must never do is emit a multi-step artefact whose steps it could not
/// verify in process.
///
/// Phrased as a disjunction on purpose. Today the wall always fires
/// (`CHAINED_RUN_ARTEFACT.md`); if the update is ever re-quantized so that a
/// successor exists, this gate keeps passing and the artefact directory simply
/// has two steps in it.
#[test]
fn the_driver_never_writes_a_multi_step_run_it_could_not_verify() {
    let d = tmpdir("wall");
    let out = Command::new(PROVER)
        .arg(&d)
        .env("ZKML_STEPS", "2")
        .env("ZKML_RUN_WALL_IS_EXPECTED", "1")
        .output()
        .expect("run the prover binary");
    assert!(out.status.success(), "the driver must stop cleanly, not die");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();

    if stdout.contains("CHAIN_WALL") {
        assert!(
            !d.join("run.manifest").exists(),
            "a run that could not be built must leave NO artefact behind"
        );
        // The report has to name the quantity, or the next reader re-derives it.
        assert!(
            stderr.contains("master_frac") && stderr.contains("dyadic"),
            "the wall report must say WHY, in terms of the master's dyadic form: {stderr}"
        );
        return;
    }
    // The wall was closed. Then the two-step run must exist and check out.
    let m = read_manifest(&d);
    assert_eq!(m.n_steps, 2);
    let (ok, out) = verify(
        &d.join("run.manifest"),
        &[d.join("step0000.artefact"), d.join("step0001.artefact")],
    );
    assert!(ok, "a two-step run the driver wrote must be accepted: {out}");
}
