//! **THE AUDITOR'S PRODUCER.** Derive a `ModelExpectation` from a checkpoint and
//! write it to a file. Reads no proof, produces no proof, and never opens a
//! `.zkp`.
//!
//! ```text
//!   cargo run --release --bin zkml_expect_from_model -- /tmp/model.zkexp
//!   cargo run --release -p zkml-reduction --bin zkml_verify_file \
//!       -- /tmp/proof.zkp --expect /tmp/model.zkexp
//! ```
//!
//! …and, for a model whose weights the auditor may not see (Route 2):
//!
//! ```text
//!   # the OWNER, once:
//!   ZKML_HIDE_SEEDS=/secret/seed cargo run --release --bin zkml_expect_from_model \
//!       -- --register /pub/model.zkreg
//!   # the AUDITOR, per run, holding no weights:
//!   cargo run --release --bin zkml_expect_from_model \
//!       -- /tmp/model.zkexp --registered /pub/model.zkreg --out-token 12366
//! ```
//!
//! # THE AUDITOR IS RESPONSIBLE FOR OBTAINING THIS FILE INDEPENDENTLY
//!
//! Not from the prover. Not out of the same tarball as the proof. The entire
//! value of `--expect` is that the pinned fields come from somewhere the auditor
//! trusts — for an open-weights model, from the published checkpoint, which the
//! auditor downloads itself and commits itself. An expectation file handed over
//! by the party being audited reintroduces exactly the defect it exists to close.
//!
//! # What it derives, and from what
//!
//! | pinned field | derived from |
//! |---|---|
//! | every layer root, `w_unemb_root` | committing the auditor's own copy of the weights, with the same PCS parameters and the same public layout |
//! | `LeafFracs` | reading the exponents off those same weights (`layer_leaf_fracs`) |
//! | `dims`, `rope` | the model's published configuration |
//! | `x0_root`, `x0_frac` | committing the input activation the auditor itself computed |
//! | `min_pcs_queries` | the auditor's own soundness policy, defaulting to the protocol floor |
//! | `min_soundness_epoch` | the auditor's own PROTOCOL policy — which verifier it will accept a verdict from, defaulting to the epoch of the code that derived the file (`ZKML_MIN_SOUNDNESS_EPOCH` to override) |
//!
//! Nothing here needs a forward pass, row scales or any witness: the commitments
//! are over WEIGHTS, and the leaf exponents are a property of the weights alone.
//! At real widths the dominant cost is the commit, the same one the prover pays
//! once and amortises.
//!
//! # The model it reads
//!
//! `zkml_proto::toy_model` — the synthetic checkpoint the out-of-process demo
//! runs on, scaled by the same `ZKML_*` knobs as `zkml_prove_to_file`. That is
//! the stand-in for "the published checkpoint" and it is what makes the round
//! trip testable end to end. A producer for a real `.zkll` checkpoint is the
//! obvious next step and is deliberately not in this pass: it needs the loader,
//! not a different design.
//!
//! # The tokens
//!
//! `token_ids` and `w_embed_root` are derived like everything else above: the
//! prompt is the auditor's own (here, `ToyModel::token_ids`, the shared stand-in
//! for "the input I asked about"), and the embedding table is committed from the
//! auditor's own copy of the checkpoint.
//!
//! `--eos-ids <t0,t1,...>` is the third member of that set and the same class:
//! the PUBLIC end-of-sequence tokens the auditor allows the claimed span to stop
//! on. Empty (the default) pins "the span must fill the window". For Llama 3
//! Instruct it is `128009,128001`. The verifier evaluates the stop rule against
//! the STATEMENT's copy, so a set nobody pinned is a set the prover chose.
//!
//! `prompt_len` / `response` are the ONE pair an auditor cannot derive — they
//! are the CLAIM being made to it, not a property of the checkpoint. `--response`
//! takes the tokens the prover advertised (`zkml_prove_to_file` prints
//! `RESPONSE=`), and the point of the exercise is that the proof then has to
//! establish them: this is where the auditor says *this is the text I was
//! shown*. `--prompt-len` defaults to the whole sequence, which is the
//! one-token prefill-argmax convention this binary always had.
//!
//! **NOT DERIVED HERE, deliberately.** Re-running the model and writing down
//! whatever it produced would make the expectation a copy of the prover's own
//! answer, which pins nothing. The auditor asserts the response; the proof is
//! what has to establish it.
//!
//! What IS derived from the asserted response is its CONSEQUENCE. Below
//! `prompt_len < seq` the positions past the prompt carry the response — that is
//! what the statement's teacher-forcing check says, `response[i] ==
//! token_ids[prompt_len + i]` — so `token_ids` past the prompt, and `x0` with
//! them, are rebuilt here rather than taken from `ToyModel`'s fixture
//! continuation. Still no model run: a gather out of the auditor's own
//! embedding table. A prover that generated a different response produces a
//! different `x0_root` and is refused one step before the `response`
//! comparison.
//!
//! # THE CLOSED-WEIGHTS ARMS — `--register` and `--registered`
//!
//! Everything above describes an auditor that HOLDS THE CHECKPOINT. A closed-
//! weights model has no such auditor, and hiding defeats the mechanism outright:
//! a hiding root is fresh entropy, so re-deriving and recognising it is
//! impossible by construction (`ModelExpectation::check`, `hiding.weights`).
//! Route 2 of `docs/findings/model-pin-under-hiding.md` splits the file's
//! derivation between two parties, and this binary serves both — the same
//! commitments, from the same weights, with the role in the flag:
//!
//! | arm | who runs it | reads | writes |
//! |---|---|---|---|
//! | (none) | an auditor with the published checkpoint | the weights | a `Derived` expectation, roots re-derived OPEN |
//! | `--register <file>` | the MODEL OWNER, once, with `ZKML_HIDE_SEEDS` set | the weights | a [`ModelRegistration`]: the same roots, HIDING and reproducible, plus the fracs/dims/rope an auditor needs — to be signed and published |
//! | `--registered <file>` | an auditor with NO weights | the registration + its own prompt | a `Registered` expectation. Commits nothing at all |
//!
//! The two are exclusive in one process, and deliberately: one party writing a
//! registration and then pinning against it is both roles at once, which is the
//! arrangement the route exists to avoid.
//!
//! # What it still does NOT pin
//!
//! `logits_value`. It is DERIVED by the verifier from the head's revealed logits
//! row, so there is nothing for an auditor to know in advance.

use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::resident::attn::sound::n_head_vars;
use zkml_proto::resident::model::sound::layer_leaf_fracs;
use zkml_proto::toy_model::{env_or, ToyModel};
use zkml_verifier::expectation::{
    LayerExpectation, ModelExpectation, ModelRegistration, PinMode,
};
use zkml_verifier::sound_inference::{Dims, LayerRoots, MIN_PCS_QUERIES};
use zkml_verifier::Root;

/// Commit one polynomial and keep only the root. The prover state is dropped
/// immediately: an auditor derives commitments, it never opens them.
///
/// `hide` is the REGISTRAR's arm (`--register`): a registered root is a hiding
/// root, drawn with the pad `zkml_proto::hide_seed` derives from
/// `ZKML_HIDE_SEEDS`, which is what makes it the SAME root the prover's own
/// commit will produce. An auditor re-deriving an OPEN-weights expectation passes
/// `false` and this is the call it always was.
///
/// **THE REGISTERED SCOPE**, the registrar's half of it: a derived pad is opt-in
/// per COMMITMENT (`zkml_proto::hide_seed::registered_scope`), and every tensor
/// that reaches this function is one the registration publishes. Without the
/// guard the roots here would be fresh OS entropy and the file would pin a
/// commitment no prover can ever produce — which is `--register`'s one job.
fn root(pcs: &LigeroPcs, evals: &[B], n_vars: usize, hide: bool) -> Root {
    let pad = zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide);
    let _registered = zkml_proto::hide_seed::registered_scope();
    let (_prover, c) = pcs.commit_with_pad(evals, n_vars, pad);
    c.root
}

/// The FUSED attention-projection commitment: the head slices concatenated,
/// zero-padded to a power-of-two block count, head index in the HIGH vars.
///
/// This mirrors `resident::model::sound::commit_heads`, which is private to the
/// prover. That is deliberate rather than an oversight to fix: the layout is
/// public protocol, the auditor's job is to reproduce it from the spec, and a
/// drift between the two shows up as a REFUSED round trip rather than as two
/// halves of one function agreeing with themselves.
fn fused_root(pcs: &LigeroPcs, heads: &[Vec<B>], n_vars: usize, hide: bool) -> Root {
    let hv = n_head_vars(heads.len());
    let mut fused = vec![B::from(0u64); (1usize << n_vars) << hv];
    for (h, e) in heads.iter().enumerate() {
        assert_eq!(e.len(), 1usize << n_vars, "head slice shape");
        fused[h << n_vars..(h + 1) << n_vars].copy_from_slice(e);
    }
    root(pcs, &fused, n_vars + hv, hide)
}

fn main() {
    zkml_proto::runtime::init_rayon_pool();
    // The fp8 grid of the statement version, before the model is built.
    zkml_proto::stmt_v13::apply_grid_from_env(false);
    let mut path: Option<String> = None;
    let mut response: Option<Vec<u32>> = None;
    let mut prompt_len: Option<u32> = None;
    let mut eos_ids: Vec<u32> = Vec::new();
    let mut register: Option<String> = None;
    let mut registered: Option<String> = None;
    let mut rotate: Option<String> = None;
    let mut from_seed: Option<String> = None;
    let mut cli_design: Option<String> = None;
    let mut private_prompt = false;
    let mut training_mode = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let num = |k: &str, v: Option<String>| -> u32 {
            v.and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("{k} needs a non-negative integer"))
        };
        match a.as_str() {
            // THE RESPONSE THE AUDITOR WAS SHOWN, comma-separated, in order.
            // `--out-token N` stays as the one-token spelling.
            "--response" => {
                let v = args.next().expect("--response needs a comma-separated token list");
                response = Some(
                    v.split(',')
                        .map(|x| x.trim().parse::<u32>().expect("--response takes token ids"))
                        .collect(),
                )
            }
            "--out-token" => response = Some(vec![num("--out-token", args.next())]),
            "--prompt-len" => prompt_len = Some(num("--prompt-len", args.next())),
            // **THE EOS SET THE AUDITOR LICENSES.** Comma-separated ids, empty
            // by default, which pins "the claimed span must fill the window".
            // It is the auditor's parameter and not the checkpoint's: the
            // verifier evaluates the stop rule against the STATEMENT's copy, so
            // an unpinned set is a set the prover chose — name the token you
            // wanted to stop on and the rule is satisfied. Take it from the
            // prover's `EOS_IDS=` line only to CHECK it against the one you
            // meant to allow.
            //
            // **CANONICALISED — sorted, deduplicated.** It is a SET; the rule
            // reads it with `contains` and this expectation compares it with
            // `!=`, so without a canonical form `--eos-ids 128009,128001` and a
            // prover's `128001,128009` are the same rule and a refusal by name.
            // The prover canonicalises identically and the verifier requires
            // strictly increasing, so the order typed here is not a parameter.
            "--eos-ids" => {
                let v = args.next().expect("--eos-ids needs a comma-separated token list");
                eos_ids = v
                    .split(',')
                    .filter(|x| !x.trim().is_empty())
                    .map(|x| x.trim().parse::<u32>().expect("--eos-ids takes token ids"))
                    .collect();
                eos_ids.sort_unstable();
                eos_ids.dedup();
            }
            // THE OWNER'S ARM. Writes a registration instead of an expectation.
            "--register" => register = args.next(),
            // THE OWNER'S ROTATION ARM: write one link file per committed tensor,
            // from the commitments under `--from-seed` to the ones under
            // `ZKML_HIDE_SEEDS`, in the chain's canonical root order.
            "--rotate" => rotate = args.next(),
            "--from-seed" => from_seed = args.next(),
            // THE CLOSED-WEIGHTS AUDITOR'S ARM. Reads one.
            "--registered" => registered = args.next(),
            // **THE PRIVATE-PROMPT AUDITOR'S ARM, and it READS NO TOKEN IDS.**
            // The expectation asks for a statement that names no prompt and
            // whose `x0` commitment hides; `x0_root` is left zero and is not
            // compared. Everything else — the whole model, `prompt_len`,
            // `response`, both policy floors — is pinned exactly as before.
            "--private-prompt" => private_prompt = true,
            "--training-mode" => training_mode = true,
            "--design" => {
                cli_design = Some(args.next().expect("--design needs a comma-separated stage list"));
            }
            other if other.starts_with("--") => panic!("unknown option `{other}`"),
            other => path = Some(other.to_string()),
        }
    }
    assert!(
        [register.is_some(), registered.is_some(), rotate.is_some()].iter().filter(|b| **b).count() <= 1,
        "--register WRITES a registration and --rotate writes the links that extend it (both the \
         owner's job, from the weights); --registered READS a registration (the auditor's job, \
         without them). Doing two of them in one process would be one party playing both roles, \
         which is the arrangement this whole route exists to avoid."
    );
    if training_mode {
        if response.is_some() {
            eprintln!("REFUSED: --training-mode omits argmax and cannot be combined with --out-token or --response");
            std::process::exit(2);
        }
        if !eos_ids.is_empty() {
            eprintln!("REFUSED: --training-mode requires empty --eos-ids");
            std::process::exit(2);
        }
        if register.is_some() || rotate.is_some() {
            eprintln!("REFUSED: --training-mode applies to expectations, not --register or --rotate");
            std::process::exit(2);
        }
    }
    let path = path.unwrap_or_else(|| "/tmp/zkml_model.zkexp".into());
    // REQUIRED, not defaulted. This is the one field the auditor is ASSERTING
    // rather than deriving, and a silent default of 0 turns "you forgot the
    // flag" into a refusal that reads "the prover claimed a different token".
    let response = if training_mode {
        Vec::new()
    } else {
        response.unwrap_or_else(|| {
            // …except under `--register` / `--rotate`, which write no claim: both are
            // about the MODEL, and the response is what an auditor is later told.
            if register.is_some() || rotate.is_some() {
                return vec![0];
            }
            panic!(
                "--response <t0,t1,...> (or --out-token <n> for a one-token claim) is REQUIRED: it \
                 is the RESPONSE you are being asked to believe, and the proof is what has to \
                 establish it. The prover advertises it on its `RESPONSE=` line; take it from there \
                 and NOT from the proof file."
            )
        })
    };

    // `from_env_or_zkll`, not `from_env`: with `ZKML_LLAMA_ZKLL` set the auditor
    // derives its roots from ITS OWN COPY OF THE REAL CHECKPOINT, which is the
    // arrangement this whole binary describes and until now could only
    // rehearse. Unset, it IS `from_env` and every byte written is unmoved.
    let mut m = ToyModel::from_env_or_zkll();
    let d = m.dims;
    let (nm, nd, nf) = (d.n_model_vars, d.n_dim_vars, d.n_ff_vars);
    // The auditor's OWN soundness policy. Defaults to the protocol floor; raising
    // it is how an auditor demands more Ligero columns than the protocol's
    // minimum, and `check` treats it as a floor rather than a pin so a stronger
    // proof is never refused for being stronger.
    //
    // `queries` here is INERT: `LigeroPcs::commit_owned` derives the row/column
    // split from `n_vars` alone and never reads it, so the roots an auditor
    // derives do not depend on knowing the prover's query count. Only
    // `min_pcs_queries`, which is written into the file, is a policy choice.
    let pcs = LigeroPcs::shipped();
    let min_pcs_queries = env_or("ZKML_MIN_PCS_QUERIES", MIN_PCS_QUERIES);
    // THE AUDITOR'S PROTOCOL POLICY, defaulting to the epoch of the code that
    // derived this file — "I require a verifier at least as good as the one I
    // built these roots with". It is compared against the VERIFIER's own
    // `wire::SOUNDNESS_EPOCH`, never against anything in the proof.
    let min_soundness_epoch =
        env_or("ZKML_MIN_SOUNDNESS_EPOCH", zkml_verifier::wire::SOUNDNESS_EPOCH as usize) as u32;
    // **THE PROFILE THIS FILE WAS PRODUCED UNDER**, written into it so the
    // auditor's `zkml_verify_file` takes its effective flag bundle FROM THE FILE
    // rather than from whatever is in that auditor's shell.
    let profile = zkml_reduction::privacy_profile::active();
    zkml_reduction::privacy_profile::print_profile_line();
    // DEFAULT = the whole sequence is prompt, i.e. the one-token claim at the
    // last position. `R` is `response.len()` and the two together derive the
    // claimed positions; nothing hands a position LIST.
    let prompt_len = if training_mode {
        if let Some(pl) = prompt_len {
            if pl as usize != d.s() {
                eprintln!("REFUSED: --training-mode requires --prompt-len == {} (got {pl})", d.s());
                std::process::exit(2);
            }
        }
        d.s() as u32
    } else {
        prompt_len.unwrap_or((d.s() - response.len() + 1) as u32)
    };

    // **TEACHER FORCING IS A DERIVATION, AND THIS IS WHERE THE AUDITOR DOES IT.**
    //
    // `ToyModel` supplies a whole sequence of ids, which is the right thing when
    // the whole sequence is PROMPT. It is not, once `prompt_len < seq`: the
    // positions past the prompt carry the RESPONSE, because that is exactly what
    // the statement's (T2) says — `response[i] == token_ids[prompt_len + i]`.
    // So the auditor does not need a second source for them and must not have
    // one; it REBUILDS the fed window from its own prompt prefix and the
    // response it was told, and `x0` with it, since `x0` is that window's gather
    // out of the auditor's own embedding table.
    //
    // This does NOT make the expectation a copy of the prover's answer. The
    // response is still the auditor's assertion, supplied on the command line
    // and never read back off a `.zkp`; what is derived is its CONSEQUENCE. A
    // prover that generated something else produces a different `x0`, a
    // different `x0_root` and a refusal — which is the whole mechanism working,
    // one step earlier than the `response` comparison.
    //
    // `prompt_len == seq` (the historical default, and every pre-2026-09-21
    // expectation) replaces nothing and is byte for byte unmoved.
    let fed = (prompt_len as usize).min(d.s());
    if fed < d.s() {
        let (s, dm, vocab) = (d.s(), d.dm(), d.vocab());
        for (i, &t) in response.iter().enumerate() {
            assert!(
                (t as usize) < vocab,
                "--response token {t} at claimed position {} is past the vocabulary 2^{} — an \
                 expectation that cannot be embedded is not an expectation",
                fed - 1 + i,
                d.n_vocab_vars
            );
            // ONLY THE TEACHER-FORCED POSITIONS. `response[i]` is FED at
            // `prompt_len + i` for every claimed position but the LAST — the
            // last token is generated beyond the span and has no position in
            // it. With a filled window that position is `s` and the old `pos >=
            // s` break said the same thing; with an EOS STOP it is inside the
            // window, and writing the stop token there would derive a sequence
            // no prover fed.
            let pos = fed + i;
            if i + 1 == response.len() || pos >= s {
                break;
            }
            m.token_ids[pos] = t as usize;
        }
        // **THE UNCLAIMED TAIL IS PAD.** Everything from the last claimed
        // position's successor on was never generated and never fed: the
        // generating prover leaves it on the pad id `generation_window` wrote,
        // which is token 0. Empty whenever the span fills the window, so every
        // pre-2026-09-22 expectation is byte for byte unmoved.
        //
        // The pad id is a CONVENTION of the prover and not a statement field —
        // and it does not need to be, because a prover that padded with
        // something else derives a different `x0_root` and is refused by name,
        // one step before the `response` comparison. Fail-closed, like the rest
        // of this derivation.
        for pos in (fed + response.len() - 1).min(s)..s {
            m.token_ids[pos] = 0;
        }
        m.x0 = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| m.w_embed[k * vocab + m.token_ids[i]])
            .collect();
    }

    // NOT READ under `--private-prompt`: an auditor that does not hold the
    // prompt cannot supply one, and one that does must not, or the file it writes
    // pins the very thing it asked to be kept.
    let token_ids: Option<Vec<u32>> =
        (!private_prompt).then(|| m.token_ids.iter().map(|&i| i as u32).collect());

    // **STATEMENT VERSION 4** (spec 11.1, 11.4): the auditor-held items are the
    // `SB14` record (row 6 zero under private weights, `n_g`), the design 0x18,
    // the C2' mode and the pins `MR14`, `BR14`. The screen runs here, before
    // any commit; there are no port Ligero roots to derive, so the weight roots
    // of the file are zero and `--register` has no seed to need.
    let v4s = (zkml_verifier::fasr_next::base_version(zkml_proto::stmt_v13::version_from_env()) == zkml_proto::stmt_v13::STMT_V14).then(|| {
        use zkml_proto::stmt_v13 as sv;
        if rotate.is_some() {
            eprintln!("--rotate has nothing to rotate at statement version 4: no Ligero root exists");
            std::process::exit(2);
        }
        let hiding = zkml_proto::resident::model::sound::hiding_from_env();
        let mode = zkml_proto::expect_v14::mode_of_policy(hiding).unwrap_or_else(|r| {
            eprintln!("{}", r.line());
            std::process::exit(2)
        });
        // The design and the policy are refused before the pin file is read.
        let design = if let Some(ref s) = cli_design {
            let mut st = zkml_reduction::skel::parse(s).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2)
            });
            if st.bwd && zkml_reduction::runtime::flag("ZKML_M1_CHAIN") {
                st.chain = true;
            }
            sv::design_from_stages(st)
        } else {
            sv::design_from_env()
        };
        let rec = sv::record_from_env(&m.rope, &m.silu);
        let row6 = rec.sb13.as_ref().map_or([0u8; 32], |b| b.weights_sha256);
        let facts = sv::auditor_facts_v14_at(
            rec.stmt_version,
            design,
            hiding,
            token_ids.is_some(),
            rec.n_g.unwrap_or(0),
            d.n_layers as u32,
            mode,
        );
        if let Err(r) = zkml_verifier::statement_v14::screen_with_block(&facts, &row6) {
            eprintln!("{}", r.line());
            std::process::exit(2);
        }
        (rec, design, mode)
    });

    // **THE CLOSED-WEIGHTS AUDITOR'S ARM, and it commits NOTHING.** That is the
    // whole point of Route 2: this auditor has no copy of the weights to derive a
    // root from, so it takes the MODEL half from the owner's published
    // registration and supplies only the RUN half — its own prompt, its own
    // claim, its own two policy floors. The registration's signature is checked
    // by whatever detached-signature tool the auditor trusts, before this runs
    // and outside every crate here.
    //
    // (The prompt still comes from `ToyModel` because that is this demo's
    // stand-in for "the input I asked about"; nothing else of the model is read
    // on this path.)
    if let Some(rp) = &registered {
        // **AND IT WILL NOT WRITE AN `open` ONE.** `check` refuses a `Registered`
        // pin under `Profile::Open` (see its clause), and this is the same
        // refusal one process earlier, where the operator can still do something
        // about it: an auditor who sets nothing gets `Profile::default()`, which
        // is `open`, and would otherwise walk away holding a file that can only
        // ever be REFUSED. A registered root is a HIDING root and `open` is the
        // profile whose proofs publish every reveal family, so the combination is
        // not a weaker demand but an incoherent one.
        //
        // Keyed on "does this profile hide the weights" rather than on `open`,
        // the same predicate `check` uses: `private-prompt-open` commits the
        // weights OPENLY too, so a registered (hiding) root can never be its
        // proof's root, and its auditor re-derives the roots instead.
        assert!(
            profile.hiding().0,
            "--registered needs ZKML_PRIVACY_PROFILE=private-weights (or private-prompt). A \
             REGISTERED expectation pins the HIDING roots of a CLOSED model, and `{}` proofs \
             commit the weights openly. Under `open` they also publish every reveal family — \
             the channel that reconstructs the checkpoint bit-exactly from HONEST proofs \
             (docs/findings/activation-reveal-extracts-weights.md, 79 % from two proofs); under \
             `private-prompt-open` the weights are public by choice and the auditor pins them by \
             re-deriving the roots — drop `--registered`. A file written here would be refused \
             by `ModelExpectation::check` one process later.",
            profile.name(),
        );
        let bytes = std::fs::read(rp).expect("read the registration file");
        let reg = zkml_verifier::expectation::ModelRegistration::from_bytes(&bytes)
            .expect("decode the registration file (a `.zkexp` is NOT one — different magic)");
        let mut e = reg.expectation(
            min_soundness_epoch,
            min_pcs_queries,
            profile,
            token_ids,
            prompt_len,
            response,
            eos_ids,
        );
        if let Some((rec, design, mode)) = &v4s {
            // Version 4: the registration holds no roots; mode 7 pins fields only.
            assert_eq!(*mode, 7, "--registered pins private weights: the policy byte must be 0x07");
            e.stmt = Some(rec.clone());
            e.design = *design;
            let chain = design.is_some_and(|d| zkml_verifier::fasr_next::is_m1_chain_design(d.0));
            let bwd = chain || design.is_some_and(|d| d.0 == zkml_verifier::statement_v14::DESIGN_M1);
            let pe_opts = if chain {
                zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::M1_BWD_CHAIN
            } else if bwd {
                zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::M1_BWD.into()
            } else {
                zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::FWD.into()
            };
            e.v4 = Some(
                zkml_proto::expect_v14::pins_opts(&m, 1, *mode, pe_opts).unwrap_or_else(|w| {
                    eprintln!("{w}");
                    std::process::exit(2)
                }),
            );
        } else {
            // Statement version 3: the auditor's own SB13 (spec v1.3 S-V.2).
            e.stmt = Some(zkml_proto::stmt_v13::record_from_env(&m.rope, &m.silu));
            e.design = if let Some(ref s) = cli_design {
                let mut st = zkml_reduction::skel::parse(s).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2)
                });
                if st.bwd && zkml_reduction::runtime::flag("ZKML_M1_CHAIN") {
                    st.chain = true;
                }
                zkml_proto::stmt_v13::design_from_stages(st)
            } else {
                zkml_proto::stmt_v13::design_from_env()
            };
        }
        if training_mode && !zkml_verifier::sound_inference::design_has_bwd(e.design) {
            eprintln!(
                "REFUSED: --training-mode requires a training design carrying LD_BWD (got {:?})",
                e.design
            );
            std::process::exit(2);
        }
        let out = e.to_bytes();
        std::fs::write(&path, &out).expect("write the expectation file");
        println!(
            "wrote {path}  ({} B)  pin = Registered, profile = {}",
            out.len(),
            profile.name()
        );
        println!(
            "  pins, FROM THE REGISTRATION {rp}: dims + rope + w_embed_root + w_unemb_root + \
             {} x (7 layer roots + LeafFracs). NOT x0_root — an auditor of a closed model \
             cannot embed the prompt itself; `verify_embed_gather` binds `x0` to the registered \
             embedding root and the pinned token ids instead.",
            e.layers.len()
        );
        print_run_pin(&e);
        println!(
            "  REQUIRES the proof to declare `hiding.weights` — a registered root IS a hiding \
             root. An open-weights proof is REFUSED by name against this file."
        );
        return;
    }

    // **THE OWNER'S ROTATION ARM.** A registered commitment runs out of openings
    // (`K_MAX_OPENINGS` in its LIFETIME); the owner then commits the same tensors
    // under a FRESH seed and publishes, per tensor, a link proving the two hold
    // the same thing. The auditor keeps its original registration and walks the
    // chain (`zkml_verify_file --links`).
    //
    // The files are numbered in the chain's canonical root order
    // (`zkml_reduction::commitment_link::pinned_roots`): `w_unemb`, `w_embed`,
    // then per layer `wq wo wk wv gate up down`. The order is not load-bearing
    // for SOUNDNESS — the walk matches each link by its `old_root` — but it is
    // what makes `--links 00 --links 01 …` a chain an operator can read.
    if let Some(dir) = &rotate {
        let old_seed = from_seed.clone().unwrap_or_else(|| {
            panic!(
                "--rotate needs --from-seed <file>: a rotation links the commitments under the \
                 OLD seed to the ones under the NEW one (ZKML_HIDE_SEEDS), and without the old \
                 seed the old roots — the ones an auditor's registration pins — cannot be \
                 reproduced."
            )
        });
        let new_seed = std::env::var_os("ZKML_HIDE_SEEDS").unwrap_or_else(|| {
            panic!("--rotate needs ZKML_HIDE_SEEDS=<file>, the NEW seed to rotate to")
        });
        assert_ne!(
            std::path::Path::new(&old_seed),
            std::path::Path::new(&new_seed),
            "rotating to the SAME seed is a no-op that would publish a link from a commitment \
             to itself — and spend two of its remaining openings to say nothing."
        );
        // **THE LEDGER IS NAMED, NOT DERIVED, so the two seeds may live wherever
        // the owner keeps them.** This used to be an `assert_eq!` on the two
        // seeds' parent directories, because `hide_seed::opens_dir` was
        // `parent(ZKML_HIDE_SEEDS)/.zkml-opens` and is read at CHARGE time —
        // `prove_link` below opens BOTH commitments, and by then the process is
        // back on the NEW seed, so the OLD root's rotation opening was appended
        // to the NEW seed's ledger and the old commitment read one opening short
        // of its true lifetime count, for ever. `ZKML_HIDE_LEDGER` is one
        // directory for the whole deployment, so both openings land in it
        // whatever the seeds' paths are, and the guard has nothing left to guard.
        // What IS still required is that the ledger exist: `charge_persisted_open`
        // refuses a registered opening with none configured, and a rotation
        // spends two openings per tensor.
        assert!(
            zkml_proto::hide_seed::ledger_configured(),
            "--rotate needs {}=<absolute directory>: a rotation OPENS both commitments of \
             every tensor, and an opening of a registered root is counted against its LIFETIME \
             budget of {} — the shared state that makes `k <= K` a budget across processes \
             rather than per process. Point it at the same directory the provers use.",
            zkml_proto::hide_seed::LEDGER_VAR,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        );
        std::fs::create_dir_all(dir).expect("the link output directory");

        // Every committed weight tensor, flattened in the canonical order, as
        // (name, evals, n_vars). The two fused helpers are inlined here because a
        // link needs the PROVER STATE and `root`/`fused_root` drop it.
        let mut tensors: Vec<(String, Vec<B>, usize)> = Vec::new();
        let fuse = |heads: &[Vec<B>], nv: usize| -> (Vec<B>, usize) {
            let hv = n_head_vars(heads.len());
            let mut fused = vec![B::from(0u64); (1usize << nv) << hv];
            for (h, e) in heads.iter().enumerate() {
                fused[h << nv..(h + 1) << nv].copy_from_slice(e);
            }
            (fused, nv + hv)
        };
        tensors.push(("w_unemb".into(), m.w_unemb.clone(), nm + d.n_vocab_vars));
        tensors.push(("w_embed".into(), m.w_embed.clone(), nm + d.n_vocab_vars));
        for (l, lw) in m.field_weights().into_iter().enumerate() {
            let (fq, nq) = fuse(&lw.wq, nm + nd);
            let (fo, no) = fuse(&lw.wo, nd + nm);
            let (fk, nk) = fuse(&lw.wk, nm + nd);
            let (fv, nv_) = fuse(&lw.wv, nm + nd);
            tensors.push((format!("l{l}.wq"), fq, nq));
            tensors.push((format!("l{l}.wo"), fo, no));
            tensors.push((format!("l{l}.wk"), fk, nk));
            tensors.push((format!("l{l}.wv"), fv, nv_));
            tensors.push((format!("l{l}.gate"), lw.gate, nm + nf));
            tensors.push((format!("l{l}.up"), lw.up, nm + nf));
            tensors.push((format!("l{l}.down"), lw.down, nm + nf));
        }

        let mut total = 0usize;
        for (i, (name, evals, nv)) in tensors.iter().enumerate() {
            let pad = zkml_reduction::hash_pcs::pad_len(*nv, pcs.queries, true);
            // ONE tensor, TWO seeds. The switch is between whole commits — never
            // inside one — which is what makes a process-wide override safe here.
            // …and BOTH commits are registered ones: the link's whole subject is
            // two reproducible roots over one tensor (`registered_scope`).
            let (op, oc, np, nc) = {
                let _registered = zkml_proto::hide_seed::registered_scope();
                zkml_proto::hide_seed::set_seeds_path(Some(old_seed.clone().into()));
                let (op, oc) = pcs.commit_with_pad(evals, *nv, pad);
                zkml_proto::hide_seed::set_seeds_path(None);
                let (np, nc) = pcs.commit_with_pad(evals, *nv, pad);
                (op, oc, np, nc)
            };
            let link = zkml_proto::commitment_link::prove_link(&pcs, (&op, &oc), (&np, &nc), *nv);
            let bytes = link.to_bytes();
            let path = format!("{dir}/{i:03}.zklnk");
            std::fs::write(&path, &bytes).expect("write the link file");
            total += bytes.len();
            println!("  {path}  {name}  n_vars={nv}  {} B", bytes.len());
        }
        println!(
            "wrote {} link(s) to {dir}  ({total} B total, {:.1} MB) — ONE rotation of this \
             model. Give them to the auditor IN THIS ORDER: `zkml_verify_file <proof> --expect \
             <registration-expectation> --links {dir}/000.zklnk --links …`.",
            tensors.len(),
            total as f64 / 1e6
        );
        println!(
            "  Each link SPENT one opening of each side's lifetime budget of {}. The new \
             commitments have {} left for proofs.",
            zkml_reduction::hash_pcs::K_MAX_OPENINGS,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS - 1
        );
        return;
    }

    // A REGISTERED root is a HIDING root, and it is only reproducible because the
    // pad is derived from `ZKML_HIDE_SEEDS` (`zkml_proto::hide_seed`). Without the
    // seed every root below would be fresh OS entropy: the file would decode, look
    // exactly right, and pin a commitment no prover will ever produce again.
    let hide = register.is_some();
    if hide && v4s.is_none() {
        assert!(
            zkml_proto::hide_seed::master_seed().is_some(),
            "--register needs ZKML_HIDE_SEEDS=<file>. A registration publishes the roots of ONE \
             hiding commitment that every later proof REUSES, and a pad drawn from the OS is \
             different on every commit — the roots would be unreproducible and no proof could \
             ever match them. Point the flag at the same secret the prover will use."
        );
    }

    // `layer_leaf_fracs` reads the exponents off the WEIGHTS. The row scales it
    // never looks at are passed EMPTY rather than fabricated, so a future version
    // that did look at them would fail loudly here instead of quietly pinning a
    // plausible wrong number.
    let no_rows: Vec<Vec<B>> = vec![Vec::new(); d.n_layers];
    let leaves: Vec<_> = m
        .layer_weights(&no_rows, &no_rows)
        .iter()
        .map(|w| zkml_proto::verifier_boundary::leaves_out(&layer_leaf_fracs(w)))
        .collect();

    // Version 4 has no port Ligero root: the weight roots are zero and the
    // roots that count are the pins `MR14` and `BR14` below.
    let zero = [0u8; 32];
    let layers: Vec<LayerExpectation> = if v4s.is_some() {
        leaves
            .into_iter()
            .map(|leaves| LayerExpectation {
                roots: LayerRoots {
                    wq: vec![zero],
                    wo: vec![zero],
                    wk: vec![zero],
                    wv: vec![zero],
                    gate: zero,
                    up: zero,
                    down: zero,
                },
                leaves,
            })
            .collect()
    } else {
        m.field_weights()
            .iter()
            .zip(leaves)
            .map(|(lw, leaves)| LayerExpectation {
                roots: LayerRoots {
                    wq: vec![fused_root(&pcs, &lw.wq, nm + nd, hide)],
                    wo: vec![fused_root(&pcs, &lw.wo, nd + nm, hide)],
                    wk: vec![fused_root(&pcs, &lw.wk, nm + nd, hide)],
                    wv: vec![fused_root(&pcs, &lw.wv, nm + nd, hide)],
                    gate: root(&pcs, &lw.gate, nm + nf, hide),
                    up: root(&pcs, &lw.up, nm + nf, hide),
                    down: root(&pcs, &lw.down, nm + nf, hide),
                },
                leaves,
            })
            .collect()
    };
    let v4_pins = v4s.as_ref().filter(|_| register.is_none()).map(|(_, design, mode)| {
        let chain = design.is_some_and(|d| zkml_verifier::fasr_next::is_m1_chain_design(d.0));
        let bwd = chain || design.is_some_and(|d| d.0 == zkml_verifier::statement_v14::DESIGN_M1);
        let pe_opts = if chain {
            zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::M1_BWD_CHAIN
        } else if bwd {
            zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::M1_BWD.into()
        } else {
            zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::FWD.into()
        };
        zkml_proto::expect_v14::pins_opts(&m, 1, *mode, pe_opts).unwrap_or_else(|w| {
            eprintln!("{w}");
            std::process::exit(2)
        })
    });

    let e = ModelExpectation {
        min_soundness_epoch,
        pin: PinMode::Derived,
        profile,
        dims: Dims {
            n_s_vars: d.n_s_vars,
            n_model_vars: nm,
            n_ff_vars: nf,
            n_dim_vars: nd,
            n_q_heads: d.n_q_heads,
            n_kv_heads: d.n_kv_heads,
            n_vocab_vars: d.n_vocab_vars,
        },
        rope: zkml_proto::verifier_boundary::rope_statement(&m.rope),
        // ZERO under `--private-prompt`, and not compared there: `x0_root` is
        // derived by EMBEDDING the prompt, so writing the auditor's own
        // embedding into a file that claims not to know the prompt would put
        // back exactly what the arm removes.
        x0_root: if private_prompt || v4s.is_some() {
            [0u8; 32]
        } else {
            root(&pcs, &m.x0, d.n_s_vars + nm, false)
        },
        x0_frac: m.x0_frac,
        w_unemb_root: if v4s.is_some() { zero } else { root(&pcs, &m.w_unemb, nm + d.n_vocab_vars, hide) },
        // THE UNEMBEDDING'S LEAF EXPONENT, read off the auditor's own weights —
        // the same mechanism as `LeafFracs`, and the scale the claimed
        // completion's logits row is read at.
        w_unemb_frac: zkml_proto::scale::leaf_frac(&m.w_unemb)
            .expect("the fp8 unembedding is a bounded dyadic leaf")
            .get(),
        w_embed_root: if v4s.is_some() { zero } else { root(&pcs, &m.w_embed, nm + d.n_vocab_vars, hide) },
        token_ids,
        prompt_len,
        response,
        eos_ids,
        min_pcs_queries,
        layers,
        stmt: Some(match &v4s {
            Some((rec, _, _)) => rec.clone(),
            None => zkml_proto::stmt_v13::record_from_env(&m.rope, &m.silu),
        }),
        design: match &v4s {
            Some((_, design, _)) => *design,
            None => if let Some(ref s) = cli_design {
                let mut st = zkml_reduction::skel::parse(s).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2)
                });
                if st.bwd && zkml_reduction::runtime::flag("ZKML_M1_CHAIN") {
                    st.chain = true;
                }
                zkml_proto::stmt_v13::design_from_stages(st)
            } else {
                zkml_proto::stmt_v13::design_from_env()
            },
        },
        v4: v4_pins,
    };

    // **THE OWNER'S ARM.** The same derivation, published as a REGISTRATION: the
    // model half of `e` and none of the run half. `x0_frac` rides along because
    // it is a property of the embedding table's FORMAT rather than of any one
    // prompt, and an auditor of a closed model has no other way to learn the
    // scale the layer-0 activation is read at.
    if let Some(rp) = &register {
        if v4s.is_some() {
            println!("  version 4: the registration holds no Ligero root (weights are on C2' oracle 5, mode 7 root per proof); it carries dims, rope and fracs.");
        }
        let reg = ModelRegistration {
            dims: e.dims,
            rope: e.rope.clone(),
            x0_frac: e.x0_frac,
            w_unemb_root: e.w_unemb_root,
            w_unemb_frac: e.w_unemb_frac,
            w_embed_root: e.w_embed_root,
            layers: e.layers.clone(),
        };
        let bytes = reg.to_bytes();
        std::fs::write(rp, &bytes).expect("write the registration file");
        println!("wrote {rp}  ({} B)  — a REGISTRATION, not an expectation", bytes.len());
        println!(
            "  publishes {} HIDING root(s): w_embed + w_unemb + {} x 7 layer roots, plus \
             LeafFracs, the two *_frac exponents, dims and rope.",
            2 + 7 * reg.layers.len(),
            reg.layers.len()
        );
        println!(
            "  SIGN THIS FILE. The Ligero root carries the BINDING; your signature carries the \
             NAMING CLAIM, and no code in this workspace checks it — that is a detached \
             signature tool's job (`zkml-verifier` has an enforced-empty dependency table)."
        );
        println!(
            "  LIFETIME: a hiding commitment may be opened {} times in total. At one opening \
             per proof that is {} proofs against this registration before you must ROTATE — \
             commit under a fresh seed and publish a `commitment_link`.",
            zkml_reduction::hash_pcs::K_MAX_OPENINGS,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS
        );
        return;
    }

    if training_mode && !zkml_verifier::sound_inference::design_has_bwd(e.design) {
        eprintln!(
            "REFUSED: --training-mode requires a training design carrying LD_BWD (got {:?})",
            e.design
        );
        std::process::exit(2);
    }

    let bytes = e.to_bytes();
    std::fs::write(&path, &bytes).expect("write the expectation file");
    println!("wrote {path}  ({} B)  profile = {}", bytes.len(), profile.name());
    println!(
        "  pins the PROFILE: `{}`. The verifier sets its effective flag bundle from THIS \
         FIELD, not from its own shell; a shell `ZKML_PRIVACY_PROFILE` that disagrees is \
         refused by name.",
        profile.name()
    );
    println!(
        "  pins: dims + rope + x0_root + w_embed_root + w_unemb_root + {} x (7 layer roots + \
         LeafFracs), pcs_queries floor {min_pcs_queries}",
        e.layers.len()
    );
    println!(
        "  pins the VERIFIER: protocol epoch floor {min_soundness_epoch} (this code is at {}, \
         wire v{}). A verifier below the floor renders no verdict.",
        zkml_verifier::wire::SOUNDNESS_EPOCH,
        zkml_verifier::wire::VERSION
    );
    print_run_pin(&e);
    println!("  NOT pinned (the verifier DERIVES it from the revealed row): logits_value.");
    println!(
        "  An auditor must obtain this file from its OWN copy of the checkpoint, never from \
         the prover."
    );
}

/// What this file says about the RUN — one line on each arm, because the private
/// arm's whole content is what it declines to say.
fn print_run_pin(e: &zkml_verifier::expectation::ModelExpectation) {
    if e.response.is_empty() {
        match &e.token_ids {
            Some(ids) => println!(
                "  pins the RUN: {} input token id(s) = {:?}, training mode (no argmax; \
                 prompt_len = {}, response = [], eos_ids = {:?})",
                ids.len(),
                &ids[..ids.len().min(8)],
                e.prompt_len,
                e.eos_ids
            ),
            None => println!(
                "  pins the RUN: NO prompt (--private-prompt), training mode (no argmax; \
                 prompt_len = {}, response = [], eos_ids = {:?})",
                e.prompt_len,
                e.eos_ids
            ),
        }
        return;
    }
    match &e.token_ids {
        Some(ids) => println!(
            "  pins the RUN: {} input token id(s) = {:?}, and the claim `prompt_len = {}, \
             response = {:?}` ({} claimed position(s), argmax at each), eos_ids = {:?}",
            ids.len(),
            &ids[..ids.len().min(8)],
            e.prompt_len,
            &e.response[..e.response.len().min(8)],
            e.response.len(),
            e.eos_ids
        ),
        None => {
            println!(
                "  pins the RUN: NO prompt (--private-prompt), and the claim \
                 `prompt_len = {}, response = {:?}`. REQUIRES the statement to name no token \
                 ids and to declare `hiding.x0`; `x0_root` is not compared. This arm proves \
                 ONE position: the statement is refused with `prompt_len` below the sequence \
                 length, because teacher forcing needs the ids it declines to name.",
                e.prompt_len,
                &e.response[..e.response.len().min(8)]
            );
            println!(
                "  WHAT THIS DOES NOT BUY: the PROOF still publishes the prompt at layer 0 \
                 through the attention row scales, the bf16 cast reveals and the MLP gather \
                 table (`docs/findings/private-prompt.md` §A rows 3, 5, 8). This pin is about \
                 the STATEMENT. `prompt_len` is the exact prompt length, and is public."
            );
        }
    }
}
