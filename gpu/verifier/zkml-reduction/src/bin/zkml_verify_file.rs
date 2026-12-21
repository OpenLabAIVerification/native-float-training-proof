//! **AUDITOR SIDE of the out-of-process boundary.** Read a proof file, verify it,
//! exit 0 or 1. No prover object is constructed anywhere in this program — and
//! since this pass, no prover code is LINKED into it either.
//!
//! ```text
//!   cargo run --release -p zkml-reduction --bin zkml_verify_file -- /tmp/proof.zkp
//! ```
//!
//! # What this establishes, exactly
//!
//! `archive:verifier-boundary` §0.2 recorded the structural fact that framed the whole
//! inventory:
//!
//! > On the headline inference path there is no standalone verifier call site at
//! > all. `verify_model_sound` is invoked from INSIDE the prover, on the prover's
//! > own live objects.
//!
//! That has not been true since 2026-08-04. What is new here is the LAST ROW of
//! the table this file used to carry:
//!
//! | property | status |
//! |---|---|
//! | the auditor's INPUT is bytes, not objects | **YES** |
//! | the auditor is a separate PROCESS | **YES** |
//! | the auditor constructs no prover object | **YES** |
//! | the auditor's BINARY contains no prover code | **YES**, since this commit |
//!
//! # The gate is a LINK-LEVEL assertion now, not a source grep
//!
//! This file used to say:
//!
//! > While that row says NO, the gate on this file stays a SOURCE GREP: a
//! > link-level assertion (`nm` over this binary, or a dependency-closure check)
//! > can only become the enforcement once this file moves to `zkml-reduction`.
//! > Writing it earlier would mean asserting something false, which is worse than
//! > asserting something weak.
//!
//! The move happened, so the assertion is now writable and written.
//! `tests/out_of_process_verify.rs::the_verifier_binary_does_not_link_the_prover`
//! reads the SYMBOL TABLE of the compiled executable and fails if any
//! `zkml_proto` symbol appears in it. A grep over this source could be satisfied
//! by a file that names nothing and links everything; the symbol table cannot.
//!
//! # Why it is `zkml-reduction` and not `zkml-verifier`
//!
//! `zkml-verifier` has an EMPTY `[dependencies]` table and must keep it: that is
//! what makes "a statement cannot hold a prover handle" a compile error rather
//! than a convention. `Goldilocks` is `Fp64<MontBackend<..>>` and the transcript
//! is SHA-256/Keccak, so the REDUCTION cannot live there
//! (`TCB_SPLIT_MAP.md` §2). The arrow still points one way:
//!
//! ```text
//!     zkml-verifier   <--   zkml-reduction   <--   zkml-proto
//!     (0 dependencies)      (this binary)          (the prover)
//! ```
//!
//! `zkml-proto` is not in this crate's dependency table, so naming a prover type
//! here is a build failure, not a review failure.
//!
//! # THE AUDITOR SUPPLIES SOMETHING OF ITS OWN, OR GETS NO BOUND VERDICT
//!
//! Until 2026-08-22 this program's whole interface was `<proof-file>
//! [--expect-reject]`: it read the statement AND the proof out of one
//! prover-written file. Every field `zkml_verifier::sound_inference` marks
//! "(I) — an auditor must supply its own" was therefore supplied by the prover,
//! and an accepted `.zkp` named no model, no input and no output.
//!
//! So `--expect <file>` is now REQUIRED, and the file is
//! [`zkml_verifier::expectation::ModelExpectation`] — the auditor's own, derived
//! from its own copy of the published checkpoint (`zkml_expect_from_model` is the
//! reference producer). It is checked BEFORE any arithmetic, so no Fiat-Shamir
//! digest moves.
//!
//! `--unbound` runs the old behaviour and is not a shortcut: it prints a verdict
//! that says, in the verdict line itself, that nothing about WHICH model ran has
//! been established. It exists because the protocol gates
//! (`tests/out_of_process_verify.rs`, the tamper arms, the mutation harness) are
//! about the reduction and not about model identity, and because a flag an
//! operator must type is not a default an operator can drift into. Silently
//! accepting with no expectation file is the one behaviour deliberately NOT
//! available — an auditor must not be able to mistake an unbound accept for a
//! bound one.

use std::process::ExitCode;

use zkml_reduction::proof_wire;
use zkml_reduction::resident::model::sound::LayerSource;
use zkml_reduction::verifier_boundary::verify_sound_inference_streamed_sv;
use zkml_verifier::expectation::ModelExpectation;

const USAGE: &str =
    "usage: zkml_verify_file <proof-file> (--expect <expectation-file> | --unbound) \
     [--links <link-file>]... [--expect-reject] [--tabexp-asset <file>] [--no-simd] [--no-avx512] \
     [--expect-bwd-statement <hex>]\n\
     \n\
     --expect <file>  the MODEL EXPECTATION you hold independently of the prover \
     (see `zkml_expect_from_model`). Every pinned field is checked against the \
     statement before any arithmetic; a disagreement is a REFUSAL naming the field.\n\
     --links <file>   ONE rotation link, repeatable and IN ORDER. A registered \
     hiding commitment may be opened only `K_MAX_OPENINGS` times in its lifetime, \
     so an owner rotates to a fresh commitment and proves the new one holds the \
     same tensor. The chain is walked from the expectation's roots to the \
     statement's; a broken, reordered or short chain is a REFUSAL naming which.\n\
     --unbound        verify the proof's internal consistency ONLY. The verdict says \
     so: it establishes nothing about which model ran.\n\
     --expect-bwd-statement <hex>  design full,c2p,bwd or full,c2p,bwd,chain only: \
     the 32-byte digest of the backward statement (loss mask, CE scale, D-s scales, next model root) you hold.\n\
     --head-b3 <file>  design full,c2p,bwd,chain only: the Stage B.3 head section (`.b3h`) of the proof; \
     a chained proof with head roots refuses without it, and one without them refuses with it.\n\
     --b3-layers <file>  design full,c2p,bwd,chain only: the Stage B.3 section of the 8 layers (`.b3l`); \
     a chained proof with layer roots refuses without it, and one without them refuses with it.\n\
     --b3-full  both B.3 sections at `<proof-file>.b3h` and `<proof-file>.b3l`.\n\
     env ZKML_VERIFY_THREADS=N  size the rayon pool to N threads (1 to 1024). Cost only: \
     same checks, same refusals. Unset: 1 thread (the 1-core form of record; \
     RAYON_NUM_THREADS and the cgroup quota do not size this pool).";

fn hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut d = [0u8; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(d)
}

/// Writes the TabExp asset file and prints its digest (not a verify).
fn make_tabexp_asset(out: &str) -> ExitCode {
    use zkml_reduction::cast_exact_ref::exp::{ExpCfg, ExpTables, TabExp};
    let tab = ExpCfg::attention(6)
        .map_err(|e| format!("{e:?}"))
        .and_then(|c| ExpTables::build(c).map_err(|e| format!("{e:?}")))
        .and_then(|t| TabExp::build(&t).map_err(|e| format!("{e:?}")));
    match tab.and_then(|t| std::fs::write(out, zkml_reduction::skel::tabexp_asset::to_bytes(&t)).map(|_| t.digest()).map_err(|e| e.to_string())) {
        Ok(d) => {
            println!("TABEXP asset {out} digest {}", d.iter().map(|b| format!("{b:02x}")).collect::<String>());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cannot write the asset: {e}");
            ExitCode::from(2)
        }
    }
}

/// Re-run this process once with glibc's huge-page hint for large blocks.
///
/// The verifier builds public tables of 130 to 270 MB; with 4 KiB pages the
/// first touch costs about 0.25 s of page faults at 1 core. `glibc.malloc.hugetlb=1`
/// makes malloc call `madvise(MADV_HUGEPAGE)` on its large blocks (a hint: no
/// effect where the kernel or glibc has no THP). Memory placement only: no check,
/// transcript or value changes. A caller who sets any `glibc.malloc.hugetlb` value
/// (`=0` turns it off) is respected. ONE SHOT: the exec sets a marker that the new image
/// reads, so a loader that strips `GLIBC_TUNABLES` cannot make the process exec forever
/// (`zkml_reduction::runtime::thp_reexec_tunables`, with its test). If the exec fails,
/// the run goes on as is.
#[cfg(target_os = "linux")]
fn thp_hint_reexec() {
    use std::os::unix::process::CommandExt;
    let cur = std::env::var("GLIBC_TUNABLES").unwrap_or_default();
    let mark = zkml_reduction::runtime::THP_REEXEC_MARK;
    let Some(tun) = zkml_reduction::runtime::thp_reexec_tunables(&cur, std::env::var_os(mark).is_some()) else { return };
    let Ok(exe) = std::env::current_exe() else { return };
    let _ = std::process::Command::new(exe).args(std::env::args_os().skip(1)).env("GLIBC_TUNABLES", tun).env(mark, "1").exec();
}

fn main() -> ExitCode {
    if let Err(why) = zkml_reduction::runtime::require_strict_verifier() {
        eprintln!("REFUSED: {why}");
        return ExitCode::from(2);
    }
    #[cfg(target_os = "linux")]
    thp_hint_reexec();
    let code = run();
    // the trace writer flushes every 500 ms only: flush at exit (fs_trace builds only)
    #[cfg(feature = "fs_trace")]
    zkml_reduction::fs_trace::flush();
    code
}

/// Name of the opt-in side metric knob: the rayon pool size of this process.
const VERIFY_THREADS_VAR: &str = "ZKML_VERIFY_THREADS";

/// The verify pool of this process, sized BEFORE `init_rayon_pool` runs.
/// `ZKML_VERIFY_THREADS=N` (1 to 1024) gives N threads. UNSET gives 1 thread
/// (the single-core form of record): the cgroup quota, the affinity mask and
/// `RAYON_NUM_THREADS` do not size this pool. Set but not a number in range:
/// a configuration error, exit 2, never a silent default. The knob changes
/// cost only: every check, the transcript order and every refusal site are
/// the same at any N. Returns the thread count and whether the knob was set.
fn verify_threads_pool() -> Result<(usize, bool), String> {
    let (n, set) = match std::env::var(VERIFY_THREADS_VAR) {
        Err(_) => (1usize, false),
        Ok(v) => {
            let n = v
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=1024).contains(n))
                .ok_or_else(|| format!("{VERIFY_THREADS_VAR}={v:?} is not a whole number from 1 to 1024"))?;
            (n, true)
        }
    };
    // The main thread is worker 0: a pool of 1 has no other thread, so no
    // job crosses threads (no futex hand-off, no second stack).
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .use_current_thread()
        .stack_size(zkml_reduction::runtime::WORKER_STACK_BYTES)
        .build_global()
        .map_err(|e| format!("{VERIFY_THREADS_VAR}={n}: the global pool already exists: {e}"))?;
    Ok((n, set))
}

fn run() -> ExitCode {
    let pinned = match verify_threads_pool() {
        Ok(n) => n,
        Err(m) => {
            eprintln!("{m}");
            return ExitCode::from(2);
        }
    };
    zkml_reduction::runtime::init_rayon_pool();
    if pinned.1 {
        println!("verify threads = {} ({VERIFY_THREADS_VAR}; side metric, not the 1-core cell)", pinned.0);
    }
    // Test seam (test-support builds only): turn parts of the v4 private path off.
    #[cfg(feature = "test-support")]
    if let Some(m) = std::env::var("ZKML_TEST_PARTS_OFF").ok().and_then(|v| v.parse::<u8>().ok()) {
        zkml_reduction::skel::v4v::force_parts_off(m);
        println!("test seam: v4 private parts off, mask {}", m & 15);
    }
    let mut path: Option<String> = None;
    let mut expect_path: Option<String> = None;
    let mut unbound = false;
    let mut link_paths: Vec<String> = Vec::new();
    // For the tamper gates: assert the file is REFUSED, and treat acceptance as
    // the failure. A tamper test whose only signal is "the exit code changed" is
    // weak; this makes the expectation explicit in the command line.
    let mut expect_reject = false;
    let mut bwd_pin: Option<[u8; 32]> = None;
    let mut head_b3: Option<String> = None;
    let mut layers_b3: Option<String> = None;
    let mut b3_full = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--expect-reject" => expect_reject = true,
            "--head-b3" => match args.next() {
                Some(p) => head_b3 = Some(p),
                None => {
                    eprintln!("--head-b3 needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--b3-layers" => match args.next() {
                Some(p) => layers_b3 = Some(p),
                None => {
                    eprintln!("--b3-layers needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--b3-full" => b3_full = true,
            "--expect-bwd-statement" => match args.next().as_deref().and_then(hex32) {
                Some(d) => bwd_pin = Some(d),
                None => {
                    eprintln!("--expect-bwd-statement needs 64 hex digits\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--unbound" => unbound = true,
            // REPEATABLE and ORDERED: `--links a --links b` is the chain a then b,
            // and the walk refuses the other order (see `walk_chain`). A variadic
            // `--links a b c` would make "the next argument is a file" depend on
            // whether it starts with `--`, which is how a path becomes a flag.
            "--links" => match args.next() {
                Some(p) => link_paths.push(p),
                None => {
                    eprintln!("--links needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--no-simd" => zkml_reduction::simd_dot::set_scalar_only(true),
            "--no-avx512" => zkml_reduction::simd_dot::set_avx512_off(true),
            "--tabexp-asset" => match args.next() {
                Some(p) => zkml_reduction::skel::tabexp_asset::set_path(p.into()),
                None => {
                    eprintln!("--tabexp-asset needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--make-tabexp-asset" => match args.next() {
                Some(p) => return make_tabexp_asset(&p),
                None => {
                    eprintln!("--make-tabexp-asset needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--expect" => match args.next() {
                Some(p) => expect_path = Some(p),
                None => {
                    eprintln!("--expect needs a path\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            other if other.starts_with("--") => {
                eprintln!("unknown option `{other}`\n{USAGE}");
                return ExitCode::from(2);
            }
            other if path.is_none() => path = Some(other.to_string()),
            other => {
                eprintln!("unexpected argument `{other}`\n{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(path) = path else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if b3_full {
        head_b3.get_or_insert_with(|| format!("{path}.b3h"));
        layers_b3.get_or_insert_with(|| format!("{path}.b3l"));
    }
    // NEITHER, or BOTH, is a configuration error and not a verdict — so it exits
    // 2 and `--expect-reject` does not launder it into a pass.
    if expect_path.is_some() == unbound {
        eprintln!(
            "give exactly one of --expect <file> and --unbound.\n\
             A proof file alone establishes only that some assignment is consistent with \
             roots THAT FILE ITSELF CHOSE; it names no model. Supply the expectation you \
             hold, or say --unbound and read the downgraded verdict.\n{USAGE}"
        );
        return ExitCode::from(2);
    }
    // A CHAIN WITHOUT A REGISTRATION TO WALK FROM IS NOT A WEAKER CHECK, IT IS NO
    // CHECK — the links would be verified against nothing. Configuration error,
    // exit 2, and `--expect-reject` does not launder it into a pass.
    if !link_paths.is_empty() && expect_path.is_none() {
        eprintln!(
            "--links needs --expect. A rotation chain is walked FROM the roots an expectation \
             pins TO the roots this statement carries; with no expectation there is no \
             starting point and verifying the links would establish nothing.\n{USAGE}"
        );
        return ExitCode::from(2);
    }

    // Read the auditor's file FIRST: an unreadable expectation is the auditor's
    // own configuration error, and answering it with a verdict about the proof
    // would be the wrong answer to the wrong question.
    let expected = match &expect_path {
        None => None,
        Some(p) => match std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| {
            ModelExpectation::from_bytes(&b).map_err(|e| format!("{e:?}"))
        }) {
            Ok(e) => Some(e),
            Err(e) => {
                eprintln!(
                    "cannot read the expectation file `{p}`: {e}\n\
                     (a `.zkp` is NOT an expectation file — it has different magic, \
                     deliberately.)"
                );
                return ExitCode::from(2);
            }
        },
    };

    // **THE PROFILE COMES FROM THE FILE, BEFORE ANY FLAG IS READ.**
    //
    // Which module of the stack a proof is checked under must not be shell
    // hygiene. Every arm screen downstream (`verify_committed_requant`,
    // `verify_lean_cast`, `verify_mlp_half_sound_general`, the committed-cast
    // and bf16 dispatches) asks the process which arm it wants; with an
    // expectation in hand, the process's answer is the auditor's own file. The
    // file WINS over the shell — it is the input obtained independently of the
    // prover — and a shell that disagrees is a configuration error, exit 2,
    // named, not a verdict about the proof.
    //
    // `--unbound` adopts nothing and the shell decides, which is one more thing
    // that verdict does not establish.
    if let Some(e) = &expected {
        if let Err(why) = zkml_reduction::privacy_profile::adopt(e.profile) {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    }
    zkml_reduction::privacy_profile::print_profile_line();

    // STREAMED. `read_proof_file` would hold the whole file AND the structs
    // decoded from it — 3.65x the `.zkp` in peak RSS, measured, which is a hundred
    // gigabytes and up at the reference shape and is not something an auditor has.
    // This holds ONE LAYER at a time; see `proof_wire::open_proof_file` and
    // `logs/streamvfy-0828/verify-peak-rss.log`.
    // THE STATEMENT VERSION, FIELD ID AND SB13 come from the auditor's file, never
    // the proof (absent record = version 2, GF(p^2)); the grid is set before any table.
    let svr = expected
        .as_ref()
        .map(|e| e.statement_version())
        .unwrap_or_else(zkml_verifier::statement_v13::StatementVersion::v125);
    let sb_hex = svr.sb13.as_ref().map_or("none".to_string(), |b| {
        blake3::hash(&b.bytes()).as_bytes().iter().map(|x| format!("{x:02x}")).collect()
    });
    println!("statement version: ({}, {:#010x}, {sb_hex})", svr.stmt_version, svr.field_id);
    println!("[VERIFIER-BUILD] stmt_dev={}", zkml_verifier::fasr_next::DEV_BUILD);
    if let Some(line) = zkml_verifier::fasr_next::dev_statement_refusal_line(svr.stmt_version) {
        println!("{line}");
        return ExitCode::from(2);
    }
    if let Err(why) = svr.port_ok() {
        println!("REFUSED (statement version: {why})");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if svr.sb13.as_ref().is_some_and(|b| b.fp8_grid == zkml_verifier::statement_v13::GRID_OCP448)
        && zkml_reduction::fp8::set_grid(zkml_reduction::fp8::Fp8Grid::Ocp448).is_err()
    {
        println!("REFUSED (fp8 grid already set)");
        return ExitCode::FAILURE;
    }
    // THE LAYER DESIGN comes from the auditor's file too (absent = the port),
    // never the proof or the shell; a shell that disagrees is exit 2.
    let design = expected.as_ref().map(|e| e.layer_design()).unwrap_or_default();
    for (name, knob) in [
        (zkml_reduction::skel::DESIGN_VAR, zkml_reduction::skel::design_env_set()),
        (zkml_reduction::skel::AUDIT_DESIGN_VAR, zkml_reduction::skel::audit_design_env_set()),
    ] {
        match knob {
            Ok(None) => {}
            Ok(Some(s)) if s.design() == design => {}
            Ok(Some(s)) => {
                eprintln!(
                    "{name}={s:?} disagrees with the auditor's layer design {:?}",
                    zkml_reduction::skel::Stages::from_design(design)
                );
                return ExitCode::from(2);
            }
            Err(why) => {
                eprintln!("{why}");
                return ExitCode::from(2);
            }
        }
    }
    if let Err(why) = design.allowed_at(svr.stmt_version) {
        println!("REFUSED (layer design: {why})");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let stages = zkml_reduction::skel::Stages::from_design(design);
    if let Err(why) = zkml_reduction::skel::v4v::bwd::route_ok(stages, svr.stmt_version) {
        println!("REFUSED (layer design: {why})");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if bwd_pin.is_some() && !stages.bwd {
        eprintln!("--expect-bwd-statement needs layer design full,c2p,bwd or full,c2p,bwd,chain in the expectation");
        return ExitCode::from(2);
    }
    let head_b3_on = head_b3.is_some();
    if let Some(p) = &head_b3 {
        if !stages.chain {
            eprintln!("--head-b3 needs layer design full,c2p,bwd,chain in the expectation");
            return ExitCode::from(2);
        }
        #[cfg(feature = "field_k3")]
        let staged = std::fs::read(p)
            .map_err(|e| format!("cannot read `{p}`: {e}"))
            .and_then(|b| zkml_reduction::tv::m1_bwd_chain::head_b3::stage(&b));
        #[cfg(not(feature = "field_k3"))]
        let staged: Result<(), String> = Err(format!("`{p}`: the head section needs a GF(p^3) build"));
        if let Err(why) = staged {
            println!("REFUSED (head-b3: {why})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    }
    let layers_b3_on = layers_b3.is_some();
    if let Some(p) = &layers_b3 {
        if !stages.chain {
            eprintln!("--b3-layers needs layer design full,c2p,bwd,chain in the expectation");
            return ExitCode::from(2);
        }
        #[cfg(feature = "field_k3")]
        let staged = std::fs::read(p)
            .map_err(|e| format!("cannot read `{p}`: {e}"))
            .and_then(|b| zkml_reduction::tv::m1_bwd_chain::layers_b3::stage(&b));
        #[cfg(not(feature = "field_k3"))]
        let staged: Result<(), String> = Err(format!("`{p}`: the layers section needs a GF(p^3) build"));
        if let Err(why) = staged {
            println!("REFUSED (b3-layers: {why})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    }
    // `SB14` at version 4 (it carries `n_g` and the design), `SB13` at version 3.
    let sb_bytes = match zkml_verifier::statement_v13::first_absorb_any_design(svr.stmt_version, svr.sb13.as_ref(), svr.n_g, design) {
        Ok(b) => b,
        Err(why) => {
            println!("REFUSED (statement version: {why})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    };
    if let Err(why) = zkml_reduction::skel::adopt(stages, svr.stmt_version, sb_bytes) {
        eprintln!("{why}");
        return ExitCode::from(2);
    }
    let skel = stages.any();
    println!("layer design: {}", if skel { format!("new {stages:?}") } else { "port".to_string() });
    if skel {
        if let Err(why) = zkml_reduction::skel::layer_profile_ok() {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    }
    // A section the statement does not fix is refused both ways, by name.
    match zkml_reduction::skel::has_section(&path) {
        Ok(true) if !skel => {
            println!("REFUSED (layer design: the file carries a new-design section; the statement fixes the port)");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
        Ok(false) if skel => {
            println!("REFUSED (layer design: the statement fixes a new-design layer; the file has no section)");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
        _ => {}
    }
    let v4 = zkml_verifier::fasr_next::base_version(svr.stmt_version) == zkml_verifier::statement_v14::STMT_V14;
    let opened = if v4 {
        // Version 4: the file is container 8, read by the version-4 verifier.
        let pins = expected.as_ref().and_then(|e| e.v4_pins());
        let design = expected.as_ref().map(|e| e.layer_design());
        // A test-support build reads the registered test shapes (1x128x1); the
        // verifier of record has the settled layouts only.
        #[cfg(feature = "test-support")]
        let doors = zkml_reduction::skel::v4v::Doors::TestShapes;
        #[cfg(not(feature = "test-support"))]
        let doors = zkml_reduction::skel::v4v::Doors::Record;
        match zkml_reduction::skel::v4v::open_v4(&path, &svr, design, pins, doors) {
            Ok(v) => {
                if let Some(d) = bwd_pin {
                    zkml_reduction::skel::v4drv::pin_bwd_statement(d);
                }
                Ok(v)
            }
            Err(r) => {
                println!("REFUSED ({})", r.line());
                return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
        }
    } else if skel {
        zkml_reduction::skel::open_proof_file_skel(&path)
    } else {
        proof_wire::open_proof_file(&path)
    };
    let (stmt, streamed) = match opened {
        Ok(v) => v,
        Err(e) => {
            // A malformed file is a REFUSAL, not a crash. The decoder is total
            // (`zkml_verifier::wire`), so this branch is reached by every
            // truncation and every forged length prefix.
            println!("REFUSED (undecodable): {e}");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    };

    println!("statement: {} layers, pcs_queries={}", stmt.layers.len(), stmt.pcs_queries);
    // **THE CLAIM, IN ONE LINE AN OPERATOR CAN READ.** The response is what the
    // proof is about; printing only "VERIFIED" would leave a reader unable to
    // say WHAT was verified. `R` is spelled out because a one-token claim and a
    // whole response are the same verdict line otherwise.
    println!(
        "statement: prompt_len={}, R={} claimed position(s), response={:?}, eos_ids={:?} \
         (span {})",
        stmt.prompt_len,
        stmt.response.len(),
        &stmt.response[..stmt.response.len().min(32)],
        stmt.eos_ids,
        // WHICH ARM OF THE STOP RULE this statement is on. A reader who sees a
        // short span needs to know it was licensed, not merely accepted. The
        // dims are still HOSTILE here (`shape_ok` runs below), so the window
        // size is a checked shift: `n_s_vars = 64` in a forged file crashed
        // this print (2026-09-23, `malformed_files_are_refused_and_never_crash_
        // the_verifier`) where the next line would have refused it by name.
        match 1usize.checked_shl(u32::try_from(stmt.dims.n_s_vars).unwrap_or(u32::MAX)) {
            Some(s)
                if zkml_verifier::sound_inference::design_has_bwd(Some(design))
                    && stmt.response.is_empty()
                    && stmt.prompt_len as usize == s =>
            {
                "training mode (argmax hidden)"
            }
            Some(_) if stmt.response.is_empty() => "empty response; refused below",
            Some(s) if stmt.prompt_len as usize + stmt.response.len() == s + 1 => "fills the window",
            Some(_) => "ends early, on an EOS token",
            None => "n_s_vars out of range; refused below",
        }
    );
    if !stmt.shape_ok_for_design(Some(design)) {
        println!("REFUSED (statement shape)");
        return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    // THE AUDITOR'S OWN INPUT, BEFORE ANY ARITHMETIC. A pure comparison: it
    // absorbs nothing, so no Fiat-Shamir digest moves, and a proof about the
    // wrong model costs the auditor nothing to refuse.
    if let Some(e) = &expected {
        // THE CHAIN FIRST, because `check` compares the statement's roots to the
        // expectation's and a rotated commitment is SUPPOSED to differ. With
        // links supplied, what the expectation pins is the START of a chain; the
        // walk establishes that the statement's roots are its END, and `check`
        // then runs against the walked-to roots.
        //
        // Rebuilding the expectation with the statement's roots is safe ONLY
        // because `walk_chain` proved each step: every root below is one the
        // registered root reaches through verified same-tensor links, so the
        // substitution is the conclusion of an argument and not an assumption.
        let mut e = e.clone();
        if !link_paths.is_empty() {
            let mut links = Vec::with_capacity(link_paths.len());
            for p in &link_paths {
                match std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| {
                    zkml_reduction::commitment_link::CommitmentLink::from_bytes(&b)
                        .map_err(|e| format!("{e:?}"))
                }) {
                    Ok(l) => links.push(l),
                    Err(why) => {
                        eprintln!("cannot read the link file `{p}`: {why}");
                        return ExitCode::from(2);
                    }
                }
            }
            let pcs = zkml_reduction::hash_pcs::LigeroPcs { queries: stmt.pcs_queries };
            let (reg, got) = zkml_reduction::commitment_link::pinned_roots(&e, &stmt);
            let t0 = std::time::Instant::now();
            if let Err(why) = zkml_reduction::commitment_link::walk_chain(&pcs, &reg, &got, &links) {
                println!("REFUSED (chain: {why})");
                return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
            println!(
                "chain: {} link(s) verified in {:.3} s — the statement's commitments are \
                 reachable from the registered ones by same-tensor rotations",
                links.len(),
                t0.elapsed().as_secs_f64()
            );
            e.adopt_walked_roots(&stmt);
        }
        if let Err(why) = e.check(&stmt) {
            println!("REFUSED (expectation: {why})");
            return if expect_reject { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
    }

    let sv = svr.sb13.as_ref();
    let t0 = std::time::Instant::now();
    let fetch = |i: usize| streamed.layer(i);
    let ok = verify_sound_inference_streamed_sv(
        &stmt,
        sv,
        &streamed.proof,
        &LayerSource::Streamed {
            n: streamed.len(),
            fetch: &fetch,
            probes: streamed.probes(),
        },
    );
    // Every skeleton site proof must have been consumed by a plug point.
    let ok = ok && (!skel || zkml_reduction::skel::sites_drained());
    let dt = t0.elapsed().as_secs_f64();
    // WHAT THE STREAMING COST, printed rather than inferred: the memory is bought
    // with re-decodes, and an auditor budgeting against a wall-clock threshold
    // needs the price on the same line as the verdict.
    let (nd, ds) = streamed.decode_cost();
    println!("stream: {nd} part decodes, {ds:.3} s reading+decoding");

    // THE AUDITOR'S OWN BUCKET TABLE. `ZKML_PROFILE=1` only, and it prints
    // AFTER the verdict work, so nothing here can influence it. The verify-side
    // leaf keys (`vfy.*`, `fs.*`) and the `vrf.*` regions already existed; until
    // now only the in-process bench could read them, so every OUT-OF-PROCESS
    // verify number in the tree was a bare wall clock with no attribution behind
    // it. `dt` is that wall — the same number the verdict line quotes — so the
    // shares have the denominator a reader expects.
    if zkml_reduction::runtime::flag("ZKML_PROFILE") {
        zkml_reduction::profile::print_region_report("zkml_verify_file");
        let wall = std::time::Duration::from_secs_f64(dt);
        zkml_reduction::profile::print_report("zkml_verify_file", wall);
        zkml_reduction::profile::print_residue(wall, zkml_reduction::profile::ALL_LEAF_PREFIXES);
    }

    // A bwd step passes only with its backward section run and its open list.
    let bwd_line = zkml_reduction::skel::v4drv::bwd_open_line();
    let ok = ok && (!stages.bwd || bwd_line.is_some());
    // A staged head section passes only when it ran to its opening.
    #[cfg(feature = "field_k3")]
    let head_line = if head_b3_on { zkml_reduction::tv::m1_bwd_chain::head_b3::summary().map(|s| s.line()) } else { None };
    #[cfg(not(feature = "field_k3"))]
    let head_line: Option<String> = None;
    if head_b3_on && head_line.is_none() {
        println!("REFUSED (head-b3: the staged head section did not run to its opening)");
    }
    let ok = ok && (!head_b3_on || head_line.is_some());
    // A staged layers section passes only when every layer ran to its opening.
    #[cfg(feature = "field_k3")]
    let layers_line = if layers_b3_on { zkml_reduction::tv::m1_bwd_chain::layers_b3::summary().map(|s| s.line()) } else { None };
    #[cfg(not(feature = "field_k3"))]
    let layers_line: Option<String> = None;
    if layers_b3_on && layers_line.is_none() {
        println!("REFUSED (b3-layers: the staged layers section did not run to its openings)");
    }
    let ok = ok && (!layers_b3_on || layers_line.is_some());
    // A private-weights file verifies only here, in a test-support build.
    let mut dev = if v4 && stmt.hiding.weights() { " DEV (private weights, test-support verifier, not of record)" } else { "" }.to_string();
    if let Some(l) = bwd_line.as_ref().filter(|_| stages.bwd) {
        dev.push(' ');
        dev.push_str(l);
    }
    if let Some(l) = &head_line {
        dev.push(' ');
        dev.push_str(l);
    }
    if let Some(l) = &layers_line {
        dev.push(' ');
        dev.push_str(l);
    }
    if ok {
        match &expect_path {
            Some(p) => println!(
                "VERIFIED in {dt:.3} s (BOUND to the expectation in {p}) statement=({}, {:#010x}, {sb_hex}){dev}",
                svr.stmt_version, svr.field_id
            ),
            // THE DOWNGRADED VERDICT. It is on the verdict line itself, not in a
            // banner above it, because the line is what gets pasted into a
            // report — and mistaking an unbound accept for a bound one is the
            // whole defect this option is fenced off from.
            None => println!(
                "VERIFIED (UNBOUND) in {dt:.3} s: no expectation file was supplied, so this \
                 establishes only that the proof is internally consistent with roots, dims, \
                 a RoPE config, leaf exponents, A PROMPT AND A COMPLETION that THE PROOF FILE \
                 ITSELF CHOSE. It does NOT establish which model ran, which weights were used, \
                 which tokens went in, which token came out, or that this is the run you asked \
                 about. Re-run with --expect <file>.{dev}"
            ),
        }
    } else {
        if let Some(r) = zkml_reduction::skel::v4drv::refusal() {
            println!("REFUSED ({})", r.line());
        }
        println!(
            "REFUSED (verification failed) in {dt:.3} s statement=({}, {:#010x}, {sb_hex})",
            svr.stmt_version, svr.field_id
        );
    }
    if expect_reject {
        if ok { ExitCode::FAILURE } else { ExitCode::SUCCESS }
    } else if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
