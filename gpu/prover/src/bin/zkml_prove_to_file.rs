//! **PROVER SIDE of the out-of-process boundary.** Produce a sound resident
//! inference proof and write it to a file. Nothing else.
//!
//! ```text
//!   cargo run --release --bin zkml_prove_to_file -- /tmp/proof.zkp
//! ```
//!
//! Its counterpart is `zkml_verify_file`, which reads that file and checks it in
//! a SEPARATE PROCESS with no prover object anywhere. Together they are the
//! executable form of the claim `archive:verifier-boundary` §6.2 could not make: the
//! boundary is byte-level, not merely type-level.
//!
//! There is a THIRD binary now, and it is the auditor's:
//! `zkml_expect_from_model` derives a `ModelExpectation` from the checkpoint —
//! the roots, `LeafFracs`, `dims`, the RoPE config — so that `zkml_verify_file`
//! has something of its own to check the statement against. It shares
//! `zkml_proto::toy_model` with this program (both build the same "published
//! checkpoint") but reads nothing this program writes.
//!
//! A `[[bin]]` and not an `examples/` entry, deliberately: cargo exports
//! `CARGO_BIN_EXE_zkml_prove_to_file` to integration tests for bin targets only,
//! so `tests/out_of_process_verify.rs` can drive the real executables instead of
//! calling library functions and calling it "out of process".
//!
//! The model is small and synthetic — this program demonstrates and MEASURES the
//! pipeline, it is not the headline benchmark. `ZKML_SEQ_VARS` / `ZKML_FF_VARS` /
//! `ZKML_VOCAB_VARS` / `ZKML_LAYERS` scale it so the proof-size measurement can be
//! taken at more than one point (see `PROOF_SIZE_CSV` on stdout).

use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::hash_pcs::LigeroPcs;
use zkml_proto::proof_wire;
use zkml_proto::resident::model::sound::{layer_leaf_fracs, LayerLeafFracs};
use zkml_proto::toy_model::{env_or, ToyModel};

/// The memory report, at every point this binary can exit.
///
/// Both halves are SELF-SILENCING — `print_mem_marks` returns on an empty mark
/// log and `print_rss_timeline` on an empty timeline — so this needs no flag
/// gate of its own and an unset run prints exactly what it printed before. That
/// is deliberate and unlike `print_report`'s gate: `profile::report()` returns
/// rows whether or not profiling ran, so an ungated call there prints a bare
/// header; these two print nothing at all.
///
/// It is a FUNCTION and not two lines copied three times because the three exits
/// (`ACCEPT_ONLY`, `GEN_ONLY`, the prove path) are exactly the places the
/// previous instruments in this file drifted apart — `gpu_dispatch::print_report`
/// reached one of the three, which is how it missed 94 % of the wall.
fn print_memory_report() {
    zkml_proto::profile::print_mem_marks();
    // …and the SAMPLED trace, which is what the marks cannot give: a mark
    // observes a boundary, and `VmHWM` says only that the peak happened
    // somewhere inside the phase before it. `[RSS] PEAK` names the phase.
    zkml_proto::profile::print_rss_timeline();
}

/// The flag `zkml_reduction::runtime::wit_dev_flag` reads.
const WIT_DEV: &str = "ZKML_WIT_DEV";

/// The proof-end layout of the dims of this run (any registered Llama 3.2
/// shape), checked against the `PD` dims it is bound to. `bwd` (the design's
/// M1 step): oracle 6 also holds the backward slots, oracle 5 the norm gains.
/// `chain` (Stage B.2 `ZKML_M1_CHAIN=1`): `PeOpts::M1_BWD_CHAIN` (130 oracle-6 slots).
#[cfg(feature = "skel")]
fn v4_layout(
    dims: &zkml_proto::resident::model::faithful_inference::InferenceDims,
    bwd: bool,
    chain: bool,
) -> Result<zkml_proto::skel::v4::EndLayout, String> {
    let lay = zkml_proto::skel::v4::EndLayout::pe_dims_registered_ex(dims, bwd, bwd, chain)?;
    lay.check_pd_dims(zkml_proto::skel::v4::pd_dims(dims))?;
    Ok(lay)
}

fn main() {
    // CC-42: a known-seed build must not prove private (public masks).
    if let Some(msg) = zkml_proto::resident::model::sound::test_seed_private_refusal() {
        eprintln!("{msg}");
        std::process::exit(2);
    }
    zkml_proto::runtime::init_rayon_pool();
    let lat0 = std::time::Instant::now();
    let lat = |what: &str| {
        if zkml_reduction::runtime::flag("ZKML_PROFILE") {
            println!("[LAT] t={:.3} s {what}", lat0.elapsed().as_secs_f64());
        }
    };
    // The CUDA context takes about 1 s; build it while the weights load.
    #[cfg(feature = "cuda_kernels")]
    if zkml_reduction::runtime::flag("ZKML_GPU_RESIDENT") {
        std::thread::spawn(|| {
            unsafe extern "C" {
                fn cudaFree(p: *mut std::ffi::c_void) -> i32;
            }
            unsafe { cudaFree(std::ptr::null_mut()) };
        });
    }
    // **THE MEMORY INSTRUMENT, ON THE BINARY THAT ALLOCATES.** `ZKML_RSS_MS` was
    // declared in `runtime.rs`'s env table, printed in the env header as class
    // `C`, and read by NOTHING in this binary: `rss_sampler_start` and
    // `print_rss_timeline` had one call site each and both were in
    // `examples/resident_sound_inference_bench.rs`. So the 2026-09-26 box run
    // with `ZKML_RSS_MS=50` set produced zero `[RSS]` lines, and every falsifier
    // in #74 §7 — all of which read `VmHWM` or `[RSS] PEAK` — was unevaluable.
    // Same family as `ZKML_LAZY_MIRROR` (fba938e) and `gpu_dispatch::print_report`
    // (cf182b2): declared, documented, printed, wired to nothing that mattered.
    //
    // FIRST LINE of `main` and not later, because `rss_t0` is set by whoever
    // touches it first and every sample's `t` is measured from it — arm it after
    // the checkpoint load and the trace starts with several GiB already resident
    // at `t=0` with no phase to charge them to. Spawns no thread and allocates
    // nothing unless `ZKML_RSS_MS` is a positive integer.
    zkml_proto::profile::rss_sampler_start();
    // Before the first scope, so the whole run is on the nsys timeline.
    zkml_proto::nvtx::install();
    // WHICH MODULE OF THE STACK THIS PROOF IS, on the line an operator pastes
    // into a report — and, when the bundle was edited by hand, every flag that
    // disagrees with it. The auditor prints the same line from the EXPECTATION.
    zkml_reduction::privacy_profile::print_profile_line();
    // THE LAYER DESIGN is a statement item: the prover takes it from its
    // statement knobs and adopts it with the version below, before any read.
    let design = zkml_reduction::skel::design_from_env().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let m1_chain = design.chain || zkml_reduction::runtime::flag("ZKML_M1_CHAIN");
    if m1_chain && !design.bwd {
        eprintln!("REFUSED: ZKML_M1_CHAIN=1 requires the M1 backward design (ZKML_STMT_DESIGN=full,c2p,bwd or full,c2p,bwd,chain)");
        std::process::exit(2);
    }
    if !design.full && zkml_reduction::runtime::flag("ZKML_C3_DEV") {
        eprintln!("ZKML_C3_DEV=1 needs the full new-design layer (ZKML_STMT_DESIGN=full); it is not ignored");
        std::process::exit(2);
    }
    // Version 4: the named refusals (exit 2) before anything else runs.
    zkml_proto::stmt_v13::screen_prover_v14(Some(design.design()).filter(|d| !d.is_port()));
    // The open-only device flags have no private-safe form: refused by name before any work.
    if let Err(why) = zkml_proto::v4_route::screen_open_only_flags() {
        eprintln!("{why}");
        std::process::exit(2);
    }
    if !design.full && zkml_reduction::runtime::wit_dev_flag() {
        eprintln!("{WIT_DEV} needs the full new-design layer (ZKML_STMT_DESIGN=full); it is not ignored");
        std::process::exit(2);
    }
    if design.any() {
        if !cfg!(feature = "skel") {
            eprintln!("a new-design layer needs a binary built with the `skel` feature");
            std::process::exit(2);
        }
        if let Err(why) = zkml_reduction::skel::profile_ok_at(zkml_proto::stmt_v13::version_from_env()) {
            eprintln!("{why}");
            std::process::exit(2);
        }
        if let Err(why) = design.design().allowed_at(zkml_proto::stmt_v13::version_from_env()) {
            eprintln!("{why}");
            std::process::exit(2);
        }
    }
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    let path = cli_args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "/tmp/zkml_sound_inference.zkp".into());
    // `--head-b3`: the Stage B.3 head section of the chained step, to `<path>.b3h`.
    // `--b3-layers`: the Stage B.3 section of the 8 layers, to `<path>.b3l`.
    // `--b3-full`: both.
    // `--training-mode`: omit argmax reveal and OUT_TOKEN/RESPONSE on LD_BWD.
    let training_mode =
        cli_args.iter().any(|a| a == "--training-mode") || zkml_reduction::runtime::flag("ZKML_TRAINING_MODE");
    let b3_full = cli_args.iter().any(|a| a == "--b3-full");
    let head_b3 = b3_full || cli_args.iter().any(|a| a == "--head-b3") || zkml_reduction::runtime::flag("ZKML_HEAD_B3");
    let layers_b3 = b3_full || cli_args.iter().any(|a| a == "--b3-layers") || zkml_reduction::runtime::flag("ZKML_LAYERS_B3");
    if training_mode && !design.bwd {
        eprintln!(
            "REFUSED: --training-mode requires a training design carrying bwd (ZKML_STMT_DESIGN=full,c2p,bwd or full,c2p,bwd,chain)"
        );
        std::process::exit(2);
    }
    zkml_reduction::resident::head::sound::set_training_no_argmax(training_mode);
    if (head_b3 || layers_b3) && !(m1_chain && design.chain) {
        eprintln!(
            "REFUSED: --head-b3, --b3-layers and --b3-full need the chained step (ZKML_STMT_DESIGN=full,c2p,bwd,chain); nothing was proved or written"
        );
        std::process::exit(2);
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    {
        zkml_proto::tv::head_bwd_gpu::set_enabled(head_b3);
        zkml_proto::tv::b3_layers_gpu::set_enabled(layers_b3);
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel")))]
    if head_b3 || layers_b3 {
        eprintln!("--head-b3, --b3-layers and --b3-full need a cuda_kernels, field_k3, skel build");
        std::process::exit(2);
    }
    // The fp8 grid of the statement version, before anything is quantized.
    zkml_proto::stmt_v13::apply_grid_from_env(true);

    // THE MODEL. `zkml_proto::toy_model` is the stand-in for a published
    // checkpoint, and it is a shared module rather than twenty lines duplicated
    // here so that the AUDITOR'S producer (`zkml_expect_from_model`) can build
    // the same tensors without reading anything this program writes.
    // …and `from_env_or_zkll` rather than `from_env`, so that `ZKML_LLAMA_ZKLL`
    // points this binary at the REAL Llama-3.2-1B checkpoint. Unset, it IS
    // `from_env` and nothing about this run moves.
    let mut m = ToyModel::from_env_or_zkll();
    lat("model loaded");
    // TAKEN, not cloned, and taken HERE so the rest of the function can borrow
    // `m`: both tables are `dm x Vocab` and at real 1B widths that is 2.1 GiB
    // each, they are read at exactly one place, and `prove_model_sound` takes
    // them by value for the reason its own doc gives.
    let (w_embed_f, w_unemb_f) = (std::mem::take(&mut m.w_embed), std::mem::take(&mut m.w_unemb));
    let m = m;
    let dims = m.dims;
    zkml_proto::stmt_v13::screen_prover_layers_v14(dims.n_layers);
    // ISSUE #123: a private run whose per-head tensors cannot hide is refused
    // HERE, before anything is committed. `prove_model_sound_batch_spill` holds
    // the same check as the backstop for every other caller. Llama Nano (S 256,
    // d_h 64) is 2^14 cells: the floor is 2^13, so no refusal (tests/tv_nano_layout.rs).
    if zkml_proto::resident::model::sound::hiding_from_env().activations() {
        if let Some(msg) = zkml_reduction::resident::reduce::activation_width_refusal(
            dims.n_s_vars,
            dims.n_dim_vars,
        ) {
            panic!("{msg}");
        }
    }
    let (x0, rope_cfg) = (&m.x0, &m.rope);
    // STATEMENT VERSION (spec v1.3 S-V): `SB13` from the same pins the auditor's
    // producer reads; `None` (version 2, the default) moves no byte.
    let sv13 = zkml_proto::stmt_v13::block_from_env(&m.rope, &m.silu);
    lat("statement block (weights digest checked)");
    let sv = zkml_proto::stmt_v13::version_from_env();
    let sb13 = sv13.as_ref().map(|b| {
        if design.chain {
            zkml_proto::stmt_v13::statement_bytes_for_design(sv, b, design.design().0)
        } else if design.bwd {
            zkml_proto::stmt_v13::statement_bytes_for_design(sv, b, zkml_verifier::statement_v14::DESIGN_M1)
        } else {
            zkml_proto::stmt_v13::statement_bytes(sv, b)
        }
    });
    if sb13.is_some() {
        println!("STMT_VERSION={sv}");
    }
    if let Err(why) = zkml_reduction::skel::adopt(design, sv, sb13.clone()) {
        eprintln!("{why}");
        std::process::exit(2);
    }
    // The byte 8 of the SB14 block the prover really absorbs (4, 0xF4, or none).
    match zkml_reduction::skel::sb13() {
        Some(b) if b.len() > 8 && &b[..8] == zkml_verifier::statement_v14::SB14_MAGIC => {
            println!(
                "[STMT-VERSION] sb14_byte8={} t1_mode={}",
                if b[8] == 4 { "4".to_string() } else { format!("{:#04X}", b[8]) },
                zkml_reduction::skel::c2p_mode()
            );
        }
        _ => println!("[STMT-VERSION] sb14_byte8=none t1_mode={}", zkml_reduction::skel::c2p_mode()),
    }
    if design.any() {
        println!("[SKEL] stages {:?} (statement version {sv})", zkml_reduction::skel::stages());
    }
    // Version 4: the port's weight, `x0` and embedding claims go to `Lambda`
    // (spec 11.4 (g)); the port opens no Ligero commitment.
    #[cfg(feature = "skel")]
    if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14 {
        use zkml_proto::skel::v4::{route, EndMode};
        let lay = v4_layout(&dims, design.bwd, m1_chain).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
        if design.bwd && !zkml_reduction::skel::private_v4() {
            eprintln!("REFUSED: an M1 step (design bwd) runs in the private-weights profile only (its D-s units are masked)");
            std::process::exit(2);
        }
        let end_mode = if zkml_reduction::skel::private_v4() { EndMode::Private } else { EndMode::Open };
        route::begin(lay, end_mode);
        #[cfg(not(feature = "cuda_kernels"))]
        {
            eprintln!("statement version 4 needs a build with cuda_kernels (the proof-end commits on the GPU)");
            std::process::exit(2);
        }
    }
    let r = vec![B::from(1u64); dims.s()];
    let field_w = m.field_weights();
    // Every exit after the seed draw wipes it (RZK M3 L6): this guard covers
    // a panic unwind, `exit_wiped` the explicit exits.
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    let _attempt_guard = zkml_proto::skel::attempt::Guard;
    // Version 4: commit oracles 5 and 6 for MR14 and BR14 (before P1).
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14 {
        use zkml_proto::skel::v4::{end, EndMode};
        let lay = v4_layout(&dims, design.bwd, m1_chain).expect("registered layout");
        lat("field weights built");
        let t_h = std::time::Instant::now();
        let model = end::model_slot_data(&lay, &w_embed_f, &w_unemb_f, &field_w).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
        let bnd = end::boundary_slot_data_open(&lay, &m.x0).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
        let hiding = zkml_proto::resident::model::sound::hiding_from_env().0;
        let sb14 = sb13.clone().expect("version 4 has its statement block");
        if zkml_reduction::skel::private_v4() {
            // Private weights: the weight sum-checks run masked (MSC); schedule and heads come from dims.
            let sd = zkml_reduction::skel::msc_prove::SchedDims {
                layers: dims.n_layers as u32,
                n_q_heads: dims.n_q_heads as u32,
                n_kv_heads: dims.n_kv_heads as u32,
                nm: dims.n_model_vars as u32,
                nd: dims.n_dim_vars as u32,
                nf: dims.n_ff_vars as u32,
                nvocab: dims.n_vocab_vars as u32,
            };
            let begun = if m1_chain {
                zkml_proto::skel::msc_route::begin_dims_m1_chain(&sd, lay.msc_base())
            } else if design.bwd {
                zkml_proto::skel::msc_route::begin_dims_m1(&sd, lay.msc_base())
            } else {
                zkml_proto::skel::msc_route::begin_dims(&sd, false, lay.msc_base())
            };
            begun.unwrap_or_else(|e| {
                eprintln!("{e}");
                zkml_proto::seed_exit::exit_wiped(2)
            });
        }
        end::begin(lay, if zkml_reduction::skel::private_v4() { EndMode::Private } else { EndMode::Open }, sb14, hiding, model, bnd).unwrap_or_else(|e| {
            eprintln!("{e}");
            zkml_proto::seed_exit::exit_wiped(2)
        });
        zkml_proto::skel::attempt::abort_point("after_begin");
        let (mr, br) = end::records().expect("heads");
        let h = |r: &[u8; 32]| r.iter().take(8).map(|x| format!("{x:02x}")).collect::<String>();
        lat("heads done");
        let br_s = if end::boundary_pending() { "pending (committed after the forward)".to_string() } else { format!("{}..", h(&br.root)) };
        println!("[V4] heads in {:.3} s: MR14 root {}.. BR14 root {br_s}", t_h.elapsed().as_secs_f64(), h(&mr.root));
    }

    // ── A REAL RMSNorm, because `r = 1` IS A DIVERGENT MODEL ────────────────
    //
    // This binary used to hand every site `r = 1` — RMSNorm as the identity —
    // and that is not "unscaled", it is a model whose residual stream grows
    // geometrically, because `h = silu(gate) ⊙ up` makes the layer map QUADRATIC
    // in its input and nothing divides it back down. MEASURED here at
    // `ZKML_D_MODEL_VARS=6 ZKML_FF_VARS=7` (the mid shape): the layer output goes
    // 2^1 → 2^28 → 2^48, about 20 bits a layer, so the MLP output's analytic
    // exponent walks 14 → 34 → 54 and at the THIRD layer the declared frac plus
    // the mantissa passes the 62-bit budget and `cast_resident` refuses. L=1 and
    // L=2 proved only because they stopped before the budget ran out; the depth
    // at which it runs out is `62 / (bits gained per layer)`, so it is a function
    // of the WIDTH, which is why the default shape reaches further than this one,
    // which dies at L=3. Making the weights zero-mean moves the wall by exactly
    // one layer and no further — a quadratic map cannot be tamed by shrinking its
    // constant.
    //
    // The width-dependence has since been SWEPT, and it corrects a number this
    // comment used to state from memory (`SHAPE_SWEEP.md` §4, §8.3, 2026-08-13).
    // At `ZKML_R_FRAC=0`, which restores the historical `r = 1` fixture exactly,
    // the DEFAULT shape proves at L=5 and refuses at L=6 — it never got to L=16
    // under the divergent model. Measured last-L-that-proves by width: default
    // `2^2/2^3` seq 4 -> 5, `2^4/2^5` -> 3, mid `2^6/2^7` -> 2, `2^7/2^8` -> 2.
    //
    // `resident::model::faithful_inference::derive_inference_row_scales` is the cure and
    // it already existed: one ordered sweep deriving each site's scale from the
    // buffer that site normalizes. `resident_sound_inference_bench` has called it
    // since wall #4 was closed; this binary was simply never wired to it, so the
    // shape sweep it exists to run could not go past two layers.
    //
    // `ZKML_R_FRAC` is the number of significant bits each row scale keeps, the
    // same knob and the same meaning as in the bench. `0` restores the historical
    // identity-RMSNorm fixture — and with it the wall.
    let r_frac = env_or("ZKML_R_FRAC", 12) as u32;
    // **THE SCREEN** — one line, always, naming the arm that was taken; and a
    // REFUSAL at second zero where the measured ceiling says this value cannot
    // prove. See [`screen_r_frac`] for why the screen is a WIDTH screen and not
    // a bound. The default is NOT changed: that would move what this binary
    // proves and make every past measurement non-comparable to a future one.
    eprintln!("{}", zkml_proto::toy_model::r_frac_line(dims.n_model_vars, dims.n_ff_vars, r_frac));
    if let Err(why) =
        zkml_proto::toy_model::screen_r_frac(dims.n_model_vars, dims.n_ff_vars, r_frac)
    {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(2);
    }
    let seed_rows: Vec<Vec<B>> = (0..dims.n_layers).map(|_| r.clone()).collect();
    // PLACEHOLDERS. `row_scale_bits = Some(r_frac)` below makes the PROVEN forward
    // derive every site's scale from the buffer that site normalizes, so these are
    // never read — and the SHADOW FORWARD this binary used to run first
    // (`derive_inference_row_scales`: L capturing layer runs plus L attention
    // probes, MEASURED at 2380.55 s against PROVE's 708.55 s at L=15 seq 4096, and
    // sitting OUTSIDE `t0` so it never appeared in `prove_s`) is gone. `weights`
    // still carries the fp8 tensors and the SiLU tables `layer_leaf_fracs` and
    // `statement_of` read below; only its two row-scale fields are placeholders.
    let weights = m.layer_weights(&seed_rows, &seed_rows);
    let pcs = LigeroPcs::shipped();
    // R-12 (a), (g): the Secret slab from its plan, or a refusal now.
    let slab_shape = zkml_proto::gpu1to1::residency::ProofShape {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_ff_vars: dims.n_ff_vars,
        n_dim_vars: dims.n_dim_vars,
        n_q_heads: dims.n_q_heads,
        n_vocab_vars: dims.n_vocab_vars,
        queries: pcs.queries,
        hiding: zkml_proto::resident::model::sound::hiding_from_env()
            != zkml_verifier::sound_inference::HidingPolicy::OPEN,
    };
    if let Err(why) = zkml_proto::gpu1to1::residency::setup_for_proof(&slab_shape) {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(2);
    }
    #[cfg(feature = "gk_test")]
    test_refusal_knob();
    // THE PROTOCOL LABEL. This binary used to pick its own
    // (`b"zkml-sound-inference-file"`), which was legal only because the label was
    // a STATEMENT FIELD the auditor seeded from — i.e. because the prover chose
    // the whole challenge stream. It does not any more; `statement_of` refuses.
    const LABEL: &[u8] = zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL;

    let t0 = std::time::Instant::now();
    // **WHERE THE RESPONSE STARTS.** `ZKML_PROMPT_LEN` (S-class: a different
    // prompt length is a different set of claimed positions, i.e. a different
    // statement), defaulting to the whole sequence — which is `R = 1` at the
    // last position, the prefill-argmax convention this binary always had. The
    // claimed TOKENS are not passed: `prove_model_sound` derives them from the
    // logits it computes, and prints them below so an auditor can put them in
    // its own expectation file.
    let prompt_len = std::env::var("ZKML_PROMPT_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(dims.s())
        .clamp(1, dims.s());
    // **WHERE THE RESPONSE MAY STOP.** `ZKML_EOS_IDS` (S-class: it is a field of
    // the statement and it is what licenses a span that does not fill the
    // window), comma-separated token ids, UNSET = empty = the pre-2026-09-22
    // rule, the span runs to the window end. For Llama 3 Instruct the set is
    // `128009,128001` (`<|eot_id|>`, `<|end_of_text|>`).
    //
    // An auditor has to pin the same set (`zkml_expect_from_model --eos-ids`) or
    // the expectation refuses by name: the rule is evaluated against the
    // STATEMENT's copy, so an unpinned set is a set the prover chose.
    //
    // **THE PARSE IS STRICT, and the auditor's always was** (`--eos-ids` ends in
    // an `.expect`). This one dropped whatever it could not read
    // (`filter_map(parse.ok())`), so `ZKML_EOS_IDS="128009 128001"` — a space
    // instead of a comma — was the EMPTY set: a full-window claim, proved at
    // full price, and refused by the auditor's expectation an hour later with
    // `eos_ids: expectation [128009, 128001], statement []`. A knob read and
    // silently not applied is this repo's dominant defect shape
    // (`docs/findings/redteam-eos-hcap-2026-09-23.md` A17), so a typo is a
    // refusal at second 0 instead of after the prove. EMPTY entries are still
    // skipped, which is what makes `ZKML_EOS_IDS=` and an unset variable the
    // same thing.
    //
    // **AND THE SET IS CANONICALISED — sorted, deduplicated — HERE.** It is a
    // SET, the rule reads it with `contains`, and the expectation compares it
    // with `!=`; without a canonical form `[128009,128001]` and `[128001,128009]`
    // are the same rule and a refusal by name (A6/A11). Both producers sort, the
    // verifier requires strictly increasing, so the order an operator types is
    // not a field of the statement.
    let eos_ids: Vec<usize> = {
        let mut v: Vec<usize> = std::env::var("ZKML_EOS_IDS")
            .unwrap_or_default()
            .split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| {
                x.trim().parse::<usize>().unwrap_or_else(|_| {
                    panic!(
                        "ZKML_EOS_IDS takes COMMA-separated token ids and `{}` is not one. The \
                         set is a field of the statement: an entry this prover cannot read is a \
                         set the auditor did not pin, so it is refused here rather than dropped.",
                        x.trim()
                    )
                })
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    if training_mode {
        if prompt_len != dims.s() {
            eprintln!("REFUSED: --training-mode requires ZKML_PROMPT_LEN={} (got {prompt_len})", dims.s());
            std::process::exit(2);
        }
        if !eos_ids.is_empty() {
            eprintln!("REFUSED: --training-mode requires empty ZKML_EOS_IDS");
            std::process::exit(2);
        }
        if zkml_reduction::runtime::flag("ZKML_ACCEPT_ONLY") || zkml_reduction::runtime::flag("ZKML_GENERATE") {
            eprintln!("REFUSED: --training-mode cannot be combined with ZKML_ACCEPT_ONLY or ZKML_GENERATE");
            std::process::exit(2);
        }
    }
    // **ACCEPT-ONLY: THE SPECULATIVE-DRAFTING ACCEPTOR** — `ZKML_ACCEPT_ONLY`
    // (S-class; set, this binary proves NOTHING and writes no `.zkp`).
    //
    // ONE faithful forward over the window it is HANDED, and one argmax per
    // claimed position off the same three inputs the prove path's `OutputClaim`
    // reads (`logits`, `final_rf`, `x_final_frac`). It answers exactly one
    // question — WOULD THE PROOF OF THIS EXACT WINDOW CLAIM THESE TOKENS? — for
    // the price of a forward instead of the price of a proof, so an untrusted
    // drafter can propose a whole response and have it checked in one step
    // rather than one step per token (`docs/findings/speculative-drafting-built.md`).
    //
    // **THE WINDOW IS PROMPT + DRAFT + PAD, AND THE PAD IS TOKEN 0.** That is
    // not a detail: it is the same window `generation_window` builds and the
    // same one `zkml_expect_from_model` derives for the unclaimed tail, so the
    // tensor this forward runs on IS the tensor the proof will run on and the
    // auditor will pin. The dynamic-scale obstruction
    // (`whole-response-built.md` §6) is about a GROWING generation window
    // declaring different row scales from the final prefill-shaped one; hand the
    // final window and there is no second window to disagree with.
    //
    // A SHORT draft is therefore legal and meaningful — it is what an EOS stop
    // produces — as long as the caller pads with the same token 0 downstream,
    // which is done here so it cannot be got wrong. `ZKML_TOKEN_IDS` pads with
    // the checkpoint's BOS-equivalent and NOT with 0, so a caller handing a short
    // sequence to the proving run must spell the zeros out.
    //
    // The draft arrives in `ZKML_DRAFT_IDS` and not in `ZKML_TOKEN_IDS` because
    // the latter is a REAL-CHECKPOINT knob (`ToyModel::from_zkll` reads it; the
    // synthetic fixture ignores it), and the window is rebuilt here: the tail ids
    // are replaced and `x0` is re-gathered out of the embedding table, which is
    // the identity `prove_embed_gather` reduces to and the one the `ZKML_RIW=0`
    // generation path spells a few lines below.
    //
    // It is a PRE-CHECK and not a guarantee: `forward_logits` is an honest copy
    // of the prove path's forward, not the prove path itself (its own doc says
    // so). If the two ever disagree the FINAL prove refuses — `out.verified`,
    // teacher forcing, no `.zkp` written — so a wrong acceptor costs a refusal,
    // never a proof of a response nobody produced.
    if zkml_reduction::runtime::flag("ZKML_ACCEPT_ONLY") {
        let s = dims.s();
        assert!(
            prompt_len < s,
            "ZKML_ACCEPT_ONLY needs ZKML_PROMPT_LEN ({prompt_len}) BELOW the window 2^{} = {s}: \
             with nothing claimed past the prompt there is no draft to accept.",
            dims.n_s_vars
        );
        let draft: Vec<usize> = std::env::var("ZKML_DRAFT_IDS")
            .unwrap_or_default()
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| t.trim().parse::<usize>().expect("ZKML_DRAFT_IDS is comma-separated token ids"))
            .collect();
        assert!(
            draft.len() <= s - prompt_len,
            "ZKML_DRAFT_IDS carries {} ids against the {} the window has room for (2^{} = {s} \
             minus a prompt of {prompt_len}). A draft is what gets FED past the prompt; there is \
             nowhere to put the rest.",
            draft.len(),
            s - prompt_len,
            dims.n_s_vars,
        );
        assert!(
            draft.iter().all(|&t| t < dims.vocab()),
            "a drafted token id is past the vocabulary 2^{} this run proves",
            dims.n_vocab_vars
        );
        // THE WINDOW, and `x0` IS ITS GATHER. Pad id 0 past the draft — see the
        // block comment: it is `generation_window`'s convention and the
        // auditor's, and a different pad is a different `x0_root`.
        let mut ids: Vec<usize> = m.token_ids.clone();
        ids[prompt_len..prompt_len + draft.len()].copy_from_slice(&draft);
        ids[prompt_len + draft.len()..].fill(0);
        let (dm, vocab) = (dims.dm(), dims.vocab());
        let x0: Vec<B> = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed_f[k * vocab + ids[i]])
            .collect();
        let t_acc = std::time::Instant::now();
        let mut p = zkml_proto::gpu_pipeline::GpuPipeline::new();
        // Byte for byte the recipe `generate_greedily` uses for its own head.
        let unemb_s = zkml_proto::ozaki_grad::forward_scales_enabled()
            .then(|| zkml_proto::scale::leaf_frac(&w_unemb_f).map(|f| f.get()))
            .flatten();
        let w_unemb_dev = p.upload_base(&w_unemb_f);
        // **THE HEAD, RESTRICTED TO THE CLAIMED ROWS** `prompt_len - 1 .. s`. The
        // layer stack still runs on the whole window (attention reads every
        // position); only the final norm's GEMM skips the prompt rows nobody
        // argmaxes. EXACT, not a heuristic: nothing after the unembedding is a
        // whole-logits fact — see `forward_logits`' `logit_rows` doc — so no
        // argmax below can differ from the full head's. `logits` is PACKED:
        // claimed row `i` sits at `i * vocab`, while `final_rf` stays indexed by
        // sequence position.
        let claimed: Vec<usize> = (prompt_len - 1..s).collect();
        let (logits, final_rf, x_final_frac) = zkml_proto::resident::model::sound::forward_logits(
            &mut p, &x0, m.x0_frac, &weights, &w_unemb_dev, unemb_s, &r, rope_cfg, dims,
            Some(r_frac),
            Some(&claimed),
            // No K/V cache: this is the prefill, not a generation step.
            None,
        );
        // WHAT THE HEAD PAID, so a wall is attributable: GEMM rows / window rows.
        println!("HEAD_ROWS={}/{s}", claimed.len().next_power_of_two());
        let w_unemb_frac = zkml_proto::scale::leaf_frac(&w_unemb_f)
            .expect("the unembedding is a bounded dyadic leaf by construction")
            .get();
        // THE SAME `(prompt_len - 1..s)` RANGE, THE SAME `row_argmax` AND THE
        // SAME EOS STOP the prove path's `OutputClaim` is built with. `ours[i]`
        // is the argmax at position `prompt_len - 1 + i`, i.e. the token that
        // must be FED at `prompt_len + i` for teacher forcing to hold — for every
        // claimed position BUT THE LAST, which is generated beyond the span and
        // fed nowhere.
        let mut ours: Vec<usize> = Vec::with_capacity(s + 1 - prompt_len);
        for (i, &q) in claimed.iter().enumerate() {
            let t = zkml_proto::resident::head::sound::row_argmax(
                &logits[i * vocab..(i + 1) * vocab], final_rf[q], x_final_frac, w_unemb_frac,
            )
            .expect(
                "every claimed logits row must decode at `x_final_frac + leaf_frac(W_unemb)` — \
                 if it does not, the row is past the mantissa budget and no proof of it could \
                 verify",
            );
            ours.push(t);
            if eos_ids.contains(&t) {
                break;
            }
        }
        // WHAT THE DRAFTER GOT RIGHT — the measurement, and nothing the caller
        // has to trust. The last claimed token is fed nowhere, so only
        // `ours[..len-1]` is comparable to the draft.
        let fed_claim = &ours[..ours.len() - 1];
        let diverge = draft.iter().zip(fed_claim.iter()).position(|(a, b)| a != b);
        println!("SPAN={}\nACCEPT={}", ours.len(), diverge.unwrap_or(draft.len().min(fed_claim.len())));
        if let Some(i) = diverge {
            println!("DIVERGE_AT={i} OURS={} DRAFT={}", fed_claim[i], draft[i]);
        }
        // **OUR OWN ANSWER ON THIS WINDOW**, which is what a caller iterating to
        // a fixed point feeds back: the window `prompt + RESPONSE[..SPAN-1] +
        // zeros` is the next candidate, and the run whose candidate comes back
        // unchanged is the one to prove.
        println!(
            "RESPONSE={}",
            ours.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
        );
        // THE WINDOW THIS ANSWER IS ABOUT, in the spelling `ZKML_TOKEN_IDS`
        // takes — zeros included, since they are load-bearing.
        println!(
            "ACCEPT_WALL={:.3}\nTOKEN_IDS={}",
            t_acc.elapsed().as_secs_f64(),
            ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
        );
        // **THE BUCKETS, ON THE PATH THAT EXITS EARLY.** `ZKML_PROFILE=1` was
        // COLLECTING through this forward and printing nowhere: both print sites
        // (the per-phase tables and `print_report`) sit past the `return` below,
        // so the acceptor — the demo's long pole, and the one forward nothing
        // else in the run pollutes — was the single least attributable wall in
        // the binary. Same defect and same remedy as the `GEN_ONLY` arm's own
        // print (see the note at `print_report`'s other call site); printing is
        // C-class and changes no byte of any proof, and this path writes none.
        // The region report is added HERE and at `GEN_ONLY` because the residue
        // is the question a forward-only wall asks: `res.*`/`hst.*` leaves say
        // how much is keyed, `fwd.*` regions say where the rest went.
        // Gated like the other `print_report` call site and NOT like `GEN_ONLY`'s:
        // `report()` returns rows whether or not profiling ran, so an ungated
        // call prints a bare header on every acceptor round the demo takes.
        // `print_region_report` is self-silencing (no regions ⇒ no output), so it
        // needs no gate.
        if zkml_reduction::runtime::flag("ZKML_PROFILE") {
            zkml_proto::profile::print_report("zkml_prove_to_file (ACCEPT_ONLY)", t0.elapsed());
        }
        zkml_proto::profile::print_region_report("zkml_prove_to_file (ACCEPT_ONLY)");
        print_memory_report();
        return;
    }
    // **GENERATE, THEN PROVE** — `ZKML_GENERATE` (S-class, default OFF, so an
    // unset run is byte for byte the run that was there before).
    //
    // Unset, this binary proves the sequence it is HANDED and a `ZKML_PROMPT_LEN`
    // below the sequence length is refused by name (see the assert below): a
    // handed prompt is not its own greedy continuation, so teacher forcing
    // cannot hold. Set, the prompt is the first `ZKML_PROMPT_LEN` ids of the
    // model's token source and the REST IS GENERATED HERE, greedily, with the
    // shipped forward — one forward per token, each feeding its own argmax back
    // — and the proof is then taken ONCE over the finished prompt+response
    // window, prefill-shaped. That is the product shape
    // (`docs/findings/prove-whole-response-not-per-token-decode.md`).
    let generate = zkml_reduction::runtime::flag("ZKML_GENERATE");
    // **RUN IS WITNESS** — `ZKML_RIW`, S-class, DEFAULT ON, `=0` restores the old
    // two-program shape for one release so the two can be A/B'd.
    //
    // ON: the PROVER generates. It runs the first `R-1` greedy steps on its own
    // pipeline and its existing capturing forward IS step `R`, so a
    // generate-and-prove run costs `R` forwards and not `R+1`, and the witness is
    // the run's own rather than a repeat of it
    // (`docs/findings/run-is-witness-built.md` §2). The fail-closed refusal also
    // moves to BEFORE the prove instead of after it.
    //
    // OFF: generation happens here, in its own `GpuPipeline`, all `R` steps, and
    // the prover then runs the forward again. That is the 2026-09-21 shape.
    let riw = generate && zkml_reduction::runtime::flag_default_on("ZKML_RIW");
    // **GENERATION-ONLY DRY RUN** (`ZKML_GEN_ONLY`, C-class, default OFF): stop
    // after `GEN_DONE=`, before any commitment. It exists to price GENERATION at
    // a shape whose PROVE does not fit the box — the only way to read
    // seconds-per-token at L=16 on a laptop that must not run an L=16 prove
    // (`never-run-concurrent-l16-real-proves-on-laptop`). It proves NOTHING and
    // writes no file; the `GEN_ONLY=` line is the whole output.
    let gen_only = generate && zkml_reduction::runtime::flag("ZKML_GEN_ONLY");
    assert!(
        !(gen_only && riw),
        "ZKML_GEN_ONLY=1 needs ZKML_RIW=0. Under run-is-witness the last generation step IS \
         the proved forward, so there is no point to stop at that is still generation-only — \
         a run that measured it anyway would be timing the prover's prefill."
    );
    let mut gen_s = 0.0f64;
    let mut generated: Option<Vec<usize>> = None;
    let mut ids = m.token_ids.clone();
    let mut x0_gen: Vec<B> = Vec::new();
    // **STREAM THE ANSWER, THEN PROVE.** One `TOKEN=` line per token the moment
    // it exists, FLUSHED, so `scripts/chat_prove.sh` can detokenize and print the
    // growing response live instead of showing a blank terminal for the whole
    // generation and then a wall of text. The demo order is prompt -> streamed
    // answer -> prove -> verify -> verdict, and generation is the long pole
    // (`chat-demo.md`: 75% of the wall at L=16 seq 32), so it is the half that
    // most needs to be watchable.
    //
    // `TOKEN_WALL=` is that token's own seconds, so a reader can show a tokens/s
    // that updates rather than one average at the end; `GEN_DONE=` marks the
    // moment generation ends and proving starts, which is the one thing a stream
    // reader cannot infer because the prover then says nothing for minutes. It
    // fires off the token COUNT (`R` is known from the shape) precisely because
    // under `riw` the last token is emitted from inside the prover.
    //
    // `RESPONSE=` / `TOKEN_IDS=` below are UNCHANGED and still the auditor's
    // input; these lines are additive, and the out-of-process gate asserts the
    // `TOKEN=` sequence IS the `RESPONSE=` sequence in order, so a stream that
    // drifted from the proved claim is a test failure and not a cosmetic one.
    let r_total = dims.s() + 1 - prompt_len;
    let seen = std::cell::Cell::new(0usize);
    let gen_acc = std::cell::Cell::new(0.0f64);
    let on_token = |t: usize, secs: f64| {
        use std::io::Write;
        seen.set(seen.get() + 1);
        gen_acc.set(gen_acc.get() + secs);
        println!("TOKEN={t}\nTOKEN_WALL={secs:.3}");
        // …or the moment an EOS token is emitted, which is the other way
        // generation can end: the span stops there, inclusive, so no further
        // `TOKEN=` line will arrive and a reader waiting for the count would
        // hang until the prove finished.
        if seen.get() == r_total || eos_ids.contains(&t) {
            println!("GEN_DONE={:.3}", gen_acc.get());
        }
        let _ = std::io::stdout().flush();
    };
    if generate {
        assert!(
            prompt_len < dims.s(),
            "ZKML_GENERATE=1 with ZKML_PROMPT_LEN={prompt_len} at the sequence length 2^{} has \
             NOTHING TO GENERATE. Set ZKML_PROMPT_LEN below the sequence length: the response is \
             positions `prompt_len..seq`, and its first token is the argmax at `prompt_len - 1`.",
            dims.n_s_vars
        );
    }
    if generate && !riw {
        // **THE OLD PATH, `ZKML_RIW=0`.** All `R` steps in their own pipeline;
        // the prover then runs the forward an `R+1`-th time over the same window.
        let tg = std::time::Instant::now();
        let (fed, resp) = zkml_proto::resident::model::sound::generate_greedily(
            m.x0_frac, &weights, &w_embed_f, &w_unemb_f, &m.token_ids, prompt_len, &r, rope_cfg,
            dims, Some(r_frac), &eos_ids, &on_token,
        );
        gen_s = tg.elapsed().as_secs_f64();
        if gen_only {
            println!(
                "GEN_ONLY={gen_s:.3}\nGEN_ONLY_TOKENS={}\nRESPONSE={}",
                resp.len(),
                resp.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            );
            zkml_proto::profile::print_report("zkml_prove_to_file (GEN_ONLY)", t0.elapsed());
            zkml_proto::profile::print_region_report("zkml_prove_to_file (GEN_ONLY)");
            // The timings above say WHERE the seconds went; this says whether any
            // of them were on the device. Without it a GEN_ONLY run can only be
            // interrogated one site at a time, via `ZKML_REQUIRE_RESIDENCY=1`,
            // which aborts on the FIRST site that fell back.
            zkml_proto::gpu_dispatch::print_report("zkml_prove_to_file (GEN_ONLY)");
            print_memory_report();
            return;
        }
        // `x0` IS the gather of the FED ids — the same identity `ToyModel` builds
        // its own `x0` with, and the one `prove_embed_gather` reduces to.
        let (dm, vocab) = (dims.dm(), dims.vocab());
        x0_gen = (0..dims.s())
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed_f[k * vocab + fed[i]])
            .collect();
        ids = fed;
        generated = Some(resp);
    }
    let x0: &[B] = if generate && !riw { &x0_gen } else { x0 };
    // The tables the prover is about to take BY VALUE, kept only when
    // `ZKML_RIW_CHECK` is on — an unset run allocates nothing extra.
    let check_riw = riw && zkml_reduction::runtime::flag("ZKML_RIW_CHECK");
    let (w_embed_check, w_unemb_check): (Vec<B>, Vec<B>) = if check_riw {
        (w_embed_f.clone(), w_unemb_f.clone())
    } else {
        (Vec::new(), Vec::new())
    };
    // **ONE DOOR, BOTH ARMS.** The only difference between generating and being
    // handed a window is `SeqInput::generate`; everything else — including
    // `eos_ids` — is a property of the STATEMENT and belongs to both.
    //
    // It was two doors until 2026-09-22, and the second one dropped the EOS set:
    // `prove_model_sound` hardcodes `eos_ids: &[]` (documented, and correct for
    // its ten other callers), so a `ZKML_EOS_IDS` run WITHOUT `ZKML_GENERATE` —
    // which is what the speculative path in `scripts/chat_prove.sh` produces —
    // read the knob, proved a statement carrying an empty set, and was REFUSED
    // by the auditor's expectation with `eos_ids: expectation [128009, 128001],
    // statement []`. A knob read and silently not applied is this repo's
    // dominant defect shape, so the fix is to stop having a door that can drop
    // it rather than to remember to pass it. Gated by the `EOS_IDS=` assertion
    // in `the_acceptor_agrees_with_the_prover_and_catches_a_planted_token`.
    let seq = zkml_proto::resident::model::sound::SeqInput {
        x0,
        weights: &weights,
        final_rf: &r,
        attn_r: &seed_rows,
        mlp_rf: &seed_rows,
        // Under `riw` this is the PROMPT and the prover re-zeroes the tail and
        // produces the rest; otherwise it is the whole handed window.
        ids: &ids,
        prompt_len,
        row_scale_bits: Some(r_frac),
        eos_ids: &eos_ids,
        generate: riw.then_some(&on_token as &dyn Fn(usize, f64)),
    };
    let out = {
        // `lazy` was a literal `false` here, which is the half of the
        // `ZKML_LAZY_MIRROR` defect that `FLAGS.md` DOCUMENTS: the flag "reaches
        // the prover as the `lazy` argument of `prove_model_sound` and nothing
        // else" — except in THIS binary it never reached it, so the header printed
        // a flag the binary ignored. Resting state is unchanged (unset/`=0`/`=`
        // are OFF), so no existing measurement moves.
        //
        // **AND THIS IS THE CALL THAT MAKES GENERATION LAZY ON THE SHIPPED PATH.**
        // Under `ZKML_RIW` (DEFAULT ON) the prover generates on its own pipeline,
        // the one `prove_model_sound_batch_spill` hands `lazy` to — `generate_greedily`
        // and its own pipeline are only reached at `ZKML_RIW=0`. So the generation
        // fix is not complete without this line; there is no way to ask for a lazy
        // generation and an eager prove, because they are one pipeline.
        //
        // What carries the prove half: `resident_sound_inference_bench` has passed
        // this same flag into this same function at the reference shape for months
        // — L=11 and L=16 at seq 4096, `VERIFIED=true` (`logs/lazy_ladder/L11.log`,
        // `logs/L16/L16_spill.log`) — and the FS goldens hold under
        // `ZKML_POISON_ABSENT=1`, which forces lazy on everywhere `set_lazy_mirror`
        // is called. What is NEW here is lazy over GENERATION-INSIDE-THE-PROVER;
        // that panics on an unrouted read rather than proving a statement about an
        // empty tensor, which is the behaviour we want and the reason the poison
        // gate is the gate. See docs/findings/lazy-mirror-was-a-dead-flag-2026-09-23.md.
        let lazy = zkml_proto::gpu_pipeline::lazy_mirror_enabled();
        let (mut outs, committed) = zkml_proto::resident::model::sound::prove_model_sound_batch_sv(
            &pcs, &[seq], m.x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, LABEL, lazy,
            sb13.as_deref(),
        );
        let mut o = outs.pop().expect("one sequence in, one outcome out");
        o.committed = committed;
        if riw {
            gen_s = o.timings.generate;
        }
        o
    };
    if riw {
        // THE WINDOW THE PROVER GENERATED, for the `TOKEN_IDS=` line and for the
        // auditor's `x0` derivation. It is on the outcome because the run that
        // produced it is the run that proved it.
        ids = out.token_ids.clone();
        // **`ZKML_RIW_CHECK` — the one thing pipeline-sharing could break.**
        // C-class, default OFF. Moving generation onto the PROVER's
        // `GpuPipeline` means it now runs after the weight commits, against the
        // weight registry and the lazy-mirror policy the prover set. Nothing in
        // the forward reads any of that as a VALUE — but "nothing does" is the
        // shape of claim this repo has been bitten by, so this re-runs the whole
        // `R`-step loop in a FRESH pipeline, the old way, and asserts the fed
        // window and the response are identical. It costs `R` extra forwards and
        // is a debug knob, not a product path.
        if check_riw {
            let (fed, resp) = zkml_proto::resident::model::sound::generate_greedily(
                m.x0_frac, &weights, &w_embed_check, &w_unemb_check, &m.token_ids,
                prompt_len, &r, rope_cfg, dims, Some(r_frac), &eos_ids, &|_, _| {},
            );
            assert_eq!(
                fed, ids,
                "ZKML_RIW_CHECK: the generating prover's fed window differs from the standalone \
                 loop's. Sharing the prover's GpuPipeline changed the forward, which it must not."
            );
            assert_eq!(
                resp, out.out.response,
                "ZKML_RIW_CHECK: the generating prover's response differs from the standalone \
                 loop's."
            );
        }
    }
    let prove_s = t0.elapsed().as_secs_f64();
    // **FAIL-CLOSED, AND CHECKED HERE RATHER THAN HOPED FOR.** A growing
    // generation window and the final teacher-forced window are two different
    // tensors, and the declared exponents and row scales are whole-tensor facts,
    // so the argmax at a claimed position CAN differ between what this run
    // generated and what the prefill-shaped proof says it generated (the
    // dynamic-scale obstruction; `docs/findings/whole-response-built.md` §6).
    //
    // The proof states the FINAL window's argmaxes. If those are not the tokens
    // this run actually fed back, the `.zkp` would be a true statement about a
    // response the server never produced — so it is REFUSED, by name, before the
    // file is written and before `out.verified` is consulted (a divergence makes
    // teacher forcing fail, and that assert's message would blame ZKML_R_FRAC).
    if let Some(want) = &generated {
        let diff = want
            .iter()
            .zip(out.out.response.iter())
            .position(|(a, b)| a != b)
            .or((want.len() != out.out.response.len()).then_some(want.len().min(out.out.response.len())));
        assert!(
            diff.is_none(),
            "ZKML_GENERATE: REFUSED — THE TEACHER-FORCED WINDOW DOES NOT REPRODUCE THE \
             RESPONSE THIS RUN GENERATED, so no .zkp is written.\n\
             First divergence at response index {i} = claimed position {pos}: generated {g:?}, \
             final window {f:?}.\n\
             generated      = {want:?}\n\
             final window   = {fin:?}\n\
             This is the dynamic-scale obstruction (whole-response-built.md §6): the growing \
             generation window and the final prefill-shaped window declare different row scales \
             or exponents, so an argmax moved. It is FAIL-CLOSED by construction — a proof of \
             the final window would be a true statement about a response nobody produced — and \
             the shape and position above are the finding to report.",
            i = diff.unwrap_or(0),
            pos = prompt_len - 1 + diff.unwrap_or(0),
            g = want.get(diff.unwrap_or(0)),
            f = out.out.response.get(diff.unwrap_or(0)),
            want = want,
            fin = out.out.response,
        );
    }
    // A FAILURE HERE IS ALMOST ALWAYS `ZKML_R_FRAC`, AND THE BARE ASSERT DID NOT
    // SAY SO.
    //
    // `SHAPE_SWEEP.md` §4 records that past the row-scale ceiling
    // `prove_model_sound` returns `verified == false` rather than REFUSING, over
    // a one-octave band (two octaves out it raises a clean refusal). Nothing bad
    // ships — both production callers assert on this flag, which is why the
    // deeper defect is recorded and not yet fixed — but the message a caller got
    // named neither the knob nor the fact that its DEFAULT does not work at every
    // shape.
    //
    // MEASURED last-RF-that-proves at L=1 (2026-08-13):
    //   mid shape (d_model 2^6, d_ff 2^7)          : the ceiling is `bits(L) + RF <= 24`
    //   real 1B widths (d_model 2^11, d_ff 2^13)   : **RF <= 9**, and 10 fails
    // So the default of 12 proves at the mid shape and does NOT prove at real
    // width. The ceiling is a function of WIDTH and the default was chosen at the
    // mid shape.
    // Version 4: the in-process mirror still lacks the model-level rows
    // (V4V); an unverified file is written only with ZKML_V4_WRITE_UNVERIFIED=1.
    #[cfg(feature = "skel")]
    let v4 = zkml_reduction::skel::silu_swap_on();
    #[cfg(not(feature = "skel"))]
    let v4 = false;
    #[cfg(feature = "skel")]
    let v4_open = zkml_proto::skel::v4::write_unverified_allowed(
        out.verified || out.self_check_skipped,
        v4,
        std::env::var("ZKML_V4_WRITE_UNVERIFIED").ok().as_deref(),
    );
    #[cfg(not(feature = "skel"))]
    // ZKML_SELFCHECK=oop: no in-process verdict; the caller verifies out of process.
    let v4_open = out.verified || out.self_check_skipped || v4;
    #[cfg(feature = "skel")]
    let v4_open = v4_open && !zkml_proto::skel::attempt::forced("self_check_fail");
    if v4_open && !out.verified && !out.self_check_skipped {
        eprintln!("[V4] in-process check: verified = false; ZKML_V4_WRITE_UNVERIFIED=1, the file is still written (debug)");
    }
    assert!(
        v4_open,
        "the prover's own in-process check FAILED at L={} d_model=2^{} d_ff=2^{} seq=2^{} with \
         ZKML_R_FRAC={r_frac}.\n\
         This is most likely the row-scale ceiling, which is a function of WIDTH: measured at \
         L=1, real 1B widths prove at ZKML_R_FRAC<=9 and fail at 10, while the mid shape's \
         ceiling is `bits(L) + R_FRAC <= 24`. The default of 12 therefore does NOT prove at real \
         width. Try lowering ZKML_R_FRAC before looking anywhere else.\n\
         (R_FRAC costs about 2.2% of proof size across its whole usable range, so lowering it is \
         nearly free. If a LOW R_FRAC also fails, the cause is not this.)\n\
         **UNLESS ZKML_PROMPT_LEN IS SET BELOW THE SEQUENCE LENGTH** — here {prompt_len} against \
         2^{}. Then the likelier cause is TEACHER FORCING: the whole-response statement refuses \
         unless the token generated at each claimed position IS the token fed at the next one, \
         and ZKML_GENERATE is {}. Unset, this binary does NOT generate — it proves the prompt \
         it was handed, and a prompt that is not its own greedy continuation is REFUSED, by \
         design and fail-closed. Set `ZKML_GENERATE=1` to generate the response natively first \
         and then prove prompt+response in one prefill-shaped proof.",
        dims.n_layers, dims.n_model_vars, dims.n_ff_vars, dims.n_s_vars, dims.n_s_vars,
        if generate { "SET" } else { "UNSET" },
    );

    let silu_tbls: Vec<&[B]> = weights.iter().map(|w| w.silu_table).collect();
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    #[allow(unused_mut)]
    let mut stmt = zkml_proto::verifier_boundary::statement_of(
        // NO row scales: `BREAK3_RIDERS.md` §2.7 moved `r` / `rows` / `mlp_rows`
        // into `out.proof`, which `prove_model_sound` filled from the same three
        // vectors this binary derived and handed it.
        &pcs, LABEL, &out.x0_c, m.x0_frac, &out.w_unemb_c, out.w_unemb_frac, &out.w_embed_c,
        // `None` under `ZKML_PRIVATE_PROMPT=1` — the prompt leaves the statement.
        (!out.private_prompt).then_some(&ids[..]),
        &out.out,
        out.hide_activations,
        // `out.views`, NOT `out.caps`: the latter is EMPTY under `ZKML_CKPT=1`,
        // and `statement_of` used to zip it — a real proof of an L-layer model
        // would have shipped with a public statement about a ZERO-layer one.
        &out.committed, &out.views,
        &silu_tbls, &leaves, out.adims, out.ldims, out.hdims, out.logits_value, rope_cfg,
    );

    // Version 4 has no port Ligero root (11.4): the statement roots are zero,
    // as in the auditor's expectation.
    if zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
        let z = [0u8; 32];
        stmt.x0_root = z;
        stmt.w_unemb_root = z;
        stmt.w_embed_root = z;
        for l in &mut stmt.layers {
            for r in l.roots.wq.iter_mut().chain(&mut l.roots.wo).chain(&mut l.roots.wk).chain(&mut l.roots.wv) {
                *r = z;
            }
            l.roots.gate = z;
            l.roots.up = z;
            l.roots.down = z;
        }
        // E-19 (4): the prover refuses its own statement by the verifier's name and writes no file.
        if let Err(r) = zkml_reduction::skel::v4v::refuse_v4_silu_fields(&stmt) {
            eprintln!("{}", r.line());
            zkml_proto::seed_exit::exit_wiped(2);
        }
    }

    // `ZKML_SPILL_LAYERS` (issue #36): the layers are on disk, not in
    // `out.proof.layers`. The spilled writer splices them under the same header
    // and produces the same file — see `write_proof_file_spilled` — so nothing
    // below this line can tell which arm ran.
    let spill = out.layer_spill.as_ref();
    // A slab fault (R-12, R-13) fails the proof; no file is written.
    #[cfg(feature = "skel")]
    let verdict = if zkml_proto::skel::attempt::forced("residency_verdict") { Err("[T-SEED] forced residency verdict".to_string()) } else { zkml_proto::gpu1to1::residency::verdict() };
    #[cfg(not(feature = "skel"))]
    let verdict = zkml_proto::gpu1to1::residency::verdict();
    if let Err(why) = verdict {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(1);
    }
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    if zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::statement_v14::STMT_V14
        && zkml_proto::skel::v4::end::records().is_some_and(|(_, b)| b.mode == zkml_verifier::statement_v14::MODE_OPEN)
        && !zkml_proto::skel::v4::end::rs14_done()
    {
        eprintln!("row scales not bound before the first challenge: no RS14 in this version-4 open proof");
        zkml_proto::seed_exit::exit_wiped(2);
    }
    lat("before proof write");
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    zkml_proto::skel::attempt::abort_point("before_write");
    #[allow(unused_mut)]
    let mut n = proof_wire::write_proof_file_spilled(&path, &stmt, &out.proof, spill)
        .expect("write the proof file");
    #[cfg(feature = "skel")]
    if zkml_reduction::skel::any_on() {
        let k = zkml_proto::skel::append_section(&path).expect("append the skel section");
        println!("[SKEL] section {k} B appended");
        n += k;
        zkml_proto::skel::v4::end::clear();
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    if head_b3 {
        let Some(b) = zkml_proto::tv::head_bwd_gpu::take_section() else {
            eprintln!("REFUSED: --head-b3 and the proof carries no head section (not a chained step?)");
            zkml_proto::seed_exit::exit_wiped(1);
        };
        let side = format!("{path}.b3h");
        std::fs::write(&side, &b).expect("write the head section");
        println!("[HEAD-B3] section {} B written to {side}", b.len());
        for (k, fb) in zkml_proto::tv::head_bwd_gpu::take_forged() {
            let fp = format!("{side}.{k}");
            std::fs::write(&fp, &fb).expect("write a forged head section");
            println!("[HEAD-B3] NEGATIVE CONTROL forged section `{k}` {} B written to {fp}", fb.len());
        }
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    if layers_b3 {
        let Some(b) = zkml_proto::tv::b3_layers_gpu::take_section() else {
            eprintln!("REFUSED: --b3-layers and the proof carries no layers section (not a chained step?)");
            zkml_proto::seed_exit::exit_wiped(1);
        };
        let side = format!("{path}.b3l");
        std::fs::write(&side, &b).expect("write the layers section");
        println!("[LAYERS-B3] section {} B written to {side}", b.len());
        for (k, fb) in zkml_proto::tv::b3_layers_gpu::take_forged() {
            let fp = format!("{side}.{k}");
            std::fs::write(&fp, &fb).expect("write a forged layers section");
            println!("[LAYERS-B3] NEGATIVE CONTROL forged section `{k}` {} B written to {fp}", fb.len());
        }
    }
    lat("proof written");
    #[cfg(feature = "skel")]
    let c = proof_wire::census_spilled_at_statement(&out.proof, spill);
    #[cfg(not(feature = "skel"))]
    let c = proof_wire::census_spilled(&out.proof, spill);
    let stmt_bytes = stmt.to_bytes().len();
    // Per-part sizes. This USED to say the whole-model proof is EXACTLY
    // `head + L x layer + x0_open + x0_claim`, validated at L=1 vs L=2 to the
    // byte, so that an L-sweep was unnecessary. That was true of a FIXED-WIDTH
    // wire and is no longer true of this one: the reveal layer is LEB128-packed
    // and the Ligero path nodes are deduplicated, so per-layer BYTES depend on
    // the magnitudes a layer carries and on which paths its queries share, not
    // only on the dims. MEASURED (`SHAPE_SWEEP.md` §8.1): the identity is off by
    // +58 B at the toy default and -13,347 B (1.42%) at the mid shape, with
    // opposite signs and different causes (Ligero at the toy, the cast reveals at
    // the mid).
    //
    // `layer_bytes` below is therefore the cheapest layer in the stack, not the
    // marginal one: layer 0 consumes `x0`, whose elements are the integers 0,1,2
    // and pack into the shortest varints in the proof. The `=> L=16 ...` line
    // printed further down is built from it and is consequently 3.045% LOW when
    // run at L=1 (accurate to +/-0.09% from L>=3). To extrapolate honestly, take
    // the layer term as a DIFFERENCE of two runs, `(total(L2)-total(L1))/(L2-L1)`,
    // which predicts the measured L=16 proof to -0.119% from an L=2/L=4 pair.
    let head_bytes = proof_wire::part_bytes(&out.proof.head);
    // Layer 0's bytes off whichever source holds it — still layer 0, because the
    // comment above turns on it being the CHEAPEST layer and the `=> L=16` line
    // below is built from it. The spilled arm reads no bytes at all: the spill
    // recorded each encoded length as it wrote it.
    let layer_bytes = match spill {
        None => proof_wire::part_bytes(&out.proof.layers[0]),
        Some(s) => s.raw_len(0).expect("a proved model has a layer 0"),
    };
    let x0_bytes = proof_wire::part_bytes(&out.proof.x0_open);
    // THE PUBLISHED ACCUMULATOR, side by side with the measured bytes. STATUS.md's
    // "reveal 686.25 MiB" for L=16 is exactly this counter; it omits the Ligero
    // openings, the sum-check round polynomials and every length prefix.
    // From the SPILL'S OWN counter on the spilled arm, not from its decoded
    // layers: `reveal_bytes` does not travel on the wire, so a layer read back
    // reports zero. `LayerSpill::push` takes it while the layer is still in hand.
    let declared_reveal = match spill {
        None => out.proof.reveal_bytes(),
        Some(s) => s.reveal_bytes(),
    };
    // Statement: fixed part vs per-layer part, measured by emptying the layers.
    let mut s0 = stmt.clone();
    s0.layers.clear();
    let stmt_fixed = s0.to_bytes().len();
    let stmt_per_layer = (stmt_bytes - stmt_fixed) / dims.n_layers;

    println!("wrote {path}");
    // **THE CLAIM, IN MACHINE-READABLE LINES.** The prover advertises the
    // RESPONSE it derived; an auditor puts those numbers into its OWN
    // expectation file (`zkml_expect_from_model --prompt-len`) and the proof is
    // what has to establish them. Printed as `KEY=value` because
    // `tests/out_of_process_verify.rs` parses it — and because "the prover told
    // me" is exactly the right provenance for a CLAIM, as opposed to for the
    // model roots, which the auditor must derive itself.
    if training_mode || out.out.response.is_empty() {
        println!(
            "TRAINING_MODE=1\nPROMPT_LEN={}\nEOS_IDS={}\nTOKEN_IDS={}",
            out.out.prompt_len,
            out.out.eos_ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","),
            ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
        );
    } else {
        println!(
            "PROMPT_LEN={}\nRESPONSE={}\nEOS_IDS={}\nOUT_POS={}\nOUT_TOKEN={}\nTOKEN_IDS={}",
            out.out.prompt_len,
            out.out.response.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","),
            // THE EOS SET this statement carries, in the spelling
            // `zkml_expect_from_model --eos-ids` takes. Empty when the span fills
            // the window.
            out.out.eos_ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","),
            // The LAST claimed position and the LAST response token, kept under
            // their old names so the scripts that grep for them keep working. At the
            // default `prompt_len = seq_len` they are the whole claim.
            out.out.pos(out.out.len() - 1),
            out.out.response[out.out.len() - 1],
            // THE FED SEQUENCE — under `ZKML_GENERATE` its tail is what this run
            // generated, not what the model's token source held.
            ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
        );
    }
    println!(
        "  dims: L={} seq=2^{} d_model=2^{} d_ff=2^{} d_head=2^{} {}q/{}kv vocab=2^{}",
        dims.n_layers, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars, dims.n_dim_vars,
        dims.n_q_heads, dims.n_kv_heads, dims.n_vocab_vars
    );
    if generate {
        // GENERATION against the PROVE it feeds, both walls, so the line says
        // which of the two a generate-mode run is actually spending its time in.
        println!(
            "  generate wall         {gen_s:.3} s over {} greedy forwards ({:.3}x the prove wall)",
            // Under `riw` the prover ran R-1 of them and its CAPTURING FORWARD was
            // the R-th, so that one is in the `forward` bucket below and not here.
            if riw { out.out.len() - 1 } else { out.out.len() },
            gen_s / prove_s.max(f64::MIN_POSITIVE)
        );
    }
    println!("  prove wall            {prove_s:.3} s");
    // The four buckets behind that wall. `prove` is the headline one (the repo's
    // metric convention: prove only, verify separate, commit amortized for
    // inference), and opening batching moves all four in different directions.
    println!(
        "    commit {:.3} s | forward {:.3} s | PROVE {:.3} s | verify {:.3} s",
        out.timings.commit, out.timings.forward, out.timings.prove, out.timings.verify
    );
    // THE PER-PHASE APPORTIONMENT, with the right denominators. `print_report`
    // at the foot of this program shares every key against the WHOLE RUN — four
    // buckets, of which `PROVE` is one — so a leaf's row there cannot say
    // whether it is a prove cost or a witness cost, and `res.*`/`hst.*` accrue
    // in both. These three tables are the bench's, on the binary the demo
    // actually runs; the `phase_mark`s they subtract are already recorded inside
    // `prove_model_sound_batch`. `print_region_report` then says WHERE the
    // unkeyed residue those tables report was spent.
    if zkml_proto::runtime::flag("ZKML_PROFILE") {
        let ti = &out.timings;
        zkml_proto::profile::print_phase_leaves("phase.start", "setup.commit", ti.commit);
        zkml_proto::profile::print_phase_leaves("setup.commit", "fwd.witness", ti.forward);
        zkml_proto::profile::print_phase_leaves("fwd.witness", "PROVE", ti.prove);
        zkml_proto::profile::print_region_report("zkml_prove_to_file");
    }
    println!("  FILE TOTAL            {n} B  ({:.3} MiB)", n as f64 / 1048576.0);
    println!("    statement           {stmt_bytes} B");
    println!("    proof               {} B", c.total);
    println!(
        "      cast reveals      {} B over {} elems  ({:.3} B/elem MEASURED)",
        c.cast_reveal,
        c.cast_elems,
        c.bytes_per_cast_elem()
    );
    // **THE TOKEN BINDING'S PRICE, ON THE WIRE.** Both ends, separated: the
    // revealed logits row is the OUTPUT side and is `8·2^n_vocab_vars` bytes,
    // O(1) in the layer count; the rest is the INPUT side's gather sum-check and
    // its terminal claims. The gather's Ligero opening is inside `ligero` with
    // every other opening, so it is named here rather than double-counted.
    let gather_open = match &out.proof.embed_gather {
        zkml_reduction::embed_scatter::EmbedGatherProof::Public { w_open, .. } => {
            proof_wire::part_bytes(w_open)
        }
        // EACH INSTANCE's table opening and `x0` fold opening — the third (the
        // multiplicity column's) is inside that instance's tree and already in
        // `lookup_perm`, so counting it here would double it.
        // …plus the suffix tie's two openings when the window has a public run.
        zkml_reduction::embed_scatter::EmbedGatherProof::Private(m, suffix) => {
            m.folds
                .iter()
                .map(|f| proof_wire::part_bytes(&f.e_fold) + proof_wire::part_bytes(&f.x0_fold))
                .sum::<usize>()
                + suffix.as_ref().map_or(0, |st| {
                    proof_wire::part_bytes(&st.x0_open) + proof_wire::part_bytes(&st.e_open)
                })
        }
    };
    println!(
        "    TOKEN BINDING       {} B total ({:.3}% of the proof) = logits rows {} B (output) \
         + gather sum-check/claims {} B + gather opening {} B (input, counted in ligero)",
        c.token_binding + gather_open,
        100.0 * (c.token_binding + gather_open) as f64 / c.total as f64,
        c.logit_rows,
        c.token_binding - c.logit_rows,
        gather_open,
    );
    // COMMITMENTS vs OPENINGS vs COLUMNS. The statement carries one Merkle root
    // per commitment; the proof carries one `LigeroProofExt` per opening and
    // `queries` columns inside each. Printed together because "batch the
    // openings that share a commitment" is only a lever if some commitment is
    // opened more than once, and that is what these three numbers settle.
    let roots = stmt.roots();
    let distinct: std::collections::BTreeSet<_> = roots.iter().collect();
    println!(
        "    COMMITMENTS {} ({} distinct) | LIGERO OPENINGS {} | COLUMNS {} ({:.1}/opening) \
         | merkle path nodes {}",
        roots.len(),
        distinct.len(),
        c.ligero_openings,
        c.ligero_cols,
        c.ligero_cols as f64 / c.ligero_openings.max(1) as f64,
        c.ligero_path_nodes,
    );
    // WHERE THE LIGERO BYTES ARE, and what a Merkle MULTIPROOF would save.
    //
    // Every opening ships `queries` independent root-to-leaf paths over ONE tree,
    // so the upper levels are re-sent up to `queries` times. A multiproof sends
    // each distinct sibling once and lets the verifier fold the queried leaves
    // together. The count below is the exact node set such a proof needs; it is
    // reported rather than implemented because it changes the verifier's
    // `verify_path` loop and the wire format, which is a bigger change than a
    // deduplication.
    let mut all_paths = 0usize;
    let mut multi_paths = 0usize;
    let mut idx_bytes = 0usize;
    {
        let mut openings: Vec<&zkml_proto::hash_pcs::LigeroProofExt> =
            vec![&out.proof.head.w_open, &out.proof.x0_open];
        for l in &out.proof.layers {
            for o in [&l.mlp.mlp.down_open, &l.mlp.mlp.gate_open, &l.mlp.mlp.up_open] {
                openings.extend(o.as_ref());
            }
            // FOUR fused attention openings, not `2·n_q + 2·n_kv` per-head ones.
            if let Some(wo) = &l.attn.w_open {
                openings.extend([&wo.wq.open, &wo.wo.open, &wo.wk.open, &wo.wv.open]);
            }
        }
        for o in openings {
            let (_, cols) = o.wire_parts();
            let depth = cols.first().map(|(_, _, p)| p.len()).unwrap_or(0);
            all_paths += cols.iter().map(|(_, _, p)| p.len()).sum::<usize>();
            idx_bytes += cols.len() * 8;
            // Walk the tree upward: at each level the known nodes are the ones
            // derivable from the queried leaves; a sibling that is not itself
            // known must be transmitted.
            let mut known: std::collections::BTreeSet<usize> =
                cols.iter().map(|(i, _, _)| *i).collect();
            for _ in 0..depth {
                multi_paths += known.iter().filter(|i| !known.contains(&(*i ^ 1))).count();
                known = known.iter().map(|i| i >> 1).collect();
            }
        }
    }
    println!(
        "    MERKLE PATHS {} nodes ({} B) -> multiproof would need {} nodes ({} B), \
         saving {} B = {:.2}% of the proof | redundant column indices {} B = {:.2}%",
        all_paths,
        all_paths * 32,
        multi_paths,
        multi_paths * 32,
        (all_paths - multi_paths) * 32,
        100.0 * ((all_paths - multi_paths) * 32) as f64 / c.total as f64,
        idx_bytes,
        100.0 * idx_bytes as f64 / c.total as f64,
    );
    println!("      ligero openings   {} B", c.ligero);
    println!("      wide-exp deltas   {} B", c.wide_exp);
    println!("      softmax requant   {} B", c.requant);
    // WHERE THE REQUANT BYTES ARE. The bucket used to be three cost laws under
    // one number (`q`, the `rem_sign` bitmap, `rem_mag`); the recombination
    // reveal made it ONE sign-folded vector, so what is left to report is the
    // magnitude distribution — the thing that decides bit-packing vs LEB128, and
    // the one place the reveal reduction can lose on the wire
    // (`REQUANT_REVEAL_REDUCTION.md` §2.5).
    let rq = proof_wire::requant_split(&out.proof);
    let hist = |h: &[usize; 10]| {
        h.iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(i, n)| format!("{}B:{n}", i + 1))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!(
        "        z          {} B ({:.3} B/elem) over {} instances x {} elems",
        rq.z_bytes,
        rq.z_bytes as f64 / rq.elems.max(1) as f64,
        rq.instances,
        rq.elems / rq.instances.max(1),
    );
    println!("        z varints    {}", hist(&rq.z_hist));
    let (now, leb) = (rq.z_bytes, rq.z_varint_bytes);
    println!(
        "        z: {now} B now vs {leb} B as pure LEB128 ({:.3}x from the bit-packing, \
         {:.2}% of the proof)",
        leb as f64 / now.max(1) as f64,
        100.0 * (leb as f64 - now as f64) / c.total as f64,
    );
    println!("        max folded |z| {}", rq.max_z_mag);
    println!("      sumcheck rounds   {} B", c.sumcheck);
    println!("      claims + framing  {} B", c.claims);
    println!("      lookup perms      {} B", c.lookup_perm);
    // The reveal layer is PACKED — sign bitmaps and minimal varints rather than a
    // `u64` slot per small integer. These maxima are the evidence that the varints
    // are actually short: if a shape ever produced genuinely wide values here the
    // packing would stop paying, and this line is where that would show up.
    //
    // AND IT DOES, for one of the four — but NOT the one this line used to name.
    //
    // It read "`max requant` ~9.22e18 ~= 2^63 at EVERY shape swept, so the requant
    // reveals already saturate the varint". That number was never the requant's:
    // `cen_bs_packed` accumulated into ONE field for two different callers, and
    // the other caller is the wide-exp `s_max`. Measured at real 1B widths, the
    // requant's own maximum is 249 600 — a THREE-byte varint — and `s_max` is the
    // 8.07e18. `SHAPE_SWEEP.md` §6 and `WIDE_EXP_COSTING.md` §0.6's carry-forward
    // both repeat the mis-attribution; `REQUANT_REVEAL.md` §2 has the correction.
    //
    // The `s_max` saturation is real and structural: `s_max` is an exact DYADIC
    // `m·2^-frac`, whose canonical limb is pseudo-random over the field, so the
    // sign fold cannot shorten it. A requant quotient is an exact integer at
    // frac 0, which is why it packs. The cast bucket (max 5.9e6 at L=1, 6.9e10 at
    // L=256 — growing with depth, hence 5.83 -> 7.08 B/element) and the wide-exp
    // deltas (capped below 2^62 by the verifier) both pack.
    println!(
        "    REVEAL LAYER (packed) {} B = {:.2}% of proof | max mag: cast {} requant {} delta {} \
         wide-exp s_max {}",
        c.reveal_layer(),
        100.0 * c.reveal_layer() as f64 / c.total as f64,
        c.max_cast_mag,
        c.max_requant_mag,
        c.max_wide_exp_delta,
        c.max_wide_exp_smax,
    );
    println!("    PER PART: head {head_bytes} B | one layer {layer_bytes} B | x0 open {x0_bytes} B");
    println!(
        "    MASKED PORT: {} B over {} units | head {} B | layers {} B (a bucket of its own; in the parts above)",
        c.masked_port,
        c.masked_units,
        c.masked_head,
        c.masked_port - c.masked_head
    );
    println!(
        "    statement: fixed {stmt_fixed} B + {} x {stmt_per_layer} B/layer",
        dims.n_layers
    );
    println!(
        "  DECLARED `proof.reveal_bytes()` = {declared_reveal} B ({:.2} MiB) \
         -- the published accumulator. MEASURED proof is {:.3}x that.",
        declared_reveal as f64 / 1048576.0,
        c.total as f64 / declared_reveal.max(1) as f64
    );
    // SIGNED, because the residue genuinely goes both ways and the comment at
    // `layer_bytes` above says so: the per-part identity is `+58 B` at the toy
    // default and `-13,347 B` at the mid shape, "with opposite signs and
    // different causes". Computed in `usize` this line PANICS in debug at every
    // shape where the parts overshoot the total — which is what `L=4` at the mid
    // shape does — so the arithmetic moves to `i64` and the residue is printed
    // rather than clamped. `saturating_sub` was the other option and it is the
    // wrong one: it would silently zero a real 13 KB discrepancy that the
    // extrapolation's own doc comment exists to record.
    let parts = (head_bytes + dims.n_layers * layer_bytes + x0_bytes) as i64;
    let residue = c.total as i64 - parts;
    let l16 = (head_bytes + 16 * layer_bytes + x0_bytes) as i64 + residue;
    println!(
        "    => L=16 at THIS shape would be {l16} B ({:.2} MiB) of proof \
         [per-part residue {residue:+} B]",
        l16 as f64 / 1048576.0
    );
    // CONSERVATION. This used to print an `other` bucket holding ~48% of the
    // proof; the census now walks every `ProofWire::put`, so the residual is
    // zero and a non-zero one is a bug in the walk, not a category of bytes.
    assert_eq!(c.unbucketed(), 0, "the census lost {} B of {} B", c.unbucketed(), c.total);
    // **THE PER-OP PROFILE, WHEN ASKED FOR IT.** `ZKML_PROFILE=1` was COLLECTING
    // in this binary and printing nowhere, so the one question a generation run
    // needs answered — which phases of a forward are row-INDEPENDENT, and
    // therefore what a K/V cache can and cannot buy — was unanswerable from the
    // shipped prover. Printing is C-class and changes nothing.
    if zkml_reduction::runtime::flag("ZKML_PROFILE") {
        zkml_proto::profile::print_report("zkml_prove_to_file", t0.elapsed());
        // **AND THE CENSUS, ON THE PATH THAT IS 94 % OF THE WALL.**
        // `gpu_dispatch::print_report` had exactly ONE caller in this binary —
        // the `GEN_ONLY` early return at `:456` — so a real prove run printed
        // the seconds and never said whether any of them were on the device.
        // That gap is not academic: it made the 2026-09-24 `ZKML_FTREE_GPU=4`
        // A/B unreadable, because `arg.ftree.fused` is a CENSUS key with no
        // `profile::timed` anywhere, and the host and device arms sit inside
        // one `arg.ftree.gkr` timer with identical call counts
        // (`logup_ftree.rs:1477` wraps `prove_side_spec`, which picks the
        // backend INSIDE the timer). Without this line the seq-4096 run that
        // owes a price for that kernel is pre-committed to being unreadable
        // too. Same family as `ZKML_LAZY_MIRROR`, declared and printed and read
        // by nothing: declaring an arm is not running it, and only the census
        // knows the difference.
        //
        // Printing is C-class. It appends after the leaf table and before
        // `PROOF_SIZE_CSV`; every reader of this stream
        // (`scripts/chat_prove.sh`) greps ANCHORED patterns — `^RESPONSE=`,
        // `^  prove wall`, `PROOF_SIZE_CSV,` — and no census row can match one.
        zkml_proto::gpu_dispatch::print_report("zkml_prove_to_file");
    }
    // **AND THE MEMORY, ON THE PATH THAT IS THE WHOLE POINT.** Outside the
    // `ZKML_PROFILE` gate because `ZKML_RSS_MS` is its own gate and the two
    // questions are separate: M1 is blocked on memory, not on seconds, and
    // requiring a second flag to read the first one is how `ZKML_LAZY_MIRROR`
    // got to be printed-and-unread. Silent unless `ZKML_RSS_MS` is set.
    print_memory_report();
    // One machine-readable line per run, so a size sweep is a `grep`.
    println!(
        "PROOF_SIZE_CSV,{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        dims.n_layers, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars, dims.n_dim_vars,
        dims.n_q_heads, dims.n_kv_heads, dims.n_vocab_vars, n, stmt_bytes, c.total, c.cast_reveal,
        c.cast_elems, c.ligero, head_bytes, layer_bytes, x0_bytes, declared_reveal, stmt_fixed,
        stmt_per_layer
    );
    // The draw counts for the privacy gate, only with a 1:1 flag or the gate
    // on.
    zkml_proto::gpu1to1::trace::print_exit();
    lat("end of main");
}

/// Test builds only. `ZKML_1TO1_TEST_REFUSE=release`: one real slab
/// refusal before proving, so the run must end at the verdict (exit 1, no
/// proof file). `=v1_no_slab`: the v1 check before the first commitment.
#[cfg(feature = "gk_test")]
fn test_refusal_knob() {
    let res = zkml_proto::gpu1to1::residency::force_refusal_for_tests;
    let r = match std::env::var("ZKML_1TO1_TEST_REFUSE").as_deref() {
        Ok("release") => res(),
        Ok("v1_no_slab") => zkml_proto::gpu1to1::residency::v1_before_first_commit(),
        Ok(other) => Err(format!("[1TO1-SLAB-TEST] unknown ZKML_1TO1_TEST_REFUSE={other}")),
        Err(_) => return,
    };
    if let Err(why) = r {
        eprintln!("{why}");
        zkml_proto::seed_exit::exit_wiped(2);
    }
}
