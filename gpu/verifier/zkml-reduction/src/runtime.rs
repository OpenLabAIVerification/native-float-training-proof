//! Process **entry-point** runtime setup: size the global rayon pool from the
//! CONTAINER's CPU quota rather than the HOST's core count.
//!
//! Why this exists. On rented GPU boxes the machine we are billed for is a
//! cgroup slice of a much larger host, and every "how many CPUs do I have?"
//! API lies about it: `nproc`, `/proc/cpuinfo` and
//! `std::thread::available_parallelism` all report the HOST's core count
//! (128 on our boxes), while the container's quota was measured at 15.3 and
//! 27.2 vCPU on the two boxes we have used. Rayon sizes its default global
//! pool from that host number, so the prover runs ~8.4x oversubscribed: the
//! kernel round-robins 128 runnable workers through 15 cores' worth of
//! quota, and every rayon barrier pays a full scheduling quantum of spin
//! before the last worker is scheduled at all.
//!
//! This is not a modelling nicety, it is free wall-clock: on the 2026-07-29
//! box session, pinning `RAYON_NUM_THREADS` to the quota moved a prove from
//! 9.67 s to 8.41 s (~13%) with no other change — see `bench_logs/m0v2_box/`.
//! It also distorts the *profile*, not just the total: spin time is billed to
//! whichever bucket happens to hold the barrier, which is what inflated
//! `train.attn` relative to `train.mlp` and produced the apparent
//! attention/MLP thread inversion.
//!
//! ## Entry points only
//!
//! Nothing here may be called from library code. `build_global` is a
//! process-wide, once-only decision, and an application embedding this crate
//! owns its own pool: a library that silently resizes the caller's global
//! thread pool is a bug, not a feature. The call site is `fn main` of a
//! bench/example/binary and nowhere else. (Library code that merely needs
//! *a* pool with big worker stacks keeps calling
//! [`crate::backend::ensure_parallel_pool`], which is best-effort and never
//! overrides an existing pool.)
//!
//! ## The user always wins
//!
//! An explicit `RAYON_NUM_THREADS` is honoured verbatim and reported as such.
//! We never fight an operator who has pinned a thread count on purpose — the
//! single-core calibration harnesses depend on exactly that.

use std::fs;
use std::path::Path;

/// Where the chosen thread count came from. Kept as an enum (rather than a
/// bare `usize`) so the printed notice can say *why*, which is the whole point
/// of printing it: a benchmark log that does not record its own thread count
/// is not reproducible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBudget {
    /// Explicit `RAYON_NUM_THREADS`. Never second-guessed.
    EnvOverride(usize),
    /// A cgroup CPU quota (v2 `cpu.max`, or v1 `cpu.cfs_quota_us` /
    /// `cpu.cfs_period_us`), rounded UP to whole threads.
    CgroupQuota(usize),
    /// No quota in force (bare metal, or `cpu.max` == "max"): the host's
    /// parallelism, which in that case is the honest answer.
    HostParallelism(usize),
}

impl CpuBudget {
    /// The thread count to build the pool with.
    pub fn threads(self) -> usize {
        match self {
            CpuBudget::EnvOverride(n) | CpuBudget::CgroupQuota(n) | CpuBudget::HostParallelism(n) => n,
        }
    }

    /// Short provenance tag for the one-line notice.
    pub fn source(self) -> &'static str {
        match self {
            CpuBudget::EnvOverride(_) => "RAYON_NUM_THREADS",
            CpuBudget::CgroupQuota(_) => "cgroup quota",
            CpuBudget::HostParallelism(_) => "host parallelism, no cgroup quota",
        }
    }
}

/// Whole threads needed to absorb `quota` microseconds of CPU time per
/// `period` microseconds of wall time, i.e. `ceil(quota / period)`.
///
/// Rounding UP is deliberate. A 15.3-vCPU quota with 15 workers leaves 0.3
/// vCPU of paid-for throughput on the floor and, worse, stalls whenever one
/// worker blocks; 16 workers overshoot by 4%, which costs at most one
/// preemption per period. Under-threading is the more expensive mistake.
/// Never returns 0 — a sub-1.0-vCPU quota still gets one worker.
fn threads_for(quota_us: u128, period_us: u128) -> Option<usize> {
    if period_us == 0 || quota_us == 0 {
        return None;
    }
    let n = quota_us.div_ceil(period_us);
    Some(usize::try_from(n).unwrap_or(usize::MAX).max(1))
}

/// Parse cgroup **v2** `/sys/fs/cgroup/cpu.max`.
///
/// Format is two whitespace-separated fields, `"<quota_us> <period_us>"`, with
/// the literal `"max"` in the quota field meaning *unlimited*. Returns
/// `Some(threads)` only when a finite quota is in force; `None` for `"max"`,
/// for a missing/short line, or for anything unparseable (all of which mean
/// "no quota information here", never "zero CPUs").
pub fn parse_cpu_max(s: &str) -> Option<usize> {
    let mut it = s.split_whitespace();
    let quota = it.next()?;
    let period = it.next()?;
    if quota == "max" {
        return None; // unlimited: this container sees the whole host
    }
    threads_for(quota.parse::<u128>().ok()?, period.parse::<u128>().ok()?)
}

/// Parse cgroup **v1** `cpu.cfs_quota_us` + `cpu.cfs_period_us`.
///
/// v1 signals "unlimited" with a quota of `-1` rather than a keyword, so the
/// quota is parsed as SIGNED and any non-positive value means no quota.
/// Both layouts are live on our boxes, which is why both parsers exist.
pub fn parse_cfs_quota(quota: &str, period: &str) -> Option<usize> {
    let q = quota.trim().parse::<i64>().ok()?;
    let p = period.trim().parse::<i64>().ok()?;
    if q <= 0 || p <= 0 {
        return None; // -1 == unlimited
    }
    threads_for(q as u128, p as u128)
}

/// The host's core count, as the OS reports it. On a container this is the
/// number we are trying NOT to use, kept only as the last-resort fallback.
///
/// **Not a bound on a cgroup quota.** On Linux `available_parallelism` applies
/// the container's own CPU quota and rounds it DOWN (see
/// [`host_cpu_count`] and the comment in [`decide_budget`]).
fn host_parallelism() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Parse a Linux CPU-list, the format of `/sys/devices/system/cpu/online`:
/// comma-separated singletons and inclusive ranges, e.g. `"0-27,32-35"` = 32
/// CPUs. Returns the COUNT, or `None` if the string is empty/unparseable.
///
/// Exists because [`host_cpu_count`] needs the size of the *machine* and every
/// other API in reach reports the size of the *quota*.
pub fn parse_cpu_list(s: &str) -> Option<usize> {
    let mut total = 0usize;
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            None => {
                part.parse::<usize>().ok()?;
                total += 1;
            }
            Some((lo, hi)) => {
                let lo = lo.trim().parse::<usize>().ok()?;
                let hi = hi.trim().parse::<usize>().ok()?;
                if hi < lo {
                    return None;
                }
                total += hi - lo + 1;
            }
        }
    }
    if total == 0 { None } else { Some(total) }
}

/// The number of CPUs the kernel has ONLINE, independent of any cgroup CPU
/// *time* quota — the real "how big is this machine" bound.
///
/// `std::thread::available_parallelism()` is NOT that number on a container: it
/// applies the same `cpu.max` quota we just read and rounds it DOWN. Using it to
/// clamp a rounded-UP quota is a guaranteed re-floor (`min(28, 27) == 27`),
/// which is exactly the defect this function exists to remove. `/sys/devices/
/// system/cpu/online` is quota-blind. Never returns less than
/// `available_parallelism`, so a cpuset-restricted or unreadable-/sys host
/// degrades to the old behaviour rather than to a smaller number.
fn host_cpu_count() -> usize {
    let par = host_parallelism();
    fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .and_then(|s| parse_cpu_list(&s))
        .unwrap_or(par)
        .max(par)
}

/// Read the cgroup CPU quota under an arbitrary cgroup root, trying v2 then v1.
/// Returns `None` when no quota is in force or none can be read.
///
/// Parameterised on `root` purely so the FILE-LAYOUT logic is testable without
/// a container: which file wins, and what a hybrid v1/v2 mount does. A
/// string parser with an untestable caller is half a test — and both layouts
/// are live on our boxes (the 2026-07-29 box had ONLY the v1 files, which is
/// why a v2-only preflight reported "EFFECTIVE vCPU = UNKNOWN").
fn read_cgroup_quota_at(root: &Path) -> Option<usize> {
    // cgroup v2 (the unified hierarchy) — what modern runtimes mount.
    if let Ok(s) = fs::read_to_string(root.join("cpu.max")) {
        if let Some(n) = parse_cpu_max(&s) {
            return Some(n);
        }
        // A readable "max" means "definitely no quota"; don't then go
        // reading a stale v1 file that a hybrid mount may have left behind.
        if s.split_whitespace().next() == Some("max") {
            return None;
        }
    }
    // cgroup v1 — the controller may be mounted alone or with cpuacct.
    for dir in ["cpu", "cpu,cpuacct"] {
        let d = root.join(dir);
        let q = fs::read_to_string(d.join("cpu.cfs_quota_us"));
        let p = fs::read_to_string(d.join("cpu.cfs_period_us"));
        if let (Ok(q), Ok(p)) = (q, p) {
            if let Some(n) = parse_cfs_quota(&q, &p) {
                return Some(n);
            }
        }
    }
    None
}

// REMOVED (dead-code tranche 1, bucket A): `read_cgroup_quota()`, the zero-arg
// convenience wrapper `read_cgroup_quota_at(Path::new("/sys/fs/cgroup"))`.
//
// It lost its last caller in the 2026-08-03 round-up fix, which parameterised
// the whole chain on an explicit cgroup root precisely so the COMPOSITION could
// be tested without a container (see `effective_cpu_quota_at`). Production now
// reaches the real mount through `effective_cpu_quota_at(Path::new(
// "/sys/fs/cgroup"))`, and the tests reach a fixture root. rustc: "function
// `read_cgroup_quota` is never used".

/// The whole policy, as a PURE function of its three inputs, so the shipped
/// decision is testable without a container.
///
/// It is not enough to unit-test `parse_cpu_max` in isolation: the
/// documented round-up lived there, and then the caller silently undid it. From
/// 2026-07-21 to 2026-08-03 every box run logged `rayon pool = 27` for a
/// 27.20-vCPU quota and `20` for a 20.40-vCPU one — the FLOOR — while
/// `parse_cpu_max("2720000 100000") == Some(28)` and its unit test was green.
/// The test and the program disagreed and the test passed for the wrong reason.
///
/// Precedence: explicit `RAYON_NUM_THREADS` > cgroup quota > host parallelism.
///
/// `host_cpus` must be the machine's ONLINE CPU COUNT ([`host_cpu_count`]), NOT
/// `available_parallelism()`. Clamping the rounded-UP quota against a number
/// that is itself the same quota rounded DOWN is `min(ceil, floor) == floor`:
/// the round-up documented on [`threads_for`] can then never happen on any
/// machine where it would matter. The clamp itself is still wanted — a quota
/// larger than the machine is a quota we cannot spend — it just has to be
/// against the machine.
pub fn decide_budget(env_override: Option<usize>, quota: Option<usize>, host_cpus: usize) -> CpuBudget {
    if let Some(n) = env_override {
        if n > 0 {
            return CpuBudget::EnvOverride(n);
        }
    }
    match quota {
        Some(n) => CpuBudget::CgroupQuota(n.min(host_cpus.max(1))),
        None => CpuBudget::HostParallelism(host_cpus.max(1)),
    }
}

/// [`effective_cpu_quota`] against an arbitrary cgroup root. Parameterised for
/// the same reason [`read_cgroup_quota_at`] is: the *composition* is where the
/// round-up defect lived, so the composition has to be testable, not just the
/// parser and the policy either side of it.
fn effective_cpu_quota_at(root: &Path) -> CpuBudget {
    // The operator's explicit choice outranks everything, including us.
    // Set-but-unparseable falls through rather than crashing; rayon would
    // ignore it too.
    let env_override =
        std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0);
    match read_cgroup_quota_at(root) {
        // A quota we DID read is bounded by the MACHINE, never by
        // `available_parallelism` (which is that same quota, floored).
        Some(n) => decide_budget(env_override, Some(n), host_cpu_count()),
        // With no quota, `available_parallelism` IS the honest answer for how
        // much we can run (it also honours cpuset/affinity).
        None => decide_budget(env_override, None, host_parallelism()),
    }
}

/// The CPU budget this process should actually plan for, with provenance.
/// Thin I/O wrapper over [`decide_budget`], which holds the policy.
pub fn effective_cpu_quota() -> CpuBudget {
    effective_cpu_quota_at(Path::new("/sys/fs/cgroup"))
}

/// The `ZKML_*` variables where a WRONG SETTING CHANGES WHAT IS PROVEN
/// ("S-class"), as opposed to what it costs (C), what it prints (D), or how the
/// harness is plumbed (H).
///
/// From the red-team sweep's 61-variable census (2026-08-03,
/// `REDTEAM_SWEEP_EDGES.md` §2). The sweep's structural finding: **no bench
/// dumps its `ZKML_*` environment.** The m0v6 logs record the model shape only
/// because the banner happens to print the *derived* dims, so every S-class
/// knob NOT reflected in a derived value was unrecorded — `ZKML_ATTN_BATCH`,
/// `ZKML_LOGUP_CAST`, `ZKML_REQUANT_ITERS`/`_ONLY`, `ZKML_OZAKI*`,
/// `ZKML_INFERENCE_FOLD_HEAD`, `ZKML_BATCH*`, and `ZKML_OPERAND_GROUPS` (only
/// partially, via the block shape). A result sheet that cannot say what was
/// proven is not a result sheet.
///
/// Printed EVEN WHEN UNSET, because an unset S-class var is equally
/// load-bearing: it means the code's default decided what got proven.
const S_CLASS_VARS: &[&str] = &[
    // GPU-resident layer prover interfaces (GR-1): declared, unwired, default off.
    "ZKML_GPURES",
    "ZKML_GPURES_COMPARE",
    // Model shape. Two accepted spellings each for d_model / d_ff / head, read
    // by DIFFERENT benches — a shape set for one is silently ignored by the
    // other, which then falls back to its own default. Both spellings are
    // recorded so that mismatch is visible in the log.
    "ZKML_LAYERS",
    "ZKML_SEQ_VARS",
    "ZKML_D_MODEL_VARS",
    "ZKML_DM_VARS",
    "ZKML_D_FF_VARS",
    "ZKML_FF_VARS",
    "ZKML_HEAD_VARS",
    "ZKML_D_HEAD_VARS",
    "ZKML_Q_HEADS",
    "ZKML_KV_HEADS",
    "ZKML_VOCAB_VARS",
    // WHICH logits row the proof reveals. Not a shape and not a cost: a proof
    // at a different `out_pos` claims a different token at a different
    // position, so two runs differing only here are not the same measurement.
    "ZKML_OUT_POS",
    // WHERE THE RESPONSE STARTS, and therefore HOW MANY logits rows the proof
    // reveals and argmaxes: `R = seq_len - prompt_len + 1`. Same grounds as
    // `ZKML_OUT_POS` and then some — it moves both the STATEMENT (a different
    // set of claimed positions, a different response) and the SIZE (the reveal
    // is linear in R). Two runs differing only here are not the same
    // measurement and are not the same claim.
    "ZKML_PROMPT_LEN",
    // **WHERE THE RESPONSE MAY STOP** — the PUBLIC end-of-sequence set, comma
    // separated ids, and a field of the statement (`wire::VERSION` 29). Unset =
    // empty = the span must fill the window, which is every pre-2026-09-22 run.
    // Set, the claimed span ends at the first claimed position whose argmax is
    // in the set and the verifier REFUSES a short span that ends anywhere else.
    // `S` for the same reason as `ZKML_PROMPT_LEN` and one more: it moves the
    // statement's own accept rule, so two runs differing only here are not the
    // same claim even when they produce the same tokens.
    "ZKML_EOS_IDS",
    // **WHETHER THE PROVER GENERATED THE RESPONSE IT PROVES.** Unset, the prover
    // proves the sequence it was handed and a `ZKML_PROMPT_LEN` below the
    // sequence length is refused by name. Set, the tail of the window is this
    // run's own greedy continuation of the prompt, generated with the shipped
    // forward before the single prefill-shaped proof is taken. `S` because the
    // token ids of a generate-mode run are the RUN'S OUTPUT rather than the
    // fixture's: two runs differing only here do not prove the same sequence.
    "ZKML_GENERATE",
    // **WHETHER THE RUN PROVES ANYTHING AT ALL.** Set, `zkml_prove_to_file` runs
    // ONE faithful forward over the window it is handed, prints which of the
    // drafted tokens its own argmaxes accept, and RETURNS — no commitment, no
    // proof, no `.zkp`. It is the acceptor half of speculative drafting
    // (`docs/findings/speculative-drafting-built.md`): an untrusted drafter
    // proposes a whole response, this checks it for the price of a forward, and
    // the final prove is taken once over the accepted window. `S` and by a wide
    // margin — a run with it set proves NOTHING, so none of its numbers belong
    // in the same table as a proving run's.
    "ZKML_ACCEPT_ONLY",
    // **THE DRAFTED RESPONSE THE ACCEPTOR IS ASKED ABOUT.** Comma-separated ids,
    // read only under `ZKML_ACCEPT_ONLY`, and it must carry exactly
    // `seq - prompt_len` of them: the acceptor is exact about the FINAL
    // prefill-shaped window and a short draft would be padded to a different
    // tensor. Its own variable rather than the tail of `ZKML_TOKEN_IDS` because
    // that one is a real-checkpoint knob the synthetic fixture ignores. `S` for
    // the same reason `ZKML_TOKEN_IDS` is: a different draft is a different
    // window, a different `x0` and a different answer.
    "ZKML_DRAFT_IDS",
    // **WHETHER THE PROVER'S OWN FORWARD IS THE LAST GENERATION STEP** — run is
    // witness, `docs/findings/run-is-witness-built.md` §2. DEFAULT ON; `=0`
    // restores the pre-2026-09-22 two-program shape (generation in its own
    // pipeline, all `R` steps, then the prover runs the forward an `R+1`-th
    // time). `S` and not `C` although the `.zkp` is byte-identical and gated so:
    // the two arms run a DIFFERENT NUMBER OF FORWARDS, so `generate wall` and
    // `forward` are not comparable across it, and the fail-closed refusal happens
    // at a different POINT (before the prove, rather than after).
    "ZKML_RIW",
    // **WHICH TOKENS THE PROMPT IS.** Comma-separated ids, read by
    // `ToyModel::from_zkll` on both the prover and the auditor's producer;
    // unset, the prompt is the one the `.zkll` export baked in. `S` because a
    // different prompt is a different `x0`, a different `x0_root` and — under
    // `ZKML_GENERATE` — a different response: not a price, a statement.
    "ZKML_TOKEN_IDS",
    // Numerics that change the statement (r_frac=0 makes RMSNorm the identity).
    "ZKML_R_FRAC",
    "ZKML_X0_FRAC",
    // The grid `stark_train_model_bench` restates its residual stream on. It
    // defaults to `RmsNormParams::max_in_frac`; moving it moves the model.
    "ZKML_RS_GRID",
    "ZKML_SILU_BF16",
    // Which weights.
    "ZKML_LLAMA_ZKLL",
    // **WHICH MODULE OF THE STACK THIS RUN IS** — `open` (the default),
    // `private-weights` or `private-prompt`. It supplies DEFAULTS for the nine
    // flags below it in this list (`ZKML_HIDE`, the six committed-arm knobs and
    // the two `*_FTREE`), and an explicitly set one of those still wins. `S`
    // because a wrong profile changes WHAT IS PROVEN in the most direct sense
    // available: it decides which reveal families are committed and which
    // commitments hide, i.e. it moves every flag in the bundle at once.
    //
    // NOT `ZKML_PROFILE`, which is the C-class leaf-profiler switch below and
    // has been since long before this: two meanings on one name is FLAGS.md
    // incident 1 with the polarity replaced by a namespace.
    // (`zkml_reduction::privacy_profile::active`, bundle table in
    // `zkml_verifier::profile::Profile::defaults`.)
    "ZKML_PRIVACY_PROFILE",
    // **WHICH STATEMENT** (spec v1.3 S-V): unset or `2` is the v1.2.5 statement;
    // `3` moves RoPE, adds the `SB13` absorb and the expectation's block. The
    // pin file and the RoPE grid only act at `3`.
    "ZKML_STMT_VERSION",
    "ZKML_STMT_MANIFEST",
    "ZKML_STMT_ROPE_GRID",
    // The layer design (new-design arguments at the port's plug points); the
    // verifier takes it from the expectation, never from the proof or env.
    "ZKML_STMT_DESIGN",
    "ZKML_AUDIT_DESIGN",
    // Layers per deferred opening group (statement version 4, SB14 row 13).
    "ZKML_STMT_NG",
    // stmt_dev only: zero the masked sumcheck atoms (all sites, or the named sites).
    "ZKML_MSC_ATOMS_FORCE0",
    "ZKML_MSC_ATOMS_ZERO_SITES",
    // stmt_dev only: the host form of the mask words (the Dev-vs-Host proof byte reference).
    "ZKML_MSC_EFFS_HOST",
    // WHICH COMMITMENT CLASSES hide (issue #28, channel C) — a comma list of
    // `weights` / `x0` / `activations`. S and not C: it changes the shape of
    // every commitment in the named class and every opening of one. The first
    // two are `HidingPolicy` bits the auditor derives from the statement; the
    // third is the committed wide-exp's FUSED element-arity commitment, read
    // from this same string on BOTH sides as an arm flag
    // (`committed_wide_exp::wexp_activations_hide_on`) and REFUSED by name
    // without `ZKML_WEXP_FUSED=1`. `activations` is in no bundle (the fusion it
    // needs is in every private one since 2026-09-23). It replaced `ZKML_PCS_HIDE`,
    // which BOTH sides read; the pad now travels as `SoundInferenceStatement::
    // hiding` and an auditor derives it from the proof, so this is the PROVER's
    // knob alone and a hiding proof is no longer refused by a default auditor.
    // Empty or `0` is none, and an unknown class name panics.
    "ZKML_HIDE",
    // WHERE THE HIDING PAD'S ENTROPY COMES FROM — a path to a seed file, or
    // nothing. S for a privacy reason rather than an arithmetic one: no byte of
    // the statement, the transcript or the `.zkp` moves with it, but with it set
    // the pad is DERIVABLE, so one commitment is REUSED across proofs and the
    // `k <= K_MAX_OPENINGS` budget becomes a LIFETIME one, counted on disk
    // (`zkml_proto::hide_seed`). That is what a registration publishes and what
    // `ModelExpectation`'s `Registered` pin mode recognises; unset when a
    // registration was intended, every root is fresh and the auditor refuses
    // `hiding.weights`.
    "ZKML_HIDE_SEEDS",
    // A MASK CLASS SWITCHED OFF in a private (mode 7) proof (`src/skel/mask_audit.rs`): it removes
    // derivations, rounds or openings masks from the proof, so a wrong setting changes what is
    // proven. S, not `.`. Refused by name unless DEV_ROW=1 and the proof is private; the run is
    // the mask-audit control and never a row of record.
    "ZKML_MASK_CLASS_OFF",
    // WHERE THE LIFETIME OPENING LEDGER LIVES — an ABSOLUTE directory, or
    // nothing. S for the same privacy reason: it is the shared state that makes
    // `k <= K_MAX_OPENINGS` a budget across PROCESSES, and past `K` openings of
    // one hiding commitment the queried-column accumulation resumes, which is
    // the model-extraction channel the pad exists to close. Unset is a REFUSAL
    // to open a registered commitment and not a default, because charging
    // nowhere is not a weaker budget but the absence of one. It used to be
    // derived — `parent(ZKML_HIDE_SEEDS)/.zkml-opens` — while the pad is keyed
    // by the seed's CONTENT, so two copies of one seed produced identical roots
    // and kept two independent counters.
    "ZKML_HIDE_LEDGER",
    // Which argument runs, and in what shape.
    "ZKML_OPERAND_GROUPS",
    "ZKML_ATTN_BATCH",
    "ZKML_LOGUP_CAST",
    // WHETHER THE LOGITS ROWS ARE COMMITTED
    // (`zkml_reduction::committed_logit_row`). S and not C: the `R` plaintext
    // rows leave the wire, a commitment + a range lookup + one opening replace
    // them, the transcript absorbs a root where a tensor was, and what an
    // accepting verifier establishes moves — the index tie stops being a
    // plaintext comparison and becomes a committed lookup.
    "ZKML_COMMITTED_LOGIT_ROW",
    // WHETHER THE ROW SCALES ARE COMMITTED (`zkml_reduction::committed_rowscale`).
    // S and not C: the `(2L+1)·S` plaintext vectors leave the wire and a
    // commitment + one opening replace them, so the proof SHAPE, the transcript
    // (root-for-vector at `2L+1` absorbs) and the wire bytes all move — and so
    // does what an accepting verifier establishes, since the positivity /
    // dyadicity screen does not survive commitment.
    "ZKML_COMMITTED_ROWSCALE",
    "ZKML_REQUANT_ITERS",
    // REMOVED 2026-08-27, because a census of knobs that do not exist is not a
    // census — `env_var_names_in_docs_are_read_by_something` found that NOTHING
    // in the tree reads either of them:
    //
    // * `ZKML_GKR_MLP` — deleted with the whole of `src/gkr.rs` (2026-08-12,
    //   VERIFIER_BOUNDARY.md row 9), which had no reachable caller left.
    // * `ZKML_REQUANT_ONLY` — never S-class at all. It was a BENCH-only A/B in
    //   the `sr-bench` harness selecting `legacy_prove_matrix` over the new
    //   path, deleted with that legacy prover in `ac9f989` ("REVEAL THE
    //   RECOMBINATION, NOT THE PAIR"). There is no arm to restore: the old
    //   encoding is the one whose `k·p` alias that commit made UNREPRESENTABLE.
    //
    // A knob that chose between two prover implementations, only one of which
    // still exists, cannot change what is proven and does not belong on a result
    // sheet. Printing it as S-class claimed a setting had been recorded when no
    // setting could have had an effect.
    // THE REQUANT DOMAIN. It moves the rounding from after the `Wo` projection to
    // before it, which is NOT an equivalence: it changes the model arithmetic.
    "ZKML_REQUANT_HEAD_DOMAIN",
    "ZKML_OZAKI",
    "ZKML_OZAKI_GRAD",
    "ZKML_OZAKI_GPU",
    "ZKML_INFERENCE_FOLD_HEAD",
    "ZKML_BATCH",
    "ZKML_BATCH_REVEAL",
    // The one that must never be honoured on a sound path: it stubs every
    // O(2^n) mirror with ZEROS.
    "ZKML_TIMING_ONLY",
    // PROTOCOL VERSION selectors. Both are read by prover and verifier, absorbed
    // into no transcript, and change the proof SHAPE; a run at version 0 and a
    // run at version 1 are proving different protocols, and the artefact does
    // not say which. (`cast::committed_cast_version`,
    // `rowscale_certify::rowscale_cert_version`.)
    "ZKML_COMMITTED_CAST",
    "ZKML_ROWSCALE_CERT",
    // The softmax exp: the 2-position COMMITTED wide-exp instead of the plaintext
    // residual reveal. Same contract as the two above — read by prover and
    // verifier, in no transcript, and it changes the proof SHAPE. It also changes
    // where the `S²` activation channel goes, so a run with it on and a run with
    // it off differ in proof size, peak RSS and what a Ligero column reveals, not
    // only in seconds. (`committed_wide_exp::committed_wide_exp_on`.)
    "ZKML_COMMITTED_WIDE_EXP",
    // The softmax division-requant: the committed argument over `z`, `q` and the
    // remainder instead of the plaintext recombination reveal. Same contract as
    // the three above. It is the LARGEST of the three reveal families by cost
    // (`DISCHARGE_FLOOR.md` §9.1: requant 554 s against cast 172 and wide-exp
    // 78), and it also changes what is PROVEN in a direction the reveal arm
    // cannot express at all — the remainder range `2|r| ≤ D` and the `k·p`
    // uniqueness cap become verifier checks instead of, respectively, an
    // unrepresentable obligation and a prover-side completeness assert.
    // (`committed_requant::committed_requant_on`.)
    "ZKML_COMMITTED_REQUANT",
    // WHICH lookup argument discharges the committed requant's merged range
    // check: off, the committed-helper LogUp (`h = 1/(α − w)` materialised,
    // committed and opened four times, multiplicity vector REVEALED); on, the
    // LogUp-GKR fraction tree (no inverse, no helper, multiplicities COMMITTED).
    // Same contract as the family flags above — read by prover and verifier, in
    // no transcript, and it changes the proof SHAPE
    // (`CommittedRequantProof::lookup` is a different variant), so
    // `verify_committed_requant` REFUSES a proof whose arm it did not ask for.
    // No effect at all unless `ZKML_COMMITTED_REQUANT=1`: the reveal arm has no
    // lookup to discharge. MEASURED at `DISCHARGE_FLOOR.md` §8.11.4 — 3.4-4.2x
    // on the lookup sub-term, 1.56-1.71x on the family.
    // (`committed_requant::requant_ftree_on`.)
    "ZKML_REQUANT_FTREE",
    // The same question for the committed CAST's ONE merged lookup: off, the
    // committed-helper LogUp; on, the LogUp-GKR fraction tree. Same contract —
    // read by prover and verifier, in no transcript, and it changes the proof
    // SHAPE (`LeanCastProof::lookup` is a different variant), so
    // `verify_lean_cast` REFUSES a proof whose arm it did not ask for. No effect
    // unless the committed cast is selected at all (`cast::committed_cast_version`):
    // the reveal arm has no lookup. The tree arm has NO wire codec —
    // `LeanCastProof::put` panics on it — which is exactly why `wire::VERSION`
    // does not move for this flag. MEASURED at `DISCHARGE_FLOOR.md` §8.11.5.
    // (`committed_cast_lean::cast_ftree_on`.)
    "ZKML_CAST_FTREE",
    // The same question for the committed WIDE-EXP's ONE merged lookup: off, the
    // committed-helper LogUp; on, the LogUp-GKR fraction tree. Same contract —
    // read by prover and verifier, in no transcript, and it changes the proof
    // SHAPE (`CommittedWideExpProof::lookup` is a different variant), so
    // `verify_committed_wide_exp` REFUSES a proof whose arm it did not ask for.
    // No effect unless `ZKML_COMMITTED_WIDE_EXP=1`: the reveal arm has no
    // lookup. The one of the three trees where the money is — this family's
    // LogUp arm reveals a `|table|`-row multiplicity vector PER CAUSAL BLOCK per
    // head per layer, with `|table| = 2^live_delta_bits + 2^hi_bits`, which is
    // the whole of the `private-weights`-vs-`open` byte gap. On the wire since
    // `wire::VERSION` 22. MEASURED at `DISCHARGE_FLOOR.md` §8.11.6.
    // (`committed_wide_exp::wexp_ftree_on`.)
    "ZKML_WEXP_FTREE",
    // ONE α — and therefore ONE fraction-tree TABLE SIDE — for every causal
    // block of every head in a layer, instead of one per block. `B = 4 × 32 =
    // 128` at reference, so the table side is paid 16× per proof instead of
    // 2 048×. S-class for the same reason as the flag above and one more: it
    // changes what an accepting verifier ESTABLISHES, from a per-block statement
    // at `(N_b + |table|)/p²` to a UNION statement over the layer at
    // `(Σ_b N_b + |table|)/p²`. Needs `ZKML_WEXP_FTREE=1` (the LogUp arm has no
    // table side to share) and is inert without `ZKML_COMMITTED_WIDE_EXP=1`. On
    // the wire since `wire::VERSION` 24.
    // (`committed_wide_exp::wexp_shared_alpha_on`.)
    "ZKML_WEXP_SHARED_ALPHA",
    // ONE Ligero commitment per ARITY per causal block — the 8 element-arity
    // columns concatenated slot-major, the 3 `s_max` limbs likewise — and ONE
    // BATCHED opening each, where the block used to carry 11 roots and 29
    // separate openings at 8 distinct points. S-class for the same reason as
    // the two flags above: it changes what an accepting verifier ESTABLISHES —
    // 29 direct PCS openings become one opening plus a Schwartz-Zippel
    // reduction over a random α, a union bound where there was a conjunction —
    // and a verifier refuses the structure its own process did not select.
    // MEASURED 9.24x smaller on one reference layer's opening bucket
    // (`examples/ligero_aspect_probe -- layer`), 2.29x at the gate fixture on
    // the real codec. Needs `ZKML_COMMITTED_WIDE_EXP=1` (there is nothing to
    // fuse on the reveal arm). On the wire since `wire::VERSION` 26.
    // (`committed_wide_exp::wexp_fused_on`.)
    "ZKML_WEXP_FUSED",
    // The MLP's SiLU gather. A protocol VERSION, 0/1/2, not a boolean: 1 swaps
    // the witness gather table (whose `inputs` ARE the pre-activations) for the
    // 255-row derived one plus a cast on `gate`; 2 additionally replaces the
    // `perm` reveal with a committed LogUp anchored on a Ligero commitment of
    // `silu`. Same contract as the three above — read by prover and verifier, in
    // no transcript, and it changes the proof SHAPE (`MlpHalfProof::gate_cast`
    // and `::gate_logup`). It also moves what the STATEMENT reveals: the
    // `mlp_table_inputs`/`_outputs` arrays go from `2·s·d_ff` field elements to
    // 255 rows, and `perm` narrows to one byte and then disappears. Never quote
    // a proof size across it.
    // (`resident::mlp::sound::committed_mlp_lookup_version`.)
    "ZKML_COMMITTED_MLP_LOOKUP",
    // The MLP operand edge. Off, `cast_reduce_blocked` publishes every element of
    // the SwiGLU product and `out = h_op·Wdown` recovers `Wdown` from it. On, one
    // Design L instance at the tensor frac over a pre-shifted buffer, between two
    // public per-block `rowscale` calls. Same contract as the four above — read by
    // prover and verifier, in no transcript, and it changes the proof SHAPE
    // (`MlpHalfProof::h_committed`). Never quote a proof size across it.
    // (`resident::mlp::sound::committed_mlp_h_on`.)
    "ZKML_COMMITTED_MLP_H",
    // The four bf16 RESIDUAL-STREAM casts (`attn.x2`, `mlp.xc`, `layer.x3`,
    // `mlp.out`) — the sites `docs/findings/functional-extraction.md` measured as
    // the complete forward trace surviving every other committed arm. On, three
    // of them run Design L over the bf16 grid (`committed_cast_lean::Alphabet::Bf16`)
    // and the identity cast `mlp.xc` is SKIPPED; the exponent ledger's six bf16
    // rows become format BOUNDS. Same contract as the flags above — read by
    // prover and verifier, in no transcript, and it changes the proof SHAPE
    // (`CastReduceProof::committed` at three sites, an empty cast at the fourth).
    // Inert unless `ZKML_COMMITTED_CAST=1`. Never quote a proof size across it.
    // (`cast::committed_bf16_on`.)
    "ZKML_COMMITTED_BF16",
    // **THE PROMPT LEAVES THE STATEMENT** (`wire::VERSION` 19). On,
    // `SoundInferenceStatement::token_ids` is `None`, the head absorbs no ids and
    // the embedding GATHER becomes the strictly weaker MEMBERSHIP argument
    // ("every row of `x0` is SOME row of the table"). It is the clearest S-class
    // knob in this list: a run with it on and a run with it off PROVE DIFFERENT
    // STATEMENTS about the same execution. Unlike the family flags above it is
    // the PROVER'S ALONE — the auditor derives the arm from the statement's own
    // `Option`, never from its shell — and it requires `ZKML_HIDE` to include
    // `x0` (the prover asserts, `shape_ok` refuses).
    // (`zkml_proto::resident::embed_scatter_sound::private_prompt`.)
    "ZKML_PRIVATE_PROMPT",
    // The auditor's soundness FLOOR, written into the expectation file that
    // `zkml_verify_file` then checks a proof against. Lowering either lowers
    // what is demanded, which is a change to the statement the auditor accepts.
    "ZKML_MIN_PCS_QUERIES",
    "ZKML_MIN_SOUNDNESS_EPOCH",
    // The TRAINING step being proven: the optimiser hyperparameters and the
    // fixed-point grids the update is carried out on.
    "ZKML_LR",
    "ZKML_STEPS",
    "ZKML_MASTER_FRAC",
    "ZKML_SOFTMAX_FRAC",
    "ZKML_W_EXP",
    // The training bench's FIXTURE — the weights it proves a step about. The
    // pair `-4` + unsigned restores the old fixture law exactly, which is a
    // different witness, not a different speed.
    "ZKML_FIXTURE_UNSIGNED",
    "ZKML_FIXTURE_W_EXP",
    // Red-team arms. `TAMPER_WPRIME` corrupts W' on purpose and `BENCH_JOINS`
    // drops the chain joins: a run with either set is an attack, not a result.
    "ZKML_BENCH_TAMPER_WPRIME",
    "ZKML_BENCH_JOINS",
    // Retired name of `ZKML_STMT_DESIGN`: a set value exits 2.
    "ZKML_SKEL",
];

/// The `ZKML_*` variables that change what a run COSTS but not what it PROVES
/// ("C-class"). **A run with one of these set is not comparable to a run
/// without it**, which is the only thing this class exists to say.
///
/// It exists because `S`/`.` had no cell for the failure that actually
/// happened. `ZKML_LAZY_MIRROR` gates a CPU oracle GEMM worth 267.1 s — 17.9% of
/// prove+witness — in `logs/seq4096_gpu/L11.log`, and it was not in the env
/// block, so the log could not tell a reader whether its number was comparable
/// to the next run's. Same shape for `ZKML_CKPT` (an RSS law of 27.92 GiB/layer
/// and one of 9.28 GiB/layer are both correct; they differ only by this knob)
/// and for `ZKML_OZAKI_CUBLAS` (a whole GEMM implementation).
///
/// Printed EVEN WHEN UNSET, for the same reason as [`S_CLASS_VARS`]: the
/// default is a setting, and the reader comparing two logs needs to see it in
/// both.
const C_CLASS_VARS: &[&str] = &[
    // The `ZKML_RIW` invariant check: re-run the whole `R`-step greedy loop in a
    // FRESH pipeline, the old way, and assert the fed window and the response are
    // identical. It is what says that sharing the prover's `GpuPipeline` — which
    // is what run-is-witness does — changed nothing about the forward. Costs `R`
    // extra forwards and changes no output; a debug knob, not a product path.
    "ZKML_RIW_CHECK",
    // C2' opening rounds with the weight and fold out of the cell loop (k_vround_bf,
    // k_f3_round_l on sm_90): the same field values, only kernel time moves.
    "ZKML_C2P_VBF",
    // **THE GENERATION K/V CACHE — `C` WITH A BRACKET, AND THE BRACKET IS THE
    // POINT** (see [`env_note`]). ON, generation is one full-window forward that
    // records every layer's K/V plus `R-1` single-row steps against that padded
    // cache; OFF (the DEFAULT, again, since 2026-09-24), `R` full-window
    // forwards.
    //
    // `C` and not `S` because it does not change WHAT is proved: the proof is one
    // prefill over the finished window either way, and the prover's argmax check
    // sits in the same place (`run-is-witness-built.md` §8, option A). **DO NOT
    // READ THAT AS HARMLESS.** The cached generator is a HEURISTIC — every
    // activation tensor carries ONE whole-tensor exponent, and a step that has
    // seen rows `0..=p` need not store the integers the final prefill stores — so
    // a divergence is a REFUSED RUN. Measured at the shipped demo shape on
    // 2026-09-24: **11 of 21 questions refused, 52%** (Wilson 95% CI [32.4%,
    // 71.7%], per-position hazard 3.06%), A/B confirmed on q00 and q02 where the
    // refusal VANISHES at `=0`. So the cost this `C` names includes the cost of
    // no proof at all, and that is what the `!` bracket says on every run.
    //
    // The default has moved three times and every move is a measurement: OFF
    // (the host GEMM was weight-bound, not row-bound —
    // `kv-cache-generation-built.md` §6), ON on 2026-09-23 (`one-row-forward-
    // 2026-09-22.md` removed exactly that: 1.62x fewer CPU-seconds at L=1 seq
    // 32), OFF again on 2026-09-24 (the 52%). `=0` costs 2.11x the generation
    // wall on q00 — 402.5 s against 190.5 s, about +6% of a ~720 s demo — and
    // buys a `.zkp`. The generation wall is not comparable across it; nothing
    // downstream moves.
    "ZKML_KV_GEN",
    // **GENERATION-ONLY DRY RUN.** Run the `R` greedy forwards, print
    // `GEN_ONLY=<seconds>` and the profile, and EXIT before any commitment —
    // no proof, no `.zkp`. It exists to price GENERATION at a shape whose PROVE
    // does not fit the box, which is the only way to read seconds-per-token at
    // L=16 on a laptop that must not run an L=16 prove. C-class and not S: it
    // proves nothing at all, so it cannot prove something different — but a
    // wall from a `ZKML_GEN_ONLY=1` run is not comparable to a full run's, and
    // that is exactly what this class is for. Refuses unless `ZKML_RIW=0`.
    "ZKML_GEN_ONLY",
    // **THE QUANTISED DRAFTER'S WEIGHT CACHE DIRECTORY** (`DRAFT=1`, the
    // speculative path). `$ZKML_QDRAFT_CACHE` -> `$HF_HOME/zkml-qdraft` ->
    // `~/.cache/huggingface/zkml-qdraft`; read by `python/decode_tokens.py`,
    // which `scripts/chat_prove.sh` runs IN THIS RUN'S WALL — so it is not the
    // `NATIVE` `.`-class case, which is about a separate DENOMINATOR process.
    // C and not S because the cache cannot change a proven statement or a
    // proof's bytes: the file it names is keyed by a SHA-256 over the
    // quantisation rule's own source plus `r_frac`, the layer count and the
    // dtype, so a hit is bit-identical to the miss it replaces and a stale rule
    // misses instead of lying. What it moves is the wall — a warm directory
    // skips re-quantising the drafter — which is the whole of this class.
    "ZKML_QDRAFT_CACHE",
    // ---- oracle / checkpoint modes: same transcript, different wall & RSS ----
    // The SOUND no-oracle mode (`GpuPipeline::skip_witness_oracle` /
    // `skip_crypto_oracle`). Skips the O(2^n) CPU mirror and materializes only
    // what a reveal genuinely needs. Sound — and 17.9% of prove+witness.
    "ZKML_LAZY_MIRROR",
    // The lazy-mirror INVARIANT GATE (`gpu_pipeline::poison_absent_armed`). Forces
    // every pipeline lazy and makes `set_lazy_mirror(false)` a no-op, so the suite
    // runs the box's policy and an unrouted host read panics. C-class rather than
    // `.`-class precisely because it turns `ZKML_LAZY_MIRROR` on behind the
    // harness's back: a run with it set is a lazy run whose log would otherwise
    // print `ZKML_LAZY_MIRROR=<unset>`.
    "ZKML_POISON_ABSENT",
    // Activation checkpointing. FS-NEUTRAL (the bench's own A/B gates on a
    // byte-identical transcript AND proof), but it trades prove time for RSS,
    // so it moves BOTH axes anyone quotes.
    "ZKML_CKPT",
    // The directory the reverse chain spills its layer proofs into (issue #36).
    // FS-NEUTRAL, and unlike most of this list that is a GATE and not a claim:
    // `resident::model::sound::tests::spilling_is_fs_neutral` drives a real prove
    // both ways in one process and requires both Fiat-Shamir digests AND the
    // proof byte count to be equal, and
    // `proof_wire::tests::a_spilled_file_is_byte_identical_to_a_resident_one`
    // compares the two `.zkp` files byte for byte. What it does move is prove
    // wall (one file write per layer) and peak RSS (the point), so a run with it
    // set is not comparable to a run without it on either axis.
    "ZKML_SPILL_LAYERS",
    // The profiler. Not free at real dims, and it is the reason a leaf table
    // exists at all — a run with it and a run without it are different runs.
    "ZKML_PROFILE",
    // The RSS sampler's interval, in ms. Off means no thread at all, so it costs
    // strictly nothing unset; set, it is a thread and a growing `Vec` the other
    // arm does not have, which is the whole of the C class.
    "ZKML_RSS_MS",
    // The fs_trace build's transcript event log (path). Not in a shipping build; moves no byte.
    "ZKML_FS_TRACE",
    // NVTX ranges for nsys (`zkml_proto::nvtx`): names time, moves no byte.
    "ZKML_NVTX",
    // ---- witness GEMM engine: arms pinned bit-identical, prices differ ----
    // Forces the field engine over the integer scan. Both arms are pinned equal
    // by `witness_gemm_integer_arm_is_bit_identical`; only the price differs.
    "ZKML_WITNESS_FIELD_GEMM",
    // `0` -> the naive WMMA kernel, anything else -> `cublasGemmEx(int8)`. Read
    // by `cuda/ozaki_int8_gemm.cu`, i.e. only under `--features cuda_kernels`.
    "ZKML_OZAKI_CUBLAS",
    "ZKML_OZAKI_CHUNK",
    // A PERFORMANCE HINT, in `ozaki_grad`'s own words: the recombine unscales
    // exactly either way and both arms carry the same `fs_prover`. It changes
    // the limb count, i.e. the launch count, i.e. `res.witness_gemm`.
    "ZKML_OZAKI_SCALES",
    // Pure measurement, but it prints once per witness GEMM.
    "ZKML_OZAKI_STATS",
    // Restores the pre-gate head routing. Same arithmetic, different device
    // path, and the 2026-08-19 arms 2 and 3 are the runs it was measured with.
    "ZKML_OZAKI_HEAD",
    "ZKML_WEXP_SKIP_DEAD_FOLD",
    "ZKML_CCL_WVALS_PAR",
    "ZKML_FWD_MAP_PAR",
    "ZKML_FWD_LAZY_EXP",
    // Picks the constant-flow wide-exp kernel: the same bytes, another price.
    "ZKML_1TO1_A8_WEXP_CF",
    "ZKML_FWD5_REQ",
    "ZKML_FWD5_LEAN",
    "ZKML_FWD5_MARGINS",
    "ZKML_WF_ACC_PRIV",
    // Constant-flow GPU forward helpers (hedge, outbits, pre_edge, tail, attn requant).
    "ZKML_FWD_HEDGE_CF",
    "ZKML_OZAKI_POOL_MIB",
    "ZKML_OZAKI_POOL_MAX_BLOCK_MIB",
    "ZKML_OZAKI_POOL_MIN_FREE_MIB",
    // ---- device dispatch ----
    "ZKML_GPU_RESIDENT",
    "ZKML_GPU_XFER_PINNED",
    "ZKML_GPU_BATCH_SUMCHECK",
    "ZKML_GPU_OPERAND_BUILD",
    "ZKML_GPU_RESTRICT_BATCH",
    "ZKML_GPU_REVEAL",
    "ZKML_GPU_PAR_FLAT",
    "ZKML_GPU_MIN_SCALARS",
    "ZKML_FTREE_GPU",
    "ZKML_FTREE_GPU_MIN",
    "ZKML_FTREE_ZEROCOPY",
    "ZKML_WEXP_COMMIT_GPU",
    "ZKML_CAST_COMMIT_GPU",
    "ZKML_REQUANT_COMMIT_GPU",
    "ZKML_GPU_ZC_TAIL",
    "ZKML_GPU_ZC_TAIL_MIN",
    "ZKML_OZAKI_FIXED",
    "ZKML_KERNEL_GEOM",
    "ZKML_NTT16",
    "ZKML_1TO1_K2",
    "ZKML_1TO1_K3",
    "ZKML_1TO1_K4",
    "ZKML_1TO1_K5",
    "ZKML_1TO1_A1A",
    "ZKML_1TO1_A1B",
    "ZKML_1TO1_A1C",
    "ZKML_1TO1_A2A",
    "ZKML_1TO1_A2B",
    "ZKML_1TO1_A2C",
    "ZKML_1TO1_A3",
    "ZKML_1TO1_A4",
    "ZKML_1TO1_A5",
    "ZKML_1TO1_A6",
    "ZKML_1TO1_A7",
    "ZKML_1TO1_A8",
    "ZKML_1TO1_WF",
    "ZKML_1TO1_WFA",
    "ZKML_FWDMOD",
    "ZKML_FWDMOD_COMPARE",
    "ZKML_1TO1_ALL",
    "ZKML_1TO1_GATE",
    "ZKML_1TO1_SLAB",
    "ZKML_1TO1_SLAB_BYTES",
    "ZKML_S2_A1",
    "ZKML_S2_A2",
    "ZKML_S2_A3",
    "ZKML_ARENA_MAX_BYTES",
    // Whether a host fallback is a FAILURE. Does not change a result; decides
    // whether the run that produced it was allowed to be a host run.
    "ZKML_REQUIRE_RESIDENCY",
    // BUILD-time (see [`BUILD_TIME_FLAGS`]): which `-arch` `nvcc` compiled for.
    // `all-major` cannot compile the WMMA kernel at all, so the binary this was
    // unset for is a different binary, not a different run.
    "ZKML_CUDA_ARCH",
    // ---- host tiling / parallel thresholds ----
    "ZKML_GEMM_BLOCK",
    "ZKML_HOST_PAR_CONV",
    "ZKML_PAR_MIN",
    "ZKML_SC_PAR_MIN",
    "ZKML_WEXP_WITNESS_PAR",
    "ZKML_CREQ_WITNESS_PAR",
    // Transcript `update` granularity. Pinned image-neutral by
    // `the_block_size_does_not_move_the_image`; it moves only the staging cost.
    "ZKML_ABSORB_BLOCK",
    "ZKML_COMMIT_BATCH_MB",
    // ---- the harness's own bookkeeping around a measurement ----
    // The training bench's preflight: whether the run is allowed to start, and
    // under what memory budget. A skipped preflight is a different run shape.
    "ZKML_MEM_BUDGET_GIB",
    "ZKML_SKIP_PREFLIGHT",
    // THE DENOMINATOR. These do not change a single measured second — they
    // change the native baseline the printed overhead RATIO is divided by, so
    // two logs quoting "Nx" under different values of these are not comparable
    // even though every measured number in them is.
    "ZKML_NATIVE_MS",
    "ZKML_NATIVE_BF16_MS",
    "ZKML_FIELD_OPS_PER_SEC",
    // Skel full path: new arguments on the AK3 device prover (same bytes).
    "ZKML_C3_DEV",
    // Skel full path: P2 exp witness built on the device (same bytes).
    "ZKML_WIT_DEV",
    // AK3 FT batches: per-tree leaves and in-place folds from this many bytes.
    "ZKML_C3_FT_LAZY_MIN",
    // Skel full path, version 4: B1 and MLP-half site staging without dead host work.
    "ZKML_V4STAGE",
    // Skel full path, open profile: the requant witness built and kept on the device (same bytes).
    "ZKML_REQDEV",
    // Skel full path: cast limbs and atoms of the AK3 prover come from the device witness twin.
    "ZKML_P2GPU",
    // Cast witness {w, code} of the sites made on the device.
    "ZKML_WITDEV",
    // Device allocation cache and proof arena (`cuda/1to1/s2pool.cu`); bytes unchanged.
    "ZKML_DEVPOOL",
    "ZKML_DEVPOOL_ARENA",
    "ZKML_DEVPOOL_ARENA_MIN_MIB",
    "ZKML_DEVPOOL_BT4",
    "ZKML_DEVPOOL_FENCE",
    "ZKML_DEVPOOL_KEEP_SEGS",
    "ZKML_DEVPOOL_MAX_MIB",
    "ZKML_DEVPOOL_POISON",
    "ZKML_DEVPOOL_RESERVE_MIB",
    "ZKML_DEVPOOL_SCRUB_FREE",
    "ZKML_DEVPOOL_SEG_MIB",
    "ZKML_DEVPOOL_TRACE",
    // Test poison of the AK3 pooled and fresh blocks; bytes unchanged.
    "ZKML_AK3_POISON",
    // Test poison of the Ozaki operand-plane GEMM output; bytes unchanged.
    "ZKML_OZAKI_POISON",
    // The host B1 build is skipped on the layers P2GPU takes the device B1 columns for.
    "ZKML_WITDEV_B1SKIP",
    // The host witness of a non-B1 cast site is not made when P2GPU's twin takes the device one.
    "ZKML_WITDEV_HOLD",
    // Early free of forward witness buffers before p_finish (device memory only; bytes unchanged).
    "ZKML_MEMP_FREE",
    // The smax column of a held exp witness stays on the device (no host copy); bytes unchanged.
    "ZKML_SMAXDEV",
    // Constant-flow GPU form-B1 mlp.h staging on P2GPU device layers; bytes unchanged.
    "ZKML_B1_DEV",
    // Constant-flow GPU C2' Y commits and device Montgomery-to-canonical cells; bytes unchanged.
    "ZKML_P2C_DEV",
    // Pool size of `zkml_verify_file` only (default 1, the verify of record); same checks, same verdict.
    "ZKML_VERIFY_THREADS",
];

/// **THE ONE READER FOR EVERY BOOLEAN `ZKML_*` SWITCH.** ON unless the variable
/// is unset, `0`, or the empty string.
///
/// Before 2026-09-03 the tree read these as `var_os(..).is_some()`, so
/// `ZKML_LAZY_MIRROR=0` turned lazy mirroring **on** and an A/B written the
/// obvious way — `=0` against `=1` — was two identical arms wearing two
/// different labels. That cost a whole A/B (incident 1 of `FLAGS.md`) and a
/// twenty-line `env -u` workaround in the box script. Four idioms discarded the
/// value (`.is_some()` / `.is_none()` / `.is_ok()` / `.is_err()`) across 34
/// flags, and four of those flags were value-parsed at one site and
/// presence-tested at another, so `=0` meant two different things in one
/// process.
///
/// One function, so the polarity cannot differ between two reads of one name.
/// The empty string counts as OFF because `FLAG=` is what a shell writes for
/// "no value", and reading that as ON is the same trap one character shorter.
///
/// A flag whose legitimate value set contains `"0"` must NOT come through here
/// — see `ZKML_GEMM_BLOCK` in [`PRESENCE_ONLY_FLAGS`].
pub fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// [`flag`] with the OPPOSITE resting state: unset is ON, and a set value is
/// read exactly as [`flag`] reads it (`=0` and `=` are OFF). For the few knobs
/// whose default is the new behaviour and whose `=0` is the A/B arm
/// (`ZKML_RIW`). Not a presence test — `=0` turns it OFF — which is why it is
/// spelled here once rather than as `var_os(..).is_none() || flag(..)` at a
/// call site, where the presence-only gate cannot tell the two apart.
pub fn flag_default_on(name: &str) -> bool {
    match std::env::var_os(name) {
        None => true,
        Some(_) => flag(name),
    }
}

/// `ZKML_WIT_DEV`: unset or `0` is 0 (off), `1` is the device build from the
/// port's scores, `2` is K-ATTN's FFI (1 call for all heads); anything else is
/// refused by name (never a silent off).
pub fn wit_dev_mode() -> u8 {
    match std::env::var("ZKML_WIT_DEV") {
        Err(std::env::VarError::NotPresent) => 0,
        Ok(v) if v == "0" => 0,
        Ok(v) if v == "1" => 1,
        Ok(v) if v == "2" => 2,
        v => panic!("ZKML_WIT_DEV accepts only unset, 0, 1 or 2; got {v:?}"),
    }
}

/// The startup screen of `ZKML_FWD_LAZY_EXP`: it needs `ZKML_WIT_DEV=2`.
pub fn fwd_lazy_exp_refusal(flag: bool, wit_dev: u8) -> Option<&'static str> {
    (flag && wit_dev != 2).then_some(
        "ZKML_FWD_LAZY_EXP=1 needs ZKML_WIT_DEV=2: the host exp witness reads the exp mirror",
    )
}

/// `ZKML_WIT_DEV` is on (1 or 2).
pub fn wit_dev_flag() -> bool {
    wit_dev_mode() != 0
}

/// Flags whose read is a PRESENCE test — `var[_os](..).is_some()` /
/// `.is_none()` / `.is_ok()` / `.is_err()` — so **`FLAG=0` turns the flag ON**.
///
/// This is the source of truth the env block renders its `[presence-only: …]`
/// warning from, and the gate `a_presence_only_read_is_registered_in_the_table`
/// fails when a source read of that shape names something not listed here. The
/// two therefore cannot drift.
///
/// **It used to have 34 entries.** Issue #10 converted 31 of them to [`flag`],
/// which honours the value; what is left is the residue that genuinely cannot,
/// and each entry says why. `is_some_and(|v| v != "0")` is NOT this shape and is
/// deliberately not matched by the gate.
const PRESENCE_ONLY_FLAGS: &[&str] = &[
    // `"0"` IS A LEGITIMATE VALUE, so this one cannot join `flag`. The value is
    // a block spec `"i,j"` parsed at `src/backend.rs:95`, where a bare `"0"`
    // parses to `jb = 0` and is clamped to 1 — a real, if silly, tiling. The two
    // reads at `src/matmul.rs:1960,2004` are `is_err()` PRECONDITIONS of gates
    // whose subject is the DEFAULT spec ("this probe describes the DEFAULT block
    // spec"); any setting at all, `0` included, means the default is not in
    // force, so presence is exactly the right question there.
    "ZKML_GEMM_BLOCK",
    // A RETIRED name: any value, `0` included, is refused by name (`ak3_mem.rs`).
    "ZKML_AK3_POOL_GIB",
    // Presence says a statement manifest is in force (weights.rs digest thread).
    "ZKML_STMT_MANIFEST",
    // stmt_dev control: any value, `0` included, zeroes every masked-sc atom.
    "ZKML_MSC_ATOMS_FORCE0",
    // stmt_dev control: any value, `0` included, takes the host form of the mask words.
    "ZKML_MSC_EFFS_HOST",
];

/// The flags whose polarity FLIPPED on 2026-09-03 (issue #10): `=0` used to turn
/// them ON and now turns them OFF.
///
/// The env block shouts when it sees a `0` on one of these, for one release, so
/// an operator running a script written before the change finds out during the
/// run rather than in the write-up. Nothing in the tree passed `0` to any of
/// them — but shell history is not in the tree.
///
/// Delete this list, and the arm of [`env_note`] that reads it, once the
/// transition is old news.
const POLARITY_FLIPPED_2026_09_03: &[&str] = &[
    "ZKML_BATCH_PROFILE",
    "ZKML_BATCH_REVEAL_PROBE",
    "ZKML_CAST_HIST",
    "ZKML_CKPT",
    "ZKML_DM_VARS",
    "ZKML_EXP_TRACE",
    "ZKML_FAITHFUL_TRACE",
    "ZKML_FC_FOLDONLY",
    "ZKML_FC_QUICK",
    "ZKML_FIXTURE_UNSIGNED",
    "ZKML_FRAC_PROBE",
    "ZKML_FRAC_TRACE",
    "ZKML_HEAD_SCALE_DEBUG",
    "ZKML_INFERENCE_FOLD_HEAD",
    "ZKML_LAZY_MIRROR",
    "ZKML_MEASURE_CALIB",
    "ZKML_MEASURE_COMMIT",
    "ZKML_NATIVE_MS",
    "ZKML_OPERAND_GROUPS",
    "ZKML_OZAKI",
    "ZKML_OZAKI_GRAD",
    "ZKML_OZAKI_SCALES",
    "ZKML_OZAKI_STATS",
    "ZKML_PROBE_BIG",
    "ZKML_PROFILE",
    "ZKML_RSQRT_TRACE",
    "ZKML_RUN_WALL_IS_EXPECTED",
    "ZKML_SILU_BF16",
    "ZKML_SKIP_PREFLIGHT",
    "ZKML_SPINE_BIG",
    "ZKML_TIMING_ONLY",
    "ZKML_WEXP_DELTA_CENSUS",
];

/// Read by `build.rs`, i.e. when the BINARY was compiled. The value in the
/// running process's environment is inert, so printing it plain would be a
/// second way to mislead; the block says so instead.
const BUILD_TIME_FLAGS: &[&str] = &["ZKML_CUDA_ARCH"];

/// `ZKML_*` names a live doc or runbook is allowed to write down even though
/// **no source file reads them**. Every entry is a deliberate act with a reason;
/// that is the whole mechanism (same shape as `test_census::COMPILED_OUT`).
///
/// Guarded by `env_var_names_in_docs_are_read_by_something`.
#[cfg(test)]
const DOC_ONLY_ENV_VARS: &[(&str, &str)] = &[
    (
        "ZKML_GPURES_TXC",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_C2PD",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_CLOG",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_END",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_HEAD",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_P2",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_P4",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_PORT",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_SEAL",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_T",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_PCS_HIDE",
        "RETIRED 2026-09-14, replaced by `ZKML_HIDE`, and the record has to be allowed to say \
         which knob it is talking about. It selected the Ligero hiding pad and was read by BOTH \
         sides from their own environment; the pad is a per-commitment argument now, published \
         as `SoundInferenceStatement::hiding` and DERIVED by the auditor from the proof. \
         `LIGERO_HIDING_STATUS.md` and `HIDING_PCS_SPIKE.md` are the measurement record of the \
         arm it selected, and mutilating the identifier out of them to satisfy a name-based gate \
         would cost more than this line — the same judgement `ZKML_GKR_MLP` gets below.",
    ),
    (
        "ZKML_GKR_MLP",
        "a HISTORICAL LEDGER ROW, not an instruction. VERIFIER_BOUNDARY.md row 9 records the \
         red-team gate `gkr::verify_mlp_spine_mixed` and says in the same cell that it was \
         DELETED 2026-08-12 with the whole of `src/gkr.rs`. The knob left `S_CLASS_VARS` on \
         2026-08-27 (see the note there) — but naming it in the record of what was deleted is \
         the point of the record, and mutilating an identifier out of a red-team ledger to \
         satisfy a name-based gate would cost more than this line.",
    ),
    (
        "ZKML_REQUANT_ONLY",
        "the other half of the 2026-08-27 removal recorded next to `ZKML_GKR_MLP` in \
         `S_CLASS_VARS`, and named there for the same reason: the note explaining why a knob left \
         the census has to be allowed to say which knob. Its prover arm was deleted with \
         `legacy_prove_matrix` in `ac9f989`.",
    ),
    (
        "ZKML_X",
        "not a knob: the METAVARIABLE this module's own doc comments use when they describe the \
         scan (\"a quoted `\\\"ZKML_X\\\"` literal\"). Ditto `ZKML_Y`. The read-scan skips `///` \
         and `//!` lines precisely so prose cannot vouch for itself, which is what surfaced \
         these two — they were previously counted as READS of themselves.",
    ),
    ("ZKML_Y", "see `ZKML_X`: the second metavariable of the same sentence."),
    (
        "ZKML_PAD_FFN",
        "deliberately hypothetical. REFERENCE_CONFIGURATION.md §8 asks for a \
         `ZKML_PAD_FFN`-EQUIVALENT on the native side of the 8B arm — it is naming work that does \
         not exist yet, which is exactly what the reader needs to know.",
    ),
];

/// `(run target, the spelling it READS, the spelling it does NOT)` for the three
/// doubly-spelled shape knobs. Only the MINORITY side is listed: every target
/// absent from this table reads `ZKML_D_FF_VARS` / `ZKML_D_MODEL_VARS` /
/// `ZKML_HEAD_VARS`, so a stanza pairing one of those with the other spelling is
/// setting a variable nothing reads and the shape falls back to a DEFAULT.
///
/// It is not a family split — `toy_model::dims_from_env` reads the SHORT
/// `ZKML_FF_VARS` but the LONG `ZKML_D_MODEL_VARS`, which is precisely why
/// "it's the toy binary, use the short names" is the wrong mental model and a
/// table is the right one. Each row was read off the target's own
/// `dims_from_env` / `env_usize` calls.
///
/// Guarded by `a_runbook_stanza_spells_the_shape_knobs_its_own_binary_reads`.
#[cfg(test)]
const SHAPE_SPELLING: &[(&str, &str, &str)] = &[
    ("zkml_prove_to_file", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("zkml_expect_from_model", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("zkml_verify_file", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("zkml_train_run_prove", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("stark_train_model_bench", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("stark_train_model_bench", "ZKML_DM_VARS", "ZKML_D_MODEL_VARS"),
    ("resident_faithful_model_bench", "ZKML_D_HEAD_VARS", "ZKML_HEAD_VARS"),
];

/// The trailing warning a flag's line carries, or `""`. `v` is the value as the
/// process sees it, or `None` when unset.
fn env_note(k: &str, v: Option<&str>) -> &'static str {
    if BUILD_TIME_FLAGS.contains(&k) {
        "   [build-time: read by build.rs when this BINARY was compiled; the value in \
         THIS run's environment is inert]"
    } else if PRESENCE_ONLY_FLAGS.contains(&k) {
        "   [presence-only: at least one read tests only whether it is SET, so 0 and the \
         empty string mean ON]"
    } else if k == "ZKML_KV_GEN" && v.is_some_and(|v| !v.is_empty() && v != "0") {
        // **THE FOURTH BRACKET, AND THE ONLY ONE ABOUT A DEFAULT THAT WAS
        // WRONG.** `C` says "cost only", which is true of the STATEMENT and
        // false of the run: a cached generator that picks a different token
        // makes the prover REFUSE, so the cost of this knob includes getting no
        // proof at all. Measured 2026-09-24 at the shipped demo shape: 11 of 21
        // questions refused. The flag is printed on every run, so this is the
        // cheapest place a reader can meet the fact.
        "   [!! ZKML_KV_GEN=1 REFUSED 52% of demo questions on 2026-09-24 (11/21, real 1B \
         L=16). The cached generator is a HEURISTIC and the prover declines to prove what it \
         picked. Default is OFF; =0 costs 2.11x generation and gets a .zkp]"
    } else if v == Some("0") && POLARITY_FLIPPED_2026_09_03.contains(&k) {
        // The loud half of the transition. See `POLARITY_FLIPPED_2026_09_03`.
        "   [!! POLARITY FLIPPED 2026-09-03: this 0 means OFF. Before that commit it \
         meant ON. A comparison spanning it is invalid unless the flag was UNSET on \
         both sides]"
    } else {
        ""
    }
}

/// One line of the block. `!` marks a flag that does not mean what its value
/// looks like — see [`env_note`].
fn print_env_line(class: char, k: &str) {
    let set = std::env::var(k).ok();
    let note = env_note(k, set.as_deref());
    let bang = if note.is_empty() { ' ' } else { '!' };
    // **A PROFILE-SUPPLIED VALUE IS NOT AN UNSET ONE.** RED TEAM 2026-09-16:
    // under `ZKML_PRIVACY_PROFILE=private-weights` this block printed nine
    // S-class flags as `<unset>` while all nine arms were ON, so the log a
    // result sheet is derived from said the opposite of what was proven — the
    // exact accounting failure the three classes exist to prevent.
    //
    // Read straight off `ZKML_PRIVACY_PROFILE` and NOT through
    // `privacy_profile::active()`: this runs from `init_rayon_pool`, i.e. the
    // first statement of `zkml_verify_file::main`, and resolving the `OnceLock`
    // there would freeze the SHELL's profile before `--expect` adopts the
    // FILE's — which `privacy_profile::adopt` then refuses, by design. A log
    // line may not decide which protocol the auditor speaks.
    let v = set
        .or_else(|| profile_supplied(shell_profile()?, k))
        .unwrap_or_else(|| "<unset>".into());
    println!("  {class}{bang} {k}={v}{note}");
}

/// The profile this SHELL names, or `None` — see [`print_env_line`] for why it
/// is parsed here rather than resolved.
fn shell_profile() -> Option<zkml_verifier::profile::Profile> {
    let v = std::env::var(crate::privacy_profile::PROFILE_VAR).ok()?;
    zkml_verifier::profile::Profile::from_name(&v)
}

/// What `p`'s bundle supplies for `k`, rendered so a reader can tell it from a
/// value someone typed. `None` when the profile leaves `k` alone.
fn profile_supplied(p: zkml_verifier::profile::Profile, k: &str) -> Option<String> {
    let d = p.default_for(k);
    (!d.is_empty()).then(|| format!("{d}  (from {}={})", crate::privacy_profile::PROFILE_VAR, p.name()))
}

/// Record the run's `ZKML_*` environment on stdout, so the log a result sheet
/// is derived from states what was proven AND whether its seconds are
/// comparable to anyone else's.
///
/// Three classes, three blocks:
///
/// * `S` — a wrong setting changes WHAT IS PROVEN ([`S_CLASS_VARS`]).
/// * `C` — changes COST only; a run with it set is NOT comparable to a run
///   without it ([`C_CLASS_VARS`]).
/// * `.` — neither. Only the ones actually present are listed.
///
/// `S` and `C` print set or not, because an unset one is equally load-bearing:
/// it means the code's default decided. A `!` after the class letter means the
/// flag is presence-only or build-time and the line says which.
///
/// Called from [`init_rayon_pool`], i.e. from the first statement of every
/// bench's `main`, so no bench can forget and no future bench has to remember.
pub fn print_zkml_env() {
    println!(
        "---- ZKML ENV (S = a wrong setting changes WHAT IS PROVEN; C = changes COST ONLY, \
         so this run is NOT comparable to one with a different C; ! = read the bracket) ----"
    );
    for k in S_CLASS_VARS {
        print_env_line('S', k);
    }
    for k in C_CLASS_VARS {
        print_env_line('C', k);
    }
    let mut rest: Vec<String> = std::env::vars()
        .map(|(k, _)| k)
        .filter(|k| {
            k.starts_with("ZKML_")
                && !S_CLASS_VARS.contains(&k.as_str())
                && !C_CLASS_VARS.contains(&k.as_str())
        })
        .collect();
    rest.sort();
    for k in rest {
        print_env_line('.', &k);
    }
    // Not ZKML_-prefixed, but it changes every measured number and the sweep
    // found it unrecorded in the same way.
    println!("  .  RAYON_NUM_THREADS={}", std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "<unset>".into()));
    println!("---- end ZKML ENV ----");
}

/// Name of the one-shot marker of the huge-page re-exec of `zkml_verify_file` (not a `ZKML_` knob: it is set by the
/// binary on itself, never by a caller, and it changes nothing but whether the binary execs a 2nd time).
pub const THP_REEXEC_MARK: &str = "FASR_VERIFY_THP_REEXEC_DONE";

/// The `GLIBC_TUNABLES` value for the huge-page re-exec, or `None` when the process must NOT re-exec: the one-shot
/// marker is set (a loader that strips `GLIBC_TUNABLES`, as for a setuid or file-capability binary, would otherwise
/// exec forever), or the caller already set any `glibc.malloc.hugetlb` value (`=0` turns the hint off and is
/// respected). Pure: memory placement only, no check, transcript or value depends on it.
pub fn thp_reexec_tunables(current: &str, marker_set: bool) -> Option<String> {
    const HINT: &str = "glibc.malloc.hugetlb=1";
    if marker_set || current.contains("glibc.malloc.hugetlb") {
        return None;
    }
    Some(if current.is_empty() { HINT.to_string() } else { format!("{current}:{HINT}") })
}

/// Worker stack size for the global pool. Must match
/// [`crate::backend::WORKER_STACK_BYTES`]: whichever of the two builders wins
/// the race defines the pool for the whole process, so they must agree or the
/// nested-parallel MSM overflows its stack depending on call order.
/// 32 MiB worker stacks. DECLARED HERE since the crate split: `zkml_proto::
/// backend` re-exports it, because a constant the auditor's own binary builds
/// its thread pool from cannot live in the prover.
pub const WORKER_STACK_BYTES: usize = 32 * 1024 * 1024;

/// **Entry points only.** Build the global rayon pool sized to
/// [`effective_cpu_quota`], with the large worker stacks the nested-parallel
/// MSM requires, and print a one-line provenance notice:
///
/// ```text
/// rayon pool = 16 (cgroup quota)
/// ```
///
/// Idempotent and best-effort: if some other code already built the global
/// pool, that pool is kept and the notice reports what actually exists, not
/// what we wanted. Call this as the FIRST statement of `fn main`, before any
/// other rayon use — even `rayon::current_num_threads()` instantiates the
/// default pool and locks in the host-sized thread count.
///
/// Also records the run's `ZKML_*` environment ([`print_zkml_env`]).
///
/// Returns the budget it computed, for callers that want to log it further.
pub fn init_rayon_pool() -> CpuBudget {
    print_zkml_env();
    let budget = effective_cpu_quota();
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(budget.threads())
        .stack_size(WORKER_STACK_BYTES)
        .build_global()
        .is_ok();
    if built {
        println!("rayon pool = {} ({})", budget.threads(), budget.source());
    } else {
        // Someone got there first. Report the truth, and say so.
        println!(
            "rayon pool = {} (pre-existing pool; {} would have asked for {})",
            rayon::current_num_threads(),
            budget.source(),
            budget.threads()
        );
    }
    budget
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The huge-page re-exec runs at most once: the marker stops it, a caller's hugetlb value is kept, and the hint is
    /// appended to other tunables (a failing positive control: the unmarked call returns the hint).
    #[test]
    fn thp_reexec_is_one_shot() {
        assert_eq!(thp_reexec_tunables("", false).as_deref(), Some("glibc.malloc.hugetlb=1"), "control: first call execs");
        assert_eq!(thp_reexec_tunables("glibc.malloc.arena_max=2", false).as_deref(), Some("glibc.malloc.arena_max=2:glibc.malloc.hugetlb=1"));
        assert_eq!(thp_reexec_tunables("", true), None, "the marker stops a loop where the loader strips the tunable");
        assert_eq!(thp_reexec_tunables("glibc.malloc.arena_max=2", true), None);
        assert_eq!(thp_reexec_tunables("glibc.malloc.hugetlb=0", false), None, "a caller's =0 is respected");
        assert_eq!(thp_reexec_tunables("glibc.malloc.hugetlb=2:x=1", false), None);
        assert_eq!(THP_REEXEC_MARK, "FASR_VERIFY_THP_REEXEC_DONE");
    }
    use std::path::PathBuf;

    // ---- cgroup v2 `cpu.max` -------------------------------------------

    #[test]
    fn cpu_max_parses_a_finite_quota() {
        // The exact shape read off our boxes: 15.3 and 27.2 vCPU.
        assert_eq!(parse_cpu_max("1530000 100000"), Some(16)); // ceil(15.3)
        assert_eq!(parse_cpu_max("2720000 100000"), Some(28)); // ceil(27.2)
        assert_eq!(parse_cpu_max("100000 100000"), Some(1)); // exactly 1 vCPU
        assert_eq!(parse_cpu_max("800000 100000"), Some(8)); // exactly 8, no round-up
    }

    #[test]
    fn cpu_max_rounds_up_never_to_zero() {
        // Sub-1.0-vCPU quotas still need a worker to run on.
        assert_eq!(parse_cpu_max("10000 100000"), Some(1)); // 0.1 vCPU
        assert_eq!(parse_cpu_max("100001 100000"), Some(2)); // 1.00001 vCPU
    }

    #[test]
    fn cpu_max_unlimited_is_none() {
        // "max" = no quota; the caller must fall back to host parallelism,
        // NOT to zero threads.
        assert_eq!(parse_cpu_max("max 100000"), None);
        assert_eq!(parse_cpu_max("max 100000\n"), None);
    }

    #[test]
    fn cpu_max_tolerates_trailing_newline_and_extra_space() {
        assert_eq!(parse_cpu_max("1530000 100000\n"), Some(16));
        assert_eq!(parse_cpu_max("  1530000   100000  "), Some(16));
    }

    #[test]
    fn cpu_max_rejects_garbage_rather_than_guessing() {
        assert_eq!(parse_cpu_max(""), None);
        assert_eq!(parse_cpu_max("1530000"), None); // period missing
        assert_eq!(parse_cpu_max("abc 100000"), None);
        assert_eq!(parse_cpu_max("1530000 abc"), None);
        assert_eq!(parse_cpu_max("1530000 0"), None); // zero period
        assert_eq!(parse_cpu_max("0 100000"), None); // zero quota != 0 threads
        assert_eq!(parse_cpu_max("-1 100000"), None); // v1 spelling in a v2 file
    }

    // ---- cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us` ------------

    #[test]
    fn cfs_quota_parses_a_finite_quota() {
        assert_eq!(parse_cfs_quota("1530000", "100000"), Some(16));
        assert_eq!(parse_cfs_quota("2720000", "100000"), Some(28));
        assert_eq!(parse_cfs_quota("400000", "100000"), Some(4));
    }

    #[test]
    fn cfs_quota_minus_one_is_unlimited() {
        // v1 says "unlimited" with -1, not with a keyword.
        assert_eq!(parse_cfs_quota("-1", "100000"), None);
        assert_eq!(parse_cfs_quota("-1\n", "100000\n"), None);
    }

    #[test]
    fn cfs_quota_tolerates_newlines_and_rejects_garbage() {
        assert_eq!(parse_cfs_quota("1530000\n", "100000\n"), Some(16));
        assert_eq!(parse_cfs_quota("", "100000"), None);
        assert_eq!(parse_cfs_quota("1530000", ""), None);
        assert_eq!(parse_cfs_quota("max", "100000"), None); // v2 spelling in a v1 file
        assert_eq!(parse_cfs_quota("1530000", "0"), None);
        assert_eq!(parse_cfs_quota("0", "100000"), None);
    }

    // ---- which FILE wins: v2 vs v1 vs hybrid mounts ---------------------

    /// A throwaway cgroup tree under the OS temp dir, removed on drop. Avoids
    /// a `tempfile` dependency for four tests.
    struct FakeCgroup(std::path::PathBuf);

    impl FakeCgroup {
        fn new(tag: &str) -> Self {
            let mut p = std::env::temp_dir();
            // Distinct per test AND per process, so a parallel `cargo test`
            // and a concurrent second run cannot collide.
            p.push(format!("zkml-cgroup-{}-{}", std::process::id(), tag));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            FakeCgroup(p)
        }
        /// Write `rel` (creating parent dirs), e.g. `cpu/cpu.cfs_quota_us`.
        fn put(&self, rel: &str, contents: &str) -> &Self {
            let f = self.0.join(rel);
            fs::create_dir_all(f.parent().unwrap()).unwrap();
            fs::write(f, contents).unwrap();
            self
        }
        fn read(&self) -> Option<usize> {
            read_cgroup_quota_at(&self.0)
        }
    }

    impl Drop for FakeCgroup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn layout_v2_only() {
        let g = FakeCgroup::new("v2");
        g.put("cpu.max", "2720000 100000\n");
        assert_eq!(g.read(), Some(28)); // the 27.2-vCPU box
    }

    #[test]
    fn layout_v1_only() {
        // The 2026-07-29 box: NO cpu.max at all, only the v1 files. Reading
        // v2 alone is what made its preflight print "EFFECTIVE vCPU =
        // UNKNOWN" while the container really had 15.3 vCPU.
        let g = FakeCgroup::new("v1");
        g.put("cpu/cpu.cfs_quota_us", "1530000\n");
        g.put("cpu/cpu.cfs_period_us", "100000\n");
        assert_eq!(g.read(), Some(16));
    }

    #[test]
    fn layout_v1_under_the_cpuacct_combined_mount() {
        let g = FakeCgroup::new("v1acct");
        g.put("cpu,cpuacct/cpu.cfs_quota_us", "400000\n");
        g.put("cpu,cpuacct/cpu.cfs_period_us", "100000\n");
        assert_eq!(g.read(), Some(4));
    }

    #[test]
    fn layout_hybrid_v2_max_beats_a_stale_v1_quota() {
        // A readable v2 "max" is authoritative: it means this cgroup has no
        // quota. A leftover v1 file must NOT resurrect one, or an uncapped
        // machine gets throttled to a phantom quota.
        let g = FakeCgroup::new("hybrid-max");
        g.put("cpu.max", "max 100000\n");
        g.put("cpu/cpu.cfs_quota_us", "400000\n");
        g.put("cpu/cpu.cfs_period_us", "100000\n");
        assert_eq!(g.read(), None);
    }

    #[test]
    fn layout_hybrid_v2_quota_wins_over_v1() {
        let g = FakeCgroup::new("hybrid-both");
        g.put("cpu.max", "1530000 100000\n");
        g.put("cpu/cpu.cfs_quota_us", "400000\n");
        g.put("cpu/cpu.cfs_period_us", "100000\n");
        assert_eq!(g.read(), Some(16)); // v2, not the v1's 4
    }

    #[test]
    fn layout_unquotaed_and_missing_trees_are_none() {
        // Bare metal: v1 files present but unlimited.
        let g = FakeCgroup::new("v1-unlimited");
        g.put("cpu/cpu.cfs_quota_us", "-1\n");
        g.put("cpu/cpu.cfs_period_us", "100000\n");
        assert_eq!(g.read(), None);

        // Nothing there at all (non-Linux, or an unreadable /sys).
        let empty = FakeCgroup::new("empty");
        assert_eq!(empty.read(), None);
        assert_eq!(read_cgroup_quota_at(Path::new("/nonexistent/zkml/cgroup")), None);
    }

    // ---- the budget, end to end ----------------------------------------

    #[test]
    fn budget_reports_a_usable_thread_count_and_provenance() {
        // Whatever this machine is (container or bare metal), the answer must
        // be >= 1 and must carry a non-empty provenance tag.
        let b = effective_cpu_quota();
        assert!(b.threads() >= 1, "budget must never be zero: {b:?}");
        assert!(!b.source().is_empty());
        // And it must never claim more than the host has, unless the operator
        // explicitly asked for that.
        if !matches!(b, CpuBudget::EnvOverride(_)) {
            // NOTE: bounded by the MACHINE (`host_cpu_count`), not by
            // `available_parallelism` — a rounded-up cgroup quota is legally
            // one thread above the latter. See `decide_budget`.
            assert!(b.threads() <= host_cpu_count(), "quota exceeds host: {b:?}");
        }
    }

    // ---- the SHIPPED decision, not just its parser ----------------------

    #[test]
    fn the_documented_round_up_actually_reaches_the_pool() {
        // REGRESSION, red-team sweep 2026-08-03. `parse_cpu_max` ceils; the
        // caller then did `n.min(available_parallelism())`, and on Linux that
        // API applies the SAME cgroup quota and FLOORS it. So every box run
        // from 2026-07-21 logged the floor:
        //
        //   34x `rayon pool = 27 (cgroup quota)`   quota 27.20, ceil 28
        //   12x `rayon pool = 20 (cgroup quota)`   quota 20.40, ceil 21
        //
        // while `parse_cpu_max("2720000 100000") == Some(28)` stayed green.
        // These assertions FAIL if the `.min(host_parallelism())` comes back.
        let box_6000 = parse_cpu_max("2720000 100000").unwrap(); // 27.2 vCPU
        assert_eq!(box_6000, 28);
        assert_eq!(decide_budget(None, Some(box_6000), 128).threads(), 28, "the 27.2-vCPU box must get 28, not 27");
        let box_4500 = parse_cpu_max("2040000 100000").unwrap(); // 20.4 vCPU
        assert_eq!(decide_budget(None, Some(box_4500), 128).threads(), 21, "the 20.4-vCPU box must get 21, not 20");
        // ...and the ceil survives even when the host is only just bigger.
        assert_eq!(decide_budget(None, Some(28), 28).threads(), 28);
    }

    #[test]
    fn the_round_up_survives_the_whole_pipeline_from_file_to_budget() {
        // The composition, not just the two ends of it: read a real cpu.max
        // file and take the number the pool would actually be built with.
        if std::env::var("RAYON_NUM_THREADS").is_ok() {
            return; // an explicit pin outranks the quota by design
        }
        let machine = host_cpu_count();
        // 1.5 vCPU -> 2 workers (the ceil), on any machine with >= 2 CPUs.
        let g = FakeCgroup::new("e2e-ceil");
        g.put("cpu.max", "150000 100000\n");
        assert_eq!(effective_cpu_quota_at(&g.0), CpuBudget::CgroupQuota(2.min(machine)));

        // The DISCRIMINATING case: a quota whose ceil is one above what
        // `available_parallelism` reports. This is exactly the box shape
        // (27.2 vCPU on a 128-CPU host) and the case the old
        // `.min(host_parallelism())` silently floored. Only runs where the
        // machine is genuinely bigger than the quota-aware number, i.e. in a
        // container; on bare metal there is nothing to discriminate.
        let ap = host_parallelism();
        if machine > ap {
            let g = FakeCgroup::new("e2e-fractional");
            g.put("cpu.max", &format!("{} 100000\n", ap * 100_000 + 20_000)); // ap + 0.2 vCPU
            assert_eq!(
                effective_cpu_quota_at(&g.0).threads(),
                ap + 1,
                "the quota ceil was re-floored against available_parallelism()"
            );
        }
    }

    #[test]
    fn the_clamp_still_bounds_an_impossible_quota() {
        // The clamp is wanted, it just has to be against the MACHINE. A quota
        // bigger than the machine, or the u128-saturating one, is capped.
        assert_eq!(decide_budget(None, Some(1000), 128), CpuBudget::CgroupQuota(128));
        assert_eq!(decide_budget(None, Some(usize::MAX), 64), CpuBudget::CgroupQuota(64));
        // No quota => host parallelism, unclamped by anything else.
        assert_eq!(decide_budget(None, None, 22), CpuBudget::HostParallelism(22));
        // Never zero, whatever the inputs.
        assert_eq!(decide_budget(None, None, 0).threads(), 1);
        assert_eq!(decide_budget(None, Some(8), 0).threads(), 1);
    }

    #[test]
    fn the_operator_always_wins() {
        assert_eq!(decide_budget(Some(3), Some(28), 128), CpuBudget::EnvOverride(3));
        // Even above the host: an explicit pin is never second-guessed.
        assert_eq!(decide_budget(Some(256), Some(28), 128), CpuBudget::EnvOverride(256));
        // A zero/absent override falls through to the quota.
        assert_eq!(decide_budget(Some(0), Some(28), 128), CpuBudget::CgroupQuota(28));
    }

    /// The S-class census must stay a census: every knob whose wrong setting
    /// changes WHAT IS PROVEN, and no duplicates. Cheap guard against someone
    /// adding an S-class env var to a bench without adding it here — which is
    /// the state the whole repo was in until 2026-08-03.
    #[test]
    fn the_s_class_census_is_well_formed_and_gets_recorded() {
        let mut seen = std::collections::HashSet::new();
        for k in S_CLASS_VARS {
            assert!(k.starts_with("ZKML_"), "{k} is not a ZKML_ var");
            assert!(seen.insert(*k), "{k} listed twice");
        }
        // The knobs the sweep specifically found UNRECORDED in the m0v6 logs.
        for k in [
            "ZKML_ATTN_BATCH",
            "ZKML_LOGUP_CAST",
            "ZKML_COMMITTED_LOGIT_ROW",
            "ZKML_COMMITTED_ROWSCALE",
            "ZKML_REQUANT_ITERS",
            "ZKML_OZAKI",
            "ZKML_OZAKI_GRAD",
            "ZKML_OZAKI_GPU",
            "ZKML_INFERENCE_FOLD_HEAD",
            "ZKML_BATCH",
            "ZKML_BATCH_REVEAL",
            "ZKML_OPERAND_GROUPS",
            "ZKML_TIMING_ONLY",
        ] {
            assert!(seen.contains(k), "{k} was an UNRECORDED S-class var and must be in the census");
        }
        // …and the two the 2026-08-27 sweep found in the census with NO READER,
        // now pinned ABSENT. This list used to hold both, so deleting them from
        // `S_CLASS_VARS` would otherwise be a silent weakening of the gate that
        // found them — the reason is in `S_CLASS_VARS`.
        for k in ["ZKML_GKR_MLP", "ZKML_REQUANT_ONLY"] {
            assert!(
                !seen.contains(k),
                "{k} is back in the S-class census, but the code it selected was DELETED \
                 (`src/gkr.rs`, and `legacy_prove_matrix` in `ac9f989`). If a reader has been \
                 restored, restore it in the same commit and delete this pin; otherwise the \
                 census is recording a setting that cannot have had an effect."
            );
        }
        // Both spellings of the doubly-named shape knobs, so a shape set for
        // one bench and ignored by another is visible in the log.
        for (a, b) in [
            ("ZKML_D_MODEL_VARS", "ZKML_DM_VARS"),
            ("ZKML_D_FF_VARS", "ZKML_FF_VARS"),
            ("ZKML_HEAD_VARS", "ZKML_D_HEAD_VARS"),
        ] {
            assert!(seen.contains(a) && seen.contains(b), "both spellings of {a}/{b} must be recorded");
        }
        // And it actually prints, unset vars included.
        print_zkml_env();
    }

    /// **THE S-CLASS BLOCK REPORTS WHAT THE RUN ACTUALLY PROVED**, including the
    /// values a profile supplied. RED TEAM 2026-09-16: it printed `<unset>` for
    /// every flag a private profile turns on.
    #[test]
    fn a_profile_supplied_flag_is_not_reported_as_unset() {
        use zkml_verifier::profile::Profile;
        let line = profile_supplied(Profile::PrivateWeights, "ZKML_COMMITTED_CAST")
            .expect("`private-weights` sets the committed cast");
        assert!(line.starts_with('2'), "the EFFECTIVE value comes first: {line}");
        assert!(
            line.contains("ZKML_PRIVACY_PROFILE=private-weights"),
            "…and says where it came from, so it is not mistaken for a typed value: {line}"
        );
        // `open` supplies nothing, so nothing is annotated and the block is
        // byte-identical to what it always printed.
        for k in Profile::bundle_vars() {
            assert_eq!(profile_supplied(Profile::Open, k), None, "{k}");
        }
    }

    /// Every `ZKML_[A-Z0-9_]+` token in `text`, wildcard/prose forms dropped.
    fn zkml_names_in(text: &str) -> Vec<&str> {
        let b = text.as_bytes();
        let (mut out, mut i) = (Vec::new(), 0usize);
        while let Some(p) = text[i..].find("ZKML_") {
            let s = i + p;
            let mut e = s + 5;
            while e < b.len() && (b[e].is_ascii_uppercase() || b[e].is_ascii_digit() || b[e] == b'_') {
                e += 1;
            }
            // `ZKML_*` / `ZKML_OZAKI*` in prose leave a bare or trailing-`_`
            // stem, which is not a name; a preceding ident char means we are
            // inside a LONGER token and already counted it.
            let name = text[s..e].trim_end_matches('_');
            let glued = s > 0 && (b[s - 1].is_ascii_alphanumeric() || b[s - 1] == b'_');
            if name.len() > 5 && !glued {
                out.push(name);
            }
            i = e.max(s + 5);
        }
        out
    }

    /// Recursive, extension-filtered. `tcb_scan::rust_files` is the same walk
    /// pinned to `.rs`; docs and the python native harness are neither.
    fn files_with_ext(dir: &Path, exts: &[&str]) -> Vec<PathBuf> {
        let (mut out, mut stack) = (Vec::new(), vec![dir.to_path_buf()]);
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| exts.contains(&x)) {
                    out.push(p);
                }
            }
        }
        out.sort();
        out
    }

    /// Every `ZKML_*` name a source file actually READS: a *quoted* `"ZKML_X"`
    /// literal in `.rs` / `.py` (the native harness) / `.cu` / `build.rs`.
    ///
    /// Two kinds of line are skipped, because both are censuses of names rather
    /// than readers of them and a census must not vouch for its own entries:
    /// a bare list entry (`"ZKML_X",`, `("ZKML_X", "ZKML_Y"),`) and a doc
    /// comment (`///` / `//!`), which is where this module's own prose spells
    /// the metavariable `"ZKML_X"`. `runtime.rs` itself is skipped whole, for
    /// the same reason and one worse: a test asserting a knob is ABSENT names
    /// it in a `for k in [...]` line that no line-shape rule can tell from a
    /// read.
    fn zkml_names_read_in_source(root: &Path) -> std::collections::HashSet<String> {
        let mut read = std::collections::HashSet::new();
        let mut src_files = vec![root.join("build.rs")];
        for d in ["src", "examples", "tests", "python", "cuda", "../verifier/zkml-reduction/src", "../verifier/zkml-reduction/tests"] {
            src_files.extend(files_with_ext(&root.join(d), &["rs", "py", "cu", "cuh"]));
        }
        let census = root.join("../verifier/zkml-reduction/src/runtime.rs");
        for f in src_files.iter().filter(|f| **f != census) {
            let Ok(text) = std::fs::read_to_string(f) else { continue };
            for line in text.lines() {
                let t = line.trim();
                if t.starts_with('"') || t.starts_with("(\"") || t.starts_with("///") || t.starts_with("//!") {
                    continue;
                }
                for n in zkml_names_in(line) {
                    if line.contains(&format!("\"{n}\"")) {
                        read.insert(n.to_string());
                    }
                }
            }
        }
        assert!(read.len() > 50, "the read-scan found only {} names — it did not run", read.len());
        read
    }

    /// **A RUNBOOK STANZA MAY NOT NAME A KNOB NOTHING READS.**
    ///
    /// `BOX_RUNBOOK_V2` carried an A/B over `ZKML_ABSORB_BLOCK` for weeks while
    /// the variable did not exist, so the box could not have run it; and the two
    /// spellings of the shape knobs have sent a box session to a toy shape more
    /// than once. Both are the same accounting failure — a doc naming an
    /// interface the code does not offer — so the fix is accounting, in-suite,
    /// in both profiles, with an allowlist that carries reasons.
    ///
    /// **READ** means a *quoted* `"ZKML_X"` literal in a source file (`.rs`,
    /// `.py` for the native harness, `.cu`, `build.rs`), excluding lines that
    /// merely LIST names — [`S_CLASS_VARS`] and [`DOC_ONLY_ENV_VARS`] are
    /// censuses of names, not readers of them, and a census must not be able to
    /// vouch for its own entries.
    #[test]
    fn env_var_names_in_docs_are_read_by_something() {
        let root = crate::tcb_scan::prover_crate().dir;
        let read = zkml_names_read_in_source(&root);

        // LIVE docs only. `docs/archive/` and `bench_logs/` are HISTORY and are
        // supposed to name retired knobs; holding them to the current tree
        // would force edits to the record.
        let mut doc_files: Vec<PathBuf> = files_with_ext(&root, &["md"])
            .into_iter()
            .filter(|p| p.parent() == Some(root.as_path()))
            .collect();
        doc_files.extend(files_with_ext(&root.join("perf_log"), &["md"]));
        for d in ["src", "examples", "tests", "../verifier/zkml-reduction/src", "../verifier/zkml-reduction/tests"] {
            doc_files.extend(files_with_ext(&root.join(d), &["rs"]));
        }
        let mut orphans: Vec<(String, String)> = Vec::new();
        for f in &doc_files {
            let Ok(text) = std::fs::read_to_string(f) else { continue };
            for n in zkml_names_in(&text) {
                if !read.contains(n) && !DOC_ONLY_ENV_VARS.iter().any(|(k, _)| *k == n) {
                    orphans.push((n.to_string(), f.strip_prefix(&root).unwrap_or(f).display().to_string()));
                }
            }
        }
        // **…AND THE ALLOWLIST MAY NOT GO STALE**, which is the other direction
        // and is the one that actually happened. RED TEAM 2026-09-16: both
        // `ZKML_COMMITTED_ROWSCALE` and `ZKML_PRIVATE_PROMPT` carried the entry
        // "IN FLIGHT on another branch … DELETE THIS ENTRY in the same commit as
        // its reader" for a day AFTER their readers landed — so an S-class
        // privacy knob sat in the census's "no source reads this" list while
        // both sides read it. Nothing could catch that, because an allowlist
        // only ever loosens a gate. This is the clause that catches it.
        let stale: Vec<&str> = DOC_ONLY_ENV_VARS
            .iter()
            .map(|(k, _)| *k)
            .filter(|k| read.contains(*k))
            .collect();
        assert!(
            stale.is_empty(),
            "`DOC_ONLY_ENV_VARS` says NO SOURCE READS these, and a source does: {stale:?}. The \
             entry's own text is the instruction — delete it in the same commit as the reader — \
             and until it is deleted the knob is exempt from the gate that says a documented \
             knob must be built.",
        );
        orphans.sort();
        orphans.dedup();
        assert!(
            orphans.is_empty(),
            "A LIVE DOC NAMES A `ZKML_*` KNOB NO SOURCE FILE READS:\n{}\n\nEither the knob was \
             never built (the doc is asking the box to run something it cannot — delete or build \
             it), or it was deleted and the doc is stale, or the mention is deliberate — in which \
             case add it to `runtime::DOC_ONLY_ENV_VARS` WITH A REASON.",
            orphans.iter().map(|(n, f)| format!("  {n}  ({f})")).collect::<Vec<_>>().join("\n")
        );
    }

    // ---- the three-class census: every knob is S, C, or `.` WITH A REASON ---

    // Reasons shared by a whole family. A family reason is still a reason, and
    // one sentence read once beats forty copies nobody reads.
    const PROBE: &str = "read only by a standalone probe/microbenchmark that measures one \
                         primitive in isolation; nothing it prints is a whole-model result and \
                         no result sheet quotes it.";
    const TRACE: &str = "diagnostic printing only — it feeds no value, no transcript byte and no \
                         dispatch decision. Appears in the `.` block when set.";
    const CHILD: &str = "set by a test on a re-exec'd CHILD process, never by hand; a run with it \
                         set is that test, not a measurement.";
    const COSTONLY: &str = "cost-only knob: the same statement and the same proof bytes, only time and device memory \
             move, so by definition it is C-class; it sits here until `C_CLASS_VARS` (non-test \
             code) takes it, which needs its own commit.";
    const BUILT: &str = "not an input: `build.rs` EMITS it as a `rustc-env`, and the code reads it \
                         back with `env!` at compile time. Setting it in a shell does nothing.";
    const NATIVE: &str = "read by the PYTHON native-baseline harness under `python/`, a separate \
                          process the prover binary never launches. It shapes the DENOMINATOR run, \
                          not this one; the knob that carries its answer across is the C-class \
                          `ZKML_NATIVE_MS` / `ZKML_NATIVE_BF16_MS`.";

    /// **THE `.` CLASS, WITH REASONS.** Every `ZKML_*` a source file reads that
    /// is deliberately neither [`S_CLASS_VARS`] nor [`C_CLASS_VARS`] — i.e. it
    /// is printed in the env block only when it is actually set, because an
    /// unset one is not load-bearing.
    ///
    /// Guarded by `every_zkml_knob_read_by_source_is_classified`, in both
    /// directions: a new knob that is on no list fails, and an entry here whose
    /// reader has been deleted fails too.
    #[cfg(test)]
    const DOT_CLASS_VARS: &[(&str, &str)] = &[
        (
            "ZKML_TEST_ABORT_AT",
            "read only in a `seed_probe` build (T-SEED-3): it panics or fails at 1 named point so the \
             seed wipe on abort is tested; the run writes no proof and is that test, never a measurement.",
        ),
        (
            "ZKML_TEST_PARTS_OFF",
            "read only in a `test-support` verifier build (task 1b): turns parts of the v4 private path \
             off so the activation-class refusal is tested on the composed file route; it only adds \
             refusals, and run_row refuses a test-support verifier, so no row of record reads it.",
        ),
        (
            "ZKML_LEAK_GATE_SEED",
            "read only in a `leak_gate_seed` build (D-14S (b), CC-42): a known mask seed so the same-seed \
             leak gate can compare two proofs; run_row refuses that feature (status leak_gate_seed_build), \
             so no row of record reads it. A test-build env, never a row knob.",
        ),
        (
            "ZKML_TEST_SEED_HEX",
            "read only in a `c2p_test_seed` build (T-SEED-4 scan): a known seed for the scanner; \
             run_row refuses that feature, so no row of record or shipping build reads it.",
        ),
        (
            "ZKML_TEST_MASK_FLIP",
            "read only in a `c2p_test_seed` build: it xors 1 bit of word 0 of each device mask \
             buffer, the control that must break the Dev-vs-Host proof byte equality; run_row \
             refuses that feature, so no row of record or shipping build reads it.",
        ),
        (
            "ZKML_1TO1_TEST_REFUSE",
            "read only by a `gk_test` build of the prover: it forces one residency refusal, so \
             the run exits non-zero and writes no proof. It never changes a value, and a run it \
             did not end is the same run.",
        ),
        (
            "ZKML_P2GPU_REFUSE_B1",
            "test knob: =1 makes the form B1 consume of the device cast path refuse, so the run aborts by name \
             and writes no proof. It never changes a value of a run that finishes.",
        ),
        (
            "ZKML_SKEL_MUT7",
            "read only by a `test-support` verifier build (the F-ML7 kill twin runs 1 layer's P4 \
             on another layer's chain); a build of record has no reader, so a run with it set is \
             that test, not a measurement.",
        ),
        (
            "ZKML_SKEL_KILL",
            "read only by a `test-support` verifier build (a kill check turns 1 named site off); a \
             build of record has no reader, so a run with it set is that test, not a measurement.",
        ),
        ("ZKML_1TO1_TRACE", TRACE),
        (
            "ZKML_C2P_SLOTS",
            "=0 selects the host cell array path of the C2' main commit instead of the slot path; \
             both commit the same cells (same root), so a run it changes is the same proof.",
        ),
        (
            "ZKML_TOY_PIN",
            "read only by a `toy_pin` test-support build (the synthetic fixture takes a toy row 6); \
             a build of record has no reader.",
        ),
        (
            "ZKML_V4_WRITE_UNVERIFIED",
            "debug only: =1 writes a version-4 file although the in-process check says not verified. \
             Default refuses. A run with it set is never a row of record.",
        ),
        ("ZKML_AK3_DEVTX", COSTONLY),
        ("ZKML_PORTDEV", COSTONLY),
        ("ZKML_SCRUBW", COSTONLY),
        ("ZKML_AK3_POOL", COSTONLY),
        ("ZKML_C2P_REDO", COSTONLY),
        ("ZKML_C2P_DCACHE", COSTONLY),
        ("ZKML_AK3_POOL_GIB", COSTONLY),
        ("ZKML_AK3_POOL_MIB", COSTONLY),
        ("ZKML_AK3_POOL_SUM_MIB", COSTONLY),
        ("ZKML_AK3_POOL_WORK_MIB", COSTONLY),
        ("ZKML_C4_HOST_GIB", COSTONLY),
        ("ZKML_C4_KEEP", COSTONLY),
        ("ZKML_C4_MEM", TRACE),
        ("ZKML_C4_MEM_MS", TRACE),
        ("ZKML_SELFCHECK", "latency only: `oop` skips the prover's in-process self-check, no proof byte changes; the caller must run an out-of-process verify of the same tree; a timed row of record runs with `oop`, labelled, and needs that same-tree out-of-process verify."),
        ("ZKML_SKEL_KILL", "test builds only: turns one verifier site off so a forgery test can show that the site catches it; a production build never reads it."),
        ("ZKML_E1FT_NVCC", BUILT),
        ("ZKML_E1FT_NVCC_BIN", BUILT),
        (
            "ZKML_E1FT_PTXAS_O",
            "a build-time option read by `build.rs` for the E1 FT kernel (and emitted back as a \
             `rustc-env`); it fixes the build, not a run, and the binary manifest records it.",
        ),
        ("ZKML_E1_FT", COSTONLY),
        ("ZKML_E1FT_EQDEV", COSTONLY),
        ("ZKML_BENCH_THREADS", PROBE),
        ("ZKML_ACC_REPS", PROBE),
        ("ZKML_ACC_SEQ", PROBE),
        ("ZKML_BATCH_PROFILE", TRACE),
        ("ZKML_BATCH_REVEAL_PROBE", PROBE),
        ("ZKML_CAST_CENSUS", TRACE),
        ("ZKML_CAST_HIST", TRACE),
        ("ZKML_CERT_COL_VARS", PROBE),
        ("ZKML_CERT_ITERS", PROBE),
        ("ZKML_CERT_ROW_VARS", PROBE),
        ("ZKML_COMMIT_REPS", PROBE),
        ("ZKML_PROBE_MAX_NV", PROBE),
        ("ZKML_CUDA_ARCH_BUILT", BUILT),
        ("ZKML_CUDA_KERNELS_BUILT", BUILT),
        ("ZKML_EXP_TRACE", TRACE),
        ("ZKML_FAITHFUL_TRACE", TRACE),
        ("ZKML_FC_FOLDONLY", PROBE),
        ("ZKML_FC_QUICK", PROBE),
        ("ZKML_FRAC_PROBE", TRACE),
        ("ZKML_FRAC_TRACE", TRACE),
        ("ZKML_FWD_ONLY", NATIVE),
        ("ZKML_GEMM_GATE_PARTIAL_CHILD", CHILD),
        (
            "ZKML_GRAD_CAP",
            "the gradient headroom instrument. `report` warns and `strict` PANICS, so it can end a \
             run — but it never changes a value, and a run it did not end is the same run.",
        ),
        ("ZKML_HEAD_SCALE_DEBUG", TRACE),
        ("ZKML_LIGERO_T", PROBE),
        ("ZKML_M1_NO_EDGE_CACHE", NATIVE),
        ("ZKML_MEASURE_CALIB", PROBE),
        ("ZKML_MEASURE_COMMIT", PROBE),
        ("ZKML_MEASURE_NVARS", PROBE),
        ("ZKML_NATIVE_DTYPE", NATIVE),
        ("ZKML_NL", NATIVE),
        ("ZKML_PAD_VOCAB", NATIVE),
        ("ZKML_PROBE_BIG", PROBE),
        ("ZKML_PROBE_ELEM_VARS", PROBE),
        ("ZKML_PROBE_FRAC", PROBE),
        ("ZKML_PROBE_MAX_VARS", PROBE),
        ("ZKML_PROBE_NKV", PROBE),
        ("ZKML_PROBE_NQ", PROBE),
        ("ZKML_PROBE_REPS", PROBE),
        ("ZKML_PROBE_S1", PROBE),
        ("ZKML_PROBE_S2", PROBE),
        ("ZKML_PROBE_SEQ_VARS", PROBE),
        ("ZKML_PROBE_SIZES", PROBE),
        ("ZKML_PROBE_T", PROBE),
        ("ZKML_PROBE_THREADS", PROBE),
        ("ZKML_PROBE_VARS", PROBE),
        ("ZKML_REDTEAM_GEMM_CHILD", CHILD),
        (
            "ZKML_REQUIRE_AVX512",
            "read only by the `simd_dot` unit test: on a CPU with no avx512f it turns the skip of the AVX-512 arm into a \
             FAILURE (the step of a box that has the silicon). It feeds no value, no check and no binary.",
        ),
        ("ZKML_RHO_FRAC", PROBE),
        ("ZKML_RHO_PROVE_REPS", PROBE),
        ("ZKML_RSQRT_TRACE", TRACE),
        (
            "ZKML_RUN_WALL_IS_EXPECTED",
            "acknowledges a mantissa-ceiling wall that has already been printed, so the training \
             binary exits 0 instead of non-zero. It changes an EXIT CODE and nothing else.",
        ),
        ("ZKML_SPINE_BIG", PROBE),
        ("ZKML_V13_CENSUS", TRACE),
        ("ZKML_WEXP_DELTA_CENSUS", TRACE),
    ];

    /// **EVERY KNOB IS CLASSIFIED, OR THE BLOCK IS NOT A CENSUS.**
    ///
    /// `ZKML_LAZY_MIRROR` gates 267.1 s of host GEMM — 17.9% of prove+witness in
    /// `logs/seq4096_gpu/L11.log` — and was in NO class, so it did not print,
    /// so the log could not say whether its seconds were comparable to the next
    /// run's. `ZKML_CKPT` was in the `.` class and produced two RSS laws that
    /// looked contradictory. Neither is a knob problem; both are census
    /// problems, so the fix is a census that cannot silently gain a member.
    ///
    /// Three legal answers per knob and no fourth: `S`, `C`, or `.` with a
    /// written reason. Also checked in reverse — a list entry whose reader has
    /// been deleted is a census recording a setting that cannot have an effect,
    /// which is what removed `ZKML_GKR_MLP` from `S_CLASS_VARS` in the first
    /// place.
    #[test]
    fn every_zkml_knob_read_by_source_is_classified() {
        let root = crate::tcb_scan::prover_crate().dir;
        let read = zkml_names_read_in_source(&root);

        let mut unclassified: Vec<&str> = read
            .iter()
            .map(|s| s.as_str())
            .filter(|n| {
                !S_CLASS_VARS.contains(n)
                    && !C_CLASS_VARS.contains(n)
                    && !DOT_CLASS_VARS.iter().any(|(k, _)| k == n)
            })
            .collect();
        unclassified.sort();
        assert!(
            unclassified.is_empty(),
            "A `ZKML_*` KNOB IS READ BY SOURCE BUT IS IN NO CLASS:\n{}\n\nThe env block \
             `runtime::print_zkml_env` prints S and C even when UNSET and `.` only when set, so \
             an unclassified knob is one a result sheet cannot account for. Put each name in \
             exactly one of:\n  * `S_CLASS_VARS` — a wrong setting changes WHAT IS PROVEN;\n  \
             * `C_CLASS_VARS` — changes COST only, so a run with it set is NOT comparable to a \
             run without it;\n  * `DOT_CLASS_VARS` — neither, WITH A REASON (reuse `PROBE` / \
             `TRACE` / `CHILD` / `BUILT` / `NATIVE` if one fits).\nAdd the row to FLAGS.md in the \
             same commit if it lands in S or C. If you are unsure between S and C, it is S: \
             over-recording costs a log line, under-recording costs a retraction.",
            unclassified.iter().map(|n| format!("  {n}")).collect::<Vec<_>>().join("\n")
        );

        let mut stale: Vec<&str> = S_CLASS_VARS
            .iter()
            .chain(C_CLASS_VARS.iter())
            .copied()
            .chain(DOT_CLASS_VARS.iter().map(|(k, _)| *k))
            .filter(|n| !read.contains(*n))
            .collect();
        stale.sort();
        assert!(
            stale.is_empty(),
            "A CLASSIFIED `ZKML_*` KNOB HAS NO READER LEFT:\n{}\n\nThe reader was deleted and the \
             census was not. Printing it claims a setting was recorded when no setting could have \
             had an effect. Delete the entry in the same commit as the reader — and if the name \
             must survive in prose, `DOC_ONLY_ENV_VARS` is where a deliberate mention goes.",
            stale.iter().map(|n| format!("  {n}")).collect::<Vec<_>>().join("\n")
        );

        // No knob in two classes: the block would print it twice and the reader
        // would have two answers to one question.
        for n in S_CLASS_VARS {
            assert!(!C_CLASS_VARS.contains(n), "{n} is both S-class and C-class");
            assert!(!DOT_CLASS_VARS.iter().any(|(k, _)| k == n), "{n} is both S-class and `.`-class");
        }
        for n in C_CLASS_VARS {
            assert!(!DOT_CLASS_VARS.iter().any(|(k, _)| k == n), "{n} is both C-class and `.`-class");
        }
    }

    /// **A PRESENCE-ONLY READ MUST BE REGISTERED, SO THE BLOCK CAN WARN.**
    ///
    /// `ZKML_LAZY_MIRROR=0` turns lazy mirroring ON. An A/B written the obvious
    /// way — `=0` against `=1` — is therefore two identical arms wearing two
    /// different labels, and the log looks like a real comparison. The only
    /// place that can be caught in time is the run's own env block, which
    /// renders `[presence-only: …]` straight from [`PRESENCE_ONLY_FLAGS`]. This
    /// gate is what keeps that table equal to the code, in both directions.
    ///
    /// The shape is `var[_os]("ZKML_X")` immediately followed by `.is_some()`,
    /// `.is_none()`, `.is_ok()` or `.is_err()` — all four discard the value.
    /// `.is_some_and(|v| v != "0")` reads it and is correctly not matched.
    #[test]
    fn a_presence_only_read_is_registered_in_the_table() {
        let root = crate::tcb_scan::prover_crate().dir;
        let mut src_files = vec![root.join("build.rs")];
        for d in ["src", "examples", "tests", "../verifier/zkml-reduction/src", "../verifier/zkml-reduction/tests"] {
            src_files.extend(files_with_ext(&root.join(d), &["rs"]));
        }
        let mut found: Vec<(String, String)> = Vec::new();
        for f in &src_files {
            let Ok(text) = std::fs::read_to_string(f) else { continue };
            for (ln, line) in text.lines().enumerate() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for n in zkml_names_in(line) {
                    let Some((_, after)) = line.split_once(&format!("\"{n}\")")) else { continue };
                    if [".is_some()", ".is_none()", ".is_ok()", ".is_err()"].iter().any(|s| after.starts_with(s)) {
                        found.push((
                            n.to_string(),
                            format!("{}:{}", f.strip_prefix(&root).unwrap_or(f).display(), ln + 1),
                        ));
                    }
                }
            }
        }
        // NON-VACUITY. This used to be `found.len() > 20`, which was honest while
        // 34 flags carried the idiom and became a false alarm the moment issue
        // #10 converted 31 of them — a SHRINKING count is the point of the fix.
        // Two checks that do not decay instead: the walk found files, and the
        // matcher still matches. The `unread` arm below is the other half — it
        // fails unless EVERY registry entry was located by this same scan.
        assert!(src_files.len() > 100, "the source walk found only {} files — it did not run", src_files.len());
        assert!(!found.is_empty(), "the presence-only matcher matched nothing — it did not run");

        let mut missing: Vec<String> = found
            .iter()
            .filter(|(n, _)| !PRESENCE_ONLY_FLAGS.contains(&n.as_str()))
            .map(|(n, at)| format!("  {n}  ({at})"))
            .collect();
        missing.sort();
        missing.dedup();
        assert!(
            missing.is_empty(),
            "A PRESENCE-ONLY `ZKML_*` READ IS NOT IN `PRESENCE_ONLY_FLAGS`:\n{}\n\nThat read \
             discards the VALUE, so `FLAG=0` turns it ON and an A/B over `0` vs `1` is two \
             identical arms. Add the name to `runtime::PRESENCE_ONLY_FLAGS` so the run's own env \
             block prints the `[presence-only: …]` warning next to it, and give it a row in \
             FLAGS.md — or, better, read the value (`is_some_and(|v| v != \"0\")`) and this gate \
             stops asking.",
            missing.join("\n")
        );

        let mut unread: Vec<&str> = PRESENCE_ONLY_FLAGS
            .iter()
            .copied()
            .filter(|n| !found.iter().any(|(f, _)| f == n))
            .collect();
        unread.sort();
        assert!(
            unread.is_empty(),
            "`PRESENCE_ONLY_FLAGS` NAMES A FLAG WITH NO PRESENCE-ONLY READ LEFT:\n{}\n\nEither \
             the read was fixed to honour its value — in which case delete the entry, and say so \
             in FLAGS.md — or the reader is gone. A stale warning teaches the reader to distrust \
             the block.",
            unread.iter().map(|n| format!("  {n}")).collect::<Vec<_>>().join("\n")
        );
    }

    /// A read of a masked-sumcheck atom knob counts as gated when the nearest `cfg` on
    /// its statement, or on the fn that holds it, turns on `stmt_dev` (not `not(..)`).
    fn msc_atoms_read_is_stmt_dev_gated(lines: &[&str], at: usize) -> bool {
        let dev_on = |l: &str| l.contains("feature = \"stmt_dev\"") && !l.contains("not(");
        let mut i = at;
        for _ in 0..12 {
            if i == 0 {
                return false;
            }
            i -= 1;
            let t = lines[i].trim_start();
            if t.starts_with("#[cfg(") {
                return dev_on(t);
            }
            if t.starts_with("pub fn ") || t.starts_with("fn ") {
                let mut j = i;
                while j > 0 {
                    j -= 1;
                    let a = lines[j].trim_start();
                    if !(a.starts_with("#[") || a.starts_with("///")) {
                        break;
                    }
                    if a.starts_with("#[cfg(") {
                        return dev_on(a);
                    }
                }
                return false;
            }
        }
        false
    }

    /// A source line that READS one of the two atom knobs: `var(` or `var_os(` on its
    /// full name. `set_var(` and `remove_var(` write the knob and are not reads.
    fn msc_atoms_line_is_read(t: &str) -> bool {
        if t.starts_with("//") {
            return false;
        }
        let names = t.contains("\"ZKML_MSC_ATOMS_FORCE0\"")
            || t.contains("\"ZKML_MSC_ATOMS_ZERO_SITES\"")
            || t.contains("\"ZKML_MSC_EFFS_HOST\"");
        let write = t.contains("set_var(") || t.contains("remove_var(");
        names && !write && (t.contains("var(") || t.contains("var_os("))
    }

    /// **THE MASKED-SUMCHECK ATOM KNOBS ARE READ UNDER `stmt_dev` ONLY.**
    ///
    /// `ZKML_MSC_ATOMS_FORCE0` and `ZKML_MSC_ATOMS_ZERO_SITES` are S-class: a wrong
    /// setting changes WHAT IS PROVEN (it zeroes the atom term of a masked sumcheck).
    /// A build without `stmt_dev` must never read them, so an env var cannot change
    /// the proof of a record build. Every read in `src/` is checked for a `stmt_dev`
    /// cfg on its statement or its fn; a read that loses the gate fails here.
    #[test]
    fn the_msc_atoms_knobs_are_read_only_under_stmt_dev() {
        // Control: the checker accepts a gated read and refuses an ungated one and a `not` one.
        let gated = ["#[cfg(feature = \"stmt_dev\")]", "if std::env::var_os(\"ZKML_MSC_ATOMS_FORCE0\").is_some() {"];
        let bare = ["let x = 1;", "if std::env::var_os(\"ZKML_MSC_ATOMS_FORCE0\").is_some() {"];
        let neg = ["#[cfg(not(feature = \"stmt_dev\"))]", "if std::env::var_os(\"ZKML_MSC_ATOMS_FORCE0\").is_some() {"];
        assert!(msc_atoms_read_is_stmt_dev_gated(&gated, 1), "control: a gated read must pass");
        assert!(!msc_atoms_read_is_stmt_dev_gated(&bare, 1), "control: an ungated read must fail");
        assert!(!msc_atoms_read_is_stmt_dev_gated(&neg, 1), "control: a not(stmt_dev) read must fail");
        // Control: a read line is seen, a write line (test code sets the knob) is not.
        let rd = "if std::env::var_os(\"ZKML_MSC_ATOMS_FORCE0\").is_some() {";
        let rd2 = "let l = std::env::var(\"ZKML_MSC_ATOMS_ZERO_SITES\");";
        let wr = "std::env::set_var(\"ZKML_MSC_ATOMS_FORCE0\", \"1\");";
        let rm = "std::env::remove_var(\"ZKML_MSC_ATOMS_ZERO_SITES\");";
        assert!(msc_atoms_line_is_read(rd) && msc_atoms_line_is_read(rd2), "control: a read line must be seen");
        assert!(!msc_atoms_line_is_read(wr) && !msc_atoms_line_is_read(rm), "control: a write line is no read");
        // Control: a planted ungated read in a fixture file is still flagged end to end.
        let planted = ["fn f() {", rd, "}"];
        let seen: Vec<usize> = (0..planted.len()).filter(|&i| msc_atoms_line_is_read(planted[i].trim_start())).collect();
        assert_eq!(seen, vec![1], "control: the planted read is matched");
        assert!(!msc_atoms_read_is_stmt_dev_gated(&planted, 1), "control: the planted read has no gate");

        let root = crate::tcb_scan::prover_crate().dir;
        let mut files = files_with_ext(&root.join("src"), &["rs"]);
        files.extend(files_with_ext(&root.join("../verifier/zkml-reduction/src"), &["rs"]));
        let (mut reads, mut bad) = (0usize, Vec::new());
        for f in &files {
            if f.ends_with("../verifier/zkml-reduction/src/runtime.rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(f) else { continue };
            let lines: Vec<&str> = text.lines().collect();
            for (ln, line) in lines.iter().enumerate() {
                let t = line.trim_start();
                if !msc_atoms_line_is_read(t) {
                    continue;
                }
                reads += 1;
                if !msc_atoms_read_is_stmt_dev_gated(&lines, ln) {
                    bad.push(format!("  {}:{}", f.strip_prefix(&root).unwrap_or(f).display(), ln + 1));
                }
            }
        }
        assert!(files.len() > 100, "the source walk found only {} files: it did not run", files.len());
        assert!(reads >= 4, "found {reads} reads of the atom knobs, expected at least 4: the matcher did not run");
        assert!(bad.is_empty(), "A masked-sumcheck atom knob is read with no stmt_dev gate:\n{}", bad.join("\n"));
    }

    /// **`FLAG=0` IS OFF AND `FLAG=1` IS ON — MEASURED, IN A CHILD PROCESS.**
    ///
    /// This is the gate for issue #10. It cannot be written in-process: the
    /// answer is a function of the environment the process STARTED with, and
    /// `profile::enabled()` caches its answer in a static on first call, so a
    /// `set_var` in one test would be read by another. Same re-exec shape as
    /// `matmul::tests::blocked_gemm_is_byte_identical_to_the_unblocked_loop`.
    ///
    /// Two flags, chosen deliberately:
    ///
    /// * `ZKML_LAZY_MIRROR` — the headline. `=0` used to turn lazy mirroring ON,
    ///   which cost a whole A/B and put an `env -u` workaround in the box script.
    /// * `ZKML_PROFILE` — the DUAL-IDIOM one. It was `== "1"` in `profile.rs` and
    ///   `var_os(..).is_some()` in three benches, so `ZKML_PROFILE=0` enabled the
    ///   eprintln traces and not the profiler. The `profile::enabled()` assert
    ///   below is what pins the two halves together; drop it and the split can
    ///   come back without a failing test.
    ///
    /// The expectation travels in a NON-`ZKML_` variable on purpose: the census
    /// scan in this module skips this file, so a `ZKML_*` child knob declared
    /// here would read as a classified name with no reader and fail
    /// `every_zkml_knob_read_by_source_is_classified` in its stale direction.
    #[test]
    fn a_zero_valued_flag_is_off_and_a_set_one_is_on() {
        const EXPECT: &str = "FLAG_POLARITY_EXPECT_CHILD_ARM";
        if let Ok(want) = std::env::var(EXPECT) {
            let want = want == "on";
            assert_eq!(flag("ZKML_LAZY_MIRROR"), want, "runtime::flag(ZKML_LAZY_MIRROR)");
            assert_eq!(flag("ZKML_PROFILE"), want, "runtime::flag(ZKML_PROFILE)");
            assert_eq!(
                crate::profile::enabled(),
                want,
                "profile::enabled() must agree with runtime::flag — that disagreement IS the \
                 ZKML_PROFILE dual-idiom bug"
            );
            return;
        }

        // `None` = unset. The empty string is OFF because `FLAG=` is what a shell
        // writes for "no value", and reading that as ON is the same trap one
        // character shorter.
        for (value, want) in
            [(None, "off"), (Some("0"), "off"), (Some(""), "off"), (Some("1"), "on"), (Some("yes"), "on")]
        {
            let mut cmd = std::process::Command::new(
                std::env::current_exe().expect("test binary path"),
            );
            cmd.args([
                "--exact",
                "runtime::tests::a_zero_valued_flag_is_off_and_a_set_one_is_on",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(EXPECT, want);
            match value {
                Some(v) => {
                    cmd.env("ZKML_LAZY_MIRROR", v).env("ZKML_PROFILE", v);
                }
                None => {
                    cmd.env_remove("ZKML_LAZY_MIRROR").env_remove("ZKML_PROFILE");
                }
            }
            let out = cmd.output().expect("re-exec the test binary");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success(),
                "value {value:?} should be {want}\n--- stdout ---\n{stdout}\n--- stderr ---\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            // NON-VACUITY: a renamed test would filter to 0 cases and exit 0.
            assert!(stdout.contains("1 passed"), "the child ran no test for {value:?}:\n{stdout}");
        }
    }

    /// The flags named by the `S` and `C` quoting-rule tables of `FLAGS.md`, as
    /// `(class, flag)` pairs taken from the FIRST cell of each table row.
    ///
    /// Anchored to the `## S …` and `## C …` headings on purpose. The file also
    /// carries a marker-legend table and prose that name flags — `FLAGS.md`
    /// names `ZKML_LAZY_MIRROR` twice in its incident list, 100 lines above its
    /// row — so a "some row mentions the name" match would accept a mention as
    /// a rule, and the legend table's rows would be read as flag rows. A
    /// heading rename breaks this scan, and that is the correct failure: the
    /// sections ARE the classes.
    ///
    /// Header and separator rows carry no backticked first cell and drop out.
    fn flags_md_rows(text: &str) -> Vec<(char, &str)> {
        let (mut out, mut class) = (Vec::new(), None);
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("## ") {
                class = match rest.split_whitespace().next() {
                    Some("S") => Some('S'),
                    Some("C") => Some('C'),
                    _ => None,
                };
            } else if let (Some(c), Some(row)) = (class, line.strip_prefix('|')) {
                let cell = row.split('|').next().unwrap_or("").trim();
                if let Some(n) = cell.strip_prefix('`').and_then(|s| s.strip_suffix('`')) {
                    out.push((c, n));
                }
            }
        }
        out
    }

    /// **A CLASSIFIED FLAG WITHOUT A QUOTING RULE IS A FLAG NOBODY CAN QUOTE.**
    ///
    /// The third leg. `every_zkml_knob_read_by_source_is_classified` gets a knob
    /// into a class and `a_presence_only_read_is_registered_in_the_table` gets
    /// its trap into the env block; neither opens `FLAGS.md`, so until this gate
    /// a flag could be classified, printed in every log, and still have no
    /// written rule saying what a run under it may be set beside. That is
    /// exactly the state `ZKML_LAZY_MIRROR` was in for incidents 1 and 2: the
    /// read discards the value, so `=0` turns it ON, and nowhere said so.
    ///
    /// Both directions, because a stale rule is the same defect as a missing
    /// one. The two arms are:
    ///
    /// * classification → row, including the SECTION: a flag listed under `S`
    ///   with only a `C` row is a wrong rule, not a missing one;
    /// * row → classification: a row for a name in neither list fails here.
    ///   The adjacent case — a row for a name that is classified but that no
    ///   source file reads any more — is already fatal twice over, in
    ///   `every_zkml_knob_read_by_source_is_classified`'s stale arm and in
    ///   `env_var_names_in_docs_are_read_by_something`, which scans `FLAGS.md`
    ///   as a live root-level doc. Re-scanning source here would be a second
    ///   copy of that answer.
    ///
    /// [`DOT_CLASS_VARS`] is deliberately NOT required to have rows: `FLAGS.md`
    /// says so under its `.` heading, and a gate must not contradict the
    /// document it guards.
    #[test]
    fn every_s_and_c_flag_has_a_row_in_flags_md() {
        let root = crate::tcb_scan::prover_crate().dir;
        let doc = root.join("FLAGS.md");
        let text = std::fs::read_to_string(&doc).expect("FLAGS.md must be readable");
        let rows = flags_md_rows(&text);
        assert!(
            rows.len() > 50,
            "the FLAGS.md row scan found only {} rows — it did not run, most likely because the \
             `## S …` / `## C …` headings were renamed. Fix the scan or the headings; do not \
             leave a gate that passes by finding nothing.",
            rows.len()
        );

        let mut wrong: Vec<String> = Vec::new();
        for (class, list) in [('S', S_CLASS_VARS), ('C', C_CLASS_VARS)] {
            for n in list {
                match rows.iter().find(|(_, r)| *r == *n).map(|(c, _)| *c) {
                    None => wrong.push(format!("  {n}  — MISSING: no row in either table; it belongs under `## {class}`")),
                    Some(got) if got != class => {
                        wrong.push(format!("  {n}  — WRONG SECTION: its row is under `## {got}`, but it is classified {class}"))
                    }
                    Some(_) => {}
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "A FLAG IS CLASSIFIED S OR C BUT HAS NO MATCHING ROW IN `FLAGS.md`:\n{}\n\nThe env \
             block prints S and C even when unset, so every one of them appears in every log — \
             and a reader who meets it there has nowhere to learn what it makes a run comparable \
             to. Add a row to `FLAGS.md` in this commit, in the section matching the class, \
             copying the shape of its neighbours: name, parsed as, default, what it changes, and \
             the QUOTING RULE, which is the cell the incidents were about. If the flag's read is \
             presence-only, say `=0` turns it ON.",
            wrong.join("\n")
        );

        let mut stale: Vec<String> = rows
            .iter()
            .filter(|(_, n)| !S_CLASS_VARS.contains(n) && !C_CLASS_VARS.contains(n))
            .map(|(c, n)| format!("  {n}  (row under `## {c}`)"))
            .collect();
        stale.sort();
        stale.dedup();
        assert!(
            stale.is_empty(),
            "`FLAGS.md` GIVES A QUOTING RULE FOR A FLAG THAT IS NOT CLASSIFIED S OR C:\n{}\n\nThe \
             flag was deleted or demoted and its rule outlived it, so the file now tells a reader \
             how to quote a knob the env block will never print. Delete the row in the same \
             commit as the classification — or, if the flag is still live, put it back in \
             `S_CLASS_VARS` or `C_CLASS_VARS`. `.`-class knobs get no row here on purpose.",
            stale.join("\n")
        );
    }

    /// **THE DEBT, PER FILE, AND IT ONLY GOES DOWN.**
    ///
    /// [`a_measured_byte_figure_in_a_live_doc_cites_its_source`] found **58
    /// blocks in 27 files** on its first run against a tree that had produced
    /// five denominator incidents in a day. That count IS the finding. It is too
    /// many to hand-source honestly — each one is somebody else's number and
    /// guessing its provenance would be the same failure again — and too few to
    /// justify narrowing the gate a second time (it was already narrowed once,
    /// from 334 figures to 258, by requiring the block to CLAIM a measurement).
    ///
    /// So the gate is a RATCHET rather than a clean bill: a new unsourced
    /// measured figure fails, an existing one does not. `42.17 GB` could not
    /// have landed — it would have pushed `REFERENCE_CONFIGURATION.md` and
    /// `zkml-reduction/src/proof_wire.rs` above their entries here.
    ///
    /// Counts, not line numbers, so ordinary edits do not churn it. Lowering an
    /// entry is the only legal direction and the test tells you when to; raising
    /// one is what the escape hatch is for, and the escape hatch has to be typed
    /// into the document where a reader will see it.
    const UNSOURCED_BASELINE: &[(&str, usize)] = &[
        ("FORWARD_ONLY.md", 5),
        ("GATE_DISCIPLINE.md", 1),
        ("HIDING_PCS_SPIKE.md", 8),
        ("MUTATION_LEDGER.md", 1),
        ("REFERENCE_CONFIGURATION.md", 6),
        ("RESIDENT_PROVER_ARCH.md", 2),
        ("STATUS.md", 6),
        ("TCB_SPLIT_MAP.md", 1),
        ("src/backend.rs", 1),
        ("src/gpu_dispatch.rs", 1),
        ("src/gpu_ntt.rs", 1),
        ("src/gpu_pipeline.rs", 2),
        ("src/hash_pcs.rs", 2),
        ("src/ozaki_int8.rs", 2),
        ("src/resident/mlp/sound.rs", 1),
        ("src/resident/model/train_sound.rs", 1),
        // Re-keyed by the #54 test split: one of the two blocks moved with the tests.
        ("src/resident/model/train_sound/tests.rs", 1),
        ("src/stark/model/backward_ext.rs", 1),
        ("src/sumcheck_ext.rs", 1),
        ("../verifier/zkml-reduction/src/reveal_record.rs", 1),
        ("../verifier/zkml-reduction/src/scale.rs", 1),
        ("../verifier/zkml-reduction/src/sumcheck_ext.rs", 1),
        ("../verifier/zkml-reduction/src/transcript.rs", 3),
        ("../verifier/zkml-verifier/src/sound_inference.rs", 2),
        ("../verifier/zkml-verifier/src/wire.rs", 1),
    ];

    /// The adjacency unit for
    /// [`a_measured_byte_figure_in_a_live_doc_cites_its_source`]: a markdown
    /// TABLE ROW is its own block, everything else is the blank-line-delimited
    /// paragraph. For a `.rs` file the text is first reduced to its doc comments
    /// (`//!` and `///` alike — the `42.17` incident was in a `///`, so scoping
    /// to module docs would have missed it), with a blank doc line as the break.
    /// Returns `(1-based line, block text)`.
    fn doc_blocks(text: &str, rust: bool) -> Vec<(usize, String)> {
        fn flush(out: &mut Vec<(usize, String)>, cur: &mut Vec<&str>, start: usize) {
            if !cur.is_empty() {
                out.push((start, cur.join("\n")));
                cur.clear();
            }
        }
        let (mut out, mut cur, mut start) = (Vec::new(), Vec::new(), 1usize);
        for (i, raw) in text.lines().enumerate() {
            let ln = i + 1;
            let t = raw.trim_start();
            let line = if rust {
                match t.strip_prefix("//!").or_else(|| t.strip_prefix("///")) {
                    Some(rest) => rest,
                    // A non-doc line ends the block: two doc comments separated
                    // by code are two different claims.
                    None => {
                        flush(&mut out, &mut cur, start);
                        start = ln + 1;
                        continue;
                    }
                }
            } else {
                raw
            };
            if line.trim().is_empty() {
                flush(&mut out, &mut cur, start);
                start = ln + 1;
            } else if line.trim_start().starts_with('|') {
                flush(&mut out, &mut cur, start);
                out.push((ln, line.to_string()));
                start = ln + 1;
            } else {
                if cur.is_empty() {
                    start = ln;
                }
                cur.push(line);
            }
        }
        flush(&mut out, &mut cur, start);
        out
    }

    /// Byte quantities in `block`: a `GB`/`GiB`/`MB`/`MiB`/`TB`/`TiB` unit word
    /// with at least one digit in the run of digits, spaces, commas and periods
    /// immediately before it (this repo writes `810 496` and `1,024` both ways).
    fn byte_figures(block: &str) -> Vec<String> {
        const UNITS: [&str; 6] = ["GiB", "GB", "MiB", "MB", "TiB", "TB"];
        let b = block.as_bytes();
        let mut out = Vec::new();
        for (i, _) in block.char_indices() {
            let Some(u) = UNITS.iter().find(|u| block[i..].starts_with(**u)) else { continue };
            // Whole word only: `MB` must not match inside `MBytes` or `xMB`.
            let after = i + u.len();
            if after < b.len() && (b[after].is_ascii_alphanumeric() || b[after] == b'_') {
                continue;
            }
            if i > 0 && b[i - 1].is_ascii_alphabetic() {
                continue;
            }
            let mut s = i;
            while s > 0 && matches!(b[s - 1], b'0'..=b'9' | b' ' | b',' | b'.' | b'_') {
                s -= 1;
            }
            if block[s..i].contains(|c: char| c.is_ascii_digit()) {
                out.push(block[s..i].trim().to_string() + " " + u);
            }
        }
        out
    }

    /// Is there a POINTER in `block`, and is it alive?
    ///
    /// `Ok(true)` = a log/data file, a `file.ext:line` citation, a path with a
    /// directory component, or a git SHA. `Err(p)` = a repo-relative path that
    /// does not exist — a dead pointer is the same failure with extra steps.
    /// Absolute paths are accepted UNCHECKABLE: a box artefact outside the tree
    /// beats nothing, and that gap is the argument for landing `runs.tsv` in the
    /// repo.
    fn source_token(block: &str, root: &Path) -> Result<bool, String> {
        let mut found = false;
        for tok in block.split(|c: char| c.is_whitespace() || "`*()[]<>\"',;".contains(c)) {
            let t = tok.trim_end_matches(|c| c == '.' || c == ':' || c == '!' || c == '?');
            if t.is_empty() {
                continue;
            }
            // A git SHA: hex, long enough to be one, and not a decimal number.
            let hex = t.len() >= 7
                && t.len() <= 40
                && t.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                && t.bytes().any(|c| c.is_ascii_alphabetic())
                && t.bytes().any(|c| c.is_ascii_digit());
            if hex {
                found = true;
                continue;
            }
            // A path or a `file.ext:line` citation. Strip a trailing `:123`.
            let path = t.rsplit_once(':').map_or(t, |(p, n)| {
                if !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) { p } else { t }
            });
            let is_data = [".log", ".tsv", ".csv", ".json"].iter().any(|e| path.ends_with(e));
            let is_cited = path.contains('/')
                && [".rs", ".md", ".py", ".cu", ".toml"].iter().any(|e| path.ends_with(e));
            if !is_data && !is_cited {
                continue;
            }
            found = true;
            // Only CHECKABLE ones: repo-relative, no glob.
            if path.starts_with('/') || path.contains(['{', '}', '*', '?']) || !path.contains('/') {
                continue;
            }
            if !root.join(path).exists() {
                return Err(path.to_string());
            }
        }
        Ok(found)
    }

    /// **A MEASURED BYTE FIGURE MUST CARRY A POINTER TO THE THING THAT
    /// MEASURED IT.**
    ///
    /// `REFERENCE_CONFIGURATION.md` and `zkml-reduction/src/proof_wire.rs` both
    /// carried "**42.17 GB** measured at L=15 seq 4096". No such run exists —
    /// the deepest real-1B seq-4096 run is L=10 — and no log, sheet, CSV or
    /// deleted git object in any checkout carries the number. It was quoted for
    /// three days, made a MEASURED per-layer law look 1.35× high, and nearly
    /// bought a re-fit of a law that was correct to 0.5 %.
    ///
    /// `FORWARD_ONLY.md` §3.2 is the prose fix: it says which of the three byte
    /// quantities a claim must quote and which flags it must name. **Prose
    /// cannot catch a number produced by nothing at all**, which is what this
    /// gate is for. It is the fourth member of the same family as
    /// [`env_var_names_in_docs_are_read_by_something`] and
    /// `a_runbook_stanza_spells_the_shape_knobs_its_own_binary_reads`: a
    /// document asserting something the tree cannot back.
    ///
    /// unsourced: every figure below is an EXAMPLE inside this gate's own
    /// explanation. A gate that trips on its own doc comment cannot be fixed
    /// without weakening it — the same shape as a census vouching for itself.
    ///
    /// # The four scoping decisions, and why each is the cheap one
    ///
    /// **1. The trigger is the MEASUREMENT CLAIM, not the unit.** (unsourced:
    /// the figures in this paragraph are EXAMPLES of what the gate must not
    /// fire on.) 334 byte
    /// figures live in the root `.md` files and 51 % of them have no source in
    /// their block — but most of those are specifications, not measurements
    /// ("an 80 GB H100", "a 31 GB checkpoint", "a 8 GiB table"). Demanding a log
    /// for the size of an H100 is noise, and noise is what gets a gate
    /// mass-annotated into uselessness. So the gate fires only where the block
    /// ALSO says `[M]` or "measured" — i.e. where it claims an instrument ran.
    /// That is exactly the claim 42.17 made, and it cuts the surface to 204
    /// figures.
    ///
    /// **2. `[M]` is the TRIGGER and must never be the EVIDENCE.** (unsourced:
    /// naming the number that had no source.) 42.17 GB was
    /// labelled measured. A label is an assertion; the gate wants a pointer. So
    /// [`source_token`] accepts a log/data file, a `file.ext:line` citation, a
    /// git SHA, or a `logs/`-style directory — and pointedly not `[M]`. See
    /// [`source_token`].
    ///
    /// **3. Adjacency = the TABLE ROW, else the paragraph.** Of the three
    /// candidates — same paragraph, within N lines, a trailing `[src: …]`
    /// marker — this is the one that is cheapest to satisfy honestly and
    /// hardest to satisfy by accident. A trailing marker would be tightest but
    /// forces annotating all 204 figures, which is mass-annotation by another
    /// name. "Within N lines" is not reflow-stable: rewrapping a paragraph
    /// silently moves a citation in or out of range. A paragraph IS
    /// reflow-stable. And the row-level split matters here specifically because
    /// this repo's tables have 5 000-character rows — under a whole-table rule,
    /// row 1's log path would vouch for row 40.
    ///
    /// **4. A repo-relative path that does not exist FAILS.** A dead pointer is
    /// the same failure with extra steps. The check accepts absolute paths
    /// to external logs without checking that the files exist. Keeping
    /// `runs.tsv` in the repository would make those records checkable.
    ///
    /// # The escape hatch is TYPED, and it lives in the document
    ///
    /// `<!-- unsourced: reason -->` in markdown, `unsourced:` in a doc comment.
    /// Deliberately NOT a Rust allowlist like [`DOC_ONLY_ENV_VARS`]: the
    /// admission belongs next to the number, where the reader who is about to
    /// quote it will see it, not in a file they will never open. Typing it is
    /// the point — it converts a silent error into a visible admission.
    #[test]
    fn a_measured_byte_figure_in_a_live_doc_cites_its_source() {
        let root = crate::tcb_scan::prover_crate().dir;
        // LIVE docs only. `docs/archive/` is frozen history and is supposed to
        // carry numbers whose provenance has since been lost; holding it to the
        // current rule would force edits to the record.
        let mut files: Vec<PathBuf> = files_with_ext(&root, &["md"])
            .into_iter()
            .filter(|p| p.parent() == Some(root.as_path()))
            .collect();
        // One PERF_LOG row per file under `perf_log/` — same citation ratchet as the
        // root docs (each file's baseline is the absent-entry default, 0).
        files.extend(files_with_ext(&root.join("perf_log"), &["md"]));
        for d in ["src", "examples", "../verifier/zkml-reduction/src", "../verifier/zkml-verifier/src"] {
            files.extend(files_with_ext(&root.join(d), &["rs"]));
        }

        let (mut dead, mut checked) = (Vec::new(), 0usize);
        let mut count: std::collections::BTreeMap<String, (usize, Vec<String>)> =
            std::collections::BTreeMap::new();
        for f in &files {
            let Ok(text) = std::fs::read_to_string(f) else { continue };
            let rs = f.extension().is_some_and(|x| x == "rs");
            let rel = f.strip_prefix(&root).unwrap_or(f).display().to_string();
            for (ln, block) in doc_blocks(&text, rs) {
                if !block.contains("[M]") && !block.to_lowercase().contains("measured") {
                    continue;
                }
                let n = byte_figures(&block);
                if n.is_empty() {
                    continue;
                }
                checked += n.len();
                if block.contains("unsourced:") {
                    continue;
                }
                match source_token(&block, &root) {
                    Ok(true) => {}
                    // NEVER baselined: there are zero today, and a dead pointer
                    // is the 42.17 failure with extra steps.
                    Err(p) => dead.push(format!("  {rel}:{ln}  {n:?}  -> `{p}`")),
                    Ok(false) => {
                        let e = count.entry(rel.clone()).or_insert((0, Vec::new()));
                        e.0 += 1;
                        e.1.push(format!("  {rel}:{ln}  {n:?}"));
                    }
                }
            }
        }
        assert!(checked > 100, "only {checked} measured byte figures found — the walk did not run");
        assert!(
            dead.is_empty(),
            "A DOC CITES A REPO-RELATIVE SOURCE THAT DOES NOT EXIST:\n{}\n\nA dead pointer is the \
             `42.17 GB` failure with extra steps. Fix the path; or if the artefact lives off-repo, \
             write it ABSOLUTE so it is visibly uncheckable rather than falsely checkable.",
            dead.join("\n")
        );

        let base: std::collections::BTreeMap<&str, usize> =
            UNSOURCED_BASELINE.iter().copied().collect();
        let (mut worse, mut better) = (Vec::new(), Vec::new());
        for (f, (n, sites)) in &count {
            let b = base.get(f.as_str()).copied().unwrap_or(0);
            if *n > b {
                worse.push(format!("{f}: {n} unsourced, baseline {b}\n{}", sites.join("\n")));
            }
        }
        for (f, b) in &base {
            let n = count.get(*f).map_or(0, |(n, _)| *n);
            if n < *b {
                better.push(format!("  (\"{f}\", {n}),   // was {b}"));
            }
        }
        assert!(
            worse.is_empty(),
            "A NEW MEASURED BYTE FIGURE HAS NOTHING BEHIND IT ({} file(s); {checked} figures \
             scanned, {} unsourced against a baseline of {}):\n\n{}\n\nThis is the `42.17 GB at \
             L=15` failure — a number quoted for three days that nobody ever measured. Put a \
             pointer in the SAME table row or paragraph: a log path, a `file.rs:123`, or a commit \
             SHA. `[M]` is the CLAIM, not the evidence, and does not count. If the number is real \
             but its artefact is gone — a box that was never copied off — say so where a reader \
             will see it: `<!-- unsourced: why -->` in markdown, `unsourced:` in a doc comment. \
             DO NOT RAISE THE BASELINE; it only goes down. See `FORWARD_ONLY.md` §3.2.",
            worse.len(),
            count.values().map(|(n, _)| n).sum::<usize>(),
            base.values().sum::<usize>(),
            worse.join("\n\n")
        );
        assert!(
            better.is_empty(),
            "THE RATCHET SLIPPED — {} file(s) improved and the baseline was not lowered. Good \
             news with a chore attached: paste these into `UNSOURCED_BASELINE`, dropping any that \
             reached 0.\n{}",
            better.len(),
            better.join("\n")
        );
    }

    /// **THE PERF_LOG ROW FILES MUST STAY ONE ROW EACH.** `perf_log/*.md` replaced
    /// the append-at-top table (every concurrent perf PR conflicted on it); the
    /// two doc lints above scan the directory, and this runs the layout check.
    #[test]
    fn perf_log_files_are_one_row_each() {
        let root = crate::tcb_scan::prover_crate().dir;
        let out = std::process::Command::new("python3")
            .arg(root.join("scripts/perf_log_render.py"))
            .arg("--check")
            .output()
            .expect("python3 must be on PATH");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    }

    /// **THE GATE ABOVE MUST FIRE ON THE THING IT WAS BUILT FOR.**
    ///
    /// A baselined lint can rot into vacuity: narrow the trigger by accident and
    /// it passes forever while catching nothing. This drives the three helpers
    /// on the literal sentence that caused the incident and on each way of
    /// satisfying them, so a change that stops it detecting `42.17` fails here
    /// rather than silently.
    #[test]
    fn the_unsourced_byte_figure_gate_catches_the_42_17_sentence() {
        let root = crate::tcb_scan::prover_crate().dir;
        let real = "At the reference shape the proof is tens of gigabytes — 42.17 GB measured at \
                    L=15 seq 4096 — and it is already resident once, as the struct.";
        assert_eq!(byte_figures(real), vec!["42.17 GB"], "the figure must be seen");
        assert!(real.contains("measured"), "the block must trigger the gate");
        assert_eq!(source_token(real, &root), Ok(false), "BREAK: 42.17 GB would pass today");

        // Each accepted form of evidence, and a dead one.
        for ok in [
            "3.56 GiB measured, /var/log/example/benchmark.log",
            "3.56 GiB measured at `zkml-reduction/src/proof_wire.rs:1372`",
            "3.56 GiB measured, landed in 837d3aa",
        ] {
            assert_eq!(source_token(ok, &root), Ok(true), "should be sourced: {ok}");
        }
        assert_eq!(
            source_token("1 GiB measured, see logs/nope-never-existed.log", &root),
            Err("logs/nope-never-existed.log".to_string()),
            "a repo-relative path that does not exist is a DEAD POINTER, not a source"
        );
        // `[M]` is the claim. If this ever returns Ok(true) the gate has been
        // gutted: every incident so far was labelled measured.
        assert_eq!(source_token("2.5 GiB `[M]` at the reference shape", &root), Ok(false));

        // A 5 000-character table row must not let one citation vouch for the
        // next row — the reason adjacency is the ROW and not the table.
        let two_rows = "| a | 1.0 GiB measured, src/hash_pcs.rs:1 |\n| b | 2.0 GiB measured |";
        let blocks = doc_blocks(two_rows, false);
        assert_eq!(blocks.len(), 2, "each table row is its own block");
        assert_eq!(source_token(&blocks[0].1, &root), Ok(true));
        assert_eq!(source_token(&blocks[1].1, &root), Ok(false), "row 1 must not vouch for row 2");

        // The incident was in a `///`, not a `//!`; scoping to module docs would
        // have missed it entirely.
        let rs = "/// 42.17 GB measured\nfn f() {}\n//! 1 GiB measured\n";
        let b = doc_blocks(rs, true);
        assert_eq!(b.len(), 2, "/// and //! are both doc text, and code splits them");
        assert!(b.iter().any(|(_, t)| t.contains("42.17")), "the /// arm must be scanned");

        // `MB` inside a word is not a byte figure.
        assert!(byte_figures("the MBytes field and 4 MBps").is_empty());
    }

    /// **A STANZA MUST SPELL THE SHAPE KNOBS ITS OWN BINARY READS.**
    ///
    /// `src/ozaki_grad.rs`'s box runbook ran `zkml_prove_to_file` with
    /// `ZKML_D_FF_VARS=13`. That binary reads `ZKML_FF_VARS` (`toy_model.rs`
    /// `dims_from_env`, default 3), so d_ff was silently `2^3 = 8` — a toy
    /// shape wearing the reference shape's env block, and the box measured it.
    ///
    /// Scoped to the `//!` runbooks in `src/` and `examples/`, which name ONE
    /// run target each. The `.md` files are excluded deliberately:
    /// `FORWARD_ONLY.md` and `STATUS.md` legitimately discuss both families in
    /// one file, and a file-level rule cannot tell a stanza from a paragraph
    /// about a stanza — which is how a gate ends up blocking its own fix.
    #[test]
    fn a_runbook_stanza_spells_the_shape_knobs_its_own_binary_reads() {
        let root = crate::tcb_scan::prover_crate().dir;
        let mut checked = 0usize;
        for d in ["src", "examples"] {
            for f in files_with_ext(&root.join(d), &["rs"]) {
                let Ok(text) = std::fs::read_to_string(&f) else { continue };
                // Every target this file actually INVOKES (`--bin X` / `--example X`),
                // not merely mentions — the prose that EXPLAINS the trap has to
                // be allowed to name the other family.
                let invokes = |t: &str| {
                    text.contains(&format!("--bin {t}")) || text.contains(&format!("--example {t}"))
                };
                let rows: Vec<_> = SHAPE_SPELLING.iter().filter(|(t, ..)| invokes(t)).collect();
                if rows.is_empty() {
                    continue;
                }
                // …and NOTHING ELSE. A file that also invokes an untabled target
                // may legitimately carry both spellings.
                let invoked: std::collections::HashSet<&str> = text
                    .split("--bin ")
                    .skip(1)
                    .chain(text.split("--example ").skip(1))
                    .filter_map(|s| s.split_whitespace().next())
                    .collect();
                if !invoked.iter().all(|t| SHAPE_SPELLING.iter().any(|(x, ..)| x == t)) {
                    continue;
                }
                checked += 1;
                for (target, reads, not) in rows {
                    assert!(
                        !text.contains(&format!("{not}=")),
                        "{}: this runbook invokes `{target}`, which reads `{reads}` — but the \
                         stanza ASSIGNS `{not}`, which it never reads. The shape silently falls \
                         back to the code's own default (`{not}=13` on a binary that wants \
                         `{reads}` is a TOY shape wearing the reference shape's env block). Use \
                         `{reads}`, or point the stanza at a target that reads `{not}`.",
                        f.strip_prefix(&root).unwrap_or(&f).display(),
                    );
                }
            }
        }
        assert!(checked > 0, "no runbook invoked a short-spelling target — the walk did not run");
    }

    #[test]
    fn cpu_online_list_counts_the_machine_not_the_quota() {
        // `/sys/devices/system/cpu/online` shapes, incl. the boxes' `0-127`.
        assert_eq!(parse_cpu_list("0-127\n"), Some(128));
        assert_eq!(parse_cpu_list("0-27,32-35"), Some(32));
        assert_eq!(parse_cpu_list("0"), Some(1));
        assert_eq!(parse_cpu_list("0,2,4,6"), Some(4));
        assert_eq!(parse_cpu_list("  0-3 , 8  "), Some(5));
        // Garbage degrades to None, so `host_cpu_count` falls back rather
        // than inventing a smaller machine.
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("abc"), None);
        assert_eq!(parse_cpu_list("5-1"), None); // inverted range
        assert_eq!(parse_cpu_list("0-"), None);
        // And the live reader is never smaller than available_parallelism.
        assert!(host_cpu_count() >= host_parallelism());
    }

    #[test]
    fn budget_accessors_agree_with_their_variants() {
        assert_eq!(CpuBudget::EnvOverride(3).threads(), 3);
        assert_eq!(CpuBudget::CgroupQuota(16).threads(), 16);
        assert_eq!(CpuBudget::HostParallelism(128).threads(), 128);
        assert_eq!(CpuBudget::CgroupQuota(16).source(), "cgroup quota");
        assert_eq!(CpuBudget::EnvOverride(3).source(), "RAYON_NUM_THREADS");
    }
}

#[cfg(test)]
mod lazy_exp_screen_tests {
    use super::fwd_lazy_exp_refusal as r;

    #[test]
    fn lazy_exp_needs_wit_dev_2_by_name() {
        for w in [0u8, 1] {
            let m = r(true, w).expect("refused");
            assert!(m.contains("ZKML_FWD_LAZY_EXP=1") && m.contains("ZKML_WIT_DEV=2"));
        }
        assert!(r(true, 2).is_none() && r(false, 0).is_none() && r(false, 1).is_none());
    }
}


/// Guard standalone proof-verification entry points before reading a proof.
pub fn require_strict_verifier() -> Result<(), &'static str> {
    if cfg!(any(feature = "test-support", feature = "fs_trace")) {
        return Err("standalone verification requires a build without test hooks or transcript tracing");
    }
    if std::env::vars_os().any(|(key, _)| {
        let key = key.to_string_lossy();
        key.starts_with("ZKML_SKEL_") || key.starts_with("ZKML_TEST_")
    }) {
        return Err("remove skeleton and test environment overrides before running the verifier");
    }
    Ok(())
}
