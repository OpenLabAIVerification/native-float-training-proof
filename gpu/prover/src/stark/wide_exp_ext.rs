//! STARK bet, chatbot increment 4 (3/6): the **faithful wide-exp softmax** as a
//! commit-nothing ext reduction — the one primitive the ext toolkit was missing.
//!
//! Today's ext attention proves exp via a prover-CHOSEN lookup table (rank-based
//! in tests): a prover can fill in arbitrary exp values — the biggest fidelity +
//! soundness hole. This replaces it with the real digit-decomposition softmax
//! (`wide_exp`), reducing a claim on the UNNORMALIZED exp vector to a claim on the
//! (masked) scaled scores.
//!
//! Commit-nothing shape: the per-key `delta_i = s_max - scaled_i` is REVEALED
//! (this prototype's declared non-hiding scope, as in `wide_exp`), as ONE
//! little-endian `u64` per element. Then BOTH the exp vector and the scaled
//! vector are **public** functions of the deltas, so the reduction needs no
//! sum-check:
//!   - `exp_public[i] = exp_fixed_from_delta(delta_i)` (Goldilocks-safe rescale
//!     chain over digits the VERIFIER derives) — checked against the incoming
//!     `exp_claim` (binds the reveal to the av/output side, which chains to
//!     committed V/Wo).
//!   - `scaled_public[i] = s_max - delta_i·2^-frac` — emitted as the
//!     `scaled_claim` the caller reduces onward to Q·Kᵀ (binds the reveal to the
//!     committed Kᵀ + the residual x on the score side).
//! A cheating prover must satisfy BOTH bindings with the SAME revealed deltas;
//! only the true deltas do (budget ⇒ deltas ≥ 0, one zero delta per row ⇒
//! `s_max` is exactly the attained max). So the exp used downstream is provably
//! `exp_fixed_from_delta` of the real scaled scores — the faithful softmax.
//!
//! # The three things the reveal must be pinned by (all executed as attacks)
//!
//! 1. **A delta budget strictly below the field** (`MAX_DELTA_BITS`). This was
//!    the `+p` alias: while the reveal carried DIGITS, a per-digit range check
//!    was not enough over Goldilocks — with `num_digits·digit_bits = 64` and
//!    `p = 2^64 − 2^32 + 1` the decomposition is not injective, so for every
//!    `delta < 2^32 − 1` the 8-digit form of `delta + p` was a *different* digit
//!    row denoting the *same* field element. `scaled` (a field-level
//!    recomposition) was then bit-identical while `exp` (a table product of the
//!    digits) collapsed to 0: a key silently dropped out of the softmax with the
//!    Q·Kᵀ chain still proving the true scores
//!    (`tests::wide_exp_rejects_plus_p_digit_alias`). **The reveal is now the
//!    `u64` delta itself, so that class is UNREPRESENTABLE** — one integer, one
//!    field element, and the verifier derives the digits. The value-level cap
//!    `delta < 2^62` survives as a plain compare and still does the rest of the
//!    work, and needs no config change, so every caller — including the ones
//!    that size `num_digits` from the data — is covered. It also restores the
//!    *positivity* argument the
//!    original design relied on: a negative delta `−d` embeds as `p − d ≥ 2^63`,
//!    which now exceeds the budget, so acceptance ⇒ every delta ≥ 0 as an INTEGER
//!    ⇒ `s_max` is an upper bound (and the all-zero row makes it the max).
//!    Headroom: the attention path needs `frac + score_bits + CAUSAL_MASK_MAGNITUDE_LOG2`
//!    ≈ 2^35–2^40 at real Llama dims, i.e. >20 bits of slack under 2^62.
//! 2. **A bounded, exact-dyadic `s_max`** (`MAX_SMAX_BITS`). It entered the emitted
//!    scaled claim additively with a nonzero coefficient and no check at all, so a
//!    prover could forge digits (i.e. forge the attention weights) and then SOLVE
//!    for `s_max` to put the emitted scaled claim back exactly on the true scores
//!    (`tests::wide_exp_rejects_free_smax_forgery`).
//! 3. **A post-reveal evaluation point.** The deltas/`s_max` are revealed AFTER the
//!    incoming claim point exists, so an equation checked at that point is one the
//!    prover solved rather than one it had to satisfy. The emitted scaled claim is
//!    therefore evaluated at a Fiat–Shamir point squeezed after the reveal is
//!    absorbed; Schwartz–Zippel then pins the reconstructed scaled VECTOR to the
//!    true scores, which (with 1) pins the deltas, hence `exp`, element-wise. This
//!    is free: it is the same single MLE evaluation, at a different point.
//!
//! Still NOT bound here: `exp` is `exp_fixed_from_delta`, i.e. the *tables* are
//! trusted public data (the shared table-fidelity item), and the per-row
//! denominator `D` used downstream is the CALLER's job to tie to `exp_denominators`.
//!
//! # THE COST OF THIS ARGUMENT — measured leaf split, 2026-08-24
//!
//! `arg.wide_exp` is the largest single leaf of the production sound resident
//! inference PROVE phase at any sequence length worth quoting, and its share
//! GROWS with the sequence because it is the only `O(S²)` reveal per head:
//! **0.2% of PROVE at seq 32, 20.9% at seq 1024, 40.3% at seq 2048** (L=1, real
//! Llama-3.2-1B widths, laptop, `ZKML_PROFILE=1`). Its interior was opaque —
//! zero sub-leaves, and the delta absorb keyed `nfs.absorb_bulk`, which no
//! prefix set sums. The `sub.wexp.*` keys below decompose it. They use the
//! NON-leaf `sub.` prefix on purpose: the caller's `arg.wide_exp` is already a
//! summable leaf, so `arg.`-prefixed children would be added to `LEAF Σ`
//! alongside their own parent (the bug `arg.requant.*` already has).
//!
//! Split at L=1 seq 2048, min-of-2 reps PER LEAF, as a share of the argument —
//! the ratio is taken WITHIN one process, so box contention cancels:
//!
//! ```text
//!   sub.wexp.exp_public   40.4%   DEAD in release (deleted; see below)
//!   sub.wexp.deltas       20.2%   witness: per-row score_deltas
//!   sub.wexp.eval         16.0%   the final MLE fold
//!   sub.wexp.absorb       12.7%   Fiat-Shamir hashing of the reveal
//!   sub.wexp.sc_pub        9.8%   scaled reconstruction
//!   sub.wexp.budget        0.9%   the delta/​s_max bound checks
//! ```
//!
//! **The FS absorb is NOT the lever, and it cannot be made one.** The reveal is
//! absorbed by `Transcript::absorb_u64s` → `absorb_records`, i.e. one SERIAL
//! streaming SHA-256 over the concatenated byte image (`transcript.rs`). It is
//! not a chunk tree. The 144 GB/s GPU SHA-256 primitive
//! (`cuda/keccak_merkle.cu`'s `sha256_chunk_kernel`)
//! computes a flat list of INDEPENDENT per-chunk digests, framed host-side under
//! `zkml.cast-reveal-sha256-tree.v2` — a different digest of the same bytes.
//! Pointing it at this absorb would move `rho` and every downstream challenge in
//! every wide-exp proof in the repo. It is also not free where it *does* apply:
//! the same kernel IS wired for `cast.absorb` (`ZKML_GPU_REVEAL`) and measured
//! 895 ms → 46 210 ms, launch-bound, which is why that arm defaults OFF.
//! unsourced: the original M0 benchmark report is outside this release.
//!
//! # BOX RUNBOOK — the wide-exp reveal leaf on device
//!
//! ```text
//! # 0. PRE-FLIGHT — the container's limits, not the host's (cost a session, 3x)
//! cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max
//! nvidia-smi --query-gpu=name,memory.total --format=csv
//!
//! export CARGO_TARGET_DIR="$PWD/target/resid"
//! export ZKML_CUDA_ARCH=sm_120          # sm_120 needs CUDA >= 12.8
//! export MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=131072
//!
//! # 1. CORRECTNESS FIRST — the parallel/rerouted prover against the verbatim
//! #    serial reference. Ungated, so it runs here AND on the laptop.
//! cargo test --release --lib the_parallel_wide_exp_matrix_prover_is_bit_identical_to_the_serial_one
//! #    …and the device arm this reroute now reaches, which only silicon can check:
//! cargo test --release --features cuda_kernels --lib \
//!   eval_base_at_ext_gpu_matches_cpu -- --test-threads=1 --nocapture
//!
//! # 2. THE SPLIT, at the shape the shares are quoted for. Read `sub.wexp.*`
//! #    under `--- LEAF APPORTIONMENT of `PROVE` ---`.
//! DIMS="ZKML_D_MODEL_VARS=11 ZKML_D_FF_VARS=13 ZKML_HEAD_VARS=6 \
//!       ZKML_Q_HEADS=32 ZKML_KV_HEADS=8 ZKML_VOCAB_VARS=17"
//! env $DIMS ZKML_PROFILE=1 ZKML_LAYERS=16 ZKML_SEQ_VARS=12 ZKML_CKPT=1 \
//!   cargo run --release --features cuda_kernels \
//!   --example resident_sound_inference_bench
//!
//! # 3. Repeat step 2 WITHOUT --features cuda_kernels for the CPU baseline of
//! #    `sub.wexp.eval`. That single leaf is the only one of the six with a
//! #    device arm; the other five are host CPU by construction.
//! ```
//!
//! **`sub.wexp.deltas` is the row-parallel leaf** — check it scales with
//! `nproc`, not with one core. If it does not, the pool is already saturated by
//! the enclosing per-head loop and the rayon fan-out is a no-op worth reverting.
//! **`sub.wexp.exp_public` must be ABSENT from a release profile.** If it
//! appears, the build is `debug_assertions`-on and every number is off by ~40%.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks, Ext};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::{self, pow2};
use crate::wide_exp::{score_deltas, WideExpConfig, WideExpTables};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// **The VERIFIER half of this module lives in
// `zkml_reduction::stark::wide_exp_ext`** (TCB_SPLIT_MAP.md §5.2 step 2b):
// `verify_wide_exp_chained_ext`, `verify_wide_exp_matrix_ext`, the two proof
// structs, `exp_denominators` (the denominators the caller ties to the
// requant's `D`), every reveal bound (`smax_ok`, `checked_delta`,
// `deltas_in_budget`, `MAX_DELTA_BITS`, `MAX_SMAX_BITS`), the public reconstructions
// (`exp_public`, `scaled_public`) and the Fiat-Shamir pair `absorb` /
// `post_reveal_point`. Re-exported, so no call site moves and no transcript byte
// moves. `prove_*`, `witness_deltas` and the panic message stayed.
pub use zkml_reduction::stark::wide_exp_ext::*;

fn smax_panic(cfg: &WideExpConfig) -> String {
    format!(
        "witness s_max must be an exact dyadic at cfg.frac_bits={} of magnitude < 2^{MAX_SMAX_BITS}; \
         a ~2^63 magnitude means the scores are not dyadics at the declared frac (see `witness_deltas`)",
        cfg.frac_bits
    )
}

/// The public (masked) scaled scores reconstructed from the revealed deltas:
/// `scaled_i = s_max - delta_i·2^-frac` (exact, = the real scaled).
/// Panics on an out-of-budget delta (the prover's own witness must be in budget).
pub fn scaled_public(s_max: B, rho: &[i64], cfg: &WideExpConfig) -> Vec<B> {
    check_witness_deltas(rho, rho.len(), None, cfg);
    scaled_from_deltas(s_max, rho, cfg.frac_bits)
}

/// scores actually live at. `score_deltas` reinterprets such scores at the
/// declared scale, and over Goldilocks its own guard
/// (`decompose_exact_dyadic(.., 64)`) is vacuous, so the mismatch shows up here
/// as pseudo-random ~2^63 deltas rather than at its source.
fn check_witness_deltas(rho: &[i64], cols: usize, mask: Option<usize>, cfg: &WideExpConfig) {
    assert!(
        rhos_in_budget(rho, cols, mask, cfg),
        "witness deltas exceed the budget (must be < 2^{}): either the scores are not exact \
         dyadics at the declared cfg.frac_bits={} (size the WideExpConfig from the data's own \
         fractional scale, as `resident::model::faithful` does with `field_finest_frac`), or the \
         score span genuinely exceeds the budget",
        delta_budget_bits(cfg), cfg.frac_bits
    );
}

/// Prover: reduce a claim on the unnormalized exp vector to a claim on the
/// (masked) scaled scores. `scaled` is the witness masked-scaled vector (exact
/// dyadic at `tables.cfg.frac_bits`).
pub fn prove_wide_exp_chained_ext(
    scaled: &[B],
    n_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpChainedProofExt) {
    assert_eq!(scaled.len(), 1usize << n_vars);
    assert_eq!(exp_claim.point.len(), n_vars, "exp claim arity");
    let cfg = tables.cfg;
    let (s_max, deltas) = score_deltas(scaled, &cfg);
    // Single row, no causal mask: the residual IS the delta.
    let rho: Vec<i64> = deltas.iter().map(|&d| d as i64).collect();
    assert!(smax_ok(s_max, &cfg), "{}", smax_panic(&cfg));
    let sc_pub = scaled_public(s_max, &rho, &cfg); // also enforces the delta budget
    absorb(transcript, tables, s_max, &rho);
    let point = post_reveal_point(transcript, n_vars);

    let e_pub = exp_public(&rho, tables).expect("the prover's own wide-exp tables are well-formed");
    debug_assert_eq!(
        eval_base_at_ext(&e_pub, &exp_claim.point),
        exp_claim.value,
        "witness exp must match the incoming exp claim"
    );
    let scaled_claim = EvalClaim { value: eval_base_at_ext(&sc_pub, &point), point };
    (scaled_claim, WideExpChainedProofExt { s_max, rho })
}


/// Prover: reduce a claim on the unnormalized exp MATRIX (`2^n_row_vars` query
/// rows × `2^n_col_vars` keys) to a claim on the (masked) scaled scores.
pub fn prove_wide_exp_matrix_ext(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpMatrixProofExt) {
    assert_eq!(
        exp_claim.point.len(),
        n_row_vars + n_col_vars,
        "exp claim arity"
    );
    // `None`: the matrix door serves the sites with NO causal mask (the LM
    // head / CE softmax, the decode row, the training backward). The resident
    // attention cover calls `prove_wide_exp_block_ext` directly with its block's
    // `row_lo`.
    let (claim, proof) =
        prove_wide_exp_block_ext(scaled, n_row_vars, n_col_vars, None, tables, transcript);
    // `exp_public` reconstructs the WHOLE `rows·cols` exp matrix (one
    // `exp_fixed_from_delta` — `num_digits` table lookups and mults — per
    // element) and its ONLY consumer is the `debug_assert_eq!` below. In a
    // release build that assert compiles away and the reconstruction does not,
    // because `.expect()` is a side effect LLVM may not elide. MEASURED at L=1
    // seq 2048: 11.01 s of a 26.34 s `arg.wide_exp` — **41.8% of the argument
    // and 14.5% of the whole PROVE phase, computing a value nothing reads.**
    //
    // Gating the pair on `debug_assertions` leaves the debug check exactly as it
    // was and stops release paying for it. No transcript byte moves: this runs
    // strictly AFTER `absorb_matrix` and `post_reveal_point`, and `e_pub` never
    // reaches the proof, the claim or the transcript. Fingerprint and proof
    // bytes verified identical across the A/B.
    #[cfg(debug_assertions)]
    {
        let e_pub = exp_public(&proof.rho, tables)
            .expect("the prover's own wide-exp tables are well-formed");
        debug_assert_eq!(
            eval_base_at_ext(&e_pub, &exp_claim.point),
            exp_claim.value,
            "exp matches claim"
        );
    }
    (claim, proof)
}

/// [`prove_wide_exp_matrix_ext`] minus the (debug-only) exp-claim assertion —
/// the body ONE BLOCK of the causal cover
/// (`zkml_reduction::resident::attn::sound::causal_blocks`) runs.
///
/// A head's exp matrix is revealed as several sub-rectangles, so there is no
/// per-block exp claim to assert against: the single `exp` claim binds the
/// ASSEMBLED matrix, once, in the caller. Transcript-identical to the
/// pre-split body — the assertion never touched the transcript.
/// **The block witness `(s_max, rho)`, built once and used by BOTH arms.**
///
/// Extracted verbatim out of [`prove_wide_exp_block_ext`] so that the committed
/// argument (`committed_wide_exp::prove_committed_wide_exp`) is fed from the
/// same body rather than from a second copy of it. The reveal path and the
/// committed path must not be able to disagree about the witness — that is the
/// sibling-divergence class `GATE_DISCIPLINE.md` §6 is about, and
/// `examples/cwexp_ab.rs` already carries the second copy this replaces on the
/// production path.
///
/// The row loop is PARALLEL. Rows are independent — `score_deltas` reads one
/// row and returns that row's own `(max, deltas)` — but this was a serial `for`
/// over `2^n_row_vars` rows on a pool that had nothing else to do, inside a
/// per-head loop the transcript forces to be sequential. Order is preserved by
/// the indexed collect and each row's own arithmetic is untouched, so `s_max`
/// and `deltas` are bit-identical to the serial build and therefore so is the
/// absorb image — pinned by
/// `the_parallel_wide_exp_matrix_prover_is_bit_identical_to_the_serial_one`.
///
/// **FACTOR THE PUBLIC CAUSAL MASK OUT OF THE REVEAL.** `scaled` is the MASKED
/// score matrix, so at `c > row_lo + r` the delta carries the whole
/// `2^(CAUSAL_MASK_MAGNITUDE_LOG2 + frac)` mask term — ~2^47 against ~2^16 for
/// a real one. That term is a public function of the index, so it is subtracted
/// back out here and re-added by the verifier
/// ([`verify_wide_exp_block_ext`]): what travels is the SIGNED residual.
///
/// `s_max` does not move. The row max is attained at an UNMASKED position —
/// `causal_mask_dominates` puts every masked score below the whole reachable
/// range, and the diagonal is inside every block of `causal_blocks` — so it is
/// a max over the causal keys either way, and `rho = delta − term` is an exact
/// integer subtraction, not a re-derivation.
pub fn block_witness(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    cfg: &WideExpConfig,
) -> (Vec<B>, Vec<i64>) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    assert_eq!(scaled.len(), rows * cols);
    if let Some(r) = crate::gpu1to1_hook!(
        A1b,
        "H36:a1b.deltas",
        crate::gpu1to1::a1b_deltas::hook_block_witness(scaled, n_row_vars, n_col_vars, mask, cfg)
    ) {
        return r;
    }
    let mask_term = (1i64 << crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let (s_max, rho) = crate::profile::timed("sub.wexp.deltas", || {
        let per_row: Vec<(B, Vec<i64>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], cfg);
                let row: Vec<i64> = d
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| v as i64 - if is_masked(mask, r, c) { mask_term } else { 0 })
                    .collect();
                (m, row)
            })
            .collect();
        let mut s_max = Vec::with_capacity(rows);
        let mut rho: Vec<i64> = Vec::with_capacity(rows * cols);
        for (m, d) in per_row {
            s_max.push(m);
            rho.extend(d);
        }
        (s_max, rho)
    });
    crate::profile::timed("sub.wexp.budget", || {
        assert!(s_max.iter().all(|&m| smax_ok(m, cfg)), "{}", smax_panic(cfg));
        check_witness_deltas(&rho, cols, mask, cfg);
    });
    (s_max, rho)
}

pub fn prove_wide_exp_block_ext(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    tables: &WideExpTables<B>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpMatrixProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    // M0-A budget bucket: "non-linearities" (the softmax exp digit argument).
    let _bkt = crate::profile::scope_cpu("bkt.nonlin.wideexp");
    crate::profile::hist("bkt.nonlin.wideexp.elems", (n_row_vars + n_col_vars) as u64, (rows * cols) as u128);
    assert_eq!(scaled.len(), rows * cols);
    let cfg = tables.cfg;
    // SUB-LEAVES. `arg.wide_exp` (the caller's key, `resident/attn/sound.rs`) is
    // already `arg.`-prefixed, i.e. a summable LEAF. Sub-keys therefore use the
    // NON-leaf `sub.` prefix — the convention `sub.commit.cpu.leafhash` and
    // `sub.vfy.tie.*` already follow — so they are reported but never added to
    // `LEAF Σ` beside their own parent. Free unless `ZKML_PROFILE=1`.
    //
    // The witness build — the parallel row loop and the mask factorisation — is
    // [`block_witness`], shared with the committed arm. Read its doc.
    let (s_max, rho) = block_witness(scaled, n_row_vars, n_col_vars, mask, &cfg);
    crate::profile::timed("sub.wexp.absorb", || {
        absorb_matrix(transcript, tables, &s_max, &rho);
    });
    let point = crate::profile::timed("sub.wexp.rho", || {
        post_reveal_point(transcript, n_row_vars + n_col_vars)
    });

    // The MASKED scaled score, mask term re-added from the index — the verifier's
    // `sc_pub` line, mirrored. Everything downstream (`causal_mask_mle`, the
    // Q·Kᵀ reduction) sees exactly the matrix it saw before the factorisation.
    let inv = pow2::<B>(-(cfg.frac_bits as i32));
    let off = mask_offset();
    let sc_pub: Vec<B> = crate::profile::timed("sub.wexp.sc_pub", || {
        (0..rows * cols)
            .into_par_iter()
            .map(|i| {
                let (r, c) = (i / cols, i % cols);
                let v = s_max[r] - signed_field(rho[i]) * inv;
                if is_masked(mask, r, c) { v - off } else { v }
            })
            .collect()
    });
    // THE ONE DEVICE-ELIGIBLE LEAF. `eval_base_at_ext` is the reduction crate's
    // single-point fold and has NO device arm; `sumcheck_ext::eval_base_at_ext_multi`
    // is the same evaluation with one, already threshold-gated (`GPU_MIN_VARS = 20`),
    // already census-exempted as the shared eval helper, and already pinned bit-exact
    // by `eval_base_at_ext_gpu_matches_cpu`. This call site simply was not using it.
    //
    // Deliberately NO new env var, threshold or `Probe` here: a fourth parallel
    // gate family for one call into an existing device path is exactly the
    // duplication that has cost this repo four-way `fix one, grep for siblings`
    // sweeps. The policy is inherited. `sc_pub` is `2^(2·n_row_vars)` — 2^22 at
    // seq 2048, 2^24 at the seq-4096 reference — so the threshold is cleared at
    // every shape that matters and the CPU fold is what runs below it.
    //
    // THE ARM IS IN THE KEY, because it cannot be in a `Probe`. The audit
    // (`docs/findings/gpu-residency-audit-2026-09-22.md` §2) named this the only
    // leaf that is DECLARED device-eligible and whose outcome a box run cannot
    // observe — 17.30 s over 2048 calls at L=16 attributed to no arm. The reason
    // for having no probe is still the right one (see above), so the split goes
    // in the profile key instead: `sub.wexp.eval` is the host fold,
    // `sub.wexp.eval.gpu` is the run that ELECTED the device arm. Both are
    // declared in `gpu_dispatch::SITES` under `arg.wide_exp`, so either way the
    // seconds stay visible to the apportionment.
    //
    // Election, not outcome: a `.cu` wrapper that nulls falls back silently and
    // still accrues under the `.gpu` key. That is the reading — a `.gpu` bucket
    // as slow as the host one IS the fall-through report.
    let key = if cfg!(any(feature = "cuda", feature = "cuda_kernels"))
        && point.len() >= crate::sumcheck_ext::GPU_MIN_VARS
    {
        "sub.wexp.eval.gpu"
    } else {
        "sub.wexp.eval"
    };
    let value = crate::profile::timed(key, || {
        crate::sumcheck_ext::eval_base_at_ext_multi(&sc_pub, std::slice::from_ref(&point))[0]
    });
    let scaled_claim = EvalClaim { value, point };
    (scaled_claim, WideExpMatrixProofExt { s_max, rho })
}


#[cfg(test)]
mod tests;
