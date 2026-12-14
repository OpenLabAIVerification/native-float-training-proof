//! The FORWARD-ONLY device-RESIDENT faithful whole-model INFERENCE prove — the
//! project's *inference* full-residency overhead target (distinct from the
//! training SGD-step spine; see `RESIDENT_PROVER_ARCH.md`).
//!
//! It stacks the resident FAITHFUL forward blocks — the GQA attention block
//! ([`crate::resident::attn::block::resident_attn_block_forward`]) and the SwiGLU
//! MLP block ([`crate::resident::mlp::block::resident_mlp_block_forward`]) — into a
//! WHOLE-MODEL forward pass and proves the final logits, exactly mirroring the
//! layer-STACKING pattern of
//! [`crate::resident::spine::whole_model::resident_whole_model_forward`]:
//!
//! ```text
//!   x0 = embedding(tokens)                         (one-time H→D)
//!   for layer l in 0..L:
//!       x2 = attn_block_forward(x)                 (GQA: rmsnorm→QKV→softmax→O-proj+residual)
//!       out = mlp_block_forward(x2)                (SwiGLU: rmsnorm→gate/up→silu→down)
//!       x  = cast(x2 + out)                        (MLP residual + re-embed to bf16)
//!   normed = rmsnorm(x)                            (final norm)
//!   logits = normed · W_unembᵀ                     (unembed GEMM)
//!   PROVE the logits claim (restrict rows → resident product sum-check)
//! ```
//!
//! **NO backward / NO SGD** — this is pure inference. Only the FORWARD paths of
//! the resident blocks are reused.
//!
//! **The residency invariant (arch, authoritative here):** the WHOLE forward runs
//! inside ONE [`GpuPipeline`] scope, so every activation (`n1`, Q/K/V, scores,
//! exp, av, `attn`, `x2`, the SwiGLU intermediates, the residual, the final norm,
//! the logits) chains device-to-device as a resident [`DeviceResident`] handle and
//! NEVER re-crosses PCIe between layers. The ONLY things that cross the bus are:
//!   * H→D — the one-time weight / input / public-table uploads (embedding x0, each
//!     layer's fp8 Q/K/V/O + gate/up/down + SiLU table, the unembed W_unemb) plus
//!     the head's two eq-vectors and the per-round Fiat–Shamir challenges;
//!   * D→H — the final logits sum-check's round-polys (the transcript), and,
//!     accounted SEPARATELY, the softmax REVEALS (per-row denominators + requant
//!     q/rem) that legitimately leave the device because they are absorbed into the
//!     transcript (a reveal, NOT a residency round-trip).
//! The [`TransferLedger`] gate pins exactly this across the whole model.
//!
//! **HONESTY — provisional wall-clock, authoritative ledger.** The resident blocks
//! chain device-to-device *in the CPU model* (the `gpu_pipeline` mirror is the
//! bit-exact oracle). The physical device-pointer flip that lets the Ozaki GEMM
//! consume a resident operand WITHOUT rebuilding the host mirror is a separate
//! in-flight change (today the GEMM re-uploads its operands from the mirror). So
//! the bench's WALL-CLOCK ms/tok is **PROVISIONAL (mirror-inflated)** — it is the
//! CPU-oracle timing, not yet the faithful device number. The **transfer LEDGER is
//! AUTHORITATIVE**: it already reflects the true residency (only weights + FS
//! scalars + reveals cross). The SAME bench yields the faithful ms/tok once the
//! device-pointer threading lands — no rework.
//!
//! Bit-exactness (non-negotiable): the resident chain and an independent reference
//! (the already-validated public block references
//! [`crate::resident::attn::block::attn_block_forward_reference`] /
//! [`crate::resident::mlp::block::mlp_forward_reference`], which use naive field
//! GEMMs + the identical wide_exp / RoPE / SiLU / rmsnorm specs) run the identical
//! op sequence, so the value the transcript absorbs cannot depend on residency.
//! Gated on the CPU mirror + ledger WITHOUT a GPU; under `cuda_kernels` the same op
//! sequence runs on the device kernels and the ledger counts are the cudaMemcpy
//! volume there.

#[cfg(feature = "cuda_kernels")]
mod fwdmod_hook;
use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{
    DeviceResident, GpuPipeline, ResidentSumcheck, TableKind, TransferLedger, WeightSite,
    BASE_ELEM_BYTES, EXT_ELEM_BYTES,
};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcs};
use crate::resident::attn::block::{attn_block_forward_reference, AttnDims, HeadW, KvW};
use crate::resident::attn::ops::RequantCell;
use crate::resident::mlp::block::mlp_forward_reference;
use crate::resident::mlp::ops::canonical;
use crate::rope::RopeConfig;
use crate::scale::Frac;
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use crate::attention::AttentionConfig;
use ark_ff::Zero;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// Dims + weights for a whole-model faithful inference forward.
// ---------------------------------------------------------------------------

/// **THE GENERATION-ONLY K/V CACHE** (`ZKML_KV_GEN`).
///
/// It exists so the GENERATOR — the forward that picks tokens — stops being `R`
/// full-window forwards. It is **never a witness**: what gets proved is still ONE
/// prefill over the finished window, and the prover's argmax check refuses the
/// run if the cached generator picked different tokens. That is option A of the
/// decision in `docs/findings/run-is-witness-built.md` §8 (issue #62 is option B,
/// where per-row scales would make the cached values bit-exact and the captures
/// themselves the witness).
///
/// **Why it can only be a heuristic, stated where it is built.** Every activation
/// tensor here is quantized with ONE exponent taken over the WHOLE tensor
/// (§1's 38 sites). A step for row `p` sees rows `0..=p`; the final prefill sees
/// all `S`. So a cached row's stored integers need not be the prefill's, and a
/// divergence is possible in principle. It costs a REFUSED RUN, never a wrong
/// proof.
///
/// Two modes, one type:
/// * `pos == None` — **FILL**. An ordinary full-window forward that additionally
///   records every layer's K/V. Bit-identical to the same forward without a
///   cache: nothing is read back, only written out.
/// * `pos == Some(p)` — **STEP**. ONE query row at absolute position `p`. Its own
///   K/V are spliced into slot `p` and it attends over the PADDED cache with the
///   causal mask row of `p`, so the stale slots above `p` are swamped exactly as
///   they are in a full-window forward (`CAUSAL_MASK_MAGNITUDE_LOG2`) and
///   contribute an exactly-zero `exp` — which is the reason a stale tail is
///   harmless rather than merely small.
///
/// The cache is a FIXED PADDED `2^n_kv_vars`, never a growing buffer: every
/// resident buffer is indexed by log2 variable counts and a `p+1`-row prefix is
/// not expressible (`run-is-witness-built.md` §6.2).
pub struct KvCache {
    /// log2 of the PADDED key axis — the whole window, not the filled prefix.
    pub n_kv_vars: usize,
    /// `None` = FILL, `Some(p)` = STEP at absolute position `p`.
    pub pos: Option<usize>,
    /// `[layer][kv group]`. Sized by [`KvCache::new`], filled by a FILL forward.
    pub layers: Vec<Vec<KvSlot>>,
}

/// One kv-group's cached K/V for one layer: the ROPED, fp8-CAST K and the fp8-cast
/// V — i.e. exactly the two buffers the score and `av` GEMMs contract, not the
/// pre-cast wide ones. Both the field embedding (the GEMM operand) and the `Fp8`
/// codes (which the operand-scale hints are read off) are kept, because the
/// forward reads both.
#[derive(Default, Clone)]
pub struct KvSlot {
    pub k: Vec<B>,
    pub k_q: Vec<Fp8>,
    pub v: Vec<B>,
    pub v_q: Vec<Fp8>,
}

impl KvCache {
    pub fn new(dims: InferenceDims) -> Self {
        Self {
            n_kv_vars: dims.n_s_vars,
            pos: None,
            layers: (0..dims.n_layers).map(|_| vec![KvSlot::default(); dims.n_kv_heads]).collect(),
        }
    }
}

/// One layer's slice of the cache, as the attention block sees it.
struct KvView<'a> {
    slots: &'a mut [KvSlot],
    n_kv_vars: usize,
    pos: Option<usize>,
}

/// Log2 dimension bundle + head counts for the whole model.
///
/// `PartialEq` is derived because a RUN has to be able to ask whether two of its
/// steps describe the same model ([`crate::train_run::verify_run`], red-team
/// round 13). It could not, until round 13: the type that NAMES the architecture
/// was not comparable, which is a small but exact measure of how much the
/// cross-step obligation had been thought about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceDims {
    pub n_layers: usize,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

impl InferenceDims {
    #[inline]
    pub fn s(&self) -> usize {
        1 << self.n_s_vars
    }
    #[inline]
    pub fn dm(&self) -> usize {
        1 << self.n_model_vars
    }
    #[inline]
    pub fn df(&self) -> usize {
        1 << self.n_ff_vars
    }
    #[inline]
    pub fn dh(&self) -> usize {
        1 << self.n_dim_vars
    }
    #[inline]
    pub fn vocab(&self) -> usize {
        1 << self.n_vocab_vars
    }
    #[inline]
    fn attn_dims(&self) -> AttnDims {
        AttnDims {
            n_s_vars: self.n_s_vars,
            n_model_vars: self.n_model_vars,
            n_dim_vars: self.n_dim_vars,
            n_q_heads: self.n_q_heads,
            n_kv_heads: self.n_kv_heads,
        }
    }
}

/// One transformer layer's fp8 weights: per-q-head Q/O ([`HeadW`]), per-kv-group
/// K/V ([`KvW`]), the SwiGLU gate/up/down projections, the SiLU gather table (a
/// public dyadic field table), and the two per-row RMSNorm rsqrt scalars (the
/// arch-sanctioned O(seq) host math — integer-valued here so the fp8 casts stay
/// exact dyadics through the whole chain).
pub struct LayerWeights<'a> {
    pub heads: Vec<HeadW<'a>>,
    pub kv: Vec<KvW<'a>>,
    pub wgate: &'a [Fp8],
    pub wup: &'a [Fp8],
    pub wdown: &'a [Fp8],
    pub silu_table: &'a [B],
    pub attn_r: &'a [B],
    pub mlp_rf: &'a [B],
    /// **THE PER-TENSOR EXPORT SCALES** (wall #5a). The exporter stores
    /// `code = fp8(w_real·2^s)`, so the tensor this layer actually multiplies is
    /// `code·2^-s`; without them the forward runs `2^8`–`2^12` too large at every
    /// projection and proves a DIFFERENT MODEL (STATUS.md Table 3).
    /// [`crate::scale::WeightScales::NONE`] for a fixture that quantized
    /// `w_real` directly.
    pub scales: crate::scale::WeightScales,
}

/// Outcome of one whole-model faithful inference forward prove.
pub struct InferenceForwardOutcome {
    /// Final logits (`s × vocab`, row-major) — read via `host_view`, no bus cost.
    pub logits: Vec<B>,
    /// Proven logits claim (restricted rows → resident product sum-check).
    pub rs: ResidentSumcheck,
    pub verified: bool,
    /// Full transfer ledger for the whole model (AUTHORITATIVE residency measure).
    pub ledger: TransferLedger,
    /// Bytes that legitimately left the device as transcript REVEALS (per-layer
    /// softmax denominators + requant q/rem) — NOT residency round-trips.
    pub reveal_d2h_bytes: usize,
}

// ---------------------------------------------------------------------------
// Small helpers (forward-only copies of the resident blocks' private helpers, so
// this module does not have to edit them).
// ---------------------------------------------------------------------------

// Per-thread test override for the head-fold decision (None = read the env). A
// thread-local (not a global) so the bit-exact fold test can force the fold on
// ITS thread WITHOUT racing the other inference tests under the parallel runner.
thread_local! {
    static FOLD_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the head builds the logits-claim operands via the FOLD reduction
/// (restrict `normed` rows first, then GEMV through `W_unemb`) instead of
/// materializing the full logits GEMM. Env `ZKML_INFERENCE_FOLD_HEAD=1`, or the
/// thread-local test override.
fn fold_head_enabled() -> bool {
    FOLD_OVERRIDE.with(|c| c.get()).unwrap_or_else(|| crate::runtime::flag("ZKML_INFERENCE_FOLD_HEAD"))
}

/// Field embedding of an fp8 slice.
///
/// KEYED `hst.fp8_field` (M0 instrumentation): this runs once per weight tensor
/// per layer per forward — `3·dm·d_ff + (2·n_q + 2·n_kv)·dm·dh` host conversions
/// per layer — entirely OUTSIDE the `res.upload` scope that follows it, so it was
/// part of M0's 63% unkeyed residue on the resident path. Leaf key: calls no other
/// keyed op.
fn fp8_field(w: &[Fp8]) -> Vec<B> {
    crate::profile::timed("hst.fp8_field", || w.iter().map(|q| q.to_field::<B>()).collect())
}

/// The exact signed integer of a field value known to be a dyadic at `frac`.
///
/// Callers hand the WHOLE buffer and its site name, not one element, because of
/// what this assert used to do at full width: the real-checkpoint L=16 run died
/// HERE, on a bare `.expect`, with no site, no frac and no range — before the
/// `[EXPONENT]` diagnostic could print anything, so the full-width budget gap was
/// left UNMEASURED (STATUS.md Table 3's last paragraph). `scale::guard_budget`
/// had already been given the treatment this was missing; this is the same
/// treatment, at the other assert.
pub(crate) fn dyadic_ints(vals: &[B], frac: u32, site: &str) -> Vec<i128> {
    // PAR: a pure elementwise decode over an O(H·s^2) reveal buffer (`hst.num_int`,
    // 13.0 s at the box's L=4 seq 4096 and linear in L). `par_iter().enumerate()`
    // is INDEXED, so `collect` preserves order exactly and no value moves.
    // The one behavioural difference is in the PANIC path: with several threads
    // racing, the element reported is no longer necessarily the lowest-indexed
    // failing one. That is fine here and the message already says why — the
    // buffer-wide reading below, not the first offender, is the diagnosis.
    use rayon::prelude::*;
    vals.par_iter()
        .enumerate()
        .map(|(i, &field)| {
            let (sign, mag) =
                crate::wide::decompose_exact_dyadic::<B>(field, frac, crate::scale::MANTISSA_BITS)
                    .unwrap_or_else(|| {
                        // The buffer-wide reading, not the one element that
                        // happened to be refused first — which after tightening is
                        // not necessarily the worst one. Same argument, and the
                        // same helper, as `scale::cast_site_diagnosis`.
                        let need = crate::scale::required_mantissa_bits(vals, crate::scale::Frac(frac));
                        let (shared, mag_bits, offgrid) = crate::scale::buffer_budget(vals, 62);
                        panic!(
                            "{site}: element {i} of {} does not decode as an exact dyadic at the \
                             declared frac {frac}. Buffer-wide at that frac it needs \
                             {need} mantissa bits against the {}-bit budget; a scan reads \
                             shared_frac {shared}, shared_mantissa_bits {mag_bits}, \
                             offgrid {offgrid}/{}. TWO faults produce this and they need \
                             OPPOSITE fixes: (A) the REPRESENTATION WALL — the values are real \
                             and too wide, cured only by a ROUNDING (an operand-edge fp8 cast \
                             on the tensor feeding this site, CODESIGN §2.1, or a bf16 \
                             renormalisation before it); the tell is offgrid == 0 and \
                             magnitudes CLUSTERED near {need}. (B) a WRONG UPSTREAM EXPONENT — \
                             the buffer is not a dyadic at this declaration at all, so no \
                             rounding helps; the tell is offgrid > 0, or readings spread up \
                             against 63-64 because an aliased element is uniform in the \
                             centred range. Do NOT raise MANTISSA_BITS: 63 and 64 are vacuous \
                             over Goldilocks.",
                            vals.len(),
                            crate::scale::MANTISSA_BITS,
                            vals.len(),
                        )
                    });
            if sign {
                -(mag as i128)
            } else {
                mag as i128
            }
        })
        .collect()
}

/// Finest frac across an fp8 slice (the exact-integer mantissa denominator).
///
/// KEYED `hst.fp8_frac` — a full O(n) host scan of every weight tensor, run
/// per-GEMM (several times per head per layer, on the same weights), and unkeyed
/// before the M0 instrumentation pass. Leaf key.
fn fp8_finest_frac(v: &[Fp8]) -> u32 {
    // **THE HAND-COPIED SERIAL TWIN IS GONE.** `scale::quantized_frac` is the same
    // function — its own doc names this call site as one of the five twins it
    // "replaces … kept bit-compatible with them so a call site can be switched one
    // at a time" — except that it takes the `par_iter` branch above `PAR_MIN`.
    // This one did not, and it is called ~160 times per attention block on
    // `d_model·d_head = 131 072`-element WEIGHT tensors (`weight_frac`, the K/V/Q
    // casts, the two `Wo` reads): ~21 M single-threaded element reads per layer,
    // ~335 M per forward, all of it inside the keyed `hst.fp8_frac` leaf.
    //
    // BIT-IDENTICAL, not approximately: the per-element map is the same three
    // lines and the reduction is `max` over `u32` — associative and commutative —
    // so the answer cannot depend on visiting order or on the split. The standing
    // evidence is the six `fs_transcript_fingerprint_golden*` tests: this frac is
    // a DECLARED exponent, it reaches the transcript, and a changed answer moves
    // every one of them.
    //
    // The key stays: `hst.fp8_frac` is how the win is read off a `ZKML_PROFILE=1`
    // run, and a leaf that vanished would look like a win in the residue instead.
    //
    // **AND THE CENSUS KEY, since 2026-09-23.** Keyed seconds said WHAT this cost
    // (29.64 s, 25.8% of the lazy generation arm on the RTX PRO 6000); nothing
    // said how many times it was reached, because a leaf with no `Probe` is
    // indistinguishable from a leaf that never ran. The probe supplies the
    // denominator — 45 056 visits at L=16 seq 32, 16 generated tokens — and
    // `SITES`' `Kernel::None` entry carries the measured verdict on why it was
    // not a kernel. **The 25.8% is PRE-FIX**, and the denominator did NOT fall:
    // hoisting was REFUTED and 45 056 is still the count. What fell is the cost
    // per call — 0.02 s / 0.0% of the wall on the box, 2026-09-24
    // (`docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §9.1, §9.8).
    let _dp = crate::gpu_dispatch::Probe::new("hst.fp8_frac");
    crate::profile::timed("hst.fp8_frac", || crate::scale::quantized_frac(v).get())
}

/// **THE ALPHABET FRAC OF AN fp8 ACTIVATION OPERAND, AS THE LEDGER WILL READ
/// IT** — the prover-side twin of `resident::model::sound::revealed_frac`.
///
/// On the reveal arm that is `quantized_frac` of the cast's targets, which is
/// exactly [`fp8_finest_frac`]. On the COMMITTED arm the proof carries no
/// targets, so both sides take the format's finest grid instead
/// (`resident::model::sound::committed_alphabet_frac`, and read its doc for why
/// that is a public constant rather than a declaration). The two sides agree
/// because they call the SAME discharge predicate on the same three public
/// inputs — a capture that guessed would be refused by the very equality row
/// this feeds.
///
/// `n` is the cast's element count and `target_frac` the frac its TARGETS are
/// stated at, i.e. the two the dispatch keys on.
fn ledger_operand_frac(n: usize, target_frac: u32, q: &[Fp8]) -> u32 {
    use zkml_reduction::resident::reduce::{committed_cast_discharge, CastSite};
    debug_assert!(n.is_power_of_two());
    if zkml_reduction::skel::stages().full
        || committed_cast_discharge::<Fp8>(
            CastSite::CommittedEligible,
            n.trailing_zeros() as usize,
            target_frac,
        )
    {
        return zkml_reduction::resident::model::sound::committed_alphabet_frac().get();
    }
    fp8_finest_frac(q)
}

/// [`ledger_operand_frac`]'s bf16 twin — the alphabet frac of a bf16 cast
/// OUTPUT as the ledger will read it: `quantized_frac` of the targets on the
/// reveal arm, the FORMAT BOUND `committed_cast_lean::bf16_alphabet_frac`
/// where the site took the bf16 committed discharge (`ZKML_COMMITTED_BF16`).
/// Same predicate both sides, same three public inputs.
///
/// `n` is the cast's element count and `target_frac` the frac its targets are
/// stated at — `attn_frac` at `attn.x2`, `out_target` at `mlp.out`, `x3_frac`
/// at `layer.x3`.
fn ledger_bf16_frac(n: usize, target_frac: u32, q: &[Bf16]) -> u32 {
    debug_assert!(n.is_power_of_two());
    if bf16_cast_committed(n, target_frac) {
        return zkml_reduction::committed_cast_lean::bf16_alphabet_frac(target_frac);
    }
    crate::scale::quantized_frac(q).get()
}

/// Does a bf16 residual-stream cast of `n` elements at `target_frac` take the
/// committed discharge? The dispatch's own predicate, so the forward's
/// declarations and the proof's arm cannot disagree.
fn bf16_cast_committed(n: usize, target_frac: u32) -> bool {
    use zkml_reduction::resident::reduce::{committed_cast_discharge, CastSite};
    zkml_reduction::skel::silu_swap_on()
        || committed_cast_discharge::<Bf16>(
            CastSite::CommittedEligible,
            n.trailing_zeros() as usize,
            target_frac,
        )
}

/// The EFFECTIVE frac of a per-tensor-scaled fp8 weight tensor — its code grid
/// ([`fp8_finest_frac`]) shifted by the exporter's scale `s`, because the tensor
/// the GEMM multiplies is `code·2^-s` (wall #5a; see
/// [`crate::scale::WeightScales`]). The verifier's mirror is
/// `resident::model::sound::layer_leaf_fracs`, and the two must not drift.
fn weight_frac(w: &[Fp8], s: i32) -> u32 {
    let base = if crate::resident::model::sound::active_weight_fracs().is_declared() {
        Frac(9)
    } else {
        Frac(fp8_finest_frac(w))
    };
    crate::scale::scaled_weight_frac(base, s).get()
}

/// Reassemble the requant quotient field value `q·2^-attn_frac`.
fn requant_val(cell: &RequantCell, inv2: B) -> B {
    if cell.q_sign {
        -B::from(cell.q_mag) * inv2
    } else {
        B::from(cell.q_mag) * inv2
    }
}

/// Public `WideExpTables` cache keyed by `WideExpConfig` fields (public constants, 0 secrets).
pub(crate) fn cached_wide_exp_tables(cfg: crate::wide_exp::WideExpConfig) -> WideExpTables<B> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (u32, u32, u32, u32);
    static CACHE: OnceLock<Mutex<HashMap<Key, WideExpTables<B>>>> = OnceLock::new();
    let key = (cfg.digit_bits, cfg.num_digits, cfg.frac_bits, cfg.out_frac_bits);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let built = WideExpTables::<B>::new(cfg);
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    g.entry(key).or_insert_with(|| built.clone()).clone()
}

/// Public causal mask `(B, canonical u64)` cache keyed by `(s, sk, dpos)` (0 secrets).
pub(crate) fn cached_causal_mask(
    s: usize,
    sk: usize,
    dpos: Option<usize>,
) -> (std::sync::Arc<Vec<B>>, std::sync::Arc<Vec<u64>>) {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    type Key = (usize, usize, Option<usize>);
    type Val = (Arc<Vec<B>>, Arc<Vec<u64>>);
    static CACHE: OnceLock<Mutex<HashMap<Key, Val>>> = OnceLock::new();
    let key = (s, sk, dpos);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return (Arc::clone(&hit.0), Arc::clone(&hit.1));
    }
    let mask_off = -pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mask_off_u = crate::gpu_ref_models::to_u64(mask_off);
    let mut mask = vec![B::from(0u64); s * sk];
    let mut mask_u = vec![0u64; s * sk];
    if s * sk >= (1 << 16) {
        use rayon::prelude::*;
        mask.par_chunks_mut(sk)
            .zip(mask_u.par_chunks_mut(sk))
            .enumerate()
            .for_each(|(i, (row, row_u))| {
                let qi = dpos.unwrap_or(i);
                if qi + 1 < sk {
                    row[qi + 1..].fill(mask_off);
                    row_u[qi + 1..].fill(mask_off_u);
                }
            });
    } else {
        for i in 0..s {
            let qi = dpos.unwrap_or(i);
            if qi + 1 < sk {
                mask[i * sk + qi + 1..(i + 1) * sk].fill(mask_off);
                mask_u[i * sk + qi + 1..(i + 1) * sk].fill(mask_off_u);
            }
        }
    }
    let built = (Arc::new(mask), Arc::new(mask_u));
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    let entry = g.entry(key).or_insert_with(|| (Arc::clone(&built.0), Arc::clone(&built.1)));
    (Arc::clone(&entry.0), Arc::clone(&entry.1))
}

/// Below this many elements the serial `scale::rmsnorm_row_scales` runs as is.
const ROWSCALE_PAR_MIN: usize = 1 << 16;

/// [`crate::scale::rmsnorm_row_scales`] with the per-row RMS scan spread over
/// the rayon pool. W7B: the serial scan was 80 ms per RMSNorm site at 4096 x
/// 2048, twice per layer, on the critical path of the forward.
///
/// BIT-IDENTICAL by construction: row `i` is summed by the same sequential
/// `f64` fold over `x[i*cols..(i+1)*cols]` in the same order, so only the
/// rows run concurrently. `k` and every `r_i` then come from the same
/// `row_scale_frac` and the same expression as the serial rule. A refusal
/// (no shared `k`) is delegated to the serial function so the panic text is
/// the one the serial rule has always printed. Gated by
/// `the_parallel_row_scale_scan_equals_the_serial_rule`.
pub(crate) fn rmsnorm_row_scales_par(
    x: &[B],
    frac: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    use rayon::prelude::*;
    // A bad shape also goes to the serial rule, which refuses it by name.
    if target_bits == 0 || rows < 2 || x.len() < ROWSCALE_PAR_MIN || x.len() != rows * cols {
        return crate::scale::rmsnorm_row_scales(x, frac, rows, cols, target_bits);
    }
    let unit = 2f64.powi(-(frac.0 as i32));
    let rms: Vec<f64> = (0..rows)
        .into_par_iter()
        .map(|i| {
            let ms: f64 = x[i * cols..(i + 1) * cols]
                .iter()
                .map(|&v| {
                    let m = crate::wide::decompose_exact_dyadic::<B>(v, frac.0, 64)
                        .map_or(0u64, |(_, m)| m);
                    let a = m as f64 * unit;
                    a * a
                })
                .sum::<f64>()
                / cols as f64;
            ms.sqrt()
        })
        .collect();
    let Some(k) = crate::scale::row_scale_frac(&rms, target_bits) else {
        return crate::scale::rmsnorm_row_scales(x, frac, rows, cols, target_bits);
    };
    let two_k = 2f64.powi(k.0 as i32);
    let r = rms
        .iter()
        .map(|&rms_i| {
            let scale = if rms_i > 0.0 { two_k / rms_i } else { two_k };
            let rm = (scale.round().max(1.0) as u64) | 1;
            crate::wide::fixed_point_to_field::<B>(false, rm, k.0)
        })
        .collect();
    (r, k)
}

/// The SiLU/dSiLU gather permutation from the (resident) gate activation.
/// The device SiLU gather (`silu_gather_fused`) runs only under the open profile: its
/// quantize core branches on the gate value and the table is read at a gate-derived
/// index (R-SC5), so a hiding profile keeps the host path and is refused by name.
pub(crate) fn silu_fused_allowed() -> Result<(), String> {
    zkml_reduction::skel::open_profile_ok()
        .and_then(|()| crate::v4_route::open_only())
        .map_err(|e| format!("fwd.mlp.silu device gather refused: {e}"))
}

/// KEYED `hst.silu_perm` — the SiLU gather index extraction, `rows·d_ff` host
/// quantizations per MLP block. Leaf key.
///
/// THE MAP IS `resident::mlp::sound::silu_index`, verbatim — the verifier's copy
/// of this gather ([`crate::resident::mlp::sound::silu_spec_of`]) calls the same
/// function on the same two public exponents, so the forward and the statement
/// cannot drift. It is a MONOTONE QUANTIZATION of the true pre-activation
/// `gate·2^-σ` onto the fp8 alphabet, NOT the pre-RT45
/// `canonical(gate·2^-σ) mod len` (which was a hash of the field element — read
/// the mechanism note above `silu_index`).
///
/// `gate_frac` is the exponent the gate's field elements are exact dyadics at;
/// `gate_shift` is the INPUT operand edge's per-tensor scale `σ` (wall #5b),
/// paid back here because a nonlinearity cannot pass a scale through.
fn derive_perm(gate: &[B], table_len: usize, gate_frac: u32, gate_shift: i64) -> Vec<usize> {
    assert_eq!(
        table_len,
        crate::resident::mlp::sound::SILU_TABLE_LEN,
        "the SiLU table has one entry per fp8 bin"
    );
    crate::profile::timed("hst.silu_perm", || {
        if crate::cast::fwd_map_par_on() {
            silu_perm_par(gate, gate_frac, gate_shift, crate::cast::FWD_MAP_MIN_LEN)
        } else {
            gate.iter()
                .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, gate_shift))
                .collect()
        }
    })
}

/// [`derive_perm`]'s map as an indexed collect. `silu_index` is total.
fn silu_perm_par(gate: &[B], gate_frac: u32, gate_shift: i64, min_len: usize) -> Vec<usize> {
    use rayon::prelude::*;
    gate.par_iter()
        .with_min_len(min_len)
        .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, gate_shift))
        .collect()
}

/// The minimal frac `f` at which every value is an EXACT dyadic **of bounded
/// magnitude** (so `cast_values` neither overflows nor rejects it). A
/// deterministic function of the data — the resident chain and the reference call
/// it identically at the inter-layer residual re-embed, so both pick the same cast
/// frac and the whole chain stays bit-exact.
///
/// ## The magnitude bound is the whole content of this function
/// The search asks [`decompose_exact_dyadic`](crate::wide::decompose_exact_dyadic)
/// whether `x·2^f` is a small integer. Over Goldilocks (one 64-bit limb) the
/// "does it fit a u64" limb check is vacuous and a 63-bit cap only rejects the
/// half of the field nearest `±p/2`, so the field image of a genuine fraction
/// `m·2^-k` answers YES at `f = 0` about half the time: e.g. `3/4` maps to
/// `(3p+1)/4 ≈ 1.38e19`, whose centered form is `−4.6e18`, comfortably inside a
/// 63-bit magnitude. The 63-bit scan this function used to run therefore returned
/// `f = 0` for essentially any activation — MEASURED at **all six call sites**, in
/// both the resident chain and the independent reference (see
/// `finest_frac_is_bounded_not_aliased`). So the bound is not a heuristic
/// tightening; it is the only thing that makes the question meaningful.
///
/// ## Why `FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX ≤ 62` makes the answer UNIQUE
/// Suppose `x = m·2^-f = m'·2^-f'` in the field with `f' < f ≤ FINEST_FRAC_MAX`
/// and `|m|, |m'| < 2^MAG_BITS`. Then `m'·2^(f-f') ≡ m (mod p)` with both sides of
/// magnitude `< 2^(MAG_BITS + MAX) ≤ 2^62 < p/2`, so they are equal as INTEGERS:
/// an earlier acceptance is a genuine (coarser) dyadic representation of the same
/// rational, never a false positive. Hence the per-element loop returns each
/// element's true minimal frac, and at the returned shared `F` every element is
/// `±m_i·2^(F-f_i)·2^-F` with magnitude `< 2^62` — still an exact u64 dyadic that
/// the downstream 63-bit decompose in `cast_values` accepts. (This is the same
/// argument, and the same constants, as the already-fixed twin
/// `resident::model::faithful::field_finest_frac`.)
///
/// ## Why 32 bits is the right cap for these ACTIVATIONS
/// The twin was written for fp8-derived WEIGHTS. These six sites see attention /
/// MLP block outputs instead, so the cap was re-measured rather than assumed. Over
/// the whole-model gate the bounded answer is **identical for every cap in
/// {16, 24, 32, 40}**: fracs land in `0..=7` and the magnitude realised at the
/// returned frac never exceeds 16 bits. The answer is thus insensitive to the cap
/// across a 24-bit-wide window, and 32 sits in the middle of it with ~16 bits of
/// magnitude headroom and 23 fracs of scale headroom before the assert fires,
/// while still satisfying `32 + 30 = 62` exactly. A cap of 40 would also work
/// numerically but leaves only `FINEST_FRAC_MAX = 22`, and a cap of 16 leaves no
/// magnitude headroom at all over the observed 16-bit maxima.
crate::field_bound! {
    /// Magnitude cap for the finest-dyadic-frac search (see the note above for
    /// where 32 comes from). TWIN of `resident::model::faithful::FINEST_FRAC_MAG_BITS`.
    ///
    /// At 32 the bound admits `2*2^32/p ~ 2^-31` of the field, which is the
    /// per-probe coin-flip probability the doc above quotes by hand — the
    /// generated fraction gate pins it.
    name: finest_frac_mag,
    bits: 32,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 1e-9,
    const_bits_ident: FINEST_FRAC_MAG_BITS,
    predicate_ident: finest_frac_mag_admits,
    test_mod_ident: finest_frac_mag_field_bound,
}

/// The widest frac the search may return: `FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX`
/// must stay inside `wide::CONST_EFFECTIVE_MAGNITUDE_BOUND` (62), so this is a
/// derived quantity and not an independent constant.
const FINEST_FRAC_MAX: u32 = crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND - FINEST_FRAC_MAG_BITS;

/// ## Why the search is a CONJUNCTION and not a per-element max (M0_REVIEW claim 6)
/// Identical treatment to the twin `resident::model::faithful::field_finest_frac`
/// (read the argument there): the per-element fast path — "already representable
/// at the running `best`, so skip" — is a modular coin flip (~2^-31 per probe at
/// this cap) for exactly the values that are supposed to PANIC, and one hit
/// silently lowers the frac for the whole buffer. Accepting an `f` only as a
/// CONJUNCTION over every element removes the exposure and is not slower
/// (`all` short-circuits). Same cap↔form coupling as
/// `examples/stark_train_model_bench.rs::finest_frac_bounded`.
///
/// KEYED `hst.finest_frac` (M0 instrumentation): the per-element dyadic scan run
/// at every inter-block residual re-embed. It is pure host work between two device
/// ops and was unkeyed. Leaf key.
///
/// # NO PRODUCTION CALLERS — DYADIC_REWORK.md replaced all six
///
/// The forward now obtains every exponent from the FORMAT
/// (`scale::quantized_frac`), from the analytic combinators, or from
/// `scale::tighten` of an analytic bound; the independent reference uses
/// `scale::observed_frac`. **Nothing in the dataflow calls this any more.** It is
/// kept, with its own regression tests, because it is the mechanism the rework
/// argues against, and because deleting it would collide with the concurrent fix
/// that owns its body. The reason it had to go is not performance: its
/// `MAG_BITS + MAX <= 62` uniqueness split reserves 30 of the 62 bits for the
/// frac, and the MLP residual legitimately needs frac 54 with a 56-bit mantissa
/// (measured at real 1B width), so no split of a 62-bit budget can accommodate
/// it. See DYADIC_REWORK.md §1.
///
/// # The `#[deprecated]` is a GUARD, not a style note
///
/// "Zero production callers" is a property of today's tree, and this repo's own
/// `fix-one-grep-for-siblings` lesson is that a deleted mechanism comes back
/// through a twin. Anything that re-links this — a new call site, a merge that
/// restores an old one — now warns at that call site by name, and the reason
/// travels with the warning. The regression tests below opt in explicitly with
/// `#[allow(deprecated)]`, which is the only sanctioned use.
#[deprecated(
    note = "DYADIC_REWORK.md §2.1 deleted the frac SEARCH. Its MAG_BITS + MAX <= 62 uniqueness \
            split reserves 30 of the 62 bits for the frac, and the MLP residual legitimately \
            needs a 56-bit mantissa, so no split can accommodate it — and the scan itself \
            aliases (~half of all genuine fractions answer f=0). Use scale::quantized_frac \
            (from the FORMAT), the scale combinators (analytic), scale::tighten / \
            scale::guard_budget (from an analytic bound), or scale::leaf_frac (class-1 leaves)."
)]
#[allow(dead_code)]
fn finest_dyadic_frac(vals: &[B]) -> u32 {
    let _g = crate::profile::scope("hst.finest_frac");
    use rayon::prelude::*;
    if let Some(f) = (0..=FINEST_FRAC_MAX).find(|&f| {
        vals.par_iter().all(|x| crate::wide::decompose_exact_dyadic::<B>(*x, f, FINEST_FRAC_MAG_BITS).is_some())
    }) {
        return f;
    }
    // No shared scale keeps every element under 2^FINEST_FRAC_MAG_BITS: fall back
    // to the per-element maximum (scanned from 0 — never probed at a running
    // `best`) and validate it against the 62-bit uniqueness budget.
    let mut best = 0u32;
    for &x in vals {
        if x.is_zero() {
            continue;
        }
        match (0..=FINEST_FRAC_MAX)
            .find(|&f| crate::wide::decompose_exact_dyadic::<B>(x, f, FINEST_FRAC_MAG_BITS).is_some())
        {
            Some(f) => best = best.max(f),
            None => {
                if crate::runtime::flag("ZKML_FRAC_TRACE") {
                    // What WOULD it take? Report the smallest (frac, magnitude
                    // bits) that represents this value, so the failure says
                    // whether the 62-bit uniqueness budget is merely split wrong
                    // or genuinely exceeded.
                    let found = (0..=62u32).find_map(|ff| {
                        crate::wide::decompose_exact_dyadic::<B>(x, ff, 62)
                            .map(|(_, m)| (ff, 64 - (m.max(1)).leading_zeros()))
                    });
                    match found {
                        Some((ff, mb)) => eprintln!(
                            "[FRAC] value needs frac={ff} magnitude_bits={mb} (sum={}) vs budget 62 \
                             [cap MAG={FINEST_FRAC_MAG_BITS} MAX={FINEST_FRAC_MAX}]",
                            ff + mb
                        ),
                        None => eprintln!("[FRAC] value is NOT an exact dyadic at ANY frac <= 62 (raw field product)"),
                    }
                }
                panic!(
                    "activation value is not an exact dyadic of magnitude < \
                     2^{FINEST_FRAC_MAG_BITS} at any frac ≤ {FINEST_FRAC_MAX}: either it is not a \
                     dyadic at all (a raw field product that was never cast/requantized), or the \
                     buffer's dynamic range exceeds the {} bits a 64-bit field carries at one \
                     shared scale",
                    FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
                );
            }
        }
    }
    assert!(
        vals.iter().all(|x| crate::wide::decompose_exact_dyadic::<B>(
            *x,
            best,
            FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
        )
        .is_some()),
        "the buffer's dynamic range exceeds {} bits at the shared frac {best}",
        FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX
    );
    best
}

// ---------------------------------------------------------------------------
// The resident forward blocks (forward-only, threaded through a SHARED pipeline).
// These reproduce the op ORDER of `resident_attn_block_forward` /
// `resident_mlp_block_forward` stage-for-stage, minus the per-block prove and
// minus creating a fresh pipeline: they consume the resident input handle `p`
// holds and produce a resident output handle, so activations never leave the GPU
// across layers.
// ---------------------------------------------------------------------------

/// REQUANT DOMAIN LEVER (`REQUANT_REVEAL.md` §8): requant `av` at `S × d_head`
/// instead of `U = av·Wo` at `S × d_model`.
///
/// **DEFAULT ON since 2026-09-17 (F1 adopted, Pierre's product decision).** It
/// is `d_model/d_head` = 32× fewer requant elements at real Llama-3.2-1B width,
/// and it is a MODEL-ARITHMETIC change — rounding does not commute across the
/// `Wo` projection — accepted under the repo's KL fidelity gate at
/// **KL(U‖head) = 1.395e-2 nats** at the output position, L=16 seq 512, real
/// width, argmax equal (`docs/findings/sequence-flat-attention.md` §7,
/// `logs/headdomain_ab_2026-09-16.log`). The in-suite expression of that gate is
/// `resident::model::sound::tests::the_requant_domain_swap_is_under_the_kl_gate`.
///
/// `ZKML_REQUANT_HEAD_DOMAIN=0` keeps the legacy `U`-domain arm. It is a
/// MEASUREMENT arm — the A/B that priced this lever, and the control every
/// two-arm gate runs — and NOT a compatibility arm: the accept set never moved
/// (both domains were always accepted, and the verifier derives which one ran
/// from the validated ledger row `attn.avn`, never from a flag or a wire
/// version), so there is nothing to stay compatible WITH.
///
/// Read ONCE, in the forward, and recorded in the capture as
/// [`AttnCapture::avn_frac`]; nothing downstream reads the environment, so the
/// prover, the verifier and the exponent ledger all consult one value.
pub fn requant_head_domain() -> bool {
    // Tests force it per-thread instead of mutating the environment (`set_var` is
    // unsafe in edition 2024, and the suite is multithreaded). Same shape as
    // `stark::requant_ext::cap_trace_on`.
    #[cfg(test)]
    if let Some(forced) = head_domain_force::forced() {
        return forced;
    }
    // VALUE-parsed, through the profile shim, like every other `S`-class reader
    // (FLAGS.md incident 1: a presence read makes `=0` mean ON, and this reader
    // WAS one). The polarity is the only thing that differs from the `committed_*`
    // readers: unset and the empty string are the CODE DEFAULT, which is now ON,
    // so only an explicit `0` turns the lever off.
    match zkml_reduction::privacy_profile::var("ZKML_REQUANT_HEAD_DOMAIN") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!(
                "ZKML_REQUANT_HEAD_DOMAIN={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

/// The verifier's refusal text for the legacy `U` domain at version 4 and later.
const U_DOMAIN_REFUSAL: &str = "requant in the U domain at statement version 4";

/// Refuse the `U` domain (`ZKML_REQUANT_HEAD_DOMAIN=0`) at statement version 4
/// and later, before the proof's first absorb; versions below 4 keep the arm.
pub(crate) fn refuse_u_domain(head_dom: bool, stmt_version: u8) {
    if !head_dom && zkml_verifier::fasr_next::base_version(stmt_version) >= zkml_verifier::fasr_next::STMT_V4 {
        panic!("{U_DOMAIN_REFUSAL}");
    }
}

#[cfg(test)]
pub(crate) mod head_domain_force {
    use std::cell::Cell;
    thread_local! {
        static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub fn forced() -> Option<bool> {
        FORCE.with(Cell::get)
    }
    /// RAII form of [`with`], for a whole test body: `let _u = guard(false);`
    /// pins the arm until the binding drops. Same thread-local, same restore.
    /// The closure form is still the right one inside a loop over both arms;
    /// this one is for a test whose WHOLE algebra belongs to one domain.
    pub struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(self.0));
        }
    }
    #[must_use = "the arm is restored when this binding drops, so `_ = guard(..)` pins nothing"]
    pub fn guard(v: bool) -> Guard {
        Guard(FORCE.replace(Some(v)))
    }

    /// Force [`super::requant_head_domain`] on THIS thread for the duration of
    /// `f`, restoring whatever was there before (so nesting and panics are safe).
    pub fn with<R>(v: bool, f: impl FnOnce() -> R) -> R {
        let prev = FORCE.replace(Some(v));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        FORCE.with(|c| c.set(prev));
        match out {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

/// **THE GENERATION K/V CACHE, ON OR OFF** (`ZKML_KV_GEN`, **DEFAULT OFF**).
///
/// **BACK TO OFF ON 2026-09-24, AND THE REASON IS A MEASUREMENT.** At the SHIPPED
/// demo shape — real Llama-3.2-1B, L=16, `d_model` 2048, seq 2^6 — the cached
/// generator picks a token the teacher-forced prefill does not, and the prover
/// REFUSES, on **11 of 21 demo questions (52%, Wilson 95% CI [32.4%, 71.7%],
/// per-position hazard 3.06%)**. A controlled A/B on two of them moves nothing
/// but this flag: q00 "Who is Margerite Yourcenar?" refuses at index 7 under
/// `=1` and PASSES under `=0`; q02 "What is a hash function?" refuses at index 6
/// under `=1` and PASSES under `=0`. The refusal does not MOVE, it VANISHES —
/// the cached generator emitted 7028 where the full-window loop emitted 5926 and
/// the prefill claimed 5926 both times. **The prover was right; the cached
/// generator was wrong.** Data: `refusal-0924/results.psv` (off-repo),
/// `docs/findings/teacher-forcing-refusal-rate-2026-09-24.md`.
///
/// **Price of OFF, measured on q00 (laptop):** 402.5 s of generation against
/// 190.5 s, i.e. **2.11x SLOWER generation**, about +6% of a ~720 s demo. That is
/// what a proof costs. A 52% refusal rate is not a cheaper proof, it is no proof.
///
/// **C-class on the STATEMENT axis and nowhere else.** It does not change WHAT
/// is proved — the proof is one prefill over the finished window either way, and
/// the prover's argmax check refuses a divergence rather than proving it
/// (`docs/findings/run-is-witness-built.md` §8, option A). It DOES decide
/// whether the demo emits a `.zkp` at all. Do not read "does not change what is
/// proved" as "safe to leave on"; that inference is exactly what flipped the
/// default on 2026-09-23.
///
/// **Why the acceptance criterion did not catch it.** The sweep that licensed
/// the flip (`the_kv_cached_generator_picks_the_same_tokens_as_the_full_window_loop`)
/// runs `n_s_vars 3..=6`, `n_layers in {1,2}`, `n_model_vars 2`, `n_ff_vars 3` —
/// `d_model` 4 and `d_ff` 8. The product is `d_model` 2048, `d_ff` 8192, L=16.
/// Whole-tensor exponent divergence is precisely what WORSENS with width and
/// depth, so a green toy sweep is NECESSARY AND NOT SUFFICIENT. The real-width
/// gate is
/// `tests/out_of_process_verify.rs::the_kv_cached_generator_agrees_at_real_width`,
/// `#[ignore]`d and expected RED until the cache is made exact.
///
/// **What the ON arm bought, and it was real** — this is not a bad lever, it is
/// an inexact one. At real Llama-3.2-1B width the host GEMM's cost used to be a
/// function of the WEIGHT operand and not of the query-row count: `matmul_int`
/// ran `to_small_ints` over B on EVERY call (16.8 M elements for one MLP
/// projection, 268 M for the unembedding) and parallelised over A's ROWS, so a
/// one-row GEMM paid the same scan single-threaded
/// (`kv-cache-generation-built.md` §6). Both halves of that are fixed —
/// `GpuPipeline::b_small_ints` hoists the scan and `matmul::matmul_int_pre`
/// splits the columns when the rows cannot fill the pool — and the cache now
/// wins on WORK and not merely on rows. MEASURED, real checkpoint, L=1 seq 32
/// `open`, generation isolated (`ZKML_GEN_ONLY=1`), medians of 3 interleaved
/// reps: **1.62x FEWER CPU-seconds** with the cache (118.3 s against 191.6 s)
/// and 1.98x less `res.witness_gemm`. At L=16 the cached arm is MEASURED at
/// 30.96 s/token against the pre-branch uncached 62.50 s/token. None of that is
/// retracted — it is a WALL-CLOCK claim, and it is simply not the axis that
/// decides the default. See `docs/findings/one-row-forward-2026-09-22.md` §5-§6.
///
/// Read ONCE per generation loop, not per step, so a run cannot be half-cached.
pub fn kv_gen_enabled() -> bool {
    // Per-thread in tests, for the same reason `requant_head_domain` is: the
    // suite is multithreaded and `set_var` is unsafe in edition 2024.
    #[cfg(test)]
    if let Some(forced) = kv_gen_force::forced() {
        return forced;
    }
    crate::runtime::flag("ZKML_KV_GEN")
}

#[cfg(test)]
pub(crate) mod kv_gen_force {
    use std::cell::Cell;
    thread_local! {
        static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub fn forced() -> Option<bool> {
        FORCE.with(Cell::get)
    }
    /// Force [`super::kv_gen_enabled`] on THIS thread for the duration of `f`,
    /// restoring whatever was there before (so nesting and panics are safe).
    pub fn with<R>(v: bool, f: impl FnOnce() -> R) -> R {
        let prev = FORCE.replace(Some(v));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        FORCE.with(|c| c.set(prev));
        match out {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }

    thread_local! {
        static CORRUPT: Cell<Option<usize>> = const { Cell::new(None) };
    }
    pub fn corrupt_row() -> Option<usize> {
        CORRUPT.with(Cell::get)
    }
    /// **THE TEETH TEST'S SEAM.** Corrupt cached K row `row` of layer 0, kv-group
    /// 0, on every decode STEP, so the cached generator picks tokens the
    /// teacher-forced prefill does not — which is the condition
    /// `zkml_prove_to_file`'s fail-closed check refuses on. Without this seam
    /// the refusal path is only reachable by finding a real divergence, i.e. it
    /// is untested exactly when it matters.
    pub fn with_corrupt_row<R>(row: usize, f: impl FnOnce() -> R) -> R {
        let prev = CORRUPT.replace(Some(row));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        CORRUPT.with(|c| c.set(prev));
        match out {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

/// One faithful GQA attention block forward, resident. Consumes the resident
/// input activation `x_dev` (`s × dm`, exact dyadic at `x_frac`) and produces the
/// resident block output `x2 = cast(x + attn)` (bf16). Accumulates the softmax
/// reveal bytes. Copy of `resident_attn_block_forward`'s forward body.
#[allow(clippy::too_many_arguments)]
fn attn_block_forward_resident(
    p: &mut GpuPipeline,
    x_dev: &DeviceResident<B>,
    x_frac: u32,
    r: &[B],
    heads: &[HeadW<'_>],
    kv: &[KvW<'_>],
    ws: crate::scale::WeightScales,
    rope_cfg: &RopeConfig,
    dims: AttnDims,
    reveal_d2h_bytes: &mut usize,
    capture: Option<&mut Option<AttnCapture>>,
    // **THE GENERATION-ONLY K/V CACHE** — see [`KvCache`]. `None` is every
    // pre-2026-09-22 caller and every proving caller, byte for byte unmoved.
    mut kv_cache: Option<KvView<'_>>,
    allow_dev_bf16: bool,
) -> (DeviceResident<B>, u32) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let group = dims.group();
    // THE ASYMMETRIC WINDOW, and it is the ONLY structural difference a decode
    // step makes: `s` query rows (1 on a STEP) against `sk` key rows (the padded
    // cache). On FILL and with no cache the two are the same number and every
    // expression below is the one that was there.
    let dpos = kv_cache.as_ref().and_then(|c| c.pos);
    let n_k_vars = match (&kv_cache, dpos) {
        (Some(c), Some(_)) => c.n_kv_vars,
        _ => dims.n_s_vars,
    };
    let sk = 1usize << n_k_vars;
    assert!(
        dpos.is_none() || (s == 1 && capture.is_none()),
        "a KV decode STEP is ONE query row and is never a witness — see KvCache"
    );
    assert!(dpos.is_none_or(|p| p < sk), "the decode position is inside the padded cache");
    // On a STEP the RoPE table is the one row at absolute position `pos`
    // (`n_seq_vars = 0`, `q_base = pos`) — the semantics copied from the old stark
    // decode path (`src/stark/attn/decode_ext.rs:324`).
    let rope_dec;
    let rope_cfg = match dpos {
        Some(pos) => {
            rope_dec = RopeConfig { n_seq_vars: 0, q_base: pos, ..*rope_cfg };
            &rope_dec
        }
        None => rope_cfg,
    };
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    // No-mirror TIMING (box, ZKML_TIMING_ONLY): every resident op returns an EMPTY
    // host mirror, so the forward chain must NEVER read an intermediate's
    // `host_view` / do host arithmetic on it. In timing we keep only DEVICE
    // handles flowing (GEMM → cast → transpose → restrict → sum-check) and stub
    // each non-GEMM stage (rmsnorm/RoPE/√d/exp/requant/residual) with a shaped
    // resident placeholder (`adopt_resident_base` of zeros) — device-pure. The
    // real non-GEMM device kernels are box-side (not exposed via `GpuPipeline`),
    // so timing omits their tiny O(seq··) cost. In the default ORACLE path
    // (`!timing` — the only path the GPU-free gates exercise) the host math runs
    // unchanged and byte-for-byte identical.
    let timing = p.is_timing_only();
    let cap_on = capture.is_some();
    // RESIDUE ATTRIBUTION (`profile::region`, not a profile KEY — see the module
    // section in `zkml-reduction/src/profile.rs`). `inference.layer` is 62% of
    // prove-only at the reference shape and a third of it is UNKEYED, i.e. host
    // work between the `res.*`/`hst.*` leaves. Regions are never summed into
    // `keyed`, so adding one cannot flatter the residue; it only says WHERE the
    // already-counted residue was.
    let rg = crate::profile::region("fwd.attn.pre");

    // KEYED `hst.attn_public` — the per-block public parameters: the wide-exp digit
    // tables and the s×s causal mask, both rebuilt on EVERY block (they are
    // layer-independent, which this key makes visible as a hoisting lever). Host
    // work between device ops; leaf key.
    // KEYED ON THE **KEY** AXIS: `exp_cfg`'s delta budget is a function of the
    // score-matrix width, so a decode step must take the FULL window's config or
    // its wide-exp table would not be the prefill's.
    let attn_cfg = AttentionConfig::with_causal(n_k_vars, dims.n_dim_vars, true);
    let (tables, (mask, mask_u64)) = crate::profile::timed("hst.attn_public", || {
        let tables = cached_wide_exp_tables(attn_cfg.exp_cfg);
        let pair = cached_causal_mask(s, sk, dpos);
        (tables, pair)
    });
    // DYADIC REWORK: `rope_out_frac` is NOT a constant `9 + table_frac`; it is the
    // analytic `mul(n1_s, w_s) + table_frac`, so it is computed below, once `n1_s`
    // exists. See the comment at its definition.

    // rmsnorm(x): row-scale by the host rsqrt scalar r → fp8 operand. The fp8 cast
    // needs a host mirror, so the normed rows are staged through an
    // `adopt_resident_base` (the sanctioned non-GEMM result). TIMING: the device
    // `rmsnorm_resident` consumes x_dev's resident handle (NO host read of x), then
    // a shaped placeholder is staged for the cast — device-pure.
    //
    // DYADIC REWORK (DYADIC_REWORK.md §2): the cast's declared frac is the
    // ANALYTIC frac of the row scale — `scale::rowscale(x_frac, frac(r))` — not
    // `x_frac`. `r` is a class-1 leaf, so its exponent is read once by the
    // mantissa-MINIMISING leaf scan (never a first-hit scan, which returns 0 for
    // half of all genuine fractions).
    let r_frac = crate::scale::leaf_frac(r).expect("rmsnorm rsqrt scalar r is a bounded dyadic leaf");
    let n1_frac = crate::scale::rowscale(Frac(x_frac), r_frac).get();
    let (n1_wide_dev, n1_op_dev, n1_fp8) = if timing {
        let _normed = p.rmsnorm_resident(x_dev, r, s, dm); // device rmsnorm (timed)
        let staged = p.adopt_resident_base(vec![B::from(0u64); s * dm]);
        let (op, q) = p.cast_resident::<Fp8>(&staged, n1_frac);
        (staged, op, q)
    } else {
        // With the witness oracle skipped the row scale runs on the device from the
        // resident input: no D2H of x, no host pass, no adopt (bit-exact field mul).
        let n1_dev = if p.skip_witness_oracle() && x_dev.on_device() {
            p.rmsnorm_resident(x_dev, r, s, dm)
        } else {
            // LAZY: `x_dev` is the previous layer's cast output, device-only. The row
            // scale needs it, so pay ONE D→H here and reuse it.
            let xv = p.materialize(x_dev);
            // KEYED `hst.rmsnorm_scale` — the host row-scale that stages the fp8 cast
            // operand in the oracle path (the device `rmsnorm_resident` is keyed
            // `res.rmsnorm`).
            let n1_wide: Vec<B> = crate::profile::timed("hst.rmsnorm_scale", || {
                (0..s)
                    .flat_map(|row| (0..dm).map(move |c| (row, c)))
                    .map(|(row, c)| xv[row * dm + c] * r[row])
                    .collect()
            });
            p.adopt_resident_base(n1_wide)
        };
        let (op, q) = p.cast_resident::<Fp8>(&n1_dev, n1_frac);
        (n1_dev, op, q)
    };
    // Known scale of the fp8-cast n1 activation (the `a` operand of every projection
    // GEMM); Some(0) under timing (placeholder fp8) — harmless, bit-exact either way.
    // PHASE-1 SITE B11: on the committed arm the ledger reads the format's grid,
    // not this buffer's — [`ledger_operand_frac`].
    let n1_s = ledger_operand_frac(s * dm, n1_frac, &n1_fp8);
    // DYADIC REWORK: the RoPE'd projection's frac is ANALYTIC —
    // `mul(n1_s, w_s) + rope_table_frac`, one shared (over-)declaration across Q
    // and K so the capture keeps carrying a single `rope_out_frac`. The old
    // hard-coded `9 + table_frac` assumed the fp8×fp8 projection landed on the fp8
    // grid floor; an fp8 PRODUCT lives at up to `9 + 9 = 18`, so the declaration
    // was up to 9 fracs too coarse and the cast aliased (cap 64) or, once A1 made
    // it checked, panicked.
    //
    // **READ EACH WEIGHT SLICE ONCE.** `weight_frac` is a pure function of
    // `(slice, scale)` and both are fixed for the whole block, yet every one of
    // these fracs was taken TWICE per forward: once here to build the shared
    // declaration, once again deeper in (the Wk GEMM below, `wv_s` in the kv
    // loop, the Wq GEMM in the head loop). At real 1B widths each call scans
    // `d_model · d_head = 131 072` fp8 codes, so the duplicate pass alone is
    // 48 calls × 131 072 = 6.29 M element reads per layer, **100.7 M per
    // forward** at L=16 — single-threaded, inside the keyed `hst.fp8_frac` leaf,
    // and a function of the CHECKPOINT ALONE
    // (`docs/findings/gpu-forward-residency-plan-2026-09-23.md` §3.4).
    //
    // This is CODE MOTION, not a cache: there is no key to get wrong, nothing to
    // invalidate, and no way for one slice's reading to be served for another's
    // — the vectors are built and indexed in the same scope, by the same index
    // the call sites below already use. The alternative (a memo keyed by buffer
    // identity) would buy the same 2× and carry the "layer 0 served to layer 7"
    // hazard the `WeightSite` registry needs a debug fingerprint to defend.
    //
    // The maxima are taken over the WHOLE of `kv`/`heads`, exactly as the
    // iterator chains did, while the indexed reads below stay inside
    // `dims.n_kv_heads`/`dims.n_q_heads`; if the two ever differ, the
    // declaration is unchanged and the per-site frac is still that site's own.
    let (wk_f, wq_f, wv_f): (Vec<u32>, Vec<u32>, Vec<u32>) = {
        use rayon::prelude::*;
        (
            kv.par_iter().map(|g| weight_frac(g.wk, ws.wk)).collect(),
            heads.par_iter().map(|h| weight_frac(h.wq, ws.wq)).collect(),
            kv.par_iter().map(|g| weight_frac(g.wv, ws.wv)).collect(),
        )
    };
    let w_s_max = wk_f.iter().chain(wq_f.iter()).copied().max().unwrap_or(0);
    let rope_spec = rope_cfg.spec();
    let rope_out_frac =
        crate::scale::mul(Frac(n1_s), Frac(w_s_max)).get() + rope_spec.frac_bits;
    // Likewise ONE shared declaration for the V projections across kv groups
    // (`mul(n1_s, max_g frac(Wv_g))`), so the reduction keeps a single public
    // parameter. Over-declaring for a group whose Wv is coarser is CORRECT — the
    // same real value with a wider mantissa — it just spends a few bits.
    let wv_s_max = wv_f.iter().copied().max().unwrap_or(0);
    let v_pre_frac = crate::scale::mul(Frac(n1_s), Frac(wv_s_max)).get();

    // per kv-group: K = fp8(rope(fp8(n1·Wk))), V = fp8(n1·Wv), Kᵀ.
    struct KvRes {
        v: DeviceResident<B>,
        v_fp8: Vec<Fp8>,
        kt: DeviceResident<B>,
        kt_s: u32,
        v_s: u32,
        k_pre: DeviceResident<B>,
        k_roped: DeviceResident<B>,
        k: DeviceResident<B>,
        k_fp8: Vec<Fp8>,
        v_pre: DeviceResident<B>,
    }
    // THE WEIGHT REGISTRY (`RESIDENT_PROVER_ARCH.md`'s "registered ONCE and
    // pinned"). Every `upload_base(&scaled_weight_field(..))` below was a fresh
    // allocation + a full H→D of a tensor that had already crossed, once per
    // q-head per layer per forward — and `derive_row_scales` runs the forward
    // TWICE per layer. `site_layer` is the MODEL layer, which is NOT the loop
    // index the derivation's one-element re-entry produces.
    let site_layer = p.weight_site_layer();
    let mut kvres: Vec<KvRes> = Vec::with_capacity(dims.n_kv_heads);
    // WF: device handles of the k and q fp8 codes (request "WX s4").
    let codes_on = cfg!(feature = "cuda_kernels")
        && capture.is_some()
        && !timing
        && kv_cache.is_none()
        && sk == s
        && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wf);
    let k_codes = crate::gpu1to1::wf_codes::CodeSet::new(dims.n_kv_heads, s * dh, codes_on);
    let q_codes = crate::gpu1to1::wf_codes::CodeSet::new(dims.n_q_heads, s * dh, codes_on);
    drop(rg);
    let rg = crate::profile::region("fwd.attn.kv");
    for g in 0..dims.n_kv_heads {
        let wk_dev = p.upload_weight(WeightSite::Wk { layer: site_layer, group: g, s: ws.wk }, || {
            crate::scale::scaled_weight_field(kv[g].wk, ws.wk)
        });
        // `wk_f[g]`, not a second `weight_frac(kv[g].wk, ws.wk)` — same slice,
        // same scale, same pure function, already read above.
        //
        // THE INDEX IS THE ONLY THING THAT CAN BE WRONG, so it is asserted the
        // way `GpuPipeline::upload_weight` asserts its registry key: under
        // `debug_assertions` the hoist STILL recomputes and compares, which makes
        // every test in the GPU-free suite that runs a forward a gate on "group
        // 0's frac is not served to group 7"; in release the scan is gone. Same
        // trade, same justification, and deliberately the same shape.
        debug_assert_eq!(
            wk_f[g],
            weight_frac(kv[g].wk, ws.wk),
            "hoisted Wk frac is not this group's: kv group {g}"
        );
        let k_pre = p.witness_gemm_scaled(&n1_op_dev, &wk_dev, Some(n1_s), Some(wk_f[g]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        // RoPE(K_pre) — resident device op (real RoPE kernel device-resident under
        // timing; the CPU `rope_apply` oracle in the default byte-identical path).
        let k_roped_dev = p.rope_resident(&k_pre, rope_cfg, dims.n_s_vars, dims.n_dim_vars);
        // cast_resident reads a host mirror; under timing the RoPE output's mirror
        // is empty, so stage a shape-correct operand (RoPE compute already timed).
        let (k_dev, k_fp8) = if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); s * dh]);
            p.cast_resident::<Fp8>(&staged, rope_out_frac)
        } else {
            k_codes.cast(g, || p.cast_resident::<Fp8>(&k_roped_dev, rope_out_frac))
        };
        // Kᵀ preserves the fp8 grid (a permutation) → same finest frac as K.
        let kt_s = fp8_finest_frac(&k_fp8);
        let kt_dev = p.transpose_resident(&k_dev, s, dh);
        // THE CACHE, K SIDE. FILL records and keeps using its own buffers (so the
        // fill forward is byte-identical to a cacheless one); a STEP splices its
        // single row into slot `pos` and then transposes the WHOLE padded cache.
        let (kt_dev, kt_s) = match (kv_cache.as_mut(), dpos) {
            (Some(view), None) => {
                view.slots[g].k = p.materialize(&k_dev);
                view.slots[g].k_q = k_fp8.clone();
                (kt_dev, kt_s)
            }
            (Some(view), Some(pos)) => {
                let row = p.materialize(&k_dev);
                view.slots[g].k[pos * dh..(pos + 1) * dh].copy_from_slice(&row);
                view.slots[g].k_q[pos * dh..(pos + 1) * dh].copy_from_slice(&k_fp8);
                let mut kc = view.slots[g].k.clone();
                // TEST SEAM ONLY — see `kv_gen_force::with_corrupt_row`.
                #[cfg(test)]
                if let Some(r) = kv_gen_force::corrupt_row() {
                    if site_layer == 0 && g == 0 && r < sk {
                        kc[r * dh] = -kc[r * dh];
                    }
                }
                let all = p.adopt_resident_base(kc);
                (p.transpose_resident(&all, sk, dh), fp8_finest_frac(&view.slots[g].k_q))
            }
            (None, _) => (kt_dev, kt_s),
        };

        // Read once above; the index is the debug gate (see the Wk site).
        debug_assert_eq!(
            wv_f[g],
            weight_frac(kv[g].wv, ws.wv),
            "hoisted Wv frac is not this group's: kv group {g}"
        );
        let wv_s = wv_f[g];
        let wv_dev = p.upload_weight(WeightSite::Wv { layer: site_layer, group: g, s: ws.wv }, || {
            crate::scale::scaled_weight_field(kv[g].wv, ws.wv)
        });
        let v_pre = p.witness_gemm_scaled(&n1_op_dev, &wv_dev, Some(n1_s), Some(wv_s), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        // V has no RoPE, so the cast follows the GEMM directly; in TIMING v_pre's
        // mirror is empty, so stage a placeholder for the (mirror-reading) cast.
        //
        // DYADIC REWORK: `v_pre_frac = scale::mul(n1_s, frac(Wv))`, NOT `x_frac`.
        // `x_frac` is the frac of the block INPUT — a different buffer three ops
        // upstream — and declaring it here is the site the SOUND bench panics at
        // (measured: declared 4, true frac 9). This is a wrong-exponent bug the
        // checked cast exposed, not a budget shortfall. NOTE the SIBLING: the
        // reduction (`resident::attn::sound`) declared `x_frac` here too, so fixing
        // only this side turns the panic into a silent `VERIFIED=false`.
        let (v_dev, v_fp8) = if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); s * dh]);
            p.cast_resident::<Fp8>(&staged, v_pre_frac)
        } else {
            p.cast_resident::<Fp8>(&v_pre, v_pre_frac)
        };
        let v_s = fp8_finest_frac(&v_fp8);
        // THE CACHE, V SIDE — same two modes as K, minus the transpose.
        let (v_dev, v_fp8, v_s) = match (kv_cache.as_mut(), dpos) {
            (Some(view), None) => {
                view.slots[g].v = p.materialize(&v_dev);
                view.slots[g].v_q = v_fp8.clone();
                (v_dev, v_fp8, v_s)
            }
            (Some(view), Some(pos)) => {
                let row = p.materialize(&v_dev);
                view.slots[g].v[pos * dh..(pos + 1) * dh].copy_from_slice(&row);
                view.slots[g].v_q[pos * dh..(pos + 1) * dh].copy_from_slice(&v_fp8);
                let all = p.adopt_resident_base(view.slots[g].v.clone());
                let q = view.slots[g].v_q.clone();
                let sv = fp8_finest_frac(&q);
                (all, q, sv)
            }
            (None, _) => (v_dev, v_fp8, v_s),
        };
        kvres.push(KvRes {
            v: v_dev.clone(), v_fp8: v_fp8.clone(), kt: kt_dev.clone(), kt_s, v_s,
            k_pre: k_pre.clone(), k_roped: k_roped_dev.clone(), k: k_dev.clone(), k_fp8: k_fp8.clone(),
            v_pre: v_pre.clone(),
        });
    }

    /// ANALYSIS ONLY (`ZKML_WEXP_DELTA_CENSUS=1`, WIDE_EXP_REDUCTION.md). The
    /// OBSERVED bit-width of a head's wide-exp deltas, printed per site. This is
    /// the measurement that decides whether `attn_exp_cfg`'s `num_digits = 8` is
    /// load-bearing at real shapes or a worst-case constant: `num_digits` buys 64
    /// bits of delta capacity, the value-level cap `MAX_DELTA_BITS` admits 62, and
    /// the causal mask alone accounts for `CAUSAL_MASK_MAGNITUDE_LOG2 + frac_bits`
    /// of whatever the data uses.
    ///
    /// Off by default and never on the proving path. Reads the host mirror, so it
    /// is unavailable under `ZKML_LAZY_MIRROR`.
    fn wexp_delta_census(
        scaled: &[B],
        cfg: &crate::wide_exp::WideExpConfig,
        s: usize,
        layer: usize,
        head: usize,
    ) {
        if scaled.is_empty() {
            return;
        }
        // PER QUERY ROW, exactly as `prove_wide_exp_matrix_ext` does it — a global
        // max over the flat matrix would report deltas strictly larger than the
        // production reveal's.
        let tables = crate::wide_exp::WideExpTables::<B>::new(*cfg);
        let mut hist = [0usize; 65];
        let (mut max_delta, mut over_40, mut zero_exp, mut n) = (0u64, 0usize, 0usize, 0usize);
        // UNKNOWN 5 (WIDE_EXP_REDUCTION.md §6): the MASKED/UNMASKED split.
        //
        // `delta = residual + 2^(CAUSAL_MASK_MAGNITUDE_LOG2 + frac)·1{c > r}` — the
        // second term is PUBLIC, so a committed/one-shot form indexes the table by
        // the RESIDUAL, not the delta, and the residual's range is the table size.
        // The residual is SIGNED at masked positions (an above-diagonal raw score
        // may exceed the causal row max — the mask exists precisely to swamp that),
        // so the honest table width is `bits(rho_max − rho_min)`, not `bits(max)`.
        let mask_term = 1i128 << (crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 + cfg.frac_bits);
        let (mut uhist, mut mhist) = ([0usize; 65], [0usize; 65]);
        let (mut rho_min, mut rho_max) = (i128::MAX, i128::MIN);
        let (mut neg, mut n_masked) = (0usize, 0usize);
        for r in 0..scaled.len() / s {
            let (_s_max, digits) = crate::wide_exp::score_digits(&scaled[r * s..(r + 1) * s], cfg);
            for (c, row) in digits.iter().enumerate() {
                let d = crate::wide::recompose_digits(row, cfg.digit_bits as usize);
                max_delta = max_delta.max(d);
                hist[64 - d.leading_zeros() as usize] += 1;
                // nonzero digit at position >= 5: beyond a 40-bit reveal's reach.
                over_40 += usize::from(row.iter().skip(5).any(|&x| x != 0));
                zero_exp += usize::from(tables.exp_fixed_from_digits(row) == 0);
                let masked = c > r;
                let rho = d as i128 - if masked { mask_term } else { 0 };
                rho_min = rho_min.min(rho);
                rho_max = rho_max.max(rho);
                neg += usize::from(rho < 0);
                n_masked += usize::from(masked);
                let bl = 128 - rho.unsigned_abs().leading_zeros() as usize;
                if masked { mhist[bl.min(64)] += 1 } else { uhist[bl.min(64)] += 1 }
                n += 1;
            }
        }
        let used = 64 - max_delta.leading_zeros() as usize;
        let show = |h: &[usize; 65]| {
            (0..=64).filter(|b| h[*b] > 0).map(|b| format!("{b}:{}", h[b])).collect::<Vec<_>>().join(" ")
        };
        println!(
            "[WEXP-DELTA] L{layer} h{head} n={n} frac={} max_delta=2^{:.2} digits_needed={} \
             over_40bit={over_40} exp_zero={zero_exp} ({:.1}%) bitlen_hist[{}]",
            cfg.frac_bits,
            (max_delta.max(1) as f64).log2(),
            used.div_ceil(cfg.digit_bits as usize),
            100.0 * zero_exp as f64 / n as f64,
            show(&hist),
        );
        println!(
            "[WEXP-RESID] L{layer} h{head} masked={n_masked}/{n} mask_term=2^{} \
             rho_min={rho_min} rho_max={rho_max} negative={neg} TABLE_BITS={} \
             unmasked_hist[{}] masked_hist[{}]",
            crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 + cfg.frac_bits,
            128 - (rho_max - rho_min).max(1).leading_zeros(),
            show(&uhist),
            show(&mhist),
        );
    }

    // pass 1: per q-head scores → scaled → exp → rowsum → av → num.
    struct HeadTmp {
        /// The exact integer numerator the requant divides. In the `U` domain that
        /// is `num = av·Wo` at `frac(V)+frac(Wo)` over `S × d_model`; in the HEAD
        /// domain it is `av = exp·V` at `frac(V)` over `S × d_head` — the same
        /// role, `d_model/d_head`× fewer elements. `num_frac` names which.
        u_int: Vec<i128>,
        wo_frac: u32,
        wo_dev: std::sync::Arc<DeviceResident<B>>,
        denom: Vec<u128>,
        num_frac: u32,
        q_pre: DeviceResident<B>,
        q_roped: DeviceResident<B>,
        q: DeviceResident<B>,
        q_fp8: Vec<Fp8>,
        scores: DeviceResident<B>,
        scaled: DeviceResident<B>,
        exp: DeviceResident<B>,
        av: DeviceResident<B>,
        num: DeviceResident<B>,
        /// FWD5: this head's `av` and row sums where K-ATTN left them.
        #[cfg(feature = "cuda_kernels")]
        dev: Option<crate::gpu1to1::fwd5::HeadDev>,
    }
    let mut attn_frac = x_frac;
    // THE LEVER — see [`requant_head_domain`]. `d_model/d_head`× fewer revealed
    // elements (32× at 1B).
    let head_dom = requant_head_domain();
    refuse_u_domain(head_dom, zkml_reduction::skel::stmt_version());
    let mut max_wo_frac = 0u32;
    let mut tmp: Vec<HeadTmp> = Vec::with_capacity(dims.n_q_heads);
    drop(rg);
    let rg = crate::profile::region("fwd.attn.heads");
    type QStage = (DeviceResident<B>, DeviceResident<B>, DeviceResident<B>, Vec<Fp8>);
    let q_stage = |p: &mut GpuPipeline, h: usize| -> QStage {
        let wq_dev = p.upload_weight(WeightSite::Wq { layer: site_layer, head: h, s: ws.wq }, || {
            crate::scale::scaled_weight_field(heads[h].wq, ws.wq)
        });
        // `wq_f[h]` — read once above, with the shared `rope_out_frac`. The index
        // is the debug gate (see the Wk site).
        debug_assert_eq!(
            wq_f[h],
            weight_frac(heads[h].wq, ws.wq),
            "hoisted Wq frac is not this head's: q head {h}"
        );
        let q_pre = p.witness_gemm_scaled(&n1_op_dev, &wq_dev, Some(n1_s), Some(wq_f[h]), dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        // RoPE(Q_pre) — resident device op.
        let q_roped_dev = p.rope_resident(&q_pre, rope_cfg, dims.n_s_vars, dims.n_dim_vars);
        let (q_dev, q_fp8) = if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); s * dh]);
            p.cast_resident::<Fp8>(&staged, rope_out_frac)
        } else {
            q_codes.cast(h, || p.cast_resident::<Fp8>(&q_roped_dev, rope_out_frac))
        };
        (q_pre, q_roped_dev, q_dev, q_fp8)
    };
    // WFA: `av` and the row sums from the fp8 codes (K-ATTN) where no capture
    // needs the s x s tensors. Any refusal runs the pin path below.
    let mut q_pre_stage: Vec<Option<QStage>> = Vec::new();
    let mut ka: Vec<Option<(Vec<i128>, Vec<u128>)>> = Vec::new();
    #[cfg(feature = "cuda_kernels")]
    let mut ka_dev: Vec<Option<crate::gpu1to1::fwd5::HeadDev>> = Vec::new();
    // FWD5 lean capture (`ZKML_FWD5_LEAN`): the phase comes from the caller; a
    // refused request keeps the full capture and says why by name.
    #[cfg(feature = "cuda_kernels")]
    let kattn_shape_ok = head_dom
        && !timing
        && kv_cache.is_none()
        && sk == s
        && dh == 64
        && !crate::v13_census::on()
        && !crate::gpu1to1::a8::frac_trace_on()
        && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wfa);
    #[cfg(feature = "cuda_kernels")]
    let lean = match crate::gpu1to1::fwd5::lean_decide(
        crate::gpu1to1::fwd5::lean_flag(),
        crate::gpu1to1::flags::lean_phase(),
        crate::gpu1to1::fwd5::hiding_on(),
        zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4
            && zkml_reduction::skel::stages().full,
        zkml_reduction::runtime::wit_dev_mode() == 2,
        head_dom,
        kattn_shape_ok,
    ) {
        Ok(l) => l,
        Err(m) => {
            eprintln!("{m}");
            crate::gpu1to1::fwd5::Lean::Off
        }
    };
    #[cfg(feature = "cuda_kernels")]
    let (lean_f1, lean_f2) =
        (lean == crate::gpu1to1::fwd5::Lean::F1, lean == crate::gpu1to1::fwd5::Lean::F2);
    #[cfg(not(feature = "cuda_kernels"))]
    let (lean_f1, lean_f2) = (false, false);
    let (mut f5_lean_heads, mut f5_full_heads) = (0usize, 0usize);
    #[cfg(feature = "cuda_kernels")]
    if head_dom
        && !timing
        && (!cap_on || crate::gpu1to1::flags::cap_light() || lean_f1)
        && kv_cache.is_none()
        && sk == s
        && dh == 64
        && !crate::v13_census::on()
        && !crate::gpu1to1::a8::frac_trace_on()
        && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wfa)
    {
        let staged: Vec<QStage> = (0..dims.n_q_heads).map(|h| q_stage(p, h)).collect();
        let vf_g: Vec<u32> =
            kvres.iter().map(|k| ledger_operand_frac(sk * dh, v_pre_frac, &k.v_fp8)).collect();
        let inp = crate::gpu1to1::wf::AttnIn {
            ns: dims.n_s_vars,
            nd: dims.n_dim_vars,
            cfg: &attn_cfg.exp_cfg,
            q: staged.iter().map(|t| t.3.as_slice()).collect(),
            k: kvres.iter().map(|k| k.k_fp8.as_slice()).collect(),
            v: kvres.iter().map(|k| k.v_fp8.as_slice()).collect(),
            vf: vf_g,
        };
        // FWD5: keep `av` and the row sums on the device; the host vectors are
        // read only by a non-light capture, gate mode and the margins record.
        let got = if crate::gpu1to1::fwd5::req_on() {
            let host = (cap_on && !crate::gpu1to1::flags::cap_light())
                || crate::gpu1to1::flags::gate_mode()
                || crate::gpu1to1::fwd5::margins_on();
            let r = crate::gpu1to1_hook!(Wfa, "wf.attn", crate::gpu1to1::wf::hook_attn_dev(&inp, host));
            r.map(|(o, d)| {
                ka_dev = d.into_iter().map(Some).collect();
                o
            })
        } else {
            crate::gpu1to1_hook!(Wfa, "wf.attn", crate::gpu1to1::wf::hook_attn(&inp))
        };
        drop(inp);
        q_pre_stage = staged.into_iter().map(Some).collect();
        ka = got.map(|v| v.into_iter().map(Some).collect()).unwrap_or_default();
    }
    // Margins record (`ZKML_FWD5_MARGINS`): the largest observed values against the
    // refusal bounds of the head-domain requant.
    let margins = crate::v4_route::flag_open_only("ZKML_FWD5_MARGINS");
    #[cfg(feature = "cuda_kernels")]
    let cf_req_base = w5_cf_gpu_on(timing)
        && head_dom
        && !crate::gpu1to1::fwd5::req_on()
        && !crate::v13_census::on()
        && !margins;
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    let reqdev_av_path = zkml_reduction::skel::stages().full
        && zkml_reduction::skel::stages().c2p
        && zkml_reduction::runtime::flag_default_on("ZKML_C3_DEV")
        && crate::gpu1to1::req_dev::on()
        && (crate::gpu1to1::wit_dev::held_on() || crate::gpu1to1::wit_dev::will_hold())
        && crate::gpu1to1::req_dev::allowed().is_ok();
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    let reqdev_av_path = false;
    #[cfg(feature = "cuda_kernels")]
    let cf_req_skip_num_int = cf_req_base && (!cap_on || reqdev_av_path);
    p.begin_mask_scope();
    for h in 0..dims.n_q_heads {
        let g = h / group;
        let (q_pre, q_roped_dev, q_dev, q_fp8) = match q_pre_stage.get_mut(h).and_then(Option::take) {
            Some(t) => t,
            None => q_stage(p, h),
        };
        let ka_h = ka.get_mut(h).and_then(Option::take);
        #[cfg(feature = "cuda_kernels")]
        let ka_d = ka_dev.get_mut(h).and_then(Option::take);
        let gate_ka = ka_h.is_some() && crate::gpu1to1::flags::gate_mode();
        let fast = if gate_ka { None } else { ka_h.clone() };
        let (scores, scaled_dev, exp_dev, denom, av) = if let Some((_, dn)) = fast.as_ref() {
            let e = |p: &mut GpuPipeline| p.adopt_resident_base(Vec::new());
            if lean_f1 {
                f5_lean_heads += 1;
            } else {
                f5_full_heads += 1;
            }
            (e(p), e(p), e(p), dn.clone(), e(p))
        } else {
            let q_s = fp8_finest_frac(&q_fp8);

            // scores = Q·Kᵀ — both operands fp8-cast, both scales known.
            let scores = p.witness_gemm_scaled(&q_dev, &kvres[g].kt, Some(q_s), Some(kvres[g].kt_s), dims.n_s_vars, dims.n_dim_vars, n_k_vars);

            // √d scale → committed-integer wide_exp → per-row rowsum denominator — all
            // resident device ops (run device-resident under timing, no empty-mirror
            // oracle read). `denom` is a transcript REVEAL.
            let scaled_dev = p.affine_resident_u64(&scores, c_scale, &mask, &mask_u64);
            // ANALYSIS ONLY (`ZKML_WEXP_DELTA_CENSUS=1`, WIDE_EXP_REDUCTION.md): the
            // observed bit-width of the wide-exp deltas, which is what decides whether
            // `attn_exp_cfg`'s `num_digits = 8` is load-bearing or a worst-case
            // constant. Off by default; reads the host mirror, so not available under
            // ZKML_LAZY_MIRROR.
            if crate::runtime::flag("ZKML_WEXP_DELTA_CENSUS") {
                wexp_delta_census(&p.materialize(&scaled_dev), &attn_cfg.exp_cfg, sk, site_layer, h);
            }
            let exp_dev = p.wide_exp_resident(&scaled_dev, &tables, &attn_cfg.exp_cfg, s, sk);
            let denom = p.softmax_rowsum(&exp_dev, s, sk);
            if crate::v13_census::on() && !timing {
                crate::v13_census::head(
                    site_layer, h, &p.materialize(&scaled_dev), attn_cfg.exp_cfg.frac_bits, s, sk,
                    &denom, dims.n_dim_vars,
                );
            }

            // av = P·V: P (wide-exp softmax numerator) is INTEGER-valued — `wide_exp`
            // emits committed integers — so `None` already decomposes it via its
            // balanced residue, which for a small integer IS that integer: few limbs
            // already. There is nothing for a scale hint to buy here, which is why
            // this one keeps `None`. V is fp8-cast.
            let av = p.witness_gemm_scaled(&exp_dev, &kvres[g].v, None, Some(kvres[g].v_s), dims.n_s_vars, n_k_vars, dims.n_dim_vars);
            // F2 lean: nobody reads scores or scaled after this point (FD-0 poison,
            // masks 3, A5 and 5A at the AttnCapture): free the 2 s x s tensors now.
            if lean_f2 {
                drop((scores, scaled_dev));
                f5_lean_heads += 1;
                let e = |p: &mut GpuPipeline| p.adopt_resident_base(Vec::new());
                (e(p), e(p), exp_dev, denom, av)
            } else {
                f5_full_heads += 1;
                (scores, scaled_dev, exp_dev, denom, av)
            }
        };
        let wo_dev = p.upload_weight(WeightSite::Wo { layer: site_layer, head: h, s: ws.wo }, || {
            crate::scale::scaled_weight_field(heads[h].wo, ws.wo)
        });
        // ONE read of `Wo` per head. Both consumers below — the `U`-domain GEMM's
        // scale hint and `u_frac` — used to take their own full scan of the same
        // `d_model · d_head` slice, which on the `head_dom = 0` arm is another 32
        // calls × 131 072 = 4.19 M element reads per layer. On the DEFAULT
        // head-domain arm the GEMM is skipped, so this hoist changes the call
        // count there not at all; it changes it on the arm that still has one.
        let wf = weight_frac(heads[h].wo, ws.wo);
        // num = AV·Wo. Wo is fp8. AV is NOT off-grid: it is `Σ P·V` with P integral,
        // so it lives on V's own `2^-frac(V)` grid — which is exactly what the
        // `num_frac` derivation 12 lines below states ("`av` at `frac(V)`"), and
        // `kvres[g].v_s` is the same `fp8_finest_frac(v_fp8)` that `vf` recomputes
        // there. Passing `None` here therefore fell back to the balanced residue of
        // a `2^-frac(V)` dyadic — a full ~2^62 value, i.e. 9 int8 limbs — on the
        // second-largest GEMM of the attention block (MEASURED laptop, L=1, seq
        // 1024, real widths: per-head O-projection 3.613 s of the forward's 44.16 s
        // of GEMM, versus 1.874 s for all 48 Q/K/V projections put together).
        //
        // The scale cannot change the result — see `ozaki_grad::forward_scales_enabled`
        // — so this is gated only so the box can A/B what it buys.
        let av_s = crate::ozaki_grad::forward_scales_enabled().then_some(kvres[g].v_s);
        let num = if head_dom {
            p.adopt_resident_base(Vec::new())
        } else {
            p.witness_gemm_scaled(&av, &wo_dev, av_s, Some(wf), dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars)
        };

        // Exact integer numerator + shared attn_frac (for pass-2 requant). `num_frac`
        // is a public frac (always computed); the i128 numerator reads the resident
        // `num` mirror, so it is a host reveal SKIPPED under timing (requant then runs
        // on shape-correct placeholders in pass 2). tmp is pushed either way so pass 2
        // iterates and the requant device op runs (counting its cost) under timing.
        // **THE LEDGER'S `attn.head.num` ROW READS THIS**, as
        // `revealed_frac(v_cast)` (`zkml-reduction/src/resident/model/sound.rs:882`
        // feeding `:1155`), and on the committed arm that returns the FORMAT
        // constant `committed_alphabet_frac() = 9`, not the buffer's own grid. So
        // it must be [`ledger_operand_frac`] — the same body `n1_s` already takes.
        // The sibling `n1` got it and `v_pre` did not.
        //
        // MEASURED, and not theoretical: with `attn.v_pre` committed at
        // `v_pre_frac = 11` (`sound_fx_inputs().with_prompt_ulp(seed, 5)`), the
        // prover declared `vf = 6`, the verifier recomputed 9, `attn.head.num`
        // mismatched, and an HONEST whole-model run FAILED TO VERIFY.
        //
        // Over-declaring is exact, not merely safe: any dyadic exact at frac 6 is
        // exact at frac 9, so `u_int` below is the same real number with a wider
        // mantissa. That is the direction `rope_out_frac`'s own comment already
        // calls correct, and `magnitude_in_budget` is what refuses a buffer that
        // has spent too many bits on it.
        // `sk`, not `s`: on a decode STEP `v_fp8` is the WHOLE cache, and the
        // element count is the committed-arm predicate's input, so taking the
        // query-row count here would key a different arm than the prefill's.
        let vf = ledger_operand_frac(sk * dh, v_pre_frac, &kvres[g].v_fp8);
        let u_frac = vf + wf;
        // The frac of whatever this head's requant will consume: `av` at `frac(V)`
        // in the head domain, `num = av·Wo` at `frac(V)+frac(Wo)` in the `U` one.
        let num_frac = if head_dom { vf } else { u_frac };
        #[cfg(feature = "cuda_kernels")]
        let skip_u_int = cf_req_skip_num_int
            && !gate_ka
            && ka_d.is_none()
            && crate::gpu1to1::mirror::from_resident(&av).is_some();
        #[cfg(not(feature = "cuda_kernels"))]
        let skip_u_int = false;
        let u_int: Vec<i128> = if let Some((ui, _)) = fast.as_ref() {
            ui.clone()
        } else if timing || skip_u_int {
            Vec::new()
        } else if head_dom {
            // REVEAL input, HEAD DOMAIN: the exact integer `av` at frac `vf`
            // (`av = exp·V`, `exp` is a frac-0 integer and `V` is fp8 at `vf`).
            // 32× fewer elements to materialize AND to decode than `num`.
            match crate::gpu1to1_hook!(A8, "a8.num_int", crate::gpu1to1::a8::hook_num_int(p, &av, vf)) {
                Some(v) => v,
                None => {
            let avv = p.materialize(&av);
            crate::profile::timed("hst.num_int", || {
                dyadic_ints(&avv, vf, "attn head av (exp·V) — softmax numerator reveal [head domain]")
            })
                }
            }
        } else {
            // REVEAL input: the exact integer softmax numerator goes in the proof.
            // The `materialize` half is keyed `res.materialize`; the per-element
            // `dyadic_int` decode is host glue, keyed `hst.num_int`.
            match crate::gpu1to1_hook!(A8, "a8.num_int", crate::gpu1to1::a8::hook_num_int(p, &num, u_frac)) {
                Some(v) => v,
                None => {
            let numv = p.materialize(&num);
            crate::profile::timed("hst.num_int", || {
                dyadic_ints(&numv, u_frac, "attn head num (AV·Wo) — softmax numerator reveal")
            })
                }
            }
        };
        if gate_ka {
            let (ui, dn) = ka_h.as_ref().expect("gate_ka");
            if *ui != u_int || *dn != denom {
                panic!("[1TO1-GATE] sub.1to1.wf.attn: K-ATTN av or row sums differ from the pin at head {h}");
            }
        }
        // `attn_frac` accumulates the `U`-DOMAIN product frac in BOTH domains: it is
        // the frac the `U`-domain requant would have rounded to, and the head
        // domain's `avn_frac` is defined off it (below) so that the two domains
        // round the same quantity to the same place.
        // Under Declared (`0xB9`/`0xF9`) in the head domain, `av_norm` precedes
        // `Wo`, so `avn` uses `vf` (not `vf + wf`), avoiding `q_cap = 2^31` hits.
        let head_decl = head_dom && crate::resident::model::sound::active_weight_fracs().is_declared();
        attn_frac = attn_frac.max(if head_decl { vf } else { u_frac });
        max_wo_frac = max_wo_frac.max(wf);
        // The per-head interior moves into `tmp` (no copy; pass 1 reads none of
        // it after this push).
        {
            let _rg = crate::profile::region("fwd.attn.head_clone");
            tmp.push(HeadTmp {
                u_int, wo_frac: wf, wo_dev: wo_dev.clone(), denom, num_frac,
                q_pre, q_roped: q_roped_dev, q: q_dev, q_fp8,
                scores, scaled: scaled_dev, exp: exp_dev,
                av, num,
                #[cfg(feature = "cuda_kernels")]
                dev: ka_d,
            });
        }
    }

    p.end_mask_scope();

    // pass 2: requant every head at the shared attn_frac, sum into attn. The softmax
    // requant round_div (REVEAL q/rem) is a resident device op — under timing it runs
    // the real round_div kernel (counting its cost); off timing its cells accumulate
    // into `attn` (byte-identical). The reveal BYTES are accounted by shape either way.
    // HEAD DOMAIN: the requant divides `av` at `attn_frac` (the frac the `U`
    // domain would have rounded to, plus `REQUANT_HEAD_EXTRA_FRAC`), and `attn_h`
    // is then `av_norm·Wo`, a dyadic at `avn_frac + frac(Wo_h)`. The shared
    // `attn_frac` the residual cast reads therefore moves UP by `max_h frac(Wo_h)`.
    // Both laws are recomputed by `validate_exponent_rows`; keep them in step.
    //
    // THE SECOND PRICE OF THE LEVER, stated where it is paid: `attn_frac` moves UP
    // by `max_h frac(Wo_h)` and it is the frac the residual bf16 cast rounds FROM.
    // At real 1B width `x + attn` already sits close to `scale::MANTISSA_BITS`, so
    // the extra bits come off THAT budget — a shape that fits in the `U` domain can
    // fail the cast's dyadic decode here. `dyadic_ints`' buffer-wide diagnosis is
    // what names it; the cure is the same as everywhere else (a bf16
    // renormalisation), not a smaller `REQUANT_HEAD_EXTRA_FRAC`.
    let avn_frac = head_dom.then(|| attn_frac + zkml_reduction::stark::requant_ext::REQUANT_HEAD_EXTRA_FRAC);
    if let Some(f) = avn_frac {
        assert!(
            f <= zkml_reduction::stark::requant_ext::MAX_OUT_FRAC,
            "head-domain requant out_frac {f} exceeds MAX_OUT_FRAC"
        );
        attn_frac = f + max_wo_frac;
    }
    let requant_frac = avn_frac.unwrap_or(attn_frac);
    let requant_cols = if head_dom { dh } else { dm };
    let inv2 = pow2::<B>(-(requant_frac as i32));
    // Lazy host accumulator: stays empty when `wf.acc` sums every head on the device.
    let mut attn = SecretVec(Vec::new());
    let mut head_caps: Vec<HeadCapture> = Vec::new();
    let mut acc_dev: Option<DeviceResident<B>> = None;
    // L7a: under hiding, `ZKML_WF_ACC_PRIV` lifts the device head sum alone (the hedge
    // and K-ATTN twins stay refused); a missing precondition is a refusal by name.
    #[cfg(feature = "cuda_kernels")]
    let acc_private = crate::gpu1to1::wf::acc_arm_of(
        crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wf),
        crate::gpu1to1::fwd5::hiding_on(),
        crate::gpu1to1::wf::acc_priv_flag(),
        head_dom,
        timing,
        p.skip_witness_oracle(),
    )
    .unwrap_or_else(|m| panic!("{m}"))
        == crate::gpu1to1::wf::AccArm::Private;
    #[cfg(not(feature = "cuda_kernels"))]
    let acc_private = false;
    let mut wf_acc_on =
        cfg!(feature = "cuda_kernels") && (crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wf) || acc_private);
    // Heads whose sum went through the host `attn` (a public count, not a scan of Secret data).
    let mut host_heads = 0usize;
    drop(rg);
    let rg = crate::profile::region("fwd.attn.requant");
    if crate::v13_census::on() {
        crate::v13_census::layer(site_layer, avn_frac, attn_frac);
    }
    // FWD5: one refusal word for the layer, read after the loop.
    #[cfg(feature = "cuda_kernels")]
    let mut req_err: Option<crate::gpu1to1::fwd5::ReqErr> = None;
    #[cfg(feature = "cuda_kernels")]
    let inv2_w = crate::backend::conv_to_u64(&[inv2])[0];
    #[cfg(feature = "cuda_kernels")]
    let (mut f5_dev, mut f5_host) = (0usize, 0usize);
    #[cfg(feature = "cuda_kernels")]
    let mut cf_req_layer = if cf_req_base
        && tmp
            .iter()
            .all(|t| t.dev.is_none() && crate::gpu1to1::mirror::from_resident(&t.av).is_some())
    {
        let prof = zkml_reduction::privacy_profile::active();
        let denoms: Vec<&[u128]> = tmp.iter().map(|t| t.denom.as_slice()).collect();
        match crate::gpu1to1::fwdmod::hedge_cf::AttnReqLayer::new(&denoms, s) {
            Ok(l) => Some(l),
            Err(e) => {
                panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.attn.requant", &e))
            }
        }
    } else {
        if let Err(msg) = check_skip_num_int_has_device(
            cf_req_skip_num_int,
            tmp.iter().any(|t| t.u_int.is_empty() && t.dev.is_none()),
        ) {
            let prof = zkml_reduction::privacy_profile::active();
            panic!(
                "{}",
                crate::gpu1to1::fwdmod::hedge_cf::refusal_text(
                    prof,
                    "fwd.attn.requant",
                    &crate::gpu1to1::core::DevErr::Shape(msg),
                )
            );
        }
        None
    };
    #[cfg(feature = "cuda_kernels")]
    let mut cf_keep_av: Vec<DeviceResident<B>> = Vec::new();
    let (mut mx_av, mut mx_den, mut mx_q, mut mx_up, mut mg_heads) = (0u128, 0u128, 0u64, 0u32, 0usize);
    for (hi, t) in tmp.into_iter().enumerate() {
        let up = requant_frac - t.num_frac;
        #[cfg(feature = "cuda_kernels")]
        let mut cf_out: Option<(DeviceResident<B>, Vec<RequantCell>)> = None;
        #[cfg(feature = "cuda_kernels")]
        if let Some(layer) = cf_req_layer.as_mut() {
            let hiding = crate::gpu1to1::fwd5::hiding_on();
            let prof = zkml_reduction::privacy_profile::active();
            let want_cells = cap_on && !zkml_reduction::skel::silu_swap_on() && !hiding;
            match layer.run_head(p, hi, &t.av, t.num_frac, up, requant_cols, inv2_w, want_cells, hiding) {
                Ok(o) => cf_out = Some(o),
                Err(e) => {
                    panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.attn.requant", &e))
                }
            }
        }
        #[cfg(feature = "cuda_kernels")]
        let cf_serves = cf_out.is_some();
        #[cfg(not(feature = "cuda_kernels"))]
        let cf_serves = false;
        // Device requant (head domain, K-ATTN device buffers, not timing).
        #[cfg(feature = "cuda_kernels")]
        let mut dev_req: Option<crate::gpu1to1::fwd5::ReqOut> = None;
        #[cfg(feature = "cuda_kernels")]
        if head_dom && !timing && !cf_serves && crate::gpu1to1::fwd5::req_on() {
            if let Some(hd) = t.dev.as_ref() {
                let gate = crate::gpu1to1::flags::gate_mode();
                let want = gate || (cap_on && !crate::gpu1to1::flags::cap_light());
                let r = (|| {
                    if req_err.is_none() {
                        req_err = Some(crate::gpu1to1::fwd5::ReqErr::new()?);
                    }
                    let e = req_err.as_mut().expect("set above");
                    crate::gpu1to1::fwd5::req_dev(hd, up, s, requant_cols, inv2_w, want, e)
                })();
                match r {
                    Ok(o) => dev_req = Some(o),
                    Err(e) => eprintln!("[FWD5-FALLBACK] requant head {hi}: {e:?}"),
                }
            }
        }
        #[cfg(feature = "cuda_kernels")]
        let dev_serves = cf_serves || (dev_req.is_some() && !crate::gpu1to1::flags::gate_mode());
        #[cfg(not(feature = "cuda_kernels"))]
        let dev_serves = false;
        #[cfg(feature = "cuda_kernels")]
        let dev_cells: Option<Vec<RequantCell>> = if cf_serves {
            cf_out.as_mut().map(|o| std::mem::take(&mut o.1))
        } else if dev_serves {
            dev_req.as_mut().and_then(|o| o.cells.take())
        } else {
            None
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let dev_cells: Option<Vec<RequantCell>> = None;
        #[cfg(feature = "cuda_kernels")]
        let host_skipped = t.dev.is_some() && t.u_int.is_empty();
        #[cfg(not(feature = "cuda_kernels"))]
        let host_skipped = false;
        #[cfg(feature = "cuda_kernels")]
        if dev_serves { f5_dev += 1 } else { f5_host += 1 }
        let cells = if dev_serves {
            dev_cells.unwrap_or_default()
        } else {
            if host_skipped {
                panic!("[FWD5-REFUSED] device requant failed and the host vectors were skipped (light capture)");
            }
            if head_dom {
                p.requant_head(&t.u_int, &t.denom, up, s, requant_cols)
            } else {
                p.requant(&t.u_int, &t.denom, up, s, requant_cols)
            }
        };
        if margins && head_dom && !timing && !dev_serves && !t.u_int.is_empty() {
            mx_av = mx_av.max(t.u_int.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0));
            mx_den = mx_den.max(t.denom.iter().copied().max().unwrap_or(0));
            mx_q = mx_q.max(cells.iter().map(|c| c.q_mag).max().unwrap_or(0));
            mx_up = mx_up.max(up);
            mg_heads += 1;
        }
        if crate::v13_census::on() && !timing {
            crate::v13_census::requant(site_layer, hi, &cells, requant_frac);
        }
        *reveal_d2h_bytes += s * 16; // per-row denominators (u128 each)
        // THE LEVER, on the D2H ledger too: `requant_cols` is `d_head` in the head
        // domain, `d_model` in the `U` domain.
        *reveal_d2h_bytes += (s * requant_cols) * (2 * BASE_ELEM_BYTES); // q + rem per element
        if !timing {
            // KEYED `hst.requant_sum`: host reassembly of the requant cells and the
            // per-head accumulation into `attn`. O(n_q_heads · s · dm) host adds.
            let quot: Vec<B> = if dev_serves {
                Vec::new()
            } else {
                crate::profile::timed("hst.requant_sum", || {
                    { use rayon::prelude::*; cells.par_iter().map(|cell| requant_val(cell, inv2)).collect() }
                })
            };
            // Gate mode: the device cells and quotient must equal the host's.
            #[cfg(feature = "cuda_kernels")]
            if let Some(o) = dev_req.as_ref().filter(|_| !dev_serves) {
                let dq = o.quot.download_u64().expect("fwd5 gate: quotient download");
                let hq = crate::backend::conv_to_u64(&quot);
                if dq != hq || o.cells.as_deref() != Some(&cells[..]) {
                    panic!("[1TO1-GATE] sub.1to1.fwd5.req: device requant differs from the host model at head {hi}");
                }
            }
            // HEAD DOMAIN: the quotient is `av_norm` at `S × d_head`; `attn_h` is
            // the `Wo` projection of it — the SAME single GEMM the `U` domain ran
            // in pass 1, moved after the division.
            let (av_norm_dev, attn_h_dev) = if head_dom {
                #[cfg(feature = "cuda_kernels")]
                let dev_q = if dev_serves { dev_req.take().map(|o| o.quot) } else { None };
                #[cfg(not(feature = "cuda_kernels"))]
                let dev_q: Option<()> = None;
                #[cfg(feature = "cuda_kernels")]
                let avn = if let Some((g, _)) = cf_out.take() {
                    g
                } else {
                    match dev_q {
                        Some(g) => p.adopt_device(g, Vec::new(), true),
                        None => p.adopt_resident_base(quot),
                    }
                };
                #[cfg(not(feature = "cuda_kernels"))]
                let avn = { let _ = dev_q; p.adopt_resident_base(quot) };
                let mut ah = p.witness_gemm_scaled(
                    &avn, &t.wo_dev, None, Some(t.wo_frac),
                    dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars,
                );
                ah.mark_secret();
                (avn, ah)
            } else {
                (p.adopt_resident_base(Vec::new()), p.adopt_resident_base(quot))
            };
            // The `U` domain's `attn_h` IS the adopted quotient, so its mirror is
            // already host-side and is BORROWED; the head domain's is a GEMM output
            // and needs the D→H. Kept as two arms so the `U` path adds no copy.
            // WF: the head sum stays on the device (read back once after the loop).
            let wf_next = if head_dom && wf_acc_on {
                match acc_dev.take() {
                    None => Some(attn_h_dev.clone()),
                    Some(a) => {
                        #[cfg(feature = "cuda_kernels")]
                        let n = if acc_private {
                            Some(crate::gpu1to1::wf::acc_private(p, &a, &attn_h_dev))
                        } else {
                            crate::gpu1to1_hook!(Wf, "wf.acc", crate::gpu1to1::wf::hook_acc(p, &a, &attn_h_dev))
                        };
                        #[cfg(not(feature = "cuda_kernels"))]
                        let n = crate::gpu1to1_hook!(Wf, "wf.acc", crate::gpu1to1::wf::hook_acc(p, &a, &attn_h_dev));
                        if n.is_none() {
                            #[cfg(feature = "cuda_kernels")]
                            if acc_private {
                                crate::gpu1to1::wf::private_host_sum_abort("wf.acc flush");
                            }
                            // Device error: flush the sum so far, then run the pin body.
                            host_heads += 1;
                            if attn.is_empty() {
                                attn.0.resize(s * dm, B::from(0u64));
                            }
                            let part = SecretVec(p.materialize(&a));
                            add_into(&mut attn[..s * dm], &part[..s * dm]);
                            wf_acc_on = false;
                        }
                        n
                    }
                }
            } else {
                None
            };
            if wf_next.is_some() {
                acc_dev = wf_next;
            } else {
                #[cfg(feature = "cuda_kernels")]
                if acc_private {
                    crate::gpu1to1::wf::private_host_sum_abort("hst.requant_sum");
                }
                host_heads += 1;
                if attn.is_empty() {
                    attn.0.resize(s * dm, B::from(0u64));
                }
                let gemm_out;
                let ah: &[B] = if head_dom {
                    gemm_out = SecretVec(p.materialize(&attn_h_dev));
                    &gemm_out
                } else {
                    attn_h_dev.host_view()
                };
                crate::profile::timed("hst.requant_sum", || add_into(&mut attn[..s * dm], &ah[..s * dm]));
            }
            if cap_on {
                // The per-head interior moves into the capture (`tmp` is
                // consumed); only `denom_field` is built here.
                let _rg = crate::profile::region("fwd.attn.head_capture");
                let denom_field = t.denom.iter().map(|&d| B::from(d)).collect();
                head_caps.push(HeadCapture {
                    q_pre: t.q_pre, q_roped: t.q_roped, q: t.q,
                    q_q: t.q_fp8, scores: t.scores, scaled: t.scaled,
                    exp: t.exp,
                    denom: t.denom,
                    denom_field,
                    av: t.av, num: t.num, num_frac: t.num_frac,
                    cells,
                    // F1 lean: attn_h has no reader (FD-0 mask 4); the head sum is on the device.
                    attn_h: if lean_f1 { p.adopt_resident_base(Vec::new()) } else { attn_h_dev },
                    num_int: t.u_int,
                    av_norm: av_norm_dev,
                });
            } else {
                #[cfg(feature = "cuda_kernels")]
                if cf_serves {
                    cf_keep_av.push(t.av);
                }
            }
        }
    }

    #[cfg(feature = "cuda_kernels")]
    if let Some(layer) = cf_req_layer.take() {
        let prof = zkml_reduction::privacy_profile::active();
        if let Err(e) = layer.finish() {
            panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.attn.requant", &e));
        }
        drop(cf_keep_av);
    }

    if margins && mg_heads > 0 {
        let lg = |v: u128| if v == 0 { 0.0 } else { (v as f64).log2() };
        eprintln!(
            "[FWD5-MARGIN] layer={site_layer} heads={mg_heads} max_av_log2={:.2} (refuses at 50) max_row_sum_log2={:.2} (refuses at 62) max_q_log2={:.2} (refuses at 64) up_max={mx_up} (refuses at 64)",
            lg(mx_av), lg(mx_den), lg(mx_q as u128)
        );
    }
    #[cfg(feature = "cuda_kernels")]
    if crate::gpu1to1::fwd5::lean_flag() && crate::gpu1to1::flags::lean_phase().is_some() {
        eprintln!(
            "[FWD5-LEAN] layer={site_layer} phase={:?} lean={} lean_heads={f5_lean_heads} full_heads={f5_full_heads}",
            crate::gpu1to1::flags::lean_phase().expect("checked"),
            lean_f1 || lean_f2
        );
    }
    #[cfg(feature = "cuda_kernels")]
    if crate::gpu1to1::fwd5::req_on() {
        eprintln!("[FWD5-REQ] layer={site_layer} dev_heads={f5_dev} host_heads={f5_host}");
    }
    #[cfg(feature = "cuda_kernels")]
    if let Some(e) = req_err.as_ref() {
        match e.check() {
            Ok(Ok(())) => {}
            Ok(Err(m)) => panic!("{m}"),
            Err(e) => panic!("fwd5: refusal word unreadable: {e:?}"),
        }
    }
    // The head sum stays on the device when no head went through the host `attn`
    // (the vector is still all zero): x2 = x + attn is then a device add and the
    // capture holds the device sum, with no D2H, host add or adopt.
    let mut attn_direct: Option<DeviceResident<B>> = None;
    if let Some(a) = acc_dev.take() {
        let host_clean = !timing
            && p.skip_witness_oracle()
            && !crate::runtime::flag("ZKML_FRAC_TRACE")
            && host_heads == 0;
        if host_clean {
            attn_direct = Some(a);
        } else {
            #[cfg(feature = "cuda_kernels")]
            if acc_private {
                crate::gpu1to1::wf::private_host_sum_abort("wf.acc final");
            }
            let part = SecretVec(p.materialize(&a));
            if attn.is_empty() {
                attn.0.resize(s * dm, B::from(0u64));
            }
            crate::profile::timed("hst.requant_sum", || add_into(&mut attn[..s * dm], &part[..s * dm]));
        }
    }
    // x2 = cast(x + attn) (residual + re-embed to bf16). The residual reads the
    // resident input x; TIMING stages a placeholder for the (mirror-reading) cast.
    drop(rg);
    let rg = crate::profile::region("fwd.attn.resid");
    #[cfg(feature = "cuda_kernels")]
    if acc_private && attn_direct.is_none() {
        crate::gpu1to1::wf::private_host_sum_abort("fwd.attn.resid");
    }
    if attn_direct.is_none() && !timing && attn.is_empty() {
        attn.0.resize(s * dm, B::from(0u64));
    }
    let x2_dev = if timing {
        p.adopt_resident_base(vec![B::from(0u64); s * dm])
    } else if let Some(a) = attn_direct.as_ref() {
        #[cfg(feature = "cuda_kernels")]
        let d = if acc_private { crate::gpu1to1::wf::acc_private(p, x_dev, a) } else { p.add_resident(x_dev, a) };
        #[cfg(not(feature = "cuda_kernels"))]
        let d = p.add_resident(x_dev, a);
        d
    } else if let Some(d) =
        crate::gpu1to1_hook!(A8, "a8.residual", crate::gpu1to1::a8::hook_residual(p, x_dev, &attn))
    {
        d
    } else {
        let xv = p.materialize(x_dev);
        crate::scale::trace_magnitude("x   (layer input)", &xv, Frac(x_frac));
        crate::scale::trace_magnitude("attn (AV·Wo, requantized)", &attn, Frac(attn_frac));
        // KEYED `hst.residual` — the attention residual add, host glue between two
        // device ops.
        let x2_wide: Vec<B> =
            crate::profile::timed("hst.residual", || (0..s * dm).map(|i| xv[i] + attn[i]).collect());
        p.adopt_resident_base(x2_wide)
    };
    let (x2c_dev, x2q, x2q_dev) = cast_bf16_maybe_dev(p, &x2_dev, attn_frac, attn_frac, timing, allow_dev_bf16);
    // DYADIC REWORK: the block output's exponent comes off the bf16 FORMAT of the
    // cast's own output — mechanism (1), exact, O(n), unaliasable. This replaces
    // the caller's `finest_dyadic_frac(materialize(x2))` field search.
    // …or, where `attn.x2` takes the bf16 committed discharge, the format bound
    // the ledger will read instead (`ledger_bf16_frac`).
    let x2_out_frac = if timing { 0 } else { ledger_bf16_frac(s * dm, attn_frac, &x2q) };
    drop(rg);
    // THE BLOCK CAPTURE: moves already-owned buffers into AttnCapture instead of
    // cloning them (only `x2c_dev` is returned after this block), and caches public RoPE tables.
    let _rg = crate::profile::region("fwd.attn.capture");
    if let Some(slot) = capture {
        let attn_dev = match attn_direct.take() {
            Some(a) => a,
            None => p.adopt_resident_base(std::mem::take(&mut attn.0)),
        };
        let (rope_c, rope_s) = (rope_spec.cos.clone(), rope_spec.sin.clone());
        *slot = Some(AttnCapture {
            n1_wide: n1_wide_dev,
            n1_op: n1_op_dev,
            n1_q: n1_fp8,
            kv: kvres
                .into_iter()
                .map(|k| KvCapture {
                    k_pre: k.k_pre, k_roped: k.k_roped, k: k.k,
                    k_q: k.k_fp8, kt: k.kt, v_pre: k.v_pre,
                    v: k.v, v_q: k.v_fp8,
                })
                .collect(),
            heads: head_caps,
            q_fp8_dev: q_codes.finish(),
            k_fp8_dev: k_codes.finish(),
            c_scale,
            mask,
            rope_c,
            rope_s,
            rope_out_frac,
            n1_frac,
            v_pre_frac,
            tables,
            x2_wide: x2_dev,
            x2: x2c_dev.clone(),
            x2_q: x2q,
            x2_q_dev: x2q_dev,
            attn: attn_dev,
            attn_frac,
            avn_frac,
        });
    }
    (x2c_dev, x2_out_frac)
}

/// One kv-group's captured interior.
#[derive(Clone)]
pub struct KvCapture {
    pub k_pre: DeviceResident<B>,
    pub k_roped: DeviceResident<B>,
    pub k: DeviceResident<B>,
    pub k_q: Vec<Fp8>,
    pub kt: DeviceResident<B>,
    pub v_pre: DeviceResident<B>,
    pub v: DeviceResident<B>,
    pub v_q: Vec<Fp8>,
}

/// One q-head's captured interior.
// Clone only in tests: a clone would hold unscrubbed host copies (R-SC3).
#[cfg_attr(test, derive(Clone))]
pub struct HeadCapture {
    pub q_pre: DeviceResident<B>,
    pub q_roped: DeviceResident<B>,
    pub q: DeviceResident<B>,
    pub q_q: Vec<Fp8>,
    pub scores: DeviceResident<B>,
    pub scaled: DeviceResident<B>,
    pub exp: DeviceResident<B>,
    /// Per-row softmax denominators (a transcript reveal), integer + field.
    pub denom: Vec<u128>,
    pub denom_field: Vec<B>,
    pub av: DeviceResident<B>,
    pub num: DeviceResident<B>,
    pub num_frac: u32,
    /// The requant reveal cells and this head's requantized contribution.
    pub cells: Vec<RequantCell>,
    pub attn_h: DeviceResident<B>,
    /// The exact integer the requant divides — `num` in the `U` domain, `av` in
    /// the HEAD one. `num_frac` names which, and `AttnCapture::avn_frac` says.
    pub num_int: Vec<i128>,
    /// REQUANT DOMAIN LEVER: the head-domain requant's QUOTIENT, `av/D` at
    /// `avn_frac` over `S × d_head` — the operand of the `Wo` GEMM that then
    /// produces `attn_h`. EMPTY in the `U` domain, where the division is last.
    pub av_norm: DeviceResident<B>,
}

/// The attention sub-block's captured witness (`x2 = bf16(x + attn)` plus the
/// whole per-head interior the reduction walks back through).
// Clone only in tests: a clone would hold unscrubbed host copies (R-SC3).
#[cfg_attr(test, derive(Clone))]
pub struct AttnCapture {
    /// `n1 = fp8(diag(r)·x)`: the pre-cast wide rows, the fp8 operand, its
    /// quantized values.
    pub n1_wide: DeviceResident<B>,
    pub n1_op: DeviceResident<B>,
    pub n1_q: Vec<Fp8>,
    pub kv: Vec<KvCapture>,
    pub heads: Vec<HeadCapture>,
    /// E4M3 codes of q (`[heads][S][d_head]`) and k (`[kv][S][d_head]`) on the
    /// device, `Class::Secret`, same bytes as `q_q` and `k_q`. `Some` only when
    /// the A8 cast twin wrote every part (ZKML_1TO1_WF and A8 on); valid while
    /// this capture lives. See `gpu1to1/wf_codes.rs`.
    pub q_fp8_dev: Option<crate::gpu1to1::wf_codes::Fp8Codes>,
    pub k_fp8_dev: Option<crate::gpu1to1::wf_codes::Fp8Codes>,
    /// Public parameters the reduction needs: the √d scale, the causal mask, the
    /// RoPE cos/sin tables (flattened per element) and the wide-exp tables.
    pub c_scale: B,
    pub mask: std::sync::Arc<Vec<B>>,
    pub rope_c: Vec<B>,
    pub rope_s: Vec<B>,
    pub rope_out_frac: u32,
    /// DYADIC REWORK: the two exponents the reduction used to guess as `x_frac`.
    /// `n1_frac = scale::rowscale(x_frac, frac(r))` and
    /// `v_pre_frac = scale::mul(frac(n1_fp8), max_g frac(Wv_g))`.
    pub n1_frac: u32,
    pub v_pre_frac: u32,
    pub tables: WideExpTables<B>,
    pub x2_wide: DeviceResident<B>,
    /// `x2` itself — the bf16 cast output that feeds the MLP half.
    pub x2: DeviceResident<B>,
    pub x2_q: Vec<Bf16>,
    pub x2_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub attn: DeviceResident<B>,
    pub attn_frac: u32,
    /// REQUANT DOMAIN LEVER (`REQUANT_REVEAL.md` §8) — `Some(avn_frac)` iff this
    /// block requanted in the HEAD domain, and then the value is the exponent the
    /// `S × d_head` quotient `av_norm` lives at.
    ///
    /// It is an OPTIONAL LEDGER ROW, not a bare bool the verifier is handed: it
    /// travels as `DeclaredLayerFracs::avn` → `attn.avn` in the absorbed exponent
    /// ledger, and `validate_exponent_rows` RECOMPUTES it. `mlp.normed_edge` is
    /// the precedent. A prover that flips the domain without moving this diverges
    /// Fiat-Shamir; one that moves this without flipping the domain fails the row.
    pub avn_frac: Option<u32>,
}

/// One faithful SwiGLU MLP block forward, resident. Consumes the resident input
/// `x2_dev` (`s × dm`, exact dyadic at `frac`) and produces the resident block
/// output `out = h·Wdown` (`s × dm`). Copy of `resident_mlp_block_forward`'s
/// forward body (with fp8 field weights). Returns the resident `out` handle.
#[allow(clippy::too_many_arguments)]
fn mlp_block_forward_resident(
    p: &mut GpuPipeline,
    x2_dev: &DeviceResident<B>,
    frac: u32,
    // THE WEIGHT REGISTRY takes the fp8 tensors and the per-tensor export
    // scales, not the field embeddings. `scale::scaled_weight_field` allocates a
    // fresh `Vec` of `d_model·d_ff` field elements — 128 MiB per tensor at real
    // 1B dims — and the caller was building all three on EVERY entry, which
    // `derive_row_scales` makes twice per layer. Handing the producer in means a
    // registry hit skips the allocation and the per-element `2^-s` multiply as
    // well as the transfer.
    wgate: &[Fp8],
    wup: &[Fp8],
    wdown: &[Fp8],
    ws: crate::scale::WeightScales,
    silu_table: &[B],
    rf: &[B],
    r0: usize,
    dm: usize,
    df: usize,
    // WALL #5b: run the gate/up GEMMs against an fp8 OPERAND-EDGE copy of
    // `normed`. `false` is the pre-#5b forward, bit- and transcript-identical —
    // see the comment at the edge itself for why the training spine is still
    // there.
    input_edge: bool,
    // CODESIGN pillar 1 — the INGESTION SEAM. `WitnessIngest::internal()` (the
    // default every production entry point passes) makes this forward bit- and
    // transcript-identical to the pre-seam one. `layer` keys the site: without it
    // one supplied `h` would stand in for every layer's.
    layer: usize,
    ingest: &mut crate::witness_ingest::WitnessIngest,
    capture: Option<&mut Option<crate::resident::mlp::sound::MlpHalfWitness>>,
) -> (DeviceResident<B>, u32, i64) {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let timing = p.is_timing_only();
    // RESIDUE ATTRIBUTION — see the note at the top of
    // [`attn_block_forward_resident`].
    let rg = crate::profile::region("fwd.mlp.pre");
    // cast x2 → bf16 (spine op). `x2_dev` is the attention block's cast output —
    // empty-mirror in TIMING; the bf16 cast needs a host mirror, so in timing we
    // stage a placeholder (device-pure) and cast that; the oracle path casts
    // `x2_dev` directly (byte-identical).
    let (xc_dev, xc_q) = {
        let _r = crate::profile::region("fwd.mlp.pre.cast");
        if timing {
            let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dmodel]);
            p.cast_resident::<Bf16>(&staged, frac)
        } else {
            p.cast_resident::<Bf16>(x2_dev, frac)
        }
    };
    let normed = {
        let _r = crate::profile::region("fwd.mlp.pre.rms");
        p.rmsnorm_resident(&xc_dev, rf, rows, dmodel)
    };
    let site_layer = p.weight_site_layer();
    let (wgate_dev, wup_dev) = {
        let _r = crate::profile::region("fwd.mlp.pre.wup");
        let g = p.upload_weight(WeightSite::Gate { layer: site_layer, s: ws.gate }, || {
            crate::scale::scaled_weight_field(wgate, ws.gate)
        });
        let u = p.upload_weight(WeightSite::Up { layer: site_layer, s: ws.up }, || {
            crate::scale::scaled_weight_field(wup, ws.up)
        });
        (g, u)
    };
    // normed is a bf16-derived rmsnorm activation (off-grid, None); the gate/up/down
    // weights are fp8-derived with known dyadic scales.
    //
    // DYADIC REWORK: the weight scales are class-1 LEAF exponents, so they come
    // from `scale::leaf_frac` (mantissa-MINIMISING) rather than the first-hit
    // `field_finest_frac`. Same answer for an fp8-derived weight, different
    // failure mode when it is not one: `leaf_frac` returns `None` instead of a
    // silently aliased 0. `field_finest_frac` itself is untouched (a concurrent
    // fix owns it); only these call sites move.
    //
    // The reading is FUSED (`leaf_frac_and_mantissa_bits`): one pass gives both the
    // shared frac and the tensor's widest integer mantissa at it. Only `down`'s
    // width is consumed (by the wall-#7 guard), but taking the fused reading
    // uniformly keeps one code path over these three tensors — and it is what
    // removes the guard's SECOND full scan of a 16.7 M-element weight matrix per
    // layer per forward. See `resident::mlp::sound::DownMantissaBits::from_leaf`.
    //
    // **THE SCAN IS NOW MEMOISED PER RESIDENT BUFFER** — the reading goes
    // through [`crate::gpu_pipeline::GpuPipeline::weight_leaf`], keyed by the
    // pinned weight's `DeviceResident::id`, which is a buffer identity and not a
    // name or a shape. Read that method's doc for what it does and does not buy:
    // NOTHING inside one forward, because each of these three tensors is read
    // exactly once here; `(n-1)/n` across a generation, because
    // `generate_greedily` runs every token's forward on ONE pipeline and the
    // registry hands back the same buffer each time. The `.unwrap_or_else` stays
    // at the call site so the refusal keeps naming which tensor refused.
    fn leaf_read(
        p: &mut crate::gpu_pipeline::GpuPipeline,
        d: &DeviceResident<B>,
        what: &str,
    ) -> crate::scale::LeafReading {
        p.weight_leaf(d)
            .unwrap_or_else(|| panic!("MLP {what} weights are not a bounded dyadic leaf"))
    }
    // The leaf exponents are read off the RESIDENT buffer's mirror — the same
    // bytes, borrowed, not a second materialisation of `scaled_weight_field`.
    // SEPARATELY ATTRIBUTED: two SERIAL scans of a `d_model×d_ff` field tensor
    // (16.8 M elements apiece at the reference shape), re-run on EVERY forward
    // pass over weights that never change. Structurally loop-invariant work
    // inside the per-layer forward — the shape the row-scale calibration had.
    let (s_gate, s_up) = {
        let _rg = crate::profile::region("fwd.mlp.wleaf");
        if crate::resident::model::sound::active_weight_fracs().is_declared() {
            (weight_frac(wgate, ws.gate), weight_frac(wup, ws.up))
        } else {
            (
                leaf_read(p, &wgate_dev, "gate").frac().get(),
                leaf_read(p, &wup_dev, "up").frac().get(),
            )
        }
    };

    // ---- THE INPUT OPERAND EDGE (wall #5b) ---------------------------------
    //
    // `normed` used to be handed to both GEMMs OFF-GRID (`None`), i.e. the
    // proven forward multiplied the exact `xc·rf` product where the pipeline
    // being attested multiplies an fp8 tensor. Two consequences, and the second
    // is the wall: the extra precision is a run-is-witness violation, and a
    // bf16-derived operand has NO dynamic-range cap, so `up`'s exponent chain
    // tracks `log2(rms)` and grows ~1 bit per layer (measured L=8 narrow:
    // `rf_frac` 21→29 while `xc_frac` stayed 0–3, STATUS.md Table 3 (5b)). An
    // fp8 operand caps the mantissa at ~18 bits WHATEVER the activation does.
    //
    // TIMING stages a placeholder exactly as the `h` edge does (every mirror is
    // empty there and the cast quantize needs host values).
    // `xc`'s alphabet frac AS THE LEDGER READS IT: the format of the identity
    // cast's own output — or, where that cast is SKIPPED on the bf16 committed
    // arm (`resident::mlp::sound::xc_cast_skipped`), `x2`'s own declared frac,
    // which is what the verifier substitutes (`xcq = xc_rec`) and which IS the
    // format bound `attn.x2` declared. Re-deriving it from `xc_q` here declared
    // `mlp.normed` seven bits under the recomputation (MEASURED: 20 vs 27 at the
    // multi-block fixture) and refused an honest run.
    let _r_fr = crate::profile::region("fwd.mlp.pre.frac");
    let xc_alphabet = if zkml_reduction::resident::mlp::sound::xc_cast_skipped(r0 + dm, frac) {
        Frac(frac)
    } else {
        crate::scale::quantized_frac(&xc_q)
    };
    let normed_frac = crate::scale::rowscale(
        xc_alphabet,
        crate::scale::leaf_frac(rf).expect("MLP rsqrt row scalar is a bounded dyadic leaf"),
    );
    drop(_r_fr);
    let n_edge: Option<crate::resident::mlp::sound::NormedEdge> = if !input_edge {
        // OFF — the pre-#5b forward, verbatim: the WIDE `normed` is the GEMM
        // operand and every exponent/transcript is unchanged. This is where the
        // TRAINING spine still is (`resident::model::train_sound` runs THIS forward),
        // because its backward contracts `normed` for `grad_Wgate`/`grad_Wup` and
        // turning the edge on under it would prove the weight gradient of a
        // forward nobody ran. See `MlpHalfWitness::normed_edge` for the recipe.
        None
    } else if timing {
        let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dmodel]);
        let (op, q) = p.cast_resident::<Fp8>(&staged, 0);
        Some(crate::resident::mlp::sound::NormedEdge {
            op, q, frac: 0, op_frac: 0, s: 0, stats: Default::default(),
        })
    } else {
        // WALL #6 asked whether the INPUT edge needs the same treatment. Measured
        // first, not assumed: this sweep is what the answer rests on. Real
        // checkpoint, L=16 — per-tensor flush 0.00–0.06 % (max 5 of 8192, at layer
        // 9), against the `h` edge's 28.47 % at layer 1. `normed = xc·rf` is a
        // ROW-NORMALIZED buffer, so it has no cross-block dynamic range to control;
        // the per-tensor scale stays.
        let _r_ed = crate::profile::region("fwd.mlp.pre.edge");
        #[cfg(feature = "cuda_kernels")]
        let e = if w5_cf_gpu_on(timing) {
            let prof = zkml_reduction::privacy_profile::active();
            crate::gpu1to1::fwdmod::hedge_cf::pre_edge_cf(p, &normed, normed_frac).unwrap_or_else(|e| {
                panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.mlp.pre.edge", &e))
            })
        } else {
            crate::resident::mlp::sound::cast_normed_operand(p, &normed, normed_frac)
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let e = crate::resident::mlp::sound::cast_normed_operand(p, &normed, normed_frac);
        drop(_r_ed);
        let _r_sw = crate::profile::region("fwd.mlp.pre.sweep");
        // The sweep now owns its own host read, so with `ZKML_OPERAND_GROUPS`
        // unset this line moves no bytes at all — it used to cost a D→H of
        // `normed` (`s·d_model`, 64 MiB at the reference shape) per pass per layer.
        crate::resident::mlp::sound::trace_group_sweep(
            p,
            crate::resident::mlp::sound::NORMED_SITE,
            &normed,
            normed_frac.get(),
            dmodel,
        );
        drop(_r_sw);
        Some(e)
    };
    // `σ` rides into BOTH GEMMs; it leaves the `up` branch at the escape-hatch
    // cast (folded into `out_shift` below) and the `gate` branch at the SiLU
    // lookup (`derive_perm` / `silu_spec_of`'s `gate_shift`), because a
    // nonlinearity cannot pass a scale through.
    let sigma = n_edge.as_ref().map_or(0, |e| e.scale_shift());
    let operand = n_edge.as_ref().map_or(&normed, |e| &e.op);
    let operand_s = n_edge.as_ref().map(|e| e.s);
    drop(rg);
    let rg = crate::profile::region("fwd.mlp.gemm");
    let gate = p.witness_gemm_scaled(operand, &wgate_dev, operand_s, Some(s_gate), r0, dm, df);
    let up = p.witness_gemm_scaled(operand, &wup_dev, operand_s, Some(s_up), r0, dm, df);
    // The SiLU bin table is PUBLIC and immutable for the whole run — the one
    // registry site an optimizer step genuinely cannot stale.
    let table_dev =
        p.upload_weight(WeightSite::Table { which: TableKind::Silu, idx: site_layer }, || {
            silu_table.to_vec()
        });
    // SiLU gather permutation from the resident `gate`; TIMING uses a shaped
    // placeholder perm (device leading-bit index extraction is box-side) so the
    // gather → hadamard → down-GEMM chain stays device-pure.
    // LAZY: the gather index extraction and the lookup argument's public table are
    // host-side, so `gate` (and below `silu`) must come back. One D→H each.
    drop(rg);
    let rg = crate::profile::region("fwd.mlp.silu");
    // THE GATE BRANCH'S PAYBACK: bin the DESCALED gate, i.e. the true
    // pre-activation. `resident::mlp::sound::silu_spec_of` is the verifier's copy
    // of this map and takes the same two public exponents.
    //
    // `gate_frac` is `mul(frac(operand), frac(Wgate))` — the same product the
    // `up` branch's exponent is (`up_frac` below), off the SAME operand, so with
    // the input edge on it is a FORMAT read of the fp8 operand and with the edge
    // off it is `rowscale(xc, rf)`. `validate_exponents` recomputes it as the
    // `mlp.gate` row by EQUALITY.
    let gate_frac = mul(
        n_edge.as_ref().map_or(normed_frac, |e| Frac(e.s)),
        Frac(s_gate),
    )
    .get();
    // At the v4 swap, the bin index and gather run on the device from the resident gate:
    // open profile uses `silu_gather_fused`; private profile with lifted `ZKML_FWD_HEDGE_CF=1`
    // uses the constant-flow (`DEC-62` 0/0/0/0) `silu_gather_cf` kernel (fail-closed, no host fallback).
    let fused_silu = if !timing && zkml_reduction::skel::silu_swap_on() {
        if silu_fused_allowed().is_ok() {
            p.silu_gather_fused(&table_dev, &gate, gate_frac, sigma)
        } else {
            #[cfg(feature = "cuda_kernels")]
            {
                if crate::gpu1to1::fwdmod::hedge_cf::fwd_hedge_cf_on() {
                    let hiding = zkml_reduction::privacy_profile::active() != zkml_verifier::profile::Profile::Open;
                    match crate::gpu1to1::fwdmod::hedge_cf::silu_gather_cf(p, &table_dev, &gate, gate_frac, sigma, hiding) {
                        Ok(silu) => Some(silu),
                        Err(e) => panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(zkml_reduction::privacy_profile::active(), "silu_gather_cf", &e)),
                    }
                } else {
                    None
                }
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                None
            }
        }
    } else {
        None
    };
    let (gate_h, silu, silu_h) = match fused_silu {
        Some(silu) => (Vec::new(), silu, Vec::new()),
        None => {
            let gate_h = if timing { Vec::new() } else { p.materialize(&gate) };
            let perm = if timing {
                vec![0usize; rows * dff]
            } else {
                derive_perm(&gate_h, silu_table.len(), gate_frac, sigma)
            };
            let silu = p.gather_resident(&table_dev, &perm);
            // At the v4 swap nothing reads `silu_h`: the table is public and the gate
            // LogUp is replaced, so the D2H (and its cache entry) is skipped there only.
            let silu_h_needed = !zkml_reduction::skel::silu_swap_on();
            let silu_h = if timing || !silu_h_needed { Vec::new() } else { p.materialize(&silu) };
            (gate_h, silu, silu_h)
        }
    };
    // The ANALYTIC frac of `h`, from PUBLIC leaves:
    //   xc(format) → normed(·rf) → normed_op(fp8 FORMAT) → up(·Wup) → h(⊙silu)
    //
    // WALL #5b: the middle term is new and it is the whole point. `up`'s exponent
    // is `mul(frac(normed_op), frac(Wup))` — a FORMAT read of the fp8 operand,
    // capped at ~9 — where it used to be `mul(rowscale(xc, rf), frac(Wup))`, which
    // carried the activation's whole dynamic range and grew with depth. With the
    // edge OFF it is the latter, unchanged.
    //
    // Computed HERE, above the ingestion seam, rather than at the operand edge
    // below: it is the site's PUBLIC CONTRACT (a supplier cannot produce a
    // conforming tensor without it), so the seam has to be able to state it. It is
    // the identical value the edge then declares — one binding, one use.
    let h_analytic = {
        let up_frac = mul(
            n_edge.as_ref().map_or(normed_frac, |e| Frac(e.s)),
            Frac(s_up),
        );
        let silu_frac = gather(
            crate::scale::leaf_frac(silu_table).expect("SiLU table is a bounded dyadic leaf"),
        );
        hadamard(silu_frac, up_frac)
    };
    // ---- THE INGESTION SEAM (CODESIGN pillar 1, increment 1) ----------------
    //
    // `h` — the SwiGLU product, the WIDE value of record the down-GEMM's operand
    // edge is cast from — is the first tensor the prover will accept from the
    // lab's own run instead of re-computing. The seam sits HERE, and not one line
    // later, because every value check on `h` is downstream of this point:
    // `guard_budget`, the blocked operand cast, `guard_operand_spread`, the
    // `measured <= bound` assert and the reduction's reveals all run on whatever
    // handle comes out, so an ingested tensor is check-for-check an internal one.
    // See `witness_ingest`'s module docs for the full inventory.
    let h = crate::witness_ingest::resolve_resident(
        p,
        &crate::witness_ingest::SiteContract::mlp_h(layer, rows, dff, h_analytic),
        ingest,
        |p| p.hadamard_resident(&silu, &up),
    );
    drop(rg);
    let rg = crate::profile::region("fwd.mlp.down");
    let wdown_dev = p.upload_weight(WeightSite::Down { layer: site_layer, s: ws.down }, || {
        crate::scale::scaled_weight_field(wdown, ws.down)
    });
    // ONE pass over the down weights: it yields BOTH `s_down` and the wall-#7
    // guard's second factor (`max|Ŵdown|` in bits). The guard used to take a
    // second, identical pass over this tensor — 16.7 M elements per layer at real
    // 1B dims, MEASURED at 12.3% of witness time.
    // The THIRD such scan (see `fwd.mlp.wleaf` above) — same tensor family, same
    // per-pass repetition.
    let down_read = {
        let _rg = crate::profile::region("fwd.mlp.wleaf");
        leaf_read(p, &wdown_dev, "down")
    };
    let s_down = if crate::resident::model::sound::active_weight_fracs().is_declared() {
        weight_frac(wdown, ws.down)
    } else {
        down_read.frac().get()
    };
    let down_bits = crate::resident::mlp::sound::DownMantissaBits::from_leaf_at(down_read, s_down);

    // ---- THE OPERAND EDGE (CODESIGN_ARCHITECTURE.md §2.1) -------------------
    //
    // `h` above stays the WIDE value of record. What enters the down-GEMM is a
    // proven fp8 cast of it, because the precision policy puts fp8 on matmul
    // OPERAND EDGES and this is one. Before this cast the sound path multiplied
    // the EXACT `silu ⊙ up` product by `Wdown` — a forward strictly more precise
    // than the fp8 pipeline it attests — and that extra precision is exactly what
    // put `mlp out` one bit over budget on the real checkpoint (STATUS.md
    // Table 3). See `resident::mlp::sound::MlpHalfWitness::h_op`.
    //
    // TIMING stages a placeholder, as the `xc` cast above does: under
    // ZKML_TIMING_ONLY every mirror is empty and the cast quantize needs host
    // values. Cost-shaped, value-meaningless — same as every other timing branch.
    use crate::scale::{gather, hadamard, mul, Frac};
    // The `h` OPERAND EDGE gets its own region: `cast_h_operand_guarded` carries
    // the wall-#7 row-L1 scan over `s·d_ff` (`wit.opedge.rowl1`, which is not a
    // leaf key and therefore lands in the residue) plus the blocked fp8 cast.
    let _rg_hedge = crate::profile::region("fwd.mlp.hedge");
    #[cfg(feature = "cuda_kernels")]
    let mut hedge_bound_dev: Option<crate::gpu1to1::k2::DevBuf<u32>> = None;
    let (h_op, h_q, h_frac, h_s, h_op_frac, h_op_block, out_bound) = if timing {
        let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dff]);
        let (op, q) = p.cast_resident::<Fp8>(&staged, 0);
        (op, q, 0u32, 0u32, 0u32, crate::scale::operand_block(rows * dff), None)
    } else {
        // …GUARDED (wall #6 liveness, wall #7 accounting): `h_s = spread + fp8
        // alphabet` and the spread is a pure function of the activation's dynamic
        // range, so this is where `mlp.out`'s width is decided. Blame it HERE,
        // naming the spread, rather than three frames down in the cast reveal's
        // bare `.expect` — and blame it on a TRUE bound (the operand's row L1
        // against Wdown's widest magnitude), not on a worst-case-headroom
        // estimate that refused a configuration measuring 49 bits of 62.
        //
        // `h_analytic` is the site's declared exponent, bound above the ingestion
        // seam because it is part of that site's public contract.
        let _r_hg = crate::profile::region("fwd.mlp.hedge.edge");
        #[cfg(feature = "cuda_kernels")]
        let cf_hedge = w5_cf_gpu_on(timing)
            && zkml_reduction::skel::h_analytic_on()
            && zkml_reduction::skel::silu_swap_on();
        #[cfg(not(feature = "cuda_kernels"))]
        let cf_hedge = false;
        let out_edge = if cf_hedge {
            #[cfg(feature = "cuda_kernels")]
            {
                let hiding = crate::gpu1to1::fwd5::hiding_on();
                let prof = zkml_reduction::privacy_profile::active();
                let o = crate::gpu1to1::fwdmod::hedge_cf::hedge_cf_with_capture(
                    p,
                    &h,
                    h_analytic,
                    down_bits.get(),
                    dff,
                    false,
                    hiding,
                    capture.is_some().then_some(layer),
                )
                .unwrap_or_else(|e| {
                    panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.mlp.hedge.edge", &e))
                });
                hedge_bound_dev = Some(o.bound_dev);
                (o.h_op, o.h_q, o.h_frac, o.h_s, o.h_op_frac, o.block, None)
            }
            #[cfg(not(feature = "cuda_kernels"))]
            unreachable!()
        } else {
            let e = crate::resident::mlp::sound::cast_h_operand_guarded(
                p,
                &h,
                h_analytic,
                down_bits,
                s_down,
                dff,
            );
            (e.h_op, e.h_q, e.h_frac, e.h_s, e.h_op_frac, e.block, e.out_bound_bits)
        };
        drop(_r_hg);
        let _r_hs = crate::profile::region("fwd.mlp.hedge.sweep");
        // As at `NORMED_SITE` above. `h` is `s·d_ff` — 256 MiB at the reference
        // shape — so this was the larger of the two dead reads.
        crate::resident::mlp::sound::trace_group_sweep(
            p,
            crate::resident::mlp::sound::H_SITE,
            &h,
            out_edge.2,
            dff,
        );
        drop(_r_hs);
        out_edge
    };

    drop(_rg_hedge);
    let out = p.witness_gemm_scaled(&h_op, &wdown_dev, Some(h_s), Some(s_down), r0, df, dm);

    // ---- the MLP output's exponent, now an EQUALITY -------------------------
    //
    // DYADIC REWORK (§2.1) computed this analytically and then TIGHTENED it,
    // because `h` was a wide accumulator whose true shared exponent no public
    // leaf could name. With the operand edge in place BOTH factors of the
    // down-GEMM are fp8 tensors on a known grid, so
    //
    //   out = Σ_dff h_op·Wdown   is exactly dyadic at   frac(h_op) + frac(Wdown)
    //
    // with nothing to tighten and nothing to guess: `mul` is exact here. That is
    // strictly stronger than the tighten treatment it replaces — the verifier
    // checks this site by EQUALITY (`validate_exponents`' `mlp.out` row) instead
    // of by a bound plus a maximal-tightening statistic, which closes the
    // under-declaration direction outright rather than statistically.
    //
    // The PER-TENSOR SCALE (§2.2) does NOT appear here. `h_op` denotes `h · 2^s`,
    // so this buffer denotes `out · 2^s` — but a scale cannot be removed by
    // relabelling an exponent, and `out`'s exponent is still exactly
    // `frac(h_op) + frac(Wdown)`. The descale happens at the ONE place the
    // hardware pipeline also puts it, the dequantize after the fp8 GEMM = the
    // §2.2 escape-hatch cast; see `resident::mlp::sound::out_cast_target_frac`.
    //
    // The budget is still CHECKED, just not used to derive the frac: fp8 operands
    // cap the mantissa at ~bits(fp8)+bits(fp8)+log2(d_ff) ≈ 49, so this is where
    // the double-digit margin that clears STATUS.md Table 3's wall shows up.
    drop(rg);
    // `required_mantissa_bits` is a SERIAL `s×d_model` scan (8.4 M elements) and
    // the wall-#7 assert is the only consumer.
    let rg = crate::profile::region("fwd.mlp.outbits");
    let out_frac = if timing {
        0
    } else {
        let f = mul(Frac(h_s), Frac(s_down));
        #[cfg(feature = "cuda_kernels")]
        let cf_out_done = if let Some(bdev) = hedge_bound_dev.take() {
            let prof = zkml_reduction::privacy_profile::active();
            crate::gpu1to1::fwdmod::hedge_cf::outbits_cf(&out, f.get(), &bdev).unwrap_or_else(|e| {
                panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.mlp.outbits", &e))
            });
            true
        } else {
            false
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let cf_out_done = false;
        if !cf_out_done {
            let out_h = p.materialize(&out);
            crate::scale::trace_buffer("mlp out (h_op·Wdown)", &out_h);
            let bits = crate::scale::required_mantissa_bits(&out_h, f);
            // WALL #7 — THE GUARD'S OWN BOUND, CHECKED AGAINST REALITY, EVERY LAYER.
            //
            // `guard_operand_spread` claims `bits <= bound` by the triangle inequality
            // on the operand's row L1. That claim is what lets the guard be
            // fail-closed instead of an estimate, so it is not left as prose: if it is
            // ever violated the accounting is wrong in the UNSAFE direction, and that
            // must be loud here rather than invisible until a future configuration
            // walks off the end of it. (The margin `bound - bits` is also the
            // guard's tightness, printed under `ZKML_FRAC_TRACE` next to `[OUT-BUDGET]`.)
            if let Some(bound) = out_bound {
                assert!(
                    bits <= bound,
                    "mlp out (h_op·Wdown): measured {bits} mantissa bits EXCEEDS the operand \
                     edge's bound of {bound} — `resident::mlp::sound::guard_operand_spread`'s \
                     accounting is wrong in the unsafe direction (it claims row-L1(h_op) * \
                     max|Wdown| bounds the contraction). Do not relax this: a guard that can \
                     be exceeded is not fail-closed."
                );
                if crate::runtime::flag("ZKML_FRAC_TRACE") {
                    eprintln!(
                        "[OUT-BUDGET] mlp out (h_op·Wdown): frac {} MEASURED {bits} bits, \
                         bound {bound}, budget {} (guard slack {})",
                        f.get(),
                        crate::scale::MANTISSA_BITS,
                        bound - bits,
                    );
                }
            }
            crate::scale::check_headroom("mlp out (h_op·Wdown)", bits);
        }
        f.get()
    };

    // CAPTURE (proving only; `None` for the timing harness, which is therefore
    // byte- and cost-identical): hand the reduction every resident intermediate
    // plus the PUBLIC lookup table this block's gather realizes. The table is
    // derived from the witness exactly as the host faithful MLP derives its own
    // (`stark::mlp::faithful_ext::forward`: sorted-unique inputs → their outputs),
    // so the lookup argument binds `silu = table[gate]` under the same trust
    // model as Prover A — the table is a public proof parameter the verifier
    // checks, not something the reduction assumes.
    drop(rg);
    // Clones of `gate` / `up` / `silu` / `h` / `h_op` — five `s×d_ff` buffers,
    // 256 MiB apiece at the reference shape. Witness materialisation.
    let _rg = crate::profile::region("fwd.mlp.capture");
    if let Some(slot) = capture {
        // HOISTED OUT OF THE STRUCT LITERAL SO IT CAN BE TIMED ON ITS OWN, and
        // for no other reason — same expression, same operands, same order
        // relative to every other field (they are clones and moves with no side
        // effects). On the default arm this is `table_from_witness`, a SERIAL
        // indirect comparison sort over `s·d_ff` indices; on the committed arm it
        // is a 256-row derived table. The two differ by ~5 orders of magnitude in
        // work, which is why they must not share a key.
        let table = {
            let _rg = crate::profile::region("fwd.mlp.table");
            if crate::resident::mlp::sound::committed_mlp_lookup_on() || zkml_reduction::skel::silu_swap_on() {
                crate::resident::mlp::sound::public_gate_table(
                    &crate::resident::mlp::sound::silu_spec_of(
                        silu_table,
                        crate::resident::mlp::sound::SiluIndexSpec { gate_frac, gate_shift: sigma },
                    ),
                    sigma,
                )
                .expect("the public gate table is derivable at a ledgered gate_shift")
            } else {
                crate::resident::mlp::sound::table_from_witness(&gate_h, &silu_h)
            }
        };
        *slot = Some(crate::resident::mlp::sound::MlpHalfWitness {
            xc: xc_dev.clone(),
            xc_q,
            xc_frac: frac,
            normed: normed.clone(),
            normed_edge: n_edge,
            gate: gate.clone(),
            gate_frac,
            up: up.clone(),
            silu: silu.clone(),
            h: h.clone(),
            h_op: h_op.clone(),
            h_q,
            h_frac,
            h_op_frac,
            h_op_block,
            h_s,
            out: out.clone(),
            // THE COMMITTED MLP-LOOKUP DISCHARGE swaps the gather table for the
            // 256-row DERIVED one, which is the whole privacy content of the arm:
            // `table_from_witness`'s inputs ARE the pre-activations; this table's
            // are the fp8 alphabet. The gather does not move — `silu` is the same
            // buffer, produced above — only what the statement has to carry in
            // order to name the row that was gathered. Built above so it can be
            // timed apart from the clones around it.
            table,
        });
    }
    // THE TOTAL OPERAND-EDGE SHIFT the escape-hatch cast has to pay back: `h`'s
    // own, PLUS the input edge's `σ` that rode in through `up` (wall #5b). The
    // gate branch's copy left at the lookup and is not here.
    (out, out_frac, (h_frac as i64 - h_op_frac as i64) + sigma)
}

// ---------------------------------------------------------------------------
// The whole-model forward inference prove.
// ---------------------------------------------------------------------------

/// Upload the embedding and run the L stacked faithful layers RESIDENT, returning
/// the final activation handle (`x_final`) and its dyadic frac. Shared verbatim by
/// the harness prove ([`resident_faithful_inference_forward`]) and the SOUND prove
/// ([`resident_faithful_inference_sound`]) so the two run the identical forward —
/// only the head reduction differs.
/// Per-layer resident intermediates the SOUND reduction needs. Captured only
/// when the caller asks (`Some` sink); the timing harness passes `None`, so its
/// dataflow and cost are byte-identical to before capture existed.
pub struct LayerCapture {
    /// The layer INPUT activation `x` and its dyadic frac.
    pub x: DeviceResident<B>,
    pub x_frac: u32,
    /// The attention half's captured witness (`x2 = bf16(x + attn)` plus the
    /// whole per-head interior).
    pub attn_cap: AttnCapture,
    /// The MLP half's resident witness (including its public lookup table).
    pub mlp: crate::resident::mlp::sound::MlpHalfWitness,
    /// **The §2.2 escape hatch.** `out_c = bf16(out)` — the MLP block output
    /// RENORMALISED back to the operand format before it enters the residual.
    /// `out_frac` is the wide `out`'s exponent, i.e. the frac this cast declares;
    /// `out_c_q` is its bf16 image, whose own exponent is `<= 21` by construction.
    ///
    /// This is what breaks the MLP half's five-stage, never-reset exponent chain
    /// (`xc → normed → up → h → out`, DYADIC_REWORK.md §1(b)). Without it the
    /// residual is taken at the finer of `x2`'s ~21 and `out`'s ~54, and the
    /// coarse-and-large addend has to be LIFTED ~33 bits to meet it — which is
    /// the lift that overflows on the real checkpoint. With it, both addends are
    /// on the bf16 grid and `x3_frac <= 21`.
    pub out_c: DeviceResident<B>,
    pub out_c_q: Vec<Bf16>,
    pub out_c_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub out_frac: u32,
    /// `x3 = bf16(x2 + out_c)`: the pre-cast wide sum, quantized output, cast frac.
    pub x3_wide: DeviceResident<B>,
    pub x3_q: Vec<Bf16>,
    pub x3_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    pub x3_frac: u32,
}

/// A bucketed host-byte census: `(bucket, bytes_here, bytes_with_a_real_device)`.
///
/// The two columns differ ONLY under `set_lazy_mirror`: on the laptop a
/// nominally-absent buffer still materialises its mirror (that is what makes the
/// GPU-free suite a faithful gate), while on the box the mirror is empty and the
/// bytes live in VRAM. Reporting one number would make every laptop measurement
/// silently over-read the box by exactly that population — so both are carried.

impl KvCapture {
    fn scrub_host(&mut self, acc: crate::gpu_pipeline::ScrubAcc<'_>) {
        for d in [&mut self.k_pre, &mut self.k_roped, &mut self.k, &mut self.kt, &mut self.v_pre, &mut self.v] {
            d.scrub_host_on(acc);
        }
        crate::gpu_pipeline::scrub_plain_on(&mut self.k_q, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.v_q, acc);
    }
}

impl HeadCapture {
    fn scrub_host(&mut self, acc: crate::gpu_pipeline::ScrubAcc<'_>) {
        for d in [
            &mut self.q_pre, &mut self.q_roped, &mut self.q, &mut self.scores, &mut self.scaled, &mut self.exp,
            &mut self.av, &mut self.num, &mut self.attn_h, &mut self.av_norm,
        ] {
            d.scrub_host_on(acc);
        }
        crate::gpu_pipeline::scrub_plain_on(&mut self.q_q, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.denom, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.denom_field, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.cells, acc);
        crate::gpu_pipeline::scrub_plain_on(&mut self.num_int, acc);
    }
}

impl LayerCapture {
    /// Drop device-resident BF16 code buffers once `p_layer` cast witnesses finish (0 B at opening peak, G-12).
    pub(crate) fn drop_bf16_dev_codes(&mut self) {
        self.attn_cap.x2_q_dev = None;
        self.out_c_q_dev = None;
        self.x3_q_dev = None;
    }

    /// Zero every host copy of the layer's activations (R-SC3).
    pub(crate) fn scrub_host(&mut self) {
        #[cfg(test)]
        let par_bytes = std::sync::atomic::AtomicU64::new(0);
        let acc = {
            #[cfg(test)]
            {
                crate::gpu_pipeline::ScrubAcc::some(&par_bytes)
            }
            #[cfg(not(test))]
            {
                crate::gpu_pipeline::ScrubAcc::none()
            }
        };
        let a = &mut self.attn_cap;
        let m = &mut self.mlp;
        let x = &mut self.x;
        let out_c = &mut self.out_c;
        let x3_wide = &mut self.x3_wide;
        let out_c_q = &mut self.out_c_q;
        let x3_q = &mut self.x3_q;
        let mut scrub_attn = || {
            for d in [&mut a.n1_wide, &mut a.n1_op, &mut a.x2_wide, &mut a.x2, &mut a.attn] {
                d.scrub_host_on(acc);
            }
            crate::gpu_pipeline::scrub_plain_on(&mut a.n1_q, acc);
            crate::gpu_pipeline::scrub_plain_on(&mut a.x2_q, acc);
            if !std::thread::panicking() {
                use rayon::prelude::*;
                a.kv.par_iter_mut().for_each(|kv| kv.scrub_host(acc));
                a.heads.par_iter_mut().for_each(|h| h.scrub_host(acc));
            } else {
                a.kv.iter_mut().for_each(|kv| kv.scrub_host(acc));
                a.heads.iter_mut().for_each(|h| h.scrub_host(acc));
            }
        };
        let mut scrub_rest = || {
            for d in [&mut m.xc, &mut m.normed, &mut m.gate, &mut m.up, &mut m.silu, &mut m.h, &mut m.h_op, &mut m.out] {
                d.scrub_host_on(acc);
            }
            crate::gpu_pipeline::scrub_plain_on(&mut m.xc_q, acc);
            crate::gpu_pipeline::scrub_plain_on(&mut m.h_q, acc);
            if let Some(e) = m.normed_edge.as_mut() {
                e.op.scrub_host_on(acc);
                crate::gpu_pipeline::scrub_plain_on(&mut e.q, acc);
            }
            // Witness-derived (gate values) on the default arm, public otherwise.
            crate::gpu_pipeline::scrub_plain_on(&mut m.table.inputs, acc);
            crate::gpu_pipeline::scrub_plain_on(&mut m.table.outputs, acc);
            for d in [x, out_c, x3_wide] {
                d.scrub_host_on(acc);
            }
            crate::gpu_pipeline::scrub_plain_on(out_c_q, acc);
            crate::gpu_pipeline::scrub_plain_on(x3_q, acc);
        };
        if !std::thread::panicking() {
            rayon::join(scrub_attn, scrub_rest);
        } else {
            scrub_attn();
            scrub_rest();
        }
        #[cfg(test)]
        crate::gpu_pipeline::add_scrub_bytes_tl(par_bytes.load(std::sync::atomic::Ordering::Relaxed));
    }
}

/// Layer captures whose host copies are zeroed when the owner drops them,
/// on every path out (R-SC3).
#[derive(Default)]
pub struct ScrubCaps(pub Vec<LayerCapture>);

impl std::ops::Deref for ScrubCaps {
    type Target = Vec<LayerCapture>;
    fn deref(&self) -> &Vec<LayerCapture> {
        &self.0
    }
}

impl std::ops::DerefMut for ScrubCaps {
    fn deref_mut(&mut self) -> &mut Vec<LayerCapture> {
        &mut self.0
    }
}

impl Drop for ScrubCaps {
    fn drop(&mut self) {
        self.0.iter_mut().for_each(LayerCapture::scrub_host);
    }
}

pub type MemCensus = Vec<(&'static str, usize, usize)>;

/// Accumulate labelled byte counts, merging repeats. Deliberately a linear scan
/// over a handful of buckets, not a map.
#[derive(Default)]
pub struct MemAcc(pub MemCensus);

impl MemAcc {
    pub fn add(&mut self, k: &'static str, here: usize, boxed: usize) {
        match self.0.iter_mut().find(|r| r.0 == k) {
            Some(r) => {
                r.1 += here;
                r.2 += boxed;
            }
            None => self.0.push((k, here, boxed)),
        }
    }
    /// A device-resident buffer's HOST mirror.
    pub fn dr<T>(&mut self, k: &'static str, d: &DeviceResident<T>) {
        let b = d.len() * std::mem::size_of::<T>();
        self.add(k, b, if d.is_absent() { 0 } else { b });
    }
    /// A plain host vector — present on both sides by construction.
    pub fn v<T>(&mut self, k: &'static str, x: &[T]) {
        let b = x.len() * std::mem::size_of::<T>();
        self.add(k, b, b);
    }
    pub fn totals(&self) -> (usize, usize) {
        self.0.iter().fold((0, 0), |(a, b), r| (a + r.1, b + r.2))
    }
}

/// THE WITNESS-SIDE MEMORY CENSUS. Walk every buffer one [`LayerCapture`] holds
/// and bucket it, so the `RSS = intercept + slope·L` law measured on the box can
/// be DECOMPOSED instead of guessed at.
///
/// Buckets are chosen by how they SCALE, because that is the only thing that
/// decides which term binds at a bigger shape:
/// * `attn.s2` — the per-head `s × s` trio (`scores`, `scaled`, `exp`). O(H·s²).
/// * `attn.head` / `attn.kv` — the per-head / per-group interiors. Mostly
///   `s × d_head`, but `num`, `attn_h` and `num_int` are `s × d_model`, so this
///   bucket is O(H·s·d_head) + O(H·s·d_model) and the second term dominates at
///   real width. THE REQUANT DOMAIN LEVER moves `num_int` (and empties `num`) to
///   the `s × d_head` side.
/// * `attn.cells` — the softmax requant reveal, 24 B per element over
///   `s × d_model` in the `U` domain and `s × d_head` in the HEAD one.
/// * `attn.pub` — mask (O(s²)), RoPE tables, wide-exp tables. PUBLIC and
///   DUPLICATED PER LAYER, which is why it is its own row.
/// * `mlp.ff` — the `s × d_ff` chain. O(s·d_ff).
/// * `mlp.table` — the public SiLU table, also duplicated per layer.
/// * `resid` — everything `s × d_model`.
pub fn capture_bytes(cap: &LayerCapture, acc: &mut MemAcc) {
    let a = &cap.attn_cap;
    acc.dr("resid", &cap.x);
    acc.dr("resid", &cap.out_c);
    acc.v("resid", &cap.out_c_q);
    acc.dr("resid", &cap.x3_wide);
    acc.v("resid", &cap.x3_q);
    acc.dr("resid", &a.n1_wide);
    acc.dr("resid", &a.n1_op);
    acc.v("resid", &a.n1_q);
    acc.dr("resid", &a.x2_wide);
    acc.dr("resid", &a.x2);
    acc.v("resid", &a.x2_q);
    acc.dr("resid", &a.attn);
    acc.v("attn.pub", &a.mask);
    acc.v("attn.pub", &a.rope_c);
    acc.v("attn.pub", &a.rope_s);
    for t in &a.tables.int_tables {
        acc.v("attn.pub", t);
    }
    for t in &a.tables.tables {
        acc.v("attn.pub", t);
    }
    for kv in &a.kv {
        for d in [&kv.k_pre, &kv.k_roped, &kv.k, &kv.kt, &kv.v_pre, &kv.v] {
            acc.dr("attn.kv", d);
        }
        acc.v("attn.kv", &kv.k_q);
        acc.v("attn.kv", &kv.v_q);
    }
    for h in &a.heads {
        for d in [&h.scores, &h.scaled, &h.exp] {
            acc.dr("attn.s2", d);
        }
        for d in [&h.q_pre, &h.q_roped, &h.q, &h.av, &h.num, &h.attn_h, &h.av_norm] {
            acc.dr("attn.head", d);
        }
        acc.v("attn.head", &h.q_q);
        acc.v("attn.head", &h.denom);
        acc.v("attn.head", &h.denom_field);
        acc.v("attn.head", &h.num_int);
        acc.v("attn.cells", &h.cells);
    }
    let m = &cap.mlp;
    acc.dr("resid", &m.xc);
    acc.v("resid", &m.xc_q);
    acc.dr("resid", &m.normed);
    acc.dr("resid", &m.out);
    if let Some(e) = &m.normed_edge {
        acc.dr("resid", &e.op);
        acc.v("resid", &e.q);
    }
    for d in [&m.gate, &m.up, &m.silu, &m.h, &m.h_op] {
        acc.dr("mlp.ff", d);
    }
    acc.v("mlp.ff", &m.h_q);
    acc.v("mlp.table", &m.table.inputs);
    acc.v("mlp.table", &m.table.outputs);
}

/// What one layer's residual tail produces. A struct rather than the 5-tuple it
/// grew out of: the escape hatch made it 8 fields, and a positional tuple of
/// eight `u32`s and three device handles is exactly how a frac gets swapped with
/// a length (the mistake [`Frac`] exists to prevent).
fn cast_bf16_maybe_dev(
    p: &mut GpuPipeline,
    src: &DeviceResident<B>,
    wide_frac: u32,
    target_frac: u32,
    timing: bool,
    allow_dev: bool,
) -> (DeviceResident<B>, Vec<Bf16>, Option<crate::gpu1to1::wf_codes::Bf16DevCodes>) {
    #[cfg(feature = "cuda_kernels")]
    {
        let on = allow_dev
            && !timing
            && p.skip_witness_oracle()
            && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A8)
            && !crate::gpu1to1::flags::gate_mode()
            && !crate::gpu1to1::fwdmod::fwdmod_on()
            && !crate::gpu1to1::fwdmod::compare_on()
            && zkml_reduction::skel::silu_swap_on()
            && bf16_cast_committed(src.len(), target_frac);
        if on {
            if let Some((dev, codes)) = crate::gpu1to1::a8::hook_cast_bf16_dev(p, src, wide_frac, target_frac) {
                return (dev, Vec::new(), Some(codes));
            }
        }
    }
    let _ = (timing, allow_dev);
    let (dev, q) = p.cast_resident_scaled::<Bf16>(src, wide_frac, target_frac);
    (dev, q, None)
}

struct Layered {
    /// The layer output `x3c = bf16(x3_wide)`, and the exponent it hands the next
    /// layer (read off the bf16 FORMAT).
    x3c: DeviceResident<B>,
    next_frac: u32,
    /// The §2.2 escape hatch's cast — see [`LayerCapture::out_c`].
    out_c: DeviceResident<B>,
    out_c_q: Vec<Bf16>,
    out_c_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    out_frac: u32,
    x3_wide: DeviceResident<B>,
    x3_q: Vec<Bf16>,
    x3_q_dev: Option<crate::gpu1to1::wf_codes::Bf16DevCodes>,
    x3_frac: u32,
}

/// **DERIVE EVERY RMSNorm ROW SCALE INSIDE THE FORWARD THAT IS BEING PROVEN.**
///
/// [`derive_inference_row_scales`] answers the same question with a whole SHADOW
/// FORWARD — `L` capturing layer runs plus `L` attention-half probes, measured at
/// 83.3% + 16.6% of a bucket that at L=15 seq 4096 was 2380.55 s against PROVE's
/// 708.55 s. All of it exists to learn `2L+1` vectors of length `s` that the
/// proving forward is in a position to read off for free: it holds `x` before it
/// needs `attn_r[l]` and it holds `x2` before it needs `mlp_rf[l]`.
///
/// So when [`run_forward_layers_ingested`] is handed one of these, it derives
/// each scale AT THE SITE, from the buffer that site normalizes, with the same
/// [`crate::scale::rmsnorm_row_scales`] rule and at the same `(buffer, frac)`
/// pair the shadow forward used — which is why the values are bit-identical and
/// the Fiat–Shamir fingerprint does not move. `layers[l].attn_r` / `.mlp_rf` are
/// then placeholders the forward never reads.
///
/// `None` (the default at every existing call site) is the SUPPLY path: the
/// caller states the scales and the forward uses them verbatim. That path is not
/// vestigial — [`derive_inference_row_scales_certified`] and the wall-#4
/// mutation gate exist to drive a DIFFERENT rule through it.
#[derive(Debug, Default)]
pub struct InlineRowScales {
    /// The number of significant bits each row scale must keep — `ZKML_R_FRAC`.
    /// `0` is the historical fixture (`r = 1`, RMSNorm as the identity) and is
    /// handled by `rmsnorm_row_scales` itself, so it needs no special case here.
    pub target_bits: u32,
    /// Filled in LAYER order as the forward runs. One `s`-vector per layer.
    pub attn_r: Vec<Vec<B>>,
    /// Ditto, the MLP half's.
    pub mlp_rf: Vec<Vec<B>>,
}

impl InlineRowScales {
    pub fn new(target_bits: u32) -> Self {
        Self { target_bits, ..Default::default() }
    }
}

/// The stacked-layer forward with the internal forward as the witness supplier —
/// i.e. the pre-seam behaviour, bit- and transcript-identical.
///
/// Every production caller uses this. [`run_forward_layers_ingested`] is the same
/// function with the CODESIGN pillar-1 seam exposed; this is a delegate rather
/// than a copy so the two cannot drift.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_forward_layers(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    reveal_d2h_bytes: &mut usize,
    input_edge: bool,
    capture: Option<&mut Vec<LayerCapture>>,
    inline_rs: Option<&mut InlineRowScales>,
    // **THE GENERATION-ONLY K/V CACHE** — see [`KvCache`]. `None` on every
    // proving path and every pre-2026-09-22 caller.
    kv_cache: Option<&mut KvCache>,
) -> (DeviceResident<B>, u32) {
    run_forward_layers_ingested(
        p,
        x0,
        x0_frac,
        layers,
        rope_cfg,
        dims,
        reveal_d2h_bytes,
        input_edge,
        &mut crate::witness_ingest::WitnessIngest::internal(),
        capture,
        inline_rs,
        kv_cache,
    )
}

/// **THE INGESTION SEAM'S ENTRY POINT** (`CODESIGN_ARCHITECTURE.md` pillar 1,
/// increment 1). The stacked-layer forward, with the sites listed in `ingest`
/// SUPPLIED from outside instead of re-computed.
///
/// `ingest = WitnessIngest::internal()` is exactly [`run_forward_layers`].
///
/// What ingestion does NOT change: an ingested tensor is handed to the identical
/// downstream code, so it meets every budget guard, cast check, wall-#7 bound and
/// reveal argument the computed one does — see `witness_ingest`'s module docs for
/// the inventory and `the_seam_refuses_a_tampered_ingested_tensor_exactly_as_it_
/// refuses_the_same_values_internally` for the gate.
#[allow(clippy::too_many_arguments)]
pub fn run_forward_layers_ingested(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    reveal_d2h_bytes: &mut usize,
    // WALL #5b — the MLP half's fp8 INPUT operand edge. `true` on the INFERENCE
    // paths; `false` for the TRAINING spine, which shares this forward and whose
    // backward has not been converged onto the operand yet.
    input_edge: bool,
    ingest: &mut crate::witness_ingest::WitnessIngest,
    mut capture: Option<&mut Vec<LayerCapture>>,
    // `Some` = derive every row scale HERE, from the buffer that site normalizes,
    // instead of taking the caller's. See [`InlineRowScales`].
    mut inline_rs: Option<&mut InlineRowScales>,
    // See [`KvCache`]. FILL (`pos == None`) is byte-identical to `None` here —
    // it only WRITES. A STEP (`pos == Some(p)`) requires `dims.n_s_vars == 0`:
    // the caller hands this function a ONE-ROW window and the cache supplies the
    // key axis.
    mut kv_cache: Option<&mut KvCache>,
) -> (DeviceResident<B>, u32) {
    let (s, dm) = (dims.s(), dims.dm());
    let adims = dims.attn_dims();
    assert!(
        kv_cache.as_ref().and_then(|c| c.pos).is_none() || s == 1,
        "a KV decode STEP runs a one-row window; the cache carries the key axis"
    );
    let timing = p.is_timing_only();
    // The no-mirror timing path stages PLACEHOLDER buffers, so there is nothing to
    // take an RMS of — a derivation there would silently normalize by zeros. The
    // two modes are exclusive and this says so at the boundary rather than in a
    // wrong number three frames later.
    assert!(
        !(timing && inline_rs.is_some()),
        "ZKML_TIMING_ONLY stages placeholder activations; row scales cannot be derived from them"
    );

    let mut cur = p.upload_base_lazy(x0);
    let mut frac = x0_frac;

    // Per-op PROFILE (ZKML_PROFILE=1): the whole stacked-layer forward vs the head,
    // so the box burst SHOWS where the inference ms/tok goes — in particular whether
    // the head (unembed GEMM + logits restrict + sum-check) dominates a forward-only
    // token. Off by default (byte-identical).
    // THE WEIGHT REGISTRY's model-layer base. `layers` is a SLICE, and the
    // row-scale derivation re-enters this function with a ONE-ELEMENT slice per
    // layer, so `l_idx` alone would key every layer as layer 0 and the registry
    // would serve layer 0's weights to layer 7. The caller states which model
    // layer local index 0 is; here we advance it, and restore it on the way out
    // because this function nests inside its own caller's loop.
    let site_base = p.weight_site_layer();
    for (l_idx, l) in layers.iter().enumerate() {
        p.set_weight_site_layer(site_base + l_idx);
        assert_eq!(l.heads.len(), dims.n_q_heads, "one HeadW per q-head");
        assert_eq!(l.kv.len(), dims.n_kv_heads, "one KvW per kv-group");
        assert_eq!(l.attn_r.len(), s, "attn rsqrt scalar per row");
        assert_eq!(l.mlp_rf.len(), s, "mlp rsqrt scalar per row");

        let cap_on = capture.is_some();
        // THIS layer's slice of the cache. Rebuilt per iteration because the
        // closure below borrows `p` and the cache at the same time.
        let kv_layer = kv_cache.as_deref_mut().map(|c| KvView {
            n_kv_vars: c.n_kv_vars,
            pos: c.pos,
            slots: &mut c.layers[l_idx],
        });
        let mut attn_cap: Option<AttnCapture> = None;
        let mut mlp_cap: Option<crate::resident::mlp::sound::MlpHalfWitness> = None;
        let x_in_frac = frac;
        // THE INLINE ROW-SCALE DERIVATION. `target` is the only thing the closure
        // needs to know; the two derived vectors come back out through
        // `derived_a` / `derived_m` because the closure cannot also hold
        // `inline_rs` while `p` is borrowed.
        let target = inline_rs.as_deref().map(|i| i.target_bits);
        let mut derived_a: Option<Vec<B>> = None;
        let mut derived_m: Option<Vec<B>> = None;
        let allow_dev_bf16 = !cap_on || layers.len() == 1;
        let Layered {
            x3c: x3c_dev,
            next_frac,
            out_c: out_c_cap,
            out_c_q: out_c_q_cap,
            out_c_q_dev: out_c_q_dev_cap,
            out_frac: out_frac_cap,
            x3_wide: x3_wide_cap,
            x3_q: x3_q_cap,
            x3_q_dev: x3_q_dev_cap,
            x3_frac: x3_frac_cap,
        } = crate::profile::timed("inference.layer", || {
            // attention sub-block (rmsnorm→QKV→softmax→O-proj+residual) → x2 (bf16).
            // DYADIC REWORK: the attention half now reports its output exponent
            // instead of the caller re-deriving it with a field search. `x2` is a
            // bf16 CAST OUTPUT, so its exponent is read off the FORMAT
            // (`scale::quantized_frac`) — mechanism (1), exact and unaliasable.
            // (1) THE ATTENTION SITE normalizes the layer INPUT, and the layer
            //     input is `cur` — which the attention half is about to
            //     materialize for its own residual anyway. Same buffer, same
            //     frac, same rule as the shadow forward's step (1).
            derived_a = crate::profile::timed("inference.layer.rowscale", || {
                target.map(|k| {
                    let xh = p.materialize(&cur);
                    if crate::v13_census::on() {
                        crate::v13_census::rms_site("attn", site_base + l_idx, &xh, frac, s, dm);
                    }
                    rmsnorm_row_scales_par(&xh, Frac(frac), s, dm, k).0
                })
            });
            let attn_r: &[B] = derived_a.as_deref().unwrap_or(l.attn_r);
            let (x2, x2_frac) = crate::profile::timed("inference.layer.attn", || {
                attn_block_forward_resident(
                    p, &cur, frac, attn_r, &l.heads, &l.kv, l.scales, rope_cfg, adims,
                    reveal_d2h_bytes,
                    if cap_on { Some(&mut attn_cap) } else { None },
                    kv_layer,
                    allow_dev_bf16,
                )
            });

            // (2) THE MLP SITE normalizes `xc = bf16(x2)`, and `x2` is right
            //     here. THIS is the line that deletes the shadow forward's
            //     attention-half PROBE outright: the probe existed only to learn
            //     `x2` before committing to `mlp_rf`, and a forward that has
            //     already run the attention half has nothing left to probe for.
            //     `xc` IS `x2` — the MLP half's first op is a `Bf16` cast of an
            //     already-bf16 buffer, so the cast is the identity.
            derived_m = crate::profile::timed("inference.layer.rowscale", || {
                target.map(|k| {
                    let x2h = p.materialize(&x2);
                    if crate::v13_census::on() {
                        crate::v13_census::rms_site("mlp", site_base + l_idx, &x2h, x2_frac, s, dm);
                    }
                    rmsnorm_row_scales_par(&x2h, Frac(x2_frac), s, dm, k).0
                })
            });
            let mlp_rf: &[B] = derived_m.as_deref().unwrap_or(l.mlp_rf);

            // MLP sub-block (rmsnorm→gate/up→silu→down) → out, with its analytic
            // exponent (DYADIC_REWORK.md §2.1 mechanisms 2+3).
            // WALL #5a: the tensor the MLP GEMMs multiply is `code·2^-s`, the
            // REAL weight. `scale::scaled_weight_field` is the ONE definition the
            // committed copy (`resident::model::sound::layer_field_weights`) also
            // uses, so the forward and the commitment cannot drift.
            // The three `scaled_weight_field` materialisations used to happen
            // HERE, unconditionally, on every entry. They now live inside the
            // registry's producer, so a layer whose weights are already resident
            // pays neither the 3 × 128 MiB allocation nor the transfer.
            // `out_shift` is THE OPERAND-EDGE DESCALE: `out` denotes
            // `out_real · 2^s` because the fp8 operand carries the per-tensor
            // scale (§2.2), and the escape-hatch cast below states its bf16
            // targets `s` fracs finer — the dequantize step of an fp8 GEMM, and
            // the only place the scale leaves. Returned by the forward rather
            // than read off the capture, so a capture-OFF run is the same forward.
            let (out, out_frac, out_shift) = crate::profile::timed("inference.layer.mlp", || {
                mlp_block_forward_resident(
                    p, &x2, x2_frac, l.wgate, l.wup, l.wdown, l.scales, l.silu_table, mlp_rf,
                    dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars, input_edge, l_idx, ingest,
                    if cap_on { Some(&mut mlp_cap) } else { None },
                )
            });

            // ── The §2.2 ESCAPE HATCH: renormalise BEFORE the residual ──────
            //
            // `out_c = bf16(out)`. Without this the residual is taken at
            // `max(x2_frac ~21, out_frac ~54)`, and the coarse-and-large addend
            // `x2` has to be lifted ~33 bits to meet the fine-and-small `out`.
            // That LIFT — not either buffer alone — is what exceeds the 62-bit
            // mantissa on the real checkpoint (DYADIC_REWORK.md §1's "why
            // shrinking the weights makes it worse"). Rounding `out` back to the
            // operand format puts both addends on the bf16 grid, so `x3_frac` is
            // `<= 21` and the per-layer budget RESETS instead of accumulating.
            //
            // It is a proven primitive, not a new argument: exactly the same
            // `cast_resident` the layer boundary already runs, reduced by the
            // same `reduce::cast_reduce::<Bf16>` in `resident::layer_sound`. What
            // it costs is one more O(2^(ns+nm)) cast reveal per layer.
            //
            // TIMING: `x2`/`out` are empty-mirror device outputs, so stage a
            // placeholder — device-pure; the next layer consumes the cast handle.
            crate::profile::timed("inference.layer.tail", || {
            let _rg = crate::profile::region("fwd.tail");
            if timing {
                let out_c_dev = p.adopt_resident_base(vec![B::from(0u64); s * dm]);
                let (out_c, out_c_q) = p.cast_resident::<Bf16>(&out_c_dev, 0);
                let x3_dev = p.adopt_resident_base(vec![B::from(0u64); s * dm]);
                let (c, q) = p.cast_resident::<Bf16>(&x3_dev, 0);
                Layered {
                    x3c: c,
                    next_frac: 0,
                    out_c,
                    out_c_q,
                    out_c_q_dev: None,
                    out_frac: 0,
                    x3_wide: x3_dev,
                    x3_q: q,
                    x3_q_dev: None,
                    x3_frac: 0,
                }
            } else {
                // THE DESCALE (§2.2): decode `out` at its own exponent, state the
                // bf16 targets `out_shift` fracs finer, i.e. round `out·2^-s` =
                // the true MLP output. See `resident::mlp::sound::out_cast_fracs`.
                let (out_wide_f, out_target) =
                    crate::resident::mlp::sound::out_cast_fracs(out_frac, out_shift);
                let (out_c, out_c_q, out_c_q_dev) =
                    cast_bf16_maybe_dev(p, &out, out_wide_f, out_target, false, allow_dev_bf16);
                // `out_c` is a bf16 CAST OUTPUT, so its exponent comes off the
                // FORMAT — mechanism (1), exact and unaliasable — or off the
                // format BOUND where the site is committed (`ledger_bf16_frac`).
                let out_c_frac = ledger_bf16_frac(s * dm, out_target, &out_c_q);

                // A sum is only defined at a COMMON scale: `scale::sum` is the max
                // of the addends' exponents, and the coarser addend is LIFTED to it
                // (that lift is what `buffer_budget` charges and what overflowed).
                // Both addends are now bf16, so the max is <= 21.
                let x3_analytic = crate::scale::sum(Frac(x2_frac), Frac(out_c_frac));
                let x3_committed = bf16_cast_committed(s * dm, x3_analytic.get());
                #[cfg(feature = "cuda_kernels")]
                let cf_tail = w5_cf_gpu_on(timing);
                #[cfg(not(feature = "cuda_kernels"))]
                let cf_tail = false;
                let (x3_dev, x3_frac) = if cf_tail {
                    #[cfg(feature = "cuda_kernels")]
                    {
                        let hiding = crate::gpu1to1::fwd5::hiding_on();
                        let prof = zkml_reduction::privacy_profile::active();
                        let _rg = crate::profile::region("fwd.tail.budget");
                        crate::gpu1to1::fwdmod::hedge_cf::tail_cf(
                            p,
                            &x2,
                            &out_c,
                            x3_analytic,
                            x3_committed,
                            hiding,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{}", crate::gpu1to1::fwdmod::hedge_cf::refusal_text(prof, "fwd.tail", &e))
                        })
                    }
                    #[cfg(not(feature = "cuda_kernels"))]
                    unreachable!()
                } else {
                    let (x2_h, out_c_h) = (p.materialize(&x2), p.materialize(&out_c));
                    // KEYED `hst.residual` — the MLP residual add (host glue).
                    let x3_wide: Vec<B> = crate::profile::timed("hst.residual", || {
                        x2_h.iter().zip(&out_c_h).map(|(&a, &b)| a + b).collect()
                    });
                    crate::scale::trace_buffer("x3_wide (x2 + bf16(mlp out))", &x3_wide);
                    crate::scale::trace_magnitude("x2  (attn residual)", &x2_h, Frac(x2_frac));
                    crate::scale::trace_magnitude("out_c (mlp out, descaled)", &out_c_h, Frac(out_c_frac));
                    // `guard_budget` measures the budget FIRST (uncapped, integer
                    // domain) so an over-budget buffer names the escape hatch instead
                    // of dying in `cast_resident` three frames later with the wrong
                    // blame. With the hatch on, this buffer should never come close.
                    // Two more SERIAL `s×d_model` scans (`integer_reading` then
                    // `decode_at`), attributed apart from the casts around them.
                    let x3_frac_f = {
                        let _rg = crate::profile::region("fwd.tail.budget");
                        crate::scale::guard_budget("x3 = x2 + bf16(mlp_out)", &x3_wide, x3_analytic)
                    }
                    .unwrap_or_else(|e| {
                        panic!(
                            "{e} — x3 = x2 + bf16(mlp_out) at analytic frac {} \
                             (x2 {x2_frac}, out_c {out_c_frac}); see DYADIC_REWORK.md §1",
                            x3_analytic.get()
                        )
                    });
                    // On the bf16 committed arm there is no reveal for the ledger's
                    // `layer.x3` row to read `tz` off, so the row is `declared ==
                    // analytic` and the forward does NOT tighten here. `guard_budget`
                    // still ran: the budget check is the same, the declaration is the
                    // bound. (The predicate is frac-independent for bf16, so keying
                    // it on the analytic frac and on the tightened one agree.)
                    let x3_frac = if x3_committed { x3_analytic.get() } else { x3_frac_f.get() };
                    crate::scale::trace_magnitude("x3  (layer output)", &x3_wide, Frac(x3_frac));
                    (p.adopt_resident_base(x3_wide), x3_frac)
                };
                let (x3c, x3q, x3q_dev) = cast_bf16_maybe_dev(p, &x3_dev, x3_frac, x3_frac, false, allow_dev_bf16);
                // Next layer's input exponent: read off the bf16 FORMAT of the cast
                // output, never searched — or the format bound where committed.
                let nf = ledger_bf16_frac(s * dm, x3_frac, &x3q);
                Layered {
                    x3c,
                    next_frac: nf,
                    out_c,
                    out_c_q,
                    out_c_q_dev,
                    out_frac,
                    x3_wide: x3_dev,
                    x3_q: x3q,
                    x3_q_dev: x3q_dev,
                    x3_frac,
                }
            }
            })
        });
        // The Ozaki scratch cache must not outlive the layer (opening headroom).
        #[cfg(feature = "cuda_kernels")]
        {
            // ZKML-DISPATCH-UNREGISTERED: host cache trim, no compute site.
            let _ = crate::gpu_ntt::ozaki_pool_trim();
        }
        if let Some(irs) = inline_rs.as_deref_mut() {
            irs.attn_r.push(derived_a.take().expect("inline attn row scale"));
            irs.mlp_rf.push(derived_m.take().expect("inline mlp row scale"));
        }
        if let Some(sink) = capture.as_deref_mut() {
            let x_in = std::mem::replace(&mut cur, x3c_dev);
            let a = attn_cap.take().expect("attention capture");
            let lc = LayerCapture {
                x: x_in,
                x_frac: x_in_frac,
                attn_cap: a,
                mlp: mlp_cap.take().expect("mlp capture"),
                out_c: out_c_cap,
                out_c_q: out_c_q_cap,
                out_c_q_dev: out_c_q_dev_cap,
                out_frac: out_frac_cap,
                x3_wide: x3_wide_cap,
                x3_q: x3_q_cap,
                x3_q_dev: x3_q_dev_cap,
                x3_frac: x3_frac_cap,
            };
            #[cfg(feature = "cuda_kernels")]
            if crate::gpu1to1::fwdmod::compare_on() {
                // Inline row scales (derived in this pass) override the weights'.
                let (rn1, rn2): (Vec<B>, Vec<B>) = match inline_rs.as_deref() {
                    Some(i) => (
                        i.attn_r.last().cloned().unwrap_or_else(|| l.attn_r.to_vec()),
                        i.mlp_rf.last().cloned().unwrap_or_else(|| l.mlp_rf.to_vec()),
                    ),
                    None => (l.attn_r.to_vec(), l.mlp_rf.to_vec()),
                };
                fwdmod_hook::compare_layer(p, &lc, l, &dims, l_idx, &rn1, &rn2);
            }
            sink.push(lc);
        } else {
            cur = x3c_dev;
        }
        frac = next_frac;
    }
    p.set_weight_site_layer(site_base);
    (cur, frac)
}

/// Run the whole-model faithful forward INFERENCE resident and prove the final
/// Every RMSNorm site's PUBLIC row scale, derived from the buffer that site
/// actually normalizes. See [`derive_inference_row_scales`].
pub struct DerivedRowScales {
    /// Per layer, the attention half's scale — the rsqrt of the layer INPUT `x`.
    pub attn_r: Vec<Vec<B>>,
    /// Per layer, the MLP half's scale — the rsqrt of `xc = bf16(x2)`.
    pub mlp_rf: Vec<Vec<B>>,
    /// The head's scale — the rsqrt of `x_final`.
    pub final_rf: Vec<B>,
    /// Each site's derived PUBLIC exponent, in the order
    /// `[attn_0, mlp_0, attn_1, mlp_1, …, head]`. Reported, not consumed: the
    /// forward and the verifier both re-read it with `scale::leaf_frac`.
    pub fracs: Vec<u32>,
}

/// **DERIVE EVERY RMSNorm ROW SCALE, SEQUENTIALLY — the wall-#4 harness cure.**
///
/// The row scales are PUBLIC protocol inputs on the inference path, so how a
/// caller obtains them is its own business — but not every way of obtaining them
/// runs a model that exists. The previous derivation was a GLOBAL FIXED-POINT
/// ITERATION: seed every site, run the whole L-layer forward, re-read every
/// site, repeat. Its seed for the MLP sites was `r = 1`, i.e. **RMSNorm as the
/// identity at every MLP site of every layer**, and Llama's exporter folds the
/// norm weights into the projections, so that is not "unscaled", it is a
/// divergent model: measured on the real checkpoint, the MLP output grows `2^19`
/// per layer under it and pass 0 of the iteration blows the 62-bit mantissa
/// budget at **layer 2** before it can observe anything. That — not the model,
/// and not the width — is why L=3 died while full-width L=1 proved fine.
///
/// This derives the scales the way the pipeline being attested computes them:
/// **in order, each from its own input**, so no site is ever evaluated inside a
/// stack of un-normalized layers. Layer `l`'s attention scale is the rsqrt of the
/// layer input, which is already exact; its MLP scale is the rsqrt of `xc`, which
/// needs the attention half to have run — so the layer is run twice, exactly as
/// `resident::model::train_sound::derive_row_scales` (the twin that has always been
/// correct) does. `xc` does NOT depend on `mlp_rf`, so the probe's own MLP scale
/// is free; it is seeded with the layer's ATTENTION scale rather than with `1`,
/// which keeps the probe's own MLP interior inside the budget it is measuring.
///
/// Cost is `2L` layer runs and it is EXACT — against the iteration's `passes × L`
/// (capped at 5 full-depth passes, which at L=16 could not converge at all: a
/// pass fixes a site only once every site upstream of it is fixed, so exact
/// convergence needed ~2L+1).
///
/// # THAT `2L` IS A WHOLE SECOND FORWARD, AND IT IS IN NO BUCKET
///
/// "Derive the row scales" reads like a per-row RMS. It is not: it is `L`
/// CAPTURING layer forwards ([`run_one_layer_forward`], the same
/// `run_forward_layers` the proving forward runs) plus `L` attention-only probe
/// passes. MEASURED, L=4 seq 512 at real Llama-3.2-1B widths, GPU-free, under
/// `ZKML_PROFILE=1`:
///
/// ```text
///   rscale.definitive   277.26 s   83.3%   4 calls   (the L full layer runs)
///   rscale.probe_attn    55.15 s   16.6%   4 calls   (the L attention halves)
///   rscale.rule           0.16 s    0.05%  9 calls   (scale::rmsnorm_row_scales)
/// ```
///
/// i.e. the row-scale ARITHMETIC is 0.05% and the shadow forward is 99.95%. In
/// the same run `fwd.total` was 345.66 s and `PROVE` 29.03 s, so this derivation
/// alone outweighs the headline bucket by ~11×. `res.witness_gemm` fired 1753
/// times: 1164 of them (66%) were this function's.
///
/// It is WITNESS-side by [`crate::resident::model::sound::SoundTimings::forward`]'s
/// own definition ("the capturing in-field forward"), and it amortises across
/// NOTHING — the scales are a function of `x0`, so every prompt and every member
/// of a `ZKML_BATCH` pays it in full.
///
/// **The lever, unbuilt.** The proving forward computes `x` before it needs
/// `attn_r[l]` and computes `x2` before it needs `mlp_rf[l]`, so both scales
/// could be derived INLINE, from the buffers the proven forward already has —
/// which would delete this function's 99.95% and leave the 0.05%. The row scales
/// are plaintext public fields of the proof (`resident/model/sound.rs:1228-1230`),
/// not commitments, and each layer's reduction reads them at layer time, so
/// nothing needs them before the forward starts. What blocks it today is only
/// that the CALLER must hand `prove_model_sound` a finished `LayerWeights`.
///
/// `target_bits == 0` returns `r = 1` everywhere (RMSNorm as the identity), the
/// historical fixture, without running anything.
pub fn derive_inference_row_scales(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    target_bits: u32,
) -> DerivedRowScales {
    derive_inference_row_scales_with(x0, x0_frac, layers, rope_cfg, dims, target_bits, &|x, f, r, c, t| {
        crate::scale::rmsnorm_row_scales(x, f, r, c, t)
    })
}

/// **THE X of `BREAK3_RIDERS.md` §2.4** — the row-scale RULE that cannot return
/// a scale its own rsqrt certificate refuses.
///
/// `scale::rmsnorm_row_scales` PINS `k` at "the smallest exponent giving every
/// row `target_bits` significant bits", so `|r²s − 1| ≈ 2^(1−target_bits)` and
/// the grid sustains an `accuracy_bits` of about `target_bits − 1`. MEASURED
/// (`rowscale_certify::tests::what_accuracy_band_each_row_scale_grid_sustains`),
/// that means **`scale::ROW_SCALE_TARGET_BITS = 6` sustains NO admissible
/// accuracy at all** against `rsqrt::MIN_RSQRT_ACCURACY_BITS = 8`, which is a
/// floor inside the primitive that no caller may lower (lowering it is
/// `REDTEAM_SWEEP_TWINS.md` §T1's measured 3046× row-scale forgery). So the day
/// the certificate is wired, every site derived by the pinning rule is REFUSED —
/// including honest ones. That is a LIVENESS wall, not a soundness one, and this
/// is its fix.
///
/// [`resident::model::train_sound::rms_site_at`] is the fix, not a new design: the
/// TRAINING path has always searched `k_want, k_want−1, … 0, k_want+1 …
/// k_want+24`, testing each candidate with the NON-panicking
/// `reduce::check_rsqrt_approx` probe and returning the first the verifier will
/// accept. Liveness then holds by construction.
///
/// # Two things this rule does that the pinning rule does not
///
/// * **`in_frac` is DERIVED** (`activation_frac(x)`), not taken from the caller's
///   declared `Frac`. §2.3's whole point: over-declaring `in_frac` raises
///   `ms_frac` and certifies `r` against a mean square `2^(2Δ)` too small, which
///   is the T1 attack at this site. The declared frac is used only as a
///   diagnostic here (see the `debug_assert`).
/// * **`accuracy_bits` is pinned at the FLOOR**, `MIN_RSQRT_ACCURACY_BITS`, per
///   §2.4's second bullet — not at the tightest derivable value.
///   `rsqrt.rs:79-87` names the tighter statement and calls it "the remaining
///   tightening, NOT implemented here"; it is `VERIFIER_BOUNDARY.md` finding #7
///   and has its own gates.
///
/// # NOT THE DEFAULT YET, and that is deliberate
///
/// Switching [`derive_inference_row_scales`] onto this rule raises the effective
/// `k` by ~6 bits at every RMSNorm site, and §2.4 is explicit that **that is a
/// MODEL CHANGE**: `scale.rs:596-641` argues it is bit-neutral at the sites it
/// feeds and wall #4's point was that a LARGER `k` is the safe direction, but
/// the real-checkpoint fidelity oracle
/// (`stark::model::faithful_ext::real_llama_faithful_argmax_and_proof`, argmax
/// 12366) **has never been run at a searched `k`**. The rule lands here, gated,
/// so the flip is one line behind that run instead of being bundled with it.
pub fn certified_row_scale_rule(
    x: &[B],
    declared: Frac,
    rows: usize,
    cols: usize,
    target_bits: u32,
) -> (Vec<B>, Frac) {
    if target_bits == 0 {
        // The identity contract, preserved verbatim: `scale::rmsnorm_row_scales`
        // short-circuits here and so must every rule, or a fixture that asks for
        // the identity gets a searched scale instead and the two derivations
        // disagree about what `target_bits == 0` means.
        return (vec![B::from(1u64); rows], Frac::ZERO);
    }
    let n_model_vars = cols.trailing_zeros() as usize;
    debug_assert_eq!(1usize << n_model_vars, cols, "d_model must be a power of two");
    // THE DECLARED frac, not `activation_frac`'s. The certificate's verifier
    // holds only the site's PUBLIC exponent (`AttnPublic::x_frac`, the MLP's
    // `x2_frac`, the head's), and it reads the mean square at
    // `ms_frac = 2·in_frac + n_col` — so a derivation at a DIFFERENT `in_frac`
    // certifies `r` against a mean square `2^(2Δ)` out and the verifier refuses
    // an HONEST scale. Same value on both sides or neither.
    debug_assert!(
        crate::resident::model::train_sound::activation_frac(x) <= declared.get(),
        "the site's buffer is not an exact dyadic at the frac the chain declares"
    );
    let (rms, rf) = crate::resident::model::train_sound::rms_site_at(
        x,
        n_model_vars,
        rows,
        zkml_reduction::rsqrt::MIN_RSQRT_ACCURACY_BITS,
        target_bits,
        0,
        Some(declared.get()),
    );
    (rf, Frac(rms.r_frac))
}

/// [`derive_inference_row_scales`] against [`certified_row_scale_rule`] — the
/// derivation that survives the row-scale certificate. See that function for
/// why it is not yet the default.
pub fn derive_inference_row_scales_certified(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    target_bits: u32,
) -> DerivedRowScales {
    derive_inference_row_scales_with(
        x0, x0_frac, layers, rope_cfg, dims, target_bits, &certified_row_scale_rule,
    )
}

/// [`derive_inference_row_scales`] against an explicit row-scale RULE.
///
/// The sweep and the rule are separate concerns and this repo has been bitten by
/// conflating them, so the wall-#4 mutation gate is EXECUTABLE rather than
/// described: `resident::model::sound::tests::depth_run` drives this with the
/// PRE-FIX pinned-exponent rule and watches the same L=3 stack die at the same
/// site (`a_pinned_row_scale_exponent_still_dies_at_depth`).
#[allow(clippy::too_many_arguments)]
pub fn derive_inference_row_scales_with(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    target_bits: u32,
    rule: &dyn Fn(&[B], Frac, usize, usize, u32) -> (Vec<B>, Frac),
) -> DerivedRowScales {
    let (s, dm) = (dims.s(), dims.dm());
    assert_eq!(layers.len(), dims.n_layers, "one LayerWeights per layer");
    let ones = vec![B::from(1u64); s];
    if target_bits == 0 {
        return DerivedRowScales {
            attn_r: vec![ones.clone(); dims.n_layers],
            mlp_rf: vec![ones.clone(); dims.n_layers],
            final_rf: ones,
            fracs: vec![0; 2 * dims.n_layers + 1],
        };
    }
    let mut p = GpuPipeline::new();
    let (mut cur, mut frac) = (x0.to_vec(), x0_frac);
    let (mut attn_r, mut mlp_rf, mut fracs) = (Vec::new(), Vec::new(), Vec::new());

    for (l_idx, l) in layers.iter().enumerate() {
        // THE WEIGHT REGISTRY's model-layer base. Both the probe below and the
        // definitive run re-enter the forward with ONE layer, so without this
        // every layer's weights would be keyed as layer 0's — and the registry
        // would serve them as such. This is the site that makes the base
        // necessary rather than decorative.
        p.set_weight_site_layer(l_idx);
        // (1) the attention site normalizes the layer INPUT — known exactly, now.
        let (a_r, a_k) =
            crate::profile::timed("rscale.rule", || rule(&cur, Frac(frac), s, dm, target_bits));
        // (2) PROBE for `xc = bf16(x2)`, which the MLP site normalizes. `x2` is
        //     the ATTENTION half's output, so the probe runs the attention half
        //     ALONE — no `mlp_rf` is needed to learn it, and therefore none is
        //     guessed. (An earlier version ran the whole layer with a seeded
        //     `mlp_rf`; the seed is by definition the one number this step does
        //     not know yet, and at real width it blew the budget at layer 7 with
        //     a seed of `attn_r` and at layer 2 with a seed of `1` — inside a
        //     PROBE, i.e. in a forward nobody was going to prove.)
        //
        //     `xc` IS `x2`: the MLP half's first op is `cast_resident::<Bf16>` on
        //     an already-bf16 buffer, so the cast is the identity and
        //     `xc_frac == x2_frac`. The MLP half's own `xc_frac` is asserted equal
        //     to this in the definitive run below.
        let (xc, x2_frac) = crate::profile::timed("rscale.probe_attn", || {
            let x_dev = p.upload_base(&cur);
            let mut d2h = 0usize;
            let (x2c, f) = attn_block_forward_resident(
                &mut p, &x_dev, frac, &a_r, &l.heads, &l.kv, l.scales, rope_cfg,
                dims.attn_dims(), &mut d2h, None, None, true,
            );
            (p.materialize(&x2c), f)
        });
        let (m_rf, m_k) =
            crate::profile::timed("rscale.rule", || rule(&xc, Frac(x2_frac), s, dm, target_bits));
        if crate::runtime::flag("ZKML_FRAC_TRACE") {
            let span = |v: &[B], f: u32| {
                let r = crate::scale::row_rms(v, Frac(f), s, dm);
                let (lo, hi) = r.iter().fold((f64::INFINITY, 0f64), |(a, b), &x| {
                    (if x > 0.0 { a.min(x) } else { a }, b.max(x))
                });
                (lo, hi)
            };
            let (xlo, xhi) = span(&cur, frac);
            let (clo, chi) = span(&xc, x2_frac);
            eprintln!(
                "[RSCALE] layer {}: x frac {frac} rms {xlo:.2e}..{xhi:.2e} -> attn_r frac {} | \
                 xc frac {x2_frac} rms {clo:.2e}..{chi:.2e} -> mlp_rf frac {}",
                attn_r.len(),
                a_k.get(),
                m_k.get(),
            );
        }
        // (3) the definitive run, with both of this layer's true scales.
        let (cap, out, out_frac) = crate::profile::timed("rscale.definitive", || {
            run_one_layer_forward(&mut p, &cur, frac, l, &a_r, &m_rf, rope_cfg, dims)
        });
        debug_assert_eq!(
            p.materialize(&cap.mlp.xc),
            xc,
            "the probe must not move x2 — `xc` is independent of `mlp_rf`"
        );
        debug_assert_eq!(
            cap.mlp.xc_frac, x2_frac,
            "`xc` is a bf16 cast of an already-bf16 `x2`, so the probe's frac IS the \
             MLP site's frac"
        );
        cur = p.materialize(&out);
        frac = out_frac;
        attn_r.push(a_r);
        mlp_rf.push(m_rf);
        fracs.push(a_k.get());
        fracs.push(m_k.get());
    }
    p.set_weight_site_layer(0);
    let (final_rf, f_k) =
        crate::profile::timed("rscale.rule", || rule(&cur, Frac(frac), s, dm, target_bits));
    fracs.push(f_k.get());
    DerivedRowScales { attn_r, mlp_rf, final_rf, fracs }
}

/// One layer of the SHIPPED forward, run in isolation with a given pair of row
/// scales — the unit [`derive_inference_row_scales`] walks. Shares
/// `run_forward_layers` verbatim, so the derivation cannot observe a different
/// forward from the one that gets proven.
fn run_one_layer_forward(
    p: &mut GpuPipeline,
    x: &[B],
    frac: u32,
    l: &LayerWeights<'_>,
    attn_r: &[B],
    mlp_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
) -> (LayerCapture, DeviceResident<B>, u32) {
    // The row-scale derivation is an INFERENCE-path probe, so it runs the
    // inference forward — input edge ON. Wall #4's lesson again: the derivation
    // must observe the model that gets proven.
    let input_edge = true;
    let lw = LayerWeights {
        heads: l.heads.iter().map(|h| HeadW { wq: h.wq, wo: h.wo }).collect(),
        kv: l.kv.iter().map(|k| KvW { wk: k.wk, wv: k.wv }).collect(),
        wgate: l.wgate,
        wup: l.wup,
        wdown: l.wdown,
        silu_table: l.silu_table,
        attn_r,
        mlp_rf,
        // The DERIVATION must run the SAME MODEL as the proof — wall #4's whole
        // lesson. Dropping the per-tensor weight scales here would derive every
        // row scale from a `2^8`–`2^12`-inflated forward (wall #5a).
        scales: l.scales,
    };
    let one = InferenceDims { n_layers: 1, ..dims };
    let mut caps = Vec::with_capacity(1);
    let mut d2h = 0usize;
    let (out, out_frac) = run_forward_layers(
        p,
        x,
        frac,
        std::slice::from_ref(&lw),
        rope_cfg,
        one,
        &mut d2h,
        input_edge,
        Some(&mut caps),
        None,
        None,
    );
    (caps.pop().expect("one layer capture"), out, out_frac)
}

/// logits claim.
///
/// `x0` is the embedded input (`s × dm`, exact dyadic at `x0_frac`); `layers` are
/// the L transformer layers' fp8 weights; `w_unemb` is the fp8 unembedding
/// (`dm × vocab`); `final_rf` is the head RMSNorm rsqrt scalar (len `s`, host
/// math). `eq_f`/`eq_g` (len `s`) restrict the logits' rows into the two sum-check
/// operands; the proven sum-check has `n_vocab_vars` rounds. Only the weights /
/// input upload once and only the FS scalars + softmax reveals cross the bus — no
/// activation re-crosses between layers (the residency invariant, ledger-checked).
#[allow(clippy::too_many_arguments)]
pub fn resident_faithful_inference_forward(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    w_unemb: &[Fp8],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    eq_f: &[E],
    eq_g: &[E],
    label: &'static [u8],
) -> InferenceForwardOutcome {
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    assert_eq!(layers.len(), dims.n_layers, "one LayerWeights per layer");
    assert_eq!(x0.len(), s * dm, "x0 shape");
    assert_eq!(w_unemb.len(), dm * vocab, "W_unemb shape");
    assert_eq!(final_rf.len(), s, "one final rsqrt scalar per row");
    assert_eq!(eq_f.len(), s, "eq_f length = rows");
    assert_eq!(eq_g.len(), s, "eq_g length = rows");
    let adims = dims.attn_dims();
    let _ = dh;

    let mut p = GpuPipeline::new();
    // No-mirror TIMING (box-only, ZKML_TIMING_ONLY): skip the CPU oracle in every
    // resident op so the wall-clock is the true device-only forward inference
    // prove. Forward-only path is always resident. Sound now that all ops honor it.
    if crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }
    let mut reveal_d2h_bytes = 0usize;

    // embedding upload (one-time H→D) + the stacked layers; the activation stays
    // resident from here (see `run_forward_layers`).
    let (cur, _frac) =
        run_forward_layers(&mut p, x0, x0_frac, layers, rope_cfg, dims, &mut reveal_d2h_bytes, true, None, None, None);

    // head: final RMSNorm → logits (unembed GEMM).
    let normed = crate::profile::timed("inference.head.rmsnorm", || {
        p.rmsnorm_resident(&cur, final_rf, s, dm)
    });
    let wunemb_dev =
        crate::profile::timed("inference.head.unemb_upload", || p.upload_base(&fp8_field(w_unemb)));

    // The logits claim's two operands `f = Σ_r eq_f[r]·logits[r][·]` and `g` (both
    // length `vocab`) can be built two bit-identical ways:
    //
    //   * DEFAULT (byte-identical): materialize the full `s × vocab` logits via the
    //     unembed GEMM, then restrict the ROWS by eq_f / eq_g. Cost `s·dm·vocab`
    //     (GEMM) + `2·s·vocab` (restrict). Produces the full logits output.
    //
    //   * FOLD (ZKML_INFERENCE_FOLD_HEAD=1): push the row-restrict THROUGH the
    //     matmul — restrict the (small) `normed` rows FIRST into `nf = Σ_r eq[r]·
    //     normed[r][·]` (length `dm`), then GEMV `f = nf · W_unemb` (length `vocab`).
    //     Since field arithmetic is associative/distributive this is BIT-IDENTICAL
    //         f[v] = Σ_r eq[r]·Σ_k normed[r][k]·W[k][v] = Σ_k (Σ_r eq[r]·normed[r][k])·W[k][v]
    //     so the sum-check consumes the SAME f, g → the SAME claimed_sum / proof /
    //     verifier acceptance (WHAT is proven is unchanged; only HOW f,g are built).
    //     Cost `2·s·dm` (tiny) + `2·dm·vocab` (two GEMVs) — the `s×dm×vocab` GEMM
    //     and the standalone `2^vocab_vars` row-restrict are BOTH gone. This is the
    //     matmul-virtual reduction the training head uses. Trade-off: the full
    //     per-row logits are NOT materialized (only the two folded operands), so the
    //     outcome's `logits` is empty in this mode — use it when the argmax/output
    //     is produced elsewhere and only the logits CLAIM must be proven. The fold
    //     multiplies base×ext, so it only pays off once s ≳ 8 (ext-mul overhead).
    //     Requires the host mirror of `nf` (its length-`dm` ext values feed the
    //     second restrict's `eq`), so it runs in the ORACLE path (the provisional
    //     ms/tok), NOT under no-mirror ZKML_TIMING_ONLY — there it falls back to the
    //     default full-logits path (a resident restrict-by-resident-ext op would be
    //     needed, which lives in the off-limits pipeline).
    let fold_head = fold_head_enabled() && !p.is_timing_only();

    let (logits, f, g) = if fold_head {
        let (f, g) = crate::profile::timed("inference.head.logits_fold", || {
            // restrict normed ROWS → nf_f, nf_g (length dm, ext).
            let nf_f = p.restrict(&normed, eq_f, s, dm, true);
            let nf_g = p.restrict(&normed, eq_g, s, dm, true);
            // GEMV through W_unemb: f = nf_f · W_unemb, g = nf_g · W_unemb (length vocab).
            // SEAM 19: a no-oracle placeholder is ABSENT, not empty
            // (GpuPipeline::host_or_absent). The head fold's restrict outputs are
            // small, so on a device build this is a bounded D→H, not a stub.
            let nf_f_h = p.host_or_absent_ext(&nf_f).unwrap_or_default();
            let nf_g_h = p.host_or_absent_ext(&nf_g).unwrap_or_default();
            let f = p.restrict(&wunemb_dev, &nf_f_h, dm, vocab, true);
            let g = p.restrict(&wunemb_dev, &nf_g_h, dm, vocab, true);
            (f, g)
        });
        (Vec::new(), f, g)
    } else {
        let logits = crate::profile::timed("inference.head.unemb_gemm", || {
            p.witness_gemm(&normed, &wunemb_dev, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars)
        });
        // prove the logits claim: restrict rows → resident product sum-check.
        let (f, g) = crate::profile::timed("inference.head.restrict", || {
            (
                p.restrict(&logits, eq_f, s, vocab, true),
                p.restrict(&logits, eq_g, s, vocab, true),
            )
        });
        // KEYED `hst.logits_copy` — an s×vocab host copy of the full logits, the
        // single largest host allocation on the inference path (4.2 M elements at
        // real 1B dims). Not the prover's cost: the OUTCOME's copy, kept so the
        // bench can report argmax. Named so the breakdown does not charge it to the
        // proof.
        // SEAM 19
        let lv = crate::profile::timed("hst.logits_copy", || {
            p.host_or_absent(&logits).unwrap_or_default()
        });
        (lv, f, g)
    };

    let mut pt = Transcript::new(label);
    let rs = crate::profile::timed("inference.head.sumcheck", || p.sumcheck_resident(&f, &g, &mut pt));
    // KEYED `hst.head_verify` — VERIFIER work, inside the same wall the bench times.
    // Keeping it named stops it from inflating the unkeyed residue and from being
    // silently billed to the prover.
    let verified = crate::profile::timed("hst.head_verify", || {
        let mut vt = Transcript::new(label);
        match verify_ext(rs.claimed_sum, dims.n_vocab_vars, &rs.proof, &mut vt) {
            Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
            None => false,
        }
    });

    InferenceForwardOutcome {
        logits,
        rs,
        verified,
        ledger: p.ledger(),
        reveal_d2h_bytes,
    }
}

// ===========================================================================
// The SOUND resident inference prove (convergence increment 1, wired).
// ===========================================================================

/// Outcome of a SOUND resident inference prove: the same resident forward as
/// [`resident_faithful_inference_forward`], but the head is the real chained
/// Fiat–Shamir reduction of [`crate::resident::head::sound`] instead of the
/// harness's isolated logits sum-check.
pub struct SoundInferenceOutcome {
    /// Final logits (`s × vocab`) — the PUBLIC output the head claim is about.
    /// Empty under `ZKML_TIMING_ONLY` (no host mirror in that path).
    pub logits: Vec<B>,
    /// The last layer's activation (`s × dm`) — the buffer the head claim now
    /// constrains, exposed so a gate can check the chained claim is the true MLE.
    /// Empty under `ZKML_TIMING_ONLY`.
    pub x_final: Vec<B>,
    /// The head reduction: FS logits point, discharged logits value, the chained
    /// `x_final` claim, and the proof.
    pub head: crate::resident::head::sound::SoundHeadOutcome,
    /// Independent verification of the head reduction (opens `W_unemb`).
    pub verified: bool,
    /// The x0 / unembed commitments the transcript was seeded from.
    pub x0_c: LigeroCommitment,
    pub w_unemb_c: LigeroCommitment,
    /// Per-layer captured resident intermediates — the input to the LAYER
    /// reductions (`crate::resident::layer_sound`). Empty under `ZKML_TIMING_ONLY`.
    pub layers: Vec<LayerCapture>,
    pub ledger: TransferLedger,
    pub reveal_d2h_bytes: usize,
    /// `x_final`'s public exponent — the head's `in_frac` for the row-scale
    /// certificate (`BREAK3_RIDERS.md` §2.3). Exposed so a gate can hand the
    /// verifier the SAME value the prover used, exactly as the model-level
    /// verifier derives it from the last layer's declared `x3`.
    pub x_final_frac: u32,
}

/// Run the whole-model faithful forward INFERENCE resident and prove its head
/// SOUNDLY: seed one transcript from the committed embedding + committed unembed,
/// squeeze the logits restriction point from it, and reduce the logits claim
/// through the unembed GEMM (weight claim opened against its Ligero commitment)
/// and the final RMSNorm down to a claim on `x_final`.
///
/// This is increment 1 of the convergence plan wired to the real resident chain.
/// The returned `head.x_final_claim` is the input to increment 2, which will push
/// it down through the L layers to the committed `x0`; until that lands, the
/// LAYERS themselves are still unproven — this function proves the head, and says
/// so, rather than proving an isolated claim about a buffer.
#[allow(clippy::too_many_arguments)]
pub fn resident_faithful_inference_sound(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    w_unemb: &[Fp8],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    pcs: &LigeroPcs,
    label: &'static [u8],
) -> SoundInferenceOutcome {
    use crate::resident::head::sound::{prove_resident_head_sound, verify_resident_head_sound, HeadDims};

    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    assert_eq!(layers.len(), dims.n_layers, "one LayerWeights per layer");
    assert_eq!(x0.len(), s * dm, "x0 shape");
    assert_eq!(w_unemb.len(), dm * vocab, "W_unemb shape");
    assert_eq!(final_rf.len(), s, "one final rsqrt scalar per row");
    let hdims = HeadDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_vocab_vars: dims.n_vocab_vars,
    };

    // COMMIT the statement (amortized, one-time per model/prompt): the embedding
    // x0 and the unembedding weight. These roots seed the Fiat–Shamir transcript,
    // and the unembed opening discharges the head's weight claim.
    let w_unemb_f = fp8_field(w_unemb);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(pcs, x0, dims.n_s_vars + dims.n_model_vars);
    let _ = x0_prover; // opened by increment 2, once the layer chain reaches x0.
    let (w_prover, w_unemb_c) =
        MultilinearPcs::<B>::commit(pcs, &w_unemb_f, dims.n_model_vars + dims.n_vocab_vars);

    let mut p = GpuPipeline::new();
    if crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }
    let timing = p.is_timing_only();
    let mut reveal_d2h_bytes = 0usize;

    // The identical resident forward the harness runs, with the per-layer
    // intermediates CAPTURED so the layer reductions can consume them (capture
    // is off in the harness path, which is therefore cost-identical).
    let mut layer_caps: Vec<LayerCapture> = Vec::with_capacity(dims.n_layers);
    let (cur, x_final_frac) = run_forward_layers(
        &mut p, x0, x0_frac, layers, rope_cfg, dims, &mut reveal_d2h_bytes, true,
        if timing { None } else { Some(&mut layer_caps) },
        None,
        None,
    );

    // head ops: final RMSNorm, then the unembed GEMM (the logits the claim is about).
    let normed = crate::profile::timed("inference.head.rmsnorm", || {
        p.rmsnorm_resident(&cur, final_rf, s, dm)
    });
    let wunemb_dev = crate::profile::timed("inference.head.unemb_upload", || p.upload_base(&w_unemb_f));
    let logits_dev = crate::profile::timed("inference.head.unemb_gemm", || {
        p.witness_gemm(&normed, &wunemb_dev, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars)
    });

    // THE HEAD'S TOKEN BINDING, on a path that has no prompt.
    //
    // `run_sound_inference` is the HARNESS: it proves the head over a caller's
    // `x0` and never runs the layer chain or the embedding gather, so there is no
    // token sequence anywhere in scope and nothing here spends `ids` — the head
    // only absorbs them. An all-zero prompt is therefore a fixture, not a claim,
    // and it is spelled out rather than hidden so that nobody reads a `verified`
    // from this function as a statement about an input.
    //
    // The claimed position is the LAST one, which is the prefill-argmax
    // convention the whole repo uses (`m.real_len - 1`).
    let head_ids = vec![0usize; s];
    let head_out_pos = s - 1;
    let head_logit_row: Vec<B> = {
        let v = 1usize << dims.n_vocab_vars;
        let all = logits_dev.host_view();
        all[head_out_pos * v..(head_out_pos + 1) * v].to_vec()
    };

    // The unembedding's leaf exponent, read off the very weights this harness
    // committed — the auditor's copy of this number is what the SHIPPED path
    // pins as `SoundInferenceStatement::w_unemb_frac`.
    let head_w_unemb_frac =
        crate::scale::leaf_frac(&w_unemb_f).map_or(0, |f| f.get());
    let head_out_claim = crate::resident::head::sound::OutputClaim::single(
        head_out_pos,
        crate::resident::head::sound::row_argmax(
            &head_logit_row, final_rf[head_out_pos], x_final_frac, head_w_unemb_frac,
        )
        .unwrap_or(0),
    );

    // The SOUND head reduction over the resident buffers.
    let mut pt = Transcript::new(label);
    let head = crate::profile::timed("inference.head.sound", || {
        prove_resident_head_sound(
            &mut p, pcs, &cur, &normed, final_rf, &wunemb_dev, &w_prover, &w_unemb_c, hdims,
            &[&x0_c, &w_unemb_c], None, x_final_frac, head_w_unemb_frac, &head_ids,
            &head_out_claim,
            logits_dev.host_view(), &mut pt,
        )
    });

    let mut vt = Transcript::new(label);
    let verified = verify_resident_head_sound(
        pcs, hdims, &[&x0_c, &w_unemb_c], &w_unemb_c, final_rf, None, x_final_frac,
        head_w_unemb_frac,
        &head_ids, &head.out, head.logits_value, &head.proof, &mut vt,
    )
    .is_some_and(|(point, claim)| {
        point == head.logits_point
            && claim.point == head.x_final_claim.point
            && claim.value == head.x_final_claim.value
    });

    SoundInferenceOutcome {
        x_final_frac,
        logits: if timing { Vec::new() } else { logits_dev.host_view().to_vec() },
        x_final: if timing { Vec::new() } else { cur.host_view().to_vec() },
        // (both already guarded on `timing`; SEAM 19 leaves them as-is)
        head,
        verified,
        x0_c,
        w_unemb_c,
        layers: layer_caps,
        ledger: p.ledger(),
        reveal_d2h_bytes,
    }
}

/// GATE FIXTURE (test-only): a small sound-inference run plus the per-layer MLP
/// weight field values and rsqrt scalars the LAYER reductions need to commit.
/// Lives here (not in `mod tests`) so the layer/attention gates in sibling
/// modules can drive the REAL forward rather than a re-implementation.
#[cfg(test)]
pub struct SoundInferenceFixture {
    pub outcome: SoundInferenceOutcome,
    pub wgate: Vec<Vec<B>>,
    pub wup: Vec<Vec<B>>,
    pub wdown: Vec<Vec<B>>,
    pub mlp_rf: Vec<B>,
    pub attn_r: Vec<B>,
    pub wq: Vec<Vec<Vec<B>>>,
    pub wo: Vec<Vec<Vec<B>>>,
    pub wk: Vec<Vec<Vec<B>>>,
    pub wv: Vec<Vec<Vec<B>>>,
}

#[cfg(test)]
pub fn sound_inference_fixture(dims: InferenceDims, pcs: &LigeroPcs) -> SoundInferenceFixture {
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let mk_tbl = |n: usize, seed: usize| -> Vec<B> {
        (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
    };
    struct LW {
        wqs: Vec<Vec<Fp8>>,
        wos: Vec<Vec<Fp8>>,
        wks: Vec<Vec<Fp8>>,
        wvs: Vec<Vec<Fp8>>,
        wgate: Vec<Fp8>,
        wup: Vec<Fp8>,
        wdown: Vec<Fp8>,
        silu: Vec<B>,
        r: Vec<B>,
    }
    let r = vec![B::from(1u64); s];
    let lws: Vec<LW> = (0..dims.n_layers)
        .map(|li| LW {
            wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, li + h + 1)).collect(),
            wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, li + h + 2)).collect(),
            wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 3)).collect(),
            wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 4)).collect(),
            wgate: mk(dm * df, li + 5),
            wup: mk(dm * df, li + 6),
            wdown: mk(df * dm, li + 7),
            silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, li + 8),
            r: r.clone(),
        })
        .collect();
    let layers: Vec<LayerWeights> = lws
        .iter()
        .map(|lw| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lw.wqs[h], wo: &lw.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lw.wks[g], wv: &lw.wvs[g] }).collect(),
            wgate: &lw.wgate,
            wup: &lw.wup,
            wdown: &lw.wdown,
            silu_table: &lw.silu,
            attn_r: &lw.r,
            mlp_rf: &lw.r,
            scales: crate::scale::WeightScales::NONE,
        })
        .collect();
    let w_unemb = mk(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let outcome = resident_faithful_inference_sound(
        &x0, 4, &layers, &w_unemb, &r, &rope_cfg, dims, pcs, b"sound-inference-fixture",
    );
    SoundInferenceFixture {
        outcome,
        wgate: lws.iter().map(|lw| fp8_field(&lw.wgate)).collect(),
        wup: lws.iter().map(|lw| fp8_field(&lw.wup)).collect(),
        wdown: lws.iter().map(|lw| fp8_field(&lw.wdown)).collect(),
        mlp_rf: r.clone(),
        attn_r: r,
        wq: lws.iter().map(|lw| lw.wqs.iter().map(|w| fp8_field(w)).collect()).collect(),
        wo: lws.iter().map(|lw| lw.wos.iter().map(|w| fp8_field(w)).collect()).collect(),
        wk: lws.iter().map(|lw| lw.wks.iter().map(|w| fp8_field(w)).collect()).collect(),
        wv: lws.iter().map(|lw| lw.wvs.iter().map(|w| fp8_field(w)).collect()).collect(),
    }
}

// ===========================================================================
// Independent reference: the SAME forward chain via the already-validated public
// block references (naive field GEMMs + identical wide_exp / RoPE / SiLU / cast /
// rmsnorm specs), so the correctness gate is NOT circular. Returns
// `(logits, logits_claim)`.
// ===========================================================================

fn naive_gemm(a: &[B], b: &[B], ni: usize, nk: usize, nj: usize) -> Vec<B> {
    let mut c = vec![B::zero(); ni * nj];
    for i in 0..ni {
        for j in 0..nj {
            let mut acc = B::zero();
            for k in 0..nk {
                acc += a[i * nk + k] * b[k * nj + j];
            }
            c[i * nj + j] = acc;
        }
    }
    c
}

/// Independent whole-model faithful forward reference. `dummy_eq` (len `s`) feeds
/// the block reference's (ignored) claim.
#[allow(clippy::too_many_arguments)]
pub fn faithful_inference_reference(
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    w_unemb: &[Fp8],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    eq_f: &[E],
    eq_g: &[E],
) -> (Vec<B>, E) {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    let adims = dims.attn_dims();
    let dummy_eq: Vec<E> = vec![E::from(1u64); s];

    // DYADIC REWORK — MECHANISM INDEPENDENCE IS THE POINT OF THIS REFERENCE.
    // The resident forward gets its exponents from the FORMAT (`quantized_frac`)
    // and from the analytic combinators tightened by `scale::tighten`; this
    // reference gets them from a SCAN (`scale::observed_frac`) of the field values
    // it computed itself. Two different mechanisms, and the gates assert the
    // OUTPUTS agree — a reference that reused `tighten` would prove nothing.
    //
    // The two mechanisms need not return the SAME frac (the format exponent can be
    // coarser than the true minimum by the value's trailing mantissa zeros), and
    // they do not have to: `Dyadic::quantize_dyadic` is invariant under an exact
    // rescaling of `(magnitude, frac)` — `quantize_fields` depends on
    // `top = leading_pos(mag) + exp2` and on `mag` only through its normalised
    // mantissa — so every VALID declared frac produces the identical quantized
    // output. Gated by `cast_output_is_invariant_under_the_declared_frac`.
    let ref_frac = |v: &[B], what: &str| -> u32 {
        crate::scale::observed_frac(v, crate::scale::MANTISSA_BITS)
            .unwrap_or_else(|| panic!("reference: {what} is not a bounded dyadic buffer"))
            .get()
    };
    let mut cur = x0.to_vec();
    let mut frac = x0_frac;
    for l in layers {
        // WALL #5a, stated rather than silently mismatched: this INDEPENDENT
        // reference embeds the raw fp8 codes, so it is an oracle for a model
        // whose weights carry no per-tensor export scale. Its job is
        // mechanism-independence at FIXTURE dims (scan-derived fracs, naive
        // GEMMs) and the fixtures quantize `w_real` directly. A real checkpoint
        // (`s ∈ [8,12]`) would make it silently attest a different forward, so it
        // refuses instead.
        assert_eq!(
            l.scales,
            crate::scale::WeightScales::NONE,
            "the independent inference REFERENCE does not implement the per-tensor \
             weight scales (wall #5a); it is a fixture oracle. Thread them through \
             `attn_block_forward_reference` / `mlp_forward_reference` before pointing \
             it at a real checkpoint."
        );
        // attention block reference → x2 (bit-identical to the resident block's x2).
        // THE REQUANT DOMAIN, read from the same one reader the forward reads
        // (`head_domain_force` included, so a test that pins an arm pins BOTH
        // sides of the comparison). The reference re-derives that arm itself —
        // see `attn_block_forward_reference`'s doc.
        let (_attn, x2, _claim) = attn_block_forward_reference(
            &cur, frac, l.attn_r, &l.heads, &l.kv, rope_cfg, adims, requant_head_domain(),
            &dummy_eq, &dummy_eq,
        );
        let x2_frac = ref_frac(&x2, "x2");
        // MLP block reference → out.
        let wgate_f = fp8_field(l.wgate);
        let wup_f = fp8_field(l.wup);
        let wdown_f = fp8_field(l.wdown);
        // `mlp_forward_reference` is the reference for the UNCHANGED harness block
        // (`resident::mlp::block`), which has no operand edge, so it stops at the
        // wide `h`. The faithful path's down-GEMM takes `h_op = fp8(h)`
        // (CODESIGN §2.1), so the reference redoes that last step here — with its
        // OWN scan-derived frac and its OWN naive GEMM, keeping the mechanism
        // independence this whole reference exists for. The two fracs need not
        // agree with the resident chain's analytic-and-tightened one; the fp8
        // images do, by `cast_output_is_invariant_under_the_declared_frac`.
        //
        // WALL #5b: the MLP half now has a SECOND operand edge, on its INPUT, so
        // `mlp_forward_reference` (the harness block's oracle, which multiplies
        // the wide `normed`) is no longer the same forward and the reference does
        // the whole half itself. Same independence discipline as the `h` edge
        // below: SCAN-derived fracs (`ref_frac`), NAIVE GEMMs, and its own
        // `operand_frac` — nothing borrowed from the resident chain's analytics.
        let dff = 1usize << dims.n_ff_vars;
        let xcq = crate::cast::cast_values::<B, Bf16>(&x2, x2_frac);
        let xc: Vec<B> = xcq.iter().map(|v| v.to_field::<B>()).collect();
        let normed = crate::resident::mlp::ops::rmsnorm_ref(&xc, l.mlp_rf, s, dm);
        let n_frac = ref_frac(&normed, "mlp normed");
        let n_op_frac = crate::scale::operand_frac::<Fp8>(crate::scale::max_magnitude_at(
            &normed,
            crate::scale::Frac(n_frac),
        ));
        let n_q = crate::cast::cast_values_scaled_checked::<B, Fp8>(&normed, n_frac, n_op_frac)
            .expect("reference: normed decodes at its scanned frac");
        let normed_op: Vec<B> = n_q.iter().map(|q| q.to_field::<B>()).collect();
        let sigma = n_frac as i64 - n_op_frac as i64;
        let gate = naive_gemm(&normed_op, &wgate_f, s, dm, dff);
        let up = naive_gemm(&normed_op, &wup_f, s, dm, dff);
        // The gate branch's payback, independently: the table is indexed by the
        // DESCALED gate. `σ` is this reference's own (`n_frac − n_op_frac`), and
        // the two mechanisms agree on it for the same reason they agree on `h`'s.
        // The bin is a QUANTIZATION OF THE VALUE (RT45), so the reference needs
        // the gate's denominator — and takes it the independent way, by SCANNING
        // (`ref_frac`) where the resident chain derives it analytically from
        // public leaves. That the two agree is not assumed: the bin is a function
        // of the VALUE `mag·2^-(frac+σ)` alone, so a reference frac that is δ
        // coarser carries a mantissa 2^δ smaller and reaches the same fp8 code
        // (`silu_index_is_invariant_under_the_declared_frac`). Same independence
        // discipline as the `h` edge below.
        let gate_frac = ref_frac(&gate, "mlp gate");
        let perm: Vec<usize> = gate
            .iter()
            .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, sigma))
            .collect();
        let silu: Vec<B> = perm.iter().map(|&i| l.silu_table[i]).collect();
        let h: Vec<B> = silu.iter().zip(&up).map(|(&a, &b)| a * b).collect();
        let h_frac = ref_frac(&h, "mlp h (silu⊙up)");
        // The PER-TENSOR OPERAND SCALE (§2.2), independently: `operand_frac` off
        // this reference's OWN scanned frac. The two mechanisms may disagree on
        // `h_frac` by some δ, but then `max_magnitude_at` moves by `2^δ` and
        // `operand_frac` by δ as well — so the SHIFT `h_frac − h_op_frac`, which
        // is the only thing that changes a value, is mechanism-independent, and
        // the fp8 images agree bit-for-bit.
        // WALL #6: and PER-BLOCK, which is the same argument one level down — see
        // `resident::mlp::sound::reference_operand_edge_field`.
        let h_op_frac = crate::scale::operand_frac::<Fp8>(crate::scale::max_magnitude_at(
            &h,
            crate::scale::Frac(h_frac),
        ));
        let h_op: Vec<B> = crate::resident::mlp::sound::reference_operand_edge_field(&h, h_frac);
        let out = naive_gemm(&h_op, &wdown_f, s, 1usize << dims.n_ff_vars, dm);
        // The §2.2 escape hatch, INDEPENDENTLY: `out_c = bf16(out)` before the
        // residual. The frac declared here comes from the reference's own scan of
        // `out`, not from the resident chain's analytic bound — the two mechanisms
        // may return different fracs, and `cast_output_is_invariant_under_the_
        // declared_frac` is why the bf16 images still agree bit-for-bit.
        // …and THE DESCALE at the same cast the resident chain uses: `out` denotes
        // `out_real · 2^s`, so the bf16 targets are stated `s` fracs finer. The
        // shift is this reference's own (`h_frac − h_op_frac` above), which is why
        // the images match even though neither frac has to.
        let out_frac = ref_frac(&out, "mlp out");
        let (out_wide_f, out_target) = crate::resident::mlp::sound::out_cast_fracs(
            out_frac,
            // BOTH edges (wall #5b): `h`'s own scale and the input edge's `σ`,
            // which `up` carried through the hadamard.
            (h_frac as i64 - h_op_frac as i64) + sigma,
        );
        let out_c: Vec<B> =
            crate::cast::cast_values_scaled_checked::<B, Bf16>(&out, out_wide_f, out_target)
                .expect("reference: the MLP output decodes at its scanned frac")
                .iter()
                .map(|q| q.to_field::<B>())
                .collect();
        // residual + re-embed.
        let x3_wide: Vec<B> = x2.iter().zip(&out_c).map(|(&a, &b)| a + b).collect();
        let x3_frac = ref_frac(&x3_wide, "x3_wide");
        let x3q = crate::cast::cast_values::<B, Bf16>(&x3_wide, x3_frac);
        cur = x3q.iter().map(|q| q.to_field::<B>()).collect();
        frac = ref_frac(&cur, "x3 (bf16)");
    }
    // head.
    let normed = crate::resident::mlp::ops::rmsnorm_ref(&cur, final_rf, s, dm);
    let logits = naive_gemm(&normed, &fp8_field(w_unemb), s, dm, vocab);
    let f = restrict_base_by_ext(&logits, eq_f, s, vocab, true);
    let g = restrict_base_by_ext(&logits, eq_g, s, vocab, true);
    let claim = f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y);
    (logits, claim)
}

// ===========================================================================
// Production-dim TIMING HOOK — a real-dim whole-model faithful inference forward
// the bench calls to MEASURE the resident inference overhead. Builds deterministic
// tiny fp8 weights + an integer input so the chain runs end-to-end device-to-
// device (correctness is NOT the point here — the small-dim gates own that; this
// exists purely so the bench can MEASURE the resident cost at real shapes).
// ===========================================================================

/// Build a whole-model faithful inference forward at the given `dims` and run it
/// resident. The bench passes REAL Llama-3.2-1B dims (d_model 2048 = 2^11, d_ff
/// 8192 = 2^13, d_head 64 = 2^6, 32 q-heads / 8 kv-groups, vocab 128256 padded to
/// 2^17); a laptop sanity run / the lib test passes small dims. Builds
/// deterministic tiny fp8 weights + an integer input so the chain runs end-to-end
/// device-to-device (correctness is NOT the point at real dims — the small-dim
/// gates own that). Returns the forward outcome (its `ledger` is authoritative;
/// its wall-clock is provisional — see module doc).
pub fn resident_faithful_inference_prod(dims: InferenceDims) -> InferenceForwardOutcome {
    let n_layers = dims.n_layers;
    let n_s_vars = dims.n_s_vars;
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let x0_frac = 4u32;

    // Deterministic tiny integer input (exact fp8) + identity rmsnorm scalars.
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let r = vec![B::from(1u64); s];

    // Deterministic tiny fp8 weights (small integers → exact fp8, bounded frac).
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    // A tiny dyadic SiLU table (small halves → exact bf16, bounded frac).
    let mk_tbl = |n: usize, seed: usize| -> Vec<B> {
        (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
    };

    // Per-layer weight storage (owned; borrowed into LayerWeights below).
    struct LW {
        wqs: Vec<Vec<Fp8>>,
        wos: Vec<Vec<Fp8>>,
        wks: Vec<Vec<Fp8>>,
        wvs: Vec<Vec<Fp8>>,
        wgate: Vec<Fp8>,
        wup: Vec<Fp8>,
        wdown: Vec<Fp8>,
        silu: Vec<B>,
        r: Vec<B>,
    }
    // KEYED `hst.harness_weights` — SYNTHETIC WEIGHT GENERATION, not prover cost.
    // It is inside the wall the bench times, so it must be named: unnamed it lands
    // in the unkeyed residue and reads as prover overhead. Subtract it before
    // quoting any ms/tok from this harness.
    let lws: Vec<LW> = crate::profile::timed("hst.harness_weights", || {
        (0..n_layers)
            .map(|li| LW {
                wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, li + h + 1)).collect(),
                wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, li + h + 2)).collect(),
                wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 3)).collect(),
                wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, li + g + 4)).collect(),
                wgate: mk(dm * df, li + 5),
                wup: mk(dm * df, li + 6),
                wdown: mk(df * dm, li + 7),
                silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, li + 8),
                r: r.clone(),
            })
            .collect()
    });
    let layers: Vec<LayerWeights> = lws
        .iter()
        .map(|lw| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lw.wqs[h], wo: &lw.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lw.wks[g], wv: &lw.wvs[g] }).collect(),
            wgate: &lw.wgate,
            wup: &lw.wup,
            wdown: &lw.wdown,
            silu_table: &lw.silu,
            attn_r: &lw.r,
            mlp_rf: &lw.r,
            scales: crate::scale::WeightScales::NONE,
        })
        .collect();

    let w_unemb = crate::profile::timed("hst.harness_weights", || mk(dm * vocab, 9));
    let rope_cfg = RopeConfig::llama(n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 7)).collect();

    resident_faithful_inference_forward(
        &x0, x0_frac, &layers, &w_unemb, &r, &rope_cfg, dims, &eq_f, &eq_g, b"resident-faithful-inference-prod",
    )
}

#[cfg(test)]
mod tests;

/// Constant-flow (`DEC-62` 0/0/0/0) GPU forward helpers active under `A8`, resident GPU,
/// and the dedicated `ZKML_FWD_HEDGE_CF` flag (`v4_route::flag_open_only`, default off).
#[cfg(feature = "cuda_kernels")]
fn w5_cf_gpu_on(timing: bool) -> bool {
    if timing || !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A8) {
        return false;
    }
    if !crate::sumcheck_ext::resident_enabled() || crate::gpu1to1::flags::gate_mode() {
        return false;
    }
    if !crate::gpu1to1::fwdmod::hedge_cf::fwd_hedge_cf_on() {
        return false;
    }
    crate::gpu1to1::fwd5::hiding_on() || !crate::gpu1to1::a8::frac_trace_on()
}

/// `a[i] += b[i]` in the field, in parallel (exact, so order is free).
/// A host vector of secret-derived field words: zeroed when it drops, on every
/// path (return, early return, unwinding). `mem::take` hands the words on.
pub(crate) struct SecretVec<T>(pub(crate) Vec<T>);

impl<T> std::ops::Deref for SecretVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> std::ops::DerefMut for SecretVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T> Drop for SecretVec<T> {
    fn drop(&mut self) {
        crate::gpu_pipeline::wipe_slice(self.0.as_mut_slice());
        #[cfg(test)]
        SECRETVEC_READBACK.with(|c| {
            let n = std::mem::size_of_val(self.0.as_slice());
            // SAFETY: the vector holds `n` bytes of live memory.
            *c.borrow_mut() = Some(unsafe { std::slice::from_raw_parts(self.0.as_ptr() as *const u8, n) }.to_vec());
        });
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: the bytes of the last `SecretVec` after the scrub, before the free.
    pub(crate) static SECRETVEC_READBACK: std::cell::RefCell<Option<Vec<u8>>> =
        const { std::cell::RefCell::new(None) };
}

fn add_into(a: &mut [B], b: &[B]) {
    use rayon::prelude::*;
    a.par_iter_mut().zip(b.par_iter()).with_min_len(1 << 14).for_each(|(x, y)| *x += *y);
}

/// R5 guard: skipping host `num_int` D2H is valid only when every skipped head has a device form.
#[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
fn check_skip_num_int_has_device(skip_num_int: bool, any_missing_dev: bool) -> Result<(), &'static str> {
    if skip_num_int && any_missing_dev {
        return Err("mixed resident heads skipped u_int");
    }
    Ok(())
}

#[cfg(test)]
mod secret_vec_tests {
    use super::{SecretVec, SECRETVEC_READBACK};

    fn read() -> Vec<u8> {
        SECRETVEC_READBACK.with(|c| c.borrow_mut().take()).expect("scrub hook ran")
    }

    /// R-SC3 for the host head-sum copies: planted words read back as zero after
    /// the drop, on a normal drop, an early return and unwinding.
    #[test]
    fn secret_vec_reads_back_zero_after_drop() {
        let planted = || SecretVec((1..=4096u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1).collect::<Vec<u64>>());
        SECRETVEC_READBACK.with(|c| *c.borrow_mut() = None);
        let v = planted();
        assert!(v.iter().all(|&w| w != 0));
        drop(v);
        let b = read();
        assert_eq!(b.len(), 4096 * 8);
        assert!(b.iter().all(|&x| x == 0), "normal drop");
        fn early(v: SecretVec<u64>, bail: bool) -> Option<u64> {
            let held = v;
            if bail {
                return None;
            }
            Some(held[0])
        }
        assert!(early(planted(), true).is_none());
        assert!(read().iter().all(|&x| x == 0), "early return");
        let v = planted();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _held = v;
            panic!("unwind test");
        }));
        assert!(r.is_err());
        let b = read();
        assert!(b.len() == 4096 * 8 && b.iter().all(|&x| x == 0), "unwind");
        // mem::take hands the words on without a copy; the emptied guard wipes nothing.
        let mut v = planted();
        let out = std::mem::take(&mut v.0);
        drop(v);
        assert!(read().is_empty());
        assert!(out.iter().all(|&w| w != 0));
    }

    /// The device SiLU gather is open-profile only: a hiding profile is refused by name.
    #[test]
    fn the_device_silu_gather_is_refused_by_name_under_private_weights() {
        use zkml_verifier::profile::Profile;
        {
            let _g = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::Open);
            assert!(super::silu_fused_allowed().is_ok(), "the open profile allows the device gather");
        }
        let _g = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
        let e = super::silu_fused_allowed().expect_err("private weights must refuse the device gather");
        assert!(e.contains("fwd.mlp.silu device gather refused"), "refusal names the site: {e}");
    }

    /// R5 failing control: skipping `num_int` D2H when a head lacks device form refuses by name,
    /// and the attention requant fallback arm wires `check_skip_num_int_has_device` (revert control).
    #[test]
    fn skipped_num_int_without_device_is_refused() {
        assert!(super::check_skip_num_int_has_device(false, false).is_ok());
        assert!(super::check_skip_num_int_has_device(false, true).is_ok(), "control: host num_int kept");
        assert!(super::check_skip_num_int_has_device(true, false).is_ok(), "control: all heads device-held");
        let e = super::check_skip_num_int_has_device(true, true).expect_err("missing device head must refuse");
        assert_eq!(e, "mixed resident heads skipped u_int");

        let src = include_str!("faithful_inference.rs");
        let prod = src.split("#[cfg(test)]\nmod secret_vec_tests").next().expect("prod body");
        let wired = |s: &str| {
            s.contains("check_skip_num_int_has_device(\n            cf_req_skip_num_int,")
                && s.contains("tmp.iter().any(|t| t.u_int.is_empty() && t.dev.is_none())")
        };
        assert!(wired(prod), "R5 guard must stay wired in faithful_inference");
        let reverted = prod.replacen("check_skip_num_int_has_device(\n            cf_req_skip_num_int,", "Ok::<(), &str>((", 1);
        assert!(!wired(&reverted), "control: removing R5 guard must fail wiring check");
    }
}
