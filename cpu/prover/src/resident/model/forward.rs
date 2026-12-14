//! Resident Transformer layer forward and witness capture for training.
//!
//! The stack runs the attention, MLP, and residual stages in the caller's pipeline.
//! Callers can retain each layer's intermediates for their own proof reductions.

use crate::attention::AttentionConfig;
use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{
    DeviceResident, GpuPipeline, TableKind, WeightSite, BASE_ELEM_BYTES, EXT_ELEM_BYTES,
};
use crate::resident::attn::block::{AttnDims, HeadW, KvW};
use crate::resident::attn::ops::RequantCell;
use crate::resident::mlp::ops::canonical;
use crate::rope::RopeConfig;
use crate::scale::Frac;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use ark_ff::Zero;

type B = Goldilocks;
type E = Goldilocks2;

// ---------------------------------------------------------------------------
// Dimensions and layer inputs for the resident Transformer forward.
// ---------------------------------------------------------------------------

/// Log2 dimension bundle + head counts for the whole model.
///
/// `PartialEq` is derived because a RUN has to be able to ask whether two of its
/// steps describe the same model ([`crate::train_run::verify_run`], red-team
/// round 13). It could not, until round 13: the type that NAMES the architecture
/// was not comparable, which is a small but exact measure of how much the
/// cross-step obligation had been thought about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDims {
    pub n_layers: usize,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

impl ModelDims {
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
    pub(super) fn attn_dims(&self) -> AttnDims {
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

/// Field embedding of an fp8 slice.
///
/// KEYED `hst.fp8_field` (M0 instrumentation): this runs once per weight tensor
/// per layer per forward — `3·dm·d_ff + (2·n_q + 2·n_kv)·dm·dh` host conversions
/// per layer — entirely OUTSIDE the `res.upload` scope that follows it, so it was
/// part of M0's 63% unkeyed residue on the resident path. Leaf key: calls no other
/// keyed op.
pub(super) fn fp8_field(w: &[Fp8]) -> Vec<B> {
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
pub(super) fn fp8_finest_frac(v: &[Fp8]) -> u32 {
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
    // (`full_zkp_training@8ce4b36f:cpu/docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §9.1, §9.8).
    let _dp = crate::gpu_dispatch::Probe::new("hst.fp8_frac");
    crate::profile::timed("hst.fp8_frac", || crate::scale::quantized_frac(v).get())
}

/// **THE ALPHABET FRAC OF AN fp8 ACTIVATION OPERAND, AS THE LEDGER WILL READ
/// IT** — the prover-side twin of `resident::model::sound::revealed_frac`.
///
/// On the reveal arm that is `quantized_frac` of the cast's targets, which is
/// exactly [`fp8_finest_frac`]. On the COMMITTED arm the proof carries no
/// targets, so both sides take the format's finest grid instead
/// (`resident::model::exponents::committed_alphabet_frac`, and read its doc for why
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
    if committed_cast_discharge::<Fp8>(
        CastSite::CommittedEligible,
        n.trailing_zeros() as usize,
        target_frac,
    ) {
        return zkml_reduction::resident::model::exponents::committed_alphabet_frac().get();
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
    committed_cast_discharge::<Bf16>(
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
    crate::scale::scaled_weight_frac(Frac(fp8_finest_frac(w)), s).get()
}

/// Reassemble the requant quotient field value `q·2^-attn_frac`.
fn requant_val(cell: &RequantCell, inv2: B) -> B {
    if cell.q_sign {
        -B::from(cell.q_mag) * inv2
    } else {
        B::from(cell.q_mag) * inv2
    }
}

/// The SiLU/dSiLU gather permutation from the (resident) gate activation.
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
        gate.iter()
            .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, gate_shift))
            .collect()
    })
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
/// width, argmax equal (`full_zkp_training@8ce4b36f:cpu/docs/findings/sequence-flat-attention.md` §7,
/// `full_zkp_training@12c5badc:logs/headdomain_ab_2026-09-16.log`). The in-suite expression of that gate is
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

/// One faithful GQA attention block forward, resident. Consumes the resident
/// input activation `x_dev` (`s × dm`, exact dyadic at `x_frac`) and produces the
/// resident block output `x2 = cast(x + attn)` (bf16). Accumulates the softmax
/// reveal bytes. Copy of `resident_attn_block_forward`'s forward body.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_block_forward_resident(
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
) -> (DeviceResident<B>, u32) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let group = dims.group();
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
    let attn_cfg = AttentionConfig::with_causal(dims.n_s_vars, dims.n_dim_vars, true);
    let (tables, mask) = crate::profile::timed("hst.attn_public", || {
        let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
        // Public causal mask over the full training sequence.
        let mask_off = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
        let mut mask = vec![B::from(0u64); s * s];
        for i in 0..s {
            for j in 0..s {
                if j > i {
                    mask[i * s + j] = -mask_off;
                }
            }
        }
        (tables, mask)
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
        // LAZY: `x_dev` is the previous layer's cast output, device-only. The row
        // scale and the residual below both need it, so pay ONE D→H here (O(s·dm),
        // against the O(s·dm·d_ff) host GEMM the lazy mode removes) and reuse it.
        let xv = p.materialize(x_dev);
        // KEYED `hst.rmsnorm_scale` — the host row-scale that stages the fp8 cast
        // operand in the oracle/lazy path (the device `rmsnorm_resident` is the
        // timing-path twin and is keyed `res.rmsnorm`).
        let n1_wide: Vec<B> = crate::profile::timed("hst.rmsnorm_scale", || {
            (0..s)
                .flat_map(|row| (0..dm).map(move |c| (row, c)))
                .map(|(row, c)| xv[row * dm + c] * r[row])
                .collect()
        });
        let n1_dev = p.adopt_resident_base(n1_wide);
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
    // (`full_zkp_training@8ce4b36f:cpu/docs/findings/gpu-forward-residency-plan-2026-09-23.md` §3.4).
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
    let wk_f: Vec<u32> = kv.iter().map(|g| weight_frac(g.wk, ws.wk)).collect();
    let wq_f: Vec<u32> = heads.iter().map(|h| weight_frac(h.wq, ws.wq)).collect();
    let wv_f: Vec<u32> = kv.iter().map(|g| weight_frac(g.wv, ws.wv)).collect();
    let w_s_max = wk_f.iter().chain(wq_f.iter()).copied().max().unwrap_or(0);
    let rope_out_frac =
        crate::scale::mul(Frac(n1_s), Frac(w_s_max)).get() + rope_cfg.table_frac_bits();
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
            p.cast_resident::<Fp8>(&k_roped_dev, rope_out_frac)
        };
        // Kᵀ preserves the fp8 grid (a permutation) → same finest frac as K.
        let kt_s = fp8_finest_frac(&k_fp8);
        let kt_dev = p.transpose_resident(&k_dev, s, dh);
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
    }
    let mut attn_frac = x_frac;
    // THE LEVER — see [`requant_head_domain`]. `d_model/d_head`× fewer revealed
    // elements (32× at 1B).
    let head_dom = requant_head_domain();
    let mut max_wo_frac = 0u32;
    let mut tmp: Vec<HeadTmp> = Vec::with_capacity(dims.n_q_heads);
    drop(rg);
    let rg = crate::profile::region("fwd.attn.heads");
    for h in 0..dims.n_q_heads {
        let g = h / group;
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
            p.cast_resident::<Fp8>(&q_roped_dev, rope_out_frac)
        };
        let q_s = fp8_finest_frac(&q_fp8);

        // scores = Q·Kᵀ — both operands fp8-cast, both scales known.
        let scores = p.witness_gemm_scaled(&q_dev, &kvres[g].kt, Some(q_s), Some(kvres[g].kt_s), dims.n_s_vars, dims.n_dim_vars, dims.n_s_vars);

        // √d scale → committed-integer wide_exp → per-row rowsum denominator — all
        // resident device ops (run device-resident under timing, no empty-mirror
        // oracle read). `denom` is a transcript REVEAL.
        let scaled_dev = p.affine_resident(&scores, c_scale, &mask);
        // ANALYSIS ONLY (`ZKML_WEXP_DELTA_CENSUS=1`, WIDE_EXP_REDUCTION.md): the
        // observed bit-width of the wide-exp deltas, which is what decides whether
        // `attn_exp_cfg`'s `num_digits = 8` is load-bearing or a worst-case
        // constant. Off by default; reads the host mirror, so not available under
        // ZKML_LAZY_MIRROR.
        if crate::runtime::flag("ZKML_WEXP_DELTA_CENSUS") {
            wexp_delta_census(&p.materialize(&scaled_dev), &attn_cfg.exp_cfg, s, site_layer, h);
        }
        let exp_dev = p.wide_exp_resident(&scaled_dev, &tables, &attn_cfg.exp_cfg, s, s);
        let denom = p.softmax_rowsum(&exp_dev, s, s);

        // av = P·V: P (wide-exp softmax numerator) is INTEGER-valued — `wide_exp`
        // emits committed integers — so `None` already decomposes it via its
        // balanced residue, which for a small integer IS that integer: few limbs
        // already. There is nothing for a scale hint to buy here, which is why
        // this one keeps `None`. V is fp8-cast.
        let av = p.witness_gemm_scaled(&exp_dev, &kvres[g].v, None, Some(kvres[g].v_s), dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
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
        let vf = ledger_operand_frac(s * dh, v_pre_frac, &kvres[g].v_fp8);
        let u_frac = vf + wf;
        // The frac of whatever this head's requant will consume: `av` at `frac(V)`
        // in the head domain, `num = av·Wo` at `frac(V)+frac(Wo)` in the `U` one.
        let num_frac = if head_dom { vf } else { u_frac };
        let u_int: Vec<i128> = if timing {
            Vec::new()
        } else if head_dom {
            // REVEAL input, HEAD DOMAIN: the exact integer `av` at frac `vf`
            // (`av = exp·V`, `exp` is a frac-0 integer and `V` is fp8 at `vf`).
            // 32× fewer elements to materialize AND to decode than `num`.
            let avv = p.materialize(&av);
            crate::profile::timed("hst.num_int", || {
                dyadic_ints(&avv, vf, "attn head av (exp·V) — softmax numerator reveal [head domain]")
            })
        } else {
            // REVEAL input: the exact integer softmax numerator goes in the proof.
            // The `materialize` half is keyed `res.materialize`; the per-element
            // `dyadic_int` decode is host glue, keyed `hst.num_int`.
            let numv = p.materialize(&num);
            crate::profile::timed("hst.num_int", || {
                dyadic_ints(&numv, u_frac, "attn head num (AV·Wo) — softmax numerator reveal")
            })
        };
        // `attn_frac` accumulates the `U`-DOMAIN product frac in BOTH domains: it is
        // the frac the `U`-domain requant would have rounded to, and the head
        // domain's `avn_frac` is defined off it (below) so that the two domains
        // round the same quantity to the same place.
        attn_frac = attn_frac.max(u_frac);
        max_wo_frac = max_wo_frac.max(wf);
        // SEPARATELY ATTRIBUTED because it is a CLONE of the whole per-head
        // interior, not arithmetic: `scores` / `scaled` / `exp` are `s×s` each
        // (128 MiB apiece at the reference shape) and `DeviceResident::clone`
        // deep-copies the host mirror. If this region is large the cost is
        // WITNESS MATERIALISATION, not the model.
        {
            let _rg = crate::profile::region("fwd.attn.head_clone");
            tmp.push(HeadTmp {
                u_int, wo_frac: wf, wo_dev: wo_dev.clone(), denom, num_frac,
                q_pre: q_pre.clone(), q_roped: q_roped_dev.clone(), q: q_dev.clone(), q_fp8: q_fp8.clone(),
                scores: scores.clone(), scaled: scaled_dev.clone(), exp: exp_dev.clone(),
                av: av.clone(), num: num.clone(),
            });
        }
    }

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
    let mut attn = vec![B::from(0u64); s * dm];
    let mut head_caps: Vec<HeadCapture> = Vec::new();
    drop(rg);
    let rg = crate::profile::region("fwd.attn.requant");
    for t in &tmp {
        let up = requant_frac - t.num_frac;
        let cells = p.requant(&t.u_int, &t.denom, up, s, requant_cols);
        *reveal_d2h_bytes += s * 16; // per-row denominators (u128 each)
        // THE LEVER, on the D2H ledger too: `requant_cols` is `d_head` in the head
        // domain, `d_model` in the `U` domain.
        *reveal_d2h_bytes += (s * requant_cols) * (2 * BASE_ELEM_BYTES); // q + rem per element
        if !timing {
            // KEYED `hst.requant_sum`: host reassembly of the requant cells and the
            // per-head accumulation into `attn`. O(n_q_heads · s · dm) host adds.
            let quot: Vec<B> = crate::profile::timed("hst.requant_sum", || {
                { use rayon::prelude::*; cells.par_iter().map(|cell| requant_val(cell, inv2)).collect() }
            });
            // HEAD DOMAIN: the quotient is `av_norm` at `S × d_head`; `attn_h` is
            // the `Wo` projection of it — the SAME single GEMM the `U` domain ran
            // in pass 1, moved after the division.
            let (av_norm_dev, attn_h_dev) = if head_dom {
                let avn = p.adopt_resident_base(quot);
                let ah = p.witness_gemm_scaled(
                    &avn, &t.wo_dev, None, Some(t.wo_frac),
                    dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars,
                );
                (avn, ah)
            } else {
                (p.adopt_resident_base(Vec::new()), p.adopt_resident_base(quot))
            };
            // The `U` domain's `attn_h` IS the adopted quotient, so its mirror is
            // already host-side and is BORROWED; the head domain's is a GEMM output
            // and needs the D→H. Kept as two arms so the `U` path adds no copy.
            let gemm_out;
            let ah: &[B] = if head_dom {
                gemm_out = p.materialize(&attn_h_dev);
                &gemm_out
            } else {
                attn_h_dev.host_view()
            };
            crate::profile::timed("hst.requant_sum", || {
                for k in 0..s * dm {
                    attn[k] += ah[k];
                }
            });
            if cap_on {
                // THE SECOND COPY of the same per-head interior (`tmp` is
                // borrowed, so every field is cloned again), plus `num_int`, a
                // `Vec<i128>` over `s×d_model` = 128 MiB per head in the `U`
                // domain. Same reading as `fwd.attn.head_clone`: pure witness
                // materialisation, no model arithmetic.
                let _rg = crate::profile::region("fwd.attn.head_capture");
                head_caps.push(HeadCapture {
                    q_pre: t.q_pre.clone(), q_roped: t.q_roped.clone(), q: t.q.clone(),
                    q_q: t.q_fp8.clone(), scores: t.scores.clone(), scaled: t.scaled.clone(),
                    exp: t.exp.clone(),
                    denom: t.denom.clone(),
                    denom_field: t.denom.iter().map(|&d| B::from(d)).collect(),
                    av: t.av.clone(), num: t.num.clone(), num_frac: t.num_frac,
                    cells, attn_h: attn_h_dev, num_int: t.u_int.clone(),
                    av_norm: av_norm_dev,
                });
            }
        }
    }

    // x2 = cast(x + attn) (residual + re-embed to bf16). The residual reads the
    // resident input x; TIMING stages a placeholder for the (mirror-reading) cast.
    drop(rg);
    let rg = crate::profile::region("fwd.attn.resid");
    let x2_dev = if timing {
        p.adopt_resident_base(vec![B::from(0u64); s * dm])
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
    let (x2c_dev, x2q) = p.cast_resident::<Bf16>(&x2_dev, attn_frac);
    // DYADIC REWORK: the block output's exponent comes off the bf16 FORMAT of the
    // cast's own output — mechanism (1), exact, O(n), unaliasable. This replaces
    // the caller's `finest_dyadic_frac(materialize(x2))` field search.
    // …or, where `attn.x2` takes the bf16 committed discharge, the format bound
    // the ledger will read instead (`ledger_bf16_frac`).
    let x2_out_frac = if timing { 0 } else { ledger_bf16_frac(s * dm, attn_frac, &x2q) };
    drop(rg);
    // THE BLOCK CAPTURE: another full clone of every kv-group buffer, plus the
    // `s×s` causal mask and the wide-exp tables. Nothing here is arithmetic.
    let _rg = crate::profile::region("fwd.attn.capture");
    if let Some(slot) = capture {
        let attn_dev = p.adopt_resident_base(attn);
        let (rope_c, rope_s) = {
            let (c, sn) = rope_cfg.tables::<B>();
            (c.evals, sn.evals)
        };
        *slot = Some(AttnCapture {
            n1_wide: n1_wide_dev,
            n1_op: n1_op_dev.clone(),
            n1_q: n1_fp8.clone(),
            kv: kvres
                .iter()
                .map(|k| KvCapture {
                    k_pre: k.k_pre.clone(), k_roped: k.k_roped.clone(), k: k.k.clone(),
                    k_q: k.k_fp8.clone(), kt: k.kt.clone(), v_pre: k.v_pre.clone(),
                    v: k.v.clone(), v_q: k.v_fp8.clone(),
                })
                .collect(),
            heads: head_caps,
            c_scale,
            mask: mask.clone(),
            rope_c,
            rope_s,
            rope_out_frac,
            n1_frac,
            v_pre_frac,
            tables: tables.clone(),
            x2_wide: x2_dev.clone(),
            x2: x2c_dev.clone(),
            x2_q: x2q,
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
#[derive(Clone)]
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
#[derive(Clone)]
pub struct AttnCapture {
    /// `n1 = fp8(diag(r)·x)`: the pre-cast wide rows, the fp8 operand, its
    /// quantized values.
    pub n1_wide: DeviceResident<B>,
    pub n1_op: DeviceResident<B>,
    pub n1_q: Vec<Fp8>,
    pub kv: Vec<KvCapture>,
    pub heads: Vec<HeadCapture>,
    /// Public parameters the reduction needs: the √d scale, the causal mask, the
    /// RoPE cos/sin tables (flattened per element) and the wide-exp tables.
    pub c_scale: B,
    pub mask: Vec<B>,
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
    let (xc_dev, xc_q) = if timing {
        let staged = p.adopt_resident_base(vec![B::from(0u64); rows * dmodel]);
        p.cast_resident::<Bf16>(&staged, frac)
    } else {
        p.cast_resident::<Bf16>(x2_dev, frac)
    };
    let normed = p.rmsnorm_resident(&xc_dev, rf, rows, dmodel);
    let site_layer = p.weight_site_layer();
    let wgate_dev = p.upload_weight(WeightSite::Gate { layer: site_layer, s: ws.gate }, || {
        crate::scale::scaled_weight_field(wgate, ws.gate)
    });
    let wup_dev = p.upload_weight(WeightSite::Up { layer: site_layer, s: ws.up }, || {
        crate::scale::scaled_weight_field(wup, ws.up)
    });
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
        (
            leaf_read(p, &wgate_dev, "gate").frac().get(),
            leaf_read(p, &wup_dev, "up").frac().get(),
        )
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
    let xc_alphabet = if zkml_reduction::resident::mlp::sound::xc_cast_skipped(r0 + dm, frac) {
        Frac(frac)
    } else {
        crate::scale::quantized_frac(&xc_q)
    };
    let normed_frac = crate::scale::rowscale(
        xc_alphabet,
        crate::scale::leaf_frac(rf).expect("MLP rsqrt row scalar is a bounded dyadic leaf"),
    );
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
        let e = crate::resident::mlp::sound::cast_normed_operand(p, &normed, normed_frac);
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
    let gate_h = if timing { Vec::new() } else { p.materialize(&gate) };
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
    let perm = if timing {
        vec![0usize; rows * dff]
    } else {
        derive_perm(&gate_h, silu_table.len(), gate_frac, sigma)
    };
    let silu = p.gather_resident(&table_dev, &perm);
    let silu_h = if timing { Vec::new() } else { p.materialize(&silu) };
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
    let s_down = down_read.frac().get();
    let down_bits = crate::resident::mlp::sound::DownMantissaBits::from_leaf(down_read);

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
        let e = crate::resident::mlp::sound::cast_h_operand_guarded(
            p,
            &h,
            h_analytic,
            down_bits,
            s_down,
            dff,
        );
        // As at `NORMED_SITE` above. `h` is `s·d_ff` — 256 MiB at the reference
        // shape — so this was the larger of the two dead reads.
        crate::resident::mlp::sound::trace_group_sweep(
            p,
            crate::resident::mlp::sound::H_SITE,
            &h,
            e.h_frac,
            dff,
        );
        (e.h_op, e.h_q, e.h_frac, e.h_s, e.h_op_frac, e.block, e.out_bound_bits)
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
            if crate::resident::mlp::sound::committed_mlp_lookup_on() {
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
// The resident layer stack and its captured values.
// ---------------------------------------------------------------------------

/// Layer intermediates consumed by the training proof reductions.
/// The caller requests them through the optional capture sink.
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
    pub out_frac: u32,
    /// `x3 = bf16(x2 + out_c)`: the pre-cast wide sum, quantized output, cast frac.
    pub x3_wide: DeviceResident<B>,
    pub x3_q: Vec<Bf16>,
    pub x3_frac: u32,
}

/// A bucketed host-byte census: `(bucket, bytes_here, bytes_with_a_real_device)`.
///
/// The two columns differ ONLY under `set_lazy_mirror`: on the laptop a
/// nominally-absent buffer still materialises its mirror (that is what makes the
/// GPU-free suite a faithful gate), while on the box the mirror is empty and the
/// bytes live in VRAM. Reporting one number would make every laptop measurement
/// silently over-read the box by exactly that population — so both are carried.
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
struct Layered {
    /// The layer output `x3c = bf16(x3_wide)`, and the exponent it hands the next
    /// layer (read off the bf16 FORMAT).
    x3c: DeviceResident<B>,
    next_frac: u32,
    /// The §2.2 escape hatch's cast — see [`LayerCapture::out_c`].
    out_c: DeviceResident<B>,
    out_c_q: Vec<Bf16>,
    out_frac: u32,
    x3_wide: DeviceResident<B>,
    x3_q: Vec<Bf16>,
    x3_frac: u32,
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
    dims: ModelDims,
    reveal_d2h_bytes: &mut usize,
    input_edge: bool,
    capture: Option<&mut Vec<LayerCapture>>,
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
    dims: ModelDims,
    reveal_d2h_bytes: &mut usize,
    // WALL #5b — the MLP half's fp8 INPUT operand edge. `true` on the INFERENCE
    // paths; `false` for the TRAINING spine, which shares this forward and whose
    // backward has not been converged onto the operand yet.
    input_edge: bool,
    ingest: &mut crate::witness_ingest::WitnessIngest,
    mut capture: Option<&mut Vec<LayerCapture>>,
) -> (DeviceResident<B>, u32) {
    let (s, dm) = (dims.s(), dims.dm());
    let adims = dims.attn_dims();
    let timing = p.is_timing_only();
    let mut cur = p.upload_base(x0);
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
        let mut attn_cap: Option<AttnCapture> = None;
        let mut mlp_cap: Option<crate::resident::mlp::sound::MlpHalfWitness> = None;
        let x_in = cur.clone();
        let x_in_frac = frac;
        let Layered {
            x3c: x3c_dev,
            next_frac,
            out_c: out_c_cap,
            out_c_q: out_c_q_cap,
            out_frac: out_frac_cap,
            x3_wide: x3_wide_cap,
            x3_q: x3_q_cap,
            x3_frac: x3_frac_cap,
        } = crate::profile::timed("inference.layer", || {
            // attention sub-block (rmsnorm→QKV→softmax→O-proj+residual) → x2 (bf16).
            // DYADIC REWORK: the attention half now reports its output exponent
            // instead of the caller re-deriving it with a field search. `x2` is a
            // bf16 CAST OUTPUT, so its exponent is read off the FORMAT
            // (`scale::quantized_frac`) — mechanism (1), exact and unaliasable.
            let (x2, x2_frac) = crate::profile::timed("inference.layer.attn", || {
                attn_block_forward_resident(
                    p, &cur, frac, l.attn_r, &l.heads, &l.kv, l.scales, rope_cfg, adims,
                    reveal_d2h_bytes,
                    if cap_on { Some(&mut attn_cap) } else { None },
                )
            });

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
                    p, &x2, x2_frac, l.wgate, l.wup, l.wdown, l.scales, l.silu_table, l.mlp_rf,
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
                    out_frac: 0,
                    x3_wide: x3_dev,
                    x3_q: q,
                    x3_frac: 0,
                }
            } else {
                // THE DESCALE (§2.2): decode `out` at its own exponent, state the
                // bf16 targets `out_shift` fracs finer, i.e. round `out·2^-s` =
                // the true MLP output. See `resident::mlp::sound::out_cast_fracs`.
                let (out_wide_f, out_target) =
                    crate::resident::mlp::sound::out_cast_fracs(out_frac, out_shift);
                let (out_c, out_c_q) =
                    p.cast_resident_scaled::<Bf16>(&out, out_wide_f, out_target);
                // `out_c` is a bf16 CAST OUTPUT, so its exponent comes off the
                // FORMAT — mechanism (1), exact and unaliasable — or off the
                // format BOUND where the site is committed (`ledger_bf16_frac`).
                let out_c_frac = ledger_bf16_frac(s * dm, out_target, &out_c_q);

                let (x2_h, out_c_h) = (p.materialize(&x2), p.materialize(&out_c));
                // KEYED `hst.residual` — the MLP residual add (host glue).
                let x3_wide: Vec<B> = crate::profile::timed("hst.residual", || {
                    x2_h.iter().zip(&out_c_h).map(|(&a, &b)| a + b).collect()
                });
                crate::scale::trace_buffer("x3_wide (x2 + bf16(mlp out))", &x3_wide);
                crate::scale::trace_magnitude("x2  (attn residual)", &x2_h, Frac(x2_frac));
                crate::scale::trace_magnitude("out_c (mlp out, descaled)", &out_c_h, Frac(out_c_frac));
                // A sum is only defined at a COMMON scale: `scale::sum` is the max
                // of the addends' exponents, and the coarser addend is LIFTED to it
                // (that lift is what `buffer_budget` charges and what overflowed).
                // Both addends are now bf16, so the max is <= 21.
                let x3_analytic = crate::scale::sum(Frac(x2_frac), Frac(out_c_frac));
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
                let x3_frac = if bf16_cast_committed(s * dm, x3_analytic.get()) {
                    x3_analytic.get()
                } else {
                    x3_frac_f.get()
                };
                crate::scale::trace_magnitude("x3  (layer output)", &x3_wide, Frac(x3_frac));
                let x3_dev = p.adopt_resident_base(x3_wide);
                let (x3c, x3q) = p.cast_resident::<Bf16>(&x3_dev, x3_frac);
                // Next layer's input exponent: read off the bf16 FORMAT of the cast
                // output, never searched — or the format bound where committed.
                let nf = ledger_bf16_frac(s * dm, x3_frac, &x3q);
                Layered {
                    x3c,
                    next_frac: nf,
                    out_c,
                    out_c_q,
                    out_frac,
                    x3_wide: x3_dev,
                    x3_q: x3q,
                    x3_frac,
                }
            }
            })
        });
        if let Some(sink) = capture.as_deref_mut() {
            let a = attn_cap.take().expect("attention capture");
            sink.push(LayerCapture {
                x: x_in,
                x_frac: x_in_frac,
                attn_cap: a,
                mlp: mlp_cap.take().expect("mlp capture"),
                out_c: out_c_cap,
                out_c_q: out_c_q_cap,
                out_frac: out_frac_cap,
                x3_wide: x3_wide_cap,
                x3_q: x3_q_cap,
                x3_frac: x3_frac_cap,
            });
        }
        frac = next_frac;
        cur = x3c_dev;
    }
    p.set_weight_site_layer(site_base);
    (cur, frac)
}
