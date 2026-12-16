//! **The auditor's half of `zkml_proto::resident::model::sound`** — the whole-model
//! sound-inference verifier, the PUBLIC EXPONENT LEDGER both sides absorb, and
//! NET (2): the shared validator that RECOMPUTES every declared exponent instead
//! of accepting it.
//!
//! What did NOT cross, and why it cannot: `verify_model_sound` takes
//! `&[resident::model::faithful_inference::LayerCapture]`, which owns `DeviceResident`
//! handles — TCB_SPLIT_MAP.md §9.7 pins that as the reason the split is against
//! `_views` and not against `verify_model_sound`. Same for `exponent_ledger`,
//! `declared_layer_fracs`, `attn_constants_of`, `layer_leaf_fracs`,
//! `layer_field_weights`, `validate_exponents`, `prove_model_sound` and the
//! `commit_*` helpers.
//!
//! Impl-block tax (§9.3): FOUR inherent/trait impls in the prover file, THREE on
//! types that crossed (`ModelSoundProof::reveal_bytes`, `ExponentRows`'s two
//! consts, `From<ExponentFault> for TrainExponentFault`). All three are wholly
//! `S`/`V`, so all three moved with their types; `SoundTimings`'s stayed with it.
//! Zero traits introduced, zero call sites edited.

use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::resident::attn::sound::{AttnCommitments, AttnHalfDims};
use crate::resident::layer_sound::{self as layer, LayerDims, LayerProof};
use crate::resident::head::sound::{
    verify_resident_head_sound, HeadDims, OutputClaim, SoundHeadProof,
};
use crate::rope::RopeConfig;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Re-exported declared weight-frac policy and helpers from `zkml_verifier`.
pub use zkml_verifier::fasr_next::{
    declared_weight_frac, weight_fracs_from_sb14, WeightFracs, DECLARED_SCALE_MAX,
    DECLARED_SCALE_MIN, DECLARED_WEIGHT_FRAC_BIAS,
};

/// Active weight-frac policy from `SB14` (`0xB9`/`0xF9` = `Declared`).
pub fn active_weight_fracs() -> WeightFracs {
    weight_fracs_from_sb14(crate::skel::sb13())
}

/// Structural invariants on declared leaf fracs under `WeightFracs::Declared`:
/// all heads of a fused projection carry the same frac and every frac fits
/// `0..=135` (`9 + s_T` for `s_T in -9..=126`). No-op under `Tightened`.
pub fn validate_declared_leaf_invariants(
    leaves: &[LayerLeafFracs],
    w_unemb_frac: Option<u32>,
    policy: WeightFracs,
) -> Result<(), ExponentFault> {
    if !policy.is_declared() {
        return Ok(());
    }
    let max_f = (DECLARED_SCALE_MAX + DECLARED_WEIGHT_FRAC_BIAS) as u32;
    if let Some(uf) = w_unemb_frac {
        if uf > max_f {
            return Err(ExponentFault::Mismatch {
                layer: 0,
                site: "declared.w_unemb",
                declared: uf,
                recomputed: max_f,
            });
        }
    }
    for (l, lf) in leaves.iter().enumerate() {
        for (site, heads) in [
            ("declared.wq", lf.wq.as_slice()),
            ("declared.wo", lf.wo.as_slice()),
            ("declared.wk", lf.wk.as_slice()),
            ("declared.wv", lf.wv.as_slice()),
        ] {
            let Some(&first) = heads.first() else {
                return Err(ExponentFault::Arity { layer: l, what: site });
            };
            if first > max_f {
                return Err(ExponentFault::Mismatch {
                    layer: l,
                    site,
                    declared: first,
                    recomputed: max_f,
                });
            }
            for &got in &heads[1..] {
                if got != first {
                    return Err(ExponentFault::Mismatch {
                        layer: l,
                        site,
                        declared: got,
                        recomputed: first,
                    });
                }
            }
        }
        for (site, got) in [
            ("declared.gate", lf.gate),
            ("declared.up", lf.up),
            ("declared.down", lf.down),
        ] {
            if got > max_f {
                return Err(ExponentFault::Mismatch {
                    layer: l,
                    site,
                    declared: got,
                    recomputed: max_f,
                });
            }
        }
    }
    Ok(())
}

/// Verifier-side exact equality check under `WeightFracs::Declared`: every
/// layer weight leaf frac (`wq, wo, wk, wv`, `gate, up, down`) and
/// `w_unemb_frac` must equal `9 + s` for its scale `s in -9..=126`.
pub fn validate_declared_weight_fracs(
    leaves: &[LayerLeafFracs],
    layer_scales: &[crate::scale::WeightScales],
    w_unemb_frac: u32,
    s_unemb: i32,
    policy: WeightFracs,
) -> Result<(), ExponentFault> {
    if !policy.is_declared() {
        return Ok(());
    }
    if leaves.len() != layer_scales.len() {
        return Err(ExponentFault::Arity { layer: 0, what: "declared scales length" });
    }
    let want_unemb = declared_weight_frac(s_unemb)
        .ok_or(ExponentFault::Arity { layer: 0, what: "declared.w_unemb scale range" })?;
    if w_unemb_frac != want_unemb {
        return Err(ExponentFault::Mismatch {
            layer: 0,
            site: "declared.w_unemb",
            declared: w_unemb_frac,
            recomputed: want_unemb,
        });
    }
    for (l, (lf, ws)) in leaves.iter().zip(layer_scales.iter()).enumerate() {
        let chk_heads = |heads: &[u32], s: i32, site: &'static str| -> Result<(), ExponentFault> {
            let want =
                declared_weight_frac(s).ok_or(ExponentFault::Arity { layer: l, what: site })?;
            if heads.is_empty() {
                return Err(ExponentFault::Arity { layer: l, what: site });
            }
            for &got in heads {
                if got != want {
                    return Err(ExponentFault::Mismatch {
                        layer: l,
                        site,
                        declared: got,
                        recomputed: want,
                    });
                }
            }
            Ok(())
        };
        let chk_one = |got: u32, s: i32, site: &'static str| -> Result<(), ExponentFault> {
            let want =
                declared_weight_frac(s).ok_or(ExponentFault::Arity { layer: l, what: site })?;
            if got != want {
                return Err(ExponentFault::Mismatch {
                    layer: l,
                    site,
                    declared: got,
                    recomputed: want,
                });
            }
            Ok(())
        };
        chk_heads(&lf.wq, ws.wq, "declared.wq")?;
        chk_heads(&lf.wo, ws.wo, "declared.wo")?;
        chk_heads(&lf.wk, ws.wk, "declared.wk")?;
        chk_heads(&lf.wv, ws.wv, "declared.wv")?;
        chk_one(lf.gate, ws.gate, "declared.gate")?;
        chk_one(lf.up, ws.up, "declared.up")?;
        chk_one(lf.down, ws.down, "declared.down")?;
    }
    Ok(())
}

/// Verifier-side exact `PubST == A17` 57/57 check for Llama Nano 8M against the
/// canonical `scales_57` table (`Mr14Layout::nano()` order).
pub fn validate_declared_weight_fracs_57(
    leaves: &[LayerLeafFracs],
    w_unemb_frac: u32,
    scales_57: &[i32; crate::tv::f8_contract::N_SCALES],
    policy: WeightFracs,
) -> Result<(), ExponentFault> {
    use crate::tv::f8_contract::{Mr14Layout, TensorKind, N_LAYERS};
    if !policy.is_declared() {
        return Ok(());
    }
    if leaves.len() != N_LAYERS {
        return Err(ExponentFault::Arity { layer: 0, what: "declared nano layer count" });
    }
    let lay =
        Mr14Layout::nano().map_err(|_| ExponentFault::Arity { layer: 0, what: "nano layout" })?;
    let mut layer_scales = vec![crate::scale::WeightScales::NONE; N_LAYERS];
    let mut s_unemb: Option<i32> = None;
    for slot in lay.trainable() {
        let idx = usize::from(
            slot.st_index.ok_or(ExponentFault::Arity { layer: 0, what: "slot st_index" })?,
        );
        let s = scales_57[idx];
        let l = usize::from(slot.layer);
        match slot.kind {
            TensorKind::Embedding => s_unemb = Some(s),
            TensorKind::Gate => layer_scales[l].gate = s,
            TensorKind::Up => layer_scales[l].up = s,
            TensorKind::Down => layer_scales[l].down = s,
            TensorKind::Wq => layer_scales[l].wq = s,
            TensorKind::Wo => layer_scales[l].wo = s,
            TensorKind::Wk => layer_scales[l].wk = s,
            TensorKind::Wv => layer_scales[l].wv = s,
            _ => return Err(ExponentFault::Arity { layer: l, what: "non-weight trainable slot" }),
        }
    }
    let s_unemb =
        s_unemb.ok_or(ExponentFault::Arity { layer: 0, what: "missing embedding scale" })?;
    validate_declared_weight_fracs(leaves, &layer_scales, w_unemb_frac, s_unemb, policy)
}

/// The PUBLIC per-layer attention constants, with the capture taken apart.
///
/// Every entry is RECOMPUTED and compared by
/// [`crate::resident::attn::sound::public_params_match_specs`] (mask, `c_scale`,
/// the wide-exp tables) or by `validate_exponent_rows` (the RoPE tables), so
/// this is a statement type carrying values the prover does not get to choose —
/// not a channel for them.
/// **THE TOKEN BINDING'S PUBLIC HALF** — the prompt, the completion and the
/// embedding table's root, in one borrow.
///
/// Bundled rather than passed as three loose arguments because
/// `verify_model_sound_views` had fifteen already, and because the three are
/// meaningless apart: an id list with no table root binds nothing, a table root
/// with no ids binds nothing, and an output claim with neither is the argmax of
/// an arbitrary matrix.
#[derive(Clone, Copy)]
pub struct TokenBinding<'a> {
    /// Commitment to the embedding table, `dm × Vocab` row-major — the SAME
    /// layout as `W_unemb`, so the gather's `A·Bᵀ` reduction needs no transpose.
    pub w_embed_c: &'a LigeroCommitment,
    /// The unembedding's LEAF EXPONENT. Here rather than beside `w_unemb_root`
    /// because it is what makes the OUTPUT half of the token binding decodable:
    /// `resident::head::sound::decoded_row` needs the revealed row's frac, and this
    /// is its one declared term. An (I) trust boundary of exactly the `LeafFracs`
    /// kind — the auditor reads it off its own copy of the weights.
    pub w_unemb_frac: u32,
    /// **THE PROMPT, OR THE STATEMENT'S SILENCE ABOUT IT** — `Some`, one id per
    /// sequence position, `2^n_s_vars` of them; `None`, the private-prompt arm of
    /// `wire::VERSION` 19.
    ///
    /// It is the `Option` from `SoundInferenceStatement::token_ids` and nothing
    /// else — no environment variable reaches this decision on the auditor's
    /// side. It picks the embedding argument (gather vs membership) and it is
    /// what `resident::head::sound::absorb_token_ids` sees as an empty slice.
    pub ids: Option<&'a [usize]>,
    /// **THE WHOLE RESPONSE**, borrowed: `R` claimed positions and their tokens.
    pub out: &'a OutputClaim,
}

#[derive(Clone, Copy)]
pub struct AttnConstantsRef<'a> {
    pub c_scale: B,
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
    pub tables: &'a crate::wide_exp::WideExpTables<B>,
}

/// The whole-model proof: the head reduction, one proof per layer (in reduction
/// order, i.e. last layer first), and the opening of the committed embedding the
/// chain lands on.
pub struct ModelSoundProof {
    pub head: SoundHeadProof,
    pub layers: Vec<LayerProof>,
    /// **THE THREE RMSNorm ROW-SCALE VECTORS** — `BREAK3_RIDERS.md` §2.7's
    /// relocation, landed 2026-08-20. They were
    /// `SoundInferenceStatement::final_rf`, `LayerStatement::attn_r` and
    /// `LayerStatement::mlp_rf`.
    ///
    /// # Why they moved
    ///
    /// §1: a value in the STATEMENT is what a recursive wrapper's outer proof
    /// asserts, in the clear, forever; a value in the PROOF is an input the outer
    /// verifier consumes and discards. These three are activation-derived
    /// (`r = 1/√(mean x²)` per row), so they are a plaintext activation channel
    /// wherever they sit — but only in the statement do they survive the wrapper.
    /// `(2L+1)·S` field elements leave the statement: **1.031 MiB at L=16 seq
    /// 4096**. The `.zkp` file is the same size; the bytes changed WHICH SIDE of
    /// the boundary they are on.
    ///
    /// # Why HERE and not on `LayerProof` / `SoundHeadProof`
    ///
    /// §2.7 names those two types. `LayerProof` is the wrong home: the TRAINING
    /// composition reuses it (`resident::model::train_sound`'s `forward` chain), and
    /// training does not carry inference row scales — it CERTIFIES its own off the
    /// backward's d-RMSNorm reveal. Putting them on `LayerProof` would grow every
    /// training proof by `2L·S` elements of a channel training had already closed.
    /// `ModelSoundProof` is the inference-only whole-model record, which is
    /// exactly the scope of the three vectors, and it keeps all three in ONE
    /// place instead of splitting the head off from the layers.
    ///
    /// # What did NOT move
    ///
    /// Not one Fiat–Shamir byte. `reduce::absorb_row_scales` is keyed on the
    /// VECTOR and is indifferent to where the vector came from, and it is still
    /// called from the same three places at the same points in the stream; the
    /// arity checks and `row_scales_are_positive_dyadics` still run before the
    /// transcript is seeded. This is a wire/API change, not a protocol change.
    ///
    /// # What this does NOT buy
    ///
    /// Not soundness. The relocation is only a NET win once the diagonal is
    /// certified to be the reciprocal square root — that is
    /// `crate::rowscale_certify`, wired at all three sites but behind
    /// `ZKML_ROWSCALE_CERT` and default-OFF (§9.1). At version 0 these vectors are
    /// prover declarations screened for positivity and dyadicity, exactly as they
    /// were in the statement, and an auditor reading the statement can no longer
    /// read the diagonal the prover chose. §1 states the ordering constraint that
    /// makes that acceptable: the certificate must land BEFORE or WITH the
    /// relocation, and it did.
    ///
    /// LAYER order (layer 0 first), matching the statement fields they replace and
    /// `validate_exponents_declared`'s `RowScales` — NOT `layers`'s reduction
    /// order.
    ///
    /// **EMPTY on the committed row-scale arm** (`ZKML_COMMITTED_ROWSCALE=1`,
    /// `crate::committed_rowscale`), which is the point of that arm: the outer
    /// `Vec`s keep their `2L` arity so the shape checks below are unchanged, and
    /// every inner vector is empty. What replaces them is
    /// [`Self::rowscale_root`] + [`Self::rowscale_batch`] +
    /// [`Self::rowscale_open`] — one commitment, one batch, ONE opening.
    pub final_rf: Vec<B>,
    pub attn_r: Vec<Vec<B>>,
    pub mlp_rf: Vec<Vec<B>>,
    /// **THE COMMITTED ROW SCALES.** `Some` exactly on the committed arm; the
    /// arm screen below refuses both mismatches by name.
    ///
    /// The ROOT only. The `hide` bit is not on the wire and must not be: the
    /// auditor DERIVES it from `SoundInferenceStatement::hiding` by taking it
    /// off the `x0` commitment it already built (the row scales are a function
    /// of the PROMPT, so they hide iff `x0` does — `HidingPolicy::X0`). A bit
    /// read off the proof would be the "handed rather than derived" defect this
    /// tree has found ten-plus times.
    pub rowscale_root: Option<zkml_verifier::Root>,
    /// The leaf exponent of each committed slot, in
    /// `committed_rowscale` SLOT order (`2L+1` entries, empty off the arm).
    ///
    /// `scale::leaf_frac` is an O(2ⁿ) read of the plaintext vector and does not
    /// survive commitment, so this is the one value the arm must DECLARE. It is
    /// absorbed with the rest of the exponent ledger before the first challenge
    /// and consumed by `validate_exponent_rows`' `attn.n1` / `mlp.normed`
    /// EQUALITY rows exactly as `leaf_frac(vector)` was.
    pub rowscale_fracs: Vec<u32>,
    /// **THE RANGE ARGUMENT OVER THE COMMITTED COLUMN** (wire v21). `Some`
    /// exactly on the committed arm.
    ///
    /// The fraction-tree lookup that says every committed mantissa is an ODD
    /// integer in `[1, 2^ROW_SCALE_MAG_BITS)` — the structural screen
    /// `resident::attn::sound::row_scales_are_positive_dyadics` runs on the
    /// plaintext arm, which a committed column has no vector for. Without it a
    /// prover could commit a ZERO row scale and delete a token row's
    /// normalization; wire versions 18-20 did exactly that and it is the
    /// `Break::Soundness` at v21. See
    /// [`crate::committed_rowscale::verify_rowscale_range`].
    pub rowscale_range: Option<crate::logup_ftree_verify::FTreeVirtualProof>,
    /// The `2L+3` per-site claims on the concatenation — `2L+1` sites, the head's
    /// boolean row, and the range tree's witness tie — reduced to ONE point.
    pub rowscale_batch: Option<crate::resident::reduce::BatchClaimsProof>,
    /// …and the one opening that discharges it. `k = 1`, so the hiding pad is
    /// nowhere near [`crate::hash_pcs::K_MAX_OPENINGS`].
    pub rowscale_open: Option<LigeroProofExt>,
    pub x0_open: LigeroProofExt,
    pub x0_claim: EvalClaim<E>,
    /// **THE INPUT BINDING** — the gather that says `x0` IS the embedding of the
    /// statement's `token_ids` (`crate::embed_scatter::verify_embed_gather`).
    ///
    /// It sits BESIDE `x0_open` rather than replacing it. The opening pins the
    /// chain's landing point to a committed matrix; the gather pins that matrix
    /// to a prompt. Keeping both leaves `x0_root` meaningful for an auditor that
    /// wants to pin the activation directly, and costs one Ligero commitment of
    /// `S × d_model` — 0.3 % of a 1B checkpoint's commitment work. `ponytail:`
    /// the opening is strictly redundant once the gather runs, and dropping it
    /// (with `x0_root`) is a pure saving; not done here because it deletes an
    /// auditor-visible field in a pass that is already adding four.
    pub embed_gather: crate::embed_scatter::EmbedGatherProof,
}

impl ModelSoundProof {
    /// Total O(2ⁿ) reveal bytes across the whole model.
    pub fn reveal_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.reveal_bytes()).sum()
    }
}

/// [`exponent_ledger`] over the LIFTED declaration instead of the capture.
///
/// Byte-identical to `exponent_ledger` by construction (`declared_layer_fracs` is
/// the only lift, and every entry below reads the corresponding field), and it is
/// what the auditor-side boundary uses: a `LayerCapture` owns device handles, so
/// a verifier that cannot be handed one still has to be able to build the ledger.
pub fn exponent_ledger_declared(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
) -> crate::scale::ExponentLedger {
    exponent_ledger_declared_at(x0_frac, declared, false)
}

/// [`exponent_ledger_declared`] at a statement version: at 3 the rows
/// `mlp.gate`, `mlp.h_op`, `mlp.out` follow `mlp.h` (spec v1.3.2 10.19 (b)).
pub fn exponent_ledger_declared_at(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    stmt_v3: bool,
) -> crate::scale::ExponentLedger {
    exponent_ledger_declared_v4(x0_frac, declared, stmt_v3, false)
}

/// `F_lo` of form B1: the least block frac, from the declared `h_s = 9 + F -
/// F_lo` (`mlp.h_op_s`, spec 11.3 (e1)) and `F = h_op`.
pub fn b1_f_lo(cap: &DeclaredLayerFracs) -> u32 {
    cap.h_op.saturating_sub(cap.h_s.saturating_sub(crate::committed_cast_lean::K_MIN.unsigned_abs()))
}

/// `h_s` read back from the absorbed `mlp.h_lo` ledger row: `9 + F - F_lo`
/// (`None` on overflow). Differs from `cap.h_s` where `b1_f_lo` saturates.
pub fn h_s_of_ledger(cap: &DeclaredLayerFracs) -> Option<u32> {
    cap.h_op.checked_sub(b1_f_lo(cap))?.checked_add(crate::committed_cast_lean::K_MIN.unsigned_abs())
}

/// [`exponent_ledger_declared_at`] with the version 4 row (spec 11.3 (e1)):
/// `mlp.h_lo` (`F_lo`) right after `mlp.h_op` (`F`). `v4` implies `stmt_v3`.
pub fn exponent_ledger_declared_v4(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    stmt_v3: bool,
    v4: bool,
) -> crate::scale::ExponentLedger {
    assert!(stmt_v3 || !v4, "the version 4 ledger carries the version 3 rows");
    let mut led = crate::scale::ExponentLedger::new();
    led.push("x0", x0_frac);
    for cap in declared {
        led.push("layer.x", cap.x);
        led.push("attn.n1", cap.n1);
        led.push("attn.v_pre", cap.v_pre);
        led.push("attn.rope_out", cap.rope_out);
        led.push("attn.attn", cap.attn);
        // THE REQUANT DOMAIN. Absent row = the `U` domain, so nothing about a
        // `U`-domain transcript moves; present row = the head domain, and its
        // VALUE is the quotient's exponent, which `validate_exponent_rows`
        // recomputes. See [`DeclaredLayerFracs::avn`].
        if let Some(avn) = cap.avn {
            led.push("attn.avn", avn);
        }
        for num in &cap.num {
            led.push("attn.head.num", *num);
        }
        led.push("mlp.xc", cap.xc);
        // `mlp.h` — the WIDE SwiGLU product's own exponent. It is here because the
        // PER-TENSOR OPERAND SCALE (`CODESIGN_ARCHITECTURE.md` §2.2) took its place
        // as the operand-edge cast's DECLARED frac: `CAST_FRAC_TAG` now carries
        // `mlp.h_op`, and `mlp.h` reaches the verifier only inside the prover's
        // capture — the unabsorbed out-of-band path this ledger exists to close.
        //
        // The rationale it replaces ("the ledger carries only the fracs NO cast
        // consumes") was wrong on its own terms even before the scale: `mlp.xc` and
        // `layer.x3` are BOTH cast-consumed and BOTH ledgered, one line above and
        // one line below.
        // WALL #5b — the INPUT operand edge's two exponents. `mlp.normed` is the
        // frac the cast rounds FROM (`rowscale(xc, rf)`), which like `mlp.h`
        // reaches the verifier only through the capture; `mlp.normed_op` is the
        // per-tensor scale, which `CAST_FRAC_TAG` also absorbs but which the
        // out-cast's descale reads out-of-band, so both are ledgered.
        if let Some((frac, op_frac)) = cap.normed_edge {
            led.push("mlp.normed", frac);
            led.push("mlp.normed_op", op_frac);
        }
        led.push("mlp.h", cap.h);
        if stmt_v3 {
            led.push("mlp.gate", cap.gate);
            led.push("mlp.h_op", cap.h_op);
            if v4 {
                led.push("mlp.h_lo", b1_f_lo(cap));
            }
            led.push("mlp.out", cap.out);
        }
        led.push("layer.x3", cap.x3);
    }
    led
}

/// The port's tag for `global/ledger_leaf` (spec v1.3.2 10.19 (a)).
pub const LEAF_LEDGER_TAG: &[u8] = b"zkml/leaf-frac-ledger/v1";

/// p - (2^62 - 1): a wide sum below this cannot wrap and alias a cast VAL.
pub const WIDE_SUM_LIMIT: u128 = (crate::cast_exact_ref::P as u128) - ((1u128 << 62) - 1);

/// Worst wide sum of `terms` (bound, lift) is `sum bound << lift`; true when
/// it stays below [`WIDE_SUM_LIMIT`]. Saturating: an overflow refuses.
pub fn wide_sum_ok(terms: &[(u128, u32)]) -> bool {
    let mut s: u128 = 0;
    for &(b, d) in terms {
        let t = match b.checked_shl(d).filter(|t| t >> d == b) {
            Some(t) => t,
            None => return false,
        };
        s = match s.checked_add(t) {
            Some(v) => v,
            None => return false,
        };
    }
    s < WIDE_SUM_LIMIT
}

/// PROPOSED (not set): registered cap on the V row norm for the av GEMM, in
/// units of 2^-v_frac (flat worst case 448). `None` = no cap registered, the
/// refusal is off. Value only from EVIDENCE O1 honest maxima.
pub const AV_V_NORM_PROPOSED: Option<u64> = None;
/// Softmax row-sum bound D of the form H requant (`dmb` 32, pinned).
pub const AV_D_MAX: u128 = 1u128 << 32;

/// av GEMM worst sum `D * vnorm * 2^avn` is below [`WIDE_SUM_LIMIT`].
pub fn av_sum_ok(avn: u32, vnorm: u64) -> bool {
    wide_sum_ok(&[(AV_D_MAX * vnorm as u128, avn)])
}

/// PROPOSED (not set): per-operand magnitude bits (value < 2^bits at its own
/// frac) for the X3 residual add `x2 + mlp.out`. `None` = refusal off.
pub const X3_OPERAND_BITS_PROPOSED: Option<u32> = None;

/// X3 worst sum with operands `< 2^bits` lifted by `d_a`, `d_b` stays below
/// [`WIDE_SUM_LIMIT`].
pub fn x3_sum_ok(bits: u32, d_a: u32, d_b: u32) -> bool {
    let b = (1u128 << bits.min(63)) - 1;
    wide_sum_ok(&[(b, d_a), (b, d_b)])
}

/// The weight leaf fracs, statement version 3 only (spec v1.3.2 10.19 (a)):
/// per layer `leaf.wq` (per q-head), `leaf.wo`, `leaf.wk` (per kv-group),
/// `leaf.wv`, `leaf.gate`, `leaf.up`, `leaf.down`.
pub fn leaf_frac_ledger(leaves: &[LayerLeafFracs]) -> crate::scale::ExponentLedger {
    let mut led = crate::scale::ExponentLedger::new();
    for lf in leaves {
        for (site, v) in [("leaf.wq", &lf.wq), ("leaf.wo", &lf.wo), ("leaf.wk", &lf.wk), ("leaf.wv", &lf.wv)] {
            for &f in v {
                led.push(site, f);
            }
        }
        led.push("leaf.gate", lf.gate);
        led.push("leaf.up", lf.up);
        led.push("leaf.down", lf.down);
    }
    led
}

/// P1 after the version-2 ledgers: at statement version 3 the leaf ledger.
pub fn absorb_p1_v3_tail(leaves: &[LayerLeafFracs], stmt_v3: bool, t: &mut Transcript) {
    if stmt_v3 {
        leaf_frac_ledger(leaves).absorb_tagged(LEAF_LEDGER_TAG, t);
    }
}

/// **The SiLU leaf ledger** — the one public exponent [`exponent_ledger`] never
/// carried.
///
/// `LayerLeafFracs::silu` is `scale::leaf_frac` of the activation table, and it
/// feeds `mlp.h`'s ANALYTIC frac in [`validate_exponent_rows`] — a row discharged
/// as a bound, so slack in the leaf is slack in the argument. It reached the
/// verifier as an unabsorbed caller parameter.
///
/// It is absorbed separately from the main ledger, not appended to it, for a
/// mechanical reason: `resident::model::train_sound::train_exponent_ledger` wraps
/// [`exponent_ledger`] and the training path has no SiLU leaf of its own to
/// declare. Two framed blocks under the same tag are as unambiguous as one (the
/// framing is length-prefixed and site-tagged), and this way the inference change
/// does not move the training transcript.
///
/// **What this closes** (`archive:verifier-boundary` finding (A), the residual half).
/// The auditor boundary DERIVES the SiLU table from `LayerStatement::silu_format`,
/// and `check_table_spec` refuses a mis-declared format wherever the two public
/// tables differ at a bin the gather actually touched. That is certain at real
/// width (146 of 256 entries differ, and d_ff = 8192 hits essentially every bin)
/// and MEASURED INCOMPLETE at small ones: on the L=1 2q/2kv fixture the gather
/// touches bins {210, 214, 215, 216, 218, 219} and
/// `silu_public_table::<Fp8>` and `::<Bf16>` agree at all six. The two derived
/// tables still have different LEAF EXPONENTS (9 vs 21), so absorbing the leaf
/// makes the format tag bound unconditionally instead of input-dependently.
pub fn silu_leaf_ledger(leaves: &[LayerLeafFracs]) -> crate::scale::ExponentLedger {
    let mut led = crate::scale::ExponentLedger::new();
    for lf in leaves {
        led.push("mlp.silu_leaf", lf.silu);
    }
    led
}

// ---------------------------------------------------------------------------
// NET (2) — VERIFIER-SIDE EXPONENT VALIDATION (`DYADIC_REWORK.md` §2.3).
//
// The ledger above BINDS every declared exponent into the transcript. It does
// not VALIDATE any of them: until this section existed, no `verify_*` in the
// tree called a `scale` combinator, so eight of the ledger's nine entries were
// prover-supplied free parameters that a prover and a verifier could agree on
// while both being wrong. The adversarial review EXECUTED that gap (its R9: a
// 9-frac-too-coarse cast reveal verified, 64/64 elements denoting different real
// numbers).
//
// What follows is the missing half: the verifier RECOMPUTES each derived
// exponent, with the same `scale` combinators the forward's analytics use, from
// leaves it holds independently, and refuses a declaration that differs.
//
// # Which leaves, and how the verifier legitimately holds them
//
// | leaf | how the verifier gets it |
// |---|---|
// | `x0_frac` | the STATEMENT's own input exponent — a verifier argument |
// | `attn_r[l]`, `mlp_rf[l]` | PROOF payload since `BREAK3_RIDERS.md` §2.7 (they were verifier arguments, and before that statement fields) — the row scales the reductions are held to |
// | `frac(Wq/Wk/Wv/Wo)`, `frac(Wup)`, `frac(Wdown)`, `frac(silu_table)` | PUBLIC FORMAT METADATA of the committed weights, supplied by the caller on the `silu_specs` pattern ([`layer_leaf_fracs`]) — never read out of a capture |
// | `RopeConfig` | a public block constant — a verifier argument |
// | the quantized fracs of `n1`, `V`, `x2`, `xc`, `x3` | mechanism (1) of `DYADIC_REWORK.md` §2.1 read off the CAST REVEALS in the proof: `scale::quantized_frac` reads the FORMAT of the revealed `Fp8`/`Bf16` targets, so there is no alias to have, and the reveals are bound to the claim chain (each cast checks its out-claim against the revealed output MLE and emits its in-claim from the revealed wide values) |
//
// # What is EQUALITY and what is a BOUND — and which direction is the attack
//
// Under-declaring (declared **coarser** than the dataflow's exponent) is the
// attack: `v·2^declared` is then a pseudo-random field element and the reveal
// denotes a different real number. Over-declaring is SAFE — the same real value
// with a wider mantissa (`scale::cast_output_is_invariant_under_the_declared_frac`)
// — and self-limiting, because the mantissa cap refuses it eventually. So a
// `declared ≤ analytic` check, which is what §2.3 originally specified, is the
// WRONG DIRECTION for soundness; it bounds fineness, not coarseness. Recorded
// here rather than quietly fixed, because the note claims otherwise.
//
// Most sites are therefore checked by EQUALITY against the recomputed value,
// which leaves no room in either direction. Exactly TWO are the ones the forward
// TIGHTENS — `layer.x3` and `mlp.h` (the operand edge) — and tighten's answer
// depends on the buffer, so each gets the pair of checks that together pin the
// same unique value the prover's `scale::tighten` computes:
//
// (`mlp.out` used to be a third. The `h -> fp8` OPERAND-EDGE cast
// (`CODESIGN_ARCHITECTURE.md` §2.1) promoted it to EQUALITY: with both
// down-GEMM factors on an fp8 FORMAT grid its exponent is `mul(frac(h_op),
// frac(Wdown))` exactly. Net: one site moved from statistical protection to
// structural, and one new tightened site took its place.)
//
//   (a) `declared ≤ analytic`, the verifier's own analytic chain; and
//   (b) the declaration is MAXIMALLY tightened — `min_i trailing_zeros(m_i) == 0`
//       over the revealed mantissas. That is exactly `declared == tighten(...)`:
//       if `declared ≤ analytic` then `m_i(analytic) = m_i(declared)·2^(analytic−declared)`,
//       so `tighten = analytic − min_i tz(m_i(analytic)) = declared − min_i tz(m_i(declared))`.
//
// (a)+(b) reconstruct the prover's deterministic derivation exactly, GIVEN the
// reveal decodes. A reveal that does not — the under-declaration case — is left
// to net (3), the 62-bit mantissa window (`cast::magnitude_in_budget`), which
// bites at `1 − 2^-n` over an `n`-element buffer. This is stated as a residual,
// not papered over: at `layer.x3` alone, coarseness protection is statistical.
// ---------------------------------------------------------------------------

use crate::committed_cast_lean::bf16_alphabet_frac;
use crate::scale::Frac;

/// The PUBLIC leaf exponents of one layer: format metadata of the weights the
/// verifier's commitments pin, plus the public SiLU table's exponent.
///
/// Supplied by the CALLER from the public block constants it handed the forward
/// — the [`crate::resident::mlp::sound::silu_spec_of`] pattern — never read out of
/// a `LayerCapture`. Holding a prover's declared exponent to a prover-supplied
/// leaf would be the A5 forgery with a different noun.
///
/// TRUST BOUNDARY, stated exactly: these are metadata ABOUT the committed
/// weights, not a consequence OF the commitments. Nothing here proves that the
/// polynomial behind `LayerCommitted.wq[h].c` is the field embedding of an fp8
/// tensor whose finest grid is `wq[h]`. That obligation is the same one the
/// weight commitments already carry (and the same one `silu_specs` carries), and
/// it is listed in `archive:soundness` as trusted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerLeafFracs {
    /// Per q-head `frac(Wq_h)` / `frac(Wo_h)`, read off the FP8 FORMAT.
    pub wq: Vec<u32>,
    pub wo: Vec<u32>,
    /// Per kv-group `frac(Wk_g)` / `frac(Wv_g)`.
    pub wk: Vec<u32>,
    pub wv: Vec<u32>,
    /// The MLP gate / up / down projections, read the way the forward reads
    /// them: the mantissa-MINIMISING [`crate::scale::leaf_frac`] over the FIELD
    /// embedding, NOT `quantized_frac` over the fp8 alphabet. The two differ
    /// (fp8's `dyadic()` does not reduce its mantissa to odd, so
    /// `quantized_frac` can be coarser), and mirroring the forward exactly is
    /// the whole point.
    ///
    /// `gate` is NEW (RT45): before the SiLU index became a quantization of the
    /// gate's VALUE, no validated exponent read `frac(Wgate)` at all — which is
    /// the "one scale that reaches no validated exponent" wall #5a's tamper gate
    /// had to record as ACCEPTED. It now feeds the `mlp.gate` EQUALITY row.
    pub gate: u32,
    pub up: u32,
    pub down: u32,
    /// The public SiLU table's exponent (`scale::leaf_frac`).
    pub silu: u32,
}

/// The LM HEAD's wide-exp statement, and the two verifier-held things its
/// exponent is derived FROM — `archive:verifier-boundary` finding #8's inputs.
///
/// `Some` on the training path, `None` on inference (whose head carries no
/// `WideExpConfig` of this shape: its softmax denominators are a
/// `HeadSoftmax`).
#[derive(Clone, Copy)]
pub struct HeadWideExp<'a> {
    /// The DECLARED config. Its CONTENT is already recomputed from it by
    /// `WideExpTables::matches_spec`; this row is about the config itself.
    pub cfg: crate::wide_exp::WideExpConfig,
    /// The CERTIFIED head row scale — `resident::head::backward_sound::certified_rf`
    /// of the head's own d-RMSNorm proof, never a declaration.
    pub rf: &'a [B],
    /// The TIED master's fp8 reveal TARGETS, i.e. `W_unemb`'s own values. The
    /// step already carries this reveal (`TrainStepProof::head_tie`); nothing new
    /// is revealed for this row.
    pub unemb_fp8: &'a [crate::fp8::Fp8],
}

/// `digit_bits` of the LM head's wide-exp — a CONSTANT of
/// `resident::model::train_sound::lm_head_wide_exp`, not a choice.
pub const HEAD_WIDE_EXP_DIGIT_BITS: u32 = 8;
/// `out_frac_bits` of the same. Also a constant of the construction.
pub const HEAD_WIDE_EXP_OUT_FRAC_BITS: u32 = 30;
/// The construction's `num_digits` floor (`span_bits.div_ceil(8).max(4)`).
pub const HEAD_WIDE_EXP_MIN_DIGITS: u32 = 4;
/// …and its ceiling: `lm_head_wide_exp` asserts `span_bits < 62`, so
/// `span_bits.div_ceil(8) <= 8`.
pub const HEAD_WIDE_EXP_MAX_DIGITS: u32 = 8;

/// Which exponent (or public parameter) the verifier refused, and why. Returned
/// rather than logged so a gate can assert on the SITE, not just on `false` —
/// a rejection for the wrong reason is not a passing gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExponentFault {
    /// Arity of a caller-supplied leaf list does not match the dims.
    Arity { layer: usize, what: &'static str },
    /// A declared exponent differs from the one the verifier recomputed.
    Mismatch { layer: usize, site: &'static str, declared: u32, recomputed: u32 },
    /// `layer.x3` exceeds the verifier's analytic bound.
    OverAnalytic { layer: usize, declared: u32, analytic: u32 },
    /// `layer.x3` is not the MAXIMAL tightening of its buffer (see the section
    /// header: this IS the `declared == tighten(..)` check).
    NotTightened { layer: usize, declared: u32, common_trailing_zeros: u32 },
    /// A RoPE table does not match the one `RopeConfig` specifies.
    RopeTable { layer: usize, which: &'static str },
    /// The LM head's [`crate::wide_exp::WideExpConfig`] is not the one its own
    /// exponent chain admits — finding #8's row. `which` names the field.
    HeadWideExp { which: &'static str, declared: u32, derived: u32 },
    /// **The proof's ARM at a bf16 cast site is not the one this verifier
    /// DERIVES.** `derived` is what
    /// [`crate::resident::reduce::committed_cast_discharge`] says for this
    /// reader's own flags, at this site's `n_vars` and target frac; the proof's
    /// shape says the other thing. See [`check_bf16_arm`].
    ArmMismatch { layer: usize, site: &'static str, derived: bool },
    /// **This verifier's PATH does not admit the committed arms at all** —
    /// [`ExponentRows::committed_arms`]. Today that is the TRAINING spine, whose
    /// `mlp.rms_in` row substitutes an ALPHABET frac for the REALIZED one it
    /// cannot read off a commitment. See [`check_bf16_arm`].
    ArmNotAdmitted { layer: usize, site: &'static str },
}

/// VISIBILITY, decided item by item rather than family by family: this,
/// [`revealed_realized_frac`], [`revealed_blocked_operand_frac`] and
/// [`check_tightened`] are `pub` because `zkml_proto`'s training validator and
/// its wall-#6 tamper gate call them across the crate line.
/// [`revealed_common_trailing_zeros`] has NO caller outside this module and
/// stays `pub(crate)` — promoting a family wholesale because four of its five
/// members need it is how an auditor's API grows without anyone deciding it
/// should.
/// None of the five accepts or rejects anything; each is a pure derivation off a
/// reveal the cast argument has already pinned to be TOTAL.
///
/// The revealed target alphabet of a cast reveal — mechanism (1) of
/// `DYADIC_REWORK.md` §2.1 applied to the proof's own reveal.
pub fn revealed_frac<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Frac {
    if p.committed.is_some() {
        return committed_alphabet_frac();
    }
    let out: Vec<T> = p.cast.revealed.iter().map(|(_, _, t)| *t).collect();
    crate::scale::quantized_frac(&out)
}

/// **[`revealed_frac`] WITHOUT A REVEAL** — what the exponent ledger reads at a
/// site the committed discharge served.
///
/// The committed arm publishes no targets, so `quantized_frac` has nothing to
/// read and returned 0 — an EQUALITY row's recomputation coming back 4–9 short
/// of the honest value (MEASURED at the whole-model fixture: 9, 4 at
/// `attn.n1_wide`, 7, 9 at `mlp.normed`), which refused an honest run. That was
/// red team round 14's exposure 3.
///
/// What replaces it is not a derivation off the committed columns and not a
/// declaration: it is **the format's own finest grid**, `-K_MIN = 9`, a public
/// constant of `Fp8`. It is correct for every fp8 buffer without reading one —
/// Design L's alphabet lookup binds every output to a canonical fp8 row, and no
/// fp8 row has an exponent below `K_MIN` — so the prover has strictly LESS
/// freedom here than on the reveal arm, not more.
///
/// # What it costs, and why that direction is the safe one
///
/// The row stops being the buffer's own grid and becomes an upper bound on it,
/// so every downstream frac derived through it is over-declared by up to
/// `9 − true` bits. That is the direction this dataflow already treats as
/// correct and already takes: `resident::model::faithful_inference`'s `rope_out_frac`
/// is ONE shared declaration over the max weight frac across heads, and its own
/// comment says "over-declaring for a group whose Wv is coarser is CORRECT —
/// the same real value with a wider mantissa — it just spends a few bits". The
/// bits it spends come out of `scale::MANTISSA_BITS`, and `magnitude_in_budget`
/// is what refuses a buffer that has spent too many.
///
/// The PROVER's capture derives the same constant at the same sites, from the
/// same `committed_cast_discharge` predicate — see
/// `resident::model::faithful_inference::operand_alphabet_frac`.
pub fn committed_alphabet_frac() -> Frac {
    Frac(-crate::committed_cast_lean::K_MIN as u32)
}

/// [`revealed_frac`]'s REDUCED twin: the frac of the buffer the cast actually
/// PRODUCED, rather than of the alphabet it produced it on
/// ([`crate::scale::realized_frac`] vs [`crate::scale::quantized_frac`]).
///
/// Use this — and only this — where the derived quantity is the frac at which a
/// DOWNSTREAM CONSUMER decodes the cast's output buffer, as opposed to the frac
/// the dataflow's exponent algebra carries forward. The exponent chain wants the
/// alphabet (the format is what the next multiply's analytic bound is stated
/// over); an RMSNorm's `in_frac` wants the realization, because `2·in_frac +
/// n_col` is the scale its integer mean-square is DECODED at, and declaring a
/// frac larger than the buffer's own only buys magnitude bits it cannot spend —
/// in the direction of the field wraparound `RmsNormParams::check_bound_to`
/// exists to refuse.
///
/// Still a pure recomputation off the reveal, and the reveal is TOTAL
/// (`cast::verify*` pins `revealed.len() == 1 << n_vars` before absorbing), so
/// this stays an EQUALITY row: the prover has nothing left to choose.
pub fn revealed_realized_frac<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Frac {
    let out: Vec<T> = p.cast.revealed.iter().map(|(_, _, t)| *t).collect();
    crate::scale::realized_frac(&out)
}

/// [`revealed_frac`] for a PER-BLOCK operand cast (wall #6): the frac of the
/// DESCALED operand ([`crate::cast::blocked_operand_field`]), which is what the
/// down-GEMM multiplied and therefore what `mlp.out`'s exponent is a term of.
///
/// Still a pure recomputation off the reveal — the block scales come from
/// [`crate::scale::block_operand_fracs`] over the revealed magnitudes and the
/// residuals from the targets' own dyadic exponents — so `mlp.out` stays an
/// EQUALITY row rather than becoming a bound.
pub fn revealed_blocked_operand_frac<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
    block: usize,
    tensor_frac: u32,
) -> Frac {
    let mags: Vec<u64> = p.cast.revealed.iter().map(|(_, m, _)| *m).collect();
    let fracs = crate::scale::block_operand_fracs::<T>(&mags, block);
    let q: Vec<T> = p.cast.revealed.iter().map(|(_, _, t)| *t).collect();
    Frac(crate::cast::blocked_operand_frac::<T>(&q, &fracs, block, tensor_frac))
}

/// `min_i trailing_zeros(m_i)` over the NONZERO revealed mantissas — the
/// integer-domain quantity `scale::tighten` minimises. `None` when every
/// revealed mantissa is zero (an all-zero buffer, which `tighten` maps to frac 0).
pub(crate) fn revealed_common_trailing_zeros<T: crate::dyadic::Dyadic>(
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Option<u32> {
    p.cast.revealed.iter().filter(|(_, m, _)| *m != 0).map(|(_, m, _)| m.trailing_zeros()).min()
}

/// MAXIMAL TIGHTENING for a prover-tightened site: the revealed mantissas, which
/// are stated AT THE DECLARED FRAC, must share no factor of two.
///
/// `scale::guard_budget` declares `analytic − min(tz_at_analytic, analytic)`, and
/// dividing every mantissa by that common power leaves none — so at the declared
/// frac the common trailing-zero count is 0. Together with `declared <= analytic`
/// this pins `scale::tighten`'s unique answer from above and below.
///
/// # The floor at zero
///
/// A frac cannot go negative. When the buffer's common trailing-zero count
/// EXCEEDS `analytic`, the honest declaration bottoms out at 0 and the revealed
/// mantissas still carry the surplus, so a bare "`tz` must be 0" rejects an
/// honest proof — measured at layer 1 of the L=2 whole-model gate
/// (`declared 0, common_trailing_zeros 1`), which is how this was found.
///
/// The exemption is safe because 0 is the COARSEST declaration there is, so
/// nothing can be hidden below it. An under-declaration at any other site is a
/// different matter and is not this check's job: it makes the revealed mantissas
/// pseudo-random, `tz == 0` holds anyway, and it falls to net (3)
/// (`cast::magnitude_in_budget`, `1 − 2^-n` over the buffer).
pub fn check_tightened<T: crate::dyadic::Dyadic>(
    layer: usize,
    site: &'static str,
    declared: u32,
    p: &crate::resident::reduce::CastReduceProof<T>,
) -> Result<(), ExponentFault> {
    check_tightened_tz(layer, site, declared, revealed_common_trailing_zeros(p))
}

/// [`check_tightened`] over the trailing-zero count ALREADY REDUCED — the form
/// [`validate_exponent_rows`] uses, because a [`LayerExpProbe`] carries the count
/// and not the reveal it came from. One body; [`check_tightened`] is the wrapper
/// that does the reduction first.
pub fn check_tightened_tz(
    layer: usize,
    site: &'static str,
    declared: u32,
    tz: Option<u32>,
) -> Result<(), ExponentFault> {
    match tz {
        Some(tz) => {
            if tz != 0 && declared != 0 {
                return Err(ExponentFault::NotTightened {
                    layer,
                    declared,
                    common_trailing_zeros: tz,
                });
            }
        }
        // An all-zero buffer: `tighten`/`guard_budget` both return frac 0.
        None => {
            if declared != 0 {
                return Err(ExponentFault::Mismatch { layer, site, declared, recomputed: 0 });
            }
        }
    }
    Ok(())
}

/// Why the shared exponent validator refused — the SUPERSET fault type.
///
/// Both families raise these. [`ExponentFault`] is the inference-visible subset;
/// [`validate_exponents`] maps the three training-only variants onto
/// [`ExponentFault::Arity`] (they are unreachable with the inference row table,
/// and the mapping is fail-closed either way: a rejection stays a rejection).
///
/// Returned rather than folded into a bare `false` so a gate can assert on the
/// SITE: a rejection for the wrong reason is not a passing gate (`archive:soundness`,
/// "TWO FAKE GATES").
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrainExponentFault {
    /// An exponent site. Same shape, same sites, same direction rule for both
    /// families — that is the point of the shared body.
    Exp(ExponentFault),
    /// A public CONSTANT the prover does not get to choose — the causal mask,
    /// `c_scale`, the wide-exp digit tables, a RoPE table. Recomputed from the
    /// public dims / [`RopeConfig`] and compared.
    PublicParam { layer: usize, which: &'static str },
    /// The row scale is not a usable dyadic leaf, so no exponent can be derived
    /// from it.
    RowScale { layer: usize, which: &'static str },
    /// An `RmsNormParams` field that did not survive its EQUALITY derivation.
    ///
    /// T10: `RmsNormParams` used to be absorbed nowhere and validated nowhere,
    /// which is what made T1's field-wraparound decode reachable — a free
    /// `in_frac` is a free `ms_frac` is a `sum_sq` read at a scale where its
    /// integer form aliases. `in_frac` is derived from the frac of the very
    /// buffer the site normalizes, which the validator already tracks.
    RmsParam { layer: usize, which: &'static str, fault: crate::stark::norm::RmsParamFault },
}

impl From<ExponentFault> for TrainExponentFault {
    fn from(e: ExponentFault) -> Self {
        TrainExponentFault::Exp(e)
    }
}

/// One layer's DECLARED exponents, lifted out of the prover's [`LayerCapture`].
///
/// The ONE declaration shape both families' validators consume. It exists so the
/// gates can forge ONE declaration without cloning a capture (which owns
/// device-resident buffers); every field is exactly the value
/// [`exponent_ledger`] binds or the shared validator recomputes, and
/// [`declared_layer_fracs`] is the only way a production path builds it, so a
/// gate that forges a field is forging the real thing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredLayerFracs {
    pub x: u32,
    pub n1: u32,
    pub v_pre: u32,
    pub rope_out: u32,
    pub attn: u32,
    /// THE REQUANT DOMAIN, as an OPTIONAL LEDGER ROW (`REQUANT_REVEAL.md` §8).
    ///
    /// `Some(avn_frac)` iff the block requanted `av` at `S × d_head` instead of
    /// `U = av·Wo` at `S × d_model`. `None` is the `U` domain and pushes no ledger
    /// row at all, so a `U`-domain transcript is byte-identical to one from before
    /// this field existed. [`DeclaredLayerFracs::normed_edge`] is the precedent.
    ///
    /// A bare bool would be the FS-ordering defect this repo keeps re-finding: the
    /// verifier would be HANDED the domain. This is a frac, [`validate_exponent_rows`]
    /// recomputes it, and `attn` is then recomputed OFF it — so both the domain and
    /// its arithmetic consequence are the verifier's own conclusions.
    pub avn: Option<u32>,
    pub num: Vec<u32>,
    pub xc: u32,
    /// The INPUT OPERAND EDGE's declared pair `(normed_frac, normed_op_frac)`
    /// (wall #5b), `None` when the edge is off. `normed_frac` is the frac the
    /// input cast rounds FROM; `normed_op_frac` is the per-tensor scale it states
    /// its fp8 TARGETS at.
    ///
    /// This field is why the two validators are now one. It used to exist only on
    /// the inference side, and the training validator therefore skipped five rows
    /// whenever a training proof carried an edge — MEASURED as accepted, see
    /// [`validate_exponent_rows`]'s "the gap this closed".
    pub normed_edge: Option<(u32, u32)>,
    /// The SiLU lookup's STATEMENT exponent, `mul(frac(operand), frac(Wgate))`.
    pub gate: u32,
    /// The OPERAND EDGE's frac — the wide SwiGLU product `h`'s own exponent,
    /// which the `h_op = fp8(h)` cast rounds FROM (`CODESIGN_ARCHITECTURE.md`
    /// §2.1). Bound by `CAST_FRAC_TAG` inside the cast, so it takes no
    /// exponent-ledger entry; validated here.
    pub h: u32,
    /// The PER-TENSOR OPERAND SCALE (`CODESIGN_ARCHITECTURE.md` §2.2) — the frac
    /// the operand-edge cast states its fp8 TARGETS at, so that `h_op` denotes
    /// `h · 2^(h − h_op)`. Distinct from [`Self::h`], which is the frac the cast
    /// rounds FROM. Validated by an EQUALITY (`scale::operand_frac` of the
    /// reveal's widest magnitude), not by a bound.
    pub h_op: u32,
    /// WALL #6: the BLOCK-DESCALED operand's frac — what the down-GEMM actually
    /// multiplied, and hence a term of `mlp.out`.
    pub h_s: u32,
    /// …and the block width it was descaled at.
    pub h_op_block: usize,
    pub out: u32,
    pub x3: u32,
}

/// WHICH ROWS APPLY — the inference/training difference, expressed as DATA.
///
/// Before this existed the difference was expressed as two ~250-line functions
/// that had already drifted by five rows (see [`validate_exponent_rows`]). A flag
/// that turns a row off is auditable in one line; a row missing from a second
/// copy of the body is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExponentRows {
    /// Recompute the causal mask, `c_scale` and the wide-exp digit tables.
    ///
    /// TRAINING only. The inference forward routes all three through
    /// `verify_attn_half_sound_general` →
    /// `resident::attn::sound::public_params_match_specs`; the training BACKWARD
    /// reads them straight out of the prover's capture, so nothing else
    /// recomputes them there. The RoPE tables are checked on BOTH paths and are
    /// not behind this flag.
    pub attn_public_constants: bool,
    /// Check the two `RmsNormParams` geometry rows (`attn.rms_in`, `mlp.rms_in`).
    ///
    /// TRAINING only, because only the training path HAS an `RmsNormParams`: its
    /// row scales are CERTIFIED off the backward's own d-RMSNorm reveal, where
    /// inference reads `attn_r` / `mlp_rf` off the PROOF (`BREAK3_RIDERS.md`
    /// §2.7) and has no declared geometry to refuse. `crate::rowscale_certify`
    /// closes that gap at inference too, at protocol version 1 — but it is a
    /// per-site sum-check, not a geometry row, so this flag stays training-only.
    pub rms_geometry: bool,
    /// **Does this path admit the committed bf16 arms at all?**
    ///
    /// INFERENCE only. `COMMITTED_CAST_BUILD.md` and
    /// [`crate::cast::committed_bf16_on`] both say "inference only" in prose, and
    /// until 2026-09-16 that was ALL they said: the training spine routes its
    /// forward chain through the same [`crate::resident::layer_sound::verify_layer_sound_general`]
    /// the knob switches, so a training run under `ZKML_COMMITTED_BF16=1` engaged
    /// the arm with nothing to stop it. What it costs there is not symmetric with
    /// inference: the `mlp.rms_in` row is an EQUALITY against the buffer's
    /// REALIZED frac, and on the committed arm there is no reveal to read one off,
    /// so [`validate_exponent_rows`] falls back to the ALPHABET — a different
    /// statement, accepted silently whenever the two fracs happen to coincide.
    /// [`check_bf16_arm`] refuses instead, by name.
    pub committed_arms: bool,
}

impl ExponentRows {
    /// INFERENCE: every derived-exponent row, no public-constant rows (the
    /// forward's own spec check owns those), no RMSNorm geometry rows.
    pub const INFERENCE: ExponentRows =
        ExponentRows { attn_public_constants: false, rms_geometry: true, committed_arms: true };
    /// TRAINING: every row, and NO committed arm (see [`Self::committed_arms`]).
    pub const TRAINING: ExponentRows =
        ExponentRows { attn_public_constants: true, rms_geometry: true, committed_arms: false };
}

/// The row scales the `attn.n1` / `mlp.normed` derivations are stated over, and
/// where they came from.
///
/// INFERENCE hands them in as verifier arguments; TRAINING derives them from the
/// backward's own d-RMSNorm rsqrt certificate (`head::certified_rf`), which is a
/// STRICTLY STRONGER leaf — the one place a training exponent binding beats its
/// inference twin. Either way what reaches the shared body is a `Vec<B>` per
/// layer per site, so the body does not care which.
pub struct RowScales<'a> {
    pub attn: &'a [Vec<B>],
    pub mlp: &'a [Vec<B>],
    /// **THE DECLARED LEAF EXPONENTS**, `committed_rowscale` slot order. `Some`
    /// exactly on the committed row-scale arm, where `attn`/`mlp` are empty and
    /// `scale::leaf_frac` has nothing to read. See
    /// [`ModelSoundProof::rowscale_fracs`].
    pub declared: Option<&'a [u32]>,
}

impl<'a> RowScales<'a> {
    /// The plaintext arm.
    pub fn plain(attn: &'a [Vec<B>], mlp: &'a [Vec<B>]) -> Self {
        RowScales { attn, mlp, declared: None }
    }

    /// `leaf_frac` of one slot, from whichever arm this is. The committed arm's
    /// declaration is RANGE-checked here (`FRAC_DOMAIN_MAX`, the same domain
    /// guard every other ledger exponent passes) and its arity against `2L+1`;
    /// beyond that it is bound the way it always was — by the `attn.n1` /
    /// `mlp.normed` equality rows this value feeds, over a ledger the verifier
    /// absorbs before the first challenge.
    fn frac(&self, slot: usize, plain: &[B]) -> Option<crate::scale::Frac> {
        match self.declared {
            None => crate::scale::leaf_frac(plain),
            Some(d) => {
                if d.len() != crate::committed_rowscale::n_slots(self.attn.len()) {
                    return None;
                }
                let v = *d.get(slot)?;
                (v <= crate::resident::reduce::FRAC_DOMAIN_MAX).then_some(crate::scale::Frac(v))
            }
        }
    }
}

/// NET (2), BOTH FAMILIES. Recompute every derived exponent — and the RoPE tables
/// — from leaves the verifier holds independently, and refuse any declaration
/// that differs.
///
/// This is the ONE body. [`validate_exponents`] (inference) and
/// `resident::model::train_sound::validate_train_exponents` (training) are wrappers
/// that build its inputs and pick its [`ExponentRows`].
///
/// `declared` supplies the prover-supplied values (the same ones
/// [`exponent_ledger`] binds); `forward` supplies the cast reveals the
/// recomputation reads its intermediate FORMATS off; everything else is
/// verifier-held truth. `forward` is in REDUCTION order (last layer first);
/// everything else is in LAYER order.
///
/// # DIRECTION RULE
///
/// Under-declaration (declared COARSER than the dataflow's exponent) is the
/// attack, so every site that can be is checked by EQUALITY. The two
/// prover-TIGHTENED sites (`mlp.h`, `layer.x3`) get `declared <= analytic` plus
/// maximal tightening, which together reconstruct `scale::tighten`'s unique
/// answer.
///
/// # What runs with the forward chain OFF
///
/// `forward == None` is the training path's pre-obligation-5 protocol, kept so
/// the mutation gates can execute the gap it closes, and already documented as a
/// STRICTLY WEAKER protocol. With no forward chain there are no cast reveals, so
/// every FORMAT-derived site has nothing to be derived FROM and is not checked;
/// neither is the `layer.x` chain past layer 0, because its link is the previous
/// layer's `x3` reveal. What still runs: the public-constant rows,
/// `layer.x == x0_frac` at layer 0, `attn.n1`, and the `attn.rms_in` geometry.
///
/// # THE GAP THIS CLOSED (executed, step 3b)
///
/// This body used to exist TWICE, and the copies had drifted by five rows:
/// `mlp.normed`, `mlp.normed_op`, `mlp.gate`, `mlp.h_op_s` and `mlp.h_op_block`
/// were checked by the inference copy and by neither the training one. The
/// divergence was documented as intentional ("the input operand edge is off in
/// training") and NOTHING EXECUTABLE PINNED IT. Measured on the L=2 fixture with
/// the training forward's `input_edge` switched on:
///
/// ```text
///   normed_cast = [Some, Some]   verify_train_step_sound = TRUE
///   (normed_frac, normed_op_frac) = [(14, 6), (14, 6)]
///   validate_train_exponents = Ok(())        <- five rows silently skipped
/// ```
///
/// and with the per-tensor input scale re-declared EIGHT BINADES off the buffer
/// and the cast honestly re-run there — the exact `mlp.h_op` attack, at the input
/// edge — the step is still accepted:
///
/// ```text
///   (normed_frac, normed_op_frac) = [(14, 14), (14, 14)]
///   verify = TRUE     validate = Ok(())
/// ```
///
/// The SAME forgery on the inference path breaks 28 gates, because the
/// `mlp.normed_op` EQUALITY row recomputes `scale::operand_frac` off the reveal's
/// widest magnitude. Training simply did not have the row. Unifying the body is
/// what closes it, and it is closed by CONSTRUCTION rather than by remembering to
/// add a row to a second copy.
/// **WHERE THE LAYER PROOFS COME FROM** — resident, or one at a time off a file.
///
/// The auditor's peak memory used to be the whole proof: `read_proof_file` does
/// `std::fs::read` of the file AND `proof_from_bytes` builds the structs on top
/// of it, so both halves are resident together — measured at 3.65x the `.zkp`
/// (`logs/streamvfy-0828/verify-peak-rss.log`). The layers are `O(L)` of that and
/// the verifier touches ONE at a time, so a source that fetches on demand turns
/// the peak from `O(whole proof)` into `O(one layer)`.
///
/// Two variants and no trait, because there are exactly two producers and there
/// will not be a third: the prover already holds its proof, and the auditor reads
/// a file. `Streamed` is `&dyn Fn` rather than a handle so that
/// `zkml_reduction::proof_wire` owns the file and this module owns none of it.
pub enum LayerSource<'a> {
    Resident(&'a [LayerProof]),
    /// `n` layers, fetched by WIRE index. `None` is a refusal — an unreadable
    /// layer is a rejected proof, never a panic.
    ///
    /// `probes` is the EXPONENT PROBE of each layer, in the same wire index, taken
    /// while the reader was scanning the file. Empty means "not collected" and the
    /// probe is rebuilt by fetching the layer — correct but a whole extra decode
    /// pass; see [`LayerSource::probe`].
    Streamed {
        n: usize,
        fetch: &'a dyn Fn(usize) -> Option<LayerProof>,
        probes: &'a [LayerExpProbe],
    },
}

/// **EVERYTHING [`validate_exponent_rows`] READS OUT OF ONE LAYER PROOF** — about
/// a hundred bytes, where the layer itself is hundreds of megabytes.
///
/// # Why this type exists
///
/// The exponent validator walks the layers in REVERSE wire order (model order),
/// the reduction loop walks them FORWARDS, and the streaming reader's scan walks
/// them forwards a third time because the row-scale tail is written after them. So
/// a streamed auditor decoded every layer three times — MEASURED at 1.52x wall
/// (`logs/streamvfy-0828/verify-peak-rss.log`). The validator's reads are all
/// REDUCTIONS over a cast reveal — a frac, a max magnitude, a trailing-zero count
/// — so the reader can take them during the scan it was already paying for and the
/// validator never needs the layer at all. That is one of the three passes gone.
///
/// # Why there is no second copy to drift
///
/// [`layer_exp_probe`] is the ONLY place that reads these fields off a
/// `LayerProof`, and BOTH arms of [`LayerSource`] go through it: the resident arm
/// calls it on the layer it is holding, the streamed arm calls it during the scan.
/// A field added to the validator and not to the probe does not compile; a field
/// extracted differently in two places cannot happen, because there is one place.
/// `the_streamed_reader_is_identical_to_read_proof_file` pins the two arms produce
/// the same probes for the same file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerExpProbe {
    /// Head arity, checked before anything is derived.
    pub n_heads: usize,
    pub n_kv: usize,
    /// `revealed_frac(attn.n1_cast)` — the fp8 `n1` operand's own grid.
    pub n1_s: Frac,
    /// `revealed_frac(kv[g].v_cast)`, per KV group.
    pub v_s: Vec<Frac>,
    /// `revealed_frac(attn.x2_cast)` — the attention half's bf16 cast output.
    ///
    /// **`None` on the bf16 committed arm** (`ZKML_COMMITTED_BF16`), for this
    /// and the five bf16-sourced fields below: the proof carries no targets to
    /// read, and the probe — which holds a `LayerProof` and no fracs — cannot
    /// compute the FORMAT BOUND that replaces the read
    /// (`committed_cast_lean::bf16_alphabet_frac(site frac)`). `validate_exponent_rows`
    /// has the site frac in hand and substitutes it there. `None` never means
    /// "unknown": a `Some` is a read off a TOTAL reveal, a `None` is the arm.
    pub x2_c: Option<u32>,
    /// `revealed_frac(mlp.mlp.cast)` — the MLP's own `xc` cast output ALPHABET…
    /// `None` when the identity cast was SKIPPED (`resident::mlp::sound::xc_cast_skipped`).
    pub xcq: Option<Frac>,
    /// …and the same reveal's REALIZED frac, which the MLP RMSNorm decodes at.
    pub xc_realized: Option<Frac>,
    pub normed_frac: u32,
    pub normed_op_frac: u32,
    /// `Some` exactly when the proof carries an input operand edge: the widest
    /// revealed magnitude of that cast, and its target alphabet's frac.
    pub normed_edge: Option<(u64, Frac)>,
    /// `Some` exactly on the committed MLP-lookup arm
    /// (`resident::mlp::sound::committed_mlp_lookup_on`): the WIDE gate buffer's
    /// exponent, which that arm's cast reads and which nothing else forces to
    /// agree with the capture's copy. Same trust class as [`Self::h_frac`].
    pub gate_frac: Option<u32>,
    pub h_frac: u32,
    /// `revealed_common_trailing_zeros(mlp.mlp.h_cast)`.
    pub h_tz: Option<u32>,
    /// The widest magnitude `mlp.mlp.h_cast` reveals.
    pub h_max_mag: u64,
    pub h_op_frac: u32,
    pub h_op_block: usize,
    /// `revealed_blocked_operand_frac(h_cast, h_op_block, h_op_frac)`.
    pub h_s: Frac,
    pub out_frac: u32,
    /// `revealed_frac(mlp.out_cast)`; `None` on the bf16 committed arm.
    pub out_c: Option<u32>,
    /// `revealed_common_trailing_zeros(mlp.x3_cast)`. `None` is an ALL-ZERO
    /// buffer (see `check_tightened_tz`), NOT the committed arm — that is
    /// [`Self::x3_committed`], because the two mean opposite things to the row.
    pub x3_tz: Option<u32>,
    /// `layer.x3` took the bf16 committed discharge: no `tz` to read, so the
    /// `layer.x3` row becomes `declared == analytic` — the prover does not
    /// tighten on this arm and has nothing left to choose.
    pub x3_committed: bool,
    /// `revealed_frac(mlp.x3_cast)` and its REALIZED twin — the next layer's input
    /// exponent, and the frac the next RMSNorm decodes at. `None` on the bf16
    /// committed arm.
    pub x3_alphabet: Option<u32>,
    pub x3_realized: Option<u32>,
}

/// `Some(read)` off a TOTAL reveal, `None` on the committed arm — the one rule
/// every bf16-sourced probe field follows. See [`LayerExpProbe::x2_c`].
fn bf16_read<T: crate::dyadic::Dyadic, R>(
    p: &crate::resident::reduce::CastReduceProof<T>,
    read: impl FnOnce(&crate::resident::reduce::CastReduceProof<T>) -> R,
) -> Option<R> {
    if p.committed.is_some() { None } else { Some(read(p)) }
}

/// THE ONE EXTRACTION. See [`LayerExpProbe`].
///
/// Pure — it accepts and rejects nothing. Every derivation here is the same call
/// [`validate_exponent_rows`] used to make inline against the same field, moved
/// one function outwards; the comparisons stayed behind.
pub fn layer_exp_probe(fp: &LayerProof) -> LayerExpProbe {
    let m = &fp.mlp.mlp;
    // Version 4 (11.3): no reveal arm and no port committed cast at the MLP
    // half; the exact casts are in the layer section.
    let v4 = crate::skel::silu_swap_on();
    LayerExpProbe {
        n_heads: fp.attn.heads.len(),
        n_kv: fp.attn.kv.len(),
        // The skeleton's exact cast reveals nothing: take the alphabet's frac,
        // as the committed arm does.
        n1_s: if crate::skel::stages().cast || crate::skel::stages().full {
            committed_alphabet_frac()
        } else {
            revealed_frac(&fp.attn.n1_cast)
        },
        v_s: if crate::skel::stages().full {
            vec![committed_alphabet_frac(); fp.attn.kv.len()]
        } else {
            fp.attn.kv.iter().map(|k| revealed_frac(&k.v_cast)).collect()
        },
        x2_c: if v4 { None } else { bf16_read(&fp.attn.x2_cast, |c| revealed_frac(c).get()) },
        // The identity cast is SKIPPED (not committed) on the bf16 arm, so the
        // marker is the empty reveal, not `committed`.
        xcq: (!v4 && !m.cast.is_skipped()).then(|| revealed_frac(&m.cast)),
        // Unconditional, where the validator computed it only on the training
        // path. One extra linear scan of a reveal the decoder just built, against
        // a whole layer decode saved — and it keeps the probe independent of which
        // row table the caller picked, which is what makes ONE extraction possible.
        xc_realized: (!v4 && !m.cast.is_skipped()).then(|| revealed_realized_frac(&m.cast)),
        normed_frac: m.normed_frac,
        normed_op_frac: m.normed_op_frac,
        // ISSUE #123: on the committed B3 arm the widest magnitude is the
        // EXHIBIT's, which `verify_mlp_half_sound` has tied to `normed` and
        // bounded from above by Design L's empty exception list.
        normed_edge: m.normed_cast.as_ref().map(|nc| {
            let max = match m.normed_exhibit {
                Some((_, _, mg)) => mg,
                None => nc.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0),
            };
            // Version 4: the exact cast reveals nothing; the alphabet's frac.
            (max, if v4 { committed_alphabet_frac() } else { revealed_frac(nc) })
        }),
        gate_frac: m.gate_cast.as_ref().map(|g| g.frac),
        h_frac: m.h_frac,
        // THE THREE `mlp.h` ROWS, ON EITHER ARM. The reveal arm recomputes them
        // off `h_cast.cast.revealed`; the committed arm publishes no targets and
        // no magnitudes, so each is derived from what that arm DOES publish —
        // `HCommittedProof`'s exhibit, its odd witness and its public per-block
        // fracs, every one of which `verify_committed_h` has tied to the committed
        // `h` before this pass runs. Same shape as `revealed_frac`'s own committed
        // arm: a derivation off public data, not a declaration.
        h_tz: if v4 { None } else { match &m.h_committed {
            // `min_i tz(m_i) == 0` is an EXISTENTIAL, so one odd magnitude decides
            // it exactly — no bound, nothing over-stated. Read as the witness's own
            // count rather than forced to 0, so `check_tightened_tz` stays the
            // thing that accepts or rejects and this probe stays pure.
            Some(hc) => Some(hc.odd.3.trailing_zeros()),
            None => revealed_common_trailing_zeros(&m.h_cast),
        } },
        // `operand_frac(max_b mx_b) == max_b operand_frac(mx_b) == tensor_frac` by
        // monotonicity, and `verify_committed_h` has already checked both halves,
        // so the `mlp.h_op` row's recomputation is IMPLIED by the exhibit and this
        // costs nothing.
        h_max_mag: if v4 { 0 } else { match &m.h_committed {
            Some(hc) => hc.exhibit.iter().map(|&(_, _, mg)| mg).max().unwrap_or(0),
            None => m.h_cast.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0),
        } },
        h_op_frac: m.h_op_frac,
        h_op_block: m.h_op_block,
        // Version 4: `h_s` is the declared row, bound by form B1 (`F_lo`).
        h_s: if v4 { Frac(0) } else { match &m.h_committed {
            // THE ONE THAT IS NOT TIGHT. See
            // `resident::mlp::sound::committed_blocked_operand_frac` for why no
            // witness this arm can afford reaches it, and for what the format
            // bound costs (mantissa bits, not model arithmetic).
            Some(hc) => Frac(crate::resident::mlp::sound::committed_blocked_operand_frac(
                &hc.fracs,
                m.h_op_frac,
            )),
            None => revealed_blocked_operand_frac(&m.h_cast, m.h_op_block, m.h_op_frac),
        } },
        out_frac: fp.mlp.out_frac,
        out_c: if v4 { None } else { bf16_read(&fp.mlp.out_cast, |c| revealed_frac(c).get()) },
        x3_tz: if v4 { None } else { revealed_common_trailing_zeros(&fp.mlp.x3_cast) },
        x3_committed: v4 || fp.mlp.x3_cast.committed.is_some(),
        x3_alphabet: if v4 { None } else { bf16_read(&fp.mlp.x3_cast, |c| revealed_frac(c).get()) },
        x3_realized: if v4 { None } else { bf16_read(&fp.mlp.x3_cast, |c| revealed_realized_frac(c).get()) },
    }
}

/// **THE LEDGER DERIVES THE ARM** — `MEMORY: fs-ordering-defect-class`,
/// "anything the verifier is HANDED rather than DERIVES".
///
/// [`layer_exp_probe`] is PURE: every bf16-sourced field is `None` (or, for
/// `x3_committed`, `true`) exactly when the PROOF carries a commitment or a
/// skip, and nothing in it asks whether the reader's own process admits that
/// arm. [`validate_exponent_rows`] then substitutes a format bound
/// (`bf16_alphabet_frac`) for the read it did not get and drops
/// [`check_tightened_tz`] at `layer.x3`. Until this guard existed the whole
/// refusal of a cross-arm proof rested on one `match` arm in
/// [`crate::resident::reduce::verify_cast_reduce_scaled`], which runs AFTER
/// `verify.exponents` — so the ledger, the stage `archive:verifier-boundary` calls
/// the derivation of every declared frac, was a pure echo of the prover's shape.
///
/// This is the same predicate the dispatch uses, at the same four
/// `(n_vars, target_frac)` pairs, read from the SAME places the layer verifier
/// reads them (`resident::layer_sound::verify_layer_mlp_part_general` takes
/// `xc_frac = dc.xc` and `x3_frac = dc.x3`,
/// `resident::attn::sound::verify_attn_half_sound_general` takes
/// `pubp.attn_frac = dc.attn`, and `mlp.out`'s target is
/// `out_cast_fracs(out_frac, shift).1` off the probe's own five fields). It runs
/// BEFORE any bf16 row is read, so a cross-arm proof is refused AT THE LEDGER
/// rather than a few hundred microseconds later.
///
/// Two of the six probe fields are not listed: `xc_realized` and `x3_alphabet` /
/// `x3_realized` are the same `is_skipped()` / `committed.is_some()` expression
/// as their partners, in the one function that builds them, so checking one of
/// each pair checks both.
fn check_bf16_arm(
    layer: usize,
    fp: &LayerExpProbe,
    dc: &DeclaredLayerFracs,
    n_vars: usize,
    committed_arms: bool,
) -> Result<(), ExponentFault> {
    use crate::resident::reduce::{committed_cast_discharge, CastSite};
    // `mlp.out`'s TARGET frac, recomputed exactly as the layer verifier computes
    // the one it hands the dispatch. Off the probe, i.e. off the same proof
    // fields — `mlp.out`, `mlp.h`, `mlp.h_op` and the two `mlp.normed` rows all
    // have EQUALITY rows below, so a prover who moves any of them is refused
    // there as well as here.
    let shift = fp.h_frac as i64 - fp.h_op_frac as i64
        + if fp.normed_edge.is_some() {
            fp.normed_frac as i64 - fp.normed_op_frac as i64
        } else {
            0
        };
    let out_target = crate::resident::mlp::sound::out_cast_fracs(fp.out_frac, shift).1;
    for (site, frac, shape) in [
        ("attn.x2", dc.attn, fp.x2_c.is_none()),
        // The identity cast is SKIPPED, not committed, on this arm
        // (`resident::mlp::sound::xc_cast_skipped`, keyed on the same predicate).
        ("mlp.xc", dc.xc, fp.xcq.is_none()),
        ("mlp.out", out_target, fp.out_c.is_none()),
        ("layer.x3", dc.x3, fp.x3_committed),
    ] {
        let derived =
            committed_cast_discharge::<crate::bf16::Bf16>(CastSite::CommittedEligible, n_vars, frac);
        if derived && !committed_arms {
            return Err(ExponentFault::ArmNotAdmitted { layer, site });
        }
        if derived != shape {
            return Err(ExponentFault::ArmMismatch { layer, site, derived });
        }
    }
    Ok(())
}

/// A layer that is either borrowed from a resident `Vec` or owned because it was
/// just decoded off disk. `Deref` so that every read site is unchanged.
pub enum LayerRef<'a> {
    Borrowed(&'a LayerProof),
    Owned(Box<LayerProof>),
}

impl std::ops::Deref for LayerRef<'_> {
    type Target = LayerProof;
    fn deref(&self) -> &LayerProof {
        match self {
            LayerRef::Borrowed(l) => l,
            LayerRef::Owned(l) => l,
        }
    }
}

impl<'a> LayerSource<'a> {
    pub fn len(&self) -> usize {
        match self {
            LayerSource::Resident(v) => v.len(),
            LayerSource::Streamed { n, .. } => *n,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Layer `i` in WIRE order. `None` for out of range or an undecodable layer.
    pub fn get(&self, i: usize) -> Option<LayerRef<'a>> {
        match self {
            LayerSource::Resident(v) => v.get(i).map(LayerRef::Borrowed),
            LayerSource::Streamed { n, fetch, .. } => {
                if i >= *n {
                    return None;
                }
                fetch(i).map(|l| LayerRef::Owned(Box::new(l)))
            }
        }
    }
    /// [`LayerExpProbe`] of layer `i` in WIRE order — the ONLY thing
    /// [`validate_exponent_rows`] needs off a layer.
    ///
    /// The streamed arm answers from probes the reader took during its scan and
    /// touches no bytes; only a source built WITHOUT them falls back to fetching
    /// the layer, which is the whole extra decode pass this exists to remove.
    pub fn probe(&self, i: usize) -> Option<LayerExpProbe> {
        match self {
            LayerSource::Resident(v) => v.get(i).map(layer_exp_probe),
            LayerSource::Streamed { n, probes, .. } if i < *n && !probes.is_empty() => {
                probes.get(i).cloned()
            }
            LayerSource::Streamed { .. } => self.get(i).map(|l| layer_exp_probe(&l)),
        }
    }
    /// [`Self::probe`], or `Err(block)` for an implausible `mlp.h_op_block`.
    pub fn probe_screened(&self, i: usize) -> Option<Result<LayerExpProbe, usize>> {
        let ok = crate::scale::h_op_block_plausible;
        let screen = |l: &LayerProof| match l.mlp.mlp.h_op_block {
            b if ok(b) => Ok(layer_exp_probe(l)),
            b => Err(b),
        };
        match self {
            LayerSource::Resident(v) => v.get(i).map(screen),
            LayerSource::Streamed { n, probes, .. } if i < *n && !probes.is_empty() => {
                let b = probes.get(i)?.h_op_block;
                Some(if ok(b) { Ok(probes[i].clone()) } else { Err(b) })
            }
            LayerSource::Streamed { .. } => self.get(i).map(|l| screen(&*l)),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn validate_exponent_rows(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    forward: Option<&LayerSource<'_>>,
    scales: RowScales<'_>,
    rms: Option<(&[crate::stark::norm::RmsNormParams], &[crate::stark::norm::RmsNormParams])>,
    // The MODEL HEAD's RMSNorm statement (VERIFIER-BOUNDARY finding #2).
    // `Some` on the training path, `None` on inference (which has no declared
    // head geometry — its `final_rf` is proof payload, finding #4, §2.7).
    // Checked AFTER the layer loop, against the realized frac the loop's last
    // iteration left in `x_realized` — see the `head.rms_in` row at the bottom of
    // the body for why that value IS `x_final`'s.
    head_rms: Option<&crate::stark::norm::RmsNormParams>,
    // The LM HEAD's wide-exp statement (VERIFIER-BOUNDARY finding #8). `Some` on
    // the training path, `None` on inference. Checked after the layer loop,
    // alongside the `head.rms_in` row it shares an input with.
    head_wide: Option<HeadWideExp<'_>>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
    rows: ExponentRows,
) -> Result<(), TrainExponentFault> {
    use crate::resident::attn::sound::{c_scale_spec, wide_exp_tables_spec};
    use crate::scale::{
        NAME_FRAC_OVERFLOW, gather, hadamard, hadamard_checked, mul, mul_checked, rowscale, rowscale_checked, sum,
    };

    let nl = declared.len();
    if constants.len() != nl
        || leaves.len() != nl
        || scales.attn.len() != nl
        || scales.mlp.len() != nl
        || forward.is_some_and(|f| f.len() != nl)
        || rms.is_some_and(|(a, m)| a.len() != nl || m.len() != nl)
    {
        return Err(ExponentFault::Arity { layer: 0, what: "per-layer list length" }.into());
    }
    if adims.n_kv_heads == 0 || adims.n_q_heads == 0 || adims.n_q_heads % adims.n_kv_heads != 0 {
        return Err(ExponentFault::Arity { layer: 0, what: "head counts" }.into());
    }
    let group = adims.n_q_heads / adims.n_kv_heads;

    // The public attention constants, recomputed ONCE (they do not vary by
    // layer) — and, since `RopeConfig::spec`, once per PROCESS per config: the
    // tables and their frac come from a single memoised sweep instead of the
    // three independent ones this function and its out-of-process caller used to
    // run over the same grid.
    let rope_spec = rope_cfg.spec();
    let (rc_spec, rs_spec) = (&rope_spec.cos, &rope_spec.sin);
    let rope_table_frac = rope_spec.frac_bits;
    let cs_spec = c_scale_spec(adims);
    let tbl_spec = wide_exp_tables_spec(adims);

    // The STATEMENT's exponent. For layer 0 this is the verifier's own `x0_frac`;
    // for every later layer it is read off the bf16 FORMAT of the PREVIOUS layer's
    // `x3` cast reveal — which is precisely what the forward does
    // (`quantized_frac(&x3q)`), and it is unaliasable because it reads the target
    // alphabet, not a field magnitude.
    let mut x_frac = x0_frac;
    // The layer input's REALIZED frac, tracked alongside its ALPHABET frac because
    // the two derive different things and are not the same number. See the
    // `attn.rms_in` row, and [`revealed_realized_frac`]. At layer 0 the two
    // coincide by the statement's own definition of `x0_frac`.
    let mut x_realized = x0_frac;

    for l in 0..nl {
        let dc = &declared[l];
        let ac = &constants[l];
        let lf = &leaves[l];
        let pp = |which: &'static str| TrainExponentFault::PublicParam { layer: l, which };
        let mism = |site: &'static str, declared: u32, recomputed: u32| {
            TrainExponentFault::Exp(ExponentFault::Mismatch { layer: l, site, declared, recomputed })
        };

        if lf.wq.len() != adims.n_q_heads
            || lf.wo.len() != adims.n_q_heads
            || lf.wk.len() != adims.n_kv_heads
            || lf.wv.len() != adims.n_kv_heads
        {
            return Err(ExponentFault::Arity { layer: l, what: "leaf frac arity" }.into());
        }
        if dc.num.len() != adims.n_q_heads {
            return Err(ExponentFault::Arity { layer: l, what: "capture head arity" }.into());
        }
        if l == 0 {
            validate_declared_leaf_invariants(leaves, None, active_weight_fracs())?;
        }

        // --- the public CONSTANTS ---------------------------------------------
        // The RoPE tables are a public function of `RopeConfig` and are checked on
        // BOTH paths. The mask / `c_scale` / digit tables are behind
        // `attn_public_constants` because the inference forward already routes
        // them through `public_params_match_specs` and the training backward does
        // not route them through anything.
        if ac.rope_c != rc_spec.as_slice() {
            return Err(pp("rope_cos"));
        }
        if ac.rope_s != rs_spec.as_slice() {
            return Err(pp("rope_sin"));
        }
        if rows.attn_public_constants {
            if ac.c_scale != cs_spec {
                return Err(pp("c_scale"));
            }
            if ac.tables.cfg != tbl_spec.cfg
                || ac.tables.int_tables != tbl_spec.int_tables
                || ac.tables.tables != tbl_spec.tables
            {
                return Err(pp("wide_exp_tables"));
            }
        }

        // --- attn.n1 = rowscale(x, frac(r)) -----------------------------------
        let r_frac = scales
            .frac(crate::committed_rowscale::slot_attn(l), &scales.attn[l])
            .ok_or(TrainExponentFault::RowScale { layer: l, which: "attn" })?;

        // --- layer.x ----------------------------------------------------------
        // The chain's carried exponent. With the chain OFF there is no `x3` reveal
        // to carry it forward, so only layer 0's link to the statement's own
        // `x0_frac` is checkable.
        let chain_on = forward.is_some();
        if (chain_on || l == 0) && dc.x != x_frac {
            return Err(mism("layer.x", dc.x, x_frac));
        }
        let x_here = if chain_on { x_frac } else { dc.x };
        let x_realized_here = if chain_on { x_realized } else { dc.x };

        let n1_rec =
            rowscale_checked(Frac(x_here), r_frac).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.n1, u32::MAX))?.get();
        if dc.n1 != n1_rec {
            return Err(mism("attn.n1", dc.n1, n1_rec));
        }

        // --- attn.rms_in — the T10 EQUALITY, and T1's missing link -------------
        //
        // The attention RMSNorm normalizes `x` itself, so its `in_frac` IS the
        // frac of `x`, which this validator already tracks. Deriving it by
        // equality is what removes the prover's `in_frac` from the statement:
        // with it free a prover picks an `ms_frac` at which the TRUE,
        // sum-check-bound `sum_sq` decodes to a field-wraparound ALIAS, and
        // `check_rsqrt_approx` certifies an `r` for the alias. MEASURED at 16
        // rows: every row accepted, row 0's scale moved 3046x.
        //
        // WHICH frac of `x` — ALPHABET or REALIZED? The REALIZED one: what the
        // RMSNorm decodes at `2·in_frac + n_col` is the buffer, not the format it
        // was cast onto. The two agree only when the data carries no spare factor
        // of two; when `x` is all-even the realized frac is one LESS and an
        // entirely honest step was REFUSED. Relaxing to `declared <= alphabet`
        // would have restored liveness and handed back the attack.
        if let Some((attn_rms, _)) = rms {
            attn_rms[l]
                .check_geometry_bound_to(adims.n_model_vars, x_realized_here)
                .map_err(|fault| TrainExponentFault::RmsParam { layer: l, which: "attn", fault })?;
        }

        let Some(fwd) = forward else { continue };
        // reduction order -> layer order. RANDOM ACCESS, not a walk: this loop runs
        // BACKWARDS through the wire order. Everything it reads off a layer is a
        // hundred bytes of REDUCTIONS ([`LayerExpProbe`]), so a streamed source
        // answers from the scan it already paid for instead of re-decoding
        // hundreds of megabytes here.
        let fp = match fwd.probe_screened(nl - 1 - l) {
            Some(Ok(fp)) => fp,
            // Refused before the probe divides by the block (scale.rs assert).
            Some(Err(b)) => {
                let b = u32::try_from(b).unwrap_or(u32::MAX);
                return Err(mism(crate::scale::H_OP_BLOCK_REFUSAL, dc.h_op_block as u32, b));
            }
            None => {
                return Err(ExponentFault::Arity { layer: l, what: "forward proof layer" }.into());
            }
        };
        if fp.n_heads != adims.n_q_heads || fp.n_kv != adims.n_kv_heads {
            return Err(ExponentFault::Arity { layer: l, what: "forward proof head arity" }.into());
        }
        // THE ARM, DERIVED — before a single bf16-sourced row is read off the
        // probe. See [`check_bf16_arm`].
        // Version 4 has no port bf16 arm: the exact casts are in the section.
        let v4 = crate::skel::silu_swap_on();
        if !v4 {
            check_bf16_arm(l, &fp, dc, adims.n_s_vars + adims.n_model_vars, rows.committed_arms)?;
        }

        // The fp8 `n1` operand's own grid, off the n1 cast reveal's FORMAT.
        let n1_s = fp.n1_s;

        // --- attn.rope_out = mul(n1_s, max(frac(Wq), frac(Wk))) + table --------
        let w_s_max = lf.wk.iter().chain(&lf.wq).copied().max().unwrap_or(0);
        let rope_rec = mul_checked(n1_s, Frac(w_s_max))
            .and_then(|m| m.get().checked_add(rope_table_frac))
            .ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.rope_out, u32::MAX))?;
        if dc.rope_out != rope_rec {
            return Err(mism("attn.rope_out", dc.rope_out, rope_rec));
        }

        // --- attn.v_pre = mul(n1_s, max_g frac(Wv_g)) --------------------------
        let v_pre_rec = mul_checked(n1_s, Frac(lf.wv.iter().copied().max().unwrap_or(0)))
            .ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.v_pre, u32::MAX))?
            .get();
        if dc.v_pre != v_pre_rec {
            return Err(mism("attn.v_pre", dc.v_pre, v_pre_rec));
        }

        // --- attn.head.num[h] = frac(V_g) + frac(Wo_h) -------------------------
        // (The `WideExpConfig`-class hole the rework left open: the verifier read
        // `num_fracs`'s LENGTH and nothing else.) `V_g`'s grid comes off the
        // per-group V cast reveal's FORMAT.
        //
        // THE REQUANT DOMAIN forks this row. What the requant CONSUMES is
        // `frac(V_g) + frac(Wo_h)` in the `U` domain and just `frac(V_g)` in the
        // head domain (where the `Wo` GEMM has not happened yet). `u_rec` — the
        // `U`-domain product either way — is what both `attn.attn` and `attn.avn`
        // are built from, so the two domains round the SAME quantity.
        let v_s: &[Frac] = &fp.v_s;
        let mut u_rec = x_here;
        let mut wo_max = 0u32;
        let head_decl = dc.avn.is_some() && active_weight_fracs().is_declared();
        for h in 0..adims.n_q_heads {
            let v_h = v_s[h / group].get();
            let u_h = v_h.checked_add(lf.wo[h]).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.num[h], u32::MAX))?;
            let num_rec = if dc.avn.is_some() { v_h } else { u_h };
            if dc.num[h] != num_rec {
                return Err(mism("attn.head.num", dc.num[h], num_rec));
            }
            u_rec = u_rec.max(if head_decl { v_h } else { u_h });
            wo_max = wo_max.max(lf.wo[h]);
        }

        // --- attn.avn / attn.attn ----------------------------------------------
        //
        // `U` domain:    attn = max(x, max_h num[h]).
        // HEAD domain:   avn  = max(x, max_h (frac(V) + frac(Wo_h))) + REQUANT_HEAD_EXTRA_FRAC
        //                attn = avn + max_h frac(Wo_h)
        //
        // The second line is the one that pays for the lever: `attn_h` is now
        // `av_norm·Wo_h`, so the shared exponent the residual bf16 cast rounds
        // from carries `Wo`'s frac on TOP of the requant's output frac instead of
        // absorbing it. Both are EQUALITIES off verifier-held leaves (`v_cast`'s
        // format and the caller's `lf.wo`), so neither is a prover parameter.
        let attn_rec = match dc.avn {
            None => u_rec,
            Some(avn) => {
                let avn_rec = u_rec + crate::stark::requant_ext::REQUANT_HEAD_EXTRA_FRAC;
                if avn != avn_rec {
                    return Err(mism("attn.avn", avn, avn_rec));
                }
                if avn > crate::stark::requant_ext::MAX_OUT_FRAC {
                    return Err(mism("attn.avn", avn, crate::stark::requant_ext::MAX_OUT_FRAC));
                }
                if let Some(n) = AV_V_NORM_PROPOSED {
                    if !av_sum_ok(avn, n) {
                        return Err(mism("attn.avn.cap", avn, 0));
                    }
                }
                avn.checked_add(wo_max).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.attn, u32::MAX))?
            }
        };
        if dc.attn != attn_rec {
            return Err(mism("attn.attn", dc.attn, attn_rec));
        }

        // --- mlp.xc = quantized_frac(x2) ---------------------------------------
        // `x2` is the attention half's bf16 CAST OUTPUT, so its exponent is read
        // off the format of that cast's revealed targets — or, on the bf16
        // committed arm, off the FORMAT BOUND the lookup certifies:
        // `bf16_alphabet_frac(attn_rec)`, `attn_rec` being the frac that cast's
        // targets are stated at and the row above has just pinned. The same
        // shape as `committed_alphabet_frac` on the fp8 sites (an upper bound,
        // spent in mantissa bits), and the prover's capture takes the same
        // constant from the same predicate (`ledger_bf16_frac`).
        let xc_rec = fp.x2_c.unwrap_or_else(|| bf16_alphabet_frac(attn_rec));
        if dc.xc != xc_rec {
            return Err(mism("mlp.xc", dc.xc, xc_rec));
        }

        // The MLP's own xc cast output — the SAME tensor as `x2` (the cast is the
        // identity), so where that cast was skipped its alphabet IS `x2`'s.
        let xcq = fp.xcq.unwrap_or(Frac(xc_rec));

        // --- mlp.rms_in — the same EQUALITY at the MLP site --------------------
        // The MLP RMSNorm normalizes the QUANTIZED `x2`. `xcq` is that buffer's
        // target ALPHABET (a FORMAT read, unaliasable) and is the right input to
        // the exponent ALGEBRA — but it is not the frac the RMSNorm decodes at.
        // That is the buffer's REALIZED frac, read off the very same total reveal.
        // (Training-only. "The committed arms are inference-only" was a PREMISE
        // until 2026-09-16 — this `unwrap_or` silently substituted the ALPHABET
        // for the realized frac on any training run whose process had the knobs
        // set. `check_bf16_arm` now refuses that shape by name before this row
        // is reached (`ExponentRows::committed_arms`), so the fallback is
        // unreachable on this path rather than merely unintended.)
        if let Some((_, mlp_rms)) = rms {
            let xc_realized = fp.xc_realized.unwrap_or(xcq);
            debug_assert!(
                xc_realized.get() <= xcq.get(),
                "the realized frac of a buffer can never exceed its alphabet's"
            );
            mlp_rms[l]
                .check_geometry_bound_to(adims.n_model_vars, xc_realized.get())
                .map_err(|fault| TrainExponentFault::RmsParam { layer: l, which: "mlp", fault })?;
        }

        let rf_frac = scales
            .frac(crate::committed_rowscale::slot_mlp(l), &scales.mlp[l])
            .ok_or(TrainExponentFault::RowScale { layer: l, which: "mlp" })?;
        let normed = rowscale(xcq, rf_frac);

        // --- mlp.normed / mlp.normed_op (THE INPUT OPERAND EDGE, wall #5b) -----
        //
        // Two EQUALITY rows, the strongest shape available, and neither leaves a
        // residual to net (3):
        //
        //  * `mlp.normed` — the frac the cast rounds FROM. Unlike `mlp.h` this is
        //    NOT a tightened analytic: `normed = xc·rf` is a product of two exact
        //    dyadics, so `rowscale(frac(xc), frac(rf))` IS the exponent and there
        //    is nothing to tighten.
        //  * `mlp.normed_op` — the per-tensor scale, recomputed exactly as
        //    `mlp.h_op` is: `scale::operand_frac` of the widest magnitude the cast
        //    reveal itself carries.
        //
        // The pair also pins `σ = normed − normed_op`, which is what the SiLU
        // spec's `gate_shift` and the escape-hatch cast's descale both consume —
        // so neither of those is a free prover parameter either.
        //
        // THE PROOF, NOT THE FLAG, DECIDES whether these rows run. That is the
        // whole fix: the training validator used to skip them unconditionally on
        // the premise that a training proof never carries an edge, and a training
        // proof that DID carry one was accepted with the five rows unchecked.
        let operand_f = match fp.normed_edge {
            Some((max_mag, nc_alphabet)) => {
                if fp.normed_frac != normed.get() {
                    return Err(mism("mlp.normed", fp.normed_frac, normed.get()));
                }
                let op_rec = crate::scale::operand_frac::<Fp8>(max_mag);
                if fp.normed_op_frac != op_rec {
                    return Err(mism("mlp.normed_op", fp.normed_op_frac, op_rec));
                }
                // The capture's copy must be the proof's — the ledger and the
                // out-cast's descale read the capture, the reduction reads the
                // proof, and nothing else forces the two to agree.
                //
                // RT45 (minor): this used to report BOTH halves of the cross-check
                // as `mism("mlp.normed", ..)`, so an `op_frac` drift came back as a
                // `mlp.normed` Mismatch whose two numbers were EQUAL. The site and
                // the pair now name the half that actually disagrees.
                match dc.normed_edge {
                    Some((f, of)) if f == fp.normed_frac && of == fp.normed_op_frac => {}
                    Some((f, _)) if f != fp.normed_frac => {
                        return Err(mism("mlp.normed", f, fp.normed_frac))
                    }
                    Some((_, of)) => return Err(mism("mlp.normed_op", of, fp.normed_op_frac)),
                    None => {
                        return Err(ExponentFault::Arity {
                            layer: l,
                            what: "proof carries an input operand edge the capture does not",
                        }
                        .into())
                    }
                }
                // `up`'s exponent is then a FORMAT read of the fp8 operand — the
                // structural cap that makes the MLP chain depth-invariant.
                nc_alphabet
            }
            None => {
                if dc.normed_edge.is_some() {
                    return Err(ExponentFault::Arity {
                        layer: l,
                        what: "capture carries an input operand edge the proof does not",
                    }
                    .into());
                }
                normed
            }
        };

        // --- mlp.gate = mul(frac(operand), frac(Wgate)) — an EQUALITY ----------
        //
        // The SiLU lookup bins the gate's real VALUE (`silu_index`), and a field
        // element does not denote a real number without its denominator, so this
        // exponent is a STATEMENT parameter of the nonlinearity — the same trust
        // class as `σ`, and pinned the same way. Both factors are already-pinned
        // publics: `operand_f` is the FORMAT read of the fp8 input operand (or
        // `rowscale(xc, rf)` with the edge off) and `lf.gate` is the caller's own
        // leaf metadata. `up_f` below is the identical product off the identical
        // operand, which is why this row costs nothing new to state.
        let gate_rec = mul_checked(operand_f, Frac(lf.gate)).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.gate, u32::MAX))?.get();
        if dc.gate != gate_rec {
            return Err(mism("mlp.gate", dc.gate, gate_rec));
        }
        // …and on the COMMITTED MLP-LOOKUP arm the PROOF carries its own copy,
        // because that arm's gate cast decodes the wide buffer at it and declares
        // its fp8 targets at `gate_frac + σ`. Held to the same recomputation, for
        // the same reason the `mlp.h` row below cross-checks `dc.h` against
        // `fp.h_frac`: the reduction reads the proof, the ledger reads the
        // capture, and nothing else forces the two to agree. A prover who moves
        // this by `+k` and re-runs its cast rounds a rescaled pre-activation
        // through the SAME public table — a different nonlinearity, proven
        // correctly.
        if let Some(gf) = fp.gate_frac {
            if gf != gate_rec {
                return Err(mism("mlp.gate", gf, gate_rec));
            }
        }

        // --- mlp.h (THE OPERAND EDGE) ------------------------------------------
        // `CODESIGN_ARCHITECTURE.md` §2.1: the down-GEMM's left operand is
        // `h_op = fp8(h)`, so the frac that cast rounds FROM — the wide SwiGLU
        // product's own exponent — is a derived site this validator must pin.
        //
        // It takes the `layer.x3` two-part treatment, because the forward TIGHTENS
        // it off the analytic and tighten's answer depends on the buffer:
        //   (a) `declared <= analytic`, the verifier's own chain
        //         xc(format) -> normed(*rf) -> up(*Wup) -> h(⊙silu)
        //   (b) MAXIMAL tightening over the revealed mantissas.
        // Under-declaration is the attack direction and (b) is what closes it.
        let up_f = mul_checked(operand_f, Frac(lf.up)).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.h, u32::MAX))?;
        let h_analytic =
            hadamard_checked(gather(Frac(lf.silu)), up_f).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.h, u32::MAX))?;
        if crate::skel::h_analytic_on() {
            // Rule L6' (spec 10.18 (c0)): EQUALITY, no tightening row.
            if fp.h_frac != h_analytic.get() {
                return Err(mism("mlp.h", fp.h_frac, h_analytic.get()));
            }
        } else {
            if fp.h_frac > h_analytic.get() {
                return Err(ExponentFault::OverAnalytic {
                    layer: l,
                    declared: fp.h_frac,
                    analytic: h_analytic.get(),
                }
                .into());
            }
            check_tightened_tz(l, "mlp.h", fp.h_frac, fp.h_tz)?;
        }
        // The capture's copy must be the proof's — the reduction reads
        // `proof.h_frac`, and nothing else forces the two to agree.
        if dc.h != fp.h_frac {
            return Err(mism("mlp.h", dc.h, fp.h_frac));
        }

        // --- mlp.h_op (THE PER-TENSOR OPERAND SCALE) — an EQUALITY -------------
        // `CODESIGN_ARCHITECTURE.md` §2.2. The operand-edge cast states its fp8
        // TARGETS at `h_op_frac`, not at `h_frac`, so `h_op` denotes `h · 2^s` with
        // `s = h_frac − h_op_frac`. That scale is a free prover parameter unless
        // the verifier RECOMPUTES it — and it can, exactly, because
        // `scale::operand_frac` is a function of ONE integer the reveal already
        // carries: the widest revealed magnitude.
        //
        // A prover that picks `h_op_frac := honest + 8` and RE-RUNS its cast at
        // that scale ships a proof that is internally SELF-CONSISTENT. What it buys
        // is a quantizer running eight binades off the buffer: ~12.5 % of the
        // nonzero operand FLUSHED TO ZERO, i.e. a different forward, proven
        // correctly.
        // Version 4: F is the declared row, bound by form B1 (11.3 (e1)).
        let h_op_rec = if v4 { fp.h_op_frac } else { crate::scale::operand_frac::<Fp8>(fp.h_max_mag) };
        if fp.h_op_frac != h_op_rec {
            return Err(mism("mlp.h_op", fp.h_op_frac, h_op_rec));
        }
        if dc.h_op != fp.h_op_frac {
            return Err(mism("mlp.h_op", dc.h_op, fp.h_op_frac));
        }

        // --- mlp.out (an EQUALITY since the operand edge) ----------------------
        // BOTH factors of the down-GEMM are fp8 tensors on a FORMAT grid, so
        // `out = Σ_dff h_op·Wdown` is exactly dyadic at `frac(h_op) + frac(Wdown)`:
        // `mul` is exact, there is nothing to tighten, and the verifier reads
        // `frac(h_op)` off the operand-edge cast reveal's TARGET ALPHABET
        // (mechanism (1): a FORMAT read, unaliasable) rather than off a magnitude.
        //
        // WALL #6: `frac(h_op)` is no longer the flat fp8 `9` a FORMAT read of the
        // targets gives — the operand is the BLOCK-DESCALED re-embedding, whose
        // frac carries the spread of the per-block scales. Recomputed off the same
        // reveal, so the row is still an EQUALITY.
        //
        // `h_op_block` is held to `scale::operand_block(n)` inside
        // `verify_mlp_half_sound_general`; the capture's copy is cross-checked here.
        let h_s = if v4 { Frac(h_s_of_ledger(dc).unwrap_or(u32::MAX)) } else { fp.h_s };
        if dc.h_s != h_s.get() {
            return Err(mism("mlp.h_op_s", dc.h_s, h_s.get()));
        }
        if dc.h_op_block != fp.h_op_block {
            return Err(mism("mlp.h_op_block", dc.h_op_block as u32, fp.h_op_block as u32));
        }
        let out_rec = mul_checked(h_s, Frac(lf.down)).ok_or_else(|| mism(NAME_FRAC_OVERFLOW, dc.out, u32::MAX))?.get();
        if dc.out != out_rec {
            return Err(mism("mlp.out", dc.out, out_rec));
        }
        // The proof's own copy of the frac must be the capture's — the reduction
        // reads `proof.out_frac`, the ledger and this validator read the capture's,
        // and nothing else forces them to agree.
        if fp.out_frac != dc.out {
            return Err(mism("mlp.out", fp.out_frac, dc.out));
        }

        // --- layer.x3 ----------------------------------------------------------
        // `x3 = x2 + out_c` at the COMMON (max) scale. Since the escape hatch
        // landed, BOTH addends are bf16 cast OUTPUTS, so both exponents are read
        // off a FORMAT and the analytic bound is exact rather than an
        // over-estimate.
        // On the bf16 committed arm `out_c` is the format bound at the cast's
        // TARGET frac, which is `out_cast_fracs`' second output — recomputed here
        // from the same three ledger-validated exponents the layer verifier
        // feeds it (`resident::layer_sound::verify_layer_mlp_part_general`).
        let out_c_rec = fp.out_c.unwrap_or_else(|| {
            let shift = fp.h_frac as i64 - fp.h_op_frac as i64
                + if fp.normed_edge.is_some() {
                    fp.normed_frac as i64 - fp.normed_op_frac as i64
                } else {
                    0
                };
            bf16_alphabet_frac(crate::resident::mlp::sound::out_cast_fracs(fp.out_frac, shift).1)
        });
        let x3_analytic = sum(Frac(xc_rec), Frac(out_c_rec)).get();
        if let Some(bits) = X3_OPERAND_BITS_PROPOSED {
            let top = xc_rec.max(out_c_rec);
            if !x3_sum_ok(bits, top - xc_rec, top - out_c_rec) {
                return Err(mism("layer.x3.cap", top, 0));
            }
        }
        if dc.x3 > x3_analytic {
            return Err(ExponentFault::OverAnalytic {
                layer: l,
                declared: dc.x3,
                analytic: x3_analytic,
            }
            .into());
        }
        if fp.x3_committed {
            // (b') NO TIGHTENING on the committed arm: there is no reveal to read
            // `tz` off, so the declaration is pinned to the analytic bound
            // instead — an EQUALITY with nothing for the prover to choose. What
            // it costs is the tightening: `x3_wide` is stated at up to `tz` more
            // mantissa bits than its own grid needs, and nothing downstream
            // reads `dc.x3` except this cast (the next layer reads the cast
            // OUTPUT's alphabet, below).
            if dc.x3 != x3_analytic {
                return Err(mism("layer.x3", dc.x3, x3_analytic));
            }
        } else {
            // (b) MAXIMAL tightening == `declared == scale::tighten(x3_wide, analytic)`.
            check_tightened_tz(l, "layer.x3", dc.x3, fp.x3_tz)?;
        }

        // The next layer's input exponent is this layer's bf16 cast OUTPUT format
        // …and, for its RMSNorm row alone, that cast's REALIZED output frac. Two
        // derivations off one reveal because they answer two questions: the
        // dataflow multiplies at the alphabet, the RMSNorm decodes the buffer.
        // On the committed arm both are the format bound at `dc.x3`, the frac
        // the cast's targets are stated at.
        x_frac = fp.x3_alphabet.unwrap_or_else(|| bf16_alphabet_frac(dc.x3));
        x_realized = fp.x3_realized.unwrap_or(x_frac);
    }

    // --- head.rms_in — T10's EQUALITY at the ONE site it had never reached ----
    //
    // VERIFIER-BOUNDARY finding #2. `head_rms` reached the verifier absorbed by
    // nothing and validated by nothing but `n_col`
    // (`resident/head/backward_sound.rs`'s `pubp.rms.n_col != nm`), while its
    // `r_frac` drives the FORWARD row-scale operand through `certified_rf`. The
    // recorded reason for leaving it open was that "there is no cast reveal for
    // `x_final` to reduce, so the equality needs the head's own exponent chain".
    //
    // THE CHAIN IS THE LOOP'S OWN TAIL. The head normalizes `x_final`, and
    // `x_final` IS the last layer's `x3` — the prover computes both from the same
    // `cur` buffer (`resident::model::train_sound::derive_row_scales`: `head_rms =
    // rms_site(&cur, ..)` immediately followed by `let x_final = cur`). So the
    // right-hand side is the value the loop above has already derived and, until
    // now, dropped on the floor at its last iteration: the REALIZED frac of the
    // last layer's `x3` cast reveal. Same reveal, same `revealed_realized_frac`,
    // same equality as the `attn.rms_in` and `mlp.rms_in` rows — and REALIZED
    // rather than alphabet for the reason stated at `attn.rms_in`: what the
    // RMSNorm decodes at `2·in_frac + n_col` is the buffer, not the format.
    //
    // EXECUTED, before the row existed (L=1 2q/2kv fixture, honest head_rms
    // `{n_col: 2, in_frac: 9, r_frac: 5, eps_magnitude: 1, accuracy_bits: 0}`):
    //
    // ```text
    //   in_frac 9 -> 10   verify_train_step_sound = TRUE
    //   in_frac 9 -> 17   verify_train_step_sound = TRUE      (+8 binades)
    //   eps_magnitude 1 -> 0  verify_train_step_sound = TRUE
    // ```
    //
    // and `validate_train_exponents` returned `Ok(())` for every one of the
    // twelve perturbations probed, including `n_col+1` and `r_frac±1` (those two
    // are refused downstream, by the head unit's arity check and by
    // `rowscale_reduce` respectively — but nothing here objected). Over-declaring
    // `in_frac` raises `ms_frac = 2·in_frac + n_col`, so the SAME revealed
    // `sum_sq` decodes to a mean-square `2^(2Δ)` too small and `check_rsqrt_approx`
    // certifies the row scale against a quantity that is not `x_final`'s — the T1
    // attack, at the head. Note the direction: UNDER-declaring is refused here and
    // OVER-declaring was free, which is why this is an EQUALITY and not a bound in
    // either direction.
    //
    // Only with the forward chain on: with `forward == None` there is no `x3`
    // reveal, `x_realized` is still `x0_frac`, and there is nothing to state the
    // equality against. That is the same scoping every FORMAT-derived row here
    // has, and it is the strictly weaker pre-obligation-5 protocol.
    if let (Some(hr), true, true) = (head_rms, rows.rms_geometry, forward.is_some()) {
        hr.check_geometry_bound_to(adims.n_model_vars, x_realized).map_err(|fault| {
            TrainExponentFault::RmsParam { layer: nl, which: "head", fault }
        })?;
    }

    // --- head.wide_exp — VERIFIER-BOUNDARY finding #8 -------------------------
    //
    // `TrainStepPublic::head_tables` is held to `WideExpTables::matches_spec`,
    // which recomputes the table CONTENT *from* `cfg`. Nothing recomputed `cfg`.
    // The per-layer ATTENTION tables have no such gap (`wide_exp_tables_spec`
    // derives theirs from `dims`); the head's is DATA-derived — `frac_bits` is
    // the LOGITS' own realized frac and `num_digits` their span — so there was
    // said to be nothing in the statement to state it against.
    //
    // EXECUTED before this row existed (`train-soundchain` 8a733ae, ported here
    // as `Forge::head_frac`): over-declaring `frac_bits` by +1/+2/+4 produces an
    // internally consistent step that VERIFIES; `Σexp` moves 2.5e-10…8.4e-10
    // relative and `grad_logits` is BIT-IDENTICAL, so no exploit follows and the
    // finding is a MISSING DERIVATION rather than a live forgery. Under-declaring
    // is already refused, by the PROVER (`decompose_exact_dyadic` fails).
    //
    // THE DERIVATION. `logits = nf · W_unemb`, and every factor is verifier-held:
    //
    //   frac(x_final) = head_rms.in_frac         — the `head.rms_in` row above
    //                                              already derives it by EQUALITY
    //                                              against the last `x3` reveal
    //   frac(rf)      = scale::leaf_frac(rf)     — of the CERTIFIED row scale
    //                                              (`certified_rf`), not a
    //                                              declaration
    //   frac(W_unemb) = scale::realized_frac     — of the tied master's fp8 reveal
    //                                              TARGETS, which the step already
    //                                              carries (`head_tie`)
    //
    // so every logit is an exact dyadic at `in_frac + leaf(rf) + frac(W_unemb)`
    // and the minimal one the prover may declare cannot exceed it. A BOUND, not
    // an equality, and deliberately: the sum can cancel trailing bits, so the
    // realized frac of the PRODUCT can be lower than the sum of the factors'.
    // Pinning it exactly would need a reveal of the logits themselves — which is
    // a new reveal on the largest tensor in the step, and a privacy cost. What
    // this closes is the direction that was open: UP, without limit.
    //
    // The other three fields are cheaper than that and were open for no reason:
    // `digit_bits` and `out_frac_bits` are CONSTANTS of `lm_head_wide_exp` and are
    // equalities, and `num_digits` is `span_bits.div_ceil(8).max(4)` with
    // `span_bits < 62` asserted by the construction, hence `4..=8`.
    //
    // ORDERING, stated rather than assumed: this row reads `head_tie.revealed`
    // BEFORE `cast::verify*` has pinned its length, exactly as the `attn.rms_in`
    // / `mlp.rms_in` / `head.rms_in` rows read their cast reveals. Padding the
    // reveal can only RAISE the derived frac — and is refused by the cast
    // verifier's own length pin later in the same `verify_inner`, which returns
    // `None` just the same.
    if let Some(hw) = head_wide {
        let bad = |which: &'static str, declared: u32, derived: u32| {
            TrainExponentFault::Exp(ExponentFault::HeadWideExp { which, declared, derived })
        };
        if hw.cfg.digit_bits != HEAD_WIDE_EXP_DIGIT_BITS {
            return Err(bad("digit_bits", hw.cfg.digit_bits, HEAD_WIDE_EXP_DIGIT_BITS));
        }
        if hw.cfg.out_frac_bits != HEAD_WIDE_EXP_OUT_FRAC_BITS {
            return Err(bad("out_frac_bits", hw.cfg.out_frac_bits, HEAD_WIDE_EXP_OUT_FRAC_BITS));
        }
        if hw.cfg.num_digits < HEAD_WIDE_EXP_MIN_DIGITS {
            return Err(bad("num_digits", hw.cfg.num_digits, HEAD_WIDE_EXP_MIN_DIGITS));
        }
        if hw.cfg.num_digits > HEAD_WIDE_EXP_MAX_DIGITS {
            return Err(bad("num_digits", hw.cfg.num_digits, HEAD_WIDE_EXP_MAX_DIGITS));
        }
        // Only with the head's own RMSNorm statement DERIVED: `in_frac` is the
        // left factor, and with `forward == None` there is nothing to have
        // derived it against. Same scoping as `head.rms_in`.
        if let (Some(hr), true) = (head_rms, forward.is_some()) {
            let r = crate::scale::leaf_frac(hw.rf).ok_or_else(|| {
                TrainExponentFault::Exp(ExponentFault::HeadWideExp {
                    which: "row_scale_leaf",
                    declared: hw.cfg.frac_bits,
                    derived: 0,
                })
            })?;
            let w = crate::scale::realized_frac::<crate::fp8::Fp8>(hw.unemb_fp8);
            let analytic = mul(rowscale(Frac(hr.in_frac), r), w).get();
            if hw.cfg.frac_bits > analytic {
                return Err(bad("frac_bits", hw.cfg.frac_bits, analytic));
            }
        }
    }
    Ok(())
}

/// [`validate_exponents`] over the LIFTED declaration + constants, i.e. without
/// requiring a `LayerCapture`. `validate_exponents` is this with the lift applied.
#[allow(clippy::too_many_arguments)]
pub fn validate_exponents_declared(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    proof: &ModelSoundProof,
    layers: &LayerSource<'_>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), ExponentFault> {
    if declared.len() != layers.len() || constants.len() != declared.len() {
        return Err(ExponentFault::Arity { layer: 0, what: "per-layer list length" });
    }
    validate_exponent_rows(
        x0_frac,
        declared,
        constants,
        Some(layers),
        // §2.7: the row scales are PROOF payload now, not statement fields and not
        // caller arguments. `RowScales` stays a parameter of the shared body
        // because the TRAINING wrapper supplies its own certified pair there.
        RowScales {
            attn: &proof.attn_r,
            mlp: &proof.mlp_rf,
            // The committed arm's one declared value. `None` off the arm, so the
            // plaintext path reads `leaf_frac` of the vector exactly as before.
            declared: (!proof.rowscale_fracs.is_empty()).then_some(&proof.rowscale_fracs),
        },
        None,
        // INFERENCE has no declared head geometry: its final row scale arrives as
        // `ModelSoundProof::final_rf` (finding #4, and §2.7 for why it is there
        // rather than in the statement), not as an `RmsNormParams`. Nothing to
        // derive, so nothing to state.
        None,
        // …and no head `WideExpConfig` either: the inference head has no softmax
        // at all (the attention halves' denominators are DERIVED per head from
        // the wide-exp deltas — `BREAK3_RIDERS.md` rider 2).
        None,
        leaves,
        rope_cfg,
        adims,
        ExponentRows::INFERENCE,
    )
    .map_err(|e| match e {
        TrainExponentFault::Exp(x) => x,
        TrainExponentFault::RowScale { layer, which: "attn" } => {
            ExponentFault::Arity { layer, what: "attn row scale is not a dyadic leaf" }
        }
        TrainExponentFault::RowScale { layer, .. } => {
            ExponentFault::Arity { layer, what: "mlp row scale is not a dyadic leaf" }
        }
        TrainExponentFault::PublicParam { layer, which } => {
            ExponentFault::RopeTable { layer, which: if which == "rope_cos" { "cos" } else { "sin" } }
        }
        // Unreachable with `ExponentRows::INFERENCE` (`rms` is `None`), and
        // fail-closed if it ever becomes reachable.
        TrainExponentFault::RmsParam { layer, .. } => {
            ExponentFault::Arity { layer, what: "rmsnorm geometry" }
        }
    })
}

/// Everything the whole-model verifier reads about ONE layer, with every prover
/// handle removed.
///
/// The point of the type is what it CANNOT hold: no `LigeroProverState`, no
/// `DeviceResident`, no `LayerCapture`, no `MlpHalfWitness`. It is the in-crate
/// shadow of `zkml_verifier::sound_inference::LayerStatement` — the boundary type
/// carries the same content as plain integers, and `crate::verifier_boundary`
/// converts one into the other.
pub struct LayerVerifyView<'a> {
    pub wq: &'a [LigeroCommitment],
    pub wo: &'a [LigeroCommitment],
    pub wk: &'a [LigeroCommitment],
    pub wv: &'a [LigeroCommitment],
    pub gate: &'a LigeroCommitment,
    pub up: &'a LigeroCommitment,
    pub down: &'a LigeroCommitment,
    pub declared: DeclaredLayerFracs,
    pub constants: AttnConstantsRef<'a>,
    pub table: &'a crate::lookup::Table<B>,
}

/// The ONE body of the whole-model sound inference verifier.
///
/// [`verify_model_sound`] is this with the prover's `committed` / `caps` lifted
/// on the way in; `crate::verifier_boundary::verify_sound_inference` is this
/// reached from a handle-free statement. Two entry points, one reduction — so the
/// boundary cannot drift from the in-process path (the defect class
/// `verifier_twin_pins` exists to catch).
#[allow(clippy::too_many_arguments)]
/// Option (c) inputs of layer `l`'s `mlp.h`: `h_an` is that layer's own
/// validated ledger row, never another layer's.
fn option_c_h_in(declared: &[&DeclaredLayerFracs], l: usize, ldims: LayerDims) -> crate::skel::full::MlpHIn {
    let n = ldims.n_s_vars + ldims.n_ff_vars;
    crate::skel::full::MlpHIn {
        h_an: declared[l].h,
        n_vars: n,
        n_c: crate::scale::operand_block(1usize << n).trailing_zeros(),
        hfracs: Vec::new(),
    }
}

/// The version-4 MLP-half inputs of one layer from its validated ledger row:
/// `x2 = attn`, `normed`, `gate` (+ sigma), `out_cast_fracs`, `x3`, and form B1
/// at `mlp.h` with `F = mlp.h_op`, `F_lo = 9 + F - mlp.h_op_s` (11.3 (e1)).
fn v4_mlp_half_in(
    dc: &DeclaredLayerFracs,
    ldims: LayerDims,
) -> Option<(crate::skel::v4sites::MlpHalfIn, crate::skel::full::MlpHB1In)> {
    let (nf, nop) = dc.normed_edge?;
    let sigma = nf.checked_sub(nop)?;
    let shift = dc.h as i64 - dc.h_op as i64 + sigma as i64;
    let mh = crate::skel::v4sites::MlpHalfIn {
        n_ff: ldims.n_ff_vars,
        x2: dc.attn,
        normed: (nf, nop),
        gate: (dc.gate, dc.gate.checked_add(sigma)?),
        out: crate::resident::mlp::sound::out_cast_fracs(dc.out, shift),
        x3: dc.x3,
    };
    let f_lo = dc.h_op.checked_add(zkml_verifier::fasr_next::OPERAND_F)?.checked_sub(dc.h_s)?;
    let b1 = crate::skel::full::MlpHB1In {
        h_an: dc.h,
        n_vars: ldims.n_s_vars + ldims.n_ff_vars,
        n_c: dc.h_op_block.checked_ilog2()?,
        f_lo,
        f: dc.h_op,
    };
    Some((mh, b1))
}

/// P2 of the full-layer path (V-M2): for each layer `l = 0 .. L-1` in order,
/// the statement inputs from validated ledger row `l` and the public dims,
/// `D_b` from section entry `l`, a new chain `C_l` seeded from `t`, then `t`
/// absorbs `C_l`; all before the head.
fn skel_full_p2(
    views: &[LayerVerifyView<'_>],
    adims: crate::resident::attn::sound::AttnHalfDims,
    ldims: LayerDims,
    attn_r: &[Vec<B>],
    final_rf: &[B],
    mlp_rf: &[Vec<B>],
    t: &mut Transcript,
) -> bool {
    if crate::skel::full::check_installed(views.len()).is_none() || attn_r.len() != views.len() {
        return false;
    }
    // Version 4: `BR14` is the first P2 event.
    if crate::skel::v4port::active() && crate::skel::v4drv::absorb_br14(t).is_none() {
        return false;
    }
    // Version 4, open profile (E-14): `RS14` right after `BR14`, before `C_0`
    // is seeded; the verifier builds it itself from the proof's plaintext
    // fields and the statement's shape.
    if crate::skel::v4port::active() && crate::skel::v4drv::absorb_rs14(t, final_rf, attn_r, mlp_rf).is_none() {
        return false;
    }
    let ns = adims.n_s_vars;
    let declared: Vec<&DeclaredLayerFracs> = views.iter().map(|v| &v.declared).collect();
    for (l, (lc, r)) in views.iter().zip(attn_r).enumerate() {
        let dc = &lc.declared;
        let pubp = crate::resident::attn::sound::public_params_from_parts(
            lc.constants, adims, r, dc.x, dc.n1, dc.v_pre, dc.attn, dc.avn, dc.rope_out, &dc.num,
        );
        let Some(max_d) = crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &pubp.tables.cfg)
            .and_then(|m| u64::try_from(m).ok())
        else {
            return false;
        };
        let Ok(layer) = u16::try_from(l) else { return false };
        let fi = crate::skel::full::FullIn {
            layer,
            ns,
            nm: adims.n_model_vars,
            nd: adims.n_dim_vars,
            n_q: adims.n_q_heads,
            n_kv: adims.n_kv_heads,
            n1_frac: pubp.n1_frac,
            rope_out_frac: pubp.rope_out_frac,
            v_pre_frac: pubp.v_pre_frac,
            out_frac: pubp.avn.unwrap_or(pubp.attn_frac),
            order: if pubp.avn.is_some() {
                zkml_verifier::fasr_next::REQ_ORDER_AVN
            } else {
                zkml_verifier::fasr_next::REQ_ORDER_NONE
            },
            num_fracs: pubp.num_fracs.to_vec(),
            cfg: pubp.tables.cfg,
            max_d,
            denoms: Vec::new(),
            // Option (c): `hfracs` come from the layer's section in `v_p2`.
            mlph: crate::skel::option_c_on().then(|| option_c_h_in(&declared, l, ldims)),
            mlp_half: None,
            h_b1: None,
        };
        let mut fi = fi;
        if crate::skel::silu_swap_on() {
            // Version 4: the 5 MLP-half sites and form B1 at mlp.h, from the
            // validated ledger row of this layer (11.3 (c), (e1)).
            let Some((mh, b1)) = v4_mlp_half_in(dc, ldims) else { return false };
            fi.mlp_half = Some(mh);
            fi.h_b1 = Some(b1);
        }
        if crate::skel::full::v_p2(fi, t).is_none() {
            return false;
        }
    }
    true
}

pub fn verify_model_sound_views(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    views: &[LayerVerifyView<'_>],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    // The layers, resident or streamed off the file. `proof.layers` is IGNORED —
    // the streamed reader leaves it empty on purpose, so reading it here would
    // silently verify a zero-layer model.
    layers: &LayerSource<'_>,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    // **`HidingPolicy::ACTIVATIONS`, off the STATEMENT** (issue #99). Threaded
    // to every attention half on `AttnPublic::hide_activations`; with
    // `private_run` it decides the fused wide-exp element column's pad width,
    // and `verify_ext` refuses a mismatch in either direction.
    hide_acts: bool,
) -> bool {
    if silu_specs.len() != views.len() {
        return false;
    }
    // The OUTERMOST residue label, so every unkeyed nanosecond inside
    // `verify.total` lands in SOME row of the region report rather than nowhere.
    // The per-half `vrf.attn.*` / `vrf.mlp.*` regions nest inside it (innermost
    // wins), so what is left on THIS row is the model-level glue: exponent
    // validation, the head, the `x0` opening and the embedding gather.
    let _rg = crate::profile::region("vrf.model");
    // §2.7: the three row-scale vectors are read off the PROOF. Their arity
    // against `views` is checked here — it used to be `SoundInferenceStatement`'s
    // `shape_ok`, which pinned `attn_r`/`mlp_rf` per layer against `1 << n_s_vars`
    // and `final_rf` against the same. Both halves of that pin survive: the
    // per-layer COUNT is here, and the per-vector LENGTH is checked at the site
    // that consumes it (`verify_resident_head_sound`'s `rf.len() != s`,
    // `rowscale_reduce`'s own operand build), which is where it always was for the
    // in-process path.
    if proof.attn_r.len() != views.len() || proof.mlp_rf.len() != views.len() {
        return false;
    }
    let (final_rf, attn_r, mlp_rf) =
        (proof.final_rf.as_slice(), proof.attn_r.as_slice(), proof.mlp_rf.as_slice());
    // Version 4: the row-scale protocol version is the statement's; an
    // environment value that differs is refused by name, before any event.
    if crate::skel::v4port::active() {
        if let Err(name) = crate::rowscale_certify::v4_cert_env_check() {
            eprintln!("[V4] REFUSED: {name}");
            return false;
        }
    }
    // Version 4: the head counts of the private claim schedule (T-O3).
    if crate::skel::v4port::active() && crate::skel::v4drv::installed() {
        crate::skel::v4drv::set_heads(adims.n_q_heads, adims.n_kv_heads);
    }
    // Version 4 (E-14 (6)): the profile and shape screen of the plaintext row
    // scales, before any event of this body.
    if crate::skel::v4port::active()
        && crate::skel::v4drv::installed()
        && crate::skel::v4drv::check_row_scales(final_rf, attn_r, mlp_rf).is_none()
    {
        return false;
    }
    // ---- THE COMMITTED ROW-SCALE ARM (`ZKML_COMMITTED_ROWSCALE`) ------------
    //
    // **THE ARM IS DERIVED, NOT READ.** Same discipline as `check_bf16_arm`: the
    // verifier decides which arm it speaks from its OWN flag and refuses a proof
    // whose shape disagrees, in both directions and by name. A verifier that
    // took the arm from `proof.rowscale_root.is_some()` would let a prover pick
    // the weaker protocol.
    let rowscale_on = crate::committed_rowscale::committed_rowscale_on();
    // Version 4: both committed arms are the statement's (policy 0x07), never
    // a flag's: a flag that differs is refused by name.
    if crate::skel::v4port::active()
        && (rowscale_on != x0_c.hide
            || crate::committed_logit_row::committed_logit_row_on() != w_unemb_c.hide
            || x0_c.hide != w_unemb_c.hide)
    {
        eprintln!("[V4] REFUSED: the committed row-scale and logit-row arms differ from the statement's policy");
        return false;
    }
    let n_slot_vars = crate::committed_rowscale::n_slot_vars(views.len());
    let rowscale_c = match (rowscale_on, proof.rowscale_root) {
        (false, None) => {
            // Off the arm every committed field must be absent, or a v18 proof
            // could smuggle unchecked bytes past a v18 verifier.
            if proof.rowscale_batch.is_some()
                || proof.rowscale_open.is_some()
                || proof.rowscale_range.is_some()
                || !proof.rowscale_fracs.is_empty()
            {
                return false;
            }
            None
        }
        (true, Some(root)) => {
            // …and ON the arm the PLAINTEXT must be gone. This is the line the
            // whole flag exists for: `private-prompt.md` §A row 3's channel has
            // nothing left to read.
            // C1a (M-X81 a, CC-47): at RS_LINK_OFF_BYTE the layer scales are in clear
            // (filled), final_rf stays committed; at every other byte all stay empty.
            let rs_clear = crate::resident::reduce::masked_port::rs_link_off_part_f(
                crate::resident::reduce::masked_port::statement_byte(),
            );
            // Z2-A1: at 0xF5 the clear scales are part 5; off CLEAR_AT_C1B they are refused by name.
            if rs_clear && !crate::resident::reduce::masked_port::c1b_check(crate::resident::reduce::masked_port::ClearPart::RowscaleLinkOff, "row scales") {
                return false;
            }
            let layers_ok = if rs_clear {
                attn_r.iter().all(|v| !v.is_empty()) && mlp_rf.iter().all(|v| !v.is_empty())
            } else {
                attn_r.iter().all(|v| v.is_empty()) && mlp_rf.iter().all(|v| v.is_empty())
            };
            if !final_rf.is_empty()
                || !layers_ok
                || proof.rowscale_batch.is_none()
                || proof.rowscale_open.is_none()
                || proof.rowscale_range.is_none()
                || proof.rowscale_fracs.len() != crate::committed_rowscale::n_slots(views.len())
            {
                return false;
            }
            // the first read of the declared exponents: a value outside the domain
            // is a refusal by name, never the pow2 assert of RowScaleRef::push
            if !crate::committed_rowscale::rowscale_fracs_in_domain(&proof.rowscale_fracs) {
                crate::skel::v4port::named::<()>(crate::skel::v4port::NAME_ROWSCALE_FRAC);
                return false;
            }
            if !crate::skel::v4port::root_ok("row scales", &root) {
                return false;
            }
            // HIDING IS DERIVED FROM THE STATEMENT, via the `x0` commitment this
            // auditor was already handed: the row scales are a function of the
            // PROMPT, so they hide exactly when `x0` does (`HidingPolicy::X0`).
            // Nothing is read off the environment and nothing off the wire, so
            // the auditor derives the pad width. Version 4: its own zero root.
            if crate::skel::v4port::active() {
                Some(crate::skel::v4port::stand_in(x0_c.hide))
            } else {
                Some(LigeroCommitment::with_hiding(root, x0_c.hide))
            }
        }
        _ => return false,
    };
    if let (true, Some(c)) = (crate::skel::v4port::active(), rowscale_c.as_ref()) {
        let n = crate::committed_rowscale::n_pad_vars(hdims.n_s_vars + n_slot_vars, pcs.queries, c.hide);
        if crate::skel::v4drv::pad_check(crate::skel::v4port::Joined::RowScale, n).is_none() {
            return false;
        }
    }
    let rowscale_sink: std::cell::RefCell<Vec<EvalClaim<E>>> = std::cell::RefCell::new(Vec::new());
    let rowscale = rowscale_c.as_ref().map(|c| crate::committed_rowscale::RowScaleRef {
        c,
        // ARITY PINNED by the arm screen above: `2L+1` entries, and the domain of
        // each by `RowScales::frac`'s `FRAC_DOMAIN_MAX`.
        fracs: &proof.rowscale_fracs,
        n_row_vars: hdims.n_s_vars,
        n_slot_vars,
        // DERIVED from the shape, `T` and the hiding bit the statement already
        // fixed — never read off the proof. See `committed_rowscale::n_pad_vars`.
        n_pad_vars: crate::committed_rowscale::n_pad_vars(
            hdims.n_s_vars + n_slot_vars,
            pcs.queries,
            c.hide,
        ),
        slot: crate::committed_rowscale::SLOT_FINAL,
        sink: &rowscale_sink,
    });
    // NET (2) — DYADIC_REWORK.md §2.3's "checked by the verifier against the
    // analytic bound", which was specified and NOT implemented. Runs FIRST, so a
    // declaration the dataflow does not produce is refused structurally, before
    // any arithmetic. See `validate_exponents` for which leaves the trust reduces
    // to and which single site is a bound rather than an equality.
    let declared: Vec<DeclaredLayerFracs> = views.iter().map(|v| v.declared.clone()).collect();
    let constants: Vec<AttnConstantsRef<'_>> = views.iter().map(|v| v.constants).collect();
    // PARENT KEY, not a leaf (`verify.` is not in `profile::ALL_LEAF_PREFIXES`).
    // It BRACKETS `vfy.spill_decode`: with an empty `probes` slice this call
    // re-fetches every layer to rebuild its `LayerExpProbe`, so the leaf accrues
    // here as well as in the reduction loop below — see
    // `docs/analysis/verify-leaves.md` §4.
    if let Err(e) = crate::profile::timed("verify.exponents", || {
        validate_exponents_declared(
            x0_frac, &declared, &constants, proof, layers, leaves, rope_cfg, adims,
        )?;
        validate_declared_leaf_invariants(leaves, Some(tok.w_unemb_frac), active_weight_fracs())
    }) {
        if crate::runtime::flag("ZKML_EXP_TRACE") {
            eprintln!("[EXPFAULT] {e:?}");
        }
        return false;
    }
    // E-26 R1 door 1 (INT/errata_v147_open.txt:4345): after validate_exponent_rows,
    // before the first squeeze on t; Site::Statement, 0 transcript events.
    if zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= zkml_verifier::fasr_next::STMT_V4
        && declared.iter().any(|d| d.avn.is_none())
    {
        if crate::runtime::flag("ZKML_EXP_TRACE") {
            eprintln!("[EXPFAULT] requant in the U domain at statement version 4");
        }
        crate::fasr_next::site::reject::<()>(crate::fasr_next::site::Site::Statement);
        return false;
    }
    // DYADIC REWORK §2.3: the verifier absorbs the ledger IT will use, at the same
    // point in the transcript as the prover. Disagreement about ANY public
    // exponent therefore diverges the challenge stream before the first sum-check,
    // rather than relying on a downstream arithmetic check to notice.
    // Version 4: `MR14` follows `SB14` and comes before P1 (11.1).
    if crate::skel::v4port::active() && crate::skel::v4drv::absorb_mr14(t).is_none() {
        return false;
    }
    let stmt_v3 = crate::stmt_v13::port_stmt_v3();
    exponent_ledger_declared_v4(
        x0_frac,
        &declared,
        stmt_v3,
        zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4,
    )
    .absorb(t);
    // The verifier's copy. In process `leaves` is the caller's public metadata;
    // out of process `verifier_boundary::verify_sound_inference` DERIVES
    // `leaves[l].silu` from `LayerStatement::silu_format`, so a mis-declared
    // nonlinearity diverges the challenge stream here rather than depending on
    // whether the two public tables differ at a bin the gather touched.
    silu_leaf_ledger(leaves).absorb(t);
    absorb_p1_v3_tail(leaves, stmt_v3, t);
    // CANONICAL SEED ORDER: `x0`, THE EMBEDDING TABLE, the unembedding, then the
    // layers. It must match `prove_model_sound`'s vector and
    // `SoundInferenceStatement::roots` exactly; the FS fingerprint gate is what
    // holds all three together.
    let mut roots: Vec<&LigeroCommitment> = vec![x0_c, tok.w_embed_c, w_unemb_c];
    for lc in views {
        for w in lc.wq.iter().chain(lc.wo).chain(lc.wk).chain(lc.wv) {
            roots.push(w);
        }
        roots.push(lc.gate);
        roots.push(lc.up);
        roots.push(lc.down);
    }
    // Version 4: the head seed holds the dims only; no port root (11.1).
    if crate::skel::v4port::active() {
        roots.clear();
    }
    // The head's `in_frac` (`BREAK3_RIDERS.md` §2.3): `x_final` IS the last
    // layer's `x3`, and `declared` has just been validated ROW BY ROW by
    // `validate_exponents_declared` — including the `head.rms_in` row, which
    // exists for exactly this identification. So the head's row-scale
    // certificate reads an exponent this verifier DERIVED from a validated
    // ledger, not one it was handed alongside the proof.
    let x_final_frac = declared.last().map_or(x0_frac, |d| d.x3);
    // The full-layer path: P2 of the new arguments before the head (spec 2.5).
    if crate::skel::stages().full && (leaves.is_empty() || leaves.len() != views.len()) {
        eprintln!("[SKEL] full layer refused: the leaf frac ledger is empty or has the wrong length");
        return false;
    }
    crate::skel::v4port::absorb_br14(t);
    if let Err(why) = crate::skel::v4port::absorb_rs14(t, views.len(), 1usize << adims.n_s_vars, final_rf, attn_r, mlp_rf) {
        eprintln!("[V4] REFUSED: {}: {why}", crate::skel::v4v::NAME_RS_SHAPE);
        return false;
    }
    if crate::skel::stages().full && !skel_full_p2(views, adims, ldims, attn_r, final_rf, mlp_rf, t) {
        return false;
    }
    // TV M1 (design full,c2p,bwd): the backward section, after every P2
    if crate::skel::stages().full
        && crate::skel::v4port::active()
        && crate::skel::v4drv::installed()
    {
        let final_rf_frac = proof.rowscale_fracs.get(crate::committed_rowscale::SLOT_FINAL).copied();
        crate::skel::v4drv::set_final_rf_frac(final_rf_frac);
        crate::skel::v4drv::set_final_normed_frac(final_rf_frac.and_then(|f| x_final_frac.checked_add(f)));
        crate::skel::v4drv::set_layer_operand_fracs(declared.iter().zip(leaves).map(|(layer, leaf)| {
            let normed_shift = layer.normed_edge.map_or(0, |(from, to)| from as i32 - to as i32);
            let h_shift = layer.h as i32 - layer.h_op as i32 + normed_shift;
            let same_frac = |fracs: &[u32]| fracs.first().copied()
                .filter(|first| fracs.iter().all(|f| f == first));
            let dgrad_weights = same_frac(&leaf.wq).zip(same_frac(&leaf.wk))
                .zip(same_frac(&leaf.wv).zip(same_frac(&leaf.wo)))
                .map(|((q, k), (v, o))| [q, k, v, o, leaf.gate, leaf.up, leaf.down]);
            crate::skel::v4drv::LayerOperandFracs {
                normed_edge: layer.normed_edge, up_weight: leaf.up, h_shift, dgrad_weights,
                h_s: layer.h_s, avn: layer.avn,
            }
        }).collect());
        if crate::skel::v4drv::bwd_section(t).is_none() {
            return false;
        }
    }
    // Debug check only: the same slices RS14 was built from; not a second defence.
    debug_assert!(
        !crate::skel::v4port::active()
            || !crate::skel::v4drv::installed()
            || crate::skel::v4drv::check_rs14_operands(final_rf, attn_r, mlp_rf).is_some()
    );
    if crate::skel::stages().full {
        crate::skel::full::mark_head();
    }
    #[cfg(feature = "field_k3")]
    if let Err(why) = crate::tv::b3_ce_numerators::scope::absorb_pending_roots(t) {
        eprintln!("[V4] REFUSED: {why}");
        return false;
    }
    let head = crate::profile::timed("verify.head", || {
        verify_resident_head_sound(
            pcs, hdims, &roots, w_unemb_c, final_rf, rowscale, x_final_frac, tok.w_unemb_frac,
            // The private arm absorbs NOTHING here, not even the domain tag —
            // see `absorb_token_ids`.
            tok.ids.unwrap_or(&[]),
            tok.out, logits_value,
            &proof.head, t,
        )
    });
    let mut claim = match head {
        Some((_point, c)) => {
            #[cfg(feature = "field_k3")]
            {
                use crate::tv::b3_ce_numerators::scope::finish_pending;
                let frac = crate::resident::head::sound::logit_frac(x_final_frac, tok.w_unemb_frac)
                    .zip(proof.rowscale_fracs.get(crate::committed_rowscale::SLOT_FINAL))
                    .and_then(|(logit, &rf)| logit.checked_add(rf));
                if let Err(why) = finish_pending(t, &_point, logits_value, frac) {
                    eprintln!("[V4] REFUSED: {why}");
                    return false;
                }
            }
            c
        }
        None => {
            if crate::skel::stages().full {
                crate::skel::full::port_refused(None, "the port head");
            }
            return false;
        }
    };
    if layers.len() != views.len() {
        return false;
    }
    for (idx, l) in (0..views.len()).rev().enumerate() {
        // PARENT KEY (see `verify.exponents` above): brackets one whole layer of
        // the reduction, INCLUDING its `vfy.spill_decode` fetch. Its children —
        // `verify.layer.mlp` / `verify.layer.attn` in `resident::layer_sound` —
        // split it further. None of the three is a leaf.
        let next = crate::profile::timed("verify.layer", || {
            let lc = &views[l];
            // ONE LAYER AT A TIME, dropped at the end of the iteration. `idx` walks
            // the WIRE order forwards while `l` walks the model backwards, which is
            // what makes the streamed source sequential here.
            let lp = crate::profile::timed("vfy.layer_fetch", || layers.get(idx))?;
            // The full-layer path: layer `l`'s new arguments act from here (V-M3).
            if crate::skel::stages().full {
                crate::skel::full::v_layer(l)?;
            }
            crate::skel::v4port::set_layer(l);
            let dc = &lc.declared;
            let pubp = crate::resident::attn::sound::public_params_from_parts(
                lc.constants,
                adims,
                &attn_r[l],
                dc.x,
                dc.n1,
                dc.v_pre,
                dc.attn,
                dc.avn,
                dc.rope_out,
                &dc.num,
            )
            .with_rowscale(rowscale.map(|rs| rs.at(crate::committed_rowscale::slot_attn(l))))
            // DERIVED FROM THE STATEMENT, via the two commitments this auditor
            // was already handed — `x0_c.hide` and the weight class — and never
            // off the proof or the environment. The prover twin reads the same
            // disjunction off its own `HidingPolicy`. See
            // `logup_ftree_verify::multiplicity_hides` for what it governs and
            // why both bits count.
            .with_private_run(x0_c.hide || lc.wq[0].hide)
            .with_hide_activations(hide_acts);
            let attn_c = AttnCommitments { wq: lc.wq, wo: lc.wo, wk: lc.wk, wv: lc.wv };
            layer::verify_layer_sound(
                pcs,
                (lc.gate, lc.up, lc.down),
                &attn_c,
                &pubp,
                &mlp_rf[l],
                lc.table,
                dc.xc,
                dc.x3,
                ldims,
                &claim,
                t,
                &lp,
                silu_specs[l],
            )
        });
        claim = match next {
            Some(c) => c,
            None => {
                if crate::skel::stages().full {
                    crate::skel::full::port_refused(Some(l), "the port's layer reduction");
                }
                return false;
            }
        };
    }
    // ---- THE ROW-SCALE COMMITMENT, DISCHARGED ONCE ------------------------
    //
    // `2L+2` claims — one per RMSNorm site plus the head's `final_rf[out.pos]`
    // — all on the SAME committed concatenation, at `2L+2` different points.
    // `verify_batch_claims` is exactly that reduction and it already existed, so
    // the arm costs one sum-check and ONE Ligero opening for the whole model
    // instead of `2L+1` openings (which would also blow `K_MAX_OPENINGS` and
    // re-open the very channel the pad closes).
    //
    // HERE and not per layer, because the claims are raised as the reverse chain
    // walks and the batch has to see all of them. Both sides run it at the same
    // point in the stream, after the last layer and before the `x0` opening.
    if let (Some(c), Some(rs)) = (rowscale_c.as_ref(), rowscale) {
        // ---- THE RANGE ARGUMENT, FIRST -------------------------------------
        //
        // Before the batch, because its witness-side tie is one more claim on the
        // same commitment and the batch has to see it. After every site, because
        // its `α` must be squeezed downstream of the root absorbs — nothing the
        // verifier is handed is used before it is bound.
        let Some(range) = proof.rowscale_range.as_ref() else { return false };
        if !crate::profile::timed("verify.rowscale_range", || {
            crate::committed_rowscale::verify_rowscale_range(pcs, &rs, t, range)
        }) {
            return false;
        }
        let claims = rowscale_sink.borrow();
        // ARITY: one claim per site, plus ONE head boolean-row claim PER CLAIMED
        // POSITION (wire v27: `R = tok.out.len()`, R = 1 before), plus the range
        // tree's witness tie. A missing site would otherwise be a silently
        // un-discharged row scale. Red team 2026-09-22: the `+ 2` this replaced
        // admitted R = 1 only and refused every honest whole-response proof on
        // this arm — liveness, fail-closed.
        if claims.len() != crate::committed_rowscale::n_slots(views.len()) + tok.out.len() + 1 {
            return false;
        }
        let nv = rs.n_vars();
        let Some(bc) = proof.rowscale_batch.as_ref() else { return false };
        let Some(open) = proof.rowscale_open.as_ref() else { return false };
        let saved_layer = crate::skel::v4port::take_layer();
        let joined = crate::profile::timed("verify.rowscale", || {
            crate::resident::reduce::verify_batch_claims_at("rowscale_batch", nv, &claims, t, bc)
        });
        crate::skel::v4port::restore_layer(saved_layer);
        let Some(joined) = joined else {
            return crate::skel::v4port::named::<()>("row scales: the claim batch refused").is_some();
        };
        if !crate::profile::timed("verify.rowscale", || {
            use crate::skel::v4port::{open_joined, Joined};
            open_joined(pcs, Joined::RowScale, c, &joined.point, joined.value, open, nv, t)
        }) {
            return false;
        }
    }
    // The chain must land on the claim the prover opened, and that opening must
    // verify against the COMMITTED embedding.
    if claim.point != proof.x0_claim.point || claim.value != proof.x0_claim.value {
        return crate::skel::v4port::named::<()>("x0 claim differs from the chain's claim").is_some();
    }
    let nv = hdims.n_s_vars + hdims.n_model_vars;
    if !crate::profile::timed("verify.x0_open", || {
        crate::skel::v4port::open(
            pcs,
            crate::skel::v4port::Site::X0,
            x0_c,
            &claim.point,
            claim.value,
            &proof.x0_open,
            nv,
            t,
        )
    }) {
        return false;
    }
    // **…AND `x0` IS THE EMBEDDING OF THE DECLARED PROMPT.** Until this line the
    // chain landed on a committed `S × d_model` matrix and stopped, so an
    // accepted proof named no input. LAST rather than first because the gather is
    // driven by the claim the chain produces, and the transcript order is the
    // protocol: prover and verifier run it at the same point in the stream.
    // **THE ARM IS THE STATEMENT'S, NOT THE PROOF'S.** A prover cannot answer a
    // public-prompt statement with the (strictly weaker) existential, nor a
    // private-prompt statement with a gather that names ids the statement does
    // not carry: the pair must agree, and a mismatch is refused here before
    // either argument runs.
    let gathered = crate::profile::timed("verify.embed_gather", || {
        match (tok.ids, &proof.embed_gather) {
            (Some(ids), g @ crate::embed_scatter::EmbedGatherProof::Public { .. }) => {
                crate::embed_scatter::verify_embed_gather(
                    pcs,
                    tok.w_embed_c,
                    ids,
                    hdims.n_s_vars,
                    hdims.n_model_vars,
                    hdims.n_vocab_vars,
                    &claim,
                    t,
                    g,
                )
            }
            (None, crate::embed_scatter::EmbedGatherProof::Private(m, suffix)) => {
                // **THE SUFFIX TIE'S ARM SCREEN, BOTH DIRECTIONS, BY THE
                // STATEMENT.** A window with a public run (`prompt_len < S`) has
                // its fed response and pad tied by nothing else on this arm — a
                // missing tie would be `R` unrelated argmax facts sold as a
                // continuation, the refusal `shape_ok` and the head used to make
                // by name. A full window has no public run, so a tie there is
                // structure nobody asked for and is refused as such (the fused
                // arm's rule). Here and not in `shape_ok`: the statement cannot
                // see the proof, and this is the body both the in-process path
                // and the auditor's boundary reach.
                if suffix.is_some() != (tok.out.prompt_len < 1usize << hdims.n_s_vars) {
                    return false;
                }
                // The membership over the WHOLE window first, byte for byte the
                // v29 argument; then the tie on the public run, on the same
                // transcript, as the prover ran them.
                crate::embed_scatter::verify_embed_membership(
                    pcs,
                    x0_c,
                    tok.w_embed_c,
                    hdims.n_s_vars,
                    hdims.n_model_vars,
                    hdims.n_vocab_vars,
                    // The `X0` class bit, read off the commitment the auditor
                    // BUILT from `SoundInferenceStatement::hiding` — the same
                    // place `LigeroPcs::verify_ext` derives every pad width from.
                    x0_c.hide,
                    t,
                    m,
                ) && suffix.as_ref().is_none_or(|st| {
                    crate::embed_scatter::verify_embed_suffix(
                        pcs,
                        x0_c,
                        tok.w_embed_c,
                        hdims.n_s_vars,
                        hdims.n_model_vars,
                        hdims.n_vocab_vars,
                        tok.out.prompt_len,
                        &tok.out.response,
                        t,
                        st,
                    )
                })
            }
            _ => false,
        }
    });
    // Version 4: the port's claims and `O_end` close the proof (11.4 (f), (g)).
    gathered && (!crate::skel::v4port::active() || crate::skel::v4drv::end(t).is_some())
}

#[cfg(test)]
mod verify_split_tests {
    /// Every PARENT key the verify split introduced, in both files that carry
    /// them. Named once so the gate and `docs/analysis/verify-leaves.md` cannot
    /// drift.
    const VERIFY_SPLIT: [&str; 7] = [
        "verify.exponents",
        "verify.head",
        "verify.layer",
        "verify.layer.mlp",
        "verify.layer.attn",
        "verify.x0_open",
        "verify.embed_gather",
    ];

    /// GATE — twin of `resident::model::faithful_inference::tests::
    /// the_layer_split_keys_are_parents_not_leaves`, for the verify side.
    ///
    /// `profile::print_phase_leaves` sums `LEAF Σ` by PREFIX and its contract is
    /// that no leaf contains another. `verify.layer.attn` brackets `vfy.wide_exp`,
    /// `vfy.requant`, `vfy.rope`, `vfy.cast`, `vfy.matmul` and `vfy.pcs.queries`;
    /// `verify.exponents` and `verify.layer` each bracket `vfy.spill_decode`. If
    /// any of these ever acquired a leaf prefix — `vfy.` is one character away —
    /// those seconds would be counted TWICE and verify's residue, the quantity
    /// this instrumentation exists to name, would shrink without a nanosecond
    /// being explained.
    ///
    /// Parallel-safe: a pure string predicate, no registry, no timing.
    #[test]
    fn the_verify_split_keys_are_parents_not_leaves() {
        for k in VERIFY_SPLIT {
            assert!(
                !crate::profile::is_leaf_key(k),
                "{k} matches a LEAF prefix: it would be double-counted against its own children"
            );
        }
        // …and the parent they partition is itself a parent.
        assert!(!crate::profile::is_leaf_key("verify.total"));
        // The residue labels are REGIONS, not keys: they must never be registered
        // as leaves either, or `region_report`'s residue column would double-book
        // against `LEAF Σ`. `vrf.` is deliberately not `vfy.`.
        for r in ["vrf.model", "vrf.attn.other", "vrf.attn.heads", "vrf.attn.kv",
                  "vrf.attn.open", "vrf.mlp.other", "vrf.mlp.half"] {
            assert!(!crate::profile::is_leaf_key(r), "{r} must not be a leaf prefix");
        }
    }
}

#[cfg(test)]
mod option_c_layer_tests {
    use super::*;
    use crate::scale::{gather, hadamard, mul, Frac};

    fn decl(h: u32) -> DeclaredLayerFracs {
        DeclaredLayerFracs {
            x: 21, n1: 22, v_pre: 23, rope_out: 24, attn: 25, avn: Some(27), num: vec![26, 26], xc: 21,
            normed_edge: Some((22, 18)), gate: 30, h, h_op: 19, h_s: 32, h_op_block: 64, out: 33, x3: 21,
        }
    }

    fn leaf(silu: u32, up: u32) -> LayerLeafFracs {
        LayerLeafFracs { wq: vec![9], wo: vec![9], wk: vec![9], wv: vec![9], gate: 9, up, down: 9, silu }
    }

    /// C-RG3: 2 layers with different leaf fracs (`up`, `silu`) have different
    /// analytic `h`; each layer's option (c) input carries its own.
    #[test]
    fn c_rg3_each_layer_takes_its_own_h_an() {
        let operand_f = Frac(18);
        let leaves = [leaf(9, 9), leaf(11, 12)];
        let an: Vec<u32> = leaves
            .iter()
            .map(|lf| hadamard(gather(Frac(lf.silu)), mul(operand_f, Frac(lf.up))).get())
            .collect();
        assert_ne!(an[0], an[1], "the layers must differ");
        let rows = [decl(an[0]), decl(an[1])];
        let declared: Vec<&DeclaredLayerFracs> = rows.iter().collect();
        let ldims = LayerDims { n_s_vars: 3, n_model_vars: 4, n_ff_vars: 5 };
        for l in 0..2 {
            let m = option_c_h_in(&declared, l, ldims);
            assert_eq!(m.h_an, an[l], "layer {l} h_an");
            assert_eq!(m.n_vars, 8);
        }
    }
}

/// The declared row-scale exponents are range-checked at their first read, before
/// the `RowScaleRef` that feeds them to `wide::pow2` is built (the include is
/// inside the crate root: tcb_scan refuses `..` paths).
#[cfg(test)]
mod rowscale_frac_gate {
    #[test]
    fn the_domain_check_precedes_the_rowscale_ref() {
        let src = include_str!("sound.rs");
        let check = src.find("rowscale_fracs_in_domain(&proof.rowscale_fracs)").expect("the check");
        let build = src.find("let rowscale = rowscale_c.as_ref().map(|c| crate::committed_rowscale::RowScaleRef {").expect("the ref");
        assert!(check < build, "the check is before the first RowScaleRef");
        assert!(src[check..build].contains("NAME_ROWSCALE_FRAC"), "refused by name");
    }
}

#[cfg(test)]
mod wide_cap_tests {
    use super::*;
    #[test]
    fn limit_is_p_minus_clip() {
        assert_eq!(WIDE_SUM_LIMIT, 3 * (1u128 << 62) - (1u128 << 32) + 2);
    }
    #[test]
    fn boundary_equal_refused_one_less_accepted() {
        let l = WIDE_SUM_LIMIT;
        assert!(!wide_sum_ok(&[(l, 0)]));
        assert!(wide_sum_ok(&[(l - 1, 0)]));
        assert!(!wide_sum_ok(&[(l / 2 + 1, 1)]));
        assert!(wide_sum_ok(&[((l - 1) / 2, 1)]));
        assert!(!wide_sum_ok(&[(1, 200)]), "shift overflow refuses");
        assert!(!wide_sum_ok(&[(u128::MAX, 0), (1, 0)]), "add overflow refuses");
    }
    #[test]
    fn av_flat_448_edge_is_avn_22() {
        assert!(av_sum_ok(22, 448));
        assert!(!av_sum_ok(23, 448));
        assert!(av_sum_ok(26, 448 >> 4), "a registered norm admits a larger avn");
    }
    #[test]
    fn x3_flat_62_bits_refuses_lift_1_accepts_lift_0() {
        assert!(x3_sum_ok(62, 0, 0));
        assert!(!x3_sum_ok(62, 1, 0));
        assert!(x3_sum_ok(50, 4, 0));
    }
}

#[cfg(test)]
mod h_s_ledger_tests {
    use super::*;

    fn dc(h_op: u32, h_s: u32) -> DeclaredLayerFracs {
        DeclaredLayerFracs {
            x: 21, n1: 22, v_pre: 23, rope_out: 24, attn: 25, avn: None, num: vec![], xc: 21,
            normed_edge: None, gate: 30, h: 40, h_op, h_s, h_op_block: 64, out: 33, x3: 21,
        }
    }

    #[test]
    fn honest_h_s_round_trips_through_the_ledger_row() {
        let d = dc(40, 12);
        assert_eq!(b1_f_lo(&d), 37);
        assert_eq!(h_s_of_ledger(&d), Some(d.h_s));
    }

    #[test]
    fn a_tampered_h_s_is_not_equal_to_its_ledger_value_and_the_old_compare_cannot_fail() {
        // h_s below K_MIN saturates in b1_f_lo: the ledger row cannot carry it
        let d = dc(40, 3);
        assert_ne!(h_s_of_ledger(&d), Some(d.h_s));
        // the replaced compare (dc.h_s against itself) never fails
        assert_eq!(Frac(d.h_s).get(), d.h_s);
        // h_s past h_op + 9 saturates the other way
        let d2 = dc(10, 25);
        assert_ne!(h_s_of_ledger(&d2), Some(d2.h_s));
    }
}

#[cfg(test)]
mod declared_weight_fracs_tests {
    use super::*;
    use crate::scale::{Frac, WeightScales};
    use crate::tv::f8_contract::{build_pub_st, N_LAYERS, N_SCALES};
    use zkml_verifier::sound_inference::LeafFracs as VfLeafFracs;

    fn declared_layer(ws: WeightScales, n_q: usize, n_kv: usize) -> LayerLeafFracs {
        let f = |s: i32| crate::scale::scaled_weight_frac(Frac(9), s).get();
        LayerLeafFracs {
            wq: vec![f(ws.wq); n_q],
            wo: vec![f(ws.wo); n_q],
            wk: vec![f(ws.wk); n_kv],
            wv: vec![f(ws.wv); n_kv],
            gate: f(ws.gate),
            up: f(ws.up),
            down: f(ws.down),
            silu: 14,
        }
    }

    #[test]
    fn declared_policy_accepts_exact_9_plus_s_and_refuses_tampered_minus_one() {
        let ws = WeightScales { wq: 7, wo: 8, wk: 9, wv: 10, gate: 6, up: 5, down: 4 };
        let s_unemb = 11;
        let w_unemb_frac = declared_weight_frac(s_unemb).unwrap();
        let leaves = vec![declared_layer(ws, 4, 1)];

        // Honest declared fracs pass both checks.
        assert!(validate_declared_leaf_invariants(&leaves, Some(w_unemb_frac), WeightFracs::Declared).is_ok());
        assert!(validate_declared_weight_fracs(&leaves, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared).is_ok());

        // Positive control: all-even E4M3 codes have tz > 0 (tightened < 9 + s),
        // so substituting 9 + s - 1 at any site must be refused under Declared.
        let even_codes = [
            Fp8 { sign: false, exp: 7, mantissa: 0 }, // 1.0 (tz = 9)
            Fp8 { sign: true, exp: 8, mantissa: 4 },  // -3.0 (tz = 9)
        ];
        let tightened = crate::scale::scaled_weight_frac(crate::scale::quantized_frac(&even_codes), ws.wq).get();
        assert!(tightened < declared_weight_frac(ws.wq).unwrap());

        // Tamper each of the 8 sites by -1 and +1; every tamper must be refused.
        let mut t = leaves.clone();
        t[0].wq[2] -= 1;
        assert!(validate_declared_leaf_invariants(&t, Some(w_unemb_frac), WeightFracs::Declared).is_err());
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.wq", .. })
        ));
        // Under Tightened (0xB8 / 0xF8), the same tightened value stays allowed.
        assert!(validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Tightened).is_ok());

        let mut t = leaves.clone();
        t[0].wq.iter_mut().for_each(|x| *x -= 1);
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.wq", .. })
        ));

        let mut t = leaves.clone();
        t[0].wo.iter_mut().for_each(|x| *x -= 1);
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.wo", .. })
        ));

        let mut t = leaves.clone();
        t[0].wk[0] -= 1;
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.wk", .. })
        ));

        let mut t = leaves.clone();
        t[0].wv[0] += 1;
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.wv", .. })
        ));

        let mut t = leaves.clone();
        t[0].gate -= 1;
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.gate", .. })
        ));

        let mut t = leaves.clone();
        t[0].up -= 1;
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.up", .. })
        ));

        let mut t = leaves.clone();
        t[0].down -= 1;
        assert!(matches!(
            validate_declared_weight_fracs(&t, &[ws], w_unemb_frac, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.down", .. })
        ));

        assert!(matches!(
            validate_declared_weight_fracs(&leaves, &[ws], w_unemb_frac - 1, s_unemb, WeightFracs::Declared),
            Err(ExponentFault::Mismatch { layer: 0, site: "declared.w_unemb", .. })
        ));
    }

    #[test]
    fn declared_57_scales_match_pub_st_exactly() {
        let mut layer_scales = Vec::with_capacity(N_LAYERS);
        let mut leaves = Vec::with_capacity(N_LAYERS);
        let mut vf_leaves = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let b = l as i32;
            let ws = WeightScales {
                wq: b - 2,
                wo: b + 1,
                wk: b + 3,
                wv: b + 4,
                gate: b + 5,
                up: b + 6,
                down: b + 7,
            };
            let lf = declared_layer(ws, 4, 1);
            vf_leaves.push(VfLeafFracs {
                wq: lf.wq.clone(),
                wo: lf.wo.clone(),
                wk: lf.wk.clone(),
                wv: lf.wv.clone(),
                gate: lf.gate,
                up: lf.up,
                down: lf.down,
            });
            layer_scales.push(ws);
            leaves.push(lf);
        }
        let s_unemb = 12;
        let w_unemb_frac = declared_weight_frac(s_unemb).unwrap();
        let pub_st = build_pub_st(&vf_leaves, w_unemb_frac).expect("PubST build");
        assert_eq!(pub_st.scales.len(), N_SCALES);
        assert!(validate_declared_weight_fracs_57(&leaves, w_unemb_frac, &pub_st.scales, WeightFracs::Declared).is_ok());

        // Tampering any single scale out of 57 must be refused.
        let mut bad = pub_st.scales;
        bad[0] -= 1;
        assert!(validate_declared_weight_fracs_57(&leaves, w_unemb_frac, &bad, WeightFracs::Declared).is_err());
        let mut bad_mid = pub_st.scales;
        bad_mid[29] += 1;
        assert!(validate_declared_weight_fracs_57(&leaves, w_unemb_frac, &bad_mid, WeightFracs::Declared).is_err());
    }
}
