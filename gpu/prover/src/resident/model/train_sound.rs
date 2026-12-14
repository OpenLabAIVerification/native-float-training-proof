//! T14 — THE DELIVERABLE: a whole-model sound resident SGD step
//! (`TRAINING_SOUNDNESS_PLAN.md` §T14).
//!
//! The training twin of [`crate::resident::model::sound`]. Where that module
//! reduces a Fiat–Shamir *logits* claim down to the committed embedding, this one
//! reduces the step's **post-update weight claims** down to the committed fp32
//! MASTERS, over device-resident buffers and ONE Fiat–Shamir transcript:
//!
//! ```text
//!   E'-claim (at a SQUEEZED point ρ)
//!      │ embed scatter (T13)            → E master anchor + grad_x0
//!      ▼
//!   layer 0 ──► layer 1 ──► … ──► layer L-1 ──► grad_x_final
//!      each layer, claim direction (produced → consumed):
//!        grad_x  --split(reveal attn grad_x)-->  grad_x2#A + attn-in
//!        attn-bwd-SGD (T11)                  ->  grad_x2#B + 2·nq+2·nkv masters
//!        batch{#A,#B}                        ->  grad_x2
//!        grad_x2 --split(reveal mlp grad_xc)-->  grad_x3#A + mlp-in
//!        mlp-bwd-SGD  (T8)                   ->  grad_x3#B + 3 masters
//!        batch{#A,#B}                        ->  grad_x3   (= next layer's grad_x)
//!      ▼
//!   head-bwd-SGD (T12) → x_final anchor + the tied master's head-side claims
//! ```
//!
//! The five units are called VERBATIM. This module owns exactly what the units
//! deliberately left to their assembler — the eight caller obligations collected
//! at the end of `TRAINING_SOUNDNESS_PLAN.md`. What follows is where each one
//! lives, including the two that are **not** discharged here.
//!
//! # 1. Every master COMMITMENT is absorbed before any challenge (obligation 1)
//!
//! [`seed_transcript`] absorbs, in one fixed canonical order, the tied embedding
//! master, the `x_final` activation anchor and every per-layer master
//! (`Wq`/`Wo` per q-head, `Wk`/`Wv` per kv-group, `Wgate`/`Wup`/`Wdown`) before a
//! single challenge is squeezed. T8's and T11's fused ties squeeze their `ρ`
//! *after* the cast reveal, which binds `ρ` to the reveal but NOT to the
//! commitment it is opened against unless the commitment is already in the
//! transcript. The units document that as a caller obligation and do not do it
//! themselves; this is where it is done.
//!
//! # 2. Every `W'` point is SQUEEZED from that transcript (obligation 2, the D1 fix)
//!
//! [`squeeze_wprime_points`] draws one point per master, in the same canonical
//! order, immediately after the seed. In the units (and in the host unit tests,
//! `stark/model/backward_ext/tests.rs:2184-2191`) these points are caller-chosen
//! randoms — i.e. **D1 stands by design** one level down. It does not stand here.
//!
//! The post-update VALUES are the step's OUTPUT, so they are prover-supplied
//! scalars carried in [`TrainStepProof::wprime_ats`] and absorbed immediately
//! after the points are squeezed. They are not trusted: each one only enters the
//! proof through its unit's `sgd_reduce`, whose induced master claim is then
//! checked against the committed master's own Ligero opening. Writing a wrong
//! `W'(ρ)` moves that master claim off the true master MLE and the opening fails
//! — which is exactly the rejection route T1/T8/T11/T12/T13 all document, and
//! what the whole-model gate's tamper arm will execute (ignored with it).
//!
//! # 3. The TIED embedding fold (obligation 3)
//!
//! Llama ties the embedding and the unembedding, so `E` and `W_unemb` are ONE
//! committed tensor (`W_unemb = Eᵀ`) receiving TWO gradients:
//!
//! ```text
//!   E'' = E − lr·( grad_E_scatter + grad_W_unembᵀ )
//! ```
//!
//! T13 proves the UNTIED case and T12 proves the head half, so run naively they
//! would each move the same master independently. The fold is done here as a
//! CLAIM-LEVEL identity over the units' own SGD splits, which needs no change to
//! either unit and no resident transpose of `grad_W_unemb`:
//!
//! * one point `ρ` (embedding layout `[dm ‖ Vocab]`) drives both units; the head
//!   is driven at `ρᵀ` (unembedding layout `[Vocab ‖ dm]`), and
//!   `Eᵀ(ρᵀ) = E(ρ)` for row-major layouts, so the two address the same tensor;
//! * T13 is given `E'_scatter = {ρ, v_s}` and returns a master claim
//!   `m_s = v_s + lr·g_s` with `g_s = grad_E_scatter(ρ)` bound by its
//!   `outer_reduce` and its public-onehot check;
//! * T12 is given `W_unemb' = {ρᵀ, v_h}` and returns `m_h = v_h + lr·g_h` with
//!   `g_h = grad_W_unemb(ρᵀ)` bound by its `outer_reduce` against `nf` and
//!   `grad_logits_prod`;
//! * the verifier checks `m_s == m_h` (**one** tensor), opens the ONE committed
//!   master at `ρ` and at every fused-tie point, and finally checks
//!
//!   ```text
//!     E''(ρ)  ==  v_s + v_h − m         (equivalently  m − lr·(g_s + g_h))
//!   ```
//!
//! `m` is pinned by the Ligero opening and `g_s`, `g_h` by the two backward
//! chains, so the single post-update scalar the step emits is fully determined.
//! The fold's algebra is gated by
//! [`tests::transpose_point_addresses_the_same_tied_tensor`]; the tamper that
//! executes the attack it closes (a step moving the master by only ONE of the two
//! gradients) rides on the whole-model gate and is ignored with it.
//!
//! # 4. `certified_rf` re-checked against the reshaped rsqrt certificate (obligation 4)
//!
//! [`crate::resident::head::backward_sound::certified_rf`] derives the head's
//! forward row scale from `DrmsNormMatrixProofExt::r_magnitude`. `f3b33f0`
//! reshaped that certificate (`residual_frac_bits` is now computed, and the range
//! check runs in the u128 integer domain) but left `r_magnitude: Vec<u64>` and
//! its meaning — `r = fixed_point_to_field(false, r_magnitude[i], r_frac)` —
//! untouched, and `verify_drmsnorm_matrix_chained_ext` still rebuilds `r_field`
//! that way (`stark/train/ext/tests.rs:33`). `certified_rf` is therefore still the
//! certified scale. [`tests::certified_rf_matches_the_reshaped_certificate`]
//! pins that equality so a future reshape breaks HERE and not silently.
//!
//! # 5. Forward-activation claims: CLOSED by a commit-nothing forward chain
//!
//! T7/T11/T12 each raise claims on the FORWARD activations they differentiated
//! (`xc`, `normed`, `gate`, `silu`, `up`; `x`, `n1`, `Q`, `K`, `V`, `P`;
//! `logits_real`). Stated and not bound, the backward may be running on a
//! FABRICATED forward witness, and the step then says only "the optimizer step is
//! the gradient of the model on SOME activation witness". It is now bound.
//!
//! The step proves the forward it differentiated, on the SAME transcript, with
//! the same commit-nothing discipline, in four passes:
//!
//! ```text
//!   A  per layer, ASCENDING: SGD splits + the two ADJOINT spines only
//!        → every forward-activation claim, every fp8 weight view (backward side)
//!   B  the head (T12) — which already closes its own forward: logits_real → nf →
//!        the CERTIFIED row scale → the committed `x_final` anchor
//!   C  the FORWARD chain, DESCENDING from that `x_final` claim:
//!        x3 --cast--> x2+M --split--> x2#A + M
//!        M  --MLP half (VIRTUAL weights)--> x2#B      ⎫ pass A's claims on
//!        x2 --attention half (VIRTUAL weights)--> x   ⎭ each buffer FUSED in
//!        … → layer 0's `x` = `x0` → the committed `x0` anchor
//!   D  ONE fused master tie per weight, over {backward view, forward view}
//! ```
//!
//! **Where the two chains meet, and why the passes are ordered like that.** They
//! meet at [`crate::resident::reduce::batch_claims`], inside the forward chain, at
//! the point it consumes each buffer ([`crate::resident::mlp::sound::MlpFwdExtras`],
//! [`crate::resident::attn::sound::AttnFwdExtras`]). That choice fixes the order:
//! an RLC of {forward claim, backward claim} on a buffer produces a NEW claim on
//! that buffer, and only the forward reduction discharges it — so the backward's
//! claim has to exist before the forward consumes the buffer, i.e. backward
//! first. Bringing the two to a common point instead would need a second
//! reduction per buffer and buys nothing: the RLC already binds each claim's
//! value (its `absorb_claims`-then-squeeze order is what makes that true).
//!
//! **Why the ties moved up (and are still paid ONCE).** Backward-first means the
//! forward's fp8 views do not exist when T8's/T11's own ties fire, so the units'
//! `*_bwd_sgd_sound` wrappers are re-composed here from their PUBLIC pieces —
//! their steps 1-2 verbatim (`sgd_reduce`, then `prove_*_bwd_adjoint_sound`) —
//! and T8's `#19` fuse is applied once at the composition, after pass C, over
//! `{#bwd, #fwd}`. Paying it twice would re-reveal the whole shadow: the largest
//! object in a step (20.81 GiB/step measured at 1B).
//! [`tests::the_master_tie_is_paid_once_however_many_fp8_views_it_carries`] pins
//! that: adding the forward view adds a second view and NOT a second revealed
//! record, and every master list is still exactly `{fused-tie ρ, SGD split}`.
//!
//! **What the gate executes.** [`tests::a_fabricated_forward_activation_rejects_and_only_the_forward_join_rejects_it`]
//! runs a real lying prover whose backward differentiates a `silu` the shipped
//! forward never produced (and which is internally self-consistent down to
//! `h = silu ⊙ up`): it VERIFIES under [`Joins::NO_CHAIN`] — the protocol before
//! this increment, so the gap is executed rather than asserted — REJECTS under
//! [`Joins::ALL`], and goes green again with ONLY the `silu` join removed.
//!
//! Two side-effects worth recording, both found by building this:
//!
//! * `attn.n1` was being **dropped**, not stated: the attention adjoint returns
//!   an `n1` claim and the old composition never read it. It is fused now.
//! * the forward chain's RMSNorm row scales are the CERTIFIED ones
//!   ([`crate::resident::head::backward_sound::certified_rf`] off the backward's own
//!   d-RMSNorm reveal), so obligation 7's certificate binds BOTH directions and
//!   `TrainStepPublic` no longer carries a row-scale parameter at all.
//!
//! # 6. Every lookup is routed through the SPEC-validating verifier (obligation 6)
//!
//! The red team executed a forgery in which an all-zero "SiLU-derivative" table
//! makes `grad_Wgate` identically zero and the spine ACCEPTS. Both MLP tables are
//! prover-supplied public parameters, and they meet for the first time at THIS
//! level (the forward table lives in the forward capture, the derivative table in
//! the backward witness), so this verifier:
//!
//! * checks each layer's forward SiLU table against its public spec, and its
//!   derivative table against the derivative spec
//!   ([`crate::stark::attn::ext::check_table_spec`]);
//! * checks the two tables share an ALPHABET
//!   ([`crate::stark::attn::ext::tables_share_alphabet`]) — a derivative table over
//!   a different `gate` alphabet is not the derivative of the SiLU that ran.
//!
//! Both run before any sub-proof is replayed, and `verify_inner`'s private
//! `check_tables` switch exists so a forgery gate can MUTATION-TEST them (a gate
//! that passes for an incidental reason is worse than no gate). That gate rides
//! on the whole-model gate and is ignored with it.
//!
//! ⚠ The specs themselves are the resident forward's CURRENT stand-in semantics
//! (`derive_perm`, `resident/mlp/block.rs:50` — `silu[i] = table[canonical(gate[i]) mod len]`),
//! not real SiLU, because that is what the shipped forward computes. The property
//! the check buys is independent of which function it is: the verifier holds the
//! table to a function it was given OUT OF BAND instead of accepting whatever the
//! prover shipped. When the forward adopts faithful SiLU semantics the spec
//! becomes real SiLU and nothing here changes.
//!
//! # 7. Composed on the FIXED `check_rsqrt_approx` (obligation 7)
//!
//! `f3b33f0` made the rsqrt certificate binding (integer-domain range check +
//! computed `residual_frac_bits`), so every `drmsnorm_reduce` in this composition
//! — three per layer plus the head's — genuinely pins its row scale to `sum_sq`
//! and hence to the activation. That is why this module's row scales must be the
//! TRUE per-row rsqrt of the buffers the forward normalized;
//! [`derive_row_scales`] computes them and the forward is run with them.
//!
//! # 8. The `P` anchors — the design decision (obligation 8)
//!
//! **The resident forward has no `P`.** It carries the raw `exp` and defers the
//! `÷Σexp` into the output requant; the faithful backward (T9/T11) is
//! parameterized in the NORMALIZED `P = round(exp·2^pf/Σexp)·2^-pf`. So the
//! per-head `P` claim T11 emits has nothing to meet.
//!
//! **Decision: close `P` FORWARD, with the host prover, against the forward's own
//! `exp`/`Σexp`/`scaled` — do not commit it.** [`prove_p_forward_close`] calls
//! `stark::attn::backward_ext::prove_attn_softmax_forward_close_ext` verbatim on
//! the forward capture's buffers, reducing each `P[h]` claim to a `Q[h]` claim and
//! a `Kᵀ[g]` claim, which are then batched with the `Q`/`K` claims T11 already
//! raised on the same buffers.
//!
//! *Why not the committed anchor the plan's §3.2 lists.* Committing `P` binds the
//! prover to a fixed tensor but says NOTHING about it being the softmax of the
//! scores that ran — the forward chain never touches a normalized `P`, so there
//! is no second claim for the commitment to reconcile with. A prover free to
//! commit any `P` chooses the attention pattern the gradient flows through, which
//! is precisely the freedom the backward argument exists to remove. The forward
//! close instead pins `P` to the requant → wide-exp → mask/√d → `Q·Kᵀ` chain and
//! makes the verifier re-derive the normalizer binding
//! (`exp_row_sums == sum_exp_field`) itself. It also costs one fewer commitment
//! per head per step, on a per-step critical path where commitments are 89 % of
//! wall (`MEMORY: sound-inference-overhead-2026-07-25`).
//!
//! *What it does not buy, stated.* The close ends on `Q` and `Kᵀ` claims, which
//! are forward activations and therefore land in obligation 5's open set with the
//! others — `P` is now no worse than `Q`/`K`/`V`/`n1`/`x`, instead of being the
//! one claim with no counterpart at all. The `p_frac` used to materialize `P` is
//! a public protocol constant (`ATTN_P_FRAC`), inherited from the host.
//!
//! # What this composition does NOT bind — the honest map
//!
//! * ~~**`x0 = gather(E_fp8)` — the one activation still not tied to a
//!   weight.**~~ **CLOSED.** This entry described the gap as "undischarged, and
//!   now the largest open item in this file" long after the code closed it, on
//!   the most load-bearing artifact a reviewer reads. What closed it is
//!   [`Joins::embed_gather`] (`true` in [`Joins::ALL`]): the forward chain's `x0`
//!   claim is reduced through `x0 = onehotᵀ·E_fp8` with the public one-hot
//!   checked by [`crate::resident::embed_scatter_sound::public_onehot_eval`], and
//!   the resulting `E_fp8` view is carried into the tied master's fused tie —
//!   i.e. the extra view slot this entry said was "in the way" was added. Two
//!   gates execute the gap (`a_forged_x0_that_is_not_the_embedding_gather_rejects`
//!   and `declared_token_ids_it_did_not_train_on_rejects`), each running the
//!   `embed_gather: false` arm to show the rejection is that join's.
//!   The COMMITTED `x0` anchor ([`TrainStepCommitments::x0`]) is still opened, so
//!   the forward is pinned to a fixed input as well as to the embedding's rows.
//! * **The residual bf16 casts are STRAIGHT-THROUGH in the adjoint** — the
//!   shipped backward's own semantics (`AttnBwdSaved::s_wq`'s note on the fp8
//!   cast VJP), so no cast reduction appears between `grad_x3`/`grad_x3_wide` or
//!   `grad_x2`/`grad_x2_wide`. Faithful to the training that ships; stated so it
//!   is not read as an omission.
//! * The public proof parameters (mask, RoPE tables, wide-exp tables, `Σexp`,
//!   fracs, token ids, the two SiLU specs) — inherited trust, as everywhere
//!   in this stack. RMSNorm row scales are NO LONGER among them (obligation 5's
//!   note on `certified_rf`), and `lr` is no longer *unchecked* among them:
//!   [`VerifyPolicy::require_wellformed_lr`] refuses `lr == 0` and any `lr` that
//!   is not an exact dyadic at the public [`TrainStepPublic::lr_frac`]. What
//!   remains inherited is WHICH non-zero dyadic it is.
//! * **[`Joins`] is a public protocol parameter, and it is load-bearing.** A
//!   verifier handed anything but [`Joins::ALL`] is running a WEAKER protocol —
//!   that is deliberate, it is what makes the mutation gates real, and it is why
//!   the switched-off buffers come back in [`TrainStepClaims::forward_open`]
//!   rather than silently disappearing. This used to say "a caller must pass
//!   `Joins::ALL`" and leave it at that, which is prose, not a verifier:
//!   [`verify_train_step_sound`] now REFUSES anything else
//!   ([`VerifyPolicy::require_all_joins`]), and a caller that genuinely wants the
//!   weaker protocol must say so at a named entry point
//!   ([`verify_train_step_sound_with_policy`]).
//! * `ZKML_TIMING_ONLY` is refused outright (T12 asserts it; so does the entry
//!   point here).
//!
//! ## What IS bound, stated positively
//!
//! One transcript seeded from every commitment carries: `E'`/every `W'` at
//! SQUEEZED points → the embedding scatter → `grad_x0` → each layer's backward
//! (both halves, every weight gradient discharged against the activations that
//! produced it) → `grad_x_final` → the head's backward and its CE loss → the
//! committed `x_final` anchor → the forward chain back down through every layer,
//! carrying the backward's claim on every activation it differentiated → the
//! committed `x0` anchor; and every fp8 weight both chains multiplied by is
//! discharged, by ONE reveal each, against the committed fp32 masters.
//!
//! # STATUS — read before trusting anything above
//!
//! The prover and the verifier are complete, the eight obligations are
//! implemented as described, and **the whole-model gate RUNS**: `L ∈ {1,2,3} ×
//! {2q/1kv, 2q/2kv, 4q/2kv, 4q/1kv}`, twelve configurations, each reported
//! independently. It proves and verifies a whole-model resident SGD step whose
//! master claims, `x_final` anchor, `grad_x0` and every certified RMSNorm row
//! scale are checked against references the TEST computes.
//!
//! What unblocked it was not a forward change. The gate had been `#[ignore]`d on
//! a claimed impossibility — "the forward cannot carry a fractional row scale and
//! an integral one saturates" — and measurement refuted it: [`rms_site`]'s
//! `in_frac` scan was reading FIELD WRAPAROUND as success, so the row scales were
//! never integral, they were aliased. That scan is gone; `in_frac` is the
//! activation's own frac and `r_frac` is chosen by the real
//! prover/verifier rsqrt pair. The forward limitation found on the way — the
//! resident forward casting `n1 = x·r` at the frac the CALLER declares for `x`,
//! i.e. assuming `r_frac = 0` — WAS shimmed by [`derive_row_scales`] declaring
//! `x_frac + r_frac`. **That shim is gone, and so is the limitation.** The dyadic
//! rework made `attn_block_forward_resident` derive
//! `n1_frac = scale::rowscale(x_frac, scale::leaf_frac(r))` itself, so the shim
//! became a DOUBLE COUNT — `n1` over-declared by exactly `r_frac` (measured 12
//! against a true 8). See [`rms_site`]'s "the forward no longer has to be told".
//!
//! Obligation 5 is now discharged BY THE VERIFIER, not by the gate: the
//! whole-model gate asserts that `TrainStepClaims::forward_open` comes back
//! EMPTY and that the forward chain landed on the true `x0` MLE, and the six
//! composition-level tamper gates are forged `E'`, forged `Wq'`, forged residual
//! split, forged derivative table, forged forward SiLU table, and — the one this
//! increment exists for — a FABRICATED FORWARD ACTIVATION. Each carries its
//! mutation evidence.
//!
//! `x0 = gather(E_fp8)` — which this header called "the one item left open" for
//! as long as it had been closed — is discharged by [`Joins::embed_gather`]; the
//! map above records what that took and which two gates execute it.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, WeightSite};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, 
    LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs,
};
use crate::lookup::Table;
use crate::matmul::{EvalClaim, Matrix};
use crate::resident::attn::backward_sound as attn_bwd;
use crate::resident::attn::block::{AttnBwdSaved, AttnDims, HeadW, KvW};
use crate::resident::embed_scatter_sound as embed;
use crate::resident::model::faithful_inference::{InferenceDims, LayerCapture, LayerWeights};
use crate::resident::head::backward_sound as head;
use crate::resident::mlp::sound as mlp;
use crate::resident::reduce as reduce;
use crate::rope::RopeConfig;
// RE-EXPORTED: a caller building a `TrainStepSetup` or a `TrainStepPublic` needs
// both, and the split between the two — what is published and what is handed to
// the verifier out of band — is the point of the statement change.
pub use crate::shard_bind::{TokenCommitment, TokenOpening};
use crate::stark::attn::backward_ext::{
    prove_attn_softmax_forward_close_ext, verify_attn_softmax_forward_close_ext,
    AttnSoftmaxFwdCloseProofExt, AttnSoftmaxFwdCloseWitness,
};
use crate::stark::attn::faithful_ext::ATTN_P_FRAC;
use crate::stark::model::backward_ext::ModelEmbedScatterProofExt;
use crate::stark::train::ext::SgdUpdateProofExt;
use crate::stark::norm::RmsNormParams;
use crate::transcript::Transcript;
use crate::wide::{fixed_point_to_field, pow2};
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// A public table spec: the function the verifier holds a prover-supplied lookup
/// table to. Re-exported shape of [`crate::stark::attn::ext::TableSpec`].
pub type Spec<'a> = &'a dyn Fn(B) -> B;

// ---------------------------------------------------------------------------
// Masters — the ONLY committed weight objects of a step (§4.1: commit-nothing on
// the fp8 shadows, which are discharged by the fused ties).
// ---------------------------------------------------------------------------

/// One fp32 master + its fp8 shadow + the commitment the step opens.
///
/// # The master is resident ONCE
///
/// It used to be resident three times inside this struct alone — `wide`,
/// `field` and `prover.msg` were three full `Vec<B>` of the same `2^n_vars`
/// length, coexisting for the whole step (24 B/param; at real Llama-3.2-1B,
/// 7.4 GiB at L=1 and 27.8 GiB at L=16). Two of the three were waste:
///
/// * `field` (the shadow's field image) was WRITTEN and never read. It is a
///   transient of `master_from_shadow`, needed only to add the ulp and to check
///   the shadow round-trips; it is now dropped there.
/// * `prover.msg` is the same bytes as `wide` because `wide` is exactly what was
///   committed. The Ligero state has to keep the message until `open`, so the
///   right owner is the state — and `wide()` reads it back.
///
/// What remains is `fp8` (a genuinely different, 3 B/param object) and the
/// prover state. `wide()` is a borrow of `prover`, not a copy.
pub struct Master<'a> {
    /// The fp8 shadow (`round(wide)`) — the matrix the forward and backward
    /// actually multiply by.
    ///
    /// BORROWED, not owned. It used to be `fp8.to_vec()`, a third copy of the
    /// same 3 B/param the CALLER already holds (`TrainStepSetup.emb_fp8` and
    /// `Vec<LayerFp8>`, both live for the whole step because the forward
    /// multiplies by them and `layer_fp8_leaf_fracs` reads them after the
    /// proof). At real Llama-3.2-1B that copy was 0.92 GiB at L=1 and 3.47 GiB
    /// at L=16, bought nothing, and existed only because the constructor took a
    /// slice and the struct wanted an owner.
    pub fp8: &'a [Fp8],
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
}

impl Master<'_> {
    /// The fp32 master: wide field values, exact dyadics at `master_frac`.
    ///
    /// This is the buffer that was COMMITTED, borrowed out of the Ligero prover
    /// state that owns it. Identical bytes to the old `Master.wide` field — the
    /// same allocation, in fact, since `master_from_shadow` hands it over.
    pub fn wide(&self) -> &[B] {
        self.prover.msg()
    }
}

/// Build a master from a shadow: `master = shadow + one ulp at master_frac`.
///
/// Deliberately NOT fp8-representable, so "the returned claim is the TRUE MASTER
/// MLE" is a real assertion and not a tautology about the shadow — while
/// `round_fp8(master)` is still exactly the shadow (asserted), so the forward and
/// backward numerics are byte-identical to the inference path. Copied from T11's
/// `owned_w` so the four units' fixtures agree.
pub fn master_from_shadow<'a>(
    pcs: &LigeroPcs,
    fp8: &'a [Fp8],
    master_frac: u32,
    n_vars: usize,
) -> Master<'a> {
    assert_eq!(fp8.len(), 1usize << n_vars, "master shape");
    // KEYED (`hst.master_shadow`) separately from the Ligero commit that follows
    // it (`commit.cpu.*`). At the reference config the TIED EMBEDDING master is
    // `2^28` elements and this prelude makes FOUR passes over it — two field
    // maps, the `cast_values` round-trip (which is the per-element f64
    // `log2().floor()` island) and the `assert_eq` against the shadow — before
    // a single byte is committed. Folding it into `setup.commit`'s wall without
    // a key made it indistinguishable from the PCS, which it is not.
    // SUB-LEAF KEYS (`sub.commit.shadow.*`) — a `sub.` prefix deliberately NOT in
    // `TRAIN_LEAF_PREFIXES`, so the keyed/residue accounting and the A/B/C/D
    // apportionment are unchanged and nothing double-counts. All four passes used
    // to be SERIAL `iter().map()`s over `2^n_vars` elements; three of them are now
    // rayon (the `assert_eq` pair is the fourth and is 0.2% of the step, below the
    // threshold where a conversion pays). See the parallel-factor sweep.
    //
    // `field` IS A TRANSIENT and is dropped at the end of this scope. It used to
    // be stored in `Master` — 8 B/param (2.45 GiB at real 1B L=1, 9.25 GiB at
    // L=16) held for the whole step by a field that NOTHING EVER READ. Its only
    // two jobs are here: it is the base the ulp is added to, and it is the
    // witness that `wide != field` (the master MLE claim is not a tautology
    // about the shadow). Both are done before `commit_owned` — which is the peak
    // of the whole phase — so the largest allocation in the commit no longer
    // coexists with a dead one.
    let wide = crate::profile::timed("hst.master_shadow", || {
        use rayon::prelude::*;
        // PARALLEL, and bit-identical: both are pure per-element maps with no
        // reduction, so no field sum is reassociated and `collect()` keeps index
        // order. (The third pass, `cast_values`, is parallelised at its own
        // definition in `cast.rs` so every caller gets it, not just this one.)
        let field: Vec<B> = crate::profile::timed("sub.commit.shadow.to_field", || {
            fp8.par_iter().map(|q| q.to_field::<B>()).collect()
        });
        let tiny = fixed_point_to_field::<B>(false, 1, master_frac);
        let wide: Vec<B> = crate::profile::timed("sub.commit.shadow.add_ulp", || {
            field.par_iter().map(|&v| v + tiny).collect()
        });
        let round_trip = crate::profile::timed("sub.commit.shadow.cast_values", || {
            crate::cast::cast_values::<B, Fp8>(&wide, master_frac)
        });
        crate::profile::timed("sub.commit.shadow.asserts", || {
            assert_eq!(
                round_trip, fp8,
                "the fp8 shadow must be the ROUNDED master, or the tie proves the wrong thing"
            );
            assert_ne!(wide, field, "master ≠ shadow, or the master MLE claim is vacuous");
        });
        wide
    });
    // HANDED OVER, not lent: the Ligero prover state adopts `wide`'s allocation
    // and `Master::wide()` reads it back out. `commit(pcs, &wide, ..)` would copy
    // it (`sub.commit.msgcopy`) and leave two live copies of every master weight
    // for the rest of the step.
    let (prover, c) = MultilinearPcs::<B>::commit_owned(pcs, wide, n_vars);
    crate::profile::timed("sub.commit.master_struct", || Master { fp8, prover, c })
}

/// **THE OTHER DIRECTION**, and the one a chained RUN needs: the fp8 shadow OF a
/// wide master, rather than a master invented around a shadow.
///
/// [`master_from_shadow`] goes shadow → master, which is what a fixture does when
/// it makes a model up. Step `t+1` of a run has the opposite problem, and
/// `TRAINING_STATEMENT.md` §3.3 named it as the reason the run-level positive
/// control stopped at ONE step:
///
/// > For step `t+1` to be honest its masters must be exactly step `t`'s `W'` with
/// > `round_fp8(W')` as their shadow, and the fixture's `master_from_shadow`
/// > builds a master from a shadow, not the other way round: it needs a
/// > `master_from_wide`.
///
/// `W' = W − lr·grad` exists only as wide field values, and its shadow is
/// whatever it rounds to. So the invariant `round_fp8(master) == shadow` is not
/// asserted here the way `master_from_shadow` asserts it — it is CONSTRUCTED,
/// because this function *is* the rounding.
///
/// **CHECKED, deliberately** — and this is where the multi-step run actually
/// stops, so read the bound carefully.
///
/// `cast_values` does not round an arbitrary field element onto the fp8 grid. It
/// DECOMPOSES the element at `master_frac` first
/// (`cast::decompose_for_cast_at`), which requires the value to be an exact
/// dyadic there with a magnitude of at most 64 bits, and PANICS otherwise. So a
/// master is not "any committed vector": it is a vector every element of which
/// has an exact `m·2^-master_frac` form within 64 bits.
///
/// This function is that same decomposition with the panic turned into a value,
/// **at the VERIFIER's budget rather than the prover's**. The two differ, and the
/// difference is worth stating because it costs a confusing failure two arguments
/// downstream:
///
/// | side | bound | where |
/// |---|---|---|
/// | prover | `mag < 2^64` | `cast::decompose_for_cast_at` passes `64` |
/// | verifier | `mag < 2^62` | `cast::magnitude_in_budget` uses `scale::MANTISSA_BITS` |
///
/// So there is a two-bit window in which the prover emits a reveal the verifier
/// then refuses. That is fail-closed — a completeness gap, not a soundness one —
/// but it means the bound that decides whether a master EXISTS is 62, and a
/// precondition checked at 64 reports success and then fails inside the tie.
///
/// `TRAINING_STATEMENT.md` §3.3 called the precondition "a fixture whose `W'`
/// stays inside fp8 range". That is the wrong quantity; fp8 saturation is
/// harmless (`quantize_dyadic` clamps). The binding constraint is the
/// DECOMPOSITION, and `W' = W − lr·grad` inherits the gradient's dyadic scale
/// because nothing re-quantizes the master. See `CHAINED_RUN_ARTEFACT.md`.
///
/// `Err(i)` names the first element that does not decompose.
pub fn master_shadow(wide: &[B], master_frac: u32) -> Result<Vec<Fp8>, usize> {
    let p2 = crate::wide::pow2::<B>(master_frac as i32);
    if let Some(i) = (0..wide.len()).find(|&i| {
        crate::wide::decompose_exact_dyadic_at(wide[i], p2, crate::scale::MANTISSA_BITS).is_none()
    }) {
        return Err(i);
    }
    // Every element decomposes, so `cast_values` cannot hit its panic — and
    // going through it rather than re-implementing the quantizer is what keeps
    // the shadow bit-identical to every other cast in the tree.
    Ok(crate::cast::cast_values::<B, Fp8>(wide, master_frac))
}

/// Commit a wide master and pair it with the shadow [`master_shadow`] derived
/// from it.
///
/// `fp8` is borrowed rather than owned because [`Master`] borrows it — see that
/// struct's `fp8` field for why it stopped owning a third copy of every weight.
/// The caller therefore keeps the shadow alive; in a chained run it has to
/// anyway, since the NEXT step's forward multiplies by it.
pub fn master_from_wide<'a>(
    pcs: &LigeroPcs,
    wide: Vec<B>,
    fp8: &'a [Fp8],
    n_vars: usize,
) -> Master<'a> {
    assert_eq!(wide.len(), 1usize << n_vars, "master shape");
    assert_eq!(fp8.len(), wide.len(), "the shadow must have one entry per master weight");
    let (prover, c) = MultilinearPcs::<B>::commit_owned(pcs, wide, n_vars);
    Master { fp8, prover, c }
}

/// **THE OPTIMIZER**: `W' = W − lr·grad` for every master, as wide field values,
/// in the canonical [`master_commitments_flat`] / [`output_claims`] order, paired
/// with each master's `n_vars`.
///
/// It commits nothing. Committing is the caller's, because a one-step harness and
/// a chained RUN want different things from the result: the harness only needs
/// the roots for `TrainStepCommitments::next`, while a run also needs the SHADOW
/// ([`master_shadow`]) — step `t+1` multiplies by it — and then commits the same
/// buffer as its own input master.
///
/// It lives here, and not in a driver, because there must be ONE definition of
/// the update. It was `#[cfg(test)]`-private until the multi-step run needed it,
/// and a bench or a binary re-deriving `W'` slightly differently from the gate is
/// a bench proving a different statement — the failure `model_silu_index_spec`'s
/// doc records, one struct over.
///
/// The embedding is the only interesting row: the tied master takes BOTH
/// gradients, `grad_E = scatter(grad_x0) + transpose(grad_W_unemb)`, which is the
/// buffer form of the `eprime_at = W'_scatter + W'_head − W` fold the verifier
/// checks as a scalar.
#[allow(clippy::too_many_arguments)]
pub fn post_update_masters_wide(
    p: &mut GpuPipeline,
    dims: InferenceDims,
    lr: B,
    ids: &[usize],
    emb_master: &Master<'_>,
    layer_masters: &[LayerMasters<'_>],
    bwd: &[LayerBwd],
    hb: &HeadBwd,
) -> Vec<(Vec<B>, usize)> {
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let step = |w: &[B], g: &[B]| -> Vec<B> {
        assert_eq!(w.len(), g.len(), "W' shape");
        w.iter().zip(g).map(|(m, gr)| *m - lr * *gr).collect()
    };
    let grad_x0_dev = p.upload_base(&bwd[0].grad_x_h);
    let g_scatter_dev = embed::scatter_grad_emb(p, &grad_x0_dev, ids, ns, nm, nv);
    let g_scatter = p.materialize(&g_scatter_dev);
    let g_head = transpose_rowmajor(&hb.grad_w_unemb, dims.dm(), dims.vocab());
    let grad_emb: Vec<B> = g_scatter.iter().zip(&g_head).map(|(a, b)| *a + *b).collect();

    let mut bufs: Vec<(Vec<B>, usize)> = vec![(step(emb_master.wide(), &grad_emb), nv + nm)];
    for (l, lm) in layer_masters.iter().enumerate() {
        let lb = &bwd[l];
        for (m, g) in lm.wq.iter().zip(&lb.attn_out.grad_wq) {
            bufs.push((step(m.wide(), g), nm + nd));
        }
        for (m, g) in lm.wo.iter().zip(&lb.attn_out.grad_wo) {
            bufs.push((step(m.wide(), g), nd + nm));
        }
        for (m, g) in lm.wk.iter().zip(&lb.attn_out.grad_wk) {
            bufs.push((step(m.wide(), g), nm + nd));
        }
        for (m, g) in lm.wv.iter().zip(&lb.attn_out.grad_wv) {
            bufs.push((step(m.wide(), g), nm + nd));
        }
        for (m, g) in [
            (&lm.gate, &lb.mlp.grad_wgate),
            (&lm.up, &lb.mlp.grad_wup),
            (&lm.down, &lb.mlp.grad_wdown),
        ] {
            let gh = p.materialize(g);
            bufs.push((step(m.wide(), &gh), nm + nff));
        }
    }
    bufs
}

/// Every master of one layer.
pub struct LayerMasters<'a> {
    pub wq: Vec<Master<'a>>,
    pub wo: Vec<Master<'a>>,
    pub wk: Vec<Master<'a>>,
    pub wv: Vec<Master<'a>>,
    pub gate: Master<'a>,
    pub up: Master<'a>,
    pub down: Master<'a>,
}

/// The verifier's view of one layer's masters.
pub struct LayerMasterCommitments {
    pub wq: Vec<LigeroCommitment>,
    pub wo: Vec<LigeroCommitment>,
    pub wk: Vec<LigeroCommitment>,
    pub wv: Vec<LigeroCommitment>,
    pub gate: LigeroCommitment,
    pub up: LigeroCommitment,
    pub down: LigeroCommitment,
}

impl LayerMasters<'_> {
    pub fn commitments(&self) -> LayerMasterCommitments {
        LayerMasterCommitments {
            wq: self.wq.iter().map(|m| m.c.clone()).collect(),
            wo: self.wo.iter().map(|m| m.c.clone()).collect(),
            wk: self.wk.iter().map(|m| m.c.clone()).collect(),
            wv: self.wv.iter().map(|m| m.c.clone()).collect(),
            gate: self.gate.c.clone(),
            up: self.up.c.clone(),
            down: self.down.c.clone(),
        }
    }
}

/// Every commitment a step's transcript is seeded from, in the CANONICAL order
/// [`seed_transcript`] absorbs them.
pub struct TrainStepCommitments {
    /// The TIED embedding/unembedding master (`Vocab × dm`).
    pub emb: LigeroCommitment,
    /// The `x_final` activation anchor (`S × dm`).
    pub x_final: LigeroCommitment,
    /// The `x0` activation anchor (`S × dm`) — where the FORWARD chain lands.
    /// `None` only when the chain is switched off ([`Joins::NO_CHAIN`]).
    ///
    /// It is an ANCHOR: on its own it binds the forward chain to a fixed input
    /// and says nothing about that input being `gather(E_fp8)` of the tied
    /// embedding master. What says that is [`Joins::embed_gather`], which reduces
    /// the chain's `x0` claim through the gather and carries the resulting
    /// `E_fp8` view into the tied master's fused tie. Both run under
    /// [`Joins::ALL`]; the anchor is not redundant (it pins WHICH input) and the
    /// gather is not optional (it pins WHOSE rows).
    pub x0: Option<LigeroCommitment>,
    pub layers: Vec<LayerMasterCommitments>,
    /// **THE STEP CHAIN'S OUTPUT LINK** (`TRAINING_CROSS_STEP.md`): the
    /// commitments to the POST-update masters `W' = W − lr·grad`, in the flat
    /// canonical order of [`master_commitments_flat`] — the tied embedding
    /// first, then each layer's `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
    ///
    /// These are not new objects. They are the commitments step `t+1` makes to
    /// ITS OWN input masters, computed one step early and carried in step `t`'s
    /// statement, so a chain of `N` steps still pays `N+1` master commitments
    /// rather than `2N`. [`chains`] is the link: step `t`'s `next` must be, root
    /// for root, step `t+1`'s own master commitments.
    ///
    /// `None` runs the UNCHAINED protocol — the one that existed before this
    /// field, transcript-byte-identical to it (see [`seed_transcript`]) — under
    /// which a prover may present N individually valid step proofs that are not
    /// a run. [`VerifyPolicy::CHAINED`] is what refuses that.
    pub next: Option<Vec<LigeroCommitment>>,
}

/// Every master commitment of a step's statement, flattened in the ONE canonical
/// order the chain uses: the tied embedding, then each layer's
/// `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
///
/// This is the INPUT side. [`TrainStepCommitments::next`] is the OUTPUT side, in
/// the identical order, which is what makes [`chains`] a plain zip.
pub fn master_commitments_flat(c: &TrainStepCommitments) -> Vec<&LigeroCommitment> {
    let mut v = vec![&c.emb];
    for lc in &c.layers {
        v.extend(layer_master_commitments(lc));
    }
    v
}

/// The inverse of [`master_commitments_flat`]: split a flat master-commitment
/// list back into the tied embedding and the per-layer groups.
///
/// This is how a chain DRIVER turns step `t`'s [`TrainStepCommitments::next`]
/// into step `t+1`'s `emb` and `layers` — i.e. how the commitment gets REUSED
/// instead of remade. Returns `None` on a length that is not
/// `1 + L·(2·nq + 2·nkv + 3)`.
pub fn master_commitments_unflatten(
    dims: InferenceDims,
    flat: &[LigeroCommitment],
) -> Option<(LigeroCommitment, Vec<LayerMasterCommitments>)> {
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let per = 2 * nq + 2 * nkv + 3;
    if flat.len() != 1 + dims.n_layers * per {
        return None;
    }
    let take = |o: usize, n: usize| flat[o..o + n].to_vec();
    let layers = (0..dims.n_layers)
        .map(|l| {
            let o = 1 + l * per;
            LayerMasterCommitments {
                wq: take(o, nq),
                wo: take(o + nq, nq),
                wk: take(o + 2 * nq, nkv),
                wv: take(o + 2 * nq + nkv, nkv),
                gate: flat[o + 2 * nq + 2 * nkv].clone(),
                up: flat[o + 2 * nq + 2 * nkv + 1].clone(),
                down: flat[o + 2 * nq + 2 * nkv + 2].clone(),
            }
        })
        .collect();
    Some((flat[0].clone(), layers))
}

/// **THE CHAIN LINK.** Does `next` start from the weights `prev` says it
/// produced?
///
/// Root-for-root equality between `prev.next` (the post-update masters `prev`
/// committed and OPENED at the published `W'` points) and `next`'s own input
/// masters. Nothing else: this is a caller-side comparison of two statements, it
/// touches no transcript, and it costs one 32-byte memcmp per master.
///
/// What makes it mean anything is the OTHER half, which is in the argument:
/// `verify_train_step_sound` opens `prev.next` at the squeezed `W'` points and
/// checks the values are the published `W'`. Without that half this predicate
/// compares two prover-chosen roots and says nothing — the `DecodeModel::continues`
/// failure, one directory over. With it, `false` here means the two steps are not
/// consecutive.
///
/// Returns `false` — never panics — on an absent or wrong-length `prev.next`.
pub fn chains(prev: &TrainStepCommitments, next: &TrainStepCommitments) -> bool {
    let Some(out) = &prev.next else { return false };
    let inp = master_commitments_flat(next);
    out.len() == inp.len() && out.iter().zip(inp).all(|(a, b)| a.root == b.root)
}

/// Seed the step's ONE transcript from EVERY commitment, in a fixed canonical
/// order, before any challenge is squeezed (obligation 1).
pub fn seed_transcript(pcs: &LigeroPcs, c: &TrainStepCommitments, t: &mut Transcript) {
    MultilinearPcs::<B>::absorb_commitment(pcs, &c.emb, t);
    MultilinearPcs::<B>::absorb_commitment(pcs, &c.x_final, t);
    if let Some(x0) = &c.x0 {
        MultilinearPcs::<B>::absorb_commitment(pcs, x0, t);
    }
    for lc in &c.layers {
        for w in lc.wq.iter().chain(&lc.wo).chain(&lc.wk).chain(&lc.wv) {
            MultilinearPcs::<B>::absorb_commitment(pcs, w, t);
        }
        for w in [&lc.gate, &lc.up, &lc.down] {
            MultilinearPcs::<B>::absorb_commitment(pcs, w, t);
        }
    }
    // The OUTPUT masters, LAST and only when the chain is on. Last so that an
    // unchained step's transcript is byte-identical to the pre-chain protocol's
    // (no fingerprint in the tree rebaselines until a caller opts in); before the
    // first challenge because the `W'` points are squeezed from this seed, and a
    // prover who committed `W'` after seeing them could commit any polynomial
    // that merely AGREES with `W'` at those points.
    if let Some(next) = &c.next {
        for w in next {
            MultilinearPcs::<B>::absorb_commitment(pcs, w, t);
        }
    }
}

/// One squeezed `W'` point per master, in the canonical order (obligation 2).
pub struct WPrimePoints {
    /// The TIED master, in EMBEDDING layout `[dm ‖ Vocab]`.
    pub emb: Vec<E>,
    pub layers: Vec<LayerWPrimePoints>,
}

pub struct LayerWPrimePoints {
    pub wq: Vec<Vec<E>>,
    pub wo: Vec<Vec<E>>,
    pub wk: Vec<Vec<E>>,
    pub wv: Vec<Vec<E>>,
    pub gate: Vec<E>,
    pub up: Vec<E>,
    pub down: Vec<E>,
}

fn squeeze_point(t: &mut Transcript, n: usize) -> Vec<E> {
    (0..n).map(|_| challenge_goldilocks2(t)).collect()
}

/// Squeeze every post-update weight point from the seeded transcript. THE D1 FIX:
/// in T8/T11/T12/T13 (and in the host unit tests) these are caller-chosen
/// randoms; here they are Fiat–Shamir.
pub fn squeeze_wprime_points(dims: InferenceDims, t: &mut Transcript) -> WPrimePoints {
    let (ns_m, nd, nf, nv) =
        (dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let emb = squeeze_point(t, ns_m + nv);
    let layers = (0..dims.n_layers)
        .map(|_| LayerWPrimePoints {
            wq: (0..dims.n_q_heads).map(|_| squeeze_point(t, ns_m + nd)).collect(),
            wo: (0..dims.n_q_heads).map(|_| squeeze_point(t, nd + ns_m)).collect(),
            wk: (0..dims.n_kv_heads).map(|_| squeeze_point(t, ns_m + nd)).collect(),
            wv: (0..dims.n_kv_heads).map(|_| squeeze_point(t, ns_m + nd)).collect(),
            gate: squeeze_point(t, ns_m + nf),
            up: squeeze_point(t, ns_m + nf),
            down: squeeze_point(t, nf + ns_m),
        })
        .collect();
    WPrimePoints { emb, layers }
}

/// Swap the two halves of a claim point — the free transform for a transpose
/// (`Eᵀ(a‖b) = E(b‖a)` in row-major). Used by the tied fold and by the
/// `Kᵀ`-claim join of the softmax forward close.
pub fn transpose_point(point: &[E], n_low: usize) -> Vec<E> {
    let (lo, hi) = point.split_at(n_low);
    hi.iter().chain(lo).copied().collect()
}

// ---------------------------------------------------------------------------
// Row scales. The rsqrt certificate is BINDING since `f3b33f0` (obligation 7), so
// every RMSNorm the backward differentiates must have been run with the TRUE
// per-row rsqrt at its own `RmsNormParams`.
// ---------------------------------------------------------------------------

/// `r[i] = rsqrt(mean_square(row i) + eps)` at the params' fixed-point scale —
/// the number `reduce::check_rsqrt_approx` certifies against the revealed
/// `sum_sq`. This is the DEFINITION of `r`, computed here so the forward is run
/// with it; the backward re-derives it from its own reveal.
pub fn row_rsqrt(x: &[B], rms: &RmsNormParams, rows: usize) -> Vec<B> {
    let cols = 1usize << rms.n_col;
    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    let eps: B = fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(rms.n_col as i32));
    (0..rows)
        .map(|r| {
            let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps;
            // A clear failure here beats a modular wrap several frames down: the
            // per-row mean-square must survive as an INTEGER at `ms_frac`, i.e.
            // `Σ (x·2^in_frac)² + eps < p`. When it does not, the activation's
            // `in_frac` has run away (typically because a row-scale frac leaked
            // into an activation that is then re-normalized) — a fixture/scale
            // problem, not an argument problem.
            assert!(
                matches!(crate::wide::decompose_exact_dyadic(s_field, ms_frac, 62), Some((false, _))),
                "row {r}: mean-square overflows its integer form at in_frac={} n_col={} \
                 (ms_frac={ms_frac}) — the activation's dyadic frac has run away",
                rms.in_frac,
                rms.n_col
            );
            let s_real = reduce::drmsnorm_s_real(s_field, ms_frac);
            let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            fixed_point_to_field::<B>(false, rm, rms.r_frac)
        })
        .collect()
}

/// The smallest dyadic frac at which every value of an activation is exact **with
/// a bounded magnitude**.
///
/// The bound is the whole point. `crate::wide::decompose_exact_dyadic(v, 0, 63)`
/// accepts `(p+1)/2` — the field image of `½` — as "the integer 4.6e18", so an
/// UNBOUNDED finest-frac scan ALIASES genuine fractions onto `in_frac = 0`. That
/// is harmless for a cast argument (which only needs *an* exact frac) but fatal
/// for an RMSNorm certificate: `sum_sq` is then read at the wrong scale and its
/// integer form wraps mod p. This scan caps magnitudes at 2^30, so
/// `Σ (x·2^f)²` over a row stays far inside the field for any realistic
/// `d_model`. The inference forward's twin
/// (`resident::model::faithful_inference::finest_dyadic_frac`) has since been bounded the
/// same way (`FINEST_FRAC_MAG_BITS = 32`); this one is kept because the RMSNorm
/// certificate wants the tighter magnitude, not because the forward still
/// aliases.
///
/// `in_frac` is a PUBLIC proof parameter — it only has to be a frac at which the
/// buffer really is an exact dyadic — so choosing it here rather than reusing the
/// forward's cast frac changes nothing the argument depends on.
pub fn activation_frac(vals: &[B]) -> u32 {
    const MAG_BITS: u32 = 30;
    for f in 0..=62u32 {
        if vals
            .iter()
            .all(|&v| crate::wide::decompose_exact_dyadic::<B>(v, f, MAG_BITS).is_some())
        {
            return f;
        }
    }
    // Diagnostic: report the loosest frac that IS exact and how big it gets, so a
    // fixture whose dynamic range has run away says which end blew up.
    for f in 0..=62u32 {
        let mags: Option<Vec<u64>> = vals
            .iter()
            .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, f, 62).map(|(_, m)| m))
            .collect();
        if let Some(m) = mags {
            panic!(
                "activation needs frac {f} and magnitude up to {} bits (> {MAG_BITS}) — dynamic range too wide; first values {:?}",
                64 - m.iter().max().copied().unwrap_or(0).leading_zeros(),
                &m[..8.min(m.len())]
            );
        }
    }
    panic!("activation is not a bounded dyadic at any frac <= 62 — the scale has run away");
}

fn rms_params(n_model_vars: usize, in_frac: u32, r_frac: u32, accuracy_bits: u32) -> RmsNormParams {
    RmsNormParams { n_col: n_model_vars, in_frac, r_frac, eps_magnitude: 1, accuracy_bits }
}

/// Pick an RMSNorm's PUBLIC parameters and its certified row scales together, so
/// that [`crate::reduce::check_rsqrt_approx`] — the verifier the composition
/// actually runs — accepts every row.
///
/// ## `in_frac` is NOT a free scan dimension — a measured finding
///
/// The previous version of this helper scanned `in_frac` upward on the premise
/// (recorded in its doc comment) that "raising `in_frac` by one divides the
/// interpreted activation by two and the mean-square by four, so a short scan
/// always finds one" where `r = round(1/√s)` is an INTEGER. That premise is
/// FALSE for a field-valued activation, and the scan it justified was reading
/// field wraparound as success:
///
/// `x` is a vector of FIELD elements that already carry their scale, so
/// `s_field = Σx²/n + eps` is a fixed field element. Re-declaring `in_frac = j`
/// only changes the frac at which `s_field` is DECOMPOSED, and
/// `s_field·2^(2j+n_col)` = `Σm² · 4^(j−f0) + 1` — so the recovered real value
/// `mag·2^-ms_frac` is `Σm²·2^-(2f0+n_col)`, **independent of `j`**. The scan's
/// predicate can therefore never flip from false to true by raising `j`… except
/// when `Σm²·4^(j−f0)` exceeds `p` and the decomposition ALIASES onto an
/// unrelated small integer. MEASURED at the gate's own dims: the layer-1 MLP
/// site (true `f0 = 4`, row values ≈ 10 and ≈ 464) was assigned `in_frac = 33`
/// with `r = 23`, a "row scale" derived from a wrapped mean-square, and the
/// eight-config sweep only noticed because one of those aliased residuals landed
/// above the field's centered bound (see below).
///
/// So `in_frac` is now [`activation_frac`]`(x)` — the activation's own finest
/// bounded frac — full stop.
///
/// ## What the certificate can actually carry, and why `r_frac > 0`
///
/// With `in_frac` pinned, the only freedom left is `r_frac = k`, and it is not
/// optional: `r = round(2^k/√s)·2^-k` is an integer only when the row RMS is
/// ≲ 1.4, which no real activation satisfies.
///
/// **The upper bound on `k` used to be the field's, and is not any more.** While
/// the residual `r²s − 1` was REVEALED as a u64 at `2k + ms_frac` fractional
/// bits, a residual magnitude above `(p−1)/2 ≈ 2^63` did not merely lose
/// precision — [`crate::wide::decompose_exact_dyadic`] centers, so it came back
/// with the WRONG SIGN and the verifier's identity rejected it, giving a real
/// upper bound of roughly `2^(k + ms_frac)/ρ < 2^63` (`ρ = 1/√s`). That is the
/// wall this search was built to walk away from, and it is the same wall that
/// broke the real-checkpoint `final_norm` (`residual_frac_bits = 81`, honest
/// residual ~1.6e20). The residual is no longer revealed: the verifier
/// recomputes it in u128, so the only remaining bound is
/// `2k + ms_frac < 127`, which the loop below already enforces. The search is
/// kept because it also rejects a `k` too SMALL to give the row scale any
/// significant bits, and because asking the real prover/verifier pair beats
/// re-deriving a float band — but it should now find `k_want` on the first try.
///
/// Rather than re-derive that band in floating point, this helper runs the real
/// pair: [`crate::reduce::prove_rsqrt_approx`] to produce the certificate the
/// prover would emit, then [`crate::reduce::check_rsqrt_approx`] to ask the
/// verifier whether it accepts it. `k` is the smallest frac giving every row at
/// least [`TARGET_SCALE_BITS`] significant bits of row scale, walked down (and
/// then up) until that pair agrees. A site with no such `k` panics HERE, with
/// its numbers, instead of shipping a proof that fails deep inside the layer
/// loop.
///
/// ## The forward no longer has to be told — and the shim that told it is GONE
///
/// **This paragraph used to say the opposite, and it was stale.** The historical
/// claim was: the shipped resident forward casts `n1 = x·r` to fp8 at the
/// caller's declared `x_frac`, i.e. it assumes `r_frac = 0`, so
/// [`derive_row_scales`] passes `x_frac + r_frac` as the layer's input frac to
/// make `n1`'s declaration come out right.
///
/// The dyadic rework converted that site. `attn_block_forward_resident` now
/// computes the row-scaled frac ITSELF, analytically:
///
/// ```text
///   r_frac  = scale::leaf_frac(r)                  // the row scale is a class-1 leaf
///   n1_frac = scale::rowscale(x_frac, r_frac)      // = x_frac + r_frac
/// ```
///
/// so a caller that ALSO pre-adds `r_frac` to `x_frac` gets
/// `x_frac + 2·r_frac` — `n1` over-declared by exactly `r_frac`. Measured on the
/// training fixture: declared 12 against a true 8, with `r_frac = 4`.
///
/// Over-declaring is not immediately fatal — `Dyadic::quantize_dyadic` is
/// invariant under an exact `(mag, frac)` rescale, so the fp8 image is unchanged
/// and the proof still verifies — which is exactly why a stale shim of this shape
/// survives. What it costs is `r_frac` bits of the 62-bit mantissa budget at
/// every attention site, on the path whose budget is already the tightest thing
/// in the system. The caller now passes `frac` unchanged and lets the forward
/// derive `n1_frac`; there is one mechanism, in one place.
/// **THE SAME CONSTANT AS THE INFERENCE PATH**, re-exported rather than
/// re-declared. This rule — a PER-SITE row-scale exponent giving every row a
/// fixed number of SIGNIFICANT bits, instead of one global frac — is why the
/// training twin never had wall #4, and the inference harness's pinned
/// `ZKML_R_FRAC` is why it did. Two copies of a rule that one path had right and
/// the other had wrong is the `fix-one-grep-for-siblings` shape exactly, so there
/// is now one definition (`scale::ROW_SCALE_TARGET_BITS`) and `rms_site` picks
/// its `k_want` with the shared `scale::row_scale_frac`.
/// The DEFAULT target — [`TrainStepSetup::row_scale_bits`] is what `rms_site`
/// actually reads, so a real-checkpoint run can sweep it; this is the value to
/// pass unless you are measuring.
pub const TARGET_SCALE_BITS: u32 = crate::scale::ROW_SCALE_TARGET_BITS;

fn rms_site(
    x: &[B],
    n_model_vars: usize,
    rows: usize,
    accuracy_bits: u32,
    target_scale_bits: u32,
) -> (RmsNormParams, Vec<B>) {
    rms_site_at(x, n_model_vars, rows, accuracy_bits, target_scale_bits, 0, None)
}

/// [`rms_site`] with the site's `r_frac` moved by `r_frac_delta` binades — and
/// the row scale RE-DERIVED at the moved frac, so the site stays internally
/// consistent.
///
/// **`0` on every production path.** It exists because
/// `VERIFIER_BOUNDARY.md` finding #7 is that `RmsNormParams::r_frac` is the one
/// field of the struct with no equality row, and the argued reason for leaving
/// it absorbed-only is that "once `in_frac` is pinned, clause (4) makes every
/// accepted `(r_mag, r_frac)` denote the same real `r`". That argument is not
/// testable without a prover that actually declares a different one. See
/// [`tests::the_rmsnorm_r_frac_argument_holds_and_here_is_why`].
///
/// **`pub` since `BREAK3_RIDERS.md` §2.4.** It is the ONE derivation in the tree
/// that cannot return a row scale its own certificate refuses — it SEARCHES
/// rather than pinning `k` — and the inference path needs exactly that before
/// the row-scale certificate can be wired
/// (`resident::model::faithful_inference::certified_row_scale_rule`). It stays a
/// prover-side witness builder (it needs `f64` square roots), so publishing it
/// does not touch the TCB.
///
/// `in_frac`: `None` DERIVES it with [`activation_frac`] — the training path's
/// behaviour, and the only option there, because a training activation carries
/// no declared exponent. `Some(f)` uses the caller's PUBLIC one, which the
/// INFERENCE path must pass: the row-scale certificate reads the mean square at
/// `ms_frac = 2·in_frac + n_col`, so a derivation at a different `in_frac` from
/// the verifier's certifies `r` against a mean square `2^(2Δ)` out, and the
/// verifier refuses an honest scale. Same value on both sides or neither.
pub fn rms_site_at(
    x: &[B],
    n_model_vars: usize,
    rows: usize,
    accuracy_bits: u32,
    target_scale_bits: u32,
    r_frac_delta: u32,
    in_frac: Option<u32>,
) -> (RmsNormParams, Vec<B>) {
    let in_frac = in_frac.unwrap_or_else(|| activation_frac(x));
    let cols = 1usize << n_model_vars;
    let ms_frac = 2 * in_frac + n_model_vars as u32;
    let eps: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(n_model_vars as i32));

    // Per-row mean-square, as the certificate reads it. `activation_frac` bounds
    // the magnitudes to 2^30, so `Σ m²` over a row is far inside the field and
    // this decomposition is the TRUE integer form, not a wrapped one.
    let per_row: Vec<(B, f64)> = (0..rows)
        .map(|r| {
            let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps;
            assert!(
                matches!(crate::wide::decompose_exact_dyadic(s_field, ms_frac, 62), Some((false, m)) if m > 0),
                "row {r}: mean-square is not a positive integer at in_frac={in_frac} \
                 n_col={n_model_vars} (ms_frac={ms_frac}) — the activation's dyadic frac has run away",
            );
            (s_field, reduce::drmsnorm_s_real(s_field, ms_frac))
        })
        .collect();

    // The smallest `k` that gives EVERY row at least `TARGET_SCALE_BITS` bits of
    // row scale — `scale::row_scale_frac`, the SHARED rule (see the constant's
    // note; this is the rule the inference path was missing). The certificate is
    // then asked about `k`, `k−1`, … `0`, and only then about `k+1 …` (bigger `k`
    // = bigger residual = closer to the wall).
    let rms: Vec<f64> = per_row.iter().map(|&(_, s)| s.sqrt()).collect();
    let k_want = crate::scale::row_scale_frac(&rms, target_scale_bits)
        .map_or(0, |f| f.get());
    let order = (0..=k_want).rev().chain(k_want + 1..=k_want + 24);
    for k in order {
        if 2 * k + ms_frac >= 127 {
            continue;
        }
        let ok = per_row.iter().all(|&(s_field, s_real)| {
            // NON-panicking probe: this is a search, so a candidate `k` that the
            // verifier rejects must come back as `false`, not as the
            // `prove_rsqrt_approx` liveness panic.
            let rm = crate::reduce::rsqrt_magnitude(s_real, k);
            rm >= 1
                && crate::reduce::check_rsqrt_approx(
                    s_field, rm, k, ms_frac, accuracy_bits,
                    rms_params(n_model_vars, in_frac, k, accuracy_bits).s_mag_bits::<B>(),
                )
        });
        if ok {
            let rms = rms_params(n_model_vars, in_frac, k + r_frac_delta, accuracy_bits);
            let rf = row_rsqrt(x, &rms, rows);
            return (rms, rf);
        }
    }
    panic!(
        "no r_frac in 0..={} makes the rsqrt certificate accept this RMSNorm site \
         (in_frac={in_frac}, ms_frac={ms_frac}, accuracy_bits={accuracy_bits}, \
          row mean-squares {:?}) — no scale keeps r ≥ 1 while `r²s−1` stays inside \
          the 2^-accuracy_bits band (the residual's own u64 wall is gone; this is \
          now an accuracy failure, so suspect `accuracy_bits` or the activation)",
        k_want + 24,
        per_row.iter().map(|&(_, s)| s).collect::<Vec<_>>(),
    );
}

// ---------------------------------------------------------------------------
// Inputs.
// ---------------------------------------------------------------------------

/// One layer's fp8 weights (the shadows the forward multiplies by) plus its
/// public SiLU table. Row scales are NOT here: they are derived from the
/// activations by [`derive_row_scales`].
#[derive(Clone)]
pub struct LayerFp8 {
    pub wq: Vec<Vec<Fp8>>,
    pub wo: Vec<Vec<Fp8>>,
    pub wk: Vec<Vec<Fp8>>,
    pub wv: Vec<Vec<Fp8>>,
    pub wgate: Vec<Fp8>,
    pub wup: Vec<Fp8>,
    pub wdown: Vec<Fp8>,
    pub silu_table: Vec<B>,
}

/// Everything a proven optimizer step is about.
pub struct TrainStepSetup<'a> {
    pub dims: InferenceDims,
    /// The embedded input (`S × dm`), an exact dyadic at `x0_frac`.
    pub x0: &'a [B],
    pub x0_frac: u32,
    /// **WHICH STEP OF THE RUN THIS IS.** Absorbed by
    /// [`absorb_train_public_metadata`] alongside the batch commitment, and the
    /// verifier's copy is [`TrainStepPublic::step`].
    ///
    /// Without it a chain of steps is a WALK rather than a path: a step whose
    /// weights do not move is a self-loop that can be traversed as many times as
    /// the prover likes, inflating a claimed step count or FLOPs total.
    /// `TRAINING_CROSS_STEP.md` §6.2 deferred it so its Fiat–Shamir rebaseline
    /// could be paid together with the anchor's; this is that change.
    pub step: u64,
    /// The target token ids driving both the CE loss and the embedding scatter
    /// (len `S`), plus the blinding salt of their published commitment.
    ///
    /// The PROVER holds the plaintext; the STATEMENT
    /// ([`TrainStepPublic::tokens`]) holds only
    /// [`TokenOpening::commitment`] of it.
    pub tokens: TokenOpening<'a>,
    pub layers: &'a [LayerFp8],
    /// The TIED embedding/unembedding fp8 shadow, `Vocab × dm` (row-major). The
    /// unembedding is its transpose.
    pub emb_fp8: &'a [Fp8],
    pub rope_cfg: &'a RopeConfig,
    pub lr: B,
    pub master_frac: u32,
    pub softmax_frac: u32,
    /// The rsqrt certificate's relative-accuracy target. See [`rms_site`]: the
    /// row-scale frac is forced to 0, so this is O(1)-accurate by construction.
    pub accuracy_bits: u32,
    /// How many SIGNIFICANT BITS every RMSNorm row scale must keep
    /// ([`crate::scale::row_scale_frac`]'s `target_bits`), from which
    /// [`rms_site`] derives each site's `r_frac`.
    ///
    /// This is the TRAINING twin of the inference bench's `ZKML_R_FRAC`, and it
    /// is the same quantity: the inference harness pinned one exponent
    /// everywhere and called it `r_frac`, which is wall #4; both paths now pick a
    /// PER-SITE exponent from a target number of significant bits. It is a
    /// parameter here rather than the bare [`crate::scale::ROW_SCALE_TARGET_BITS`]
    /// constant so a real-checkpoint run can sweep it — the fidelity of the
    /// normalizer is exactly what a real-dims budget measurement is about.
    /// [`crate::scale::ROW_SCALE_TARGET_BITS`] is the value to pass unless you
    /// are measuring.
    pub row_scale_bits: u32,
}

// ---------------------------------------------------------------------------
// The per-layer forward capture + row scales (the forward that gets proven is the
// forward that ships).
// ---------------------------------------------------------------------------

/// The captured forward of one step: the shipped
/// [`crate::resident::model::faithful_inference::run_forward_layers`] capture, plus the
/// row scales it was run with and the head's activations.
pub struct ForwardCapture {
    pub caps: Vec<LayerCapture>,
    pub attn_r: Vec<Vec<B>>,
    pub mlp_rf: Vec<Vec<B>>,
    pub attn_rms: Vec<RmsNormParams>,
    pub mlp_rms: Vec<RmsNormParams>,
    pub head_rms: RmsNormParams,
    pub head_rf: Vec<B>,
    pub x_final: Vec<B>,
    pub nf: Vec<B>,
    pub logits: Vec<B>,
}

/// Run the shipped forward, deriving each RMSNorm's row scales from the
/// activation it normalizes.
///
/// **Two passes per layer, on purpose.** The MLP's `rf` is the rsqrt of `xc`,
/// which only exists once the ATTENTION half of the same layer has run, but
/// `run_forward_layers` takes `mlp_rf` as an input. So each layer is run once
/// with a placeholder `mlp_rf` purely to learn `xc` (which does not depend on
/// `mlp_rf`), then run again with the true one; the second capture is the one
/// kept. Fixture-shaped cost, not argument cost — a production caller threads the
/// scale through the layer instead. `attn_r` needs no probe: it is the rsqrt of
/// the layer INPUT, known before the layer runs.
pub fn derive_row_scales(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
) -> ForwardCapture {
    derive_row_scales_with_edge(p, setup, false)
}

/// [`derive_row_scales`] with WALL #5b's MLP INPUT OPERAND EDGE made explicit.
///
/// Production passes `false`: this module's backward contracts the WIDE `normed`
/// for `grad_Wgate`/`grad_Wup` and joins `extras.normed` on that buffer, so
/// switching the forward's GEMM operand to the fp8 copy without moving those
/// would prove a weight gradient of a forward nobody ran.
///
/// The switch is a PARAMETER rather than a constant because "training never
/// carries an input edge" was, for the whole life of the second exponent
/// validator, an unexecutable premise — and a false one. A training step proved
/// with `input_edge = true` VERIFIED while
/// [`crate::resident::model::sound::validate_exponent_rows`]' five operand-edge rows
/// were skipped, and a per-tensor input scale eight binades off the buffer went
/// with it. The rows are shared code now, and this parameter is what makes that
/// executable instead of asserted (see
/// [`tests::a_training_proof_that_carries_an_input_operand_edge_is_validated`]).
pub fn derive_row_scales_with_edge(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    input_edge: bool,
) -> ForwardCapture {
    derive_row_scales_forged(p, setup, input_edge, 0)
}

/// [`derive_row_scales_with_edge`] with EVERY RMSNorm site's `r_frac`
/// over-declared by `r_frac_delta`, its row scale re-derived at that frac
/// ([`rms_site_at`]), and the whole forward run on the result — an internally
/// CONSISTENT prover that made a different precision choice.
///
/// `0` on every production path; `VERIFIER_BOUNDARY.md` finding #7's executable
/// handle. See [`tests::the_rmsnorm_r_frac_argument_holds_and_here_is_why`].
pub fn derive_row_scales_forged(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    input_edge: bool,
    r_frac_delta: u32,
) -> ForwardCapture {
    let dims = setup.dims;
    let (s, dm) = (dims.s(), dims.dm());
    let (nm, acc) = (dims.n_model_vars, setup.accuracy_bits);
    let rsb = setup.row_scale_bits;
    let ones = vec![B::from(1u64); s];

    // ---- THE WEIGHT REGISTRY'S INVALIDATION POINT -------------------------
    //
    // A training STEP begins here. `RESIDENT_PROVER_ARCH.md` says committed
    // weights are "registered ONCE at load and stay pinned across all
    // steps/tokens"; for INFERENCE that is true, and for TRAINING it is FALSE —
    // the masters move on every optimizer step, and a registry that survived one
    // would hand the PREVIOUS step's weights to this step's forward. The proof
    // would be internally consistent and would VERIFY, against the wrong model.
    //
    // Today every caller happens to build a fresh `GpuPipeline` per step, so
    // this is a no-op. That is exactly why it has to be here: the whole point of
    // the registry is that the pipeline SHOULD outlive the step (a GPU-resident
    // prover pins its weights in VRAM), and the day one does, this line is the
    // only thing between the change and a silently wrong model. Gate:
    // `a_second_step_on_a_reused_pipeline_must_not_reuse_the_first_steps_weights`.
    p.invalidate_weights();
    let mut cur = setup.x0.to_vec();
    let mut frac = setup.x0_frac;
    // LAYER 0's attention RMSNorm is the one row the verifier cannot derive off a
    // reveal: there is no cast reveal for `x0`, so `validate_train_exponents`
    // derives its `in_frac` from the STATEMENT's `x0_frac`. That is the same
    // number as `rms_site`'s `activation_frac(x0)` exactly when `x0_frac` is
    // x0's REALIZED frac — i.e. tight. It is not enough for `x0` to merely BE a
    // dyadic at `x0_frac`; every frac above the realized one has that property,
    // and every one of them costs `2·(x0_frac − realized)` bits of the layer-0
    // mean-square's headroom in the direction of the wrap `RmsNormParams`'
    // equality exists to refuse. Every caller already computes it as
    // `scale::leaf_frac(&x0)`. Assert it here, with the numbers, rather than
    // ship a step whose layer-0 RMSNorm the verifier declines.
    assert_eq!(
        activation_frac(setup.x0),
        setup.x0_frac,
        "x0_frac must be x0's REALIZED frac (`scale::leaf_frac(&x0)`), not merely A frac at \
         which x0 is an exact dyadic — the verifier derives layer 0's attention RMSNorm \
         in_frac from it by EQUALITY"
    );
    let (mut caps, mut attn_r, mut mlp_rf) = (Vec::new(), Vec::new(), Vec::new());
    let (mut attn_rms, mut mlp_rms) = (Vec::new(), Vec::new());

    for (l_idx, lf) in setup.layers.iter().enumerate() {
        // THE WEIGHT REGISTRY's model-layer base. `run_one_layer` re-enters the
        // shared forward with a ONE-ELEMENT slice, TWICE per layer (a probe and
        // the definitive run), so the loop index inside it is 0 for every layer.
        // Without this the registry would key layer 7's weights as layer 0's and
        // serve them accordingly — the silent wrong-model failure, not a slow
        // one. The debug fingerprint check in `upload_weight` is the gate.
        p.set_weight_site_layer(l_idx);
        let (a_rms, a_r) = rms_site_at(&cur, nm, s, acc, rsb, r_frac_delta, None);
        // `frac` is the frac of `x`, and that is ALL the forward wants: it derives
        // `n1_frac = scale::rowscale(x_frac, leaf_frac(r))` itself. Pre-adding
        // `a_rms.r_frac` here — which this shim used to do, on the premise that
        // the forward assumed `r_frac = 0` — double-counts it and over-declares
        // `n1` by exactly `r_frac` (measured 12 vs a true 8). See `rms_site`'s
        // "the forward no longer has to be told".
        debug_assert!(
            crate::scale::leaf_frac(&a_r).is_some_and(|f| f.get() <= a_rms.r_frac),
            "the row scale must be a class-1 dyadic leaf whose exponent the certificate's \
             declared r_frac bounds (the two differ when prove_rsqrt_approx returns an even \
             magnitude — same real number, reduced exponent)"
        );
        // Probe: learn `xc` (independent of mlp_rf), then the true scale.
        let probe = run_one_layer(p, &cur, frac, lf, &a_r, &ones, setup.rope_cfg, dims, input_edge);
        let xc_h = p.materialize(&probe.0.mlp.xc);
        let (m_rms, m_rf) = rms_site_at(&xc_h, nm, s, acc, rsb, r_frac_delta, None);
        // The definitive run.
        let (cap, out, out_frac) =
            run_one_layer(p, &cur, frac, lf, &a_r, &m_rf, setup.rope_cfg, dims, input_edge);
        debug_assert_eq!(p.materialize(&cap.mlp.xc), xc_h, "the probe must not move x2");
        cur = p.materialize(&out);
        frac = out_frac;
        caps.push(cap);
        attn_r.push(a_r);
        mlp_rf.push(m_rf);
        attn_rms.push(a_rms);
        mlp_rms.push(m_rms);
    }
    p.set_weight_site_layer(0);

    // ---- the head: rmsnorm(x_final) then the tied unembedding matmul ----
    let (head_rms, head_rf) = rms_site_at(&cur, nm, s, acc, rsb, r_frac_delta, None);
    let x_final = cur;
    let nf: Vec<B> = (0..s * dm).map(|i| x_final[i] * head_rf[i / dm]).collect();
    let unemb = unembed_field(setup.emb_fp8, dims);
    let voc = dims.vocab();
    // THE HEAD MATMUL, `nf (s×dm) · unemb (dm×Voc)`.
    //
    // Keyed (`hst.head.logits`) because at real 1B dims it is `s·dm·Voc =
    // 32·2048·131072 = 8.59e9` field multiplies — the single largest arithmetic
    // term in the whole forward, and until this key existed it was 100% of the
    // unkeyed residue's growth with vocab. `hst.` is a LEAF prefix
    // (`profile::TRAIN_LEAF_PREFIXES`), which is what it is: no keyed scope
    // nests under it.
    let logits = crate::profile::timed("hst.head.logits", || head_matmul(&nf, &unemb, s, dm, voc));
    ForwardCapture {
        caps, attn_r, mlp_rf, attn_rms, mlp_rms, head_rms, head_rf, x_final, nf, logits,
    }
}

/// `out (s×Voc) = nf (s×dm) · unemb (dm×Voc)`, row-major, in the base field.
///
/// # Why this is not the two-line nested loop it replaces
///
/// It was, until 2026-08-06:
///
/// ```ignore
/// for i in 0..s { for j in 0..voc {
///     logits[i*voc + j] = (0..dm).map(|k| nf[i*dm+k] * unemb[k*voc+j]).sum();
/// }}
/// ```
///
/// That is SERIAL and, worse, its innermost stride is `voc`. At the real
/// Llama-3.2-1B head (`s=32, dm=2048, Voc=131072`) the inner fold walks
/// `unemb` in 1 MiB steps, so every one of the `8.59e9` multiplies is a
/// separate cache line — the loop is DRAM-latency-bound on ONE core. That is
/// the shape of the "L=1 rung ran 6+ minutes with no bucket output" report:
/// this loop, and its two twins in [`head_backward_at`], are ~26e9 dependent
/// DRAM-latency multiplies before the first bucket can print.
///
/// # Bit-exactness — the ONLY property that matters here
///
/// The result is IDENTICAL, not merely equal to within rounding: Goldilocks is
/// a prime field, so `+` is exactly associative and commutative, and in any
/// case this accumulates the same products in the same ASCENDING `k` order the
/// `.sum()` did. Only the loop nesting (`k` hoisted above `j`, so the inner
/// stride is 1) and the row-level rayon split are new. `logits` feeds the
/// verifier-visible softmax/CE statement, so anything less than bit-identity
/// would change what is proven; the gate is
/// [`tests::the_head_matmul_is_bit_identical_to_the_serial_nest`].
fn head_matmul(nf: &[B], unemb: &[B], s: usize, dm: usize, voc: usize) -> Vec<B> {
    use rayon::prelude::*;
    debug_assert_eq!(nf.len(), s * dm);
    debug_assert_eq!(unemb.len(), dm * voc);
    let mut out = vec![B::from(0u64); s * voc];
    // One task per output ROW. `s` is the sequence length (32 at the reference
    // config), so this is 32-way — enough for the 16–28 vCPU boxes this runs
    // on, and each task streams `unemb` sequentially, which is the actual win.
    out.par_chunks_mut(voc).enumerate().for_each(|(i, row)| {
        for k in 0..dm {
            let a = nf[i * dm + k];
            let src = &unemb[k * voc..(k + 1) * voc];
            for (o, &w) in row.iter_mut().zip(src) {
                *o += a * w;
            }
        }
    });
    out
}

/// The fp8 unembedding `W_unemb = Eᵀ` (`dm × Vocab`) as field values.
///
/// Blocked + parallel over the output rows. The natural transpose
/// (`for v { for c { out[c*voc+v] = emb[v*dm+c] } }`) is `dm·Voc = 2^28` writes
/// with stride `voc` at real 1B dims — one cache line per element, serial, and
/// this function is called TWICE per step (once inside
/// [`derive_row_scales_forged`] for the logits and once by the caller for the
/// backward). Same values, same order-independent map; only the traversal
/// changes.
pub fn unembed_field(emb_fp8: &[Fp8], dims: InferenceDims) -> Vec<B> {
    use rayon::prelude::*;
    let (dm, voc) = (dims.dm(), dims.vocab());
    assert_eq!(emb_fp8.len(), voc * dm, "tied embedding shape (Vocab × dm)");
    let _g = crate::profile::scope("hst.unembed_field");
    // 64 x 64 tiles: a tile's source rows and destination rows both stay
    // resident while it is copied, so each cache line is used 64 times instead
    // of once.
    const TILE: usize = 64;
    let mut out = vec![B::from(0u64); dm * voc];
    out.par_chunks_mut(voc * TILE.min(dm)).enumerate().for_each(|(cb, band)| {
        let c0 = cb * TILE.min(dm);
        let rows = band.len() / voc;
        for v0 in (0..voc).step_by(TILE) {
            let v1 = (v0 + TILE).min(voc);
            for r in 0..rows {
                let c = c0 + r;
                let dst = &mut band[r * voc..r * voc + voc];
                for v in v0..v1 {
                    dst[v] = emb_fp8[v * dm + c].to_field::<B>();
                }
            }
        }
    });
    out
}

type OneLayer = (LayerCapture, DeviceResident<B>, u32);

fn run_one_layer(
    p: &mut GpuPipeline,
    x: &[B],
    frac: u32,
    lf: &LayerFp8,
    attn_r: &[B],
    mlp_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    input_edge: bool,
) -> OneLayer {
    let lw = LayerWeights {
        heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lf.wq[h], wo: &lf.wo[h] }).collect(),
        kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lf.wk[g], wv: &lf.wv[g] }).collect(),
        wgate: &lf.wgate,
        wup: &lf.wup,
        wdown: &lf.wdown,
        silu_table: &lf.silu_table,
        attn_r,
        mlp_rf,
        scales: crate::scale::WeightScales::NONE,
    };
    let mut caps = Vec::with_capacity(1);
    let mut d2h = 0usize;
    let (out, out_frac) = crate::resident::model::faithful_inference::run_forward_layers(
        p,
        x,
        frac,
        std::slice::from_ref(&lw),
        rope_cfg,
        dims,
        &mut d2h,
        // WALL #5b — OFF on the TRAINING spine. This module's backward contracts
        // the WIDE `normed` for `grad_Wgate`/`grad_Wup`
        // (`resident::mlp::sound::mlp_half_backward_sound`) and joins
        // `extras.normed` on that buffer, so switching the forward's GEMM operand
        // to the fp8 copy without moving those would prove a weight gradient of a
        // forward nobody ran — the `h_op` lesson. The convergence is that same
        // treatment mechanically; see `MlpHalfWitness::normed_edge`.
        input_edge,
        Some(&mut caps),
        None,
        None,
    );
    (caps.pop().expect("one layer capture"), out, out_frac)
}

// ---------------------------------------------------------------------------
// The normalized softmax weights `P` — the backward's parameterization, which the
// forward does not carry (obligation 8).
// ---------------------------------------------------------------------------

fn field_to_i128(v: B) -> i128 {
    match crate::wide::decompose_exact_dyadic(v, 0, 100) {
        Some((false, m)) => m as i128,
        Some((true, m)) => -(m as i128),
        None => panic!("softmax exp numerator is not a bounded integer"),
    }
}

/// `P[i,j] = round(exp[i,j]·2^pf / Σexpᵢ)·2^-pf` at the public
/// [`ATTN_P_FRAC`] — the same fixed-point normalization the host materializes
/// (`stark::attn::faithful_ext::AttnBlockBwdGqaWitness::new`) and the same one
/// `prove_attn_softmax_forward_close_ext` inverts.
pub fn normalized_p(exp: &[B], denom: &[u128], s: usize) -> Vec<B> {
    assert_eq!(exp.len(), s * s, "exp shape (S×S)");
    assert_eq!(denom.len(), s, "one Σexp per row");
    let inv = pow2::<B>(-(ATTN_P_FRAC as i32));
    let mut out = vec![B::from(0u64); s * s];
    for i in 0..s {
        let d = denom[i] as i128;
        for j in 0..s {
            let q = crate::stark::requant_ext::round_div_i128(field_to_i128(exp[i * s + j]) << ATTN_P_FRAC, d);
            out[i * s + j] =
                if q >= 0 { B::from(q as u64) * inv } else { -B::from((-q) as u64) * inv };
        }
    }
    out
}

/// Integer `exp` numerators of one head, read off the forward capture.
fn exp_ints(exp: &[B]) -> Vec<i128> {
    exp.iter().map(|&v| field_to_i128(v)).collect()
}

// ---------------------------------------------------------------------------
// The witness: the backward of the captured forward, layer by layer.
// ---------------------------------------------------------------------------

/// One layer's backward witness, resident in the caller's pipeline.
pub struct LayerBwd {
    pub attn: attn_bwd::AttnBwdResident,
    pub attn_out: crate::resident::attn::block::AttnFaithfulBwdOutcome,
    pub mlp: mlp::MlpHalfBwdWitness,
    /// Gradient at the layer OUTPUT (`x3`) — what the MLP half consumed.
    pub grad_x3: DeviceResident<B>,
    /// Gradient at `x2` — what the attention half consumed.
    pub grad_x2: DeviceResident<B>,
    /// Gradient at the layer INPUT (`x`) — what the layer produced.
    pub grad_x: DeviceResident<B>,
    /// Host mirrors, for the gate's independent TRUE-MLE assertions.
    pub grad_x3_h: Vec<B>,
    pub grad_x2_h: Vec<B>,
    pub grad_x_h: Vec<B>,
    /// Per-head normalized `P` (host + resident) and per-head/group forward acts.
    pub p_h: Vec<Vec<B>>,
    pub p_dev: Vec<DeviceResident<B>>,
    pub q_dev: Vec<DeviceResident<B>>,
    pub k_dev: Vec<DeviceResident<B>>,
    pub v_dev: Vec<DeviceResident<B>>,
    /// The COMMITTED WEIGHTS, served by the pipeline's weight registry — an
    /// `Arc` because `DeviceResident::clone` deep-copies the host mirror, so a
    /// registry that handed out clones would multiply host memory in exchange
    /// for saving bus traffic (128 MiB per MLP weight per reader at real 1B
    /// dims). These are the same resident buffers the FORWARD used: the training
    /// spine runs at `WeightScales::NONE`, so the backward's `w·2^-0` and the
    /// forward's `scaled_weight_field(w, 0)` are the same bytes at the same key,
    /// and the backward's upload became a hit rather than a second 384 MiB.
    pub wq_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub wo_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub wk_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub wv_dev: Vec<std::sync::Arc<DeviceResident<B>>>,
    pub gate_dev: std::sync::Arc<DeviceResident<B>>,
    pub up_dev: std::sync::Arc<DeviceResident<B>>,
    pub down_dev: std::sync::Arc<DeviceResident<B>>,
    /// A LYING PROVER's FABRICATED MLP forward witness — the activations this
    /// backward was actually differentiated against, when they are NOT the
    /// shipped forward's own capture. `None` for every honest step.
    ///
    /// It exists so the composition's fabricated-forward gate can build a prover
    /// that is INTERNALLY self-consistent: the whole backward (`grad_up`,
    /// `grad_Wup`, `grad_normed`, `grad_xc`, the incoming residual claim) is
    /// recomputed from this witness, so nothing inside the backward disagrees
    /// with anything else. The only thing wrong is that pass C's forward chain
    /// walks the SHIPPED capture, and the two now MEET at the joins.
    pub fab_mlp: Option<mlp::MlpHalfWitness>,
}

/// The head's backward witness (host vectors; uploaded by the prover).
pub struct HeadBwd {
    pub grad_logits_prod: Vec<B>,
    pub grad_nf: Vec<B>,
    pub grad_x_final: Vec<B>,
    pub grad_w_unemb: Vec<B>,
    pub sum_exp_int: Vec<u128>,
    pub sum_exp_field: Vec<B>,
    pub tables: WideExpTables<B>,
}

/// The LM head's wide-exp config + tables, sized from the LOGITS' own dyadic
/// scale, plus the exp integers and per-row `Σexp`.
///
/// The non-test twin of `stark::model::backward_ext::lm_head_wide_exp` (which is
/// `#[cfg(test)]`), written against the PUBLIC wide-exp API only. The budget
/// asserts are kept: a fixture whose logits overflow the digit budget should say
/// so here rather than several frames down inside the prover's guard.
pub fn lm_head_wide_exp(
    logits: &[B],
    s: usize,
    v: usize,
) -> (WideExpTables<B>, Vec<i128>, Vec<u128>) {
    lm_head_wide_exp_at(logits, s, v, 0)
}

/// [`lm_head_wide_exp`] with the config's `frac_bits` OVER-DECLARED by
/// `frac_delta` — a lying prover's resolution choice.
///
/// `frac_delta` is `0` on every production path. It exists because the head's
/// [`crate::wide_exp::WideExpConfig`] is DATA-DERIVED (`frac_bits` is the logits'
/// own realized frac, `num_digits` their span) and is therefore the one public
/// parameter of the training statement whose recomputation
/// `WideExpTables::matches_spec` runs *from* rather than *against*
/// (`VERIFIER_BOUNDARY.md` finding #8). Everything downstream recomputes from it
/// (`score_digits`, `WideExpTables::new`, `exp_int`, `Σexp`, `grad_logits`), so
/// over-declaring produces an internally CONSISTENT step.
///
/// PORTED from `train-soundchain` (8a733ae), which executed the finding and
/// re-ranked it down; the derivation below is what that commit named as the
/// remaining work. See [`tests::the_head_wide_exp_frac_is_bounded_by_its_own_exponent_chain`].
pub fn lm_head_wide_exp_at(
    logits: &[B],
    s: usize,
    v: usize,
    frac_delta: u32,
) -> (WideExpTables<B>, Vec<i128>, Vec<u128>) {
    assert_eq!(logits.len(), s * v, "logits shape");
    // The logits' own dyadic scale. NOT
    // `resident::model::faithful::field_finest_frac`: that caps magnitudes at 2^32
    // and fracs at 30, which a head whose `nf` carries a `2^-r_frac` row scale
    // overshoots immediately. The wide-exp's real budgets are the span (< 62 bits)
    // and the max magnitude (< 60 bits), asserted below.
    let lf = (0..=60u32)
        .find(|&f| {
            logits.iter().all(|&v| crate::wide::decompose_exact_dyadic::<B>(v, f, 55).is_some())
        })
        .unwrap_or_else(|| {
            let bad = logits
                .iter()
                .position(|&v| crate::wide::decompose_exact_dyadic::<B>(v, 60, 55).is_none())
                .unwrap_or(0);
            let f62 = (0..=62u32)
                .find(|&f| crate::wide::decompose_exact_dyadic::<B>(logits[bad], f, 62).is_some());
            panic!("logit[{bad}] is not a bounded dyadic at frac<=60; exact at frac {f62:?} with a 62-bit cap")
        })
        .max(1)
        + frac_delta;
    let ints: Vec<i128> = logits
        .iter()
        .map(|&x| match crate::wide::decompose_exact_dyadic(x, lf, 63) {
            Some((sgn, m)) => {
                if sgn {
                    -(m as i128)
                } else {
                    m as i128
                }
            }
            None => panic!("logit is not an exact dyadic at frac {lf}"),
        })
        .collect();
    let span = (ints.iter().max().copied().unwrap_or(0) - ints.iter().min().copied().unwrap_or(0))
        .max(1) as u128;
    let span_bits = 128 - span.leading_zeros();
    let smax_bits =
        128 - ints.iter().map(|z| z.unsigned_abs()).max().unwrap_or(1).max(1).leading_zeros();
    assert!(span_bits < 62, "logit span needs {span_bits} bits at frac {lf} — over the digit budget");
    assert!(smax_bits < 60, "logit magnitude needs {smax_bits} bits at frac {lf} — over the s_max budget");
    let num_digits = span_bits.div_ceil(8).max(4);
    // UNKNOWN 5's CE arm — twin of `resident::model::faithful::lm_head_wide_exp_cfg`'s
    // print. Analysis only; no causal mask here, so the span IS the residual.
    if crate::runtime::flag("ZKML_WEXP_DELTA_CENSUS") {
        println!(
            "[WEXP-HEAD] ce s={s} v={v} frac={lf} span_bits={span_bits} smax_bits={smax_bits} \
             num_digits={num_digits} (TABLE_BITS={span_bits})"
        );
    }
    let cfg = crate::wide_exp::WideExpConfig {
        digit_bits: 8,
        num_digits,
        frac_bits: lf,
        out_frac_bits: 30,
    };
    let tables = WideExpTables::<B>::new(cfg);
    let (mut exp_int, mut sum_exp_int) = (vec![0i128; s * v], vec![0u128; s]);
    for i in 0..s {
        let (_m, digits) = crate::wide_exp::score_digits(&logits[i * v..(i + 1) * v], &cfg);
        for j in 0..v {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * v + j] = e as i128;
            sum_exp_int[i] += e as u128;
        }
    }
    (tables, exp_int, sum_exp_int)
}

/// Build the head's backward witness from the captured forward: the CE gradient,
/// the unembedding VJP and the weight gradient.
pub fn head_backward(
    fwd: &ForwardCapture,
    unemb: &[B],
    ids: &[usize],
    dims: InferenceDims,
    softmax_frac: u32,
) -> HeadBwd {
    head_backward_at(fwd, unemb, ids, dims, softmax_frac, 0)
}

/// [`head_backward`] with the head wide-exp's `frac_bits` over-declared by
/// `frac_delta`. `0` on every production path — see [`lm_head_wide_exp_at`].
pub fn head_backward_at(
    fwd: &ForwardCapture,
    unemb: &[B],
    ids: &[usize],
    dims: InferenceDims,
    softmax_frac: u32,
    frac_delta: u32,
) -> HeadBwd {
    use rayon::prelude::*;
    let (s, dm, voc) = (dims.s(), dims.dm(), dims.vocab());
    let (tables, exp_int, sum_exp_int) =
        crate::profile::timed("hst.head.wide_exp", || lm_head_wide_exp_at(&fwd.logits, s, voc, frac_delta));
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
    // THE THREE `O(s·dm·Voc)` HOST LOOPS OF THE HEAD BACKWARD.
    //
    // Each is keyed with an `hst.` LEAF (`profile::TRAIN_LEAF_PREFIXES`) and
    // each is rayon-split over its OUTPUT index with the accumulation order
    // left exactly as it was — ascending over the contracted axis. Goldilocks
    // is a prime field, so the values are bit-identical, which they have to be:
    // `grad_w_unemb` is the published weight gradient and `grad_nf` chains into
    // `grad_x_final`. Gate:
    // `tests::the_head_backward_loops_are_bit_identical_to_the_serial_nest`.
    //
    // At the reference config (`s=32, dm=2048, Voc=131072`) the two contraction
    // loops are `8.59e9` multiplies EACH. Serial, they were the reason an L=1
    // rung produced no bucket line for many minutes.
    let mut grad_logits = vec![B::from(0u64); s * voc];
    crate::profile::timed("hst.head.grad_logits", || {
        grad_logits.par_chunks_mut(voc).enumerate().for_each(|(i, row)| {
            let d = sum_exp_int[i] as i128;
            let tgt = ids[i];
            for (j, o) in row.iter_mut().enumerate() {
                let q = crate::stark::requant_ext::round_div_i128(exp_int[i * voc + j] * two_f, d);
                let sm = B::from(q as u64) * inv;
                let oh = if j == tgt { B::from(1u64) } else { B::from(0u64) };
                *o = sm - oh;
            }
        })
    });
    // s_w = 0 on the resident path (the fp8 shadow's field image IS the operand),
    // so `grad_logits_prod == grad_logits`.
    let grad_logits_prod = grad_logits;
    let grad_nf: Vec<B> = crate::profile::timed("hst.head.grad_nf", || {
        // Both operands are contiguous in `j`, so the only change is the split.
        (0..s * dm)
            .into_par_iter()
            .map(|ik| {
                let (i, k) = (ik / dm, ik % dm);
                let g = &grad_logits_prod[i * voc..(i + 1) * voc];
                let w = &unemb[k * voc..(k + 1) * voc];
                g.iter().zip(w).fold(B::from(0u64), |acc, (&a, &b)| acc + a * b)
            })
            .collect()
    });
    let grad_x_final = drmsnorm_vjp(&grad_nf, &fwd.x_final, &fwd.head_rf, dims.n_model_vars, s, dm);
    let mut grad_w_unemb = vec![B::from(0u64); dm * voc];
    crate::profile::timed("hst.head.grad_w_unemb", || {
        // One task per output ROW `k`; the `i`-accumulation is hoisted above
        // `j` so the inner stride is 1 (it was `voc`). Same ascending `i` order.
        grad_w_unemb.par_chunks_mut(voc).enumerate().for_each(|(k, row)| {
            for i in 0..s {
                let a = fwd.nf[i * dm + k];
                let g = &grad_logits_prod[i * voc..(i + 1) * voc];
                for (o, &b) in row.iter_mut().zip(g) {
                    *o += a * b;
                }
            }
        })
    });
    HeadBwd {
        grad_logits_prod, grad_nf, grad_x_final, grad_w_unemb, sum_exp_int,
        sum_exp_field, tables,
    }
}

/// `grad_x = r·grad_n − (r³/N)·⟨grad_n, x⟩·x` — the d-RMSNorm VJP, host side.
/// Written out here (rather than reused from a prover) so the witness and the
/// argument do not share code.
fn drmsnorm_vjp(grad_n: &[B], x: &[B], rf: &[B], n_model_vars: usize, s: usize, dm: usize) -> Vec<B> {
    let inv_n = pow2::<B>(-(n_model_vars as i32));
    let mut out = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let dot: B = (0..dm).map(|c| grad_n[r * dm + c] * x[r * dm + c]).sum();
        let cr = rf[r] * rf[r] * rf[r] * inv_n * dot;
        for c in 0..dm {
            out[r * dm + c] = rf[r] * grad_n[r * dm + c] - cr * x[r * dm + c];
        }
    }
    out
}

/// A LYING PROVER's fabrication of ONE forward activation: layer `layer`'s
/// `silu` buffer, with `delta` added to element 0.
///
/// The BACKWARD is then computed from the fabricated buffer, so it is entirely
/// self-consistent with it — this is not a mutated proof, it is a different
/// (false) statement, proved honestly.
#[derive(Clone, Copy)]
struct FabricateSilu {
    layer: usize,
    delta: B,
}

/// The whole model's backward witness, top-down from `grad_x_final`.
pub fn model_backward(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    grad_x_final: &[B],
    silu_prime: Spec<'_>,
) -> Vec<LayerBwd> {
    model_backward_inner(p, setup, fwd, grad_x_final, silu_prime, None)
}

/// [`model_backward`] with the fabricated-forward hook. PRIVATE.
fn model_backward_inner(
    p: &mut GpuPipeline,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    grad_x_final: &[B],
    silu_prime: Spec<'_>,
    fab: Option<FabricateSilu>,
) -> Vec<LayerBwd> {
    let dims = setup.dims;
    let (s, dm) = (dims.s(), dims.dm());
    let adims = AttnDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_dim_vars: dims.n_dim_vars,
        n_q_heads: dims.n_q_heads,
        n_kv_heads: dims.n_kv_heads,
    };
    let mdims = mlp::MlpHalfDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_ff_vars: dims.n_ff_vars,
    };
    let mut grad_next = grad_x_final.to_vec();
    let mut out: Vec<LayerBwd> = Vec::with_capacity(dims.n_layers);
    for l in (0..dims.n_layers).rev() {
        let cap = &fwd.caps[l];
        let lf = &setup.layers[l];
        // ---- the MLP half ----
        let g3 = p.upload_base(&grad_next);
        let field = |w: &[Fp8]| -> Vec<B> { w.iter().map(|q| q.to_field::<B>()).collect() };
        // THE WEIGHT REGISTRY. `field(w)` IS `scale::scaled_weight_field(w, 0)`
        // (that function's `s == 0` arm is exactly this map), and the training
        // spine runs the forward at `WeightScales::NONE` — so these three keys
        // are the forward's own and this is a hit, not a second 3 × 128 MiB.
        // Where a checkpoint's export scale is NOT zero the `s` coordinate makes
        // them different keys, which is correct: they are different bytes.
        let site_layer = p.set_weight_site_layer(l);
        let gate_dev = p.upload_weight(WeightSite::Gate { layer: l, s: 0 }, || field(&lf.wgate));
        let up_dev = p.upload_weight(WeightSite::Up { layer: l, s: 0 }, || field(&lf.wup));
        let down_dev = p.upload_weight(WeightSite::Down { layer: l, s: 0 }, || field(&lf.wdown));
        p.set_weight_site_layer(site_layer);
        let wv_mlp = mlp::MlpHalfWeightsVirtual { gate: &gate_dev, up: &up_dev, down: &down_dev };
        // A fabricated forward activation, if this is the lying prover.
        let fab_mlp = fab
            .filter(|f| f.layer == l)
            .map(|f| fabricate_silu_witness(p, &cap.mlp, f.delta));
        let mlp_fwd = fab_mlp.as_ref().unwrap_or(&cap.mlp);
        let mlp_bwd =
            mlp::mlp_half_backward_sound(p, mlp_fwd, &wv_mlp, &g3, &fwd.mlp_rf[l], mdims, silu_prime);
        let grad_x2_dev = p.add_resident(&g3, &mlp_bwd.grad_xc);
        let grad_x2_h = p.materialize(&grad_x2_dev);

        // ---- the attention half (T9's faithful backward, host-driven) ----
        let x_h = p.materialize(&cap.x);
        let n1_h = p.materialize(&cap.attn_cap.n1_op);
        let q_h: Vec<Vec<B>> =
            (0..dims.n_q_heads).map(|h| p.materialize(&cap.attn_cap.heads[h].q)).collect();
        let p_h: Vec<Vec<B>> = (0..dims.n_q_heads)
            .map(|h| {
                let e = p.materialize(&cap.attn_cap.heads[h].exp);
                normalized_p(&e, &cap.attn_cap.heads[h].denom, s)
            })
            .collect();
        let k_h: Vec<Vec<B>> =
            (0..dims.n_kv_heads).map(|g| p.materialize(&cap.attn_cap.kv[g].k)).collect();
        let v_h: Vec<Vec<B>> =
            (0..dims.n_kv_heads).map(|g| p.materialize(&cap.attn_cap.kv[g].v)).collect();
        let wq_f: Vec<Vec<B>> = lf.wq.iter().map(|w| field(w)).collect();
        let wo_f: Vec<Vec<B>> = lf.wo.iter().map(|w| field(w)).collect();
        let wk_f: Vec<Vec<B>> = lf.wk.iter().map(|w| field(w)).collect();
        let wv_f: Vec<Vec<B>> = lf.wv.iter().map(|w| field(w)).collect();
        let saved = AttnBwdSaved {
            x: &x_h,
            rf: &fwd.attn_r[l],
            n1_op: &n1_h,
            q: &q_h,
            p: &p_h,
            wq: &wq_f,
            wo: &wo_f,
            k: &k_h,
            v: &v_h,
            wk: &wk_f,
            wv: &wv_f,
            // The resident forward multiplies by the fp8 shadow's FIELD IMAGE
            // directly — there is no `2^s_w` weight rescale in this path — so the
            // fp8-cast VJP is the identity and every scale is 0.
            s_wq: 0,
            s_wo: 0,
            s_wk: 0,
            s_wv: 0,
            // …and, by the SAME argument on the OTHER operand, no activation
            // rescale either: this path's projection is `witness_gemm(n1_op, W)`,
            // whose CPU semantics ignore the pow2 hints entirely (they are Ozaki
            // splitting parameters for the device GEMM, not a division), so `out`
            // is a CODE product and `n1_opᵀ·grad` is already its own true
            // gradient. The T12 operand scale is therefore 0 here, NOT
            // `wit.s_a_n1` — this is the self-consistent code-space convention,
            // not the host `projection_witness` real-space one.
            s_a_n1: 0,
            rope_cfg: setup.rope_cfg,
        };
        let attn_out =
            crate::resident::attn::block::resident_attn_block_backward_faithful(&grad_x2_h, &saved, adims);
        let attn_res = attn_bwd::adopt_bwd_capture(p, &attn_out.capture);
        let grad_x_dev = p.add_resident(&grad_x2_dev, &attn_res.grad_x);
        let grad_x_h = p.materialize(&grad_x_dev);
        assert_eq!(grad_x_h.len(), s * dm, "grad_x shape");

        let p_dev: Vec<DeviceResident<B>> = p_h.iter().map(|v| p.upload_base(v)).collect();
        let q_dev: Vec<DeviceResident<B>> = q_h.iter().map(|v| p.upload_base(v)).collect();
        let k_dev: Vec<DeviceResident<B>> = k_h.iter().map(|v| p.upload_base(v)).collect();
        let v_dev: Vec<DeviceResident<B>> = v_h.iter().map(|v| p.upload_base(v)).collect();
        // Same registry, same keys as the forward's attention half.
        let wq_dev: Vec<_> = (0..dims.n_q_heads)
            .map(|h| p.upload_weight(WeightSite::Wq { layer: l, head: h, s: 0 }, || wq_f[h].clone()))
            .collect();
        let wo_dev: Vec<_> = (0..dims.n_q_heads)
            .map(|h| p.upload_weight(WeightSite::Wo { layer: l, head: h, s: 0 }, || wo_f[h].clone()))
            .collect();
        let wk_dev: Vec<_> = (0..dims.n_kv_heads)
            .map(|g| p.upload_weight(WeightSite::Wk { layer: l, group: g, s: 0 }, || wk_f[g].clone()))
            .collect();
        let wv_dev: Vec<_> = (0..dims.n_kv_heads)
            .map(|g| p.upload_weight(WeightSite::Wv { layer: l, group: g, s: 0 }, || wv_f[g].clone()))
            .collect();

        grad_next = grad_x_h.clone();
        out.push(LayerBwd {
            attn: attn_res,
            attn_out,
            mlp: mlp_bwd,
            grad_x3_h: p.materialize(&g3),
            grad_x3: g3,
            grad_x2: grad_x2_dev,
            grad_x2_h,
            grad_x: grad_x_dev,
            grad_x_h,
            p_h,
            p_dev,
            q_dev,
            k_dev,
            v_dev,
            wq_dev,
            wo_dev,
            wk_dev,
            wv_dev,
            gate_dev,
            up_dev,
            down_dev,
            fab_mlp,
        });
    }
    out.reverse(); // index 0 = layer 0, the proving order
    out
}

/// Copy an MLP forward witness with ONE element of `silu` moved — the lying
/// prover's fabricated activation.
///
/// `h = silu ⊙ up` is recomputed from it, because the backward adjoint really
/// does contain that identity (`grad_Wdown`'s `outer_reduce` raises an `h` claim
/// and `hadamard_reduce` discharges it into `silu`/`up`). Leaving the shipped
/// `h` in place would make the FORGERY internally inconsistent, and it would be
/// rejected by the backward's own sum-check rather than by the forward join —
/// which is the wrong reason, and would leave the gate proving nothing about
/// obligation 5. Every other buffer is the shipped forward's own, re-uploaded
/// verbatim, so exactly one activation (and the product it feeds) differs.
///
/// The OPERAND EDGE travels with `h` for the same reason: since
/// `CODESIGN_ARCHITECTURE.md` §2.1 the down-GEMM consumes `h_op = fp8(h)`, so a
/// fabricated `h` whose `h_op` was left at the shipped forward's would be
/// rejected by the operand-edge cast reveal instead of by the forward join — the
/// wrong reason again. `h_op` is therefore re-cast from the fabricated `h`.
fn fabricate_silu_witness(
    p: &mut GpuPipeline,
    src: &mlp::MlpHalfWitness,
    delta: B,
) -> mlp::MlpHalfWitness {
    let mut silu_h = p.materialize(&src.silu);
    silu_h[0] += delta;
    let up_h = p.materialize(&src.up);
    let h_h: Vec<B> = silu_h.iter().zip(&up_h).map(|(&a, &b)| a * b).collect();
    let re = |p: &mut GpuPipeline, d: &DeviceResident<B>| {
        let h = p.materialize(d);
        p.upload_base(&h)
    };
    let (xc, normed, gate, out) =
        (re(p, &src.xc), re(p, &src.normed), re(p, &src.gate), re(p, &src.out));
    // The fabricated element need not share the honest buffer's common trailing
    // zeros, so the honest `h_frac` (which `guard_budget` TIGHTENED off the
    // analytic) may no longer decode it. The perturbation is an integer added to
    // a `silu` value, so the product is still an exact dyadic at the ANALYTIC
    // frac — somewhere at or above `src.h_frac`. A fixture-only upward scan finds
    // it; the proving path never scans (it derives the frac analytically).
    let h_dev = p.upload_base(&h_h);
    let h_frac = (src.h_frac..=crate::scale::MANTISSA_BITS)
        .find(|&f| crate::scale::decode_at(&h_h, crate::scale::Frac(f)).is_ok())
        .expect("the fabricated SwiGLU product is an exact dyadic at some frac <= 62");
    // …and so does the PER-TENSOR OPERAND SCALE (§2.2): `operand_frac` is a
    // function of the fabricated buffer's own widest magnitude, so it must be
    // re-derived here for the same reason `h_op` is re-cast — a stale scale would
    // be caught by `validate_exponents`' `mlp.h_op` EQUALITY row instead of by the
    // forward join.
    //
    // WALL #6: and so do the PER-BLOCK scales, for the same reason — they are a
    // function of the fabricated buffer's own per-block magnitudes, which the
    // verifier recomputes from the reveal.
    let mags: Vec<u64> = h_h
        .iter()
        .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, h_frac, 64).map_or(0, |(_, m)| m))
        .collect();
    let h_op_frac =
        crate::scale::operand_frac::<crate::fp8::Fp8>(mags.iter().copied().max().unwrap_or(0));
    let h_op_block = crate::scale::operand_block(h_h.len());
    let block_fracs = crate::scale::block_operand_fracs::<crate::fp8::Fp8>(&mags, h_op_block);
    let (h_op, h_q) = p.cast_resident_blocked::<crate::fp8::Fp8>(
        &h_dev, h_frac, &block_fracs, h_op_block, h_op_frac,
    );
    let h_s =
        crate::cast::blocked_operand_frac::<crate::fp8::Fp8>(&h_q, &block_fracs, h_op_block, h_op_frac);
    mlp::MlpHalfWitness {
        xc,
        xc_q: src.xc_q.clone(),
        xc_frac: src.xc_frac,
        normed,
        // The fabricator re-uploads the honest buffers, so it inherits whatever
        // the source witness had — including "no input operand edge" on the
        // training path (wall #5b).
        normed_edge: src.normed_edge.clone(),
        gate,
        gate_frac: src.gate_frac,
        up: p.upload_base(&up_h),
        silu: p.upload_base(&silu_h),
        h: h_dev,
        h_op,
        h_q,
        h_frac,
        h_op_frac,
        h_op_block,
        h_s,
        out,
        table: src.table.clone(),
    }
}

// ---------------------------------------------------------------------------
// The `P` forward close (obligation 8).
// ---------------------------------------------------------------------------

/// Reduce a per-head `P` claim to a `Q` claim and a `Kᵀ` claim, by re-walking the
/// FORWARD softmax chain (`P = requant(exp/Σexp)` → wide-exp → mask/√d → `Q·Kᵀ`).
/// The HOST prover verbatim — its interior already forces the S×S tensors host
/// side, so no extra bus traffic and no new soundness surface.
#[allow(clippy::too_many_arguments)]
fn prove_p_forward_close(
    p: &mut GpuPipeline,
    cap: &LayerCapture,
    h: usize,
    g: usize,
    dims: InferenceDims,
    p_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, AttnSoftmaxFwdCloseProofExt) {
    let (ns, nd) = (dims.n_s_vars, dims.n_dim_vars);
    let (s, dh) = (dims.s(), dims.dh());
    let hc = &cap.attn_cap.heads[h];
    let kv = &cap.attn_cap.kv[g];
    let exp_h = p.materialize(&hc.exp);
    let scaled = p.materialize(&hc.scaled);
    let q = Matrix::new(p.materialize(&hc.q), ns, nd);
    let kt = Matrix::new(p.materialize(&kv.kt), nd, ns);
    assert_eq!(q.evals.len(), s * dh, "Q shape");
    assert_eq!(kt.evals.len(), dh * s, "Kᵀ shape");
    let wit = AttnSoftmaxFwdCloseWitness {
        n_s_vars: ns,
        n_dim_vars: nd,
        exp_int: &exp_ints(&exp_h),
        sum_exp_int: &hc.denom,
        sum_exp_field: &hc.denom_field,
        p_frac: ATTN_P_FRAC,
        scaled: &scaled,
        q: &q,
        kt: &kt,
    };
    prove_attn_softmax_forward_close_ext(
        &wit,
        &cap.attn_cap.tables,
        &cap.attn_cap.mask,
        (nd as u32) / 2,
        p_claim,
        t,
    )
}

// ---------------------------------------------------------------------------
// The proof.
// ---------------------------------------------------------------------------

/// One layer's BACKWARD proof (pass A), in the order the verifier replays it.
///
/// The fused master ties are deliberately NOT here. They moved up to
/// [`MasterTie`] at the composition level so that ONE reveal per master can carry
/// the backward's fp8 view AND the FORWARD chain's — see [`prove_train_step_sound`]'s
/// pass structure and obligation 5.
pub struct LayerTrainProof {
    /// The residual split `grad_x = grad_x2 + attn.grad_x` (one revealed scalar).
    pub attn_split_at: E,
    /// The SGD splits, in the prover's order: per head `Wo` then `Wq`, then per
    /// group `Wk` then `Wv`.
    pub sgd_wo: Vec<SgdUpdateProofExt>,
    pub sgd_wq: Vec<SgdUpdateProofExt>,
    pub sgd_wk: Vec<SgdUpdateProofExt>,
    pub sgd_wv: Vec<SgdUpdateProofExt>,
    pub attn: attn_bwd::AttnBwdAdjointProof,
    /// Per q-head, the softmax forward close of the `P` anchor + the two joins.
    pub p_close: Vec<AttnSoftmaxFwdCloseProofExt>,
    pub q_join: Vec<reduce::BatchClaimsProof>,
    pub k_join: Vec<reduce::BatchClaimsProof>,
    pub x2_batch: reduce::BatchClaimsProof,
    /// The residual split `grad_x2 = grad_x3 + mlp.grad_xc`.
    pub mlp_split_at: E,
    /// The MLP SGD splits, in the prover's order: `Wdown`, `Wgate`, `Wup`.
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub mlp: mlp::MlpBwdAdjointProof,
    pub x3_batch: reduce::BatchClaimsProof,
}

/// ONE master's fused fp8 tie plus the openings of the ONE committed master at
/// every point of its claim list.
///
/// The tie is paid ONCE per master per step and carries EVERY fp8 view of that
/// master's shadow — the backward's, and (when the forward chain runs) the
/// forward's. That is T8's `#19` fuse hoisted to the composition, and it is why
/// each master list still comes back with exactly two points: the ties'
/// post-reveal `ρ` (one, however many views share it) and the SGD split's.
pub struct MasterTie {
    pub cast: crate::cast::ChainedMultiDischarge<Fp8>,
    pub opens: Vec<LigeroProofExt>,
}

/// The whole step's proof.
pub struct TrainStepProof {
    /// The post-update weight VALUES, in the canonical order of
    /// [`squeeze_wprime_points`]: `[emb-scatter, emb-head, layer 0 …]`.
    pub wprime_ats: Vec<E>,
    /// The step's OUTPUT: the tied master's post-update value at `ρ`.
    pub eprime_at: E,
    pub embed: ModelEmbedScatterProofExt,
    pub layers: Vec<LayerTrainProof>,
    pub head: head::HeadBwdSgdProof,
    /// The commit-nothing FORWARD chain (obligation 5), last layer first — the
    /// reduction order. `None` only when the caller switched the chain OFF, which
    /// is the pre-increment protocol and exists so a gate can mutation-test it.
    pub forward: Option<Vec<crate::resident::layer_sound::LayerProof>>,
    /// …and the opening of the committed `x0` anchor the chain lands on.
    pub x0_open: Option<LigeroProofExt>,
    /// The EMBEDDING GATHER: `x0 = onehotᵀ·E_fp8`, reducing the chain's landing
    /// claim to a public one-hot check plus a third view of the tied fp8 shadow.
    /// `None` only under `Joins::embed_gather == false`.
    pub gather: Option<reduce::MatmulBtReduceProof>,
    /// The tied master's fused tie, DEFERRED out of T12 (`fuse_tie = false`) so
    /// that the gather's `E_fp8` view can ride the same single reveal — the
    /// shadow is the largest object in the step, so a second tie is not an
    /// option. Carries `{head backward, head forward}` and, when the gather is
    /// on, the embedding view too.
    pub head_tie: crate::cast::CastProof<B, Fp8>,
    /// Per layer, one tie per master in the canonical order
    /// `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
    pub ties: Vec<Vec<MasterTie>>,
    /// Openings of the ONE committed tied master at every point of its list.
    pub emb_opens: Vec<LigeroProofExt>,
    /// The `x_final` activation anchor's opening.
    pub x_final_open: LigeroProofExt,
    /// **THE CHAIN'S LOAD-BEARING HALF**: one opening of each
    /// [`TrainStepCommitments::next`] commitment at the published `W'` point of
    /// the master it stands for, in [`output_claims`] order.
    ///
    /// Empty exactly when the chain is off. This is the whole added cost of
    /// cross-step binding on the prover: one more Ligero opening per master per
    /// step, of a commitment that already had to exist.
    pub next_opens: Vec<LigeroProofExt>,
    pub reveal_bytes: usize,
    /// The MASTER↔fp8 TIE term of [`Self::reveal_bytes`], on its own.
    ///
    /// `TRAINING_SOUNDNESS_PLAN.md` §T15 requires this to be reported as its own
    /// line, and `TRAIN_PORT_PLAN.md` §5(c) makes it an acceptance criterion:
    /// **20.81 GiB/step at tied 1B, and any deviation is a defect, not a
    /// rounding.** It is also the one term multi-step chaining does NOT amortize
    /// — every step casts its own master — so folding it into a single
    /// `reveal_bytes` scalar hid the only number whose scaling behaviour differs
    /// from everything around it.
    ///
    /// Closed form: `#padded params × cast::REVEAL_RECORD_LEN`, one fused reveal
    /// per master tensor per step, independent of how many fp8 views share it.
    /// [`crate::resident::mlp::sound::training_reveal_projection`]'s
    /// `master_tie_proof_bytes` is the same formula from the dims alone, and
    /// `the_composition_master_tie_matches_its_projection_exactly` asserts the
    /// two are EQUAL — where the whole-model gate previously asserted only
    /// `reveal_bytes > 0`.
    pub master_tie_bytes: usize,
}

/// Everything the step CLAIMS, returned so a caller (T15) can chain it.
pub struct TrainStepClaims {
    /// The tied master's claim list — the committed `E` opens at every one.
    pub emb_master: Vec<EvalClaim<E>>,
    /// The committed `x_final` anchor.
    pub x_final: EvalClaim<E>,
    /// Per layer, every master's claim list.
    pub layer_masters: Vec<Vec<Vec<EvalClaim<E>>>>,
    /// Forward-activation claims that are STILL undischarged, with a label.
    ///
    /// Under the default [`Joins::ALL`] this is EMPTY for the layers: every
    /// `xc`/`normed`/`gate`/`silu`/`up`/`x`/`n1`/`Q`/`K`/`V` claim the backward
    /// raised is fused into the forward chain, and `logits_real` is closed inside
    /// T12 onto `nf` and the tied `W_unemb`. A caller that switches a join off
    /// (the mutation gates) gets that buffer's claim back here.
    pub forward_open: Vec<(&'static str, EvalClaim<E>)>,
    /// The claim the FORWARD chain landed on — the committed `x0` anchor. `None`
    /// when the chain is switched off.
    pub x0: Option<EvalClaim<E>>,
    /// `grad_x0` — the claim the embedding scatter produced and layer 0 consumed.
    pub grad_x0: EvalClaim<E>,
}

/// Which forward↔backward JOINS the composition performs.
///
/// [`Joins::ALL`] is the protocol. Every field is a PUBLIC parameter shared by
/// prover and verifier — switching one off changes the transcript on both sides,
/// which is exactly what a mutation test needs: the same fabricated-forward
/// prover must go GREEN with the join it defeats removed, and REJECT with it on.
/// A verifier-only switch could not do that, because these joins are sum-checks,
/// not predicates.
#[derive(Clone, Copy, Debug)]
pub struct Joins {
    /// Run the commit-nothing FORWARD chain at all. `false` is the protocol as it
    /// stood before obligation 5 was closed.
    pub chain: bool,
    pub xc: bool,
    pub normed: bool,
    pub gate: bool,
    pub silu: bool,
    pub up: bool,
    /// **THE OPERAND-EDGE JOIN** (`CODESIGN_ARCHITECTURE.md` §2.1): fuse the
    /// backward's `grad_Wdown` contraction claim onto the FORWARD's own `h_op`
    /// claim, so the weight gradient is the gradient of the forward that ran.
    ///
    /// Switching it off is not like switching off a sibling. The other joins
    /// remove one binding from a buffer the backward also constrains elsewhere;
    /// this one removes the ONLY statement about which operand `grad_Wdown`
    /// contracted, which is exactly the pre-increment protocol — the backward
    /// contracted the wide `h` and nothing said otherwise.
    pub h_op: bool,
    pub x: bool,
    pub n1: bool,
    pub q: bool,
    pub k: bool,
    pub v: bool,
    /// Tie the forward chain's landing point to the EMBEDDING: reduce the `x0`
    /// claim through `x0 = onehotᵀ·E_fp8`, check the one-hot against the public
    /// token ids, and carry the resulting `E_fp8` view into the tied master's
    /// fused tie.
    ///
    /// `false` is the protocol as it stood before this switch existed: the chain
    /// landed on a COMMITTED `x0` — so the forward was pinned to a fixed input —
    /// but nothing said that input was the embedding master's rows at the public
    /// token ids. A prover could commit to any `x0` it liked.
    pub embed_gather: bool,
}

impl Joins {
    pub const ALL: Joins = Joins {
        chain: true,
        xc: true,
        normed: true,
        gate: true,
        silu: true,
        up: true,
        h_op: true,
        x: true,
        n1: true,
        q: true,
        k: true,
        v: true,
        embed_gather: true,
    };
    /// Is this the PROTOCOL, i.e. [`Joins::ALL`]?
    ///
    /// Written out field by field rather than derived, so adding a join without
    /// adding it here is a compile error (`Joins` is `#[non_exhaustive]`-in-spirit:
    /// every field is load-bearing and a new one defaults to nothing).
    pub const fn is_all(&self) -> bool {
        self.chain
            && self.xc
            && self.normed
            && self.gate
            && self.silu
            && self.up
            && self.h_op
            && self.x
            && self.n1
            && self.q
            && self.k
            && self.v
            && self.embed_gather
    }

    /// No forward chain — the protocol this increment replaced.
    pub const NO_CHAIN: Joins = Joins {
        chain: false,
        xc: true,
        normed: true,
        gate: true,
        silu: true,
        up: true,
        h_op: true,
        x: true,
        n1: true,
        q: true,
        k: true,
        v: true,
        // There is no forward chain, so there is no `x0` claim to reduce.
        embed_gather: false,
    };
}

// ---------------------------------------------------------------------------
// NET (2), THE TRAINING TWIN — verifier-side EXPONENT VALIDATION for a proven
// SGD step, plus the public-constant spec checks the training path was missing.
//
// `resident::model::sound::validate_exponents` closed this for INFERENCE
// (`SOUNDNESS.md`, "the exponent moves from BOUND to VALIDATED"). Its own "still
// open" section names training as the follow-up, and names exactly what the
// follow-up needs: `LayerLeafFracs` + a `RopeConfig` on `TrainStepPublic`.
// This is that follow-up. It is a SEPARATE validator, not a re-use of the
// inference one, because the training path differs in three ways that matter:
//
//   1. **The row scales are CERTIFIED, not given.** Inference takes `attn_r` /
//      `mlp_rf` as verifier arguments; the step derives them from the backward's
//      own d-RMSNorm reveal ([`head::certified_rf`], obligations 4 and 7). So
//      the `attn.n1` derivation here reads its `r` off the certificate — a
//      STRICTLY STRONGER leaf than inference's, and the one place a training
//      exponent binding is better than its inference twin.
//   2. **The reveals live behind a join policy.** The cast reveals every derived
//      exponent is read off belong to the commit-nothing FORWARD chain, which
//      [`Joins::chain`] can switch off. With the chain off there are no reveals
//      and the reveal-derived half of this validator cannot run; see
//      [`validate_train_exponents`]'s doc for exactly what is and is not checked
//      in that mode.
//   3. **The mask / `c_scale` / wide-exp tables are consumed TWICE.** The
//      forward chain routes them through `verify_attn_half_sound_general`, which
//      calls `resident::attn::sound::public_params_match_specs`. The BACKWARD does
//      not: `verify_attn_softmax_forward_close_ext` is handed
//      `cap.attn_cap.mask` and `cap.attn_cap.tables` straight out of the
//      prover's capture, and `AttnBwdPublic` likewise takes `cap.attn_cap.rope_c`
//      / `rope_s`. Those were UNVERIFIED public constants on the training path.
//      They are recomputed here, once per layer, before any sub-proof replays.
//
// DIRECTION RULE, inherited verbatim: under-declaration (declared COARSER than
// the dataflow's exponent) is the attack, so every site that can be is checked
// by EQUALITY. The two prover-TIGHTENED sites (`mlp.out`, `layer.x3`) get the
// same `declared <= analytic` + maximal-tightening pair, which together
// reconstruct `scale::tighten`'s unique answer.
// ---------------------------------------------------------------------------

use crate::resident::model::sound::{
    check_tightened, revealed_frac, ExponentFault, LayerLeafFracs,
};
use crate::resident::attn::sound::{
    c_scale_spec, causal_mask_spec, wide_exp_tables_spec, AttnHalfDims,
};
use crate::scale::Frac;

// The fault type, the declaration lifter and the public-constant borrow all moved
// to `resident::model::sound` when the two validators became one body (step 3b).
// Re-exported here because every training gate and `TrainStepPublic`'s callers
// name them through this module.
pub use crate::resident::model::sound::{
    attn_constants_of, declared_layer_fracs, AttnConstantsRef, DeclaredLayerFracs, ExponentRows,
    RowScales, TrainExponentFault,
};

/// The training-step exponent ledger — the same nine-site canonical order the
/// inference ledger uses, reused verbatim so the two paths cannot drift.
///
/// Takes the LIFTED declaration rather than the capture, because the verifier is
/// this ledger's only consumer and the verifier must not need a capture. The
/// bytes are unchanged: `exponent_ledger` IS
/// `exponent_ledger_declared ∘ declared_layer_fracs`.
///
/// Absorbed by [`absorb_train_public_metadata`] before the first challenge.
pub fn train_exponent_ledger(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
) -> crate::scale::ExponentLedger {
    crate::resident::model::sound::exponent_ledger_declared(x0_frac, declared)
}

/// **THE HANDLE-FREE PROJECTION OF ONE LAYER'S FORWARD CAPTURE** — everything the
/// TRAINING verifier reads out of a [`LayerCapture`], and nothing else.
///
/// The inference twin is [`crate::resident::model::sound::LayerVerifyView`] and this
/// is the same move for the same reason. A `LayerCapture` owns `DeviceResident`
/// buffers behind an `Arc<GpuMatrix>` behind a raw device pointer, so an auditor
/// on another machine cannot be handed one — while everything the training verify
/// path actually touches is a `u32` frac, a public table, or a per-head softmax
/// denominator. That was MEASURED (`CHAINED_RUN_ARTEFACT.md` §5.1) before it was
/// typed: no `DeviceResident` field is read anywhere on the verify path.
///
/// The weight commitments are NOT here — unlike the inference view, the training
/// path already carries them separately in [`TrainStepCommitments`].
///
/// # What this does and does not buy
///
/// It removes the live witness from the STATEMENT. It does not by itself make any
/// of these values checked: `declared` is recomputed by
/// [`validate_train_exponents_parts`], `constants` is recomputed by that same
/// validator's TRAINING-only public-constant rows, `table` is held to the public
/// SiLU spec. (The per-head softmax denominators used to live here too; since
/// `BREAK3_RIDERS.md` rider 2 the verifier DERIVES them from the wide-exp
/// deltas, so there is nothing to carry.)
/// Those bindings live exactly where they lived before; this type neither adds nor
/// removes one. Moving a value into a struct called "view" does not make it
/// public — see [`TrainStepPublic`]'s field table.
pub struct TrainLayerView<'a> {
    /// The fifteen declared exponents, lifted.
    pub declared: DeclaredLayerFracs,
    /// The four public attention constants (causal mask, `c_scale`, RoPE tables,
    /// wide-exp digit tables), borrowed.
    pub constants: AttnConstantsRef<'a>,
    /// The MLP half's public gather table.
    pub table: &'a crate::lookup::Table<B>,
}

impl<'a> TrainLayerView<'a> {
    /// The PROVER's lift — the one place a capture and a statement meet.
    pub fn of_capture(cap: &'a LayerCapture) -> Self {
        TrainLayerView {
            declared: declared_layer_fracs(cap),
            constants: attn_constants_of(cap),
            table: &cap.mlp.table,
        }
    }

    /// [`Self::of_capture`] over a whole model's captures, in layer order.
    pub fn of_captures(caps: &'a [LayerCapture]) -> Vec<Self> {
        caps.iter().map(Self::of_capture).collect()
    }

    /// Just the declarations — what [`absorb_train_public_metadata`] needs, for
    /// the gates that absorb directly without building a whole statement.
    pub fn declared_of(caps: &[LayerCapture]) -> Vec<DeclaredLayerFracs> {
        caps.iter().map(declared_layer_fracs).collect()
    }
}

/// The ONE SiLU index spec [`TrainStepPublic::silu_spec`] is held to, derived
/// from a whole-model forward capture.
///
/// `TrainStepPublic` carries ONE spec for the whole model where the inference
/// twin carries one per layer, and the layers' `gate_frac` DO differ. The MAXIMUM
/// is the correct single choice under a PRECONDITION — the bin is a function of
/// the VALUE, so declaring a frac FINER than a buffer's own is harmless while the
/// restated mantissa stays inside the 62-bit budget — so the spread is CHECKED
/// here, not assumed. `σ` has no such freedom and must agree outright.
///
/// This lives in the module (rather than in `#[cfg(test)]`, where it was) because
/// every caller that builds a `TrainStepPublic` needs it and there must be one
/// definition of it: a bench deriving the spec differently from the gate is a
/// bench proving a different statement.
pub fn model_silu_index_spec(caps: &[LayerCapture]) -> mlp::SiluIndexSpec {
    assert!(!caps.is_empty(), "a whole-model capture has at least one layer");
    let shift = caps[0].mlp.gate_shift();
    let (mut lo, mut frac) = (u32::MAX, 0u32);
    for c in caps {
        assert_eq!(c.mlp.gate_shift(), shift, "σ must agree across layers");
        lo = lo.min(c.mlp.gate_frac);
        frac = frac.max(c.mlp.gate_frac);
    }
    assert!(
        frac - lo <= 8 && frac <= crate::scale::MANTISSA_BITS,
        "the shared-frac shortcut needs every layer's mantissa to survive being \
         restated at the MAX frac (spread {}, max {frac})",
        frac - lo
    );
    mlp::SiluIndexSpec { gate_frac: frac, gate_shift: shift }
}

/// Domain tag for [`TrainSiluSpec::absorb`]. Follows the `zkml/<name>/vN`
/// convention `scale.rs` states.
pub const TRAIN_SILU_SPEC_TAG: &[u8] = b"zkml/train-silu-spec/v1";

/// **THE WIRE FORM OF A TRAINING STEP'S TWO SiLU SPECS — DATA, NOT CLOSURES.**
///
/// `TrainStepPublic::silu_spec` and `::silu_prime_spec` are
/// `&dyn Fn(B) -> B`. A closure has no wire representation at all, so a
/// `TrainStepStatement` cannot carry them and `VERIFIER_BOUNDARY.md` §9(c) lists
/// them as one of the things blocking the training statement. This is the same
/// answer the inference boundary already gave
/// (`zkml_verifier::sound_inference::LayerStatement::silu_format` +
/// `SiluIndex`), lifted to the training pair: **three integers**.
///
/// # Why this is a derivation and not a relabelled free parameter
///
/// The guardrail is "do not move an unbound value into the statement and call it
/// bound" (that is how `LayerLeafFracs` happened). This passes it for the same
/// two reasons `silu_format` does, and the reasons are worth restating because
/// the DERIVATIVE half is new:
///
///  * **The value space is DEFINITIONS, not arrays.** `format` selects the output
///    grid only; both admissible values name real `silu` / real `silu'` at the
///    real 256 fp8 bins ([`mlp::silu_public_table`] /
///    [`mlp::silu_prime_public_table`]). There is no assignment under which the
///    verifier accepts a nonlinearity — or a derivative — nobody defined. An
///    unknown discriminant is REFUSED by [`Self::shape_ok`], never defaulted:
///    silently choosing one of two non-equivalent behaviours is the defect, not
///    the fix.
///  * **A wrong declaration is refused ARITHMETICALLY.** The verifier builds
///    `spec` from this and `check_table_spec` holds the prover's own gather
///    tables to it (`verify_train_step_sound`, and the MLP adjoint unit for the
///    derivative half unconditionally since A5). A prover that gathered through
///    a different table produces outputs the derived spec does not reproduce.
///
/// `idx` is the public binning ([`mlp::silu_index`]) — the DATA the closure
/// closed over, already derived from the captures by [`model_silu_index_spec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainSiluSpec {
    /// [`zkml_verifier::sound_inference::SILU_FORMAT_FP8`] or `..._BF16`. Shared
    /// with the inference statement on purpose: one discriminant space, so the
    /// two boundaries cannot drift into meaning different things by the same
    /// byte.
    pub format: u8,
    pub idx: mlp::SiluIndexSpec,
}

impl TrainSiluSpec {
    /// Refuse an unknown output-format discriminant. Structural screen, run
    /// BEFORE either resolver is called.
    pub fn shape_ok(&self) -> bool {
        self.format == zkml_verifier::sound_inference::SILU_FORMAT_FP8
            || self.format == zkml_verifier::sound_inference::SILU_FORMAT_BF16
    }

    /// The FORWARD spec, RECOMPUTED from the definition. `None` for an unknown
    /// discriminant — a caller that unwraps a default here has re-opened the hole
    /// this type closes.
    pub fn forward(&self) -> Option<Box<dyn Fn(B) -> B + Send + Sync>> {
        let idx = self.idx;
        match self.format {
            zkml_verifier::sound_inference::SILU_FORMAT_FP8 => {
                Some(Box::new(mlp::silu_spec_public::<Fp8>(idx)))
            }
            zkml_verifier::sound_inference::SILU_FORMAT_BF16 => {
                Some(Box::new(mlp::silu_spec_public::<crate::bf16::Bf16>(idx)))
            }
            _ => None,
        }
    }

    /// The DERIVATIVE spec, RECOMPUTED from the definition — the half
    /// `VERIFIER_BOUNDARY.md` finding #3 was about.
    pub fn derivative(&self) -> Option<Box<dyn Fn(B) -> B + Send + Sync>> {
        let idx = self.idx;
        match self.format {
            zkml_verifier::sound_inference::SILU_FORMAT_FP8 => {
                Some(Box::new(mlp::silu_prime_spec_public::<Fp8>(idx)))
            }
            zkml_verifier::sound_inference::SILU_FORMAT_BF16 => {
                Some(Box::new(mlp::silu_prime_spec_public::<crate::bf16::Bf16>(idx)))
            }
            _ => None,
        }
    }

    /// The canonical word encoding — what a statement carries and what
    /// [`Self::absorb`] commits to.
    pub fn encode(&self) -> [u64; 3] {
        [self.format as u64, self.idx.gate_frac as u64, self.idx.gate_shift as u64]
    }

    /// Inverse of [`Self::encode`]. `None` on a wrong arity, an out-of-range
    /// discriminant, or a `gate_frac` a `u32` cannot hold — three ways to be
    /// asked to accept something nobody defined.
    pub fn decode(w: &[u64]) -> Option<Self> {
        let [f, gf, gs] = <[u64; 3]>::try_from(w).ok()?;
        let out = Self {
            format: u8::try_from(f).ok()?,
            idx: mlp::SiluIndexSpec { gate_frac: u32::try_from(gf).ok()?, gate_shift: gs as i64 },
        };
        out.shape_ok().then_some(out)
    }

    /// Bind the declaration into the transcript before the first challenge
    /// derived from it. The WEAKER half — the resolvers above are the binding —
    /// kept for the same reason [`crate::stark::norm::RmsNormParams::absorb`] is.
    pub fn absorb(&self, t: &mut Transcript) {
        t.absorb_bytes(TRAIN_SILU_SPEC_TAG);
        t.absorb_u64s(&self.encode());
    }
}

/// PROVER SIDE of the same map: WHICH public nonlinearity is this step's forward
/// table, at this capture's binning? The training twin of
/// `verifier_boundary::silu_format_of`.
///
/// `None` for a table that is neither public SiLU — a protocol fixture's
/// hash-derived table is legitimately here, and the point of returning `None` is
/// that **no statement can be made about it**, rather than that one is invented.
/// The two PRODUCTION training entry points
/// (`examples/resident_sound_train_bench.rs`, `tests/train_profile_residue.rs`)
/// both run `mlp::silu_public_table::<Fp8>()` since `VERIFIER_BOUNDARY.md` §5.3,
/// so both lift.
pub fn train_silu_spec_of(caps: &[LayerCapture], silu_table: &[B]) -> Option<TrainSiluSpec> {
    let format = match mlp::silu_content_of(silu_table) {
        mlp::SiluContent::Fp8 => zkml_verifier::sound_inference::SILU_FORMAT_FP8,
        mlp::SiluContent::Bf16 => zkml_verifier::sound_inference::SILU_FORMAT_BF16,
        mlp::SiluContent::Unchecked => return None,
    };
    Some(TrainSiluSpec { format, idx: model_silu_index_spec(caps) })
}

/// Build one layer's [`LayerLeafFracs`] from the PUBLIC fp8 weights the caller
/// handed the forward — the training entry point to
/// [`crate::resident::model::sound::layer_leaf_fracs`], mirroring it
/// mechanism-for-mechanism so the two paths cannot drift.
///
/// Note `attn_r` / `mlp_rf` are `&[]`: leaf-frac extraction reads the WEIGHTS
/// only. The row scales are the certificate's on this path and are never a
/// caller-supplied leaf here.
pub fn layer_fp8_leaf_fracs(lf: &LayerFp8) -> LayerLeafFracs {
    let lw = LayerWeights {
        heads: (0..lf.wq.len()).map(|h| HeadW { wq: &lf.wq[h], wo: &lf.wo[h] }).collect(),
        kv: (0..lf.wk.len()).map(|g| KvW { wk: &lf.wk[g], wv: &lf.wv[g] }).collect(),
        wgate: &lf.wgate,
        wup: &lf.wup,
        wdown: &lf.wdown,
        silu_table: &lf.silu_table,
        attn_r: &[],
        mlp_rf: &[],
        scales: crate::scale::WeightScales::NONE,
    };
    crate::resident::model::sound::layer_leaf_fracs(&lw)
}

/// Domain tag for the learning-rate binding.
pub const TRAIN_LR_TAG: &[u8] = b"zkml/train-lr/v1";

/// Domain tag for the leaf-frac metadata binding (task 4's cheap half).
pub const LEAF_FRACS_TAG: &[u8] = b"zkml/layer-leaf-fracs/v1";

/// Domain tag for the RUN COORDINATES: which step of which run this is, and a
/// commitment to the batch it consumed.
pub const TRAIN_STEP_TAG: &[u8] = b"zkml/train-step-index/v1";

/// Bind the step's PUBLIC EXPONENT METADATA into the transcript before the first
/// challenge: the nine-site ledger, and the [`LayerLeafFracs`] the ledger's
/// derivations are checked against.
///
/// # The `LayerLeafFracs` trust boundary (why an absorb is all that is available)
///
/// `LayerLeafFracs` is format metadata *about* the committed weights, not a
/// consequence *of* the commitments — the standing `silu_specs` obligation with
/// a different noun. Nothing proves that the polynomial behind a master's
/// commitment is the field embedding of an fp8 tensor whose finest grid is the
/// declared `frac`. Absorbing the fracs does not create that proof; it makes the
/// declaration part of the statement's fingerprint, so a prover cannot choose it
/// after seeing a challenge and a verifier holding different metadata is running
/// a different protocol. FULL binding needs the weight commitment itself to
/// carry format metadata (a committed exponent alongside the committed
/// mantissas, or a range/format argument over the committed polynomial); that is
/// recorded in `SOUNDNESS.md` as an open obligation, not closed here.
///
/// # The step index and the batch commitment
///
/// `step` and `tokens` are absorbed FIRST, under their own tag, and they are the
/// reason every stored training fingerprint in the tree rebaselined on
/// 2026-08-14. That cost was paid deliberately and once: `TRAINING_CROSS_STEP.md`
/// §6.2 kept the index out of the prototype precisely so this absorb would move
/// only a single time, together with the batch commitment that replaced the
/// plaintext `token_ids`. Both are statement-level facts a challenge must depend
/// on — a prover who could choose which step a proof is for, or which batch it is
/// about, after seeing a challenge has the freedom the chain exists to remove.
pub fn absorb_train_public_metadata(
    step: u64,
    tokens: &TokenCommitment,
    x0_frac: u32,
    lr: B,
    // The LIFTED declaration, not the capture: this is the verifier's absorb and a
    // verifier must not need a `LayerCapture`. Byte-identical — see
    // [`train_exponent_ledger`].
    declared: &[DeclaredLayerFracs],
    leaves: &[LayerLeafFracs],
    attn_rms: &[RmsNormParams],
    mlp_rms: &[RmsNormParams],
    head_rms: &RmsNormParams,
    t: &mut Transcript,
) {
    // THE RUN COORDINATES. First, so a step index or a batch that differs is a
    // different protocol from the first byte rather than from the first
    // arithmetic check that happens to notice.
    t.absorb_bytes(TRAIN_STEP_TAG);
    t.absorb_u64s(&[step]);
    t.absorb_bytes(&tokens.absorb_bytes());
    train_exponent_ledger(x0_frac, declared).absorb(t);
    // THE LEARNING RATE. It was absorbed NOWHERE in the repo, while
    // `a_negative_learning_rate_is_refused`'s doc asserted in as many words that
    // "`lr` is public and correctly absorbed" and rested a soundness argument on
    // it. The claim was false; this makes it true rather than softening it.
    //
    // What the absence did and did not cost. `lr` is a VERIFIER-HELD statement
    // parameter, not a proof field, so a prover cannot move it — and a
    // prover/verifier DISAGREEMENT about it was already caught, because
    // `verify_sgd_update_ext` emits `W = W' + lr·grad_w_at` and that claim is
    // then opened against the committed master, which fails for the wrong `lr`.
    // So this is not a closed forgery. What it buys is what every other public
    // parameter in this absorb buys: `lr` becomes part of the statement's
    // FINGERPRINT, so the disagreement is refused BEFORE the first challenge
    // instead of surviving to a master open several arguments later, and a
    // future caller who reads `lr` somewhere the anchor does not cover inherits
    // the binding instead of inheriting the gap.
    t.absorb_bytes(TRAIN_LR_TAG);
    t.absorb_field_element(&lr);
    // T10. `attn_rms` / `mlp_rms` are `TrainStepPublic` arguments that
    // `validate_train_exponents` CONSUMES but did not derive, and that no absorb
    // path anywhere in the repo took. Five holes of exactly this shape were
    // closed in two weeks — including the RMSNorm row-scale VECTOR under
    // `ROWSCALE_TAG` — and the parameters that DERIVE that vector were missed by
    // all five. Two lists, absorbed under their own tag, each length-framed.
    crate::stark::norm::absorb_rms_params_list(t, attn_rms);
    crate::stark::norm::absorb_rms_params_list(t, mlp_rms);
    // VERIFIER-BOUNDARY finding #2. The head's statement was in EXACTLY the state
    // T10 was written about, one site over: absorbed nowhere (this function took
    // only the two lists) and validated nowhere but `n_col`. It is absorbed as a
    // one-element LIST rather than through `RmsNormParams::absorb`, so the
    // length-framing that keeps `[a]` and `[a, a]` apart also keeps the head's
    // statement from re-segmenting against the `mlp_rms` list that precedes it.
    //
    // The absorb is the WEAKER half and is NOT the fix — `r_frac` and
    // `accuracy_bits` have nothing here to be derived FROM, exactly as at the
    // attn/mlp sites, so this is all that is available for those two. The fix is
    // the `head.rms_in` EQUALITY row in
    // `resident::model::sound::validate_exponent_rows`, which derives `n_col`,
    // `in_frac` and `eps_magnitude` from the last layer's `x3` reveal.
    crate::stark::norm::absorb_rms_params_list(t, std::slice::from_ref(head_rms));
    t.absorb_bytes(LEAF_FRACS_TAG);
    t.absorb_u64s(&[leaves.len() as u64]);
    for lf in leaves {
        t.absorb_u64s(&[lf.wq.len() as u64, lf.wo.len() as u64, lf.wk.len() as u64, lf.wv.len() as u64]);
        for v in lf.wq.iter().chain(&lf.wo).chain(&lf.wk).chain(&lf.wv) {
            t.absorb_u64s(&[*v as u64]);
        }
        t.absorb_u64s(&[lf.up as u64, lf.down as u64, lf.silu as u64]);
    }
}

/// NET (2), TRAINING — [`validate_exponent_rows`] with [`ExponentRows::TRAINING`].
///
/// Recompute every derived exponent of a proven SGD step — and every public
/// attention constant the training path consumes — from leaves the verifier holds
/// independently, and refuse a declaration that differs.
///
/// `caps` supplies the DECLARED exponents (prover-supplied, and the same ones
/// [`train_exponent_ledger`] binds). `layers` supplies the BACKWARD's d-RMSNorm
/// certificates, from which the row scales — and hence `attn.n1`'s and
/// `mlp.normed`'s row-scale exponents — are derived. `forward` supplies the cast
/// reveals the intermediate FORMATS are read off; everything else is
/// verifier-held truth.
///
/// `forward` is in REDUCTION order (last layer first); `caps`, `layers`,
/// `leaves`, `attn_rms`, `mlp_rms` are in LAYER order.
///
/// # What is different from the inference wrapper, and what is not
///
/// Exactly two things, and both are now DATA rather than a second copy of the
/// body ([`ExponentRows::TRAINING`]):
///
///   1. **The public constants are recomputed here.** The forward chain routes
///      the mask / `c_scale` / digit tables through `public_params_match_specs`;
///      the training BACKWARD reads them straight out of the prover's capture and
///      routes them through nothing.
///   2. **The RMSNorm geometry rows run.** Only the training path has an
///      `RmsNormParams` to refuse.
///
/// The row scales themselves are the one place a training binding is STRICTLY
/// STRONGER than its inference twin: inference takes `attn_r` / `mlp_rf` as
/// verifier arguments, while these come from the backward's own d-RMSNorm reveal
/// ([`head::certified_rf`], obligations 4 and 7), rsqrt-checked against the
/// revealed `sum_sq` of the very buffer the layer normalized. That is a
/// difference in the INPUTS, not in the rows, which is why it needs no flag.
///
/// # What runs with the forward chain OFF
///
/// [`Joins::chain`] `== false` is the pre-obligation-5 protocol, kept so the
/// mutation gates can execute the gap it closes, and already documented as a
/// STRICTLY WEAKER protocol. See [`validate_exponent_rows`] for the exact list;
/// a caller must pass [`Joins::ALL`].
#[allow(clippy::too_many_arguments)]
pub fn validate_train_exponents(
    x0_frac: u32,
    caps: &[LayerCapture],
    attn_rms: &[RmsNormParams],
    mlp_rms: &[RmsNormParams],
    head_rms: &RmsNormParams,
    // The LM head's wide-exp statement plus the tied master's fp8 reveal
    // (VERIFIER-BOUNDARY finding #8's `head.wide_exp` row). `None` is the
    // pre-row protocol and exists only so the gate can mutation-test it; a
    // production caller passes `Some`.
    head_wide: Option<crate::resident::model::sound::HeadWideExp<'_>>,
    layers: &[LayerTrainProof],
    forward: Option<&[crate::resident::layer_sound::LayerProof]>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), TrainExponentFault> {
    let declared: Vec<DeclaredLayerFracs> = caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> = caps.iter().map(attn_constants_of).collect();
    validate_train_exponents_parts(
        x0_frac, &declared, &constants, attn_rms, mlp_rms, head_rms, head_wide, layers, forward,
        leaves, rope_cfg, adims,
    )
}

/// [`validate_train_exponents`] over the LIFTED declarations and constants.
///
/// Production only ever reaches this through the wrapper above, which builds both
/// lists off the captures. It is public so a gate can forge exactly one
/// declaration or one public constant and assert the SITE the validator refuses
/// at — a rejection for the wrong reason is not a passing gate.
#[allow(clippy::too_many_arguments)]
pub fn validate_train_exponents_parts(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    attn_rms: &[RmsNormParams],
    mlp_rms: &[RmsNormParams],
    // The MODEL HEAD's RMSNorm statement — derived by EQUALITY against the last
    // layer's `x3` reveal (VERIFIER-BOUNDARY finding #2). See the `head.rms_in`
    // row in `resident::model::sound::validate_exponent_rows`.
    head_rms: &RmsNormParams,
    // See [`validate_train_exponents`].
    head_wide: Option<crate::resident::model::sound::HeadWideExp<'_>>,
    layers: &[LayerTrainProof],
    forward: Option<&[crate::resident::layer_sound::LayerProof]>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), TrainExponentFault> {
    if layers.len() != declared.len() || attn_rms.len() != declared.len()
        || mlp_rms.len() != declared.len()
    {
        return Err(crate::resident::model::sound::ExponentFault::Arity {
            layer: 0,
            what: "per-layer list length",
        }
        .into());
    }
    // THE CERTIFIED ROW SCALES. `certified_rf` reads `r_magnitude`, which
    // `verify_drmsnorm_matrix_chained_ext` rsqrt-checks against the revealed
    // `sum_sq` of the very buffer this layer normalized. That makes the derivation
    // agree with the forward's own `rowscale(x_frac, leaf_frac(r))` BY
    // CONSTRUCTION — including after the `derive_row_scales` double-count fix,
    // which removed the caller-side `x_frac + r_frac` pre-add so that `r_frac` is
    // counted exactly once.
    // §5.6 row 3: `certified_rf` is where a hostile `r_frac` used to reach
    // `pow2`'s assert, and these two calls are INSIDE the validator that was
    // supposed to bound it. It now refuses, and the validator reports the fault.
    let rms_fault = || crate::resident::model::sound::ExponentFault::Arity {
        layer: 0,
        what: "RmsNormParams outside the admissible domain",
    };
    let attn_r: Vec<Vec<B>> = (0..layers.len())
        .map(|l| head::certified_rf(&layers[l].attn.drms, &attn_rms[l]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(rms_fault)?;
    let mlp_rf: Vec<Vec<B>> = (0..layers.len())
        .map(|l| head::certified_rf(&layers[l].mlp.drms, &mlp_rms[l]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(rms_fault)?;
    crate::resident::model::sound::validate_exponent_rows(
        x0_frac,
        declared,
        constants,
        forward.map(crate::resident::model::sound::LayerSource::Resident).as_ref(),
        RowScales::plain(&attn_r, &mlp_rf),
        Some((attn_rms, mlp_rms)),
        Some(head_rms),
        head_wide,
        leaves,
        rope_cfg,
        adims,
        ExponentRows::TRAINING,
    )
}

// ---------------------------------------------------------------------------
// The prover.
// ---------------------------------------------------------------------------

/// **WHAT A `TrainStepStatement` WOULD HAVE TO CARRY** — the checked list of
/// `VERIFIER_BOUNDARY.md` §9(c), as of 2026-08-05.
///
/// §9(c) forbids building the training statement while unbound values remain,
/// because a statement enshrines whatever it carries as "public" — which is how
/// `LayerLeafFracs` happened. This block is the list, re-checked rather than
/// inherited, so that the next agent starts from the state and not from the
/// blocker note.
///
/// | field | status | what the statement carries |
/// |---|---|---|
/// | `caps` (all 15 declared fracs) | **DERIVED** | the declarations; every one recomputed by [`validate_train_exponents`] |
/// | `attn_rms`, `mlp_rms`, `head_rms` | **DERIVED** (`n_col`, `in_frac`, `eps`) | 5 integers × (2L+1) |
/// | …their `r_frac` | **absorbed, and TESTED** — see [`crate::stark::norm::RmsNormParams::check_bound_to`]. Bound at attn/mlp by the `attn.n1` / `mlp.gate` equality rows through `certified_rf`; at the head by the absorb alone. The "same real `r`" argument was executed and HOLDS. | one integer per site |
/// | …their `accuracy_bits` | **absorbed only.** Not this workstream's: the training fixture runs `0`, at which clause (4) is one-sided. `train-soundchain` (c8fa57d) derives it against a protocol constant. | one integer per site |
/// | `head_tables` (`WideExpConfig`) | **DERIVED** (finding #8, 2026-08-05): `digit_bits` / `out_frac_bits` by equality, `num_digits` bounded `4..=8`, `frac_bits` bounded by `in_frac + leaf(rf) + realized_frac(W_unemb)` | 4 integers |
/// | `silu_spec`, `silu_prime_spec` | **DERIVED, and they now have a WIRE FORM** (finding #3, 2026-08-05): [`TrainSiluSpec`], 3 integers, a selector over derivations | 3 integers |
/// | `deriv_tables` | **DERIVED** — `check_table_spec` against the above | nothing (recomputed) |
/// | `onehot` | **DERIVED** from `token_ids` (finding #1) | nothing |
/// | `sum_exp_int`, `sum_exp_field` | **DERIVED** — `denominators_ok` + the Σexp tie | the reveal, already in the proof |
/// | `lr` | **CHECKED** (`lr_is_wellformed`) and absorbed | one field element |
/// | `dims`, `token_ids`, `master_frac`, `softmax_frac`, `rope_cfg`, `joins`, `lr_frac` | **VERIFIER-HELD.** No executed forgery exists for any of them and none is possible: they are the auditor's own description of what it asked to be proven. `lr_frac`, `dims`, `rope_cfg` and `joins` are not absorbed today, which is a statement-FINGERPRINT gap and not a soundness one — a prover and a verifier holding different ones are running different protocols and every downstream arithmetic check already diverges. **A statement closes all four for free, by being hashed.** Deliberately NOT given a bespoke absorb: that is ceremony, and this repo's rule is that ceremony hides the difference between a binding and a note. | the values themselves |
/// | `x0_frac` | **A TRUST BOUNDARY, and the statement's own subject.** It is the frac the embedded input is an exact dyadic at, and it is what the step is proven *about* rather than proven. `derive_row_scales_with_edge` asserts prover-side that it is `x0`'s REALIZED frac (over-declaring costs `2·Δ` bits of layer-0's mean-square headroom, toward the wrap the RMSNorm equality exists to refuse), and layer 0's `attn.rms_in` row derives `in_frac` from it by EQUALITY — so a wrong `x0_frac` is a wrong statement, not an accepted forgery. NET (2)'s only ungrounded exponent leaf. | one integer |
/// | `leaves` ([`LayerLeafFracs`]) | **A TRUST BOUNDARY, stated at [`absorb_train_public_metadata`].** Format metadata *about* the committed weights, not a consequence *of* them: nothing proves the polynomial behind a master's commitment is the field embedding of an fp8 tensor whose finest grid is the declared frac. Absorbing it makes the declaration part of the fingerprint; it does not create that proof. FULL binding needs the weight commitment to be over a RANGE-CONSTRAINED encoding — a PCS-level change, not a row. | 7 + 4·heads integers per layer |
///
/// **Still blocking, in one line each.** (i) `accuracy_bits` at all three sites
/// (another workstream's, and the one-sided band at `0` is the live half); (ii)
/// `leaves` and `x0_frac` are trust boundaries a statement makes explicit rather
/// than closes; (iii) `TrainSiluSpec` is built and gated but NOT yet a field of
/// `TrainStepPublic` — adding one breaks every caller's struct literal, and
/// `examples/resident_sound_train_bench.rs` is another workstream's this
/// session. That is the only piece of (iii) that is wiring.
///
/// The public parameters the verifier is given out of band (the same trust model
/// as `verify_model_sound`: witness-derived but PUBLIC, checked separately).
///
/// There is deliberately NO row-scale field. The backward's `drmsnorm_reduce`
/// certifies each `r` against the buffer it normalized, and the FORWARD chain is
/// driven off that same certificate ([`crate::resident::head::backward_sound::certified_rf`]),
/// so no RMSNorm scalar is trusted in either direction. `attn_r` used to sit here
/// and was already read by nothing but an arity check; taking it out is how that
/// stays visible.
pub struct TrainStepPublic<'a> {
    pub dims: InferenceDims,
    pub lr: B,
    /// The PUBLIC frac `lr` is declared to be an exact dyadic at.
    ///
    /// Over Goldilocks every element is `m·2^-k` for some `k`, so "`lr` is a
    /// learning rate" is not a statement until `k` is public. Checked by
    /// [`VerifyPolicy::require_wellformed_lr`], together with `lr != 0`.
    pub lr_frac: u32,
    pub master_frac: u32,
    pub softmax_frac: u32,
    /// The STATEMENT's own input exponent — the frac the embedded input `x0` is an
    /// exact dyadic at. NET (2)'s only ungrounded exponent leaf: it is part of
    /// what is being proven *about*, not proven. Every other exponent in the step
    /// is derived from it (or from a format) by [`validate_train_exponents`].
    pub x0_frac: u32,
    /// **WHICH STEP OF THE RUN THIS IS**, and the second half of what makes a
    /// chain of steps a RUN.
    ///
    /// `TRAINING_CROSS_STEP.md` §3 bound step `t`'s output masters to step
    /// `t+1`'s input masters, which orders the steps *relatively*. It left the
    /// index out deliberately, so that its Fiat–Shamir rebaseline could be paid
    /// once, together with the anchor's — this is that change, and it is what
    /// turns the walk into a path:
    ///
    /// * a self-loop (`C_{t+1} = C_t`, a step whose weights do not move) can no
    ///   longer be traversed twice, because the two traversals declare the same
    ///   index and [`crate::train_run::check_run_structure`] requires
    ///   `0, 1, …, N-1`;
    /// * the batch commitment is hashed WITH the index, so a batch cannot be
    ///   presented at two steps;
    /// * the dataset schedule's position is a function of `t`
    ///   ([`crate::shard_bind::schedule_position`]), so an index that is not the
    ///   run's is a shard that is not the schedule's.
    ///
    /// It is ABSORBED (by [`absorb_train_public_metadata`]) rather than merely
    /// held, so a prover and a verifier who disagree about which step this is
    /// diverge before the first challenge instead of never.
    pub step: u64,
    /// **THE BATCH, AS A COMMITMENT.**
    ///
    /// This field used to be `token_ids: &'a [usize]` — the step's training data,
    /// in the clear, in the published statement. That is the direct violation of
    /// `PRODUCT_REQUIREMENTS.md`'s privacy requirement: every other field of this
    /// struct is the auditor's own description of what it asked to be proven,
    /// and this one was the lab's corpus.
    ///
    /// What it changes and what it does NOT change is stated at
    /// [`TokenCommitment`], and the short version is: the run's PUBLISHED
    /// artefact no longer contains the data, and the VERIFIER still needs it
    /// ([`TokenOpening`], handed to
    /// [`verify_train_step_sound`] out of band, checked against this field).
    ///
    /// Every binding the plaintext field carried is preserved, and none of them
    /// was weakened: the CE one-hot is still DERIVED from the ids (finding #1)
    /// and `x0` is still proven to be `gather(E_fp8, ids)` (`Joins::embed_gather`)
    /// — both now read the ids out of the checked opening rather than out of the
    /// statement.
    pub tokens: TokenCommitment,
    /// **THE FORWARD CAPTURE, PROJECTED** — and the field this struct was named
    /// for and blocked by.
    ///
    /// This used to be `caps: &'a [LayerCapture]`, the prover's LIVE forward
    /// witness: `DeviceResident<B>` buffers behind `Arc<GpuMatrix>` behind a raw
    /// device pointer. That single field is why `CHAINED_RUN_ARTEFACT.md` §5.1a
    /// had to say that the run auditor verifies the CHAIN and not the STEPS —
    /// not because the witness was needed, but because **the statement TYPE was
    /// the witness type**, so no auditor could be handed one.
    ///
    /// [`TrainLayerView`] is the projection, and its contents are what a trace of
    /// this verifier actually reads: fifteen `u32` fracs, four public attention
    /// constants, one public gather table and the per-head softmax denominators.
    /// No `DeviceResident` field is touched anywhere below.
    ///
    /// OWNED rather than borrowed, unlike every other list here: a view is built
    /// from a capture (prover side) or from a decoded statement (auditor side),
    /// and in both cases the natural owner is this struct. Borrowing would force
    /// every caller to keep a parallel `Vec` alive for no gain.
    pub layers: Vec<TrainLayerView<'a>>,
    pub attn_rms: &'a [RmsNormParams],
    pub mlp_rms: &'a [RmsNormParams],
    /// **CLOSED (VERIFIER-BOUNDARY finding #2) — T10's EQUALITY, at the one site
    /// T10 never reached.**
    ///
    /// It used to be bound by nothing at all: absorbed nowhere (the absorb took
    /// only the two lists) and validated nowhere
    /// (`resident::head::backward_sound`'s verifier checks `n_col` against `nm` and
    /// nothing else) — while its `r_frac` drives the FORWARD row-scale operand
    /// through [`crate::resident::head::backward_sound::certified_rf`]. Measured on
    /// the L=1 fixture, `in_frac` over-declared by EIGHT BINADES verified the
    /// whole step, and so did `eps_magnitude = 0`.
    ///
    /// The recorded reason for leaving it open was that there is no cast reveal
    /// for `x_final` to reduce, so the equality needed "the head's own exponent
    /// chain". **The chain is the layer loop's own tail.** `x_final` IS the last
    /// layer's `x3` — [`derive_row_scales`] computes `head_rms =
    /// rms_site(&cur, …)` and then `let x_final = cur` — so the right-hand side
    /// is the REALIZED frac of that layer's `x3` cast reveal, which
    /// [`crate::resident::model::sound::validate_exponent_rows`] already computed at
    /// the end of every iteration and discarded. Its `head.rms_in` row now uses
    /// it: `n_col`, `in_frac` and `eps_magnitude` are equalities against values
    /// the VERIFIER recomputes.
    ///
    /// `r_frac` and `accuracy_bits` are NOT derived — the same scope, and the same
    /// stated reason, as the attn/mlp sites
    /// ([`RmsNormParams::check_geometry_bound_to`]). They are ABSORBED (by
    /// [`absorb_train_public_metadata`], which now takes this field), and each is
    /// refused downstream: `r_frac` by the forward `rowscale_reduce` that
    /// `certified_rf` feeds, `accuracy_bits` by `check_rsqrt_approx`'s own band.
    /// Both facts are ASSERTED, not assumed, by
    /// [`tests::a_forged_head_rmsnorm_statement_is_refused_by_its_own_derivation`].
    pub head_rms: RmsNormParams,
    /// Per layer, the SiLU-derivative table the backward gathered through.
    pub deriv_tables: &'a [Table<B>],
    /// The public spec each layer's forward SiLU table is held to (obligation 6).
    pub silu_spec: Spec<'a>,
    /// …and its derivative.
    pub silu_prime_spec: Spec<'a>,
    /// **FINDING #1 CLOSED — there is deliberately no `onehot` field here.**
    ///
    /// The dense `S×V` target indicator used to sit at this line as a free
    /// `&[B]`, bound only to itself by `stark::train::ext::verify_ce_grad_ext`.
    /// `token_ids` was three fields up the struct the whole time and nothing
    /// connected them, so a prover could attest a step whose loss — and hence
    /// every published weight update — was taken against DIFFERENT LABELS than
    /// the tokens it declared. The indicator is now derived from `token_ids` at
    /// the one place it is needed
    /// ([`crate::resident::embed_scatter_sound::public_onehot_eval`], inside the
    /// CE-gradient argument), so there is no unbound object left to pass.
    /// Gated by
    /// [`tests::a_step_trained_on_targets_that_are_not_the_declared_tokens_rejects`].
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub head_tables: &'a WideExpTables<B>,
    /// NET (2), TRAINING. Per layer, the PUBLIC FORMAT METADATA of the weights
    /// the masters commit to — the `silu_specs` pattern applied to exponents,
    /// built with [`crate::resident::model::sound::layer_leaf_fracs`] from the
    /// weights the CALLER handed the forward, never read out of a capture.
    ///
    /// **TRUST BOUNDARY**: metadata *about* the committed weights, not a
    /// consequence *of* them. See [`absorb_train_public_metadata`] for what the
    /// binding available today does and does not buy.
    pub leaves: &'a [LayerLeafFracs],
    /// The public block constant the per-layer RoPE tables — consumed by BOTH
    /// the backward (`AttnBwdPublic`) and the forward chain — must match.
    pub rope_cfg: &'a RopeConfig,
    /// Which forward↔backward joins the composition performs — a PUBLIC
    /// parameter, identical on both sides. See [`Joins`].
    pub joins: Joins,
}

/// The deviations a LYING prover is allowed to introduce, so the composition's
/// tamper gates can build one that is INTERNALLY SELF-CONSISTENT.
///
/// Every field here is applied BEFORE the value it touches is absorbed, so the
/// forged proof carries a transcript that is correct FOR ITS OWN CONTENTS. That
/// is the whole point: a gate that mutates an already-absorbed proof field only
/// re-randomises the challenges downstream, so the proof fails for an incidental
/// reason and the gate would still pass with its target check deleted. Applying
/// the deviation inside the prover removes that escape — the only thing wrong
/// with the resulting proof is the statement it makes.
///
/// Constructed only by [`prove_train_step_sound`] (all-`None`) and by this
/// module's own gates; `prove_train_step_forged` is private, so no caller outside
/// can forge.
#[derive(Clone, Copy, Default)]
struct Forge {
    /// Add δ to the emitted `E'` scalar — the step's published post-update tied
    /// master (obligation 3's output).
    eprime: Option<E>,
    /// Add δ to `wprime_ats[i]` — a published post-update WEIGHT value.
    wprime: Option<(usize, E)>,
    /// Add δ to layer `l`'s attention residual-split reveal.
    attn_split: Option<(usize, E)>,
    /// Run layer `l`'s FORWARD chain against a `Wgate` that is not the fp8 shadow
    /// of the committed master — the structural attack the pass-C/pass-D wiring
    /// has to stop. δ is added to element 0 of the forward's operand only; the
    /// backward keeps the honest one.
    fwd_gate: Option<(usize, B)>,
    /// Over-declare EVERY RMSNorm site's `r_frac` by δ and re-derive its row
    /// scale there — finding #7's executable handle. Spent in the test HARNESS
    /// (`run_cfg_lazy`) rather than inside `prove_train_step_forged`, because the
    /// precision choice is made when the forward's row scales are derived.
    r_frac: Option<u32>,
    /// Over-declare the LM head's wide-exp `frac_bits` by δ (finding #8). Applied
    /// at witness time, so every downstream object (digit tables, `exp`, `Σexp`,
    /// `grad_logits`, every gradient, every published master) is CONSISTENT with
    /// it. Spent in the test HARNESS, like [`Forge::r_frac`], because the config
    /// is chosen when the head's witness is built.
    head_frac: Option<u32>,
    /// **PUBLISH A BATCH COMMITMENT THAT IS NOT THIS STEP'S BATCH.**
    ///
    /// Applied at the absorb, so the resulting proof is internally
    /// self-consistent: prover and verifier agree on the transcript, every
    /// gradient is honestly taken against the ids the auditor is handed, and the
    /// ONLY thing wrong is that the 40 published bytes describe another batch.
    /// Without this hook the attack would merely diverge the transcript, and a
    /// gate over it would be evidence about Fiat–Shamir rather than about the
    /// batch binding.
    tokens: Option<TokenCommitment>,
}

// ---------------------------------------------------------------------------
// Shared prover/verifier helpers for the three passes.
// ---------------------------------------------------------------------------

/// The forward-activation claims ONE layer's backward raised, in the per-buffer
/// shape the forward chain consumes them in.
struct LayerBwdOpen {
    xc: Vec<EvalClaim<E>>,
    normed: Vec<EvalClaim<E>>,
    gate: Vec<EvalClaim<E>>,
    silu: Vec<EvalClaim<E>>,
    up: Vec<EvalClaim<E>>,
    /// The OPERAND-EDGE claim `grad_Wdown`'s contraction raised — see
    /// [`crate::resident::mlp::sound::MlpFwdExtras::h_op`].
    h_op: Vec<EvalClaim<E>>,
    x: Vec<EvalClaim<E>>,
    n1: Vec<EvalClaim<E>>,
    /// Per q-head; each list is the ALREADY-JOINED `{adjoint Q, P-close Q}` claim.
    q: Vec<Vec<EvalClaim<E>>>,
    /// Per kv group; likewise `{adjoint K, P-close Kᵀ…}`.
    k: Vec<Vec<EvalClaim<E>>>,
    v: Vec<Vec<EvalClaim<E>>>,
}

fn pick<'a>(on: bool, v: &'a [EvalClaim<E>]) -> &'a [EvalClaim<E>] {
    if on {
        v
    } else {
        &[]
    }
}

fn pick_lists<'a>(on: bool, v: &'a [Vec<EvalClaim<E>>]) -> &'a [Vec<EvalClaim<E>>] {
    if on {
        v
    } else {
        &[]
    }
}

/// Report every claim the composition did NOT discharge, so an accurate map of
/// what is bound can be READ OFF the returned claims instead of trusted to a doc
/// comment. With [`Joins::ALL`] and the chain on this pushes nothing.
fn collect_open(
    out: &mut Vec<(&'static str, EvalClaim<E>)>,
    joins: Joins,
    op: &LayerBwdOpen,
    chain: bool,
) {
    let mut one = |on: bool, name: &'static str, v: &[EvalClaim<E>]| {
        if !chain || !on {
            out.extend(v.iter().map(|c| (name, c.clone())));
        }
    };
    one(joins.xc, "mlp.xc", &op.xc);
    one(joins.normed, "mlp.normed", &op.normed);
    one(joins.gate, "mlp.gate", &op.gate);
    one(joins.silu, "mlp.silu", &op.silu);
    one(joins.up, "mlp.up", &op.up);
    one(joins.h_op, "mlp.h_op", &op.h_op);
    one(joins.x, "attn.x", &op.x);
    one(joins.n1, "attn.n1", &op.n1);
    for l in &op.q {
        one(joins.q, "Q", l);
    }
    for l in &op.k {
        one(joins.k, "K", l);
    }
    for l in &op.v {
        one(joins.v, "V", l);
    }
}

/// Every master of a layer in the CANONICAL order the ties, the openings and
/// [`TrainStepClaims::layer_masters`] all use.
fn layer_masters_canonical<'m, 'a>(lm: &'m LayerMasters<'a>) -> Vec<&'m Master<'a>> {
    lm.wq
        .iter()
        .chain(&lm.wo)
        .chain(&lm.wk)
        .chain(&lm.wv)
        .chain(std::iter::once(&lm.gate))
        .chain(std::iter::once(&lm.up))
        .chain(std::iter::once(&lm.down))
        .collect()
}

/// Variable count of the `i`-th master in the canonical order. Every attention
/// projection is `dm × dh` or `dh × dm` (same count); the three MLP weights are
/// `dm × dff` or `dff × dm`.
fn master_n_vars(i: usize, nq: usize, nkv: usize, nm: usize, nd: usize, nff: usize) -> usize {
    if i < 2 * nq + 2 * nkv {
        nm + nd
    } else {
        nm + nff
    }
}

/// **THE STEP'S OUTPUT, as claims.** One `(point, value, n_vars)` per master, in
/// the flat canonical order of [`master_commitments_flat`] — the tied embedding
/// first, then each layer's `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
///
/// These points and values are ALREADY in the statement and already absorbed:
/// the points are [`squeeze_wprime_points`]'s, the values are
/// [`TrainStepProof::eprime_at`] and [`TrainStepProof::wprime_ats`]. Nothing here
/// is new information — this function only reorders what the step publishes into
/// the order the chain's commitments are in, so both sides walk one list.
///
/// The two orders genuinely differ and that is the only subtlety: `wprime_ats`
/// walks a layer INTERLEAVED (`Wq₀,Wo₀,Wq₁,Wo₁,…`) because that is the order the
/// SGD splits are proven in, while the masters, their commitments and their ties
/// are GROUPED (`Wq…,Wo…,Wk…,Wv…`). Getting that mapping wrong would open the
/// right commitment at the wrong master's point, which no arity check would
/// catch — [`tests::the_output_claim_list_indexes_the_wprime_values_the_units_prove`]
/// pins it against the units' own claims.
fn output_claims(
    dims: InferenceDims,
    pts: &WPrimePoints,
    wprime_ats: &[E],
    eprime_at: E,
) -> Vec<(Vec<E>, E, usize)> {
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let (nm, nd, nff, nv) =
        (dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    // The TIED master's post-update value is `eprime_at`, at `pts.emb`. It is not
    // `wprime_ats[0]` or `[1]`: those are the SCATTER-side and HEAD-side halves
    // (`m − lr·g_scatter` and `m − lr·g_head`, the latter at the transposed
    // point), and the step's actual output is `m − lr·(g_scatter + g_head)` —
    // which is exactly the `tie_eprime` check's subject.
    let mut out = vec![(pts.emb.clone(), eprime_at, nv + nm)];
    let per = 2 * nq + 2 * nkv + 3;
    for (l, pl) in pts.layers.iter().enumerate() {
        let base = 2 + l * per;
        let mut push = |pt: &Vec<E>, k: usize, i: usize| {
            out.push((pt.clone(), wprime_ats[k], master_n_vars(i, nq, nkv, nm, nd, nff)));
        };
        for h in 0..nq {
            push(&pl.wq[h], base + 2 * h, h);
        }
        for h in 0..nq {
            push(&pl.wo[h], base + 2 * h + 1, nq + h);
        }
        for g in 0..nkv {
            push(&pl.wk[g], base + 2 * nq + 2 * g, 2 * nq + g);
        }
        for g in 0..nkv {
            push(&pl.wv[g], base + 2 * nq + 2 * g + 1, 2 * nq + nkv + g);
        }
        let m = base + 2 * nq + 2 * nkv;
        push(&pl.gate, m, 2 * nq + 2 * nkv);
        push(&pl.up, m + 1, 2 * nq + 2 * nkv + 1);
        push(&pl.down, m + 2, 2 * nq + 2 * nkv + 2);
    }
    out
}

/// The multi-claim cast returns ONE in-claim replicated to the out-claim arity —
/// every view is discharged at the SAME post-reveal `ρ` — so the master list
/// would otherwise carry that point once per view and open it once per view.
/// Collapse bit-identical duplicates; prover and verifier apply this identically
/// and it can only ever drop a duplicate. (The local copy of the units' own
/// helper, which is private to them.)
fn dedupe_claims(v: &mut Vec<EvalClaim<E>>) {
    let mut out: Vec<EvalClaim<E>> = Vec::with_capacity(v.len());
    for c in v.drain(..) {
        if !out.iter().any(|o| o.point == c.point && o.value == c.value) {
            out.push(c);
        }
    }
    *v = out;
}

fn tie_reveal_bytes(d: &crate::cast::ChainedMultiDischarge<Fp8>) -> usize {
    match d {
        crate::cast::ChainedMultiDischarge::Reveal(p) => {
            p.revealed.len() * crate::cast::reveal_record_len::<Fp8>()
        }
        crate::cast::ChainedMultiDischarge::LogupFixed { .. } => 0,
    }
}

/// The per-head public softmax parameters the FORWARD attention verifier reads
/// off the capture. It was three vectors until `BREAK3_RIDERS.md` rider 2 took
/// the per-head `Σexp` pair out of the public parameters; the survivor is owned
/// because [`crate::resident::attn::sound::public_params`] borrows it.
fn softmax_publics(cap: &LayerCapture) -> Vec<u32> {
    cap.attn_cap.heads.iter().map(|h| h.num_frac).collect()
}

/// Everything the prover needs beyond the witness: the two Ligero prover states
/// the composition itself opens (the `x_final` and `x0` activation anchors) and
/// the join policy.
pub struct TrainStepProverAnchors<'a> {
    pub x_final: &'a LigeroProverState<B>,
    /// The committed `x0` anchor the FORWARD chain lands on.
    pub x0: &'a LigeroProverState<B>,
    /// The prover states behind [`TrainStepCommitments::next`], same flat
    /// canonical order. `Some` exactly when that field is `Some`.
    ///
    /// In a real chain these are step `t+1`'s own master prover states — the
    /// caller builds the next step's masters from `W'`, hands the states here and
    /// the roots to `commitments.next`, and step `t+1` reuses both. Nothing is
    /// committed twice.
    pub next: Option<Vec<&'a LigeroProverState<B>>>,
}

/// Prove a whole-model resident SGD step, soundly.
#[allow(clippy::too_many_arguments)]
pub fn prove_train_step_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    bwd: &[LayerBwd],
    hb: &HeadBwd,
    emb_master: &Master<'_>,
    anchors: &TrainStepProverAnchors<'_>,
    layer_masters: &[LayerMasters<'_>],
    commitments: &TrainStepCommitments,
    joins: Joins,
    t: &mut Transcript,
) -> (TrainStepClaims, TrainStepProof) {
    prove_train_step_forged(
        p, pcs, setup, fwd, bwd, hb, emb_master, anchors, layer_masters, commitments, joins, t,
        Forge::default(),
    )
}

/// [`prove_train_step_sound`] with the lying-prover hooks exposed. PRIVATE.
#[allow(clippy::too_many_arguments)]
fn prove_train_step_forged(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    setup: &TrainStepSetup<'_>,
    fwd: &ForwardCapture,
    bwd: &[LayerBwd],
    hb: &HeadBwd,
    emb_master: &Master<'_>,
    anchors: &TrainStepProverAnchors<'_>,
    layer_masters: &[LayerMasters<'_>],
    commitments: &TrainStepCommitments,
    joins: Joins,
    t: &mut Transcript,
    forge: Forge,
) -> (TrainStepClaims, TrainStepProof) {
    assert!(
        !p.is_timing_only(),
        "the sound resident training step cannot run under ZKML_TIMING_ONLY: every \
         O(2ⁿ) mirror would be an empty placeholder"
    );
    let dims = setup.dims;
    let (s, dm, voc) = (dims.s(), dims.dm(), dims.vocab());
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let lr = setup.lr;

    // ---- 0. NET (2), TRAINING: bind every PUBLIC EXPONENT and the weight-format
    //         metadata the verifier will re-derive them against, BEFORE the seed
    //         and therefore before the first challenge. The verifier absorbs the
    //         identical bytes at the identical point, after VALIDATING them
    //         (`validate_train_exponents`). Prover and verifier who disagree
    //         about any exponent are running two different protocols. ----
    // PROFILE REGIONS. `crate::profile::region` is NOT a profile key: nothing
    // sums it into `keyed`, so it cannot flatter the residue the way adding a
    // PARENT key to a leaf set would. It only says WHICH part of this function
    // the already-counted residue was in — the question the 2026-08-06
    // apportionment could not answer, and the one the GPU roadmap turns on.
    let _rg = crate::profile::region("prv.0-2 metadata+W'");
    // KEYED for the same reason `resident/model/sound.rs:542` is, and it was
    // missed for the same reason it was missed there: it is O(#params) and it is
    // INSIDE the headline, while everything around it in this region is O(1) in
    // the model size. The inference prover keys its copy of this scan; the
    // TRAINING prover reaches the identical `layer_leaf_fracs` through
    // `layer_fp8_leaf_fracs` and did not, so `hst.leaf_fracs` -- 36.7% of
    // inference PROVE before it was parallelised -- appeared NOWHERE in a
    // training profile and its fused-scan win could only be inferred from the
    // residue of the enclosing region.
    let leaves: Vec<LayerLeafFracs> = crate::profile::timed("hst.leaf_fracs", || {
        setup.layers.iter().map(layer_fp8_leaf_fracs).collect()
    });
    // LYING PROVER: `forge.tokens` publishes a commitment to a batch this step
    // did not consume, and absorbs it, so the transcript is consistent with the
    // lie and the only thing wrong is the statement.
    let declared_tokens = forge.tokens.unwrap_or_else(|| setup.tokens.commitment(setup.step));
    let declared_fracs: Vec<DeclaredLayerFracs> =
        fwd.caps.iter().map(declared_layer_fracs).collect();
    absorb_train_public_metadata(
        setup.step, &declared_tokens, setup.x0_frac, setup.lr, &declared_fracs,
        &leaves, &fwd.attn_rms, &fwd.mlp_rms, &fwd.head_rms, t,
    );

    crate::profile::mem_mark("prove: 0 exponent binding");
    // ---- 1. seed (obligation 1) and squeeze the W' points (obligation 2) ----
    seed_transcript(pcs, commitments, t);
    let pts = squeeze_wprime_points(dims, t);
    let rho_t = transpose_point(&pts.emb, nm); // unembedding layout

    crate::profile::mem_mark("prove: 1 seed + W' points");
    // ---- 2. the post-update VALUES. Each is `master(pt) − lr·grad_W(pt)`, so the
    //         master claim its unit induces lands on the TRUE master and the
    //         opening accepts. Absorbed before anything downstream is drawn. ----
    // MOVED into the resident buffer at its only use (`unemb_dev`, section 5)
    // rather than lent to it: `upload_base` copies, so lending held the `dm x
    // Vocab` unembedding TWICE — 2 GiB apiece at real tied-1B, L-independent.
    let unemb_field = unembed_field(setup.emb_fp8, dims);
    let onehot_rows =
        crate::profile::timed("hst.onehot_rows", || embed::onehot_rows(setup.tokens.ids, nv));
    let onehot_dev = p.upload_base(&onehot_rows);
    let grad_x0_dev = p.upload_base(&bwd[0].grad_x_h);
    let grad_emb_dev = embed::scatter_grad_emb(p, &grad_x0_dev, setup.tokens.ids, ns, nm, nv);
    let grad_unemb_dev = p.upload_base(&hb.grad_w_unemb);

    // KEYED 2026-08-06 (`hst.master_eval`). This is a `2^(nv+nm)` = 268 M-element
    // MLE fold over the TIED EMBEDDING MASTER at real 1B dims — the single
    // largest unkeyed item in `PROVE`, and it was invisible: it is the same
    // computation `res.restrict` runs on the device, but the master is a host
    // slice rather than a `DeviceResident`, so it never reaches a dispatch site.
    // That distinction — "no kernel exists" vs "a kernel exists and this operand
    // was never handed to it" — is exactly what the apportionment's D column was
    // hiding.
    let m_at = crate::profile::timed("hst.master_eval", || {
        crate::sumcheck_ext::eval_base_at_ext(emb_master.wide(), &pts.emb)
    });
    let g_scatter = reduce::eval_claim(p, &grad_emb_dev, nv, nm, &pts.emb);
    let g_head = reduce::eval_claim(p, &grad_unemb_dev, nm, nv, &rho_t);
    let lr_e = crate::goldilocks::lift(lr);
    let v_scatter = m_at - lr_e * g_scatter;
    let v_head = m_at - lr_e * g_head;
    let mut eprime_at = v_scatter + v_head - m_at; // = m − lr·(g_s + g_h)
    if let Some(d) = forge.eprime {
        eprime_at += d; // LYING PROVER: publish a different post-update `E`.
    }

    let _rg2 = crate::profile::region("prv.2 W' values");
    let mut wprime_ats: Vec<E> = vec![v_scatter, v_head];
    for (l, lm) in layer_masters.iter().enumerate() {
        let lb = &bwd[l];
        let pl = &pts.layers[l];
        for h in 0..nq {
            wprime_ats.push(wprime_at(p, &lm.wq[h], &lb.attn_out.grad_wq[h], nm, nd, &pl.wq[h], lr));
            wprime_ats.push(wprime_at(p, &lm.wo[h], &lb.attn_out.grad_wo[h], nd, nm, &pl.wo[h], lr));
        }
        for g in 0..nkv {
            wprime_ats.push(wprime_at(p, &lm.wk[g], &lb.attn_out.grad_wk[g], nm, nd, &pl.wk[g], lr));
            wprime_ats.push(wprime_at(p, &lm.wv[g], &lb.attn_out.grad_wv[g], nm, nd, &pl.wv[g], lr));
        }
        wprime_ats.push(wprime_dev(p, &lm.gate, &lb.mlp.grad_wgate, nm, nff, &pl.gate, lr));
        wprime_ats.push(wprime_dev(p, &lm.up, &lb.mlp.grad_wup, nm, nff, &pl.up, lr));
        wprime_ats.push(wprime_dev(p, &lm.down, &lb.mlp.grad_wdown, nff, nm, &pl.down, lr));
    }
    if let Some((i, d)) = forge.wprime {
        wprime_ats[i] += d; // LYING PROVER: publish a different post-update weight.
    }
    absorb_ext(t, &wprime_ats);
    absorb_ext(t, std::slice::from_ref(&eprime_at));
    drop(_rg2);
    drop(_rg);

    crate::profile::mem_mark("prove: 2 W' values");
    // ---- 3. the embedding scatter (T13), tied-fold half A ----
    let _rg = crate::profile::region("prv.3 embed_scatter");
    let (emb_master_s, grad_x0_claim, _oh, embed_proof) = embed::prove_embed_scatter_sound(
        p,
        &onehot_dev,
        &grad_x0_dev,
        &grad_emb_dev,
        lr,
        ns,
        nm,
        nv,
        &EvalClaim { point: pts.emb.clone(), value: v_scatter },
        t,
    );

    crate::profile::mem_mark("prove: 3 embedding scatter");
    // ---- 4. PASS A: the layers' BACKWARD, claim flowing UP from grad_x0 ----
    //
    // Only the SGD splits and the two ADJOINT spines run here. The fused master
    // ties are deferred to pass D, so that ONE reveal per master can carry the
    // backward's fp8 view AND the forward chain's — see [`MasterTie`].
    drop(_rg);
    let _rg = crate::profile::region("prv.4 passA layers bwd");
    let mut claim = grad_x0_claim.clone();
    let mut layer_proofs = Vec::with_capacity(dims.n_layers);
    let mut layer_sgd_masters: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_views: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_open: Vec<LayerBwdOpen> = Vec::with_capacity(dims.n_layers);
    let mut forward_open: Vec<(&'static str, EvalClaim<E>)> = Vec::new();
    let mut reveal_bytes = 0usize;

    for l in 0..dims.n_layers {
        let lb = &bwd[l];
        let cap = &fwd.caps[l];
        let pl = &pts.layers[l];
        let adims = AttnDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };

        // (a) residual split: grad_x = grad_x2 + attn.grad_x. The reveal is
        // evaluated resident, then handed to the SHARED split (the verifier's own
        // routine — it only absorbs and subtracts), so the forged value and the
        // absorbed value are the same object by construction.
        let mut attn_split_at = reduce::eval_claim(p, &lb.attn.grad_x, ns, nm, &claim.point);
        if let Some((_, d)) = forge.attn_split.filter(|&(ll, _)| ll == l) {
            attn_split_at += d; // LYING PROVER: split the residual elsewhere.
        }
        let (gx2_a, attn_in) = reduce::verify_split_sum_claim(&claim, attn_split_at, t);

        // (b) the attention backward-SGD half (T11)
        let fwd_acts = attn_bwd::AttnBwdFwdActs {
            x: &cap.x,
            n1: &cap.attn_cap.n1_op,
            q: &lb.q_dev,
            p: &lb.p_dev,
            k: &lb.k_dev,
            v: &lb.v_dev,
        };
        let wvirt = attn_bwd::AttnWeightsVirtual {
            wq: &lb.wq_dev, wo: &lb.wo_dev, wk: &lb.wk_dev, wv: &lb.wv_dev,
        };
        let pubp = attn_bwd::AttnBwdPublic {
            dims: adims,
            rms: &fwd.attn_rms[l],
            rope_c: &cap.attn_cap.rope_c,
            rope_s: &cap.attn_cap.rope_s,
            half: (nd as u32) / 2,
            s_wq: 0, s_wo: 0, s_wk: 0, s_wv: 0,
            // Code-space path: no operand division either — see the matching
            // `s_a_n1: 0` on this module's `AttnBwdSaved`.
            s_a_n1: 0,
        };
        let base = 2 + l * (2 * nq + 2 * nkv + 3);
        let wprime = attn_bwd::AttnWPrimeClaims {
            wq: (0..nq)
                .map(|h| EvalClaim { point: pl.wq[h].clone(), value: wprime_ats[base + 2 * h] })
                .collect(),
            wo: (0..nq)
                .map(|h| EvalClaim { point: pl.wo[h].clone(), value: wprime_ats[base + 2 * h + 1] })
                .collect(),
            wk: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wk[g].clone(),
                    value: wprime_ats[base + 2 * nq + 2 * g],
                })
                .collect(),
            wv: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wv[g].clone(),
                    value: wprime_ats[base + 2 * nq + 2 * g + 1],
                })
                .collect(),
        };
        // The SGD splits, then the adjoint spine that discharges their gradient
        // claims. (This is `prove_attn_bwd_sgd_sound` with its steps 3-4 — the
        // fused ties and the openings — lifted out to pass D; the order of steps
        // 1-2 is verbatim.)
        let _rg4 = crate::profile::region("prv.4b attn SGD splits");
        let (mut sgd_wo, mut sgd_wq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let (mut m_wo_sgd, mut m_wq_sgd) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let (mut gw_o, mut gw_q) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        for h in 0..nq {
            let (m_o, g_o, pr_o) =
                reduce::sgd_reduce(p, &lb.attn.heads[h].grad_wo, lr, nd, nm, &wprime.wo[h], t);
            let (m_q, g_q, pr_q) =
                reduce::sgd_reduce(p, &lb.attn.heads[h].grad_wq, lr, nm, nd, &wprime.wq[h], t);
            m_wo_sgd.push(m_o);
            gw_o.push(g_o);
            sgd_wo.push(pr_o);
            m_wq_sgd.push(m_q);
            gw_q.push(g_q);
            sgd_wq.push(pr_q);
        }
        let (mut sgd_wk, mut sgd_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        let (mut m_wk_sgd, mut m_wv_sgd) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        let (mut gw_k, mut gw_v) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        for g in 0..nkv {
            let (m_k, g_k, pr_k) =
                reduce::sgd_reduce(p, &lb.attn.groups[g].grad_wk, lr, nm, nd, &wprime.wk[g], t);
            let (m_v, g_v, pr_v) =
                reduce::sgd_reduce(p, &lb.attn.groups[g].grad_wv, lr, nm, nd, &wprime.wv[g], t);
            m_wk_sgd.push(m_k);
            gw_k.push(g_k);
            sgd_wk.push(pr_k);
            m_wv_sgd.push(m_v);
            gw_v.push(g_v);
            sgd_wv.push(pr_v);
        }
        drop(_rg4);
        let a_grad_w = attn_bwd::AttnGradWClaims { wq: gw_q, wo: gw_o, wk: gw_k, wv: gw_v };
        let _rg4 = crate::profile::region("prv.4c attn adjoint");
        let (a_claims, a_proof) = attn_bwd::prove_attn_bwd_adjoint_sound(
            p, &fwd_acts, &lb.attn, &wvirt, &lb.grad_x2, &pubp, &attn_in, &a_grad_w, t,
        );
        reveal_bytes += a_proof.reveal_bytes;
        drop(_rg4);

        // (c) close every `P` anchor FORWARD (obligation 8), then join Q / Kᵀ.
        let _rg4 = crate::profile::region("prv.4d P-close + QK joins");
        let group = nq / nkv;
        let mut p_close = Vec::with_capacity(nq);
        let mut q_close: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
        let mut kt_close: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
        for h in 0..nq {
            let g = h / group;
            let (q_c, kt_c, pr) = prove_p_forward_close(p, cap, h, g, dims, &a_claims.p[h], t);
            p_close.push(pr);
            q_close.push(q_c);
            kt_close[g].push(EvalClaim {
                point: transpose_point(&kt_c.point, ns),
                value: kt_c.value,
            });
        }
        let mut q_join = Vec::with_capacity(nq);
        let mut q_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nq);
        for h in 0..nq {
            let (c, pr) = reduce::batch_claims(
                p, &lb.q_dev[h], ns + nd, &[a_claims.q[h].clone(), q_close[h].clone()], t,
            );
            q_join.push(pr);
            q_open.push(vec![c]);
        }
        let mut k_join = Vec::with_capacity(nkv);
        let mut k_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nkv);
        for g in 0..nkv {
            let mut cs = vec![a_claims.k[g].clone()];
            cs.extend(kt_close[g].iter().cloned());
            let (c, pr) = reduce::batch_claims(p, &lb.k_dev[g], ns + nd, &cs, t);
            k_join.push(pr);
            k_open.push(vec![c]);
        }

        drop(_rg4);
        // (d) join the two grad_x2 claims
        let _rg4 = crate::profile::region("prv.4e MLP half");
        let (gx2, x2_batch) = reduce::batch_claims(
            p, &lb.grad_x2, ns + nm, &[gx2_a, a_claims.grad_attn.clone()], t,
        );

        // (e) residual split: grad_x2 = grad_x3 + mlp.grad_xc
        let mlp_split_at = reduce::eval_claim(p, &lb.mlp.grad_xc, ns, nm, &gx2.point);
        let (gx3_a, mlp_in) = reduce::split_sum_claim(p, &lb.mlp.grad_xc, ns, nm, &gx2, t);
        debug_assert_eq!(mlp_in.value, mlp_split_at);

        // (f) the MLP backward-SGD half (T8)
        let mdims = mlp::MlpHalfDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff };
        let wv_mlp = mlp::MlpHalfWeightsVirtual {
            gate: &lb.gate_dev, up: &lb.up_dev, down: &lb.down_dev,
        };
        let mbase = base + 2 * nq + 2 * nkv;
        let mwprime = mlp::MlpWPrimeClaims {
            gate: EvalClaim { point: pl.gate.clone(), value: wprime_ats[mbase] },
            up: EvalClaim { point: pl.up.clone(), value: wprime_ats[mbase + 1] },
            down: EvalClaim { point: pl.down.clone(), value: wprime_ats[mbase + 2] },
        };
        // …and again the SGD splits + the adjoint spine only (`prove_mlp_bwd_sgd_sound`
        // steps 1-2 verbatim; its ties/openings are pass D's).
        let (master_down_sgd, gwd, sgd_down) =
            reduce::sgd_reduce(p, &lb.mlp.grad_wdown, lr, nff, nm, &mwprime.down, t);
        let (master_gate_sgd, gwg, sgd_gate) =
            reduce::sgd_reduce(p, &lb.mlp.grad_wgate, lr, nm, nff, &mwprime.gate, t);
        let (master_up_sgd, gwu, sgd_up) =
            reduce::sgd_reduce(p, &lb.mlp.grad_wup, lr, nm, nff, &mwprime.up, t);
        let m_grad_w = mlp::MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
        // A LYING PROVER may run the backward against a FABRICATED forward
        // activation: `fab_mlp` is that fabricated witness, and pass C's forward
        // chain still walks the SHIPPED capture, so the two meet at the joins.
        let mlp_fwd_for_bwd = lb.fab_mlp.as_ref().unwrap_or(&cap.mlp);
        let (m_claims, m_proof) = mlp::prove_mlp_bwd_adjoint_sound(
            p, mlp_fwd_for_bwd, &lb.mlp, &wv_mlp, &lb.grad_x3, &fwd.mlp_rms[l], mdims, &mlp_in,
            &m_grad_w, t,
        );
        reveal_bytes += m_proof.reveal_bytes;

        // (g) join the two grad_x3 claims → the next layer's grad_x claim
        let (gx3, x3_batch) = reduce::batch_claims(
            p, &lb.grad_x3, ns + nm, &[gx3_a, m_claims.grad_out.clone()], t,
        );
        claim = gx3;
        drop(_rg4);

        // The SGD split's master claim, and the backward's fp8 view, per master,
        // in the CANONICAL order `[Wq…, Wo…, Wk…, Wv…, Wgate, Wup, Wdown]`.
        let mut sgd_masters: Vec<EvalClaim<E>> = Vec::new();
        sgd_masters.extend(m_wq_sgd);
        sgd_masters.extend(m_wo_sgd);
        sgd_masters.extend(m_wk_sgd);
        sgd_masters.extend(m_wv_sgd);
        sgd_masters.push(master_gate_sgd);
        sgd_masters.push(master_up_sgd);
        sgd_masters.push(master_down_sgd);
        layer_sgd_masters.push(sgd_masters);

        let mut views: Vec<EvalClaim<E>> = Vec::new();
        views.extend(a_claims.wq.iter().cloned());
        views.extend(a_claims.wo.iter().cloned());
        views.extend(a_claims.wk.iter().cloned());
        views.extend(a_claims.wv.iter().cloned());
        views.push(m_claims.wgate.clone());
        views.push(m_claims.wup.clone());
        views.push(m_claims.wdown.clone());
        layer_bwd_views.push(views);

        layer_bwd_open.push(LayerBwdOpen {
            xc: vec![m_claims.xc.clone()],
            normed: vec![m_claims.normed.clone()],
            gate: vec![m_claims.gate.clone()],
            silu: vec![m_claims.silu.clone()],
            up: vec![m_claims.up.clone()],
            h_op: vec![m_claims.h_op.clone()],
            x: vec![a_claims.x.clone()],
            n1: vec![a_claims.n1.clone()],
            q: q_open,
            k: k_open,
            v: a_claims.v.iter().map(|c| vec![c.clone()]).collect(),
        });

        layer_proofs.push(LayerTrainProof {
            attn_split_at, sgd_wo, sgd_wq, sgd_wk, sgd_wv, attn: a_proof, p_close, q_join, k_join,
            x2_batch, mlp_split_at, sgd_down, sgd_gate, sgd_up, mlp: m_proof, x3_batch,
        });
    }

    crate::profile::mem_mark("prove: 4 PASS A layer backward");
    // ---- 5. the head (T12), tied-fold half B ----
    drop(_rg);
    let _rg = crate::profile::region("prv.5 head");
    let _rg5 = crate::profile::region("prv.5a head operand prep");
    let x_final_dev = p.upload_base(&fwd.x_final);
    let nf_dev = p.upload_base(&fwd.nf);
    let gnf_dev = p.upload_base(&hb.grad_nf);
    let glp_dev = p.upload_base(&hb.grad_logits_prod);
    let unemb_dev = p.upload_base_owned(unemb_field);
    // Likewise the transposed master: it is 2 GiB, it is needed BOTH as a
    // resident operand here and as the tie's host operand in section 6c, and
    // `upload_base(&..)` was making a second one. The resident buffer's mirror
    // IS the transpose, so section 6c borrows it back through `host_view()`.
    //
    // KEYED 2026-08-06 (`hst.unemb_transpose`). Two `Voc x dm` = 268 M-element
    // STRIDED host transposes of the tied embedding master, one per element
    // format. `res.transpose` is a real dispatch site with a device kernel behind
    // it (230 host visits in the same step); these two operands are host `Vec`s
    // built here and never reach it. The key measures the transpose ONLY — the
    // `upload_base_owned` around it is already keyed `res.upload`.
    let unemb_master_dev = p.upload_base_owned(crate::profile::timed("hst.unemb_transpose", || {
        transpose_rowmajor(emb_master.wide(), voc, dm)
    }));
    let unemb_master: &[B] = unemb_master_dev.host_view();
    let unemb_fp8: Vec<Fp8> = crate::profile::timed("hst.unemb_transpose", || {
        transpose_rowmajor(emb_master.fp8, voc, dm)
    });
    let logits_dev = p.upload_base(&fwd.logits);
    let hpub = head::HeadBwdPublic {
        dims: head::HeadBwdDims { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv },
        rms: fwd.head_rms,
        lr,
        s_w: 0,
        master_frac: setup.master_frac,
        token_ids: setup.tokens.ids,
        sum_exp_int: &hb.sum_exp_int,
        sum_exp_field: &hb.sum_exp_field,
        softmax_frac: setup.softmax_frac,
        tables: &hb.tables,
        // Deferred: the gather's E_fp8 view does not exist until pass C ends.
        fuse_tie: false,
    };
    let hwit = head::HeadBwdWitness {
        x_final: &x_final_dev,
        nf: &nf_dev,
        grad_nf: &gnf_dev,
        grad_logits_prod: &glp_dev,
        wunemb_fp8: &unemb_dev,
        wunemb_fp8_vals: &unemb_fp8,
        master_unemb: &unemb_master_dev,
        grad_w_unemb: &grad_unemb_dev,
        logits_real: &logits_dev,
    };
    drop(_rg5);
    let _rg5 = crate::profile::region("prv.5b head proof");
    let hout = head::prove_head_bwd_sgd_sound(
        p, &hwit, &hpub, &claim, &EvalClaim { point: rho_t.clone(), value: v_head }, t,
    );
    reveal_bytes += hout.proof.reveal_bytes;
    drop(_rg5);
    drop(_rg);

    crate::profile::mem_mark("prove: 5 head (T12)");
    // ---- 6. PASS C: the commit-nothing FORWARD chain (obligation 5) ----
    //
    // Driven by T12's `x_final` claim — which is the LAST layer's `x3` — and
    // descending to the committed `x0` anchor. At every buffer the backward
    // raised a claim on, the backward's claim is FUSED into this chain
    // (`LayerFwdExtras`), so a backward run against a fabricated activation no
    // longer verifies. The weight side is VIRTUAL: each fp8 view leaves as an
    // `fwd_view` and joins pass D's single fused tie.
    let mut fwd_proofs: Option<Vec<crate::resident::layer_sound::LayerProof>> = None;
    let mut layer_fwd_views: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); dims.n_layers];
    let mut x0_claim_out: Option<EvalClaim<E>> = None;
    let mut x0_open: Option<LigeroProofExt> = None;
    let _rg = crate::profile::region("prv.6 passC fwd chain");
    if joins.chain {
        let ldims = crate::resident::layer_sound::LayerDims {
            n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff,
        };
        let ahdims = crate::resident::attn::sound::AttnHalfDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };
        let mut fclaim = hout.x_final_claim.clone();
        let mut proofs = Vec::with_capacity(dims.n_layers);
        for l in (0..dims.n_layers).rev() {
            let lb = &bwd[l];
            let cap = &fwd.caps[l];
            let lp = &layer_proofs[l];
            let op = &layer_bwd_open[l];
            // LYING PROVER: a forward chain over an untied `Wgate`.
            let gate_forged = forge.fwd_gate.filter(|&(ll, _)| ll == l).map(|(_, d)| {
                let mut h = p.materialize(&lb.gate_dev);
                h[0] += d;
                p.upload_base(&h)
            });
            let gate_fwd = gate_forged.as_ref().unwrap_or(&lb.gate_dev);
            let mlp_w = mlp::MlpHalfWeightsVirtual {
                gate: gate_fwd, up: &lb.up_dev, down: &lb.down_dev,
            };
            let attn_w = attn_bwd::AttnWeightsVirtual {
                wq: &lb.wq_dev, wo: &lb.wo_dev, wk: &lb.wk_dev, wv: &lb.wv_dev,
            };
            // The row scales the forward is held to are the CERTIFIED ones — the
            // scalars the backward's own d-RMSNorm reveal pins to the very buffer
            // this chain normalizes — not a trusted public vector. That is the
            // pattern T12 already uses for the head (`certified_rf`), and it is
            // what makes obligation 7's certificate bind BOTH directions.
            let attn_rf = head::certified_rf(&lp.attn.drms, &fwd.attn_rms[l])
                .expect("prover's own attn RmsNormParams must be admissible");
            let mlp_rf = head::certified_rf(&lp.mlp.drms, &fwd.mlp_rms[l])
                .expect("prover's own mlp RmsNormParams must be admissible");
            let num_fracs = softmax_publics(cap);
            let pubattn = crate::resident::attn::sound::public_params(
                &cap.attn_cap, ahdims, &attn_rf, cap.x_frac, &num_fracs,
            );
            let extras = crate::resident::layer_sound::LayerFwdExtras {
                mlp: mlp::MlpFwdExtras {
                    // TRAINING never takes the committed row-scale arm: it does
                    // not carry inference row scales at all — it CERTIFIES its
                    // own off the backward's d-RMSNorm reveal.
                    rowscale: None,
                    xc: pick(joins.xc, &op.xc),
                    normed: pick(joins.normed, &op.normed),
                    gate: pick(joins.gate, &op.gate),
                    silu: pick(joins.silu, &op.silu),
                    up: pick(joins.up, &op.up),
                    h_op: pick(joins.h_op, &op.h_op),
                    // `TrainStepStatement` carries no `HidingPolicy` (issue #99 D2).
                    hide_activations: false,
                },
                attn: crate::resident::attn::sound::AttnFwdExtras {
                    x: pick(joins.x, &op.x),
                    n1: pick(joins.n1, &op.n1),
                    q: pick_lists(joins.q, &op.q),
                    k: pick_lists(joins.k, &op.k),
                    v: pick_lists(joins.v, &op.v),
                },
            };
            let (fc, fp) = crate::resident::layer_sound::prove_layer_sound_general(
                p, pcs, cap, &mlp::MlpWeightSide::Virtual(&mlp_w),
                &crate::resident::attn::sound::AttnWeightSide::Virtual(&attn_w), &pubattn,
                &mlp_rf, ldims, &fclaim, &extras, t,
            );
            reveal_bytes += fp.reveal_bytes();
            fclaim = fc.x.clone();
            let mut v: Vec<EvalClaim<E>> = Vec::new();
            v.extend(fc.attn.wq.iter().cloned());
            v.extend(fc.attn.wo.iter().cloned());
            v.extend(fc.attn.wk.iter().cloned());
            v.extend(fc.attn.wv.iter().cloned());
            v.push(fc.mlp.wgate.clone());
            v.push(fc.mlp.wup.clone());
            v.push(fc.mlp.wdown.clone());
            layer_fwd_views[l] = v;
            proofs.push(fp);
        }
        // The chain has landed on `x0`: open the committed anchor.
        let (v0, o0) = pcs.open_ext(anchors.x0, &fclaim.point, t);
        debug_assert_eq!(v0, fclaim.value, "x0 anchor opening must reproduce the chained claim");
        x0_claim_out = Some(fclaim);
        x0_open = Some(o0);
        fwd_proofs = Some(proofs);
    }
    // Whatever a switched-off join left unbound is REPORTED, not dropped.
    for op in &layer_bwd_open {
        collect_open(&mut forward_open, joins, op, joins.chain);
    }
    drop(_rg);

    // ---- 6b. THE EMBEDDING GATHER: `x0 = onehotᵀ·E_fp8` ----
    //
    // Pass C landed on a COMMITTED `x0`, which pins the forward to a fixed input
    // but says nothing about that input being the embedding master's rows at the
    // public token ids. This closes it, and it is the last unbound edge of the
    // step.
    //
    // `x0 = onehot · E_fp8` with `E_fp8 = W_unemb_fp8ᵀ`, so this is exactly
    // `matmul_reduce_bt`'s `A·Bᵀ` shape against the shadow the head already uses
    // — no resident transpose of the largest tensor, and the `E_fp8` view comes
    // back at `[V ‖ dm]`, the SAME layout as the head's two views, so it joins
    // their tie with no conversion. The one-hot operand claim is checked against
    // the public ids.
    let _rg = crate::profile::region("prv.6b embed gather");
    let mut head_views = hout.fp8_views.clone();
    let mut gather = None;
    if joins.embed_gather {
        let x0c = x0_claim_out
            .clone()
            .expect("Joins::embed_gather requires the forward chain (it reduces its x0 claim)");
        let (onehot_claim, e_view, gp) = crate::profile::timed("train.embed_gather", || {
            reduce::matmul_reduce_bt(p, &onehot_dev, &unemb_dev, ns, nv, nm, &x0c, t)
        });
        debug_assert_eq!(
            onehot_claim.value,
            embed::public_onehot_eval(setup.tokens.ids, ns, nv, &onehot_claim.point),
            "the gather's one-hot operand must be the PUBLIC one-hot of the token ids"
        );
        head_views.push(e_view);
        gather = Some(gp);
    }

    // ---- 6c. the tied master's fused tie, deferred out of T12 ----
    // ONE reveal carries every view of the shadow: {head backward, head forward}
    // and, when the gather ran, the embedding. Paying a second tie would
    // re-reveal 20.81 GiB at 1B dims and produce a second, different `ρ`.
    drop(_rg);
    let _rg = crate::profile::region("prv.6c head master tie");
    let (head_tie_claims, head_tie) = crate::profile::timed("train.head_master_tie", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(
            unemb_master, &unemb_fp8, nm + nv, setup.master_frac, &head_views, t,
        )
    });
    // The TIED master's fused tie. Counted into the master-tie term, not the
    // general reveal pool: it is one of the `master_tensors` the projection
    // counts (`E`, the largest tensor in the model).
    let mut tie_bytes = (dm * voc) * crate::cast::reveal_record_len::<Fp8>();

    crate::profile::mem_mark("prove: 6 PASS C forward chain");
    // ---- 7. PASS D: ONE fused master tie per weight, carrying EVERY fp8 view ----
    drop(_rg);
    let _rg = crate::profile::region("prv.7 passD ties+opens");
    let mut layer_master_claims: Vec<Vec<Vec<EvalClaim<E>>>> = Vec::with_capacity(dims.n_layers);
    let mut ties: Vec<Vec<MasterTie>> = Vec::with_capacity(dims.n_layers);
    for l in 0..dims.n_layers {
        let ms = layer_masters_canonical(&layer_masters[l]);
        let mut lists: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(ms.len());
        let mut lt: Vec<MasterTie> = Vec::with_capacity(ms.len());
        for (i, m) in ms.iter().enumerate() {
            let n_vars = master_n_vars(i, nq, nkv, nm, nd, nff);
            let mut views = vec![layer_bwd_views[l][i].clone()];
            if joins.chain {
                // Indexed, not `get()`: a MISSING forward view would silently
                // leave the forward chain multiplying by an untied matrix, and
                // every other check in the step would still pass.
                assert_eq!(
                    layer_fwd_views[l].len(),
                    ms.len(),
                    "layer {l}: the forward chain must produce one fp8 view per master"
                );
                views.push(layer_fwd_views[l][i].clone());
            }
            let (mut list, cast) = crate::cast::prove_chained_multi_ext_maybe_logup::<Fp8>(
                m.wide(), &m.fp8, n_vars, setup.master_frac, &views, t,
            );
            dedupe_claims(&mut list);
            list.push(layer_sgd_masters[l][i].clone());
            tie_bytes += tie_reveal_bytes(&cast);
            let opens: Vec<LigeroProofExt> = list
                .iter()
                .map(|c| {
                    let (v, o) = pcs.open_ext(&m.prover, &c.point, t);
                    debug_assert_eq!(v, c.value, "master opening must reproduce the claim");
                    o
                })
                .collect();
            lists.push(list);
            lt.push(MasterTie { cast, opens });
        }
        layer_master_claims.push(lists);
        ties.push(lt);
    }
    reveal_bytes += tie_bytes;
    drop(_rg);
    let _rg = crate::profile::region("prv.8 emb opens");

    crate::profile::mem_mark("prove: 7 PASS D layer master ties");
    // ---- 8. the tied master's claim list: the scatter's + every head-side claim
    //         (transposed into the embedding layout) ----
    // The head side is now the DEFERRED tie's claims plus T12's SGD split; under
    // `embed_gather` the tie's list also discharges the `E_fp8` gather view, so
    // the committed master is opened at the point that binds `x0` too.
    let mut emb_claims = vec![emb_master_s.clone()];
    for c in head_tie_claims.iter().chain(&hout.master_claims) {
        let e = EvalClaim { point: transpose_point(&c.point, nv), value: c.value };
        if !emb_claims.iter().any(|o| o.point == e.point && o.value == e.value) {
            emb_claims.push(e);
        }
    }
    let emb_opens: Vec<LigeroProofExt> = emb_claims
        .iter()
        .map(|c| {
            let (v, o) = pcs.open_ext(&emb_master.prover, &c.point, t);
            debug_assert_eq!(v, c.value, "tied master opening must reproduce the claim");
            o
        })
        .collect();
    let (xv, x_final_open) = pcs.open_ext(anchors.x_final, &hout.x_final_claim.point, t);
    debug_assert_eq!(xv, hout.x_final_claim.value, "x_final anchor opening");
    crate::profile::mem_mark("prove: 8 tied master opens");

    // ---- 9. THE CHAIN (obligation 7): open the OUTPUT masters at the published
    //         `W'` points. Deliberately NO `debug_assert` that the opening
    //         reproduces the claim — a caller who hands over a `next` that is not
    //         `W'` is the executed attack
    //         (`a_next_commitment_that_is_not_the_post_update_weights_rejects`),
    //         and the verifier is what must refuse it. ----
    let next_opens: Vec<LigeroProofExt> = match &anchors.next {
        None => Vec::new(),
        Some(states) => crate::profile::timed("prv.chain_opens", || {
            let outs = output_claims(dims, &pts, &wprime_ats, eprime_at);
            assert_eq!(
                states.len(),
                outs.len(),
                "one post-update prover state per master, in output_claims order"
            );
            states
                .iter()
                .zip(&outs)
                .map(|(st, (pt, _, _))| pcs.open_ext(st, pt, t).1)
                .collect()
        }),
    };

    let _ = (s, dm);
    drop(_rg);
    (
        TrainStepClaims {
            emb_master: emb_claims,
            x_final: hout.x_final_claim.clone(),
            layer_masters: layer_master_claims,
            forward_open,
            x0: x0_claim_out,
            grad_x0: grad_x0_claim,
        },
        TrainStepProof {
            wprime_ats,
            eprime_at,
            embed: embed_proof,
            layers: layer_proofs,
            head: hout.proof,
            forward: fwd_proofs,
            x0_open,
            gather,
            head_tie,
            ties,
            emb_opens,
            x_final_open,
            next_opens,
            reveal_bytes,
            master_tie_bytes: tie_bytes,
        },
    )
}

fn absorb_ext(t: &mut Transcript, v: &[E]) {
    let flat: Vec<B> = v.iter().flat_map(crate::goldilocks::ext_coords).collect();
    t.absorb_field_elements(&flat);
}

fn wprime_at(
    p: &mut GpuPipeline,
    m: &Master<'_>,
    grad: &[B],
    nr: usize,
    nc: usize,
    point: &[E],
    lr: B,
) -> E {
    let g = p.upload_base(grad);
    let gv = reduce::eval_claim(p, &g, nr, nc, point);
    let mv = crate::profile::timed("hst.master_eval", || {
        crate::sumcheck_ext::eval_base_at_ext(m.wide(), point)
    });
    mv - crate::goldilocks::lift(lr) * gv
}

fn wprime_dev(
    p: &mut GpuPipeline,
    m: &Master<'_>,
    grad: &DeviceResident<B>,
    nr: usize,
    nc: usize,
    point: &[E],
    lr: B,
) -> E {
    let gv = reduce::eval_claim(p, grad, nr, nc, point);
    let mv = crate::profile::timed("hst.master_eval", || {
        crate::sumcheck_ext::eval_base_at_ext(m.wide(), point)
    });
    mv - crate::goldilocks::lift(lr) * gv
}

/// PARALLEL over the output's columns-of-the-source. A permutation: no
/// arithmetic at all, so bit-identity is structural. At real 1B dims this is
/// called twice on `Voc x dm = 2^28` elements (`hst.unemb_transpose`) and was
/// the largest single serial site in `PROVE`.
///
/// `to_vec()` is the cheap way to get an initialised buffer of the right length
/// without a `Default` bound on `T`; it costs one sequential memcpy against the
/// strided gather that dominates, and every element is overwritten below.
fn transpose_rowmajor<T: Copy + Send + Sync>(v: &[T], rows: usize, cols: usize) -> Vec<T> {
    use rayon::prelude::*;
    assert_eq!(v.len(), rows * cols, "transpose shape");
    let mut out = v.to_vec();
    out.par_chunks_mut(rows).enumerate().for_each(|(c, dst)| {
        for (r, o) in dst.iter_mut().enumerate() {
            *o = v[r * cols + c];
        }
    });
    out
}

// ---------------------------------------------------------------------------
// The verifier.
// ---------------------------------------------------------------------------

/// The PROTOCOL POLICY the verifier enforces on its PUBLIC PARAMETERS, before it
/// replays a single sub-proof.
///
/// These are not checks on the proof — they are checks on the STATEMENT the
/// caller is about to be told is true. Both existed only as prose before this
/// struct did, and prose is not a verifier:
///
/// * **[`Joins`] must be [`Joins::ALL`]** — the module header says "a caller MUST
///   pass `Joins::ALL`" and nothing enforced it. A verifier handed
///   [`Joins::NO_CHAIN`] silently ran the pre-obligation-5 protocol and returned
///   `Some(..)`; the only thing that noticed was a *test* inspecting
///   [`TrainStepClaims::forward_open`] for emptiness, which a production verifier
///   would have to know to do.
/// * **`lr` must be a non-zero exact dyadic at the public
///   [`TrainStepPublic::lr_frac`]** — `lr` is a bare unchecked field element, and
///   [`crate::resident::reduce::sgd_reduce`]'s own doc records that `lr == 0` is
///   "separately degenerate (it forces `W == W'`, i.e. a no-op step) and nothing
///   rejects it". A zero-`lr` step is a fully valid proof that the model did not
///   change; accepting it as "a proven training step" is the whole failure mode.
///   The dyadic requirement is the same class: over Goldilocks EVERY element is
///   `m·2^-k` for some `k`, so "`lr` is a learning rate" is only a statement once
///   a PUBLIC `k` is declared and the magnitude is held to the mantissa budget.
///   Without it `lr` can be an arbitrary residue (e.g. `3⁻¹`), which makes the
///   `grad_w_at := (W(ρ) − W'(ρ))·lr⁻¹` rearrangement that doc records into an
///   unconstrained one.
///
/// Both are switchable, and the switch is PUBLIC and NAMED
/// ([`verify_train_step_sound_with_policy`]) rather than implicit, for the same
/// reason [`Checks`] is switchable: a rejection is only evidence if the same
/// proof goes GREEN with the rejecting check turned off.
#[derive(Clone, Copy, Debug)]
pub struct VerifyPolicy {
    /// Refuse anything but [`Joins::ALL`].
    pub require_all_joins: bool,
    /// Refuse `lr == 0`, a NEGATIVE `lr` (a proven gradient-ascent step — see
    /// [`lr_is_wellformed`]), and any `lr` that is not an exact dyadic at
    /// [`TrainStepPublic::lr_frac`].
    pub require_wellformed_lr: bool,
    /// Refuse a step that does not commit its OUTPUT weights
    /// ([`TrainStepCommitments::next`]).
    ///
    /// **This is `false` in [`VerifyPolicy::PROTOCOL`] and that is a scope
    /// boundary, not an oversight.** A step proof is a statement about one step;
    /// what turns a set of them into a RUN is the chain, and the chain needs two
    /// things this module does not provide: a published anchor `C₀` and a
    /// published head `C_N`. Until a run-level artefact exists to carry those,
    /// requiring the link here would refuse every honest single-step caller in
    /// the tree while buying nothing a caller cannot get from
    /// [`VerifyPolicy::CHAINED`] today. See `TRAINING_CROSS_STEP.md` §6.
    pub require_chain: bool,
}

impl VerifyPolicy {
    /// THE PROTOCOL. What [`verify_train_step_sound`] enforces.
    pub const PROTOCOL: VerifyPolicy =
        VerifyPolicy { require_all_joins: true, require_wellformed_lr: true, require_chain: false };
    /// [`Self::PROTOCOL`] plus the cross-step link: the step must commit its
    /// output weights, so that [`chains`] has something to compare. **This is
    /// what a run-level verifier must use**; every link of the chain it checks
    /// with `chains`, and both ends against the published anchors.
    pub const CHAINED: VerifyPolicy =
        VerifyPolicy { require_all_joins: true, require_wellformed_lr: true, require_chain: true };
    /// A NAMED WEAKER MODE — every statement-level policy check off.
    ///
    /// This is NOT the protocol and a caller reaching for it is opting out of it
    /// explicitly. It exists so the mutation gates can run the arm that shows a
    /// rejection came from the policy and not from an incidental transcript
    /// divergence, and so the pre-obligation-5 [`Joins::NO_CHAIN`] differentials
    /// stay runnable.
    pub const WEAKER_UNCHECKED: VerifyPolicy =
        VerifyPolicy { require_all_joins: false, require_wellformed_lr: false, require_chain: false };
}

/// Is `lr` a **positive** non-zero exact dyadic at the declared public frac?
///
/// # Why the sign is part of wellformedness, and not a separate nicety
///
/// The first version of this check tested "non-zero exact dyadic" and nothing
/// else. Over Goldilocks `-7` is an exact dyadic like any other, so a red-team
/// pass produced a **gradient-ASCENT step that verifies under
/// [`VerifyPolicy::PROTOCOL`]** — every claim honest, every binding intact, the
/// weights moving UP the loss surface.
///
/// That is strictly worse than the `lr == 0` no-op this check was written to
/// close, and it is the same failure mode one step further: the proof is a
/// truthful statement about arithmetic that is a FALSE statement about
/// training. What makes "a proven training step" mean anything is that the
/// update descends, so the sign belongs here with the zero.
///
/// # What is deliberately NOT bounded
///
/// The magnitude is held only to the mantissa budget, so an absurd `lr` (the
/// red-team's `2^61`) still passes. That is intentional and asymmetric with the
/// sign: an absurd-but-positive `lr` yields a proof that honestly attests a
/// terrible descent step, whereas a negative one attests a step of a kind that
/// did not happen. Tightening the magnitude also has a cost the sign does not —
/// the training gates legitimately run at `lr = 7`, so any ceiling here is a
/// policy choice about what a training step IS, and belongs in a reviewed
/// change rather than smuggled in with a soundness fix.
fn lr_is_wellformed(lr: B, lr_frac: u32) -> bool {
    if lr == B::from(0u64) {
        return false;
    }
    match crate::wide::decompose_exact_dyadic::<B>(lr, lr_frac, crate::scale::MANTISSA_BITS) {
        Some((is_negative, _)) => !is_negative,
        None => false,
    }
}

/// Verify a whole-model resident SGD step, standalone: it re-derives every
/// challenge from its own transcript and takes nothing from the prover but
/// [`TrainStepProof`] and the PUBLIC parameters.
///
/// Enforces [`VerifyPolicy::PROTOCOL`] on the public parameters first — see that
/// type for what used to be prose here and is now a check.
pub fn verify_train_step_sound(
    pcs: &LigeroPcs,
    c: &TrainStepCommitments,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    t: &mut Transcript,
    proof: &TrainStepProof,
) -> Option<TrainStepClaims> {
    verify_train_step_sound_with_policy(pcs, c, pubp, tokens, t, proof, VerifyPolicy::PROTOCOL)
}

/// [`verify_train_step_sound`] with the statement-level policy made explicit.
///
/// Passing anything but [`VerifyPolicy::PROTOCOL`] runs a WEAKER protocol. It is
/// a separate, named entry point precisely so that is a deliberate act at a call
/// site a reviewer can grep for.
pub fn verify_train_step_sound_with_policy(
    pcs: &LigeroPcs,
    c: &TrainStepCommitments,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    t: &mut Transcript,
    proof: &TrainStepProof,
    policy: VerifyPolicy,
) -> Option<TrainStepClaims> {
    if policy.require_all_joins && !pubp.joins.is_all() {
        if std::env::var("T14_TRACE").is_ok() {
            eprintln!("[T14_TRACE] policy: joins are not Joins::ALL ({:?})", pubp.joins);
        }
        return None;
    }
    if policy.require_wellformed_lr && !lr_is_wellformed(pubp.lr, pubp.lr_frac) {
        if std::env::var("T14_TRACE").is_ok() {
            eprintln!(
                "[T14_TRACE] policy: lr is zero or not an exact dyadic at lr_frac={}",
                pubp.lr_frac
            );
        }
        return None;
    }
    if policy.require_chain && c.next.is_none() {
        if std::env::var("T14_TRACE").is_ok() {
            eprintln!("[T14_TRACE] policy: the step commits no OUTPUT weights (no chain link)");
        }
        return None;
    }
    verify_inner(pcs, c, pubp, tokens, t, proof, Checks::ALL)
}

/// The COMPOSITION-level checks — the ones this module adds on top of the units
/// it calls — switchable so the tamper gates can MUTATION-TEST them: a gate is
/// only evidence if the proof it rejects goes GREEN when its target is off.
///
/// Each field governs exactly the checks named, and NOTHING a unit does for
/// itself. In particular `tables` does NOT govern the SiLU-DERIVATIVE table's
/// spec check: A5 made [`crate::resident::mlp::sound::verify_mlp_bwd_adjoint_sound`]
/// bind that table itself, unconditionally, so the composition's copy is moved
/// out of the switch below (kept as defence in depth, but never the only
/// enforcer). The gate that targets `tables` therefore forges the FORWARD SiLU
/// table; the all-zero-derivative forgery is caught by the unit and rejects with
/// `tables` off, which its gate asserts.
#[derive(Clone, Copy)]
struct Checks {
    /// Obligation 6: the forward SiLU table matches its public spec, and the two
    /// MLP alphabets are tied.
    tables: bool,
    /// Obligation 3, clause A: the head's and the scatter's tied-master claims
    /// are the SAME claim on ONE tensor.
    tie_fold: bool,
    /// Obligation 3, clause B: the published `E'` is `m − lr·(g_scatter + g_head)`.
    tie_eprime: bool,
    /// NET (2), TRAINING: [`validate_train_exponents`] — every derived exponent
    /// recomputed from verifier-held leaves, plus the four public attention
    /// constants the BACKWARD consumes straight out of the capture.
    ///
    /// Switchable for the same reason the others are: an exponent tamper ALSO
    /// diverges the transcript (the ledger is absorbed either way), so a gate
    /// that only asserted `verify == false` would pass with this check deleted.
    /// The gates therefore run both arms and report which one rejected.
    exponents: bool,
    /// NET (2), TRAINING: the `head.wide_exp` row (VERIFIER-BOUNDARY finding #8)
    /// — the LM head's `WideExpConfig` against its own exponent chain.
    ///
    /// Switchable ON ITS OWN, and not folded into [`Self::exponents`], because
    /// the whole point of the gate is to show that the PRE-ROW protocol accepted
    /// an over-declared config while every other exponent row was running. With
    /// only the coarse switch, the mutation arm would also turn off the fifteen
    /// rows that already worked and would prove nothing about this one.
    head_wide_exp: bool,
    /// Obligation 7: the committed OUTPUT masters open to the published `W'`.
    ///
    /// Switchable for the mutation arm, and safe to switch because the chain's
    /// openings are the LAST thing the verifier absorbs — skipping them diverges
    /// the transcript from the prover's, but nothing downstream reads it.
    chain: bool,
    /// **THE BATCH OPENING**: the ids the verifier is handed out of band are the
    /// ones [`TrainStepPublic::tokens`] commits to, at [`TrainStepPublic::step`].
    ///
    /// Switchable, and the switch is what makes its gate evidence rather than
    /// decoration. The subtlety this check exists for is NOT that a wrong batch
    /// would otherwise be accepted by the argument — it would not: the one-hot
    /// MLE is recomputed from the ids and the CE gradient is held to it, so
    /// handing the verifier ids the prover did not use already rejects. What it
    /// buys is that the PUBLISHED 40 bytes describe THAT batch. Without it,
    /// `tokens` is an inert decoration a prover fills with the commitment to a
    /// batch it did not train on — and the run-level dataset binding, which
    /// checks the shard against those ids, would then certify a batch the step
    /// never consumed. See
    /// `tests::a_batch_commitment_that_is_not_the_batch_the_step_consumed_rejects`.
    tokens: bool,
}

impl Checks {
    const ALL: Checks = Checks {
        tables: true,
        tie_fold: true,
        tie_eprime: true,
        exponents: true,
        head_wide_exp: true,
        chain: true,
        tokens: true,
    };
    /// Every switchable COMPOSITION check off — the arm a mutation gate uses to
    /// show that a rejection it claims is NOT coming from one of these.
    #[cfg(test)]
    const NONE: Checks = Checks {
        tables: false,
        tie_fold: false,
        tie_eprime: false,
        exponents: false,
        head_wide_exp: false,
        chain: false,
        tokens: false,
    };
}

fn verify_inner(
    pcs: &LigeroPcs,
    c: &TrainStepCommitments,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    t: &mut Transcript,
    proof: &TrainStepProof,
    checks: Checks,
) -> Option<TrainStepClaims> {
    macro_rules! tp {
        ($e:expr, $($m:tt)*) => {
            match $e {
                Some(v) => v,
                None => {
                    if std::env::var("T14_TRACE").is_ok() {
                        eprintln!("[T14_TRACE] verify_inner None at {}", format_args!($($m)*));
                    }
                    return None;
                }
            }
        };
    }
    // THE BATCH OPENING, first: everything below reads `tokens.ids`, and the
    // statement says only that they hash to `pubp.tokens` at `pubp.step`.
    if checks.tokens && !tokens.opens(pubp.step, &pubp.tokens) {
        tp!(None::<()>, "the batch opening does not open the statement's token commitment");
    }
    let dims = pubp.dims;
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    // …and the batch's SHAPE, which the opening does NOT frame. `opens` frames
    // the length of the OPENING against the length inside the digest; neither
    // says the batch is `2^n_s_vars` ids drawn from `[0, 2^n_vocab_vars)`, and
    // every consumer of the ids — `public_onehot_eval`, `onehot_rows`,
    // `onehot_cols` — states that as an `assert!`. Without this row a prover
    // publishing a self-consistent commitment over a malformed batch ABORTED the
    // auditor's process instead of being refused (round 12, RT12-A/B; an abort
    // and a refusal are the same log line and completely different facts).
    //
    // NOT switchable: it is not a soundness row whose necessity a mutation arm
    // demonstrates, it is the row that keeps a refusal a refusal.
    if tokens.ids.len() != 1usize << ns || tokens.ids.iter().any(|&t| t >= 1usize << nv) {
        tp!(None::<()>, "the batch opening is not 2^{ns} ids inside a vocabulary of 2^{nv}");
    }
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    if nkv == 0 || nq == 0 || nq % nkv != 0 {
        return None;
    }
    if c.layers.len() != dims.n_layers
        || proof.layers.len() != dims.n_layers
        || pubp.layers.len() != dims.n_layers
        || pubp.deriv_tables.len() != dims.n_layers
        || pubp.attn_rms.len() != dims.n_layers
        || pubp.mlp_rms.len() != dims.n_layers
        || pubp.leaves.len() != dims.n_layers
        || proof.wprime_ats.len() != 2 + dims.n_layers * (2 * nq + 2 * nkv + 3)
    {
        return None;
    }

    // The declarations and the public constants, taken off the STATEMENT's layer
    // views rather than off a capture. `validate_train_exponents` used to do this
    // lift internally; the statement now arrives already lifted, so the wrapper is
    // skipped and `_parts` is called directly. Same values, same order, same
    // ledger bytes.
    let declared: Vec<DeclaredLayerFracs> =
        pubp.layers.iter().map(|v| v.declared.clone()).collect();
    let constants: Vec<AttnConstantsRef<'_>> = pubp
        .layers
        .iter()
        .map(|v| AttnConstantsRef {
            c_scale: v.constants.c_scale,
            rope_c: v.constants.rope_c,
            rope_s: v.constants.rope_s,
            tables: v.constants.tables,
        })
        .collect();

    // NET (2), TRAINING — runs FIRST, before the ledger is absorbed and before a
    // single sub-proof replays, so a declaration the dataflow does not produce
    // (or a forged mask / RoPE table / wide-exp table / `c_scale`) is refused
    // STRUCTURALLY rather than by a downstream arithmetic accident. See
    // `validate_train_exponents` for which leaves the trust reduces to and which
    // two sites are a bound-plus-tightening rather than an equality.
    if checks.exponents {
        let adims = crate::resident::attn::sound::AttnHalfDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };
        // FINDING #8's inputs, all off objects the verifier already holds: the
        // DECLARED head config, the CERTIFIED head row scale, and the tied
        // master's own fp8 reveal.
        let head_rf = tp!(head::certified_rf(&proof.head.drms, &pubp.head_rms), "head RmsNormParams admissibility");
        // KEYED (`vfy.head_tie_unpack`). At real 1B dims `head_tie.revealed` is
        // `Vocab*dm = 2^28` records, so this innocuous `.collect()` is a 2 GiB
        // allocation and a 268 M-element copy INSIDE the verifier. It was 100%
        // unkeyed, in a `verify` bucket that profiled at 2.6% keyed.
        let unemb_fp8: Vec<Fp8> = crate::profile::timed("vfy.head_tie_unpack", || {
            // Pure projection, no reduction — parallel is bit-identical.
            use rayon::prelude::*;
            proof.head_tie.revealed.par_iter().map(|&(_, _, t)| t).collect()
        });
        let head_wide = crate::resident::model::sound::HeadWideExp {
            cfg: pubp.head_tables.cfg,
            rf: &head_rf,
            unemb_fp8: &unemb_fp8,
        };
        // KEYED (`vfy.exponents`) — NET (2), the whole exponent validator. It
        // is a LEAF: nothing inside it opens another keyed scope (checked
        // against `resident::model::sound`, whose only keys are its own harness's
        // `setup.commit`/`fwd.total`/`prove.total`/`verify.total` parents).
        // Its head arm scans the 2^28 tied-master reveal.
        if let Err(e) = crate::profile::timed("vfy.exponents", || validate_train_exponents_parts(
            pubp.x0_frac,
            &declared,
            &constants,
            pubp.attn_rms,
            pubp.mlp_rms,
            &pubp.head_rms,
            (checks.exponents && checks.head_wide_exp).then_some(head_wide),
            &proof.layers,
            proof.forward.as_deref(),
            pubp.leaves,
            pubp.rope_cfg,
            adims,
        )) {
            if crate::runtime::flag("ZKML_EXP_TRACE") {
                eprintln!("[T14 EXPFAULT] {e:?}");
            }
            tp!(None::<()>, "validate_train_exponents: {e:?}");
        }
    }
    // The verifier absorbs the ledger IT will use, at the same transcript point
    // as the prover (before the commitment seed).
    absorb_train_public_metadata(
        pubp.step, &pubp.tokens, pubp.x0_frac, pubp.lr, &declared, pubp.leaves, pubp.attn_rms,
        pubp.mlp_rms, &pubp.head_rms, t,
    );

    // OBLIGATION 6: hold every prover-supplied lookup table to its PUBLIC spec,
    // and tie the two MLP alphabets, BEFORE replaying a single sub-proof.
    for l in 0..dims.n_layers {
        let fwd_tbl = pubp.layers[l].table;
        let d_tbl = &pubp.deriv_tables[l];
        // NOT switchable: the MLP adjoint verifier binds the derivative table to
        // this same spec on every call (A5), so switching this copy off would not
        // be a mutation of anything. Kept as defence in depth.
        if !crate::stark::attn::ext::check_table_spec(d_tbl, pubp.silu_prime_spec) {
            tp!(None::<()>, "layer {l} derivative table vs spec");
        }
        if checks.tables
            && (!crate::stark::attn::ext::check_table_spec(fwd_tbl, pubp.silu_spec)
                || !crate::stark::attn::ext::tables_share_alphabet(fwd_tbl, d_tbl))
        {
            tp!(None::<()>, "layer {l} forward table vs spec / alphabet tie");
        }
    }

    seed_transcript(pcs, c, t);
    let pts = squeeze_wprime_points(dims, t);
    let rho_t = transpose_point(&pts.emb, nm);
    absorb_ext(t, &proof.wprime_ats);
    absorb_ext(t, std::slice::from_ref(&proof.eprime_at));

    // ---- the embedding scatter (T13) ----
    let (emb_master_s, grad_x0_claim) = tp!(embed::verify_embed_scatter_sound(
        tokens.ids,
        pubp.lr,
        ns,
        nm,
        nv,
        &EvalClaim { point: pts.emb.clone(), value: proof.wprime_ats[0] },
        t,
        &proof.embed,
    ), "embed_scatter");

    let mut claim = grad_x0_claim.clone();
    let mut forward_open: Vec<(&'static str, EvalClaim<E>)> = Vec::new();
    let mut layer_sgd_masters: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_views: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(dims.n_layers);
    let mut layer_bwd_open: Vec<LayerBwdOpen> = Vec::with_capacity(dims.n_layers);

    for l in 0..dims.n_layers {
        let lp = &proof.layers[l];
        let cap = &pubp.layers[l];
        let pl = &pts.layers[l];
        let adims = AttnDims {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
        };
        if lp.p_close.len() != nq || lp.q_join.len() != nq || lp.k_join.len() != nkv {
            tp!(None::<()>, "layer {l} arity");
        }
        // (The per-head softmax-denominator arity guard that used to stand here
        // went with the lists themselves — `BREAK3_RIDERS.md` rider 2. There is
        // no statement-supplied `denoms[h]` to index short: the verifier derives
        // one denominator per head from that head's own wide-exp deltas.)

        let (gx2_a, attn_in) = reduce::verify_split_sum_claim(&claim, lp.attn_split_at, t);

        let pubattn = attn_bwd::AttnBwdPublic {
            dims: adims,
            rms: &pubp.attn_rms[l],
            rope_c: cap.constants.rope_c,
            rope_s: cap.constants.rope_s,
            half: (nd as u32) / 2,
            s_wq: 0, s_wo: 0, s_wk: 0, s_wv: 0,
            // Code-space path: no operand division either — see the matching
            // `s_a_n1: 0` on this module's `AttnBwdSaved`.
            s_a_n1: 0,
        };
        let base = 2 + l * (2 * nq + 2 * nkv + 3);
        let wprime = attn_bwd::AttnWPrimeClaims {
            wq: (0..nq)
                .map(|h| EvalClaim { point: pl.wq[h].clone(), value: proof.wprime_ats[base + 2 * h] })
                .collect(),
            wo: (0..nq)
                .map(|h| EvalClaim {
                    point: pl.wo[h].clone(),
                    value: proof.wprime_ats[base + 2 * h + 1],
                })
                .collect(),
            wk: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wk[g].clone(),
                    value: proof.wprime_ats[base + 2 * nq + 2 * g],
                })
                .collect(),
            wv: (0..nkv)
                .map(|g| EvalClaim {
                    point: pl.wv[g].clone(),
                    value: proof.wprime_ats[base + 2 * nq + 2 * g + 1],
                })
                .collect(),
        };
        if lp.sgd_wo.len() != nq
            || lp.sgd_wq.len() != nq
            || lp.sgd_wk.len() != nkv
            || lp.sgd_wv.len() != nkv
        {
            tp!(None::<()>, "layer {l} sgd arity");
        }
        // The SGD splits, then the adjoint spine — the prover's pass A, mirrored.
        let (mut m_wo_sgd, mut m_wq_sgd) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let (mut gw_o, mut gw_q) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        for h in 0..nq {
            let (m_o, g_o) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wo[h], t, &lp.sgd_wo[h]);
            let (m_q, g_q) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wq[h], t, &lp.sgd_wq[h]);
            m_wo_sgd.push(m_o);
            gw_o.push(g_o);
            m_wq_sgd.push(m_q);
            gw_q.push(g_q);
        }
        let (mut m_wk_sgd, mut m_wv_sgd) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        let (mut gw_k, mut gw_v) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        for g in 0..nkv {
            let (m_k, g_k) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wk[g], t, &lp.sgd_wk[g]);
            let (m_v, g_v) = reduce::verify_sgd_reduce(pubp.lr, &wprime.wv[g], t, &lp.sgd_wv[g]);
            m_wk_sgd.push(m_k);
            gw_k.push(g_k);
            m_wv_sgd.push(m_v);
            gw_v.push(g_v);
        }
        let a_grad_w = attn_bwd::AttnGradWClaims { wq: gw_q, wo: gw_o, wk: gw_k, wv: gw_v };
        let a_claims = tp!(attn_bwd::verify_attn_bwd_adjoint_sound(
            &pubattn, &attn_in, &a_grad_w, t, &lp.attn,
        ), "layer {l} attn_bwd_adjoint");

        // The `P` forward close (obligation 8) + the Q / Kᵀ joins.
        let group = nq / nkv;
        let mut q_close: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
        let mut kt_close: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
        for h in 0..nq {
            let g = h / group;
            let (q_c, kt_c) = tp!(verify_attn_softmax_forward_close_ext(
                ns,
                nd,
                cap.constants.tables,
                (nd as u32) / 2,
                ATTN_P_FRAC,
                &a_claims.p[h],
                t,
                &lp.p_close[h],
            ), "layer {l} head {h} p_close");
            q_close.push(q_c);
            kt_close[g].push(EvalClaim {
                point: transpose_point(&kt_c.point, ns),
                value: kt_c.value,
            });
        }
        let mut q_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nq);
        for h in 0..nq {
            let c = tp!(reduce::verify_batch_claims(
                ns + nd,
                &[a_claims.q[h].clone(), q_close[h].clone()],
                t,
                &lp.q_join[h],
            ), "layer {l} head {h} q_join");
            q_open.push(vec![c]);
        }
        let mut k_open: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(nkv);
        for g in 0..nkv {
            let mut cs = vec![a_claims.k[g].clone()];
            cs.extend(kt_close[g].iter().cloned());
            let c = tp!(reduce::verify_batch_claims(ns + nd, &cs, t, &lp.k_join[g]),
                "layer {l} group {g} k_join (fan-in {})", cs.len());
            k_open.push(vec![c]);
        }

        let gx2 = tp!(reduce::verify_batch_claims(
            ns + nm,
            &[gx2_a, a_claims.grad_attn.clone()],
            t,
            &lp.x2_batch,
        ), "layer {l} x2_batch");
        let (gx3_a, mlp_in) = reduce::verify_split_sum_claim(&gx2, lp.mlp_split_at, t);

        let mdims = mlp::MlpHalfDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff };
        let mbase = base + 2 * nq + 2 * nkv;
        let mwprime = mlp::MlpWPrimeClaims {
            gate: EvalClaim { point: pl.gate.clone(), value: proof.wprime_ats[mbase] },
            up: EvalClaim { point: pl.up.clone(), value: proof.wprime_ats[mbase + 1] },
            down: EvalClaim { point: pl.down.clone(), value: proof.wprime_ats[mbase + 2] },
        };
        let (master_down_sgd, gwd) =
            reduce::verify_sgd_reduce(pubp.lr, &mwprime.down, t, &lp.sgd_down);
        let (master_gate_sgd, gwg) =
            reduce::verify_sgd_reduce(pubp.lr, &mwprime.gate, t, &lp.sgd_gate);
        let (master_up_sgd, gwu) = reduce::verify_sgd_reduce(pubp.lr, &mwprime.up, t, &lp.sgd_up);
        let m_grad_w = mlp::MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
        let m_claims = tp!(mlp::verify_mlp_bwd_adjoint_sound(
            &pubp.mlp_rms[l],
            mdims,
            &pubp.deriv_tables[l],
            &mlp_in,
            &m_grad_w,
            t,
            &lp.mlp,
            // A5: the adjoint verifier binds the derivative table to its public
            // spec itself. NOT gated by `check_tables` below — that switch
            // governs the forward table and the alphabet tie only, so the
            // mutation test must target those.
            pubp.silu_prime_spec,
        ), "layer {l} mlp_bwd_adjoint");
        claim = tp!(reduce::verify_batch_claims(
            ns + nm,
            &[gx3_a, m_claims.grad_out.clone()],
            t,
            &lp.x3_batch,
        ), "layer {l} x3_batch");

        let mut sgd_masters: Vec<EvalClaim<E>> = Vec::new();
        sgd_masters.extend(m_wq_sgd);
        sgd_masters.extend(m_wo_sgd);
        sgd_masters.extend(m_wk_sgd);
        sgd_masters.extend(m_wv_sgd);
        sgd_masters.push(master_gate_sgd);
        sgd_masters.push(master_up_sgd);
        sgd_masters.push(master_down_sgd);
        layer_sgd_masters.push(sgd_masters);

        let mut views: Vec<EvalClaim<E>> = Vec::new();
        views.extend(a_claims.wq.iter().cloned());
        views.extend(a_claims.wo.iter().cloned());
        views.extend(a_claims.wk.iter().cloned());
        views.extend(a_claims.wv.iter().cloned());
        views.push(m_claims.wgate.clone());
        views.push(m_claims.wup.clone());
        views.push(m_claims.wdown.clone());
        layer_bwd_views.push(views);

        layer_bwd_open.push(LayerBwdOpen {
            xc: vec![m_claims.xc.clone()],
            normed: vec![m_claims.normed.clone()],
            gate: vec![m_claims.gate.clone()],
            silu: vec![m_claims.silu.clone()],
            up: vec![m_claims.up.clone()],
            h_op: vec![m_claims.h_op.clone()],
            x: vec![a_claims.x.clone()],
            n1: vec![a_claims.n1.clone()],
            q: q_open,
            k: k_open,
            v: a_claims.v.iter().map(|c| vec![c.clone()]).collect(),
        });
    }

    // ---- the head (T12) ----
    let hpub = head::HeadBwdPublic {
        dims: head::HeadBwdDims { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv },
        rms: pubp.head_rms,
        lr: pubp.lr,
        s_w: 0,
        master_frac: pubp.master_frac,
        token_ids: tokens.ids,
        sum_exp_int: pubp.sum_exp_int,
        sum_exp_field: pubp.sum_exp_field,
        softmax_frac: pubp.softmax_frac,
        tables: pubp.head_tables,
        fuse_tie: false,
    };
    let hv = tp!(head::verify_head_bwd_sgd_sound(
        &hpub,
        &claim,
        &EvalClaim { point: rho_t.clone(), value: proof.wprime_ats[1] },
        t,
        &proof.head,
    ), "head_bwd_sgd");

    // ---- PASS C: replay the commit-nothing FORWARD chain (obligation 5) ----
    let mut layer_fwd_views: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); dims.n_layers];
    let mut x0_claim_out: Option<EvalClaim<E>> = None;
    match (pubp.joins.chain, &proof.forward, &proof.x0_open, &c.x0) {
        (false, None, None, _) => {}
        (true, Some(fps), Some(x0_open), Some(x0_c)) => {
            if fps.len() != dims.n_layers {
                tp!(None::<()>, "forward chain arity");
            }
            let ldims = crate::resident::layer_sound::LayerDims {
                n_s_vars: ns, n_model_vars: nm, n_ff_vars: nff,
            };
            let ahdims = crate::resident::attn::sound::AttnHalfDims {
                n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv,
            };
            let mut fclaim = hv.x_final_claim.clone();
            for (idx, l) in (0..dims.n_layers).rev().enumerate() {
                let cap = &pubp.layers[l];
                let lp = &proof.layers[l];
                let op = &layer_bwd_open[l];
                // The CERTIFIED row scales — the backward's own d-RMSNorm reveal
                // pins them to the buffers this chain normalizes, so the forward
                // is not held to a trusted public vector.
                if lp.attn.drms.r_magnitude.len() != (1usize << ns)
                    || lp.mlp.drms.r_magnitude.len() != (1usize << ns)
                {
                    tp!(None::<()>, "layer {l} rsqrt certificate arity");
                }
                let attn_rf =
                    tp!(head::certified_rf(&lp.attn.drms, &pubp.attn_rms[l]), "layer {l} attn RmsNormParams admissibility");
                let mlp_rf =
                    tp!(head::certified_rf(&lp.mlp.drms, &pubp.mlp_rms[l]), "layer {l} mlp RmsNormParams admissibility");
                let d = &cap.declared;
                let pubattn = crate::resident::attn::sound::public_params_from_parts(
                    AttnConstantsRef {
                        c_scale: cap.constants.c_scale,
                        rope_c: cap.constants.rope_c,
                        rope_s: cap.constants.rope_s,
                        tables: cap.constants.tables,
                    },
                    ahdims,
                    &attn_rf,
                    d.x,
                    d.n1,
                    d.v_pre,
                    d.attn,
                    d.avn,
                    d.rope_out,
                    &d.num,
                );
                let extras = crate::resident::layer_sound::LayerFwdExtras {
                    mlp: mlp::MlpFwdExtras {
                    // TRAINING never takes the committed row-scale arm: it does
                    // not carry inference row scales at all — it CERTIFIES its
                    // own off the backward's d-RMSNorm reveal.
                    rowscale: None,
                        xc: pick(pubp.joins.xc, &op.xc),
                        normed: pick(pubp.joins.normed, &op.normed),
                        gate: pick(pubp.joins.gate, &op.gate),
                        silu: pick(pubp.joins.silu, &op.silu),
                        up: pick(pubp.joins.up, &op.up),
                        h_op: pick(pubp.joins.h_op, &op.h_op),
                        hide_activations: false,
                    },
                    attn: crate::resident::attn::sound::AttnFwdExtras {
                        x: pick(pubp.joins.x, &op.x),
                        n1: pick(pubp.joins.n1, &op.n1),
                        q: pick_lists(pubp.joins.q, &op.q),
                        k: pick_lists(pubp.joins.k, &op.k),
                        v: pick_lists(pubp.joins.v, &op.v),
                    },
                };
                let fc = tp!(crate::resident::layer_sound::verify_layer_sound_general(
                    pcs,
                    &mlp::MlpWeightCommitments::Virtual,
                    &crate::resident::attn::sound::AttnWeightCommitments::Virtual,
                    &pubattn,
                    &mlp_rf,
                    cap.table,
                    d.xc,
                    d.x3,
                    ldims,
                    &fclaim,
                    &extras,
                    t,
                    &fps[idx],
                    pubp.silu_spec,
                ), "forward layer {l}");
                fclaim = fc.x.clone();
                let mut v: Vec<EvalClaim<E>> = Vec::new();
                v.extend(fc.attn.wq.iter().cloned());
                v.extend(fc.attn.wo.iter().cloned());
                v.extend(fc.attn.wk.iter().cloned());
                v.extend(fc.attn.wv.iter().cloned());
                v.push(fc.mlp.wgate.clone());
                v.push(fc.mlp.wup.clone());
                v.push(fc.mlp.wdown.clone());
                layer_fwd_views[l] = v;
            }
            if !pcs.verify_ext(x0_c, &fclaim.point, fclaim.value, x0_open, ns + nm, t) {
                tp!(None::<()>, "x0 anchor open");
            }
            x0_claim_out = Some(fclaim);
        }
        _ => tp!(None::<()>, "forward chain presence does not match the join policy"),
    }
    for op in &layer_bwd_open {
        collect_open(&mut forward_open, pubp.joins, op, pubp.joins.chain);
    }

    // ---- THE EMBEDDING GATHER: `x0 = onehotᵀ·E_fp8` (prover step 6b) ----
    let mut head_views = hv.fp8_views.clone();
    match (pubp.joins.embed_gather, &proof.gather, &x0_claim_out) {
        (false, None, _) => {}
        (true, Some(gp), Some(x0c)) => {
            let (onehot_claim, e_view) = tp!(
                reduce::verify_matmul_reduce_bt(ns, nv, nm, x0c, t, gp),
                "embed gather"
            );
            // The one-hot operand is PUBLIC: recomputed from the token ids, never
            // taken from the proof. Without this the reduction would hold `x0`
            // to `M·E_fp8` for whatever matrix `M` the prover's sum-check
            // implied, which is no constraint at all.
            if onehot_claim.value
                != embed::public_onehot_eval(tokens.ids, ns, nv, &onehot_claim.point)
            {
                tp!(None::<()>, "gather: one-hot is not the public token ids'");
            }
            head_views.push(e_view);
        }
        _ => tp!(None::<()>, "embed gather presence does not match the join policy"),
    }

    // ---- the tied master's fused tie, deferred out of T12 (prover step 6c) ----
    // KEYED (`vfy.master_tie`). THE verifier's dominant term at real dims and
    // the one the `verify` bucket profiled at 6.4% keyed without: the TIED
    // master's fused tie carries `Voc*dm = 2^28` revealed records, and the
    // verifier re-absorbs and re-evaluates every one of them. Same key as the
    // per-layer ties below, so the two accumulate into one honest line.
    let head_tie_claims = tp!(
        crate::profile::timed("vfy.master_tie", || crate::cast::verify_chained_multi_ext::<Fp8>(
            &head_views, nm + nv, pubp.master_frac, t, &proof.head_tie,
        ))
.ok(),
        "head master tie"
    );

    // ---- PASS D: ONE fused master tie per weight, carrying EVERY fp8 view ----
    let mut layer_master_claims: Vec<Vec<Vec<EvalClaim<E>>>> = Vec::with_capacity(dims.n_layers);
    if proof.ties.len() != dims.n_layers {
        tp!(None::<()>, "tie arity");
    }
    for l in 0..dims.n_layers {
        let lc = &c.layers[l];
        let cs = layer_master_commitments(lc);
        if cs.len() != 2 * nq + 2 * nkv + 3 || proof.ties[l].len() != cs.len() {
            tp!(None::<()>, "layer {l} master arity");
        }
        let mut lists: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(cs.len());
        for (i, mc) in cs.iter().enumerate() {
            let n_vars = master_n_vars(i, nq, nkv, nm, nd, nff);
            let mut views = vec![layer_bwd_views[l][i].clone()];
            if pubp.joins.chain {
                if layer_fwd_views[l].len() != cs.len() {
                    tp!(None::<()>, "layer {l} forward view arity");
                }
                views.push(layer_fwd_views[l][i].clone());
            }
            let mut list = tp!(
                crate::profile::timed("vfy.master_tie", || {
                    crate::cast::verify_chained_multi_ext_maybe_logup::<Fp8>(
                        &views, n_vars, pubp.master_frac, t, &proof.ties[l][i].cast,
                    )
                })
                .ok(),
                "layer {l} master {i} tie"
            );
            dedupe_claims(&mut list);
            list.push(layer_sgd_masters[l][i].clone());
            if list.len() != proof.ties[l][i].opens.len() {
                tp!(None::<()>, "layer {l} master {i} open arity");
            }
            for (cl, o) in list.iter().zip(&proof.ties[l][i].opens) {
                if !pcs.verify_ext(mc, &cl.point, cl.value, o, n_vars, t) {
                    tp!(None::<()>, "layer {l} master {i} open");
                }
            }
            lists.push(list);
        }
        layer_master_claims.push(lists);
    }

    // ---- the TIED FOLD (obligation 3) ----
    let m_head = tp!(hv.master_claims.last(), "head master_claims empty"); // the SGD split's claim, at ρᵀ
    // ONE tensor: the two units' master claims must be the same value.
    if checks.tie_fold && (m_head.point != rho_t || m_head.value != emb_master_s.value) {
        tp!(None::<()>, "tie: head master vs embed master");
    }
    // …and the emitted post-update scalar must be `m − lr·(g_s + g_h)`.
    if checks.tie_eprime
        && proof.eprime_at != proof.wprime_ats[0] + proof.wprime_ats[1] - emb_master_s.value
    {
        tp!(None::<()>, "tie: eprime_at");
    }

    let mut emb_claims = vec![emb_master_s];
    for cl in head_tie_claims.iter().chain(&hv.master_claims) {
        let e = EvalClaim { point: transpose_point(&cl.point, nv), value: cl.value };
        if !emb_claims.iter().any(|o| o.point == e.point && o.value == e.value) {
            emb_claims.push(e);
        }
    }
    if emb_claims.len() != proof.emb_opens.len() {
        tp!(None::<()>, "emb_opens arity");
    }
    for (i, (cl, o)) in emb_claims.iter().zip(&proof.emb_opens).enumerate() {
        if !pcs.verify_ext(&c.emb, &cl.point, cl.value, o, nv + nm, t) {
            tp!(None::<()>, "emb open {i}");
        }
    }
    if !pcs.verify_ext(
        &c.x_final,
        &hv.x_final_claim.point,
        hv.x_final_claim.value,
        &proof.x_final_open,
        ns + nm,
        t,
    ) {
        tp!(None::<()>, "x_final open");
    }

    // ---- THE CHAIN (obligation 7): the committed OUTPUT masters really are the
    //      published `W'`. Without this, `next` is a prover-chosen root that
    //      `chains` would happily match against another prover-chosen root. ----
    match (&c.next, proof.next_opens.is_empty()) {
        (None, true) => {}
        (None, false) => tp!(None::<()>, "next_opens without a next commitment"),
        (Some(_), _) if !checks.chain => {}
        (Some(next), _) => {
            let outs = output_claims(dims, &pts, &proof.wprime_ats, proof.eprime_at);
            if next.len() != outs.len() || proof.next_opens.len() != outs.len() {
                tp!(None::<()>, "chain arity");
            }
            for (i, ((cm, (pt, val, n_vars)), o)) in
                next.iter().zip(&outs).zip(&proof.next_opens).enumerate()
            {
                if !pcs.verify_ext(cm, pt, *val, o, *n_vars, t) {
                    tp!(None::<()>, "chain: output master {i} does not open to W'");
                }
            }
        }
    }

    Some(TrainStepClaims {
        emb_master: emb_claims,
        x_final: hv.x_final_claim,
        layer_masters: layer_master_claims,
        forward_open,
        x0: x0_claim_out,
        grad_x0: grad_x0_claim,
    })
}

/// The verifier's twin of [`layer_masters_canonical`].
fn layer_master_commitments(lc: &LayerMasterCommitments) -> Vec<&LigeroCommitment> {
    lc.wq
        .iter()
        .chain(&lc.wo)
        .chain(&lc.wk)
        .chain(&lc.wv)
        .chain(std::iter::once(&lc.gate))
        .chain(std::iter::once(&lc.up))
        .chain(std::iter::once(&lc.down))
        .collect()
}

/// The whole-step TEST FIXTURE, and the gates over it.
///
/// `pub(crate)` (step 3b) so another test module can BUILD a proven whole-model
/// SGD step instead of re-deriving one. Step 3a's inventory named the train
/// whole-step pair — this module's [`verify_train_step_sound`] and the host's
/// `stark::model::backward_ext::verify_model_faithful_gqa_full_sgd_ext` (DELETED
/// 2026-08-04) — as the
/// only verifier pair with BOTH sides production-reachable and NEITHER pinned,
/// and named "the fixtures are 300-line inline test modules" as the reason. This
/// removes that reason on the resident side: [`tests::fixture`],
/// [`tests::run_cfg_lazy`] and [`tests::public`] are the reusable builders.
#[cfg(test)]
pub(crate) mod tests;
