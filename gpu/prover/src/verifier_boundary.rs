//! **The prover-side half of the auditor boundary.**
//!
//! `zkml-verifier` owns the STATEMENT type; this module owns the two conversions
//! that make it usable:
//!
//! * [`statement_of`] — the PROVER lifts its live objects (a `LigeroPcs`, a slice
//!   of `LayerCommitted` each owning a `LigeroProverState`, a slice of
//!   `LayerCapture` each owning `DeviceResident` GPU handles) into plain data.
//! * [`verify_sound_inference`] — the VERIFIER starts from that plain data and
//!   reaches exactly the same reduction body
//!   (`resident::model::sound::verify_model_sound_views`) that the in-process entry
//!   point reaches. One body, two entries — so the boundary cannot drift from the
//!   path the suite already gates.
//!
//! # What this buys, precisely
//!
//! The property is a COMPILE ERROR, not a convention. `zkml-verifier` has an
//! empty `[dependencies]` table -- gated by
//! `zkml_reduction::tcb_scan::tests::every_auditor_side_manifest_is_an_allowlist_in_every_section`,
//! which is INSIDE the boundary it certifies and reads EVERY dependency section
//! form rather than the three literal headers the gate that used to live here
//! could see (a `[target."cfg(unix)".dependencies] sha2` linked into the crate
//! with that gate green) -- so
//! `SoundInferenceStatement` cannot be given a field of type
//! `LigeroProverState`, `DeviceResident`, `LayerCapture`, `MlpHalfWitness` or
//! `&dyn Fn(B) -> B`: those names do not resolve in that crate. Adding one is not
//! a review failure, it is a build failure.
//!
//! # What this does NOT buy
//!
//! The `proof: &ModelSoundProof` argument is still a `zkml-proto` type, so an
//! auditor calling THIS function links the prover crate.
//!
//! It no longer has to receive a live object, though. Since 2026-08-04 both
//! halves serialize — [`crate::proof_wire`] for the proof,
//! `zkml_verifier::sound_inference::SoundInferenceStatement::{to_bytes,from_bytes}`
//! for the statement, both over `zkml_verifier::wire` — and
//! `src/bin/zkml_verify_file` reads a file and calls this function in a process
//! that constructs no prover object at all
//! (`tests/out_of_process_verify.rs`). What remains is a CODE-ORGANISATION
//! residual, not a trust one: the reduction still lives in `zkml-proto`, so the
//! auditor's binary contains prover code it never runs.
//! `VERIFIER_BOUNDARY.md` §6.2 carries the honest status table and §9 step (b)
//! sizes the split.
//!
//! # Derived, not declared
//!
//! [`verify_sound_inference`] does NOT accept the causal mask, `c_scale`, the
//! wide-exp digit tables or the RoPE cos/sin tables. It RECOMPUTES all five from
//! the dims and the RoPE statement. Those four values used to reach the verifier
//! inside `LayerCapture`; each is now structurally absent from the auditor's
//! input, which is a stronger statement than "the verifier checks them" (it does
//! that too — `resident::attn::sound::public_params_match_specs` and the RoPE rows
//! of `validate_exponent_rows`).

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::resident::attn::sound::AttnHalfDims;
use crate::resident::layer_sound::LayerDims;
use crate::resident::model::sound::{DeclaredLayerFracs, LayerCommitted, LayerLeafFracs};
use crate::resident::head::sound::HeadDims;
use crate::rope::{RopeConfig, RopeTableFormat};
use crate::transcript::Transcript;
use ark_ff::{BigInteger, PrimeField};

use zkml_verifier::sound_inference as st;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// field <-> integer, the only encoding the boundary speaks
// ---------------------------------------------------------------------------

fn fe(v: B) -> st::Fe {
    v.into_bigint().0[0]
}
fn fe2(v: E) -> st::Fe2 {
    crate::goldilocks::ext_coords(&v).map(fe)
}
fn fev(v: &[B]) -> Vec<st::Fe> {
    v.iter().map(|x| fe(*x)).collect()
}

/// The 4 port-only SiLU fields of 1 layer's statement (E-19 (4)): `(mlp_table_inputs, mlp_table_outputs,
/// silu_format, silu_index)`. At statement version 4 they carry no data (the SiLU table is fixed by SB13
/// row 11): both tables empty, format 0, index default, in both profiles. Version 3 writes the given values.
pub(crate) fn silu_fields_at(
    v4: bool,
    inputs: Vec<st::Fe>,
    outputs: Vec<st::Fe>,
    format: u8,
    index: st::SiluIndex,
) -> (Vec<st::Fe>, Vec<st::Fe>, u8, st::SiluIndex) {
    if v4 {
        (Vec::new(), Vec::new(), st::SILU_FORMAT_FP8, st::SiluIndex::default())
    } else {
        (inputs, outputs, format, index)
    }
}
// **THE TWO-WAY SPLIT** (TCB_SPLIT_MAP.md §7.5, restated by §9.7). The DECODERS
// and [`verify_sound_inference`] moved to `zkml_reduction::verifier_boundary`;
// the ENCODERS and [`statement_of`] stayed, because every one of them reads a
// live `LigeroProverState` or a `LayerCapture`. This module is now exactly the
// prover's lift, and the auditor entry point is re-exported so
// `crate::verifier_boundary::verify_sound_inference` keeps resolving in the
// gates below.
pub use zkml_reduction::verifier_boundary::{
    silu_table_of_format, un_fe, un_fe2, un_fev, un_rope, verify_sound_inference,
    verify_sound_inference_fs,
};

/// PUBLIC because the AUDITOR'S expectation producer needs the same map: a
/// `RopeStatement` is a pure function of a config both parties hold, so an
/// auditor pinning `rope` has to build it exactly as `statement_of` does.
pub fn rope_statement(c: &RopeConfig) -> st::RopeStatement {
    st::RopeStatement {
        n_seq_vars: c.n_seq_vars,
        n_dim_vars: c.n_dim_vars,
        q_base: c.q_base,
        theta_base: c.theta_base,
        llama3_scaling: c.llama3_scaling.as_ref().map(|s| {
            (s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position)
        }),
        table_format: match c.table_format {
            RopeTableFormat::Fp8 => 0,
            RopeTableFormat::Bf16 => 1,
            RopeTableFormat::Fp8Cr => 2,
            RopeTableFormat::Bf16Cr => 3,
        },
    }
}

fn declared_out(d: &DeclaredLayerFracs) -> st::DeclaredFracs {
    st::DeclaredFracs {
        x: d.x,
        n1: d.n1,
        v_pre: d.v_pre,
        rope_out: d.rope_out,
        attn: d.attn,
        avn: d.avn,
        num: d.num.clone(),
        xc: d.xc,
        normed_edge: d.normed_edge,
        gate: d.gate,
        h: d.h,
        h_op: d.h_op,
        h_s: d.h_s,
        h_op_block: d.h_op_block,
        out: d.out,
        x3: d.x3,
    }
}

/// PUBLIC for the same reason as [`rope_statement`], and it is the more important
/// of the two: `LeafFracs` are the only anchors mapping committed integers to
/// reals, so they are the field an auditor MUST read off its own weights rather
/// than accept from the prover (see `zkml_verifier::expectation`).
pub fn leaves_out(l: &LayerLeafFracs) -> st::LeafFracs {
    st::LeafFracs {
        wq: l.wq.clone(),
        wo: l.wo.clone(),
        wk: l.wk.clone(),
        wv: l.wv.clone(),
        gate: l.gate,
        up: l.up,
        down: l.down,
    }
}

/// Prover side of the same map: WHICH public nonlinearity is this array? A table
/// that is neither is not a statement anybody can make — see [`statement_of`].
fn silu_format_of(table: &[B]) -> Option<u8> {
    match crate::resident::mlp::sound::silu_content_of(table) {
        crate::resident::mlp::sound::SiluContent::Fp8 => Some(st::SILU_FORMAT_FP8),
        crate::resident::mlp::sound::SiluContent::Bf16 => Some(st::SILU_FORMAT_BF16),
        crate::resident::mlp::sound::SiluContent::Unchecked => None,
    }
}

// ---------------------------------------------------------------------------
// PROVER SIDE — lift live objects into the statement
// ---------------------------------------------------------------------------

/// Build the handle-free public statement of a sound resident inference proof.
///
/// Called by the prover. Every argument here is something the prover holds; the
/// RESULT is everything the verifier is entitled to, and nothing else.
///
/// # `transcript_label` is checked, not carried
///
/// The statement no longer has a label field — the auditor seeds from the
/// protocol constant [`st::SOUND_INFERENCE_LABEL`], because a prover-chosen seed
/// is a Fiat–Shamir grinding handle (measured; see that constant). The argument
/// survives so that a prover which ran its transcript under a DIFFERENT label
/// finds out HERE, on its own machine, instead of shipping a file no auditor can
/// verify for a reason the file does not record.
///
/// This is a `panic!` for the same reason the forged-nonlinearity refusal below
/// is: the run is not a forgery and not an error in the proof — it is a run about
/// which there is no public statement to make.
#[allow(clippy::too_many_arguments)]
pub fn statement_of(
    pcs: &LigeroPcs,
    transcript_label: &[u8],
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    // The unembedding's LEAF EXPONENT (`ModelSoundOutcome::w_unemb_frac`, read
    // off the weights this caller handed the forward — never off `out.caps`,
    // the `silu_specs` provenance rule).
    w_unemb_frac: u32,
    // THE TOKEN BINDING. `w_embed_c` is the embedding table's root, `ids` the
    // prompt, `out` the position + the token the head DERIVED as its argmax
    // (`ModelSoundOutcome::out`). All three are in the statement because all
    // three are SPENT by the reduction — see the field docs.
    w_embed_c: &LigeroCommitment,
    // `None` is the PRIVATE-PROMPT arm (`ZKML_PRIVATE_PROMPT=1`): the ids go in
    // neither the statement nor the transcript, and `x0_c.hide` is what the
    // statement says about the prompt instead. `shape_ok` refuses the pair
    // (`None`, not hiding).
    ids: Option<&[usize]>,
    out: &crate::resident::head::sound::OutputClaim,
    // `ModelSoundOutcome::hide_activations` — `HidingPolicy::ACTIVATIONS`.
    hide_activations: bool,
    committed: &[LayerCommitted],
    // The OWNED LIFT of the forward's captures
    // ([`crate::resident::model::sound::LayerCaptureView`], `ModelSoundOutcome::views`),
    // not the captures themselves. It used to be `&[LayerCapture]`, which a
    // `ZKML_CKPT=1` run does not have — and the `zip` below would then have
    // written a **ZERO-LAYER statement** for an L-layer proof, silently. The
    // arity assert underneath is the other half of that fix.
    caps: &[crate::resident::model::sound::LayerCaptureView],
    silu_tables: &[&[B]],
    leaves: &[LayerLeafFracs],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    rope_cfg: &RopeConfig,
) -> st::SoundInferenceStatement {
    assert_eq!(
        transcript_label,
        st::SOUND_INFERENCE_LABEL,
        "this run's Fiat-Shamir transcript was seeded with a label that is not the \
         protocol's, so it has no public statement: an auditor seeds from \
         `SOUND_INFERENCE_LABEL` and would draw a different challenge stream. The \
         label used to be a STATEMENT FIELD, which made the whole challenge stream \
         a free prover choice — measured, four labels gave four accepted proofs of \
         four different logits claims for one model and one input. Seed \
         `prove_model_sound` with `zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL`."
    );
    // FOUR LISTS ZIPPED, so the SHORTEST one silently decides the depth of the
    // statement. There is no honest statement about a run whose per-layer inputs
    // disagree about how many layers it had, and a truncated one is the worst
    // possible outcome: an auditor would verify a real proof of a SHORTER model.
    assert!(
        caps.len() == committed.len()
            && leaves.len() == committed.len()
            && silu_tables.len() == committed.len(),
        "statement_of: per-layer arity disagreement — {} commitments, {} capture views, \
         {} leaf-frac sets, {} SiLU tables. Zipping these would truncate the statement to the \
         shortest, i.e. make a public claim about a model with fewer layers than the one that \
         was proven.",
        committed.len(), caps.len(), leaves.len(), silu_tables.len(),
    );
    let v4 = zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) >= zkml_verifier::fasr_next::STMT_V4;
    let layers = committed
        .iter()
        .zip(caps)
        .zip(leaves)
        .zip(silu_tables)
        .enumerate()
        .map(|(l, (((lc, cap), leaf), silu))| {
            let idx = cap.silu_index;
            // The format check stays at version 4 too: a synthetic nonlinearity has no statement to make.
            let format = silu_format_of(silu).unwrap_or_else(|| {
                panic!(
                    "layer {l}: this run's activation table is NOT the public SiLU at either output format, so \
                     there is no public statement to make about it. `silu_content_of` says: {}. Use \
                     `resident::mlp::sound::silu_public_table::<Fp8>()` (or `::<Bf16>()`).",
                    crate::resident::mlp::sound::silu_content_of(silu),
                )
            });
            let (mlp_table_inputs, mlp_table_outputs, silu_format, silu_index) = silu_fields_at(
                v4,
                fev(&cap.table.inputs),
                fev(&cap.table.outputs),
                format,
                st::SiluIndex { gate_frac: idx.gate_frac, gate_shift: idx.gate_shift },
            );
            st::LayerStatement {
                // ONE root per attention projection: the head slices are fused
                // under a single commitment so that ONE opening discharges all
                // of them (`resident::attn::sound::CommittedHeads`). The fields
                // stay `Vec` because the TRAINING statement reuses `LayerRoots`
                // and still commits one master per head.
                roots: st::LayerRoots {
                    wq: vec![lc.wq.c.root],
                    wo: vec![lc.wo.c.root],
                    wk: vec![lc.wk.c.root],
                    wv: vec![lc.wv.c.root],
                    gate: lc.gate.c.root,
                    up: lc.up.c.root,
                    down: lc.down.c.root,
                },
                declared: declared_out(&cap.declared),
                leaves: leaves_out(leaf),
                // NO `heads`. It carried `num_frac` (the SAME integer as
                // `declared.num[h]`, deleted 2026-08-05) and then the per-row
                // softmax `denom` / `denom_field`, deleted 2026-08-20 by
                // `BREAK3_RIDERS.md` rider 2 — the verifier DERIVES those from
                // the wide-exp deltas it already reconstructs. With both gone the
                // struct held nothing, so the field went with it.
                // …and NO `attn_r` / `mlp_rf` either, since `BREAK3_RIDERS.md`
                // §2.7: the two RMSNorm row scales are `ModelSoundProof` payload
                // now. The statement is where a recursive wrapper's outer proof
                // asserts things in the clear; an activation-derived diagonal has
                // no business surviving the wrapper.
                mlp_table_inputs,
                mlp_table_outputs,
                silu_format,
                silu_index,
            }
        })
        .collect();
    // **THE PUBLISHED POLICY IS READ OFF THE COMMITMENTS, NOT OFF A PARAMETER.**
    //
    // `LigeroCommitment::hide` is set by `commit` from the pad it ACTUALLY drew,
    // so deriving the statement's `hiding` from these objects makes the published
    // claim and the bytes on disk the same fact. Taking it as an argument instead
    // would have been a second place to get it wrong, and the failure mode is
    // silent on the prover and fatal on the auditor: a proof that hides and
    // declares open has every `v` one pad too long and is refused wholesale.
    //
    // ALL OR NONE, per class, and the panic is the same policy as the arity assert
    // above: a run with some weights hidden and some open has no honest public
    // statement, because the class is what the auditor derives its pad widths from
    // and half a class cannot be named. (It also leaks: whichever tensors stayed
    // open are recoverable through channel C exactly as before.)
    let w_hidden: Vec<bool> = committed
        .iter()
        .flat_map(|lc| {
            [lc.wq.c.hide, lc.wo.c.hide, lc.wk.c.hide, lc.wv.c.hide, lc.gate.c.hide, lc.up.c.hide, lc.down.c.hide]
        })
        .chain([w_unemb_c.hide, w_embed_c.hide])
        .collect();
    let hide_w = w_hidden[0];
    assert!(
        w_hidden.iter().all(|&h| h == hide_w),
        "statement_of: {} of {} weight commitments are hiding. `HidingPolicy` names a CLASS, so \
         there is no statement to make about a half-hidden checkpoint — an auditor derives one \
         pad width for every weight in the proof.",
        w_hidden.iter().filter(|&&h| h).count(),
        w_hidden.len(),
    );
    st::SoundInferenceStatement {
        pcs_queries: pcs.queries,
        // The ACTIVATION class is the one the prover RAN under
        // (`ModelSoundOutcome::hide_activations`): its commitments live inside
        // the proof, which a spilled run does not hold in memory, and the prover
        // asserts the arm that makes the class real.
        hiding: st::HidingPolicy::new(hide_w, x0_c.hide).with_activations(hide_activations),
        dims: st::Dims {
            n_s_vars: adims.n_s_vars,
            n_model_vars: adims.n_model_vars,
            n_ff_vars: ldims.n_ff_vars,
            n_dim_vars: adims.n_dim_vars,
            n_q_heads: adims.n_q_heads,
            n_kv_heads: adims.n_kv_heads,
            n_vocab_vars: hdims.n_vocab_vars,
        },
        rope: rope_statement(rope_cfg),
        x0_root: x0_c.root,
        x0_frac,
        w_unemb_root: w_unemb_c.root,
        w_unemb_frac,
        w_embed_root: w_embed_c.root,
        token_ids: ids.map(|v| v.iter().map(|&i| i as u32).collect()),
        prompt_len: out.prompt_len as u32,
        response: out.response.iter().map(|&t| t as u32).collect(),
        eos_ids: out.eos_ids.iter().map(|&t| t as u32).collect(),
        // …and no `final_rf`. §2.7, as above.
        logits_value: fe2(logits_value),
        layers,
    }
}

// ---------------------------------------------------------------------------
// VERIFIER SIDE — the auditor entry point
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// RED TEAM ROUND 11 — TOTALITY: a statement that PASSES `shape_ok` used to
    /// CRASH the auditor inside `verify_sound_inference`'s derived-constants
    /// block. `zkml_verify_file`'s contract is stated in its own source — "a
    /// malformed file is a REFUSAL, not a crash" — and `MAX_LOG2_DIM` was
    /// written to restore exactly that after the 83 KB / 128 GiB finding. Both
    /// escapes below are the same class with the bound in a different
    /// direction: `MAX_LOG2_DIM` bounds these exponents from ABOVE and nothing
    /// bounded them from below or by PARITY.
    ///
    /// Executed against the four derivations `verify_sound_inference` runs
    /// before any reduction, since those are what actually abort:
    ///
    /// * `n_dim_vars == 0` — `RopeConfig::tables` loops `0..dim/2`, so at
    ///   `dim = 1` it emits ZERO entries and `Matrix::new`'s `assert_eq!` fires.
    ///   `RopeConfig::llama`'s own `n_dim_vars >= 1` guard does not help:
    ///   `un_rope` builds the struct literal directly. And `Dims::default()`
    ///   has `n_dim_vars = 0`, so this is the DEFAULT statement, not a corner.
    /// * an ODD `n_dim_vars` — `wide_exp_tables_spec` → `attn_exp_cfg` asserts
    ///   `n_dim_vars % 2 == 0` ("head_dim must be a power of 4").
    ///
    /// These are `assert!`/`assert_eq!`, so release crashes too. The fix is in
    /// `shape_ok`, which is the only screen between the decoder and this block;
    /// this test pins BOTH halves — that the derivations still abort (so the
    /// clause stays load-bearing) and that `shape_ok` no longer lets a statement
    /// reach them.
    #[test]
    fn a_statement_that_passes_the_shape_screen_never_reaches_a_derivation_that_aborts() {
        use crate::resident::attn::sound::{wide_exp_tables_spec, AttnHalfDims};
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let half = |nd: usize| AttnHalfDims {
            n_s_vars: 1,
            n_model_vars: 1,
            n_dim_vars: nd,
            n_q_heads: 1,
            n_kv_heads: 1,
        };
        let rope = |ns: usize, nd: usize| RopeConfig {
            n_seq_vars: ns,
            n_dim_vars: nd,
            q_base: 0,
            theta_base: 10_000.0,
            llama3_scaling: None,
            table_format: RopeTableFormat::Bf16,
        };

        // THE ABORTS, executed. Both are reached from `verify_sound_inference`
        // as `rope_cfg.tables::<B>()` and `wide_exp_tables_spec(adims)`.
        assert!(
            catch_unwind(AssertUnwindSafe(|| rope(1, 0).tables::<Goldilocks>())).is_err(),
            "n_dim_vars = 0 must still abort inside RoPE table construction — if this stops \
             being true the shape clause below has lost its reason and should be re-argued, \
             not deleted"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| wide_exp_tables_spec(half(3)))).is_err(),
            "an odd n_dim_vars must still abort inside attn_exp_cfg"
        );
        // The honest shape does not abort — otherwise the two arms above prove
        // nothing about a MALFORMED file in particular.
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = rope(1, 2).tables::<Goldilocks>();
                let _ = wide_exp_tables_spec(half(2));
            }))
            .is_ok(),
            "control: the honest shape derives cleanly"
        );

        // THE SCREEN. `n_dim_vars = 0` is `Dims::default()`, so the base
        // statement is itself one of the hostile ones.
        let base = minimal_boundary_statement();
        assert!(base.shape_ok(), "control: the coherent statement passes");
        for (name, mutate) in [
            ("n_dim_vars = 0 (the DEFAULT)", (|s: &mut st::SoundInferenceStatement| {
                s.dims.n_dim_vars = 0;
                s.rope.n_dim_vars = 0;
            }) as fn(&mut st::SoundInferenceStatement)),
            ("odd n_dim_vars", |s| {
                s.dims.n_dim_vars = 3;
                s.rope.n_dim_vars = 3;
            }),
            // Not an abort but the same "handed, not derived" class: the rope
            // shape and the model shape were free to disagree. Only their SUM
            // was pinned, and only later, by a table length check — so a prover
            // could RE-SPLIT it into a same-length, different-content rotation.
            ("rope shape re-split away from dims", |s| {
                s.rope.n_seq_vars += 1;
                s.rope.n_dim_vars -= 1;
            }),
            // Round 10 §8's cheap partial, on this boundary: `q_base` is 0 at
            // every construction in the tree.
            ("nonzero q_base", |s| s.rope.q_base = 7),
        ] {
            let mut s = minimal_boundary_statement();
            mutate(&mut s);
            assert!(!s.shape_ok(), "shape_ok must refuse: {name}");
        }

        // THE CAUSAL MASK CEILING, made load-bearing. `causal_mask_spec` builds
        // `s*s`, so it is quadratic in a field the per-field ceiling bounds only
        // linearly: at the accepted `n_s_vars = 24` the mask is 2^48 elements,
        // 2.25 PB, from a file that — since §2.7 moved the row scales out of the
        // statement — does not grow with `n_s_vars` AT ALL.
        //
        // Isolated by DIFFERENCE rather than by asserting the other clauses
        // pass, because `dims_within_ceiling` is private to the verifier crate.
        // The two statements below are identical except for `n_s_vars` (and the
        // arities that must follow it), and both sit far below the per-field
        // ceiling of 24 — so the accept/refuse split can only be the mask clause.
        // 12 is the reference configuration's sequence, 4096; 13 is one past.
        let at_seq = |ns: usize| {
            let mut s = minimal_boundary_statement();
            s.dims.n_s_vars = ns;
            s.rope.n_seq_vars = ns;
            // ONE arity grows with `ns` again, and it is not the row scales:
            // §2.7 moved those out, but the token binding put `token_ids` in, at
            // `2^n_s_vars` ids. It has to be grown here or the TOKEN screen —
            // not the mask clause the two arms below are about — is what
            // refuses, and the gate would pass for the wrong reason.
            s.token_ids = Some(vec![0u32; 1usize << ns]);
            // And since the EOS stop (wire v29) the claimed span must FILL the
            // window unless it ends on a public EOS token: keep the fixture's
            // one-token response and move the prompt so `prompt_len-1+R` is the
            // window end, or the stop rule refuses and the mask clause is never
            // reached.
            s.prompt_len = 1u32 << ns;
            s
        };
        assert!(
            at_seq(12).shape_ok(),
            "the reference configuration's sequence (2^12 = 4096) must remain acceptable — if \
             this fails the mask ceiling is a liveness bug, not a liveness fix"
        );
        assert!(
            !at_seq(13).shape_ok(),
            "shape_ok must refuse a sequence whose derived causal mask no clause bounds"
        );
    }

    /// The smallest COHERENT statement: `shape_ok` true, rope shape equal to the
    /// model shape, `n_dim_vars` even and nonzero. Deliberately not
    /// `Default::default()` — that one has `n_dim_vars = 0`, which is now
    /// refused, and building the honest case by hand is what makes the mutations
    /// above mean something.
    fn minimal_boundary_statement() -> st::SoundInferenceStatement {
        st::SoundInferenceStatement {
            pcs_queries: st::MIN_PCS_QUERIES,
            dims: st::Dims {
                n_s_vars: 1,
                n_dim_vars: 2,
                n_q_heads: 1,
                n_kv_heads: 1,
                ..Default::default()
            },
            rope: st::RopeStatement { n_seq_vars: 1, n_dim_vars: 2, ..Default::default() },
            // The token screen's boundary shape: `n_vocab_vars` defaults to 0, so
            // the only legal prompt over `S = 2` is two zeros — and the only
            // legal response token is 0. The whole sequence is prompt, i.e.
            // `R = 1` at the last position.
            token_ids: Some(vec![0, 0]),
            prompt_len: 2,
            response: vec![0],
            layers: vec![st::LayerStatement {
                roots: st::LayerRoots {
                    wq: vec![[0u8; 32]],
                    wo: vec![[0u8; 32]],
                    wk: vec![[0u8; 32]],
                    wv: vec![[0u8; 32]],
                    ..Default::default()
                },
                declared: st::DeclaredFracs { num: vec![0], ..Default::default() },
                leaves: st::LeafFracs {
                    wq: vec![0],
                    wo: vec![0],
                    wk: vec![0],
                    wv: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// **FOUND BY MUTATION** (`scripts/mutants.sh subset 3`): deleting the
    /// `1 => RopeTableFormat::Bf16` arm of [`un_rope`] — so that every statement
    /// decodes as `Fp8` — left the whole suite green.
    ///
    /// That arm is not cosmetic. The boundary's whole claim is that an auditor
    /// holding only `SoundInferenceStatement` reaches the same reduction body as
    /// the in-process entry, and the RoPE cos/sin tables are RECOMPUTED on the
    /// verifier side from this very field (see the module doc, "Derived, not
    /// declared"). A silent `Bf16 -> Fp8` downgrade in the decode makes the
    /// auditor rebuild a DIFFERENT table from the one the prover used, so the
    /// honest proof fails and — the direction that matters — the encode/decode
    /// pair stops being the identity that everything downstream assumes.
    ///
    /// Round-trip both variants, and pin the wire values: the encoding is an
    /// integer on a boundary that is meant to become byte-level, so `0` and `1`
    /// are part of the contract, not an implementation detail.
    #[test]
    fn the_rope_table_format_round_trips_through_the_boundary_encoding() {
        for format in [RopeTableFormat::Fp8, RopeTableFormat::Bf16] {
            let cfg = RopeConfig {
                n_seq_vars: 3,
                n_dim_vars: 4,
                q_base: 7,
                theta_base: 500_000.0,
                llama3_scaling: Some(crate::rope::Llama3RopeScaling {
                    factor: 32.0,
                    low_freq_factor: 1.0,
                    high_freq_factor: 4.0,
                    original_max_position: 8192,
                }),
                table_format: format,
            };
            let wire = rope_statement(&cfg);
            assert_eq!(
                wire.table_format,
                match format {
                    RopeTableFormat::Fp8 => 0,
                    RopeTableFormat::Bf16 => 1,
                    RopeTableFormat::Fp8Cr => 2,
                    RopeTableFormat::Bf16Cr => 3,
                },
                "the wire encoding of {format:?} is part of the boundary contract"
            );
            let back = un_rope(&wire);
            assert_eq!(
                back.table_format, format,
                "un_rope(rope_statement(x)) must be the identity on the table format; it was \
                 not, which means an auditor would recompute the RoPE tables in the WRONG \
                 FORMAT from a statement the prover encoded correctly"
            );
            // The rest of the round trip, so a future field addition that forgets
            // one direction is caught here rather than at the auditor.
            assert_eq!(back.n_seq_vars, cfg.n_seq_vars);
            assert_eq!(back.n_dim_vars, cfg.n_dim_vars);
            assert_eq!(back.q_base, cfg.q_base);
            assert_eq!(back.theta_base, cfg.theta_base);
            let s = back.llama3_scaling.expect("llama3 scaling survives the round trip");
            assert_eq!(s.factor, 32.0);
            assert_eq!(s.low_freq_factor, 1.0);
            assert_eq!(s.high_freq_factor, 4.0);
            assert_eq!(s.original_max_position, 8192);
            assert!(un_rope(&rope_statement(&RopeConfig { llama3_scaling: None, ..cfg })).llama3_scaling.is_none());
        }
    }

    /// The field encodings the boundary speaks, round-tripped at the values that
    /// break a naive implementation: zero, one, `p−1`, and a random interior
    /// element. `fe` reads limb 0 of the canonical bigint, which is exact over
    /// Goldilocks and would silently truncate over any wider field — so this is
    /// also the gate that fires if the base field is ever swapped.
    #[test]
    fn the_field_encodings_round_trip_including_at_the_modulus_edge() {
        let edge = [B::from(0u64), B::from(1u64), -B::from(1u64), B::from(0x1234_5678_9abc_def0u64)];
        for v in edge {
            assert_eq!(un_fe(fe(v)), v, "fe/un_fe must be the identity on {v}");
        }
        let alt = |c0: B| crate::goldilocks::ext_from_coords(core::array::from_fn(|i| if i % 2 == 0 { c0 } else { -c0 }));
        let ext: Vec<E> = edge.iter().map(|&c0| alt(c0)).collect();
        for v in ext {
            assert_eq!(un_fe2(fe2(v)), v, "fe2/un_fe2 must be the identity");
        }
        assert_eq!(un_fev(&fev(&edge)), edge.to_vec());
        assert!(fev(&[]).is_empty());
        assert!(un_fev(&[]).is_empty());
    }

    /// The statement is inert data: no `Drop`, no interior mutability, no handle.
    /// A cheap structural echo of the above for the type itself.
    #[test]
    fn the_statement_type_is_clonable_and_comparable() {
        let s = st::SoundInferenceStatement { pcs_queries: 40, ..Default::default() };
        assert_eq!(s.clone(), s);
        assert!(!s.shape_ok(), "an empty statement has no layers and must not pass the shape screen");
    }
}


#[cfg(test)]
mod silu_derivation_gate {
    // Two tests proving the fixture in parallel can fail the honest verify.
    static FX: std::sync::Mutex<()> = std::sync::Mutex::new(());
    use super::*;
    use crate::resident::model::sound::tests as fxm;

    /// T-E19-2 (writer, E-19 (4)): at version 4 the 4 port-only SiLU fields of every layer are empty / 0 /
    /// default, and the shared refusal of the verifier side accepts them; the version-3 shape of the same
    /// statement is refused by the E-19 name at version 4 (control), and version 3 keeps its values.
    #[test]
    fn the_writer_emits_no_silu_fields_at_version_4() {
        let _fx = FX.lock().unwrap_or_else(|e| e.into_inner());
        use zkml_reduction::skel::v4v::{refuse_v4_silu_fields, NAME_SILU_V4};
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        let stmt = fx.statement(&out);
        let n_tables: usize = stmt.layers.iter().map(|l| l.mlp_table_inputs.len() + l.mlp_table_outputs.len()).sum();
        assert!(n_tables > 0, "the version-3 shape of the fixture carries tables (the control has data)");
        // Control: the version-3 shape is refused at version 4, by name, at the first field.
        let why = refuse_v4_silu_fields(&stmt).expect_err("tables at version 4 are refused").why;
        assert!(why.starts_with(NAME_SILU_V4) && why.ends_with("layers[0].mlp_table_inputs"), "{why}");
        // The writer's fields at version 4: through the 1 function statement_of calls.
        let mut v4 = stmt.clone();
        for l in &mut v4.layers {
            let (i, o, f, x) = silu_fields_at(true, l.mlp_table_inputs.clone(), l.mlp_table_outputs.clone(), l.silu_format, l.silu_index);
            assert!(i.is_empty() && o.is_empty() && f == st::SILU_FORMAT_FP8 && x == st::SiluIndex::default());
            (l.mlp_table_inputs, l.mlp_table_outputs, l.silu_format, l.silu_index) = (i, o, f, x);
        }
        refuse_v4_silu_fields(&v4).expect("the writer's version-4 statement passes the verifier's E-19 check");
        // Version 3 keeps every value.
        let l0 = &stmt.layers[0];
        let kept = silu_fields_at(false, l0.mlp_table_inputs.clone(), l0.mlp_table_outputs.clone(), l0.silu_format, l0.silu_index);
        assert_eq!(kept, (l0.mlp_table_inputs.clone(), l0.mlp_table_outputs.clone(), l0.silu_format, l0.silu_index));
    }

    /// T-E19-2 (prover check): the binary refuses its own statement by the E-19 name after the version-4 root
    /// zeroing and before the file write; the scan fails on a copy with the call removed.
    #[test]
    fn the_prover_checks_its_statement_after_the_root_zeroing_and_before_the_write() {
        let bin = include_str!("bin/zkml_prove_to_file.rs");
        let g = "zkml_reduction::skel::v4v::refuse_v4_silu_fields(&stmt)";
        assert!(bin.contains(g) && !bin.replace(g, "REMOVED").contains(g));
        let at = bin.find(g).expect("call");
        assert!(bin.find("l.roots.down = z;").expect("root zeroing") < at, "after the root zeroing");
        assert!(at < bin.find("write_proof_file_spilled(&path").expect("write"), "before the file write");
        assert!(bin[at..].contains("exit_wiped(2)"), "a fault exits 2 and writes no file");
    }
    /// **THE FORGED-NONLINEARITY GATE.** `VERIFIER_BOUNDARY.md` finding (A).
    ///
    /// # The attack, executed BEFORE the fix (2026-08-04, on `66b9ea5`)
    ///
    /// `LayerStatement::silu_table` was a free 256-entry array, and
    /// `verify_sound_inference` built its spec from it. `check_table_spec` then
    /// held `mlp_table_*` to that spec — but BOTH arrays arrive in the same file,
    /// so the pair is self-consistent by construction and jointly unbound. In
    /// process this hole does not exist, because `verify_model_sound` takes the
    /// array from the CALLER (`weights[l].silu_table`); out of process there is no
    /// caller. Measured on the L=1 2q/2kv fixture:
    ///
    /// ```text
    ///   statement silu_table content              = NOT the public SiLU
    ///   entries differing from public fp8 SiLU    = 239/256
    ///   entries differing from public bf16 SiLU   = 241/256
    ///   distinct values in the shipped table      = 3   (a 0, 0.5, 1.0 staircase)
    ///   verify_sound_inference(stmt, proof)       = true      <-- ACCEPTED
    ///
    ///   staircase "SiLU" -> logits [2458434659907032747,  9836670771804401896]  accepted=true
    ///   real fp8 SiLU    -> logits [2001396052780408518, 11595605812310075307]  accepted=true
    /// ```
    ///
    /// Two different functions of the same weights and the same input, two
    /// different answers, both accepted — the auditor could not tell which
    /// nonlinearity the model computed. `src/bin/zkml_prove_to_file` shipped
    /// exactly that staircase, and the green out-of-process gate accepted it.
    ///
    /// # After: the array is GONE and the byte is bound by arithmetic
    ///
    /// Three arms, and the last two are the load-bearing ones.
    #[test]
    fn a_nonlinearity_that_is_not_silu_cannot_cross_the_boundary() {
        let _fx = FX.lock().unwrap_or_else(|e| e.into_inner());
        // (1) CONTROL — the honest run, whose table IS the public fp8 SiLU.
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        let stmt = fx.statement(&out);
        assert_eq!(
            stmt.layers[0].silu_format,
            zkml_verifier::sound_inference::SILU_FORMAT_FP8,
            "the fixture runs the fp8-output public SiLU and must say so"
        );
        assert!(verify_sound_inference(&stmt, &out.proof), "the honest proof must verify");

        // (2) THE FORGERY HAS NO STATEMENT. A prover whose activation table is
        // not a public nonlinearity cannot express one: `statement_of` refuses,
        // rather than emitting a statement an auditor would accept. This is the
        // arm that used to return `true`.
        let staircase = fxm::sound_fx_inputs_silu_table();
        assert_eq!(
            crate::resident::mlp::sound::silu_content_of(&staircase),
            crate::resident::mlp::sound::SiluContent::Unchecked,
            "the staircase must be the same non-nonlinearity the demo used to ship"
        );
        let forged = fxm::sound_fx_inputs().with_silu(staircase);
        let fout = forged.prove();
        assert!(fout.verified, "the FORGED run still proves in process — the hole was the STATEMENT");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            forged.statement(&fout)
        }))
        .is_err();
        assert!(
            panicked,
            "a run whose nonlinearity is a 0/0.5/1.0 staircase produced a public STATEMENT. \
             That statement would be accepted by an auditor who has no other copy of the \
             activation, which is the whole finding."
        );

        // (3) THE TAG IS BOUND, not merely declared. Relabel the honest fp8 run
        // as bf16 and the verifier derives the OTHER public table.
        //
        // TWO mechanisms refuse it, and the weaker one is input-dependent — stated
        // because measuring it is what made the second necessary:
        //
        //  * `check_table_spec` holds the prover's gather table to the derived
        //    spec. Complete wherever the two public tables differ at a bin the
        //    gather touched — certain at real width (>100 of 256 entries differ,
        //    and d_ff = 8192 hits essentially every bin). MEASURED INCOMPLETE at
        //    THIS fixture: the gather touches bins {210, 214, 215, 216, 218, 219}
        //    and `silu_public_table::<Fp8>` and `::<Bf16>` agree at all six, so
        //    this mechanism alone would ACCEPT the relabel here.
        //  * the FIAT-SHAMIR absorb of the derived leaf exponent
        //    (`resident::model::sound::silu_leaf_ledger`): fp8 outputs are a frac-9
        //    leaf, bf16 a frac-21 one, so a relabel changes the transcript before
        //    the first challenge whatever the input is. That is the unconditional
        //    one, and it is why this arm passes at toy dims too.
        let mut relabelled = stmt.clone();
        for l in &mut relabelled.layers {
            l.silu_format = zkml_verifier::sound_inference::SILU_FORMAT_BF16;
        }
        assert!(
            !verify_sound_inference(&relabelled, &out.proof),
            "declaring the WRONG public nonlinearity must reject: the verifier derives \
             `silu_public_table::<Bf16>` and holds the prover's gather table to it"
        );

        // (4) AN UNKNOWN DISCRIMINANT IS REFUSED, never defaulted. `un_rope`'s
        // mutation history: a decode that silently picks a format turns a
        // format-swap into a wrong-table verify instead of a rejection.
        let mut unknown = stmt.clone();
        unknown.layers[0].silu_format = 2;
        assert!(!unknown.shape_ok(), "an unknown silu_format must fail the structural screen");
        assert!(
            !verify_sound_inference(&unknown, &out.proof),
            "an unknown silu_format must REJECT, not default to fp8"
        );
    }

    /// The other half of the finding: the derived table is byte-for-byte what the
    /// prover's own public constructor produces, at BOTH formats, and the two are
    /// genuinely different arrays (so choosing one silently would have been
    /// choosing between two non-equivalent behaviours — the reason the previous
    /// agent stopped rather than wiring `silu_spec_public` blind).
    #[test]
    fn the_two_silu_formats_are_different_tables_and_both_round_trip() {
        let fp8 = silu_table_of_format(zkml_verifier::sound_inference::SILU_FORMAT_FP8)
            .expect("fp8 is a known format");
        let bf16 = silu_table_of_format(zkml_verifier::sound_inference::SILU_FORMAT_BF16)
            .expect("bf16 is a known format");
        assert_eq!(fp8, crate::resident::mlp::sound::silu_public_table::<crate::fp8::Fp8>());
        assert_eq!(bf16, crate::resident::mlp::sound::silu_public_table::<crate::bf16::Bf16>());
        let differing = fp8.iter().zip(&bf16).filter(|(a, b)| a != b).count();
        assert!(
            differing > 100,
            "the two output grids must be materially different arrays; only {differing} of \
             {} entries differ, which would make the format tag decorative",
            fp8.len()
        );
        assert!(silu_table_of_format(2).is_none(), "unknown formats have no derivation");
        // Prover-side classification is the exact inverse.
        assert_eq!(silu_format_of(&fp8), Some(zkml_verifier::sound_inference::SILU_FORMAT_FP8));
        assert_eq!(silu_format_of(&bf16), Some(zkml_verifier::sound_inference::SILU_FORMAT_BF16));
        assert_eq!(silu_format_of(&vec![B::from(42u64); fp8.len()]), None);
        // And the leaf exponent the statement no longer carries is a function of
        // the format — the fp8 grid is the one the real checkpoint needs
        // (CODESIGN §2.2: it contributes <= 9 bits to the MLP chain, bf16 <= 21).
        let f8 = crate::scale::leaf_frac(&fp8).expect("bounded dyadic leaf").get();
        let f16 = crate::scale::leaf_frac(&bf16).expect("bounded dyadic leaf").get();
        assert!(f8 < f16, "fp8 outputs must be the cheaper leaf: got fp8={f8} bf16={f16}");
        eprintln!("[A] derived SiLU leaf fracs: fp8={f8} bf16={f16} ({differing}/256 entries differ)");
    }
}

/// **THE STRUCTURAL SCREEN, AT THE AUDITOR ENTRY.**
///
/// `zkml-verifier`'s own tests call `shape_ok` directly, which asserts that a
/// SCREEN EXISTS. These assert that the AUDITOR REFUSES — same statements, but
/// through `verify_sound_inference`, the function `zkml_verify_file` actually
/// calls, against a REAL proof that verifies before the mutation. That is the
/// stronger form and the one the row-scale arity pins were moved to when §2.7
/// deleted their `shape_ok` clauses.
#[cfg(test)]
mod shape_screen_boundary_gate {
    use super::*;
    use crate::resident::model::sound::tests as fxm;
    use zkml_verifier::sound_inference as vst;

    /// The nine per-layer arity clauses, refused BY THE AUDITOR.
    ///
    /// The fixture is 2 q-heads over 1 kv-head, so `n_q_heads != n_kv_heads` and
    /// a clause reading the wrong head count is a killable mutant here too —
    /// `leaves.wq` at length 1 IS `n_kv_heads`.
    ///
    /// Why the auditor, not just the predicate: `zip` truncates. Every one of
    /// these lists is zipped against a per-head or per-projection list on the
    /// proof side, so a short list is not a length error downstream — it is
    /// heads that are never checked. If `shape_ok` ever stops refusing one of
    /// them, this is where it shows up as an ACCEPTED PROOF rather than as a
    /// predicate returning the wrong bool.
    #[test]
    fn the_auditor_refuses_a_layer_whose_arities_the_dims_do_not_describe() {
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        let stmt = fx.statement(&out);
        assert_eq!(
            (stmt.dims.n_q_heads, stmt.dims.n_kv_heads),
            (2, 1),
            "the fixture must have UNEQUAL head counts or the q/kv clauses are one predicate"
        );
        assert!(stmt.shape_ok(), "control: the honest statement passes the screen");
        assert!(verify_sound_inference(&stmt, &out.proof), "control: the honest proof verifies");

        type Mut = fn(&mut vst::LayerStatement);
        let cases: [(&str, Mut); 18] = [
            ("roots.wq at 0", |l| { l.roots.wq.pop(); }),
            ("roots.wq at 2", |l| l.roots.wq.push([1u8; 32])),
            ("roots.wo at 0", |l| { l.roots.wo.pop(); }),
            ("roots.wo at 2", |l| l.roots.wo.push([1u8; 32])),
            ("roots.wk at 0", |l| { l.roots.wk.pop(); }),
            ("roots.wk at 2", |l| l.roots.wk.push([1u8; 32])),
            ("roots.wv at 0", |l| { l.roots.wv.pop(); }),
            ("roots.wv at 2", |l| l.roots.wv.push([1u8; 32])),
            ("leaves.wq at 1 = n_kv_heads", |l| { l.leaves.wq.pop(); }),
            ("leaves.wq at 3", |l| l.leaves.wq.push(0)),
            ("leaves.wo at 1 = n_kv_heads", |l| { l.leaves.wo.pop(); }),
            ("leaves.wo at 3", |l| l.leaves.wo.push(0)),
            ("leaves.wk at 0", |l| { l.leaves.wk.pop(); }),
            ("leaves.wk at 2 = n_q_heads", |l| l.leaves.wk.push(0)),
            ("leaves.wv at 0", |l| { l.leaves.wv.pop(); }),
            ("leaves.wv at 2 = n_q_heads", |l| l.leaves.wv.push(0)),
            ("declared.num at 1 = n_kv_heads", |l| { l.declared.num.pop(); }),
            ("declared.num at 3", |l| l.declared.num.push(0)),
        ];
        for (what, mutate) in cases {
            let mut bad = stmt.clone();
            mutate(&mut bad.layers[0]);
            assert!(!bad.shape_ok(), "{what}: the structural screen must refuse it");
            assert!(
                !verify_sound_inference(&bad, &out.proof),
                "{what}: THE AUDITOR ACCEPTED a statement whose per-layer lists the dims do not \
                 describe. Every one of these is `zip`ped against a per-head list downstream, and \
                 `zip` TRUNCATES — a short list is heads that were never checked."
            );
        }
    }

    /// **`rope.table_format` — 254 spellings of one verified statement, closed.**
    ///
    /// `un_rope` is TOTAL on this byte (`1 => Bf16, _ => Fp8`), so before
    /// `shape_ok` screened its range every value except `1` decoded to Fp8. The
    /// arithmetic was never wrong — the tables are DERIVED — but the auditor
    /// accepted 255 distinct statements for one run, and a proof artefact
    /// carries the statement opaquely, so its digest moved with the spelling.
    ///
    /// Both halves are asserted: that the honest statement still verifies at the
    /// spelling its producer emits (liveness — a `> 0` clause would refuse every
    /// bf16 RoPE run), and that no re-spelling of it does.
    #[test]
    fn the_auditor_refuses_a_rope_table_format_that_names_no_format() {
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        let stmt = fx.statement(&out);
        assert!(stmt.rope.table_format <= 1, "the producer emits only the two real discriminants");
        assert!(verify_sound_inference(&stmt, &out.proof), "control: the honest proof verifies");

        // 2 and 3 are the correctly rounded formats of statement v1.3: real
        // formats, so they pass the screen, and the version-2 auditor refuses them.
        for tf in [2u8, 3] {
            let mut v13 = stmt.clone();
            v13.rope.table_format = tf;
            assert!(v13.shape_ok(), "table_format {tf} names a v1.3 format");
            assert!(!verify_sound_inference(&v13, &out.proof), "v1.3 format {tf} at version 2");
        }
        for tf in [4u8, 127, 255] {
            let mut respelt = stmt.clone();
            respelt.rope.table_format = tf;
            // The decoder is injective, so this really is a DIFFERENT statement…
            assert_ne!(respelt, stmt, "table_format {tf} is a distinct statement value");
            // …that decodes to the SAME RopeConfig as the honest one, so no
            // quantity the auditor DERIVES can tell them apart. That equality is
            // the malleability, stated mechanically rather than argued: with the
            // screen deleted, `verify_sound_inference` runs the identical
            // protocol on both and returns `true` for both.
            // `un_rope` copies every other field verbatim, so the format is the
            // only one it can differ on.
            assert_eq!(
                un_rope(&respelt.rope).table_format,
                un_rope(&stmt.rope).table_format,
                "un_rope is TOTAL on this byte — {tf} and {} decode to one config",
                stmt.rope.table_format
            );
            assert!(!respelt.shape_ok(), "table_format {tf} must fail the structural screen");
            assert!(
                !verify_sound_inference(&respelt, &out.proof),
                "table_format {tf} VERIFIED: one run had {} accepted spellings, and every one of \
                 them digests differently",
                256 - 4
            );
        }
    }

    /// **NOT A HOLE, BUT NOT SCREENED HERE EITHER — the GQA head counts.**
    ///
    /// `TrainStepStatement::shape_ok` refuses `n_q_heads == 0`,
    /// `n_kv_heads == 0` and `n_q_heads % n_kv_heads != 0`; the inference twin
    /// has NO such clause, which is the shape of every gap this census found.
    /// It is nonetheless not a hole, and the difference is worth pinning rather
    /// than asserting from a reading:
    ///
    /// * neither derivation `verify_sound_inference` runs before the reduction
    ///   (`c_scale_spec`, `wide_exp_tables_spec`) reads a head count — unlike
    ///   the RoPE tables, which is why the `n_dim_vars` parity clause DID have
    ///   to be in `shape_ok`;
    /// * `resident::model::sound::validate_exponent_rows` refuses all three with
    ///   `ExponentFault::Arity { what: "head counts" }` BEFORE it takes
    ///   `group = n_q_heads / n_kv_heads`, so the divide-by-zero is guarded by a
    ///   refusal rather than reached.
    ///
    /// So the property is REFUSAL, not crash, and it is asserted through the
    /// auditor. If that downstream guard is ever moved or weakened, this fails
    /// here and the clause belongs in `shape_ok` after all.
    #[test]
    fn a_degenerate_head_count_is_a_refusal_and_not_a_divide_by_zero() {
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        let stmt = fx.statement(&out);

        for (what, nq, nkv) in [
            ("no kv heads (the `% 0`)", 2usize, 0usize),
            ("no q heads", 0, 1),
            ("q heads not a multiple of kv heads", 3, 2),
        ] {
            let mut bad = stmt.clone();
            bad.dims.n_q_heads = nq;
            bad.dims.n_kv_heads = nkv;
            // The per-layer arities must FOLLOW the declared counts, or the
            // `shape_ok` clauses — not the head geometry — are what refuses, and
            // the divide-by-zero would never be reached to be guarded.
            for l in &mut bad.layers {
                l.leaves.wq = vec![0; nq];
                l.leaves.wo = vec![0; nq];
                l.leaves.wk = vec![0; nkv];
                l.leaves.wv = vec![0; nkv];
                l.declared.num = vec![0; nq];
            }
            assert!(
                bad.shape_ok(),
                "{what}: `shape_ok` has no head-geometry clause — if it grows one, delete this \
                 arm and gate the clause directly instead"
            );
            // TOTALITY FIRST: reaching the assertion at all is the property.
            assert!(
                !verify_sound_inference(&bad, &out.proof),
                "{what}: the auditor must REFUSE a degenerate head geometry, not divide by it"
            );
        }
    }
}



#[cfg(test)]
mod transcript_label_gate {
    use super::*;
    use crate::resident::model::sound::tests as fxm;

    /// **THE GRINDING HANDLE.** `zkml-verifier`'s field sweep called
    /// `transcript_label` "the one live UNCHECKED field"; this is the executed
    /// measurement and the refusal.
    ///
    /// # BEFORE (2026-08-05, L=1 2q/2kv fixture, this exact loop)
    ///
    /// Same weights, same `x0`, same commitments; only the prover's chosen label
    /// moved:
    ///
    /// ```text
    ///   label "model-tamper-gate"   in_process=true boundary_verify=TRUE  logits=[8507157192007476027,  2006439717655331479]
    ///   label "attacker-grind-0000" in_process=true boundary_verify=TRUE  logits=[4695665920736162345, 12132060167037766409]
    ///   label "attacker-grind-0001" in_process=true boundary_verify=TRUE  logits=[2524811333916297935,  5178796468294069594]
    ///   label ""                    in_process=true boundary_verify=TRUE  logits=[10060026135112595992, 1872565017637595411]
    /// ```
    ///
    /// Four labels, four *different challenge streams*, four accepted proofs of
    /// four different claims about one model on one input — and the empty label
    /// among them, so not even non-emptiness was required. That is Fiat–Shamir
    /// grinding: fix the commitments and the false claim, retry under label after
    /// label until the challenges suit you. Its only cost was the prover's time.
    ///
    /// # AFTER — three arms, and the third is the one that matters
    #[test]
    fn a_prover_chosen_transcript_seed_is_refused() {
        // (1) CONTROL. The fixture proves under the PROTOCOL label and verifies.
        let fx = fxm::sound_fx_inputs();
        assert_eq!(
            fx.label,
            st::SOUND_INFERENCE_LABEL,
            "the shared fixture must run the protocol label, or the arms below \
             measure the wrong thing"
        );
        let out = fx.prove();
        let stmt = fx.statement(&out);
        assert!(verify_sound_inference(&stmt, &out.proof), "control");

        for lbl in [&b"attacker-grind-0000"[..], &b""[..], &b"zkml/sound-inference/v2"[..]] {
            let mut g = fxm::sound_fx_inputs();
            g.label = Box::leak(lbl.to_vec().into_boxed_slice());
            let gout = g.prove();

            // (2) THE RUN IS STILL SELF-CONSISTENT. The prover is not broken —
            // that is the whole point of a grinding attack, and it is why the
            // in-process verifier cannot be the thing that refuses.
            assert!(
                gout.verified,
                "the ground run must still pass the prover's own check; if it does \
                 not, this arm is measuring a broken fixture rather than the label"
            );

            // (3) IT HAS NO PUBLIC STATEMENT. `statement_of` refuses, so the
            // prover learns on its own machine instead of shipping a file.
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g.statement(&gout)
            }))
            .is_err();
            assert!(
                panicked,
                "a run seeded with {:?} produced a public statement. Before 2026-08-05 \
                 that statement carried the label and an auditor SEEDED FROM IT, which \
                 is the grinding handle measured above.",
                String::from_utf8_lossy(lbl)
            );

            // (4) …AND THE AUDITOR WOULD REFUSE IT ANYWAY. The decisive arm: the
            // ground run's proof, checked against the honest statement, dies
            // because the auditor's seed is a constant the prover cannot move.
            // This is what would still hold if `statement_of` were bypassed
            // entirely (an auditor never runs it).
            assert!(
                !verify_sound_inference(&stmt, &gout.proof),
                "a proof whose transcript was seeded with {:?} was ACCEPTED by an \
                 auditor seeding from SOUND_INFERENCE_LABEL",
                String::from_utf8_lossy(lbl)
            );
        }
    }

    /// **THE SIBLING QUESTION, ANSWERED BY A TYPE AND GATED BY A SCAN.**
    ///
    /// The sweep asked whether any other entry point takes a caller-supplied
    /// label the same way. The answer is no, and the reason is structural rather
    /// than lucky: `Transcript::new` takes `&'static [u8]`, so a label decoded
    /// from a wire buffer cannot reach it — only `Transcript::new_from_label`,
    /// which exists FOR this boundary and was its only production caller.
    ///
    /// With `verify_sound_inference` switched to `Transcript::new`, no production
    /// path in `src/` seeds a transcript from non-`'static` data at all. That is
    /// asserted here rather than left to the type, because the type only stops
    /// the accident; a future `new_from_label(&decoded.something)` compiles fine.
    ///
    /// The TRAINING side needs no separate check: `VERIFIER_BOUNDARY.md` §9(c)
    /// forbids a `TrainStepStatement` while unbound values remain, so there is no
    /// training statement and therefore no training wire label. Its
    /// `label: &'static [u8]` parameters are compile-time constants of the
    /// prover's own binary — the caller and the prover are the same process, so
    /// there is no adversary in that channel.
    #[test]
    fn no_verifier_entry_point_seeds_a_transcript_from_wire_data() {
        use zkml_reduction::tcb_scan as sc;
        // THE PROVER CRATE'S HALF. The auditor crates' half is
        // `zkml_reduction::tcb_scan::tests::no_production_path_in_the_auditor_crates_seeds_a_transcript_from_wire_data`
        // — a gate that certifies the TCB has to be runnable INSIDE the TCB, and
        // `Transcript::new_from_label` plus most of the moved verifiers live
        // there now. The two subject sets partition the workspace, and
        // `the_scan_substrate_sees_every_source_file_in_the_workspace` is what
        // makes "partition" a checked word rather than a hopeful one.
        //
        // The scan comes from the substrate, so its FLOOR is structural (every
        // enumerated crate contributed a file, and the predicate is shown to
        // flag a synthetic offender) rather than a hand-written `files >= 50`
        // against a crate that cannot shrink.
        sc::assert_no_offence(
            "no prover-side production path seeds a transcript from wire data",
            &[sc::prover_crate()],
            sc::Half::Production,
            sc::Controls {
                must_flag: &["let mut t = Transcript::new_from_label(&decoded.label);"],
                must_pass: &["let mut t = Transcript::new(SOUND_INFERENCE_LABEL);"],
            },
            "a production path seeds a Fiat-Shamir transcript from a NON-'static label, i.e. \
             possibly from decoded wire data. That is the grinding handle \
             `SOUND_INFERENCE_LABEL` exists to close, and `Transcript::new`'s `&'static [u8]` \
             bound is the mechanism.",
            &|_, line| {
                let l = line.trim_start();
                !l.starts_with("//") && l.contains("new_from_label(")
            },
        );
    }
}

#[cfg(test)]
mod head_num_frac_gate {
    use super::*;
    use crate::resident::model::sound::tests as fxm;

    /// **`HeadSoftmax::num_frac` WAS A DUPLICATE, and this is the evidence that
    /// deleting it lost nothing.**
    ///
    /// The sweep classified it UNCHECKED-and-UNREAD. It was also, more simply,
    /// the SAME INTEGER as [`st::DeclaredFracs::num`]`[h]`: `statement_of` wrote
    /// `cap.attn_cap.heads[h].num_frac`, and
    /// `resident::model::sound::declared_layer_fracs` writes
    /// `ac.heads.iter().map(|h| h.num_frac)`. One expression, two fields, one of
    /// them read.
    ///
    /// Arm (1) pins the identity at its SOURCE, which is the durable form — the
    /// deleted field cannot be compared to anything any more, but the capture it
    /// came from can. Arm (2) shows the surviving copy is load-bearing, so this
    /// is a deletion of dead weight and not of a check.
    ///
    /// # MUTATION: arm (2) is a JOINT test, and this comment's first draft named
    /// # the wrong clause
    ///
    /// It said "the `attn.head.num` EQUALITY row is what refuses". Measured, on
    /// the L=1 2q/2kv fixture:
    ///
    /// ```text
    ///   M3  `if dc.num[h] != num_rec` -> `if false && ..`  (equality row deleted)  SURVIVES
    ///   M3b `led.push("attn.head.num", *num)` deleted       (ledger absorb gone)   SURVIVES
    ///   M3c both at once                                                           KILLED
    /// ```
    ///
    /// `declared.num[h]` is bound TWICE, independently, and neither mechanism is
    /// isolable by a statement-side tamper because each covers for the other:
    ///
    /// * the FS **ledger absorb** — the verifier builds `exponent_ledger_declared`
    ///   from the STATEMENT, so a moved exponent absorbs a different ledger and the
    ///   challenge stream diverges before the first sum-check;
    /// * the **equality row** — `num[h] == frac(V_g) + frac(Wo_h)`, recomputed from
    ///   the leaves.
    ///
    /// That is defence in depth rather than a redundant clause, and the row earns
    /// its place: `resident::model::sound::tampered_exponent_rejected` records that
    /// with the ledger removed, `attn.head.num ±1` was ACCEPTED. Isolating the row
    /// alone needs a prover that is SELF-CONSISTENTLY wrong — one whose own ledger
    /// absorbs the forged exponent — which this fixture cannot express. So this is
    /// honestly a test of the PAIR, and M3c is what shows it is not vacuous.
    ///
    /// None of that weakens the deletion this gate is about: whichever clause
    /// fires, it fires on `declared.num`, and `HeadSoftmax::num_frac` was read by
    /// neither.
    #[test]
    fn the_deleted_head_exponent_was_the_declared_one_and_the_declared_one_binds() {
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();

        // (1) THE IDENTITY, at the source both fields were filled from.
        for (l, cap) in out.caps.iter().enumerate() {
            let declared = crate::resident::model::sound::declared_layer_fracs(cap);
            let per_head: Vec<u32> = cap.attn_cap.heads.iter().map(|h| h.num_frac).collect();
            assert_eq!(
                declared.num, per_head,
                "layer {l}: `declared.num` and the per-head `num_frac` were never two \
                 facts. If they ever diverge, deleting the head copy stops being free \
                 and this gate is where you find out."
            );
        }

        // (2) THE SURVIVING COPY IS READ AND BINDING. `attn.head.num` is an
        // EQUALITY row of `validate_exponent_rows`
        // (`num[h] == frac(V_g) + frac(Wo_h)`), so moving it either way is
        // refused — which is exactly what the deleted copy did NOT do.
        let stmt = fx.statement(&out);
        assert!(verify_sound_inference(&stmt, &out.proof), "control");
        for delta in [1i64, -1] {
            for h in 0..stmt.layers[0].declared.num.len() {
                let mut m = stmt.clone();
                let v = &mut m.layers[0].declared.num[h];
                *v = (*v as i64 + delta) as u32;
                assert!(
                    !verify_sound_inference(&m, &out.proof),
                    "declared.num[{h}] {delta:+} was ACCEPTED; the per-head numerator \
                     exponent the verifier actually reads must be bound"
                );
            }
        }
    }
}

#[cfg(test)]
mod head_row_scale_gate {
    use super::*;
    use crate::resident::model::sound::tests as fxm;

    /// **FINDING #4, the half that WAS cheap.** `attn_r` and `mlp_rf` have been
    /// screened by `row_scales_are_positive_dyadics` since the `f3b33f0`
    /// free-diagonal fix. `final_rf` — the HEAD's row scale — had no screen
    /// anywhere, only the Fiat-Shamir absorb.
    ///
    /// EXECUTED BEFORE (L=1 2q/2kv fixture, 2026-08-04):
    ///
    /// ```text
    ///   head final_rf[0] = zero:     prover self-check true | boundary verify TRUE
    ///   head final_rf[0] = negative: prover self-check true | boundary verify TRUE
    /// ```
    ///
    /// A zero head row scale deletes the whole final normalization for that
    /// sequence position and forces every logit in it to zero — i.e. it picks that
    /// row's argmax. It verified because `rf` is a public parameter BOTH sides
    /// rebuild the row-weight operand from: prover and verifier are wrong
    /// together, consistently, and Fiat-Shamir binds them to the same lie.
    ///
    /// This gate is the refusal. It is NOT a certificate: nothing here says
    /// `r = 1/sqrt(mean x^2)`, and `SOUNDNESS.md` (2026-08-04) prices the
    /// reduction that would. `crate::rowscale_certify` now BUILDS that
    /// reduction; it is not wired to this site.
    ///
    /// # RE-CHECKED BY EXECUTION 2026-08-05 — and there is no path asymmetry
    ///
    /// The 2026-08-05 statement sweep re-listed `final_rf` as ABSORBED-ONLY and
    /// asked whether the BOUNDARY path lacks a screen the in-process path has.
    /// It does not, and the reason is that there is only one body: both
    /// `resident::model::sound::verify_model_sound` (in process, prover handles)
    /// and [`verify_sound_inference`] (out of process, plain data) reach
    /// `verify_model_sound_views`, which calls
    /// `resident::head::sound::verify_resident_head_sound`, which runs the screen.
    /// Arguing that from the call graph is not the same as measuring it, so the
    /// loop below now asserts BOTH verdicts: `out.verified` is the in-process
    /// answer and `verify_sound_inference` is the auditor's, and a degenerate
    /// scale must be refused by each.
    ///
    /// # MUTATION
    ///
    /// ```text
    ///   M4  the `row_scales_are_positive_dyadics(rf)` call in
    ///       `verify_resident_head_sound` DELETED                       KILLED (both tests)
    ///   M5  the call KEPT at the same site but made toothless
    ///       (`!(!rf.is_empty()) && screen(rf)`)                        KILLED (this test;
    ///                                                                  the scan is GREEN,
    ///                                                                  as a structural
    ///                                                                  backstop should be)
    /// ```
    ///
    /// The in-process arm (`!out.verified`) is **GREEN by construction** and says
    /// so here rather than pretending otherwise: today there is exactly one body,
    /// so no mutation can make the two paths disagree without deleting the screen
    /// from both. It is a REGRESSION DETECTOR for the split that
    /// `TCB_SPLIT_MAP.md` plans, not an independent clause — which is precisely
    /// the case `GATE_DISCIPLINE.md` §9 says to keep and label.
    #[test]
    fn a_degenerate_head_row_scale_is_refused() {
        let s = 1usize << 2;

        // CONTROL: the honest all-ones head scale verifies, on BOTH paths.
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        assert!(out.verified, "control: in process");
        assert!(verify_sound_inference(&fx.statement(&out), &out.proof), "control: boundary");

        for (tag, r0) in [("zero", B::from(0u64)), ("negative", -B::from(2u64))] {
            let mut rf = vec![B::from(1u64); s];
            rf[0] = r0;
            let fx = fxm::sound_fx_inputs().with_head_rf(rf);
            let out = fx.prove();
            // The PROVER's CHAIN is self-consistent — that is the point; the
            // forgery is not a broken chain, it is a different (wrong)
            // normalization that both sides agree on. What refuses it is the
            // screen, and `out.verified` is the in-process verifier's verdict, so
            // it must be `false` too.
            assert!(
                !out.verified,
                "a {tag} head row scale was ACCEPTED IN PROCESS. The screen lives in \
                 `verify_resident_head_sound`, the one body both entry points share, \
                 so a boundary-only refusal would mean the two paths had drifted."
            );
            assert!(
                !verify_sound_inference(&fx.statement(&out), &out.proof),
                "a {tag} head row scale was ACCEPTED at the boundary. It deletes the \
                 final normalization for that row and zeroes its logits; \
                 `attn_r`/`mlp_rf` have refused this since f3b33f0 and `final_rf` did \
                 not (VERIFIER_BOUNDARY.md finding #4)."
            );
        }
    }

    /// **THE SAME HOLE, ONE HALF DOWN.** `mlp_rf` was the site the sibling grep
    /// missed in 2026-08-04: the comment in
    /// `the_head_row_scale_screen_has_exactly_one_call_site` asserted the
    /// attention half's `public_params_match_specs` covered it "through the MLP
    /// half's own use of it", and it did not — `attn_r` and `mlp_rf` are different
    /// vectors and `verify_mlp_half_sound_general` passed `rf` straight to
    /// `reduce::verify_rowscale_reduce`, which checks LENGTH and absorbs and
    /// nothing else.
    ///
    /// A zero `mlp_rf[i]` zeroes `normed` for token row `i`, so that row's `gate`,
    /// `up`, `silu`, `h` and the whole MLP contribution to `x3` vanish: the layer's
    /// MLP is deleted for that token. A negative entry sign-flips it. Both chains
    /// are internally CONSISTENT — prover and verifier rebuild the same wrong
    /// row-weight operand from the same public vector — which is exactly why the
    /// FS absorb does not help and only a screen refuses.
    ///
    /// Written as a gate rather than a note because a fix with no test that fails
    /// without it is how the head's half of this hole survived to be found twice.
    /// Verified by DELETING the new screen: both arms accept, on both paths.
    #[test]
    fn a_degenerate_mlp_row_scale_is_refused() {
        let s = 1usize << 2;

        // CONTROL: the honest all-ones MLP scale verifies, on BOTH paths. Also
        // proves the fixture's new `with_mlp_rf` seam is transparent when unused.
        let fx = fxm::sound_fx_inputs();
        let out = fx.prove();
        assert!(out.verified, "control: in process");
        assert!(verify_sound_inference(&fx.statement(&out), &out.proof), "control: boundary");

        for (tag, r0) in [("zero", B::from(0u64)), ("negative", -B::from(2u64))] {
            let mut rf = vec![B::from(1u64); s];
            rf[0] = r0;
            // ONLY `mlp_rf` moves. `attn_r` stays honest so the attention half's
            // screen cannot be what refuses — the refusal has to come from the MLP
            // half's own.
            let fx = fxm::sound_fx_inputs().with_mlp_rf(rf);
            let out = fx.prove();
            assert!(
                !out.verified,
                "a {tag} MLP row scale was ACCEPTED IN PROCESS. The screen lives at the \
                 top of `verify_mlp_half_sound_general`, the one body both entry points \
                 share, so a boundary-only refusal would mean the two paths had drifted."
            );
            assert!(
                !verify_sound_inference(&fx.statement(&out), &out.proof),
                "a {tag} MLP row scale was ACCEPTED at the boundary. It deletes (or \
                 sign-flips) this layer's MLP for that token row; `attn_r` has refused \
                 this since f3b33f0 and `final_rf` since 2026-08-04, and `mlp_rf` was \
                 the third site nobody screened."
            );
        }
    }

    /// **THE SCREEN IS ONE BODY, NOT TWO.** The `fix-one-grep-for-siblings` law:
    /// four parallel families per argument, and a fix that lands in one of them
    /// has survived in a twin four times. Here the property is that there is no
    /// twin to miss — `verify_resident_head_sound` is the only place the head's
    /// row scale is screened, and both entry points route through it.
    ///
    /// Asserted as a source scan rather than a comment because the failure mode
    /// is a future refactor that inlines the head verify into
    /// `verify_sound_inference` "to avoid a dependency", which is precisely how
    /// `final_rf` came to be the one unscreened site in the first place.
    #[test]
    fn the_head_row_scale_screen_has_exactly_one_call_site() {
        // BOTH CRATES' SOURCES. This gate went RED the moment
        // `public_params_match_specs` crossed into `zkml-reduction` — its
        // `sites.len() == 2` floor caught the loss loudly, which is exactly the
        // clause TCB_SPLIT_MAP.md §9.4 says a source-text gate needs. Re-pointed
        // rather than relaxed: the screen is still one body per half, it just
        // lives in the auditor's crate now.
        use zkml_reduction::tcb_scan as sc;
        // EVERY WORKSPACE CRATE, from the manifest. The previous form named two
        // directories and read them with a NON-recursive `read_dir`; this gate
        // survived the last move only because its `== 2` was a hard equality.
        // The hard equality stays — it is the one floor design in the repo that
        // has already caught a real loss — and the enumeration it counts over is
        // now the substrate's.
        let mut sites: Vec<String> = sc::scan_crate_sources(
            "the head row-scale screen's call sites",
            &sc::workspace_crates(),
            sc::Half::Production,
            sc::Controls {
                must_flag: &["    row_scales_are_positive_dyadics(&heads);"],
                must_pass: &[
                    "pub fn row_scales_are_positive_dyadics(h: &[Head]) -> bool {",
                    "/// row_scales_are_positive_dyadics( in prose",
                ],
            },
            &|_, line| {
                let l = line.trim_start();
                !l.starts_with("//")
                    && l.contains("row_scales_are_positive_dyadics(")
                    && !l.contains("pub fn ")
            },
        )
        .into_iter()
        .map(|h| format!("{}:{}", h.file.display(), h.line))
        .collect();
        sites.sort();
        // THREE production callers — one per row-scale vector, because there are
        // three vectors and each is screened where it is consumed:
        //
        //   attn_r    `resident::attn::sound::public_params_match_specs`
        //   mlp_rf    `resident::mlp::sound::verify_mlp_half_sound_general`
        //   final_rf  `resident::head::sound::verify_resident_head_sound`
        //
        // This comment used to claim two callers sufficed because the attention
        // half's screen covered `mlp_rf` "through the MLP half's own use of it".
        // That was FALSE and it was the defect's cover story: `attn_r` and
        // `mlp_rf` are DIFFERENT vectors, `public_params_match_specs` only ever
        // saw `pubp.attn_r`, and the MLP half passed `rf` straight to
        // `verify_rowscale_reduce`, which checks length and absorbs and nothing
        // else. A zero `mlp_rf` entry deleted that layer's MLP for that token row
        // and verified. Closed 2026-08-22; the gate below is what makes the third
        // site's loss loud.
        // SIX: the 3 above plus the v4 screens (v4port, v4v, skel::v4).
        assert_eq!(
            sites.len(),
            6,
            "the set of row-scale screen call sites changed: {sites:?}. Adding one is \
             fine; LOSING one means a row-scale site went back to being unscreened."
        );
        for named in [
            "resident/head/sound.rs",
            "resident/attn/sound.rs",
            "resident/mlp/sound.rs",
            "skel/v4port.rs",
            "skel/v4v.rs",
            "src/skel/v4.rs",
        ] {
            assert!(
                sites.iter().filter(|s| s.contains(named)).count() == 1,
                "the named row-scale screen site {named} must appear exactly once: {sites:?}"
            );
        }
        assert!(
            sites.iter().any(|s| s.contains("resident/head/sound.rs")),
            "the HEAD's screen is gone: {sites:?}. That is finding #4's cheap half, and \
             a zero head row scale verified end to end before it existed."
        );
        assert!(
            sites.iter().any(|s| s.contains("resident/attn/sound.rs")),
            "the attention half's screen is gone: {sites:?}"
        );
        assert!(
            sites.iter().any(|s| s.contains("resident/mlp/sound.rs")),
            "the MLP half's screen is gone: {sites:?}. `mlp_rf` is NOT covered by the \
             attention half — different vector, different verifier — and unscreened it \
             lets a zero entry delete that layer's MLP for a token row."
        );
    }
}

/// **THE f64 TRANSCENDENTAL CENSUS.** `PCS_POSEIDON_SPIKE` §1.4 costed the
/// verifier's soft-float work at 1 613 824 core transcendental calls per verify
/// at L=16/S=4096, 97.5 % of it RoPE, and claimed 9× of it was pure redundancy.
/// That number was structural. This module MEASURES the calls on the real
/// out-of-process verify path (`verifier_boundary::verify_sound_inference`) with
/// counters at the transcendental and Ligero-leaf sites, and pins the closed form
/// the extrapolation to the operating point rests on.
///
/// # `#[ignore]`, and why the GATES are elsewhere
///
/// `profile::hist` is a PROCESS-GLOBAL registry behind a PROCESS-GLOBAL enable
/// flag, and a parallel test binary has other threads emitting into the same
/// labels and other tests calling `set_enabled(false)`. This is a MEASUREMENT —
/// it is what produced the before/after numbers in the commit message — and it
/// must be run alone:
///
/// ```text
///   ZKML_PROFILE=1 cargo test -p zkml-proto --lib f64_census \
///       -- --ignored --test-threads=1 --nocapture
/// ```
///
/// The REGRESSION GATES for the same property are parallel-safe and run in the
/// suite: `zkml_reduction::rope::tests::one_sweep_costs_one_cos_and_one_sin_per_grid_point`
/// and `::the_memo_sweeps_at_most_once_per_config`, on thread-local counters.
#[cfg(test)]
pub mod f64_census {
    use super::*;
    use crate::resident::model::sound::tests as fxm;
    use std::collections::BTreeMap;

    /// `label -> total work-units` for the redundancy counters: the four `f64.*`
    /// transcendental sites, plus `hash_col.elems` — one element hashed used to
    /// be one heap allocation inside the Ligero leaf, so that count IS the
    /// allocation count the stack buffer deleted.
    pub fn snap() -> BTreeMap<&'static str, u128> {
        let mut m = BTreeMap::new();
        for (l, _, _, w) in crate::profile::hist_snapshot() {
            if l.starts_with("f64.") || l.starts_with("hash_col.") {
                *m.entry(l).or_insert(0u128) += w;
            }
        }
        m
    }

    fn delta(a: &BTreeMap<&'static str, u128>, b: &BTreeMap<&'static str, u128>) -> BTreeMap<&'static str, u128> {
        b.iter().map(|(k, v)| (*k, v - a.get(k).copied().unwrap_or(0))).collect()
    }

    /// The census, at three depths so the layer-dependence is measured and not
    /// assumed, and so the extrapolation to L=16/S=4096 is arithmetic on a
    /// MEASURED law rather than a second structural guess.
    #[test]
    #[ignore = "process-global counters: run alone with ZKML_PROFILE=1 --test-threads=1"]
    fn f64_census_verify_path() {
        crate::profile::set_enabled(true);
        for n_layers in [1usize, 2, 4] {
            let fx = fxm::sound_fx_inputs().with_layers(n_layers);
            let out = fx.prove();
            let stmt = fx.statement(&out);
            // THE COLD NUMBER. `fx.prove()` warmed the RoPE memo from the PROVER
            // side and an out-of-process auditor gets no such head start — it pays
            // one sweep on its first verify. Clearing here makes the measured
            // delta the AUDITOR's, and comparable to the pre-memo state, which had
            // no cache and paid three sweeps on every verify.
            zkml_reduction::rope::clear_spec_memo_for_census();
            let a = snap();
            let r0 = zkml_reduction::rope::census::snapshot();
            assert!(verify_sound_inference(&stmt, &out.proof), "L={n_layers}: honest proof must verify");
            let (powf, cos, sin, sweeps) = zkml_reduction::rope::census::since(r0);
            let d = delta(&a, &snap());
            let exp = d.get("f64.exp").copied().unwrap_or(0);
            let core = powf as u128 + cos as u128 + sin as u128 + exp;
            let (s, dh) = (1u128 << fx.dims.n_s_vars, 1u128 << fx.dims.n_dim_vars);
            println!(
                "[F64-CENSUS] L={n_layers} S={s} d_head={dh} core={core} \
                 rope(sweeps={sweeps} powf={powf} cos={cos} sin={sin}) {d:?}"
            );
            // THE LAW. ONE sweep of the (S × d_head/2) grid per verify:
            // `d_head/2` `powf` (hoisted out of the position loop), one `cos` and
            // one `sin` per grid point. It was THREE sweeps with the `powf` inside
            // the loop and the `sin` evaluated twice —
            //
            //     powf 3·S·d_head/2   cos 3·S·d_head/2   sin 6·S·d_head/2
            //
            // i.e. 12·S·d_head/2 against today's 2·S·d_head/2 + d_head/2.
            // LAYER-INDEPENDENT on both sides: the tables are a block constant,
            // and any future per-layer rebuild fails the L=4 arm here.
            let i = (s * dh / 2) as u64;
            assert_eq!(sweeps, 1, "L={n_layers}: the verify path swept the RoPE grid {sweeps} times");
            assert_eq!(powf, (dh / 2) as u64, "L={n_layers}: inv_freq is back inside the position loop");
            assert_eq!((cos, sin), (i, i), "L={n_layers}: cos/sin per grid point");
        }
        crate::profile::set_enabled(false);
    }
}
