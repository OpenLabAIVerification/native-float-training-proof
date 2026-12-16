//! **The auditor's half of the boundary: the entry point, and the decoders it is
//! built from.**
//!
//! `zkml-verifier` owns the STATEMENT type. `zkml_proto::verifier_boundary` owns
//! the PROVER's lift (`statement_of` and the `fe` / `rope_statement` /
//! `declared_out` / `leaves_out` encoders — every one of them reads a live
//! `LigeroProverState` or a `LayerCapture`, so none can be here). This module is
//! the other direction: wire integers in, a reduction verdict out.
//!
//! TCB_SPLIT_MAP.md §7.5 predicted this shape and §9.7 restated it: `statement_of`
//! does not follow `verify_sound_inference`, so `verifier_boundary` is a two-way
//! SPLIT rather than a move. It is split against
//! `resident::model::sound::verify_model_sound_views` — the one entry point that
//! takes no prover handle.
//!
//! # What being here means
//!
//! [`verify_sound_inference`] no longer links `zkml-proto`. Neither does
//! `zkml_verify_file`, which is now a binary of this crate. That is the property
//! `archive:verifier-boundary` §6.2 listed as a "CODE-ORGANISATION residual" — the
//! auditor's binary containing prover code it never runs — and it is gone.
//!
//! # Visibility, named
//!
//! The five DECODERS (`un_fe`, `un_fe2`, `un_fev`, `un_rope`,
//! `silu_table_of_format`) are `pub` where they were private in the single-crate
//! file, because the round-trip gates that keep them honest test them against
//! the ENCODERS, which are the prover's and stayed there. They are the auditor's
//! statement-decoding surface, they read only wire integers, and none of them
//! accepts or rejects anything. `declared_in` and `leaves_in` have no caller
//! outside this module and stay private.

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::lookup::Table;
use crate::resident::attn::sound::AttnHalfDims;
use crate::resident::layer_sound::LayerDims;
use crate::resident::model::sound::{
    AttnConstantsRef, DeclaredLayerFracs, LayerLeafFracs, LayerVerifyView, ModelSoundProof,
};
use crate::resident::head::sound::HeadDims;
use crate::rope::{RopeConfig, RopeTableFormat};
use crate::transcript::Transcript;

use zkml_verifier::sound_inference as st;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub fn un_fe(v: st::Fe) -> B {
    B::from(v)
}
pub fn un_fe2(v: st::Fe2) -> E {
    crate::goldilocks::ext_from_coords(v.map(un_fe))
}
pub fn un_fev(v: &[st::Fe]) -> Vec<B> {
    v.iter().map(|x| un_fe(*x)).collect()
}

pub fn un_rope(s: &st::RopeStatement) -> RopeConfig {
    RopeConfig {
        n_seq_vars: s.n_seq_vars,
        n_dim_vars: s.n_dim_vars,
        q_base: s.q_base,
        theta_base: s.theta_base,
        llama3_scaling: s.llama3_scaling.map(
            |(factor, low_freq_factor, high_freq_factor, original_max_position)| {
                crate::rope::Llama3RopeScaling {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position,
                }
            },
        ),
        table_format: match s.table_format {
            1 => RopeTableFormat::Bf16,
            2 => RopeTableFormat::Fp8Cr,
            3 => RopeTableFormat::Bf16Cr,
            _ => RopeTableFormat::Fp8,
        },
    }
}

fn declared_in(d: &st::DeclaredFracs) -> DeclaredLayerFracs {
    DeclaredLayerFracs {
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

/// `silu` is NOT read from the statement: it is the leaf exponent of the table
/// the verifier just DERIVED, so it is a function of `silu_format` and nothing
/// else. Carrying it would have handed a forger the one exponent that reaches
/// `mlp.h` — a row `validate_exponent_rows` discharges as a BOUND, not an
/// equality (`resident/model/sound.rs`'s ledger), so slack in it is slack in the
/// proof.
fn leaves_in(l: &st::LeafFracs, silu_frac: u32) -> LayerLeafFracs {
    LayerLeafFracs {
        wq: l.wq.clone(),
        wo: l.wo.clone(),
        wk: l.wk.clone(),
        wv: l.wv.clone(),
        gate: l.gate,
        up: l.up,
        down: l.down,
        silu: silu_frac,
    }
}

/// **THE DERIVATION.** The 256-entry public SiLU table named by a one-byte
/// statement field, recomputed from the mathematical definition
/// (`T::quantize(silu(fp8_of_rank(i)))`) rather than read out of the prover's
/// file. `None` for an unknown discriminant — see
/// `SoundInferenceStatement::shape_ok`, which refuses one before this is reached.
pub fn silu_table_of_format(format: u8) -> Option<Vec<B>> {
    match format {
        st::SILU_FORMAT_FP8 => Some(crate::resident::mlp::sound::silu_public_table::<crate::fp8::Fp8>()),
        st::SILU_FORMAT_BF16 => Some(crate::resident::mlp::sound::silu_public_table::<crate::bf16::Bf16>()),
        _ => None,
    }
}

/// **The auditor entry point for the sound resident inference path.**
///
/// Takes a statement that provably contains no prover handle, plus the proof, and
/// nothing else. It builds its own transcript from the statement's label, derives
/// every public constant it can, and runs the same reduction the in-process
/// verifier runs.
///
/// Returns `false` on any structural refusal (shape, arity) as well as on any
/// arithmetic refusal — the same total-predicate contract as
/// `resident::model::sound::verify_model_sound`.
pub fn verify_sound_inference(
    stmt: &st::SoundInferenceStatement,
    proof: &ModelSoundProof,
) -> bool {
    verify_sound_inference_fs(stmt, proof).0
}

/// [`verify_sound_inference`], plus THE AUDITOR'S OWN FIAT–SHAMIR FINGERPRINT.
///
/// The second element is [`Transcript::digest`] of the transcript THIS function
/// built and walked. It exists so the FS golden gate
/// (`resident::model::sound::tests::fs_transcript_fingerprint_golden`) can assert
/// that the record the OUT-OF-PROCESS auditor computes is byte-identical to the
/// in-process one, instead of only asserting that it comes back `true`. A `bool`
/// says the auditor accepted; this says it accepted *the same protocol run*.
///
/// On a structural refusal the transcript never gets past its seed, so the
/// digest is a placeholder — it is meaningful only when the verdict is `true`.
pub fn verify_sound_inference_fs(
    stmt: &st::SoundInferenceStatement,
    proof: &ModelSoundProof,
) -> (bool, [u8; 32]) {
    verify_sound_inference_fs_sv(stmt, None, proof)
}

/// [`verify_sound_inference_fs`] at a statement version (spec v1.3 S-V): `sv`
/// is the auditor's `SB13` (`None` = version 2), never read from the proof.
pub fn verify_sound_inference_fs_sv(
    stmt: &st::SoundInferenceStatement,
    sv: Option<&crate::stmt_v13::StatementBlock13>,
    proof: &ModelSoundProof,
) -> (bool, [u8; 32]) {
    verify_sound_inference_layers(
        stmt,
        sv,
        proof,
        &crate::resident::model::sound::LayerSource::Resident(&proof.layers),
    )
}

/// E-19: at version 4 the SiLU fields of the in-file statement are refused by
/// name unless they are the fixed values; versions below 4 are untouched.
fn silu_fields_refused(stmt_version: u8, stmt: &st::SoundInferenceStatement) -> bool {
    if zkml_verifier::fasr_next::base_version(stmt_version) < 4 {
        return false;
    }
    match crate::skel::v4v::refuse_v4_silu_fields(stmt) {
        Ok(()) => false,
        Err(r) => {
            eprintln!("{}", r.line());
            true
        }
    }
}

/// A `pcs_queries` the statement version does not fix is refused by name.
fn pcs_queries_refused(stmt_version: u8, stmt: &st::SoundInferenceStatement) -> bool {
    match st::pcs_queries_ok_at(stmt_version, stmt.pcs_queries) {
        Ok(()) => false,
        Err(why) => {
            eprintln!("REFUSED {why} (pcs_queries {})", stmt.pcs_queries);
            true
        }
    }
}

/// **THE STREAMING AUDITOR ENTRY POINT.** [`verify_sound_inference_fs`] with the
/// layer proofs fetched one at a time instead of held.
///
/// Same reduction, same transcript, same verdict — the ONLY difference is when
/// the layer bytes are read. `proof.layers` is not touched (the streamed reader
/// leaves it empty); `layers.len()` is what the arity clause checks. Pair it with
/// [`crate::proof_wire::open_proof_file`], whose `StreamedProof::layer` is the
/// intended `fetch`.
///
/// Cost of the trade, so nobody has to discover it: each layer is DECODED TWICE —
/// once by the reader's scan (layers carry no length prefix and the row-scale tail
/// is written after them, so the walk has to parse every layer to reach it) and
/// once by the reduction loop. `validate_exponent_rows` used to be a third pass;
/// it now reads `LayerExpProbe`s the scan took, which is ~100 bytes a layer.
///
/// TWO is the floor for THIS protocol, and not because of the wire layout. The
/// exponent ledger is ABSORBED before the head (`verify_model_sound_views`), the
/// head precedes the layer reduction, and the ledger's validation needs every
/// layer's probe — so a full pass over the layers must complete before any
/// reduction work can start, whatever order the parts are written in. Moving the
/// row-scale tail ahead of the layers would remove a REASON for the scan without
/// removing the scan.
pub fn verify_sound_inference_streamed(
    stmt: &st::SoundInferenceStatement,
    proof: &ModelSoundProof,
    layers: &crate::resident::model::sound::LayerSource<'_>,
) -> bool {
    verify_sound_inference_layers(stmt, None, proof, layers).0
}

/// [`verify_sound_inference_streamed`] at a statement version (spec v1.3 S-V).
pub fn verify_sound_inference_streamed_sv(
    stmt: &st::SoundInferenceStatement,
    sv: Option<&crate::stmt_v13::StatementBlock13>,
    proof: &ModelSoundProof,
    layers: &crate::resident::model::sound::LayerSource<'_>,
) -> bool {
    verify_sound_inference_layers(stmt, sv, proof, layers).0
}

fn verify_sound_inference_layers(
    stmt: &st::SoundInferenceStatement,
    sv: Option<&crate::stmt_v13::StatementBlock13>,
    proof: &ModelSoundProof,
    layers: &crate::resident::model::sound::LayerSource<'_>,
) -> (bool, [u8; 32]) {
    // MUTATION: **GREEN**, and here is why — `GATE_DISCIPLINE.md` §1 and §9.
    //
    // `replace || with && in verify_sound_inference` SURVIVES the whole suite,
    // and it survives on purpose rather than for want of a gate. It was measured
    // twice: once as found, and once after adding both arity arms to
    // `resident::model::sound::tests::whole_model_rejects_tampered_logits_claim`
    // (a statement one layer SHORT of the proof, and one layer LONG). Those arms
    // pass — and the mutant still lives.
    //
    // The reason is that the arity clause is REDUNDANT WITH FIAT-SHAMIR. The
    // statement's per-layer Merkle roots seed the transcript
    // (`SoundInferenceStatement::roots`, "x0, the unembedding, then per layer
    // wq* wo* wk* wv* gate up down"), so a statement with a different layer count
    // absorbs a different root sequence, draws different challenges, and the
    // proof fails arithmetically. There is no input on which the two clauses
    // disagree about the ANSWER; they disagree only about how fast it comes back.
    //
    // Keep it anyway. It is a fail-fast that bounds the work an adversary can
    // make the verifier do before rejecting, and it is the backstop if the
    // transcript seeding ever stops covering every layer root — which is exactly
    // the "unreachable is not deletable" case (§9): the clause is dead against
    // today's transcript and load-bearing against a weakened one.
    //
    // Registered in MUTATION_LEDGER.md so `scripts/mutants.sh gate` does not
    // re-report it as an unexplained survivor.
    if silu_fields_refused(crate::skel::stmt_version(), stmt) {
        return (false, NO_FS_DIGEST);
    }
    let active_design = if crate::skel::v4drv::installed() {
        crate::skel::v4drv::with(|v| Ok(v.st.design)).unwrap_or(None)
    } else {
        Some(crate::skel::stages().design())
    };
    if !stmt.shape_ok_for_design(active_design) || layers.len() != stmt.layers.len() {
        return (false, NO_FS_DIGEST);
    }
    let no_argmax = zkml_verifier::sound_inference::design_has_bwd(active_design)
        && stmt.response.is_empty();
    struct NoArgmaxGuard {
        active: bool,
        prev: bool,
    }
    impl Drop for NoArgmaxGuard {
        fn drop(&mut self) {
            if self.active {
                crate::skel::v4drv::set_no_argmax(self.prev);
            }
        }
    }
    let _no_argmax_guard = if crate::skel::v4drv::installed() {
        let prev = crate::skel::v4drv::no_argmax();
        crate::skel::v4drv::set_no_argmax(no_argmax);
        NoArgmaxGuard { active: true, prev }
    } else {
        NoArgmaxGuard { active: false, prev: false }
    };
    if pcs_queries_refused(crate::skel::stmt_version(), stmt) {
        return (false, NO_FS_DIGEST);
    }
    let d = &stmt.dims;
    let adims = AttnHalfDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_dim_vars: d.n_dim_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
    };
    let ldims = LayerDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
    };
    let hdims = HeadDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_vocab_vars: d.n_vocab_vars,
    };
    let rope_cfg = un_rope(&stmt.rope);

    // --- DERIVED, not declared. The four public constants the capture used to
    // --- carry are recomputed here from `dims` and the RoPE statement.
    let c_scale = crate::resident::attn::sound::c_scale_spec(adims);
    let tables = crate::resident::attn::sound::wide_exp_tables_spec(adims);
    // MEMOISED: `validate_exponent_rows` derives the same tables from the same
    // `RopeConfig` to hold the capture's declared copy to a spec, and both used
    // to sweep `powf`/`cos`/`sin` over the whole (S × d_head/2) grid. See
    // `RopeConfig::spec` for why this is a memo and not a parameter.
    let rope_spec = rope_cfg.spec();
    let (rope_c, rope_s) = (&rope_spec.cos, &rope_spec.sin);

    // --- owned buffers the borrowed views point into ---
    let pcs = LigeroPcs { queries: stmt.pcs_queries };
    // **THE PAD IS DERIVED FROM THE STATEMENT, NOT FROM THIS PROCESS'S
    // ENVIRONMENT.** This is the whole of the wire half of the per-commitment
    // hiding change: `stmt.hiding` says which CLASSES hide, each commitment is
    // built with its own class's answer, and `LigeroPcs::verify_ext` turns that
    // bit into a width with the public `(n_vars, T)`. The auditor never reads
    // `ZKML_PCS_HIDE` — it no longer exists — and never reads a width off the
    // proof.
    //
    // `shape_ok` has already refused an undefined bit in the mask, and
    // `hiding_is_a_promise_here` refuses, per opening, a declared pad the shape
    // cannot actually deliver.
    let (hide_w, hide_x0) = (stmt.hiding.weights(), stmt.hiding.x0());
    let x0_c = LigeroCommitment::with_hiding(stmt.x0_root, hide_x0);
    let w_unemb_c = LigeroCommitment::with_hiding(stmt.w_unemb_root, hide_w);
    // THE TOKEN BINDING, lifted from wire integers. `shape_ok` has already
    // refused an id list of the wrong length, an id outside the vocabulary, and
    // an out-of-range `out_pos`/`out_token` — every one of which is an `assert!`
    // further down (`public_onehot_eval`) rather than a refusal.
    let w_embed_c = LigeroCommitment::with_hiding(stmt.w_embed_root, hide_w);
    // `None` is the PRIVATE-PROMPT arm, derived from the statement's own shape —
    // `shape_ok` has already refused it without `hiding.x0`. This is the only
    // place the arm is decided on the auditor's side; `ZKML_PRIVATE_PROMPT` is
    // the prover's knob and is not read here.
    let ids: Option<Vec<usize>> =
        stmt.token_ids.as_ref().map(|v| v.iter().map(|&i| i as usize).collect());
    // THE POSITION LIST IS DERIVED from `prompt_len` and the response length —
    // `shape_ok` has already refused a span that runs off the end of the
    // sequence, an empty response and a token past the vocabulary.
    let out_claim = crate::resident::head::sound::OutputClaim {
        prompt_len: stmt.prompt_len as usize,
        response: stmt.response.iter().map(|&t| t as usize).collect(),
        // THE EOS STOP RULE's public set. `shape_ok` has already refused a span
        // that ends early without it and an id past the vocabulary; the head
        // re-checks the rule in the body, and ABSORBS the set.
        eos_ids: stmt.eos_ids.iter().map(|&t| t as usize).collect(),
    };
    let tok = crate::resident::model::sound::TokenBinding {
        w_embed_c: &w_embed_c,
        w_unemb_frac: stmt.w_unemb_frac,
        ids: ids.as_deref(),
        out: &out_claim,
    };
    // NO ROW SCALES HERE. `BREAK3_RIDERS.md` §2.7 moved `final_rf` / `attn_r` /
    // `mlp_rf` out of `SoundInferenceStatement` and into `ModelSoundProof`, so
    // `verify_model_sound_views` reads them off the proof it was already handed.
    // Transcript-neutral: the same vectors reach the same `absorb_row_scales`
    // calls at the same points in the stream.
    // --- DERIVED, not declared: the public SiLU tables and their leaf exponent.
    let Some(silu_tables) = stmt
        .layers
        .iter()
        .map(|l| silu_table_of_format(l.silu_format))
        .collect::<Option<Vec<Vec<B>>>>()
    else {
        return (false, NO_FS_DIGEST);
    };
    let leaves: Vec<LayerLeafFracs> = stmt
        .layers
        .iter()
        .zip(&silu_tables)
        .map(|(l, tbl)| {
            leaves_in(
                &l.leaves,
                crate::scale::leaf_frac(tbl)
                    .expect("the public SiLU table is a bounded dyadic leaf by construction")
                    .get(),
            )
        })
        .collect();
    let mlp_tables: Vec<Table<B>> = stmt
        .layers
        .iter()
        .map(|l| Table {
            inputs: un_fev(&l.mlp_table_inputs),
            outputs: un_fev(&l.mlp_table_outputs),
        })
        .collect();
    let roots: Vec<(Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>, LigeroCommitment, LigeroCommitment, LigeroCommitment)> =
        stmt.layers
            .iter()
            .map(|l| {
                let c = |r: &Vec<[u8; 32]>| -> Vec<LigeroCommitment> {
                    r.iter().map(|root| LigeroCommitment::with_hiding(*root, hide_w)).collect()
                };
                (
                    c(&l.roots.wq),
                    c(&l.roots.wo),
                    c(&l.roots.wk),
                    c(&l.roots.wv),
                    LigeroCommitment::with_hiding(l.roots.gate, hide_w),
                    LigeroCommitment::with_hiding(l.roots.up, hide_w),
                    LigeroCommitment::with_hiding(l.roots.down, hide_w),
                )
            })
            .collect();

    // --- the SiLU spec, rebuilt from a DEFINITION instead of arriving as a
    // --- closure OR as an array.
    //
    // Two eliminations, in two steps. (1) The `&dyn Fn(B) -> B` went: a function
    // pointer has no wire representation, so the boundary carries the public
    // binning exponents the closure closed over and reconstructs it here. (2) The
    // 256-entry array went too (2026-08-04): in process the array came from the
    // CALLER, which is the whole A5 defence — but out of process there is no
    // caller, so the array and `mlp_table_*` arrived in the same file and
    // `check_table_spec` held one to the other. `silu_tables[l]` above is now
    // recomputed from `silu_format`, so the spec the gather table is held to is a
    // DEFINITION.
    let silu_owned: Vec<_> = stmt
        .layers
        .iter()
        .zip(&silu_tables)
        .map(|(l, tbl)| {
            crate::resident::mlp::sound::silu_spec_of(
                tbl,
                crate::resident::mlp::sound::SiluIndexSpec {
                    gate_frac: l.silu_index.gate_frac,
                    gate_shift: l.silu_index.gate_shift,
                },
            )
        })
        .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();

    let views: Vec<LayerVerifyView<'_>> = stmt
        .layers
        .iter()
        .zip(&roots)
        .zip(&mlp_tables)
        .map(|((l, (wq, wo, wk, wv, gate, up, down)), table)| LayerVerifyView {
            wq,
            wo,
            wk,
            wv,
            gate,
            up,
            down,
            declared: declared_in(&l.declared),
            constants: AttnConstantsRef {
                c_scale,
                rope_c,
                rope_s,
                tables: &tables,
            },
            table,
        })
        .collect();

    // **THE SEED IS A PROTOCOL CONSTANT, NOT A STATEMENT FIELD.** This line used
    // to read `Transcript::new_from_label(&stmt.transcript_label)`, which handed
    // the prover a free re-randomisation of every challenge in the proof (the
    // grinding measurement is in `SOUND_INFERENCE_LABEL`'s docs). It is a `new`
    // rather than a `new_from_label` on purpose: the `&'static [u8]` bound is
    // what makes "no wire byte reaches a transcript seed" a TYPE property.
    // LR-1 (spec v1.3.1 10.16): plaintext logit rows under hiding WEIGHTS, by name.
    // Training no-argmax omits logit rows altogether; refuse any logit payload.
    let lr1 = if no_argmax {
        proof.head.logit_rows.is_empty() && proof.head.logit_rows_c.is_none()
    } else {
        lr1_ok(stmt.hiding.weights(), proof.head.logit_rows_c.is_some())
    };
    if !lr1 {
        eprintln!("REFUSED LR-1: plaintext logit rows while the statement hides the weights");
        return (false, NO_FS_DIGEST);
    }
    // STATEMENT VERSION (spec v1.3 S-V): screened before the transcript exists.
    let sb13 = match crate::stmt_v13::screen(sv, &stmt.rope, &rope_cfg, &rope_spec, &silu_tables) {
        Ok(b) => b,
        Err(why) => {
            eprintln!("statement version: {why}");
            return (false, NO_FS_DIGEST);
        }
    };
    if sb13.is_some() != crate::stmt_v13::port_stmt_v3() {
        eprintln!("statement version: SB13 and the process fp8 grid disagree");
        return (false, NO_FS_DIGEST);
    }
    if let Some(why) = crate::stmt_v13::design_l_refusal(sb13.is_some()) {
        eprintln!("{why}");
        return (false, NO_FS_DIGEST);
    }
    let mut t = Transcript::new(st::SOUND_INFERENCE_LABEL);
    // Version 4: the first event is `SB14`, from the version-4 verifier.
    if crate::skel::v4port::active() {
        if crate::skel::v4drv::absorb_sb14(&mut t).is_none() {
            return (false, NO_FS_DIGEST);
        }
    } else {
        crate::stmt_v13::absorb_first(&mut t, sb13.as_deref());
    }
    let ok = crate::resident::model::sound::verify_model_sound_views(
        &pcs,
        &x0_c,
        stmt.x0_frac,
        &w_unemb_c,
        tok,
        &views,
        adims,
        ldims,
        hdims,
        un_fe2(stmt.logits_value),
        &mut t,
        proof,
        layers,
        &silu_specs,
        &leaves,
        &rope_cfg,
        stmt.hiding.activations(),
    );
    // READ-ONLY (`digest` clones the state), and taken AFTER the verdict, so it
    // cannot perturb a single challenge — `transcript::tests::
    // the_fs_digest_does_not_perturb_the_transcript`.
    (ok, t.digest())
}

/// Rule LR-1 (spec v1.3.1 10.16): with hiding weights the committed logit-row
/// arm is mandatory; with weights in clear either arm is the statement's.
pub fn lr1_ok(weights_hide: bool, committed_rows: bool) -> bool {
    !weights_hide || committed_rows
}

/// The digest [`verify_sound_inference_fs`] returns when it refused STRUCTURALLY,
/// before a transcript existed. Not a digest of anything; never assert on it.
const NO_FS_DIGEST: [u8; 32] = [0u8; 32];

#[cfg(test)]
mod pcs_queries_gate {
    use super::*;

    #[test]
    fn a_forged_pcs_queries_header_is_refused_at_version_4_and_the_gate_is_wired() {
        let mut s = statement_for_test();
        assert!(!pcs_queries_refused(4, &s), "the fixed value passes");
        let mut n = 0;
        for k in 0..8 {
            s.pcs_queries = st::MIN_PCS_QUERIES ^ (1usize << k);
            assert!(pcs_queries_refused(4, &s), "bit {k} flipped must be refused");
            assert_eq!(st::pcs_queries_ok_at(4, s.pcs_queries), Err(st::NAME_PCS_QUERIES_V4));
            n += 1;
        }
        assert_eq!(n, 8, "the loop ran");
        // the gate sits in the single verify body, fed by the adopted version
        let src = include_str!("verifier_boundary.rs");
        let body = src.split("\nfn verify_sound_inference_layers(").nth(1).expect("body");
        let body = body.split("#[cfg(test)]").next().unwrap();
        assert!(body.contains("pcs_queries_refused(crate::skel::stmt_version(), stmt)"));
    }
    #[test]
    fn a_flipped_pcs_queries_wire_byte_is_refused_by_name_at_version_4() {
        let wire = statement_for_test().to_bytes();
        let honest = st::SoundInferenceStatement::from_bytes(&wire).expect("honest wire");
        assert_eq!(honest, statement_for_test(), "the wire round-trips");
        assert!(!pcs_queries_refused(4, &honest), "the fixed value passes");
        // the u64 at the head of the statement wire: file offsets 20 to 27
        for k in 0..8 {
            let mut b = wire.clone();
            b[k] ^= 1;
            let s = st::SoundInferenceStatement::from_bytes(&b).expect("a flip decodes");
            assert_ne!(s.pcs_queries, honest.pcs_queries, "byte {k} moved the value");
            assert!(pcs_queries_refused(4, &s), "byte {k} flipped must be refused");
            assert_eq!(st::pcs_queries_ok_at(4, s.pcs_queries), Err(st::NAME_PCS_QUERIES_V4));
        }
    }
    /// T-E19-3b and T-E19-10 (entry (ii)): the SiLU refusal is the first
    /// statement of the shared body, fed by the adopted version, and a version
    /// below 4 passes it with the version-3 data.
    #[test]
    fn silu_fields_gate_is_first_and_version_gated() {
        let mut s = statement_for_test();
        s.layers = vec![st::LayerStatement::default(); 2];
        s.layers[1].mlp_table_inputs = vec![1, 2];
        s.layers[1].silu_index.gate_frac = 36;
        assert!(!silu_fields_refused(3, &s) && !silu_fields_refused(2, &s), "below 4: no E-19 line, version-3 data stays");
        assert!(silu_fields_refused(4, &s), "at 4: refused");
        let honest = st::SoundInferenceStatement { layers: vec![st::LayerStatement::default(); 2], ..statement_for_test() };
        assert!(!silu_fields_refused(4, &honest), "honest twin at 4");
        let src = include_str!("verifier_boundary.rs");
        let body = src.split("\nfn verify_sound_inference_layers(").nth(1).expect("body");
        let body = body.split("#[cfg(test)]").next().unwrap();
        let first = body
            .lines()
            .map(str::trim)
            .skip_while(|l| !l.ends_with(") -> (bool, [u8; 32]) {"))
            .skip(1)
            .find(|l| !l.is_empty() && !l.starts_with("//"))
            .expect("a statement");
        assert!(first.contains("silu_fields_refused(crate::skel::stmt_version(), stmt)"), "first statement: {first}");
        assert!(body.find("silu_fields_refused(").unwrap() < body.find("stmt.shape_ok_for_design(").unwrap());
    }
    fn statement_for_test() -> st::SoundInferenceStatement {
        st::SoundInferenceStatement { pcs_queries: st::MIN_PCS_QUERIES, ..Default::default() }
    }
}

#[cfg(test)]
mod lr1_gate {
    #[test]
    fn lr1_truth_table() {
        use super::lr1_ok;
        assert!(lr1_ok(false, false), "weights clear, plaintext rows: accepted");
        assert!(lr1_ok(false, true), "weights clear, committed rows: accepted");
        assert!(lr1_ok(true, true), "weights hidden, committed rows: accepted");
        assert!(!lr1_ok(true, false), "weights hidden, plaintext rows: refused");
    }
}
