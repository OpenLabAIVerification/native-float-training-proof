//! **The two directions across the TRAINING boundary.**
//!
//! `zkml-verifier` owns the STATEMENT type ([`zkml_verifier::train_step`]) and
//! `zkml_proto::train_wire` owns the PROOF codec. This module is the pair of
//! functions that connect them to the reduction:
//!
//! * [`train_statement_of`] — the PROVER's lift. It reads a `TrainStepPublic`
//!   and a `TrainStepCommitments`, both of which are prover-side objects, so it
//!   could not live anywhere else.
//! * [`verify_train_step_statement`] — the AUDITOR's entry point. Wire integers
//!   in, a verdict out. It derives every public constant it can and calls the
//!   SAME reduction the in-process verifier calls, so the boundary cannot drift
//!   from the in-process path.
//!
//! # Why this is in `zkml-proto` and not in `zkml-reduction`
//!
//! The inference twin (`zkml_reduction::verifier_boundary::verify_sound_inference`)
//! is in the reduction crate, which is what lets `zkml_verify_file` link no
//! prover symbol. The training reduction has not moved:
//! `resident::model::train_sound` is a `zkml-proto` module and so are the attention,
//! MLP and head backward verifiers under it. `CHAINED_RUN_ARTEFACT.md` §5.2
//! already records that `zkml_verify_train_run` is not a minimal TCB for exactly
//! this reason and names the port as the obvious next step. **This module does
//! not change that, and does not pretend to.** What it changes is the OTHER
//! property §5.1a was about: the auditor process now checks the step arguments
//! instead of trusting roots the prover wrote into a file.
//!
//! The statement type itself still gets the compile-time guarantee, because it is
//! defined in the crate with an empty `[dependencies]` table and therefore cannot
//! name `DeviceResident`, `LigeroProverState` or `LayerCapture` — those
//! identifiers do not exist there.
//!
//! # Derive, do not declare
//!
//! Four public objects that used to arrive inside the prover's capture are
//! RECOMPUTED here from `dims` and the RoPE statement, and the statement has no
//! field for any of them: the causal mask, `c_scale`, the wide-exp digit tables
//! and the RoPE cos/sin tables. The training exponent validator already
//! recomputed all four (`ExponentRows::TRAINING`'s `attn_public_constants` row,
//! which the inference path does not run) — so this is not a new check, it is the
//! same check with the target removed. A fifth, the two SiLU specs, arrives as
//! three integers and is rebuilt from the mathematical definition, which is what
//! removes the last `&dyn Fn(B) -> B` from the training statement.

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::lookup::Table;
use crate::resident::attn::sound::{c_scale_spec, causal_mask_spec, wide_exp_tables_spec, AttnHalfDims};
use crate::resident::model::sound::{AttnConstantsRef, DeclaredLayerFracs, LayerLeafFracs};
use crate::resident::model::train_sound as tr;
use crate::rope::RopeConfig;
use crate::resident::model::faithful_inference::InferenceDims;
use crate::shard_bind::{TokenCommitment, TokenOpening};
use crate::stark::norm::RmsNormParams;
use crate::transcript::Transcript;
use crate::wide_exp::WideExpTables;

use zkml_verifier::train_step as st;

type B = Goldilocks;

fn fe(v: B) -> zkml_verifier::Fe {
    use ark_ff::PrimeField;
    v.into_bigint().0[0]
}
fn fev(v: &[B]) -> Vec<zkml_verifier::Fe> {
    v.iter().map(|x| fe(*x)).collect()
}
fn un_fev(v: &[zkml_verifier::Fe]) -> Vec<B> {
    v.iter().map(|x| B::from(*x)).collect()
}

fn rms_out(p: &RmsNormParams) -> st::RmsParams {
    st::RmsParams {
        n_col: p.n_col,
        in_frac: p.in_frac,
        r_frac: p.r_frac,
        eps_magnitude: p.eps_magnitude,
        accuracy_bits: p.accuracy_bits,
    }
}
fn rms_in(p: &st::RmsParams) -> RmsNormParams {
    RmsNormParams {
        n_col: p.n_col,
        in_frac: p.in_frac,
        r_frac: p.r_frac,
        eps_magnitude: p.eps_magnitude,
        accuracy_bits: p.accuracy_bits,
    }
}

fn declared_out(d: &DeclaredLayerFracs) -> zkml_verifier::sound_inference::DeclaredFracs {
    zkml_verifier::sound_inference::DeclaredFracs {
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
fn declared_in(d: &zkml_verifier::sound_inference::DeclaredFracs) -> DeclaredLayerFracs {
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

fn table_out(t: &Table<B>) -> st::TableStatement {
    st::TableStatement { inputs: fev(&t.inputs), outputs: fev(&t.outputs) }
}
fn table_in(t: &st::TableStatement) -> Table<B> {
    Table { inputs: un_fev(&t.inputs), outputs: un_fev(&t.outputs) }
}

fn rope_out(c: &RopeConfig) -> zkml_verifier::sound_inference::RopeStatement {
    zkml_verifier::sound_inference::RopeStatement {
        n_seq_vars: c.n_seq_vars,
        n_dim_vars: c.n_dim_vars,
        q_base: c.q_base,
        theta_base: c.theta_base,
        llama3_scaling: c
            .llama3_scaling
            .map(|s| (s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position)),
        table_format: match c.table_format {
            crate::rope::RopeTableFormat::Bf16 => 1,
            crate::rope::RopeTableFormat::Fp8 => 0,
            // Statement v1.3 formats; `TrainStepStatement::shape_ok` refuses them.
            crate::rope::RopeTableFormat::Fp8Cr => 2,
            crate::rope::RopeTableFormat::Bf16Cr => 3,
        },
    }
}

/// **THE PROVER'S LIFT.** Everything an auditor must be handed, taken off the
/// objects the prover already holds.
///
/// `silu` is the public SiLU spec pair as three integers
/// ([`tr::TrainSiluSpec`]); the caller derives it with `tr::train_silu_spec_of`,
/// or names the format directly when it already knows which public table the
/// forward ran.
pub fn train_statement_of(
    pcs: &LigeroPcs,
    c: &tr::TrainStepCommitments,
    pubp: &tr::TrainStepPublic<'_>,
    silu: tr::TrainSiluSpec,
) -> st::TrainStepStatement {
    let d = pubp.dims;
    let layers = pubp
        .layers
        .iter()
        .enumerate()
        .map(|(l, v)| {
            let lc = &c.layers[l];
            st::TrainLayerStatement {
                roots: zkml_verifier::sound_inference::LayerRoots {
                    wq: lc.wq.iter().map(|x| x.root).collect(),
                    wo: lc.wo.iter().map(|x| x.root).collect(),
                    wk: lc.wk.iter().map(|x| x.root).collect(),
                    wv: lc.wv.iter().map(|x| x.root).collect(),
                    gate: lc.gate.root,
                    up: lc.up.root,
                    down: lc.down.root,
                },
                declared: declared_out(&v.declared),
                leaves: zkml_verifier::sound_inference::LeafFracs {
                    wq: pubp.leaves[l].wq.clone(),
                    wo: pubp.leaves[l].wo.clone(),
                    wk: pubp.leaves[l].wk.clone(),
                    wv: pubp.leaves[l].wv.clone(),
                    gate: pubp.leaves[l].gate,
                    up: pubp.leaves[l].up,
                    down: pubp.leaves[l].down,
                },
                silu_leaf: pubp.leaves[l].silu,
                attn_rms: rms_out(&pubp.attn_rms[l]),
                mlp_rms: rms_out(&pubp.mlp_rms[l]),
                mlp_table: table_out(v.table),
                deriv_table: table_out(&pubp.deriv_tables[l]),
            }
        })
        .collect();
    st::TrainStepStatement {
        pcs_queries: pcs.queries,
        dims: zkml_verifier::sound_inference::Dims {
            n_s_vars: d.n_s_vars,
            n_model_vars: d.n_model_vars,
            n_ff_vars: d.n_ff_vars,
            n_dim_vars: d.n_dim_vars,
            n_q_heads: d.n_q_heads,
            n_kv_heads: d.n_kv_heads,
            n_vocab_vars: d.n_vocab_vars,
        },
        n_layers: d.n_layers,
        rope: rope_out(pubp.rope_cfg),
        step: pubp.step,
        tokens_digest: pubp.tokens.digest,
        tokens_len: pubp.tokens.n_tokens,
        lr: fe(pubp.lr),
        lr_frac: pubp.lr_frac,
        master_frac: pubp.master_frac,
        softmax_frac: pubp.softmax_frac,
        x0_frac: pubp.x0_frac,
        head_rms: rms_out(&pubp.head_rms),
        head_wide_exp: st::WideExpStatement {
            digit_bits: pubp.head_tables.cfg.digit_bits,
            num_digits: pubp.head_tables.cfg.num_digits,
            frac_bits: pubp.head_tables.cfg.frac_bits,
            out_frac_bits: pubp.head_tables.cfg.out_frac_bits,
        },
        sum_exp_int: pubp.sum_exp_int.to_vec(),
        sum_exp_field: fev(pubp.sum_exp_field),
        silu_format: silu.format,
        silu_index: zkml_verifier::sound_inference::SiluIndex {
            gate_frac: silu.idx.gate_frac,
            gate_shift: silu.idx.gate_shift,
        },
        emb_root: c.emb.root,
        x_final_root: c.x_final.root,
        x0_root: c.x0.as_ref().map(|x| x.root),
        next_roots: c.next.as_ref().map(|n| n.iter().map(|x| x.root).collect()),
        layers,
    }
}

/// **THE AUDITOR ENTRY POINT.** A statement that provably contains no prover
/// handle, a decoded proof, and the batch — nothing else.
///
/// Returns `false` on any structural refusal as well as any arithmetic one: the
/// same total-predicate contract the in-process verifier has. It builds its own
/// transcript from [`st::TRAIN_STEP_LABEL`], a protocol constant rather than a
/// statement field, so no wire byte reaches a transcript seed.
pub fn verify_train_step_statement(
    stmt: &st::TrainStepStatement,
    proof: &tr::TrainStepProof,
    tokens: &TokenOpening<'_>,
    policy: tr::VerifyPolicy,
) -> bool {
    if !stmt.shape_ok() || proof.layers.len() != stmt.n_layers {
        return false;
    }
    let d = stmt.dims;
    let dims = InferenceDims {
        n_layers: stmt.n_layers,
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
        n_dim_vars: d.n_dim_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
        n_vocab_vars: d.n_vocab_vars,
    };
    let adims = AttnHalfDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_dim_vars: d.n_dim_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
    };
    let rope_cfg = zkml_reduction::verifier_boundary::un_rope(&stmt.rope);

    // --- DERIVED, not declared. All four used to ride in the capture.
    let c_scale = c_scale_spec(adims);
    let tables = wide_exp_tables_spec(adims);
    let (rc, rs) = rope_cfg.tables::<B>();
    let (rope_c, rope_s) = (rc.evals, rs.evals);

    // --- the SiLU pair, rebuilt from a DEFINITION instead of arriving as two
    // --- function pointers.
    let spec = tr::TrainSiluSpec {
        format: stmt.silu_format,
        idx: crate::resident::mlp::sound::SiluIndexSpec {
            gate_frac: stmt.silu_index.gate_frac,
            gate_shift: stmt.silu_index.gate_shift,
        },
    };
    let (Some(silu_fwd), Some(silu_prime)) = (spec.forward(), spec.derivative()) else {
        return false;
    };

    // --- owned buffers the borrowed views point into ---
    let pcs = LigeroPcs { queries: stmt.pcs_queries };
    let mlp_tables: Vec<Table<B>> = stmt.layers.iter().map(|l| table_in(&l.mlp_table)).collect();
    let deriv_tables: Vec<Table<B>> = stmt.layers.iter().map(|l| table_in(&l.deriv_table)).collect();
    let attn_rms: Vec<RmsNormParams> = stmt.layers.iter().map(|l| rms_in(&l.attn_rms)).collect();
    let mlp_rms: Vec<RmsNormParams> = stmt.layers.iter().map(|l| rms_in(&l.mlp_rms)).collect();
    let leaves: Vec<LayerLeafFracs> = stmt
        .layers
        .iter()
        .map(|l| LayerLeafFracs {
            wq: l.leaves.wq.clone(),
            wo: l.leaves.wo.clone(),
            wk: l.leaves.wk.clone(),
            wv: l.leaves.wv.clone(),
            gate: l.leaves.gate,
            up: l.leaves.up,
            down: l.leaves.down,
            silu: l.silu_leaf,
        })
        .collect();
    // The head's wide-exp config is a WIRE FIELD — four `u32`s the prover wrote
    // — and building its tables is an allocation of `num_digits · 2^digit_bits`
    // entries. `validate_exponent_rows` pins it later (`digit_bits == 8`,
    // `num_digits ∈ 4..=8`), but that is downstream of this constructor, so the
    // refusal has to happen HERE: the auditor must answer `false`, not OOM on a
    // 100-byte statement (red team round 17). See
    // `WideExpConfig::is_admissible` for the ranges.
    let head_cfg = crate::wide_exp::WideExpConfig {
        digit_bits: stmt.head_wide_exp.digit_bits,
        num_digits: stmt.head_wide_exp.num_digits,
        frac_bits: stmt.head_wide_exp.frac_bits,
        out_frac_bits: stmt.head_wide_exp.out_frac_bits,
    };
    if !head_cfg.is_admissible() {
        return false;
    }
    let head_tables = WideExpTables::<B>::new(head_cfg);
    let sum_exp_field = un_fev(&stmt.sum_exp_field);

    // **NO HIDING ON THE TRAINING BOUNDARY**, and it is a statement rather than an
    // omission: `TrainStepStatement` carries no `HidingPolicy`, so there is nothing
    // for an auditor to derive a pad width from, so every commitment here is
    // `open`. Training is parked; when it is not, the field and this lookup are the
    // same two lines the inference boundary has.
    let commitments = tr::TrainStepCommitments {
        emb: LigeroCommitment::open(stmt.emb_root),
        x_final: LigeroCommitment::open(stmt.x_final_root),
        x0: stmt.x0_root.map(LigeroCommitment::open),
        layers: stmt
            .layers
            .iter()
            .map(|l| tr::LayerMasterCommitments {
                wq: l.roots.wq.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                wo: l.roots.wo.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                wk: l.roots.wk.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                wv: l.roots.wv.iter().map(|&root| LigeroCommitment::open(root)).collect(),
                gate: LigeroCommitment::open(l.roots.gate),
                up: LigeroCommitment::open(l.roots.up),
                down: LigeroCommitment::open(l.roots.down),
            })
            .collect(),
        next: stmt
            .next_roots
            .as_ref()
            .map(|n| n.iter().map(|&root| LigeroCommitment::open(root)).collect()),
    };

    let views: Vec<tr::TrainLayerView<'_>> = stmt
        .layers
        .iter()
        .enumerate()
        .map(|(l, ls)| tr::TrainLayerView {
            declared: declared_in(&ls.declared),
            constants: AttnConstantsRef {
                c_scale,
                rope_c: &rope_c,
                rope_s: &rope_s,
                tables: &tables,
            },
            table: &mlp_tables[l],
        })
        .collect();

    let pubp = tr::TrainStepPublic {
        dims,
        lr: B::from(stmt.lr),
        lr_frac: stmt.lr_frac,
        master_frac: stmt.master_frac,
        softmax_frac: stmt.softmax_frac,
        x0_frac: stmt.x0_frac,
        step: stmt.step,
        tokens: TokenCommitment { digest: stmt.tokens_digest, n_tokens: stmt.tokens_len },
        layers: views,
        attn_rms: &attn_rms,
        mlp_rms: &mlp_rms,
        head_rms: rms_in(&stmt.head_rms),
        deriv_tables: &deriv_tables,
        silu_spec: &*silu_fwd,
        silu_prime_spec: &*silu_prime,
        sum_exp_int: &stmt.sum_exp_int,
        sum_exp_field: &sum_exp_field,
        head_tables: &head_tables,
        leaves: &leaves,
        rope_cfg: &rope_cfg,
        // A PROTOCOL CONSTANT. Every policy the auditor may pass refuses anything
        // else, so a statement field for it would have one legal value and would
        // only be a place to request a weaker protocol.
        joins: tr::Joins::ALL,
    };

    let mut t = Transcript::new(st::TRAIN_STEP_LABEL);
    tr::verify_train_step_sound_with_policy(
        &pcs,
        &commitments,
        &pubp,
        tokens,
        &mut t,
        proof,
        policy,
    )
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::model::train_sound::tests as fx;
    use zkml_verifier::train_step::TrainStepStatement;

    /// A statement lifted off the fixture every training tamper gate forges
    /// against.
    ///
    /// The fixture's SiLU table is a synthetic one, so `train_silu_spec_of`
    /// legitimately returns `None` for it and the declared format below is the
    /// fp8 one by fiat. That is fine for a CODEC gate and would not be fine for a
    /// verification gate, which is why the end-to-end argument replay lives in
    /// `tests/chained_run_artefact.rs`, where the run driver runs the public
    /// table.
    fn a_statement() -> TrainStepStatement {
        let (f, spec) = fx::tamper_fixture();
        let r = fx::run(&f);
        let spec: &dyn Fn(B) -> B = &spec;
        let pubp = fx::public(&r, &f, spec, None);
        train_statement_of(
            &r.pcs,
            &r.commitments,
            &pubp,
            tr::TrainSiluSpec {
                format: zkml_verifier::sound_inference::SILU_FORMAT_FP8,
                idx: fx::run_silu_idx(&r),
            },
        )
    }

    /// The statement round-trips bit-exactly, and passes its own structural
    /// screen. A lift that produced a statement `shape_ok` refuses would make
    /// every out-of-process check below unreachable for an honest proof.
    #[test]
    fn a_train_step_statement_round_trips_and_passes_its_own_screen() {
        // THE CANONICAL FLATTENING, checked against the prover's own — this is
        // the list a run artefact compares its declared `inputs` against, so an
        // order mismatch would make that comparison a coincidence.
        let (f, spec) = fx::tamper_fixture();
        let r = fx::run(&f);
        let sp: &dyn Fn(B) -> B = &spec;
        let pubp = fx::public(&r, &f, sp, None);
        let lifted = train_statement_of(
            &r.pcs,
            &r.commitments,
            &pubp,
            tr::TrainSiluSpec {
                format: zkml_verifier::sound_inference::SILU_FORMAT_FP8,
                idx: fx::run_silu_idx(&r),
            },
        );
        let flat: Vec<[u8; 32]> = tr::master_commitments_flat(&r.commitments)
            .iter()
            .map(|c| c.root)
            .collect();
        assert_eq!(lifted.input_roots(), flat, "the flattening is the prover's own order");

        let s = a_statement();
        assert!(s.shape_ok(), "the prover's own lift must pass the structural screen");
        let b = s.to_bytes();
        let back = TrainStepStatement::from_bytes(&b).expect("decodes");
        assert_eq!(back, s, "the decoded statement is the statement");
        assert_eq!(back.to_bytes(), b, "the encoding is canonical");
    }

    /// **INJECTIVITY, over every single-bit mutation of the statement.** Same
    /// property as the proof codec's: if a mutated buffer decodes, it must
    /// re-encode to itself. The statement is small enough that this one really is
    /// exhaustive.
    #[test]
    fn no_two_byte_strings_decode_to_the_same_train_step_statement() {
        let b = a_statement().to_bytes();
        let mut accepted = 0usize;
        for i in 0..b.len() {
            for bit in 0..8 {
                let mut m = b.clone();
                m[i] ^= 1 << bit;
                if let Ok(s) = TrainStepStatement::from_bytes(&m) {
                    accepted += 1;
                    assert_eq!(s.to_bytes(), m, "byte {i} bit {bit}: a second spelling exists");
                }
            }
        }
        assert!(accepted > 0, "nothing decoded — the check was vacuous");
        // Truncations and a trailing byte, both refusals, never a panic.
        for cut in 0..b.len() {
            assert!(TrainStepStatement::from_bytes(&b[..cut]).is_err(), "truncation at {cut}");
        }
        let mut extra = b.clone();
        extra.push(0);
        assert!(TrainStepStatement::from_bytes(&extra).is_err(), "a trailing byte");
    }

    // -----------------------------------------------------------------------
    // GATE (was RED TEAM redteam-bab6aba A-4) — the training artefact's version.
    // -----------------------------------------------------------------------

    /// GATE — **a stale step artefact is refused by the GUARD, not by layout
    /// luck.**
    ///
    /// `TrainLayerStatement::heads` was deleted in the same commit as
    /// `LayerStatement::heads`. On the inference side that came with
    /// `zkml_verifier::wire::VERSION 1 -> 2`, whose own doc gives the reason:
    /// *"the reader is POSITIONAL, so a v1 file read as v2 would misparse every
    /// field after it; the version is what turns that into a `BadFraming`"*, and
    /// *"a silently-reinterpreted proof is worse than an unreadable one"*.
    ///
    /// The training statement never goes through `wire::frame`: it is written by
    /// `TrainStepStatement::to_bytes` — no magic, no version — and carried
    /// OPAQUELY inside a step artefact. The red-team round found that artefact's
    /// only discriminator was the byte string `ZKMLSTP1`, with no version field
    /// at all, so a pre-2026-08-20 `.zkstep` reached the new positional reader
    /// with no guard whatsoever. `run_artefact::ARTEFACT_VERSION` is that guard.
    ///
    /// Four arms, all executed:
    /// 1. the inference frame carries its bumped version (the contrast that made
    ///    the gap visible);
    /// 2. the current artefact round-trips, and the version is really in the
    ///    bytes at the fixed offset the reader checks;
    /// 3. a PRE-GUARD step artefact — old magic, no version field, honest body —
    ///    is REFUSED;
    /// 4. a current-magic artefact carrying any other version is REFUSED with
    ///    `BadFraming`, at both files.
    ///
    /// The statement blob itself still has no magic of its own; it does not need
    /// one, because the container that carries it now refuses to hand a stale
    /// blob to the reader at all.
    #[test]
    fn a_stale_training_artefact_is_refused_by_the_version_guard() {
        use crate::run_artefact::{
            manifest_from_bytes, step_from_bytes, step_to_bytes, ARTEFACT_VERSION, STEP_MAGIC,
        };
        use zkml_verifier::wire::WireError;

        // (1) the inference contrast.
        let f = zkml_verifier::wire::frame(b"stmt", b"proof");
        assert_eq!(&f[..8], &zkml_verifier::wire::MAGIC[..]);
        assert_eq!(
            u32::from_le_bytes(f[8..12].try_into().unwrap()),
            zkml_verifier::wire::VERSION,
            "the inference container carries the current wire version"
        );

        // The statement blob rides opaquely — the container is the only guard it
        // has, which is why the container needed one.
        let s = a_statement();
        let b = s.to_bytes();
        assert_ne!(
            &b[..8],
            &zkml_verifier::wire::MAGIC[..],
            "if the training statement ever grows a magic of its own, retarget this gate"
        );
        assert_eq!(TrainStepStatement::from_bytes(&b).expect("decodes"), s);

        let art = crate::run_artefact::StepArtefact {
            step: 7,
            inputs: vec![[1u8; 32]],
            outputs: vec![[2u8; 32]],
            token_ids: vec![3, 4],
            token_salt: [5u8; 32],
            token_commitment: crate::shard_bind::TokenCommitment {
                digest: [6u8; 32],
                n_tokens: 2,
            },
            shard: None,
            argument_verified_in_process: true,
            statement: Some(b.clone()),
            proof: Some(vec![0xCDu8; 5]),
        };
        let bytes = step_to_bytes(&art);

        // (2) current bytes: accepted, and the version is where the guard reads it.
        assert_eq!(&bytes[..8], &STEP_MAGIC[..]);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), ARTEFACT_VERSION);
        assert_eq!(step_from_bytes(&bytes).expect("the current artefact decodes"), art);

        // (3) the PRE-GUARD file, reconstructed exactly: `ZKMLSTP1` and no
        // version field, everything after it unchanged.
        let mut stale = b"ZKMLSTP1".to_vec();
        stale.extend_from_slice(&bytes[12..]);
        assert_eq!(step_from_bytes(&stale), Err(WireError::BadTag), "a pre-guard `.zkstep`");

        // (4) any other version, at both files, is a framing error — the arm that
        // will still fire when the magic stops moving.
        for v in [0u32, 1, ARTEFACT_VERSION + 1, u32::MAX] {
            let mut wrong = bytes.clone();
            wrong[8..12].copy_from_slice(&v.to_le_bytes());
            assert_eq!(
                step_from_bytes(&wrong),
                Err(WireError::BadFraming),
                "step artefact claiming version {v}"
            );
        }
        let mut m = crate::run_artefact::manifest_to_bytes(&crate::run_artefact::RunManifest {
            c0: vec![[1u8; 32]],
            cn: vec![[2u8; 32]],
            first_step: 0,
            n_steps: 1,
            dataset: None,
        });
        assert!(manifest_from_bytes(&m).is_ok(), "the control manifest decodes");
        m[8..12].copy_from_slice(&(ARTEFACT_VERSION + 1).to_le_bytes());
        assert_eq!(manifest_from_bytes(&m), Err(WireError::BadFraming), "manifest, wrong version");
    }

    // -----------------------------------------------------------------------
    // GATE — the training twin of `verifier_boundary::tests::
    // a_statement_that_passes_the_shape_screen_never_reaches_a_derivation_that_aborts`.
    // -----------------------------------------------------------------------

    /// **THE AUDITOR ANSWERS `false`; IT DOES NOT ABORT.** And the fallback the
    /// screen's comment used to name is a TAUTOLOGY on this side of the
    /// boundary.
    ///
    /// `TrainStepStatement::shape_ok` had exactly one assertion in the tree
    /// before 2026-08-22, and it was the POSITIVE one thirty lines up. The
    /// per-clause negative table now lives next to the function
    /// (`zkml_verifier::train_step::tests::train_shape_ok_refuses_every_clause`,
    /// 40 arms, verified by deleting each clause and watching its own arm go
    /// red). This is the half that has to be here, because it is about what the
    /// AUDITOR PROCESS does with a shape the screen admits or refuses:
    ///
    /// 1. **The two derivations still abort.** `rope_cfg.tables()` and
    ///    `wide_exp_tables_spec` are `assert!`, not `debug_assert!`, so
    ///    `n_dim_vars == 0` and an odd `n_dim_vars` crash a RELEASE auditor.
    ///    Round 12's finding: an abort and a refusal are the same log line and
    ///    completely different facts. These arms are what keep the two clauses
    ///    from looking gratuitous to the next reader.
    /// 2. **The tautology, executed.** The screen's comment used to claim the
    ///    exponent validator's RoPE rows backstop the rotation grid. In process
    ///    they do — `ac.rope_c` is then the PROVER's `cap.attn_cap.rope_c`. Out
    ///    of process [`verify_train_step_statement`] fills `AttnConstantsRef`
    ///    from `un_rope(&stmt.rope).tables()` and hands the SAME `rope_cfg` to
    ///    `TrainStepPublic`, so the row `ac.rope_c != rope_cfg.spec().cos`
    ///    compares an object with itself. Asserted below for the very grid the
    ///    forgery uses, so the claim cannot quietly come back.
    /// 3. **The entry point is TOTAL over the forgeries**, called for real.
    #[test]
    fn the_training_auditor_refuses_a_hostile_shape_instead_of_aborting() {
        use crate::rope::RopeTableFormat;
        const MAX: usize = zkml_verifier::sound_inference::MAX_LOG2_DIM;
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

        // (1) THE ABORTS. Both are reached from `verify_train_step_statement`
        // as `rope_cfg.tables::<B>()` and `wide_exp_tables_spec(adims)`, and
        // both are plain `assert!` — this arm runs in the release profile too.
        assert!(
            catch_unwind(AssertUnwindSafe(|| rope(1, 0).tables::<B>())).is_err(),
            "n_dim_vars = 0 must still abort inside RoPE table construction — if this stops \
             being true the shape clause has lost its reason and should be re-argued, not deleted"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| wide_exp_tables_spec(half(3)))).is_err(),
            "an odd n_dim_vars must still abort inside attn_exp_cfg"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = rope(1, 2).tables::<B>();
                let _ = wide_exp_tables_spec(half(2));
                let _ = c_scale_spec(half(2));
            }))
            .is_ok(),
            "control: the honest shape derives cleanly, so the two arms above are about \
             MALFORMED shapes in particular"
        );

        // (2) THE TAUTOLOGY. The re-split grid `(n_seq+1, n_dim-1)` is a
        // DIFFERENT rotation that satisfies every downstream length pin — and
        // the RoPE row the old comment leaned on holds for it anyway, because
        // out of process both of its sides are derived from `stmt.rope`.
        for (ns, nd) in [(1usize, 2usize), (2, 1)] {
            let cfg = rope(ns, nd);
            let (rc, rs) = cfg.tables::<B>();
            let spec = cfg.spec();
            assert_eq!(rc.evals, spec.cos, "({ns},{nd}): the exponent validator's cos row is an \
                 identity out of process — it is NOT a screen on the rotation grid");
            assert_eq!(rs.evals, spec.sin, "({ns},{nd}): likewise the sin row");
        }
        // …and the two grids really are different rotations, so `shape_ok`'s
        // equality clauses are refusing something that would otherwise verify a
        // different computation.
        assert_ne!(
            rope(1, 2).tables::<B>().0.evals,
            rope(2, 1).tables::<B>().0.evals,
            "the re-split grid must be a DIFFERENT rotation, or the forgery is a no-op"
        );

        // (3) THE ENTRY POINT, called. A real proof and a real token opening, so
        // nothing short-circuits before `shape_ok` for a reason of its own.
        let (f, spec) = fx::tamper_fixture();
        let r = fx::run(&f);
        let sp: &dyn Fn(B) -> B = &spec;
        let pubp = fx::public(&r, &f, sp, None);
        let base = train_statement_of(
            &r.pcs,
            &r.commitments,
            &pubp,
            tr::TrainSiluSpec {
                format: zkml_verifier::sound_inference::SILU_FORMAT_FP8,
                idx: fx::run_silu_idx(&r),
            },
        );
        assert!(base.shape_ok(), "control: the prover's own lift passes the screen");
        let opening = fx::opening(&r);

        type M = fn(&mut TrainStepStatement);
        let forgeries: &[(&str, M)] = &[
            // The two RELEASE aborts.
            ("n_dim_vars = 0", |s| {
                s.dims.n_dim_vars = 0;
                s.rope.n_dim_vars = 0;
            }),
            ("odd n_dim_vars", |s| {
                s.dims.n_dim_vars = 3;
                s.rope.n_dim_vars = 3;
            }),
            // The rotation-grid forgery the screen exists for.
            ("the rotation grid re-split as (n_seq+1, n_dim-1)", |s| {
                s.rope.n_seq_vars += 1;
                s.rope.n_dim_vars -= 1;
            }),
            ("nonzero q_base", |s| s.rope.q_base = 7),
            // The two allocation escapes: a ~100-byte edit asking for 2^48
            // field elements, and an addition that wraps.
            ("rope grid at the per-field ceiling (2^48 table entries)", |s| {
                s.dims.n_s_vars = MAX;
                s.rope.n_seq_vars = MAX;
                s.dims.n_dim_vars = MAX;
                s.rope.n_dim_vars = MAX;
            }),
            ("rope grid at usize::MAX", |s| {
                s.dims.n_s_vars = usize::MAX;
                s.rope.n_seq_vars = usize::MAX;
            }),
            // The GQA divisor: `n_q_heads % 0` inside the screen itself.
            ("n_kv_heads = 0", |s| s.dims.n_kv_heads = 0),
            // And the soundness parameter, since this is the entry point that
            // hands `pcs_queries` straight to `LigeroPcs`.
            ("pcs_queries below the protocol floor", |s| s.pcs_queries = 1),
        ];
        for (name, mutate) in forgeries {
            let mut s = base.clone();
            mutate(&mut s);
            let v = catch_unwind(AssertUnwindSafe(|| {
                verify_train_step_statement(&s, &r.proof, &opening, tr::VerifyPolicy::CHAINED)
            }));
            assert_eq!(
                v.ok(),
                Some(false),
                "the auditor must REFUSE, not abort or allocate: {name}"
            );
        }
    }
}

