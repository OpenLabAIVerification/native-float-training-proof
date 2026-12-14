//! **THE SYNTHETIC CHECKPOINT** the out-of-process demo runs on, in one place so
//! that the prover (`zkml_prove_to_file`) and the AUDITOR'S EXPECTATION PRODUCER
//! (`zkml_expect_from_model`) build the same tensors without either reading the
//! other's output.
//!
//! # Why this is a module and not two copies of the same twenty lines
//!
//! `zkml_expect_from_model` exists to give the auditor an input channel: a file
//! pinning the roots and leaf exponents of the model it expects, held
//! independently of the prover. For that story to be testable end to end the two
//! programs have to agree on WHICH MODEL, and in a real deployment they agree
//! because both parties hold the same PUBLISHED CHECKPOINT. Here the published
//! checkpoint is this file — a deterministic recipe, not a proof artefact.
//!
//! What is NOT shared is the part that matters: the prover derives its roots
//! inside `prove_model_sound`, the producer derives them from the public
//! commitment layout, and the round trip fails loudly if those two ever drift.
//!
//! The model is small and synthetic. It demonstrates and MEASURES the pipeline;
//! it is not the headline benchmark. The `ZKML_*` environment knobs scale it so
//! the proof-size measurement can be taken at more than one point.
//!
//! # …unless `ZKML_LLAMA_ZKLL` names a real checkpoint
//!
//! [`ToyModel::from_env_or_zkll`] is the door both binaries come through, and
//! with that variable set it builds the SAME struct out of the real `ZKLL3C`
//! file instead ([`ToyModel::from_zkll`]). Nothing downstream of the constructor
//! knows the difference — the wire, the statement and
//! [`ToyModel::from_env`] itself are all untouched, and with the variable unset
//! every byte either binary writes is what it wrote before.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::resident::attn::block::{HeadW, KvW};
use crate::resident::model::faithful_inference::{InferenceDims, LayerWeights};
use crate::resident::model::sound::LayerFieldWeights;
use crate::rope::RopeConfig;
use crate::scale::{scaled_weight_field, WeightScales};

pub fn env_or(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// A configuration refusal, BY NAME, with **exit 2** — not a panic. The two
/// binaries this module serves are run from shell scripts (`scripts/box_trip_*`)
/// that branch on the status, and "the shape you asked for is not the shape in
/// the file" is an operator error the operator can fix, not a bug to backtrace.
fn refuse(msg: &str) -> ! {
    eprintln!("REFUSED: {msg}");
    std::process::exit(2)
}

pub fn fp8_field(w: &[Fp8]) -> Vec<B> {
    w.iter().map(|q| q.to_field::<B>()).collect()
}

/// The owned tensors, so [`ToyModel::layer_weights`] can hand out `LayerWeights`
/// borrowing them at whatever lifetime the row scales have. The prover builds the
/// row scales TWICE — once as the all-ones seed the derivation probes with, once
/// as the derived scales the proof uses — and a closure cannot return data
/// borrowed from its own arguments, which is the only reason this is a struct and
/// not a pile of locals.
/// One layer's committed tensors. **Per layer and not shared**, because the real
/// checkpoint's layers differ — the synthetic fixture simply clones one set into
/// every slot, which is exactly what the shared borrow used to do.
pub struct ToyLayer {
    pub wqs: Vec<Vec<Fp8>>,
    pub wos: Vec<Vec<Fp8>>,
    pub wks: Vec<Vec<Fp8>>,
    pub wvs: Vec<Vec<Fp8>>,
    pub wgate: Vec<Fp8>,
    pub wup: Vec<Fp8>,
    pub wdown: Vec<Fp8>,
    /// WALL #5a — the checkpoint's PER-TENSOR export scales. `NONE` for the
    /// synthetic fixture, which quantizes `w_real` directly.
    pub scales: WeightScales,
}

pub struct ToyModel {
    pub dims: InferenceDims,
    pub rope: RopeConfig,
    /// **THE PROMPT**, one id per sequence position.
    pub token_ids: Vec<usize>,
    /// **THE EMBEDDING TABLE**, `d_model × vocab` row-major — the same layout as
    /// [`Self::w_unemb`], because that is the layout the gather's `A·Bᵀ`
    /// reduction contracts without a transpose. NOT tied to the unembedding:
    /// `tie_word_embeddings` is a per-checkpoint fact and the protocol does not
    /// get to assume it.
    /// ALREADY IN THE FIELD, and scaled: the real checkpoint's embedding table
    /// is **bf16** and its unembedding carries an export scale, so a `Vec<Fp8>`
    /// here could not hold either. For the synthetic fixture this is exactly
    /// `fp8_field(mk(..))`, i.e. the same bytes the callers used to build
    /// themselves.
    pub w_embed: Vec<B>,
    /// The input activation, and its exponent. **It IS the embedding gather of
    /// [`Self::token_ids`]** — `x0[i][k] = w_embed[k][ids[i]]` — since the
    /// inference path grew an argument that says so
    /// (`resident::embed_scatter_sound::prove_embed_gather`). Before that it was a
    /// free matrix, and the comment here said so.
    pub x0: Vec<B>,
    /// The gather is an INTEGER equality, so this is the embedding table's own
    /// leaf exponent and not an independent declaration.
    pub x0_frac: u32,
    /// One entry per layer of [`Self::dims`].
    pub layers: Vec<ToyLayer>,
    /// In the field and DESCALED by the checkpoint's `s_unemb` — see
    /// [`Self::w_embed`].
    pub w_unemb: Vec<B>,
    /// THE PUBLIC NONLINEARITY, and it must be a real one. This used to be a
    /// synthetic `0, 0.5, 1.0` staircase and the second process accepted it,
    /// because the statement carried the array and `check_table_spec` held the
    /// gather table to it: two arrays out of one file, self-consistent and jointly
    /// unbound. Synthetic WEIGHTS are fine — they are private committed data. A
    /// synthetic nonlinearity is a public constant with a closed-form definition,
    /// and `statement_of` refuses anything that is not a public SiLU.
    pub silu: Vec<B>,
}

impl ToyModel {
    pub fn dims_from_env() -> InferenceDims {
        InferenceDims {
            n_layers: env_or("ZKML_LAYERS", 1),
            n_s_vars: env_or("ZKML_SEQ_VARS", 2),
            n_model_vars: env_or("ZKML_D_MODEL_VARS", 2),
            n_ff_vars: env_or("ZKML_FF_VARS", 3),
            n_dim_vars: env_or("ZKML_HEAD_VARS", 2),
            n_q_heads: env_or("ZKML_Q_HEADS", 2),
            n_kv_heads: env_or("ZKML_KV_HEADS", 1),
            n_vocab_vars: env_or("ZKML_VOCAB_VARS", 2),
        }
    }

    pub fn from_env() -> Self {
        let dims = Self::dims_from_env();
        let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
        let mk = |n: usize, seed: usize| -> Vec<Fp8> {
            (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
        };
        // THE PROMPT. Deliberately not `i % vocab`: a prompt whose ids are a
        // permutation of the positions makes `public_onehot_eval` degenerate in a
        // way that would hide an index/position transposition in the gather.
        let token_ids: Vec<usize> = (0..s).map(|i| (i * 3 + 1) % vocab).collect();
        let w_embed = mk(dm * vocab, 98);
        let w_embed_f = fp8_field(&w_embed);
        // …AND `x0` IS ITS GATHER. `w_embed` is `dm × vocab` row-major, `x0` is
        // `S × dm`, so this is `x0[i][k] = E[k][ids[i]]` — the same equality
        // `prove_embed_gather` reduces the chain's final claim to. Writing it out
        // here rather than seeding a free matrix is what makes the round trip
        // testable: an `x0` that is not this gather makes the prover's own
        // `debug_assert` fire and the verifier's sum-check refuse.
        let x0: Vec<B> = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed_f[k * vocab + token_ids[i]])
            .collect();
        // The gather is an integer equality, so `x0`'s exponent is the table's.
        let x0_frac = crate::scale::leaf_frac(&w_embed_f)
            .expect("the fp8 embedding table is a bounded dyadic leaf by construction")
            .get();
        // Every layer gets the SAME tensors, which is what the one shared borrow
        // used to hand out — so the bytes committed, and every root and
        // Fiat-Shamir image derived from them, are unmoved.
        let layer = || ToyLayer {
            wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, h + 1)).collect(),
            wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, h + 2)).collect(),
            wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 3)).collect(),
            wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 4)).collect(),
            wgate: mk(dm * df, 5),
            wup: mk(dm * df, 6),
            wdown: mk(df * dm, 7),
            // ISSUE #123: `Wgate` carries a ONE-binade export scale. Unscaled, the
            // gate cast's target frac is fp8's own 9, one below Design L's window
            // (`cast::COMMITTED_CAST_FRAC_MIN` = 10), and a private profile now
            // REFUSES that site rather than revealing it. The real checkpoint's
            // scales are 8-12 (`scale::WeightScales`); 1 is the least that serves.
            scales: WeightScales { gate: 1, ..WeightScales::NONE },
        };
        ToyModel {
            rope: crate::stmt_v13::rope_for(
                dims.n_s_vars,
                dims.n_dim_vars,
                crate::stmt_v13::LLAMA32_THETA,
                Some(crate::stmt_v13::LLAMA32_SCALING),
            ),
            token_ids,
            w_embed: w_embed_f,
            x0,
            x0_frac,
            layers: (0..dims.n_layers).map(|_| layer()).collect(),
            w_unemb: fp8_field(&mk(dm * vocab, 99)),
            silu: crate::resident::mlp::sound::silu_public_table::<Fp8>(),
            dims,
        }
    }

    /// **WHICH MODEL.** `ZKML_LLAMA_ZKLL` unset is [`Self::from_env`], byte for
    /// byte; set, it is [`Self::from_zkll`] on the real `ZKLL3C` checkpoint.
    /// Both the prover (`zkml_prove_to_file`) and the auditor's producer
    /// (`zkml_expect_from_model`) come through here, so they agree on the model
    /// for the same reason they always did — one recipe, read twice.
    pub fn from_env_or_zkll() -> Self {
        match std::env::var("ZKML_LLAMA_ZKLL") {
            // EMPTY is refused rather than treated as unset — the same guard
            // `resident_sound_inference_bench` carries, for the same reason: a
            // leftover empty export in a box session's shell would silently run
            // the SYNTHETIC fixture while the session believed otherwise.
            Ok(p) if p.trim().is_empty() => refuse(
                "ZKML_LLAMA_ZKLL is set but EMPTY. That is never an intent: it would have run \
                 the SYNTHETIC FIXTURE while the session believed it was running the real \
                 checkpoint. Unset it for the fixture, or give it the .zkll path.",
            ),
            Ok(p) => Self::from_zkll(&p),
            Err(_) => Self::from_env(),
        }
    }

    /// **THE REAL CHECKPOINT**, decoded by [`crate::stark::weights::load_file`]
    /// and assembled exactly as `examples/resident_sound_inference_bench` does
    /// — same bf16 embedding rows, same `quantized_frac`, same `s_unemb`
    /// descale, same fp8 SiLU table, same
    /// `RopeConfig::llama` (the checkpoint's own `rope_theta` / `rope_scaling`
    /// are NOT read, there as here). That is the whole point: a proof from this
    /// path and a `[LOGITROW]` from the bench are about the same model.
    ///
    /// `ZKML_LAYERS` / `ZKML_SEQ_VARS` / `ZKML_VOCAB_VARS` / `ZKML_Q_HEADS` /
    /// `ZKML_KV_HEADS` TRUNCATE; unset, each takes the file's own value. The
    /// three widths that cannot be sliced without proving a different GEMM —
    /// `ZKML_D_MODEL_VARS`, `ZKML_FF_VARS`, `ZKML_HEAD_VARS` — must MATCH, and a
    /// disagreement is refused BY NAME with exit 2 rather than proved.
    ///
    /// **DIVERGENCE FROM THE BENCH, 2026-09-22**: the embedding table is the
    /// checkpoint's WHOLE tied `tok_emb`, and `token_ids` is the checkpoint's
    /// own prompt or `ZKML_TOKEN_IDS`. The bench still scatters the prompt's
    /// rows into `i % vocab`, which leaves an all-zero row for every token the
    /// prompt did not contain — fine for a one-token prefill claim, fatal for a
    /// generated response, which feeds its own argmaxes back.
    pub fn from_zkll(path: &str) -> Self {
        let m = match crate::stark::weights::load_file(path) {
            Ok(m) => m,
            Err(e) => refuse(&format!("ZKML_LLAMA_ZKLL={path}: {e}")),
        };
        // The grid is set from the statement version before this load (apply_grid_from_env).
        let ocp = crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448;
        if let Err(why) = crate::stark::weights::grid_ok_at(m.fp8_grid.as_deref(), ocp) {
            refuse(&format!("ZKML_LLAMA_ZKLL={path}: {why}"));
        }
        // `dims_from_env` reads `ZKML_FF_VARS` (the SHORT spelling) — see
        // `runtime::SHAPE_SPELLING`. The same spelling is read here, or the
        // refusal below would name a variable the shape does not come from.
        let dims = InferenceDims {
            n_layers: env_or("ZKML_LAYERS", m.n_layer),
            n_s_vars: env_or("ZKML_SEQ_VARS", m.n_seq_vars),
            n_model_vars: env_or("ZKML_D_MODEL_VARS", m.n_model_vars),
            n_ff_vars: env_or("ZKML_FF_VARS", m.n_ff_vars),
            n_dim_vars: env_or("ZKML_HEAD_VARS", m.n_head_vars),
            n_q_heads: env_or("ZKML_Q_HEADS", m.n_q_heads),
            n_kv_heads: env_or("ZKML_KV_HEADS", m.n_kv_heads),
            n_vocab_vars: env_or("ZKML_VOCAB_VARS", m.n_vocab_vars),
        };
        for (name, want, file) in [
            ("ZKML_D_MODEL_VARS", dims.n_model_vars, m.n_model_vars),
            ("ZKML_FF_VARS", dims.n_ff_vars, m.n_ff_vars),
            ("ZKML_HEAD_VARS", dims.n_dim_vars, m.n_head_vars),
        ] {
            if want != file {
                refuse(&format!(
                    "{name}={want} disagrees with {path}, which is {file}. A width is not a knob \
                     on the real checkpoint: slicing it would prove a different GEMM. Unset \
                     {name} to take the file's value."
                ));
            }
        }
        for (name, want, file) in [
            ("ZKML_LAYERS", dims.n_layers, m.n_layer),
            ("ZKML_SEQ_VARS", dims.n_s_vars, m.n_seq_vars),
            ("ZKML_VOCAB_VARS", dims.n_vocab_vars, m.n_vocab_vars),
            ("ZKML_Q_HEADS", dims.n_q_heads, m.n_q_heads),
            ("ZKML_KV_HEADS", dims.n_kv_heads, m.n_kv_heads),
        ] {
            if want > file {
                refuse(&format!(
                    "{name}={want} exceeds {path}, which is {file}. This axis may be TRUNCATED, \
                     never extended — there is nothing in the file to extend it with."
                ));
            }
        }
        let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
        let _ = (df, dh);
        let real_voc = 1usize << m.n_vocab_vars;

        // **WHICH TOKENS.** `ZKML_TOKEN_IDS` (S-class) is the operator's own
        // prompt, comma-separated, padded with the checkpoint's BOS-equivalent
        // (`m.tokens[0]`) and truncated to the window; unset, it is the prompt
        // the export baked in. Read HERE and not in either binary, because the
        // prover and the auditor's producer must derive the same `x0` from the
        // same recipe — one place, read twice (`from_env_or_zkll`'s contract).
        let token_ids: Vec<usize> = match std::env::var("ZKML_TOKEN_IDS") {
            Ok(v) if !v.trim().is_empty() => {
                let mut ids: Vec<usize> = v
                    .split(',')
                    .filter(|t| !t.trim().is_empty())
                    .map(|t| {
                        t.trim().parse::<usize>().unwrap_or_else(|_| {
                            refuse(&format!("ZKML_TOKEN_IDS: {t:?} is not a token id"))
                        })
                    })
                    .collect();
                if ids.len() > s {
                    refuse(&format!(
                        "ZKML_TOKEN_IDS carries {} ids, past the window 2^{} = {s}. The prompt \
                         must fit the sequence it is proved in: raise ZKML_SEQ_VARS or shorten \
                         the message.",
                        ids.len(),
                        dims.n_s_vars
                    ));
                }
                let pad = m.tokens.first().copied().unwrap_or(0);
                ids.resize(s, pad);
                ids
            }
            _ => (0..s).map(|i| m.tokens.get(i).copied().unwrap_or(1)).collect(),
        };
        for (i, &t) in token_ids.iter().enumerate() {
            if t >= vocab {
                refuse(&format!(
                    "token id {t} at position {i} is past the vocabulary 2^{} this run proves. \
                     ZKML_VOCAB_VARS TRUNCATES the checkpoint's table, and a truncated table has \
                     no row for that token — unset it to take the file's own {real_voc}.",
                    dims.n_vocab_vars
                ));
            }
        }

        // **THE WHOLE VOCABULARY'S EMBEDDING TABLE**, not a scatter of the
        // prompt's own rows. Llama-3.2-1B ties the input embedding and the
        // lm_head, so the `.zkll`'s `tok_emb` IS the full bf16 table; the
        // pre-2026-09-22 inversion (`token_ids = i % vocab`, rows scattered
        // into those columns) left every column the prompt did not name at
        // ZERO, so a generated token gathered an all-zero row
        // (`whole-response-built.md` §9.5's caveat).
        let mut w_embed = vec![B::from(0u64); dm * vocab];
        {
            use rayon::prelude::*;
            w_embed.par_chunks_mut(vocab).enumerate().for_each(|(k, col)| {
                for (t, slot) in col.iter_mut().enumerate() {
                    *slot = m.tok_emb[t * dm + k].to_field::<B>();
                }
            });
        }
        // `x0` IS the real bf16 embedding of those ids, and its exponent is read
        // off the FORMAT (mechanism (1), exact) — over the rows the window
        // actually gathers, which is what `validate_exponent_rows` sees.
        let emb: Vec<Bf16> =
            token_ids.iter().flat_map(|&t| m.tok_emb[t * dm..t * dm + dm].to_vec()).collect();
        let x0_frac = crate::scale::quantized_frac(&emb).get();
        // Re-read THROUGH the table, so `prove_embed_gather`'s equality holds by
        // construction rather than by the two agreeing on a formula.
        let x0: Vec<B> = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| w_embed[k * vocab + token_ids[i]])
            .collect();

        let mut unemb = vec![Fp8 { sign: false, exp: 0, mantissa: 0 }; dm * vocab];
        {
            use rayon::prelude::*;
            unemb.par_chunks_mut(vocab).enumerate().for_each(|(c, row)| {
                row.clone_from_slice(&m.w_unemb[c * real_voc..c * real_voc + vocab]);
            });
        }
        // Statement version 3: no weight code may be an OCP E4M3 NaN.
        crate::stmt_v13::refuse_nan_codes("w_unemb", &m.w_unemb);
        for l in &m.layers {
            for t in l.wq.iter().chain(&l.wo).chain(&l.wk).chain(&l.wv) {
                crate::stmt_v13::refuse_nan_codes("attention weights", t);
            }
            for t in [&l.w_gate, &l.w_up, &l.w_down] {
                crate::stmt_v13::refuse_nan_codes("mlp weights", t);
            }
        }
        ToyModel {
            // Version 2: `RopeConfig::llama`; version 3: the checkpoint's own.
            rope: crate::stmt_v13::rope_for(dims.n_s_vars, dims.n_dim_vars, m.rope_theta, m.rope_scaling),
            token_ids,
            w_embed,
            x0,
            x0_frac,
            layers: (0..dims.n_layers)
                .map(|li| {
                    let l = &m.layers[li];
                    ToyLayer {
                        wqs: (0..dims.n_q_heads).map(|h| l.wq[h].clone()).collect(),
                        wos: (0..dims.n_q_heads).map(|h| l.wo[h].clone()).collect(),
                        wks: (0..dims.n_kv_heads).map(|g| l.wk[g].clone()).collect(),
                        wvs: (0..dims.n_kv_heads).map(|g| l.wv[g].clone()).collect(),
                        wgate: l.w_gate.clone(),
                        wup: l.w_up.clone(),
                        wdown: l.w_down.clone(),
                        scales: WeightScales {
                            wq: l.s_wq,
                            wk: l.s_wk,
                            wv: l.s_wv,
                            wo: l.s_wo,
                            gate: l.s_gate,
                            up: l.s_up,
                            down: l.s_down,
                        },
                    }
                })
                .collect(),
            // WALL #5a: the logits are `2^s_unemb` too large without this.
            w_unemb: scaled_weight_field(&unemb, m.s_unemb),
            silu: crate::resident::mlp::sound::silu_public_table::<Fp8>(),
            dims,
        }
    }

    /// One `LayerWeights` per layer, all sharing the one set of tensors.
    pub fn layer_weights<'a>(
        &'a self,
        attn_r: &'a [Vec<B>],
        mlp_rf: &'a [Vec<B>],
    ) -> Vec<LayerWeights<'a>> {
        self.layers
            .iter()
            .enumerate()
            .map(|(l, w)| LayerWeights {
                heads: (0..self.dims.n_q_heads)
                    .map(|h| HeadW { wq: &w.wqs[h], wo: &w.wos[h] })
                    .collect(),
                kv: (0..self.dims.n_kv_heads)
                    .map(|g| KvW { wk: &w.wks[g], wv: &w.wvs[g] })
                    .collect(),
                wgate: &w.wgate,
                wup: &w.wup,
                wdown: &w.wdown,
                silu_table: &self.silu,
                attn_r: &attn_r[l],
                mlp_rf: &mlp_rf[l],
                scales: w.scales,
            })
            .collect()
    }

    /// The field embeddings the prover commits — and the ones the auditor's
    /// producer commits to derive the roots it expects.
    pub fn field_weights(&self) -> Vec<LayerFieldWeights> {
        // `scaled_weight_field(_, 0)` IS `fp8_field` — same `to_field`, no
        // multiply on the `s == 0` path — so the synthetic fixture commits the
        // same bytes as before. See `resident::model::sound::layer_field_weights`,
        // which is this same definition on the prover's side.
        self.layers
            .iter()
            .map(|w| LayerFieldWeights {
                wq: w.wqs.iter().map(|t| scaled_weight_field(t, w.scales.wq)).collect(),
                wo: w.wos.iter().map(|t| scaled_weight_field(t, w.scales.wo)).collect(),
                wk: w.wks.iter().map(|t| scaled_weight_field(t, w.scales.wk)).collect(),
                wv: w.wvs.iter().map(|t| scaled_weight_field(t, w.scales.wv)).collect(),
                gate: scaled_weight_field(&w.wgate, w.scales.gate),
                up: scaled_weight_field(&w.wup, w.scales.up),
                down: scaled_weight_field(&w.wdown, w.scales.down),
            })
            .collect()
    }
}


// ---------------------------------------------------------------------------
// THE `ZKML_R_FRAC` SCREEN — issue #83
// ---------------------------------------------------------------------------

/// The production row-scale target: `scale::ROW_SCALE_TARGET_BITS`, the value
/// every `prove_model_sound` caller in `src/`, the demo and the chat path pass.
/// `zkml_prove_to_file`'s own default is 12 and is LEFT at 12 — changing it
/// would move what the binary proves and make every measurement taken before it
/// non-comparable to every one after (issue #83 option 1, Pierre's call).
pub const PROD_R_FRAC: u32 = crate::scale::ROW_SCALE_TARGET_BITS;

/// The shape at which the row-scale ceiling was MEASURED: real Llama-3.2-1B,
/// `d_model = 2^11`, `d_ff = 2^13`. The screen fires at or above BOTH, and the
/// conjunction is load-bearing — `tests/out_of_process_verify.rs`'s committed-cast
/// fixture runs `d_model = 2^12` with the default `d_ff = 2^3` and proves at
/// `r_frac = 12` today.
pub const REAL_WIDTH_MODEL_VARS: usize = 11;
/// See [`REAL_WIDTH_MODEL_VARS`].
pub const REAL_WIDTH_FF_VARS: usize = 13;

/// **THE MEASURED CEILING AT REAL 1B WIDTH.** `docs/archive/SESSION_LOG.md`
/// (2026-08-13 sweep, L=1, `d_model = 2^11`, `d_ff = 2^13`): `r_frac` 4, 6, 8
/// and 9 prove and verify; 10, 12, 14 and 16 reach `verified == false` only
/// after a COMPLETE prove; 30 finally raises a named refusal. Re-recorded in
/// `docs/findings/field-bound-sweep-2026-09-23.md` row 13.
pub const REAL_WIDTH_MAX_R_FRAC: u32 = 9;

/// The one line a run always prints about the row-scale grid: the value taken,
/// the production value, and how many binades of row-RMS SPREAD the committed
/// magnitude bound has left over at that value.
pub fn r_frac_line(n_model_vars: usize, n_ff_vars: usize, r_frac: u32) -> String {
    let mag = zkml_reduction::committed_rowscale::ROW_SCALE_MAG_BITS;
    format!(
        "[RFRAC] r_frac={r_frac} (ZKML_R_FRAC; production ROW_SCALE_TARGET_BITS={PROD_R_FRAC}) \
         d_model=2^{n_model_vars} d_ff=2^{n_ff_vars} -> the committed row-scale mantissa bound \
         2^{mag} (= r_frac + 1 + log2 row-RMS spread) leaves {spread} binades of SPREAD at this \
         r_frac; measured ceiling at d_model>=2^{REAL_WIDTH_MODEL_VARS} d_ff>=2^\
         {REAL_WIDTH_FF_VARS} is r_frac<={REAL_WIDTH_MAX_R_FRAC}",
        spread = (mag as i64) - 1 - (r_frac as i64),
    )
}

/// **REFUSE A `ZKML_R_FRAC` THE MEASURED CEILING SAYS CANNOT PROVE AT THIS
/// WIDTH — at second zero, instead of as a soundness assert hours in.**
///
/// # Why a WIDTH screen and not a bound
///
/// The exact ceiling is `r_frac + 1 + log2(row-RMS spread) <
/// committed_rowscale::ROW_SCALE_MAG_BITS`. `spread` is `rms_max / rms_min` over
/// the rows of a normalized buffer — a property of the ACTIVATIONS, not of the
/// shape — so it is not knowable until the forward has run, which is the thing
/// this screen exists to avoid paying for. What IS knowable from the public
/// shape is the measured ceiling at that shape, so that is what is screened.
///
/// # Why it is silent below real width
///
/// `r_frac = 12` genuinely proves at the mid shape; it is the ceiling's WIDTH
/// dependence that bites, and the default was chosen at the mid shape. A screen
/// that fired on the toy fixtures would turn the suite red and be deleted by
/// whoever it annoyed first. Everything narrower than `(2^11, 2^13)` is
/// UNSCREENED and behaves exactly as before — the shape sweep this binary exists
/// to run, and the `ZKML_R_FRAC=0` identity-RMSNorm fixture, included.
///
/// # What it does NOT do
///
/// It does not raise `ROW_SCALE_MAG_BITS`, which the overshoot panic itself
/// suggests and which is how `CAUSAL_MASK_MAGNITUDE_LOG2` ended up six bits too
/// small and produced a live wrong-output-verifies (`STATUS.md` §5).
pub fn screen_r_frac(n_model_vars: usize, n_ff_vars: usize, r_frac: u32) -> Result<(), String> {
    let real_width =
        n_model_vars >= REAL_WIDTH_MODEL_VARS && n_ff_vars >= REAL_WIDTH_FF_VARS;
    if !real_width || r_frac <= REAL_WIDTH_MAX_R_FRAC {
        return Ok(());
    }
    Err(format!(
        "ZKML_R_FRAC={r_frac} REFUSED: at d_model=2^{n_model_vars} d_ff=2^{n_ff_vars} (real \
         Llama-3.2-1B width is 2^{REAL_WIDTH_MODEL_VARS}/2^{REAL_WIDTH_FF_VARS}) the measured \
         row-scale ceiling is r_frac<={REAL_WIDTH_MAX_R_FRAC}, and nothing above it proves.\n\
         \n\
         SET `ZKML_R_FRAC={PROD_R_FRAC}`. {PROD_R_FRAC} is `scale::ROW_SCALE_TARGET_BITS`, the \
         production value: every `prove_model_sound` caller in `src/`, the demo and the chat path \
         already pass it. This binary's DEFAULT is 12 and is left at 12 on purpose — changing it \
         would move what the binary proves and make past measurements non-comparable (#83).\n\
         \n\
         MEASURED at real 1B widths, L=1 (`docs/archive/SESSION_LOG.md` 2026-08-13; \
         `docs/findings/field-bound-sweep-2026-09-23.md` row 13): r_frac 4/6/8/9 prove and \
         verify; 10/12/14/16 reach `verified == false` only AFTER a complete prove; the committed \
         (private-weights) arm instead panics inside `committed_rowscale::range_witness` with \
         `row-scale column entry .. not an ODD integer in [1, 2^20)`. That panic names a \
         SOUNDNESS CONSTANT and not this flag, which is why on 2026-09-26 it was read as a \
         soundness wall blocking the reference cell: it cost a box trip and a mis-scoped issue \
         (#81). It was an unset environment variable.\n\
         \n\
         DO NOT raise `committed_rowscale::ROW_SCALE_MAG_BITS` to get past this. That width is \
         DERIVED (`r_frac + 1 + log2 row-RMS spread`); widening a soundness bound so a run gets \
         further is how `CAUSAL_MASK_MAGNITUDE_LOG2` ended up six bits too small and produced a \
         live wrong-output-verifies (`STATUS.md` §5).\n\
         \n\
         r_frac costs about 2.2% of proof size across its whole usable range \
         (`docs/archive/SHAPE_SWEEP.md` §5), so lowering it is nearly free."
    ))
}

#[cfg(test)]
mod r_frac_screen_tests {
    use super::*;

    /// **THE GATE for issue #83.** The screen fires where the ceiling was
    /// measured, and nowhere else — in particular not at the toy widths the
    /// existing suite runs, which would turn the whole suite red.
    #[test]
    fn the_r_frac_screen_fires_at_real_1b_width_and_nowhere_else() {
        const REAL: (usize, usize) = (REAL_WIDTH_MODEL_VARS, REAL_WIDTH_FF_VARS);
        // FIRES: real 1B width at the binary's own default — the exact
        // configuration that cost the box trip on 2026-09-26.
        let err = screen_r_frac(REAL.0, REAL.1, 12)
            .expect_err("r_frac=12 at real 1B width is the #83 refusal");
        assert!(err.contains("ZKML_R_FRAC=6"), "the message must name the fix:\n{err}");
        assert!(err.contains("ROW_SCALE_TARGET_BITS"), "…and where 6 comes from:\n{err}");
        assert!(err.contains("ROW_SCALE_MAG_BITS"), "…and the bound not to raise:\n{err}");
        // Every value measured above the ceiling at real width, and wider still.
        for rf in [10u32, 12, 14, 16, 20, 30] {
            assert!(screen_r_frac(REAL.0, REAL.1, rf).is_err(), "r_frac={rf} at real width");
            assert!(screen_r_frac(12, 14, rf).is_err(), "r_frac={rf} past real width");
        }

        // DOES NOT FIRE at the production value, at any shape.
        for (dm, df) in [(2usize, 3usize), (6, 7), (7, 6), (11, 13), (12, 14)] {
            assert!(screen_r_frac(dm, df, PROD_R_FRAC).is_ok(), "r_frac=6 must never refuse");
        }
        // …nor anywhere inside the band measured to prove at real width.
        for rf in [0u32, 4, 6, 8, 9] {
            assert!(screen_r_frac(REAL.0, REAL.1, rf).is_ok(), "r_frac={rf} proves at real width");
        }
        // …nor at any shape `tests/out_of_process_verify.rs` drives this binary
        // with, at the binary's DEFAULT r_frac and at the `ZKML_R_FRAC=0`
        // identity-RMSNorm fixture. The last pair is the committed-cast arm
        // (`the_committed_cast_ftree_arm_verifies_out_of_process_where_it_engages`,
        // seq 2^6 × d_model 2^12 with the DEFAULT d_ff 2^3) and it is why the
        // screen is a CONJUNCTION: on `d_model` alone it refused a fixture that
        // proves, and the suite went red.
        for (dm, df) in [(2usize, 3usize), (3, 3), (6, 7), (7, 3), (7, 6), (10, 13), (12, 3)] {
            for rf in [0u32, 12] {
                assert!(screen_r_frac(dm, df, rf).is_ok(), "suite shape 2^{dm}/2^{df} rf={rf}");
            }
        }
    }

    /// The always-on line states the arm and the head-room the committed bound
    /// leaves for the row-RMS spread — 7 binades at 12, 13 at the production 6,
    /// against a real-checkpoint spread measured past 2^7 (the `1140251`
    /// overshoot). It is printed on EVERY run, refused or not.
    #[test]
    fn the_r_frac_line_states_the_arm_and_its_headroom() {
        let l = r_frac_line(11, 13, 12);
        assert!(l.starts_with("[RFRAC] r_frac=12"), "{l}");
        assert!(l.contains("7 binades"), "20 - 1 - 12 = 7:\n{l}");
        assert!(r_frac_line(11, 13, PROD_R_FRAC).contains("13 binades"), "20 - 1 - 6 = 13");
    }
}
