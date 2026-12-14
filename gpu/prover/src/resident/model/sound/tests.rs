#![cfg(test)]
use super::*;
// Named here rather than at module scope: the production half of this file
// no longer uses them (the verifier that did crossed to `zkml-reduction`),
// and a module-scope import the gates alone need is an unused-import warning
// in every non-test build.
use crate::bf16::Bf16;
use crate::hash_pcs::LigeroProofExt;
use crate::matmul::EvalClaim;
use crate::resident::attn::sound::AttnCommitments;
use crate::resident::layer_sound::LayerProof;
use crate::resident::head::sound::{verify_resident_head_sound, SoundHeadProof};
use crate::scale::Frac;
use crate::resident::attn::block::{HeadW, KvW};
use crate::resident::model::faithful_inference::faithful_inference_reference;
use crate::sumcheck_ext::eval_base_at_ext;

// `no_hiding_pad()` USED TO BE HERE, and the twelve `let _no_pad = ...` lines
// that called it are gone with it.
//
// It turned the pad off for the caller's scope, because the pad was ON BY
// DEFAULT (`ZKML_PCS_HIDE`) and draws fresh OS entropy per commitment — which
// enters `v`, and `v` is absorbed BEFORE the query squeeze, so two runs of the
// same computation legitimately produced different transcripts. The A/B
// equality gates (`ckpt_is_fs_neutral`, `spilling_is_fs_neutral`, the
// inline-row-scale pair, the per-tensor-scale gate, the batch-axis gate,
// `whole_model_inference_chains_to_committed_x0`) and the FS goldens all had
// to scope themselves out of it.
//
// There is no default any more: hiding is a per-commitment argument, the
// prove path takes a `HidingPolicy`, and the wrappers read `ZKML_HIDE`, which
// is empty unless a caller asks. So these gates run in the arm they always
// meant to run in, and say so by not saying anything.
//
// **THE OWED COVERAGE IS UNCHANGED AND IS RESTATED HERE.** `ckpt_is_fs_neutral`
// and `spilling_is_fs_neutral` still assert neutrality only in the arm WITHOUT
// a pad. Per-commitment hiding does not repay that debt and was never going to:
// what those two need is an equality across ONE draw of pad entropy, i.e. a
// SEEDED pad, and `fresh_pad` draws from the OS by design. `LIGERO_HIDING_STATUS.md`
// carries it.

struct Owned {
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

fn fp8_field(w: &[Fp8]) -> Vec<B> {
    w.iter().map(|q| q.to_field::<B>()).collect()
}

// -----------------------------------------------------------------------
// THE SHARED SOUND-INFERENCE FIXTURE (`pub(crate)`).
//
// `whole_model_rejects_tampered_logits_claim` used to carry this setup
// inline. `crate::proof_wire` needs the SAME honest proof to serialize, and
// two copies of a fixture drift — this repo has the scar tissue. So the
// construction lives once, here, and both callers take it.
// -----------------------------------------------------------------------

/// Everything needed to drive `prove_model_sound`, owned in one place.
pub(crate) struct SoundFxInputs {
    pub dims: InferenceDims,
    pub o: Owned,
    pub w_unemb: Vec<Fp8>,
    /// THE EMBEDDING TABLE (`dm × vocab`) and THE PROMPT. `x0` is their
    /// gather, so a test that edits either without rebuilding `x0` is a test
    /// whose proof will not verify — deliberately, since that IS the binding.
    pub w_embed: Vec<Fp8>,
    pub token_ids: Vec<usize>,
    /// Where the response starts. The whole sequence is prompt, so `R = 1` at
    /// the last position — the one-token claim, as everywhere.
    pub prompt_len: usize,
    pub rope_cfg: RopeConfig,
    pub x0: Vec<B>,
    pub x0_frac: u32,
    pub label: &'static [u8],
    pub pcs: LigeroPcs,
    pub attn_r: Vec<Vec<B>>,
    /// The HEAD's row scale. Separate from `o.r` (the per-layer one) only so
    /// the degenerate-`final_rf` gate can move one without the other.
    pub head_rf: Option<Vec<B>>,
    /// The MLP half's row scale, same trick for the degenerate-`mlp_rf` gate.
    /// `attn_r` must stay honest or the attention half's screen refuses first
    /// and the gate would pass for the wrong reason.
    pub mlp_rf: Option<Vec<B>>,
    /// **`SeqInput::row_scale_bits`.** `None` — the fixture's FIXED scales,
    /// which is what every gate here was calibrated on — or `Some(bits)`, the
    /// SHIPPED default, where the forward derives every site's scale from the
    /// buffer that site normalizes. The row-scale sweep of generation is the
    /// only caller that moves it.
    pub row_scale_bits: Option<u32>,
}


/// **THE TOKEN FIXTURE for gates that build their own `x0`.**
///
/// A `prove_model_sound` gate now has to hand in an embedding table and a
/// prompt whose gather IS its `x0`. Most of these gates are about something
/// else entirely — a forged SiLU, a swapped KV head, an exponent drift — and
/// rebuilding their `x0` would change the numerics the gate was calibrated
/// on. So this INVERTS the problem: given the `x0` the gate already has, it
/// produces the table and the prompt that gather to exactly it.
///
/// `ids[i] = i` and `E[k][i] = x0[i][k]`, columns past `S` left zero. Requires
/// `S <= vocab`, which every fixture here satisfies. The prompt is degenerate
/// (the identity) and that is fine HERE: these gates test the reduction, and
/// the binding's own gates (`sound_fx_inputs`, the toy model, the negative
/// arms) use a real non-degenerate prompt.
pub(crate) fn embed_table_for(x0: &[B], dims: InferenceDims) -> (Vec<B>, Vec<usize>) {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    assert!(s <= vocab, "embed_table_for needs S <= vocab (got {s} > {vocab})");
    assert_eq!(x0.len(), s * dm, "embed_table_for: x0 shape");
    let mut e = vec![B::from(0u64); dm * vocab];
    for i in 0..s {
        for k in 0..dm {
            e[k * vocab + i] = x0[i * dm + k];
        }
    }
    (e, (0..s).collect())
}

/// The fixture's LEGACY table — a repeating `0, 0.5, 1.0` staircase, which
/// is not SiLU and not any other nonlinearity. Exposed so the boundary's
/// forged-nonlinearity gate can hand it in deliberately.
pub(crate) fn sound_fx_inputs_silu_table() -> Vec<B> {
    (0..crate::resident::mlp::sound::SILU_TABLE_LEN)
        .map(|i| Bf16::quantize(((i + 8) % 3) as f64 * 0.5).to_field::<B>())
        .collect()
}

pub(crate) fn sound_fx_inputs() -> SoundFxInputs {
    sound_fx_inputs_at(InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    })
}

/// [`sound_fx_inputs`] at a caller's shape. The default shape has
/// `d_head == d_model`, which makes the two REQUANT DOMAINS the same width and
/// therefore cannot see the lever at all; `n_dim_vars < n_model_vars` is what
/// separates them.
pub(crate) fn sound_fx_inputs_at(dims: InferenceDims) -> SoundFxInputs {
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let r = vec![B::from(1u64); s];
    let o = Owned {
        wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, h + 1)).collect(),
        wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, h + 2)).collect(),
        wks: (0..dims.n_kv_heads).map(|_| mk(dm * dh, 3)).collect(),
        wvs: (0..dims.n_kv_heads).map(|_| mk(dm * dh, 4)).collect(),
        wgate: mk(dm * df, 5),
        wup: mk(dm * df, 6),
        wdown: mk(df * dm, 7),
        // THE PUBLIC NONLINEARITY, not a staircase. Since 2026-08-04 the
        // auditor boundary DERIVES the SiLU table from a one-byte format tag
        // (`LayerStatement::silu_format`), so a fixture whose "SiLU" is a
        // repeating 0, 0.5, 1.0 has no statement to make — `statement_of`
        // refuses it, which is the gate in `verifier_boundary`.
        silu: crate::resident::mlp::sound::silu_public_table::<Fp8>(),
        r: r.clone(),
    };
    let w_embed = mk(dm * vocab, 98);
    let w_embed_f = fp8_field(&w_embed);
    let token_ids: Vec<usize> = (0..s).map(|i| (i * 3 + 1) % vocab).collect();
    // `x0` IS THE GATHER now. It used to be `(i % 3)` at frac 4 — a free
    // matrix, which is exactly what the input binding was missing.
    let x0: Vec<B> = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| w_embed_f[k * vocab + token_ids[i]])
        .collect();
    let x0_frac = crate::scale::leaf_frac(&w_embed_f).expect("fp8 leaf").get();
    SoundFxInputs {
        dims,
        o,
        w_unemb: mk(dm * vocab, 99),
        w_embed,
        token_ids,
        prompt_len: s,
        rope_cfg: RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0),
        x0,
        x0_frac,
        // THE PROTOCOL LABEL, not a fixture nickname. Since 2026-08-05 the
        // statement carries no `transcript_label` and the auditor seeds from
        // this constant, so a fixture that crosses the boundary must have
        // PROVEN under it — `verifier_boundary::statement_of` refuses to make
        // a statement about a run that did not.
        label: zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL,
        pcs: LigeroPcs::shipped(),
        attn_r: vec![r],
        head_rf: None,
        mlp_rf: None,
        row_scale_bits: None,
    }
}

impl SoundFxInputs {
    /// Swap the layer's SiLU table. The fixture's honest table is the PUBLIC
    /// one (`silu_public_table`); this is how the forged-nonlinearity gate
    /// gets a table that is not a nonlinearity anybody defined.
    pub(crate) fn with_silu(mut self, t: Vec<B>) -> Self {
        self.o.silu = t;
        self
    }
    /// **RED TEAM (`crate::activation_leak`).** A fresh PROMPT, with the
    /// embedding table and the token ids rebuilt so the gather binding still
    /// holds. Since the input binding landed
    /// (`resident/embed_scatter_sound.rs:209`) a test may not simply
    /// overwrite `x0`: the proof would not verify, which is the binding
    /// doing its job.
    ///
    /// The table is `embed_table_for`'s inversion done in `Fp8`: column `i`
    /// of `E` is row `i` of the desired `x0`, `ids[i] = i`, columns past `S`
    /// zero. Values stay on the fixture's own grid (multiples of `0.5`), so
    /// `x0_frac` does not move.
    pub(crate) fn with_prompt(self, seed: u64) -> Self {
        self.with_prompt_ulp(seed, 1)
    }

    /// [`SoundFxInputs::with_prompt`] on an embedding grid of `2^-ulp_log2`
    /// instead of the historical `0.5`. `1` reproduces it exactly.
    ///
    /// **THE ONE FIXTURE KNOB THAT MOVES `v_pre_frac`.** The chain is
    /// `x_frac = leaf_frac(E)`, `n1_frac = x_frac` at `r = 1`, and
    /// `v_pre_frac = n1_frac + frac(Wv)`
    /// (`resident/model/faithful_inference.rs:702`). MEASURED on the stock fixture:
    /// `1 + 6 = 7`, below Design L's `COMMITTED_CAST_FRAC_MIN = 10`, so the
    /// `attn.v_pre` cast site cannot take the committed discharge and
    /// `activation_leak`'s treatment arms still publish `V`. At
    /// `ulp_log2 = 5` it is `5 + 6 = 11` and the site clears —
    /// `exposure_3_the_committed_cast_and_the_exponent_ledger_do_not_compose`
    /// already shows the same thing from the other side, by raising `r_frac`.
    ///
    /// Magnitudes shrink with the grid, which is the trap
    /// `prove_realistic_dims` records ("MAGNITUDE matters as much as the frac,
    /// and getting it wrong is SILENT"): at `ulp_log2 = 5` the sixteen
    /// embedding values are `k·2^-5 ∈ [0, 0.47]`, still well above fp8's own
    /// `2^-9` floor, so nothing underflows to zero.
    pub(crate) fn with_prompt_ulp(mut self, seed: u64, ulp_log2: u32) -> Self {
        let (s, dm, vocab) = (self.dims.s(), self.dims.dm(), self.dims.vocab());
        assert!(s <= vocab, "with_prompt needs S <= vocab (got {s} > {vocab})");
        let ulp = f64::exp2(-(ulp_log2 as f64));
        let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut e = vec![Fp8::quantize(0.0); dm * vocab];
        for i in 0..s {
            for k in 0..dm {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                e[k * vocab + i] = Fp8::quantize((st % 16) as f64 * ulp);
            }
        }
        let ef = fp8_field(&e);
        let ids: Vec<usize> = (0..s).collect();
        self.x0 = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| ef[k * vocab + ids[i]])
            .collect();
        self.x0_frac = crate::scale::leaf_frac(&ef).expect("fp8 leaf").get();
        self.w_embed = e;
        self.token_ids = ids;
        self
    }
    /// **RED TEAM (`crate::activation_leak`).** Reseed every layer weight
    /// from a deterministic PRNG over the SAME dyadic grid the stock fixture
    /// uses (multiples of 0.5, so not one exponent in the ledger moves).
    ///
    /// The stock weights are a repeating `0, 0.5, 1.0` staircase, which makes
    /// EVERY projection rank 3 whatever the prompt is — measured. A
    /// weight-extraction attack run against that would be measuring the
    /// fixture's degeneracy, not the protocol's leak. Nothing else changes,
    /// and no existing gate calls this, so no pinned constant moves.
    pub(crate) fn with_random_weights(mut self, seed: u64) -> Self {
        let mut s = seed | 1;
        let mut mk = |n: usize| -> Vec<Fp8> {
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    // {-1.5, -1.0, -0.5, 0.5, 1.0, 1.5} — exact at frac 1,
                    // exactly like the staircase, but not structured.
                    let k = (s % 6) as i64;
                    Fp8::quantize(if k < 3 { (k - 3) as f64 * 0.5 } else { (k - 2) as f64 * 0.5 })
                })
                .collect()
        };
        let (dm, df, dh) = (self.dims.dm(), self.dims.df(), self.dims.dh());
        self.o.wqs = (0..self.o.wqs.len()).map(|_| mk(dm * dh)).collect();
        self.o.wos = (0..self.o.wos.len()).map(|_| mk(dh * dm)).collect();
        self.o.wks = (0..self.o.wks.len()).map(|_| mk(dm * dh)).collect();
        self.o.wvs = (0..self.o.wvs.len()).map(|_| mk(dm * dh)).collect();
        self.o.wgate = mk(dm * df);
        self.o.wup = mk(dm * df);
        self.o.wdown = mk(df * dm);
        self
    }
    /// **THE PROMPT AND THE CLAIMED SPAN**, with `x0` rebuilt as the GATHER of
    /// `ids` out of THIS fixture's own embedding table — the identity
    /// `prove_embed_gather` asserts, and the reason a generation loop can move
    /// an id and stay provable. Generic over the fixture so a randomised one
    /// (`with_random_weights` / `with_prompt`) can be generated into as well;
    /// `whole_response_fx_with` is this method on the stock whole-response
    /// fixture.
    pub(crate) fn with_ids(mut self, ids: &[usize], prompt_len: usize) -> Self {
        let (s, dm, vocab) = (self.dims.s(), self.dims.dm(), self.dims.vocab());
        assert_eq!(ids.len(), s, "one id per sequence position");
        assert!(prompt_len >= 1 && prompt_len <= s, "the span must fit the window");
        let we = fp8_field(&self.w_embed);
        self.token_ids = ids.to_vec();
        self.x0 = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| we[k * vocab + self.token_ids[i]])
            .collect();
        self.prompt_len = prompt_len;
        self
    }

    /// Override the HEAD's row scale only — see [`SoundFxInputs::head_rf`].
    pub(crate) fn with_head_rf(mut self, r: Vec<B>) -> Self {
        self.head_rf = Some(r);
        self
    }
    pub(crate) fn head_rf(&self) -> &[B] {
        self.head_rf.as_deref().unwrap_or(&self.o.r)
    }
    /// Override the MLP half's row scale only — see [`SoundFxInputs::mlp_rf`].
    pub(crate) fn with_mlp_rf(mut self, r: Vec<B>) -> Self {
        self.mlp_rf = Some(r);
        self
    }
    pub(crate) fn mlp_rf(&self) -> &[B] {
        self.mlp_rf.as_deref().unwrap_or(&self.o.r)
    }
    /// Stack `n` copies of the fixture's single layer. Only the FS golden
    /// gate uses this, to prove the fingerprint is shape-dependent (a
    /// defect that only shows up at depth cannot hide at L=1).
    pub(crate) fn with_layers(mut self, n: usize) -> Self {
        self.dims.n_layers = n;
        self.attn_r = vec![self.o.r.clone(); n];
        self
    }
    pub(crate) fn weights(&self) -> Vec<LayerWeights<'_>> {
        (0..self.dims.n_layers)
            .map(|_| LayerWeights {
                heads: (0..self.dims.n_q_heads)
                    .map(|h| HeadW { wq: &self.o.wqs[h], wo: &self.o.wos[h] })
                    .collect(),
                kv: (0..self.dims.n_kv_heads)
                    .map(|g| KvW { wk: &self.o.wks[g], wv: &self.o.wvs[g] })
                    .collect(),
                wgate: &self.o.wgate,
                wup: &self.o.wup,
                wdown: &self.o.wdown,
                silu_table: &self.o.silu,
                attn_r: &self.o.r,
                mlp_rf: self.mlp_rf(),
                scales: crate::scale::WeightScales::NONE,
            })
            .collect()
    }
    pub(crate) fn field_weights(&self) -> Vec<LayerFieldWeights> {
        let one = || LayerFieldWeights {
            wq: self.o.wqs.iter().map(|w| fp8_field(w)).collect(),
            wo: self.o.wos.iter().map(|w| fp8_field(w)).collect(),
            wk: self.o.wks.iter().map(|w| fp8_field(w)).collect(),
            wv: self.o.wvs.iter().map(|w| fp8_field(w)).collect(),
            gate: fp8_field(&self.o.wgate),
            up: fp8_field(&self.o.wup),
            down: fp8_field(&self.o.wdown),
        };
        (0..self.dims.n_layers).map(|_| one()).collect()
    }
    /// **THE GENERATING PROVER** — `SeqInput::generate`, the shipped path under
    /// `ZKML_GENERATE=1` / `ZKML_RIW=1`. `self.token_ids` is read as the PROMPT
    /// (its first `prompt_len` entries) and `self.x0` is ignored; the prover
    /// runs the first `R-1` greedy steps on its own pipeline and its capturing
    /// forward is step `R`.
    ///
    /// The streamed ids come back too, so a gate can assert the stream IS the
    /// claim rather than trusting it.
    pub(crate) fn prove_generating(&self, prompt_len: usize) -> (ModelSoundOutcome, Vec<usize>) {
        self.prove_generating_eos(prompt_len, &[])
    }

    /// [`Self::prove_generating`] with a non-empty EOS STOP SET: generation ends
    /// at the first token in it, inclusive, and the claimed span ends there
    /// instead of at the window end.
    pub(crate) fn prove_generating_eos(
        &self,
        prompt_len: usize,
        eos_ids: &[usize],
    ) -> (ModelSoundOutcome, Vec<usize>) {
        let mlp_rf = vec![self.mlp_rf().to_vec(); self.dims.n_layers];
        let weights = self.weights();
        let streamed = std::cell::RefCell::new(Vec::<usize>::new());
        let out = {
            let on_token = |t: usize, _secs: f64| streamed.borrow_mut().push(t);
            let seq = SeqInput {
                x0: &self.x0,
                weights: &weights,
                final_rf: self.head_rf(),
                attn_r: &self.attn_r,
                mlp_rf: &mlp_rf,
                ids: &self.token_ids,
                prompt_len,
                row_scale_bits: self.row_scale_bits,
                eos_ids,
                generate: Some(&on_token),
            };
            let (mut outs, committed) = crate::resident::model::sound::prove_model_sound_batch(
                &self.pcs, &[seq], self.x0_frac, self.field_weights(),
                fp8_field(&self.w_embed), fp8_field(&self.w_unemb), &self.rope_cfg, self.dims,
                self.label, false,
            );
            let mut o = outs.pop().expect("one sequence in, one outcome out");
            o.committed = committed;
            o
        };
        (out, streamed.into_inner())
    }

    pub(crate) fn prove(&self) -> ModelSoundOutcome {
        let mlp_rf = vec![self.mlp_rf().to_vec(); self.dims.n_layers];
        prove_model_sound(
            &self.pcs,
            &self.x0,
            self.x0_frac,
            &self.weights(),
            self.field_weights(),
            fp8_field(&self.w_embed),
            &self.token_ids,
            self.prompt_len,
            fp8_field(&self.w_unemb),
            self.head_rf(),
            &self.attn_r,
            &mlp_rf,
            &self.rope_cfg,
            self.dims,
            self.label,
            false,
            self.row_scale_bits,
        )
    }
    /// The token binding this fixture's proofs are about, for the ~30
    /// `verify_model_sound` call sites.
    pub(crate) fn tok<'a>(&'a self, out: &'a ModelSoundOutcome) -> TokenBinding<'a> {
        TokenBinding {
            w_embed_c: &out.w_embed_c,
            w_unemb_frac: out.w_unemb_frac,
            ids: Some(&self.token_ids),
            out: &out.out,
        }
    }
    /// The handle-free public statement of `out`, built the way the auditor
    /// boundary requires (public SiLU tables and leaf exponents come from THIS
    /// fixture's weights, never from `out.caps`).
    pub(crate) fn statement(
        &self,
        out: &ModelSoundOutcome,
    ) -> zkml_verifier::sound_inference::SoundInferenceStatement {
        let weights = self.weights();
        let silu_tbls: Vec<&[B]> = weights.iter().map(|w| w.silu_table).collect();
        let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
        crate::verifier_boundary::statement_of(
            &self.pcs,
            self.label,
            &out.x0_c,
            self.x0_frac,
            &out.w_unemb_c,
            out.w_unemb_frac,
            &out.w_embed_c,
            // THE ARM IS THE RUN'S, not this helper's: a fixture proved under
            // `ZKML_PRIVATE_PROMPT` must get a statement that names no prompt,
            // or `shape_ok`/the gather-arm match refuses its own proof.
            (!out.private_prompt).then_some(&self.token_ids[..]),
            &out.out,
            out.hide_activations,
            &out.committed,
            &out.views,
            &silu_tbls,
            &leaves,
            out.adims,
            out.ldims,
            out.hdims,
            out.logits_value,
            &self.rope_cfg)
    }
}

// =======================================================================
// THE TOKEN BINDING, END TO END
// =======================================================================

/// **WHAT A VERIFIER CAN NOW CONCLUDE, and what it refuses.**
///
/// Before this pass an accepted `.zkp` established that some assignment was
/// consistent with roots the file itself chose. It named no input and no
/// output: `argmax` did not occur in the verifier crate, `logits_value` was a
/// single `Fe2` never compared to anything, and no embedding-gather argument
/// ran on the inference path.
///
/// This gate is the whole claim in one place. The honest statement carries a
/// PROMPT and a COMPLETION, and every way of renaming either is REFUSED by
/// the handle-free out-of-process verifier — not by a manifest comparison,
/// which is `ModelExpectation::check`'s job, but by the reduction.
///
/// **WHAT IT DOES NOT ESTABLISH, stated because an earlier draft of this
/// comment over-claimed.** Every field mutated below is ABSORBED, so each
/// refusal here is Fiat-Shamir divergence: the challenge stream moves and the
/// first sum-check fails. That is a real property — it is what makes an
/// auditor's expectation file worth holding — but it does not on its own show
/// that the GATHER binds the prompt or that the INDEX TIE binds the
/// completion, because a statement mutation never reaches either check. The
/// three gates that do isolate them, each against a fully consistent forging
/// prover and each with a mutation control:
///
/// * [`an_x0_that_is_not_the_embedding_of_the_declared_prompt_cannot_be_proven`]
/// * `resident::embed_scatter_sound::tests::a_forged_prompt_rejects_and_the_public_onehot_check_is_the_only_thing_catching_it`
/// * `resident::head::sound::tests::a_forged_output_token_rejects_and_the_index_tie_is_the_only_thing_catching_it`
#[test]
fn the_boundary_refuses_a_statement_that_renames_the_prompt_or_the_completion() {
    type Stmt = zkml_verifier::sound_inference::SoundInferenceStatement;
    let fx = sound_fx_inputs();
    let out = fx.prove();
    assert!(out.verified, "control: the honest proof verifies in process");
    let stmt = fx.statement(&out);
    assert!(stmt.shape_ok(), "the honest statement passes its own structural screen");
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "control: the handle-free boundary ACCEPTS the honest proof"
    );

    // The statement says what we think it says. Without this the mutations
    // below could all be refusing a statement that was already wrong.
    assert_eq!(
        stmt.token_ids,
        Some(fx.token_ids.iter().map(|&i| i as u32).collect::<Vec<u32>>()),
        "the statement's prompt is the one the run was about"
    );
    assert_eq!(stmt.prompt_len as usize, fx.prompt_len, "…with the whole sequence as prompt");
    assert_eq!(
        stmt.response.iter().map(|&t| t as usize).collect::<Vec<usize>>(), out.out.response,
        "…and the response is the argmax chain the head derived"
    );
    // …and the completion agrees with an INDEPENDENT argmax over the
    // materialized logits row, computed without the proof.
    let vocab = fx.dims.vocab();
    let last = out.out.pos(out.out.len() - 1);
    let row = &out.logits[last * vocab..(last + 1) * vocab];
    assert_eq!(
        Some(out.out.response[out.out.len() - 1]),
        crate::resident::head::sound::row_argmax(
            row,
            out.proof.final_rf[last],
            out.caps.last().map_or(fx.x0_frac, |c| c.x3_frac),
            out.w_unemb_frac,
        ),
        "the claimed token is the row's argmax"
    );

    let mutations: [(&str, fn(&mut Stmt)); 6] = [
        // INPUT SIDE.
        ("one token id", |s| s.token_ids.as_mut().expect("public arm")[0] ^= 1),
        ("the prompt reversed", |s| s.token_ids.as_mut().expect("public arm").reverse()),
        ("the embedding table", |s| s.w_embed_root[0] ^= 1),
        // OUTPUT SIDE.
        ("the completion", |s| {
            s.response[0] = (s.response[0] + 1) % (1u32 << s.dims.n_vocab_vars)
        }),
        ("the position it is claimed at", |s| s.prompt_len = 1),
        ("the logits claim", |s| s.logits_value[0] = s.logits_value[0].wrapping_add(1)),
    ];
    for (what, mutate) in mutations {
        let mut bad = stmt.clone();
        mutate(&mut bad);
        assert_ne!(bad, stmt, "the `{what}` mutation must actually change the statement");
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
            "a statement that renames {what} must be REFUSED"
        );
    }
}

/// **`x0` MUST BE THE GATHER.** A prover whose committed input is not the
/// embedding of the prompt it declares cannot produce an accepted proof.
///
/// This is the other half of the input binding and it is the half a
/// statement-level mutation cannot reach: here the PROVER is the one out of
/// step, and the gather sum-check's claimed sum is what refuses it. In a
/// debug build the prover's own `debug_assert` fires first, which is also a
/// refusal — hence `catch_unwind`, the same shape
/// `sound_head_rejects_unchained_normed` uses.
#[test]
fn an_x0_that_is_not_the_embedding_of_the_declared_prompt_cannot_be_proven() {
    let fx = sound_fx_inputs();
    let mut bad = fx;
    bad.x0[0] += B::from(1u64); // one element off the gather, nothing else
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let accepted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| bad.prove().verified))
        .unwrap_or(false);
    std::panic::set_hook(prev);
    assert!(
        !accepted,
        "an `x0` that is not `gather(w_embed, token_ids)` must not produce an accepted proof"
    );
}

// =======================================================================
// THE FIAT–SHAMIR FINGERPRINT GOLDEN GATE
//
// ####################################################################
// #  EVERY PINNED FS CONSTANT IN THIS REPO LIVES IN THIS ONE BLOCK.  #
// #                                                                  #
// #  Three tables, deliberately separate, so a change to a GATED     #
// #  feature can never move the DEFAULT path's constants:            #
// #                                                                  #
// #    FS_GOLDEN            version 0, `sound_fx_inputs`, L = 1, 2   #
// #    FS_GOLDEN_TWINS      version 0, the coverage twins            #
// #    FS_GOLDEN_SATURATING the one gated row this branch owns       #
// #                                                                  #
// #  WHO LAST MOVED THEM                                             #
// #    ALL FOUR (and FS_GOLDEN_TRAIN, but NOT FS_GOLDEN_FAITHFUL_EXT)#
// #    by THE HEAD-DOMAIN REQUANT BECOMING THE DEFAULT (F1,          #
// #    2026-09-17, Pierre's product decision). NO WIRE VERSION BUMP: #
// #    no byte of the layout moved and the accept set did not move   #
// #    either - both requant domains were always accepted and the    #
// #    verifier DERIVES which one ran from the validated ledger row  #
// #    `attn.avn`. What moved is the CODE DEFAULT, so the fixtures   #
// #    prove a different model arithmetic and their transcripts move #
// #    with it. FS_GOLDEN_FAITHFUL_EXT is the CONTROL: the faithful  #
// #    family is not resident, never calls `requant_head_domain`,    #
// #    and is MEASURED unmoved. The control in the OTHER direction   #
// #    is measured too - under `ZKML_REQUANT_HEAD_DOMAIN=0` all six  #
// #    hold their 2026-09-05 digests exactly, which is what says the #
// #    break is confined to the requant domain.                      #
// #    Before that:                                                  #
// #    ALL FOUR (and FS_GOLDEN_TRAIN, but NOT FS_GOLDEN_FAITHFUL_EXT)#
// #    by the PUBLIC CAUSAL MASK FACTORISATION, wire VERSION 8 -> 9, #
// #    2026-08-31. The five that moved all run the RESIDENT          #
// #    attention cover, whose block reveal absorbs the residual      #
// #    `rho` in place of the mask-laden delta. FS_GOLDEN_FAITHFUL_EXT#
// #    is the CONTROL: not resident, no causal mask at its wide-exp  #
// #    sites, and `absorb_i64s` is byte-for-byte `absorb_u64s` on a  #
// #    non-negative value — MEASURED unmoved, which is what says the #
// #    break is confined to the mask.                                #
// #    Before that:                                                  #
// #    ALL FOUR (and FS_GOLDEN_TRAIN, FS_GOLDEN_FAITHFUL_EXT):       #
// #    the f64 TABLE DIGEST break, wire VERSION 5 -> 6, 2026-08-21.  #
// #    Every fixture in every table runs a softmax, so every one of  #
// #    the six moved; NONE of them should not have.                  #
// #    …then THESE FOUR AGAIN (not TRAIN, not FAITHFUL_EXT) by the   #
// #    fused-opening root absorb in the same break: only the         #
// #    RESIDENT attention path opens committed head weights, and     #
// #    training runs `AttnWeightSide::Virtual` while the `_ext`      #
// #    faithful family is not resident at all.                       #
// #    …then ALL SIX AGAIN by the 8-bit lookup-perm packing in the   #
// #    same break: every family runs an MLP SiLU lookup.             #
// #    Before that: FS_GOLDEN / TWINS / SATURATING / V1 by the       #
// #    opening-batching break (wire VERSION 4 -> 5, a1b0960).        #
// #                                                                  #
// #  ELSEWHERE. `FS_GOLDEN_V1` on branch `ccast-u-bound-fix` pins    #
// #  the committed cast (L=1, L=2) and the row-scale certificate.    #
// #  This block deliberately does NOT duplicate it; on merge the     #
// #  four tables sit side by side and stay separate.                 #
// #                                                                  #
// #  MERGE NOTE. Branches in flight move constants under these       #
// #  feet: the opening-batching break takes wire VERSION 4 -> 5 and  #
// #  re-pins FS_GOLDEN (and, being a transcript change, every other  #
// #  table here); a soundness fix moves the version-1 committed-cast #
// #  transcript, which reaches FS_GOLDEN_SATURATING too.             #
// #  Reconciliation is: re-run the gates, paste the printed ACTUALs, #
// #  update the "who last moved them" lines above. Nothing else in   #
// #  the tree hard-codes an FS digest.                               #
// ####################################################################
// =======================================================================

/// SHA-256 of the whole prover FS record for `sound_fx_inputs()` at
/// `n_layers = 1`, and at `n_layers = 2`. See
/// [`fs_transcript_fingerprint_golden`] for what these pin and when to move
/// them.
/// **RE-PINNED 2026-08-21 by the f64 TABLE DIGEST break** (wire `VERSION`
/// 5 → 6, in this same commit, as the doc below requires). Every wide-exp
/// absorb now leads with `WideExpTables::absorb` — the config as before,
/// FOLLOWED BY a Keccak digest of the config-plus-entries blob — so the
/// stream moves at the first softmax of the first layer. Nothing else moved:
/// the same commit makes the tables libm-free and that is MEASURED to change
/// no entry (`the_libm_free_tables_are_the_libm_tables_at_every_production_config`).
/// Previous values, for the record: `L=1 aa4490d2…`, `L=2 ab36e64e…`
/// (opening batching, 2026-08-20); before that `L=1 30b7e53e…`,
/// `L=2 d4ffcb0f…`.
///
/// **RE-PINNED AGAIN 2026-08-22 by the TOKEN BINDING** (wire `VERSION`
/// 6 → 7, in this same commit). THREE absorbs move the stream, all of them
/// inside the head and therefore before every other challenge in the proof:
///
/// 1. `seed_head_transcript` takes one MORE commitment — the embedding
///    table's root, inserted second in the canonical order (`x0`, EMBED,
///    unembed, then the layers), so both the count and the root bytes move.
/// 2. `absorb_token_ids` — the prompt, `b"zkml/head/token-ids/v1"` plus one
///    LE `u64` per position.
/// 3. `absorb_output_claim` — `b"zkml/head/output-span/v1"`, `prompt_len`,
///    `R`, the `R` response tokens, the `R` row scales, then all `R` revealed
///    logits rows.
///
/// …and the squeezes changed shape twice: `head_logits_r_v` draws
/// `n_vocab_vars` challenges instead of `n_vocab_vars + n_s_vars`, and the
/// sequence half then comes out of the BATCHED TIE (one more squeezed `ρ`,
/// then an `n_s_vars`-round sum-check).
///
/// EXPECTED MOVERS, all four tables here, for the reason above. NOT expected
/// to move, and MEASURED not to: `FS_GOLDEN_TRAIN`
/// (`resident::model::train_sound`) and `FS_GOLDEN_FAITHFUL_EXT`
/// (`stark::model::faithful_ext`) — neither runs the resident head. Previous
/// values: `L=1 66167a5d…`, `L=2 0be82bee…`. (The absorb list gained a FOURTH
/// item in the same commit, after a red-team pass: `absorb_output_claim` now
/// carries `rf[out_pos]` as well, because the row scale is a public parameter
/// OF the output claim and was reaching the record only after the challenge
/// that tests it.)
/// **RE-PINNED 2026-08-25 — THE CAUSAL BLOCK COVER + THE MASK MAGNITUDE**, a
/// DECLARED fingerprint break (`zkml_verifier::wire::VERSION` 7 → 8). TWO
/// causes, and the second is the bigger one:
///
/// 1. The wide-exp reveal is now one record per block of
///    `zkml_reduction::resident::attn::sound::causal_blocks` instead of one
///    dense `s × s` record per head, so the absorbed image shrinks and every
///    challenge after the first block re-derives.
/// 2. `stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2` is 14 → 26, because the
///    old value did not dominate the reachable score range — see that
///    constant's doc for the executed above-diagonal `exp = 2^20`. That is a
///    MODEL ARITHMETIC change on every attention path.
///
/// So ALL SIX Fiat–Shamir tables move, `FS_GOLDEN_TRAIN` and
/// `FS_GOLDEN_FAITHFUL_EXT` included — cause 2 reaches paths cause 1 does
/// not. Previous values: `L=1 c9af2867…`, `L=2 cab60155…`. Harvested from
/// the tests' own ACTUAL lines, never spliced.
///
/// **RE-PINNED 2026-08-31 — THE PUBLIC CAUSAL MASK IS FACTORED OUT OF THE
/// REVEAL**, a DECLARED fingerprint break (`zkml_verifier::wire::VERSION`
/// 8 → 9). One cause: the block reveal absorbs `rho = delta −
/// 2^(CAUSAL_MASK_MAGNITUDE_LOG2 + frac)·1{masked}` instead of the delta, so
/// the record moves at the first masked position of the first head and every
/// challenge after it re-derives. This is NOT a model-arithmetic change —
/// the exp matrix is bit-identical, asserted elementwise on a real proof by
/// `a_masked_position_cannot_carry_attention_weight`. FIVE tables move
/// (these four plus `FS_GOLDEN_TRAIN`, all resident);
/// `FS_GOLDEN_FAITHFUL_EXT` is the CONTROL and is MEASURED unmoved. Previous
/// values: `L=1 af2c5876…`, `L=2 c1c44171…`. Harvested from the tests' own
/// ACTUAL lines, never spliced.
///
/// **RE-PINNED 2026-09-05 — `T` 241 → 342 FOR THE LIGERO HIDING PAD**, a
/// DECLARED fingerprint break. One cause, and it is not the pad: the query
/// count `T` is absorbed and then drives the squeeze, so the transcript moves
/// at the first opening of the first commitment whether or not any row is
/// padded. `T = 342` is the cheapest query count that keeps a `K = 6` hiding
/// pad above 2^-100 — see `LIGERO_HIDING_STATUS.md` for the derivation and for
/// why `K` must be 6 (an inference proof opens each commitment up to five
/// times, so `k = 1` was never the real margin).
///
/// **The pad itself is why these gates now take [`no_hiding_pad`].** It draws
/// fresh OS entropy per commitment, so with it on there is no digest to pin.
/// These constants therefore pin the transcript of the UNPADDED arm at the new
/// `T`, which is the arithmetic the pad does not touch. Previous values:
/// `L=1 f04df2ab…`, `L=2 9226bd46…`. Harvested from the tests' own ACTUAL
/// lines, never spliced.
/// **RE-PINNED 2026-09-17 — THE DEFAULT REQUANT DOMAIN MOVED FROM `U` TO
/// HEAD** (F1, Pierre's product decision). One cause, and it is a
/// MODEL-ARITHMETIC one: `resident::model::faithful_inference::requant_head_domain`
/// now defaults ON, so the softmax requant divides `av` at `S × d_head`
/// BEFORE the `Wo` projection instead of `U` at `S × d_model` after it. The
/// transcript moves at the first softmax of the first layer — `attn.avn`
/// enters the absorbed exponent ledger as `Some(avn_frac)` where it was
/// ABSENT, `attn.attn` moves up by `max_h frac(Wo_h)`, and the requant reveal
/// is `d_model/d_head`× shorter — and every challenge after it re-derives.
///
/// **NO WIRE `VERSION` BUMP, and the reasoning is in `wire.rs`'s VERSION doc
/// as a non-bump note.** `HeadProof::requant` keeps its type and its layout;
/// only its element count moves, which the wire already reads off the
/// declared shape. The ACCEPT SET does not move either: BOTH domains were
/// always accepted, and a verifier reads which one ran from the validated
/// ledger row `attn.avn` (`resident/attn/sound.rs`, `pubp.avn`) — never from
/// a flag and never from a version. A pre-2026-09-17 verifier binary checks a
/// post-2026-09-17 `.zkp` and vice versa.
///
/// **THE FIDELITY GATE IS KL, NOT ARGMAX.** `KL(U ‖ head) = 1.3954·10⁻²
/// nats = 2.0132·10⁻² bits` at the output position, L=16, seq 512, real
/// Llama-3.2-1B width, argmax equal, `.zkp` 2.130× smaller, verify 1.608×
/// faster, `requant_elems` exactly 32.000× fewer
/// (`docs/findings/sequence-flat-attention.md` §7,
/// `logs/headdomain_ab_2026-09-16.log`). In-suite:
/// [`the_requant_domain_swap_is_under_the_kl_gate`].
///
/// FIVE tables move (these four plus `FS_GOLDEN_TRAIN`, all resident);
/// `FS_GOLDEN_FAITHFUL_EXT` is the CONTROL and is MEASURED unmoved — the
/// faithful family is not resident and never calls `requant_head_domain`.
/// The control in the OTHER direction is measured too: under
/// `ZKML_REQUANT_HEAD_DOMAIN=0` all six recover their 2026-09-05 digests
/// EXACTLY, which is what says the break is confined to the requant domain.
/// Previous values: `L=1 b283f10f…`, `L=2 2b6a7bdb…`. Harvested from the
/// tests' own ACTUAL lines, never spliced.
#[cfg(not(feature = "field_k3"))]
const FS_GOLDEN: [(usize, &str); 2] = [
    (1, "6b7f9fbbfdef719ffcf3cee8ea909538a5ad07866a113e408e13b2fc29ad070b"),
    (2, "c99c04aa3dac5dc0460d90bf5d4e6b74c02b448ac95a62597a11263c290817e4"),
];
// field_k3 frames the transcript and squeezes 3 coordinates: own pins.
#[cfg(feature = "field_k3")]
const FS_GOLDEN: [(usize, &str); 2] = [
    (1, "b32df96752fc68a7945fff4d26c55e9014f883eb4d896304ebff90d274d862e6"),
    (2, "bdb2280c703ba8f6029e45b77b3f7250e2a5750f9154f46dded8b6d07ed10550"),
];

fn hex32(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// **GOLDEN GATE — the repo's only in-suite pin on the Fiat–Shamir record.**
///
/// # What it pins
///
/// [`Transcript::digest`] taken at the end of a completed
/// [`prove_model_sound`] run over the fully-deterministic `sound_fx_inputs`
/// fixture (no RNG anywhere: weights are an index staircase, `x0` is
/// `i % 3`, the SiLU table is the public one), at TWO depths. That digest is
/// the SHA-256 image of every byte either party absorbed, in order, so this
/// one constant binds: every absorb's CONTENT, every absorb's ORDER, every
/// commitment root, every reveal encoding, every domain-separation label,
/// and the protocol's shape-dependence — a defect that only appears at depth
/// cannot hide behind the `L = 1` pin.
///
/// The verifier's independently-rebuilt transcript is asserted against the
/// SAME constant, so the prover and verifier goldens can never drift apart.
///
/// `resident_fingerprint` is NOT this: it hashes DATA, not the FS record.
///
/// # When to update it
///
/// **Only in a commit that declares a FINGERPRINT BREAK** — i.e. one that
/// deliberately changes what is absorbed or in what order, and that bumps
/// `zkml_verifier::wire::WIRE_VERSION` alongside (breaks #1–#3 all did). A
/// red test with no such intent is the gate doing its job: an accidental
/// transcript change. Find it, do not re-pin it.
///
/// # How to regenerate
///
/// ```text
/// cargo test -p zkml-proto --lib fs_transcript_fingerprint_golden -- --nocapture
/// ```
///
/// The failure prints `L=<n> ACTUAL <hex>` for each shape; paste those into
/// [`FS_GOLDEN`].
#[test]
fn fs_transcript_fingerprint_golden() {
    for (n_layers, want) in FS_GOLDEN {
        let fx = sound_fx_inputs().with_layers(n_layers);
        let out = fx.prove();
        // A digest pinned off a run that did not verify would pin garbage.
        assert!(out.verified, "L={n_layers}: the golden fixture must VERIFY");
        let (p, v) = (hex32(&out.fs_prover), hex32(&out.fs_verifier));
        println!("FS GOLDEN L={n_layers} ACTUAL {p}");
        assert_eq!(
            p, v,
            "L={n_layers}: prover and verifier walked DIFFERENT Fiat–Shamir records \
             (and the proof still verified) — this is a protocol defect, not a re-pin"
        );
        assert_eq!(
            p, want,
            "\nFIAT–SHAMIR FINGERPRINT MOVED at L={n_layers}\n  \
             L={n_layers} ACTUAL {p}\n  \
             L={n_layers} PINNED {want}\n\
             If this commit does NOT declare a fingerprint break, something changed the \
             transcript by ACCIDENT: an absorb was added, dropped, reordered, or its byte \
             encoding moved. Find it. Only re-pin in a commit that declares the break and \
             bumps WIRE_VERSION — see the doc comment on this test.\n"
        );
        // …and the pinned run is the same run the OUT-OF-PROCESS auditor
        // accepts — BYTE FOR BYTE, not merely `true`. The auditor builds its
        // own transcript from the protocol constant and walks the same
        // reduction, so its digest must BE this one. Asserting the bool only
        // would leave the whole TCB-side transcript unpinned; a boundary that
        // absorbed a different record and still accepted would pass.
        let (ok, fs_tcb) =
            crate::verifier_boundary::verify_sound_inference_fs(&fx.statement(&out), &out.proof);
        assert!(ok, "L={n_layers}: the pinned run must also verify through the auditor boundary");
        assert_eq!(
            hex32(&fs_tcb),
            want,
            "L={n_layers}: the OUT-OF-PROCESS auditor walked a DIFFERENT Fiat–Shamir record \
             from the in-process prover and verifier, and still accepted"
        );
    }
    // Shape-dependence, stated as an assertion rather than left implicit: if
    // the two depths ever collided, the L=2 pin would be free.
    assert_ne!(FS_GOLDEN[0].1, FS_GOLDEN[1].1, "the two depths must not share a digest");
}

// =======================================================================
// THE REQUANT DOMAIN LEVER (`REQUANT_REVEAL.md` §8)
//
// Requant `av` at `S x d_head` instead of `U = av·Wo` at `S x d_model`.
// `ZKML_REQUANT_HEAD_DOMAIN`, **default ON since 2026-09-17** (F1 adopted);
// `=0` is the legacy `U`-domain MEASUREMENT arm. The gates force the arm PER
// THREAD (`head_domain_force::with`) so nothing here touches the process env,
// and so both arms stay gated whichever way the default points.
// =======================================================================

/// A fixture shape at which the two domains are DIFFERENT WIDTHS.
///
/// [`sound_fx_inputs`]'s default has `d_head == d_model == 4`, at which the
/// lever is a no-op by construction and every gate below would pass
/// vacuously — including the ones that are supposed to see a swap. Here
/// `d_model = 16`, `d_head = 4`, i.e. a 4x element ratio. (`d_head` must stay
/// a power of FOUR — `stark::layer_ext` needs an exact `1/√d` — so `n_dim_vars`
/// moves in twos and 4x is the smallest separation available.)
fn head_domain_fx() -> SoundFxInputs {
    sound_fx_inputs_at(InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 4,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    })
}

use crate::resident::model::faithful_inference::head_domain_force;

/// **THE LEVER PROVES AND VERIFIES, AND IT IS A DIFFERENT STATEMENT.**
///
/// Three things at once, because they only mean anything together:
///
/// 1. the head-domain arm VERIFIES — in process, and through the
///    out-of-process auditor boundary, which is the path that has to parse
///    the new `avn` wire field;
/// 2. the two domains walk DIFFERENT Fiat–Shamir records. They must: the
///    reduction runs the same two arguments in the opposite order, over
///    different widths, and the exponent ledger carries an extra row. A
///    shared digest would mean the domain reached neither the transcript nor
///    the chain, i.e. that the flag was doing nothing;
/// 3. with the flag OFF the digest is what it is with no flag in the tree at
///    all — the `attn.avn` ledger row is ABSENT, not `Some(0)`. That is the
///    property `FS_GOLDEN` pins for the default shape and this pins here.
#[test]
fn both_requant_domains_verify_and_walk_different_fiat_shamir_records() {
    let fx = head_domain_fx();
    let u = head_domain_force::with(false, || fx.prove());
    let hd = head_domain_force::with(true, || fx.prove());

    assert!(u.verified, "control: the U-domain proof verifies");
    assert!(hd.verified, "the HEAD-domain proof must verify");
    for (name, out) in [("U", &u), ("head", &hd)] {
        assert_eq!(
            hex32(&out.fs_prover),
            hex32(&out.fs_verifier),
            "{name} domain: prover and verifier walked different FS records"
        );
        assert!(
            crate::verifier_boundary::verify_sound_inference(&fx.statement(out), &out.proof),
            "{name} domain: the handle-free auditor boundary must ACCEPT the honest proof"
        );
    }
    assert_ne!(
        hex32(&u.fs_prover),
        hex32(&hd.fs_prover),
        "the two requant domains produced the SAME Fiat–Shamir record — the domain reached \
         neither the exponent ledger nor the reduction chain, so the flag is inert"
    );

    // The declaration is the domain, and it is the only place the domain is
    // written down.
    assert_eq!(u.views[0].declared.avn, None, "the U domain declares NO `attn.avn` row");
    assert!(hd.views[0].declared.avn.is_some(), "the head domain must declare `attn.avn`");
    assert_eq!(
        exponent_ledger_declared(fx.x0_frac, &[u.views[0].declared.clone()]),
        {
            // …and the absent row is genuinely absent: the U-domain ledger must
            // equal one built from a declaration that has no `avn` FIELD to
            // omit, which is what byte-compatibility with the pre-lever
            // transcript means.
            let mut d = u.views[0].declared.clone();
            d.avn = None;
            exponent_ledger_declared(fx.x0_frac, &[d])
        },
        "the U-domain exponent ledger must not carry an `attn.avn` row"
    );
}

/// **A FORGED `avn` IS REFUSED — and so is a forged DOMAIN.**
///
/// `avn` is the whole switch, so it is exactly the field an adversary moves.
/// Four forgeries, each against an otherwise-honest run:
///
/// * bump `avn` by one on a head-domain run (the exponent is wrong, the
///   domain is right);
/// * drop `avn` to `None` on a head-domain run (claim the `U` domain over a
///   head-domain proof);
/// * invent `avn` on a `U`-domain run (claim the head domain over a `U`
///   proof);
/// * declare `avn` at the ceiling, which the row must refuse on its own.
///
/// Each is checked TWICE: `validate_exponents_declared` must name the row
/// (this is the fix, and it is what fails without it), and the full verifier
/// must return `false` (this is the consequence). The second check alone
/// would not be a gate on the row — the declaration is absorbed, so ANY
/// mutation diverges Fiat–Shamir and the first sum-check fails regardless.
/// The row check is what refuses it STRUCTURALLY, before any arithmetic.
///
/// # MEASURED against its own fix (2026-08-24)
///
/// * delete `attn.avn`'s equality (`avn == max(x, max_h u_h) + EXTRA`) →
///   **the slid-pair forgery is ACCEPTED**. That equality is the only thing
///   holding `avn` to the leaves; `attn = avn + max_h frac(Wo_h)` alone is
///   satisfied by any coordinated slide.
/// * make `attn.head.num` unconditionally the `U`-domain law → the honest
///   head-domain run is REFUSED, i.e. the branch is what distinguishes the
///   two domains at all.
#[test]
fn a_forged_requant_domain_declaration_is_refused_by_the_exponent_row() {
    let fx = head_domain_fx();
    let w = fx.weights();
    let leaves: Vec<LayerLeafFracs> = w.iter().map(layer_leaf_fracs).collect();

    for head_dom in [false, true] {
        let out = head_domain_force::with(head_dom, || fx.prove());
        assert!(out.verified, "control ({head_dom}): the honest proof verifies");
        let honest = out.views[0].declared.clone();
        let constants: Vec<AttnConstantsRef<'_>> =
            out.views.iter().map(|v| v.constants()).collect();
        let check = |d: &DeclaredLayerFracs| {
            validate_exponents_declared(
                fx.x0_frac,
                std::slice::from_ref(d),
                &constants,
                &out.proof,
                &LayerSource::Resident(&out.proof.layers),
                &leaves,
                &fx.rope_cfg,
                out.adims,
            )
        };
        assert!(check(&honest).is_ok(), "control ({head_dom}): the honest declaration validates");

        type Forge = Box<dyn Fn(&mut DeclaredLayerFracs)>;
        let forgeries: Vec<(&str, Forge)> = if head_dom {
            vec![
                ("avn one bit too coarse", Box::new(|d: &mut DeclaredLayerFracs| {
                    *d.avn.as_mut().unwrap() += 1;
                })),
                // THE ONE THAT NEEDS THE `attn.avn` ROW. `attn` is DERIVED as
                // `avn + max_h frac(Wo_h)`, so sliding the PAIR keeps that
                // derivation self-consistent and no other row notices. Only the
                // equality tying `avn` back to the V/Wo leaves refuses it —
                // MEASURED: delete that equality and this forgery is accepted.
                ("the whole exponent pair slid one bit", Box::new(|d: &mut DeclaredLayerFracs| {
                    *d.avn.as_mut().unwrap() += 1;
                    d.attn += 1;
                })),
                ("the pair slid one bit the OTHER way (under-declaration)", Box::new(|d: &mut DeclaredLayerFracs| {
                    *d.avn.as_mut().unwrap() -= 1;
                    d.attn -= 1;
                })),
                ("the U domain claimed over a head-domain proof", Box::new(|d: &mut DeclaredLayerFracs| {
                    d.avn = None;
                })),
                ("avn at the ceiling", Box::new(|d: &mut DeclaredLayerFracs| {
                    d.avn = Some(crate::stark::requant_ext::MAX_OUT_FRAC);
                })),
            ]
        } else {
            vec![("the head domain claimed over a U-domain proof", Box::new(|d: &mut DeclaredLayerFracs| {
                d.avn = Some(d.attn);
            }) as Forge)]
        };
        for (what, forge) in forgeries {
            let mut forged = honest.clone();
            forge(&mut forged);
            assert_ne!(forged, honest, "{what}: the forgery must actually change something");
            assert!(
                check(&forged).is_err(),
                "ACCEPTED a forged requant-domain declaration ({what}) — \
                 `validate_exponent_rows`' `attn.avn` / `attn.attn` rows did not fire"
            );
            // …and it does not merely fail the ROW: the whole verifier refuses.
            let mut views = out.views.clone();
            views[0].declared = forged;
            let mut t = Transcript::new(fx.label);
            let silu_owned =
                crate::resident::mlp::sound::silu_spec_of(w[0].silu_table, out.views[0].silu_index);
            let spec: &dyn Fn(B) -> B = &silu_owned;
            assert!(
                !verify_model_sound_capview(
                    &fx.pcs, &out.x0_c, fx.x0_frac, &out.w_unemb_c, fx.tok(&out),
                    &out.committed, &views, out.adims, out.ldims, out.hdims,
                    out.logits_value, &mut t, &out.proof, &[spec], &leaves, &fx.rope_cfg,
                ),
                "the whole verifier ACCEPTED a forged requant-domain declaration ({what})"
            );
        }
    }
}

/// **THE 32x CLAIM, MEASURED [M].**
///
/// The lever's entire value is that the requant reveal shrinks by exactly
/// `d_model / d_head`. Asserted as an EQUALITY against the shape rather than
/// a "smaller than", because an approximate win would mean the reveal is not
/// the thing that moved.
///
/// Both the WITNESS side (`num_int`, the i128 numerator the prover decodes;
/// `cells`, the 24 B/element requant reveal that
/// `resident::model::faithful_inference::capture_bytes` bills to `attn.cells`) and
/// the PROOF side (`requant.z`, one field element per element, which is what
/// the auditor hashes and what crosses the wire) are counted, because they
/// are three different buffers with three different lifetimes.
#[test]
fn the_requant_reveal_shrinks_by_exactly_d_model_over_d_head() {
    let fx = head_domain_fx();
    let (s, dm, dh) = (fx.dims.s(), fx.dims.dm(), fx.dims.dh());
    let ratio = dm / dh;
    assert!(ratio > 1, "the fixture must separate the two domains");

    let mut counts = Vec::new();
    for head_dom in [false, true] {
        let out = head_domain_force::with(head_dom, || fx.prove());
        assert!(out.verified);
        let heads = &out.caps[0].attn_cap.heads;
        let z: usize = out.proof.layers[0].attn.heads.iter().map(|h| h.requant.z.len()).sum();
        counts.push((
            heads.iter().map(|h| h.num_int.len()).sum::<usize>(),
            heads.iter().map(|h| h.cells.len()).sum::<usize>(),
            z,
        ));
    }
    let (u, hd) = (counts[0], counts[1]);
    let nq = fx.dims.n_q_heads;
    assert_eq!(u, (nq * s * dm, nq * s * dm, nq * s * dm), "U domain: the reveal is S x d_model");
    assert_eq!(hd, (nq * s * dh, nq * s * dh, nq * s * dh), "head domain: the reveal is S x d_head");
    println!(
        "[REQUANT-DOMAIN] s={s} d_model={dm} d_head={dh} heads={nq}: \
         num_int {} -> {} el, cells {} -> {} el ({} -> {} B at 24 B/el), \
         proof z {} -> {} el ({} -> {} B at {} B/el) — {ratio}x",
        u.0, hd.0, u.1, hd.1, u.1 * 24, hd.1 * 24,
        u.2, hd.2,
        u.2 * crate::stark::requant_ext::FE_BYTES, hd.2 * crate::stark::requant_ext::FE_BYTES,
        crate::stark::requant_ext::FE_BYTES,
    );
}

/// **THE UNIQUENESS-CAP MARGIN, BOTH DOMAINS [M] — `REQUANT_REVEAL.md` §8.2.**
///
/// §8.2 claimed the head domain BUYS headroom on `2|q|D + D < p`. The algebra
/// says the opposite: the `U`-domain quotient is `av·Wo/D` and the head-domain
/// one is `av/D`, so `|q|` grows by `1/‖Wo_col‖₁` — i.e. it grows whenever
/// `‖Wo_col‖₁ < 1`, which is the regime a real checkpoint is in. That cap has
/// already killed a box session, so it is measured rather than argued.
///
/// Run it and read the `[CAP]` lines:
///
/// ```text
/// ZKML_FRAC_TRACE=1 cargo test -p zkml-proto --lib \
///     the_uniqueness_cap_margin_in_both_requant_domains \
///     --release -- --ignored --nocapture --test-threads=1
/// ```
///
/// `#[ignore]`d because it is a REPORT: its output is a table for a human,
/// there is no threshold it could assert that would not be a re-derivation of
/// the frac law two tests above already pin.
#[test]
#[ignore = "measurement; needs ZKML_FRAC_TRACE=1 --nocapture"]
fn the_uniqueness_cap_margin_in_both_requant_domains() {
    let shapes: [(&str, InferenceDims); 2] = [
        ("toy s=4 dm=16 dh=4", head_domain_fx().dims),
        (
            "mid s=32 dm=64 dh=16",
            InferenceDims {
                n_layers: 1,
                n_s_vars: 5,
                n_model_vars: 6,
                n_ff_vars: 6,
                n_dim_vars: 4,
                n_q_heads: 4,
                n_kv_heads: 2,
                n_vocab_vars: 4,
            },
        ),
    ];
    for (name, dims) in shapes {
        let fx = sound_fx_inputs_at(dims);
        // THE PREDICTOR. `|q_U| / |q_head| ≈ ‖Wo_col‖₁`, so the margin delta is
        // `+log2(‖Wo_col‖₁)` — a property of the WEIGHTS, not of the shape.
        // Printed next to the margins so the correlation is on the record and
        // the sign is not read as a property of the lever.
        let w = fx.weights();
        let lf = layer_leaf_fracs(&w[0]);
        let l1 = (0..dims.n_q_heads)
            .map(|h| {
                let f = crate::scale::scaled_weight_field(w[0].heads[h].wo, w[0].scales.wo);
                let sc = f64::exp2(-(lf.wo[h] as f64));
                let ints = crate::resident::model::faithful_inference::dyadic_ints(&f, lf.wo[h], "cap: Wo");
                (0..dims.dm())
                    .map(|c| {
                        (0..dims.dh()).map(|k| (ints[k * dims.dm() + c] as f64 * sc).abs()).sum::<f64>()
                    })
                    .fold(0.0f64, f64::max)
            })
            .fold(0.0f64, f64::max);
        println!(
            "[CAP-SHAPE] {name}: max_h max_col ‖Wo_col‖₁ = {l1:.4} \
             => predicted margin delta {:+.2} bits (head - U)",
            l1.log2()
        );
        for head_dom in [false, true] {
            let dom = if head_dom { "HEAD" } else { "U   " };
            println!("[CAP-SHAPE] {name} domain={dom}");
            let out = head_domain_force::with(head_dom, || fx.prove());
            assert!(out.verified, "{name} {dom}: the measured run must VERIFY");
            let ac = &out.caps[0].attn_cap;
            println!(
                "[CAP-SHAPE] {name} domain={dom} requant out_frac={} attn_frac={} \
                 cells/head={}",
                ac.avn_frac.unwrap_or(ac.attn_frac),
                ac.attn_frac,
                ac.heads[0].cells.len(),
            );
        }
    }
}

/// **FIDELITY: BOTH DOMAINS AGAINST AN f64 REFERENCE SOFTMAX.**
///
/// The lever is NOT an equivalence. `round((av·Wo)/D) != round(av/D)·Wo`, and
/// which is BETTER depends on the norm you measure:
///
/// * WORST CASE the head domain is worse. Its half-ulp lands before `Wo`, so
///   each of the `d_head` roundings is amplified by its `Wo` entry and they
///   sum: the bound grows by `‖Wo_col‖₁`.
/// * RMS the head domain is BETTER by up to `√d_head`: the `U` domain rounds
///   ONE number per output, the head domain rounds `d_head` independent ones
///   that then average.
///
/// Both are asserted here against their own bound, and both are printed, so
/// the trade is a measurement and not a claim. The reference is the exact
/// rational `Σ_h (av_h / D) · Wo_h` in `f64` — i.e. the model with NO requant
/// at all, which is what both domains are approximating.
#[test]
fn both_requant_domains_track_the_f64_reference_softmax_within_their_bounds() {
    use crate::resident::model::faithful_inference::dyadic_ints;
    let fx = head_domain_fx();
    let (s, dm, dh) = (fx.dims.s(), fx.dims.dm(), fx.dims.dh());
    let w = fx.weights();
    let lf = layer_leaf_fracs(&w[0]);
    // `Wo` as reals, and the per-output-column ‖·‖₁ that prices the head
    // domain's worst case.
    let wo: Vec<Vec<f64>> = (0..fx.dims.n_q_heads)
        .map(|h| {
            let f = crate::scale::scaled_weight_field(w[0].heads[h].wo, w[0].scales.wo);
            let sc = f64::exp2(-(lf.wo[h] as f64));
            dyadic_ints(&f, lf.wo[h], "gate: Wo").iter().map(|&x| x as f64 * sc).collect()
        })
        .collect();
    let wo_col_l1 = (0..dm)
        .map(|c| (0..fx.dims.n_q_heads).map(|h| (0..dh).map(|k| wo[h][k * dm + c].abs()).sum::<f64>()).sum::<f64>())
        .fold(0.0f64, f64::max);

    let mut report = Vec::new();
    for head_dom in [false, true] {
        let out = head_domain_force::with(head_dom, || fx.prove());
        assert!(out.verified);
        let ac = &out.caps[0].attn_cap;
        // THE REFERENCE: `Σ_h (av_h / D) · Wo_h`, no rounding anywhere.
        let mut refr = vec![0.0f64; s * dm];
        for (h, hc) in ac.heads.iter().enumerate() {
            // `av`'s own exponent, from the leaf the forward used — NOT from
            // `num_frac`, which is exactly the thing the domain changes.
            let vf = if head_dom { hc.num_frac } else { hc.num_frac - lf.wo[h] };
            let av = dyadic_ints(hc.av.host_view(), vf, "gate: av");
            let sc = f64::exp2(-(vf as f64));
            for i in 0..s {
                let d = hc.denom[i] as f64;
                for k in 0..dh {
                    let a = av[i * dh + k] as f64 * sc / d;
                    for c in 0..dm {
                        refr[i * dm + c] += a * wo[h][k * dm + c];
                    }
                }
            }
        }
        let sc = f64::exp2(-(ac.attn_frac as f64));
        let got: Vec<f64> = dyadic_ints(ac.attn.host_view(), ac.attn_frac, "gate: attn")
            .iter()
            .map(|&x| x as f64 * sc)
            .collect();
        let err: Vec<f64> = got.iter().zip(&refr).map(|(a, b)| a - b).collect();
        let worst = err.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        let rms = (err.iter().map(|e| e * e).sum::<f64>() / err.len() as f64).sqrt();
        report.push((head_dom, ac.attn_frac, worst, rms));

        // THE BOUND. Each head contributes one half-ulp of its requant, at the
        // frac the requant rounded to; in the head domain that half-ulp is then
        // multiplied through `Wo`, so the whole thing is scaled by ‖Wo_col‖₁.
        let requant_frac = if head_dom { ac.avn_frac.expect("head domain declares avn") } else { ac.attn_frac };
        let half_ulp = 0.5 * f64::exp2(-(requant_frac as f64));
        let bound = fx.dims.n_q_heads as f64
            * half_ulp
            * if head_dom { dh as f64 * wo_col_l1.max(1.0) } else { 1.0 };
        assert!(
            worst <= bound,
            "head_dom={head_dom}: worst error {worst:e} exceeds the half-ulp bound {bound:e}"
        );
    }
    let (u, hd) = (report[0], report[1]);
    println!(
        "[REQUANT-DOMAIN fidelity] max|Wo_col|_1 = {wo_col_l1:.4}\n  \
         U    domain attn_frac {} worst {:e} rms {:e}\n  \
         head domain attn_frac {} worst {:e} rms {:e}",
        u.1, u.2, u.3, hd.1, hd.2, hd.3,
    );
}

/// **THE KL FIDELITY GATE ON THE DOMAIN SWAP — F1, 2026-09-17.**
///
/// The lever is a MODEL-ARITHMETIC change (`round((av·Wo)/D) != round(av/D)·Wo`),
/// so the logits move and no equality gate can express it. This repo gates
/// fidelity on **KL against the pipeline we ship**, not on token equality
/// (`docs/findings/sequence-flat-attention.md` §7.4), so this gate takes the
/// KL between the two arms' softmaxes of the DECODED logits row at the output
/// position — the same `decoded_row(head.logit_row, final_rf[pos],
/// x_final_frac + w_unemb_frac)` the prover's own `row_argmax` consumes.
///
/// # The threshold, and where it comes from
///
/// [`KL_GATE_NATS`]. There was no numeric KL threshold anywhere in this tree
/// before this commit, so it is **proposed, not inherited**, at `2×` the
/// measured real-width figure: `[E]`. The measurement it doubles is `[M]`:
/// **KL(U ‖ head) = 1.3954·10⁻² nats** at the output position, L=16, seq 512,
/// real Llama-3.2-1B width (`d_model` 2048 / `d_head` 64 / GQA 32:8), argmax
/// equal, over a 2048-token slice of the unembedding
/// (`logs/headdomain_ab_2026-09-16.log`,
/// `docs/findings/sequence-flat-attention.md` §7.4).
///
/// **WHAT THIS GATE IS NOT.** A toy fixture is not real width, and a KL taken
/// on it is not the deployment's KL — it is a REGRESSION gate on the swap,
/// which is the thing a CPU suite can hold. The real-width number is owed to
/// the box and it is F1's last kill criterion: a full-head
/// (`ZKML_VOCAB_VARS=17`), multi-position KL at seq 4096.
#[test]
fn the_requant_domain_swap_is_under_the_kl_gate() {
    use zkml_reduction::resident::head::sound::decoded_row;
    // Softmax of a decoded integer-mantissa row, in `f64`. The mantissas are
    // at a shared frac, and softmax is shift-invariant, so the frac cancels
    // in the RATIOS only after it is applied — apply it.
    let softmax = |c: &[i128], frac: u32| -> Vec<f64> {
        let sc = f64::exp2(-(frac as f64));
        let xs: Vec<f64> = c.iter().map(|&m| m as f64 * sc).collect();
        let mx = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = xs.iter().map(|x| (x - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        e.into_iter().map(|x| x / z).collect()
    };
    // A REAL-WIDTH-LIKE fixture, not the toy one. `head_domain_fx` has an
    // index-staircase weight set at fp8 leaf fracs of 0-1, at which the
    // requant division is EXACT on both arms and the measured KL is exactly
    // 0 — a gate that can never fire. This is the `realistic` fixture
    // (zero-mean hash on the fp8 grid, the public bf16 SiLU table, a real
    // non-identity RMSNorm at `r_frac = 12`, `x0` on the bf16 embedding grid
    // at frac 21) at `d_model/d_head = 8`, which is the largest domain ratio
    // a CPU fixture reaches. Real width is 32; the box owes that number.
    let dims = InferenceDims {
        n_layers: 2,
        n_s_vars: 3,
        n_model_vars: 5,
        n_ff_vars: 6,
        n_dim_vars: 2,
        n_q_heads: 4,
        n_kv_heads: 2,
        n_vocab_vars: 6,
    };
    assert_eq!(dims.dm() / dims.dh(), 8, "the two domains must be DIFFERENT widths here");
    let cfg = RealisticCfg {
        r_frac: 12,
        x0_frac: 21,
        real_silu: true,
        derive_scales: true,
        ..RealisticCfg::default()
    };
    let lbl = zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL;
    let vocab = dims.vocab();
    let out_pos = dims.s() - 1;
    let mut arms: Vec<(Vec<f64>, usize)> = Vec::new();
    let mut fs: Vec<String> = Vec::new();
    for head_dom in [false, true] {
        let run = head_domain_force::with(head_dom, || prove_realistic_dims(lbl, dims, cfg));
        let out = run.out;
        assert!(out.verified, "head_dom={head_dom}: the measured arm must VERIFY");
        let row = &out.logits[out_pos * vocab..(out_pos + 1) * vocab];
        let x_final_frac = out.caps.last().map_or(cfg.x0_frac, |c| c.x3_frac);
        let frac = x_final_frac + out.w_unemb_frac;
        let c = decoded_row(row, out.proof.final_rf[out_pos], frac).expect(
            "the logits row must decode, or there is no fidelity to measure",
        );
        arms.push((softmax(&c, frac), out.out.response[out.out.len() - 1]));
        fs.push(hex32(&out.fs_prover));
    }
    let (pu, qh) = (&arms[0].0, &arms[1].0);
    // KL(U ‖ head), the direction `sequence-flat-attention.md` §7.4 quotes:
    // the `U` domain is the reference the swap is measured AGAINST.
    let kl: f64 = pu
        .iter()
        .zip(qh)
        .map(|(&a, &b)| if a > 0.0 { a * (a / b).ln() } else { 0.0 })
        .sum();
    let tv: f64 = 0.5 * pu.iter().zip(qh).map(|(&a, &b)| (a - b).abs()).sum::<f64>();
    println!(
        "[REQUANT-DOMAIN KL] KL(U||head) = {kl:.6e} nats, TV = {tv:.4e}, argmax {} -> {} \
         (gate {KL_GATE_NATS:.4e} nats)",
        arms[0].1, arms[1].1,
    );
    assert!(kl.is_finite() && kl >= 0.0, "KL must be finite and non-negative, got {kl:e}");
    // NON-VACUITY: the two arms must actually disagree, or this gate is
    // measuring nothing. (They do not have to disagree on the ARGMAX — the
    // whole point of a KL gate is that argmax equality is not the property.)
    assert!(kl > 0.0, "the two requant domains produced IDENTICAL logits — the gate is vacuous");
    assert!(
        kl <= KL_GATE_NATS,
        "THE REQUANT DOMAIN SWAP FAILS THE KL FIDELITY GATE: KL(U||head) = {kl:e} nats > \
         {KL_GATE_NATS:e}. This is a MODEL-ARITHMETIC regression, not a transcript one: the \
         shipped default disagrees with the `U`-domain reference by more than the budget F1 \
         was adopted under."
    );
    // The shipped DEFAULT is the head arm, bit for bit — not "an arm that
    // happens to agree". Without this the gate above could be measuring a
    // swap the default does not make.
    let dflt = hex32(&prove_realistic_dims(lbl, dims, cfg).out.fs_prover);
    assert_eq!(dflt, fs[1], "the CODE DEFAULT must be the head-domain arm");
    assert_ne!(dflt, fs[0], "…and NOT the U-domain arm, or this gate is vacuous");
}

/// The KL fidelity budget the head-domain requant ships under, in NATS.
///
/// `[E]` — 2× the `[M]` real-width figure, see
/// [`the_requant_domain_swap_is_under_the_kl_gate`] for the provenance and
/// for why a toy fixture cannot inherit a real-width threshold.
const KL_GATE_NATS: f64 = 2.0 * 1.3954e-2;

/// **THE BORROW GATE — the model is resident ONCE on the message side.**
///
/// `prove_model_sound*` used to LEND `field_w`, so the caller had to keep
/// the whole field-embedded model alive for the entire run beside the Ligero
/// message and the device mirror: the same 8 B/param THREE TIMES. MEASURED
/// at real Llama-3.2-1B widths (`[MEMCSV]`, L=1 s=64), all three equal:
///
/// ```text
///   caller.field_w  486 539 264 B    commit.msg  486 539 264 B
///   commit.dev      486 539 264 B    commit.code 973 078 528 B
/// ```
///
/// The parameter is now taken BY VALUE and each layer is dropped as it is
/// committed. That is safe only because the retained copy is REACHABLE:
/// `LigeroProverState::msg` hands the committed message straight back, which
/// is exactly why that accessor exists (the training path's `Master` already
/// relies on it). This gate asserts both halves, because the type system
/// asserts neither:
///
/// 1. **THE BORROW IS SERVED.** Every committed message reproduces the field
///    weights that went in, bit for bit — heads included, at their fused
///    offsets. If it did not, a caller that dropped its copy would have lost
///    data and the saving would be a bug.
/// 2. **IT IS NOT DOUBLE-COUNTED.** The `commit.msg` census row equals the
///    model's committed size EXACTLY ONCE. A second prover-side residency of
///    the same values — a `to_vec` reintroduced in `commit`, a mirror kept
///    "just in case" — doubles this row and fails here.
///
/// It is a MEMORY-LAYOUT property, not a protocol one: `FS_GOLDEN` is what
/// says the transcript did not move, and it is unchanged by this.
#[test]
fn field_w_by_value_is_fs_neutral_and_singly_resident() {
    use crate::resident::attn::sound::n_head_vars;
    let fx = sound_fx_inputs().with_layers(2);
    let field_w = fx.field_weights();
    let out = fx.prove();
    assert!(out.verified, "the fixture must verify before its census means anything");
    assert_eq!(out.committed.len(), field_w.len(), "one commitment set per layer");

    // (1) THE BORROW IS SERVED — `msg()` IS the caller's data.
    //
    // The four attention projections are committed as ONE polynomial over
    // their heads concatenated (`commit_heads`), head index in the HIGH vars,
    // zero-padded to a power-of-two head count. So head `h` of a projection
    // of `n`-element heads lives at `msg()[h·n .. (h+1)·n]`, and the padding
    // tail is zero — assert that too, or a commit that silently truncated a
    // head would pass.
    let mut want_msg = 0usize;
    for (lc, lw) in out.committed.iter().zip(&field_w) {
        for (heads, prover) in [
            (&lw.wq, &lc.wq.prover),
            (&lw.wo, &lc.wo.prover),
            (&lw.wk, &lc.wk.prover),
            (&lw.wv, &lc.wv.prover),
        ] {
            let n = heads[0].len();
            let msg = prover.msg();
            assert_eq!(
                msg.len(),
                n << n_head_vars(heads.len()),
                "fused head commitment is the padded head count times the head size"
            );
            for (h, head) in heads.iter().enumerate() {
                assert_eq!(
                    &msg[h * n..(h + 1) * n],
                    &head[..],
                    "head {h}: the committed message is NOT the field weights the \
                     caller handed over — dropping the caller's copy would lose data"
                );
            }
            assert!(
                msg[heads.len() * n..].iter().all(|x| *x == B::from(0u64)),
                "the head-count padding must be zero"
            );
            want_msg += msg.len() * std::mem::size_of::<B>();
        }
        for (t, prover) in
            [(&lw.gate, &lc.gate.prover), (&lw.up, &lc.up.prover), (&lw.down, &lc.down.prover)]
        {
            assert_eq!(prover.msg(), &t[..], "the MLP message is the caller's tensor");
            want_msg += t.len() * std::mem::size_of::<B>();
        }
    }

    // (1b) THE TWIN, and the ONE thing that made it safe. `w_embed_f` and
    // `w_unemb_f` are also taken by value now — the same defect with a bigger
    // number on it (2.1 GiB EACH at the real checkpoint's `vocab = 131072`).
    // Their by-value-ness is a TYPE property and needs no assert; what does
    // need one is the read that used to happen after the commit:
    // `w_unemb_frac` was `leaf_frac(w_unemb_f)` and is now
    // `leaf_frac(w_unemb.prover.msg())`. If `msg()` ever stopped returning the
    // committed message byte for byte, the head's operand scale would move
    // SILENTLY — a wrong scale costs limbs, not correctness, so nothing else
    // in the suite would notice. It is checked against the caller's own table.
    assert_eq!(
        out.w_unemb_frac,
        crate::scale::leaf_frac(&fp8_field(&fx.w_unemb))
            .expect("the unembedding is a bounded dyadic leaf")
            .get(),
        "`w_unemb.prover.msg()` is no longer the table the caller handed over — \
         the head's operand scale is now derived from something else"
    );

    // (2) ONE RESIDENCY, NOT TWO. This is the assertion the memory saving
    // rests on: `commit.msg` is the model, counted once.
    let mut acc = MemAcc::default();
    for lc in &out.committed {
        committed_bytes(lc, &mut acc);
    }
    let row = |k: &str| acc.0.iter().find(|r| r.0 == k).map(|r| r.1).unwrap_or(0);
    assert_eq!(
        row("commit.msg"),
        want_msg,
        "`commit.msg` must count the committed model EXACTLY ONCE ({want_msg} B). \
         A bigger number means a second host residency of the same values came back."
    );
    // The codeword is rate-1/2, so it is the message twice — stated here so
    // that a change to the rate cannot quietly move the weight-side slope
    // without a test noticing.
    assert_eq!(row("commit.code"), 2 * want_msg, "Ligero rate is 1/2");
}

/// **THE ACTIVATION-CHECKPOINTING GATE.**
///
/// Checkpointing drops every layer's capture in the forward and REBUILDS it
/// from the checkpointed layer input `x_l` when the reverse chain reaches
/// that layer. The recomputed capture must be the same pure function of
/// `x_l` and the weights the original was, so the two arms must produce a
/// BYTE-IDENTICAL Fiat–Shamir record and a byte-identical proof.
///
/// **A moved fingerprint here is a recomputation bug, never a re-pin.** The
/// hazards it screens are the ones the design has: the weight registry is
/// keyed off `weight_site_layer + local index`, so a per-layer re-entry that
/// forgets to state the model layer serves layer 0's weights to every layer
/// (and would still produce a self-consistent proof of a DIFFERENT model);
/// and anything in the forward that is not a function of its inputs — RNG,
/// an order-dependent float reduction, a `GpuPipeline` cache that changes a
/// value rather than where it lives — breaks recomputation silently.
///
/// Run at L=3 rather than L=1: a per-layer indexing defect cannot show at
/// depth 1, which is the same reason `FS_GOLDEN` carries two depths.
#[test]
fn ckpt_is_fs_neutral() {
    ckpt_fs_neutral_at(None);
}

/// **GATE: spilling the layer proofs moves NOTHING** — issue #36.
///
/// The reverse chain writes each `LayerProof` out as it is produced instead
/// of accumulating `L` of them. That is a lifetime change and it must be
/// invisible: the same challenges, the same verdict, the same bytes. This
/// drives a real three-layer prove twice in one process — through
/// `prove_model_sound_batch_spill`, the explicit door, so no environment
/// variable is touched and nothing races — and requires
///
/// * both Fiat-Shamir digests to be equal (the prover's AND the verifier's,
///   the latter because the spilled arm verifies through
///   `LayerSource::Streamed` and a source that fed the reduction a different
///   layer would show up here first),
/// * both arms to VERIFY, so "identical" cannot be satisfied by two failures,
/// * the spilled arm to hold no layers at all, so the memory claim is a fact
///   about this run and not about a comment.
#[test]
fn spilling_is_fs_neutral() {
    let fx = sound_fx_inputs().with_layers(3);
    let weights = fx.weights();
    let field_w = fx.field_weights();
    let wu = fp8_field(&fx.w_unemb);
    let we = fp8_field(&fx.w_embed);
    let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
    let seq = || SeqInput {
        x0: &fx.x0,
        weights: &weights,
        final_rf: fx.head_rf(),
        attn_r: &fx.attn_r,
        mlp_rf: &mlp_rf,
        ids: &fx.token_ids,
        prompt_len: fx.prompt_len,
        row_scale_bits: None,
        eos_ids: &[],
        generate: None,
    };
    let dir = std::env::temp_dir().join(format!("zkml-spillfs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let run = |spill: Option<&std::path::Path>| {
        let (mut outs, c) = prove_model_sound_batch_spill(
            &fx.pcs, &[seq()], fx.x0_frac, field_w.clone(), we.clone(), wu.clone(),
            &fx.rope_cfg, fx.dims, fx.label, false, false, spill,
            zkml_verifier::sound_inference::HidingPolicy::OPEN,
        );
        let mut o = outs.pop().expect("one outcome");
        o.committed = c;
        o
    };
    let base = run(None);
    assert!(base.verified, "the control arm must verify");
    let sp = run(Some(&dir));

    assert_eq!(
        sp.proof.layers.len(),
        0,
        "the spilled arm must RETAIN no layers — that is the entire point"
    );
    let handle = sp.layer_spill.as_ref().expect("the spilled arm carries its spill");
    assert_eq!(
        handle.len(),
        fx.dims.n_layers,
        "every layer must have reached the spill"
    );
    assert!(sp.verified, "the spilled arm must verify");
    assert_eq!(
        hex32(&sp.fs_prover),
        hex32(&base.fs_prover),
        "SPILLING MOVED THE PROVER'S FIAT-SHAMIR RECORD. Encoding a finished `LayerProof` \
         absorbs nothing, so look for something that read `proof.layers` during the chain."
    );
    assert_eq!(
        hex32(&sp.fs_verifier),
        hex32(&base.fs_verifier),
        "SPILLING MOVED THE VERIFIER'S FIAT-SHAMIR RECORD. The streamed `LayerSource` fed \
         the reduction a different layer than the resident one did — check WIRE ORDER."
    );
    // …and the proof bytes themselves, which is the auditor-facing claim.
    assert_eq!(
        crate::proof_wire::proof_len_spilled(&sp.proof, sp.layer_spill.as_ref()),
        crate::proof_wire::proof_len(&base.proof),
        "the two arms must produce the same number of proof bytes"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

thread_local! {
    static NV_PUSHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static NV_DEPTH: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}
fn nv_push(_: &str) {
    NV_PUSHES.with(|c| c.set(c.get() + 1));
    NV_DEPTH.with(|d| d.set(d.get() + 1));
}
fn nv_pop() {
    NV_DEPTH.with(|d| d.set(d.get() - 1));
}
fn nv_mark(_: &str) {}

/// Range hooks (the `ZKML_NVTX` path) move no Fiat-Shamir or proof byte.
#[test]
fn range_hooks_are_fs_neutral() {
    let fx = sound_fx_inputs().with_layers(2);
    let weights = fx.weights();
    let field_w = fx.field_weights();
    let wu = fp8_field(&fx.w_unemb);
    let we = fp8_field(&fx.w_embed);
    let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
    let run = || {
        let seq = SeqInput {
            x0: &fx.x0,
            weights: &weights,
            final_rf: fx.head_rf(),
            attn_r: &fx.attn_r,
            mlp_rf: &mlp_rf,
            ids: &fx.token_ids,
            prompt_len: fx.prompt_len,
            row_scale_bits: None,
            eos_ids: &[],
            generate: None,
        };
        let (mut outs, _) = prove_model_sound_batch_spill(
            &fx.pcs, &[seq], fx.x0_frac, field_w.clone(), we.clone(), wu.clone(),
            &fx.rope_cfg, fx.dims, fx.label, false, false, None,
            zkml_verifier::sound_inference::HidingPolicy::OPEN,
        );
        outs.pop().expect("one outcome")
    };
    let base = run();
    let hooks = crate::profile::RangeHooks { push: nv_push, pop: nv_pop, mark: nv_mark };
    let fresh = crate::profile::set_range_hooks(hooks);
    let p0 = NV_PUSHES.with(|c| c.get());
    let hooked = run();
    let pushes = NV_PUSHES.with(|c| c.get()) - p0;
    if fresh {
        assert!(pushes > 0, "the hooked arm opened no range");
    }
    assert_eq!(NV_DEPTH.with(|d| d.get()), 0, "a range was left open");
    assert!(base.verified && hooked.verified, "both arms must verify");
    assert_eq!(hex32(&hooked.fs_prover), hex32(&base.fs_prover), "prover FS moved");
    assert_eq!(hex32(&hooked.fs_verifier), hex32(&base.fs_verifier), "verifier FS moved");
    assert_eq!(
        crate::proof_wire::proof_to_bytes(&hooked.proof),
        crate::proof_wire::proof_to_bytes(&base.proof),
        "range hooks moved a proof byte"
    );
    eprintln!("NVTX_HOOK_GATE fresh={fresh} pushes_on_test_thread={pushes}");
}

/// **CHECKPOINTING x INLINE ROW SCALES** — the interaction, gated.
///
/// Under `row_scale_bits` the scales are derived by the FORWARD, and under
/// `ckpt` the prove loop RE-RUNS each layer from its checkpoint. Those two
/// together are the one combination that can disagree with itself: a
/// recompute that RE-DERIVED would be deriving from a buffer the first pass
/// had already consumed, and a recompute handed the caller's PLACEHOLDER
/// scales would normalize by `r = 1`. The prover does neither — it rebuilds
/// `weights` with the derived scales after the forward and leaves the
/// recompute on the supply path (derive once, reuse) — and this is what says
/// so.
#[test]
fn ckpt_is_fs_neutral_under_inline_row_scales() {
    ckpt_fs_neutral_at(Some(6));
}

fn ckpt_fs_neutral_at(row_scale_bits: Option<u32>) {
    let fx = sound_fx_inputs().with_layers(3);
    let weights = fx.weights();
    let field_w = fx.field_weights();
    let wu = fp8_field(&fx.w_unemb);
    let we = fp8_field(&fx.w_embed);
    let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
    let seq = || SeqInput {
        x0: &fx.x0,
        weights: &weights,
        final_rf: fx.head_rf(),
        attn_r: &fx.attn_r,
        mlp_rf: &mlp_rf,
        ids: &fx.token_ids,
        prompt_len: fx.prompt_len,
        row_scale_bits,
        eos_ids: &[],
        generate: None,
    };
    let run = |ckpt: bool| {
        let (mut outs, c) = prove_model_sound_batch_ckpt(
            &fx.pcs, &[seq()], fx.x0_frac, field_w.clone(), we.clone(), wu.clone(), &fx.rope_cfg, fx.dims,
            fx.label, false, ckpt,
        );
        let mut o = outs.pop().expect("one outcome");
        o.committed = c;
        o
    };
    let base = run(false);
    assert!(base.verified, "the control arm must verify");
    let ck = run(true);
    assert_eq!(
        hex32(&ck.fs_prover),
        hex32(&base.fs_prover),
        "CHECKPOINTED PROVE MOVED THE FIAT-SHAMIR RECORD. The recomputed capture is not \
         the one the forward produced — look for a weight-site index, an ingest/registry \
         state carried across the two passes, or a value that is not a function of `x_l`."
    );
    assert_eq!(
        crate::proof_wire::proof_to_bytes(&ck.proof),
        crate::proof_wire::proof_to_bytes(&base.proof),
        "the checkpointed arm produced a DIFFERENT proof for the same statement"
    );
    assert_eq!(
        ck.out, base.out,
        "the checkpointed arm produced a different OUTPUT CLAIM"
    );

    // ------------------------------------------------------------------
    // IT VERIFIES, AND THE VERDICT IS THE SAME VERDICT.
    //
    // This used to be `assert!(!ck.verified)` — checkpointing dropped the
    // captures, `verify_model_sound` takes `&[LayerCapture]`, so the run
    // failed CLOSED and a box run could not verify in process. The reverse
    // chain retains `LayerCaptureView`s now (a few MB/layer against ~25 GiB)
    // and `verify_model_sound_capview` is the SAME body the capture path
    // reaches, so `verified` means what it means on the other arm.
    // ------------------------------------------------------------------
    assert!(ck.verified, "the CHECKPOINTED arm must verify");
    assert_eq!(ck.verified, base.verified, "the two arms must reach the same verdict");
    assert_eq!(
        hex32(&ck.fs_verifier),
        hex32(&base.fs_verifier),
        "the two arms' VERIFIER transcripts must match too — a verify that ran over \
         different public parameters would show up here and nowhere else"
    );
    assert!(ck.caps.is_empty(), "the checkpointed arm must not retain captures");
    assert_eq!(ck.views.len(), fx.dims.n_layers, "one retained view per layer");

    // ------------------------------------------------------------------
    // THE MEMORY POINT SURVIVES. If the plumbing that made verification
    // work had retained a big buffer, the whole exercise would be lost and
    // nothing above would notice: the FS digests, the proof bytes and the
    // verdict are all identical either way.
    //
    // The structural half is a TYPE property — `LayerCaptureView` holds no
    // `DeviceResident`. The measured half is below, and it is an EQUALITY,
    // not a ratio: at this toy fixture (s=4, d_model=4, d_ff=8) the capture
    // is ~80% fixed-size public tables, so "the view is much smaller than the
    // capture" is not TRUE here and a ratio gate would either fail honestly
    // or have to be set so loose it screens nothing. What IS true at every
    // shape, and is the property that matters, is:
    //
    //   **the view is the capture's PUBLIC CONSTANTS and nothing else** —
    //   the two RoPE tables (`16·s·dh` B), the wide-exp tables (32 KiB) and
    //   the SiLU gather table (4 KiB). No `s²` score matrix, no `s·d_ff`
    //   MLP intermediate, no `s·d_model` residual, no KV cache.
    //
    // Retain one activation buffer and this assert moves. That is the whole
    // gate; the ~4 MB/layer against ~27.92 GiB/layer at the reference shape
    // is that same statement evaluated at real dims (bench row `capture.view`).
    // ------------------------------------------------------------------
    let bytes = |f: &dyn Fn(&mut MemAcc)| -> usize {
        let mut a = MemAcc::default();
        f(&mut a);
        a.totals().0
    };
    let view_b = bytes(&|a| {
        for v in &ck.views {
            v.view_bytes(a);
        }
    });
    let public_b: usize = base
        .caps
        .iter()
        .map(|c| {
            let a = &c.attn_cap;
            let f = |n: usize| n * std::mem::size_of::<B>();
            f(a.rope_c.len())
                + f(a.rope_s.len())
                + f(a.tables.tables.iter().map(|t| t.len()).sum())
                + a.tables.int_tables.iter().map(|t| t.len()).sum::<usize>()
                    * std::mem::size_of::<u64>()
                + f(c.mlp.table.inputs.len())
                + f(c.mlp.table.outputs.len())
        })
        .sum();
    assert_eq!(
        view_b, public_b,
        "the retained views hold {view_b} B where the captures' PUBLIC CONSTANTS are only \
         {public_b} B. The difference is an ACTIVATION buffer that the checkpointing \
         plumbing kept alive — which silently costs the entire memory saving the switch \
         exists for, and which nothing else in this test can see (the FS digests, the \
         proof bytes and the verdict are identical either way)."
    );
}

/// **THE VACUOUS-VERIFY TRAP.** An empty-capture verifier that returns
/// `true` is strictly worse than one that returns `false`, and making
/// `ZKML_CKPT=1` verify is exactly the change that could introduce it.
///
/// Three arms, in increasing order of how badly they would have bitten:
///
/// 1. **No views at all.** `verify_model_sound_capview` must REFUSE an empty
///    per-layer list against a non-empty `committed`, not zip them to zero
///    layers and accept. (This is the shape the pre-fix code would have had
///    if the `!ckpt &&` guard had simply been deleted.)
/// 2. **A short list.** Same, one layer missing.
/// 3. **A tampered proof, verified through the CHECKPOINTED run's own
///    views.** The retained view must carry enough to refuse — if it did
///    not, the checkpointed path would accept anything.
#[test]
fn ckpt_verify_is_not_vacuous() {
    let fx = sound_fx_inputs().with_layers(3);
    let weights = fx.weights();
    let field_w = fx.field_weights();
    let wu = fp8_field(&fx.w_unemb);
    let we = fp8_field(&fx.w_embed);
    let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
    let (mut outs, committed) = prove_model_sound_batch_ckpt(
        &fx.pcs,
        &[SeqInput {
            x0: &fx.x0,
            weights: &weights,
            final_rf: fx.head_rf(),
            attn_r: &fx.attn_r,
            mlp_rf: &mlp_rf,
            ids: &fx.token_ids,
            prompt_len: fx.prompt_len,
            row_scale_bits: None,
            eos_ids: &[],
            generate: None,
        }],
        fx.x0_frac, field_w.clone(), we.clone(), wu.clone(), &fx.rope_cfg, fx.dims, fx.label, false,
        /* ckpt */ true,
    );
    let mut out = outs.pop().expect("one outcome");
    out.committed = committed;
    assert!(out.verified, "control: the checkpointed run verifies");
    assert!(out.caps.is_empty(), "control: it kept no captures");

    let silu_owned: Vec<_> = weights
        .iter()
        .zip(&out.views)
        .map(|(lw, v)| crate::resident::mlp::sound::silu_spec_of(lw.silu_table, v.silu_index))
        .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    let go = |views: &[LayerCaptureView], logits: E, specs: &[&dyn Fn(B) -> B]| {
        let mut t = Transcript::new(fx.label);
        verify_model_sound_capview(
            &fx.pcs, &out.x0_c, fx.x0_frac, &out.w_unemb_c, out.tok(), &out.committed, views,
            out.adims, out.ldims, out.hdims, logits, &mut t, &out.proof, specs, &leaves,
            &fx.rope_cfg,
        )
    };
    assert!(
        go(&out.views, out.logits_value, &silu_specs),
        "control: standalone verify over the RETAINED VIEWS accepts the honest proof"
    );
    assert!(
        !go(&[], out.logits_value, &[]),
        "NO PER-LAYER VIEWS must REFUSE. A verifier that zips an empty list against 3 \
         commitments checks a zero-layer model and accepts — the exact failure mode this \
         whole change could have introduced."
    );
    assert!(
        !go(&out.views[..2], out.logits_value, &silu_specs[..2]),
        "a SHORT per-layer list must refuse, not silently verify the layers it has"
    );
    assert!(
        !go(&out.views, out.logits_value + E::from(1u64), &silu_specs),
        "a TAMPERED logits claim must still be refused when the verify runs over the \
         checkpointed run's retained views"
    );
}

/// THE BATCH AXIS GATE (`ZKML_BATCH` on the inference bench).
///
/// Three claims, and the third is the one that matters:
///
/// 1. **B = 1 is a no-op.** Hoisting the weight commitments above the
///    per-sequence loop moved no Fiat–Shamir byte — which is the whole reason
///    `FS_GOLDEN` above is still valid.
/// 2. **Every sequence verifies**, and there is exactly ONE set of weight
///    commitments for the whole batch (the return type says so; a per-sequence
///    commit could not be expressed).
/// 3. **The sequences are DISTINCT.** If the two records matched, the axis
///    would be proving one sequence twice — which is exactly the artifact the
///    only prior "batched inference numerator" on record turned out to be
///    (8 repeats of a single-sequence prove), and it would make every
///    per-token number this axis produces a lie.
#[test]
fn the_batch_axis_shares_commitments_and_proves_distinct_sequences() {
    let fx = sound_fx_inputs();
    let single = fx.prove();
    assert!(single.verified, "the single-sequence control must verify");

    let weights = fx.weights();
    let field_w = fx.field_weights();
    let wu = fp8_field(&fx.w_unemb);
    let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
    // Sequence 1 is `x0` rotated by one token — the bench's own construction:
    // a genuinely different sequence with the same token multiset. The PROMPT
    // has to rotate with it: `x0` must stay the gather of `ids` out of the one
    // shared embedding table, or the per-sequence gather argument refuses it.
    let mut x1 = fx.x0.clone();
    x1.rotate_left(fx.dims.dm());
    let mut ids1 = fx.token_ids.clone();
    ids1.rotate_left(1);
    let seqs = [
        SeqInput {
            x0: &fx.x0,
            weights: &weights,
            final_rf: fx.head_rf(),
            attn_r: &fx.attn_r,
            mlp_rf: &mlp_rf,
            ids: &fx.token_ids,
            prompt_len: fx.prompt_len,
            row_scale_bits: None,
            eos_ids: &[],
            generate: None,
        },
        SeqInput {
            x0: &x1,
            weights: &weights,
            final_rf: fx.head_rf(),
            attn_r: &fx.attn_r,
            mlp_rf: &mlp_rf,
            ids: &ids1,
            prompt_len: fx.prompt_len,
            row_scale_bits: None,
            eos_ids: &[],
            generate: None,
        },
    ];
    let (outs, committed) = prove_model_sound_batch(
        &fx.pcs, &seqs, fx.x0_frac, field_w.clone(), fp8_field(&fx.w_embed), wu.clone(), &fx.rope_cfg,
        fx.dims, fx.label, false,
    );
    assert_eq!(outs.len(), 2, "one outcome per sequence");
    assert_eq!(committed.len(), fx.dims.n_layers, "ONE commitment set for the whole batch");
    for (b, o) in outs.iter().enumerate() {
        assert!(o.verified, "batch sequence {b} must verify");
        assert_eq!(
            o.fs_prover, o.fs_verifier,
            "batch sequence {b}: prover and verifier walked DIFFERENT records"
        );
    }
    assert_eq!(
        hex32(&outs[0].fs_prover),
        hex32(&single.fs_prover),
        "B=1 IS NOT A NO-OP: sequence 0 of a batch walked a different Fiat–Shamir \
         record from the single-sequence entry point. Hoisting the weight commit \
         above the loop must move no byte — if this fires, FS_GOLDEN is invalid too."
    );
    assert_ne!(
        hex32(&outs[0].fs_prover),
        hex32(&outs[1].fs_prover),
        "the two batch members walked the SAME Fiat–Shamir record — the axis is \
         proving one sequence twice, not two sequences"
    );
}

// -----------------------------------------------------------------------
// THE COVERAGE TWINS (red team round 15, surface 3).
// -----------------------------------------------------------------------

/// The version-0 shapes [`FS_GOLDEN`] does NOT reach, one row each.
///
/// Names are matched by [`fs_twin_run`]; the digest is the prover's, and the
/// verifier's and the auditor's are asserted equal to it. Read
/// [`fs_transcript_fingerprint_golden_twins`] for what each row buys.
/// **RE-PINNED 2026-09-05 — `T` 241 → 342 for the Ligero hiding pad**, the
/// same declared break as [`FS_GOLDEN`]; its doc has the cause. Previous
/// values: `fx-silu-bf16 18628661…`, `realistic-L1 09ac72b7…`,
/// `realistic-L2-distinct-gqa4 1570ae34…`.
/// **RE-PINNED 2026-09-17 by the HEAD-DOMAIN REQUANT DEFAULT** (F1, Pierre's
/// product decision) — the same single cause as [`FS_GOLDEN`], whose doc
/// carries the full entry, the KL number and the non-bump reasoning. Previous
/// values: `fx-silu-bf16 9422e11b…`, `realistic-L1 1d3a0760…`, `realistic-L2-distinct-gqa4 d8b19f6f…`. Recovered exactly under `ZKML_REQUANT_HEAD_DOMAIN=0`.
#[cfg(not(feature = "field_k3"))]
const FS_GOLDEN_TWINS: [(&str, &str); 3] = [
    ("fx-silu-bf16", "d30526171449df1de87370edceb2ff55b7c317d6794bf38464d3c6807669c16d"),
    ("realistic-L1", "a2274cb763c40e414981b2dd5cc315996ea06dcf49171cf12383337d5ad94957"),
    (
        "realistic-L2-distinct-gqa4",
        "257917b29a81c54eae4b8b1c50d7b1457de4efeffc1d5d302f35f4fead25ddd5",
    ),
];
// field_k3 frames the transcript and squeezes 3 coordinates: own pins.
#[cfg(feature = "field_k3")]
const FS_GOLDEN_TWINS: [(&str, &str); 3] = [
    ("fx-silu-bf16", "2a7da051e80ee36e5e21fe6edced112aa327bfa5879e91a92d706d9d07e5a9c6"),
    ("realistic-L1", "8d205b390bba8d1620146409a9aeaa78ae5a6cca01ce4939ebe7e5df12d08513"),
    (
        "realistic-L2-distinct-gqa4",
        "d174a6dff652649a14228686a96b1bf0dd75dc5a5a3ad1db5822826d2f672853",
    ),
];

/// THE SATURATING CAST, pinned apart from every version-0 constant above so
/// that turning a gated feature on or off can never move the default path's
/// pins.
///
/// This is the ONLY gated row here. The rest of the version-1 surface — the
/// committed cast at L=1/L=2 in the direct regime, and the row-scale
/// certificate — is `fs_transcript_fingerprint_golden_version_1` on branch
/// `ccast-u-bound-fix`, whose `FS_GOLDEN_V1` this table deliberately does not
/// duplicate or shadow. What it CANNOT reach is this row: both of its arms
/// run `derive_scales`, and a row scale that is the row's own rsqrt puts
/// `n1 ~ 1` by construction, so neither can ever saturate.
/// **RE-PINNED 2026-08-24, `committed_cast_lean::W_BITS` 50 → 48** (branch
/// `wbits-0822`, a DECLARED fingerprint break). The `w` limbs go
/// `[16,16,16,2]` → `[16,16,16]`, so the committed-cast witness loses a
/// column and the merged LogUp loses half its slots — every version-1
/// transcript moves and no version-0 one does. Harvested from the test's own
/// ACTUAL line, not spliced.
/// **RE-PINNED 2026-09-05 — `T` 241 → 342 for the Ligero hiding pad**, the
/// same declared break as [`FS_GOLDEN`]; its doc has the cause. `T` is
/// absorbed and drives the squeeze on every path, so a gated row moves with
/// the default ones for once. Previous value: `3d14784d…`.
/// **RE-PINNED 2026-09-17 by the HEAD-DOMAIN REQUANT DEFAULT** (F1, Pierre's
/// product decision) — the same single cause as [`FS_GOLDEN`], whose doc
/// carries the full entry, the KL number and the non-bump reasoning. Previous
/// values: `ccast-v1-saturating 2dd4598c…`. Recovered exactly under `ZKML_REQUANT_HEAD_DOMAIN=0`.
#[cfg(not(feature = "field_k3"))]
const FS_GOLDEN_SATURATING: [(&str, &str); 1] =
    [("ccast-v1-saturating", "a36f1f349c1d5495230ccdd39dd6216bb29ff65c01156c6d789b38c7aba29890")];
// field_k3 frames the transcript and squeezes 3 coordinates: own pins.
#[cfg(feature = "field_k3")]
const FS_GOLDEN_SATURATING: [(&str, &str); 1] =
    [("ccast-v1-saturating", "55665ecd8154d1188b2f15d4044504b2bd3b7064fcc53fb3e4777bf0f7d82427")];

/// The statement of a [`RealisticRun`], for the auditor-boundary arm.
///
/// Same provenance rule as [`SoundFxInputs::statement`]: the public SiLU
/// table and the leaf exponents come from the FIXTURE's weights, never from
/// `out.caps`. Only usable when the fixture's table IS the public one
/// (`RealisticCfg::real_silu`) — `statement_of` refuses a nonlinearity it
/// cannot name with a format tag, which is the A5 defence.
fn realistic_statement(
    run: &RealisticRun,
    x0_frac: u32,
) -> zkml_verifier::sound_inference::SoundInferenceStatement {
    let n = run.out.caps.len();
    let tbls: Vec<&[B]> = vec![&run.silu[..]; n];
    crate::verifier_boundary::statement_of(
        &run.pcs,
        zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL,
        &run.out.x0_c,
        // `RealisticCfg::x0_frac` is a knob, and a statement that
        // misdeclares it makes the auditor absorb a different exponent and
        // refuse a perfectly honest proof. (`cert_verify` carried the same
        // hard-coded `4` until 2026-08-21; it reads `run.x0_frac` now.)
        x0_frac,
        &run.out.w_unemb_c,
        run.out.w_unemb_frac,
        &run.out.w_embed_c,
        Some(&run.out.token_ids[..]),
        &run.out.out,
        run.out.hide_activations,
        &run.out.committed,
        &run.out.views,
        &tbls,
        &run.leaves,
        run.out.adims,
        run.out.ldims,
        run.out.hdims,
        run.out.logits_value,
        &run.rope_cfg,
    )
}

/// One twin case, by name. Every case proves under the PROTOCOL label, so
/// every one of them has an auditor statement.
fn fs_twin_run(
    case: &str,
) -> (ModelSoundOutcome, zkml_verifier::sound_inference::SoundInferenceStatement) {
    let lbl = zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL;
    // The realistic fixture's SiLU is the PUBLIC bf16 table whenever
    // `real_silu` is on, which is what makes `statement_of` willing to name
    // it — and it is the OTHER format tag from `sound_fx_inputs`'s fp8 one.
    let real = RealisticCfg { real_silu: true, ..RealisticCfg::default() };
    let realistic = |dims: InferenceDims, cfg: RealisticCfg| {
        let run = prove_realistic_dims(lbl, dims, cfg);
        let stmt = realistic_statement(&run, cfg.x0_frac);
        (run.out, stmt)
    };
    match case {
        // The tiny fixture's ONLY variation: the bf16 SiLU format tag.
        // `sound_fx_inputs` is fp8, so `silu_table_of_format`'s other arm,
        // the bf16 table's own leaf exponent, and every downstream exponent
        // it feeds were unpinned.
        "fx-silu-bf16" => {
            let fx = sound_fx_inputs()
                .with_silu(crate::resident::mlp::sound::silu_public_table::<Bf16>());
            let out = fx.prove();
            let stmt = fx.statement(&out);
            (out, stmt)
        }
        // A DIFFERENT GEOMETRY: `realistic_dims` is `s=4, dm=8, d_ff=16,
        // vocab=16` against the tiny fixture's `s=dm=4, d_ff=8, vocab=4`, and
        // its weights are a zero-mean hash on the fp8 grid rather than a
        // three-value staircase — so every exponent in the ledger is a real
        // one instead of accidentally 0 or 1.
        "realistic-L1" => realistic(InferenceDims { n_layers: 1, ..realistic_dims() }, real),
        // DEPTH WITH DISTINCT LAYERS, and a different head geometry.
        //
        // `SoundFxInputs::with_layers` stacks the SAME layer n times, so the
        // existing `L = 2` pin cannot see a defect that SWAPS or REUSES
        // per-layer transcript material — both orders absorb the same bytes.
        // `realistic_fixture_l` offsets every weight seed by `layer * 1000`,
        // so layer 0 and layer 1 share not one byte. 4 query heads over 2 kv
        // groups also moves the GQA ratio off the fixture's 2:1.
        //
        // (Making `with_layers` itself distinct would MOVE `FS_GOLDEN[1]`,
        // i.e. a fingerprint break this branch is not allowed to declare —
        // hence a new shape rather than a fix in place.)
        "realistic-L2-distinct-gqa4" => {
            let dims =
                InferenceDims { n_layers: 2, n_q_heads: 4, n_kv_heads: 2, ..realistic_dims() };
            // ASSERTED, not assumed — the same non-vacuity check, on the same
            // quantity, as `fs_transcript_fingerprint_golden_version_1`'s
            // depth arm (branch `ccast-u-bound-fix`). Its measured aside
            // applies here too: the DERIVED row scales can coincide across
            // layers, so the weights are what must differ.
            assert_ne!(
                realistic_fixture_cfg(dims, 0, real).wqs,
                realistic_fixture_cfg(dims, 1, real).wqs,
                "the two layers must not be the same layer, or this depth pin is as blind \
                 as the one it exists to widen"
            );
            realistic(dims, real)
        }
        // ---- the gated arm ---------------------------------------------
        //
        // THE SATURATING CAST, and the one genuinely EMPTY `absorb_records`
        // list left on this path.
        //
        // Design L's exception list (`committed_cast_lean.rs:667`) absorbs a
        // `u32` length and then one `u32` per exception, and at every other
        // fixture the length reads 0 and the index loop absorbs NOTHING — as
        // do the three `pcs.open_ext` batteries per exception (`w`, `a`, `q`,
        // each with a Merkle path and 40 query challenges). An element
        // saturates at `|n1| >= MANT_MAX·2^(f + K_MAX)` = 480 in real units,
        // and a row scale that IS the row's rsqrt puts `n1 ~ 1` BY
        // CONSTRUCTION — so no `derive_scales` fixture can reach it at any
        // `w_scale` or depth. This one deliberately does not derive: a
        // uniform `r ~ 50` over a bf16-grid input whose second half is 2^10
        // louder pushes the loud rows past the threshold.
        //
        // `blocked_realistic_dims` on top, because `s·d_ff = 256 = 2 ·
        // OPERAND_BLOCK`: at the one-block `realistic_dims` every wall-#6
        // per-block frac collapses to the per-tensor one, so the blocked
        // operand vector and its SPREAD are unpinned as well.
        "ccast-v1-saturating" => {
            let (out, stmt) = realistic(
                blocked_realistic_dims(),
                RealisticCfg { r_frac: 12, x0_frac: 21, loud_tail: 10, ..real },
            );
            // THE COVERAGE CLAIM, ASSERTED — not asserting it is exactly how
            // the shapes this branch is widening came to pin nothing. If the
            // loud tail ever stops saturating, this case silently degenerates
            // into a second copy of the plain committed-cast pin.
            //
            // Keyed on the override, because this same case is ALSO run with
            // it off, as the version-0 control that proves the gated region
            // is not silent — and that run legitimately carries no payload.
            if zkml_reduction::cast::CommittedCastOverride::get().is_some() {
                let committed: Vec<_> = out
                    .proof
                    .layers
                    .iter()
                    .filter_map(|lp| lp.attn.n1_cast.committed.as_ref())
                    .collect();
                assert!(
                    !committed.is_empty(),
                    "ccast-v1-saturating: the committed dispatch did not fire, so this \
                     digest pins none of Design L"
                );
                let exceptions: usize =
                    committed.iter().map(|c| c.lean.exceptions.len()).sum();
                assert!(
                    exceptions > 0,
                    "ccast-v1-saturating pins an EMPTY exception list — `absorb_records` \
                     early-returns on it, so this shape covers nothing the plain \
                     committed-cast pin does not"
                );
            }
            (out, stmt)
        }
        other => panic!("unknown FS twin case {other}"),
    }
}

/// Prove one twin case and return its Fiat–Shamir digest, having asserted
/// that the prover, the in-process verifier and the OUT-OF-PROCESS auditor
/// all walked the SAME record. Does NOT compare against the pin — see
/// [`assert_fs_pins`], which does that for a whole table at once.
///
/// The actual is PRINTED, so one `--nocapture` run regenerates every row of
/// a table rather than only the first failing one.
fn fs_twin_digest(case: &str) -> String {
    let (out, stmt) = fs_twin_run(case);
    let (p, v) = (hex32(&out.fs_prover), hex32(&out.fs_verifier));
    println!("FS TWIN {case} ACTUAL {p}");
    assert!(out.verified, "{case}: the golden fixture must VERIFY");
    assert_eq!(
        p, v,
        "{case}: prover and verifier walked DIFFERENT Fiat–Shamir records (and the proof \
         still verified) — this is a protocol defect, not a re-pin"
    );
    let (ok, fs_tcb) = crate::verifier_boundary::verify_sound_inference_fs(&stmt, &out.proof);
    assert!(ok, "{case}: the pinned run must also verify through the auditor boundary");
    assert_eq!(
        hex32(&fs_tcb),
        p,
        "{case}: the OUT-OF-PROCESS auditor walked a DIFFERENT record and still accepted"
    );
    p
}

/// Hold a table of measured digests to its pins, and refuse duplicates
/// (two rows with one digest means one of them is a free pin).
fn assert_fs_pins(actual: &[(&str, String)], pinned: &[(&str, &str)]) {
    for ((case, p), (_, want)) in actual.iter().zip(pinned) {
        assert_eq!(
            p, want,
            "\nFIAT–SHAMIR FINGERPRINT MOVED at case {case}\n  \
             {case} ACTUAL {p}\n  \
             {case} PINNED {want}\n\
             If this commit does NOT declare a fingerprint break, something changed the \
             transcript by ACCIDENT. See the doc comment on \
             `fs_transcript_fingerprint_golden`.\n"
        );
    }
    for i in 0..actual.len() {
        for j in i + 1..actual.len() {
            assert_ne!(
                actual[i].1, actual[j].1,
                "{} and {} share a digest", actual[i].0, actual[j].0
            );
        }
    }
}

/// **GOLDEN GATE — THE COVERAGE TWINS.** [`fs_transcript_fingerprint_golden`]
/// pins one geometry, one SiLU format, an identity normalizer and two
/// IDENTICAL stacked layers. This pins the rest of the version-0 surface:
///
/// | case | what it reaches that `FS_GOLDEN` does not |
/// |---|---|
/// | `fx-silu-bf16` | the bf16 SiLU format tag and its leaf exponent |
/// | `realistic-L1` | a second geometry, and non-degenerate exponents everywhere |
/// | `realistic-L2-distinct-gqa4` | depth over layers that share NO bytes, at GQA 4:2 |
///
/// Update rule, regeneration recipe and the merge note: see
/// [`fs_transcript_fingerprint_golden`] and the banner above [`FS_GOLDEN`].
#[test]
fn fs_transcript_fingerprint_golden_twins() {
    let actual: Vec<(&str, String)> =
        FS_GOLDEN_TWINS.iter().map(|(c, _)| (*c, fs_twin_digest(c))).collect();
    assert_fs_pins(&actual, &FS_GOLDEN_TWINS);
}

/// **GOLDEN GATE — THE SATURATING CAST.** The one transcript region that no
/// other golden in the tree can reach.
///
/// `fs_transcript_fingerprint_golden_version_1` (branch `ccast-u-bound-fix`)
/// pins the committed cast and the row-scale certificate, and this gate does
/// not duplicate either. But both of its arms run `derive_scales`, and a row
/// scale that IS its row's rsqrt puts `n1 ~ 1` by construction — so under
/// either of them Design L's exception list is EMPTY, `absorb_records`
/// early-returns on it, and the exception indices plus their three
/// `pcs.open_ext` batteries contribute zero bytes to the record. Only a
/// fixture whose scale is deliberately NOT the rsqrt can saturate; see the
/// `ccast-v1-saturating` arm of [`fs_twin_run`] for the arithmetic, and the
/// non-vacuity assertion that keeps it honest.
///
/// The override is thread-local RAII, so this gate is parallel-safe against
/// the version-0 gates running beside it.
#[test]
fn fs_transcript_fingerprint_golden_saturating_cast() {
    let actual: Vec<(&str, String)> = FS_GOLDEN_SATURATING
        .iter()
        .map(|(case, _)| {
            let d = match *case {
                // `on(0)` admits every size; the fixture is small, and a real
                // 2^23 site would admit anyway.
                "ccast-v1-saturating" => {
                    let _o = zkml_reduction::cast::CommittedCastOverride::on(0);
                    fs_twin_digest(case)
                }
                other => panic!("unknown gated case {other}"),
            };
            (*case, d)
        })
        .collect();
    assert_fs_pins(&actual, &FS_GOLDEN_SATURATING);

    // …and the gated arm must differ from the version-0 run of THE SAME
    // SHAPE. Executed, not asserted against a constant: this is the check
    // that says the pin is worth having. Red team round 15's finding was
    // exactly a gated feature that absorbed NOTHING, and a golden over a
    // silent feature is decoration.
    for (case, v1) in &actual {
        let (v0_out, _) = fs_twin_run(case);
        assert!(v0_out.verified, "{case}: the version-0 control must verify");
        assert_ne!(
            &hex32(&v0_out.fs_prover),
            v1,
            "{case} absorbs NOTHING at version 1 — the same shape at version 0 gives the \
             same record, so this golden pins the gated feature only by accident"
        );
    }
}

/// SHA-256 of the whole prover FS record for the shapes
/// [`FS_GOLDEN`] CANNOT reach — see
/// [`fs_transcript_fingerprint_golden_version_1`]. `(arm, n_layers, digest)`.
/// **The two `ccast` rows RE-PINNED 2026-08-24,
/// `committed_cast_lean::W_BITS` 50 → 48** (branch `wbits-0822`, a DECLARED
/// fingerprint break): three `w` limbs instead of four drops the committed
/// cast from 16 padded LogUp slots to 8. `rowscale-cert` did NOT move and is
/// the control that says the break is confined to the committed cast —
/// if it ever moves alongside these two, that is a different change.
/// Digests harvested from the test's own ACTUAL block, not spliced.
///
/// **RE-PINNED 2026-09-02 — `absorb_logup_public` stopped absorbing the
/// table, and that IS the transcript.** A DECLARED break, not a drift.
/// The absorb used to hash 34 078 720 field elements plus the same number
/// of `u64` per block — 545 MB — to bind (a) a table the VERIFIER
/// reconstructs from public parameters and (b) a multiplicity vector with
/// at most `2^18` nonzeros. It now absorbs the two lengths, the nonzero
/// count, and the nonzero `(index, count)` pairs.
///
/// Nothing became less bound. The table was never bound BY THE ABSORB —
/// `verify_logup_virtual` takes it as an argument the verifier rebuilds,
/// and what refuses a substitution is `rhs_sum`, checked against the
/// verifier's OWN table (executed by
/// `the_verifier_refuses_a_table_substituted_at_equal_length`). `m` stays
/// fully bound, under six shape-preserving mutations
/// (`absorb_logup_public_is_injective_in_m`).
///
/// **The two `ccast` rows moved; `rowscale-cert` did NOT** — which is the
/// control this table's own doc comment above asks for, and it held.
/// All four version-0 goldens are unmoved, so the break is confined to the
/// committed-cast surface.
///
/// **No `wire::VERSION` bump is taken, and that is a judgement, not an
/// oversight.** These transcripts exist only under `ZKML_LOGUP_CAST`,
/// which is default OFF and wired to no production caller, so no shipped
/// `.zkp` is produced or consumed under them and a v9 file is unaffected.
/// What would change that: wiring the committed cast into a default path,
/// or shipping any artefact produced with the flag on. Either makes this a
/// v9-against-v9 incompatibility and it must take a version then.
/// **RE-PINNED 2026-09-05 — `T` 241 → 342 for the Ligero hiding pad**, the
/// same declared break as [`FS_GOLDEN`]; its doc has the cause. Previous
/// values: `("ccast", 1) 3f676e41…`, `("ccast", 2) 1e749e6a…`,
/// `("rowscale-cert", 1) c2411156…`.
/// **RE-PINNED 2026-09-17 by the HEAD-DOMAIN REQUANT DEFAULT** (F1, Pierre's
/// product decision) — the same single cause as [`FS_GOLDEN`], whose doc
/// carries the full entry, the KL number and the non-bump reasoning. Previous
/// values: `ccast L=1 b04019d6…`, `ccast L=2 00ba9092…`, `rowscale-cert L=1 56170e07…`. Recovered exactly under `ZKML_REQUANT_HEAD_DOMAIN=0`.
#[cfg(not(feature = "field_k3"))]
const FS_GOLDEN_V1: [(&str, usize, &str); 3] = [
    ("ccast", 1, "e8ce82821df5479bf31ab9d8d69c5e4f48db8857fde6dd966147af5175e7b411"),
    ("ccast", 2, "eb87797fba56750722e81d02dd26833369214fadd5320fb6df808460d922a444"),
    ("rowscale-cert", 1, "48b9a8e3c6b495eba38b059a6b88d83747180b1e03fc69ae276c18c4ba283039"),
];
// field_k3 frames the transcript and squeezes 3 coordinates: own pins.
#[cfg(feature = "field_k3")]
const FS_GOLDEN_V1: [(&str, usize, &str); 3] = [
    ("ccast", 1, "41136adc61b145b00783a8467cb497fedc6cbc80da9d7e9eb37f4eb59ebec1bd"),
    ("ccast", 2, "be29ce97e6c2ab31693c639d7005728d8a96d05f19feb275e41fcfe6defc5ae7"),
    ("rowscale-cert", 1, "b41b299e7b2f75b8370d44b403aa92a56008bfd45cb3e4008ee4e55e003aeb1a"),
];

/// **GOLDEN GATE, VERSION 1 — the transcript regions the shipped-default pin
/// does not touch.**
///
/// [`fs_transcript_fingerprint_golden`] pins `sound_fx_inputs()` at L=1 and
/// L=2 under the SHIPPED defaults, and red team round 15 measured what that
/// leaves out (`the_fs_golden_reaches_neither_of_this_increment_s_new_
/// transcripts`): turning `CommittedCastOverride::on(0)` on that fixture
/// leaves the digest BYTE-IDENTICAL, because its `n1` target frac is
/// `x0_frac + r_frac = 4`, below `COMMITTED_CAST_FRAC_MIN`; and its row scale
/// is the IDENTITY, which `check_rsqrt_at` refuses, so the certificate cannot
/// be switched on over it at all. Every Design L absorb and every certificate
/// absorb was therefore unpinned — including, at the time, a direct-regime
/// layout with no `V` column.
///
/// This pins both, at fixtures chosen so the region is actually ENTERED, and
/// asserts that entry rather than assuming it:
///
/// * **ccast** — `r_frac = 5` over `x0_frac = 4` puts `n1_frac` on 10, which
///   is `COMMITTED_CAST_FRAC_MIN` and the DIRECT regime, so this is the pin
///   on the layout the round-15 fix changed (`v_col`). Asserted: the site
///   gate admits it, `site_params(n1_frac).direct()`, the layout HAS a `V`
///   column, and the proof carries a committed payload.
/// * **rowscale-cert** — `r_frac = 12` with derived scales, the one arm that
///   can carry a certificate (`BREAK3_RIDERS.md` §2.4). Asserted: a
///   certificate at all three sites.
///
/// The L=2 ccast shape also closes the depth pin's blind spot:
/// `SoundFxInputs::with_layers` stacks two IDENTICAL layers, so a defect that
/// SWAPS or REUSES per-layer transcript material is invisible to it.
/// `prove_realistic_cfg` seeds every layer differently (`layer * 1000`), and
/// the test ASSERTS the two layers' row scales differ — so a layer-order
/// defect moves this digest.
///
/// Same rules as [`fs_transcript_fingerprint_golden`]: a red result is a
/// transcript change, not a re-pin, unless the commit declares the break.
#[test]
fn fs_transcript_fingerprint_golden_version_1() {
    let mut actual: Vec<String> = Vec::new();
    let mut bad = 0usize;
    for (arm, n_layers, want) in FS_GOLDEN_V1 {
        let label: &'static [u8] =
            Box::leak(format!("fs-golden-v1-{arm}-{n_layers}").into_boxed_str()).as_bytes();
        let cfg = match arm {
            "ccast" => RealisticCfg { r_frac: 5, derive_scales: true, ..RealisticCfg::default() },
            _ => RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
        };
        let run = {
            // The knobs are thread-local RAII; both runs are proved under
            // them, and both are dropped before the next arm.
            let _cc = (arm == "ccast").then(|| zkml_reduction::cast::CommittedCastOverride::on(0));
            let _rc = (arm != "ccast").then(crate::rowscale_certify::RowScaleCertOverride::on);
            prove_realistic_cfg(label, n_layers, cfg)
        };
        assert!(run.out.verified, "{arm} L={n_layers}: the pinned run must VERIFY");

        // NON-VACUITY: the region this arm exists to pin must be ENTERED.
        if arm == "ccast" {
            let n1 = run.out.caps[0].attn_cap.n1_frac;
            assert_eq!(
                n1,
                zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN,
                "{arm} L={n_layers}: `rowscale(x0_frac, leaf_frac(attn_r))` must land on the \
                 frac where SITE_RANGE_BITS = 16 is DIRECT"
            );
            let p = zkml_reduction::committed_cast_lean::site_params(n1);
            assert!(p.direct(), "…and the params must be the direct regime");
            assert!(
                zkml_reduction::committed_cast_lean::layout(&p).v_col.is_some(),
                "…whose `V` column is exactly what this pin exists to cover"
            );
            assert!(
                run.out.proof.layers[0].attn.n1_cast.committed.is_some(),
                "{arm} L={n_layers}: no committed payload — this digest pins NOTHING of \
                 Design L, which is the defect round 15 measured"
            );
        } else {
            assert!(run.out.proof.head.rowscale_cert.is_some(), "head certificate");
            for (l, lp) in run.out.proof.layers.iter().enumerate() {
                assert!(lp.attn.n1_rowscale_cert.is_some(), "layer {l}: attn certificate");
                assert!(lp.mlp.mlp.xc_rowscale_cert.is_some(), "layer {l}: mlp certificate");
            }
        }
        if n_layers > 1 {
            // The depth pin must stack DIFFERENT layers, or a defect that
            // SWAPS or REUSES per-layer transcript material is invisible to
            // it — `SoundFxInputs::with_layers`, which the version-0 golden
            // uses, stacks two identical ones. (The derived ROW SCALES do
            // coincide at this shape, so the weights are what is asserted.)
            let d = InferenceDims { n_layers, ..realistic_dims() };
            assert_ne!(
                realistic_fixture_cfg(d, 0, cfg).wqs,
                realistic_fixture_cfg(d, 1, cfg).wqs,
                "{arm} L={n_layers}: the two layers must not be the same layer"
            );
        }

        let (p, v) = (hex32(&run.out.fs_prover), hex32(&run.out.fs_verifier));
        assert_eq!(
            p, v,
            "{arm} L={n_layers}: prover and verifier walked DIFFERENT Fiat–Shamir records"
        );
        actual.push(format!("  (\"{arm}\", {n_layers}, \"{p}\"),"));
        if p != want {
            bad += 1;
        }
    }
    assert_eq!(
        bad,
        0,
        "\nFIAT–SHAMIR FINGERPRINT MOVED (version-1 shapes)\nACTUAL:\n{}\n\
         If this commit does NOT declare a fingerprint break, something changed the \
         transcript by ACCIDENT. Only re-pin in a commit that declares the break — see \
         `fs_transcript_fingerprint_golden`.\n",
        actual.join("\n")
    );
    let ds: std::collections::HashSet<&str> = FS_GOLDEN_V1.iter().map(|e| e.2).collect();
    assert_eq!(ds.len(), FS_GOLDEN_V1.len(), "two shapes must not share a digest");
}

/// An honest `(statement, proof)` pair for the sound resident inference path.
///
/// This is what `crate::proof_wire`'s gates serialize. The fixture ASSERTS the
/// proof verifies before handing it over, so a serialization gate can never
/// pass by round-tripping something that was already broken.
pub(crate) struct SerializationFixture {
    pub stmt: zkml_verifier::sound_inference::SoundInferenceStatement,
    pub proof: ModelSoundProof,
}

pub(crate) fn serialization_fixture() -> SerializationFixture {
    let fx = sound_fx_inputs();
    let out = fx.prove();
    assert!(out.verified, "the serialization fixture must start from an HONEST proof");
    let stmt = fx.statement(&out);
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "control: the fixture verifies through the boundary before any bytes exist"
    );
    SerializationFixture { stmt, proof: out.proof }
}

/// GATE — THE DELIVERABLE: a whole-model resident inference proof that is
/// SOUND end to end. One transcript seeded from every commitment; the logits
/// claim reduces through the head and every layer (both halves) to the
/// committed embedding; the embedding opening verifies. Tampering the logits
/// claim rejects.
#[test]
fn whole_model_inference_chains_to_committed_x0() {
    for &(nl, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 2, 2), (1, 4, 2), (2, 4, 1)] {
        let dims = InferenceDims {
            n_layers: nl,
            n_s_vars: 2,
            n_model_vars: 2,
            n_ff_vars: 3,
            n_dim_vars: 2,
            n_q_heads: nq,
            n_kv_heads: nkv,
            n_vocab_vars: 2,
        };
        let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
        let mk = |n: usize, seed: usize| -> Vec<Fp8> {
            (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
        };
        let r = vec![B::from(1u64); s];
        let owned: Vec<Owned> = (0..nl)
            .map(|li| Owned {
                wqs: (0..nq).map(|h| mk(dm * dh, li + h + 1)).collect(),
                wos: (0..nq).map(|h| mk(dh * dm, li + h + 2)).collect(),
                wks: (0..nkv).map(|g| mk(dm * dh, li + g + 3)).collect(),
                wvs: (0..nkv).map(|g| mk(dm * dh, li + g + 4)).collect(),
                wgate: mk(dm * df, li + 5),
                wup: mk(dm * df, li + 6),
                wdown: mk(df * dm, li + 7),
                // The auditor-boundary arm below builds a STATEMENT from these
                // weights, and `statement_of` refuses a nonlinearity that is not
                // the public SiLU. The tag is per layer, so they could differ;
                // nothing in the fixture needs them to.
                silu: crate::resident::mlp::sound::silu_public_table::<Fp8>(),
                r: r.clone(),
            })
            .collect();
        let weights: Vec<LayerWeights> = owned
            .iter()
            .map(|o| LayerWeights {
                heads: (0..nq).map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] }).collect(),
                kv: (0..nkv).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
                wgate: &o.wgate,
                wup: &o.wup,
                wdown: &o.wdown,
                silu_table: &o.silu,
                attn_r: &o.r,
                mlp_rf: &o.r,
                scales: crate::scale::WeightScales::NONE,
            })
            .collect();
        let field_w: Vec<LayerFieldWeights> = owned
            .iter()
            .map(|o| LayerFieldWeights {
                wq: o.wqs.iter().map(|w| fp8_field(w)).collect(),
                wo: o.wos.iter().map(|w| fp8_field(w)).collect(),
                wk: o.wks.iter().map(|w| fp8_field(w)).collect(),
                wv: o.wvs.iter().map(|w| fp8_field(w)).collect(),
                gate: fp8_field(&o.wgate),
                up: fp8_field(&o.wup),
                down: fp8_field(&o.wdown),
            })
            .collect();
        let w_unemb = mk(dm * vocab, 99);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
        let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
        let attn_r: Vec<Vec<B>> = (0..nl).map(|_| r.clone()).collect();
        let mlp_rf = attn_r.clone();
        let pcs = LigeroPcs::shipped();

        // BOTH ARMS of the lazy-mirror policy. `lazy` makes the in-field
        // forward device-only (no CPU-mirror oracle), so the prover has to
        // materialize exactly the buffers it genuinely reads. That is a pure
        // COST switch: the proof must be the SAME proof, so this gate runs the
        // whole chain twice and asserts both verify and agree. Without a GPU
        // the values are computed either way — but a lazy buffer is MARKED
        // absent (`DeviceResident::absent`), so any host read the conversion
        // forgot panics right here, at 2-var dims, instead of silently proving
        // the wrong statement at real dims on the box.
        let mut arm0: Option<(Vec<B>, E, EvalClaim<E>)> = None;
        for &lazy in &[false, true] {
            let _gx = embed_table_for(&x0, dims);
            let out = prove_model_sound(
                &pcs, &x0, 4, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&w_unemb), &r, &attn_r, &mlp_rf,
                &rope_cfg, dims, b"model-sound-gate", lazy,
                None,
            );

            // The forward is the shipped one: logits match the independent reference.
            let dummy: Vec<E> = vec![E::from(1u64); s];
            let (logits_ref, _) = faithful_inference_reference(
                &x0, 4, &weights, &w_unemb, &r, &rope_cfg, dims, &dummy, &dummy,
            );
            assert_eq!(out.logits, logits_ref, "forward must be the shipped one (L={nl}, lazy={lazy})");
            // The proof discharges the TRUE logits claim at the FS point …
            assert_eq!(
                out.logits_value,
                eval_base_at_ext(&logits_ref, &out.logits_point),
                "must discharge the true logits claim (L={nl}, lazy={lazy})"
            );
            // … it lands on the TRUE embedding MLE …
            assert_eq!(
                out.proof.x0_claim.value,
                eval_base_at_ext(&x0, &out.proof.x0_claim.point),
                "chain must land on the true x0 MLE (L={nl}, lazy={lazy})"
            );
            // … and the whole thing verifies, embedding opening included.
            assert!(out.verified, "whole-model sound inference must verify (L={nl}, nq={nq}, nkv={nkv}, lazy={lazy})");
            assert!(out.proof.reveal_bytes() > 0, "the reveal-based sub-arguments are accounted");

            match &arm0 {
                None => arm0 = Some((out.logits.clone(), out.logits_value, out.proof.x0_claim.clone())),
                Some((l0, v0, c0)) => {
                    assert_eq!(&out.logits, l0, "lazy must not change the forward (L={nl})");
                    assert_eq!(out.logits_value, *v0, "lazy must not change the logits claim");
                    assert_eq!(out.proof.x0_claim.point, c0.point, "lazy must not change the FS chain");
                    assert_eq!(out.proof.x0_claim.value, c0.value, "lazy must not change the x0 claim");
                }
            }
        }
    }
}

/// GATE (tamper): a corrupted logits claim must be REJECTED by the whole
/// chain. Residency and the long reduction do not turn the verifier into an
/// echo — the model proof binds the claimed output.
#[test]
fn whole_model_rejects_tampered_logits_claim() {
    // Setup comes from the SHARED fixture (`sound_fx_inputs`), which
    // `crate::proof_wire`'s serialization gates also use — one construction,
    // so the bytes that get round-tripped are the bytes this gate blesses.
    let fx = sound_fx_inputs();
    let dims = fx.dims;
    let (s, dm, _df, _dh, _vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let _ = (s, dm);
    let _r = fx.o.r.clone();
    let weights = fx.weights();
    let _attn_r = fx.attn_r.clone();
    let rope_cfg = fx.rope_cfg.clone();
    let pcs = LigeroPcs { queries: fx.pcs.queries };
    let out = fx.prove();
    let silu_owned: Vec<_> =
        weights
            .iter()
            .zip(&out.caps)
            .map(|(lw, cap)| {
                crate::resident::mlp::sound::silu_spec_of(lw.silu_table, cap.mlp.silu_index_spec())
            })
            .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    // The PUBLIC leaf exponents — same provenance rule as the SiLU specs:
    // the weights THIS TEST handed the forward, never `out.caps`.
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    assert!(out.verified, "control: the honest proof verifies");

    // Control: re-running the REAL verifier standalone on the honest claim
    // accepts (so the tamper result below is about the claim, not the setup).
    let mut ct = Transcript::new(fx.label);
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, fx.x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps,
            out.adims, out.ldims, out.hdims, out.logits_value, &mut ct, &out.proof,
            &silu_specs, &leaves, &rope_cfg),
        "control: standalone verify accepts the honest proof"
    );
    // Tamper: the same proof against a corrupted logits claim must REJECT.
    let mut vt = Transcript::new(fx.label);
    assert!(
        !verify_model_sound(
            &pcs, &out.x0_c, fx.x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps,
            out.adims, out.ldims, out.hdims, out.logits_value + E::from(1u64), &mut vt,
            &out.proof, &silu_specs, &leaves, &rope_cfg),
        "tampered logits claim must reject"
    );

    // ------------------------------------------------------------------
    // THE AUDITOR-BOUNDARY GATE (`crate::verifier_boundary`).
    //
    // The same proof, checked from a statement that CANNOT hold a prover
    // handle — no `LayerCommitted` (which owns a `LigeroProverState`, i.e.
    // the weights themselves), no `LayerCapture` (which owns
    // `DeviceResident` GPU handles and the whole forward witness), no
    // `&dyn Fn(B) -> B`. It must reach the SAME verdict on both arms, or
    // the boundary is checking a different statement than the in-process
    // verifier and is worthless.
    //
    // The rejection arm is the load-bearing one. A boundary gated on
    // acceptance alone is exactly the A2 shape `verifier_twin_pins`
    // documents: two verifiers that agree on honest input and diverge on a
    // forgery.
    let silu_tbls: Vec<&[B]> = weights.iter().map(|w| w.silu_table).collect();
    let stmt = crate::verifier_boundary::statement_of(
        &pcs,
        fx.label,
        &out.x0_c,
        fx.x0_frac,
        &out.w_unemb_c,
        out.w_unemb_frac,
        &out.w_embed_c,
        Some(&out.token_ids[..]),
        &out.out,
        out.hide_activations,
        &out.committed,
        &out.views,
        &silu_tbls,
        &leaves,
        out.adims,
        out.ldims,
        out.hdims,
        out.logits_value,
        &rope_cfg);
    assert!(stmt.shape_ok(), "the honest statement passes its own structural screen");
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "the handle-free boundary verifier must ACCEPT the honest proof"
    );
    let mut bad = stmt.clone();
    bad.logits_value[0] = bad.logits_value[0].wrapping_add(1);
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
        "the boundary verifier must REJECT a tampered logits claim"
    );
    // …and a tampered ROOT: the statement's commitments are what seed the
    // transcript, so swapping one must diverge Fiat-Shamir.
    let mut bad_root = stmt.clone();
    bad_root.layers[0].roots.gate[0] ^= 1;
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&bad_root, &out.proof),
        "the boundary verifier must REJECT a tampered weight commitment"
    );
    // …and an ARITY MISMATCH between the statement and the proof.
    //
    // FOUND BY MUTATION (`scripts/mutants.sh inplace src/verifier_boundary.rs`):
    //   src/verifier_boundary.rs:297:25: replace || with && in verify_sound_inference
    // survived the whole suite. That `||` is
    //   `if !stmt.shape_ok() || proof.layers.len() != stmt.layers.len()`
    // and under `&&` the arity half stops biting whenever the statement's own
    // structural screen passes — which for an honest-shaped statement it
    // always does. The consequence is not cosmetic: the verifier walks
    // `stmt.layers`, so the layer counts are the only thing tying "the proof I
    // verified" to "the statement I was handed".
    //
    // HONEST LIMIT, because §5 says a gate must say what it does not prove:
    // these two arms pass, and the `||`-to-`&&` mutant STILL SURVIVES. They
    // do not isolate the arity clause, because Fiat-Shamir already covers it
    // (the statement's per-layer roots seed the transcript, so a different
    // layer count draws different challenges). See the GREEN annotation at
    // `verifier_boundary::verify_sound_inference` and MUTATION_LEDGER.md.
    // They are kept because the BEHAVIOUR they gate — reject, in both
    // directions — is the contract, however it is enforced.
    //
    // Both directions, because the guard is an inequality.
    let mut short_stmt = stmt.clone();
    short_stmt.layers.pop();
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&short_stmt, &out.proof),
        "a statement declaring FEWER layers than the proof carries must be REJECTED — \
         otherwise the trailing layer proofs are never verified"
    );
    let mut long_stmt = stmt.clone();
    let dup = long_stmt.layers[0].clone();
    long_stmt.layers.push(dup);
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&long_stmt, &out.proof),
        "a statement declaring MORE layers than the proof carries must be REJECTED"
    );
}

/// GATE: **the verifier's softmax denominator has exactly ONE source, and it
/// is `exp_public(proof.rho)`.**
///
/// **RETARGETED 2026-08-20 (`BREAK3_RIDERS.md` rider 2).** This used to
/// corrupt `caps[0].attn_cap.heads[0].denom_field[0]` — the copy the verifier
/// was HANDED — and assert a refusal. That copy is gone: the verifier derives
/// the denominators from the wide-exp deltas, so the corruption is a no-op and
/// the old assertion would be asserting the wrong thing. Per the repo rule the
/// gate is retargeted at the structural fact, in two arms:
///
/// 1. corrupting the CAPTURE's denominator after proving changes NOTHING —
///    the verifier never reads it. That is the property, executed.
/// 2. corrupting the PROOF's wide-exp delta — the one source — rejects.
///
/// Arm 1 is the interesting one: if a future refactor re-plumbs a capture
/// denominator into the verifier, arm 1 goes red.
///
/// HONEST LIMIT, kept from the previous version: arm 2 does not ISOLATE the
/// denominator derivation — a changed delta moves the exp claim and the
/// absorbed reveal too. The isolating gate is
/// `resident::attn::sound::tests::a_softmax_normalizer_that_is_not_the_exp_row_sum_is_refused`,
/// which forges the PROVER's denominator against a `Wo = 0` head so the
/// arithmetic is D-invariant and only the derivation can refuse.
///
/// THE ISOLATING GATE NOW EXISTS:
/// `resident::attn::sound::tests::a_softmax_normalizer_that_is_not_the_exp_row_sum_is_refused`.
/// An earlier draft of this comment said it "cannot be built from outside this
/// module (the requant proof's fields are private)" — WRONG, and wrong in the
/// same way the Ligero opening's privacy excuse was wrong (see
/// `hash_pcs::ligero_query_set_depends_on_the_claimed_opening`). It does not
/// need the requant's private fields at all: make one head's Wo ZERO, so its
/// numerator is identically zero, so `q ≡ rem ≡ 0` and the reconstruction
/// `(q·D + rem)·2^-f = 0` for EVERY D. Hand prover and verifier the same forged
/// D and nothing else in the protocol moves. Mutation-checked: with the tie
/// deleted the forged normalizer is ACCEPTED.
///
/// The binding itself is not in doubt — it is what the host prover does
/// (`stark::attn::faithful_ext` ties `exp_row_sums` to the requant denominator)
/// and the residency port simply dropped it.
#[test]
fn the_verifiers_softmax_denominator_has_one_source_and_it_is_the_proof() {
    let dims = InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let mk_tbl = |n: usize, seed: usize| -> Vec<B> {
        (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
    };
    let r = vec![B::from(1u64); s];
    let o = Owned {
        wqs: (0..2).map(|h| mk(dm * dh, h + 1)).collect(),
        wos: (0..2).map(|h| mk(dh * dm, h + 2)).collect(),
        wks: vec![mk(dm * dh, 3)],
        wvs: vec![mk(dm * dh, 4)],
        wgate: mk(dm * df, 5),
        wup: mk(dm * df, 6),
        wdown: mk(df * dm, 7),
        silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, 8),
        r: r.clone(),
    };
    let weights = vec![LayerWeights {
        heads: (0..2).map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] }).collect(),
        kv: vec![KvW { wk: &o.wks[0], wv: &o.wvs[0] }],
        wgate: &o.wgate,
        wup: &o.wup,
        wdown: &o.wdown,
        silu_table: &o.silu,
        attn_r: &o.r,
        mlp_rf: &o.r,
        scales: crate::scale::WeightScales::NONE,
    }];
    let field_w = vec![LayerFieldWeights {
        wq: o.wqs.iter().map(|w| fp8_field(w)).collect(),
        wo: o.wos.iter().map(|w| fp8_field(w)).collect(),
        wk: o.wks.iter().map(|w| fp8_field(w)).collect(),
        wv: o.wvs.iter().map(|w| fp8_field(w)).collect(),
        gate: fp8_field(&o.wgate),
        up: fp8_field(&o.wup),
        down: fp8_field(&o.wdown),
    }];
    let w_unemb = mk(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let attn_r = vec![r.clone()];
    let pcs = LigeroPcs::shipped();
    // ONE source for the input exponent: the prover's argument and the
    // verifier's must be the same value, not two literals that happen to
    // agree (`cert_verify`'s hard-coded `4` was exactly that trap).
    let x0_frac = 4u32;
    let _gx = embed_table_for(&x0, dims);
    let mut out = prove_model_sound(
        &pcs, &x0, x0_frac, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&w_unemb), &r, &attn_r, &attn_r,
        &rope_cfg, dims, b"model-denom-gate", false,
        None,
    );
    // The PUBLIC SiLU specs — built from the tables THIS TEST handed the
    // forward, never from `out.caps` (prover-supplied): see
    // `verify_model_sound`.
    let silu_owned: Vec<_> =
        weights
            .iter()
            .zip(&out.caps)
            .map(|(lw, cap)| {
                crate::resident::mlp::sound::silu_spec_of(lw.silu_table, cap.mlp.silu_index_spec())
            })
            .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    // The PUBLIC leaf exponents — same provenance rule as the SiLU specs:
    // the weights THIS TEST handed the forward, never `out.caps`.
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    assert!(out.verified, "control: the honest proof verifies");
    let mut ct = Transcript::new(b"model-denom-gate");
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps,
            out.adims, out.ldims, out.hdims, out.logits_value, &mut ct, &out.proof,
            &silu_specs, &leaves, &rope_cfg),
        "control: standalone verify accepts"
    );

    // ARM 1: corrupt the CAPTURE's denominator. The verifier does not read it
    // — it derives its own from `proof.rho` — so the verdict must not move.
    out.caps[0].attn_cap.heads[0].denom_field[0] += B::from(1u64);
    out.caps[0].attn_cap.heads[0].denom[0] += 1;
    let mut vt = Transcript::new(b"model-denom-gate");
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps,
            out.adims, out.ldims, out.hdims, out.logits_value, &mut vt, &out.proof,
            &silu_specs, &leaves, &rope_cfg),
        "the verifier must not read a softmax denominator off the prover's capture — if this \
         fails, a capture-supplied denominator has been re-plumbed into the verifier and the \
         statement channel `BREAK3_RIDERS.md` rider 2 deleted is back"
    );

    // ARM 2: corrupt THE source — a wide-exp delta in the proof — and the
    // whole chain must reject. The reveal is now one record per CAUSAL BLOCK
    // (`causal_blocks`); the LAST block is the widest one and is present at
    // every arity, so that is the one this arm reaches into.
    let last = out.proof.layers[0].attn.heads[0].wide_exp.len() - 1;
    let d0 = out.proof.layers[0].attn.heads[0].wide_exp[last].rho[1];
    out.proof.layers[0].attn.heads[0].wide_exp[last].rho[1] = d0 + 1;
    let mut vt2 = Transcript::new(b"model-denom-gate");
    assert!(
        !verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps,
            out.adims, out.ldims, out.hdims, out.logits_value, &mut vt2, &out.proof,
            &silu_specs, &leaves, &rope_cfg),
        "a tampered wide-exp delta — the ONE source of the softmax denominator — must reject"
    );
}

/// **GATE — THE CAUSAL COVER, at the proof.**
///
/// Two arms, and they say different things:
///
/// * **ACCOUNTING.** The prover emits exactly one wide-exp record per block
///   of `causal_blocks(n_s_vars, n_dim_vars)` and the revealed deltas total the cover
///   AREA, strictly less than `s²`. Every position it does NOT reveal is
///   strictly above the diagonal. Before the cover this sum was `s²` and the
///   `<` was an `==`, so this arm is red on the pre-cover prover.
/// * **FORGERY.** A position that IS inside the cover but strictly above the
///   diagonal is masked: `exp` there is zero by public construction. Give it
///   the maximal weight the encoding admits (`delta = 0`, i.e. "this key
///   attained the row max") and the chain must REFUSE — the reconstructed
///   scaled score no longer matches the committed `Q·Kᵀ`.
///
/// Outside the cover the same forgery is not merely refused, it is
/// UNREPRESENTABLE: there is no proof field for those positions and
/// `exp_denominators_blocks` writes zero.
#[test]
fn a_masked_position_cannot_carry_attention_weight() {
    let fx = sound_fx_inputs();
    let mut out = fx.prove();
    assert!(out.verified, "control: the honest proof must verify");
    let weights = fx.weights();
    let silu_owned: Vec<_> = weights
        .iter()
        .zip(&out.caps)
        .map(|(lw, cap)| {
            crate::resident::mlp::sound::silu_spec_of(lw.silu_table, cap.mlp.silu_index_spec())
        })
        .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();

    let ns = out.adims.n_s_vars;
    let s = 1usize << ns;
    let blocks = crate::resident::attn::sound::causal_blocks(ns, out.adims.n_dim_vars);

    // ARM 1 — ACCOUNTING (and ARM 0, elementwise, on the same walk).
    let tables = crate::resident::attn::sound::wide_exp_tables_spec(out.adims);
    let mask_term =
        (1u64 << crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2) << tables.cfg.frac_bits;
    let mut covered = vec![false; s * s];
    let mut revealed = 0usize;
    let mut masked_checked = 0usize;
    for hp in &out.proof.layers[0].attn.heads {
        assert_eq!(hp.wide_exp.len(), blocks.len(), "one wide-exp record per causal block");
        assert_eq!(hp.scores_mm.len(), blocks.len(), "one Q·Kᵀ reduction per causal block");
        revealed = 0;
        for (&(nrv, ncv, row_lo), we) in blocks.iter().zip(&hp.wide_exp) {
            let (rows, cols) = (1usize << nrv, 1usize << ncv);
            assert_eq!(we.rho.len(), rows * cols, "block reveal arity");
            assert_eq!(we.s_max.len(), rows, "block s_max arity");
            revealed += we.rho.len();
            let factored =
                crate::resident::attn::sound::block_mask(out.adims.n_dim_vars, row_lo).is_some();
            for r in 0..rows {
                for c in 0..cols {
                    covered[(row_lo + r) * s + c] = true;
                    // ARM 0 — **THE EXP VECTOR IS BIT-IDENTICAL ACROSS THE
                    // MASK FACTORISATION**, position by position, on a real
                    // proof. The multiplexer writes 0 at a masked position;
                    // the pre-factorisation form read the `2^(26+frac)` mask
                    // term out of the delta and UNDERFLOWED to 0. Those two
                    // agree only if the delta the residual reconstructs is
                    // past the table's zeroing threshold, which is
                    // `causal_mask_dominates`' promise and is asserted here
                    // rather than assumed. At an UNMASKED position `rho` IS
                    // the delta, so there is nothing to check but its sign.
                    let rho = we.rho[r * cols + c];
                    if factored && c > row_lo + r {
                        let delta = (rho + mask_term as i64) as u64;
                        assert_eq!(
                            tables.exp_fixed_from_delta(delta),
                            0,
                            "the pre-factorisation exp at masked (r={}, c={c}) was NOT zero \
                             (rho={rho}, delta={delta}) — the multiplexer's zero would CHANGE \
                             the model arithmetic",
                            row_lo + r
                        );
                        masked_checked += 1;
                    } else {
                        assert!(rho >= 0, "an unmasked residual IS the delta, hence >= 0");
                    }
                }
            }
        }
    }
    assert!(masked_checked > 0, "no masked position inside the cover — ARM 0 checked nothing");
    assert!(
        revealed < s * s,
        "the wide-exp reveal is still DENSE ({revealed} of {} positions) — the causal cover              is not doing anything",
        s * s
    );
    for i in 0..s {
        for j in 0..s {
            assert!(
                covered[i * s + j] || j > i,
                "the prover skipped the UNMASKED score (i={i}, j={j})"
            );
        }
    }
    // The `s_max` half is unchanged: the cover's row ranges partition `[0, s)`.
    let smax_total: usize =
        out.proof.layers[0].attn.heads[0].wide_exp.iter().map(|w| w.s_max.len()).sum();
    assert_eq!(smax_total, s, "one s_max per query row, still");

    // ARM 2 — FORGERY at a masked position INSIDE the cover.
    let (mut b, mut idx) = (usize::MAX, 0usize);
    'find: for (bi, &(nrv, ncv, row_lo)) in blocks.iter().enumerate() {
        let (rows, cols) = (1usize << nrv, 1usize << ncv);
        for r in 0..rows {
            for c in 0..cols {
                if c > row_lo + r {
                    (b, idx) = (bi, r * cols + c);
                    break 'find;
                }
            }
        }
    }
    assert!(b != usize::MAX, "the cover must contain at least one masked position to forge");
    out.proof.layers[0].attn.heads[0].wide_exp[b].rho[idx] = 0;
    let mut vt = Transcript::new(b"masked-weight-gate");
    assert!(
        !verify_model_sound(
            &fx.pcs, &out.x0_c, fx.x0_frac, &out.w_unemb_c, out.tok(), &out.committed,
            &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt, &out.proof,
            &silu_specs, &leaves, &fx.rope_cfg),
        "a MASKED score was given the maximal softmax weight and the proof still verified"
    );
}

/// GATE (tamper, GQA batching): swapping two kv groups' K/V chains must
/// reject.
///
/// HONEST LIMITS OF THIS GATE, because an earlier version of this comment
/// overclaimed and a red-team pass called it: the swap perturbs so much that
/// it rejects in the sum-check's very FIRST round (the substituted proof was
/// built against the other group's RLC target), and it would independently
/// fail at the Ligero opening of `wk[g]`. So it demonstrates that groups are
/// not interchangeable — it does NOT isolate the claim-to-group binding. The
/// property that actually needed a gate is that the RLC binds each claim's
/// VALUE, and that is
/// `resident::reduce::tests::batch_claims_rejects_an_adaptively_forged_claim`,
/// which replays the executed forgery against the primitive directly.
#[test]
fn whole_model_rejects_swapped_kv_group_proofs() {
    let dims = InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 4,
        n_kv_heads: 2,
        n_vocab_vars: 2,
    };
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let mk_tbl = |n: usize, seed: usize| -> Vec<B> {
        (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
    };
    let r = vec![B::from(1u64); s];
    // Distinct K/V weights per group — with identical weights the two chains
    // would be genuinely interchangeable and the gate would prove nothing.
    let o = Owned {
        wqs: (0..4).map(|h| mk(dm * dh, h + 1)).collect(),
        wos: (0..4).map(|h| mk(dh * dm, h + 2)).collect(),
        wks: (0..2).map(|g| mk(dm * dh, 40 + g * 7)).collect(),
        wvs: (0..2).map(|g| mk(dm * dh, 60 + g * 11)).collect(),
        wgate: mk(dm * df, 5),
        wup: mk(dm * df, 6),
        wdown: mk(df * dm, 7),
        silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, 8),
        r: r.clone(),
    };
    let weights = vec![LayerWeights {
        heads: (0..4).map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] }).collect(),
        kv: (0..2).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
        wgate: &o.wgate,
        wup: &o.wup,
        wdown: &o.wdown,
        silu_table: &o.silu,
        attn_r: &o.r,
        mlp_rf: &o.r,
        scales: crate::scale::WeightScales::NONE,
    }];
    let field_w = vec![LayerFieldWeights {
        wq: o.wqs.iter().map(|w| fp8_field(w)).collect(),
        wo: o.wos.iter().map(|w| fp8_field(w)).collect(),
        wk: o.wks.iter().map(|w| fp8_field(w)).collect(),
        wv: o.wvs.iter().map(|w| fp8_field(w)).collect(),
        gate: fp8_field(&o.wgate),
        up: fp8_field(&o.wup),
        down: fp8_field(&o.wdown),
    }];
    let w_unemb = mk(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let attn_r = vec![r.clone()];
    let pcs = LigeroPcs::shipped();
    // ONE source for the input exponent: the prover's argument and the
    // verifier's must be the same value, not two literals that happen to
    // agree (`cert_verify`'s hard-coded `4` was exactly that trap).
    let x0_frac = 4u32;
    let _gx = embed_table_for(&x0, dims);
    let mut out = prove_model_sound(
        &pcs, &x0, x0_frac, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&w_unemb), &r, &attn_r, &attn_r,
        &rope_cfg, dims, b"model-kv-swap-gate", false,
        None,
    );
    // The PUBLIC SiLU specs — built from the tables THIS TEST handed the
    // forward, never from `out.caps` (prover-supplied): see
    // `verify_model_sound`.
    let silu_owned: Vec<_> =
        weights
            .iter()
            .zip(&out.caps)
            .map(|(lw, cap)| {
                crate::resident::mlp::sound::silu_spec_of(lw.silu_table, cap.mlp.silu_index_spec())
            })
            .collect();
    let silu_specs: Vec<&dyn Fn(B) -> B> =
        silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    // The PUBLIC leaf exponents — same provenance rule as the SiLU specs:
    // the weights THIS TEST handed the forward, never `out.caps`.
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    assert!(out.verified, "control: the honest proof verifies");
    assert_eq!(out.proof.layers[0].attn.kv.len(), 2, "two kv groups");

    out.proof.layers[0].attn.kv.swap(0, 1);
    let mut vt = Transcript::new(b"model-kv-swap-gate");
    assert!(
        !verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps,
            out.adims, out.ldims, out.hdims, out.logits_value, &mut vt, &out.proof,
            &silu_specs, &leaves, &rope_cfg),
        "swapping two kv groups' K/V chains must reject"
    );
}

// =======================================================================
// DYADIC_REWORK.md gates. See §6.
// =======================================================================

/// A whole-model fixture with REALISTIC weight magnitudes — the shape the
/// bench uses and the shape every previous fixture avoided.
///
/// This matters more than it looks. The pre-existing fixtures emit weights in
/// `{0, 0.5, 1.0}`, i.e. everything sits at frac ≤ 1, so every declared
/// exponent in the forward was accidentally correct and the whole class of
/// wrong-exponent bugs was invisible to the test suite while the SOUND bench
/// panicked at every configuration. Zero-mean ~0.0625 weights put the fp8
/// operands on a genuinely fine grid (frac 9) and the MLP output at frac ~51,
/// which is what exercises the rework.
struct Realistic {
    wqs: Vec<Vec<Fp8>>,
    wos: Vec<Vec<Fp8>>,
    wks: Vec<Vec<Fp8>>,
    wvs: Vec<Vec<Fp8>>,
    wgate: Vec<Fp8>,
    wup: Vec<Fp8>,
    wdown: Vec<Fp8>,
    silu: Vec<B>,
    r: Vec<B>,
    w_unemb: Vec<Fp8>,
}

/// What makes a fixture "realistic". The defaults reproduce the historical
/// fixture exactly, so every existing gate's transcript is unchanged; the
/// REAL-NORMALIZER gate turns the knobs on.
#[derive(Clone, Copy)]
struct RealisticCfg {
    /// `0` = `r = 1`, i.e. **RMSNorm is the identity**. Every budget
    /// measurement of this path before the review was taken here, which is
    /// why the reported margin was not the real margin.
    r_frac: u32,
    /// `4` = the small-integer fixture input. `21` = the bf16 embedding grid
    /// a real checkpoint's `tok_emb` sits on.
    x0_frac: u32,
    /// `false` = 13 hash-derived entries. `true` = 256 bf16 SiLU samples over
    /// a symmetric range, which is what a real block's public table is and
    /// contributes a representative exponent to the MLP chain.
    real_silu: bool,
    /// Multiplier on the fixture's weight magnitudes. `1.0` is the historical
    /// `+-0.03`, for which a block's output is far SMALLER than its input, so
    /// the residual never grows and no row scale ever saturates — which is
    /// exactly why the tiny fixture could not see wall #4 while the real
    /// checkpoint died at depth 3. Above ~64 the block AMPLIFIES, the
    /// activation's rms outruns a fixed row-scale exponent, and the fixture is
    /// in the real checkpoint's regime. See [`depth_gate`].
    w_scale: f64,
    /// Multiply the SECOND HALF of the input rows by `2^loud_tail`, giving the
    /// activation a position-localized dynamic range.
    ///
    /// Wall #6's per-block scale only does anything when consecutive runs of
    /// `h` carry different magnitudes, and `h` is laid out `s × d_ff`, so a
    /// block spans whole rows. Every fixture here builds a uniform input, which
    /// makes every block's `operand_frac` equal and the SPREAD zero — i.e.
    /// `blocked_operand_frac` reduces to the per-tensor `quantized_frac` and the
    /// validator's `mlp.h_op_s` row is numerically pre-#6 even at two blocks.
    /// `0` (the default) keeps every existing gate byte-identical.
    loud_tail: u32,
    /// Derive every RMSNorm row scale from the buffer it normalizes
    /// (`resident::model::faithful_inference::derive_inference_row_scales`) instead of
    /// using the fixture's one hand-built `r`. This is what the shipped
    /// harness does; `false` keeps the historical single `r` so existing
    /// gates' transcripts are unchanged.
    derive_scales: bool,
    /// **FORGE ONE DERIVED ROW SCALE, ON THE PROVER SIDE** — the missing
    /// half of `BREAK3_RIDERS.md` §2.9 gate 2.
    ///
    /// That gate mutates the row-scale vector on the VERIFIER side only, and
    /// `reduce::absorb_row_scales` binds the vector into the transcript
    /// before the row-scale sum-check's challenge — so a ONE-SIDED mutation
    /// diverges the transcript and everything downstream refuses, with or
    /// without a certificate. It measured the absorb, not the certificate
    /// (red team round 14, exposure 4).
    ///
    /// Forging HERE, before `mk_w_realistic`, means the prover normalizes by
    /// the wrong scale and BOTH parties absorb the same vector. Every
    /// transcript-level defence then agrees, and the only thing left that can
    /// notice is `rowscale_certify::verify_rowscale_certificate` clause (3),
    /// `check_rsqrt_at`.
    forge_row_scale: RowScaleForge,
    /// Derive the row scales INSIDE the proven forward
    /// ([`SeqInput::row_scale_bits`]) instead of running
    /// `derive_inference_row_scales`'s shadow forward first. Requires
    /// `derive_scales`. Same rule, same values — which is the whole claim, and
    /// `inline_row_scales_are_bit_identical_to_the_shadow_forward` holds it.
    inline_row_scales: bool,
}

/// Which site [`RealisticCfg::forge_row_scale`] corrupts. Row 0 in each case,
/// doubled — an `r` that is no longer any row's rsqrt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RowScaleForge {
    #[default]
    None,
    /// `final_rf[0]` — the model head's d-RMSNorm.
    Head,
    /// `attn_r[0][0]` — layer 0's attention RMSNorm.
    Attn,
    /// `mlp_rf[0][0]` — layer 0's MLP RMSNorm.
    Mlp,
}

impl Default for RealisticCfg {
    fn default() -> Self {
        Self {
            r_frac: 0,
            x0_frac: 4,
            real_silu: false,
            w_scale: 1.0,
            loud_tail: 0,
            derive_scales: false,
            forge_row_scale: RowScaleForge::None,
            inline_row_scales: false,
        }
    }
}

fn realistic_fixture(dims: InferenceDims) -> Realistic {
    realistic_fixture_l(dims, 0)
}

/// [`realistic_fixture`] with a per-LAYER seed offset, so a multi-layer gate
/// gets genuinely different layers (identical layers would make the chained
/// `layer.x` exponent trivially the same at every depth, which is the one
/// thing a chaining gate must not do).
fn realistic_fixture_l(dims: InferenceDims, layer: usize) -> Realistic {
    realistic_fixture_cfg(dims, layer, RealisticCfg::default())
}

fn realistic_fixture_cfg(
    dims: InferenceDims,
    layer: usize,
    cfg: RealisticCfg,
) -> Realistic {
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    // The bench's deterministic multiplicative hash, verbatim.
    let wv = |i: usize, seed: usize| -> f64 {
        let h = ((i as u64).wrapping_add(seed as u64).wrapping_mul(2654435761)) >> 11;
        ((h % 2048) as f64 / 2048.0 - 0.5) * 0.0625 * cfg.w_scale
    };
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(wv(i, seed))).collect()
    };
    let o = layer * 1000;
    Realistic {
        wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, o + h + 1)).collect(),
        wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, o + h + 2)).collect(),
        wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, o + g + 3)).collect(),
        wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, o + g + 4)).collect(),
        wgate: mk(dm * df, o + 5),
        wup: mk(dm * df, o + 6),
        wdown: mk(df * dm, o + 7),
        silu: if cfg.real_silu {
            // THE PUBLIC TABLE, recomputed from the SiLU definition on the
            // fp8 bins the index map uses — the object a verifier builds for
            // itself (`silu_public_table`), not a hand-rolled sampling.
            crate::resident::mlp::sound::silu_public_table::<Bf16>()
        } else {
            // Hash-derived CONTENT at the right SHAPE: one entry per fp8 bin,
            // so the gather is well-defined, but not SiLU — which is what a
            // protocol gate wants (it must not be able to pass by accident on
            // a table that happens to be the real one).
            (0..crate::resident::mlp::sound::SILU_TABLE_LEN)
                .map(|i| Bf16::quantize(wv(i, o + 8)).to_field::<B>())
                .collect()
        },
        // A REAL row scale: `round(2^k/rms) · 2^-k` with the magnitude forced
        // ODD so `scale::leaf_frac(r) == k` exactly. `k = 0` gives `r = 1`.
        r: if cfg.r_frac == 0 {
            vec![B::from(1u64); s]
        } else {
            (0..s)
                .map(|i| {
                    // The x0 fixture's rows have rms ~ 0.02, so the true rsqrt
                    // row scale is ~50 and `n1 = x·r` lands near 1 — which is
                    // the point of normalizing, and what keeps `n1` on the fp8
                    // grid instead of underflowing it. Varied per row, and
                    // ODD, so `scale::leaf_frac(r) == r_frac` exactly.
                    let rm = ((50u64 << cfg.r_frac) + 2 * i as u64) | 1;
                    crate::wide::fixed_point_to_field::<B>(false, rm, cfg.r_frac)
                })
                .collect()
        },
        w_unemb: mk(dm * vocab, 99),
    }
}

fn realistic_dims() -> InferenceDims {
    InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 3,
        n_ff_vars: 4,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 4,
    }
}

/// [`realistic_dims`] widened until the operand edge has MORE THAN ONE BLOCK:
/// `s·d_ff = 8·32 = 256 = 2 · OPERAND_BLOCK`.
///
/// `realistic_dims` sits at 64, under the 128-element block, so
/// [`crate::scale::operand_block`] clamps and every wall-#6 quantity it
/// produces is the one-block degenerate one — `block_frac[0] == tensor_frac`,
/// spread 0, every residual the identity. Kept as a SEPARATE shape rather than
/// a change to `realistic_dims`, because eleven gates pin numbers measured at
/// the latter and moving them all would obscure what this one is for.
fn blocked_realistic_dims() -> InferenceDims {
    InferenceDims { n_s_vars: 3, n_ff_vars: 5, ..realistic_dims() }
}

/// Everything a realistic-fixture gate needs, including the two VERIFIER-HELD
/// public inputs net (2) added: the leaf exponents and the RoPE config.
struct RealisticRun {
    pcs: LigeroPcs,
    out: ModelSoundOutcome,
    /// The HEAD's row scale (`final_rf`). Equal to the fixture's single `r`
    /// unless `RealisticCfg::derive_scales` is on.
    r: Vec<B>,
    // `attn_r` / `mlp_rf` USED to be carried here so a gate could hand the
    // verifier a substituted one. §2.7 moved them into `out.proof`, which is
    // where the gates read and tamper them now. `r` stays: it is still an
    // INPUT — `public_params` needs it to rebuild an `AttnPublic` by hand.
    silu: Vec<B>,
    leaves: Vec<LayerLeafFracs>,
    rope_cfg: RopeConfig,
    /// The `x0_frac` this run was PROVEN at. Carried because a verifier
    /// argument is not a constant: `cert_verify` used to pass a literal `4`,
    /// which is right only while every caller happens to run at the default.
    /// The sibling helper `realistic_statement` had the same bug and it cost
    /// an auditor an honest proof at `x0_frac = 21`.
    x0_frac: u32,
}

/// Prove the realistic fixture and hand back everything a gate needs.
fn prove_realistic(label: &'static [u8]) -> RealisticRun {
    prove_realistic_nl(label, 1)
}

/// [`prove_realistic`] at `n_layers` DIFFERENT layers, so a gate can exercise
/// the chained `layer.x` exponent (layer `l > 0`'s input exponent is read off
/// layer `l−1`'s bf16 cast reveal, not off `x0_frac`).
fn prove_realistic_nl(label: &'static [u8], n_layers: usize) -> RealisticRun {
    prove_realistic_cfg(label, n_layers, RealisticCfg::default())
}

/// The MULTI-BLOCK realistic run, for a caller in another module.
///
/// `resident::mlp::sound`'s committed-`mlp.h` gates need a whole-model proof at
/// a genuinely multi-block operand edge — the exact fixture
/// `real_row_scale_inference_across_operand_blocks` uses — and neither
/// `RealisticCfg`'s fields nor `RealisticRun`'s are visible outside this
/// module. ONE accessor, rather than promoting a fixture's whole surface: the
/// fixture stays this module's private business and the caller gets the public
/// `ModelSoundOutcome` it actually reads.
pub(crate) fn blocked_realistic_outcome(label: &'static [u8]) -> ModelSoundOutcome {
    prove_realistic_dims(
        label,
        blocked_realistic_dims(),
        RealisticCfg {
            r_frac: 6,
            x0_frac: 21,
            real_silu: true,
            loud_tail: 8,
            ..RealisticCfg::default()
        },
    )
    .out
}

fn prove_realistic_cfg(
    label: &'static [u8],
    n_layers: usize,
    cfg: RealisticCfg,
) -> RealisticRun {
    prove_realistic_dims(label, InferenceDims { n_layers, ..realistic_dims() }, cfg)
}

/// [`prove_realistic_cfg`] at CALLER-CHOSEN dims — the same fixture, the same
/// weights recipe, the same row-scale derivation, so a gate can move ONE shape
/// knob without every other realistic gate's measured numbers moving with it.
///
/// Added for the operand edge: `realistic_dims` has `s·d_ff = 64`, i.e. ONE
/// [`crate::scale::OPERAND_BLOCK`], so every wall-#6 quantity it produces is
/// the degenerate one. `blocked_realistic_dims` is the same fixture past that.
fn prove_realistic_dims(
    label: &'static [u8],
    dims: InferenceDims,
    cfg: RealisticCfg,
) -> RealisticRun {
    let n_layers = dims.n_layers;
    let (s, dm) = (dims.s(), dims.dm());
    let os: Vec<Realistic> =
        (0..n_layers).map(|l| realistic_fixture_cfg(dims, l, cfg)).collect();
    let field_w: Vec<LayerFieldWeights> = os
        .iter()
        .map(|o| LayerFieldWeights {
            wq: o.wqs.iter().map(|w| fp8_field(w)).collect(),
            wo: o.wos.iter().map(|w| fp8_field(w)).collect(),
            wk: o.wks.iter().map(|w| fp8_field(w)).collect(),
            wv: o.wvs.iter().map(|w| fp8_field(w)).collect(),
            gate: fp8_field(&o.wgate),
            up: fp8_field(&o.wup),
            down: fp8_field(&o.wdown),
        })
        .collect();
    let o = &os[0];
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    // At the default `x0_frac = 4` this is the historical small-integer input.
    // At 21 it is a genuine bf16 buffer on the embedding grid: `2^-21·odd`, so
    // `quantized_frac` really reads 21 and the whole chain starts there.
    //
    // MAGNITUDE matters as much as the frac, and getting it wrong is SILENT: a
    // first version used mantissas of ~2^7 at frac 21, i.e. values ~1e-5, and
    // the whole of `n1 = x·r` underflowed the fp8 grid (min 2^-9 ≈ 0.002) to
    // ZERO — the proof still verified, of a forward that computes nothing.
    // Real Llama bf16 token embeddings are ~0.02, so the mantissa is ~2^15.
    let loud = |i: usize| -> u64 {
        if i >= s * dm / 2 { 1u64 << cfg.loud_tail } else { 1 }
    };
    let x0: Vec<B> = if cfg.x0_frac == 4 {
        (0..s * dm).map(|i| B::from((i % 3) as u64 * loud(i))).collect()
    } else {
        (0..s * dm)
            .map(|i| {
                let m = ((1u64 << (cfg.x0_frac - 6)) + (i as u64 % 4096) * 2 + 1) * loud(i); // odd·2^k
                crate::wide::fixed_point_to_field::<B>(i % 5 == 0, m, cfg.x0_frac)
            })
            .collect()
    };
    // ---- the row scales, under the knob ---------------------------------
    //
    // `derive_scales` USED TO BE DEAD: the field existed, one gate set it, and
    // this function built `vec![o.r; L]` regardless — so the gate that asked
    // for the shipped per-site derivation silently got the historical single
    // hand-built `r` at every site. It is honoured now
    // (`derive_inference_row_scales`, exactly as the bench and `depth_run`
    // call it); `false` is byte-identical to what this built before.
    assert!(
        !cfg.inline_row_scales || cfg.derive_scales,
        "inline_row_scales derives the scales; it is meaningless without derive_scales"
    );
    assert!(
        !cfg.inline_row_scales || cfg.forge_row_scale == RowScaleForge::None,
        "a forgery is a substitution BEFORE the forward; the inline path has nothing to substitute"
    );
    // INLINE: hand the prover placeholders and let its own forward derive. The
    // shadow `derive_inference_row_scales` below is skipped entirely — that is
    // the deletion, and the two arms agreeing bit-for-bit is the gate.
    let (attn_r, mlp_rf, final_rf) = if cfg.inline_row_scales {
        let ones = vec![B::from(1u64); s];
        (vec![ones.clone(); n_layers], vec![ones.clone(); n_layers], ones)
    } else if cfg.derive_scales {
        let seed = vec![vec![B::from(1u64); s]; n_layers];
        let seed_w = mk_w_realistic(&os, dims, &seed, &seed);
        // THE RULE FOLLOWS THE PROTOCOL VERSION. At version 1 the row-scale
        // certificate is live, and `BREAK3_RIDERS.md` §2.4 measures that the
        // PINNING rule's grid sustains no admissible accuracy against
        // `MIN_RSQRT_ACCURACY_BITS` — so a version-1 run derived by it would
        // be refused for being HONEST-but-coarse. The fixture picks the same
        // rule the protocol does, which is also what production must do.
        let d = if crate::rowscale_certify::rowscale_cert_version() >= 1 {
            crate::resident::model::faithful_inference::derive_inference_row_scales_certified(
                &x0, cfg.x0_frac, &seed_w, &rope_cfg, dims, cfg.r_frac,
            )
        } else {
            crate::resident::model::faithful_inference::derive_inference_row_scales(
                &x0, cfg.x0_frac, &seed_w, &rope_cfg, dims, cfg.r_frac,
            )
        };
        (d.attn_r, d.mlp_rf, d.final_rf)
    } else {
        (vec![o.r.clone(); n_layers], vec![o.r.clone(); n_layers], o.r.clone())
    };
    // THE PROVER-SIDE FORGERY, before the weights are built and therefore
    // before anything is normalized or absorbed. See
    // [`RealisticCfg::forge_row_scale`].
    let (mut attn_r, mut mlp_rf, mut final_rf) = (attn_r, mlp_rf, final_rf);
    match cfg.forge_row_scale {
        RowScaleForge::None => {}
        RowScaleForge::Head => final_rf[0] *= B::from(2u64),
        RowScaleForge::Attn => attn_r[0][0] *= B::from(2u64),
        RowScaleForge::Mlp => mlp_rf[0][0] *= B::from(2u64),
    }
    let weights = mk_w_realistic(&os, dims, &attn_r, &mlp_rf);
    let pcs = LigeroPcs::shipped();
    let _gx = embed_table_for(&x0, dims);
    let out = prove_model_sound(
        &pcs, &x0, cfg.x0_frac, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&o.w_unemb), &final_rf, &attn_r,
        &mlp_rf, &rope_cfg, dims, label, false,
        cfg.inline_row_scales.then_some(cfg.r_frac),
    );
    // The verifier's own leaf exponents, from the PUBLIC weights this fixture
    // handed the forward (never `out.caps`) — the `silu_specs` provenance rule.
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    RealisticRun {
        pcs,
        // Under `inline_row_scales` the fixture handed in a PLACEHOLDER; the
        // head scale the forward actually used is the one it wrote to the proof.
        r: if cfg.inline_row_scales { out.proof.final_rf.clone() } else { final_rf },
        out,
        silu: os[0].silu.clone(),
        leaves,
        rope_cfg,
        x0_frac: cfg.x0_frac,
    }
}

/// The fixture's `LayerWeights`, per layer, over caller-supplied row scales.
/// A free fn, not a closure: all three borrows must share ONE lifetime and
/// closure elision gives them three.
fn mk_w_realistic<'a>(
    os: &'a [Realistic],
    dims: InferenceDims,
    attn_r: &'a [Vec<B>],
    mlp_rf: &'a [Vec<B>],
) -> Vec<LayerWeights<'a>> {
    os.iter()
        .enumerate()
        .map(|(l, o)| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
            wgate: &o.wgate,
            wup: &o.wup,
            wdown: &o.wdown,
            silu_table: &o.silu,
            attn_r: &attn_r[l],
            mlp_rf: &mlp_rf[l],
            scales: crate::scale::WeightScales::NONE,
        })
        .collect()
}

// -----------------------------------------------------------------------
// WALL #4 — THE DEPTH GATE.
// -----------------------------------------------------------------------

/// What one depth run reports.
struct DepthRun {
    verified: bool,
    /// Everything a tamper gate needs to re-run the verifier standalone.
    vin: Option<Box<DepthVerifierInputs>>,
    /// Per layer, the `x3` residual's mantissa width at its own declared frac
    /// — the number that GREW with depth until it hit 62.
    x3_bits: Vec<u32>,
    /// Per layer, the binding `mlp.h` mantissa width.
    h_bits: Vec<u32>,
    /// Per site, the row scale's derived public exponent.
    site_fracs: Vec<u32>,
}

struct DepthVerifierInputs {
    pcs: LigeroPcs,
    out: ModelSoundOutcome,
    // The three row-scale vectors USED to be carried here so a gate could
    // hand the verifier a substituted one. §2.7 moved them into
    // `out.proof`, which is where the gates read and tamper them now.
    silu: Vec<B>,
    leaves: Vec<LayerLeafFracs>,
    rope_cfg: RopeConfig,
    x0_frac: u32,
}

/// Prove an `L`-layer stack in the REGIME wall #4 lives in, and report what
/// happened to the residual.
///
/// **The regime is the point.** The historical fixture's weights are `±0.03`,
/// for which a block's output is far SMALLER than its input: the residual
/// never grows, no row scale ever saturates, and the tiny fixture proved
/// happily at L=8 while the real checkpoint died at L=3. `w_scale` puts the
/// fixture where the real model is — blocks that AMPLIFY, so the activation's
/// rms outruns any fixed row-scale exponent.
///
/// `derive == false` is the PRE-FIX derivation: one global exponent
/// (`r_frac = ROW_SCALE_TARGET_BITS`) for every site, which is what saturates.
fn depth_run(label: &'static [u8], n_layers: usize, derive: bool) -> DepthRun {
    use crate::resident::model::faithful_inference::derive_inference_row_scales;
    let cfg = RealisticCfg {
        r_frac: crate::scale::ROW_SCALE_TARGET_BITS,
        x0_frac: 21,
        real_silu: true,
        // MEASURED, not guessed: swept 96 / 256 / 512 / 1024 / 2048 / 4096.
        // The pinned rule's residual budget is FLAT to 256 (19,16,16) and
        // trends from 512 on (20,23,29 at L=3); 2048 gives a clean 8-bit
        // trend over 6 layers with every fp8 weight still in range
        // (+-0.03*2048 = +-64 against fp8's 448).
        w_scale: 2048.0,
        loud_tail: 0,
        derive_scales: derive,
        forge_row_scale: RowScaleForge::None,
        inline_row_scales: false,
    };
    let dims = InferenceDims { n_layers, ..realistic_dims() };
    let (s, dm) = (dims.s(), dims.dm());
    let os: Vec<Realistic> =
        (0..n_layers).map(|l| realistic_fixture_cfg(dims, l, cfg)).collect();
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    // A real bf16 token embedding: `2^-21·odd`, magnitude ~0.02, so the
    // attention site's own rsqrt is ~50 and the chain starts where the real
    // checkpoint's does.
    let x0: Vec<B> = (0..s * dm)
        .map(|i| {
            let m = (1u64 << (cfg.x0_frac - 6)) + (i as u64 % 4096) * 2 + 1;
            crate::wide::fixed_point_to_field::<B>(i % 5 == 0, m, cfg.x0_frac)
        })
        .collect();
    // A free fn, not a closure: all three borrows must share ONE lifetime and
    // closure elision gives them three.
    fn mk_w<'a>(
        os: &'a [Realistic],
        dims: InferenceDims,
        attn_r: &'a [Vec<B>],
        mlp_rf: &'a [Vec<B>],
    ) -> Vec<LayerWeights<'a>> {
        os.iter()
            .enumerate()
            .map(|(l, o)| LayerWeights {
                heads: (0..dims.n_q_heads)
                    .map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] })
                    .collect(),
                kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
                wgate: &o.wgate,
                wup: &o.wup,
                wdown: &o.wdown,
                silu_table: &o.silu,
                attn_r: &attn_r[l],
                mlp_rf: &mlp_rf[l],
                scales: crate::scale::WeightScales::NONE,
            })
            .collect()
    }
    // ---- the derivation, under one rule or the other -------------------
    //
    // THE PRE-FIX RULE: one GLOBAL exponent `k` for every site, `rm` clamped
    // at 1. Identical sweep, identical buffers — the ONLY variable is whether
    // the exponent may follow the magnitude. That is what makes this an
    // executable mutation rather than a described one.
    let pinned = |x: &[B], f: Frac, rows: usize, cols: usize, k: u32| -> (Vec<B>, Frac) {
        if k == 0 {
            return (vec![B::from(1u64); rows], Frac::ZERO);
        }
        let two_k = 2f64.powi(k as i32);
        let r = crate::scale::row_rms(x, f, rows, cols)
            .iter()
            .map(|&rms| {
                let sc = if rms > 0.0 { two_k / rms } else { two_k };
                let rm = (sc.round().max(1.0) as u64) | 1;
                crate::wide::fixed_point_to_field::<B>(false, rm, k)
            })
            .collect();
        (r, Frac(k))
    };
    let seed = vec![vec![B::from(1u64); s]; n_layers];
    let seed_w = mk_w(&os, dims, &seed, &seed);
    let d = crate::resident::model::faithful_inference::derive_inference_row_scales_with(
        &x0,
        cfg.x0_frac,
        &seed_w,
        &rope_cfg,
        dims,
        crate::scale::ROW_SCALE_TARGET_BITS,
        if derive {
            &|x, f, r, c, t| crate::scale::rmsnorm_row_scales(x, f, r, c, t)
        } else {
            &pinned
        },
    );
    drop(seed_w);
    let (attn_r, mlp_rf, final_rf, site_fracs) = (d.attn_r, d.mlp_rf, d.final_rf, d.fracs);
    let field_w: Vec<LayerFieldWeights> = os
        .iter()
        .map(|o| LayerFieldWeights {
            wq: o.wqs.iter().map(|w| fp8_field(w)).collect(),
            wo: o.wos.iter().map(|w| fp8_field(w)).collect(),
            wk: o.wks.iter().map(|w| fp8_field(w)).collect(),
            wv: o.wvs.iter().map(|w| fp8_field(w)).collect(),
            gate: fp8_field(&o.wgate),
            up: fp8_field(&o.wup),
            down: fp8_field(&o.wdown),
        })
        .collect();
    let weights = mk_w(&os, dims, &attn_r, &mlp_rf);
    let pcs = LigeroPcs::shipped();
    let _gx = embed_table_for(&x0, dims);
    let out = prove_model_sound(
        &pcs, &x0, cfg.x0_frac, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&os[0].w_unemb), &final_rf,
        &attn_r, &mlp_rf, &rope_cfg, dims, label, false,
        None,
    );
    let x3_bits = out
        .caps
        .iter()
        .map(|c| {
            crate::scale::required_mantissa_bits(c.x3_wide.host_view(), Frac(c.x3_frac))
        })
        .collect();
    let h_bits = out
        .caps
        .iter()
        .map(|c| {
            crate::scale::required_mantissa_bits(c.mlp.h.host_view(), Frac(c.mlp.h_frac))
        })
        .collect();
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    let verified = out.verified;
    DepthRun {
        verified,
        vin: Some(Box::new(DepthVerifierInputs {
            pcs,
            out,
            silu: os[0].silu.clone(),
            leaves,
            rope_cfg,
            x0_frac: cfg.x0_frac,
        })),
        x3_bits,
        h_bits,
        site_fracs,
    }
}

/// **THE DEPTH GATE — wall #4, the thing the `small` config could not be.**
///
/// STATUS.md Table 3's two-factor sweep on the real checkpoint: full headline
/// WIDTH proves fine at L=1, and the NARROWEST width dies at L=3. Depth was
/// the only variable, and no lib gate could see it, because the tiny fixture's
/// `±0.03` weights make every block SHRINK its input — so the residual never
/// grows, no row scale ever saturates, and L=8 proved happily.
///
/// `depth_run` puts the fixture in the real checkpoint's regime (`w_scale`,
/// blocks that AMPLIFY) and this asserts the property depth actually needs:
/// the residual's mantissa does not GROW with depth. Layer 0 is allowed to be
/// the widest — the embedding-to-residual step is a real one-off jump — but
/// after it the budget must plateau, because a per-layer trend of even one bit
/// reaches 62 at some L and that L is not a property anyone chose.
///
/// Seconds; ungated (no `cuda` feature, no checkpoint).
#[test]
fn the_residual_budget_does_not_grow_with_depth_at_l3() {
    depth_budget_is_flat(3, b"wall4-depth-l3");
}

/// L=4 — one past the real checkpoint's measured boundary, and the depth at
/// which the acceptance run was required to pass.
#[test]
fn the_residual_budget_does_not_grow_with_depth_at_l4() {
    depth_budget_is_flat(4, b"wall4-depth-l4");
}

/// **THE DELETION'S ONLY GATE THAT MATTERS: BIT-IDENTITY.**
///
/// `derive_inference_row_scales` answers "what are the row scales?" with a
/// whole SHADOW FORWARD — `L` capturing layer runs plus `L` attention-half
/// probes, MEASURED at 83.3% + 16.6% of a bucket that at L=15 seq 4096 ran
/// 2380.55 s against PROVE's 708.55 s and that no bucket counted.
/// [`SeqInput::row_scale_bits`] answers it from inside the forward that is
/// being PROVEN, at the sites that forward already holds.
///
/// The claim is not "close enough", it is EQUAL: the same rule at the same
/// `(buffer, frac)` pair at every site, therefore the same field elements —
/// and therefore the same reveals, the same absorbs, the same challenges. So
/// this asserts the three row-scale vectors AND the prover's Fiat–Shamir
/// digest AND the serialized proof, byte for byte. If any of them moves, the
/// inline derivation is reading a different buffer or a different exponent
/// than the shadow forward did, and it is the CHANGE that is wrong.
///
/// `r_frac = 12` on the amplifying, bf16-grid fixture: a REAL normalizer whose
/// per-site exponents genuinely differ between sites, so an implementation
/// that quietly reused one site's exponent everywhere fails here.
#[test]
fn inline_row_scales_are_bit_identical_to_the_shadow_forward() {
    let dims = InferenceDims { n_layers: 3, ..realistic_dims() };
    let base = RealisticCfg {
        r_frac: 12,
        x0_frac: 21,
        real_silu: true,
        w_scale: 64.0,
        derive_scales: true,
        ..RealisticCfg::default()
    };
    let label = b"rscale-inline-vs-shadow";
    let shadow = prove_realistic_dims(label, dims, base);
    let inline =
        prove_realistic_dims(label, dims, RealisticCfg { inline_row_scales: true, ..base });

    // The fixture must actually exercise a REAL normalizer, or this gate is
    // comparing `r = 1` with `r = 1` and pins nothing.
    assert!(
        shadow.out.proof.attn_r.iter().flatten().any(|&v| v != B::from(1u64)),
        "r_frac 12 must produce a non-identity row scale, else this gate is vacuous"
    );

    assert_eq!(inline.out.proof.attn_r, shadow.out.proof.attn_r, "attn_r must be EQUAL");
    assert_eq!(inline.out.proof.mlp_rf, shadow.out.proof.mlp_rf, "mlp_rf must be EQUAL");
    assert_eq!(inline.out.proof.final_rf, shadow.out.proof.final_rf, "final_rf must be EQUAL");
    assert_eq!(
        inline.out.fs_prover, shadow.out.fs_prover,
        "the Fiat-Shamir transcript must not move: same bytes absorbed, same order"
    );
    assert_eq!(
        crate::proof_wire::proof_to_bytes(&inline.out.proof),
        crate::proof_wire::proof_to_bytes(&shadow.out.proof),
        "the serialized proof must be BYTE-IDENTICAL"
    );
    assert!(inline.out.verified && shadow.out.verified, "both arms must verify");
}

/// The `r_frac = 0` FIXTURE MODE — RMSNorm as the IDENTITY — still works
/// through the inline path. `rmsnorm_row_scales` short-circuits to `r = 1`
/// there, so both arms must land on it, and it is the setting every
/// pre-wall-#4 gate in this file was taken under.
#[test]
fn inline_row_scales_reproduce_the_identity_fixture_at_r_frac_zero() {
    let dims = InferenceDims { n_layers: 2, ..realistic_dims() };
    let base = RealisticCfg { derive_scales: true, ..RealisticCfg::default() };
    let label = b"rscale-inline-identity";
    let shadow = prove_realistic_dims(label, dims, base);
    let inline =
        prove_realistic_dims(label, dims, RealisticCfg { inline_row_scales: true, ..base });
    assert!(
        shadow.out.proof.attn_r.iter().flatten().all(|&v| v == B::from(1u64)),
        "r_frac 0 IS the identity fixture"
    );
    assert_eq!(inline.out.fs_prover, shadow.out.fs_prover);
    assert_eq!(
        crate::proof_wire::proof_to_bytes(&inline.out.proof),
        crate::proof_wire::proof_to_bytes(&shadow.out.proof)
    );
}

fn depth_budget_is_flat(n_layers: usize, label: &'static [u8]) {
    let run = depth_run(label, n_layers, true);
    assert!(
        run.verified,
        "the sound proof must VERIFY at L={n_layers} in the amplifying regime — \
         x3 mantissas {:?}, mlp.h mantissas {:?}",
        run.x3_bits, run.h_bits
    );
    assert_eq!(run.x3_bits.len(), n_layers);
    // The residual budget must PLATEAU after layer 0. `max over layers >= 1`
    // against `layer 0` is the honest form: layer 0 is the embedding step and
    // is allowed to be the outlier, everything after it must not trend.
    let tail = *run.x3_bits[1..].iter().max().expect("L >= 2");
    assert!(
        tail <= run.x3_bits[0] + 4,
        "the residual's mantissa GREW with depth: layer 0 {} bits, worst later \
         layer {tail} bits (all: {:?}). That is wall #4 — a per-layer trend \
         reaches the 62-bit budget at some depth, and which depth is not a \
         property anyone chose.",
        run.x3_bits[0],
        run.x3_bits,
    );
    for (l, &b) in run.h_bits.iter().enumerate() {
        assert!(
            b <= crate::scale::MANTISSA_BITS,
            "layer {l}'s mlp.h needs {b} bits against the {}-bit budget",
            crate::scale::MANTISSA_BITS
        );
    }
    // …and the run must actually EXERCISE the wall: at least one site's
    // derived exponent must exceed the pinned constant, or the fixture has
    // drifted back out of the amplifying regime and this gate is vacuous.
    let worst = *run.site_fracs.iter().max().expect("sites");
    assert!(
        worst > crate::scale::ROW_SCALE_TARGET_BITS,
        "no site needed an exponent above the pinned {} (site exponents {:?}) — \
         the fixture is no longer in the regime wall #4 lives in, so this gate \
         proves nothing. Raise RealisticCfg::w_scale.",
        crate::scale::ROW_SCALE_TARGET_BITS,
        run.site_fracs,
    );
}

/// **THE PER-SITE ROW-SCALE EXPONENT IS BOUND** — the `validate_exponents`
/// half of wall #4.
///
/// The fix gives every RMSNorm site its own public exponent, so the obligation
/// it inherits is that the VERIFIER uses each site's own. It already does, and
/// this pins it: `validate_exponents` recomputes
/// `n1 = rowscale(x_frac, leaf_frac(attn_r[l]))` and
/// `normed = rowscale(xc_frac, leaf_frac(mlp_rf[l]))` with a per-layer `l`
/// index, so nothing new was needed — but "nothing new was needed" is a claim
/// that has to be measured, because the alternative (one exponent read once
/// and reused for every layer) is exactly the defect class this repo keeps
/// finding, and it would be SILENT: every layer would verify against layer 0's
/// exponent.
///
/// Three clauses:
///   (a) the run really does give different layers different exponents,
///       or the gate cannot distinguish per-layer from once-for-all;
///   (b) the honest proof verifies;
///   (c) handing the verifier ANOTHER layer's row scale rejects.
#[test]
fn each_layers_row_scale_exponent_is_recomputed_by_the_verifier() {
    let run = depth_run(b"wall4-rscale-binding", 3, true);
    let mut v = *run.vin.expect("verifier inputs");
    // ONE SPEC PER LAYER. This built a single-element `specs` for a THREE-layer
    // run, so `verify_model_sound` short-circuited on its own arity check
    // (`silu_specs.len() != committed.len()`) before reading anything — and
    // clause (c) below was passing for that reason rather than for the row
    // scale it substitutes. Found by the RT45 red-team; the UNSWAPPED control
    // added below is what will catch the recurrence.
    let owned: Vec<_> = v
        .out
        .caps
        .iter()
        .map(|c| crate::resident::mlp::sound::silu_spec_of(&v.silu, c.mlp.silu_index_spec()))
        .collect();
    let specs: Vec<&dyn Fn(B) -> B> = owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    {
        let mut vt = Transcript::new(b"wall4-rscale-binding");
        assert!(
            verify_model_sound(
                &v.pcs, &v.out.x0_c, v.x0_frac, &v.out.w_unemb_c, v.out.tok(), &v.out.committed,
                &v.out.caps, v.out.adims, v.out.ldims,
                v.out.hdims, v.out.logits_value, &mut vt, &v.out.proof, &specs, &v.leaves,
                &v.rope_cfg),
            "CONTROL: with the row scales UNSWAPPED this verifier call must ACCEPT — \
             otherwise clause (c)'s rejection says nothing about row scales"
        );
    }

    // (a) the sites must NOT all share one exponent.
    let fracs: Vec<u32> = v
        .out
        .proof
        .attn_r
        .iter()
        .map(|r| crate::scale::leaf_frac(r).expect("leaf").get())
        .collect();
    assert!(
        fracs.iter().any(|f| *f != fracs[0]),
        "every layer's attention row scale landed on the same exponent {fracs:?} — \
         this gate cannot tell a per-layer read from a once-for-all one"
    );

    // (b) control.
    assert!(run.verified, "control: the honest proof verifies");

    // (c) give the verifier a DIFFERENT layer's row scale. Same shape, same
    //     provenance, wrong exponent — the substitution a once-for-all read
    //     would not notice.
    //
    // SINCE `BREAK3_RIDERS.md` §2.7 the substitution is made IN THE PROOF and
    // not in a verifier argument, because the argument no longer exists: the
    // row scales are `ModelSoundProof` payload. The swap is done in place and
    // undone, since `ModelSoundProof` is not `Clone` (it owns Ligero states) —
    // the same idiom `resident::model::train_sound`'s tamper sweep uses.
    for l in 1..fracs.len() {
        if fracs[l] == fracs[0] {
            continue;
        }
        let layer0 = v.out.proof.attn_r[0].clone();
        let saved = std::mem::replace(&mut v.out.proof.attn_r[l], layer0);
        let mut vt = Transcript::new(b"wall4-rscale-binding");
        let accepted = verify_model_sound(
            &v.pcs, &v.out.x0_c, v.x0_frac, &v.out.w_unemb_c, v.out.tok(), &v.out.committed,
            &v.out.caps, v.out.adims, v.out.ldims,
            v.out.hdims, v.out.logits_value, &mut vt, &v.out.proof, &specs, &v.leaves,
            &v.rope_cfg);
        v.out.proof.attn_r[l] = saved;
        assert!(
            !accepted,
            "layer {l}'s attention row scale replaced by layer 0's (exponent {} for \
             {}) must REJECT",
            fracs[0],
            fracs[l],
        );
    }
}

/// **THE MUTATION, EXECUTED.** The same stack, the same buffers, the same
/// ordered sweep — with the PRE-FIX rule (one GLOBAL row-scale exponent, `rm`
/// clamped at 1) instead of the per-site one. The residual budget must GROW
/// with depth under it, and must not under the fix.
///
/// This is the gate that makes the two above mean something: without it,
/// "L=3 verifies" is compatible with L=3 having always verified.
///
/// # Why the assertion is a TREND and not a panic
///
/// On the real checkpoint the pre-fix rule PANICS — `mlp h (silu⊙up)` needs 63
/// mantissa bits against 62 at layer 2. It cannot panic here, and the reason
/// is worth stating rather than tuning around: `mlp.h`'s width carries
/// `log2(d_model) + log2(d_ff)` bits of accumulation, which is 24 at the real
/// 2048/8192 shape and 7 at this fixture's 8/16. A tiny-dims gate is ~17 bits
/// short of the cliff however hard the fixture is driven — the `w_scale` sweep
/// confirms it: `mlp.h` sits at 36–41 bits from `w_scale` 96 to 4096 while the
/// RESIDUAL's own mantissa climbs 19→29.
///
/// So the gate asserts the MECHANISM, which is depth-invariant, instead of the
/// symptom, which is width-dependent: under the pinned exponent the residual's
/// budget trends upward with depth, and a trend of `k` bits per layer reaches
/// 62 at a depth nobody chose. That is a strictly stronger statement than "it
/// panicked at L=3 on one checkpoint".
#[test]
fn a_pinned_row_scale_exponent_makes_the_residual_budget_grow_with_depth() {
    const L: usize = 6;
    let pinned = match std::panic::catch_unwind(|| depth_run(b"wall4-pinned", L, false)) {
        // Panicking IS the real checkpoint's outcome and is a pass outright.
        Err(_) => return,
        Ok(r) => r,
    };
    let derived = depth_run(b"wall4-derived", L, true);
    let growth = |b: &[u32]| b[b.len() - 1] as i64 - b[0] as i64;
    let (gp, gd) = (growth(&pinned.x3_bits), growth(&derived.x3_bits));
    assert!(
        gp >= 4,
        "the PINNED row-scale exponent no longer makes the residual budget grow \
         ({:?}, {gp} bits over {L} layers), so this fixture has drifted out of \
         the regime wall #4 lives in and the depth gates are vacuous. Raise \
         RealisticCfg::w_scale.",
        pinned.x3_bits,
    );
    assert!(
        gd < gp,
        "the DERIVED per-site exponent must grow the residual budget LESS than \
         the pinned one — derived {:?} ({gd} bits), pinned {:?} ({gp} bits). \
         That contrast IS the fix.",
        derived.x3_bits,
        pinned.x3_bits,
    );
    assert!(
        gd <= 4,
        "the derived residual budget still trends with depth ({:?}, {gd} bits \
         over {L} layers) — extrapolated, it reaches the {}-bit budget at depth \
         ~{}. Wall #4 is not closed.",
        derived.x3_bits,
        crate::scale::MANTISSA_BITS,
        (crate::scale::MANTISSA_BITS as i64 - derived.x3_bits[0] as i64) * L as i64
            / gd.max(1),
    );
}

/// REGRESSION GATE for `M0_GPU.md` §5: the sound whole-model inference proof
/// runs, and VERIFIES, on realistic (fine-grid) weights.
///
/// At HEAD this panicked — `cast_resident: declared frac 4 does not decode
/// this buffer` — at every configuration including the tiny defaults, because
/// the V-projection cast declared `x_frac` instead of `mul(n1_s, frac(Wv))`.
/// No lib test caught it, because every fixture used coarse `{0, 0.5, 1}`
/// weights for which the wrong declaration happens to be right.
///
/// MUTATION CHECK: revert the V-cast declaration in
/// `resident::model::faithful_inference::attn_block_forward_resident` to `x_frac` and
/// this test panics in the forward — confirmed by construction, since that
/// panic is what the gate was written from.
#[test]
fn realistic_weight_inference_proves_and_verifies() {
    let RealisticRun { pcs, out, r: _, silu, leaves, rope_cfg, x0_frac } = prove_realistic(b"dyadic-realistic-gate");
    assert!(out.verified, "the sound proof on realistic weights MUST verify");

    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let mut vt = Transcript::new(b"dyadic-realistic-gate");
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt, &out.proof,
            &specs, &leaves, &rope_cfg),
        "standalone verify accepts"
    );

    // And pin WHY it used to fail: the exponents this fixture drives really
    // are the fine ones, so the gate is not accidentally coarse again.
    let cap = &out.caps[0];
    assert!(
        cap.attn_cap.v_pre_frac > cap.x_frac,
        "the V projection must land on a FINER grid than the block input \
         (v_pre {} vs x {}) — that inequality is the bug",
        cap.attn_cap.v_pre_frac,
        cap.x_frac
    );
    // The fine grid this fixture has to drive now lives at the WIDE SwiGLU
    // product, one step upstream: since the OPERAND EDGE (CODESIGN §2.1) the
    // down-GEMM multiplies `fp8(h)`, so `out` is capped at two fp8 grids by
    // construction and can no longer be the witness that the fixture is fine.
    // `h` is. (This assertion used to read `cap.out_frac >= 30`.)
    assert!(
        cap.mlp.h_frac >= 30,
        "the WIDE SwiGLU product must exceed the DELETED split budget's \
         FINEST_FRAC_MAX=30 (got {}) — otherwise this fixture would have passed under \
         the old code too",
        cap.mlp.h_frac
    );
    assert!(
        cap.mlp.h_frac > cap.out_frac,
        "…and the operand edge must be a real drop (h {} -> out {}), or the fixture is \
         not exercising it",
        cap.mlp.h_frac,
        cap.out_frac
    );
    // And the §2.2 ESCAPE HATCH, asserted as an inequality rather than a
    // sentence: the residual's exponent is RESET by the `bf16(out)` cast, so
    // `x3` sits on the format grid however fine `out` got. The operand edge
    // does NOT retire this — it caps `out` at `SPREAD + 2·fp8_max`, which on
    // this one-block fixture is 18 and inside the bf16 grid, so the hatch is
    // not load-bearing HERE; but the spread is data-dependent (see
    // `assert_operand_edge_out_frac`), and `out`'s MAGNITUDE (not its grid) is
    // what the residual add has to carry and that still grows with width.
    assert!(
        cap.x3_frac <= crate::scale::format_max::<Bf16>().get(),
        "the escape hatch must reset the residual exponent to the bf16 grid \
         (x3 {} vs out {})",
        cap.x3_frac,
        cap.out_frac
    );
}

/// **`mlp.out`'s EXPONENT, POST-WALL-#6** — the shipped equality and the true
/// bound, recomputed off the proof's own reveal exactly as `validate_exponents`
/// does.
///
/// # What this replaces, and why it was passing
///
/// `real_row_scale_inference_proves_and_verifies` asserted
///
/// ```text
///     out_frac == quantized_frac(cap.mlp.h_q) + frac(Wdown)
///     out_frac <= 2 · format_max::<Fp8>()          // = 18
/// ```
///
/// Both are PRE-#6 statements and both are false at real dims. Wall #6 made the
/// down-GEMM's left operand the BLOCK-DESCALED re-embedding, so its frac is
/// [`crate::cast::blocked_operand_frac`] — the targets' alphabet PLUS the
/// per-block residuals — not the flat format read `quantized_frac` gives. The
/// shipped chain moved with it (`revealed_blocked_operand_frac`, the `mlp.h_op_s`
/// row); this gate did not.
///
/// It kept passing on a technicality: `realistic_dims` has `s·d_ff = 4·16 = 64`
/// and [`crate::scale::operand_block`] clamps the block to the buffer, so the
/// fixture ran wall #6 in its ONE-BLOCK degeneracy, where `block_frac[0] ==
/// tensor_frac`, every residual is 0 and the two formulas coincide. At four
/// blocks the stale one reads 3 where the shipped `h_s` is 35 (RT6-P2).
///
/// # The true bound
///
/// `h_s = max_i (d_b(i) − k_i)` over the reveal, with `d_b = tensor_frac −
/// block_frac[b]` and `k_i` the target's own dyadic exponent, so
///
/// ```text
///     h_s      <= SPREAD + format_max::<Fp8>()
///     out_frac  = h_s + frac(Wdown)  <=  SPREAD + 2 · format_max::<Fp8>()
/// ```
///
/// with `SPREAD = tensor_frac − min_b block_frac[b]`. The `18` was the `SPREAD
/// = 0` case. **The spread is a pure function of the data** — nothing in wall #6
/// bounds it (RT6-P1: a loud block at `2^40` gives spread 32, `h_s` 35,
/// `out_frac` 44, and an implied `mlp.out` accumulation of 66 bits against a
/// 62-bit budget) — which is why it is REPORTED here and guarded at the prover
/// (`resident::mlp::sound::cast_h_operand`), not silently bounded.
fn assert_operand_edge_out_frac(
    out: &ModelSoundOutcome,
    leaves: &[LayerLeafFracs],
    l: usize,
) {
    let cap = &out.caps[l];
    let lp = &out.proof.layers[out.proof.layers.len() - 1 - l]; // reduction order
    let fp8_max = crate::scale::format_max::<Fp8>().get();

    // THE SHIPPED FORMULA, off the reveal — the same call `validate_exponents`
    // makes for its `mlp.h_op_s` row, not a re-statement of it.
    let h_s = revealed_blocked_operand_frac(
        &lp.mlp.mlp.h_cast,
        lp.mlp.mlp.h_op_block,
        lp.mlp.mlp.h_op_frac,
    )
    .get();
    assert_eq!(
        cap.out_frac,
        h_s + leaves[l].down,
        "layer {l}: mlp.out's exponent must be EXACTLY \
         mul(blocked_operand_frac(h reveal), frac(Wdown)) — the post-#6 equality \
         `validate_exponents` checks"
    );

    let mags: Vec<u64> = lp.mlp.mlp.h_cast.cast.revealed.iter().map(|(_, m, _)| *m).collect();
    let fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, lp.mlp.mlp.h_op_block);
    let lo = fracs.iter().copied().min().unwrap_or(0);
    let hi = fracs.iter().copied().max().unwrap_or(0);
    let spread = lp.mlp.mlp.h_op_frac.saturating_sub(lo);
    eprintln!(
        "[OPERAND-EDGE gate] layer {l}: blocks {} x{} frac {lo}..{hi} tensor {} \
         spread {spread} | h_s {h_s} + down {} = out_frac {} (bound {})",
        lp.mlp.mlp.h_op_block,
        fracs.len(),
        lp.mlp.mlp.h_op_frac,
        leaves[l].down,
        cap.out_frac,
        spread + 2 * fp8_max,
    );
    assert!(
        h_s <= spread + fp8_max,
        "layer {l}: the descaled operand's frac is the target alphabet plus the widest \
         block residual — h_s {h_s} > spread {spread} + fp8 {fp8_max}"
    );
    assert!(
        cap.out_frac <= spread + 2 * fp8_max,
        "layer {l}: two fp8 operands plus the BLOCK SPREAD is the post-#6 bound on \
         mlp.out's grid — got {}, bound {} (spread {spread})",
        cap.out_frac,
        spread + 2 * fp8_max
    );
}

/// GATE: the sound whole-model inference proof runs, and VERIFIES, with a
/// **REAL NORMALIZER** — a fractional RMSNorm row scale and a bf16-grid
/// embedding — which is the configuration the real Llama-3.2-1B checkpoint
/// puts the forward in and which NO previous fixture exercised.
///
/// # What this gate is for
///
/// Every prior measurement of this path, including the one
/// `DYADIC_REWORK.md` §2.2 used to justify NOT building the escape hatch, ran
/// with `r = 1` — RMSNorm as the identity — and `x0_frac = 4`. Under those
/// two the MLP output's mantissa is ~38 bits and there really are ~24 bits of
/// margin. Turn on a real row scale and the mantissa grows about one bit per
/// frac of `r`, because `n1 = x·r` multiplies the magnitude by `r`'s own
/// integer mantissa on top of shifting the exponent. A real rsqrt certificate
/// picks `r_frac` in the 20s (`resident::model::train_sound::rms_site`); this
/// gate runs the smallest value that certificate is allowed to pick,
/// `TARGET_SCALE_BITS = 6`, together with the real bf16 embedding grid
/// (`x0_frac = 21`) and a real 256-entry bf16 SiLU table.
///
/// It is the CI-cheap standing gate for the box run's configuration: it
/// exercises the same exponent chain at small dims, in ~20 ms, on every
/// `cargo test`. What it cannot see is the `log2(d_ff)` bits of accumulation
/// width that real dims add — that is what the real-checkpoint bench run is
/// for (`examples/resident_sound_inference_bench` with `ZKML_LLAMA_ZKLL`).
///
/// MUTATION CHECK: remove the §2.2 escape hatch (make `run_forward_layers`
/// add `out` rather than `out_c` into the residual, and drop the matching
/// `cast_reduce` in `resident::layer_sound`) and the `x3_frac <= 21` assertion
/// fails — `x3` goes back to the MLP output's ~57.
#[test]
fn real_row_scale_inference_proves_and_verifies() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let RealisticRun { pcs, out, r, silu, leaves, rope_cfg, .. } =
        prove_realistic_cfg(b"dyadic-real-normalizer", 1, cfg);
    assert!(out.verified, "a REAL row scale + a bf16-grid embedding MUST verify");

    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let mut vt = Transcript::new(b"dyadic-real-normalizer");
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, cfg.x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt,
            &out.proof, &specs, &leaves, &rope_cfg),
        "standalone verify accepts the real-normalizer proof — including net (2)'s \
         `validate_exponents`, which RECOMPUTES `n1 = rowscale(x_frac, leaf_frac(r))` from \
         the row scale itself. With `r = 1` that derivation is trivially satisfied by any \
         `x_frac`; this is the first gate where it has real content."
    );

    // The row scale really is fractional, and the forward really carries it.
    let cap = &out.caps[0];
    assert_eq!(
        crate::scale::leaf_frac(&r).map(|f| f.get()),
        Some(cfg.r_frac),
        "the fixture's row scale must have the declared leaf exponent, or the gate is \
         quietly running r = 1 again"
    );
    assert_eq!(
        cap.attn_cap.n1_frac,
        cfg.x0_frac + cfg.r_frac,
        "n1 = x·r must be declared at rowscale(x0_frac, r_frac)"
    );

    // THE BUDGET, which is the whole point. `out` carries the fine exponent
    // and is now the binding constraint; `x3` is reset by the escape hatch.
    let need = |v: &[B], f: u32| crate::scale::required_mantissa_bits(v, crate::scale::Frac(f));
    let out_bits = need(cap.mlp.out.host_view(), cap.out_frac);
    let x3_bits = need(cap.x3_wide.host_view(), cap.x3_frac);
    let h_bits = need(cap.mlp.h.host_view(), cap.mlp.h_frac);
    eprintln!(
        "[REAL-NORM] x0 {} r {} n1 {} | mlp.h frac {} mant {h_bits} -> fp8 -> \
         mlp.out frac {} mant {out_bits} -> bf16 -> x3 frac {} mant {x3_bits} | margin {}",
        cfg.x0_frac,
        cfg.r_frac,
        cap.attn_cap.n1_frac,
        cap.mlp.h_frac,
        cap.out_frac,
        cap.x3_frac,
        crate::scale::MANTISSA_BITS as i64 - out_bits.max(x3_bits).max(h_bits) as i64,
    );
    assert!(
        cap.x3_frac <= crate::scale::format_max::<Bf16>().get(),
        "the escape hatch must reset the residual to the bf16 grid (got {})",
        cap.x3_frac
    );
    // THE OPERAND EDGE (CODESIGN §2.1), which is what this fixture now pins.
    //
    // The assertion this replaces was `out_frac > 40` — "the MLP output must
    // still be on a genuinely fine grid, or the fixture is not exercising the
    // chain the real checkpoint drives". That premise MOVED, it did not go
    // away: the fine five-stage exponent is now carried by the WIDE `h`, and
    // the down-GEMM's output deliberately does NOT inherit it, because both
    // its operands are fp8. So the fixture asserts BOTH halves of the edge:
    // the chain upstream is still fine-grained (else the gate is vacuous),
    // and `out` is capped at two fp8 grids (which is what clears Table 3).
    // …AND THE PREMISE MOVED A SECOND TIME, at wall #5b, in the same direction
    // and for the same reason. This used to be `h_frac > 40`: the wide SwiGLU
    // product carried the five-stage exponent `xc → normed → up → h`, and a
    // fixture where it did not was not exercising the real chain. With the
    // INPUT operand edge the `up` GEMM's left factor is an fp8 tensor, so
    //
    //     h_frac = gather(frac(silu)) ⊙ mul(frac(normed_op), frac(Wup))
    //
    // is bounded by THREE fp8 grids whatever the activation does — measured
    // 19 here, and that CAP is the fix, not a weakening of the fixture. So the
    // gate asserts the two halves the edge actually claims:
    //   (a) the chain UPSTREAM of the edge is still fine-grained — `normed`'s
    //       own exponent is where the five stages went;
    //   (b) `h` is format-capped downstream of it.
    let ne = cap.mlp.normed_edge.as_ref().expect("the inference path runs the input edge");
    let fp8_max = crate::scale::format_max::<Fp8>().get();
    assert!(
        ne.frac > 2 * fp8_max,
        "the WIDE `normed` must be FINER than any fp8 product ({} fracs) — got {}, \
         which would mean the edge is casting a buffer that was already on the grid \
         and this fixture is not exercising the chain the real checkpoint drives",
        2 * fp8_max,
        ne.frac
    );
    assert!(
        cap.mlp.h_frac <= 3 * fp8_max,
        "since the INPUT operand edge, `mlp.h`'s exponent is capped by THREE fp8 \
         grids (silu ⊙ normed_op·Wup) = {} — got {}, which means something upstream \
         is not on the grid it claims",
        3 * fp8_max,
        cap.mlp.h_frac
    );
    assert_operand_edge_out_frac(&out, &leaves, 0);
    assert!(
        out_bits <= crate::scale::MANTISSA_BITS && x3_bits <= crate::scale::MANTISSA_BITS,
        "both buffers must fit the 62-bit budget (out {out_bits}, x3 {x3_bits})"
    );
}

/// GATE — **the same real-normalizer statement PAST THE ONE-BLOCK
/// DEGENERACY**, which is the only place the whole-model validator's wall-#6
/// rows have content.
///
/// `realistic_dims` is `s·d_ff = 64` against an `OPERAND_BLOCK` of 128, so
/// every realistic gate above runs the operand edge with exactly one block:
/// `block_frac[0] == tensor_frac`, spread 0, every residual `2^-d` the
/// identity, and `blocked_operand_frac` numerically equal to the pre-#6
/// `quantized_frac`. That is how `real_row_scale_inference_proves_and_verifies`
/// went on asserting a stale formula for a whole wall (RT6-P2), and it is why
/// [`assert_operand_edge_out_frac`]'s repointing is not enough on its own —
/// a correct formula evaluated in a degenerate fixture is still untested.
///
/// Here the fixture is [`blocked_realistic_dims`] (2 blocks) with a real row
/// scale and a bf16-grid embedding, and the gate asserts the whole chain still
/// proves and VERIFIES — `validate_exponents`' `mlp.h_op_s` and `mlp.out` rows
/// included, which is the pair that has to survive a nonzero spread.
#[test]
fn real_row_scale_inference_across_operand_blocks() {
    let dims = blocked_realistic_dims();
    assert_eq!(
        (dims.s() * dims.df()) / crate::scale::operand_block(dims.s() * dims.df()),
        2,
        "the point of this gate is that the operand edge is multi-block"
    );
    let cfg = RealisticCfg {
        r_frac: 6,
        x0_frac: 21,
        real_silu: true,
        // …and a real SPREAD: a multi-block fixture whose blocks all carry the
        // same scale is still the per-tensor formula, just spelled twice.
        loud_tail: 8,
        ..RealisticCfg::default()
    };
    let RealisticRun { pcs, out, r: _, silu, leaves, rope_cfg, .. } =
        prove_realistic_dims(b"dyadic-real-normalizer-blocked", dims, cfg);
    assert!(out.verified, "the multi-block operand edge MUST verify");

    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let mut vt = Transcript::new(b"dyadic-real-normalizer-blocked");
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, cfg.x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt,
            &out.proof, &specs, &leaves, &rope_cfg),
        "standalone verify must accept the multi-block operand edge — this is the run \
         where `validate_exponents`' mlp.h_op_s row is not the per-tensor number"
    );

    // The edge really is multi-block IN THE PROOF, not just in the dims.
    let lp = &out.proof.layers[0];
    assert_eq!(
        lp.mlp.mlp.h_op_block,
        crate::scale::OPERAND_BLOCK,
        "the proof must declare the real block size"
    );
    let mags: Vec<u64> = lp.mlp.mlp.h_cast.cast.revealed.iter().map(|(_, m, _)| *m).collect();
    assert_eq!(mags.len() / lp.mlp.mlp.h_op_block, 2, "two blocks in the reveal");

    // THE SPREAD IS REAL — the whole reason this gate exists. If a future
    // fixture edit flattens it, the run silently returns to the per-tensor
    // formula and this gate stops testing wall #6.
    let fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, lp.mlp.mlp.h_op_block);
    let spread = lp.mlp.mlp.h_op_frac - fracs.iter().copied().min().unwrap();
    assert!(
        spread > 0,
        "the blocks must carry DIFFERENT scales, or `blocked_operand_frac` is just \
         `quantized_frac` spelled twice (block fracs {fracs:?})"
    );

    // The shipped equality and the true bound, at a shape where they are not
    // the per-tensor ones by accident.
    assert_operand_edge_out_frac(&out, &leaves, 0);
    let cap = &out.caps[0];

    // …AND THE RETIRED BOUND WOULD HAVE FAILED HERE. `real_row_scale_inference_
    // proves_and_verifies` asserted `out_frac <= 2·fp8_max = 18` for a whole
    // wall; measured on this fixture `out_frac` is 31 against a true bound of
    // `spread + 18 = 34`. This is the executable form of RT6-P2's finding — not
    // "the old assertion looks stale" but "the old assertion is FALSE on a
    // fixture the shipped verifier accepts".
    assert!(
        cap.out_frac > 2 * crate::scale::format_max::<Fp8>().get(),
        "the pre-#6 bound must be VIOLATED here (out_frac {} vs the retired {}), or this \
         gate is not past the degeneracy after all",
        cap.out_frac,
        2 * crate::scale::format_max::<Fp8>().get()
    );
    assert!(
        cap.out_frac <= crate::scale::MANTISSA_BITS,
        "mlp.out's grid must stay inside the 62-bit budget (got {})",
        cap.out_frac
    );
    let need = |v: &[B], f: u32| crate::scale::required_mantissa_bits(v, crate::scale::Frac(f));
    assert!(
        need(cap.mlp.out.host_view(), cap.out_frac) <= crate::scale::MANTISSA_BITS,
        "and so must its mantissa"
    );
}

// =======================================================================
// THE OPERAND EDGE (`CODESIGN_ARCHITECTURE.md` §2.1) — the gates for the
// `h -> fp8` cast that closes STATUS.md Table 3's one-bit wall.
// =======================================================================

/// GATE — **the operand edge bounds the down-GEMM output by FORMAT, not by
/// DATA**, which is the property that makes it a fix rather than a fudge.
///
/// # What Table 3 actually measured, and why this is the right gate
///
/// The real Llama-3.2-1B checkpoint needed **63 mantissa bits against 62** at
/// `mlp out (h·Wdown)`, at L=1 — the smallest realistic config — and it was
/// invariant to every scale lever: fp8 SiLU table, bf16 SiLU table, RMSNorm
/// reduced to the identity, all 63. `offgrid = 0` everywhere, so it was not a
/// wrong upstream exponent; it was intra-buffer DYNAMIC RANGE, one shared frac
/// having to cover the widest and the finest element of a wide accumulator.
///
/// A gate that just says "the small fixture verifies" would prove nothing
/// about that, because the small fixture never reached 62 in the first place.
/// What has to be shown is the STRUCTURAL claim, which is what extrapolates:
///
/// > with the wide `h` as the left operand, `bits(out)` = `bits(h at its own
/// > data-dependent frac)` + `bits(Wdown)` + `log2(d_ff)` — the first term is
/// > unbounded by anything the protocol controls;
/// > with `h_op = fp8(h)` it is `2·bits(fp8 alphabet)` + `log2(d_ff)` — every
/// > term a FORMAT or a DIMENSION, none of them the data.
///
/// So this gate measures both readings on the same buffer, asserts the edge
/// strictly shrinks it, asserts the post-edge reading obeys the format-only
/// bound, and then EXTRAPOLATES that bound to the real `d_ff` (8192, 13 vars)
/// where Table 3's failure lives. The extrapolation is honest because the only
/// width-dependent term is the explicit `log2(d_ff)`.
///
/// # MUTATION CHECK — RUN, and it lands one layer EARLIER than expected
///
/// Routing the down-GEMM at
/// `resident::model::faithful_inference::mlp_block_forward_resident` back through the
/// wide `h` (drop `cast_h_operand`, pass `&h` to `witness_gemm_scaled`, restore
/// the `guard_budget` derivation of `out_frac`) does NOT reach the
/// `post <= format_bound` assertion. All 14 `resident::model::sound` gates fail
/// first, this one on `"the operand-edge forward MUST prove"`: the reduction
/// states `out = h_op·Wdown`, so a forward that computed `out` from the wide
/// `h` is proving a false statement and the sum-check refuses it. The edge is
/// load-bearing in the ARGUMENT, not just in the numerics — which is a
/// stronger result than the mutation was looking for, and worth stating
/// because it means `post <= format_bound` cannot be the thing that catches a
/// dropped edge.
///
/// What that assertion IS for, then: a REGRESSION guard on the format. It
/// fires if the operand is ever widened (fp8 → bf16 "just here") or if the
/// cast is silently declared at a finer grid than fp8 can carry — mutations
/// that keep the argument self-consistent and would otherwise pass every
/// other gate in this file. The pre/post CONTRAST the gate reports does not
/// depend on any source mutation: it recomputes the pre-edge product itself.
/// GATE — **the per-tensor scale keeps the SwiGLU product ON the fp8 grid**
/// (`CODESIGN_ARCHITECTURE.md` §2.2), which is the FIDELITY half of the
/// operand edge. The gate below shows the edge caps the BUDGET; this one
/// shows it does not do so by throwing the tensor away.
///
/// # What the review measured, and why a pre/post CONTRAST is the gate
///
/// Before the scale the cast quantized `h` onto fp8's ABSOLUTE grid: at real
/// width (2048/8192) `h` topped out at `2^1.7` against fp8's `2^8.9`, so
/// **13.09 % of the nonzero elements flushed to ZERO** and 0 % saturated. A
/// flushed operand is not an approximation of the forward — it is a different
/// forward, proven correctly, which is exactly the failure a sound prover
/// cannot detect for you.
///
/// So the assertion is not "the flush rate is low" (a fixture could satisfy
/// that by accident) but "the SAME buffer, quantized the old way, flushes
/// materially more" — recomputed here from the shipped capture, so the
/// contrast depends on no source mutation.
///
/// **MEASURED at this fixture** (`RealisticCfg { r_frac: 6, x0_frac: 21,
/// real_silu: true }`, `h_frac 44 → h_op_frac 34`, scale `2^10`):
///
/// ```text
///   PRE  (absolute grid): flushed 16/64 = 25.00%  codes 32/256  span 2^-9..2^-2
///   POST (per-tensor)   : flushed  0/64 =  0.00%  codes 54/256  span 2^-5..2^8
/// ```
///
/// # MUTATION CHECK — RUN, three ways
///
/// * `operand_frac` returning `f + 10` (which for this fixture IS the absolute
///   grid): fails the `h_op_frac < h_frac` precondition — the gate refuses to
///   measure a scale that is not a scale.
/// * `operand_frac` returning `f + 8` (a PARTIAL under-scale, still
///   self-consistent so the proof verifies): `POST flushed 8/64 = 12.50%` and
///   the `< 1 %` assertion fires. This is the case the gate exists for — a
///   wrong scale that no soundness net can see.
/// * `operand_frac` returning `f − 2` (over-scale): `saturated 9/64 = 14.06%`
///   and the saturation assertion fires.
///
/// Note the first mutation attempted — `h_op_frac := h_frac` at the CALL SITE,
/// leaving `operand_frac` alone — never reaches this gate's measurements: the
/// verifier RECOMPUTES `operand_frac` and refuses the proof outright
/// (`the scaled operand-edge forward MUST prove` fires first). That is net (2)
/// working, and it is why the mutation had to move into `operand_frac` itself
/// to produce a self-consistent wrong scale at all.
#[test]
fn operand_edge_scale_keeps_the_swiglu_product_on_the_fp8_grid() {
    use crate::resident::mlp::sound::operand_edge_stats;
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let run = prove_realistic_cfg(b"operand-edge-scale", 1, cfg);
    assert!(run.out.verified, "the scaled operand-edge forward MUST prove");

    let cap = &run.out.caps[0];
    let h_host = cap.mlp.h.host_view().to_vec();
    let (h_frac, h_op_frac) = (cap.mlp.h_frac, cap.mlp.h_op_frac);
    assert!(
        h_op_frac < h_frac,
        "the fixture must exercise the SCALE-UP direction (h_frac {h_frac}, \
         h_op_frac {h_op_frac}) — otherwise this gate is measuring nothing"
    );

    // POST: the shipped cast, as the proof reveals it.
    let post = operand_edge_stats(&h_host, h_frac, h_op_frac, &cap.mlp.h_q);
    // PRE: the SAME buffer on fp8's ABSOLUTE grid — the pre-scale cast,
    // recomputed here rather than reached by mutating the source.
    let pre_q = crate::cast::cast_values_scaled_checked::<B, Fp8>(&h_host, h_frac, h_frac)
        .expect("the wide `h` decodes at its own frac");
    let pre = operand_edge_stats(&h_host, h_frac, h_frac, &pre_q);

    eprintln!(
        "[OPERAND-EDGE-SCALE] h_frac {h_frac} -> h_op_frac {h_op_frac} (scale 2^{})\n  \
         PRE  (absolute grid): {pre}\n  POST (per-tensor scale): {post}",
        h_frac as i64 - h_op_frac as i64,
    );

    assert!(pre.nonzero > 0, "the fixture's SwiGLU product must not be all zeros");
    // (1) THE FIX. The absolute grid flushes; the scaled grid must flush
    //     strictly less, and in absolute terms very little.
    //
    //     WALL #5b MOVED THE FIXTURE UNDER THIS ASSERTION, and the honest
    //     reading is stated rather than asserted away. With the INPUT operand
    //     edge, `h` no longer inherits the activation's absolute magnitude:
    //     it is a product of three fp8-grid tensors, so at THIS fixture even
    //     the ABSOLUTE-grid cast flushes nothing (pre span 2^-9..2^-4). A
    //     strict `<` would then be measuring the fixture, not the rule. The
    //     rule is CENTERING, of which "flushes less" is the consequence when
    //     there is anything to flush — so: never MORE, strictly fewer when the
    //     absolute grid actually loses elements, and in every case the buffer
    //     must have MOVED UP into the format's top binades (checked at (4)).
    assert!(
        post.flushed <= pre.flushed,
        "the per-tensor scale must never INCREASE flush-to-zero \
         (pre {} / {}, post {} / {})",
        pre.flushed, pre.nonzero, post.flushed, post.nonzero
    );
    assert!(
        pre.flushed == 0 || post.flushed < pre.flushed,
        "when the absolute grid DOES flush, the per-tensor scale must strictly \
         reduce it (pre {} / {}, post {} / {})",
        pre.flushed, pre.nonzero, post.flushed, post.nonzero
    );
    assert!(
        post.flush_rate() < 0.01,
        "post-scale flush rate must be under 1% (got {:.2}%, pre {:.2}%) — the scale \
         centers the buffer on the format, so only elements more than ~17 binades \
         below the buffer max can underflow",
        100.0 * post.flush_rate(),
        100.0 * pre.flush_rate(),
    );
    // (2) …and it must not buy that by saturating the other end.
    //     `operand_frac` is maximal SUBJECT TO `max_mag·2^-f_op <= max(fp8)`,
    //     so this is structural: zero, not "few".
    assert_eq!(
        post.saturated, 0,
        "`scale::operand_frac` is saturation-free by construction; a nonzero count \
         means the rule and the quantizer disagree about fp8's top"
    );
    // (3) OCCUPANCY: the scaled cast must actually USE the alphabet. The
    //     pre-scale cast is squeezed into the bottom binades, so it reaches
    //     strictly fewer codes.
    assert!(
        post.codes >= pre.codes,
        "the scaled cast must occupy at least as much of the fp8 alphabet \
         (pre {}/256, post {}/256)",
        pre.codes, post.codes
    );
    assert!(
        post.top_exp2 >= 6,
        "after centering, the buffer's top must sit in fp8's UPPER binades \
         (got 2^{}, format top 2^8) — otherwise the scale did not center it",
        post.top_exp2
    );
    // (4) THE CENTERING ITSELF, which is the rule "flushes less" is a
    //     consequence of, and the assertion that stays sharp when the fixture
    //     has nothing to flush: the scaled cast's top binade is strictly above
    //     the absolute cast's.
    assert!(
        post.top_exp2 > pre.top_exp2,
        "the per-tensor scale must MOVE the buffer up the format (pre top 2^{}, \
         post top 2^{}) — that is what it is for",
        pre.top_exp2, post.top_exp2
    );
}

#[test]
fn operand_edge_bounds_the_down_gemm_output_by_format_not_by_data() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let run = prove_realistic_cfg(b"operand-edge-format-bound", 1, cfg);
    assert!(run.out.verified, "the operand-edge forward MUST prove");

    let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, run.out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let mut vt = Transcript::new(b"operand-edge-format-bound");
    assert!(
        verify_model_sound(
            &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
            &run.out.committed, &run.out.caps,
            run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value, &mut vt,
            &run.out.proof, &specs, &run.leaves, &run.rope_cfg),
        "…and it MUST verify standalone, including net (2)'s new `mlp.h` row and \
         `mlp.out`'s new equality"
    );

    let dims = InferenceDims { n_layers: 1, ..realistic_dims() };
    let (s, dm, dff) = (dims.s(), dims.dm(), dims.df());
    let fx = realistic_fixture_cfg(dims, 0, cfg);
    let wdown_f = fp8_field(&fx.wdown);
    let cap = &run.out.caps[0];
    let bits =
        |v: &[B], f: u32| crate::scale::required_mantissa_bits(v, crate::scale::Frac(f));

    // POST-EDGE: what the shipped proof declares and reveals.
    let post = bits(cap.mlp.out.host_view(), cap.out_frac);

    // PRE-EDGE COUNTERFACTUAL: the same forward with the WIDE `h` multiplied
    // in. `tighten` lands on the same minimum from any valid starting frac, so
    // `h_frac + frac(Wdown)` reproduces exactly what the old `guard_budget`
    // call declared.
    let h_host = cap.mlp.h.host_view().to_vec();
    let mut out_wide = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for j in 0..dm {
            let mut acc = B::from(0u64);
            for k in 0..dff {
                acc += h_host[i * dff + k] * wdown_f[k * dm + j];
            }
            out_wide[i * dm + j] = acc;
        }
    }
    // GRACEFUL, not `.expect(...)`. `tighten` is FAIL-CLOSED: it returns `None`
    // whenever some element does not decode at the analytic frac, which for
    // THIS buffer (a counterfactual the shipped forward never computes) is a
    // property of the fixture's weights, not a defect the gate is about. A
    // bare `.expect` here turns "the counterfactual happens to be over budget
    // at this fixture" into a red suite — the same blind-assert failure mode
    // `resident::model::faithful_inference::dyadic_ints` was given a diagnosis for.
    // The pre/post CONTRAST is a diagnostic; parts (2) and (3), which are the
    // structural claim, do not need it and still run.
    let pre_frac =
        crate::scale::tighten(&out_wide, crate::scale::Frac(cap.mlp.h_frac + run.leaves[0].down));
    let pre = pre_frac.map(|f| bits(&out_wide, f.get()));
    match (pre_frac, pre) {
        (Some(f), Some(pre)) => {
            // (1) the edge strictly shrinks the declaration.
            assert!(
                pre > post,
                "the operand edge must SHRINK the down-GEMM output's mantissa \
                 (pre {pre} bits at frac {}, post {post} bits at frac {})",
                f.get(),
                cap.out_frac
            );
        }
        _ => eprintln!(
            "[OPERAND-EDGE] SKIPPING the pre/post contrast: the PRE-EDGE counterfactual \
             (wide `h` · Wdown) does not decode at its analytic frac {} — `tighten` is \
             fail-closed and this buffer is one the shipped forward never computes. The \
             structural claim (2) and its extrapolation (3) below are unaffected.",
            cap.mlp.h_frac + run.leaves[0].down
        ),
    }

    // (2) THE STRUCTURAL CLAIM: the post-edge reading obeys a bound built only
    //     from the fp8 ALPHABET and `log2(d_ff)`. Nothing about the data.
    let fp8_alphabet: Vec<B> = (0..256u32)
        .map(|b| <Fp8 as crate::dyadic::Dyadic>::from_bits(b).to_field::<B>())
        .collect();
    let fp8_span = bits(&fp8_alphabet, crate::scale::format_max::<Fp8>().get());
    let format_bound = 2 * fp8_span + dims.n_ff_vars as u32;
    assert!(
        post <= format_bound,
        "post-edge `out` must fit the FORMAT-only bound 2·{fp8_span} + {} = {format_bound} \
         (got {post}) — if this fails the down-GEMM is not taking the fp8 operand",
        dims.n_ff_vars
    );

    // (3) EXTRAPOLATION to the width Table 3 failed at. The only
    //     width-dependent term is the explicit `log2(d_ff)`, so both readings
    //     move by the same amount and the comparison is honest.
    const REAL_FF_VARS: u32 = 13; // Llama-3.2-1B d_ff = 8192
    let widen = REAL_FF_VARS - dims.n_ff_vars as u32;
    let post_real = format_bound + widen;
    let margin = crate::scale::MANTISSA_BITS as i64 - post_real as i64;

    // (4) **`mlp.h`'s OWN margin, ASSERTED — because since the operand edge it
    //     is the BINDING column** (the pre-flight's banner says so, the bench's
    //     `[EXPONENT]` line prints it, and this gate used to only print it).
    //
    //     `h = silu ⊙ up` and `up = normed·Wup`, so the only width-dependent
    //     term is the `d_model` accumulation inside `up`: at most
    //     `log2(d_model)` extra MAGNITUDE bits, with the frac unchanged. So
    //     `bits(h)_real <= bits(h)_fixture + (11 − n_model_vars)` — an UPPER
    //     bound on the bits, i.e. a LOWER bound on the margin, which is the
    //     honest direction for a budget claim.
    //
    //     THE PER-TENSOR SCALE DOES NOT MOVE THIS NUMBER, and that is
    //     structural rather than a disappointment: the scale is a TARGET-side
    //     reparametrisation (it changes which fp8 code each element rounds to),
    //     while `h_frac` and the wide buffer are dataflow facts the cast reads.
    //     Only a ROUNDING of `h` itself could shrink them — which is exactly
    //     what the operand edge does for `out`, and `h` is by construction the
    //     last un-rounded buffer in the half. Recorded because the review
    //     predicted an improvement here and there is none to report.
    const REAL_MODEL_VARS: u32 = 11; // Llama-3.2-1B d_model = 2048
    let h_bits = bits(&h_host, cap.mlp.h_frac);
    let h_widen = REAL_MODEL_VARS - dims.n_model_vars as u32;
    let h_real = h_bits + h_widen;
    let h_margin = crate::scale::MANTISSA_BITS as i64 - h_real as i64;

    eprintln!(
        "[OPERAND-EDGE] h frac {} mant {h_bits} (scale 2^{}) | pre-edge out frac {} \
         mant {} -> post-edge out frac {} mant {post} (format bound {format_bound}) \
         | extrapolated: out to d_ff=8192 <= {post_real}, margin {margin}; \
         h to d_model=2048 <= {h_real}, margin {h_margin}  <-- BINDING",
        cap.mlp.h_frac,
        cap.mlp.h_frac as i64 - cap.mlp.h_op_frac as i64,
        pre_frac.map(|f| f.get() as i64).unwrap_or(-1),
        pre.map(|p| p.to_string()).unwrap_or_else(|| "??".into()),
        cap.out_frac,
    );
    assert!(
        margin >= 10,
        "the whole point of the edge is a DOUBLE-DIGIT margin at real width against \
         Table 3's 1-bit deficit (got {margin})"
    );
    assert!(
        h_margin >= 8,
        "`mlp.h` is the BINDING budget column since the operand edge, and its \
         extrapolated real-width margin has collapsed to {h_margin} bits \
         ({h_bits} at this fixture + {h_widen} for d_model=2048, against \
         {}). The scale cannot help here — it is target-side; the lever is \
         DYADIC_REWORK.md §2.2 applied to `h`'s own producers (a coarser SiLU \
         table, or an operand-edge cast on `up`).",
        crate::scale::MANTISSA_BITS
    );
}

/// GATE — the operand-edge cast is BOUND: neither its declared frac nor its
/// revealed values are free parameters.
///
/// Three mutations, each the shape of a real attack on a new reveal:
///
///  * the declared `h_frac` moves — net (2) refuses it against the `mlp.h`
///    analytic bound / the capture-proof agreement, and the transcript
///    (`CAST_FRAC_TAG`) refuses it independently;
///  * a revealed fp8 TARGET moves — the operand-edge tie no longer says
///    `h_op = fp8(h)`, and the cast reveal check refuses it;
///  * a revealed WIDE magnitude moves — same tie, other side.
///
/// Asserted end to end through `verify_model_sound`, not just through
/// `validate_exponents`: a reveal that only the exponent validator caught
/// would still be an unbound value for any caller that skipped it.
#[test]
fn a_tampered_operand_edge_cast_rejects() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let verifies = |run: &RealisticRun, label: &'static [u8]| -> bool {
        let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, run.out.caps[0].mlp.silu_index_spec());
        let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
        let mut vt = Transcript::new(label);
        verify_model_sound(
            &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
            &run.out.committed, &run.out.caps,
            run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value, &mut vt,
            &run.out.proof, &specs, &run.leaves, &run.rope_cfg)
    };

    // Control: untampered, this exact call accepts.
    let control = prove_realistic_cfg(b"operand-edge-tamper", 1, cfg);
    assert!(verifies(&control, b"operand-edge-tamper"), "control: the honest proof verifies");

    // (i) the DECLARED frac.
    for delta in [-1i64, 1] {
        let mut run = prove_realistic_cfg(b"operand-edge-tamper", 1, cfg);
        let f = &mut run.out.proof.layers[0].mlp.mlp.h_frac;
        *f = (*f as i64 + delta).max(0) as u32;
        assert!(
            !verifies(&run, b"operand-edge-tamper"),
            "an operand-edge cast at a frac other than the declared one ({delta:+}) \
             must be refused"
        );
    }

    // (i-b) THE PER-TENSOR SCALE (`h_op_frac`, `CODESIGN_ARCHITECTURE.md`
    // §2.2). A NEW public parameter is a new place to be UNBOUND — the exact
    // defect class `scale::ExponentLedger`'s doc names — so each of the three
    // nets is exercised, and the FAULT SITE is asserted for the one that is
    // supposed to catch it first (a rejection for the wrong reason fails).
    //
    // # MUTATION CHECK — RUN, and it maps the nets exactly
    //
    // * Disable ONLY the `mlp.h_op` EQUALITY row: the proof-side tamper is
    //   still refused, but by the capture-vs-proof row — reported with
    //   `declared`/`recomputed` SWAPPED, so this `assert_eq!` fires. Two rows,
    //   not one, and the gate can tell them apart.
    // * Disable BOTH `mlp.h_op` rows: net (2) returns `Ok(())`, and the
    //   proof-side tamper is STILL refused end to end — net (1), the
    //   `CAST_FRAC_TAG` absorb of the cast's declared frac. The CAPTURE-side
    //   tamper, however, becomes invisible: nothing else on the verify path
    //   reads `cap.mlp.h_op_frac`. That is precisely what the second loop
    //   below pins, and why the capture-vs-proof row is not redundant.
    for delta in [-1i64, 1] {
        let mut run = prove_realistic_cfg(b"operand-edge-tamper", 1, cfg);
        let before = run.out.proof.layers[0].mlp.mlp.h_op_frac;
        let bad = (before as i64 + delta).max(0) as u32;
        run.out.proof.layers[0].mlp.mlp.h_op_frac = bad;
        assert_ne!(bad, before, "the mutation must actually change the scale");
        assert_eq!(
            run_validate(&run, cfg.x0_frac, &run.out.caps),
            Err(ExponentFault::Mismatch {
                layer: 0,
                site: "mlp.h_op",
                declared: bad,
                recomputed: before,
            }),
            "net (2) must refuse a shifted operand scale ({delta:+}) AT `mlp.h_op` — \
             it is recomputable from the reveal, so this is an equality, not a bound"
        );
        assert!(
            !verifies(&run, b"operand-edge-tamper"),
            "…and the WHOLE verifier must refuse it ({delta:+}), not only net (2)"
        );
    }
    // …and the capture's copy, which is what the escape-hatch descale and the
    // `mlp.out` derivation read. Moving it while the proof's copy stays honest
    // is the "prove at one scale, verify at another" attack.
    for delta in [-1i64, 1] {
        let run = prove_realistic_cfg(b"operand-edge-tamper", 1, cfg);
        let mut caps = clone_caps(&run.out.caps);
        let honest = caps[0].mlp.h_op_frac;
        caps[0].mlp.h_op_frac = (honest as i64 + delta).max(0) as u32;
        if caps[0].mlp.h_op_frac == honest {
            continue; // saturated at 0; nothing was actually changed
        }
        assert_eq!(
            run_validate(&run, cfg.x0_frac, &caps),
            Err(ExponentFault::Mismatch {
                layer: 0,
                site: "mlp.h_op",
                declared: caps[0].mlp.h_op_frac,
                recomputed: honest,
            }),
            "a capture that disagrees with the proof about the operand scale ({delta:+}) \
             must be refused at `mlp.h_op`"
        );
    }

    // (ii) a revealed fp8 TARGET — the value that actually feeds the GEMM.
    {
        let mut run = prove_realistic_cfg(b"operand-edge-tamper", 1, cfg);
        let rev = &mut run.out.proof.layers[0].mlp.mlp.h_cast.cast.revealed;
        let i = rev.iter().position(|(_, m, _)| *m != 0).expect("a nonzero h element");
        let t = &mut rev[i].2;
        // Move it inside the alphabet, so this is a WRONG ROUNDING and not a
        // non-canonical struct the reveal loop would refuse on other grounds.
        *t = Fp8 { sign: t.sign, exp: if t.exp >= 8 { t.exp - 1 } else { t.exp + 1 }, mantissa: t.mantissa };
        assert!(
            !verifies(&run, b"operand-edge-tamper"),
            "an fp8 operand that is not the rounding of the wide `h` must be refused"
        );
    }

    // (iii) a revealed WIDE magnitude — the other side of the same tie.
    {
        let mut run = prove_realistic_cfg(b"operand-edge-tamper", 1, cfg);
        let rev = &mut run.out.proof.layers[0].mlp.mlp.h_cast.cast.revealed;
        let i = rev.iter().position(|(_, m, _)| *m != 0).expect("a nonzero h element");
        rev[i].1 = rev[i].1.wrapping_add(1);
        assert!(
            !verifies(&run, b"operand-edge-tamper"),
            "a wide `h` reveal that is not the buffer the hadamard chain reduces to \
             must be refused"
        );
    }
}

/// GATE (§6): a TAMPERED PUBLIC EXPONENT is rejected, never reinterpreted.
///
/// The exponent is public metadata, so the attack is not "forge a witness" but
/// "prove at one exponent and verify at another" — which, before the ledger,
/// was an unbound parameter the verifier simply took on faith. Every exponent
/// in the ledger is tried, one at a time, in both directions (±1), and each
/// must reject.
///
/// # MUTATION CHECK — RUN, not assumed, and it found live holes
///
/// Removing the `exponent_ledger(...).absorb(...)` call from BOTH
/// `prove_model_sound` and `verify_model_sound` (removing only one desyncs the
/// transcript and even the honest proof fails, which is itself the binding
/// working) and re-running with the assertions turned into a report gives:
///
/// ```text
///   x0            = 0 / 3 / 5 vs honest 4   ACCEPTED
///   layer.x       ±1                        ACCEPTED
///   attn.head.num ±1                        ACCEPTED
///   attn.n1, attn.v_pre, attn.rope_out, attn.attn, mlp.xc, layer.x3
///                 ±1                        rejected (an arithmetic check catches these)
/// ```
///
/// So **three of the nine exponent sites were completely unbound**, and the
/// ledger is what closes them. Two notes on provenance, because the honest
/// accounting differs per site:
///
/// * `attn.head.num` is a **pre-existing** hole, independent of this rework:
///   `pubp.num_fracs[h]` is read by the PROVER
///   (`resident/attn/sound.rs:425`) and the verifier only ever checks its
///   LENGTH (`:633`). Same family as the `WideExpConfig` FS-binding gap.
/// * `x0` was not a verifier parameter at all before this commit, and
///   `layer.x` lost its last binding use when the V and n1 casts moved to
///   their own exponents — i.e. this rework created that particular slack and
///   the ledger closes it in the same change.
#[test]
fn tampered_exponent_rejected() {
    let RealisticRun { pcs, out, r: _, silu, leaves, rope_cfg, x0_frac } = prove_realistic(b"dyadic-exp-tamper");
    assert!(out.verified, "control: the honest proof verifies");
    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];

    let honest = exponent_ledger(4, &out.caps);
    assert!(honest.len() >= 8, "the ledger must actually carry the layer's exponents");

    // 1) Tamper the EMBEDDING exponent, which the verifier is handed directly.
    for bad in [3u32, 5, 0] {
        let mut vt = Transcript::new(b"dyadic-exp-tamper");
        assert!(
            !verify_model_sound(
                &pcs, &out.x0_c, bad, &out.w_unemb_c, out.tok(), &out.committed, &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt,
                &out.proof, &specs, &leaves, &rope_cfg),
            "x0 exponent {bad} (honest 4) must reject"
        );
    }

    // 2) Tamper each PER-LAYER exponent the reduction consumes, one at a time.
    // `caps` carries the public per-layer proof parameters, so mutating a field
    // here is exactly "the verifier was told a different exponent".
    let mutate = |c: &mut crate::resident::model::faithful_inference::LayerCapture,
                  which: usize,
                  delta: i64| {
        let f = |v: &mut u32| *v = (*v as i64 + delta).max(0) as u32;
        match which {
            0 => f(&mut c.x_frac),
            1 => f(&mut c.attn_cap.n1_frac),
            2 => f(&mut c.attn_cap.v_pre_frac),
            3 => f(&mut c.attn_cap.rope_out_frac),
            4 => f(&mut c.attn_cap.attn_frac),
            5 => f(&mut c.attn_cap.heads[0].num_frac),
            6 => f(&mut c.mlp.xc_frac),
            // `mlp.h` joined the LEDGER when the per-tensor operand scale took
            // its place as the cast's declared frac — see `exponent_ledger`.
            7 => f(&mut c.mlp.h_frac),
            _ => f(&mut c.x3_frac),
        }
    };
    let names = [
        "layer.x", "attn.n1", "attn.v_pre", "attn.rope_out", "attn.attn", "attn.head.num",
        "mlp.xc", "mlp.h", "layer.x3",
    ];
    for (which, name) in names.iter().enumerate() {
        for delta in [1i64, -1] {
            let mut caps = clone_caps(&out.caps);
            let before = exponent_ledger(4, &caps);
            mutate(&mut caps[0], which, delta);
            let after = exponent_ledger(4, &caps);
            if before == after {
                continue; // frac 0 saturated at -1; nothing was actually changed
            }
            let mut vt = Transcript::new(b"dyadic-exp-tamper");
            assert!(
                !verify_model_sound(
                    &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt,
                    &out.proof, &specs, &leaves, &rope_cfg),
                "exponent {name} shifted by {delta} must REJECT, not be reinterpreted"
            );
        }
    }
}

/// GATE (§6): a TAMPERED MANTISSA in a cast reveal is rejected.
///
/// The other half of the representation: the exponent is public, the mantissa
/// is the witness. Flipping one revealed mantissa in the layer-output cast
/// (`x3 = bf16(x2 + M)`) must break the reduction — the reveal is what ties
/// the wide buffer's claim to the quantized output.
///
/// MUTATION CHECK: replace the mutated mantissa with the ORIGINAL value and
/// the assertion flips to accept (that is literally the control assertion
/// above it), so the gate is measuring the mutation and not the harness.
#[test]
fn tampered_mantissa_rejected() {
    let RealisticRun { pcs, mut out, r: _, silu, leaves, rope_cfg, x0_frac } = prove_realistic(b"dyadic-mant-tamper");
    assert!(out.verified, "control: the honest proof verifies");
    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];

    let mut ct = Transcript::new(b"dyadic-mant-tamper");
    assert!(
        verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut ct, &out.proof,
            &specs, &leaves, &rope_cfg),
        "control: standalone verify accepts the untampered proof"
    );

    // Flip one revealed mantissa of the layer-output cast.
    let rev = &mut out.proof.layers[0].mlp.x3_cast.cast.revealed;
    assert!(!rev.is_empty(), "the cast reveal must be non-empty");
    let idx = rev.iter().position(|(_, m, _)| *m != 0).unwrap_or(0);
    let (_, before, _) = rev[idx];
    rev[idx].1 = before.wrapping_add(1 << 4);
    assert_ne!(rev[idx].1, before, "the mutation must actually change the mantissa");

    let mut vt = Transcript::new(b"dyadic-mant-tamper");
    assert!(
        !verify_model_sound(
            &pcs, &out.x0_c, x0_frac, &out.w_unemb_c, out.tok(), &out.committed, &out.caps, out.adims, out.ldims, out.hdims, out.logits_value, &mut vt, &out.proof,
            &specs, &leaves, &rope_cfg),
        "a tampered cast mantissa must reject"
    );
}

/// Clone of the public per-layer parameters a verifier reads, so a gate can
/// mutate ONE exponent without disturbing the proof the prover already made.
fn clone_caps(
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
) -> Vec<crate::resident::model::faithful_inference::LayerCapture> {
    caps.iter()
        .map(|c| crate::resident::model::faithful_inference::LayerCapture {
            x: c.x.clone(),
            x_frac: c.x_frac,
            attn_cap: c.attn_cap.clone(),
            mlp: c.mlp.clone(),
            out_c: c.out_c.clone(),
            out_c_q: c.out_c_q.clone(),
            out_c_q_dev: c.out_c_q_dev.clone(),
            out_frac: c.out_frac,
            x3_wide: c.x3_wide.clone(),
            x3_q: c.x3_q.clone(),
            x3_q_dev: c.x3_q_dev.clone(),
            x3_frac: c.x3_frac,
        })
        .collect()
}

// =======================================================================
// NET (2) gates — verifier-side exponent VALIDATION.
//
// These are deliberately assertions about `validate_exponents` ITSELF, not
// just about `verify_model_sound` returning `false`. `tampered_exponent_rejected`
// above already shows the whole verifier rejects a shifted exponent, but it
// cannot distinguish net (1) (the transcript diverged) from net (2) (the
// verifier RECOMPUTED the exponent and found it wrong) — and before this
// change only net (1) existed. Asserting the FAULT SITE is what makes each
// gate about the thing it names: a rejection for the wrong reason fails.
// =======================================================================

/// The gate's own view of net (2)'s inputs, so each case below reads as one
/// line instead of eight arguments.
fn run_validate(
    run: &RealisticRun,
    x0_frac: u32,
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
) -> Result<(), ExponentFault> {
    validate_exponents(
        x0_frac,
        caps,
        &run.out.proof,
        &run.leaves,
        &run.rope_cfg,
        run.out.adims)
}

/// GATE (b) — **the six STILL-OPEN rows of the review's binding table are now
/// VALIDATED, not merely bound.** For each site, shifting the declared
/// exponent by ±1 must make the verifier's own recomputation disagree, and
/// disagree AT THAT SITE.
///
/// Two layers, so `layer.x` is exercised in its chained form: layer 1's input
/// exponent is recomputed from layer 0's bf16 cast REVEAL
/// (`scale::quantized_frac` over the revealed targets — mechanism (1), which
/// reads the FORMAT and therefore cannot alias), not from `x0_frac`.
///
/// MUTATION CHECK (run, not assumed): delete any single site's `if … return
/// Err(mism(..))` in `validate_exponents` and that site's two cases here fail
/// with "expected a fault, got Ok".
#[test]
fn net2_validates_every_open_exponent_site() {
    let run = prove_realistic_nl(b"net2-per-site", 2);
    assert!(run.out.verified, "control: the honest proof verifies");
    // COMPLETENESS FIRST: the verifier's independent recomputation must
    // reproduce every exponent the honest forward declared. If this fails the
    // rest of the gate is meaningless — and it is also the strongest single
    // statement in this file, because it says the analytics are a FUNCTION of
    // public leaves rather than a prover choice.
    assert_eq!(
        run_validate(&run, 4, &run.out.caps),
        Ok(()),
        "the verifier must recompute every honest exponent exactly"
    );
    // ... and the chained `layer.x` is not vacuous: layer 1's input exponent
    // must actually differ from the statement's, or the chaining is untested.
    assert_ne!(
        run.out.caps[1].x_frac, 4,
        "layer 1's input exponent must differ from x0's, else the chain is untested"
    );

    // Site table: the mutation, and the fault site it must be blamed on.
    type Mut = fn(&mut crate::resident::model::faithful_inference::LayerCapture, i64);
    let sites: [(&'static str, Mut); 7] = [
        ("layer.x", |c, d| c.x_frac = (c.x_frac as i64 + d).max(0) as u32),
        ("attn.n1", |c, d| c.attn_cap.n1_frac = (c.attn_cap.n1_frac as i64 + d).max(0) as u32),
        ("attn.v_pre", |c, d| {
            c.attn_cap.v_pre_frac = (c.attn_cap.v_pre_frac as i64 + d).max(0) as u32
        }),
        ("attn.rope_out", |c, d| {
            c.attn_cap.rope_out_frac = (c.attn_cap.rope_out_frac as i64 + d).max(0) as u32
        }),
        ("attn.attn", |c, d| {
            c.attn_cap.attn_frac = (c.attn_cap.attn_frac as i64 + d).max(0) as u32
        }),
        ("attn.head.num", |c, d| {
            let f = &mut c.attn_cap.heads[0].num_frac;
            *f = (*f as i64 + d).max(0) as u32;
        }),
        ("mlp.xc", |c, d| c.mlp.xc_frac = (c.mlp.xc_frac as i64 + d).max(0) as u32),
    ];
    for (site, mutate) in sites {
        for delta in [1i64, -1] {
            for layer in 0..2usize {
                let mut caps = clone_caps(&run.out.caps);
                let before = exponent_ledger(4, &caps);
                mutate(&mut caps[layer], delta);
                if exponent_ledger(4, &caps) == before {
                    continue; // saturated at 0; nothing actually changed
                }
                match run_validate(&run, 4, &caps) {
                    Err(ExponentFault::Mismatch { site: got, layer: gl, .. }) => {
                        // `layer.x` shifted at layer 0 propagates: the n1 check
                        // for that layer fires first and blames `attn.n1`. Both
                        // are net (2) refusing the SAME declaration, so accept
                        // either, but pin the layer.
                        assert!(
                            got == site || (site == "layer.x" && got == "attn.n1"),
                            "site {site} (layer {layer}, {delta:+}) blamed on {got}"
                        );
                        assert_eq!(gl, layer, "fault must name the mutated layer");
                    }
                    other => panic!(
                        "site {site} (layer {layer}, {delta:+}) must be REFUSED by the \
                         verifier's own recomputation, got {other:?}"
                    ),
                }
                // ...and the whole verifier rejects too.
                let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, run.out.caps[0].mlp.silu_index_spec());
                let specs: Vec<&dyn Fn(B) -> B> = vec![&spec, &spec];
                let mut vt = Transcript::new(b"net2-per-site");
                assert!(
                    !verify_model_sound(
                        &run.pcs, &run.out.x0_c, run.x0_frac, &run.out.w_unemb_c, run.out.tok(), &run.out.committed,
                        &caps, run.out.adims, run.out.ldims,
                        run.out.hdims, run.out.logits_value, &mut vt, &run.out.proof, &specs,
                        &run.leaves, &run.rope_cfg),
                    "site {site} (layer {layer}, {delta:+}) must reject end to end"
                );
            }
        }
    }

    // The STATEMENT's own exponent, which is a verifier argument rather than
    // a capture field.
    for bad in [3u32, 5, 0] {
        assert!(
            matches!(
                run_validate(&run, bad, &run.out.caps),
                Err(ExponentFault::Mismatch { site: "layer.x", layer: 0, .. })
                    | Err(ExponentFault::Mismatch { site: "attn.n1", layer: 0, .. })
            ),
            "x0 exponent {bad} (honest 4) must be refused by recomputation"
        );
    }
}

/// GATE (b, `layer.x3`) — the SEVENTH row, which is the one the forward
/// TIGHTENS and therefore the one net (2) pins with a bound plus a
/// canonicality check rather than an equality. See `validate_exponents`'s
/// header for why `(a) declared ≤ analytic` and `(b) maximally tightened`
/// together reconstruct `scale::tighten`'s unique answer.
///
/// Both halves are exercised against the honest proof:
///  * push the declaration ABOVE the verifier's analytic chain → `OverAnalytic`;
///  * present the same real numbers one frac FINER than the tightening (every
///    revealed mantissa doubled, declaration +1 — a legal re-expression, and
///    exactly what a prover who skipped `tighten` would emit) → `NotTightened`.
///
/// Honest limit, stated: neither half catches an UNDER-declaration (declared
/// coarser than the buffer's true exponent). That direction makes the revealed
/// mantissas pseudo-random, so `min tz == 0` holds anyway; it is left to net
/// (3), `cast::magnitude_in_budget`, at `1 − 2^-n` over the buffer. `layer.x3`
/// is the only site where coarseness protection is statistical.
#[test]
fn net2_bounds_and_canonicalises_the_tightened_x3_exponent() {
    let run = prove_realistic(b"net2-x3");
    assert!(run.out.verified, "control: the honest proof verifies");
    assert_eq!(run_validate(&run, 4, &run.out.caps), Ok(()), "control: honest x3 validates");

    // (a) above the analytic bound.
    let mut caps = clone_caps(&run.out.caps);
    caps[0].x3_frac += 64;
    assert!(
        matches!(run_validate(&run, 4, &caps), Err(ExponentFault::OverAnalytic { layer: 0, .. })),
        "an x3 exponent finer than the verifier's own analytic chain must be refused"
    );

    // (a') the SAME bound on `mlp.h` — **THE OPERAND EDGE** (CODESIGN §2.1),
    //      the derived site the `h -> fp8` cast added, and the site that
    //      inherited the tightening treatment `mlp.out` used to carry.
    let mut run_h = prove_realistic(b"net2-h-bound");
    run_h.out.proof.layers[0].mlp.mlp.h_frac += 64;
    let caps_h = clone_caps(&run_h.out.caps);
    assert!(
        matches!(
            run_validate(&run_h, 4, &caps_h),
            Err(ExponentFault::OverAnalytic { layer: 0, .. })
        ),
        "an mlp.h exponent finer than the verifier's own analytic chain must be refused"
    );

    // (a'') `mlp.out` is now an EQUALITY, not a bound, so BOTH directions are
    //       refused — including the coarse one, which under bound-plus-tighten
    //       was left to net (3)'s `1 − 2^-n` statistic. This is the soundness
    //       the operand edge bought at this site.
    for delta in [-1i64, 1, 64] {
        let mut caps_o = clone_caps(&run.out.caps);
        caps_o[0].out_frac = (caps_o[0].out_frac as i64 + delta).max(0) as u32;
        assert!(
            matches!(
                run_validate(&run, 4, &caps_o),
                Err(ExponentFault::Mismatch { layer: 0, site: "mlp.out", .. })
            ),
            "an mlp.out exponent off the mul(frac(h_op), frac(Wdown)) equality ({delta:+}) \
             must be refused"
        );
    }

    // (b) a legal-but-untightened re-expression: same reals, one frac finer.
    //
    // NOTE this targets `mlp.h`, and neither `layer.x3` nor `mlp.out`. Since
    // `x3 = x2 + bf16(out)`, BOTH addends are bf16 cast OUTPUTS, so
    // `x3_analytic = sum(format, format)` is EXACT and the bound half (a)
    // already refuses `x3_frac + 1` — the canonicality half is unreachable
    // there. `mlp.out` used to be the tightened site; the operand edge made it
    // an equality (a'' above). `mlp.h` — the WIDE SwiGLU product, the one
    // buffer left whose declaration the prover tightens off a loose analytic
    // chain — is what needs (b) now.
    let mut run2 = prove_realistic(b"net2-h-tight");
    for e in run2.out.proof.layers[0].mlp.mlp.h_cast.cast.revealed.iter_mut() {
        e.1 = e.1.wrapping_mul(2);
    }
    let mut caps2 = clone_caps(&run2.out.caps);
    caps2[0].mlp.h_frac += 1;
    run2.out.proof.layers[0].mlp.mlp.h_frac += 1; // keep proof and capture agreeing
    match run_validate(&run2, 4, &caps2) {
        Err(ExponentFault::NotTightened { layer: 0, common_trailing_zeros, .. }) => {
            assert!(common_trailing_zeros >= 1, "every mantissa was doubled");
        }
        other => panic!("an untightened mlp.h declaration must be refused, got {other:?}"),
    }

    // (b') the proof's copy of `h_frac` must equal the capture's, exactly as
    //      for `out_frac` in (c): they reach the verifier by different routes
    //      (`verify_mlp_half_sound_general` reads the proof, this validator
    //      reads the capture).
    let run4 = prove_realistic(b"net2-h-copy");
    let mut caps4 = clone_caps(&run4.out.caps);
    caps4[0].mlp.h_frac += 1;
    assert!(
        matches!(
            run_validate(&run4, 4, &caps4),
            Err(ExponentFault::Mismatch { layer: 0, site: "mlp.h", .. })
        ),
        "a capture that declares a different h_frac from the proof must be refused"
    );

    // (c) the proof's copy of `out_frac` must equal the capture's. They reach
    //     the verifier by different routes — `verify_layer_mlp_part_general`
    //     reads the proof, the ledger and this validator read the capture — and
    //     nothing else forces them to agree.
    let mut run3 = prove_realistic(b"net2-out-copy");
    let caps3 = clone_caps(&run3.out.caps);
    run3.out.proof.layers[0].mlp.out_frac += 1;
    assert!(
        matches!(
            run_validate(&run3, 4, &caps3),
            Err(ExponentFault::Mismatch { layer: 0, site: "mlp.out", .. })
        ),
        "a proof that declares a different out_frac from the capture must be refused"
    );
}

/// GATE (c) — **the fourth unbound-parameter class.** `c_scale`, the causal
/// `mask` and the RoPE `cos`/`sin` tables reach the verifier inside the
/// prover's capture and were consumed as truth: `c_scale` inverts the score
/// affine, `mask` is evaluated with `eval_base_at_ext` ON PROVER DATA, and the
/// RoPE verifier rebuilds `gen_rope_weights` from the prover's own tables
/// while absorbing nothing. Each is a public function of data the verifier
/// holds (the dims, or `RopeConfig`), so each is RECOMPUTED — the
/// `silu_spec_of` pattern applied to constants instead of a table.
///
/// COMPLETENESS is the first half and it is the load-bearing one: the specs
/// must equal what the shipped forward actually produced, or every honest
/// proof would now fail.
///
/// # MUTATION CHECK — RUN, and it separates the three cleanly
///
/// Disabling `public_params_match_specs` in
/// `resident::attn::sound::verify_attn_half_sound_general` and reporting instead
/// of asserting gives, on this fixture:
///
/// ```text
///   forged c_scale          accepted = false   (an arithmetic check catches it)
///   forged mask             accepted = false   (an arithmetic check catches it)
///   forged wide-exp tables  accepted = TRUE    ← a live hole, closed here
/// ```
///
/// So the wide-exp table really was an unbound public parameter — the recorded
/// `WideExpConfig` FS-binding gap, executed. `verify_wide_exp_matrix_ext`
/// re-derives the exp values FROM the prover's own tables, so a prover that
/// ships forged digit tables is internally consistent and the softmax it
/// proves is not the exponential.
///
/// HONEST LIMIT on the other two, because an earlier draft of this comment
/// would have overclaimed: on THIS fixture `c_scale` and `mask` also break an
/// arithmetic check, because a test cannot re-run the forward with the forged
/// constant. What the spec check adds for them is a refusal for a prover that
/// IS internally consistent — one that proved its attention with no causal
/// mask or a different √d and handed the verifier the matching "public"
/// parameters. That is the A5 situation (`a5_forged_lookup_tables_reject`),
/// where a constant-42 "SiLU" verified until the spec arrived from the caller.
/// The gate therefore asserts the SPEC PREDICATE directly as well as the
/// end-to-end refusal.
#[test]
fn net2_public_param_specs_are_checked_not_trusted() {
    use crate::resident::attn::sound::{
        c_scale_spec, causal_mask_spec, public_params_match_specs, wide_exp_tables_spec,
    };
    let run = prove_realistic(b"net2-pubparams");
    assert!(run.out.verified, "control: the honest proof verifies");
    let cap = &run.out.caps[0];
    let d = run.out.adims;

    // --- COMPLETENESS: every spec reproduces the shipped forward's own. ---
    assert_eq!(cap.attn_cap.c_scale, c_scale_spec(d), "c_scale spec must match the forward");
    assert_eq!(*cap.attn_cap.mask, causal_mask_spec(d), "causal mask spec must match the forward");
    let tb = wide_exp_tables_spec(d);
    assert_eq!(cap.attn_cap.tables.cfg, tb.cfg, "wide-exp cfg spec must match the forward");
    assert_eq!(cap.attn_cap.tables.tables, tb.tables, "wide-exp table spec must match");
    let (rc, rs) = run.rope_cfg.tables::<B>();
    assert_eq!(cap.attn_cap.rope_c, rc.evals, "RoPE cos spec must match the forward");
    assert_eq!(cap.attn_cap.rope_s, rs.evals, "RoPE sin spec must match the forward");
    // The mask is not the zero vector, so "recompute and compare" is a real
    // constraint rather than a tautology.
    assert!(
        cap.attn_cap.mask.iter().any(|m| *m != B::from(0u64)),
        "the causal mask must be non-trivial"
    );

    // --- FORGERY: each parameter, one at a time. ---
    let num_fracs: Vec<u32> = cap.attn_cap.heads.iter().map(|h| h.num_frac).collect();
    let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, run.out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];

    // (i) c_scale — a prover that scales every score by something other than
    //     2^-d/2.
    let mut forged = clone_caps(&run.out.caps);
    forged[0].attn_cap.c_scale = cap.attn_cap.c_scale + B::from(1u64);
    let pubp = crate::resident::attn::sound::public_params(
        &forged[0].attn_cap, d, &run.r, forged[0].x_frac, &num_fracs,
    );
    assert!(!public_params_match_specs(&pubp), "a forged c_scale must fail the spec check");

    // (ii) the causal mask — RETIRED, and the retirement is the stronger
    //      outcome. `AttnPublic` no longer CARRIES a mask: the verifier
    //      derives its MLE from the public dims at the one site that reads it
    //      (`causal_mask_mle`), so "a prover attending to the future" is not
    //      a forgery to refuse, it is a value with nowhere to enter. The
    //      capture's own `mask` is now witness-only (it is what the FORWARD
    //      masked with), and a forward that masks wrongly fails the chain,
    //      not a public-parameter compare.

    // (iii) the wide-exp digit tables (the recorded `WideExpConfig` FS gap).
    let mut forged = clone_caps(&run.out.caps);
    forged[0].attn_cap.tables.tables[0][1] += B::from(1u64);
    let pubp = crate::resident::attn::sound::public_params(
        &forged[0].attn_cap, d, &run.r, forged[0].x_frac, &num_fracs,
    );
    assert!(!public_params_match_specs(&pubp), "a forged wide-exp table must fail the spec check");

    // ...and end to end, for both, so the check is wired and not merely
    // present. (See the honest-limit note above for what this does and does
    // not distinguish.)
    for (what, mutate) in [
        ("c_scale", (|c: &mut crate::resident::model::faithful_inference::AttnCapture| {
            c.c_scale += B::from(1u64)
        }) as fn(&mut crate::resident::model::faithful_inference::AttnCapture)),
        ("wide-exp tables", |c: &mut crate::resident::model::faithful_inference::AttnCapture| {
            c.tables.tables[0][1] += B::from(1u64)
        }),
    ] {
        let mut forged = clone_caps(&run.out.caps);
        mutate(&mut forged[0].attn_cap);
        let mut vt = Transcript::new(b"net2-pubparams");
        assert!(
            !verify_model_sound(
                &run.pcs, &run.out.x0_c, run.x0_frac, &run.out.w_unemb_c, run.out.tok(), &run.out.committed, &forged, run.out.adims, run.out.ldims, run.out.hdims,
                run.out.logits_value, &mut vt, &run.out.proof, &specs, &run.leaves,
                &run.rope_cfg),
            "a forged {what} must reject end to end"
        );
    }

    // (iv) the RoPE tables — validated one level up, where `RopeConfig` lives.
    for which in ["cos", "sin"] {
        let mut forged = clone_caps(&run.out.caps);
        if which == "cos" {
            forged[0].attn_cap.rope_c[1] += B::from(1u64);
        } else {
            forged[0].attn_cap.rope_s[1] += B::from(1u64);
        }
        assert_eq!(
            run_validate(&run, 4, &forged),
            Err(ExponentFault::RopeTable { layer: 0, which }),
            "a forged RoPE {which} table must be refused against RopeConfig"
        );
        let mut vt = Transcript::new(b"net2-pubparams");
        assert!(
            !verify_model_sound(
                &run.pcs, &run.out.x0_c, run.x0_frac, &run.out.w_unemb_c, run.out.tok(), &run.out.committed, &forged, run.out.adims, run.out.ldims, run.out.hdims,
                run.out.logits_value, &mut vt, &run.out.proof, &specs, &run.leaves,
                &run.rope_cfg),
            "a forged RoPE {which} table must reject end to end"
        );
    }
}

/// GATE — the attention softmax's `out_frac_bits` is BOUND, not chosen.
///
/// `attention::ATTN_EXP_OUT_FRAC_BITS` moved 30 → 20 to clear
/// `stark::requant_ext`'s uniqueness cap on the real Llama-3.2-1B checkpoint
/// (`bench_logs/m0v3_box/10_gate_real_small.log`). That is a change to the
/// STATEMENT — coarser softmax probabilities, a different (still exactly
/// proven) forward — so it is only safe if a prover cannot pick the scale.
/// Two independent mechanisms must refuse a mismatch, and this asserts both:
///
/// 1. **the spec** — the verifier RECOMPUTES the tables from the public dims
///    (`wide_exp_tables_spec` → `AttentionConfig::with_causal`) and compares
///    the whole `WideExpConfig`, `out_frac_bits` included.
/// 2. **the transcript** — `WideExpConfig::absorb` puts the four config words
///    in before the first squeeze, so a proof at bits B and a verifier at B'
///    diverge on every subsequent challenge.
///
/// HONEST LIMIT, on the pattern of `net2_public_param_specs_are_checked_not_
/// trusted`: a test cannot re-run the whole forward at the OLD scale, so the
/// end-to-end arm swaps the tables under an unchanged proof and is therefore
/// also catchable arithmetically. The load-bearing arm for an INTERNALLY
/// CONSISTENT prover — one that really did run its softmax at 30 and shipped
/// the matching "public" tables — is (1), asserted directly, plus (2)'s
/// transcript divergence, asserted on the config bytes.
#[test]
fn attn_softmax_out_frac_bits_is_bound_to_the_verifier() {
    use crate::resident::attn::sound::{public_params, public_params_match_specs, wide_exp_tables_spec};
    let run = prove_realistic(b"attn-outfrac-bound");
    assert!(run.out.verified, "control: the honest proof verifies");
    let cap = &run.out.caps[0];
    let d = run.out.adims;

    // The forward really is running at the lowered scale, and the verifier's
    // own spec agrees. (Without this the rest of the gate could pass while
    // the constant silently sat back at 30.)
    assert_eq!(
        cap.attn_cap.tables.cfg.out_frac_bits,
        crate::attention::ATTN_EXP_OUT_FRAC_BITS,
        "the resident forward must run the softmax at the uniqueness-cap scale"
    );
    assert_eq!(wide_exp_tables_spec(d).cfg, cap.attn_cap.tables.cfg, "verifier spec == forward cfg");

    // (1) SPEC: a prover at any OTHER out_frac_bits — the old 30 first — is
    // refused, even though its tables are internally perfectly consistent
    // exponentials.
    let num_fracs: Vec<u32> = cap.attn_cap.heads.iter().map(|h| h.num_frac).collect();
    for bits in [30u32, 21, 19, 16] {
        let other = crate::wide_exp::WideExpConfig { out_frac_bits: bits, ..cap.attn_cap.tables.cfg };
        let mut forged = clone_caps(&run.out.caps);
        forged[0].attn_cap.tables = crate::wide_exp::WideExpTables::<B>::new(other);
        let pubp = public_params(
            &forged[0].attn_cap, d, &run.r, forged[0].x_frac, &num_fracs,
        );
        assert!(
            !public_params_match_specs(&pubp),
            "a softmax proven at out_frac_bits = {bits} must fail the verifier's spec check"
        );
    }

    // (2) TRANSCRIPT: the config bytes really move the Fiat-Shamir state, so
    // the two sides cannot silently disagree even where a reveal happens to
    // be config-invariant.
    let squeeze = |bits: u32| {
        let cfg = crate::wide_exp::WideExpConfig { out_frac_bits: bits, ..cap.attn_cap.tables.cfg };
        let mut t = Transcript::new(b"outfrac-fs");
        cfg.absorb(&mut t);
        crate::goldilocks::challenge_goldilocks2(&mut t)
    };
    let here = squeeze(crate::attention::ATTN_EXP_OUT_FRAC_BITS);
    for bits in [30u32, 21, 19] {
        assert_ne!(here, squeeze(bits), "out_frac_bits {bits} must move the transcript");
    }

    // ...and end to end (see the honest limit above).
    let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, run.out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let old = crate::wide_exp::WideExpConfig { out_frac_bits: 30, ..cap.attn_cap.tables.cfg };
    let mut forged = clone_caps(&run.out.caps);
    forged[0].attn_cap.tables = crate::wide_exp::WideExpTables::<B>::new(old);
    let mut vt = Transcript::new(b"attn-outfrac-bound");
    assert!(
        !verify_model_sound(
            &run.pcs, &run.out.x0_c, run.x0_frac, &run.out.w_unemb_c, run.out.tok(), &run.out.committed, &forged, run.out.adims, run.out.ldims, run.out.hdims,
            run.out.logits_value, &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg),
        "a softmax at the OLD out_frac_bits = 30 must reject end to end"
    );
}

/// GATE — the LEAF exponents are the verifier's, and they are load-bearing.
///
/// `LayerLeafFracs` is where net (2)'s trust bottoms out, so a gate has to
/// show it is actually consulted: hand the verifier a leaf exponent that does
/// not describe the committed weight and the recomputation must diverge from
/// the (honest!) declaration. Without this, `validate_exponents` could be
/// reading the captures in disguise and every other gate here would still
/// pass.
#[test]
fn net2_leaf_exponents_are_the_verifiers_own() {
    let run = prove_realistic(b"net2-leaves");
    assert_eq!(run_validate(&run, 4, &run.out.caps), Ok(()), "control: honest leaves validate");
    let wo_blame = if run.out.caps[0].attn_cap.avn_frac.is_some() {
        "attn.avn"
    } else {
        "attn.head.num"
    };
    // Each leaf feeds a different recomputed site; name the expected blame.
    let cases: [(&'static str, fn(&mut LayerLeafFracs), &'static str); 4] = [
        ("Wv", |l| l.wv[0] += 1, "attn.v_pre"),
        ("Wq", |l| l.wq[0] += 1, "attn.rope_out"),
        ("Wk", |l| l.wk[0] += 1, "attn.rope_out"),
        // THE REQUANT DOMAIN MOVES THIS ONE, and the gate follows it rather
        // than pinning the arm: `frac(Wo)` is consumed at `attn.head.num` in
        // the `U` domain (the numerator IS `av·Wo`) and at `attn.avn` in the
        // head domain, which is the default since 2026-09-17 — there
        // `attn_frac = avn + max_h frac(Wo_h)` is the row that reads it. Same
        // leaf, same refusal, a different ledger row does the refusing.
        ("Wo", |l| l.wo[0] += 1, wo_blame),
    ];
    for (what, mutate, site) in cases {
        let mut leaves = run.leaves.clone();
        mutate(&mut leaves[0]);
        let got = validate_exponents(
            4, &run.out.caps, &run.out.proof, &leaves,
            &run.rope_cfg, run.out.adims);
        match got {
            Err(ExponentFault::Mismatch { site: s, .. }) => assert_eq!(
                s, site,
                "a wrong {what} leaf exponent must be blamed on {site}"
            ),
            other => panic!("a wrong {what} leaf exponent must be refused, got {other:?}"),
        }
    }
    // `Wup` and `silu` feed the `mlp.h` ANALYTIC bound, which is a `<=`, so
    // shrinking them is what bites (a looser bound accepts more, by design).
    for (what, mutate) in [
        ("Wup", (|l: &mut LayerLeafFracs| l.up = l.up.saturating_sub(30)) as fn(&mut LayerLeafFracs)),
        ("silu", |l: &mut LayerLeafFracs| l.silu = l.silu.saturating_sub(30)),
    ] {
        let mut leaves = run.leaves.clone();
        mutate(&mut leaves[0]);
        assert!(
            matches!(
                validate_exponents(
                    4, &run.out.caps, &run.out.proof, &leaves,
                    &run.rope_cfg, run.out.adims),
                Err(ExponentFault::OverAnalytic { .. })
            ),
            "a too-small {what} leaf exponent must push the mlp.h analytic bound below \
             the declaration"
        );
    }
    // `Wdown` is DIFFERENT since the OPERAND EDGE (CODESIGN §2.1), and better:
    // it no longer feeds a bound at all. It feeds `mlp.out`'s EQUALITY,
    // `mul(frac(h_op), frac(Wdown))`, so ANY wrong `Wdown` leaf — in either
    // direction, by any amount — is refused, and blamed at exactly the site it
    // affects. Under the old bound-plus-tighten treatment only a SHRINK bit,
    // and only via a loosened `<=`.
    for delta in [-30i64, -1, 1, 30] {
        let mut leaves = run.leaves.clone();
        leaves[0].down = (leaves[0].down as i64 + delta).max(0) as u32;
        assert!(
            matches!(
                validate_exponents(
                    4, &run.out.caps, &run.out.proof, &leaves,
                    &run.rope_cfg, run.out.adims),
                Err(ExponentFault::Mismatch { layer: 0, site: "mlp.out", .. })
            ),
            "a wrong Wdown leaf exponent ({delta:+}) must be refused by mlp.out's equality"
        );
    }
}

// -----------------------------------------------------------------------
// WALL #5b — THE MLP HALF'S fp8 INPUT OPERAND EDGE.
// -----------------------------------------------------------------------

/// **GATE (wall #5b): the input operand edge is BOUND, on every parameter it
/// added** — the `mlp.h` set, mirrored onto `normed`.
///
/// Four mutations, each the shape of a real attack on a new public value:
///
///  * the DECLARED frac (`normed_frac`) moves — an EQUALITY row
///    (`rowscale(xc, rf)`) refuses it, and `CAST_FRAC_TAG` refuses it again;
///  * the PER-TENSOR SCALE (`normed_op_frac`) moves — recomputable from the
///    reveal's widest magnitude, so also an equality;
///  * the CAPTURE's copy of either moves while the proof stays honest — the
///    "prove at one scale, verify at another" attack, which matters here
///    because the capture's copy is what the escape-hatch DESCALE and the
///    SiLU spec's `gate_shift` read;
///  * a revealed fp8 TARGET moves — the tie no longer says
///    `normed_op = fp8(normed·2^σ)`.
///
/// Asserted end to end through `verify_model_sound`, not only through
/// `validate_exponents`: a value that only the exponent validator caught
/// would still be unbound for any caller that skipped it.
#[test]
fn a_tampered_input_operand_edge_rejects() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let verifies = |run: &RealisticRun, caps: &[crate::resident::model::faithful_inference::LayerCapture], label: &'static [u8]| -> bool {
        let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, caps[0].mlp.silu_index_spec());
        let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
        let mut vt = Transcript::new(label);
        verify_model_sound(
            &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
            &run.out.committed, caps,
            run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value, &mut vt,
            &run.out.proof, &specs, &run.leaves, &run.rope_cfg)
    };
    let control = prove_realistic_cfg(b"input-edge-tamper", 1, cfg);
    assert!(
        control.out.caps[0].mlp.normed_edge.is_some(),
        "control: the inference path must actually run the input edge — otherwise \
         every assertion below is vacuous"
    );
    assert!(
        control.out.caps[0].mlp.gate_shift() != 0,
        "control: the fixture must exercise a NONZERO σ, or the payback assertions \
         below cannot fail"
    );
    assert!(
        verifies(&control, &control.out.caps, b"input-edge-tamper"),
        "control: the honest input-edge proof verifies"
    );

    // (i) the DECLARED frac — `mlp.normed`, an EQUALITY against rowscale(xc, rf).
    for delta in [-1i64, 1] {
        let mut run = prove_realistic_cfg(b"input-edge-tamper", 1, cfg);
        let f = &mut run.out.proof.layers[0].mlp.mlp.normed_frac;
        let honest = *f;
        *f = (honest as i64 + delta).max(0) as u32;
        assert!(
            matches!(
                run_validate(&run, cfg.x0_frac, &run.out.caps),
                Err(ExponentFault::Mismatch { layer: 0, site: "mlp.normed", .. })
            ),
            "net (2) must refuse a shifted `normed` frac ({delta:+}) AT `mlp.normed`"
        );
        assert!(
            !verifies(&run, &run.out.caps, b"input-edge-tamper"),
            "…and the WHOLE verifier must refuse it ({delta:+})"
        );
    }

    // (ii) THE PER-TENSOR SCALE — `mlp.normed_op`, recomputed off the reveal.
    for delta in [-1i64, 1] {
        let mut run = prove_realistic_cfg(b"input-edge-tamper", 1, cfg);
        let honest = run.out.proof.layers[0].mlp.mlp.normed_op_frac;
        let bad = (honest as i64 + delta).max(0) as u32;
        if bad == honest {
            continue;
        }
        run.out.proof.layers[0].mlp.mlp.normed_op_frac = bad;
        assert_eq!(
            run_validate(&run, cfg.x0_frac, &run.out.caps),
            Err(ExponentFault::Mismatch {
                layer: 0,
                site: "mlp.normed_op",
                declared: bad,
                recomputed: honest,
            }),
            "net (2) must refuse a shifted input-edge scale ({delta:+}) AT \
             `mlp.normed_op` — it is recomputable from the reveal, so an equality"
        );
        assert!(
            !verifies(&run, &run.out.caps, b"input-edge-tamper"),
            "…and the WHOLE verifier must refuse it ({delta:+})"
        );
    }

    // (iii) the CAPTURE's copies, which the escape-hatch descale and the SiLU
    //       spec's `gate_shift` read. A capture that disagrees with the proof
    //       about σ is a forward proven at one scale and read at another.
    for delta in [-1i64, 1] {
        for which in ["frac", "op_frac"] {
            let run = prove_realistic_cfg(b"input-edge-tamper", 1, cfg);
            let mut caps = clone_caps(&run.out.caps);
            let e = caps[0].mlp.normed_edge.as_mut().expect("edge");
            let honest = if which == "frac" { e.frac } else { e.op_frac };
            let bad = (honest as i64 + delta).max(0) as u32;
            if bad == honest {
                continue;
            }
            if which == "frac" {
                e.frac = bad;
            } else {
                e.op_frac = bad;
            }
            assert!(
                run_validate(&run, cfg.x0_frac, &caps).is_err(),
                "a capture that disagrees with the proof about the input edge's \
                 {which} ({delta:+}) must be refused"
            );
            assert!(
                !verifies(&run, &caps, b"input-edge-tamper"),
                "…and the whole verifier must refuse it ({which} {delta:+})"
            );
        }
    }

    // (iv) a revealed fp8 TARGET — the value that actually feeds the GEMMs.
    {
        let mut run = prove_realistic_cfg(b"input-edge-tamper", 1, cfg);
        let nc = run.out.proof.layers[0]
            .mlp
            .mlp
            .normed_cast
            .as_mut()
            .expect("the input edge's cast reveal");
        let i = nc
            .cast
            .revealed
            .iter()
            .position(|(_, m, _)| *m != 0)
            .expect("a nonzero normed element");
        let t = &mut nc.cast.revealed[i].2;
        *t = Fp8 {
            sign: t.sign,
            exp: if t.exp >= 8 { t.exp - 1 } else { t.exp + 1 },
            mantissa: t.mantissa,
        };
        assert!(
            !verifies(&run, &run.out.caps, b"input-edge-tamper"),
            "an fp8 operand that is not the rounding of the wide `normed` must be refused"
        );
    }
}

/// **GATE (wall #5b): the input edge makes the MLP's exponent chain
/// DEPTH-INVARIANT, and the pre-#5b chain does not.**
///
/// The defect was not a constant: `up_frac = mul(rowscale(xc, rf), frac(Wup))`
/// carries the activation's whole dynamic range, so `mlp.h`'s exponent tracks
/// `log2(rms)` and grows with the residual (measured L=8 narrow on the real
/// checkpoint: 21→29 across the layers). With the edge it is
/// `mul(frac(normed_op), frac(Wup))` — three fp8 grids, and nothing else.
///
/// The executable form at fixture dims: run the SAME weights at increasing
/// depth and require `mlp.h`'s frac to stay under the format cap at EVERY
/// layer, with no upward trend. The `w_scale` knob puts the fixture in the
/// real checkpoint's amplifying regime (see `RealisticCfg::w_scale`), which is
/// what made the pre-#5b growth visible at these dims at all.
#[test]
fn the_input_operand_edge_makes_the_mlp_exponent_chain_depth_invariant() {
    let cfg = RealisticCfg {
        r_frac: 6,
        x0_frac: 21,
        real_silu: true,
        w_scale: 64.0,
        loud_tail: 0,
        derive_scales: true,
        forge_row_scale: RowScaleForge::None,
        inline_row_scales: false,
    };
    let run = prove_realistic_cfg(b"input-edge-depth", 4, cfg);
    assert!(run.out.verified, "the input-edge forward must prove at depth");
    let cap3 = 3 * crate::scale::format_max::<Fp8>().get();
    let fracs: Vec<u32> = run.out.caps.iter().map(|c| c.mlp.h_frac).collect();
    let sigmas: Vec<i64> = run.out.caps.iter().map(|c| c.mlp.gate_shift()).collect();
    let mants: Vec<u32> = run
        .out
        .caps
        .iter()
        .map(|c| {
            crate::scale::required_mantissa_bits(c.mlp.h.host_view(), Frac(c.mlp.h_frac))
        })
        .collect();
    eprintln!("[5b-DEPTH] mlp.h fracs {fracs:?} mantissas {mants:?} σ {sigmas:?}");
    for (l, &f) in fracs.iter().enumerate() {
        assert!(
            f <= cap3,
            "layer {l}: `mlp.h`'s exponent must be capped by three fp8 grids ({cap3}), \
             got {f} — the chain is not depth-invariant"
        );
    }
    // BOUNDED SPREAD, stated honestly: the exponent still MOVES with depth —
    // `normed_op`'s own grid frac does, within the format — but it can only
    // move inside one fp8 grid, where the pre-#5b chain moved with
    // `log2(rms)` and had no bound at all. That is the difference the edge
    // buys, and it is what this asserts.
    let (lo, hi) = (
        fracs.iter().copied().min().unwrap_or(0),
        fracs.iter().copied().max().unwrap_or(0),
    );
    assert!(
        hi - lo <= crate::scale::format_max::<Fp8>().get(),
        "`mlp.h`'s exponent must vary by at most ONE fp8 grid across depth \
         (got {fracs:?}, spread {})",
        hi - lo
    );
    // …and the budget it buys, which is the number wall #5b exists to move.
    let worst = mants.iter().copied().max().unwrap_or(0);
    assert!(
        worst + 8 <= crate::scale::MANTISSA_BITS,
        "with the input edge, `mlp.h`'s mantissa must leave a double-digit-ish margin \
         at fixture width (worst {worst} of {}) — the pre-#5b fixture ran out at depth",
        crate::scale::MANTISSA_BITS
    );
}

// -----------------------------------------------------------------------
// WALL #5a — THE PER-TENSOR fp8 WEIGHT SCALE.
// -----------------------------------------------------------------------

/// A fixture whose weights are EXACTLY representable on the fp8 grid both
/// with and without a per-tensor export scale of `2^s`.
///
/// e4m3 is a floating format, so multiplying by a power of two maps grid
/// points to grid points EXACTLY — but only while both images stay NORMAL
/// (below `2^-6` the grid is subnormal and coarser, and the two arms would
/// round differently, which would make the gate below测 a rounding artefact
/// instead of the scale). Values are drawn from `±(1 + m/8)·2^e`,
/// `e ∈ {−4,−3,−2}`, so `w` and `w·2^SCALE_S` are both normal e4m3.
const SCALE_S: i32 = 3;

fn exact_grid_weight(i: usize, seed: usize) -> f64 {
    let h = ((i as u64).wrapping_add(seed as u64).wrapping_mul(2654435761)) >> 11;
    let m = (h % 8) as f64; // 3 mantissa bits, exactly e4m3's
    let e = -4i32 + ((h >> 3) % 3) as i32; // 2^-4 .. 2^-2
    let sign = if (h >> 6) % 2 == 0 { 1.0 } else { -1.0 };
    sign * (1.0 + m / 8.0) * 2f64.powi(e)
}

/// Build the fixture twice: arm A stores `fp8(w)` with NO scale, arm B stores
/// `fp8(w·2^s)` with the scale — the exporter's own convention
/// (`python/export_llama.py::to_fp8_bytes`).
fn scaled_fixture(dims: InferenceDims, s: i32) -> Realistic {
    let (sq, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let k = 2f64.powi(s);
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(exact_grid_weight(i, seed) * k)).collect()
    };
    Realistic {
        wqs: (0..dims.n_q_heads).map(|h| mk(dm * dh, h + 1)).collect(),
        wos: (0..dims.n_q_heads).map(|h| mk(dh * dm, h + 2)).collect(),
        wks: (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 3)).collect(),
        wvs: (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 4)).collect(),
        wgate: mk(dm * df, 5),
        wup: mk(dm * df, 6),
        wdown: mk(df * dm, 7),
        // The SiLU table and the unembedding are NOT per-tensor scaled here:
        // the gate isolates the layer weights, and the table is a public
        // dyadic leaf that no export scale touches.
        silu: (0..crate::resident::mlp::sound::SILU_TABLE_LEN).map(|i| Bf16::quantize(exact_grid_weight(i, 8)).to_field::<B>()).collect(),
        r: vec![B::from(1u64); sq],
        w_unemb: (0..dm * vocab).map(|i| Fp8::quantize(exact_grid_weight(i, 99))).collect(),
    }
}

fn scaled_run(
    dims: InferenceDims,
    o: &Realistic,
    ws: crate::scale::WeightScales,
    label: &'static [u8],
) -> (ModelSoundOutcome, Vec<LayerLeafFracs>, RopeConfig, Vec<B>, Vec<Vec<B>>) {
    let (s, dm) = (dims.s(), dims.dm());
    let weights: Vec<LayerWeights> = vec![LayerWeights {
        heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] }).collect(),
        kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
        wgate: &o.wgate,
        wup: &o.wup,
        wdown: &o.wdown,
        silu_table: &o.silu,
        attn_r: &o.r,
        mlp_rf: &o.r,
        scales: ws,
    }];
    // The COMMITTED tensors come from the SAME `LayerWeights` — the one
    // definition the forward reads (`layer_field_weights`).
    let field_w: Vec<LayerFieldWeights> = weights.iter().map(layer_field_weights).collect();
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let attn_r = vec![o.r.clone()];
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let pcs = LigeroPcs::shipped();
    let _gx = embed_table_for(&x0, dims);
    let out = prove_model_sound(
        &pcs, &x0, 4, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&o.w_unemb), &o.r, &attn_r, &attn_r,
        &rope_cfg, dims, label, false,
        None,
    );
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    (out, leaves, rope_cfg, o.r.clone(), attn_r)
}

/// **GATE (wall #5a, faithfulness): the per-tensor weight scale is a change of
/// REPRESENTATION, not of MODEL.**
///
/// Two provers hold the SAME real weights. One stores them as `fp8(w)` with
/// no scale; the other as `fp8(w·2^3)` with `s = 3`, which is what
/// `python/export_llama.py` writes because `w` itself does not fit e4m3. The
/// forwards must be BIT-IDENTICAL — same logits, same claim, same landing
/// point on `x0` — because `code·2^-s` is the same field element as `fp8(w)`.
///
/// This is the property wall #5a broke: the resident sound path embedded the
/// RAW CODES, so the second prover ran a model `2^(3·depth)` louder than the
/// first, through two nonlinearities (softmax, SiLU) that do not commute with
/// a scale. The gate fails by ~every logit if `scaled_weight_field` is
/// dropped anywhere in the forward, and — the sibling hazard — it fails with
/// `verified == false` rather than a panic if the FORWARD and the COMMITMENT
/// disagree about the scale.
#[test]
fn per_tensor_weight_scales_are_a_change_of_representation_not_of_model() {
    let dims = realistic_dims();
    let unscaled = scaled_fixture(dims, 0);
    let scaled = scaled_fixture(dims, SCALE_S);
    // Precondition: the two fixtures really do denote the same weights, i.e.
    // the fp8 grid round-tripped through `2^3`. Checked, not assumed — a
    // subnormal would break it silently and the gate would then be measuring
    // a rounding difference.
    for (a, b) in unscaled.wgate.iter().zip(&scaled.wgate) {
        assert_eq!(
            a.to_field::<B>() * crate::wide::pow2::<B>(SCALE_S),
            b.to_field::<B>(),
            "fixture precondition: fp8(w)·2^s must equal fp8(w·2^s) exactly"
        );
    }
    let ws = crate::scale::WeightScales {
        wq: SCALE_S, wk: SCALE_S, wv: SCALE_S, wo: SCALE_S,
        gate: SCALE_S, up: SCALE_S, down: SCALE_S,
    };
    let (a, _, _, _, _) =
        scaled_run(dims, &unscaled, crate::scale::WeightScales::NONE, b"w5a-unscaled");
    let (b, _, _, _, _) = scaled_run(dims, &scaled, ws, b"w5a-unscaled");
    assert!(a.verified, "the unscaled arm must verify");
    assert!(b.verified, "the per-tensor-scaled arm must verify");
    assert_eq!(a.logits, b.logits, "the per-tensor scale must not change the FORWARD");
    assert_eq!(a.logits_value, b.logits_value, "…nor the logits claim");
    assert_eq!(
        a.proof.x0_claim.value, b.proof.x0_claim.value,
        "…nor where the chain lands on the embedding"
    );
    // And the knob is CONNECTED: dropping the scale (verbatim wall #5a) runs a
    // different model, so the codes-as-weights reading must NOT agree.
    let (c, _, _, _, _) =
        scaled_run(dims, &scaled, crate::scale::WeightScales::NONE, b"w5a-unscaled");
    assert_ne!(
        a.logits, c.logits,
        "control: embedding the RAW CODES is a different model — if this passes, \
         the gate above is vacuous"
    );
}

/// **GATE (wall #5a, mutation): a tampered per-tensor weight scale is
/// REFUSED.**
///
/// The scale is verifier-held public FORMAT METADATA of the committed tensor
/// — the same trust class as the leaf grid `LayerLeafFracs` already carries,
/// and it enters through the same door ([`layer_leaf_fracs`] adds it to the
/// leaf's frac). So the executable question is whether it is CONSULTED: move
/// it by one and the verifier's recomputed exponents must diverge from the
/// prover's honest declarations.
///
/// **Six of the seven scales reach a validated exponent; `gate` does not, and
/// that is not a hole.** `Wgate`'s frac appears in no derived exponent (the
/// gate activation feeds the LOOKUP, which is bound by the public table and
/// its spec, not by an exponent). A wrong `s_gate` therefore describes a
/// different COMMITTED TENSOR, which is the commitment's obligation and is
/// listed as trusted in `SOUNDNESS.md` — exactly as for every other weight
/// leaf. Stated here rather than left as an unexplained omission.
#[test]
fn a_tampered_weight_scale_rejects() {
    let dims = realistic_dims();
    let o = scaled_fixture(dims, SCALE_S);
    let ws = crate::scale::WeightScales {
        wq: SCALE_S, wk: SCALE_S, wv: SCALE_S, wo: SCALE_S,
        gate: SCALE_S, up: SCALE_S, down: SCALE_S,
    };
    let (out, leaves, rope_cfg, _r, _attn_r) = scaled_run(dims, &o, ws, b"w5a-tamper");
    assert!(out.verified, "control: the honest per-tensor-scaled proof verifies");
    assert_eq!(
        validate_exponents(
            4, &out.caps, &out.proof, &leaves, &rope_cfg, out.adims),
        Ok(()),
        "control: honest scales validate"
    );
    // Each mutation is a VERIFIER that believes a different export scale.
    //
    // THE DIRECTIONS ARE NOT SYMMETRIC, and the asymmetry is the recomputation's
    // own shape rather than a weakness of the scale (`net2_leaf_exponents_are_
    // the_verifiers_own` records the identical pattern for the grid fracs):
    //
    // * `wq`/`wk` feed a MAX (`attn.rope_out` reads `max(frac Wq, frac Wk)`),
    //   and this fixture's two tensors tie, so only an INCREASE moves it —
    //   a decrease is absorbed by the other leaf.
    // * `up` feeds `mlp.h`'s ANALYTIC BOUND (`declared <= analytic`), so only
    //   a DECREASE bites, and it has to clear the gap `guard_budget`'s
    //   tightening already opened. The sibling gate uses `-30` on the grid
    //   frac; here `-9` is the largest that still leaves the tensor a
    //   DECODABLE leaf (a scale of `-27` multiplies the weights by `2^27` and
    //   `leaf_frac` fail-closes before the validator is ever reached, which
    //   would make the gate assert on the wrong refusal).
    // * `wv`, `wo` and `down` feed EQUALITIES (`attn.v_pre`,
    //   `attn.head.num`, `mlp.out`), which refuse both directions.
    let cases: [(&'static str, fn(&mut crate::scale::WeightScales, i32), &[i32]); 6] = [
        ("wq", |w, d| w.wq += d, &[1]),
        ("wk", |w, d| w.wk += d, &[1]),
        ("wv", |w, d| w.wv += d, &[-1, 1]),
        ("wo", |w, d| w.wo += d, &[-1, 1]),
        ("up", |w, d| w.up += d, &[-9]),
        ("down", |w, d| w.down += d, &[-1, 1]),
    ];
    for (what, mutate, deltas) in cases {
        for &delta in deltas {
            let mut bad = ws;
            mutate(&mut bad, delta);
            let weights = vec![LayerWeights {
                heads: (0..dims.n_q_heads)
                    .map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] })
                    .collect(),
                kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
                wgate: &o.wgate,
                wup: &o.wup,
                wdown: &o.wdown,
                silu_table: &o.silu,
                attn_r: &o.r,
                mlp_rf: &o.r,
                scales: bad,
            }];
            let bad_leaves: Vec<LayerLeafFracs> =
                weights.iter().map(layer_leaf_fracs).collect();
            let got = validate_exponents(
                4, &out.caps, &out.proof, &bad_leaves, &rope_cfg, out.adims);
            assert!(
                got.is_err(),
                "a {what} export scale off by {delta:+} must be refused, got {got:?}"
            );
        }
    }
}

// =======================================================================
// RT45 ADVERSARIAL REVIEW (scratch) — walls #4/#5 delta, 9f8e0cf..5bf4064.
// =======================================================================

/// **RT45-1 (5a): forward-vs-COMMITMENT scale drift is caught by the
/// VERIFIER, not just by a shared helper.**
///
/// `layer_field_weights` is an honest-prover convenience. The soundness
/// question is what happens when a prover ignores it: forward multiplies
/// `code·2^-s`, commitment embeds `code·2^-s'`. The commit message asserts
/// this is "a silent VERIFIED=false, not a panic" — executed here.
///
/// # DEBUG PROFILE: it is a panic, one layer earlier, and that is the point
///
/// "A silent VERIFIED=false, not a panic" is a RELEASE statement. The drifted
/// prover feeds `matmul_reduce` an operand `B` that does not produce the `C`
/// claim its own forward computed, and `matmul_reduce` carries
/// `debug_assert_eq!(value, c_claim.value, "matmul_reduce must discharge the C
/// claim")` — so in a debug build this gate died inside the prover, before any
/// proof existed, and the suite was red in debug while green in release.
///
/// Unlike [`resident::mlp::sound::tests::a_tampered_per_block_scale_rejects_at_
/// every_block`], the forgery here cannot be assembled by hand: the artefact is
/// a whole-model `ModelSoundProof` with every sum-check in it, and building one
/// directly would mean reimplementing the prover. So this takes the repo's
/// other route — ignore in debug, plus an INVERSE gate that executes the claim
/// the ignore rests on
/// ([`in_debug_the_scale_drifted_prover_refuses_before_it_ships`]), the same
/// pairing `resident::model::train_sound`'s five tamper gates use.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "debug-only: the drifted prover trips matmul_reduce's own debug_assert before \
              a proof exists — see in_debug_the_scale_drifted_prover_refuses_before_it_ships"
)]
fn rt45_forward_and_commitment_weight_scale_drift_is_refused() {
    let dims = realistic_dims();
    let o = scaled_fixture(dims, SCALE_S);
    let ws = crate::scale::WeightScales {
        wq: SCALE_S, wk: SCALE_S, wv: SCALE_S, wo: SCALE_S,
        gate: SCALE_S, up: SCALE_S, down: SCALE_S,
    };
    let (s, dm) = (dims.s(), dims.dm());
    let mk_weights = |w: crate::scale::WeightScales| -> Vec<LayerWeights> {
        vec![LayerWeights {
            heads: (0..dims.n_q_heads)
                .map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] })
                .collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
            wgate: &o.wgate,
            wup: &o.wup,
            wdown: &o.wdown,
            silu_table: &o.silu,
            attn_r: &o.r,
            mlp_rf: &o.r,
            scales: w,
        }]
    };
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let attn_r = vec![o.r.clone()];
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let pcs = LigeroPcs::shipped();

    // Each named tensor gets its COMMITTED copy built at a different scale
    // from the one the forward multiplies.
    let sites: [(&str, fn(&mut crate::scale::WeightScales)); 7] = [
        ("wq", |w| w.wq -= 1),
        ("wk", |w| w.wk -= 1),
        ("wv", |w| w.wv -= 1),
        ("wo", |w| w.wo -= 1),
        ("gate", |w| w.gate -= 1),
        ("up", |w| w.up -= 1),
        ("down", |w| w.down -= 1),
    ];
    for (what, mutate) in sites {
        let mut drifted = ws;
        mutate(&mut drifted);
        let fwd = mk_weights(ws);
        let com = mk_weights(drifted);
        let field_w: Vec<LayerFieldWeights> =
            com.iter().map(layer_field_weights).collect();
        let _gx = embed_table_for(&x0, dims);
        let out = prove_model_sound(
            &pcs, &x0, 4, &fwd, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&o.w_unemb), &o.r, &attn_r, &attn_r,
            &rope_cfg, dims, b"rt45-drift", false,
            None,
        );
        assert!(
            !out.verified,
            "{what}: a COMMITMENT built at a different export scale from the \
             forward's must not verify"
        );
    }
}

/// The DEBUG-PROFILE COMPANION to
/// [`rt45_forward_and_commitment_weight_scale_drift_is_refused`].
///
/// That gate's claim is "the VERIFIER refuses a commitment built at a different
/// export scale from the forward's", and in a debug build it cannot make it:
/// the drifted prover trips `resident::reduce::matmul_reduce`'s
/// `debug_assert_eq!(value, c_claim.value)` first. An `ignore` nobody executes
/// is how a gate rots, so this asserts what the ignore rests on — the panic is
/// the PROVER's own consistency check, at the named site, and not some
/// unrelated failure that would leave the release gate's premise unexamined.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "release-only inverse: with debug_asserts off the drift gate runs for real"
)]
fn in_debug_the_scale_drifted_prover_refuses_before_it_ships() {
    let dims = realistic_dims();
    let o = scaled_fixture(dims, SCALE_S);
    let ws = crate::scale::WeightScales {
        wq: SCALE_S, wk: SCALE_S, wv: SCALE_S, wo: SCALE_S,
        gate: SCALE_S, up: SCALE_S, down: SCALE_S,
    };
    // The first site the release gate walks: `wq` committed one frac off.
    let mut drifted = ws;
    drifted.wq -= 1;
    let (s, dm) = (dims.s(), dims.dm());
    let mk_weights = |w: crate::scale::WeightScales| -> Vec<LayerWeights> {
        vec![LayerWeights {
            heads: (0..dims.n_q_heads)
                .map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] })
                .collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
            wgate: &o.wgate,
            wup: &o.wup,
            wdown: &o.wdown,
            silu_table: &o.silu,
            attn_r: &o.r,
            mlp_rf: &o.r,
            scales: w,
        }]
    };
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let attn_r = vec![o.r.clone()];
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let pcs = LigeroPcs::shipped();
    let fwd = mk_weights(ws);
    let field_w: Vec<LayerFieldWeights> =
        mk_weights(drifted).iter().map(layer_field_weights).collect();

    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _gx = embed_table_for(&x0, dims);
        prove_model_sound(
            &pcs, &x0, 4, &fwd, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&o.w_unemb), &o.r, &attn_r, &attn_r,
            &rope_cfg, dims, b"rt45-drift-debug", false,
            None,
        )
    }));
    std::panic::set_hook(prev);
    let err = caught.err().expect(
        "in a debug build the drifted prover must trip its own debug_assert — if it now \
         SHIPS a proof, the release gate no longer needs its debug ignore and it should \
         be removed",
    );
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("matmul_reduce must discharge the C claim"),
        "the refusal must be the PROVER's C-claim consistency check, not an unrelated \
         panic that would leave the release gate's premise unexamined — got {msg:?}"
    );
}

/// **RT45-2 (5a): the direction asymmetry, MEASURED rather than asserted.**
///
/// `a_tampered_weight_scale_rejects` only exercises the deltas it expects to
/// bite. This prints the whole 7×2 matrix so the ACCEPTED cells are on the
/// record, and hard-asserts the two-sided leaves the review asked for.
#[test]
fn rt45_weight_scale_tamper_direction_matrix() {
    let dims = realistic_dims();
    let o = scaled_fixture(dims, SCALE_S);
    let ws = crate::scale::WeightScales {
        wq: SCALE_S, wk: SCALE_S, wv: SCALE_S, wo: SCALE_S,
        gate: SCALE_S, up: SCALE_S, down: SCALE_S,
    };
    let (out, _leaves, rope_cfg, _r, _attn_r) = scaled_run(dims, &o, ws, b"rt45-matrix");
    assert!(out.verified, "control");
    let sites: [(&str, fn(&mut crate::scale::WeightScales, i32)); 7] = [
        ("wq", |w, d| w.wq += d),
        ("wk", |w, d| w.wk += d),
        ("wv", |w, d| w.wv += d),
        ("wo", |w, d| w.wo += d),
        ("gate", |w, d| w.gate += d),
        ("up", |w, d| w.up += d),
        ("down", |w, d| w.down += d),
    ];
    let mut refused: Vec<(&str, i32)> = Vec::new();
    let mut accepted: Vec<(&str, i32)> = Vec::new();
    for (what, mutate) in sites {
        for delta in [-1i32, 1] {
            let mut bad = ws;
            mutate(&mut bad, delta);
            let weights = vec![LayerWeights {
                heads: (0..dims.n_q_heads)
                    .map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] })
                    .collect(),
                kv: (0..dims.n_kv_heads)
                    .map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] })
                    .collect(),
                wgate: &o.wgate,
                wup: &o.wup,
                wdown: &o.wdown,
                silu_table: &o.silu,
                attn_r: &o.r,
                mlp_rf: &o.r,
                scales: bad,
            }];
            let bad_leaves: Vec<LayerLeafFracs> =
                weights.iter().map(layer_leaf_fracs).collect();
            let got = validate_exponents(
                4, &out.caps, &out.proof, &bad_leaves, &rope_cfg, out.adims);
            if got.is_err() {
                refused.push((what, delta));
            } else {
                accepted.push((what, delta));
            }
        }
    }
    eprintln!("[RT45-SCALE-MATRIX] refused {refused:?}");
    eprintln!("[RT45-SCALE-MATRIX] ACCEPTED (no validated exponent moves) {accepted:?}");
    // The two-sided leaves the review asked to reproduce independently.
    //
    // `gate` JOINED THEM (RT45). It was the cell this matrix had to record as
    // ACCEPTED — "the one scale that reaches no validated exponent" — because
    // nothing in the ledger read `frac(Wgate)`. The SiLU bin quantizes the
    // gate's VALUE now, so `mlp.gate` recomputes `mul(frac(operand),
    // frac(Wgate))` by EQUALITY and both directions are refused. Asserted,
    // not merely printed: the red-team's mutation of that row left this test
    // GREEN while `gate` silently moved from `refused` to `ACCEPTED`.
    for site in ["wv", "wo", "down", "gate"] {
        for delta in [-1i32, 1] {
            assert!(
                refused.contains(&(site, delta)),
                "{site} {delta:+} must be refused (it feeds an EQUALITY row)"
            );
        }
    }
    // …and `up` is still NOT, which this states rather than leaves to the
    // reader of a printed list. `up` comes off the IDENTICAL `operand_f` but
    // only feeds `h_analytic`, an INEQUALITY (`declared <= analytic`), so a
    // scale move in either direction moves both sides. Closing it is the same
    // treatment `gate` just got — an equality row on `mlp.up` — and is owed,
    // not done. `wq`/`wk` −1 likewise (they feed `max`-shaped rows).
    for (site, delta) in [("up", -1i32), ("up", 1), ("wq", -1), ("wk", -1)] {
        assert!(
            accepted.contains(&(site, delta)),
            "{site} {delta:+} is a KNOWN-OPEN cell; if it is now refused, delete it \
             from this list and say so in STATUS.md"
        );
    }
}

/// **RT45-3 (5b): σ cannot be moved even when the prover moves EVERY copy of
/// it consistently.**
///
/// The shipped gate tampers the proof and the capture SEPARATELY, so each is
/// caught by the proof↔capture cross-check. This moves both at once, which is
/// what an actual prover would do, and requires the EQUALITY rows (not the
/// cross-check) to be what refuses it.
#[test]
fn rt45_sigma_cannot_be_moved_consistently() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    for delta in [-1i64, 1] {
        for which in ["frac", "op_frac"] {
            let mut run = prove_realistic_cfg(b"rt45-sigma", 1, cfg);
            let mut caps = clone_caps(&run.out.caps);
            {
                let e = caps[0].mlp.normed_edge.as_mut().expect("edge");
                let p = &mut run.out.proof.layers[0].mlp.mlp;
                if which == "frac" {
                    let bad = (e.frac as i64 + delta).max(0) as u32;
                    e.frac = bad;
                    p.normed_frac = bad;
                } else {
                    let bad = (e.op_frac as i64 + delta).max(0) as u32;
                    e.op_frac = bad;
                    p.normed_op_frac = bad;
                }
            }
            let site = if which == "frac" { "mlp.normed" } else { "mlp.normed_op" };
            let got = run_validate(&run, cfg.x0_frac, &caps);
            assert!(
                matches!(got, Err(ExponentFault::Mismatch { layer: 0, site: s, .. }) if s == site),
                "a CONSISTENTLY shifted σ ({which} {delta:+}) must be refused at {site}, \
                 got {got:?}"
            );
            let spec =
                crate::resident::mlp::sound::silu_spec_of(&run.silu, caps[0].mlp.silu_index_spec());
            let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
            let mut vt = Transcript::new(b"rt45-sigma");
            assert!(
                !verify_model_sound(
                    &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
                    &run.out.committed, &caps,
                    run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value,
                    &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg),
                "…and the whole verifier must refuse it ({which} {delta:+})"
            );
        }
    }
}

/// **RT45-8 — `mlp.gate` IS THE ONLY THING BETWEEN THE VERIFIER AND A
/// DEGENERATE NONLINEARITY, so it gets a gate of its own.**
///
/// The SiLU bin quantizes the gate's real VALUE, and a field element does not
/// denote a real number without its denominator — so `gate_frac` is a
/// STATEMENT parameter that arrives through a prover-produced capture. The
/// verifier's own spec is rebuilt from it, which means a prover who moves it
/// moves the STATEMENT rather than breaking it: at a coarser `gate_frac` the
/// same gather is re-read on a coarser grid, and the red-team measured the
/// whole layer collapsing to a FOUR-VALUED step function that proves and
/// verifies end to end. (A coarser frac does NOT simply fail to decompose —
/// that was the wrong intuition; it succeeds whenever the mantissas share
/// trailing zeros, which for a GEMM output over an fp8 grid is routinely.)
///
/// The `mlp.gate` EQUALITY row closes it by recomputing
/// `mul(frac(operand), frac(Wgate))` from a FORMAT read of the input cast's
/// reveal and the verifier's own leaf metadata. This gate is the mutation
/// test of that row: with it deleted, the whole 919-test suite stayed GREEN.
#[test]
fn rt45_a_moved_gate_frac_is_refused_at_mlp_gate() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let run = prove_realistic_cfg(b"rt45-gate-frac", 1, cfg);
    assert!(run.out.verified, "control");
    let honest = run.out.caps[0].mlp.gate_frac;
    assert!(honest > 4, "control: the fixture's gate_frac is a real exponent ({honest})");
    for delta in [-9i64, -4, -1, 1, 4] {
        let mut caps = clone_caps(&run.out.caps);
        caps[0].mlp.gate_frac = (honest as i64 + delta).max(0) as u32;
        // (1) the LEDGER names the site…
        let got = run_validate(&run, cfg.x0_frac, &caps);
        assert!(
            matches!(got, Err(ExponentFault::Mismatch { layer: 0, site: "mlp.gate", .. })),
            "gate_frac {delta:+} must be refused at mlp.gate, got {got:?}"
        );
        // (2) …and the whole verifier refuses, with the spec the moved
        // declaration would have induced — i.e. the prover gets to move the
        // verifier's own SiLU with it, and still loses.
        let spec =
            crate::resident::mlp::sound::silu_spec_of(&run.silu, caps[0].mlp.silu_index_spec());
        let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
        let mut vt = Transcript::new(b"rt45-gate-frac");
        assert!(
            !verify_model_sound(
                &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
                &run.out.committed, &caps,
                run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value,
                &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg),
            "…and the whole verifier must refuse gate_frac {delta:+}"
        );
    }
}

/// **RT45-4 (5b) — THE σ-SENSITIVITY GATE the review said could not be
/// built: at the quantizing index map, a verifier holding the WRONG
/// `gate_shift` REJECTS.**
///
/// This gate used to be its own inverse. `silu_spec_of` indexed by
/// `canonical(v·2^-σ) % table.len()`; on this fixture the whole gather landed
/// on 2 of 256 slots, so shifting σ by anything in −2..+3 left every table
/// index — and `check_table_spec` — unchanged, and the gate could only
/// RECORD that a wrong σ verified. The mechanism (5b) claims — "the lookup is
/// indexed by the DESCALED value, so the scale leaves at the nonlinearity" —
/// was therefore never exercised anywhere.
///
/// It is exercised now, and structurally rather than statistically: the bin
/// is `rank(fp8(gate·2^-σ))` and one fp8 binade is exactly 8 ranks, so σ±1
/// moves EVERY non-degenerate entry by 8 bins. `accepted` must be empty.
#[test]
fn rt45_a_wrong_gate_shift_is_refused_by_the_lookup_itself() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let run = prove_realistic_cfg(b"rt45-silu-region", 1, cfg);
    assert!(run.out.verified, "control");
    let base = run.out.caps[0].mlp.silu_index_spec();
    assert!(base.gate_shift != 0, "control: σ must be nonzero");
    let mut accepted: Vec<i64> = Vec::new();
    let mut moved: Vec<(i64, usize, usize)> = Vec::new();
    for delta in [-2i64, -1, 1, 2, 3] {
        let idx = crate::resident::mlp::sound::SiluIndexSpec {
            gate_shift: base.gate_shift + delta,
            ..base
        };
        // How much of the table the wrong σ actually moves — the number the
        // old gate could only report as ZERO.
        let tb = &run.out.caps[0].mlp.table;
        let n = tb.inputs.len();
        let d = tb
            .inputs
            .iter()
            .filter(|&&v| {
                crate::resident::mlp::sound::silu_index(v, base.gate_frac, base.gate_shift)
                    != crate::resident::mlp::sound::silu_index(v, idx.gate_frac, idx.gate_shift)
            })
            .count();
        moved.push((delta, d, n));
        let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, idx);
        let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
        let mut vt = Transcript::new(b"rt45-silu-region");
        if verify_model_sound(
            &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
            &run.out.committed, &run.out.caps,
            run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value,
            &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg) {
            accepted.push(delta);
        }
    }
    eprintln!(
        "[RT45-5b] σ={}: (δ, entries whose BIN moves, table entries) = {moved:?}",
        base.gate_shift
    );
    // Every bin moves except a DEGENERATE one — a gate value that is zero, or
    // whose descaled magnitude falls off the fp8 grid at one end, has nowhere
    // to move. (Measured here: 63/63 for four of the five deltas and 62/63
    // for δ=+1.) The pre-RT45 map moved ZERO of them.
    for (delta, d, n) in &moved {
        assert!(
            *d + 1 >= *n,
            "σ{delta:+} must move essentially every bin (one binade = 8 ranks), moved {d}/{n}"
        );
    }
    assert!(
        accepted.is_empty(),
        "a verifier holding the WRONG gate_shift must REJECT; accepted {accepted:?}"
    );
}

/// **RT45-4b (5b): what the lookup realizes at the fixture — the gather is a
/// MONOTONE function of the gate, and σ is bound at every entry.**
///
/// The diagnosis this replaces printed the counters of the hash map (index
/// unchanged under a σ move; a value and its double at unrelated slots). The
/// same counters are printed here so the before/after is comparable, and now
/// they are ASSERTED.
#[test]
fn rt45_the_lookup_is_a_monotone_function_of_the_gate() {
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    let run = prove_realistic_cfg(b"rt45-silu-diag", 1, cfg);
    let cap = &run.out.caps[0];
    let idx = cap.mlp.silu_index_spec();
    let table = &cap.mlp.table;
    let n = table.inputs.len();
    let bin = |v: B| crate::resident::mlp::sound::silu_index(v, idx.gate_frac, idx.gate_shift);
    eprintln!(
        "[RT45-DIAG] σ={} gate_frac={}  public table len {}  witness table entries {n}",
        idx.gate_shift,
        idx.gate_frac,
        run.silu.len(),
    );
    // (1) BINS ARE VALUE-ORDERED. `table.inputs` is sorted by CANONICAL order,
    // which is not value order, so sort by the real value first: a dyadic's
    // canonical is `m` for `+m·2^-k` and `p−m` for `−m·2^-k`, so
    // `is_centered_nonnegative` splits the branches and `decompose` orders
    // each.
    let value_of = |v: B| -> f64 {
        match crate::wide::decompose_exact_dyadic(v, idx.gate_frac, 62) {
            Some((s, m)) => {
                let x = (m as f64) * 2f64.powi(-((idx.gate_frac as i64 + idx.gate_shift) as i32));
                if s { -x } else { x }
            }
            None => f64::NAN,
        }
    };
    let mut by_value: Vec<(f64, usize)> =
        table.inputs.iter().map(|&v| (value_of(v), bin(v))).collect();
    assert!(by_value.iter().all(|(x, _)| x.is_finite()), "every gate value decomposes");
    by_value.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let inversions = by_value.windows(2).filter(|w| w[1].1 < w[0].1).count();
    assert_eq!(inversions, 0, "the bin must be NON-DECREASING in the gate's real value");
    // (2) A value and its DOUBLE land 8 bins apart (one fp8 binade), never on
    // the same slot — the counter the hash map reported as "unchanged".
    let two = crate::wide::pow2::<B>(1);
    let same_slot = table.inputs.iter().take(64).filter(|&&v| bin(v) == bin(v * two)).count();
    eprintln!("[RT45-DIAG] doubling a gate value lands on the SAME bin for {same_slot}/64");
    assert_eq!(same_slot, 0, "doubling must move the bin by exactly one binade");
    // (3) σ is bound at EVERY entry, and the honest σ is the only accepted one.
    for delta in [-2i64, -1, 0, 1, 2, 3] {
        let w = crate::resident::mlp::sound::SiluIndexSpec {
            gate_shift: idx.gate_shift + delta,
            ..idx
        };
        let spec = crate::resident::mlp::sound::silu_spec_of(&run.silu, w);
        let moved = table
            .inputs
            .iter()
            .filter(|&&v| bin(v) != crate::resident::mlp::sound::silu_index(v, w.gate_frac, w.gate_shift))
            .count();
        let ok = crate::stark::attn::ext::check_table_spec(table, &spec);
        eprintln!("[RT45-DIAG] σ{delta:+}: bin moves on {moved}/{n} -> check_table_spec={ok}");
        assert_eq!(ok, delta == 0, "only the honest σ may satisfy the spec");
    }
}

/// **RT45-5 (5b/#5, FIDELITY): the SiLU lookup's index map is a MONOTONE
/// QUANTIZATION of the value, and the table it reads is real SiLU.**
///
/// The map used to be `table[canonical(v·2^-σ) % table.len()]` — the field
/// element's canonical `u64` mod the table length, i.e. a hash: `idx(0.5)`
/// and `idx(0.5625)` (adjacent fp8 grid points) landed at unrelated slots and
/// the "activation" was not a function of the value at all. This is the
/// executable statement of what replaced it, including the QUANTIZATION
/// ERROR against exact SiLU.
#[test]
fn rt45_the_silu_index_map_is_a_monotone_quantization() {
    use crate::resident::mlp::sound::{fp8_of_rank, silu_index, silu_public_table, SILU_TABLE_LEN};
    let table = silu_public_table::<Fp8>();
    // A gate value AS THE FORWARD PRODUCES IT: an exact dyadic field element
    // at a known frac. `frac = 20` with σ = 0 is a plain fixed-point read.
    let frac = 20u32;
    let of = |x: f64| -> B {
        let m = (x.abs() * 2f64.powi(frac as i32)).round() as u64;
        crate::wide::fixed_point_to_field::<B>(x < 0.0, m, frac)
    };
    let idx = |x: f64| silu_index(of(x), frac, 0);
    let samples: Vec<(f64, usize)> =
        [-2.0f64, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0].iter().map(|&v| (v, idx(v))).collect();
    eprintln!("[RT45-SILU-INDEX] value -> table bin: {samples:?}");
    assert!(
        samples.windows(2).all(|w| w[0].1 <= w[1].1),
        "the bin must be value-ordered"
    );
    // Adjacent fp8 grid points land in ADJACENT bins — the exact property the
    // old gate asserted the ABSENCE of.
    assert_eq!(
        idx(0.5) + 1,
        idx(0.5 * (1.0 + 1.0 / 8.0)),
        "adjacent fp8 grid points must be adjacent bins"
    );
    // MONOTONICITY over a dense sweep of the whole realistic range: 0 %
    // decreasing wherever SiLU increases (x > the minimum at ≈ −1.2785).
    let read = |x: f64| -> f64 {
        let v = table[idx(x)];
        let (s, m) = crate::wide::decompose_exact_dyadic(v, 32, 62).expect("fp8 output");
        let y = (m as f64) * 2f64.powi(-32);
        if s { -y } else { y }
    };
    let n = 20_000;
    let xs: Vec<f64> = (0..=n).map(|i| -30.0 + 60.0 * (i as f64) / (n as f64)).collect();
    let mut decreasing = 0usize;
    let mut checked = 0usize;
    for w in xs.windows(2) {
        if w[0] <= -1.2785 {
            continue; // SiLU itself decreases here
        }
        checked += 1;
        if read(w[1]) < read(w[0]) {
            decreasing += 1;
        }
    }
    eprintln!(
        "[RT45-SILU-INDEX] monotonicity on the increasing branch: {decreasing}/{checked} \
         DECREASING"
    );
    assert_eq!(decreasing, 0, "SiLU is increasing above its minimum; the table must be too");
    // QUANTIZATION ERROR vs exact SiLU, over the range a real pre-activation
    // occupies. Two sources, both irreducible at fp8: the INPUT bin (fp8
    // round-to-nearest, ≤ 1/16 relative half-ulp) and the OUTPUT format (the
    // table is a class-1 LEAF whose exponent enters the MLP chain whole, so
    // it must stay on the fp8 grid — CODESIGN §2.2).
    //
    // THREE numbers, because one hides the shape:
    //  * max ABSOLUTE error — what the residual actually sees;
    //  * max RELATIVE error where SiLU is O(1) (|silu| ≥ 0.1), i.e. on the
    //    values that carry the forward's signal;
    //  * the exponential TAIL (x ≪ 0), where SiLU decays like `x·e^x`, so its
    //    LOG-DERIVATIVE is ≈|x| and a 1/16 relative perturbation of `x`
    //    becomes a ≈|x|/16 relative perturbation of the output — inherent to
    //    binning the INPUT on any relative-precision grid, and paid in an
    //    ABSOLUTE error that stays around one fp8 subnormal.
    //
    // The pointwise assertion is the structural bound those three come from,
    // stated ABSOLUTELY so it also covers the far tail where the OUTPUT grid
    // itself flushes to zero (|silu| below fp8's smallest subnormal 2^-9):
    //
    //   |read(x) − silu(x)|  ≤  max|silu'|·(|x|/16)  +  |silu(x)|/16  +  2^-10
    //                           └ input half-ulp ┘     └ output half-ulp ┘
    //
    // with max|silu'| ≈ 1.0998.
    let (mut max_abs, mut at, mut max_rel, mut rel_at, mut tail_abs, mut tail_rel) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..=n {
        let x = -20.0 + 40.0 * (i as f64) / (n as f64);
        let exact = crate::resident::mlp::sound::silu_ref(x);
        let e = (read(x) - exact).abs();
        if e > max_abs {
            max_abs = e;
            at = x;
        }
        let rel = e / exact.abs().max(1e-12);
        if exact.abs() >= 0.1 {
            if rel > max_rel {
                max_rel = rel;
                rel_at = x;
            }
        } else {
            tail_abs = tail_abs.max(e);
            tail_rel = tail_rel.max(rel);
        }
        assert!(
            e <= 1.0998 * x.abs() / 16.0 + exact.abs() / 16.0 + 2f64.powi(-10) + 1e-12,
            "x={x}: error {e} exceeds the fp8 half-ulp bound"
        );
    }
    eprintln!(
        "[RT45-SILU-INDEX] quantization error vs exact SiLU on [-20, 20]: \
         max abs {max_abs:.4} (at x={at:.3}, {:.2}% of |x|) | max rel where \
         |silu| >= 0.1: {:.2}% (at x={rel_at:.3}) | tail (|silu| < 0.1): max abs \
         {tail_abs:.2e}, max rel {:.1}% (SiLU's log-derivative, not the table)",
        100.0 * max_abs / at.abs().max(1e-9),
        100.0 * max_rel,
        100.0 * tail_rel,
    );
    assert!(max_rel < 0.15, "relative error {max_rel} beyond two fp8 half-ulps");
    assert!(
        max_abs < 20.0 / 16.0 + 1e-9,
        "the absolute error must be one input half-ulp of the largest |x| ({max_abs})"
    );
    // The tail's ABSOLUTE error is bounded by the widest input half-ulp times
    // `silu'` there — at the bucket edge (x ≈ −3.5, fp8 step 0.25,
    // silu' ≈ −0.070) that is ≈ 0.009, and it falls exponentially below.
    assert!(tail_abs < 0.02, "the tail's ABSOLUTE error must stay negligible ({tail_abs})");
    // The bins ARE the fp8 alphabet, in value order, and the content IS SiLU.
    for i in 1..SILU_TABLE_LEN {
        assert!(
            fp8_of_rank(i - 1).dequantize() <= fp8_of_rank(i).dequantize(),
            "bin abscissae must be value-ordered"
        );
    }
    assert!(crate::resident::mlp::sound::silu_table_is_public_silu::<Fp8>(&table));
}

/// **RT45-5b: the verifier RECOMPUTES the table content, so a tampered entry
/// is refused** — the "the table is never checked to BE the function" hole,
/// closed for this table.
///
/// The prover's forward gathers from a table with ONE entry moved; the
/// verifier's spec is [`crate::resident::mlp::sound::silu_spec_public`], which
/// builds its table from `silu_ref` and the public fp8 bins and never reads
/// the prover's array at all.
#[test]
fn rt45_a_tampered_silu_table_entry_is_refused_by_the_recomputed_spec() {
    let dims = InferenceDims { n_layers: 1, ..realistic_dims() };
    let cfg = RealisticCfg { r_frac: 6, x0_frac: 21, real_silu: true, ..RealisticCfg::default() };
    // Honest: the fixture's table IS `silu_public_table::<Bf16>()`.
    let run = prove_realistic_cfg(b"rt45-silu-content", 1, cfg);
    assert!(run.out.verified, "control");
    assert_eq!(
        crate::resident::mlp::sound::silu_content_of(&run.silu),
        crate::resident::mlp::sound::SiluContent::Bf16,
        "control: the fixture's table is the public SiLU"
    );
    let idx = run.out.caps[0].mlp.silu_index_spec();
    // The verifier's own spec, recomputed from the definition: it accepts the
    // honest proof…
    let good = crate::resident::mlp::sound::silu_spec_public::<Bf16>(idx);
    let specs: Vec<&dyn Fn(B) -> B> = vec![&good];
    let mut vt = Transcript::new(b"rt45-silu-content");
    assert!(
        verify_model_sound(
            &run.pcs, &run.out.x0_c, cfg.x0_frac, &run.out.w_unemb_c, run.out.tok(),
            &run.out.committed, &run.out.caps,
            run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value,
            &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg),
        "the RECOMPUTED public spec must accept the honest proof — if this fails, \
         the forward's table and the verifier's definition have drifted"
    );
    // …and refuses a forward that gathered from a tampered table. The tamper
    // must land on a bin the gather actually reaches, or the witness table
    // never carries it.
    let hit: Vec<usize> = run.out.caps[0]
        .mlp
        .table
        .inputs
        .iter()
        .map(|&v| crate::resident::mlp::sound::silu_index(v, idx.gate_frac, idx.gate_shift))
        .collect();
    let mut bad_table = run.silu.clone();
    bad_table[hit[0]] += B::from(1u64);
    let os: Vec<Realistic> = vec![realistic_fixture_cfg(dims, 0, cfg)];
    let weights: Vec<LayerWeights> = os
        .iter()
        .map(|o| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
            wgate: &o.wgate,
            wup: &o.wup,
            wdown: &o.wdown,
            silu_table: &bad_table,
            attn_r: &o.r,
            mlp_rf: &o.r,
            scales: crate::scale::WeightScales::NONE,
        })
        .collect();
    assert_eq!(
        crate::resident::mlp::sound::silu_content_of(&bad_table),
        crate::resident::mlp::sound::SiluContent::Unchecked,
        "the tampered table must classify as unchecked content"
    );
    let field_w: Vec<LayerFieldWeights> = weights.iter().map(layer_field_weights).collect();
    let x0: Vec<B> = (0..dims.s() * dims.dm())
        .map(|i| {
            let m = (1u64 << (cfg.x0_frac - 6)) + (i as u64 % 4096) * 2 + 1;
            crate::wide::fixed_point_to_field::<B>(i % 5 == 0, m, cfg.x0_frac)
        })
        .collect();
    let attn_r = vec![os[0].r.clone()];
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let _gx = embed_table_for(&x0, dims);
    let bad = prove_model_sound(
        &run.pcs, &x0, cfg.x0_frac, &weights, field_w.clone(), _gx.0.clone(), &_gx.1, dims.s(), fp8_field(&os[0].w_unemb), &os[0].r,
        &attn_r, &attn_r, &rope_cfg, dims, b"rt45-silu-content-bad", false,
        None,
    );
    let bidx = bad.caps[0].mlp.silu_index_spec();
    let spec = crate::resident::mlp::sound::silu_spec_public::<Bf16>(bidx);
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let leaves: Vec<LayerLeafFracs> = weights.iter().map(layer_leaf_fracs).collect();
    let mut vt = Transcript::new(b"rt45-silu-content-bad");
    assert!(
        !verify_model_sound(
            &run.pcs, &bad.x0_c, cfg.x0_frac, &bad.w_unemb_c, bad.tok(), &bad.committed, &bad.caps, bad.adims, bad.ldims, bad.hdims, bad.logits_value,
            &mut vt, &bad.proof, &specs, &leaves, &rope_cfg),
        "a forward that gathered from a TAMPERED table must be refused by the \
         verifier's recomputed SiLU"
    );
}

/// **RT45-7 (5a): the "bit-identical logits" gate's two arms feed the forward
/// NUMERICALLY IDENTICAL tensors, so its logits assertion cannot fail.**
///
/// `per_tensor_weight_scales_are_a_change_of_representation_not_of_model`
/// reads as a strong faithfulness gate. It is not: no value path in the
/// forward reads a weight's raw fp8 CODE any more — every one goes through
/// `scaled_weight_field` — so arm A's `Vec<B>` and arm B's are equal
/// elementwise and identical logits follow by construction. What the gate
/// actually tests is `b.verified` (i.e. that every FRAC declaration also
/// picked up `+s`) plus its control. Recorded so the gate is not over-read.
#[test]
fn rt45_the_representation_change_gate_compares_identical_tensors() {
    let dims = realistic_dims();
    let unscaled = scaled_fixture(dims, 0);
    let scaled = scaled_fixture(dims, SCALE_S);
    let ws = crate::scale::WeightScales {
        wq: SCALE_S, wk: SCALE_S, wv: SCALE_S, wo: SCALE_S,
        gate: SCALE_S, up: SCALE_S, down: SCALE_S,
    };
    let mk = |o: &Realistic, w: crate::scale::WeightScales| -> LayerFieldWeights {
        let lw = LayerWeights {
            heads: (0..dims.n_q_heads)
                .map(|h| HeadW { wq: &o.wqs[h], wo: &o.wos[h] })
                .collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &o.wks[g], wv: &o.wvs[g] }).collect(),
            wgate: &o.wgate,
            wup: &o.wup,
            wdown: &o.wdown,
            silu_table: &o.silu,
            attn_r: &o.r,
            mlp_rf: &o.r,
            scales: w,
        };
        layer_field_weights(&lw)
    };
    let a = mk(&unscaled, crate::scale::WeightScales::NONE);
    let b = mk(&scaled, ws);
    assert_eq!(a.gate, b.gate, "arm A and arm B commit the SAME field tensor");
    assert_eq!(a.up, b.up);
    assert_eq!(a.down, b.down);
    assert_eq!(a.wq, b.wq);
    assert_eq!(a.wk, b.wk);
    assert_eq!(a.wv, b.wv);
    assert_eq!(a.wo, b.wo);
}

/// **RT45-6 (5b, sibling): with the edge OFF the gate branch's payback is the
/// IDENTITY, i.e. `σ = 0` bins the gate value itself.**
///
/// The pre-RT45 form of this gate compared `silu_spec_of(t, 0)` against
/// `t[canonical(v) % t.len()]`, which is now the map it exists to be rid of.
/// The invariant that survives — and the one the training twin needs — is
/// that `σ = 0` is `silu_index` at the buffer's own frac.
#[test]
fn rt45_gate_shift_zero_bins_the_gate_value_itself() {
    use crate::resident::mlp::sound::{silu_index, silu_public_table, SiluIndexSpec};
    let table = silu_public_table::<Fp8>();
    let frac = 18u32;
    let with = crate::resident::mlp::sound::silu_spec_of(
        &table,
        SiluIndexSpec { gate_frac: frac, gate_shift: 0 },
    );
    for i in 0..64u64 {
        let v = crate::wide::fixed_point_to_field::<B>(i % 3 == 0, i * 1_000_003 + 17, frac);
        assert_eq!(with(v), table[silu_index(v, frac, 0)]);
        // σ = 0 ⇒ the bin is the fp8 quantization of the buffer's own value.
        let (s, m) = crate::wide::decompose_exact_dyadic(v, frac, 62).unwrap();
        assert_eq!(
            silu_index(v, frac, 0),
            crate::resident::mlp::sound::fp8_rank(Fp8::quantize_dyadic(s, m, -(frac as i32)))
        );
    }
}

// -----------------------------------------------------------------------
// THE ROW-SCALE CERTIFICATE, WIRED — `BREAK3_RIDERS.md` §2.9 gates 1 and 2.
// -----------------------------------------------------------------------

/// An HONEST version-1 run: row scales derived by the SEARCHING rule (the
/// only one the certificate accepts, §2.4), `r_frac = 12` (§4.2 item 5 —
/// the arm that can carry the certificate at all).
fn cert_run(label: &'static str) -> RealisticRun {
    // `label` is leaked so each gate gets its own transcript domain without
    // a `&'static [u8]` literal per test. Test-only, once per test.
    let l: &'static [u8] = Box::leak(label.to_string().into_boxed_str()).as_bytes();
    prove_realistic_cfg(
        l,
        1,
        RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
    )
}

/// Verify one whole-model run standalone.
///
/// `x0_frac` comes off the RUN, not off a literal. It was a hard-coded `4`,
/// harmless only because every caller then ran at the default — and the same
/// bug in the sibling `realistic_statement` (see the comment there) had
/// already made an auditor refuse an honest proof at `x0_frac = 21`. The
/// trap is gated by [`an_honest_run_certifies_its_row_scales_at_a_non_default_x0_frac`].
///
/// It used to take `rf` / `attn_r` so a caller could hand the verifier a
/// FORGED row scale. `BREAK3_RIDERS.md` §2.7 deleted those parameters — the
/// three vectors are `ModelSoundProof` payload now — so a forgery is a
/// mutation of the PROOF, which is what [`cert_verify_forging`] does.
fn cert_verify(run: &RealisticRun, label: &'static str) -> bool {
    let l: &'static [u8] = Box::leak(label.to_string().into_boxed_str()).as_bytes();
    let spec =
        crate::resident::mlp::sound::silu_spec_of(&run.silu, run.out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let mut vt = Transcript::new(l);
    verify_model_sound(
        &run.pcs, &run.out.x0_c, run.x0_frac, &run.out.w_unemb_c, run.out.tok(), &run.out.committed, &run.out.caps, run.out.adims, run.out.ldims, run.out.hdims, run.out.logits_value,
        &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg)
}

/// [`cert_verify`] with ONE element of ONE row-scale vector DOUBLED inside
/// the proof, and put back afterwards.
///
/// Doubling is the forgery the certificate exists to stop and that nothing
/// else in the stack catches: the result is still a perfectly good positive
/// dyadic, still passes `row_scales_are_positive_dyadics`, is still absorbed
/// by both parties — and is simply not the reciprocal square root.
///
/// The mutation is done IN PLACE and undone because `ModelSoundProof` is not
/// `Clone` (it owns Ligero prover states) — the idiom
/// `resident::model::train_sound`'s tamper sweep already uses.
fn cert_verify_forging(
    run: &mut RealisticRun,
    label: &'static str,
    pick: fn(&mut ModelSoundProof) -> &mut B,
) -> bool {
    let saved = *pick(&mut run.out.proof);
    *pick(&mut run.out.proof) = saved * B::from(2u64);
    let accepted = cert_verify(run, label);
    *pick(&mut run.out.proof) = saved;
    accepted
}

/// **§2.9 GATE 1 — THE CONTROL, and the proof that version 1 is LIVE.**
///
/// A whole-model run at `ZKML_ROWSCALE_CERT=1` proves and verifies, in
/// process AND through the standalone `verify_model_sound`, with a
/// certificate at all three sites. Without this every refusal below is
/// vacuous — a verifier that refuses everything passes every forgery gate.
///
/// It also pins the STRUCTURE: a certificate must be present at each of the
/// three sites, and the head must carry the batch that fuses its two
/// `x_final` claims (`COMMITTED_CAST_BUILD.md` §12.3's resolution). A
/// version-1 run missing any of them would still verify if the verifier had
/// been wired to shrug.
#[test]
fn an_honest_run_certifies_its_row_scales_at_all_three_sites() {
    let _v = crate::rowscale_certify::RowScaleCertOverride::on();
    let run = cert_run("rowscale-cert-control");
    assert!(run.out.verified, "an honest version-1 run must verify IN PROCESS");
    assert!(
        cert_verify(&run, "rowscale-cert-control"),
        "…and through the standalone verifier"
    );

    assert!(
        run.out.proof.head.rowscale_cert.is_some(),
        "the HEAD must carry a certificate — the site SOUNDNESS.md:829-834 \
         records as the one everyone forgets"
    );
    assert!(
        run.out.proof.head.x_final_batch.is_some(),
        "…and the batch that fuses its two x_final claims, or the certificate's \
         claim is left undischarged"
    );
    for (l, lp) in run.out.proof.layers.iter().enumerate() {
        assert!(lp.attn.n1_rowscale_cert.is_some(), "layer {l}: attention site");
        assert!(lp.mlp.mlp.xc_rowscale_cert.is_some(), "layer {l}: MLP site");
    }
}

/// **THE HARD-CODED-`x0_frac` TRAP, GATED.** `cert_verify` passed the
/// literal `4` where `verify_model_sound` wants the statement's own input
/// exponent. That is not a constant — it is a `RealisticCfg` knob and, in
/// production, `scale::leaf_frac` of the embedded input — and the identical
/// bug in `realistic_statement`'s caller made an auditor refuse an honest
/// proof at `x0_frac = 21`.
///
/// Harmless while every caller runs at the default, which is exactly what
/// makes it a trap: the next gate written at a different frac fails, and it
/// fails as "the certificate refuses an honest run" rather than as "the
/// harness lied about the statement". One run at 21 closes it.
#[test]
fn an_honest_run_certifies_its_row_scales_at_a_non_default_x0_frac() {
    let _v = crate::rowscale_certify::RowScaleCertOverride::on();
    let label = "rowscale-cert-x0frac21";
    let l: &'static [u8] = Box::leak(label.to_string().into_boxed_str()).as_bytes();
    let run = prove_realistic_cfg(
        l,
        1,
        RealisticCfg { r_frac: 12, x0_frac: 21, derive_scales: true, ..RealisticCfg::default() },
    );
    assert_ne!(run.x0_frac, 4, "the whole point of this gate is a NON-default frac");
    assert!(run.out.verified, "an honest version-1 run at x0_frac=21 must verify IN PROCESS");
    assert!(
        cert_verify(&run, label),
        "…and through the standalone verifier: a hard-coded x0_frac here makes the auditor \
         absorb the wrong exponent and REFUSE AN HONEST PROOF"
    );
}

/// **§2.9 GATE 2 — A PER-SITE FORGERY, at EACH of the three sites.**
///
/// Not one gate at the head, and not one at the attention:
/// `SOUNDNESS.md:829-834` records that `final_rf` had no screen at all for
/// months precisely because a single gate was pointed at one site.
///
/// The forgery is the one the certificate exists to stop and that NOTHING
/// else in the stack catches: a row scale that is a perfectly good positive
/// dyadic, passes `row_scales_are_positive_dyadics`, is absorbed into the
/// transcript by both parties, and is simply NOT the reciprocal square root
/// of the buffer. Halving one row's scale is exactly that. Before the
/// certificate both parties are wrong together and the chain closes.
///
/// Each arm asserts the CONTROL alongside it, because a verifier that
/// refuses the honest run too has proven nothing.
#[test]
fn a_row_scale_that_is_not_the_rsqrt_is_refused_at_every_site() {
    let _v = crate::rowscale_certify::RowScaleCertOverride::on();
    let mut run = cert_run("rowscale-cert-persite");
    assert!(
        cert_verify(&run, "rowscale-cert-persite"),
        "CONTROL: the honest run must verify, or the refusals below are vacuous"
    );

    // All three forgeries go IN THE PROOF since §2.7: the row scales are no
    // longer statement fields and no longer verifier arguments, so there is
    // nowhere else to put one. Each arm restores the vector before the next,
    // and the control above ran against the same unmutated proof.
    for (site, pick) in [
        // HEAD: `final_rf` — the site with no screen for months.
        ("head", (|p: &mut ModelSoundProof| &mut p.final_rf[0]) as fn(&mut ModelSoundProof) -> &mut B),
        ("attention", |p: &mut ModelSoundProof| &mut p.attn_r[0][0]),
        ("MLP", |p: &mut ModelSoundProof| &mut p.mlp_rf[0][0]),
    ] {
        assert!(
            !cert_verify_forging(&mut run, "rowscale-cert-persite", pick),
            "a {site} row scale that is not the rsqrt must be REFUSED"
        );
    }

    // …and the run is intact afterwards, or an arm that forgot to restore
    // would make every LATER arm pass for the wrong reason.
    assert!(
        cert_verify(&run, "rowscale-cert-persite"),
        "CONTROL (after): every forgery must have been undone"
    );
}

/// **THE MISMATCH ARMS.** Nothing in the wire carries the discharge choice,
/// so a proof whose SHAPE disagrees with the version the reader derived must
/// be refused in BOTH directions — otherwise a version-1 proof could be
/// re-verified as a version-0 one, which is the "wrong output still
/// VERIFIES" shape, and the certificate would be optional in practice.
#[test]
fn a_proof_whose_shape_disagrees_with_the_protocol_version_is_refused() {
    // A: a version-1 proof, read by a version-0 verifier.
    let run = {
        let _v = crate::rowscale_certify::RowScaleCertOverride::on();
        cert_run("rowscale-cert-mismatch")
    };
    assert!(
        !cert_verify(&run, "rowscale-cert-mismatch"),
        "a version-1 proof must NEVER be accepted by a version-0 verifier"
    );

    // B: a version-0 proof, read by a version-1 verifier.
    let run0 = prove_realistic_cfg(
        b"rowscale-cert-mismatch-0",
        1,
        RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
    );
    let _v = crate::rowscale_certify::RowScaleCertOverride::on();
    assert!(
        !cert_verify(&run0, "rowscale-cert-mismatch-0"),
        "a version-0 proof must not be accepted where the version demands a certificate"
    );
}

/// **THE TWO MEASUREMENTS behind `committed_cast_lean::W_BITS` and
/// `committed_alphabet_frac`.** `#[ignore]`d: it asserts nothing the suite
/// does not already assert, it PRINTS — run it when either constant is
/// questioned rather than re-deriving the numbers from the commit log.
///
/// Recorded at `RealisticCfg { r_frac: 12, derive_scales: true }`, L=2:
///
/// ```text
/// layer 0 attn.n1_wide: max|w| 2^33.77  revealed_frac 9
/// layer 0 mlp.normed:   max|w| 2^31.77  revealed_frac 7   (op_frac 23)
/// layer 1 attn.n1_wide: max|w| 2^17.77  revealed_frac 4
/// layer 1 mlp.normed:   max|w| 2^33.77  revealed_frac 9   (op_frac 25)
/// ```
///
/// `max|w| = 2^33.77` against `W_BITS`'s `2^47` is 13.2 bits of headroom
/// (it was 15.2 while `W_BITS` was 50), and
/// `revealed_frac ∈ [4, 9]` is what the committed arm used to derive as 0.
#[test]
#[ignore = "a PRINT, not an assertion: the measurements behind W_BITS and committed_alphabet_frac"]
fn probe_widest_honest_w() {
    let run = prove_realistic_cfg(
        b"probe-w",
        2,
        RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
    );
    assert!(run.out.verified);
    for (l, lp) in run.out.proof.layers.iter().enumerate() {
        let m = |c: &crate::resident::reduce::CastReduceProof<crate::fp8::Fp8>| {
            c.cast.revealed.iter().map(|(_, m, _)| *m).max().unwrap_or(0)
        };
        let n1 = m(&lp.attn.n1_cast);
        println!(
            "layer {l} attn.n1_wide: n={} max|w|={n1} (2^{:.2}) revealed_frac={}",
            lp.attn.n1_cast.cast.revealed.len(),
            (n1.max(1) as f64).log2(),
            revealed_frac(&lp.attn.n1_cast).get()
        );
        for (h, k) in lp.attn.kv.iter().enumerate() {
            println!("layer {l} kv{h}.v_cast: revealed_frac={}", revealed_frac(&k.v_cast).get());
        }
        println!(
            "layer {l} mlp.h_cast: revealed_frac={} h_frac={}",
            revealed_frac(&lp.mlp.mlp.h_cast).get(),
            lp.mlp.mlp.h_frac
        );
        if let Some(nc) = &lp.mlp.mlp.normed_cast {
            let v = m(nc);
            println!(
                "layer {l} mlp.normed:   op_frac {} n={} max|w|={v} (2^{:.2}) revealed_frac={}",
                lp.mlp.mlp.normed_op_frac,
                nc.cast.revealed.len(),
                (v.max(1) as f64).log2(),
                revealed_frac(nc).get()
            );
        }
    }
}

/// **§2.7's ARITY PINS, EXECUTED — the replacement for
/// `sound_inference::shape_ok_rejects_a_short_row_scale`.**
///
/// `shape_ok` used to refuse `final_rf.len() != 1 << n_s_vars` and the two
/// per-layer equivalents. `BREAK3_RIDERS.md` §2.7 moved the three vectors to
/// `ModelSoundProof`, so those clauses have nothing left to measure and the
/// pins live at the three sites that CONSUME the vectors:
///
///   * head — `resident::head::sound::verify_resident_head_sound`'s `rf.len() != s`;
///   * attention and MLP — `resident::reduce::verify_rowscale_reduce`'s
///     `scale.len() != 1 << n_row_vars`;
///   * the per-layer COUNT — `verify_model_sound_views` against `views.len()`.
///
/// This gate is strictly stronger than the one it replaces: that one asserted
/// a PREDICATE said no, this one asserts the whole-model verifier REFUSES the
/// proof. Each arm is mutated in place and restored, with a control on either
/// side, because a vacuous refusal (a verifier that refuses everything) would
/// pass all four arms.
#[test]
fn a_short_row_scale_vector_in_the_proof_is_refused() {
    let mut run = prove_realistic_nl(b"rowscale-arity", 1);
    let label = "rowscale-arity";
    assert!(cert_verify(&run, label), "CONTROL: the honest run verifies");

    type Pick = fn(&mut ModelSoundProof) -> &mut Vec<B>;
    let sites: [(&str, Pick); 3] = [
        ("head final_rf", |p| &mut p.final_rf),
        ("attention attn_r[0]", |p| &mut p.attn_r[0]),
        ("MLP mlp_rf[0]", |p| &mut p.mlp_rf[0]),
    ];
    for (site, pick) in sites {
        let saved = pick(&mut run.out.proof).clone();
        pick(&mut run.out.proof).pop();
        let accepted = cert_verify(&run, label);
        *pick(&mut run.out.proof) = saved;
        assert!(!accepted, "a SHORT {site} must be refused");
    }

    // …and the per-layer COUNT, which is the clause `verify_model_sound_views`
    // owns rather than a consuming site. One layer's worth of row scales
    // dropped from a one-layer proof leaves an EMPTY list, so this also covers
    // the "no row scales at all" file.
    for (site, drop) in [
        ("attn_r", (|p: &mut ModelSoundProof| p.attn_r.pop()) as fn(&mut ModelSoundProof) -> Option<Vec<B>>),
        ("mlp_rf", |p: &mut ModelSoundProof| p.mlp_rf.pop()),
    ] {
        let saved = drop(&mut run.out.proof).expect("one layer");
        let accepted = cert_verify(&run, label);
        if site == "attn_r" { run.out.proof.attn_r.push(saved) } else { run.out.proof.mlp_rf.push(saved) }
        assert!(!accepted, "a proof with fewer {site} vectors than layers must be refused");
    }

    assert!(cert_verify(&run, label), "CONTROL (after): every mutation was undone");
}

/// The knob's own contract, and the one property the whole estate rests on:
/// **version 0 is what ships today.** Every fixture in the tree runs at
/// version 0 with an identity or hand-built row scale, and none of them may
/// notice that the certificate exists.
#[test]
fn the_certificate_knob_defaults_off() {
    assert_eq!(
        crate::rowscale_certify::rowscale_cert_version(),
        0,
        "the suite must run with ZKML_ROWSCALE_CERT off"
    );
    let run = prove_realistic_nl(b"rowscale-cert-off", 1);
    assert!(run.out.verified);
    assert!(run.out.proof.head.rowscale_cert.is_none());
    assert!(run.out.proof.head.x_final_batch.is_none());
    for lp in &run.out.proof.layers {
        assert!(lp.attn.n1_rowscale_cert.is_none());
        assert!(lp.mlp.mlp.xc_rowscale_cert.is_none());
    }
}


// =======================================================================
// RED TEAM, ROUND 14 (share-v4) — THE COMMITTED CAST AT MODEL SCOPE.
//
// `COMMITTED_CAST_BUILD.md` §11.2 describes the increment as wiring "two
// sites". The DISPATCH, however, is in the shared `cast_reduce_scaled` /
// `verify_cast_reduce_scaled` pair and its gate is
// `(T::COMMITTED_CAST_CAPABLE, version, n_vars, target_frac)` — no site
// identity anywhere in it. So at version 1 EVERY `Fp8` cast that routes
// through that pair and clears the size gate flips, not two of them.
//
// Nothing in `resident::reduce::ccast_tests` can see that: every gate there
// drives ONE cast in isolation. This is the whole-model arm.
// =======================================================================

/// **EXPOSURE 3, CLOSED — an honest whole-model run VERIFIES at committed
/// cast version 1, and only the two phase-1 sites take the committed arm.**
///
/// Two defects, one test.
///
/// SITE-BLINDNESS. `committed_cast_discharge` keyed on
/// `(T::COMMITTED_CAST_CAPABLE, version, n_vars, target_frac)` and NOTHING
/// tells `attn.n1_wide` from `attn.q_roped` in that tuple, so at version 1
/// every `Fp8` cast flipped, not the two §11.2 names. Closed by
/// `resident::reduce::CastSite`, a call-site constant on both sides.
///
/// THE LEDGER. `validate_exponent_rows` derives half the exponent chain by
/// RECOMPUTING off `CastReduceProof::cast.revealed`, and the committed arm
/// sets `revealed: Vec::new()`, so `revealed_frac` came back 0 for a buffer
/// whose honest value is 4–9 (MEASURED, this fixture: 9 and 4 at
/// `attn.n1_wide`, 7 and 9 at `mlp.normed`). Closed by
/// `resident::model::sound::committed_alphabet_frac` — the FORMAT's finest
/// grid, `-K_MIN = 9`, a public constant both sides take when the reveal is
/// absent. Read its doc: the row goes from "the buffer's own grid" to "an
/// upper bound on it", which is the direction this dataflow already takes
/// and already documents at `rope_out_frac`.
#[test]
fn exposure_3_the_committed_cast_and_the_exponent_ledger_do_not_compose() {
    // `on(0)` admits every size, which is what a real 2^23 site would do
    // anyway; the fixture is small.
    let _o = zkml_reduction::cast::CommittedCastOverride::on(0);
    // `r_frac = 12` is what puts `n1_frac = x_frac + r_frac` above
    // `COMMITTED_CAST_FRAC_MIN = 10`; the default fixture's fracs are below
    // the gate and the dispatch would never fire.
    let run = prove_realistic_cfg(
        b"ccast-whole-model",
        2,
        RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
    );

    // THE DISPATCH FIRED, at the two phase-1 sites and at NO others. A count
    // is not enough: name every `Fp8` cast in the layer and assert the arm.
    let mut committed = 0usize;
    for lp in &run.out.proof.layers {
        assert!(lp.attn.n1_cast.committed.is_some(), "B11 attn.n1_wide is phase-1");
        committed += 1;
        // B3 `mlp.normed` is NOT eligible — see the note at its call site:
        // the `mlp.normed_op` ledger row recomputes `scale::operand_frac` off
        // the reveal's widest MAGNITUDE, which no public constant bounds.
        if let Some(nc) = &lp.mlp.mlp.normed_cast {
            assert!(nc.committed.is_none(), "B3 mlp.normed is blocked on `mlp.normed_op`");
        }
        // ISSUE #37: these three were `committed.is_none()` here until
        // `COMMITTED_CAST_MIN_VARS` went 23 -> 18 and their call sites were
        // tagged `CastSite::CommittedEligible`. They now take the committed
        // arm, and the `run.out.verified` assertion at the end of this test
        // is the completeness evidence that an honest whole-model run still
        // passes with all four fp8 attention casts committed.
        for h in &lp.attn.heads {
            assert!(h.q_cast.committed.is_some(), "attn.q_roped is phase-1 since #37");
        }
        for k in &lp.attn.kv {
            assert!(k.k_cast.committed.is_some(), "attn.k_roped is phase-1 since #37");
            assert!(k.v_cast.committed.is_some(), "attn.v_pre is phase-1 since #37");
        }
        assert!(lp.mlp.mlp.h_cast.committed.is_none(), "mlp.h is NOT phase-1");
        assert!(lp.mlp.x3_cast.committed.is_none(), "layer.x3 is NOT phase-1");
        assert!(lp.mlp.out_cast.committed.is_none(), "mlp.out is NOT phase-1");
        assert!(lp.attn.x2_cast.committed.is_none(), "attn.x2 is NOT phase-1");
        assert!(lp.mlp.mlp.cast.committed.is_none(), "mlp.xc is NOT phase-1");
    }
    assert_eq!(committed, run.out.proof.layers.len(), "every layer must exercise B11");

    // THE MECHANISM. The reveal is empty and the ledger reads the format
    // constant, not 0 and not a declaration.
    let n1 = &run.out.proof.layers[0].attn.n1_cast;
    assert!(n1.cast.revealed.is_empty(), "the committed arm reveals nothing — that is its point");
    assert_eq!(
        revealed_frac(n1).get(),
        zkml_reduction::resident::model::sound::committed_alphabet_frac().get(),
        "the ledger reads the FORMAT's finest grid where the reveal is absent"
    );
    assert_eq!(
        revealed_frac(n1).get(),
        9,
        "…and that is `-K_MIN`, the fp8 subnormal shelf"
    );

    // THE OUTCOME.
    assert!(run.out.verified, "an honest whole-model run must VERIFY at version 1");
}

/// **THE BF16 ARM REACHES A WHOLE-MODEL PROOF** — `ZKML_COMMITTED_BF16=1`
/// over `ZKML_COMMITTED_CAST=1`, both arms of the knob on one fixture.
///
/// The four sites `docs/findings/functional-extraction.md` §1 enumerates
/// switch TOGETHER: `attn.x2`, `layer.x3` and `mlp.out` carry Design L over
/// the bf16 grid and reveal nothing, `mlp.xc` — the identity cast — is
/// SKIPPED and carries nothing at all. The exponent ledger's six bf16 rows
/// read format BOUNDS (`committed_cast_lean::bf16_alphabet_frac`) and the
/// `layer.x3` row becomes `declared == analytic`; the run must VERIFY through
/// them, which is the completeness evidence for the whole substitution.
///
/// **THE MODEL DOES NOT MOVE.** Every bound is spent in mantissa bits — a
/// field element carries the exact rational, `rounding_ok` reads the real
/// value, and `rmsnorm_row_scales` derives the row scales from the DECODED
/// reals — so `logits_value` is bit-identical across the knob. The gap the
/// bounds open is MEASURED per layer and printed, never assumed away.
#[test]
fn the_bf16_arm_verifies_a_whole_model_proof() {
    use zkml_reduction::cast::{CommittedBf16Override, CommittedCastOverride};
    use zkml_reduction::proof_wire::ProofWire;
    // `on(0)` admits every size — what a real 2^23 site does anyway. A/B
    // equality across two proofs, so neither hides (see
    // `the_committed_h_arm_verifies_a_whole_model_proof`).
    let _oc = CommittedCastOverride::on(0);
    let run = |on: bool| {
        let _ob = CommittedBf16Override::on(on);
        blocked_realistic_outcome(b"bf16-whole-model")
    };
    let off = run(false);
    let on = run(true);

    // THE ARM FIRED at all four sites, every layer, and the reveal is gone.
    for lp in &on.proof.layers {
        assert!(lp.attn.x2_cast.committed.is_some(), "attn.x2 must take Design L over bf16");
        assert!(lp.attn.x2_cast.cast.revealed.is_empty(), "…and publish nothing");
        assert!(lp.mlp.x3_cast.committed.is_some(), "layer.x3 must take Design L over bf16");
        assert!(lp.mlp.x3_cast.cast.revealed.is_empty());
        assert!(lp.mlp.out_cast.committed.is_some(), "mlp.out must take Design L over bf16");
        assert!(lp.mlp.out_cast.cast.revealed.is_empty());
        assert!(lp.mlp.mlp.cast.is_skipped(), "mlp.xc — the identity cast — must be SKIPPED");
    }
    for lp in &off.proof.layers {
        assert!(lp.attn.x2_cast.committed.is_none() && !lp.attn.x2_cast.cast.revealed.is_empty());
        assert!(!lp.mlp.mlp.cast.cast.revealed.is_empty(), "the version-1 arm still publishes xc");
    }

    // THE OUTCOME: the whole chain AND `validate_exponents`' bound rows.
    assert!(off.verified, "the version-1 arm must still verify");
    assert!(on.verified, "THE BAR: a whole-model proof with the four bf16 sites committed");

    // THE MODEL DOES NOT MOVE — asserted on the LOGITS THEMSELVES. `logits_value`
    // is their MLE at a transcript-derived point, and the exponent ledger the
    // transcript absorbs first carries the bound rows (`xc`, `x3`, `x`), so the
    // point moves with the arm even when the logits do not (MEASURED below:
    // logits equal, point moved).
    assert_eq!(
        on.logits, off.logits,
        "the bf16 arm must not move the model — every bound is a wider mantissa for the \
         same real value, not a different forward"
    );
    eprintln!(
        "[BF16-LOGITS] {} logits bit-identical across the knob; challenge point {}",
        on.logits.len(),
        if on.logits_point == off.logits_point { "unchanged" } else { "MOVED (ledger absorb)" }
    );

    // THE GAP, MEASURED: what each bound over-declares against the reveal
    // arm's exact read, per layer — the mantissa bits the arm spends.
    for (l, (a, b)) in on.caps.iter().zip(&off.caps).enumerate() {
        assert!(a.mlp.xc_frac >= b.mlp.xc_frac, "layer {l}: the bound must BOUND");
        assert!(a.x3_frac >= b.x3_frac, "layer {l}: no tightening on the committed arm");
        eprintln!(
            "[BF16-FRAC] layer {l}: xc {} -> {} | x3 {} -> {} | out_c target {} | next x {} -> {}",
            b.mlp.xc_frac,
            a.mlp.xc_frac,
            b.x3_frac,
            a.x3_frac,
            a.out_frac,
            b.x3_frac.min(21),
            a.x3_frac.min(21),
        );
    }

    // THE BYTES, both arms, same fixture — a census line, not a claim.
    let bytes = |o: &ModelSoundOutcome| {
        let mut w = Vec::new();
        o.proof.put(&mut w);
        w.len()
    };
    eprintln!(
        "[BF16-WIRE] whole proof: version-1 arm {} B, bf16 arm {} B ({} layers, S x d_model = {} per site)",
        bytes(&off),
        bytes(&on),
        on.proof.layers.len(),
        1usize << (blocked_realistic_dims().n_s_vars + blocked_realistic_dims().n_model_vars),
    );
}

/// [`cert_verify`] at ANY layer count: it builds one SiLU spec per layer
/// where `cert_verify` hard-codes `caps[0]`, so a two-layer fixture reaches
/// the verifier instead of tripping `silu_specs.len() != views.len()`.
fn multilayer_verify(run: &RealisticRun, label: &'static str) -> bool {
    let l: &'static [u8] = Box::leak(label.to_string().into_boxed_str()).as_bytes();
    let fns: Vec<_> = run
        .out
        .caps
        .iter()
        .map(|c| crate::resident::mlp::sound::silu_spec_of(&run.silu, c.mlp.silu_index_spec()))
        .collect();
    let specs: Vec<&dyn Fn(B) -> B> = fns.iter().map(|f| f as &dyn Fn(B) -> B).collect();
    let mut vt = Transcript::new(l);
    verify_model_sound(
        &run.pcs, &run.out.x0_c, run.x0_frac, &run.out.w_unemb_c, run.out.tok(),
        &run.out.committed, &run.out.caps, run.out.adims, run.out.ldims, run.out.hdims,
        run.out.logits_value, &mut vt, &run.out.proof, &specs, &run.leaves, &run.rope_cfg,
    )
}

/// **THE COMMITTED ARM'S SCREEN IS THE PLAINTEXT ARM'S SCREEN** — gate (6)
/// of the range argument, and the measurement `ROW_SCALE_MAG_BITS` is derived
/// from.
///
/// Sweeps every honest row-scale vector of five fixtures through BOTH
/// screens: `resident::attn::sound::row_scales_are_positive_dyadics` (the
/// O(2ⁿ) plaintext read) and the committed arm's
/// `committed_rowscale::range_witness` (which is what the fraction-tree
/// lookup enforces, and which PANICS on anything the table cannot hold). On
/// honest data the two must agree — and they do.
///
/// **Where they differ, and why that is safe.** The committed arm is
/// STRICTLY STRICTER, in exactly two ways, both stated rather than implied:
///
/// * **Magnitude.** The plaintext screen caps at `scale::LEAF_MAG_MAX = 52`
///   bits; the committed arm caps at `ROW_SCALE_MAG_BITS = 20`, because the
///   lookup table is `2^(B−1)` entries and `2^51` is not a table. The honest
///   maximum is `t + 1 + ⌈log2(row-RMS spread)⌉` bits (see that constant's
///   doc), MEASURED at 13 bits here, so 20 is 7 binades of head-room. A
///   prover that would exceed it cannot silently fall back to a weaker proof:
///   `range_witness` panics with the value.
/// * **Parity.** The plaintext screen allows an even mantissa at the shared
///   `leaf_frac` (only the MINIMUM trailing-zero count over the vector is
///   forced to 0); the committed arm requires EVERY mantissa odd. That is
///   what pins the DECLARED `rowscale_fracs` to the true `leaf_frac`, which
///   the plaintext arm got for free by deriving it. The one rule in this tree
///   that does not force `| 1` is `certified_row_scale_rule`, reachable only
///   at `ZKML_ROWSCALE_CERT >= 1` — which `committed_rowscale_on` already
///   refuses together with this arm, by name.
#[test]
fn the_committed_row_scale_range_admits_exactly_the_plaintext_screen() {
    use zkml_reduction::committed_rowscale::{self as crs, CommittedRowscaleOverride};
    let cfg = || RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() };
    let mut worst_bits = 0u32;
    for (tag, dims) in [
        ("L1-small", InferenceDims { n_layers: 1, ..realistic_dims() }),
        ("L2-small", InferenceDims { n_layers: 2, ..realistic_dims() }),
        ("L1-blocked", InferenceDims { n_layers: 1, ..blocked_realistic_dims() }),
        ("L3-blocked", InferenceDims { n_layers: 3, ..blocked_realistic_dims() }),
        (
            "L1-s64-d128",
            InferenceDims {
                n_layers: 1,
                n_s_vars: 6,
                n_model_vars: 7,
                n_ff_vars: 8,
                n_dim_vars: 6,
                n_q_heads: 2,
                n_kv_heads: 1,
                n_vocab_vars: 7,
            },
        ),
    ] {
        // PLAINTEXT arm, so the vectors are on the proof and both screens have
        // something to read. The committed arm commits these very vectors.
        let _o = CommittedRowscaleOverride::on(false);
        let run = prove_realistic_dims(b"crs-range-sweep", dims, cfg());
        let p = &run.out.proof;
        let mut slots: Vec<&[B]> = vec![&p.final_rf[..]];
        for l in 0..p.attn_r.len() {
            slots.push(&p.attn_r[l][..]);
            slots.push(&p.mlp_rf[l][..]);
        }
        let mut report = Vec::new();
        for (i, v) in slots.iter().enumerate() {
            // (a) THE PLAINTEXT SCREEN.
            assert!(
                crate::resident::attn::sound::row_scales_are_positive_dyadics(v),
                "{tag} slot {i}: the honest vector must pass the plaintext screen"
            );
            // (b) THE COMMITTED SCREEN, on the same vector. `concat_message`
            //     is the mantissa column; `range_witness` is what the lookup
            //     enforces, and it panics on anything the table cannot hold.
            let n_row = v.len().trailing_zeros() as usize;
            let (col, fracs) =
                crs::concat_message(v, &[v.to_vec()], &[v.to_vec()], n_row, 0)
                    .expect("well-shaped");
            let _w = crs::range_witness(&col);
            // …and the numbers `ROW_SCALE_MAG_BITS` is derived from.
            let k = fracs[0];
            let ms: Vec<u64> = v
                .iter()
                .map(|&x| {
                    crate::wide::decompose_exact_dyadic::<B>(x, k, 62).expect("dyadic").1
                })
                .collect();
            let (mn, mx) = (ms.iter().min().copied().unwrap(), ms.iter().max().copied().unwrap());
            assert!(ms.iter().all(|m| m % 2 == 1), "{tag} slot {i}: honest mantissas are odd");
            assert!(
                mx < 1u64 << crs::ROW_SCALE_MAG_BITS,
                "{tag} slot {i}: mantissa {mx} is over the public bound"
            );
            worst_bits = worst_bits.max(64 - mx.leading_zeros());
            report.push(format!("s{i} k={k} [{mn},{mx}]"));
        }
        eprintln!("[CRS-RANGE] {tag}: {}", report.join(" "));
    }
    eprintln!(
        "[CRS-RANGE] widest honest mantissa over every CPU fixture: {worst_bits} bits \
         against ROW_SCALE_MAG_BITS = {} — {} binades of head-room. OWED to the box: the \
         real-checkpoint row-RMS spread at L=16 seq 4096 has never been read out.",
        crs::ROW_SCALE_MAG_BITS,
        crs::ROW_SCALE_MAG_BITS - worst_bits
    );
    assert!(worst_bits < crs::ROW_SCALE_MAG_BITS, "the bound must have head-room, not equality");
}

/// **GATE (8): WHAT THE RANGE TREE COSTS**, at the reference-shaped gate
/// fixture (`S = 64`, `d_model = 128`, `L = 1`), RELEASE, min of 3 — and with
/// the denominators, because a delta without one is not a number.
///
/// The tree is measured ON ITS OWN (commit → tree → tie → one opening) rather
/// than by differencing two whole-model runs, because at this shape it is a
/// per-proof CONSTANT dominated by its table side: the witness is
/// `2^(n_s_vars + n_slot_vars)` = `2^8` leaves and the table is `2^19`, so
/// 99.95 % of the tree's work is independent of the model. At the REFERENCE
/// shape (`2L+1 = 33` slots × 4096 rows = 135 168 entries → `n_vars = 18`) the
/// witness side grows by `2^10` and the table side does not move at all.
#[test]
fn what_the_row_scale_range_tree_costs_at_the_gate_fixture() {
    use zkml_reduction::committed_rowscale as crs;
    use zkml_reduction::hash_pcs::MultilinearPcsExt;
    use zkml_reduction::proof_wire::ProofWire;
    // S = 64 rows, 2L+1 = 3 slots -> n_slot_vars = 2, no hiding -> n_vars = 8.
    let nv = 6 + crs::n_slot_vars(1);
    let col: Vec<B> = (0..1usize << nv).map(|i| B::from(2 * (i as u64 % 3072) + 1)).collect();
    let w = crs::range_witness(&col);
    let pcs = LigeroPcs::shipped();
    let (st, c) = commit_evals(&pcs, &col, nv, false);
    let fracs = vec![0u32; crs::n_slots(1)];

    let once = || {
        let mut pt = Transcript::new(b"crs-range-cost");
        let t0 = std::time::Instant::now();
        let table = crs::range_table();
        let (ftree, zeta, ()) = crate::logup_ftree::prove_ftree_virtual_with(
            &w,
            &table,
            &pcs,
            &mut pt,
            crate::logup_ftree::FTreeGpu::DEFAULT,
            false,
            |t, _| {
                t.absorb_bytes(crs::ROWSCALE_RANGE_TAG);
                t.absorb_u64s(&[crs::ROW_SCALE_MAG_BITS as u64]);
            },
            |_, _| (),
        )
        .expect("the honest column is in range");
        let prove = t0.elapsed().as_secs_f64();
        let (_, open) = pcs.open_ext(&st, &zeta, &mut pt);

        let mut vt = Transcript::new(b"crs-range-cost");
        let sink: std::cell::RefCell<Vec<crate::matmul::EvalClaim<E>>> =
            std::cell::RefCell::new(Vec::new());
        let rs = crs::RowScaleRef {
            c: &c,
            fracs: &fracs,
            n_row_vars: 6,
            n_slot_vars: crs::n_slot_vars(1),
            n_pad_vars: 0,
            slot: crs::SLOT_FINAL,
            sink: &sink,
        };
        let t1 = std::time::Instant::now();
        assert!(crs::verify_rowscale_range(&pcs, &rs, &mut vt, &ftree), "the tree must verify");
        let verify = t1.elapsed().as_secs_f64();
        let claim = sink.borrow()[0].clone();
        assert!(
            pcs.verify_ext(&c, &claim.point, claim.value, &open, nv, &mut vt),
            "…and the tie must open against the committed column"
        );
        let mut buf = Vec::new();
        ftree.put(&mut buf);
        (prove, verify, buf.len())
    };
    let (mut p, mut v, mut b) = (f64::MAX, f64::MAX, 0usize);
    for _ in 0..3 {
        let (pp, vv, bb) = once();
        p = p.min(pp);
        v = v.min(vv);
        b = bb;
    }
    eprintln!(
        "[CRS-TREE] gate fixture S=64 d_model=128 L=1: witness 2^{nv} leaves, table 2^{} \
         ({} entries). PROVE {p:.4} s, VERIFY {v:.4} s, WIRE {b} B. The verifier's table \
         side is O(n_t) — `identity_mle`, {} field ops — not O(2^n_t), and `absorb_table` \
         binds the tag and B rather than {} values. REFERENCE shape for comparison: \
         2L+1 = 33 slots x 4096 rows = 135 168 entries -> n_vars 18, table unchanged.",
        crs::range_table_vars(),
        1usize << crs::range_table_vars(),
        crs::range_table_vars(),
        1usize << crs::range_table_vars(),
    );
}

/// The range argument, END TO END and on its own: commit a column, prove the
/// tree over a (possibly different) column, discharge the tie by ONE opening,
/// verify.
///
/// `committed` is what the prover commits; `in_tree` is what it runs the
/// lookup over. `None` = the prover could not build the argument at all (the
/// honest-prover half of a refusal); `Some(false)` = the verifier refused it.
fn range_arm_roundtrip(committed: &[B], in_tree: &[E]) -> Option<bool> {
    use zkml_reduction::committed_rowscale as crs;
    use zkml_reduction::hash_pcs::MultilinearPcsExt;
    let nv = committed.len().trailing_zeros() as usize;
    let pcs = LigeroPcs::shipped();
    let (st, c) = commit_evals(&pcs, committed, nv, false);

    let mut pt = Transcript::new(b"crs-range-unit");
    pcs.absorb_commitment_root(&c, &mut pt);
    let table = crs::range_table();
    let (ftree, zeta, ()) = crate::logup_ftree::prove_ftree_virtual_with(
        in_tree,
        &table,
        &pcs,
        &mut pt,
        crate::logup_ftree::FTreeGpu::OFF,
        false,
        |t, _| {
            t.absorb_bytes(crs::ROWSCALE_RANGE_TAG);
            t.absorb_u64s(&[crs::ROW_SCALE_MAG_BITS as u64]);
        },
        |_, _| (),
    )?;
    let w_at = zkml_reduction::sumcheck_ext::eval_ext_mle(in_tree, &zeta);
    let (_, open) = pcs.open_ext(&st, &zeta, &mut pt);

    let mut vt = Transcript::new(b"crs-range-unit");
    pcs.absorb_commitment_root(&c, &mut vt);
    let sink: std::cell::RefCell<Vec<crate::matmul::EvalClaim<E>>> =
        std::cell::RefCell::new(Vec::new());
    let fracs = vec![0u32; crs::n_slots(1)];
    let rs = crs::RowScaleRef {
        c: &c,
        fracs: &fracs,
        n_row_vars: nv,
        n_slot_vars: 0,
        n_pad_vars: 0,
        slot: crs::SLOT_FINAL,
        sink: &sink,
    };
    if !crs::verify_rowscale_range(&pcs, &rs, &mut vt, &ftree) {
        return Some(false);
    }
    let claim = sink.borrow()[0].clone();
    // The tie the verifier DERIVED must be the committed column's own value.
    let _ = w_at;
    Some(pcs.verify_ext(&c, &claim.point, claim.value, &open, nv, &mut vt))
}

/// **THE FORGERIES THE v18-v20 REGRESSION NAMED, NOW REFUSED.** A committed
/// zero, a negative, an even mantissa and an over-bound mantissa — each shown
/// refused on BOTH halves: the honest prover cannot build the lookup over the
/// bad column, and a prover that runs the lookup over a DIFFERENT (honest)
/// column fails the one opening that ties the tree's witness to the
/// commitment.
#[test]
fn a_committed_row_scale_outside_the_range_is_refused() {
    use zkml_reduction::committed_rowscale as crs;
    let n = 4usize; // 16 entries
    let honest: Vec<B> = (0..1usize << n).map(|i| B::from(2 * (i as u64 % 97) + 1)).collect();
    let honest_w = crs::range_witness(&honest);

    // CONTROL: the honest column, proved over itself, verifies.
    assert_eq!(
        range_arm_roundtrip(&honest, &honest_w),
        Some(true),
        "CONTROL: an honest odd, positive, bounded column verifies"
    );

    let inv2 = crate::wide::pow2::<B>(-1);
    let lift = zkml_reduction::resident::reduce::lift;
    // `(u−1)/2` for an ARBITRARY field element — the map the tie enforces,
    // applied to values `range_witness` would refuse outright.
    let wmap = |col: &[B]| -> Vec<E> {
        col.iter().map(|&u| lift((u - B::from(1u64)) * inv2)).collect()
    };
    for (what, bad) in [
        // (2) A ZERO — the forgery the regression named. It deletes one
        //     token row's normalization.
        ("zero", B::from(0u64)),
        // (3) NEGATIVE: `−1` is `p−1`, whose centered magnitude is enormous.
        ("negative", -B::from(3u64)),
        // (4) EVEN: an honest VALUE, but at a declared frac one too large —
        //     the declared-`leaf_frac` inflation the oddness clause pins.
        ("even", B::from(6u64)),
        // (5) OVER THE BOUND.
        ("over-bound", B::from(1u64 << crs::ROW_SCALE_MAG_BITS)),
    ] {
        let mut col = honest.clone();
        col[5] = bad;
        // (i) THE PROVER CANNOT. No multiplicity exists for an out-of-table
        //     witness value, so the argument does not get built.
        assert_eq!(
            range_arm_roundtrip(&col, &wmap(&col)),
            None,
            "{what}: the honest prover must be unable to look it up"
        );
        // (ii) …AND RUNNING THE TREE OVER THE HONEST COLUMN INSTEAD is
        //      refused by the opening: the tie `ũ(ζ) = 2·w(ζ)+1` is a claim
        //      about the COMMITTED column, and that is not the column the
        //      tree saw.
        assert_eq!(
            range_arm_roundtrip(&col, &honest_w),
            Some(false),
            "{what}: a tree over a different column must fail the tie"
        );
    }
}

/// **THE COMMITTED ROW-SCALE ARM, WHOLE MODEL** — `ZKML_COMMITTED_ROWSCALE=1`,
/// `zkml_reduction::committed_rowscale`.
///
/// The bar: a whole-model proof whose `(2L+1)·S` RMSNorm row scales are NOT
/// on the wire proves, verifies, and computes the same model. That is
/// channel (a) of `docs/findings/private-prompt.md` closed — the one prompt
/// channel no flag in this tree touched, MEASURED surviving all six
/// committed arms and `ZKML_HIDE=x0,weights`.
///
/// A/B on ONE fixture, so the wire line below is a trade and not a claim.
#[test]
fn the_committed_rowscale_arm_verifies_a_whole_model_proof() {
    use zkml_reduction::committed_rowscale::{self as crs, CommittedRowscaleOverride};
    use zkml_reduction::proof_wire::ProofWire;
    let cfg = || RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() };
    let mut off = {
        let _o = CommittedRowscaleOverride::on(false);
        prove_realistic_cfg(b"crs-whole-model", 1, cfg())
    };
    let mut on = {
        let _o = CommittedRowscaleOverride::on(true);
        prove_realistic_cfg(b"crs-whole-model", 1, cfg())
    };
    let n_layers = on.out.proof.layers.len();

    // ---- (1) THE ARM FIRED, and the PLAINTEXT IS GONE ------------------
    let p = &on.out.proof;
    assert!(p.final_rf.is_empty(), "final_rf must leave the wire");
    assert!(p.attn_r.iter().all(|v| v.is_empty()), "every attn_r must leave the wire");
    assert!(p.mlp_rf.iter().all(|v| v.is_empty()), "every mlp_rf must leave the wire");
    assert_eq!(p.attn_r.len(), n_layers, "…while keeping the per-layer arity");
    assert!(p.rowscale_root.is_some() && p.rowscale_batch.is_some());
    assert!(p.rowscale_open.is_some(), "one opening discharges the whole model");
    assert_eq!(p.rowscale_fracs.len(), crs::n_slots(n_layers), "one declared frac per slot");
    assert!(p.head.rowscale_out.is_some(), "the argmax claim's own row scale is declared");
    // …and the CONTROL: the plaintext arm still publishes all three.
    let q = &off.out.proof;
    assert!(!q.final_rf.is_empty() && q.attn_r.iter().all(|v| !v.is_empty()));
    assert!(q.rowscale_root.is_none() && q.rowscale_open.is_none());
    assert!(q.rowscale_fracs.is_empty() && q.head.rowscale_out.is_none());

    // ---- (2) IT VERIFIES, in process and through `verify_model_sound` ---
    assert!(off.out.verified, "CONTROL: the plaintext arm still verifies");
    assert!(on.out.verified, "THE BAR: a whole-model proof with the row scales COMMITTED");
    {
        let _o = CommittedRowscaleOverride::on(false);
        assert!(multilayer_verify(&off, "crs-whole-model"), "CONTROL");
    }
    {
        let _o = CommittedRowscaleOverride::on(true);
        assert!(multilayer_verify(&on, "crs-whole-model"), "the committed arm verifies standalone");
    }

    // ---- (3) THE MODEL DOES NOT MOVE -----------------------------------
    assert_eq!(
        on.out.logits, off.out.logits,
        "committing the row scales is a WIRE change, not a model change"
    );

    // ---- (4) THE ARM SCREEN, BOTH DIRECTIONS ---------------------------
    // The verifier derives the arm from its OWN flag and refuses a proof of
    // the other shape — `check_bf16_arm`'s discipline, applied here.
    {
        let _o = CommittedRowscaleOverride::on(false);
        assert!(
            !multilayer_verify(&on, "crs-whole-model"),
            "a COMMITTED proof must be refused by a PLAINTEXT verifier"
        );
    }
    {
        let _o = CommittedRowscaleOverride::on(true);
        assert!(
            !multilayer_verify(&off, "crs-whole-model"),
            "a PLAINTEXT proof must be refused by a COMMITTED verifier"
        );
    }

    // ---- (5) THE BYTES, both arms, same fixture -------------------------
    let bytes = |o: &ModelSoundOutcome| {
        let mut w = Vec::new();
        o.proof.put(&mut w);
        w.len()
    };
    let cen = |o: &ModelSoundOutcome| {
        let c = zkml_reduction::proof_wire::census(&o.proof);
        // THE CENSUS TOTALS ON BOTH ARMS. `the_census_accounts_for_every_proof_byte`
        // runs its own (plaintext) fixture; the committed arm carries three
        // sections that fixture never sees — the root/fracs/batch/opening and,
        // since v21, the range TREE — and the walk has to reach every byte of
        // them or a `put` this arm added is invisible to every proof-size figure.
        assert_eq!(c.total, bytes(o), "{} arm: the census must total the WIRE", c.total);
        assert_eq!(c.unbucketed(), 0, "the census must attribute every byte of this arm");
        (c.row_scales, c.ligero, c.lookup_perm, c.total)
    };
    let s = 1usize << on.out.hdims.n_s_vars;
    let (roff, loff, koff, toff) = cen(&off.out);
    let (ron, lon, kon, ton) = cen(&on.out);
    let nv = on.out.hdims.n_s_vars + crs::n_slot_vars(n_layers);
    eprintln!(
        "[CRS-WIRE] L={n_layers} S={s} n_vars={nv}: whole proof {} B plaintext -> {} B \
         committed ({:+} B). `row_scales` {roff} -> {ron} B; `ligero` {loff} -> {lon} B \
         (the one opening is {} B); `lookup_perm` {koff} -> {kon} B — the v21 RANGE TREE, \
         whose table side is 2^{} leaves and therefore SHAPE-INDEPENDENT. PLAINTEXT SIDE \
         = (2L+1)·(8 + 8·S) = {} B for {} scalars; COMMITTED SIDE = root 33 + fracs \
         8+4·(2L+1) + batch (n_vars·48 + 16) + the range tree + ONE opening at \
         n_vars = {nv}.",
        bytes(&off.out),
        bytes(&on.out),
        ton as isize - toff as isize,
        lon - loff,
        zkml_reduction::committed_rowscale::range_table_vars(),
        crs::n_slots(n_layers) * (8 + 8 * s),
        crs::n_slots(n_layers) * s,
    );

    // ---- (6) THE WALL, MIN OF 3, both arms in one window ---------------
    // MIN, not mean: the smallest of three is the least contaminated by the
    // shared box, and it is what this repo quotes everywhere else. Read it
    // from a RELEASE run; a debug number is a number about `debug_assert`.
    let wall = |arm: bool| {
        (0..3)
            .map(|_| {
                let _o = CommittedRowscaleOverride::on(arm);
                let t0 = std::time::Instant::now();
                let r = prove_realistic_cfg(b"crs-whole-model", 1, cfg());
                let prove = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                assert!(multilayer_verify(&r, "crs-whole-model"));
                (prove, t1.elapsed().as_secs_f64())
            })
            .fold((f64::MAX, f64::MAX), |a, b| (a.0.min(b.0), a.1.min(b.1)))
    };
    let (poff, voff) = wall(false);
    let (pon, von) = wall(true);
    eprintln!(
        "[CRS-WALL] L={n_layers} S={s} (prove+witness+commit, min of 3): plaintext              {poff:.4} s / verify {voff:.4} s -> committed {pon:.4} s ({:.3}x) / verify              {von:.4} s ({:.3}x). The arm adds ONE commit of 2^{} elements, ONE batch              sum-check of {} rounds, the v21 RANGE TREE (witness 2^{}, table 2^{}) and ONE              opening, per PROOF — not per layer. The tree is the whole of the delta at this              toy shape: its table side does not shrink with the model.",
        pon / poff,
        von / voff,
        nv,
        nv,
        nv,
        zkml_reduction::committed_rowscale::range_table_vars(),
    );

    // keep both runs alive to the end (the tamper gates below re-use neither)
    let _ = (&mut off, &mut on);
}

/// The slot layout at MORE THAN ONE LAYER — `slot_attn(l)`, `slot_mlp(l)`
/// and the `2L+2` claims of the batch. One layer cannot tell a per-layer
/// slot map from a constant.
///
/// `ModelSoundOutcome::verified` IS a whole-model `verify_model_sound_views`
/// run (the prove's own "verify, independently" block), which is what this
/// gate needs; the standalone `multilayer_verify` above is only reachable at
/// the one-layer fixture the realistic helpers build a single SiLU table for.
#[test]
fn the_committed_rowscale_slot_map_holds_at_more_than_one_layer() {
    use zkml_reduction::committed_rowscale::{self as crs, CommittedRowscaleOverride};
    let cfg = || RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() };
    let run = |on: bool| {
        let _o = CommittedRowscaleOverride::on(on);
        prove_realistic_dims(
            b"crs-two-layer",
            InferenceDims { n_layers: 2, ..blocked_realistic_dims() },
            cfg(),
        )
        .out
    };
    let off = run(false);
    let on = run(true);
    assert_eq!(on.proof.layers.len(), 2, "the fixture must have two layers");
    assert!(off.verified, "CONTROL");
    assert!(on.verified, "the committed arm must verify at two layers");
    assert!(on.proof.final_rf.is_empty() && on.proof.attn_r.iter().all(|v| v.is_empty()));
    assert_eq!(on.proof.rowscale_fracs.len(), crs::n_slots(2), "five slots at L=2");
    assert_eq!(on.logits, off.logits, "the model does not move");
}

/// **THE COMMITTED ARM'S FORGERY GATES.** Each mutation leaves an honest
/// proof except for the one value it moves, and each must be REFUSED — or
/// the commitment is decoration.
#[test]
fn a_forged_committed_row_scale_is_refused_at_every_declared_value() {
    use zkml_reduction::committed_rowscale::CommittedRowscaleOverride;
    let _o = CommittedRowscaleOverride::on(true);
    let mut run = prove_realistic_cfg(
        b"crs-forgery",
        1,
        RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
    );
    assert!(cert_verify(&run, "crs-forgery"), "CONTROL: the honest committed proof verifies");

    // (a) THE DECLARED LEAF EXPONENT. It is the one value `leaf_frac` used
    //     to read off the vector; moving it must be refused the way every
    //     other ledger row is.
    let saved = run.out.proof.rowscale_fracs[1];
    run.out.proof.rowscale_fracs[1] = saved + 1;
    let accepted = cert_verify(&run, "crs-forgery");
    run.out.proof.rowscale_fracs[1] = saved;
    assert!(!accepted, "a moved declared leaf exponent must be REFUSED");

    // (b) `final_rf[out.pos]`, the one row scale the argmax claim is stated
    //     in. It is tied to the commitment at a boolean point, so a prover
    //     who declares one thing and committed another fails the opening.
    let saved = run.out.proof.head.rowscale_out.clone().expect("the arm declares it");
    run.out.proof.head.rowscale_out =
        Some(saved.iter().map(|&v| v * B::from(2u64)).collect());
    let accepted = cert_verify(&run, "crs-forgery");
    run.out.proof.head.rowscale_out = Some(saved);
    assert!(!accepted, "a forged `final_rf[out.pos]` must be REFUSED");

    // (c) THE ROOT. Same shape, different commitment.
    let saved = run.out.proof.rowscale_root.expect("the arm carries a root");
    let mut evil = saved;
    evil[0] ^= 1;
    run.out.proof.rowscale_root = Some(evil);
    let accepted = cert_verify(&run, "crs-forgery");
    run.out.proof.rowscale_root = Some(saved);
    assert!(!accepted, "a tampered commitment root must be REFUSED");

    // (d) THE OPENING. Swapped for the `x0` opening — a well-formed Ligero
    //     opening of the wrong commitment at the wrong point.
    let mut other = run.out.proof.rowscale_open.take().expect("the arm carries one");
    std::mem::swap(&mut other, &mut run.out.proof.x0_open);
    let accepted = cert_verify(&run, "crs-forgery");
    std::mem::swap(&mut other, &mut run.out.proof.x0_open);
    run.out.proof.rowscale_open = Some(other);
    assert!(!accepted, "a tampered row-scale opening must be REFUSED");

    assert!(cert_verify(&run, "crs-forgery"), "CONTROL (after): every mutation was undone");
}

/// **EXPOSURE 4 — §2.9 GATE 2 IS VACUOUS, and it stays in the tree as the
/// CONTROL for the gate that replaces it.**
///
/// `a_row_scale_that_is_not_the_rsqrt_is_refused_at_every_site` mutates the
/// row-scale vector **on the verifier side only** (`head_bad[0] *= 2`, and
/// the same at the attention and MLP sites). But `reduce::absorb_row_scales`
/// absorbs that vector into the transcript before the row-scale sum-check's
/// challenge, so a one-sided mutation diverges the transcript and everything
/// downstream refuses — with or without a certificate. The gate measures the
/// ROWSCALE ABSORB, which has been there since long before rider 1.
///
/// This test asserts exactly that, at version 0 with NO certificate in the
/// proof. It is not a defect any more; it is the negative control that says
/// [`a_prover_derived_row_scale_forgery_dies_at_the_certificate`] measures
/// something the absorb does not.
#[test]
fn exposure_4_the_per_site_forgery_gate_is_refused_without_any_certificate() {
    // A VERSION-0 run: no certificate anywhere in the proof.
    // §2.7 moved the three row-scale vectors OUT of the statement and into
    // `ModelSoundProof`, so a "verifier side only" mutation is now expressed
    // by mutating the PROOF's copy: the prover's transcript already absorbed
    // the honest vector, the verifier re-absorbs the mutated one, and the two
    // transcripts diverge exactly as they did when the vectors were arguments.
    let mut run = prove_realistic_cfg(
        b"gate2-vacuity",
        1,
        RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() },
    );
    assert!(run.out.proof.head.rowscale_cert.is_none(), "version 0: no certificate");
    assert!(cert_verify(&run, "gate2-vacuity"), "CONTROL: the version-0 run verifies");

    let saved = run.out.proof.final_rf.clone();
    run.out.proof.final_rf[0] *= B::from(2u64);
    let head_accepted = cert_verify(&run, "gate2-vacuity");
    run.out.proof.final_rf = saved;
    assert!(
        !head_accepted,
        "§2.9 gate 2's head forgery is refused at version 0, with NO certificate in the \
         proof — `absorb_row_scales` catches it, so the gate says nothing about the certificate"
    );

    let saved = run.out.proof.attn_r[0].clone();
    run.out.proof.attn_r[0][0] *= B::from(2u64);
    let attn_accepted = cert_verify(&run, "gate2-vacuity");
    run.out.proof.attn_r[0] = saved;
    assert!(!attn_accepted, "…and the same at the attention site");

    assert!(cert_verify(&run, "gate2-vacuity"), "CONTROL (after): every mutation was undone");
}

/// **THE MODEL-LEVEL GATE THE CERTIFICATE NEVER HAD** — a PROVER that
/// derives its scales from the forged `r`, so both parties absorb the same
/// vector and the transcript agrees end to end.
///
/// The model twin of
/// `rowscale_certify::tests::a_forged_row_scale_with_an_invented_sum_sq_dies_at_the_rlc`,
/// and the answer to red team round 14's exposure 4: `BREAK3_RIDERS.md`
/// §2.9 gate 2 forged on the VERIFIER side only, so `absorb_row_scales`
/// refused it at version 0 with the certificate's every clause deleted. Here
/// `RealisticCfg::forge_row_scale` doubles the derived `r` BEFORE the
/// weights are built, so the forward genuinely normalizes by it, every
/// absorb sees it, and the ONLY thing in the tree that can still notice is
/// the certificate's clause (3), `check_rsqrt_at`.
///
/// Both directions at all three sites:
///
/// * **version 0** — the forgery VERIFIES. That is the whole point: without
///   the certificate an `r` that is not the rsqrt is a perfectly well-formed
///   proof of a different normalization. It is also the control that says the
///   forgery is internally consistent rather than merely broken.
/// * **version 1** — REFUSED, at every site.
///
/// # MUTATION (`BREAK3_RIDERS.md` §9.8), RE-RUN AGAINST THIS GATE
///
/// Each of `verify_rowscale_certificate`'s four clauses disabled in turn
/// (`if false && …`):
///
/// | clause | §2.9 gate 2 (old) | THIS GATE | killed by |
/// |---|---|---|---|
/// | (1) `sum_sq.len()` / `rf.len()` | survives | survives | `every_tamper_of_the_certificate_is_refused_and_never_panics` |
/// | (2) `sign \|\| r_mag == 0` | survives | survives | **NOTHING** |
/// | (3) `check_rsqrt_at` | survives | **KILLED** | this gate, + `an_admissible_row_scale_that_is_not_the_rsqrt_is_refused`, + `the_identity_row_scale_most_inference_fixtures_use_is_refused` |
/// | (4) the RLC tie | survives | survives | `every_tamper_of_the_certificate_is_refused_and_never_panics` |
///
/// Clause (3) is the certificate's reason for existing and it is now killed
/// by a MODEL gate, which is what §9.8 asked for. The three survivors are
/// expected and each has a named reason, stated rather than forced:
///
/// * (1) is an ARITY check. An honest prover's lists are the right length, so
///   no honest-prover forgery can reach it; its killer must hand the verifier
///   a short list, and the unit gate that does is where that belongs.
/// * (2) is SCREENED EARLIER, by
///   `resident::attn::sound::row_scales_are_positive_dyadics`, which refuses the
///   same two conditions (`sign`, `m == 0`) before the certificate runs. So at
///   model scope the clause is legitimately REDUNDANT, and forcing a
///   model-level kill would mean weakening the earlier screen. It survives the
///   unit gates too, which is a separate and smaller gap: nothing in the tree
///   hands `verify_rowscale_certificate` a negative or zero `r` directly.
/// * (4) binds `sum_sq` to `x`. This forgery does not invent a `sum_sq` — it
///   states the true one and lies about the `r` derived from it — so (3) is
///   the clause that should catch it, and does.
#[test]
fn a_prover_derived_row_scale_forgery_dies_at_the_certificate() {
    for (site, forge) in [
        ("head", RowScaleForge::Head),
        ("attn", RowScaleForge::Attn),
        ("mlp", RowScaleForge::Mlp),
    ] {
        let label: &'static str = Box::leak(format!("cert-model-{site}").into_boxed_str());
        let l: &'static [u8] = label.as_bytes();
        let cfg = RealisticCfg {
            r_frac: 12,
            derive_scales: true,
            forge_row_scale: forge,
            ..RealisticCfg::default()
        };

        // CONTROL, version 0: the forgery is a WELL-FORMED proof of a
        // different normalization, and nothing without the certificate can
        // tell. If this ever refuses, the gate below is measuring the wrong
        // thing and must be re-derived.
        let v0 = prove_realistic_cfg(l, 1, cfg);
        assert!(v0.out.proof.head.rowscale_cert.is_none(), "version 0 carries no certificate");
        assert!(
            cert_verify(&v0, label),
            "{site}: without the certificate a forged row scale VERIFIES — that is the hole"
        );

        // …and the same forgery under the certificate.
        let v1 = {
            let _v = crate::rowscale_certify::RowScaleCertOverride::on();
            prove_realistic_cfg(l, 1, cfg)
        };
        assert!(v1.out.proof.head.rowscale_cert.is_some(), "version 1 carries a certificate");
        let refused = {
            let _v = crate::rowscale_certify::RowScaleCertOverride::on();
            !cert_verify(&v1, label)
        };
        assert!(refused, "{site}: the certificate must refuse an `r` that is not the rsqrt");
    }

    // THE POSITIVE CONTROL. The same machinery, unforged, at version 1 — so
    // the three refusals above are the forgery and not the certificate
    // refusing everything.
    let honest = {
        let _v = crate::rowscale_certify::RowScaleCertOverride::on();
        cert_run("cert-model-honest")
    };
    let ok = {
        let _v = crate::rowscale_certify::RowScaleCertOverride::on();
        cert_verify(&honest, "cert-model-honest")
    };
    assert!(ok, "CONTROL: an honest version-1 run must verify");
}

/// **THE FOUR HEAD COMBINATIONS × BOTH VERSIONS, EXECUTED.**
///
/// `verify_resident_head_sound` matches on
/// `(&rowscale_cert, &x_final_batch, version >= 1)` with `(Some, Some,
/// true)`, `(None, None, false)` and `_ => None`. The wildcard is the whole
/// defence, and a wildcard is exactly the thing a refactor turns into
/// something narrower without anyone noticing. Eight arms, driven through
/// `verify_model_sound`, so the refusal is the production one.
///
/// The dangerous cell is `(Some, None, true)`: a certificate whose `x` claim
/// has no batch to be fused into would be verified and then DROPPED, leaving
/// a second, undischarged claim on `x_final` — a certificate that checks
/// nothing while appearing to.
///
/// # Where the version comes from, since that is the question this answers
///
/// `rowscale_certify::rowscale_cert_version()` has ONE input,
/// `std::env::var("ZKML_ROWSCALE_CERT")` (plus a `test-support`-only
/// thread-local). It is not in the statement, not in `SoundInferenceStatement`,
/// not in `zkml_verifier::wire`'s header, and not absorbed into the
/// transcript. So a PROVER cannot select it — every disagreement is one of
/// the six refusals below — but neither can an auditor tell, from the
/// artefact alone, that the proof it just accepted was produced under the
/// protocol WITHOUT the certificate. The knob is the auditor's, and it is
/// the auditor's shell.
#[test]
fn the_four_head_option_combinations_are_refused_at_both_versions() {
    let mut run = {
        let _v = crate::rowscale_certify::RowScaleCertOverride::on();
        cert_run("head-combos")
    };
    // `BatchClaimsProof` is not `Clone`, so the two payloads are MOVED in and
    // out of the proof rather than copied.
    let mut cert_slot = run.out.proof.head.rowscale_cert.take();
    let mut batch_slot = run.out.proof.head.x_final_batch.take();
    assert!(cert_slot.is_some() && batch_slot.is_some(), "the control run must carry both");

    for (label, c, b, v1, want) in [
        ("cert+batch @v1", true, true, true, true),
        ("cert only  @v1", true, false, true, false),
        ("batch only @v1", false, true, true, false),
        ("neither    @v1", false, false, true, false),
        ("cert+batch @v0", true, true, false, false),
        ("cert only  @v0", true, false, false, false),
        ("batch only @v0", false, true, false, false),
        ("neither    @v0", false, false, false, false),
    ] {
        if c {
            run.out.proof.head.rowscale_cert = cert_slot.take();
        }
        if b {
            run.out.proof.head.x_final_batch = batch_slot.take();
        }
        let got = {
            let _v = v1.then(crate::rowscale_certify::RowScaleCertOverride::on);
            cert_verify(&run, "head-combos")
        };
        cert_slot = run.out.proof.head.rowscale_cert.take().or(cert_slot);
        batch_slot = run.out.proof.head.x_final_batch.take().or(batch_slot);
        assert_eq!(got, want, "{label}");
    }
}

// =======================================================================
// THE WHOLE-RESPONSE STATEMENT (`wire::VERSION` 27)
//
// Inference runs NATIVELY and generates a whole response; afterwards ONE
// prefill-shaped proof is produced over prompt + response. These gates are
// that product claim, and the refusals that make it mean something.
// =======================================================================

/// A fixture wide enough to generate into: `S = 8`, vocab 8, so a 4-token
/// prompt leaves `R = 5` claimed positions.
pub(crate) fn whole_response_fixture() -> SoundFxInputs {
    sound_fx_inputs_at(InferenceDims {
        n_layers: 1,
        n_s_vars: 3,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 3,
    })
}

/// The whole-response fixture with a given prompt and claimed span. `x0` is
/// rebuilt as the GATHER of `ids` out of the fixture's embedding table — the
/// same identity `prove_embed_gather` asserts, and the reason the generation
/// loop can move an id and stay provable.
pub(crate) fn whole_response_fx_with(ids: &[usize], prompt_len: usize) -> SoundFxInputs {
    whole_response_fixture().with_ids(ids, prompt_len)
}

/// GREEDY DECODE, the way a server does it: one forward per generated token,
/// each over the window filled so far, each feeding its own argmax back in.
///
/// **THE LIBRARY'S OWN LOOP** — [`crate::resident::model::sound::generate_greedily`],
/// the one `zkml_prove_to_file` drives under `ZKML_GENERATE=1`. It was written
/// here first and moved out when the prover binary needed it; a second copy
/// would make these gates about the copy rather than about the product.
///
/// The forward inside it is the SHIPPED one (`run_forward_layers` + the head's
/// derived scale + `rmsnorm_resident` + the unembedding GEMM), which is what
/// makes "generate then prove" a coherent product rather than two programs. (It
/// is deliberately NOT cross-checked against `faithful_inference_reference`
/// here: MEASURED 2026-09-21, this fixture family's forward does not equal that
/// reference at ANY shape, including the default `sound_fx_inputs`, and that
/// predates this work — the reference equality gate lives on the fixture family
/// built for it, in
/// `the_whole_model_sound_inference_proof_verifies_and_binds_both_ends`.)
/// Returns the fed sequence and the response.
pub(crate) fn generate_from(base: &SoundFxInputs, prompt_len: usize) -> (Vec<usize>, Vec<usize>) {
    crate::resident::model::sound::generate_greedily(
        base.x0_frac,
        &base.weights(),
        &fp8_field(&base.w_embed),
        &fp8_field(&base.w_unemb),
        &base.token_ids,
        prompt_len,
        base.head_rf(),
        &base.rope_cfg,
        base.dims,
        base.row_scale_bits,
        &[],
        &mut |_, _| {},
    )
}

pub(crate) fn generate_greedily(prompt_len: usize) -> (Vec<usize>, Vec<usize>) {
    generate_from(&whole_response_fixture(), prompt_len)
}

/// **THE EOS STOP, END TO END.** `wire::VERSION` 29.
///
/// Generate with a PUBLIC stop set; the loop ends at the first token in it,
/// inclusive; the claimed span ends there; the window past it stays on its pad
/// id, still fed and still committed; and the whole thing verifies in process
/// AND through the auditor boundary.
///
/// The token declared EOS is taken from the fixture's OWN response, so the stop
/// is reachable — a set naming a token the model never emits would make this
/// gate the no-EOS gate wearing a hat.
#[test]
fn the_generating_prover_stops_at_eos_and_the_short_span_verifies_through_the_boundary() {
    let fx = whole_response_fixture();
    let (s, prompt_len) = (fx.dims.s(), 4usize);
    let (_full_ids, response) = generate_greedily(prompt_len);
    assert_eq!(response.len(), s - prompt_len + 1, "the un-stopped span fills the window");

    // The stop token, and the index the run MUST stop at: the FIRST occurrence,
    // not the one we picked. A loop that stopped at the last occurrence, or that
    // kept going and truncated afterwards, differs here.
    let eos = response[response.len() / 2];
    let stop = response.iter().position(|t| *t == eos).expect("it came from the response");
    let (out, streamed) = fx.prove_generating_eos(prompt_len, &[eos]);

    assert_eq!(
        out.out.response,
        response[..=stop],
        "the claimed span must end at the FIRST EOS token, inclusive"
    );
    assert_eq!(out.out.eos_ids, vec![eos], "the claim carries the set the rule is read against");
    assert_eq!(streamed, response[..=stop], "…and the stream is the claim, no token further");
    assert!(out.verified, "the EOS-stopped proof must VERIFY in process");
    assert!(
        prompt_len - 1 + out.out.response.len() < s || stop + prompt_len == s,
        "this gate is only about something if the span actually stops SHORT of the window"
    );
    // THE TAIL IS FED, NOT CLAIMED. Generation does not feed an EOS token back,
    // so every position from `prompt_len + stop` on carries the pad id the
    // generation window was initialised with — committed, gathered, and outside
    // the span.
    assert!(
        out.token_ids[prompt_len + stop..].iter().all(|&i| i == 0),
        "the unclaimed tail must stay on the pad id, got {:?}",
        &out.token_ids[prompt_len + stop..]
    );

    // …AND THROUGH THE BOUNDARY, on the handle-free statement. The fixture is
    // re-pointed at the window the PROVER produced, because that is the prompt
    // the statement is about.
    let fx2 = whole_response_fixture().with_ids(&out.token_ids, prompt_len);
    let stmt = fx2.statement(&out);
    assert!(stmt.shape_ok(), "an EOS-stopped span must pass the structural screen");
    assert_eq!(stmt.eos_ids, vec![eos as u32], "the STATEMENT carries the public set");
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "the EOS-stopped whole-response proof must verify at the auditor boundary"
    );

    // AND THE SAME RUN WITHOUT THE SET DOES NOT STOP. The control that says the
    // set is what did it.
    let (full, _) = fx.prove_generating(prompt_len);
    assert_eq!(full.out.response, response, "no set, no stop: the span fills the window");
}

/// **THE PRODUCT CLAIM.** Generate a whole response greedily, then prove
/// prompt + response ONCE, prefill-shaped, and have it VERIFY — with the
/// statement naming every generated token.
///
/// This is what the whole-response statement exists for. Before it, the proof
/// bound `out_token` at `out_pos`: one token of a response, and the rest on the
/// prover's word.
#[test]
fn the_whole_generated_response_is_proved_by_one_prefill_shaped_proof() {
    let s = whole_response_fixture().dims.s();
    let prompt_len = 4;
    let (ids, response) = generate_greedily(prompt_len);
    assert_eq!(response.len(), s - prompt_len + 1, "R = seq_len - prompt_len + 1");
    assert!(response.len() >= 4, "the gate needs a response worth the name");

    let fx = whole_response_fx_with(&ids, prompt_len);
    let out = fx.prove();
    assert!(out.verified, "the whole-response proof must VERIFY in process");
    assert_eq!(out.out.prompt_len, prompt_len);
    assert_eq!(
        out.out.response, response,
        "the proof's response must be the one the generation loop produced — if this fails the \
         teacher-forced window disagrees with the growing one, which is the dynamic-scale \
         obstruction and is FAIL-CLOSED, not silent"
    );

    // …and through the AUDITOR BOUNDARY, on the handle-free statement.
    let stmt = fx.statement(&out);
    assert!(stmt.shape_ok(), "the whole-response statement must pass the structural screen");
    assert_eq!(stmt.prompt_len as usize, prompt_len);
    assert_eq!(
        stmt.response.iter().map(|&t| t as usize).collect::<Vec<usize>>(),
        response,
        "the STATEMENT names every generated token"
    );
    // TEACHER FORCING, stated here as well as checked in the verifier: every
    // claimed position but the last generated the token fed at the next one.
    for i in 0..response.len() - 1 {
        assert_eq!(
            fx.token_ids[prompt_len + i], response[i],
            "the fed-back token at {} IS the one generated at {}",
            prompt_len + i,
            prompt_len - 1 + i
        );
    }
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "and the out-of-process auditor must accept it"
    );
}

/// **THE HEAD, ONE ROW AGAINST ALL OF THEM.** `generate_greedily` reads exactly
/// one logit row per step and used to compute all `s` of them through the
/// unembedding — the single biggest GEMM in the model (`[D]` 21.6% of the whole
/// L=16 forward at Llama-3.2-1B widths, 81% of an L=1 one). It now restricts to
/// row `pos` with `a_row_vars = 0`.
///
/// That is only allowed to be a COST change, so this asserts it is: for every
/// position in the window, the row arm's `vocab` logits are bit-equal to the
/// full GEMM's row, and the two other things `forward_logits` returns — the
/// derived head row scales and `x_final_frac` — are equal too, because
/// `row_argmax` decodes with all three and a moved scale would move a token
/// while the logits matched.
///
/// The failure this catches is real and not hypothetical: the Ozaki dispatch
/// picks a limb plan off the operand magnitudes, and a one-row operand has a
/// smaller maximum than an `s`-row one. A scale is a performance hint — it costs
/// limbs and nothing else — and this is the gate that says so for THIS site.
#[test]
fn the_generation_head_gemv_is_bit_equal_to_the_full_unembedding_row() {
    use crate::resident::model::sound::forward_logits;
    let base = whole_response_fixture();
    let (s, vocab) = (base.dims.s(), base.dims.vocab());
    let w_unemb_f = fp8_field(&base.w_unemb);
    let weights = base.weights();
    let unemb_s = crate::ozaki_grad::forward_scales_enabled()
        .then(|| crate::scale::leaf_frac(&w_unemb_f).map(|f| f.get()))
        .flatten();
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    let w_unemb_dev = p.upload_base(&w_unemb_f);
    let run = |p: &mut crate::gpu_pipeline::GpuPipeline, rows: Option<&[usize]>| {
        forward_logits(
            p, &base.x0, base.x0_frac, &weights, &w_unemb_dev, unemb_s, base.head_rf(),
            &base.rope_cfg, base.dims, base.row_scale_bits, rows, None,
        )
    };
    let (full, rf_full, frac_full) = run(&mut p, None);
    assert_eq!(full.len(), s * vocab, "the window arm returns every row");
    for pos in 0..s {
        let (row, rf_row, frac_row) = run(&mut p, Some(std::slice::from_ref(&pos)));
        assert_eq!(row.len(), vocab, "the row arm returns exactly one row");
        assert_eq!(
            row,
            full[pos * vocab..(pos + 1) * vocab].to_vec(),
            "logit row {pos}: the one-row unembedding must be BIT-EQUAL to the full GEMM's row. \
             RED here means the restriction changed the arithmetic and not just the cost, and \
             the generation loop would be picking tokens no proof of the window agrees with."
        );
        assert_eq!(rf_row, rf_full, "the derived head row scales cannot depend on the head arm");
        assert_eq!(frac_row, frac_full, "nor can x_final_frac");
    }
}

/// **THE HEAD, ANY ROW SUBSET AGAINST ALL OF THEM** — the speculative
/// acceptor's restriction (`ZKML_ACCEPT_ONLY`, `speculative-drafting-built.md`
/// "head restriction"). It asks `forward_logits` for the claimed rows
/// `prompt_len - 1 .. s` only, and the GEMM runs `rows.len().next_power_of_two()`
/// rows with the pad rows repeating `rows[0]`.
///
/// Three things must hold, and each subset below is chosen to break one:
///
/// * **(a) all rows, in order, equal the `None` arm** — the restriction at its
///   widest is the full head;
/// * **(b) every subset returns the corresponding rows of the full result,
///   bit-equal, PACKED in the order asked** — including a non-power-of-two count
///   (the pad path), an unordered scattered set (the gather's indexing) and the
///   acceptor's own tail shape;
/// * the head row scales and `x_final_frac` do not move, because `row_argmax`
///   decodes with all three and a moved scale would move a token while the
///   logits matched.
///
/// Together those are why the acceptor's `ACCEPT=` cannot change: the argmax is
/// per row, at that row's own scale, over bit-equal logits. The out-of-process
/// gate `the_acceptor_agrees_with_the_prover_and_catches_a_planted_token` checks
/// the acceptor against the PROVER's full-head claim end to end; at its shape
/// (seq 8, prompt 4 ⇒ 5 claimed rows ⇒ an 8-row GEMM) the restriction is
/// arithmetically vacuous, which is why the non-vacuous subsets live here.
#[test]
fn the_restricted_head_is_bit_equal_to_the_full_unembedding_rows() {
    use crate::resident::model::sound::forward_logits;
    let base = whole_response_fixture();
    let (s, vocab) = (base.dims.s(), base.dims.vocab());
    assert_eq!(s, 8, "the subsets below are written for a window of 8");
    let w_unemb_f = fp8_field(&base.w_unemb);
    let weights = base.weights();
    let unemb_s = crate::ozaki_grad::forward_scales_enabled()
        .then(|| crate::scale::leaf_frac(&w_unemb_f).map(|f| f.get()))
        .flatten();
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    let w_unemb_dev = p.upload_base(&w_unemb_f);
    let run = |p: &mut crate::gpu_pipeline::GpuPipeline, rows: Option<&[usize]>| {
        forward_logits(
            p, &base.x0, base.x0_frac, &weights, &w_unemb_dev, unemb_s, base.head_rf(),
            &base.rope_cfg, base.dims, base.row_scale_bits, rows, None,
        )
    };
    let (full, rf_full, frac_full) = run(&mut p, None);
    assert_eq!(full.len(), s * vocab, "the window arm returns every row");
    let subsets: [&[usize]; 6] = [
        &[0, 1, 2, 3, 4, 5, 6, 7], // (a) every row, in order: an 8-row GEMM
        &[3, 4, 5, 6, 7],          // the OOP fixture's claimed tail: 5 rows, 8-row GEMM, 3 pad
        &[5, 6, 7],                // the acceptor's shape, non-vacuous: 3 rows, 4-row GEMM
        &[6, 7],                   // a power-of-two tail: no pad at all
        &[6, 1, 4],                // unordered and scattered: the gather's indexing
        &[7, 6, 5, 4, 3, 2, 1, 0], // every row, reversed: PACKED IN THE ORDER GIVEN
    ];
    for rows in subsets {
        let (got, rf, frac) = run(&mut p, Some(rows));
        assert_eq!(
            got.len(),
            rows.len() * vocab,
            "rows {rows:?}: a restricted head returns exactly the rows asked for, pad dropped"
        );
        for (i, &q) in rows.iter().enumerate() {
            assert_eq!(
                got[i * vocab..(i + 1) * vocab],
                full[q * vocab..(q + 1) * vocab],
                "rows {rows:?}, packed row {i} (sequence row {q}): the restricted unembedding \
                 must be BIT-EQUAL to the full GEMM's row. RED here means the restriction changed \
                 the arithmetic and not just the cost, and the acceptor would accept tokens no \
                 proof of the window claims."
            );
        }
        assert_eq!(rf, rf_full, "rows {rows:?}: the head row scales cannot depend on the head arm");
        assert_eq!(frac, frac_full, "rows {rows:?}: nor can x_final_frac");
    }
}

/// **THE OBSTRUCTION, MEASURED.** A growing generation window and the final
/// teacher-forced window are two different tensors, and the declared exponents
/// and row scales are whole-tensor facts. If they disagree, the argmax at a
/// claimed position can differ between "what the server generated" and "what
/// the prefill-shaped proof says was generated".
///
/// This is exactly what made `decode_step_is_bit_equal_to_the_prefill_row` fail
/// (issue #56). The gate is here so the answer is MEASURED rather than assumed,
/// and the product is fail-closed either way: the prover states the FINAL
/// window's argmaxes and the verifier refuses anything else, so a divergence is
/// a refused proof, never a silently different response.
#[test]
fn generation_is_bit_equal_to_the_teacher_forced_prefill() {
    let prompt_len = 4;
    let (ids, generated) = generate_greedily(prompt_len);
    let out = whole_response_fx_with(&ids, prompt_len).prove();
    assert_eq!(
        out.out.response, generated,
        "the growing generation window and the final teacher-forced window must argmax to the \
         same tokens at the same positions. RED here is a real finding, not a flake: report the \
         shape, and note that the product stays fail-closed because the prover states the FINAL \
         window and the verifier refuses any other response."
    );
}

/// **RUN IS WITNESS: THE GENERATING PROVER IS THE TWO-PROGRAM PATH, SWEPT.**
///
/// The shipped path (`ZKML_RIW=1`) runs the first `R-1` greedy steps on the
/// PROVER's pipeline and lets its capturing forward be step `R`; the old path
/// generates all `R` in a separate `GpuPipeline` and the prover then runs the
/// forward an `R+1`-th time. Both must produce the same window, the same
/// response and the same Fiat–Shamir record — the `.zkp` byte-identity is gated
/// out of process (`the_generating_prover_writes_the_same_bytes_as_the_two_program_path`);
/// this is the in-process sweep over the axes that one cannot afford.
///
/// **The `fs_prover` digest is the real assertion here.** Same ids and same
/// response would still hold if the transcript had moved; the digest is
/// `Transcript::digest()` over the FINISHED prover transcript, so equal digests
/// mean the two executions absorbed the same bytes in the same order.
///
/// Swept over `seq 2^3..2^6` x `L in {1,2}` x FIXED and DERIVED row scales —
/// depth because `next_frac` compounds window-globality across layers
/// (`run-is-witness-built.md` §1.2), and the row-scale arm because that is where
/// every whole-tensor exponent in the forward is reachable from.
///
/// The fixture is RESEEDED. The stock whole-response fixture generates the
/// constant response `[2,2,2,2,2]` (`whole-response-redteam.md`, attack 2), on
/// which "the two paths agree" is nearly vacuous — so the response is asserted
/// to contain two distinct tokens before anything is compared.
#[test]
fn the_generating_prover_is_bit_equal_to_the_two_program_path() {
    let mut table: Vec<String> = Vec::new();
    for n_s_vars in 3..=6 {
        for n_layers in [1usize, 2] {
            for bits in [None, Some(12u32)] {
                let dims = InferenceDims {
                    n_layers,
                    n_s_vars,
                    n_model_vars: 2,
                    n_ff_vars: 3,
                    n_dim_vars: 2,
                    n_q_heads: 2,
                    n_kv_heads: 1,
                    // `with_prompt` scatters row `i` of `x0` into column `i`, so
                    // it needs `S <= vocab`; the vocabulary tracks the window.
                    n_vocab_vars: n_s_vars.max(3),
                };
                // Rebuilt per arm: `with_ids` CONSUMES, and the generating arm
                // must be handed the original PROMPT, not a window.
                // `with_layers` and not the `dims` literal: it is what sizes the
                // per-layer `attn_r` vector, and a bare `n_layers` leaves it one
                // entry long.
                let mk = |seed: u64| {
                    let mut f = sound_fx_inputs_at(dims)
                        .with_layers(n_layers)
                        .with_random_weights(seed)
                        .with_prompt(seed ^ 0x0B1E_C7);
                    f.row_scale_bits = bits;
                    f
                };
                let s = dims.s();
                let prompt_len = s / 2;
                let arm = if bits.is_some() { "derived" } else { "fixed" };

                // ---- the OLD path: generate in its own pipeline, then prove ----
                //
                // THE SEED IS SEARCHED, NOT PICKED. One fixed seed gives a
                // CONSTANT response at some of these shapes (measured: seq 2^3
                // L=2 fixed scales generates `[2,2,2,2,2]`), and on a constant
                // response "the two paths agree" is nearly vacuous — the same
                // vacuity `whole-response-redteam.md` attack 2 found in the
                // landed gates. So each cell takes the first seed whose response
                // has two distinct tokens, and REFUSES the cell if none does.
                const SEEDS: [u64; 6] = [
                    0x5EED_A11C, 0x00C0_FFEE, 0x0BAD_F00D, 0x1234_5678, 0xDEAD_BEEF, 0xFEED_FACE,
                ];
                let (seed, ids, generated) = SEEDS
                    .iter()
                    .find_map(|&seed| {
                        let (ids, g) = generate_from(&mk(seed), prompt_len);
                        g.iter().any(|t| *t != g[0]).then_some((seed, ids, g))
                    })
                    .unwrap_or_else(|| {
                        panic!(
                            "seq 2^{n_s_vars} L={n_layers} {arm}: no seed in {SEEDS:?} produced a \
                             NON-CONSTANT response, so every comparison in this cell would be \
                             nearly vacuous. Widen the seed list or the fixture."
                        )
                    });
                let mk = |()| mk(seed);
                let mk = || mk(());
                let old = mk().with_ids(&ids, prompt_len).prove();
                assert_eq!(
                    old.out.response, generated,
                    "seq 2^{n_s_vars} L={n_layers} {arm}: the old path's own premise — the \
                     teacher-forced window reproduces what the growing one generated"
                );

                // ---- the SHIPPED path: the prover generates -------------------
                let (new, streamed) = mk().prove_generating(prompt_len);

                assert_eq!(
                    new.token_ids, ids,
                    "seq 2^{n_s_vars} L={n_layers} {arm}: the generating prover must feed back \
                     the SAME window"
                );
                assert_eq!(
                    new.out.response, generated,
                    "seq 2^{n_s_vars} L={n_layers} {arm}: …and claim the SAME response"
                );
                assert_eq!(
                    streamed, generated,
                    "seq 2^{n_s_vars} L={n_layers} {arm}: …and STREAM it, all R of them — the \
                     last one comes from inside the prover, off the claim, before the prove"
                );
                assert_eq!(
                    new.fs_prover, old.fs_prover,
                    "seq 2^{n_s_vars} L={n_layers} {arm}: THE FIAT-SHAMIR RECORD MUST BE \
                     IDENTICAL. Same ids and same response would hold even if the transcript had \
                     moved; this digest is what says run-is-witness is a COST change. RED here \
                     means the generating prover perturbed the transcript and no number measured \
                     on one arm applies to the other."
                );
                assert_eq!(new.fs_verifier, old.fs_verifier, "…on the verifier's side too");
                assert!(new.verified, "and the generating prover's proof must VERIFY");
                table.push(format!(
                    "  seq 2^{n_s_vars} L={n_layers} {arm:7} prompt_len {prompt_len} R {} : \
                     GREEN (fsprint {:02x}{:02x}..)",
                    generated.len(),
                    new.fs_prover[0],
                    new.fs_prover[1]
                ));
                let _ = seed;
            }
        }
    }
    eprintln!("[RIWSWEEP] generating prover vs two-program path:\n{}", table.join("\n"));
}

/// **THE KV CACHE'S ACCEPTANCE CRITERION — THE DIVERGENCE SWEEP.**
///
/// `ZKML_KV_GEN` replaces `R` full-window generation forwards with ONE (the
/// prefill that fills the cache) plus `R-1` single-row steps against it. It is
/// a HEURISTIC generator and can only ever be one: every activation tensor is
/// quantized with a single exponent taken over the WHOLE tensor, so a step that
/// has seen rows `0..=p` need not store the integers the final prefill stores
/// (`run-is-witness-built.md` §1, and §8's option A for why a heuristic
/// generator is the right answer today). There is therefore no theorem to
/// prove here and no bit-exactness to assert — there is a SWEEP, and this is it.
///
/// Two criteria per cell, and they are different claims:
/// * **(a)** the KV-cached response equals the FULL-WINDOW response. This is the
///   one that says the cache bought speed and nothing else.
/// * **(b)** the final prover forward — one teacher-forced prefill over the
///   window the cached generator fed back — argmaxes to that same response.
///   **(b) is the FAIL-CLOSED criterion**: it is exactly the comparison
///   `zkml_prove_to_file` makes before it proves, so (b) RED is a refused run,
///   never a wrong proof. (a) can only fail where (b) does.
///
/// Swept over `seq 2^3..2^6` x `L in {1,2}` x FIXED and DERIVED row scales x 8
/// reseeded fixtures — depth because `next_frac` compounds window-globality
/// across layers, the row-scale arm because that is where the whole-tensor
/// exponents are reachable from, and the seeds because ONE fixture is a
/// coincidence. Constant responses are SKIPPED and counted, not asserted on:
/// "both paths said `[2,2,2,2,2]`" is nearly vacuous (`whole-response-redteam.md`
/// attack 2), and a cell with no non-constant seed at all REFUSES.
///
/// # THIS SWEEP IS NECESSARY AND NOT SUFFICIENT — read this before quoting it
///
/// **A GREEN RUN HERE LICENSES NOTHING AT PRODUCT WIDTH.** On 2026-09-23 it was
/// read as a licence to make `ZKML_KV_GEN` the DEFAULT for the shipped demo
/// ("90/90 non-constant cells"), and on 2026-09-24 that default was measured:
/// **11 of 21 demo questions REFUSED (52%**, Wilson 95% CI [32.4%, 71.7%],
/// per-position hazard 3.06%; `refusal-0924/results.psv` (off-repo),
/// `docs/findings/teacher-forcing-refusal-rate-2026-09-24.md`). The default is
/// OFF again.
///
/// | axis | THIS SWEEP | THE PRODUCT (the demo) |
/// |---|---|---|
/// | `d_model` | `2^2` = **4** | `2^11` = **2048** |
/// | `d_ff` | `2^3` = **8** | `2^13` = **8192** |
/// | layers | 1, 2 | **16** |
/// | seq | `2^3..2^6` | `2^6` |
/// | weights | random, 8 seeds | a REAL checkpoint |
///
/// The divergence this sweep hunts is whole-tensor-exponent divergence, and that
/// is EXACTLY the quantity that worsens with width and depth: one exponent over
/// 8 numbers is a different object from one exponent over 8192, and 16 layers
/// compound what 2 barely show. The implication runs ONE WAY — RED here is a
/// real defect, GREEN here is the absence of evidence at 1/512th of the width.
///
/// The reach assertion below is the loud half of this paragraph, and the
/// real-width gate is `the_kv_cached_generator_agrees_at_real_width` in
/// `tests/out_of_process_verify.rs` — `#[ignore]`d, RED today by measurement,
/// and meant to STAY red until the cache is made exact.
fn run_kv_cached_generator_sweep_for(n_s_vars: usize) {
    use crate::resident::model::faithful_inference::kv_gen_force;
    const SEEDS: [u64; 8] = [
        0x5EED_A11C, 0x00C0_FFEE, 0x0BAD_F00D, 0x1234_5678,
        0xDEAD_BEEF, 0xFEED_FACE, 0x0A1B_2C3D, 0x7E57_0001,
    ];
    let mut table: Vec<String> = Vec::new();
    let (mut n_cells, mut a_ok, mut b_ok) = (0usize, 0usize, 0usize);
    for n_layers in [1usize, 2] {
        for bits in [None, Some(12u32)] {
            let dims = InferenceDims {
                n_layers,
                n_s_vars,
                n_model_vars: 2,
                n_ff_vars: 3,
                n_dim_vars: 2,
                n_q_heads: 2,
                n_kv_heads: 1,
                n_vocab_vars: n_s_vars.max(3),
            };
            let mk = |seed: u64| {
                let mut f = sound_fx_inputs_at(dims)
                    .with_layers(n_layers)
                    .with_random_weights(seed)
                    .with_prompt(seed ^ 0x0B1E_C7);
                f.row_scale_bits = bits;
                f
            };
            let prompt_len = dims.s() / 2;
            let arm = if bits.is_some() { "derived" } else { "fixed" };
            let (mut used, mut a_cell, mut b_cell) = (0usize, 0usize, 0usize);
            for seed in SEEDS {
                let fx = mk(seed);
                // THE CONTROL: the full-window loop, forced OFF per THREAD
                // (the suite is multithreaded and `set_var` is unsafe in
                // edition 2024).
                let (_, full) = kv_gen_force::with(false, || generate_from(&fx, prompt_len));
                if full.iter().all(|t| *t == full[0]) {
                    continue;
                }
                used += 1;
                let (kv_ids, kv) = kv_gen_force::with(true, || generate_from(&fx, prompt_len));
                a_cell += usize::from(kv == full);
                // (b) THE FAIL-CLOSED CRITERION: prove the window the CACHED
                // generator fed back, and read the teacher-forced argmaxes
                // off the outcome. `with_ids` rebuilds `x0` as the gather of
                // those ids, which is what makes a moved id still provable.
                let out = mk(seed).with_ids(&kv_ids, prompt_len).prove();
                b_cell += usize::from(out.out.response == kv);
            }
            assert!(
                used > 0,
                "seq 2^{n_s_vars} L={n_layers} {arm}: no seed in {SEEDS:?} produced a \
                 NON-CONSTANT response, so every comparison in this cell would be nearly \
                 vacuous. Widen the seed list or the fixture."
            );
            n_cells += used;
            a_ok += a_cell;
            b_ok += b_cell;
            table.push(format!(
                "  seq 2^{n_s_vars} L={n_layers} {arm:7} prompt_len {prompt_len} : \
                 (a) KV==full {a_cell}/{used}  (b) prefill==KV {b_cell}/{used}"
            ));
        }
    }
    eprintln!(
        "[KVSWEEP] seq 2^{n_s_vars} KV-cached generation vs full-window ({n_cells} non-constant cells):\n{}\n\
         [KVSWEEP] seq 2^{n_s_vars} (a) KV==full {a_ok}/{n_cells}   (b) prefill==KV {b_ok}/{n_cells}",
        table.join("\n")
    );
    // THE REACH TRIPWIRE: window mlp.h is 2^(n_s_vars + 3), step is 2^3.
    let gate = zkml_reduction::cast::committed_cast_min_vars();
    let (h_window, h_step) = (n_s_vars + 3, 3);
    if n_s_vars == 6 {
        eprintln!(
            "[KVSWEEP] REACH: d_model 2^2=4, d_ff 2^3=8, L in {{1,2}}, seq 2^3..2^6, random weights. \
             THE PRODUCT IS d_model 2048, d_ff 8192, L=16, a real checkpoint. \
             mlp.h here is 2^{h_step}..2^{h_window}, the committed-cast gate is 2^{gate}. \
             A PASS IS NECESSARY AND NOT SUFFICIENT -- the real-width gate is \
             `the_kv_cached_generator_agrees_at_real_width` (tests/out_of_process_verify.rs, ignored, RED)."
        );
    }
    assert_eq!(
        h_window >= gate,
        h_step >= gate,
        "THE REACH TRIPWIRE. This sweep's fixture now STRADDLES `committed_cast_site`'s 2^{gate} \
         gate (mlp.h: window 2^{h_window}, step 2^{h_step}), which the toy widths never did. That \
         changes what a green run MEANS -- the cached STEP and the proved prefill are now on \
         different cast arms here, as they are in the demo. Update the REACH table in this test's \
         doc comment and say so out loud; do not just move this assertion."
    );
    assert_eq!(
        b_ok, n_cells,
        "THE FAIL-CLOSED CRITERION. A cell where the teacher-forced prefill does not argmax to \
         what the cached generator produced is a REFUSED RUN in production -- the demo would \
         generate an answer and then decline to prove it. RED here is a real finding: name the \
         cell and say which exponent moved, do not widen the gate"
    );
    assert_eq!(
        a_ok, n_cells,
        "the KV cache must buy SPEED and nothing else: the cached generator has to pick the same \
         tokens as the full-window loop it replaces"
    );
}

#[test]
fn the_kv_cached_generator_picks_the_same_tokens_as_the_full_window_loop() {
    run_kv_cached_generator_sweep_for(3);
}

#[test]
fn the_kv_cached_generator_picks_the_same_tokens_as_the_full_window_loop_s4() {
    run_kv_cached_generator_sweep_for(4);
}

#[test]
fn the_kv_cached_generator_picks_the_same_tokens_as_the_full_window_loop_s5() {
    run_kv_cached_generator_sweep_for(5);
}

#[test]
fn the_kv_cached_generator_picks_the_same_tokens_as_the_full_window_loop_s6() {
    run_kv_cached_generator_sweep_for(6);
}

/// **THE TEETH TEST.** The sweep above is only worth reading if a divergence
/// would actually show up in it — a comparison that passes because both sides
/// run the same code is not a test of the cache.
///
/// So corrupt one cached K row and check that (b), the criterion
/// `zkml_prove_to_file` refuses on, goes RED. That is the whole claim: the
/// fail-closed path is REACHABLE under KV generation, and a cache that lies is
/// caught by the prefill rather than proved.
#[test]
fn a_corrupted_cache_row_is_caught_by_the_teacher_forced_prefill() {
    use crate::resident::model::faithful_inference::kv_gen_force;
    let dims = InferenceDims {
        n_layers: 2,
        n_s_vars: 5,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 5,
    };
    let prompt_len = dims.s() / 2;
    let mk = |seed: u64| {
        let mut f = sound_fx_inputs_at(dims)
            .with_layers(dims.n_layers)
            .with_random_weights(seed)
            .with_prompt(seed ^ 0x0B1E_C7);
        f.row_scale_bits = Some(12);
        f
    };
    // SEARCHED, not picked: a corruption that happens to leave every argmax
    // where it was proves nothing, so take the first seed it actually moves.
    let caught = [0x5EED_A11Cu64, 0x00C0_FFEE, 0x0BAD_F00D, 0x1234_5678].iter().find_map(|&seed| {
        let fx = mk(seed);
        let (_, honest) = kv_gen_force::with(true, || generate_from(&fx, prompt_len));
        let (ids, bad) = kv_gen_force::with(true, || {
            kv_gen_force::with_corrupt_row(prompt_len, || generate_from(&fx, prompt_len))
        });
        (bad != honest).then(|| {
            let out = mk(seed).with_ids(&ids, prompt_len).prove();
            (seed, bad, out.out.response)
        })
    });
    let (seed, bad, prefill) = caught.expect(
        "no seed had its response moved by corrupting a cached K row — then the corruption seam \
         is not reaching the decode step and this gate is vacuous",
    );
    assert_ne!(
        prefill, bad,
        "seed {seed:#x}: a corrupted cache produced a response the teacher-forced prefill AGREES \
         with. The fail-closed check would pass a run whose generator lied — either the seam is \
         not reaching the step, or the prefill is reading the cache it should be ignoring"
    );
}

/// **THE OBSTRUCTION AT THE SHIPPED ROW-SCALE RULE, SWEPT.**
///
/// `generation_is_bit_equal_to_the_teacher_forced_prefill` runs at the gate
/// fixture's FIXED row scales (`r = 1` everywhere), where the whole-tensor facts
/// the obstruction is about — the declared exponent of the row-scale vector —
/// cannot move at all. That arm is therefore the easy half.
///
/// This is the hard half: `row_scale_bits = Some(..)`, the arm
/// `zkml_prove_to_file` and every real run take, where each site's scale is
/// DERIVED from the buffer it normalizes and `scale::leaf_frac` over the derived
/// vector is a function of the WHOLE window. A growing window and the final
/// teacher-forced one can land on different exponents, and then an argmax can
/// move.
///
/// Swept over sequence length at the toy width, because the obstruction is a
/// property of the window and the window is what a sweep moves. The product is
/// FAIL-CLOSED either way — `zkml_prove_to_file` re-runs the final window and
/// refuses, naming the first diverging position — so RED here is a finding to
/// record, never a silent different response.
#[test]
fn derived_row_scale_generation_is_bit_equal_to_the_teacher_forced_prefill() {
    /// `ZKML_R_FRAC`'s own default, so the sweep measures the shipped rule.
    const R_FRAC: u32 = 12;
    let mut table: Vec<String> = Vec::new();
    let mut red: Vec<String> = Vec::new();
    for n_s_vars in 3..=6 {
        let dims = InferenceDims {
            n_layers: 1,
            n_s_vars,
            n_model_vars: 2,
            n_ff_vars: 3,
            n_dim_vars: 2,
            n_q_heads: 2,
            n_kv_heads: 1,
            n_vocab_vars: 3,
        };
        let mut fx = sound_fx_inputs_at(dims);
        fx.row_scale_bits = Some(R_FRAC);
        let s = dims.s();
        // Half prompt, half response — the shape a product run has, and the one
        // that gives teacher forcing something to check.
        let prompt_len = s / 2;
        let (ids, generated) = generate_from(&fx, prompt_len);
        let out = fx.with_ids(&ids, prompt_len).prove();
        // ENGAGEMENT, stated rather than assumed: `r = 1` everywhere is
        // `leaf_frac == 0`, and a sweep that silently ran the fixed-scale arm
        // would be the vacuous kind.
        let rf_frac = crate::scale::leaf_frac(&out.proof.final_rf).map_or(0, |f| f.get());
        assert!(
            rf_frac > 0,
            "the DERIVED row-scale arm did not engage at seq 2^{n_s_vars}: the head's row-scale \
             vector is on the frac-0 grid, i.e. `r = 1`, which is the fixed-scale fixture this \
             sweep exists to be different from"
        );
        let first = generated.iter().zip(out.out.response.iter()).position(|(a, b)| a != b);
        match first {
            None if out.out.response == generated => {
                table.push(format!(
                    "  seq 2^{n_s_vars} prompt_len {prompt_len} R {} head row-scale frac \
                     {rf_frac} : GREEN",
                    generated.len()
                ))
            }
            _ => {
                let i = first.unwrap_or(generated.len().min(out.out.response.len()));
                table.push(format!(
                    "  seq 2^{n_s_vars} prompt_len {prompt_len} R {} : RED at response index {i} \
                     = claimed position {}",
                    generated.len(),
                    prompt_len - 1 + i
                ));
                red.push(format!(
                    "seq 2^{n_s_vars}: generated {generated:?} vs final window {:?}",
                    out.out.response
                ));
            }
        }
    }
    eprintln!("[GENSWEEP] derived row scales, ZKML_R_FRAC={R_FRAC}, toy width:\n{}", table.join("\n"));
    assert!(
        red.is_empty(),
        "THE DERIVED ROW-SCALE ARM DIVERGES between the growing generation window and the final \
         teacher-forced one. This is the dynamic-scale obstruction, it is a FINDING and not a \
         flake, and the product stays fail-closed (`zkml_prove_to_file` refuses and writes no \
         .zkp). Record the shape and the position:\n{}\n{}",
        table.join("\n"),
        red.join("\n"),
    );
}

/// Every way of lying about a response, REFUSED — through the auditor boundary,
/// which is the path an out-of-process `.zkp` takes.
#[test]
fn a_moved_response_a_moved_prompt_length_or_a_moved_row_is_refused() {
    let prompt_len = 4;
    let (ids, _) = generate_greedily(prompt_len);
    let fx = whole_response_fx_with(&ids, prompt_len);
    let out = fx.prove();
    let stmt = fx.statement(&out);
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "the honest proof must verify before each forgery is measured against it"
    );
    let vocab = fx.dims.vocab() as u32;

    type Stmt = zkml_verifier::sound_inference::SoundInferenceStatement;
    type Mut = fn(&mut Stmt);
    let cases: [(&str, Mut); 4] = [
        // ONE RESPONSE TOKEN OFF BY ONE — the first position, not the last, so
        // this also exercises a claim that is not the historical `out_token`.
        ("one response token", |s| s.response[0] = (s.response[0] + 1) % 8),
        // THE LAST one, which is bound by argmax ALONE (it has no successor to
        // teacher-force against), so only the index tie can catch it.
        ("the last response token", |s| {
            let n = s.response.len();
            s.response[n - 1] = (s.response[n - 1] + 1) % 8
        }),
        ("prompt_len one lower", |s| {
            s.prompt_len -= 1;
            s.response.insert(0, 0)
        }),
        ("prompt_len one higher", |s| {
            s.prompt_len += 1;
            s.response.remove(0);
        }),
    ];
    let _ = vocab;
    for (what, mutate) in cases {
        let mut bad = stmt.clone();
        mutate(&mut bad);
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
            "{what} must be REFUSED"
        );
    }

    // A PERTURBED REVEALED ROW. The rows are absorbed before every challenge,
    // so this moves the whole stream; what makes it a refusal and not a
    // different-but-valid proof is that the tie's claimed sum no longer matches
    // what the unembed reduction can discharge.
    let mut out = out;
    let saved = out.proof.head.logit_rows[0];
    out.proof.head.logit_rows[0] = saved + B::from(1u64);
    let accepted = crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof);
    out.proof.head.logit_rows[0] = saved;
    assert!(!accepted, "a perturbed revealed row must be REFUSED");

    // **THE FED-BACK TOKEN IS NOT THE GENERATED ONE.** The response still
    // argmaxes every revealed row — it is the run's own — but the prompt says a
    // different token was fed at the next position. (T1) cannot see this;
    // teacher forcing is the only thing that can.
    let mut forged_ids = ids.clone();
    forged_ids[prompt_len] = (forged_ids[prompt_len] + 1) % fx.dims.vocab();
    let out2 = whole_response_fx_with(&forged_ids, prompt_len).prove();
    assert!(
        !out2.verified,
        "a run whose fed-back token is not the token generated at the previous position is not \
         a response, and must be REFUSED — this is (T2), and (T1) alone cannot express it"
    );
}

/// **THE PRIVATE-PROMPT ARM ADMITS A MULTI-POSITION STATEMENT, AND LEAVES THE
/// TIE TO THE PROOF** (wire v30). Until the suffix tie this arm proved ONE
/// position and `shape_ok` refused a short `prompt_len` by name; the tie is the
/// teacher forcing that refusal was standing in for, and it is in the PROOF,
/// which `shape_ok` cannot see. So the statement screen accepts, and the
/// requirement is gated where it now lives:
/// `activation_leak::tests::a_private_short_prompt_proof_without_its_suffix_tie_is_refused_and_with_it_verifies`.
#[test]
fn the_private_prompt_arm_admits_a_multi_position_statement_and_leaves_the_tie_to_the_proof() {
    let base = whole_response_fixture();
    let s = base.dims.s();
    let ids = base.token_ids.clone();
    let base = whole_response_fx_with(&ids, s);
    let out = base.prove();
    let mut stmt = base.statement(&out);
    // The private arm's shape: no ids in the statement, `x0` hiding.
    stmt.token_ids = None;
    stmt.hiding = zkml_verifier::sound_inference::HidingPolicy::new(false, true);
    assert!(stmt.shape_ok(), "the one-position private statement is well shaped");
    stmt.prompt_len -= 1;
    stmt.response.insert(0, 0);
    assert!(
        stmt.shape_ok(),
        "a private-prompt statement claiming more than one position is well shaped since wire \
         v30 — see `SoundInferenceStatement::response`"
    );
    // …and it is still only a statement: the proof in hand has no suffix tie
    // (it is a public-arm proof, and a full-window one), so the boundary
    // refuses it.
    assert!(!crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof));
}

// T-SCR-2 (Y2): the bytes `LayerCapture::scrub_host` scrubs equal the bytes an
// independent census (`capture_bytes`, bucket `attn.pub` is public and not
// scrubbed) counts over the same captures, not a hand list of the calls.
#[test]
fn t_scr_2_scrub_count_equals_capture_census() {
    use crate::gpu_pipeline::SCRUB_BYTES_TL;
    use crate::resident::model::faithful_inference::{capture_bytes, MemAcc};
    let run = prove_realistic_nl(b"t-scr-2", 2);
    let mut caps = clone_caps(&run.out.caps);
    assert_eq!(caps.len(), 2, "two layers expected");
    let mut acc = MemAcc::default();
    caps.iter().for_each(|c| capture_bytes(c, &mut acc));
    let secret: usize = acc.0.iter().filter(|r| r.0 != "attn.pub").map(|r| r.1).sum();
    assert!(secret > 0, "census counted no secret bytes");
    assert!(acc.0.iter().any(|r| r.0 == "attn.pub" && r.1 > 0), "control bucket attn.pub is empty");
    let b0 = SCRUB_BYTES_TL.with(|c| c.get());
    caps.iter_mut().for_each(|c| c.scrub_host());
    let delta = (SCRUB_BYTES_TL.with(|c| c.get()) - b0) as usize;
    assert_eq!(delta, secret, "scrubbed bytes differ from the census of secret buckets");
    // Positive control: a census that leaves out 1 bucket must not match.
    let short: usize = acc.0.iter().filter(|r| r.0 != "attn.pub" && r.0 != "resid").map(|r| r.1).sum();
    assert_ne!(delta, short, "control: a census missing a bucket must differ");
}

// Control for T-SCR-2: a planted plain Vec that no scrubbing owner holds is
// not counted, and the same Vec through `scrub_plain` is counted and zeroed.
#[test]
fn t_scr_2_planted_plain_vec_is_counted_only_when_scrubbed() {
    use crate::gpu_pipeline::{scrub_plain, SCRUB_BYTES_TL};
    let mut planted: Vec<u64> = vec![0xA5A5_A5A5_A5A5_A5A5; 1000];
    let b0 = SCRUB_BYTES_TL.with(|c| c.get());
    assert!(planted.iter().all(|x| *x != 0), "planted secret missing");
    scrub_plain(&mut planted);
    let delta = SCRUB_BYTES_TL.with(|c| c.get()) - b0;
    assert_eq!(delta, 8000, "the planted Vec was not counted");
    assert!(planted.iter().all(|x| *x == 0), "the planted Vec was not zeroed");
}

#[cfg(all(feature = "stmt_dev", feature = "skel", feature = "cuda_kernels"))]
mod rsoff_f2;

/// Gap 3 (D-23N (1)): a forged `mlp.h_op_block` of 0 reached the
/// `scale::block_operand_fracs` assert through the exponent probe. It is
/// refused by name before the probe, resident and streamed; 3 and 256 too.
#[test]
fn a_forged_h_op_block_is_refused_by_name_before_the_probe() {
    // The serialization fixture's family: its h_s probe arm reached the assert.
    let fx = sound_fx_inputs();
    let w = fx.weights();
    let leaves: Vec<LayerLeafFracs> = w.iter().map(layer_leaf_fracs).collect();
    let mut out = fx.prove();
    assert!(out.verified, "control: the honest proof verifies");
    let honest = out.views[0].declared.clone();
    let constants: Vec<AttnConstantsRef<'_>> = out.views.iter().map(|v| v.constants()).collect();
    let b = out.proof.layers[0].mlp.mlp.h_op_block;
    assert!(zkml_reduction::scale::h_op_block_plausible(b), "control: honest block {b}");
    let (mut named, mut honest_ok) = (0usize, 0usize);
    for bad in [None, Some(0usize), Some(3), Some(256)] {
        out.proof.layers[0].mlp.mlp.h_op_block = bad.unwrap_or(b);
        let pb = crate::proof_wire::proof_to_bytes(&out.proof);
        let fetch = |i: usize| {
            let mut x = crate::proof_wire::proof_from_bytes(&pb).ok()?;
            (i < x.layers.len()).then(|| x.layers.swap_remove(i))
        };
        let n = out.proof.layers.len();
        for streamed in [false, true] {
            let src = match streamed {
                false => LayerSource::Resident(&out.proof.layers),
                true => LayerSource::Streamed { n, fetch: &fetch, probes: &[] },
            };
            let r = validate_exponents_declared(
                fx.x0_frac,
                std::slice::from_ref(&honest),
                &constants,
                &out.proof,
                &src,
                &leaves,
                &fx.rope_cfg,
                out.adims,
            );
            match (bad, r) {
                (None, r) => {
                    assert!(r.is_ok(), "control ({streamed}): the honest declaration validates: {r:?}");
                    honest_ok += 1;
                }
                (Some(x), Err(ExponentFault::Mismatch { site, .. })) => {
                    assert_eq!(site, "mlp.h_op_block", "block {x} ({streamed}): another name");
                    named += 1;
                }
                (Some(x), r) => panic!("block {x} ({streamed}): expected the named refusal, got {r:?}"),
            }
        }
    }
    assert_eq!((honest_ok, named), (2, 6), "every arm ran; every forged block refused by name");
}

mod q22_wo;
