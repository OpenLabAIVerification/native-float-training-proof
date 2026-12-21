//! **The public statement of a proven TRAINING STEP** — the training twin of
//! [`crate::sound_inference::SoundInferenceStatement`].
//!
//! # Why this type did not exist until now
//!
//! `sound_inference`'s module doc said, in as many words, that there is no
//! `TrainStepStatement` *deliberately*: `archive:verifier-boundary` §9(c) forbids
//! building one while unbound values remain, because a statement enshrines
//! whatever it carries as "public" — which is how `LayerLeafFracs` happened.
//!
//! That prohibition was about the FIELD LIST, and the field list has since been
//! re-checked value by value (`resident/model/train_sound.rs`'s table above
//! `TrainStepPublic`). Two entries remain trust boundaries and are marked as such
//! below; nothing else here is a value that arrives unchecked. The type does not
//! close those two. It makes them a list a reader can find in one place, which is
//! the same bargain the inference statement struck.
//!
//! # The field sweep — every field, one question
//!
//! *Out of process, with no caller, what stops a hostile value here?* The
//! categories are `sound_inference`'s: **DERIVED** (recomputed, never read) ·
//! **VALIDATED** (checked against something) · **ABSORBED-ONLY** (in the
//! Fiat–Shamir fingerprint, so a disagreement diverges challenges, but nothing
//! checks the value) · **(I)** (an input the auditor supplies from its own
//! knowledge — a stated trust boundary) · **UNCHECKED**.
//!
//! ## [`TrainStepStatement`]
//!
//! | field | class | what stops a hostile value |
//! |---|---|---|
//! | `pcs_queries` | **VALIDATED** | [`crate::sound_inference::MIN_PCS_QUERIES`] floor in [`TrainStepStatement::shape_ok`], and it is SPENT — the openings must match it. |
//! | `dims`, `n_layers` | **VALIDATED** (ceiling) **+ arity-pinned + (I)** | [`crate::sound_inference::MAX_LOG2_DIM`] on the `log2` fields; `n_layers` is pinned by `layers.len()`, the head counts by the per-layer root arities. The rest is the auditor's own description of the model, and a disagreement diverges every downstream arithmetic check. |
//! | `rope` | **VALIDATED (shape) + DERIVED (tables)** | The shape, `q_base` and `table_format` are held by [`TrainStepStatement::shape_ok`], and that is the WHOLE of the screen: the tables are recomputed from this field, and the exponent validator's RoPE rows compare `un_rope(&stmt.rope).tables()` against `un_rope(&stmt.rope).spec()`, which is an IDENTITY out of process. (In process the same rows compare the prover's captured table against the spec, which is a real check — an earlier version of this row and of `shape_ok`'s comment cited that as a backstop here. It is not one.) `theta_base` and `llama3_scaling` stay declared: they vary per checkpoint, and a wrong one is a wrong rotation that fails arithmetically. |
//! | `step` | **ABSORBED** and **SPENT** | In the metadata absorb, in the batch commitment's hash, and in the dataset schedule's position — so a wrong index is a wrong batch and a wrong shard slot, not a free label. |
//! | `tokens_digest`, `tokens_len` | **VALIDATED** | The opening handed to the verifier out of band must hash to them at `step`. |
//! | `lr`, `lr_frac` | **VALIDATED + ABSORBED** | `lr_is_wellformed` (non-zero, an exact dyadic at `lr_frac`) under the protocol policy, and absorbed. |
//! | `master_frac`, `softmax_frac` | **SPENT** | Both are cast/requant parameters the arguments discharge against; a wrong one fails arithmetically. |
//! | `x0_frac` | **(I) — a trust boundary, and the statement's own subject** | Layer 0's `attn.rms_in` row derives `in_frac` from it by EQUALITY, so a wrong value is a wrong STATEMENT rather than an accepted forgery. NET (2)'s only ungrounded exponent leaf — the same status it has on the inference side. |
//! | `head_rms` | **DERIVED (3 of 5) + ABSORBED** | `n_col`, `in_frac` and `eps_magnitude` by equality against the last layer's `x3` reveal; `r_frac` and `accuracy_bits` are absorbed and refused downstream (the forward `rowscale_reduce`, `check_rsqrt_approx`'s band). |
//! | `head_wide_exp` | **DERIVED** | The digit tables are rebuilt from the config; the config itself is held to the head's own exponent chain (`head.wide_exp`). |
//! | `sum_exp_int`, `sum_exp_field` | **VALIDATED** | `denominators_ok` plus the Σexp tie against the reveal in the proof. |
//! | `silu_format`, `silu_index` | **DERIVED + VALIDATED** | Unknown discriminant refused by `shape_ok`; both tables are rebuilt from the mathematical definition and the prover's gather tables are held to them. This is the field that replaced two `&dyn Fn(B) -> B` closures. |
//! | `emb_root`, `x_final_root`, `x0_root`, `layers[].roots` | **(I)** | They ARE the commitments being claimed; the openings must verify against them. Their canonical flattening is [`TrainStepStatement::input_roots`], which is what a run-level artefact must compare its declared inputs to. |
//! | `next_roots` | **(I) + SPENT** | The chain's output masters. Obligation 7 opens each at the published `W'` point, so unlike a root in a run file these are bound to the proof. |
//! | `layers` | **VALIDATED** (arity) | `proof.layers.len() == n_layers == layers.len()`, plus the per-layer arities. |
//!
//! ## [`TrainLayerStatement`]
//!
//! | field | class | what stops a hostile value |
//! |---|---|---|
//! | `roots` | **(I)** | The layer's seven master commitments, in the canonical order. |
//! | `declared` | **DERIVED** | `validate_exponent_rows` recomputes every field from `leaves`, the CERTIFIED row scales and `dims`, by equality except `mlp.h` / `layer.x3`, which are bounds paired with a maximal-tightening check. |
//! | `leaves`, `silu_leaf` | **(I) — a trust boundary** | Format metadata *about* the committed weights, not a consequence *of* them. Identical status, and identical wording, to the inference statement's: the auditor must read them off its own copy, and absorbing them makes the declaration part of the fingerprint without creating the missing proof. |
//! | `attn_rms`, `mlp_rms` | **DERIVED (3 of 5) + ABSORBED** | As `head_rms`. The row scales themselves are NOT here and could not be: the training path CERTIFIES them off the backward's own d-RMSNorm reveal, which is strictly stronger than the inference path's `attn_r` / `mlp_rf` — those are the `(X)`-list entries this type does not need. (They were inference STATEMENT fields when this row was written; `BREAK3_RIDERS.md` §2.7 moved them to `ModelSoundProof`, which changes where they leak, not whether they are certified.) |
//! | ~~`heads[].denom`, `denom_field`~~ | **DERIVED — the field is GONE** (2026-08-20) | `BREAK3_RIDERS.md` rider 2, applied to the training twin: `stark::attn::backward_ext::verify_attn_softmax_forward_close_ext` computes the per-row exp sums from the revealed deltas and uses those. The elementwise comparison against a statement copy is now an identity. (The CE head's `sum_exp_int` / `sum_exp_field` above are the SAME pattern at one site and are NOT yet derived — `S` values per step against this channel's `L·H·S`.) |
//! | `mlp_table_*`, `deriv_table_*` | **VALIDATED** | `check_table_spec` against a spec DERIVED from `silu_format` / `silu_index`, plus the alphabet tie between the two. |
//!
//! ## What is NOT here, and was in `TrainStepPublic`
//!
//! * `caps` — the prover's live forward witness. Gone; see `TrainLayerView`.
//! * the causal mask, `c_scale`, the RoPE cos/sin tables and the wide-exp digit
//!   tables — all four are pure functions of `dims` and `rope`, the training
//!   exponent validator already recomputes all four (`ExponentRows::TRAINING`'s
//!   `attn_public_constants`), and carrying them would give a forgery a target.
//! * `joins` — a PROTOCOL CONSTANT, not a declaration. `VerifyPolicy::PROTOCOL`
//!   and `::CHAINED` both refuse anything but `Joins::ALL`, so a statement field
//!   for it would have exactly one legal value and would only be a place for a
//!   weaker protocol to be requested. The auditor supplies `ALL`.
//! * `attn_r` / `mlp_rf` / `final_rf` — the inference path's three
//!   activation-derived row-scale vectors. The training path certifies them from
//!   the proof, so they are not a statement field at all.

use crate::sound_inference::{
    get_fev, get_u32v, put_fev, put_u32v, DeclaredFracs, Dims, LayerRoots, LeafFracs,
    RopeStatement, SiluIndex, MAX_LOG2_DIM, MIN_PCS_QUERIES, SILU_FORMAT_BF16, SILU_FORMAT_FP8,
};
use crate::wire::{self, Reader, WireError};
use crate::{Fe, Root};

/// **The transcript seed, as a PROTOCOL CONSTANT.**
///
/// `SOUND_INFERENCE_LABEL`'s docs record why a statement must not carry its own
/// label: it hands the prover a free re-randomisation of every challenge, which
/// is a Fiat–Shamir grinding handle. The training path never had a label field —
/// its label was a `const` in one binary — and naming it here is what keeps it
/// that way once there are two processes that must agree on it.
///
/// The bytes are the ones `zkml_train_run_prove` already used, so adopting this
/// constant moves no Fiat–Shamir image.
pub const TRAIN_STEP_LABEL: &[u8] = b"zkml-chained-training-run";

/// One RMSNorm site's public geometry.
///
/// Three of the five fields are DERIVED by equality against the reveal of the
/// buffer the site normalized; `r_frac` and `accuracy_bits` are absorbed and
/// refused downstream. See the field sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RmsParams {
    pub n_col: usize,
    pub in_frac: u32,
    pub r_frac: u32,
    pub eps_magnitude: u64,
    pub accuracy_bits: u32,
}

/// The LM head's wide-exponent configuration. The digit TABLES are derived from
/// it, so only these four integers cross.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct WideExpStatement {
    pub digit_bits: u32,
    pub num_digits: u32,
    pub frac_bits: u32,
    pub out_frac_bits: u32,
}

/// A prover-produced gather table, held to a DERIVED spec.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TableStatement {
    pub inputs: Vec<Fe>,
    pub outputs: Vec<Fe>,
}

/// One layer's public statement.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TrainLayerStatement {
    /// The seven master commitments, in the canonical order
    /// `[wq…, wo…, wk…, wv…, gate, up, down]`.
    pub roots: LayerRoots,
    pub declared: DeclaredFracs,
    pub leaves: LeafFracs,
    /// The SiLU table's own leaf exponent — the eighth entry of the prover-side
    /// `LayerLeafFracs`, which [`LeafFracs`] does not carry because the INFERENCE
    /// statement derives it from `silu_format`.
    ///
    /// It is carried here rather than derived, and the reason is a completeness
    /// one worth stating: the inference boundary can derive it because that path
    /// forces the public 256-entry table, while the training gates run a
    /// protocol fixture whose table is synthetic. Deriving would refuse those
    /// honestly-produced proofs. It sits in exactly the same trust class as
    /// `leaves` — declared, absorbed, and not a consequence of the commitment —
    /// and is listed with them rather than quietly beside them.
    pub silu_leaf: u32,
    pub attn_rms: RmsParams,
    pub mlp_rms: RmsParams,
    /// The forward SiLU gather table.
    pub mlp_table: TableStatement,
    /// …and the SiLU-DERIVATIVE table the backward gathered through.
    pub deriv_table: TableStatement,
}

/// Everything an auditor must be handed to check one proven SGD step.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TrainStepStatement {
    pub pcs_queries: usize,
    pub dims: Dims,
    pub n_layers: usize,
    pub rope: RopeStatement,
    pub step: u64,
    pub tokens_digest: Root,
    pub tokens_len: u64,
    pub lr: Fe,
    pub lr_frac: u32,
    pub master_frac: u32,
    pub softmax_frac: u32,
    pub x0_frac: u32,
    pub head_rms: RmsParams,
    pub head_wide_exp: WideExpStatement,
    pub sum_exp_int: Vec<u128>,
    pub sum_exp_field: Vec<Fe>,
    pub silu_format: u8,
    pub silu_index: SiluIndex,
    /// The TIED embedding/unembedding master.
    pub emb_root: Root,
    /// The `x_final` activation anchor.
    pub x_final_root: Root,
    /// The committed `x0` anchor the forward chain lands on. `None` only under a
    /// protocol with the chain switched off, which the policy refuses.
    pub x0_root: Option<Root>,
    /// The step's OUTPUT masters, in [`Self::input_roots`] order. `None` for an
    /// unchained step, which the CHAINED policy refuses.
    pub next_roots: Option<Vec<Root>>,
    pub layers: Vec<TrainLayerStatement>,
}

impl TrainStepStatement {
    /// **THE CANONICAL FLATTENING OF THE INPUT MASTERS**, matching
    /// `resident::model::train_sound::master_commitments_flat`: the tied embedding,
    /// then per layer `[wq…, wo…, wk…, wv…, gate, up, down]`.
    ///
    /// This is what makes a run artefact's `inputs` field checkable rather than
    /// declarative: an auditor compares this list against the roots the artefact
    /// declared, and the statement's roots are the ones the step's own openings
    /// verify against.
    pub fn input_roots(&self) -> Vec<Root> {
        let mut v = vec![self.emb_root];
        for l in &self.layers {
            v.extend(l.roots.wq.iter().copied());
            v.extend(l.roots.wo.iter().copied());
            v.extend(l.roots.wk.iter().copied());
            v.extend(l.roots.wv.iter().copied());
            v.push(l.roots.gate);
            v.push(l.roots.up);
            v.push(l.roots.down);
        }
        v
    }

    /// **A STRUCTURAL SCREEN, run before anything expensive.** Refuses only what
    /// can be refused from the statement alone; everything else is the
    /// reduction's job.
    ///
    /// The `pcs_queries` floor is the one clause with a measured history: on the
    /// inference side, before it existed, a proof file declaring `T = 1` — about
    /// `2^-1` soundness — passed every structural screen an auditor had and
    /// verified. The clause is `>=` for the three reasons
    /// [`MIN_PCS_QUERIES`] gives, and it does not make the parameter the
    /// auditor's; it makes the prover's freedom one-directional.
    pub fn shape_ok(&self) -> bool {
        if self.pcs_queries < MIN_PCS_QUERIES {
            return false;
        }
        let d = &self.dims;
        for v in [
            d.n_s_vars,
            d.n_model_vars,
            d.n_ff_vars,
            d.n_dim_vars,
            d.n_vocab_vars,
            self.rope.n_seq_vars,
            self.rope.n_dim_vars,
        ] {
            if v > MAX_LOG2_DIM {
                return false;
            }
        }
        // **THE FOUR CLAUSES THE INFERENCE SCREEN CARRIES AND THIS ONE DID NOT**
        // (red team round 17 sweep, 2026-08-21). `train_boundary::
        // verify_train_step_statement` runs a byte-for-byte copy of the inference
        // path's derive-do-not-declare block — `RopeConfig::tables`,
        // `wide_exp_tables_spec`, `c_scale_spec` — and every one of those aborts on
        // a shape the per-field ceilings above happily admit. Its own doc promises
        // "the same total-predicate contract the in-process verifier has"; these
        // are the clauses that make that true. Ported verbatim in effect from
        // `sound_inference::SoundInferenceStatement::{dims_within_ceiling,
        // shape_ok}`, which is where each one was measured:
        //
        //   * the RoPE tables are `2^(n_seq_vars + n_dim_vars)` elements EACH, so
        //     the per-field ceilings do NOT bound them. At 24/24 that is a
        //     `Vec::with_capacity(2^48)` twice — ~2.25 PB from a ~120-byte
        //     statement, i.e. an abort rather than a refusal. The sum cannot
        //     overflow here because the loop above already bounded both terms.
        //   * `stark::layer_ext::attn_exp_cfg` opens with
        //     `assert!(n_dim_vars % 2 == 0, ...)` — an `assert!`, not a
        //     `debug_assert!`, so an odd `n_dim_vars` PANICS IN RELEASE inside the
        //     auditor.
        //   * `n_dim_vars == 0` gives an empty RoPE table and trips `matmul`'s own
        //     `assert_eq!` on the evals length, also in release.
        //   * the rope shape and `q_base` are DERIVABLE from `dims`; left free, a
        //     prover picks the rotation grid — a re-split
        //     `(n_seq_vars+1, n_dim_vars-1)` satisfies every downstream length pin
        //     with a DIFFERENT rotation.
        //
        // **THERE IS NO FALLBACK BEHIND THESE LINES, and an earlier draft of this
        // comment said there was.** It named "the exponent validator's RoPE rows"
        // as a downstream screen on the rotation grid. That is true IN PROCESS and
        // a TAUTOLOGY out of process, which is the case this type exists for:
        // `validate_exponent_rows` refuses when `ac.rope_c != rope_cfg.spec().cos`
        // (`resident/model/sound.rs:800`), and in process `ac.rope_c` is the
        // PROVER's captured table (`cap.attn_cap.rope_c`), so the comparison has
        // two independent sides. At the auditor boundary
        // `train_boundary::verify_train_step_statement` fills `AttnConstantsRef
        // { rope_c }` from `un_rope(&stmt.rope).tables()` and passes that same
        // `rope_cfg` as `TrainStepPublic::rope_cfg` — so the row compares
        // `rope_cfg.tables()` against `rope_cfg.spec()`, both sides derived from
        // `stmt.rope`, and it holds for EVERY grid the prover names. These six
        // disjuncts are therefore the ONLY screen on the training rope grid, and
        // `train_shape_ok_refuses_every_clause` below is what keeps them one.
        if self.rope.n_seq_vars + self.rope.n_dim_vars > MAX_LOG2_DIM
            || self.rope.n_seq_vars != d.n_s_vars
            || self.rope.n_dim_vars != d.n_dim_vars
            || self.rope.q_base != 0
            || d.n_dim_vars == 0
            || d.n_dim_vars % 2 != 0
        {
            return false;
        }
        // **THE ROPE TABLE FORMAT IS A DISCRIMINANT, AND IT HAD NO SCREEN**
        // (found 2026-08-22 while writing the per-clause gate below).
        // `zkml_reduction::verifier_boundary::un_rope` is TOTAL on this byte —
        // `1 => Bf16, _ => Fp8` — and it is the only consumer, so without this
        // clause 255 of the 256 values name Fp8 and the statement has 255
        // spellings for one meaning. That is exactly the defect the
        // `silu_format` clause four lines down refuses, at the field whose own
        // doc says "so a format swap cannot pass silently through the boundary".
        //
        // It is NOT a wrong-output-verifies hole: the arithmetic runs against
        // the DERIVED tables, so a mis-declaration fails downstream. What it is
        // is malleability of the DECLARATION — a step artefact carries this blob
        // opaquely and a prover that can re-spell a verified statement 254 ways
        // can re-spell its digest 254 ways, while `no_two_byte_strings_decode_
        // to_the_same_train_step_statement` proves only that the DECODER is
        // injective, which it is.
        //
        // **THE INFERENCE TWIN HAD THE SAME GAP; IT IS CLOSED** —
        // `SoundInferenceStatement::shape_ok` screened `silu_format` per layer
        // and did not screen `rope.table_format`. Same clause, same reasoning,
        // landed 2026-08-25 with its own arm.
        if self.rope.table_format > 1 {
            return false;
        }
        // The head geometry, and the GQA divisibility the whole per-head indexing
        // rests on. `nq % nkv != 0` reaches an integer division in every consumer.
        if d.n_q_heads == 0 || d.n_kv_heads == 0 || d.n_q_heads % d.n_kv_heads != 0 {
            return false;
        }
        if self.silu_format != SILU_FORMAT_FP8 && self.silu_format != SILU_FORMAT_BF16 {
            return false;
        }
        if self.n_layers == 0 || self.n_layers != self.layers.len() {
            return false;
        }
        // The batch's declared length must be the sequence length the dims claim,
        // and the per-layer arities must be the head counts. Neither is redundant
        // with Fiat-Shamir: they bound the work a malformed statement can make the
        // auditor do before it is refused, and round 12 established that an abort
        // and a refusal are the same log line and completely different facts.
        if self.tokens_len != 1u64 << d.n_s_vars {
            return false;
        }
        let seq = 1usize << d.n_s_vars;
        if self.sum_exp_int.len() != seq || self.sum_exp_field.len() != seq {
            return false;
        }
        for l in &self.layers {
            if l.roots.wq.len() != d.n_q_heads
                || l.roots.wo.len() != d.n_q_heads
                || l.roots.wk.len() != d.n_kv_heads
                || l.roots.wv.len() != d.n_kv_heads
                || l.declared.num.len() != d.n_q_heads
                || l.leaves.wq.len() != d.n_q_heads
                || l.leaves.wo.len() != d.n_q_heads
                || l.leaves.wk.len() != d.n_kv_heads
                || l.leaves.wv.len() != d.n_kv_heads
            {
                return false;
            }
            if l.mlp_table.inputs.len() != l.mlp_table.outputs.len()
                || l.deriv_table.inputs.len() != l.deriv_table.outputs.len()
                || l.mlp_table.inputs.is_empty()
                || l.deriv_table.inputs.is_empty()
            {
                return false;
            }
        }
        if let Some(n) = &self.next_roots {
            if n.len() != self.input_roots().len() {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// the wire
// ---------------------------------------------------------------------------

impl RmsParams {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_usize(w, self.n_col);
        wire::put_u32(w, self.in_frac);
        wire::put_u32(w, self.r_frac);
        wire::put_u64(w, self.eps_magnitude);
        wire::put_u32(w, self.accuracy_bits);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(RmsParams {
            n_col: r.usize()?,
            in_frac: r.u32()?,
            r_frac: r.u32()?,
            eps_magnitude: r.u64()?,
            accuracy_bits: r.u32()?,
        })
    }
}

impl WideExpStatement {
    fn put(&self, w: &mut Vec<u8>) {
        wire::put_u32(w, self.digit_bits);
        wire::put_u32(w, self.num_digits);
        wire::put_u32(w, self.frac_bits);
        wire::put_u32(w, self.out_frac_bits);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(WideExpStatement {
            digit_bits: r.u32()?,
            num_digits: r.u32()?,
            frac_bits: r.u32()?,
            out_frac_bits: r.u32()?,
        })
    }
}

impl TableStatement {
    fn put(&self, w: &mut Vec<u8>) {
        put_fev(w, &self.inputs);
        put_fev(w, &self.outputs);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(TableStatement { inputs: get_fev(r)?, outputs: get_fev(r)? })
    }
}

impl TrainLayerStatement {
    fn put(&self, w: &mut Vec<u8>) {
        self.roots.put(w);
        self.declared.put(w);
        self.leaves.put(w);
        wire::put_u32(w, self.silu_leaf);
        self.attn_rms.put(w);
        self.mlp_rms.put(w);
        self.mlp_table.put(w);
        self.deriv_table.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(TrainLayerStatement {
            roots: LayerRoots::get(r)?,
            declared: DeclaredFracs::get(r)?,
            leaves: LeafFracs::get(r)?,
            silu_leaf: r.u32()?,
            attn_rms: RmsParams::get(r)?,
            mlp_rms: RmsParams::get(r)?,
            mlp_table: TableStatement::get(r)?,
            deriv_table: TableStatement::get(r)?,
        })
    }
}

impl TrainStepStatement {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        wire::put_usize(&mut w, self.pcs_queries);
        self.dims.put(&mut w);
        wire::put_usize(&mut w, self.n_layers);
        self.rope.put(&mut w);
        wire::put_u64(&mut w, self.step);
        wire::put_arr32(&mut w, &self.tokens_digest);
        wire::put_u64(&mut w, self.tokens_len);
        wire::put_u64(&mut w, self.lr);
        wire::put_u32(&mut w, self.lr_frac);
        wire::put_u32(&mut w, self.master_frac);
        wire::put_u32(&mut w, self.softmax_frac);
        wire::put_u32(&mut w, self.x0_frac);
        self.head_rms.put(&mut w);
        self.head_wide_exp.put(&mut w);
        wire::put_vec(&mut w, &self.sum_exp_int, |w, x| wire::put_u128(w, *x));
        put_fev(&mut w, &self.sum_exp_field);
        wire::put_u8(&mut w, self.silu_format);
        wire::put_u32(&mut w, self.silu_index.gate_frac);
        wire::put_i64(&mut w, self.silu_index.gate_shift);
        wire::put_arr32(&mut w, &self.emb_root);
        wire::put_arr32(&mut w, &self.x_final_root);
        wire::put_opt(&mut w, &self.x0_root, |w, x| wire::put_arr32(w, x));
        wire::put_opt(&mut w, &self.next_roots, |w, v| {
            wire::put_vec(w, v, |w, x| wire::put_arr32(w, x))
        });
        wire::put_vec(&mut w, &self.layers, |w, l| l.put(w));
        w
    }

    /// Total: never panics, and refuses trailing bytes. A statement with a
    /// payload stapled to the end is not the statement it decodes to.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        let out = TrainStepStatement {
            pcs_queries: r.usize()?,
            dims: Dims::get(&mut r)?,
            n_layers: r.usize()?,
            rope: RopeStatement::get(&mut r)?,
            step: r.u64()?,
            tokens_digest: r.arr32()?,
            tokens_len: r.u64()?,
            lr: r.u64()?,
            lr_frac: r.u32()?,
            master_frac: r.u32()?,
            softmax_frac: r.u32()?,
            x0_frac: r.u32()?,
            head_rms: RmsParams::get(&mut r)?,
            head_wide_exp: WideExpStatement::get(&mut r)?,
            sum_exp_int: r.vec(|r| r.u128())?,
            sum_exp_field: get_fev(&mut r)?,
            silu_format: r.u8()?,
            silu_index: SiluIndex { gate_frac: r.u32()?, gate_shift: r.i64()? },
            emb_root: r.arr32()?,
            x_final_root: r.arr32()?,
            x0_root: r.opt(|r| r.arr32())?,
            next_roots: r.opt(|r| r.vec(|r| r.arr32()))?,
            layers: r.vec(TrainLayerStatement::get)?,
        };
        r.finish()?;
        Ok(out)
    }
}

// `get_u32v` / `put_u32v` are re-exported by the sibling module and used by the
// `LeafFracs` / `DeclaredFracs` codecs this module calls; naming them here keeps
// the dependency visible rather than implicit.
#[allow(dead_code)]
fn _uses(w: &mut Vec<u8>, r: &mut Reader<'_>) -> Result<(), WireError> {
    put_u32v(w, &[]);
    let _ = get_u32v(r)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// GATES
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest statement [`TrainStepStatement::shape_ok`] ACCEPTS.
    ///
    /// Built by hand rather than by `Default::default()` on purpose, exactly as
    /// `sound_inference::minimal_shape_ok_statement` is: the default has
    /// `n_dim_vars = 0`, `pcs_queries = 0`, no layers and an empty `next_roots`,
    /// so it is refused by four separate clauses and every mutation below would
    /// pass vacuously against it.
    fn minimal_train_statement() -> TrainStepStatement {
        let root = |b: u8| [b; 32];
        let n_q = 2usize;
        let n_kv = 1usize;
        let n_s_vars = 1usize;
        let layer = TrainLayerStatement {
            roots: LayerRoots {
                wq: vec![root(1); n_q],
                wo: vec![root(2); n_q],
                wk: vec![root(3); n_kv],
                wv: vec![root(4); n_kv],
                gate: root(5),
                up: root(6),
                down: root(7),
            },
            declared: DeclaredFracs { num: vec![0; n_q], ..Default::default() },
            leaves: LeafFracs {
                wq: vec![0; n_q],
                wo: vec![0; n_q],
                wk: vec![0; n_kv],
                wv: vec![0; n_kv],
                gate: 0,
                up: 0,
                down: 0,
            },
            silu_leaf: 0,
            attn_rms: RmsParams::default(),
            mlp_rms: RmsParams::default(),
            mlp_table: TableStatement { inputs: vec![0], outputs: vec![0] },
            deriv_table: TableStatement { inputs: vec![0], outputs: vec![0] },
        };
        let mut s = TrainStepStatement {
            pcs_queries: MIN_PCS_QUERIES,
            dims: Dims {
                n_s_vars,
                n_model_vars: 2,
                n_ff_vars: 3,
                n_dim_vars: 2,
                n_q_heads: n_q,
                n_kv_heads: n_kv,
                n_vocab_vars: 4,
            },
            n_layers: 1,
            rope: RopeStatement {
                n_seq_vars: n_s_vars,
                n_dim_vars: 2,
                q_base: 0,
                theta_base: 10_000.0,
                llama3_scaling: None,
                table_format: 1,
            },
            step: 0,
            tokens_digest: root(8),
            tokens_len: 1u64 << n_s_vars,
            lr: 1,
            lr_frac: 0,
            master_frac: 20,
            softmax_frac: 12,
            x0_frac: 8,
            head_rms: RmsParams::default(),
            head_wide_exp: WideExpStatement::default(),
            sum_exp_int: vec![0; 1 << n_s_vars],
            sum_exp_field: vec![0; 1 << n_s_vars],
            silu_format: SILU_FORMAT_FP8,
            silu_index: SiluIndex::default(),
            emb_root: root(9),
            x_final_root: root(10),
            x0_root: Some(root(11)),
            next_roots: None,
            layers: vec![layer],
        };
        s.next_roots = Some(vec![root(12); s.input_roots().len()]);
        s
    }

    /// Re-shape every per-head list to whatever `dims` now says, and re-length
    /// `next_roots` to match. The head-count clauses cannot be exercised without
    /// it: bumping `n_q_heads` alone trips the layer-arity clauses too, so the
    /// refusal would prove nothing about the clause under test.
    fn refit_heads(s: &mut TrainStepStatement) {
        let (nq, nkv) = (s.dims.n_q_heads, s.dims.n_kv_heads);
        for l in &mut s.layers {
            l.roots.wq.resize(nq, [1u8; 32]);
            l.roots.wo.resize(nq, [2u8; 32]);
            l.roots.wk.resize(nkv, [3u8; 32]);
            l.roots.wv.resize(nkv, [4u8; 32]);
            l.declared.num.resize(nq, 0);
            l.leaves.wq.resize(nq, 0);
            l.leaves.wo.resize(nq, 0);
            l.leaves.wk.resize(nkv, 0);
            l.leaves.wv.resize(nkv, 0);
        }
        let n = s.input_roots().len();
        s.next_roots = Some(vec![[12u8; 32]; n]);
    }

    /// **ONE NEGATIVE ARM PER CLAUSE OF [`TrainStepStatement::shape_ok`].**
    ///
    /// The screen had exactly ONE assertion anywhere in the tree before this
    /// gate, and it was POSITIVE (`train_boundary`'s
    /// `a_train_step_statement_round_trips_and_passes_its_own_screen`). A
    /// mutation tier over the 08-19 window produced **10 survivors** here — every
    /// `||` in the rope block flips to `&&` and nothing fails — and the audit
    /// that followed found the same is true of every other disjunct in the
    /// function, because nothing had ever asked it to refuse anything.
    ///
    /// Each arm below violates ONE clause and nothing else, so deleting that
    /// clause turns that arm red and only that arm. The exceptions are marked
    /// SUBSUMED and explained where they appear.
    #[test]
    fn train_shape_ok_refuses_every_clause() {
        // LIVENESS FIRST. Without this the whole table can pass by accident.
        assert!(minimal_train_statement().shape_ok(), "control: the honest shape is accepted");
        for f in [SILU_FORMAT_FP8, SILU_FORMAT_BF16] {
            let mut s = minimal_train_statement();
            s.silu_format = f;
            assert!(s.shape_ok(), "silu_format {f} names a real public table and must pass");
        }
        for tf in [0u8, 1] {
            let mut s = minimal_train_statement();
            s.rope.table_format = tf;
            assert!(s.shape_ok(), "rope table_format {tf} names a real RopeTableFormat");
        }
        // The floor is a floor, not an equality — MIN_PCS_QUERIES's own policy.
        for t in [MIN_PCS_QUERIES, MIN_PCS_QUERIES + 1, 1024] {
            let mut s = minimal_train_statement();
            s.pcs_queries = t;
            assert!(s.shape_ok(), "pcs_queries = {t} is at or above the floor");
        }

        type M = fn(&mut TrainStepStatement);
        let arms: &[(&str, M)] = &[
            // --- the soundness parameter ---
            ("pcs_queries below the protocol floor", |s| s.pcs_queries = MIN_PCS_QUERIES - 1),
            // --- the per-field ceiling loop ---
            // Three of the seven entries are isolable by OUTCOME; the other four
            // (`n_s_vars`, `n_dim_vars` and their two rope twins) are SUBSUMED —
            // the rope block below forces rope == dims and bounds the SUM, so no
            // statement can violate only one of them. Their live role is the
            // OVERFLOW GUARD, which the `usize::MAX` arm two lines down is what
            // actually gates: `||` short-circuits, so without the loop the sum
            // `usize::MAX + 2` is evaluated and PANICS in a debug build.
            ("n_model_vars over MAX_LOG2_DIM", |s| s.dims.n_model_vars = MAX_LOG2_DIM + 1),
            ("n_ff_vars over MAX_LOG2_DIM", |s| s.dims.n_ff_vars = MAX_LOG2_DIM + 1),
            ("n_vocab_vars over MAX_LOG2_DIM", |s| s.dims.n_vocab_vars = MAX_LOG2_DIM + 1),
            ("n_s_vars over MAX_LOG2_DIM (SUBSUMED by the rope sum)", |s| {
                s.dims.n_s_vars = MAX_LOG2_DIM + 1;
                s.rope.n_seq_vars = MAX_LOG2_DIM + 1;
            }),
            ("n_dim_vars over MAX_LOG2_DIM (SUBSUMED by the rope sum)", |s| {
                s.dims.n_dim_vars = MAX_LOG2_DIM + 1;
                s.rope.n_dim_vars = MAX_LOG2_DIM + 1;
            }),
            // THE OVERFLOW GUARD, executed — one arm per subsumed PAIR. A
            // refusal here, not a panic. MEASURED: deleting both `n_s_vars`
            // entries from the array turns the first of these into
            // `panicked at train_step.rs:276: attempt to add with overflow`.
            ("rope n_seq at usize::MAX — the sum would wrap", |s| {
                s.dims.n_s_vars = usize::MAX;
                s.rope.n_seq_vars = usize::MAX;
            }),
            ("rope n_dim at usize::MAX — the sum would wrap", |s| {
                s.dims.n_dim_vars = usize::MAX;
                s.rope.n_dim_vars = usize::MAX;
            }),
            // --- the rope block, six disjuncts ---
            // Isolable: both fields are under the per-field ceiling and equal to
            // dims, so only the SUM clause can be refusing.
            ("rope sum over MAX_LOG2_DIM with both fields under it", |s| {
                s.dims.n_s_vars = 4;
                s.rope.n_seq_vars = 4;
                s.dims.n_dim_vars = 22;
                s.rope.n_dim_vars = 22;
                s.tokens_len = 1 << 4;
                s.sum_exp_int = vec![0; 16];
                s.sum_exp_field = vec![0; 16];
            }),
            ("rope n_seq_vars disagrees with dims", |s| s.rope.n_seq_vars += 1),
            ("rope n_dim_vars disagrees with dims", |s| s.rope.n_dim_vars += 2),
            // THE FORGERY THE COMMENT IS ABOUT: a re-split of the SAME grid.
            // Every downstream length pin is at `n_seq_vars + n_dim_vars`, which
            // this preserves, and the rotation it names is a different one.
            ("the rotation grid re-split as (n_seq+1, n_dim-1)", |s| {
                s.rope.n_seq_vars += 1;
                s.rope.n_dim_vars -= 1;
            }),
            ("nonzero q_base", |s| s.rope.q_base = 7),
            // Even, so the parity clause is NOT what refuses this one.
            ("n_dim_vars = 0", |s| {
                s.dims.n_dim_vars = 0;
                s.rope.n_dim_vars = 0;
            }),
            // Nonzero, so the emptiness clause is NOT what refuses this one.
            ("odd n_dim_vars", |s| {
                s.dims.n_dim_vars = 3;
                s.rope.n_dim_vars = 3;
            }),
            // --- head geometry: the GQA division guard ---
            ("n_q_heads = 0", |s| {
                s.dims.n_q_heads = 0;
                refit_heads(s);
            }),
            // `n_q_heads % 0` is a DIVIDE BY ZERO; `||` short-circuits, so this
            // clause is what keeps the next one from aborting the auditor.
            ("n_kv_heads = 0 — the divisor", |s| {
                s.dims.n_kv_heads = 0;
                refit_heads(s);
            }),
            ("n_q_heads not a multiple of n_kv_heads", |s| {
                s.dims.n_q_heads = 3;
                s.dims.n_kv_heads = 2;
                refit_heads(s);
            }),
            // --- the nonlinearity discriminant ---
            ("an unknown silu_format", |s| s.silu_format = 2),
            // The sibling discriminant, found by writing this table: `un_rope`
            // is total on it, so every value but 0 and 1 was a second spelling
            // of Fp8.
            ("an unknown rope table_format", |s| s.rope.table_format = 2),
            ("rope table_format = u8::MAX", |s| s.rope.table_format = u8::MAX),
            ("silu_format = u8::MAX", |s| s.silu_format = u8::MAX),
            // --- the layer count ---
            ("n_layers = 0", |s| {
                s.n_layers = 0;
                s.layers.clear();
                s.next_roots = Some(vec![[12u8; 32]; 1]);
            }),
            ("n_layers disagrees with layers.len()", |s| s.n_layers = 2),
            // --- the batch length ---
            ("tokens_len is not 1 << n_s_vars", |s| s.tokens_len += 1),
            ("tokens_len = 0", |s| s.tokens_len = 0),
            // --- the per-position CE denominators ---
            ("sum_exp_int is short", |s| { s.sum_exp_int.pop(); }),
            ("sum_exp_int is long", |s| s.sum_exp_int.push(0)),
            ("sum_exp_field is short", |s| { s.sum_exp_field.pop(); }),
            ("sum_exp_field is long", |s| s.sum_exp_field.push(0)),
            // --- the nine per-layer arities ---
            // Each grows a list, so each also grows `input_roots()`; `next_roots`
            // is dropped so the LAST clause of the function cannot be the one
            // refusing. (`None` is legal here — the CHAINED policy refuses it
            // downstream, which is a different screen.)
            ("roots.wq arity", |s| { s.layers[0].roots.wq.push([1; 32]); s.next_roots = None }),
            ("roots.wo arity", |s| { s.layers[0].roots.wo.push([2; 32]); s.next_roots = None }),
            ("roots.wk arity", |s| { s.layers[0].roots.wk.push([3; 32]); s.next_roots = None }),
            ("roots.wv arity", |s| { s.layers[0].roots.wv.push([4; 32]); s.next_roots = None }),
            ("declared.num arity", |s| s.layers[0].declared.num.push(0)),
            ("leaves.wq arity", |s| s.layers[0].leaves.wq.push(0)),
            ("leaves.wo arity", |s| s.layers[0].leaves.wo.push(0)),
            ("leaves.wk arity", |s| s.layers[0].leaves.wk.push(0)),
            ("leaves.wv arity", |s| s.layers[0].leaves.wv.push(0)),
            // --- the two gather tables ---
            ("mlp_table inputs longer than outputs", |s| s.layers[0].mlp_table.inputs.push(0)),
            ("mlp_table outputs longer than inputs", |s| s.layers[0].mlp_table.outputs.push(0)),
            ("deriv_table inputs longer than outputs", |s| s.layers[0].deriv_table.inputs.push(0)),
            ("deriv_table outputs longer than inputs", |s| s.layers[0].deriv_table.outputs.push(0)),
            // Lengths still AGREE, so the two clauses above are not what refuses.
            ("an empty mlp_table", |s| s.layers[0].mlp_table = TableStatement::default()),
            ("an empty deriv_table", |s| s.layers[0].deriv_table = TableStatement::default()),
            // --- the chained outputs ---
            ("next_roots shorter than the input masters", |s| {
                s.next_roots.as_mut().unwrap().pop();
            }),
            ("next_roots longer than the input masters", |s| {
                s.next_roots.as_mut().unwrap().push([12; 32]);
            }),
        ];

        for (name, mutate) in arms {
            let mut s = minimal_train_statement();
            mutate(&mut s);
            assert!(!s.shape_ok(), "shape_ok must refuse: {name}");
        }
    }
}
