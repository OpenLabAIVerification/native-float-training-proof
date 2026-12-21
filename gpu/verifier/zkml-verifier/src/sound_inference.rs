//! The public statement of the **sound resident inference** path — the verifier
//! behind the 259x headline (`zkml_proto::resident::model::sound::verify_model_sound`).
//!
//! # What this replaces
//!
//! Before the boundary, that verifier's signature was:
//!
//! ```text
//! pub fn verify_model_sound(
//!     pcs: &LigeroPcs,
//!     ...
//!     committed: &[LayerCommitted],   // <- each element owns a LigeroProverState
//!     caps: &[LayerCapture],          //    and a DeviceResident GPU handle
//!     ...                             // <- the prover's ENTIRE forward witness
//!     silu_specs: &[&dyn Fn(B) -> B], // <- closures; no wire representation exists
//!     ...
//! ) -> bool
//! ```
//!
//! and its only production caller was the PROVER itself
//! (`resident/model/sound.rs`, inside `prove_model_sound`), passing its own live
//! objects. Every value the body actually read turned out to be public or
//! checked — but nothing structural said so, and "a new field gets read out of
//! the capture" was a one-line change away at all times.
//!
//! [`SoundInferenceStatement`] is the same information with the handles removed.
//! It is what a verifier on another machine would be sent.
//!
//! # Derived, not declared
//!
//! Seven values the old signature carried are ABSENT here on purpose, because the
//! verifier already recomputes them from a smaller seed and carrying them would
//! only give a forgery a target:
//!
//! | value | derived from | recomputation site (prover crate) |
//! |---|---|---|
//! | causal `mask` | *nothing — RETIRED* | evaluated in closed form from `dims` at the one site that reads it (`resident::attn::sound::causal_mask_mle`); no table is built on either side |
//! | `c_scale` | `dims` | `resident::attn::sound::c_scale_spec` |
//! | wide-exp digit `tables` | `dims` | `resident::attn::sound::wide_exp_tables_spec` |
//! | `rope_c` / `rope_s` | [`RopeStatement`] | `RopeConfig::tables`, compared in `validate_exponent_rows` |
//! | the 256-entry SiLU table | [`LayerStatement::silu_format`] | `resident::mlp::sound::silu_public_table` |
//! | the SiLU table's leaf exponent | the derived table | `scale::leaf_frac` |
//!
//! # Declared, and NOT derived — read this before trusting the type
//!
//! Being a field of a struct called "statement" does not make a value public.
//! The following entries are prover-chosen data the verifier consumes, and each
//! is a live entry in `archive:verifier-boundary`'s ranked (X) list:
//!
//! * ~~`LayerStatement::attn_r` / `LayerStatement::mlp_rf` /
//!   `SoundInferenceStatement::final_rf`~~ — **RELOCATED 2026-08-20**
//!   (`BREAK3_RIDERS.md` §2.7). The three RMSNorm row scales are gone from the
//!   statement and live on `zkml_reduction::resident::model::sound::ModelSoundProof`.
//!   They are still activation-derived and still not certified to be
//!   `1/sqrt(mean x^2)` at protocol version 0 — the relocation buys PRIVACY, not
//!   soundness: a value in the statement is what a recursive wrapper's outer proof
//!   asserts in the clear forever, a value in the proof is an input the outer
//!   verifier consumes and discards. `(2L+1)·S` field elements left the statement,
//!   1.031 MiB at L=16 seq 4096. Every check they had came with them: the arity
//!   pins now live at the three consuming sites (`verify_resident_head_sound`'s
//!   `rf.len() != s` and `verify_rowscale_reduce`'s
//!   `scale.len() != 1 << n_row_vars`), the positivity/dyadicity screen now runs
//!   at each of the three consuming sites — `public_params_match_specs` for
//!   `attn_r`, `verify_mlp_half_sound_general` for `mlp_rf`, and
//!   `verify_resident_head_sound` for `final_rf` — and the Fiat-Shamir absorb is
//!   byte-identical. (This line used to say the screens were "unmoved". True of
//!   `attn_r` and `final_rf`; FALSE of `mlp_rf`, which had no screen at all until
//!   2026-08-22 — a zero entry deleted that layer's MLP for a token row.) The
//!   certificate that
//!   makes the move a net gain is `zkml_proto::rowscale_certify`, wired at all
//!   three sites behind `ZKML_ROWSCALE_CERT` (`BREAK3_RIDERS.md` §9.1).
//! * ~~`HeadSoftmax::denom` / `denom_field`~~ — **CLOSED 2026-08-20**
//!   (`BREAK3_RIDERS.md` rider 2). The per-row softmax denominators are gone from
//!   the type. Since the wide-exp delta reveal the verifier reconstructs every
//!   softmax numerator as a concrete integer, so it DERIVES the denominators from
//!   `proof.rho` (`stark::wide_exp_ext::exp_denominators`) instead of being
//!   handed a copy it then compared against its own sum. Transcript-neutral — the
//!   requant absorbs the same `d_int` — and it deletes the largest
//!   activation-derived channel in the statement (48 MiB at L=16 seq 4096).
//! * [`LayerStatement::mlp_table_inputs`] / [`LayerStatement::mlp_table_outputs`]
//!   — likewise: the gather table is prover-produced
//!   data, held to a spec by `check_table_spec`, and shipped out-of-band.
//! * ~~`LayerStatement::silu_table`~~ — **CLOSED 2026-08-04.** The 256-entry array
//!   is gone from the statement. [`LayerStatement::silu_format`] names WHICH public
//!   nonlinearity was used and the verifier rebuilds it from the mathematical
//!   definition; see that field's docs for why a one-byte selector is a derivation
//!   and not a relabelled free parameter.
//! * [`SoundInferenceStatement::pcs_queries`] — the Ligero soundness parameter.
//!   Public in principle; chosen by the prover process in practice, because the
//!   prover constructs the `LigeroPcs` it then hands the verifier. An auditor must
//!   supply its own. **FLOOR-BOUNDED 2026-08-05:** [`SoundInferenceStatement::shape_ok`]
//!   now refuses `pcs_queries < `[`MIN_PCS_QUERIES`]. Before that clause the only
//!   refusal in the whole stack was `queries == 0`, so a proof file declaring
//!   `T = 1` — about `2^-1` soundness — passed every structural screen and
//!   verified. The clause does not make the parameter the auditor's; it makes the
//!   prover's freedom one-directional.

//! # THE FIELD SWEEP — 2026-08-05
//!
//! The list above says which fields are *not* what they look like. This table is
//! the complete version: **every** field, asked one question — *out of process,
//! with no caller, what stops a hostile value here?*
//!
//! It exists because the `pcs_queries` defect was the THIRD incarnation of one
//! bug in one primitive, and the pattern was never "somebody wrote a bad check",
//! it was "nobody asked the question of the next field along".
//!
//! Categories: **DERIVED** (recomputed, never read) · **VALIDATED** (checked
//! against something) · **ABSORBED-ONLY** (in the Fiat–Shamir fingerprint, so a
//! disagreement diverges challenges, but nothing checks the value itself) ·
//! **(I)** (an input the auditor must supply from its own knowledge — a stated
//! trust boundary, not a hole) · **UNCHECKED**.
//!
//! ## [`SoundInferenceStatement`]
//!
//! | field | class | what stops a hostile value |
//! |---|---|---|
//! | `pcs_queries` | **VALIDATED** (2026-08-05) | [`MIN_PCS_QUERIES`] floor in [`SoundInferenceStatement::shape_ok`], plus it is SPENT: `proof.cols.len() != queries` refuses. Was UNCHECKED — `T = 1` verified out of process at ~2^-1. |
//! | ~~`transcript_label`~~ | **DERIVED — the field is GONE** (2026-08-05) | The auditor seeds from [`SOUND_INFERENCE_LABEL`], a protocol constant. Was the one live UNCHECKED field, and a Fiat–Shamir grinding handle; see that constant's docs for the executed measurement and for why the field was deleted rather than equality-checked. |
//! | `dims` | **VALIDATED** (ceiling) **+ part arity-pinned + (I)** | [`MAX_LOG2_DIM`] on all five `log2` fields (2026-08-05). `n_s_vars` is pinned by the proof's `final_rf.len() == 1 << n_s_vars` (a `shape_ok` clause until §2.7 moved the vector; now checked by `resident::head::sound::verify_resident_head_sound`, which is the site that consumes it); `n_q_heads`/`n_kv_heads` by the roots/leaves/heads arities. `n_model_vars`/`n_ff_vars`/`n_vocab_vars` are NOT arity-pinned: they are the auditor's own description of the model, and a disagreement diverges every downstream arithmetic check. |
//! | `rope` | **DERIVED + VALIDATED** (ceiling, shape, discriminant) | The cos/sin tables are recomputed from it and compared in `validate_exponent_rows`; `table_format`'s round trip is gated (the missing arm was FOUND by mutation) and, since 2026-08-25, its RANGE is screened by [`SoundInferenceStatement::shape_ok`] — `un_rope` is total on that byte, so 255 of 256 values were a second spelling of Fp8 and a verified statement was re-spellable 254 ways. Both exponents ceiling-bounded — they were an unbounded allocation. |
//! | `x0_root` | **(I)** | Nothing in band, by design: it IS the commitment to the input being claimed. The chain must land on it and the opening must verify. |
//! | `x0_frac` | **(I) — a trust boundary, and the statement's own subject** | Layer 0's `attn.rms_in` row derives `in_frac` from it by EQUALITY, so a wrong value is a wrong STATEMENT rather than an accepted forgery. Over-declaring costs `2·Δ` bits of layer-0 mean-square headroom, toward the wrap the RMSNorm equality exists to refuse. NET (2)'s only ungrounded exponent leaf. |
//! | `w_unemb_root` | **(I)** | as `x0_root`. |
//! | `w_embed_root` | **(I)** | as `x0_root`. The gather sum-check's weight claim opens against it, so a wrong table is an arithmetic refusal, not a mislabel. |
//! | `token_ids` | **SPENT** (2026-08-22), **and OPTIONAL since wire v19** | `Some` — the public-prompt arm, unchanged: `embed_scatter::verify_embed_gather` DERIVES the gather's one-hot factor from them (`public_onehot_eval`) and compares it to the sum-check's `a_final`. Change one id and the derived scalar moves, so the sum-check's final product check fails. Range and arity are screened by `shape_ok` FIRST, because `public_onehot_eval` asserts rather than refuses. `None` — the PRIVATE-prompt arm: the ids are in neither the statement nor the transcript, `shape_ok` REQUIRES `hiding.x0()`, and the gather becomes `embed_scatter::verify_embed_membership`, which proves only that every row of `x0` is SOME row of the committed table. |
//! | `prompt_len` / `response` | **SPENT** (2026-09-21, the whole-response statement) | Together they DERIVE the `R` claimed positions `p_i = prompt_len-1+i` — a position LIST is never handed. The claim and all `R` revealed rows are absorbed under `zkml/head/output-span/v1` before `r_v`, so a wrong `prompt_len` or a wrong token draws a different challenge stream; the positions then build the batched tie's PUBLIC weight polynomial `q`, so they are spent again in the tie's final product check. Each `response[i]` is compared against every other coordinate of revealed row `i`, `torch.argmax` semantics (first maximum wins). And `response[i] == token_ids[prompt_len+i]` for every claimed position but the last — TEACHER FORCING, what makes `R` argmax facts one RESPONSE. On the private-prompt arm, which has no ids, `prompt_len < 2^n_s_vars` requires the SUFFIX TIE (wire v30, `embed_scatter::verify_embed_suffix`): every public row `[prompt_len, 2^n_s_vars)` is the table row its public id names, response then pad 0 — (T2) as an argument rather than an id comparison. Replaced `out_pos` / `out_token`, which are `prompt_len = 2^n_s_vars` and `response[0]`. |
//! | `eos_ids` | **SPENT** (2026-09-22, the EOS stop) | The PUBLIC end-of-sequence set, and the only thing that licenses a span ending before the window end: [`SoundInferenceStatement::shape_ok`] and `resident::head::sound::OutputClaim::span_ends_legally` both refuse unless `prompt_len-1+R == 2^n_s_vars` OR `response.last()` is in this set. EMPTY is the pre-2026-09-22 rule (the span must fill the window) and absorbs nothing at all, so a filled-window transcript is byte-identical to its v28 self; non-empty is absorbed under the output-span domain tag before any challenge. Like `response` it is the AUDITOR's assertion — compared by equality against `ModelExpectation::eos_ids` and refused by name — so a prover that appends its own truncation token has written a statement no auditor accepts. |
//! | `w_unemb_frac` | **(I) — a trust boundary** | The same kind as `LeafFracs`, and the same reason. It is the declared term of the revealed row's decode frac; both ways of getting it wrong are fail-closed (see the field docs), but an auditor that does not pin it has not pinned the row's SCALE. |
//! | ~~`final_rf`~~ | **RELOCATED — the field is GONE** (2026-08-20) | Moved to `ModelSoundProof` by `BREAK3_RIDERS.md` §2.7. Every check it had moved with it: the arity pin `== 1 << n_s_vars`, the FS absorb, and `resident::attn::sound::row_scales_are_positive_dyadics` all still run in `resident::head::sound::verify_resident_head_sound`, before the transcript is seeded, on both the in-process and the auditor path (one body, reached through `verify_model_sound_views`). What did NOT move with it is the auditability: an auditor reading the statement can no longer read the diagonal the prover chose, which is exactly why §1 requires the row-scale CERTIFICATE to land first — it did (`zkml_proto::rowscale_certify`, wired at all three sites, `ZKML_ROWSCALE_CERT`). |
//! | `logits_value` | **DERIVED + VALIDATED** (2026-08-22; re-derived through the batched tie 2026-09-21) | Was "prover-supplied by definition". It is not any more: the head reveals the `R` claimed rows, absorbs them, THEN squeezes `r_v` and `ρ`, and `Σ_i ρ^i Σ_v eq(r_v,v)·row_i[v]` — a value the VERIFIER computes from those rows — is the claimed sum of an `n_s_vars`-round sum-check whose final product check pins `L(r_v,r_s)` against a `q(r_s)` the verifier also recomputes. That is what the reduction is driven from. The statement's copy is compared to it and a mismatch REFUSES. |
//! | `layers` | **VALIDATED** (arity) | Non-empty, and `proof.layers.len() == stmt.layers.len()`. That clause is redundant with Fiat–Shamir (a registered mutation survivor) and is kept as a fail-fast. |
//!
//! ## [`LayerStatement`]
//!
//! | field | class | what stops a hostile value |
//! |---|---|---|
//! | `roots` | **(I)** | Seeds the transcript in the canonical order [`SoundInferenceStatement::roots`] fixes. |
//! | `declared` ([`DeclaredFracs`], 15 fields) | **DERIVED** | `resident::model::sound::validate_exponent_rows` recomputes EVERY field from `leaves`, the row scales and `dims`, by EQUALITY — except `mlp.h` and `layer.x3`, which are bounds paired with a maximal-tightening check that reconstructs `scale::tighten`'s unique answer. Covers `normed_edge`, `h_op`, `h_s` and `h_op_block` (four of the five rows that the training copy of this body was missing when the two had drifted). Absorbed as a ledger before the first challenge. |
//! | `leaves` ([`LeafFracs`]) | **(I) — a trust boundary** | Format metadata *about* the committed weights, not a consequence *of* them. The auditor must read them off its own copy; taking them from the prover makes `validate_exponent_rows` circular. Absorbing makes the declaration part of the fingerprint — it does not create the missing proof. Full binding needs a RANGE-CONSTRAINED weight encoding, which is a PCS-level change. |
//! | ~~`heads[].denom`, `denom_field`~~ | **DERIVED — the fields are GONE** (2026-08-20) | The verifier computes the per-row exp sums from the revealed `deltas` and uses those. It always did compute them; the statement copy existed only to be compared against them. See `zkml_reduction::stark::wide_exp_ext::exp_denominators` and `BREAK3_RIDERS.md` §3. |
//! | ~~`heads[].num_frac`~~ | **DELETED 2026-08-05** | It was UNCHECKED, UNREAD **and a literal duplicate**: `statement_of` filled it from `cap.attn_cap.heads[h].num_frac`, which is the very expression `resident::model::sound::declared_layer_fracs` uses to fill `declared.num[h]`. The surviving copy is VALIDATED by equality (`attn.head.num` = `frac(V_g) + frac(Wo_h)`), so deleting the unread one loses no binding and shrinks the statement by 4 B/head/layer. Gate: `verifier_boundary::head_num_frac_gate`. |
//! | ~~`attn_r`, `mlp_rf`~~ | **RELOCATED — the fields are GONE** (2026-08-20) | Moved to `ModelSoundProof` by `BREAK3_RIDERS.md` §2.7, with `final_rf`. Arity is pinned where the vectors are consumed (`resident::reduce::verify_rowscale_reduce`'s `scale.len() != 1 << n_row_vars`, at both the attention and the MLP site) and their COUNT against `views.len()` in `verify_model_sound_views`. The positivity/dyadicity screen runs at BOTH consuming sites: `attn_r` in `resident::attn::sound::public_params_match_specs` (since `f3b33f0`) and `mlp_rf` at the top of `resident::mlp::sound::verify_mlp_half_sound_general` (since 2026-08-22). This cell used to say the screens were "unmoved", which was false for `mlp_rf` — it never had one, and unscreened a zero entry deleted that layer's MLP for a token row while a negative one sign-flipped it. |
//! | `mlp_table_inputs` / `_outputs` | **VALIDATED** | `check_table_spec` against a DERIVED spec: non-empty (an empty table is refused, so the vacuous-gather case is closed), inputs strictly increasing, `spec(in[j]) == out[j]`. |
//! | `silu_format` | **VALIDATED + DERIVED** | Unknown discriminant refused by `shape_ok`; the table is rebuilt from the definition and a wrong declaration is refused ARITHMETICALLY. |
//! | `silu_index` | **DERIVED** | Validated as `mlp.normed - mlp.normed_op` by the exponent validator. |
//! | (all 4 above at version 4) | **FIXED** (E-19) | At statement version 4 the tables are empty, `silu_format` is 0 and `silu_index` is the default; any other value is refused by name ("SiLU table in a version-4 port statement"). The rows above hold at version 3. |
//!
//! ## THE SWEEP'S UNCHECKED COLUMN IS NOW EMPTY
//!
//! Both entries that carried it are closed, and neither was closed by a clause:
//! `transcript_label` and `heads[].num_frac` are both **gone from the type**. See
//! [`SOUND_INFERENCE_LABEL`] for the first (with the executed grinding
//! measurement) and the `heads[].num_frac` row above for the second. That is the
//! outcome this table was written to force: the honest answer to "what stops a
//! hostile value here?" is sometimes "the field does not exist".
//!
//! ## The training side
//!
//! **SUPERSEDED 2026-08-16 — [`crate::train_step::TrainStepStatement`] exists.**
//!
//! This paragraph used to say there was no such type, deliberately, because
//! `archive:verifier-boundary` §9(c) forbids building one while unbound values remain
//! — a statement enshrines whatever it carries as "public", which is how
//! `LayerLeafFracs` happened. That prohibition was about the FIELD LIST, and the
//! field list was re-checked value by value before the type was written; the
//! result is the per-field sweep in [`crate::train_step`]'s module doc, in these
//! same categories, with the two remaining trust boundaries named. See
//! `TRAINSTEP_WIRE.md`.

pub use crate::{Fe, Fe2, Root};

/// True when `design` carries the training backward-pass bit (`LD_BWD`).
pub fn design_has_bwd(design: Option<crate::statement_v13::LayerDesign>) -> bool {
    design.is_some_and(|d| d.0 & crate::statement_v13::LD_BWD != 0)
}

/// **The protocol's Ligero query count — the soundness parameter, as a
/// CONSTANT.**
///
/// Every production producer constructs through
/// [`zkml_reduction::hash_pcs::LigeroPcs::shipped`], which reads THIS constant,
/// so the prover's `T` and the floor [`SoundInferenceStatement::shape_ok`] holds
/// the wire value to are the same value by construction. They used to be two
/// numbers that agreed by coincidence, the literal `40` repeated at ~129 sites.
///
/// `T` is the per-opening soundness against a codeword far from the committed
/// message (rate-1/2 RS). This paragraph used to read "`T = 40` is about
/// `2^-40` … a proximity failure is caught by each column with probability
/// >= 1/2" — the `>= 1/2` is the CAPACITY figure and holds only under a
/// conjecture. What `T` actually buys, and why the constant is now 241, is
/// derived below.
///
/// # Why the clause is `>=` and not `==` — the policy, and its reasoning
///
/// [`SoundInferenceStatement::pcs_queries`] is prover-supplied and reaches
/// `LigeroPcs` unfiltered (`zkml_proto::verifier_boundary::verify_sound_inference`).
/// Before this constant the ONLY refusal anywhere was `queries == 0`, deep inside
/// `LigeroPcs::verify_{base,ext}` — so **`pcs_queries = 1` verified**: one
/// column, about `2^-1` soundness, from a proof file that passed every
/// structural screen an auditor had. The clause is
/// `pcs_queries >= MIN_PCS_QUERIES`, chosen over equality for three reasons:
///
/// 1. **It forbids the direction that hurts and permits the one that helps.** A
///    larger `T` is strictly more work for the prover — the query loop checks a
///    Merkle path and a codeword column per query against a root fixed before the
///    challenges — and strictly more evidence for the verifier. There is no
///    assignment `T > MIN_PCS_QUERIES` that helps a cheating prover, so refusing
///    it buys nothing and costs a future protocol revision a wire break.
///
///    Since 2026-08-31 `T` also selects the matrix SHAPE through
///    `zkml_reduction::hash_pcs::lc_split`, so it is worth saying why that does
///    not open a door: the verifier derives `lc` from the DECLARED `T` and the
///    public `n_vars`, and the commitment it checks was made at that shape. A
///    prover who declares a larger `T` gets more columns and shorter rows, and
///    must then serve every one of them against a root fixed before the
///    challenges. The per-query miss probability is a function of the RATE,
///    which `lc_split` does not touch.
/// 2. **Equality would invite deleting the field**, and the field is what makes
///    the parameter visible. An auditor reading a proof file today can see which
///    `T` it was produced under (`zkml_verify_file` prints it). A field pinned to
///    one legal value is a field the next refactor removes as redundant, and the
///    parameter goes back to being implicit in whatever the prover linked.
/// 3. **It changed no honest proof when it landed.** At the time, all 129 in-tree
///    `LigeroPcs` literals on this path were `40` and the floor was `40`, so the
///    clause was a no-op for every one of them — the property that made it safe
///    to land without a re-prove.
///
///    That is history, not a current fact: the floor is now `241` and `40` is
///    REFUSED. Production callers construct through `LigeroPcs::shipped()`
///    rather than writing a literal, which is what keeps the two in step.
///
/// The argument FOR equality — "two auditors should not be able to disagree about
/// the protocol" — is a compatibility argument, not a soundness one, and it is
/// already satisfied: the query count is not merely declared, it is *spent*
/// (`proof.cols.len() != self.queries` refuses any proof whose columns do not
/// match), so a statement claiming `T = 64` is only accepted alongside 64 real
/// openings.
///
/// # What this clause does NOT buy
///
/// It bounds the parameter; it does not make it the auditor's. An auditor who
/// wants `T = 80` must still supply its own `LigeroPcs`, because nothing here
/// stops a prover from writing `40` when the auditor's policy is higher. The
/// honest status stays "an auditor must supply its own" — see the module docs and
/// `archive:verifier-boundary`. This turns an unbounded prover choice into a
/// floor-bounded one, which is the difference between `2^-1` and the table below.
///
/// # HOW MANY BITS T = 40 ACTUALLY BUYS — and it is not 40
///
/// This paragraph used to end "the difference between `2^-1` and `2^-40`". The
/// `2^-40` is right about ONE of the two error terms and wrong about the binding
/// one, and `archive:soundness` §(b) prices the OTHER term and reaches a different
/// number. Neither document took the max. They are both correct and the answer
/// is the max, so it is stated here once:
///
/// **Term (B), consistency — the forged row-combination.** The prover commits an
/// honest interleaved codeword but sends `v' ≠ eq_rowᵀ·M`. Then
/// `encode(v') − encode(v)` is a NONZERO RS codeword, so it vanishes on at most
/// `m_cols − 1` of the `n_enc = 2·m_cols` positions and each query catches it with
/// probability `(m_cols + 1)/(2·m_cols) > 1/2`. Error `< 2^-T` = **`2^-40`**,
/// UNCONDITIONALLY — no proximity theorem, no conjecture, it is the MDS distance
/// of the code. This is exactly the attack
/// `zkml_reduction::hash_pcs::tests::rt13_f_the_query_set_can_be_ground_and_the_cost_is_exactly_the_exponent`
/// executes, and that test's own measured rate `((m_cols−1)/n_enc)^T` is this
/// term. It is also the CHEAP-TO-GRIND term: an attempt costs one absorb and `T`
/// squeezes, microseconds, no re-prove.
///
/// **Term (A), proximity — the committed matrix is not an interleaved codeword.**
/// Here the bound depends on which proximity theorem you are willing to assert,
/// and the code cannot choose for you. At rate ½ over `Radix2EvaluationDomain`:
///
/// | regime | per-query miss | T = 40 | T for `2^-100` |
/// |---|---|---|---|
/// | AHIV17 as proved (`e = d/3`) | 0.8333 | `2^-10.5` | 381 |
/// | unique-decoding radius `d/2` — **`archive:soundness` §(b)'s `(1−δ/2)^T`** | 0.75 | **`2^-16.6`** | **241** |
/// | Johnson / BCIKS20 proximity gap (`1−√ρ`) | 0.7071 | `2^-20.0` | 201 |
/// | up to capacity — **CONJECTURED**, and disproved for the WHIR variant | 0.5 | `2^-40.0` | 100 |
///
/// One caveat specific to THIS implementation: the combination is
/// `eq(z_row, ·)`, a TENSOR vector, not a uniform one. In the unique-decoding
/// row that is fine unconditionally — closeness is a polynomial condition of
/// degree ≤ `n_vars − lc` in `z_row`, so Schwartz–Zippel over `GF(p²)` costs
/// `≤ 2^-113`. The Johnson and capacity rows need a proximity-gap theorem for
/// TENSOR families, which is a stronger statement than the uniform one they cite.
///
/// **So a shipped `.zkp` at T = 40 carries `max(2^-40, 2^-16.6)` = `2^-16.6`,
/// about 17 bits, conjecture-free.** Term (A) is grinding-limited by the cost of
/// a full re-prove (hours) rather than microseconds, which is the only reason 17
/// bits has not been a live break; it is not a reason to keep it.
///
/// **The fix is nearly free and it is not a byte tax.** `T` does not touch
/// commit (MEASURED flat, 0.42–0.53 s at `T ∈ {40,…,241}`, `n_vars = 23`) and
/// barely touches open; it costs bytes and verify only. And bytes scale as `√T`,
/// not `T`, once the row/column split is re-optimised with it — which is why
/// [`zkml_reduction::hash_pcs::lc_split`] is a function of `(n_vars, T)` and not
/// of `n_vars` alone. MEASURED at `n_vars = 23`:
///
/// | T | bits, conjecture-free | optimal-split bytes | vs the OLD (T=40, `lc = n/2`) |
/// |---|---|---|---|
/// | 40 | 16.6 | 441 106 | **0.33×** |
/// | 60 | 24.9 | 529 340 | 0.39× |
/// | 100 | 41.5 | 705 003 | **0.52×** |
/// | **241** | **100.0** | **1 097 155** | **0.81×** |
///
/// # WHAT THIS CONSTANT IS NOW — 342, AND THE EXTRA 101 ARE THE HIDING PAD
///
/// **`T = 342`, and a shipped `.zkp` carries `2^-100`, conjecture-free, WITH a
/// hiding pad six openings wide.** The pad
/// (`zkml_reduction::hash_pcs::pad_len`) is what closes the Ligero
/// queried-column channel — without it ~24 honest proofs recover the attention
/// projections bit-exactly and 754 recover the unembedding, and no amount of
/// committed-argument work touches that. It is spent on the code's RATE,
/// `rho = (m_cols + pad)/n_enc` instead of `1/2`, and term (A) is `(1+rho)/2`
/// per query — so the same `T` buys fewer bits once the pad is there.
///
/// The pad is `K*T` and not `T` because a commitment in this tree is opened up
/// to FIVE times per proof, not once
/// (`zkml_reduction::hash_pcs::K_MAX_OPENINGS` carries the measurement and the
/// `K = 6` derivation). `342` is the smallest `T` clearing `2^-100` at every
/// shipped width under that pad, and the relationship is NOT monotone in `K`:
/// `K = 5` would need `T = 410`, because demanding room for a wider pad forces
/// `lc_split` up a notch and buys a better rate.
///
/// # WHY THE FLOOR MOVES WITH THE PROVER'S `T`, and does not merely allow it
///
/// `pcs_queries` is prover-written and reaches `LigeroPcs` unfiltered
/// (`zkml_proto::verifier_boundary::verify_sound_inference`). While this floor
/// was 241 and `LigeroPcs::shipped()` branched on the hiding flag, a prover
/// could declare `241`, ship a PADDED proof, and an auditor computing the same
/// pad accepted **93.27 bits under a floor promising 100**. `shipped()` no
/// longer branches and this constant is the single number both sides use, which
/// is the drift that constructor exists to prevent.
///
/// **The `>=` policy survives the pad, and it had to be re-checked.** Reason 1
/// above says no `T` above the floor helps a cheating prover; under a pad that
/// is not obvious, because `pad = min(K*T, m_cols/2)` GROWS with `T` and pushes
/// `rho` up. `zkml_reduction::hash_pcs::tests::the_query_floor_is_the_worst_case_under_the_pad`
/// sweeps `T` from the floor to 4096 at every shipped width and asserts the
/// minimum is at the floor.
///
/// It was `40` until 2026-08-31 (17 bits) and `241` until 2026-09-05. **`T` and
/// `lc_split` must move together**: `lc_split` reads this `T`, so raising `T`
/// while pinning the split to `n_vars / 2` would be the linear byte tax that
/// made this look unaffordable for as long as it did.
///
/// COST, against `T = 241` unpadded, summed over the six shipped widths:
/// opening bytes **1.185x**, verify work (`T*(m_cols+pad)` Horner) **2.709x**.
pub const MIN_PCS_QUERIES: usize = 342;

/// Name of the version-4 pin on the header `pcs_queries` (FSAUDIT, B5-lite).
pub const NAME_PCS_QUERIES_V4: &str = "pcs_queries is not the value statement version 4 fixes";

/// Version 4 has no port Ligero opening, so `pcs_queries` is spent nowhere.
/// No proof-of-work or grinding input enters the transcript or query sizing.
/// A `>=` floor would leave the file malleable: only MIN_PCS_QUERIES is legal.
pub fn pcs_queries_ok_at(stmt_version: u8, pcs_queries: usize) -> Result<(), &'static str> {
    if crate::fasr_next::base_version(stmt_version) >= crate::statement_v14::STMT_V14 && pcs_queries != MIN_PCS_QUERIES {
        return Err(NAME_PCS_QUERIES_V4);
    }
    Ok(())
}

/// **The domain-separation label the sound-inference transcript is seeded with —
/// as a CONSTANT, because it was a Fiat–Shamir grinding handle.**
///
/// # What it replaces, and the measurement
///
/// [`SoundInferenceStatement`] used to carry `transcript_label: Vec<u8>`, and
/// `zkml_proto::verifier_boundary::verify_sound_inference` did
/// `Transcript::new_from_label(&stmt.transcript_label)`. The label was
/// prover-chosen, unbounded in length, not length-framed before the first absorb,
/// and constrained by nothing — the last **UNCHECKED** entry in the field sweep
/// above.
///
/// It was never a forgery on its own: every challenge still depends on the roots
/// and the exponent ledger. It was a **free re-randomisation of the entire
/// challenge stream**. MEASURED on the L=1 2q/2kv fixture (identical weights,
/// identical `x0`, identical commitments — only the label moved):
///
/// ```text
///   label "model-tamper-gate"   boundary_verify=true  logits=[8507157192007476027,  2006439717655331479]
///   label "attacker-grind-0000" boundary_verify=true  logits=[4695665920736162345, 12132060167037766409]
///   label "attacker-grind-0001" boundary_verify=true  logits=[2524811333916297935,  5178796468294069594]
///   label ""                    boundary_verify=true  logits=[10060026135112595992, 1872565017637595411]
/// ```
///
/// Four different challenge streams for one statement, all four accepted —
/// including the EMPTY label, so not even non-emptiness was required. A cheating
/// prover fixes its commitments and its false claim and retries under label after
/// label until the challenges suit it: `N x (prover work)` for an `N`-fold cut in
/// the security parameter. At this stack's prover cost that is not a cheap attack.
/// **A security parameter should not be defended by the prover's own slowness.**
///
/// # Why the field was DELETED rather than equality-checked
///
/// The alternative was to keep `transcript_label` and add
/// `transcript_label == SOUND_INFERENCE_LABEL` to [`SoundInferenceStatement::shape_ok`].
/// That is strictly weaker and strictly bulkier:
///
/// 1. **A checked field is still a READ field.** `shape_ok` is a separate,
///    optional call — an auditor tool that decodes a statement and seeds a
///    transcript without calling it would still be grindable. Seeding from the
///    constant makes the property hold at the seed site, which is the only place
///    it matters.
/// 2. **There is exactly ONE admissible value, and no direction that helps.**
///    This is the opposite of [`MIN_PCS_QUERIES`], where the `>=` policy is
///    argued at length precisely because a LARGER `T` is more evidence. No label
///    is "more" domain separation than the protocol's, so the visibility argument
///    that keeps `pcs_queries` a field has no analogue here.
/// 3. **It is the treatment this statement already gives every other
///    one-legal-value quantity**: the causal mask, `c_scale`, the wide-exp digit
///    tables, the RoPE cos/sin tables and (since 2026-08-04) the 256-entry SiLU
///    array are all DERIVED and structurally absent. A label is the cheapest
///    member of that family.
///
/// # The prover finds out at `statement_of`, not at the auditor
///
/// Deleting the field turns a mismatch into a LIVENESS failure: a prover that ran
/// its transcript under some other label produces a proof the auditor cannot
/// verify, with nothing in the file to say why. So
/// `zkml_proto::verifier_boundary::statement_of` REFUSES to build a statement for
/// such a run — the same shape as its refusal to make a statement about a
/// nonlinearity that is not a public SiLU. The run is not a forgery; it simply
/// has no public statement, and the prover learns that on its own machine.
///
/// # The sibling question, answered
///
/// This is the ONLY entry point in the tree at which a transcript label arrives
/// as DATA, and that is enforced by a type: `Transcript::new` takes
/// `&'static [u8]`, so a wire-decoded label cannot reach it, and
/// `Transcript::new_from_label` (the non-`'static` form, added FOR this boundary)
/// has no other production caller. The training side now has a statement too
/// ([`crate::train_step::TrainStepStatement`]) and it follows the same rule: its
/// seed is [`crate::train_step::TRAIN_STEP_LABEL`], a protocol constant, not a
/// wire field — which is what the constant was introduced for when the label
/// stopped being private to one binary. Gated by
/// `verifier_boundary::transcript_label_gate::no_verifier_entry_point_seeds_a_transcript_from_wire_data`.
pub const SOUND_INFERENCE_LABEL: &[u8] = b"zkml/sound-inference/v1";

/// **The ceiling on any `log2` dimension a statement may declare.**
///
/// Found by the 2026-08-05 statement sweep, and it is not hypothetical: [`Dims`]
/// and [`RopeStatement`] carry raw `usize` exponents that
/// `zkml_proto::verifier_boundary::verify_sound_inference` turns into
/// ALLOCATIONS before the reduction starts — it recomputes the RoPE cos/sin
/// tables (`2^(n_seq_vars + n_dim_vars)` field elements each) from these
/// integers alone. (The causal mask used to be a second such allocation; it is
/// now evaluated in closed form and no table is built at all.)
///
/// Two things went wrong without a bound. Both were EXECUTED against the real
/// `zkml_verify_file` binary, on an otherwise-honest 83 501-byte proof file with
/// ONE integer changed:
///
/// * **Unbounded allocation.** `rope.n_seq_vars: 2 -> 32` produced
///   `memory allocation of 137438953472 bytes failed` — a 128 GiB request out of
///   an 83 KB file. At `26` the process reached 3.14 GiB RSS before a cgroup cap
///   stopped it. `zkml_verify_file`'s stated contract is that a malformed file is
///   "a REFUSAL, not a crash… not an allocation", and `wire::Reader`'s OOM guard
///   enforces exactly that for LENGTH PREFIXES. It cannot see this one, because
///   the size is DERIVED from a small integer rather than read as a prefix.
/// * **A shift overflow in the screen itself.** [`SoundInferenceStatement::shape_ok`]
///   computes `1usize << d.n_s_vars`. At `n_s_vars >= 64` that is a panic in any
///   debug build (`attempt to shift left with overflow`, measured) and a SILENT
///   MASK in release — `n_s_vars = 64` quietly becomes `s = 1`, so the arity guard
///   whose entire job is to stop a truncating `zip` starts checking the wrong
///   arity. The reduction refuses those statements anyway today; that is luck, and
///   the guard exists precisely so it does not have to be.
///
/// # Why 24
///
/// The smallest round ceiling with real headroom over the largest instance this
/// repository proves. Llama-3.2-1B: `n_vocab_vars = 17` (128 256),
/// `n_ff_vars = 13` (8 192), `n_model_vars = 11` (2 048), `n_s_vars <= 11`,
/// `n_dim_vars = 6` (64) — so 24 is 128x the largest single dimension, and the
/// RoPE sum clause (`n_seq_vars + n_dim_vars <= MAX_LOG2_DIM`) is 128x the real
/// `11 + 6 = 17`. It caps the auditor's derived-table allocation at 2^24 elements
/// (134 MiB per table) instead of at whatever a `u64` can name.
///
/// # What kind of bound this is
///
/// LIVENESS and robustness, NOT soundness: a hostile value above the ceiling was
/// already refused downstream wherever it did not crash or allocate first. The
/// property restored is the one `zkml_verify_file` advertises — every well-framed
/// file gets a verdict, and no file gets to choose how much memory the auditor
/// spends reaching it.
///
/// # The tighter clause this does NOT make
///
/// `rope.n_seq_vars` and `rope.n_dim_vars` are, on every path in the tree today,
/// just `dims.n_s_vars` and `dims.n_dim_vars` again (`RopeConfig::llama(n_seq_vars,
/// n_head_vars, _)`). EQUALITY would therefore be strictly stronger than this
/// ceiling and would delete two free parameters outright. It is deliberately not
/// taken here: `llama_mixed::decode_rope_cfg(pos)` exists for incremental decode
/// and was not audited in this pass, and enshrining an invariant this sweep did
/// not verify is the exact move that produced `LayerLeafFracs`. Left as a named
/// follow-up rather than a silent assumption.
pub const MAX_LOG2_DIM: usize = 24;

/// Shapes, as `log2` variable counts — the same convention the prover crate uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Dims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

/// Which RoPE tables the layers must have used. The tables themselves are
/// DERIVED from this, never carried.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RopeStatement {
    pub n_seq_vars: usize,
    pub n_dim_vars: usize,
    pub q_base: usize,
    pub theta_base: f64,
    /// `Some((factor, low_freq_factor, high_freq_factor, original_max_position))`
    /// for the Llama-3.x frequency remap; `None` for plain RoPE.
    pub llama3_scaling: Option<(f64, f64, f64, usize)>,
    /// Discriminant of the prover crate's `RopeTableFormat`, so a format swap
    /// cannot pass silently through the boundary.
    pub table_format: u8,
}

/// The exponents of one layer's PUBLIC WEIGHTS, read off their format.
///
/// (I): these describe the model, which both parties are assumed to know. They
/// are the ground truth `validate_exponent_rows` recomputes the DECLARED
/// exponents against, so getting them from the prover would make that validation
/// circular — an auditor must read them off its own copy of the weights.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LeafFracs {
    pub wq: Vec<u32>,
    pub wo: Vec<u32>,
    pub wk: Vec<u32>,
    pub wv: Vec<u32>,
    pub gate: u32,
    pub up: u32,
    pub down: u32,
}

/// The exponents the PROVER declares for one layer's intermediate buffers.
///
/// (I) once validated: every field here is recomputed by
/// `resident::model::sound::validate_exponent_rows` from [`LeafFracs`], the row
/// scales and the dims, by EQUALITY — except `mlp.h` and `layer.x3`, which are
/// bounds. Absorbed into the transcript as a ledger before the first challenge,
/// so a disagreement diverges Fiat-Shamir rather than being caught downstream.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DeclaredFracs {
    pub x: u32,
    pub n1: u32,
    pub v_pre: u32,
    pub rope_out: u32,
    pub attn: u32,
    /// THE REQUANT DOMAIN (`REQUANT_REVEAL.md` §8). `Some(avn_frac)` iff the block
    /// requanted `av` at `S × d_head` rather than `U = av·Wo` at `S × d_model`;
    /// `None` is the `U` domain and takes no ledger row at all. Recomputed by
    /// `validate_exponent_rows`, which then derives `attn` off it — so the domain
    /// is a CONCLUSION of the exponent algebra, not a flag the auditor is handed.
    pub avn: Option<u32>,
    pub num: Vec<u32>,
    pub xc: u32,
    /// `(normed_frac, normed_op_frac)` of the input operand edge; `None` when off.
    pub normed_edge: Option<(u32, u32)>,
    pub gate: u32,
    pub h: u32,
    pub h_op: u32,
    pub h_s: u32,
    pub h_op_block: usize,
    pub out: u32,
    pub x3: u32,
}

/// One attention head's softmax normalizer, in both the integer and the field
/// form the requant argument consumes.
///
/// **(X), checked.** Activation-derived; tied to the exp row sums the wide-exp
/// argument binds. It belongs in the proof, not the statement.
///
/// # The deleted third field
///
/// This struct also carried `num_frac: u32` until 2026-08-05. It was UNCHECKED,
/// UNREAD *and redundant*: `zkml_proto::verifier_boundary::statement_of` filled
/// it from `cap.attn_cap.heads[h].num_frac`, which is character-for-character the
/// expression `resident::model::sound::declared_layer_fracs` uses to fill
/// The public SiLU table with **fp8** outputs — the shipped choice. Value of
/// [`LayerStatement::silu_format`].
pub const SILU_FORMAT_FP8: u8 = 0;
/// The public SiLU table with **bf16** outputs (`ZKML_SILU_BF16`). Value of
/// [`LayerStatement::silu_format`].
pub const SILU_FORMAT_BF16: u8 = 1;

/// How the SiLU gather bins its input. Two public integers; this is the DATA the
/// `&dyn Fn(B) -> B` closure closed over, and replacing the closure with it is
/// what lets the SiLU statement cross a wire at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SiluIndex {
    pub gate_frac: u32,
    /// The input operand edge's per-tensor scale shift; `0` when the edge is off.
    /// Validated as `mlp.normed - mlp.normed_op` by the exponent validator.
    pub gate_shift: i64,
}

/// Every committed weight of one layer, as Merkle roots.
///
/// This is the whole of what the verifier read out of `LayerCommitted`: the
/// prover crate's type additionally owns a `LigeroProverState` (the full encoded
/// codeword AND the message, i.e. the weights) and a `DeviceResident` GPU handle
/// per weight. Neither is nameable here.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LayerRoots {
    pub wq: Vec<Root>,
    pub wo: Vec<Root>,
    pub wk: Vec<Root>,
    pub wv: Vec<Root>,
    pub gate: Root,
    pub up: Root,
    pub down: Root,
}

/// The public statement about one layer.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct LayerStatement {
    pub roots: LayerRoots,
    pub declared: DeclaredFracs,
    pub leaves: LeafFracs,
    // NO `attn_r` / `mlp_rf`. The two RMSNorm row scales moved to
    // `zkml_reduction::resident::model::sound::ModelSoundProof` on 2026-08-20
    // (`BREAK3_RIDERS.md` §2.7) — see the module docs' field sweep.
    /// (X, checked) — the sorted gather table the MLP lookup argument runs over.
    /// Held to `spec(inputs[j]) == outputs[j]` by `check_table_spec`, where `spec`
    /// is now built from a table the verifier DERIVED (see [`Self::silu_format`]),
    /// so the check is against a definition rather than against a second array out
    /// of the same file.
    pub mlp_table_inputs: Vec<Fe>,
    pub mlp_table_outputs: Vec<Fe>,
    /// **WHICH public nonlinearity the MLP gathers through** —
    /// [`SILU_FORMAT_FP8`] or [`SILU_FORMAT_BF16`]. The 256-entry table itself is
    /// NOT carried: the verifier recomputes it as
    /// `T::quantize(silu(fp8_of_rank(i)))` over all 256 fp8 bins
    /// (`resident::mlp::sound::silu_public_table::<T>`).
    ///
    /// # Why one byte is a derivation and not a relabelled free parameter
    ///
    /// The guardrail this repo learned from `LayerLeafFracs` is "do not move an
    /// unbound value into the statement and call it bound". This field passes it
    /// on both counts:
    ///
    /// * **The value space is two DEFINITIONS, not 2^2048 arrays.** Both admissible
    ///   values name real SiLU at the real fp8 bins; they differ only in the output
    ///   grid the result is quantized onto (fp8 contributes <= 9 exponent bits to
    ///   the MLP chain where bf16 contributes <= 21, which is why the real
    ///   checkpoint needs fp8 — `CODESIGN_ARCHITECTURE.md` §2.2). There is no
    ///   assignment of this byte under which the verifier accepts a nonlinearity
    ///   nobody defined.
    /// * **A wrong declaration is REFUSED ARITHMETICALLY, not merely noticed.** The
    ///   verifier builds `spec = |v| derived_table[silu_index(v, ..)]` and
    ///   `check_table_spec` holds the prover's own gather table to it. A prover that
    ///   gathered through the bf16 table and declares fp8 produces outputs the
    ///   fp8-derived spec does not reproduce, and the layer rejects. The byte is
    ///   bound by the same argument that binds the gather.
    ///
    /// It is validated for range by [`SoundInferenceStatement::shape_ok`]; an
    /// unknown discriminant is refused rather than defaulted, because silently
    /// choosing one of two non-equivalent behaviours is the defect, not the fix.
    pub silu_format: u8,
    pub silu_index: SiluIndex,
}

/// **WHICH CLASSES OF COMMITMENT IN ONE PROOF ARE HIDING.**
///
/// A bitmask, one bit per class, because the decision is per COMMITMENT and the
/// three cases the privacy programme has to express disagree about every bit:
///
/// | case | weight commitments | `x0` | the auditor's expectation channel |
/// |---|---|---|---|
/// | open weights, public prompt — what ships | not hidden | not hidden | works |
/// | private prompt | not hidden | **hidden** | pins the model, not the input |
/// | closed weights | **hidden** | either | cannot pin WHICH MODEL RAN; needs a separate argument |
///
/// The third row is not closed by this type and is not meant to be: an
/// expectation recognises a re-derived root, a hidden root is unrecognisable,
/// and no flag reconciles "hide what is in this commitment" with "prove this
/// commitment holds the tensor I already have". What this type does is make the
/// collision a REFUSAL with a reason ([`crate::expectation::ModelExpectation::check`])
/// instead of an opaque root mismatch, and let the first two rows ship.
///
/// # There is ONE activation bit on this type — [`Self::ACTIVATIONS`] (2026-10-02)
///
/// The paragraph below stands for every OTHER activation family: their class is
/// derived from `weights || x0`. The committed wide-exp's fused element column
/// is the exception because its class is a separate product decision (it costs
/// +1.9 % of the reference `.zkp`), so it needs its own bit, and the bit has to
/// be in the statement for an auditor to derive the pad width
/// (`docs/findings/activation-hiding-2026-10-02.md`).
///
/// The intermediate commitments inside a `ModelSoundProof` — the SiLU anchor,
/// the LogUp helper columns, the committed requant / wide-exp / cast columns —
/// carry no bit here, and the paragraph that used to stand in this place said
/// they therefore CANNOT hide, on the ground that "they are decoded from the
/// proof rather than rebuilt from the statement, so an auditor has nowhere to
/// derive their pad from". **The first half is right and the conclusion does not
/// follow, and four shipped arms refute it.** "Not on the wire" and "cannot be
/// derived" are different claims: a pad width is derived from `(n_vars, T)`,
/// both public shapes, and a hiding CLASS is derived from the policy this type
/// already carries. What was missing was not a bit, it was THREADING — the use
/// sites hold no statement.
///
/// **Activation columns hide via `resident::attn::sound::AttnPublic::private_run`
/// — `hiding.weights() || hiding.x0()`, a derived public parameter both sides
/// already carry — where the WIDTH allows.** The auditor rebuilds each such
/// commitment at the derived class before `verify_ext`, which then refuses in
/// both directions; it never compares a decoded bit, because
/// `proof_wire`'s `LigeroCommitment::get` ships only the root and a decoded
/// `hide` is `false` unconditionally. Landed on:
///
/// * the embed-membership multiplicity column (wire v19, off `HidingPolicy::X0`);
/// * the committed row-scale column (wire v21, off the `x0` commitment the
///   auditor BUILT);
/// * the wide-exp / requant / row-scale-range multiplicity columns
///   (`logup_ftree_verify::multiplicity_hides`);
/// * the committed wide-exp's `s_max` limb columns, which additionally buy the
///   width (`committed_wide_exp::sm_n_vars` zero-extends them to 13, the first
///   `n_vars` at which `hash_pcs::hiding_is_a_promise_here` accepts at
///   `T = 342`) — the one activation family ONE honest proof over-determines.
///
/// **THE CAST CANNOT, AT T = 40.** `committed_cast_lean::QUERIES` is 40 and
/// `hash_pcs::pad_len` returns 0 below `MIN_PCS_QUERIES = 342`, so no committed
/// cast column can hide at any width until `T` moves first — MEASURED at 3.22×
/// the opening's structural bytes before one byte of pad
/// (`docs/findings/activation-commitment-hiding.md` §4/§6.3, DECLINED with the
/// reason there). That is the live gap, and it is a `T`, not a bit.
///
/// [`Self::well_formed`] refuses any bit this type does not define, so a future
/// class that genuinely needs a STATEMENT bit is a refusal rather than a
/// silently ignored byte, and adding one is a wire-compatible widening of the
/// mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HidingPolicy(pub u8);

impl HidingPolicy {
    /// Nothing hidden. Today's shipped configuration, and what every statement
    /// that predates the field means.
    pub const OPEN: Self = HidingPolicy(0);
    /// Every weight commitment hides: the per-layer projections, the MLP triple,
    /// the embedding table and the unembedding. All of them or none — a
    /// half-hidden checkpoint pins the half that is recognisable.
    pub const WEIGHTS: u8 = 1 << 0;
    /// The input embedding `x0` hides.
    ///
    /// **Since wire v19 this bit governs a SECOND commitment**, and deliberately
    /// rather than by omission: the private-prompt membership argument's
    /// MULTIPLICITY column (`FTreeVirtualProof::m_comm`). That column has one
    /// entry per vocabulary row and exactly `2^n_s_vars` non-zeros, so revealing
    /// it publishes the prompt's token MULTISET — the same fact `x0` carries, at
    /// a coarser resolution. It is therefore the same class, not a new one, and
    /// `zkml_reduction::embed_scatter::multiplicity_hides` is the one function
    /// both sides derive it through.
    ///
    /// It is NOT a counter-example to "there is no activation bit" below: the
    /// column's pad width is derivable from the statement's shape
    /// (`n_vocab_vars`, `pcs_queries`) exactly as `x0`'s is, which is the
    /// property that paragraph says the intermediate commitments lack.
    pub const X0: u8 = 1 << 1;
    /// **The committed wide-exp's FUSED element-arity column hides** — the
    /// activation class `ZKML_HIDE=activations` names (wire v30 + this bit,
    /// 2026-10-02, issue #99). A CONJUNCTION with the run's privacy: it governs
    /// a commitment only when [`Self::weights`] or [`Self::x0`] is also set
    /// (`committed_wide_exp::fused_col_hides`), so [`SoundInferenceStatement::shape_ok`]
    /// refuses it alone — on an `open` run it would be a promise nothing keeps.
    ///
    /// A STATEMENT bit and not a process flag because the auditor has to derive
    /// the pad width of every one of these commitments, and the only thing it
    /// takes from the file is the statement: the width is
    /// `pad_len(fused_col_n_vars_at, 342, bit)`, a function of public shape and
    /// this bit. It used to be read from `ZKML_HIDE` on BOTH sides, which no
    /// `--expect` auditor could reproduce (`docs/findings/
    /// activations-hiding-price-2026-09-23.md` §2).
    pub const ACTIVATIONS: u8 = 1 << 2;
    const DEFINED: u8 = Self::WEIGHTS | Self::X0 | Self::ACTIVATIONS;

    pub fn new(weights: bool, x0: bool) -> Self {
        HidingPolicy(
            if weights { Self::WEIGHTS } else { 0 } | if x0 { Self::X0 } else { 0 },
        )
    }
    pub fn weights(&self) -> bool {
        self.0 & Self::WEIGHTS != 0
    }
    pub fn x0(&self) -> bool {
        self.0 & Self::X0 != 0
    }
    pub fn activations(&self) -> bool {
        self.0 & Self::ACTIVATIONS != 0
    }
    /// `self` with [`Self::ACTIVATIONS`] set to `on`.
    pub fn with_activations(self, on: bool) -> Self {
        HidingPolicy(if on { self.0 | Self::ACTIVATIONS } else { self.0 & !Self::ACTIVATIONS })
    }
    /// No undefined bits. Checked by [`SoundInferenceStatement::shape_ok`]: a bit
    /// this build does not know about is a promise it cannot keep, so it is
    /// refused rather than masked off — the same policy as `silu_format`'s
    /// unknown discriminant, and for the same reason.
    pub fn well_formed(&self) -> bool {
        self.0 & !Self::DEFINED == 0
            // the activation class is a conjunction with the run's privacy
            && (!self.activations() || self.weights() || self.x0())
    }
}

/// **The public statement of one sound resident inference proof.**
///
/// Constructed by the prover crate
/// (`zkml_proto::verifier_boundary::statement_of`) and consumed by
/// `zkml_proto::verifier_boundary::verify_sound_inference`. Nothing in it can
/// hold a handle; that is the point.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SoundInferenceStatement {
    /// The Ligero soundness parameter. (X-flavoured (I): see the module docs — an
    /// auditor must supply its own rather than accept the prover's.)
    pub pcs_queries: usize,
    /// **WHICH COMMITMENTS CARRY A HIDING PAD.** The other public parameter of
    /// the PCS, beside [`Self::pcs_queries`] and spent the same way.
    ///
    /// It is here because a `.zkp` has to say it. The pad width was a process
    /// environment variable (`ZKML_PCS_HIDE`), read by both sides, which is fine
    /// in process and unshippable out of it: an auditor learned the shape of the
    /// object it was checking from its own environment rather than from the
    /// proof, so a hiding proof and a non-hiding auditor disagreed about
    /// `v.len()` and the auditor refused. A clean failure, not a forgery, but a
    /// real gap — and MEASURED: setting the flag on the prover alone took
    /// `tests/out_of_process_verify.rs` from two failures to four.
    ///
    /// It is a POLICY and not a bit because hiding and the auditor's expectation
    /// channel are mutually exclusive on the SAME commitment, by definition
    /// rather than by defect: [`crate::expectation::ModelExpectation`] works by
    /// re-deriving a root and RECOGNISING it, and a hiding commitment absorbs
    /// fresh entropy so it cannot be recognised. One global bit can only choose
    /// between "everything hidden, nothing pinnable" and "nothing hidden"; the
    /// cases that matter are per class. See [`HidingPolicy`].
    ///
    /// SPENT, not trusted — the same discipline as `pcs_queries`, and for the
    /// same reason it needs no absorb: the auditor DERIVES each commitment's pad
    /// width from this field and the public `(n_vars, T)`, and
    /// `zkml_reduction::hash_pcs::LigeroPcs::verify_ext` refuses any opening
    /// whose `v` is not that length. A prover that misdeclares is refused, not
    /// believed.
    pub hiding: HidingPolicy,
    // NO `transcript_label`. The domain-separation label is the protocol constant
    // [`SOUND_INFERENCE_LABEL`], derived rather than declared — it was the last
    // UNCHECKED field and a Fiat-Shamir grinding handle. See that constant.
    pub dims: Dims,
    pub rope: RopeStatement,
    /// Commitment to the token embedding the chain must land on, and its exponent.
    pub x0_root: Root,
    pub x0_frac: u32,
    /// Commitment to the unembedding matrix, and its LEAF EXPONENT.
    ///
    /// `w_unemb_frac` is an (I) trust boundary of exactly the [`LeafFracs`] kind
    /// — format metadata *about* the committed weights, which the auditor reads
    /// off its own copy — and it is the one DECLARED term of the revealed logits
    /// row's frac (`resident::head::sound::decoded_row`). Fail-closed in both
    /// directions: over-declared, every decoded mantissa is uniformly larger and
    /// the ORDER is unchanged until the budget refuses; under-declared, the row
    /// does not decode as integers and the head refuses.
    pub w_unemb_root: Root,
    pub w_unemb_frac: u32,
    /// **THE INPUT SIDE.** Commitment to the token EMBEDDING TABLE, `dm × vocab`
    /// row-major (the SAME layout as [`Self::w_unemb_root`], which is what lets
    /// the gather contract the vocabulary axis with no transpose) — the table
    /// [`Self::token_ids`] are gathered out of, or, on the private arm, the table
    /// every row of `x0` must be a MEMBER of. Distinct
    /// from [`Self::w_unemb_root`] on purpose: `tie_word_embeddings` is a
    /// per-checkpoint fact, and reusing the unembedding root would make this
    /// statement true only of tied models (and, on the real checkpoint, only if
    /// the embedding and the unembedding operand carried the same quantization,
    /// which they do not).
    ///
    /// The table needs no exponent of its own: the gather is an INTEGER equality
    /// (`x0[s][k] = E[ids[s]][k]`), so its leaf exponent IS [`Self::x0_frac`].
    pub w_embed_root: Root,
    /// **THE PROMPT, OR THE STATEMENT'S SILENCE ABOUT IT.**
    ///
    /// `Some(ids)` — one id per sequence position, `2^n_s_vars` of them, each
    /// below `2^n_vocab_vars` ([`Self::shape_ok`] refuses otherwise, because a
    /// vocabulary overrun is a `public_onehot_eval` PANIC and a verifier does not
    /// get to crash on a hostile file). SPENT by
    /// `zkml_reduction::embed_scatter::verify_embed_gather`, which DERIVES the
    /// one-hot factor of the gather sum-check from these ids instead of reading a
    /// prover scalar — the same discipline, and the same function, that stops a
    /// training step being taken against labels the prover chose. Absorbed before
    /// the head's first challenge, so a prover and an auditor who disagree about
    /// the prompt are running two different protocols.
    ///
    /// `None` — **THE PRIVATE-PROMPT ARM** (`ZKML_PRIVATE_PROMPT=1` on the
    /// prover; wire v19). The ids are in neither the statement nor the
    /// transcript, and **nothing replaces them**: [`Self::x0_root`] under
    /// [`HidingPolicy::X0`] IS the prompt commitment, which is why `shape_ok`
    /// REQUIRES that bit here. A second commitment "to the ids" would be a
    /// second object to bind to the first for no auditor benefit — the auditor
    /// can recognise neither, by construction
    /// (`hiding-defeats-expectation-channel`).
    ///
    /// **This is the DERIVED flag.** Neither side reads `ZKML_PRIVATE_PROMPT` to
    /// decide how to parse or check a statement: the arm is this `Option`, the
    /// codec writes a tag byte for it, and
    /// `zkml_reduction::verifier_boundary::verify_sound_inference` picks the
    /// gather argument off it. An auditor's shell cannot move it.
    ///
    /// # What the private arm does NOT hide
    ///
    /// [`Self::prompt_len`] IS the exact prompt length, and it stays public here
    /// — so does [`Self::response`], and so does `R`. The whole-response
    /// statement leaks `(prompt_len, R)` where the single-position one leaked
    /// `out_pos`: one more public integer, no new class. See those field docs.
    /// Since wire v30 this arm admits `prompt_len < 2^n_s_vars` (the suffix
    /// tie), and from then on `prompt_len` is the EXACT prompt length — it was a
    /// constant `2^n_s_vars` on this arm before. And the
    /// PROOF still publishes the prompt at layer 0 through three plaintext
    /// channels that this field does not touch (`docs/findings/private-prompt.md`
    /// §A rows 3, 5, 8). "The prompt is not in the statement" is what this arm
    /// buys, and it is not prompt privacy.
    pub token_ids: Option<Vec<u32>>,
    /// **THE PROMPT LENGTH**, and therefore WHERE THE RESPONSE STARTS: the first
    /// claimed position is `prompt_len - 1`, the row whose logits predict the
    /// first generated token. `1 <= prompt_len <= 2^n_s_vars`.
    ///
    /// `prompt_len = 2^n_s_vars` with a one-token [`Self::response`] is the
    /// single-position claim this statement carried before the whole-response
    /// increment, exactly.
    ///
    /// It is SPENT, not decoration: `resident::head::sound::OutputClaim::pos`
    /// DERIVES every claimed position from it, those positions build the
    /// batched tie's public weight polynomial, and they index the row scales the
    /// revealed rows are decoded with. A wrong `prompt_len` is a different
    /// transcript and a different `q`.
    ///
    /// Under `private-prompt` (`token_ids == None`) a value below `2^n_s_vars`
    /// needs the SUFFIX TIE in the proof — see [`Self::response`] — and then
    /// publishes the exact prompt length.
    pub prompt_len: u32,
    /// **THE RESPONSE** — the generated tokens, in order, `R` of them, claim `i`
    /// about position `prompt_len - 1 + i`. Non-empty, every entry
    /// `< 2^n_vocab_vars`, and the last claimed position must be inside the
    /// sequence.
    ///
    /// Each `response[i]` is claimed to be the argmax of row `prompt_len-1+i` of
    /// the logits — `torch.argmax` semantics, FIRST maximum wins, so a tie is
    /// broken to the lowest index rather than refused — and it is tied to an
    /// INDEX rather than to "some coordinate attains the max": the head REVEALS
    /// those rows, `verify_resident_head_sound` compares every other coordinate
    /// against the claimed one's, and no row can be a fiction because the logits
    /// claim the whole reduction is driven from is DERIVED from all of them at
    /// once — see [`Self::logits_value`].
    ///
    /// **TEACHER FORCING IS CHECKED, and it is what makes this a RESPONSE.** For
    /// every claimed position below the last one in the sequence, the token
    /// generated there must be the token FED at the next position:
    /// `response[i] == token_ids[prompt_len + i]`. Without it a prover could
    /// feed one string and report an unrelated one as "the response", and the
    /// `R` claims would be `R` unrelated facts rather than a continuation.
    ///
    /// **ON THE PRIVATE-PROMPT ARM IT IS THE SUFFIX TIE** (wire v30).
    /// `token_ids` is `None` there and the membership gather proves only that
    /// each `x0` row is SOME row of the table, so the check cannot be written
    /// against ids. Instead `embed_scatter::verify_embed_suffix` ties every row
    /// of the public run `[prompt_len, 2^n_s_vars)` to the table row its PUBLIC
    /// id names — `response[0..R-1]`, then pad id 0 — which is (T2) for every
    /// fed response token and pins the pad tail too. The ids are DERIVED from
    /// this field and [`Self::prompt_len`], never carried in `token_ids`. The
    /// tie's presence is required exactly when `prompt_len < 2^n_s_vars`, by
    /// `resident::model::sound::verify_model_sound_views`' arm screen (the one
    /// place that sees both statement and proof).
    ///
    /// # Sampling (future, committed)
    ///
    /// GREEDY only is built: every claimed position is an ARGMAX. The committed
    /// next increment is non-greedy sampling via DERIVED randomness — a
    /// Fiat-Shamir seed gives `u_p` per position, the server samples with `u_p`,
    /// and the proof claims `cdf_{t-1} <= u_p·Z < cdf_t` over
    /// `softmax(logits_p / T)`, with top-k / nucleus as a mask. Plausibility-only
    /// claims, and reveal-the-whole-row-as-the-claim, were both REJECTED.
    /// **Do not build sampling by revealing rows.**
    pub response: Vec<u32>,
    /// **THE PUBLIC END-OF-SEQUENCE SET** — what lets the claimed span stop
    /// BEFORE the window does.
    ///
    /// Empty (the default, and every pre-2026-09-22 statement) is the rule this
    /// statement had before: the span may be short only because the auditor
    /// asked about a short one, and nothing in the statement says so. Non-empty
    /// is a STOP RULE the verifier enforces:
    ///
    /// ```text
    ///   prompt_len - 1 + response.len() == 2^n_s_vars        (the span fills the window)
    ///   OR  response.last() is in eos_ids                    (it stopped at an EOS token)
    /// ```
    ///
    /// **Why the rule exists.** A window that must be filled makes an Instruct
    /// checkpoint ramble past its own `<|eot_id|>`, and every rambled token is a
    /// full-window forward. Letting the span end early without a rule is worse:
    /// a prover that may truncate anywhere truncates one token BEFORE the
    /// divergence it does not want claimed, and `R` argmax facts stop being an
    /// answer. Tying the stop to a PUBLIC token set makes truncation a claim the
    /// auditor pinned rather than a freedom the prover has.
    ///
    /// It is the auditor's parameter, not the checkpoint's: like
    /// [`Self::response`] it is compared by equality against
    /// [`crate::expectation::ModelExpectation::eos_ids`] and a proof carrying a
    /// different set is REFUSED BY NAME. A prover that appended its own
    /// truncation token to this vector has written a statement no auditor
    /// accepts, which is the same discipline `response` itself has.
    ///
    /// Screened by [`Self::shape_ok`]: every entry `< 2^n_vocab_vars`, the set
    /// STRICTLY INCREASING (so canonical, duplicate-free and length-bounded by
    /// the vocabulary — it was the one vector here with no arity pin and no
    /// order, `redteam-eos-hcap-2026-09-23.md` A6/A11), and the rule above.
    /// Both producers canonicalise, so an unsorted set is malformed rather than
    /// a second spelling of the same rule. ABSORBED by
    /// `resident::head::sound::absorb_output_claim`
    /// under the output-span domain tag, before any challenge — but only when
    /// NON-EMPTY, exactly as `absorb_token_ids` absorbs nothing at all on the
    /// private-prompt arm. That is what keeps a filled-window v29 transcript
    /// byte-identical to its v28 self.
    pub eos_ids: Vec<u32>,
    // NO `final_rf`. The head's RMSNorm row scale moved to
    // `zkml_reduction::resident::model::sound::ModelSoundProof` on 2026-08-20
    // (`BREAK3_RIDERS.md` §2.7), together with the per-layer `attn_r` / `mlp_rf`.
    // Its two screens did not move — `verify_resident_head_sound` still runs the
    // arity check and `row_scales_are_positive_dyadics` before the seed — and
    // neither did one Fiat-Shamir byte. What moved is which side of the recursive
    // wrapper the value ends up on. See the module docs' field sweep.
    /// The value of the logits multilinear at the challenge point — and, since
    /// the output binding landed, **DERIVED rather than claimed.**
    ///
    /// The head's Fiat–Shamir point is `[r_v ‖ r_s]`: the vocabulary half is
    /// squeezed AFTER all `R` revealed rows are absorbed, and the sequence half
    /// comes out of the BATCHED TIE — an `n_s_vars`-round sum-check against the
    /// public weight polynomial `q(s) = Σ_i ρ^i·eq(bin(p_i), s)` whose claimed
    /// sum the verifier computes from the revealed rows and whose final product
    /// check pins this value against a `q(r_s)` the verifier recomputes. So the
    /// verifier derives `logits_value` and REFUSES a statement that disagrees.
    /// The field survives as a redundant, checked copy so that the ~40
    /// in-process call sites that pass it keep compiling; nothing is trusted
    /// from it.
    ///
    /// `ponytail:` the reveal is `R · 2^n_vocab_vars` field elements (1 MB per
    /// claimed position at the real vocabulary), LINEAR in the response length.
    /// The tie is `n_s_vars` round polynomials whatever `R` is, so the head
    /// REDUCTION is not. Closing the reveal needs a committed logits matrix and
    /// the argmax range argument of `docs/findings/logit-row.md` §D.
    pub logits_value: Fe2,
    /// In LAYER order (layer 0 first). The reduction runs it in reverse.
    pub layers: Vec<LayerStatement>,
}

impl SoundInferenceStatement {
    /// A cheap structural screen an auditor can run BEFORE any arithmetic: are
    /// the per-layer lists the shape the dims demand?
    ///
    /// This is not a soundness check — it is the arity guard that keeps a
    /// truncating `zip` from silently accepting a short vector, the shape of
    /// defect the `eq_eval_ext` `debug_assert_eq!` (a no-op in release) leaves
    /// open in the prover crate. (Since 2026-08-12 that assert lives in
    /// `zkml_reduction::goldilocks::eq_eval`, the single body all nine former eq
    /// evaluations collapsed into; `eq_eval_ext` re-exports it. One address now,
    /// same defect shape, same reason for this screen.)
    /// Is every declared `log2` dimension at or below [`MAX_LOG2_DIM`]?
    ///
    /// Split out of [`Self::shape_ok`] so the CEILING ITSELF is testable. It
    /// used to be UNREACHABLE from `shape_ok`: proving that
    /// `n_s_vars == MAX_LOG2_DIM` is *accepted* needed a `final_rf` of `2^24`
    /// elements (134 MB) to get past the very next line, and `BREAK3_RIDERS.md`
    /// §2.7 has since moved that arity pin to the proof. Mutation testing found
    /// exactly that gap — every `>` in this predicate survived being turned into
    /// `>=`, because nothing exercised the boundary. The split stays regardless:
    /// this is where the eight comparisons live.
    ///
    /// # The two rope clauses are NOT redundant with the sum
    ///
    /// `a > MAX || b > MAX || a + b > MAX` looks like it has two dead disjuncts,
    /// since `a + b >= a`. They are the OVERFLOW GUARD: `usize::MAX + 1` panics in
    /// a debug build, and `||` short-circuits, so the per-field clauses are what
    /// stop the sum from ever being evaluated on values that would wrap. Deleting
    /// them turns a hostile statement back into a crash.
    fn dims_within_ceiling(&self) -> bool {
        let d = &self.dims;
        d.n_s_vars <= MAX_LOG2_DIM
            && d.n_model_vars <= MAX_LOG2_DIM
            && d.n_ff_vars <= MAX_LOG2_DIM
            && d.n_dim_vars <= MAX_LOG2_DIM
            && d.n_vocab_vars <= MAX_LOG2_DIM
            && self.rope.n_seq_vars <= MAX_LOG2_DIM
            && self.rope.n_dim_vars <= MAX_LOG2_DIM
            // The tables are 2^(n_seq_vars + n_dim_vars) elements EACH, so the
            // per-field ceilings do not bound them on their own.
            && self.rope.n_seq_vars + self.rope.n_dim_vars <= MAX_LOG2_DIM
    }

    pub fn shape_ok(&self) -> bool {
        self.shape_ok_inner(false)
    }

    /// Structural screen parameterized by the statement layer design.
    /// Training designs (`LD_BWD`) admit `response.is_empty()` at full `prompt_len`.
    pub fn shape_ok_for_design(&self, design: Option<crate::statement_v13::LayerDesign>) -> bool {
        self.shape_ok_inner(design_has_bwd(design))
    }

    fn shape_ok_inner(&self, allow_empty_response: bool) -> bool {
        let d = &self.dims;
        // THE SOUNDNESS PARAMETER IS NOT A PROVER CHOICE BELOW THE FLOOR.
        // `pcs_queries` reaches `LigeroPcs` unfiltered; the only refusal that
        // existed was `queries == 0`, so `T = 1` verified at ~2^-1 where the
        // design intends 2^-40. Third incarnation of one defect in this
        // primitive (query set from the commitment alone; then the column count
        // unchecked; now the count itself). `>=`, not `==` — see
        // [`MIN_PCS_QUERIES`] for the policy and its reasoning.
        if self.pcs_queries < MIN_PCS_QUERIES {
            return false;
        }
        // AN UNDEFINED HIDING BIT IS REFUSED, NOT MASKED OFF. A bit this build
        // does not implement is a pad an auditor would not derive and a prover
        // might have drawn, i.e. a `v.len()` disagreement dressed up as a
        // forward-compatible byte. Same policy as `silu_format`'s unknown
        // discriminant. The two DEFINED bits are re-priced per commitment, where
        // `n_vars` is known — `zkml_reduction::hash_pcs::hiding_is_a_promise_here`.
        if !self.hiding.well_formed() {
            return false;
        }
        // NO FILE CHOOSES THE AUDITOR'S MEMORY BUDGET — AND THIS RUNS BEFORE THE
        // SHIFT. These exponents become allocations in `verify_sound_inference`
        // (the RoPE tables, the causal mask) before the reduction runs, and `s`
        // below is itself `1 << n_s_vars` — a debug-build PANIC and a
        // release-build silent mask at 64. The ceiling therefore has to be the
        // FIRST thing checked about `dims`, not merely present: an earlier draft
        // of this clause sat after the shift and the gate caught it.
        // MEASURED: `rope.n_seq_vars = 32` in an 83 KB file asked for 128 GiB.
        // See [`MAX_LOG2_DIM`].
        if !self.dims_within_ceiling() {
            return false;
        }
        // THE ROPE SHAPE IS THE MODEL'S SHAPE, AND THE MODEL'S SHAPE IS
        // DERIVABLE — the clause [`MAX_LOG2_DIM`]'s doc names and defers.
        //
        // The deferral's stated blocker was `llama_mixed::decode_rope_cfg(pos)`,
        // "not audited". Round 11 enumerated every `RopeConfig` in the tree:
        // `decode_rope_cfg` is real but belongs to the STARK-bet decode family,
        // which has no statement type and never reaches `RopeStatement`.
        // `statement_of` is the only builder of this type and all three of its
        // callers pass `RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0)`.
        // So there is no caller for which any of these can legitimately differ.
        //
        // Deleting three free parameters is the smaller half. The larger half is
        // TOTALITY. `zkml_verify_file` promises "a malformed file is a REFUSAL,
        // not a crash", and `shape_ok` is the ONLY screen between the decoder and
        // `verify_sound_inference`'s derived-constants block. Without the two
        // shape clauses below, that block ABORTS on a statement that passes every
        // other screen — executed at
        // `zkml_proto::verifier_boundary::tests::a_statement_that_passes_the_shape_screen_never_reaches_a_derivation_that_aborts`:
        //
        //   * `n_dim_vars == 0` — `RopeConfig::tables` loops `0..dim/2`, emits
        //     zero entries at `dim = 1`, and `Matrix::new`'s `assert_eq!` fires.
        //     `RopeConfig::llama`'s own `n_dim_vars >= 1` guard is bypassed
        //     because `un_rope` builds the struct literal. This is
        //     `Dims::default()`, so it is the DEFAULT statement, not a corner.
        //   * an ODD `n_dim_vars` — `attn_exp_cfg`, inside
        //     `wide_exp_tables_spec`, asserts `n_dim_vars % 2 == 0`.
        //
        // Both are `assert!`, so release crashes too. Same class as the 83 KB /
        // 128 GiB finding with the bound in the other direction: `MAX_LOG2_DIM`
        // bounds these exponents from ABOVE, and nothing bounded them from below
        // or by parity.
        //
        // A rope shape merely *summing* to the model's is not enough. The only
        // downstream pin is `verify_gen_rope_chained_ext`'s table-LENGTH check
        // at `n_vars = n_s_vars + n_dim_vars`, which a re-split
        // (`n_seq_vars + 1, n_dim_vars - 1`) satisfies with a different rotation
        // — and it lands after the transcript has been walked, not before an
        // allocation.
        //
        // `q_base == 0` is round 10 §8's cheap partial on this boundary: the
        // prefill window starts at 0 and attends no cache, so a nonzero base is a
        // position this statement's own causal mask does not describe. Nonzero
        // `q_base` is a DECODE thing and decode does not come through here.
        // `theta_base` and `llama3_scaling` stay declared — they vary per
        // checkpoint (`build_real`) — see REDTEAM_ROUND10.md §8.
        //
        // And one more derived allocation, found in the same five lines:
        // `causal_mask_spec` built `s*s` elements, so it was QUADRATIC in a
        // field the ceiling bounds only linearly. At the accepted
        // `n_s_vars = 24` the 134 MB file that `final_rf`'s arity pin USED to
        // force (§2.7 moved the pin to the proof) asked for 2^48 elements — 2.25 PB, a WORSE amplification than the
        // measured 83 KB -> 128 GiB that produced `MAX_LOG2_DIM`. Same form as
        // the rope-sum clause in [`Self::dims_within_ceiling`], but it lives
        // here rather than there because that function's contract is per-field
        // ("is every declared log2 dimension at or below the ceiling") and this
        // is a statement about a DERIVED object.
        //
        // **ITS JUSTIFICATION IS NOW DEAD, and the clause DELIBERATELY IS NOT.**
        // The causal mask is no longer materialized on either side
        // (`causal_mask_mle`, WIDE_EXP_REDUCTION.md §8.1), so this amplification
        // does not exist any more. The clause stays because deleting it WIDENS
        // the accepted shape set, and that is a product decision with its own
        // evidence to gather — not a side effect of a mask optimisation. The
        // cost it imposes is unchanged and real: the sequence is capped at
        // 2^12 = 4096, exactly the reference configuration and no more, and
        // raising the constant is now a one-line change with nothing behind it.
        if self.rope.n_seq_vars != d.n_s_vars
            || self.rope.n_dim_vars != d.n_dim_vars
            || self.rope.q_base != 0
            || d.n_dim_vars == 0
            || d.n_dim_vars % 2 != 0
            || 2 * d.n_s_vars > MAX_LOG2_DIM
        {
            return false;
        }
        // **THE ROPE FORMAT DISCRIMINANT — the twin of the per-layer
        // `silu_format` screen below, and it was MISSING.**
        //
        // `zkml_reduction::verifier_boundary::un_rope` is TOTAL on this byte
        // (`1 => Bf16, _ => Fp8`), so 255 of its 256 values are a second
        // spelling of Fp8 and the two producers in the tree emit only `0` and
        // `1` (`verifier_boundary::rope_statement`). Refused rather than
        // defaulted, for the same reason the nonlinearity selector is: silently
        // choosing between two non-equivalent behaviours is the defect.
        //
        // It is NOT a wrong-output-verifies hole — the auditor's RoPE tables are
        // DERIVED from this field, so a mis-declaration is a wrong rotation and
        // fails arithmetically. What it is is MALLEABILITY of the declaration: a
        // proof artefact carries the statement opaquely, so a prover that can
        // re-spell a VERIFIED statement 254 ways can re-spell its digest 254
        // ways, while `no_two_byte_strings_decode_to_the_same_statement` proves
        // only that the DECODER is injective, which it is.
        //
        // Found on the training side first (`TrainStepStatement::shape_ok`,
        // whose comment named this twin as unfixed); closed here 2026-08-25.
        // 2 and 3 are the correctly rounded formats of statement v1.3; the
        // version coupling is checked where the version is known.
        if self.rope.table_format > 3 {
            return false;
        }
        // `let s = 1 << d.n_s_vars` USED TO LIVE HERE, guarding the three
        // row-scale arities. §2.7 moved those vectors to `ModelSoundProof`, so
        // `shape_ok` has nothing of that shape left to measure and the three pins
        // moved to the sites that consume the vectors — which is where the
        // in-process path always checked them. Only the non-empty clause stays,
        // and it stays SEPARATE from the layer loop below for the reason mutation
        // testing recorded: `all()` over an empty iterator is `true`.
        if self.layers.is_empty() {
            return false;
        }
        // **A FLOOR UNDER `n_s_vars`, AND IT IS LOAD-BEARING FOR THE PRIVATE ARM.**
        // It is what makes "no token ids" unambiguous everywhere downstream: a
        // public prompt has `2^n_s_vars >= 2` of them, so the EMPTY slice
        // `resident::head::sound::absorb_token_ids` reads as the private arm cannot
        // occur on the public one. The membership argument's other two arities
        // (`n_model_vars`, `n_vocab_vars`) are refused by
        // `embed_scatter::verify_embed_membership` itself and are NOT floored
        // here, because `minimal_boundary_statement` is a legitimate `shape_ok`
        // fixture at zero and this screen is not the place to retire it.
        if d.n_s_vars < 1 {
            return false;
        }
        // **THE TOKEN SCREEN, AND IT IS A TOTALITY GUARD BEFORE IT IS ANYTHING
        // ELSE.** `embed_scatter::public_onehot_eval` ASSERTS both of these
        // (`ids length`, `token id {tok} out of vocab`) — it was written for the
        // training path, where the ids come from a caller. Out of process they
        // come from a hostile file, and an assert is a crash, not a refusal.
        // Both shifts are safe here because `dims_within_ceiling` has already
        // run. A `usize` cast of a `u32` cannot lose bits on any supported
        // target, and `n_vocab_vars <= MAX_LOG2_DIM = 24` keeps the comparison
        // inside `u32`.
        match &self.token_ids {
            Some(ids) => {
                if ids.len() != 1usize << d.n_s_vars
                    || ids.iter().any(|&t| (t as usize) >= 1usize << d.n_vocab_vars)
                {
                    return false;
                }
            }
            // **THE PRIVATE ARM IS FAIL-CLOSED HERE, AND THIS IS THE ONLY PLACE
            // IT CAN BE.** A statement that declines to name the prompt but whose
            // `x0` commitment is RECOGNISABLE has published the prompt to anyone
            // willing to guess it and check — that is exactly how
            // `ModelExpectation::check` pins a run today. So `token_ids: None`
            // without `hiding.x0` is not a weaker statement, it is a misleading
            // one, and it is refused before any arithmetic.
            None => {
                if !self.hiding.x0() {
                    return false;
                }
            }
        }
        // THE CLAIMED RESPONSE must name real positions and real vocabulary
        // entries: `prompt_len - 1 + i` indexes a revealed row and the row-scale
        // vector, `response[i]` indexes inside a row, and both reach `usize`
        // arithmetic and `Vec` indexing downstream.
        let s_len = 1usize << d.n_s_vars;
        let training_empty = allow_empty_response && self.response.is_empty();
        if training_empty {
            if self.prompt_len as usize != s_len || !self.eos_ids.is_empty() {
                return false;
            }
        } else {
            if self.prompt_len < 1
                || (self.prompt_len as usize) > s_len
                || self.response.is_empty()
                || (self.prompt_len as usize) - 1 + self.response.len() > s_len
                || self.response.iter().any(|&t| (t as usize) >= 1usize << d.n_vocab_vars)
                || self.eos_ids.iter().any(|&t| (t as usize) >= 1usize << d.n_vocab_vars)
                // **THE EOS SET IS CANONICAL OR IT IS MALFORMED.** It was the one
                // vector in this statement with no arity pin and no order: every
                // entry was bounded, the LENGTH was not, and `[2,1]`, `[1,2]` and
                // `[1,1,2]` were three spellings of one rule that
                // `ModelExpectation`'s `!=` reads as three different auditor
                // parameters. STRICTLY INCREASING is both pins at once —
                // duplicate-free, order-free, and bounded by the vocabulary because
                // there are only that many distinct ids below it. Both producers
                // canonicalise, so this refuses only sets no honest producer writes.
                // Duplicated in `resident::head::sound::OutputClaim::in_range`, the
                // body both the in-process path and the boundary reach.
                || self.eos_ids.len() > 1usize << d.n_vocab_vars
                || self.eos_ids.windows(2).any(|w| w[0] >= w[1])
            {
                return false;
            }
            // **THE EOS STOP RULE.** A span that ends before the window end is only
            // admissible when its LAST claimed token is in the public EOS set. With
            // an empty set that is the pre-2026-09-22 shape — the span must reach
            // the window end — and with a non-empty one it is "the model said it was
            // done". Without it a prover truncates one token before any divergence
            // it dislikes; see `Self::eos_ids`. Duplicated in
            // `resident::head::sound::OutputClaim::span_ends_legally`, which is the
            // BODY both the in-process path and the auditor's boundary reach — this
            // one is the auditor's pre-arithmetic screen, same pairing as the
            // private-prompt refusal below.
            let fills = (self.prompt_len as usize) - 1 + self.response.len() == s_len;
            let last = *self.response.last().expect("non-empty, checked above");
            if !fills && !self.eos_ids.contains(&last) {
                return false;
            }
        }
        // **THE PRIVATE-PROMPT ARM MAY NOW CLAIM A SHORT PROMPT** (wire v30).
        // This screen used to refuse `token_ids: None` with `prompt_len < S` by
        // name: teacher forcing needs the fed ids and the membership gather ties
        // nothing, so a multi-position response would have been `R` unrelated
        // argmax facts. The SUFFIX TIE (`embed_scatter::verify_embed_suffix`)
        // is that teacher forcing on this arm — every public row of `x0` is the
        // table row its public id names, response then pad — and it lives in
        // the PROOF, which this screen cannot see. So the requirement moved to
        // `resident::model::sound::verify_model_sound_views`' arm screen: a
        // short prompt without the tie, or a full window with one, is refused
        // there, in both directions. Nothing is relaxed that the proof does not
        // pay for. What the relaxation DOES publish is `prompt_len` itself —
        // the exact prompt length (2026-09-23, `archive:soundness`).
        self.layers.iter().all(|l| {
            // The nonlinearity selector: an unknown discriminant is REFUSED. A
            // decoder that defaulted to fp8 would silently verify a bf16 run
            // against the wrong derived table — the exact shape of the `un_rope`
            // mutation that `verifier_boundary` found by mutation testing.
            (l.silu_format == SILU_FORMAT_FP8 || l.silu_format == SILU_FORMAT_BF16)
                // ONE root per attention projection, not one per head: the
                // inference prover fuses each projection's head slices under a
                // single commitment so that ONE opening discharges all of them
                // (`resident::attn::sound::CommittedHeads`). `LeafFracs` stays
                // PER HEAD — the exponents are per-tensor facts the auditor
                // reads off its own copy of the weights, and the fusion does
                // not merge them.
                && l.roots.wq.len() == 1
                && l.roots.wo.len() == 1
                && l.roots.wk.len() == 1
                && l.roots.wv.len() == 1
                && l.leaves.wq.len() == d.n_q_heads
                && l.leaves.wo.len() == d.n_q_heads
                && l.leaves.wk.len() == d.n_kv_heads
                && l.leaves.wv.len() == d.n_kv_heads
                && l.declared.num.len() == d.n_q_heads
                && l.mlp_table_inputs.len() == l.mlp_table_outputs.len()
        })
    }

    /// Every Merkle root this statement is about, in the canonical order the
    /// transcript seeding uses: `x0`, the EMBEDDING TABLE, the unembedding, then
    /// per layer `wq* wo* wk* wv* gate up down`.
    ///
    /// `w_embed_root` sits second because the prover's `roots` vector in
    /// `resident::model::sound::prove_model_sound` builds it there; the two orders
    /// are one protocol and the FS fingerprint gate is what pins them together.
    pub fn roots(&self) -> Vec<Root> {
        let mut v = vec![self.x0_root, self.w_embed_root, self.w_unemb_root];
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
}

// ---------------------------------------------------------------------------
// THE WIRE FORMAT
//
// `SoundInferenceStatement` was built to be wire-SHAPED (plain owned data, no
// handles). This is the wire. It is hand-written against `crate::wire` rather
// than derived, because deriving needs `serde`, and `zkml-verifier` having zero
// dependencies is the mutation-tested mechanism that keeps the type handle-free
// in the first place (see `verifier_boundary::tests::
// boundary_crate_has_no_dependencies`). ~120 lines is the price of that gate
// staying green, and it buys the stricter decoder the module docs describe.
//
// A useful property falls out of hand-writing it: EVERY FIELD APPEARS TWICE
// HERE, once written and once read. Adding a field to the statement and
// forgetting the codec is caught by `statement_wire_covers_every_field`, which
// mutates one field at a time and demands the bytes move.
// ---------------------------------------------------------------------------

use crate::wire::{self, Reader, WireError};

pub(crate) fn put_fev(w: &mut Vec<u8>, v: &[Fe]) {
    wire::put_vec(w, v, |w, x| wire::put_u64(w, *x));
}
pub(crate) fn get_fev(r: &mut Reader<'_>) -> Result<Vec<Fe>, WireError> {
    r.vec(|r| r.u64())
}
pub(crate) fn put_u32v(w: &mut Vec<u8>, v: &[u32]) {
    wire::put_vec(w, v, |w, x| wire::put_u32(w, *x));
}
pub(crate) fn get_u32v(r: &mut Reader<'_>) -> Result<Vec<u32>, WireError> {
    r.vec(|r| r.u32())
}

impl Dims {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [
            self.n_s_vars,
            self.n_model_vars,
            self.n_ff_vars,
            self.n_dim_vars,
            self.n_q_heads,
            self.n_kv_heads,
            self.n_vocab_vars,
        ] {
            wire::put_usize(w, v);
        }
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(Dims {
            n_s_vars: r.usize()?,
            n_model_vars: r.usize()?,
            n_ff_vars: r.usize()?,
            n_dim_vars: r.usize()?,
            n_q_heads: r.usize()?,
            n_kv_heads: r.usize()?,
            n_vocab_vars: r.usize()?,
        })
    }
}

impl RopeStatement {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        wire::put_usize(w, self.n_seq_vars);
        wire::put_usize(w, self.n_dim_vars);
        wire::put_usize(w, self.q_base);
        wire::put_f64(w, self.theta_base);
        wire::put_opt(w, &self.llama3_scaling, |w, (a, b, c, d)| {
            wire::put_f64(w, *a);
            wire::put_f64(w, *b);
            wire::put_f64(w, *c);
            wire::put_usize(w, *d);
        });
        wire::put_u8(w, self.table_format);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(RopeStatement {
            n_seq_vars: r.usize()?,
            n_dim_vars: r.usize()?,
            q_base: r.usize()?,
            theta_base: r.f64()?,
            llama3_scaling: r.opt(|r| Ok((r.f64()?, r.f64()?, r.f64()?, r.usize()?)))?,
            table_format: r.u8()?,
        })
    }
}

impl LeafFracs {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        put_u32v(w, &self.wq);
        put_u32v(w, &self.wo);
        put_u32v(w, &self.wk);
        put_u32v(w, &self.wv);
        wire::put_u32(w, self.gate);
        wire::put_u32(w, self.up);
        wire::put_u32(w, self.down);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LeafFracs {
            wq: get_u32v(r)?,
            wo: get_u32v(r)?,
            wk: get_u32v(r)?,
            wv: get_u32v(r)?,
            gate: r.u32()?,
            up: r.u32()?,
            down: r.u32()?,
        })
    }
}

impl DeclaredFracs {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [self.x, self.n1, self.v_pre, self.rope_out, self.attn] {
            wire::put_u32(w, v);
        }
        wire::put_opt(w, &self.avn, |w, v| wire::put_u32(w, *v));
        put_u32v(w, &self.num);
        wire::put_u32(w, self.xc);
        wire::put_opt(w, &self.normed_edge, |w, (a, b)| {
            wire::put_u32(w, *a);
            wire::put_u32(w, *b);
        });
        for v in [self.gate, self.h, self.h_op, self.h_s] {
            wire::put_u32(w, v);
        }
        wire::put_usize(w, self.h_op_block);
        wire::put_u32(w, self.out);
        wire::put_u32(w, self.x3);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(DeclaredFracs {
            x: r.u32()?,
            n1: r.u32()?,
            v_pre: r.u32()?,
            rope_out: r.u32()?,
            attn: r.u32()?,
            avn: r.opt(|r| r.u32())?,
            num: get_u32v(r)?,
            xc: r.u32()?,
            normed_edge: r.opt(|r| Ok((r.u32()?, r.u32()?)))?,
            gate: r.u32()?,
            h: r.u32()?,
            h_op: r.u32()?,
            h_s: r.u32()?,
            h_op_block: r.usize()?,
            out: r.u32()?,
            x3: r.u32()?,
        })
    }
}

impl LayerRoots {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [&self.wq, &self.wo, &self.wk, &self.wv] {
            wire::put_vec(w, v, |w, x| wire::put_arr32(w, x));
        }
        wire::put_arr32(w, &self.gate);
        wire::put_arr32(w, &self.up);
        wire::put_arr32(w, &self.down);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerRoots {
            wq: r.vec(|r| r.arr32())?,
            wo: r.vec(|r| r.arr32())?,
            wk: r.vec(|r| r.arr32())?,
            wv: r.vec(|r| r.arr32())?,
            gate: r.arr32()?,
            up: r.arr32()?,
            down: r.arr32()?,
        })
    }
}

impl LayerStatement {
    fn put(&self, w: &mut Vec<u8>) {
        self.roots.put(w);
        self.declared.put(w);
        self.leaves.put(w);
        // §2.7: `attn_r` / `mlp_rf` used to be written here.
        put_fev(w, &self.mlp_table_inputs);
        put_fev(w, &self.mlp_table_outputs);
        wire::put_u8(w, self.silu_format);
        wire::put_u32(w, self.silu_index.gate_frac);
        wire::put_i64(w, self.silu_index.gate_shift);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerStatement {
            roots: LayerRoots::get(r)?,
            declared: DeclaredFracs::get(r)?,
            leaves: LeafFracs::get(r)?,
            mlp_table_inputs: get_fev(r)?,
            mlp_table_outputs: get_fev(r)?,
            silu_format: r.u8()?,
            silu_index: SiluIndex { gate_frac: r.u32()?, gate_shift: r.i64()? },
        })
    }
}

impl SoundInferenceStatement {
    /// Serialize to bytes. Deterministic and canonical: the same statement always
    /// produces the same bytes, which is what makes it hashable as a public input.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        wire::put_usize(&mut w, self.pcs_queries);
        // Beside `pcs_queries` because it is the other public PCS parameter, and
        // read back in the same position. One byte; the mask has room for the
        // activation class if it ever gets the plumbing.
        w.push(self.hiding.0);
        self.dims.put(&mut w);
        self.rope.put(&mut w);
        wire::put_arr32(&mut w, &self.x0_root);
        wire::put_u32(&mut w, self.x0_frac);
        wire::put_arr32(&mut w, &self.w_unemb_root);
        wire::put_u32(&mut w, self.w_unemb_frac);
        wire::put_arr32(&mut w, &self.w_embed_root);
        // THE PROMPT TAG. A one-byte discriminant rather than a length of zero:
        // `n_s_vars >= 1` makes an empty id list unreachable on the public arm, so
        // a bare length WOULD be unambiguous — but a reader that has to infer an
        // arm from a length is the shape of defect this codec exists to avoid, and
        // a tag costs one byte against a 16 KB id vector.
        match &self.token_ids {
            Some(ids) => {
                wire::put_u8(&mut w, 1);
                put_u32v(&mut w, ids);
            }
            None => wire::put_u8(&mut w, 0),
        }
        wire::put_u32(&mut w, self.prompt_len);
        put_u32v(&mut w, &self.response);
        put_u32v(&mut w, &self.eos_ids);
        // §2.7: `final_rf` used to be written here.
        for c in self.logits_value {
            wire::put_u64(&mut w, c);
        }
        wire::put_vec(&mut w, &self.layers, |w, l| l.put(w));
        w
    }

    /// Parse bytes produced by [`Self::to_bytes`].
    ///
    /// TOTAL: every malformed input — truncated, over-long length prefix, unknown
    /// `Option` tag, trailing garbage — returns `Err`. It never panics and never
    /// allocates on an unvalidated length.
    ///
    /// It does NOT check that the statement is well-formed as a STATEMENT: use
    /// [`Self::shape_ok`] for that, and note that neither is a soundness check.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        let out = SoundInferenceStatement {
            pcs_queries: r.usize()?,
            hiding: HidingPolicy(r.u8()?),
            dims: Dims::get(&mut r)?,
            rope: RopeStatement::get(&mut r)?,
            x0_root: r.arr32()?,
            x0_frac: r.u32()?,
            w_unemb_root: r.arr32()?,
            w_unemb_frac: r.u32()?,
            w_embed_root: r.arr32()?,
            token_ids: match r.u8()? {
                0 => None,
                1 => Some(get_u32v(&mut r)?),
                _ => return Err(WireError::BadFraming),
            },
            prompt_len: r.u32()?,
            response: get_u32v(&mut r)?,
            eos_ids: get_u32v(&mut r)?,
            logits_value: {
                let mut v = Fe2::default();
                for c in v.iter_mut() {
                    *c = r.u64()?;
                }
                v
            },
            layers: r.vec(LayerStatement::get)?,
        };
        r.finish()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A statement with every field non-default and every `Option` inhabited, so
    /// the codec gates below exercise both arms of every tag.
    fn populated() -> SoundInferenceStatement {
        SoundInferenceStatement {
            pcs_queries: 40,
            // NOT the `Default`: a wire-coverage mutant that flips a field to a
            // value the base already holds is the gate that passes under its own
            // mutant, which this repo has shipped once already.
            hiding: HidingPolicy::new(false, true),
            dims: Dims {
                n_s_vars: 2,
                n_model_vars: 3,
                n_ff_vars: 4,
                n_dim_vars: 1,
                n_q_heads: 2,
                n_kv_heads: 1,
                n_vocab_vars: 5,
            },
            rope: RopeStatement {
                n_seq_vars: 2,
                n_dim_vars: 1,
                q_base: 7,
                theta_base: 500000.0,
                llama3_scaling: Some((8.0, 1.0, 4.0, 8192)),
                table_format: 1,
            },
            x0_root: [3u8; 32],
            x0_frac: 4,
            w_unemb_root: [5u8; 32],
            w_unemb_frac: 9,
            w_embed_root: [6u8; 32],
            token_ids: Some(vec![1, 30, 0, 31]),
            prompt_len: 3,
            response: vec![30, 31],
            eos_ids: vec![31, 29],
            logits_value: { let mut v = crate::Fe2::default(); v[0] = u64::MAX - 1; v[1] = 17; v },
            layers: vec![LayerStatement {
                roots: LayerRoots {
                    wq: vec![[9u8; 32], [10u8; 32]],
                    wo: vec![[11u8; 32], [12u8; 32]],
                    wk: vec![[13u8; 32]],
                    wv: vec![[14u8; 32]],
                    gate: [15u8; 32],
                    up: [16u8; 32],
                    down: [17u8; 32],
                },
                declared: DeclaredFracs {
                    x: 1,
                    n1: 2,
                    v_pre: 3,
                    rope_out: 4,
                    attn: 5,
                    avn: Some(18),
                    num: vec![6, 7],
                    xc: 8,
                    normed_edge: Some((9, 10)),
                    gate: 11,
                    h: 12,
                    h_op: 13,
                    h_s: 14,
                    h_op_block: 15,
                    out: 16,
                    x3: 17,
                },
                leaves: LeafFracs {
                    wq: vec![1, 2],
                    wo: vec![3, 4],
                    wk: vec![5],
                    wv: vec![6],
                    gate: 7,
                    up: 8,
                    down: 9,
                },
                mlp_table_inputs: vec![29, 30],
                mlp_table_outputs: vec![31, 32],
                silu_format: SILU_FORMAT_BF16,
                silu_index: SiluIndex { gate_frac: 36, gate_shift: -37 },
            }],
        }
    }

    /// GATE: bit-exact round trip, both directions. `decode(encode(x)) == x` AND
    /// `encode(decode(b)) == b` — the second is the one that catches an encoding
    /// with slack in it (two byte strings for one value).
    #[test]
    fn statement_round_trips_bit_exactly() {
        let s = populated();
        let b = s.to_bytes();
        let back = SoundInferenceStatement::from_bytes(&b).expect("decodes");
        assert_eq!(back, s, "decode(encode(s)) must equal s");
        assert_eq!(back.to_bytes(), b, "encode(decode(b)) must equal b");

        // The `None` arms too.
        let mut s2 = populated();
        s2.rope.llama3_scaling = None;
        s2.layers[0].declared.normed_edge = None;
        let b2 = s2.to_bytes();
        assert_eq!(SoundInferenceStatement::from_bytes(&b2).unwrap(), s2);
        assert_ne!(b2, b, "the tag arms must produce different bytes");
    }

    /// GATE: the codec covers EVERY field.
    ///
    /// Hand-written codecs rot by omission — a field is added to the struct, the
    /// `put`/`get` pair is not updated, and the round trip still passes because
    /// the field silently takes its `Default` on the way back. This mutates one
    /// field at a time and demands the BYTES change; a field the codec ignores
    /// produces identical bytes and fails here.
    #[test]
    fn statement_wire_covers_every_field() {
        let base = populated();
        let bb = base.to_bytes();
        let mut mutants: Vec<(&str, SoundInferenceStatement)> = Vec::new();
        let mut mutate = |name: &'static str, f: &dyn Fn(&mut SoundInferenceStatement)| {
            let mut m = populated();
            f(&mut m);
            mutants.push((name, m));
        };
        mutate("pcs_queries", &|s| { s.pcs_queries += 1; });
        mutate("hiding", &|s| { s.hiding = HidingPolicy::new(true, false); });
        mutate("dims.n_s_vars", &|s| { s.dims.n_s_vars += 1; });
        mutate("dims.n_model_vars", &|s| { s.dims.n_model_vars += 1; });
        mutate("dims.n_ff_vars", &|s| { s.dims.n_ff_vars += 1; });
        mutate("dims.n_dim_vars", &|s| { s.dims.n_dim_vars += 1; });
        mutate("dims.n_q_heads", &|s| { s.dims.n_q_heads += 1; });
        mutate("dims.n_kv_heads", &|s| { s.dims.n_kv_heads += 1; });
        mutate("dims.n_vocab_vars", &|s| { s.dims.n_vocab_vars += 1; });
        mutate("rope.n_seq_vars", &|s| { s.rope.n_seq_vars += 1; });
        mutate("rope.n_dim_vars", &|s| { s.rope.n_dim_vars += 1; });
        mutate("rope.q_base", &|s| { s.rope.q_base += 1; });
        mutate("rope.theta_base", &|s| { s.rope.theta_base += 1.0; });
        mutate("rope.llama3_scaling", &|s| { s.rope.llama3_scaling = None; });
        mutate("rope.llama3.factor", &|s| { s.rope.llama3_scaling.as_mut().unwrap().0 += 1.0; });
        mutate("rope.llama3.low", &|s| { s.rope.llama3_scaling.as_mut().unwrap().1 += 1.0; });
        mutate("rope.llama3.high", &|s| { s.rope.llama3_scaling.as_mut().unwrap().2 += 1.0; });
        mutate("rope.llama3.origmax", &|s| { s.rope.llama3_scaling.as_mut().unwrap().3 += 1; });
        mutate("rope.table_format", &|s| { s.rope.table_format ^= 1; });
        mutate("x0_root", &|s| { s.x0_root[0] ^= 1; });
        mutate("w_unemb_frac", &|s| { s.w_unemb_frac += 1; });
        mutate("w_embed_root", &|s| { s.w_embed_root[0] ^= 1; });
        mutate("token_ids", &|s| { s.token_ids.as_mut().expect("public arm")[1] += 1; });
        mutate("token_ids.len", &|s| { s.token_ids.as_mut().expect("public arm").push(3); });
        // **THE PROMPT ARM ITSELF** (wire v19). Without this a codec that wrote
        // the tag and never read it — or read it and ignored it — round-trips
        // every public statement perfectly and silently turns the private arm
        // into the public one, which is the whole change.
        mutate("token_ids.arm", &|s| { s.token_ids = None; });
        mutate("prompt_len", &|s| { s.prompt_len += 1; });
        mutate("response", &|s| { s.response[0] += 1; });
        // THE RESPONSE LENGTH is `R` and `R` is on the wire nowhere else: the
        // head derives its row count from it, so a codec that dropped the length
        // would reparse a different number of revealed rows.
        mutate("response.len", &|s| { s.response.push(7); });
        mutate("eos_ids", &|s| { s.eos_ids[0] -= 1; });
        mutate("eos_ids.len", &|s| { s.eos_ids.push(7); });
        // **THE STOP RULE'S ARM.** Empty is "the span must fill the window" and
        // non-empty is "it may stop at an EOS token", so a codec that dropped
        // this vector would reparse a truncating statement as a filling one and
        // accept a span no auditor licensed.
        mutate("eos_ids.arm", &|s| { s.eos_ids.clear(); });
        mutate("x0_frac", &|s| { s.x0_frac += 1; });
        mutate("w_unemb_root", &|s| { s.w_unemb_root[31] ^= 1; });
        mutate("logits_value.c0", &|s| { s.logits_value[0] ^= 1; });
        mutate("logits_value.c1", &|s| { s.logits_value[1] ^= 1; });
        mutate("layers", &|s| { s.layers.clear(); });
        mutate("roots.wq", &|s| { s.layers[0].roots.wq[0][0] ^= 1; });
        mutate("roots.wo", &|s| { s.layers[0].roots.wo[1][0] ^= 1; });
        mutate("roots.wk", &|s| { s.layers[0].roots.wk[0][0] ^= 1; });
        mutate("roots.wv", &|s| { s.layers[0].roots.wv[0][0] ^= 1; });
        mutate("roots.gate", &|s| { s.layers[0].roots.gate[0] ^= 1; });
        mutate("roots.up", &|s| { s.layers[0].roots.up[0] ^= 1; });
        mutate("roots.down", &|s| { s.layers[0].roots.down[0] ^= 1; });
        mutate("declared.x", &|s| { s.layers[0].declared.x += 1; });
        mutate("declared.n1", &|s| { s.layers[0].declared.n1 += 1; });
        mutate("declared.v_pre", &|s| { s.layers[0].declared.v_pre += 1; });
        mutate("declared.rope_out", &|s| { s.layers[0].declared.rope_out += 1; });
        mutate("declared.attn", &|s| { s.layers[0].declared.attn += 1; });
        // THE REQUANT DOMAIN, both halves: the PRESENCE (which IS the domain) and
        // the VALUE. A codec that dropped the presence would decode every
        // head-domain proof as a `U`-domain one.
        mutate("declared.avn", &|s| { s.layers[0].declared.avn = None; });
        mutate("declared.avn.value", &|s| { *s.layers[0].declared.avn.as_mut().unwrap() += 1; });
        mutate("declared.num", &|s| { s.layers[0].declared.num[1] += 1; });
        mutate("declared.xc", &|s| { s.layers[0].declared.xc += 1; });
        mutate("declared.normed_edge", &|s| { s.layers[0].declared.normed_edge = None; });
        mutate("declared.normed_edge.1", &|s| { s.layers[0].declared.normed_edge.as_mut().unwrap().1 += 1; });
        mutate("declared.gate", &|s| { s.layers[0].declared.gate += 1; });
        mutate("declared.h", &|s| { s.layers[0].declared.h += 1; });
        mutate("declared.h_op", &|s| { s.layers[0].declared.h_op += 1; });
        mutate("declared.h_s", &|s| { s.layers[0].declared.h_s += 1; });
        mutate("declared.h_op_block", &|s| { s.layers[0].declared.h_op_block += 1; });
        mutate("declared.out", &|s| { s.layers[0].declared.out += 1; });
        mutate("declared.x3", &|s| { s.layers[0].declared.x3 += 1; });
        mutate("leaves.wq", &|s| { s.layers[0].leaves.wq[0] += 1; });
        mutate("leaves.wo", &|s| { s.layers[0].leaves.wo[1] += 1; });
        mutate("leaves.wk", &|s| { s.layers[0].leaves.wk[0] += 1; });
        mutate("leaves.wv", &|s| { s.layers[0].leaves.wv[0] += 1; });
        mutate("leaves.gate", &|s| { s.layers[0].leaves.gate += 1; });
        mutate("leaves.up", &|s| { s.layers[0].leaves.up += 1; });
        mutate("leaves.down", &|s| { s.layers[0].leaves.down += 1; });
        mutate("mlp_table_inputs", &|s| { s.layers[0].mlp_table_inputs[0] += 1; });
        mutate("mlp_table_outputs", &|s| { s.layers[0].mlp_table_outputs[1] += 1; });
        mutate("silu_format", &|s| { s.layers[0].silu_format = SILU_FORMAT_FP8; });
        mutate("silu_index.gate_frac", &|s| { s.layers[0].silu_index.gate_frac += 1; });
        mutate("silu_index.gate_shift", &|s| { s.layers[0].silu_index.gate_shift -= 1; });

        for (name, m) in mutants {
            assert_ne!(m, base, "the mutation for `{name}` did not change the statement");
            assert_ne!(
                m.to_bytes(),
                bb,
                "field `{name}` is NOT covered by the wire format: mutating it \
                 produced identical bytes, so a decoder would silently drop it"
            );
            assert_eq!(
                SoundInferenceStatement::from_bytes(&m.to_bytes()).unwrap(),
                m,
                "field `{name}` does not survive the round trip"
            );
        }
    }

    /// GATE: every truncation of a real statement is a clean `Err`.
    /// No panic, no hang, no allocation blow-up.
    #[test]
    fn every_truncation_of_a_statement_rejects_cleanly() {
        let b = populated().to_bytes();
        for cut in 0..b.len() {
            assert!(
                SoundInferenceStatement::from_bytes(&b[..cut]).is_err(),
                "a statement truncated to {cut}/{} bytes must be refused",
                b.len()
            );
        }
        let mut extra = b.clone();
        extra.push(0);
        assert_eq!(
            SoundInferenceStatement::from_bytes(&extra),
            Err(WireError::TrailingBytes)
        );
    }

    /// GATE: a forged length prefix anywhere in a statement is refused, not
    /// allocated. Sweeps every 8-byte-aligned window and slams `u64::MAX` into it.
    #[test]
    fn a_forged_length_prefix_anywhere_cannot_blow_up_the_decoder() {
        let b = populated().to_bytes();
        for off in (0..b.len().saturating_sub(8)).step_by(1) {
            let mut m = b.clone();
            m[off..off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            // Whatever this decodes to, it must RETURN. If `off` happened not to
            // be a length prefix the decode may still succeed on a different
            // statement; the property under test is termination without a panic
            // and without an unbounded allocation.
            let _ = SoundInferenceStatement::from_bytes(&m);
        }
    }

    /// The statement is plain owned data: it round-trips through a clone and
    /// compares by value. A type that held a handle could not do this.
    #[test]
    fn statement_is_plain_owned_data() {
        let s = SoundInferenceStatement { pcs_queries: 40, ..Default::default() };
        assert_eq!(s.clone(), s);
    }

    /// **THE LABEL IS A CONSTANT, AND THE STATEMENT CANNOT NAME ONE.**
    ///
    /// Two properties, both of which a future "just add the field back for
    /// flexibility" refactor has to break loudly:
    ///
    /// 1. The wire image of a statement contains no room for a label. Asserted
    ///    structurally: the encoder's first items are `pcs_queries` and the
    ///    single `hiding` byte, and the decoder reads `dims` immediately after
    ///    them, so `to_bytes` is exactly `8 + 1 + sizeof(rest)`. A `Vec<u8>` field
    ///    would add at least its own 8-byte length prefix, so the two encodings
    ///    can never coincide — which is the property, and it survives fixed-width
    ///    fields joining the prefix. `hiding` is one of those: a `u8` mask of PCS
    ///    public parameters, written raw with no prefix (wire v15).
    /// 2. The constant's BYTES are part of the protocol, like `MIN_PCS_QUERIES`'s
    ///    `40`. Changing them is a wire break for every proof ever produced, so it
    ///    must be a deliberate act with a test to update.
    #[test]
    fn the_transcript_label_is_a_protocol_constant_and_not_a_statement_field() {
        assert_eq!(SOUND_INFERENCE_LABEL, b"zkml/sound-inference/v1");
        assert!(!SOUND_INFERENCE_LABEL.is_empty(), "the empty label verified; see the constant");

        // The field is gone from the wire: the 8 bytes of `pcs_queries` and the
        // one `hiding` byte are immediately followed by `dims.n_s_vars`, with no
        // length prefix anywhere among them.
        let s = populated();
        let b = s.to_bytes();
        let mut want = Vec::new();
        wire::put_usize(&mut want, s.pcs_queries);
        want.push(s.hiding.0);
        s.dims.put(&mut want);
        assert!(
            b.starts_with(&want),
            "a `transcript_label` (or any other LENGTH-PREFIXED field) has been \
             inserted ahead of `dims`; the statement's seed must stay underivable \
             from the file"
        );
    }

    // `shape_ok_rejects_a_short_row_scale` USED TO BE HERE. It gated
    // `shape_ok`'s three row-scale arity clauses, and `BREAK3_RIDERS.md` §2.7
    // moved the three vectors to `ModelSoundProof`, so `shape_ok` no longer has
    // an arity of that shape to refuse. The pin did NOT go away with the clause,
    // it moved to the sites that consume the vectors:
    //
    //   * the head — `resident::head::sound::verify_resident_head_sound`'s
    //     `rf.len() != s`, gated by
    //     `zkml_proto::resident::model::sound::tests::a_short_row_scale_vector_in_the_proof_is_refused`;
    //   * attention and MLP — `resident::reduce::verify_rowscale_reduce`'s
    //     `scale.len() != 1 << n_row_vars`, gated by the same test's other arms;
    //   * the per-layer COUNT — `verify_model_sound_views` against `views.len()`.
    //
    // That gate is a WHOLE-MODEL refusal through the real verifier rather than a
    // predicate call, which is strictly the stronger form: this one asserted that
    // a screen existed, that one asserts the proof is refused.

    /// A minimal statement that passes [`SoundInferenceStatement::shape_ok`], so
    /// the query-floor test can move ONE field and know the verdict is about that
    /// field.
    fn minimal_shape_ok_statement() -> SoundInferenceStatement {
        SoundInferenceStatement {
            pcs_queries: MIN_PCS_QUERIES,
            // ROUND 11: the rope shape must EQUAL the model shape and
            // `n_dim_vars` must be even and nonzero, so the minimal statement
            // states both. It used to leave `n_dim_vars = 0` (the `Dims` default)
            // and a rope of (0, 0) against `n_s_vars = 1` — incoherent, and the
            // shape that crashed `verify_sound_inference`.
            dims: Dims { n_s_vars: 1, n_dim_vars: 2, n_q_heads: 1, n_kv_heads: 1, ..Default::default() },
            rope: RopeStatement { n_seq_vars: 1, n_dim_vars: 2, ..Default::default() },
            // `n_vocab_vars` defaults to 0, so the ONLY legal prompt over this
            // shape is two zeros — and a response token can only be 0. That is exactly
            // what makes this a boundary fixture for the token screen.
            token_ids: Some(vec![0, 0]),
            // The whole 2-long sequence is prompt, so `R = 1` at position 1 and
            // the only legal response token is 0. The boundary fixture for the
            // response screen as well as for the prompt one.
            prompt_len: 2,
            response: vec![0],
            layers: vec![LayerStatement {
                roots: LayerRoots {
                    wq: vec![[0u8; 32]],
                    wo: vec![[0u8; 32]],
                    wk: vec![[0u8; 32]],
                    wv: vec![[0u8; 32]],
                    ..Default::default()
                },
                declared: DeclaredFracs { num: vec![0], ..Default::default() },
                leaves: LeafFracs {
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

    /// **THE CLAUSE.** `T = 1` used to pass every structural screen an auditor
    /// had — about `2^-1` soundness from a well-formed proof file. The floor is
    /// one-directional on purpose: everything below [`MIN_PCS_QUERIES`] is
    /// refused, everything at or above it is accepted, because a larger `T` is
    /// only more evidence.
    #[test]
    fn shape_ok_refuses_a_soundness_parameter_below_the_protocol_floor() {
        let mut s = minimal_shape_ok_statement();
        assert!(s.shape_ok(), "the fixture must pass before the field is moved");

        // The historical hole, exactly: not zero (that one WAS refused, deep
        // inside `LigeroPcs::verify_*`), but one.
        // 40 is in this list deliberately: it is what the protocol shipped
        // until 2026-08-31, and it must now be REFUSED — 17 bits, not 40.
        for t in [0usize, 1, 2, 8, 20, 40, 100, MIN_PCS_QUERIES - 1] {
            s.pcs_queries = t;
            assert!(
                !s.shape_ok(),
                "pcs_queries = {t} is below the {MIN_PCS_QUERIES}-query floor and must be \
                 refused STRUCTURALLY, before any arithmetic"
            );
        }

        // …and the permitted direction stays permitted. A prover that spends more
        // columns than the protocol asks for is doing strictly more work and
        // giving the verifier strictly more evidence; refusing it would buy
        // nothing and cost a future revision a wire break.
        for t in [MIN_PCS_QUERIES, MIN_PCS_QUERIES + 1, 512, 1024] {
            s.pcs_queries = t;
            assert!(s.shape_ok(), "pcs_queries = {t} is at or above the floor and must pass");
        }
    }

    /// **The floor is 342, and 342 is not a taste.** It is the smallest `T` at
    /// which an opening padded for `K = 6` reaches `2^-100` at the narrowest live
    /// width. Asserting the derivation and not just the literal is the point: if
    /// someone lowers this back toward 260 or 241, the arithmetic here says what
    /// it costs.
    ///
    /// Priced at the binding shape only: `n_vars = 17`, which
    /// `zkml_reduction::hash_pcs::lc_split` splits at `lc = 13` once the pad has
    /// to fit, so `m_cols = 8192`, `n_enc = 16384`, `pad = 6*T`. The shape is
    /// hard-coded rather than derived because this crate is the VERIFIER BOUNDARY
    /// and links no prover symbols; the all-widths sweep lives next to `lc_split`
    /// itself, in `zkml_reduction::hash_pcs::tests`.
    #[test]
    fn the_query_floor_is_the_conjecture_free_hundred_bit_point() {
        assert_eq!(MIN_PCS_QUERIES, 342);
        const K: u32 = 6;

        // Term (A), unique-decoding radius, as a function of the RATE — which is
        // what the hiding pad moves. `pad = 0` recovers the plain 0.75 per query.
        let bits = |t: u32, pad: u32, m_cols: f64| {
            let n_enc = 2.0 * m_cols;
            let rho = (m_cols + pad as f64) / n_enc;
            t as f64 * (2.0 / (1.0 + rho)).log2()
        };
        // `m_cols` is not a constant across this comparison, and that IS the
        // derivation: `lc_split` reserves room for `K*T`, so `T = 341` needs
        // `m_cols >= 4092` and takes `lc = 12`, while `T = 342` needs `>= 4104`
        // and is pushed to `lc = 13`. The extra query buys a doubling of the
        // codeword and with it the rate — which is also why `K = 6` is CHEAPER
        // than `K = 5` (`hash_pcs::K_MAX_OPENINGS`).
        assert!(
            bits(MIN_PCS_QUERIES as u32, K * MIN_PCS_QUERIES as u32, 8192.0) >= 100.0,
            "T = {MIN_PCS_QUERIES} buys {:.2} conjecture-free bits with a K = {K} pad, \
             under the 100 claimed",
            bits(MIN_PCS_QUERIES as u32, K * MIN_PCS_QUERIES as u32, 8192.0)
        );
        assert!(
            bits(341, K * 341, 4096.0) < 100.0,
            "T = 341 already reaches 100 padded bits ({:.2}) at the split it would take — \
             the floor is higher than it needs to be",
            bits(341, K * 341, 4096.0)
        );

        // THE TWO NUMBERS THIS REPLACED, on the record. 241 was the unpadded
        // hundred-bit point; 260 is what a `K = 1` pad would have needed, and
        // `K = 1` is false of this tree (see `hash_pcs::K_MAX_OPENINGS`).
        assert!(
            (bits(241, 0, 4096.0) - 100.02).abs() < 0.05,
            "an UNPADDED opening at T = 241 carries {:.2} bits — that is why 241 was the \
             floor before the pad existed",
            bits(241, 0, 4096.0)
        );
        assert!(
            (bits(260, 260, 4096.0) - 100.06).abs() < 0.05,
            "a K = 1 padded opening at T = 260 carries {:.2} bits, not 100.06",
            bits(260, 260, 4096.0)
        );
        assert!(
            bits(260, K * 260, 4096.0) < 100.0,
            "T = 260 survives a K = {K} pad, so the bump to 342 would be cargo cult"
        );

        // And the number all of them replaced: 40 queries is ~17 bits.
        assert!(
            (bits(40, 0, 4096.0) - 16.6).abs() < 0.1,
            "the T = 40 the protocol shipped buys {:.1} bits, not 40",
            bits(40, 0, 4096.0)
        );
    }

    /// **THE SCREEN MUST NOT CRASH ON THE INPUT IT EXISTS TO SCREEN.**
    ///
    /// `shape_ok` computes `1usize << dims.n_s_vars`. Before [`MAX_LOG2_DIM`] this
    /// PANICKED for `n_s_vars >= 64` in any debug build — measured, verbatim:
    /// `attempt to shift left with overflow` — and silently masked in release, so
    /// `64` became `s = 1` and the arity guard checked the wrong arity.
    ///
    /// This test is the one that must run in BOTH profiles: in release the panic
    /// is invisible, so a release-only suite would have called this green.
    #[test]
    fn shape_ok_is_total_on_hostile_dimensions_and_never_shifts_out_of_range() {
        for v in [25usize, 31, 32, 63, 64, 65, 127, 128, usize::MAX] {
            for probe in 0..5 {
                let mut s = minimal_shape_ok_statement();
                match probe {
                    0 => s.dims.n_s_vars = v,
                    1 => s.dims.n_model_vars = v,
                    2 => s.dims.n_ff_vars = v,
                    3 => s.dims.n_vocab_vars = v,
                    _ => s.dims.n_dim_vars = v,
                }
                // The property is TOTALITY first — no panic, no shift overflow —
                // and refusal second.
                assert!(
                    !s.shape_ok(),
                    "dims probe {probe} = {v} is above the {MAX_LOG2_DIM} ceiling and must be \
                     refused, not evaluated"
                );
            }
        }
    }

    /// **THE 128 GiB FILE.** `rope.n_seq_vars` and `rope.n_dim_vars` are turned
    /// into `2^(n_seq_vars + n_dim_vars)`-element cos/sin tables by
    /// `verifier_boundary::verify_sound_inference`, BEFORE the reduction and
    /// before anything can refuse them.
    ///
    /// MEASURED against the real `zkml_verify_file` binary on an honest 83 501-byte
    /// file with this one integer changed:
    ///   `n_seq_vars = 26` -> 3.14 GiB RSS (stopped by a cgroup cap)
    ///   `n_seq_vars = 32` -> `memory allocation of 137438953472 bytes failed`
    /// The `wire::Reader` OOM guard cannot catch this: the size is DERIVED from a
    /// small integer, not read from a length prefix.
    #[test]
    fn shape_ok_refuses_a_rope_statement_that_would_allocate_the_auditor_out_of_memory() {
        // The per-field ceilings alone do NOT bound the table: two legal-looking
        // halves multiply. The sum clause is the one that bites here.
        // ROUND 11 moved this from `shape_ok` to `dims_within_ceiling`, which is
        // the function that actually owns the allocation guard. Since round 11
        // `shape_ok` also demands `rope == dims`, so it would refuse every arm
        // below on the EQUALITY and this test would stop exercising the SUM —
        // passing for the wrong reason, which is the failure mode the sibling
        // census exists to catch.
        for (seq, dim) in [(32usize, 2usize), (2, 32), (26, 2), (13, 13), (12, 13)] {
            let mut s = minimal_shape_ok_statement();
            s.rope.n_seq_vars = seq;
            s.rope.n_dim_vars = dim;
            assert!(
                !s.dims_within_ceiling(),
                "rope ({seq}, {dim}) implies 2^{} table elements and must be refused",
                seq + dim
            );
        }
        // The real model's shape stays legal: Llama-3.2-1B is 11 + 6.
        let mut s = minimal_shape_ok_statement();
        s.rope.n_seq_vars = 11;
        s.rope.n_dim_vars = 6;
        s.dims.n_s_vars = 11;
        s.dims.n_dim_vars = 6;
        assert!(s.dims_within_ceiling(), "the real 1B RoPE shape (11 + 6) must remain acceptable");
        // …and the derived causal mask at that sequence length fits too: the
        // round-11 clause caps `2 * n_s_vars` at MAX_LOG2_DIM, and 22 <= 24.
        assert!(2 * s.dims.n_s_vars <= MAX_LOG2_DIM, "the real 1B sequence must clear the mask ceiling");
    }

    /// **THE EOS SET IS A SET** — canonical, or malformed.
    ///
    /// `eos_ids` was the one vector in this statement with no arity pin and no
    /// order (`docs/findings/redteam-eos-hcap-2026-09-23.md` A6/A11): every
    /// entry was bounded, the LENGTH was not, and `[3,1]`, `[1,3]` and `[1,1,3]`
    /// were three spellings of one rule that `ModelExpectation`'s `!=` reads as
    /// three different auditor parameters. Strictly increasing is both pins at
    /// once. The fixture fills its window, so the stop rule is satisfied for
    /// every arm below and the verdict is about the SET and nothing else.
    #[test]
    fn shape_ok_requires_a_canonical_eos_set() {
        let mut base = minimal_shape_ok_statement();
        // The minimal fixture's vocabulary is 2^0 = 1, which cannot hold two
        // distinct ids. 2^2 = 4 can, and every other field stays legal (the
        // prompt and the response are zeros).
        base.dims.n_vocab_vars = 2;
        assert!(base.shape_ok(), "control: the fixture passes before `eos_ids` is moved");
        for set in [vec![], vec![1u32], vec![1u32, 3], vec![0u32, 1, 2, 3]] {
            let mut s = base.clone();
            s.eos_ids = set.clone();
            assert!(s.shape_ok(), "{set:?} is canonical and must be ACCEPTED");
        }
        for set in [
            // DECREASING — the spelling `scripts/chat_prove.sh` hands over
            // (`128009,128001`), which both producers now sort before the
            // statement is built.
            vec![3u32, 1],
            vec![1u32, 1],
            vec![2u32, 0, 2],
        ] {
            let mut s = base.clone();
            s.eos_ids = set.clone();
            assert!(!s.shape_ok(), "{set:?} is not canonical and must be REFUSED");
        }
        // The explicit `len <= 2^n_vocab_vars` clause is SUBSUMED by strict
        // monotonicity plus the per-entry bound — no strictly increasing vector
        // of ids below `vocab` can be longer than `vocab`. It is kept as the
        // arity pin A6 asked for, so that it still stands if either sibling
        // clause is ever weakened; nothing here can exercise it alone.
        assert!(base.eos_ids.len() <= 1usize << base.dims.n_vocab_vars);
    }

    /// The ceiling must clear the largest instance this repo actually proves, or
    /// it is a liveness bug rather than a liveness fix. Llama-3.2-1B's vocab is
    /// 128 256 = 2^17.
    #[test]
    fn the_dimension_ceiling_clears_the_real_model_with_headroom() {
        assert_eq!(MAX_LOG2_DIM, 24);
        for real in [17usize /* vocab */, 13 /* d_ff */, 11 /* d_model */, 6 /* d_head */] {
            assert!(real < MAX_LOG2_DIM, "the ceiling must clear the real model's {real}");
        }
    }

    /// **THE BOUNDARY ITSELF — every `>` in the ceiling, at exactly the ceiling.**
    ///
    /// FOUND BY MUTATION: before this test, turning any of the eight comparisons
    /// in [`SoundInferenceStatement::dims_within_ceiling`] from `>` into `>=`
    /// SURVIVED the whole suite. Nothing exercised `== MAX_LOG2_DIM`, so
    /// off-by-one in the *refusing* direction — a liveness bug that would reject
    /// a legal statement — was invisible.
    ///
    /// It runs against the predicate rather than `shape_ok` on purpose. The
    /// reason USED to be a `final_rf` of 2^24 elements: `shape_ok`'s next line
    /// pinned the row scale's arity to `1 << n_s_vars`, so accepting the ceiling
    /// cost a 134 MB fixture. §2.7 moved that vector to the proof and the clause
    /// with it, but the choice stands on its own — the predicate is where the
    /// eight comparisons LIVE, and testing them through a caller is testing the
    /// caller.
    #[test]
    fn the_ceiling_accepts_exactly_the_ceiling_and_refuses_one_past_it() {
        type Set = fn(&mut SoundInferenceStatement, usize);
        let fields: [(&str, Set); 7] = [
            ("dims.n_s_vars", |s, v| s.dims.n_s_vars = v),
            ("dims.n_model_vars", |s, v| s.dims.n_model_vars = v),
            ("dims.n_ff_vars", |s, v| s.dims.n_ff_vars = v),
            ("dims.n_dim_vars", |s, v| s.dims.n_dim_vars = v),
            ("dims.n_vocab_vars", |s, v| s.dims.n_vocab_vars = v),
            ("rope.n_seq_vars", |s, v| s.rope.n_seq_vars = v),
            ("rope.n_dim_vars", |s, v| s.rope.n_dim_vars = v),
        ];
        for (name, set) in fields {
            let mut at = minimal_shape_ok_statement();
            // The rope fields share the SUM clause, so zero the sibling first or
            // the sum, not the per-field ceiling, would be what refuses.
            at.rope = RopeStatement::default();
            set(&mut at, MAX_LOG2_DIM);
            assert!(
                at.dims_within_ceiling(),
                "{name} == MAX_LOG2_DIM is legal and must be ACCEPTED — a `>=` here \
                 rejects a statement the protocol allows"
            );

            let mut past = at.clone();
            set(&mut past, MAX_LOG2_DIM + 1);
            assert!(!past.dims_within_ceiling(), "{name} == MAX_LOG2_DIM + 1 must be refused");
        }

        // The SUM clause, at its own boundary — the one the per-field ceilings
        // cannot see, because two legal halves multiply into an illegal table.
        let mut s = minimal_shape_ok_statement();
        s.rope.n_seq_vars = 12;
        s.rope.n_dim_vars = MAX_LOG2_DIM - 12;
        assert!(s.dims_within_ceiling(), "a sum of exactly MAX_LOG2_DIM must be accepted");
        s.rope.n_dim_vars += 1;
        assert!(!s.dims_within_ceiling(), "a sum of MAX_LOG2_DIM + 1 must be refused");
    }

    /// **THE OVERFLOW GUARD.** `a > MAX || b > MAX || a + b > MAX` reads as though
    /// its first two disjuncts are dead, since `a + b >= a`. They are not: they
    /// are what stops `a + b` from ever being evaluated on values that wrap, which
    /// is a PANIC in a debug build.
    ///
    /// Deleting either one turns a hostile statement back into a crash, so the
    /// property is asserted rather than left to the comment.
    #[test]
    fn the_rope_ceiling_never_lets_the_sum_overflow() {
        for (seq, dim) in [
            (usize::MAX, 1usize),
            (1, usize::MAX),
            (usize::MAX, usize::MAX),
            (usize::MAX - 1, 2),
        ] {
            let mut s = minimal_shape_ok_statement();
            s.rope.n_seq_vars = seq;
            s.rope.n_dim_vars = dim;
            // Totality first: reaching this line at all is the assertion.
            assert!(!s.dims_within_ceiling(), "({seq}, {dim}) must be refused, not summed");
            assert!(!s.shape_ok(), "({seq}, {dim}) must be refused by the screen too");
        }
    }

    /// **BOTH nonlinearity discriminants must be ACCEPTED.**
    ///
    /// FOUND BY MUTATION: `l.silu_format == SILU_FORMAT_BF16 -> !=` survived,
    /// because every fixture in the suite used FP8 and the first disjunct
    /// short-circuited. A bf16 run would then have been refused structurally —
    /// and `ZKML_SILU_BF16` is a supported configuration.
    #[test]
    fn shape_ok_accepts_either_public_nonlinearity() {
        for format in [SILU_FORMAT_FP8, SILU_FORMAT_BF16] {
            let mut s = minimal_shape_ok_statement();
            s.layers[0].silu_format = format;
            assert!(s.shape_ok(), "silu_format {format} names a real public table and must pass");
        }
        let mut unknown = minimal_shape_ok_statement();
        unknown.layers[0].silu_format = 2;
        assert!(!unknown.shape_ok(), "an unknown discriminant must be refused, never defaulted");
    }

    /// **EACH ARITY CLAUSE, ON ITS OWN.**
    ///
    /// FOUND BY MUTATION: `final_rf.len() != s || layers.is_empty() -> &&`
    /// survived, and so did `denom.len() == s && denom_field.len() == s -> ||`.
    /// Both survive whenever no fixture violates exactly ONE side, which is the
    /// generic weakness of a compound condition.
    ///
    /// **BOTH ORIGINAL COMPOUNDS ARE NOW GONE WITH THEIR FIELDS** — the `denom`
    /// pair to rider 2, the `final_rf` disjunct to §2.7's relocation, which left
    /// `layers.is_empty()` standing alone. The `mlp_table_*` pair is the surviving
    /// clause of the same shape and is what this test now isolates; the
    /// `layers.is_empty()` arm stays because its mutant (falling through to a
    /// vacuously-true `all()` over an empty list) is still live.
    #[test]
    fn each_half_of_every_compound_arity_clause_refuses_alone() {
        // The empty-layer list. Under the `&&` mutant this fell through to
        // `layers.iter().all(..)`, which is vacuously TRUE on an empty list —
        // i.e. a statement about no layers at all would verify.
        let mut no_layers = minimal_shape_ok_statement();
        no_layers.layers.clear();
        assert!(!no_layers.shape_ok(), "a statement with no layers must be refused");

        // The head softmax arities are GONE with the fields (`BREAK3_RIDERS.md`
        // rider 2), and so is the `final_rf` arity (§2.7). The `mlp_table_*` pair
        // is the surviving compound clause of the same shape.
        let mut bad_tbl = minimal_shape_ok_statement();
        bad_tbl.layers[0].mlp_table_inputs.push(1);
        assert!(!bad_tbl.shape_ok(), "a table with more inputs than outputs must be refused");
        let mut bad_tbl2 = minimal_shape_ok_statement();
        bad_tbl2.layers[0].mlp_table_outputs.push(1);
        assert!(!bad_tbl2.shape_ok(), "a table with more outputs than inputs must be refused");
    }

    /// [`minimal_shape_ok_statement`] with GQA WIDENED and a SECOND layer, so the
    /// per-layer arity arms below can name nine different clauses.
    ///
    /// Two properties the minimal fixture does not have, and both are the
    /// difference between an arm that pins a clause and an arm that passes
    /// vacuously:
    ///
    /// * **`n_q_heads = 2`, `n_kv_heads = 1`.** At the minimal fixture's
    ///   `1 == 1`, `leaves.wq.len() == d.n_q_heads` and
    ///   `leaves.wq.len() == d.n_kv_heads` are the SAME predicate — a clause that
    ///   reads the WRONG head count is invisible. Distinct counts make the
    ///   q-count/kv-count swap a killable mutant, which is why each list is moved
    ///   by ONE element (`push`/`pop`) rather than cleared: `leaves.wq` at length
    ///   1 is exactly `n_kv_heads`, so the short arm is the swap detector.
    /// * **TWO layers.** The nine clauses live inside `layers.iter().all(..)`.
    ///   With one layer `all` and `any` agree, so `all -> any` survives every
    ///   single-layer arm. The arms below mutate the LAST layer and leave the
    ///   first honest, which is the shape on which the two disagree.
    fn gqa_shape_ok_statement() -> SoundInferenceStatement {
        let mut s = minimal_shape_ok_statement();
        s.dims.n_q_heads = 2;
        s.dims.n_kv_heads = 1;
        for l in &mut s.layers {
            l.leaves.wq = vec![0, 0];
            l.leaves.wo = vec![0, 0];
            l.declared.num = vec![0, 0];
        }
        let l0 = s.layers[0].clone();
        s.layers.push(l0);
        s
    }

    /// **EVERY PER-LAYER ARITY CLAUSE, REFUSING ON ITS OWN.**
    ///
    /// The nine clauses inside `shape_ok`'s `all()` closure —
    /// `roots.{wq,wo,wk,wv}.len() == 1`, `leaves.{wq,wo,wk,wv}.len() ==` the
    /// matching head count, and `declared.num.len() == n_q_heads` — had NO
    /// negative test anywhere in the tree (census 2026-08-23, re-run 2026-08-25).
    /// A `&&` -> `||` on any of them was mutation-free, and `||` makes the whole
    /// closure return `true` the moment the first disjunct (`silu_format`) holds
    /// — i.e. a statement whose per-layer lists are ANY shape at all.
    ///
    /// What the arity is FOR: every one of these lists is `zip`ped against a
    /// per-head or per-projection list on the proof side, and `zip` TRUNCATES.
    /// A short list is not a length error downstream, it is heads that were
    /// never checked.
    ///
    /// Both directions on every clause, because an `==` weakened to `>=` or
    /// `<=` is exactly the mutant a single-direction arm leaves alive.
    ///
    /// NOT SUBSUMED, unlike the rope block: each of the nine measures an
    /// INDEPENDENT list, so every arm below violates exactly one clause and the
    /// verdict can only be about that clause.
    #[test]
    fn every_per_layer_arity_clause_refuses_on_its_own() {
        let base = gqa_shape_ok_statement();
        assert!(base.shape_ok(), "the GQA fixture must pass before any list is moved");
        assert_eq!(
            (base.dims.n_q_heads, base.dims.n_kv_heads, base.layers.len()),
            (2, 1, 2),
            "the fixture's distinguishing shape: unequal head counts and more than one layer"
        );

        type Mut = fn(&mut LayerStatement);
        let cases: [(&str, Mut); 18] = [
            ("roots.wq at 0 (a fused projection with no commitment)", |l| { l.roots.wq.pop(); }),
            ("roots.wq at 2 (one root per head, the unfused shape)", |l| l.roots.wq.push([1u8; 32])),
            ("roots.wo at 0", |l| { l.roots.wo.pop(); }),
            ("roots.wo at 2", |l| l.roots.wo.push([1u8; 32])),
            ("roots.wk at 0", |l| { l.roots.wk.pop(); }),
            ("roots.wk at 2", |l| l.roots.wk.push([1u8; 32])),
            ("roots.wv at 0", |l| { l.roots.wv.pop(); }),
            ("roots.wv at 2", |l| l.roots.wv.push([1u8; 32])),
            // At length 1 this is `n_kv_heads`, not `n_q_heads`: the arm that
            // dies if the clause reads the wrong head count.
            ("leaves.wq at 1 = n_kv_heads, not n_q_heads", |l| { l.leaves.wq.pop(); }),
            ("leaves.wq at 3", |l| l.leaves.wq.push(0)),
            ("leaves.wo at 1 = n_kv_heads, not n_q_heads", |l| { l.leaves.wo.pop(); }),
            ("leaves.wo at 3", |l| l.leaves.wo.push(0)),
            ("leaves.wk at 0", |l| { l.leaves.wk.pop(); }),
            // At length 2 this is `n_q_heads`: the mirror-image swap detector.
            ("leaves.wk at 2 = n_q_heads, not n_kv_heads", |l| l.leaves.wk.push(0)),
            ("leaves.wv at 0", |l| { l.leaves.wv.pop(); }),
            ("leaves.wv at 2 = n_q_heads, not n_kv_heads", |l| l.leaves.wv.push(0)),
            ("declared.num at 1 = n_kv_heads, not n_q_heads", |l| { l.declared.num.pop(); }),
            ("declared.num at 3", |l| l.declared.num.push(0)),
        ];
        for (what, mutate) in cases {
            // The LAST layer, so `all -> any` dies here too: layer 0 stays honest.
            let mut s = gqa_shape_ok_statement();
            let last = s.layers.len() - 1;
            mutate(&mut s.layers[last]);
            assert!(
                !s.shape_ok(),
                "{what}: the structural screen accepted a layer whose lists the dims do not \
                 describe. Downstream every one of these is `zip`ped against a per-head list, \
                 and `zip` TRUNCATES — a short list is heads that are never checked, not an error."
            );
            // …and the same violation in the FIRST layer, so a closure that only
            // ever looks at the last element is caught as well.
            let mut first = gqa_shape_ok_statement();
            mutate(&mut first.layers[0]);
            assert!(!first.shape_ok(), "{what} (in layer 0) must be refused too");
        }

        // LIVENESS: the honest shape at a REAL GQA ratio is accepted, so the
        // eighteen arms above are not passing because the fixture is degenerate.
        // Llama-3.2-1B is 32 q-heads over 8 kv-heads.
        let mut real = minimal_shape_ok_statement();
        real.dims.n_q_heads = 32;
        real.dims.n_kv_heads = 8;
        for l in &mut real.layers {
            l.leaves.wq = vec![0; 32];
            l.leaves.wo = vec![0; 32];
            l.leaves.wk = vec![0; 8];
            l.leaves.wv = vec![0; 8];
            l.declared.num = vec![0; 32];
        }
        assert!(real.shape_ok(), "the real model's 32-over-8 GQA shape must be ACCEPTED");
    }

    /// **EACH HALF OF THE ROPE-EQUALS-DIMS CLAUSE, ON ITS OWN.**
    ///
    /// The only arm in the tree that moved the rope shape was
    /// `verifier_boundary`'s "rope shape re-split", which does
    /// `n_seq_vars += 1; n_dim_vars -= 1` — it violates BOTH equalities at once,
    /// so either one alone could be deleted and that arm stays red for the wrong
    /// reason. This is the subsumption shape the training twin's census named,
    /// and the fix is a fixture that violates exactly one.
    ///
    /// Both arms stay inside `MAX_LOG2_DIM` and keep their sum inside it, so
    /// `dims_within_ceiling` cannot be what refuses.
    #[test]
    fn each_half_of_the_rope_equals_dims_clause_refuses_alone() {
        let base = minimal_shape_ok_statement();
        assert!(base.shape_ok(), "the fixture must pass before either half is moved");

        let mut seq = minimal_shape_ok_statement();
        seq.rope.n_seq_vars = 2;
        assert!(seq.dims_within_ceiling(), "the sequence arm must be refused by the EQUALITY");
        assert!(
            !seq.shape_ok(),
            "a RoPE sequence width that disagrees with `dims.n_s_vars` must be refused: the only \
             downstream pin is a table LENGTH at `n_s_vars + n_dim_vars`, which a re-split \
             satisfies with a DIFFERENT rotation, and it lands after the transcript is walked"
        );

        let mut dim = minimal_shape_ok_statement();
        dim.rope.n_dim_vars = 4;
        assert!(dim.dims_within_ceiling(), "the head arm must be refused by the EQUALITY");
        assert!(!dim.shape_ok(), "a RoPE head width that disagrees with `dims.n_dim_vars` must be refused");
    }

    /// **THE ROPE FORMAT DISCRIMINANT — the `silu_format` screen's twin, and it
    /// was MISSING until 2026-08-25.**
    ///
    /// `un_rope` is TOTAL on this byte (`1 => Bf16, _ => Fp8`), so before the
    /// clause 255 of its 256 values were a second spelling of Fp8: a VERIFIED
    /// statement, and therefore the digest of any artefact carrying it, was
    /// re-spellable 254 ways. `statement_round_trips_bit_exactly` does not see
    /// it — that gate proves the DECODER is injective, which it is; the
    /// malleability is in the map from the decoded value to the behaviour.
    ///
    /// Found on the training side (`TrainStepStatement::shape_ok`), whose
    /// comment named this twin as unfixed. It is the same clause and the same
    /// arm.
    #[test]
    fn shape_ok_refuses_an_unknown_rope_table_format() {
        // LIVENESS FIRST: both discriminants `verifier_boundary::rope_statement`
        // can emit are ACCEPTED. `0` is Fp8 and `1` is Bf16, and both are wire
        // contract, so a `> 0` here would be a liveness bug that refuses every
        // bf16 RoPE run.
        for tf in [0u8, 1, 2, 3] {
            let mut s = minimal_shape_ok_statement();
            s.rope.table_format = tf;
            assert!(s.shape_ok(), "rope table_format {tf} names a real RopeTableFormat");
        }
        for tf in [4u8, 5, 127, 128, 255] {
            let mut s = minimal_shape_ok_statement();
            s.rope.table_format = tf;
            assert!(
                !s.shape_ok(),
                "rope table_format {tf} is not a RopeTableFormat and must be REFUSED, not \
                 silently decoded as Fp8 — that is 254 spellings of one verified statement"
            );
        }
    }

    /// **THE TOKEN SCREEN IS A TOTALITY GUARD.**
    ///
    /// `embed_scatter::public_onehot_eval` ASSERTS on a wrong-length prompt and
    /// on an out-of-vocabulary id — it was written for the training path, where
    /// the ids come from a caller. Out of process they come from a hostile file,
    /// and `zkml_verify_file` promises "a malformed file is a REFUSAL, not a
    /// crash". Same for `prompt_len`, which is SHIFTED into every claimed
    /// position, and `response`, whose entries INDEX a revealed logits row.
    #[test]
    fn shape_ok_refuses_a_prompt_or_a_completion_the_dimensions_cannot_hold() {
        let base = minimal_shape_ok_statement();
        assert!(base.shape_ok(), "the fixture must pass before each field is moved");
        let (s, vocab) =
            (1usize << base.dims.n_s_vars, 1usize << base.dims.n_vocab_vars);
        assert_eq!((s, vocab), (2, 1), "the fixture's boundary shape");

        type Mut = fn(&mut SoundInferenceStatement);
        let cases: [(&str, Mut); 8] = [
            ("a short prompt", |s| { s.token_ids.as_mut().expect("public arm").pop(); }),
            ("a long prompt", |s| s.token_ids.as_mut().expect("public arm").push(0)),
            ("an id past the vocabulary", |s| s.token_ids.as_mut().expect("public arm")[1] = 1),
            ("prompt_len past the sequence", |s| s.prompt_len = 3),
            ("prompt_len zero", |s| s.prompt_len = 0),
            ("an empty response", |s| s.response.clear()),
            ("a response past the end of the sequence", |s| s.response = vec![0, 0, 0]),
            ("a response token past the vocabulary", |s| s.response = vec![1]),
        ];
        for (what, mutate) in cases {
            let mut bad = minimal_shape_ok_statement();
            mutate(&mut bad);
            assert!(!bad.shape_ok(), "{what} must be refused by the structural screen");
        }

        // POSITIVE CONTROL: the largest legal values are ACCEPTED, so the clauses
        // above are `>=` on the right side of the boundary and not one short.
        let mut ok = minimal_shape_ok_statement();
        ok.prompt_len = s as u32;
        ok.response = vec![(vocab - 1) as u32];
        ok.token_ids = Some(vec![(vocab - 1) as u32; s]);
        assert!(ok.shape_ok(), "the largest in-range prompt and completion must be ACCEPTED");
    }

    #[test]
    fn shape_ok_for_design_training_admits_empty_response_while_inference_refuses() {
        use crate::statement_v13::{LayerDesign, LD_BWD, LD_C2P, LD_CHAIN, LD_FULL, LD_OPT};

        let mut st = minimal_shape_ok_statement();
        let s_len = 1u32 << st.dims.n_s_vars;
        st.prompt_len = s_len;
        st.response.clear();
        st.eos_ids.clear();

        // Inference designs MUST remain fail-closed on empty response.
        assert!(!st.shape_ok(), "inference shape_ok must refuse empty response");
        assert!(!st.shape_ok_for_design(None), "None design must refuse empty response");
        assert!(
            !st.shape_ok_for_design(Some(LayerDesign::PORT)),
            "PORT inference design must refuse empty response"
        );
        assert!(
            !st.shape_ok_for_design(Some(LayerDesign(LD_FULL | LD_C2P))),
            "0x18 inference design must refuse empty response"
        );

        // Training designs (0x38, 0xB8, 0xF8) accept empty response at full prompt_len.
        let d_bwd = LayerDesign(LD_FULL | LD_C2P | LD_BWD);
        let d_b2 = LayerDesign(LD_FULL | LD_C2P | LD_BWD | LD_CHAIN);
        let d_f8 = LayerDesign(LD_FULL | LD_C2P | LD_BWD | LD_OPT | LD_CHAIN);
        for d in [d_bwd, d_b2, d_f8] {
            assert!(design_has_bwd(Some(d)), "design {:#x} carries LD_BWD", d.0);
            assert!(st.shape_ok_for_design(Some(d)), "design {:#x} accepts empty response", d.0);
        }

        // Negative controls on training empty response: short prompt_len or non-empty eos_ids.
        let mut bad_len = st.clone();
        bad_len.prompt_len = s_len - 1;
        assert!(
            !bad_len.shape_ok_for_design(Some(d_b2)),
            "short prompt_len with empty response must refuse"
        );

        let mut bad_eos = st.clone();
        bad_eos.eos_ids = vec![0];
        assert!(
            !bad_eos.shape_ok_for_design(Some(d_b2)),
            "non-empty eos_ids with empty response must refuse"
        );

        // Legacy R=1 statements still pass shape_ok_for_design on training designs.
        let legacy = minimal_shape_ok_statement();
        assert!(legacy.shape_ok_for_design(Some(d_b2)));
    }

    #[test]
    fn roots_order_is_x0_then_embedding_then_unembedding_then_layers() {
        let s = SoundInferenceStatement {
            x0_root: [1u8; 32],
            w_embed_root: [6u8; 32],
            w_unemb_root: [2u8; 32],
            layers: vec![LayerStatement {
                roots: LayerRoots {
                    gate: [3u8; 32],
                    up: [4u8; 32],
                    down: [5u8; 32],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(
            s.roots(),
            vec![[1u8; 32], [6u8; 32], [2u8; 32], [3u8; 32], [4u8; 32], [5u8; 32]]
        );
    }
}

// ---------------------------------------------------------------------------
// THE CODEC'S OWN TRIPWIRE, AND THE DECODER'S TOTALITY — inside the crate they
// are about
// ---------------------------------------------------------------------------

/// These were `zkml-proto/tests/redteam_auditor_gates.rs`. They MOVED rather
/// than being duplicated: both are statements about THIS crate and neither needs
/// anything this crate does not have (which is nothing — the `[dependencies]`
/// table is empty and must stay empty). A gate that certifies the boundary has to
/// be runnable by whoever is trusting the boundary, and that is
/// `cargo test -p zkml-verifier`.
#[cfg(test)]
mod codec_census {
    use super::*;

    /// Statement structs, and the labels used by
    /// [`tests::statement_wire_covers_every_field`], extracted from this file's
    /// own source. `include_str!` of the file it is in: the two can never point
    /// at different copies, which is the failure that ate an operand-edge gate
    /// when a module came to exist in two crates at once.
    fn statement_fields_and_mutant_labels() -> (Vec<String>, Vec<String>) {
        let src = include_str!("sound_inference.rs");
        let i = src.find("#[cfg(test)]").expect("the test module must exist");
        let (prod, tst) = (&src[..i], &src[i..]);

        let mut fields = Vec::new();
        let mut cur: Option<String> = None;
        let mut depth = 0i32;
        for l in prod.lines() {
            let t = l.trim();
            if cur.is_none() {
                if let Some(rest) = t.strip_prefix("pub struct ") {
                    if t.ends_with('{') {
                        cur = Some(rest.split_whitespace().next().unwrap_or("").to_string());
                        depth = 1;
                    }
                }
                continue;
            }
            depth += t.matches('{').count() as i32 - t.matches('}').count() as i32;
            if depth <= 0 {
                cur = None;
                continue;
            }
            if let Some(rest) = t.strip_prefix("pub ") {
                if let Some(c) = rest.find(':') {
                    let name = rest[..c].trim();
                    if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                        fields.push(format!("{}.{name}", cur.as_deref().unwrap_or("?")));
                    }
                }
            }
        }

        let mut labels = Vec::new();
        let mut rest = tst;
        while let Some(i) = rest.find("mutate(\"") {
            rest = &rest[i + 8..];
            let Some(j) = rest.find('"') else { break };
            labels.push(rest[..j].to_string());
            rest = &rest[j..];
        }
        (fields, labels)
    }

    fn label_covers(label: &str, field: &str) -> bool {
        label
            .split('.')
            .map(|c| c.split('[').next().unwrap_or(c))
            .any(|c| c == field)
    }

    /// **`statement_wire_covers_every_field` IS A HAND-MAINTAINED LIST AND
    /// NOTHING SAID SO.**
    ///
    /// Its own docstring names the rot it cannot see: *"a field is added to the
    /// struct, the `put`/`get` pair is not updated, and the round trip still
    /// passes because the field silently takes its `Default` on the way back."*
    /// It is 64 hand-written `mutate(...)` lines with no count, no completeness
    /// assertion and no cross-check against the struct definitions.
    ///
    /// Two compiler defences make this harder than it sounds and neither closes
    /// it: `populated()` and `LayerStatement::get` are both exhaustive struct
    /// literals, so adding a field forces you to touch them — but `get` accepts a
    /// literal and `populated()` accepts the default, and nothing checked either.
    ///
    /// **Executed on `23b153e`.** Add `pub rtaud_extra: u32` to `LayerStatement`;
    /// write `rtaud_extra: 0` in both literals (the path of least resistance);
    /// never touch `put`. Result: `cargo test -p zkml-verifier` — 24 passed, 0
    /// failed. A statement field the auditor's decoder pins to `0` no matter what
    /// the file says, with every gate green including the one whose sole purpose
    /// is this.
    ///
    /// This is the tripwire: every declared field of every statement struct must
    /// appear in some mutant label.
    #[test]
    fn every_statement_field_has_a_wire_coverage_mutant() {
        let (fields, labels) = statement_fields_and_mutant_labels();
        // ANTI-VACUITY FLOORS, not a spec: they exist so a scan that silently
        // matched nothing (a rename in the `pub struct` grammar, say) fails loudly
        // instead of reporting full coverage over an empty set. Lower them ONLY
        // together with a field deletion, and say which — 62 -> 59 is
        // `BREAK3_RIDERS.md` §2.7 relocating `SoundInferenceStatement::final_rf`,
        // `LayerStatement::attn_r` and `LayerStatement::mlp_rf` to
        // `ModelSoundProof`, with their three `mutate(...)` labels.
        assert!(fields.len() >= 59, "the field scan found only {} fields", fields.len());
        assert!(labels.len() >= 59, "the label scan found only {} mutants", labels.len());
        let missing: Vec<&String> = fields
            .iter()
            .filter(|f| {
                let short = f.split('.').next_back().unwrap();
                !labels.iter().any(|l| label_covers(l, short))
            })
            .collect();
        assert!(
            missing.is_empty(),
            "these statement fields have no mutant in `statement_wire_covers_every_field`, so \
             nothing checks that the wire codec carries them: {missing:#?}. A field the codec \
             drops decodes to its Default and the round-trip gate still passes."
        );
    }

    #[test]
    fn the_wire_coverage_scan_is_not_vacuous() {
        let (fields, labels) = statement_fields_and_mutant_labels();
        assert!(fields.iter().any(|f| f == "LayerStatement.silu_format"), "fields: {fields:?}");
        assert!(fields.iter().any(|f| f == "SoundInferenceStatement.pcs_queries"));
        assert!(labels.iter().any(|l| l == "silu_index.gate_shift"), "labels: {labels:?}");
        assert!(label_covers("silu_index.gate_frac", "gate_frac"));
        assert!(label_covers("dims.n_kv_heads", "n_kv_heads"));
        // The executed probe field must NOT read as covered by anything present.
        assert!(
            !labels.iter().any(|l| label_covers(l, "rtaud_extra")),
            "the executed probe field would be reported covered; the matcher is too loose"
        );
    }

    /// **THE DECODER IS TOTAL UNDER SINGLE-BIT CORRUPTION.**
    ///
    /// `sound_inference`'s own gates sweep two shapes: truncation at every byte,
    /// and `u64::MAX` slammed into every 8-byte window. Neither is a BIT flip,
    /// and the length prefixes are not the only field that can steer an
    /// allocation — `Option` tags and the `usize` counts inside `Dims` do too.
    ///
    /// `from_bytes` is documented TOTAL ("never panics and never allocates on an
    /// unvalidated length"); this is the strongest cheap check of that sentence.
    /// Either verdict is fine per flip — a flip in a payload byte legitimately
    /// decodes to a DIFFERENT statement, which `shape_ok` and the reduction are
    /// there to refuse — but the call must RETURN.
    #[test]
    fn every_single_bit_flip_of_a_statement_decodes_or_errors_without_panicking() {
        let mut s = SoundInferenceStatement {
            pcs_queries: MIN_PCS_QUERIES,
            x0_frac: 3,
            x0_root: [7u8; 32],
            w_unemb_root: [9u8; 32],
            logits_value: { let mut v = crate::Fe2::default(); v[0] = u64::MAX - 1; v[1] = 5; v },
            ..Default::default()
        };
        s.dims = Dims {
            n_s_vars: 2,
            n_model_vars: 3,
            n_ff_vars: 4,
            n_dim_vars: 1,
            n_q_heads: 2,
            n_kv_heads: 1,
            n_vocab_vars: 5,
        };
        s.rope.llama3_scaling = Some((8.0, 1.0, 4.0, 8192));
        s.rope.table_format = 1;
        s.layers = vec![LayerStatement { silu_format: SILU_FORMAT_BF16, ..Default::default() }];

        let base = s.to_bytes();
        assert!(base.len() > 128, "the fixture must encode to something worth flipping");
        assert_eq!(
            SoundInferenceStatement::from_bytes(&base).as_ref(),
            Ok(&s),
            "the fixture must round-trip before it is corrupted"
        );

        let (mut ok, mut err) = (0usize, 0usize);
        for byte in 0..base.len() {
            for bit in 0..8u32 {
                let mut m = base.clone();
                m[byte] ^= 1 << bit;
                match SoundInferenceStatement::from_bytes(&m) {
                    Ok(_) => ok += 1,
                    Err(_) => err += 1,
                }
            }
        }
        assert_eq!(ok + err, base.len() * 8);
        assert!(ok > 0 && err > 0, "bit-flip sweep produced only one verdict: ok={ok} err={err}");
    }
}

#[cfg(test)]
mod fsaudit_pcs_pin_tests {
    use super::*;

    #[test]
    fn version_4_pins_pcs_queries_and_each_flipped_header_byte_is_refused() {
        assert_eq!(pcs_queries_ok_at(4, MIN_PCS_QUERIES), Ok(()));
        // the 8 bytes of the header u64; flipping bit 0 of byte k (k = 0 is the low byte)
        for k in 0..8u32 {
            let flipped = MIN_PCS_QUERIES ^ (1usize << (8 * k));
            assert_eq!(pcs_queries_ok_at(4, flipped), Err(NAME_PCS_QUERIES_V4), "byte {k}: {flipped}");
        }
        // version 3 keeps the documented floor policy
        assert_eq!(pcs_queries_ok_at(3, MIN_PCS_QUERIES + 1), Ok(()));
        assert_eq!(pcs_queries_ok_at(3, MIN_PCS_QUERIES), Ok(()));
    }
}
