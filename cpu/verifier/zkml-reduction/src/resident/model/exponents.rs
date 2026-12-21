//! Shared exponent ledgers and validation for resident Transformer proofs.
//!
//! The verifier recomputes exponent declarations from public leaf metadata
//! and authenticated layer proof values. Training and inference supply their
//! own row scales and validation policy.

use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::resident::attn::sound::AttnHalfDims;
use crate::resident::layer_sound::LayerProof;
use crate::rope::RopeConfig;

/// The PUBLIC per-layer attention constants, with the capture taken apart.
///
/// Every entry is RECOMPUTED and compared by
/// [`crate::resident::attn::sound::public_params_match_specs`] (mask, `c_scale`,
/// the wide-exp tables) or by [`validate_exponent_rows`] (the RoPE tables), so
/// this is a statement type carrying values the prover does not get to choose —
/// not a channel for them.
#[derive(Clone, Copy)]
pub struct AttnConstantsRef<'a> {
    pub c_scale: B,
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
    pub tables: &'a crate::wide_exp::WideExpTables<B>,
}

/// Build the exponent ledger from the public declarations.
///
/// Byte-identical to `exponent_ledger` by construction (`declared_layer_fracs` is
/// the only lift, and every entry below reads the corresponding field), and it is
/// what the auditor-side boundary uses: a `LayerCapture` owns device handles, so
/// a verifier that cannot be handed one still has to be able to build the ledger.
pub fn exponent_ledger_declared(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
) -> crate::scale::ExponentLedger {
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
        led.push("layer.x3", cap.x3);
    }
    led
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

/// Extracted fields the exponent validator needs from one layer proof.
///
/// `layer_exp_probe` reads the reduction's casts and commitment arms once,
/// keeping their treatment consistent across all exponent rows.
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
    LayerExpProbe {
        n_heads: fp.attn.heads.len(),
        n_kv: fp.attn.kv.len(),
        n1_s: revealed_frac(&fp.attn.n1_cast),
        v_s: fp.attn.kv.iter().map(|k| revealed_frac(&k.v_cast)).collect(),
        x2_c: bf16_read(&fp.attn.x2_cast, |c| revealed_frac(c).get()),
        // The identity cast is SKIPPED (not committed) on the bf16 arm, so the
        // marker is the empty reveal, not `committed`.
        xcq: (!m.cast.is_skipped()).then(|| revealed_frac(&m.cast)),
        // Unconditional, where the validator computed it only on the training
        // path. One extra linear scan of a reveal the decoder just built, against
        // a whole layer decode saved — and it keeps the probe independent of which
        // row table the caller picked, which is what makes ONE extraction possible.
        xc_realized: (!m.cast.is_skipped()).then(|| revealed_realized_frac(&m.cast)),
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
            (max, revealed_frac(nc))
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
        h_tz: match &m.h_committed {
            // `min_i tz(m_i) == 0` is an EXISTENTIAL, so one odd magnitude decides
            // it exactly — no bound, nothing over-stated. Read as the witness's own
            // count rather than forced to 0, so `check_tightened_tz` stays the
            // thing that accepts or rejects and this probe stays pure.
            Some(hc) => Some(hc.odd.3.trailing_zeros()),
            None => revealed_common_trailing_zeros(&m.h_cast),
        },
        // `operand_frac(max_b mx_b) == max_b operand_frac(mx_b) == tensor_frac` by
        // monotonicity, and `verify_committed_h` has already checked both halves,
        // so the `mlp.h_op` row's recomputation is IMPLIED by the exhibit and this
        // costs nothing.
        h_max_mag: match &m.h_committed {
            Some(hc) => hc.exhibit.iter().map(|&(_, _, mg)| mg).max().unwrap_or(0),
            None => m.h_cast.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0),
        },
        h_op_frac: m.h_op_frac,
        h_op_block: m.h_op_block,
        h_s: match &m.h_committed {
            // THE ONE THAT IS NOT TIGHT. See
            // `resident::mlp::sound::committed_blocked_operand_frac` for why no
            // witness this arm can afford reaches it, and for what the format
            // bound costs (mantissa bits, not model arithmetic).
            Some(hc) => Frac(crate::resident::mlp::sound::committed_blocked_operand_frac(
                &hc.fracs,
                m.h_op_frac,
            )),
            None => revealed_blocked_operand_frac(&m.h_cast, m.h_op_block, m.h_op_frac),
        },
        out_frac: fp.mlp.out_frac,
        out_c: bf16_read(&fp.mlp.out_cast, |c| revealed_frac(c).get()),
        x3_tz: revealed_common_trailing_zeros(&fp.mlp.x3_cast),
        x3_committed: fp.mlp.x3_cast.committed.is_some(),
        x3_alphabet: bf16_read(&fp.mlp.x3_cast, |c| revealed_frac(c).get()),
        x3_realized: bf16_read(&fp.mlp.x3_cast, |c| revealed_realized_frac(c).get()),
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

/// Check declared training exponents against the verifier's inputs and layer
/// cast reveals. Forward proofs use reduction order (last layer first); the
/// other per-layer inputs use model order. With no forward proof, only the
/// checks that do not read its cast reveals run.
#[allow(clippy::too_many_arguments)]
pub fn validate_exponent_rows(
    x0_frac: u32,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
    forward: Option<&[LayerProof]>,
    scales: RowScales<'_>,
    rms: Option<(&[crate::stark::norm::RmsNormParams], &[crate::stark::norm::RmsNormParams])>,
    // The MODEL HEAD's RMSNorm statement (VERIFIER-BOUNDARY finding #2).
    // Checked AFTER the layer loop, against the realized frac the loop's last
    // iteration left in `x_realized` — see the `head.rms_in` row at the bottom of
    // the body for why that value IS `x_final`'s.
    head_rms: Option<&crate::stark::norm::RmsNormParams>,
    // The LM head’s wide-exp statement. Checked after the layer loop,
    // alongside the `head.rms_in` row it shares an input with.
    head_wide: Option<HeadWideExp<'_>>,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
    rows: ExponentRows,
) -> Result<(), TrainExponentFault> {
    use crate::resident::attn::sound::{c_scale_spec, wide_exp_tables_spec};
    use crate::scale::{gather, hadamard, mul, rowscale, sum};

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

        let n1_rec = rowscale(Frac(x_here), r_frac).get();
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
        // The reduction order is the reverse of model layer order.
        let Some(fp) = fwd.get(nl - 1 - l).map(layer_exp_probe) else {
            return Err(ExponentFault::Arity { layer: l, what: "forward proof layer" }.into());
        };
        if fp.n_heads != adims.n_q_heads || fp.n_kv != adims.n_kv_heads {
            return Err(ExponentFault::Arity { layer: l, what: "forward proof head arity" }.into());
        }
        // THE ARM, DERIVED — before a single bf16-sourced row is read off the
        // probe. See [`check_bf16_arm`].
        check_bf16_arm(l, &fp, dc, adims.n_s_vars + adims.n_model_vars, rows.committed_arms)?;

        // The fp8 `n1` operand's own grid, off the n1 cast reveal's FORMAT.
        let n1_s = fp.n1_s;

        // --- attn.rope_out = mul(n1_s, max(frac(Wq), frac(Wk))) + table --------
        let w_s_max = lf.wk.iter().chain(&lf.wq).copied().max().unwrap_or(0);
        let rope_rec = mul(n1_s, Frac(w_s_max)).get() + rope_table_frac;
        if dc.rope_out != rope_rec {
            return Err(mism("attn.rope_out", dc.rope_out, rope_rec));
        }

        // --- attn.v_pre = mul(n1_s, max_g frac(Wv_g)) --------------------------
        let v_pre_rec = mul(n1_s, Frac(lf.wv.iter().copied().max().unwrap_or(0))).get();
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
        for h in 0..adims.n_q_heads {
            let u_h = v_s[h / group].get() + lf.wo[h];
            let num_rec = if dc.avn.is_some() { v_s[h / group].get() } else { u_h };
            if dc.num[h] != num_rec {
                return Err(mism("attn.head.num", dc.num[h], num_rec));
            }
            u_rec = u_rec.max(u_h);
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
                avn + wo_max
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
        let gate_rec = mul(operand_f, Frac(lf.gate)).get();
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
        let up_f = mul(operand_f, Frac(lf.up));
        let h_analytic = hadamard(gather(Frac(lf.silu)), up_f);
        if fp.h_frac > h_analytic.get() {
            return Err(ExponentFault::OverAnalytic {
                layer: l,
                declared: fp.h_frac,
                analytic: h_analytic.get(),
            }
            .into());
        }
        check_tightened_tz(l, "mlp.h", fp.h_frac, fp.h_tz)?;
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
        let h_op_rec = crate::scale::operand_frac::<Fp8>(fp.h_max_mag);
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
        let h_s = fp.h_s;
        if dc.h_s != h_s.get() {
            return Err(mism("mlp.h_op_s", dc.h_s, h_s.get()));
        }
        if dc.h_op_block != fp.h_op_block {
            return Err(mism("mlp.h_op_block", dc.h_op_block as u32, fp.h_op_block as u32));
        }
        let out_rec = mul(h_s, Frac(lf.down)).get();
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
