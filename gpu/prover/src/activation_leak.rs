//! **RED TEAM — does the plaintext activation reveal DETERMINE THE WEIGHTS?**
//!
//! The proof reveals, per element, the pre-cast wide value and the post-cast
//! target at every cast site (`resident::reduce::cast_reduce_scaled`'s
//! `revealed: Vec<(bool, u64, T)>`), plus the wide-exp deltas, the requant `z`
//! and the SiLU lookup permutation. This module asks the only question that
//! matters for a closed-weights deployment: given ONLY what the verifier is
//! handed, can the weights be reconstructed?
//!
//! The answer executed here is **yes, exactly, by linear algebra over
//! Goldilocks, from ONE proof** for every linear site except the unembedding.
//! Each attack below
//!
//!   * runs the REAL prover (`resident::model::sound::prove_model_sound`),
//!   * reads ONLY `out.proof` (the wire object) and public parameters the
//!     verifier already holds (fracs, RoPE tables, the SiLU table, `c_scale`),
//!   * solves `A·W = Y` over the base field with plain Gaussian elimination,
//!   * asserts **bit-equality** against the true field-form weight matrix.
//!
//! Nothing here is production code and nothing here moves a transcript byte.

use crate::goldilocks::Goldilocks as B;
use crate::dyadic::Dyadic;
use crate::wide::fixed_point_to_field;
use ark_ff::{Field, Zero};

// ---------------------------------------------------------------------------
// The attacker's only tool: exact linear solve over the base field.
// ---------------------------------------------------------------------------

/// Solve `A·X = Y` over Goldilocks. `a` is `n×k` row-major, `y` is `n×m`
/// row-major; returns `X` as `k×m` row-major, or `None` when `rank(A) < k`
/// (the system does not pin `X` uniquely) or the system is inconsistent.
///
/// This is the whole attack. No statistics, no optimisation, no approximation.
pub(crate) fn solve_exact(a: &[B], y: &[B], n: usize, k: usize, m: usize) -> Option<Vec<B>> {
    assert_eq!(a.len(), n * k);
    assert_eq!(y.len(), n * m);
    let w = k + m;
    let mut t = vec![B::zero(); n * w];
    for r in 0..n {
        t[r * w..r * w + k].copy_from_slice(&a[r * k..r * k + k]);
        t[r * w + k..r * w + w].copy_from_slice(&y[r * m..r * m + m]);
    }
    let mut piv_row = 0usize;
    let mut piv_of_col = vec![usize::MAX; k];
    for c in 0..k {
        let Some(pr) = (piv_row..n).find(|&r| !t[r * w + c].is_zero()) else { continue };
        if pr != piv_row {
            for j in 0..w {
                t.swap(pr * w + j, piv_row * w + j);
            }
        }
        let inv = t[piv_row * w + c].inverse().expect("pivot is nonzero");
        for j in c..w {
            t[piv_row * w + j] *= inv;
        }
        for r in 0..n {
            if r != piv_row && !t[r * w + c].is_zero() {
                let f = t[r * w + c];
                for j in c..w {
                    let v = t[piv_row * w + j] * f;
                    t[r * w + j] -= v;
                }
            }
        }
        piv_of_col[c] = piv_row;
        piv_row += 1;
    }
    if piv_of_col.iter().any(|&p| p == usize::MAX) {
        return None; // rank deficient: W is pinned only on a subspace
    }
    // Consistency: every row past the last pivot must have a zero RHS.
    for r in piv_row..n {
        if t[r * w + k..r * w + w].iter().any(|v| !v.is_zero()) {
            return None;
        }
    }
    let mut x = vec![B::zero(); k * m];
    for c in 0..k {
        let r = piv_of_col[c];
        x[c * m..c * m + m].copy_from_slice(&t[r * w + k..r * w + w]);
    }
    Some(x)
}

/// Rank of an `n×k` row-major matrix over the field — used to separate the two
/// reasons [`solve_exact`] can return `None` (rank deficiency vs inconsistency).
pub(crate) fn rank_of(a: &[B], n: usize, k: usize) -> usize {
    let mut t = a.to_vec();
    let mut piv = 0usize;
    for c in 0..k {
        let Some(pr) = (piv..n).find(|&r| !t[r * k + c].is_zero()) else { continue };
        for j in 0..k {
            t.swap(pr * k + j, piv * k + j);
        }
        let inv = t[piv * k + c].inverse().unwrap();
        for j in c..k {
            t[piv * k + j] *= inv;
        }
        for r in 0..n {
            if r != piv && !t[r * k + c].is_zero() {
                let f = t[r * k + c];
                for j in c..k {
                    let v = t[piv * k + j] * f;
                    t[r * k + j] -= v;
                }
            }
        }
        piv += 1;
    }
    piv
}

/// `A·W` — used to check that a reconstructed operand/output PAIR really is the
/// pair the proof binds, before blaming the solver.
pub(crate) fn gemm(a: &[B], w: &[B], n: usize, k: usize, m: usize) -> Vec<B> {
    let mut y = vec![B::zero(); n * m];
    for r in 0..n {
        for i in 0..k {
            let av = a[r * k + i];
            if av.is_zero() {
                continue;
            }
            for c in 0..m {
                y[r * m + c] += av * w[i * m + c];
            }
        }
    }
    y
}

/// The wide (pre-cast) tensor a cast reveal publishes, reconstructed EXACTLY
/// the way `cast::verify_chained_multi_ext` reconstructs it to check its own
/// MLE claim (`zkml-reduction/src/cast.rs:1172-1180`).
pub(crate) fn wide_of<T: Dyadic>(revealed: &[(bool, u64, T)], wide_frac: u32) -> Vec<B> {
    revealed.iter().map(|(s, m, _)| fixed_point_to_field::<B>(*s, *m, wide_frac)).collect()
}

/// The fp8/bf16 OPERAND a cast reveal publishes — the targets re-embedded, i.e.
/// exactly the buffer the downstream GEMM multiplied on a per-tensor-scale site.
pub(crate) fn targets_of<T: Dyadic>(revealed: &[(bool, u64, T)]) -> Vec<B> {
    revealed.iter().map(|(_, _, q)| q.to_field::<B>()).collect()
}

/// The `S × S` exp matrix, reconstructed from the wide-exp REVEAL exactly the
/// way `resident::attn::sound`'s verifier does it (`exp_denominators_blocks`,
/// `zkml-reduction/src/stark/wide_exp_ext.rs:680`). Since the causal-mask
/// factorisation the reveal is one `WideExpMatrixProofExt` per block of
/// `causal_blocks`, not one flat delta vector, so the attacker replays the
/// verifier's own block walk.
#[cfg(test)]
pub(crate) fn exp_from_reveal(
    per_block: &[crate::stark::wide_exp_ext::WideExpMatrixProofExt],
    cap: &crate::resident::model::faithful_inference::AttnCapture,
    dims: crate::resident::model::faithful_inference::InferenceDims,
) -> Vec<B> {
    let blocks =
        crate::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);
    crate::stark::wide_exp_ext::exp_denominators_blocks(
        dims.n_s_vars,
        &blocks,
        &cap.tables,
        per_block,
    )
    .expect("the wide-exp reveal reconstructs (this is the verifier's own function)")
    .0
}

/// The same `S × S` exp matrix **without reading the wide-exp reveal at all** —
/// recomputed from the `q` and `k` CAST reveals, which are the fp8 operands the
/// score GEMM multiplied.
///
/// This is the treatment arm's whole point. `ZKML_COMMITTED_WIDE_EXP=1` empties
/// [`HeadProof::wide_exp`] (`zkml-reduction/src/resident/attn/sound.rs:214-229`
/// — "exactly one of this and `wide_exp_c` is non-empty"), so `exp_from_reveal`
/// has nothing to read. But every step from `q`/`k` to `exp` is PUBLIC:
///
/// ```text
/// scores = q · kᵀ                                (plain field GEMM: the scale
///                                                 hints on `witness_gemm_scaled`
///                                                 are device-only, the oracle
///                                                 re-derives the grid —
///                                                 `src/gpu_pipeline.rs:1831`)
/// scaled = scores·c_scale + mask                 (`affine_resident`,
///                                                 `src/resident/model/faithful_inference.rs:905`;
///                                                 both operands are `AttnCapture`
///                                                 public parameters)
/// exp    = wide_exp(scaled)                      (`block_witness` + the
///                                                 verifier's own
///                                                 `exp_denominators_blocks`)
/// ```
///
/// and `q`, `k` are cast reveals, which the committed arm does not touch. The
/// reveal arm asserts this function agrees with [`exp_from_reveal`] BIT-EXACTLY,
/// so the treatment arm cannot pass by being wrong.
#[cfg(test)]
pub(crate) fn exp_from_qk(
    q_op: &[B],
    k_op: &[B],
    cap: &crate::resident::model::faithful_inference::AttnCapture,
    dims: crate::resident::model::faithful_inference::InferenceDims,
) -> Vec<B> {
    let (s, dh) = (dims.s(), dims.dh());
    let (ns, nd) = (dims.n_s_vars, dims.n_dim_vars);
    assert_eq!(q_op.len(), s * dh);
    assert_eq!(k_op.len(), s * dh);
    let mut scaled = vec![B::zero(); s * s];
    for r in 0..s {
        for c in 0..s {
            let mut acc = B::zero();
            for i in 0..dh {
                acc += q_op[r * dh + i] * k_op[c * dh + i];
            }
            scaled[r * s + c] = acc * cap.c_scale + cap.mask[r * s + c];
        }
    }
    // The prover's own block walk (`src/resident/attn/sound.rs:483-505`).
    let blocks = crate::resident::attn::sound::causal_blocks(ns, nd);
    let per_block: Vec<crate::stark::wide_exp_ext::WideExpMatrixProofExt> = blocks
        .iter()
        .map(|&(nrv, ncv, row_lo)| {
            let (b_rows, b_cols) = (1usize << nrv, 1usize << ncv);
            let sub: Vec<B> = (0..b_rows)
                .flat_map(|r| {
                    let o = (row_lo + r) * s;
                    scaled[o..o + b_cols].iter().copied()
                })
                .collect();
            let (s_max, rho) = crate::stark::wide_exp_ext::block_witness(
                &sub,
                nrv,
                ncv,
                crate::resident::attn::sound::block_mask(nd, row_lo),
                &cap.tables.cfg,
            );
            crate::stark::wide_exp_ext::WideExpMatrixProofExt { s_max, rho }
        })
        .collect();
    crate::stark::wide_exp_ext::exp_denominators_blocks(ns, &blocks, &cap.tables, &per_block)
        .expect("the recomputed witness reconstructs")
        .0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;
    use crate::resident::model::sound::tests::{sound_fx_inputs, SoundFxInputs};
    use crate::resident::model::sound::ModelSoundOutcome;

    /// A prompt: the fixture with `x0` replaced by a deterministic pseudo-random
    /// embedding. The stock fixture's `x0 = i mod 3` is RANK 3 in a 4-column
    /// space, which would understate the attack — real token embeddings are
    /// generic, so the attacker gets a generic `x0`.
    fn fx_with_prompt(seed: u64) -> SoundFxInputs {
        // The WEIGHTS are reseeded too: the stock staircase is rank 3, so every
        // activation downstream of it is rank 3 and the attack would be measuring
        // the fixture. Same dyadic grid, same exponent ledger.
        // ONE checkpoint for the whole module — the multi-prompt attack below
        // stacks equations across proofs, which only means anything if the model
        // is the same model.
        //
        // PORT NOTE (2026-09-03): the original overwrote `fx.x0` directly. That
        // no longer produces an honest proof — the input binding landed since
        // (`resident/embed_scatter_sound.rs:209` asserts the chain's `x0` claim
        // is discharged by the gather sum-check), so `x0` must be the gather of
        // a real `(E, ids)`. `with_prompt` rebuilds all three together.
        // THE FRAC BAND IS A SECOND BLOCKER, and the census does not list it.
        //
        // Design L refuses a site whose `target_frac` is outside
        // `[COMMITTED_CAST_FRAC_MIN, MAX] = [10, 40]`
        // (`committed_cast_lean::LeanParams::supported`). MEASURED on this
        // fixture: `rope_out_frac = 16` (in band), `v_pre_frac = 7` and
        // `n1_frac = 1` (below it). `rope_out_frac` is the structural constant
        // `9 + rope_cfg.table_frac_bits()` (`src/stark/forward.rs:175`), so
        // `q_roped`/`k_roped` are in band at EVERY shape; `v_pre_frac` is
        // `scale::operand_frac` of the data and is therefore shape-dependent.
        // At the realistic whole-model fixture it clears — see
        // `exposure_3_the_committed_cast_and_the_exponent_ledger_do_not_compose`,
        // which measures all three sites committed AND the proof verifying.
        // Here only `q_roped` and `k_roped` take the committed arm, so the
        // treatment below is a LOWER BOUND on the defence.
        sound_fx_inputs().with_random_weights(0xA57E_C0DE).with_prompt(seed)
    }

    /// **[`fx_with_prompt`] AT A FIXTURE WHOSE FOURTH CAST SITE CAN COMMIT.**
    ///
    /// The blocker #41 §8.3 recorded — "at every shape tried, `v_pre` stays on
    /// the reveal arm because its frac is below Design L's band" — is a property
    /// of the FIXTURE's exponent chain, not of the shape and not of Design L:
    ///
    /// ```text
    ///   x_frac    = leaf_frac(E)              1 at the 0.5 embedding grid
    ///   n1_frac   = x_frac                    (r = 1 here)
    ///   v_pre_frac = n1_frac + frac(Wv)       7  = 1 + 6      MEASURED
    /// ```
    ///
    /// `with_prompt_ulp(seed, 5)` puts the embedding on the `2^-5` grid, and the
    /// whole chain moves with it: `v_pre_frac = 11`, inside
    /// `[COMMITTED_CAST_FRAC_MIN, MAX] = [10, 40]`. Magnitudes stay well above
    /// fp8's `2^-9` floor, so nothing underflows.
    ///
    /// Everything else is `fx_with_prompt`'s: the same dims, the same weight
    /// recipe, the same one checkpoint across prompts.
    fn fine_fx(seed: u64) -> SoundFxInputs {
        sound_fx_inputs().with_random_weights(0xA57E_C0DE).with_prompt_ulp(seed, 5)
    }

    /// **`Wo` UNDER THE HEAD-DOMAIN DEFAULT — THE PIN IS GONE AND THE PRIOR WAS
    /// WRONG (red team, 2026-09-17).**
    ///
    /// F1 moved the shipped default to the HEAD requant domain. In the `U`
    /// domain the requant reveal was
    ///
    /// ```text
    ///   z = 2^attn_frac · (exp · V) · Wo          S x d_model, per head
    /// ```
    ///
    /// with the `Wo` projection INSIDE it, which is what made `Wo` a solvable
    /// site. In the head domain it is
    ///
    /// ```text
    ///   z = 2^avn_frac · (exp · V)                S x d_head, per head
    /// ```
    ///
    /// and the landing agent's prior was that `Wq`/`Wk`/`Wv` are unaffected and
    /// **`Wo` becomes UNRECOVERABLE from this channel**. The first half is right.
    /// The second half is right about *this channel* and FALSE about `Wo`, and
    /// the difference is the whole finding:
    ///
    /// ```text
    ///   z, denom        ->  av_norm = round_div(z, D)·2^-avn_frac   (requant_quotient)
    ///   x2_cast, x      ->  attn    = x2_wide - x                   (attn_out_of)
    ///   attn = concat_h(av_norm_h) · stack_h(Wo_h)                  ONE linear site
    /// ```
    ///
    /// * `D` (the softmax denominator) is public on BOTH wide-exp arms — the
    ///   reveal arm reconstructs it, the committed arm PUBLISHES it
    ///   ([`the_committed_wide_exp_arm_still_publishes_the_denominator`]) — and
    ///   `stark::requant_ext::derive_quotients`' own doc calls `z <-> (q, rem)` a
    ///   BIJECTION under a public `D`. So the requant's OUTPUT is as public as
    ///   its input.
    /// * `x2_wide = x + attn` is the WIDE side of the bf16 residual cast reveal,
    ///   and the layer input `x` is the attacker's own prompt at layer 0 (and the
    ///   previous layer's `x3` targets after — see
    ///   [`the_projection_operand_is_redundant_with_the_residual_stream_reveal`]).
    ///
    /// The head domain therefore does not remove a site. It MOVES `Wo`'s output
    /// side out of the requant reveal and into the residual stream, and moves the
    /// requant channel's payload from the OV image `V·Wo` to `V` itself — one
    /// factor FEWER folded in, i.e. strictly more useful to an attacker who wants
    /// `Wv`. Measured at the module's own fixture: `Wo` 32/32 bit-exact in 3
    /// honest proofs (`U` domain: 2), whole-checkpoint tally 180/192 on both.
    ///
    /// The one thing that really did move is the ELIMINATION INTERACTION:
    /// committing `wide_exp` + `cast` used to buy `Wo`'s 32 elements as a pair
    /// ([`committing_both_families_stops_wo_only_in_the_u_domain`]) and in the
    /// head domain buys nothing, because neither family is in `Wo`'s channel any
    /// more. What closes it is the committed requant (no `av_norm`) or the
    /// committed bf16 residual (no `attn`) —
    /// [`the_head_domain_hands_wo_over_through_the_residual_stream`] runs both.
    const WO_UNDER_THE_HEAD_DOMAIN: () = ();

    fn prove(fx: &SoundFxInputs) -> ModelSoundOutcome {
        let out = fx.prove();
        assert!(out.verified, "the fixture must produce an HONEST, VERIFYING proof");
        out
    }

    // Scoped OS threads keep TLS overrides off global Rayon pool workers.
    fn par_map_isolated<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let workers = rayon::current_num_threads().clamp(1, n.max(1));
        if workers <= 1 || n <= 1 {
            return (0..n).map(f).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let next = &next;
                    let f = &f;
                    s.spawn(move || {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            out.push((i, f(i)));
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for part in parts {
            for (i, v) in part {
                slots[i] = Some(v);
            }
        }
        slots.into_iter().map(|v| v.expect("every parallel item populated")).collect()
    }

    /// MODEL layer `l`'s proof. `ModelSoundProof::layers` is in the reduction's
    /// WALK order, which is `(0..L).rev()` — `resident/model/sound.rs:580,594`.
    /// `caps`, `attn_r` and `mlp_rf` are in layer order. Getting this backwards
    /// silently mixes two layers' activations, so it lives in one place.
    fn layer_of(out: &ModelSoundOutcome, l: usize, n_layers: usize) -> &crate::resident::layer_sound::LayerProof {
        &out.proof.layers[n_layers - 1 - l]
    }

    /// `un_rope`: RoPE is a public 2x2 rotation per (row, dimension pair), so the
    /// revealed post-RoPE tensor determines the pre-RoPE one by inverting a
    /// public 2x2 over the field. `rope_c`/`rope_s` are public parameters the
    /// verifier already holds (`AttnCapture::rope_c/rope_s`).
    ///
    /// `y[.,2i]   = c[.,2i]·x[.,2i]   + s[.,2i]·x[.,2i+1]`
    /// `y[.,2i+1] = c[.,2i+1]·x[.,2i+1] + s[.,2i+1]·x[.,2i]`
    fn un_rope(y: &[B], c: &[B], s: &[B], rows: usize, dh: usize) -> Vec<B> {
        // A committed cast reveals nothing, so there is no post-RoPE tensor to
        // invert. Propagate the absence rather than inventing zeros — `Site::feed`
        // reads an empty side as "this site got no equations from this proof".
        if y.is_empty() {
            return Vec::new();
        }
        let mut x = vec![B::zero(); rows * dh];
        for r in 0..rows {
            for i in 0..dh / 2 {
                let (e, o) = (r * dh + 2 * i, r * dh + 2 * i + 1);
                // [c_e  s_e] [x_e]   [y_e]
                // [s_o  c_o] [x_o] = [y_o]
                let det = c[e] * c[o] - s[e] * s[o];
                let inv = det.inverse().expect("the RoPE 2x2 is invertible (det = cos^2+sin^2)");
                x[e] = (c[o] * y[e] - s[e] * y[o]) * inv;
                x[o] = (c[e] * y[o] - s[o] * y[e]) * inv;
            }
        }
        x
    }

    /// The per-query-row softmax denominators `D_r = Σ_c exp[r,c]`, which the
    /// requant divides by. **Public on BOTH wide-exp arms**: the reveal arm
    /// reconstructs them with the verifier's own `exp_denominators_blocks`, and
    /// the committed arm PUBLISHES them per block — that is the whole subject of
    /// [`the_committed_wide_exp_arm_still_publishes_the_denominator`]. There is
    /// no arm of this tree on which `D` is secret, which is what makes
    /// [`requant_quotient`] an attacker-side computation and not a wish.
    fn denoms_of(
        hp: &crate::resident::attn::sound::HeadProof,
        cap: &crate::resident::model::faithful_inference::AttnCapture,
        dims: crate::resident::model::faithful_inference::InferenceDims,
    ) -> Vec<u128> {
        let blocks = crate::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);
        if !hp.wide_exp.is_empty() {
            return crate::stark::wide_exp_ext::exp_denominators_blocks(
                dims.n_s_vars,
                &blocks,
                &cap.tables,
                &hp.wide_exp,
            )
            .expect("the wide-exp reveal reconstructs its denominators")
            .1;
        }
        let mut d = vec![0u128; dims.s()];
        for (b, &(nrv, _, row_lo)) in blocks.iter().enumerate() {
            for r in 0..1usize << nrv {
                d[row_lo + r] = hp.wide_exp_c[b].denom[r] as u128;
            }
        }
        d
    }

    /// **THE REQUANT REVEAL, UNDONE — the step the 2026-09-17 `U`-domain pin
    /// banner did not take.** `requant.z` is the scaled NUMERATOR `q·D + rem`,
    /// not the quotient; the buffer the next GEMM actually consumed is
    /// `round_div(z, D)·2^-out_frac`, and BOTH parties already derive it that
    /// way (`stark::requant_ext::derive_quotients`, whose doc calls the map a
    /// BIJECTION because `D` is public). So does the attacker.
    ///
    /// * HEAD domain (shipped default): the quotient is
    ///   `av_norm = softmax(QKᵀ)·V`, `S × d_head` — the OPERAND of the `Wo`
    ///   GEMM the lever moved after the division.
    /// * `U` domain: the quotient is `attn_h` itself, `S × d_model`.
    ///
    /// Empty exactly when `requant.z` is, i.e. on the committed-requant arm.
    fn requant_quotient(
        hp: &crate::resident::attn::sound::HeadProof,
        cap: &crate::resident::model::faithful_inference::AttnCapture,
        dims: crate::resident::model::faithful_inference::InferenceDims,
    ) -> Vec<B> {
        if hp.requant.z.is_empty() {
            return Vec::new();
        }
        let out_frac = cap.avn_frac.unwrap_or(cap.attn_frac);
        let cols = if cap.avn_frac.is_some() { dims.dh() } else { dims.dm() };
        let d_int = denoms_of(hp, cap, dims);
        let q = crate::stark::requant_ext::derive_quotients(
            &hp.requant.z,
            out_frac + crate::stark::requant_ext::Q_INT_BITS,
            &d_int,
            cols,
        )
        .expect("an honest requant reveal derives its own quotients");
        let inv = crate::wide::pow2::<B>(-(out_frac as i32));
        q.iter().map(|v| *v * inv).collect()
    }

    /// **THE `Wo` OUTPUT SIDE, WITHOUT `Wo` BEING IN ANY REVEAL.** The block's
    /// attention output `attn = Σ_h av_norm_h·Wo_h` is not published — but
    /// `x2_wide = x + attn` IS, as the WIDE side of the bf16 residual cast
    /// (`attn.x2_cast`, the reveal arm of `ZKML_COMMITTED_BF16`), and the layer
    /// input `x` is the attacker's own prompt embedding at layer 0 (and the
    /// previous layer's `x3` targets after that — see
    /// [`the_projection_operand_is_redundant_with_the_residual_stream_reveal`]).
    /// A field subtraction is the whole step.
    ///
    /// Empty when `attn.x2` took the committed bf16 discharge.
    fn attn_out_of(
        a: &crate::resident::attn::sound::AttnHalfProof,
        cap: &crate::resident::model::faithful_inference::AttnCapture,
        x_in: &[B],
    ) -> Vec<B> {
        let w = wide_of::<Bf16>(&a.x2_cast.cast.revealed, cap.attn_frac);
        if w.is_empty() {
            return Vec::new();
        }
        assert_eq!(w.len(), x_in.len(), "the x2 reveal and the layer input are the same shape");
        (0..w.len()).map(|i| w[i] - x_in[i]).collect()
    }

    /// One linear site of the model, as the ATTACKER sees it: a name, the true
    /// weight matrix, and the `(A, Y)` pair the proof hands over per prompt.
    struct Site {
        name: &'static str,
        /// **THE ACTIONABLE COLUMN.** Which reveal FAMILIES this site's `(A, Y)`
        /// pair is built out of. `ZKML_COMMITTED_WIDE_EXP=1` removes exactly one
        /// of them — `wide_exp` — so a site whose families do not include it is
        /// untouched by the flag by construction.
        family: &'static str,
        truth: Vec<B>,
        k: usize,
        m: usize,
        /// Accumulated equations across prompts: `A` is `rows x k`, `Y` is `rows x m`.
        a: Vec<B>,
        y: Vec<B>,
        rows: usize,
        /// The number of PROOFS at which the exact weight first fell out.
        solved_at: Option<usize>,
        /// Weight ROWS the record cannot reach because the operand column that
        /// multiplies them is IDENTICALLY ZERO in every proof seen — a unit whose
        /// fp8 SiLU output saturated to 0 for every sampled prompt. Such a row
        /// contributes nothing to any output the run produced, so it is unreached
        /// rather than protected.
        dead: usize,
    }

    impl Site {
        fn new(name: &'static str, family: &'static str, truth: Vec<B>, k: usize, m: usize) -> Self {
            Site {
                name,
                family,
                truth,
                k,
                m,
                a: Vec::new(),
                y: Vec::new(),
                rows: 0,
                solved_at: None,
                dead: 0,
            }
        }
        /// Add one prompt's equations, then try the solve.
        ///
        /// **ONE EMPTY SIDE is the committed arm.** A cast that took the
        /// committed discharge publishes no records at all
        /// (`resident::reduce::ccast_tests`'s
        /// `the_committed_arm_carries_nothing_the_normed_op_ledger_row_can_read`
        /// asserts `revealed.is_empty()` on that arm), so the operand or the
        /// output this site was built out of does not exist on the wire. That
        /// contributes NO equations — it is not a malformed input, and it must
        /// not be an assertion failure, or the treatment arm cannot report a
        /// site as unrecovered.
        ///
        /// BOTH sides empty is the pre-existing `Wup` case (`per_column_rows`
        /// drops every row of a column whose SiLU output is zero) and falls
        /// through unchanged. Note what the old path then does: `solve_exact` on
        /// a 0x0 system returns `Some(vec![])`, so a column with no data at all
        /// is recorded as SOLVED with every row `dead` — contributing 0 elements
        /// but satisfying the `all(solved_at.is_some())` early break. That is why
        /// the control stops at 2 prompts and reports `Wup` 24/32. Left alone
        /// deliberately: it is the arithmetic behind PR #32's published 180/192,
        /// and changing it here would confound this experiment with a harness
        /// fix. It understates the attacker.
        fn feed(&mut self, a: &[B], y: &[B], proofs_so_far: usize) {
            if a.is_empty() != y.is_empty() {
                return;
            }
            assert_eq!(a.len() % self.k, 0);
            let n = a.len() / self.k;
            assert_eq!(y.len(), n * self.m, "{}: operand/output row mismatch", self.name);
            // The pair must genuinely be the pair the proof BINDS. If this fails
            // the extraction is wrong and no amount of rank would save it.
            assert_eq!(
                gemm(a, &self.truth, n, self.k, self.m),
                y,
                "{}: extracted (A, Y) is not the pair the sum-check binds",
                self.name
            );
            self.a.extend_from_slice(a);
            self.y.extend_from_slice(y);
            self.rows += n;
            if self.solved_at.is_some() {
                return;
            }
            // A weight row whose operand column is IDENTICALLY ZERO everywhere is
            // absent from the record — and, because the column is zero, it is also
            // absent from the RREF, so dropping it leaves the remaining rows still
            // EXACTLY determined (no free variable contaminates a pivot row).
            let live: Vec<usize> = (0..self.k)
                .filter(|&c| (0..self.rows).any(|r| !self.a[r * self.k + c].is_zero()))
                .collect();
            let a2: Vec<B> = (0..self.rows)
                .flat_map(|r| live.iter().map(move |&c| (r, c)))
                .map(|(r, c)| self.a[r * self.k + c])
                .collect();
            let Some(w) = solve_exact(&a2, &self.y, self.rows, live.len(), self.m) else { return };
            for (j, &c) in live.iter().enumerate() {
                assert_eq!(
                    &w[j * self.m..(j + 1) * self.m],
                    &self.truth[c * self.m..(c + 1) * self.m],
                    "{}: solved but WRONG at row {c} — the attack is not sound",
                    self.name
                );
            }
            self.dead = self.k - live.len();
            self.solved_at = Some(proofs_so_far);
        }
        fn rank(&self) -> usize {
            rank_of(&self.a, self.rows, self.k)
        }
    }

    /// Solve one output column at a time, keeping only the rows whose equation
    /// is usable — needed for `Wup`, where `up = h / silu` is undefined wherever
    /// the SiLU output is zero. A dropped element costs one EQUATION, never an
    /// unknown.
    fn per_column_rows(
        normed_op: &[B],
        h: &[B],
        silu: &[B],
        s: usize,
        dm: usize,
        df: usize,
        c: usize,
    ) -> (Vec<B>, Vec<B>) {
        let (mut a, mut y) = (Vec::new(), Vec::new());
        for r in 0..s {
            let sv = silu[r * df + c];
            if sv.is_zero() {
                continue;
            }
            a.extend_from_slice(&normed_op[r * dm..(r + 1) * dm]);
            y.push(h[r * df + c] * sv.inverse().unwrap());
        }
        (a, y)
    }

    // =======================================================================
    // THE ATTACK — every linear site except the unembedding, and the MEASURED
    // sample complexity (how many honest proofs of the SAME model it takes).
    //
    // Only `out.proof` and public parameters are read. The assertion is
    // BIT-EQUALITY against the true field-form weight matrix.
    // =======================================================================
    /// One arm of the extraction. `committed = false` is the plaintext
    /// `wide_exp` reveal (production default); `committed = true` is
    /// `ZKML_COMMITTED_WIDE_EXP=1`, which is the RESIDUE this experiment prices.
    ///
    /// Thread-local override rather than `set_var`, for the reason
    /// `committed_wide_exp.rs:459` gives: the suite runs in parallel and an
    /// environment mutation is process-global.
    ///
    /// `cast_committed` is issue #37's arm: `ZKML_COMMITTED_CAST=1` with the SIZE
    /// gate lowered far enough to admit the `2^18` RoPE/V sites. It empties the
    /// `q_roped`, `k_roped`, `v_pre` and `n1_wide` reveals — the four fp8 casts
    /// the attention half runs through.
    ///
    /// `requant_committed` is the THIRD family, wired by this branch:
    /// `ZKML_COMMITTED_REQUANT=1` empties `HeadProof::requant.z`, the
    /// `S × d_model` recombination that is the attention half's largest
    /// plaintext activation channel and the one #41 §3 shows hands over `V·Wo`.
    ///
    /// Returns `(name -> elements recovered, elements total)` so each arm asserts
    /// its OWN tally rather than trusting a printed line.
    fn extract(
        committed: bool,
        cast_committed: bool,
        requant_committed: bool,
    ) -> std::collections::BTreeMap<&'static str, (usize, usize)> {
        extract_at(&fx_with_prompt, committed, cast_committed, requant_committed)
    }

    /// [`extract`] over a CALLER-CHOSEN fixture, so the complete-commitment arm
    /// can run at a shape whose `v_pre_frac` clears Design L's band while every
    /// number PR #32 and #41 published keeps its own fixture. `fx_of(p)` must
    /// return the SAME checkpoint at prompt `p` — the attack stacks equations
    /// across proofs, which means nothing otherwise.
    fn extract_at(
        fx_of: &dyn Fn(u64) -> SoundFxInputs,
        committed: bool,
        cast_committed: bool,
        requant_committed: bool,
    ) -> std::collections::BTreeMap<&'static str, (usize, usize)> {
        let _arm = crate::committed_wide_exp::CommittedWideExpOverride::on(committed);
        // 4 = the fixture's `ns + nd` and `ns + nm`, so this admits every fp8
        // cast in the attention half. Scoped to this thread; see
        // `cast::CommittedCastOverride`.
        let _carm = cast_committed.then(|| zkml_reduction::cast::CommittedCastOverride::on(4));
        let _rarm =
            zkml_reduction::committed_requant::CommittedRequantOverride::on(requant_committed);
        const PROMPTS: usize = 12;
        let dims = fx_of(0).dims;
        let (s, dm, df, dh) = (dims.s(), dims.dm(), dims.df(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;
        let truth = fx_of(0).field_weights();

        // **THE REQUANT DOMAIN DECIDES HOW `Wo` IS REACHED**, and it is the only
        // site in this battery that moves. Read the `WO_UNDER_THE_HEAD_DOMAIN`
        // banner; the short form is that the head domain takes `Wo` OUT of the
        // requant reveal and the residual-stream reveal puts it back.
        let head_dom = crate::resident::model::faithful_inference::requant_head_domain();

        let mut sites: Vec<Site> = Vec::new();
        for h in 0..nq {
            sites.push(Site::new("Wq", "cast", truth[0].wq[h].clone(), dm, dh));
            if !head_dom {
                // `U` DOMAIN: `z = 2^attn_frac·(exp·V)·Wo`, so each head's `Wo`
                // is its own site and its operand comes off the wide-exp channel
                // — and even there `exp` is recomputable from the `q`/`k` casts,
                // which is what the treatment arm demonstrates.
                sites.push(Site::new(
                    "Wo",
                    "cast+requant(+wide_exp)",
                    truth[0].wo[h].clone(),
                    dh,
                    dm,
                ));
            }
        }
        if head_dom {
            // HEAD DOMAIN: `Wo` has left the requant channel, so the output side
            // is the RESIDUAL STREAM — `attn = x2_wide − x` — which is the SUM
            // over heads. That makes it ONE joint site over the vertically
            // stacked `Wo`, carrying exactly the `nq·d_head·d_model` elements the
            // per-head sites carried, so the two domains' tallies compare.
            let stacked: Vec<B> = (0..nq).flat_map(|h| truth[0].wo[h].clone()).collect();
            sites.push(Site::new("Wo", "requant+bf16(x2)", stacked, nq * dh, dm));
        }
        for g in 0..nkv {
            sites.push(Site::new("Wk", "cast", truth[0].wk[g].clone(), dm, dh));
            sites.push(Site::new("Wv", "cast", truth[0].wv[g].clone(), dm, dh));
        }
        sites.push(Site::new("Wgate", "cast+lookup", truth[0].gate.clone(), dm, df));
        sites.push(Site::new("Wdown", "cast", truth[0].down.clone(), df, dm));
        // Wup is solved COLUMN BY COLUMN (see `per_column_rows`), so it gets one
        // site per output column.
        let up_base = sites.len();
        for c in 0..df {
            let col: Vec<B> = (0..dm).map(|i| truth[0].up[i * df + c]).collect();
            sites.push(Site::new("Wup", "cast+lookup", col, dm, 1));
        }

        for p in 1..=PROMPTS {
            let fx = fx_of(p as u64);
            let out = prove(&fx);
            let cap = &out.caps[0].attn_cap;
            let attn = &out.proof.layers[0].attn;
            let lm = &out.proof.layers[0].mlp;
            let mlp = &lm.mlp;

            // ---- the shared attention operand: n1_cast's fp8 TARGETS ----------
            //
            // THE ARM SWITCH for the cast family. `n1_wide` is the one site that
            // is ALREADY committed at the reference shape, so a treatment arm
            // that only removed it would be measuring nothing new — and it does
            // not even remove anything, because
            // `the_projection_operand_is_redundant_with_the_residual_stream_reveal`
            // shows `n1_op` is a public function of the layer input. So when the
            // reveal is gone the attacker RECONSTRUCTS it, here, and every
            // difference the arm shows is attributable to `q_roped`/`k_roped`/
            // `v_pre` alone.
            // It is ALWAYS derived, never read, so `n1_wide`'s own arm cannot
            // contribute to any difference this experiment measures — whether or
            // not that site happens to take the committed discharge. When its
            // reveal IS present the derivation is pinned against it, which is
            // what makes the derivation trustworthy on the arm where it is not.
            let n1_op: Vec<B> = {
                let r = &out.proof.attn_r[0];
                let wide: Vec<B> = (0..s * dm).map(|i| fx.x0[i] * r[i / dm]).collect();
                let q: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&wide, cap.n1_frac);
                q.iter().map(|v| v.to_field::<B>()).collect()
            };
            if !attn.n1_cast.cast.revealed.is_empty() {
                assert_eq!(
                    n1_op,
                    targets_of(&attn.n1_cast.cast.revealed),
                    "n1_op is a PUBLIC function of the layer input — see \
                     `the_projection_operand_is_redundant_with_the_residual_stream_reveal`"
                );
            }

            let mut si = 0usize;
            // The head-domain `Wo` operand, filled per head and fed ONCE.
            let mut av_all: Vec<B> = vec![B::zero(); s * nq * dh];
            let mut av_ok = true;
            for h in 0..nq {
                let g = h / group;
                // Wq: q_roped is revealed; RoPE is public and invertible.
                let q_roped = wide_of(&attn.heads[h].q_cast.cast.revealed, cap.rope_out_frac);
                let q_pre = un_rope(&q_roped, &cap.rope_c, &cap.rope_s, s, dh);
                sites[si].feed(&n1_op, &q_pre, p);
                si += 1;

                // Wo: av = exp·V from the exp matrix and V's fp8 targets;
                // num = z·2^-attn_frac from the requant reveal.
                let v = targets_of(&attn.kv[g].v_cast.cast.revealed);
                // THE ARM SWITCH, and the only line in the attack that differs.
                // The proof struct itself says which channel exists: "exactly one
                // of `wide_exp` and `wide_exp_c` is non-empty"
                // (`zkml-reduction/src/resident/attn/sound.rs:216`). Assert that
                // here so a treatment run that silently fell back to the reveal
                // arm — the way this experiment would most plausibly fool itself —
                // fails instead of reporting a leak it did not earn.
                let hp = &attn.heads[h];
                assert_eq!(
                    hp.wide_exp.is_empty(),
                    committed,
                    "committed = {committed} but `wide_exp` reveal is \
                     {}: the arm did not switch",
                    if hp.wide_exp.is_empty() { "absent" } else { "PRESENT" }
                );
                assert_eq!(hp.wide_exp_c.is_empty(), !committed, "the committed arm did not switch");

                let k_op = targets_of(&attn.kv[g].k_cast.cast.revealed);
                let q_op = targets_of(&hp.q_cast.cast.revealed);
                // The issue-#37 arm switch, per site. Empty on the committed arm
                // and full on the reveal arm, in BOTH directions — an experiment
                // whose defence silently failed to engage looks exactly like an
                // experiment whose defence worked.
                assert_eq!(q_op.is_empty(), cast_committed, "the q_roped cast arm did not switch");
                assert_eq!(k_op.is_empty(), cast_committed, "the k_roped cast arm did not switch");
                // `v_pre` does NOT switch here, and that is the frac band, not
                // the size gate: `v_pre_frac = 7 < COMMITTED_CAST_FRAC_MIN = 10`
                // on this fixture. Pinned so that a shape where it DOES switch
                // is a visible change rather than a silent one.
                // `v_pre` switches only where the FIXTURE's `v_pre_frac` clears
                // Design L's band — 7 at `fx_with_prompt`, 11 at `fine_fx`. Both
                // directions, so a fixture that silently changed which side of
                // the band it sits on is a failure and not a quiet result.
                assert_eq!(
                    v.is_empty(),
                    cast_committed && cap.v_pre_frac >= zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN,
                    "the v_pre arm did not match its frac (v_pre_frac = {})",
                    cap.v_pre_frac
                );
                let exp = if committed && cast_committed {
                    // BOTH channels gone: `exp` is neither on the wire nor
                    // recomputable, because its q/k inputs are committed too.
                    Vec::new()
                } else if committed {
                    // The `172·S²` residual is GONE from the wire. Recompute it.
                    exp_from_qk(&q_op, &k_op, cap, dims)
                } else if cast_committed {
                    // `wide_exp` still ships, so `exp` is free — the cast arm does
                    // not touch it. Only the CROSS-CHECK is unavailable.
                    exp_from_reveal(&hp.wide_exp, cap, dims)
                } else {
                    // The reveal is there — take it, exactly as the original
                    // attack did, and PIN the recomputation against it. This is
                    // what makes the treatment arm's `exp_from_qk` trustworthy:
                    // it is validated on the arm where ground truth exists.
                    let from_reveal = exp_from_reveal(&hp.wide_exp, cap, dims);
                    assert_eq!(
                        exp_from_qk(&q_op, &k_op, cap, dims),
                        from_reveal,
                        "the exp matrix is a PUBLIC function of the q and k cast \
                         reveals — if this ever stops holding, the committed arm \
                         has become a real defence"
                    );
                    from_reveal
                };
                let av = if exp.is_empty() || v.is_empty() {
                    Vec::new()
                } else {
                    gemm(&exp, &v, s, s, dh)
                };
                // THE THIRD ARM SWITCH, both directions, per head. `requant.z`
                // EMPTY and `requant_c` PRESENT is the committed arm and nothing
                // else is; the verifier reads exactly this pair
                // (`zkml-reduction/src/resident/attn/sound.rs`'s requant arity
                // screen), so a run that silently fell back cannot report a
                // defence it did not earn.
                assert_eq!(
                    hp.requant.z.is_empty(),
                    requant_committed,
                    "the requant arm did not switch: z is {}",
                    if hp.requant.z.is_empty() { "EMPTY" } else { "present" }
                );
                assert_eq!(
                    hp.requant_c.is_some(),
                    requant_committed,
                    "the requant arm did not switch: requant_c"
                );
                if head_dom {
                    // HEAD DOMAIN. `z` is `2^avn_frac·(exp·V)`; the buffer the
                    // `Wo` GEMM consumed is its ROUND-DIVISION by the public
                    // denominator, which is what [`requant_quotient`] returns.
                    // This head contributes its `d_head` column block of the
                    // joint operand.
                    let avn = requant_quotient(hp, cap, dims);
                    if avn.is_empty() {
                        av_ok = false; // committed requant: no operand at all
                    } else if av_ok {
                        let w = nq * dh;
                        for r in 0..s {
                            av_all[r * w + h * dh..r * w + (h + 1) * dh]
                                .copy_from_slice(&avn[r * dh..(r + 1) * dh]);
                        }
                    }
                } else {
                    let inv = crate::wide::pow2::<B>(-(cap.attn_frac as i32));
                    let num: Vec<B> = attn.heads[h].requant.z.iter().map(|z| *z * inv).collect();
                    sites[si].feed(&av, &num, p);
                    si += 1;
                }
            }
            if head_dom {
                // `attn` is the SUM over heads, so all `nq` blocks feed one
                // system. Either side empty is "no equations from this proof",
                // which is how the committed requant and the committed bf16
                // residual each report themselves.
                let y = attn_out_of(attn, cap, &fx.x0);
                let a = if av_ok { std::mem::take(&mut av_all) } else { Vec::new() };
                sites[si].feed(&a, &y, p);
                si += 1;
            }
            for g in 0..nkv {
                let k_roped = wide_of(&attn.kv[g].k_cast.cast.revealed, cap.rope_out_frac);
                let k_pre = un_rope(&k_roped, &cap.rope_c, &cap.rope_s, s, dh);
                sites[si].feed(&n1_op, &k_pre, p);
                si += 1;
                let v_pre = wide_of(&attn.kv[g].v_cast.cast.revealed, cap.v_pre_frac);
                sites[si].feed(&n1_op, &v_pre, p);
                si += 1;
            }

            // ---- the MLP operand ---------------------------------------------
            let normed_op: Vec<B> = match &mlp.normed_cast {
                Some(c) => targets_of(&c.cast.revealed),
                None => {
                    // Edge OFF: the operand IS the wide `normed = xc · rf`, and the
                    // `xc` cast reveal plus the PUBLIC row scale give it anyway.
                    let rf = &out.proof.mlp_rf[0];
                    let xc = targets_of(&mlp.cast.cast.revealed);
                    (0..s * dm).map(|i| xc[i] * rf[i / dm]).collect()
                }
            };

            // gate and silu EXACTLY, from the lookup permutation and the table.
            let perm = &mlp.lookup.lookup.perm;
            let table = &out.caps[0].mlp.table;
            let gate: Vec<B> = perm.iter().map(|&j| table.inputs[j]).collect();
            let silu: Vec<B> = perm.iter().map(|&j| table.outputs[j]).collect();
            sites[si].feed(&normed_op, &gate, p);
            si += 1;

            // Wdown: h_op is the per-block descaled targets (the verifier's own
            // recomputation); `out` is the escape-hatch cast's wide side.
            let mags: Vec<u64> = mlp.h_cast.cast.revealed.iter().map(|(_, m, _)| *m).collect();
            let fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, mlp.h_op_block);
            let q: Vec<Fp8> = mlp.h_cast.cast.revealed.iter().map(|(_, _, t)| *t).collect();
            let h_op =
                crate::cast::blocked_operand_field::<B, Fp8>(&q, &fracs, mlp.h_op_block, mlp.h_op_frac);
            let (out_wide_f, _) = crate::resident::mlp::sound::out_cast_fracs(
                lm.out_frac,
                mlp.h_frac as i64 - mlp.h_op_frac as i64
                    + if mlp.normed_cast.is_some() {
                        mlp.normed_frac as i64 - mlp.normed_op_frac as i64
                    } else {
                        0
                    },
            );
            let m_wide = wide_of::<Bf16>(&lm.out_cast.cast.revealed, out_wide_f);
            sites[si].feed(&h_op, &m_wide, p);

            // Wup: up = h / silu, one column at a time.
            let h_wide = wide_of(&mlp.h_cast.cast.revealed, mlp.h_frac);
            for c in 0..df {
                let (a, y) = per_column_rows(&normed_op, &h_wide, &silu, s, dm, df, c);
                sites[up_base + c].feed(&a, &y, p);
            }

            if sites.iter().all(|st| st.solved_at.is_some()) {
                eprintln!("[M] every site recovered by prompt {p}");
                break;
            }
        }

        // THE MEASUREMENT.
        let arm = if committed { "COMMITTED (ZKML_COMMITTED_WIDE_EXP=1)" } else { "REVEAL (default)" };
        eprintln!("[M] arm: {arm}");
        eprintln!("[M] dims: S={s} d_model={dm} d_ff={df} d_head={dh} q_heads={nq} kv_heads={nkv}");
        // (proofs, rows recovered, rows total, ELEMENTS recovered, elements total)
        let mut worst: std::collections::BTreeMap<&str, (usize, usize, usize, usize, usize, &str)> =
            Default::default();
        // An UNRECOVERED site still counts in the denominator — the residual is
        // the number this experiment is about, so a site that stops falling must
        // not also leave the total.
        for st in &sites {
            let e = worst.entry(st.name).or_insert((0, 0, 0, 0, 0, st.family));
            e.2 += st.k;
            e.4 += st.k * st.m;
            if let Some(p) = st.solved_at {
                e.0 = e.0.max(p);
                e.1 += st.k - st.dead;
                e.3 += (st.k - st.dead) * st.m;
            }
        }
        let (mut got_e, mut tot_e) = (0usize, 0usize);
        let mut tally = std::collections::BTreeMap::new();
        for (name, (p, got, tot, ge, te, fam)) in &worst {
            got_e += ge;
            tot_e += te;
            tally.insert(*name, (*ge, *te));
            eprintln!(
                "[M] {name}: {got}/{tot} weight rows ({ge}/{te} elements) recovered BIT-EXACTLY \
                 after {p} honest proof(s)  [from: {fam}]"
            );
        }
        // The unembedding is NOT in `sites` — it is the one linear site the attack
        // cannot reach, and it belongs in the denominator of any "% of checkpoint"
        // claim. See `the_unembedding_is_not_revealed_and_yields_one_scalar_per_proof`.
        let unemb = dm * dims.vocab();
        eprintln!(
            "[M] TOTAL {arm}: {got_e}/{tot_e} layer-weight elements = {:.1}% \
             ({got_e}/{} = {:.1}% counting the unembedding's {unemb})",
            100.0 * got_e as f64 / tot_e as f64,
            tot_e + unemb,
            100.0 * got_e as f64 / (tot_e + unemb) as f64,
        );
        tally
    }

    /// `(recovered, total)` summed over every site.
    fn totals(t: &std::collections::BTreeMap<&'static str, (usize, usize)>) -> (usize, usize) {
        t.values().fold((0, 0), |(a, b), (g, s)| (a + g, b + s))
    }

    // The CONTROL: the plaintext `wide_exp` reveal, i.e. what ships today.
    #[test]
    fn honest_proofs_determine_every_weight_but_the_unembedding_bit_exactly() {
        // BOTH REQUANT DOMAINS, and the shipped default (head) is the second.
        // The tally is IDENTICAL — the head domain does not remove a site, it
        // moves `Wo`'s output side from `requant.z` to the residual stream.
        for head_dom in [false, true] {
            let t = crate::resident::model::faithful_inference::head_domain_force::with(head_dom, || {
                extract(false, false, false)
            });
            assert_eq!(
                totals(&t),
                (180, 192),
                "head_dom = {head_dom}: the baseline this branch measures against"
            );
            for w in ["Wq", "Wk", "Wv", "Wo"] {
                assert_eq!(t[w].0, t[w].1, "head_dom = {head_dom}: {w} falls ENTIRELY");
            }
        }
    }

    // =======================================================================
    // THE TREATMENT — `ZKML_COMMITTED_WIDE_EXP=1`.
    //
    // The flag removes the `172·S²` wide-exp residual, 47.6 % of the reveal
    // bytes, at 9.59x prove (`logs/runB/`, L=8 seq 4096). The question this
    // answers is whether the 3 023 MiB/layer of cast, requant and `s_max` that
    // STILL ship in the clear are enough on their own.
    //
    // They are. Six of the seven sites never read the wide-exp channel at all,
    // and the seventh's operand `exp` is a public function of the `q` and `k`
    // cast reveals the flag does not touch. Same prompts, same checkpoint, same
    // assertion — bit-equality against the true weights.
    // =======================================================================
    #[test]
    fn the_committed_wide_exp_residue_still_determines_every_weight() {
        for head_dom in [false, true] {
            let t = crate::resident::model::faithful_inference::head_domain_force::with(head_dom, || {
                extract(true, false, false)
            });
            assert_eq!(
                totals(&t),
                (180, 192),
                "head_dom = {head_dom}: the wide-exp arm changes extraction by NOTHING"
            );
        }
    }

    // =======================================================================
    // ISSUE #37 — THE CAST ARM. `ZKML_COMMITTED_CAST=1` with the SIZE gate
    // lowered to admit the `2^18` RoPE/V sites.
    //
    // THE PROVENANCE, legible in `extract` without running anything:
    //
    //   Wq  <- A = n1_op,  Y = un_rope(wide_of(heads[h].q_cast))   <- q_roped
    //   Wk  <- A = n1_op,  Y = un_rope(wide_of(kv[g].k_cast))      <- k_roped
    //   Wv  <- A = n1_op,  Y = wide_of(kv[g].v_cast)               <- v_pre
    //   Wo  <- A = exp · targets_of(kv[g].v_cast)                  <- v_pre    [`U` domain]
    //   Wo  <- A = requant_quotient(z, denom),  Y = x2_wide - x    <- requant + bf16
    //                                                                 [HEAD domain, DEFAULT]
    //
    // **The `Wo` row is the one the cast family does not reach under the shipped
    // default.** In the head domain neither of its two sides is a cast reveal, so
    // this arm leaves `Wo` at its control value — see
    // [`WO_UNDER_THE_HEAD_DOMAIN`].
    //
    // The correspondence the issue asks about is REAL, and it reaches one site
    // further than the issue predicted: `Wo`'s operand needs `V`, which is
    // `v_pre`'s reveal. The A side is untouched and deliberately so — `n1_op` is
    // reconstructed from the layer input rather than read, so nothing here is
    // credited to `n1_wide`'s own commitment.
    //
    // WHAT ACTUALLY SWITCHES AT THIS FIXTURE is `q_roped` and `k_roped` only:
    // `v_pre_frac = 7` is below `COMMITTED_CAST_FRAC_MIN = 10`, so Design L
    // declines that site for a COMPLETENESS reason the census does not list. So
    // this measurement is a LOWER BOUND on the defence.
    //
    // WHAT MUST STILL FALL is the load-bearing half. An attack that fails
    // because it was mis-wired looks exactly like an attack that fails because
    // the defence works, so every site this arm does not reach is asserted to
    // recover at its CONTROL value, element for element.
    // =======================================================================
    #[test]
    fn committing_the_rope_cast_sites_stops_wq_and_wk() {
        for head_dom in [false, true] {
        let t = crate::resident::model::faithful_inference::head_domain_force::with(head_dom, || {
            extract(false, true, false)
        });

        // THE GAIN — the first measured one in this module.
        assert_eq!(t["Wq"].0, 0, "Wq no longer falls: q_roped is committed");
        assert_eq!(t["Wk"].0, 0, "Wk no longer falls: k_roped is committed");

        // THE MIS-WIRING GUARD. These are the control's own numbers.
        assert_eq!(t["Wgate"], (32, 32), "Wgate still falls — the harness is alive");
        assert_eq!(t["Wup"], (24, 32), "Wup still falls");
        assert_eq!(t["Wdown"], (28, 32), "Wdown still falls");
        // …and so do the two sites `v_pre` feeds, because `v_pre` did not switch.
        assert_eq!(t["Wv"], (16, 16), "Wv still falls: its reveal is `v_pre`, still on the wire");
        assert_eq!(t["Wo"], (32, 32), "Wo still falls: `av = exp·V` and V is still on the wire");

        // THE RESIDUAL, which is the number that decides whether this is privacy.
        // 132/192 is 68.8%. It is a 25-point gain and it is NOT privacy.
        assert_eq!(totals(&t), (132, 192), "head_dom = {head_dom}: 180/192 -> 132/192");
        }
    }

    // =======================================================================
    // THE TWO FAMILIES COMPOSE — IN THE `U` DOMAIN ONLY.
    //
    // "The committed wide-exp arm buys zero privacy" is true ALONE (arm B is
    // 180/192, identical to the control). It is FALSE once the cast arm is on —
    // in the `U` domain, where `Wo`'s operand is `av = exp·V`:
    //
    //   * the cast arm alone removes `V` but leaves `exp` on the wire, and the
    //     attacker still has `exp` -> `Wo` falls from `num = av·Wo`… except at
    //     THIS fixture `V` survives too, so `Wo` falls outright;
    //   * the wide-exp arm alone removes `exp` from the wire but leaves the
    //     `q`/`k` casts, from which `exp_from_qk` RECOMPUTES it exactly;
    //   * together, `exp` is neither on the wire nor recomputable, and `Wo`
    //     stops falling.
    //
    // **AND THE HEAD-DOMAIN DEFAULT DELETES THAT INTERACTION** (red team,
    // 2026-09-17). `Wo`'s operand is no longer `av = exp·V` — it is the requant
    // QUOTIENT, and its output side is the residual stream. Neither committed
    // family is in either side, so the pair that used to buy 32 elements buys
    // ZERO, and the arm lands at 132/192 instead of 100/192. The only privacy
    // value the committed wide-exp arm was ever measured to have in this module
    // was that interaction, and on the shipped default it is gone.
    // =======================================================================
    fn check_committing_both_families(head_dom: bool) {
        let t = crate::resident::model::faithful_inference::head_domain_force::with(head_dom, || {
            extract(true, true, false)
        });
        assert_eq!(t["Wq"].0, 0, "head_dom = {head_dom}: Wq: q_roped committed");
        assert_eq!(t["Wk"].0, 0, "head_dom = {head_dom}: Wk: k_roped committed");
        if head_dom {
            // **THE HEAD DOMAIN BREAKS THE INTERACTION.** `Wo`'s operand is
            // no longer `exp·V`, so neither committed family is in its
            // channel: the operand is the requant QUOTIENT (`z` and the
            // public denominator) and the output side is the RESIDUAL
            // STREAM (`x2_wide − x`). Both survive both flags, so the 32
            // elements the pair used to buy are bought by NEITHER.
            assert_eq!(t["Wo"], (32, 32), "the head domain: Wo falls anyway");
            assert_eq!(totals(&t), (132, 192), "head domain: 180/192 -> 132/192 only");
        } else {
            assert_eq!(t["Wo"].0, 0, "Wo: `exp` is neither revealed nor recomputable");
            assert_eq!(totals(&t), (100, 192), "180/192 -> 100/192 for BOTH families");
        }
        // Still alive, still unreached.
        assert_eq!(t["Wgate"], (32, 32), "the harness is alive");
        assert_eq!(t["Wup"], (24, 32));
        assert_eq!(t["Wdown"], (28, 32));
        assert_eq!(t["Wv"], (16, 16), "Wv survives on `v_pre`, which the frac band declined");
    }

    #[test]
    fn committing_both_families_stops_wo_only_in_the_u_domain() {
        check_committing_both_families(true);
    }

    #[test]
    fn committing_both_families_stops_wo_only_in_the_u_domain_u_domain() {
        check_committing_both_families(false);
    }

    // =======================================================================
    // THE HEAD-DOMAIN DEFAULT'S `Wo` CHANNEL — THE REPLACEMENT FOR THE ONE F1
    // REMOVED.  (Red team, 2026-09-17. See [`WO_UNDER_THE_HEAD_DOMAIN`].)
    //
    // The lever's own doc is right that `Wo` is not in the requant reveal any
    // more. It is in the RESIDUAL STREAM instead, and the residual stream is the
    // one buffer no elimination proposal in this tree touches:
    //
    //   A = concat_h( round_div(z_h, D_h)·2^-avn_frac )     S x (nq·d_head)
    //   Y = wide(x2_cast) - x                               S x d_model
    //   A · stack_h(Wo_h) = Y                               ONE linear site
    //
    // Run at the CIRCUIT shape, where `d_head = 4 < d_model = 32`, so the two
    // domains are genuinely different widths and the result is not an artefact
    // of the default fixture's `d_head == d_model`.
    //
    // THREE ARMS, because a channel with two independent operands has two
    // independent cuts and the gate has to say which ones work:
    //
    //   open (shipped default)          Wo falls, bit-exactly
    //   + ZKML_COMMITTED_REQUANT=1      no operand  -> nothing
    //   + ZKML_COMMITTED_BF16=1         no output   -> nothing
    //
    // The mitigation arms are asserted to be EMPTY at the source (`requant.z`
    // / `x2_cast.cast.revealed`), not merely unsolved, so an arm that failed to
    // engage cannot be read as a defence that worked.
    // =======================================================================
    #[test]
    fn the_head_domain_hands_wo_over_through_the_residual_stream() {
        let dims = circuit_dims();
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let nq = dims.n_q_heads;
        let k = nq * dh;
        let truth = circuit_fx(0).field_weights();
        let stacked: Vec<B> = (0..nq).flat_map(|h| truth[0].wo[h].clone()).collect();

        // `Some(proofs)` when the whole of `Wo` fell bit-exactly; `None` when the
        // arm left one of the two sides off the wire.
        let run = |label: &str, requant_c: bool, bf16_c: bool| -> Option<usize> {
            let _r = zkml_reduction::committed_requant::CommittedRequantOverride::on(requant_c);
            // The bf16 discharge needs the SIZE gate opened as well — same pair
            // `redteam_bf16::bf16_arm_fixture` uses.
            let _oc = bf16_c.then(|| zkml_reduction::cast::CommittedCastOverride::on(0));
            let _ob = zkml_reduction::cast::CommittedBf16Override::on(bf16_c);
            let (mut a, mut y, mut rows) = (Vec::new(), Vec::new(), 0usize);
            for p in 1..=k.div_ceil(s) + 2 {
                let fx = circuit_fx(300 + p as u64);
                let out = prove(&fx);
                let cap = &out.caps[0].attn_cap;
                assert!(
                    cap.avn_frac.is_some(),
                    "{label}: the shipped default must be the HEAD domain"
                );
                let ap = &out.proof.layers[0].attn;

                // THE ARM SWITCHES, both directions, at the SOURCE.
                for h in 0..nq {
                    assert_eq!(
                        ap.heads[h].requant.z.is_empty(),
                        requant_c,
                        "{label}: the requant arm did not switch at head {h}"
                    );
                }
                assert_eq!(
                    ap.x2_cast.cast.revealed.is_empty(),
                    bf16_c,
                    "{label}: the bf16 residual arm did not switch"
                );

                let mut av = vec![B::zero(); s * k];
                let mut have_operand = true;
                for h in 0..nq {
                    let avn = requant_quotient(&ap.heads[h], cap, dims);
                    if avn.is_empty() {
                        have_operand = false;
                        break;
                    }
                    for r in 0..s {
                        av[r * k + h * dh..r * k + (h + 1) * dh]
                            .copy_from_slice(&avn[r * dh..(r + 1) * dh]);
                    }
                }
                let out_y = attn_out_of(ap, cap, &fx.x0);
                if !have_operand || out_y.is_empty() {
                    return None;
                }

                // The pair must genuinely be the pair the model computed. If this
                // fails the extraction is wrong and no rank would save it.
                assert_eq!(
                    gemm(&av, &stacked, s, k, dm),
                    out_y,
                    "{label}: (A, Y) is not `concat(av_norm)·stack(Wo) = x2_wide - x`"
                );
                a.extend_from_slice(&av);
                y.extend_from_slice(&out_y);
                rows += s;
                if let Some(w) = solve_exact(&a, &y, rows, k, dm) {
                    assert_eq!(w, stacked, "{label}: solved but WRONG — the attack is not sound");
                    return Some(p);
                }
            }
            panic!("{label}: both sides are on the wire but the system never determined Wo");
        };

        let open = run("open", false, false).expect("the shipped default must hand `Wo` over");
        eprintln!(
            "[WO-HEAD] open profile, HEAD domain, S={s} d_model={dm} d_head={dh} heads={nq}: \
             the whole of Wo ({k}x{dm} = {} elements) recovered BIT-EXACTLY from {open} honest \
             proof(s), from `requant.z` + the public denominator + the bf16 residual reveal. \
             `Wo` is NOT out of the channel — it changed channel.",
            k * dm
        );
        assert!(open <= k.div_ceil(s) + 1, "one proof gives S equations against nq·d_head unknowns");

        // THE TWO CUTS. Either operand alone closes it — and each is a real cost
        // in a bucket the headline excludes, which is the point of naming both.
        assert_eq!(
            run("committed-requant", true, false),
            None,
            "committing the requant must leave no `av_norm` operand"
        );
        assert_eq!(
            run("committed-bf16", false, true),
            None,
            "committing the bf16 residual must leave no `attn` output"
        );
        eprintln!(
            "[WO-HEAD] ZKML_COMMITTED_REQUANT=1 (no operand) and ZKML_COMMITTED_BF16=1 \
             (no output) each close it on their own. ZKML_COMMITTED_WIDE_EXP and \
             ZKML_COMMITTED_CAST close NEITHER side — see \
             `committing_both_families_stops_wo_only_in_the_u_domain`."
        );
    }

    // =======================================================================
    // ISSUE #42 — THE THIRD FAMILY. `ZKML_COMMITTED_REQUANT=1`, WIRED.
    //
    // #15 built the committed requant's prover and verifier and left them
    // reachable only from `examples/creq_ab.rs`. This branch wires the flag at
    // the two production call sites, so `HeadProof::requant.z` — one field
    // element per element of `S x d_model` per head, the largest plaintext
    // activation channel the attention half has — can be removed.
    //
    // ON THE WIRE since `wire::VERSION` 16 (`HeadProof::requant_c`); the
    // out-of-process twin is `tests/out_of_process_verify.rs`. This gate reads
    // `prove`'s `out.verified`, the IN-PROCESS verification, because its subject
    // is the A/B on `z`, not the codec.
    // =======================================================================
    /// **THE WIRING GATE.** Both arms produce an honest VERIFYING whole-model
    /// proof, they are one flag apart on the same computation, and `z` is gone.
    #[test]
    fn wiring_the_committed_requant_empties_z_and_still_verifies() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        let fx = fx_with_prompt(3);
        let run = |on: bool| {
            let _a = zkml_reduction::committed_requant::CommittedRequantOverride::on(on);
            prove(&fx)
        };
        let ctrl = run(false);
        let tre = run(true);
        assert_eq!(ctrl.logits_value, tre.logits_value, "same computation");

        let (c, t) = (&ctrl.proof.layers[0].attn, &tre.proof.layers[0].attn);
        let mut removed = 0usize;
        for (h, (hc, ht)) in c.heads.iter().zip(&t.heads).enumerate() {
            // BOTH DIRECTIONS, per head. A treatment run that silently fell back
            // to the reveal looks exactly like one whose defence worked.
            assert!(!hc.requant.z.is_empty(), "head {h}: the control must reveal z");
            assert!(hc.requant_c.is_none(), "head {h}: the control carries no committed proof");
            assert!(ht.requant.z.is_empty(), "head {h}: the committed arm must not reveal z");
            assert!(ht.requant_c.is_some(), "head {h}: the committed arm must carry one");
            removed += hc.requant.z.len();
        }
        eprintln!(
            "[M] committed requant WIRED: {removed} field elements of `requant.z` per proof \
             removed from the wire, at {} heads",
            c.heads.len()
        );
        assert!(removed > 0, "the control must have had something to remove");
    }

    // =======================================================================
    // THE COMPLETE CONFIGURATION — every family the tree can commit, at once.
    //
    //   wide_exp      committed   (ZKML_COMMITTED_WIDE_EXP)
    //   cast          committed   at all FOUR fp8 attention sites, `v_pre`
    //                             included — see `fine_fx`
    //   requant       committed   (ZKML_COMMITTED_REQUANT, wired by this branch)
    //
    // What is left in the clear in the attention half after that: `s_max` and
    // `denom`, `O(S)` exact scalars per head per block, and nothing else. The
    // MLP half is untouched by all three flags and is the whole residual.
    // =======================================================================

    /// **THE CONTROL AT `fine_fx`.** The complete arm below is only worth
    /// reading against an attack that still works at the same fixture — the
    /// shape trap #41 §1 records, from the other direction. Pinned per site.
    #[test]
    fn the_finer_fixture_control_still_determines_every_attention_weight() {
        for head_dom in [false, true] {
        let t = crate::resident::model::faithful_inference::head_domain_force::with(head_dom, || {
            extract_at(&fine_fx, false, false, false)
        });
        for w in ["Wq", "Wk", "Wv", "Wo"] {
            assert_eq!(t[w].0, t[w].1, "{w} must fall ENTIRELY on the shipping arm");
        }
        // 188, not #32's 180: the finer embedding grid saturates fewer SiLU
        // outputs to zero, so `Wup` reaches 28 rows instead of 24 and `Wdown` 8
        // instead of 7. The control at this fixture is STRONGER than the
        // published one, which is the direction that makes the treatment below
        // worth reading.
        assert_eq!(totals(&t), (188, 192), "head_dom = {head_dom}: the finer control is 188/192");
        }
    }

    /// **THE COMPLETE ARM.** Everything the tree can commit, committed.
    ///
    /// `Wv` is the site the finer fixture buys: at `fx_with_prompt` it survives
    /// on `v_pre`'s reveal (#41 §8.3's caveat, which made the 100/192 arm an
    /// upper bound on the defence); here `v_pre_frac = 11` clears the band, the
    /// site commits, and `Wv` stops falling with the other three.
    ///
    /// What does NOT move is the MLP half, and that is the finding: all three
    /// committed families live in the attention half, so the residual is exactly
    /// `Wgate + Wup + Wdown` — recovered from the MLP's own cast reveals and its
    /// LogUp statement table, which no flag in this tree touches.
    #[test]
    fn the_complete_commitment_arm_leaves_only_the_mlp() {
        let t = extract_at(&fine_fx, true, true, true);
        for w in ["Wq", "Wk", "Wv", "Wo"] {
            assert_eq!(t[w].0, 0, "{w} must not fall in the complete arm");
        }
        // The harness is alive, and these three are the residual.
        assert_eq!(t["Wgate"], (32, 32), "Wgate still falls — the MLP half is untouched");
        assert_eq!(t["Wup"], (28, 32), "Wup still falls");
        assert_eq!(t["Wdown"], (32, 32), "Wdown still falls");
        // 92 = 32 + 28 + 32, i.e. Wgate + Wup + Wdown and nothing else. The
        // ATTENTION half is 0/96 — every one of its four weight matrices, for
        // the first time in this module.
        assert_eq!(totals(&t), (92, 192), "control 188/192 -> complete arm 92/192");
    }

    /// **COMMITTING `v_pre` IS NOT ARITHMETIC-NEUTRAL**, so #41 §5b's discipline
    /// ("every two-arm test asserts `ctrl.logits_value == treatment.logits_value`")
    /// is FALSE across this particular arm.
    ///
    /// The mechanism is the exponent ledger, not the argument: with the site
    /// committed there is no reveal for `revealed_frac` to read, so both sides
    /// take the format constant `committed_alphabet_frac() = 9` instead of the
    /// buffer's own grid (`resident::model::faithful_inference::ledger_operand_frac`).
    /// That is an EXACT over-declaration — the same real number with a wider
    /// mantissa — and `attn_frac` is derived from it, so the STATEMENT moves
    /// (11 -> 13 here) while the MODEL does not: the logits come out
    /// bit-identical. Both are asserted.
    ///
    /// The second half is the methodological one. `logits_value` is NOT equal
    /// across these two arms even though the logits are, because it is an
    /// evaluation at a Fiat-Shamir point and the transcripts differ. #41 §5b's
    /// two-arm discipline is stated in `logits_value`; this measures that the
    /// check can fail on bit-identical models — and, by the same token, is not
    /// evidence of sameness when it passes.
    #[test]
    fn committing_v_pre_moves_attn_frac_but_not_the_model() {
        // NOT a requant-domain question — the subject is the exponent LEDGER's
        // format constant, which both domains read the same way (`vf` feeds
        // `u_frac` feeds `attn_frac` feeds `avn_frac`). Run on both anyway, so
        // that a domain which stopped moving `attn_frac` is a visible change.
        for head_dom in [false, true] {
        let _u = crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
        let fx = fine_fx(7);
        let ctrl = prove(&fx);
        let tre = {
            let _c = zkml_reduction::cast::CommittedCastOverride::on(4);
            prove(&fx)
        };
        let (cf, tf) = (ctrl.caps[0].attn_cap.v_pre_frac, tre.caps[0].attn_cap.v_pre_frac);
        assert_eq!(cf, tf, "the cast SITE's own frac does not move — only what the ledger reads");
        assert!(cf >= zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN, "v_pre must be in band: {cf}");
        assert!(
            !ctrl.proof.layers[0].attn.kv[0].v_cast.cast.revealed.is_empty(),
            "the control must REVEAL V"
        );
        assert!(
            tre.proof.layers[0].attn.kv[0].v_cast.cast.revealed.is_empty(),
            "the treatment must COMMIT V"
        );

        let (ca, ta) = (ctrl.caps[0].attn_cap.attn_frac, tre.caps[0].attn_cap.attn_frac);
        eprintln!(
            "[V-ARITH] v_pre_frac={cf} (in band); attn_frac {ca} -> {ta}; logits bit-equal: {}; \
             logits_value equal: {}",
            ctrl.logits == tre.logits,
            ctrl.logits_value == tre.logits_value
        );
        // THE LEDGER MOVES…
        assert_ne!(ca, ta, "committing v_pre must move attn_frac through the ledger");
        // …AND WHETHER THE MODEL MOVES WITH IT IS THE REQUANT DOMAIN'S BUSINESS.
        // This is the one claim in the module that the head-domain re-derivation
        // OVERTURNED rather than reproduced (red team, 2026-09-17), so it is
        // asserted in both directions instead of being softened to "may differ".
        //
        // `U` DOMAIN: the division happens AFTER the `Wo` projection, at
        // `S × d_model`, and at this fixture the over-declaration's finer output
        // grid rounds to the same values — the logits are BIT-IDENTICAL. That is
        // the completeness property the `ledger_operand_frac` fix rests on.
        //
        // HEAD DOMAIN (shipped default since F1): the division happens BEFORE
        // `Wo`, at `S × d_head`, and it does NOT wash out — `attn_frac` 15 -> 17
        // here and the logits differ. The over-declaration is still EXACT (the
        // same real number with a wider mantissa); what moved is the grid the
        // requant ROUNDS TO, and under F1 that rounding is upstream of a GEMM
        // instead of downstream of one. So `ZKML_COMMITTED_CAST` is a
        // MODEL-ARITHMETIC change on the shipped default and was not one before.
        // A rider on F1 that the `U`-domain gate could not express.
        if head_dom {
            assert_ne!(
                ctrl.logits, tre.logits,
                "head domain: committing v_pre is NOT arithmetic-neutral — if this starts \
                 holding, the F1 rider above is stale and should be deleted, not silenced"
            );
        } else {
            assert_eq!(ctrl.logits, tre.logits, "the over-declaration must be arithmetic-neutral");
        }
        // …but `logits_value` is an evaluation at a Fiat–Shamir point, so it is
        // NOT a substitute for comparing the logits. #41 §5b's two-arm discipline
        // uses `logits_value`; where the two arms' transcripts differ that check
        // can fail on identical models, which is what it did at the circuit shape
        // and why `committing_the_requant_closes_the_ov_row_channel` compares the
        // two arms that really are one flag apart instead.
        }
    }

    /// **THE `v_pre` SITE IS WHAT SEPARATES 100 FROM 84**, isolated: the same
    /// fixture, the same three flags, one frac apart. If this ever stops holding
    /// the two numbers above stop being attributable.
    #[test]
    fn the_v_pre_frac_band_is_the_only_thing_between_100_and_84() {
        let coarse = extract_at(&fx_with_prompt, true, true, true);
        assert_eq!(coarse["Wv"], (16, 16), "at v_pre_frac = 7 the site declines and Wv falls");
        assert_eq!(totals(&coarse), (100, 192), "#41's fully-eliminated arm, requant included");
    }

    // =======================================================================
    // THE MITIGATION QUESTION — is hiding ONE SIDE of each linear site enough?
    //
    // The activation graph is a CHAIN, so a "hide one operand per site" scheme is
    // a vertex cover, and the cheap cover is the INPUT side (`n1_op` alone covers
    // Wq, Wk AND Wv). This test shows that cover is WORTHLESS on its own: the
    // projection operand is a PUBLIC function of the residual stream, which the
    // `x2`/`x3` casts reveal anyway. Suppress every operand-side reveal in the
    // attention half and the attacker RECONSTRUCTS it —
    //
    //     n1_op = fp8( x · r )  at the public `n1_frac`,
    //
    // with `x` = the verifier's own prompt at layer 0 and the previous layer's
    // `x3` cast reveal at every layer after. Same for the MLP's `normed_op`.
    //
    // Consequence: any one-side scheme must cut the RESIDUAL STREAM, not the
    // operand buffers — and the residual stream is the input side of nothing, so
    // the cover collapses back to "hide essentially everything".
    // =======================================================================
    #[test]
    fn the_projection_operand_is_redundant_with_the_residual_stream_reveal() {
        let fx = fx_with_prompt(5).with_layers(3);
        let out = prove(&fx);
        let (s, dm) = (fx.dims.s(), fx.dims.dm());
        let l_last = fx.dims.n_layers - 1;

        for l in 0..fx.dims.n_layers {
            // The layer INPUT `x`, taken WITHOUT any operand-side reveal.
            // Layer order in the proof is model order; each layer's `x` is the
            // previous layer's `x3` (its bf16 cast TARGETS), and layer 0's is the
            // prompt the VERIFIER chose.
            let x: Vec<B> = if l == 0 {
                fx.x0.clone()
            } else {
                targets_of(&layer_of(&out, l - 1, fx.dims.n_layers).mlp.x3_cast.cast.revealed)
            };
            assert_eq!(x.len(), s * dm);

            // n1 = diag(r)·x with r PUBLIC (proof payload since BREAK3 §2.7),
            // then the fp8 cast at the PUBLIC `n1_frac` — the production quantiser.
            let r = &out.proof.attn_r[l];
            let n1_frac = out.caps[l].attn_cap.n1_frac;
            let n1_wide: Vec<B> = (0..s * dm).map(|i| x[i] * r[i / dm]).collect();
            let derived: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&n1_wide, n1_frac);

            let attn = &layer_of(&out, l, fx.dims.n_layers).attn;
            let revealed: Vec<Fp8> =
                attn.n1_cast.cast.revealed.iter().map(|(_, _, q)| *q).collect();
            assert_eq!(
                derived, revealed,
                "layer {l}: n1_op is DERIVABLE from the residual stream — hiding \
                 the n1 cast reveal protects nothing"
            );
            // …and the wide side too, so the finer pre-cast value is not hidden
            // either.
            let revealed_wide = wide_of(&attn.n1_cast.cast.revealed, n1_frac);
            assert_eq!(revealed_wide, n1_wide, "layer {l}: n1_wide is derivable too");

            // AND IT RUNS BACKWARDS. `r` is public and nonzero, so the layer INPUT
            // falls out of the reveal by division. At layer 0 that input is the
            // EMBEDDING of the prompt — S exact rows of the embedding matrix per
            // proof. On a TIED-EMBEDDING checkpoint (Llama-3.2-1B is one) the
            // embedding IS the unembedding, so the one site the linear attack
            // cannot reach is reachable this way instead, at ceil(vocab/S) proofs
            // over distinct tokens.
            let x_back: Vec<B> =
                (0..s * dm).map(|i| revealed_wide[i] * r[i / dm].inverse().unwrap()).collect();
            assert_eq!(x_back, x, "layer {l}: the layer INPUT inverts out of the reveal");

            // The MLP's operand is the same story one row-scale further on:
            // xc = bf16(x2) and normed = xc · mlp_rf, both public maps.
            let mlp = &layer_of(&out, l, fx.dims.n_layers).mlp.mlp;
            if let Some(nc) = &mlp.normed_cast {
                let xc = targets_of(&mlp.cast.cast.revealed);
                let rf = &out.proof.mlp_rf[l];
                // …times the input edge's PUBLIC per-tensor operand scale
                // `2^(normed_frac - normed_op_frac)`, exactly as
                // `cast_reduce_scaled` states it. Both fracs are proof fields the
                // verifier validates by EQUALITY against the exponent ledger.
                let sc = crate::wide::pow2::<B>(
                    mlp.normed_frac as i32 - mlp.normed_op_frac as i32,
                );
                let normed: Vec<B> = (0..s * dm).map(|i| xc[i] * rf[i / dm] * sc).collect();
                let derived: Vec<Fp8> =
                    crate::cast::cast_values::<B, Fp8>(&normed, mlp.normed_op_frac);
                let revealed: Vec<Fp8> = nc.cast.revealed.iter().map(|(_, _, q)| *q).collect();
                assert_eq!(
                    derived, revealed,
                    "layer {l}: normed_op is DERIVABLE from the xc cast reveal"
                );
            }
        }
        let _ = l_last;
    }

    // #######################################################################
    // ISSUE #41 — THE TWO CHANNELS PR #40 NAMED AND NOBODY IMPLEMENTED.
    //
    //   1. `Wv·Wo` is linearly solvable AS A PRODUCT even with both factors
    //      hidden.
    //   2. the `exp` reveal bounds `Wq·Wkᵀ`.
    //
    // Both are CIRCUIT channels — they are about the composite the model's
    // function actually depends on, not about the factor matrices. Everything
    // below runs against the FULLY ELIMINATED attention half, and where the
    // tree cannot yet build that defence the attack simply REFUSES TO READ the
    // reveal in question, which is strictly stronger than the flag.
    // #######################################################################

    /// The fixture for the two circuit channels, at a shape where
    /// `d_head < d_model` and `d_head < S`.
    ///
    /// **The default `sound_fx_inputs` has `S == d_model == d_head == 4`, at
    /// which BOTH channels are structurally invisible.** Both are rank
    /// arguments — "the `S × d_model` matrix `V·Wo` has rank at most `d_head`"
    /// says nothing when `d_head` is already `min(S, d_model)`, and "the
    /// `S × S` score matrix has rank at most `d_head`" says nothing when
    /// `d_head == S`. That is exactly the small-shape inversion the brief warns
    /// about, in the direction that would have produced the CONVENIENT answer:
    /// at the default fixture both channels measure as closed, and they are not.
    ///
    /// `S = 32`, `d_model = 32`, `d_head = 4` gives `S/d_head = d_model/d_head
    /// = 8`. The reference shape is `S/d_head = 64`, `d_model/d_head = 32`
    /// (`reference-configuration`: seq 4096, Llama-3.2-1B), i.e. the same
    /// direction, further along — see the shape-dependence section of
    /// `docs/findings/circuit-channels.md`.
    ///
    /// `d_head` must stay a power of FOUR (`stark::layer_ext` needs an exact
    /// `1/√d` — `resident/model/sound/tests.rs:264`), so `n_dim_vars` moves in twos
    /// and `4` is the smallest head width available.
    fn circuit_dims() -> crate::resident::model::faithful_inference::InferenceDims {
        crate::resident::model::faithful_inference::InferenceDims {
            n_layers: 1,
            n_s_vars: 5,     // S = 32
            n_model_vars: 5, // d_model = 32 = n_q_heads * d_head
            n_ff_vars: 4,    // d_ff = 16
            n_dim_vars: 2,   // d_head = 4
            n_q_heads: 8,
            n_kv_heads: 2,   // GQA group = 4
            n_vocab_vars: 5, // vocab = 32 >= S
        }
    }

    fn circuit_fx(seed: u64) -> SoundFxInputs {
        crate::resident::model::sound::tests::sound_fx_inputs_at(circuit_dims())
            .with_random_weights(0xA57E_C0DE)
            .with_prompt(seed)
    }

    /// [`circuit_fx`] on the `2^-5` embedding grid, so `v_pre_frac` clears Design
    /// L's band and the FOURTH fp8 attention cast site can take the committed
    /// arm. Same reasoning as [`fine_fx`], at the circuit shape.
    fn fine_circuit_fx(seed: u64) -> SoundFxInputs {
        crate::resident::model::sound::tests::sound_fx_inputs_at(circuit_dims())
            .with_random_weights(0xA57E_C0DE)
            .with_prompt_ulp(seed, 5)
    }

    /// [`eliminated`] plus the third family — the COMPLETE configuration.
    fn complete() -> (
        crate::committed_wide_exp::CommittedWideExpOverride,
        zkml_reduction::cast::CommittedCastOverride,
        zkml_reduction::committed_requant::CommittedRequantOverride,
    ) {
        let (w, c) = eliminated(true);
        (w, c, zkml_reduction::committed_requant::CommittedRequantOverride::on(true))
    }

    /// Both arms of the attention-half elimination, as one thread-local scope.
    /// `wide_exp` selects `ZKML_COMMITTED_WIDE_EXP`; the cast override is the
    /// issue-#37 arm with the size gate lowered to admit every fp8 cast here.
    fn eliminated(
        wide_exp: bool,
    ) -> (
        crate::committed_wide_exp::CommittedWideExpOverride,
        zkml_reduction::cast::CommittedCastOverride,
    ) {
        (
            crate::committed_wide_exp::CommittedWideExpOverride::on(wide_exp),
            zkml_reduction::cast::CommittedCastOverride::on(4),
        )
    }

    /// The shared projection operand, reconstructed from the layer input and the
    /// public row scale — never read off the wire. Same derivation as
    /// `the_projection_operand_is_redundant_with_the_residual_stream_reveal`,
    /// which pins it against the reveal at every layer.
    fn n1_operand(fx: &SoundFxInputs, out: &ModelSoundOutcome) -> Vec<B> {
        let (s, dm) = (fx.dims.s(), fx.dims.dm());
        let r = &out.proof.attn_r[0];
        let frac = out.caps[0].attn_cap.n1_frac;
        let wide: Vec<B> = (0..s * dm).map(|i| fx.x0[i] * r[i / dm]).collect();
        crate::cast::cast_values::<B, Fp8>(&wide, frac).iter().map(|v| v.to_field::<B>()).collect()
    }

    /// The per-head attention numerator the requant reveal publishes:
    /// `z = 2^attn_frac · (exp · V) · Wo`, as INTEGERS.
    ///
    /// The existing attack divides by `2^attn_frac` in the field. That is fine
    /// for an exact solve and useless for an approximate one — a field division
    /// takes a small dyadic to an arbitrary field element, so nothing downstream
    /// can be lifted back to a real. Everything here keeps `z` as it ships.
    fn requant_z(hp: &crate::resident::attn::sound::HeadProof) -> Vec<B> {
        hp.requant.z.clone()
    }

    // -----------------------------------------------------------------------
    // LEAVING THE FIELD. The exact attacks stay in Goldilocks; the PRECISION
    // questions ("at what precision", "in bits per element") cannot be asked
    // there, because a linear solve over a finite field is exact-or-garbage and
    // has no notion of "close". An adversary who wants an approximate circuit
    // works over the reals, so these three helpers do too.
    // -----------------------------------------------------------------------

    /// A field element that encodes an exact dyadic, as a real.
    fn real_at(v: B, frac: u32) -> f64 {
        let (neg, mag) = crate::wide::decompose_exact_dyadic::<B>(v, frac, 62)
            .expect("value is an exact dyadic at the declared frac");
        let x = mag as f64 * f64::exp2(-(frac as f64));
        if neg { -x } else { x }
    }

    /// Ordinary least squares `min ‖A·X − Y‖_F` by normal equations, `A` is
    /// `n×k`, `Y` is `n×m`, result `k×m`. Gaussian elimination with partial
    /// pivoting on `AᵀA`.
    ///
    /// ponytail: normal equations, not QR — `k ≤ d_model = 32` here and the
    /// systems are far from ill-conditioned (`n1` is a fresh pseudo-random fp8
    /// tensor per prompt). Swap in a QR if a shape ever makes `κ(AᵀA)` bite.
    fn lstsq(a: &[f64], y: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
        assert_eq!(a.len(), n * k);
        assert_eq!(y.len(), n * m);
        let w = k + m;
        let mut t = vec![0f64; k * w];
        for i in 0..k {
            for j in 0..k {
                t[i * w + j] = (0..n).map(|r| a[r * k + i] * a[r * k + j]).sum();
            }
            for j in 0..m {
                t[i * w + k + j] = (0..n).map(|r| a[r * k + i] * y[r * m + j]).sum();
            }
        }
        for c in 0..k {
            let p = (c..k).max_by(|&x, &z| {
                t[x * w + c].abs().partial_cmp(&t[z * w + c].abs()).unwrap()
            });
            let p = p.expect("non-empty");
            assert!(t[p * w + c].abs() > 1e-9, "AᵀA is singular at column {c}: not enough proofs");
            if p != c {
                for j in 0..w {
                    t.swap(p * w + j, c * w + j);
                }
            }
            let inv = 1.0 / t[c * w + c];
            for j in c..w {
                t[c * w + j] *= inv;
            }
            for r in 0..k {
                if r != c && t[r * w + c] != 0.0 {
                    let f = t[r * w + c];
                    for j in c..w {
                        t[r * w + j] -= f * t[c * w + j];
                    }
                }
            }
        }
        (0..k).flat_map(|i| (0..m).map(move |j| (i, j))).map(|(i, j)| t[i * w + k + j]).collect()
    }

    /// How well `x` reproduces `truth`, in BITS: `−log2(‖x − α·truth‖ /
    /// ‖α·truth‖)` at the best scalar `α`.
    ///
    /// `α` is fitted rather than assumed because the attack keeps `z` at its
    /// shipped integer scale and never divides by `2^attn_frac`; the true
    /// product therefore differs from the recovered one by that public power of
    /// two. Both are returned so a wrong exponent shows up as a non-power-of-two
    /// `α` instead of hiding inside the error.
    fn fit_bits(x: &[f64], truth: &[f64]) -> (f64, f64) {
        assert_eq!(x.len(), truth.len());
        let tt: f64 = truth.iter().map(|v| v * v).sum();
        let xt: f64 = x.iter().zip(truth).map(|(a, b)| a * b).sum();
        let alpha = xt / tt;
        let num: f64 = x.iter().zip(truth).map(|(a, b)| (a - alpha * b).powi(2)).sum::<f64>().sqrt();
        let den = (alpha * alpha * tt).sqrt();
        (alpha, -(num / den).log2())
    }

    /// **THE RAW `Q·Kᵀ` SCORE MATRIX, RECONSTRUCTED FROM THE `exp` REVEAL.**
    ///
    /// This is channel 2's whole mechanism, and it is not a bound: the reveal
    /// transports `(s_max, rho)` where `rho` is the EXACT integer delta
    /// (`wide_exp::score_deltas`, `zkml-reduction/src/wide_exp.rs:461` —
    /// `delta = max_int − score_int`, no rounding), so
    ///
    ///   scaled = s_max − rho·2^−frac           (the prover's own `sc_pub`,
    ///                                           `src/stark/wide_exp_ext.rs:385-395`)
    ///   scores = (scaled − mask) · c_scale⁻¹   (`affine_resident`,
    ///                                           `resident/model/faithful_inference.rs:905`)
    ///
    /// recovers the scores EXACTLY, at every position of the causal cover —
    /// including the ABOVE-DIAGONAL positions inside a cover block, whose `exp`
    /// is zero and which therefore contribute nothing to the model's output but
    /// whose score still travels in `rho`.
    ///
    /// Returns `(scores, covered)`; `covered[i]` is false at the positions
    /// `causal_blocks` skips, where there is no `rho` to read.
    fn scores_from_wide_exp(
        per_block: &[crate::stark::wide_exp_ext::WideExpMatrixProofExt],
        cap: &crate::resident::model::faithful_inference::AttnCapture,
        dims: crate::resident::model::faithful_inference::InferenceDims,
    ) -> (Vec<B>, Vec<bool>) {
        let s = dims.s();
        let blocks = crate::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);
        assert_eq!(blocks.len(), per_block.len(), "cover arity");
        let inv = crate::wide::pow2::<B>(-(cap.tables.cfg.frac_bits as i32));
        let off = crate::stark::wide_exp_ext::mask_offset();
        let cinv = cap.c_scale.inverse().expect("c_scale is nonzero");
        let mut out = vec![B::zero(); s * s];
        let mut covered = vec![false; s * s];
        for (&(nrv, ncv, row_lo), pr) in blocks.iter().zip(per_block) {
            let (rows, cols) = (1usize << nrv, 1usize << ncv);
            let bm = crate::resident::attn::sound::block_mask(dims.n_dim_vars, row_lo);
            for r in 0..rows {
                for c in 0..cols {
                    let i = r * cols + c;
                    let mut v =
                        pr.s_max[r] - crate::stark::wide_exp_ext::signed_field(pr.rho[i]) * inv;
                    if crate::stark::wide_exp_ext::is_masked(bm, r, c) {
                        v -= off;
                    }
                    let g = (row_lo + r) * s + c;
                    out[g] = (v - cap.mask[g]) * cinv;
                    covered[g] = true;
                }
            }
        }
        (out, covered)
    }

    // =======================================================================
    // CHANNEL 2 — THE `exp` REVEAL DOES NOT "BOUND" `Q·Kᵀ`. IT PUBLISHES IT.
    //
    // Both `q_roped` and `k_roped` take the committed cast discharge here, so
    // neither operand is on the wire and `Wq`/`Wk` are unrecoverable by the
    // linear attack (measured: `committing_the_rope_cast_sites_stops_wq_and_wk`).
    // The score matrix they multiply out to is nonetheless recovered
    // BIT-EXACTLY from the wide-exp reveal, in ONE proof.
    //
    // THE MIS-WIRING GUARDS, both directions:
    //   * the cast arm is asserted to have switched, per head — `q_cast` and
    //     `k_cast` reveals EMPTY on the treatment arm and FULL on the control;
    //   * the reconstruction is pinned against ground truth taken from the
    //     CONTROL arm at the same prompt, element for element. The two arms are
    //     one flag apart on the same computation, so the fp8 operands are the
    //     same operands — and `logits_value` is asserted equal to prove it.
    // =======================================================================
    #[test]
    fn the_exp_reveal_publishes_the_whole_score_matrix_with_both_casts_committed() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        let fx = circuit_fx(1);
        let dims = fx.dims;
        let (s, dh) = (dims.s(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;

        // GROUND TRUTH: the control arm, where the fp8 operands are on the wire.
        let ctrl = prove(&fx);
        // TREATMENT: both rope casts committed, wide-exp still revealed.
        let (_w, _c) = eliminated(false);
        let tre = prove(&fx);
        assert_eq!(
            ctrl.logits_value, tre.logits_value,
            "the two arms must be the SAME computation one flag apart"
        );

        let cap = &tre.caps[0].attn_cap;
        let (ca, ta) = (&ctrl.proof.layers[0].attn, &tre.proof.layers[0].attn);
        let mut exact = 0usize;
        let mut positions = 0usize;
        for h in 0..nq {
            let g = h / group;
            // THE ARM SWITCH, both directions.
            assert!(
                !ca.heads[h].q_cast.cast.revealed.is_empty()
                    && !ca.kv[g].k_cast.cast.revealed.is_empty(),
                "control: the q/k cast reveals must be PRESENT"
            );
            assert!(
                ta.heads[h].q_cast.cast.revealed.is_empty()
                    && ta.kv[g].k_cast.cast.revealed.is_empty(),
                "treatment: the q/k cast arm did not switch"
            );
            assert!(!ta.heads[h].wide_exp.is_empty(), "wide_exp is the channel under test");

            let q_op = targets_of(&ca.heads[h].q_cast.cast.revealed);
            let k_op = targets_of(&ca.kv[g].k_cast.cast.revealed);
            let truth = gemm(&q_op, &transpose(&k_op, s, dh), s, dh, s);

            let (got, covered) = scores_from_wide_exp(&ta.heads[h].wide_exp, cap, dims);
            for i in 0..s * s {
                if covered[i] {
                    positions += 1;
                    assert_eq!(got[i], truth[i], "head {h}: score {i} is not the score the GEMM ran");
                    exact += 1;
                }
            }
        }
        eprintln!(
            "[C2] S={s} d_head={dh} heads={nq}: {exact}/{positions} covered score positions \
             recovered BIT-EXACTLY from ONE proof, both q/k casts committed"
        );
        assert_eq!(exact, positions);
        // The cover is the whole leak surface. Report it as a fraction of S².
        let frac = positions as f64 / (nq * s * s) as f64;
        eprintln!("[C2] the causal cover is {:.1}% of the S² positions", 100.0 * frac);
        assert!(frac > 0.5, "the cover should dominate; got {frac}");
    }

    /// Solve `A·X = Y` for as many ROWS of `X` as the system determines,
    /// returning `None` for the rest. `A` is `n×k`, `Y` is `n×m`.
    ///
    /// **The whole-matrix [`solve_exact`] is the wrong tool for `exp`.** A
    /// softmax matrix is invertible only when it is SOFT; at this fixture the
    /// random fp8 weights give score spreads wide enough that most keys
    /// underflow, `exp` comes out near-one-hot and MEASURES rank 10 of 32. That
    /// is not a defence — a one-hot row hands over its key's `X` row directly,
    /// which is the EASIEST case, not the hardest. So the attacker takes the
    /// reduced row echelon form and reads off every row of `X` the system pins,
    /// which covers both extremes: a soft `exp` is invertible and everything
    /// falls, a peaked `exp` is rank-deficient and the peaks fall for free.
    fn solve_determined_rows(
        a: &[B],
        y: &[B],
        n: usize,
        k: usize,
        m: usize,
    ) -> Vec<Option<Vec<B>>> {
        assert_eq!(a.len(), n * k);
        assert_eq!(y.len(), n * m);
        let w = k + m;
        let mut t = vec![B::zero(); n * w];
        for r in 0..n {
            t[r * w..r * w + k].copy_from_slice(&a[r * k..r * k + k]);
            t[r * w + k..r * w + w].copy_from_slice(&y[r * m..r * m + m]);
        }
        let mut piv = 0usize;
        let mut pivots: Vec<usize> = Vec::new();
        for c in 0..k {
            let Some(pr) = (piv..n).find(|&r| !t[r * w + c].is_zero()) else { continue };
            if pr != piv {
                for j in 0..w {
                    t.swap(pr * w + j, piv * w + j);
                }
            }
            let inv = t[piv * w + c].inverse().expect("pivot is nonzero");
            for j in c..w {
                t[piv * w + j] *= inv;
            }
            for r in 0..n {
                if r != piv && !t[r * w + c].is_zero() {
                    let f = t[r * w + c];
                    for j in c..w {
                        let v = t[piv * w + j] * f;
                        t[r * w + j] -= v;
                    }
                }
            }
            pivots.push(c);
            piv += 1;
        }
        let mut out = vec![None; k];
        for (pr, &pc) in pivots.iter().enumerate() {
            // Determined exactly when the reduced row is the unit vector e_pc:
            // any surviving free column would make X[pc] depend on an unknown.
            if (0..k).all(|j| j == pc || t[pr * w + j].is_zero()) {
                out[pc] = Some(t[pr * w + k..pr * w + w].to_vec());
            }
        }
        out
    }

    /// `dh × s` transpose of an `s × dh` row-major matrix.
    fn transpose(a: &[B], rows: usize, cols: usize) -> Vec<B> {
        assert_eq!(a.len(), rows * cols);
        (0..cols).flat_map(|c| (0..rows).map(move |r| (r, c))).map(|(r, c)| a[r * cols + c]).collect()
    }

    // =======================================================================
    // CHANNEL 2, PART 2 — WHAT THE SCORE MATRIX PINS, AND THE FLOOR THAT STOPS
    // IT BEING THE WEIGHTS THEMSELVES.
    //
    // `scores = Q·Kᵀ` with `Q`, `K` the `S × d_head` fp8 operands. Two facts,
    // both measured:
    //
    //   (a) `rank(scores) = d_head`, so the `d_head`-dimensional column space
    //       of the hidden `Q` — the head's QUERY SUBSPACE — is recovered
    //       exactly. `Q` and `K` themselves are pinned only up to a common
    //       `GL(d_head)` gauge, which is the SAME gauge the model's own
    //       function is invariant under: `Wq → Wq·T`, `Wk → Wk·T⁻ᵀ` leaves
    //       every score unchanged. There is no sense in which the factors were
    //       ever "the secret" — the product is the whole functional content.
    //
    //   (b) the only thing between the recovered scores and `Wq·Wkᵀ` is the fp8
    //       cast on `q_roped`/`k_roped`. Its width is measured here directly,
    //       from the CONTROL arm's own reveal record (pre-cast wide vs post-cast
    //       target), and it is the precision ceiling on any weight estimate
    //       taken through this channel.
    // =======================================================================
    #[test]
    fn the_score_matrix_pins_the_query_subspace_and_the_fp8_floor_is_the_only_gap() {
        let fx = circuit_fx(2);
        let dims = fx.dims;
        let (s, dh) = (dims.s(), dims.dh());
        let out = prove(&fx);
        let cap = &out.caps[0].attn_cap;
        let attn = &out.proof.layers[0].attn;

        // (a) RANK. Use the largest cover block, which is a full rectangle.
        let blocks = crate::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);
        let &(nrv, ncv, row_lo) = blocks.last().expect("non-empty cover");
        let (br, bc) = (1usize << nrv, 1usize << ncv);
        let (scores, _) = scores_from_wide_exp(&attn.heads[0].wide_exp, cap, dims);
        let block: Vec<B> = (0..br)
            .flat_map(|r| {
                let o = (row_lo + r) * s;
                scores[o..o + bc].iter().copied()
            })
            .collect();
        let rk = rank_of(&block, br, bc);
        eprintln!(
            "[C2] largest cover block is {br}x{bc}; rank = {rk}, d_head = {dh} \
             (so the query subspace is {dh}-dimensional in R^{br} and it is pinned exactly)"
        );
        assert_eq!(rk, dh, "the score block must have exactly rank d_head");
        assert!(rk < br.min(bc), "a rank argument is vacuous unless d_head < min(rows, cols)");

        // (b) THE fp8 FLOOR, measured off the reveal record itself.
        let (mut worst, mut tot, mut n) = (f64::INFINITY, 0f64, 0usize);
        for h in 0..dims.n_q_heads {
            let rec = &attn.heads[h].q_cast.cast.revealed;
            assert!(!rec.is_empty(), "control arm: the q cast reveal must be present");
            let wide = wide_of(rec, cap.rope_out_frac);
            let tgt = targets_of(rec);
            for i in 0..wide.len() {
                let (w, t) = (real_at(wide[i], cap.rope_out_frac), real_at(tgt[i], cap.rope_out_frac));
                if w == 0.0 {
                    continue;
                }
                // Bits of agreement between the pre-cast value and the operand
                // the score channel determines exactly.
                let bits =
                    if w == t { 53.0 } else { -((w - t).abs() / w.abs()).log2() };
                worst = worst.min(bits);
                tot += bits;
                n += 1;
            }
        }
        eprintln!(
            "[C2] fp8 cast floor on q_roped over {n} live elements: mean {:.2} bits, \
             worst {:.2} bits of relative agreement",
            tot / n as f64,
            worst
        );
        // fp8 E4M3 carries 3 explicit mantissa bits, so round-to-nearest gives
        // at least ~4 bits of relative agreement wherever it does not saturate.
        assert!(worst >= 3.0, "the fp8 floor is coarser than E4M3 admits: {worst} bits");
        assert!(n > 0);
    }

    // =======================================================================
    // CHANNEL 1 — `Wv·Wo`, WITH BOTH FACTORS HIDDEN.
    //
    // THE DEFENCE THIS RUNS AGAINST is stronger than anything the tree can
    // currently build: the cast arm is on (so `q_roped`/`k_roped` are
    // committed), AND the attack refuses to read the `v_pre` cast reveal at
    // all. Design L declines `v_pre` on this fixture for a COMPLETENESS reason
    // — `v_pre_frac = 8 < COMMITTED_CAST_FRAC_MIN = 10`
    // (`committed_cast_lean::LeanParams::supported`) — so the flag cannot
    // remove it and the attack removes it by hand. `n1_op` is likewise derived
    // from the layer input, never read.
    //
    // What is left is `requant.z`, which no elimination proposal touches, and
    // the wide-exp reveal. The identity is
    //
    //     z = 2^attn_frac · exp · V · Wo        (`SoftmaxRequantProofExt::z`,
    //                                            `stark/requant_ext.rs:82`)
    //
    // with `exp` known and INVERTIBLE — it is lower-triangular in the causal
    // cover with a nonzero diagonal — so ONE field solve returns `V·Wo`, the
    // head's OV circuit as it actually executed, bit-exactly.
    // =======================================================================
    #[test]
    fn the_ov_circuit_falls_bit_exactly_in_one_proof_with_v_and_the_casts_hidden() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        for head_dom in [false, true] {
        let _u = crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
        let fx = circuit_fx(3);
        let dims = fx.dims;
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;
        let truth = fx.field_weights();

        let ctrl = prove(&fx); // ground truth only
        let (_w, _c) = eliminated(false);
        let tre = prove(&fx);
        assert_eq!(ctrl.logits_value, tre.logits_value, "same computation");

        let cap = &tre.caps[0].attn_cap;
        assert_eq!(cap.avn_frac.is_some(), head_dom, "the requant domain did not switch");
        let (ca, ta) = (&ctrl.proof.layers[0].attn, &tre.proof.layers[0].attn);
        // **THE DOMAIN IS THE WHOLE DIFFERENCE.** `U`: the requant reveal is
        // `z = 2^attn_frac·(exp·V)·Wo` over `S × d_model`, so the solve returns
        // rows of the OV IMAGE `V·Wo`. HEAD (shipped default 2026-09-17): it is
        // `z = 2^avn_frac·(exp·V)` over `S × d_head`, so the SAME solve returns
        // rows of `V` ITSELF — one factor FEWER folded in, i.e. a strictly more
        // useful leak, and `Wo` is recovered separately off the residual stream
        // (`the_head_domain_hands_wo_over_through_the_residual_stream`).
        let (cols, pw) = match cap.avn_frac {
            Some(avn) => (dh, crate::wide::pow2::<B>(avn as i32)),
            None => (dm, crate::wide::pow2::<B>(cap.attn_frac as i32)),
        };
        let (mut rows_total, mut exp_rank) = (0usize, 0usize);

        for h in 0..nq {
            let g = h / group;
            assert!(ta.heads[h].q_cast.cast.revealed.is_empty(), "cast arm did not switch");

            // READ: exp (wide-exp reveal) and z (requant reveal). Nothing else.
            let exp = exp_from_reveal(&ta.heads[h].wide_exp, cap, dims);
            let z = requant_z(&ta.heads[h]);
            assert_eq!(z.len(), s * cols);

            // ONE SOLVE, for whatever rows the exp system pins.
            let ov = solve_determined_rows(&exp, &z, s, s, cols);

            // THE PIN: `V` from the control arm's reveal, which the attack did
            // not read.
            let v = targets_of(&ca.kv[g].v_cast.cast.revealed);
            let want: Vec<B> = match cap.avn_frac {
                Some(_) => v.iter().map(|x| *x * pw).collect(),
                None => gemm(&v, &truth[0].wo[h], s, dh, dm).iter().map(|x| *x * pw).collect(),
            };
            let mut got_rows = 0usize;
            let mut recovered: Vec<B> = Vec::new();
            for (c, row) in ov.iter().enumerate() {
                let Some(row) = row else { continue };
                assert_eq!(
                    &row[..],
                    &want[c * cols..(c + 1) * cols],
                    "head {h} key {c}: the recovered row is not {}[c,:]",
                    if head_dom { "V" } else { "(V·Wo)" }
                );
                recovered.extend_from_slice(row);
                got_rows += 1;
            }
            rows_total += got_rows;
            exp_rank += rank_of(&exp, s, s);

            // THE RANK. In the `U` domain the recovered rows are `d_model` wide
            // but live in a `d_head` subspace, and that subspace IS `rowspace(Wo)`
            // — so the head's WRITE SUBSPACE falls out with the values. In the
            // head domain they are `d_head` wide and FULL rank: there is no
            // subspace left to hide in, which is the same statement with the
            // deficiency removed.
            assert_eq!(
                rank_of(&recovered, got_rows, cols),
                dh,
                "head {h}: the recovered rows should span exactly d_head dimensions"
            );
            if !head_dom {
                let mut stacked = recovered.clone();
                stacked.extend_from_slice(&truth[0].wo[h]);
                assert_eq!(
                    rank_of(&stacked, got_rows + dh, dm),
                    dh,
                    "head {h}: rowspace(recovered) must equal rowspace(Wo)"
                );
            }
        }
        eprintln!(
            "[C1] head_dom={head_dom} S={s} d_model={dm} d_head={dh}, {nq} heads: {rows_total} \
             rows of {} recovered BIT-EXACTLY from ONE proof ({:.1} of {s} per head; mean \
             rank(exp) = {:.1})",
            if head_dom { "V" } else { "V·Wo (and rowspace(Wo) with them)" },
            rows_total as f64 / nq as f64,
            exp_rank as f64 / nq as f64
        );
        assert!(rows_total >= nq * dh, "each head must yield at least d_head independent rows");
        }
    }

    // =======================================================================
    // CHANNEL 1, PART 2 — FROM THE OV IMAGE TO THE OV PRODUCT `Wv·Wo`.
    //
    // `V = fp8(n1·Wv)`, so `V·Wo = n1·(Wv·Wo) + E·Wo` with `E` the fp8 rounding.
    // The `d_model × d_model` product is therefore NOT bit-exact — the cast is
    // in the middle — but it is an ordinary overdetermined regression with
    // `S` fresh rows per proof, and the rounding averages out. This measures
    // the precision and its rate.
    //
    // The field is left here deliberately; see `real_at`'s doc.
    // =======================================================================
    #[test]
    fn the_ov_product_is_recovered_to_the_fp8_floor_and_sharpens_with_proofs() {
        // **ONE DOMAIN, THE SHIPPED ONE.** This gate is 24 committed-cast proofs
        // at the circuit shape and is the most expensive thing in the module; the
        // `U`-domain curve is the PUBLISHED one (`docs/findings/circuit-channels.md`)
        // and the exact-channel gates either side of it
        // (`the_ov_circuit_falls_bit_exactly_in_one_proof_with_v_and_the_casts_hidden`,
        // `the_fully_eliminated_arm_still_hands_over_one_exact_ov_row_per_proof`,
        // `the_circuit_reconstructions_die_under_a_within_row_mutation`) DO run
        // both and are what pins the algebra. Flip the array to re-widen.
        for head_dom in [true] {
        let _u = crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
        let dims = circuit_dims();
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;
        let (h, g) = (0usize, 0usize);
        let truth = circuit_fx(0).field_weights();
        // **THE TARGET IS THE DOMAIN'S.** `U`: `z` folds `Wo` in, so the only
        // thing `S` rows of it can pin is the `d_model × d_model` PRODUCT
        // `Wv·Wo`. HEAD (shipped default): `z` folds nothing in, so the fit is
        // against `Wv` ITSELF, `d_model × d_head` — the product never forms on
        // the wire and the attacker gets the FACTOR instead.
        let (mcols, want): (usize, Vec<f64>) = if head_dom {
            (dh, truth[0].wv[g].iter().map(|v| real_at(*v, 2)).collect())
        } else {
            (
                dm,
                gemm(&truth[0].wv[g], &truth[0].wo[h], dm, dh, dm)
                    .iter()
                    .map(|v| real_at(*v, 2))
                    .collect(),
            )
        };

        let samples: Vec<(Vec<f64>, Vec<f64>, usize, Vec<f64>)> = par_map_isolated(24, |idx| {
            let p = idx + 1;
            let _u =
                crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
            let fx = circuit_fx(100 + p as u64);
            let mut floor_bits = Vec::new();
            let (n1, n1_frac, exp, z) = {
                let (_w, _c) = eliminated(false);
                let out = prove(&fx);
                let cap = &out.caps[0].attn_cap;
                let n1 = n1_operand(&fx, &out);
                let hp = &out.proof.layers[0].attn.heads[h];
                assert!(hp.q_cast.cast.revealed.is_empty(), "cast arm did not switch");
                let exp = exp_from_reveal(&hp.wide_exp, cap, dims);
                // INSTRUMENTATION, not an attack input: the fp8 cast on `V` is
                // the only thing between the (bit-exact) OV image and the
                // product, so its width is the precision CEILING on the
                // regression below. Measured off the same reveal the attack
                // refuses to read.
                let rec = &out.proof.layers[0].attn.kv[g].v_cast.cast.revealed;
                let (vw, vt) = (wide_of(rec, cap.v_pre_frac), targets_of(rec));
                for i in 0..vw.len() {
                    let (w, t) =
                        (real_at(vw[i], cap.v_pre_frac), real_at(vt[i], cap.v_pre_frac));
                    if w == 0.0 {
                        continue;
                    }
                    let bits = if w == t { 53.0 } else { -((w - t).abs() / w.abs()).log2() };
                    floor_bits.push(bits);
                }
                (n1, cap.n1_frac, exp, requant_z(hp))
            };
            // One equation per KEY POSITION the exp system pins:
            //   `U`   : (V·Wo)[c,:] = fp8(n1[c,:]·Wv)·Wo  ≈  n1[c,:]·(Wv·Wo)
            //   HEAD  : V[c,:]      = fp8(n1[c,:]·Wv)      ≈  n1[c,:]·Wv
            let (mut a_p, mut y_p, mut rows_p) = (Vec::new(), Vec::new(), 0usize);
            for (c, row) in solve_determined_rows(&exp, &z, s, s, mcols).iter().enumerate() {
                let Some(row) = row else { continue };
                for j in 0..dm {
                    a_p.push(real_at(n1[c * dm + j], n1_frac));
                }
                for j in 0..mcols {
                    // `row` is an exact integer scaling of the target;
                    // `fit_bits` absorbs the constant.
                    y_p.push(real_at(row[j], 0));
                }
                rows_p += 1;
            }
            (a_p, y_p, rows_p, floor_bits)
        });
        let (mut a, mut y) = (Vec::new(), Vec::new());
        let mut curve: Vec<(usize, usize, f64)> = Vec::new();
        let mut rows = 0usize;
        let (mut floor_sum, mut floor_worst, mut floor_n) = (0f64, f64::INFINITY, 0usize);
        for (idx, (a_p, y_p, rows_p, floor_bits)) in samples.into_iter().enumerate() {
            let p = idx + 1;
            for bits in floor_bits {
                floor_sum += bits;
                floor_worst = floor_worst.min(bits);
                floor_n += 1;
            }
            a.extend_from_slice(&a_p);
            y.extend_from_slice(&y_p);
            rows += rows_p;
            if rows < dm {
                continue; // still underdetermined
            }
            let x = lstsq(&a, &y, rows, dm, mcols);
            let (alpha, bits) = fit_bits(&x, &want);
            eprintln!(
                "[C1] head_dom={head_dom} proofs={p} equations={rows} unknowns={} : {} recovered \
                 to {bits:.2} bits (log2 alpha = {:.3})",
                dm * mcols,
                if head_dom { "Wv" } else { "Wv·Wo" },
                alpha.abs().log2()
            );
            curve.push((p, rows, bits));
        }
        assert!(curve.len() >= 2, "need at least two points to see a trend");
        let first = curve[0].2;
        let last = curve.last().unwrap().2;
        eprintln!(
            "[C1] {first:.2} bits at {} equations -> {last:.2} bits at {} equations; \
             the fp8 CEILING on V is mean {:.2} / worst {:.2} bits over {floor_n} elements",
            curve[0].1,
            curve.last().unwrap().1,
            floor_sum / floor_n as f64,
            floor_worst
        );
        // THE SHAPE OF THE ANSWER, and it is not the issue's: the product is NOT
        // recovered bit-exactly, because `V = fp8(n1·Wv)` puts a cast between the
        // observable and `Wv`. It is recovered as a REGRESSION whose residual is
        // that cast, and it sharpens with proofs.
        assert!(last > first, "the channel must sharpen with proofs: {first} -> {last}");
        assert!(last > 2.0, "24 proofs should clear 2 bits per element, got {last}");
        assert!(
            last < floor_sum / floor_n as f64,
            "the regression cannot beat the fp8 cast it is looking through"
        );
        let _ = (dh, group, nq, nkv);
        }
    }

    // =======================================================================
    // CHANNEL 1, PART 3 — THE FULLY ELIMINATED ARM.
    //
    // `ZKML_COMMITTED_WIDE_EXP=1` AND `ZKML_COMMITTED_CAST=1`, i.e. PR #40's
    // 100/192 arm, plus `v_pre` suppressed by hand. `exp` is now neither on the
    // wire nor recomputable, so the whole-matrix solve above is gone.
    //
    // **THE CHANNEL SURVIVES ANYWAY, AT 1/S THE RATE.** The first query row has
    // exactly one causal key, so its softmax max is attained at `c = 0`, its
    // delta is zero, and
    //
    //     exp[0,0] = tables.exp_fixed_from_delta(0)
    //
    // is a PUBLIC CONSTANT — no reveal involved. Therefore
    //
    //     z[0,:] = 2^attn_frac · exp[0,0] · (V·Wo)[0,:]
    //
    // hands over one exact row of the OV image per head per proof, from the
    // requant reveal alone. `d_model` proofs pin the whole `d_model × d_model`
    // product; the equations ACCUMULATE across proofs exactly the way the
    // Ligero column channel does.
    // =======================================================================
    #[test]
    fn the_fully_eliminated_arm_still_hands_over_one_exact_ov_row_per_proof() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        for head_dom in [false, true] {
        let _u = crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
        let dims = circuit_dims();
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;
        let truth = circuit_fx(0).field_weights();

        // TWO PROMPTS is enough for the exact claim; the ACCUMULATION is
        // measured by the companion test, which is licensed by the
        // `requant.z` arm-invariance asserted here.
        for p in 0..2usize {
            let fx = circuit_fx(200 + p as u64);
            let ctrl = prove(&fx); // ground truth only, never read by the attack
            let (_w, _c) = eliminated(true);
            let out = prove(&fx);
            assert_eq!(ctrl.logits_value, out.logits_value, "same computation");
            let cap = &out.caps[0].attn_cap;
            let attn = &out.proof.layers[0].attn;
            let pw = crate::wide::pow2::<B>(cap.attn_frac as i32);
            // THE PUBLIC CONSTANT — read off the tables, not off the wire.
            let e00 = B::from(cap.tables.exp_fixed_from_delta(0));

            for h in 0..nq {
                let g = h / group;
                let hp = &attn.heads[h];
                // THE ARM SWITCH, both directions, per the module's discipline.
                assert!(hp.wide_exp.is_empty(), "wide_exp reveal must be GONE");
                assert!(!hp.wide_exp_c.is_empty(), "the committed arm did not engage");
                assert!(hp.q_cast.cast.revealed.is_empty(), "q cast arm did not switch");
                assert!(attn.kv[g].k_cast.cast.revealed.is_empty(), "k cast did not switch");

                // **`requant.z` IS ARM-INVARIANT.** No elimination proposal in
                // the tree touches the requant, and this asserts it rather than
                // arguing it — which is what lets the companion accumulation
                // test read `z` off the CHEAP reveal-arm proof and still be an
                // attack on the fully eliminated arm.
                let z = requant_z(hp);
                assert_eq!(
                    z,
                    requant_z(&ctrl.proof.layers[0].attn.heads[h]),
                    "head {h}: requant.z differs across the arms"
                );

                // THE PIN. `V` comes from the CONTROL arm, which the attack did
                // not read. `U`: row 0 is `2^attn_frac·exp[0,0]·(V·Wo)[0,:]`.
                // HEAD (shipped default): it is `2^avn_frac·exp[0,0]·V[0,:]` —
                // a row of `V` with NO `Wo` in it, which with the (public) `n1`
                // operand is one linear equation in `Wv` per head per proof
                // instead of one in the product `Wv·Wo`.
                let v = targets_of(&ctrl.proof.layers[0].attn.kv[g].v_cast.cast.revealed);
                let (cols, pw_r) = match cap.avn_frac {
                    Some(avn) => (dh, crate::wide::pow2::<B>(avn as i32)),
                    None => (dm, pw),
                };
                let want_row: Vec<B> = (0..cols)
                    .map(|c| {
                        let acc: B = match cap.avn_frac {
                            Some(_) => v[c],
                            None => (0..dh).map(|i| v[i] * truth[0].wo[h][i * dm + c]).sum(),
                        };
                        acc * pw_r * e00
                    })
                    .collect();
                assert_eq!(
                    &z[0..cols],
                    &want_row[..],
                    "prompt {p} head {h}: row 0 of the requant reveal is not exp[0,0]·{}[0,:]",
                    if head_dom { "V" } else { "(V·Wo)" }
                );
            }
        }
        eprintln!(
            "[C1-ELIM] head_dom={head_dom} fully eliminated arm (wide_exp AND cast committed, \
             v_pre suppressed): one EXACT row of {} per head per proof from `requant.z` and \
             the public exp[0,0], at S={s} d_model={dm} d_head={dh}, {nq} heads",
            if head_dom { "V" } else { "V·Wo" }
        );
        let _ = nkv;
        }
    }

    /// The same channel, run to the point where it determines the
    /// `d_model × d_model` OV product — `d_model` proofs, because it yields one
    /// equation per proof instead of the reveal arm's `rank(exp)`.
    ///
    /// **Licensed by the test above**, which asserts `requant.z` is bit-identical
    /// across the arms. This loop therefore proves on the CHEAP arm and reads
    /// only `z` plus the public `exp[0,0]` — a strict subset of what the fully
    /// eliminated arm publishes. A committed-arm proof at this shape costs about
    /// 30x a reveal-arm one (32 extra Ligero commitments per proof: 8 heads x 4
    /// causal blocks), which is 20+ minutes for this loop and no extra evidence.
    #[test]
    fn the_fully_eliminated_arm_accumulates_to_the_whole_ov_product() {
        // ONE DOMAIN, the shipped one — `d_model + 96` proofs, same cost note as
        // the sibling gate above.
        for head_dom in [true] {
        let _u = crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
        let dims = circuit_dims();
        let (dm, dh) = (dims.dm(), dims.dh());
        let (h, g) = (0usize, 0usize);
        let truth = circuit_fx(0).field_weights();
        // Same split as the sibling gate: the `U` domain can only accumulate to
        // the PRODUCT `Wv·Wo`, the head domain accumulates to `Wv` itself.
        let (mcols, want): (usize, Vec<f64>) = if head_dom {
            (dh, truth[0].wv[g].iter().map(|v| real_at(*v, 2)).collect())
        } else {
            (
                dm,
                gemm(&truth[0].wv[g], &truth[0].wo[h], dm, dh, dm)
                    .iter()
                    .map(|v| real_at(*v, 2))
                    .collect(),
            )
        };

        const EXTRA: usize = 96;
        let samples: Vec<(Vec<f64>, Vec<f64>)> = par_map_isolated(dm + EXTRA, |idx| {
            let p = idx + 1;
            let _u =
                crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
            let fx = circuit_fx(200 + p as u64);
            let out = prove(&fx);
            let cap = &out.caps[0].attn_cap;
            let n1 = n1_operand(&fx, &out);
            let z = requant_z(&out.proof.layers[0].attn.heads[h]);
            // ONE equation: row 0 of the OV image, divided by the public
            // constant (folded into `alpha` by `fit_bits`).
            assert_eq!(z.len() / dims.s(), mcols, "the requant domain did not switch");
            let a_row: Vec<f64> = (0..dm).map(|c| real_at(n1[c], cap.n1_frac)).collect();
            let y_row: Vec<f64> = (0..mcols).map(|c| real_at(z[c], 0)).collect();
            (a_row, y_row)
        });
        let (mut a, mut y) = (
            Vec::with_capacity((dm + EXTRA) * dm),
            Vec::with_capacity((dm + EXTRA) * mcols),
        );
        let mut curve: Vec<(usize, f64)> = Vec::new();
        for (idx, (a_row, y_row)) in samples.into_iter().enumerate() {
            let p = idx + 1;
            a.extend_from_slice(&a_row);
            y.extend_from_slice(&y_row);
            if p >= dm {
                let x = lstsq(&a, &y, p, dm, mcols);
                let (alpha, bits) = fit_bits(&x, &want);
                if p % 16 == 0 || p == dm {
                    eprintln!(
                        "[C1-ELIM] head_dom={head_dom} proofs={p} equations={p} unknowns={} : \
                         {} to {bits:.2} bits (log2 alpha = {:.3})",
                        dm * mcols,
                        if head_dom { "Wv" } else { "Wv·Wo" },
                        alpha.abs().log2()
                    );
                }
                curve.push((p, bits));
            }
        }
        let first = curve[0].1;
        let last = curve.last().unwrap().1;
        eprintln!(
            "[C1-ELIM] head_dom={head_dom} d_model={dm} proofs determine the system: \
             {first:.2} bits there, {last:.2} bits at {} proofs — ONE equation per proof, \
             and they ACCUMULATE",
            dm + EXTRA
        );
        assert!(last > first, "the channel ACCUMULATES: {first} -> {last}");
        assert!(last > 1.5, "the fully eliminated arm still yields a usable factor: {last} bits");
        }
    }

    // =======================================================================
    // AN UNLISTED REVEAL, found while wiring the above: the COMMITTED wide-exp
    // proof used to ship `s_max` AND `denom` in the clear — `2·S` exact scalars
    // per head per proof about the quantity the arm exists to hide.
    //
    // **HALF OF IT IS GONE (`wire::VERSION` 11).** `s_max` is committed: three
    // row-arity columns and five openings, no plaintext row vector. What is
    // left is `denom`, and it is left for a STRUCTURAL reason
    // (`docs/findings/complete-commitment.md` §2b) — it is the zero-check
    // target's row slot AND the requant's `d_int`, so committing it needs a
    // commitment two independent arguments share, which nothing in this tree
    // has. So this test now measures `S`, not `2·S`, and it is the ledger entry
    // for what remains.
    // =======================================================================
    #[test]
    fn the_committed_wide_exp_arm_still_publishes_the_denominator() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        let fx = circuit_fx(4);
        let dims = fx.dims;
        let s = dims.s();
        let ctrl = prove(&fx);
        let (_w, _c) = eliminated(true);
        let tre = prove(&fx);
        assert_eq!(ctrl.logits_value, tre.logits_value, "same computation");

        let cap = &ctrl.caps[0].attn_cap;
        let blocks = crate::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);
        let (ca, ta) = (&ctrl.proof.layers[0].attn, &tre.proof.layers[0].attn);
        let mut scalars = 0usize;
        for h in 0..dims.n_q_heads {
            assert!(ta.heads[h].wide_exp.is_empty(), "the reveal must be gone");
            assert_eq!(ta.heads[h].wide_exp_c.len(), blocks.len(), "committed arm did not engage");
            // The exp matrix and its row sums, from the CONTROL arm's reveal.
            let (exp, den) = crate::stark::wide_exp_ext::exp_denominators_blocks(
                dims.n_s_vars,
                &blocks,
                &cap.tables,
                &ca.heads[h].wide_exp,
            )
            .expect("the control reveal reconstructs");
            let _ = exp;
            for (b, &(nrv, _, row_lo)) in blocks.iter().enumerate() {
                let cp = &ta.heads[h].wide_exp_c[b];
                // `s_max` IS COMMITTED: three row-arity roots and five openings
                // where a `2^nrv`-long plaintext vector used to be. The arity is
                // asserted, so a revert to an element-arity broadcast trips here.
                assert_eq!(cp.sm_comms.len(), 3, "the three `s_max` limb roots");
                assert_eq!(cp.sm_at.len(), 2, "SM_LO and SM_HI at the emitted point");
                assert_eq!(cp.denom.len(), 1usize << nrv, "denom is per query row");
                for r in 0..1usize << nrv {
                    // `denom` is the exact softmax denominator, and it stays.
                    assert_eq!(
                        cp.denom[r] as u128,
                        den[row_lo + r],
                        "head {h} block {b} row {r}: denom is not Σ_c exp"
                    );
                    scalars += 1;
                }
            }
        }
        eprintln!(
            "[UNLISTED] the committed wide-exp arm publishes {scalars} exact scalars per proof \
             (1 per head per row: denom alone — `s_max` was the other one and is committed) \
             at S={s}, heads={}",
            dims.n_q_heads
        );
        assert_eq!(scalars, dims.n_q_heads * blocks.iter().map(|&(n, _, _)| 1usize << n).sum::<usize>());
    }

    // =======================================================================
    // ISSUE #42, CHANNEL 1 — COMMITTING THE REQUANT CLOSES IT.
    //
    // #41 §7 named this as the one thing a different construction would have to
    // do, and priced nothing: "it does not rule out closed weights by a
    // DIFFERENT construction — one that never reveals an activation, i.e.
    // commits `requant.z` too. Nothing here prices that."
    //
    // The wired arm is that construction. `requant.z` was the ONLY observable of
    // `V·Wo` left once `exp` is committed and un-recomputable, so removing it
    // removes the channel — there is no second route to the OV image.
    //
    // Two arms one flag apart, and the control is asserted to STILL LEAK: an
    // attack that stopped working because it was mis-wired looks exactly like an
    // attack that stopped working because the defence works.
    // =======================================================================
    #[test]
    fn committing_the_requant_closes_the_ov_row_channel() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        let fx = fine_circuit_fx(210);
        let dims = fx.dims;
        let (dm, dh) = (dims.dm(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;
        let truth = fine_circuit_fx(0).field_weights();

        // GROUND TRUTH, from an arm neither attack reads.
        let ctrl = prove(&fx);
        // A = #41 §3c's arm: wide-exp and cast committed, requant STILL REVEALED.
        let a = {
            let (_w, _c) = eliminated(true);
            prove(&fx)
        };
        // B = the same, plus the requant committed. ONE FLAG APART from A.
        let b = {
            let (_w, _c, _r) = complete();
            prove(&fx)
        };
        // **THE CAST ARM IS NOT ARITHMETIC-NEUTRAL ONCE `v_pre` COMMITS**, and
        // that is why the control for the channel is arm A and not the reveal
        // run. With the site committed the exponent ledger reads `V`'s grid as
        // the FORMAT constant `committed_alphabet_frac() = 9` instead of the
        // buffer's own 6, so `attn.head.num` and with it `attn_frac` move and
        // the requant rounds on a finer grid — a different computation, one the
        // proof binds just as tightly. MEASURED here rather than asserted away.
        //
        // A and B, by contrast, ARE one flag apart: the requant flag is entirely
        // proof-side and touches no forward buffer.
        assert_eq!(a.logits_value, b.logits_value, "the requant flag is proof-side only");
        eprintln!(
            "[C1-REQ] attn_frac: reveal-cast arm {} -> committed-cast arm {} \
             (the ledger's format constant, not a free declaration)",
            ctrl.caps[0].attn_cap.attn_frac,
            a.caps[0].attn_cap.attn_frac
        );
        // `V` itself does NOT move — the cast site's own `v_pre_frac` is
        // unchanged, only the frac the LEDGER reads downstream of it — so the
        // control's `v_cast` targets are ground truth for arm A's `V`. The
        // bit-equality below is what proves that; it is not assumed.
        assert_eq!(
            ctrl.caps[0].attn_cap.v_pre_frac, a.caps[0].attn_cap.v_pre_frac,
            "the V cast site's own frac must not move across the arm"
        );

        let cap = &a.caps[0].attn_cap;
        let pw = crate::wide::pow2::<B>(cap.attn_frac as i32);
        // The public constant: row 0 has ONE causal key, so its delta is zero.
        let e00 = B::from(cap.tables.exp_fixed_from_delta(0));
        let (aa, ba) = (&a.proof.layers[0].attn, &b.proof.layers[0].attn);
        let mut leaked = 0usize;
        for h in 0..nq {
            let g = h / group;
            // THE ARM SWITCH, both directions, per head.
            assert!(!aa.heads[h].requant.z.is_empty(), "A: the requant reveal must be PRESENT");
            assert!(aa.heads[h].requant_c.is_none(), "A: no committed requant proof");
            assert!(ba.heads[h].requant.z.is_empty(), "B: the requant reveal must be GONE");
            assert!(ba.heads[h].requant_c.is_some(), "B: the committed arm did not engage");
            // Everything else is committed on BOTH arms, so the difference below
            // is the requant flag's and nothing else's.
            for x in [&aa.heads[h], &ba.heads[h]] {
                assert!(x.wide_exp.is_empty(), "wide_exp must be committed on both arms");
                assert!(x.q_cast.cast.revealed.is_empty(), "q cast must be committed on both");
            }
            assert!(aa.kv[g].v_cast.cast.revealed.is_empty(), "A: v_pre must commit here too");
            assert!(ba.kv[g].v_cast.cast.revealed.is_empty(), "B: v_pre must commit here too");

            // ARM A STILL LEAKS, bit-exactly — and WHAT it leaks is the requant
            // DOMAIN's business. Under the shipped default (head domain, F1
            // 2026-09-17) `z[0,:] = 2^avn_frac·exp[0,0]·V[0,:]`: row 0 of `V`
            // ITSELF, `d_head` wide, with no `Wo` folded in. Under `=0` it is
            // `2^attn_frac·exp[0,0]·(V·Wo)[0,:]`, `d_model` wide. Both are
            // pinned against `V` and `Wo` the attack never read, and the head
            // domain is if anything the MORE direct row of the two.
            let v = targets_of(&ctrl.proof.layers[0].attn.kv[g].v_cast.cast.revealed);
            let (cols, pw_r) = match cap.avn_frac {
                Some(avn) => (dh, crate::wide::pow2::<B>(avn as i32)),
                None => (dm, pw),
            };
            let want: Vec<B> = (0..cols)
                .map(|c| {
                    let acc: B = match cap.avn_frac {
                        Some(_) => v[c],
                        None => (0..dh).map(|i| v[i] * truth[0].wo[h][i * dm + c]).sum(),
                    };
                    acc * pw_r * e00
                })
                .collect();
            assert_eq!(
                &aa.heads[h].requant.z[0..cols],
                &want[..],
                "head {h}: arm A must STILL hand over row 0 of {}",
                if cap.avn_frac.is_some() { "V" } else { "V·Wo" }
            );

            // **WHAT A ROW OF `V` IS WORTH** (red team, 2026-09-17 — the question
            // the F1 landing left open). `V = fp8(n1·Wv)` and `n1` is a PUBLIC
            // function of the layer input
            // (`the_projection_operand_is_redundant_with_the_residual_stream_reveal`),
            // so a row of `V` is one linear equation in `Wv` itself — not in the
            // product `Wv·Wo`, which is all the `U` domain's row ever gave.
            // `d_model` such rows pin the whole `d_model × d_head` matrix to the
            // fp8 floor; the rate is measured by
            // `the_fully_eliminated_arm_accumulates_to_the_whole_ov_product`'s
            // head-domain arm. Asserted here, not argued: the row IS `fp8` of the
            // `Wv` projection of the public operand.
            if cap.avn_frac.is_some() {
                let s = dims.s();
                let n1 = n1_operand(&fx, &ctrl);
                let v_pre = gemm(&n1, &truth[0].wv[g], s, dm, dh);
                let pred: Vec<B> =
                    crate::cast::cast_values::<B, Fp8>(&v_pre, ctrl.caps[0].attn_cap.v_pre_frac)
                        .iter()
                        .map(|q| q.to_field::<B>())
                        .collect();
                assert_eq!(
                    &pred[0..dh],
                    &v[0..dh],
                    "head {h}: the leaked row is not fp8(n1·Wv) — the Wv equation is not real"
                );
            }
            leaked += 1;
        }
        eprintln!(
            "[C1-REQ] complete-but-for-the-requant: {leaked} exact rows of {} per proof \
             ({nq} heads). WITH the requant committed: 0 — `requant.z` is the whole channel \
             and it is empty.",
            if cap.avn_frac.is_some() {
                "V (head domain, the shipped default) — i.e. one equation in Wv per head \
                 per proof, d_model of them to the whole matrix"
            } else {
                "V·Wo — one equation in the PRODUCT only"
            }
        );
        assert_eq!(leaked, nq);
    }

    // =======================================================================
    // ISSUE #42, CHANNEL 2 — WHAT THE COMPLETE ARM STILL PUBLISHES.
    //
    // `s_max` and `denom` are the residue #41 §4 found and did not exploit. They
    // are not a discharge choice either arm can drop:
    //
    //   * `s_max` builds the emitted scaled-scores claim the chain continues
    //     from (`committed_wide_exp::scaled_claim`, `:1096-1107`);
    //   * `denom` is the zero-check TARGET's row slot
    //     (`committed_wide_exp::zc_target`, `:908-912`) AND leaves the argument
    //     as the requant's `d_int`, where BOTH requant arms absorb it into the
    //     transcript and range-check it (`committed_requant::absorb_statement`,
    //     `stark::requant_ext::denominators_ok`).
    //
    // `s_max[r] = max_c scaled[r,c]` over the block's cover, and the public
    // causal mask is `-2^26·2^frac` at every non-causal position
    // (`stark::wide_exp_ext::block_witness`, `:321-331`), so the maximum is over
    // the CAUSAL keys. **Row 0 has exactly one of them.** Therefore
    // `s_max[0] = scaled[0,0]` and one exact entry of `Q·Kᵀ` fell out of the
    // completely committed proof with no inversion, no accumulation and no
    // approximation — MEASURED at 8 per proof, 688x below the reveal arm's
    // 5 504 and not zero.
    //
    // **CLOSED (`wire::VERSION` 11).** `s_max` is committed. What the proof
    // exposes in its place is `sm_at`: ONE Fiat-Shamir-point evaluation of the
    // whole `s_max` column per block, i.e. one linear equation in `2^nrv`
    // unknowns whose coefficients move with the transcript — the same shape as
    // `logits_value` in `the_unembedding_is_not_revealed_and_yields_one_scalar_
    // per_proof`, and NOT an exact entry of anything.
    //
    // This test is the same experiment with the verdict inverted: the control
    // still recovers the score bit-exactly (so the ground truth is live and the
    // attack is not merely mis-wired), and the treatment recovers NOTHING —
    // asserted against every row, not just row 0.
    // =======================================================================
    #[test]
    fn the_complete_arm_publishes_no_exact_score_once_s_max_is_committed() {
        let fx = fine_circuit_fx(211);
        let dims = fx.dims;
        let (s, dh) = (dims.s(), dims.dh());
        let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
        let group = nq / nkv;

        // GROUND TRUTH: the control arm, where the fp8 operands are on the wire.
        let ctrl = prove(&fx);
        let tre = {
            let (_w, _c, _r) = complete();
            prove(&fx)
        };
        // NOT `logits_value` equality — see
        // `committing_the_requant_closes_the_ov_row_channel`: committing `v_pre`
        // moves `attn_frac`, so the two arms are not bit-identical computations.
        // What licenses the control as ground truth is narrower and is checked:
        // the `Q`/`K` cast SITES are unchanged (same `rope_out_frac`, same
        // `c_scale`), so the fp8 operands are the same operands. The per-head
        // bit-equality below is the evidence, not an assumption — it cannot pass
        // against operands the treatment did not use.
        assert_eq!(
            ctrl.caps[0].attn_cap.rope_out_frac, tre.caps[0].attn_cap.rope_out_frac,
            "the q/k cast sites must not move across the arm"
        );
        assert_eq!(
            ctrl.caps[0].attn_cap.c_scale, tre.caps[0].attn_cap.c_scale,
            "the score scaling must not move across the arm"
        );

        let cap = &tre.caps[0].attn_cap;
        let cinv = cap.c_scale.inverse().expect("c_scale is nonzero");
        let (ca, ta) = (&ctrl.proof.layers[0].attn, &tre.proof.layers[0].attn);
        let blocks = crate::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);
        let b0 = blocks.iter().position(|&(_, _, rl)| rl == 0).expect("a cover starts at row 0");

        // What a verifier reconstructs `s_max` out of on the committed arm —
        // built from PUBLIC parameters only, exactly as `scaled_claim` does.
        let tab = crate::committed_wide_exp::TabExp::new(cap.tables.cfg)
            .expect("the deployed config tabulates");
        let wp = crate::committed_wide_exp::WexpParams {
            n_row_vars: blocks[b0].0,
            n_col_vars: blocks[b0].1,
            mask: crate::resident::attn::sound::block_mask(dims.n_dim_vars, 0),
            n_dim_vars: dims.n_dim_vars,
            cfg: cap.tables.cfg,
        };
        let lift = crate::goldilocks::lift;
        let live_shift = lift(B::from(1u64 << tab.live_bits));
        let off = lift(crate::committed_wide_exp::embed_i128(wp.off()));
        let inv = lift(crate::wide::pow2::<B>(-(cap.tables.cfg.frac_bits as i32)));

        let mut exact = 0usize;
        let mut scalars = 0usize;
        for h in 0..nq {
            let g = h / group;
            // EVERY family this tree can commit IS committed, asserted per site.
            let hp = &ta.heads[h];
            assert!(hp.wide_exp.is_empty(), "wide_exp reveal must be GONE");
            assert_eq!(hp.wide_exp_c.len(), blocks.len(), "the committed arm did not engage");
            assert!(hp.q_cast.cast.revealed.is_empty(), "q_roped must be committed");
            assert!(ta.kv[g].k_cast.cast.revealed.is_empty(), "k_roped must be committed");
            assert!(ta.kv[g].v_cast.cast.revealed.is_empty(), "v_pre must be committed");
            assert!(hp.requant.z.is_empty(), "requant.z must be GONE");
            assert!(hp.requant_c.is_some(), "the committed requant did not engage");

            // …and the CONTROL still has all four, which is what makes the
            // ground truth below ground truth rather than a second guess.
            assert!(!ca.heads[h].q_cast.cast.revealed.is_empty(), "control: q reveal present");
            assert!(!ca.kv[g].v_cast.cast.revealed.is_empty(), "control: v reveal present");

            let q_op = targets_of(&ca.heads[h].q_cast.cast.revealed);
            let k_op = targets_of(&ca.kv[g].k_cast.cast.revealed);
            let scores = gemm(&q_op, &transpose(&k_op, s, dh), s, dh, s);

            // THE CONTROL STILL RECOVERS IT. The reveal arm's own `s_max[0]`,
            // through the identical formula, is the score the GEMM ran — so the
            // attack below is live and the ground truth is ground truth.
            let ctrl_smax = &ca.heads[h].wide_exp[b0].s_max;
            assert_eq!(
                (ctrl_smax[0] - cap.mask[0]) * cinv,
                scores[0],
                "head {h}: the CONTROL must still hand over Q[0]·K[0], or this gate is vacuous"
            );

            // THE TREATMENT RECOVERS NOTHING. The only `s_max`-valued datum the
            // committed block carries is `sm_at` — the two limb columns opened at
            // the emitted claim's Fiat-Shamir row point, which [`scaled_claim`]
            // folds into ONE evaluation of the whole column. Reconstruct exactly
            // what a verifier reconstructs, and check it is not any row's exact
            // `s_max`, let alone row 0's.
            let cp = &hp.wide_exp_c[b0];
            let exposed = (cp.sm_at[0] + live_shift * cp.sm_at[1] - off) * inv;
            // Row 0's is the one #46 exploited; every other row is checked too,
            // because a channel that moved from row 0 to row 3 is not closed.
            exact += ctrl_smax.iter().filter(|&&m| exposed == lift(m)).count();
            for &(nrv, _, _) in &blocks {
                scalars += 1usize << nrv;
            }
        }
        eprintln!(
            "[C2-COMPLETE] S={s} heads={nq}, EVERY family committed AND `s_max` committed: \
             {scalars} exact scalars still published per proof (denom alone, per head per query \
             row), of which {exact} are exact entries of Q·Kᵀ — against 8 before this branch \
             and 5504 on the reveal arm."
        );
        eprintln!(
            "[C2-COMPLETE] the residue is `denom` (STRUCTURAL — two arguments must agree \
             about it) plus one Fiat-Shamir-point evaluation of the `s_max` column per block, \
             which is {} unknowns against 1 moving equation per proof.",
            blocks.iter().map(|&(n, _, _)| 1usize << n).sum::<usize>()
        );
        assert_eq!(exact, 0, "the `s_max` channel must be CLOSED, not merely narrowed");
        assert_eq!(scalars, nq * blocks.iter().map(|&(n, _, _)| 1usize << n).sum::<usize>());
    }

    // =======================================================================
    // THE MUTATION. PR #32's lesson: a check that never fires looks exactly
    // like a channel that is closed, and its FIRST mutant survived because
    // `scaled += 1` is invisible under a shift-invariant softmax.
    //
    // Two mutants here, both chosen to be visible to the thing under test:
    //
    //   * channel 2: perturb ONE score position WITHIN a row. The score
    //     reconstruction is not shift-invariant in either direction, so this
    //     must kill the bit-equality against the true `Q·Kᵀ`.
    //   * channel 1: perturb the public `exp[0,0]` constant by one unit. The
    //     fully-eliminated-arm row check divides by it, so this must kill the
    //     row pin.
    //
    // Both run the REAL prover and mutate only the ATTACKER's arithmetic, which
    // is the half that could be mis-wired.
    // =======================================================================
    #[test]
    fn the_circuit_reconstructions_die_under_a_within_row_mutation() {
        for head_dom in [false, true] {
        let _u = crate::resident::model::faithful_inference::head_domain_force::guard(head_dom);
        let fx = circuit_fx(5);
        let dims = fx.dims;
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let ctrl = prove(&fx);
        let (_w, _c) = eliminated(false);
        let tre = prove(&fx);
        let cap = &tre.caps[0].attn_cap;
        let (ca, ta) = (&ctrl.proof.layers[0].attn, &tre.proof.layers[0].attn);

        // --- channel 2 -----------------------------------------------------
        let q_op = targets_of(&ca.heads[0].q_cast.cast.revealed);
        let k_op = targets_of(&ca.kv[0].k_cast.cast.revealed);
        let truth = gemm(&q_op, &transpose(&k_op, s, dh), s, dh, s);
        let (good, covered) = scores_from_wide_exp(&ta.heads[0].wide_exp, cap, dims);
        assert!(
            (0..s * s).all(|i| !covered[i] || good[i] == truth[i]),
            "the unmutated reconstruction must be exact"
        );
        let mut bad = good.clone();
        // WITHIN a row: position (3, 1) only. A whole-row or whole-matrix shift
        // is the mutant that survived in PR #32.
        let victim = 3 * s + 1;
        assert!(covered[victim], "the mutated position must be in the cover");
        bad[victim] += B::from(1u64);
        assert!(
            (0..s * s).any(|i| covered[i] && bad[i] != truth[i]),
            "MUTANT SURVIVED: the score check does not depend on the reconstruction"
        );

        // --- channel 1 -----------------------------------------------------
        // Domain-parametric: the row the requant hands over is `(V·Wo)[0,:]` in
        // the `U` domain and `V[0,:]` in the head one. The MUTANT is the same
        // either way — perturb the public `exp[0,0]` the attacker divides by.
        let z = requant_z(&ta.heads[0]);
        let e00 = cap.tables.exp_fixed_from_delta(0);
        let (cols, pw) = match cap.avn_frac {
            Some(avn) => (dh, crate::wide::pow2::<B>(avn as i32)),
            None => (dm, crate::wide::pow2::<B>(cap.attn_frac as i32)),
        };
        let v = targets_of(&ca.kv[0].v_cast.cast.revealed);
        let row = |e: u64| -> Vec<B> {
            (0..cols)
                .map(|c| {
                    let acc: B = match cap.avn_frac {
                        Some(_) => v[c],
                        None => {
                            (0..dh).map(|i| v[i] * fx.field_weights()[0].wo[0][i * dm + c]).sum()
                        }
                    };
                    acc * pw * B::from(e)
                })
                .collect()
        };
        assert_eq!(&z[0..cols], &row(e00)[..], "the unmutated row pin must hold");
        assert_ne!(
            &z[0..cols],
            &row(e00 - 1)[..],
            "MUTANT SURVIVED: the row pin does not depend on exp[0,0]"
        );
        }
    }

    // =======================================================================
    // THE UNEMBEDDING — and the claim about it that this module had WRONG.
    //
    // The test that used to live here asserted "the logits tensor is never
    // revealed, only one MLE evaluation at one Fiat–Shamir point... ONE scalar
    // equation per proof against `d_model·vocab` unknowns", with the `1` a
    // HARD-CODED constant rather than a measurement. The code says otherwise
    // and says so in its own doc: `SoundHeadProof::logit_row` is "**THE
    // REVEALED LOGITS ROW** — row `out.pos` of the `S × vocab` logits,
    // `2^n_vocab_vars` field elements" (`resident/head/sound.rs:247-263`), and
    // the verifier reads it as a tensor (`:410-438`: length check, absorb,
    // then `logits_value` is DERIVED from it by `eval_base_at_ext`).
    //
    // `logits_value` is the FS-point evaluation. It is not an alternative to
    // publishing the row; it is a checked function of the row.
    //
    // So the rate is `vocab` exact scalars per proof, not one — and since the
    // operand `normed[out.pos] = x_final[out.pos]·rf[out.pos]` is a public
    // function of the last layer's `x3` reveal, `logits = normed·W_unemb` is an
    // ordinary linear site. It falls.
    // =======================================================================
    /// [`fine_fx`] with a WIDER VOCABULARY than `d_model` (16 against 4), which
    /// the default fixture does not have (`vocab == d_model == 4`). Real models
    /// are `vocab >> d_model`, and the wider shape is what lets the test below
    /// distinguish "`d_model` proofs" from "`vocab` proofs" by measurement
    /// instead of by argument.
    fn wide_vocab_fx(seed: u64) -> SoundFxInputs {
        crate::resident::model::sound::tests::sound_fx_inputs_at(
            crate::resident::model::faithful_inference::InferenceDims {
                n_vocab_vars: 4,
                ..fine_fx(0).dims
            },
        )
        .with_random_weights(0xA57E_C0DE)
        .with_prompt_ulp(seed, 5)
    }

    #[test]
    fn the_head_publishes_its_whole_logit_row_and_the_unembedding_falls() {
        let _arm = complete();
        let fine_fx = wide_vocab_fx;
        let dims = fine_fx(0).dims;
        let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
        assert!(vocab > dm, "the point of this fixture is vocab > d_model");
        let truth: Vec<B> = fine_fx(0).w_unemb.iter().map(|v| v.to_field::<B>()).collect();
        assert_eq!(truth.len(), dm * vocab);
        // ONE site: `logits[out.pos] = normed[out.pos] · W_unemb`, one equation
        // ROW of width `vocab` per proof. `Site::feed` asserts the pair really
        // is the one the head binds before it ever solves.
        let mut site = Site::new("W_unemb", "logit_row+layer.x3", truth, dm, vocab);
        let mut rate = 0usize;
        for p in 1..=(dm as u64 + 4) {
            let fx = fine_fx(p);
            let out = prove(&fx);
            rate = out.proof.head.logit_rows.len();
            assert_eq!(rate, vocab, "the whole vocabulary row is on the wire");
            // The operand, from PUBLIC data only: the last layer's `x3` cast
            // reveal times the public head row scale.
            let last = layer_of(&out, dims.n_layers - 1, dims.n_layers);
            let x_final = targets_of::<Bf16>(&last.mlp.x3_cast.cast.revealed);
            assert_eq!(x_final.len(), s * dm);
            let rf = fx.head_rf()[fx.prompt_len - 1];
            let a: Vec<B> =
                (0..dm).map(|k| x_final[(fx.prompt_len - 1) * dm + k] * rf).collect();
            site.feed(&a, &out.proof.head.logit_rows, p as usize);
            if site.solved_at.is_some() {
                break;
            }
        }
        eprintln!(
            "[M] the head publishes {rate} exact logits per proof (vocab = {vocab}), \
             not 1. W_unemb ({}x{} = {} elements) recovered BIT-EXACTLY after {:?} \
             honest proof(s) at the COMPLETE arm",
            dm,
            vocab,
            dm * vocab,
            site.solved_at
        );
        assert_eq!(
            site.solved_at,
            Some(dm),
            "the unembedding needs exactly `d_model` proofs — one independent \
             `normed` row each"
        );
        assert_eq!(site.dead, 0, "no unembedding row is unreached");
        // The proof COUNT is `d_model` and does not depend on `vocab`: each
        // proof contributes one `normed` row, and `d_model` independent rows
        // make the solve exact whatever the output width. That is what makes
        // the reference number quotable from this one: `d_model` 2048, vocab
        // 128 256 — 128 256 exact logits per proof, 2 048 proofs to close the
        // whole `2.6x10^8`-element table. Large, but finite, and no flag in
        // this tree touches `logit_row`.
        //
        // MEASURED at `vocab = 4·d_model`, so the count really is `d_model` and
        // not `vocab`. `Site::feed`'s own `gemm` pin means a solve at the wrong
        // count would also have to be a solve at the wrong answer.
        assert_eq!(site.rows, dm, "one equation ROW per proof, of width vocab");
    }

    /// **…AND THE ARM MAKES IT NOT FALL** (`ZKML_COMMITTED_LOGIT_ROW=1`, wire
    /// v28, `zkml_reduction::committed_logit_row`). The mirror of the gate
    /// above, same fixture, same solver, same number of proofs — the treatment
    /// arm, in the shape `prompt_recovery_a_the_committed_arm_leaves_nothing_to_look_up`
    /// established for the row scales.
    ///
    /// `Site::feed`'s "ONE EMPTY SIDE is the committed arm" clause is what
    /// makes this measurable rather than a compile error: a proof with no rows
    /// contributes NO equations, so the site stays unsolved with `rows == 0`
    /// instead of failing an arity assertion.
    ///
    /// WHAT IS LEFT, stated rather than waved at: the `R` declared maxima, one
    /// linear functional of `W_unemb` each, against the `R·vocab` the rows
    /// were. At this fixture `R = 1`, so the rate falls `vocab -> 1` and the
    /// proof count to close the table goes `d_model -> d_model·vocab`.
    #[test]
    fn the_committed_logit_row_arm_leaves_the_unembedding_standing() {
        use zkml_reduction::committed_logit_row::CommittedLogitRowOverride;
        let _arm = complete();
        let _lr = CommittedLogitRowOverride::on(true);
        let fine_fx = wide_vocab_fx;
        let dims = fine_fx(0).dims;
        let (dm, vocab) = (dims.dm(), dims.vocab());
        let truth: Vec<B> = fine_fx(0).w_unemb.iter().map(|v| v.to_field::<B>()).collect();
        let mut site = Site::new("W_unemb", "logit_row+layer.x3", truth, dm, vocab);
        let mut declared = 0usize;
        for p in 1..=(dm as u64 + 4) {
            let fx = fine_fx(p);
            let out = prove(&fx);
            assert!(
                out.proof.head.logit_rows.is_empty(),
                "the committed arm must put no logits row on the wire"
            );
            let lr = out.proof.head.logit_rows_c.as_ref().expect("the arm's section");
            declared = lr.max.len();
            let last = layer_of(&out, dims.n_layers - 1, dims.n_layers);
            let x_final = targets_of::<Bf16>(&last.mlp.x3_cast.cast.revealed);
            let rf = fx.head_rf()[fx.prompt_len - 1];
            let a: Vec<B> =
                (0..dm).map(|k| x_final[(fx.prompt_len - 1) * dm + k] * rf).collect();
            site.feed(&a, &out.proof.head.logit_rows, p as usize);
        }
        eprintln!(
            "[M] under ZKML_COMMITTED_LOGIT_ROW the head publishes 0 exact logits per proof \
             (was {vocab}) and {declared} declared maximum/maxima; W_unemb ({dm}x{vocab}) \
             after {} honest proofs: {:?}",
            dm + 4,
            site.solved_at
        );
        assert_eq!(declared, 1, "R = 1 at this fixture: one declared maximum");
        assert_eq!(site.rows, 0, "no equation row reaches the solver");
        assert_eq!(
            site.solved_at, None,
            "THE UNEMBEDDING STILL FELL WITH THE ARM ON — the rows are supposed to be gone"
        );
    }

    // #######################################################################
    // FUNCTIONAL EXTRACTION — the channel that survives the COMPLETE cut.
    //
    // `docs/findings/mlp-residual.md` §1b ends with a rider on no ledger:
    // after the two-item cut `{LOOKUP, mlp.h}` takes the MLP residual to 0/92,
    // "the MLP's exact input/output map is STILL PLAINTEXT". Everything below
    // measures that channel. It reads ONLY the four Bf16 cast sites
    // (`attn.x2`, `mlp.xc`, `layer.x3`, `mlp.out`) plus public parameters, so
    // it was strictly weaker than any arm this tree could run: those four were
    // TYPE-blocked, and `mlp-residual.md` §5 said the block was arithmetic.
    // REFUTED 2026-09-15 — `committed_cast_lean::Alphabet::Bf16` and the
    // `ZKML_COMMITTED_BF16` knob close all four; the measurements below run
    // with that knob OFF (the finding's baseline) and
    // `the_bf16_arm_closes_the_sublayer_map` is the treatment.
    //
    // The rider UNDERSTATES it. `attn.x2` is on the same list, so the
    // ATTENTION sublayer's exact input/output map is plaintext too — at the
    // same fixture where all four attention weight matrices measure 0/96.
    // #######################################################################

    /// One proof's plaintext TRAJECTORY through one layer, as the attacker
    /// reads it off the four Bf16 cast reveals. No fp8 site, no lookup, no
    /// `wide_exp`, no `requant` — those are the channels the cuts remove.
    struct Trajectory {
        /// `x` — the layer INPUT. Layer 0's is the embedding gather; layer
        /// `l`'s is layer `l-1`'s `x3`.
        x: Vec<B>,
        /// `x2_wide = x·2^lift + attn` — the pre-round residual sum, at
        /// `attn_frac`. `layer.x2`'s WIDE side.
        x2_wide: Vec<B>,
        /// `x2` — the bf16 residual stream after attention, i.e. the MLP's
        /// INPUT. `layer.x2`'s target side.
        x2: Vec<B>,
        /// `M` — the wide MLP block output, i.e. the MLP's OUTPUT.
        /// `mlp.out`'s wide side.
        m: Vec<B>,
        /// `x3` — the bf16 residual stream after the layer, i.e. the next
        /// layer's input. `layer.x3`'s target side.
        x3: Vec<B>,
    }

    /// Read [`Trajectory`] off the wire for every layer of one proof.
    ///
    /// `x` is CHAINED, not read: layer 0's is `fx.x0` (the gather of the public
    /// embedding table at the public token ids) and layer `l>0`'s is layer
    /// `l-1`'s `x3` target. The chain is pinned against the prover's own
    /// capture below, so a mis-ordered `layers` walk is a failure and not a
    /// quiet result — `layer_of` exists because `ModelSoundProof::layers` is in
    /// the reduction's reversed walk order.
    fn trajectories(out: &ModelSoundOutcome, fx: &SoundFxInputs) -> Vec<Trajectory> {
        let n = fx.dims.n_layers;
        let mut v: Vec<Trajectory> = Vec::with_capacity(n);
        for l in 0..n {
            let lp = layer_of(out, l, n);
            let cap = &out.caps[l];
            let ac = &cap.attn_cap;
            // `attn.x2`: prover site `src/resident/attn/sound.rs:444-445`, wide
            // frac `pubp.attn_frac`.
            let x2_wide = wide_of::<Bf16>(&lp.attn.x2_cast.cast.revealed, ac.attn_frac);
            let x2 = targets_of::<Bf16>(&lp.attn.x2_cast.cast.revealed);
            // `layer.x3`: `src/resident/layer_sound.rs:127-128`, wide frac
            // `cap.x3_frac`.
            let x3 = targets_of::<Bf16>(&lp.mlp.x3_cast.cast.revealed);
            // `mlp.out`: `src/resident/layer_sound.rs:140-143`. The wide frac is
            // the same `out_cast_fracs` the verifier computes, from two public
            // scalars — this is the derivation `extract_at` already uses.
            let mlp = &lp.mlp.mlp;
            let (out_wide_f, _) = crate::resident::mlp::sound::out_cast_fracs(
                lp.mlp.out_frac,
                mlp.h_frac as i64 - mlp.h_op_frac as i64
                    + if mlp.normed_cast.is_some() {
                        mlp.normed_frac as i64 - mlp.normed_op_frac as i64
                    } else {
                        0
                    },
            );
            let m = wide_of::<Bf16>(&lp.mlp.out_cast.cast.revealed, out_wide_f);
            let x = if l == 0 { fx.x0.clone() } else { v[l - 1].x3.clone() };
            v.push(Trajectory { x, x2_wide, x2, m, x3 });
        }
        v
    }

    /// **THE ENUMERATION.** At the complete arm, at the fine fixture where
    /// every attention weight measures 0/96, the four Bf16 sites are all still
    /// on the wire and between them they hand over EVERY SUBLAYER'S EXACT
    /// INPUT/OUTPUT PAIR.
    ///
    /// Pinned in three ways, because the convenient answer here is the negative:
    ///
    /// * the three committed families really did switch (both directions);
    /// * every reconstructed tensor is bit-equal to the PROVER'S OWN CAPTURE,
    ///   which the attacker never reads — so this is not the attack agreeing
    ///   with itself;
    /// * the four sites are TYPE-blocked, asserted against the trait constant
    ///   rather than against a comment.
    #[test]
    fn the_complete_cut_still_publishes_every_sublayer_input_output_pair() {
        let _arm = complete();
        let fx = fine_fx(3);
        let out = prove(&fx);
        let (s, dm) = (fx.dims.s(), fx.dims.dm());
        let lp = layer_of(&out, 0, fx.dims.n_layers);
        let cap = &out.caps[0];
        let ac = &cap.attn_cap;

        // ---- (1) the cuts really are engaged, in BOTH directions -----------
        for h in 0..fx.dims.n_q_heads {
            let hp = &lp.attn.heads[h];
            assert!(hp.wide_exp.is_empty(), "wide_exp still revealed");
            assert!(!hp.wide_exp_c.is_empty(), "the committed wide_exp did not switch");
            assert!(hp.q_cast.cast.revealed.is_empty(), "q_roped still revealed");
            assert!(hp.requant.z.is_empty(), "requant.z still revealed");
            assert!(hp.requant_c.is_some(), "the committed requant did not switch");
        }
        for g in 0..fx.dims.n_kv_heads {
            assert!(lp.attn.kv[g].k_cast.cast.revealed.is_empty(), "k_roped still revealed");
            assert!(lp.attn.kv[g].v_cast.cast.revealed.is_empty(), "v_pre still revealed");
        }
        // `n1_wide` is NOT asserted empty and must not be: its frac is the
        // fixture's `n1_frac = 5`, below Design L's band, so the site declines
        // the committed arm here. It is immaterial either way — `n1_op` is a
        // public function of the layer input
        // (`the_projection_operand_is_redundant_with_the_residual_stream_reveal`),
        // which is why `extract_at` always DERIVES it and never reads it, and
        // why the 0/96 attention result holds at this same fixture.
        assert_eq!(
            ac.n1_frac < zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN,
            !lp.attn.n1_cast.cast.revealed.is_empty(),
            "n1_wide's arm must follow its frac, in both directions"
        );
        // And the MLP cut, SIMULATED by refusing to read: nothing below touches
        // `mlp.lookup`, `mlp.h_cast` or `mlp.normed_cast`. They are still on the
        // wire here — `{LOOKUP, mlp.h}` is not built — so this test is strictly
        // weaker than the post-cut proof it stands in for.
        assert!(!lp.mlp.mlp.lookup.lookup.perm.is_empty(), "the cut is SIMULATED, not built");

        // ---- (2) the four Bf16 sites are all still there -------------------
        for (name, n) in [
            ("attn.x2", lp.attn.x2_cast.cast.revealed.len()),
            ("mlp.xc", lp.mlp.mlp.cast.cast.revealed.len()),
            ("layer.x3", lp.mlp.x3_cast.cast.revealed.len()),
            ("mlp.out", lp.mlp.out_cast.cast.revealed.len()),
        ] {
            assert_eq!(n, s * dm, "{name}: expected the whole S x d_model tensor in plaintext");
        }
        // ...and, at THIS arm, no flag empties them. Until 2026-09-15 that was a
        // TYPE block (`mlp-residual.md` §5: "arithmetically impossible");
        // `committed_cast_lean::Alphabet::Bf16` refutes the impossibility, and
        // the arm that closes these four sites is `ZKML_COMMITTED_BF16`, which
        // this measurement deliberately leaves OFF — it is the finding's
        // baseline. `the_bf16_arm_closes_the_sublayer_map` is the treatment.
        assert!(<Bf16 as crate::dyadic::Dyadic>::COMMITTED_CAST_CAPABLE, "bf16 IS committable since 2026-09-15");
        assert!(<Fp8 as crate::dyadic::Dyadic>::COMMITTED_CAST_CAPABLE);
        assert!(!zkml_reduction::cast::committed_bf16_on(), "this is the BASELINE arm");
        assert!(lp.attn.x2_cast.committed.is_none(), "attn.x2 took a committed discharge");
        assert!(lp.mlp.x3_cast.committed.is_none(), "layer.x3 took a committed discharge");
        assert!(lp.mlp.out_cast.committed.is_none(), "mlp.out took a committed discharge");

        // ---- (3) the map, pinned against the PROVER'S capture ---------------
        let t = &trajectories(&out, &fx)[0];
        assert_eq!(t.x2_wide, ac.x2_wide.host_view(), "x2_wide is the pre-round residual sum");
        assert_eq!(t.m, cap.mlp.out.host_view(), "M is the wide MLP block output");
        assert_eq!(t.x2, ac.x2.host_view(), "x2 is the MLP's input");
        assert_eq!(t.x, fx.x0, "layer 0's input is the embedding gather");
        // The ATTENTION sublayer's output, by subtraction. `x2_wide = x + attn`
        // is a RAW field add (`src/resident/model/faithful_inference.rs:1103-1104`) —
        // both addends sit on a common grid by construction, which is what
        // `scale::sum`/`guard_budget` enforce — and the proof splits it with
        // `split_sum_claim` (`src/resident/attn/sound.rs:447`). So the attacker
        // inverts the split with a subtraction and no scale knowledge at all.
        let attn_out: Vec<B> = (0..s * dm).map(|i| t.x2_wide[i] - t.x[i]).collect();
        assert_eq!(
            attn_out,
            ac.attn.host_view(),
            "the ATTENTION sublayer's exact output falls out of `attn.x2` minus the \
             layer input — at the arm where Wq/Wk/Wv/Wo all measure 0/96"
        );
        // ...and the MLP sublayer's, directly.
        assert_eq!(t.m, cap.mlp.out.host_view());

        // ---- (4) how much of it is INDEPENDENT ------------------------------
        // `mlp.xc = bf16(x2)` is the identity (`src/resident/mlp/sound.rs:1857`,
        // `xc_frac == x2_frac`), and `x3_wide = x2 + out_c`
        // (`src/resident/layer_sound.rs:127-129`). So of the four sites only TWO
        // carry information the other two do not.
        assert_eq!(
            targets_of::<Bf16>(&lp.mlp.mlp.cast.cast.revealed),
            t.x2,
            "mlp.xc is redundant with attn.x2"
        );
        let x3_wide = wide_of::<Bf16>(&lp.mlp.x3_cast.cast.revealed, cap.x3_frac);
        let out_c = targets_of::<Bf16>(&lp.mlp.out_cast.cast.revealed);
        let rebuilt: Vec<B> = (0..s * dm).map(|i| t.x2[i] + out_c[i]).collect();
        assert_eq!(rebuilt, x3_wide, "layer.x3 is redundant with attn.x2 and mlp.out");

        // ---- (5) THE RATE ---------------------------------------------------
        let independent = 2 * s * dm; // x2 and M, per layer
        eprintln!(
            "[M] complete arm, fine fixture: 4 Bf16 sites x {s}x{dm} = {} plaintext \
             scalars/layer/proof, {independent} of them independent (x2 and M); \
             attention weights recovered 0/96 at this same arm",
            4 * s * dm
        );
        assert_eq!(independent, 2 * s * dm);
    }

    /// **THE TREATMENT.** The same complete arm plus `ZKML_COMMITTED_BF16=1`,
    /// same fixture, same prompt: the four Bf16 sites are EMPTY, so §1's
    /// enumeration has nothing to read — `trajectories` cannot be built, the
    /// sublayer input/output pairs are not on the wire, and the one-proof
    /// fingerprint of §3 has no plaintext to compare. What is left of the
    /// finding's table is `logit_row` (row 5, no flag reads it) and the
    /// structural rows; the residual-stream rows 1-4 are closed.
    ///
    /// Pinned in both directions: the proof VERIFIES (an honest run at the arm
    /// that closes the channel is still a proof), and the model does not move
    /// (the logits at the SAME challenge point equal the baseline arm's, so the
    /// closure is bought with mantissa bits and nothing else).
    #[test]
    fn the_bf16_arm_closes_the_sublayer_map() {
        let _arm = complete();
        let fx = fine_fx(3);
        let base = prove(&fx);
        let out = {
            let _b = zkml_reduction::cast::CommittedBf16Override::on(true);
            prove(&fx)
        };
        let (s, dm) = (fx.dims.s(), fx.dims.dm());
        for l in 0..fx.dims.n_layers {
            let lp = layer_of(&out, l, fx.dims.n_layers);
            for (name, n, c) in [
                ("attn.x2", lp.attn.x2_cast.cast.revealed.len(), lp.attn.x2_cast.committed.is_some()),
                ("layer.x3", lp.mlp.x3_cast.cast.revealed.len(), lp.mlp.x3_cast.committed.is_some()),
                ("mlp.out", lp.mlp.out_cast.cast.revealed.len(), lp.mlp.out_cast.committed.is_some()),
            ] {
                assert_eq!(n, 0, "layer {l} {name}: still {n} plaintext scalars");
                assert!(c, "layer {l} {name}: not committed — the arm did not engage");
            }
            assert!(lp.mlp.mlp.cast.is_skipped(), "layer {l} mlp.xc: the identity cast must carry nothing");
            // The baseline, same prompt: the whole tensor, four times.
            let bl = layer_of(&base, l, fx.dims.n_layers);
            assert_eq!(bl.attn.x2_cast.cast.revealed.len(), s * dm);
        }
        // On the LOGITS themselves: `logits_value` is an evaluation at a point the
        // transcript derives after absorbing the (now bounded) exponent ledger.
        assert_eq!(out.logits, base.logits, "closing the channel must not move the model");
        eprintln!(
            "[M] complete arm + ZKML_COMMITTED_BF16, fine fixture: 4 Bf16 sites x {s}x{dm} = 0 \
             plaintext scalars/layer/proof (was {}); rows 1-4 of functional-extraction.md §1 CLOSED",
            4 * s * dm
        );
    }

    /// **THE COUNT.** Exact scalars per proof against unknowns per layer, at the
    /// fixture and at the reference shape. This is the number the distillation
    /// question turns on: how many honest proofs before the observed map
    /// over-determines the checkpoint's own parameter count.
    ///
    /// Over-determination is COUNTING, not recovery — the map is nonlinear in
    /// the weights (softmax, SiLU) and nothing here inverts it. What it settles
    /// is the information-theoretic side: past this many proofs the residual
    /// stream pins the weights up to the architecture's gauge, and every
    /// remaining obstacle is computational.
    #[test]
    fn the_functional_channel_over_determines_the_checkpoint_in_single_digit_proofs() {
        /// `(proofs to over-determine attention, proofs to over-determine the MLP)`,
        /// from the observation rate `S·d_model` per sublayer per proof.
        fn proofs(s: usize, dm: usize, df: usize, dh: usize, nq: usize, nkv: usize) -> (usize, usize) {
            let obs = s * dm; // one sublayer's output, per proof
            let attn_unknowns = 2 * nq * dm * dh + 2 * nkv * dm * dh; // Wq,Wo + Wk,Wv
            let mlp_unknowns = 3 * dm * df; // Wgate, Wup, Wdown
            (attn_unknowns.div_ceil(obs), mlp_unknowns.div_ceil(obs))
        }
        let d = fine_fx(0).dims;
        let (s, dm, df, dh) = (d.s(), d.dm(), d.df(), d.dh());
        let (fa, fm) = proofs(s, dm, df, dh, d.n_q_heads, d.n_kv_heads);
        // MEASURED, not assumed: one proof really does carry `S·d_model` exact
        // scalars on each of the two independent sites.
        let _arm = complete();
        let out = prove(&fine_fx(11));
        let t = &trajectories(&out, &fine_fx(11))[0];
        assert_eq!(t.x2.len(), s * dm);
        assert_eq!(t.m.len(), s * dm);

        // The reference shape (`reference-configuration`): Llama-3.2-1B,
        // seq 4096, L = 16, d_model 2048, d_ff 8192, d_head 64, 32 q / 8 kv.
        let (ra, rm) = proofs(4096, 2048, 8192, 64, 32, 8);
        eprintln!(
            "[M] proofs to over-determine ONE layer, by parameter count:\n\
             [M]   fine fixture S={s} dm={dm} df={df} dh={dh}: attention {fa}, MLP {fm}\n\
             [M]   reference    S=4096 dm=2048 df=8192 dh=64:  attention {ra}, MLP {rm}"
        );
        // The ratios are `2·d_head·(n_q+n_kv)/S` and `3·d_ff/S`: both IMPROVE
        // for the attacker as the sequence grows, so the reference shape is the
        // adversary's better one, not his worse one. That is the opposite
        // direction to #41's small-fixture inversion.
        assert_eq!((ra, rm), (2, 6), "the reference-shape count moved");
        assert!(
            ra.max(rm) < 10,
            "single-digit proofs over-determine a layer at reference: attention {ra}, MLP {rm}"
        );
        // Every layer is observed in the SAME proof, so depth costs the attacker
        // nothing: 6 proofs over-determine all 16 layers, not 6 per layer.
        assert_eq!(proofs(4096, 2048, 8192, 64, 32, 8), (ra, rm));
    }

    /// **FUNCTIONAL FINGERPRINTING.** "Is this the model you declared?" is
    /// answered by the plaintext trace alone, in ONE proof, with no weights and
    /// no statistics: an auditor holding the declared checkpoint re-runs it on
    /// the public prompt and compares the residual stream bit-for-bit.
    ///
    /// Two-directional, at the complete arm:
    ///
    /// * the SAME checkpoint on the same prompt reproduces the trace
    ///   bit-for-bit, so the test has no false positives;
    /// * a DIFFERENT checkpoint on the same prompt differs at the first
    ///   sublayer boundary, and how far it differs is measured.
    ///
    /// Plus the mutation the #32 template requires: corrupting one scalar of
    /// the attacker's reconstruction must kill the ground-truth pin. Without it
    /// "the trace equals the prover's capture" could be an artefact of reading
    /// the capture twice.
    ///
    /// **Not measured here: the one-weight-element floor.** `Owned`'s weight
    /// vectors are private and the only writer is `with_random_weights`, which
    /// reseeds all of them; reaching in would mean editing
    /// `src/resident/model/sound.rs`, which another branch owns this session.
    /// It is also the wrong sensitivity to care about — a fine-tune or a LoRA
    /// adapter perturbs every element, which is the arm below.
    #[test]
    fn one_honest_proof_fingerprints_the_checkpoint_from_the_trace_alone() {
        let _arm = complete();
        let base = fine_fx(5);
        let out_a = prove(&base);
        let ta = &trajectories(&out_a, &base)[0];

        // (a) determinism — the auditor's test has zero false positives.
        let out_a2 = prove(&fine_fx(5));
        let ta2 = &trajectories(&out_a2, &fine_fx(5))[0];
        assert_eq!(ta.m, ta2.m, "the same checkpoint must reproduce the trace exactly");
        assert_eq!(ta.x3, ta2.x3);

        // (b) a DIFFERENT checkpoint, SAME prompt: the embedding table is part
        // of the prompt here, so `x` is identical and every difference is the
        // weights'.
        let other = crate::resident::model::sound::tests::sound_fx_inputs()
            .with_random_weights(0x1234_5678)
            .with_prompt_ulp(5, 5);
        let out_c = prove(&other);
        let tc = &trajectories(&out_c, &other)[0];
        assert_eq!(ta.x, tc.x, "the two checkpoints ran the SAME prompt");
        let d2 = ta.x2.iter().zip(&tc.x2).filter(|(a, b)| a != b).count();
        let d3 = ta.x3.iter().zip(&tc.x3).filter(|(a, b)| a != b).count();
        eprintln!(
            "[M] two checkpoints, one prompt, ONE proof each: attn.x2 differs in \
             {d2}/{} scalars, layer.x3 in {d3}/{}",
            ta.x2.len(),
            ta.x3.len()
        );
        assert!(d2 > 0, "a different checkpoint must be distinguishable at x2");

        // (c) THE MUTATION. One scalar of the reconstruction, and the pin dies.
        let mut forged = ta.m.clone();
        forged[0] += B::from(1u64);
        assert_ne!(
            forged,
            out_a.caps[0].mlp.out.host_view(),
            "a one-scalar corruption of the reconstruction must break the \
             ground-truth pin — otherwise the pin is not pinning"
        );
    }

    /// **ACCUMULATION.** The Ligero column channel accumulates (fresh queries
    /// hit fresh positions, whole checkpoint in ~24 proofs); the activation
    /// channel accumulates in equations. This one accumulates in **input-domain
    /// coverage**, which is the currency distillation is denominated in: every
    /// proof contributes `S` fresh, never-repeated `(input, output)` pairs per
    /// sublayer, at points the previous proofs did not visit.
    ///
    /// The input SUBSPACE saturates almost at once (`S >= d_model` at reference,
    /// so one proof already spans it) — that is the uninteresting half. The half
    /// that keeps growing is the number of distinct points, and it grows
    /// linearly and without bound.
    #[test]
    fn the_functional_channel_accumulates_in_fresh_input_coverage() {
        let _arm = complete();
        const PROOFS: usize = 6;
        let mut seen: std::collections::BTreeSet<Vec<B>> = Default::default();
        let mut rows: Vec<B> = Vec::new();
        let (mut s, mut dm) = (0usize, 0usize);
        for p in 1..=PROOFS as u64 {
            let fx = fine_fx(p);
            let out = prove(&fx);
            let t = &trajectories(&out, &fx)[0];
            s = fx.dims.s();
            dm = fx.dims.dm();
            for r in 0..s {
                let row = &t.x2[r * dm..(r + 1) * dm];
                seen.insert(row.to_vec());
                rows.extend_from_slice(row);
            }
        }
        let n = rows.len() / dm;
        let rk = rank_of(&rows, n, dm);
        eprintln!(
            "[M] {PROOFS} proofs: {} distinct MLP input points of {} observed \
             (S={s} per proof), spanning rank {rk} of {dm}",
            seen.len(),
            n
        );
        assert_eq!(seen.len(), n, "every proof contributes FRESH input points — none repeat");
        assert_eq!(rk, dm, "the observed inputs span the whole d_model input space");
        // Contrast: the unembedding's channel is one scalar per proof
        // (`the_unembedding_is_not_revealed_and_yields_one_scalar_per_proof`),
        // so `PROOFS` proofs buy `PROOFS` equations there against
        // `PROOFS·S·d_model` here.
        assert!(n * dm > PROOFS, "the functional channel is {}x the head's", n * dm / PROOFS);
    }

    // #######################################################################
    // STEP 0 of `docs/findings/private-prompt.md` §G — **THE PROMPT ITSELF.**
    //
    // Everything above extracts the MODEL from an honest proof. This section
    // asks the other question: with the weights public and the prompt private,
    // what does ONE honest proof hand over about the PROMPT?
    //
    // The finding derives [D] three channels, each recovering every token by a
    // lookup into the PUBLIC embedding table. MEASURED here, one test each:
    //
    //   (a) `ModelSoundProof::attn_r[0]` — the layer-0 RMSNorm row scales, one
    //       per position, `r_i = round(2^k/rms(E[id_i]))|1` at the public
    //       exponent `k`: a function of the token at that position ALONE, and
    //       NO FLAG IN THIS TREE EMPTIES IT. CONFIRMED as a channel that
    //       survives every committed arm AND `ZKML_HIDE=x0,weights`; REFUTED
    //       as a dictionary — at `ROW_SCALE_TARGET_BITS = 6` it is a per-
    //       position BUCKET oracle worth `t + log2(R−1)` bits, `R` the table's
    //       row-norm spread.
    //   (b) `attn.x2`'s Bf16 reveal minus the requant QUOTIENT (not `z` — that
    //       is the recombination `q·D + rem`): `x0 = x2_wide − Σ_h q_h·2^-f`.
    //       CONFIRMED, every token bit-exact from ONE default-arm proof.
    //   (c) `mlp_table_inputs` — the layer-0 SwiGLU gather table, IN THE
    //       STATEMENT. REFUTED as a lookup: with `perm` it is the exact gate
    //       matrix, which is a PREFIX fingerprint, not a per-position read of
    //       `E`.
    //
    // The arm that matters is the last one: with every committed arm this tree
    // has AND hiding on, (b) and (c) are closed and (a) is untouched. Today's
    // flags buy no prompt privacy — they buy a coarser leak.
    // #######################################################################

    /// The shape the prompt attack is measured at, and **every number in it is
    /// forced by something**:
    ///
    /// * `vocab = 128 > S = 64`, so a recovered id is a choice out of 128 and
    ///   not out of `S` — the default fixture has `vocab == S == d_model == 4`,
    ///   at which a "lookup" is not a lookup.
    /// * `d_model = 128`, so a row's RMS is a fold of 128 values; at the default
    ///   `d_model = 4` the RMS is permutation-degenerate and the collision count
    ///   would be the fixture's, not the channel's.
    /// * **`n_s_vars + n_model_vars = 13` is the HIDING floor.** `LigeroPcs`
    ///   refuses a commitment that declares hiding and cannot get the full `K·T`
    ///   pad, which at `T = 342` means `n_vars >= 13` for every hidden tensor
    ///   (`tests/out_of_process_verify.rs:682-697`). `x0` is `S × d_model`, so
    ///   the toy fixture CANNOT carry a hiding proof at all — measured: every
    ///   arm verifies at `d_model = 16`, and every hiding arm fails. The
    ///   weights clear it too (fused Wk/Wv 13, MLP triple 15, `E` 14, Wq/Wo 14).
    /// * `d_head = 64` is a power of four (`stark::layer_ext` needs an exact
    ///   `1/√d` — see `circuit_dims`), and `n_q_heads · d_head == d_model`.
    fn prompt_dims() -> crate::resident::model::faithful_inference::InferenceDims {
        crate::resident::model::faithful_inference::InferenceDims {
            n_layers: 1,
            n_s_vars: 6,     // S = 64
            n_model_vars: 7, // d_model = 128 = n_q_heads · d_head
            n_ff_vars: 8,    // d_ff = 256
            n_dim_vars: 6,   // d_head = 64 (a power of four — see `circuit_dims`)
            n_q_heads: 2,
            n_kv_heads: 1,
            n_vocab_vars: 7, // vocab = 128
        }
    }

    /// **THE PROMPT FIXTURE.** A pseudo-random embedding table over the WHOLE
    /// vocabulary and a pseudo-random prompt drawn from it.
    ///
    /// [`SoundFxInputs::with_prompt_ulp`] cannot be used for a prompt attack:
    /// it writes only the first `S` columns of `E` and sets `ids = 0..S`, so
    /// the only non-zero rows of the table ARE the prompt and every id is its
    /// own position. A lookup against that table measures the fixture. Here
    /// every vocab row is drawn from the same `2^-5` grid — the grid
    /// [`fine_fx`] uses, which is what keeps `v_pre_frac` inside Design L's
    /// band so the committed cast arm can engage — and the ids are drawn from
    /// the whole vocabulary.
    ///
    /// ONE checkpoint across seeds (`with_random_weights` is seeded once), as
    /// everywhere else in this module.
    fn prompt_fx(seed: u64) -> SoundFxInputs {
        prompt_fx_at(seed, prompt_dims())
    }

    /// [`prompt_fx`] at an arbitrary layer count — the shared-α measurement
    /// needs `L = 2` to show the fraction tree's table side is paid per LAYER
    /// and not per proof.
    fn prompt_fx_at(
        seed: u64,
        dims: crate::resident::model::faithful_inference::InferenceDims,
    ) -> SoundFxInputs {
        use crate::dyadic::Dyadic;
        let mut fx = crate::resident::model::sound::tests::sound_fx_inputs_at(dims)
            .with_random_weights(0xA57E_C0DE);
        let (s, dm, vocab) = (fx.dims.s(), fx.dims.dm(), fx.dims.vocab());
        let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut nxt = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let ulp = f64::exp2(-5.0);
        let e: Vec<Fp8> =
            (0..dm * vocab).map(|_| Fp8::quantize((nxt() % 16) as f64 * ulp)).collect();
        let ids: Vec<usize> = (0..s).map(|_| (nxt() % vocab as u64) as usize).collect();
        let ef: Vec<B> = e.iter().map(|q| q.to_field::<B>()).collect();
        fx.x0 = (0..s)
            .flat_map(|i| (0..dm).map(move |k| (i, k)))
            .map(|(i, k)| ef[k * vocab + ids[i]])
            .collect();
        fx.x0_frac = crate::scale::leaf_frac(&ef).expect("fp8 leaf").get();
        fx.w_embed = e;
        fx.token_ids = ids;
        fx
    }

    /// The embedding table in field form — the PUBLIC parameter the attacker
    /// looks up into (`dm × vocab`, row-major over `dm`, per
    /// `sound_inference.rs:766-785`).
    fn embed_field(fx: &SoundFxInputs) -> Vec<B> {
        use crate::dyadic::Dyadic;
        fx.w_embed.iter().map(|q| q.to_field::<B>()).collect()
    }

    /// **THE PRIVATE-PROMPT PROVER.** `fx.prove()` with the two things the
    /// private-prompt configuration asks for and the fixture's own `prove()`
    /// does not do:
    ///
    /// * `row_scale_bits = Some(ROW_SCALE_TARGET_BITS)` — the row scales are
    ///   DERIVED BY THE FORWARD from the activations
    ///   ([`SeqInput::row_scale_bits`], the production path
    ///   `zkml_prove_to_file.rs:85` takes), instead of the fixture's
    ///   placeholder `r = 1`. At `r = 1` channel (a) is vacuous — which is a
    ///   property of the FIXTURE and not a defence, and is why every other test
    ///   in this module can ignore the row scales.
    /// * `hiding = HidingPolicy::new(weights, x0)` — stated rather than read
    ///   off `ZKML_HIDE`, because this suite runs in parallel and an
    ///   environment mutation is process-global (the same reason every arm here
    ///   is a thread-local override).
    fn prove_private(fx: &SoundFxInputs, hide: (bool, bool)) -> ModelSoundOutcome {
        use zkml_verifier::sound_inference::HidingPolicy;
        let weights = fx.weights();
        let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
        let seq = crate::resident::model::sound::SeqInput {
            x0: &fx.x0,
            weights: &weights,
            final_rf: fx.head_rf(),
            attn_r: &fx.attn_r,
            mlp_rf: &mlp_rf,
            ids: &fx.token_ids,
            prompt_len: fx.prompt_len,
            row_scale_bits: Some(crate::scale::ROW_SCALE_TARGET_BITS),
            eos_ids: &[],
            generate: None,
        };
        let (mut outs, committed) = crate::resident::model::sound::prove_model_sound_batch_spill(
            &fx.pcs,
            &[seq],
            fx.x0_frac,
            fx.field_weights(),
            embed_field(fx),
            {
                use crate::dyadic::Dyadic;
                fx.w_unemb.iter().map(|q| q.to_field::<B>()).collect()
            },
            &fx.rope_cfg,
            fx.dims,
            fx.label,
            false,
            false,
            None,
            HidingPolicy::new(hide.0, hide.1),
        );
        let mut out = outs.pop().expect("one sequence in, one outcome out");
        out.committed = committed;
        assert!(out.verified, "the fixture must produce an HONEST, VERIFYING proof");
        out
    }

    /// **THE PROVER'S OWN ROW-SCALE RULE, one row at a time.**
    ///
    /// `scale::rmsnorm_row_scales` (`zkml-reduction/src/scale.rs:717-756`) is
    /// `r_i = fixed_point_to_field(false, (round(2^k / rms_i).max(1) | 1), k)`
    /// with `rms_i = row_rms(x, frac)[i]` — reproduced here EXACTLY, including
    /// the odd-forcing `| 1` and the `row_rms` f64 fold, because an attack that
    /// recomputed the rsqrt its own way would measure its own arithmetic.
    ///
    /// `k` is the site's PUBLIC exponent: `row_scale_frac` picks the smallest
    /// one that leaves every row `ROW_SCALE_TARGET_BITS` significant bits, and
    /// the verifier already reads it off the vector as `scale::leaf_frac`
    /// (`resident::model::sound::validate_exponents` recomputes
    /// `n1 = rowscale(x_frac, leaf_frac(attn_r[l]))`). So the attacker takes it
    /// from the proof and needs to predict nothing.
    fn row_scale_at(row: &[B], frac: u32, k: u32) -> B {
        let rms = crate::scale::row_rms(row, crate::scale::Frac(frac), 1, row.len())[0];
        let two_k = 2f64.powi(k as i32);
        let scale = if rms > 0.0 { two_k / rms } else { two_k };
        let rm = (scale.round().max(1.0) as u64) | 1;
        fixed_point_to_field::<B>(false, rm, k)
    }

    /// The attacker's dictionary: `vocab` row scales, computed from the PUBLIC
    /// embedding table at the proof's own `x0_frac` and `k`. `O(vocab·d_model)`
    /// once per proof — 2.6·10^8 multiply-adds at the reference shape, seconds.
    fn row_scale_dictionary(ef: &[B], x0_frac: u32, dm: usize, vocab: usize, k: u32) -> Vec<B> {
        (0..vocab)
            .map(|t| {
                let row: Vec<B> = (0..dm).map(|j| ef[j * vocab + t]).collect();
                row_scale_at(&row, x0_frac, k)
            })
            .collect()
    }

    /// Candidate ids per position from a per-position dictionary key, plus the
    /// tally the measurement prints: `(candidates, uniquely recovered, in-set)`.
    ///
    /// `in_set` is the SOUNDNESS of the attack — the true id must always be a
    /// candidate, or the dictionary is not reproducing the prover's arithmetic
    /// and every other number here is noise.
    fn lookup(keys: &[B], dict: &[B], ids: &[usize]) -> (Vec<usize>, usize, bool) {
        let mut sizes = Vec::with_capacity(keys.len());
        let (mut uniq, mut in_set) = (0usize, true);
        for (i, key) in keys.iter().enumerate() {
            let cands: Vec<usize> = (0..dict.len()).filter(|&t| dict[t] == *key).collect();
            in_set &= cands.contains(&ids[i]);
            if cands.len() == 1 {
                uniq += 1;
            }
            sizes.push(cands.len());
        }
        (sizes, uniq, in_set)
    }

    /// **GATE 2 OF `ZKML_PRIVACY_PROFILE`: `private-weights` EMPTIES EVERY
    /// REVEAL LIST AND HIDES EVERY WEIGHT COMMITMENT.**
    ///
    /// The profile's whole claim, asserted against a real proof rather than
    /// against the bundle table: ONE knob
    /// (`zkml_reduction::privacy_profile::ProfileOverride`, standing in for
    /// `ZKML_PRIVACY_PROFILE=private-weights` because this suite runs in
    /// parallel) and every plaintext activation channel this tree has a flag for
    /// is empty. The arms are NOT set individually here — that is the point; the
    /// sibling `prompt_recovery_a_the_row_scales_survive_every_arm_and_hiding`
    /// sets all six by hand and is what this is checked against.
    ///
    /// The census is [`prompt_dims`], for the reason recorded there: hiding
    /// needs `n_vars >= 13` on every hidden tensor, so the default fixture
    /// (`d_model = 2^2`) cannot carry a hiding proof at all and would gate
    /// nothing.
    ///
    /// **`attn_r[0]` is deliberately NOT asserted empty.** No flag in this tree
    /// empties it, `private-weights` included, and a gate that pretended
    /// otherwise would be this module's own finding contradicted by its own
    /// test — see the sibling test's measurement of channel (a).
    #[test]
    fn the_private_weights_profile_empties_every_reveal_list() {
        use zkml_verifier::profile::Profile;
        let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
        // **THE SIZE GATE ONLY**, and it is not a hole in this gate. The
        // committed cast's honest threshold is `COMMITTED_CAST_MIN_VARS` = 18
        // and the census fixture's largest site is 14; `size_gate` lowers the
        // shape test and leaves the VERSION to the profile, so this test still
        // fails if `private-weights` stops asking for the committed cast.
        // (`privacy_profile::tests::a_profile_drives_every_reader` is where the
        // version itself is pinned to the bundle.)
        let _c = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
        assert_eq!(
            zkml_reduction::cast::committed_cast_version(),
            2,
            "the profile, not the override, must be supplying the cast version"
        );

        // The hiding half comes from the BUNDLE, not from a literal: if
        // `Profile::PrivateWeights` stopped hiding the weights this gate would
        // stop asking for it, which is what the assert below is for.
        assert_eq!(
            Profile::PrivateWeights.hiding(),
            (true, true),
            "the `private-weights` bundle hides the WEIGHTS and, since issue #99 D1, `x0` — whose \
             rows are rows of the private embedding table; the prompt stays PUBLIC \
             (`ZKML_PRIVATE_PROMPT` is the `private-prompt` row), and the prover below is handed \
             exactly this pair"
        );

        let fx = prompt_fx(23);
        let out = prove_private(&fx, Profile::PrivateWeights.hiding());
        let st = fx.statement(&out);
        let lp = layer_of(&out, 0, fx.dims.n_layers);

        // ---- every WEIGHT COMMITMENT hides ---------------------------------
        assert!(st.hiding.weights(), "the weight commitments must be HIDING under this profile");
        assert!(st.hiding.x0(), "…and `x0` too (issue #99 D1: its rows are private weights)");
        assert!(st.token_ids.is_some(), "…while the prompt stays public: that is `private-prompt`'s row");

        // ---- every REVEAL LIST is empty ------------------------------------
        for h in 0..fx.dims.n_q_heads {
            let hp = &lp.attn.heads[h];
            assert!(hp.requant.z.is_empty(), "head {h}: `requant.z` is still revealed");
            assert!(hp.requant_c.is_some(), "head {h}: the committed requant did not engage");
            assert!(hp.wide_exp.is_empty(), "head {h}: `wide_exp` is still revealed");
            assert!(
                hp.q_cast.cast.revealed.is_empty(),
                "head {h}: the `q_roped` cast is still revealed"
            );
        }
        for (g, kv) in lp.attn.kv.iter().enumerate() {
            assert!(kv.k_cast.cast.revealed.is_empty(), "kv {g}: `k_roped` still revealed");
            assert!(kv.v_cast.cast.revealed.is_empty(), "kv {g}: `v_pre` still revealed");
        }
        assert!(lp.attn.n1_cast.cast.revealed.is_empty(), "`attn.n1_wide` still revealed");
        // The three Bf16 residual-stream sites. `mlp.xc` is the identity cast
        // the committed arm SKIPS, which is why this is three and not four —
        // `cast::committed_bf16_on`.
        assert!(
            lp.attn.x2_cast.cast.revealed.is_empty() && lp.attn.x2_cast.committed.is_some(),
            "bf16 site `attn.x2` still revealed"
        );
        assert!(lp.mlp.x3_cast.cast.revealed.is_empty(), "bf16 site `layer.x3` still revealed");
        assert!(lp.mlp.out_cast.cast.revealed.is_empty(), "bf16 site `mlp.out` still revealed");
        assert!(lp.mlp.mlp.h_cast.cast.revealed.is_empty(), "`mlp.h` still revealed");
        // The MLP gather's permutation, and the statement table it indexes: at
        // `ZKML_COMMITTED_MLP_LOOKUP=2` the table is the DERIVED 256-code one,
        // a function of the SiLU format rather than of the run.
        assert!(lp.mlp.mlp.lookup.lookup.perm.is_empty(), "the MLP `perm` reveal did not close");
        assert!(
            st.layers[0].mlp_table_inputs.len()
                <= crate::resident::mlp::sound::SILU_TABLE_LEN,
            "the statement's gather table is {} entries, not the derived one",
            st.layers[0].mlp_table_inputs.len()
        );
    }

    /// Peak RSS in bytes, from `/proc/self/status`'s `VmHWM`. `None` off Linux.
    fn vm_hwm() -> Option<usize> {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let l = s.lines().find(|l| l.starts_with("VmHWM:"))?;
        Some(l.split_whitespace().nth(1)?.parse::<usize>().ok()? * 1024)
    }

    /// Reset the kernel's peak-RSS watermark to the CURRENT RSS, so the next
    /// [`vm_hwm`] is this arm's peak and not the whole process's. `ftree_bench`'s
    /// `rss` does the same thing for the same reason: `VmHWM` is monotone, so two
    /// arms in one process would otherwise report one number twice.
    fn clear_rss_peak() {
        let _ = std::fs::write("/proc/self/clear_refs", "5");
    }

    /// **THE SHARED-α ARM AGAINST THE PER-BLOCK TREE, ONE SHAPE, ONE BINARY,
    /// ONE KNOB** — `ZKML_WEXP_SHARED_ALPHA`, `wire::VERSION` 24.
    ///
    /// Both arms are `private-weights` (so the committed wide-exp and its
    /// fraction tree are both live); the ONLY difference is whether α — and
    /// therefore the tree's `O(|table|)` TABLE SIDE — is squeezed per causal
    /// block or once per LAYER.
    ///
    /// **`wire::VERSION` 25: the shared arm is `SHARED_ALPHA_INSTANCES` = 2
    /// independent α's**, because one was `2^-97.5` at the reference layer and
    /// below the `2^-100` floor. So it pays two table sides per layer, two
    /// witness sides per block and two sets of lookup-point column openings, and
    /// this row is the two-α row. Against the one-α row it replaced, measured
    /// the same way on the same tree (2026-09-21; the box carried foreign load
    /// in BOTH windows, so read the WITHIN-RUN ratio and not the wall):
    /// `.zkp` at L=1 `29 286 550 -> 35 637 994 B` (**1.22x larger**), at L=2
    /// `56 796 725 -> 69 533 547 B` (**1.22x larger**), and the shared ÷
    /// per-block byte ratio `0.5227x -> 0.6363x` — i.e. the arm still deletes
    /// **1.57x** of the per-block wire where one α deleted 1.91x. The prove and
    /// verify ratios against the same per-block control moved `0.174x -> 0.215x`
    /// and `0.168x -> 0.192x`: **1.24x and 1.14x more of the control's work**.
    ///
    /// # THE DENOMINATORS, NAMED
    ///
    /// Identical to [`the_two_profiles_are_measured_against_each_other`]'s, and
    /// for the same reasons: **prove** is whole-proof wall including the witness
    /// and the weight commits; **verify** is the in-process reduction, no file
    /// and no decode; **bytes** is `proof_wire::write_proof_file`; **RSS** is
    /// `VmHWM` with the watermark cleared immediately before each arm, so it is
    /// that arm's peak and not the process's. Shape is [`prompt_dims`] —
    /// `S = 64`, `d_model = 128`, `d_ff = 256`, `vocab = 128`, 2 q-heads — at
    /// `L = 1` and again at `L = 2`.
    ///
    /// # WHY `L = 2` IS HERE
    ///
    /// The whole claim of the arm is that the table side is paid **per layer**,
    /// not per block and not per proof. At `L = 1` those two are the same
    /// sentence. At `L = 2` they are not: the proof must carry exactly TWO
    /// shared table sides, and the per-layer table cost must therefore DOUBLE
    /// while the per-block arm's octuples. That is asserted, not just printed.
    ///
    /// **NOT a reference-shape number.** `S = 64` against 4096 is six octaves
    /// and the causal cover here is 4 blocks × 2 heads = 8 per layer against
    /// 4 × 32 = 128. The reference derivation is `DISCHARGE_FLOOR.md` §8.11.6;
    /// the reference-shape measurement is owed to the box.
    fn measure_shared_alpha_arm(
        fx: &SoundFxInputs,
        shared: bool,
        tag: &str,
    ) -> (f64, f64, usize, usize, usize) {
        use zkml_verifier::profile::Profile;
        let _pr = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
        let _c = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
        let _s = zkml_reduction::committed_wide_exp::WexpSharedAlphaOverride::on(shared);
        clear_rss_peak();
        let t = std::time::Instant::now();
        let out = prove_private(fx, Profile::PrivateWeights.hiding());
        let pw = t.elapsed().as_secs_f64();
        let st = fx.statement(&out);
        let t = std::time::Instant::now();
        assert!(
            zkml_reduction::verifier_boundary::verify_sound_inference(&st, &out.proof),
            "shared={shared}: the honest proof must VERIFY, or nothing here is a measurement"
        );
        let vw = t.elapsed().as_secs_f64();
        let sides = out.proof.layers.iter().filter(|l| l.attn.wexp_shared.is_some()).count();
        assert_eq!(
            sides,
            if shared { fx.dims.n_layers } else { 0 },
            "shared={shared}: exactly one table side per LAYER, or none at all"
        );
        let f = std::env::temp_dir()
            .join(format!("zkml_wexp_shared_{}_{tag}_{shared}.zkp", std::process::id()));
        let by = zkml_reduction::proof_wire::write_proof_file(&f, &st, &out.proof)
            .expect("write the .zkp");
        let _ = std::fs::remove_file(&f);
        (pw, vw, by, vm_hwm().unwrap_or(0), sides)
    }

    fn compare_shared_alpha_pair(n_layers: usize, tag: &str) {
        let fx = if n_layers == 1 {
            prompt_fx(5)
        } else {
            let dims = crate::resident::model::faithful_inference::InferenceDims {
                n_layers,
                ..prompt_dims()
            };
            prompt_fx_at(5, dims)
        };
        let a = measure_shared_alpha_arm(&fx, false, tag);
        let b = measure_shared_alpha_arm(&fx, true, tag);
        if n_layers == 2 {
            assert_eq!(b.4, 2, "L=2 must carry exactly TWO shared table-side objects, one per layer");
        }
        eprintln!(
            "[M] ZKML_WEXP_SHARED_ALPHA ({tag}) at prompt_dims (S=64 d_model=128 d_ff=256 \
             vocab=128 H=2 L={n_layers}), profile=private-weights, release:\n\
             \x20   per-block tree  prove {:.3} s   verify {:.3} s   .zkp {} B   peak RSS {} B\n\
             \x20   shared-alpha    prove {:.3} s   verify {:.3} s   .zkp {} B   peak RSS {} B\n\
             \x20   ratio (shared/per-block)  prove {:.3}x   verify {:.3}x   bytes {:.4}x   \
             RSS {:.3}x",
            a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3,
            b.0 / a.0, b.1 / a.1, b.2 as f64 / a.2 as f64, b.3 as f64 / a.3.max(1) as f64
        );
        assert!(
            b.2 < a.2,
            "the shared arm deletes `blocks - 2` table sides per layer and adds a second \
             instance; at this shape it cannot come out larger. L={n_layers} ({tag}) {} -> {} B",
            a.2, b.2
        );
    }

    #[test]
    fn the_shared_alpha_arm_is_measured_against_the_per_block_tree() {
        compare_shared_alpha_pair(1, "l1_r1");
    }

    #[test]
    fn the_shared_alpha_arm_is_measured_against_the_per_block_tree_l1_rep2() {
        compare_shared_alpha_pair(1, "l1_r2");
    }

    #[test]
    fn the_shared_alpha_arm_is_measured_against_the_per_block_tree_l1_rep3() {
        compare_shared_alpha_pair(1, "l1_r3");
    }

    #[test]
    fn the_shared_alpha_arm_is_measured_against_the_per_block_tree_l2() {
        compare_shared_alpha_pair(2, "l2");
    }

    /// **GATE 6: `open` AGAINST `private-weights`, ONE SHAPE, ONE BINARY, ONE
    /// KNOB — the first apples-to-apples profile comparison in this tree.**
    ///
    /// Every privacy number before this was one family moved against a fixed
    /// rest (`DISCHARGE_FLOOR.md` §8.11), and each of those had its own fixture,
    /// its own box and its own denominator. This is the whole bundle, both
    /// arms, in one process, at one shape, alternating.
    ///
    /// # THE DENOMINATORS, NAMED
    ///
    /// * **prove** is `prove_model_sound_batch_spill` wall INCLUDING the
    ///   witness and the weight commits — the whole-proof convention, NOT the
    ///   prove-only one, because `setup.commit` is exactly where a hiding pad is
    ///   paid and a prove-only figure would exclude half of what this profile
    ///   buys.
    /// * **verify** is `verifier_boundary::verify_sound_inference` wall on the
    ///   resident proof: no file, no streaming, no decode. An out-of-process
    ///   auditor pays a decode on top, which is `zkml_verify_file`'s
    ///   `stream:` line and is not in this number.
    /// * **bytes** is `proof_wire::write_proof_file` — the `.zkp` as shipped.
    /// * **shape** is [`prompt_dims`]: `S = 64`, `d_model = 128`, `d_ff = 256`,
    ///   `vocab = 128`, ONE layer. It is the smallest fixture that can carry a
    ///   hiding proof at all (`n_vars >= 13` at `T = 342`).
    ///
    /// # WHAT IT IS NOT
    ///
    /// **Not a reference-shape number and not quotable as one.** `S = 64`
    /// against the reference `4096` is six octaves; the committed families'
    /// share of the wall moves with `n_vars`, and the committed CAST is running
    /// under `CommittedCastOverride::size_gate` here because its honest
    /// threshold is `2^18` and this fixture's largest site is `2^14` — so the
    /// cast arm is exercised, not priced. The ratio below is what the bundle
    /// costs AT THIS SHAPE. What it is for is the shape of the answer and the
    /// method; the reference-shape measurement is owed to the box.
    ///
    /// `min of 3` on each of the three axes, alternating arms, in one process.
    fn compare_two_profiles_once(tag: &str) {
        use zkml_verifier::profile::Profile;
        let fx = prompt_fx(5);
        let row = |p: Profile| -> (f64, f64, usize) {
            let _pr = zkml_reduction::privacy_profile::ProfileOverride::on(p);
            let _c = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
            let t = std::time::Instant::now();
            let out = prove_private(&fx, p.hiding());
            let pw = t.elapsed().as_secs_f64();
            let st = fx.statement(&out);
            let t = std::time::Instant::now();
            assert!(
                zkml_reduction::verifier_boundary::verify_sound_inference(&st, &out.proof),
                "{}: the honest proof must VERIFY, or nothing below is a measurement",
                p.name()
            );
            let vw = t.elapsed().as_secs_f64();
            let f = std::env::temp_dir()
                .join(format!("zkml_profile_{}_{tag}_{}.zkp", std::process::id(), p.name()));
            let by = zkml_reduction::proof_wire::write_proof_file(&f, &st, &out.proof)
                .expect("write the .zkp");
            let _ = std::fs::remove_file(&f);
            (pw, vw, by)
        };
        let o = row(Profile::Open);
        let w = row(Profile::PrivateWeights);
        eprintln!(
            "[M] ZKML_PRIVACY_PROFILE ({tag}) at prompt_dims (S=64 d_model=128 d_ff=256 vocab=128 L=1), \
             release:\n\
             \x20   open            prove {:.3} s   verify {:.3} s   .zkp {} B\n\
             \x20   private-weights prove {:.3} s   verify {:.3} s   .zkp {} B\n\
             \x20   ratio           prove {:.2}x     verify {:.2}x     bytes {:.2}x",
            o.0, o.1, o.2, w.0, w.1, w.2,
            w.0 / o.0, w.1 / o.1, w.2 as f64 / o.2 as f64
        );
        assert_ne!(o.2, w.2, "the two profiles produced the same `.zkp` size -- one arm did not engage");
    }

    #[test]
    fn the_two_profiles_are_measured_against_each_other() {
        compare_two_profiles_once("r1");
    }

    #[test]
    fn the_two_profiles_are_measured_against_each_other_rep2() {
        compare_two_profiles_once("r2");
    }

    #[test]
    fn the_two_profiles_are_measured_against_each_other_rep3() {
        compare_two_profiles_once("r3");
    }

    /// **CHANNEL (a) — THE ROW SCALES, WITH EVERY ARM ON AND HIDING ON.**
    ///
    /// The thesis of `docs/findings/private-prompt.md` in one test: switch on
    /// every committed arm this tree has — `ZKML_COMMITTED_WIDE_EXP`,
    /// `_CAST`, `_REQUANT`, `_MLP_LOOKUP=2`, `_MLP_H`, `_BF16` — AND
    /// `ZKML_HIDE=x0,weights`, so that channels (b) and (c) are CLOSED
    /// (asserted here, in both directions), and `ModelSoundProof::attn_r[0]`
    /// still publishes a per-position function of the token alone. No flag in
    /// this tree empties it.
    ///
    /// **What it is worth is LESS than §A row 3 claims, and that is measured
    /// here rather than argued.** The row scale is `round(2^k/rms)|1` at
    /// `ROW_SCALE_TARGET_BITS = 6`, so it carries `t + log2(R−1)` bits — see
    /// `prompt_recovery_a_the_row_scale_resolution_is_bounded_by_the_target_bits`
    /// for the bound and the sweep. At this fixture that is 13 distinct scales
    /// over 128 vocab rows: every position is narrowed, 2 of 64 uniquely. It is
    /// an exact, free, per-position BUCKET oracle, not the dictionary row 3
    /// derives — and a bucket oracle is still a prompt leak with no flag.
    ///
    /// # What closes it, and what it costs
    ///
    /// The row scales must become COMMITTED values. They are ordinary field
    /// elements over Goldilocks, so they are Ligero-committable with no
    /// arithmetic obstacle — unlike the four Bf16 residual-stream sites, which
    /// is why this is size M and row 5 of §A is size L. `ZKML_ROWSCALE_CERT`
    /// does NOT do it: it CERTIFIES `r_i = 1/√(mean x²)` by revealing
    /// `sum_sq` — 8 B/row, `src/rowscale_certify.rs:26-30, 49-51` — which is a
    /// FINER plaintext function of the same token (measured below: `sum_sq` is
    /// injective on this fixture's vocabulary where the rounded `r` is not).
    /// Turning the certificate on without committing its reveal makes this
    /// channel sharper, not safer.
    ///
    /// Price, reference shape (L=16, S=4096), denominators named:
    /// `(2L+1)·S = 135 168` scalars = **1.031 MiB/proof** of plaintext today
    /// (`src/resident/model/sound.rs:92`). Committed: one `2^17` column per
    /// proof holds all three vectors, `2^17 × 55 ns ≈ 0.007 s` commit
    /// (`DISCHARGE_FLOOR.md` §3.1 `[M]`) and ONE opening at `n_vars` 17 ≈
    /// **0.32 MB** (`private-prompt.md` §E `[D]`), against a ≈58 GiB `.zkp` —
    /// `+0.0005 %` of the wire and `−1.031 MiB` of reveal. The CERTIFICATE's
    /// `sum_sq` is another `(2L+1)·S` field elements that must be committed with
    /// it, doubling that, plus its degree-3 sum-check per site. Size M, and the
    /// cheapest item in §E's table by two orders of magnitude.
    #[test]
    fn prompt_recovery_a_the_row_scales_survive_every_arm_and_hiding() {
        let _w = crate::committed_wide_exp::CommittedWideExpOverride::on(true);
        let _c = zkml_reduction::cast::CommittedCastOverride::on(4);
        let _r = zkml_reduction::committed_requant::CommittedRequantOverride::on(true);
        let _lk = zkml_reduction::resident::mlp::sound::CommittedMlpLookupOverride::on(2);
        let _h = zkml_reduction::resident::mlp::sound::CommittedMlpHOverride::on(true);
        let _b = zkml_reduction::cast::CommittedBf16Override::on(true);

        let fx = prompt_fx(11);
        let (s, dm, vocab) = (fx.dims.s(), fx.dims.dm(), fx.dims.vocab());
        let out = prove_private(&fx, (true, true));
        let st = fx.statement(&out);
        let lp = layer_of(&out, 0, fx.dims.n_layers);

        // ---- (4) THE NEGATIVE CONTROL: (b) and (c) really are closed --------
        assert!(st.hiding.x0() && st.hiding.weights(), "the proof must be a HIDING one");
        for h in 0..fx.dims.n_q_heads {
            let hp = &lp.attn.heads[h];
            assert!(hp.requant.z.is_empty(), "requant.z still revealed — (b) is not closed");
            assert!(hp.requant_c.is_some(), "the committed requant did not engage");
            assert!(hp.wide_exp.is_empty(), "wide_exp still revealed");
        }
        assert!(
            lp.attn.x2_cast.cast.revealed.is_empty() && lp.attn.x2_cast.committed.is_some(),
            "attn.x2 still revealed — (b) is not closed"
        );
        assert!(lp.mlp.x3_cast.cast.revealed.is_empty(), "layer.x3 still revealed");
        assert!(lp.mlp.out_cast.cast.revealed.is_empty(), "mlp.out still revealed");
        assert!(lp.mlp.mlp.lookup.lookup.perm.is_empty(), "the MLP perm reveal did not close");
        // Channel (c): at `ZKML_COMMITTED_MLP_LOOKUP=2` the statement's gather
        // table is the DERIVED 256-code table — a function of the SiLU format
        // and one shift, not of the prompt. `prompt_recovery_c_*` measures the
        // default arm, where it is the deduplicated gate set.
        assert!(
            st.layers[0].mlp_table_inputs.len() <= crate::resident::mlp::sound::SILU_TABLE_LEN
                && s * fx.dims.df() > crate::resident::mlp::sound::SILU_TABLE_LEN,
            "the statement table is {} entries, not the derived 256-code table (255 distinct, \
             `FLAGS.md:149`) — (c) is not closed",
            st.layers[0].mlp_table_inputs.len()
        );

        // ---- (1) CHANNEL (a), against that same proof ----------------------
        let r0 = &out.proof.attn_r[0];
        assert_eq!(r0.len(), s, "one row scale per position");
        assert!(
            r0.iter().any(|&v| v != B::from(1u64)),
            "the row scales are the IDENTITY — the fixture, not the protocol, and \
             this measurement would be vacuous"
        );
        let k = crate::scale::leaf_frac(r0).expect("a positive dyadic row scale").get();
        let ef = embed_field(&fx);
        let dict = row_scale_dictionary(&ef, fx.x0_frac, dm, vocab, k);
        // The attack is SOUND: the dictionary reproduces the prover's own row
        // scale bit-exactly at every position it actually holds.
        for i in 0..s {
            assert_eq!(
                dict[fx.token_ids[i]], r0[i],
                "position {i}: the public table does not reproduce `attn_r[0][{i}]` — the \
                 rule in `row_scale_at` is not the rule the prover ran"
            );
        }
        let (sizes, uniq, in_set) = lookup(r0, &dict, &fx.token_ids);
        assert!(in_set, "the true id must be a candidate at every position");
        let distinct: std::collections::BTreeSet<B> = dict.iter().copied().collect();
        let collided = vocab - distinct.len();
        let worst = sizes.iter().copied().max().unwrap_or(0);
        let mean = sizes.iter().sum::<usize>() as f64 / s as f64;
        eprintln!(
            "[M] channel (a), EVERY committed arm + ZKML_HIDE=x0,weights: {uniq}/{s} positions \
             recovered UNIQUELY, {}/{s} narrowed to fewer than vocab {vocab} candidates \
             (bucket {}..{worst}, mean {mean:.1}); dictionary: {} distinct row scales over \
             {vocab} vocab rows, {collided} of them sharing a scale with another row",
            sizes.iter().filter(|&&n| n < vocab).count(),
            sizes.iter().min().copied().unwrap_or(0),
            distinct.len(),
        );
        // The channel's RESOLUTION, which is what decides whether this is a
        // dictionary or a bucket oracle at a real vocabulary. `r ∈ [2^t,
        // 2^t·(rms_max/rms_min)]` with `t = ROW_SCALE_TARGET_BITS = 6` by
        // `row_scale_frac`'s choice of `k`, and only ODD magnitudes occur, so
        // the channel carries at most `log2(rms spread) + 5` bits per position
        // and the expected bucket at vocab 128 256 is `vocab / #distinct` [D].
        let mags: Vec<u64> = dict
            .iter()
            .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, k, 62).expect("dyadic").1)
            .collect();
        let (lo, hi) = (mags.iter().min().unwrap(), mags.iter().max().unwrap());
        eprintln!(
            "[M] channel (a) RESOLUTION: k = {k}, row-scale magnitudes span {lo}..{hi} \
             (ROW_SCALE_TARGET_BITS = {}), i.e. <= {:.1} bits/position; at vocab 128 256 that \
             is a bucket of ~{:.0} tokens per position [D], not a unique id",
            crate::scale::ROW_SCALE_TARGET_BITS,
            ((hi - lo + 1) as f64 / 2.0).log2().max(0.0),
            128256.0 / ((hi - lo + 1) as f64 / 2.0).max(1.0),
        );

        // ---- what `ZKML_ROWSCALE_CERT` would add ---------------------------
        // The certificate's reveal is `sum_sq[i] = Σ_c x[i][c]²` at 8 B/row
        // (`rowscale_certify.rs:26-30`), which is the UNROUNDED version of the
        // same per-token function. Arithmetic only — no proof is taken at the
        // flag, because it is env-only and this suite runs in parallel.
        let sumsq: Vec<B> = (0..vocab)
            .map(|t| (0..dm).map(|j| ef[j * vocab + t] * ef[j * vocab + t]).sum())
            .collect();
        let dsum: std::collections::BTreeSet<B> = sumsq.iter().copied().collect();
        eprintln!(
            "[M] channel (a) under ZKML_ROWSCALE_CERT=1: the certificate REVEALS `sum_sq`, \
             {} distinct values over {vocab} vocab rows against the rounded scale's {} — the \
             certificate SHARPENS this channel; committing `r` without committing `sum_sq` \
             closes nothing",
            dsum.len(),
            distinct.len(),
        );
        assert!(
            dsum.len() >= distinct.len(),
            "sum_sq cannot be coarser than a rounding of itself"
        );
        // THE GATE: the unmitigated protocol leaks. Each position is narrowed to
        // strictly fewer than `vocab` candidates from the row scales ALONE, with
        // every defence this tree has switched on.
        assert!(
            sizes.iter().all(|&n| n < vocab),
            "channel (a) narrowed NOTHING — the finding's row 3 would be refuted"
        );
    }

    /// **CHANNEL (a) IS CLOSED — `ZKML_COMMITTED_ROWSCALE=1`.**
    ///
    /// The flip side of
    /// [`prompt_recovery_a_the_row_scales_survive_every_arm_and_hiding`], which
    /// stays in the tree as the CONTROL: without the flag the bucket oracle is
    /// live, with it there is nothing to read. Same fixture, same prover, same
    /// hiding policy, one knob.
    ///
    /// The attack the control runs is a lookup into `attn_r[0]`. Under the arm
    /// that vector is EMPTY on the wire, so the attack has no keys — asserted
    /// here rather than argued, because "the bytes are gone" is exactly the kind
    /// of claim this repository has had to retract when it was only prose.
    ///
    /// The residue is stated too, and it is one scalar: `final_rf[out.pos]`
    /// (`SoundHeadProof::rowscale_out`), which the argmax claim is stated in.
    /// It is a function of the whole causal PREFIX, not of one token, so it is
    /// not a per-position oracle at all — §A row 15's class, not row 3's.
    #[test]
    fn prompt_recovery_a_the_committed_arm_leaves_nothing_to_look_up() {
        use zkml_reduction::committed_rowscale::CommittedRowscaleOverride;
        let fx = prompt_fx(11);
        let (s, vocab) = (fx.dims.s(), fx.dims.vocab());

        // ---- THE CONTROL: the plaintext arm, same fixture, same hiding -------
        let plain = {
            let _o = CommittedRowscaleOverride::on(false);
            prove_private(&fx, (true, true))
        };
        assert_eq!(plain.proof.attn_r[0].len(), s, "CONTROL: one plaintext row scale per position");
        let k = crate::scale::leaf_frac(&plain.proof.attn_r[0])
            .expect("a positive dyadic row scale")
            .get();
        let dict = row_scale_dictionary(&embed_field(&fx), fx.x0_frac, fx.dims.dm(), vocab, k);
        let (sizes, uniq, in_set) = lookup(&plain.proof.attn_r[0], &dict, &fx.token_ids);
        assert!(in_set && sizes.iter().all(|&n| n < vocab), "CONTROL: the channel is live");

        // ---- THE ARM: nothing to look up ------------------------------------
        let out = {
            let _o = CommittedRowscaleOverride::on(true);
            prove_private(&fx, (true, true))
        };
        assert!(out.verified, "the committed arm must still be an ACCEPTED proof");
        assert!(
            out.proof.attn_r.iter().all(|v| v.is_empty()),
            "THE GATE: `attn_r` must carry no plaintext row scale at any layer"
        );
        assert!(out.proof.mlp_rf.iter().all(|v| v.is_empty()) && out.proof.final_rf.is_empty());
        assert!(out.proof.rowscale_root.is_some(), "…replaced by ONE commitment");
        // The attack cannot even be STATED: it is a lookup keyed on `attn_r[0]`,
        // and there are no keys. Run it anyway, against the SAME dictionary the
        // control just used, and measure that it addresses zero positions.
        let (sizes2, uniq2, _) = lookup(&out.proof.attn_r[0], &dict, &fx.token_ids);
        assert!(sizes2.is_empty() && uniq2 == 0, "the bucket oracle has nothing to read");
        // …and the model is the same model, so this is a WIRE change.
        assert_eq!(out.logits, plain.logits, "committing the row scales moves no logit");

        // THE RESIDUE, named and counted: one scalar out of `(2L+1)·S`.
        let residue = out.proof.head.rowscale_out.expect("the argmax claim's own row scale");
        let n = (2 * fx.dims.n_layers + 1) * s;
        eprintln!(
            "[M] channel (a) under ZKML_COMMITTED_ROWSCALE=1: {uniq}/{s} uniquely recovered on \
             the plaintext arm -> 0/{s} on the committed arm ({n} plaintext scalars -> 0). \
             Residue: ONE declared scalar, `final_rf[out.pos]` = {residue:?}, a function of the \
             whole PREFIX (§A row 15's class), tied to the commitment at a boolean point.",
        );
    }

    /// **WHAT CHANNEL (a) IS WORTH AT A REAL VOCABULARY — the number `[D]` row 3
    /// asserts and this refutes.** Arithmetic only: no prover, no proof, the
    /// row-scale rule and nothing else.
    ///
    /// The rule caps its own resolution. `row_scale_frac`
    /// (`zkml-reduction/src/scale.rs:666-676`) picks the SMALLEST `k` with
    /// `round(2^k/rms_i) >= 2^t` for every row, `t = ROW_SCALE_TARGET_BITS = 6`.
    /// So the largest-RMS row lands at ~`2^t` and every other row at
    /// `A·(rms_max/rms_i)` with `A = 2^k/rms_max ∈ [2^t, 2^(t+1))` by that
    /// minimality: the whole vocabulary is mapped into the ODD integers of
    /// `[A, A·R]`, where `R = rms_max/rms_min` is the table's row-norm SPREAD.
    /// That is at most `2^t·(R−1) + 1` distinct values — `t + log2(R−1)` bits
    /// per position — **independent of `d_model` and of the vocabulary size**.
    ///
    /// Hence the collision rate at vocab 128 256 is a function of ONE property
    /// of the checkpoint's embedding table, its row-norm spread, and of nothing
    /// the protocol can be asked to change short of raising `t`. The sweep below
    /// is `[E]` on that one input: the real Llama-3.2-1B table is not in this
    /// tree (the checkpoint lives on the box), so `R` is swept rather than
    /// measured, and the row it lands on is the row the deployment sits in.
    #[test]
    fn prompt_recovery_a_the_row_scale_resolution_is_bounded_by_the_target_bits() {
        const VOCAB: usize = 2048; // 2^11, the smallest "large" table asked for
        const DM: usize = 256;
        let t = crate::scale::ROW_SCALE_TARGET_BITS;
        eprintln!(
            "[E] channel (a) at vocab {VOCAB} (and, by the bound, at 128 256): distinct row \
             scales vs the table's row-norm SPREAD R = rms_max/rms_min"
        );
        for &spread in &[1.2f64, 2.0, 4.0, 16.0, 64.0] {
            // A table whose row RMS is log-uniform over a factor `spread` — the
            // one property the rule reads. Values themselves are irrelevant.
            let rms: Vec<f64> = (0..VOCAB)
                .map(|i| spread.powf(i as f64 / (VOCAB - 1) as f64))
                .collect();
            // `rmsnorm_row_scales`, verbatim, in the reals it already computes in.
            let k = (0..=62u32)
                .find(|&k| rms.iter().all(|&r| (2f64.powi(k as i32) / r).round() >= (1u64 << t) as f64))
                .expect("a shared exponent exists for a bounded spread");
            let two_k = 2f64.powi(k as i32);
            let scales: std::collections::BTreeSet<u64> =
                rms.iter().map(|&r| ((two_k / r).round().max(1.0) as u64) | 1).collect();
            let n = scales.len();
            eprintln!(
                "[E]   R = {spread:>5.1}: k = {k:>2}, {n:>5} distinct scales over {VOCAB} rows \
                 = {:.1} bits/position; mean bucket {:.1} tokens at vocab {VOCAB}, \
                 ~{:.0} at vocab 128 256",
                (n as f64).log2(),
                VOCAB as f64 / n as f64,
                128256.0 / n as f64,
            );
            // THE BOUND, machine-checked: the channel cannot carry more than
            // `t + log2(R) − 1` bits however large the vocabulary is.
            assert!(
                (n as f64) <= 2f64.powi(t as i32) * (spread - 1.0) + 1.0,
                "R = {spread}: {n} distinct scales exceeds the odd-integer count of \
                 [2^{t}, 2^{t}·R] — the resolution argument is wrong"
            );
        }
        eprintln!(
            "[D] so `private-prompt.md` §A row 3's \"recovers every token exactly by lookup\" \
             holds only where the embedding table's row norms are distinct AT THIS \
             RESOLUTION, i.e. R >> vocab/2^{} — 128 256 tokens do not fit in the odd integers \
             of [A, A·R] for any plausible R. The channel is a BUCKET oracle: exact, free, \
             per position, and worth t + log2(R−1) bits.",
            t,
        );
    }

    /// **CHANNEL (b) — `attn.x2` MINUS THE REQUANT, AT THE DEFAULT FLAGS.**
    ///
    /// **RE-RUN 2026-09-17 UNDER THE HEAD-DOMAIN DEFAULT (F1): THE CHANNEL DOES
    /// NOT CLOSE.** The reveal is now `av` at `S × d_head` rather than `U` at
    /// `S × d_model`, so the quotient is `av_norm` and the attacker must apply
    /// `Wo` itself before subtracting — one extra GEMM over a matrix the `open`
    /// profile PUBLISHES. Still 64/64 positions bit-exactly from one honest
    /// proof; the only thing F1 changed about this channel is that the attacker
    /// reads 32× fewer scalars to run it. (It does add a WEIGHT dependency the
    /// `U` domain did not have — under a profile that hides `Wo` the last step
    /// is no longer free — but this test runs at `open`, where it is.)
    ///
    /// `x2_wide = x0 + attn` is a raw field add the proof splits with
    /// `split_sum_claim` (`src/resident/attn/sound.rs:447`). In the `U`
    /// requant domain the per-head attention output IS the requant QUOTIENT,
    /// with no `Wo` left to apply (`src/resident/model/faithful_inference.rs` —
    /// the quotient is adopted as `attn_h`); in the head domain it is
    /// `q_h · Wo_h`. So
    ///
    /// ```text
    ///   x0 = x2_wide − Σ_h q_h·2^-out_frac,   q_h = round_div(z_h, D_row)
    /// ```
    ///
    /// is a subtraction over public data. The finding's §A row 5 writes this
    /// step as "`requant.z`" and that is one derivation short: `z` is the
    /// RECOMBINATION `q·D + rem`, not the quotient
    /// (`stark/requant_ext.rs:62-84`), so the attacker runs the verifier's own
    /// [`derive_quotients`] against the per-row denominators — which are public
    /// on BOTH wide-exp arms (`resident/attn/sound.rs:919-932`: the committed
    /// arm ships `denom` in the clear, §A row 10). Nothing else changes: the
    /// rows of `x0` are rows of `E` and every token falls out by an exact table
    /// lookup, no linear algebra and no rounding to undo.
    #[test]
    fn prompt_recovery_b_the_x2_reveal_minus_the_requant_is_the_prompt() {
        let fx = prompt_fx(11);
        let (s, dm, vocab) = (fx.dims.s(), fx.dims.dm(), fx.dims.vocab());
        let out = prove_private(&fx, (false, false));
        let lp = layer_of(&out, 0, fx.dims.n_layers);
        let ac = &out.caps[0].attn_cap;

        let x2_wide = wide_of::<Bf16>(&lp.attn.x2_cast.cast.revealed, ac.attn_frac);
        assert_eq!(x2_wide.len(), s * dm, "attn.x2 is revealed by default");
        // `out_frac` and the per-row denominators, exactly as
        // `resident/attn/sound.rs:919-943` derives them for the verifier.
        let out_frac = ac.avn_frac.unwrap_or(ac.attn_frac);
        let inv = crate::wide::pow2::<B>(-(out_frac as i32));
        let blocks = crate::resident::attn::sound::causal_blocks(
            fx.dims.n_s_vars,
            fx.dims.n_dim_vars,
        );
        // THE REQUANT DOMAIN DECIDES HOW MANY STEPS THIS IS, NOT WHETHER IT
        // WORKS. Since 2026-09-17 the shipped default requants `av` at
        // `S × d_head` BEFORE `Wo`, so the quotient is `av_norm` and the
        // attacker applies the projection itself — the same single GEMM the
        // prover moved after the division, over a `Wo` the `open` profile
        // publishes. In the legacy `U` domain the quotient IS `attn_h` and
        // there is nothing to apply. Same inputs, same result, one extra
        // matmul: the head domain does NOT close channel (b).
        let dh = fx.dims.dh();
        let head_dom = ac.avn_frac.is_some();
        let cols = if head_dom { dh } else { dm };
        let fw = fx.field_weights();
        let mut attn = vec![B::zero(); s * dm];
        for h in 0..fx.dims.n_q_heads {
            let hp = &lp.attn.heads[h];
            let z = requant_z(hp);
            assert_eq!(
                z.len(),
                s * cols,
                "the requant domain sets the reveal width: d_head in the head domain, \
                 d_model (the Wo projection already) in the U domain"
            );
            let (_, d_int) = crate::stark::wide_exp_ext::exp_denominators_blocks(
                fx.dims.n_s_vars,
                &blocks,
                &ac.tables,
                &hp.wide_exp,
            )
            .expect("the wide-exp reveal gives the per-row denominators");
            let q = crate::stark::requant_ext::derive_quotients(
                &z,
                crate::stark::requant_ext::q_mag_bits(out_frac),
                &d_int,
                cols,
            )
            .expect("the verifier's own quotient derivation");
            if head_dom {
                // `attn_h = av_norm · Wo_h`, over the PUBLIC `Wo`.
                let wo = &fw[0].wo[h];
                for i in 0..s {
                    for c in 0..dm {
                        let acc: B = (0..dh).map(|k| q[i * dh + k] * wo[k * dm + c]).sum();
                        attn[i * dm + c] += acc * inv;
                    }
                }
            } else {
                for (a, qi) in attn.iter_mut().zip(q.iter()) {
                    *a += *qi * inv;
                }
            }
        }
        let x0: Vec<B> = (0..s * dm).map(|i| x2_wide[i] - attn[i]).collect();
        assert_eq!(
            attn,
            ac.attn.host_view(),
            "the reconstructed attention output is the prover's own — pinned against the              capture the attacker never reads"
        );
        assert_eq!(x0, fx.x0, "x2_wide − Σ_h q_h·2^-out_frac IS the embedding gather");

        // The lookup: each row of `x0` is a column of the public table.
        let ef = embed_field(&fx);
        let recovered: Vec<usize> = (0..s)
            .map(|i| {
                (0..vocab)
                    .find(|&t| (0..dm).all(|j| ef[j * vocab + t] == x0[i * dm + j]))
                    .expect("every row of x0 IS a row of the public embedding table")
            })
            .collect();
        assert_eq!(recovered, fx.token_ids, "the whole prompt, bit-exactly, from ONE proof");
        eprintln!(
            "[M] channel (b), DEFAULT flags ({} requant domain): {s}/{s} positions recovered \
             BIT-EXACTLY from one honest proof (vocab {vocab}); inputs read: attn.x2 reveal \
             ({} scalars), requant.z ({} scalars per head x {} heads){}",
            if head_dom { "HEAD" } else { "U" },
            s * dm,
            s * cols,
            fx.dims.n_q_heads,
            if head_dom { ", and the PUBLIC Wo" } else { "" },
        );
    }

    /// **CHANNEL (c) — `mlp_table_inputs`: NOT A LOOKUP. The finding's row 8 is
    /// downgraded by this test, not confirmed.**
    ///
    /// What reproduces: at the default arm the STATEMENT carries the
    /// deduplicated layer-0 SwiGLU gate pre-activations, and with the `perm`
    /// reveal beside it the attacker rebuilds the exact `S × d_ff` gate matrix
    /// — asserted here against the prover's own capture, and asserted to MOVE
    /// with the prompt.
    ///
    /// What does NOT reproduce: "recovers every token by a lookup into the
    /// embedding table". The chain is `gate = fp8(rowscale(bf16(x2))·2^δ)·Wgate`,
    /// and `x2 = x0 + attn(x0)` is POST-ATTENTION — position `i`'s gate row is a
    /// function of the whole causal PREFIX, not of token `i`. Two obstacles, both
    /// structural:
    ///
    /// * inverting `gate` to `normed_op` is an exact solve (`Wgate` has rank
    ///   `d_model`), but `normed_op` is an fp8 CAST of `x2·rf`, so the inverse
    ///   image is a quantisation cell, not a point;
    /// * even an exact `x2` needs `attn` subtracted off to reach `x0`, which is
    ///   channel (b)'s `requant.z` — so under the committed arms (c) has nothing
    ///   to compose with.
    ///
    /// What it IS: an exact prefix-fingerprint oracle — recompute the gate rows
    /// under a guessed prompt and compare bit-for-bit, zero false positives,
    /// `vocab` forwards per position by causal order. That is a REAL attack on a
    /// private prompt and it is not a table lookup; §A row 8 should say so.
    #[test]
    fn prompt_recovery_c_the_statement_gate_table_is_a_fingerprint_not_a_lookup() {
        let fx = prompt_fx(11);
        let (s, df) = (fx.dims.s(), fx.dims.df());
        let out = prove_private(&fx, (false, false));
        let st = fx.statement(&out);
        let lp = layer_of(&out, 0, fx.dims.n_layers);

        // The table is IN THE STATEMENT and it is the prompt's own gate set.
        let inputs = &st.layers[0].mlp_table_inputs;
        assert!(!inputs.is_empty(), "the default arm ships the gather table in the statement");
        assert_ne!(
            inputs.len(),
            crate::resident::mlp::sound::SILU_TABLE_LEN,
            "this is the DEDUPLICATED gate set, not the derived code table"
        );
        // Position restored by the `perm` reveal: `table.inputs[perm[i]] == gate[i]`.
        let table = &out.caps[0].mlp.table;
        let perm = &lp.mlp.mlp.lookup.lookup.perm;
        assert_eq!(perm.len(), s * df, "one rank per gate element");
        let gate: Vec<B> = perm.iter().map(|&j| table.inputs[j]).collect();
        assert_eq!(gate, out.caps[0].mlp.gate.host_view(), "the exact layer-0 gate matrix");

        // …and it MOVES with the prompt, which is what makes it a channel.
        let fx2 = prompt_fx(12);
        assert_ne!(fx2.token_ids, fx.token_ids, "two different prompts");
        let out2 = prove_private(&fx2, (false, false));
        let st2 = fx2.statement(&out2);
        assert_ne!(
            st2.layers[0].mlp_table_inputs, *inputs,
            "the statement's gather table is a function of the PROMPT"
        );
        eprintln!(
            "[M] channel (c), DEFAULT flags: {} field elements of layer-0 gate pre-activations \
             in the STATEMENT, restored to all {} positions by `perm`, and prompt-dependent — \
             but a PREFIX oracle, not a per-position lookup into E (see the doc comment): \
             `docs/findings/private-prompt.md` §A row 8's \"by table lookup\" is REFUTED as \
             stated",
            inputs.len(),
            s * df,
        );
    }

    /// **CHANNEL (d) — `ZKML_PRIVATE_PROMPT=1`: THE STATEMENT GOES SILENT AND
    /// THE PROOF DOES NOT.** The finding's §B increment, measured against its
    /// own §0 verdict line 2.
    ///
    /// Four facts, and the fourth is the one worth having:
    ///
    /// 1. under the flag the whole-model proof still VERIFIES, with all six
    ///    committed arms and `hiding = {weights, x0}` on, and its statement
    ///    carries **`token_ids == None`** — asserted on the statement, not
    ///    inferred;
    /// 2. the model's OUTPUT is bit-identical across the flag: the same logits,
    ///    the same claimed token. The flag changes what is PROVEN about the run,
    ///    never the run;
    /// 3. channels (b) and (c) are closed by the same arms as before, which is
    ///    the precondition for (4) meaning anything;
    /// 4. **channel (a) is untouched.** The layer-0 attention row scales are
    ///    still in the proof, still reproduce bit-exactly from the public
    ///    embedding table, and still narrow every position — with the prompt
    ///    nowhere in the statement. The flag buys "the prompt is not in the
    ///    statement" and it buys nothing else, which is exactly what
    ///    `docs/findings/private-prompt.md` §0 says and what this test exists to
    ///    make impossible to mis-describe.
    #[test]
    fn prompt_recovery_d_the_private_prompt_statement_is_silent_and_the_proof_is_not() {
        let _w = crate::committed_wide_exp::CommittedWideExpOverride::on(true);
        let _c = zkml_reduction::cast::CommittedCastOverride::on(4);
        let _r = zkml_reduction::committed_requant::CommittedRequantOverride::on(true);
        let _lk = zkml_reduction::resident::mlp::sound::CommittedMlpLookupOverride::on(2);
        let _h = zkml_reduction::resident::mlp::sound::CommittedMlpHOverride::on(true);
        let _b = zkml_reduction::cast::CommittedBf16Override::on(true);

        let fx = prompt_fx(11);
        let (s, dm, vocab) = (fx.dims.s(), fx.dims.dm(), fx.dims.vocab());

        // The SAME fixture, both arms of the flag, in one process.
        let public = prove_private(&fx, (true, true));
        let private = {
            let _p = crate::resident::embed_scatter_sound::PrivatePromptOverride::on(true);
            prove_private(&fx, (true, true))
        };

        // (1) it verifies, and the statement names no prompt.
        assert!(private.verified, "the private-prompt whole-model proof must verify");
        let st = fx.statement(&private);
        assert!(st.shape_ok(), "…and its statement must be well-shaped");
        assert!(
            st.token_ids.is_none(),
            "THE POINT: `token_ids` must be absent from a private-prompt statement"
        );
        assert!(st.hiding.x0(), "…and `x0_root` must hide, which is what replaces them");
        assert!(
            fx.statement(&public).token_ids.is_some(),
            "control: the same fixture without the flag DOES name its prompt"
        );

        // (2) the MODEL is unchanged. Bit-identical, not merely close.
        assert_eq!(private.logits, public.logits, "the flag must not move one logit");
        assert_eq!(private.out.response, public.out.response, "…nor the claimed response");
        assert_eq!(private.out.prompt_len, public.out.prompt_len);

        // (3) (b) and (c) closed, as in the tests above.
        let lp = layer_of(&private, 0, fx.dims.n_layers);
        for h in 0..fx.dims.n_q_heads {
            let hp = &lp.attn.heads[h];
            assert!(hp.requant.z.is_empty() && hp.requant_c.is_some(), "(b) is not closed");
            assert!(hp.wide_exp.is_empty(), "(b) is not closed");
        }
        assert!(
            lp.attn.x2_cast.cast.revealed.is_empty() && lp.attn.x2_cast.committed.is_some(),
            "(b) is not closed"
        );
        assert!(
            st.layers[0].mlp_table_inputs.len() <= 256,
            "(c) is not closed: the statement still carries the witness gather table"
        );

        // (4) …AND CHANNEL (a) IS EXACTLY WHERE IT WAS. Same attack, same
        //     dictionary, same public table — with nothing in the statement to
        //     read the prompt off.
        let r0 = &private.proof.attn_r[0];
        let k = crate::scale::leaf_frac(r0).expect("the row scales are a dyadic leaf").get();
        let dict = row_scale_dictionary(&embed_field(&fx), fx.x0_frac, dm, vocab, k);
        assert_eq!(r0.len(), s, "one row scale per position");
        let (sizes, uniq, in_set) = lookup(r0, &dict, &fx.token_ids);
        assert!(in_set, "every position's true token is still in its own candidate set");
        assert!(
            sizes.iter().all(|&n| n < vocab),
            "the row scales must still NARROW every position — if they did not, this fixture \
             would be measuring itself rather than the channel"
        );
        eprintln!(
            "[M] channel (d): under ZKML_PRIVATE_PROMPT=1 with all six committed arms and \
             hiding={{weights,x0}}, the STATEMENT carries no token_ids — and the proof's \
             `attn_r[0]` still narrows {s}/{s} positions ({uniq} uniquely) out of vocab \
             {vocab}. The statement change buys the STATEMENT and nothing else."
        );
    }

    // -----------------------------------------------------------------
    // THE SUFFIX TIE (wire v30), WHOLE-MODEL. At this fixture because the
    // private arm needs a HIDING `x0`, and at the shipped `T` that needs
    // `n_s_vars + n_model_vars >= 13` — `prompt_dims` is exactly 13.
    // -----------------------------------------------------------------

    /// [`prove_private`] with the prover GENERATING its own span from a short
    /// prompt (`SeqInput::generate`, the shipped `ZKML_GENERATE=1` path), under
    /// `ZKML_PRIVATE_PROMPT=1` and `hiding = {x0}` — the `private-prompt-open`
    /// shape. The window it proves is prompt, response, pad 0, by construction
    /// (`generation_window`), which is exactly what the tie ties.
    fn prove_private_span(fx: &SoundFxInputs, prompt_len: usize, eos_ids: &[usize]) -> ModelSoundOutcome {
        use crate::dyadic::Dyadic;
        use zkml_verifier::sound_inference::HidingPolicy;
        let _p = crate::resident::embed_scatter_sound::PrivatePromptOverride::on(true);
        let weights = fx.weights();
        let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
        let on_token = |_t: usize, _secs: f64| {};
        let seq = crate::resident::model::sound::SeqInput {
            x0: &fx.x0,
            weights: &weights,
            final_rf: fx.head_rf(),
            attn_r: &fx.attn_r,
            mlp_rf: &mlp_rf,
            ids: &fx.token_ids,
            prompt_len,
            row_scale_bits: Some(crate::scale::ROW_SCALE_TARGET_BITS),
            eos_ids,
            generate: Some(&on_token),
        };
        let (mut outs, committed) = crate::resident::model::sound::prove_model_sound_batch_spill(
            &fx.pcs,
            &[seq],
            fx.x0_frac,
            fx.field_weights(),
            embed_field(fx),
            fx.w_unemb.iter().map(|q| q.to_field::<B>()).collect(),
            &fx.rope_cfg,
            fx.dims,
            fx.label,
            false,
            false,
            None,
            HidingPolicy::new(false, true),
        );
        let mut out = outs.pop().expect("one sequence in, one outcome out");
        out.committed = committed;
        out
    }

    /// **THE PRIVATE ARM PROVES A WHOLE RESPONSE FROM A SHORT PROMPT — AND THE
    /// SUFFIX TIE IS WHAT IT RESTS ON, IN BOTH DIRECTIONS.**
    ///
    /// Liveness first, because this cell was UNREACHABLE before wire v30:
    /// `shape_ok` and the head refused `prompt_len < S` without ids. Then the
    /// arm screen in `verify_model_sound_views`, each way:
    ///
    /// 1. a short-prompt proof, filled span, verifies in process and at the
    ///    boundary, and its statement names no prompt;
    /// 2. the SAME proof with its tie removed is refused — a short private
    ///    prompt without the tie is `R` untied argmax facts — and putting the
    ///    tie back restores the accept (so (2) is the tie, not the surgery);
    /// 3. an EOS-stopped span (`R = 1`, the whole public run is pad) verifies:
    ///    the pad tail is tied, which is A14 closed on this arm;
    /// 4. a FULL-WINDOW private proof carrying a tie is refused: structure the
    ///    statement did not ask for.
    #[test]
    fn a_private_short_prompt_proof_without_its_suffix_tie_is_refused_and_with_it_verifies() {
        use zkml_reduction::embed_scatter::EmbedGatherProof;
        let fx = prompt_fx(11);
        let s = fx.dims.s();
        let prompt_len = s - 3;

        // (1) liveness.
        let mut out = prove_private_span(&fx, prompt_len, &[]);
        assert!(out.verified, "the private short-prompt proof must verify in process");
        assert_eq!(out.out.prompt_len, prompt_len);
        assert_eq!(out.out.response.len(), s - prompt_len + 1, "a filled span, R = 4");
        let st = fx.statement(&out);
        assert!(st.token_ids.is_none() && st.hiding.x0(), "the private-prompt statement");
        assert!(st.shape_ok(), "…is well shaped with prompt_len < S since wire v30");
        assert!(
            crate::verifier_boundary::verify_sound_inference(&st, &out.proof),
            "…and VERIFIES at the handle-free boundary"
        );
        assert!(
            matches!(&out.proof.embed_gather, EmbedGatherProof::Private(_, Some(_))),
            "the proof carries the suffix tie"
        );

        // (2) remove the tie → refused; put it back → accepted.
        let EmbedGatherProof::Private(_, sfx) = &mut out.proof.embed_gather else {
            unreachable!("asserted above")
        };
        let tie = sfx.take();
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&st, &out.proof),
            "a short private prompt WITHOUT the suffix tie must be REFUSED by the arm screen"
        );
        let EmbedGatherProof::Private(_, sfx) = &mut out.proof.embed_gather else { unreachable!() };
        *sfx = tie;
        assert!(
            crate::verifier_boundary::verify_sound_inference(&st, &out.proof),
            "CONTROL: the same proof with its tie restored verifies"
        );

        // (3) an EOS-stopped span: stop at the first generated token, so the
        //     whole public run `[prompt_len, S)` is pad.
        let eos = vec![out.out.response[0]];
        let stopped = prove_private_span(&fx, prompt_len, &eos);
        assert_eq!(stopped.out.response, eos, "the span stops at its first token");
        assert!(stopped.verified, "an EOS-stopped private span must verify — the pad is tied");
        assert!(crate::verifier_boundary::verify_sound_inference(
            &fx.statement(&stopped),
            &stopped.proof
        ));

        // (4) a full window carrying a tie.
        let mut full = {
            let _p = crate::resident::embed_scatter_sound::PrivatePromptOverride::on(true);
            prove_private(&fx, (false, true))
        };
        let full_st = fx.statement(&full);
        assert_eq!(full.out.prompt_len, s, "fixture: the full-window arm");
        assert!(crate::verifier_boundary::verify_sound_inference(&full_st, &full.proof), "control");
        let EmbedGatherProof::Private(_, fsfx) = &mut full.proof.embed_gather else {
            panic!("a private-prompt proof carries the private arm")
        };
        assert!(fsfx.is_none(), "a full window is proved with no tie");
        let EmbedGatherProof::Private(_, sfx) = &mut out.proof.embed_gather else { unreachable!() };
        *fsfx = sfx.take();
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&full_st, &full.proof),
            "a FULL-WINDOW private proof carrying a suffix tie must be REFUSED"
        );
    }
}
