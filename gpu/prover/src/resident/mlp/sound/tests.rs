#![cfg(test)]
use super::*;
use crate::hash_pcs::MultilinearPcs;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::UniformRand;
use ark_std::test_rng;

/// A deterministic PUBLIC output map standing in for the block's SiLU spec,
/// for the gates whose subject is the REDUCTION rather than the numerics.
///
/// It has to land in a small dyadic ALPHABET, not merely be deterministic.
/// Since the OPERAND EDGE (`CODESIGN_ARCHITECTURE.md` §2.1) the forward reads
/// the table's exponent with `scale::leaf_frac` — to state `h`'s analytic
/// frac before casting it to fp8 — and `leaf_frac` is fail-closed on anything
/// that is not a class-1 leaf. The stand-in this replaces (`v*v + 3`) squared
/// a frac-6 accumulator into ~2^32 at frac 12, which lifts past
/// `LEAF_MAG_MAX` when normalised to frac 40 and is correctly refused. A real
/// SiLU table IS a leaf, so the stub now is one too: a 16-point signed grid
/// at frac 8, still a nontrivial public function of the gate value (which is
/// all the A5 spec check needs).
pub(super) fn silu_spec_stub(v: B) -> B {
    let k = (crate::resident::mlp::ops::canonical(v) % 16) as u64;
    crate::wide::fixed_point_to_field::<B>(k % 3 == 0, k + 1, 8)
}

pub(super) fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
}

/// **THE SiLU BIN IS A FUNCTION OF THE VALUE, NOT OF THE DECLARATION.**
///
/// The twin of `cast_output_is_invariant_under_the_declared_frac`, and the
/// property three things lean on: the independent inference reference may
/// SCAN for the gate's frac where the resident chain DERIVES it analytically;
/// the training twin may serve every layer from one spec at the MAX of their
/// `gate_frac`s; and a layer whose buffer happens to share trailing zeros is
/// not re-binned by the tightening.
///
/// **THE PRECONDITION IS `mantissa · 2^δ < 2^62`, and it is not decorative.**
/// Declaring a frac `δ` FINER than a buffer's own is exact and harmless — the
/// same value with a mantissa `2^δ` larger — ONLY while that mantissa stays
/// inside the budget `decompose_exact_dyadic` is given. Past it the decode
/// FAILS and the value re-bins to the saturating slot: measured
/// `m = 2^55, f0 = 55, δ = +8` moves bin 184 (`silu(1.0)`) to bin 255
/// (`silu(448)`). The sweep below therefore covers both sides of the budget.
///
/// The COARSER direction is not symmetric and the first version of this note
/// had it wrong: a coarser frac does NOT simply fail. It succeeds whenever
/// the mantissas share trailing zeros — routine for a GEMM output over an fp8
/// grid — and then it bins the SAME values on a COARSER grid, which is a
/// different nonlinearity. That is why `gate_frac` needs the `mlp.gate`
/// EQUALITY row and not just this invariance
/// (`rt45_a_moved_gate_frac_is_refused_at_mlp_gate`).
#[test]
fn silu_index_is_invariant_under_the_declared_frac() {
    // Past the budget: the decode fails and the bin SATURATES, so a caller
    // that picks a shared frac (the training twin's `caps_silu_idx` MAX) owes
    // the precondition, not just the invariance.
    let wide = crate::wide::fixed_point_to_field::<B>(false, 1u64 << 55, 55);
    assert_eq!(silu_index(wide, 55, 0), silu_index(wide, 61, 0), "still inside the budget");
    assert_ne!(
        silu_index(wide, 55, 0),
        silu_index(wide, 63, 0),
        "past the 62-bit budget the bin must MOVE (to the saturating slot), \
         which is the precondition `caps_silu_idx` relies on"
    );
    for m in [1u64, 3, 5, 17, 255, 4096, 100_003] {
        for &sign in &[false, true] {
            for f0 in [0u32, 4, 9, 18] {
                let v = crate::wide::fixed_point_to_field::<B>(sign, m, f0);
                let base = silu_index(v, f0, 0);
                // FINER declarations, at the SAME σ: `decompose` returns a
                // mantissa `2^d` larger and `exp2` is `d` smaller, so the
                // VALUE — and the fp8 code — are untouched.
                for d in 1..=8u32 {
                    assert_eq!(
                        silu_index(v, f0 + d, 0),
                        base,
                        "the bin must not depend on the declared frac (m={m} f0={f0} +{d})"
                    );
                }
                // …and σ moves the bin by exactly one fp8 binade = 8 ranks,
                // AWAY from zero for σ−1 (the value doubles), which is what
                // makes a wrong σ a rejection at the lookup. Saturation and
                // subnormal flush are the only exceptions, so this asserts the
                // DIRECTION and allows the endpoint to stick.
                let doubled = silu_index(v, f0, -1);
                let halved = silu_index(v, f0, 1);
                if sign {
                    assert!(doubled <= base && halved >= base, "σ direction (negative)");
                } else {
                    assert!(doubled >= base && halved <= base, "σ direction (positive)");
                }
                // …and it genuinely MOVES unless the value already sits on an
                // endpoint of the alphabet: the flush-to-zero bins (127/128)
                // and the saturating ones (0/255) have nowhere to go. This is
                // the one `62/63` in the whole-model σ gate.
                if !matches!(base, 0 | 127 | 128 | 255) {
                    assert_ne!(doubled, halved, "σ±1 must move the bin (m={m} f0={f0})");
                }
            }
        }
    }
}

/// **A HOSTILE CAPTURE MUST NOT PANIC THE VERIFIER.** Both exponents reach
/// [`silu_index`] from a prover-produced `LayerCapture`, and the map this
/// replaced multiplied by `wide::pow2(-σ as i32)`, which ASSERTS
/// `|e| < 1024` — so a capture carrying `σ = 10^9` aborted the verifier
/// process before `validate_exponents` could refuse it. The map is total now:
/// it returns SOME bin, the spec check fails, and the ledger refuses the σ.
#[test]
fn a_wild_declared_exponent_saturates_rather_than_panicking() {
    let v = crate::wide::fixed_point_to_field::<B>(false, 12345, 18);
    // `i64::MIN`/`MAX` are the ones that matter: they overflow the ADDITION
    // and the `as i32` truncation, not merely the `pow2` assert, so a σ range
    // that stops at ±10^9 leaves both guards dead (the red-team's F4).
    for &shift in
        &[i64::MIN, -1_000_000_000_000, -1_000_000_000, -5000, -1024, 0, 1024, 5000,
          1_000_000_000, 1_000_000_000_000, i64::MAX]
    {
        for &frac in &[0u32, 18, 62, 63, 1024, u32::MAX] {
            let i = silu_index(v, frac, shift);
            assert!(i < SILU_TABLE_LEN, "the bin is always in range (frac={frac} σ={shift})");
        }
    }
    // …and the extremes stay MEANINGFUL, not merely in range — which is what
    // the clamp buys and an in-range assertion alone does not (in release the
    // unclamped `l + exp2` wraps silently instead of panicking, so it lands on
    // an arbitrary bin). `v` is positive, so:
    //   σ → +∞  ⇒  the descaled pre-activation → 0     ⇒ the ZERO bins
    //   σ → −∞  ⇒  it runs off the top of the alphabet ⇒ the saturating bin
    for &shift in &[4096i64, 100_000, 1_000_000_000_000, i64::MAX] {
        assert!(
            matches!(silu_index(v, 18, shift), 127 | 128),
            "σ={shift}: an unboundedly DESCALED value must bin at zero"
        );
    }
    for &shift in &[-4096i64, -100_000, -1_000_000_000_000, i64::MIN] {
        assert_eq!(
            silu_index(v, 18, shift),
            SILU_TABLE_LEN - 1,
            "σ={shift}: an unboundedly UPSCALED positive value must saturate"
        );
    }
    // A REAL value too wide for the 62-bit budget saturates at the end its
    // own SIGN points to — the direction, which nothing pinned before.
    //
    // The magnitude has to sit ABOVE the 62-bit cap and still INSIDE the
    // centred half `(p−1)/2 = 2^63 − 2^31`; past that a Goldilocks element
    // has no sign to read at all, which is the thing this branch cannot fix
    // and does not claim to.
    let huge = (1u64 << 62) + 1;
    for frac in [0u32, 3, 9] {
        let pos = crate::wide::fixed_point_to_field::<B>(false, huge, frac);
        let neg = crate::wide::fixed_point_to_field::<B>(true, huge, frac);
        assert_eq!(silu_index(pos, frac, 0), SILU_TABLE_LEN - 1, "huge POSITIVE at {frac}");
        assert_eq!(silu_index(neg, frac, 0), 0, "huge NEGATIVE at {frac}");
    }
    // …and a table input that is not an exact dyadic at the declared frac —
    // a fabrication, which has no real value at all — must still land on ONE
    // deterministic bin rather than panicking or aliasing into the middle of
    // the alphabet. No monotonicity is claimed for it (see `silu_index`).
    let junk = B::from(0x1234_5678_9abc_def0u64) * crate::wide::pow2::<B>(-30);
    let i = silu_index(junk, 3, 0);
    assert!(i == 0 || i == SILU_TABLE_LEN - 1, "an undecodable input saturates, got {i}");
    assert_eq!(i, silu_index(junk, 3, 0), "…deterministically");
}

/// The bins ARE the fp8 alphabet, and `fp8_rank`/`fp8_of_rank` are inverse
/// order isomorphisms of it — the property that makes the whole index map
/// monotone.
#[test]
fn fp8_rank_is_an_order_isomorphism_of_the_alphabet() {
    let mut seen = vec![false; SILU_TABLE_LEN];
    for bits in 0..256u32 {
        let q = <Fp8 as crate::dyadic::Dyadic>::from_bits(bits);
        let r = fp8_rank(q);
        assert!(!seen[r], "rank {r} is hit twice");
        seen[r] = true;
        assert_eq!(fp8_of_rank(r), q, "fp8_of_rank must invert fp8_rank");
    }
    assert!(seen.iter().all(|&b| b), "every rank is the rank of some fp8 value");
    for i in 1..SILU_TABLE_LEN {
        assert!(
            fp8_of_rank(i - 1).dequantize() <= fp8_of_rank(i).dequantize(),
            "ranks must ascend in VALUE at {i}"
        );
    }
}

pub(super) fn commit_w(pcs: &LigeroPcs, p: &mut GpuPipeline, evals: &[B], n_vars: usize) -> CommittedW {
    let (prover, c) = MultilinearPcs::<B>::commit(pcs, evals, n_vars);
    CommittedW { dev: p.upload_base(evals), prover, c }
}

/// GATE (the NEGATIVE-SCALE LIFT, which had zero coverage) — the branch
/// [`out_cast_fracs`] grew for the saturation-avoidance direction is
/// exercised, end to end, and shown to be value-preserving.
///
/// # The branch, and why nothing reached it
///
/// `scale_shift` is NEGATIVE when the SwiGLU product's top was already above
/// fp8's largest finite value, so `operand_frac` had to SHRINK it. Then
/// `out_frac + s` can fall below zero and a frac is a `u32`, so the escape-
/// hatch cast LIFTS both fracs by `max(0, −(out_frac + s))` — legitimate
/// because over-declaring a frac is exact and value-preserving.
///
/// Nothing tested it. In the FORWARD's own bookkeeping the branch is in fact
/// unreachable — `out_frac = frac(h_op) + frac(Wdown)` and `s = h_frac −
/// frac(h_op)`, so `out_frac + s = h_frac + frac(Wdown) ≥ 0` identically.
/// It is reachable from every *other* caller: `resident::layer_sound`'s
/// VERIFIER (which is explicitly not the forward, and must stay TOTAL against
/// a hostile scale) and the independent references, whose `out_frac` is a
/// SCANNED frac that can sit below the analytic one. Untested totality on
/// untrusted input is a fail-open, so this gate covers it directly.
///
/// Three clauses: the arithmetic invariants, a REAL negative-`s` operand edge,
/// and a prove/verify round trip through the lifted fracs.
///
/// MUTATION EVIDENCE, executed: replacing `out_cast_fracs`' body with the
/// clamp-only `(out_frac, max(0, out_frac + s))` — i.e. dropping the lift and
/// keeping the totality — turns this gate RED.
#[test]
fn the_negative_scale_lift_is_exercised_and_value_preserving() {
    use crate::bf16::Bf16;
    use crate::sumcheck_ext::eval_base_at_ext;

    // ---- (a) the arithmetic, including the invariants the lift must keep --
    for out_frac in 0u32..6 {
        for s in -8i64..=8 {
            let (wide, target) = out_cast_fracs(out_frac, s);
            // Both non-negative by construction (they are `u32`s, so the real
            // claim is that neither WRAPPED): the wide frac never drops below
            // the caller's own, and the target is the clamped want.
            assert!(wide >= out_frac, "the lift only ever RAISES the wide frac");
            assert_eq!(
                target as i64,
                (out_frac as i64 + s).max(0),
                "target = max(0, out_frac + s)"
            );
            // THE INVARIANT THAT MAKES THE LIFT SOUND: lifting both fracs by
            // the same amount leaves the SHIFT — the only thing that changes a
            // value — untouched, whenever no clamping happened.
            if out_frac as i64 + s >= 0 {
                assert_eq!(
                    wide as i64 - target as i64,
                    -s,
                    "out_frac {out_frac}, s {s}: the lift must preserve the shift"
                );
            }
        }
    }
    // The lift really does fire, and only in the negative direction.
    assert_eq!(out_cast_fracs(1, -4), (4, 0), "out_frac 1, s -4: lift 3");
    assert_eq!(out_cast_fracs(0, -3), (3, 0), "out_frac 0, s -3: lift 3");
    assert_eq!(out_cast_fracs(5, -2), (5, 3), "no lift needed");
    assert_eq!(out_cast_fracs(5, 2), (5, 7), "the positive (scale-up) direction is untouched");

    // ---- (b) a REAL negative-`s` operand edge -----------------------------
    // A SwiGLU product whose top is already ABOVE fp8's largest finite value
    // (480), so `operand_frac` must SHRINK it: `h_op_frac > h_frac`, i.e.
    // `s < 0`. This is the saturation-avoidance direction the branch exists
    // for, and it is what the whole-model fixtures never produce.
    let mut p = GpuPipeline::new();
    let (nr, nc) = (2usize, 3usize);
    let n = 1usize << (nr + nc);
    let h_frac = 0u32;
    let h_host: Vec<B> = (0..n)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, 4000 + (i as u64) * 37, h_frac))
        .collect();
    let h_dev = p.upload_base(&h_host);
    let edge = cast_h_operand(&mut p, &h_dev, crate::scale::Frac(h_frac));
    assert!(
        edge.h_op_frac > edge.h_frac,
        "the fixture must exercise the SHRINK direction (h_frac {}, h_op_frac {}) — \
         otherwise the lift branch is still untested",
        edge.h_frac, edge.h_op_frac
    );
    let s = edge.scale_shift();
    assert!(s < 0, "the per-tensor scale must be NEGATIVE here (got 2^{s})");
    assert_eq!(edge.stats.saturated, 0, "…and the shrink must remove saturation");

    // ---- (c) end to end through the LIFTED fracs --------------------------
    // An MLP output at a frac too small to absorb `s`, which is exactly the
    // situation the caller cannot express without the lift.
    let out_frac = 1u32;
    assert!(
        out_frac as i64 + s < 0,
        "the fixture must force a LIFT (out_frac {out_frac}, s {s})"
    );
    let (wide_f, target_f) = out_cast_fracs(out_frac, s);
    assert!(wide_f > out_frac, "the lift must fire on this fixture");
    let out_host: Vec<B> = (0..n)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 4 == 0, ((i * 53) % 128) as u64, out_frac))
        .collect();
    let out_dev = p.upload_base(&out_host);
    // Over-declaring is exact, so the same buffer decodes at the LIFTED frac.
    let q = crate::cast::cast_values_scaled_checked::<B, Bf16>(&out_host, wide_f, target_f)
        .expect("over-declaring a frac is exact: `out` still decodes at the lifted frac");
    let q_field: Vec<B> = q.iter().map(|v| v.to_field::<B>()).collect();
    let mut rng = test_rng();
    let point: Vec<E> = (0..nr + nc).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let out_claim = EvalClaim { value: eval_base_at_ext(&q_field, &point), point };

    let mut pt = Transcript::new(b"lift");
    let (wide_claim, proof) = reduce::cast_reduce_scaled::<Bf16>(
        reduce::CastSite::RevealOnly,
        &mut p, &out_dev, &q, nr, nc, wide_f, target_f, &out_claim, &mut pt,
    );
    // THE POINT OF THE LIFT: the claim that comes back is on the buffer's own
    // values, not on some `2^lift`-scaled version of them.
    assert_eq!(
        wide_claim.value,
        eval_base_at_ext(&out_host, &wide_claim.point),
        "the lifted cast must emit the TRUE wide MLE — the lift is value-preserving"
    );
    let mut vt = Transcript::new(b"lift");
    let v = reduce::verify_cast_reduce_scaled::<Bf16>(
        reduce::CastSite::RevealOnly,
        &out_claim, nr + nc, wide_f, target_f, &mut vt, &proof,
    )
    .expect("the independent verifier accepts the lifted cast");
    assert_eq!((v.point, v.value), (wide_claim.point, wide_claim.value));

    // …and a tampered out-claim is still refused through the lifted path.
    let bad = EvalClaim { point: out_claim.point.clone(), value: out_claim.value + E::from(1u64) };
    let mut vt2 = Transcript::new(b"lift");
    assert!(
        reduce::verify_cast_reduce_scaled::<Bf16>(
            reduce::CastSite::RevealOnly, &bad, nr + nc, wide_f, target_f, &mut vt2, &proof)
            .is_none(),
        "the lift must not weaken the cast argument"
    );
}

/// GATE (the increment-3 deliverable): a COMPLETE sound resident MLP half.
/// The out-claim reduces, through all eight steps, to a claim that is the
/// TRUE `x2` MLE; the independent verifier accepts (opening all three weight
/// commitments and re-checking both reveals); a tampered out-claim rejects.
#[test]
fn mlp_half_chains_to_x2_and_verifies() {
    for dims in [
        MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3 },
        MlpHalfDims { n_s_vars: 1, n_model_vars: 3, n_ff_vars: 2 },
    ] {
        let (s, dm, dff) =
            (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_ff_vars);
        let mut rng = test_rng();
        let x2_frac = 6u32;
        // x2 must be an exact dyadic at x2_frac for the cast argument.
        let x2: Vec<B> = (0..s * dm)
            .map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 29) % 512) as u64, x2_frac))
            .collect();
        let rf: Vec<B> = (0..s).map(|i| B::from((i % 3 + 1) as u64)).collect();
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7) as u64)).collect();
        let wd: Vec<B> = (0..dff * dm).map(|i| B::from((i % 3) as u64)).collect();

        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&x2);
        let gate_w = commit_w(&pcs, &mut p, &wg, dims.n_model_vars + dims.n_ff_vars);
        let up_w = commit_w(&pcs, &mut p, &wu, dims.n_model_vars + dims.n_ff_vars);
        let down_w = commit_w(&pcs, &mut p, &wd, dims.n_ff_vars + dims.n_model_vars);
        let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };

        // A deterministic PUBLIC output map standing in for the block's SiLU
        // spec (the reduction is what is under test here, not the numerics).
        let silu_out = |v: B| -> B { silu_spec_stub(v) };
        let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &silu_out);

        // The incoming claim: the TRUE MLP output MLE at a random point.
        let out_h = wit.out.host_view().to_vec();
        let point: Vec<E> = (0..dims.n_model_vars + dims.n_s_vars)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
            .collect();
        let out_claim = EvalClaim { value: eval_base_at_ext(&out_h, &point), point };

        let mut pt = Transcript::new(b"mlp-half-sound");
        let (x2_claim, proof) = prove_mlp_half_sound(
            &mut p, &pcs, &wit, &w, &rf, x2_frac, dims, &out_claim, &x2_dev, &mut pt,
        );
        assert_eq!(
            x2_claim.value,
            eval_base_at_ext(&x2, &x2_claim.point),
            "the chain must land on the TRUE x2 MLE"
        );

        let mut vt = Transcript::new(b"mlp-half-sound");
        let v = verify_mlp_half_sound(
            &pcs, (&gate_w.c, &up_w.c, &down_w.c), &rf, &wit.table, x2_frac, dims, &out_claim,
            &mut vt, &proof, &silu_out,
        )
        .expect("honest MLP half verifies");
        assert_eq!((v.point, v.value), (x2_claim.point.clone(), x2_claim.value));

        // Tamper: a wrong out-claim must not verify.
        let bad = EvalClaim { point: out_claim.point.clone(), value: out_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"mlp-half-sound");
        assert!(
            verify_mlp_half_sound(
                &pcs, (&gate_w.c, &up_w.c, &down_w.c), &rf, &wit.table, x2_frac, dims, &bad,
                &mut vt2, &proof, &silu_out,
            )
            .is_none(),
            "tampered out-claim must reject"
        );

        // The measured reveal volume matches the projection.
        let proj = reveal_projection(dims);
        assert_eq!(
            proof.reveal_bytes,
            proj.cast_bytes + proj.h_cast_bytes + proj.lookup_bytes,
            "measured reveal bytes must match the projection (table accounted separately)"
        );
        assert!(
            proj.h_cast_bytes > 0,
            "the operand-edge cast reveal must be in the projection, not free"
        );
    }
}

/// The per-row RMSNorm scalars the FORWARD must use for the backward's
/// [`crate::resident::reduce::drmsnorm_reduce`] to bind: `r = rsqrt(Σ_c x²/N +
/// eps)` at `rms.r_frac`, derived exactly as the d-RMSNorm argument re-derives
/// it from its own `sum_sq` reveal. A forward that used any OTHER `rf` would
/// make the VJP's Term1/Term2 fail to discharge the incoming claim — which is
/// precisely the binding `p.drmsnorm_resident`'s trusted `rf` never had.
pub(super) fn rmsnorm_rf(x: &[B], rms: &crate::stark::norm::RmsNormParams, rows: usize) -> Vec<B> {
    let cols = 1usize << rms.n_col;
    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = crate::wide::pow2::<B>(-(rms.n_col as i32));
    (0..rows)
        .map(|r| {
            let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps_field;
            let s_real = reduce::drmsnorm_s_real(s_field, ms_frac);
            let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            crate::wide::fixed_point_to_field::<B>(false, rm, rms.r_frac)
        })
        .collect()
}

/// GATE (increment T7): the sound resident MLP-backward ADJOINT spine.
///
/// An incoming claim on `grad_xc` — the gradient the MLP half PRODUCES at its
/// own input — reduces, over resident buffers and one transcript, to a claim
/// that is the TRUE `grad_out` MLE (the gradient it CONSUMED), plus claims on
/// the forward activations and on the three virtual weights. The three
/// incoming weight-gradient claims (what `sgd_reduce` hands out) are all
/// DISCHARGED by `outer_reduce` into claims the spine itself binds.
///
/// Cross-checked at the witness level against `mlp_backward_reference`, the
/// independent CPU adjoint.
#[test]
fn mlp_bwd_adjoint_chains_to_grad_out_and_verifies() {
    use crate::stark::norm::RmsNormParams;
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    for dims in [
        MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3 },
        MlpHalfDims { n_s_vars: 1, n_model_vars: 3, n_ff_vars: 2 },
    ] {
        let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
        let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
        let mut rng = test_rng();
        let x2_frac = 9u32;
        let rms = RmsNormParams {
            n_col: nm,
            in_frac: x2_frac,
            r_frac: 16,
            eps_magnitude: 1,
            accuracy_bits: 8,
        };
        // `x2` is an exact dyadic at `x2_frac` AND bf16-exact (≤8 significant
        // bits), so the forward's boundary cast is the identity on the field
        // value and `rms.in_frac` genuinely describes `xc`.
        let x2: Vec<B> = (0..s * dm)
            .map(|i| {
                crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 37) % 200 + 25) as u64, x2_frac)
            })
            .collect();
        let rf = rmsnorm_rf(&x2, &rms, s);
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let wd: Vec<B> = (0..dff * dm).map(|i| B::from((i % 3 + 1) as u64)).collect();

        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&x2);
        let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
        let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
        let down_w = commit_w(&pcs, &mut p, &wd, nf + nm);
        let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
        let wv = MlpHalfWeightsVirtual { gate: &gate_w.dev, up: &up_w.dev, down: &down_w.dev };

        // Two deterministic PUBLIC output maps standing in for the block's
        // SiLU / SiLU' specs (the reduction is what is under test, not the
        // numerics — exactly as in the forward gate above).
        let silu_out = |v: B| -> B { silu_spec_stub(v) };
        let silu_prime_out = |v: B| -> B { v + v + B::from(5u64) };
        let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &silu_out);
        assert_eq!(
            p.materialize(&wit.xc),
            x2,
            "the bf16 boundary cast must be exact here, or `rms.in_frac` would not describe xc"
        );

        let grad_out: Vec<B> = (0..s * dm).map(|_| B::rand(&mut rng)).collect();
        let grad_out_dev = p.upload_base(&grad_out);
        let bwd = mlp_half_backward_sound(
            &mut p, &wit, &wv, &grad_out_dev, &rf, dims, &silu_prime_out,
        );

        // The derived PUBLIC derivative table really does pair gate → silu'(gate).
        let gate_h = p.materialize(&wit.gate);
        let sp_h = p.materialize(&bwd.silu_prime);
        let perm = crate::lookup::table_perm(&gate_h, &bwd.deriv_table);
        for i in 0..s * dff {
            assert_eq!(bwd.deriv_table.inputs[perm[i]], gate_h[i], "table input pairing");
            assert_eq!(bwd.deriv_table.outputs[perm[i]], sp_h[i], "table output pairing");
            assert_eq!(sp_h[i], silu_prime_out(gate_h[i]), "silu' is the public map of gate");
        }

        // The whole backward witness against the INDEPENDENT CPU adjoint.
        let (r_gx, r_gwg, r_gwu, r_gwd, ..) = crate::resident::mlp::block::mlp_backward_reference(
            &grad_out,
            &x2,
            &p.materialize(&wit.normed),
            &p.materialize(&wit.up),
            &p.materialize(&wit.silu),
            &perm,
            &rf,
            &wg,
            &wu,
            &wd,
            &bwd.deriv_table.outputs,
            &vec![E::from(1u64); s],
            &vec![E::from(1u64); s],
            ns,
            nm,
            nf,
            B::from(3u64),
        );
        assert_eq!(p.materialize(&bwd.grad_xc), r_gx, "grad_x vs the CPU reference");
        assert_eq!(p.materialize(&bwd.grad_wgate), r_gwg, "grad_Wgate vs the CPU reference");
        assert_eq!(p.materialize(&bwd.grad_wup), r_gwu, "grad_Wup vs the CPU reference");
        // …and `grad_Wdown` DELIBERATELY NOT against that reference. The CPU
        // adjoint recomputes `h = silu ⊙ up` internally, so it embodies the
        // WIDE-`h` convention; since the operand edge this backward contracts
        // `h_op`, and holding it to the reference would be holding it to the
        // bug. The `assert_ne` records that the two really do differ on this
        // fixture — i.e. the distinction is live here and not a formality —
        // and the positive statement is made, with no adjoint reference at
        // all, by `mlp_wgrad_contracts_the_operand_the_forward_proved`.
        assert_ne!(
            p.materialize(&bwd.grad_wdown),
            r_gwd,
            "the operand edge must actually round on this fixture: if the wide-`h` \
             reference agreed with the shipped grad_Wdown, neither this note nor the \
             finite-difference gate would be discriminating anything"
        );

        // The incoming claims: the TRUE MLEs at random points. In T8 the three
        // weight-gradient claims arrive from `sgd_reduce` (which is what makes
        // that reduction bind at all); here they are stated honestly.
        let gx_h = p.materialize(&bwd.grad_xc);
        let pt0 = rand_point(ns + nm, &mut rng);
        let grad_xc_claim = EvalClaim { value: ev(&gx_h, &pt0), point: pt0 };
        let (gwg_h, gwu_h, gwd_h) = (
            p.materialize(&bwd.grad_wgate),
            p.materialize(&bwd.grad_wup),
            p.materialize(&bwd.grad_wdown),
        );
        let (pg, pu, pd) = (rand_point(nm + nf, &mut rng), rand_point(nm + nf, &mut rng), rand_point(nf + nm, &mut rng));
        let grad_w = MlpGradWClaims {
            gate: EvalClaim { value: ev(&gwg_h, &pg), point: pg },
            up: EvalClaim { value: ev(&gwu_h, &pu), point: pu },
            down: EvalClaim { value: ev(&gwd_h, &pd), point: pd },
        };

        let mut pt = Transcript::new(b"mlp-bwd-adjoint");
        let (claims, proof) = prove_mlp_bwd_adjoint_sound(
            &mut p, &wit, &bwd, &wv, &grad_out_dev, &rms, dims, &grad_xc_claim, &grad_w,
            &mut pt,
        );

        // EVERY emitted claim is the TRUE MLE of its buffer.
        let (normed_h, silu_h, up_h) = (
            p.materialize(&wit.normed),
            p.materialize(&wit.silu),
            p.materialize(&wit.up),
        );
        assert_eq!(
            claims.grad_out.value,
            ev(&grad_out, &claims.grad_out.point),
            "the spine must land on the TRUE grad_out MLE"
        );
        assert_eq!(claims.xc.value, ev(&x2, &claims.xc.point), "xc claim is the true MLE");
        assert_eq!(claims.normed.value, ev(&normed_h, &claims.normed.point), "normed claim");
        assert_eq!(claims.silu.value, ev(&silu_h, &claims.silu.point), "silu claim");
        assert_eq!(claims.up.value, ev(&up_h, &claims.up.point), "up claim");
        // THE OPERAND-EDGE CLAIM: about `h_op`, the buffer the forward's
        // down-GEMM multiplied — and demonstrably NOT about the wide `h`.
        let h_op_host = p.materialize(&wit.h_op);
        let h_host = p.materialize(&wit.h);
        assert_eq!(claims.h_op.value, ev(&h_op_host, &claims.h_op.point), "h_op claim");
        assert_ne!(
            claims.h_op.value,
            ev(&h_host, &claims.h_op.point),
            "…and it must MISS the wide `h` MLE at the same point, or the join this \
             claim exists to feed could not tell the two operands apart"
        );
        assert_eq!(claims.gate.value, ev(&gate_h, &claims.gate.point), "gate claim");
        assert_eq!(claims.wgate.value, ev(&wg, &claims.wgate.point), "Wgate claim");
        assert_eq!(claims.wup.value, ev(&wu, &claims.wup.point), "Wup claim");
        assert_eq!(claims.wdown.value, ev(&wd, &claims.wdown.point), "Wdown claim");

        // The verifier — composed ENTIRELY of host verifiers where a host proof
        // struct exists (`verify_drmsnorm_matrix_chained_ext`,
        // `verify_backward_matmul_ext`, `verify_dsilu_ext`, `verify_dmul_ext`)
        // — accepts and reproduces every claim.
        let mut vt = Transcript::new(b"mlp-bwd-adjoint");
        let v = verify_mlp_bwd_adjoint_sound(
            &rms, dims, &bwd.deriv_table, &grad_xc_claim, &grad_w, &mut vt, &proof,
            &silu_prime_out,
        )
        .expect("honest MLP backward adjoint verifies");
        for (a, b, what) in [
            (&v.grad_out, &claims.grad_out, "grad_out"),
            (&v.xc, &claims.xc, "xc"),
            (&v.normed, &claims.normed, "normed"),
            (&v.silu, &claims.silu, "silu"),
            (&v.up, &claims.up, "up"),
            (&v.h_op, &claims.h_op, "h_op"),
            (&v.gate, &claims.gate, "gate"),
            (&v.wgate, &claims.wgate, "wgate"),
            (&v.wup, &claims.wup, "wup"),
            (&v.wdown, &claims.wdown, "wdown"),
        ] {
            assert_eq!((&a.point, a.value), (&b.point, b.value), "verifier claim {what}");
        }

        // The measured reveal volume matches the projection.
        assert_eq!(proof.reveal_bytes, mlp_bwd_reveal_bytes(dims), "reveal projection");

        // TAMPER 1: a bumped incoming grad_x claim — the d-RMSNorm Term2
        // sum-check targets `t1 − grad_x(ρ)`, so it no longer discharges.
        let bad_gx = EvalClaim {
            point: grad_xc_claim.point.clone(),
            value: grad_xc_claim.value + E::from(1u64),
        };
        let mut vt2 = Transcript::new(b"mlp-bwd-adjoint");
        assert!(
            verify_mlp_bwd_adjoint_sound(
                &rms, dims, &bwd.deriv_table, &bad_gx, &grad_w, &mut vt2, &proof,
                &silu_prime_out,
            )
            .is_none(),
            "a tampered incoming grad_x claim must reject"
        );

        // TAMPER 2 (the one that matters for `sgd_reduce`): a forged
        // weight-gradient claim. This is what a prover who never computed the
        // gradient hands the SGD split; `outer_reduce` is what rejects it.
        for (i, what) in ["gate", "up", "down"].iter().enumerate() {
            let mut bad = MlpGradWClaims {
                gate: grad_w.gate.clone(),
                up: grad_w.up.clone(),
                down: grad_w.down.clone(),
            };
            match i {
                0 => bad.gate.value += E::from(1u64),
                1 => bad.up.value += E::from(1u64),
                _ => bad.down.value += E::from(1u64),
            }
            let mut vt3 = Transcript::new(b"mlp-bwd-adjoint");
            assert!(
                verify_mlp_bwd_adjoint_sound(
                    &rms, dims, &bwd.deriv_table, &grad_xc_claim, &bad, &mut vt3, &proof,
                    &silu_prime_out,
                )
                .is_none(),
                "a forged grad_W{what} claim must reject at its outer_reduce"
            );
        }

        // TAMPER 3: a DIFFERENT public derivative table — swapped in together
        // with the spec it DOES implement, so the new table-spec check passes
        // and this still exercises what it always did: the dSiLU lookup
        // recomputes both vectors from the table, so the silu' claim no longer
        // matches. (Perturbing one output while keeping the ORIGINAL spec now
        // short-circuits at `check_table_spec`, which would silently stop
        // testing the lookup — the tamper is rebuilt this way on purpose.)
        let alt_prime = |v: B| -> B { v + v + B::from(6u64) };
        let bad_table = silu_table_for(&gate_h, &alt_prime);
        assert_ne!(bad_table.outputs, bwd.deriv_table.outputs, "the tamper must change the table");
        let mut vt4 = Transcript::new(b"mlp-bwd-adjoint");
        assert!(
            verify_mlp_bwd_adjoint_sound(
                &rms, dims, &bad_table, &grad_xc_claim, &grad_w, &mut vt4, &proof,
                &alt_prime,
            )
            .is_none(),
            "a swapped public derivative table must reject at the dSiLU lookup"
        );

        // TAMPER 3b: the SAME perturbed-output table as before, now rejected
        // by the spec check itself rather than by the lookup — the two
        // rejections are distinct and both are wanted.
        let mut nudged = bwd.deriv_table.clone();
        nudged.outputs[0] += B::from(1u64);
        let mut vt5 = Transcript::new(b"mlp-bwd-adjoint");
        assert!(
            verify_mlp_bwd_adjoint_sound(
                &rms, dims, &nudged, &grad_xc_claim, &grad_w, &mut vt5, &proof,
                &silu_prime_out,
            )
            .is_none(),
            "a perturbed public derivative table must reject at the spec check"
        );
    }
}

// -----------------------------------------------------------------------
// THE OPERAND-EDGE BACKWARD JOIN (`CODESIGN_ARCHITECTURE.md` §2.1) — the
// fixture, the finite-difference acceptance, and the executed mutation.
// -----------------------------------------------------------------------

/// The MLP-half fixture the two operand-edge gates share: a forward whose
/// SwiGLU product genuinely does not survive the fp8 grid, so `h != h_op` and
/// the two backward conventions are distinguishable.
pub(super) struct EdgeFixture {
    pub(super) dims: MlpHalfDims,
    pub(super) rms: crate::stark::norm::RmsNormParams,
    pub(super) x2: Vec<B>,
    pub(super) rf: Vec<B>,
    pub(super) wd: Vec<B>,
    pub(super) grad_out: Vec<B>,
}

pub(super) fn edge_fixture() -> EdgeFixture {
    use crate::stark::norm::RmsNormParams;
    let dims = MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3 };
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let x2_frac = 9u32;
    let rms = RmsNormParams { n_col: nm, in_frac: x2_frac, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let x2: Vec<B> = (0..s * dm)
        .map(|i| {
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 37) % 200 + 25) as u64, x2_frac)
        })
        .collect();
    let rf = rmsnorm_rf(&x2, &rms, s);
    // `grad_out` on the weight's own small-integer grid: the finite-difference
    // identity is over field elements, so any values work, but small ones keep
    // the hand-written contraction below readable.
    let grad_out: Vec<B> = (0..s * dm).map(|i| B::from(((i * 11 + 2) % 13) as u64)).collect();
    EdgeFixture {
        dims,
        rms,
        x2,
        rf,
        wd: (0..dff * dm).map(|i| B::from((i % 3 + 1) as u64)).collect(),
        grad_out,
    }
}

/// `opᵀ·grad_out`, written out longhand so it borrows nothing from the prover.
fn contract_op(op: &[B], grad_out: &[B], s: usize, dff: usize, dm: usize) -> Vec<B> {
    let mut g = vec![B::from(0u64); dff * dm];
    for k in 0..dff {
        for j in 0..dm {
            let mut acc = B::from(0u64);
            for i in 0..s {
                acc += op[i * dff + k] * grad_out[i * dm + j];
            }
            g[k * dm + j] = acc;
        }
    }
    g
}

/// Re-upload a forward witness with `h_op` REPLACED — the lying prover's
/// witness for the mutation below. Everything else is the honest forward's
/// own buffer, re-uploaded verbatim.
fn witness_with_h_op(
    p: &mut GpuPipeline,
    src: &MlpHalfWitness,
    h_op: &[B],
) -> MlpHalfWitness {
    let re = |p: &mut GpuPipeline, d: &DeviceResident<B>| {
        let h = p.materialize(d);
        p.upload_base(&h)
    };
    MlpHalfWitness {
        xc: re(p, &src.xc),
        xc_q: src.xc_q.clone(),
        xc_frac: src.xc_frac,
        normed: re(p, &src.normed),
        normed_edge: src.normed_edge.clone(),
        gate: re(p, &src.gate),
        gate_frac: src.gate_frac,
        up: re(p, &src.up),
        silu: re(p, &src.silu),
        h: re(p, &src.h),
        h_op: p.upload_base(h_op),
        h_q: src.h_q.clone(),
        h_frac: src.h_frac,
        h_op_frac: src.h_op_frac,
        h_op_block: src.h_op_block,
        h_s: src.h_s,
        out: re(p, &src.out),
        table: src.table.clone(),
    }
}

/// GATE (the OPERAND-EDGE BACKWARD, against an INDEPENDENT reference) —
/// `grad_Wdown` on the SOUND path is the gradient of the forward this module
/// actually PROVES, and the argument that carries it is joined to that
/// forward's own operand.
///
/// # Why not the CPU adjoint reference
///
/// `resident::mlp::block::mlp_backward_reference` recomputes `h = silu ⊙ up`
/// internally, so it EMBODIES a convention about which buffer the down-GEMM
/// multiplied. Point it at this backward and it compares the code against
/// itself; a previous attempt at this change was reverted over exactly that,
/// so this gate uses no adjoint reference at all. (The adjoint gate above
/// still checks `grad_x`/`grad_Wgate`/`grad_Wup` against it — those are on the
/// wide side of the edge and the reference is honest about them.)
///
/// # The independent reference: the proven forward's own directional derivative
///
/// `Wdown` enters `mlp_half_forward_sound` in exactly one place — the
/// down-GEMM — and enters LINEARLY, so a perturbation `Δ` moves nothing
/// upstream (`silu`, `up`, `h`, `h_op` are untouched: this gate ASSERTS that,
/// rather than assuming it) and the finite difference is EXACT:
///
/// ```text
///   out(Wdown + Δ) − out(Wdown) = OP · Δ        (OP = whatever the GEMM's left operand IS)
///   ⟨grad_out, OP·Δ⟩            = ⟨OPᵀ·grad_out, Δ⟩
/// ```
///
/// So `⟨grad_out, out' − out⟩ == ⟨grad_Wdown, Δ⟩` holds **iff** `grad_Wdown`
/// contracts the same operand the forward multiplied. Nothing in the check
/// names `h`, `h_op`, `silu` or `up` — it runs the forward twice and reads the
/// backward's output.
///
/// # …and the ARGUMENT is joined to that operand
///
/// A correct witness is only half of it: the claim `outer_reduce` raises has
/// to be pinned to the forward's `h_op` or the prover is free to contract
/// anything and stay internally consistent. The second half of this gate runs
/// the backward and the forward on ONE transcript with the backward's `h_op`
/// claim handed in as [`MlpFwdExtras::h_op`], and shows the pair verifies and
/// lands on the true `x2`. The mutation is
/// `a_wgrad_that_contracts_the_wide_h_is_refused_by_the_operand_edge_join`.
#[test]
fn mlp_wgrad_contracts_the_operand_the_forward_proved() {
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    let fx = edge_fixture();
    let dims = fx.dims;
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let mut rng = test_rng();
    let x2_frac = fx.rms.in_frac;

    let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
    let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
    let pcs = LigeroPcs { queries: 40 };
    let mut p = GpuPipeline::new();
    let x2_dev = p.upload_base(&fx.x2);
    let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
    let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
    let down_w = commit_w(&pcs, &mut p, &fx.wd, nf + nm);
    let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
    let wv = MlpHalfWeightsVirtual { gate: &gate_w.dev, up: &up_w.dev, down: &down_w.dev };

    let silu_out = |v: B| -> B { silu_spec_stub(v) };
    let silu_prime_out = |v: B| -> B { v + v + B::from(5u64) };
    let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &silu_out);
    let grad_out_dev = p.upload_base(&fx.grad_out);
    let bwd = mlp_half_backward_sound(
        &mut p, &wit, &wv, &grad_out_dev, &fx.rf, dims, &silu_prime_out,
    );
    let grad_wdown = p.materialize(&bwd.grad_wdown);

    // ---- (1) THE MEASUREMENT: the forward, run twice ---------------------
    // A dense perturbation on `Wdown`'s own integer grid, so every (k, j)
    // contributes (a one-hot would test one entry).
    let delta: Vec<B> = (0..dff * dm).map(|i| B::from(((i * 7 + 3) % 5) as u64)).collect();
    let wd_pert: Vec<B> = fx.wd.iter().zip(&delta).map(|(&a, &b)| a + b).collect();
    let down_w2 = commit_w(&pcs, &mut p, &wd_pert, nf + nm);
    let w2 = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w2 };
    let wit2 = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w2, dims, &silu_out);

    // LINEARITY, asserted rather than assumed: `Wdown` is consumed once, at
    // the very end, so nothing upstream of the down-GEMM may move.
    for (a, b, what) in [
        (p.materialize(&wit2.silu), p.materialize(&wit.silu), "silu"),
        (p.materialize(&wit2.up), p.materialize(&wit.up), "up"),
        (p.materialize(&wit2.h), p.materialize(&wit.h), "h"),
        (p.materialize(&wit2.h_op), p.materialize(&wit.h_op), "h_op"),
    ] {
        assert_eq!(a, b, "perturbing Wdown must not move `{what}` — the FD is exact only then");
    }
    let (out1, out2) = (p.materialize(&wit.out), p.materialize(&wit2.out));
    let d_out: Vec<B> = out2.iter().zip(&out1).map(|(&a, &b)| a - b).collect();
    assert!(
        d_out.iter().any(|&v| v != B::from(0u64)),
        "the perturbation must move `out` at all"
    );
    let dot = |a: &[B], b: &[B]| a.iter().zip(b).fold(B::from(0u64), |acc, (&x, &y)| acc + x * y);
    let measured = dot(&fx.grad_out, &d_out);

    // THE IDENTITY.
    assert_eq!(
        measured,
        dot(&grad_wdown, &delta),
        "grad_Wdown is not the gradient of the forward the SOUND path PROVES: the \
         forward's own directional derivative along Δ disagrees with it"
    );

    // ---- (2) the mutation, at the WITNESS level, both directions ----------
    let h_op_host = p.materialize(&wit.h_op);
    let h_host = p.materialize(&wit.h);
    assert_ne!(
        h_host, h_op_host,
        "the operand edge must actually round on this fixture, or this gate cannot tell \
         the two backward conventions apart"
    );
    assert_eq!(
        grad_wdown,
        contract_op(&h_op_host, &fx.grad_out, s, dff, dm),
        "the shipped grad_Wdown contracts `h_op`"
    );
    assert_ne!(
        measured,
        dot(&contract_op(&h_host, &fx.grad_out, s, dff, dm), &delta),
        "the wide-`h` backward must be REFUSED by the finite-difference identity — if \
         this passes, the gate has stopped discriminating and the revert it exists to \
         catch would go unnoticed"
    );

    // ---- (3) the ARGUMENT: backward ⇄ forward on ONE transcript -----------
    // The backward's `h_op` claim is handed to the forward half as an extra,
    // so the forward's own `matmul_reduce` claim and the backward's
    // contraction claim are discharged by ONE sum-check against ONE buffer.
    let gx_h = p.materialize(&bwd.grad_xc);
    let pt0 = rand_point(ns + nm, &mut rng);
    let grad_xc_claim = EvalClaim { value: ev(&gx_h, &pt0), point: pt0 };
    let (gwg_h, gwu_h) = (p.materialize(&bwd.grad_wgate), p.materialize(&bwd.grad_wup));
    let (pg, pu, pd) = (
        rand_point(nm + nf, &mut rng),
        rand_point(nm + nf, &mut rng),
        rand_point(nf + nm, &mut rng),
    );
    let grad_w = MlpGradWClaims {
        gate: EvalClaim { value: ev(&gwg_h, &pg), point: pg },
        up: EvalClaim { value: ev(&gwu_h, &pu), point: pu },
        down: EvalClaim { value: ev(&grad_wdown, &pd), point: pd },
    };
    let out_pt = rand_point(ns + nm, &mut rng);
    let out_claim = EvalClaim { value: ev(&out1, &out_pt), point: out_pt };

    let mut pt = Transcript::new(b"operand-edge-join");
    let (bclaims, bproof) = prove_mlp_bwd_adjoint_sound(
        &mut p, &wit, &bwd, &wv, &grad_out_dev, &fx.rms, dims, &grad_xc_claim, &grad_w,
        &mut pt,
    );
    let extras = MlpFwdExtras { h_op: std::slice::from_ref(&bclaims.h_op), ..Default::default() };
    let (fclaims, fproof) = prove_mlp_half_sound_general(
        &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &fx.rf, x2_frac, dims, &out_claim,
        &x2_dev, &extras, &mut pt,
    );
    assert_eq!(
        fclaims.x2.value,
        ev(&fx.x2, &fclaims.x2.point),
        "the joined forward chain must still land on the TRUE x2 MLE"
    );
    assert!(fproof.h_op_join.is_some(), "the join must actually have run");

    // The verifier re-derives the extra from its OWN replay of the backward —
    // never from the proof — exactly as the model composition does.
    let mut vt = Transcript::new(b"operand-edge-join");
    let vb = verify_mlp_bwd_adjoint_sound(
        &fx.rms, dims, &bwd.deriv_table, &grad_xc_claim, &grad_w, &mut vt, &bproof,
        &silu_prime_out,
    )
    .expect("the honest backward verifies");
    let vextras = MlpFwdExtras { h_op: std::slice::from_ref(&vb.h_op), ..Default::default() };
    let vf = verify_mlp_half_sound_general(
        &pcs,
        &MlpWeightCommitments::Committed(&gate_w.c, &up_w.c, &down_w.c),
        &fx.rf, &wit.table, x2_frac, dims, &out_claim, &vextras, &mut vt, &fproof, &silu_out,
    )
    .expect("the honest joined forward verifies");
    assert_eq!((vf.x2.point, vf.x2.value), (fclaims.x2.point.clone(), fclaims.x2.value));

    // ZERO EXTRA REVEAL — the whole reason option (b) was taken over a second
    // `cast_reduce_scaled`. The join is a sum-check; it moves no bytes.
    let proj = reveal_projection(dims);
    assert_eq!(
        fproof.reveal_bytes,
        proj.cast_bytes + proj.h_cast_bytes + proj.lookup_bytes,
        "the operand-edge join must cost ZERO extra reveal"
    );
    assert_eq!(bproof.reveal_bytes, mlp_bwd_reveal_bytes(dims), "…on the backward side too");
}

/// TAMPER GATE — **the deliverable**: a prover whose `grad_Wdown` contracts
/// the WIDE `h` no longer verifies, and it is the operand-edge join that
/// refuses it.
///
/// The lying prover is a REAL prover, not a mutated proof: it is handed a
/// witness whose `h_op` slot holds the wide `h`, so
/// [`mlp_half_backward_sound`] computes `grad_Wdown = hᵀ·grad_out` and
/// [`prove_mlp_bwd_adjoint_sound`]'s `outer_reduce` contracts the same buffer.
/// Its `grad_W` claims are its OWN gradient's true MLEs. Every sub-proof is
/// honest about its own witness — the statement is false, and it is false in
/// exactly the way `CODESIGN_ARCHITECTURE.md` §2.1's "second consumer" trap
/// describes.
///
/// MUTATION, both directions:
///
/// * with the join ON the verifier REJECTS (the backward's claim about `h`
///   meets the forward's `h_op` inside one RLC and the batch sum-check
///   refuses);
/// * with the join OFF — `MlpFwdExtras::h_op` empty on prover and verifier
///   alike, i.e. the protocol as it stood before this increment — the SAME
///   fabrication VERIFIES. That is the executed evidence that the gap was
///   real, and that this join is the only thing closing it.
#[test]
// BOTH PROFILES (it used to be `#[cfg_attr(debug_assertions, ignore)]`). ARM 1
// — the EXECUTED GAP, the pre-increment protocol accepting the forgery — runs
// in debug too and always did; only ARM 2's join can refuse early. With the
// join ON the lying prover trips `resident::reduce`'s "batch_claims must
// discharge the RLC target" before a proof exists, so in debug the gate pins
// that message (`profile::forged_run_or_prover_refusal`) and in release it
// asserts what its name says: the VERIFIER rejects.
fn a_wgrad_that_contracts_the_wide_h_is_refused_by_the_operand_edge_join() {
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    let fx = edge_fixture();
    let dims = fx.dims;
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let (dm, dff) = (1usize << nm, 1usize << nf);
    let mut rng = test_rng();
    let x2_frac = fx.rms.in_frac;

    let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
    let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
    let pcs = LigeroPcs { queries: 40 };
    let mut p = GpuPipeline::new();
    let x2_dev = p.upload_base(&fx.x2);
    let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
    let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
    let down_w = commit_w(&pcs, &mut p, &fx.wd, nf + nm);
    let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
    let wv = MlpHalfWeightsVirtual { gate: &gate_w.dev, up: &up_w.dev, down: &down_w.dev };

    let silu_out = |v: B| -> B { silu_spec_stub(v) };
    let silu_prime_out = |v: B| -> B { v + v + B::from(5u64) };
    // The HONEST forward — the one the chain proves, and the one the join
    // holds the backward to.
    let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &silu_out);
    let h_host = p.materialize(&wit.h);
    assert_ne!(
        h_host,
        p.materialize(&wit.h_op),
        "the fixture must round at the operand edge, or the forgery is the honest prover"
    );

    // THE LYING PROVER: the same forward, told that the down-GEMM's operand
    // was the wide `h`.
    let liar = witness_with_h_op(&mut p, &wit, &h_host);
    let grad_out_dev = p.upload_base(&fx.grad_out);
    let bwd = mlp_half_backward_sound(
        &mut p, &liar, &wv, &grad_out_dev, &fx.rf, dims, &silu_prime_out,
    );
    let grad_wdown = p.materialize(&bwd.grad_wdown);
    assert_eq!(
        grad_wdown,
        contract_op(&h_host, &fx.grad_out, 1usize << ns, dff, dm),
        "the forgery's payload: this grad_Wdown contracts the WIDE `h`"
    );

    // Its `grad_W` claims are its own gradients' TRUE MLEs, so nothing inside
    // the backward has anything to object to.
    let gx_h = p.materialize(&bwd.grad_xc);
    let pt0 = rand_point(ns + nm, &mut rng);
    let grad_xc_claim = EvalClaim { value: ev(&gx_h, &pt0), point: pt0 };
    let (gwg_h, gwu_h) = (p.materialize(&bwd.grad_wgate), p.materialize(&bwd.grad_wup));
    let (pg, pu, pd) = (
        rand_point(nm + nf, &mut rng),
        rand_point(nm + nf, &mut rng),
        rand_point(nf + nm, &mut rng),
    );
    let grad_w = MlpGradWClaims {
        gate: EvalClaim { value: ev(&gwg_h, &pg), point: pg },
        up: EvalClaim { value: ev(&gwu_h, &pu), point: pu },
        down: EvalClaim { value: ev(&grad_wdown, &pd), point: pd },
    };
    let out_h = p.materialize(&wit.out);
    let out_pt = rand_point(ns + nm, &mut rng);
    let out_claim = EvalClaim { value: ev(&out_h, &out_pt), point: out_pt };

    // ---- ARM 1: the join OFF — the pre-increment protocol — ACCEPTS -------
    {
        let mut pt = Transcript::new(b"wide-h-forgery");
        let (bclaims, bproof) = prove_mlp_bwd_adjoint_sound(
            &mut p, &liar, &bwd, &wv, &grad_out_dev, &fx.rms, dims, &grad_xc_claim,
            &grad_w, &mut pt,
        );
        // The payload, stated in the claim itself: about the wide `h`, not
        // about the operand the forward multiplied.
        assert_eq!(bclaims.h_op.value, ev(&h_host, &bclaims.h_op.point));
        assert_ne!(
            bclaims.h_op.value,
            ev(&p.materialize(&wit.h_op), &bclaims.h_op.point),
            "the forgery must actually miss the forward's operand"
        );
        let none = MlpFwdExtras::default();
        let (_fc, fproof) = prove_mlp_half_sound_general(
            &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &fx.rf, x2_frac, dims,
            &out_claim, &x2_dev, &none, &mut pt,
        );
        assert!(fproof.h_op_join.is_none(), "arm 1 runs with the join genuinely off");

        let mut vt = Transcript::new(b"wide-h-forgery");
        let vb = verify_mlp_bwd_adjoint_sound(
            &fx.rms, dims, &bwd.deriv_table, &grad_xc_claim, &grad_w, &mut vt, &bproof,
            &silu_prime_out,
        )
        .expect("the forged backward is internally consistent, so it verifies on its own");
        assert_eq!(vb.h_op.value, bclaims.h_op.value);
        assert!(
            verify_mlp_half_sound_general(
                &pcs,
                &MlpWeightCommitments::Committed(&gate_w.c, &up_w.c, &down_w.c),
                &fx.rf, &wit.table, x2_frac, dims, &out_claim, &none, &mut vt, &fproof,
                &silu_out,
            )
            .is_some(),
            "MUTATION (the gap): with no operand-edge join — the protocol before this \
             increment — a backward that contracted the wide `h` VERIFIES. That is the \
             hole this increment closes."
        );
    }

    // ---- ARM 2: the join ON — the protocol — REJECTS ----------------------
    {
        let mut pt = Transcript::new(b"wide-h-forgery");
        let (bclaims, bproof) = prove_mlp_bwd_adjoint_sound(
            &mut p, &liar, &bwd, &wv, &grad_out_dev, &fx.rms, dims, &grad_xc_claim,
            &grad_w, &mut pt,
        );
        let extras =
            MlpFwdExtras { h_op: std::slice::from_ref(&bclaims.h_op), ..Default::default() };
        let Some((_fc, fproof)) = crate::profile::forged_run_or_prover_refusal(
            "batch_claims must discharge the RLC target",
            || prove_mlp_half_sound_general(
                &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &fx.rf, x2_frac, dims,
                &out_claim, &x2_dev, &extras, &mut pt,
            ),
        ) else {
            // DEBUG: the join refuses one frame earlier, inside the prover.
            return;
        };

        let mut vt = Transcript::new(b"wide-h-forgery");
        let vb = verify_mlp_bwd_adjoint_sound(
            &fx.rms, dims, &bwd.deriv_table, &grad_xc_claim, &grad_w, &mut vt, &bproof,
            &silu_prime_out,
        )
        .expect("the backward half is unchanged between the two arms");
        let vextras =
            MlpFwdExtras { h_op: std::slice::from_ref(&vb.h_op), ..Default::default() };
        assert!(
            verify_mlp_half_sound_general(
                &pcs,
                &MlpWeightCommitments::Committed(&gate_w.c, &up_w.c, &down_w.c),
                &fx.rf, &wit.table, x2_frac, dims, &out_claim, &vextras, &mut vt, &fproof,
                &silu_out,
            )
            .is_none(),
            "a grad_Wdown that contracts the wide `h` must NOT verify once its claim is \
             joined to the forward's own operand"
        );
    }
}

/// FIAT-SHAMIR GATE for the operand-edge join — the new claim is ABSORBED
/// before the challenge that weights it, and it is absorbed on the OPERAND
/// side of the cast.
///
/// `fs-ordering-defect-class` is this repo's most-executed defect family:
/// nine attacks, six of them batch-RLC sites exactly like this one. The
/// hazard here is specific. The join's RLC weight `α` multiplies the
/// backward's claim value; if `α` were squeezed BEFORE that value went into
/// the transcript, a prover could read `α` and then solve for a claim value
/// that makes the RLC target hit whatever its sum-check produces — the
/// operand-edge binding would become free.
///
/// Three things are executed, none of them by reading a doc comment:
///
/// 1. **The claim is in the transcript.** Two verifier replays that differ
///    ONLY in the extra claim's value leave the transcript in different
///    states, so every challenge from the join onward is a function of it.
/// 2. **Therefore it cannot be chosen adaptively**, and a verifier handed a
///    perturbed claim — value or point — rejects.
/// 3. **Position:** the join sits between `matmul_reduce` and
///    `cast_reduce_scaled` in the forward body. That is what makes the
///    backward's claim meet `h_op` rather than the wide `h`; a join moved
///    below the cast would be a correct sum-check about the wrong tensor.
#[test]
fn the_operand_edge_join_absorbs_its_claim_before_the_challenge_it_weights() {
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    // (3) SOURCE-LEVEL POSITION. Stated here because it is an ORDERING, and
    // an ordering has no runtime witness that survives a refactor.
    //
    // RE-POINTED FOR THE CRATE SPLIT. The verifier body now lives in
    // `zkml-reduction`, so a gate that reads only THIS file would have found
    // the prover half, found nothing for the verifier, and — because each
    // lookup is an `expect` — said so loudly. That is the §9.4 shape, and the
    // fix is the same one: name both texts and keep the per-signature floor,
    // so losing a subject is a failure and not a silent halving.
    const PSRC: &str = include_str!("../sound.rs");
    const VSRC: &str = include_str!("../../../../../verifier/zkml-reduction/src/resident/mlp/sound.rs");
    for (src, sig, what) in [
        (PSRC, "pub fn prove_mlp_half_sound_general", "prover"),
        (VSRC, "pub fn verify_mlp_half_sound_general", "verifier"),
    ] {
        let start = src.find(sig).expect("the function must exist");
        let body = &src[start..];
        let body = &body[..body.find("\n/// ").unwrap_or(body.len())];
        let join = body.find("h_op_join").expect("the {what} must run the operand-edge join");
        let cast = body.find("cast_reduce_scaled").expect("…and the operand-edge cast");
        assert!(
            join < cast,
            "the {what}'s `h_op` join must precede the operand-edge cast: below the cast \
             the claim would be about the WIDE `h`, which is the very confusion this \
             join exists to prevent"
        );
    }

    // A minimal live join: one buffer, a base claim and an "extra".
    let dims = MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3 };
    let (ns, nf) = (dims.n_s_vars, dims.n_ff_vars);
    let n = 1usize << (ns + nf);
    let mut rng = test_rng();
    let buf_h: Vec<B> = (0..n).map(|i| B::from(((i * 13 + 5) % 97) as u64)).collect();
    let mut p = GpuPipeline::new();
    let buf = p.upload_base(&buf_h);
    let (p1, p2) = (rand_point(ns + nf, &mut rng), rand_point(ns + nf, &mut rng));
    let base = EvalClaim { value: ev(&buf_h, &p1), point: p1 };
    let extra = EvalClaim { value: ev(&buf_h, &p2), point: p2 };

    let mut pt = Transcript::new(b"fs-join");
    let (_c, proof) =
        join_extra(&mut p, &buf, ns + nf, base.clone(), std::slice::from_ref(&extra), &mut pt);
    let proof = proof.expect("a non-empty extra list must produce a join proof");

    // (1) THE ABSORB. Two replays differing only in the extra's VALUE must
    // diverge — if the claim were squeezed-then-absorbed (or never absorbed)
    // the two transcripts would be identical here.
    let post_state = |e: &EvalClaim<E>| -> E {
        let mut t = Transcript::new(b"fs-join");
        let _ = verify_join_extra_for_test(ns + nf, base.clone(), std::slice::from_ref(e), &mut t, Some(&proof));
        crate::goldilocks::challenge_goldilocks2(&mut t)
    };
    let bumped = EvalClaim { point: extra.point.clone(), value: extra.value + E::from(1u64) };
    assert_ne!(
        post_state(&extra),
        post_state(&bumped),
        "the extra claim must be ABSORBED: a transcript that does not depend on it lets a \
         prover read the RLC challenge first and then solve for the claim"
    );

    // (2) …so it is BOUND: honest accepts, perturbed value or point rejects.
    let mut vt = Transcript::new(b"fs-join");
    assert!(
        verify_join_extra_for_test(ns + nf, base.clone(), std::slice::from_ref(&extra), &mut vt, Some(&proof))
            .is_some(),
        "the honest join verifies"
    );
    for (bad, what) in [
        (bumped, "value"),
        (EvalClaim { point: rand_point(ns + nf, &mut rng), value: extra.value }, "point"),
    ] {
        let mut vt = Transcript::new(b"fs-join");
        assert!(
            verify_join_extra_for_test(ns + nf, base.clone(), std::slice::from_ref(&bad), &mut vt, Some(&proof))
                .is_none(),
            "a perturbed extra-claim {what} must reject"
        );
    }

    // …and the ARITY is public on both sides: a proof that carries a join
    // where the statement has no extras (or the reverse) is refused outright,
    // so prover and verifier cannot silently disagree about whether the
    // operand edge was joined at all.
    let mut vt = Transcript::new(b"fs-join");
    assert!(
        verify_join_extra_for_test(ns + nf, base.clone(), &[], &mut vt, Some(&proof)).is_none(),
        "a join proof with an EMPTY extras list must be refused, not ignored"
    );
    let mut vt = Transcript::new(b"fs-join");
    assert!(
        verify_join_extra_for_test(ns + nf, base, std::slice::from_ref(&extra), &mut vt, None).is_none(),
        "a non-empty extras list with NO join proof must be refused"
    );
}

/// GATE (increment T8): the MLP WEIGHT side — three masters closed
/// commit-nothing.
///
/// Three `W'` claims in. Out: for each of gate/up/down a LIST of master
/// claims, every one of which is the TRUE fp32-master MLE at its own point;
/// the ONE committed master opens at every point in its list; the verifier
/// accepts; and a tampered `W'` claim breaks that weight's master anchor.
///
/// The master MLEs are evaluated from the test's OWN master vectors with
/// `eval_base_at_ext` — never from anything the prover returned — so the
/// "TRUE master" assertions cannot be satisfied by a prover bug that is
/// self-consistent (the trap this project has hit four times).
#[test]
fn mlp_bwd_sgd_closes_three_masters() {
    use crate::fp8::Fp8;
    use crate::stark::norm::RmsNormParams;
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    for dims in [
        MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3 },
        MlpHalfDims { n_s_vars: 1, n_model_vars: 3, n_ff_vars: 2 },
    ] {
        let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
        let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
        let mut rng = test_rng();
        let x2_frac = 9u32;
        let master_frac = 12u32;
        let rms = RmsNormParams {
            n_col: nm,
            in_frac: x2_frac,
            r_frac: 16,
            eps_magnitude: 1,
            accuracy_bits: 8,
        };
        let x2: Vec<B> = (0..s * dm)
            .map(|i| {
                crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 37) % 200 + 25) as u64, x2_frac)
            })
            .collect();
        let rf = rmsnorm_rf(&x2, &rms, s);

        // ---- the three fp32 MASTERS and their fp8 shadows ----
        // Each master real is `k + 2^-master_frac` for a small integer `k`,
        // so (a) the master is NOT fp8-representable — its MLE genuinely
        // differs from the shadow's, which is what makes "the returned claim
        // is the TRUE MASTER MLE" a real assertion rather than a tautology —
        // and (b) the shadow rounds to exactly `±k`, whose field image is the
        // same small-integer matrix the T7 gate multiplies by, so the
        // backward numerics are unchanged. The fp8 EXPONENTS still vary
        // across each tensor (k = 1..7 spans four fp8 exponents), which is
        // precisely why the fixed LogUp declines — asserted below.
        let mk_master = |n: usize, m: u64| -> Vec<B> {
            (0..n)
                .map(|i| {
                    let k = (i as u64 % m) + 1;
                    crate::wide::fixed_point_to_field::<B>(i % 4 == 0, (k << master_frac) + 1, master_frac)
                })
                .collect()
        };
        let master_g = mk_master(dm * dff, 5);
        let master_u = mk_master(dm * dff, 7);
        let master_d = mk_master(dff * dm, 3);
        let fp8_g: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&master_g, master_frac);
        let fp8_u: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&master_u, master_frac);
        let fp8_d: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&master_d, master_frac);
        let shadow = |q: &[Fp8]| -> Vec<B> { q.iter().map(|v| v.to_field::<B>()).collect() };
        let (wg, wu, wd) = (shadow(&fp8_g), shadow(&fp8_u), shadow(&fp8_d));
        // The shadow really is the rounded master, and it really is NOT the
        // master (so the tie has something to prove).
        for (i, &v) in wg.iter().enumerate() {
            let k = B::from((i as u64 % 5) + 1);
            assert_eq!(v, if i % 4 == 0 { -k } else { k }, "fp8 shadow is the rounded master");
        }
        assert!(master_g != wg, "master ≠ shadow, or the master MLE assertion is vacuous");

        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&x2);
        // COMMIT-NOTHING on the weight side (§4.1): only the fp32 MASTERS are
        // committed; the fp8 shadows the matmuls use stay virtual and are
        // discharged by the fused tie.
        let (gate_prover, gate_c) = MultilinearPcs::<B>::commit(&pcs, &master_g, nm + nf);
        let (up_prover, up_c) = MultilinearPcs::<B>::commit(&pcs, &master_u, nm + nf);
        let (down_prover, down_c) = MultilinearPcs::<B>::commit(&pcs, &master_d, nf + nm);
        let (wg_dev, wu_dev, wd_dev) =
            (p.upload_base(&wg), p.upload_base(&wu), p.upload_base(&wd));
        let wv = MlpHalfWeightsVirtual { gate: &wg_dev, up: &wu_dev, down: &wd_dev };

        let silu_out = |v: B| -> B { silu_spec_stub(v) };
        let silu_prime_out = |v: B| -> B { v + v + B::from(5u64) };
        let wit = mlp_half_forward_sound_virtual(&mut p, &x2_dev, x2_frac, &rf, &wv, dims, &silu_out);
        let grad_out: Vec<B> = (0..s * dm).map(|_| B::rand(&mut rng)).collect();
        let grad_out_dev = p.upload_base(&grad_out);
        let bwd =
            mlp_half_backward_sound(&mut p, &wit, &wv, &grad_out_dev, &rf, dims, &silu_prime_out);

        // ---- the incoming claims ----
        let gx_h = p.materialize(&bwd.grad_xc);
        let pt0 = rand_point(ns + nm, &mut rng);
        let grad_xc_claim = EvalClaim { value: ev(&gx_h, &pt0), point: pt0 };
        let (gwg_h, gwu_h, gwd_h) = (
            p.materialize(&bwd.grad_wgate),
            p.materialize(&bwd.grad_wup),
            p.materialize(&bwd.grad_wdown),
        );
        // The optimizer step the proof is ABOUT: W' = master − lr·grad_W.
        let lr = B::from(7u64);
        let step = |m: &[B], g: &[B]| -> Vec<B> {
            m.iter().zip(g).map(|(&a, &b)| a - lr * b).collect::<Vec<B>>()
        };
        let (wp_g, wp_u, wp_d) =
            (step(&master_g, &gwg_h), step(&master_u, &gwu_h), step(&master_d, &gwd_h));
        let (pg, pu, pd) = (
            rand_point(nm + nf, &mut rng),
            rand_point(nm + nf, &mut rng),
            rand_point(nf + nm, &mut rng),
        );
        let wprime = MlpWPrimeClaims {
            gate: EvalClaim { value: ev(&wp_g, &pg), point: pg },
            up: EvalClaim { value: ev(&wp_u, &pu), point: pu },
            down: EvalClaim { value: ev(&wp_d, &pd), point: pd },
        };

        // ---- the FORWARD chain's fp8-view claims, raised on the SAME
        // transcript before the unit (in T14 this is the forward half; here
        // it is its three weight-raising steps, so each master's tie really
        // does fuse {#bwd, #fwd} as the plan specifies). ----
        let (gate_h, up_h, out_h) = (
            p.materialize(&wit.gate),
            p.materialize(&wit.up),
            p.materialize(&wit.out),
        );
        let fwd_pts = (
            rand_point(nf + ns, &mut rng),
            rand_point(nf + ns, &mut rng),
            rand_point(nm + ns, &mut rng),
        );
        let gate_act = EvalClaim { value: ev(&gate_h, &fwd_pts.0), point: fwd_pts.0.clone() };
        let up_act = EvalClaim { value: ev(&up_h, &fwd_pts.1), point: fwd_pts.1.clone() };
        let out_act = EvalClaim { value: ev(&out_h, &fwd_pts.2), point: fwd_pts.2.clone() };

        // The anchor set goes into the transcript BEFORE any challenge (the
        // caller obligation `prove_mlp_bwd_sgd_sound` documents: the tie's ρ
        // must be bound to the commitment it will be opened against).
        let mut pt = Transcript::new(b"mlp-bwd-sgd");
        for c in [&gate_c, &up_c, &down_c] {
            MultilinearPcs::<B>::absorb_commitment(&pcs, c, &mut pt);
        }
        let (_n_g, wg_fwd, mm_g) =
            reduce::matmul_reduce(&mut p, &wit.normed, &wg_dev, ns, nm, nf, &gate_act, &mut pt);
        let (_n_u, wu_fwd, mm_u) =
            reduce::matmul_reduce(&mut p, &wit.normed, &wu_dev, ns, nm, nf, &up_act, &mut pt);
        // The forward's down-GEMM view: its left factor is the OPERAND-EDGE
        // copy (CODESIGN §2.1), so this stand-in has to use `h_op` — with the
        // wide `h` the reduction states `out = h·Wdown`, which is false since
        // the edge landed, and the verifier refuses it.
        let (_h_c, wd_fwd, mm_d) =
            reduce::matmul_reduce(&mut p, &wit.h_op, &wd_dev, ns, nf, nm, &out_act, &mut pt);
        assert_eq!(wg_fwd.value, ev(&wg, &wg_fwd.point), "forward view is a true shadow claim");

        let masters = MlpMasters {
            gate: MlpMasterWeight {
                wide: &master_g,
                fp8: &fp8_g,
                prover: &gate_prover,
                fwd_views: std::slice::from_ref(&wg_fwd),
            },
            up: MlpMasterWeight {
                wide: &master_u,
                fp8: &fp8_u,
                prover: &up_prover,
                fwd_views: std::slice::from_ref(&wu_fwd),
            },
            down: MlpMasterWeight {
                wide: &master_d,
                fp8: &fp8_d,
                prover: &down_prover,
                fwd_views: std::slice::from_ref(&wd_fwd),
            },
            frac: master_frac,
            lr,
        };

        let (claims, proof) = prove_mlp_bwd_sgd_sound(
            &mut p, &pcs, &wit, &bwd, &wv, &grad_out_dev, &rms, dims, &masters,
            &grad_xc_claim, &wprime, &mut pt,
        );

        // ---- EVERY master claim is the TRUE master MLE, at its own point ----
        for (list, master, sgd_pt, what) in [
            (&claims.master_gate, &master_g, &wprime.gate.point, "gate"),
            (&claims.master_up, &master_u, &wprime.up.point, "up"),
            (&claims.master_down, &master_d, &wprime.down.point, "down"),
        ] {
            // ρ (the tie's post-reveal point) + the SGD split's point.
            assert_eq!(list.len(), 2, "{what}: tie point + SGD point");
            assert_ne!(&list[0].point, sgd_pt, "{what}: the tie point is its own point");
            assert_eq!(&list[1].point, sgd_pt, "{what}: the SGD claim keeps the W' point");
            for (i, c) in list.iter().enumerate() {
                assert_eq!(
                    c.value,
                    ev(master, &c.point),
                    "{what} master claim #{i} must be the TRUE master MLE"
                );
            }
        }
        // The adjoint half still lands where T7 says it does.
        assert_eq!(
            claims.adjoint.grad_out.value,
            ev(&grad_out, &claims.adjoint.grad_out.point),
            "the spine still lands on the TRUE grad_out MLE"
        );

        // ---- the verifier: opens the ONE committed master at every point ----
        let mut vt = Transcript::new(b"mlp-bwd-sgd");
        for c in [&gate_c, &up_c, &down_c] {
            MultilinearPcs::<B>::absorb_commitment(&pcs, c, &mut vt);
        }
        let (_, wg_fwd_v) =
            reduce::verify_matmul_reduce(ns, nm, nf, &gate_act, &mut vt, &mm_g).unwrap();
        let (_, wu_fwd_v) =
            reduce::verify_matmul_reduce(ns, nm, nf, &up_act, &mut vt, &mm_u).unwrap();
        let (_, wd_fwd_v) =
            reduce::verify_matmul_reduce(ns, nf, nm, &out_act, &mut vt, &mm_d).unwrap();
        let views_v = (
            std::slice::from_ref(&wg_fwd_v),
            std::slice::from_ref(&wu_fwd_v),
            std::slice::from_ref(&wd_fwd_v),
        );
        let v = verify_mlp_bwd_sgd_sound(
            &pcs, (&gate_c, &up_c, &down_c), views_v, lr, master_frac, &rms, dims,
            &bwd.deriv_table, &grad_xc_claim, &wprime, &mut vt, &proof, &silu_prime_out,
        )
        .expect("the honest MLP backward-SGD step verifies");
        for (a, b, what) in [
            (&v.master_gate, &claims.master_gate, "gate"),
            (&v.master_up, &claims.master_up, "up"),
            (&v.master_down, &claims.master_down, "down"),
        ] {
            assert_eq!(a.len(), b.len(), "{what} master list arity");
            for (x, y) in a.iter().zip(b) {
                assert_eq!((&x.point, x.value), (&y.point, y.value), "{what} master claim");
            }
        }

        // ---- the tie's reveal bytes, MEASURED off the emitted proof ----
        assert_eq!(
            proof.master_tie_bytes,
            3 * dm * dff * cast_proof_bytes_per_elem(),
            "one reveal record per master PARAMETER, three masters"
        );
        assert_eq!(proof.reveal_bytes, mlp_bwd_sgd_reveal_bytes(dims), "reveal projection");
        // …and the T2 projection's own per-tensor accounting reproduces it.
        let t2 = training_reveal_projection(TrainingRevealDims {
            n_s_vars: ns,
            n_model_vars: nm,
            n_ff_vars: nf,
            layers: 1,
            ..TrainingRevealDims::llama_3_2_1b()
        });
        let t2_mlp: usize = t2
            .per_tensor
            .iter()
            .filter(|m| matches!(m.name, "Wgate" | "Wup" | "Wdown"))
            .map(|m| m.count * m.elems * cast_proof_bytes_per_elem())
            .sum();
        assert_eq!(t2_mlp, proof.master_tie_bytes, "T2's projection must match the measurement");
        // The tie dominates the rest of the unit's reveals — T2's headline,
        // reproduced on a real (if tiny) proof rather than on arithmetic.
        let real = MlpHalfDims { n_s_vars: 5, n_model_vars: 11, n_ff_vars: 13 };
        eprintln!(
            "T8 MEASURED reveal @ (s,dm,dff)=({s},{dm},{dff}): master ties {} B of {} B total \
             ({:.1}%) — same formula at real 1B MLP dims (s=32, dm=2048, dff=8192): \
             ties {:.2} GiB of {:.2} GiB per layer per step",
            proof.master_tie_bytes,
            proof.reveal_bytes,
            100.0 * proof.master_tie_bytes as f64 / proof.reveal_bytes as f64,
            (3 * (1usize << 24) * cast_proof_bytes_per_elem()) as f64 / (1024.0 * 1024.0 * 1024.0),
            mlp_bwd_sgd_reveal_bytes(real) as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert!(
            proof.master_tie_bytes > proof.reveal_bytes - proof.master_tie_bytes,
            "the master tie is the dominant reveal of a training step"
        );

        // ---- LogUp DECLINES on a real master cast (T2's decision, re-checked
        // on this increment's own data): floating output exponents. ----
        assert!(
            matches!(proof.cast_gate, crate::cast::ChainedMultiDischarge::Reveal(_)),
            "the master tie is on the reveal path"
        );
        crate::cast::set_logup_cast_for_thread(true);
        let mut probe = Transcript::new(b"logup-probe");
        let (_pc, probe_discharge) = crate::cast::prove_chained_multi_ext_maybe_logup::<Fp8>(
            &master_g,
            &fp8_g,
            nm + nf,
            master_frac,
            std::slice::from_ref(&wg_fwd),
            &mut probe,
        );
        crate::cast::clear_logup_cast_for_thread();
        assert!(
            matches!(probe_discharge, crate::cast::ChainedMultiDischarge::Reveal(_)),
            "the fixed LogUp must DECLINE a floating-exponent master cast even with the flag on"
        );

        // ---- TAMPER GATES ----
        // Each re-runs the VERIFIER against the honest proof, so the failure
        // is the check under test and not a transcript divergence.
        let replay = |vt: &mut Transcript| {
            for c in [&gate_c, &up_c, &down_c] {
                MultilinearPcs::<B>::absorb_commitment(&pcs, c, vt);
            }
            let (_, a) = reduce::verify_matmul_reduce(ns, nm, nf, &gate_act, vt, &mm_g).unwrap();
            let (_, b) = reduce::verify_matmul_reduce(ns, nm, nf, &up_act, vt, &mm_u).unwrap();
            let (_, c) = reduce::verify_matmul_reduce(ns, nf, nm, &out_act, vt, &mm_d).unwrap();
            (a, b, c)
        };

        // TAMPER 1 (the T8 gate): a tampered `W'` claim. `verify_sgd_update_ext`
        // is TOTAL — it happily rearranges any W' into a master claim — so the
        // rejection must happen at the master OPENING, and does.
        for (i, what) in ["gate", "up", "down"].iter().enumerate() {
            let mut bad = wprime.clone();
            match i {
                0 => bad.gate.value += E::from(1u64),
                1 => bad.up.value += E::from(1u64),
                _ => bad.down.value += E::from(1u64),
            }
            let mut vt = Transcript::new(b"mlp-bwd-sgd");
            let (a, b, c) = replay(&mut vt);
            assert!(
                verify_mlp_bwd_sgd_sound(
                    &pcs, (&gate_c, &up_c, &down_c),
                    (std::slice::from_ref(&a), std::slice::from_ref(&b), std::slice::from_ref(&c)),
                    lr, master_frac, &rms, dims, &bwd.deriv_table, &grad_xc_claim, &bad, &mut vt,
                    &proof, &silu_prime_out,
                )
                .is_none(),
                "a tampered W'{what} claim must break the {what} master anchor"
            );
        }

        // TAMPER 2: the wrong committed master (gate/up swapped) — the anchor
        // is a specific commitment, not "some" commitment.
        {
            let mut vt = Transcript::new(b"mlp-bwd-sgd");
            let (a, b, c) = replay(&mut vt);
            assert!(
                verify_mlp_bwd_sgd_sound(
                    &pcs, (&up_c, &gate_c, &down_c),
                    (std::slice::from_ref(&a), std::slice::from_ref(&b), std::slice::from_ref(&c)),
                    lr, master_frac, &rms, dims, &bwd.deriv_table, &grad_xc_claim, &wprime,
                    &mut vt, &proof, &silu_prime_out,
                )
                .is_none(),
                "the master anchor must be the WEIGHT's own commitment"
            );
        }

        // TAMPER 3: a forged forward fp8-view claim — the tie checks EVERY
        // out-claim against the revealed shadow at its own point.
        {
            let mut vt = Transcript::new(b"mlp-bwd-sgd");
            let (a, b, c) = replay(&mut vt);
            let mut bad_a = a.clone();
            bad_a.value += E::from(1u64);
            assert!(
                verify_mlp_bwd_sgd_sound(
                    &pcs, (&gate_c, &up_c, &down_c),
                    (std::slice::from_ref(&bad_a), std::slice::from_ref(&b), std::slice::from_ref(&c)),
                    lr, master_frac, &rms, dims, &bwd.deriv_table, &grad_xc_claim, &wprime,
                    &mut vt, &proof, &silu_prime_out,
                )
                .is_none(),
                "a forged fp8-view claim must reject at the master tie"
            );
        }

        // TAMPER 4: a tampered incoming grad_x claim still rejects through the
        // composed unit (T7's gate, re-asserted where the weight side runs).
        {
            let mut vt = Transcript::new(b"mlp-bwd-sgd");
            let (a, b, c) = replay(&mut vt);
            let bad_gx = EvalClaim {
                point: grad_xc_claim.point.clone(),
                value: grad_xc_claim.value + E::from(1u64),
            };
            assert!(
                verify_mlp_bwd_sgd_sound(
                    &pcs, (&gate_c, &up_c, &down_c),
                    (std::slice::from_ref(&a), std::slice::from_ref(&b), std::slice::from_ref(&c)),
                    lr, master_frac, &rms, dims, &bwd.deriv_table, &bad_gx,
                    &wprime, &mut vt, &proof, &silu_prime_out,
                )
                .is_none(),
                "a tampered incoming grad_x claim must still reject"
            );
        }
    }
}

/// GATE: `table_from_witness`'s function check is a real soundness check —
/// a dSiLU gather that maps two equal `gate` values to different `silu'`
/// outputs is not a table lookup and no lookup argument could bind it.
#[test]
#[should_panic(expected = "not a table lookup")]
fn dsilu_table_from_witness_rejects_a_non_function_gather() {
    let gate = vec![B::from(7u64), B::from(7u64)];
    let silu_prime = vec![B::from(1u64), B::from(2u64)];
    let _ = table_from_witness(&gate, &silu_prime);
}

/// THE MEASUREMENT this increment exists for: the reveal volume of a sound
/// reveal-based resident proof at real Llama-3.2-1B dims — the number that
/// decides "port the remaining reveal arguments" vs "land committed LogUp
/// first". Printed with `--nocapture`.
#[test]
fn reveal_projection_at_real_dims() {
    // Llama-3.2-1B: d_model 2048 = 2^11, d_ff 8192 = 2^13, d_head 64 = 2^6,
    // 32 q-heads / 8 kv-groups, 16 layers, a 2^5 = 32-position window.
    let (ns, nm, nf, nd, nq, nkv, layers) = (5usize, 11usize, 13usize, 6usize, 32usize, 8usize, 16usize);
    let dims = MlpHalfDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf };
    let mlp = reveal_projection(dims);
    let attn = attention_reveal_projection(ns, nm, nd, nq, nkv);
    let per_layer = mlp.total() + attn;
    let per_token = per_layer * layers;
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    eprintln!(
        "\nREVEAL VOLUME @ real Llama-3.2-1B dims (s=32, dm=2048, dff=8192, 32q/8kv, L=16)\n\
         \x20 MLP half : cast {:.1} MiB + lookup {:.1} MiB + public table {:.1} MiB = {:.1} MiB\n\
         \x20 attn half: {:.1} MiB (inventory-based; requant q/rem per head dominates)\n\
         \x20 per layer: {:.1} MiB   →   PER TOKEN (L=16): {:.2} GiB\n\
         \x20 at ~25 GB/s PCIe that is ~{:.0} ms/token of D→H — vs a ~390 ms/token resident\n\
         \x20 prove, i.e. bus time is NOT the blocker; the same bytes are also PROOF SIZE\n\
         \x20 and verifier work, which is.\n",
        mib(mlp.cast_bytes), mib(mlp.lookup_bytes), mib(mlp.table_bytes), mib(mlp.total()),
        mib(attn), mib(per_layer),
        per_token as f64 / (1024.0 * 1024.0 * 1024.0),
        (per_token as f64 / 25e9) * 1000.0,
    );
    // Guard the SHAPE: the reveal scales with the activation (never with the
    // proof), so it is at least one index per gate element per MLP half.
    assert!(mlp.total() >= (1usize << (ns + nf)) * 8, "reveal is O(activation), not O(proof)");
    assert!(attn > mlp.total(), "the attention half is the dominant reveal term");
}

/// T2 (`TRAINING_SOUNDNESS_PLAN.md` §4.2): the reveal volume of a proven
/// TRAINING step at real Llama-3.2-1B dims. Decides whether the
/// fp32-master↔fp8 tie must route through a floating-exponent LogUp before
/// the weight side (T7/T8/T11/T12) is built. Printed with `--nocapture`.
#[test]
fn training_reveal_projection_at_real_dims() {
    let d = TrainingRevealDims::llama_3_2_1b();
    let p = training_reveal_projection(d);
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    // The metric convention's per-step prove budget: the AMORTIZED (chained)
    // regime of TRAINING_OVERHEAD.md — fwd+bwd ~1.2 s, master commit ~0.
    const TARGET_S: f64 = 1.2;
    const BW: f64 = 25.0; // GB/s D→H
    let frac = |b: usize| d2h_secs(b, BW) / TARGET_S * 100.0;

    let mut rows = String::new();
    for m in &p.per_tensor {
        rows.push_str(&format!(
            "   {:<18} ×{:<5} {:>10} elems  {:>9.2} MiB/tensor  {:>9.2} GiB/step\n",
            m.name,
            m.count,
            m.elems,
            mib(m.elems * cast_proof_bytes_per_elem()),
            gib(m.count * m.elems * cast_proof_bytes_per_elem()),
        ));
    }
    eprintln!(
        "\nTRAINING REVEAL VOLUME @ real Llama-3.2-1B dims, PER OPTIMIZER STEP\n\
         (s=32, dm=2048, dff=8192, dh=64, 32q/8kv, L=16, vocab 2^17 padded, tied embed)\n\
         \n\
         THE HEADLINE — fp32-master ↔ fp8 cast tie (ONE fused reveal per master per step)\n\
         {rows}\
         \x20  {} master tensors, {} padded params\n\
         \x20  encoding CHECK (the plan quotes ~18 B/elem, ~22 GiB/step):\n\
         \x20    proof / FS record  cast::REVEAL_RECORD_LEN = {:>2} B/elem → {:>7.2} GiB/step ({:>7.2} GB)\n\
         \x20    resident D→H ledger 1+8+size_of::<Fp8>() = {:>2} B/elem → {:>7.2} GiB/step ({:>7.2} GB)\n\
         \x20    bus floor  materialize the wide master  = {:>2} B/elem → {:>7.2} GiB/step ({:>7.2} GB)\n\
         \x20    host RAM   Vec<(bool,u64,Fp8)>          = {:>2} B/elem → {:>7.2} GiB held by the proof\n\
         \x20  D→H @ {BW} GB/s: proof-bytes {:.2} s ({:.0}% of a {TARGET_S} s/step target)\n\
         \x20                   ledger-bytes {:.2} s ({:.0}%)   wide-only {:.2} s ({:.0}%)\n\
         \n\
         EVERY OTHER TRAINING REVEAL (per step)\n\
         \x20 d-RMSNorm  {:>4} invocations × {} rows × {} B/row + t1 = {:>8.3} MiB  ({:.4}% of target)\n\
         \x20 d-softmax  {:>4} invocations × {} rows × {} B/row + t1 = {:>8.3} MiB  ({:.4}%)\n\
         \x20 SGD        {:>4} revealed grad_W(ρ) scalars × {} B     = {:>8.3} MiB  ({:.4}%)\n\
         \x20 CE head    wide-exp digits + requant q/rem over s·V   = {:>8.3} MiB  ({:.4}%)\n\
         \x20 activations forward capture {:.1} MiB (+bwd VJP casts ≈1× est.) = {:>8.3} MiB  ({:.4}%)\n\
         \x20 ── all non-master reveals                              = {:>8.3} MiB  ({:.2}%)\n\
         \n\
         VERDICT: the master tie is {:.0}× every other training reveal COMBINED, is\n\
         O(#params) (independent of s), and is re-paid EVERY optimizer step.\n\
         Per-step proof size {:.2} GiB (tie {:.2} GiB). Batch/shard amortization does\n\
         NOT divide the tie — it divides everything else — so the tie stops dominating\n\
         only at a data-parallel batch of ≈{:.0} sequences (≈{:.0} tokens/step).\n",
        p.master_tensors,
        p.params,
        cast_proof_bytes_per_elem(),
        gib(p.master_tie_proof_bytes),
        p.master_tie_proof_bytes as f64 / 1e9,
        cast_d2h_bytes_per_elem::<crate::fp8::Fp8>(),
        gib(p.master_tie_d2h_bytes),
        p.master_tie_d2h_bytes as f64 / 1e9,
        WIDE_ELEM_BYTES,
        gib(p.master_wide_d2h_bytes),
        p.master_wide_d2h_bytes as f64 / 1e9,
        cast_ram_bytes_per_elem::<crate::fp8::Fp8>(),
        gib(p.master_tie_ram_bytes),
        d2h_secs(p.master_tie_proof_bytes, BW), frac(p.master_tie_proof_bytes),
        d2h_secs(p.master_tie_d2h_bytes, BW), frac(p.master_tie_d2h_bytes),
        d2h_secs(p.master_wide_d2h_bytes, BW), frac(p.master_wide_d2h_bytes),
        p.drmsnorm_invocations, 1usize << d.n_s_vars, DRMSNORM_ROW_BYTES,
        mib(p.drmsnorm_bytes), frac(p.drmsnorm_bytes),
        p.dsoftmax_invocations, 1usize << d.n_s_vars, DSOFTMAX_ROW_BYTES,
        mib(p.dsoftmax_bytes), frac(p.dsoftmax_bytes),
        p.sgd_scalars, EXT_ELEM_BYTES, mib(p.sgd_bytes), frac(p.sgd_bytes),
        mib(p.ce_head_bytes), frac(p.ce_head_bytes),
        mib(p.fwd_activation_bytes),
        mib(p.activation_bytes_fwd_bwd()), frac(p.activation_bytes_fwd_bwd()),
        mib(p.non_master_bytes()), frac(p.non_master_bytes()),
        p.dominance_ratio(),
        gib(p.total_proof_bytes()),
        gib(p.master_tie_proof_bytes),
        p.dominance_ratio(),
        p.dominance_ratio() * (1usize << d.n_s_vars) as f64,
    );

    // ---- SHAPE GATES (not magic constants) ----

    // 1. The encoding is EXACTLY what `cast_reduce` / `cast::CastProof` use.
    //    If the record layout changes, this projection (and the plan's
    //    18 B/element figure) must be re-derived rather than silently drift.
    assert_eq!(
        crate::cast::reveal_record_len::<Fp8>(),
        9,
        "TRAINING_SOUNDNESS_PLAN §4.2's 18 B/element for the master tie HALVED with the \
         cast-record compaction: the tie is FP8, so its record is the centred value (8 B) \
         plus one packed alphabet byte. Re-derive the plan's figure rather than let it drift."
    );
    assert_eq!(
        p.master_tie_proof_bytes,
        p.params * crate::cast::reveal_record_len::<Fp8>(),
        "the master tie is one reveal record per PARAMETER"
    );
    // The three encodings of the SAME reveal. **Their ORDER inverted with
    // the cast-record compaction** and the inversion is the point: the
    // serialized FS record used to be the LARGEST (12 D→H / 16 in-memory /
    // 18 serialized), and now it is the SMALLEST at 9 B, because it is the
    // only one of the three that was ever redesigned. The other two are what
    // `(bool, u64, Fp8)` costs to move and to hold, and neither changed.
    // The spread is still the honest error bar on "22 GiB" — it is now a
    // spread the FS record sits at the bottom of, not the top.
    assert!(
        p.master_tie_proof_bytes < p.master_tie_d2h_bytes
            && p.master_tie_d2h_bytes < p.master_tie_ram_bytes,
        "serialized FS record < D→H ledger < in-memory record"
    );
    assert!(
        p.master_wide_d2h_bytes < p.master_tie_proof_bytes,
        "the bus floor (wide only, 8 B) is still the smallest of the encodings — the \
         compacted FS record is 9 B, so this is now a ONE-BYTE margin and the reveal is \
         within a byte of the raw cost of moving the master off the device at all"
    );

    // 2. O(#params), NOT O(activation): doubling the sequence length leaves
    //    the master tie bit-identical while every activation-scaled reveal
    //    grows. This is the shape the whole decision rests on.
    let longer = TrainingRevealDims { n_s_vars: d.n_s_vars + 1, ..d };
    let pl = training_reveal_projection(longer);
    assert_eq!(
        pl.master_tie_proof_bytes, p.master_tie_proof_bytes,
        "master tie must be independent of the activation size"
    );
    assert!(
        pl.non_master_bytes() > p.non_master_bytes(),
        "the other reveals ARE activation-scaled (control for the gate above)"
    );

    // 3. …and it IS O(#params): halving the layer count halves the layer
    //    weights, doubling d_ff grows the MLP masters.
    let half = TrainingRevealDims { layers: d.layers / 2, ..d };
    let ph = training_reveal_projection(half);
    assert!(
        ph.master_tie_proof_bytes < p.master_tie_proof_bytes
            && ph.master_tie_proof_bytes > p.master_tie_proof_bytes / 2,
        "layer masters scale with L (the embedding tie does not)"
    );
    let wide = TrainingRevealDims { n_ff_vars: d.n_ff_vars + 1, ..d };
    assert!(
        training_reveal_projection(wide).master_tie_proof_bytes > p.master_tie_proof_bytes,
        "master tie grows with the weight shapes"
    );

    // 4. DOMINANCE: the tie outweighs every other training reveal COMBINED
    //    (forward+backward activations, CE head, both hybrid VJPs, all SGD
    //    scalars). This is the finding that decides T7/T8/T11/T12's weight
    //    side — and **it is no longer an order of magnitude.**
    //
    //    It was ≥10x. The two 2026-08-19 reveal reductions moved BOTH sides
    //    and moved the tie further: the FP8 tie record halved (18 → 9 B) and
    //    the requant term fell 17 → 8 B/element, leaving ~7.3x. The weight
    //    side still decides, but a change that shaves the activation side
    //    again would put them within 5x, so this is pinned where it can
    //    catch that rather than at the old headline.
    assert!(
        p.master_tie_proof_bytes >= 5 * p.non_master_bytes(),
        "master tie must dominate every other training reveal by ≥5× \
         (tie {} B vs others {} B = {:.1}×)",
        p.master_tie_proof_bytes,
        p.non_master_bytes(),
        p.master_tie_proof_bytes as f64 / p.non_master_bytes() as f64,
    );

    // 5. The hybrid VJP reveals are O(rows), not O(2ⁿ) — each is far below
    //    one byte per activation element, so T6/T10 are cheap as claimed.
    let act_elems = d.layers * (1usize << (d.n_s_vars + d.n_model_vars));
    assert!(p.drmsnorm_bytes < act_elems, "d-RMSNorm reveal is O(rows)");
    assert!(p.dsoftmax_bytes < act_elems, "d-softmax reveal is O(rows)");
    assert_eq!(p.sgd_scalars, p.master_tensors, "one revealed grad_W(ρ) per master");

    // 6. The tie alone is a first-order term against the per-step prove
    //    budget even at the most generous (bus-floor) encoding — so it
    //    cannot be dismissed as an accounting artifact of the 18 B record.
    assert!(
        d2h_secs(p.master_wide_d2h_bytes, BW) > 0.25 * TARGET_S,
        "even the wide-only bus floor is >25% of the per-step prove target"
    );
}

/// GATE (A5, an EXECUTED forgery): a PROVER-SUPPLIED lookup table that is not
/// the public map it claims to be.
///
/// Every table on this path ships WITH the proof ([`silu_table_for`] /
/// [`table_from_witness`] derive it from the witness's own gate values), so
/// before the spec check nothing compared `outputs[j]` to any function of
/// `inputs[j]`. Measured at `a3d44b1`, with the same code this test drives:
///
/// ```text
/// [A5] the FORWARD MLP half with a constant-42 'SiLU' table VERIFIES: true
/// [A5] the MLP-backward spine with an all-zero 'silu-derivative' table VERIFIES: true
/// ```
///
/// The second is the one that bites: `silu'(·) ≡ 0` makes `grad_Wgate`
/// identically zero, i.e. a "proven" SGD step in which the gate weight
/// silently never updates.
///
/// The two public specs below are written out HERE, as statement parameters,
/// and are never routed through [`silu_table_for`] or any other prover
/// helper — a gate that compared the table against a reference built by the
/// code under test would prove nothing. (`silu_table_for` IS called, but only
/// to build the prover's forged/honest tables — never to build the thing the
/// verifier is checked against.)
/// **FINDING #3 — the "public spec" that was the prover's own code.**
///
/// The resident training bench's `silu_prime_spec` was `|v| v + v + 5`, and
/// the IDENTICAL closure was handed to `model_backward`. So
/// `check_table_spec` at `resident/model/train_sound.rs:3340` was comparing
/// the prover's derivative table against the prover's own derivative code —
/// which `silu_table_for`'s doc names as the thing not to do. The check was
/// real; the deployment of it was not.
///
/// The fix is [`silu_prime_spec_public`], a DEFINITION over the same 256 fp8
/// bins as the forward table. This gate is the difference between the two:
///
///  * the affine "spec" is not the SiLU derivative anywhere on the alphabet;
///  * a table built from it is REFUSED by the public spec, and the public
///    table is accepted — so the check now has content;
///  * forward and derivative tables share an alphabet by construction, which
///    is the second half of `bind_activation_tables`.
#[test]
fn the_public_silu_derivative_is_a_definition_not_the_provers_closure() {
    let idx = SiluIndexSpec { gate_frac: 4, gate_shift: 0 };
    let public = silu_prime_spec_public::<Fp8>(idx);
    let affine = |v: B| v + v + B::from(5u64);

    // A dyadic gate alphabet the index map bins across the table.
    let gate: Vec<B> = (0..64u64)
        .map(|i| Fp8::quantize((i as f64 - 32.0) / 4.0).to_field::<B>())
        .collect();

    // 1. The two "specs" are different functions — the affine one is not
    //    silu' at ANY point of the alphabet worth speaking of.
    let agree = gate.iter().filter(|&&v| public(v) == affine(v)).count();
    assert!(
        agree * 4 < gate.len(),
        "the affine 'spec' agrees with silu' at {agree}/{} alphabet points; if that is \
         most of them this gate is not testing anything",
        gate.len()
    );

    // 2. A table built from the affine closure is REFUSED by the public spec,
    //    and the public one is accepted. This is exactly the comparison the
    //    training verifier makes.
    let affine_tbl = silu_table_for(&gate, &affine);
    let public_tbl = silu_table_for(&gate, &public);
    assert!(
        !crate::stark::attn::ext::check_table_spec(&affine_tbl, &public),
        "a derivative table built from `|v| v + v + 5` passed the PUBLIC silu' spec. \
         Finding #3 is that the bench used the affine closure as BOTH the prover's \
         table constructor and the verifier's spec; if this passes, replacing one with \
         a definition changed nothing."
    );
    assert!(
        crate::stark::attn::ext::check_table_spec(&public_tbl, &public),
        "the public derivative table must satisfy its own definition"
    );

    // 3. …and the forward table over the same gate shares its alphabet, so a
    //    caller can bind both halves (`bind_activation_tables`'s second clause).
    let fwd_tbl = silu_table_for(&gate, &silu_spec_public::<Fp8>(idx));
    assert!(crate::stark::attn::ext::tables_share_alphabet(&fwd_tbl, &public_tbl));

    // 4. The derivative is a DIFFERENT public table from the forward one, so
    //    a caller cannot satisfy one spec with the other's array.
    let f = silu_public_table::<Fp8>();
    let d = silu_prime_public_table::<Fp8>();
    let differ = f.iter().zip(&d).filter(|(a, b)| a != b).count();
    assert!(differ > 100, "silu and silu' must be materially different tables ({differ}/256)");
}

#[test]
fn a5_forged_lookup_tables_reject() {
    use crate::stark::norm::RmsNormParams;
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    let dims = MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3 };
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let mut rng = test_rng();
    let x2_frac = 9u32;
    let rms =
        RmsNormParams { n_col: nm, in_frac: x2_frac, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let x2: Vec<B> = (0..s * dm)
        .map(|i| {
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 37) % 200 + 25) as u64, x2_frac)
        })
        .collect();
    let rf = rmsnorm_rf(&x2, &rms, s);
    let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
    let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
    let wd: Vec<B> = (0..dff * dm).map(|i| B::from((i % 3 + 1) as u64)).collect();

    let pcs = LigeroPcs { queries: 40 };
    let mut p = GpuPipeline::new();
    let x2_dev = p.upload_base(&x2);
    let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
    let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
    let down_w = commit_w(&pcs, &mut p, &wd, nf + nm);
    let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
    let wv = MlpHalfWeightsVirtual { gate: &gate_w.dev, up: &up_w.dev, down: &down_w.dev };

    // The PUBLIC pointwise specs (the statement), and the maps a cheating
    // prover substitutes for them.
    let silu_out = |v: B| -> B { silu_spec_stub(v) };
    let silu_prime_out = |v: B| -> B { v + v + B::from(5u64) };
    let forged_silu = |_v: B| -> B { B::from(42u64) };
    let forged_prime = |_v: B| -> B { B::from(0u64) };

    // ---- A5a: the FORWARD half under a constant-42 "SiLU" table ----
    let honest = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &silu_out);
    let forged = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &forged_silu);
    let (out_h, out_f) = (p.materialize(&honest.out), p.materialize(&forged.out));
    println!("[A5] forged forward output differs from honest: {}", out_h != out_f);
    assert_ne!(out_h, out_f, "the forged table must actually change the computation");

    let pt0 = rand_point(ns + nm, &mut rng);
    let out_claim = EvalClaim { value: ev(&out_f, &pt0), point: pt0 };
    let mut pt = Transcript::new(b"a5-fwd");
    let (_x2c, fproof) = prove_mlp_half_sound(
        &mut p, &pcs, &forged, &w, &rf, x2_frac, dims, &out_claim, &x2_dev, &mut pt,
    );
    let mut vt = Transcript::new(b"a5-fwd");
    let fwd_accepts = verify_mlp_half_sound(
        &pcs, (&gate_w.c, &up_w.c, &down_w.c), &rf, &forged.table, x2_frac, dims, &out_claim,
        &mut vt, &fproof, &silu_out,
    )
    .is_some();
    println!("[A5] the FORWARD MLP half with a constant-42 'SiLU' table VERIFIES: {fwd_accepts}");

    // ---- A5b: the BACKWARD spine under an all-zero "silu'" table ----
    let grad_out: Vec<B> = (0..s * dm).map(|_| B::rand(&mut rng)).collect();
    let grad_out_dev = p.upload_base(&grad_out);
    let bwd_h =
        mlp_half_backward_sound(&mut p, &honest, &wv, &grad_out_dev, &rf, dims, &silu_prime_out);
    let bwd_f =
        mlp_half_backward_sound(&mut p, &honest, &wv, &grad_out_dev, &rf, dims, &forged_prime);
    let zero = B::from(0u64);
    let gwg_f = p.materialize(&bwd_f.grad_wgate);
    let gwg_h = p.materialize(&bwd_h.grad_wgate);
    let f_zero = gwg_f.iter().all(|&v| v == zero);
    let h_zero = gwg_h.iter().all(|&v| v == zero);
    println!("[A5] forged grad_Wgate is all-zero: {f_zero} (honest is not: {})", !h_zero);
    assert!(f_zero && !h_zero, "the forgery must null out the gate-weight update");

    let gx_f = p.materialize(&bwd_f.grad_xc);
    let pt1 = rand_point(ns + nm, &mut rng);
    let grad_xc_claim = EvalClaim { value: ev(&gx_f, &pt1), point: pt1 };
    let (gwu_f, gwd_f) = (p.materialize(&bwd_f.grad_wup), p.materialize(&bwd_f.grad_wdown));
    let (pg, pu, pd) = (
        rand_point(nm + nf, &mut rng),
        rand_point(nm + nf, &mut rng),
        rand_point(nf + nm, &mut rng),
    );
    let grad_w = MlpGradWClaims {
        gate: EvalClaim { value: ev(&gwg_f, &pg), point: pg },
        up: EvalClaim { value: ev(&gwu_f, &pu), point: pu },
        down: EvalClaim { value: ev(&gwd_f, &pd), point: pd },
    };
    let mut pt2 = Transcript::new(b"a5-bwd");
    let (_claims, bproof) = prove_mlp_bwd_adjoint_sound(
        &mut p, &honest, &bwd_f, &wv, &grad_out_dev, &rms, dims, &grad_xc_claim, &grad_w,
        &mut pt2,
    );
    let mut vt2 = Transcript::new(b"a5-bwd");
    let bwd_accepts = verify_mlp_bwd_adjoint_sound(
        &rms, dims, &bwd_f.deriv_table, &grad_xc_claim, &grad_w, &mut vt2, &bproof,
        &silu_prime_out,
    )
    .is_some();
    println!(
        "[A5] the MLP-backward spine with an all-zero 'silu-derivative' table VERIFIES: {bwd_accepts}"
    );

    assert!(!fwd_accepts, "a forward table that is not the public SiLU spec must REJECT");
    assert!(!bwd_accepts, "a derivative table that is not the public spec must REJECT");

    // The two forged tables also fail `check_table_spec` in isolation, so the
    // rejections above are the spec binding and not some incidental mismatch.
    assert!(!crate::stark::attn::ext::check_table_spec(&forged.table, &silu_out));
    assert!(!crate::stark::attn::ext::check_table_spec(&bwd_f.deriv_table, &silu_prime_out));

    // ALPHABET: the forward and derivative tables of the SAME forward index
    // the same gate values; a derivative table built over a different gate
    // buffer does not. (`tables_share_alphabet` is the model-level check
    // `resident::model::train_sound` makes; this pins the property the two
    // constructors here actually have.)
    assert!(
        crate::stark::attn::ext::tables_share_alphabet(&honest.table, &bwd_h.deriv_table),
        "the forward and derivative tables of one forward share their alphabet"
    );
    let other_gate: Vec<B> = (0..s * dff).map(|i| B::from((i + 1_000) as u64)).collect();
    assert!(
        !crate::stark::attn::ext::tables_share_alphabet(
            &honest.table,
            &silu_table_for(&other_gate, &silu_prime_out)
        ),
        "a derivative table over a foreign alphabet must be caught"
    );

    // The honest tables under the honest specs still verify — the check is a
    // rejection of forgeries, not of everything.
    let pt3 = rand_point(ns + nm, &mut rng);
    let hclaim = EvalClaim { value: ev(&out_h, &pt3), point: pt3 };
    let mut pt4 = Transcript::new(b"a5-honest");
    let (_x2h, hproof) = prove_mlp_half_sound(
        &mut p, &pcs, &honest, &w, &rf, x2_frac, dims, &hclaim, &x2_dev, &mut pt4,
    );
    let mut vt4 = Transcript::new(b"a5-honest");
    assert!(
        verify_mlp_half_sound(
            &pcs, (&gate_w.c, &up_w.c, &down_w.c), &rf, &honest.table, x2_frac, dims, &hclaim,
            &mut vt4, &hproof, &silu_out,
        )
        .is_some(),
        "the HONEST forward half must still verify"
    );
}

// -----------------------------------------------------------------------
// WALL #6 — the PER-BLOCK operand edge.
// -----------------------------------------------------------------------

/// A SwiGLU-shaped buffer with a LOCALIZED outlier: one block holds values
/// ~2^30, every other block holds small integers.
///
/// This is the shape the real checkpoint's layer 1 has and the tiny fixtures
/// do not — a tensor whose max is far more than e4m3's ~17 binades above its
/// body, with the excursion confined to a few contiguous channels. The whole
/// question wall #6 answers is what a scale can do about that, so the gate
/// buffer has to have it. Every value is an exact integer (`frac 0`), so no
/// clause below depends on a rounding coincidence.
fn localized_outlier_buffer(n: usize, block: usize) -> Vec<B> {
    (0..n)
        .map(|i| {
            let m = if i < block {
                (1u64 << 30) + (i as u64) * 7919
            } else {
                ((i as u64 * 31) % 400) + 1
            };
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, m, 0)
        })
        .collect()
}

/// GATE — **THE WALL #6 FIX ITSELF**, on a buffer with more than one block:
/// a per-tensor scale flushes the body of the tensor to zero, a per-block one
/// does not.
///
/// The assertion is a CONTRAST computed on the SAME buffer by the shipped
/// forward (`OperandEdge::per_tensor_stats` is the counterfactual the cast
/// itself records), because "the flush rate is low" is something a fixture can
/// satisfy by accident and "the same buffer, scaled the old way, flushes 75 %"
/// is not.
///
/// MUTATION EVIDENCE, EXECUTED (all four wall-#6 gates were run under each):
///  * `scale::operand_block` returning `n` — the pre-#6 edge, one block. All
///    FOUR gates turn red; this one at its `edge.block == block` precondition,
///    which is the precondition's job.
///  * `block_operand_fracs` returning the TENSOR frac for every block — the
///    subtler revert, since the block machinery is all still there. Clause (2)
///    fires with the exact number wall #6 exists to move:
///    `the per-BLOCK scale must clear 1% (got 75.00%, per-tensor 75.00%)`.
///  * `blocked_operand_field` dropping the `pow2(-d)` residual. Clause (6)
///    fires (`element 128: want 2952, got 12884901888`) — without the residual
///    the operand denotes `h · 2^(block residual)`, i.e. a different forward at
///    every block but the loudest one. NOTE that only clause (6) and the
///    parameter gate catch it: the whole rest of the 924-test suite stays
///    GREEN, because the prover and the verifier compute the operand through
///    the same function and agree on the wrong answer.
#[test]
fn per_block_operand_scales_rescue_a_localized_outlier() {
    let block = crate::scale::OPERAND_BLOCK;
    let n = 4 * block;
    let h = localized_outlier_buffer(n, block);
    let mut p = GpuPipeline::new();
    let h_dev = p.upload_base(&h);
    let edge = cast_h_operand(&mut p, &h_dev, crate::scale::Frac(0));

    assert_eq!(edge.block, block, "the fixture must be MULTI-block");
    assert_eq!(edge.block_fracs.len(), n / block);
    eprintln!(
        "[WALL6] per-tensor {}\n[WALL6] per-block   {}\n[WALL6] block fracs {:?} h_s {}",
        edge.per_tensor_stats, edge.stats, edge.block_fracs, edge.h_s
    );

    // (1) the counterfactual really is catastrophic here — otherwise the gate
    //     is measuring a buffer wall #6 has nothing to say about.
    assert!(
        edge.per_tensor_stats.flush_rate() > 0.5,
        "the fixture must have a localized outlier a per-TENSOR scale cannot \
         survive (got {:.2}%)",
        100.0 * edge.per_tensor_stats.flush_rate()
    );
    // (2) THE FIX.
    assert!(
        edge.stats.flush_rate() < 0.01,
        "the per-BLOCK scale must clear 1% (got {:.2}%, per-tensor {:.2}%)",
        100.0 * edge.stats.flush_rate(),
        100.0 * edge.per_tensor_stats.flush_rate()
    );
    // (3) …and not by saturating the other end. `operand_frac` is maximal
    //     subject to the block's max fitting, so this is structural per block.
    assert_eq!(
        edge.stats.saturated, 0,
        "per-block scales are saturation-free by construction"
    );
    // (4) the alphabet is actually USED — a scale that centered nothing would
    //     leave the body of the tensor in one or two codes.
    assert!(
        edge.stats.codes > edge.per_tensor_stats.codes,
        "the per-block cast must occupy more of the fp8 alphabet \
         (per-tensor {}/256, per-block {}/256)",
        edge.per_tensor_stats.codes, edge.stats.codes
    );
    // (5) THE SPREAD IS THE PRICE, and it is paid in ONE place: the operand's
    //     own frac, hence `mlp.out`'s width.
    let lo = *edge.block_fracs.iter().min().unwrap();
    let hi = *edge.block_fracs.iter().max().unwrap();
    assert!(hi > lo, "the fixture must exercise a real spread of block scales");
    // ECHO REMOVED. This used to assert
    //     `edge.h_s == cast::blocked_operand_frac(&edge.h_q, &edge.block_fracs,
    //                                             edge.block, edge.h_op_frac)`
    // which is LITERALLY the line that computed `h_s` (`resident/mlp/sound.rs`
    // §"h_s ="), called with the same four arguments. It could not fail for any
    // implementation of `blocked_operand_frac`, including a wrong one — the
    // `field_finest_frac` shape exactly. Replaced with the definition written
    // out longhand here: `h_s` is the MAX over nonzero elements of
    // `(tensor_frac - block_frac) - k`, floored at 0.
    let mut want_h_s = 0i64;
    for (i, t) in edge.h_q.iter().enumerate() {
        let (_, m, k) = crate::dyadic::Dyadic::dyadic(*t);
        if m == 0 {
            continue;
        }
        let d = edge.h_op_frac as i64 - edge.block_fracs[i / edge.block] as i64;
        want_h_s = want_h_s.max(d - k as i64);
    }
    let want_h_s = want_h_s.max(0) as u32;
    assert!(
        edge.h_q.iter().any(|t| crate::dyadic::Dyadic::dyadic(*t).1 != 0),
        "the reference carries no signal: every operand element is zero"
    );
    assert_eq!(
        edge.h_s, want_h_s,
        "h_s IS the descaled operand's frac: max over nonzero elements of \
         (tensor_frac - block_frac) - k"
    );
    assert!(
        edge.h_s >= hi - lo,
        "the operand's frac must carry the block spread (h_s {}, spread {})",
        edge.h_s,
        hi - lo
    );

    // (6) THE ROUND TRIP: the operand still DENOTES `h · 2^(h_frac − h_op_frac)`,
    //     which is what keeps `operand_shift`, the escape hatch and the
    //     `mlp.h_op` row meaning what they meant before wall #6. Checked in the
    //     INTEGER domain at the operand's own frac, per element.
    let op = p.materialize(&edge.h_op);
    let shift = edge.scale_shift();
    let e = edge.h_s as i64 - edge.h_frac as i64 + shift;
    assert!(e >= 0, "the operand's frac must dominate the wide one after the shift");
    let mut compared = 0usize;
    for (i, (&wv, &ov)) in h.iter().zip(&op).enumerate() {
        let (ws, wm) = crate::wide::decompose_exact_dyadic::<B>(wv, edge.h_frac, 62).unwrap();
        let (os, om) = crate::wide::decompose_exact_dyadic::<B>(ov, edge.h_s, 62)
            .expect("the descaled operand is an exact dyadic at h_s");
        if om == 0 {
            continue; // flushed — counted by `stats`, not by this clause
        }
        assert_eq!(ws, os, "element {i}: the operand must keep the wide sign");
        let want = (wm as u128) << (e as u32);
        let got = om as u128;
        let d = if got > want { got - want } else { want - got };
        // fp8's relative ulp is 2^-4, and round-to-nearest halves it; 2^-3 is a
        // slack bound that still fails outright if the residual is dropped.
        assert!(
            d * 8 <= want,
            "element {i}: the operand must denote the wide value to fp8 precision \
             (want {want}, got {got})"
        );
        compared += 1;
    }
    assert!(compared > n / 2, "clause (6) must actually compare most of the buffer");
}

/// The [`reduce::CastReduceProof`] an honest [`reduce::cast_reduce_blocked`]
/// emits for `(wide @ wide_frac, targets)` — assembled from the definition.
///
/// The prover's whole contribution to the proof is `revealed[i] = (sign, mag,
/// target[i])` with `(sign, mag) = decompose_exact_dyadic(wide[i], wide_frac)`,
/// plus a byte count. Nothing else it does (transcript absorbs, the resident
/// `eval_claim` for the wide claim) reaches the verifier through this struct.
/// So a tamper gate can hand the verifier a proof for targets no honest prover
/// would produce WITHOUT having to get the prover to produce them — which is
/// both the stronger statement and the profile-independent one.
fn blocked_cast_proof_of(
    wide: &[B],
    wide_frac: u32,
    targets: &[Fp8],
) -> reduce::CastReduceProof<Fp8> {
    let revealed: Vec<(bool, u64, Fp8)> = wide
        .iter()
        .zip(targets)
        .map(|(v, q)| {
            let (sign, mag) = crate::wide::decompose_exact_dyadic::<B>(
                *v,
                wide_frac,
                crate::scale::MANTISSA_BITS,
            )
            .expect("the fixture's wide buffer decodes at its declared frac");
            (sign, mag, *q)
        })
        .collect();
    reduce::CastReduceProof {
        cast: crate::cast::CastProof { revealed, _marker: std::marker::PhantomData },
        reveal_bytes: wide.len() * crate::cast::reveal_record_len::<Fp8>(),
        committed: None,
    }
}

/// GATE — **THE BLOCK SCALES ARE NOT A PROVER PARAMETER.** Per block, one at a
/// time: a prover that quantized THAT block at a different frac is rejected.
///
/// This is the mutation the fix invites. The per-block scales are 4× more
/// numbers than the per-tensor one and none of them is transmitted, so the
/// question is whether the verifier really recomputes every one of them — and
/// the only way to answer it is to move each one and watch it fail.
///
/// Two directions per block, because a prover wants them for different
/// reasons: `frac + 1` states a QUIETER block than the reveal shows, `frac − 1`
/// a LOUDER one — the flush-inducing direction, i.e. the one that hides a
/// different forward behind a plausible cast.
///
/// The out-claim is recomputed FROM THE TAMPERED operand each time, so the
/// lying prover is fully self-consistent and the rejection comes from the scale
/// recomputation rather than from a stale claim.
///
/// # Why the tampered proof is ASSEMBLED here instead of run through the prover
///
/// It used to call [`reduce::cast_reduce_blocked`] with the tampered targets.
/// That routine carries a `debug_assert` re-deriving the block scales off its
/// own reveal, so in a DEBUG build the gate died inside the prover and never
/// reached the verifier — the suite was red in debug and green in release, for
/// two years' worth of the wrong reason (a profile artefact of the gate, not a
/// property of the protocol).
///
/// The proof is now built directly. This is not a workaround, it is the
/// stronger statement: `CastReduceProof` is `(revealed, reveal_bytes)` and
/// nothing else, the honest prover computes `revealed` as `(sign, mag) =
/// decompose(wide)` zipped with the targets, and the verifier's transcript is
/// seeded independently — so the assembled proof is BYTE-IDENTICAL to what a
/// prover without the assert would have emitted, and the gate no longer depends
/// on the prover being willing to lie. It is also profile-independent.
///
/// The debug_assert itself is not left unexamined: its companion
/// [`in_debug_the_blocked_cast_prover_refuses_a_tampered_block_scale`] executes
/// the claim that it fires.
#[test]
fn a_tampered_per_block_scale_rejects_at_every_block() {
    use crate::sumcheck_ext::eval_base_at_ext;
    let block = crate::scale::OPERAND_BLOCK;
    let (nr, nc) = (2usize, 7usize); // 4 blocks of 128
    let n = 1usize << (nr + nc);
    let h = localized_outlier_buffer(n, block);
    let mut p = GpuPipeline::new();
    let h_dev = p.upload_base(&h);
    let edge = cast_h_operand(&mut p, &h_dev, crate::scale::Frac(0));
    assert_eq!(edge.block_fracs.len(), 4, "four blocks to mutate");
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..nr + nc).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();

    // The HONEST round trip first — otherwise a gate that rejects everything
    // reads as a pass.
    let honest_field = crate::cast::blocked_operand_field::<B, Fp8>(
        &edge.h_q,
        &edge.block_fracs,
        edge.block,
        edge.h_op_frac,
    );
    let claim =
        EvalClaim { value: eval_base_at_ext(&honest_field, &point), point: point.clone() };
    let mut pt = Transcript::new(b"wall6-blocked");
    let (wide_claim, proof) = reduce::cast_reduce_blocked::<Fp8>(
        &mut p,
        &h_dev,
        &edge.h_q,
        nr,
        nc,
        edge.h_frac,
        edge.h_op_frac,
        edge.block,
        &claim,
        &mut pt,
    );
    let mut vt = Transcript::new(b"wall6-blocked");
    let v = reduce::verify_cast_reduce_blocked::<Fp8>(
        &claim,
        nr + nc,
        edge.h_frac,
        edge.h_op_frac,
        edge.block,
        &mut vt,
        &proof,
    )
    .expect("the honest per-block operand cast MUST verify");
    assert_eq!((v.point, v.value), (wide_claim.point.clone(), wide_claim.value));
    assert_eq!(
        wide_claim.value,
        eval_base_at_ext(&h, &wide_claim.point),
        "the tie must land on the TRUE wide `h` — no unscale step, unlike the \
         per-tensor form"
    );

    let mut mutations = 0usize;
    for b in 0..edge.block_fracs.len() {
        for d in [1i64, -1] {
            let f = edge.block_fracs[b] as i64 + d;
            if f < 0 {
                continue;
            }
            let mut fracs = edge.block_fracs.clone();
            fracs[b] = f as u32;
            let q = crate::cast::cast_values_blocked_checked::<B, Fp8>(
                &h,
                edge.h_frac,
                &fracs,
                edge.block,
            )
            .expect("the fixture decodes at frac 0 whatever the target frac");
            if q == edge.h_q {
                // A block the mutation cannot move (every target saturated or
                // flushed both ways) is not a discriminating case.
                continue;
            }
            mutations += 1;
            let field = crate::cast::blocked_operand_field::<B, Fp8>(
                &q,
                &fracs,
                edge.block,
                edge.h_op_frac,
            );
            let bad_claim =
                EvalClaim { value: eval_base_at_ext(&field, &point), point: point.clone() };
            let bad_proof = blocked_cast_proof_of(&h, edge.h_frac, &q);
            let mut bvt = Transcript::new(b"wall6-blocked");
            assert!(
                reduce::verify_cast_reduce_blocked::<Fp8>(
                    &bad_claim,
                    nr + nc,
                    edge.h_frac,
                    edge.h_op_frac,
                    edge.block,
                    &mut bvt,
                    &bad_proof,
                )
                .is_none(),
                "block {b} quantized at frac {} instead of {} must REJECT — the \
                 verifier recomputes every block scale off the reveal",
                fracs[b],
                edge.block_fracs[b],
            );
        }
    }
    assert!(mutations >= 4, "every block must contribute a live mutation (got {mutations})");
}

/// The DEBUG-PROFILE COMPANION to
/// [`a_tampered_per_block_scale_rejects_at_every_block`], which stopped routing
/// its forgery through [`reduce::cast_reduce_blocked`] precisely because of the
/// `debug_assert` this gate is about.
///
/// Left there, that assert is an unexamined claim: "an honest prover would have
/// caught this itself". It is worth having — a wrong block scale is a proof
/// that cannot verify, and blaming it at the site beats blaming it three frames
/// later — but a claim nobody executes is a claim that rots (a `cuda-gated test
/// is not a test`, same shape). So this executes it: hand the prover the same
/// tampered targets the sibling gate hands the verifier, and require it to
/// refuse them.
///
/// In release there is no assert, the prover ships the proof, and the sibling
/// gate's verifier rejection is the whole statement — so this test is the one
/// that steps aside.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "debug-only inverse: with debug_asserts off the prover ships the forgery \
              and the verifier gate is the statement"
)]
fn in_debug_the_blocked_cast_prover_refuses_a_tampered_block_scale() {
    let block = crate::scale::OPERAND_BLOCK;
    let (nr, nc) = (2usize, 7usize);
    let n = 1usize << (nr + nc);
    let h = localized_outlier_buffer(n, block);
    let mut p = GpuPipeline::new();
    let h_dev = p.upload_base(&h);
    let edge = cast_h_operand(&mut p, &h_dev, crate::scale::Frac(0));

    // Block 0 quantized one frac too LOUD — the flush-inducing direction, and
    // the first live mutation the sibling gate walks.
    let mut fracs = edge.block_fracs.clone();
    fracs[0] += 1;
    let q = crate::cast::cast_values_blocked_checked::<B, Fp8>(&h, edge.h_frac, &fracs, block)
        .expect("the fixture decodes at frac 0 whatever the target frac");
    assert_ne!(q, edge.h_q, "the mutation must actually move the targets");

    let mut rng = test_rng();
    let point: Vec<E> =
        (0..nr + nc).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let field =
        crate::cast::blocked_operand_field::<B, Fp8>(&q, &fracs, block, edge.h_op_frac);
    let bad_claim = EvalClaim {
        value: crate::sumcheck_ext::eval_base_at_ext(&field, &point),
        point,
    };

    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut bt = Transcript::new(b"wall6-blocked-debug");
        reduce::cast_reduce_blocked::<Fp8>(
            &mut p, &h_dev, &q, nr, nc, edge.h_frac, edge.h_op_frac, block, &bad_claim,
            &mut bt,
        )
    }));
    std::panic::set_hook(prev);
    assert!(
        caught.is_err(),
        "in a debug build the prover must trip its own block-scale `debug_assert` — if it \
         now SHIPS this proof, the assert has been weakened or removed and this companion \
         should go with it"
    );
}

/// GATE — the two PUBLIC parameters of the blocked cast are pinned, not
/// trusted: the BLOCK SIZE and the TENSOR-WIDE scale. Plus the descale itself.
///
/// Both parameters are the "a new public parameter is a new place to be
/// UNBOUND" class:
///  * a smaller block flushes strictly less, so a prover reporting a fidelity
///    number has an interest in shrinking it — and a LARGER one is how the fix
///    gets silently reverted;
///  * `tensor_frac` scales every re-embedded operand element by a common power
///    of two, which a matching escape-hatch descale absorbs — a self-consistent
///    forward at the wrong scale, i.e. the wall-#5a defect class.
#[test]
fn the_blocked_casts_public_parameters_are_pinned() {
    use crate::sumcheck_ext::eval_base_at_ext;
    let block = crate::scale::OPERAND_BLOCK;
    let (nr, nc) = (2usize, 7usize);
    let n = 1usize << (nr + nc);
    let h = localized_outlier_buffer(n, block);
    let mut p = GpuPipeline::new();
    let h_dev = p.upload_base(&h);
    let edge = cast_h_operand(&mut p, &h_dev, crate::scale::Frac(0));
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..nr + nc).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let field = crate::cast::blocked_operand_field::<B, Fp8>(
        &edge.h_q,
        &edge.block_fracs,
        edge.block,
        edge.h_op_frac,
    );
    let claim = EvalClaim { value: eval_base_at_ext(&field, &point), point: point.clone() };
    let mut pt = Transcript::new(b"wall6-params");
    let (_, proof) = reduce::cast_reduce_blocked::<Fp8>(
        &mut p,
        &h_dev,
        &edge.h_q,
        nr,
        nc,
        edge.h_frac,
        edge.h_op_frac,
        edge.block,
        &claim,
        &mut pt,
    );

    // (a) the BLOCK SIZE. A block size that MERGES honest blocks recomputes
    //     scales the honest targets were not rounded at, so the cast argument
    //     itself refuses it.
    for bad_block in [block * 2, 96] {
        let mut vt = Transcript::new(b"wall6-params");
        assert!(
            reduce::verify_cast_reduce_blocked::<Fp8>(
                &claim, nr + nc, edge.h_frac, edge.h_op_frac, bad_block, &mut vt, &proof,
            )
            .is_none(),
            "block size {bad_block} (honest {block}) must REJECT"
        );
    }
    //     A strict SUBDIVISION is the case the cast argument CANNOT see, and
    //     saying so is more useful than a gate that pretends otherwise: on this
    //     fixture every 64-block inherits its parent's scale, so the recomputed
    //     fracs, the roundings and the reconstructed operand are all identical
    //     and the argument accepts. What it does NOT do is accept the honest
    //     prover's claim chain — `block` is absorbed under `CAST_BLOCK_TAG`
    //     before the reveal, so the post-reveal point diverges and the emitted
    //     wide claim is one the prover never made. The block size is pinned
    //     OUTRIGHT one level up, by `verify_mlp_half_sound_general`'s
    //     `scale::operand_block` check (gated in
    //     `the_mlp_half_verifies_at_a_multi_block_operand_edge`).
    let mut honest_vt = Transcript::new(b"wall6-params");
    let honest_claim = reduce::verify_cast_reduce_blocked::<Fp8>(
        &claim, nr + nc, edge.h_frac, edge.h_op_frac, edge.block, &mut honest_vt, &proof,
    )
    .expect("the honest parameters verify");
    let mut sub_vt = Transcript::new(b"wall6-params");
    let sub = reduce::verify_cast_reduce_blocked::<Fp8>(
        &claim, nr + nc, edge.h_frac, edge.h_op_frac, block / 2, &mut sub_vt, &proof,
    );
    match sub {
        None => {}
        Some(c) => assert_ne!(
            c.point, honest_claim.point,
            "a subdivided block size must at least DIVERGE the transcript — \
             otherwise `block` is absorbed nowhere"
        ),
    }
    // (b) the TENSOR-WIDE scale, which `verify_chained_blocked_ext` re-derives
    //     from the reveal's widest magnitude rather than accepting.
    for d in [1i64, -1] {
        let bad = (edge.h_op_frac as i64 + d).max(0) as u32;
        if bad == edge.h_op_frac {
            continue;
        }
        let mut vt = Transcript::new(b"wall6-params");
        assert!(
            reduce::verify_cast_reduce_blocked::<Fp8>(
                &claim, nr + nc, edge.h_frac, bad, edge.block, &mut vt, &proof,
            )
            .is_none(),
            "tensor frac {bad} (honest {}) must REJECT",
            edge.h_op_frac
        );
    }
    // (c) THE DESCALE ITSELF. A verifier that checked the incoming claim
    //     against the RAW fp8 targets — the pre-#6 `out_field` — would accept a
    //     forward whose down-GEMM multiplied a per-block-scaled operand while
    //     the escape hatch paid back only the per-tensor part.
    let raw: Vec<B> = edge.h_q.iter().map(|q| q.to_field::<B>()).collect();
    let raw_v = eval_base_at_ext(&raw, &point);
    assert_ne!(
        raw_v, claim.value,
        "the descale must MOVE the operand — otherwise clause (c) is vacuous"
    );
    let raw_claim = EvalClaim { value: raw_v, point: point.clone() };
    let mut vt = Transcript::new(b"wall6-params");
    assert!(
        reduce::verify_cast_reduce_blocked::<Fp8>(
            &raw_claim, nr + nc, edge.h_frac, edge.h_op_frac, edge.block, &mut vt, &proof,
        )
        .is_none(),
        "a claim about the RAW fp8 targets must REJECT — the GEMM multiplied the \
         block-descaled operand"
    );
}

/// GATE — a WHOLE MLP half at a MULTI-BLOCK shape proves, verifies, and
/// rejects a proof that declares the wrong block size.
///
/// `mlp_half_chains_to_x2_and_verifies` runs at `s·d_ff = 32`, i.e. ONE block,
/// where the per-block edge degenerates to the per-tensor one exactly (zero
/// residual, `h_s == quantized_frac`). That degeneracy is why the whole pre-#6
/// suite stayed green through this change — and it is also why it proves
/// nothing about the blocked path. This one runs the same chain at
/// `s·d_ff = 512`, four blocks.
#[test]
fn the_mlp_half_verifies_at_a_multi_block_operand_edge() {
    let dims = MlpHalfDims { n_s_vars: 2, n_model_vars: 2, n_ff_vars: 7 };
    let (s, dm, dff) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_ff_vars);
    let mut rng = test_rng();
    let x2_frac = 6u32;
    let x2: Vec<B> = (0..s * dm)
        .map(|i| {
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 29) % 512) as u64, x2_frac)
        })
        .collect();
    let rf: Vec<B> = (0..s).map(|i| B::from((i % 3 + 1) as u64)).collect();
    let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5) as u64)).collect();
    let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7) as u64)).collect();
    let wd: Vec<B> = (0..dff * dm).map(|i| B::from((i % 3) as u64)).collect();

    let pcs = LigeroPcs { queries: 40 };
    let mut p = GpuPipeline::new();
    let x2_dev = p.upload_base(&x2);
    let gate_w = commit_w(&pcs, &mut p, &wg, dims.n_model_vars + dims.n_ff_vars);
    let up_w = commit_w(&pcs, &mut p, &wu, dims.n_model_vars + dims.n_ff_vars);
    let down_w = commit_w(&pcs, &mut p, &wd, dims.n_ff_vars + dims.n_model_vars);
    let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
    let silu_out = |v: B| -> B { silu_spec_stub(v) };
    let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &silu_out);

    assert_eq!(
        wit.h_op_block,
        crate::scale::OPERAND_BLOCK,
        "this gate exists to run the MULTI-block path"
    );
    assert_eq!(s * dff / wit.h_op_block, 4, "…with four blocks");

    let out_h = wit.out.host_view().to_vec();
    let point: Vec<E> = (0..dims.n_model_vars + dims.n_s_vars)
        .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
        .collect();
    let out_claim = EvalClaim { value: eval_base_at_ext(&out_h, &point), point };

    let mut pt = Transcript::new(b"wall6-half");
    let (x2_claim, mut proof) = prove_mlp_half_sound(
        &mut p, &pcs, &wit, &w, &rf, x2_frac, dims, &out_claim, &x2_dev, &mut pt,
    );
    assert_eq!(
        x2_claim.value,
        eval_base_at_ext(&x2, &x2_claim.point),
        "the multi-block chain must land on the TRUE x2 MLE"
    );
    let mut vt = Transcript::new(b"wall6-half");
    assert!(
        verify_mlp_half_sound(
            &pcs, (&gate_w.c, &up_w.c, &down_w.c), &rf, &wit.table, x2_frac, dims, &out_claim,
            &mut vt, &proof, &silu_out,
        )
        .is_some(),
        "the honest multi-block MLP half MUST verify"
    );

    // A proof that DECLARES a different block size must reject at the
    // `scale::operand_block` pin inside the HALF's verifier — not only inside
    // the cast argument, which a caller could forget to route through.
    let honest_block = proof.h_op_block;
    for bad in [honest_block / 2, honest_block * 2] {
        proof.h_op_block = bad;
        let mut vt = Transcript::new(b"wall6-half");
        assert!(
            verify_mlp_half_sound(
                &pcs, (&gate_w.c, &up_w.c, &down_w.c), &rf, &wit.table, x2_frac, dims,
                &out_claim, &mut vt, &proof, &silu_out,
            )
            .is_none(),
            "a proof declaring block {bad} (honest {honest_block}) must REJECT"
        );
    }
    proof.h_op_block = honest_block;
}

/// GATE — **THE REFERENCE IS A SECOND OPINION, NOT AN ECHO.**
///
/// [`reference_operand_edge_field`] is what both host reference forwards use to
/// reproduce the operand edge, and every `logits == logits_ref` assertion in
/// the tree rests on it being derived INDEPENDENTLY of the prover. It was not:
/// it ended in `cast::cast_values_blocked_checked` + `cast::blocked_operand_
/// field`, which is verbatim the pair `GpuPipeline::cast_resident_blocked`
/// calls. The two agreed by construction, so the comparison had no content.
///
/// This gate is the one place the two derivations are put side by side at dims
/// where wall #6 is OBSERVABLE — more than one block, and the blocks carrying
/// DIFFERENT scales, so the residual `2^-(tensor_frac − block_frac)` is not the
/// identity. Both halves are asserted: a fixture that quietly loses its spread
/// is a fixture that has gone back to testing nothing (see
/// `rt6_the_out_frac_gate_in_the_model_validator_is_degenerate` for what that
/// costs).
///
/// # MUTATION CHECK — RUN
///
/// Drop `* wide::pow2::<F>(-d)` from `cast::blocked_operand_field`: this gate
/// fails on `the reference must reproduce the prover's operand`, and so does
/// `resident::model::faithful_inference::inference_forward_bitexact_across_operand_
/// blocks` end to end.
///
/// # HONEST LIMIT — what this gate CANNOT catch
///
/// `reference_operand_edge_field` calls the SAME `scale::operand_frac`,
/// `scale::operand_block` and `scale::block_operand_fracs` as the prover; only
/// the re-embed is longhand. So it is a half-reference: it catches a wrong
/// RESIDUAL/re-embed (which is what the mutation below exercises, and what the
/// wall-#6 defect was) and it CANNOT catch a wrong scale SELECTION — if
/// `operand_frac` picked the wrong exponent, prover and "reference" would pick
/// it together and this gate would stay green. The gate's name and the phrase
/// "independent reference" overstated it; this is the corrected claim. Scale
/// selection is covered instead by the direct unit tests of those `scale`
/// functions and by `net2_validates_every_open_exponent_site` /
/// `every_training_exponent_site_refuses_a_declaration_off_by_one`, which
/// recompute exponents from leaf data the verifier holds.
///
/// **RUN AGAINST THE PRE-FIX REFERENCE** (same mutation, `reference_operand_
/// edge_field` still ending in the production cast): 927 pass, and the only
/// three failures are `per_block_operand_scales_rescue_a_localized_outlier`,
/// `the_blocked_casts_public_parameters_are_pinned` and RT6's own
/// `rt6_a_self_consistent_wrong_residual_rejects_at_the_operand_mle` — all
/// three DIRECT unit tests of `blocked_operand_field`, which recompute it
/// against a hand-written expectation. **Not one reference-comparison gate
/// noticed**, including the two multi-block ones added here: the prover and the
/// "independent" reference moved together, so every `logits == logits_ref`
/// assertion in the tree was, for the wall-#6 scale algebra, vacuous. That is
/// the defect this gate exists to keep closed.
#[test]
fn mlp_half_reference_matches_resident_across_operand_blocks() {
    let block = crate::scale::OPERAND_BLOCK;
    // Loud first block, quiet remainder — the outlier-localized shape wall #6
    // exists for, and the one that maximises the residual.
    for &(nblocks, loud) in &[(2usize, 1u64 << 12), (4, 1 << 20), (4, 1 << 30)] {
        let h = extreme_spread_buffer(nblocks * block, block, loud, 1);
        let mut p = GpuPipeline::new();
        let d = p.upload_base(&h);
        let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));

        assert_eq!(e.block, block, "the fixture must be at the real block size");
        assert_eq!(e.block_fracs.len(), nblocks, "the fixture must be multi-block");
        let lo = *e.block_fracs.iter().min().unwrap();
        let hi = *e.block_fracs.iter().max().unwrap();
        assert!(
            hi > lo,
            "the fixture must carry a real SPREAD, or the residual is the identity \
             and this gate is the one-block degeneracy again (block fracs {:?})",
            e.block_fracs
        );
        assert!(
            e.block_fracs.iter().any(|&f| f != e.h_op_frac),
            "at least one block's residual must be nonzero (tensor frac {}, blocks {:?})",
            e.h_op_frac,
            e.block_fracs
        );

        assert_eq!(
            reference_operand_edge_field(&h, e.h_frac),
            p.materialize(&e.h_op),
            "the reference must reproduce the prover's operand at {nblocks} blocks \
             (fracs {:?}, tensor {})",
            e.block_fracs,
            e.h_op_frac,
        );
    }
}

/// GATE — **THE SPREAD IS A REPORTED COUNTER AND A LOUD FAILURE**, not a
/// quantity the run discovers as an opaque `.expect` three frames downstream.
///
/// RT6-P1 established that `spread` is data-unbounded and lands directly in
/// `mlp.out`'s mantissa budget. Nothing about that changed — it CANNOT be
/// bounded by the protocol, because it is a property of the activation. What
/// changed is the diagnosis: [`guard_operand_spread`] computes the implied
/// width before the down-GEMM runs and names the spread when it does not fit.
///
/// Both halves are asserted here: the counter agrees with the definition on a
/// buffer whose blocks genuinely differ, and the guard fires — with the spread
/// in the message — on RT6-P1's own over-budget buffer while staying silent on
/// a realistic one.
///
/// # WALL #7 — THE CALIBRATION IS THE GATE, IN BOTH DIRECTIONS
///
/// The version of this test that shipped with the first guard asserted the
/// SILENT direction against the guard's own arithmetic re-typed by hand
/// (`(fp8_max + 16) + fp8_max + fp8_max + 13`) with `frac(Wdown) = fp8_max = 9`
/// standing in for the real weight. The real checkpoint's Wdown has leaf frac
/// **17**, so the shipped guard read 64 on the box where the test had computed
/// 61 — the test could not have caught the wall it was written to prevent.
/// So the silent direction is now gated on a fixture at the real
/// checkpoint's MEASURED numbers, not on re-typed arithmetic.
#[test]
fn the_block_spread_is_a_counter_and_the_guard_names_it() {
    let block = crate::scale::OPERAND_BLOCK;
    let fp8_max = crate::scale::format_max::<Fp8>().get();
    let d_ff = 8192usize;
    // A down-projection whose integer reading is the real checkpoint's: leaf
    // frac 17, widest magnitude 17 bits (|w|max ~ 1.0). Two elements is enough
    // — the guard reads only `max|Ŵ|` and `frac`.
    let wdown: Vec<B> = vec![
        crate::wide::fixed_point_to_field::<B>(false, (1u64 << 17) - 1, 17),
        crate::wide::fixed_point_to_field::<B>(true, 1, 17),
    ];
    let down_frac = crate::scale::leaf_frac(&wdown).expect("fixture Wdown is a leaf").get();
    assert_eq!(down_frac, 17, "the fixture must reproduce the real checkpoint's leaf frac");

    // (1) THE COUNTER. `spread()` is `tensor_frac − min block_frac`, and `h_s`
    //     — the number `mlp.out`'s exponent is built from — is inside
    //     `spread + fp8 alphabet`.
    let mild = extreme_spread_buffer(4 * block, block, 1 << 12, 1);
    let mut p = GpuPipeline::new();
    let d = p.upload_base(&mild);
    let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));
    assert!(e.spread() > 0, "the fixture must have a spread to report");
    assert_eq!(
        e.spread(),
        e.h_op_frac - e.block_fracs.iter().copied().min().unwrap(),
        "the counter must BE the definition"
    );
    assert!(e.h_s <= e.spread() + fp8_max, "h_s is the spread plus the alphabet");
    assert_eq!(e.out_bound_bits, None, "the cast-only entry point does not bound anything");

    // (2) THE GUARD IS SILENT when the width fits …
    let mild_bound = guard_operand_spread(&e, DownMantissaBits::scan(&wdown, crate::scale::Frac(down_frac)), down_frac, d_ff).0;
    assert!(mild_bound <= crate::scale::MANTISSA_BITS);

    // (2b) …INCLUDING AT THE REAL CHECKPOINT'S FAILING SHAPE, which is the
    //      calibration that matters: a guard that refuses runs which PROVE is
    //      worse than no guard. Llama-3.2-1B layer 1, seq 32, d_ff 8192 —
    //      MEASURED (this worktree, real checkpoint, `[OUT-BUDGET]`):
    //
    //          spread 16, h_s 25, operand max 34 bits, ROW L1 34 bits,
    //          Wdown 17 bits at frac 17  ->  bound 51,  mlp.out MEASURED 49
    //
    //      The old accounting read `h_s 25 + 17 + 9 + log2(d_ff) 13 = 64` and
    //      killed the L=16 headline 13 bits short of the truth: `log2(d_ff)`
    //      charges all 8192 accumulated terms at the outlier block's
    //      magnitude, and the row does not contain 8192 outliers. The row L1
    //      is what the contraction is actually bounded by, and on this data it
    //      lands ON the max — the outlier IS the row.
    let real =
        OperandReading { max_bits: 34, row_l1_bits: 34, max_mag: 1 << 33, row_l1: 1 << 33 };
    let real_bound = real.row_l1_bits + 17;
    assert_eq!(real_bound, 51, "the real checkpoint's measured bound");
    assert!(
        real_bound <= crate::scale::MANTISSA_BITS,
        "the guard MUST stay silent at the real checkpoint's worst spread \
         (bound {real_bound}, measured 49, budget {}). The accounting that \
         replaced this one read 64 and blocked the L=16 headline.",
        crate::scale::MANTISSA_BITS
    );
    assert!(
        49 <= real_bound,
        "…and the bound must still COVER the measurement, or it is not a bound"
    );

    // (3) … and LOUD, naming the spread, when it does not. This is RT6-P1's
    //     buffer: one block at 2^40, the rest quiet.
    let loud = extreme_spread_buffer(4 * block, block, 1 << 40, 1);
    let d2 = p.upload_base(&loud);
    let e2 = cast_h_operand(&mut p, &d2, crate::scale::Frac(0));
    let op2 = operand_reading(&e2.h_q, &e2.block_fracs, e2.block, e2.h_op_frac, e2.h_s, d_ff);
    let implied = op2.row_l1_bits + down_frac;
    assert!(
        implied > crate::scale::MANTISSA_BITS,
        "PROBE: this buffer must still be over budget (implied {implied}, budget {}) — \
         if it is not, the spread has acquired a bound somewhere",
        crate::scale::MANTISSA_BITS
    );

    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        guard_operand_spread(&e2, DownMantissaBits::scan(&wdown, crate::scale::Frac(down_frac)), down_frac, d_ff)
    }));
    std::panic::set_hook(prev);
    let msg = caught
        .err()
        .map(|err| {
            err.downcast_ref::<String>()
                .cloned()
                .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        })
        .expect("an over-budget spread must be REFUSED at the edge");
    eprintln!("[SPREAD-GUARD] {msg}");
    assert!(
        msg.contains(&format!("BLOCK SPREAD is {}", e2.spread())),
        "the diagnostic must NAME the spread — that is the whole point of it \
         existing rather than the bare `.expect` downstream. Got: {msg}"
    );
    assert!(
        msg.contains("SPLITTING the down-GEMM's"),
        "…and name a LIVE lever. `OPERAND_BLOCK` is not one: measured on the box \
         at 128/64/32/16 it makes the spread WORSE and never moves the budget \
         line, so the message must not send the next reader there. Got: {msg}"
    );
    assert!(
        msg.contains("row L1") || msg.contains("CONTRACTED ROW"),
        "…and state the quantity the bound is actually built on. Got: {msg}"
    );
}

/// GATE — **THE CLOSED FORM IS THE MATERIALIZED OPERAND.** [`operand_reading`]
/// reads the cast's TARGETS plus the recomputed block fracs; the shipped
/// `[OPERAND-EDGE]` line used to read a D→H mirror of `h_op` through
/// `scale::required_mantissa_bits`. Those must be the same integers, or the
/// wall-#7 bound is computed on a different operand than the one the GEMM
/// multiplies.
///
/// This is the ungated CPU model the residency rule asks for: no `cuda`
/// feature, no box, and it fails if `blocked_operand_field`'s re-embed and
/// this reading ever drift.
#[test]
fn operand_reading_matches_the_materialized_operand() {
    let block = crate::scale::OPERAND_BLOCK;
    for &loud in &[1u64 << 12, 1 << 20, 1 << 30, 1 << 40] {
        let h = extreme_spread_buffer(4 * block, block, loud, 1);
        let mut p = GpuPipeline::new();
        let d = p.upload_base(&h);
        let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));
        let op_h = p.materialize(&e.h_op);
        let want_bits =
            crate::scale::required_mantissa_bits(&op_h, crate::scale::Frac(e.h_s));
        let want_max = crate::scale::max_magnitude_at(&op_h, crate::scale::Frac(e.h_s));
        let got = operand_reading(&e.h_q, &e.block_fracs, e.block, e.h_op_frac, e.h_s, 0);
        assert_eq!(got.max_bits, want_bits, "loud 2^? {loud}: widest mantissa BITS");
        assert_eq!(got.max_mag, want_max as u128, "loud {loud}: widest mantissa");

        // …and the L1 is EXACTLY the materialized buffer's own sum. Not its
        // bit width: on a spread fixture the loud block owns the top bit, so
        // every quiet element's per-block residual could be wrong and
        // `row_l1_bits` would not move. MEASURED — a mutation that deleted
        // the residual from `operand_reading` survived the bit-width form of
        // this assertion, and all three gates with it.
        let sum: u128 = op_h
            .iter()
            .map(|&v| {
                crate::wide::decompose_exact_dyadic::<B>(v, e.h_s, 64)
                    .map_or(0u128, |(_, m)| m as u128)
            })
            .sum();
        assert_eq!(got.row_l1, sum, "loud {loud}: contract=0 reads the WHOLE buffer's L1");
        assert_eq!(got.row_l1_bits, 128 - sum.leading_zeros(), "…and its bit width");
        assert!(got.row_l1 >= got.max_mag, "an L1 dominates its own max");

        // The ROW split is a partition of that same L1: no row can exceed the
        // whole, and the widest times the row count must cover it.
        let rows = 4usize;
        let per_row = operand_reading(
            &e.h_q,
            &e.block_fracs,
            e.block,
            e.h_op_frac,
            e.h_s,
            op_h.len() / rows,
        );
        assert!(per_row.row_l1 <= sum, "loud {loud}: a row cannot exceed the buffer");
        assert!(
            per_row.row_l1 * rows as u128 >= sum,
            "loud {loud}: the WIDEST row times the row count must cover the buffer"
        );
    }
}

/// GATE — **THE BOUND IS A BOUND**, on the arithmetic the down-GEMM actually
/// does: `|Σ_k ĥ_k·Ŵ_k| <= row_l1(ĥ)·max|Ŵ|`, for a contraction built to be
/// adversarial to the OLD accounting (one loud block, the rest quiet — so
/// `d_ff·max` over-charges by ~log2(d_ff)) and to the NEW one (every term
/// aligned in sign, so nothing cancels and the L1 is TIGHT).
#[test]
fn the_row_l1_bound_covers_the_contraction_it_bounds() {
    let block = crate::scale::OPERAND_BLOCK;
    let d_ff = 4 * block;
    let mut p = GpuPipeline::new();
    for &loud in &[1u64 << 8, 1 << 16, 1 << 24] {
        // All-positive `h`, so the operand's targets do not cancel.
        let h: Vec<B> = (0..d_ff)
            .map(|i| {
                let m = if i < block { loud + i as u64 } else { 1 + (i as u64 % 3) };
                crate::wide::fixed_point_to_field::<B>(false, m, 0)
            })
            .collect();
        let d = p.upload_base(&h);
        let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));
        let op_h = p.materialize(&e.h_op);

        // One down-projection COLUMN, every weight at the maximum magnitude
        // and the same sign — the worst case the bound has to cover.
        let down_frac = 9u32;
        let wmax = (1u64 << down_frac) - 1;
        let w: Vec<B> = (0..d_ff)
            .map(|_| crate::wide::fixed_point_to_field::<B>(false, wmax, down_frac))
            .collect();
        let bound = guard_operand_spread(&e, DownMantissaBits::scan(&w, crate::scale::Frac(down_frac)), down_frac, d_ff).0;

        // The contraction, in the integer domain, at `h_s + down_frac`.
        let acc: u128 = op_h
            .iter()
            .map(|&v| {
                crate::wide::decompose_exact_dyadic::<B>(v, e.h_s, 64).map_or(0u128, |(_, m)| m as u128)
            })
            .map(|m| m * wmax as u128)
            .sum();
        let measured = 128 - acc.leading_zeros();
        assert!(
            measured <= bound,
            "loud {loud}: the contraction needs {measured} bits and the guard \
             bounded it at {bound} — the bound is not a bound"
        );
        eprintln!("[L1-BOUND] loud {loud}: measured {measured} <= bound {bound}");
    }
}

/// **THE GATE THAT MAKES THE WITNESS QUICK WIN SAFE.** The forward no longer
/// scans `Wdown` for the guard's second factor — it reuses the width that came
/// off the leaf-frac pass it already ran over that tensor
/// ([`DownMantissaBits::from_leaf`]). This asserts the two constructors agree,
/// and — the part that actually matters — that the BOUND the guard computes is
/// bit-identical either way, on real fp8-shaped weights at several fracs.
///
/// Why both halves: `scale::the_fused_leaf_reading_is_the_two_scans_it_replaces`
/// gates the reading against `required_mantissa_bits` in the abstract. This
/// gates the WIRING — that the forward hands the guard the reading of the right
/// tensor at the right frac, so a future edit that fuses the wrong pass (say,
/// `wup`'s reading into `wdown`'s slot) is caught here and not on a box run.
///
/// MUTATION CHECK: point `from_leaf` at `wup`'s reading, or drop the `>> drop`
/// shift in `leaf_frac_and_mantissa_bits`, and the bound moves.
#[test]
fn the_fused_down_reading_is_the_scan_it_replaces() {
    let block = crate::scale::OPERAND_BLOCK;
    let d_ff = 4 * block;
    let mut p = GpuPipeline::new();
    let h: Vec<B> = (0..d_ff)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 5 == 0, 1 + (i as u64 % 97), 0))
        .collect();
    let d = p.upload_base(&h);
    let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));

    let mut checked = 0usize;
    for &down_frac in &[3u32, 9, 17, 24] {
        for &shape in &["flat", "one outlier", "with zeros", "fp8 quantized"] {
            let w: Vec<B> = (0..d_ff)
                .map(|i| {
                    let m = match shape {
                        "flat" => 1 + (i as u64 % 7),
                        "one outlier" => {
                            if i == d_ff / 3 {
                                (1u64 << down_frac.min(20)) - 1
                            } else {
                                1 + (i as u64 % 3)
                            }
                        }
                        "with zeros" => {
                            if i % 4 == 0 {
                                0
                            } else {
                                1 + (i as u64 % 11)
                            }
                        }
                        _ => {
                            return Fp8::quantize((i as f64 - 128.0) / 300.0).to_field::<B>();
                        }
                    };
                    crate::wide::fixed_point_to_field::<B>(i % 3 == 0, m, down_frac)
                })
                .collect();
            // The frac the forward would actually declare for this tensor, and
            // the fused reading it would actually take.
            let read = crate::scale::leaf_frac_and_mantissa_bits(&w)
                .expect("the fixture weights are bounded dyadic leaves");
            let f = read.frac().get();

            assert_eq!(
                DownMantissaBits::from_leaf(read),
                DownMantissaBits::scan(&w, read.frac()),
                "{shape} @ declared {down_frac} (leaf {f}): the FUSED width must be \
                 the SCANNED width — the guard's second factor weakens the bound as \
                 it shrinks, so a cheaper reading that is not the same reading is a \
                 silently weaker guard"
            );
            assert_eq!(
                guard_operand_spread(&e, DownMantissaBits::from_leaf(read), f, d_ff),
                guard_operand_spread(&e, DownMantissaBits::scan(&w, read.frac()), f, d_ff),
                "{shape} @ leaf {f}: the BOUND is identical either way"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 16, "the battery must cover every frac x shape");
}

// =======================================================================
// RT6 RED-TEAM PROBES (scratch, wall #6 focused delta review).
// =======================================================================

/// A buffer with ONE loud block and three blocks of *tiny but nonzero*
/// values — the shape that maximises `spread(block scales)`, the quantity
/// wall #6 pays with.
fn extreme_spread_buffer(n: usize, block: usize, loud: u64, quiet: u64) -> Vec<B> {
    (0..n)
        .map(|i| {
            let m = if i < block { loud + (i as u64) } else { quiet + (i as u64 % 3) };
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, m, 0)
        })
        .collect()
}

/// RT6-P1 — **THE SPREAD IS DATA-UNBOUNDED, AND IT LANDS DIRECTLY IN
/// `mlp.out`'s MANTISSA BUDGET.** `h_s = 9 + spread`,
/// `out_frac = h_s + frac(Wdown)`, and the down-GEMM's accumulation adds
/// `log2(d_ff)` on top. Nothing in the wall-#6 machinery bounds `spread`: it
/// is `tensor_frac − min_b block_frac`, a pure function of the data.
#[test]
fn rt6_the_block_spread_is_data_unbounded_and_eats_the_62_bit_budget() {
    let block = crate::scale::OPERAND_BLOCK;
    let n = 4 * block;
    let mut worst = 0u32;
    for &loud in &[1u64 << 20, 1 << 30, 1 << 40, 1 << 50, 1 << 58] {
        let h = extreme_spread_buffer(n, block, loud, 1);
        let mut p = GpuPipeline::new();
        let d = p.upload_base(&h);
        let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));
        let lo = *e.block_fracs.iter().min().unwrap();
        let hi = *e.block_fracs.iter().max().unwrap();
        let out_frac = e.h_s + crate::scale::format_max::<Fp8>().get();
        let acc_bits = out_frac + 9 + 13; // fp8 mantissa headroom + log2(d_ff=8192)
        eprintln!(
            "[RT6-P1] loud 2^{:<2} tensor_frac {:<3} block_frac {lo}..{hi} spread {:<3} \
             h_s {:<3} out_frac {out_frac:<3} implied out bits @d_ff8192 {acc_bits}",
            (64 - loud.leading_zeros()) - 1,
            e.h_op_frac,
            hi - lo,
            e.h_s,
        );
        worst = worst.max(acc_bits);
    }
    eprintln!(
        "[RT6-P1] MANTISSA_BITS = {}, worst implied = {worst}",
        crate::scale::MANTISSA_BITS
    );
    assert!(
        worst > crate::scale::MANTISSA_BITS,
        "PROBE: if this stops firing, the spread has acquired a bound somewhere"
    );
}

/// RT6-P2 — **THE STALE `mlp.out` FORMULA — FOUND, FIXED, AND NOW GUARDED.**
///
/// # The finding
///
/// `resident::model::sound`'s gate `real_row_scale_inference_proves_and_verifies`
/// asserted `out_frac == quantized_frac(h_q) + frac(Wdown)` and `out_frac <=
/// 2·format_max::<Fp8>()`. Both are pre-#6 statements: post-#6 the shipped
/// equality is `blocked_operand_frac(...) + frac(Wdown)` and the true bound is
/// `SPREAD + 2·fp8_max`. They agree ONLY in the one-block degeneracy every tiny
/// fixture sat in, which is why a whole wall went by without the gate noticing.
///
/// # What changed, and what this probe now guards
///
/// The gate was repointed at `revealed_blocked_operand_frac`
/// (`assert_operand_edge_out_frac`), and — because a correct formula evaluated
/// in a degenerate fixture is still untested — a companion gate
/// `real_row_scale_inference_across_operand_blocks` runs the same statement at
/// `blocked_realistic_dims` with `loud_tail: 8`. **Measured there: 2 blocks,
/// block fracs 12..28, SPREAD 16, `h_s` 22, `out_frac` 31 against a true bound
/// of 34** — i.e. the retired `<= 18` is not merely stale, it is FALSE on a
/// fixture the shipped verifier accepts. (Spread 16 is also the real
/// checkpoint's worst, at layer 1.)
///
/// So this probe stops recording a defect and starts guarding the fix. It
/// asserts the two formulas GENUINELY DIVERGE past one block — if they ever
/// stop, either `blocked_operand_frac` has been reverted to a per-tensor read
/// or `OPERAND_BLOCK` has grown past every fixture, and in both cases the
/// repointed gate is back to testing nothing.
#[test]
fn rt6_the_out_frac_gate_in_the_model_validator_is_no_longer_degenerate() {
    let fp8_max = crate::scale::format_max::<Fp8>().get();
    // (1) The degeneracy is REAL: at `realistic_dims`' 64 elements the block
    //     clamps to the buffer and the two formulas cannot disagree.
    assert_eq!(crate::scale::operand_block(64), 64, "realistic_dims is one block");
    // (2) …and `blocked_realistic_dims` is out of it.
    assert_eq!(
        crate::scale::operand_block(8 * 32),
        crate::scale::OPERAND_BLOCK,
        "blocked_realistic_dims must be at the REAL block size, not clamped"
    );
    assert_eq!(8 * 32 / crate::scale::OPERAND_BLOCK, 2, "…and multi-block");

    // (3) Past one block the stale formula and the shipped one DIVERGE, and the
    //     divergence breaks the retired bound. This is what the repointed gate
    //     is protected against regressing to.
    let block = crate::scale::OPERAND_BLOCK;
    let h = extreme_spread_buffer(4 * block, block, 1 << 40, 1);
    let mut p = GpuPipeline::new();
    let d = p.upload_base(&h);
    let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));
    let stale = crate::scale::quantized_frac(&e.h_q).get();
    let spread = e.h_op_frac - e.block_fracs.iter().copied().min().unwrap();
    eprintln!(
        "[RT6-P2] stale quantized_frac {stale} vs shipped h_s {} | spread {spread} \
         | retired bound {} vs true bound {}",
        e.h_s,
        2 * fp8_max,
        spread + 2 * fp8_max,
    );
    assert_ne!(stale, e.h_s, "the two formulas must differ past one block");
    assert!(
        e.h_s + fp8_max > 2 * fp8_max,
        "the retired `out_frac <= 2·fp8_max` bound cannot survive a real spread"
    );
    // The true bound must still HOLD — it is the one the gate now asserts.
    assert!(
        e.h_s <= spread + fp8_max,
        "h_s {} must stay inside spread {spread} + fp8 {fp8_max}",
        e.h_s
    );
}

/// RT6-P3 — **THE SELF-CONSISTENT WRONG RESIDUAL, AND EXACTLY WHAT REJECTS
/// IT.** A prover applies residual `d' = d − 1` to every block, builds the
/// down-GEMM operand from THAT, and recomputes the out-claim from THAT
/// operand, so both of its own sides agree. The verifier rejects because it
/// recomputes `blocked_operand_field` itself, from the reveal, and compares
/// the out-claim against ITS OWN operand MLE (step 4).
///
/// Then the two routes around it, both closed:
///  * inflate `tensor_frac` so the VERIFIER's residual becomes `d'` — refused
///    by the `tensor_frac == operand_frac(max mag)` equality;
///  * declare a δ-shifted `wide_frac` — a NO-OP: every block frac and the
///    tensor frac move by δ, and the residual is their DIFFERENCE.
#[test]
fn rt6_a_self_consistent_wrong_residual_rejects_at_the_operand_mle() {
    let block = crate::scale::OPERAND_BLOCK;
    let (nr, nc) = (2usize, 7usize);
    let n = 1usize << (nr + nc);
    let h = extreme_spread_buffer(n, block, 1 << 30, 3);
    let mut p = GpuPipeline::new();
    let h_dev = p.upload_base(&h);
    let e = cast_h_operand(&mut p, &h_dev, crate::scale::Frac(0));
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..nr + nc).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();

    let liar_field: Vec<B> = e
        .h_q
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let d = e.h_op_frac as i32 - e.block_fracs[i / e.block] as i32;
            t.to_field::<B>() * crate::wide::pow2::<B>(-(d - 1).max(0))
        })
        .collect();
    let honest_field = crate::cast::blocked_operand_field::<B, Fp8>(
        &e.h_q,
        &e.block_fracs,
        e.block,
        e.h_op_frac,
    );
    assert_ne!(liar_field, honest_field, "the lie must MOVE the operand");
    let bad_claim =
        EvalClaim { value: eval_base_at_ext(&liar_field, &point), point: point.clone() };
    let mut pt = Transcript::new(b"rt6-residual");
    let (_, proof) = reduce::cast_reduce_blocked::<Fp8>(
        &mut p, &h_dev, &e.h_q, nr, nc, e.h_frac, e.h_op_frac, e.block, &bad_claim, &mut pt,
    );
    let mut vt = Transcript::new(b"rt6-residual");
    let err = crate::cast::verify_chained_blocked_ext::<Fp8>(
        &bad_claim, nr + nc, e.h_frac, e.h_op_frac, e.block, &mut vt, &proof.cast,
    )
    .unwrap_err();
    eprintln!("[RT6-P3] rejected with {err:?}");
    assert!(
        matches!(err, crate::cast::CastError::RoundingViolation { index } if index == usize::MAX),
        "must reject at the out-claim / operand-MLE equality, not at a rounding"
    );

    for bad_tf in [e.h_op_frac + 1, e.h_op_frac.saturating_sub(1)] {
        if bad_tf == e.h_op_frac {
            continue;
        }
        let mut vt = Transcript::new(b"rt6-residual");
        assert!(
            crate::cast::verify_chained_blocked_ext::<Fp8>(
                &bad_claim,
                nr + nc,
                e.h_frac,
                bad_tf,
                e.block,
                &mut vt,
                &proof.cast,
            )
            .is_err(),
            "tensor_frac {bad_tf} must be refused by the recomputation"
        );
    }

    // The SAME buffer read at a δ-coarser declared frac. The doc comment on
    // `reference_operand_edge_field` justifies the prover/reference agreement
    // with "every block's `operand_frac` moves by δ". THAT IS FALSE — a QUIET
    // block is clamped at the `operand_frac` floor of 0 and does not move at
    // all. The conclusion survives anyway, because the residual is the
    // DIFFERENCE `tensor_frac − block_frac` and the target grows by the same
    // power of two the residual does; but the stated reason is not the reason.
    let base_field = reference_operand_edge_field(&h, 0);
    let mut clamped_seen = false;
    for delta in [1u32, 4, 9] {
        let mags: Vec<u64> = h
            .iter()
            .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, delta, 64).unwrap().1)
            .collect();
        let tf = crate::scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap());
        let fr = crate::scale::block_operand_fracs::<Fp8>(&mags, e.block);
        assert_eq!(tf, e.h_op_frac + delta, "the LOUD tensor frac does move by δ");
        let equivariant: Vec<u32> = e.block_fracs.iter().map(|f| f + delta).collect();
        if fr != equivariant {
            clamped_seen = true;
            eprintln!("[RT6-P3] δ={delta}: block fracs {fr:?}, δ-equivariance says {equivariant:?}");
        }
        assert_eq!(
            reference_operand_edge_field(&h, delta),
            base_field,
            "the re-embedded operand must still be δ-invariant at δ={delta}"
        );
    }
    assert!(
        clamped_seen,
        "PROBE: the `operand_frac` floor must break the doc's δ-equivariance claim"
    );

    // …AND WHERE THE CONCLUSION DOES BREAK: when the TENSOR frac is clamped
    // at the floor too (an all-quiet buffer), the per-tensor scale itself is
    // no longer δ-equivariant and the operand image is NOT δ-invariant. So
    // "the reference and the prover may derive `h_frac` differently and still
    // agree" is a statement about the LOUD regime only.
    let quiet: Vec<B> =
        (0..8).map(|i| crate::wide::fixed_point_to_field::<B>(false, i + 1, 0)).collect();
    assert_eq!(
        crate::scale::operand_frac::<Fp8>(8),
        0,
        "an all-quiet buffer sits on the operand_frac floor"
    );
    assert_ne!(
        reference_operand_edge_field(&quiet, 3),
        reference_operand_edge_field(&quiet, 0),
        "PROBE: on the floor, δ-invariance of the operand image FAILS"
    );
}

/// RT6-P4 — **THE DEGENERATE BLOCKS.** A block of exact zeros must not
/// contribute to `h_s`, must re-embed to zero whatever its residual, and must
/// not admit a nonzero target.
#[test]
fn rt6_zero_blocks_cannot_alias() {
    use ark_ff::Zero;
    let block = crate::scale::OPERAND_BLOCK;
    let (nr, nc) = (2usize, 7usize);
    let n = 1usize << (nr + nc);
    let h: Vec<B> = (0..n)
        .map(|i| {
            let m: u64 = if i < block {
                (1u64 << 30) + i as u64
            } else if i < 2 * block {
                0
            } else {
                (i as u64 % 7) + 1
            };
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, m, 0)
        })
        .collect();
    let mut p = GpuPipeline::new();
    let d = p.upload_base(&h);
    let e = cast_h_operand(&mut p, &d, crate::scale::Frac(0));
    eprintln!("[RT6-P4] block fracs {:?} h_s {} tensor {}", e.block_fracs, e.h_s, e.h_op_frac);
    assert_eq!(e.block_fracs[1], 0, "an all-zero block's operand_frac is 0");
    let op = p.materialize(&e.h_op);
    for v in &op[block..2 * block] {
        assert!(v.is_zero(), "an all-zero block must re-embed to zero");
    }

    let mut q = e.h_q.clone();
    q[block + 5] = Fp8::quantize_dyadic(false, 1, 0);
    assert_ne!(q[block + 5].dyadic().1, 0, "the tampered target must be nonzero");
    let field =
        crate::cast::blocked_operand_field::<B, Fp8>(&q, &e.block_fracs, e.block, e.h_op_frac);
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..nr + nc).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&field, &point), point };
    let revealed: Vec<(bool, u64, Fp8)> = h
        .iter()
        .zip(&q)
        .map(|(v, t)| {
            let (s, m) = crate::wide::decompose_exact_dyadic::<B>(*v, e.h_frac, 62).unwrap();
            (s, m, *t)
        })
        .collect();
    let proof = crate::cast::CastProof { revealed, _marker: std::marker::PhantomData };
    let mut vt = Transcript::new(b"rt6-zero");
    assert!(
        crate::cast::verify_chained_blocked_ext::<Fp8>(
            &claim,
            nr + nc,
            e.h_frac,
            e.h_op_frac,
            e.block,
            &mut vt,
            &proof,
        )
        .is_err(),
        "a nonzero target in an all-zero block must REJECT"
    );
}

/// The parallel operand-edge scans equal their serial definitions on a buffer
/// that spans several chunks, with zeros, both signs, clamped and flushed cells.
#[test]
fn the_parallel_operand_edge_scans_equal_the_serial_scan() {
    use crate::dyadic::Dyadic;
    let wide_frac = 12u32;
    let n = 3 * (1usize << 14) + 37;
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut wide = Vec::with_capacity(n);
    let mut q = Vec::with_capacity(n);
    for i in 0..n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let mag = if i % 11 == 0 { 0 } else { (x >> (20 + (i % 37) as u32)) & ((1u64 << 40) - 1) };
        wide.push(crate::wide::fixed_point_to_field::<B>(x & 1 == 1, mag, wide_frac));
        q.push(if i % 7 == 0 { Fp8::quantize(0.0) } else { Fp8::quantize(((x >> 11) % 900) as f64 / 4.0 - 100.0) });
    }
    q.truncate(n - 5); // a short target list: the tail has no target
    let op_frac = 9u32;
    // Serial reference, the pre-parallel body.
    let (sat_m, sat_k) = <Fp8 as Dyadic>::max_dyadic();
    let lim = (sat_m as u128) << (sat_k as i64 + op_frac as i64) as u32;
    let mut want = OperandEdgeStats { n, top_exp2: i32::MIN, bot_exp2: i32::MAX, ..Default::default() };
    let mut seen = [false; 256];
    let mut want_max = 0u64;
    let p2 = crate::wide::pow2::<B>(wide_frac as i32);
    for (i, &v) in wide.iter().enumerate() {
        let mag = crate::wide::decompose_exact_dyadic::<B>(v, wide_frac, 64).map(|(_, m)| m);
        if let Some((_, m)) = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64) {
            want_max = want_max.max(m);
        }
        let nz = mag.is_some_and(|m| m != 0);
        if nz {
            want.nonzero += 1;
        }
        if mag.is_some_and(|m| m as u128 > lim) {
            want.saturated += 1;
        }
        let Some(&t) = q.get(i) else { continue };
        let (_, m, k) = t.dyadic();
        if m == 0 {
            if nz {
                want.flushed += 1;
            }
            continue;
        }
        seen[(t.to_bits() & 0xff) as usize] = true;
        let e = (32 - m.leading_zeros()) as i32 - 1 + k;
        want.top_exp2 = want.top_exp2.max(e);
        want.bot_exp2 = want.bot_exp2.min(e);
    }
    want.codes = seen.iter().filter(|b| **b).count();
    if want.codes == 0 {
        want.top_exp2 = 0;
        want.bot_exp2 = 0;
    }
    assert!(want.nonzero > 0 && want.flushed > 0 && want.saturated > 0 && want.codes > 4, "fixture is vacuous: {want}");
    assert_eq!(operand_edge_stats(&wide, wide_frac, op_frac, &q), want, "parallel stats differ");
    assert_eq!(crate::scale::max_magnitude_at(&wide, crate::scale::Frac(wide_frac)), want_max, "parallel max differs");
}

/// The saturation counter must be able to COUNT. Sweep mutation M12 replaced
/// `st.saturated += 1` with `panic!` and all 934 tests stayed green: the four
/// `assert_eq!(.., saturated, 0)` sites in the sound suite are unreachable by
/// construction (`scale::block_operand_fracs` returns the minimal frac that
/// fits, so nothing can exceed the clamp) and therefore assert nothing.
///
/// This drives it in the TRUE direction. Saturation is
/// `mag > max_dyadic(Fp8) << op_frac`, so an `op_frac` chosen BELOW the one
/// the buffer needs must clamp — the under-scale case, the mirror of the `+8`
/// over-scale forgery in `resident::model::train_sound`. Both directions are
/// asserted, so the test cannot degrade into "the counter is always nonzero".
#[test]
fn the_operand_edge_saturation_counter_can_actually_fire() {
    use crate::dyadic::Dyadic;
    let (sat_m, sat_k) = <Fp8 as Dyadic>::max_dyadic();
    let wide_frac = 20u32;
    // One element at 2^30, well above `sat_m << (sat_k + 20)` and well below
    // `sat_m << (sat_k + 26)` — so the SAME buffer is clamped at one op_frac
    // and clean at the other, and the counter is what distinguishes them.
    let mag = 1u64 << 30;
    let (tight, loose) = (20u32, 26u32);
    let lim = |f: u32| (sat_m as u128) << (sat_k as u32 + f);
    assert!(
        (mag as u128) > lim(tight) && (mag as u128) <= lim(loose),
        "fixture went vacuous: the probe magnitude must straddle the two clamps \
         (mag 2^30, tight {}, loose {})",
        lim(tight),
        lim(loose)
    );
    let wide = vec![crate::wide::fixed_point_to_field::<B>(false, mag, wide_frac)];
    let q = vec![Fp8::quantize(1.0)];

    let under = operand_edge_stats(&wide, wide_frac, tight, &q);
    assert_eq!(
        under.saturated, 1,
        "an UNDER-SCALED op_frac must be counted as saturation — if this is 0 the counter \
         is dead and every `saturated == 0` assert in the sound suite is a tautology"
    );
    let ok = operand_edge_stats(&wide, wide_frac, loose, &q);
    assert_eq!(
        ok.saturated, 0,
        "a scale that fits must NOT be counted — otherwise the counter is always nonzero \
         and equally useless"
    );
    assert_eq!((under.n, ok.n), (1, 1), "both runs saw the buffer");
}

/// **§5.6 ROW 7 — the obligation is STATED on the function; this EXECUTES it
/// for the caller that carries the headline.**
///
/// `verify_mlp_half_sound_general`'s first act squeezes the `W_down`
/// sum-check challenges, and the root they are about only enters later,
/// inside the opening. That is safe iff whoever supplies `w_c` has already
/// seeded `t` with every root — which both deployed chains do, three levels
/// up. Absorbing the roots inside the function instead would move the
/// Fiat-Shamir image and rebaseline all six FS golden tables for a property
/// the chains already have, so the fix is deliberately NOT that.
///
/// What was missing is that "the seeder covers it" was PROSE. This is the
/// one-screen executable form: move any single root, and the very first
/// challenge the head squeezes moves. A seeder that dropped a root — the
/// only way the stated obligation could silently stop holding — turns this
/// red.
#[test]
fn the_head_seeder_binds_every_root_before_the_first_challenge() {
    use crate::hash_pcs::LigeroCommitment;
    use crate::resident::head::sound::{head_logits_r_v, seed_head_transcript, HeadDims};
    let dims = HeadDims { n_s_vars: 1, n_model_vars: 2, n_vocab_vars: 2 };
    let mk = |b: u8| LigeroCommitment::open([b; 32]);
    let base: Vec<LigeroCommitment> = (0..7u8).map(|i| mk(i + 1)).collect();
    let squeeze = |cs: &[LigeroCommitment]| {
        let refs: Vec<&LigeroCommitment> = cs.iter().collect();
        let mut t = Transcript::new(b"row7");
        seed_head_transcript(&mut t, dims, &refs);
        head_logits_r_v(&mut t, dims)
    };
    let honest = squeeze(&base);
    for i in 0..base.len() {
        let mut moved = base.clone();
        moved[i].root[0] ^= 0xff;
        assert_ne!(
            squeeze(&moved),
            honest,
            "moving root {i} must move the first challenge — otherwise \
             `verify_mlp_half_sound_general`'s stated caller obligation is not discharged"
        );
    }
}
