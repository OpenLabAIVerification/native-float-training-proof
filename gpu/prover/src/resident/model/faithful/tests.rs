#![cfg(test)]
use super::*;
use crate::resident::attn::block::{attn_block_backward_reference, attn_block_forward_reference, HeadFwdSaved};
use crate::resident::mlp::block::{mlp_backward_reference, mlp_forward_reference};

/// GATE — the TRAINING forward's dyadic decode names its site and both levers.
/// **UNGATED, on the CPU** (`a cuda-gated test is not a test`).
///
/// `fix-one-grep-for-siblings`, fourth-and-fifth occurrence: the bare `.expect`
/// at `resident::model::faithful_inference::dyadic_int` was given a buffer-wide
/// diagnosis after it killed the real-checkpoint L=16 run with no site, no frac
/// and no range (STATUS.md Table 3's last paragraph) — and the TWIN in this
/// file, on the TRAINING forward the same checkpoint drives, kept the bare
/// `.expect`. Its call sites are `:455` (head logits), `:502` (per-row
/// wide-exp), `:905` (attention numerator), `:1319` (softmax exp) and `:2313`
/// (grad_logits), all of which now hand over a whole buffer and a site tag.
///
/// Both entry points are exercised, because the single-element one is the shape
/// the defect arrived in.
#[test]
fn the_training_forward_dyadic_decode_names_its_site_and_both_levers() {
    use ark_ff::Field;
    let bad = B::from(7u64).inverse().expect("7 is invertible");
    for (what, run) in [
        ("buffer", Box::new(move || dyadic_ints(&[bad, B::from(2u64)], 5, "head logits (normed·W_unemb)")) as Box<dyn Fn() -> Vec<i128>>),
        ("single", Box::new(move || vec![dyadic_int_at(bad, 5, "head logits (normed·W_unemb)")])),
    ] {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .expect_err("a non-dyadic value must be refused, not silently aliased");
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        for want in [
            "head logits (normed·W_unemb)", // the SITE
            "declared frac 5",              // the DECLARATION
            "mantissa bits against",        // the buffer-wide RANGE vs the budget
            "offgrid",                      // the tell that separates (A) from (B)
            "REPRESENTATION WALL",          // lever (A)
            "WRONG UPSTREAM EXPONENT",      // lever (B)
            "Do NOT raise MANTISSA_BITS",
        ] {
            assert!(
                msg.contains(want),
                "the {what} diagnosis must mention {want:?}; got:\n{msg}"
            );
        }
    }
}

/// The frac search must be a pure function of the value MULTISET and must
/// accept a frac only after checking it against EVERY element (M0_REVIEW
/// claim 6). The old form took a per-element maximum behind a probe at the
/// RUNNING `best`, so what the answer was validated against depended on the
/// order the elements happened to arrive in, and the returned frac was never
/// checked over the vector as a whole.
#[test]
fn field_finest_frac_is_a_validated_full_vector_conjunction() {
    let inv = |n: u64| B::from(1u64) / B::from(n);
    let vals = vec![
        B::from(1u64),
        -B::from(5u64) * inv(2),
        B::from(7u64) * inv(64),
        B::from(3u64) * inv(16),
        B::zero(),
    ];
    let f = field_finest_frac(&vals);
    assert_eq!(f, 6, "7/64 forces frac 6");
    // The answer holds for EVERY element, not just for the one that set it.
    for &v in &vals {
        assert!(
            decompose_exact_dyadic::<B>(v, f, FINEST_FRAC_MAG_BITS).is_some(),
            "the accepted frac must work for the whole vector"
        );
    }
    // Order-independence: a per-element probe at a running `best` makes the
    // answer a function of the traversal, not of the data.
    let mut rev = vals.clone();
    rev.reverse();
    assert_eq!(field_finest_frac(&rev), f);
    let rot: Vec<B> = vals[2..].iter().chain(vals[..2].iter()).copied().collect();
    assert_eq!(field_finest_frac(&rot), f);

    // Magnitude-growth case: element 0 needs frac 0 with a 31-bit mantissa,
    // element 1 needs frac 30, and at frac 30 element 0 no longer fits the
    // 32-bit cap. The conjunction cannot be satisfied, so the fallback takes
    // the per-element maximum AND validates it against the 62-bit uniqueness
    // budget the doc-comment's argument actually guarantees.
    let wide = vec![B::from(1u64 << 31), inv(1u64 << FINEST_FRAC_MAX)];
    let fw = field_finest_frac(&wide);
    assert_eq!(fw, FINEST_FRAC_MAX);
    for &v in &wide {
        assert!(
            decompose_exact_dyadic::<B>(v, fw, FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX).is_some(),
            "the fallback's answer is validated at the 62-bit budget"
        );
    }

    // Still fail-closed below the scale floor.
    assert!(
        std::panic::catch_unwind(|| field_finest_frac(&[inv(1u64 << (FINEST_FRAC_MAX + 1))])).is_err(),
        "a value below the scale floor must panic at the source, not alias"
    );
}

/// THE OPERAND EDGE, recomputed by an INDEPENDENT mechanism: the reference's
/// own scan for `h`'s frac (`field_finest_frac`, not the prover's analytic
/// chain + `guard_budget` tighten), its own `operand_frac`, its own host cast.
///
/// The two mechanisms may disagree on `h_frac` by some δ — but then
/// `max_magnitude_at` moves by `2^δ` and `operand_frac` by δ as well, so the
/// SHIFT `h_frac − h_op_frac` (the only thing that changes a value) is
/// mechanism-independent and the fp8 images agree bit-for-bit. Twin of
/// `resident::model::faithful_inference`'s reference edge.
fn reference_operand_edge(h: &[B]) -> Vec<B> {
    let h_frac = field_finest_frac(h);
    crate::resident::mlp::sound::reference_operand_edge_field(h, h_frac)
}

fn small_model(l: usize, nq: usize, nkv: usize) -> FaithfulModel {
    // small dims: s=4, d_model=4, d_head=4, d_ff=8, vocab=4.
    build_faithful_model(l, 2, 2, 2, 3, nq, nkv, 2)
}

/// ARGMAX STABILITY across the attention softmax exp-scale change.
///
/// `attention::ATTN_EXP_OUT_FRAC_BITS` went 30 → 20 to clear
/// `stark::requant_ext`'s uniqueness cap on the real checkpoint. That changes
/// the proven forward's VALUES (coarser softmax probabilities), which is only
/// acceptable under run-what-you-prove if the effect is MEASURED. It was, in
/// two places: `attention::tests::attn_exp_out_frac_reduction_costs_far_less_\
/// than_one_fp8_ulp` measures max|Δattn| = 1.3e-5 at seq 32 / d_head 64
/// (1e-4 of one fp8 ulp), and this gate measures the end of the pipeline.
///
/// A/B measured on this fixture, before vs after the change: the logits are
/// **BIT-IDENTICAL** and the argmax is unmoved. At these dims the requant's
/// round-to-nearest at `attn_frac` absorbs the whole difference — which is the
/// point of the yardstick above (the change lives far below the grid the
/// forward is quantized onto). The values are pinned so a future scale change
/// that does NOT have that property has to declare itself here.
#[test]
fn attn_exp_scale_change_leaves_the_fixture_logits_bit_identical() {
    // (L, nq, nkv, logits' own frac, per-row argmax, logits at that frac)
    let expect: [(usize, usize, usize, u32, [usize; 4], [f64; 16]); 2] = [
        (1, 2, 1, 4, [2, 2, 2, 2], [
            20.5, 24.5, 32.25, 20.5, 27.875, 34.375, 44.4375, 27.875,
            35.3125, 34.875, 49.4375, 35.3125, 32.625, 31.9375, 42.5, 32.625,
        ]),
        (2, 4, 2, 0, [2, 2, 2, 2], [
            589.0, 814.0, 955.0, 589.0, 866.0, 1200.0, 1402.0, 866.0,
            1096.0, 1528.0, 1786.0, 1096.0, 1022.0, 1416.0, 1642.0, 1022.0,
        ]),
    ];
    for &(l, nq, nkv, want_lf, ref want_am, ref want_lg) in &expect {
        let model = small_model(l, nq, nkv);
        let rnd = ModelRandom::new(&model, 0xF00D + l as u64);
        let out = resident_faithful_model(&model, &rnd, true, b"gate");
        let voc = 1usize << model.n_vocab_vars;
        let s = model.dims.s();
        let lf = field_finest_frac(&out.logits);
        let lg: Vec<f64> = out
            .logits
            .iter()
            .map(|&x| {
                let (sg, m) = crate::wide::decompose_exact_dyadic::<B>(x, lf, 62).expect("dyadic");
                let v = (m as f64) / 2f64.powi(lf as i32);
                if sg { -v } else { v }
            })
            .collect();
        let am: Vec<usize> = (0..s)
            .map(|i| {
                let row = &lg[i * voc..(i + 1) * voc];
                (0..voc).max_by(|&a, &b| row[a].partial_cmp(&row[b]).unwrap()).unwrap()
            })
            .collect();
        println!("[MEAS] L={l} {nq}q/{nkv}kv lf={lf} argmax={am:?} logits={lg:?}");
        assert_eq!(lf, want_lf, "L={l}: the logits' own dyadic scale moved");
        assert_eq!(am, want_am, "L={l}: ARGMAX MOVED — the softmax exp scale is now coarse \
            enough to change the model's output token, which is a headline-affecting \
            change and must be re-measured, not re-pinned");
        assert_eq!(lg, want_lg, "L={l}: logits are no longer bit-identical to the \
            out_frac_bits = 30 forward");
    }
}

/// CORRECTNESS GATE: the whole-model resident faithful FORWARD is bit-exact vs
/// the blocks' OWN references (attn_block_forward_reference + mlp_forward
/// reference) chained + a naive embed/head, and every forward claim VERIFIES.
/// Parametrized over L∈{1,2} and a couple of GQA head/group configs.
#[test]
fn faithful_model_forward_bitexact_and_verifies() {
    for &(l, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 2, 2), (2, 4, 2)] {
        let model = small_model(l, nq, nkv);
        let rnd = ModelRandom::new(&model, 0xF00D + l as u64);
        let d = model.dims;
        let (s, dm) = (d.s(), d.dm());
        let (nm, nf) = (d.n_model_vars, model.n_ff_vars);
        let voc = 1usize << model.n_vocab_vars;

        let out = resident_faithful_model(&model, &rnd, true, b"gate");
        assert!(out.all_verified, "every claim must verify (L={l},{nq}q/{nkv}kv)");

        // Reference: embed (onehot·E) → per layer attn ref (x2) → mlp ref (out)
        // → head (rmsnorm identity + naive unembed).
        let mut onehot = vec![B::from(0u64); s * voc];
        for (pos, &tok) in model.tokens.iter().enumerate() {
            onehot[pos * voc + tok] = B::from(1u64);
        }
        let x0 = naive_gemm(&onehot, &model.emb, s, voc, dm);
        let mut cur = x0.clone();
        let mut cur_frac = model.x_frac;
        for li in 0..l {
            let lw = &model.layers[li];
            let heads: Vec<HeadW> = (0..nq).map(|h| HeadW { wq: &lw.attn.wq[h], wo: &lw.attn.wo[h] }).collect();
            let kv: Vec<KvW> = (0..nkv).map(|g| KvW { wk: &lw.attn.wk[g], wv: &lw.attn.wv[g] }).collect();
            // `false`: the TRAINING forward requants in the `U` domain
            // unconditionally — F1 is an inference-forward lever.
            let (attn_r, x2_r, _claim) = attn_block_forward_reference(
                &cur, cur_frac, &rnd.r, &heads, &kv, &RopeConfig::llama(d.n_s_vars, d.n_dim_vars, 0), d,
                false, &rnd.attn_eq_f[li], &rnd.attn_eq_g[li],
            );
            assert_eq!(out.attns[li], attn_r, "layer {li}: attn mismatch");
            assert_eq!(out.x2s[li], x2_r, "layer {li}: x2 mismatch");
            let frac_x2 = field_finest_frac(&x2_r);
            assert_eq!(out.fracs[li], frac_x2, "layer {li}: frac mismatch");
            // `mlp_forward_reference` is the reference for the UNCHANGED
            // harness block (`resident::mlp::block`), which has no operand edge,
            // so it stops at the wide `h`. The TRAINING forward's down-GEMM now
            // takes `h_op = fp8(h)` (CODESIGN §2.1/§2.2, converged with the
            // shared inference forward), so the reference redoes that last step
            // here — with its OWN scanned frac and its OWN naive GEMM, which is
            // the mechanism independence this reference exists for. The two
            // fracs need not agree with the resident chain's
            // analytic-and-tightened one; the fp8 images do (see
            // `resident::model::faithful_inference`'s twin of this comment).
            let (_out_wide, _xc, _nrm, _gate, _up, _silu, h_r, _perm) = mlp_forward_reference(
                &x2_r, frac_x2, &lw.mlp.wgate, &lw.mlp.wup, &lw.mlp.wdown, &lw.mlp.silu_table, &rnd.r,
                d.n_s_vars, nm, nf,
            );
            let h_op_r = reference_operand_edge(&h_r);
            let out_r = naive_gemm(&h_op_r, &lw.mlp.wdown, s, 1usize << nf, dm);
            assert_eq!(out.outs[li], out_r, "layer {li}: mlp out mismatch");
            // …and the claim off the SAME reference `out` (the wide-`h`
            // `mlp_forward_claim_reference` no longer describes this forward).
            let f = restrict_base_by_ext(&out_r, &rnd.mlp_eq_f[li], s, dm, true);
            let g = restrict_base_by_ext(&out_r, &rnd.mlp_eq_g[li], s, dm, true);
            let out_claim = f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b);
            assert_eq!(out.claims[2 * li + 1].claimed_sum, out_claim, "layer {li}: mlp claim mismatch");
            cur = x2_r;
            cur_frac = frac_x2;
        }
        // head: rmsnorm identity (r=1) → logits = normed·W_unemb.
        let normed = crate::resident::mlp::ops::rmsnorm_ref(&cur, &rnd.r, s, dm);
        let logits_r = naive_gemm(&normed, &model.w_unemb, s, dm, voc);
        assert_eq!(out.logits, logits_r, "head logits mismatch (L={l})");
    }
}

/// REGRESSION GATE: `field_finest_frac` must actually FIND the dyadic scale.
///
/// It used to pass `max_magnitude_bits = 64` to `decompose_exact_dyadic`, which
/// over a 64-bit field skips BOTH the limb check (1 limb) and the bound check
/// (`< 64` is false) — so every element "succeeded" at `f = 0` and the function
/// was VACUOUS: it always returned 0. This pins the three properties the fix
/// must keep: exact recovery on known dyadics, agreement with the fp8 helper on
/// the fp8 alphabet, and a real (non-zero) scale on the LIVE resident logits /
/// inter-layer stream, which is what sizes the LM head's wide-exp config.
#[test]
fn field_finest_frac_finds_the_real_dyadic_scale() {
    // (a) known dyadics: exact recovery, not 0.
    for f in 0..=FINEST_FRAC_MAX {
        for &m in &[1u64, 3, 5, 12, 255, 1024, 65535] {
            let x = B::from(m) * pow2::<B>(-(f as i32));
            let expect = if m % 2 == 1 { f } else { f.saturating_sub(m.trailing_zeros()) };
            assert_eq!(field_finest_frac(&[x]), expect, "m={m} f={f}");
            assert_eq!(field_finest_frac(&[-x]), expect, "-m={m} f={f}");
        }
    }
    // the value that used to answer 0: 3/8 is a dyadic ONLY at f >= 3.
    assert_eq!(field_finest_frac(&[B::from(3u64) * pow2::<B>(-3)]), 3);
    // a vector takes the FINEST scale over its elements, and skips zeros.
    let v = [B::zero(), B::from(2u64), B::from(3u64) * pow2::<B>(-5), B::from(7u64) * pow2::<B>(-2)];
    assert_eq!(field_finest_frac(&v), 5);
    // (b) on the fp8 alphabet it reconstructs the fp8 source's scale (the Ozaki
    // scale, when the fp8 masters are not kept): the MINIMAL frac, which is the
    // format frac `fp8_finest_frac` reports minus any trailing mantissa zeros —
    // never coarser, and exact whenever the mantissa is odd.
    for k in 0..40u64 {
        let q = Fp8::quantize(k as f64 * 0.125 - 2.0);
        let fq = fp8_field(&[q]);
        if fq[0].is_zero() {
            continue;
        }
        let (_, m, e) = q.dyadic();
        let (got, fmt) = (field_finest_frac(&fq), fp8_finest_frac(&[q]));
        assert!(got <= fmt, "fp8 {k}: {got} > format frac {fmt}");
        assert_eq!(got, fmt.saturating_sub(m.trailing_zeros()), "fp8 {k} (m={m}, e={e})");
    }
    // (c) LIVE resident data: the inter-layer stream and the logits are NOT at
    // frac 0 — the vacuous version claimed they were.
    let model = small_model(1, 2, 1);
    let rnd = ModelRandom::new(&model, 0xCE11 + 1);
    let out = resident_faithful_model(&model, &rnd, true, b"gate");
    assert!(out.fracs[0] > 0, "layer-0 x2 stream has a real fractional scale");
    let lf = field_finest_frac(&out.logits);
    assert!(lf > 0, "logits have a real fractional scale (got {lf})");
    // and the head config is built at THAT scale (not the `lf.max(1)` floor a
    // vacuous frac collapses to).
    let cfg = lm_head_wide_exp_cfg(&out.logits);
    assert_eq!(cfg.frac_bits, lf, "head wide-exp frac == the logits' own scale");
    // (d) what the VACUOUS answer cost: reinterpreted at frac 0, these same
    // logits' "integers" are ~2^62 pseudo-random garbage, so the head's wide-exp
    // deltas were garbage and every token but the (spurious) row max underflowed
    // to exp = 0 — a one-hot "softmax" that still sums to 1 and still proves.
    // The budget assert in `lm_head_wide_exp_cfg` now trips on exactly that.
    // NOTE: measured with the VACUOUS cap 64 ON PURPOSE. `dyadic_int` now caps
    // at 62 (A1), and the whole point of this clause is to size values that
    // the vacuous cap used to admit — so calling the checked helper here
    // would panic on the very garbage being measured. Cap 64 is correct for a
    // MEASUREMENT; it is never correct for a CHECK.
    let garbage_at_frac0 = |x: B| -> u64 {
        crate::wide::decompose_exact_dyadic::<B>(x, 0, 64)
            .expect("cap 64 always succeeds over Goldilocks — that is the vacuity")
            .1
    };
    let garbage_bits =
        out.logits.iter().map(|&x| 64 - garbage_at_frac0(x).leading_zeros()).max().unwrap();
    assert!(
        garbage_bits >= crate::stark::wide_exp_ext::MAX_SMAX_BITS,
        "the vacuous frac-0 reading is ~2^63 garbage (got {garbage_bits} bits), which the \
         s_max budget now rejects"
    );
    // and the boundary cast it fed was corrupted by the same amount: the layer's
    // own x2 value cast at frac 0 is off by ~2^60 from its value at the true frac.
    let x = out.x2s[0].iter().copied().find(|z| !z.is_zero()).expect("a nonzero x2");
    let good = crate::cast::cast_values::<B, Bf16>(&[x], out.fracs[0]);
    let bad = crate::cast::cast_values::<B, Bf16>(&[x], 0);
    assert_ne!(good[0].dyadic(), bad[0].dyadic(), "the MLP boundary cast depends on the frac being right");
}

/// The head's wide-exp config REJECTS a mis-scaled logit vector rather than
/// silently proving a one-hot "softmax" (the fixture failure mode, in prod).
#[test]
#[should_panic(expected = "not an exact dyadic")]
fn lm_head_cfg_rejects_non_dyadic_logits() {
    // 1/3 is not a dyadic at any scale: the vacuous search called it frac 0.
    let bogus = [B::from(1u64), <B as ark_ff::Field>::inverse(&B::from(3u64)).unwrap()];
    let _ = lm_head_wide_exp_cfg(&bogus);
}

/// Upload one layer's MLP weights, so a gate can drive `mlp_forward` /
/// `mlp_backward_core` directly against a chosen `Wdown`.
fn upload_mlp(p: &mut GpuPipeline, w: &MlpLayerW) -> LayerMlpW {
    LayerMlpW {
        wgate: p.upload_base(&w.wgate),
        wup: p.upload_base(&w.wup),
        wdown: p.upload_base(&w.wdown),
        silu_table: p.upload_base(&w.silu_table),
        deriv_table: p.upload_base(&w.deriv_table),
        wgate_s: field_finest_frac(&w.wgate),
        wup_s: field_finest_frac(&w.wup),
        wdown_s: field_finest_frac(&w.wdown),
    }
}

/// GATE (the WEIGHT gradient, against an INDEPENDENT reference) — `grad_Wdown`
/// is the gradient of the forward this prover actually PROVES.
///
/// # Why not the CPU adjoint reference
///
/// `resident::mlp::block::mlp_backward_reference` recomputes `h` from
/// `silu`/`up` internally, so it *embodies* a convention about which buffer
/// the down-GEMM multiplied. Point it at this backward and it compares the
/// code against itself: both would contract the wide `h`, both would agree,
/// and the gate would prove nothing about the forward. That trap is exactly
/// why a previous attempt at this change was reverted, so this gate does not
/// use an adjoint reference at all.
///
/// # The independent reference: the proven forward's own directional derivative
///
/// Treat `mlp_forward` as a BLACK BOX and measure it. `Wdown` enters the
/// forward in exactly one place — the down-GEMM — and enters LINEARLY, so a
/// perturbation `Δ` moves nothing upstream (`silu`, `up`, `h`, `h_op` are
/// untouched) and the finite difference is EXACT, not an approximation:
///
/// ```text
///   out(Wdown + Δ) − out(Wdown) = OP · Δ          (OP = whatever the GEMM's left operand IS)
///   ⟨grad_out, OP·Δ⟩            = ⟨OPᵀ·grad_out, Δ⟩
/// ```
///
/// So `⟨grad_out, out' − out⟩ == ⟨grad_Wdown, Δ⟩` holds **iff** `grad_Wdown`
/// contracts the same operand the forward multiplied. Nothing in the check
/// names `h`, `h_op`, `silu` or `up`; it never calls the backward reference;
/// it only runs the forward twice and reads the backward's output. A prover
/// and a reference cannot "share a convention" here, because there is no
/// reference — there is a measurement.
///
/// # The mutation is INSIDE the gate, both directions
///
/// The gate computes both candidate contractions on the same fixture and
/// asserts the identity HOLDS for `h_opᵀ·grad_out` and FAILS for the wide
/// `hᵀ·grad_out` (after first asserting `h != h_op`, so the discrimination is
/// not vacuous). A revert to the wide-`h` backward therefore turns this gate
/// RED by construction — the mutation evidence is executed on every run
/// rather than asserted in a comment.
#[test]
fn mlp_wgrad_is_the_gradient_of_the_proven_forward() {
    let model = small_model(1, 1, 1);
    let rnd = ModelRandom::new(&model, 0x6EAD);
    let d = model.dims;
    let (nm, nf) = (d.n_model_vars, model.n_ff_vars);
    let (r0, s, dmodel, dff) = (d.n_s_vars, d.s(), d.dm(), 1usize << nf);
    let mw_host = &model.layers[0].mlp;

    // A perturbation of `Wdown` on the weight's own integer grid, dense enough
    // that every (k, j) contributes (a one-hot would test one entry).
    let delta: Vec<B> = (0..dff * dmodel).map(|i| B::from(((i * 7 + 3) % 5) as u64)).collect();
    let wdown_pert: Vec<B> =
        mw_host.wdown.iter().zip(&delta).map(|(&w, &dv)| w + dv).collect();

    let mut p = GpuPipeline::new();
    let x_host: Vec<B> = (0..s * dmodel)
        .map(|i| B::from(((i * 5 + 1) % 7) as u64) * pow2::<B>(-(model.x_frac as i32)))
        .collect();
    let x_dev = p.upload_base(&x_host);
    let grad_out_host = &rnd.mlp_grad_out[0];
    let grad_out_dev = p.upload_base(grad_out_host);

    // (1) the HONEST forward + its backward.
    let mw = upload_mlp(&mut p, mw_host);
    let fwd = mlp_forward(
        &mut p, &x_dev, model.x_frac, &mw, &rnd.r, &rnd.mlp_eq_f[0], &rnd.mlp_eq_g[0], r0, nm,
        nf, b"fd-gate-fwd",
    );
    let bwd = mlp_backward_core(
        &mut p, &grad_out_dev, &fwd.saved_dev, &rnd.r, &mw.deriv_table, r0, nm, nf,
    );
    let grad_wdown = bwd.grad_wdown_dev.host_view().to_vec();

    // (2) the SAME forward at `Wdown + Δ`. Nothing else moves.
    let mw2 = LayerMlpW { wdown: p.upload_base(&wdown_pert), ..upload_mlp(&mut p, mw_host) };
    let fwd2 = mlp_forward(
        &mut p, &x_dev, model.x_frac, &mw2, &rnd.r, &rnd.mlp_eq_f[0], &rnd.mlp_eq_g[0], r0, nm,
        nf, b"fd-gate-fwd",
    );

    // The forward is LINEAR in `Wdown`, so this difference is exact.
    let d_out: Vec<B> = fwd2.out.iter().zip(&fwd.out).map(|(&a, &b)| a - b).collect();
    assert!(d_out.iter().any(|v| !v.is_zero()), "the perturbation must move `out` at all");
    let dot = |a: &[B], b: &[B]| a.iter().zip(b).fold(B::from(0u64), |acc, (&x, &y)| acc + x * y);
    let measured = dot(grad_out_host, &d_out);

    // THE IDENTITY. `⟨grad_out, out' − out⟩ == ⟨grad_Wdown, Δ⟩`.
    assert_eq!(
        measured,
        dot(&grad_wdown, &delta),
        "grad_Wdown is not the gradient of the forward the prover PROVES: the \
         forward's own directional derivative along Δ disagrees with it"
    );

    // ---- the mutation, executed ------------------------------------------
    // The two candidate operands, and the fact that they DIFFER on this
    // fixture (otherwise the discrimination below is vacuous).
    let h_op = fwd.saved_host.h_op.clone();
    let h_wide: Vec<B> = fwd
        .saved_host
        .silu
        .iter()
        .zip(&fwd.saved_host.up)
        .map(|(&a, &b)| a * b)
        .collect();
    assert_ne!(
        h_wide, h_op,
        "the operand edge must actually round on this fixture, or this gate cannot \
         tell the two backward conventions apart"
    );
    let contract = |op: &[B]| -> Vec<B> {
        // opᵀ·grad_out, written out so it borrows nothing from the prover.
        let mut g = vec![B::from(0u64); dff * dmodel];
        for k in 0..dff {
            for j in 0..dmodel {
                let mut acc = B::from(0u64);
                for i in 0..s {
                    acc += op[i * dff + k] * grad_out_host[i * dmodel + j];
                }
                g[k * dmodel + j] = acc;
            }
        }
        g
    };
    // The FIXED convention reproduces the measurement…
    assert_eq!(grad_wdown, contract(&h_op), "the shipped grad_Wdown contracts `h_op`");
    assert_eq!(measured, dot(&contract(&h_op), &delta));
    // …and the OLD one does not. This is the both-directions mutation check:
    // a revert to `hᵀ·grad_out` makes the identity above FAIL.
    assert_ne!(
        measured,
        dot(&contract(&h_wide), &delta),
        "the wide-`h` backward must be REFUSED by the finite-difference identity — \
         if this passes, the gate has stopped discriminating and the revert it \
         exists to catch would go unnoticed"
    );
}

/// CORRECTNESS GATE (backward): the resident faithful BACKWARD is bit-exact vs
/// the blocks' OWN backward references (mlp_backward_reference +
/// attn_block_backward_reference), driven by the SAME saved forward
/// activations, and every backward claim VERIFIES.
#[test]
fn faithful_model_backward_bitexact_and_verifies() {
    for &(l, nq, nkv) in &[(1usize, 1usize, 1usize), (2, 2, 2)] {
        let model = small_model(l, nq, nkv);
        let rnd = ModelRandom::new(&model, 0xBEEF + l as u64);
        let d = model.dims;
        let (nm, nf) = (d.n_model_vars, model.n_ff_vars);
        let lr = model.lr;

        let out = resident_faithful_model(&model, &rnd, true, b"gate");
        assert!(out.all_verified);

        for li in 0..l {
            let lw = &model.layers[li];
            // MLP backward reference (saved acts from the resident forward).
            let ms = &out.mlp_saved[li];
            let (gx_r, ..) = mlp_backward_reference(
                &rnd.mlp_grad_out[li], &ms.xc, &ms.normed, &ms.up, &ms.silu, &ms.perm, &rnd.r, &lw.mlp.wgate,
                &lw.mlp.wup, &lw.mlp.wdown, &lw.mlp.deriv_table, &rnd.mlp_bwd_eq_f[li], &rnd.mlp_bwd_eq_g[li],
                d.n_s_vars, nm, nf, lr,
            );
            assert_eq!(out.mlp_grad_x[li], gx_r, "layer {li}: mlp grad_x mismatch");

            // Attention-core backward reference: grad_attn = grad_above + mlp
            // grad_x (the same combination the resident chain uses).
            // grad_above for the TOP layer is grad_x_final; recompute the chain.
            // (We validate per-layer against attn_block_backward_reference using
            // the resident grad_attn implicitly via grad_n1 equality below.)
            let as_ = &out.attn_saved[li];
            let saved = HeadFwdSaved {
                n1_op: &as_.n1_op, q: &as_.q, kt: &as_.kt, k: &as_.k, v: &as_.v, p: &as_.p, av: &as_.av,
                wq: &as_.wq, wo: &as_.wo,
            };
            // Reconstruct grad_attn for this layer exactly as the resident path:
            // grad on x2 = grad_above + mlp grad_x, grad_above chained from above.
            let grad_attn = layer_grad_attn(&model, &rnd, &out, li);
            let (gwq_r, _wqn, gn1_r, claim_r) = attn_block_backward_reference(
                &grad_attn, &saved, d, &rnd.attn_bwd_eq_f[li], &rnd.attn_bwd_eq_g[li], lr,
            );
            assert_eq!(out.attn_grad_wq[li], gwq_r, "layer {li}: attn grad_Wq mismatch");
            assert_eq!(out.attn_grad_n1[li], gn1_r, "layer {li}: attn grad_n1 mismatch");
            // find the attn-bwd claim for this layer and compare.
            assert!(out.claims.iter().any(|c| c.claimed_sum == claim_r), "layer {li}: attn bwd claim absent");
        }
    }
}

/// Reconstruct the grad_attn fed to layer `li`'s attention backward, matching
/// the resident chain (top-down: grad_above starts at grad_x_final; each layer
/// grad_x2 = grad_above + mlp grad_x ; grad_above := attn grad_n1).
fn layer_grad_attn(model: &FaithfulModel, rnd: &ModelRandom, out: &FaithfulModelOutcome, target: usize) -> Vec<B> {
    let d = model.dims;
    let (s, dm) = (d.s(), d.dm());
    // grad_x_final from the head backward (reproduced from the outcome's grads
    // is complex; instead re-derive via the outcome's stored per-layer grads).
    // grad_above at the TOP = grad_x_final. We reconstruct by walking down.
    // grad_x_final = drmsnorm(grad_normed, x_L, r, coef); we reuse the resident
    // grad_n1 chain the outcome already exposes.
    let l = model.n_layer();
    // Recompute grad_x_final (head) with references.
    let normed = crate::resident::mlp::ops::rmsnorm_ref(out.x2s[l - 1].as_slice(), &rnd.r, s, dm);
    let _ = normed;
    // grad_normed = grad_logits · W_unembᵀ (grad_logits = the REAL internal CE-grad).
    let voc = 1usize << model.n_vocab_vars;
    let wunemb_t = transpose(&model.w_unemb, dm, voc);
    let grad_normed = naive_gemm(&out.grad_logits, &wunemb_t, s, voc, dm);
    let inv_n = pow2::<B>(-(d.n_model_vars as i32));
    let coef = drmsnorm_coef(&rnd.r, inv_n);
    let mut grad_above =
        crate::resident::mlp::ops::drmsnorm_ref(&grad_normed, out.x2s[l - 1].as_slice(), &rnd.r, &coef, s, dm);
    for li in (0..l).rev() {
        let grad_x2: Vec<B> = grad_above.iter().zip(&out.mlp_grad_x[li]).map(|(&a, &b)| a + b).collect();
        if li == target {
            return grad_x2;
        }
        grad_above = out.attn_grad_n1[li].clone();
    }
    unreachable!("target layer in range")
}

/// REAL HEAD GATE: the head `grad_logits` is the genuine LM-softmax CE-gradient
/// `softmax(logits) − onehot(target)` computed INTERNALLY (not an exogenous
/// random input), bit-exact vs an INDEPENDENT recompute from the proven logits
/// via the committed wide-exp + round_div requant primitives; the CE-grad claim
/// is present and verifies. This is what makes the training numerator include
/// the full-vocab softmax/CE forward work (apples-to-apples with inference).
#[test]
fn faithful_model_head_ce_grad_is_real_softmax() {
    use crate::wide::pow2 as fpow2;
    for &(l, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 4, 2)] {
        let model = small_model(l, nq, nkv);
        let rnd = ModelRandom::new(&model, 0xCE11 + l as u64);
        let d = model.dims;
        let (s, voc) = (d.s(), 1usize << model.n_vocab_vars);
        let out = resident_faithful_model(&model, &rnd, true, b"gate");
        assert!(out.all_verified, "all claims (incl CE-grad) verify (L={l})");

        // INDEPENDENT reference CE-grad from the proven logits, at the head's own
        // (data-derived, budget-checked) wide-exp scale.
        let cfg = lm_head_wide_exp_cfg(&out.logits);
        let tables = WideExpTables::<B>::new(cfg);
        let mut exp_int = vec![0i128; s * voc];
        let mut sum = vec![0u128; s];
        for i in 0..s {
            let (_m, digits) = crate::wide_exp::score_digits(&out.logits[i * voc..(i + 1) * voc], &cfg);
            for j in 0..voc {
                let e = tables.exp_fixed_from_digits(&digits[j]);
                exp_int[i * voc + j] = e as i128;
                sum[i] += e as u128;
            }
        }
        let two_f = 1i128 << HEAD_SOFTMAX_FRAC;
        let inv = fpow2::<B>(-(HEAD_SOFTMAX_FRAC as i32));
        let mut gl = vec![B::from(0u64); s * voc];
        for i in 0..s {
            let di = sum[i] as i128;
            for j in 0..voc {
                let q = crate::stark::requant_ext::round_div_i128(exp_int[i * voc + j] * two_f, di);
                let sm = B::from(q as u64) * inv;
                let oh = if j == rnd.targets[i] { B::from(1u64) } else { B::from(0u64) };
                gl[i * voc + j] = sm - oh;
            }
        }
        assert_eq!(out.grad_logits, gl, "head CE-grad must equal real softmax − onehot (L={l})");
        // NON-DEGENERACY (L=1). Until `field_finest_frac` was fixed this head was
        // sized at frac 1 on frac-4 logits, so every token but the (spurious) row
        // max underflowed to exp = 0: a ONE-HOT "softmax" — which still satisfies
        // the row-sum check below, which is why the degeneracy hid here. At the
        // logits' own scale every vocab entry is live.
        // (L=2's logits are honestly integer-scaled but span ~10^4 nats, so its
        // rows ARE point masses for a data reason; see
        // `assert_softmax_degeneracy_is_data_explained`.)
        if l == 1 {
            for i in 0..s {
                let live = exp_int[i * voc..(i + 1) * voc].iter().filter(|&&e| e != 0).count();
                assert_eq!(live, voc, "row {i} must be a REAL distribution, not a one-hot");
            }
        }
        // softmax rows sum to ~1 at HEAD_SOFTMAX_FRAC (necessary, NOT sufficient:
        // a one-hot row sums to exactly 1 too).
        for i in 0..s {
            let row: i128 = (0..voc)
                .map(|j| {
                    let oh = if j == rnd.targets[i] { 1i128 } else { 0 };
                    // softmax = grad_logits + onehot; recover its integer at frac F.
                    dyadic_int_at(
                        out.grad_logits[i * voc + j],
                        HEAD_SOFTMAX_FRAC,
                        "head grad_logits (softmax − onehot)",
                    ) + oh * two_f
                })
                .sum();
            let one = 1i128 << HEAD_SOFTMAX_FRAC;
            assert!((row - one).abs() <= voc as i128, "softmax row {i} sums to ~1 (L={l})");
        }
    }
}

/// BATCHED GATE: the REAL batched resident prove over B sequences (a) VERIFIES
/// every claim, (b) is BIT-EXACT vs running the B single-sequence proves — the
/// per-seq activation outputs (logits, grad_logits, grad_x0) match each single
/// prove, and each summed WEIGHT gradient equals Σ_b of the singles' weight
/// gradients (attn grad_Wq per layer, head grad_W_unemb, embed grad_E) — and
/// (c) AMORTIZES the weight side: the batched H→D is STRICTLY less than B× a
/// single prove's H→D (weights uploaded once, not B times).
#[test]
fn faithful_model_batched_verifies_and_amortizes() {
    for &(l, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 4, 2)] {
        let base = small_model(l, nq, nkv);
        let rnd = ModelRandom::new(&base, 0xBA7C + l as u64);
        let (s, voc) = (base.dims.s(), 1usize << base.n_vocab_vars);
        let bsz = 4usize;
        // B sequences with DISTINCT tokens (genuinely different activation chains).
        let tokens_batch: Vec<Vec<usize>> =
            (0..bsz).map(|i| (0..s).map(|pos| (pos + 2 * i + 1) % voc).collect()).collect();

        let bout = resident_faithful_model_batched(&base, &tokens_batch, &rnd, true, b"gate");
        assert!(bout.all_verified, "batched prove verifies (L={l})");
        assert_eq!(bout.b, bsz);

        // Reference: B single-sequence proves, each with that sequence's tokens.
        let singles: Vec<FaithfulModelOutcome> = (0..bsz)
            .map(|i| {
                let mut mi = small_model(l, nq, nkv);
                mi.tokens = tokens_batch[i].clone();
                resident_faithful_model(&mi, &rnd, true, b"gate")
            })
            .collect();

        // (b1) per-seq ACTIVATION outputs bit-identical to the singles.
        for i in 0..bsz {
            assert_eq!(bout.logits[i], singles[i].logits, "seq {i} logits (L={l})");
            assert_eq!(bout.grad_logits[i], singles[i].grad_logits, "seq {i} grad_logits (L={l})");
            assert_eq!(bout.grad_x0[i], singles[i].grad_x0, "seq {i} grad_x0 (L={l})");
        }
        // (b2) summed WEIGHT gradients == Σ_b of the singles' weight gradients.
        let sum_vec = |get: &dyn Fn(&FaithfulModelOutcome) -> Vec<B>| -> Vec<B> {
            let mut acc = get(&singles[0]);
            for si in &singles[1..] {
                for (a, x) in acc.iter_mut().zip(get(si)) {
                    *a += x;
                }
            }
            acc
        };
        for li in 0..l {
            let want = sum_vec(&|o| o.attn_grad_wq[li].clone());
            assert_eq!(bout.attn_grad_wq_sum[li], want, "layer {li} Σ grad_Wq (L={l})");
        }
        assert_eq!(bout.grad_w_unemb_sum, sum_vec(&|o| o.grad_w_unemb.clone()), "Σ grad_W_unemb (L={l})");
        assert_eq!(bout.grad_e_sum, sum_vec(&|o| o.grad_e.clone()), "Σ grad_E (L={l})");

        // (c) weight-side H→D AMORTIZATION: batched < B × single (weights once).
        let single_h2d = singles[0].ledger.h2d_bytes;
        assert!(
            bout.ledger.h2d_bytes < bsz * single_h2d,
            "batched H→D {} must be < B×single {} (weights amortized, L={l})",
            bout.ledger.h2d_bytes,
            bsz * single_h2d
        );
        // and B=1 reproduces a single prove's per-seq claims exactly.
        let b1 = resident_faithful_model_batched(&base, &[tokens_batch[0].clone()], &rnd, true, b"gate");
        let mut m0 = small_model(l, nq, nkv);
        m0.tokens = tokens_batch[0].clone();
        let s0 = resident_faithful_model(&m0, &rnd, true, b"gate");
        assert_eq!(b1.logits[0], s0.logits, "B=1 logits == single (L={l})");
        assert_eq!(b1.grad_x0[0], s0.grad_x0, "B=1 grad_x0 == single (L={l})");
    }
}

/// RESIDENCY LEDGER GATE: across the WHOLE model, the resident path's D→H is
/// EXACTLY the sum-check round-polys (no O(2ⁿ) activation/adjoint re-crosses
/// between layers or blocks), the softmax reveals are non-zero and accounted
/// SEPARATELY, and the per-op path (round-tripping every inter-layer hand-off)
/// moves STRICTLY more total than the resident path — the round-trips
/// residency eliminates.
#[test]
fn faithful_model_ledger_shows_whole_model_residency() {
    for &(l, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 2, 2)] {
        let model = small_model(l, nq, nkv);
        let rnd = ModelRandom::new(&model, 0x1357 + l as u64);

        let res = resident_faithful_model(&model, &rnd, true, b"gate");
        let per = resident_faithful_model(&model, &rnd, false, b"gate");

        assert!(res.all_verified && per.all_verified, "both paths verify (L={l})");
        // Both paths compute bit-identical claims + outputs.
        assert_eq!(res.x2s, per.x2s, "A/B x2 mismatch");
        assert_eq!(res.logits, per.logits, "A/B logits mismatch");
        assert_eq!(res.grad_x0, per.grad_x0, "A/B grad_x0 mismatch");
        assert_eq!(res.grad_e, per.grad_e, "A/B grad_E mismatch");
        for (a, b) in res.claims.iter().zip(&per.claims) {
            assert_eq!(a.claimed_sum, b.claimed_sum, "A/B claim mismatch");
        }

        // Resident D→H = ONLY the round-polys of EVERY proved claim (3 GF(p²)
        // per round). No O(2ⁿ) buffer comes back across the whole model.
        assert_eq!(
            res.ledger.d2h_bytes,
            res.total_rounds * 3 * EXT_ELEM_BYTES,
            "resident whole-model D→H must be only the sum-check round-polys (L={l})"
        );
        // Softmax reveals are non-zero and accounted SEPARATELY (not in ledger).
        assert!(res.reveal_d2h_bytes > 0, "softmax reveals must be non-zero (L={l})");

        // The per-op path round-trips every inter-layer hand-off (D→H + H→D),
        // so it moves strictly more total than the resident path.
        assert!(
            per.ledger.total_bytes() > res.ledger.total_bytes(),
            "per-op must move strictly more than resident (L={l})"
        );
        // The per-op EXCESS is exactly the extra hand-off round-trips: resident
        // D→H stays only-round-polys, so all the extra D→H is hand-off downloads.
        assert!(per.ledger.d2h_bytes > res.ledger.d2h_bytes, "per-op adds hand-off D→H");
    }
}

/// TAMPER GATE: corrupting any single claimed sum makes that claim FAIL the
/// ordinary verifier — residency preserves soundness across the whole model.
#[test]
fn faithful_model_rejects_tampered_claim() {
    let model = small_model(2, 2, 2);
    let rnd = ModelRandom::new(&model, 0x99);
    let out = resident_faithful_model(&model, &rnd, true, b"gate");
    // Tamper the first attention forward claim (n_model_vars rounds).
    let rs = &out.claims[0];
    let mut vt = Transcript::new(b"faithful-attn-fwd");
    let tampered = rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, model.dims.n_model_vars, &rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != rs.f_final * rs.g_final).unwrap_or(true),
        "tampered claim must not verify"
    );
}

/// The production-dim build runs end-to-end at a small sequence (correctness is
/// owned by the gates above; this checks the real-shape hook wires up + every
/// claim verifies).
#[test]
fn faithful_model_prod_build_runs() {
    // real d_model/d_head/d_ff/heads, tiny seq + vocab for a fast test.
    let model = build_faithful_model(1, 1, 11, 6, 13, 32, 8, 2);
    let rnd = ModelRandom::new(&model, 0x24);
    let out = resident_faithful_model(&model, &rnd, true, b"prod");
    assert!(out.all_verified, "prod-dim faithful model must verify");
    assert!(out.reveal_d2h_bytes > 0);
}
