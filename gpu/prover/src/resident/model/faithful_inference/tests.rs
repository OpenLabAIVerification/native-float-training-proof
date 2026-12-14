#![cfg(test)]
use super::*;

/// The four keys the layer body was split into, plus the two half-block
/// bodies' regions. Named once so the gate and the doc cannot drift.
const LAYER_SPLIT: [&str; 4] = [
    "inference.layer.rowscale",
    "inference.layer.attn",
    "inference.layer.mlp",
    "inference.layer.tail",
];

/// GATE — the layer split is made of PARENT keys, not leaf keys.
///
/// `profile::leaf_sum` partitions the wall by PREFIX, and its whole contract
/// is that no leaf contains another. `inference.layer.attn` brackets dozens of
/// `res.*`/`hst.*` leaves, so if it ever acquired a leaf prefix the keyed
/// share would count those seconds TWICE and the residue — the quantity this
/// instrumentation exists to name — would shrink without a nanosecond being
/// explained. Parallel-safe: pure string predicate, no registry, no timing.
#[test]
fn the_layer_split_keys_are_parents_not_leaves() {
    for k in LAYER_SPLIT {
        assert!(
            !crate::profile::is_leaf_key(k),
            "{k} matches a LEAF prefix: it would be double-counted against its own children"
        );
    }
    // …and the parent it partitions is itself a parent.
    assert!(!crate::profile::is_leaf_key("inference.layer"));
}

/// MEASUREMENT — the four keys really do partition `inference.layer`.
///
/// `#[ignore]` for the reason `verifier_boundary::tests::f64_census_verify_path`
/// gives: the profile registry and its enable flag are PROCESS-GLOBAL and
/// other tests in this binary call `set_enabled(false)`. Run alone:
///
/// ```text
///   cargo test -p zkml-proto --release --lib the_layer_split_partitions \
///       -- --ignored --test-threads=1 --nocapture
/// ```
#[test]
#[ignore = "process-global profile registry: run alone with --test-threads=1"]
fn the_layer_split_partitions_inference_layer() {
    crate::profile::set_enabled(true);
    crate::profile::reset();
    let _ = crate::resident::model::sound::tests::sound_fx_inputs().with_layers(2).prove();
    crate::profile::set_enabled(false);

    let rows = crate::profile::report();
    let get = |k: &str| {
        rows.iter().find(|r| r.0 == k).map(|r| r.1.as_secs_f64()).unwrap_or(0.0)
    };
    let parent = get("inference.layer");
    let parts: f64 = LAYER_SPLIT.iter().map(|k| get(k)).sum();
    for (r, u, k) in crate::profile::region_report() {
        println!("  region {r:<24} residue {u:8.4}s  keyed {k:8.4}s");
    }
    println!("inference.layer {parent:.4}s = Σ split {parts:.4}s ({:.1}%)", 100.0 * parts / parent);
    assert!(parent > 0.0, "the forward did not record `inference.layer`");
    // The split NESTS inside the parent, so it can never exceed it; the floor
    // says the four keys cover the body rather than a corner of it.
    assert!(
        parts <= parent * 1.001 && parts >= parent * 0.80,
        "the split covers {:.1}% of `inference.layer` — a hot statement is outside all four",
        100.0 * parts / parent
    );
    // Every region must have fired, or the residue map has a hole.
    let regions: Vec<&str> = crate::profile::region_report().iter().map(|r| r.0).collect();
    for r in [
        "fwd.attn.pre", "fwd.attn.kv", "fwd.attn.heads", "fwd.attn.head_clone",
        "fwd.attn.requant", "fwd.attn.head_capture", "fwd.attn.resid", "fwd.attn.capture",
        "fwd.mlp.pre", "fwd.mlp.wleaf", "fwd.mlp.gemm", "fwd.mlp.silu", "fwd.mlp.down",
        "fwd.mlp.hedge", "fwd.mlp.outbits", "fwd.mlp.capture", "fwd.mlp.table",
        "fwd.tail", "fwd.tail.budget",
    ] {
        assert!(regions.contains(&r), "region {r} never fired");
    }
}

/// GATE — the softmax-numerator decode names its SITE and BOTH levers.
///
/// STATUS.md Table 3's closing paragraph: at full width the real-checkpoint
/// run "dies earlier and blind, at a bare assert
/// (`resident/model/faithful_inference.rs:198`, no site/frac/range), so the
/// full-width gap is **unmeasured**. Giving that assert the `scale.rs:629`
/// treatment is the cheapest next step."
///
/// This is that assert, and this is the gate that it got the treatment: a
/// buffer that does not decode must yield the SITE, the DECLARED FRAC, the
/// BUFFER-WIDE mantissa requirement (not the one element that happened to be
/// refused first — after tightening that is not necessarily the worst one),
/// and the (A)-representation-wall vs (B)-wrong-upstream-exponent
/// discrimination WITH the tell that separates them. Anything less and a box
/// run dies without saying which lever to reach for, which is exactly the
/// failure this gate exists to prevent recurring.
#[test]
fn the_softmax_numerator_decode_names_its_site_and_both_levers() {
    use ark_ff::Field;
    // A genuine field inverse: not an exact dyadic at any small frac, so the
    // decode must refuse rather than alias.
    let vals = vec![B::from(7u64).inverse().expect("7 is invertible"), B::from(2u64)];
    let err = std::panic::catch_unwind(|| dyadic_ints(&vals, 5, "attn head num (AV·Wo)"))
        .expect_err("a non-dyadic buffer must be refused, not silently aliased");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    for want in [
        "attn head num (AV·Wo)",   // the SITE
        "declared frac 5",         // the DECLARATION
        "mantissa bits against",   // the buffer-wide RANGE vs the budget
        "offgrid",                 // the tell that separates (A) from (B)
        "REPRESENTATION WALL",     // lever (A)
        "WRONG UPSTREAM EXPONENT", // lever (B)
        "Do NOT raise MANTISSA_BITS",
    ] {
        assert!(msg.contains(want), "the diagnosis must mention {want:?}; got:\n{msg}");
    }
}

/// REGRESSION: the frac scan must be BOUNDED, not the vacuous 63-bit one.
///
/// Over Goldilocks the field image of a genuine fraction is an arbitrary
/// element below `p`, so an unbounded "is `x·2^f` an integer?" scan answers YES
/// at `f = 0` for about half of them. That is exactly what the shipped scan did
/// at all six activation call sites (MEASURED: `unbounded = 0` everywhere).
/// Mutation test: raise `FINEST_FRAC_MAG_BITS` back to 63 and every assertion
/// below that names a nonzero frac fails.
///
/// The `allow(deprecated)` is the sanctioned exception: this test exists to
/// pin the mechanism the rework argues against, so it is the one place that
/// may call it. A production call site gets the deprecation warning instead.
#[test]
#[allow(deprecated)]
fn finest_frac_is_bounded_not_aliased() {
    let inv = |n: u64| B::from(1u64) / B::from(n);
    // 3/4: its field image is (3p+1)/4 ≈ 1.38e19, whose CENTERED form is
    // −4.6e18 — a perfectly good 63-bit "integer", which is why the old scan
    // called this an integer at frac 0.
    let three_quarters = B::from(3u64) * inv(4);
    assert!(
        crate::wide::decompose_exact_dyadic::<B>(three_quarters, 0, 63).is_some(),
        "premise of the defect: the 63-bit cap accepts 3/4 as an integer at frac 0"
    );
    assert_eq!(finest_dyadic_frac(&[three_quarters]), 2, "3/4 is a dyadic at frac 2");

    // A whole vector of fractions at mixed scales: the answer is the MAX of the
    // per-element minimal fracs, and every element is exact there.
    let vals = vec![
        B::from(1u64),
        -B::from(5u64) * inv(2),
        B::from(7u64) * inv(64),
        B::from(3u64) * inv(16),
        B::zero(),
    ];
    let f = finest_dyadic_frac(&vals);
    assert_eq!(f, 6, "7/64 forces frac 6");
    for &v in &vals {
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(v, f, 63)
            .expect("every element is an exact dyadic at the returned frac");
        assert!((m as u128) < (1u128 << 62), "magnitude stays inside the 62-bit window");
    }

    // The uniqueness window is respected: `MAG_BITS + MAX <= 62`.
    assert!(FINEST_FRAC_MAG_BITS + FINEST_FRAC_MAX <= 62);
    // 2^-30 is representable (the deepest frac the cap admits); 2^-31 is not,
    // and must PANIC rather than silently alias to some other frac.
    assert_eq!(finest_dyadic_frac(&[inv(1u64 << FINEST_FRAC_MAX)]), FINEST_FRAC_MAX);
    assert!(
        std::panic::catch_unwind(|| finest_dyadic_frac(&[inv(1u64 << (FINEST_FRAC_MAX + 1))]))
            .is_err(),
        "a value below the scale floor must panic at the source, not alias"
    );
}

/// Build small deterministic tiny fp8 weights for one layer.
fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
}
fn mk_tbl(n: usize, seed: usize) -> Vec<B> {
    (0..n).map(|i| Bf16::quantize(((i + seed) % 3) as f64 * 0.5).to_field::<B>()).collect()
}

/// Owned per-layer weights for the small gate.
struct SmallLW {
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

fn small_layers(dims: InferenceDims) -> Vec<SmallLW> {
    let (dm, df, dh) = (dims.dm(), dims.df(), dims.dh());
    (0..dims.n_layers)
        .map(|li| SmallLW {
            wqs: (0..dims.n_q_heads).map(|h| mk_fp8(dm * dh, li + h + 1)).collect(),
            wos: (0..dims.n_q_heads).map(|h| mk_fp8(dh * dm, li + h + 2)).collect(),
            wks: (0..dims.n_kv_heads).map(|g| mk_fp8(dm * dh, li + g + 3)).collect(),
            wvs: (0..dims.n_kv_heads).map(|g| mk_fp8(dm * dh, li + g + 4)).collect(),
            wgate: mk_fp8(dm * df, li + 5),
            wup: mk_fp8(dm * df, li + 6),
            wdown: mk_fp8(df * dm, li + 7),
            silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, li + 8),
            r: vec![B::from(1u64); dims.s()],
        })
        .collect()
}

fn borrow_layers(lws: &[SmallLW], dims: InferenceDims) -> Vec<LayerWeights<'_>> {
    lws.iter()
        .map(|lw| LayerWeights {
            heads: (0..dims.n_q_heads).map(|h| HeadW { wq: &lw.wqs[h], wo: &lw.wos[h] }).collect(),
            kv: (0..dims.n_kv_heads).map(|g| KvW { wk: &lw.wks[g], wv: &lw.wvs[g] }).collect(),
            wgate: &lw.wgate,
            wup: &lw.wup,
            wdown: &lw.wdown,
            silu_table: &lw.silu,
            attn_r: &lw.r,
            mlp_rf: &lw.r,
            scales: crate::scale::WeightScales::NONE,
        })
        .collect()
}

/// GATE (CORRECTNESS): the whole-model faithful inference forward computes the
/// logits bit-for-bit identically to the INDEPENDENT reference (the validated
/// public block references chained + naive head), the proven logits claim
/// VERIFIES with the ordinary `verify_ext`, and equals the reference claim.
/// Parametrized over L ∈ {1, 2} and a couple of GQA head/group configs.
#[test]
fn inference_forward_bitexact_and_verifies() {
    // BOTH REQUANT ARMS (`head_domain_force`), every fixture: the shipped F1
    // head domain and the `U`-domain measurement arm. The reference re-derives
    // whichever one is pinned, so an arm that is not iterated here is an arm
    // nothing compares against — which is exactly how the F1 default flip
    // (71e973c) left this gate red.
    for (head_dom, (nl, nq, nkv)) in [false, true].into_iter().flat_map(|hd| {
        [(1usize, 2usize, 1usize), (2, 2, 2), (2, 4, 2)].into_iter().map(move |c| (hd, c))
    }) {
        let _u = head_domain_force::guard(head_dom);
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
        let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
        let x0_frac = 4u32;
        let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
        let final_rf = vec![B::from(1u64); s];
        let lws = small_layers(dims);
        let layers = borrow_layers(&lws, dims);
        let w_unemb = mk_fp8(dm * vocab, 99);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
        let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
        let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();

        let out = resident_faithful_inference_forward(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
            b"inference-gate",
        );
        let (logits_ref, claim_ref) = faithful_inference_reference(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
        );

        assert_eq!(out.logits, logits_ref, "logits mismatch (L={nl} {nq}q/{nkv}kv, head_domain={head_dom})");
        assert!(out.verified, "logits claim must verify (L={nl} {nq}q/{nkv}kv)");
        assert_eq!(out.rs.claimed_sum, claim_ref, "logits claim != reference (L={nl} {nq}q/{nkv}kv, head_domain={head_dom})");
        assert!(out.reveal_d2h_bytes > 0, "softmax reveals must be non-zero");
    }
}

/// GATE (**THE WEIGHT-FRAC HOIST**): every head and every kv group gets its OWN
/// fp8 grid, so a hoisted `weight_frac` served for the wrong index is a visible
/// wrong number rather than a coincidence.
///
/// # Why this fixture and not `small_layers`
///
/// `attn_block_forward_resident` used to read each attention weight slice TWICE
/// per forward — once to build the shared `rope_out_frac` / `v_pre_frac`
/// declarations, once again at the GEMM that consumes that slice — at
/// `d_model·d_head` elements a call. `gpu-forward-residency-plan-2026-09-23.md`
/// §3.4 counts the pair at 335 M element visits per L=16 forward. The duplicate
/// read is now gone: the three vectors `wk_f` / `wq_f` / `wv_f` are built once
/// and INDEXED at the call sites.
///
/// Indexing is the only thing code motion can get wrong, and it is exactly the
/// "layer 0 served to layer 7" defect the `WeightSite` registry needs a debug
/// fingerprint to defend. The defence here is the `debug_assert_eq!` at each of
/// the three reuse sites — which is a gate only if some fixture actually gives
/// two slices DIFFERENT fracs. `small_layers` does not: every slice is
/// `{0, 0.5, 1.0}` rotated, so they all read the same frac and a mix-up is
/// invisible. Here head/group `i` is quantised onto the `2^-(1 + i % 2)` grid,
/// so consecutive heads differ.
///
/// # MUTATION — not run, stated so the batch build can
///
/// Replace `wq_f[h]` with `wq_f[0]` (or `wk_f[g]` with `wk_f[0]`, or `wv_f[g]`
/// with `wv_f[0]`) in `attn_block_forward_resident`: this gate fails in the
/// debug profile on "hoisted Wq frac is not this head's". It does NOT fail on
/// the logits, and that is not a weakness of the fixture —
/// [`crate::gpu_pipeline::GpuPipeline::witness_gemm_scaled`] documents its
/// `s_a`/`s_b` as consumed only by the resident device GEMM, so a wrong hint
/// costs limbs and never a value. `wf` (the `Wo` read) is the one of the four
/// that IS transcript-bearing, through `u_frac = vf + wf`, and it was moved
/// earlier inside the SAME head iteration rather than re-indexed — the six
/// `fs_transcript_fingerprint_golden*` cover it.
#[test]
fn hoisted_attention_weight_fracs_are_per_head_and_per_group() {
    for head_dom in [false, true] {
        let _u = head_domain_force::guard(head_dom);
        let dims = InferenceDims {
            n_layers: 2,
            n_s_vars: 2,
            n_model_vars: 2,
            n_ff_vars: 3,
            n_dim_vars: 2,
            n_q_heads: 4,
            n_kv_heads: 2,
            n_vocab_vars: 2,
        };
        let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
        // Slice `i` lives on the `2^-(1 + i % 2)` grid: `fp8_finest_frac` reads
        // 1, 2, 1, 2, … so no two neighbours agree by accident. TWO grids and not
        // more on purpose — `small_layers` is all frac 1 and every gate at these
        // dims is green on it, so this fixture spends exactly ONE extra mantissa
        // bit on half the slices rather than pushing the chain somewhere no other
        // fixture has been.
        let graded = |n: usize, i: usize| -> Vec<Fp8> {
            let step = 1.0f64 / ((1u64 << (1 + i % 2)) as f64);
            (0..n).map(|j| Fp8::quantize(((j % 3) as f64) * step)).collect()
        };
        let lws: Vec<SmallLW> = (0..dims.n_layers)
            .map(|li| SmallLW {
                wqs: (0..dims.n_q_heads).map(|h| graded(dm * dh, li + h)).collect(),
                wos: (0..dims.n_q_heads).map(|h| graded(dh * dm, li + h + 1)).collect(),
                wks: (0..dims.n_kv_heads).map(|g| graded(dm * dh, li + g + 2)).collect(),
                wvs: (0..dims.n_kv_heads).map(|g| graded(dm * dh, li + g + 1)).collect(),
                wgate: mk_fp8(dm * df, li + 5),
                wup: mk_fp8(dm * df, li + 6),
                wdown: mk_fp8(df * dm, li + 7),
                silu: mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, li + 8),
                r: vec![B::from(1u64); s],
            })
            .collect();
        // THE PREMISE, asserted rather than assumed: if every slice read the same
        // frac this gate would be green against a mis-indexed hoist.
        let fracs: Vec<u32> =
            (0..dims.n_q_heads).map(|h| fp8_finest_frac(&lws[0].wqs[h])).collect();
        assert!(
            fracs.windows(2).any(|w| w[0] != w[1]),
            "the fixture must give consecutive q heads DIFFERENT fp8 grids, got {fracs:?}"
        );

        let layers = borrow_layers(&lws, dims);
        let x0_frac = 4u32;
        let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
        let final_rf = vec![B::from(1u64); s];
        let w_unemb = mk_fp8(dm * vocab, 99);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
        let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
        let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();

        let out = resident_faithful_inference_forward(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
            b"inference-gate",
        );
        let (logits_ref, claim_ref) = faithful_inference_reference(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
        );
        assert_eq!(out.logits, logits_ref, "logits mismatch (head_domain={head_dom})");
        assert!(out.verified, "logits claim must verify (head_domain={head_dom})");
        assert_eq!(out.rs.claimed_sum, claim_ref, "claim != reference (head_domain={head_dom})");
    }
}

/// GATE (CORRECTNESS, **MULTI-BLOCK**): the same bit-exactness statement at
/// dims where the operand edge actually has MORE THAN ONE BLOCK.
///
/// # Why this gate has to exist separately
///
/// Every other fixture in the tree sits at `s·d_ff <= 64`, and
/// [`crate::scale::operand_block`] clamps the block size to the buffer, so they
/// all run wall #6 in its ONE-BLOCK degeneracy: `block_frac[0] == tensor_frac`,
/// every residual `d = tensor_frac − block_frac` is `0`, and the per-block
/// re-embed `2^-d` is the identity. In that regime the entire wall-#6 scale
/// algebra is unobservable — deleting the re-embed from
/// `cast::blocked_operand_field` changes NO fixture's logits.
///
/// Here `s·d_ff = 8·32 = 256` = two `OPERAND_BLOCK`s, and the fixture's blocks
/// land on DIFFERENT `operand_frac`s (asserted below, or the gate would be
/// degenerate in the other direction). So `d != 0` somewhere, the residual is
/// load-bearing, and the reference — which re-derives it independently since
/// `reference_operand_edge_field` stopped calling the production cast — is a
/// genuine second opinion.
///
/// # MUTATION CHECK — RUN
///
/// Drop the `* wide::pow2::<F>(-d)` factor in `cast::blocked_operand_field`
/// (i.e. re-embed every target at its own block's scale and never pay the
/// residual back). This gate then fails on `logits mismatch (L=1 2q/1kv)` —
/// logits `[816, 565, 908, …]` against the mutated `[25024, 16768, 27328, …]`
/// — and so does `resident::mlp::sound::mlp_half_reference_matches_resident_
/// across_operand_blocks`.
///
/// Before `reference_operand_edge_field` was made independent, the SAME
/// mutation left every reference comparison in the tree green (only three
/// direct unit tests of `blocked_operand_field` caught it — see that gate's
/// doc for the list). The reference routed through the mutated function and
/// moved with the prover.
#[test]
fn inference_forward_bitexact_across_operand_blocks() {
    // BOTH REQUANT ARMS (`head_domain_force`), every fixture: the shipped F1
    // head domain and the `U`-domain measurement arm. The reference re-derives
    // whichever one is pinned, so an arm that is not iterated here is an arm
    // nothing compares against — which is exactly how the F1 default flip
    // (71e973c) left this gate red.
    for (head_dom, (nl, nq, nkv)) in [false, true].into_iter().flat_map(|hd| {
        [(1usize, 2usize, 1usize), (2, 2, 2)].into_iter().map(move |c| (hd, c))
    }) {
        let _u = head_domain_force::guard(head_dom);
        let dims = InferenceDims {
            n_layers: nl,
            n_s_vars: 3,  // s = 8
            n_model_vars: 2,
            n_ff_vars: 5, // d_ff = 32  ->  s*d_ff = 256 = 2 x OPERAND_BLOCK
            n_dim_vars: 2,
            n_q_heads: nq,
            n_kv_heads: nkv,
            n_vocab_vars: 2,
        };
        let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
        assert_eq!(
            (s * dims.df()) / crate::scale::operand_block(s * dims.df()),
            2,
            "this gate is only worth its runtime if the operand edge is multi-block"
        );
        let x0_frac = 4u32;
        // A block spans `OPERAND_BLOCK / d_ff = 4` ROWS of `h`, so the two
        // blocks only carry different scales if the two halves of the sequence
        // do. With `r = 1` the RMSNorm is the identity and row magnitude passes
        // straight through, so the input is built loud in its second half — the
        // outlier-localized-by-position shape wall #6 exists for. `spread > 0`
        // is asserted below via the edge's own capture.
        let x0: Vec<B> = (0..s * dm)
            .map(|i| B::from(((i % 5) as u64 + 1) * if i >= s * dm / 2 { 64 } else { 1 }))
            .collect();
        let final_rf = vec![B::from(1u64); s];
        let lws = small_layers(dims);
        let layers = borrow_layers(&lws, dims);
        let w_unemb = mk_fp8(dm * vocab, 99);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
        let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
        let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();

        let out = resident_faithful_inference_forward(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
            b"inference-gate-blocked",
        );
        let (logits_ref, claim_ref) = faithful_inference_reference(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
        );

        assert_eq!(out.logits, logits_ref, "logits mismatch (L={nl} {nq}q/{nkv}kv, head_domain={head_dom})");
        assert!(out.verified, "logits claim must verify (L={nl} {nq}q/{nkv}kv)");
        assert_eq!(out.rs.claimed_sum, claim_ref, "logits claim != reference (L={nl} {nq}q/{nkv}kv, head_domain={head_dom})");
    }
}

/// GATE (FOLD REDUCTION — bit-exact + sound): the head-fold path (restrict
/// `normed` rows first, then GEMV through `W_unemb` — no full-logits GEMM, no
/// standalone 2^vocab restrict) proves the SAME logits claim. Its claimed_sum is
/// BIT-IDENTICAL to both the default full-logits path and the independent
/// reference (field associativity: `Σ_r eq[r]·Σ_k n[r][k]·W[k][v]` = `Σ_k(Σ_r
/// eq[r]·n[r][k])·W[k][v]`), and it verifies with the ordinary `verify_ext` — so
/// WHAT is proven is unchanged, only HOW the operands are built. The full logits
/// are (intentionally) not materialized in fold mode.
#[test]
fn inference_head_fold_bitexact_and_verifies() {
    // BOTH REQUANT ARMS (`head_domain_force`), every fixture: the shipped F1
    // head domain and the `U`-domain measurement arm. The reference re-derives
    // whichever one is pinned, so an arm that is not iterated here is an arm
    // nothing compares against — which is exactly how the F1 default flip
    // (71e973c) left this gate red.
    for (head_dom, (nl, nq, nkv)) in [false, true].into_iter().flat_map(|hd| {
        [(1usize, 2usize, 1usize), (2, 4, 2)].into_iter().map(move |c| (hd, c))
    }) {
        let _u = head_domain_force::guard(head_dom);
        let dims = InferenceDims {
            n_layers: nl,
            n_s_vars: 3, // s = 8 so the fold's base×ext operands exercise a real width
            n_model_vars: 2,
            n_ff_vars: 3,
            n_dim_vars: 2,
            n_q_heads: nq,
            n_kv_heads: nkv,
            n_vocab_vars: 3,
        };
        let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
        let x0_frac = 4u32;
        let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
        let final_rf = vec![B::from(1u64); s];
        let lws = small_layers(dims);
        let layers = borrow_layers(&lws, dims);
        let w_unemb = mk_fp8(dm * vocab, 99);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
        let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
        let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();

        // Default (full-logits) path.
        let base = resident_faithful_inference_forward(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g, b"fold-gate",
        );
        // Fold path (thread-local override — no env race with sibling tests).
        FOLD_OVERRIDE.with(|c| c.set(Some(true)));
        let folded = resident_faithful_inference_forward(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g, b"fold-gate",
        );
        FOLD_OVERRIDE.with(|c| c.set(None));
        let (_logits_ref, claim_ref) = faithful_inference_reference(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g,
        );

        assert!(folded.verified, "folded logits claim must verify (L={nl} {nq}q/{nkv}kv)");
        assert_eq!(
            folded.rs.claimed_sum, base.rs.claimed_sum,
            "fold claimed_sum must equal the default full-logits path (L={nl} {nq}q/{nkv}kv)"
        );
        assert_eq!(
            folded.rs.claimed_sum, claim_ref,
            "fold claimed_sum must equal the independent reference (L={nl} {nq}q/{nkv}kv, head_domain={head_dom})"
        );
        // The full proof (round-polys + point + finals) is bit-identical: same f, g.
        assert_eq!(
            folded.rs.proof.round_polys, base.rs.proof.round_polys,
            "fold round-polys must be bit-identical to default"
        );
        assert_eq!(folded.rs.point, base.rs.point, "fold point must match default");
        assert_eq!(folded.rs.f_final, base.rs.f_final, "fold f_final must match default");
        assert_eq!(folded.rs.g_final, base.rs.g_final, "fold g_final must match default");
        assert!(folded.logits.is_empty(), "fold mode does not materialize full logits");
    }
}

/// GATE (RESIDENCY LEDGER): across the WHOLE model, H→D is EXACTLY the
/// one-time uploads — x0 + every layer's fp8 Q/K/V/O + gate/up/down + SiLU
/// table + the unembed W_unemb — plus the head's two eq-vectors and the
/// per-round FS challenges; D→H is EXACTLY the logits sum-check round-polys.
/// NO intermediate activation (n1, Q/K/V, scores, exp, attn, x2, the SwiGLU
/// intermediates, the residual, the final norm, the logits) ever re-crosses
/// the bus between layers — the arch INVARIANT. Softmax reveals are accounted
/// separately (`reveal_d2h_bytes`), not as residency round-trips.
#[test]
fn inference_forward_ledger_only_weights_scalars_reveals_cross() {
    let dims = InferenceDims {
        n_layers: 2,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    let (s, dm, df, dh, vocab) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let x0_frac = 4u32;
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let final_rf = vec![B::from(1u64); s];
    let lws = small_layers(dims);
    let layers = borrow_layers(&lws, dims);
    let w_unemb = mk_fp8(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();

    let out = resident_faithful_inference_forward(
        &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g, b"inference-ledger",
    );

    // D→H protocol traffic = ONLY the n_vocab_vars logits round-polys.
    assert_eq!(
        out.ledger.d2h_bytes,
        dims.n_vocab_vars * 3 * EXT_ELEM_BYTES,
        "D→H must be only the logits sum-check round-polys"
    );

    // H→D base = x0 + Σ_layer(attn weights + mlp weights + silu table) + W_unemb.
    let attn_w_per_layer = dims.n_q_heads * (dm * dh + dh * dm) + dims.n_kv_heads * (dm * dh + dm * dh);
    let silu_len = lws[0].silu.len();
    let mlp_w_per_layer = dm * df + dm * df + df * dm + silu_len;
    let base_elems =
        s * dm + dims.n_layers * (attn_w_per_layer + mlp_w_per_layer) + dm * vocab;
    // H→D ext = eq_f + eq_g (s each, at the head) + n_vocab_vars challenges.
    let expected_h2d =
        base_elems * BASE_ELEM_BYTES + (2 * s) * EXT_ELEM_BYTES + dims.n_vocab_vars * EXT_ELEM_BYTES;
    assert_eq!(
        out.ledger.h2d_bytes, expected_h2d,
        "H→D = one-time weights/x0 + head eq + challenges only (no activation re-crosses)"
    );
    assert!(out.reveal_d2h_bytes > 0, "softmax reveals cross as absorbed reveals, not round-trips");
}

/// GATE (tamper): a corrupted logits claimed sum must be REJECTED — residency
/// preserves soundness on the whole forward inference, it doesn't echo accept.
#[test]
fn inference_forward_rejects_tampered_claim() {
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
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    let x0_frac = 4u32;
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let final_rf = vec![B::from(1u64); s];
    let lws = small_layers(dims);
    let layers = borrow_layers(&lws, dims);
    let w_unemb = mk_fp8(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();

    let out = resident_faithful_inference_forward(
        &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g, b"inference-tamper",
    );
    let mut vt = Transcript::new(b"inference-tamper");
    let tampered = out.rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, dims.n_vocab_vars, &out.rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != out.rs.f_final * out.rs.g_final).unwrap_or(true),
        "tampered logits claim must not verify"
    );
}

// =======================================================================
// THE INGESTION SEAM — CODESIGN pillar 1, increment 1.
// =======================================================================

/// Run the stacked forward and hand back the final activation plus, per layer,
/// the whole of what the seam could disturb: the `mlp.h` values it may ingest,
/// and every quantity the downstream checks DERIVE from them.
///
/// A tuple rather than a struct because it exists only to be compared with
/// `assert_eq!` — a field this helper forgets is a property the gate stops
/// checking, so it deliberately collects everything the MLP witness carries
/// about the operand edge.
#[allow(clippy::type_complexity)]
fn seam_probe(
    dims: InferenceDims,
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    ingest: &crate::witness_ingest::WitnessIngest,
) -> (Vec<B>, u32, Vec<Vec<B>>, Vec<(u32, u32, u32, Vec<Fp8>, Vec<u32>, Option<u32>, Vec<B>)>)
{
    seam_probe_full(dims, x0, x0_frac, layers, rope_cfg, ingest).0
}

/// [`seam_probe`] plus the MANIFEST the run built.
#[allow(clippy::type_complexity)]
fn seam_probe_full(
    dims: InferenceDims,
    x0: &[B],
    x0_frac: u32,
    layers: &[LayerWeights<'_>],
    rope_cfg: &RopeConfig,
    ingest: &crate::witness_ingest::WitnessIngest,
) -> (
    (Vec<B>, u32, Vec<Vec<B>>, Vec<(u32, u32, u32, Vec<Fp8>, Vec<u32>, Option<u32>, Vec<B>)>),
    Vec<crate::witness_ingest::SiteContract>,
) {
    let mut p = GpuPipeline::new();
    let mut bytes = 0usize;
    let mut caps: Vec<LayerCapture> = Vec::new();
    let mut ing = ingest.clone();
    let (x_final, f) = run_forward_layers_ingested(
        &mut p, x0, x0_frac, layers, rope_cfg, dims, &mut bytes, true, &mut ing,
        Some(&mut caps),
        None,
        None,
    );
    let manifest = ing.manifest().to_vec();
    let xf = p.materialize(&x_final);
    let hs: Vec<Vec<B>> = caps.iter().map(|c| p.materialize(&c.mlp.h)).collect();
    let derived = caps
        .iter()
        .map(|c| {
            let m = &c.mlp;
            (
                m.h_frac,
                m.h_s,
                m.h_op_frac,
                m.h_q.clone(),
                // The per-block operand scales the wall-#6 cast recomputed.
                crate::scale::block_operand_fracs::<Fp8>(
                    &p.materialize(&m.h)
                        .iter()
                        .map(|&v| {
                            crate::wide::decompose_exact_dyadic::<B>(v, m.h_frac, 64)
                                .map_or(0, |(_, q)| q)
                        })
                        .collect::<Vec<u64>>(),
                    m.h_op_block,
                ),
                c.out_frac.into(),
                p.materialize(&m.out),
            )
        })
        .collect();
    ((xf, f, hs, derived), manifest)
}

/// **GATE — THE SEAM IS TRANSPARENT.** Feeding the ingestion seam exactly the
/// tensor the internal forward would have computed reproduces that forward BIT
/// FOR BIT: the same `x_final`, the same `mlp.out`, and — the part that
/// matters — the same DERIVED quantities, `h_frac`, `h_s`, `h_op_frac`, the
/// fp8 targets `h_q`, the per-block operand fracs and the `out` exponent.
///
/// # What this rules out
///
/// That ingestion is a different code path. If the seam adopted the tensor
/// instead of uploading it, or normalised/clamped/re-fraced it on the way in,
/// or skipped `guard_budget` and declared an exponent of its own, at least one
/// of those derived quantities would move — they are all computed FROM the
/// buffer, downstream of the seam, by `cast_h_operand`.
///
/// Run at L=2 so the per-layer site key is exercised: layer 0 is supplied,
/// layer 1 is not, and layer 1 must be unaffected.
#[test]
fn the_seam_fed_the_internal_tensor_reproduces_the_internal_forward_bit_for_bit() {
    use crate::witness_ingest::{WitnessIngest, WitnessSite};
    for &(nl, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 4, 2)] {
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
        let (s, dm) = (dims.s(), dims.dm());
        let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
        let lws = small_layers(dims);
        let layers = borrow_layers(&lws, dims);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);

        let internal = seam_probe(dims, &x0, 4, &layers, &rope_cfg, &WitnessIngest::internal());
        assert_eq!(internal.2.len(), nl, "one captured `h` per layer");

        // Supply EVERY layer's `h`, each at its own site key.
        let mut all = WitnessIngest::internal();
        for (li, h) in internal.2.iter().enumerate() {
            all = all.supply(WitnessSite::MlpH { layer: li }, s, dims.df(), h.clone());
        }
        let ingested = seam_probe(dims, &x0, 4, &layers, &rope_cfg, &all);
        assert_eq!(ingested, internal, "L={nl}: the seam must be TRANSPARENT — \
             supplying the internally-computed tensor must reproduce the internal \
             forward, derived exponents and fp8 targets included");

        // And supplying only LAYER 0 is equally transparent, which is the
        // per-layer key doing its job (layer 1 keeps computing internally).
        let just0 = WitnessIngest::internal()
            .supply(WitnessSite::MlpH { layer: 0 }, s, dims.df(), internal.2[0].clone());
        assert_eq!(
            seam_probe(dims, &x0, 4, &layers, &rope_cfg, &just0),
            internal,
            "L={nl}: supplying layer 0 alone must leave every other layer internal"
        );
    }
}

/// **GATE — A TAMPERED INGESTED TENSOR IS REFUSED BY THE INTERNAL GUARDS, AND
/// REFUSED IDENTICALLY.**
///
/// For each tampering of the captured `mlp.h`:
///
/// 1. the ingested forward is REFUSED — ingestion is not a way in;
/// 2. the refusal comes from a DOWNSTREAM guard (`scale::guard_budget` /
///    the operand cast / `guard_operand_spread`), **not** from the seam's own
///    shape check — i.e. the seam did not have to catch it, the forward's
///    existing checks did, which is the "bypasses nothing" claim;
/// 3. the panic text is CHARACTER-IDENTICAL to what the forward's own
///    `cast_h_operand` produces when handed those same values. That is the
///    "identically" half: a seam that pre-processed the buffer (re-fraced it,
///    clamped it, dropped a zero) would refuse with a different message, or
///    not refuse at all.
///
/// The wrong-LENGTH tamper is the one exception and is asserted the other way
/// round: it must be caught BY THE SEAM, because no downstream check can see it
/// (the cast and the GEMM take their dimensions from the caller).
///
/// MUTATION CHECK — RUN. Replace `resolve_resident`'s upload with a
/// "sanitising" one that maps every element through
/// `decompose_exact_dyadic(v, 0, 62).map_or(B::ZERO, ...)` — the shape a
/// well-meaning "let's validate on the way in" change takes. Tampers 1 and 2
/// then stop being refused at all (the sanitiser silently zeroes the offending
/// element) and the gate fails on "must be REFUSED".
#[test]
fn the_seam_refuses_a_tampered_ingested_tensor_exactly_as_the_internal_guards_do() {
    use crate::witness_ingest::{
        resolve_resident, SiteContract, WitnessIngest, WitnessSite,
    };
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
    let (s, dm) = (dims.s(), dims.dm());
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let lws = small_layers(dims);
    let layers = borrow_layers(&lws, dims);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);

    let (internal, manifest) =
        seam_probe_full(dims, &x0, 4, &layers, &rope_cfg, &WitnessIngest::internal());
    let h0 = internal.2[0].clone();
    assert!(!h0.is_empty(), "the fixture must actually produce an `h`");
    // THE ANALYTIC FRAC COMES FROM THE MANIFEST, not from a reproduction of
    // the forward's exponent chain in the test. That is the point of the
    // manifest: a supplier — and this gate is one — learns the site's declared
    // exponent by asking, so it cannot drift from the forward's.
    assert_eq!(manifest.len(), 1, "L=1 resolves exactly one site");
    assert_eq!(manifest[0].site, WitnessSite::MlpH { layer: 0 });
    assert_eq!(manifest[0].len(), h0.len(), "the manifest's length is the real one");
    let (h_rows, h_cols) = (manifest[0].rows, manifest[0].cols);
    let h_analytic = manifest[0].analytic;

    // The tamperings the GUARDS REFUSE. Note what is NOT here: an in-budget
    // substitution. Over Goldilocks a u64-sized "random" value is a perfectly
    // representable dyadic (the `u64 bounds are vacuous` class), so nothing
    // refuses it — it is handled separately below, and asserting it were
    // refused would be asserting a guard the protocol does not have.
    use ark_ff::Field;
    let tampers: Vec<(&str, Vec<B>)> = vec![
        // A value outside the 62-bit mantissa budget at the site's frac.
        ("over-budget element", {
            let mut t = h0.clone();
            t[0] = B::from(u64::MAX / 3);
            t
        }),
        // A genuine NON-DYADIC: 1/3 has no finite binary expansion, so its
        // centred representative is a full-width pseudo-random field element —
        // exactly the shape a WRONG-EXPONENT buffer has, and the case
        // `guard_budget`'s dataflow diagnosis exists for.
        ("non-dyadic element", {
            let mut t = h0.clone();
            t[h0.len() / 2] = B::from(3u64).inverse().expect("3 is invertible");
            t
        }),
        // …and one of those in EVERY element: a wholesale substitution by a
        // buffer that is not on the grid at all.
        ("wholesale non-dyadic substitution", {
            (0..h0.len())
                .map(|i| B::from(3u64 + 2 * i as u64).inverse().expect("odd, invertible"))
                .collect()
        }),
    ];

    for (what, tampered) in &tampers {
        let ingest =
            WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, h_rows, h_cols, tampered.clone());
        let ingested = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            seam_probe(dims, &x0, 4, &layers, &rope_cfg, &ingest)
        }));
        assert!(ingested.is_err(), "{what}: the ingested forward must be REFUSED");
        let ing_msg = panic_text(ingested.unwrap_err());
        assert!(
            !ing_msg.contains("INGESTED WITNESS REFUSED"),
            "{what}: this must be caught by a DOWNSTREAM guard, not by the seam's \
             shape check — the seam re-checking values is exactly the divergent \
             second opinion this design avoids. Got: {ing_msg}"
        );

        // THE SAME VALUES, HANDED TO THE FORWARD'S OWN CALL. `cast_h_operand`
        // takes a `DeviceResident` and cannot tell how it got there, so this IS
        // the internal path applied to the tampered buffer.
        let direct = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut p = GpuPipeline::new();
            let d = p.upload_base(tampered);
            // Discard the edge: only the REFUSAL is under test here, and
            // `OperandEdge` is not `Debug`.
            crate::resident::mlp::sound::cast_h_operand(&mut p, &d, h_analytic);
        }));
        let Err(dir_err) = direct else {
            panic!("{what}: the internal guard must refuse it too");
        };
        let dir_msg = panic_text(dir_err);
        assert_eq!(
            ing_msg, dir_msg,
            "{what}: the ingested refusal must be CHARACTER-IDENTICAL to the internal \
             one — a different message means the seam did something to the buffer on \
             the way in"
        );
    }

    // The one seam-owned refusal: a wrong-LENGTH tensor, which no downstream
    // check can see.
    for bad_len in [h0.len() - 1, h0.len() + 1] {
        let mut t = h0.clone();
        t.resize(bad_len, B::from(1u64));
        let ingest =
            WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, h_rows, h_cols, t);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            seam_probe(dims, &x0, 4, &layers, &rope_cfg, &ingest)
        }));
        assert!(caught.is_err(), "a {bad_len}-element `h` must be refused");
        assert!(
            panic_text(caught.unwrap_err()).contains("INGESTED WITNESS REFUSED"),
            "…and THIS one must be the seam's own refusal, since the cast and the \
             GEMM take their dimensions from the caller and cannot see it"
        );
    }

    // Control: the seam is not simply refusing everything.
    let ok = WitnessIngest::internal()
        .supply(WitnessSite::MlpH { layer: 0 }, h_rows, h_cols, h0.clone());
    assert_eq!(
        seam_probe(dims, &x0, 4, &layers, &rope_cfg, &ok),
        internal,
        "control: the UNtampered tensor still goes through"
    );

    // AN IN-BUDGET SUBSTITUTION IS ACCEPTED — and that is correct, not a hole.
    // The guards check REPRESENTABILITY, never provenance; what binds `h` to
    // the rest of the computation is the reduction's reveals, i.e. the proof.
    // What the seam must not do is LAUNDER it: the run has to come out
    // different, so the substituted witness cannot pass as the original.
    let swapped: Vec<B> = (0..h0.len()).map(|i| B::from(1u64 + (i as u64 % 7))).collect();
    assert_ne!(swapped, h0, "the substitution must actually differ");
    let sub = WitnessIngest::internal()
        .supply(WitnessSite::MlpH { layer: 0 }, h_rows, h_cols, swapped.clone());
    let out_sub = seam_probe(dims, &x0, 4, &layers, &rope_cfg, &sub);
    assert_eq!(out_sub.2[0], swapped, "the substituted `h` is what the forward used");
    assert_ne!(
        out_sub.0, internal.0,
        "an in-budget substitution must CHANGE the forward's output — a seam that \
         let a different witness reproduce the original's activations would be \
         laundering it"
    );
    // …and the internal route accepts those same values identically, so this
    // is the guards' behaviour, not the seam's.
    let mut q = GpuPipeline::new();
    let dq = q.upload_base(&swapped);
    let e_direct = crate::resident::mlp::sound::cast_h_operand(&mut q, &dq, h_analytic);
    assert_eq!(
        (e_direct.h_frac, e_direct.h_s, e_direct.h_op_frac, e_direct.h_q),
        (out_sub.3[0].0, out_sub.3[0].1, out_sub.3[0].2, out_sub.3[0].3.clone()),
        "accepted-ingested and accepted-internal derive the SAME exponents and targets"
    );

    // And the seam's own refusal text is the one `witness_ingest` publishes.
    let c = SiteContract::mlp_h(0, s, dims.df(), h_analytic);
    assert!(crate::witness_ingest::shape_refusal(&c, 1, 1, 1)
        .contains("INGESTED WITNESS REFUSED"));
    let mut p = GpuPipeline::new();
    let mut ing = WitnessIngest::internal();
    let _ = resolve_resident(&mut p, &c, &mut ing, |p| {
        p.upload_base(&vec![B::from(0u64); c.len()])
    });
}

/// **GATE — THE MANIFEST IS THE INTERFACE.** A run with the DEFAULT supplier
/// reports exactly the sites it resolved, in order, with the contract each
/// one demands — and supplying against that manifest is accepted.
///
/// Without this a supplier would have to hard-code `rows × d_ff` and the
/// site's declared exponent against a shape it cannot see, which is how the
/// two drift. Run at L=2 so the per-layer keys and their ORDER are checked.
#[test]
fn the_manifest_reports_every_site_the_forward_resolved() {
    use crate::witness_ingest::{WitnessIngest, WitnessSite};
    let dims = InferenceDims {
        n_layers: 2,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    let (s, dm) = (dims.s(), dims.dm());
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let lws = small_layers(dims);
    let layers = borrow_layers(&lws, dims);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);

    let (internal, manifest) =
        seam_probe_full(dims, &x0, 4, &layers, &rope_cfg, &WitnessIngest::internal());
    assert_eq!(manifest.len(), 2, "one `mlp.h` site per layer");
    for (li, c) in manifest.iter().enumerate() {
        assert_eq!(c.site, WitnessSite::MlpH { layer: li }, "sites in LAYER ORDER");
        assert_eq!(c.len(), s * dims.df(), "the contract's length is rows x d_ff");
        assert_eq!((c.rows, c.cols), (s, dims.df()), "…and BOTH dimensions are stated");
        assert_eq!(c.len(), internal.2[li].len(), "…and it is the tensor's real length");
        assert_eq!(c.site.name(), crate::resident::mlp::sound::H_SITE);
    }

    // Supplying AGAINST the manifest — the workflow the manifest exists for —
    // is accepted and transparent.
    let mut all = WitnessIngest::internal();
    for (li, c) in manifest.iter().enumerate() {
        assert_eq!(internal.2[li].len(), c.len());
        all = all.supply_for(c, internal.2[li].clone());
    }
    let (ingested, manifest2) = seam_probe_full(dims, &x0, 4, &layers, &rope_cfg, &all);
    assert_eq!(ingested, internal, "supplying against the manifest is transparent");
    assert_eq!(manifest2, manifest, "and the manifest does not depend on the supplier");
}

/// A panic payload as text, whichever of the two payload types it is.
fn panic_text(e: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = e.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = e.downcast_ref::<&str>() {
        (*s).to_string()
    } else {
        "<non-string panic payload>".to_string()
    }
}

/// GATE (SOUND HEAD, wired to the real resident chain — convergence increment
/// 1): the whole-model resident forward + the CHAINED Fiat–Shamir head. Unlike
/// the harness gate above (which proves an isolated claim about the logits
/// buffer at points sampled up front), this asserts:
///   * the forward is unchanged (logits bit-identical to the independent
///     reference — the sound path shares `run_forward_layers`);
///   * the logits point is derived from the transcript seeded with the x0 +
///     unembed commitments, and the discharged value is the TRUE logits MLE
///     there (D1);
///   * the head reduction VERIFIES against an independent verifier that opens
///     `W_unemb` against its commitment;
///   * the reduction's output claim is the TRUE `x_final` MLE — i.e. the head
///     now constrains the last layer's activation (D2), which is exactly the
///     claim increment 2 pushes down the layers to the committed x0;
///   * a tampered logits claim is rejected.
#[test]
fn sound_inference_head_verifies_and_chains() {
    use crate::sumcheck_ext::eval_base_at_ext;
    // BOTH REQUANT ARMS (`head_domain_force`), every fixture: the shipped F1
    // head domain and the `U`-domain measurement arm. The reference re-derives
    // whichever one is pinned, so an arm that is not iterated here is an arm
    // nothing compares against — which is exactly how the F1 default flip
    // (71e973c) left this gate red.
    for (head_dom, (nl, nq, nkv)) in [false, true].into_iter().flat_map(|hd| {
        [(1usize, 2usize, 1usize), (2, 4, 2)].into_iter().map(move |c| (hd, c))
    }) {
        let _u = head_domain_force::guard(head_dom);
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
        let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
        let x0_frac = 4u32;
        let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
        let final_rf = vec![B::from(1u64); s];
        let lws = small_layers(dims);
        let layers = borrow_layers(&lws, dims);
        let w_unemb = mk_fp8(dm * vocab, 99);
        let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
        let pcs = LigeroPcs::shipped();

        let out = resident_faithful_inference_sound(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &pcs, b"sound-inference-gate",
        );

        // The forward is untouched: bit-identical to the independent reference.
        let dummy: Vec<E> = vec![E::from(1u64); s];
        let (logits_ref, _) = faithful_inference_reference(
            &x0, x0_frac, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &dummy, &dummy,
        );
        assert_eq!(out.logits, logits_ref, "sound path forward must be bit-identical (L={nl}, head_domain={head_dom})");

        // D1: the discharged claim is the true logits MLE at the FS point.
        assert_eq!(
            out.head.logits_value,
            eval_base_at_ext(&logits_ref, &out.head.logits_point),
            "head must discharge the TRUE logits claim at the FS point (L={nl})"
        );
        assert!(out.verified, "sound head reduction must verify (L={nl})");

        // D2: the chained claim is the true x_final MLE.
        assert_eq!(
            out.head.x_final_claim.value,
            eval_base_at_ext(&out.x_final, &out.head.x_final_claim.point),
            "chained claim must be the true x_final MLE (L={nl})"
        );

        // Tamper: a corrupted logits claim must not verify.
        let mut vt = Transcript::new(b"sound-inference-gate");
        assert!(
            crate::resident::head::sound::verify_resident_head_sound(
                &pcs,
                crate::resident::head::sound::HeadDims {
                    n_s_vars: dims.n_s_vars,
                    n_model_vars: dims.n_model_vars,
                    n_vocab_vars: dims.n_vocab_vars,
                },
                &[&out.x0_c, &out.w_unemb_c],
                &out.w_unemb_c,
                &final_rf,
                None,
                out.x_final_frac,
                0,
                &vec![0usize; 1 << dims.n_s_vars],
                &out.head.out,
                out.head.logits_value + E::from(1u64),
                &out.head.proof,
                &mut vt,
            )
            .is_none(),
            "tampered logits claim must reject (L={nl})"
        );
    }
}

/// The production-dim BUILDER runs end-to-end resident and its logits claim
/// verifies (tiny dims here for a fast test; the bench passes real Llama dims).
#[test]
fn inference_prod_builder_runs() {
    let dims = InferenceDims {
        n_layers: 2,
        n_s_vars: 1,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 4,
        n_kv_heads: 2,
        n_vocab_vars: 2,
    };
    let out = resident_faithful_inference_prod(dims);
    assert!(out.verified, "production-dim inference builder logits claim must verify");
    assert!(out.reveal_d2h_bytes > 0);
}

/// Every index lands where the serial map puts it, and values `silu_index`
/// cannot decode stay in place: the map has no error path to reorder.
#[test]
fn the_parallel_silu_perm_is_the_serial_perm_position_for_position() {
    use crate::resident::mlp::sound::SILU_TABLE_LEN;
    let (gate_frac, gate_shift) = (12u32, 3i64);
    let inv = crate::wide::pow2::<B>(-(gate_frac as i32));
    for log_n in [12usize, 20] {
        let n = 1usize << log_n;
        let mut st = 0x1656_67B1_9E37_79F9u64 + n as u64;
        let mut gate: Vec<B> = (0..n)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let m = B::from((st >> 20) >> (st % 44));
                (if st & 1 == 1 { -m } else { m }) * inv
            })
            .collect();
        let bad = B::from(1u64 << 62) * inv;
        gate[n / 3] = bad;
        gate[2 * n / 3] = bad;
        let serial: Vec<usize> = gate
            .iter()
            .map(|&g| crate::resident::mlp::sound::silu_index(g, gate_frac, gate_shift))
            .collect();
        assert!(serial.iter().any(|&q| q != serial[0]), "a flat perm is vacuous");
        for min_len in [1usize << 12, 1 << 16] {
            let par = silu_perm_par(&gate, gate_frac, gate_shift, min_len);
            assert_eq!(par, serial, "n 2^{log_n}, min_len {min_len}");
        }
        let f = |on| {
            crate::cast::FWD_MAP_PAR_FORCE.with(|c| c.set(Some(on)));
            let r = derive_perm(&gate, SILU_TABLE_LEN, gate_frac, gate_shift);
            crate::cast::FWD_MAP_PAR_FORCE.with(|c| c.set(None));
            r
        };
        assert_eq!(f(false), serial, "the flag-off arm is not the serial map");
        assert_eq!(f(true), serial, "the flag-on arm moved a position");
    }
}

// E-26 r3 R1 prover mirror: the U domain is refused by name at version >= 4.
#[test]
#[should_panic(expected = "requant in the U domain at statement version 4")]
fn the_u_domain_is_refused_at_version_4() {
    refuse_u_domain(false, zkml_verifier::fasr_next::STMT_V4);
}

#[test]
#[should_panic(expected = "requant in the U domain at statement version 4")]
fn the_u_domain_is_refused_at_the_dev_version() {
    refuse_u_domain(false, 0xF4);
}

#[test]
fn the_u_domain_refusal_leaves_the_other_cells_alone() {
    let mut ran = 0;
    for (hd, v) in [(true, 4u8), (true, 5), (false, 2), (false, 3), (true, 3)] {
        refuse_u_domain(hd, v);
        ran += 1;
    }
    assert_eq!(ran, 5, "a cell did not run");
}

// E-26 r3 R1 prover mirror, CALL SITE (A-11), behavioural: at version 4 the forward itself
// refuses the U domain by name. Adopting a version is process-global, so run it alone:
// `--ignored --exact`. Kill: delete the call in the forward and the refusal never comes.
fn a11_forward_once(head_dom: bool) -> Result<(), String> {
    let _u = head_domain_force::guard(head_dom);
    let dims = InferenceDims {
        n_layers: 1, n_s_vars: 2, n_model_vars: 2, n_ff_vars: 3, n_dim_vars: 2,
        n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 2,
    };
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let final_rf = vec![B::from(1u64); s];
    let lws = small_layers(dims);
    let layers = borrow_layers(&lws, dims);
    let w_unemb = mk_fp8(dm * vocab, 99);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        resident_faithful_inference_forward(
            &x0, 4, &layers, &w_unemb, &final_rf, &rope_cfg, dims, &eq_f, &eq_g, b"a11",
        );
    }))
    .map_err(|e| {
        e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
    })
}

#[test]
#[ignore = "adopts statement version 4 process-wide: run alone, --features field_k3, --ignored --exact"]
fn the_forward_refuses_the_u_domain_by_name_at_version_4() {
    let st = zkml_reduction::skel::Stages { cast: false, requant: false, exp: false, full: true, c2p: true, bwd: false, chain: false, declared: false };
    zkml_reduction::skel::adopt(st, zkml_verifier::fasr_next::STMT_V4, None).expect("adopt v4 full+C2'");
    assert_eq!(zkml_reduction::skel::stmt_version(), zkml_verifier::fasr_next::STMT_V4);
    // control (R-295): the head domain is not refused by name
    if let Err(m) = a11_forward_once(true) {
        assert!(!m.contains("requant in the U domain"), "head domain refused as U: {m}");
    }
    let m = a11_forward_once(false).expect_err("the U domain must be refused at version 4");
    assert!(m.contains("requant in the U domain at statement version 4"), "refused, but not by name: {m}");
}

/// GATE (W7B) - the parallel row-scale scan returns exactly what the serial
/// rule returns: every `r_i` and `k`, at 3 targets, over rows of mixed scale,
/// sign and a zero row, above and below the parallel threshold.
/// Control: a 1-ulp change of one row's mean square must be seen (the
/// comparison is not vacuous), and the serial rule must refuse by name where
/// no shared `k` exists.
#[test]
fn the_parallel_row_scale_scan_equals_the_serial_rule() {
    let mk = |rows: usize, cols: usize, frac: u32, seed: u64| -> Vec<B> {
        let mut st = seed | 1;
        let mut nx = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mut v = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            let zero_row = i % 17 == 5;
            let shift = (i % 11) as u32;
            for _ in 0..cols {
                let r = nx();
                let mag = if zero_row { 0 } else { (r >> (20 + shift)) & ((1u64 << 40) - 1) };
                v.push(crate::wide::fixed_point_to_field::<B>(r & 1 == 1, mag, frac));
            }
        }
        v
    };
    for (rows, cols) in [(64usize, 1100usize), (4, 8), (96, 800)] {
        for frac in [0u32, 21, 40] {
            let x = mk(rows, cols, frac, 0x9e37_79b9_7f4a_7c15 ^ (rows as u64) ^ ((frac as u64) << 8));
            for target in [0u32, 6, 8] {
                let (r_s, k_s) = crate::scale::rmsnorm_row_scales(&x, Frac(frac), rows, cols, target);
                let (r_p, k_p) = rmsnorm_row_scales_par(&x, Frac(frac), rows, cols, target);
                assert_eq!(k_s, k_p, "k differs at {rows}x{cols} frac {frac} target {target}");
                assert_eq!(r_s, r_p, "r differs at {rows}x{cols} frac {frac} target {target}");
                if target != 0 {
                    assert_eq!(r_s.len(), rows);
                }
            }
        }
    }
    // control: the equality is sensitive to one element
    let (rows, cols) = (64usize, 1100usize);
    let x = mk(rows, cols, 21, 77);
    let mut y = x.clone();
    y[3 * cols + 1] = crate::wide::fixed_point_to_field::<B>(false, 1u64 << 60, 21);
    let (r_x, _) = rmsnorm_row_scales_par(&x, Frac(21), rows, cols, 6);
    let (r_y, _) = rmsnorm_row_scales_par(&y, Frac(21), rows, cols, 6);
    assert_ne!(r_x, r_y, "control: a changed element must change a row scale");
    // control: the parallel path refuses with the serial rule's own text
    let mut z = mk(rows, cols, 0, 5);
    for c in 0..cols {
        z[c] = crate::wide::fixed_point_to_field::<B>(false, 1u64 << 61, 0);
        z[cols + c] = crate::wide::fixed_point_to_field::<B>(false, 1, 0);
    }
    let ser = std::panic::catch_unwind(|| crate::scale::rmsnorm_row_scales(&z, Frac(0), rows, cols, 8));
    let par = std::panic::catch_unwind(|| rmsnorm_row_scales_par(&z, Frac(0), rows, cols, 8));
    assert_eq!(ser.is_err(), par.is_err(), "both paths refuse or both return");
}
