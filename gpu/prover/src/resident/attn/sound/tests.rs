#![cfg(test)]
use super::*;
use crate::hash_pcs::MultilinearPcs;
use crate::resident::model::faithful_inference as inf;
use ark_std::{rand::SeedableRng, UniformRand};

// -----------------------------------------------------------------------
// OPENING BATCHING — the gates on `fused_head_open` /
// `verify_fused_head_opening`. The classic failure of a batched opening is
// that it lets the prover satisfy the COMBINATION without satisfying each
// MEMBER, so the first gate below executes exactly that attack, once per
// member, and demands a refusal every time.
// -----------------------------------------------------------------------

/// Build a `CommittedHeads` whose per-head OPERANDS are `heads` but whose
/// COMMITMENT is over `committed` — equal on the honest arm, differing in
/// exactly one block on the forged one.
fn heads_with_commitment(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    heads: &[Vec<B>],
    committed: &[Vec<B>],
    n_vars: usize,
) -> CommittedHeads {
    let hv = n_head_vars(heads.len());
    let mut fused = vec![B::from(0u64); (1usize << n_vars) << hv];
    for (h, e) in committed.iter().enumerate() {
        fused[h << n_vars..(h + 1) << n_vars].copy_from_slice(e);
    }
    let (prover, c) = MultilinearPcs::<B>::commit(pcs, &fused, n_vars + hv);
    CommittedHeads { dev: heads.iter().map(|e| p.upload_base(e)).collect(), prover, c }
}

/// **THE BATCH FORGERY, EXECUTED — one opening must bind ALL `n` members.**
///
/// Control: an honest fused commitment over four head slices, opened once
/// against four claims at four DIFFERENT points, verifies.
///
/// Attack, run once for each `j`: the chain raises the same four HONEST
/// claims (the operands `dev` are untouched, so the batching sum-check is
/// bit-identical), but block `j` of the committed concatenation is
/// corrupted. If the single opening bound only the α-combination, or only
/// the first member, or only a random one, some `j` would slip through. The
/// verifier must refuse every one.
///
/// The corruption is `+1` on ONE FIELD ELEMENT of block `j` — the smallest
/// possible, so nothing here can pass by being obviously malformed.
#[test]
fn fused_opening_binds_every_member() {
    let pcs = LigeroPcs { queries: 40 };
    let (n_vars, n) = (4usize, 4usize);
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0xba7c);
    let heads: Vec<Vec<B>> =
        (0..n).map(|_| (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect()).collect();
    // Four claims at four DIFFERENT points — the case that needs the
    // batching sum-check at all.
    let views: Vec<EvalClaim<E>> = heads
        .iter()
        .map(|h| {
            let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
            EvalClaim { value: eval_base_at_ext(h, &point), point }
        })
        .collect();

    let run = |committed: &[Vec<B>]| -> bool {
        let mut p = GpuPipeline::new();
        let cw = heads_with_commitment(&pcs, &mut p, &heads, committed, n_vars);
        let mut pt = Transcript::new(b"fused");
        let o = fused_head_open(&mut p, &pcs, &cw, n_vars, &views, &mut pt);
        let mut vt = Transcript::new(b"fused");
        verify_fused_head_opening(&pcs, &[cw.c.clone()], n_vars, &views, &mut vt, &o).is_some()
    };

    assert!(run(&heads), "CONTROL: the honest fused opening must verify");
    for j in 0..n {
        let mut forged = heads.clone();
        forged[j][0] += B::from(1u64);
        assert!(
            !run(&forged),
            "member {j} of the batch was NOT bound: one element of its committed block \
             moved and the single fused opening still verified"
        );
    }
}

/// The combination challenge `ρ` is DERIVED, never handed.
///
/// Two halves, because either alone is weak.
///
/// 1. STRUCTURAL — `FusedHeadOpening` carries exactly two things, a
///    sum-check and an opening. There is no field a prover could put `ρ`
///    in, and the source order in BOTH halves squeezes it only after the
///    batching call that absorbs the per-head finals. Same idiom as
///    `stark::attn::ext::tests`' FS-order gate.
/// 2. EXECUTED — a verifier whose transcript differs by ONE prior absorb
///    draws a different `ρ` (and a different sum-check challenge stream) and
///    refuses the same proof. If `ρ` were carried, this would still pass.
#[test]
fn fused_opening_challenge_is_derived_from_the_transcript() {
    const PSRC: &str = include_str!("../sound.rs");
    const VSRC: &str = include_str!("../../../../../verifier/zkml-reduction/src/resident/attn/sound.rs");
    for (what, src, head) in [
        ("prover", PSRC, "fn fused_head_open_as("),
        ("verifier", VSRC, "pub fn verify_fused_head_opening_at("),
    ] {
        let start = src.find(head).unwrap_or_else(|| panic!("{what} body must exist"));
        let body = &src[start..];
        let end = body.find("\n}\n").expect("body end");
        let body = &body[..end];
        let mut batches: Vec<usize> = ["batch_claims_multi(", "verify_batch_n_multi_ext("]
            .iter()
            .flat_map(|k| body.match_indices(k).map(|(i, _)| i))
            .collect();
        batches.sort_unstable();
        let squeezes: Vec<usize> =
            body.match_indices("challenge_goldilocks2(t)").map(|(i, _)| i).collect();
        assert!(
            !batches.is_empty() && batches.len() == squeezes.len(),
            "{what}: each rho squeeze needs its batching call: {} batching calls, {} squeezes",
            batches.len(),
            squeezes.len()
        );
        for (b, s) in batches.iter().zip(&squeezes) {
            assert!(
                b < s,
                "{what}: rho must be squeezed AFTER the batching sum-check has absorbed the \
                 per-head finals, not before"
            );
        }
    }

    let pcs = LigeroPcs { queries: 40 };
    let (n_vars, n) = (3usize, 2usize);
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0xd171);
    let heads: Vec<Vec<B>> =
        (0..n).map(|_| (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect()).collect();
    let views: Vec<EvalClaim<E>> = heads
        .iter()
        .map(|h| {
            let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
            EvalClaim { value: eval_base_at_ext(h, &point), point }
        })
        .collect();
    let mut p = GpuPipeline::new();
    let cw = heads_with_commitment(&pcs, &mut p, &heads, &heads, n_vars);
    let mut pt = Transcript::new(b"fused");
    let o = fused_head_open(&mut p, &pcs, &cw, n_vars, &views, &mut pt);

    let mut vt = Transcript::new(b"fused");
    assert!(
        verify_fused_head_opening(&pcs, &[cw.c.clone()], n_vars, &views, &mut vt, &o).is_some(),
        "CONTROL: the same transcript accepts"
    );
    let mut vt2 = Transcript::new(b"fused");
    vt2.absorb_field_elements(&[B::from(1u64)]);
    assert!(
        verify_fused_head_opening(&pcs, &[cw.c.clone()], n_vars, &views, &mut vt2, &o).is_none(),
        "a transcript that diverged by one absorb must draw a different rho and REFUSE"
    );
}

/// A per-head claim VALUE the prover moves is refused by the batching
/// sum-check before the opening is reached — the other half of "binds all
/// `n`", on the claim side rather than the commitment side.
#[test]
fn fused_opening_refuses_a_moved_member_claim() {
    let pcs = LigeroPcs { queries: 40 };
    let (n_vars, n) = (3usize, 4usize);
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x11ee);
    let heads: Vec<Vec<B>> =
        (0..n).map(|_| (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect()).collect();
    let views: Vec<EvalClaim<E>> = heads
        .iter()
        .map(|h| {
            let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
            EvalClaim { value: eval_base_at_ext(h, &point), point }
        })
        .collect();
    let mut p = GpuPipeline::new();
    let cw = heads_with_commitment(&pcs, &mut p, &heads, &heads, n_vars);
    let mut pt = Transcript::new(b"fused");
    let o = fused_head_open(&mut p, &pcs, &cw, n_vars, &views, &mut pt);
    for j in 0..n {
        let mut bad = views.clone();
        bad[j].value += E::from(1u64);
        let mut vt = Transcript::new(b"fused");
        assert!(
            verify_fused_head_opening(&pcs, &[cw.c.clone()], n_vars, &bad, &mut vt, &o).is_none(),
            "a moved claim on member {j} must be refused"
        );
    }
}

/// `AttnCommitments` on the COMMITTED arm carries ONE root per projection.
/// A statement that still carries one per head — the pre-batching layout —
/// must be refused rather than silently opened against `[0]`.
#[test]
fn fused_opening_refuses_a_per_head_commitment_list() {
    let pcs = LigeroPcs { queries: 40 };
    let (n_vars, n) = (3usize, 2usize);
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x5eed);
    let heads: Vec<Vec<B>> =
        (0..n).map(|_| (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect()).collect();
    let views: Vec<EvalClaim<E>> = heads
        .iter()
        .map(|h| {
            let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
            EvalClaim { value: eval_base_at_ext(h, &point), point }
        })
        .collect();
    let mut p = GpuPipeline::new();
    let cw = heads_with_commitment(&pcs, &mut p, &heads, &heads, n_vars);
    let mut pt = Transcript::new(b"fused");
    let o = fused_head_open(&mut p, &pcs, &cw, n_vars, &views, &mut pt);
    for cs in [vec![], vec![cw.c.clone(), cw.c.clone()]] {
        let mut vt = Transcript::new(b"fused");
        assert!(
            verify_fused_head_opening(&pcs, &cs, n_vars, &views, &mut vt, &o).is_none(),
            "a commitment list of length {} must be refused",
            cs.len()
        );
    }
}

/// `eq_head_combine` IS the multilinear extension in the head index: at a
/// BOOLEAN `ρ` it selects that head's value exactly. Cheap, and it is what
/// makes the fused point `r ‖ bits(h)` mean "head `h`".
#[test]
fn eq_head_combine_is_the_head_mle() {
    let vals: Vec<E> = (0..4u64).map(|i| E::from(i + 7)).collect();
    for h in 0..4usize {
        assert_eq!(eq_head_combine(&head_bits(h, 2), &vals), vals[h], "head {h}");
    }
    assert_eq!(n_head_vars(1), 0);
    assert_eq!(n_head_vars(2), 1);
    assert_eq!(n_head_vars(8), 3);
    // Non-power-of-two head counts are zero-padded, so the missing blocks
    // must contribute nothing.
    assert_eq!(n_head_vars(3), 2);
    assert_eq!(eq_head_combine(&head_bits(3, 2), &vals[..3]), E::from(0u64));
}

/// F5 — THE SOFTMAX NORMALIZER HAS EXACTLY ONE SOURCE.
///
/// **RETARGETED 2026-08-20 (`BREAK3_RIDERS.md` rider 2).** The attack this
/// gate used to execute — hand prover AND verifier the same forged `D` — is
/// now UNREPRESENTABLE: `AttnPublic` has no denominator field, so a caller
/// has nowhere to put one. The verifier DERIVES the denominator from the
/// wide-exp deltas it already reconstructs (`exp_denominators`). Per the
/// repo rule, a gate whose attack becomes unrepresentable is retargeted at
/// the structural fact rather than dropped, and the structural fact here is
/// strictly stronger: the PROVER may still forge — it reads its own capture
/// — and the verifier refuses because it does not take the prover's word.
///
/// The previous form compared the wide-exp row sums against the statement
/// copy in a loop. Deleting that loop left all 934 tests green (mutation
/// M11), and the residency port had ALREADY dropped the line once; the tie
/// is now an identity, so there is no line left to delete.
///
/// # Why the forgery is isolating
///
/// `prove_softmax_requant_matrix_ext` reveals `q = round(num·2^f / D)` and
/// `rem = num·2^f − q·D`, and the verifier reconstructs
/// `N = (q·D + rem)·2^-f` — which is `num` EXACTLY, for ANY `D > 0`. So the
/// requant argument never constrains `D`; what usually catches a moved `D` is
/// that `q` (the attention output itself) moves with it, and the head's `attn_h`
/// claim then fails.
///
/// This fixture removes that incidental rejector by making head 0's VALUE
/// PROJECTION zero — `Wv = 0` on its own kv group, which needs
/// `n_kv_heads = n_q_heads` so that zeroing one group does not also flatten
/// the control head. Then `V ≡ 0`, so `av = exp·V ≡ 0` and `num = av·Wo ≡ 0`:
/// `q ≡ 0` and `rem ≡ 0` for EVERY `D`, the requant reveal, the emitted
/// numerator claim and `attn_h` are all bit-identical whatever normalizer
/// head 0 uses. Head 0's softmax normalizer is a completely free parameter of
/// the ARITHMETIC — the only thing that refuses it is that the verifier
/// computes its own.
///
/// **WHY `Wv = 0` AND NOT `Wo = 0` (red team, 2026-09-17).** The gate used to
/// zero head 0's `Wo`, and that isolates only while the requant numerator IS
/// `av·Wo` — i.e. only in the legacy `U` domain, which is why the F1 landing
/// pinned this gate to `ZKML_REQUANT_HEAD_DOMAIN=0`. Under the shipped
/// head-domain default the numerator is `av`, which `Wo = 0` does not touch:
/// the fixture would have gone non-degenerate and the gate would have stopped
/// isolating while still passing. `Wv = 0` kills `av` itself, so it is
/// degenerate in BOTH domains — and BOTH are now run.
///
/// What refuses the forgery now: the requant ABSORBS `d_int`, so a prover
/// that requantizes against a `D` the verifier did not derive diverges the
/// Fiat-Shamir stream at that absorb and every challenge after it.
///
/// The test asserts that degeneracy on the data (`num_int ≡ 0`) rather than
/// assuming it, and asserts the other head is NOT degenerate so the fixture
/// still exercises a real softmax.
///
/// Mutation-checked: deleting the tie makes the forged proof VERIFY.
#[test]
fn a_softmax_normalizer_that_is_not_the_exp_row_sum_is_refused() {
    // PINNED TO THE `U` REQUANT DOMAIN (2026-09-17, F1). The isolation trick
    // below is `Wo = 0` on head 0, which makes the requant numerator
    // identically zero and hence `D`-invariant — and that works only while
    // the numerator IS `av·Wo`. On the shipped head-domain default the
    // numerator is `av`, which `Wo = 0` does not touch, so the fixture would
    // stop being degenerate and the gate would stop isolating. The CODE under
    // test (the denominator tie in `verify_requant`) is domain-independent;
    // building a degenerate head-domain fixture needs a different construction
    // and is OWED to a red-team pass.
    let _u = crate::resident::model::faithful_inference::head_domain_force::guard(false);
    let dims = inf::InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        // ONE KV GROUP PER Q HEAD, so the degeneracy below can be confined to
        // head 0. With `n_kv_heads = 1` the two heads SHARE `V` and zeroing it
        // would flatten the control head too.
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
    // Head 0's kv group has Wv ZERO — see the doc: that is what makes the gate
    // isolating, and it isolates in BOTH requant domains.
    let wqs: Vec<Vec<Fp8>> = (0..2).map(|h| mk(dm * dh, h + 1)).collect();
    let wos: Vec<Vec<Fp8>> = (0..2).map(|h| mk(dh * dm, h + 2)).collect();
    let wks: Vec<Vec<Fp8>> = (0..2).map(|g| mk(dm * dh, g + 3)).collect();
    let wvs: Vec<Vec<Fp8>> = vec![vec![Fp8::quantize(0.0); dm * dh], mk(dm * dh, 4)];
    let (wgate, wup, wdown) = (mk(dm * df, 5), mk(dm * df, 6), mk(df * dm, 7));
    let silu = mk_tbl(crate::resident::mlp::sound::SILU_TABLE_LEN, 8);
    let r = vec![B::from(1u64); s];
    let layers = vec![inf::LayerWeights {
        heads: (0..2).map(|h| crate::resident::attn::block::HeadW { wq: &wqs[h], wo: &wos[h] }).collect(),
        kv: (0..2)
            .map(|g| crate::resident::attn::block::KvW { wk: &wks[g], wv: &wvs[g] })
            .collect(),
        wgate: &wgate,
        wup: &wup,
        wdown: &wdown,
        silu_table: &silu,
        attn_r: &r,
        mlp_rf: &r,
        scales: crate::scale::WeightScales::NONE,
    }];
    let w_unemb = mk(dm * vocab, 99);
    let rope_cfg = crate::rope::RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let x0: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let pcs = LigeroPcs { queries: 40 };

    // BOTH REQUANT DOMAINS. The tie lives in `verify_requant` and is
    // domain-independent code, but the FIXTURE's degeneracy is not obviously
    // so — `Wv = 0` has to kill the numerator in the domain that divides `av`
    // and in the one that divides `av·Wo`, and this is where that is measured
    // rather than argued. The shipped default (head) goes first.
    for head_dom in [true, false] {
    let _hd = inf::head_domain_force::guard(head_dom);
    let out = inf::resident_faithful_inference_sound(
        &x0, 4, &layers, &w_unemb, &r, &rope_cfg, dims, &pcs, b"attn-denom-tie",
    );
    let cap = &out.layers[0];
    let acap = &cap.attn_cap;

    // --- the degeneracy this gate rests on, asserted on the data ---
    assert_eq!(
        acap.avn_frac.is_some(),
        head_dom,
        "the requant domain did not switch"
    );
    assert!(
        acap.heads[0].num_int.iter().all(|&n| n == 0),
        "head_dom = {head_dom}: fixture went vacuous — head 0's numerator must be \
         identically zero for the requant to be D-invariant"
    );
    assert!(
        acap.heads[1].num_int.iter().any(|&n| n != 0),
        "fixture went vacuous: head 1 must be a real, non-degenerate softmax"
    );

    let d = AttnHalfDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_dim_vars: dims.n_dim_vars,
        n_q_heads: dims.n_q_heads,
        n_kv_heads: dims.n_kv_heads,
    };
    let (ns, nm, nd) = (d.n_s_vars, d.n_model_vars, d.n_dim_vars);
    let mut p = GpuPipeline::new();
    let f8 = |w: &[Fp8]| -> Vec<B> { w.iter().map(|q| q.to_field::<B>()).collect() };
    let mut mkw = |e: &[B], nv: usize, p: &mut GpuPipeline| -> CommittedW {
        let (prover, c) = MultilinearPcs::<B>::commit(&pcs, e, nv);
        CommittedW { dev: p.upload_base(e), prover, c }
    };
    let mkh = |ws: &[Vec<Fp8>], nv: usize, p: &mut GpuPipeline| -> CommittedHeads {
        let f: Vec<Vec<B>> = ws.iter().map(|w| f8(w)).collect();
        crate::resident::model::sound::commit_heads(&pcs, p, f, nv, false)
    };

    // An honest incoming claim on x2, at a random point.
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(7);
    let point: Vec<E> = (0..ns + nm).map(|_| E::rand(&mut rng)).collect();
    let x2_claim = EvalClaim { value: eval_base_at_ext(acap.x2.host_view(), &point), point };

    let num_fracs: Vec<u32> = acap.heads.iter().map(|h| h.num_frac).collect();

    // THE STRUCTURAL FACT, as a type property: the only denominator in this
    // call is the prover's own witness. `public_params` has no parameter for
    // one, so this closure CANNOT express the old attack.
    let run = |ac: &inf::AttnCapture, p: &mut GpuPipeline| -> bool {
        // FRESH COMMITMENTS PER PROOF, and not as a formality. This gate
        // runs twelve proofs (three arms x control + deltas x two requant
        // domains) and `fused_head_open` opens each fused weight ONCE per
        // proof, so weights committed once for the whole gate are opened
        // twelve times and `LigeroProverState::charge_open` refuses the
        // seventh — correctly: `K_MAX_OPENINGS` is a LIFETIME budget per
        // commitment, not a per-proof one, and a prover that serves more
        // than `K` proofs from one commitment re-opens the queried-column
        // channel whatever each single proof does. Re-committing is the
        // first remedy the refusal names and the one production already
        // implements (`commitment_link`'s rotation every `K` proofs); it
        // costs microseconds at this fixture's 1x32 weights. The per-proof
        // count — the number this gate could actually regress — is still
        // metered, and is 1.
        let (wq_c, wo_c) = (mkh(&wqs, nm + nd, p), mkh(&wos, nd + nm, p));
        let (wk_c, wv_c) = (mkh(&wks, nm + nd, p), mkh(&wvs, nm + nd, p));
        let weights = AttnWeights { wq: &wq_c, wo: &wo_c, wk: &wk_c, wv: &wv_c };
        let (wqc, woc) = ([wq_c.c.clone()], [wo_c.c.clone()]);
        let (wkc, wvc) = ([wk_c.c.clone()], [wv_c.c.clone()]);
        let comms = AttnCommitments { wq: &wqc, wo: &woc, wk: &wkc, wv: &wvc };
        let pubp = public_params(ac, d, &r, cap.x_frac, &num_fracs);
        let mut pt = Transcript::new(b"attn-denom-tie");
        let (_c, proof) = prove_attn_half_sound(p, &pcs, ac, &cap.x, &weights, &pubp, &x2_claim, &mut pt);
        let mut vt = Transcript::new(b"attn-denom-tie");
        verify_attn_half_sound(&pcs, &comms, &pubp, &x2_claim, &mut vt, &proof).is_some()
    };

    // BOTH ARMS. The tie exists in both but is carried by different objects:
    // under the reveal the verifier DERIVES `d_int` from the revealed
    // residuals, and under `ZKML_COMMITTED_WIDE_EXP` the denominators are
    // revealed per block and tied to `Σ_c e` by the committed argument's row
    // slot. A gate that only ran the reveal arm would say nothing about the
    // arm this flag exists to measure — and the committed arm is also the
    // only end-to-end prove-AND-VERIFY of the wired committed wide-exp.
    // THREE ARMS since `wire::VERSION` 24: the reveal, the committed
    // per-block arm, and the committed SHARED-α arm (one α and one fraction
    // tree table side for the whole LAYER). The third is the only
    // end-to-end prove-AND-VERIFY of the shared arm at layer scale — the
    // module's own gates are per-layer-of-blocks, not per attention half,
    // and it is the attention half that owns the pre-pass and the
    // `AttnHalfProof::wexp_shared` field.
    // THE COMMITTED WIDE-EXP ARMS ARE PRICED IN MINUTES (see the `deltas`
    // note below), and they are a property of the wide-exp argument, not of
    // the requant domain. Run them once, on the SHIPPED default; the `U`
    // domain gets the reveal arm, which is what the domain loop is here to
    // cover.
    let arms: &[(bool, bool, bool)] = if head_dom {
        &[(false, false, false), (true, false, false), (true, true, true)]
    } else {
        &[(false, false, false)]
    };
    for &(committed, ftree, shared) in arms {
        let _arm = crate::committed_wide_exp::CommittedWideExpOverride::on(committed);
        let _ftree = crate::committed_wide_exp::WexpFtreeOverride::on(ftree);
        let _shared = crate::committed_wide_exp::WexpSharedAlphaOverride::on(shared);

        // Control: the honest capture verifies.
        assert!(
            run(acap, &mut p),
            "control (head_dom = {head_dom}, committed = {committed}, shared = \
             {shared}): the honest attention half must verify"
        );

        // FORGERY: the PROVER requantizes head 0 against a normalizer that is
        // not its Σexp. Head 0's arithmetic is D-invariant (see the doc), so
        // the only thing that can refuse is that the verifier derived a
        // different `d_int` and absorbed it.
        // ONE delta under the committed arm, three under the reveal. Not a
        // coverage choice — a cost one: a committed block builds and streams a
        // `2^live_delta_bits` LogUp table (2^23 at this fixture's `n_dim_vars`,
        // 2^25 in production) FOUR times over, and `rhs_sum_ext` /
        // `absorb_logup_public_ext` are still the DENSE, unported twins that
        // `DISCHARGE_FLOOR.md` §10.1 measures at 96.8 % of the ext arm's gap.
        // Each extra committed rep is ~70 s of debug suite. Re-widen this when
        // those two land.
        let deltas: &[u128] = if committed { &[1] } else { &[1, 7, 1000] };
        for &delta in deltas {
            let mut forged = acap.clone();
            assert!(forged.heads[0].denom[0] > 0, "the honest denominator must be positive");
            forged.heads[0].denom[0] += delta;
            forged.heads[0].denom_field[0] = B::from(forged.heads[0].denom[0]);
            assert_ne!(
                forged.heads[0].denom_field[0], acap.heads[0].denom_field[0],
                "the forged normalizer must differ"
            );
            assert!(
                !run(&forged, &mut p),
                "BREAK (head_dom = {head_dom}, committed = {committed}, shared = \
                 {shared}): a prover that requantized against a normalizer which is \
                 NOT the row sum of the bound exp values was accepted (delta = {delta})"
            );
        }
    }
    }
}
