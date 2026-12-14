#![cfg(test)]
use super::*;
use crate::hash_pcs::MultilinearPcs;
use crate::resident::mlp::sound::CommittedW;
use crate::sumcheck_ext::eval_base_at_ext;

/// GATE: the layer's MLP part reduces the HEAD's `x_final` claim — produced
/// by the real sound inference prove over the real resident forward — down to
/// a claim that is the TRUE `x2` MLE of that same forward. Verifies, and
/// rejects a tampered incoming claim.
///
/// This is the first time the chain spans two sub-blocks of the actual
/// shipped program: logits → x_final → (cast, split, MLP half) → x2.
#[test]
fn layer_mlp_part_chains_head_claim_to_x2() {
    use crate::resident::model::faithful_inference as inf;
    let dims_i = inf::InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 2,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    let pcs = LigeroPcs { queries: 40 };
    let out = inf::sound_inference_fixture(dims_i, &pcs);
    assert!(out.outcome.verified, "the head must verify before the layer chains onto it");
    let cap = &out.outcome.layers[0];
    let dims = LayerDims {
        n_s_vars: dims_i.n_s_vars,
        n_model_vars: dims_i.n_model_vars,
        n_ff_vars: dims_i.n_ff_vars,
    };

    // Commit the layer's MLP weights (the same field values the forward used).
    let mut p = GpuPipeline::new();
    let mk = |p: &mut GpuPipeline, e: &[B], nv: usize| -> CommittedW {
        let (prover, c) = MultilinearPcs::<B>::commit(&pcs, e, nv);
        CommittedW { dev: p.upload_base(e), prover, c }
    };
    let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);
    let gate_w = mk(&mut p, &out.wgate[0], nm + nf);
    let up_w = mk(&mut p, &out.wup[0], nm + nf);
    let down_w = mk(&mut p, &out.wdown[0], nf + nm);
    let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };

    // The head's x_final claim IS the last layer's x3 claim.
    let x3_claim = &out.outcome.head.x_final_claim;
    let mut pt = Transcript::new(b"layer-mlp");
    let (x2_claim, proof) =
        prove_layer_mlp_part(&mut p, &pcs, cap, &w, &out.mlp_rf, dims, x3_claim, &mut pt);

    assert_eq!(
        x2_claim.value,
        eval_base_at_ext(cap.attn_cap.x2.host_view(), &x2_claim.point),
        "the layer reduction must land on the TRUE x2 MLE of the real forward"
    );

    // The PUBLIC spec: the map layer 0's gather realizes over the public SiLU
    // table `sound_inference_fixture` hands the forward (`mk_tbl(13, li + 8)`,
    // i.e. 13 entries at seed 8). Written out HERE rather than read back out of
    // `cap` — the capture is prover-supplied, and holding a table to itself is
    // exactly the A5 forgery. If the fixture's table ever changes, the honest
    // control below fails loudly rather than the gate silently weakening.
    let silu_table: Vec<B> =
        (0..crate::resident::mlp::sound::SILU_TABLE_LEN).map(|i| Bf16::quantize(((i + 8) % 3) as f64 * 0.5).to_field::<B>()).collect();
    // `gate_shift` is the INPUT operand edge's `σ` (wall #5b) — a public
    // exponent the verifier recomputes from the cast reveal, taken here off
    // the same capture the rest of this gate's public parameters come from.
    let spec = mlp::silu_spec_of(&silu_table, cap.mlp.silu_index_spec());

    let mut vt = Transcript::new(b"layer-mlp");
    let v = verify_layer_mlp_part(
        &pcs, (&gate_w.c, &up_w.c, &down_w.c), &out.mlp_rf, &cap.mlp.table, cap.mlp.xc_frac,
        cap.x3_frac, dims, x3_claim, &mut vt, &proof, &spec,
    )
    .expect("honest layer MLP part verifies");
    assert_eq!((v.point, v.value), (x2_claim.point.clone(), x2_claim.value));

    // Tamper: a wrong incoming x3 claim must not verify.
    let bad = EvalClaim { point: x3_claim.point.clone(), value: x3_claim.value + E::from(1u64) };
    let mut vt2 = Transcript::new(b"layer-mlp");
    assert!(
        verify_layer_mlp_part(
            &pcs, (&gate_w.c, &up_w.c, &down_w.c), &out.mlp_rf, &cap.mlp.table,
            cap.mlp.xc_frac, cap.x3_frac, dims, &bad, &mut vt2, &proof, &spec,
        )
        .is_none(),
        "tampered x3 claim must reject"
    );

    // A5 at the LAYER level: the same honest proof, checked against a public
    // spec the shipped table does not implement, must REJECT. (This is what a
    // prover who forged the table would be handing the verifier.)
    let wrong = |v: B| -> B { v + B::from(1u64) };
    let mut vt3 = Transcript::new(b"layer-mlp");
    assert!(
        verify_layer_mlp_part(
            &pcs, (&gate_w.c, &up_w.c, &down_w.c), &out.mlp_rf, &cap.mlp.table,
            cap.mlp.xc_frac, cap.x3_frac, dims, x3_claim, &mut vt3, &proof, &wrong,
        )
        .is_none(),
        "a lookup table that is not the public SiLU spec must reject"
    );
}
