//! Public proof metadata taken from resident forward inputs and captures.

use crate::fp8::Fp8;
use super::forward::{LayerCapture, LayerWeights};
use zkml_reduction::resident::model::exponents::{
    AttnConstantsRef, DeclaredLayerFracs, LayerLeafFracs,
};

/// Build [`LayerLeafFracs`] from the PUBLIC weights the caller handed the
/// forward. Mirrors `resident::model::forward`'s own leaf reads
/// mechanism-for-mechanism; see the field docs for why up/down differ from the
/// attention projections.
pub fn layer_leaf_fracs(lw: &LayerWeights<'_>) -> LayerLeafFracs {
    let ws = lw.scales;
    // WALL #5a: the committed tensor is `code·2^-s`, so its leaf exponent is the
    // code grid shifted by the PUBLIC per-tensor export scale
    // (`scale::WeightScales`). Reading the code grid alone — which is what this
    // did — held the prover's declarations to the frac of a tensor nobody
    // multiplies. `scale::scaled_weight_field` and `scale::scaled_weight_frac`
    // are the two halves of one definition; the forward's mirror is
    // `resident::model::forward::weight_frac`.
    // FUSED: this used to be `leaf_frac(&scaled_weight_field(w, s))`, a map
    // straight into a reduce whose intermediate is one field element per weight —
    // 134 MiB per MLP tensor at real 1B dims, built three times per layer purely
    // to scan and drop. The allocator churn that produced was slowing untouched
    // memory-bound leaves elsewhere in the prove phase by 28–36%. See
    // `scale::scaled_weight_leaf_frac`.
    let leaf = |w: &[Fp8], s: i32, what: &str| -> u32 {
        crate::scale::scaled_weight_leaf_frac(w, s)
            .unwrap_or_else(|| panic!("MLP {what} weights are not a bounded dyadic leaf"))
            .get()
    };
    let fmt = |w: &[Fp8], s: i32| crate::scale::scaled_weight_frac(crate::scale::quantized_frac(w), s).get();
    LayerLeafFracs {
        wq: lw.heads.iter().map(|h| fmt(h.wq, ws.wq)).collect(),
        wo: lw.heads.iter().map(|h| fmt(h.wo, ws.wo)).collect(),
        wk: lw.kv.iter().map(|g| fmt(g.wk, ws.wk)).collect(),
        wv: lw.kv.iter().map(|g| fmt(g.wv, ws.wv)).collect(),
        gate: leaf(lw.wgate, ws.gate, "gate"),
        up: leaf(lw.wup, ws.up, "up"),
        down: leaf(lw.wdown, ws.down, "down"),
        silu: crate::scale::leaf_frac(lw.silu_table)
            .expect("SiLU table is a bounded dyadic leaf")
            .get(),
    }
}

/// Read the per-layer exponent declarations from the forward capture.
pub fn declared_layer_fracs(cap: &LayerCapture) -> DeclaredLayerFracs {
    let ac = &cap.attn_cap;
    DeclaredLayerFracs {
        x: cap.x_frac,
        n1: ac.n1_frac,
        v_pre: ac.v_pre_frac,
        rope_out: ac.rope_out_frac,
        attn: ac.attn_frac,
        avn: ac.avn_frac,
        num: ac.heads.iter().map(|h| h.num_frac).collect(),
        xc: cap.mlp.xc_frac,
        normed_edge: cap.mlp.normed_edge.as_ref().map(|e| (e.frac, e.op_frac)),
        gate: cap.mlp.gate_frac,
        h: cap.mlp.h_frac,
        h_op: cap.mlp.h_op_frac,
        h_s: cap.mlp.h_s,
        h_op_block: cap.mlp.h_op_block,
        out: cap.out_frac,
        x3: cap.x3_frac,
    }
}

/// Borrow the attention constants recorded by the forward pass.
pub fn attn_constants_of(cap: &LayerCapture) -> AttnConstantsRef<'_> {
    let ac = &cap.attn_cap;
    AttnConstantsRef {
        c_scale: ac.c_scale,
        rope_c: &ac.rope_c,
        rope_s: &ac.rope_s,
        tables: &ac.tables,
    }
}
