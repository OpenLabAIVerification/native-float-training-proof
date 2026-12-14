//! Fixed S8 whole-tensor numerical boundaries, pending numeric admission.
//! Dependencies/orientations come from the public structural JAXpr, never the
//! private tensor values. No per-value schedule selection is possible.
use super::super::{attention, dot, embedding, loss};
use super::*;
pub(super) fn cases(l: &Layout) -> Result<Vec<Case>, String> {
    let mut out = Vec::new();
    // All eleven native NONprojection dots are exactly8x8x8. Matrix views are
    // fixed by the public dot_general contraction axes, not inferred from values.
    for (name, left, right, ldt, rdt, tl, tr, rounded, eigen, target) in [
        (
            "attention-qk-forward",
            path(F, "e0060:mul"),
            path(F, "e0058:transpose"),
            "bf16",
            "bf16",
            false,
            true,
            true,
            false,
            path(F, "e0061:dot_general"),
        ),
        (
            "attention-pv-forward",
            path(F, "e0073:div"),
            path(F, "e0059:transpose"),
            "bf16",
            "bf16",
            false,
            false,
            true,
            false,
            path(F, "e0074:dot_general"),
        ),
        (
            "head-logits",
            "root/e0114:shard_map/body/e0000:reshape/out0".into(),
            "root/e0114:shard_map/body/input0002".into(),
            "bf16",
            "bf16",
            false,
            false,
            false,
            false,
            "root/e0114:shard_map/body/e0002:dot_general/out0".into(),
        ),
        (
            "head-weight-vjp-eigen",
            "root/e0129:shard_map/body/e0006:add_any/out0".into(),
            "root/e0129:shard_map/body/input0002".into(),
            "f32",
            "bf16",
            true,
            false,
            false,
            true,
            "root/e0129:shard_map/body/e0007:dot_general/out0".into(),
        ),
        (
            "head-input-vjp",
            "root/e0129:shard_map/body/e0006:add_any/out0".into(),
            "root/e0129:shard_map/body/input0001".into(),
            "f32",
            "bf16",
            false,
            true,
            false,
            false,
            "root/e0129:shard_map/body/e0010:dot_general/out0".into(),
        ),
        (
            "attention-qk-remat",
            path(B, "e0104:mul"),
            path(B, "e0092:transpose"),
            "bf16",
            "bf16",
            false,
            true,
            true,
            false,
            path(B, "e0105:dot_general"),
        ),
        (
            "attention-pv-remat",
            path(B, "e0118:div"),
            path(B, "e0093:transpose"),
            "bf16",
            "bf16",
            false,
            false,
            true,
            false,
            path(B, "e0120:dot_general"),
        ),
        (
            "attention-value-vjp",
            path(B, "e0209:reshape"),
            path(B, "e0118:div"),
            "bf16",
            "bf16",
            true,
            false,
            true,
            false,
            path(B, "e0210:dot_general"),
        ),
        (
            "attention-probability-vjp",
            path(B, "e0209:reshape"),
            path(B, "e0093:transpose"),
            "bf16",
            "bf16",
            false,
            true,
            true,
            false,
            path(B, "e0212:dot_general"),
        ),
        (
            "attention-key-vjp",
            path(B, "e0226:jit"),
            path(B, "e0104:mul"),
            "bf16",
            "bf16",
            true,
            false,
            true,
            false,
            path(B, "e0227:dot_general"),
        ),
        (
            "attention-query-vjp",
            path(B, "e0226:jit"),
            path(B, "e0092:transpose"),
            "bf16",
            "bf16",
            false,
            false,
            true,
            false,
            path(B, "e0228:dot_general"),
        ),
    ] {
        let (mut graph, inputs, n) = l.inputs(&[(&left, ldt, 64), (&right, rdt, 64)])?;
        let a = if tl {
            dot::transpose(&n[0]).map_err(|_| "dot lhs view")?
        } else {
            n[0].clone()
        };
        let b = if tr {
            dot::transpose(&n[1]).map_err(|_| "dot rhs view")?
        } else {
            n[1].clone()
        };
        let nodes = dot::append(
            &mut graph,
            &a,
            &b,
            if eigen {
                dot::Tail::EigenOnePlusZero
            } else {
                dot::Tail::Ynn
            },
            rounded,
        )
        .map_err(|_| "S8 native dot construction")?;
        let claims = l.claims(&nodes, &target, if rounded { "bf16" } else { "f32" })?;
        out.push(finish(name, graph, inputs, claims));
    }
    for (name, pre, score, maximum, exp, denom, prob, back) in [
        (
            "attention-probabilities-forward",
            F,
            "e0061:dot_general",
            "e0063:reduce_max",
            "e0068:exp",
            "e0072:convert_element_type",
            "e0073:div",
            false,
        ),
        (
            "attention-probabilities-remat-and-vjp",
            B,
            "e0105:dot_general",
            "e0108:reduce_max",
            "e0113:exp",
            "e0117:convert_element_type",
            "e0118:div",
            true,
        ),
    ] {
        let score = path(pre, score);
        let incoming = path(pre, "e0212:dot_general");
        let mut tensors = vec![(&score[..], "bf16", 64)];
        if back {
            tensors.push((&incoming, "bf16", 64));
        }
        let (mut graph, inputs, n) = l.inputs(&tensors)?;
        let f = attention::append_forward(&mut graph, &n[0]).map_err(|_| "S8 attention forward")?;
        let rounded_exp = f
            .exponential
            .iter()
            .map(|&n| graph.bf16_cast(n))
            .collect::<Vec<_>>();
        let mut claims = l.claims(&f.row_maximum, &path(pre, maximum), "bf16")?;
        claims.extend(l.claims(&rounded_exp, &path(pre, exp), "bf16")?);
        claims.extend(l.claims(&f.denominator, &path(pre, denom), "bf16")?);
        claims.extend(l.claims(&f.probability, &path(pre, prob), "bf16")?);
        if back {
            let b = attention::append_backward(&mut graph, &f, &n[1])
                .map_err(|_| "S8 attention VJP")?;
            claims.extend(l.claims(&b, &path(pre, "e0226:jit"), "bf16")?);
        }
        out.push(finish(name, graph, inputs, claims));
    }
    {
        let logits = "root/e0114:shard_map/body/e0002:dot_general/out0";
        let tokens = "root/e0017:reshard/out0";
        let (mut graph, inputs, n) = l.inputs(&[(logits, "f32", 64), (tokens, "i32", 8)])?;
        let ids: [NodeId; 8] = n[1].clone().try_into().map_err(|_| "eight loss tokens")?;
        let f = loss::append_loss(&mut graph, &n[0], &ids).map_err(|_| "S8 native loss")?;
        let mut claims = l.claims(&f.labels, "root/e0096:jit/out0", "i32")?;
        claims.extend(l.claims(
            &f.exponentials,
            "root/e0114:shard_map/body/e0004:cond/out1",
            "f32",
        )?);
        claims.extend(l.claims(
            &f.denominators,
            "root/e0114:shard_map/body/e0004:cond/out2",
            "f32",
        )?);
        claims.extend(l.claims(
            &f.target_logits,
            "root/e0114:shard_map/body/e0015:gather/out0",
            "f32",
        )?);
        claims.extend(l.claims(
            &f.row_loss,
            "root/e0114:shard_map/body/e0016:sub/out0",
            "f32",
        )?);
        claims.extend(l.claims(&[f.loss], "root/e0123:add/out0", "f32")?);
        claims.extend(l.claims(
            &f.logits_grad,
            "root/e0129:shard_map/body/e0006:add_any/out0",
            "f32",
        )?);
        out.push(finish(
            "shifted-cross-entropy-and-vjp",
            graph,
            inputs,
            claims,
        ));
    }
    {
        let tokens = "root/e0017:reshard/out0";
        let masters = "root/e0016:reshard/out0";
        let (mut graph, inputs, n) = l.inputs(&[(tokens, "i32", 8), (masters, "bf16", 64)])?;
        let ids: [NodeId; 8] = n[0]
            .clone()
            .try_into()
            .map_err(|_| "eight embedding tokens")?;
        let w: [NodeId; 64] = n[1].clone().try_into().map_err(|_| "embedding words")?;
        let f = embedding::append(&mut graph, &ids, &w).map_err(|_| "S8 embedding gather")?;
        let claims = l.claims(&f.activations, "root/e0022:gather/out0", "bf16")?;
        out.push(finish("embedding-gather", graph, inputs, claims));
        let (mut graph, inputs, n) =
            l.inputs(&[(tokens, "i32", 8), ("root/e0150:reshard/out0", "bf16", 64)])?;
        let ids: [NodeId; 8] = n[0]
            .clone()
            .try_into()
            .map_err(|_| "eight scatter tokens")?;
        let incoming: [NodeId; 64] = n[1].clone().try_into().map_err(|_| "scatter words")?;
        let f = embedding::append_backward(&mut graph, &ids, &incoming)
            .map_err(|_| "S8 embedding scatter")?;
        let claims = l.claims(&f, "root/e0152:scatter-add/out0", "bf16")?;
        out.push(finish("embedding-scatter-vjp", graph, inputs, claims));
    }
    Ok(out)
}
