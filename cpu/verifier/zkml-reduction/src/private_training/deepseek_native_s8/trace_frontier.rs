//! Native precision cuts that a JAXpr BF16->F32 spelling does not describe.
//! These are fixed kernel stages; no private-value-dependent replacement exists.
use super::super::{attention, norm, rope};
use super::*;
use crate::private_training::fp32_graph::{Node, Op};
/// Conditional pin for the separately materialized F32 final-norm replay field.
/// It is not a universal compiler-refinement or historical scratch claim.
pub const FINAL_RMS_RAW_POLICY: &str = "s8-final-rms-materialized-f32-direct-fma-v2;correction-product-native-before-round-ftz;direct-term-single-fma;bf16-consumer-unchanged";
fn binary(
    l: &Layout,
    name: &str,
    a: &str,
    b: &str,
    count: usize,
    op: Op,
    raw: Option<&str>,
    rounded: Option<&str>,
) -> Result<Case, String> {
    let (mut graph, inputs, n) = l.inputs(&[(a, "bf16", count), (b, "bf16", count)])?;
    let mut full = Vec::with_capacity(count);
    let mut bf = Vec::with_capacity(count);
    for i in 0..count {
        let a = graph.flush(n[0][i]);
        let b = graph.flush(n[1][i]);
        let v = graph.native_operation_simplified(op, a, Some(b), None);
        let v = graph.flush(v);
        full.push(v);
        bf.push(graph.bf16_cast(v));
    }
    let mut claims = Vec::new();
    if let Some(id) = raw {
        claims.extend(l.claims(&full, id, "f32")?);
    }
    if let Some(id) = rounded {
        claims.extend(l.claims(&bf, id, "bf16")?);
    }
    Ok(finish(name, graph, inputs, claims))
}
pub(super) fn cases(l: &Layout) -> Result<Vec<Case>, String> {
    let mut out = Vec::new();
    for (name, pre, score, target) in [
        (
            "attention-native-exp32-forward",
            F,
            "e0061:dot_general",
            "e0069:convert_element_type",
        ),
        (
            "attention-native-exp32-remat",
            B,
            "e0105:dot_general",
            "e0114:convert_element_type",
        ),
    ] {
        let source = path(pre, score);
        let (mut graph, inputs, n) = l.inputs(&[(&source, "bf16", 64)])?;
        let f =
            attention::append_forward(&mut graph, &n[0]).map_err(|_| "native attention exp32")?;
        let claims = l.claims(&f.exponential, &path(pre, target), "f32")?;
        out.push(finish(name, graph, inputs, claims));
    }
    for (name, pre, a, b, raw, rounded) in [
        (
            "attention-residual-native-add32",
            F,
            "e0009:name",
            "e0083:convert_element_type",
            Some("e0085:convert_element_type"),
            "e0084:add",
        ),
        (
            "attention-residual-native-add32-remat",
            B,
            "e0009:name",
            "e0129:convert_element_type",
            Some("e0131:convert_element_type"),
            "e0130:add",
        ),
        (
            "mlp-residual-bf16",
            F,
            "e0084:add",
            "e0116:convert_element_type",
            None,
            "e0117:add",
        ),
        (
            "mlp-input-adjoint-add-bf16",
            B,
            "e0175:reshape",
            "e0182:reshape",
            None,
            "e0183:add_any",
        ),
        (
            "post-attention-adjoint-native-add32",
            B,
            "input0012",
            "e0199:convert_element_type",
            Some("e0201:convert_element_type"),
            "e0200:add_any",
        ),
        (
            "key-value-input-adjoint-add-bf16",
            B,
            "e0254:reshape",
            "e0261:reshape",
            None,
            "e0262:add_any",
        ),
        (
            "query-key-value-input-adjoint-add-bf16",
            B,
            "e0262:add_any",
            "e0269:reshape",
            None,
            "e0270:add_any",
        ),
        (
            "embedding-residual-adjoint-add-bf16",
            B,
            "e0200:add_any",
            "e0286:convert_element_type",
            None,
            "e0287:add_any",
        ),
    ] {
        let p = |s: &str| {
            if s.starts_with("input") {
                format!("{pre}{s}")
            } else {
                path(pre, s)
            }
        };
        let a = p(a);
        let b = p(b);
        let raw = raw.map(p);
        let rounded = p(rounded);
        out.push(binary(
            l,
            name,
            &a,
            &b,
            64,
            Op::Add,
            raw.as_deref(),
            Some(&rounded),
        )?);
    }
    out.push(binary(
        l,
        "mlp-up-adjoint-native-product32",
        &path(B, "e0152:jit"),
        &path(B, "e0167:reshape"),
        128,
        Op::Mul,
        Some(&path(B, "e0171:convert_element_type")),
        Some(&path(B, "e0169:mul")),
    )?);
    {
        let q = path(B, "e0031:convert_element_type");
        let k = path(B, "e0038:convert_element_type");
        let dq = path(B, "e0228:dot_general");
        let dk = path(B, "e0227:dot_general");
        let (mut graph, inputs, n) = l.inputs(&[
            (&q, "bf16", 64),
            (&k, "bf16", 64),
            (&dq, "bf16", 64),
            (&dk, "bf16", 64),
        ])?;
        let f = rope::append_forward(&mut graph, &n[0], &n[1])
            .map_err(|_| "RoPE native unrounded forward")?;
        let b = rope::append_backward(&mut graph, &f, &n[2], &n[3])
            .map_err(|_| "RoPE native unrounded VJP")?;
        let mut claims = l.claims(&b.dk_fp32, &path(B, "e0256:convert_element_type"), "f32")?;
        claims.extend(l.claims(&b.dq_fp32, &path(B, "e0264:convert_element_type"), "f32")?);
        out.push(finish(
            "rope-native-unrounded-adjoint-add32",
            graph,
            inputs,
            claims,
        ));
    }
    for (name, pre, x, gain, dy, skip, gained, dot, ratio, raw, kind) in [
        (
            "final-rms-native-fused-intermediates",
            "root/",
            "e0080:convert_element_type",
            "e0013:convert_element_type",
            "e0131:reshard",
            None,
            "e0136:convert_element_type",
            "e0140:reduce_sum",
            "e0087:div",
            "e0146:add_any",
            norm::Kind::Final,
        ),
        (
            "post-rms-native-fused-intermediates",
            B,
            "e0131:convert_element_type",
            "e0008:name",
            "e0183:add_any",
            Some("input0012"),
            "e0188:convert_element_type",
            "e0192:reduce_sum",
            "e0138:div",
            "e0198:add_any",
            norm::Kind::PostAttention,
        ),
        (
            "input-rms-native-fused-intermediates",
            B,
            "e0010:convert_element_type",
            "e0007:name",
            "e0270:add_any",
            Some("e0200:add_any"),
            "e0275:convert_element_type",
            "e0279:reduce_sum",
            "e0017:div",
            "e0285:add_any",
            norm::Kind::Input,
        ),
    ] {
        let x = path(pre, x);
        let gain = path(pre, gain);
        let dy = path(pre, dy);
        let skip = skip.map(|id| {
            if id.starts_with("input") {
                format!("{pre}{id}")
            } else {
                path(pre, id)
            }
        });
        let mut tensors = vec![
            (&x[..], "f32", 64),
            (&gain[..], "bf16", 8),
            (&dy[..], "bf16", 64),
        ];
        if let Some(ref id) = skip {
            tensors.push((&id[..], "bf16", 64));
        }
        let (mut graph, inputs, n) = l.inputs(&tensors)?;
        let f =
            norm::append_fp32(&mut graph, &n[0], &n[1]).map_err(|_| "native RMS fused forward")?;
        let b = norm::append_backward(
            &mut graph,
            &f,
            &n[2],
            kind,
            if skip.is_some() { Some(&n[3]) } else { None },
        )
        .map_err(|_| "native RMS fused backward")?;
        let mut full = b
            .rms_dx
            .iter()
            .map(|&n| match graph.nodes[n] {
                Node::Bf16Cast { a } => Ok(a),
                _ => Err("native RMS final cast boundary"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if kind == norm::Kind::Final {
            // Recorded S8 HLO comp74 forms add(mul.284 DIRECT,mul.281 CORRECTION).
            // Its separately materialized F32 replay value contracts the DIRECT
            // term. The original BF16 consumer above keeps its old row recipe.
            // Both private captures match this fixed public cut (0 vs19/18 for
            // correction contraction, and16/16 for separate products+add).
            let mut native = Vec::with_capacity(64);
            for (i, &raw) in full.iter().enumerate() {
                let op = match graph.nodes[raw] {
                    Node::Flush { a } => a,
                    _ => return Err("native RMS FMA flush boundary".into()),
                };
                let (coefficient, x) = match graph.nodes[op] {
                    Node::Operation {
                        op: Op::NativeFma,
                        a,
                        b: Some(x),
                        c: Some(_),
                    } => (a, x),
                    _ => return Err("native RMS FMA expression boundary".into()),
                };
                let correction =
                    graph.native_operation_simplified(Op::Mul, coefficient, Some(x), None);
                let correction = graph.flush(correction);
                let direct_fma = graph.native_operation_simplified(
                    Op::Fma,
                    f.inverse_rms[i / 8],
                    Some(b.gained_dy_fp32[i]),
                    Some(correction),
                );
                native.push(graph.flush(direct_fma));
            }
            full = native;
        }
        let mut claims = l.claims(&b.gained_dy_fp32, &path(pre, gained), "f32")?;
        claims.extend(l.claims(&b.row_dot, &path(pre, dot), "f32")?);
        claims.extend(l.claims(&b.inverse_variance, &path(pre, ratio), "f32")?);
        claims.extend(l.claims(&full, &path(pre, raw), "f32")?);
        out.push(finish(name, graph, inputs, claims));
    }
    Ok(out)
}
