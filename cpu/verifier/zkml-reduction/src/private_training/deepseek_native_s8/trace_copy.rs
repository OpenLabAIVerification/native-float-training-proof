//! Approved pure layout/rounding map generated from PUBLIC JAXpr structure.
//! No reduction/FMA or general JAX primitive lowering occurs here. The eleven
//! compiler precision bypasses are handled by native frontier kernels instead.
use super::*;
use std::collections::BTreeSet;
struct Source {
    id: Option<String>,
    dtype: String,
    count: usize,
    literal_words: Option<Vec<u32>>,
}
struct Copy {
    primitive: String,
    inputs: Vec<Source>,
    output: Source,
    cast_bf16: Vec<bool>,
    flush_after: bool,
    map: Vec<[usize; 2]>,
}
struct Plan {
    schema: String,
    profile_id: String,
    layout_sha256: String,
    scope: String,
    ops: Vec<Copy>,
    raw_word_ops: Value,
    native_unrounded_bypasses: Value,
}
fn exact_fields(v: &Value, keys: &[&str]) -> Result<(), String> {
    let o = v.as_object().ok_or("copy plan object")?;
    if o.len() != keys.len() || !o.keys().all(|k| keys.contains(&k.as_str())) {
        return Err("copy plan unknown/missing fields".into());
    }
    Ok(())
}
fn text_field(v: &Value) -> Result<String, String> {
    let s = v.as_str().ok_or("copy plan string")?;
    if s.is_empty() || s.len() > 2048 {
        return Err("copy plan string admission".into());
    }
    Ok(s.to_owned())
}
fn source(v: &Value) -> Result<Source, String> {
    let has_id = v.get("id").is_some();
    let has_words = v.get("literal_words").is_some();
    if has_id == has_words {
        return Err("copy source descriptor alternatives".into());
    }
    exact_fields(
        v,
        if has_id {
            &["id", "dtype", "count"]
        } else {
            &["dtype", "count", "literal_words"]
        },
    )?;
    let dtype = text_field(&v["dtype"])?;
    let count = binding::number(&v["count"])?;
    if count > 4096 {
        return Err("copy source count admission".into());
    }
    let id = if has_id {
        Some(text_field(&v["id"])?)
    } else {
        None
    };
    let literal_words = if has_words {
        let a = v["literal_words"].as_array().ok_or("copy literal words")?;
        if a.len() != count {
            return Err("copy literal word count".into());
        }
        Some(
            a.iter()
                .map(|w| {
                    u32::try_from(w.as_u64().ok_or("copy literal u32")?)
                        .map_err(|_| "copy literal u32")
                })
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        None
    };
    Ok(Source {
        id,
        dtype,
        count,
        literal_words,
    })
}
fn parse_plan(bytes: &[u8]) -> Result<Plan, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| "approved public copy plan JSON")?;
    exact_fields(
        &v,
        &[
            "schema",
            "profile_id",
            "layout_sha256",
            "scope",
            "ops",
            "raw_word_ops",
            "native_unrounded_bypasses",
        ],
    )?;
    let a = v["ops"].as_array().ok_or("copy operation array")?;
    if a.len() > 2048 {
        return Err("copy operation admission".into());
    }
    let mut ops = Vec::with_capacity(a.len());
    for o in a {
        exact_fields(
            o,
            &[
                "primitive",
                "inputs",
                "output",
                "cast_bf16",
                "flush_after",
                "map",
            ],
        )?;
        let primitive = text_field(&o["primitive"])?;
        let ins = o["inputs"].as_array().ok_or("copy inputs")?;
        if ins.len() > 16 {
            return Err("copy input admission".into());
        }
        let inputs = ins.iter().map(source).collect::<Result<Vec<_>, _>>()?;
        let output = source(&o["output"])?;
        if output.id.is_none() {
            return Err("copy output must be a trace cell".into());
        }
        let flags = o["cast_bf16"].as_array().ok_or("copy cast flags")?;
        if flags.len() != inputs.len() {
            return Err("copy cast flag count".into());
        }
        let cast_bf16 = flags
            .iter()
            .map(|x| x.as_bool().ok_or("copy cast Boolean"))
            .collect::<Result<Vec<_>, _>>()?;
        let flush_after = o["flush_after"].as_bool().ok_or("copy flush Boolean")?;
        let indices = o["map"].as_array().ok_or("copy permutation")?;
        if indices.len() != output.count {
            return Err("copy permutation count".into());
        }
        let mut map = Vec::with_capacity(indices.len());
        for index in indices {
            let pair = index.as_array().ok_or("copy permutation pair")?;
            if pair.len() != 2 {
                return Err("copy permutation pair length".into());
            }
            map.push([binding::number(&pair[0])?, binding::number(&pair[1])?]);
        }
        ops.push(Copy {
            primitive,
            inputs,
            output,
            cast_bf16,
            flush_after,
            map,
        });
    }
    Ok(Plan {
        schema: text_field(&v["schema"])?,
        profile_id: text_field(&v["profile_id"])?,
        layout_sha256: text_field(&v["layout_sha256"])?,
        scope: text_field(&v["scope"])?,
        ops,
        raw_word_ops: v["raw_word_ops"].clone(),
        native_unrounded_bypasses: v["native_unrounded_bypasses"].clone(),
    })
}
fn cells(l: &Layout, s: &Source) -> Result<Vec<Cell>, String> {
    if s.id.is_some() == s.literal_words.is_some() || s.count > 4096 {
        return Err("copy source descriptor".into());
    }
    match (&s.id, &s.literal_words) {
        (Some(id), None) => l.cells(id, &s.dtype, s.count),
        (None, Some(w)) if w.len() == s.count => Ok(Vec::new()),
        _ => Err("copy source literal count".into()),
    }
}
pub(super) fn case(l: &Layout) -> Result<Case, String> {
    let bytes = include_bytes!("copy_plan.json");
    if bytes.len() > 1 << 20 {
        return Err("approved copy plan byte cap".into());
    }
    let plan = parse_plan(bytes)?;
    if plan.schema != "deepseek-s8-raw-copy-plan-v1"
        || plan.profile_id != PROFILE
        || plan.layout_sha256 != LAYOUT_SHA256
        || plan.scope != "pure-word-layout-aliases-and-f32-bf16-casts-only;no-arithmetic-lowering"
        || plan.ops.len() > 2048
    {
        return Err("approved public copy plan header".into());
    }
    // These are explicit UNSUPPORTED raw-word/type bridges, not accepted F32
    // constraints. The separately owned UInt32/Circuit stage must cover them.
    if !plan.raw_word_ops.is_array() || !plan.native_unrounded_bypasses.is_object() {
        return Err("copy plan declared gaps".into());
    }
    let mut external = BTreeMap::<usize, Cell>::new();
    let mut produced = BTreeSet::new();
    let mut output_words = 0usize;
    for op in &plan.ops {
        if op.primitive.is_empty()
            || op.inputs.len() > 16
            || op.cast_bf16.len() != op.inputs.len()
            || op.map.len() != op.output.count
        {
            return Err("copy operation shape".into());
        }
        output_words = output_words
            .checked_add(op.output.count)
            .ok_or("copy census overflow")?;
        if output_words > 100000 {
            return Err("copy output word admission".into());
        }
        for s in &op.inputs {
            for cell in cells(l, s)? {
                if !produced.contains(&cell.trace_index) {
                    if external.len() >= 65536 && !external.contains_key(&cell.trace_index) {
                        return Err("copy input cell admission".into());
                    }
                    external.insert(cell.trace_index, cell);
                }
            }
        }
        for cell in cells(l, &op.output)? {
            produced.insert(cell.trace_index);
        }
    }
    let inputs = external.into_values().collect::<Vec<_>>();
    let mut graph = Graph::new(inputs.len());
    let mut values = inputs
        .iter()
        .enumerate()
        .map(|(i, c)| (c.trace_index, i))
        .collect::<BTreeMap<_, _>>();
    let mut claims = Vec::with_capacity(output_words);
    for op in &plan.ops {
        let mut source_nodes = Vec::new();
        for (i, s) in op.inputs.iter().enumerate() {
            if matches!(&s.dtype[..], "bool" | "u8" | "u32") {
                return Err("raw-word copy requires separate typed Circuit stage".into());
            }
            let mut nodes = if let Some(ref words) = s.literal_words {
                words.iter().map(|&w| graph.constant(w)).collect::<Vec<_>>()
            } else {
                cells(l, s)?
                    .iter()
                    .map(|c| {
                        values
                            .get(&c.trace_index)
                            .copied()
                            .ok_or("copy source ancestry".to_owned())
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            let expected_cast = s.dtype == "f32" && op.output.dtype == "bf16";
            if op.cast_bf16[i] != expected_cast
                || !(s.dtype == op.output.dtype
                    || s.dtype == "bf16" && op.output.dtype == "f32"
                    || expected_cast)
            {
                return Err("copy cast direction".into());
            }
            if expected_cast {
                nodes = nodes.into_iter().map(|n| graph.bf16_cast(n)).collect();
            }
            if op.flush_after {
                if op.output.dtype != "bf16" || op.primitive != "callback-bf16-rne-ftz" {
                    return Err("copy flush scope".into());
                }
                nodes = nodes.into_iter().map(|n| graph.flush(n)).collect();
            }
            source_nodes.push(nodes);
        }
        let targets = cells(l, &op.output)?;
        for (cell, [source, element]) in targets.into_iter().zip(&op.map) {
            let node = *source_nodes
                .get(*source)
                .and_then(|s| s.get(*element))
                .ok_or("copy permutation range")?;
            values.insert(cell.trace_index, node);
            claims.push(Claim { node, cell });
        }
    }
    Ok(finish(
        "native-pure-layout-copies-casts-and-callback-boundaries",
        graph,
        inputs,
        claims,
    ))
}
