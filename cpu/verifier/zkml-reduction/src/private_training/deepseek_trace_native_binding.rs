//! One verifier-owned native RMS row, bound to ORIGINAL committed trace cells.
//! The complete native Case/layout factory remains authority. No Graph, cell
//! selector, private control input or acceptance flag is read from a proof.
use super::{deepseek_native_s8 as native, deepseek_trace_binding as binding};
use binding::{coordinator::{self, streaming, stream_io, Anchor, Statement}, Origin};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

pub const KERNEL: &str = "input-rms-forward-row0-v1";
pub const MAX_STREAM_BYTES: u64 = 512 << 20;
pub const MAX_STREAM_EVENTS: usize = 64;
pub const POLICY: &[u8] = b"deepseek-original-native-kernel-v1;hard-pinned-S8-layout-and-native-case;input-rms-forward-row0;16-inputs-and19-claims;BF16-input-idempotence-without-FTZ;all-selected-claims-anchored;public-zero-controls-only;original-page-prefixes;streamed-approved-Graph;strict-EOF;no-fullstep-or-fulltraining\0";

pub struct Spec {
    pub statement: Statement,
    /// Statement origin index -> original ordered trace page index.
    pub page_indices: Vec<usize>,
}

pub fn stream_limits() -> Value {
    json!({"max_total_bytes":MAX_STREAM_BYTES,"max_events":MAX_STREAM_EVENTS})
}

fn exact_fields(v: &Value, names: &[&str], label: &str) -> Result<(), String> {
    let o = v.as_object().ok_or_else(|| label.to_owned())?;
    if o.len() != names.len() || !o.keys().all(|k| names.contains(&k.as_str())) {
        return Err(label.to_owned());
    }
    Ok(())
}

fn typed_input(graph:&mut super::fp32_graph::Graph,node:usize,dtype:&str)->Result<(),String>{
    match dtype {
        "f32" => Ok(()),
        "bf16" => {let copied=graph.bf16_cast(node);graph.assert_equal(node,copied);Ok(())},
        _ => Err("native row typed source admission".into()),
    }
}

fn selected_claims(case: &native::trace::Case) -> Result<Vec<native::trace::Claim>, String> {
    const F: &str = "root/e0079:scan/iter0000/";
    let targets = [("e0012:reduce_sum",1), ("e0014:add",1), ("e0015:rsqrt",1),
                   ("e0019:convert_element_type",8), ("e0021:mul",8)];
    let mut out = Vec::new();
    for (suffix, count) in targets {
        let id = format!("{F}{suffix}/out0");
        let cells = case.claims.iter().filter(|c|c.cell.semantic_id == id && c.cell.element < count).cloned().collect::<Vec<_>>();
        if cells.len() != count || cells.iter().enumerate().any(|(i,c)|c.cell.element != i) {
            return Err("approved native row claim inventory".into());
        }
        out.extend(cells);
    }
    Ok(out)
}

pub fn spec(expected: &Value) -> Result<Spec, String> {
    exact_fields(expected, &["schema","kernel_id","binding","layout","trace_pages","stream_limits"], "native expected fields")?;
    if expected["schema"] != "deepseek-original-native-kernel-expected-v1" || expected["kernel_id"] != KERNEL
        || expected["stream_limits"] != stream_limits() {
        return Err("approved native kernel identity/stream limits".into());
    }
    let context = &expected["binding"];
    exact_fields(context, &["profile_id","run_id","step","registration_digest","record_digest","trace_header_sha256","trace_layout_sha256"], "native binding fields")?;
    if context["profile_id"] != native::PROFILE || !(1..=2).contains(&binding::number(&context["step"])?) {
        return Err("native registered profile/step".into());
    }
    for key in ["run_id","registration_digest","record_digest","trace_header_sha256","trace_layout_sha256"] {
        binding::unhex(context[key].as_str().ok_or("native context digest")?)?;
    }
    if context["run_id"] == "0".repeat(64) {
        return Err("native zero run ID".into());
    }
    let layout = &expected["layout"];
    if binding::sha(&binding::canonical(layout)?) != context["trace_layout_sha256"].as_str().unwrap() {
        return Err("native externally approved layout digest".into());
    }
    let case = native::trace::extended_cases(layout)?.into_iter().find(|c|c.name == "input-rms-forward")
        .ok_or("approved native Case")?;
    let claims = selected_claims(&case)?;
    let outputs = claims.iter().map(|c|c.node).collect::<Vec<_>>();
    let mut subgraph = case.graph.subgraph(&outputs).map_err(|_|"native row subgraph")?;
    let controls = subgraph.project_inputs(&case.public_control_inputs()).map_err(|_|"native public row controls")?;
    if subgraph.graph.input_len != 16 || subgraph.graph.outputs.len() != 19 || claims.len() != 19 {
        return Err("approved native row source/output census".into());
    }
    let (_, total) = binding::entries(layout)?;
    let pages = expected["trace_pages"].as_array().ok_or("native trace pages")?;
    if pages.len() != total.div_ceil(binding::PAGE_DATA) || pages.len() > binding::MAX_PAGES {
        return Err("native original page census".into());
    }
    let mut roots = Vec::new();
    let mut unique = BTreeSet::new();
    for (index, page) in pages.iter().enumerate() {
        exact_fields(page, &["page_index","logical_offset","count","descriptor"], "native original page fields")?;
        let offset=index*binding::PAGE_DATA;
        let count=binding::PAGE_DATA.min(total-offset);
        if binding::number(&page["page_index"])? != index || binding::number(&page["logical_offset"])? != offset
            || binding::number(&page["count"])? != count {return Err("native original ordered page geometry".into());}
        let d=&page["descriptor"];
        exact_fields(d,&["scheme","root","variables","hide","queries","opening_cap","dtype","shape","logical_words"],"native original descriptor fields")?;
        let root=binding::parse_root(d)?;
        if !unique.insert(root.commitment.root) || root.commitment.root == [0;32]
            || d["scheme"]!="native-hiding-pcs-v1" || d["queries"]!=896 || d["opening_cap"]!=5 || d["dtype"]!="u32"
            || d["shape"]!=json!([24+count]) || binding::number(&d["logical_words"])?!=24+count {
            return Err("native original root/type/geometry alias".into());
        }
        roots.push(root);
    }
    let input_cells=subgraph.input_indices.iter().map(|&i|case.inputs.get(i).cloned().ok_or("native Case input map"))
        .collect::<Result<Vec<_>,_>>()?;
    for (node, cell) in input_cells.iter().enumerate() {
        let entry=layout["entries"].as_array().unwrap().iter().find(|e|e["semantic_id"]==cell.semantic_id)
            .ok_or("native typed input entry")?;
        // Original typed source words must ALREADY be expanded BF16; casting
        // only for arithmetic would silently permit nonzero discarded bits.
        typed_input(&mut subgraph.graph,node,entry["dtype"].as_str().ok_or("native source dtype")?)?;
    }
    let mut selected_pages=BTreeSet::new();
    for c in input_cells.iter().chain(claims.iter().map(|c|&c.cell)) {
        if c.trace_index>=total {return Err("native cell trace range".into());}
        selected_pages.insert(c.trace_index/binding::PAGE_DATA);
    }
    let page_indices=selected_pages.into_iter().collect::<Vec<_>>();
    let page_to_origin=page_indices.iter().enumerate().map(|(i,&p)|(p,i)).collect::<BTreeMap<_,_>>();
    let originals=page_indices.iter().map(|&index| {
        let offset=index*binding::PAGE_DATA;let count=binding::PAGE_DATA.min(total-offset);
        Ok(Origin{root:roots[index].clone(),prefix:binding::prefix(index,offset,count,total,
            context["trace_header_sha256"].as_str().unwrap(),context["trace_layout_sha256"].as_str().unwrap())?,
            label:format!("trace-page-{index}")})
    }).collect::<Result<Vec<_>,String>>()?;
    let anchor = |id:String,node:usize,c:&native::trace::Cell| Anchor{id,node,origin:page_to_origin[&(c.trace_index/binding::PAGE_DATA)],
        index:24+c.trace_index%binding::PAGE_DATA};
    let mut anchors=input_cells.iter().enumerate().map(|(n,c)|anchor(format!("input-{n}:{}:{}",c.semantic_id,c.element),n,c)).collect::<Vec<_>>();
    anchors.extend(claims.iter().zip(&subgraph.graph.outputs).enumerate().map(|(i,(claim,&node))|
        anchor(format!("claim-{i}:{}:{}",claim.cell.semantic_id,claim.cell.element),node,&claim.cell)));
    let statement=Statement::new_streaming(&subgraph.graph,originals,anchors,&controls,
        json!({"schema":"deepseek-original-native-kernel-binding-v1","policy_sha256":binding::sha(POLICY),
               "expected":expected}),streaming::Limits{max_total_bytes:MAX_STREAM_BYTES,max_events:MAX_STREAM_EVENTS})?;
    statement.schedule()?;
    Ok(Spec{statement,page_indices})
}

pub fn receipt(expected: &Value, statement: &Statement, mut value: Value) -> Result<Value,String> {
    if value["verified"] != true || value["scope"] != "bounded-approved-graph" || value["streamed_events_verified"] != true {
        return Err("native genuine streamed Graph verification required".into());
    }
    value["schema"]=json!("deepseek-original-native-kernel-receipt-v1");
    value["scope"]=json!("bounded-original-native-kernel");
    value["kernel_id"]=expected["kernel_id"].clone();
    value["expected_sha256"]=json!(binding::sha(&binding::canonical(expected)?));
    value["graph_sha256"]=json!(statement.original_graph_digest);
    value["plan_sha256"]=json!(statement.plan.digest()?);
    value["bridge_verified"]=json!(true);
    value["captured_intermediate_claims_verified"]=json!(19);
    value["disclosed_private_source_words"]=json!(false);
    value["end_to_end_zero_knowledge_claim"]=json!(false);
    for key in ["whole_training_verified","full_step_verified","whole_chain_verified","all_trace_verified","raw_code_and_i64_capture_bridge_verified"] {
        value[key]=json!(false);
    }
    Ok(value)
}

fn independent_reader_result(mut verified:Value)->Result<Value,String> {
    // The independent reader verifies the actual bounded bytes and EOF.
    // Writer.finish instead verifies each emitted event. Normalize only this
    // internal reader result, never a receipt supplied by the proof owner.
    if verified["actual_stream_bytes_verified"] != true {
        return Err("native independent stream byte verification required".into());
    }
    verified["streamed_events_verified"]=json!(true);
    Ok(verified)
}

pub fn verify_reader(expected:&Value, input:impl Read)->Result<Value,String> {
    let s=spec(expected)?;
    let verified=independent_reader_result(stream_io::verify_reader(&s.statement,input)?)?;
    receipt(expected,&s.statement,verified)
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn unapproved_schema_kernel_and_budget_refuse() {
        for value in [json!({}),json!({"schema":"deepseek-original-native-kernel-expected-v1","kernel_id":"caller-graph",
            "binding":{},"layout":{},"trace_pages":[],"stream_limits":stream_limits()}),
            json!({"schema":"deepseek-original-native-kernel-expected-v1","kernel_id":KERNEL,
            "binding":{},"layout":{},"trace_pages":[],"stream_limits":{"max_total_bytes":u64::MAX,"max_events":64}})] {
            assert!(spec(&value).is_err());
        }
    }
    #[test] fn source_gathers_never_cross_the_first_row() {
        for index in [0, binding::PAGE_DATA-1, binding::PAGE_DATA, 152645] {
            assert!(24+index%binding::PAGE_DATA<coordinator::ROW);
        }
    }
    #[test] fn original_bf16_source_is_not_only_a_rounded_operand() {
        let mut graph=super::super::fp32_graph::Graph::new(1);
        let output=graph.bf16_cast(0);graph.outputs=vec![output];
        assert!(graph.eval(&[0x3f800001]).is_ok());
        typed_input(&mut graph,0,"bf16").unwrap();
        assert!(graph.eval(&[0x3f800001]).is_err());
        assert!(graph.eval(&[0x00010000]).is_ok());
        assert!(graph.eval(&[0x80000000]).is_ok());
    }
    #[test] fn writer_metadata_does_not_satisfy_the_independent_reader_guard() {
        // Metadata guard regression only; no synthetic value is proof evidence.
        assert!(independent_reader_result(json!({"streamed_events_verified":true})).is_err());
        assert!(independent_reader_result(json!({"actual_stream_bytes_verified":false,"streamed_events_verified":true})).is_err());
        assert_eq!(independent_reader_result(json!({"actual_stream_bytes_verified":true})).unwrap()["streamed_events_verified"],true);
    }
}
