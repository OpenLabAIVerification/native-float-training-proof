//! Typed authority for the private-only registration format.
//!
//! Digests passed to RegistryAuthority are independently approved verifier
//! inputs, never values learned from the submitted proof. Commitment history
//! validation alone is not a training proof or a proof of execution timing.
use std::collections::{BTreeMap, BTreeSet};
use serde_json::{Value, json};
use super::deepseek_trace_binding as common;
use crate::adamw_native_private_pcs::Root;

pub const PREFIX_WORDS: usize = 24;
pub const PAGE_DATA_WORDS: usize = 16360;
pub const PAGE_WORDS: usize = 16384;
pub const TRACE_WORDS: usize = 152646;
pub const TRACE_LAYOUT: &str = "8e29e2611a0d40664abb2442820fa1186140d5674c0899cd9b44e60ebd9feeb6";
pub const ARCHITECTURE_ROOT: &str = "4fbbdb7cdcd8da2af60795bc0c43f2496e47e11580388b1b0f57dfdd24170d55";
pub const STATE_ROLES: [&str; 7] = ["masters", "m", "v", "counters", "lr", "rng", "loader"];
pub const CHANGING_ROLES: [&str; 6] = ["masters", "m", "v", "counters", "rng", "loader"];
pub const INITIAL_ROLES: [&str; 9] = ["recipe", "dataset", "masters", "m", "v", "counters", "lr", "rng", "loader"];

pub fn role_words(role: &str) -> Result<usize, String> {
    Ok(match role { "recipe"=>64,"dataset"=>8203,"masters"|"m"|"v"=>792,
        "counters"=>3,"lr"=>1,"rng"=>2,"loader"=>6,"batch"=>27,"trace"=>TRACE_WORDS,
        _=>return Err("private object role".into()) })
}
pub fn role_code(role: &str) -> Result<u32, String> {
    ["recipe","dataset","masters","m","v","counters","lr","rng","loader","batch","trace"]
        .iter().position(|r|*r==role).map(|n|(n+1) as u32).ok_or("private object role".into())
}
pub fn public_digest(value: &Value) -> Result<String, String> {
    let mut b=b"TINY792-PRIVATE-PUBLIC-v1\0".to_vec();b.extend(common::canonical(value)?);Ok(common::sha(&b))
}
pub fn exact(value:&Value, keys:&[&str])->Result<(),String> {
    let obj=value.as_object().ok_or("private public metadata object")?;
    if obj.len()!=keys.len()||!obj.keys().all(|k|keys.contains(&k.as_str())) {return Err("private public metadata fields".into());}Ok(())
}
fn hex(value:&Value)->Result<String,String>{
    let s=value.as_str().ok_or("private public digest")?;common::unhex(s)?;Ok(s.to_owned())
}
fn roots(value:&Value, roles:&[&str])->Result<(),String>{exact(value,roles)?;for r in roles{hex(&value[*r])?;}Ok(())}

#[derive(Clone)]
pub struct GivenRoot {pub label:String,pub root:Root,pub prefix:Vec<u32>,pub message_words:usize,pub descriptor:Value}
#[derive(Clone, Debug)]
pub struct RegistryAuthority {registration_digest:String,record_digests:Vec<String>}
impl RegistryAuthority {
    /// Caller must obtain these pins from its own trusted recorder or review.
    pub fn from_independently_approved_digests(registration_digest:&str,record_digests:&[String])->Result<Self,String>{
        common::unhex(registration_digest)?;
        if record_digests.len()!=2{return Err("private authority two-step census".into());}
        for d in record_digests{common::unhex(d)?;}
        Ok(Self{registration_digest:registration_digest.to_owned(),record_digests:record_digests.to_vec()})
    }
}
#[derive(Clone)]
pub struct AcceptedRun {
    run_id:String,registration_digest:String,record_digests:Vec<String>,
    snapshots:Vec<BTreeMap<String,GivenRoot>>,recipe:GivenRoot,dataset:GivenRoot,
    batches:Vec<GivenRoot>,traces:Vec<Vec<GivenRoot>>,trace_layout:Value,
    training_policy:Option<Value>,
}
impl AcceptedRun {
    pub fn run_id(&self)->&str{&self.run_id}
    pub fn registration_digest(&self)->&str{&self.registration_digest}
    pub fn record_digests(&self)->&[String]{&self.record_digests}
    pub fn snapshots(&self)->&[BTreeMap<String,GivenRoot>]{&self.snapshots}
    pub fn recipe(&self)->&GivenRoot{&self.recipe}
    pub fn dataset(&self)->&GivenRoot{&self.dataset}
    pub fn batches(&self)->&[GivenRoot]{&self.batches}
    pub fn traces(&self)->&[Vec<GivenRoot>]{&self.traces}
    pub fn trace_layout(&self)->&Value{&self.trace_layout}
    pub fn training_policy(&self)->Option<&Value>{self.training_policy.as_ref()}
}

pub fn required_training_policy()->Value {
    json!({"schema":"tiny792-private-required-training-policy-v2",
        "factory":"tiny792-private126-s8-two-step-v2",
        "relation_id":"tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2",
        "native_arithmetic_policy":super::fp32_graph::NATIVE_ARITHMETIC_POLICY_ID,
        "required_components":126,"max_nodes":1usize<<21,
        "max_total_bytes":1u64<<41,"max_events":1usize<<20,
        "acceptance":"complete-required-inventory-original-root-audit-and-physical-EOF",
        "end_to_end_zero_knowledge_claim":false})
}

fn architecture()->Value{json!({"family":"marin-tiny-dense-llama","parameters":792,"layers":1,"hidden_width":8,"mlp_width":16,
    "vocabulary":8,"query_heads":1,"key_value_heads":1,"tied_embeddings":false,"linear_bias":false,
    "normalization":"rmsnorm-with-gains","activation":"silu-gated-mlp","attention":"causal","position_encoding":"rope"})}
fn role_inventory()->Value{let mut out=serde_json::Map::new();for r in ["recipe","dataset","masters","m","v","counters","lr","rng","loader","batch","trace"]{out.insert(r.into(),json!(role_words(r).expect("fixed")));}Value::Object(out)}
fn protocol(value:&Value)->Result<(),String>{
    let training=value["schema"]=="tiny792-private-registration-protocol-v2";
    if !training&&value["schema"]!="tiny792-private-registration-protocol-v1"{return Err("private protocol version".into());}
    let mut fields=vec!["schema","profile_id","step_slots","prefix_words","page_data_words","native_variables","native_queries","native_opening_cap","private_role_words","trace_layout","trace_layout_sha256","proof_order","whole_training_acceptance","end_to_end_zero_knowledge_claim"];
    if training{fields.push("training_policy");}
    exact(value,&fields)?;
    let mut expected=json!({"schema":value["schema"],"profile_id":common::PROFILE,"step_slots":2,
        "prefix_words":24,"page_data_words":PAGE_DATA_WORDS,"native_variables":15,"native_queries":896,"native_opening_cap":5,
        "private_role_words":role_inventory(),"trace_layout":value["trace_layout"],"trace_layout_sha256":TRACE_LAYOUT,
        "proof_order":"after-both-step-records","whole_training_acceptance":false,"end_to_end_zero_knowledge_claim":false});
    if training{expected["training_policy"]=required_training_policy();}
    if value!=&expected||common::sha(&common::canonical(&value["trace_layout"])?)!=TRACE_LAYOUT{return Err("private protocol fixed geometry".into());}Ok(())
}
fn context(run_id:&str,role:&str,step:usize,registration:Option<&str>,previous:Option<&str>,incoming:Option<&Value>,outgoing:Option<&Value>,batch:Option<&str>)->Value{
    json!({"schema":"tiny792-private-object-context-v1","run_id":run_id,"role":role,"step":step,
        "architecture_root":ARCHITECTURE_ROOT,"registration_digest":registration,"previous_digest":previous,
        "incoming_roots":incoming,"outgoing_roots":outgoing,"batch_root":batch})
}
pub fn page_prefix(context:&Value,role:&str,index:usize)->Result<Vec<u32>,String>{
    let words=role_words(role)?;let pages=words.div_ceil(PAGE_DATA_WORDS);
    if index>=pages{return Err("private object page index".into());}
    let mut out=vec![1431323460,1230131245,829828438,0,role_code(role)?,index as u32,pages as u32,words as u32];
    for digest in [public_digest(context)?,TRACE_LAYOUT.to_owned()]{
        for c in common::unhex(&digest)?.chunks_exact(4){out.push(u32::from_le_bytes(c.try_into().map_err(|_|"private prefix words")?));}
    }Ok(out)
}
fn object(value:&Value,role:&str,ctx:&Value,label:&str,seen:&mut BTreeSet<[u8;32]>)->Result<Vec<GivenRoot>,String>{
    exact(value,&["schema","role","context","context_sha256","word_capacity","page_data_words","pages","aggregate_sha256"])?;
    if value["schema"]!="tiny792-private-hiding-object-v1"||value["role"]!=role||value["context"]!=*ctx
        ||value["context_sha256"]!=public_digest(ctx)?||value["word_capacity"]!=role_words(role)?||value["page_data_words"]!=PAGE_DATA_WORDS{
        return Err("private typed object context or geometry".into());}
    let mut body=value.clone();body.as_object_mut().ok_or("private object")?.remove("aggregate_sha256");
    if value["aggregate_sha256"]!=public_digest(&body)?{return Err("private object aggregate index".into());}
    let pages=value["pages"].as_array().ok_or("private object pages")?;
    if pages.len()!=role_words(role)?.div_ceil(PAGE_DATA_WORDS){return Err("private object fixed pages".into());}
    let mut result=Vec::new();
    for (i,p) in pages.iter().enumerate(){
        exact(p,&["index","native"])?;if p["index"]!=i{return Err("private page ordering".into());}
        let n=&p["native"];exact(n,&["scheme","root","variables","hide","queries","opening_cap","dtype","shape","logical_words"])?;
        let root=common::parse_root(n)?;
        let expected=json!({"scheme":"native-hiding-pcs-v1","root":hex(&n["root"])? ,"variables":15,"hide":true,"queries":896,
            "opening_cap":5,"dtype":"u32","shape":[PAGE_WORDS],"logical_words":PAGE_WORDS});
        if n!=&expected||!seen.insert(root.commitment.root){return Err("private native geometry or physical alias".into());}
        result.push(GivenRoot{label:if pages.len()==1{label.to_owned()}else{format!("{label}-page-{i}")},root,
            prefix:page_prefix(ctx,role,i)?,message_words:PAGE_WORDS,descriptor:n.clone()});
    }Ok(result)
}

/// Validate a submitted history against independently supplied digest pins.
/// No object values, lengths, chosen recipe fields, or fingerprints are public.
pub fn accepted_run(authority:&RegistryAuthority,registration:&Value,records:&Value)->Result<AcceptedRun,String>{
    exact(registration,&["schema","run_id","architecture","architecture_root","protocol","objects","roots"])?;
    let rd=public_digest(registration)?;
    if rd!=authority.registration_digest||registration["schema"]!="tiny792-private-registration-v1"
        ||registration["architecture"]!=architecture()||registration["architecture_root"]!=ARCHITECTURE_ROOT{
        return Err("private registration independent authority or architecture".into());}
    let run=registration["run_id"].as_str().ok_or("private run identifier")?;
    if run.is_empty()||run.len()>96||!run.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'_'||b==b'-')
        ||!run.as_bytes()[0].is_ascii_alphanumeric(){return Err("private run identifier".into());}
    protocol(&registration["protocol"])?;exact(&registration["objects"],&INITIAL_ROLES)?;roots(&registration["roots"],&INITIAL_ROLES)?;
    let recs=records.as_array().ok_or("private record array")?;
    if recs.len()!=2{return Err("private record complete two-step census".into());}
    let mut seen=BTreeSet::new();let mut initial=BTreeMap::new();
    let mut recipe=None;let mut dataset=None;
    for role in INITIAL_ROLES{
        let o=&registration["objects"][role];let c=context(run,role,0,None,None,None,None,None);
        let p=object(o,role,&c,&format!("initial-{role}"),&mut seen)?;
        if registration["roots"][role]!=o["aggregate_sha256"]{return Err("private initial aggregate roots".into());}
        let root=p.into_iter().next().ok_or("private original page")?;
        if role=="recipe"{recipe=Some(root);}else if role=="dataset"{dataset=Some(root);}else{initial.insert(role.to_owned(),root);}
    }
    let mut snapshots=vec![initial];let mut batches=Vec::new();let mut traces=Vec::new();let mut digests=Vec::new();
    let mut incoming=json!({});for role in STATE_ROLES{incoming[role]=registration["roots"][role].clone();}
    let mut previous=rd.clone();
    for (index,rec) in recs.iter().enumerate(){
        let step=index+1;let d=public_digest(rec)?;
        if d!=authority.record_digests[index]{return Err("private record independent authority".into());}
        exact(rec,&["schema","run_id","step","registration_digest","previous_digest","incoming_roots","outgoing_roots","outgoing_objects","batch","trace"])?;
        if rec["schema"]!="tiny792-private-step-record-v1"||rec["run_id"]!=run||rec["step"]!=step||rec["registration_digest"]!=rd
            ||rec["previous_digest"]!=previous||rec["incoming_roots"]!=incoming{return Err("private record root chain".into());}
        exact(&rec["outgoing_objects"],&CHANGING_ROLES)?;roots(&rec["outgoing_roots"],&STATE_ROLES)?;
        let mut snapshot=BTreeMap::new();
        for role in CHANGING_ROLES{
            let o=&rec["outgoing_objects"][role];let c=context(run,role,step,Some(&rd),Some(&previous),Some(&incoming),None,None);
            let p=object(o,role,&c,&format!("step-{step}-{role}"),&mut seen)?;
            if rec["outgoing_roots"][role]!=o["aggregate_sha256"]{return Err("private outgoing aggregate roots".into());}
            snapshot.insert(role.to_owned(),p.into_iter().next().ok_or("private state page")?);
        }
        if rec["outgoing_roots"]["lr"]!=registration["roots"]["lr"]{return Err("private constant LR root reuse".into());}
        snapshot.insert("lr".to_owned(),snapshots[0]["lr"].clone());
        let bc=context(run,"batch",step,Some(&rd),Some(&previous),Some(&incoming),None,None);
        batches.push(object(&rec["batch"],"batch",&bc,&format!("step-{step}-batch"),&mut seen)?.into_iter().next().ok_or("private batch page")?);
        let br=hex(&rec["batch"]["aggregate_sha256"])?;
        let tc=context(run,"trace",step,Some(&rd),Some(&previous),Some(&incoming),Some(&rec["outgoing_roots"]),Some(&br));
        traces.push(object(&rec["trace"],"trace",&tc,&format!("step-{step}-trace"),&mut seen)?);
        snapshots.push(snapshot);incoming=rec["outgoing_roots"].clone();previous=d.clone();digests.push(d);
    }
    Ok(AcceptedRun{run_id:run.to_owned(),registration_digest:rd,record_digests:digests,snapshots,
        recipe:recipe.ok_or("private recipe root")?,dataset:dataset.ok_or("private dataset root")?,batches,traces,
        trace_layout:registration["protocol"]["trace_layout"].clone(),
        training_policy:registration["protocol"].get("training_policy").cloned()})
}

// Public metadata fixtures only; synthetic commitments carry no proof acceptance.
#[cfg(test)]
pub(crate) mod test_support;
