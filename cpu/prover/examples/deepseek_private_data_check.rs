//! Private numerical membership check only; emits no data-derived fingerprint.
//! This is not a cryptographic acceptance path and never claims PCS ownership.
use serde_json::{Value,json};
use std::{collections::BTreeMap,fs,io::Read,path::Path};
use zkml_reduction::private_training::{
    deepseek_private_data::bindings::{self,Check},
    deepseek_private_registration::{self as registry,RegistryAuthority},
    deepseek_trace_binding::{self as common,coordinator::streaming::Limits},
};
fn read(path:&Path,cap:usize)->Result<Value,String> {
    let f=fs::File::open(path).map_err(|_|"private data checker input open")?;
    if f.metadata().map_err(|_|"private data checker metadata")?.len()>cap as u64{return Err("private data checker byte cap".into())}
    let mut b=Vec::new();f.take(cap as u64+1).read_to_end(&mut b).map_err(|_|"private data checker read")?;
    if b.len()>cap{return Err("private data checker byte cap".into())}serde_json::from_slice(&b).map_err(|_|"private data checker JSON".into())
}
fn text<'a>(v:&'a Value,k:&str)->Result<&'a str,String>{v[k].as_str().ok_or_else(||"private data authority field".into())}
fn main()->Result<(),String> {
    let args=std::env::args_os().skip(1).collect::<Vec<_>>();if args.len()!=2{return Err("usage: deepseek_private_data_check APPROVED_EXPECTED.json PRIVATE_ROOT_MESSAGES.json".into())}
    let expected=read(Path::new(&args[0]),16<<20)?;
    if expected["schema"]!="tiny792-private-approved-history-v1"{return Err("private data expected schema".into())}
    let a=&expected["authority"];let digests=a["record_digests"].as_array().ok_or("private authority record pins")?.iter().map(|d|d.as_str().map(str::to_owned).ok_or_else(||"private authority record pin".to_owned())).collect::<Result<Vec<_>,_>>()?;
    let authority=RegistryAuthority::from_independently_approved_digests(text(a,"registration_digest")?,&digests)?;
    let run=registry::accepted_run(&authority,&expected["registration"],&expected["records"])?;
    let check=match text(&expected,"check")? {"full"=>Check::FullRelation,"first-byte-octal"=>Check::FirstByteOctalPilot,"loader"=>Check::LoaderPilot,_=>return Err("compiled-in private data check choice".into())};
    let bound=bindings::statement(&run,check,Limits{max_total_bytes:expected["limits"]["max_total_bytes"].as_u64().ok_or("private data proof byte budget")?,max_events:common::number(&expected["limits"]["max_events"])?})?;
    let private=read(Path::new(&args[1]),32<<20)?;
    if private["schema"]!="tiny792-private-root-messages-v1"{return Err("private data source map schema".into())}
    let raw=private["roots"].as_object().ok_or("private data root map")?;if raw.len()>64{return Err("private data root cap".into())}
    let mut roots=BTreeMap::new();for(root,words) in raw {common::unhex(root)?;let words=words.as_array().ok_or("private data words")?;if words.len()!=16384{return Err("private data physical page geometry".into())}
        roots.insert(root.to_owned(),words.iter().map(|w|u32::try_from(w.as_u64().ok_or("private data raw word")?).map_err(|_|"private data raw word".to_owned())).collect::<Result<Vec<_>,_>>()?);}
    let messages=bound.statement.originals.iter().map(|o|{let root=common::root_json(&o.root);roots.get(root["root"].as_str().ok_or("private data root encoding")?).cloned().ok_or_else(||"missing original private page".to_owned())}).collect::<Result<Vec<_>,_>>()?;
    let mut input=vec![None;bound.machine.inputs()];for a in &bound.statement.anchors {if a.node<input.len(){let v=messages[a.origin][a.index];if input[a.node].is_some_and(|x|x!=v){return Err("private data conflicting input anchors".into())}input[a.node]=Some(v);}}
    let input=input.into_iter().collect::<Option<Vec<_>>>().ok_or("private data required input anchors")?;
    use zkml_reduction::private_training::deepseek_trace_binding::coordinator::machine::ApprovedMachine;
    let cells=bound.machine.evaluate(&input)?;
    for a in &bound.statement.anchors {if messages[a.origin].get(a.index)!=Some(&cells[a.node]){return Err("private data original output mismatch".into())}}
    let report=bound.machine.numerical_check(&input)?;
    println!("{}",json!({"schema":"deepseek-private-data-bound-numerical-result-v1","check":check.label(),"numerical":report,"required_anchors":bound.statement.anchors.len(),"registered_origins":messages.len(),"private_values_disclosed":false,"PCS_authentication":false,"cryptographic_proof":false}));Ok(())
}
