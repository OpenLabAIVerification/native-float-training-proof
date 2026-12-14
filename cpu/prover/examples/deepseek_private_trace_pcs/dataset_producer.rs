//! Genuine original-root-authenticated component pilots. No full dataset or
//! training proof is implied by acceptance of either bounded pilot.
#[path = "../deepseek_trace_binding/streaming_producer.rs"]
mod producer;
use serde_json::{json,Value};
use std::{io::{Read,Seek,SeekFrom},time::Instant};
use zkml_proto::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::private_training::{
    deepseek_private_data::bindings::{self,Check},
    deepseek_private_registration::{self as registry,RegistryAuthority},
    deepseek_trace_binding::{self as common,coordinator::{stream_io,streaming::Limits}},
};
fn text<'a>(v:&'a Value,k:&str)->Result<&'a str,String>{v[k].as_str().ok_or_else(||"private dataset producer public field".into())}
pub fn dispatch(request:&Value,states:&[FreshCommitment],messages:&[Vec<u32>])->Result<Value,String> {
    if request["operation"]!="prove_private_dataset"||states.len()!=messages.len(){return Err("private dataset producer request inventory".into())}
    let expected=&request["expected"];let a=&expected["authority"];
    let pins=a["record_digests"].as_array().ok_or("private dataset approved record pins")?.iter().map(|v|v.as_str().map(str::to_owned).ok_or_else(||"private dataset approved record pin".to_owned())).collect::<Result<Vec<_>,_>>()?;
    let authority=RegistryAuthority::from_independently_approved_digests(text(a,"registration_digest")?,&pins)?;
    let run=registry::accepted_run(&authority,&expected["registration"],&expected["records"])?;
    let check=match text(expected,"check")? {"first-byte-octal"=>Check::FirstByteOctalPilot,"loader"=>Check::LoaderPilot,_=>return Err("step4 admits only fixed bounded component proof pilots; full relation numerical checker is separate".into())};
    let bound=bindings::statement(&run,check,Limits{max_total_bytes:expected["limits"]["max_total_bytes"].as_u64().ok_or("private dataset byte budget")?,max_events:common::number(&expected["limits"]["max_events"])?})?;
    let mut selected=Vec::new();let mut data=Vec::new();
    for o in &bound.statement.originals {
        let index=states.iter().position(|s|s.public_root().commitment.root==o.root.commitment.root).ok_or("missing live original private dataset handle")?;
        selected.push(&states[index]);data.push(messages[index].clone());
    }
    let filename=match check {Check::FirstByteOctalPilot=>"dataset-first-byte-octal.proof",Check::LoaderPilot=>"dataset-loader.proof",Check::FullRelation=>unreachable!()};
    let output=super::private_output_file(text(request,"output_directory")?,filename)?;
    let started=Instant::now();let mut writer=stream_io::Writer::new(&bound.statement,output)?;
    producer::produce_stream(&bound.statement,&selected,&data,&mut writer)?;
    let (mut file,receipt)=writer.finish()?;file.sync_all().map_err(|_|"private dataset proof durable write")?;
    let construction_and_selfcheck_ns=u64::try_from(started.elapsed().as_nanos()).map_err(|_|"private dataset timing bound")?;
    let verify_started=Instant::now();file.seek(SeekFrom::Start(0)).map_err(|_|"private dataset proof rewind")?;
    let read=file.try_clone().map_err(|_|"private dataset retained proof handle")?;
    let independent=stream_io::verify_reader(&bound.statement,read)?;let independent_verify_ns=u64::try_from(verify_started.elapsed().as_nanos()).map_err(|_|"private dataset verifier timing bound")?;
    let proof_bytes=file.metadata().map_err(|_|"private dataset proof size")?.len();
    // Genuine rejection of an incomplete proof stream at physical EOF. Does
    // not allocate a duplicate proof or consume another original opening.
    file.seek(SeekFrom::Start(0)).map_err(|_|"private dataset negative proof rewind")?;
    let truncated=file.try_clone().map_err(|_|"private dataset retained negative proof handle")?.take(proof_bytes.saturating_sub(1));
    if stream_io::verify_reader(&bound.statement,truncated).is_ok(){return Err("private dataset truncated stream accepted".into())}
    Ok(json!({"schema":"deepseek-private-dataset-genuine-pilot-v1","check":check.label(),"receipt":receipt,"independent_receipt":independent,
        "proof_filename":filename,"proof_bytes":proof_bytes,"construction_plus_writer_selfcheck_ns":construction_and_selfcheck_ns,"independent_verify_ns":independent_verify_ns,
        "truncated_stream_rejected":true,"original_root_authenticated":true,"full_dataset_relation_proved":false,"training_computation_proved":false,"source_whitelist_proved":false,"end_to_end_zero_knowledge_claim":false}))
}
