//! Original root-first binding factories. The registration authority is supplied
//! independently of prover JSON; only compiled-in data recipes are selected.
use super::*;
use crate::private_training::{
    deepseek_private_registration::{AcceptedRun,GivenRoot},
    deepseek_trace_binding::{Origin,coordinator::{Anchor,Statement,streaming::Limits}},
};
use std::sync::Arc;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Check { FullRelation, FirstByteOctalPilot, LoaderPilot }
impl Check {
    pub fn label(self)->&'static str {match self{Self::FullRelation=>"private-data-full-v1",Self::FirstByteOctalPilot=>"private-data-first-byte-octal-pilot-v1",Self::LoaderPilot=>"private-data-loader-pilot-v1"}}
}
#[derive(Clone)]
pub struct BoundData {pub machine:Arc<DataMachine>,pub statement:Statement,pub original_labels:Vec<String>}
fn origin(g:&GivenRoot)->Origin {Origin{root:g.root.clone(),prefix:g.prefix.clone(),label:g.label.clone()}}
fn add(anchors:&mut Vec<Anchor>,node:usize,source:usize,index:usize,name:String) {
    anchors.push(Anchor{id:name,node,origin:source,index:24+index});
}
/// No arbitrary Graph, machine, port map or supplied dataset hash is admitted.
/// Every root and prefix is obtained from the independently approved run.
pub fn statement(run:&AcceptedRun,check:Check,limits:Limits)->Result<BoundData,String> {
    let snapshots=run.snapshots();if snapshots.len()!=3||run.batches().len()!=2{return Err("private data approved two-step inventory".into())}
    let before=snapshots[0].get("loader").ok_or("registered incoming loader")?;
    let after0=snapshots[1].get("loader").ok_or("registered first outgoing loader")?;
    let after1=snapshots[2].get("loader").ok_or("registered second outgoing loader")?;
    let mut given=vec![run.dataset(),before];let mut anchors=Vec::new();
    let profile=match check{Check::FullRelation=>Profile::Full,Check::FirstByteOctalPilot=>Profile::OctalPilot,Check::LoaderPilot=>Profile::LoaderPilot};
    let machine=Arc::new(DataMachine::new(profile));
    match check {
        Check::FullRelation=>{
            given.extend([&run.batches()[0],&run.batches()[1],after0,after1]);
            for i in 0..DATASET_WORDS {add(&mut anchors,i,0,i,format!("dataset/{i}"));}
            for i in 0..LOADER_WORDS {add(&mut anchors,DATASET_WORDS+i,1,i,format!("loader/in/{i}"));}
            for step in 0..2 {for (i,&n) in machine.exports.batches[step].iter().enumerate(){add(&mut anchors,n,2+step,i,format!("batch/{step}/{i}"));}
                for (i,&n) in machine.exports.loaders[step].iter().enumerate(){add(&mut anchors,n,4+step,i,format!("loader/out/{step}/{i}"));}}
        }
        Check::FirstByteOctalPilot=>{
            // First byte is at joined offset0 for every admitted full dataset.
            // This pilot alone does not establish the rest of Full.
            given.truncate(1);add(&mut anchors,0,0,BYTES,"first-byte".into());
            for i in 0..3 {add(&mut anchors,1+i,0,OCTAL+i,format!("octal/input/{i}"));add(&mut anchors,machine.output_nodes()[i],0,OCTAL+i,format!("octal/output/{i}"));}
        }
        Check::LoaderPilot=>{
            given.extend([after0,after1]);
            for i in 0..2 {add(&mut anchors,i,0,OFFSETS+i,format!("dataset/offset/{i}"));}
            for i in 0..6 {add(&mut anchors,2+i,1,i,format!("loader/in/{i}"));}
            for step in 0..2 {for (i,&n) in machine.exports.loaders[step].iter().enumerate(){add(&mut anchors,n,2+step,i,format!("loader/out/{step}/{i}"));}}
        }
    }
    let original_labels=given.iter().map(|g|g.label.clone()).collect();let originals=given.into_iter().map(origin).collect();
    let binding=json!({"schema":"deepseek-approved-private-data-binding-v1","check":check.label(),"run_id":run.run_id(),"registration_digest":run.registration_digest(),"record_digests":run.record_digests(),"scope":match check{Check::FullRelation=>"complete fixed byte-dataset to batches and loaders relation",Check::FirstByteOctalPilot=>"first committed byte to three committed octal symbols only",Check::LoaderPilot=>"registered loader transitions and offset copies only"},"source_whitelist_proof":false,"training_computation_proof":false});
    let statement=Statement::new_machine_streaming(machine.clone(),originals,anchors,binding,limits)?;
    Ok(BoundData{machine,statement,original_labels})
}
