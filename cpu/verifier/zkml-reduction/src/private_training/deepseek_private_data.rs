//! Verifier-owned private dataset -> two S8 batches and loader transitions.
//! Raw integer words are hidden in original PCS pages. This numerical module
//! supplies fixed topology; authentication must use `bindings`, not a host
//! comparison or an unattached copy of a dataset commitment.
mod raw;
pub mod bindings;
use raw::{Dag,Op};
use crate::private_training::{
    arithmetic::Circuit,
    deepseek_trace_binding::{canonical,sha,planner::{Plan,Part},coordinator::machine::ApprovedMachine},
};
use serde_json::{json,Value};

pub const RECORDS:usize=8;
pub const RECORD_BYTES:usize=256;
pub const TOKENS:usize=6144;
pub const DATASET_WORDS:usize=8203;
pub const BATCH_WORDS:usize=27;
pub const LOADER_WORDS:usize=6;
pub const LENGTHS:usize=1;
pub const BYTES:usize=9;
pub const OCTAL:usize=2057;
pub const OFFSETS:usize=8201;
pub const BATCH_TOKENS:usize=3;
pub const BATCH_LABELS:usize=11;
pub const BATCH_MASK:usize=19;
pub const POLICY:&[u8]=b"tiny792-private-data-v1;8records256bytes;count4to8;active-length64to255;zero-padding;LF-join;byte-octal-high2-mid3-low3;6144symbols;first-window0;second-earliest-offset-ge8-cover-missing-first7;labels-shift-zero-final;mask11111110;two-private-loader-transitions;no-source-whitelist-or-UTF8-provenance-proof\0";
pub const PACKET_NODES:usize=512;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Profile { Full, OctalPilot, JoinPilot, LoaderPilot }
impl Profile {
    pub fn label(self)->&'static str {match self{Self::Full=>"full-fixed-dataset-s8-v1",Self::OctalPilot=>"octal-byte-pilot-v1",Self::JoinPilot=>"two-record-four-byte-LF-join-pilot-v1",Self::LoaderPilot=>"two-step-loader-pilot-v1"}}
}
#[derive(Clone,Debug,Default)]
pub struct Exports {
    pub batches:Vec<Vec<usize>>,
    /// Two outgoing loaders; the six incoming loader cells are separate inputs.
    pub loaders:Vec<Vec<usize>>,
    pub token_count:Option<usize>,
}
#[derive(Clone,Debug)]
pub struct DataMachine { profile:Profile,dag:Dag,pub exports:Exports }
fn append_loader(d:&mut Dag,offsets:[usize;2],initial:[usize;6],one:usize,zero:usize)->Vec<Vec<usize>> {
    let two=d.constant(2);let eight=d.constant(8);let final_offset=d.add(offsets[1],eight);
    let expected=[zero,zero,zero,zero,offsets[0],offsets[1]];
    for (a,b) in initial.into_iter().zip(expected) {d.assert(a,b);}
    vec![vec![one,offsets[1],zero,zero,offsets[0],offsets[1]],vec![two,final_offset,zero,one,offsets[0],offsets[1]]]
}
/// Stable zero-filled concatenation. Merge uses a logarithmic barrel shift;
/// no private length controls indexing, the loop bounds, or Program constants.
fn concatenate(d:&mut Dag,mut arrays:Vec<(Vec<usize>,usize)>,zero:usize)->(Vec<usize>,usize) {
    while arrays.len()>1 {
        let mut next=Vec::new();
        for pair in arrays.chunks_exact(2) {
            let (a,la)=&pair[0];let (b,lb)=&pair[1];let n=a.len();assert_eq!(n,b.len());
            let width=(usize::BITS-n.leading_zeros()) as u8;
            let shiftbits=(0..width).map(|i|d.node(Op::Bit(*la,i,width))).collect::<Vec<_>>();
            let mut shifted=b.iter().copied().chain(std::iter::repeat_n(zero,n)).collect::<Vec<_>>();
            for (k,&bit) in shiftbits.iter().enumerate() {
                let amount=1usize<<k;
                shifted=(0..2*n).map(|j|d.select(bit,if j>=amount{shifted[j-amount]}else{zero},shifted[j])).collect();
            }
            let merged=(0..2*n).map(|j|d.add(if j<n{a[j]}else{zero},shifted[j])).collect();
            let len=d.add(*la,*lb);next.push((merged,len));
        }
        arrays=next;
    }
    arrays.pop().expect("fixed nonempty power-of-two record slots")
}
fn records(d:&mut Dag,count:usize,lengths:&[usize],bytes:&[usize],capacity:usize,min_len:u32,zero:usize,one:usize)->(Vec<usize>,usize) {
    let mut arrays=Vec::new();let ten=d.constant(10);let min=d.constant(min_len);
    let count_width=4;
    for (slot,&length) in lengths.iter().enumerate() {
        let index=d.constant(slot as u32);let next_index=d.constant((slot+1) as u32);
        let active=d.less(index,count,count_width);let next_active=d.less(next_index,count,count_width);
        let inactive=d.not(active,one);let unused_length=d.mul(inactive,length);d.assert(unused_length,zero);
        let below_min=d.less(length,min,9);let short=d.mul(active,below_min);d.assert(short,zero);
        let lenbits=(usize::BITS-capacity.leading_zeros()-1) as u8;
        d.range(length,lenbits);
        let mut array=Vec::new();
        for j in 0..capacity {
            let byte=bytes[slot*capacity+j];d.range(byte,8);let pos=d.constant(j as u32);
            let before=d.less(pos,length,9);let valid=d.mul(active,before);let pad=d.not(valid,one);
            let padding=d.mul(pad,byte);d.assert(padding,zero);
            let at_end=d.eq(pos,length);let separator=d.mul(at_end,next_active);let separator=d.mul(separator,ten);
            array.push(d.add(byte,separator));
        }
        let size=d.add(length,next_active);arrays.push((array,size));
    }
    concatenate(d,arrays,zero)
}
fn batch(d:&mut Dag,index:u32,offset:usize,tokens:&[usize],zero:usize,one:usize)->Vec<usize> {
    let i=d.constant(index);let eight=d.constant(8);let mut b=vec![i,offset,eight];b.extend_from_slice(tokens);
    b.extend(tokens[1..].iter().copied());b.push(zero);b.extend(std::iter::repeat_n(one,7));b.push(zero);b
}
/// Public admitted controls used only for topology comparison. They are a
/// published synthetic ASCII dataset, never a copy or fingerprint of fixtures.
pub fn public_synthetic_input(profile:Profile)->Vec<u32> {
    match profile {
        Profile::OctalPilot=>vec![0,0,0,0],
        Profile::JoinPilot=>vec![2,1,1,65,0,0,0,66,0,0,0],
        Profile::LoaderPilot=>vec![0,8,0,0,0,0,0,8],
        Profile::Full=>{
            let mut input=vec![0;DATASET_WORDS+LOADER_WORDS];input[0]=4;
            let record=b"jwxch".iter().copied().cycle().take(64).collect::<Vec<_>>();
            let mut joined=Vec::new();for slot in 0..4 {input[LENGTHS+slot]=64;
                for (j,&byte) in record.iter().enumerate(){input[BYTES+256*slot+j]=byte as u32;}
                if slot>0{joined.push(10u8);}joined.extend(&record);
            }
            let tokens=joined.iter().flat_map(|&b|[u32::from(b>>6),u32::from((b>>3)&7),u32::from(b&7)]).collect::<Vec<_>>();
            input[OCTAL..OCTAL+tokens.len()].copy_from_slice(&tokens);
            let missing=(0..8u32).filter(|id|!tokens[..7].contains(id)).collect::<Vec<_>>();
            let second=(8..=tokens.len()-8).find(|&i|missing.iter().all(|id|tokens[i..i+7].contains(id))).expect("published synthetic coverage");
            input[OFFSETS+1]=second as u32;input[DATASET_WORDS+5]=second as u32;input
        }
    }
}
impl DataMachine {
    /// The caller chooses only one of these compiled-in profiles. No DAG,
    /// operation list, actual count/length/offset, or private hash is accepted.
    pub fn new(profile:Profile)->Self {
        let inputs=match profile{Profile::Full=>DATASET_WORDS+LOADER_WORDS,Profile::OctalPilot=>4,Profile::JoinPilot=>11,Profile::LoaderPilot=>8};
        let mut d=Dag::new(inputs);let zero=d.constant(0);let one=d.constant(1);let mut exports=Exports::default();
        match profile {
            Profile::OctalPilot=>{
                d.range(0,8);for lane in 0..3 {let digit=d.node(Op::Octal(0,lane));d.assert(digit,1+lane as usize);d.outputs.push(digit);}
            }
            Profile::JoinPilot=>{
                // [count, lengths2, bytes2x4]; active length1..3.
                let two=d.constant(2);d.assert(0,two);let bytes=(3..11).collect::<Vec<_>>();
                let (joined,len)=records(&mut d,0,&[1,2],&bytes,4,1,zero,one);
                d.outputs=joined;d.outputs.push(len);
            }
            Profile::LoaderPilot=>{
                // offsets2, then incoming loader6. Dataset schedule validity is
                // outside this pilot and is constrained in Full.
                d.assert(0,zero);d.range(1,13);let eight=d.constant(8);let below=d.less(1,eight,13);d.assert(below,zero);
                exports.loaders=append_loader(&mut d,[0,1],std::array::from_fn(|i|2+i),one,zero);
                d.outputs=exports.loaders.iter().flatten().copied().collect();
            }
            Profile::Full=>{
                d.range(0,4);let four=d.constant(4);let eight=d.constant(8);
                let too_small=d.less(0,four,4);d.assert(too_small,zero);let too_large=d.less(eight,0,4);d.assert(too_large,zero);
                let lengths=(LENGTHS..BYTES).collect::<Vec<_>>();let bytes=(BYTES..OCTAL).collect::<Vec<_>>();
                let (joined,len)=records(&mut d,0,&lengths,&bytes,256,64,zero,one);
                let three=d.constant(3);let token_count=d.mul(len,three);exports.token_count=Some(token_count);
                for (i,&byte) in joined.iter().enumerate() {for lane in 0..3 {let digit=d.node(Op::Octal(byte,lane));d.assert(digit,OCTAL+3*i+lane as usize);}}
                d.assert(OFFSETS,zero);d.range(OFFSETS+1,13);
                // Eight ID flags per token. First7 determine missing vocabulary
                // IDs; sliding seven-token counts test all legal second starts.
                let ids=(0..8).map(|i|d.constant(i)).collect::<Vec<_>>();
                let flags=(0..TOKENS).map(|i|ids.iter().map(|&id|d.eq(OCTAL+i,id)).collect::<Vec<_>>()).collect::<Vec<_>>();
                let mut missing=vec![one;8];for row in flags.iter().take(7) {for id in 0..8 {let absent=d.not(row[id],one);missing[id]=d.mul(missing[id],absent);}}
                let mut counts=vec![zero;8];for row in flags.iter().skip(8).take(7) {for id in 0..8 {counts[id]=d.add(counts[id],row[id]);}}
                let mut seen=zero;let mut selected_offset=zero;let mut selected=vec![zero;8];
                for start in 8..=TOKENS-8 {
                    let mut covers=one;
                    for id in 0..8 {let empty=d.eq(counts[id],zero);let bad=d.mul(missing[id],empty);let good=d.not(bad,one);covers=d.mul(covers,good);}
                    let end=d.constant((start+7) as u32);let legal=d.less(end,token_count,13);let valid=d.mul(covers,legal);
                    let unseen=d.not(seen,one);let first=d.mul(valid,unseen);seen=d.add(seen,first);
                    let at=d.constant(start as u32);let term=d.mul(first,at);selected_offset=d.add(selected_offset,term);
                    for j in 0..8 {let term=d.mul(first,OCTAL+start+j);selected[j]=d.add(selected[j],term);}
                    if start<TOKENS-8 {for id in 0..8 {let removed=d.sub(counts[id],flags[start][id]);counts[id]=d.add(removed,flags[start+7][id]);}}
                }
                d.assert(seen,one);d.assert(selected_offset,OFFSETS+1);
                exports.batches.push(batch(&mut d,0,OFFSETS,&(OCTAL..OCTAL+8).collect::<Vec<_>>(),zero,one));
                exports.batches.push(batch(&mut d,1,OFFSETS+1,&selected,zero,one));
                exports.loaders=append_loader(&mut d,[OFFSETS,OFFSETS+1],std::array::from_fn(|i|DATASET_WORDS+i),one,zero);
                d.outputs=exports.batches.iter().chain(&exports.loaders).flatten().copied().collect();
                // Export a computed copy of every original dataset word as
                // well: all dataset inputs are authenticated and constrained.
                // Their external anchors are inputs; no extra root is needed.
            }
        }
        Self{profile,dag:d,exports}
    }
    pub fn full()->Self {Self::new(Profile::Full)}
    pub fn profile(&self)->Profile{self.profile}
    pub fn output_nodes(&self)->&[usize]{&self.dag.outputs}
    pub fn nodes(&self)->usize{self.dag.inputs+self.dag.ops.len()}
    pub fn inputs(&self)->usize{self.dag.inputs}
    pub fn numerical_check(&self,input:&[u32])->Result<Value,String> {
        let cells=self.evaluate(input)?;let plan=self.plan()?;let mut wires=0;let mut linear=0;let mut mul=0;
        for (part,p) in plan.parts.iter().enumerate() {let (c,ports)=self.compile_packet(part,&cells)?;c.check().map_err(|_|"private data constraints failed")?;
            if ports.len()!=p.ports.len()||!p.estimated.bounds(crate::private_training::tiny_transformer_layout::Shape::of(&c.program)){return Err("private data public cost bound".into())}
            wires+=c.program.wires;linear+=c.program.linear.len();mul+=c.program.mul.len();}
        Ok(json!({"schema":"deepseek-private-data-numerical-check-v1","profile":self.profile.label(),"inputs":self.inputs(),"nodes":self.nodes(),"packets":plan.parts.len(),"wires_sum":wires,"linear_sum":linear,"mul_sum":mul,"numerical_constraints_valid":true,"cryptographic_proof":false,"private_values_disclosed":false}))
    }
}
impl ApprovedMachine for DataMachine {
    fn identity(&self)->Result<Value,String> {Ok(json!({"schema":"deepseek-verifier-owned-private-data-v1","profile":self.profile.label(),"policy":sha(POLICY),"dag":self.dag.digest(),"fixed_inputs":self.inputs(),"fixed_nodes":self.nodes(),"packet_nodes":PACKET_NODES,"dataset_words":DATASET_WORDS,"batch_words":BATCH_WORDS,"loader_words":LOADER_WORDS}))}
    fn plan(&self)->Result<Plan,String> {
        let mut parts=Vec::new();for first in (self.inputs()..self.nodes()).step_by(PACKET_NODES) {let end=(first+PACKET_NODES).min(self.nodes());let sources=self.dag.dependencies(first,end);
            parts.push(Part{ports:sources.iter().copied().chain(first..end).collect(),sources,first,end,estimated:self.dag.estimated(first,end)});}
        let p=Plan{graph_sha256:sha(&canonical(&self.identity()?)?),policy_sha256:sha(POLICY),inputs:self.inputs(),nodes:self.nodes(),outputs:self.dag.outputs.clone(),parts};p.coverage()?;Ok(p)
    }
    fn public_control_inputs(&self)->Result<Vec<u32>,String>{Ok(public_synthetic_input(self.profile))}
    fn evaluate(&self,input:&[u32])->Result<Vec<u32>,String>{self.dag.evaluate(input)}
    fn compile_packet(&self,part:usize,cells:&[u32])->Result<(Circuit,Vec<usize>),String>{let first=self.inputs()+part*PACKET_NODES;self.dag.compile(first,(first+PACKET_NODES).min(self.nodes()),cells)}
}

#[cfg(test)]
mod tests;
