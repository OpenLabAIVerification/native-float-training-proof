//! Genuine bounded exact-E4 dot proof with disclosed public IO and an external
//! registration/journal binding. This never accepts a complete training claim.
use std::{collections::BTreeMap,fs,io::{Read,Write},path::Path,time::Instant};
use serde_json::{Value,json};
use sha2::{Digest,Sha256};
use zkml_proto::{adamw_native_private_pcs::FreshCommitment,private_training::tiny_transformer_package as producer};
use zkml_reduction::{adamw_native_private_pcs::{self as pcs,Root,OpeningMode},adamw_logup_gkr::MaskProfile,hash_pcs::LigeroCommitment,private_training::{argument,deepseek_exact_fp8 as exact,fp32_graph::Fp32Lowering,tiny_transformer_package::codec::{ArgumentPacket,ProofOptions,ProofCodec}}};

const COMPONENT:&str="exact-e4m3fn-dot-rne32-v1";
const MAGIC:&[u8;8]=b"DSE4PF01";
const MAX_PROOF:usize=512<<20;
fn hex(b:&[u8])->String{b.iter().map(|x|format!("{x:02x}")).collect()}
fn sha(b:&[u8])->String{hex(&Sha256::digest(b))}
pub(crate) fn options()->ProofOptions{
    ProofOptions::new(ProofCodec::Compact,MaskProfile::PackedV1)
        .with_fp32_lowering(Fp32Lowering::SharedDecodeV1)
        .with_lookup_profile(argument::LookupProfile::CommittedInverseV1)
        .with_native_opening_mode(OpeningMode::Multiproof)
}
// Sorting recursively makes this agree with Python canonical JSON independently
// of serde_json's optional insertion-order feature. Bindings contain integers,
// strings and containers, never floating-point public values.
pub(crate) fn canonical(v:&Value)->Result<Vec<u8>,String>{
    fn sort(v:&Value)->Result<Value,String>{Ok(match v{
        Value::Object(o)=>{let ordered:BTreeMap<_,_>=o.iter().collect();let mut out=serde_json::Map::new();for(k,v)in ordered{out.insert(k.clone(),sort(v)?);}Value::Object(out)},
        Value::Array(a)=>Value::Array(a.iter().map(sort).collect::<Result<Vec<_>,_>>()?),
        Value::Number(n) if !n.is_i64()&&!n.is_u64()=>return Err("binding numbers must be integers".into()),
        _=>v.clone(),
    })}
    serde_json::to_vec(&sort(v)?).map_err(|e|e.to_string())
}
fn input(path:&Path)->Result<Value,String>{
    let b=read(path,1<<20)?;let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
    if v["component"]!=COMPONENT{return Err("unexpected component".into());}
    canonical(&v)?;Ok(v)
}
fn io(v:&Value)->Result<(Vec<u32>,Vec<u32>,u32),String>{
    let o=v["public_io"].as_object().ok_or("public_io object")?;
    if o.len()!=3 || !["lhs","rhs","output"].iter().all(|k|o.contains_key(*k)){return Err("unexpected public_io fields".into());}
    let words=|name:&str|->Result<Vec<u32>,String>{
        let a=o[name].as_array().ok_or("operand array")?;
        if !(1..=exact::MAX_K).contains(&a.len()){return Err("contraction cap".into());}
        a.iter().map(|x|u32::try_from(x.as_u64().ok_or("raw u32 word")?).map_err(|_|"raw u32 word".into())).collect()
    };
    let a=words("lhs")?;let b=words("rhs")?;if a.len()!=b.len(){return Err("operand lengths".into());}
    let y=u32::try_from(o["output"].as_u64().ok_or("output raw u32")?).map_err(|_|"output raw u32")?;
    Ok((a,b,y))
}
fn compile(v:&Value)->Result<exact::CompiledDot,String>{let(a,b,y)=io(v)?;exact::compile_public_dot(&a,&b,y).map_err(|e|format!("compile {e:?}"))}
fn context(binding:&Value,compiled:&exact::CompiledDot,root:&Root)->Result<Vec<u8>,String>{
    let mut h=Sha256::new();h.update(b"DEEPSEEK-CPU-BOUNDED-PUBLIC-E4-DOT-PROOF-v1\0");
    h.update(Sha256::digest(exact::POLICY));h.update(Sha256::digest(canonical(binding)?));h.update(compiled.circuit.program.digest());
    h.update((root.variables as u64).to_le_bytes());h.update([u8::from(root.commitment.hide)]);h.update(root.commitment.root);
    Ok(h.finalize().to_vec())
}
pub(crate) fn read(p:&Path,max:usize)->Result<Vec<u8>,String>{
    let mut f=fs::File::open(p).map_err(|e|e.to_string())?;
    if f.metadata().map_err(|e|e.to_string())?.len()>max as u64{return Err("file cap".into());}
    let mut out=Vec::new();Read::by_ref(&mut f).take(max as u64+1).read_to_end(&mut out).map_err(|e|e.to_string())?;
    if out.len()>max{return Err("file cap".into());}Ok(out)
}
pub(crate) fn write(p:&Path,b:&[u8])->Result<(),String>{let mut f=fs::OpenOptions::new().write(true).create_new(true).open(p).map_err(|e|e.to_string())?;f.write_all(b).map_err(|e|e.to_string())?;f.sync_all().map_err(|e|e.to_string())}
pub(crate) fn write_private(p:&Path,b:&[u8])->Result<(),String>{
    let mut options=fs::OpenOptions::new();options.write(true).create_new(true);
    #[cfg(unix)]{use std::os::unix::fs::OpenOptionsExt;options.mode(0o600);}
    let mut f=options.open(p).map_err(|e|e.to_string())?;f.write_all(b).map_err(|e|e.to_string())?;f.sync_all().map_err(|e|e.to_string())
}
pub(crate) fn encode(root:&Root,p:&ArgumentPacket)->Result<Vec<u8>,String>{
    let payload=options().encode_argument(p).map_err(|e|format!("encode {e:?}"))?;
    if payload.len()>MAX_PROOF{return Err("proof cap".into());}
    let mut out=MAGIC.to_vec();out.extend((root.variables as u64).to_le_bytes());out.push(u8::from(root.commitment.hide));out.extend(root.commitment.root);out.extend((payload.len() as u64).to_le_bytes());out.extend(payload);Ok(out)
}
pub(crate) fn decode(b:&[u8])->Result<(Root,ArgumentPacket),String>{
    const HEADER:usize=8+8+1+32+8;
    if b.len()<HEADER || &b[..8]!=MAGIC || b[16]!=1{return Err("proof envelope".into());}
    let variables=usize::try_from(u64::from_le_bytes(b[8..16].try_into().unwrap())).map_err(|_|"variables")?;
    let root=Root{variables,commitment:LigeroCommitment::with_hiding(b[17..49].try_into().unwrap(),true)};
    if variables!=pcs::MIN_VARIABLES{ return Err("bounded source root geometry".into());}
    pcs::geometry(&root).map_err(|e|format!("geometry {e:?}"))?;
    let n=usize::try_from(u64::from_le_bytes(b[49..57].try_into().unwrap())).map_err(|_|"length")?;
    if n>MAX_PROOF || n.checked_add(HEADER)!=Some(b.len()){return Err("proof length/EOF".into());}
    let p=options().decode_argument(&b[HEADER..]).map_err(|e|format!("decode {e:?}"))?;Ok((root,p))
}
fn verify(binding:&Value,root:&Root,p:&ArgumentPacket)->Result<(exact::CompiledDot,Vec<u8>),String>{
    let c=compile(binding)?;let ctx=context(binding,&c,root)?;
    options().verify_argument(&c.circuit.program,&c.groups(),&[root.clone()],&ctx,p).map_err(|e|format!("verify {e:?}"))?;
    Ok((c,ctx))
}
fn receipt(binding:&Value,c:&exact::CompiledDot,ctx:&[u8],bytes:&[u8],seconds:f64,controls:Vec<&str>)->Result<Value,String>{
    Ok(json!({"schema":"deepseek-bounded-component-proof-receipt-v1","scope":"bounded-component","component":COMPONENT,
        "verified":true,"binding_sha256":sha(&canonical(binding)?),"context_sha256":hex(ctx),"program_sha256":hex(&c.circuit.program.digest()),
        "policy_sha256":sha(exact::POLICY),"proof_sha256":sha(bytes),"proof_bytes":bytes.len(),"seconds":seconds,
        "contraction":c.lhs.len(),"wires":c.circuit.program.wires,"linear_gates":c.circuit.program.linear.len(),"mul_gates":c.circuit.program.mul.len(),
        "disclosed_public_io":true,"whole_training_verified":false,"full_step_verified":false,"whole_chain_verified":false,
        "rejected_controls":controls}))
}
fn main()->Result<(),String>{
    let a=std::env::args_os().skip(1).collect::<Vec<_>>();if a.len()!=4{return Err("usage: deepseek_exact_dot_pilot produce|verify EXPECTED_BINDING.json PROOF.bin FRESH_RECEIPT.json".into());}
    let binding=input(Path::new(&a[1]))?;let timer=Instant::now();
    match a[0].to_str(){
        Some("produce")=>{
            let c=compile(&binding)?;c.circuit.check().map_err(|_|"public claim does not satisfy exact-dot relation")?;
            let values=c.ports().iter().map(|&w|c.circuit.witness[w]).collect::<Vec<_>>();
            let source=FreshCommitment::commit(&values).map_err(|e|format!("source {e:?}"))?;let root=source.public_root();let ctx=context(&binding,&c,&root)?;
            let live=producer::prove_argument_packet_with_options(&c.circuit,&c.groups(),&[&source],&ctx,&mut|s|eprintln!("EXACT_DOT_STAGE {s}"),options()).map_err(|e|format!("prove {e:?}"))?;
            options().verify_argument(&c.circuit.program,&c.groups(),&[root.clone()],&ctx,&live.proof).map_err(|e|format!("self verify {e:?}"))?;
            let bytes=encode(&root,&live.proof)?;write(Path::new(&a[2]),&bytes)?;
            let result=receipt(&binding,&c,&ctx,&bytes,timer.elapsed().as_secs_f64(),vec![])?;write(Path::new(&a[3]),&serde_json::to_vec_pretty(&result).map_err(|e|e.to_string())?)?;println!("{result}");Ok(())
        },
        Some("verify")=>{
            let bytes=read(Path::new(&a[2]),MAX_PROOF+57)?;let(root,p)=decode(&bytes)?;let(c,ctx)=verify(&binding,&root,&p)?;
            // These exercise the actual proof verifier with independently
            // reconstructed false public output/policy/context claims.
            let mut wrong=binding.clone();let y=wrong["public_io"]["output"].as_u64().ok_or("output")? as u32;
            wrong["public_io"]["output"]=json!(y^1);
            if verify(&wrong,&root,&p).is_ok(){return Err("genuine proof accepted wrong public output".into());}
            let mut wrong_context=binding.clone();wrong_context["negative_control_nonce"]=json!(1);
            if verify(&wrong_context,&root,&p).is_ok(){return Err("genuine proof accepted changed binding".into());}
            let mut wrong_program=c.circuit.program.clone();wrong_program.linear.pop();
            if options().verify_argument(&wrong_program,&c.groups(),&[root.clone()],&ctx,&p).is_ok(){return Err("genuine proof accepted changed Program".into());}
            let controls=vec!["genuine-proof-wrong-public-output","genuine-proof-wrong-external-binding","genuine-proof-wrong-approved-program"];
            let result=receipt(&binding,&c,&ctx,&bytes,timer.elapsed().as_secs_f64(),controls)?;write(Path::new(&a[3]),&serde_json::to_vec_pretty(&result).map_err(|e|e.to_string())?)?;println!("{result}");Ok(())
        },_=>Err("mode must be produce or verify".into())
    }
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn canonical_binding_matches_sorted_integer_json(){let a=json!({"z":[{"b":2,"a":1}],"a":"λ"});assert_eq!(canonical(&a).unwrap(),"{\"a\":\"λ\",\"z\":[{\"a\":1,\"b\":2}]}".as_bytes());assert!(canonical(&json!(0.5)).is_err());}
    #[test]fn strict_public_io_and_wrong_claim(){let b=json!({"component":COMPONENT,"public_io":{"lhs":[1f32.to_bits()],"rhs":[2f32.to_bits()],"output":2f32.to_bits()}});compile(&b).unwrap().circuit.check().unwrap();let mut bad=b.clone();bad["public_io"]["extra"]=json!(0);assert!(compile(&bad).is_err());let mut bad=b;bad["public_io"]["output"]=json!(3f32.to_bits());assert!(compile(&bad).unwrap().circuit.check().is_err());}
}
