//! Hiding native commitments for a complete online projection/custom VJP, or a
//! bounded raw exact dot. Private source words never enter the public statement
//! or receipt. Caller must authenticate the expected statement independently.
#[path="deepseek_exact_dot_pilot.rs"] mod common;
use std::{path::Path,time::Instant};
use serde_json::{Value,json};
use sha2::{Digest,Sha256};
use ark_ff::PrimeField;
use zkml_proto::{adamw_native_private_pcs::FreshCommitment,private_training::tiny_transformer_package as producer};
use zkml_reduction::{adamw_native_private_pcs::Root,private_training::{arithmetic::Circuit,deepseek_exact_fp8::{self as exact,linear,optimizer,optimizer_fp32},fp32_graph::Fp32Lowering,tiny_transformer_package::codec::ArgumentPacket}};
fn sha(x:&[u8])->String{Sha256::digest(x).iter().map(|b|format!("{b:02x}")).collect()}
struct Built{circuit:Circuit,groups:Vec<(String,Vec<usize>)>,ports:Vec<usize>}
// This executable proves only bounded optimizer pilots. The general numerical
// graph can describe792 coordinates, but its proof needs canonical packets.
const MAX_OPTIMIZER_PILOT_COORDINATES:usize=2;
const OPTIMIZER_S8_NUMERICAL:&str="fp32-clip-adamw-s8-numerical-v1";
fn optimizer_numerical_geometry(v:&Value)->Result<(usize,Vec<bool>),String>{
    if v["component"]!=OPTIMIZER_S8_NUMERICAL||v["profile_id"]!=linear::bounded::s8::PROFILE_ID||v["coordinates"]!=792{return Err("full optimizer numerical-only S8 identity".into());}
    let step=usize::try_from(v["completed_steps"].as_u64().ok_or("completed_steps")?).map_err(|_|"completed_steps")?;if step>1{return Err("completed_steps".into());}
    let mask=v["decay_mask"].as_array().ok_or("decay mask")?;if mask.len()!=792{return Err("decay mask length".into());}
    let mask=mask.iter().map(|x|x.as_bool().ok_or("decay mask Boolean")).collect::<Result<Vec<_>,_>>()?;
    // The captured tiny792 public layout excludes24 normalization-gain cells
    // and64 embedding cells; the64-cell untied output head remains decayed.
    if mask.iter().enumerate().any(|(i,&b)|b!=(i<640||i>=728)){return Err("tiny792 decay-mask layout".into());}
    Ok((step,mask))
}
fn words(v:&Value,name:&str,count:usize)->Result<Vec<u32>,String>{
    let a=v[name].as_array().ok_or("private operand array")?;if a.len()!=count{return Err("private operand length".into());}
    a.iter().map(|v|u32::try_from(v.as_u64().ok_or("private raw u32")?).map_err(|_|"private raw u32".into())).collect()
}
fn geometry(v:&Value)->Result<(String,Vec<usize>),String>{
    let component=v["component"].as_str().ok_or("component")?.to_owned();
    match component.as_str(){
        "private-exact-e4-dot-v1"=>{
            let k=usize::try_from(v["contraction"].as_u64().ok_or("contraction")?).map_err(|_|"contraction")?;
            if !(1..=exact::MAX_K).contains(&k){return Err("contraction cap".into());}Ok((component,vec![k]))
        },
        "online-e4-projection-v1"=>{
            let a=v["shape"].as_array().ok_or("shape")?;if a.len()!=3{return Err("shape".into());}
            let s=a.iter().map(|n|usize::try_from(n.as_u64().ok_or("shape")?).map_err(|_|"shape")).collect::<Result<Vec<_>,_>>()?;
            linear::Shape{m:s[0],n:s[1],k:s[2]}.validate().map_err(|e|format!("shape {e:?}"))?;Ok((component,s))
        },
        "online-e4-projection-s8-numerical-v1"=>{
            if v["profile_id"]!=linear::bounded::s8::PROFILE_ID{return Err("S8 numerical profile identity".into());}
            let a=v["shape"].as_array().ok_or("shape")?;if a.len()!=3{return Err("shape".into());}
            let s=a.iter().map(|n|usize::try_from(n.as_u64().ok_or("shape")?).map_err(|_|"shape")).collect::<Result<Vec<_>,_>>()?;
            linear::bounded::s8::Shape{m:s[0],n:s[1],k:s[2]}.validate().map_err(|e|format!("S8 shape {e:?}"))?;Ok((component,s))
        },
        "bf16-clip-adamw-v1"|"fp32-clip-adamw-v1"=>{
            let n=usize::try_from(v["coordinates"].as_u64().ok_or("coordinates")?).map_err(|_|"coordinates")?;
            let step=usize::try_from(v["completed_steps"].as_u64().ok_or("completed_steps")?).map_err(|_|"completed_steps")?;
            let mask=v["decay_mask"].as_array().ok_or("decay mask")?;
            if !(1..=MAX_OPTIMIZER_PILOT_COORDINATES).contains(&n)||step>1||mask.len()!=n||mask.iter().any(|b|!b.is_boolean()){return Err("optimizer pilot geometry".into());}
            Ok((component,vec![n,step]))
        },_=>Err("component policy".into())
    }
}
fn build(statement:&Value,private:Option<&Value>)->Result<Built,String>{
    let(kind,s)=geometry(statement)?;
    if kind==linear::bounded::s8::COMPONENT{return Err("S8 numerical-only observer cannot produce or verify a proof".into());}
    if kind=="private-exact-e4-dot-v1"{
        let (a,b)=if let Some(v)=private{(words(v,"lhs",s[0])?,words(v,"rhs",s[0])?)}else{(vec![0;s[0]],vec![0;s[0]])};
        let c=exact::compile_dot(&a,&b).map_err(|e|format!("dot {e:?}"))?;let ports=c.ports();let groups=c.groups();Ok(Built{circuit:c.circuit,groups,ports})
    }else if kind=="online-e4-projection-v1"{
        let shape=linear::Shape{m:s[0],n:s[1],k:s[2]};
        let(x,w,d)=if let Some(v)=private{(words(v,"x",shape.m*shape.k)?,words(v,"w",shape.n*shape.k)?,words(v,"d",shape.m*shape.n)?)}else{(vec![0;shape.m*shape.k],vec![0;shape.n*shape.k],vec![0;shape.m*shape.n])};
        let c=linear::compile(shape,&x,&w,&d).map_err(|e|format!("projection {e:?}"))?;let ports=c.ports();let groups=c.groups();Ok(Built{circuit:c.circuit,groups,ports})
    }else{
        let mask=statement["decay_mask"].as_array().ok_or("decay mask")?.iter().map(|v|v.as_bool().ok_or("decay mask")).collect::<Result<Vec<_>,_>>()?;
        let graph=if kind=="fp32-clip-adamw-v1"{optimizer_fp32::recipe(s[1],&mask).map_err(|e|format!("optimizer {e:?}"))?.graph}else{optimizer::recipe(s[1],&mask).map_err(|e|format!("optimizer {e:?}"))?.graph};
        let values=if let Some(v)=private{words(v,"inputs",4*s[0]+4)?}else{let mut v=vec![0;4*s[0]+4];for i in 0..3{v[4*s[0]+i]=s[1] as u32;}v[4*s[0]+3]=0.0006f32.to_bits();v};
        let c=graph.compile_with_lowering(&values,Fp32Lowering::SharedDecodeV1).map_err(|e|format!("optimizer compile {e:?}"))?;
        let ports=c.input_words.iter().chain(&c.output_words).map(|w|w.raw).collect::<Vec<_>>();let groups=vec![("bf16-clipping-adamw-inputs-and-outputs".into(),ports.clone())];Ok(Built{circuit:c.circuit,groups,ports})
    }
}
fn root_value(root:&Root)->Value{json!({"variables":root.variables,"hide":root.commitment.hide,"digest":root.commitment.root.to_vec()})}
fn source_words(v:&Value)->Result<usize,String>{let(kind,s)=geometry(v)?;Ok(if kind=="private-exact-e4-dot-v1"{2*s[0]}else if kind=="online-e4-projection-v1"||kind==linear::bounded::s8::COMPONENT{s[0]*s[2]+s[1]*s[2]+s[0]*s[1]}else{4*s[0]+4})}
// This is an honest-constructor correspondence check, not a cryptographic
// claim about native execution or a bridge to separately registered roots.
fn check_expected_outputs(v:&Value,b:&Built)->Result<bool,String>{
    if v.get("expected_output_words").is_none(){return Ok(false);}
    let actual=&b.ports[source_words(v)?..];let expected=words(v,"expected_output_words",actual.len())?;
    if actual.iter().zip(expected).any(|(&w,v)|b.circuit.witness[w]!=zkml_reduction::goldilocks::Goldilocks::from(v)){return Err("caller supplied captured output differs from constrained relation".into());}Ok(true)
}
fn validate_root(v:&Value,root:&Root)->Result<(),String>{
    if v["source_root"]!=root_value(root){return Err("proof source root differs from externally expected statement".into());}Ok(())
}
fn context(v:&Value,b:&Built,root:&Root)->Result<Vec<u8>,String>{
    validate_root(v,root)?;let mut h=Sha256::new();h.update(b"DEEPSEEK-CPU-HIDING-PROJECTION-PROOF-v1\0");
    let optimizer_policy=if v["component"]=="fp32-clip-adamw-v1"{optimizer_fp32::POLICY}else{optimizer::POLICY};
    h.update(Sha256::digest(exact::POLICY));h.update(Sha256::digest(linear::POLICY));h.update(Sha256::digest(optimizer_policy));h.update(Sha256::digest(common::canonical(v)?));h.update(b.circuit.program.digest());Ok(h.finalize().to_vec())
}
fn verify(v:&Value,root:&Root,p:&ArgumentPacket)->Result<(Built,Vec<u8>),String>{
    if v["schema"]!="deepseek-hiding-component-statement-v1"||v.get("public_io").is_some(){return Err("private statement schema".into());}
    let b=build(v,None)?;let ctx=context(v,&b,root)?;
    common::options().verify_argument(&b.circuit.program,&b.groups,&[root.clone()],&ctx,p).map_err(|e|format!("verify {e:?}"))?;Ok((b,ctx))
}
fn receipt(v:&Value,b:&Built,ctx:&[u8],bytes:&[u8],seconds:f64,controls:Vec<&str>)->Result<Value,String>{
    Ok(json!({"schema":"deepseek-hiding-component-proof-receipt-v1","scope":"bounded-component","component":v["component"],"verified":true,
        "statement_sha256":sha(&common::canonical(v)?),"context_sha256":ctx.iter().map(|b|format!("{b:02x}")).collect::<String>(),
        "program_sha256":b.circuit.program.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),"proof_sha256":sha(bytes),"proof_bytes":bytes.len(),
        "wires":b.circuit.program.wires,"linear_gates":b.circuit.program.linear.len(),"mul_gates":b.circuit.program.mul.len(),
        "native_source_commitment_hiding":true,"disclosed_private_source_words":false,"end_to_end_zero_knowledge_claim":false,
        "whole_training_verified":false,"full_step_verified":false,"whole_chain_verified":false,"seconds":seconds,"rejected_controls":controls}))
}
fn main()->Result<(),String>{
    let a=std::env::args_os().skip(1).collect::<Vec<_>>();let timer=Instant::now();
    match a.first().and_then(|s|s.to_str()){
        Some("inspect-optimizer-numerical")if a.len()==3=>{
            let private:Value=serde_json::from_slice(&common::read(Path::new(&a[1]),1<<20)?).map_err(|e|e.to_string())?;
            let(step,mask)=optimizer_numerical_geometry(&private)?;let input=words(&private,"inputs",4*792+4)?;
            let recipe=optimizer_fp32::recipe(step,&mask).map_err(|e|format!("numerical recipe {e:?}"))?;
            let values=recipe.graph.eval(&input).map_err(|e|format!("numerical evaluation {e:?}"))?;
            let output=recipe.graph.outputs.iter().map(|&i|values[i]).collect::<Vec<_>>();
            let matched=if private.get("expected_output_words").is_some(){if words(&private,"expected_output_words",output.len())?!=output{return Err("captured optimizer outputs differ from numerical graph".into());}true}else{false};
            let r=json!({"schema":"deepseek-PRIVATE-full-optimizer-numerical-inspection-v1","component":OPTIMIZER_S8_NUMERICAL,"profile_id":linear::bounded::s8::PROFILE_ID,
                "coordinates":792,"completed_steps":step,"graph_nodes":recipe.graph.nodes.len(),"graph_sha256":recipe.graph.digest().map_err(|e|format!("graph digest {e:?}"))?.iter().map(|b|format!("{b:02x}")).collect::<String>(),
                "optimizer_policy_sha256":sha(optimizer_fp32::POLICY),"decayed_coordinates":mask.iter().filter(|&&b|b).count(),"diagnostic_output_words":output,
                "expected_output_words_matched":matched,"contains_private_derived_values":true,"publication":"private diagnostic; publish aggregate comparison counts only",
                "graph_evaluation_only":true,"program_materialized":false,"circuit_constructed":false,"cryptographic_proof_generated":false,"whole_training_verified":false});
            common::write_private(Path::new(&a[2]),&serde_json::to_vec_pretty(&r).map_err(|e|e.to_string())?)?;println!("{}",json!({"private_inspection_written":true,"diagnostic_word_count":r["diagnostic_output_words"].as_array().map(Vec::len).unwrap_or(0)}));Ok(())
        },
        Some("produce")if a.len()==5=>{
            let private:Value=serde_json::from_slice(&common::read(Path::new(&a[1]),1<<20)?).map_err(|e|e.to_string())?;
            let mut st=json!({"schema":"deepseek-hiding-component-statement-v1","component":private["component"],"run_id":private["run_id"],"step":private["step"]});
            match private["component"].as_str(){Some("private-exact-e4-dot-v1")=>{st["contraction"]=private["contraction"].clone();},Some("online-e4-projection-v1")=>{st["shape"]=private["shape"].clone();},Some("bf16-clip-adamw-v1"|"fp32-clip-adamw-v1")=>{for key in ["coordinates","completed_steps","decay_mask"]{st[key]=private[key].clone();}},_=>return Err("component".into())}
            let b=build(&st,Some(&private))?;b.circuit.check().map_err(|e|format!("constraints {e:?}"))?;
            let outputs_checked=check_expected_outputs(&private,&b)?;st["caller_supplied_output_check"]=json!(outputs_checked);
            let expected=build(&st,None)?;if b.circuit.program!=expected.circuit.program||b.groups!=expected.groups{return Err("private-value-dependent canonical shape".into());}drop(expected);
            let values=b.ports.iter().map(|&w|b.circuit.witness[w]).collect::<Vec<_>>();let source=FreshCommitment::commit(&values).map_err(|e|format!("source {e:?}"))?;let root=source.public_root();
            st["source_root"]=root_value(&root);let ctx=context(&st,&b,&root)?;common::write(Path::new(&a[2]),&serde_json::to_vec_pretty(&st).map_err(|e|e.to_string())?)?;
            let live=producer::prove_argument_packet_with_options(&b.circuit,&b.groups,&[&source],&ctx,&mut|s|eprintln!("PRIVATE_PROJECTION_STAGE {s}"),common::options()).map_err(|e|format!("prove {e:?}"))?;
            common::options().verify_argument(&b.circuit.program,&b.groups,&[root.clone()],&ctx,&live.proof).map_err(|e|format!("self verify {e:?}"))?;
            let bytes=common::encode(&root,&live.proof)?;common::write(Path::new(&a[3]),&bytes)?;
            let r=receipt(&st,&b,&ctx,&bytes,timer.elapsed().as_secs_f64(),vec![])?;common::write(Path::new(&a[4]),&serde_json::to_vec_pretty(&r).map_err(|e|e.to_string())?)?;println!("{r}");Ok(())
        },
        Some("inspect")if a.len()==3=>{
            let private:Value=serde_json::from_slice(&common::read(Path::new(&a[1]),1<<20)?).map_err(|e|e.to_string())?;
            let(kind,s)=geometry(&private)?;
            if kind=="online-e4-projection-v1"||kind==linear::bounded::s8::COMPONENT{
                let shape=linear::Shape{m:s[0],n:s[1],k:s[2]};let sequence8=kind==linear::bounded::s8::COMPONENT;
                let cost=if sequence8{linear::bounded::s8::census(linear::bounded::s8::Shape{m:s[0],n:s[1],k:s[2]})}else{linear::bounded::census(shape)}.map_err(|e|format!("census {e:?}"))?;
                let x=words(&private,"x",shape.m*shape.k)?;let w=words(&private,"w",shape.n*shape.k)?;let d=words(&private,"d",shape.m*shape.n)?;
                let output=if sequence8{linear::bounded::s8::evaluate(linear::bounded::s8::Shape{m:s[0],n:s[1],k:s[2]},&x,&w,&d)}else{linear::bounded::evaluate(shape,&x,&w,&d)}.map_err(|e|format!("evaluation {e:?}"))?;
                let r=json!({"schema":"deepseek-PRIVATE-projection-numerical-inspection-v1","component":kind,"shape":s,
                    "wires":cost.wires,"linear_gates":cost.linear,"mul_gates":cost.mul,"byte_queries":cost.bytes,"arithmetic_chunks_needed":cost.chunks(),
                    "single_packet_admitted":cost.single_packet_admitted(),"cost_method":"sum fixed-shape exact component costs; affine N1,2,3,8 checked; no cross-call decode cache",
                    "sequence8_numerical_only":sequence8,"numerical_profile_id":if sequence8{Some(linear::bounded::s8::PROFILE_ID)}else{None},
                    "numerical_policy_sha256":if sequence8{Some(sha(linear::bounded::s8::POLICY))}else{None},"unchanged_projection_policy_sha256":sha(linear::POLICY),
                    "diagnostic_output_words":output,"contains_private_derived_values":true,"publication":"private diagnostic; publish aggregate comparison counts and public cost geometry only",
                    "fully_materialized_program":false,"cryptographic_proof_generated":false,"whole_training_verified":false});
                common::write_private(Path::new(&a[2]),&serde_json::to_vec_pretty(&r).map_err(|e|e.to_string())?)?;println!("{}",json!({"private_inspection_written":true,"diagnostic_word_count":r["diagnostic_output_words"].as_array().map(Vec::len).unwrap_or(0)}));return Ok(());
            }
            let b=build(&private,Some(&private))?;b.circuit.check().map_err(|e|format!("constraints {e:?}"))?;
            let expected=build(&private,None)?;if b.circuit.program!=expected.circuit.program||b.groups!=expected.groups{return Err("private shape differs".into());}
            let(kind,s)=geometry(&private)?;let inputs=if kind=="private-exact-e4-dot-v1"{2*s[0]}else if kind=="online-e4-projection-v1"{s[0]*s[2]+s[1]*s[2]+s[0]*s[1]}else{4*s[0]+4};
            let output=b.ports[inputs..].iter().map(|&w|u32::try_from(b.circuit.witness[w].into_bigint().as_ref()[0]).map_err(|_|"output encoding")).collect::<Result<Vec<_>,_>>()?;
            let chunks=zkml_reduction::private_training::argument::program_chunks(&b.circuit.program).map_err(|e|format!("chunks {e:?}"))?;
            let groups=zkml_reduction::private_training::argument::approved_groups(&b.circuit.program,&b.groups).map_err(|e|format!("groups {e:?}"))?;
            let layout=zkml_reduction::private_training::step_layout::plan(b.circuit.program.wires,&groups).map_err(|e|format!("ports {e:?}"))?;
            let r=json!({"schema":"deepseek-PRIVATE-component-numerical-inspection-v1","component":kind,"shape":s,"wires":b.circuit.program.wires,
                "linear_gates":b.circuit.program.linear.len(),"mul_gates":b.circuit.program.mul.len(),"byte_queries":b.circuit.program.byte_queries.len(),
                "arithmetic_chunks":chunks.len(),"port_words":b.ports.len(),"port_layout":format!("{layout:?}"),
                "diagnostic_output_words":output,"contains_private_derived_values":true,"publication":"private diagnostic; publish aggregate comparison counts and public cost geometry only",
                "program_sha256":b.circuit.program.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),
                "canonical_private_shape":true,"constraints_pass":true,"cryptographic_proof_generated":false,"whole_training_verified":false});
            common::write_private(Path::new(&a[2]),&serde_json::to_vec_pretty(&r).map_err(|e|e.to_string())?)?;println!("{}",json!({"private_inspection_written":true,"diagnostic_word_count":r["diagnostic_output_words"].as_array().map(Vec::len).unwrap_or(0)}));Ok(())
        },
        Some("verify")if a.len()==4=>{
            let st:Value=serde_json::from_slice(&common::read(Path::new(&a[1]),1<<20)?).map_err(|e|e.to_string())?;
            if st["component"]==linear::bounded::s8::COMPONENT||st["component"]==OPTIMIZER_S8_NUMERICAL{return Err("S8 numerical-only observer cannot verify a proof".into());}
            let bytes=common::read(Path::new(&a[2]),(512<<20)+57)?;let(root,p)=common::decode(&bytes)?;let(b,ctx)=verify(&st,&root,&p)?;
            let mut wrong=st.clone();wrong["run_id"]=json!("coherent-wrong-run-binding");if verify(&wrong,&root,&p).is_ok(){return Err("changed context accepted".into());}
            let mut wrong_root=root.clone();wrong_root.commitment.root[0]^=1;
            if verify(&st,&wrong_root,&p).is_ok(){return Err("substituted source root accepted".into());}
            let mut wrong=st.clone();wrong["source_root"]=root_value(&wrong_root);if verify(&wrong,&wrong_root,&p).is_ok(){return Err("coherent changed source statement accepted".into());}
            let mut program=b.circuit.program.clone();program.linear.pop();if common::options().verify_argument(&program,&b.groups,&[root.clone()],&ctx,&p).is_ok(){return Err("changed Program accepted".into());}
            let controls=vec!["genuine-proof-wrong-run-context","external-source-root-substitution","genuine-proof-coherent-wrong-source-root","genuine-proof-wrong-program"];
            let r=receipt(&st,&b,&ctx,&bytes,timer.elapsed().as_secs_f64(),controls)?;common::write(Path::new(&a[3]),&serde_json::to_vec_pretty(&r).map_err(|e|e.to_string())?)?;println!("{r}");Ok(())
        },_=>Err("usage: deepseek_private_projection_pilot produce PRIVATE_WITNESS FRESH_STATEMENT FRESH_PROOF FRESH_RECEIPT | verify EXPECTED_STATEMENT PROOF FRESH_RECEIPT".into())
    }
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn captured_output_check_refuses_tamper_before_commit(){
        let mut v=json!({"component":"private-exact-e4-dot-v1","contraction":1,"lhs":[2f32.to_bits()],"rhs":[3f32.to_bits()],"expected_output_words":[6f32.to_bits()]});
        let b=build(&v,Some(&v)).unwrap();assert_eq!(check_expected_outputs(&v,&b),Ok(true));
        v["expected_output_words"][0]=json!(6f32.to_bits()+1);assert!(check_expected_outputs(&v,&b).is_err());
    }
    #[test]fn full_optimizer_refused_before_circuit_construction(){
        for component in ["bf16-clip-adamw-v1","fp32-clip-adamw-v1"]{
            let v=json!({"component":component,"coordinates":792,"completed_steps":0,"decay_mask":vec![true;792]});
            assert!(matches!(build(&v,None),Err(e) if e=="optimizer pilot geometry"));
        }
    }
    #[test]fn sequence8_requires_numerical_tag_and_never_admits_proof(){
        let old=json!({"component":"online-e4-projection-v1","shape":[8,8,8]});assert!(geometry(&old).is_err());
        let mut s8=json!({"component":linear::bounded::s8::COMPONENT,"profile_id":linear::bounded::s8::PROFILE_ID,"shape":[8,8,8]});
        assert!(geometry(&s8).is_ok());assert!(matches!(build(&s8,None),Err(e)if e.contains("numerical-only")));
        s8["profile_id"]=json!("deepseek-v3-inspired-ozaki-cpu-fp32-moments-v1");assert!(geometry(&s8).is_err());
    }
    #[test]fn full_optimizer_numerical_tag_never_enters_proof_builder(){
        let mut v=json!({"component":OPTIMIZER_S8_NUMERICAL,"profile_id":linear::bounded::s8::PROFILE_ID,"coordinates":792,"completed_steps":0,"decay_mask":(0..792).map(|i|i<640||i>=728).collect::<Vec<_>>()});
        assert!(optimizer_numerical_geometry(&v).is_ok());assert!(build(&v,None).is_err());
        v["coordinates"]=json!(2);assert!(optimizer_numerical_geometry(&v).is_err());v["coordinates"]=json!(792);
        v["decay_mask"][0]=json!(false);assert!(optimizer_numerical_geometry(&v).is_err());
    }
}
