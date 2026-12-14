//! Complete bounded clipping/AdamW graph for the new CPU policy. Persistent
//! moments are BF16 BEFORE bias correction; masters/gradients stay FP32.
//! A caller must authenticate the full intended gradient inventory and mask.
use super::*;
use fp32_graph::NodeId;
pub const MAX_COORDINATES:usize=792;
pub const POLICY:&[u8]=b"deepseek-cpu-clip-adamw-v1;N1..792;ascending-flat-global-norm-FMA-from-positive-zero;sqrt;clip-if-norm>=1;beta1-f32-.9;beta2-f32-.95;workspace-FP32-result-FTZ;moment-BF16-RNE-result-FTZ-before-bias-correction;epsilon-f32-1e-8;public-decay-mask-.1;count0-or1-repeated-FP32-beta-powers;raw-counter-source-checked;constant-f32-lr-.0006;master-FMA-negative-rate-direction-old;separate-mul-updates\0";
fn op(g:&mut Graph,op:Op,a:NodeId,b:Option<NodeId>,c:Option<NodeId>)->NodeId{let n=g.operation(op,a,b,c);g.flush(n)}
fn mul(g:&mut Graph,a:NodeId,b:NodeId)->NodeId{op(g,Op::Mul,a,Some(b),None)}
fn add(g:&mut Graph,a:NodeId,b:NodeId)->NodeId{op(g,Op::Add,a,Some(b),None)}
fn sub(g:&mut Graph,a:NodeId,b:NodeId)->NodeId{op(g,Op::Sub,a,Some(b),None)}
fn div(g:&mut Graph,a:NodeId,b:NodeId)->NodeId{op(g,Op::Div,a,Some(b),None)}
fn rounded_moment(g:&mut Graph,v:NodeId)->NodeId{let v=g.bf16_cast(v);g.flush(v)}
#[derive(Clone,Debug)]
pub struct Recipe{pub graph:Graph,pub coordinates:usize,pub completed_steps:usize,pub decay:Vec<bool>,pub output:Outputs}
#[derive(Clone,Debug)]
pub struct Outputs{pub masters:Vec<NodeId>,pub m:Vec<NodeId>,pub v:Vec<NodeId>,pub updates:Vec<NodeId>,pub norm:NodeId,pub clipped:Vec<NodeId>,pub counters:[NodeId;3],pub learning_rate:NodeId}
impl Outputs{pub fn ordered(&self)->Vec<NodeId>{self.masters.iter().chain(&self.m).chain(&self.v).chain(&self.updates).copied().chain([self.norm]).chain(self.clipped.iter().copied()).chain(self.counters).chain([self.learning_rate]).collect()}}

/// Inputs: masters[N], raw gradients[N], BF16-expanded m[N], v[N], three raw
/// s32 counter words, raw FP32 LR. Only fresh and actual second step are admitted.
pub fn recipe(completed_steps:usize,decay:&[bool])->Result<Recipe,Error>{
    let n=decay.len();if !(1..=MAX_COORDINATES).contains(&n)||completed_steps>1{return Err(Error::Shape);}
    let mut g=Graph::new(4*n+4);let zero=g.constant(0);let one=g.constant(1f32.to_bits());let b1=g.constant(0.9f32.to_bits());let b2=g.constant(0.95f32.to_bits());
    let eps=g.constant(1e-8f32.to_bits());let wd=g.constant(0.1f32.to_bits());let lr=g.constant(0.0006f32.to_bits());
    let rate=g.assert_equal(4*n+3,lr);let negative_rate=g.native_unary(NativeUnary::Negate,rate);
    let count=g.constant(completed_steps as u32);let next=g.constant((completed_steps+1)as u32);
    let counters=std::array::from_fn(|i|{let c=g.assert_equal(4*n+i,count);g.assert_equal(c,count);next});
    let mut weights=Vec::new();let mut grads=Vec::new();let mut ms=Vec::new();let mut vs=Vec::new();
    for i in 0..n{
        // Source loads are exact. FTZ follows declared arithmetic results;
        // e.g. the norm<1 branch must retain a raw subnormal gradient.
        weights.push(i);grads.push(n+i);
        let m=g.bf16_cast(2*n+i);let mut m=g.assert_equal(2*n+i,m);
        let v=g.bf16_cast(3*n+i);let mut v=g.assert_equal(3*n+i,v);
        if completed_steps==0{m=g.assert_equal(m,zero);v=g.assert_equal(v,zero);}
        ms.push(m);vs.push(v);
    }
    let mut acc=zero;for &gradient in &grads{acc=op(&mut g,Op::Fma,gradient,Some(gradient),Some(acc));}
    let norm=op(&mut g,Op::Sqrt,acc,None,None);let under=g.less(norm,one);let safe=g.select(under,one,norm);
    let mut clipped=Vec::new();for &gradient in &grads{let q=div(&mut g,gradient,safe);clipped.push(g.select(under,gradient,q));}
    let c1=sub(&mut g,one,b1);let c2=sub(&mut g,one,b2);
    let(mut p1,mut p2)=(one,one);for _ in 0..=completed_steps{p1=mul(&mut g,p1,b1);p2=mul(&mut g,p2,b2);}
    let bias1=sub(&mut g,one,p1);let bias2=sub(&mut g,one,p2);
    let mut mnext=Vec::new();let mut vnext=Vec::new();let mut updated=Vec::new();let mut updates=Vec::new();
    for i in 0..n{
        let old=mul(&mut g,b1,ms[i]);let current=mul(&mut g,c1,clipped[i]);let m=add(&mut g,old,current);let m=rounded_moment(&mut g,m);
        let old=mul(&mut g,b2,vs[i]);let square=mul(&mut g,clipped[i],clipped[i]);let current=mul(&mut g,c2,square);let v=add(&mut g,old,current);let v=rounded_moment(&mut g,v);
        let mh=div(&mut g,m,bias1);let vh=div(&mut g,v,bias2);let denominator=op(&mut g,Op::Sqrt,vh,None,None);let denominator=add(&mut g,denominator,eps);
        let direction=div(&mut g,mh,denominator);let decay=if decay[i]{mul(&mut g,weights[i],wd)}else{zero};let direction=add(&mut g,direction,decay);
        let weight=op(&mut g,Op::Fma,negative_rate,Some(direction),Some(weights[i]));let update=mul(&mut g,negative_rate,direction);
        mnext.push(m);vnext.push(v);updated.push(weight);updates.push(update);
    }
    let output=Outputs{masters:updated,m:mnext,v:vnext,updates,norm,clipped,counters,learning_rate:rate};g.outputs=output.ordered();
    Ok(Recipe{graph:g,coordinates:n,completed_steps,decay:decay.to_vec(),output})
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn complete_two_coordinate_clipping_adamw_and_source_guards(){
        let r=recipe(0,&[true,false]).unwrap();
        let input=vec![1f32.to_bits(),(-2f32).to_bits(),3f32.to_bits(),4f32.to_bits(),0,0,0,0,0,0,0,0.0006f32.to_bits()];
        let v=r.graph.eval(&input).unwrap();assert_eq!(v[r.output.norm],5f32.to_bits());
        assert_eq!(r.output.clipped.iter().map(|&i|v[i]).collect::<Vec<_>>(),vec![0.6f32.to_bits(),0.8f32.to_bits()]);
        for &i in r.output.m.iter().chain(&r.output.v){assert_eq!(v[i]&0xffff,0);}
        let c=r.graph.compile_with_lowering(&input,Fp32Lowering::SharedDecodeV1).unwrap();c.circuit.check().unwrap();
        let mut bad=input.clone();bad[4]=1f32.to_bits();assert!(r.graph.eval(&bad).is_err());
        let mut bad=input.clone();bad[8]=1;assert!(r.graph.eval(&bad).is_err());
        let mut bad=c.circuit.clone();bad.witness[c.output_words[0].raw]+=B::one();assert!(bad.check().is_err());
    }
    #[test]fn zero_norm_and_carried_bf16_moment_domain(){
        let r=recipe(1,&[false]).unwrap();
        let input=vec![1f32.to_bits(),0,0.125f32.to_bits(),0.25f32.to_bits(),1,1,1,0.0006f32.to_bits()];
        let v=r.graph.eval(&input).unwrap();assert_eq!(v[r.output.norm],0);assert_eq!(v[r.output.counters[0]],2);
        let c=r.graph.compile_with_lowering(&input,Fp32Lowering::SharedDecodeV1).unwrap();c.circuit.check().unwrap();
        let mut bad=input;bad[2]+=1;assert!(r.graph.eval(&bad).is_err());assert!(recipe(2,&[true]).is_err());
    }
    #[test]fn exact_source_gradient_load_is_retained_below_clip_threshold(){
        let r=recipe(0,&[false]).unwrap();
        for gradient in [0x0000_0001,0x8000_0001]{
            let input=vec![0,gradient,0,0,0,0,0,0.0006f32.to_bits()];
            let values=r.graph.eval(&input).unwrap();assert_eq!(values[r.output.norm],0);assert_eq!(values[r.output.clipped[0]],gradient);
            let c=r.graph.compile_with_lowering(&input,Fp32Lowering::SharedDecodeV1).unwrap();c.circuit.check().unwrap();
        }
    }
}
