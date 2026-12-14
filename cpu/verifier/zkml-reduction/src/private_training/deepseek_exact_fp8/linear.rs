//! Complete bounded projection composition for the separate online CPU recipe.
//! All caches/scales are circuit intermediates authenticated through the same
//! Program. This is a layer/custom-VJP component, not a full loss or optimizer.
use super::*;
pub mod bounded;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Shape {pub m:usize,pub n:usize,pub k:usize}
impl Shape{
    pub fn validate(self)->Result<(),Error>{
        if !(1..=4).contains(&self.m)||!(1..=16).contains(&self.n)||!(1..=16).contains(&self.k)||self.n*self.k>128{return Err(Error::Shape);}Ok(())
    }
}
pub const POLICY:&[u8]=b"deepseek-cpu-online-e4-projection-v1;M1..4-NK1..16-NKproduct<=128;master-and-x-BF16-before-quant;incoming-BF16;online-current-valid-amax;zero-scale1;RNE32-amax-div448-clamp-minnormal;raw-source-amax-no-FTZ;FP32-arithmetic-result-FTZ;standard-E4-saturate-RNE;row-activation-tile1x128;weight-block128x128;raw-exact-signed-dot-RNE32;left-scale-then-right-scale;add-from-positive-zero;forward-and-dX-BF16;dW-FP32;dW-from-dequantized-forward-cache-transpose-requant;D-each-orientation-from-incoming-BF16\0";
#[derive(Clone,Debug)]
struct Quantized{rows:Vec<Vec<WordWires>>,scales:Vec<WordWires>}
fn cast_bf16(c:&mut Circuit,inputs:&[WordWires])->Result<Vec<WordWires>,Error>{
    append_graph(c,&cast_graph(inputs.len()),inputs)
}
fn cast_graph(n:usize)->Graph{let mut g=Graph::new(n);g.outputs=(0..n).map(|i|{let v=g.bf16_cast(i);g.flush(v)}).collect();g}
fn epilogue_graph(bf16:bool)->Graph{
    let mut g=Graph::new(3);let zero=g.constant(0);
    let scaled=g.operation(Op::Mul,0,Some(1),None);let scaled=g.flush(scaled);
    let scaled=g.operation(Op::Mul,scaled,Some(2),None);let scaled=g.flush(scaled);
    let result=g.operation(Op::Add,zero,Some(scaled),None);let mut result=g.flush(result);
    if bf16{result=g.bf16_cast(result);result=g.flush(result);}g.outputs=vec![result];g
}
fn dequant_graph(n:usize)->Graph{let mut g=Graph::new(n+1);g.outputs=(0..n).map(|j|{let v=g.operation(Op::Mul,j,Some(n),None);g.flush(v)}).collect();g}
fn row_quant(c:&mut Circuit,inputs:&[WordWires],rows:usize,cols:usize)->Result<Quantized,Error>{
    if inputs.len()!=rows*cols{return Err(Error::Shape);}
    let mut q=Quantized{rows:Vec::new(),scales:Vec::new()};
    for row in inputs.chunks_exact(cols){let tile=quantize_tile(c,row)?;q.rows.push(tile.values);q.scales.push(tile.scale);}Ok(q)
}
fn transpose(input:&[WordWires],rows:usize,cols:usize)->Vec<WordWires>{(0..cols).flat_map(|j|(0..rows).map(move|i|input[i*cols+j].clone())).collect()}
fn matrix(c:&mut Circuit,a:&Quantized,b:&Quantized,bf16:bool)->Result<Vec<WordWires>,Error>{
    let mut output=Vec::new();
    for (i,row) in a.rows.iter().enumerate(){for (j,other) in b.rows.iter().enumerate(){
        let dot=append_dot(c,row,other)?;
        let g=epilogue_graph(bf16);
        output.push(append_graph(c,&g,&[dot,a.scales[i].clone(),b.scales[j].clone()])?.remove(0));
    }}Ok(output)
}
#[derive(Clone,Debug)]
pub struct Outputs{
    pub forward:Vec<WordWires>,pub input_gradient:Vec<WordWires>,pub weight_gradient:Vec<WordWires>,
    pub cached_input:Vec<WordWires>,pub cached_weight:Vec<WordWires>,
}
impl Outputs{pub fn ordered(&self)->Vec<WordWires>{self.forward.iter().chain(&self.input_gradient).chain(&self.weight_gradient).cloned().collect()}}

/// Source ordering is raw X[M,K], FP32 master W[N,K], actual D[M,N].
/// Sources take BF16 compute views before the projection/custom VJP.
pub fn append(c:&mut Circuit,s:Shape,x:&[WordWires],w:&[WordWires],d:&[WordWires])->Result<Outputs,Error>{
    s.validate()?;if x.len()!=s.m*s.k||w.len()!=s.n*s.k||d.len()!=s.m*s.n{return Err(Error::Shape);}
    let cost=bounded::census(s)?;if !cost.single_packet_admitted(){return Err(Error::Capacity{wires:cost.wires,linear:cost.linear,mul:cost.mul,chunks:cost.chunks()});}
    let x=cast_bf16(c,x)?;let w=cast_bf16(c,w)?;let d=cast_bf16(c,d)?;
    let qx=row_quant(c,&x,s.m,s.k)?;
    let weight=quantize_tile(c,&w)?;
    let qw=Quantized{rows:weight.values.chunks_exact(s.k).map(|r|r.to_vec()).collect(),scales:vec![weight.scale.clone();s.n]};
    let forward=matrix(c,&qx,&qw,true)?;
    let qd=row_quant(c,&d,s.m,s.n)?;
    // All admitted tiny weights fit one logical128x128 block, hence one scale
    // remains valid under transpose. Do not generalize this to multiple blocks.
    let wt=transpose(&weight.values,s.n,s.k);
    let wt=Quantized{rows:wt.chunks_exact(s.n).map(|r|r.to_vec()).collect(),scales:vec![weight.scale;s.k]};
    let input_gradient=matrix(c,&qd,&wt,true)?;
    // Recover the actual cached forward E4 values through their own row scales.
    // They are NOT replaced by original prequantization activations.
    let mut saved_x=Vec::new();
    for (i,row) in qx.rows.iter().enumerate(){
        let g=dequant_graph(row.len());
        let mut inputs=row.clone();inputs.push(qx.scales[i].clone());saved_x.extend(append_graph(c,&g,&inputs)?);
    }
    let dt=transpose(&d,s.m,s.n);let xt=transpose(&saved_x,s.m,s.k);
    let qdt=row_quant(c,&dt,s.n,s.m)?;let qxt=row_quant(c,&xt,s.k,s.m)?;
    let weight_gradient=matrix(c,&qdt,&qxt,false)?;
    Ok(Outputs{forward,input_gradient,weight_gradient,cached_input:qx.rows.into_iter().flatten().collect(),cached_weight:weight.values})
}

#[derive(Clone,Debug)]
pub struct Compiled{pub shape:Shape,pub circuit:Circuit,pub inputs:Vec<WordWires>,pub outputs:Outputs}
impl Compiled{
    pub fn ports(&self)->Vec<Wire>{self.inputs.iter().chain(self.outputs.ordered().iter()).map(|w|w.raw).collect()}
    pub fn groups(&self)->Vec<(String,Vec<Wire>)>{vec![("online-e4-projection-inputs-and-outputs".into(),self.ports())]}
    pub fn output_values(&self)->Result<Vec<u32>,Error>{self.outputs.ordered().iter().map(|w|raw(&self.circuit,w)).collect()}
}
pub fn compile(s:Shape,x:&[u32],w:&[u32],d:&[u32])->Result<Compiled,Error>{
    s.validate()?;if x.len()!=s.m*s.k||w.len()!=s.n*s.k||d.len()!=s.m*s.n{return Err(Error::Shape);}
    let cost=bounded::census(s)?;if !cost.single_packet_admitted(){return Err(Error::Capacity{wires:cost.wires,linear:cost.linear,mul:cost.mul,chunks:cost.chunks()});}
    let mut circuit=Circuit::new();let inputs=x.iter().chain(w).chain(d).map(|&v|allocate_word(&mut circuit,v)).collect::<Result<Vec<_>,_>>()?;
    let output=append(&mut circuit,s,&inputs[..x.len()],&inputs[x.len()..x.len()+w.len()],&inputs[x.len()+w.len()..])?;
    Ok(Compiled{shape:s,circuit,inputs,outputs:output})
}

/// BF16 persistent moment rounding only. The caller must bind `gradient` to
/// the correctly clipped full-tree gradient; this helper does not prove that
/// clipping, bias correction or parameter updates happened.
pub fn append_moments(c:&mut Circuit,m:&WordWires,v:&WordWires,gradient:&WordWires)->Result<[WordWires;2],Error>{
    let mut g=Graph::new(3);let one=g.constant(1f32.to_bits());let b1=g.constant(0.9f32.to_bits());let b2=g.constant(0.95f32.to_bits());
    let mview=g.bf16_cast(0);let mview=g.assert_equal(0,mview);let vview=g.bf16_cast(1);let vview=g.assert_equal(1,vview);
    let c1=g.operation(Op::Sub,one,Some(b1),None);let c1=g.flush(c1);
    let c2=g.operation(Op::Sub,one,Some(b2),None);let c2=g.flush(c2);
    let oldm=g.operation(Op::Mul,b1,Some(mview),None);let oldm=g.flush(oldm);
    let newm=g.operation(Op::Mul,c1,Some(2),None);let newm=g.flush(newm);
    let newm=g.operation(Op::Add,oldm,Some(newm),None);let newm=g.flush(newm);let newm=g.bf16_cast(newm);let newm=g.flush(newm);
    let oldv=g.operation(Op::Mul,b2,Some(vview),None);let oldv=g.flush(oldv);
    let square=g.operation(Op::Mul,2,Some(2),None);let square=g.flush(square);
    let newv=g.operation(Op::Mul,c2,Some(square),None);let newv=g.flush(newv);
    let newv=g.operation(Op::Add,oldv,Some(newv),None);let newv=g.flush(newv);let newv=g.bf16_cast(newv);let newv=g.flush(newv);
    g.outputs=vec![newm,newv];append_graph(c,&g,&[m.clone(),v.clone(),gradient.clone()])?.try_into().map_err(|_|Error::Shape)
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn complete_scalar_projection_and_private_shape(){
        let s=Shape{m:1,n:1,k:1};let a=compile(s,&[2f32.to_bits()],&[3f32.to_bits()],&[4f32.to_bits()]).unwrap();a.circuit.check().unwrap();
        // The two separately rounded dequantization multiplies leave dW one
        // FP32 ULP above8; unlike forward/dX it has no BF16 epilogue.
        assert_eq!(a.output_values().unwrap(),vec![6f32.to_bits(),12f32.to_bits(),8f32.to_bits()+1]);
        let b=compile(s,&[0],&[0],&[0]).unwrap();b.circuit.check().unwrap();assert_eq!(a.circuit.program,b.circuit.program);
    }
    #[test]fn bf16_moment_storage_uses_rounded_workspace(){
        let mut c=Circuit::new();let m=allocate_word(&mut c,0).unwrap();let v=allocate_word(&mut c,0).unwrap();let d=allocate_word(&mut c,1f32.to_bits()).unwrap();
        let out=append_moments(&mut c,&m,&v,&d).unwrap();c.check().unwrap();
        assert_eq!(raw(&c,&out[0]).unwrap(),0x3dcd_0000);assert_eq!(raw(&c,&out[1]).unwrap(),0x3d4d_0000);
        let mut bad=c.clone();bad.witness[out[0].raw]+=B::one();assert!(bad.check().is_err());
    }
    #[test]fn bf16_rounding_precedes_result_ftz_at_minimum_normal(){
        let mut c=Circuit::new();
        let inputs=[0x007f_ffff,0x807f_ffff,0x0000_0001,0x8000_0001].map(|x|allocate_word(&mut c,x).unwrap());
        let result=cast_bf16(&mut c,&inputs).unwrap();c.check().unwrap();
        assert_eq!(result.iter().map(|w|raw(&c,w).unwrap()).collect::<Vec<_>>(),vec![0x0080_0000,0x8080_0000,0,0x8000_0000]);
    }
}
