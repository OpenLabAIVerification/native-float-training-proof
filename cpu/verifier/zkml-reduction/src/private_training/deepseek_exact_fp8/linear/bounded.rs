//! Bounded evaluation and public cost census without a giant monolithic
//! Program. Numerical outputs are not proof receipts. The public census sums
//! exact fixed-shape component costs; each affine family checks N1,2,3,8.
use super::*;
use std::sync::OnceLock;
pub mod s8;
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Cost{pub wires:usize,pub linear:usize,pub mul:usize,pub bytes:usize}
impl Cost{
    fn of(c:&Circuit)->Self{Self{wires:c.witness.len(),linear:c.program.linear.len(),mul:c.program.mul.len(),bytes:c.program.byte_queries.len()}}
    fn plus(self,b:Self)->Self{Self{wires:self.wires+b.wires,linear:self.linear+b.linear,mul:self.mul+b.mul,bytes:self.bytes+b.bytes}}
    fn minus(self,b:Self)->Self{Self{wires:self.wires-b.wires,linear:self.linear-b.linear,mul:self.mul-b.mul,bytes:self.bytes-b.bytes}}
    fn times(self,n:usize)->Self{Self{wires:self.wires*n,linear:self.linear*n,mul:self.mul*n,bytes:self.bytes*n}}
    pub fn chunks(self)->usize{let limit=(1usize<<crate::adamw_ssa_gkr::MAX_TRACE_VARIABLES)-1;self.linear.saturating_sub(1).max(self.mul).max(1).div_ceil(limit)}
    pub fn single_packet_admitted(self)->bool{let cap=1usize<<crate::adamw_ssa::MAX_PROGRAM_VARIABLES;self.wires<=cap&&self.linear<=cap&&self.mul<=cap&&self.bytes<=cap&&self.chunks()<=crate::private_training::argument::MAX_CHUNKS}
}
#[derive(Clone,Copy)]struct Affine{one:Cost,step:Cost}
impl Affine{fn at(self,n:usize)->Cost{self.one.plus(self.step.times(n-1))}}
fn sample(kind:u8,n:usize)->Result<Cost,Error>{
    let mut c=Circuit::new();let count=match kind{0|1=>n,2=>2*n,3=>n+1,_=>3};
    let inputs=(0..count).map(|_|allocate_word(&mut c,0)).collect::<Result<Vec<_>,_>>()?;let before=Cost::of(&c);
    match kind{
        0=>{cast_bf16(&mut c,&inputs)?;},1=>{quantize_tile(&mut c,&inputs)?;},
        2=>{append_dot(&mut c,&inputs[..n],&inputs[n..])?;},
        3=>{append_graph(&mut c,&dequant_graph(n),&inputs)?;},
        4=>{append_graph(&mut c,&epilogue_graph(true),&inputs)?;},
        5=>{append_graph(&mut c,&epilogue_graph(false),&inputs)?;},_=>return Err(Error::Shape)
    }
    c.check().map_err(|_|Error::Constraint)?;Ok(Cost::of(&c).minus(before))
}
fn affine(kind:u8)->Result<Affine,Error>{
    let one=sample(kind,1)?;let two=sample(kind,2)?;let three=sample(kind,3)?;let eight=sample(kind,8)?;
    let a=Affine{one,step:two.minus(one)};
    if a.at(3)!=three||a.at(8)!=eight{return Err(Error::Graph("non-affine public cost family".into()));}Ok(a)
}
struct Model{input:Cost,cast:Affine,quant:Affine,dot:Affine,saved:Affine,epibf16:Cost,epif32:Cost}
fn model()->Result<&'static Model,Error>{
    static CACHE:OnceLock<Result<Model,Error>>=OnceLock::new();
    CACHE.get_or_init(||{let mut c=Circuit::new();let before=Cost::of(&c);allocate_word(&mut c,0)?;let input=Cost::of(&c).minus(before);
        Ok(Model{input,cast:affine(0)?,quant:affine(1)?,dot:affine(2)?,saved:affine(3)?,epibf16:sample(4,1)?,epif32:sample(5,1)?})
    }).as_ref().map_err(Clone::clone)
}
/// The composition contains no cross-call decode cache: each append_graph owns
/// a local compiler cache. Dot decoding also allocates a fixed code-bit layout.
/// These public call counts therefore sum without private-value assumptions.
pub fn census(s:Shape)->Result<Cost,Error>{
    s.validate()?;census_dimensions(s)
}
// Private shared implementation: each public wrapper validates its own
// geometry. This does not broaden the S4 proof/compile admission policy.
fn census_dimensions(s:Shape)->Result<Cost,Error>{
    let a=model()?;let base=Cost::of(&Circuit::new());let(m,n,k)=(s.m,s.n,s.k);
    let mut c=base.plus(a.input.times(m*k+n*k+m*n));
    for size in [m*k,n*k,m*n]{c=c.plus(a.cast.at(size));}
    c=c.plus(a.quant.at(k).times(m)).plus(a.quant.at(n*k));
    c=c.plus(a.quant.at(n).times(m)).plus(a.quant.at(m).times(n+k));
    c=c.plus(a.dot.at(k).times(m*n)).plus(a.dot.at(n).times(m*k)).plus(a.dot.at(m).times(n*k));
    c=c.plus(a.epibf16.times(m*n+m*k)).plus(a.epif32.times(n*k));
    Ok(c.plus(a.saved.at(k).times(m)))
}
fn eval(g:&Graph,input:&[u32])->Result<Vec<u32>,Error>{let all=g.eval(input)?;Ok(g.outputs.iter().map(|&i|all[i]).collect())}
struct Q{rows:Vec<Vec<u32>>,scales:Vec<u32>}
fn quant(input:&[u32],rows:usize,cols:usize)->Result<Q,Error>{
    if input.len()!=rows*cols{return Err(Error::Shape);}let mut q=Q{rows:Vec::new(),scales:Vec::new()};
    for row in input.chunks_exact(cols){let v=eval(&quantization_graph(cols)?,row)?;q.scales.push(v[0]);q.rows.push(v[1..].to_vec());}Ok(q)
}
fn transpose_raw(input:&[u32],rows:usize,cols:usize)->Vec<u32>{(0..cols).flat_map(|j|(0..rows).map(move|i|input[i*cols+j])).collect()}
fn gemm(a:&Q,b:&Q,bf16:bool)->Result<Vec<u32>,Error>{
    let mut out=Vec::new();let g=epilogue_graph(bf16);
    for(i,row)in a.rows.iter().enumerate(){for(j,rhs)in b.rows.iter().enumerate(){
        if row.len()!=rhs.len(){return Err(Error::Shape);}let mut s=0i64;for(&x,&y)in row.iter().zip(rhs){s+=integer_units(x)?*integer_units(y)?;}
        out.push(eval(&g,&[round_units(s)?,a.scales[i],b.scales[j]])?[0]);
    }}Ok(out)
}
/// Pure bounded Graph evaluation plus exact integer dots. This cross-checks an
/// actual CPU capture without constructing or claiming a large proof Program.
pub fn evaluate(s:Shape,x:&[u32],w:&[u32],d:&[u32])->Result<Vec<u32>,Error>{
    s.validate()?;evaluate_dimensions(s,x,w,d)
}
fn evaluate_dimensions(s:Shape,x:&[u32],w:&[u32],d:&[u32])->Result<Vec<u32>,Error>{
    if x.len()!=s.m*s.k||w.len()!=s.n*s.k||d.len()!=s.m*s.n{return Err(Error::Shape);}
    let x=eval(&cast_graph(x.len()),x)?;let w=eval(&cast_graph(w.len()),w)?;let d=eval(&cast_graph(d.len()),d)?;
    let qx=quant(&x,s.m,s.k)?;let weight=eval(&quantization_graph(w.len())?,&w)?;
    let qw=Q{rows:weight[1..].chunks_exact(s.k).map(|r|r.to_vec()).collect(),scales:vec![weight[0];s.n]};
    let mut output=gemm(&qx,&qw,true)?;let qd=quant(&d,s.m,s.n)?;
    let wt=transpose_raw(&weight[1..],s.n,s.k);let wt=Q{rows:wt.chunks_exact(s.n).map(|r|r.to_vec()).collect(),scales:vec![weight[0];s.k]};
    output.extend(gemm(&qd,&wt,true)?);
    let mut saved=Vec::new();for(i,row)in qx.rows.iter().enumerate(){let mut inputs=row.clone();inputs.push(qx.scales[i]);saved.extend(eval(&dequant_graph(row.len()),&inputs)?);}
    let dt=transpose_raw(&d,s.m,s.n);let xt=transpose_raw(&saved,s.m,s.k);
    output.extend(gemm(&quant(&dt,s.n,s.m)?,&quant(&xt,s.k,s.m)?,false)?);Ok(output)
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn exact_cost_census_matches_materialized_scalar_and_evaluation(){
        let s=Shape{m:1,n:1,k:1};let c=compile(s,&[2f32.to_bits()],&[3f32.to_bits()],&[4f32.to_bits()]).unwrap();
        assert_eq!(census(s).unwrap(),Cost::of(&c.circuit));assert_eq!(evaluate(s,&[2f32.to_bits()],&[3f32.to_bits()],&[4f32.to_bits()]).unwrap(),c.output_values().unwrap());
        let q=census(Shape{m:4,n:8,k:8}).unwrap();assert!(!q.single_packet_admitted());
    }
}
