//! Separately versioned exact standard-E4M3FN dot relation for the CPU profile.
//!
//! The host supplies hints only. Every FP8 decode, signed integer product/sum,
//! unique centered lift and RNE32 output is constrained. The existing registered
//! floating-point graphs/defaults are not changed. This module is a component,
//! not an assertion that a whole training step or native GPU was verified.
use super::{arithmetic::{Circuit, Wire}, fp32_graph::{self, Graph, Fp32Lowering, NativeUnary, Op}, tiny_transformer_fp8::{self as fp8, Fp8Format}};
use crate::{adamw_ssa::WordWires, goldilocks::Goldilocks as B};
use ark_ff::{One, PrimeField};
pub mod linear;
pub mod optimizer;
pub mod optimizer_fp32;

pub const MAX_K: usize = 128;
pub const MAX_QUANT_WORDS: usize = 128;
pub const INTEGER_UNIT: u32 = 9;
pub const MAX_INTEGER: i64 = 229_376;
pub const POLICY: &[u8] = b"deepseek-cpu-exact-e4m3fn-dot-v1;expanded-raw-word-sources;signed-units-2^-9;finite-codes-0..126;K1..128;exact-signed-sum-abs-below-2^43;RNE32-at-2^-18;ties-even;cancel-positive-zero;no-host-float-rounding\0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error { Shape, NonFinite, NotE4, Wire, Graph(String), Constraint, Capacity{wires:usize,linear:usize,mul:usize,chunks:usize} }
impl From<fp32_graph::Error> for Error {
    fn from(e: fp32_graph::Error) -> Self { Self::Graph(format!("{e:?}")) }
}

fn term(w: Wire) -> Vec<(Wire, B)> { vec![(w, B::one())] }
fn boolean(c: &mut Circuit, v: bool) -> Wire {
    let w = c.alloc(B::from(v as u64));
    c.assert_product(term(w), vec![(w, B::one()), (0, -B::one())], vec![]);
    w
}
fn product(c: &mut Circuit, a: Wire, b: Wire) -> Wire {
    let out = c.alloc(c.witness[a] * c.witness[b]);
    c.assert_product(term(a), term(b), term(out)); out
}
fn complement(c: &mut Circuit, a: Wire) -> Wire {
    c.linear(vec![(0, B::one()), (a, -B::one())])
}
fn disjunction(c: &mut Circuit, a: Wire, b: Wire) -> Wire {
    let ab = product(c, a, b);
    c.linear(vec![(a, B::one()), (b, B::one()), (ab, -B::one())])
}
fn weighted(c: &mut Circuit, bits: &[Wire]) -> Wire {
    c.linear(bits.iter().enumerate().map(|(i,&w)| (w, B::from(1u64 << i))).collect())
}
fn one_hot(c: &mut Circuit, bits: &[Wire]) -> Vec<Wire> {
    let mut hot = vec![0];
    for &bit in bits {
        let not = complement(c, bit);
        let previous = hot;
        hot = vec![1; previous.len()*2];
        let half=hot.len()/2;
        for (i,w) in previous.into_iter().enumerate() {
            hot[i] = product(c, w, not);
            hot[i + half] = product(c, w, bit);
        }
    }
    hot
}
fn raw(c: &Circuit, w: &WordWires) -> Result<u32,Error> {
    if w.raw >= c.witness.len() || w.bits.iter().any(|&i| i>=c.witness.len()) { return Err(Error::Wire); }
    u32::try_from(c.witness[w.raw].into_bigint().as_ref()[0]).map_err(|_|Error::Wire)
}

/// Allocate a finite raw binary32 encoding, with 32 Boolean bits, reconstruction
/// and exclusion of exponent255. Signed zeros and subnormals remain distinct.
pub fn allocate_word(c: &mut Circuit, value: u32) -> Result<WordWires,Error> {
    if value & 0x7f80_0000 == 0x7f80_0000 { return Err(Error::NonFinite); }
    let out = c.alloc(B::from(value));
    let bits = std::array::from_fn(|i| boolean(c, value>>i & 1 != 0));
    let decoded = weighted(c, &bits);
    c.assert_zero(vec![(out,B::one()),(decoded,-B::one())]);
    let mut all = bits[23];
    for &bit in &bits[24..31] { all=product(c,all,bit); }
    c.assert_zero(term(all));
    Ok(WordWires{raw:out,bits})
}

/// Independent standard-codebook integer hint. Both raw signed-zero encodings
/// are retained at the source but map to the integer zero.
pub fn integer_units(value: u32) -> Result<i64,Error> {
    let code = code_hint(value)?;
    let magnitude = i64::from(code & 127);
    let exponent = magnitude >> 3;
    let mantissa = magnitude & 7;
    let units = if exponent==0 { mantissa } else { (8+mantissa) << (exponent-1) };
    Ok(if code&128==0 {units} else {-units})
}
fn code_hint(value: u32) -> Result<u8,Error> {
    let sign = ((value >> 24) & 128) as u8;
    for magnitude in 0..=126 {
        let code = magnitude | sign;
        if fp8::decode_bits(Fp8Format::E4M3Fn, code)? == value { return Ok(code); }
    }
    Err(Error::NotE4)
}

fn append_integer(c: &mut Circuit, input: &WordWires) -> Result<(Wire,i64),Error> {
    let value=raw(c,input)?;
    let code=code_hint(value)?;
    let bits: [Wire;8]=std::array::from_fn(|i| boolean(c,code>>i&1!=0));
    let exp_hot=one_hot(c,&bits[3..7]);
    let mant_hot=one_hot(c,&bits[..3]);
    // Exponent15,mantissa7 is the sole nonfinite magnitude in E4M3FN.
    let invalid=product(c,exp_hot[15],mant_hot[7]); c.assert_zero(term(invalid));
    let mantissa=weighted(c,&bits[..3]);
    let normal_mantissa=c.linear(vec![(mantissa,B::one()),(0,B::from(8u64))]);
    let mut units=Vec::new();
    for (e,&hot) in exp_hot.iter().enumerate() {
        let m=if e==0 {mantissa} else {normal_mantissa};
        let selected=product(c,hot,m);
        units.push((selected,B::from(if e==0 {1} else {1u64<<(e-1)})));
    }
    let magnitude=c.linear(units);
    let signed_part=product(c,bits[7],magnitude);
    let signed=c.linear(vec![(magnitude,B::one()),(signed_part,-B::from(2u64))]);
    // Reconstruct the expanded raw FP32 source from the SAME code bits.
    // Every E4 subnormal is a normal FP32 number except the signed zeros.
    let sub=c.linear(mant_hot.iter().enumerate().map(|(m,&w)| {
        (w,B::from(fp8::decode_bits(Fp8Format::E4M3Fn,m as u8).expect("finite code")))
    }).collect());
    let sub=product(c,exp_hot[0],sub);
    let normal=complement(c,exp_hot[0]);
    let normal_m=product(c,normal,mantissa);
    let exponent=weighted(c,&bits[3..7]);
    c.assert_zero(vec![
        (input.raw,-B::one()),(bits[7],B::from(1u64<<31)),(sub,B::one()),
        (normal,B::from(120u64<<23)),(exponent,B::from(1u64<<23)),
        (normal_m,B::from(1u64<<20)),
    ]);
    Ok((signed,integer_units(value)?))
}

/// Exact integer-only RNE32 hint on the bounded E4 dot domain. No float cast,
/// direct BF16 rounding, or field-residue interpretation occurs here.
pub fn round_units(sum: i64) -> Result<u32,Error> {
    let magnitude=sum.unsigned_abs();
    if magnitude >= 1u64<<43 { return Err(Error::Shape); }
    if magnitude==0 { return Ok(0); }
    let i=63-magnitude.leading_zeros();
    let significand=if i<=23 { magnitude<<(23-i) } else {
        let shift=i-23;
        let top=magnitude>>shift;
        let low=magnitude&((1u64<<shift)-1);
        let half=1u64<<(shift-1);
        top+u64::from(low>half || low==half && top&1!=0)
    };
    // Adding the rounded 24-bit significand also handles its carry into the
    // exponent. i-18 is always a normal finite binary32 exponent.
    let mag_bits=((u64::from(i)+108)<<23)+significand;
    Ok((mag_bits as u32)|if sum<0 {1<<31} else {0})
}

fn append_round(c:&mut Circuit, sum:Wire, hint:i64) -> Result<WordWires,Error> {
    let magnitude=hint.unsigned_abs();
    let sign=boolean(c,hint<0);
    let bits: [Wire;43]=std::array::from_fn(|i|boolean(c,magnitude>>i&1!=0));
    let mag=weighted(c,&bits);
    let signed_part=product(c,sign,mag);
    c.assert_zero(vec![(sum,B::one()),(mag,-B::one()),(signed_part,B::from(2u64))]);
    // |S|<2^43<p/2 and the format/K theorem bounds the actual integer sum by
    // 128*(7*2^15)^2=49*2^37<2^43. Thus this signed lift is unique, not S+p.
    let mut hot=[1;43];
    let mut any=1;
    for i in (0..43).rev() {
        let not=complement(c,any);
        hot[i]=product(c,bits[i],not);
        any=c.linear(vec![(any,B::one()),(hot[i],B::one())]);
    }
    let zero=complement(c,any);
    let negative_zero=product(c,zero,sign); c.assert_zero(term(negative_zero));
    let mut sticky=[1;19];
    for i in 1..19 { sticky[i]=disjunction(c,sticky[i-1],bits[i-1]); }
    let mut alternatives=Vec::new();
    for i in 0..43 {
        let candidate=if i<=23 {
            let mut terms=vec![(0,B::from((i as u64+109)<<23))];
            terms.extend((0..i).map(|j|(bits[j],B::from(1u64<<(j+23-i)))));
            c.linear(terms)
        } else {
            let shift=i-23;
            let top=weighted(c,&bits[shift..=i]);
            let above_half=disjunction(c,sticky[shift-1],bits[shift]);
            let increment=product(c,bits[shift-1],above_half);
            c.linear(vec![(0,B::from((i as u64+108)<<23)),(top,B::one()),(increment,B::one())])
        };
        let selected=product(c,hot[i],candidate); alternatives.push((selected,B::one()));
    }
    alternatives.push((sign,B::from(1u64<<31)));
    let out=allocate_word(c,round_units(hint)?)?;
    alternatives.push((out.raw,-B::one())); c.assert_zero(alternatives);
    Ok(out)
}

/// Append one exact scalar contraction. The returned raw FP32 word is fully
/// constrained; its caller owns scaling, epilogue and authenticated provenance.
pub fn append_dot(c:&mut Circuit,lhs:&[WordWires],rhs:&[WordWires]) -> Result<WordWires,Error> {
    if lhs.len()!=rhs.len() || !(1..=MAX_K).contains(&lhs.len()) { return Err(Error::Shape); }
    let mut products=Vec::with_capacity(lhs.len()); let mut hint=0i64;
    for (a,b) in lhs.iter().zip(rhs) {
        let (a,av)=append_integer(c,a)?; let (b,bv)=append_integer(c,b)?;
        products.push((product(c,a,b),B::one())); hint+=av*bv;
    }
    let sum=c.linear(products); append_round(c,sum,hint)
}

/// Compose an existing verifier-owned FP32 graph into this circuit by mapping
/// its complete raw-word/bit inputs. Constants retain the parent ONE/ZERO.
/// Every child helper/range query is copied; no numerical check is omitted.
pub fn append_graph(c:&mut Circuit,g:&Graph,inputs:&[WordWires]) -> Result<Vec<WordWires>,Error> {
    if inputs.len()!=g.input_len {return Err(Error::Shape);}
    let values=inputs.iter().map(|w|raw(c,w)).collect::<Result<Vec<_>,_>>()?;
    let child=g.compile_with_lowering(&values,Fp32Lowering::SharedDecodeV1)?;
    let mut map=vec![usize::MAX;child.circuit.witness.len()]; map[0]=0;map[1]=1;
    for (old,new) in child.input_words.iter().zip(inputs) {
        map[old.raw]=new.raw;
        for (old,new) in old.bits.iter().zip(new.bits) {map[*old]=new;}
    }
    for (i,v) in child.circuit.witness.iter().copied().enumerate().skip(2) {
        if map[i]==usize::MAX {map[i]=c.alloc(v);}
    }
    c.append_mapped(&child.circuit,&map);
    Ok(child.output_words.iter().map(|w|WordWires{raw:map[w.raw],bits:w.bits.map(|i|map[i])}).collect())
}

#[derive(Clone,Debug)]
pub struct QuantizedTile {pub scale:WordWires,pub values:Vec<WordWires>}

/// Current-amax online quantization for one valid partial tile/block. Inputs
/// are the caller's compute-view words. Padding is absent, not a free witness.
/// Division and subsequent FP32 arithmetic follow the profile's explicit FTZ.
pub fn quantize_tile(c:&mut Circuit,inputs:&[WordWires])->Result<QuantizedTile,Error>{
    if inputs.is_empty() || inputs.len()>MAX_QUANT_WORDS {return Err(Error::Shape);}
    let g=quantization_graph(inputs.len())?;let mut output=append_graph(c,&g,inputs)?.into_iter();
    Ok(QuantizedTile{scale:output.next().ok_or(Error::Shape)?,values:output.collect()})
}
/// Same verifier-owned relation for bounded numerical evaluation/cost planning.
pub fn quantization_graph(count:usize)->Result<Graph,Error>{
    if count==0 || count>MAX_QUANT_WORDS{return Err(Error::Shape);}
    let mut g=Graph::new(count); let zero=g.constant(0); let one=g.constant(1f32.to_bits());
    let bound=g.constant(448f32.to_bits()); let minimum=g.constant(0x0080_0000);
    let mut amax=zero;
    for i in 0..count{
        let x=i; let negative=g.less(x,zero); let minus=g.native_unary(NativeUnary::Negate,x);
        let abs=g.select(negative,minus,x); let larger=g.less(amax,abs);amax=g.select(larger,abs,amax);
    }
    let scale=g.operation(Op::Div,amax,Some(bound),None);let scale=g.flush(scale);
    let below=g.less(scale,minimum);let scale=g.select(below,minimum,scale);
    let empty=g.eq_bits(amax,zero);let scale=g.select(empty,one,scale);
    let mut outputs=vec![scale];
    for i in 0..count{
        let normalized=g.operation(Op::Div,i,Some(scale),None);let normalized=g.flush(normalized);
        outputs.push(g.fp8_cast(normalized,Fp8Format::E4M3Fn));
    }
    g.outputs=outputs;Ok(g)
}

#[derive(Clone,Debug)]
pub struct CompiledDot {pub circuit:Circuit,pub lhs:Vec<WordWires>,pub rhs:Vec<WordWires>,pub output:WordWires}
impl CompiledDot {
    pub fn ports(&self)->Vec<Wire>{self.lhs.iter().chain(&self.rhs).map(|w|w.raw).chain([self.output.raw]).collect()}
    pub fn groups(&self)->Vec<(String,Vec<Wire>)>{vec![("exact-e4-dot-public-io".into(),self.ports())]}
}
pub fn compile_dot(lhs:&[u32],rhs:&[u32])->Result<CompiledDot,Error>{
    if lhs.len()!=rhs.len() || !(1..=MAX_K).contains(&lhs.len()){return Err(Error::Shape);}
    let mut circuit=Circuit::new();
    let a=lhs.iter().map(|&v|allocate_word(&mut circuit,v)).collect::<Result<Vec<_>,_>>()?;
    let b=rhs.iter().map(|&v|allocate_word(&mut circuit,v)).collect::<Result<Vec<_>,_>>()?;
    let output=append_dot(&mut circuit,&a,&b)?;
    Ok(CompiledDot{circuit,lhs:a,rhs:b,output})
}

/// Explicit disclosed-word fixture relation for registration bridge pilots.
/// Equality to the expected external binding is part of the approved Program,
/// not just checked against an unauthenticated producer receipt.
pub fn compile_public_dot(lhs:&[u32],rhs:&[u32],output:u32)->Result<CompiledDot,Error>{
    let mut c=compile_dot(lhs,rhs)?;
    let words=lhs.iter().chain(rhs).copied().chain([output]).collect::<Vec<_>>();
    for (w,v) in c.ports().into_iter().zip(words){c.circuit.assert_zero(vec![(w,B::one()),(0,-B::from(v))]);}
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(x:f32)->u32{x.to_bits()}
    #[test]fn all_finite_codes_bridge_and_nonmembers_refused(){
        for code in 0..=255u8{
            if code&127==127{continue;}
            let x=fp8::decode_bits(Fp8Format::E4M3Fn,code).unwrap();
            let c=compile_dot(&[x],&[f(1.)]).unwrap();c.circuit.check().unwrap();
            assert_eq!(raw(&c.circuit,&c.output).unwrap(),if x&0x7fff_ffff==0{0}else{x});
        }
        for x in [f(0.3),f(480.),f(57344.),f32::INFINITY.to_bits(),f32::NAN.to_bits()]{assert!(compile_dot(&[x],&[f(1.)]).is_err());}
    }
    #[test]fn midpoint_cancellation_maximum_and_fixed_public_shape(){
        let a=[f(256.),f(1.),f(2f32.powi(-8)),f(2f32.powi(-8))];
        let b=[f(1.),f(1.),f(2f32.powi(-8)),f(2f32.powi(-8))];
        let c=compile_dot(&a,&b).unwrap();c.circuit.check().unwrap();
        assert_eq!(raw(&c.circuit,&c.output).unwrap(),f(257.)+1);
        let z=compile_dot(&[f(-448.),f(448.),0,0],&[f(448.),f(448.),0,0]).unwrap();
        z.circuit.check().unwrap();assert_eq!(raw(&z.circuit,&z.output).unwrap(),0);
        assert_eq!(c.circuit.program,z.circuit.program);
        let m=compile_dot(&vec![f(448.);128],&vec![f(-448.);128]).unwrap();m.circuit.check().unwrap();
        assert_eq!(raw(&m.circuit,&m.output).unwrap(),f(-25_690_112.));
        assert!(compile_dot(&[],&[]).is_err());assert!(compile_dot(&vec![0;129],&vec![0;129]).is_err());
    }
    #[test]fn every_witness_coordinate_is_constrained(){
        let c=compile_dot(&[f(448.),f(-2f32.powi(-9))],&[f(-448.),f(2f32.powi(-9))]).unwrap();
        c.circuit.check().unwrap();
        for i in 1..c.circuit.witness.len(){let mut bad=c.circuit.clone();bad.witness[i]+=B::one();assert!(bad.check().is_err(),"unbound wire {i}");}
    }
    #[test]fn public_output_equality_rejects_different_policy(){
        let a=[f(256.),f(1.),f(2f32.powi(-8)),f(2f32.powi(-8))];let b=[f(1.),f(1.),f(2f32.powi(-8)),f(2f32.powi(-8))];
        assert!(compile_public_dot(&a,&b,f(257.)).unwrap().circuit.check().is_err());
        compile_public_dot(&a,&b,f(257.)+1).unwrap().circuit.check().unwrap();
    }
    #[test]fn online_scale_zero_partial_tile_and_composition(){
        for values in [vec![0,(-0f32).to_bits()],vec![f(-2.),f(1.),f(0.5)]]{
            let mut c=Circuit::new();let words=values.iter().map(|&x|allocate_word(&mut c,x).unwrap()).collect::<Vec<_>>();
            let q=quantize_tile(&mut c,&words).unwrap();c.check().unwrap();
            let scale=raw(&c,&q.scale).unwrap();
            assert_eq!(scale,if values[0]&0x7fff_ffff==0{f(1.)}else{f(2./448.)});
            let result=append_dot(&mut c,&q.values,&q.values).unwrap();c.check().unwrap();
            assert!(raw(&c,&result).is_ok());
        }
    }
}
