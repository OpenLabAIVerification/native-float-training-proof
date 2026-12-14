//! Small fixed raw-integer DAG. The operation inventory is built by verifier
//! code, never deserialized from a prover request. All values live in witness
//! cells; no witness is used as a Program coefficient or topology selector.
use crate::goldilocks::Goldilocks as B;
use crate::private_training::{arithmetic::{Circuit, Wire}, tiny_transformer_layout::Shape};
use ark_ff::{Field, One, Zero};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub(super) enum Op {
    Const(u32), Add(usize,usize), Sub(usize,usize), Mul(usize,usize),
    Select(usize,usize,usize), Equal(usize,usize), Less(usize,usize,u8),
    Bit(usize,u8,u8), Octal(usize,u8), Range(usize,u8), Assert(usize,usize),
}
impl Op {
    fn dependencies(&self) -> Vec<usize> {
        match *self {
            Self::Const(_) => vec![],
            Self::Add(a,b)|Self::Sub(a,b)|Self::Mul(a,b)|Self::Equal(a,b)|Self::Less(a,b,_)|Self::Assert(a,b)=>vec![a,b],
            Self::Select(s,a,b)=>vec![s,a,b],
            Self::Bit(a,_,_)|Self::Octal(a,_)|Self::Range(a,_)=>vec![a],
        }
    }
    fn eval(&self, c:&[u32])->u32 {
        match *self {
            Self::Const(v)=>v, Self::Add(a,b)=>c[a].wrapping_add(c[b]),
            Self::Sub(a,b)=>c[a].wrapping_sub(c[b]), Self::Mul(a,b)=>c[a].wrapping_mul(c[b]),
            Self::Select(s,a,b)=>c[b].wrapping_add(c[s].wrapping_mul(c[a].wrapping_sub(c[b]))),
            Self::Equal(a,b)=>u32::from(c[a]==c[b]), Self::Less(a,b,_)=>u32::from(c[a]<c[b]),
            Self::Bit(a,i,_) => (c[a]>>i)&1,
            Self::Octal(a,i)=>(c[a]>>(6-3*i))&7,
            Self::Range(a,_)=>c[a], Self::Assert(_,_)=>1,
        }
    }
}
fn boolean(c:&mut Circuit,w:Wire) {
    c.assert_product(vec![(w,B::one())],vec![(w,B::one()),(0,-B::one())],vec![]);
}
fn bits(c:&mut Circuit,w:Wire,value:u32,width:u8)->Vec<Wire> {
    let out=(0..width).map(|i|{let b=c.alloc(B::from((value>>i)&1));boolean(c,b);b}).collect::<Vec<_>>();
    let mut terms=vec![(w,-B::one())];
    terms.extend(out.iter().enumerate().map(|(i,&b)|(b,B::from(1u64<<i))));c.assert_zero(terms);out
}
#[derive(Clone, Debug)]
pub(super) struct Dag {pub inputs:usize,pub ops:Vec<Op>,pub outputs:Vec<usize>}
impl Dag {
    pub fn new(inputs:usize)->Self {Self{inputs,ops:vec![],outputs:vec![]}}
    pub fn node(&mut self,op:Op)->usize {let n=self.inputs+self.ops.len();self.ops.push(op);n}
    pub fn constant(&mut self,v:u32)->usize {self.node(Op::Const(v))}
    pub fn add(&mut self,a:usize,b:usize)->usize {self.node(Op::Add(a,b))}
    pub fn sub(&mut self,a:usize,b:usize)->usize {self.node(Op::Sub(a,b))}
    pub fn mul(&mut self,a:usize,b:usize)->usize {self.node(Op::Mul(a,b))}
    pub fn eq(&mut self,a:usize,b:usize)->usize {self.node(Op::Equal(a,b))}
    pub fn less(&mut self,a:usize,b:usize,w:u8)->usize {self.node(Op::Less(a,b,w))}
    pub fn select(&mut self,s:usize,a:usize,b:usize)->usize {self.node(Op::Select(s,a,b))}
    pub fn range(&mut self,a:usize,w:u8)->usize {self.node(Op::Range(a,w))}
    pub fn assert(&mut self,a:usize,b:usize)->usize {self.node(Op::Assert(a,b))}
    pub fn not(&mut self,a:usize,one:usize)->usize {self.sub(one,a)}
    pub fn evaluate(&self,input:&[u32])->Result<Vec<u32>,String> {
        if input.len()!=self.inputs{return Err("private data fixed input geometry".into())}
        let mut c=input.to_vec();for op in &self.ops {let value=op.eval(&c);c.push(value)}Ok(c)
    }
    pub fn digest(&self)->String {
        let mut h=Sha256::new();h.update(b"deepseek-private-data-fixed-raw-dag-v1\0");
        h.update((self.inputs as u64).to_le_bytes());
        for op in &self.ops { // Debug prints public verifier-owned operations only.
            h.update(format!("{op:?}\n").as_bytes());
        }
        for &o in &self.outputs {h.update((o as u64).to_le_bytes());}
        h.finalize().iter().map(|b|format!("{b:02x}")).collect()
    }
    pub fn dependencies(&self,first:usize,end:usize)->Vec<usize> {
        self.ops[first-self.inputs..end-self.inputs].iter().flat_map(Op::dependencies)
            .filter(|&n|n<first).collect::<BTreeSet<_>>().into_iter().collect()
    }
    pub fn compile(&self,first:usize,end:usize,cells:&[u32])->Result<(Circuit,Vec<usize>),String> {
        if first<self.inputs||end<=first||end>self.inputs+self.ops.len()||cells.len()!=self.inputs+self.ops.len(){return Err("private data packet geometry".into())}
        let sources=self.dependencies(first,end);let mut c=Circuit::new();let mut map=BTreeMap::new();
        let mut ports=Vec::new();for &n in &sources {let w=c.alloc(B::from(cells[n]));map.insert(n,w);ports.push(w);}
        for n in first..end {
            let out=c.alloc(B::from(cells[n]));let op=&self.ops[n-self.inputs];
            let get=|i:&usize| *map.get(i).expect("fixed DAG prior source");
            match *op {
                Op::Const(v)=>c.assert_zero(vec![(out,B::one()),(0,-B::from(v))]),
                Op::Add(a,b)=>c.assert_zero(vec![(out,B::one()),(get(&a),-B::one()),(get(&b),-B::one())]),
                Op::Sub(a,b)=>c.assert_zero(vec![(out,B::one()),(get(&a),-B::one()),(get(&b),B::one())]),
                Op::Mul(a,b)=>c.assert_product(vec![(get(&a),B::one())],vec![(get(&b),B::one())],vec![(out,B::one())]),
                Op::Select(s,a,b)=>{
                    boolean(&mut c,get(&s));
                    c.assert_product(vec![(get(&s),B::one())],vec![(get(&a),B::one()),(get(&b),-B::one())],vec![(out,B::one()),(get(&b),-B::one())]);
                }
                Op::Equal(a,b)=>{
                    let difference=B::from(cells[a])-B::from(cells[b]);
                    let inv=c.alloc(difference.inverse().unwrap_or_else(B::zero));
                    c.assert_product(vec![(get(&a),B::one()),(get(&b),-B::one())],vec![(out,B::one())],vec![]);
                    c.assert_product(vec![(get(&a),B::one()),(get(&b),-B::one())],vec![(inv,B::one())],vec![(0,B::one()),(out,-B::one())]);
                }
                Op::Less(a,b,width)=>{
                    let v=(1u32<<width).wrapping_add(cells[a]).wrapping_sub(cells[b]);
                    let w=c.alloc(B::from(v));
                    c.assert_zero(vec![(w,B::one()),(get(&a),-B::one()),(get(&b),B::one()),(0,-B::from(1u32<<width))]);
                    let bs=bits(&mut c,w,v,width+1);
                    c.assert_zero(vec![(out,B::one()),(bs[width as usize],B::one()),(0,-B::one())]);
                }
                Op::Bit(a,bit,width)=>{
                    let bs=bits(&mut c,get(&a),cells[a],width);
                    c.assert_zero(vec![(out,B::one()),(bs[bit as usize],-B::one())]);
                }
                Op::Octal(a,lane)=>{
                    let bs=bits(&mut c,get(&a),cells[a],8);let shift=6-3*lane;
                    let mut terms=vec![(out,-B::one())];
                    for i in shift..(shift+3).min(8) {terms.push((bs[i as usize],B::from(1u32<<(i-shift))));}c.assert_zero(terms);
                }
                Op::Range(a,width)=>{
                    bits(&mut c,get(&a),cells[a],width);
                    c.assert_zero(vec![(out,B::one()),(get(&a),-B::one())]);
                }
                Op::Assert(a,b)=>{
                    c.assert_zero(vec![(get(&a),B::one()),(get(&b),-B::one())]);
                    c.assert_zero(vec![(out,B::one()),(0,-B::one())]);
                }
            }
            map.insert(n,out);ports.push(out);
        }
        Ok((c,ports))
    }
    pub fn estimated(&self,first:usize,end:usize)->Shape {
        // A raw operation uses <=128 wires/linear gates and <=64 products;
        // input aliases allocate at most one wire per external dependency.
        Shape{wires:2+self.dependencies(first,end).len()+128*(end-first),linear:1+128*(end-first),mul:64*(end-first),bytes:0}
    }
}
