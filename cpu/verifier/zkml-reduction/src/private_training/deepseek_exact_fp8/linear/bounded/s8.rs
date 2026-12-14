//! Separately named sequence8 NUMERICAL evaluator and public cost census.
//! No S8 proof Program, production packet admission or full-step acceptance is
//! provided here. The original S4 policy/Programs/contexts remain unchanged.
use super::{Cost,Error};
pub const PROFILE_ID:&str="deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2";
pub const COMPONENT:&str="online-e4-projection-s8-numerical-v1";
pub const POLICY:&[u8]=b"deepseek-cpu-s8-numerical-census-v1;M8;NK8x8-or16x8-or8x16;same-online-E4-exact-dot-and-scaling-math-as-projection-v1;FP32-moment-profile;numerical-evaluation-and-structural-cost-only;no-S8-proof-admission\0";
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Shape{pub m:usize,pub n:usize,pub k:usize}
impl Shape{
    pub fn validate(self)->Result<(),Error>{
        if self.m!=8 || !matches!((self.n,self.k),(8,8)|(16,8)|(8,16)){return Err(Error::Shape);}Ok(())
    }
    fn dimensions(self)->super::super::Shape{super::super::Shape{m:self.m,n:self.n,k:self.k}}
}
pub fn census(s:Shape)->Result<Cost,Error>{s.validate()?;super::census_dimensions(s.dimensions())}
pub fn evaluate(s:Shape,x:&[u32],w:&[u32],d:&[u32])->Result<Vec<u32>,Error>{
    s.validate()?;super::evaluate_dimensions(s.dimensions(),x,w,d)
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn s8_numerical_shapes_and_costs_do_not_admit_proofs(){
        for(n,k)in[(8,8),(16,8),(8,16)]{
            let s=Shape{m:8,n,k};let c=census(s).unwrap();assert!(!c.single_packet_admitted());
            let output=evaluate(s,&vec![0;8*k],&vec![0;n*k],&vec![0;8*n]).unwrap();
            assert_eq!(output.len(),8*n+8*k+n*k);assert!(output.iter().all(|&w|w==0));
            let old=super::super::super::Shape{m:4,n,k};assert!(c.wires>super::super::census(old).unwrap().wires);
        }
    }
    #[test]fn s8_and_s4_mislabels_and_bad_shapes_refused(){
        let old=super::super::super::Shape{m:8,n:8,k:8};
        assert!(old.validate().is_err());assert!(super::super::census(old).is_err());
        assert!(super::super::evaluate(old,&vec![0;64],&vec![0;64],&vec![0;64]).is_err());
        for s in [Shape{m:4,n:8,k:8},Shape{m:8,n:16,k:16},Shape{m:usize::MAX,n:8,k:8}]{assert!(census(s).is_err());}
        assert!(evaluate(Shape{m:8,n:8,k:8},&[],&vec![0;64],&vec![0;64]).is_err());
    }
}
