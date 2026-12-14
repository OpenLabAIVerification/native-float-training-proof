//! CPU-only, bounded E4M3FN exact-dot service used by JAX pure callbacks.
//! This executable computes witnesses; it does not verify training proofs.
#[path = "tiny_transformer_ozaki_linear_pilot/rounding.rs"]
#[allow(dead_code)]
mod rounding;
use ark_ff::PrimeField;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use zkml_proto::{goldilocks::Goldilocks as B, matmul::Matrix, ozaki_grad};
const P: i128 = 18_446_744_069_414_584_321;
fn units(code: u8) -> Result<i128, String> {
    let e = (code >> 3) & 15;
    let m = code & 7;
    if e == 15 && m == 7 { return Err("nonfinite E4M3FN code".into()); }
    let a = if e == 0 { i128::from(m) } else { i128::from(8 + m) << (e - 1) };
    Ok(if code & 128 != 0 { -a } else { a })
}
fn dim(v: &Value, key: &str) -> Result<usize, String> {
    let n = v[key].as_u64().ok_or_else(|| format!("missing dimension {key}"))? as usize;
    if n == 0 || n > 128 { return Err(format!("dimension {key} outside 1..128")); }
    Ok(n)
}
fn codes(v: &Value, key: &str, len: usize) -> Result<Vec<i128>, String> {
    let a = v[key].as_array().ok_or_else(|| format!("missing codes {key}"))?;
    if a.len() != len { return Err(format!("wrong code length {key}")); }
    a.iter().map(|x| units(x.as_u64().and_then(|c| u8::try_from(c).ok()).ok_or("invalid code")?)).collect()
}
fn run(v: &Value) -> Result<Value, String> {
    let (m,k,n) = (dim(v,"m")?,dim(v,"k")?,dim(v,"n")?);
    let a = codes(v,"a_codes",m*k)?;
    let b = codes(v,"b_codes",k*n)?;
    let (pm,pk,pn) = (m.next_power_of_two(),k.next_power_of_two(),n.next_power_of_two());
    let lift = |x: i128| if x < 0 { -B::from((-x) as u64) } else { B::from(x as u64) };
    let mut ap = vec![B::from(0);pm*pk];
    let mut bp = vec![B::from(0);pk*pn];
    for i in 0..m { for t in 0..k { ap[i*pk+t]=lift(a[i*k+t]); } }
    for t in 0..k { for j in 0..n { bp[t*pn+j]=lift(b[t*n+j]); } }
    let am = Matrix::new(ap,pm.trailing_zeros() as usize,pk.trailing_zeros() as usize);
    let bm = Matrix::new(bp,pk.trailing_zeros() as usize,pn.trailing_zeros() as usize);
    let (out,stats) = ozaki_grad::ozaki_grad_gemm_scaled(&am,Some(0),&bm,Some(0));
    if stats.a_off_grid || stats.b_off_grid || stats.limb_gemms != stats.l_a*stats.l_b {
        return Err("Ozaki integer route refused".into());
    }
    let mut exact = Vec::with_capacity(m*n);
    let mut raw = Vec::with_capacity(m*n);
    for i in 0..m { for j in 0..n {
        let oracle: i128 = (0..k).map(|t| a[i*k+t]*b[t*n+j]).sum();
        if oracle.abs() >= P/2 { return Err("signed field wrap".into()); }
        let r = i128::from(out.evals[i*pn+j].into_bigint().as_ref()[0]);
        let centered = if r > P/2 { r-P } else { r };
        if centered != oracle { return Err("Ozaki result differs from exact integer oracle".into()); }
        exact.push(centered.to_string());
        raw.push(rounding::dyadic_to_fp32(centered,18)?);
    } }
    Ok(json!({"exact":exact,"raw_words":raw,"limb_gemms":stats.limb_gemms,"backend":"ozaki-i-int8-cpu"}))
}
fn main() {
    if cfg!(any(feature="cuda",feature="cuda_kernels")) { eprintln!("CPU-only service"); std::process::exit(2); }
    for line in io::stdin().lock().lines() {
        let result = line.map_err(|e|e.to_string()).and_then(|line| {
            if line.len() > 1<<20 { return Err("oversized request".into()); }
            let v: Value=serde_json::from_str(&line).map_err(|e|e.to_string())?;
            run(&v)
        });
        let response=match result { Ok(v)=>v,Err(e)=>json!({"error":e}) };
        println!("{response}");
        if io::stdout().flush().is_err() { break; }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn codebook_and_unsafe_domains() {
        assert_eq!(units(0).unwrap(),0); assert_eq!(units(128).unwrap(),0);
        assert_eq!(units(126).unwrap(),229376); assert_eq!(units(254).unwrap(),-229376);
        assert!(units(127).is_err()); assert!(units(255).is_err());
        assert!(run(&json!({"m":0,"k":1,"n":1})).is_err());
    }
    #[test] fn genuine_cpu_partial_shape_and_cancellation() {
        let out=run(&json!({"m":1,"k":3,"n":1,"a_codes":[126,1,254],"b_codes":[126,1,126]})).unwrap();
        assert_eq!(out["exact"][0],"1");
        assert_eq!(out["raw_words"][0],rounding::dyadic_to_fp32(1,18).unwrap());
    }
}
