//! Bounded coordinator framing. Root lists in individual frames are parser
//! geometry hints ONLY. `coordinator::verify` reconstructs authority from the
//! external expected statement, exact schedule and original source roots.
use super::{Event, Proof, Statement};
use crate::{
    adamw_native_private_pcs::{self as pcs, Root},
    private_training::deepseek_trace_binding::{self as common, views},
};
use serde_json::{Value, json};
pub const MAX_BYTES: usize = 512 << 20;
fn put(out: &mut Vec<u8>, data: &[u8]) -> Result<(), String> {
    out.extend((data.len() as u64).to_le_bytes());
    out.extend(data);
    if out.len() > MAX_BYTES {
        return Err("coordinator artifact byte cap".into());
    }
    Ok(())
}
fn roots(v: &Value) -> Result<Vec<Root>, String> {
    let v = v.as_array().ok_or("frame roots")?;
    if v.is_empty() || v.len() > pcs::MAX_ROOTS {
        return Err("frame root count".into());
    }
    v.iter().map(common::parse_root).collect()
}
fn leaf(v: &mut views::Verifier) -> Result<Root, String> {
    let path = v.path(v.next)?;
    let root = v.roots[*path.last().ok_or("empty view path")?]
        .clone()
        .ok_or("unexpanded view leaf")?;
    v.next += 1;
    Ok(root)
}
pub fn to_bytes(s: &Statement, p: &Proof) -> Result<Vec<u8>, String> {
    super::verify(s, p)?;
    let schedule = s.schedule()?;
    let ctx = s.context(&p.scratch)?;
    let mut pools = s
        .originals
        .iter()
        .map(|o| o.root.clone())
        .chain(p.scratch.iter().cloned())
        .zip(&schedule.consumers)
        .enumerate()
        .map(|(i, (r, &n))| {
            if n == 0 {
                Ok(None)
            } else {
                views::Verifier::new(&ctx, i, r, n).map(Some)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = b"DCGRPF01".to_vec();
    put(
        &mut out,
        &common::canonical(&json!(
            p.scratch.iter().map(common::root_json).collect::<Vec<_>>()
        ))?,
    )?;
    out.extend((p.events.len() as u32).to_le_bytes());
    for e in &p.events {
        let (meta, arithmetic, native) = match e {
            Event::View { pool, expansion } => {
                let v = pools
                    .get_mut(*pool)
                    .and_then(Option::as_mut)
                    .ok_or("view pool")?;
                let parent = v
                    .roots
                    .get(expansion.node)
                    .and_then(Option::as_ref)
                    .ok_or("view parent")?;
                let mut r = vec![parent.clone()];
                r.extend(expansion.children.clone());
                let b = pcs::multiproof::to_bytes(&r, &expansion.proof)
                    .map_err(|_| "view proof encoding")?;
                v.expand(expansion)?;
                (
                    json!({"kind":"view","pool":pool,"node":expansion.node,"children":expansion.children.iter().map(common::root_json).collect::<Vec<_>>(),"roots":r.iter().map(common::root_json).collect::<Vec<_>>()}),
                    Vec::new(),
                    b,
                )
            }
            Event::Anchor { batch, proof } => {
                let mut r = Vec::new();
                for &pool in &schedule.anchor_batches[*batch].pools {
                    r.push(leaf(pools[pool].as_mut().ok_or("anchor pool")?)?);
                }
                let b =
                    pcs::multiproof::to_bytes(&r, proof).map_err(|_| "anchor proof encoding")?;
                (
                    json!({"kind":"anchor","batch":batch,"roots":r.iter().map(common::root_json).collect::<Vec<_>>()}),
                    Vec::new(),
                    b,
                )
            }
            Event::Arithmetic {
                part,
                local,
                proof,
                join,
            } => {
                let mut r = Vec::new();
                for &pool in &schedule.arithmetic_pools[*part] {
                    r.push(leaf(pools[pool].as_mut().ok_or("arithmetic pool")?)?);
                }
                r.push(local.clone());
                let b =
                    pcs::multiproof::to_bytes(&r, join).map_err(|_| "arithmetic join encoding")?;
                (
                    json!({"kind":"arithmetic","part":part,"local":common::root_json(local),"roots":r.iter().map(common::root_json).collect::<Vec<_>>()}),
                    common::options()
                        .encode_argument(proof)
                        .map_err(|_| "arithmetic encoding")?,
                    b,
                )
            }
        };
        put(&mut out, &common::canonical(&meta)?)?;
        put(&mut out, &arithmetic)?;
        put(&mut out, &native)?;
    }
    Ok(out)
}
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or("truncated coordinator frame")?;
        let b = &self.b[self.at..end];
        self.at = end;
        Ok(b)
    }
    fn part(&mut self, max: usize) -> Result<&'a [u8], String> {
        let n = usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| "frame size")?;
        if n > max {
            return Err("coordinator frame bound".into());
        }
        self.take(n)
    }
}
pub fn from_bytes(s: &Statement, bytes: &[u8]) -> Result<Proof, String> {
    s.validate()?;
    if bytes.len() > MAX_BYTES {
        return Err("coordinator artifact byte cap".into());
    }
    let mut r = Reader { b: bytes, at: 0 };
    if r.take(8)? != b"DCGRPF01" {
        return Err("coordinator magic".into());
    }
    let header: Value = serde_json::from_slice(r.part(65536)?).map_err(|_| "scratch root frame")?;
    let a = header.as_array().ok_or("scratch roots")?;
    if a.len() != s.graph.nodes.len().div_ceil(super::ROW) {
        return Err("scratch root inventory".into());
    }
    let scratch = a
        .iter()
        .map(common::parse_root)
        .collect::<Result<Vec<_>, _>>()?;
    let count = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
    if count > 65536 {
        return Err("event frame count".into());
    }
    let mut events = Vec::new();
    for _ in 0..count {
        let meta: Value = serde_json::from_slice(r.part(65536)?).map_err(|_| "event metadata")?;
        let a = r.part(MAX_BYTES)?;
        let n = r.part(MAX_BYTES)?;
        let native_roots = roots(&meta["roots"])?;
        let native =
            pcs::multiproof::from_bytes(&native_roots, n).map_err(|_| "native frame decoding")?;
        events.push(match meta["kind"].as_str() {
            Some("view") => {
                if !a.is_empty() {
                    return Err("unexpected view arithmetic".into());
                }
                Event::View {
                    pool: common::number(&meta["pool"])?,
                    expansion: views::Expansion {
                        node: common::number(&meta["node"])?,
                        children: roots(&meta["children"])?,
                        proof: native,
                    },
                }
            }
            Some("anchor") => {
                if !a.is_empty() {
                    return Err("unexpected anchor arithmetic".into());
                }
                Event::Anchor {
                    batch: common::number(&meta["batch"])?,
                    proof: native,
                }
            }
            Some("arithmetic") => Event::Arithmetic {
                part: common::number(&meta["part"])?,
                local: common::parse_root(&meta["local"])?,
                proof: common::options()
                    .decode_argument(a)
                    .map_err(|_| "arithmetic frame decoding")?,
                join: native,
            },
            _ => return Err("event frame kind".into()),
        });
    }
    if r.at != bytes.len() {
        return Err("coordinator artifact EOF".into());
    }
    Ok(Proof { scratch, events })
}
