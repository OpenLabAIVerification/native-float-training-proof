//! One-frame-at-a-time IO. Proof metadata roots are parser hints; the verifier
//! independently derives and compares the actual root list for every frame.
use super::{
    streaming::{self, Requirement},
    *,
};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
pub trait Sink {
    fn begin(&mut self, scratch: &[Root]) -> Result<(), String>;
    fn emit(&mut self, event: Event) -> Result<(), String>;
}
fn same_roots(a: &[Root], b: &[Root]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.variables == y.variables
                && x.commitment.root == y.commitment.root
                && x.commitment.hide == y.commitment.hide
        })
}
fn metadata(event: &Event, roots: &[Root]) -> Value {
    match event {
        Event::View { pool, expansion } => {
            json!({"kind":"view","pool":pool,"node":expansion.node,"children":expansion.children.iter().map(root_json).collect::<Vec<_>>(),"roots":roots.iter().map(root_json).collect::<Vec<_>>()})
        }
        Event::Anchor { batch, .. } => {
            json!({"kind":"anchor","batch":batch,"roots":roots.iter().map(root_json).collect::<Vec<_>>()})
        }
        Event::Arithmetic { part, local, .. } => {
            json!({"kind":"arithmetic","part":part,"local":root_json(local),"roots":roots.iter().map(root_json).collect::<Vec<_>>()} )
        }
    }
}
fn roots(v: &Value) -> Result<Vec<Root>, String> {
    let a = v.as_array().ok_or("stream root array")?;
    if a.is_empty() || a.len() > pcs::MAX_ROOTS {
        return Err("stream root count".into());
    }
    a.iter().map(super::super::parse_root).collect()
}
fn frame_limits(v: &mut streaming::Verifier<'_>) -> Result<(usize, usize, usize), String> {
    match v.requirement()? {
        Requirement::View { pool, node } => {
            let n = v.view_fanout(pool, node)? + 1;
            Ok((0, streaming::joint_bound(n)?, n))
        }
        Requirement::Anchor { batch } => {
            let n = v.anchor_roots(batch)?;
            Ok((0, streaming::joint_bound(n)?, n))
        }
        Requirement::Arithmetic { part } => {
            let n = v.arithmetic_roots(part)?;
            Ok((
                v.preflight.arithmetic_bounds[part],
                streaming::joint_bound(n)?,
                n,
            ))
        }
        Requirement::Done => Err("extra stream frame".into()),
    }
}
pub struct Writer<'a, W: Write> {
    statement: &'a Statement,
    output: W,
    verifier: Option<streaming::Verifier<'a>>,
    hash: Sha256,
    bytes: u64,
    bound: u64,
    failed: bool,
}
impl<'a, W: Write> Writer<'a, W> {
    pub fn new(s: &'a Statement, output: W) -> Result<Self, String> {
        s.schedule()?;
        if s.streaming.is_none() {
            return Err("streaming statement required".into());
        }
        Ok(Self {
            statement: s,
            output,
            verifier: None,
            hash: Sha256::new(),
            bytes: 0,
            bound: 0,
            failed: false,
        })
    }
    fn write(&mut self, b: &[u8]) -> Result<(), String> {
        self.bytes = self
            .bytes
            .checked_add(b.len() as u64)
            .filter(|&n| n <= self.bound)
            .ok_or("stream byte budget")?;
        self.output.write_all(b).map_err(|e| e.to_string())?;
        self.hash.update(b);
        Ok(())
    }
    fn part(&mut self, b: &[u8]) -> Result<(), String> {
        self.write(&(b.len() as u64).to_le_bytes())?;
        self.write(b)
    }
    /// Optional local observer; stage names expose no witness values and are
    /// not serialized. Verification, framing and poison behavior are unchanged.
    pub fn emit_observed(&mut self, event: Event, observer: &mut impl FnMut(&'static str)) -> Result<(), String> {
        if self.failed {
            return Err("poisoned streamed writer".into());
        }
        self.failed = true;
        let v = self.verifier.as_mut().ok_or("stream header first")?;
        let (a_bound, n_bound, _) = frame_limits(v)?;
        observer("writer-self-check");
        let roots = v.consume(&event)?;
        observer("writer-serialization");
        let meta = canonical(&metadata(&event, &roots))?;
        let (a, n) = match &event {
            Event::View { expansion, .. } => (
                Vec::new(),
                pcs::multiproof::to_bytes(&roots, &expansion.proof)
                    .map_err(|_| "view frame encode")?,
            ),
            Event::Anchor { proof, .. } => (
                Vec::new(),
                pcs::multiproof::to_bytes(&roots, proof).map_err(|_| "anchor frame encode")?,
            ),
            Event::Arithmetic { proof, join, .. } => (
                options()
                    .encode_argument(proof)
                    .map_err(|_| "arithmetic frame encode")?,
                pcs::multiproof::to_bytes(&roots, join)
                    .map_err(|_| "arithmetic join frame encode")?,
            ),
        };
        if meta.len() > 65536 || a.len() > a_bound || n.len() > n_bound {
            return Err("actual frame exceeds approved public bound".into());
        }
        observer("writer-write");
        self.part(&meta)?;
        self.part(&a)?;
        self.part(&n)?;
        self.failed = false;
        observer("writer-return");
        Ok(())
    }
    pub fn finish(mut self) -> Result<(W, Value), String> {
        if self.failed {
            return Err("poisoned streamed writer".into());
        }
        let mut receipt = self
            .verifier
            .take()
            .ok_or("missing stream header")?
            .finish()?;
        self.output.flush().map_err(|e| e.to_string())?;
        receipt["proof_bytes"] = json!(self.bytes);
        receipt["proof_sha256"] = json!(
            self.hash
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        receipt["streamed_events_verified"] = json!(true);
        Ok((self.output, receipt))
    }
}
impl<W: Write> Sink for Writer<'_, W> {
    fn begin(&mut self, scratch: &[Root]) -> Result<(), String> {
        if self.failed {
            return Err("poisoned streamed writer".into());
        }
        self.failed = true;
        if self.verifier.is_some() {
            return Err("duplicate stream header".into());
        }
        let v = streaming::Verifier::new(self.statement, scratch)?;
        self.bound = v.preflight.total_bound;
        let header = canonical(
            &json!({"schema":"deepseek-approved-graph-stream-v1","statement_sha256":sha(&canonical(&self.statement.public_json()?)?),"scratch":scratch.iter().map(root_json).collect::<Vec<_>>(),"events":v.preflight.events,"total_bound":v.preflight.total_bound}),
        )?;
        if header.len() > 65536 {
            return Err("stream header cap".into());
        }
        self.write(b"DGSTRM01")?;
        self.part(&header)?;
        self.verifier = Some(v);
        self.failed = false;
        Ok(())
    }
    fn emit(&mut self, event: Event) -> Result<(), String> {
        self.emit_observed(event, &mut |_| {})
    }
}
struct Reader<R: Read> {
    input: R,
    hash: Sha256,
    bytes: u64,
    bound: u64,
}
impl<R: Read> Reader<R> {
    fn read(&mut self, n: usize) -> Result<Vec<u8>, String> {
        self.bytes = self
            .bytes
            .checked_add(n as u64)
            .filter(|&n| n <= self.bound)
            .ok_or("stream aggregate byte bound")?;
        let mut out = vec![0; n];
        self.input
            .read_exact(&mut out)
            .map_err(|_| "truncated proof stream")?;
        self.hash.update(&out);
        Ok(out)
    }
    fn part(&mut self, max: usize) -> Result<Vec<u8>, String> {
        let n = usize::try_from(u64::from_le_bytes(self.read(8)?.try_into().unwrap()))
            .map_err(|_| "stream frame size")?;
        if n > max {
            return Err("stream per-frame bound before allocation".into());
        }
        self.read(n)
    }
}
pub fn verify_reader<R: Read>(s: &Statement, input: R) -> Result<Value, String> {
    let schedule = s.schedule()?;
    let limits = s.streaming.as_ref().ok_or("streaming statement required")?;
    let pre = streaming::admit(s, &schedule, limits)?;
    let mut r = Reader {
        input,
        hash: Sha256::new(),
        bytes: 0,
        bound: pre.total_bound,
    };
    if r.read(8)? != b"DGSTRM01" {
        return Err("stream magic".into());
    }
    let h: Value = serde_json::from_slice(&r.part(65536)?).map_err(|_| "stream header JSON")?;
    if h["schema"] != "deepseek-approved-graph-stream-v1"
        || h["statement_sha256"] != sha(&canonical(&s.public_json()?)?)
        || h["events"] != json!(pre.events)
        || h["total_bound"] != json!(pre.total_bound)
    {
        return Err("external stream statement/inventory".into());
    }
    let scratch = h["scratch"]
        .as_array()
        .ok_or("scratch roots")?
        .iter()
        .map(super::super::parse_root)
        .collect::<Result<Vec<_>, _>>()?;
    let mut v = streaming::Verifier::new(s, &scratch)?;
    for _ in 0..pre.events {
        let (a_bound, n_bound, nroots) = frame_limits(&mut v)?;
        let meta: Value =
            serde_json::from_slice(&r.part(65536)?).map_err(|_| "stream event JSON")?;
        let hints = roots(&meta["roots"])?;
        if hints.len() != nroots {
            return Err("stream root arity".into());
        }
        let a = r.part(a_bound)?;
        let n = r.part(n_bound)?;
        let p = pcs::multiproof::from_bytes(&hints, &n).map_err(|_| "native stream decode")?;
        let event = match meta["kind"].as_str() {
            Some("view") => {
                if !a.is_empty() {
                    return Err("view arithmetic bytes".into());
                }
                Event::View {
                    pool: super::super::number(&meta["pool"])?,
                    expansion: Expansion {
                        node: super::super::number(&meta["node"])?,
                        children: roots(&meta["children"])?,
                        proof: p,
                    },
                }
            }
            Some("anchor") => {
                if !a.is_empty() {
                    return Err("anchor arithmetic bytes".into());
                }
                Event::Anchor {
                    batch: super::super::number(&meta["batch"])?,
                    proof: p,
                }
            }
            Some("arithmetic") => Event::Arithmetic {
                part: super::super::number(&meta["part"])?,
                local: super::super::parse_root(&meta["local"])?,
                proof: options()
                    .decode_argument(&a)
                    .map_err(|_| "arithmetic stream decode")?,
                join: p,
            },
            _ => return Err("stream event kind".into()),
        };
        let actual = v.consume(&event)?;
        if !same_roots(&actual, &hints) || metadata(&event, &actual) != meta {
            return Err("noncanonical stream root/event metadata".into());
        }
    }
    let mut trailing = [0];
    if r.input.read(&mut trailing).map_err(|_| "stream EOF read")? != 0 {
        return Err("trailing proof stream data".into());
    }
    let mut receipt = v.finish()?;
    receipt["proof_bytes"] = json!(r.bytes);
    receipt["proof_sha256"] = json!(
        r.hash
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    receipt["actual_stream_bytes_verified"] = json!(true);
    Ok(receipt)
}
