//! Bounded arithmetic packets bound to ORIGINAL registered state/trace roots.
//! External expected records/layouts are authority. A local scratch view is
//! accepted only with a zero-claim native equality proof against those roots.
use super::{
    arithmetic::Circuit,
    deepseek_exact_fp8 as exact,
    fp32_graph::{Fp32Lowering, Graph},
    tiny_transformer_package::{
        self as package,
        codec::{ArgumentPacket, ProofCodec, ProofOptions},
    },
};
use crate::{
    adamw_logup_gkr::MaskProfile,
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_weights},
    hash_pcs::LigeroCommitment,
    transcript::Transcript,
};
use ark_ff::Zero;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
pub mod coordinator;
pub mod planner;
pub mod projection;
pub mod views;
pub const PAGE_DATA: usize = (1 << 14) - 24;
pub const MAX_PAGES: usize = 24;
pub const MAX_PROOF_BYTES: usize = 512 << 20;
pub const PROFILE: &str = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2";
pub const CAST: &str = "master-bf16-cast-v1";
pub const DOT: &str = "trace-exact-e4-dot-v1";
pub fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
pub fn canonical(v: &Value) -> Result<Vec<u8>, String> {
    fn ordered(v: &Value) -> Result<Value, String> {
        Ok(match v {
            Value::Object(o) => {
                let b: BTreeMap<_, _> = o.iter().collect();
                let mut out = serde_json::Map::new();
                for (k, v) in b {
                    out.insert(k.clone(), ordered(v)?);
                }
                Value::Object(out)
            }
            Value::Array(a) => Value::Array(a.iter().map(ordered).collect::<Result<Vec<_>, _>>()?),
            Value::Number(n) if !n.is_i64() && !n.is_u64() => {
                return Err("canonical integer metadata".into());
            }
            _ => v.clone(),
        })
    }
    serde_json::to_vec(&ordered(v)?).map_err(|_| "canonical JSON".into())
}
pub fn unhex(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("digest hex".into());
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| "digest hex")?;
    }
    Ok(out)
}
pub fn number(v: &Value) -> Result<usize, String> {
    usize::try_from(v.as_u64().ok_or("public unsigned integer")?)
        .map_err(|_| "public integer range".into())
}
pub fn root_json(r: &Root) -> Value {
    json!({"root":r.commitment.root.iter().map(|b|format!("{b:02x}")).collect::<String>(),"variables":r.variables,"hide":r.commitment.hide})
}
pub fn parse_root(v: &Value) -> Result<Root, String> {
    let r = Root {
        variables: number(&v["variables"])?,
        commitment: LigeroCommitment::with_hiding(
            unhex(v["root"].as_str().ok_or("root hex")?)?,
            v["hide"].as_bool().ok_or("hiding flag")?,
        ),
    };
    if r.variables != pcs::MIN_VARIABLES || !r.commitment.hide {
        return Err("minimum hiding original geometry".into());
    }
    pcs::geometry(&r).map_err(|_| "native geometry")?;
    Ok(r)
}
pub fn options() -> ProofOptions {
    ProofOptions::new(ProofCodec::Compact, MaskProfile::PackedV1)
        .with_fp32_lowering(Fp32Lowering::SharedDecodeV1)
        .with_lookup_profile(super::argument::LookupProfile::CommittedInverseV1)
        .with_native_opening_mode(pcs::OpeningMode::Multiproof)
}
#[derive(Clone, Debug)]
pub struct Entry {
    pub role: String,
    pub dtype: String,
    pub encoding: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub count: usize,
}
pub fn entries(layout: &Value) -> Result<(Vec<Entry>, usize), String> {
    if layout.as_object().map(|o| o.len()) != Some(4) {
        return Err("trace layout fields".into());
    }
    if layout["schema"] != "deepseek-intermediate-trace-layout-v1"
        || layout["profile_id"] != PROFILE
    {
        return Err("approved S8 trace layout schema".into());
    }
    unhex(layout["plan_sha256"].as_str().ok_or("plan digest")?)?;
    let array = layout["entries"].as_array().ok_or("trace entries")?;
    if array.is_empty() || array.len() > 65536 {
        return Err("trace entry cap".into());
    }
    let mut out = Vec::new();
    let mut offset = 0usize;
    let mut ids = BTreeSet::new();
    for e in array {
        let o = e.as_object().ok_or("trace entry")?;
        let keys = [
            "semantic_id",
            "primitive",
            "scope",
            "phase",
            "role",
            "dtype",
            "shape",
            "offset",
            "count",
            "encoding",
        ];
        if o.len() != keys.len() || !o.keys().all(|k| keys.contains(&k.as_str())) {
            return Err("trace entry fields".into());
        }
        for key in ["semantic_id", "primitive", "scope", "phase", "role"] {
            let s = e[key].as_str().ok_or("trace entry text")?;
            if s.is_empty() || s.len() > 2048 {
                return Err("trace text cap".into());
            }
        }
        if !ids.insert(e["semantic_id"].as_str().unwrap().to_owned()) {
            return Err("duplicate semantic ID".into());
        }
        let shape = e["shape"]
            .as_array()
            .ok_or("trace shape")?
            .iter()
            .map(number)
            .collect::<Result<Vec<_>, _>>()?;
        if shape.len() > 8 {
            return Err("trace rank".into());
        }
        let mut count = 1usize;
        for &d in &shape {
            count = count
                .checked_mul(d)
                .filter(|n| *n <= MAX_PAGES * PAGE_DATA)
                .ok_or("trace shape bound")?;
        }
        if number(&e["offset"])? != offset || number(&e["count"])? != count {
            return Err("trace gap/overlap/shape".into());
        }
        offset = offset
            .checked_add(count)
            .filter(|n| *n <= MAX_PAGES * PAGE_DATA)
            .ok_or("trace word cap")?;
        let dtype = e["dtype"].as_str().ok_or("trace dtype")?;
        let encoding = e["encoding"].as_str().ok_or("trace encoding")?;
        let expected = match dtype {
            "f32" | "i32" | "u32" => "raw-u32",
            "bf16" => "bf16-expanded-f32-u32",
            "bool" | "u8" => "raw-low-bits-u32",
            _ => return Err("trace dtype".into()),
        };
        if encoding != expected {
            return Err("trace typed encoding".into());
        }
        out.push(Entry {
            role: e["role"].as_str().unwrap().into(),
            dtype: dtype.into(),
            encoding: encoding.into(),
            shape,
            offset: number(&e["offset"])?,
            count,
        });
    }
    if offset == 0 {
        return Err("empty trace".into());
    }
    Ok((out, offset))
}
pub fn prefix(
    index: usize,
    offset: usize,
    count: usize,
    total: usize,
    header: &str,
    layout: &str,
) -> Result<Vec<u32>, String> {
    let mut w = b"DCPU-TRACE-v1\0\0\0"
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    w.extend([index as u32, offset as u32, count as u32, total as u32]);
    for hash in [header, layout] {
        w.extend(
            unhex(hash)?
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap())),
        );
    }
    Ok(w)
}
#[derive(Clone)]
pub struct Origin {
    pub root: Root,
    pub prefix: Vec<u32>,
    pub label: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selector {
    pub origin: usize,
    pub index: usize,
}
#[derive(Clone)]
pub struct Spec {
    pub kind: String,
    pub projection: usize,
    pub count: usize,
    pub k: usize,
    pub origins: Vec<Origin>,
    pub inputs: Vec<Selector>,
    pub outputs: Vec<Selector>,
    pub expected: Value,
}
fn role<'a>(
    es: &'a [Entry],
    name: &str,
    shape: &[usize],
    dtype: &str,
) -> Result<&'a Entry, String> {
    let e = es.iter().filter(|e| e.role == name).collect::<Vec<_>>();
    if e.len() != 1 || e[0].shape != shape || e[0].dtype != dtype {
        return Err("unique approved role/shape/dtype".into());
    }
    Ok(e[0])
}
pub fn spec(expected: &Value) -> Result<Spec, String> {
    if expected["schema"] != "deepseek-original-trace-packet-expected-v1" {
        return Err("expected packet schema".into());
    }
    let binding = &expected["binding"];
    if binding["profile_id"] != PROFILE
        || binding["run_id"].as_str().is_none()
        || !(1..=2).contains(&number(&binding["step"])?)
    {
        return Err("registered packet binding".into());
    }
    for k in [
        "registration_digest",
        "record_digest",
        "trace_header_sha256",
        "trace_layout_sha256",
    ] {
        unhex(binding[k].as_str().ok_or("expected digest")?)?;
    }
    let layout = &expected["layout"];
    if sha(&canonical(layout)?) != binding["trace_layout_sha256"].as_str().unwrap() {
        return Err("externally expected layout digest".into());
    }
    let (es, total) = entries(layout)?;
    let p = number(&expected["projection"])?;
    if p >= 7 {
        return Err("projection".into());
    }
    let (n, k, master_offset) = match p {
        0..=3 => (8, 8, 64 * p),
        4 => (16, 8, 256),
        5 => (16, 8, 384),
        6 => (8, 16, 512),
        _ => unreachable!(),
    };
    let pages = expected["trace_pages"].as_array().ok_or("trace pages")?;
    if pages.len() != total.div_ceil(PAGE_DATA) || pages.len() > MAX_PAGES {
        return Err("trace page inventory".into());
    }
    let mut page_roots = Vec::new();
    let mut seen = BTreeSet::new();
    for (i, page) in pages.iter().enumerate() {
        let off = i * PAGE_DATA;
        let len = PAGE_DATA.min(total - off);
        if number(&page["page_index"])? != i
            || number(&page["logical_offset"])? != off
            || number(&page["count"])? != len
        {
            return Err("canonical trace page map".into());
        }
        let root = parse_root(&page["descriptor"])?;
        if !seen.insert(root.commitment.root) {
            return Err("trace root alias".into());
        }
        page_roots.push(root);
    }
    let master = parse_root(&expected["masters_root"])?;
    if seen.contains(&master.commitment.root) {
        return Err("state/trace physical alias".into());
    }
    let mut origins = Vec::<Origin>::new();
    let mut page_to_origin = BTreeMap::new();
    let mut add_trace = |logical: usize, origins: &mut Vec<Origin>| -> Result<Selector, String> {
        if logical >= total {
            return Err("trace logical index".into());
        }
        let page = logical / PAGE_DATA;
        let origin = if let Some(&o) = page_to_origin.get(&page) {
            o
        } else {
            let o = origins.len();
            origins.push(Origin {
                root: page_roots[page].clone(),
                prefix: prefix(
                    page,
                    page * PAGE_DATA,
                    PAGE_DATA.min(total - page * PAGE_DATA),
                    total,
                    binding["trace_header_sha256"].as_str().unwrap(),
                    binding["trace_layout_sha256"].as_str().unwrap(),
                )?,
                label: format!("trace-page-{page}"),
            });
            page_to_origin.insert(page, o);
            o
        };
        Ok(Selector {
            origin,
            index: 24 + logical % PAGE_DATA,
        })
    };
    let kind = expected["packet_kind"]
        .as_str()
        .ok_or("packet kind")?
        .to_owned();
    let count = number(&expected["count"])?;
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    if kind == CAST {
        if !(1..=64).contains(&count) || count > n * k {
            return Err("cast packet cap".into());
        }
        let e = role(
            &es,
            &format!("projection-{p}.forward.compute-weight-bf16"),
            &[n, k],
            "bf16",
        )?;
        origins.push(Origin {
            root: master,
            prefix: Vec::new(),
            label: "masters".into(),
        });
        for i in 0..count {
            inputs.push(Selector {
                origin: 0,
                index: master_offset + i,
            });
            outputs.push(add_trace(e.offset + i, &mut origins)?);
        }
    } else if kind == DOT {
        if count != k {
            return Err("canonical dot contraction count".into());
        }
        let a = role(
            &es,
            &format!("projection-{p}.forward.lhs-e4-expanded"),
            &[8, k],
            "f32",
        )?;
        let b = role(
            &es,
            &format!("projection-{p}.forward.rhs-e4-expanded"),
            &[n, k],
            "f32",
        )?;
        let y = role(
            &es,
            &format!("projection-{p}.forward.raw-dot-rne32"),
            &[8, n],
            "f32",
        )?;
        for i in 0..k {
            inputs.push(add_trace(a.offset + i, &mut origins)?);
        }
        for i in 0..k {
            inputs.push(add_trace(b.offset + i, &mut origins)?);
        }
        outputs.push(add_trace(y.offset, &mut origins)?);
    } else {
        return Err("unsupported arithmetic packet kind".into());
    }
    if origins.len() + 1 > pcs::MAX_ROOTS {
        return Err("native joint root cap".into());
    }
    Ok(Spec {
        kind,
        projection: p,
        count,
        k,
        origins,
        inputs,
        outputs,
        expected: expected.clone(),
    })
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<usize>)>,
    pub view: Vec<B>,
}
pub fn compile(s: &Spec, input: &[u32]) -> Result<Compiled, String> {
    if input.len() != s.inputs.len() {
        return Err("packet input count".into());
    }
    let (circuit, words) = if s.kind == CAST {
        let mut g = Graph::new(input.len());
        g.outputs = (0..input.len())
            .map(|i| {
                let x = g.bf16_cast(i);
                g.flush(x)
            })
            .collect();
        let c = g
            .compile_with_lowering(input, Fp32Lowering::SharedDecodeV1)
            .map_err(|_| "cast arithmetic domain")?;
        let w = c
            .input_words
            .iter()
            .chain(&c.output_words)
            .map(|w| w.raw)
            .collect::<Vec<_>>();
        (c.circuit, w)
    } else {
        let c =
            exact::compile_dot(&input[..s.k], &input[s.k..]).map_err(|_| "E4 arithmetic domain")?;
        let w = c.ports();
        (c.circuit, w)
    };
    let mut ports = vec![0];
    ports.extend(words);
    let view = ports.iter().map(|&i| circuit.witness[i]).collect();
    let groups = vec![("original-trace-packet-io".into(), ports)];
    super::argument::program_chunks(&circuit.program).map_err(|_| "packet capacity")?;
    Ok(Compiled {
        circuit,
        groups,
        view,
    })
}
pub fn context(
    s: &Spec,
    local: &Root,
    program: &crate::adamw_ssa::Program,
) -> Result<Vec<u8>, String> {
    let mut h = Sha256::new();
    h.update(b"DEEPSEEK-ORIGINAL-TRACE-ARITHMETIC-v1\0");
    h.update(canonical(&s.expected)?);
    h.update(program.digest());
    h.update(canonical(&root_json(local))?);
    Ok(h.finalize().to_vec())
}
pub fn join_statement(
    s: &Spec,
    local: &Root,
    program: &crate::adamw_ssa::Program,
) -> Result<(Vec<Root>, Vec<Functional>, Vec<u8>, Transcript), String> {
    let ctx = context(s, local, program)?;
    let mut t = Transcript::new(b"DEEPSEEK-ORIGINAL-TRACE-ZERO-JOIN-v1");
    t.absorb_bytes(&ctx);
    let selectors = s
        .inputs
        .iter()
        .chain(&s.outputs)
        .copied()
        .collect::<Vec<_>>();
    let point = (0..selectors.len().max(2).next_power_of_two().trailing_zeros())
        .map(|_| challenge_goldilocks2(&mut t))
        .collect::<Vec<_>>();
    let weights = eq_weights(&point);
    let mut roots = s.origins.iter().map(|o| o.root.clone()).collect::<Vec<_>>();
    roots.push(local.clone());
    let mut coeff = roots
        .iter()
        .map(|r| {
            let (_, columns, _, _) = pcs::geometry(r).map_err(|_| "join geometry")?;
            Ok(vec![E::zero(); columns])
        })
        .collect::<Result<Vec<_>, String>>()?;
    let last = coeff.len() - 1;
    for (i, sel) in selectors.iter().enumerate() {
        if sel.index >= coeff[sel.origin].len() {
            return Err("first-row gather bound".into());
        }
        coeff[sel.origin][sel.index] += weights[i];
        coeff[last][i + 1] -= weights[i];
    }
    for (i, o) in s.origins.iter().enumerate() {
        let gamma = challenge_goldilocks2(&mut t);
        let p = (0..5)
            .map(|_| challenge_goldilocks2(&mut t))
            .collect::<Vec<_>>();
        let w = eq_weights(&p);
        for (j, &v) in o.prefix.iter().enumerate() {
            coeff[i][j] += gamma * w[j];
            coeff[last][0] -= gamma * w[j] * E::from(v as u64);
        }
    }
    let forms = roots
        .iter()
        .zip(coeff)
        .map(|(r, c)| pcs::coefficient_functional(r, &c).map_err(|_| "join functional"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((roots, forms, ctx, t))
}
#[derive(Clone)]
pub struct PacketProof {
    pub local: Root,
    pub arithmetic: ArgumentPacket,
    pub join: pcs::multiproof::Proof,
}
pub fn verify(expected: &Value, p: &PacketProof) -> Result<package::OpeningAudit, String> {
    let s = spec(expected)?;
    reject_local_alias(expected, &p.local)?;
    let c = compile(&s, &vec![0; s.inputs.len()])?;
    let ctx = context(&s, &p.local, &c.circuit.program)?;
    options()
        .verify_argument(
            &c.circuit.program,
            &c.groups,
            &[p.local.clone()],
            &ctx,
            &p.arithmetic,
        )
        .map_err(|_| "arithmetic verification")?;
    let (roots, forms, jctx, mut t) = join_statement(&s, &p.local, &c.circuit.program)?;
    pcs::multiproof::verify(&roots, &forms, E::zero(), &jctx, &p.join, &mut t)
        .map_err(|_| "original-root equality/prefix verification")?;
    package::audit_argument_packet_openings_with_options(
        &c.circuit.program,
        &c.groups,
        &[p.local.clone()],
        &p.arithmetic,
        options(),
    )
    .map_err(|_| "arithmetic opening census".to_owned())
}
pub fn encode(p: &PacketProof) -> Result<Vec<u8>, String> {
    let meta = canonical(&root_json(&p.local))?;
    let a = options()
        .encode_argument(&p.arithmetic)
        .map_err(|_| "arithmetic encoding")?;
    let mut out = b"DTRBPF01".to_vec();
    out.extend((meta.len() as u32).to_le_bytes());
    out.extend(meta);
    out.extend((a.len() as u64).to_le_bytes());
    out.extend(a);
    Ok(out)
}
// The join codec needs ORIGINAL roots. Keep them externally expected, never
// accept source roots embedded by a prover as verifier authority.
pub fn proof_to_bytes(expected: &Value, p: &PacketProof) -> Result<Vec<u8>, String> {
    let s = spec(expected)?;
    let c = compile(&s, &vec![0; s.inputs.len()])?;
    let (roots, _, _, _) = join_statement(&s, &p.local, &c.circuit.program)?;
    let j = pcs::multiproof::to_bytes(&roots, &p.join).map_err(|_| "join encoding")?;
    let mut out = encode(p)?;
    out.extend((j.len() as u64).to_le_bytes());
    out.extend(j);
    if out.len() > MAX_PROOF_BYTES {
        return Err("proof byte cap".into());
    }
    Ok(out)
}
pub fn proof_from_bytes(expected: &Value, b: &[u8]) -> Result<PacketProof, String> {
    if b.len() > MAX_PROOF_BYTES || b.len() < 12 || &b[..8] != b"DTRBPF01" {
        return Err("packet frame".into());
    }
    let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    if n > 1024 || 12 + n + 8 > b.len() {
        return Err("root frame".into());
    }
    let local =
        parse_root(&serde_json::from_slice(&b[12..12 + n]).map_err(|_| "local root JSON")?)?;
    let mut cursor = 12 + n;
    fn part<'a>(b: &'a [u8], cursor: &mut usize) -> Result<&'a [u8], String> {
        if *cursor + 8 > b.len() {
            return Err("packet truncation".into());
        }
        let len = usize::try_from(u64::from_le_bytes(
            b[*cursor..*cursor + 8].try_into().unwrap(),
        ))
        .map_err(|_| "packet length")?;
        *cursor += 8;
        let end = cursor
            .checked_add(len)
            .filter(|&e| e <= b.len())
            .ok_or("packet truncation")?;
        let out = &b[*cursor..end];
        *cursor = end;
        Ok(out)
    }
    let arithmetic = options()
        .decode_argument(part(b, &mut cursor)?)
        .map_err(|_| "arithmetic decoding")?;
    let j = part(b, &mut cursor)?;
    if cursor != b.len() {
        return Err("packet EOF".into());
    }
    let s = spec(expected)?;
    reject_local_alias(expected, &local)?;
    let c = compile(&s, &vec![0; s.inputs.len()])?;
    let (roots, _, _, _) = join_statement(&s, &local, &c.circuit.program)?;
    let join = pcs::multiproof::from_bytes(&roots, j).map_err(|_| "join decoding")?;
    Ok(PacketProof {
        local,
        arithmetic,
        join,
    })
}

fn all_originals(expected: &Value) -> Result<BTreeSet<[u8; 32]>, String> {
    let mut roots = BTreeSet::new();
    for p in expected["trace_pages"].as_array().ok_or("trace pages")? {
        if !roots.insert(parse_root(&p["descriptor"])?.commitment.root) {
            return Err("original root alias".into());
        }
    }
    if !roots.insert(parse_root(&expected["masters_root"])?.commitment.root) {
        return Err("masters/trace alias".into());
    }
    Ok(roots)
}
fn reject_local_alias(expected: &Value, local: &Root) -> Result<(), String> {
    parse_root(&root_json(local))?;
    if all_originals(expected)?.contains(&local.commitment.root) {
        return Err("local/original physical alias".into());
    }
    Ok(())
}
/// Actual call walk, after algebra and PCS verification. This census must also
/// be merged across packets by the registered verifier; it is not a global receipt.
pub fn receipt(expected: &Value, p: &PacketProof, bytes: &[u8]) -> Result<Value, String> {
    let audit = verify(expected, p)?;
    let s = spec(expected)?;
    let c = compile(&s, &vec![0; s.inputs.len()])?;
    let originals = all_originals(expected)?;
    let mut charges = BTreeMap::<[u8; 32], (usize, usize)>::new();
    for a in audit.charges {
        if originals.contains(&a.digest) {
            return Err("arithmetic helper aliases original root".into());
        }
        if charges
            .insert(a.digest, (a.variables, a.native_openings))
            .is_some()
        {
            return Err("duplicate arithmetic allocation".into());
        }
    }
    for r in s
        .origins
        .iter()
        .map(|o| &o.root)
        .chain(std::iter::once(&p.local))
    {
        let e = charges.entry(r.commitment.root).or_insert((r.variables, 0));
        if e.0 != r.variables {
            return Err("root geometry alias".into());
        }
        e.1 += 1;
    }
    if charges.values().any(|(_, n)| *n > pcs::MAX_NATIVE_OPENINGS) {
        return Err("combined opening cap".into());
    }
    let mut aux = BTreeSet::new();
    let target_roots = [p.local.clone()];
    let calls = super::argument::profiled_inverse_opening_roots(
        &c.circuit.program,
        &c.groups,
        &target_roots,
        &p.arithmetic.data,
        super::argument::LookupProfile::CommittedInverseV1,
    )
    .map_err(|_| "native call inventory")?;
    for response in calls
        .iter()
        .flat_map(|(_, p)| p.responses.iter())
        .chain(p.join.data.responses.iter())
    {
        for digest in [response.mask_root, response.code_blind_root] {
            if originals.contains(&digest) || charges.contains_key(&digest) || !aux.insert(digest) {
                return Err("auxiliary physical alias".into());
            }
        }
    }
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    Ok(
        json!({"schema":"deepseek-original-trace-packet-receipt-v1","scope":"bounded-original-trace-packet","verified":true,"bridge_verified":true,
       "expected_sha256":sha(&canonical(expected)?),"proof_sha256":sha(bytes),"proof_bytes":bytes.len(),"program_sha256":hex(&c.circuit.program.digest()),
       "packet_kind":s.kind,"projection":s.projection,"count":s.count,"whole_training_verified":false,"full_step_verified":false,"whole_chain_verified":false,
       "opening_charges":charges.iter().map(|(d,(v,n))|json!({"root":hex(d),"variables":v,"openings":n,"category":if originals.contains(d){"original"}else{"internal"}})).collect::<Vec<_>>(),
       "auxiliary_digests":aux.iter().map(hex).collect::<Vec<_>>(),"disclosed_private_source_words":false,"end_to_end_zero_knowledge_claim":false}),
    )
}

#[cfg(test)]
#[path = "deepseek_trace_binding/tests.rs"]
mod tests;
