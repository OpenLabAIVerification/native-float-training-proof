//! k = 3 device prover vs the harness prover at Gl3; D2's verifier decides.

use crate::gpu1to1::ak3::{self as engine, E3, Eng, MONO_WORDS, ONE, Sc, ScrubBuf, Tab, ZERO};
#[cfg(feature = "field_k3")]
use crate::gpu1to1::ak3::{Class, DevBuf, DevErr};
#[cfg(not(feature = "field_k3"))]
use crate::gpu1to1::core::DevErr;
#[cfg(not(feature = "field_k3"))]
use crate::gpu1to1::k2::{self, Class, DevBuf};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use zkml_reduction::cast_exact_ref::logup as d1;
use zkml_reduction::fasr_next::cast_exact::*;
use zkml_reduction::fasr_next::cast_table::{CodeTable, code_bits_of, fp8_t};
use zkml_reduction::fasr_next::field::gl3::Gl3;
use zkml_reduction::fasr_next::field::{B, ChallengeField, P, canon, embed, embed_i128};
use zkml_reduction::fasr_next::fs::{Blake3Chain, Event, FsChain, KIND_ABSORB, KIND_SQUEEZE, RecordingChain, absorb_ext, challenges, ext_bytes};
use zkml_reduction::fasr_next::ft::{FtBatchProof, FtLayer};
use zkml_reduction::fasr_next::exp::{self as xp, ExpBlockProof, ExpEpiProof, ExpHeadProof, ExpLayer, ExpProof};
use zkml_reduction::fasr_next::harness::exp_prove;
use zkml_reduction::fasr_next::harness::{
    self as hz, CastWitness, Cheat, ExpBlockWit, ExpHeadWit, ExpOrder, ExpWitness, Phase1, ReqWitness, absorb_p2,
    absorb_p2_skip, honest_sigma_m, phase1, phase1_x, prove_layer_x, req_witness,
};
use zkml_reduction::fasr_next::requant::{self as rq, ReqInst};
use zkml_reduction::fasr_next::range;
use zkml_reduction::fasr_next::site::{Site, clear_reject, last_reject, mutate};
use zkml_reduction::fasr_next::tags::*;
use zkml_verifier::fasr_next::*;

type C3 = Gl3;

/// A block of `n` words of a class outside the engine, not zero-filled (a
/// pooled Work block keeps its words): the K2 allocator at not(field_k3),
/// `ak3_mem`'s `uninit_on` at field_k3 (the allocator the engine uses there).
fn side_alloc(n: usize, c: Class) -> DevBuf<u64> {
    #[cfg(not(feature = "field_k3"))]
    {
        DevBuf::<u64>::alloc(n, c).expect("alloc")
    }
    #[cfg(feature = "field_k3")]
    {
        DevBuf::<u64>::uninit_on(n, c, engine::Stream::compute()).expect("alloc")
    }
}

// ---------------------------------------------------------------------------
// E conversions and the sum-of-monomials program.
// ---------------------------------------------------------------------------
use crate::gpu1to1::ak3_layer::*;


// ---------------------------------------------------------------------------
// Proof bytes (every E value by write_le, every list length-prefixed).
// ---------------------------------------------------------------------------

struct Ser(Vec<u8>);
impl Ser {
    fn len(&mut self, n: usize) {
        self.0.extend_from_slice(&(n as u64).to_le_bytes());
    }
    fn e<C: ChallengeField>(&mut self, x: &C) {
        let mut b = vec![0u8; 8 * C::DEGREE];
        x.write_le(&mut b);
        self.0.extend_from_slice(&b);
    }
    fn es<C: ChallengeField>(&mut self, xs: &[C]) {
        self.len(xs.len());
        for x in xs {
            self.e(x);
        }
    }
    fn rounds<C: ChallengeField>(&mut self, r: &[Vec<C>]) {
        self.len(r.len());
        for x in r {
            self.es(x);
        }
    }
    fn ft<C: ChallengeField>(&mut self, f: &FtBatchProof<C>) {
        self.len(f.roots.len());
        for r in &f.roots {
            self.es(r);
        }
        self.len(f.layers.len());
        for l in &f.layers {
            self.rounds(&l.rounds);
            self.len(l.children.len());
            for c in &l.children {
                self.es(c);
            }
        }
    }
}

pub(super) fn proof_bytes<C: ChallengeField>(p: &LayerProof<C>) -> Vec<u8> {
    let mut s = Ser(Vec::new());
    s.len(p.prologue.len());
    for f in &p.prologue {
        s.ft(f);
    }
    for list in [&p.casts, &p.reqs] {
        s.len(list.len());
        for b in list.iter() {
            s.rounds(&b.rounds);
            s.es(&b.finals);
        }
    }
    s.len(p.y_roots.len());
    for r in &p.y_roots {
        s.0.extend_from_slice(r);
    }
    s.len(p.epilogue.len());
    for f in &p.epilogue {
        s.ft(f);
    }
    s.len(p.y_vals_zeta.len());
    for v in &p.y_vals_zeta {
        s.es(v);
    }
    s.len(p.ip.len());
    for x in &p.ip {
        s.rounds(&x.rounds);
        s.es(&x.finals);
        s.es(&x.slot_vals);
    }
    s.0.push(p.exp.is_some() as u8);
    if let Some(x) = &p.exp {
        s.len(x.heads.len());
        for h in &x.heads {
            s.es(&h.split);
            s.len(h.blocks.len());
            for b in &h.blocks {
                s.rounds(&b.rounds);
                s.es(&b.finals);
            }
        }
        let e = &x.epi;
        s.rounds(&e.x0_rounds);
        s.e(&e.x0_final);
        s.0.extend_from_slice(&e.y_lo_root);
        s.0.extend_from_slice(&e.y_hi_root);
        s.es(&e.y_lo_zeta);
        s.es(&e.y_hi_zeta);
        s.rounds(&e.tab_rounds);
        s.e(&e.tab_final);
        s.es(&e.y_lo_rho);
        s.es(&e.y_hi_zero);
    }
    // Version 4 only: bytes of a version-3 proof stay as they were.
    if !p.stacks.is_empty() {
        s.len(p.stacks.len());
        for b in &p.stacks {
            s.len(b.roots.len());
            for r in &b.roots {
                s.es(r);
            }
            s.len(b.layers.len());
            for l in &b.layers {
                s.rounds(&l.rounds);
                s.es(&l.children);
            }
            s.es(&b.unstack);
        }
    }
    s.0
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub(super) fn sha(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

// ---------------------------------------------------------------------------
// Statements and witnesses (test scaffolding; spec 1.6.5 parameters).
// ---------------------------------------------------------------------------

pub(super) const RT_T: u32 = 10;
pub(super) const NV: u32 = 4;

fn fp8q(f: u32, saturable: u8) -> CastQuantizer {
    CastQuantizer { ty: TYPE_FP8, grid: GRID_PIERRE480, tie: TIE_AWAY, zero: ZERO_Z1, f, saturable }
}
fn bf16q(f: u32) -> CastQuantizer {
    CastQuantizer { ty: TYPE_BF16, grid: GRID_PIERRE_BF16, tie: TIE_AWAY, zero: ZERO_Z1, f, saturable: 0 }
}
fn inst_n(kind: u8, instance: u16, q: CastQuantizer, w_mode: u8, n: u32) -> CastInst {
    CastInst::new(CastParams { kind, instance, q, wide_frac: q.f + 2, w_mode, n_vars: n }).expect("statement")
}
fn sat22() -> CastInst {
    inst_n(cast_kind::N1_WIDE, 0, fp8q(22, 1), WMODE_COMMITTED, NV)
}
fn nonsat22() -> CastInst {
    inst_n(cast_kind::H, 0, fp8q(22, 0), WMODE_VIRTUAL, NV)
}
fn t22() -> i128 {
    fp8_t(&fp8q(22, 0)) as i128
}
pub(super) fn layer(casts: Vec<CastInst>, rt: u32) -> LayerStmt {
    LayerStmt { layer: 3, rt, policy: 0, casts, reqs: Vec::new(), exp: None, c2p: false, version: 2 }
}
pub(super) fn chain_for(field_id: u32, policy: u8) -> Blake3Chain {
    Blake3Chain::new(b"fasr-ak3-test", policy, field_id, &[7u8; 32])
}
fn pts<C: ChallengeField>(seed: u64, n: usize) -> Vec<C> {
    (0..n as u64)
        .map(|i| {
            let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let c: Vec<B> = (0..C::DEGREE as u32).map(|k| B::from(a.rotate_left(17 * k) % P)).collect();
            C::from_coords(&c).unwrap()
        })
        .collect()
}
fn code(t: &CodeTable, w: i128) -> Option<usize> {
    t.codes_of(w).first().copied()
}
/// Witness from integer `w` values (padded); `forge` overrides codes.
pub(super) fn wit(i: &CastInst, ws: &[i128], forge: &[(usize, usize)]) -> CastWitness {
    let n = 1usize << i.n();
    let pad = [3i128, -5, 1 << 20, -(1 << 21), 77_777, 0];
    let wv: Vec<i128> = (0..n).map(|x| if x < ws.len() { ws[x] } else { pad[x % pad.len()] }).collect();
    let mut codes: Vec<usize> = wv.iter().map(|&w| code(&i.table, w).unwrap_or(0x7F)).collect();
    for &(x, c) in forge {
        codes[x] = c;
    }
    CastWitness { w: wv.iter().map(|&w| embed_i128(w)).collect(), codes, leg_codes: None }
}
pub(super) fn claims_for<C: ChallengeField>(st: &LayerStmt, wits: &[CastWitness]) -> Vec<CastClaim<C>> {
    st.casts
        .iter()
        .zip(wits)
        .enumerate()
        .map(|(i, (c, w))| {
            let r_out = pts(100 + i as u64, c.n());
            let val: Vec<C> =
                w.codes.iter().map(|&k| C::from_base(embed_i128(c.table.rows[k].val as i128))).collect();
            let inv = C::from_base(B::from(1u64 << c.p.q.f)).inverse().unwrap();
            CastClaim { y: inv * hz::mle(&val, &r_out), r_out }
        })
        .collect()
}

/// `y = 2^-out_frac q~(r_out)`, `q = (1 - 2 sigma)(m_lo + 2^RT m_hi)`.
pub(super) fn req_claims_for<C: ChallengeField>(st: &LayerStmt, rws: &[ReqWitness]) -> Vec<CastClaim<C>> {
    st.reqs
        .iter()
        .zip(rws)
        .enumerate()
        .map(|(h, (ri, rw))| {
            let r_out = pts(200 + h as u64, ri.n());
            let two_s = rq::pow2::<C>(st.rt as i64);
            let q: Vec<C> = (0..1usize << ri.n())
                .map(|x| {
                    let c = |k: usize| C::from_base(rw.cols[k][x]);
                    (C::one() - c(0) - c(0)) * (c(1) + two_s * c(2))
                })
                .collect();
            CastClaim { y: rq::pow2::<C>(-(ri.p.out_frac as i64)) * hz::mle(&q, &r_out), r_out }
        })
        .collect()
}

pub(super) const QB_T: u32 = 13;
pub(super) const DMB_T: u32 = 14;

pub(super) fn req_n(head: u16, n: u32, row_vars: u32, d: Vec<u64>) -> ReqInst {
    ReqInst {
        p: ReqParams { head, out_frac: 20, num_frac: 22, dmb: DMB_T, qb: QB_T, n_vars: n, order: REQ_ORDER_AVN, form: REQ_FORM_H },
        row_vars,
        d,
    }
}
pub(super) fn req4() -> ReqInst {
    req_n(0, NV, 2, vec![6, 7, 1, 1 << DMB_T])
}
pub(super) fn req4_z() -> Vec<i128> {
    let top7 = 7 * 8191 + 3;
    let top14 = 8191 * 16384 + 8192;
    vec![-3, 3, 0, -2, -3, 3, -4, top7, 5, -5, 0, 8191, -8192, 8192, -top14, 1]
}
pub(super) fn rwit(ri: &ReqInst, z: &[i128], forge: &[(usize, u64, u64)]) -> ReqWitness {
    let n = 1usize << ri.n();
    let zv: Vec<i128> = (0..n).map(|x| z.get(x).copied().unwrap_or((x % 64) as i128 * 37 - 1000)).collect();
    req_witness(ri, RT_T, &zv, &ri.d, &|x, z, d| match forge.iter().find(|f| f.0 == x) {
        Some(&(_, s, m)) => (s, m),
        None => honest_sigma_m(z, d),
    })
}
pub(super) fn layer_r(casts: Vec<CastInst>, reqs: Vec<ReqInst>) -> LayerStmt {
    LayerStmt { reqs, ..layer(casts, RT_T) }
}

type Tamper<'a> = &'a dyn Fn(&mut LayerProof<C3>, &mut Vec<CastClaim<C3>>, &mut LayerStmt);

/// One run of a prover (device or reference), then D2's verifier.
struct Run {
    verdict: Result<(), Option<Site>>,
    bytes: Vec<u8>,
    digest: [u8; 32],
    /// The verifier's last absorb and squeeze tags at a refusal (D2's form).
    place: String,
}

/// D2's refusal place: last absorb tag, last squeeze tag, squeeze count.
fn last_tags(ev: &[Event]) -> String {
    let name = |k: u8| {
        ev.iter().rev().find(|e| e.kind == k).map_or("-".into(), |e| String::from_utf8_lossy(e.tag).into_owned())
    };
    let n_sq = ev.iter().filter(|e| e.kind != KIND_ABSORB).count();
    format!("last absorb {}, last squeeze {} (#{n_sq})", name(KIND_ABSORB), name(KIND_SQUEEZE))
}

/// The tag pair of a place, without the squeeze count.
fn tag_pair(s: &str) -> &str {
    s.split(" (#").next().unwrap_or(s)
}

fn run_with(st: &LayerStmt, wits: &[CastWitness], cheat: Cheat, tamper: Option<Tamper>, dev: bool) -> Run {
    run_full(st, wits, &[], cheat, tamper, dev)
}

fn run_full(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    cheat: Cheat,
    tamper: Option<Tamper>,
    dev: bool,
) -> Run {
    run_x(st, wits, rws, None, cheat, tamper, dev)
}

/// Prove (device or reference), tamper, verify; `Ok` checks the digests.
fn run_x(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    cheat: Cheat,
    tamper: Option<Tamper>,
    dev: bool,
) -> Run {
    run_xt(st, wits, rws, ew, cheat, tamper, false, dev)
}

/// As [`run_x`]; `on_exp`: the tamper edits the exp claims, not the cast claims.
#[allow(clippy::too_many_arguments)]
fn run_xt(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    cheat: Cheat,
    tamper: Option<Tamper>,
    on_exp: bool,
    dev: bool,
) -> Run {
    let mut ph = phase1_x(st, wits, rws, ew);
    let claims = claims_for::<C3>(st, wits);
    let rclaims = req_claims_for::<C3>(st, rws);
    let mut eclaims = match (st.exp.as_ref(), ew) {
        (Some(ex), Some(ew)) => exp_claims::<C3>(ex, ew),
        _ => Vec::new(),
    };
    if let Some((h, add)) = cheat.exp_claim_add {
        eclaims[h].y += C3::from(add);
    }
    let mut pch = chain_for(C3::FIELD_ID, st.policy);
    if cheat.exp_order == ExpOrder::IndexRootLate {
        let ids = ph.exp_ids.clone();
        absorb_p2_skip(st, &ph, &ids, &mut pch);
    } else {
        absorb_p2(st, &ph, &mut pch);
    }
    let mut proof = if dev {
        let mut eng = Eng::new().expect("engine");
        let p = prove_layer_dev(&mut eng, st, &mut ph, wits, rws, ew, &claims, &rclaims, &eclaims, cheat, &mut pch).unwrap();
        eng.scrub_scratch().expect("proof end: scrub check (R-SC3)");
        p
    } else {
        prove_layer_x(st, &mut ph, wits, rws, ew, &claims, &rclaims, &eclaims, cheat, &mut pch)
    };
    let (bytes, digest) = (proof_bytes(&proof), pch.digest());
    let (mut vclaims, mut vst, mut veclaims) = (claims.clone(), st.clone(), eclaims.clone());
    if let Some(t) = tamper {
        t(&mut proof, if on_exp { &mut veclaims } else { &mut vclaims }, &mut vst);
    }
    let mut vch = RecordingChain::new(chain_for(C3::FIELD_ID, vst.policy));
    absorb_p2(st, &ph, &mut vch);
    clear_reject();
    let (verdict, place) = match verify_layer(&vst, &vclaims, &rclaims, &veclaims, &proof, &mut vch, &mut ph.oracle) {
        Some(_) => {
            assert_eq!(vch.inner.digest(), pch.digest(), "prover and verifier transcripts agree");
            (Ok(()), String::new())
        }
        None => (Err(last_reject()), last_tags(&vch.events)),
    };
    Run { verdict, bytes, digest, place }
}

// ---------------------------------------------------------------------------
// Cases.
// ---------------------------------------------------------------------------

/// Byte-gate cases: name, statement, cast, requant and exp witnesses.
type Case = (&'static str, LayerStmt, Vec<CastWitness>, Vec<ReqWitness>, Option<ExpWitness>);

fn gate_cases() -> Vec<Case> {
    let (a, b) = (sat22(), nonsat22());
    let t = t22();
    let bf = inst_n(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL, NV);
    let a8 = inst_n(cast_kind::N1_WIDE, 1, fp8q(30, 1), WMODE_COMMITTED, 8);
    let ws_bf = [0, 255, -255, 256, 257, -256, 1 << 40, -(1 << 40), (1 << 62) - 1];
    let (ri, r2) = (req4(), req_n(1, NV, 1, vec![3, 5]));
    let z2 = [-1, 1, -2, 2, 3 * 8191 + 1, -(3 * 8191 + 1), 0, 4, -5, 5, -7, 7];
    let mut v: Vec<Case> = vec![
        ("sat22+nonsat22", layer(vec![a.clone(), b.clone()], RT_T), vec![
            wit(&a, &[t + 1, -1], &[]),
            wit(&b, &[t, 126_976], &[]),
        ], vec![], None),
        ("nonsat22", layer(vec![b.clone()], RT_T), vec![wit(&b, &[5, -9, 126_976, -1, t, -t], &[])], vec![], None),
        ("bf16_22", layer(vec![bf.clone()], RT_T), vec![wit(&bf, &ws_bf, &[])], vec![], None),
        ("sat30_n8+bf16+nonsat22", layer(vec![a8.clone(), bf.clone(), b.clone()], RT_T), vec![
            wit(&a8, &[1 << 40, -(1 << 41), 3, (1 << 50) + 7], &[]),
            wit(&bf, &ws_bf, &[]),
            wit(&b, &[t, -t], &[]),
        ], vec![], None),
        ("sat22_rt16", layer(vec![a.clone()], 16), vec![wit(&a, &[t + 1, -t - 1, 7], &[])], vec![], None),
        ("req4+sat22", layer_r(vec![a.clone()], vec![ri.clone()]), vec![wit(&a, &[5, -9], &[])], vec![
            rwit(&ri, &req4_z(), &[]),
        ], None),
        ("req4+req2+sat22", layer_r(vec![a.clone()], vec![ri.clone(), r2.clone()]), vec![wit(&a, &[5, -9], &[])], vec![
            rwit(&ri, &req4_z(), &[]),
            rwit(&r2, &z2, &[]),
        ], None),
    ];
    let (est, eww) = std_slice();
    v.push(("exp_h2_s8", est, vec![], vec![], Some(eww)));
    let mut ex = ex_layer(1, 4, 2);
    let eww = honest(&mut ex, 5);
    v.push(("exp_h1_s16_3blocks", stmt(ex, 0), vec![], vec![], Some(eww)));
    let (mst, mw, mr, mew) = mixed_slice();
    v.push(("exp+casts+req", mst, mw, mr, Some(mew)));
    v
}

// ---------------------------------------------------------------------------
// KAT file (reference only) and its check.
// ---------------------------------------------------------------------------

const KAT_FILE: &str = "ak3_kats_v132.txt";
/// sha256 of `ak3_kats_v132.txt`; the gate refuses a file that differs.
const KAT_SHA256: &str = "5266212df97e77d1b7c0c1b792deb306ad532b2de062aaf26de1ef3c6e420db9";

fn kat_path() -> std::path::PathBuf {
    std::env::var_os("FASR_AK3_KAT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1/tests").join(KAT_FILE))
}

const KAT2_FILE: &str = "ak3_kats_v132_big.txt";
/// sha256 of `ak3_kats_v132_big.txt`: shapes the small KAT layers do not reach.
const KAT2_SHA256: &str = "ac7eff14c55f748e6f2cfe5ac419cad4e77aa24cc5475917a2229bbbe06d1fa0";

fn kat2_path() -> std::path::PathBuf {
    std::env::var_os("FASR_AK3_KAT2")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1/tests").join(KAT2_FILE))
}

/// 200 distinct degree-3 monomials over 10 tables at L = 2^13: round 1 has
/// h = 2^12 > 2^lty, so a thread of k_sc_round walks 4 y columns.
fn kat2_rounds_poly() -> Vec<(Vec<u16>, C3)> {
    let cs: Vec<C3> = pts(500, 200);
    let mut m = Vec::new();
    for a in 0..10u16 {
        for b in a..10u16 {
            for c in b..10u16 {
                if m.len() < 200 {
                    m.push((vec![a, b, c], cs[m.len()]));
                }
            }
        }
    }
    m
}
fn kat2_rounds_tabs() -> Vec<Vec<C3>> {
    (0..10u64).map(|k| pts(50 + k, 1 << 13)).collect()
}
/// 1,024 entries into m = 16: 4 blocks add into each index (carry in the flush).
fn kat2_push_input() -> (Vec<u64>, Vec<C3>, usize) {
    let codes: Vec<u64> = (0..1024u64).map(|x| (x * x * 31 + x * 7 + 3) % 16).collect();
    (codes, pts(12, 10), 16)
}
/// 33 parts: chunk 2 is 1 part with coefficient 1 and accumulate on.
fn kat2_lc_input() -> (Vec<Vec<C3>>, Vec<C3>, usize) {
    let n = 64;
    let mut cs: Vec<C3> = pts(300, 33);
    cs[32] = <C3 as ark_ff::One>::one();
    ((0..33u64).map(|k| pts(600 + k, n)).collect(), cs, n)
}

/// `push_fold` cases: (m, log2 n): m = 16 is the shared-memory push over 4
/// blocks, m = 1024 the warp-sum push. 2 blocks fold into a start table.
const KAT2_PUSHF: [(usize, usize); 2] = [(16, 10), (1024, 12)];
fn kat2_pushf_input(m: usize, ln: usize, k: u64) -> (Vec<u64>, Vec<C3>, C3) {
    let codes = (0..1u64 << ln).map(|x| (x * x * 31 + x * (7 + 2 * k) + 3 + k) % m as u64).collect();
    (codes, pts(70 + k, ln), pts(80 + k, 1)[0])
}
fn kat2_pushf_ref(m: usize, ln: usize) -> Vec<E3> {
    let mut out: Vec<C3> = pts(90, m);
    for k in 0..2 {
        let (codes, pz, beta) = kat2_pushf_input(m, ln, k);
        let e = hz::eq_table(&pz);
        let mut y = vec![<C3 as ark_ff::Zero>::zero(); m];
        for (x, &c) in codes.iter().enumerate() {
            y[c as usize] += e[x];
        }
        for j in 0..m {
            out[j] += beta * y[j];
        }
    }
    out.into_iter().map(of_c).collect()
}

fn kat2_text() -> String {
    let mut o = String::new();
    o.push_str("# AK3 KAT2 at k = 3 (spec v1.3.2): shapes the small KAT layers do not reach. Generator: ak3_kat_gen.\n");
    o.push_str("# References as in ak3_kats_v132.txt. E value: 3 u64 LE, canonical. Inputs: kat2_* in tests/ak3.rs.\n");
    let monos = kat2_rounds_poly();
    let f = |v: &[C3]| monos.iter().fold(<C3 as ark_ff::Zero>::zero(), |a, (m, c)| a + m.iter().fold(*c, |p, &i| p * v[i as usize]));
    let mut ch = chain_for(C3::FIELD_ID, 0);
    let (rounds, point, finals) = hz::prove_rounds(kat2_rounds_tabs(), 3, &f, &mut ch);
    let flat = |v: &[C3]| e3_hex(&v.iter().map(|&c| of_c(c)).collect::<Vec<_>>());
    o.push_str(&format!(
        "ROUNDS2 monos=200 tabs=10 L=8192 d=3 rounds={} point={} finals={} digest={}\n",
        flat(&rounds.concat()),
        flat(&point),
        flat(&finals),
        hex(&ch.digest())
    ));
    let (codes, pz, m) = kat2_push_input();
    let e = hz::eq_table(&pz);
    let idx: Vec<u32> = codes.iter().map(|&c| c as u32).collect();
    let mut y = vec![ZERO; m];
    for k in 0..3 {
        let wk: Vec<u64> = e.iter().map(|v| of_c(*v)[k]).collect();
        for (j, v) in d1::pushforward(&idx, &wk, m).expect("pushforward").into_iter().enumerate() {
            y[j][k] = v;
        }
    }
    o.push_str(&format!("PUSH2 n=1024 m={m} out={}\n", e3_hex(&y)));
    let (tabs, cs, n) = kat2_lc_input();
    let mut out = vec![<C3 as ark_ff::Zero>::zero(); n];
    for (t, c) in tabs.iter().zip(&cs) {
        for x in 0..n {
            out[x] += *c * t[x];
        }
    }
    o.push_str(&format!("LC33 n={n} parts=33 out={}\n", e3_hex(&out.iter().map(|&c| of_c(c)).collect::<Vec<_>>())));
    for (m, ln) in KAT2_PUSHF {
        o.push_str(&format!("PUSHF m={m} n={} blocks=2 out={}\n", 1usize << ln, e3_hex(&kat2_pushf_ref(m, ln))));
    }
    o
}

fn e3_hex(v: &[E3]) -> String {
    hex(&v.iter().flat_map(|e| e.iter().flat_map(|w| w.to_le_bytes())).collect::<Vec<u8>>())
}

fn kat_eq_point() -> Vec<C3> {
    pts(7, 5)
}
fn kat_push_input() -> (Vec<u64>, Vec<C3>, usize) {
    let codes: Vec<u64> = (0..32u64).map(|x| (x * 7 + 3) % 13).collect();
    (codes, pts(11, 5), 16)
}
fn kat_rounds_tabs() -> Vec<Vec<C3>> {
    (0..3u64).map(|k| pts(20 + k, 16)).collect()
}
fn kat_ft_leaves() -> Vec<(Vec<C3>, Vec<C3>)> {
    (0..2u64).map(|t| (pts(30 + t, 8), pts(40 + t, 8))).collect()
}

/// The KAT text, from the reference functions only.
fn kat_text() -> String {
    let mut o = String::new();
    o.push_str("# AK3 KATs at k = 3: GF(p^3) = GF(p)[X]/(X^3 - 7), field_id 0x474C0307.\n");
    o.push_str("# Spec v1.3.2 frozen (0fcca701) 1.3, 1.5.2-1.5.5, 1.6.4, 1.8.3. Generator: gpu1to1::tests::ak3::ak3_kat_gen.\n");
    o.push_str("# Phase-1 ids from cast_exact::commit_ids (l << 16 | pos, D2 cdc9233b); replaces ak3_kats_v13.txt.\n");
    o.push_str("# References: zkml_reduction::fasr_next::harness (eq_table, prove_rounds, prove_ft, prove_layer_x)\n");
    o.push_str("# at Gl3, and zkml_reduction::cast_exact_ref::logup::pushforward per coordinate.\n");
    o.push_str("# E value: 3 u64 LE, canonical, coordinate 0 first. eq: bit i of x is variable i.\n");
    o.push_str("# Chain: Blake3Chain(\"fasr-ak3-test\", policy, 0x474C0307, [7; 32]). Proof bytes: tests/ak3.rs proof_bytes.\n");
    let z = kat_eq_point();
    let eqt: Vec<E3> = hz::eq_table(&z).into_iter().map(of_c).collect();
    o.push_str(&format!("EQ n=5 z={} out={}\n", e3_hex(&z.iter().map(|&c| of_c(c)).collect::<Vec<_>>()), e3_hex(&eqt)));
    let (codes, pz, m) = kat_push_input();
    let e = hz::eq_table(&pz);
    let idx: Vec<u32> = codes.iter().map(|&c| c as u32).collect();
    let mut y = vec![ZERO; m];
    for k in 0..3 {
        let wk: Vec<u64> = e.iter().map(|v| of_c(*v)[k]).collect();
        for (j, v) in d1::pushforward(&idx, &wk, m).expect("pushforward").into_iter().enumerate() {
            y[j][k] = v;
        }
    }
    o.push_str(&format!("PUSH m={m} codes={} z={} out={}\n", codes.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(","),
        e3_hex(&pz.iter().map(|&c| of_c(c)).collect::<Vec<_>>()), e3_hex(&y)));
    let tabs = kat_rounds_tabs();
    let mut ch = chain_for(C3::FIELD_ID, 0);
    let f = |v: &[C3]| v[0] * v[1] * v[2] + v[1] * v[1] + v[2];
    let (rounds, point, finals) = hz::prove_rounds(tabs, 3, &f, &mut ch);
    let flat = |v: &[C3]| e3_hex(&v.iter().map(|&c| of_c(c)).collect::<Vec<_>>());
    o.push_str(&format!(
        "ROUNDS f=v0*v1*v2+v1^2+v2 d=3 rounds={} point={} finals={} digest={}\n",
        flat(&rounds.concat()),
        flat(&point),
        flat(&finals),
        hex(&ch.digest())
    ));
    let mut ch = chain_for(C3::FIELD_ID, 0);
    let (pr, zf) = hz::prove_ft(&kat_ft_leaves(), 3, None, &mut ch);
    let mut s = Ser(Vec::new());
    s.ft(&pr);
    o.push_str(&format!("FT trees=2 depth=3 proof={} z={} digest={}\n", hex(&s.0), flat(&zf), hex(&ch.digest())));
    for (name, st, wits, rws, ew) in gate_cases() {
        let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, false);
        assert_eq!(r.verdict, Ok(()), "reference honest {name}");
        o.push_str(&format!("LAYER {name} bytes={} sha256={} digest={}\n", r.bytes.len(), sha(&r.bytes), hex(&r.digest)));
    }
    o
}

fn kat_field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split(' ').find_map(|w| w.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("{key} in {line}"))
}

/// With `FASR_AK3_KAT_OUT` set, the gate test writes the KAT and stops.
fn ak3_kat_gen(out: &str) {
    let t = kat_text();
    std::fs::write(out, &t).expect("write KAT");
    println!("AK3_KAT_GEN {out} sha256={} lines={}", sha(t.as_bytes()), t.lines().count());
}

/// Primitives vs KAT, then per case: bytes, digest, KAT and D2 ACCEPT.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_engine_and_cast_layer_byte_gate() {
    if let Ok(out) = std::env::var("FASR_AK3_KAT_OUT") {
        ak3_kat_gen(&out);
        return;
    }
    if let Ok(out) = std::env::var("FASR_AK3_KAT2_OUT") {
        let t = kat2_text();
        std::fs::write(&out, &t).expect("write KAT2");
        println!("AK3_KAT2_GEN {out} sha256={} lines={}", sha(t.as_bytes()), t.lines().count());
        return;
    }
    let text = std::fs::read_to_string(kat_path()).expect("KAT file");
    let got = sha(text.as_bytes());
    println!("AK3_KAT file={} sha256={got}", kat_path().display());
    if std::env::var_os("FASR_AK3_KAT_UNPINNED").is_some() {
        println!("AK3_KAT UNPINNED development run: not gate evidence");
    } else {
        assert_eq!(got, KAT_SHA256, "KAT file differs from the pinned sha256");
    }
    let line = |p: &str| text.lines().find(|l| l.starts_with(p)).unwrap_or_else(|| panic!("KAT {p}"));
    let eng = Eng::new().expect("engine");
    let z: Vec<E3> = kat_eq_point().into_iter().map(of_c).collect();
    let eqd = eng.download(&eng.eq(&z).unwrap()).unwrap();
    assert_eq!(e3_hex(&eqd), kat_field(line("EQ "), "out"), "eq table");
    println!("AK3_PRIM eq EQUAL");
    let (codes, pz, m) = kat_push_input();
    let e = eng.eq(&pz.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
    let y = eng.download(&eng.push(&e, &eng.upload(&codes).unwrap(), m).unwrap()).unwrap();
    assert_eq!(e3_hex(&y), kat_field(line("PUSH "), "out"), "pushforward");
    println!("AK3_PRIM push EQUAL");
    // Rounds: v0 v1 v2 + v1^2 + v2 on 3 tables of 16.
    let tabs = kat_rounds_tabs();
    let mut sc = Sc::new(&eng, 3, 16).unwrap();
    for (k, t) in tabs.iter().enumerate() {
        let d = eng.upload_tab(&t.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
        sc.set(&eng, k, &d).unwrap();
    }
    let f = Poly::<C3>::v(0).mul(&Poly::v(1)).mul(&Poly::v(2)).add(&Poly::v(1).mul(&Poly::v(1))).add(&Poly::v(2));
    let mut ch = chain_for(C3::FIELD_ID, 0);
    let (rounds, point, finals) = dev_rounds(&eng, sc, &f, 3, &mut ch).unwrap();
    let flat = |v: &[C3]| e3_hex(&v.iter().map(|&c| of_c(c)).collect::<Vec<_>>());
    let l = line("ROUNDS ");
    assert_eq!(flat(&rounds.concat()), kat_field(l, "rounds"), "round sums");
    assert_eq!(flat(&point), kat_field(l, "point"));
    assert_eq!(flat(&finals), kat_field(l, "finals"));
    assert_eq!(hex(&ch.digest()), kat_field(l, "digest"));
    println!("AK3_PRIM rounds EQUAL");
    let lv = kat_ft_leaves();
    let mut leaves = eng.tab(2 * 2 * 8).unwrap();
    for (t, (p, q)) in lv.iter().enumerate() {
        let pd = eng.upload_tab(&p.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
        let qd = eng.upload_tab(&q.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
        let (pp, qp) = (at(&mut leaves, 16 * t).unwrap(), at(&mut leaves, 16 * t + 8).unwrap());
        eng.lincomb_into(&[(pd.ptr(), ONE)], 8, pp).unwrap();
        eng.lincomb_into(&[(qd.ptr(), ONE)], 8, qp).unwrap();
    }
    let mut ch = chain_for(C3::FIELD_ID, 0);
    let (pr, zf) = dev_ft::<C3, _>(&eng, leaves, 2, 3, None, &mut ch).unwrap();
    let mut s = Ser(Vec::new());
    s.ft(&pr);
    let l = line("FT ");
    assert_eq!(hex(&s.0), kat_field(l, "proof"), "fraction tree");
    assert_eq!(flat(&zf), kat_field(l, "z"));
    assert_eq!(hex(&ch.digest()), kat_field(l, "digest"));
    println!("AK3_PRIM ft EQUAL");
    let text2 = std::fs::read_to_string(kat2_path()).expect("KAT2 file");
    let got2 = sha(text2.as_bytes());
    println!("AK3_KAT2 file={} sha256={got2}", kat2_path().display());
    if std::env::var_os("FASR_AK3_KAT_UNPINNED").is_none() {
        assert_eq!(got2, KAT2_SHA256, "KAT2 file differs from the pinned sha256");
    }
    let line2 = |p: &str| text2.lines().find(|l| l.starts_with(p)).unwrap_or_else(|| panic!("KAT2 {p}"));
    // Rounds with several y columns per thread.
    let monos = Poly::<C3>(kat2_rounds_poly());
    let mut sc = Sc::new(&eng, 10, 1 << 13).unwrap();
    for (k, t) in kat2_rounds_tabs().iter().enumerate() {
        let d = eng.upload_tab(&t.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
        sc.set(&eng, k, &d).unwrap();
    }
    let mut ch = chain_for(C3::FIELD_ID, 0);
    let (rounds, point, finals) = dev_rounds(&eng, sc, &monos, 3, &mut ch).expect("dev_rounds");
    let l = line2("ROUNDS2 ");
    assert_eq!(flat(&rounds.concat()), kat_field(l, "rounds"), "rounds2 sums");
    assert_eq!(flat(&point), kat_field(l, "point"));
    assert_eq!(flat(&finals), kat_field(l, "finals"));
    assert_eq!(hex(&ch.digest()), kat_field(l, "digest"));
    println!("AK3_PRIM rounds2 EQUAL");
    let (codes, pz, m) = kat2_push_input();
    let e = eng.eq(&pz.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
    let y = eng.download(&eng.push(&e, &eng.upload(&codes).unwrap(), m).unwrap()).unwrap();
    assert_eq!(e3_hex(&y), kat_field(line2("PUSH2 "), "out"), "pushforward, 4 blocks");
    println!("AK3_PRIM push2 EQUAL");
    let (lt, lcs, ln) = kat2_lc_input();
    let ltabs: Vec<Tab> =
        lt.iter().map(|t| eng.upload_tab(&t.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap()).collect();
    let parts: Vec<(&Tab, E3)> = ltabs.iter().zip(&lcs).map(|(t, &c)| (t, of_c(c))).collect();
    let lo = eng.download(&eng.lincomb(&parts, ln).unwrap()).unwrap();
    assert_eq!(e3_hex(&lo), kat_field(line2("LC33 "), "out"), "lincomb of 33 parts");
    println!("AK3_PRIM lc33 EQUAL");
    for (m, ln) in KAT2_PUSHF {
        let init: Vec<C3> = pts(90, m);
        let mut out = eng.upload_tab(&init.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
        let mut acc = eng.zeroed(6 * m).unwrap();
        for k in 0..2 {
            let (codes, pz, beta) = kat2_pushf_input(m, ln, k);
            let e = eng.eq(&pz.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).unwrap();
            let idx = eng.upload(&codes).unwrap();
            eng.push_fold(e.ptr(), e.n, &idx, m, of_c(beta), &mut acc, &mut out).unwrap();
        }
        let got = eng.download(&out).unwrap();
        let l = text2.lines().find(|l| l.starts_with(&format!("PUSHF m={m} "))).expect("KAT2 PUSHF");
        assert_eq!(e3_hex(&got), kat_field(l, "out"), "push_fold m={m}");
        println!("AK3_PRIM pushf m={m} EQUAL");
    }
    drop(eng);
    let mut n = 0;
    for (name, st, wits, rws, ew) in gate_cases() {
        let dev = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        let rf = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, false);
        let l = line(&format!("LAYER {name} "));
        assert_eq!(dev.verdict, Ok(()), "{name}: D2 verifier refused the device proof");
        assert_eq!(dev.bytes, rf.bytes, "{name}: proof bytes differ from the reference");
        assert_eq!(dev.digest, rf.digest, "{name}: transcript digest differs");
        assert_eq!(sha(&dev.bytes), kat_field(l, "sha256"), "{name}: KAT proof sha");
        assert_eq!(hex(&dev.digest), kat_field(l, "digest"), "{name}: KAT digest");
        println!(
            "AK3_GATE {name} bytes={} sha256={} digest={} verify=ACCEPT EQUAL",
            dev.bytes.len(),
            sha(&dev.bytes),
            hex(&dev.digest)
        );
        n += 1;
    }
    println!("AK3_GATE_PASS cases={n}");
}

/// fasr-arith 3.2 classes through the device prover, at the named sites.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_cast_forgeries_are_refused_at_k3() {
    let (a, b) = (sat22(), nonsat22());
    let t = t22();
    let st_b = layer(vec![b.clone()], RT_T);
    let st_a = layer(vec![a.clone()], RT_T);
    let st_ab = layer(vec![a.clone(), b.clone()], RT_T);
    let bf = inst_n(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL, NV);
    let st_bf = layer(vec![bf.clone()], RT_T);
    let ws_bf = [0, 255, -255, 256, 257, -256, 1 << 40, -(1 << 40), (1 << 62) - 1];
    let lomax = a.table.rows[0x7F].lo as i128;
    let mut cases: Vec<(String, LayerStmt, Vec<CastWitness>, Cheat, Site)> = Vec::new();
    let one = |name: String, st: &LayerStmt, w: Vec<CastWitness>, site: Site| (name, st.clone(), w, Cheat::default(), site);
    // Binade edges (every edge of 1..16 and the top row), both signs.
    let tb = b.table.clone();
    let mut edges: Vec<usize> = (1..16).map(|e| 8 * e).collect();
    edges.push(0x7F);
    for e in edges {
        let lo = tb.rows[e].lo as i128;
        let hi_below = tb.rows[e - 1].hi as i128;
        cases.push(one(format!("binade w = LO[{e:#04x}] claimed {:#04x}", e - 1), &st_b, vec![wit(&b, &[lo], &[(0, e - 1)])], Site::RangeIdentity));
        cases.push(one(format!("binade w = HI[{:#04x}] claimed {e:#04x}", e - 1), &st_b, vec![wit(&b, &[hi_below], &[(0, e)])], Site::RangeIdentity));
        cases.push(one(format!("binade w = -LO[{e:#04x}] claimed {:#04x}", 0x80 | (e - 1)), &st_b, vec![wit(&b, &[-lo], &[(0, 0x80 | (e - 1))])], Site::RangeIdentity));
    }
    // Ties and signed zero.
    for (name, w, c) in [
        ("tie w = 4096 claimed 0x00", 4096, 0x00),
        ("tie w = 126976 claimed 0x0F", 126_976, 0x0F),
        ("tie w = -126976 claimed 0x8F", -126_976, 0x8F),
        ("-0: w = -1 claimed +0", -1, 0x00),
        ("+0: w = 0 claimed -0", 0, 0x80),
    ] {
        cases.push(one(name.to_string(), &st_b, vec![wit(&b, &[w], &[(0, c)])], Site::RangeIdentity));
    }
    // Saturation at a non-saturable site (T-5).
    cases.push(one("T-5 w = T + 1 claimed +max".into(), &st_b, vec![wit(&b, &[t + 1], &[(0, 0x7F)])], Site::RangeIdentity));
    cases.push(one("T-5 w = -T - 1 claimed -max".into(), &st_b, vec![wit(&b, &[-t - 1], &[(0, 0xFF)])], Site::RangeIdentity));
    // Field wrap at a saturable site.
    for (name, w, c) in [
        ("wrap w = LO[+max] + 2^62 claimed +max", lomax + (1 << 62), 0x7F),
        ("wrap w = (p - 1)/2 claimed +max", ((P - 1) / 2) as i128, 0x7F),
        ("wrap w = -(p - 1)/2 claimed +max", -(((P - 1) / 2) as i128), 0x7F),
    ] {
        cases.push(one(name.to_string(), &st_a, vec![wit(&a, &[w], &[(0, c)])], Site::RangeIdentity));
    }
    // bf16 tie.
    cases.push(one("bf16 tie 257 claimed 0x3880".into(), &st_bf, vec![wit(&bf, &ws_bf, &[(4, 0x3880)])], Site::RangeIdentity));
    // Saturation with a lying prologue root.
    cases.push((
        "T-5 w = T + 1 with a lying range root".into(),
        st_ab.clone(),
        vec![wit(&a, &[5], &[]), wit(&b, &[t + 1], &[(0, 0x7F)])],
        Cheat { lie_range_root: true, ..Cheat::default() },
        Site::FtLayerRelation,
    ));
    // Legs from another row.
    let mut fw = wit(&b, &[126_976], &[(0, 0x0F)]);
    let mut lc = fw.codes.clone();
    lc[0] = 0x10;
    fw.leg_codes = Some(lc);
    cases.push(one("tie claimed 0x0F, legs from row 0x10".into(), &st_ab, vec![wit(&a, &[5], &[]), fw], Site::ScRoundSum));
    let mut n = 0;
    let mut kills = 0;
    for (name, st, wits, cheat, site) in &cases {
        let dev = run_with(st, wits, *cheat, None, true);
        let rf = run_with(st, wits, *cheat, None, false);
        println!("FORGERY_AK3 {name}: device {:?} at {}, reference {:?}", dev.verdict, dev.place, rf.verdict);
        assert_eq!(dev.verdict, Err(Some(*site)), "{name}: device path");
        assert_eq!(rf.verdict, Err(Some(*site)), "{name}: reference path");
        assert_eq!(dev.place, rf.place, "{name}: refusal place");
        assert_eq!(dev.bytes, rf.bytes, "{name}: forged proof bytes differ");
        n += 1;
    }
    // Changed messages and commitments of an honest device proof.
    let honest = vec![wit(&a, &[5, -9, 1 << 33], &[]), wit(&b, &[126_976, -1], &[])];
    assert_eq!(run_with(&st_ab, &honest, Cheat::default(), None, true).verdict, Ok(()));
    let onec = C3::from(1u64);
    type BoxT = Box<dyn Fn(&mut LayerProof<C3>, &mut Vec<CastClaim<C3>>, &mut LayerStmt)>;
    let tampers: Vec<(&str, BoxT, Site)> = vec![
        ("changed sc/round in the cast body", Box::new(move |p, _, _| p.casts[0].rounds[1][0] += onec), Site::ScRoundSum),
        ("changed ft/children in the prologue", Box::new(move |p, _, _| p.prologue[0].layers[2].children[3][1] += onec), Site::FtLayerRelation),
        ("changed sc/finals in the cast body (w)", Box::new(move |p, _, _| p.casts[1].finals[0] += onec), Site::CastFinal),
        ("changed cast/claim y", Box::new(move |_, c, _| c[1].y += onec), Site::ScRoundSum),
        ("changed ls/root", Box::new(move |p, _, _| p.y_roots[0][5] ^= 1), Site::ScRoundSum),
        ("changed sc/slot_vals at zeta", Box::new(move |p, _, _| p.y_vals_zeta[0][2] += onec), Site::YTabLeafP),
        ("changed sc/slot_vals at the IP end", Box::new(move |p, _, _| p.ip[0].slot_vals[0] += onec), Site::IpSlotCombine),
        ("changed ft/roots in the epilogue", Box::new(move |p, _, _| p.epilogue[0].roots[0][0] += onec), Site::FtLayerRelation),
        ("changed c2 of an epilogue ft/children", Box::new(move |p, _, _| {
            let x = p.epilogue[0].layers[1].children[0][2];
            p.epilogue[0].layers[1].children[0][2] = x + C3::new(B::from(0u64), B::from(0u64), B::from(1u64));
        }), Site::FtLayerRelation),
    ];
    for (name, t, site) in tampers {
        let r = run_with(&st_ab, &honest, Cheat::default(), Some(&*t), true);
        println!("FORGERY_AK3 {name}: device {:?}", r.verdict);
        assert_eq!(r.verdict, Err(Some(site)), "{name}");
        n += 1;
    }
    // A changed commitment fails its opening (device proof, oracle tampered);
    // kill check: with that opening check off, the same proof is accepted.
    let ri = req4();
    let st_abr = layer_r(vec![a.clone(), b.clone()], vec![ri.clone()]);
    let rws = vec![rwit(&ri, &req4_z(), &[])];
    for (id, site) in [
        (CommitId::CastStack(0), Site::CastOpen),
        (CommitId::Code(NV as usize), Site::CodeOpen),
        (CommitId::Mr, Site::MrOpen),
        (CommitId::Y(TYPE_FP8), Site::YOpen),
        (CommitId::Req(0), Site::ReqOpen),
    ] {
        for kill in [false, true] {
            let mut ph = phase1(&st_abr, &honest, &rws);
            let claims = claims_for::<C3>(&st_abr, &honest);
            let rclaims = req_claims_for::<C3>(&st_abr, &rws);
            let mut pch = chain_for(C3::FIELD_ID, 0);
            absorb_p2(&st_abr, &ph, &mut pch);
            let mut eng = Eng::new().unwrap();
            let proof = prove_layer_dev(
                &mut eng, &st_abr, &mut ph, &honest, &rws, None, &claims, &rclaims, &[], Cheat::default(), &mut pch,
            )
            .unwrap();
            ph.oracle.msgs.get_mut(&id).unwrap().0[1] += B::from(1u64);
            let mut vch = chain_for(C3::FIELD_ID, 0);
            absorb_p2(&st_abr, &ph, &mut vch);
            clear_reject();
            let _g = kill.then(|| mutate(site));
            let r = verify_cast_layer(&st_abr, &claims, &rclaims, &proof, &mut vch, &mut ph.oracle);
            if kill {
                println!("KILL_AK3 {site:?} off, changed commitment {id:?}: accepted {}", r.is_some());
                assert!(r.is_some(), "{id:?}: with {site:?} off the changed commitment passes");
                kills += 1;
            } else {
                println!("FORGERY_AK3 changed commitment {id:?}: refused at {:?}", last_reject());
                assert!(r.is_none());
                assert_eq!(last_reject(), Some(site), "{id:?}");
                n += 1;
            }
        }
    }
    // Kill checks of cheat classes through the device prover: with the site
    // off, the device proof of the forged witness is accepted.
    {
        let _g = mutate(Site::RangeIdentity);
        let r = run_with(&st_b, &[wit(&b, &[t + 1], &[(0, 0x7F)])], Cheat::default(), None, true);
        println!("KILL_AK3 RangeIdentity off, T-5 w = T + 1 claimed +max: {:?}", r.verdict);
        assert_eq!(r.verdict, Ok(()));
        let r = run_with(&st_b, &[wit(&b, &[4096], &[(0, 0x00)])], Cheat::default(), None, true);
        println!("KILL_AK3 RangeIdentity off, tie w = 4096 claimed 0x00: {:?}", r.verdict);
        assert_eq!(r.verdict, Ok(()));
        kills += 2;
    }
    n += req_forgeries(&mut kills);
    n += exp_forgeries(&mut kills);
    n += exp_message_tampers();
    n += statement_screens();
    println!("AK3_KILL_PASS kills={kills}");
    println!("AK3_FORGERY_PASS refused={n}");
}

/// The form-H requant classes through the device and reference provers.
fn req_forgeries(kills: &mut usize) -> usize {
    let a = sat22();
    let ri = req4();
    let st = layer_r(vec![a.clone()], vec![ri.clone()]);
    let w = vec![wit(&a, &[5], &[])];
    let half_p = ((P - 1) / 2) as i128;
    let mut n = 0;
    let both = |name: &str, rws: &[ReqWitness], cheat: Cheat, tamper: Option<Tamper>, site: Site| {
        let dev = run_full(&st, &w, rws, cheat, tamper, true);
        let rf = run_full(&st, &w, rws, cheat, tamper, false);
        println!("FORGERY_AK3 req {name}: device {:?} at {}, reference {:?}", dev.verdict, dev.place, rf.verdict);
        assert_eq!(dev.verdict, Err(Some(site)), "{name}: device path");
        assert_eq!(rf.verdict, Err(Some(site)), "{name}: reference path");
        assert_eq!(dev.place, rf.place, "{name}: refusal place");
        assert_eq!(dev.bytes, rf.bytes, "{name}: forged proof bytes differ");
    };
    let honest = vec![rwit(&ri, &req4_z(), &[])];
    assert_eq!(run_full(&st, &w, &honest, Cheat::default(), None, true).verdict, Ok(()));
    for (name, x, s) in [("sigma = 0 at z = -D/2 (D = 6)", 0, 0), ("sigma = 1 at z = +D/2 (D = 2^14)", 13, 1)] {
        both(name, &[rwit(&ri, &req4_z(), &[(x, s, 0)])], Cheat::default(), None, Site::RangeIdentity);
        n += 1;
    }
    // A sigma flip at m = 0 with |z| < D/2 is not a forgery (q = 0 either way).
    let flip = vec![rwit(&ri, &req4_z(), &[(2, 1, 0)])];
    assert_eq!(run_full(&st, &w, &flip, Cheat::default(), None, true).verdict, Ok(()));
    let cases: Vec<(&str, usize, Option<i128>, u64, u64)> = vec![
        ("q = 0 for z = -4, D = 7 (true -1)", 6, None, 1, 0),
        ("tie z = 3, D = 6 rounded away (q = 1)", 1, None, 0, 1),
        ("q = 2^13 for the top z, D = 7", 7, None, 0, 1 << QB_T),
        ("field wrap: z = (p-1)/2 claimed q = 2^13 - 1", 9, Some(half_p), 0, (1 << QB_T) - 1),
        ("field wrap: z = -(p-1)/2 claimed q = 2^13 - 1", 9, Some(-half_p), 0, (1 << QB_T) - 1),
    ];
    for (name, x, zx, s, m) in cases {
        let mut z = req4_z();
        if let Some(v) = zx {
            z[x] = v;
        }
        both(name, &[rwit(&ri, &z, &[(x, s, m)])], Cheat::default(), None, Site::RangeIdentity);
        n += 1;
    }
    both("prover absorbs req/params with qb = 12", &honest, Cheat { req_params_qb: Some(12), ..Cheat::default() }, None, Site::ScRoundSum);
    n += 1;
    let mut d2 = ri.d.clone();
    d2[0] = 8;
    let rw = req_witness(&ri, RT_T, &req4_z(), &d2, &|_, z, d| honest_sigma_m(z, d));
    both("prover uses D = 8 after P2 absorbed 6", &[rw], Cheat::default(), None, Site::ReqFinal);
    n += 1;
    {
        let _g = mutate(Site::RangeIdentity);
        let r = run_full(&st, &w, &[rwit(&ri, &req4_z(), &[(6, 1, 0)])], Cheat::default(), None, true);
        println!("KILL_AK3 RangeIdentity off, requant q = 0 for z = -4, D = 7: {:?}", r.verdict);
        assert_eq!(r.verdict, Ok(()));
        *kills += 1;
    }
    let onec = C3::from(1u64);
    type BoxT = Box<dyn Fn(&mut LayerProof<C3>, &mut Vec<CastClaim<C3>>, &mut LayerStmt)>;
    let tampers: Vec<(&str, BoxT, Site)> = vec![
        ("statement qb = RT (m_hi width 0), in-layer only", Box::new(|_, _, s| s.reqs[0].p.qb = RT_T), Site::ReqParams),
        ("statement dmb = 33, in-layer only", Box::new(|_, _, s| s.reqs[0].p.dmb = 33), Site::ReqParams),
        ("statement D = 0, in-layer only", Box::new(|_, _, s| s.reqs[0].d[0] = 0), Site::ReqDenom),
        ("statement D = 2^dmb + 1, in-layer only", Box::new(|_, _, s| s.reqs[0].d[3] = (1 << DMB_T) + 1), Site::ReqDenom),
        ("changed sc/finals sigma", Box::new(move |p, _, _| p.reqs[0].finals[0] += onec), Site::ReqFinal),
        ("changed requant sc/round", Box::new(move |p, _, _| p.reqs[0].rounds[2][1] += onec), Site::ScRoundSum),
        ("changed c2 of a requant sc/round", Box::new(move |p, _, _| {
            p.reqs[0].rounds[1][2] += C3::new(B::from(0u64), B::from(0u64), B::from(1u64));
        }), Site::ScRoundSum),
    ];
    // "in-layer only": P2 absorbs the honest statement; only verify_layer
    // sees the changed one, so these test the in-layer screens, not P2.
    for (name, t, site) in tampers {
        let r = run_full(&st, &w, &honest, Cheat::default(), Some(&*t), true);
        println!("FORGERY_AK3 req {name}: device {:?}", r.verdict);
        assert_eq!(r.verdict, Err(Some(site)), "{name}");
        n += 1;
    }
    n
}

// ---------------------------------------------------------------------------
// Exp statements and witnesses (test scaffolding, the shapes of the D2 exp
// tests: LB 4, HB 2, span 5, frac 3).
// ---------------------------------------------------------------------------

const LB_T: u32 = 4;
const HB_T: u32 = 2;

pub(super) fn ex_layer(heads: usize, log_s: usize, depth: usize) -> ExpLayer {
    ExpLayer {
        log_s,
        depth,
        lb: LB_T,
        hb: HB_T,
        span: 5,
        frac: 3,
        max_d: 1 << 20,
        tab: (0..1u64 << LB_T).map(|j| B::from(64 - 3 * j)).collect(),
        d: vec![Vec::new(); heads],
    }
}

fn rnd(seed: u64, k: u64) -> u64 {
    let x = seed.wrapping_add(k).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    x ^ (x >> 31)
}

/// `D_b[r]` = the row sums of `e` (the statement follows the witness).
fn set_d(ex: &mut ExpLayer, ew: &ExpWitness) {
    let blocks = ex.blocks();
    ex.d = ew
        .heads
        .iter()
        .map(|hw| {
            blocks
                .iter()
                .zip(&hw.blocks)
                .map(|(&blk, bw)| {
                    let (nr, nc, _) = blk;
                    let e = exp_prove::block_e(blk, bw);
                    (0..1usize << nr).map(|r| (0..1usize << nc).map(|c| canon(e[(r << nc) + c])).sum()).collect()
                })
                .collect()
        })
        .collect();
}

/// Per row 1 attained column; unmasked `u < OFF`, masked `u >= OFF`.
pub(super) fn honest(ex: &mut ExpLayer, seed: u64) -> ExpWitness {
    let off = 1u64 << ex.span;
    let mask = (1u64 << ex.lb) - 1;
    let mut heads = Vec::new();
    for h in 0..ex.heads() {
        let s = 1usize << ex.log_s;
        let smax: Vec<B> = (0..s).map(|r| B::from(100 + rnd(seed, (h * 1000 + r) as u64) % 50)).collect();
        let mut blocks = Vec::new();
        for (nr, nc, row_lo) in ex.blocks() {
            let n = nr + nc;
            let mut bw = ExpBlockWit {
                lo: vec![0; 1 << n],
                hi: vec![0; 1 << n],
                att: vec![0; 1 << n],
                a: vec![B::from(0u64); 1 << n],
                bz: vec![B::from(0u64); 1 << n],
            };
            for r in 0..1usize << nr {
                let row = row_lo + r;
                let star = (rnd(seed, (h * 7919 + row) as u64) as usize) % (row + 1);
                for c in 0..1usize << nc {
                    let x = (r << nc) + c;
                    let k = (h * 100_000 + row * 100 + c) as u64;
                    let u = if c > row {
                        off + rnd(seed, k) % off
                    } else if c == star {
                        0
                    } else {
                        1 + rnd(seed, k) % (off - 1)
                    };
                    bw.lo[x] = u & mask;
                    bw.hi[x] = u >> ex.lb;
                    bw.att[x] = (c == star) as u64;
                    bw.a[x] = ex.tab[(u & mask) as usize];
                    bw.bz[x] = B::from((u >> ex.lb == 0) as u64);
                }
            }
            blocks.push(bw);
        }
        heads.push(ExpHeadWit { smax, blocks });
    }
    let ew = ExpWitness { heads };
    set_d(ex, &ew);
    ew
}

pub(super) fn exp_claims<C: ChallengeField>(ex: &ExpLayer, ew: &ExpWitness) -> Vec<CastClaim<C>> {
    ew.heads
        .iter()
        .enumerate()
        .map(|(h, hw)| {
            let r_out = pts(300 + h as u64, 2 * ex.log_s);
            let dense: Vec<C> = exp_prove::dense_e(ex, hw).into_iter().map(C::from_base).collect();
            CastClaim { y: hz::mle(&dense, &r_out), r_out }
        })
        .collect()
}

fn stmt(ex: ExpLayer, policy: u8) -> LayerStmt {
    LayerStmt { layer: 2, rt: RT_T, policy, casts: Vec::new(), reqs: Vec::new(), exp: Some(ex), c2p: false, version: 2 }
}

pub(super) fn std_slice() -> (LayerStmt, ExpWitness) {
    let mut ex = ex_layer(2, 3, 1);
    let ew = honest(&mut ex, 11);
    (stmt(ex, 0), ew)
}

fn restate(st: &LayerStmt, ew: &ExpWitness) -> LayerStmt {
    let mut st = st.clone();
    set_d(st.exp.as_mut().unwrap(), ew);
    st
}

/// First unmasked, unattained position of block `b`, head 0, by `hi > 0`.
fn find_pos(st: &LayerStmt, ew: &ExpWitness, b: usize, want_hi: bool) -> usize {
    let blk = st.exp.as_ref().unwrap().blocks()[b];
    let mm = exp_prove::mask_col(blk);
    let bw = &ew.heads[0].blocks[b];
    (0..bw.lo.len())
        .find(|&x| canon(mm[x]) == 0 && (bw.hi[x] > 0) == want_hi && bw.att[x] == 0)
        .expect("a position of that kind")
}

/// 2 heads of exp, 2 casts and 2 requant heads in one slice.
fn mixed_slice() -> (LayerStmt, Vec<CastWitness>, Vec<ReqWitness>, ExpWitness) {
    let mut ex = ex_layer(2, 3, 1);
    let ew = honest(&mut ex, 23);
    let mk = |kind: u8, mode: u8| inst_n(kind, 0, fp8q(22, 1), mode, 4);
    let casts = vec![mk(cast_kind::N1_WIDE, WMODE_COMMITTED), mk(cast_kind::X3, WMODE_VIRTUAL)];
    let reqs: Vec<ReqInst> = (0..2)
        .map(|h| ReqInst {
            p: ReqParams {
                head: h as u16,
                out_frac: 20,
                num_frac: 22,
                dmb: DMB_T,
                qb: QB_T,
                n_vars: 4,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars: 3,
            d: ex.d_rows(h),
        })
        .collect();
    let wits: Vec<CastWitness> = casts
        .iter()
        .map(|c| {
            let w: Vec<i128> = (0..16).map(|x| (x as i128 - 7) * 977).collect();
            let codes: Vec<usize> = w.iter().map(|&v| c.table.codes_of(v)[0]).collect();
            CastWitness { w: w.iter().map(|&v| embed_i128(v)).collect(), codes, leg_codes: None }
        })
        .collect();
    let rws: Vec<ReqWitness> = reqs
        .iter()
        .map(|ri| {
            let z: Vec<i128> = (0..16).map(|x| (x as i128) * 37 - 300).collect();
            req_witness(ri, RT_T, &z, &ri.d, &|_, z, d| honest_sigma_m(z, d))
        })
        .collect();
    let st = LayerStmt { layer: 2, rt: RT_T, policy: 0, casts, reqs, exp: Some(ex), c2p: false, version: 2 };
    (st, wits, rws, ew)
}

/// The exp classes through the device and reference provers.
fn exp_forgeries(kills: &mut usize) -> usize {
    let (st, ew) = std_slice();
    assert_eq!(run_x(&st, &[], &[], Some(&ew), Cheat::default(), None, true).verdict, Ok(()));
    let mut n = 0;
    let both = |name: &str, st: &LayerStmt, ew: &ExpWitness, cheat: Cheat, site: Site| {
        let dev = run_x(st, &[], &[], Some(ew), cheat, None, true);
        let rf = run_x(st, &[], &[], Some(ew), cheat, None, false);
        println!("FORGERY_AK3 exp {name}: device {:?} at {}, reference {:?}", dev.verdict, dev.place, rf.verdict);
        assert_eq!(dev.verdict, Err(Some(site)), "{name}: device path");
        assert_eq!(rf.verdict, Err(Some(site)), "{name}: reference path");
        assert_eq!(dev.place, rf.place, "{name}: refusal place");
        assert_eq!(dev.bytes, rf.bytes, "{name}: forged proof bytes differ");
    };
    // Wrong value: A = TabExp[lo] + 1 at hi = 0 (X7 TabExp DS round 1).
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 1, false);
    fw.heads[0].blocks[1].a[x] += B::from(1u64);
    both("A = TabExp[lo] + 1", &restate(&st, &fw), &fw, Cheat::default(), Site::ScRoundSum);
    n += 1;
    // Wrong value: Bz = 1 at hi > 0.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 0, true);
    fw.heads[0].blocks[0].bz[x] = B::from(1u64);
    both("Bz = 1 at hi > 0", &restate(&st, &fw), &fw, Cheat::default(), Site::ExpHiZero);
    n += 1;
    // Wrong index: lo >= 2^LB with hi = 0.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 1, true);
    let bw = &mut fw.heads[0].blocks[1];
    let u = bw.lo[x] + (bw.hi[x] << LB_T);
    bw.lo[x] = u;
    bw.hi[x] = 0;
    bw.a[x] = st.exp.as_ref().unwrap().tab[(u % (1 << LB_T)) as usize];
    bw.bz[x] = B::from(1u64);
    both("index lo >= 2^LB", &restate(&st, &fw), &fw, Cheat::default(), Site::ExpLsIdentity);
    n += 1;
    // Wrong index: hi + 2^HB.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 0, true);
    fw.heads[0].blocks[0].hi[x] += 1 << HB_T;
    both("index hi >= 2^HB", &st, &fw, Cheat::default(), Site::ExpLsIdentity);
    n += 1;
    // Wrong index: lo + 1 inside the table, A kept.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 1, false);
    fw.heads[0].blocks[1].lo[x] += 1;
    both("index lo + 1, A kept", &st, &fw, Cheat::default(), Site::ScRoundSum);
    n += 1;
    // Pushforwards off by one, split, order, weight point.
    let d = Cheat::default();
    for (name, c, site) in [
        ("Y_lo[3] + 1", Cheat { exp_y_add: Some((3, 1, false)), ..d }, Site::ExpLsIdentity),
        ("Y_hi[0] + 1", Cheat { exp_y_add: Some((0, 1, true)), ..d }, Site::ExpLsIdentity),
        ("Y_hi[1] + 1", Cheat { exp_y_add: Some((1, 1, true)), ..d }, Site::ExpLsIdentity),
        ("Y_lo from lo + 1", Cheat { exp_y_shift: true, ..d }, Site::ExpLsIdentity),
        ("split v_0 + 1", Cheat { exp_split_add: Some((0, 0, 1)), ..d }, Site::ExpSplit),
        ("split v_1 + 5, v_0 - 5", Cheat { exp_split_add: Some((1, 1, 5)), exp_split_balance: true, ..d }, Site::ScRoundSum),
        ("claim v + 1, honest split", Cheat { exp_claim_add: Some((0, 1)), ..d }, Site::ExpSplit),
        ("order: challenges before the block stack root", Cheat { exp_order: ExpOrder::IndexRootLate, ..d }, Site::ScRoundSum),
        ("order: gamma_LS before the Y roots", Cheat { exp_order: ExpOrder::GammaBeforeY, ..d }, Site::ScRoundSum),
        ("order: row point before exp/split", Cheat { exp_order: ExpOrder::RowPointBeforeSplit, ..d }, Site::ScRoundSum),
        ("weight point = zero point", Cheat { exp_weight_zero: true, ..d }, Site::ExpLeafP),
    ] {
        both(name, &st, &ew, c, site);
        n += 1;
    }
    // Kill checks: with the named site off, the device proof is accepted.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 0, true);
    fw.heads[0].blocks[0].bz[x] = B::from(1u64);
    let bz_st = restate(&st, &fw);
    let mut fh = ew.clone();
    fh.heads[0].blocks[0].hi[find_pos(&st, &ew, 0, true)] += 1 << HB_T;
    let kc: Vec<(&str, &LayerStmt, &ExpWitness, Cheat, Site)> = vec![
        ("claim v + 1, honest split", &st, &ew, Cheat { exp_claim_add: Some((0, 1)), ..d }, Site::ExpSplit),
        ("Bz = 1 at hi > 0", &bz_st, &fw, d, Site::ExpHiZero),
        ("index hi >= 2^HB", &st, &fh, d, Site::ExpLsIdentity),
    ];
    for (name, s, w, c, site) in kc {
        let _g = mutate(site);
        let r = run_x(s, &[], &[], Some(w), c, None, true);
        println!("KILL_AK3 {site:?} off, exp {name}: {:?} {}", r.verdict, r.place);
        assert_eq!(r.verdict, Ok(()), "{name}: with {site:?} off the forgery passes");
        *kills += 1;
    }
    // 2 classes have a second defence: with the first site off, the IP DS
    // round sums refuse them.
    for (name, c, site) in [
        ("Y_lo[3] + 1", Cheat { exp_y_add: Some((3, 1, false)), ..d }, Site::ExpLsIdentity),
        ("weight point = zero point", Cheat { exp_weight_zero: true, ..d }, Site::ExpLeafP),
    ] {
        let _g = mutate(site);
        let r = run_x(&st, &[], &[], Some(&ew), c, None, true);
        println!("KILL_AK3 {site:?} off, exp {name}: {:?} {} (second defence)", r.verdict, r.place);
        assert_eq!(r.verdict, Err(Some(Site::ScRoundSum)), "{name}");
        assert_eq!(tag_pair(&r.place), "last absorb sc/round, last squeeze ls/ip_batch", "{name}");
    }
    n
}

/// fasr-arith 3.2 "1 changed message": each exp frame of a device proof,
/// 1 at a time; site and place as D2's list, and as the reference proof.
fn exp_message_tampers() -> usize {
    let (st, ew) = std_slice();
    let one = C3::from(1u64);
    fn ep(p: &mut LayerProof<C3>) -> &mut ExpProof<C3> {
        p.exp.as_mut().unwrap()
    }
    type T = Box<dyn Fn(&mut LayerProof<C3>, &mut Vec<CastClaim<C3>>, &mut LayerStmt)>;
    let cases: Vec<(&str, T, Site, &str)> = vec![
        ("exp/claim r_e[0] + 1", Box::new(move |_, cl, _| cl[1].r_out[0] += one), Site::ScRoundSum,
            "last absorb sc/round, last squeeze exp/batch"),
        ("exp/split v_1 of head 1 + 1", Box::new(move |p, _, _| ep(p).heads[1].split[1] += one), Site::ExpSplit,
            "last absorb exp/split, last squeeze sc/slot_point"),
        ("block DS round 2 value 3", Box::new(move |p, _, _| ep(p).heads[0].blocks[1].rounds[2][3] += one), Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/ch"),
        ("block final lo", Box::new(move |p, _, _| ep(p).heads[0].blocks[0].finals[0] += one), Site::ExpFinal,
            "last absorb sc/finals, last squeeze sc/ch"),
        ("block final att", Box::new(move |p, _, _| ep(p).heads[1].blocks[0].finals[2] += one), Site::ExpFinal,
            "last absorb sc/finals, last squeeze sc/ch"),
        ("block final smax_b", Box::new(move |p, _, _| ep(p).heads[1].blocks[1].finals[5] += one), Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/claim_batch"),
        ("X0 smax final", Box::new(move |p, _, _| ep(p).epi.x0_final += one), Site::SmaxFinal,
            "last absorb sc/finals, last squeeze sc/ch"),
        ("X0 round 0", Box::new(move |p, _, _| ep(p).epi.x0_rounds[0][1] += one), Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/claim_batch"),
        ("Y_lo root byte", Box::new(move |p, _, _| ep(p).epi.y_lo_root[5] ^= 1), Site::ScRoundSum,
            "last absorb sc/round, last squeeze ft/batch"),
        ("Y_hi root byte", Box::new(move |p, _, _| ep(p).epi.y_hi_root[0] ^= 1), Site::ScRoundSum,
            "last absorb sc/round, last squeeze ft/batch"),
        ("Y_lo slot value at zeta", Box::new(move |p, _, _| ep(p).epi.y_lo_zeta[1] += one), Site::ExpTabLeafP,
            "last absorb sc/slot_vals, last squeeze sc/slot_point"),
        ("Y_hi slot value at zeta", Box::new(move |p, _, _| ep(p).epi.y_hi_zeta[0] += one), Site::ExpTabLeafP,
            "last absorb sc/slot_vals, last squeeze ft/layer"),
        ("TabExp DS round", Box::new(move |p, _, _| ep(p).epi.tab_rounds[1][0] += one), Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/ch"),
        ("TabExp final", Box::new(move |p, _, _| ep(p).epi.tab_final += one), Site::ExpIpFinal,
            "last absorb sc/finals, last squeeze sc/ch"),
        ("Y_lo slot value at rho_T", Box::new(move |p, _, _| ep(p).epi.y_lo_rho[0] += one), Site::ExpIpSlotCombine,
            "last absorb sc/slot_vals, last squeeze sc/ch"),
        ("Y_hi slot value at the zero point", Box::new(move |p, _, _| ep(p).epi.y_hi_zero[1] += one), Site::ExpHiZero,
            "last absorb sc/slot_vals, last squeeze sc/slot_point"),
        ("an exp witness-tree root", Box::new(move |p, _, _| p.epilogue[1].roots[0][0] += one), Site::FtLayerRelation,
            "last absorb ft/children, last squeeze ft/batch"),
        ("statement D_b[0] of head 0 + 1, in-layer only", Box::new(move |_, _, s| s.exp.as_mut().unwrap().d[0][0][0] += 1), Site::ScRoundSum,
            "last absorb sc/round, last squeeze exp/batch"),
        ("c2 of the X0 smax final", Box::new(move |p, _, _| {
            ep(p).epi.x0_final += C3::new(B::from(0u64), B::from(0u64), B::from(1u64));
        }), Site::SmaxFinal, "last absorb sc/finals, last squeeze sc/ch"),
        ("c2 of the TabExp final", Box::new(move |p, _, _| {
            ep(p).epi.tab_final += C3::new(B::from(0u64), B::from(0u64), B::from(1u64));
        }), Site::ExpIpFinal, "last absorb sc/finals, last squeeze sc/ch"),
    ];
    let mut n = 0;
    for (name, t, site, pair) in cases {
        let dev = run_xt(&st, &[], &[], Some(&ew), Cheat::default(), Some(&*t), true, true);
        let rf = run_xt(&st, &[], &[], Some(&ew), Cheat::default(), Some(&*t), true, false);
        println!("FORGERY_AK3 exp message {name}: device {:?} at {}", dev.verdict, dev.place);
        assert_eq!(dev.verdict, Err(Some(site)), "{name}: device proof");
        assert_eq!(rf.verdict, Err(Some(site)), "{name}: reference proof");
        assert_eq!(dev.place, rf.place, "{name}: refusal place, device vs reference");
        assert_eq!(tag_pair(&dev.place), pair, "{name}: refusal place vs D2's list");
        n += 1;
    }
    n
}

/// Statement classes on a device proof: the verifier refuses before any
/// event after P2 (no absorb, no squeeze), at the named site.
fn statement_screens() -> usize {
    let (st, ew) = std_slice();
    let mut cases: Vec<(&str, LayerStmt, Site)> = Vec::new();
    let mut s = st.clone();
    s.exp.as_mut().unwrap().d[1][1][2] = 0;
    cases.push(("D = 0", s, Site::ReqDenom));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().d[0][0][0] = (1 << 20) + 1;
    cases.push(("D > max_d", s, Site::ReqDenom));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().max_d = (1 << 32) + 1;
    cases.push(("max_d > 2^32", s, Site::ReqDenom));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().span = 6;
    cases.push(("LB + HB != span + 1", s, Site::Statement));
    let mut s = st.clone();
    {
        let e = s.exp.as_mut().unwrap();
        let mut v = e.tab.to_vec();
        v.pop();
        e.tab = v.into();
    }
    cases.push(("TabExp short", s, Site::Statement));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().d[0].pop();
    cases.push(("a head without its last block", s, Site::Statement));
    let ec = exp_claims::<C3>(st.exp.as_ref().unwrap(), &ew);
    let mut n = 0;
    for (name, bad, site) in cases {
        let mut ph = phase1_x(&st, &[], &[], Some(&ew));
        let mut pch = chain_for(C3::FIELD_ID, 0);
        absorb_p2(&st, &ph, &mut pch);
        let mut eng = Eng::new().expect("engine");
        let pr = prove_layer_dev(&mut eng, &st, &mut ph, &[], &[], Some(&ew), &[], &[], &ec, Cheat::default(), &mut pch).unwrap();
        let mut vch = RecordingChain::new(chain_for(C3::FIELD_ID, 0));
        absorb_p2(&st, &ph, &mut vch);
        let before = vch.events.len();
        clear_reject();
        let r = verify_layer(&bad, &[], &[], &ec, &pr, &mut vch, &mut ph.oracle);
        println!(
            "FORGERY_AK3 statement {name} (in-layer only, P2 honest): refused at {:?}, events after P2 {}",
            last_reject(),
            vch.events.len() - before
        );
        assert!(r.is_none(), "{name}");
        assert_eq!(last_reject(), Some(site), "{name}");
        assert_eq!(vch.events.len(), before, "{name}: refused before any absorb or squeeze");
        n += 1;
    }
    n
}

// ---------------------------------------------------------------------------
// R-SC3 scrub and T-SC1 (side-channel register row k_push; RZK rulings 1.4-1.6).
// ---------------------------------------------------------------------------

/// 1 honest layer per secret set: the launch log, the proof length and the
/// prover's transcript events (kind, tag, payload length).
struct Tsc1 {
    log: Vec<[u32; 4]>,
    proof_len: usize,
    events: Vec<(u8, &'static [u8], usize)>,
}

fn tsc1_run(st: &LayerStmt, wits: &[CastWitness], rws: &[ReqWitness], ew: Option<&ExpWitness>) -> Tsc1 {
    let mut ph = phase1_x(st, wits, rws, ew);
    let claims = claims_for::<C3>(st, wits);
    let rclaims = req_claims_for::<C3>(st, rws);
    let eclaims = match (st.exp.as_ref(), ew) {
        (Some(ex), Some(ew)) => exp_claims::<C3>(ex, ew),
        _ => Vec::new(),
    };
    let mut pch = RecordingChain::new(chain_for(C3::FIELD_ID, st.policy));
    absorb_p2(st, &ph, &mut pch);
    engine::launch_log_start();
    let proof = {
        let mut eng = Eng::new().expect("engine");
        let p = prove_layer_dev(&mut eng, st, &mut ph, wits, rws, ew, &claims, &rclaims, &eclaims, Cheat::default(), &mut pch).unwrap();
        eng.scrub_scratch().expect("scrub the reduce scratch");
        p
    };
    let log = engine::launch_log_take();
    let mut vch = chain_for(C3::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut vch);
    clear_reject();
    let ok = verify_layer(st, &claims, &rclaims, &eclaims, &proof, &mut vch, &mut ph.oracle).is_some();
    assert!(ok, "T-SC1 honest run refused at {:?}", last_reject());
    let events = pch.events.iter().map(|e| (e.kind, e.tag, e.bytes.len())).collect();
    Tsc1 { log, proof_len: proof_bytes(&proof).len(), events }
}

fn log_name(id: u32) -> &'static str {
    engine::LOG_NAMES.iter().find(|x| x.0 == id).map_or("?", |x| x.1)
}

/// 2 secret sets of 1 public shape: cast values, requant numerators, exp
/// scores (and so `D_b`, a published value) differ.
type TscCase = (&'static str, LayerStmt, [(Vec<CastWitness>, Vec<ReqWitness>, Option<ExpWitness>); 2]);

/// Every input of a cast instance, no pad: set 0 positive (0.125 to 2.0),
/// set 1 negative, with +max and -max at a saturable site.
fn tsc_cast_ws(i: &CastInst, set: usize) -> Vec<i128> {
    let t = fp8_t(&i.p.q) as i128;
    let n = 1i128 << i.n();
    (0..n)
        .map(|x| match set {
            0 => (x + 1) << (i.p.q.f - 3),
            _ if i.sat() && x == n - 2 => t + 1,
            _ if i.sat() && x == n - 1 => -(1 << 40),
            _ => -(x + 1) * (t / (n + 1)),
        })
        .collect()
}

/// Requant numerators of set 1: req4_z negated, its 2 zeros moved.
fn tsc_req_z1() -> Vec<i128> {
    req4_z().iter().enumerate().map(|(x, z)| if *z != 0 { -z } else if x < 8 { 7 } else { -6 }).collect()
}

/// T-SC1 input check: per cast instance no input and no code is shared,
/// and the top pushed code differs.
fn tsc_disjoint(name: &str, w: [&[CastWitness]; 2]) -> String {
    let mut out = String::new();
    for (j, (x, y)) in w[0].iter().zip(w[1]).enumerate() {
        let sw = x.w.iter().zip(&y.w).filter(|(a, b)| a == b).count();
        let sc = x.codes.iter().zip(&y.codes).filter(|(a, b)| a == b).count();
        let (m0, m1) = (x.codes.iter().max().copied(), y.codes.iter().max().copied());
        assert_eq!((sw, sc), (0, 0), "{name}: cast {j} shares {sw} inputs, {sc} codes");
        assert_ne!(m0, m1, "{name}: cast {j}: the top pushed code is equal");
        out += &format!(" cast{j}: {} inputs, 0 shared, top code {m0:?} vs {m1:?};", x.w.len());
    }
    out
}

fn tsc1_cases() -> Vec<TscCase> {
    let (a, b) = (sat22(), nonsat22());
    let ri = req4();
    let w = |i: &CastInst, set: usize| wit(i, &tsc_cast_ws(i, set), &[]);
    let (z0, z1) = (req4_z(), tsc_req_z1());
    assert_eq!((z0.len(), z0.iter().zip(&z1).filter(|(a, b)| a == b).count()), (1 << NV, 0), "requant sets share z");
    let mut v: Vec<TscCase> = vec![
        ("casts sat22+nonsat22", layer(vec![a.clone(), b.clone()], RT_T), [
            (vec![w(&a, 0), w(&b, 0)], vec![], None),
            (vec![w(&a, 1), w(&b, 1)], vec![], None),
        ]),
        ("requant req4+sat22", layer_r(vec![a.clone()], vec![ri.clone()]), [
            (vec![w(&a, 0)], vec![rwit(&ri, &req4_z(), &[])], None),
            (vec![w(&a, 1)], vec![rwit(&ri, &tsc_req_z1(), &[])], None),
        ]),
    ];
    let shape = |seed: u64| {
        let mut ex = ex_layer(2, 3, 1);
        let ew = honest(&mut ex, seed);
        (stmt(ex, 0), ew)
    };
    let ((sa, ea), (sb, eb)) = (shape(11), shape(12));
    assert_ne!(sa.exp.as_ref().unwrap().d, sb.exp.as_ref().unwrap().d, "the 2 secrets differ in D_b");
    // The statement carries D_b (published per proof); the 2 runs use their own.
    v.push(("exp_h2_s8 (seeds 11, 12)", sa.clone(), [(vec![], vec![], Some(ea)), (vec![], vec![], Some(eb))]));
    v
}

/// R-SC3 and T-SC1 of the engine, on the device.
#[cfg(all(feature = "cuda_kernels", not(feature = "field_k3")))]
#[test]
fn ak3_stage_roundtrip() {
    // Big copies through the pinned stage: more than 1 chunk each way, odd sizes.
    let eng = Eng::new().expect("engine");
    for words in [(1usize << 17) + 5, 4_194_304 + 3, 9_000_007] {
        let w: Vec<u64> = (0..words as u64).map(|x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15) % P).collect();
        let b = eng.upload_staged(&w).expect("staged upload");
        let back = b.download_on(eng.stream()).expect("download");
        assert_eq!(back, w, "staged upload of {words} words");
        let n = words / 3;
        let t = Tab { buf: eng.upload(&w[..3 * n]).expect("upload"), n };
        let mut got: Vec<u64> = Vec::new();
        let mut next = 0usize;
        eng.download_chunks(&t, |first, ws| {
            assert_eq!(first, next, "chunk order");
            next += ws.len() / 3;
            got.extend_from_slice(ws);
        })
        .expect("chunked download");
        assert_eq!((next, &got[..]), (n, &w[..3 * n]), "chunked download of {n} entries");
    }
    println!("AK3_STAGE_PASS sizes=3");
}

#[cfg(any(feature = "gk_test", feature = "field_k3"))]
#[test]
fn ak3_pool_gate() {
    // Counters and the launch log are process-wide: hold the write side of the test lock (A1 row 18).
    let _hooks = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    use crate::gpu1to1::ak3::scrub_test;
    let n = 1usize << 20;
    let secret: Vec<u64> = (0..n as u64).map(|x| (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) % P) | 1).collect();
    let nz_of = |b: &DevBuf<u64>, s: engine::Stream| b.download_on(s).expect("download").iter().filter(|&&w| w != 0).count();
    let mut layer_reuse = 0u64;
    // 2a. The Secret pool: a block enters only after the sync that shows its
    // zeroing done, serves only this engine, reads zero when reused, and is
    // freed at proof end and when the engine is dropped.
    {
        let eng = Eng::new().expect("engine");
        eng.set_pool_cap(1 << 30);
        scrub_test::start(false);
        let hits0 = engine::pool_hits();
        let a = eng.upload(&secret).expect("upload");
        let at = a.ptr() as usize;
        drop(a);
        assert_eq!(eng.pool_held().0, 0, "a block entered the pool before its sync");
        // A same-size request while the block waits for its sync is a miss.
        let b = eng.zeroed(n).expect("zeroed");
        assert_ne!(b.ptr() as usize, at, "a block was reused before its sync");
        assert_eq!(engine::pool_hits(), hits0, "a pool hit before the sync");
        drop(b);
        eng.flush_scrubs();
        assert_eq!(eng.pool_held(), (2, 16 * n as u64), "both blocks wait in the pool after the sync");
        // Another class never gets a pooled block.
        let other = side_alloc(n, Class::Work);
        let other2 = side_alloc(n, Class::Secret);
        assert!(other.ptr() as usize != at && other2.ptr() as usize != at, "a pooled block went to another class");
        drop((other, other2));
        // The engine's own Secret request: a hit, zero, no memset.
        let (m0, _) = engine::scrub_calls();
        let c = eng.zeroed(n).expect("zeroed");
        let nz = nz_of(&c, eng.stream());
        assert_eq!(nz, 0, "a pooled block read nonzero at its reuse");
        assert_eq!(engine::pool_hits(), hits0 + 1, "the engine request was not a pool hit");
        // An upload of the same size writes over the pooled zeros.
        let d = eng.upload(&secret).expect("upload");
        assert_eq!(engine::pool_hits(), hits0 + 2, "the upload was not a pool hit");
        let back = d.download_on(eng.stream()).expect("download");
        assert_eq!(back, secret, "an upload into a pooled block lost words");
        assert_eq!(eng.pool_held().0, 0);
        drop((c, d));
        eng.flush_scrubs();
        assert_eq!(eng.pool_held().0, 2);
        // The pool serves the block that held the secret last (LIFO): it reads zero.
        eng.set_pool_cap(0);
        eng.set_pool_cap(1 << 30);
        let (x, y) = (eng.zeroed(n).expect("zeroed"), eng.upload(&secret).expect("upload"));
        let held_secret = y.ptr() as usize;
        drop((x, y));
        eng.flush_scrubs();
        let z = eng.zeroed(n).expect("zeroed");
        assert_eq!(z.ptr() as usize, held_secret, "the block that held the secret was not served");
        assert_eq!(nz_of(&z, eng.stream()), 0, "a block that held a secret read nonzero at its reuse");
        drop(z);
        eng.flush_scrubs();
        assert_eq!(eng.pool_held().0, 2);
        // Over the cap a flushed block is freed, not kept.
        eng.set_pool_cap(8 * n as u64);
        drop(eng.zeroed(n).expect("zeroed"));
        drop(eng.zeroed(n).expect("zeroed"));
        eng.flush_scrubs();
        assert!(eng.pool_held().1 <= 8 * n as u64, "the pool passed its cap");
        // A failed allocation flushes the waiting blocks, frees the pool, tries again.
        drop(eng.zeroed(n + 7).expect("zeroed"));
        eng.flush_scrubs();
        drop(eng.zeroed(n + 8).expect("zeroed"));
        assert!(eng.pool_held().0 > 0 && eng.scrub_pending().0 > 0, "no pooled and pending block to flush");
        let syncs0 = engine::scrub_calls().1;
        // Test hook (K2 allocator at not(field_k3), ak3_mem's at field_k3); cleared right after.
        #[cfg(not(feature = "field_k3"))]
        // SAFETY: test hook; cleared right after.
        unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(1) };
        #[cfg(feature = "field_k3")]
        crate::gpu1to1::ak3_mem::inject_malloc_fail(0, 100);
        let failed = eng.zeroed(n + 9);
        #[cfg(not(feature = "field_k3"))]
        // SAFETY: as above.
        unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(0) };
        #[cfg(feature = "field_k3")]
        crate::gpu1to1::ak3_mem::inject_malloc_fail(0, 0);
        assert!(failed.is_err(), "a failing allocation must refuse");
        assert_eq!(eng.pool_held(), (0, 0), "the pool was not freed after the failure");
        assert_eq!(eng.scrub_pending(), (0, 0), "the waiting blocks were not flushed after the failure");
        assert_eq!(engine::scrub_calls().1, syncs0 + 1, "the failure flush is 1 sync");
        drop(eng.zeroed(n + 9).expect("zeroed after the failure is cleared"));
        eng.flush_scrubs();
        // Proof end frees the pool.
        let mut eng = eng;
        eng.scrub_scratch().expect("scrub scratch");
        assert_eq!(eng.pool_held(), (0, 0), "the pool survived the proof end");
        // An engine dropped with pooled blocks frees them (abort path).
        eng.set_pool_cap(1 << 30);
        drop(eng.zeroed(n).expect("zeroed"));
        eng.flush_scrubs();
        assert_eq!(eng.pool_held().0, 1);
        drop(eng);
        let (hits, hits_nz, drained, drained_nz) = scrub_test::reuse_counts();
        scrub_test::stop();
        println!("AK3_POOL_TEST reused {hits} (nonzero {hits_nz}), drained {drained} (nonzero {drained_nz}), m0 {m0}");
        assert_eq!((hits, hits_nz, drained_nz), (5, 0, 0));
        assert!(drained >= 2, "the pooled blocks were not freed at the proof end and at the drop");
    }
    // 2a'. A whole honest layer with a small scrub cap: the flush runs many
    // times, blocks cycle through the pool, and every reuse reads zero. The
    // proof bytes equal those of the default-cap run.
    {
        let c = gate_cases().into_iter().find(|c| c.0 == "exp+casts+req").unwrap();
        let (st, wits, rws, ew) = (c.1, c.2, c.3, c.4);
        let base = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        let (m0, s0) = engine::scrub_calls();
        scrub_test::set_cap(Some(1 << 16));
        scrub_test::start(false);
        let hits0 = engine::pool_hits();
        let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        let early = scrub_test::early_releases();
        scrub_test::stop();
        scrub_test::set_cap(None);
        let (reuse, reuse_nz, drained, drained_nz) = scrub_test::reuse_counts();
        let (m1, s1) = engine::scrub_calls();
        println!(
            "AK3_POOL_LAYER small cap: reused {reuse} (nonzero {reuse_nz}), pool hits {}, drained {drained} (nonzero {drained_nz}), syncs {}, memsets {}, before-sync releases {early}",
            engine::pool_hits() - hits0,
            s1 - s0,
            m1 - m0
        );
        assert_eq!(r.verdict, Ok(()));
        assert_eq!(r.bytes, base.bytes, "the small cap changed the proof bytes");
        assert!(reuse > 0 && engine::pool_hits() - hits0 == reuse, "the layer with a small cap reused no pooled block");
        assert_eq!((reuse_nz, drained_nz, early), (0, 0, 0));
        assert!(s1 - s0 > 4, "the small cap did not flush more than the default");
        layer_reuse = reuse;
    }
    println!("AK3_POOL_PASS unit_hits=5 layer_reuse_small_cap={layer_reuse}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_scrub_and_tsc1() {
    // Counters and the launch log are process-wide: hold the write side of the test lock (A1 row 18).
    let _hooks = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    use crate::gpu1to1::ak3::scrub_test;
    // 1. Every engine block of an honest layer reads zero when it is freed,
    // and none is freed before a sync that follows its queued zeroing.
    let (scrub0, fail0) = engine::scrub_counts();
    let mut blocks = 0;
    let (mut tm, mut ts) = (0, 0);
    let mut pool_tot = (0u64, 0u64, 0u64);
    for (name, st, wits, rws, ew) in gate_cases() {
        let (m0, s0) = engine::scrub_calls();
        scrub_test::start(false);
        let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        let early = scrub_test::early_releases();
        let (k, by, nz) = scrub_test::stop();
        let (reuse, reuse_nz, drained, drained_nz) = scrub_test::reuse_counts();
        pool_tot = (pool_tot.0 + reuse, pool_tot.1 + reuse_nz + drained_nz, pool_tot.2 + drained);
        let (m1, s1) = engine::scrub_calls();
        assert_eq!(r.verdict, Ok(()), "{name}");
        println!("AK3_POOL {name}: reused {reuse} (nonzero {reuse_nz}), drained {drained} (nonzero {drained_nz})");
        println!("AK3_SCRUB {name}: blocks freed {k}, bytes {by}, nonzero at free {nz}, freed before a sync {early}");
        println!(
            "AK3_SCRUB_COST {name}: scrub memsets {} syncs {} (b402fe16 form: {} memsets, {} syncs = 2 per block + 2)",
            m1 - m0,
            s1 - s0,
            2 * k + 2,
            2 * k + 2
        );
        assert!(k > 0, "{name}: no engine block was freed");
        assert_eq!(nz, 0, "{name}: a freed engine block holds a nonzero word");
        assert_eq!(early, 0, "{name}: a block was freed before its zeroing was awaited");
        assert!(s1 - s0 <= 4, "{name}: more than 4 scrub syncs in 1 small layer");
        blocks += k;
        (tm, ts) = (tm + m1 - m0, ts + s1 - s0);
    }
    println!("AK3_SCRUB_COST total over 10 layers: blocks {blocks}, scrub memsets {tm}, syncs {ts}");
    println!("AK3_POOL total over 10 layers: reused {}, drained {}, nonzero {}", pool_tot.0, pool_tot.2, pool_tot.1);
    assert_eq!(pool_tot.1, 0, "a pooled block read nonzero at its reuse or at the pool's free");
    let (scrub1, fail1) = engine::scrub_counts();
    assert_eq!(fail1, fail0, "a scrub failed");
    assert!(scrub1 > scrub0);
    // Control: with the scrub off the same probe sees witness words.
    let (st, wits, rws, ew) = {
        let c = gate_cases().into_iter().find(|c| c.0 == "exp+casts+req").unwrap();
        (c.1, c.2, c.3, c.4)
    };
    scrub_test::start(true);
    let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
    let (k, _, nz) = scrub_test::stop();
    assert_eq!(r.verdict, Ok(()));
    println!("AK3_SCRUB control (scrub off) exp+casts+req: blocks {k}, nonzero at free {nz}");
    assert!(nz > 0, "the probe must see data when the scrub is off");
    // 2. Engine blocks are Class::Secret, so never pooled. With the K2 pool
    // on a freed engine block does not enter the pool; a driver block at the
    // same address reads zero. Control: a Work block with the same words goes
    // to the pool, and the next alloc of its class reads the words back.
    let n = 1usize << 20;
    let secret: Vec<u64> = (0..n as u64).map(|x| (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) % P) | 1).collect();
    let nz_of = |b: &DevBuf<u64>, s: engine::Stream| b.download_on(s).expect("download").iter().filter(|&&w| w != 0).count();
    let mut reads = 0;
    // The K2 pool counters (free bytes) exist at not(field_k3) only: the engine at field_k3
    // pools through ak3_mem (tests/ak3_mem_k3.rs); its blocks never enter a K2 pool there.
    for pool in [false, true] {
        crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K2, pool, || {
            let eng = Eng::new().expect("engine");
            #[cfg(not(feature = "field_k3"))]
            let free0 = k2::pool_free_bytes();
            let t = eng.upload(&secret).expect("upload");
            assert_eq!(t.class(), Class::Secret, "engine blocks are Class::Secret");
            let at = t.ptr() as usize;
            let (_, s0) = engine::scrub_calls();
            drop(t);
            // Freed, its zeroing queued: the block stays allocated, so an
            // allocation right after the free cannot get its address.
            assert_eq!(eng.scrub_pending(), (1, 8 * n as u64), "the freed block waits for a sync");
            assert_eq!(engine::scrub_calls().1, s0, "the free itself synced");
            // Work: from the K2 pool when it is on (it would hold a pooled block).
            let now = [
                side_alloc(n, Class::Secret),
                DevBuf::<u64>::upload_on(&secret, Class::Secret, eng.stream()).expect("upload"),
                side_alloc(n, Class::Work),
            ];
            let e_now = eng.zeroed(n).expect("engine alloc");
            let hit = now.iter().map(|b| b.ptr() as usize).chain([e_now.ptr() as usize]).filter(|&a| a == at).count();
            println!("AK3_SCRUB free then alloc pool={pool}: pending 1 block, 4 allocations at once, {hit} at its address");
            assert_eq!(hit, 0, "a freed block was handed out before its sync");
            drop(now);
            drop(e_now);
            #[cfg(not(feature = "field_k3"))]
            let free_mid = k2::pool_free_bytes();
            eng.flush_scrubs();
            assert_eq!(eng.scrub_pending(), (0, 0), "the flush frees every waiting block");
            assert_eq!(engine::scrub_calls().1, s0 + 1, "1 sync for the 2 freed blocks");
            #[cfg(not(feature = "field_k3"))]
            {
                assert_eq!(k2::pool_free_bytes(), free_mid, "an engine block entered the K2 pool at the flush");
                assert!(free_mid.saturating_sub(free0) <= 8 * n, "only the Work block entered the pool");
            }
            let fresh = side_alloc(n, Class::Secret);
            if fresh.ptr() as usize == at {
                let nz = nz_of(&fresh, eng.stream());
                println!("AK3_SCRUB realloc pool={pool}: not pooled; driver gave the same address, nonzero {nz} of {n}");
                assert_eq!(nz, 0, "a freed engine block reads zero at its next allocation");
                reads += 1;
            } else {
                println!("AK3_SCRUB realloc pool={pool}: not pooled; driver gave another address (no read-back)");
            }
            drop(fresh);
            if pool {
                let w = DevBuf::<u64>::upload_on(&secret, Class::Work, eng.stream()).expect("work block");
                let wat = w.ptr() as usize;
                drop(w);
                let back = side_alloc(n, Class::Work);
                assert_eq!(back.ptr() as usize, wat, "control: the pool hands back a Work block");
                let nz = nz_of(&back, eng.stream());
                println!("AK3_SCRUB control pool=true Work block: same address from the pool, nonzero {nz} of {n}");
                assert!(nz > 0, "control: a pooled Work block keeps its words");
            }
        });
    }
    // 2b. Past the cap the free itself flushes: 1 sync per cap of bytes.
    {
        let eng = Eng::new().expect("engine");
        eng.set_scrub_cap(3 * 8 * n as u64);
        let (_, s0) = engine::scrub_calls();
        scrub_test::start(false);
        for _ in 0..8 {
            drop(eng.upload(&secret).expect("upload"));
        }
        let pend = eng.scrub_pending();
        let early = scrub_test::early_releases();
        let (k, _, nz) = scrub_test::stop();
        let s1 = engine::scrub_calls().1;
        println!("AK3_SCRUB cap 3 blocks: 8 frees -> {} syncs, {k} freed (nonzero {nz}), {} waiting", s1 - s0, pend.0);
        assert_eq!((s1 - s0, k, pend.0, nz, early), (2, 8, 0, 0, 0), "the cap flush (4 blocks pass 3 x 8 MiB)");
        let (pin_nz, pin_ctl, pin_after) = eng.test_pin_stage_wipe_and_ctl().expect("pin stage wipe ctl");
        assert_eq!(pin_nz, 0, "PinStage must read zero after flush");
        assert_eq!(pin_ctl, 64, "control: unwiped PinStage words must be caught");
        assert_eq!(pin_after, 0, "control wipe must clear PinStage");
    }
    println!("AK3_SCRUB_PASS layers=10 blocks={blocks} secret_class=1 not_pooled=2 driver_readbacks={reads} pending_reuse=0");
    // 3. Fail closed: with every scrub forced to fail, the proof is refused
    // (E_SCRUB in the word, a named error at proof end) and every block whose
    // scrub failed is held: the pool gains no engine block, and no later
    // allocation of a held size, from the pool or the driver, gets one.
    for mode in [scrub_test::Mode::Fail, scrub_test::Mode::FailSync] {
    let mname = if mode == scrub_test::Mode::Fail { "queue" } else { "sync" };
    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K2, true, || {
        let (_, fail0) = engine::scrub_counts();
        let h0 = engine::held_blocks().len();
        #[cfg(not(feature = "field_k3"))]
        let (hits0, free0) = (k2::pool_hits(), k2::pool_free_bytes());
        #[cfg(feature = "field_k3")]
        let (hits0, free0) = (0u64, 0usize);
        let mut ph = phase1_x(&st, &wits, &rws, ew.as_ref());
        let claims = claims_for::<C3>(&st, &wits);
        let rclaims = req_claims_for::<C3>(&st, &rws);
        let eclaims = exp_claims::<C3>(st.exp.as_ref().expect("exp"), ew.as_ref().expect("exp witness"));
        let mut pch = chain_for(C3::FIELD_ID, st.policy);
        absorb_p2(&st, &ph, &mut pch);
        let mut eng = Eng::new().expect("engine");
        scrub_test::start_mode(mode);
        let (_, err) = prove_layer_dev_err(
            &mut eng, &st, &mut ph, &wits, &rws, ew.as_ref(), &claims, &rclaims, &eclaims, Cheat::default(), &mut pch,
        )
        .unwrap();
        let end = eng.scrub_scratch();
        drop(eng);
        let (k, _, nz) = scrub_test::stop();
        let (_, fail1) = engine::scrub_counts();
        let held: Vec<(usize, u64)> = engine::held_blocks()[h0..].to_vec();
        #[cfg(not(feature = "field_k3"))]
        let (hits1, free1) = (k2::pool_hits(), k2::pool_free_bytes());
        #[cfg(feature = "field_k3")]
        let (hits1, free1) = (0u64, 0usize);
        println!(
            "AK3_SCRUB forced {mname} failure exp+casts+req: err word {err:#x}, proof end {end:?}, failed scrubs {}, \
             blocks freed {k} (nonzero {nz}), held {} ({} B); pool hits {hits0} -> {hits1}, free bytes {free0} -> {free1}",
            fail1 - fail0,
            held.len(),
            held.iter().map(|h| h.1).sum::<u64>()
        );
        assert_ne!(err & engine::E_SCRUB, 0, "a failed scrub sets E_SCRUB in the refusal word");
        assert!(
            matches!(end, Err(DevErr::Cuda { rc: engine::RC_SCRUB_FAILED, at: "ak3::scrub_failed" })),
            "the proof end refuses with the named error"
        );
        // A failed queue leaves the words; after a failed sync they are unknown.
        assert!(k > 0 && (nz > 0 || mode == scrub_test::Mode::FailSync), "the forced failure left words in the freed blocks");
        assert_eq!(held.len() as u64, k, "every block whose scrub failed is held");
        assert_eq!(fail1 - fail0, k + 2, "failed scrubs: the freed blocks + the 2 in-place scratch scrubs");
        #[cfg(not(feature = "field_k3"))]
        assert!(free1.saturating_sub(free0) <= k2::POOL_MIN_CLASS, "the pool gained more than the error word's block");
        // At field_k3 the engine's own pool takes only blocks verified zero: after the forced failure
        // no pooled block reads nonzero at its reuse or at the pool's free (the probe of this run).
        #[cfg(feature = "field_k3")]
        {
            let (_, hits_nz, _, drained_nz) = scrub_test::reuse_counts();
            assert_eq!(hits_nz + drained_nz, 0, "a pooled block read nonzero after the forced scrub failure");
        }
        let addrs: std::collections::HashSet<usize> = held.iter().map(|h| h.0).collect();
        let mut fresh = Vec::new();
        for &(_, by) in &held {
            for class in [Class::Work, Class::Secret] {
                fresh.push(side_alloc((by / 8) as usize, class));
            }
        }
        let back = fresh.iter().filter(|b| addrs.contains(&(b.ptr() as usize))).count();
        println!("AK3_SCRUB forced {mname} failure: {} allocations at the held sizes (Work, Secret), {back} at a held address", fresh.len());
        assert_eq!(back, 0, "a held block was handed out again");
        drop(fresh);
        let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        assert_eq!(r.verdict, Ok(()), "a new engine after the refusal proves and verifies");
        let freed = scrub_test::release_held();
        println!(
            "AK3_SCRUB_FAIL_CLOSED_PASS mode={mname} err={err:#x} named_error=1 held={} reused=0 next_engine=ACCEPT released_after_test={freed}",
            held.len()
        );
    });
    }
    // 4. T-SC1: 2 secret sets per shape, equal launch list, length and tags.
    let mut shapes = 0;
    let mut first: Option<Vec<[u32; 4]>> = None;
    for (name, st, sets) in tsc1_cases() {
        let [(w0, r0, e0), (w1, r1, e1)] = sets;
        // The secret indices of k_push differ between the 2 sets.
        let idx = |w: &[CastWitness], e: &Option<ExpWitness>| -> Vec<u64> {
            let c = w.iter().flat_map(|x| x.codes.iter().map(|&c| c as u64));
            let x = e.iter().flat_map(|e| e.heads.iter().flat_map(|h| h.blocks.iter().flat_map(|b| b.lo.iter().copied())));
            c.chain(x).collect()
        };
        assert_ne!(idx(&w0, &e0), idx(&w1, &e1), "{name}: the 2 secret sets push the same indices");
        if !w0.is_empty() {
            println!("AK3_TSC1 {name} inputs:{}", tsc_disjoint(name, [&w0, &w1]));
        }
        if let (Some(x), Some(y)) = (&e0, &e1) {
            let (i0, i1) = (idx(&[], &e0), idx(&[], &e1));
            let same = i0.iter().zip(&i1).filter(|(a, b)| a == b).count();
            let hi = |e: &ExpWitness| e.heads.iter().flat_map(|h| h.blocks.iter().flat_map(|b| b.hi.iter().copied())).max();
            println!(
                "AK3_TSC1 {name} inputs: exp lo {} cells, {same} equal (masked or attained cells), top lo {:?} vs {:?}, top hi {:?} vs {:?}",
                i0.len(),
                i0.iter().max(),
                i1.iter().max(),
                hi(x),
                hi(y)
            );
        }
        let st0 = match &e0 {
            Some(ew) => restate(&st, ew),
            None => st.clone(),
        };
        let st1 = match &e1 {
            Some(ew) => restate(&st, ew),
            None => st.clone(),
        };
        let x = tsc1_run(&st0, &w0, &r0, e0.as_ref());
        let y = tsc1_run(&st1, &w1, &r1, e1.as_ref());
        let pushes = x.log.iter().filter(|l| l[0] == 11).count();
        let scrubs = x.log.iter().filter(|l| l[0] == 101).count();
        let syncs = x.log.iter().filter(|l| l[0] == 102).count();
        assert!(syncs > 0, "{name}: no scrub sync in the list");
        println!(
            "AK3_TSC1 {name}: launches {} vs {}, k_push {pushes}, scrub memsets {scrubs}, scrub syncs {syncs}, proof {} vs {} B, events {} vs {}",
            x.log.len(),
            y.log.len(),
            x.proof_len,
            y.proof_len,
            x.events.len(),
            y.events.len()
        );
        if let Some(i) = (0..x.log.len().min(y.log.len())).find(|&i| x.log[i] != y.log[i]) {
            panic!("{name}: launch {i} differs: {} {:?} vs {} {:?}", log_name(x.log[i][0]), x.log[i], log_name(y.log[i][0]), y.log[i]);
        }
        assert_eq!(x.log.len(), y.log.len(), "{name}: launch count");
        assert_eq!(x.proof_len, y.proof_len, "{name}: proof length");
        assert_eq!(x.events, y.events, "{name}: transcript events (kind, tag, length)");
        assert!(!x.log.is_empty());
        if name != "requant req4+sat22" {
            assert!(pushes > 0, "{name}: no k_push launch");
        }
        let mut hist: BTreeMap<&str, usize> = BTreeMap::new();
        for l in &x.log {
            *hist.entry(log_name(l[0])).or_default() += 1;
        }
        println!("AK3_TSC1 {name}: per kernel {hist:?}");
        if first.is_none() {
            first = Some(x.log.clone());
        }
        shapes += 1;
    }
    // Control: another public shape gives another list.
    let mut ex = ex_layer(1, 4, 2);
    let ew = honest(&mut ex, 5);
    let z = tsc1_run(&stmt(ex, 0), &[], &[], Some(&ew));
    let (sx, ex0) = std_slice();
    let x = tsc1_run(&sx, &[], &[], Some(&ex0));
    assert_ne!(z.log, x.log, "control: a different shape must change the launch list");
    println!("AK3_TSC1 control: exp_h1_s16_3blocks {} launches vs exp_h2_s8 {} (lists differ)", z.log.len(), x.log.len());
    println!("AK3_TSC1_PASS shapes={shapes}");
}

/// The version-4 SiLU gate (spec 11.2): the X7 `VAL` column is `SILU_code`
/// and the claim is `v_s`; the device proof equals the reference byte for byte.
#[cfg(all(feature = "cuda_kernels", not(feature = "field_k3")))]
#[test]
fn ak3_silu_gate_v4_device_proof_equals_the_host_proof() {
    use zkml_reduction::cast_exact_ref::{v14::silu_code, CastSpec};
    let g = zkml_reduction::skel::v4sites::site_inst(4, cast_kind::GATE, 0, 10, 33, 30).expect("v4 gate"); // 10: the stacked FT needs depth >= LS + 2
    let t = fp8_t(&g.p.q) as i128;
    let st = LayerStmt { layer: 3, rt: RT_T, policy: 0, casts: vec![g.clone()], reqs: Vec::new(), exp: None, c2p: false, version: 4 };
    let wits = vec![wit(&g, &[0, -1, 5, -9, 1 << 30, -(1 << 33), t, -t, t / 3, 126_976], &[])];
    let tab = silu_code(CastSpec::OCP448);
    let r_out = pts::<C3>(100, g.n());
    let s: Vec<C3> = wits[0].codes.iter().map(|&k| C3::from_base(B::from(tab[k]))).collect();
    let claims = vec![CastClaim { y: hz::mle(&s, &r_out), r_out }];
    let prove = |dev: bool| {
        let mut ph = phase1_x(&st, &wits, &[], None);
        let mut pch = chain_for(C3::FIELD_ID, st.policy);
        absorb_p2(&st, &ph, &mut pch);
        let p = if dev {
            let mut eng = Eng::new().expect("engine");
            let p = prove_layer_dev(&mut eng, &st, &mut ph, &wits, &[], None, &claims, &[], &[], Cheat::default(), &mut pch).unwrap();
            eng.scrub_scratch().expect("proof end: scrub check (R-SC3)");
            p
        } else {
            prove_layer_x(&st, &mut ph, &wits, &[], None, &claims, &[], &[], Cheat::default(), &mut pch)
        };
        (proof_bytes(&p), pch.digest())
    };
    let (dev, rf) = (prove(true), prove(false));
    assert_eq!(dev.0, rf.0, "device proof bytes differ from the reference");
    assert_eq!(dev.1, rf.1, "transcript digest differs");
    println!("AK3_SILU_V4 bytes={} sha256={} digest={} EQUAL", dev.0.len(), sha(&dev.0), hex(&dev.1));
}
#[cfg(all(feature = "cuda_kernels", not(feature = "field_k3")))]
#[path = "ak3_b1_layer.rs"]
mod ak3_b1_layer;
/// commit_ys keeps 1 push scratch (`6 max(ml, mh)` words, Secret) for all its
/// blocks: it must read zero when released, on the normal and on an error return.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_commit_ys_scratch_reads_zero() {
    use crate::gpu1to1::ak3::scrub_test;
    for case in ["exp_h2_s8", "exp_h1_s16_3blocks", "exp+casts+req"] {
        let c = gate_cases().into_iter().find(|c| c.0 == case).unwrap();
        let (st, wits, rws, ew) = (c.1, c.2, c.3, c.4);
        let ex = st.exp.as_ref().expect("exp layer");
        let words = (6 * (1usize << ex.lb).max(1usize << ex.hb)) as u64;
        // Control: scrub off, the scratch block holds the pushed sums when it is released.
        scrub_test::start(true);
        let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        let sizes = scrub_test::sizes();
        scrub_test::stop();
        assert_eq!(r.verdict, Ok(()), "{case}");
        assert!(sizes.iter().any(|s| s.0 == words && s.1 == 1), "{case}: control: no nonzero scratch of {words} words");
        // Normal return.
        scrub_test::start(false);
        let r = run_x(&st, &wits, &rws, ew.as_ref(), Cheat::default(), None, true);
        let sizes = scrub_test::sizes();
        scrub_test::stop();
        assert_eq!(r.verdict, Ok(()), "{case}");
        let hits: Vec<_> = sizes.iter().filter(|s| s.0 == words).collect();
        assert!(!hits.is_empty(), "{case}: no released block of {words} words");
        assert!(hits.iter().all(|s| s.1 == 0), "{case}: a released scratch block holds a nonzero word");
        // Error return after the first block's pushes.
        let mut ph = phase1_x(&st, &wits, &rws, ew.as_ref());
        let claims = claims_for::<C3>(&st, &wits);
        let rclaims = req_claims_for::<C3>(&st, &rws);
        let eclaims = exp_claims::<C3>(ex, ew.as_ref().expect("exp witness"));
        let mut pch = chain_for(C3::FIELD_ID, st.policy);
        absorb_p2(&st, &ph, &mut pch);
        let mut eng = Eng::new().expect("engine");
        scrub_test::start(false);
        scrub_test::set_commit_fault(true);
        let e = prove_layer_dev(&mut eng, &st, &mut ph, &wits, &rws, ew.as_ref(), &claims, &rclaims, &eclaims, Cheat::default(), &mut pch);
        scrub_test::set_commit_fault(false);
        assert!(e.is_err(), "{case}: the commit_ys fault did not return an error");
        eng.flush_scrubs();
        drop(eng);
        let sizes = scrub_test::sizes();
        let (_, _, nz) = scrub_test::stop();
        let hits: Vec<_> = sizes.iter().filter(|s| s.0 == words).collect();
        assert!(!hits.is_empty(), "{case}: error return: no released block of {words} words");
        assert!(hits.iter().all(|s| s.1 == 0), "{case}: error return: a released scratch block holds a nonzero word");
        assert_eq!(nz, 0, "{case}: error return: a freed engine block holds a nonzero word");
        println!("AK3_COMMIT_YS_ZERO {case}: scratch {words} words read zero on the normal and the error return");
    }
    println!("AK3_COMMIT_YS_ZERO_PASS");
}

/// KOPT6: 1 accumulator per table (push_acc, push_fin) equals the per-block
/// push_fold sequence word for word, at the exp table sizes (m 2^25 and 2^19).
#[cfg(all(feature = "cuda_kernels", not(feature = "field_k3")))]
#[test]
fn ak3_push_acc_equals_push_fold() {
    let gp = 0xFFFF_FFFF_0000_0001u64;
    let mut sd = 0x9E37_79B9_7F4A_7C15u64;
    let mut nx = move || {
        sd ^= sd << 13;
        sd ^= sd >> 7;
        sd ^= sd << 17;
        sd
    };
    let eng = Eng::new().expect("engine");
    // (log2 m, log2 n, shape of the index, value mode); mode 1: every word p - 1.
    for (lm, ln, shape, mode) in [(25usize, 21usize, 0u8, 0u8), (25, 21, 1, 1), (19, 21, 0, 0), (19, 21, 2, 1), (10, 16, 1, 0), (4, 12, 0, 1)]
    {
        let (m, n) = (1usize << lm, 1usize << ln);
        let mut ylo_old = eng.tab(m).unwrap();
        let mut ylo_new = eng.tab(m).unwrap();
        let mut acc_old = eng.zeroed(6 * m).unwrap();
        let mut acc_new = eng.zeroed(6 * m).unwrap();
        for blk in 0..4u64 {
            let ev: Vec<u64> = (0..3 * n).map(|_| if mode == 1 { gp - 1 } else { nx() % gp }).collect();
            let idx: Vec<u64> = (0..n as u64)
                .map(|x| match shape {
                    0 => nx() % m as u64,
                    1 => (x * 3 + blk) % (m.min(8) as u64),
                    _ => (nx() % 5) * 7 % m as u64,
                })
                .collect();
            let beta: E3 = if mode == 1 { [gp - 1; 3] } else { [nx() % gp, nx() % gp, nx() % gp] };
            let e = eng.upload(&ev).unwrap();
            let ix = eng.upload(&idx).unwrap();
            eng.push_fold(e.ptr(), n, &ix, m, beta, &mut acc_old, &mut ylo_old).unwrap();
            eng.push_acc(e.ptr(), n, &ix, m, beta, &mut acc_new).unwrap();
        }
        eng.push_fin(&acc_new, m, &mut ylo_new).unwrap();
        let (a, b) = (eng.download(&ylo_old).unwrap(), eng.download(&ylo_new).unwrap());
        assert!(a == b, "push_acc differs from push_fold at m=2^{lm} n=2^{ln} shape {shape} mode {mode}");
        println!("AK3_PUSH_ACC EQUAL m=2^{lm} n=2^{ln} shape={shape} mode={mode}");
    }
    println!("AK3_PUSH_ACC_PASS");
}

/// push_acc and push_fin against a host model at Gl3 (separate code: `Gl3`
/// arithmetic, not the device path): tails (n % 32 != 0, n < 32), an index
/// >= m (E_INDEX, entry skipped) and a non-canonical beta (refused).
#[cfg(all(feature = "cuda_kernels", not(feature = "field_k3")))]
#[test]
fn ak3_push_acc_host_reference() {
    let gp = 0xFFFF_FFFF_0000_0001u64;
    let mut sd = 0xD1B5_4A32_D192_ED03u64;
    let mut nx = move || {
        sd ^= sd << 13;
        sd ^= sd >> 7;
        sd ^= sd << 17;
        sd
    };
    let mut eng = Eng::new().expect("engine");
    let m = 1usize << 10;
    for (n, bad_idx) in [(5usize, false), (31, false), (32, false), (33, false), (1000, false), (4099, false), (100, true)] {
        eng.begin_batch().unwrap();
        let mut acc = eng.zeroed(6 * m).unwrap();
        let mut want = vec![C3::from_base(B::from(0u64)); m];
        for blk in 0..3 {
            let ev: Vec<u64> = (0..3 * n).map(|_| nx() % gp).collect();
            let mut idx: Vec<u64> = (0..n).map(|_| nx() % m as u64).collect();
            if bad_idx && blk == 1 {
                idx[7] = m as u64;
                idx[50] = m as u64 + 3;
            }
            let beta: E3 = [nx() % gp, nx() % gp, nx() % gp];
            let bc = to_c::<C3>(beta).unwrap();
            for x in 0..n {
                if (idx[x] as usize) < m {
                    want[idx[x] as usize] += bc * to_c::<C3>([ev[3 * x], ev[3 * x + 1], ev[3 * x + 2]]).unwrap();
                }
            }
            let e = eng.upload(&ev).unwrap();
            let ix = eng.upload(&idx).unwrap();
            eng.push_acc(e.ptr(), n, &ix, m, beta, &mut acc).unwrap();
        }
        let mut y = eng.tab(m).unwrap();
        eng.push_fin(&acc, m, &mut y).unwrap();
        let got = eng.download(&y).unwrap();
        for j in 0..m {
            assert!(got[j] == of_c(want[j]), "push_acc differs from the host model at n={n} entry {j}");
        }
        let err = eng.err_word().unwrap();
        assert_eq!(err & engine::E_INDEX != 0, bad_idx, "E_INDEX flag at n={n}");
        println!("AK3_PUSH_HOST EQUAL n={n} bad_idx={bad_idx}");
    }
    // Non-canonical beta (p) is refused before any launch.
    let mut acc = eng.zeroed(6 * m).unwrap();
    let e = eng.upload(&vec![1u64; 3 * 8]).unwrap();
    let ix = eng.upload(&vec![0u64; 8]).unwrap();
    assert!(eng.push_acc(e.ptr(), 8, &ix, m, [gp, 0, 0], &mut acc).is_err(), "non-canonical beta accepted");
    println!("AK3_PUSH_HOST_PASS");
}
