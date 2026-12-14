//! Standalone verifier of the Stage C.1 composed M1 + M2 chain (`.tvstep` files).
//! Author: Deepak Buddha.
//!
//! Zero prover and zero CUDA. Per step: the container and its 2 disclosure
//! flags, the declared recipe, the Llama Nano 8M expectation pins (dims,
//! Llama 3.2 RoPE with a recomputed table digest, profile, pin mode, design,
//! statement byte, soundness floor), the backward statement derived by this
//! verifier (`LossMask::Full`, default `ds` scales, the `S - 1` CE scale; the
//! header digest is only cross-checked), the full `0xB8` forward + masked
//! backward proof (the `zkml_verify_file` pipeline, its MR14 root against the
//! header, its token ids against the batch digest), then `O_end` over
//! `{MR14', BR14', OR14_in, OR14_out, mask 15}` with the claims rebuilt from
//! public data. The chain verifies the exact bytes it read (sent to each step
//! child on stdin, digest echoed back), the `OR14_out(1) = OR14_in(2)` link
//! and the committed start pin. A build without `test-support` refuses DEV
//! proofs.
//!
//! `--f8-inspect-chain` on 2 exact step statements (`.f8stm`, 329 bytes each)
//! runs the 6 `M2` handoff obligations of
//! `f8_contract::verify_m2_f8_handoff_bytes` in this build's mode: a record
//! build refuses every DEV statement byte, a `stmt_dev` build admits `0xF4`
//! and `0xF5`. Then steps 1 then 2, the committed start pin and the batch
//! pins. It opens neither step proof, and its banner says so.
//!
//! `--f8-chain` on 2 `.tvf8` step archives runs the same handoff and start
//! pin, then verifies each step proof in a child (`--f8-step -`, the exact
//! bytes on stdin, seal and statement digest echoed back): the `0xB8` proof
//! with both B.3 sections, the optimizer proof (the `tv_opt19_verify` logic,
//! included read-only, its AdamW step pinned to the step index), and the
//! cross-binding of `f8_step_wire`. The start pin is mandatory in both forms
//! (D23). `--expect-dataset-root` pins `H_D`: the parent opens each batch
//! digest at a distinct slot (the chain before any child runs), and each
//! child checks its own opening again.
//!
//! `--f8-epoch DIR --registration FILE` reads `step0001.f8stm` to `stepNNNN.f8stm`
//! from `DIR` (a `step{t:04}` file outside 1 to N is refused), runs every
//! statement pin, the start pin, the 6 obligations on each of the N - 1
//! links and the chain-wide distinct checks, then verifies every required
//! `step{t:04}.tvf8` in a child. `--f8-replay-epoch` verifies historic archives
//! against supplied pins without issuing registered training acceptance.
//!
//! Usage (needs `--features field_k3,stmt_dev[,test-support]`):
//!   tv_m2_verify --step FILE|-
//!   tv_m2_verify --chain STEP1 STEP2 --expect-state-in HEX
//!   tv_m2_verify --f8-step FILE|- [--expect-batch HEX32] [--expect-or14-in HEX32]
//!     [--expect-dataset-root HEX32]
//!   tv_m2_verify --f8-chain STEP1 STEP2 --expect-start-or14 HEX32
//!     [--expect-batch1 HEX32] [--expect-batch2 HEX32]
//!     [--expect-dataset-root HEX32] [--dev-mode]
//!   tv_m2_verify --f8-epoch DIR --registration FILE
//!   tv_m2_verify --f8-replay-epoch DIR --steps N --expect-start-or14 HEX32
//!     [--expect-dataset-root HEX32] [--dev-mode]

#![forbid(unsafe_code)]

use std::process::ExitCode;

const MAGIC: &[u8; 8] = b"TVSTEP1\0";
const FLAG_STAGE_C1_WITNESS_OPT: u32 = 1;
const FLAG_CAST_BRIDGE_OPEN: u32 = 2;
const MAX_SECTION: u64 = 1 << 28;
const ROOT_RECORD_LEN: usize = 53;

const OR14_TAIL_OFF: u64 = 7 << 22;
const OR14_TAIL_LOG: u32 = 22;
const MR14_FREE: (u64, u32) = (1 << 24, 24);
const BR14_FREE: (u64, u32) = (13 << 20, 20);
const EMB_OFF: u64 = 0;
const UNEMB_OFF: u64 = 1 << 20;
const VOCAB_LOG: u32 = 20;
const N_PARAMS: u64 = 8_655_104;

/// Llama Nano 8M recipe words: lr (6e-4), wd, beta1, beta2, eps, max_norm,
/// clip_eps.
const NANO_HYPER: [u32; 7] = [0x3A1D_4952, 0x3DCC_CCCD, 0x3F66_6666, 0x3F73_3333, 0x322B_CC77, 0x3F80_0000, 0x3586_37BD];

/// `(n_s_vars, n_model_vars, n_ff_vars, n_dim_vars, n_q_heads, n_kv_heads, n_vocab_vars)`.
const NANO_DIMS: (usize, usize, usize, usize, usize, usize, usize) = (8, 8, 10, 6, 4, 1, 12);
const NANO_SHAPE: (u32, u32, u32) = (1, 256, 8);
const NANO_SEQ: usize = 256;
const NANO_VOCAB: u32 = 4096;
const ROPE_THETA: f64 = 500_000.0;
const ROPE_LLAMA3: (f64, f64, f64, usize) = (32.0, 1.0, 4.0, 8192);

const BANNER: &str = "TV_M2_CHAIN VERIFIED [STAGE_C1_DEV_CONTRACT] steps=2 or14_links=1/1 | claim: closed weights, masked, \
conditions open (13): B2-6 7 open (1 forward C1b clear parts and public D_pub denominators, 2 head ce_probs not tied to the \
ce_exp LogUp*, 3 BwdDsiluPrime not LogUp-bound, 4 A17 not active on the exact-field backward, 5 twin-rule author, \
6 auditor pins, 7 step scope M1-bwd only); 8 Stage C.1: A10 clip and A9 AdamW witness-checked by the prover only, not in \
the proof (pending T7); 9 CAST-BRIDGE: AdamW reads an untied CPU f64 gradient (pending Stage B.3); 10 O_end MR14' and BR14' \
are not linked to the 0xB8 MR14 and BR14, 2 proofs per step joined by transcript digests (pending Stage C.2); 11 A17 per \
tensor, chosen and enforced by the prover only; 12 secret weights leave the device (D2H codes and gains, a 0600 tmpfs \
checkpoint for the 0xB8 sub-prover, shredded); 13 the step-2 0xB8 forward pins gamma = 1 while the AdamW-updated gains \
drive the gradient | from a committed start";

#[derive(Clone)]
struct TvStep {
    step_idx: u32,
    batch_digest: [u8; 32],
    hyper: [u32; 7],
    or14_in_rec: [u8; ROOT_RECORD_LEN],
    or14_out_rec: [u8; ROOT_RECORD_LEN],
    mr14_in_root: [u8; 32],
    bwd_stmt_digest: [u8; 32],
    flags: u32,
    o_end: Vec<u8>,
    expect: Vec<u8>,
    proof: Vec<u8>,
    digest: [u8; 32],
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("truncated container")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn arr<const K: usize>(&mut self) -> Result<[u8; K], String> {
        Ok(self.take(K)?.try_into().unwrap())
    }
    fn section(&mut self) -> Result<Vec<u8>, String> {
        let n = u64::from_le_bytes(self.take(8)?.try_into().unwrap());
        if n > MAX_SECTION {
            return Err("section too long".into());
        }
        Ok(self.take(n as usize)?.to_vec())
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect()
}

#[cfg(feature = "field_k3")]
mod v {
    use super::*;
    use std::io::{Read, Write};
    use std::path::PathBuf;
    use std::time::Instant;

    use zkml_reduction::fasr_next::c2p_verify::gf::E as VerE;
    use zkml_reduction::fasr_next::c2p_verify::verify::{
        verify_end_ext, Commitment, LinClaim, LinTerm, Regime, Shape, Statement, END_LAYER_FIELD, FIELD_GF3, MODE_H1K3E,
        ORACLE_BOUNDARY, ORACLE_END_MASK_EXT, ORACLE_MODEL, ORACLE_OPT_IN, ORACLE_OPT_OUT, SETTLED,
    };
    use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, Tag};
    use zkml_reduction::resident::model::sound::LayerSource;
    use zkml_reduction::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
    use zkml_reduction::skel::v4v::bwd::DsScales;
    use zkml_reduction::skel::v4v::bwd_head::{ce_scale, LossMask};
    use zkml_reduction::tv::m1_bwd_section::{M1BwdChainPayload, CHAIN_MAGIC};
    use zkml_reduction::verifier_boundary::verify_sound_inference_streamed_sv;
    use zkml_verifier::expectation::{ModelExpectation, PinMode};
    use zkml_verifier::profile::Profile;
    use zkml_verifier::statement_v14::{RootKind, RootRecord, DESIGN_M1_CHAIN, DESIGN_M1_STEP, DOMAIN_OPT, MODE_7, OR14_MAGIC};

    type Limbs = [u64; 3];
    type DerivedClaim = Vec<(u32, u64, u32, Vec<Limbs>, Limbs)>;
    const P_GL: u64 = 0xFFFF_FFFF_0000_0001;

    fn chain(label: &[u8]) -> Blake3Chain {
        Blake3Chain::new(label, MODE_H1K3E, FIELD_GF3, &[0u8; 32])
    }

    fn step_digest(body: &[u8]) -> [u8; 32] {
        let mut c = chain(b"tv/m2/tvstep");
        c.absorb(Tag::new(b"body"), body);
        c.digest()
    }

    fn batch_digest(tokens: &[u32]) -> [u8; 32] {
        let mut c = chain(b"tv/m2/batch");
        let b: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        c.absorb(Tag::new(b"tokens"), &b);
        c.digest()
    }

    pub fn parse(b: &[u8]) -> Result<TvStep, String> {
        let mut r = Rd { b, at: 0 };
        if r.take(8)? != MAGIC {
            return Err("bad magic".into());
        }
        let step_idx = r.u32()?;
        let batch_digest = r.arr::<32>()?;
        let mut hyper = [0u32; 7];
        for h in hyper.iter_mut() {
            *h = r.u32()?;
        }
        let or14_in_rec = r.arr::<ROOT_RECORD_LEN>()?;
        let or14_out_rec = r.arr::<ROOT_RECORD_LEN>()?;
        let mr14_in_root = r.arr::<32>()?;
        let bwd_stmt_digest = r.arr::<32>()?;
        let flags = r.u32()?;
        let o_end = r.section()?;
        let expect = r.section()?;
        let proof = r.section()?;
        let body_end = r.at;
        let digest = r.arr::<32>()?;
        if r.at != b.len() {
            return Err("trailing bytes".into());
        }
        if step_digest(&b[..body_end]) != digest {
            return Err("step digest mismatch".into());
        }
        Ok(TvStep { step_idx, batch_digest, hyper, or14_in_rec, or14_out_rec, mr14_in_root, bwd_stmt_digest, flags, o_end, expect, proof, digest })
    }

    fn step_pd(step_idx: u32) -> [u8; 32] {
        let mut pd = [0u8; 32];
        pd[0] = DESIGN_M1_STEP;
        pd[1..5].copy_from_slice(&step_idx.to_le_bytes());
        pd[5..13].copy_from_slice(OR14_MAGIC);
        pd
    }

    fn oend_tr(s: &TvStep) -> Blake3Chain {
        let mut tr = Blake3Chain::new(b"tv/m2_chain/o_end", MODE_H1K3E, FIELD_GF3, &step_pd(s.step_idx));
        tr.absorb(Tag::new(b"batch"), &s.batch_digest);
        let hb: Vec<u8> = s.hyper.iter().flat_map(|w| w.to_le_bytes()).collect();
        tr.absorb(Tag::new(b"hyper"), &hb);
        tr.absorb(Tag::new(b"flags"), &s.flags.to_le_bytes());
        tr.absorb(Tag::new(b"bwd"), &s.bwd_stmt_digest);
        tr.absorb(Tag::new(b"mr14"), &s.mr14_in_root);
        tr
    }

    fn aligned_blocks(mut lo: u64, hi: u64) -> Vec<(u64, u32)> {
        let mut v = Vec::new();
        while lo < hi {
            let mut k = if lo == 0 { 40 } else { lo.trailing_zeros() };
            while k > 0 && lo + (1u64 << k) > hi {
                k -= 1;
            }
            v.push((lo, k));
            lo += 1u64 << k;
        }
        v
    }

    struct ClaimSpec {
        terms: Vec<(u32, u64, u32)>,
        tie: bool,
    }

    fn claim_specs(step_idx: u32) -> Vec<ClaimSpec> {
        let mut v = vec![
            ClaimSpec {
                terms: vec![
                    (5, MR14_FREE.0, MR14_FREE.1),
                    (6, BR14_FREE.0, BR14_FREE.1),
                    (8, OR14_TAIL_OFF, OR14_TAIL_LOG),
                    (9, OR14_TAIL_OFF, OR14_TAIL_LOG),
                ],
                tie: false,
            },
            ClaimSpec { terms: vec![(5, EMB_OFF, VOCAB_LOG), (5, UNEMB_OFF, VOCAB_LOG)], tie: true },
        ];
        if step_idx == 1 {
            let terms = aligned_blocks(N_PARAMS, OR14_TAIL_OFF).into_iter().map(|(o, k)| (8, o, k)).collect();
            v.push(ClaimSpec { terms, tie: false });
        }
        v
    }

    fn canon(x: zkml_reduction::goldilocks::Goldilocks) -> u64 {
        use ark_ff::PrimeField;
        x.into_bigint().0[0]
    }

    fn neg(a: Limbs) -> Limbs {
        a.map(|x| if x == 0 { 0 } else { P_GL - x })
    }

    fn derive_claims(s: &TvStep, roots5: &[[u8; 32]; 5]) -> Vec<DerivedClaim> {
        let mut ch = Blake3Chain::new(b"tv/m2_chain/claim_points", MODE_H1K3E, FIELD_GF3, &step_pd(s.step_idx));
        ch.absorb(Tag::new(b"roots"), &roots5.concat());
        ch.absorb(Tag::new(b"batch"), &s.batch_digest);
        let hb: Vec<u8> = s.hyper.iter().flat_map(|w| w.to_le_bytes()).collect();
        ch.absorb(Tag::new(b"hyper"), &hb);
        ch.absorb(Tag::new(b"bwd"), &s.bwd_stmt_digest);
        ch.absorb(Tag::new(b"mr14"), &s.mr14_in_root);
        let mut draw = |tag: &'static [u8]| -> Limbs {
            let v = ch.squeeze_coords(Tag::new(tag), 3);
            [canon(v[0]), canon(v[1]), canon(v[2])]
        };
        let mut out = Vec::new();
        for spec in claim_specs(s.step_idx) {
            let mut terms = Vec::new();
            if spec.tie {
                let mut c = draw(b"coef");
                if c == [0, 0, 0] {
                    c = [1, 0, 0];
                }
                let ls = spec.terms[0].2;
                let pt: Vec<Limbs> = (0..ls).map(|_| draw(b"pt")).collect();
                terms.push((spec.terms[0].0, spec.terms[0].1, ls, pt.clone(), c));
                terms.push((spec.terms[1].0, spec.terms[1].1, spec.terms[1].2, pt, neg(c)));
            } else {
                for (o, off, ls) in spec.terms {
                    let mut c = draw(b"coef");
                    if c == [0, 0, 0] {
                        c = [1, 0, 0];
                    }
                    let pt: Vec<Limbs> = (0..ls).map(|_| draw(b"pt")).collect();
                    terms.push((o, off, ls, pt, c));
                }
            }
            out.push(terms);
        }
        out
    }

    fn ver_e(l: Limbs) -> VerE {
        let mut raw = [0u8; 24];
        for i in 0..3 {
            raw[8 * i..8 * i + 8].copy_from_slice(&l[i].to_le_bytes());
        }
        VerE::from_bytes(&raw).expect("canonical E")
    }

    pub fn parse_or14(b: &[u8; ROOT_RECORD_LEN]) -> Result<RootRecord, String> {
        if &b[..8] != OR14_MAGIC || u32::from_le_bytes(b[8..12].try_into().unwrap()) != DOMAIN_OPT {
            return Err("FASROR14 magic or domain".into());
        }
        let r = RootRecord::from_bytes(b).map_err(|e| format!("FASROR14 decode: {e:?}"))?;
        if r.kind != RootKind::OptState || r.log_n != 26 || r.log_m != 6 || r.mode != MODE_7 || r.bytes()[..] != b[..] {
            return Err("FASROR14 kind, shape, mode or encoding".into());
        }
        Ok(r)
    }

    fn need(ok: bool, why: &str) -> Result<(), String> {
        if ok { Ok(()) } else { Err(why.to_string()) }
    }

    fn same_f64(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits()
    }

    /// The RoPE table digest of Llama 3.2 at the Nano shape, for the 2 CR grids.
    fn nano_rope_format(digest: &[u8; 32]) -> Option<RopeTableFormat> {
        let (factor, low_freq_factor, high_freq_factor, original_max_position) = ROPE_LLAMA3;
        let scaling = Llama3RopeScaling { factor, low_freq_factor, high_freq_factor, original_max_position };
        [RopeTableFormat::Fp8Cr, RopeTableFormat::Bf16Cr].into_iter().find(|&table_format| {
            let cfg = RopeConfig { n_seq_vars: NANO_DIMS.0, n_dim_vars: NANO_DIMS.3, q_base: 0, theta_base: ROPE_THETA, llama3_scaling: Some(scaling), table_format };
            let spec = cfg.spec();
            spec.cr_unproven == 0 && zkml_reduction::stmt_v13::rope_digest(&spec) == *digest
        })
    }

    /// Policy fields of the prover-supplied expectation, pinned to Llama Nano 8M.
    fn pin_expectation(e: &ModelExpectation) -> Result<String, String> {
        let d = &e.dims;
        let dims = (d.n_s_vars, d.n_model_vars, d.n_ff_vars, d.n_dim_vars, d.n_q_heads, d.n_kv_heads, d.n_vocab_vars);
        need(dims == NANO_DIMS, &format!("expectation dims {dims:?} are not Llama Nano 8M {NANO_DIMS:?}"))?;
        need(e.layers.len() == NANO_SHAPE.2 as usize, &format!("expectation has {} layers, not {}", e.layers.len(), NANO_SHAPE.2))?;
        let r = &e.rope;
        need(
            (r.n_seq_vars, r.n_dim_vars, r.q_base) == (NANO_DIMS.0, NANO_DIMS.3, 0),
            &format!("RoPE shape ({}, {}, {}) is not (8, 6, 0)", r.n_seq_vars, r.n_dim_vars, r.q_base),
        )?;
        need(same_f64(r.theta_base, ROPE_THETA), &format!("RoPE theta_base {} is not Llama 3.2's {ROPE_THETA}", r.theta_base))?;
        let l3 = r.llama3_scaling.map(|(a, b, c, o)| (a.to_bits(), b.to_bits(), c.to_bits(), o));
        let want = (ROPE_LLAMA3.0.to_bits(), ROPE_LLAMA3.1.to_bits(), ROPE_LLAMA3.2.to_bits(), ROPE_LLAMA3.3);
        need(l3 == Some(want), &format!("RoPE scaling {:?} is not Llama 3.2's {ROPE_LLAMA3:?}", r.llama3_scaling))?;
        need(e.profile == Profile::PrivateWeights, &format!("profile {:?} is not private weights", e.profile))?;
        need(e.pin == PinMode::Registered, &format!("pin mode {:?} is not registered", e.pin))?;
        need(e.min_soundness_epoch == zkml_verifier::wire::SOUNDNESS_EPOCH, &format!("soundness epoch {} is not {}", e.min_soundness_epoch, zkml_verifier::wire::SOUNDNESS_EPOCH))?;
        let pcs = zkml_reduction::tv::f8_step_wire::pcs_floor_pins(e.min_pcs_queries)?;
        need(e.layer_design().0 == DESIGN_M1_CHAIN, &format!("layer design {:#04x} is not {DESIGN_M1_CHAIN:#04x}", e.layer_design().0))?;
        need(e.eos_ids.is_empty() && e.response.len() == 1, "the step proof must emit exactly 1 token and no EOS list")?;
        let toks = e.token_ids.as_ref().ok_or("the expectation names no token ids")?;
        need(toks.len() == NANO_SEQ && toks.iter().all(|&t| t < NANO_VOCAB), &format!("expectation has {} token ids, not {NANO_SEQ} below {NANO_VOCAB}", toks.len()))?;
        let pins = e.v4_pins().ok_or("the expectation has no version-4 pins")?;
        need(pins.mode == MODE_7 && pins.shape == NANO_SHAPE, &format!("v4 pins mode {} shape {:?} are not mode 7 {NANO_SHAPE:?}", pins.mode, pins.shape))?;
        let svr = e.statement_version();
        need(svr.stmt_version == zkml_verifier::fasr_next::STMT_DEV, &format!("statement byte {:#04x} is not {:#04x}", svr.stmt_version, zkml_verifier::fasr_next::STMT_DEV))?;
        let sb = svr.sb13.as_ref().ok_or("the statement has no SB13 block")?;
        need(sb.fp8_grid == zkml_verifier::statement_v13::GRID_OCP448, &format!("fp8 grid {:#04x} is not OCP 448", sb.fp8_grid))?;
        need(same_f64(sb.rope_theta, ROPE_THETA), &format!("SB13 rope_theta {} is not {ROPE_THETA}", sb.rope_theta))?;
        let sl3 = sb.llama3.map(|(a, b, c, o)| (a.to_bits(), b.to_bits(), c.to_bits(), o as usize));
        need(sl3 == Some(want), &format!("SB13 llama3 {:?} is not {ROPE_LLAMA3:?}", sb.llama3))?;
        need(sb.weights_sha256 == [0u8; 32], "SB13 row 6 must be 32 zero bytes under private weights")?;
        let fmt = nano_rope_format(&sb.rope_table_digest).ok_or("SB13 RoPE table digest is not the recomputed Llama 3.2 Nano table")?;
        need(r.table_format == fmt as u8, &format!("RoPE table format {} differs from the digest's {fmt:?}", r.table_format))?;
        Ok(format!(
            "dims=nano8m rope=llama3.2(theta {ROPE_THETA}, {fmt:?}) profile=private-weights pin=registered stmt={:#04x} design={DESIGN_M1_CHAIN:#04x} {pcs}",
            svr.stmt_version
        ))
    }

    /// The backward statement of the section tail, checked against Nano's canonical one.
    fn derive_bwd_statement(sec: &[u8]) -> Result<([u8; 32], String), String> {
        let q = (8..sec.len().saturating_sub(7))
            .find(|&q| sec[q..q + 8] == CHAIN_MAGIC && u64::from_le_bytes(sec[q - 8..q].try_into().unwrap()) == (sec.len() - q) as u64)
            .ok_or("no TVBWDCH2 payload at the section end")?;
        let p = M1BwdChainPayload::decode(&sec[q..]).map_err(|e| format!("TVBWDCH2 payload: {e:?}"))?;
        need(p.shape == NANO_SHAPE && p.gains, &format!("backward shape {:?} gains {} are not {NANO_SHAPE:?} with gains", p.shape, p.gains))?;
        let mask = match &p.loss_mask {
            LossMask::Full => "Full".to_string(),
            LossMask::Public(m) => format!("Public(weight {})", m.weight()),
            LossMask::Private => "Private".to_string(),
        };
        need(p.loss_mask == LossMask::Full, &format!("backward loss mask {mask} is not Full"))?;
        need(p.ds_scales == DsScales::default(), &format!("backward ds scales {:?} are not the default", p.ds_scales))?;
        let ce = ce_scale(&LossMask::Full, NANO_SHAPE.1).map_err(|r| r.why)?;
        need(p.ce_scale == ce, &format!("backward CE scale n={} is not n={}", p.ce_scale.n, ce.n))?;
        need(p.adamw_mr_next.is_none(), "backward statement names a next model root")?;
        need(p.layer_rf_fracs.len() == 2 * NANO_SHAPE.2 as usize, &format!("{} layer rf fracs, not 16", p.layer_rf_fracs.len()))?;
        Ok((p.statement_digest(), format!("loss_mask=Full ce_n={} ds_scales=0 final_rf_frac={}", ce.n, p.final_rf_frac)))
    }

    /// A 0600 file at an unpredictable path, unlinked on drop.
    struct TempProof(PathBuf);

    impl TempProof {
        fn new(bytes: &[u8]) -> Result<Self, String> {
            use std::hash::{BuildHasher, Hasher};
            use std::os::unix::fs::OpenOptionsExt;
            let dir = if std::path::Path::new("/dev/shm").is_dir() { PathBuf::from("/dev/shm") } else { std::env::temp_dir() };
            for _ in 0..16 {
                let mut h = std::collections::hash_map::RandomState::new().build_hasher();
                h.write_u32(std::process::id());
                h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
                let p = dir.join(format!("tv_m2_verify_{:016x}.zkp", h.finish()));
                match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&p) {
                    Ok(mut f) => {
                        let t = TempProof(p);
                        f.write_all(bytes).map_err(|e| format!("write temp proof: {e}"))?;
                        return Ok(t);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(format!("create temp proof: {e}")),
                }
            }
            Err("no free temp proof name".into())
        }
        fn path(&self) -> String {
            self.0.to_string_lossy().to_string()
        }
    }

    impl Drop for TempProof {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    struct B8Out {
        tokens: Vec<u32>,
        mr14: [u8; 32],
        line: String,
        pins: String,
        bwd: String,
        ms: f64,
    }

    /// The `0xB8` proof of a step through the `zkml_verify_file` pipeline.
    fn verify_0xb8(s: &TvStep) -> Result<B8Out, String> {
        let e = ModelExpectation::from_bytes(&s.expect).map_err(|e| format!("expectation: {e:?}"))?;
        zkml_reduction::privacy_profile::adopt(e.profile)?;
        let pins = pin_expectation(&e)?;
        let tmp = TempProof::new(&s.proof)?;
        let tmp_s = tmp.path();
        let (sec, _) = zkml_reduction::skel::read_section_file(&tmp_s).map_err(|e| format!("section: {e}"))?;
        let (bwd_digest, bwd) = derive_bwd_statement(&sec)?;
        drop(sec);
        need(s.bwd_stmt_digest == bwd_digest, "header bwd_stmt_digest differs from the verifier-derived backward statement")?;
        let svr = e.statement_version();
        if let Some(line) = zkml_verifier::fasr_next::dev_statement_refusal_line(svr.stmt_version) {
            return Err(line);
        }
        svr.port_ok().map_err(|w| format!("statement version: {w}"))?;
        zkml_reduction::fp8::set_grid(zkml_reduction::fp8::Fp8Grid::Ocp448).map_err(|_| "fp8 grid already set")?;
        let design = e.layer_design();
        design.allowed_at(svr.stmt_version).map_err(|w| format!("layer design: {w}"))?;
        let stages = zkml_reduction::skel::Stages::from_design(design);
        zkml_reduction::skel::v4v::bwd::route_ok(stages, svr.stmt_version).map_err(|w| format!("layer design: {w}"))?;
        need(stages.bwd && stages.chain, "the step proof must be design full,c2p,bwd,chain")?;
        let sb = zkml_verifier::statement_v13::first_absorb_any_design(svr.stmt_version, svr.sb13.as_ref(), svr.n_g, design)
            .map_err(|w| format!("statement version: {w}"))?;
        zkml_reduction::skel::adopt(stages, svr.stmt_version, sb)?;
        zkml_reduction::skel::layer_profile_ok()?;
        need(zkml_reduction::skel::has_section(&tmp_s).map_err(|e| e.to_string())?, "no new-design section")?;
        need(
            zkml_verifier::fasr_next::base_version(svr.stmt_version) == zkml_verifier::statement_v14::STMT_V14,
            "not a version-4 statement",
        )?;
        let doors = zkml_reduction::skel::v4v::Doors::TrainingDev;
        let (stmt, streamed) = zkml_reduction::skel::v4v::open_v4(&tmp_s, &svr, Some(design), e.v4_pins(), doors).map_err(|r| r.line())?;
        zkml_reduction::skel::v4drv::pin_bwd_statement(bwd_digest);
        need(stmt.shape_ok_for_design(Some(design)), "statement shape")?;
        e.check(&stmt).map_err(|w| format!("expectation: {w}"))?;
        let t0 = Instant::now();
        let fetch = |i: usize| streamed.layer(i);
        let ok = verify_sound_inference_streamed_sv(
            &stmt,
            svr.sb13.as_ref(),
            &streamed.proof,
            &LayerSource::Streamed { n: streamed.len(), fetch: &fetch, probes: streamed.probes() },
        ) && zkml_reduction::skel::sites_drained();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        drop(tmp);
        if !ok {
            let r = zkml_reduction::skel::v4drv::refusal().map(|r| r.line()).unwrap_or_default();
            return Err(format!("0xB8 verification failed {r}"));
        }
        let line = zkml_reduction::skel::v4drv::bwd_open_line().ok_or("no backward open line")?;
        let pinned = format!("backward statement pinned ({})", hex(&bwd_digest));
        for want in ["waivers=0", " 0 pending views", "head_normed_fwd_tie", "168/168 layer forward-point ties", "conditions open (7)", pinned.as_str()] {
            need(line.contains(want), &format!("backward line lacks `{want}`"))?;
        }
        let tokens = stmt.token_ids.clone().ok_or("private prompt: no token ids")?;
        need(tokens.len() == NANO_SEQ, &format!("the 0xB8 statement has {} token ids, not {NANO_SEQ}", tokens.len()))?;
        let mr14 = zkml_reduction::skel::v4drv::with(|v| Ok(v.model_record().root)).ok_or("no MR14 record")?;
        Ok(B8Out { tokens, mr14, line, pins, bwd, ms })
    }

    fn read_input(path: &str) -> Result<Vec<u8>, String> {
        if path == "-" {
            let mut b = Vec::new();
            std::io::stdin().read_to_end(&mut b).map_err(|e| format!("read stdin: {e}"))?;
            Ok(b)
        } else {
            std::fs::read(path).map_err(|e| format!("read {path}: {e}"))
        }
    }

    pub fn verify_step(path: &str) -> Result<String, String> {
        let t_all = Instant::now();
        let s = parse(&read_input(path)?)?;
        need(s.flags == FLAG_STAGE_C1_WITNESS_OPT | FLAG_CAST_BRIDGE_OPEN, "disclosure flags (Stage C.1 optimizer, CAST-BRIDGE) missing")?;
        let lr = s.hyper[0];
        need(lr >> 31 == 0 && lr & 0x7FFF_FFFF != 0 && lr & 0x7FFF_FFFF < 0x7F80_0000, "lr must be finite and > 0")?;
        need(s.hyper == NANO_HYPER, "hyperparameters differ from the declared recipe")?;
        need(s.step_idx >= 1, "step index starts at 1")?;
        let rin = parse_or14(&s.or14_in_rec)?;
        let rout = parse_or14(&s.or14_out_rec)?;
        need(rin.root != rout.root, "OR14_in equals OR14_out")?;
        need(s.o_end.len() > 96, "O_end section too short")?;

        let b8 = verify_0xb8(&s)?;
        need(batch_digest(&b8.tokens) == s.batch_digest, "batch digest differs from the 0xB8 token ids")?;
        need(b8.mr14 == s.mr14_in_root, "MR14 root of the 0xB8 proof differs from the header")?;

        let t0 = Instant::now();
        let root = |k: usize| -> [u8; 32] { s.o_end[32 * k..32 * k + 32].try_into().unwrap() };
        let roots5 = [root(0), root(1), rin.root, rout.root, root(2)];
        let wire = &s.o_end[96..];
        let shapes = [(ORACLE_MODEL, 26, 6), (ORACLE_BOUNDARY, 24, 3), (ORACLE_OPT_IN, 26, 6), (ORACLE_OPT_OUT, 26, 6), (ORACLE_END_MASK_EXT, 22, 1)];
        let cs: Vec<Commitment> = shapes
            .iter()
            .zip(roots5)
            .map(|(&(oracle, log_n, log_m), root)| Commitment { root, log_n, log_m, layer: END_LAYER_FIELD, oracle, mode: MODE_H1K3E })
            .collect();
        let st = Statement {
            field_id: FIELD_GF3,
            regime: Regime::Unique,
            params: SETTLED,
            layer: END_LAYER_FIELD,
            mode: MODE_H1K3E,
            shapes: shapes.iter().map(|&(oracle, log_n, log_m)| Shape { log_n, log_m, oracle }).collect(),
        };
        let lin: Vec<LinClaim> = derive_claims(&s, &roots5)
            .into_iter()
            .map(|c| LinClaim {
                terms: c
                    .into_iter()
                    .map(|(oracle, offset, log_size, pt, coef)| LinTerm { oracle, offset, log_size, point: pt.into_iter().map(ver_e).collect(), coef: ver_e(coef) })
                    .collect(),
                value: ver_e([0, 0, 0]),
            })
            .collect();
        let exp = [(ORACLE_OPT_IN, rin.root), (ORACLE_OPT_OUT, rout.root)];
        verify_end_ext(&mut oend_tr(&s), &st, &SETTLED, &cs, &vec![vec![]; 5], &lin, &exp, wire).map_err(|e| format!("O_end: {e:?}"))?;
        let oend_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(format!(
            "TV_M2_STEP VERIFIED step={} step_digest={} 0xb8_verify_ms={:.1} o_end_verify_ms={oend_ms:.1} step_verify_ms={:.1} \
             mr14_0xb8={} or14_in={} or14_out={} batch={} lin_claims={} | pins: {} | bwd statement (verifier-derived): {} | 0xB8: {} | \
             flags: Stage C.1 optimizer witness-checked (pending T7), CAST-BRIDGE untied (pending Stage B.3)",
            s.step_idx,
            hex(&s.digest),
            b8.ms,
            t_all.elapsed().as_secs_f64() * 1e3,
            hex(&b8.mr14),
            hex(&rin.root),
            hex(&rout.root),
            hex(&s.batch_digest[..8]),
            lin.len(),
            b8.pins,
            b8.bwd,
            b8.line,
        ))
    }

    /// Verify the in-memory bytes in a child (one `skel::adopt` per process).
    fn verify_in_child(exe: &std::path::Path, bytes: &[u8], label: &str) -> Result<String, String> {
        let mut child = std::process::Command::new(exe)
            .env_clear()
            .args(["--step", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn: {e}"))?;
        let mut stdin = child.stdin.take().ok_or("no child stdin")?;
        let (wrote, out) = std::thread::scope(|sc| {
            let w = sc.spawn(move || stdin.write_all(bytes));
            let out = child.wait_with_output();
            (matches!(w.join(), Ok(Ok(()))), out)
        });
        let out = out.map_err(|e| format!("{label}: child: {e}"))?;
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        let line = text.lines().find(|l| l.starts_with("TV_M2_STEP VERIFIED")).map(str::to_string);
        match (out.status.success() && wrote, line) {
            (true, Some(l)) => Ok(l),
            _ => {
                let why = text.lines().chain(String::from_utf8_lossy(&out.stderr).lines()).find(|l| l.starts_with("REFUSED")).map(str::to_string);
                Err(format!("step file {label} refused: {}", why.unwrap_or_default()))
            }
        }
    }

    pub fn verify_chain(p1: &str, p2: &str, pin: &str) -> Result<String, String> {
        let t0 = Instant::now();
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let b1 = std::fs::read(p1).map_err(|e| format!("read {p1}: {e}"))?;
        let b2 = std::fs::read(p2).map_err(|e| format!("read {p2}: {e}"))?;
        let s1 = parse(&b1)?;
        let s2 = parse(&b2)?;
        let mut lines = Vec::new();
        for (b, s, p) in [(&b1, &s1, p1), (&b2, &s2, p2)] {
            let l = verify_in_child(&exe, b, p)?;
            let echoed = l.split("step_digest=").nth(1).and_then(|x| x.get(..64)).unwrap_or("");
            need(echoed == hex(&s.digest), &format!("step file {p}: the child verified other bytes"))?;
            lines.push(l);
        }
        need(s1.step_idx == 1 && s2.step_idx == 2, "step indices must be 1 then 2")?;
        need(s1.or14_out_rec == s2.or14_in_rec, "OR14_out(1) != OR14_in(2) (53-byte record)")?;
        need(s1.or14_in_rec != s2.or14_out_rec, "OR14_in(1) equals OR14_out(2) (a cycle)")?;
        let pin_b = unhex(pin).ok_or("--expect-state-in is not hex")?;
        let r1 = parse_or14(&s1.or14_in_rec)?;
        match pin_b.len() {
            ROOT_RECORD_LEN => need(pin_b[..] == s1.or14_in_rec[..], "OR14_in(1) differs from the committed start pin")?,
            32 => need(pin_b[..] == r1.root[..], "OR14_in(1) root differs from the committed start pin")?,
            _ => return Err("--expect-state-in needs 53 or 32 bytes".into()),
        }
        need(s1.batch_digest != s2.batch_digest, "the 2 steps use the same batch")?;
        need(s1.or14_in_rec != s1.or14_out_rec && s2.or14_in_rec != s2.or14_out_rec, "OR14_in equals OR14_out")?;
        need(s1.mr14_in_root != s2.mr14_in_root, "MR14_in(1) equals MR14_in(2)")?;
        need(s1.hyper == s2.hyper, "hyperparameters differ between steps")?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(format!("{}\n{}\nTV_M2_CHAIN chain_verify_ms={ms:.1} start_pin={} link={}\n{BANNER}", lines[0], lines[1], hex(&r1.root), hex(&parse_or14(&s2.or14_in_rec)?.root)))
    }
}

/// `--f8-chain`: the `M2` handoff of 2 public `0xF8` step statements.
#[cfg(feature = "field_k3")]
mod f8 {
    use super::hex;
    use std::io::Read;
    use std::time::Instant;

    use zkml_reduction::tv::f8_contract::{
        check_start_pin, verify_m2_f8_handoff_bytes, F8Class, F8HandoffReport, F8Mode, F8Refusal, F8Res, F8StepStatement, F8_STMT_LEN,
        NAME_BATCH, NAME_CODEC, NAME_STEP_INDEX, NAME_STMT_BYTE,
    };
    use zkml_verifier::fasr_next::is_part_f;

    pub const NAME_BATCH_PIN: &str = "BatchPin";
    pub const NAME_PIN_FORMAT: &str = "PinFormat";
    pub const NAME_STMT_FILE: &str = "StatementFile";
    pub const NAME_DATASET_PIN: &str = "DatasetRootPin";
    pub const USAGE: &str = "tv_m2_verify --f8-chain ARCHIVE1 ARCHIVE2 --expect-start-or14 HEX32 [--expect-batch1 HEX32] \
                             [--expect-batch2 HEX32] [--expect-dataset-root HEX32] [--dev-mode]";
    pub const INSPECT_USAGE: &str = "tv_m2_verify --f8-inspect-chain STMT1 STMT2 --expect-start-or14 HEX32 [--expect-batch1 HEX32] \
                                     [--expect-batch2 HEX32] [--dev-mode]";
    const CLAIM: &str = "closed weights, masked, conditions open";
    const OBLIGATIONS: usize = 6;

    /// The handoff over the exact statement bytes.
    pub type Handoff = fn(&[u8], &[u8]) -> F8Res<F8HandoffReport>;

    #[derive(Debug)]
    pub struct Opts<'a> {
        pub p1: &'a str,
        pub p2: &'a str,
        pub start: Option<[u8; 32]>,
        pub batch1: Option<[u8; 32]>,
        pub batch2: Option<[u8; 32]>,
        /// `H_D`: only `.tvf8` archives carry the openings it is checked on.
        pub dataset_root: Option<[u8; 32]>,
        pub dev_mode: bool,
    }

    #[derive(Debug)]
    pub enum CliErr {
        Usage(String),
        Refused(F8Refusal),
    }

    #[derive(Debug)]
    pub struct Verdict {
        pub ok_line: String,
        pub handoff_line: String,
        pub banner: String,
    }

    fn refusal(name: &'static str, why: impl Into<String>) -> F8Refusal {
        F8Refusal { class: F8Class::Handoff, name, why: why.into() }
    }

    fn need(ok: bool, name: &'static str, why: impl FnOnce() -> String) -> F8Res<()> {
        if ok { Ok(()) } else { Err(refusal(name, why())) }
    }

    /// Exactly 64 ASCII hex digits.
    fn hex32(s: &str) -> Option<[u8; 32]> {
        if s.len() != 64 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, o) in out.iter_mut().enumerate() {
            *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(out)
    }

    pub fn parse_args<'a>(rest: &[&'a str]) -> Result<Opts<'a>, CliErr> {
        let (p1, p2, flags) = match rest {
            [a, b, f @ ..] if !a.starts_with("--") && !b.starts_with("--") => (*a, *b, f),
            _ => return Err(CliErr::Usage("--f8-chain needs 2 statement files before its flags".into())),
        };
        let mut o = Opts { p1, p2, start: None, batch1: None, batch2: None, dataset_root: None, dev_mode: false };
        let mut it = flags.iter();
        while let Some(&flag) = it.next() {
            let slot = match flag {
                "--dev-mode" if !o.dev_mode => {
                    o.dev_mode = true;
                    continue;
                }
                "--expect-start-or14" => &mut o.start,
                "--expect-batch1" => &mut o.batch1,
                "--expect-batch2" => &mut o.batch2,
                "--expect-dataset-root" => &mut o.dataset_root,
                _ => return Err(CliErr::Usage(format!("unknown or repeated flag `{flag}`"))),
            };
            let val = it.next().ok_or_else(|| CliErr::Usage(format!("{flag} needs a value")))?;
            if slot.is_some() {
                return Err(CliErr::Usage(format!("{flag} given twice")));
            }
            *slot = Some(hex32(val).ok_or_else(|| CliErr::Refused(refusal(NAME_PIN_FORMAT, format!("{flag} needs 64 hex digits"))))?);
        }
        if o.start.is_none() {
            return Err(CliErr::Usage("--f8-chain needs --expect-start-or14: the committed start (D23)".into()));
        }
        Ok(o)
    }

    /// `Some(true)` for a `.tvf8` archive, `None` when the file cannot be read.
    fn is_archive_file(path: &str) -> Option<bool> {
        let mut m = Vec::with_capacity(8);
        std::fs::File::open(path).ok()?.take(8).read_to_end(&mut m).ok()?;
        Some(zkml_reduction::tv::f8_step_wire::is_archive(&m))
    }

    fn read_stmt(path: &str, which: u32) -> F8Res<Vec<u8>> {
        let f = std::fs::File::open(path).map_err(|e| refusal(NAME_STMT_FILE, format!("step {which}: open {path}: {e}")))?;
        let mut b = Vec::with_capacity(F8_STMT_LEN + 1);
        f.take(F8_STMT_LEN as u64 + 1).read_to_end(&mut b).map_err(|e| refusal(NAME_STMT_FILE, format!("step {which}: read {path}: {e}")))?;
        Ok(b)
    }

    fn decode(b: &[u8], which: u32) -> F8Res<F8StepStatement> {
        need(b.len() <= F8_STMT_LEN, NAME_CODEC, || format!("step {which}: more than {F8_STMT_LEN} bytes"))?;
        F8StepStatement::decode(b).map_err(|e| F8Refusal { why: format!("step {which}: {}", e.why), ..e })
    }

    pub fn verify(b1: &[u8], b2: &[u8], o: &Opts, mode: F8Mode, handoff: Handoff) -> F8Res<Verdict> {
        let t0 = Instant::now();
        need(!o.dev_mode || mode == F8Mode::Dev, NAME_STMT_BYTE, || "--dev-mode needs a stmt_dev build: a record build admits no DEV statement".into())?;
        need(o.dataset_root.is_none(), NAME_DATASET_PIN, || "--expect-dataset-root needs 2 .tvf8 archives: a statement holds no H_D opening".into())?;
        let (s1, s2) = (decode(b1, 1)?, decode(b2, 2)?);
        let rep = handoff(b1, b2)?;
        let bound = rep.obligations == OBLIGATIONS
            && rep.steps == (s1.step_index, s2.step_index)
            && rep.digests == (s1.digest(), s2.digest())
            && rep.link_root == s1.or14_out_root
            && rep.layout_digest == s1.layout_digest;
        need(bound, NAME_CODEC, || format!("the handoff report ({} obligations) differs from the decoded statements", rep.obligations))?;
        need(rep.steps == (1, 2), NAME_STEP_INDEX, || format!("M2 is steps 1 then 2, got {} then {}", rep.steps.0, rep.steps.1))?;
        if let Some(pin) = &o.start {
            check_start_pin(&s1, pin)?;
        }
        if let (Some(a), Some(b)) = (&o.batch1, &o.batch2) {
            need(a != b, NAME_BATCH, || "--expect-batch1 equals --expect-batch2".into())?;
        }
        let mut pinned = 0;
        for (which, pin, s) in [(1, &o.batch1, &s1), (2, &o.batch2, &s2)] {
            if let Some(p) = pin {
                need(s.batch_digest == *p, NAME_BATCH_PIN, || format!("step {which}: batch digest differs from --expect-batch{which}"))?;
                pinned += 1;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let ver = s1.stmt_version;
        let dev = mode == F8Mode::Dev || is_part_f(ver);
        let start = o.start.map_or_else(|| "unchecked".to_string(), |p| hex(&p));
        let ok_line = format!(
            "TV_M2_F8_INSPECT OK obligations={}/{OBLIGATIONS} or14_link={} steps=1->2 start_pin={start} batch1={} batch2={} batch_pins={pinned}/2 \
             stmt1={} stmt2={} layout={} stmt_byte={ver:#04x} mode={} proofs_opened=0/2 verify_ms={ms:.3}",
            rep.obligations,
            hex(&rep.link_root),
            hex(&s1.batch_digest),
            hex(&s2.batch_digest),
            hex(&rep.digests.0),
            hex(&rep.digests.1),
            hex(&rep.layout_digest),
            if mode == F8Mode::Dev { "dev" } else { "record" },
        );
        let mut open = vec![
            "statements only: this mode opens neither 0xF8 step proof (the composed step verifier comes with the B3-4b join), so no \
             statement is yet tied to a verified proof transcript, and the open conditions of each step proof add to these"
                .to_string(),
        ];
        if dev {
            open.push(format!("DEV statement byte {ver:#04x}: no record statement byte admits design 0xf8, so a record build refuses"));
        }
        open.push(
            "the forward statement digests and MR14_in roots are bound only as non-zero and distinct across the 2 steps, and the \
             backward statement digests are bound only as non-zero, not re-derived here"
                .into(),
        );
        open.push(format!("the batch digests are not opened against a registered dataset root H_D (TV-C12); {pinned}/2 match operator pins"));
        open.push("the 2-step simulator leak test and the 2-opening accounting of the shared commitment OR14_out(1) = OR14_in(2) are open (TV-C11)".into());
        if o.start.is_none() {
            open.push("no committed start pin: OR14_in(1) is not checked against --expect-start-or14".into());
        }
        let claim = format!("{CLAIM} ({}){}", open.len(), if o.start.is_some() { ", from a committed start" } else { "" });
        let tag = if dev { format!(" [DEV {ver:#04x}, not of record]") } else { String::new() };
        let list: Vec<String> = open.iter().enumerate().map(|(i, c)| format!("{} {c}", i + 1)).collect();
        let banner = format!("TV_M2_F8_CHAIN METADATA ONLY{tag} steps=2 or14_links=1/1 proofs_opened=0/2 | scope: {claim} | open: {}", list.join("; "));
        Ok(Verdict { ok_line, handoff_line: rep.line(), banner })
    }

    pub fn verify_files(o: &Opts, mode: F8Mode, handoff: Handoff) -> F8Res<Verdict> {
        let b1 = read_stmt(o.p1, 1)?;
        let b2 = read_stmt(o.p2, 2)?;
        verify(&b1, &b2, o, mode, handoff)
    }

    /// A successful inspection checks only metadata. Proof mode requires two archives.
    pub fn run(rest: &[&str], inspect: bool) -> u8 {
        let o = match parse_args(rest) {
            Ok(o) => o,
            Err(CliErr::Usage(why)) => {
                let usage = if inspect { INSPECT_USAGE } else { USAGE };
                eprintln!("{why}\nusage: {usage}");
                return 2;
            }
            Err(CliErr::Refused(r)) => {
                println!("{}", r.line());
                return 1;
            }
        };
        let archive_count = [o.p1, o.p2].into_iter().filter(|p| is_archive_file(p) == Some(true)).count();
        if !inspect {
            if archive_count == 2 {
                return super::tvf8::run_chain(&o);
            }
            println!("{}", refusal(NAME_STMT_FILE, format!("{archive_count} .tvf8 archive(s) found; proof verification needs 2")).line());
            return 1;
        }
        if archive_count != 0 {
            println!("{}", refusal(NAME_STMT_FILE, "inspection takes statement files, not proof archives").line());
            return 1;
        }
        match verify_files(&o, F8Mode::of_build(), verify_m2_f8_handoff_bytes) {
            Ok(v) => {
                println!("{}\n{}\n{}", v.ok_line, v.handoff_line, v.banner);
                0
            }
            Err(r) => {
                println!("{}", r.line());
                1
            }
        }
    }
}

/// The optimizer verifier, read-only.
#[cfg(feature = "field_k3")]
#[allow(dead_code)]
#[path = "tv_opt19_verify.rs"]
mod opt19v;

/// `.tvf8` step archives: `--f8-step` (1 step per process) and the chain.
#[cfg(feature = "field_k3")]
mod tvf8 {
    use std::io::{Read, Write};
    use std::time::Instant;

    use super::opt19v::opt19 as o19;
    use zkml_reduction::tv::f8_contract::{F8Mode, F8StepStatement, F8_STMT_LEN};
    use zkml_reduction::tv::f8_step_wire::{self as w, F8StepEcho, Opt19Facts};
    use zkml_reduction::tv::run_registration::RunRegistration;

    pub const STEP_USAGE: &str =
        "tv_m2_verify --f8-step FILE|- [--expect-batch HEX32] [--expect-or14-in HEX32] [--expect-dataset-root HEX32]";
    const MAX_ARCHIVE: u64 = 1 << 30;

    /// The optimizer part through the `tv_opt19_verify` pipeline, its AdamW
    /// step pinned to the statement's step index.
    pub fn opt19(bytes: &[u8], or_in: &[u8; 32], step_t: u32) -> Result<Opt19Facts, String> {
        let t0 = Instant::now();
        let hdr = o19::parse_header(bytes).map_err(|e| format!("header: {e}"))?;
        let pub_st = o19::pub_st_of(&hdr.scales).map_err(|e| format!("PubST: {e}"))?;
        let out = o19::verify(bytes, or_in, step_t).map_err(|r| format!("TV_OPT19 REFUSED site={} why={:?}", r.site, r.why))?;
        // The BR14 root the verified O_end opened (root_end order: MR14, BR14, ...).
        let pb = o19::build_pub(hdr.step_t, hdr.hyper, &hdr.scales).map_err(|e| format!("statement: {e}"))?;
        let wire = o19::wire_parse(bytes, &pb).map_err(|e| format!("wire: {e}"))?;
        if wire.root_end[0] != out.mr14 {
            return Err("the parsed O_end MR14 root differs from the verified one".into());
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(Opt19Facts {
            or14_in: *or_in,
            or14_out: out.or14_out,
            mr14: out.mr14,
            br14: wire.root_end[1],
            floor_br14_blocks: out.floor_br14_blocks,
            pub_st,
            recipe_bits: o19::RECIPE_BITS,
            step_t: out.step_t,
            hyper_bits: out.hyper_bits,
            clip_bits: out.clip_bits,
            line: format!(
                "{} claims={} terms={} ft_checked={} step_t={}",
                o19::verified_line(out.lookups),
                out.claims,
                out.terms,
                out.ft_checked,
                out.step_t
            ),
            ms,
        })
    }

    fn read_input(path: &str) -> Result<Vec<u8>, String> {
        let mut b = Vec::new();
        let r = if path == "-" {
            std::io::stdin().take(MAX_ARCHIVE + 1).read_to_end(&mut b)
        } else {
            std::fs::File::open(path).and_then(|f| f.take(MAX_ARCHIVE + 1).read_to_end(&mut b))
        };
        r.map_err(|e| format!("read {path}: {e}"))?;
        if b.len() as u64 > MAX_ARCHIVE {
            return Err(format!("{path}: more than {MAX_ARCHIVE} bytes"));
        }
        Ok(b)
    }

    /// Path, batch pin, `OR14_in` pin, dataset root pin.
    type StepArgs<'a> = (&'a str, Option<[u8; 32]>, Option<[u8; 32]>, Option<[u8; 32]>);

    fn parse_step<'a>(rest: &[&'a str]) -> Result<StepArgs<'a>, String> {
        let (path, flags) = match rest {
            [p, f @ ..] if !p.starts_with("--") => (*p, f),
            _ => return Err("--f8-step needs 1 archive file or -".into()),
        };
        let (mut batch, mut or_in, mut root) = (None, None, None);
        let mut it = flags.iter();
        while let Some(&flag) = it.next() {
            let slot = match flag {
                "--expect-batch" => &mut batch,
                "--expect-or14-in" => &mut or_in,
                "--expect-dataset-root" => &mut root,
                _ => return Err(format!("unknown flag `{flag}`")),
            };
            let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
            if slot.is_some() {
                return Err(format!("{flag} given twice"));
            }
            *slot = Some(w::hex32(v).ok_or_else(|| format!("{flag} needs 64 hex digits"))?);
        }
        Ok((path, batch, or_in, root))
    }

    /// `--f8-step`: exit 0 verified, 1 refused, 2 usage.
    pub fn run_step(rest: &[&str], verify_optimizer: w::Opt19Verify<'_>) -> u8 {
        let (path, batch, or_in, root) = match parse_step(rest) {
            Ok(a) => a,
            Err(why) => {
                eprintln!("{why}\nusage: {STEP_USAGE}");
                return 2;
            }
        };
        let bytes = match read_input(path) {
            Ok(b) => b,
            Err(why) => {
                println!("REFUSED F8Step {} ({why})", w::NAME_ARCHIVE);
                return 1;
            }
        };
        match w::verify_f8_step(&bytes, batch, or_in, root, verify_optimizer) {
            Ok(r) => {
                println!("{}\n{}\n{}\n{}", r.line(), r.detail(), w::step_banner(&r), w::verified_recipe_diff_line(&r));
                println!("{}", w::recipe_fact_line(&r.stmt.hyper, &r.stmt.shape));
                0
            }
            Err(e) => {
                println!("{}", e.line());
                1
            }
        }
    }

    /// 1 step in a child process on the exact bytes.
    fn child_step(
        exe: &std::path::Path,
        k: u32,
        bytes: &[u8],
        batch: Option<[u8; 32]>,
        or_in: [u8; 32],
        root: Option<[u8; 32]>,
    ) -> Result<F8StepEcho, String> {
        let mut args = vec!["--f8-step".to_string(), "-".into(), "--expect-or14-in".into(), w::hex(&or_in)];
        if let Some(b) = batch {
            args.extend(["--expect-batch".to_string(), w::hex(&b)]);
        }
        if let Some(r) = root {
            args.extend(["--expect-dataset-root".to_string(), w::hex(&r)]);
        }
        let mut cmd = std::process::Command::new(exe);
        cmd.env_clear();
        #[cfg(not(test))]
        cmd.args(&args);
        // Under cargo test, current_exe is libtest: re-enter at f8_cli_child.
        #[cfg(test)]
        cmd.args(crate::tests::CHILD_ARGS).env(crate::tests::CHILD_ENV, args.join("\u{1f}"));
        let mut child = cmd
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn: {e}"))?;
        let mut stdin = child.stdin.take().ok_or("no child stdin")?;
        let (wrote, out) = std::thread::scope(|sc| {
            let h = sc.spawn(move || stdin.write_all(bytes));
            let out = child.wait_with_output();
            (matches!(h.join(), Ok(Ok(()))), out)
        });
        let out = out.map_err(|e| format!("child: {e}"))?;
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        let mine: Vec<&str> = text.lines().filter(|l| l.starts_with("TV_F8_STEP")).collect();
        match (out.status.success() && wrote, mine.first().and_then(|l| F8StepEcho::parse(l))) {
            (true, Some(mut e)) => {
                e.line = mine.iter().map(|l| format!("[step {k}] {l}")).collect::<Vec<_>>().join("\n");
                Ok(e)
            }
            _ => {
                let err = String::from_utf8_lossy(&out.stderr).to_string();
                let why = text.lines().chain(err.lines()).find(|l| l.starts_with("REFUSED")).map(str::to_string);
                Err(why.unwrap_or_else(|| format!("child exit {:?}", out.status.code())))
            }
        }
    }

    /// `--f8-chain` on 2 archives: exit 0 verified, 1 refused.
    pub fn run_chain(o: &super::f8::Opts) -> u8 {
        if o.dev_mode && F8Mode::of_build() != F8Mode::Dev {
            println!("REFUSED F8Handoff StatementByte (--dev-mode needs a stmt_dev build: a record build admits no DEV statement)");
            return 1;
        }
        let Some(start) = o.start else {
            eprintln!("--f8-chain needs --expect-start-or14: the committed start (D23)");
            return 2;
        };
        let read = |p: &str| read_input(p).map_err(|why| format!("REFUSED F8Step {} ({why})", w::NAME_ARCHIVE));
        let (b1, b2) = match (read(o.p1), read(o.p2)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(l), _) | (_, Err(l)) => {
                println!("{l}");
                return 1;
            }
        };
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("current_exe: {e}");
                return 2;
            }
        };
        let runner = |k: u32, b: &[u8], batch: Option<[u8; 32]>, or_in: [u8; 32]| child_step(&exe, k, b, batch, or_in, o.dataset_root);
        match w::verify_f8_m2_chain(&b1, &b2, &start, o.batch1, o.batch2, o.dataset_root, &runner) {
            Ok(r) => {
                println!("{}\n{}", r.steps[0].line, r.steps[1].line);
                let banner = r.banner().replacen("CHAIN VERIFIED", "CHAIN RETROSPECTIVE REPLAY", 1);
                println!("{}\n{}\n{banner}", r.line(), r.handoff.line());
                if let Some(s) = w::decode_step_archive_with_gradient_bridge(&b1).ok().and_then(|(a, _, _, _)| F8StepStatement::decode(&a.stmt).ok()) {
                    println!("{}", w::recipe_fact_line(&s.hyper, &s.shape));
                }
                0
            }
            Err(e) => {
                println!("{}", e.line());
                1
            }
        }
    }

    pub const EPOCH_USAGE: &str =
        "tv_m2_verify --f8-epoch DIR --registration FILE";
    pub const REPLAY_USAGE: &str =
        "tv_m2_verify --f8-replay-epoch DIR --steps N --expect-start-or14 HEX32 [--expect-dataset-root HEX32] [--dev-mode]";
    pub const REGISTER_USAGE: &str =
        "tv_m2_verify --f8-register-run TRAIN_BIN STEPS APPROVED_TRAIN_SHA256 START_OR14 REGISTRATION_OUT";

    pub fn register_run(rest: &[&str]) -> u8 {
        let result = (|| -> Result<(), String> {
            let [data, n, digest, root, out] = rest else { return Err(REGISTER_USAGE.into()); };
            let n = n.parse::<usize>().map_err(|_| "expected a numeric step count")?;
            let digest = w::hex32(digest).ok_or("expected an independently approved train.bin SHA-256")?;
            let root = w::hex32(root).ok_or("expected a start OR14 root")?;
            let bytes = std::fs::read(data).map_err(|e| format!("read approved train.bin: {e}"))?;
            let registration = RunRegistration::from_approved_data(&bytes, digest, root, n)?;
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(out)
                .map_err(|e| format!("create registration: {e}"))?;
            file.write_all(registration.encode().as_bytes()).and_then(|()| file.sync_all())
                .map_err(|e| format!("write registration: {e}"))?;
            println!("TV_F8_REGISTRATION WRITTEN steps={n}");
            Ok(())
        })();
        if let Err(err) = result {
            eprintln!("REFUSED F8Registration ({err})");
            return 1;
        }
        0
    }

    struct EpochArgs<'a> {
        dir: &'a str,
        n: usize,
        start: [u8; 32],
        dataset_root: Option<[u8; 32]>,
        dev_mode: bool,
        registration: Option<RunRegistration>,
    }

    enum ArgErr {
        Usage(String),
        Refused(String),
    }

    fn epoch_refusal(name: &'static str, why: impl Into<String>) -> String {
        w::F8StepRefusal { class: w::CLASS_EPOCH, name, why: why.into() }.line()
    }

    fn parse_epoch<'a>(rest: &[&'a str], replay: bool) -> Result<EpochArgs<'a>, ArgErr> {
        let (dir, flags) = match rest {
            [d, f @ ..] if !d.starts_with("--") => (*d, f),
            _ => return Err(ArgErr::Usage("--f8-epoch needs 1 directory".into())),
        };
        let (mut n, mut start, mut root, mut dev_mode, mut registration) = (None, None, None, false, None);
        let mut it = flags.iter();
        while let Some(&flag) = it.next() {
            if flag == "--dev-mode" {
                if dev_mode {
                    return Err(ArgErr::Usage("--dev-mode given twice".into()));
                }
                dev_mode = true;
                continue;
            }
            let v = match flag {
                "--steps" | "--expect-start-or14" | "--expect-dataset-root" | "--registration" => {
                    *it.next().ok_or_else(|| ArgErr::Usage(format!("{flag} needs a value")))?
                }
                _ => return Err(ArgErr::Usage(format!("unknown flag `{flag}`"))),
            };
            if flag == "--registration" {
                if registration.replace(v).is_some() {
                    return Err(ArgErr::Usage("--registration given twice".into()));
                }
            } else if flag == "--steps" {
                let k: usize = v.parse().map_err(|_| ArgErr::Usage(format!("--steps `{v}` is not a count")))?;
                if !(1..=w::MAX_EPOCH_STEPS).contains(&k) || n.replace(k).is_some() {
                    return Err(ArgErr::Usage(format!("--steps {v}: give it once, 1 to {}", w::MAX_EPOCH_STEPS)));
                }
            } else {
                let pin = w::hex32(v).ok_or_else(|| ArgErr::Refused(epoch_refusal("PinFormat", format!("{flag} needs 64 hex digits"))))?;
                let slot = if flag == "--expect-start-or14" { &mut start } else { &mut root };
                if slot.replace(pin).is_some() {
                    return Err(ArgErr::Usage(format!("{flag} given twice")));
                }
            }
        }
        if let Some(file) = registration {
            if replay {
                return Err(ArgErr::Usage("use --f8-epoch to verify against a registration".into()));
            }
            if n.is_some() || start.is_some() || root.is_some() {
                return Err(ArgErr::Usage("--registration supplies the expected step count, starting root, and dataset root".into()));
            }
            let refusal = |err: String| ArgErr::Refused(epoch_refusal("Registration", err));
            let source = std::fs::canonicalize(file).map_err(|e| refusal(format!("registration: {e}")))?;
            let artifact_dir = std::fs::canonicalize(dir).map_err(|e| refusal(format!("proof directory: {e}")))?;
            if source.starts_with(artifact_dir) {
                return Err(refusal("registration must come from outside the prover's proof directory".into()));
            }
            let mut text = String::new();
            std::fs::File::open(source).and_then(|f| f.take(1 << 20).read_to_string(&mut text))
                .map_err(|e| refusal(format!("read registration: {e}")))?;
            let pins = RunRegistration::decode(&text).map_err(refusal)?;
            return Ok(EpochArgs { dir, n: pins.batches.len(), start: pins.start, dataset_root: Some(pins.dataset_root), dev_mode,
                registration: Some(pins) });
        }
        if !replay {
            return Err(ArgErr::Usage("--f8-epoch requires a verifier-controlled registration".into()));
        }
        let n = n.ok_or_else(|| ArgErr::Usage("--f8-replay-epoch needs --steps N".into()))?;
        let start = start.ok_or_else(|| ArgErr::Usage("--f8-replay-epoch needs --expect-start-or14".into()))?;
        Ok(EpochArgs { dir, n, start, dataset_root: root, dev_mode, registration: None })
    }

    /// A refusal line when `dir` holds a `step{t:04}` file outside 1 to `n`.
    fn stray_step(dir: &std::path::Path, n: usize) -> Option<String> {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(e) => return Some(epoch_refusal(w::NAME_EPOCH_STMT, format!("read {}: {e}", dir.display()))),
        };
        for ent in rd {
            let name = match ent {
                Ok(e) => e.file_name().to_string_lossy().to_string(),
                Err(e) => return Some(epoch_refusal(w::NAME_EPOCH_STMT, format!("read {}: {e}", dir.display()))),
            };
            let Some((num, ext)) = name.strip_prefix("step").and_then(|r| r.split_once('.')) else { continue };
            if (ext == "f8stm" || ext == "tvf8") && num.len() == 4 && num.bytes().all(|c| c.is_ascii_digit()) {
                let t: usize = num.parse().unwrap_or(0);
                if t == 0 || t > n {
                    return Some(epoch_refusal(w::NAME_EPOCH_LEN, format!("{name} lies outside steps 1 to {n}")));
                }
            }
        }
        None
    }

    /// `--f8-epoch`: exit 0 verified, 1 refused, 2 usage.
    pub fn run_epoch(rest: &[&str], replay: bool) -> u8 {
        let a = match parse_epoch(rest, replay) {
            Ok(a) => a,
            Err(ArgErr::Usage(why)) => {
                let usage = if replay { REPLAY_USAGE } else { EPOCH_USAGE };
                eprintln!("{why}\nusage: {usage}");
                return 2;
            }
            Err(ArgErr::Refused(line)) => {
                println!("{line}");
                return 1;
            }
        };
        if a.dev_mode && F8Mode::of_build() != F8Mode::Dev {
            println!("REFUSED F8Epoch StatementByte (--dev-mode needs a stmt_dev build: a record build admits no DEV statement)");
            return 1;
        }
        let dir = std::path::Path::new(a.dir);
        if let Some(line) = stray_step(dir, a.n) {
            println!("{line}");
            return 1;
        }
        let mut stmts = Vec::with_capacity(a.n);
        for t in 1..=a.n {
            let p = dir.join(format!("step{t:04}.f8stm"));
            let mut b = Vec::new();
            let r = std::fs::File::open(&p).and_then(|f| f.take(F8_STMT_LEN as u64 + 1).read_to_end(&mut b));
            if let Err(e) = r {
                println!("{}", epoch_refusal(w::NAME_EPOCH_STMT, format!("step {t}: read {}: {e}", p.display())));
                return 1;
            }
            if let Some(pins) = &a.registration {
                let compatible = F8StepStatement::decode(&b).is_ok_and(|s| {
                    s.design == zkml_verifier::fasr_next::DESIGN_M1_STEP_DECLARED
                        && s.batch_digest == pins.batches[t - 1].digest
                });
                if !compatible {
                    println!("{}", epoch_refusal("Registration", format!("step {t}: proof design or batch differs from registration")));
                    return 1;
                }
            }
            stmts.push(b);
        }
        let archive = |t: u32| -> Result<Option<Vec<u8>>, String> {
            let p = dir.join(format!("step{t:04}.tvf8"));
            match std::fs::symlink_metadata(&p) {
                Err(e) => Err(format!("stat {}: {e}", p.display())),
                Ok(m) if !m.file_type().is_file() => Err(format!("{} is not a regular file", p.display())),
                Ok(_) => read_input(&p.to_string_lossy()).map(Some),
            }
        };
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("current_exe: {e}");
                return 2;
            }
        };
        let runner = |k: u32, b: &[u8], batch: Option<[u8; 32]>, or_in: [u8; 32]| child_step(&exe, k, b, batch, or_in, a.dataset_root);
        let report = match &a.registration {
            Some(pins) => w::verify_registered_f8_epoch(&stmts, &a.start, pins.dataset_root, &archive, &runner),
            None => w::verify_f8_epoch(&stmts, &a.start, a.dataset_root, &archive, &runner),
        };
        match report {
            Ok(r) => {
                if r.opened.len() != a.n {
                    println!("{}", epoch_refusal(w::NAME_EPOCH_ARCHIVE, "not every step proof was verified"));
                    return 1;
                }
                if let Some(pins) = &a.registration {
                    if r.slots.iter().copied().ne(pins.batches.iter().map(|b| b.slot)) {
                        println!("{}", epoch_refusal("Registration", "opened slots differ from the registered batch schedule"));
                        return 1;
                    }
                }
                for e in &r.opened {
                    println!("{}", e.line);
                }
                let banner = if replay {
                    r.banner().replacen("EPOCH VERIFIED", "EPOCH RETROSPECTIVE REPLAY", 1)
                } else {
                    r.banner()
                };
                println!("{}\n{banner}", r.line());
                if let Ok(s) = F8StepStatement::decode(&stmts[0]) {
                    println!("{}", w::recipe_fact_line(&s.hyper, &s.shape));
                }
                0
            }
            Err(e) => {
                println!("{}", e.line());
                1
            }
        }
    }
}

fn main() -> ExitCode {
    if let Err(why) = zkml_reduction::runtime::require_strict_verifier() {
        eprintln!("REFUSED: {why}");
        return ExitCode::from(2);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    ExitCode::from(cli(&args))
}

/// Exit 0 verified, 1 refused, 2 usage or setup.
#[cfg(feature = "field_k3")]
fn cli(args: &[String]) -> u8 {
    cli_with_step_optimizer(args, &tvf8::opt19)
}

#[cfg(feature = "field_k3")]
fn cli_with_step_optimizer(
    args: &[String],
    verify_optimizer: zkml_reduction::tv::f8_step_wire::Opt19Verify<'_>,
) -> u8 {
    if rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .use_current_thread()
        .stack_size(zkml_reduction::runtime::WORKER_STACK_BYTES)
        .build_global()
        .is_err()
    {
        eprintln!("the global pool already exists");
        return 2;
    }
    zkml_reduction::runtime::init_rayon_pool();
    println!("[VERIFIER-BUILD] stmt_dev={} test_support={}", zkml_verifier::fasr_next::DEV_BUILD, cfg!(feature = "test-support"));
    if args.first().is_some_and(|a| a.starts_with("--f8-")) {
        println!("{}", zkml_reduction::tv::f8_step_wire::recipe_diff_line(None));
    }
    let r = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["--step", p] => v::verify_step(p),
        ["--chain", a, b, "--expect-state-in", pin] => v::verify_chain(a, b, pin),
        ["--f8-chain", rest @ ..] => return f8::run(rest, false),
        ["--f8-inspect-chain", rest @ ..] => return f8::run(rest, true),
        ["--f8-register-run", rest @ ..] => return tvf8::register_run(rest),
        ["--f8-step", rest @ ..] => return tvf8::run_step(rest, verify_optimizer),
        ["--f8-epoch", rest @ ..] => return tvf8::run_epoch(rest, false),
        ["--f8-replay-epoch", rest @ ..] => return tvf8::run_epoch(rest, true),
        _ => {
            eprintln!("usage: tv_m2_verify --step FILE|- | --chain STEP1 STEP2 --expect-state-in HEX");
            eprintln!("       {}", f8::USAGE);
            eprintln!("       {}", f8::INSPECT_USAGE);
            eprintln!("       {}", tvf8::STEP_USAGE);
            eprintln!("       {}", tvf8::EPOCH_USAGE);
            eprintln!("       {}", tvf8::REPLAY_USAGE);
            eprintln!("       {}", tvf8::REGISTER_USAGE);
            return 2;
        }
    };
    match r {
        Ok(text) => {
            println!("{text}");
            0
        }
        Err(why) => {
            println!("REFUSED ({why})");
            1
        }
    }
}

#[cfg(not(feature = "field_k3"))]
fn cli(_args: &[String]) -> u8 {
    eprintln!("tv_m2_verify needs --features field_k3");
    2
}

#[cfg(all(test, feature = "field_k3"))]
mod tests {
    use super::f8::{parse_args, verify, CliErr, Handoff, Opts, Verdict, NAME_BATCH_PIN, NAME_DATASET_PIN, NAME_PIN_FORMAT, NAME_STMT_FILE};
    use super::hex;
    use std::path::PathBuf;
    use std::process::Command;
    use zkml_reduction::tv::f8_contract::{
        verify_m2_f8_handoff_bytes, verify_m2_f8_handoff_in, F8Class, F8HandoffReport, F8Mode, F8Res, F8StepStatement, F8_STMT_LEN, NAME_BATCH,
        NAME_CODEC, NAME_OR14_LINK, NAME_RECIPE, NAME_STEP_DIGEST, NAME_STEP_INDEX, NAME_STMT_BYTE,
    };
    use zkml_reduction::tv::dataset_merkle::{DatasetTree, N_SLOTS};
    use zkml_reduction::tv::f8_step_wire::F8StepArchive;
    use zkml_verifier::fasr_next::{DEV_BUILD, STMT_DEV, STMT_DEV_C1B};

    pub(super) const CHILD_ENV: &str = "TV_M2_F8_CLI_ARGS";
    pub(super) const CHILD_ARGS: [&str; 6] = ["--exact", "tests::f8_cli_child", "--ignored", "--nocapture", "--test-threads=1", "-q"];
    const FIXTURE_ENV: &str = "TV_M2_F8_FIXTURE_DIR";
    const S6_FIXTURE_ENV: &str = "TV_M2_F8_S6_FIXTURE_DIR";
    const S6_FACT_FIXTURE_ENV: &str = "TV_M2_F8_S6_FACT_FIXTURE";
    const BUILD: Handoff = verify_m2_f8_handoff_bytes;
    const CLAIM_PINNED: &str = "| scope: closed weights, masked, conditions open (5), from a committed start | open: 1 statements only";

    fn honest_pair() -> (F8StepStatement, F8StepStatement) {
        let mut s1 = F8StepStatement::nano(1, STMT_DEV).unwrap();
        s1.batch_digest = [0x11; 32];
        s1.or14_in_root = [0xA0; 32];
        s1.or14_out_root = [0xA1; 32];
        s1.mr14_in_root = [0xB0; 32];
        s1.fwd_stmt_digest = [0xC0; 32];
        s1.bwd_stmt_digest = [0xD0; 32];
        let mut s2 = s1.clone();
        s2.step_index = 2;
        s2.batch_digest = [0x22; 32];
        s2.or14_in_root = s1.or14_out_root;
        s2.or14_out_root = [0xA2; 32];
        s2.mr14_in_root = [0xB1; 32];
        s2.fwd_stmt_digest = [0xC1; 32];
        s2.bwd_stmt_digest = [0xD1; 32];
        (s1, s2)
    }

    fn pins(start: Option<[u8; 32]>, batch1: Option<[u8; 32]>, batch2: Option<[u8; 32]>) -> Opts<'static> {
        Opts { p1: "-", p2: "-", start, batch1, batch2, dataset_root: None, dev_mode: false }
    }

    fn full() -> Opts<'static> {
        pins(Some([0xA0; 32]), Some([0x11; 32]), Some([0x22; 32]))
    }

    fn run_build(s1: &F8StepStatement, s2: &F8StepStatement, o: &Opts) -> F8Res<Verdict> {
        verify(&s1.encode(), &s2.encode(), o, F8Mode::of_build(), BUILD)
    }

    fn record_handoff(b1: &[u8], b2: &[u8]) -> F8Res<F8HandoffReport> {
        verify_m2_f8_handoff_in(&F8StepStatement::decode(b1)?, &F8StepStatement::decode(b2)?, F8Mode::Record)
    }

    /// A refusal's own name in a DEV build; a record build refuses at the statement byte.
    fn owed(dev_name: &'static str) -> &'static str {
        if DEV_BUILD { dev_name } else { NAME_STMT_BYTE }
    }

    fn check_words(text: &str) {
        let low = text.to_lowercase();
        for bad in ["zero knowledge", "zero-knowledge", "zero-waiver", "zero waiver", "\u{2014}"] {
            assert!(!low.contains(bad), "`{bad}` in {text}");
        }
    }

    #[test]
    fn f8_honest_m2_handoff_in_build_mode() {
        let (s1, s2) = honest_pair();
        let r = run_build(&s1, &s2, &full());
        if !DEV_BUILD {
            let e = r.unwrap_err();
            assert_eq!((e.class, e.name), (F8Class::Handoff, NAME_STMT_BYTE), "{}", e.line());
            assert!(e.why.contains("0xf4 is DEV, not of record"), "{}", e.line());
            return;
        }
        let v = r.unwrap();
        let want = format!(
            "TV_M2_F8_INSPECT OK obligations=6/6 or14_link={} steps=1->2 start_pin={} batch1={} batch2={} batch_pins=2/2 stmt1={} stmt2={} ",
            hex(&[0xA1; 32]),
            hex(&[0xA0; 32]),
            hex(&[0x11; 32]),
            hex(&[0x22; 32]),
            hex(&s1.digest()),
            hex(&s2.digest())
        );
        assert!(v.ok_line.starts_with(&want), "{}", v.ok_line);
        assert!(v.ok_line.contains(" stmt_byte=0xf4 mode=dev proofs_opened=0/2 verify_ms="), "{}", v.ok_line);
        assert!(v.handoff_line.starts_with("TV_F8_HANDOFF OK steps=1->2 obligations=6/6"), "{}", v.handoff_line);
        assert!(v.banner.starts_with("TV_M2_F8_CHAIN METADATA ONLY [DEV 0xf4, not of record] steps=2 or14_links=1/1 proofs_opened=0/2 "));
        assert!(v.banner.contains(CLAIM_PINNED), "{}", v.banner);
        assert!(v.banner.contains("; 5 the 2-step simulator leak test") && !v.banner.contains("; 6 "), "{}", v.banner);
        check_words(&format!("{}\n{}\n{}", v.ok_line, v.handoff_line, v.banner));

        let v = run_build(&s1, &s2, &pins(None, None, None)).unwrap();
        assert!(v.ok_line.contains(" start_pin=unchecked ") && v.ok_line.contains(" batch_pins=0/2 "), "{}", v.ok_line);
        assert!(v.banner.contains("| scope: closed weights, masked, conditions open (6) | open: "), "{}", v.banner);
        assert!(v.banner.contains("; 6 no committed start pin") && !v.banner.contains("from a committed start"), "{}", v.banner);

        let (mut c1, mut c2) = honest_pair();
        c1.stmt_version = STMT_DEV_C1B;
        c2.stmt_version = STMT_DEV_C1B;
        let v = run_build(&c1, &c2, &full()).unwrap();
        assert!(v.banner.contains("[DEV 0xf5, not of record]") && v.ok_line.contains(" stmt_byte=0xf5 "), "{}", v.banner);
        let mut o = full();
        o.dev_mode = true;
        assert!(run_build(&s1, &s2, &o).is_ok(), "--dev-mode in a stmt_dev build");
    }

    #[test]
    fn f8_negative_controls_refused_by_name() {
        type Edit = fn(&mut F8StepStatement, &mut F8StepStatement, &mut Opts<'static>);
        let (h1, h2) = honest_pair();
        assert_eq!(run_build(&h1, &h2, &full()).is_ok(), DEV_BUILD, "baseline");
        let cases: [(&str, Edit, &str); 11] = [
            ("1-bit flip in OR14_out(1)", |a, _, _| a.or14_out_root[7] ^= 1, NAME_OR14_LINK),
            ("step indices 1 then 3", |_, b, _| b.step_index = 3, NAME_STEP_INDEX),
            ("1 forward statement digest for both steps", |a, b, _| b.fwd_stmt_digest = a.fwd_stmt_digest, NAME_STEP_DIGEST),
            ("--expect-start-or14 is OR14_out(1)", |_, _, o| o.start = Some([0xA1; 32]), NAME_OR14_LINK),
            ("batch of 32 sequences on both steps", |a, b, _| (a.shape.batch_seqs, b.shape.batch_seqs) = (32, 32), NAME_RECIPE),
            ("zero backward statement digest on step 1", |a, _, _| a.bwd_stmt_digest = [0; 32], NAME_STEP_DIGEST),
            ("steps 2 then 3 with no start pin", |a, b, o| (a.step_index, b.step_index, o.start) = (2, 3, None), NAME_STEP_INDEX),
            ("zero --expect-start-or14", |_, _, o| o.start = Some([0; 32]), NAME_OR14_LINK),
            ("wrong --expect-batch1", |_, _, o| o.batch1 = Some([0x12; 32]), NAME_BATCH_PIN),
            ("wrong --expect-batch2", |_, _, o| o.batch2 = Some([0x23; 32]), NAME_BATCH_PIN),
            ("--expect-batch2 equals --expect-batch1", |_, _, o| o.batch2 = o.batch1, NAME_BATCH),
        ];
        let mut n = 0;
        for (what, edit, name) in cases {
            let (mut s1, mut s2) = honest_pair();
            let mut o = full();
            edit(&mut s1, &mut s2, &mut o);
            let e = run_build(&s1, &s2, &o).expect_err(what);
            assert_eq!((e.class, e.name), (F8Class::Handoff, owed(name)), "{what}: {}", e.line());
            assert!(e.line().starts_with(&format!("REFUSED F8Handoff {} (", owed(name))), "{what}");
            n += 1;
        }
        assert_eq!(n, 11);
    }

    #[test]
    fn f8_dev_statement_refused_in_record_mode() {
        let mut n = 0;
        for ver in [STMT_DEV, STMT_DEV_C1B] {
            let (mut a, mut b) = honest_pair();
            (a.stmt_version, b.stmt_version) = (ver, ver);
            let e = verify(&a.encode(), &b.encode(), &full(), F8Mode::Record, record_handoff).unwrap_err();
            assert_eq!((e.class, e.name), (F8Class::Handoff, NAME_STMT_BYTE), "{}", e.line());
            assert!(e.why.contains(&format!("{ver:#04x} is DEV, not of record")), "{}", e.line());
            n += 1;
        }
        let (mut a, mut b) = honest_pair();
        (a.stmt_version, b.stmt_version) = (4, 4);
        let e = verify(&a.encode(), &b.encode(), &full(), F8Mode::Record, record_handoff).unwrap_err();
        assert!(e.name == NAME_STMT_BYTE && e.why.contains("no record statement byte admits design 0xf8"), "{}", e.line());
        let (s1, s2) = honest_pair();
        let mut o = full();
        o.dev_mode = true;
        let e = verify(&s1.encode(), &s2.encode(), &o, F8Mode::Record, BUILD).unwrap_err();
        assert!(e.name == NAME_STMT_BYTE && e.why.contains("--dev-mode needs a stmt_dev build"), "{}", e.line());
        let mut o = full();
        o.dataset_root = Some([0x5D; 32]);
        let e = verify(&s1.encode(), &s2.encode(), &o, F8Mode::Dev, BUILD).unwrap_err();
        assert!(e.name == NAME_DATASET_PIN && e.why.contains("needs 2 .tvf8 archives"), "{}", e.line());
        assert_eq!(F8Mode::of_build() == F8Mode::Record, !DEV_BUILD);
        assert_eq!(n, 2);
    }

    #[test]
    fn f8_codec_and_report_are_bound() {
        let (s1, s2) = honest_pair();
        let (b1, b2) = (s1.encode(), s2.encode());
        let e = verify(&b1[..F8_STMT_LEN - 1], &b2, &full(), F8Mode::of_build(), BUILD).unwrap_err();
        assert!(e.name == NAME_CODEC && e.why.starts_with("step 1: "), "{}", e.line());
        let mut long = b2.clone();
        long.push(0);
        let e = verify(&b1, &long, &full(), F8Mode::of_build(), BUILD).unwrap_err();
        assert!(e.name == NAME_CODEC && e.why == format!("step 2: more than {F8_STMT_LEN} bytes"), "{}", e.line());

        fn report(b1: &[u8], b2: &[u8]) -> F8Res<F8HandoffReport> {
            let (a, b) = (F8StepStatement::decode(b1)?, F8StepStatement::decode(b2)?);
            Ok(F8HandoffReport { steps: (1, 2), digests: (a.digest(), b.digest()), link_root: a.or14_out_root, layout_digest: a.layout_digest, obligations: 6 })
        }
        let liars: [Handoff; 3] = [
            |a, b| report(a, b).map(|r| F8HandoffReport { link_root: [0; 32], ..r }),
            |a, b| report(a, b).map(|r| F8HandoffReport { obligations: 5, ..r }),
            |a, b| report(a, b).map(|r| F8HandoffReport { digests: (r.digests.1, r.digests.0), ..r }),
        ];
        assert!(verify(&b1, &b2, &full(), F8Mode::Dev, report).is_ok(), "a faithful report passes the cross-check");
        for liar in liars {
            assert_eq!(verify(&b1, &b2, &full(), F8Mode::Dev, liar).unwrap_err().name, NAME_CODEC);
        }
    }

    #[test]
    fn f8_cli_parse() {
        let (a0, b1, b2) = (hex(&[0xA0; 32]), hex(&[0x11; 32]), hex(&[0x22; 32]));
        let (a0, b1, b2) = (a0.as_str(), b1.as_str(), b2.as_str());
        let o = parse_args(&["s1", "s2", "--expect-batch2", b2, "--dev-mode", "--expect-start-or14", a0, "--expect-batch1", b1]).unwrap();
        assert_eq!((o.p1, o.p2, o.start, o.batch1, o.batch2, o.dev_mode), ("s1", "s2", Some([0xA0; 32]), Some([0x11; 32]), Some([0x22; 32]), true));
        let o = parse_args(&["s1", "s2", "--expect-start-or14", a0]).unwrap();
        assert_eq!((o.start, o.batch1, o.batch2, o.dataset_root, o.dev_mode), (Some([0xA0; 32]), None, None, None, false));
        let o = parse_args(&["s1", "s2", "--expect-dataset-root", b2, "--expect-start-or14", a0]).unwrap();
        assert_eq!((o.start, o.dataset_root), (Some([0xA0; 32]), Some([0x22; 32])));
        let usage: [&[&str]; 10] = [
            &[],
            &["s1"],
            &["s1", "--dev-mode"],
            &["s1", "s2"],
            &["s1", "s2", "--expect-batch1", b1, "--expect-batch2", b2],
            &["s1", "s2", "--bogus"],
            &["s1", "s2", "--expect-batch1"],
            &["s1", "s2", "--dev-mode", "--dev-mode"],
            &["s1", "s2", "--expect-start-or14", a0, "--expect-start-or14", a0],
            &["s1", "s2", "--expect-start-or14", a0, "--expect-dataset-root", b1, "--expect-dataset-root", b1],
        ];
        for args in usage {
            assert!(matches!(parse_args(args), Err(CliErr::Usage(_))), "{args:?}");
        }
        let short = a0[..63].to_string();
        let plus = "+f".repeat(32);
        let wide = format!("\u{e9}{}", &a0[..62]);
        let bad = [short.as_str(), "zz", plus.as_str(), wide.as_str(), "--dev-mode"];
        for flag in ["--expect-batch1", "--expect-dataset-root"] {
            for val in bad {
                match parse_args(&["s1", "s2", flag, val]) {
                    Err(CliErr::Refused(r)) => assert_eq!((r.class, r.name), (F8Class::Handoff, NAME_PIN_FORMAT), "{flag} {val}"),
                    other => panic!("{flag} {val}: {other:?}"),
                }
            }
        }
    }

    struct Fixtures(PathBuf);

    impl Fixtures {
        fn new() -> Self {
            use std::os::unix::fs::DirBuilderExt;
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            for i in 0..64 {
                let p = std::env::temp_dir().join(format!("tv_m2_f8_{}_{nanos}_{i}", std::process::id()));
                if std::fs::DirBuilder::new().mode(0o700).create(&p).is_ok() {
                    return Fixtures(p);
                }
            }
            panic!("no free fixture directory");
        }
        fn put(&self, name: &str, b: &[u8]) -> String {
            let p = self.0.join(name);
            std::fs::write(&p, b).unwrap();
            p.to_string_lossy().to_string()
        }
    }

    impl Drop for Fixtures {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Run `cli` in a child process (this test binary, re-entered at `f8_cli_child`).
    fn child(args: &[&str]) -> (i32, String) {
        child_with_step_facts(args, false)
    }

    fn child_with_step_facts(args: &[&str], use_s6_fixture: bool) -> (i32, String) {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(CHILD_ARGS).env(CHILD_ENV, args.join("\u{1f}"));
        if use_s6_fixture {
            command.env(S6_FACT_FIXTURE_ENV, "1");
        } else {
            command.env_remove(S6_FACT_FIXTURE_ENV);
        }
        let out = command.output().unwrap();
        (out.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    }

    #[test]
    #[ignore = "child entry of f8_cli_out_of_process"]
    fn f8_cli_child() {
        use std::io::Write;
        let Ok(joined) = std::env::var(CHILD_ENV) else { return };
        let args: Vec<String> = joined.split('\u{1f}').map(str::to_string).collect();
        let code = if std::env::var_os(S6_FACT_FIXTURE_ENV).is_some() {
            assert_eq!(args.first().map(String::as_str), Some("--f8-step"));
            super::cli_with_step_optimizer(&args, &optimizer_fact_fixture)
        } else {
            super::cli(&args)
        };
        let _ = std::io::stdout().flush();
        std::process::exit(i32::from(code));
    }

    fn optimizer_fact_fixture(
        bytes: &[u8],
        or_in: &[u8; 32],
        step: u32,
    ) -> Result<zkml_reduction::tv::f8_step_wire::Opt19Facts, String> {
        let verified = super::tvf8::opt19(bytes, or_in, step)?;
        // Model a different authenticated root at the typed verifier boundary.
        // Both paths verify the original archive bytes.
        let other_root = [0xA5; 32];
        assert_ne!(verified.br14, other_root);
        Ok(zkml_reduction::tv::f8_step_wire::Opt19Facts {
            br14: other_root,
            ..verified
        })
    }

    #[test]
    #[ignore = "requires an existing development M2 run directory via TV_M2_F8_S6_FIXTURE_DIR"]
    fn f8_step_cli_checks_s6_gradient_binding() {
        use zkml_reduction::tv::f8_step_wire::{F8StepEcho, NAME_BR14_TIE};
        assert!(DEV_BUILD, "the archived development proof requires the stmt_dev feature");
        let dir = PathBuf::from(std::env::var_os(S6_FIXTURE_ENV).expect("set TV_M2_F8_S6_FIXTURE_DIR"));
        let archive = dir.join("step0001.tvf8");
        let read_pin = |name| std::fs::read_to_string(dir.join(name)).unwrap().trim().to_owned();
        let (batch, start, dataset) = (read_pin("batch1.hex"), read_pin("start.or14.hex"), read_pin("dataset_root.hex"));
        let args = [
            "--f8-step", archive.to_str().unwrap(),
            "--expect-batch", &batch,
            "--expect-or14-in", &start,
            "--expect-dataset-root", &dataset,
        ];

        let (accepted, stdout) = child(&args);
        assert_eq!(accepted, 0, "{stdout}");
        let line = stdout.lines().find(|line| line.starts_with("TV_F8_STEP VERIFIED ")).expect("step receipt");
        assert!(line.contains(" pins=3/3 "), "{line}");
        assert!(F8StepEcho::parse(line).is_some_and(|echo| echo.checked_nano_backward_joins()), "{line}");

        let (refused, stdout) = child_with_step_facts(&args, true);
        assert_eq!(refused, 1, "{stdout}");
        let prefix = format!("REFUSED F8Step {NAME_BR14_TIE} (");
        assert!(stdout.lines().any(|line| line.starts_with(&prefix)), "{stdout}");
        assert!(!stdout.lines().any(|line| line.starts_with("TV_F8_STEP VERIFIED ")), "{stdout}");
    }

    fn fixture_set(put: &dyn Fn(&str, &[u8]) -> String) -> Vec<(&'static str, String, String)> {
        type Edit = fn(&mut F8StepStatement, &mut F8StepStatement);
        let sets: [(&str, Edit); 5] = [
            ("honest", |_, _| {}),
            ("or14_flip", |a, _| a.or14_out_root[7] ^= 1),
            ("step_1_3", |_, b| b.step_index = 3),
            ("fwd_same", |a, b| b.fwd_stmt_digest = a.fwd_stmt_digest),
            ("batch_32", |a, b| (a.shape.batch_seqs, b.shape.batch_seqs) = (32, 32)),
        ];
        sets.iter()
            .map(|&(tag, edit)| {
                let (mut a, mut b) = honest_pair();
                edit(&mut a, &mut b);
                (tag, put(&format!("{tag}_1.f8stm"), &a.encode()), put(&format!("{tag}_2.f8stm"), &b.encode()))
            })
            .collect()
    }

    #[test]
    fn f8_cli_out_of_process() {
        enum Want {
            Ok,
            Refused(&'static str),
            Usage,
        }
        let fx = Fixtures::new();
        let set = fixture_set(&|n: &str, b: &[u8]| fx.put(n, b));
        let pair = |tag: &str| set.iter().find(|s| s.0 == tag).map(|s| (s.1.clone(), s.2.clone())).unwrap();
        let (h1, h2) = pair("honest");
        let (a0, a1, b1, b2) = (hex(&[0xA0; 32]), hex(&[0xA1; 32]), hex(&[0x11; 32]), hex(&[0x22; 32]));
        let short = fx.put("short.f8stm", &honest_pair().0.encode()[..F8_STMT_LEN - 1]);
        let long = fx.put("long.f8stm", &[0u8; 4096]);
        let gone = fx.0.join("missing.f8stm").to_string_lossy().to_string();
        let pinned = |p: &(String, String), start: &str| -> Vec<String> {
            ["--f8-inspect-chain", p.0.as_str(), p.1.as_str(), "--expect-start-or14", start, "--expect-batch1", b1.as_str(), "--expect-batch2", b2.as_str()]
                .map(str::to_string)
                .to_vec()
        };
        let mut dev_flag = pinned(&(h1.clone(), h2.clone()), &a0);
        dev_flag.push("--dev-mode".into());
        let rec = NAME_STMT_BYTE;
        let cases: Vec<(&str, Vec<String>, Want, Want)> = vec![
            ("honest pair, all pins", pinned(&(h1.clone(), h2.clone()), &a0), Want::Ok, Want::Refused(rec)),
            ("honest pair, --dev-mode", dev_flag, Want::Ok, Want::Refused(rec)),
            ("honest pair, no start pin", vec!["--f8-inspect-chain".into(), h1.clone(), h2.clone()], Want::Usage, Want::Usage),
            ("1-bit flip in OR14_out(1)", pinned(&pair("or14_flip"), &a0), Want::Refused(NAME_OR14_LINK), Want::Refused(rec)),
            ("step indices 1 then 3", pinned(&pair("step_1_3"), &a0), Want::Refused(NAME_STEP_INDEX), Want::Refused(rec)),
            ("1 forward statement digest", pinned(&pair("fwd_same"), &a0), Want::Refused(NAME_STEP_DIGEST), Want::Refused(rec)),
            ("wrong --expect-start-or14", pinned(&(h1.clone(), h2.clone()), &a1), Want::Refused(NAME_OR14_LINK), Want::Refused(rec)),
            ("batch of 32 sequences", pinned(&pair("batch_32"), &a0), Want::Refused(NAME_RECIPE), Want::Refused(rec)),
            ("truncated statement", pinned(&(short.clone(), h2.clone()), &a0), Want::Refused(NAME_CODEC), Want::Refused(NAME_CODEC)),
            ("4,096-byte statement", pinned(&(h1.clone(), long.clone()), &a0), Want::Refused(NAME_CODEC), Want::Refused(NAME_CODEC)),
            ("missing statement file", pinned(&(gone.clone(), h2.clone()), &a0), Want::Refused(NAME_STMT_FILE), Want::Refused(NAME_STMT_FILE)),
            ("63-digit start pin", pinned(&(h1.clone(), h2.clone()), &a0[..63]), Want::Refused(NAME_PIN_FORMAT), Want::Refused(NAME_PIN_FORMAT)),
            ("1 statement file", vec!["--f8-inspect-chain".into(), h1.clone()], Want::Usage, Want::Usage),
        ];
        let mut n = 0;
        for (what, args, dev, record) in cases {
            let argv: Vec<&str> = args.iter().map(String::as_str).collect();
            let (code, text) = child(&argv);
            let ok = text.lines().find(|l| l.starts_with("TV_M2_F8_INSPECT OK "));
            let refused = text.lines().find(|l| l.starts_with("REFUSED "));
            check_words(&text);
            match if DEV_BUILD { dev } else { record } {
                Want::Ok => {
                    assert_eq!((code, refused), (0, None), "{what}: {text}");
                    assert!(ok.unwrap_or("").starts_with(&format!("TV_M2_F8_INSPECT OK obligations=6/6 or14_link={a1} steps=1->2 ")), "{what}: {text}");
                    assert!(text.lines().any(|l| l.starts_with("TV_F8_HANDOFF OK steps=1->2 obligations=6/6")), "{what}: {text}");
                    let banner = text.lines().find(|l| l.starts_with("TV_M2_F8_CHAIN METADATA ONLY [DEV 0xf4, not of record] ")).unwrap_or("");
                    let claim = if args.len() > 3 { CLAIM_PINNED } else { "| scope: closed weights, masked, conditions open (6) | open: 1 statements only" };
                    assert!(banner.contains(claim), "{what}: {text}");
                }
                Want::Refused(name) => {
                    assert_eq!((code, ok), (1, None), "{what}: {text}");
                    assert!(refused.unwrap_or("").starts_with(&format!("REFUSED F8Handoff {name} (")), "{what}: {text}");
                }
                Want::Usage => {
                    assert_eq!((code, ok, refused), (2, None, None), "{what}: {text}");
                    assert!(text.contains("usage: tv_m2_verify --f8-inspect-chain STMT1 STMT2"), "{what}: {text}");
                }
            }
            n += 1;
        }
        assert_eq!(n, 13);
        let (code, text) = child(&["--f8-chain", &h1, &h2, "--expect-start-or14", &a0]);
        assert_eq!(code, 1, "{text}");
        assert!(text.contains("proof verification needs 2"), "{text}");
        assert!(!text.contains("VERIFIED"), "{text}");
    }

    /// A registered tree with the batch of each statement at slot `step - 1`.
    fn dummy_tree(ss: &[F8StepStatement]) -> DatasetTree {
        let mut slots = vec![None; N_SLOTS as usize];
        for s in ss {
            slots[s.step_index as usize - 1] = Some(s.batch_digest);
        }
        DatasetTree::build(u32::from(s_seq()), &slots).unwrap()
    }

    fn s_seq() -> u16 {
        zkml_reduction::tv::f8_contract::NANO_SHAPE.seq
    }

    /// Dummy proof parts and a real `H_D` opening of the statement's batch.
    fn dummy_archive_in(s: &F8StepStatement, t: &DatasetTree) -> Vec<u8> {
        let p = |b: u8| vec![b; 7];
        let dataset = t.open(u64::from(s.step_index) - 1).unwrap().encode();
        F8StepArchive { stmt: s.encode(), expect: p(1), main_0xb8: p(2), head_b3: p(3), layers_b3: p(4), opt19: p(5), dataset }.encode()
    }

    fn dummy_archive(s: &F8StepStatement) -> Vec<u8> {
        dummy_archive_in(s, &dummy_tree(std::slice::from_ref(s)))
    }

    #[test]
    fn f8_archive_cli_refusals_out_of_process() {
        let fx = Fixtures::new();
        let (s1, s2) = honest_pair();
        let (x1, x2) = (fx.put("a_1.tvf8", &dummy_archive(&s1)), fx.put("a_2.tvf8", &dummy_archive(&s2)));
        let mut sealed = dummy_archive(&s1);
        let k = sealed.len() - 36;
        sealed[k] ^= 1;
        let bad_seal = fx.put("seal.tvf8", &sealed);
        let stm = fx.put("s_1.f8stm", &s1.encode());
        let a0 = hex(&[0xA0; 32]);
        let first = if DEV_BUILD { "REFUSED F8Step ModelExpectation (decode: " } else { "REFUSED F8Step StepStatement (statement byte 0xf4 is DEV, not of record)" };
        let t12 = dummy_tree(&[s1.clone(), s2.clone()]);
        let (y1, y2) = (fx.put("b_1.tvf8", &dummy_archive_in(&s1, &t12)), fx.put("b_2.tvf8", &dummy_archive_in(&s2, &t12)));
        let (h_d, h_one, h_bad) = (hex(&t12.root()), hex(&dummy_tree(std::slice::from_ref(&s1)).root()), hex(&[0x5D; 32]));
        let dev_or = |dev: &'static str, rec: &'static str| if DEV_BUILD { dev } else { rec };
        let rec_chain = "REFUSED F8Handoff StatementByte (";
        let (x1, x2, bad_seal, stm, a0) = (x1.as_str(), x2.as_str(), bad_seal.as_str(), stm.as_str(), a0.as_str());
        let (y1, y2, h_d, h_one, h_bad) = (y1.as_str(), y2.as_str(), h_d.as_str(), h_one.as_str(), h_bad.as_str());
        let cases: [(&str, Vec<&str>, i32, &str); 11] = [
            ("dummy step archive", vec!["--f8-step", x1], 1, first),
            ("1 flipped byte under the seal", vec!["--f8-step", bad_seal], 1, "REFUSED F8Step ArchiveSeal (binding digest differs"),
            ("a statement file as a step archive", vec!["--f8-step", stm], 1, "REFUSED F8Step ArchiveCodec (bad magic"),
            ("--f8-step without a file", vec!["--f8-step"], 2, ""),
            ("archive pair without a start pin", vec!["--f8-chain", x1, x2], 2, ""),
            ("1 archive and 1 statement", vec!["--f8-chain", x1, stm, "--expect-start-or14", a0], 1, "REFUSED F8Handoff StatementFile (1 .tvf8"),
            ("step, its own H_D pinned", vec!["--f8-step", x1, "--expect-dataset-root", h_one], 1, first),
            ("step, wrong H_D", vec!["--f8-step", x1, "--expect-dataset-root", h_bad], 1, dev_or("REFUSED F8Step DatasetRoot (tv/f8/dataset: slot 0 ", first)),
            (
                "chain, H_D pinned",
                vec!["--f8-chain", y1, y2, "--expect-start-or14", a0, "--expect-dataset-root", h_d],
                1,
                dev_or("REFUSED F8Step StepRunner (step 1: REFUSED F8Step ModelExpectation (decode: ", rec_chain),
            ),
            (
                "chain, wrong H_D",
                vec!["--f8-chain", y1, y2, "--expect-start-or14", a0, "--expect-dataset-root", h_bad],
                1,
                dev_or("REFUSED F8Step DatasetRoot (step 1: tv/f8/dataset: slot 0 ", rec_chain),
            ),
            ("chain, archives from 2 trees", vec!["--f8-chain", x1, x2, "--expect-start-or14", a0, "--expect-dataset-root", h_one], 1, dev_or("REFUSED F8Step DatasetRoot (step 2: ", rec_chain)),
        ];
        let mut n = 0;
        for (what, argv, want_code, want_line) in cases {
            let (code, text) = child(&argv);
            check_words(&text);
            assert_eq!(code, want_code, "{what}: {text}");
            if want_code == 1 {
                assert!(text.lines().any(|l| l.starts_with(want_line)), "{what}: {text}");
            }
            assert!(!text.lines().any(|l| l.starts_with("TV_F8_STEP VERIFIED") || l.starts_with("TV_M2_F8_VERIFY OK")), "{what}: {text}");
            n += 1;
        }
        assert_eq!(n, 11);
    }

    fn tag(x: u8, t: u32) -> [u8; 32] {
        let mut a = [x; 32];
        a[..4].copy_from_slice(&t.to_le_bytes());
        a
    }

    /// An honest DEV epoch of `n` statements from the start `tag(0xA0, 0)`.
    fn epoch_stmts(n: u32) -> Vec<F8StepStatement> {
        let (s1, _) = honest_pair();
        (1..=n)
            .map(|t| {
                let mut x = s1.clone();
                x.step_index = t;
                x.batch_digest = tag(0x11, t);
                x.or14_in_root = tag(0xA0, t - 1);
                x.or14_out_root = tag(0xA0, t);
                x.mr14_in_root = tag(0xB0, t);
                x.fwd_stmt_digest = tag(0xC0, t);
                x.bwd_stmt_digest = tag(0xD0, t);
                x
            })
            .collect()
    }

    #[test]
    fn f8_epoch_cli_out_of_process() {
        enum Want {
            Refused(String),
            Usage,
        }
        let fx = Fixtures::new();
        let mk = |name: &str, ss: &[F8StepStatement], extra: &[(&str, Vec<u8>)]| -> String {
            let d = fx.0.join(name);
            std::fs::create_dir(&d).unwrap();
            for s in ss {
                std::fs::write(d.join(format!("step{:04}.f8stm", s.step_index)), s.encode()).unwrap();
            }
            for (n, b) in extra {
                std::fs::write(d.join(n), b).unwrap();
            }
            d.to_string_lossy().to_string()
        };
        let honest = epoch_stmts(4);
        let edited = |edit: fn(&mut Vec<F8StepStatement>)| {
            let mut v = epoch_stmts(4);
            edit(&mut v);
            v
        };
        let mut bad_seal = dummy_archive(&honest[0]);
        let k = bad_seal.len() - 36;
        bad_seal[k] ^= 1;
        let mut short = honest[1].encode();
        short.pop();
        let d_ok = mk("ok", &honest, &[]);
        let d_stray0 = mk("stray0", &honest, &[("step0000.tvf8", vec![1])]);
        let d_gone = mk("gone", &honest, &[]);
        std::fs::remove_file(std::path::Path::new(&d_gone).join("step0003.f8stm")).unwrap();
        let d_batch = mk("batch", &edited(|v| v[2].batch_digest = v[0].batch_digest), &[]);
        let d_link = mk("link", &edited(|v| v[2].or14_in_root = tag(0xEE, 2)), &[]);
        let d_swap = mk("swap", &honest, &[("step0001.tvf8", dummy_archive(&honest[2]))]);
        let d_seal = mk("seal", &honest, &[("step0001.tvf8", bad_seal)]);
        let d_short = mk("short", &honest, &[]);
        std::fs::write(std::path::Path::new(&d_short).join("step0002.f8stm"), &short).unwrap();
        let d_none = fx.0.join("absent").to_string_lossy().to_string();
        let reg = dummy_tree(&honest);
        let d_ds_other = mk("ds_other", &honest, &[("step0001.tvf8", dummy_archive(&honest[0]))]);
        let d_ds_none = mk("ds_none", &honest, &[]);
        let mut no_open = F8StepArchive::decode(&dummy_archive_in(&honest[0], &reg)).unwrap().0;
        no_open.dataset.clear();
        std::fs::write(std::path::Path::new(&d_ds_none).join("step0001.tvf8"), no_open.encode()).unwrap();
        let (a0, a1, h_d) = (hex(&tag(0xA0, 0)), hex(&tag(0xA0, 1)), hex(&reg.root()));
        let args = |d: &str, n: &str, pin: &str| -> Vec<String> {
            ["--f8-replay-epoch", d, "--steps", n, "--expect-start-or14", pin].map(str::to_string).to_vec()
        };
        let with = |mut a: Vec<String>, more: &[&str]| -> Vec<String> {
            a.extend(more.iter().map(|s| s.to_string()));
            a
        };
        let rec = || Want::Refused("REFUSED F8Step StepStatement (step 1: statement byte 0xf4 is DEV, not of record)".into());
        let both = |s: &str| (Want::Refused(s.into()), Want::Refused(s.into()));
        let dev = |s: &str| (Want::Refused(s.into()), rec());
        let with_dev = with(args(&d_ok, "4", &a0), &["--dev-mode"]);
        let pinned = |d: &str, root: &str| with(args(d, "4", &a0), &["--expect-dataset-root", root]);
        let missing_archive = "REFUSED F8Epoch EpochArchive (step 1: stat ";
        let cases: Vec<(&str, Vec<String>, (Want, Want))> = vec![
            ("honest 4 steps, no archives", args(&d_ok, "4", &a0), dev(missing_archive)),
            ("honest, --dev-mode", with_dev, (Want::Refused(missing_archive.into()), Want::Refused("REFUSED F8Epoch StatementByte (--dev-mode needs".into()))),
            ("honest, H_D pinned, no archives", pinned(&d_ok, &h_d), dev(missing_archive)),
            (
                "H_D pinned, step0001.tvf8 opens another tree",
                pinned(&d_ds_other, &h_d),
                dev("REFUSED F8Step DatasetRoot (step 1: tv/f8/dataset: slot 0 does not open the batch digest under the pinned H_D"),
            ),
            ("H_D pinned, step0001.tvf8 holds no opening", pinned(&d_ds_none, &h_d), dev("REFUSED F8Step DatasetRoot (step 1: H_D is pinned but")),
            ("63-digit H_D", pinned(&d_ok, &h_d[..63]), both("REFUSED F8Epoch PinFormat (--expect-dataset-root needs 64 hex digits)")),
            ("H_D given twice", with(pinned(&d_ok, &h_d), &["--expect-dataset-root", h_d.as_str()]), (Want::Usage, Want::Usage)),
            ("honest dir, --steps 3", args(&d_ok, "3", &a0), both("REFUSED F8Epoch EpochLength (step0004.f8stm lies outside steps 1 to 3)")),
            ("a stray step0000.tvf8", args(&d_stray0, "4", &a0), both("REFUSED F8Epoch EpochLength (step0000.tvf8 lies outside")),
            ("step0003.f8stm missing", args(&d_gone, "4", &a0), both("REFUSED F8Epoch EpochStatement (step 3: read ")),
            ("no such directory", args(&d_none, "4", &a0), both("REFUSED F8Epoch EpochStatement (read ")),
            ("steps 1 and 3 share 1 batch", args(&d_batch, "4", &a0), dev("REFUSED F8Epoch BatchDistinct (steps 1 and 3 use 1 batch)")),
            ("link 2->3 broken", args(&d_link, "4", &a0), dev("REFUSED F8Handoff Or14Link (steps 2->3: OR14_out(1) != OR14_in(2))")),
            ("wrong start pin", args(&d_ok, "4", &a1), dev("REFUSED F8Handoff Or14Link (step 1: OR14_in(1) differs from the committed start pin)")),
            ("step0001.tvf8 holds step 3", args(&d_swap, "4", &a0), dev("REFUSED F8Epoch EpochArchive (step 1: the archive's statement is not step0001.f8stm)")),
            ("step0001.tvf8 seal broken", args(&d_seal, "4", &a0), dev("REFUSED F8Step ArchiveSeal (step 1: binding digest differs")),
            ("a 328-byte step0002.f8stm", args(&d_short, "4", &a0), dev("REFUSED F8Epoch EpochStatement (step 2: 328 statement bytes, owed 329)")),
            ("63-digit start pin", args(&d_ok, "4", &a0[..63]), both("REFUSED F8Epoch PinFormat (--expect-start-or14 needs 64 hex digits)")),
            ("no start pin", ["--f8-replay-epoch", d_ok.as_str(), "--steps", "4"].map(str::to_string).to_vec(), (Want::Usage, Want::Usage)),
            ("--steps 0", args(&d_ok, "0", &a0), (Want::Usage, Want::Usage)),
            ("--steps 10000", args(&d_ok, "10000", &a0), (Want::Usage, Want::Usage)),
            ("an unknown flag", { let mut a = args(&d_ok, "4", &a0); a.push("--keep".into()); a }, (Want::Usage, Want::Usage)),
        ];
        let mut n = 0;
        for (what, argv, (want_dev, want_rec)) in cases {
            let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
            let (code, text) = child(&argv);
            check_words(&text);
            let ok = text.lines().find(|l| l.starts_with("TV_F8_EPOCH_VERIFY OK "));
            let refused = text.lines().find(|l| l.starts_with("REFUSED "));
            assert!(!text.lines().any(|l| l.starts_with("TV_F8_STEP VERIFIED")), "{what}: {text}");
            match if DEV_BUILD { want_dev } else { want_rec } {
                Want::Refused(want) => {
                    assert_eq!((code, ok), (1, None), "{what}: {text}");
                    assert!(refused.unwrap_or("").starts_with(&want), "{what}: want `{want}`: {text}");
                }
                Want::Usage => {
                    assert_eq!((code, ok, refused), (2, None, None), "{what}: {text}");
                    assert!(text.contains("usage: tv_m2_verify --f8-replay-epoch DIR --steps N"), "{what}: {text}");
                }
            }
            n += 1;
        }
        assert_eq!(n, 22);
        let (code, text) = child(&["--f8-epoch", &d_ok, "--steps", "4", "--expect-start-or14", &a0]);
        assert_eq!(code, 2, "{text}");
        assert!(text.contains("requires a verifier-controlled registration"), "{text}");
        assert!(!text.contains("VERIFIED"), "{text}");
    }

    #[test]
    #[ignore = "writes CLI fixtures to $TV_M2_F8_FIXTURE_DIR"]
    fn f8_write_fixtures() {
        let Ok(dir) = std::env::var(FIXTURE_ENV) else { return };
        let put = |n: &str, b: &[u8]| {
            let p = std::path::Path::new(&dir).join(n);
            std::fs::write(&p, b).unwrap();
            p.to_string_lossy().to_string()
        };
        for (tag, p1, p2) in fixture_set(&put) {
            println!("FIXTURE {tag} {p1} {p2}");
        }
    }
}
