//! The 0xB8 forward as a Stage B.3 [`FwdWitness`] (author: Deepak Buddha):
//! every activation the backward reads, moved from its exact field dyadic
//! onto the B3 integer grid. A value that is not exactly on the grid, or not
//! within the width, is refused by tensor and index; nothing rounds or clamps.
//!
//! Exactness is field equality `x = +-m 2^-f` with `|m| <= 2^bits`. A frac
//! the forward does not declare is found as the least `f <= 60` that holds
//! (`bits <= 31` only: below the true frac the residue passes `2^32`); a
//! wider tensor (`up`, `normed_final`, the logits, `v_exp`) is read at its
//! declared frac.
//!
//! B3 field from 0xB8 source, on its grid:
//! - `x_pre_attn`, `x_pre_mlp`, `x_pre_fin`, `nf`: v2.2 only. The 0xB8
//!   witness leaves them empty (v2.6 reads none of them); a host forward
//!   that gives them has them on `2^-14` within `2^20` (`nf`: least frac).
//! - `u_attn`, `u_mlp`, `u_fin` from `attn_r`, `mlp_rf`, `final_rf`:
//!   `r 2^14` in `[1, 2^24)`.
//! - `n1`, `normed` from `n1_op`, `normed_edge.op`: E4M3 on `2^-9`, and
//!   `op_frac = 9 + sigma`.
//! - Nano `q_rot`, `k_rot` and `v` use the E4M3 fraction 9. Nano `av`
//!   uses the maximum forward `avn` over the eight layers.
//! - `v_exp` from `exp`, `denom_field`: on `out_frac_bits`, causal, the
//!   row sums equal to `D`.
//! - `up`: on `fr.up - sigma`, with `fr.up = fr.normed + leaf(w_up)`.
//! - `silu`, `silu_p` from `silu` and the public SiLU' table: E4M3.
//! - Nano `h_op` uses the maximum `h_s + operand_shift` across layers,
//!   floored at zero. The extracted integer must still fit `2^24`.
//! - `rope_cos`, `rope_sin` from `rope_c`, `rope_s`: `Adjacent`, the same
//!   in every layer.
//! - `normed_final` from `fv.normed` on `F = x_final_frac + final_rf_frac`.
//! - `ce_exp` from `hi.logits` by the CE table recipe of `bwd_engine`.
//!
//! `grids.n1`, `grids.normed`, `grids.up` (and `grids.nf` without `nf`) are
//! v2.2 grids that v2.6 does not read; they are set to `2^-14`. The loss mask
//! is `LossMask::Full`.
#![forbid(unsafe_code)]

use std::fmt::Display;

use crate::goldilocks::Goldilocks as B;
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
use crate::fp8::Fp8;
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
use crate::gpu_pipeline::DeviceResident;
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
use crate::resident::mlp::sound::{silu_index, silu_prime_public_table};
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
use crate::resident::model::faithful_inference::{HeadCapture, KvCapture};
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
use crate::tv::bwd_engine::{FwdView, HeadIn};
use zkml_reduction::tv::b3_ce_numerators::{CE_EXP_CFG, exp_entry as ce_exp_entry};
use zkml_reduction::tv::b3_gemm_ver::{B3OperandSrc, nano_layer_b3_weight_words, nano_layer_gemm_table};
use zkml_reduction::tv::bwd_e4m3_ref::{
    is_e4m3_value, weight_frac, Dims, FwdWitness, Grids, LayerFwd, OpFracs, RecipeVer, RopePairing, CE_EXP_CFG as B3_CE_EXP_CFG,
};
use zkml_reduction::tv::f8_contract::{Mr14Layout, TensorKind, GAIN_WORD, N_PARAMS, OR14_DATA_END, OR14_REGION, OR14_W};
use zkml_reduction::wide::{decompose_exact_dyadic_at, pow2};
use zkml_reduction::wipe::SecretVec;

pub const NAME_B3_FWD_EXTRACT: &str = "B3 forward extract";

/// The fixed `x_pre` and `u` grid (`PRE_GRID`, `K_RF` of the reference).
const PRE_FRAC: u32 = 14;
/// The E4M3 `m0` grid.
const E4M3_FRAC: u32 = 9;
const MAX_FRAC: u32 = 60;

fn bad(what: impl Display) -> String {
    format!("{NAME_B3_FWD_EXTRACT}: {what}")
}

fn need(ok: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(bad(what()))
    }
}

/// 1 layer of the forward on the host, as field values.
pub struct HostLayer<'a> {
    /// `[s, d]` on `2^-14` (v2.2 only).
    pub x_pre_attn: Option<&'a [B]>,
    /// The row scale per row; `u_attn = r 2^14`.
    pub attn_r: &'a [B],
    /// The E4M3 operand `[s, d]` on `2^-9`, denoting `n1 2^n1_shift`.
    pub n1_op: &'a [B],
    pub n1_shift: i32,
    /// `[s, dh]` per query head (`q`) and per KV head (`k`, `v`).
    pub q: Vec<&'a [B]>,
    pub k: Vec<&'a [B]>,
    pub v: Vec<&'a [B]>,
    /// Per query head: exp numerators `[s, s]` on `2^-exp_frac` and their
    /// causal row sums `[s]`.
    pub exp: Vec<&'a [B]>,
    pub exp_frac: u32,
    pub denom: Vec<&'a [B]>,
    /// `[s, dh]` per query head: the `Wo` operand.
    pub av: Vec<&'a [B]>,
    /// Exact grid frac of `av` when known from the forward (`AttnCapture::avn_frac`).
    pub av_frac: Option<u32>,
    /// `[s, d]` on `2^-14` (v2.2 only).
    pub x_pre_mlp: Option<&'a [B]>,
    pub mlp_r: &'a [B],
    /// The E4M3 operand `[s, d]` on `2^-9`, denoting `normed 2^normed_shift`.
    pub normed_op: &'a [B],
    pub normed_shift: i32,
    /// `[s, f]` on `2^-(up_frac - normed_shift)`; `up_frac` is B3's `fr.up`.
    pub up: &'a [B],
    pub up_frac: i32,
    /// `[s, f]` E4M3 on `2^-9`.
    pub silu: &'a [B],
    pub silu_p: &'a [B],
    /// The `Wd` operand `[s, f]`, denoting `h 2^h_shift`.
    pub h_op: &'a [B],
    pub h_shift: i32,
    /// Forward block-descaled down operand grid, including the block spread.
    pub h_s: u32,
    /// `[s, dh]`: `x_rot[j] = x[j] c[j] + x[j ^ 1] s[j]`.
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
}

/// The softmax numerators of the head.
pub enum CeSrc<'a> {
    /// Logits `[s, v]` on `2^-frac`: `ce_exp` by the CE table recipe.
    Logits { z: &'a [B], frac: u32 },
    /// `ce_exp` `[s, v]` as integers.
    Exp(&'a [u64]),
}

/// The forward on the host, as field values.
pub struct HostFwd<'a> {
    pub dims: Dims,
    pub tokens: &'a [u32],
    /// `tokens[r + 1]` for `r < s - 1`; a last entry, if given, is 0.
    pub targets: &'a [u32],
    pub layers: Vec<HostLayer<'a>>,
    /// `[s, d]` on `2^-final_frac`.
    pub normed_final: &'a [B],
    pub final_frac: u32,
    pub final_r: &'a [B],
    /// `[s, d]` on `2^-14` (v2.2 only).
    pub x_pre_fin: Option<&'a [B]>,
    /// `[s, d]`, the head GEMM operand of v2.2 (v2.2 only).
    pub nf: Option<&'a [B]>,
    pub ce: CeSrc<'a>,
}

/// FP32 master words `[out, in]`.
pub struct HostMasters<'a> {
    /// Per layer `wq, wk, wv, wo, w_gate, w_up, w_down, gamma_attn,
    /// gamma_mlp`.
    pub layers: Vec<[&'a [u32]; 9]>,
    pub emb: &'a [u32],
    pub gamma_final: &'a [u32],
}

fn dec_at(x: B, p2: B, bits: u32) -> Option<i64> {
    let (neg, m) = decompose_exact_dyadic_at::<B>(x, p2, bits + 1)?;
    if m > 1u64 << bits {
        return None;
    }
    Some(if neg { -(m as i64) } else { m as i64 })
}

/// Every element as `m` on `2^-frac` with `|m| <= 2^bits` (`bits <= 61`).
fn dec_all(x: &[B], frac: u32, bits: u32, what: &str) -> Result<Vec<i64>, String> {
    need(frac <= MAX_FRAC && bits <= 61, || format!("{what}: frac {frac} or width {bits} out of range"))?;
    let p2 = pow2::<B>(frac as i32);
    x.iter()
        .enumerate()
        .map(|(i, &v)| dec_at(v, p2, bits).ok_or_else(|| bad(format!("{what}[{i}]: not m 2^-{frac} with |m| <= 2^{bits}"))))
        .collect()
}

/// The least `f <= 60` that puts every element of `parts` on `2^-f` within
/// `2^bits`.
fn least_frac(parts: &[&[B]], bits: u32, what: &str) -> Result<u32, String> {
    need(bits <= 31, || format!("{what}: a probed frac needs a width <= 31"))?;
    let p2: Vec<B> = (0..=MAX_FRAC as i32).map(pow2::<B>).collect();
    let mut cur = 0usize;
    for (pi, part) in parts.iter().enumerate() {
        for (i, &x) in part.iter().enumerate() {
            while dec_at(x, p2[cur], bits).is_none() {
                cur += 1;
                need(cur <= MAX_FRAC as usize, || format!("{what} part {pi}[{i}]: on no grid 2^-f (f <= 60) within 2^{bits}"))?;
            }
        }
    }
    Ok(cur as u32)
}

fn dec_e4m3(x: &[B], bits: u32, what: &str) -> Result<Vec<i64>, String> {
    let m = dec_all(x, E4M3_FRAC, bits, what)?;
    match m.iter().position(|&v| !is_e4m3_value(v)) {
        Some(i) => Err(bad(format!("{what}[{i}]: m0 {} is not an E4M3 value on 2^-9", m[i]))),
        None => Ok(m),
    }
}

fn dec_u(r: &[B], what: &str) -> Result<Vec<i64>, String> {
    let u = dec_all(r, PRE_FRAC, 24, what)?;
    match u.iter().position(|&x| !(1..1 << 24).contains(&x)) {
        Some(i) => Err(bad(format!("{what}[{i}]: u = r 2^14 = {} outside [1, 2^24)", u[i]))),
        None => Ok(u),
    }
}

/// Per-head `[s, w]` blocks as 1 `[s, n w]` matrix, head-major columns.
fn join_heads(parts: &[Vec<i64>], s: usize, w: usize) -> Vec<i64> {
    let n = parts.len();
    let mut out = vec![0i64; s * n * w];
    for (hh, p) in parts.iter().enumerate() {
        for t in 0..s {
            out[t * n * w + hh * w..t * n * w + (hh + 1) * w].copy_from_slice(&p[t * w..(t + 1) * w]);
        }
    }
    out
}

fn dec_heads_bits(parts: &[&[B]], frac: u32, bits: u32, s: usize, w: usize, what: &str) -> Result<Vec<i64>, String> {
    let m: Vec<Vec<i64>> =
        parts.iter().enumerate().map(|(i, p)| dec_all(p, frac, bits, &format!("{what} head {i}"))).collect::<Result<_, _>>()?;
    Ok(join_heads(&m, s, w))
}

fn dec_heads(parts: &[&[B]], frac: u32, s: usize, w: usize, what: &str) -> Result<Vec<i64>, String> {
    dec_heads_bits(parts, frac, 24, s, w, what)
}

/// The causal exp numerators `[h, s, s]` and their check against `D`.
fn dec_exp(hl: &HostLayer<'_>, s: usize, l: usize) -> Result<Vec<u64>, String> {
    let mut out = Vec::with_capacity(hl.exp.len() * s * s);
    for (hh, (e, d)) in hl.exp.iter().zip(&hl.denom).enumerate() {
        let at = format!("layer {l} exp head {hh}");
        let m = dec_all(e, hl.exp_frac, 32, &at)?;
        let den = dec_all(d, hl.exp_frac, 32, &format!("layer {l} denom head {hh}"))?;
        for q in 0..s {
            let row = &m[q * s..(q + 1) * s];
            need(row.iter().all(|&x| x >= 0), || format!("{at} row {q}: a negative numerator"))?;
            need(row[q + 1..].iter().all(|&x| x == 0), || format!("{at} row {q}: a numerator above the diagonal"))?;
            let sum: i64 = row.iter().sum();
            need(sum == den[q] && (1..=1i64 << 32).contains(&sum), || format!("{at} row {q}: sum {sum}, D {}", den[q]))?;
            out.extend(row.iter().map(|&x| x as u64));
        }
    }
    Ok(out)
}

/// The CE numerators `[s, v]` of the logits on `2^-frac` (the engine's
/// recipe on [`CE_EXP_CFG`]).
pub fn ce_exp_of_logits(z: &[B], s: usize, v: usize, frac: u32) -> Result<Vec<u64>, String> {
    need(z.len() == s * v, || format!("{} logits for {s} x {v}", z.len()))?;
    need(B3_CE_EXP_CFG.out_frac() == CE_EXP_CFG.out_frac_bits, || "the CE configs of B3 and the engine differ".into())?;
    let tab = zkml_reduction::skel::tab_exp(CE_EXP_CFG).ok_or_else(|| bad("the CE exp table did not build"))?;
    let mut out = Vec::with_capacity(s * v);
    for r in 0..s {
        let row = SecretVec::new(dec_all(&z[r * v..(r + 1) * v], frac, 61, &format!("logits row {r}"))?);
        let zmax = row.iter().copied().max().unwrap_or(0);
        out.extend(row.iter().map(|&x| ce_exp_entry(&tab, (zmax - x) as u64, frac)));
    }
    Ok(out)
}

/// The `[s, dh]` RoPE tables (field-equal in every layer) and their grid.
fn rope_tables(layers: &[HostLayer<'_>]) -> Result<(Vec<i64>, Vec<i64>, i32), String> {
    let first = layers.first().ok_or_else(|| bad("no layer"))?;
    for (l, hl) in layers.iter().enumerate() {
        need(hl.rope_c == first.rope_c && hl.rope_s == first.rope_s, || format!("layer {l}: RoPE tables differ from layer 0"))?;
    }
    let f = least_frac(&[first.rope_c, first.rope_s], 16, "rope")?;
    Ok((dec_all(first.rope_c, f, 16, "rope_c")?, dec_all(first.rope_s, f, 16, "rope_s")?, -(f as i32)))
}

fn check_masters(m: &HostMasters<'_>, dims: Dims, leaf_fracs: &[i32]) -> Result<(), String> {
    let Dims { d, f, v, layers, .. } = dims;
    let (hd, kvd) = (dims.hd(), dims.kvd());
    need(m.layers.len() == layers && leaf_fracs.len() == 7 * layers + 1, || "masters or leaf fracs off the layers".into())?;
    let lens = [hd * d, kvd * d, kvd * d, d * hd, f * d, f * d, d * f, d, d];
    let names = ["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down", "gamma_attn", "gamma_mlp"];
    for (l, ws) in m.layers.iter().enumerate() {
        for (k, w) in ws.iter().enumerate() {
            need(w.len() == lens[k], || format!("layer {l} {}: {} words, owed {}", names[k], w.len(), lens[k]))?;
            if k < 7 {
                let wf = weight_frac(w).map_err(|e| bad(format!("layer {l} {}: {e:?}", names[k])))?;
                let lf = leaf_fracs[7 * l + k];
                need(wf == lf, || format!("layer {l} {}: leaf frac {lf}, the masters give 9 + s_T = {wf}", names[k]))?;
            }
        }
        for (k, g) in ws[7..].iter().enumerate() {
            let i = g.iter().position(|&x| x != GAIN_WORD);
            need(i.is_none(), || format!("layer {l} {} [{i:?}]: a gain word other than 1.0", names[7 + k]))?;
        }
    }
    need(m.emb.len() == v * d && m.gamma_final.len() == d, || "embedding or final gain off the dims".into())?;
    let wf = weight_frac(m.emb).map_err(|e| bad(format!("embedding: {e:?}")))?;
    need(wf == leaf_fracs[7 * layers], || format!("embedding: leaf frac {}, masters {wf}", leaf_fracs[7 * layers]))?;
    let i = m.gamma_final.iter().position(|&x| x != GAIN_WORD);
    need(i.is_none(), || format!("final gain [{i:?}]: a gain word other than 1.0"))
}

/// The pre-gain input on `2^-14` within `2^20`, or empty if not given.
fn dec_pre(x: Option<&[B]>, what: &str) -> Result<Vec<i64>, String> {
    x.map_or(Ok(Vec::new()), |x| dec_all(x, PRE_FRAC, 20, what))
}

/// The v2.6 [`FwdWitness`] of a host forward and its masters;
/// `leaf_fracs` (`9 + s_T`, B3 order) must equal `weight_frac` of each
/// master tensor. The witness passes `FwdWitness::validate_for(V2_6)`, and
/// also `validate` (v2.2) when every pre-gain input is given.
pub fn fwd_witness_from_host(h: &HostFwd<'_>, m: &HostMasters<'_>, leaf_fracs: &[i32]) -> Result<FwdWitness, String> {
    let dims = h.dims;
    dims.validate().map_err(|e| bad(format!("dims: {e:?}")))?;
    let Dims { s, d, f, h: nh, kv, dh, v, layers } = dims;
    need(h.layers.len() == layers, || format!("{} host layers for {layers}", h.layers.len()))?;
    need(h.tokens.len() == s && h.tokens.iter().all(|&t| (t as usize) < v), || "tokens off [0, v)^s".into())?;
    need((s - 1..=s).contains(&h.targets.len()), || format!("{} targets for {s} rows", h.targets.len()))?;
    for r in 0..h.targets.len() {
        let owed = if r + 1 < s { h.tokens[r + 1] } else { 0 };
        need(h.targets[r] == owed, || format!("target {r} is {}, owed {owed}", h.targets[r]))?;
    }
    check_masters(m, dims, leaf_fracs)?;
    let pre_sd = |x: Option<&[B]>| x.is_none_or(|x| x.len() == s * d);
    for (l, hl) in h.layers.iter().enumerate() {
        let sd = pre_sd(hl.x_pre_attn) && pre_sd(hl.x_pre_mlp) && hl.n1_op.len() == s * d && hl.normed_op.len() == s * d;
        let sf = [hl.up, hl.silu, hl.silu_p, hl.h_op].iter().all(|x| x.len() == s * f);
        let heads = hl.q.len() == nh && hl.exp.len() == nh && hl.denom.len() == nh && hl.av.len() == nh;
        let per = hl.q.iter().chain(&hl.k).chain(&hl.v).chain(&hl.av).all(|x| x.len() == s * dh)
            && hl.exp.iter().all(|x| x.len() == s * s)
            && hl.denom.iter().all(|x| x.len() == s);
        let ok = sd
            && sf
            && heads
            && per
            && hl.k.len() == kv
            && hl.v.len() == kv
            && hl.attn_r.len() == s
            && hl.mlp_r.len() == s
            && hl.rope_c.len() == s * dh
            && hl.rope_s.len() == s * dh;
        need(ok, || format!("layer {l}: a host tensor off the dims"))?;
    }
    fn all<'a>(ls: &[HostLayer<'a>], pick: for<'b> fn(&'b HostLayer<'a>) -> &'b [&'a [B]]) -> Vec<&'a [B]> {
        ls.iter().flat_map(|hl| pick(hl).iter().copied()).collect()
    }
    let (fq, fk, fv, fav, g_h, h_spread) = if dims == Dims::NANO {
        use zkml_reduction::tv::b3_forward_operands::{OperandLedger, nano_operand_fracs};
        let rows: Vec<_> = h.layers.iter().map(|hl| OperandLedger {
            h_shift: hl.h_shift, h_s: hl.h_s, avn: hl.av_frac,
        }).collect();
        let [down, av, q, k, v] = nano_operand_fracs(&rows).map_err(bad)?;
        let spread = rows.iter().map(|l| i32::from(down) - l.h_shift - l.h_s as i32).max().unwrap_or(0);
        (u32::from(q), u32::from(k), u32::from(v), u32::from(av), i32::from(down), spread)
    } else {
        // Small reference fixtures need not carry the Nano forward ledger.
        let fq = least_frac(&all(&h.layers, |hl| &hl.q[..]), 24, "q")?;
        let fk = least_frac(&all(&h.layers, |hl| &hl.k[..]), 24, "k")?;
        let fv = least_frac(&all(&h.layers, |hl| &hl.v[..]), 24, "v")?;
        let fav = if h.layers.iter().all(|hl| hl.av_frac.is_some()) {
            h.layers.iter().filter_map(|hl| hl.av_frac).max().unwrap_or(0)
        } else {
            least_frac(&all(&h.layers, |hl| &hl.av[..]), 31, "av")?
        };
        let mut g_h = i32::MIN;
        let mut h_lo = i32::MAX;
        for (l, hl) in h.layers.iter().enumerate() {
            let fl = least_frac(&[hl.h_op], 24, &format!("layer {l} h_op"))?;
            g_h = g_h.max(fl as i32 + hl.h_shift);
            h_lo = h_lo.min(fl as i32 + hl.h_shift);
        }
        (fq, fk, fv, fav, g_h, g_h - h_lo)
    };
    let (rope_cos, rope_sin, g_rope) = rope_tables(&h.layers)?;
    let mut lays = Vec::with_capacity(layers);
    let mut op_fracs = Vec::with_capacity(layers);
    for (l, hl) in h.layers.iter().enumerate() {
        let at = |x: &str| format!("layer {l} {x}");
        let fr = OpFracs { n1: E4M3_FRAC as i32 + hl.n1_shift, normed: E4M3_FRAC as i32 + hl.normed_shift, up: hl.up_frac };
        let leaf_up = leaf_fracs[7 * l + 5];
        need(fr.up == fr.normed + leaf_up, || format!("layer {l}: up frac {}, owed normed {} + w_up {leaf_up}", fr.up, fr.normed))?;
        let up_dec = u32::try_from(fr.up - hl.normed_shift).map_err(|_| bad(at("up: a negative frac")))?;
        let h_dec = u32::try_from(g_h - hl.h_shift).map_err(|_| bad(at("h_op: a negative frac")))?;
        let n = |x: &[u32]| x.to_vec();
        let mw = &m.layers[l];
        lays.push(LayerFwd {
            wq: n(mw[0]),
            wk: n(mw[1]),
            wv: n(mw[2]),
            wo: n(mw[3]),
            wg: n(mw[4]),
            wu: n(mw[5]),
            wd: n(mw[6]),
            gamma_attn: n(mw[7]),
            gamma_mlp: n(mw[8]),
            x_pre_attn: dec_pre(hl.x_pre_attn, &at("x_pre_attn"))?,
            u_attn: dec_u(hl.attn_r, &at("attn_r"))?,
            n1: dec_e4m3(hl.n1_op, 18, &at("n1_op"))?,
            q_rot: dec_heads(&hl.q, fq, s, dh, &at("q"))?,
            k_rot: dec_heads(&hl.k, fk, s, dh, &at("k"))?,
            v: dec_heads(&hl.v, fv, s, dh, &at("v"))?,
            v_exp: dec_exp(hl, s, l)?,
            av: dec_heads_bits(&hl.av, fav, 48, s, dh, &at("av"))?,
            x_pre_mlp: dec_pre(hl.x_pre_mlp, &at("x_pre_mlp"))?,
            u_mlp: dec_u(hl.mlp_r, &at("mlp_r"))?,
            normed: dec_e4m3(hl.normed_op, 18, &at("normed_op"))?,
            up: dec_all(hl.up, up_dec, 45, &at("up"))?,
            silu: dec_e4m3(hl.silu, 18, &at("silu"))?,
            silu_p: dec_e4m3(hl.silu_p, 10, &at("silu_p"))?,
            h_op: dec_all(hl.h_op, h_dec, 24, &at(&format!("h_op (1 g.h for all layers, spread {h_spread} bits)")))?,
        });
        op_fracs.push(fr);
    }
    need(h.normed_final.len() == s * d && pre_sd(h.x_pre_fin) && pre_sd(h.nf), || "head tensors off [s, d]".into())?;
    need(h.final_r.len() == s, || "final row scales off s".into())?;
    let fnf = match h.nf {
        Some(nf) => least_frac(&[nf], 24, "nf")?,
        None => PRE_FRAC,
    };
    let ce_exp = match h.ce {
        CeSrc::Logits { z, frac } => ce_exp_of_logits(z, s, v, frac)?,
        CeSrc::Exp(e) => {
            need(e.len() == s * v, || "ce_exp off [s, v]".into())?;
            e.to_vec()
        }
    };
    let grids = Grids {
        n1: -(PRE_FRAC as i32),
        q: -(fq as i32),
        k: -(fk as i32),
        v: -(fv as i32),
        av: -(fav as i32),
        normed: -(PRE_FRAC as i32),
        up: -(PRE_FRAC as i32),
        h: -g_h,
        nf: -(fnf as i32),
        rope: g_rope,
    };
    let w = FwdWitness {
        dims,
        grids,
        rope_pairing: RopePairing::Adjacent,
        tokens: h.tokens.to_vec(),
        loss_mask: vec![1; s],
        emb: m.emb.to_vec(),
        gamma_final: m.gamma_final.to_vec(),
        rope_cos,
        rope_sin,
        x_pre_fin: dec_pre(h.x_pre_fin, "x_pre_fin")?,
        u_fin: dec_u(h.final_r, "final_rf")?,
        nf: h.nf.map_or(Ok(Vec::new()), |nf| dec_all(nf, fnf, 24, "nf"))?,
        ce_exp,
        layers: lays,
        op_fracs,
        final_frac: h.final_frac as i32,
        normed_final: dec_all(h.normed_final, h.final_frac, 61, "normed_final")?,
        leaf_fracs: leaf_fracs.to_vec(),
    };
    w.validate_for(RecipeVer::V2_6).map_err(|e| bad(format!("the witness fails B3 validate: {e:?}")))?;
    Ok(w)
}

/// The masters at their `OR14_in` `w` cells and the
/// `LayerLeafFracs` (B3 order) from `s_T` (f8 `st_index` order). The words
/// are the flat parameters, the `w` region or all of `OR14_in`.
/// The returned embedding still has the OR14 order `[channel, vocab]`.
pub fn masters_from_or14<'a>(masters_w: &'a [u32], s_t: &[i32; 57]) -> Result<(HostMasters<'a>, Vec<i32>), String> {
    let n = masters_w.len() as u64;
    need([N_PARAMS, OR14_REGION, OR14_DATA_END].contains(&n), || format!("{n} master words, owed the OR14_in w cells"))?;
    let lay = Mr14Layout::nano().map_err(|e| bad(format!("{}: {}", e.name, e.why)))?;
    let layers = Dims::NANO.layers;
    let mut per: Vec<[Option<&'a [u32]>; 9]> = vec![[None; 9]; layers];
    let (mut emb, mut gamma_final) = (None, None);
    let mut leaf: Vec<Option<i32>> = vec![None; 7 * layers + 1];
    for sl in &lay.slots {
        let at = (sl.or14[0] - OR14_W) as usize;
        let words = masters_w.get(at..at + sl.len() as usize).ok_or_else(|| bad(format!("{}: past the words", sl.name())))?;
        let l = sl.layer as usize;
        let k = match sl.kind {
            TensorKind::Wq => 0,
            TensorKind::Wk => 1,
            TensorKind::Wv => 2,
            TensorKind::Wo => 3,
            TensorKind::Gate => 4,
            TensorKind::Up => 5,
            TensorKind::Down => 6,
            TensorKind::AttnNorm => 7,
            TensorKind::MlpNorm => 8,
            TensorKind::Embedding => {
                emb = Some(words);
                leaf[7 * layers] = sl.st_index.map(|i| 9 + s_t[i as usize]);
                continue;
            }
            TensorKind::FinalNorm => {
                gamma_final = Some(words);
                continue;
            }
        };
        need(l < layers && per[l][k].is_none(), || format!("{}: a second or out-of-range slot", sl.name()))?;
        per[l][k] = Some(words);
        if k < 7 {
            leaf[7 * l + k] = sl.st_index.map(|i| 9 + s_t[i as usize]);
        }
    }
    let layers_w = per
        .into_iter()
        .enumerate()
        .map(|(l, ws)| {
            let mut out: [&[u32]; 9] = [&[]; 9];
            for (k, w) in ws.into_iter().enumerate() {
                out[k] = w.ok_or_else(|| bad(format!("layer {l} tensor {k}: no slot")))?;
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let leaf = leaf.into_iter().collect::<Option<Vec<i32>>>().ok_or_else(|| bad("a trainable tensor has no s_T"))?;
    let emb = emb.ok_or_else(|| bad("no embedding slot"))?;
    let gamma_final = gamma_final.ok_or_else(|| bad("no final gain slot"))?;
    Ok((HostMasters { layers: layers_w, emb, gamma_final }, leaf))
}

/// Reorder the committed tied embedding for the B3 backward's weight view.
fn or14_embedding_to_b3(emb: &[u32], d: usize, v: usize) -> Result<SecretVec<u32>, String> {
    need(emb.len() == d * v, || "OR14 embedding is off [channel, vocab]".into())?;
    let token_major = (0..v).flat_map(|token| (0..d).map(move |channel| emb[channel * v + token])).collect();
    Ok(SecretVec::new(token_major))
}

/// Reorder every trained projection to the host B3 [output, input] view.
/// Do this at the OR14 boundary and keep the checkpoint and proof layouts.
fn or14_projections_to_b3(m: &HostMasters<'_>) -> Result<Vec<[SecretVec<u32>; 7]>, String> {
    let kinds = [TensorKind::Wq, TensorKind::Wk, TensorKind::Wv, TensorKind::Wo, TensorKind::Gate, TensorKind::Up, TensorKind::Down];
    m.layers.iter().enumerate().map(|(layer, words)| {
        let table = nano_layer_gemm_table(layer as u32);
        kinds.into_iter().zip(words).map(|(kind, words)| {
            let spec = table.iter().find(|spec| matches!(spec.op_b, B3OperandSrc::Mr14Weight { kind: source, .. } if source == kind))
                .ok_or_else(|| bad(format!("layer {layer}: missing {kind:?} dgrad weight layout")))?;
            nano_layer_b3_weight_words(spec, words).map_err(|e| bad(e.why))
        }).collect::<Result<Vec<_>, _>>()?.try_into().map_err(|_| bad("incomplete Nano projection weights"))
    }).collect()
}

/// Feed a Nano host forward with its original OR14 masters.
pub fn fwd_witness_from_host_or14(
    host: &HostFwd<'_>,
    masters: &HostMasters<'_>,
    leaf_fracs: &[i32],
) -> Result<FwdWitness, String> {
    need(host.dims == Dims::NANO, || "OR14 requires the Nano dimensions".into())?;
    let embedding = or14_embedding_to_b3(masters.emb, host.dims.d, host.dims.v)?;
    let projections = or14_projections_to_b3(masters)?;
    let layers = masters.layers.iter().zip(&projections).map(|(layer, words)| {
        std::array::from_fn(|i| words.get(i).map_or(layer[i], |w| &w[..]))
    }).collect();
    let masters = HostMasters { layers, emb: &embedding, gamma_final: masters.gamma_final };
    fwd_witness_from_host(host, &masters, leaf_fracs)
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn hv<'a>(x: &'a DeviceResident<B>, n: usize, what: &str) -> Result<&'a [B], String> {
    need(!x.is_absent(), || format!("{what}: no host mirror (download it first)"))?;
    let h = x.host_view();
    need(h.len() == n, || format!("{what}: {} cells, owed {n}", h.len()))?;
    Ok(h)
}

/// A capture read: the cells of `x` (`n` owed, `what` names it), secret.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub type Fetch<'f> = dyn FnMut(&DeviceResident<B>, usize, &str) -> Result<SecretVec<B>, String> + 'f;

/// The captures of 1 layer, fetched.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
struct Got {
    n1_op: SecretVec<B>,
    q: Vec<SecretVec<B>>,
    k: Vec<SecretVec<B>>,
    v: Vec<SecretVec<B>>,
    exp: Vec<SecretVec<B>>,
    av: Vec<SecretVec<B>>,
    normed_op: SecretVec<B>,
    up: SecretVec<B>,
    silu: SecretVec<B>,
    silu_p: SecretVec<B>,
    h_op: SecretVec<B>,
}

/// The 0xB8 forward of 1 Llama Nano 8M step as a v2.6 [`FwdWitness`]:
/// host mirrors of `fv.caps`, `fv.normed`, `hi`; masters `[out, in]` from
/// `OR14_in` (not `.zkll`); `s_t` in f8 `st_index` order. Refuses the `U`
/// requant domain and a forward without the `normed` operand edge.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn fwd_witness_from_0xb8(
    fv: &FwdView<'_>,
    hi: &HeadIn<'_>,
    masters_w: &[u32],
    s_t: &[i32; 57],
    tokens: &[u32],
    targets: &[u32],
) -> Result<FwdWitness, String> {
    let mut host = |x: &DeviceResident<B>, n: usize, w: &str| hv(x, n, w).map(|h| SecretVec::new(h.to_vec()));
    fwd_witness_from_0xb8_by(&mut host, fv, hi, masters_w, s_t, tokens, targets)
}

/// [`fwd_witness_from_0xb8`] with every capture read by `get` (a device
/// download where the forward kept no host mirror).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn fwd_witness_from_0xb8_by(
    get: &mut Fetch<'_>,
    fv: &FwdView<'_>,
    hi: &HeadIn<'_>,
    masters_w: &[u32],
    s_t: &[i32; 57],
    tokens: &[u32],
    targets: &[u32],
) -> Result<FwdWitness, String> {
    let id = fv.dims;
    let dims = Dims {
        s: 1 << id.n_s_vars,
        d: 1 << id.n_model_vars,
        f: 1 << id.n_ff_vars,
        h: id.n_q_heads,
        kv: id.n_kv_heads,
        dh: 1 << id.n_dim_vars,
        v: 1 << id.n_vocab_vars,
        layers: id.n_layers,
    };
    need(dims == Dims::NANO, || format!("dims {dims:?}, owed Llama Nano 8M"))?;
    let Dims { s, d, f, dh, layers, .. } = dims;
    need(fv.ids.len() == s && fv.ids.iter().zip(tokens).all(|(&a, &b)| a == b as usize), || "tokens differ from fv.ids".into())?;
    need(fv.caps.len() == layers && hi.attn_r.len() == layers && hi.mlp_rf.len() == layers, || "captures off the layers".into())?;
    let (masters, leaf_fracs) = masters_from_or14(masters_w, s_t)?;
    let c_scale = pow2::<B>(-((id.n_dim_vars / 2) as i32));
    let dsilu = silu_prime_public_table::<Fp8>();
    let mut fetch = |x: &DeviceResident<B>, n: usize, w: &str| -> Result<SecretVec<B>, String> {
        let v = get(x, n, w)?;
        need(v.len() == n, || format!("{w}: {} cells fetched, owed {n}", v.len()))?;
        Ok(v)
    };
    let mut got = Vec::with_capacity(layers);
    let mut shifts = Vec::with_capacity(layers);
    for (l, cap) in fv.caps.iter().enumerate() {
        let (ac, mw) = (&cap.attn_cap, &cap.mlp);
        let at = |x: &str| format!("layer {l} {x}");
        need(ac.c_scale == c_scale, || at("the score scale is not 2^-(log2 dh / 2)"))?;
        need(ac.avn_frac.is_some(), || at("the U requant domain (B3 reads the av / D operand)"))?;
        let edge = mw.normed_edge.as_ref().ok_or_else(|| bad(at("no normed operand edge (v2.6 reads normed_op)")))?;
        need(ac.heads.len() == id.n_q_heads && ac.kv.len() == id.n_kv_heads, || at("heads off the dims"))?;
        for (i, hc) in ac.heads.iter().enumerate() {
            need(hc.denom_field.len() == s, || at(&format!("denom head {i} off s")))?;
        }
        let gate = fetch(&mw.gate, s * f, &at("gate"))?;
        let (gf, gs) = (mw.gate_frac, mw.gate_shift());
        let mut silu_p = SecretVec::with_capacity(s * f);
        for &g in gate.iter() {
            let i = silu_index(g, gf, gs);
            silu_p.push(*dsilu.get(i).ok_or_else(|| bad(at(&format!("SiLU index {i} past the table"))))?);
        }
        drop(gate);
        let mut heads = |pick: fn(&HeadCapture) -> &DeviceResident<B>, n: usize, w: &str| {
            ac.heads.iter().enumerate().map(|(i, hc)| fetch(pick(hc), n, &at(&format!("{w} head {i}")))).collect::<Result<Vec<_>, _>>()
        };
        let (q, exp, av) =
            (heads(|hc| &hc.q, s * dh, "q")?, heads(|hc| &hc.exp, s * s, "exp")?, heads(|hc| &hc.av_norm, s * dh, "av_norm")?);
        let mut kvs = |pick: fn(&KvCapture) -> &DeviceResident<B>, w: &str| {
            ac.kv.iter().enumerate().map(|(i, kc)| fetch(pick(kc), s * dh, &at(&format!("{w} kv {i}")))).collect::<Result<Vec<_>, _>>()
        };
        let (k, v) = (kvs(|kc| &kc.k, "k")?, kvs(|kc| &kc.v, "v")?);
        got.push(Got {
            n1_op: fetch(&ac.n1_op, s * d, &at("n1_op"))?,
            q,
            k,
            v,
            exp,
            av,
            normed_op: fetch(&edge.op, s * d, &at("normed_op"))?,
            up: fetch(&mw.up, s * f, &at("up"))?,
            silu: fetch(&mw.silu, s * f, &at("silu"))?,
            silu_p,
            h_op: fetch(&mw.h_op, s * f, &at("h_op"))?,
        });
        let normed_shift = i32::try_from(edge.scale_shift()).map_err(|_| bad(at("normed scale shift")))?;
        let h_shift = i32::try_from(mw.operand_shift()).map_err(|_| bad(at("h operand shift")))?;
        shifts.push((normed_shift, h_shift));
    }
    let normed = fetch(fv.normed, s * d, "normed_final")?;
    fn refs(v: &[SecretVec<B>]) -> Vec<&[B]> {
        v.iter().map(|x| &x[..]).collect()
    }
    let hls = fv
        .caps
        .iter()
        .zip(&got)
        .zip(&shifts)
        .enumerate()
        .map(|(l, ((cap, g), &(normed_shift, h_shift)))| {
            let ac = &cap.attn_cap;
            HostLayer {
                x_pre_attn: None,
                attn_r: &hi.attn_r[l],
                n1_op: &g.n1_op,
                n1_shift: 0,
                q: refs(&g.q),
                k: refs(&g.k),
                v: refs(&g.v),
                exp: refs(&g.exp),
                // HeadCapture::exp and denom_field hold unscaled integer numerators.
                exp_frac: 0,
                denom: ac.heads.iter().map(|hc| &hc.denom_field[..]).collect(),
                av: refs(&g.av),
                av_frac: ac.avn_frac,
                x_pre_mlp: None,
                mlp_r: &hi.mlp_rf[l],
                normed_op: &g.normed_op,
                normed_shift,
                up: &g.up,
                up_frac: E4M3_FRAC as i32 + normed_shift + leaf_fracs[7 * l + 5],
                silu: &g.silu,
                silu_p: &g.silu_p,
                h_op: &g.h_op,
                h_s: cap.mlp.h_s,
                h_shift,
                rope_c: &ac.rope_c,
                rope_s: &ac.rope_s,
            }
        })
        .collect();
    // The chained head supplies the BR14 mantissas. The B3 extractor
    // expects the represented dyadics before it converts them to Q14.
    let rf_scale = pow2::<B>(-(hi.final_rf_frac as i32));
    let final_r = SecretVec::new(hi.final_rf.iter().map(|&mantissa| mantissa * rf_scale).collect());
    let host = HostFwd {
        dims,
        tokens,
        targets,
        layers: hls,
        normed_final: &normed,
        final_frac: hi.x_final_frac + hi.final_rf_frac,
        final_r: &final_r,
        x_pre_fin: None,
        nf: None,
        ce: CeSrc::Logits { z: hi.logits, frac: hi.logit_frac + hi.final_rf_frac },
    };
    fwd_witness_from_host_or14(&host, &masters, &leaf_fracs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::tv::bwd_e4m3_ref::{run_b3_backward_on_fwd_witness, synth_fwd_witness_for, RecipeVer, RunOpts, Step};
    use zkml_reduction::tv::f8_contract::N_TRAINABLE;

    const SEED: u64 = 0xB3_E7_0001;

    fn fe(x: i64, frac: i32) -> B {
        let m = if x < 0 { -B::from(x.unsigned_abs()) } else { B::from(x as u64) };
        m * pow2::<B>(-frac)
    }

    fn enc(x: &[i64], frac: i32) -> Vec<B> {
        let p = pow2::<B>(-frac);
        x.iter().map(|&v| fe(v, 0) * p).collect()
    }

    fn split_heads(x: &[i64], s: usize, n: usize, w: usize, frac: i32) -> Vec<Vec<B>> {
        (0..n).map(|hh| (0..s).flat_map(|t| enc(&x[t * n * w + hh * w..t * n * w + (hh + 1) * w], frac)).collect()).collect()
    }

    /// The field image of a witness, as a 0xB8 forward would hold it.
    struct Enc {
        x_pre: Vec<[Vec<B>; 2]>,
        r: Vec<[Vec<B>; 2]>,
        ops: Vec<[Vec<B>; 2]>,
        shifts: Vec<[i32; 3]>,
        q: Vec<Vec<Vec<B>>>,
        k: Vec<Vec<Vec<B>>>,
        v: Vec<Vec<Vec<B>>>,
        exp: Vec<Vec<Vec<B>>>,
        exp_frac: Vec<u32>,
        den: Vec<Vec<Vec<B>>>,
        av: Vec<Vec<Vec<B>>>,
        mlp: Vec<[Vec<B>; 4]>,
        rope: [Vec<B>; 2],
        head: [Vec<B>; 4],
        targets: Vec<u32>,
    }

    /// A v2.6 witness the forward could have made: full loss mask and
    /// `fr.up = fr.normed + leaf(w_up)`.
    fn witness(dims: Dims) -> FwdWitness {
        let mut w = synth_fwd_witness_for(dims, SEED, Step::One, RecipeVer::V2_6).unwrap();
        w.loss_mask = vec![1; dims.s];
        if dims == Dims::NANO {
            // The Nano extractor reads the actual E4M3 grid, unlike the
            // generic synthetic witness, which defaults to Q14 for all sites.
            w.grids.q = -9;
            w.grids.k = -9;
            w.grids.v = -9;
        }
        for l in 0..dims.layers {
            w.op_fracs[l].up = w.op_fracs[l].normed + w.leaf_fracs[7 * l + 5];
        }
        w.validate().unwrap();
        w
    }

    fn encode(w: &FwdWitness) -> Enc {
        let Dims { s, h, kv, dh, layers, .. } = w.dims;
        let g = w.grids;
        let mut e = Enc {
            x_pre: Vec::new(),
            r: Vec::new(),
            ops: Vec::new(),
            shifts: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            exp: Vec::new(),
            exp_frac: Vec::new(),
            den: Vec::new(),
            av: Vec::new(),
            mlp: Vec::new(),
            rope: [enc(&w.rope_cos, -g.rope), enc(&w.rope_sin, -g.rope)],
            head: [enc(&w.normed_final, w.final_frac), enc(&w.u_fin, 14), enc(&w.x_pre_fin, 14), enc(&w.nf, -g.nf)],
            targets: (0..s).map(|r| if r + 1 < s { w.tokens[r + 1] } else { 0 }).collect(),
        };
        for (l, lf) in w.layers.iter().enumerate() {
            let fr = w.op_fracs[l];
            let h_shift = l as i32 - 2;
            let ef = 16 + (l as u32 % 3);
            e.x_pre.push([enc(&lf.x_pre_attn, 14), enc(&lf.x_pre_mlp, 14)]);
            e.r.push([enc(&lf.u_attn, 14), enc(&lf.u_mlp, 14)]);
            e.ops.push([enc(&lf.n1, 9), enc(&lf.normed, 9)]);
            e.shifts.push([fr.n1 - 9, fr.normed - 9, h_shift]);
            e.q.push(split_heads(&lf.q_rot, s, h, dh, -g.q));
            e.k.push(split_heads(&lf.k_rot, s, kv, dh, -g.k));
            e.v.push(split_heads(&lf.v, s, kv, dh, -g.v));
            e.av.push(split_heads(&lf.av, s, h, dh, -g.av));
            let ve: Vec<i64> = lf.v_exp.iter().map(|&x| x as i64).collect();
            e.exp.push((0..h).map(|hh| enc(&ve[hh * s * s..(hh + 1) * s * s], ef as i32)).collect());
            e.den.push(
                (0..h)
                    .map(|hh| (0..s).map(|q| fe(ve[(hh * s + q) * s..(hh * s + q) * s + q + 1].iter().sum(), ef as i32)).collect())
                    .collect(),
            );
            e.exp_frac.push(ef);
            let up_frac = fr.up - (fr.normed - 9);
            e.mlp.push([enc(&lf.up, up_frac), enc(&lf.silu, 9), enc(&lf.silu_p, 9), enc(&lf.h_op, -g.h - h_shift)]);
        }
        assert_eq!(e.x_pre.len(), layers);
        e
    }

    fn host<'a>(w: &'a FwdWitness, e: &'a Enc) -> (HostFwd<'a>, HostMasters<'a>) {
        let refs = |v: &'a [Vec<B>]| v.iter().map(|x| &x[..]).collect::<Vec<&[B]>>();
        let layers = (0..w.dims.layers)
            .map(|l| HostLayer {
                x_pre_attn: Some(&e.x_pre[l][0][..]),
                attn_r: &e.r[l][0],
                n1_op: &e.ops[l][0],
                n1_shift: e.shifts[l][0],
                q: refs(&e.q[l][..]),
                k: refs(&e.k[l][..]),
                v: refs(&e.v[l][..]),
                exp: refs(&e.exp[l][..]),
                exp_frac: e.exp_frac[l],
                denom: refs(&e.den[l][..]),
                av: refs(&e.av[l][..]),
                av_frac: (w.dims == Dims::NANO).then_some((-w.grids.av) as u32),
                x_pre_mlp: Some(&e.x_pre[l][1][..]),
                mlp_r: &e.r[l][1],
                normed_op: &e.ops[l][1],
                normed_shift: e.shifts[l][1],
                up: &e.mlp[l][0],
                up_frac: w.op_fracs[l].up,
                silu: &e.mlp[l][1],
                silu_p: &e.mlp[l][2],
                h_op: &e.mlp[l][3],
                h_s: u32::try_from(-w.grids.h - e.shifts[l][2]).unwrap(),
                h_shift: e.shifts[l][2],
                rope_c: &e.rope[0],
                rope_s: &e.rope[1],
            })
            .collect();
        let hf = HostFwd {
            dims: w.dims,
            tokens: &w.tokens,
            targets: &e.targets,
            layers,
            normed_final: &e.head[0],
            final_frac: w.final_frac as u32,
            final_r: &e.head[1],
            x_pre_fin: Some(&e.head[2][..]),
            nf: Some(&e.head[3][..]),
            ce: CeSrc::Exp(&w.ce_exp),
        };
        let ms = HostMasters {
            layers: w
                .layers
                .iter()
                .map(|lf| {
                    [
                        &lf.wq[..],
                        &lf.wk[..],
                        &lf.wv[..],
                        &lf.wo[..],
                        &lf.wg[..],
                        &lf.wu[..],
                        &lf.wd[..],
                        &lf.gamma_attn[..],
                        &lf.gamma_mlp[..],
                    ]
                })
                .collect(),
            emb: &w.emb,
            gamma_final: &w.gamma_final,
        };
        (hf, ms)
    }

    fn round_trip(dims: Dims) -> FwdWitness {
        let w = witness(dims);
        let e = encode(&w);
        let (hf, ms) = host(&w, &e);
        let got = fwd_witness_from_host(&hf, &ms, &w.leaf_fracs).unwrap();
        assert_eq!(got.grids, w.grids, "the grids come back");
        assert_eq!(got.op_fracs, w.op_fracs, "the operand fracs come back");
        assert_eq!(got, w, "the witness comes back bit for bit");
        got
    }

    #[test]
    fn micro_round_trip_is_exact() {
        let got = round_trip(Dims::MICRO);
        let w = witness(Dims::MICRO);
        let run = |x: &FwdWitness| run_b3_backward_on_fwd_witness(x, RunOpts::default()).map(|o| o.digest);
        assert_eq!(run(&got), run(&w), "B3 runs the same on the extract");
    }

    #[test]
    fn nano_8m_round_trip_is_exact() {
        round_trip(Dims::NANO);
    }

    /// The 0xB8 form: no pre-gain input. It equals `w` with them emptied,
    /// passes v2.6 and runs B3 to the same digest; v2.2 refuses it.
    fn v26_form(dims: Dims) -> (FwdWitness, FwdWitness) {
        let w = witness(dims);
        let e = encode(&w);
        let (mut hf, ms) = host(&w, &e);
        for hl in hf.layers.iter_mut() {
            (hl.x_pre_attn, hl.x_pre_mlp) = (None, None);
        }
        (hf.x_pre_fin, hf.nf) = (None, None);
        let got = fwd_witness_from_host(&hf, &ms, &w.leaf_fracs).unwrap();
        let mut want = w.clone();
        for lf in want.layers.iter_mut() {
            (lf.x_pre_attn, lf.x_pre_mlp) = (Vec::new(), Vec::new());
        }
        (want.x_pre_fin, want.nf, want.grids.nf) = (Vec::new(), Vec::new(), -14);
        assert_eq!(got, want, "the v2.6 form is the witness without pre-gain inputs");
        assert!(got.pre_gain_free());
        assert!(got.validate_for(RecipeVer::V2_6).is_ok());
        assert!(got.validate().is_err(), "v2.2 refuses a witness without pre-gain inputs");
        let mut no_fr = got.clone();
        no_fr.op_fracs.clear();
        assert!(no_fr.validate_for(RecipeVer::V2_6).is_err(), "a v2.6 form without op fracs is refused");
        (w, got)
    }

    #[test]
    fn micro_v26_form_runs_b3_to_the_same_digest() {
        let (w, got) = v26_form(Dims::MICRO);
        let run = |x: &FwdWitness, rc| run_b3_backward_on_fwd_witness(x, RunOpts { recipe: rc, ..RunOpts::default() }).map(|o| o.digest);
        let full = run(&w, RecipeVer::V2_6).unwrap();
        assert_eq!(run(&got, RecipeVer::V2_6).unwrap(), full, "v2.6 reads no pre-gain input");
        assert!(run(&got, RecipeVer::V2_2).is_err(), "v2.2 needs the pre-gain inputs");
    }

    #[test]
    fn nano_8m_v26_form_is_exact() {
        v26_form(Dims::NANO);
    }

    #[test]
    fn h_op_spread_past_24_bits_is_refused_by_name() {
        let w = witness(Dims::MICRO);
        let e = encode(&w);
        let fine: Vec<B> = e.mlp[1][3].iter().map(|&x| x * pow2::<B>(-30)).collect();
        let (mut hf, ms) = host(&w, &e);
        hf.layers[1].h_op = &fine;
        let err = fwd_witness_from_host(&hf, &ms, &w.leaf_fracs).expect_err("spread");
        assert!(err.contains("h_op (1 g.h for all layers, spread"), "{err}");
    }

    /// The refusal of 1 corrupted input, by name.
    fn refused(edit: impl FnOnce(&mut FwdWitness, &mut Enc, &mut Vec<i32>), what: &str) {
        let w = witness(Dims::MICRO);
        let (mut w2, mut e, mut leaf) = (w.clone(), encode(&w), w.leaf_fracs.clone());
        edit(&mut w2, &mut e, &mut leaf);
        let (hf, ms) = host(&w2, &e);
        let err = fwd_witness_from_host(&hf, &ms, &leaf).expect_err(what);
        assert!(err.contains(what), "{what}: {err}");
    }

    #[test]
    fn every_off_grid_input_is_refused_by_name() {
        refused(|_, e, _| e.x_pre[0][0][5] = fe(1, 15), "layer 0 x_pre_attn[5]");
        refused(|_, e, _| e.r[1][1][3] = B::from(0u64), "layer 1 mlp_r[3]");
        refused(|_, e, _| e.ops[0][0][2] = fe(273, 9), "layer 0 n1_op[2]");
        refused(|_, e, _| e.mlp[0][1][7] = fe(273, 9), "layer 0 silu[7]");
        refused(|_, e, _| e.exp[0][1][1] = fe(1, e.exp_frac[0] as i32), "a numerator above the diagonal");
        refused(|_, e, _| e.den[1][0][9] += fe(1, e.exp_frac[1] as i32), "layer 1 exp head 0 row 9");
        refused(|_, e, _| e.mlp[1][0][4] = B::from(0x1234_5678_9ABC_DEF1u64), "layer 1 up[4]");
        refused(|_, e, _| e.rope[0][0] = fe(1, 40), "rope");
        refused(|_, e, _| e.head[0][6] = B::from(0x1234_5678_9ABC_DEF1u64), "normed_final[6]");
        refused(|_, e, _| e.targets[0] ^= 1, "target 0");
        refused(|_, _, leaf| leaf[2] += 1, "layer 0 wv: leaf frac");
        refused(|w, _, _| w.op_fracs[1].up += 1, "layer 1: up frac");
        refused(|w, _, _| w.gamma_final[3] = 0x4000_0000, "final gain");
        refused(|w, _, _| w.layers[0].gamma_mlp[0] = 0, "layer 0 gamma_mlp");
    }

    #[test]
    fn ce_mirror_reads_the_table_at_the_row_max() {
        let tab = zkml_reduction::skel::tab_exp(CE_EXP_CFG).unwrap();
        let (s, v, frac) = (2usize, 8usize, 20u32);
        let mut z = vec![fe(3, 0); s * v];
        z[v + 2] = fe(1 << 30, frac as i32);
        let e = ce_exp_of_logits(&z, s, v, frac).unwrap();
        assert!(e[..v].iter().all(|&x| x == tab.t[0]), "equal logits read t[0]");
        assert_eq!(e[v + 2], tab.t[0]);
        assert!(e[v..].iter().enumerate().all(|(c, &x)| c == 2 || x == ce_exp_entry(&tab, (1u64 << 30) - (3u64 << frac), frac)));
        assert!(e.iter().all(|&x| x <= B3_CE_EXP_CFG.e_max()));
        assert!(ce_exp_of_logits(&[B::from(0x1234_5678_9ABC_DEF1u64)], 1, 1, frac).is_err(), "off-grid logit refused");
    }

    fn splitmix(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn or14_masters_unpack_to_b3_order() {
        let lay = Mr14Layout::nano().unwrap();
        let mut words = vec![0u32; OR14_DATA_END as usize];
        let mut st = [0i32; N_TRAINABLE];
        let mut rng = 7u64;
        for sl in &lay.slots {
            let at = (sl.or14[0] - OR14_W) as usize;
            let cells = &mut words[at..at + sl.len() as usize];
            if let Some(i) = sl.st_index {
                let e = 118 + (i as u32 % 6);
                cells.iter_mut().for_each(|c| *c = (e << 23) | (splitmix(&mut rng) as u32 & 0x807F_FFFF));
                st[i as usize] = weight_frac(cells).unwrap() - 9;
            } else {
                cells.fill(GAIN_WORD);
            }
        }
        for n in [N_PARAMS, OR14_REGION, OR14_DATA_END] {
            let (m, leaf) = masters_from_or14(&words[..n as usize], &st).unwrap();
            assert_eq!(leaf.len(), 7 * Dims::NANO.layers + 1);
            for (l, ws) in m.layers.iter().enumerate() {
                for k in 0..7 {
                    assert_eq!(weight_frac(ws[k]).unwrap(), leaf[7 * l + k], "layer {l} tensor {k}");
                }
                assert!(ws[7].iter().chain(ws[8]).all(|&x| x == GAIN_WORD));
            }
            assert_eq!(weight_frac(m.emb).unwrap(), leaf[7 * Dims::NANO.layers]);
            let wq0 = lay.slots.iter().find(|s| s.kind == TensorKind::Wq && s.layer == 0).unwrap();
            assert_eq!(m.layers[0][0], &words[wq0.or14[0] as usize..][..1 << 16]);
        }
        let mut bad_st = st;
        bad_st[30] += 1;
        let (m, leaf) = masters_from_or14(&words[..N_PARAMS as usize], &bad_st).unwrap();
        assert!(check_masters(&m, Dims::NANO, &leaf).is_err(), "a wrong s_T is refused");
        assert!(masters_from_or14(&words[..N_PARAMS as usize - 1], &st).is_err(), "a short buffer is refused");
    }

    #[cfg(feature = "test-support")]
    #[test]
    fn nano_or14_embedding_feeds_hn1_in_the_committed_weight_order() {
        use crate::tv::b3_gemm_gpu::{B3GemmMasks, CastOperand};
        use crate::tv::b3_hn1_bridge::Hn1Run;
        use zkml_reduction::fasr_next::field::embed_i128;
        use zkml_reduction::tv::b3_hn1_bridge::{Hn1Context, hn1_spec};
        use zkml_reduction::tv::bwd_e4m3_ref::WeightView;
        use zkml_reduction::tv::m1_bwd_chain::head_b3::head_b3_layout;
        use zkml_reduction::tv::recast_a11_ref::recast_fp32_bits;

        let Dims { s, d, v, .. } = Dims::NANO;
        // Read only the embedding cells from the pinned fixture when supplied.
        // Ordinary CPU runs still exercise a non-symmetric BF16 embedding.
        let checkpoint = std::env::var_os("ZKML_TEST_NANO_HN1_TEMPLATE")
            .map(|path| SecretVec::new(std::fs::read(path).expect("read pinned Nano model")));
        let raw = checkpoint.as_ref().map(|bytes| {
            assert_eq!(&bytes[..8], b"ZKLL3C\0\0");
            let body = 16 + u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let header: serde_json::Value = serde_json::from_slice(&bytes[16..body]).unwrap();
            let tensor = header["tensors"].as_array().unwrap().iter()
                .find(|t| t["name"] == "tok_emb").unwrap();
            let start = body + tensor["offset"].as_u64().unwrap() as usize;
            &bytes[start..start + 2 * v * d]
        });
        let token_word = |token: usize, channel: usize| {
            if let Some(raw) = raw {
                let at = 2 * (token * d + channel);
                u32::from(u16::from_le_bytes([raw[at], raw[at + 1]])) << 16
            } else {
                let m = ((channel * 41 + token * 17) % 127) as u32;
                let sign = ((channel + token / 7) % 2) as u32;
                (sign << 31) | (123 << 23) | (m << 16)
            }
        };
        let layout = Mr14Layout::nano().unwrap();
        let emb = layout.slots.iter().find(|s| s.kind == TensorKind::Embedding).unwrap();
        let start = (emb.or14[0] - OR14_W) as usize;
        let mut or14 = SecretVec::new(vec![0u32; N_PARAMS as usize]);
        for channel in 0..d {
            for token in 0..v {
                or14[start + channel * v + token] = token_word(token, channel);
            }
        }
        let mut s_t = [0; N_TRAINABLE];
        let emb_idx = emb.st_index.unwrap() as usize;
        s_t[emb_idx] = weight_frac(&or14[start..start + d * v]).unwrap() - 9;
        let (masters, leaf) = masters_from_or14(&or14, &s_t).unwrap();
        let b3_emb = or14_embedding_to_b3(masters.emb, d, v).unwrap();
        let view = WeightView::from_fp32_per_tensor(&b3_emb, v, d).unwrap();
        let b3_weight = SecretVec::new(view.scaled_t());
        let mr14_weight = SecretVec::new(masters.emb.iter().map(|&word| {
            B::from(recast_fp32_bits(word, s_t[emb_idx]).unwrap().field_canon)
        }).collect());
        let w_unemb_frac = leaf[7 * Dims::NANO.layers] as u32;

        let (spec, plan) = hn1_spec().unwrap();
        let tiles = v >> spec.tile_log;
        let terms = [(11, 32i128, 1i128), (907, -64, 2), (2017, 16, 4)];
        let mut m0 = SecretVec::new(vec![B::from(0u64); s * v]);
        let mut tmul = SecretVec::new(vec![B::from(0u64); s * tiles]);
        let mut output = SecretVec::new(vec![B::from(0u64); s * d]);
        for row in 0..s - 1 {
            for (token, value, mul) in terms {
                m0[row * v + token] = embed_i128(value);
                tmul[row * tiles + (token >> spec.tile_log)] = embed_i128(mul);
            }
            for channel in 0..d {
                let sum = terms.iter().map(|&(token, value, mul)| {
                    value * mul * i128::from(b3_weight[channel * v + token])
                }).sum();
                output[row * d + channel] = embed_i128(sum);
            }
        }
        let mut mask_counter = 0u64;
        let masks = B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), true, || {
            mask_counter += 1;
            B::from(mask_counter)
        }).unwrap();
        let run = Hn1Run::from_parts(
            CastOperand { codes: SecretVec::new(Vec::new()), m0, tmul }, output, masks,
        ).unwrap();
        let head = head_b3_layout(24, vec![1; s]).unwrap();
        let context = Hn1Context {
            step: [1; 32], br14: [2; 32], mr14: [3; 32],
            head_roots: [[4; 32], [5; 32]], w_unemb_frac,
        };
        assert!(run.prove(&head, &context, &mr14_weight).is_ok(), "HN1 closes on the exact committed embedding");
    }
}
