//! In-process `0xB8`/`0xB9` chain runner (author: Deepak Buddha).
//!
//! Runs one `--training-mode` step proof directly in memory with zero tmpfs
//! `.zkll` or secret seed exports, returning the archive, expectation, Stage
//! B.3 sections, canonical 57-entry `PubST` scales, and live GPU `MR14`/`BR14`
//! commitments bound to the caller's `&'s GpuSeed` for `open_end_multi_seed`.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::resident::model::faithful_inference::InferenceDims;
use crate::resident::model::sound::{
    declared_unemb_frac, layer_leaf_fracs_with, validate_declared_weight_fracs_57, LayerLeafFracs,
    WeightFracs,
};
use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
use crate::scale::{scaled_weight_field, WeightScales};
use crate::toy_model::{ToyLayer, ToyModel};
use crate::tv::adamw_gpu::{TensorSpec, NANO_D_MODEL, NANO_LAYERS, NANO_VOCAB};
use zkml_reduction::tv::f8_contract::{build_pub_st, N_SCALES};
use zkml_verifier::expectation::{LayerExpectation, ModelExpectation, ModelRegistration};
use zkml_verifier::fasr_next::{is_m1_chain_design, is_part_f};
use zkml_verifier::profile::Profile;
use zkml_verifier::sound_inference::{Dims, LayerRoots, MIN_PCS_QUERIES};
use zkml_verifier::statement_v13::{
    LayerDesign, StatementBlock13, StatementVersion, FIELD_GL3, GRID_OCP448, TIE_EVEN,
};
use zkml_verifier::statement_v14::{sb14_bytes_vd, MODE_7};

const NANO_SEQ: usize = 256;
const NANO_FF: usize = 1024;
const NANO_HEAD_DIM: usize = 64;
const NANO_Q_HEADS: usize = 4;
const NANO_KV_HEADS: usize = 1;

const _: () = assert!(NANO_LAYERS == 8 && NANO_D_MODEL == 256 && NANO_VOCAB == 4096);

/// Public statement metadata parsed from a manifest (zero secret weights).
#[derive(Clone, Debug)]
pub struct InProcManifest {
    pub tokenizer_sha256: [u8; 32],
    pub chat_template_sha256: [u8; 32],
    pub date_string: Vec<u8>,
    pub rope_theta: f64,
    pub rope_scaling: Llama3RopeScaling,
    pub rope_format: RopeTableFormat,
}

impl InProcManifest {
    /// Parse key=value manifest text in memory without touching disk.
    pub fn from_manifest_str(text: &str) -> Result<Self, String> {
        let mut kv = std::collections::HashMap::new();
        for (no, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!("manifest line {}: missing '='", no + 1));
            };
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
        let get = |k: &str| -> Result<&str, String> {
            kv.get(k)
                .map(String::as_str)
                .ok_or_else(|| format!("manifest missing key `{k}`"))
        };
        if let Some(g) = kv.get("fp8_grid") {
            if g.trim() != "ocp448" {
                return Err(format!("manifest fp8_grid={g:?}, expected `ocp448`"));
            }
        }
        let num = |k: &str| -> Result<f64, String> {
            get(k)?
                .parse::<f64>()
                .map_err(|_| format!("manifest key `{k}` is not a number"))
        };
        let rope_theta = num("rope_theta")?;
        let factor = num("rope_factor")?;
        let low_freq_factor = num("rope_low_freq_factor")?;
        let high_freq_factor = num("rope_high_freq_factor")?;
        let orig_f = num("rope_original_max_position")?;
        if !(orig_f.is_finite() && orig_f > 0.0) {
            return Err("manifest rope_original_max_position must be positive".into());
        }
        let rope_format = match kv.get("rope_grid").map(|s| s.trim()) {
            None | Some("") | Some("bf16") => RopeTableFormat::Bf16Cr,
            Some("fp8") => RopeTableFormat::Fp8Cr,
            Some(other) => {
                return Err(format!(
                    "manifest rope_grid={other:?}: expected bf16 or fp8"
                ))
            }
        };
        Ok(Self {
            tokenizer_sha256: parse_hex32("tokenizer_sha256", get("tokenizer_sha256")?)?,
            chat_template_sha256: parse_hex32(
                "chat_template_sha256",
                get("chat_template_sha256")?,
            )?,
            date_string: get("date_string")?.as_bytes().to_vec(),
            rope_theta,
            rope_scaling: Llama3RopeScaling {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position: orig_f as usize,
            },
            rope_format,
        })
    }

    /// Build the correctly rounded `RopeConfig` for `(n_s_vars, n_dim_vars)`.
    pub fn rope_config(&self, n_s_vars: usize, n_dim_vars: usize) -> Result<RopeConfig, String> {
        if !zkml_reduction::stmt_v13::rope_format_is_cr(self.rope_format) {
            return Err("in-process manifest requires a correctly rounded RoPE format".into());
        }
        let base = RopeConfig::llama(n_s_vars, n_dim_vars, 0);
        let cfg = RopeConfig {
            theta_base: self.rope_theta,
            llama3_scaling: Some(self.rope_scaling),
            table_format: self.rope_format,
            ..base
        };
        let spec = cfg.spec();
        if spec.cr_unproven > 0 {
            return Err(format!(
                "RoPE table has {} unproven CR entries",
                spec.cr_unproven
            ));
        }
        Ok(cfg)
    }
}

fn parse_hex32(key: &str, s: &str) -> Result<[u8; 32], String> {
    let b = s.trim().as_bytes();
    if b.len() != 64 {
        return Err(format!(
            "manifest `{key}` must be 64 hex chars (got {})",
            b.len()
        ));
    }
    let hex = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("manifest `{key}` has non-hex byte {c:#04x}")),
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (hex(b[2 * i])? << 4) | hex(b[2 * i + 1])?;
    }
    Ok(out)
}

/// Build `StatementBlock13` in memory with zeroed `weights_sha256` (v4).
pub fn build_sb13_block(
    manifest: &InProcManifest,
    rope: &RopeConfig,
    silu: &[B],
) -> Result<StatementBlock13, String> {
    let s = rope
        .llama3_scaling
        .ok_or_else(|| "SB13 requires Llama 3.2 RoPE scaling".to_string())?;
    let spec = rope.spec();
    if spec.cr_unproven > 0 {
        return Err(format!(
            "RoPE table has {} unproven CR entries",
            spec.cr_unproven
        ));
    }
    let block = StatementBlock13 {
        fp8_grid: GRID_OCP448,
        fp8_tie: TIE_EVEN,
        rope_theta: rope.theta_base,
        llama3: Some((
            s.factor,
            s.low_freq_factor,
            s.high_freq_factor,
            s.original_max_position as u32,
        )),
        // Row 6 is zeroed under private-weights at statement version 4.
        weights_sha256: [0u8; 32],
        tokenizer_sha256: manifest.tokenizer_sha256,
        chat_template_sha256: manifest.chat_template_sha256,
        date_string: manifest.date_string.clone(),
        rope_table_digest: zkml_reduction::stmt_v13::rope_digest(&spec),
        silu_table_digest: zkml_reduction::stmt_v13::silu_digest(silu),
    };
    if !block.shape_ok() {
        return Err("SB13 fails registry screen (date_string must be ASCII, <= 64 B)".into());
    }
    Ok(block)
}

/// Zero every secret host buffer of `m` (weights, embedding table, `x0`).
pub fn scrub_model(m: &mut ToyModel) {
    use zkml_reduction::wipe::scrub_vec;
    scrub_vec(&mut m.w_embed);
    scrub_vec(&mut m.x0);
    scrub_vec(&mut m.w_unemb);
    for l in &mut m.layers {
        for h in l.wqs.iter_mut().chain(l.wos.iter_mut()).chain(l.wks.iter_mut()).chain(l.wvs.iter_mut()) {
            scrub_vec(h);
        }
        scrub_vec(&mut l.wgate);
        scrub_vec(&mut l.wup);
        scrub_vec(&mut l.wdown);
    }
}

/// A `ToyModel` of secret weights whose host buffers are zeroed when it
/// drops, also on an early return or a panic unwind (R-SC3).
pub struct SecretModel(ToyModel);

impl std::ops::Deref for SecretModel {
    type Target = ToyModel;
    fn deref(&self) -> &ToyModel {
        &self.0
    }
}

impl std::ops::DerefMut for SecretModel {
    fn deref_mut(&mut self) -> &mut ToyModel {
        &mut self.0
    }
}

impl Drop for SecretModel {
    fn drop(&mut self) {
        scrub_model(&mut self.0);
    }
}

/// Build a Llama Nano 8M model directly in memory from A11 `codes`,
/// per-tensor `s_t` scales, `specs` (`nano_model_specs(8)` order), and step
/// `tokens`, with zero tmpfs `.zkll` serialization. Returns `(model, s_unemb)`.
/// Every host copy made here is zeroed when it drops; `codes` is the caller's.
/// Sets the process fp8 grid to OCP 448 unless it already reads OCP 448.
pub fn build_nano_model(
    codes: &[u8],
    s_t: &[i32],
    specs: &[TensorSpec],
    tokens: &[u32],
    manifest: &InProcManifest,
) -> Result<(SecretModel, i32), String> {
    use zkml_reduction::wipe::SecretVec;
    // Codes and the SiLU table decode on the manifest's grid, so set it first.
    if crate::fp8::grid() != crate::fp8::Fp8Grid::Ocp448 {
        crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448).map_err(str::to_string)?;
    }
    if tokens.len() != NANO_SEQ {
        return Err(format!("expected {NANO_SEQ} tokens, got {}", tokens.len()));
    }
    if s_t.len() != specs.len() {
        return Err(format!(
            "s_t len {} != specs len {}",
            s_t.len(),
            specs.len()
        ));
    }
    if tokens.iter().any(|&t| (t as usize) >= NANO_VOCAB) {
        return Err(format!("token id out of vocab range 0..{NANO_VOCAB}"));
    }
    let mut offs = std::collections::HashMap::with_capacity(specs.len());
    let mut cur = 0usize;
    for (idx, sp) in specs.iter().enumerate() {
        offs.insert(sp.name.as_str(), (idx, cur, sp.len));
        cur += sp.len;
    }
    if codes.len() < cur {
        return Err(format!("codes len {} < total spec len {cur}", codes.len()));
    }
    let dims = InferenceDims {
        n_layers: NANO_LAYERS,
        n_s_vars: NANO_SEQ.trailing_zeros() as usize,
        n_model_vars: NANO_D_MODEL.trailing_zeros() as usize,
        n_ff_vars: NANO_FF.trailing_zeros() as usize,
        n_dim_vars: NANO_HEAD_DIM.trailing_zeros() as usize,
        n_q_heads: NANO_Q_HEADS,
        n_kv_heads: NANO_KV_HEADS,
        n_vocab_vars: NANO_VOCAB.trailing_zeros() as usize,
    };
    let rope = manifest.rope_config(dims.n_s_vars, dims.n_dim_vars)?;
    let silu = crate::resident::mlp::sound::silu_public_table::<Fp8>();
    let token_ids: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
    // Filled in place: an early return scrubs what is filled so far.
    let mut sm = SecretModel(ToyModel {
        dims,
        rope,
        token_ids,
        w_embed: Vec::new(),
        x0: Vec::new(),
        x0_frac: 0,
        layers: Vec::with_capacity(NANO_LAYERS),
        w_unemb: Vec::new(),
        silu,
    });

    // Refusals name the public tensor only, never a position or a code.
    let slice_fp8 = |name: &str, want: usize| -> Result<(SecretVec<Fp8>, i32), String> {
        let &(idx, off, len) = offs
            .get(name)
            .ok_or_else(|| format!("missing tensor spec `{name}`"))?;
        if len != want {
            return Err(format!("tensor `{name}` len {len} != expected {want}"));
        }
        let raw = &codes[off..off + len];
        if raw.iter().any(|&b| (b & 0x7F) == 0x7F) {
            return Err(format!("OCP E4M3 NaN code in tensor `{name}`"));
        }
        let mut out = SecretVec::with_capacity(len);
        for &b in raw {
            out.push(crate::stark::weights::fp8_byte(b));
        }
        Ok((out, s_t[idx]))
    };

    let (unemb_fp8, s_unemb) = slice_fp8("embedding", NANO_D_MODEL * NANO_VOCAB)?;
    let (_, emb_off, _) = offs["embedding"];
    let scale_pow = 2f64.powi(-s_unemb);
    let mut tok_emb = SecretVec::new(vec![Bf16::ZERO; NANO_VOCAB * NANO_D_MODEL]);
    for v in 0..NANO_VOCAB {
        for k in 0..NANO_D_MODEL {
            let c = codes[emb_off + k * NANO_VOCAB + v];
            let f = (crate::stark::weights::fp8_byte(c).dequantize() * scale_pow) as f32;
            let bits = f.to_bits();
            if bits & 0xFFFF != 0 {
                return Err("tied embedding is not BF16-exact at its declared scale".into());
            }
            let u = (bits >> 16) as u16;
            // No BF16 flush: MR14 must hold the A11 values opt19 commits.
            tok_emb[v * NANO_D_MODEL + k] = Bf16 {
                sign: (u >> 15) & 1 == 1,
                exp: ((u >> 7) & 0xFF) as u8,
                mantissa: (u & 0x7F) as u8,
            };
        }
    }

    sm.w_embed = vec![B::from(0u64); NANO_D_MODEL * NANO_VOCAB];
    for k in 0..NANO_D_MODEL {
        for v in 0..NANO_VOCAB {
            sm.w_embed[k * NANO_VOCAB + v] = tok_emb[v * NANO_D_MODEL + k].to_field::<B>();
        }
    }
    let mut emb = SecretVec::with_capacity(NANO_SEQ * NANO_D_MODEL);
    for &t in tokens {
        for &e in &tok_emb[t as usize * NANO_D_MODEL..(t as usize + 1) * NANO_D_MODEL] {
            emb.push(e);
        }
    }
    sm.x0_frac = crate::scale::quantized_frac(&emb).get();
    drop(emb);
    drop(tok_emb);
    let mut x0 = Vec::with_capacity(NANO_SEQ * NANO_D_MODEL);
    for &tid in tokens {
        for k in 0..NANO_D_MODEL {
            x0.push(sm.w_embed[k * NANO_VOCAB + tid as usize]);
        }
    }
    sm.x0 = x0;
    sm.w_unemb = scaled_weight_field(&unemb_fp8, s_unemb);
    drop(unemb_fp8);

    let head_len = NANO_D_MODEL * NANO_HEAD_DIM;
    let mlp_len = NANO_D_MODEL * NANO_FF;
    let split_heads = |all: &SecretVec<Fp8>, n: usize| -> Vec<Vec<Fp8>> {
        all.chunks_exact(head_len).take(n).map(|c| c.to_vec()).collect()
    };
    for l in 0..NANO_LAYERS {
        let (wq_all, s_wq) = slice_fp8(&format!("wq_{l}"), NANO_Q_HEADS * head_len)?;
        let (wo_all, s_wo) = slice_fp8(&format!("wo_{l}"), NANO_Q_HEADS * head_len)?;
        let (wk_all, s_wk) = slice_fp8(&format!("wk_{l}"), NANO_KV_HEADS * head_len)?;
        let (wv_all, s_wv) = slice_fp8(&format!("wv_{l}"), NANO_KV_HEADS * head_len)?;
        let (wgate, s_gate) = slice_fp8(&format!("gate_{l}"), mlp_len)?;
        let (wup, s_up) = slice_fp8(&format!("up_{l}"), mlp_len)?;
        let (wdown, s_down) = slice_fp8(&format!("down_{l}"), mlp_len)?;
        sm.layers.push(ToyLayer {
            wqs: split_heads(&wq_all, NANO_Q_HEADS),
            wos: split_heads(&wo_all, NANO_Q_HEADS),
            wks: split_heads(&wk_all, NANO_KV_HEADS),
            wvs: split_heads(&wv_all, NANO_KV_HEADS),
            wgate: wgate.into_inner(),
            wup: wup.into_inner(),
            wdown: wdown.into_inner(),
            scales: WeightScales {
                wq: s_wq,
                wk: s_wk,
                wv: s_wv,
                wo: s_wo,
                gate: s_gate,
                up: s_up,
                down: s_down,
            },
        });
    }
    Ok((sm, s_unemb))
}

#[cfg(test)]
thread_local! {
    static SKIP_PUB_ST_SELF_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn skip_pub_st_self_check() -> bool {
    #[cfg(test)]
    return SKIP_PUB_ST_SELF_CHECK.with(|c| c.get());
    #[cfg(not(test))]
    false
}

/// Prover self-check (not a verifier tie; that waits on in-proof A17): under
/// `0xB9` the leaf fracs are `9 + s` of the input A17 `a17_s_t` and the
/// `PubST` derived from them equals `a17_s_t`, 57 of 57. Returns the entries
/// checked (0 under `0xB8`, whose `PubST` alignment is an open condition).
pub fn pub_st_self_check(
    leaves: &[LayerLeafFracs],
    w_unemb_frac: u32,
    pub_st: &[i32; N_SCALES],
    a17_s_t: &[i32; N_SCALES],
    policy: WeightFracs,
) -> Result<usize, String> {
    if !policy.is_declared() || skip_pub_st_self_check() {
        return Ok(0);
    }
    validate_declared_weight_fracs_57(leaves, w_unemb_frac, a17_s_t, policy)
        .map_err(|_| "PubST self-check: a leaf frac is not 9 + its A17 s_t".to_string())?;
    if pub_st != a17_s_t {
        return Err("PubST self-check: the PubST from the leaves differs from the A17 s_t".into());
    }
    Ok(N_SCALES)
}

/// Build serialized `--training-mode` `ModelExpectation` bytes and canonical
/// 57-entry `PubST` scales in memory (zero tmpfs `.zkreg` / `.zkexp` files).
/// `a17_s_t` is the input A17 table in `Mr14Layout::nano()` trainable order.
#[allow(clippy::too_many_arguments)]
pub fn build_inproc_expect(
    model: &ToyModel,
    leaves: &[LayerLeafFracs],
    w_unemb_frac: u32,
    a17_s_t: &[i32; N_SCALES],
    sb13_block: StatementBlock13,
    stmt_version: u8,
    design_byte: u8,
    n_g: u16,
) -> Result<(Vec<u8>, [i32; N_SCALES]), String> {
    if !is_part_f(stmt_version) {
        return Err(format!(
            "in-process expect requires 0xF4 or 0xF5, got {stmt_version:#04x}"
        ));
    }
    if !is_m1_chain_design(design_byte) {
        return Err(format!(
            "in-process expect requires 0xB8 or 0xB9, got {design_byte:#04x}"
        ));
    }
    if leaves.len() != model.dims.n_layers {
        return Err(format!(
            "leaves len {} != n_layers {}",
            leaves.len(),
            model.dims.n_layers
        ));
    }
    let vf_leaves: Vec<_> = leaves
        .iter()
        .map(crate::verifier_boundary::leaves_out)
        .collect();
    let pub_st = build_pub_st(&vf_leaves, w_unemb_frac).map_err(|r| r.line())?;
    let policy = WeightFracs::from_design_byte(design_byte);
    pub_st_self_check(leaves, w_unemb_frac, &pub_st.scales, a17_s_t, policy)?;

    let zero = [0u8; 32];
    let d = model.dims;
    let reg = ModelRegistration {
        dims: Dims {
            n_s_vars: d.n_s_vars,
            n_model_vars: d.n_model_vars,
            n_ff_vars: d.n_ff_vars,
            n_dim_vars: d.n_dim_vars,
            n_q_heads: d.n_q_heads,
            n_kv_heads: d.n_kv_heads,
            n_vocab_vars: d.n_vocab_vars,
        },
        rope: crate::verifier_boundary::rope_statement(&model.rope),
        x0_frac: model.x0_frac,
        w_unemb_root: zero,
        w_unemb_frac,
        w_embed_root: zero,
        layers: vf_leaves
            .into_iter()
            .map(|vf| LayerExpectation {
                roots: LayerRoots {
                    wq: vec![zero],
                    wo: vec![zero],
                    wk: vec![zero],
                    wv: vec![zero],
                    gate: zero,
                    up: zero,
                    down: zero,
                },
                leaves: vf,
            })
            .collect(),
    };
    let token_ids: Vec<u32> = model.token_ids.iter().map(|&id| id as u32).collect();
    let mut e: ModelExpectation = reg.expectation(
        zkml_verifier::wire::SOUNDNESS_EPOCH,
        MIN_PCS_QUERIES,
        Profile::PrivateWeights,
        Some(token_ids),
        d.s() as u32,
        // `--training-mode`: empty response, zero argmax reveal.
        Vec::new(),
        Vec::new(),
    );
    e.stmt = Some(StatementVersion {
        stmt_version,
        field_id: FIELD_GL3,
        sb13: Some(sb13_block),
        n_g: Some(n_g),
    });
    e.design = Some(LayerDesign(design_byte));
    e.v4 = Some(crate::expect_v14::pins_opts(
        model,
        1,
        MODE_7,
        zkml_reduction::fasr_next::c2p_verify::v4::PeOpts::M1_BWD_CHAIN,
    )?);
    Ok((e.to_bytes(), pub_st.scales))
}

/// Parameters for one in-process `0xB8`/`0xB9` step proof.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub struct B8InProcInput<'a> {
    /// From [`build_nano_model`]; scrubbed when the proof is done.
    pub model: SecretModel,
    /// Per-tensor export scale for `w_unemb` (`9 + s_unemb` under `0xB9`).
    pub s_unemb: i32,
    /// The input A17 `s_t`, 57 entries in `Mr14Layout::nano()` trainable order.
    pub a17_s_t: [i32; N_SCALES],
    pub manifest: &'a InProcManifest,
    /// Statement version byte (`0xF4` or `0xF5`).
    pub stmt_version: u8,
    /// Layer design byte (`0xB8` tightened or `0xB9` declared `9 + s_T`).
    pub design_byte: u8,
    /// Row-scale precision bits (`6` for Llama Nano 8M).
    pub r_frac: u32,
    /// Layers per deferred group (`SB14` row 13; must match `n_g_from_env()`).
    pub n_g: u16,
    /// Produce the Stage B.3 head backward section (`head`).
    pub head_b3: bool,
    /// Produce the Stage B.3 8-layer backward section (`layers`).
    pub layers_b3: bool,
}

/// In-process `0xB8`/`0xB9` outputs with live shared `MR14`/`BR14` handles.
///
/// `mr14` and `br14` were committed under the caller's `seed_end` and borrow
/// it, so `opt19` can open the same commitments in its `O_end` (1 seed per
/// opening) with no secret seed export. Each handle is opened once here and
/// capped at 2 openings in all ([`GpuCommitment::opens`]).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub struct B8InProc<'s> {
    pub archive: Vec<u8>,
    pub expect: Vec<u8>,
    pub head: Vec<u8>,
    pub layers: Vec<u8>,
    pub wgrads: Option<zkml_reduction::tv::b3_wgrad_wire::B3WgradPayload>,
    pub gradient_bridge: Option<zkml_reduction::tv::b3_gradient_bridge::GradientBridgePayload>,
    pub mr14_root: [u8; 32],
    pub br14_root: [u8; 32],
    pub mr14: crate::c2p_gpu::GpuCommitment<'s>,
    pub br14: crate::c2p_gpu::GpuCommitment<'s>,
    pub scales: [i32; N_SCALES],
    pub w_unemb_frac: u32,
}

/// The prover's field weights, zeroed if they drop before the prover takes them.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
struct FieldW(Vec<crate::resident::model::sound::LayerFieldWeights>);

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
impl Drop for FieldW {
    fn drop(&mut self) {
        crate::tv::bwd_engine::scrub_field_weights(&mut self.0);
    }
}

/// Run one in-process `--training-mode` `0xB8`/`0xB9` forward + backward chain
/// proof with zero tmpfs secret writes. The proof-end (`MR14`, `BR14`, mask 7)
/// is committed and opened under `seed_end`; the layers use the attempt seed.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub fn prove_inproc<'s>(
    input: B8InProcInput<'_>,
    seed_end: &'s crate::c2p_gpu::GpuSeed,
) -> Result<B8InProc<'s>, String> {
    use crate::hash_pcs::LigeroPcs;
    use crate::resident::model::selfcheck::SelfCheckMode;
    use crate::resident::model::sound::{
        hiding_from_env, prove_model_sound_batch_spill_sv_ex, test_seed_private_refusal, SeqInput,
    };
    use crate::skel::v4::{end, route, EndLayout, EndMode};
    use zkml_reduction::skel::Stages;
    use zkml_reduction::wipe::SecretVec;
    use zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL;

    if !is_part_f(input.stmt_version) {
        return Err(format!(
            "prove_inproc requires 0xF4 or 0xF5, got {:#04x}",
            input.stmt_version
        ));
    }
    if !is_m1_chain_design(input.design_byte) {
        return Err(format!(
            "prove_inproc requires 0xB8 or 0xB9, got {:#04x}",
            input.design_byte
        ));
    }
    let env_ng = crate::stmt_v13::n_g_from_env();
    if input.n_g != env_ng {
        return Err(format!(
            "prove_inproc n_g={} disagrees with n_g_from_env={env_ng}",
            input.n_g
        ));
    }

    // Configure process-wide OCP448 grid, private-weights profile, and SB14.
    crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448).map_err(str::to_string)?;
    zkml_reduction::privacy_profile::adopt(Profile::PrivateWeights)?;
    if let Some(msg) = test_seed_private_refusal() {
        return Err(msg.to_string());
    }

    let mut m = input.model;
    let dims = m.dims;
    let s = dims.s();
    let sb13_block = build_sb13_block(input.manifest, &m.rope, &m.silu)?;
    let sb14 = sb14_bytes_vd(
        &sb13_block,
        input.n_g,
        input.stmt_version,
        input.design_byte,
    );

    let stages = Stages {
        cast: false,
        requant: false,
        exp: false,
        full: true,
        c2p: true,
        bwd: true,
        chain: true,
        declared: zkml_verifier::fasr_next::is_declared_weight_fracs_design(input.design_byte),
    };
    zkml_reduction::skel::adopt(stages, input.stmt_version, Some(sb14.clone()))?;
    if !zkml_reduction::skel::private_v4() {
        return Err("prove_inproc: the M1 chain runs in the private-weights profile only".into());
    }

    let policy = WeightFracs::from_design_byte(input.design_byte);
    let w_unemb_override = if policy.is_declared() {
        Some(declared_unemb_frac(input.s_unemb)?)
    } else {
        None
    };

    let hiding = hiding_from_env();
    if !hiding.weights() {
        return Err("prove_inproc: the hiding policy does not hide the weights".into());
    }
    let pcs = LigeroPcs::shipped();
    crate::gpu1to1::residency::setup_for_proof(&crate::gpu1to1::residency::ProofShape {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_ff_vars: dims.n_ff_vars,
        n_dim_vars: dims.n_dim_vars,
        n_q_heads: dims.n_q_heads,
        n_vocab_vars: dims.n_vocab_vars,
        queries: pcs.queries,
        hiding: hiding != zkml_verifier::sound_inference::HidingPolicy::OPEN,
    })?;

    let r = vec![B::from(1u64); s];
    let seed_rows = vec![r.clone(); dims.n_layers];
    let w_unemb_frac = match w_unemb_override {
        Some(f) => f,
        None => crate::scale::leaf_frac(&m.w_unemb)
            .ok_or_else(|| "w_unemb is not a bounded dyadic leaf".to_string())?
            .get(),
    };
    let leaves: Vec<LayerLeafFracs> = m
        .layer_weights(&seed_rows, &seed_rows)
        .iter()
        .map(|lw| layer_leaf_fracs_with(lw, policy))
        .collect();
    let (expect, scales) = build_inproc_expect(
        &m,
        &leaves,
        w_unemb_frac,
        &input.a17_s_t,
        sb13_block,
        input.stmt_version,
        input.design_byte,
        input.n_g,
    )?;

    // Moved, not cloned: the prover takes them by value.
    let field_w = FieldW(m.field_weights());
    let w_embed_f = SecretVec::new(std::mem::take(&mut m.w_embed));
    let w_unemb_f = SecretVec::new(std::mem::take(&mut m.w_unemb));
    let weights = m.layer_weights(&seed_rows, &seed_rows);
    let silu_tbls: Vec<&[B]> = vec![&m.silu[..]; dims.n_layers];

    // Guard training-mode and B.3 toggles so they always reset on exit/unwind.
    struct ModeGuard;
    impl Drop for ModeGuard {
        fn drop(&mut self) {
            zkml_reduction::resident::head::sound::set_training_no_argmax(false);
            crate::tv::head_bwd_gpu::set_enabled(false);
            crate::tv::b3_layers_gpu::set_enabled(false);
            crate::tv::bwd_engine::enable_nano_wgrads(false);
        }
    }
    zkml_reduction::resident::head::sound::set_training_no_argmax(true);
    crate::tv::head_bwd_gpu::set_enabled(input.head_b3);
    crate::tv::b3_layers_gpu::set_enabled(input.layers_b3);
    let bind_wgrads = input.head_b3 && input.layers_b3;
    crate::tv::bwd_engine::enable_nano_wgrads(bind_wgrads);
    let _mode_guard = ModeGuard;

    crate::skel::attempt::new_attempt();
    // Wipes the attempt seed on every exit path (L6); `o_end` wipes it first.
    let _attempt_guard = crate::skel::attempt::Guard;
    let seq = SeqInput {
        x0: &m.x0,
        weights: &weights,
        final_rf: &r,
        attn_r: &seed_rows,
        mlp_rf: &seed_rows,
        ids: &m.token_ids,
        prompt_len: s,
        row_scale_bits: Some(input.r_frac),
        eos_ids: &[],
        generate: None,
    };

    end::with_shared_end_seed(seed_end, |scope| {
        // The version-4 begin sequence of the CLI, with MR14/BR14 under seed_end.
        let lay = EndLayout::pe_dims_registered_ex(&dims, true, true, true)?;
        lay.check_pd_dims(crate::skel::v4::pd_dims(&dims))?;
        route::begin(lay.clone(), EndMode::Private);
        let sd = zkml_reduction::skel::msc_prove::SchedDims {
            layers: dims.n_layers as u32,
            n_q_heads: dims.n_q_heads as u32,
            n_kv_heads: dims.n_kv_heads as u32,
            nm: dims.n_model_vars as u32,
            nd: dims.n_dim_vars as u32,
            nf: dims.n_ff_vars as u32,
            nvocab: dims.n_vocab_vars as u32,
        };
        crate::skel::msc_route::begin_dims_m1_chain(&sd, lay.msc_base())?;
        let mut model_slots = end::model_slot_data(&lay, &w_embed_f, &w_unemb_f, &field_w.0)?;
        let bnd = match end::boundary_slot_data_open(&lay, &m.x0) {
            Ok(b) => b,
            Err(e) => {
                for (_, c) in &mut model_slots {
                    zkml_reduction::wipe::scrub_vec(c);
                }
                return Err(e);
            }
        };
        end::begin_shared(lay, EndMode::Private, sb14.clone(), hiding.0, model_slots, bnd)?;

        let mut field_w = field_w;
        let lazy = crate::gpu_pipeline::lazy_mirror_enabled();
        let ckpt = zkml_reduction::runtime::flag("ZKML_CKPT");
        let (mut outs, committed) = prove_model_sound_batch_spill_sv_ex(
            &pcs,
            &[seq],
            m.x0_frac,
            std::mem::take(&mut field_w.0),
            w_embed_f.into_inner(),
            w_unemb_f.into_inner(),
            &m.rope,
            dims,
            SOUND_INFERENCE_LABEL,
            lazy,
            ckpt,
            None,
            hiding,
            Some(&sb14),
            Some(SelfCheckMode::SkippedOop),
            w_unemb_override,
        );
        let mut out = outs
            .pop()
            .ok_or_else(|| "prove_inproc: empty outcome".to_string())?;
        out.committed = committed;
        if out.w_unemb_frac != w_unemb_frac {
            return Err("prove_inproc: the outcome w_unemb_frac differs from the declared one".into());
        }

        let mut stmt = crate::verifier_boundary::statement_of(
            &pcs,
            SOUND_INFERENCE_LABEL,
            &out.x0_c,
            m.x0_frac,
            &out.w_unemb_c,
            out.w_unemb_frac,
            &out.w_embed_c,
            (!out.private_prompt).then_some(&m.token_ids[..]),
            &out.out,
            out.hide_activations,
            &out.committed,
            &out.views,
            &silu_tbls,
            &leaves,
            out.adims,
            out.ldims,
            out.hdims,
            out.logits_value,
            &m.rope,
        );
        // Version 4 carries no port Ligero roots; zero them to match expect.
        let z = [0u8; 32];
        stmt.x0_root = z;
        stmt.w_unemb_root = z;
        stmt.w_embed_root = z;
        for l in &mut stmt.layers {
            for r in l
                .roots
                .wq
                .iter_mut()
                .chain(&mut l.roots.wo)
                .chain(&mut l.roots.wk)
                .chain(&mut l.roots.wv)
            {
                *r = z;
            }
            l.roots.gate = z;
            l.roots.up = z;
            l.roots.down = z;
        }
        if let Err(r) = zkml_reduction::skel::v4v::refuse_v4_silu_fields(&stmt) {
            return Err(r.line());
        }

        let mut archive = if let Some(sp) = out.layer_spill.as_ref() {
            let sb = stmt.to_bytes();
            let plen = zkml_reduction::proof_wire::proof_len_spilled(&out.proof, Some(sp));
            let mut buf = Vec::with_capacity(sb.len() + plen + 32);
            buf.extend_from_slice(zkml_verifier::wire::MAGIC);
            zkml_verifier::wire::put_u32(&mut buf, zkml_verifier::wire::VERSION);
            zkml_verifier::wire::put_bytes(&mut buf, &sb);
            zkml_verifier::wire::put_len(&mut buf, plen);
            zkml_reduction::proof_wire::for_each_proof_part_spilled(
                &out.proof,
                Some(sp),
                &mut |part| buf.extend_from_slice(part),
            )
            .map_err(|e| format!("serialize spilled proof: {e}"))?;
            buf
        } else {
            zkml_reduction::proof_wire::to_file_bytes(&stmt, &out.proof)
        };
        let (end_mr, end_br, _) =
            end::out_parts().ok_or_else(|| "prove_inproc: O_end did not run".to_string())?;
        let skel_sec = crate::skel::full::take_section_bytes()
            .ok_or_else(|| "prove_inproc: missing skel full section bytes".to_string())?;
        let has = |root: &[u8; 32]| skel_sec.windows(32).any(|w| w == root);
        if !has(&end_mr) || !has(&end_br) {
            return Err("prove_inproc: the proof-end roots are not in the section bytes".into());
        }
        archive.extend_from_slice(&skel_sec);

        let head = if input.head_b3 {
            crate::tv::head_bwd_gpu::take_section()
                .ok_or_else(|| "prove_inproc: head_b3 enabled but section missing".to_string())?
        } else {
            Vec::new()
        };
        let layers = if input.layers_b3 {
            crate::tv::b3_layers_gpu::take_section()
                .ok_or_else(|| "prove_inproc: layers_b3 enabled but section missing".to_string())?
        } else {
            Vec::new()
        };
        let (wgrads, gradient_bridge) = crate::tv::bwd_engine::take_nano_wgrad_wire().unzip();
        if wgrads.is_some() != bind_wgrads {
            return Err("prove_inproc: incorrect Nano wgrad proof coverage".into());
        }

        let retained = scope.take_retained()?;
        if retained.mr14_root != end_mr || retained.br14_root != end_br {
            return Err("prove_inproc: a retained root differs from the proof-end record".into());
        }
        if !retained.mr14.committed_under(seed_end) || !retained.br14.committed_under(seed_end) {
            return Err("prove_inproc: a retained handle is not under seed_end".into());
        }
        Ok(B8InProc {
            archive,
            expect,
            head,
            layers,
            wgrads,
            gradient_bridge,
            mr14_root: retained.mr14_root,
            br14_root: retained.br14_root,
            mr14: retained.mr14,
            br14: retained.br14,
            scales,
            w_unemb_frac,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::adamw_gpu::nano_model_specs;
    use zkml_verifier::fasr_next::{
        weight_fracs_from_sb14, DESIGN_M1_CHAIN_DECLARED, STMT_DEV_C1B,
    };
    use zkml_verifier::statement_v14::DESIGN_M1_CHAIN;

    const TEST_MANIFEST: &str = "\
fp8_grid=ocp448
tokenizer_sha256=1111111111111111111111111111111111111111111111111111111111111111
chat_template_sha256=2222222222222222222222222222222222222222222222222222222222222222
date_string=2026-12-02
rope_theta=500000.0
rope_factor=32.0
rope_low_freq_factor=1.0
rope_high_freq_factor=4.0
rope_original_max_position=8192
";

    #[test]
    fn manifest_parse_and_sb14_roundtrip() {
        let mf = InProcManifest::from_manifest_str(TEST_MANIFEST).expect("parse manifest");
        assert_eq!(mf.tokenizer_sha256, [0x11; 32]);
        assert_eq!(mf.chat_template_sha256, [0x22; 32]);
        assert_eq!(mf.date_string, b"2026-12-02");
        let rope = mf.rope_config(8, 6).expect("rope cfg");
        let silu = crate::resident::mlp::sound::silu_public_table::<Fp8>();
        let sb13 = build_sb13_block(&mf, &rope, &silu).expect("sb13");
        assert_eq!(sb13.weights_sha256, [0u8; 32]);

        let sb14_b8 = sb14_bytes_vd(&sb13, 1, STMT_DEV_C1B, DESIGN_M1_CHAIN);
        let sb14_b9 = sb14_bytes_vd(&sb13, 1, STMT_DEV_C1B, DESIGN_M1_CHAIN_DECLARED);
        assert_eq!(
            weight_fracs_from_sb14(Some(&sb14_b8)),
            WeightFracs::Tightened
        );
        assert_eq!(
            weight_fracs_from_sb14(Some(&sb14_b9)),
            WeightFracs::Declared
        );
    }

    #[test]
    fn nano_inproc_all_even_codes_declared_pub_st_equals_a17_57_of_57() {
        let _grid = crate::fp8::Fp8GridOverride::set(crate::fp8::Fp8Grid::Ocp448);
        let mf = InProcManifest::from_manifest_str(TEST_MANIFEST).expect("parse manifest");
        let specs = nano_model_specs(NANO_LAYERS);
        let total: usize = specs.iter().map(|s| s.len).sum();
        // All-even OCP E4M3 code 0x38 = +1.0 (tz = 9 > 0).
        let codes = vec![0x38u8; total];
        let mut s_t = vec![0i32; specs.len()];
        for (i, sp) in specs.iter().enumerate() {
            if sp.decay {
                // Distinct valid scales across all 57 trainable tensors.
                s_t[i] = ((i as i32) % 15) - 3;
            }
        }
        let tokens: Vec<u32> = (0..NANO_SEQ as u32)
            .map(|i| (i * 7 + 3) % NANO_VOCAB as u32)
            .collect();

        let (m, s_unemb) =
            build_nano_model(&codes, &s_t, &specs, &tokens, &mf).expect("build model");
        let r = vec![B::from(1u64); NANO_SEQ];
        let seed_rows = vec![r; NANO_LAYERS];
        let weights = m.layer_weights(&seed_rows, &seed_rows);

        let tight: Vec<_> = weights
            .iter()
            .map(|lw| layer_leaf_fracs_with(lw, WeightFracs::Tightened))
            .collect();
        let decl: Vec<_> = weights
            .iter()
            .map(|lw| layer_leaf_fracs_with(lw, WeightFracs::Declared))
            .collect();
        let uf_decl = declared_unemb_frac(s_unemb).expect("declared s_unemb");

        // Positive control: tightened fracs drift by tz = 9; declared stay exact 9 + s.
        assert!(tight[0].wq[0] < decl[0].wq[0]);
        assert!(tight[0].gate < decl[0].gate);

        // The input A17 table in canonical trainable order.
        let a17_57: Vec<i32> = specs
            .iter()
            .enumerate()
            .filter(|(_, sp)| sp.decay)
            .map(|(i, _)| s_t[i])
            .collect();
        let a17: [i32; N_SCALES] = a17_57.clone().try_into().expect("57 trainable scales");
        let expect_with = |a: &[i32; N_SCALES]| {
            let sb13 = build_sb13_block(&mf, &m.rope, &m.silu).expect("sb13");
            build_inproc_expect(&m, &decl, uf_decl, a, sb13, STMT_DEV_C1B, DESIGN_M1_CHAIN_DECLARED, 1)
        };
        let (exp_bytes, scales_57) = expect_with(&a17).expect("build expect");
        assert_eq!(&scales_57[..], &a17_57[..]);
        assert_eq!(
            pub_st_self_check(&decl, uf_decl, &scales_57, &a17, WeightFracs::Declared),
            Ok(N_SCALES)
        );

        // Expectation round-trips with empty training-mode response and 0xB9 design.
        let parsed = ModelExpectation::from_bytes(&exp_bytes).expect("parse expect");
        assert!(parsed.response.is_empty());
        assert_eq!(parsed.design, Some(LayerDesign(DESIGN_M1_CHAIN_DECLARED)));
        assert_eq!(parsed.w_unemb_frac, uf_decl);
        assert!(parsed.v4.is_some());

        // P1-4: an A17 table off by 1 in any 1 entry is refused, generically.
        let mut refused = 0usize;
        for i in [0usize, 7, N_SCALES - 1] {
            let mut bad = a17;
            bad[i] += 1;
            let e = expect_with(&bad).expect_err("perturbed A17 refused");
            assert_eq!(e, "PubST self-check: a leaf frac is not 9 + its A17 s_t");
            refused += 1;
            // Paired mutant: without the self-check the perturbed A17 is accepted.
            SKIP_PUB_ST_SELF_CHECK.with(|c| c.set(true));
            let r = expect_with(&bad);
            SKIP_PUB_ST_SELF_CHECK.with(|c| c.set(false));
            let (_, st) = r.expect("mutant accepts the perturbed A17");
            assert_ne!(st, bad);
        }
        println!("PUB_ST_SELF_CHECK refused={refused} of 3 entries={N_SCALES}");
        assert_eq!(refused, 3);

        // Tightened (0xB8) runs no self-check: its PubST alignment is open.
        assert_eq!(
            pub_st_self_check(&tight, uf_decl, &scales_57, &a17, WeightFracs::Tightened),
            Ok(0)
        );

        // Negative control: a NaN code is refused, naming the tensor only.
        let mut bad_codes = codes.clone();
        bad_codes[0] = 0x7F;
        let e = build_nano_model(&bad_codes, &s_t, &specs, &tokens, &mf)
            .err()
            .expect("NaN code refused");
        assert_eq!(e, "OCP E4M3 NaN code in tensor `embedding`");
    }

    fn words_zero<T: Copy>(v: &[T]) -> bool {
        // SAFETY: a byte view of plain `Copy` words, read only.
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
        b.iter().all(|&x| x == 0)
    }

    #[test]
    fn scrub_model_zeroes_every_secret_buffer() {
        let _grid = crate::fp8::Fp8GridOverride::set(crate::fp8::Fp8Grid::Ocp448);
        let mf = InProcManifest::from_manifest_str(TEST_MANIFEST).expect("parse manifest");
        let specs = nano_model_specs(NANO_LAYERS);
        let total: usize = specs.iter().map(|s| s.len).sum();
        let codes: Vec<u8> = (0..total).map(|i| [0x38u8, 0xB0, 0x2C, 0x41][i % 4]).collect();
        let s_t = vec![2i32; specs.len()];
        let tokens: Vec<u32> = (0..NANO_SEQ as u32).collect();
        let (mut m, _) = build_nano_model(&codes, &s_t, &specs, &tokens, &mf).expect("build model");
        let mut bufs = 0usize;
        assert!(!words_zero(&m.w_embed) && !words_zero(&m.x0) && !words_zero(&m.w_unemb));
        scrub_model(&mut m);
        for v in [&m.w_embed, &m.x0, &m.w_unemb] {
            assert!(!v.is_empty() && words_zero(v));
            bufs += 1;
        }
        for l in &m.layers {
            for h in l.wqs.iter().chain(&l.wos).chain(&l.wks).chain(&l.wvs) {
                assert!(words_zero(h));
                bufs += 1;
            }
            for v in [&l.wgate, &l.wup, &l.wdown] {
                assert!(!v.is_empty() && words_zero(v));
                bufs += 1;
            }
        }
        println!("SCRUB_MODEL buffers_zeroed={bufs}");
        assert_eq!(bufs, 3 + NANO_LAYERS * (2 * NANO_Q_HEADS + 2 * NANO_KV_HEADS + 3));
    }

    /// P1-3 on the GPU: the retained `MR14`/`BR14` handles are the proof-end
    /// records and were committed under `seed_end`. Run alone with the 0xB8
    /// child env (see the lane report): it proves 1 full chain step.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    #[test]
    #[ignore = "GPU: 1 in-process 0xB9 chain proof"]
    fn gpu_prove_inproc_retains_mr14_br14_under_seed_end() {
        use crate::c2p_gpu::{live_commitments_under, registered_root, GpuSeed, END_LAYER};
        let _serial = crate::skel::attempt::test_serial();
        let mf = InProcManifest::from_manifest_str(TEST_MANIFEST).expect("parse manifest");
        let specs = nano_model_specs(NANO_LAYERS);
        let total: usize = specs.iter().map(|s| s.len).sum();
        // Pseudo-random non-NaN codes, exponent field 4..=10.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let codes: Vec<u8> = (0..total)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let b = x as u8;
                (b & 0x80) | ((4 + (b >> 3) % 7) << 3) | (b & 0x07)
            })
            .collect();
        let s_t = vec![10i32; specs.len()];
        let a17: [i32; N_SCALES] = specs
            .iter()
            .enumerate()
            .filter(|(_, sp)| sp.decay)
            .map(|(i, _)| s_t[i])
            .collect::<Vec<_>>()
            .try_into()
            .expect("57 trainable scales");
        let tokens: Vec<u32> = (0..NANO_SEQ as u32).map(|i| (i * 131 + 7) % NANO_VOCAB as u32).collect();
        let (model, s_unemb) = build_nano_model(&codes, &s_t, &specs, &tokens, &mf).expect("build model");
        let seed_end = GpuSeed::fresh().expect("seed_end");
        let out = prove_inproc(
            B8InProcInput {
                model,
                s_unemb,
                a17_s_t: a17,
                manifest: &mf,
                stmt_version: zkml_verifier::fasr_next::STMT_DEV,
                design_byte: DESIGN_M1_CHAIN_DECLARED,
                r_frac: 6,
                n_g: crate::stmt_v13::n_g_from_env(),
                head_b3: false,
                layers_b3: false,
            },
            &seed_end,
        )
        .expect("prove_inproc");
        let has = |r: &[u8; 32]| out.archive.windows(32).any(|w| w == r);
        let checks = [
            out.mr14.root() == out.mr14_root,
            out.br14.root() == out.br14_root,
            has(&out.mr14_root) && has(&out.br14_root),
            out.mr14.committed_under(&seed_end) && out.br14.committed_under(&seed_end),
            registered_root(&seed_end, END_LAYER, 5) == Some(out.mr14_root),
            registered_root(&seed_end, END_LAYER, 6) == Some(out.br14_root),
            out.mr14.opens() == 1 && out.br14.opens() == 1,
            live_commitments_under(&seed_end) == 2,
            !crate::skel::attempt::live(),
        ];
        let ok = checks.iter().filter(|&&c| c).count();
        println!("B8_INPROC_RETAINED checks={ok} of {} archive_bytes={}", checks.len(), out.archive.len());
        assert_eq!(ok, checks.len(), "{checks:?}");
        // For an out-of-process verify of this archive by zkml_verify_file.
        if let Some(dir) = std::env::var_os("TV_B8_INPROC_OUT").map(std::path::PathBuf::from) {
            std::fs::write(dir.join("b8.zkp"), &out.archive).expect("write archive");
            std::fs::write(dir.join("b8.expect"), &out.expect).expect("write expect");
        }
        drop(out);
        assert_eq!(live_commitments_under(&seed_end), 0);
        seed_end.wipe().expect("wipe seed_end");
    }
}
