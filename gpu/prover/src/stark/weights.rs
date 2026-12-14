//! STARK bet, chatbot increment 2b: a **curve-free** loader for the `ZKLL3C`
//! Llama-3.2-1B checkpoint (`python/export_llama.py`).
//!
//! `llama_loader::load` decodes the same bytes but is bound to the Hyrax path
//! (`G: CurveGroup`) — it commits every weight with an elliptic-curve PCS. The
//! STARK path is curve-free (Goldilocks + Ligero), so this loader does ONLY the
//! byte decode + header parse, handing back the raw FP8/BF16 weights and the
//! config/scales. The STARK prover commits them itself (`LigeroPcs`), and a real
//! forward (increment 4) consumes them to produce the decode witness.
//!
//! Byte format (little-endian): magic `ZKLL3C\0\0` | u32 version | u32 header_len
//! | header JSON | per-tensor raw bytes (FP8 1B/elt, BF16 2B/elt). Tensor names
//! match the loader: `tok_emb`, `w_unemb`, `h{l}.w{q,k,v,o}.{head}`,
//! `h{l}.w_{gate,up,down}`.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::rope::Llama3RopeScaling;
use serde_json::{json, Value};
use std::collections::HashMap;

/// Per-layer FP8 weights (RMSNorm-folded, RoPE-permuted, GQA-split by the
/// exporter) + their per-tensor pow2 scales. `wq`/`wo` are per q-head; `wk`/`wv`
/// per kv-head; the MLP weights are whole matrices.
pub struct StarkLlamaLayer {
    pub wq: Vec<Vec<Fp8>>, // [q_head] of (d_model × head_dim)
    pub wk: Vec<Vec<Fp8>>, // [kv_head] of (d_model × head_dim)
    pub wv: Vec<Vec<Fp8>>,
    pub wo: Vec<Vec<Fp8>>, // [q_head] of (head_dim × d_model)
    pub w_gate: Vec<Fp8>,  // d_model × d_ff
    pub w_up: Vec<Fp8>,
    pub w_down: Vec<Fp8>, // d_ff × d_model
    pub s_wq: i32,
    pub s_wk: i32,
    pub s_wv: i32,
    pub s_wo: i32,
    pub s_gate: i32,
    pub s_up: i32,
    pub s_down: i32,
}

/// Curve-free Llama-3.2-1B config + weights for the STARK prover.
pub struct StarkLlama {
    pub n_layer: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_vocab_vars: usize,
    pub n_seq_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_head_vars: usize,
    pub rope_theta: f64,
    /// Llama-3 "llama3" RoPE frequency remap (public); `None` = plain RoPE.
    pub rope_scaling: Option<Llama3RopeScaling>,
    pub s_unemb: i32,
    pub tok_emb: Vec<Bf16>, // vocab × d_model (BF16 residual grid)
    pub w_unemb: Vec<Fp8>,  // d_model × vocab
    pub layers: Vec<StarkLlamaLayer>,
    pub tokens: Vec<usize>,
    pub real_len: usize,
    pub ref_argmax: usize, // HF next-token argmax — the fidelity oracle
    pub active_vocab: usize,
    /// The header's `fp8_grid` key; the exporter omits it on the retired 480 grid.
    pub fp8_grid: Option<String>,
}

/// Refusal name of a checkpoint whose header does not name the OCP E4M3 grid.
pub const ZKLL_GRID_REFUSED: &str = "ZKLL_GRID_REFUSED";

/// The header grid check: under an OCP448 process grid the header must name
/// `ocp448` (a header check, not a check of the codes themselves).
pub fn grid_ok_at(header_grid: Option<&str>, process_ocp448: bool) -> Result<(), String> {
    if !process_ocp448 || header_grid.map(str::trim) == Some("ocp448") {
        return Ok(());
    }
    Err(format!(
        "{ZKLL_GRID_REFUSED}: the checkpoint header names fp8 grid {}, the statement grid is ocp448 (re-export with --fp8-grid ocp448)",
        header_grid.unwrap_or("none (the retired 480 grid)")
    ))
}

fn log2(n: u64) -> usize {
    assert!(n.is_power_of_two(), "{n} not a power of two");
    n.trailing_zeros() as usize
}

/// FP8 byte -> `Fp8` (matches `llama_loader::Reader::fp8`).
/// **THE ON-DISK fp8 BYTE.** Public because it is the authority the M1 harness's
/// witness dump cites for its packing (`python/m1/witness.py`), and a cited
/// authority that cannot be called is a comment rather than a contract — the
/// harness fixture (`examples/m1_fixture.rs`) now decodes all 256 bytes through
/// it, so a change here is a red gate there.
pub fn fp8_byte(b: u8) -> Fp8 {
    Fp8 { sign: (b >> 7) & 1 == 1, exp: (b >> 3) & 0xF, mantissa: b & 0x7 }
}

/// Parse the `ZKLL3C` bytes into curve-free weights. `bytes` is the whole file.
pub fn parse(bytes: &[u8]) -> StarkLlama {
    assert_eq!(&bytes[0..8], b"ZKLL3C\0\0", "bad magic");
    let hlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let header: Value = serde_json::from_slice(&bytes[16..16 + hlen]).expect("header JSON");
    let data = &bytes[16 + hlen..];

    let cfgj = &header["config"];
    let pad = &header["pad"];
    let geti = |v: &Value, k: &str| v[k].as_u64().unwrap();

    let n_model_vars = log2(geti(pad, "d_model"));
    let n_ff_vars = log2(geti(pad, "d_ff"));
    let n_vocab_vars = log2(geti(pad, "vocab"));
    let n_seq_vars = log2(geti(pad, "seq"));
    let n_q_heads = geti(cfgj, "n_q_heads") as usize;
    let n_kv_heads = geti(cfgj, "n_kv_heads") as usize;
    let n_head_vars = log2(geti(cfgj, "head_dim"));
    let n_layer = geti(cfgj, "n_layer") as usize;

    let mut offsets = HashMap::new();
    for t in header["tensors"].as_array().unwrap() {
        offsets.insert(t["name"].as_str().unwrap().to_string(), t["offset"].as_u64().unwrap() as usize);
    }
    let fp8 = |name: &str, count: usize| -> Vec<Fp8> {
        let off = *offsets.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        use rayon::prelude::*;
        data[off..off + count].par_iter().map(|&b| fp8_byte(b)).collect()
    };
    let bf16 = |name: &str, count: usize| -> Vec<Bf16> {
        let off = *offsets.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        use rayon::prelude::*;
        (0..count)
            .into_par_iter()
            .map(|i| {
                let u = u16::from_le_bytes([data[off + 2 * i], data[off + 2 * i + 1]]);
                Bf16 { sign: (u >> 15) & 1 == 1, exp: ((u >> 7) & 0xFF) as u8, mantissa: (u & 0x7F) as u8 }.ftz()
            })
            .collect()
    };

    let (model, headd, ff, vocab) =
        (1usize << n_model_vars, 1usize << n_head_vars, 1usize << n_ff_vars, 1usize << n_vocab_vars);

    let tok_emb = bf16("tok_emb", vocab * model);
    let w_unemb = fp8("w_unemb", model * vocab);

    let gets = |l: usize, k: &str| header["layer_scales"][l][k].as_i64().unwrap() as i32;
    let layers = (0..n_layer)
        .map(|l| StarkLlamaLayer {
            wq: (0..n_q_heads).map(|h| fp8(&format!("h{l}.wq.{h}"), model * headd)).collect(),
            wo: (0..n_q_heads).map(|h| fp8(&format!("h{l}.wo.{h}"), headd * model)).collect(),
            wk: (0..n_kv_heads).map(|g| fp8(&format!("h{l}.wk.{g}"), model * headd)).collect(),
            wv: (0..n_kv_heads).map(|g| fp8(&format!("h{l}.wv.{g}"), model * headd)).collect(),
            w_gate: fp8(&format!("h{l}.w_gate"), model * ff),
            w_up: fp8(&format!("h{l}.w_up"), model * ff),
            w_down: fp8(&format!("h{l}.w_down"), ff * model),
            s_wq: gets(l, "wq"),
            s_wk: gets(l, "wk"),
            s_wv: gets(l, "wv"),
            s_wo: gets(l, "wo"),
            s_gate: gets(l, "gate"),
            s_up: gets(l, "up"),
            s_down: gets(l, "down"),
        })
        .collect();

    StarkLlama {
        n_layer,
        n_model_vars,
        n_ff_vars,
        n_vocab_vars,
        n_seq_vars,
        n_q_heads,
        n_kv_heads,
        n_head_vars,
        rope_theta: cfgj["rope_theta"].as_f64().unwrap(),
        rope_scaling: cfgj["rope_scaling"].as_object().map(|s| Llama3RopeScaling {
            factor: s["factor"].as_f64().unwrap(),
            low_freq_factor: s["low_freq_factor"].as_f64().unwrap(),
            high_freq_factor: s["high_freq_factor"].as_f64().unwrap(),
            original_max_position: s["original_max_position"].as_u64().unwrap() as usize,
        }),
        s_unemb: header["s_unemb"].as_i64().unwrap() as i32,
        tok_emb,
        w_unemb,
        layers,
        tokens: header["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as usize).collect(),
        real_len: header["real_len"].as_u64().unwrap() as usize,
        ref_argmax: header["ref_argmax"].as_u64().unwrap() as usize,
        active_vocab: geti(cfgj, "vocab") as usize,
        fp8_grid: header["fp8_grid"].as_str().map(str::to_string),
    }
}

/// Load + parse a `.zkll` file from disk.
pub fn load_file(path: &str) -> std::io::Result<StarkLlama> {
    let bytes = std::sync::Arc::new(std::fs::read(path)?);
    // The SB13 row 6 digest of the bytes parsed here, on a thread; the check
    // that uses it (`stmt_v13::zkll_matches_manifest`) joins it.
    if std::env::var_os("ZKML_STMT_MANIFEST").is_some() {
        use sha2::Digest;
        let b = std::sync::Arc::clone(&bytes);
        let h = std::thread::spawn(move || -> [u8; 32] { sha2::Sha256::digest(&b[..]).into() });
        *ZKLL_DIGEST.lock().unwrap() = Some((path.to_string(), h));
    }
    Ok(parse(&bytes))
}

type DigestJob = (String, std::thread::JoinHandle<[u8; 32]>);
static ZKLL_DIGEST: std::sync::Mutex<Option<DigestJob>> = std::sync::Mutex::new(None);

/// The sha256 of the bytes `load_file(path)` parsed, joined. `None`: no digest
/// was started for `path` (the caller hashes the file). `Some(Err)`: the digest
/// thread died; the caller refuses (a re-hash would check the file on disk,
/// not the bytes that were parsed).
pub fn loaded_digest(path: &str) -> Option<Result<[u8; 32], String>> {
    let job = {
        let mut g = ZKLL_DIGEST.lock().unwrap();
        if g.as_ref().is_some_and(|(p, _)| p == path) { g.take() } else { None }
    };
    job.map(|(_, h)| h.join().map_err(|_| format!("the sha256 thread of {path} failed")))
}

/// **THE TINY `.zkll` WRITER.** `pub` rather than `#[cfg(test)]` because
/// `tests/out_of_process_verify.rs` is a separate crate and the real
/// checkpoint is 1.7 GiB — a round trip of the `ZKML_LLAMA_ZKLL` path that
/// `cargo test` can actually run needs a file it can write itself.
///
/// Build a minimal well-formed `ZKLL3C` blob for `n_layer` layers at the
/// given padded dims. Returns the bytes; every tensor is filled with the
/// byte/word supplied by the caller's closures so a test can plant an
/// exact bit pattern.
#[doc(hidden)]
pub fn synthetic_zkll(
    n_layer: usize,
    (model, headd, ff, vocab, seq): (usize, usize, usize, usize, usize),
    (n_q, n_kv): (usize, usize),
    fp8_fill: u8,
    tok_emb_words: &[u16],
) -> Vec<u8> {
    let mut meta = Vec::new();
    let mut blob: Vec<u8> = Vec::new();
    let mut push = |meta: &mut Vec<_>, blob: &mut Vec<u8>, name: String, bytes: Vec<u8>| {
        meta.push(json!({ "name": name, "kind": "", "offset": blob.len() }));
        blob.extend_from_slice(&bytes);
    };
    push(&mut meta, &mut blob, "tok_emb".into(), tok_emb_words.iter().flat_map(|w| w.to_le_bytes()).collect());
    push(&mut meta, &mut blob, "w_unemb".into(), vec![fp8_fill; model * vocab]);
    let mut layer_scales = Vec::new();
    for l in 0..n_layer {
        for h in 0..n_q {
            push(&mut meta, &mut blob, format!("h{l}.wq.{h}"), vec![fp8_fill; model * headd]);
            push(&mut meta, &mut blob, format!("h{l}.wo.{h}"), vec![fp8_fill; headd * model]);
        }
        for g in 0..n_kv {
            push(&mut meta, &mut blob, format!("h{l}.wk.{g}"), vec![fp8_fill; model * headd]);
            push(&mut meta, &mut blob, format!("h{l}.wv.{g}"), vec![fp8_fill; model * headd]);
        }
        push(&mut meta, &mut blob, format!("h{l}.w_gate"), vec![fp8_fill; model * ff]);
        push(&mut meta, &mut blob, format!("h{l}.w_up"), vec![fp8_fill; model * ff]);
        push(&mut meta, &mut blob, format!("h{l}.w_down"), vec![fp8_fill; ff * model]);
        let b = l as i32;
        layer_scales
            .push(json!({"wq": b, "wk": b+1, "wv": b+2, "wo": b+3, "gate": b+4, "up": b+5, "down": b+6}));
    }
    let header = json!({
        "config": {
            "n_q_heads": n_q, "n_kv_heads": n_kv, "head_dim": headd, "n_layer": n_layer,
            "vocab": vocab, "rope_theta": 500000.0,
        },
        "pad": { "d_model": model, "d_ff": ff, "vocab": vocab, "seq": seq },
        "tensors": meta,
        "layer_scales": layer_scales,
        "s_unemb": 7,
        "tokens": (0..seq).collect::<Vec<usize>>(),
        "real_len": seq,
        "ref_argmax": 3,
        "fp8_grid": "ocp448",
    });
    let hbytes = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(b"ZKLL3C\0\0");
    out.extend_from_slice(&1u32.to_le_bytes()); // version
    out.extend_from_slice(&(hbytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&hbytes);
    out.extend_from_slice(&blob);
    out
}

#[cfg(test)]
mod tests;
