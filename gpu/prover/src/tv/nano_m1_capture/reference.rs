//! Adapt the independently replayed forward into the pinned CPU B.3 reference.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use ark_ff::{BigInt, PrimeField};
use serde_json::{Value, json};
use zkml_reduction::fasr_next::field::{B, P, canon};
use zkml_reduction::tv::b3_floor_bridge::pack_floor_blocks;
use zkml_reduction::tv::b3_gemm_ver::nano_br14_wgrad_rows;
use zkml_reduction::tv::b3_gradient_bridge::{FLOOR_BLOCK_CELLS, FLOOR_BLOCKS};
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::bwd_e4m3_ref::{B3Output, Dims};
use zkml_reduction::tv::f8_contract::{N_PARAMS, N_TRAINABLE_PARAMS};
use zkml_reduction::wipe::SecretVec;

use super::{PROFILE, backward_reference, finish, i32s, start, u32s};
use crate::tv::adamw_gpu::nano_model_specs;
use crate::tv::b3_fwd_extract::{
    CeSrc, HostFwd, HostLayer, fwd_witness_from_host_or14, masters_from_or14,
};

struct Records<'a> {
    directory: &'a Path,
    entries: BTreeMap<String, Value>,
}

fn private_input(path: &Path) -> Result<File, String> {
    let metadata = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.permissions().mode() & 0o077 != 0 {
        return Err("expected an owner-only regular file".into());
    }
    File::open(path).map_err(|e| e.to_string())
}

impl<'a> Records<'a> {
    fn open(directory: &'a Path) -> Result<Self, String> {
        let metadata = fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !metadata.is_dir() || metadata.permissions().mode() & 0o077 != 0 {
            return Err("expected an owner-only Nano M1 input directory".into());
        }
        let file = private_input(&directory.join("manifest.json"))?;
        let manifest: Value =
            serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
        if manifest["format"] != PROFILE || manifest["step"] != 1 {
            return Err("expected the pinned Nano M1 input format".into());
        }
        let mut entries = BTreeMap::new();
        for entry in manifest["records"]
            .as_array()
            .ok_or("missing Nano M1 records")?
        {
            let name = entry["name"]
                .as_str()
                .ok_or("missing Nano M1 record name")?;
            if entries.insert(name.to_owned(), entry.clone()).is_some() {
                return Err(format!("duplicate Nano M1 record {name}"));
            }
        }
        Ok(Self { directory, entries })
    }

    fn frac(&self, name: &str) -> Result<u32, String> {
        self.entries
            .get(name)
            .and_then(|r| r["frac"].as_u64())
            .filter(|&f| f <= 60)
            .map(|f| f as u32)
            .ok_or_else(|| format!("{name}: missing or invalid grid"))
    }

    fn words<T: Copy, const WIDTH: usize>(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        decode: impl Fn([u8; WIDTH]) -> Option<T>,
    ) -> Result<SecretVec<T>, String> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?;
        if entry["dtype"] != dtype || entry["shape"] != json!(shape) {
            return Err(format!("{name}: expected {dtype} {shape:?}"));
        }
        let count = shape.iter().product::<usize>();
        let mut file = private_input(&self.directory.join(format!("{name}.bin")))
            .map_err(|e| format!("{name}: {e}"))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != (WIDTH * count) as u64 {
            return Err(format!("{name}: wrong file size"));
        }
        let mut output = SecretVec::with_capacity(count);
        let mut buf = SecretVec::new(vec![0; 64 * 1024]);
        for start in (0..count).step_by(buf.len() / WIDTH) {
            let remaining = ((count - start) * WIDTH).min(buf.len());
            file.read_exact(&mut buf[..remaining])
                .map_err(|e| format!("{name}: {e}"))?;
            for chunk in buf[..remaining].chunks_exact(WIDTH) {
                let word = decode(chunk.try_into().map_err(|_| "invalid word width")?)
                    .ok_or_else(|| format!("{name}: noncanonical word at {}", output.len()))?;
                output.push(word);
            }
        }
        Ok(output)
    }

    fn field(&self, name: &str, shape: &[usize]) -> Result<SecretVec<B>, String> {
        self.words(name, "gl64", shape, |b| {
            B::from_bigint(BigInt([u64::from_le_bytes(b)]))
        })
    }

    fn shift(&self, name: &str) -> Result<i32, String> {
        Ok(self.words(name, "i32", &[1], |b| Some(i32::from_le_bytes(b)))?[0])
    }
}

pub(super) fn optimizer_inputs(output: &B3Output, trace: &B3Trace) -> Result<(), String> {
    let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
    let mut layout = BTreeMap::new();
    let mut offset = 0;
    let mut covered = 0;
    let mut words = SecretVec::new(vec![0u32; N_PARAMS as usize]);
    for spec in nano_model_specs(trace.dims.layers) {
        if spec.decay {
            layout.insert(spec.name, (offset, spec.len));
        }
        offset += spec.len;
    }
    if offset != words.len() || layout.len() != rows.len() {
        return Err("unexpected Nano optimizer gradient inventory".into());
    }
    for row in rows {
        let name = row
            .slot
            .strip_prefix("g_")
            .ok_or("unexpected Nano weight-gradient name")?;
        let (offset, len) = layout
            .remove(name)
            .ok_or_else(|| format!("unexpected optimizer tensor {name}"))?;
        let tensor = output
            .tensors
            .iter()
            .find(|t| t.name == row.tensor)
            .ok_or_else(|| format!("missing CPU tensor {}", row.tensor))?;
        if tensor.fp32.len() != len
            || tensor.rows != 1 << row.spec.log_m
            || tensor.cols != 1 << row.spec.log_n
            || tensor.leg_b.is_some() != (name == "embedding")
        {
            return Err(format!("{name}: unexpected CPU gradient shape or legs"));
        }
        // The CPU's FP32 word already sums the two individually rounded tied
        // embedding legs. The checked BR14 output permutation is also OR14 order.
        for i in 0..tensor.rows {
            for j in 0..tensor.cols {
                words[offset + row.spec.out_slot_index(0, i, j)] = tensor.fp32[i * tensor.cols + j];
            }
        }
        covered += len;
    }
    if covered != N_TRAINABLE_PARAMS as usize || !layout.is_empty() {
        return Err("incomplete Nano optimizer gradient inventory".into());
    }
    u32s("optimizer.gradient", &[words.len()], &words)?;
    let floors = pack_floor_blocks(trace).map_err(|e| e.why)?;
    let mut signed = SecretVec::with_capacity(floors.len());
    for word in floors.iter().copied().map(canon) {
        let signed_word = if word <= P / 2 {
            i128::from(word)
        } else {
            i128::from(word) - i128::from(P)
        };
        signed.push(i32::try_from(signed_word).map_err(|_| "CPU Nano floor exponent outside i32")?);
    }
    i32s(
        "optimizer.floor_blocks",
        &[FLOOR_BLOCKS, FLOOR_BLOCK_CELLS as usize],
        &signed,
    )
}

/// Load registered master/token words and the independent CPU forward outputs.
/// Export the CPU backward boundaries into a new owner-only comparison directory.
pub fn backward_reference_from_dirs(
    inputs: &Path,
    forward: &Path,
    output: &Path,
) -> Result<(), String> {
    let input = Records::open(inputs)?;
    let forward = Records::open(forward)?;
    let dims @ Dims {
        s,
        d,
        f,
        h,
        kv,
        dh,
        v,
        layers,
    } = Dims::NANO;
    let tokens = input.words("inputs.tokens", "u32", &[s], |b| {
        Some(u32::from_le_bytes(b))
    })?;
    let mut targets = SecretVec::new(vec![0; s]);
    targets[..s - 1].copy_from_slice(&tokens[1..]);
    let master_words = input.words("inputs.masters", "u32", &[N_PARAMS as usize], |b| {
        Some(u32::from_le_bytes(b))
    })?;
    let scales = forward.words("weights.scales", "i32", &[57], |b| {
        Some(i32::from_le_bytes(b))
    })?;
    let scales: &[i32; 57] = (&scales[..])
        .try_into()
        .map_err(|_| "invalid weight scale inventory")?;
    if scales.iter().any(|&scale| !(-9..=126).contains(&scale)) {
        return Err("CPU Nano weight scale outside the declared range".into());
    }
    let (masters, leaf_fracs) = masters_from_or14(&master_words, scales)?;
    let rope_c = forward.field("forward.rope_cos", &[s, dh])?;
    let rope_s = forward.field("forward.rope_sin", &[s, dh])?;
    let normed_final = forward.field("head.operand", &[s, d])?;
    let final_r = forward.field("head.rms_scale", &[s])?;
    let logits = forward.field("head.logits", &[s, v])?;

    let mut words = BTreeMap::new();
    for l in 0..layers {
        let prefix = format!("forward.l{l}");
        let mut read = |suffix: &str, shape: &[usize]| {
            let key = format!("{prefix}.{suffix}");
            let value = forward.field(&key, shape)?;
            words.insert(key, value);
            Ok::<(), String>(())
        };
        read("attention.rms_scale", &[s])?;
        read("attention.operand", &[s, d])?;
        read("mlp.rms_scale", &[s])?;
        read("mlp.operand", &[s, d])?;
        for suffix in ["up", "silu", "silu_derivative", "down_operand"] {
            read(&format!("mlp.{suffix}"), &[s, f])?;
        }
        for head in 0..h {
            read(&format!("h{head}.q_operand"), &[s, dh])?;
            read(&format!("h{head}.numerator"), &[s, s])?;
            read(&format!("h{head}.denominator"), &[s])?;
            read(&format!("h{head}.context"), &[s, dh])?;
        }
        for head in 0..kv {
            read(&format!("kv{head}.k_operand"), &[s, dh])?;
            read(&format!("kv{head}.v_operand"), &[s, dh])?;
        }
    }
    let mut host_layers = Vec::with_capacity(layers);
    for l in 0..layers {
        let prefix = format!("forward.l{l}");
        let view = |suffix: &str| -> Result<&[B], String> {
            let key = format!("{prefix}.{suffix}");
            words
                .get(&key)
                .map(|w| &w[..])
                .ok_or_else(|| format!("missing {key}"))
        };
        let heads = |suffix, count, group| {
            (0..count)
                .map(|head| view(&format!("{group}{head}.{suffix}")))
                .collect::<Result<Vec<_>, _>>()
        };
        let av_frac = forward.frac(&format!("{prefix}.h0.context"))?;
        for head in 1..h {
            if forward.frac(&format!("{prefix}.h{head}.context"))? != av_frac {
                return Err(format!("{prefix}: context grid differs among heads"));
            }
        }
        let normed_shift = forward.shift(&format!("{prefix}.mlp.operand_shift"))?;
        let up_frac = normed_shift
            .checked_add(9)
            .and_then(|f| f.checked_add(leaf_fracs[7 * l + 5]))
            .ok_or_else(|| format!("{prefix}: up grid overflow"))?;
        host_layers.push(HostLayer {
            x_pre_attn: None,
            attn_r: view("attention.rms_scale")?,
            n1_op: view("attention.operand")?,
            n1_shift: 0,
            q: heads("q_operand", h, "h")?,
            k: heads("k_operand", kv, "kv")?,
            v: heads("v_operand", kv, "kv")?,
            exp: heads("numerator", h, "h")?,
            exp_frac: 0,
            denom: heads("denominator", h, "h")?,
            av: heads("context", h, "h")?,
            av_frac: Some(av_frac),
            x_pre_mlp: None,
            mlp_r: view("mlp.rms_scale")?,
            normed_op: view("mlp.operand")?,
            normed_shift,
            up: view("mlp.up")?,
            up_frac,
            silu: view("mlp.silu")?,
            silu_p: view("mlp.silu_derivative")?,
            h_op: view("mlp.down_operand")?,
            h_s: forward.frac(&format!("{prefix}.mlp.down_operand"))?,
            h_shift: forward.shift(&format!("{prefix}.mlp.down_shift"))?,
            rope_c: &rope_c,
            rope_s: &rope_s,
        });
    }
    let host = HostFwd {
        dims,
        tokens: &tokens,
        targets: &targets,
        layers: host_layers,
        normed_final: &normed_final,
        final_frac: forward.frac("head.operand")?,
        final_r: &final_r,
        x_pre_fin: None,
        nf: None,
        ce: CeSrc::Logits {
            z: &logits,
            frac: forward.frac("head.logits")?,
        },
    };
    let witness = fwd_witness_from_host_or14(&host, &masters, &leaf_fracs)?;
    start(output)?;
    backward_reference(&witness)?;
    finish(None)
}
