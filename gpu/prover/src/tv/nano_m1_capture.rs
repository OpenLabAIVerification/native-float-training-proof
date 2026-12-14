//! Private diagnostic capture for the pinned Nano M1 execution.
//! Tensor contents stay in owner-only files. The proof verifier owns its verdict.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use zkml_reduction::fasr_next::field::B;
use zkml_reduction::wipe::SecretVec;

pub const PROFILE: &str = "nano-f9-256-v1";

thread_local! {
    static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

struct Capture {
    path: PathBuf,
    records: BTreeMap<String, Value>,
}

fn private_file(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| e.to_string())
}

pub fn start(path: &Path) -> Result<(), String> {
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        if active.is_some() {
            return Err("Nano M1 capture already active".into());
        }
        DirBuilder::new()
            .mode(0o700)
            .create(path)
            .map_err(|e| format!("create Nano M1 capture: {e}"))?;
        *active = Some(Capture {
            path: path.to_owned(),
            records: BTreeMap::new(),
        });
        Ok(())
    })
}

pub fn enabled() -> bool {
    ACTIVE.with(|active| active.borrow().is_some())
}

pub fn finish(archive_sha256: Option<&str>) -> Result<(), String> {
    ACTIVE.with(|active| {
        let capture = active
            .borrow_mut()
            .take()
            .ok_or("Nano M1 capture was not active")?;
        let mut manifest = json!({
            "format": PROFILE,
            "step": 1,
            "records": capture.records.into_values().collect::<Vec<_>>(),
        });
        if let Some(digest) = archive_sha256 {
            manifest["archive_sha256"] = json!(digest);
        }
        let temp = capture.path.join("manifest.json.part");
        let mut file = private_file(&temp)?;
        serde_json::to_writer_pretty(&mut file, &manifest).map_err(|e| e.to_string())?;
        file.write_all(b"\n").map_err(|e| e.to_string())?;
        std::fs::rename(temp, capture.path.join("manifest.json")).map_err(|e| e.to_string())
    })
}

fn write<const WIDTH: usize, I>(
    name: &str,
    dtype: &str,
    shape: &[usize],
    frac: Option<i32>,
    words: I,
) -> Result<(), String>
where
    I: IntoIterator<Item = [u8; WIDTH]>,
{
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        let Some(capture) = active.as_mut() else {
            return Ok(());
        };
        if name.is_empty()
            || !name.as_bytes()[0].is_ascii_alphabetic()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_')
            || capture.records.contains_key(name)
        {
            return Err("invalid or duplicate Nano M1 capture name".into());
        }
        let count = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n != 0 && !shape.is_empty())
            .ok_or("invalid Nano M1 capture shape")?;
        let file = private_file(&capture.path.join(format!("{name}.bin")))?;
        let mut buf = SecretVec::new(vec![0u8; 64 * 1024]);
        let mut used = 0;
        let mut seen = 0;
        for word in words {
            if seen == count {
                return Err(format!("Nano M1 capture {name}: extra words"));
            }
            buf[used..used + WIDTH].copy_from_slice(&word);
            used += WIDTH;
            seen += 1;
            if used == buf.len() {
                (&file).write_all(&buf).map_err(|e| e.to_string())?;
                used = 0;
            }
        }
        if seen != count {
            return Err(format!(
                "Nano M1 capture {name}: {seen} words, expected {count}"
            ));
        }
        (&file).write_all(&buf[..used]).map_err(|e| e.to_string())?;
        let mut record = json!({"name": name, "dtype": dtype, "shape": shape});
        if let Some(frac) = frac {
            record["frac"] = json!(frac);
        }
        capture.records.insert(name.to_owned(), record);
        Ok(())
    })
}

pub fn u8s(name: &str, shape: &[usize], words: &[u8]) -> Result<(), String> {
    write(name, "u8", shape, None, words.iter().map(|&x| [x]))
}

pub fn u32s(name: &str, shape: &[usize], words: &[u32]) -> Result<(), String> {
    write(
        name,
        "u32",
        shape,
        None,
        words.iter().map(|x| x.to_le_bytes()),
    )
}

pub fn i32s(name: &str, shape: &[usize], words: &[i32]) -> Result<(), String> {
    write(
        name,
        "i32",
        shape,
        None,
        words.iter().map(|x| x.to_le_bytes()),
    )
}

pub fn u64s(
    name: &str,
    shape: &[usize],
    words: impl IntoIterator<Item = u64>,
) -> Result<(), String> {
    write(
        name,
        "u64",
        shape,
        None,
        words.into_iter().map(u64::to_le_bytes),
    )
}

pub fn i64s(name: &str, shape: &[usize], words: &[i64]) -> Result<(), String> {
    write(
        name,
        "i64",
        shape,
        None,
        words.iter().map(|x| x.to_le_bytes()),
    )
}

pub fn scaled_i64s(name: &str, shape: &[usize], frac: i32, words: &[i64]) -> Result<(), String> {
    write(
        name,
        "i64",
        shape,
        Some(frac),
        words.iter().map(|x| x.to_le_bytes()),
    )
}

pub fn fp8(name: &str, shape: &[usize], words: &[zkml_reduction::fp8::Fp8]) -> Result<(), String> {
    use zkml_reduction::dyadic::Dyadic;
    write(
        name,
        "u8",
        shape,
        None,
        words.iter().map(|x| [x.to_bits() as u8]),
    )
}

pub fn field(name: &str, shape: &[usize], frac: Option<i32>, words: &[B]) -> Result<(), String> {
    use ark_ff::PrimeField;
    write(
        name,
        "gl64",
        shape,
        frac,
        words.iter().map(|x| x.into_bigint().0[0].to_le_bytes()),
    )
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub(crate) fn forward(
    p: &mut crate::gpu_pipeline::GpuPipeline,
    fv: &super::bwd_engine::FwdView<'_>,
    hi: &super::bwd_engine::HeadIn<'_>,
) -> Result<(), String> {
    use crate::gpu_pipeline::DeviceResident;
    let (s, d, f, dh, v) = (256, 256, 1024, 64, 4096);
    let sd = [s, d];
    let sf = [s, f];
    let sh = [s, dh];
    let ss = [s, s];
    let mut resident =
        |name: &str, shape: &[usize], frac: Option<u32>, tensor: &DeviceResident<B>| {
            let frac = frac
                .map(i32::try_from)
                .transpose()
                .map_err(|e| e.to_string())?;
            let words = SecretVec::new(p.download_base(tensor));
            field(name, shape, frac, &words)
        };
    field(
        "head.logits",
        &[s, v],
        Some((hi.logit_frac + hi.final_rf_frac) as i32),
        hi.logits,
    )?;
    let rf_scale = zkml_reduction::wide::pow2::<B>(-(hi.final_rf_frac as i32));
    let scales = SecretVec::new(
        hi.final_rf
            .iter()
            .map(|&mantissa| mantissa * rf_scale)
            .collect(),
    );
    field(
        "head.rms_scale",
        &[s],
        Some(hi.final_rf_frac as i32),
        &scales,
    )?;
    resident("head.residual", &sd, Some(hi.x_final_frac), fv.x_final)?;
    resident(
        "head.operand",
        &sd,
        Some(hi.x_final_frac + hi.final_rf_frac),
        fv.normed,
    )?;

    for (layer, cap) in fv.caps.iter().enumerate() {
        let (attn, mlp) = (&cap.attn_cap, &cap.mlp);
        let key = |name: &str| format!("forward.l{layer}.{name}");
        if layer == 0 {
            resident("embedding.output", &sd, Some(cap.x_frac), &cap.x)?;
            field("forward.causal_mask", &ss, Some(0), &attn.mask)?;
            field("forward.rope_cos", &sh, Some(9), &attn.rope_c)?;
            field("forward.rope_sin", &sh, Some(9), &attn.rope_s)?;
        }
        field(&key("attention.rms_scale"), &[s], None, &hi.attn_r[layer])?;
        resident(
            &key("attention.normed"),
            &sd,
            Some(attn.n1_frac),
            &attn.n1_wide,
        )?;
        resident(&key("attention.operand"), &sd, Some(9), &attn.n1_op)?;
        if !attn.n1_q.is_empty() {
            fp8(&key("attention.codes"), &sd, &attn.n1_q)?;
        }
        let k_codes = attn
            .k_fp8_dev
            .as_ref()
            .map(|b| b.download_for_nano_m1())
            .transpose()?;
        let q_codes = attn
            .q_fp8_dev
            .as_ref()
            .map(|b| b.download_for_nano_m1())
            .transpose()?;
        for (head, kv) in attn.kv.iter().enumerate() {
            let name = |part: &str| key(&format!("kv{head}.{part}"));
            resident(&name("k_pre"), &sh, None, &kv.k_pre)?;
            resident(
                &name("k_rotated"),
                &sh,
                Some(attn.rope_out_frac),
                &kv.k_roped,
            )?;
            resident(&name("k_operand"), &sh, Some(9), &kv.k)?;
            resident(&name("v_pre"), &sh, Some(attn.v_pre_frac), &kv.v_pre)?;
            resident(&name("v_operand"), &sh, Some(9), &kv.v)?;
            if let Some(bytes) = &k_codes {
                let at = head * s * dh;
                u8s(
                    &name("k_codes"),
                    &sh,
                    bytes
                        .get(at..at + s * dh)
                        .ok_or("Nano K code capture shape")?,
                )?;
            } else if !kv.k_q.is_empty() {
                fp8(&name("k_codes"), &sh, &kv.k_q)?;
            }
            if !kv.v_q.is_empty() {
                fp8(&name("v_codes"), &sh, &kv.v_q)?;
            }
        }
        for (head, q) in attn.heads.iter().enumerate() {
            let name = |part: &str| key(&format!("h{head}.{part}"));
            resident(&name("q_pre"), &sh, None, &q.q_pre)?;
            resident(
                &name("q_rotated"),
                &sh,
                Some(attn.rope_out_frac),
                &q.q_roped,
            )?;
            resident(&name("q_operand"), &sh, Some(9), &q.q)?;
            if let Some(bytes) = &q_codes {
                let at = head * s * dh;
                u8s(
                    &name("q_codes"),
                    &sh,
                    bytes
                        .get(at..at + s * dh)
                        .ok_or("Nano Q code capture shape")?,
                )?;
            } else if !q.q_q.is_empty() {
                fp8(&name("q_codes"), &sh, &q.q_q)?;
            }
            resident(&name("scores"), &ss, None, &q.scores)?;
            resident(&name("scaled_scores"), &ss, None, &q.scaled)?;
            resident(&name("numerator"), &ss, Some(0), &q.exp)?;
            field(&name("denominator"), &[s], Some(0), &q.denom_field)?;
            resident(&name("av"), &sh, None, &q.av)?;
            resident(&name("context"), &sh, attn.avn_frac, &q.av_norm)?;
        }
        resident(
            &key("attention.output"),
            &sd,
            Some(attn.attn_frac),
            &attn.attn,
        )?;
        resident(&key("attention.residual"), &sd, Some(mlp.xc_frac), &attn.x2)?;
        let edge = mlp
            .normed_edge
            .as_ref()
            .ok_or("Nano capture missing normalized MLP operand")?;
        field(&key("mlp.rms_scale"), &[s], None, &hi.mlp_rf[layer])?;
        resident(&key("mlp.normed"), &sd, Some(edge.frac), &mlp.normed)?;
        resident(&key("mlp.operand"), &sd, Some(edge.s), &edge.op)?;
        if !edge.q.is_empty() {
            fp8(&key("mlp.codes"), &sd, &edge.q)?;
        }
        i32s(
            &key("mlp.operand_shift"),
            &[1],
            &[edge.scale_shift() as i32],
        )?;
        resident(&key("mlp.gate"), &sf, Some(mlp.gate_frac), &mlp.gate)?;
        resident(&key("mlp.up"), &sf, None, &mlp.up)?;
        resident(&key("mlp.silu"), &sf, Some(9), &mlp.silu)?;
        resident(&key("mlp.product"), &sf, Some(mlp.h_frac), &mlp.h)?;
        resident(&key("mlp.down_operand"), &sf, Some(mlp.h_s), &mlp.h_op)?;
        if !mlp.h_q.is_empty() {
            fp8(&key("mlp.down_codes"), &sf, &mlp.h_q)?;
        }
        i32s(&key("mlp.down_shift"), &[1], &[mlp.operand_shift() as i32])?;
        resident(&key("mlp.down"), &sd, Some(cap.out_frac), &mlp.out)?;
        resident(&key("mlp.residual"), &sd, None, &cap.x3_wide)?;
    }
    Ok(())
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub(crate) fn backward(dv: &super::b3_bwd_gpu::B3TraceDev) -> Result<(), String> {
    let frac = b3_gradient_frac(dv.dims.s)?;
    for name in dv.names() {
        let words = dv.get(name)?;
        write_backward(dv.dims.s, dv.dims.v, frac, name, &words)?;
    }
    Ok(())
}

/// Run the CPU B.3 recipe on the supplied forward values and write its
/// backward tensors into the active capture. For an independent comparison,
/// supply a forward witness produced by the reference forward execution.
#[cfg(any(test, feature = "skel", feature = "test-support"))]
pub fn backward_reference(
    witness: &zkml_reduction::tv::bwd_e4m3_ref::FwdWitness,
) -> Result<zkml_reduction::tv::bwd_e4m3_ref::B3Output, String> {
    use zkml_reduction::tv::bwd_e4m3_ref::{Dims, RunOpts, row_mask, run_b3_backward_traced};

    if !enabled() {
        return Err("Nano CPU backward reference needs an active capture".into());
    }
    let Dims { s, v, .. } = witness.dims;
    if witness.dims != Dims::NANO
        || row_mask(&witness.loss_mask)
            .iter()
            .filter(|&&keep| keep)
            .count()
            != s - 1
    {
        return Err("Nano CPU backward reference needs the pinned shape and full loss mask".into());
    }
    let frac = b3_gradient_frac(s)?;
    let (output, trace) = run_b3_backward_traced(witness, RunOpts::default())
        .map_err(|why| format!("Nano CPU backward reference: {why:?}"))?;
    trace.visit_device_words(witness, |name, words| {
        write_backward(s, v, frac, name, words)
    })?;
    #[cfg(all(feature = "field_k3", any(feature = "skel", feature = "test-support")))]
    reference::optimizer_inputs(&output, &trace)?;
    Ok(output)
}

#[cfg(all(feature = "field_k3", any(feature = "skel", feature = "test-support")))]
mod reference;
#[cfg(all(feature = "field_k3", any(feature = "skel", feature = "test-support")))]
pub use reference::backward_reference_from_dirs;

#[cfg(any(test, feature = "skel", feature = "test-support"))]
fn b3_gradient_frac(s: usize) -> Result<i32, String> {
    use zkml_reduction::tv::bwd_e4m3_ref::ce_scale;

    let scale =
        ce_scale((s - 1) as u64).map_err(|why| format!("Nano capture CE scale: {why:?}"))?;
    Ok((24 + scale.shift) as i32)
}

#[cfg(any(test, feature = "skel", feature = "test-support"))]
fn write_backward(s: usize, v: usize, frac: i32, name: &str, words: &[i64]) -> Result<(), String> {
    let unsigned = || words.iter().map(|&x| x as u64);
    match name {
        "head.div_e" => u64s("loss.numerator", &[s, v], unsigned()),
        "head.div_d" => u64s("loss.denominator", &[s], unsigned()),
        "head.p" => u64s("loss.b3.q24", &[s, v], unsigned()),
        "head.dl" => write(
            "loss.dlogits",
            "i64",
            &[s, v],
            Some(frac),
            words.iter().map(|x| x.to_le_bytes()),
        ),
        _ => i64s(&format!("backward.{name}"), &[words.len()], words),
    }
}
