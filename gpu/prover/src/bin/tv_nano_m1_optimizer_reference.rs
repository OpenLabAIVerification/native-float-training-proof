//! CPU numerical replay of the pinned Nano M1 clipping and AdamW recipe.
//! The source of the supplied gradient determines the scope of this replay.

#[cfg(unix)]
mod unix {
    use std::fs::{self, File};
    use std::io::Read;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};

    use rayon::prelude::*;
    use zkml_proto::tv::nano_m1_capture as capture;
    use zkml_reduction::tv::f8_contract::{N_PARAMS, N_TRAINABLE_PARAMS, NANO_HYPER, OR14_REGION};
    use zkml_reduction::tv::fp32_rne_ref as rne;
    use zkml_reduction::wipe::SecretVec;

    const PARAMS: usize = N_PARAMS as usize;
    const TRAINABLE: usize = N_TRAINABLE_PARAMS as usize;
    const PADDED: usize = OR14_REGION as usize;

    fn private(path: &Path, is_directory: bool) -> Result<(), String> {
        let data = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        if data.permissions().mode() & 0o077 != 0
            || if is_directory {
                !data.is_dir()
            } else {
                !data.is_file()
            }
        {
            return Err("Nano M1 optimizer reference requires private regular inputs".into());
        }
        Ok(())
    }

    fn words(dir: &Path, name: &str) -> Result<SecretVec<u32>, String> {
        let path = dir.join(format!("{name}.bin"));
        private(&path, false)?;
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() != 4 * PARAMS as u64 {
            return Err(format!("Nano M1 {name} has the wrong shape"));
        }
        let mut out = SecretVec::new(vec![0; PARAMS]);
        let mut buffer = SecretVec::new(vec![0u8; 64 * 1024]);
        for chunk in out.chunks_mut(buffer.len() / 4) {
            let bytes = &mut buffer[..4 * chunk.len()];
            file.read_exact(bytes).map_err(|e| e.to_string())?;
            for (word, raw) in chunk.iter_mut().zip(bytes.chunks_exact(4)) {
                *word = u32::from_le_bytes(raw.try_into().unwrap());
            }
        }
        Ok(out)
    }

    fn update(
        w: u32,
        m: u32,
        v: u32,
        g: u32,
        clip: u32,
        h: &rne::AdamHyper,
    ) -> Result<[u32; 3], rne::Refusal> {
        use rne::{add, div, mul, sqrt};
        let g = mul(g, clip)?;
        let w1 = mul(h.wdfac, w)?;
        let m1 = add(mul(h.b1, m)?, mul(h.omb1, g)?)?;
        let v1 = add(mul(h.b2, v)?, mul(h.omb2, mul(g, g)?)?)?;
        let denom = add(div(sqrt(v1)?, h.bc2s)?, h.eps)?;
        let w2 = add(w1, mul(h.negstep, div(m1, denom)?)?)?;
        Ok([w2, m1, v1])
    }

    fn replay(inputs: &Path, gradients: &Path, output: &Path) -> Result<(), String> {
        private(inputs, true)?;
        private(gradients, true)?;
        let w = words(inputs, "inputs.masters")?;
        let m = words(inputs, "inputs.moment1")?;
        let v = words(inputs, "inputs.moment2")?;
        let grad = words(gradients, "optimizer.gradient")?;
        if w[TRAINABLE..].iter().any(|&word| word != rne::ONE)
            || m[TRAINABLE..]
                .iter()
                .chain(&v[TRAINABLE..])
                .chain(&grad[TRAINABLE..])
                .any(|&word| word != 0)
        {
            return Err("inputs differ from Nano's frozen RMSNorm gains".into());
        }
        let [lr, wd, b1, b2, eps, max_norm, clip_eps] = NANO_HYPER;
        let hyper = rne::adam_hyper(1, lr, wd, b1, b2, eps)
            .map_err(|e| format!("AdamW hyperparameters: {e:?}"))?;
        let norm = rne::sq_tree_sum(&grad, rne::NORM_TREE_LOG)
            .map_err(|e| format!("gradient norm: {e:?}"))?;
        let clip = rne::clip_tail(norm, max_norm, clip_eps)
            .map_err(|e| format!("gradient clipping: {e:?}"))?
            .c;
        let mut next = SecretVec::new(vec![[0u32; 3]; PADDED]);
        next[..TRAINABLE]
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(i, out)| {
                *out = update(w[i], m[i], v[i], grad[i], clip, &hyper)
                    .map_err(|e| format!("AdamW row {i}: {e:?}"))?;
                Ok::<_, String>(())
            })?;
        for (i, row) in next[TRAINABLE..PARAMS].iter_mut().enumerate() {
            let i = i + TRAINABLE;
            *row = [w[i], m[i], v[i]];
        }
        capture::start(output)?;
        capture::u32s("optimizer.norm_squared", &[1], &[norm])?;
        capture::u32s("optimizer.clip", &[1], &[clip])?;
        let mut column = SecretVec::new(vec![0u32; PADDED]);
        for (index, name) in [
            "optimizer.weight_out",
            "optimizer.moment1_out",
            "optimizer.moment2_out",
        ]
        .into_iter()
        .enumerate()
        {
            for (word, row) in column.iter_mut().zip(next.iter()) {
                *word = row[index];
            }
            capture::u32s(name, &[PADDED], &column)?;
        }
        capture::finish(None)
    }

    pub fn main() -> Result<(), String> {
        let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
        let [inputs, gradients, output] = args.as_slice() else {
            return Err(
                "usage: tv_nano_m1_optimizer_reference INPUT_TRACE GRADIENT_TRACE NEW_OUTPUT_TRACE"
                    .into(),
            );
        };
        replay(inputs, gradients, output)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use zkml_reduction::tv::opt_lean_ref::{ParamIn, StepIn, pack_param_record};

        #[test]
        fn cpu_update_matches_the_packed_nano_words() {
            let [lr, wd, b1, b2, eps, ..] = NANO_HYPER;
            let hyper = rne::adam_hyper(1, lr, wd, b1, b2, eps).unwrap();
            for (w, m, v, g, c) in [
                (0.75f32, 0.0f32, 0.0f32, 0.125f32, 1.0f32),
                (-1.25, 0.02, 0.04, -0.75, 0.25),
                (0.0, -0.0, 0.0, -0.0, 1.0),
                (f32::from_bits(1), 0.0, 0.0, f32::from_bits(3), 1.0),
            ] {
                let (w, m, v, g, c) = (
                    w.to_bits(),
                    m.to_bits(),
                    v.to_bits(),
                    g.to_bits(),
                    c.to_bits(),
                );
                let packed = pack_param_record(
                    &ParamIn {
                        w,
                        m,
                        v,
                        g,
                        dmask: true,
                    },
                    &StepIn { hyper, c, s_t: 0 },
                )
                .unwrap();
                let got = update(w, m, v, g, c, &hyper).unwrap();
                assert_eq!(
                    got.map(u64::from),
                    [
                        packed.atoms.w_next,
                        packed.atoms.m_next,
                        packed.atoms.v_next
                    ]
                );
            }
        }
    }
}

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    let run = unix::main();
    #[cfg(not(unix))]
    let run: Result<(), String> = Err("Nano M1 reference requires Unix private files".into());
    match run {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Nano M1 optimizer reference refused: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
