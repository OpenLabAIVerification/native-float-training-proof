//! Canonical CPU words for each tensor exported by the B.3 device witness.

use super::{B3Trace, CastTrace, Dims, FwdWitness, LegTrace, NormTrace};
use crate::tv::bwd_e4m3_ref::{BLOCK, div_2p24, up_lo};
use crate::wipe::SecretVec;

fn cast_words<'a>(casts: &'a [CastTrace], site: &str) -> Result<&'a [i64], String> {
    casts
        .iter()
        .find(|cast| cast.site == site)
        .map(|cast| &cast.w[..])
        .ok_or_else(|| format!("Nano backward reference: missing cast {site}"))
}

fn leg<'a>(norms: &'a [NormTrace], site: &str, index: usize) -> Result<&'a LegTrace, String> {
    norms
        .iter()
        .find(|group| group.site == site)
        .and_then(|group| group.legs.get(index))
        .ok_or_else(|| format!("Nano backward reference: missing leg {site}/{index}"))
}

fn narrow(words: &[i128]) -> Result<SecretVec<i64>, String> {
    let mut out = SecretVec::with_capacity(words.len());
    for &word in words {
        out.push(
            i64::try_from(word)
                .map_err(|_| "Nano backward reference: a signed word exceeds i64")?,
        );
    }
    Ok(out)
}

fn unstack(leg: &LegTrace, heads: usize) -> Result<SecretVec<i64>, String> {
    if heads == 0 || !leg.rows.is_multiple_of(heads * BLOCK) || leg.n.len() != leg.rows * leg.cols {
        return Err("Nano backward reference: malformed stacked attention leg".into());
    }
    let mut out = SecretVec::with_capacity(leg.n.len());
    for head in 0..heads {
        for block in 0..leg.rows / (heads * BLOCK) {
            let first = (block * heads + head) * BLOCK * leg.cols;
            for &word in &leg.n[first..first + BLOCK * leg.cols] {
                out.push(
                    i64::try_from(word)
                        .map_err(|_| "Nano backward reference: an attention word exceeds i64")?,
                );
            }
        }
    }
    Ok(out)
}

fn head_probabilities(witness: &FwdWitness) -> Result<SecretVec<i64>, String> {
    let Dims { s, v, .. } = witness.dims;
    if v == 0 || witness.ce_exp.len() != s * v {
        return Err("Nano backward reference: loss numerator geometry differs".into());
    }
    let mut out = SecretVec::with_capacity(witness.ce_exp.len());
    // The device retains pre-mask probabilities for its diagnostic output.
    // The authenticated division numerator and denominator below use the
    // proof's dummy row when the loss is masked.
    for row in witness.ce_exp.chunks_exact(v) {
        let d = row
            .iter()
            .try_fold(0u64, |sum, &e| sum.checked_add(e))
            .ok_or("Nano backward reference: loss denominator overflow")?;
        for &e in row {
            out.push(div_2p24(e, d).map_err(|e| format!("Nano backward reference: {e:?}"))? as i64);
        }
    }
    Ok(out)
}

impl B3Trace {
    /// Visit all device-witness tensors one at a time in their stored word
    /// order. Unsigned device words use their bit-equivalent `i64` encoding,
    /// matching the device capture API. Build this trace and the supplied
    /// forward witness from the same execution.
    pub fn visit_device_words(
        &self,
        witness: &FwdWitness,
        mut visit: impl FnMut(&str, &[i64]) -> Result<(), String>,
    ) -> Result<(), String> {
        let Dims {
            s,
            d,
            h,
            kv,
            layers,
            ..
        } = self.dims;
        if self.dims != witness.dims
            || kv != 1
            || self.layers.len() != layers
            || witness.layers.len() != layers
        {
            return Err("Nano backward reference: trace and forward geometry differ".into());
        }
        let head = &self.head;
        visit("head.dl", cast_words(&head.casts, "H2")?)?;
        visit("head.p", &head_probabilities(witness)?)?;
        for (name, words) in [("head.div_e", head.e()), ("head.div_d", head.d())] {
            let signed = SecretVec::new(words.iter().map(|&word| word as i64).collect());
            visit(name, &signed)?;
        }
        let hn1 = head
            .hn1
            .legs
            .first()
            .ok_or("Nano backward reference: missing HN1 input")?;
        visit("head.HN1", &narrow(&hn1.n)?)?;
        let embedding = self
            .grads
            .iter()
            .find(|grad| grad.name == "embedding")
            .ok_or("Nano backward reference: missing embedding gradient")?;
        visit("head.g_dU", &embedding.n)?;
        let scatter = embedding
            .scatter
            .as_ref()
            .ok_or("Nano backward reference: missing embedding scatter")?;
        visit("emb.scatter", &scatter.0)?;

        for (layer, trace) in self.layers.iter().enumerate() {
            if trace.layer != layer {
                return Err("Nano backward reference: layers are out of order".into());
            }
            let name = |part: &str| format!("l{layer}.{part}");
            for (part, site, index) in [
                ("N1", "N1", 0),
                ("N2", "N2+N3", 0),
                ("N3", "N2+N3", 1),
                ("N6", "N6", 0),
                ("N12", "N12+N13+N14", 0),
                ("N13", "N12+N13+N14", 1),
                ("N14", "N12+N13+N14", 2),
                ("N1b", "N1b", 0),
                ("N4.n", "N4+N5", 0),
                ("N15.n", "N15+N16", 0),
            ] {
                visit(&name(part), &narrow(&leg(&trace.norms, site, index)?.n)?)?;
            }
            for site in ["N7", "N9", "N10", "N11"] {
                visit(&name(site), &unstack(leg(&trace.norms, site, 0)?, h)?)?;
            }
            for (part, gradient) in [
                ("g_q", "wq"),
                ("g_k", "wk"),
                ("g_v", "wv"),
                ("g_o", "wo"),
                ("g_gate", "w_gate"),
                ("g_up", "w_up"),
                ("g_down", "w_down"),
            ] {
                let gradient_name = name(gradient);
                let gradient = self
                    .grads
                    .iter()
                    .find(|grad| grad.name == gradient_name)
                    .ok_or_else(|| {
                        format!("Nano backward reference: missing gradient {gradient_name}")
                    })?;
                visit(&name(part), &gradient.n)?;
            }
            let low = SecretVec::new(
                witness.layers[layer]
                    .up
                    .iter()
                    .map(|&word| up_lo(word) as i64)
                    .collect(),
            );
            visit(&name("u_lo"), &low)?;
            for (part, site) in [
                ("ga", "L3"),
                ("gb", "L5"),
                ("gattn", "L8"),
                ("gqp", "L16"),
                ("gkp", "L18"),
            ] {
                visit(&name(part), cast_words(&trace.casts, site)?)?;
            }
            for (site, vjp) in [("N4", &trace.vjp4), ("N15", &trace.vjp15)] {
                visit(&name(&format!("{site}.dot")), &narrow(&vjp.dot)?)?;
                visit(&name(&format!("{site}.d1")), &vjp.d1)?;
                visit(&name(&format!("{site}.coef2")), &vjp.coef2)?;
            }
            if layer > 0 {
                visit(
                    &name("gx"),
                    cast_words(&self.layers[layer - 1].casts, "L1")?,
                )?;
            } else {
                let channel_major = cast_words(&head.casts, "H6")?;
                if channel_major.len() != d * s {
                    return Err(
                        "Nano backward reference: embedding gradient geometry differs".into(),
                    );
                }
                let mut token_major = SecretVec::with_capacity(channel_major.len());
                for token in 0..s {
                    for channel in 0..d {
                        token_major.push(channel_major[channel * s + token]);
                    }
                }
                visit(&name("gx"), &token_major)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::bwd_e4m3_ref::{
        RecipeVer, RunOpts, Step, run_b3_backward_traced, synth_fwd_witness_for,
    };
    use std::collections::BTreeSet;

    #[test]
    fn cpu_device_inventory_includes_pre_mask_q24_and_proof_dummy_row() {
        let dims = Dims::MICRO;
        let mut witness =
            synth_fwd_witness_for(dims, 0xB3_1B00_0001, Step::One, RecipeVer::V2_6).unwrap();
        let last = (dims.s - 1) * dims.v;
        witness.ce_exp[last..].fill(0);
        witness.ce_exp[last + 1] = 2;
        witness.ce_exp[last + 2] = 1;
        let (_, trace) = run_b3_backward_traced(&witness, RunOpts::default()).unwrap();
        let mut names = BTreeSet::new();
        trace
            .visit_device_words(&witness, |name, words| {
                assert!(names.insert(name.to_owned()), "duplicate tensor {name}");
                assert!(!words.is_empty(), "empty tensor {name}");
                match name {
                    "head.p" => assert_eq!(words[last..last + 3], [0, 11_184_811, 5_592_405]),
                    "head.div_e" => assert_eq!(words[last..last + 3], [1, 0, 0]),
                    "head.div_d" => assert_eq!(words[dims.s - 1], 1),
                    "head.dl" => assert!(words[last..].iter().all(|&word| word == 0)),
                    _ => (),
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(names.len(), 7 + 34 * dims.layers);
        assert!(
            ["head.p", "head.div_e", "head.div_d", "head.dl"]
                .iter()
                .all(|name| names.contains(*name))
        );
    }
}
