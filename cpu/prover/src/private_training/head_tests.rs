//! Actual original CPU producer fixtures; the original training proof is NOT used
//! as a privacy fallback. The decoder remains external to this head slice.
use super::{head as producer, indexed_embedding};
use crate::adamw_native_training::actual_original_driver::{self as original, Fixture};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use crate::resident::model::train_sound as training;
use ark_ff::{Field, One, Zero};
use zkml_reduction::private_training::head as shared;
use zkml_reduction::private_training::head_probability_circuit::{self as probability, Profile};
use zkml_reduction::private_training::token_binding_circuit::{LabelRule, Shape};
use zkml_reduction::wide_exp::WideExpConfig;

fn profile() -> Profile {
    Profile {
        sequence: 4,
        logical_vocab: 4,
        storage_vocab: 4,
        config: WideExpConfig {
            digit_bits: 8,
            num_digits: 4,
            frac_bits: 21,
            out_frac_bits: 30,
        },
    }
}
fn capture(repeated: bool) -> (Fixture, original::Prepared) {
    let mut f = Fixture::initial();
    if repeated {
        f.ids = vec![1, 1, 3, 1];
        f.x0 = f
            .ids
            .iter()
            .flat_map(|&id| {
                f.emb[id * 4..(id + 1) * 4]
                    .iter()
                    .map(|x| x.to_field::<B>())
            })
            .collect();
    }
    let p = original::prepare(&f);
    (f, p)
}
struct Data {
    tokens: Vec<u32>,
    labels: Vec<u32>,
    embedding: Vec<B>,
    input: Vec<B>,
    upstream: Vec<B>,
    scatter: Vec<B>,
    probabilities: Vec<B>,
    delta: Vec<B>,
    normalized: Vec<B>,
    logits: Vec<B>,
    grad_normalized: Vec<B>,
    head_gradient: Vec<B>,
    tied_gradient: Vec<B>,
}
impl Data {
    fn inputs(&self) -> producer::Inputs<'_> {
        producer::Inputs {
            indexed: indexed_embedding::Inputs {
                tokens: &self.tokens,
                labels: &self.labels,
                embedding: &self.embedding,
                input: &self.input,
                upstream: &self.upstream,
                scatter: &self.scatter,
                probabilities: &self.probabilities,
                logit_gradient: &self.delta,
            },
            normalized: &self.normalized,
            logits: &self.logits,
            grad_normalized: &self.grad_normalized,
            head_gradient: &self.head_gradient,
            tied_gradient: &self.tied_gradient,
        }
    }
    fn original(repeated: bool) -> Self {
        let (f, p) = capture(repeated);
        assert_eq!(
            p.hb.tables.cfg,
            profile().config,
            "fixed approved DEVELOPMENT fixture profile changed"
        );
        let probabilities = probability::probability_values(&profile(), &p.fwd.logits).unwrap();
        let (_, exp, den) = training::lm_head_wide_exp(&p.fwd.logits, 4, 4);
        let inv = B::from(1u64 << 20).inverse().unwrap();
        let expected: Vec<B> = exp
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                B::from(crate::stark::requant_ext::round_div_i128(
                    x * (1i128 << 20),
                    den[i / 4] as i128,
                ) as u64)
                    * inv
            })
            .collect();
        assert_eq!(probabilities, expected);
        let mut scatter = vec![B::zero(); 16];
        for (i, &id) in f.ids.iter().enumerate() {
            for d in 0..4 {
                scatter[id * 4 + d] += p.bwd[0].grad_x_h[i * 4 + d]
            }
        }
        Self {
            tokens: f.ids.iter().map(|&id| id as u32).collect(),
            labels: f.ids.iter().map(|&id| id as u32).collect(),
            embedding: f.emb.iter().map(|x| x.to_field::<B>()).collect(),
            input: f.x0,
            upstream: p.bwd[0].grad_x_h.clone(),
            scatter,
            probabilities,
            delta: p.hb.grad_logits_prod.clone(),
            normalized: p.fwd.nf.clone(),
            logits: p.fwd.logits.clone(),
            grad_normalized: p.hb.grad_nf.clone(),
            head_gradient: p.hb.grad_w_unemb.clone(),
            tied_gradient: p.gradients[0].clone(),
        }
    }
    /// Declared provisional FIELD mean next-token relation, NOT a claim that the
    /// original producer uses shifted labels or that its decoder was re-executed.
    fn shifted(repeated: bool) -> Self {
        let mut d = Self::original(repeated);
        d.labels = d.tokens[1..].to_vec();
        let inv = B::from(3u64).inverse().unwrap();
        d.delta.fill(B::zero());
        for i in 0..3 {
            for v in 0..4 {
                d.delta[i * 4 + v] = (d.probabilities[i * 4 + v]
                    - B::from(u64::from(v == d.labels[i] as usize)))
                    * inv
            }
        }
        d.grad_normalized.fill(B::zero());
        d.head_gradient.fill(B::zero());
        for i in 0..4 {
            for k in 0..4 {
                for v in 0..4 {
                    d.grad_normalized[i * 4 + k] += d.delta[i * 4 + v] * d.embedding[v * 4 + k];
                    d.head_gradient[k * 4 + v] += d.normalized[i * 4 + k] * d.delta[i * 4 + v]
                }
            }
        }
        for v in 0..4 {
            for k in 0..4 {
                d.tied_gradient[v * 4 + k] = d.scatter[v * 4 + k] + d.head_gradient[k * 4 + v]
            }
        }
        d
    }
    fn check_host(&self, shifted: bool) {
        probability::compile(&profile(), &self.logits, &self.probabilities)
            .unwrap()
            .circuit
            .check()
            .unwrap();
        for i in 0..4 {
            for v in 0..4 {
                assert_eq!(
                    self.logits[i * 4 + v],
                    (0..4)
                        .map(|d| self.normalized[i * 4 + d] * self.embedding[v * 4 + d])
                        .sum::<B>()
                )
            }
        }
        for i in 0..4 {
            for d in 0..4 {
                assert_eq!(
                    self.grad_normalized[i * 4 + d],
                    (0..4)
                        .map(|v| self.delta[i * 4 + v] * self.embedding[v * 4 + d])
                        .sum::<B>()
                )
            }
        }
        for d in 0..4 {
            for v in 0..4 {
                assert_eq!(
                    self.head_gradient[d * 4 + v],
                    (0..4)
                        .map(|i| self.normalized[i * 4 + d] * self.delta[i * 4 + v])
                        .sum::<B>()
                );
                assert_eq!(
                    self.tied_gradient[v * 4 + d],
                    self.scatter[v * 4 + d] + self.head_gradient[d * 4 + v]
                );
            }
        }
        let inv = if shifted {
            B::from(3u64).inverse().unwrap()
        } else {
            B::one()
        };
        for i in 0..4 {
            for v in 0..4 {
                let expected = if shifted && i == 3 {
                    B::zero()
                } else {
                    (self.probabilities[i * 4 + v]
                        - B::from(u64::from(self.labels[i] as usize == v)))
                        * inv
                };
                assert_eq!(self.delta[i * 4 + v], expected)
            }
        }
    }
}
#[test]
fn private_head_original_profile_and_probability_probe() {
    for repeated in [false, true] {
        Data::original(repeated).check_host(false);
    }
}
#[test]
fn private_head_shifted_field_mean_fixture() {
    for repeated in [false, true] {
        Data::shifted(repeated).check_host(true);
    }
}

#[test]
#[ignore = "generates sequential real private proofs; run explicitly with four worker threads"]
fn private_head_saved_original_and_shifted_proofs() {
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    let out = std::env::var_os("PRIVATE_HEAD_OUTPUT").expect("explicit output directory required");
    let out = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    for (repeated, shifted, name) in [
        (false, false, "ordinary-original"),
        (true, false, "repeated-original"),
        (true, true, "repeated-shifted-field-mean"),
    ] {
        let data = if shifted {
            Data::shifted(repeated)
        } else {
            Data::original(repeated)
        };
        data.check_host(shifted);
        let input = data.inputs();
        let start = Instant::now();
        let roots = producer::commit(&input).unwrap();
        let commit_s = start.elapsed().as_secs_f64();
        let shape = Shape {
            sequence: 4,
            logical_vocab: 4,
            label_rule: if shifted {
                LabelRule::ShiftedNextToken
            } else {
                LabelRule::RowAligned
            },
        };
        let st = roots.statement(shape, 2, profile(), name.as_bytes());
        let now = Instant::now();
        let mut proof = producer::prove(&st, &input, &roots).unwrap();
        let prove_s = now.elapsed().as_secs_f64();
        let now = Instant::now();
        shared::verify(&st, &proof).unwrap();
        let verify_s = now.elapsed().as_secs_f64();
        let expected = [
            1,
            1,
            3,
            1,
            1,
            2,
            if shifted { 3 } else { 2 },
            3,
            2,
            2,
            1,
            2,
            1,
        ];
        assert_eq!(roots.openings_used(), expected);
        let st_bytes = shared::statement_to_bytes(&st);
        let proof_bytes = shared::proof_to_bytes(&proof);
        std::fs::write(out.join(format!("{name}.statement.bin")), &st_bytes).unwrap();
        std::fs::write(out.join(format!("{name}.proof.bin")), &proof_bytes).unwrap();
        let decoded_st = shared::statement_from_bytes(&st_bytes).unwrap();
        let decoded_proof = shared::proof_from_bytes(&proof_bytes, shifted).unwrap();
        shared::verify(&decoded_st, &decoded_proof).unwrap();
        drop(decoded_proof);
        let mut rejections = 0;
        // Changing any authenticated source changes every child's context; no
        // prover-selected per-component statement can bypass the expected bundle.
        for role in 0..13 {
            let mut wrong = st.clone();
            let r = match role {
                0 => &mut wrong.tokens,
                1 => &mut wrong.labels,
                2 => &mut wrong.embedding,
                3 => &mut wrong.input,
                4 => &mut wrong.upstream,
                5 => &mut wrong.scatter,
                6 => &mut wrong.probabilities,
                7 => &mut wrong.logit_gradient,
                8 => &mut wrong.normalized,
                9 => &mut wrong.logits,
                10 => &mut wrong.grad_normalized,
                11 => &mut wrong.head_gradient,
                _ => &mut wrong.tied_gradient,
            };
            r.commitment.root[0] ^= 1;
            assert!(shared::verify(&wrong, &proof).is_err());
            rejections += 1;
        }
        let mut wrong = st.clone();
        wrong.context.push(0);
        assert!(shared::verify(&wrong, &proof).is_err());
        rejections += 1;
        let mut wrong = st.clone();
        wrong.probability_profile.config.frac_bits += 1;
        assert!(shared::verify(&wrong, &proof).is_err());
        rejections += 1;
        // Corrupt EACH constituent proof, restoring it without cloning the bundle.
        proof.indexed.gather.masked[2] += E::one();
        assert!(shared::verify(&st, &proof).is_err());
        proof.indexed.gather.masked[2] -= E::one();
        rejections += 1;
        proof.indexed.arithmetic.arithmetic.linear.masked_values[0] += E::one();
        assert!(shared::verify(&st, &proof).is_err());
        proof.indexed.arithmetic.arithmetic.linear.masked_values[0] -= E::one();
        rejections += 1;
        proof
            .probability
            .arithmetic_statement
            .witness
            .commitment
            .root[0] ^= 1;
        assert!(shared::verify(&st, &proof).is_err());
        proof
            .probability
            .arithmetic_statement
            .witness
            .commitment
            .root[0] ^= 1;
        rejections += 1;
        proof.forward.masked[2] += E::one();
        assert!(shared::verify(&st, &proof).is_err());
        proof.forward.masked[2] -= E::one();
        rejections += 1;
        proof.activation_backward.masked[2] += E::one();
        assert!(shared::verify(&st, &proof).is_err());
        proof.activation_backward.masked[2] -= E::one();
        rejections += 1;
        proof.weight_backward.masked[2] += E::one();
        assert!(shared::verify(&st, &proof).is_err());
        proof.weight_backward.masked[2] -= E::one();
        rejections += 1;
        proof.tied.arithmetic_statement.witness.commitment.root[0] ^= 1;
        assert!(shared::verify(&st, &proof).is_err());
        proof.tied.arithmetic_statement.witness.commitment.root[0] ^= 1;
        rejections += 1;
        shared::verify(&st, &proof).unwrap();
        let mut trailing = st_bytes.clone();
        trailing.push(0);
        assert!(shared::statement_from_bytes(&trailing).is_err());
        rejections += 1;
        let mut trailing = proof_bytes.clone();
        trailing.push(0);
        assert!(shared::proof_from_bytes(&trailing, shifted).is_err());
        rejections += 1;
        let report = serde_json::json!({"fixture":name,"sequence":4,"vocabulary":4,"features":4,"components":6,"all_source_roots":13,"actual_original_producer":!shifted,"provisional_shifted_field_mean":shifted,"fixed_public_profile":{"digit_bits":8,"num_digits":4,"frac_bits":21,"out_frac_bits":30},"commit_seconds":commit_s,"prove_seconds":prove_s,"verify_seconds":verify_s,"statement_bytes":st_bytes.len(),"proof_bytes":proof_bytes.len(),"statement_sha256":Sha256::digest(&st_bytes).iter().map(|b|format!("{b:02x}")).collect::<String>(),"proof_sha256":Sha256::digest(&proof_bytes).iter().map(|b|format!("{b:02x}")).collect::<String>(),"source_opening_counts":roots.openings_used(),"altered_claim_or_codec_rejections":rejections,"complete_training_proof":false,"scalar_loss_proof":false,"gpu_equivalence":false,"conditional_native_privacy_assumptions":true,"arithmetic_backend":"typed-SSA-GKR-with-private-LogUp-wire-consistency"});
        std::fs::write(
            out.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("PRIVATE_HEAD_RESULT {report}");
    }
}
