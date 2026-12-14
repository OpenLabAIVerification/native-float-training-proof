//! Original CPU executor captures, with the backward RECOMPUTED after the
//! declared shifted mean loss; no old row-aligned decoder gradient is reused.
use crate::adamw_native_training::actual_original_driver::{self as original, Fixture};
use crate::goldilocks::Goldilocks as B;
use crate::resident::model::train_sound as training;
use ark_ff::{Field, PrimeField, Zero};
use zkml_reduction::private_training::token_binding_circuit::LabelRule;
use zkml_reduction::private_training::{
    attention_circuit as attention, head_probability_circuit as probability, loss_circuit as loss,
    mlp_circuit as mlp, norm_circuit as norm, step_circuit as step,
};
fn vjp(x: &[B], r: &[B], g: &[B]) -> Vec<B> {
    let mut out = vec![B::zero(); 16];
    let inv = B::from(4u64).inverse().unwrap();
    for i in 0..4 {
        let dot = (0..4).map(|d| x[i * 4 + d] * g[i * 4 + d]).sum::<B>();
        let c = r[i] * r[i] * r[i] * inv * dot;
        for d in 0..4 {
            out[i * 4 + d] = r[i] * g[i * 4 + d] - c * x[i * 4 + d]
        }
    }
    out
}
pub(crate) fn pinned_profile(rule: LabelRule) -> step::Profile {
    use zkml_reduction::{stark::norm::RmsNormParams, wide_exp::WideExpConfig};
    step::Profile {
        attention: attention::Profile {
            sequence: 4,
            features: 4,
            n1_frac: 10,
            rope_out_frac: 21,
            v_pre_frac: 12,
            requant_frac: 13,
            attn_frac: 20,
            head_domain: true,
            rope: crate::rope::RopeConfig::llama(2, 2, 0),
        },
        mlp: mlp::Profile {
            sequence: 4,
            width: 4,
            ff: 2,
            private_h_scales: true,
            gate_frac: 20,
            h_frac: 25,
            h_operand_frac: 0,
            h_block: 8,
            h_block_fracs: vec![],
            x2_frac: 10,
            out_frac: 4,
            out_shift: 0,
            x3_frac: 12,
        },
        norms: std::array::from_fn(|i| norm::Profile {
            rows: 4,
            trainable_gains: false,
            params: RmsNormParams {
                n_col: 2,
                in_frac: [4, 10, 10][i],
                r_frac: [6, 6, 7][i],
                eps_magnitude: 1,
                accuracy_bits: 8,
            },
        }),
        probability: probability::Profile {
            sequence: 4,
            logical_vocab: 4,
            storage_vocab: 4,
            config: WideExpConfig {
                digit_bits: 8,
                num_digits: 4,
                frac_bits: 21,
                out_frac_bits: 30,
            },
        },
        loss: loss::Profile {
            sequence: 4,
            vocab: 4,
            label_rule: rule,
        },
    }
}
pub(crate) fn capture(repeated: bool, rule: LabelRule) -> (step::Profile, step::Trace) {
    let mut f = Fixture::initial();
    if repeated {
        f.ids = vec![1, 1, 3, 1];
        f.x0 = f
            .ids
            .iter()
            .flat_map(|&id| {
                f.emb[id * 4..(id + 1) * 4]
                    .iter()
                    .map(|q| q.to_field::<B>())
            })
            .collect();
    }
    let original::Prepared {
        mut p,
        fwd,
        hb,
        spec,
        ..
    } = original::prepare(&f);
    let probability_profile = probability::Profile {
        sequence: 4,
        logical_vocab: 4,
        storage_vocab: 4,
        config: hb.tables.cfg,
    };
    let probabilities = probability::probability_values(&probability_profile, &fwd.logits).unwrap();
    let tokens = f.ids.iter().map(|&x| B::from(x as u64)).collect::<Vec<_>>();
    let loss_profile = loss::Profile {
        sequence: 4,
        vocab: 4,
        label_rule: rule,
    };
    let le = loss::evaluate(&loss_profile, &probabilities, &tokens).unwrap();
    let mut grad_nf = vec![B::zero(); 16];
    let mut grad_head = vec![B::zero(); 16];
    let embedding = f.emb.iter().map(|q| q.to_field::<B>()).collect::<Vec<_>>();
    for i in 0..4 {
        for d in 0..4 {
            for v in 0..4 {
                grad_nf[i * 4 + d] += le.gradient[i * 4 + v] * embedding[v * 4 + d];
                grad_head[d * 4 + v] += fwd.nf[i * 4 + d] * le.gradient[i * 4 + v];
            }
        }
    }
    let grad_x3 = vjp(&fwd.x_final, &fwd.head_rf, &grad_nf);
    let sp = spec.derivative().unwrap();
    let bwd = training::model_backward(&mut p, &f.setup(), &fwd, &grad_x3, &*sp);
    let b = &bwd[0];
    let cap = &fwd.caps[0];
    let ac = &cap.attn_cap;
    let m = &cap.mlp;
    let x2 = p.materialize(&ac.x2);
    let n1 = p.materialize(&ac.n1_wide);
    let xc = p.materialize(&m.xc);
    let n2 = p.materialize(&m.normed);
    let gn2 = p.materialize(&b.mlp.grad_normed);
    let gxc = p.materialize(&b.mlp.grad_xc);
    let derived_profile = step::Profile {
        attention: attention::Profile {
            sequence: 4,
            features: 4,
            n1_frac: ac.n1_frac,
            rope_out_frac: ac.rope_out_frac,
            v_pre_frac: ac.v_pre_frac,
            requant_frac: ac.avn_frac.unwrap_or(ac.attn_frac),
            attn_frac: ac.attn_frac,
            head_domain: ac.avn_frac.is_some(),
            rope: f.rope.clone(),
        },
        mlp: mlp::Profile {
            private_h_scales: true,
            sequence: 4,
            width: 4,
            ff: 2,
            gate_frac: m.gate_frac,
            h_frac: m.h_frac,
            h_operand_frac: 0,
            h_block: m.h_op_block,
            h_block_fracs: vec![],
            x2_frac: m.xc_frac,
            out_frac: cap.out_frac,
            out_shift: 0,
            x3_frac: cap.x3_frac,
        },
        norms: [
            norm::Profile {
                rows: 4,
                params: fwd.attn_rms[0],
                trainable_gains: false,
            },
            norm::Profile {
                rows: 4,
                params: fwd.mlp_rms[0],
                trainable_gains: false,
            },
            norm::Profile {
                rows: 4,
                params: fwd.head_rms,
                trainable_gains: false,
            },
        ],
        probability: probability_profile,
        loss: loss_profile,
    };
    let profile = pinned_profile(rule);
    assert_eq!(
        format!("{profile:?}"),
        format!("{derived_profile:?}"),
        "executor no longer matches the predeclared development profile"
    );
    let mut scatter = vec![B::zero(); 16];
    for (i, &id) in f.ids.iter().enumerate() {
        for d in 0..4 {
            scatter[id * 4 + d] += b.grad_x_h[i * 4 + d]
        }
    }
    let mut tied = scatter.clone();
    for v in 0..4 {
        for d in 0..4 {
            tied[v * 4 + d] += grad_head[d * 4 + v]
        }
    }
    let gradients = vec![
        tied,
        b.attn_out.grad_wq[0].clone(),
        b.attn_out.grad_wo[0].clone(),
        b.attn_out.grad_wk[0].clone(),
        b.attn_out.grad_wv[0].clone(),
        p.materialize(&b.mlp.grad_wgate),
        p.materialize(&b.mlp.grad_wup),
        p.materialize(&b.mlp.grad_wdown),
    ];
    let attention = vec![
        f.x0.clone(),
        n1.clone(),
        x2.clone(),
        b.grad_x2_h.clone(),
        b.attn_out.grad_normed.clone(),
        f.wides[1].clone(),
        f.wides[3].clone(),
        f.wides[4].clone(),
        f.wides[2].clone(),
        gradients[1].clone(),
        gradients[3].clone(),
        gradients[4].clone(),
        gradients[2].clone(),
    ];
    let mlp = vec![
        x2,
        xc.clone(),
        n2.clone(),
        f.wides[5].clone(),
        f.wides[6].clone(),
        f.wides[7].clone(),
        p.materialize(&m.gate),
        p.materialize(&m.up),
        p.materialize(&m.silu),
        p.materialize(&m.h),
        p.materialize(&m.h_op),
        p.materialize(&m.out),
        p.materialize(&cap.out_c),
        p.materialize(&cap.x3_wide),
        fwd.x_final.clone(),
        grad_x3.clone(),
        p.materialize(&b.mlp.grad_h),
        p.materialize(&b.mlp.grad_silu),
        p.materialize(&b.mlp.grad_up),
        p.materialize(&b.mlp.silu_prime),
        p.materialize(&b.mlp.grad_gate),
        p.materialize(&b.mlp.grad_normed_g),
        gn2.clone(),
        gxc.clone(),
        b.grad_x2_h.clone(),
        gradients[5].clone(),
        gradients[6].clone(),
        gradients[7].clone(),
    ];
    let norms = [
        vec![
            f.x0.clone(),
            fwd.attn_r[0].clone(),
            n1,
            b.attn_out.grad_normed.clone(),
            b.attn_out.grad_x.clone(),
        ],
        vec![xc, fwd.mlp_rf[0].clone(), n2, gn2, gxc],
        vec![
            fwd.x_final.clone(),
            fwd.head_rf.clone(),
            fwd.nf.clone(),
            grad_nf.clone(),
            grad_x3,
        ],
    ];
    (
        profile,
        step::Trace {
            tokens,
            weights: f.wides,
            gradients,
            attention,
            mlp,
            norms,
            logits: fwd.logits,
            probabilities,
            logit_gradient: le.gradient,
            grad_normalized: grad_nf,
            head_gradient: grad_head,
            scatter,
            scalar_loss: le.loss,
        },
    )
}
pub(crate) fn capture_with_gains(repeated: bool, rule: LabelRule) -> (step::Profile, step::Trace) {
    let (mut p, mut t) = capture(repeated, rule);
    for i in 0..3 {
        p.norms[i].trainable_gains = true;
        let gain = vec![B::from(1u64); 4];
        let mut gg = vec![B::zero(); 4];
        for row in 0..4 {
            for d in 0..4 {
                gg[d] +=
                    t.norms[i][3][row * 4 + d] * t.norms[i][0][row * 4 + d] * t.norms[i][1][row];
            }
        }
        t.weights.push(gain.clone());
        t.gradients.push(gg.clone());
        t.norms[i].push(gain);
        t.norms[i].push(gg);
    }
    (p, t)
}
#[test]
fn whole_private_step_trainable_norm_gain_extension() {
    for repeated in [false, true] {
        let (p, t) = capture_with_gains(repeated, LabelRule::ShiftedNextToken);
        let c = step::compile(&p, &t).unwrap();
        c.circuit.check().unwrap();
        let chunks =
            zkml_reduction::private_training::argument::program_chunks(&c.circuit.program).unwrap();
        eprintln!(
            "PRIVATE_GKR_GAIN_SHAPE wires={} linear={} mul={} chunks={}",
            c.circuit.program.wires,
            c.circuit.program.linear.len(),
            c.circuit.program.mul.len(),
            chunks.len()
        );
        assert!(chunks.len() <= zkml_reduction::private_training::argument::MAX_CHUNKS);
        assert_eq!(c.groups.len(), 24);
        assert_eq!(t.weights.iter().map(Vec::len).sum::<usize>(), 116);
        let dummy = step::compile(&p, &step::Trace::dummy(&p).unwrap()).unwrap();
        assert_eq!(c.circuit.program, dummy.circuit.program);
        assert_eq!(c.groups, dummy.groups);
    }
}

#[test]
fn whole_private_step_actual_cpu_capture_compiles() {
    assert_eq!(
        attention::BACKWARD_PROBABILITY_FRAC,
        crate::stark::attn::faithful_ext::ATTN_P_FRAC
    );
    for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
        for repeated in [false, true] {
            let (p, t) = capture(repeated, rule);
            eprintln!("PUBLIC_DEVELOPMENT_PROFILE repeated={repeated} rule={rule:?} {p:?}");
            if let Some(folder) = std::env::var_os("PRIVATE_STEP_CAPTURE_OUTPUT") {
                let folder = std::path::PathBuf::from(folder);
                std::fs::create_dir_all(&folder).unwrap();
                let words = |v: &[B]| v.iter().map(|x| x.into_bigint().0[0]).collect::<Vec<_>>();
                let arrays = |v: &[Vec<B>]| v.iter().map(|x| words(x)).collect::<Vec<_>>();
                let name = format!(
                    "{}-{}",
                    if rule == LabelRule::ShiftedNextToken {
                        "shifted"
                    } else {
                        "row-aligned"
                    },
                    if repeated { "repeated" } else { "ordinary" }
                );
                let data = serde_json::json!({"tokens":words(&t.tokens),"weights":arrays(&t.weights),"gradients":arrays(&t.gradients),"attention":arrays(&t.attention),"mlp":arrays(&t.mlp),"norms":t.norms.iter().map(|v|arrays(v)).collect::<Vec<_>>(),"logits":words(&t.logits),"probabilities":words(&t.probabilities),"logit_gradient":words(&t.logit_gradient),"grad_normalized":words(&t.grad_normalized),"head_gradient":words(&t.head_gradient),"scatter":words(&t.scatter),"scalar_loss":t.scalar_loss.into_bigint().0[0]});
                std::fs::write(
                    folder.join(format!("{name}.public-fixture.json")),
                    serde_json::to_vec_pretty(&data).unwrap(),
                )
                .unwrap();
                use zkml_reduction::{
                    adamw_native_private_pcs::{MIN_VARIABLES, Root},
                    hash_pcs::LigeroCommitment,
                    private_training::step as shared,
                };
                let st = shared::Statement {
                    profile: p.clone(),
                    context: b"DECLASSIFIED-EXECUTOR-FIXTURE-NOT-PROOF".to_vec(),
                    roots: (0..18)
                        .map(|i| Root {
                            variables: MIN_VARIABLES,
                            commitment: LigeroCommitment::with_hiding([i; 32], true),
                        })
                        .collect(),
                };
                std::fs::write(
                    folder.join(format!("{name}.profile.bin")),
                    shared::statement_to_bytes(&st),
                )
                .unwrap();
            }
            let ac = attention::compile(
                &p.attention,
                &t.attention.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
            .unwrap();
            eprintln!(
                "ATTENTION_SHAPE {} {} CHECK {:?}",
                ac.circuit.witness.len(),
                ac.circuit.gate_count(),
                ac.circuit.check()
            );
            ac.circuit
                .check()
                .expect("actual attention forward/backward relation");
            let mc =
                mlp::compile(&p.mlp, &t.mlp.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
            eprintln!(
                "MLP_SHAPE {} {} CHECK {:?}",
                mc.circuit.witness.len(),
                mc.circuit.gate_count(),
                mc.circuit.check()
            );
            mc.circuit
                .check()
                .expect("actual MLP forward/backward relation");
            for i in 0..3 {
                let nc = norm::compile(
                    &p.norms[i],
                    &t.norms[i].iter().map(Vec::as_slice).collect::<Vec<_>>(),
                )
                .unwrap();
                eprintln!(
                    "NORM{i} {} {} CHECK {:?}",
                    nc.circuit.witness.len(),
                    nc.circuit.gate_count(),
                    nc.circuit.check()
                );
                nc.circuit.check().expect("actual RMSNorm relation");
            }
            let c = step::compile(&p, &t).unwrap();
            eprintln!(
                "WHOLE_STEP_SHAPE wires={} operations={}",
                c.circuit.witness.len(),
                c.circuit.gate_count()
            );
            c.circuit.check().unwrap();
            let dummy = step::compile(&p, &step::Trace::dummy(&p).unwrap()).unwrap();
            assert_eq!(c.circuit.program, dummy.circuit.program);
            assert_eq!(c.groups, dummy.groups);
        }
    }
}

#[test]
#[ignore = "complete private CPU training proof; sequential bounded execution"]
fn whole_private_step_saved_proofs_and_handoff() {
    use super::step as producer;
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    use zkml_reduction::private_training::step as shared;
    let out = std::path::PathBuf::from(
        std::env::var_os("PRIVATE_STEP_OUTPUT").expect("explicit evidence folder"),
    );
    std::fs::create_dir_all(&out).unwrap();
    let gains = std::env::var("PRIVATE_STEP_NORM_GAINS").as_deref() == Ok("1");
    for repeated in [false, true] {
        let name = match (repeated, gains) {
            (false, false) => "shifted-ordinary",
            (true, false) => "shifted-repeated",
            (false, true) => "shifted-ordinary-trainable-gains",
            (true, true) => "shifted-repeated-trainable-gains",
        };
        if let Ok(selected) = std::env::var("PRIVATE_STEP_CASE") {
            assert!(matches!(selected.as_str(), "ordinary" | "repeated"));
            if repeated != (selected == "repeated") {
                continue;
            }
        }
        assert!(
            !out.join(format!("{name}.proof.bin")).exists(),
            "fresh evidence folder required"
        );
        let (profile, trace) = if gains {
            capture_with_gains(repeated, LabelRule::ShiftedNextToken)
        } else {
            capture(repeated, LabelRule::ShiftedNextToken)
        };
        let compile_start = Instant::now();
        let compiled = step::compile(&profile, &trace).unwrap();
        compiled.circuit.check().unwrap();
        let compile_s = compile_start.elapsed().as_secs_f64();
        let original_wires = compiled.circuit.witness.len();
        let original_operations = compiled.circuit.gate_count();
        // Alter every parameter-gradient tensor INSIDE the approved same circuit,
        // not just a host equality check against an exported expected value.
        for name in step::weight_names(&profile) {
            let mut witness = compiled.circuit.witness.clone();
            let wire = compiled.nodes[&format!("g-{name}")][0];
            witness[wire] += B::from(1u64);
            assert!(compiled.circuit.program.check(&witness).is_err());
        }
        drop(compiled);
        let now = Instant::now();
        let roots = producer::commit(&trace).unwrap();
        let commit_s = now.elapsed().as_secs_f64();
        let st = roots.statement(profile, name.as_bytes());
        let now = Instant::now();
        let mut live = producer::prove(&st, &trace, &roots).unwrap();
        let prove_s = now.elapsed().as_secs_f64();
        assert_eq!(roots.openings_used(), vec![1; st.roots.len()]);
        // Constant authentication, all wire-read chunks, and one port-read
        // argument share this exact witness commitment's lifetime budget.
        assert_eq!(
            live.witness.witness.openings_used(),
            live.proof.extra.len() + 3
        );
        assert!(live.witness.witness.openings_used() <= 5);
        let now = Instant::now();
        shared::verify(&st, &live.proof).unwrap();
        let verify_s = now.elapsed().as_secs_f64();
        let sb = shared::statement_to_bytes(&st);
        let pb = shared::proof_to_bytes(&live.proof);
        let decoded_st = shared::statement_from_bytes(&sb).unwrap();
        let decoded_proof = shared::proof_from_bytes(&pb).unwrap();
        shared::verify(&decoded_st, &decoded_proof).unwrap();
        drop(decoded_proof);
        std::fs::write(out.join(format!("{name}.statement.bin")), &sb).unwrap();
        std::fs::write(out.join(format!("{name}.proof.bin")), &pb).unwrap();
        let mut rejected = 0;
        for role in 0..st.roots.len() {
            let mut wrong = st.clone();
            wrong.roots[role].commitment.root[0] ^= 1;
            assert!(shared::verify(&wrong, &live.proof).is_err());
            rejected += 1;
        }
        let mut wrong = st.clone();
        wrong.context.push(0);
        assert!(shared::verify(&wrong, &live.proof).is_err());
        rejected += 1;
        let mut wrong = st.clone();
        wrong.profile.loss.label_rule = LabelRule::RowAligned;
        assert!(shared::verify(&wrong, &live.proof).is_err());
        rejected += 1;
        live.proof.arithmetic_statement.witness.commitment.root[0] ^= 1;
        assert!(shared::verify(&st, &live.proof).is_err());
        live.proof.arithmetic_statement.witness.commitment.root[0] ^= 1;
        rejected += 1;
        // Each SSA/GKR kernel and each private indexed-consistency argument
        // must be authenticated, not just the final public boundary roots.
        for multiplication in [false, true] {
            let kernel = if multiplication {
                &mut live.proof.arithmetic.mul
            } else {
                &mut live.proof.arithmetic.linear
            };
            kernel.masked_values[0] += crate::goldilocks::Goldilocks2::from(1u64);
            assert!(shared::verify(&st, &live.proof).is_err());
            let kernel = if multiplication {
                &mut live.proof.arithmetic.mul
            } else {
                &mut live.proof.arithmetic.linear
            };
            kernel.masked_values[0] -= crate::goldilocks::Goldilocks2::from(1u64);
            rejected += 1;
        }
        live.proof.wire_reads.inverses.commitment.root[0] ^= 1;
        assert!(shared::verify(&st, &live.proof).is_err());
        live.proof.wire_reads.inverses.commitment.root[0] ^= 1;
        rejected += 1;
        for index in 0..live.proof.extra.len() {
            for multiplication in [false, true] {
                let kernel = if multiplication {
                    &mut live.proof.extra[index].arithmetic.mul
                } else {
                    &mut live.proof.extra[index].arithmetic.linear
                };
                kernel.masked_values[0] += crate::goldilocks::Goldilocks2::from(1u64);
                assert!(shared::verify(&st, &live.proof).is_err());
                let kernel = if multiplication {
                    &mut live.proof.extra[index].arithmetic.mul
                } else {
                    &mut live.proof.extra[index].arithmetic.linear
                };
                kernel.masked_values[0] -= crate::goldilocks::Goldilocks2::from(1u64);
                rejected += 1;
            }
            live.proof.extra[index].wire_reads.inverses.commitment.root[0] ^= 1;
            assert!(shared::verify(&st, &live.proof).is_err());
            live.proof.extra[index].wire_reads.inverses.commitment.root[0] ^= 1;
            live.proof.extra[index].statement.context.push(0);
            assert!(shared::verify(&st, &live.proof).is_err());
            live.proof.extra[index].statement.context.pop();
            rejected += 2;
        }
        if let Some(chunk) = live.proof.extra.pop() {
            assert!(shared::verify(&st, &live.proof).is_err());
            live.proof.extra.push(chunk);
            rejected += 1;
        }
        live.proof.port_reads.inverses.commitment.root[0] ^= 1;
        assert!(shared::verify(&st, &live.proof).is_err());
        live.proof.port_reads.inverses.commitment.root[0] ^= 1;
        rejected += 1;
        live.proof.ports.commitment.root[0] ^= 1;
        assert!(shared::verify(&st, &live.proof).is_err());
        live.proof.ports.commitment.root[0] ^= 1;
        rejected += 1;
        for j in 0..live.proof.joins.len() {
            live.proof.joins[j].responses[0].mask_root[0] ^= 1;
            assert!(shared::verify(&st, &live.proof).is_err());
            live.proof.joins[j].responses[0].mask_root[0] ^= 1;
            rejected += 1;
        }
        live.proof.joins.swap(0, 1);
        assert!(shared::verify(&st, &live.proof).is_err());
        live.proof.joins.swap(0, 1);
        rejected += 1;
        shared::verify(&st, &live.proof).unwrap();
        let mut extra = sb.clone();
        extra.push(0);
        assert!(shared::statement_from_bytes(&extra).is_err());
        let mut extra = pb.clone();
        extra.push(0);
        assert!(shared::proof_from_bytes(&extra).is_err());
        rejected += 2;
        let hex = |bytes: &[u8]| {
            Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let chunk_operations = std::iter::once(live.proof.arithmetic_statement.operations)
            .chain(live.proof.extra.iter().map(|c| c.statement.operations))
            .collect::<Vec<_>>();
        let total_operations = chunk_operations.iter().sum::<usize>();
        assert_eq!(
            total_operations,
            original_operations + live.proof.extra.len()
        );
        let report = serde_json::json!({"arithmetic_chunks":chunk_operations.len(),"chunk_operations":chunk_operations,"fixture":name,"sequence":4,"width":4,"mlp_width":2,"vocabulary":4,"parameter_tensors":trace.weights.len(),"unique_parameters":trace.weights.iter().map(Vec::len).sum::<usize>(),"supervised_targets":3,"forward_and_backward_executor":"original CPU producer, decoder backward recomputed from declared rounded shifted-loss surrogate","original_numeric_profile_pinned_before_inputs":true,"adaptive_mlp_scales_private":true,"scalar_loss_relation":"provisional clamped Q30 eight-term logarithm approximation","gradient_mean":"signed Q20 nearest rounding by3 before field embedding","all_gradients_proved":true,"all_direct_tensor_roots_bound":true,"direct_tensor_root_count":st.roots.len(),"source_opening_counts":roots.openings_used(),"arithmetic_witness_openings":live.witness.witness.openings_used(),"original_wires":original_wires,"original_operations":original_operations,"final_wires":live.proof.arithmetic_statement.wires,"final_operations":total_operations,"compile_seconds":compile_s,"commit_seconds":commit_s,"prove_seconds":prove_s,"verify_seconds":verify_s,"statement_bytes":sb.len(),"proof_bytes":pb.len(),"statement_sha256":hex(&sb),"proof_sha256":hex(&pb),"altered_claim_or_codec_rejections":rejected,"gradient_tensor_mutation_rejections":trace.weights.len(),"stock_gpu_equivalence":false,"optimizer_included":false,"trainable_norm_gains_included":gains,"conditional_native_security_assumptions":true,"arithmetic_backend":"typed-SSA-GKR-with-private-LogUp-wire-consistency","private_ports_openings":live.ports.openings_used()});
        std::fs::write(
            out.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("WHOLE_PRIVATE_STEP_RESULT {report}");
    }
}
