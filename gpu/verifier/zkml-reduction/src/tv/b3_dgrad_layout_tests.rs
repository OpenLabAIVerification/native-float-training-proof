use std::collections::BTreeSet;

use super::b3_gemm_ver::{
    B3GemmKind, B3OperandSrc, B3OutSlot, mr14_weight_offset, nano_layer_b3_weight_words,
    nano_layer_gemm_table,
};
use super::f8_contract::{N_LAYERS, ORACLE_LAYER_MAIN, TensorKind};
use super::layer_bwd_oracle::{CastSite, FixedShape, FixedSite, Grid, NormSite};
use super::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

#[test]
fn all_layer_dgrads_follow_the_backward_graph_and_oracle_layout() {
    use CastSite::*;
    use NormSite::*;

    let projections = [
        // Name, incoming cast, committed weight, destination normalization leg.
        ("gh", L1, TensorKind::Down, N1, 0, 10),
        ("gn_a", L3, TensorKind::Gate, N2N3, 0, 8),
        ("gn_b", L5, TensorKind::Up, N2N3, 1, 8),
        ("gavn", L8, TensorKind::Wo, N6, 0, 8),
        ("gn1_q", L16, TensorKind::Wq, N12N14, 0, 8),
        ("gn1_k", L18, TensorKind::Wk, N12N14, 1, 8),
        ("gn1_v", L20, TensorKind::Wv, N12N14, 2, 8),
    ];
    let attention = [
        // GQA shares K and V. Q and transposed probabilities are per head.
        ("gp", L10, L29, N7, 0, 8),
        ("gqr", L14, L27, N9, 0, 6),
        ("gkr", L15, L28, N10, 2, 6),
        ("gv", L13, L11, N11, 2, 6),
    ];
    let mut count = 0;
    for layer in 0..N_LAYERS as u32 {
        let layout = layers_b3_layout_ops(layer, &[1; 1024], [6, 5]).unwrap();
        let specs = nano_layer_gemm_table(layer);
        let check = |name, a, norm, leg, log_n| {
            let spec = specs
                .iter()
                .find(|s| s.name == format!("l{layer}.{name}"))
                .unwrap();
            assert_eq!(spec.op_a, B3OperandSrc::LayerCast { layer, site: a });
            assert_eq!(spec.log_n, log_n);
            assert_eq!(spec.log_m, 8);
            let group = layout.norms.iter().find(|g| g.site == norm).unwrap();
            let log_size = group.shape.k() as u32;
            assert_eq!(
                spec.out_slot,
                B3OutSlot::LayerNorm {
                    layer,
                    site: norm,
                    leg,
                    log_size
                }
            );
            let terms = &group.legs[leg as usize].n;
            assert_eq!(terms.len(), 1);
            assert_eq!(terms[0].0, 1);
            let [col] = terms[0].1.as_slice() else {
                panic!("{name}: one normalization input")
            };
            assert_eq!((col.oracle, col.log_size), (ORACLE_LAYER_MAIN, log_size));
            assert_eq!(col.offset % (1 << log_size), 0);
            let cast = layout.casts.iter().find(|c| c.site == a).unwrap();
            assert_eq!(cast.shape.rbits, spec.log_m + spec.log_batch);
            assert_eq!((cast.shape.n_c, cast.shape.bk), (spec.tile_log, spec.bk()));
            assert!(matches!(cast.grid, Grid::Atom(_, _)));
            spec
        };
        let mut outputs = BTreeSet::new();
        for (name, a, weight, norm, leg, log_n) in projections {
            let spec = check(name, a, norm, leg, log_n);
            assert_eq!(spec.kind, B3GemmKind::DgradDeg3);
            assert_eq!(
                spec.op_b,
                B3OperandSrc::Mr14Weight {
                    kind: weight,
                    layer,
                    unemb: false,
                    k_major: false
                }
            );
            assert_eq!(spec.log_batch, 0);
            assert_eq!(
                mr14_weight_offset(weight, layer, false).unwrap().1,
                spec.log_k + log_n
            );
            assert!(outputs.insert(spec.out_slot.slot_key()));
        }
        for (name, a, b, norm, log_b_batch, log_n) in attention {
            let spec = check(name, a, norm, 0, log_n);
            assert_eq!(spec.kind, B3GemmKind::DgradDeg4);
            assert_eq!(spec.op_b, B3OperandSrc::LayerCast { layer, site: b });
            assert_eq!(
                (spec.log_batch, spec.log_b_batch, spec.out_block_bits),
                (2, log_b_batch, 1)
            );
            let cast = layout.casts.iter().find(|c| c.site == b).unwrap();
            assert_eq!(cast.shape.rbits, log_n + log_b_batch);
            assert_eq!((cast.shape.n_c, cast.shape.bk), (spec.tile_log, spec.bk()));
            for head in 0..4 {
                for query in [0, 127, 128, 255] {
                    let row = (query / 128 * 4 + head) * 128 + query % 128;
                    assert_eq!(spec.out_slot_index(head, query, 3), (row << log_n) + 3);
                }
            }
            assert!(outputs.insert(spec.out_slot.slot_key()));
        }
        assert_eq!(
            specs.iter().filter(|s| !s.kind.is_wgrad()).count(),
            outputs.len()
        );
        count += outputs.len();

        // The fixed RMSNorm VJP arms consume each corresponding forward
        // quantized operand's frac separately. Their U inputs are frac-14
        // row-scale integers, and N is the backward dot on that operand.
        for (site, frac) in [(FixedSite::Vjp4, 6), (FixedSite::Vjp15, 5)] {
            let fixed = layout.fixed.iter().find(|f| f.site == site).unwrap();
            assert_eq!(
                fixed.shape,
                FixedShape::Vjp {
                    k: 8,
                    op_frac: frac
                }
            );
            let u = fixed.u.unwrap();
            assert_eq!((u.oracle, u.log_size), (ORACLE_LAYER_MAIN, 8));
            assert_eq!((fixed.n.oracle, fixed.n.log_size), (ORACLE_LAYER_MAIN, 8));
            assert_ne!(u.offset, fixed.n.offset);
        }
    }
    assert_eq!(count, 88);
}

#[test]
fn checkpoint_weights_reorder_to_nonsymmetric_b3_operands() {
    for layer in 0..N_LAYERS as u32 {
        let specs = nano_layer_gemm_table(layer);
        for spec in specs.iter().filter(|s| s.kind == B3GemmKind::DgradDeg3) {
            let B3OperandSrc::Mr14Weight { kind, .. } = spec.op_b else {
                panic!("projection needs a committed weight")
            };
            let out = 1usize << spec.log_k;
            let input = 1usize << spec.log_n;
            let pattern =
                |i: usize, j: usize| 0x3f00_0000 | (layer << 20) | ((i * input + j) as u32);
            let mut masters = vec![0; out * input];
            for i in 0..out {
                for j in 0..input {
                    let index = if kind == TensorKind::Wq {
                        // Q has four contiguous 64-channel head groups with
                        // each head's source channels outside its 64 outputs.
                        let head = i / 64;
                        head * input * 64 + j * 64 + i % 64
                    } else {
                        // Other training weights are input-major.
                        j * out + i
                    };
                    masters[index] = pattern(i, j);
                }
            }
            let host = nano_layer_b3_weight_words(spec, &masters).unwrap();
            for i in 0..out {
                for j in 0..input {
                    assert_eq!(host[i * input + j], pattern(i, j));
                }
            }
        }
    }
}
