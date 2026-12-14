//! Honest CPU fixture for the real Nano l0.gh commitment geometry.

#![cfg(all(feature = "field_k3", feature = "test-support"))]

use ark_ff::{Field, Zero};
use zkml_proto::tv::b3_gemm_gpu::{
    B3GemmMasks, B3GemmWitness, build_o2_y2_cells, prove_b3_gemm_unit,
};
use zkml_reduction::fasr_next::field::{B, embed_i128};
use zkml_reduction::fasr_next::msc::check_rows;
use zkml_reduction::goldilocks::{Ext as E, lift};
use zkml_reduction::tv::b3_gemm_ver::{
    B3M0Placement, CellRegions, home_value, nano_layer_b3_weight_words,
};
use zkml_reduction::tv::b3_l0_gh::{GH_BR14_HOME, GhContext, GhLayout};
use zkml_reduction::tv::bwd_e4m3_ref::{CastIn, WeightView, cast_e4m3, e4m3_m0, weight_frac};
use zkml_reduction::tv::deg5_zc::eq_table;
use zkml_reduction::tv::f8_contract::{
    Mr14Layout, ORACLE_BR14, ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN, ORACLE_MR14, TensorKind,
};
use zkml_reduction::tv::layer_bwd_oracle::{CastSite, LCol, LayerBwdMap, NormSite};
use zkml_reduction::tv::m1_bwd_chain::layers_b3::{LAYERS_B3_THREE_LIMB, layers_b3_layout};

#[test]
fn l0_gh_matches_the_mr14_down_l1_and_n1_slots() {
    const ROWS: usize = 256;
    const INPUT: usize = 1024;
    const OUTPUT: usize = 256;
    let base = LayerBwdMap::nano(0, LAYERS_B3_THREE_LIMB, 12).unwrap();
    let n_denom = 1 << base.shapes.div.unwrap().row_bits;
    let layer = layers_b3_layout(0, &vec![1; n_denom]).unwrap();

    // Training-order MR14 down weights are [input, output]. Two different
    // output coordinates per input expose the transposition in the reference.
    let coordinate = |j: usize| ((3 * j + 11) % OUTPUT, (7 * j + 65) % OUTPUT);
    let mut masters = vec![0u32; INPUT * OUTPUT];
    for j in 0..INPUT {
        let (a, b) = coordinate(j);
        masters[j * OUTPUT + a] = (((j % 13 + 1) as f32) * 0.03125).to_bits();
        masters[j * OUTPUT + b] = (-((j % 7 + 1) as f32) * 0.125).to_bits();
    }
    let frac = weight_frac(&masters).unwrap() as u32;
    let layout = GhLayout::new(&layer, frac).unwrap();
    let n1 = layer
        .norms
        .iter()
        .find(|g| g.site == NormSite::N1)
        .unwrap()
        .legs[0]
        .n[0]
        .1[0];
    assert_eq!(layout.gemm.out_offset, n1.offset);

    // The CPU reference recasts the FP32 masters on one scale per weight
    // tensor. Store the resulting field words in canonical MR14 order.
    let output_major = nano_layer_b3_weight_words(&layout.spec, &masters).unwrap();
    let codes = WeightView::from_fp32_per_tensor(&output_major, OUTPUT, INPUT).unwrap();
    let m0 = |code| e4m3_m0(code).expect("finite E4M3");
    let grid = B::from(2u64).pow([u64::from(frac)]).inverse().unwrap();
    let mut weights_field = vec![B::zero(); masters.len()];
    for j in 0..INPUT {
        for k in 0..OUTPUT {
            weights_field[j * OUTPUT + k] =
                embed_i128(i128::from(m0(codes.codes[k * INPUT + j]))) * grid;
            assert_eq!(layout.spec.mr14_weight_index(k, j), Some(j * OUTPUT + k));
        }
    }
    let down = Mr14Layout::nano()
        .unwrap()
        .slots
        .into_iter()
        .find(|slot| slot.kind == TensorKind::Down && slot.layer == 0)
        .unwrap();

    // Exercise active and inactive tiles and row-varying exponents. The
    // reference cast supplies the exact E4M3 code and tile multiplier words.
    let mut gradient = vec![0i64; ROWS * OUTPUT];
    for r in 0..ROWS {
        for k in 0..OUTPUT {
            if (r % 3 != 0 || k < 128) && (k + r) % 5 == 0 {
                gradient[r * OUTPUT + k] = ((r + 19 * k) % 117) as i64 - 53;
            }
        }
    }
    let cast = cast_e4m3(CastIn {
        w: gradient,
        rows: ROWS,
        k: OUTPUT,
        tile: 128,
        grid: (0..ROWS)
            .flat_map(|r| [-17 + (r % 5) as i32, -11 + (r % 3) as i32])
            .collect(),
        group: (0..ROWS as u32).collect(),
        n_groups: ROWS,
        b_bits: 24,
    })
    .unwrap();
    assert!(cast.tile_mul.iter().any(|&v| v == 0));
    assert!(cast.tile_mul.iter().any(|&v| v > 1));
    let m0_a: Vec<_> = cast
        .code
        .iter()
        .map(|&code| embed_i128(i128::from(m0(code))))
        .collect();
    let tile: Vec<_> = cast.tile_mul.iter().map(|&v| B::from(v as u64)).collect();
    // Independent sparse dot products in N1 row-major order. Each result
    // is the signed numerator consumed before normalization and rounding.
    let mut numerator = Vec::new();
    for r in 0..ROWS {
        for j in 0..INPUT {
            let (a, b) = coordinate(j);
            let word: i128 = [a, b]
                .into_iter()
                .map(|k| {
                    i128::from(m0(cast.code[r * OUTPUT + k]))
                        * i128::from(cast.tile_mul[r * 2 + k / 128])
                        * i128::from(m0(codes.codes[k * INPUT + j]))
                })
                .sum();
            numerator.push(embed_i128(word));
        }
    }

    let ctx = GhContext {
        step: [22; 32],
        mr14: [37; 32],
        br14: [41; 32],
        o1: [83; 32],
    };
    let plan = layout.spec.plan().unwrap();
    let mut counter = 11u64;
    let masks = B3GemmMasks::from_fn(&plan, 3, true, || {
        counter = counter.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        B::from(counter)
    })
    .unwrap();
    let (mut chain, mut claim, _) = layout.output_challenge(&ctx, E::zero()).unwrap();
    let raw: E = numerator
        .iter()
        .zip(eq_table(&claim.point))
        .map(|(&n, w)| lift(n) * w)
        .sum();
    let output_home = masks.out_home().unwrap();
    claim.value = raw + claim.mask_home.unwrap().kappa * home_value(&output_home);
    let witness = B3GemmWitness {
        m0_a: &m0_a,
        tmul_a: &tile,
        m0_b: &weights_field,
        tmul_b: None,
    };
    let (proof, _) = prove_b3_gemm_unit(
        &layout.spec,
        &layout.gemm,
        &claim,
        &witness,
        &masks,
        &mut chain,
    )
    .unwrap();
    let checked = layout.verify(&layer, &ctx, claim.value, &proof).unwrap();
    assert_eq!(checked.l1.site, CastSite::L1);

    // Check the exact layer O1/O2 and proof-end MR14/BR14 routes against
    // populated cells. PCS openings are a separate integration step.
    let B3M0Placement::LayerO2Y2 { y1, home_cell, .. } = layout.gemm.m0_a else {
        panic!("L1 O2")
    };
    let l1 = layer
        .casts
        .iter()
        .find(|cast| cast.site == CastSite::L1)
        .unwrap();
    let floor = l1.need(LCol::EFloor).unwrap();
    let active = l1.need(LCol::RowNz).unwrap();
    let n1_leg = &layer
        .norms
        .iter()
        .find(|norm| norm.site == NormSite::N1)
        .unwrap()
        .legs[0];
    let l1_floor: Vec<_> = cast.floor_rows().into_iter().map(i128::from).collect();
    let l1_active: Vec<_> = cast
        .row_nz_rows()
        .into_iter()
        .map(|z| B::from(u64::from(z)))
        .collect();
    let n1_e = l1_floor
        .iter()
        .map(|f| embed_i128(f - 9 - i128::from(frac) - i128::from(n1_leg.e_in.1)))
        .collect();
    let mut cells = CellRegions(vec![
        (ORACLE_MR14, down.mr14_off, weights_field),
        (ORACLE_BR14, GH_BR14_HOME, masks.homes[2].to_vec()),
        (ORACLE_LAYER_MAIN, n1.offset, numerator),
        (ORACLE_LAYER_MAIN, home_cell, masks.homes[0].to_vec()),
        (
            ORACLE_LAYER_MAIN,
            layout.gemm.tmul_a.home_cell,
            masks.homes[1].to_vec(),
        ),
        (ORACLE_LAYER_MAIN, layout.out_home, output_home.to_vec()),
        (
            ORACLE_LAYER_CAST_Y,
            y1 + 768,
            build_o2_y2_cells(&cast.code, &checked.l1.rho2),
        ),
        (ORACLE_LAYER_MAIN, layout.gemm.tmul_a.offset, tile),
        (
            ORACLE_LAYER_MAIN,
            floor.offset,
            l1_floor.into_iter().map(embed_i128).collect(),
        ),
        (ORACLE_LAYER_MAIN, active.offset, l1_active.clone()),
        (ORACLE_LAYER_MAIN, n1_leg.e_in.0.offset, n1_e),
        (ORACLE_LAYER_MAIN, n1_leg.rnz.offset, l1_active),
    ]);
    cells.0.extend(
        layout
            .gemm
            .blocks
            .iter()
            .zip(&masks.blocks)
            .map(|(&at, words)| (ORACLE_LAYER_MAIN, at, words.clone())),
    );
    assert!(check_rows(&cells, &checked.layer).is_some());
    assert!(check_rows(&cells, &[checked.model]).is_some());
}

#[test]
fn nano_layer_dgrads_bind_the_recorded_numerators_and_row_metadata() {
    use zkml_proto::tv::b3_gemm_gpu::{cast_operand, trace_cast};
    use zkml_reduction::tv::b3_dgrad::{DgradContext, DgradLayer, DgradMessage};
    use zkml_reduction::tv::b3_gemm_ver::{B3OperandSrc, B3OutSlot};
    use zkml_reduction::tv::bwd_e4m3_ref::{
        Dims, RecipeVer, RunOpts, Step, run_b3_backward_traced, synth_fwd_witness_for,
    };
    use zkml_reduction::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    let forward =
        synth_fwd_witness_for(Dims::NANO, 0xB3_1A7E_0003, Step::One, RecipeVer::V2_6).unwrap();
    let (_, trace) = run_b3_backward_traced(&forward, RunOpts::default()).unwrap();
    let recorded = &trace.layers[0];
    let op_fracs = [recorded.vjp4.op_frac as u32, recorded.vjp15.op_frac as u32];
    let layout = layers_b3_layout_ops(0, &recorded.div.d, op_fracs).unwrap();
    let context = DgradContext {
        step: [17; 32],
        mr14: [43; 32],
        br14: [62; 32],
        weight_fracs: std::array::from_fn(|l| {
            std::array::from_fn(|i| (trace.pub_st[l * 7 + i] + 9) as u32)
        }),
    };
    let plan = DgradLayer::new(&layout, &context.weight_fracs[0]).unwrap();
    let roots = [[12; 32], [53; 32], [133; 32]];
    let mut cells = CellRegions(Vec::new());
    let mut payload = Vec::new();
    let mut cast_closings = Vec::new();

    for (index, unit) in plan.units.iter().enumerate() {
        let spec = &unit.spec;
        let a = cast_operand(trace_cast(&trace, &spec.op_a).unwrap()).unwrap();
        let b_cast = spec
            .kind
            .has_tmul_b()
            .then(|| cast_operand(trace_cast(&trace, &spec.op_b).unwrap()).unwrap());
        let mut weights = Vec::new();
        if let B3OperandSrc::Mr14Weight { kind, .. } = spec.op_b {
            let model = &forward.layers[0];
            let master = match kind {
                TensorKind::Wq => &model.wq,
                TensorKind::Wk => &model.wk,
                TensorKind::Wv => &model.wv,
                TensorKind::Wo => &model.wo,
                TensorKind::Gate => &model.wg,
                TensorKind::Up => &model.wu,
                TensorKind::Down => &model.wd,
                _ => unreachable!(),
            };
            let (out, input) = (1usize << spec.log_k, 1usize << spec.log_n);
            let quantized = WeightView::from_fp32_per_tensor(master, out, input).unwrap();
            let frac = unit.weight_frac.unwrap();
            let grid = B::from(2u64).pow([u64::from(frac)]).inverse().unwrap();
            assert_eq!(i32::try_from(frac).unwrap(), 9 - quantized.w_floor);
            weights.resize(master.len(), B::zero());
            for k in 0..out {
                for j in 0..input {
                    let code = quantized.codes[k * input + j];
                    weights[spec.mr14_weight_index(k, j).unwrap()] =
                        embed_i128(i128::from(e4m3_m0(code).unwrap())) * grid;
                }
            }
        }
        let B3OutSlot::LayerNorm { site, leg, .. } = spec.out_slot else {
            unreachable!()
        };
        let dest = layout.norms.iter().position(|g| g.site == site).unwrap();
        let dest_col = &layout.norms[dest].legs[leg as usize];
        let dest_trace = &recorded.norms[dest].legs[leg as usize];
        // The independent native backward reference wrote these before B3
        // proving. Dgrads must match its exact integers at the committed slot.
        let numerator: Vec<_> = dest_trace.n.iter().copied().map(embed_i128).collect();
        let (mut chain, mut claim, _) = unit.challenge(&context, &roots, E::zero()).unwrap();
        let raw: E = numerator
            .iter()
            .zip(eq_table(&spec.out_slot_point(&claim.point)))
            .map(|(&n, w)| lift(n) * w)
            .sum();
        let mut random = index as u64 + 27;
        let masks = B3GemmMasks::from_fn(&unit.plan, spec.kind.n_atoms(), true, || {
            random = random.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            B::from(random)
        })
        .unwrap();
        let out_home = masks.out_home().unwrap();
        claim.value = raw + claim.mask_home.unwrap().kappa * home_value(&out_home);
        let witness = B3GemmWitness {
            m0_a: &a.m0,
            tmul_a: &a.tmul,
            m0_b: b_cast.as_ref().map_or(weights.as_slice(), |b| &b.m0),
            tmul_b: b_cast.as_ref().map(|b| &b.tmul[..]),
        };
        let (proof, out) =
            prove_b3_gemm_unit(spec, &unit.gemm, &claim, &witness, &masks, &mut chain)
                .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        payload.push(DgradMessage {
            value: claim.value,
            proof,
        });
        cells.0.extend([
            (ORACLE_LAYER_MAIN, unit.gemm.out_offset, numerator),
            (ORACLE_LAYER_MAIN, unit.out_home, out_home.to_vec()),
            (
                ORACLE_LAYER_MAIN,
                dest_col.e_in.0.offset,
                dest_trace
                    .e_in
                    .iter()
                    .map(|&x| embed_i128(i128::from(x) - i128::from(dest_col.e_in.1)))
                    .collect(),
            ),
            (
                ORACLE_LAYER_MAIN,
                dest_col.rnz.offset,
                dest_trace
                    .row_nz
                    .iter()
                    .map(|&x| B::from(u64::from(x)))
                    .collect(),
            ),
        ]);
        cells.0.extend(
            unit.gemm
                .blocks
                .iter()
                .zip(&masks.blocks)
                .map(|(&at, words)| (ORACLE_LAYER_MAIN, at, words.clone())),
        );
        let mut cast = |src,
                        m0,
                        tmul: zkml_reduction::tv::b3_gemm_ver::B3ColPlacement,
                        operand: &zkml_proto::tv::b3_gemm_gpu::CastOperand,
                        rho2: &[E],
                        mask_index: usize| {
            let B3OperandSrc::LayerCast { site, .. } = src else {
                unreachable!()
            };
            let B3M0Placement::LayerO2Y2 { y1, home_cell, .. } = m0 else {
                unreachable!()
            };
            let trace = trace_cast(&trace, &src).unwrap();
            let lay = layout.casts.iter().find(|c| c.site == site).unwrap();
            cells.0.extend([
                (
                    ORACLE_LAYER_CAST_Y,
                    y1 + 768,
                    build_o2_y2_cells(&operand.codes, rho2),
                ),
                (
                    ORACLE_LAYER_MAIN,
                    home_cell,
                    masks.homes[mask_index].to_vec(),
                ),
                (ORACLE_LAYER_MAIN, tmul.offset, operand.tmul.to_vec()),
                (
                    ORACLE_LAYER_MAIN,
                    tmul.home_cell,
                    masks.homes[mask_index + 1].to_vec(),
                ),
                (
                    ORACLE_LAYER_MAIN,
                    lay.need(LCol::EFloor).unwrap().offset,
                    trace
                        .e_floor
                        .iter()
                        .map(|&e| embed_i128(i128::from(e)))
                        .collect(),
                ),
                (
                    ORACLE_LAYER_MAIN,
                    lay.need(LCol::RowNz).unwrap().offset,
                    trace
                        .row_nz
                        .iter()
                        .map(|&z| B::from(u64::from(z)))
                        .collect(),
                ),
            ]);
        };
        cast_closings.push(out.m0_a.claim.clone());
        cast(
            spec.op_a,
            unit.gemm.m0_a,
            unit.gemm.tmul_a,
            &a,
            &out.m0_a.rho2,
            0,
        );
        if let Some(b) = b_cast {
            cast_closings.push(out.m0_b.claim.clone());
            cast(
                spec.op_b,
                unit.gemm.m0_b,
                unit.gemm.tmul_b.unwrap(),
                &b,
                &out.m0_b.rho2,
                2,
            );
        } else {
            let B3M0Placement::DirectCol {
                oracle,
                offset,
                home_oracle,
                home_cell,
            } = unit.gemm.m0_b
            else {
                unreachable!()
            };
            cells.0.extend([
                (oracle, offset, weights),
                (home_oracle, home_cell, masks.homes[2].to_vec()),
            ]);
        }
    }

    let verified = plan
        .verify(&layout, &context, &roots, &payload)
        .unwrap_or_else(|e| panic!("{}", e.why));
    assert_eq!(verified.reads.len(), 15);
    assert_eq!(verified.model.len(), 7);
    assert!(check_rows(&cells, &verified.claims).is_some());
    assert!(check_rows(&cells, &verified.model).is_some());
    assert!(check_rows(&cells, &cast_closings).is_some());
}
