//! Both RMSNorm input-gradient openings against the recorded Nano trace.

#![cfg(all(feature = "field_k3", feature = "test-support"))]

use ark_ff::Zero;
use zkml_reduction::fasr_next::field::{B, embed_i128};
use zkml_reduction::fasr_next::msc::{
    CellSource, LinClaim, OpeningKind, check_forms_in, check_rows,
};
use zkml_reduction::tv::b3_gemm_ver::CellRegions;
use zkml_reduction::tv::b3_rms_vjp::{VjpPlan, VjpProof, WIDTH, WORDS};
use zkml_reduction::tv::bwd_e4m3_ref::{
    Dims, RecipeVer, RunOpts, Step, run_b3_backward_traced, synth_fwd_witness_for,
};
use zkml_reduction::tv::deg5_zc::prover::{ZcMasks, prove_deg5_zc};
use zkml_reduction::tv::f8_contract::ORACLE_LAYER_MAIN;
use zkml_reduction::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

fn rne(value: i128, shift: u32) -> i128 {
    if shift == 0 {
        return value;
    }
    if shift >= 127 {
        return 0;
    }
    let div = 1i128 << shift;
    let q = value.div_euclid(div);
    let r = value.rem_euclid(div);
    q + i128::from(r > div / 2 || (r == div / 2 && q & 1 != 0))
}

#[test]
fn nano_layer_rms_vjp_authenticates_both_reference_dots_and_numerators() {
    let forward =
        synth_fwd_witness_for(Dims::NANO, 0xB3_1A7E_0003, Step::One, RecipeVer::V2_6).unwrap();
    let (_, trace) = run_b3_backward_traced(&forward, RunOpts::default()).unwrap();
    let layer = &trace.layers[0];
    let layout = layers_b3_layout_ops(
        0,
        &layer.div.d,
        [layer.vjp4.op_frac as u32, layer.vjp15.op_frac as u32],
    )
    .unwrap();
    let plan = VjpPlan::new(&layout).unwrap_or_else(|why| panic!("{}", why.why));
    let step = [71; 32];
    let mut chain = VjpPlan::chain(&step);
    let mut cells = CellRegions(Vec::new());
    let mut proofs = Vec::new();
    for (unit, (producer, consumer, operand, vjp)) in plan.units.iter().zip([
        ("N2+N3", "N4+N5", "L24", &layer.vjp4),
        ("N12+N13+N14", "N15+N16", "L26", &layer.vjp15),
    ]) {
        let source = layer.norms.iter().find(|n| n.site == producer).unwrap();
        let dest = &layer
            .norms
            .iter()
            .find(|n| n.site == consumer)
            .unwrap()
            .legs[0];
        let cast = layer.casts.iter().find(|c| c.site == operand).unwrap();
        assert_eq!(source.legs.len(), unit.quotients.len());
        for (&a, leg) in unit.quotients.iter().zip(&source.legs) {
            let words = (0..WORDS)
                .map(|i| {
                    let row = i / WIDTH;
                    if leg.row_nz[row] == 0 {
                        return B::zero();
                    }
                    let shift = source.e_blk[row / source.block_rows] - leg.e_in[row];
                    embed_i128(rne(leg.n[i], shift.try_into().unwrap()))
                })
                .collect();
            cells.0.push((a.oracle, a.offset, words));
        }
        let b = |x: i64| embed_i128(i128::from(x));
        for (a, words) in [
            (unit.x_transposed, cast.w.iter().copied().map(b).collect()),
            (unit.dot, vjp.dot.iter().copied().map(embed_i128).collect()),
            (
                unit.numerator,
                dest.n.iter().copied().map(embed_i128).collect(),
            ),
            (unit.u, vjp.u.iter().copied().map(b).collect()),
            (unit.coef, vjp.coef2.iter().copied().map(b).collect()),
        ] {
            cells.0.push((a.oracle, a.offset, words));
        }
        let scratch = unit.auxiliary(|at, i| cells.cell(at.oracle, at.offset + i as u64));
        for (row, prod) in scratch[1].chunks_exact(WIDTH).enumerate() {
            assert_eq!(
                prod.iter().copied().sum::<B>(),
                embed_i128(vjp.dot[row]),
                "{producer} row {row}: dot",
            );
        }
        for (a, words) in [unit.x, unit.products].into_iter().zip(scratch) {
            cells.0.push((a.oracle, a.offset, words.into_inner()));
        }
        let spec = &unit.statement;
        let cols = spec
            .layout
            .atom_specs(spec.k)
            .iter()
            .map(|a| {
                (0..1u64 << a.log_size)
                    .map(|i| cells.cell(a.oracle, a.offset + i))
                    .collect()
            })
            .collect::<Vec<Vec<B>>>();
        let mut seed = u64::from(unit.x.offset as u32);
        let masks = ZcMasks::from_fn(&spec.resolve().unwrap(), spec.nf, || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            B::from(seed)
        })
        .unwrap();
        let proof = prove_deg5_zc(&mut chain, spec, &cols, &masks)
            .unwrap_or_else(|why| panic!("{producer}: {why}"));
        proofs.push(proof);
        cells.0.extend(
            spec.layout
                .blocks
                .iter()
                .copied()
                .zip(masks.blocks)
                .map(|(off, words)| (ORACLE_LAYER_MAIN, off, words)),
        );
        cells.0.extend(
            spec.layout
                .homes
                .iter()
                .copied()
                .zip(masks.homes)
                .map(|(off, words)| (ORACLE_LAYER_MAIN, off, words.to_vec())),
        );
    }
    let proof = VjpProof {
        checks: proofs.try_into().unwrap(),
    };
    let wire = VjpProof::decode(&proof.encode()).unwrap();
    assert_eq!(proof, wire);
    let mut claims = plan
        .verify(&step, &wire)
        .unwrap_or_else(|why| panic!("{}", why.why));
    claims.sort_by_cached_key(LinClaim::encode);
    assert!(check_forms_in(OpeningKind::Layer, &claims).is_some());
    assert!(check_rows(&cells, &claims).is_some());
}
