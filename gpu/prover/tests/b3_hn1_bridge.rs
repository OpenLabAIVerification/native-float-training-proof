//! CPU check of the canonical Nano HN1 reduction and all source openings.
#![cfg(all(feature = "field_k3", feature = "test-support"))]

use ark_ff::Zero;
use zkml_proto::tv::b3_gemm_gpu::{B3GemmMasks, CastOperand};
use zkml_proto::tv::b3_hn1_bridge::Hn1Run;
use zkml_reduction::fasr_next::b1_k17::CastCol;
use zkml_reduction::fasr_next::field::{B, embed_i128};
use zkml_reduction::fasr_next::msc::eval_term;
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::b3_gemm_ver::{B3M0Placement, CellRegions};
use zkml_reduction::tv::b3_hn1_bridge::HN1_MODEL_HOME;
use zkml_reduction::tv::b3_hn1_bridge::{Hn1Context, Hn1Message, hn1_layout, hn1_spec, verify_hn1};
use zkml_reduction::tv::f8_contract::{ORACLE_BR14, ORACLE_MR14};
use zkml_reduction::tv::head_bwd_oracle::ORACLE_HEAD_BWD;
use zkml_reduction::tv::m1_bwd_chain::head_b3::head_b3_layout;
use zkml_reduction::wipe::SecretVec;

#[test]
fn nano_hn1_binds_the_exact_signed_matmul_and_row_metadata() {
    let head = head_b3_layout(8, vec![0; 256]).unwrap();
    let context = Hn1Context {
        step: [1; 32],
        br14: [2; 32],
        mr14: [3; 32],
        head_roots: [[4; 32], [5; 32]],
        w_unemb_frac: 1,
    };
    let (spec, plan) = hn1_spec().unwrap();
    let layout = hn1_layout(&head, context.w_unemb_frac, &spec, &plan).unwrap();
    let m = 1 << spec.log_m;
    let n: usize = 1 << spec.log_n;
    let k = 1 << spec.log_k;
    let n_tiles = k >> spec.tile_log;
    let a_entry = |i: usize| if i % 19 == 0 { 0 } else { 1 + (i as i128 % 8) };
    let w_entry = |j: usize| j as i128 % 29 - 14;
    let mut m0_a = vec![B::zero(); m * k];
    let mut tmul_a = vec![B::zero(); m * n_tiles];
    for i in 0..m {
        m0_a[i * k] = embed_i128(a_entry(i));
        tmul_a[i * n_tiles] = B::from(if a_entry(i) == 0 { 0u64 } else { 2u64 });
    }
    let mut weight = vec![B::zero(); n * k];
    for j in 0..n {
        weight[spec.mr14_weight_index(0, j).unwrap()] = embed_i128(w_entry(j));
    }
    let output: Vec<B> = (0..m)
        .flat_map(|i| (0..n).map(move |j| embed_i128(4 * a_entry(i) * w_entry(j))))
        .collect();
    let mut seed = 0u64;
    let masks = B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), true, || {
        seed += 1;
        B::from(seed)
    })
    .unwrap();
    let run = Hn1Run::from_parts(
        CastOperand {
            codes: SecretVec::new(Vec::new()),
            m0: SecretVec::new(m0_a.clone()),
            tmul: SecretVec::new(tmul_a.clone()),
        },
        SecretVec::new(output.clone()),
        masks,
    )
    .unwrap();
    let (message, _) = run.prove(&head, &context, &weight).unwrap();
    let decoded = Hn1Message::decode(&message.encode().unwrap()).unwrap();
    let claims = verify_hn1(&head, &context, &decoded).unwrap();

    let h2 = &head.casts[0];
    let norm = &head.norms[0];
    let B3M0Placement::DirectCol { offset, .. } = layout.m0_b else {
        panic!("MR14")
    };
    let floor_word = |i: usize| {
        if a_entry(i) == 0 {
            0
        } else {
            i as i128 % 11 - 5
        }
    };
    let floor: Vec<B> = (0..m).map(|i| embed_i128(floor_word(i))).collect();
    let (e_in, offset_e) = norm.e_in.unwrap();
    assert_eq!(offset_e, -3);
    // The fixture's weight fraction is 1, so the physical exponent is floor - 10.
    // The raw HN1 column adds back its 3-cell encoding offset.
    let exp: Vec<B> = (0..m).map(|i| embed_i128(floor_word(i) - 7)).collect();
    let active: Vec<B> = (0..m)
        .map(|i| B::from(u64::from(a_entry(i) != 0)))
        .collect();
    let mut regions = vec![
        (ORACLE_HEAD_BWD, norm.n.offset, output),
        (
            ORACLE_HEAD_BWD,
            h2.col_spec(CastCol::M0).unwrap().offset,
            m0_a,
        ),
        (
            ORACLE_HEAD_BWD,
            h2.col_spec(CastCol::TileMul).unwrap().offset,
            tmul_a,
        ),
        (
            ORACLE_HEAD_BWD,
            h2.col_spec(CastCol::EFloor).unwrap().offset,
            floor,
        ),
        (
            ORACLE_HEAD_BWD,
            h2.col_spec(CastCol::RowNz).unwrap().offset,
            active.clone(),
        ),
        (ORACLE_HEAD_BWD, e_in.offset, exp),
        (ORACLE_HEAD_BWD, norm.row_nz.unwrap().offset, active),
        (ORACLE_MR14, offset, weight),
        (
            ORACLE_BR14,
            HN1_MODEL_HOME,
            run.model_pad().unwrap().to_vec(),
        ),
    ];
    regions.extend(
        run.head_mask_cells()
            .unwrap()
            .into_iter()
            .map(|(at, cells)| (ORACLE_HEAD_BWD, at, cells.to_vec())),
    );
    let cells = CellRegions(regions);
    assert_eq!(claims.head.len(), 6);
    for claim in claims.head.iter().chain([&claims.model]) {
        let value: E = claim
            .terms
            .iter()
            .map(|t| eval_term(&cells, t).unwrap())
            .sum();
        assert_eq!(value, claim.value);
    }
}
