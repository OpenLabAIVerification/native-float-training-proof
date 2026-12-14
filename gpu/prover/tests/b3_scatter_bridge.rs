#![cfg(feature = "field_k3")]

use ark_ff::Zero;
use zkml_proto::tv::b3_gemm_gpu::CastOperand;
use zkml_proto::tv::b3_scatter_bridge::{SCATTER_MASK_DRAWS, ScatterMasks, prove_scatter};
use zkml_reduction::fasr_next::b1_k17::{CastCol, m0_of};
use zkml_reduction::fasr_next::field::{B, embed_i128};
use zkml_reduction::fasr_next::msc::check_rows;
use zkml_reduction::tv::b3_gemm_ver::{CellRegions, br14_b3_scatter_offset};
use zkml_reduction::tv::b3_gradient_bridge::{BR14_SCATTER_ROUND_BASE, SCATTER_BR14_HOME};
use zkml_reduction::tv::b3_scatter_bridge::{
    B3ScatterProof, SCATTER_H6_M0_HOME, SCATTER_H6_TMUL_HOME, verify_scatter,
};
use zkml_reduction::tv::f8_contract::ORACLE_BR14;
use zkml_reduction::tv::head_bwd_oracle::{HeadArm, HeadSlot, ORACLE_HEAD_BWD};
use zkml_reduction::tv::m1_bwd_chain::head_b3::{head_b3_layout, head_b3_targets};
use zkml_reduction::wipe::SecretVec;

#[test]
fn nano_h6_scatter_opens_the_repeated_token_sum_in_feature_major_order() {
    let tokens: Vec<u32> = (0..256)
        .map(|p| {
            if p % 7 == 0 {
                4095
            } else {
                ((13 * p + 31) % 377) as u32
            }
        })
        .collect();
    let layout = head_b3_layout(8, head_b3_targets(&tokens).unwrap()).unwrap();

    let codes: Vec<u8> = (0..256 * 256)
        .map(|i| [0x38, 0xb8, 0x41, 0x00][(i + i / 256) % 4])
        .collect();
    let mantissas = codes
        .iter()
        .map(|&c| embed_i128(i128::from(m0_of(c))))
        .collect();
    let multipliers = (0..256 * 2).map(|i| B::from(1u64 << (i % 4))).collect();
    let h6 = CastOperand {
        codes: SecretVec::new(codes),
        m0: SecretVec::new(mantissas),
        tmul: SecretVec::new(multipliers),
    };

    let mut scatter = vec![B::zero(); 256 * 4096];
    for channel in 0..256 {
        for (position, &token) in tokens.iter().enumerate() {
            let mantissa = h6.m0[channel * 256 + position];
            let multiplier = h6.tmul[channel * 2 + position / 128];
            scatter[channel * 4096 + token as usize] += mantissa * multiplier;
        }
    }

    let mut drawn = 0;
    let masks = ScatterMasks::from_fn(|| {
        drawn += 1;
        B::from((drawn * drawn + 1) as u64)
    })
    .unwrap();
    assert_eq!(drawn, SCATTER_MASK_DRAWS);

    let context = [9; 32];
    let br14_root = [10; 32];
    let head_roots = [[11; 32], [12; 32]];
    let (proof, _) = prove_scatter(
        &context,
        &br14_root,
        &head_roots,
        &tokens,
        &layout,
        &h6,
        &masks,
    )
    .unwrap();
    let wire = proof.encode().unwrap();
    assert_eq!(wire.len(), 2_784);
    let decoded = B3ScatterProof::decode(&wire).unwrap();
    assert_eq!(decoded, proof);
    let claims = verify_scatter(
        &context,
        &br14_root,
        &head_roots,
        &tokens,
        &layout,
        &decoded,
    )
    .unwrap();

    let offset = |col| {
        layout
            .map
            .spec(HeadSlot::Cast(HeadArm::H6, col))
            .unwrap()
            .offset
    };
    let (scatter_offset, _) = br14_b3_scatter_offset().unwrap();
    let [m0_mask, tmul_mask] = masks.head_homes();
    let cells = CellRegions(vec![
        (ORACLE_HEAD_BWD, offset(CastCol::M0), h6.m0.to_vec()),
        (ORACLE_HEAD_BWD, offset(CastCol::TileMul), h6.tmul.to_vec()),
        (ORACLE_HEAD_BWD, SCATTER_H6_M0_HOME, m0_mask.to_vec()),
        (ORACLE_HEAD_BWD, SCATTER_H6_TMUL_HOME, tmul_mask.to_vec()),
        (ORACLE_BR14, scatter_offset, scatter),
        (ORACLE_BR14, SCATTER_BR14_HOME, masks.br14_home().to_vec()),
        (
            ORACLE_BR14,
            BR14_SCATTER_ROUND_BASE,
            masks.br14_words().to_vec(),
        ),
    ]);
    check_rows(&cells, &claims.head).unwrap();
    check_rows(&cells, &claims.end).unwrap();
}
