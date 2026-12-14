//! CPU-side regression for the BR14 mask slots used by the GPU prover.

#![cfg(feature = "field_k3")]

use ark_ff::Zero;
use zkml_proto::tv::b3_gemm_gpu::{B3GemmMasks, pack_br14_wgrad_masks};
use zkml_reduction::fasr_next::field::B;
use zkml_reduction::tv::b3_gemm_ver::{
    BR14_WGRAD_MASK_BASE, nano_br14_wgrad_mask_slots, nano_br14_wgrad_rows,
};

#[test]
fn packs_all_br14_wgrad_round_and_output_masks() {
    let rows = nano_br14_wgrad_rows().unwrap();
    let slots = nano_br14_wgrad_mask_slots().unwrap();
    let mut counter = 0u64;
    let mut draw = || {
        counter += 1;
        B::from(counter)
    };
    let mut masks = Vec::with_capacity(rows.len());
    for row in &rows {
        let plan = row.spec.plan().unwrap();
        masks.push(B3GemmMasks::from_fn(&plan, row.spec.kind.n_atoms(), true, &mut draw).unwrap());
    }
    let packed = pack_br14_wgrad_masks(&masks).unwrap();
    let mut end = 0;
    for (slot, masks) in slots.iter().zip(&masks) {
        for (&offset, block) in slot.blocks.iter().zip(&masks.blocks) {
            let start = (offset - BR14_WGRAD_MASK_BASE) as usize;
            assert!(packed[end..start].iter().all(Zero::is_zero));
            end = start + block.len();
            assert_eq!(&packed[start..end], block);
        }
        let start = (slot.out_home - BR14_WGRAD_MASK_BASE) as usize;
        assert!(packed[end..start].iter().all(Zero::is_zero));
        end = start + 4;
        assert_eq!(&packed[start..end], &masks.out_home().unwrap());
    }
    assert!(packed[end..].iter().all(Zero::is_zero));
    let row = rows.last().unwrap();
    let plan = row.spec.plan().unwrap();
    *masks.last_mut().unwrap() =
        B3GemmMasks::from_fn(&plan, row.spec.kind.n_atoms(), false, draw).unwrap();
    let err = pack_br14_wgrad_masks(&masks)
        .err()
        .expect("missing output mask");
    assert!(err.contains("masks.out_home"), "{err}");
}
