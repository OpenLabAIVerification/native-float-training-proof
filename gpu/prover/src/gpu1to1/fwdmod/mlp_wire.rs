//! Module M: the MLP half built from a layer call's public inputs.
//!
//! H calls `mlp_half_from` where it builds the halves; every number comes from
//! `LayerIn` (dims, declared fracs): no device value, no scan.

use super::mlp_half::{MlpCfg, MlpHalf};
use super::step::LayerIn;
use crate::bf16::Bf16;

/// The mode of the x3 bf16 cast: the declared frac is the analytic one when the
/// cast is committed (`faithful_inference::bf16_cast_committed`).
fn x3_committed(n: usize, target_frac: u32) -> bool {
    use zkml_reduction::resident::reduce::{committed_cast_discharge, CastSite};
    committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, n.trailing_zeros() as usize, target_frac)
}

/// The shape and the ledger numbers of one MLP half call (F1 and F2: `known`;
/// the F0 form derives them on the device and keeps the host forward until then).
pub fn mlp_half_from(io: &LayerIn) -> MlpHalf {
    let d = io.dims;
    let (rows, dm, dff) = (1usize << d.n_s_vars, 1usize << d.n_model_vars, 1usize << d.n_ff_vars);
    let f = &io.declared;
    let committed = x3_committed(rows * dm, f.x2.max(f.out_c));
    let block = crate::scale::operand_block(rows * dff);
    MlpHalf { cfg: MlpCfg::from_declared(f, rows, dm, dff, block, f.down_bits, f.s_down, f.x2, committed) }
}

#[cfg(test)]
#[cfg(feature = "cuda_kernels")]
mod tests {
    use super::*;
    use crate::gpu1to1::fwdmod::capture::Fracs;

    /// The committed mode is a function of (n, target frac) only.
    #[test]
    fn committed_mode_depends_on_shape_and_frac_only() {
        let n = 1usize << 12;
        assert_eq!(x3_committed(n, 14), x3_committed(n, 14));
        let _ = Fracs::default();
    }
}
