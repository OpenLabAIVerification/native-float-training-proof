//! Bind Nano B.3 RMSNorm backward operand fractions to the forward ledger.

use super::layer_bwd_oracle::{VJP_FRAC_MAX, VJP_FRAC_MIN};

/// The raw E4M3 operand grid in the Nano recipe is 2^-9.
pub(super) const E4M3_FRAC: i64 = 9;

/// The B.3 layout orders the fractions as MLP VJP (N4), then attention VJP
/// (N15). The MLP forward operand at 2^-9 represents the wide source
/// multiplied by 2^(wide_frac - target_frac). Returning it to the source's
/// scale changes its integer fraction by that signed shift. The attention
/// operand uses the E4M3 grid directly with no such shift.
///
/// Call with the `normed_edge` pair from the validated forward declaration.
/// The Nano recipe requires that operand edge and the existing VJP bounds.
pub fn nano_vjp_fracs(normed_edge: Option<(u32, u32)>) -> Option<[u32; 2]> {
    let (wide_frac, target_frac) = normed_edge?;
    let mlp_frac = u32::try_from(E4M3_FRAC + i64::from(wide_frac) - i64::from(target_frac)).ok()?;
    (VJP_FRAC_MIN..=VJP_FRAC_MAX)
        .contains(&mlp_frac)
        .then_some([mlp_frac, E4M3_FRAC as u32])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_vjp_fracs_follow_the_validated_forward_operand_edge() {
        let declarations = [(25, 22), (25, 25), (25, 27), (25, 18), (25, 29)];
        let expected = [[12, 9], [9, 9], [7, 9], [16, 9], [5, 9]];
        for (edge, fracs) in declarations.into_iter().zip(expected) {
            assert_eq!(nano_vjp_fracs(Some(edge)), Some(fracs));
        }
        assert_eq!(nano_vjp_fracs(None), None);
        assert_eq!(nano_vjp_fracs(Some((25, 17))), None);
        assert_eq!(nano_vjp_fracs(Some((25, 30))), None);
    }
}
