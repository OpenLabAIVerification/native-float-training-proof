//! A2b edge set: the 16-slot cast twin. Classes: params, shapes, exception
//! lists and zero-check lengths, with routing (fp8 f 27-53 land here, fp8 f 18
//! and 26 are the 8-slot guard) and `embed_cases` (re-exported). Value classes,
//! residuals and saturation are `value_cases()`. The bf16 target corner values
//! (k near the FTZ floor, k = 0, a above 2^62, max exponent, fractional) are
//! `bf16_corner` and `bf16_refused` cases.
#![allow(dead_code)]
use super::cast_common;
use super::Route;

pub use super::k6::embed_cases;
pub use super::cast_common::{Kind, ExcPlace, WIT_CHUNK};
pub type Case = cast_common::Case;

/// fp8 `f` not routed to A2b: out of class (f 18, 26; a direct layout).
pub const OUT_FP8_F: [u32; 2] = [18, 26];

pub fn cases() -> Vec<Case> {
    cast_common::cases_for(Route::A2b, &OUT_FP8_F)
}
/// Value classes of `w`, `wide`, residuals and saturation.
pub fn value_cases() -> Vec<cast_common::ValueCase> {
    cast_common::value_cases(Route::A2b)
}
pub fn big_cases() -> Vec<Case> {
    cast_common::big_for(Route::A2b)
}

#[cfg(test)]
mod selftest {
    use super::*;
    use super::super::{Alphabet, BF16_F};
    #[test]
    fn a2b_routing_and_axes() {
        cast_common::selftest_lane(Route::A2b, &cases(), &big_cases());
        let c = cases();
        // fp8 f in 27-53 of the shared list route to a2b; 18 and 26 do not
        for f in [27u32, 37, 38, 39, 40, 41, 42, 43, 53] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Param { p, in_lane: true, .. } if p.f == f && p.alphabet == Alphabet::Fp8)), "in-lane fp8 f {f}");
        }
        for f in OUT_FP8_F {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Param { p, in_lane: false, .. } if p.f == f && p.alphabet == Alphabet::Fp8)), "out-of-lane f {f}");
        }
        // bf16: the pin decides which f are 16-slot; record, do not assume
        let lane_bf: Vec<u32> = BF16_F.iter().copied().filter(|&f| c.iter().any(|x| matches!(&x.kind, Kind::Param { p, in_lane: true, .. } if p.f == f && p.alphabet == Alphabet::Bf16))).collect();
        assert!(!lane_bf.is_empty(), "no bf16 param routes to a2b");
        for n_vars in [1u32, 2, 5, 14, 15, 16, 18] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Witness { n, .. } if *n == 1usize << n_vars)), "n_vars {n_vars}");
        }
        for n in [2usize, 4, 1 << 14, 1 << 18] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::ZeroCheck { n: m, .. } if *m == n)), "zc n {n}");
        }
        assert!(embed_cases().contains(&i128::MIN));
    }
    #[test]
    fn a2b_value_classes_follow_the_pin() {
        cast_common::selftest_values(Route::A2b);
    }
    #[test]
    #[ignore = "box only: the big cast cases"]
    fn big_cases_box() {
        assert!(!big_cases().is_empty());
    }
}
