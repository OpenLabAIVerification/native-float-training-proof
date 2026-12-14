//! A2a edge set: the 8-slot cast twin (H22 `build_witness`, H23 `zc`). Classes:
//! routing, lengths, codes, exception places and zero-check lengths, plus
//! `embed_cases` (re-exported, no local copy). Value classes, residuals and
//! saturation are `value_cases()`. Not yet: the blocked cast.
#![allow(dead_code)]
use super::cast_common;
use super::Route;

pub use super::k6::embed_cases;
pub use super::cast_common::{Kind, ExcPlace, WIT_CHUNK};
pub type Case = cast_common::Case;

/// fp8 `f` not routed to A2a: the 16-slot ones.
pub const OUT_FP8_F: [u32; 5] = [27, 38, 40, 43, 53];

pub fn cases() -> Vec<Case> {
    cast_common::cases_for(Route::A2a, &OUT_FP8_F)
}
/// Value classes of `w`, `wide`, residuals and saturation.
pub fn value_cases() -> Vec<cast_common::ValueCase> {
    cast_common::value_cases(Route::A2a)
}
pub fn big_cases() -> Vec<Case> {
    cast_common::big_for(Route::A2a)
}

#[cfg(test)]
mod selftest {
    use super::*;
    #[test]
    fn a2a_routing_and_axes() {
        cast_common::selftest_lane(Route::A2a, &cases(), &big_cases());
        let c = cases();
        // fp8 f in {10, 11, 22, 26} route to a2a; {27, 38, 40, 43, 53} do not
        for f in [10u32, 11, 22, 26] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Param { p, in_lane: true, .. } if p.f == f && p.alphabet == super::super::Alphabet::Fp8)), "in-lane f {f}");
        }
        for f in OUT_FP8_F {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Param { p, in_lane: false, .. } if p.f == f && p.alphabet == super::super::Alphabet::Fp8)), "out-of-lane f {f}");
        }
        // lengths
        for n in [1usize, 3, (1 << 14) + 5, 4 << 14] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Witness { n: m, .. } if *m == n)), "witness n {n}");
        }
        for n in [1usize, 2, 4, 1 << 13] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::ZeroCheck { n: m, .. } if *m == n)), "zc n {n}");
        }
        assert!(embed_cases().len() >= 15);
    }
    #[test]
    fn a2a_value_classes_follow_the_pin() {
        cast_common::selftest_values(Route::A2a);
    }
    #[test]
    #[ignore = "box only: the big cast cases"]
    fn big_cases_box() {
        assert!(!big_cases().is_empty());
    }
}
