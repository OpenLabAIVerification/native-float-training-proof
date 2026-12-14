//! C2' runs on the crate's GF(p^3) (`field::gl3::Gl3`, spec 3.1 and v1.3.1
//! 10.7). These checks pin the facts the C2' KAT bytes rest on.

use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::{B, ChallengeField};
use ark_ff::Field;

#[test]
fn the_crate_cubic_field_is_x3_minus_7_with_the_spec_field_id() {
    assert_eq!(Gl3::FIELD_ID, 0x474C_0307);
    let x = Gl3::basis(1);
    assert_eq!(x * x * x, Gl3::from_base(B::from(7u64)), "X^3 = 7");
    let a = Gl3::from_coords(&[B::from(3u64), B::from(5u64), B::from(11u64)]).unwrap();
    assert_eq!(a * a.inverse().unwrap(), Gl3::from_base(B::from(1u64)));
    // Schoolbook c0 = a0 b0 + 7 (a1 b2 + a2 b1) (fasr-cuda ext3.md 3).
    let b = Gl3::from_coords(&[B::from(2u64), B::from(9u64), B::from(4u64)]).unwrap();
    let c = (a * b).coords();
    assert_eq!(c[0], B::from(3u64 * 2 + 7 * (5 * 4 + 11 * 9)));
    assert_eq!(c[1], B::from(3u64 * 9 + 5 * 2 + 7 * 11 * 4));
    assert_eq!(c[2], B::from(3u64 * 4 + 5 * 9 + 11 * 2));
}
