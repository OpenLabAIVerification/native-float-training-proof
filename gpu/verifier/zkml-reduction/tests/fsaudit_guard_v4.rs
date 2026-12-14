//! FSAUDIT task 1: at statement version 4 a base-field (or GF(p^2)) challenge
//! is refused by name on `t` and on a layer chain. This process adopts
//! version 4, so it holds only these tests.
#![cfg(feature = "field_k3")]

use std::panic::{catch_unwind, AssertUnwindSafe};
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use zkml_reduction::goldilocks::{challenge_goldilocks2, Goldilocks};
use zkml_reduction::skel::{adopt, stmt_version, Stages};
use zkml_reduction::transcript::Transcript;

const NAME: &str = "REFUSED: base-field challenge at statement version 4";

fn v4() {
    static O: std::sync::Once = std::sync::Once::new();
    O.call_once(|| adopt(Stages { full: true, c2p: true, ..Stages::default() }, 4, None).expect("adopt version 4"));
    assert_eq!(stmt_version(), 4);
}

fn refused<R>(f: impl FnOnce() -> R) -> String {
    let e = catch_unwind(AssertUnwindSafe(f)).err().expect("the call must be refused");
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

#[test]
fn t_refuses_a_single_coordinate_squeeze_by_name_with_its_call_site() {
    v4();
    let mut t = Transcript::new(b"fsaudit-t");
    t.absorb_bytes(b"x");
    let m = refused(|| t.challenge_field_element::<Goldilocks>());
    assert!(m.starts_with(NAME) && m.contains("fsaudit_guard_v4.rs"), "{m}");
}

#[test]
fn t_refuses_a_squeeze_with_2_coordinates_and_takes_3() {
    v4();
    let mut t = Transcript::new(b"fsaudit-t");
    let m = refused(|| t.squeeze_coords::<Goldilocks>(2));
    assert!(m.starts_with(NAME), "{m}");
    assert_eq!(t.squeeze_coords::<Goldilocks>(3).len(), 3);
    let _ = challenge_goldilocks2(&mut t);
}

#[test]
fn a_layer_chain_refuses_k_not_3_and_takes_3() {
    v4();
    let mut c = Blake3Chain::new_versioned(4, b"fsaudit-c", 0, 0x474C_0307, &[0; 32]);
    let tag = Tag::new(b"fsaudit/t");
    for k in [1u32, 2, 4] {
        let m = refused(|| c.squeeze_coords(tag, k));
        assert!(m.starts_with(NAME) && m.contains("fsaudit/t"), "{m}");
    }
    assert_eq!(c.squeeze_coords(tag, 3).len(), 3);
}
