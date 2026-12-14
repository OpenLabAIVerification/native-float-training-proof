//! Stop 11 (P-CLAIM-315): the TestShapes and Kat doors of the layer finish
//! build the Part F lin list and run the lin-list policy like Record does.

use super::tests::{f6_of, stmt};
use super::*;
use crate::fasr_next::c2p_verify::verify::{Commitment, SETTLED};
use crate::fasr_next::c2p_verify::{Regime, Shape, Statement};

const NAME: &str = "copy tie: masked layer finished with no lin list (part F)";

fn drive(door: Doors, ver: u8) -> Result<(), String> {
    let mut st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    st.sv.stmt_version = ver;
    let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], Some([4; 32]), vec![]));
    let mut v = V4Verifier::new(st, &sec, door).map_err(|e| e.why)?;
    let mut t = crate::transcript::Transcript::new(b"v4v-lin-door");
    v.absorb_sb14(&mut t).map_err(|e| e.why)?;
    v.absorb_mr14(&mut t).map_err(|e| e.why)?;
    v.absorb_br14(&mut t).map_err(|e| e.why)?;
    let (_, s, l) = v.st.shape;
    if v.rs_open() || v.rs_clear() {
        let (f, a, m) = super::tests::rs_vecs(s, l);
        let f = if v.rs_open() { f } else { Vec::new() };
        v.absorb_rs14(&mut t, &f, &a, &m).map_err(|e| e.why)?;
    } else {
        v.absorb_rs14(&mut t, &[], &vec![Vec::new(); l as usize], &vec![Vec::new(); l as usize]).map_err(|e| e.why)?;
    }
    v.p2(0).map_err(|e| e.why)?;
    v.begin(0).map_err(|e| e.why)?;
    let cs = vec![Commitment { root: [1; 32], log_n: 18, log_m: 6, layer: 0, oracle: 1, mode: MODE_H1K3E }];
    let stm = Statement {
        field_id: super::FIELD_GF3,
        regime: Regime::Unique,
        params: SETTLED,
        layer: 0,
        mode: MODE_H1K3E,
        shapes: vec![Shape { log_n: 18, log_m: 6, oracle: 1 }],
    };
    let mut ch = crate::fasr_next::fs::Blake3Chain::new_versioned(4, b"v4v-test-c", 0, super::FIELD_GF3, &[0u8; 32]);
    v.finish(0, &mut ch, &stm, &SETTLED, &cs, &[Vec::new()]).map(|_| ()).map_err(|e| e.why)
}

/// A 0xF4 mode-7 layer with no lin list is refused by name at the TestShapes
/// door; control: the same file under version-4 bytes (no Part F) is not refused by it.
#[cfg(all(feature = "field_k3", feature = "stmt_dev"))]
#[test]
fn testshapes_refuses_a_0xf4_mode7_layer_with_no_lin_list() {
    let mut n = 0;
    let e = drive(Doors::TestShapes, zkml_verifier::fasr_next::STMT_DEV).expect_err("refused");
    n += 1;
    assert_eq!(e, NAME, "refused by name");
    let c = drive(Doors::TestShapes, STMT_V14).expect_err("the empty wire stops later");
    n += 1;
    assert_ne!(c, NAME, "control: no Part F, no policy refusal");
    crate::resident::reduce::masked_port::set_statement(false);
    assert_eq!(n, 2);
}

/// The Kat door refuses the same layer by the same name.
#[cfg(all(feature = "field_k3", feature = "stmt_dev"))]
#[test]
fn kat_refuses_a_0xf4_mode7_layer_with_no_lin_list() {
    let e = drive(Doors::Kat, zkml_verifier::fasr_next::STMT_DEV).expect_err("refused");
    assert_eq!(e, NAME, "refused by name");
    crate::resident::reduce::masked_port::set_statement(false);
}

/// The Record arm reached through the verifier (open_v4 stops a private file
/// first at dev_door, port_tests.rs:480) refuses by the same name.
#[cfg(all(feature = "field_k3", feature = "stmt_dev"))]
#[test]
fn record_arm_refuses_a_0xf4_mode7_layer_with_no_lin_list() {
    let e = drive(Doors::Record, zkml_verifier::fasr_next::STMT_DEV).expect_err("refused");
    assert_eq!(e, NAME, "refused by name");
    crate::resident::reduce::masked_port::set_statement(false);
}
