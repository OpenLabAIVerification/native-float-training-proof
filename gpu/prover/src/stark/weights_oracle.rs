//! Oracle O-9 (check b): the checkpoint grid check. 2nd author's tests, from the statement
//! (A1W STATE O-9), not from the body of `grid_ok_at`. Credit: Deepak Buddha.
use super::weights::{grid_ok_at, ZKLL_GRID_REFUSED};

#[test]
fn oracle_o9_accepts_when_the_process_grid_is_not_ocp448() {
    for h in [None, Some("ocp448"), Some("pierre480"), Some("")] {
        grid_ok_at(h, false).unwrap_or_else(|e| panic!("{h:?}: {e}"));
    }
}

#[test]
fn oracle_o9_accepts_a_header_that_names_ocp448() {
    grid_ok_at(Some("ocp448"), true).expect("ocp448 under ocp448");
}

#[test]
fn oracle_o9_refuses_other_headers_under_ocp448() {
    let e = grid_ok_at(None, true).expect_err("no key");
    assert!(e.starts_with(ZKLL_GRID_REFUSED), "{e}");
    assert!(e.contains("none (the retired 480 grid)"), "{e}");
    for h in ["pierre480", "480", "", "ocp44", "ocp4488"] {
        let e = grid_ok_at(Some(h), true).expect_err(h);
        assert!(e.starts_with(ZKLL_GRID_REFUSED), "{h}: {e}");
        assert!(e.contains(h), "{h}: {e}");
    }
}
