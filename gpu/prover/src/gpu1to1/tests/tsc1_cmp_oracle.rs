//! Oracle O-8 (check a): the T-SC1 pair needs 2 weight sets. 2nd author's tests, from the
//! statement (A1W STATE O-8), not from the body of `weights_differ`. Credit: Deepak Buddha.
use super::tsc1_cmp::{compare_pair, weights_differ, Window, WeightSet, SAME_WEIGHTS};

const H1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const H2: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const H3: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const H4: &str = "4444444444444444444444444444444444444444444444444444444444444444";

fn log(path: &str) -> String {
    format!("S  other=1\nS  ZKML_STMT_MANIFEST={path}\nS  tail=2\n")
}
fn man(zkll: &str, w: &str) -> String {
    format!("zkll_sha256={zkll}\nweights_sha256={w}\n")
}
fn run(la: &str, lb: &str, ta: &str, tb: &str) -> Result<(), String> {
    let (wa, wb) = (WeightSet { path: "/m/a", text: ta }, WeightSet { path: "/m/b", text: tb });
    weights_differ(la, lb, &wa, &wb)
}

#[test]
fn oracle_o8_two_distinct_weight_sets_pass() {
    let (a, b) = (log("/m/a"), log("/m/b"));
    run(&a, &b, &man(H1, H2), &man(H3, H4)).expect("distinct sets");
}

#[test]
fn oracle_o8_equal_digest_is_refused_by_name() {
    let (a, b) = (log("/m/a"), log("/m/b"));
    let cases = [
        ("equal zkll", man(H1, H2), man(H1, H4)),
        ("equal weights", man(H1, H2), man(H3, H2)),
        ("both equal", man(H1, H2), man(H1, H2)),
    ];
    for (n, ta, tb) in cases {
        let e = run(&a, &b, &ta, &tb).expect_err(n);
        assert!(e.contains(SAME_WEIGHTS), "{n}: {e}");
    }
    // 1 row bound twice: the same path and text on both sides
    let la = log("/m/a");
    let w = WeightSet { path: "/m/a", text: &man(H1, H2) };
    let w2 = WeightSet { path: "/m/a", text: &man(H1, H2) };
    assert!(weights_differ(&la, &la, &w, &w2).expect_err("same row").contains(SAME_WEIGHTS));
}

#[test]
fn oracle_o8_bad_manifest_line_is_refused() {
    let ok = log("/m/a");
    let okb = log("/m/b");
    let (ta, tb) = (man(H1, H2), man(H3, H4));
    let bad_logs = [
        ("missing line", "S  other=1\n".to_string()),
        ("unset", "S  ZKML_STMT_MANIFEST=<unset>\n".to_string()),
        ("2 values", "S  ZKML_STMT_MANIFEST=/m/a\nS  ZKML_STMT_MANIFEST=/m/x\n".to_string()),
        ("not the given path", log("/m/other")),
    ];
    for (n, bad) in &bad_logs {
        assert!(run(bad, &okb, &ta, &tb).is_err(), "a side, {n}");
        assert!(run(&ok, &bad.replace("/m/a", "/m/b"), &ta, &tb).is_err(), "b side, {n}");
    }
    // the same value twice is not 2 different values
    let twice = "S  ZKML_STMT_MANIFEST=/m/a\nS  ZKML_STMT_MANIFEST=/m/a\n";
    run(twice, &okb, &ta, &tb).expect("same value twice");
}

#[test]
fn oracle_o8_manifest_value_must_be_64_hex() {
    let (a, b) = (log("/m/a"), log("/m/b"));
    let short = &H1[..63];
    let long = format!("{H1}1");
    let nonhex = format!("{}g", &H1[..63]);
    for bad in [short.to_string(), long, nonhex, String::new()] {
        for key in 0..2 {
            let ta = if key == 0 { man(&bad, H2) } else { man(H1, &bad) };
            assert!(run(&a, &b, &ta, &man(H3, H4)).is_err(), "a: {bad:?} key {key}");
            assert!(run(&a, &b, &man(H3, H4), &ta).is_err(), "b: {bad:?} key {key}");
        }
    }
}

#[test]
fn oracle_o8_compare_pair_refuses_1_weight_set_before_the_proof_compare() {
    // empty windows would fail the proof compare; the weight check names SAME_WEIGHTS first
    let w = Window { off: &[], on: &[] };
    let (a, b) = (log("/m/a"), log("/m/b"));
    let same = man(H1, H2);
    let (ma, mb) = (WeightSet { path: "/m/a", text: &same }, WeightSet { path: "/m/b", text: &same });
    let e = compare_pair(&a, &b, &w, &w, "row", &ma, &mb).expect_err("1 weight set");
    assert!(e.contains(SAME_WEIGHTS), "{e}");
    // control: 2 sets reach the proof compare, which refuses for another reason
    let (t1, t2) = (man(H1, H2), man(H3, H4));
    let (mc, md) = (WeightSet { path: "/m/a", text: &t1 }, WeightSet { path: "/m/b", text: &t2 });
    let e = compare_pair(&a, &b, &w, &w, "row", &mc, &md).expect_err("proof compare");
    assert!(!e.contains(SAME_WEIGHTS), "{e}");
}
