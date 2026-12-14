//! Head-shape tables of the port lists (R-b2 B14 to B16, sprint spec 1.2): the 1B lists are a
//! regression, the Nano lists follow the formulas of the spec, and the paired controls of Lane 2
//! (M2-a, M2-b) fail where the spec says. Author: Deepak Buddha.
use super::*;
use crate::goldilocks::Goldilocks;

fn zero() -> E {
    lift(Goldilocks::from(0u64))
}

/// The pre-parameterization generator, literally (32 heads, 8 groups, group size 4).
fn legacy_edges_1b() -> Vec<FormbEdge> {
    let head = |h: usize| 5 + 7 * h;
    let kv = |g: usize| 5 + 7 * 32 + 3 * g;
    let mut e = vec![(2, 0, 3, 0), (3, 0, 4, 1), (254, 0, 255, 1)];
    for h in 0..32 {
        for j in 0..4 {
            e.push((head(h) + 1 + j, 0, head(h) + 5, j));
            e.push((head(h) + 1 + j, 1, kv(h / 4), 4 * (h % 4) + j));
        }
        e.push((head(h), 1, kv(h / 4) + 2, h % 4));
    }
    e
}

/// The pre-parameterization unit list, literally.
fn legacy_units_1b() -> Vec<&'static str> {
    let mut v = vec!["swiglu", "normed_batch", "normed_wide_join", "mlp_norm", "x2_batch"];
    for _ in 0..32 {
        v.extend(["av_mm", "scores_mm", "scores_mm", "scores_mm", "scores_mm", "q_join", "q_rope"]);
    }
    for _ in 0..8 {
        v.extend(["k_batch", "k_rope", "v_batch"]);
    }
    v.extend(["n1_batch", "n1_norm", "x_batch"]);
    v
}

/// One closing per unit of the layer, every final bound by exactly the listed edges.
fn closings(sites: &[&'static str], edges: &[FormbEdge]) -> Vec<Closing> {
    let mut cl: Vec<Closing> = sites
        .iter()
        .map(|&s| {
            let nf = if matches!(s, "mm" | "hadamard") { 2 } else { 1 };
            Closing {
                site: s,
                eps: zero(),
                point: Vec::new(),
                v: zero(),
                sigma: zero(),
                kappas: Vec::new(),
                finals: vec![zero(); nf],
                layer: Some(0),
                edges: Vec::new(),
                bound: vec![false; nf],
                edge_err: None,
                call: s,
                clear: vec![None; nf],
                fold: zero(),
                degs: Vec::new(),
            }
        })
        .collect();
    for &(s, a, _, _) in edges {
        cl[s].bound[a] = true;
    }
    cl
}

#[test]
fn the_1b_lists_equal_the_legacy_generators_and_constants() {
    reset_heads();
    assert_eq!(heads(), HEADS_1B);
    assert_eq!(port_units(), legacy_units_1b());
    assert_eq!(formb_edge_list_full(), legacy_edges_1b());
    assert_eq!((port_units().len(), formb_edge_list_full().len()), (256, FORMB_B_PER_LAYER));
    assert_eq!(formb_b_per_layer(), 291);
    assert_eq!((vf_per_layer(), finals_per_layer()), (VF_ALL_PER_LAYER, FINALS_PER_LAYER));
    assert_eq!(vf_list(), [VF_AT_C1A.to_vec(), VF_C_AT_C1A.to_vec()].concat());
    assert_eq!(vf_at_c1a_for(32, 8), VF_AT_C1A);
    assert_eq!(vf_c_at_c1a_for(32, 8), VF_C_AT_C1A);
    assert_eq!((vf_class_a_for(32, 8), vf_class_c_for(32, 8)), (VF_PER_LAYER, VF_C_PER_LAYER));
    assert_eq!(
        (port_unit_count_for(32, 8), finals_per_layer_for(32, 8), formb_b_per_layer_for(32)),
        (256, 417, 291)
    );
}

#[test]
fn the_nano_lists_follow_the_spec_formulas() {
    let _g = HeadsGuard::new(4, 1).unwrap();
    assert_eq!(heads(), HEADS_NANO);
    let units = port_units();
    assert_eq!(units.len(), 39);
    assert_eq!(port_unit_count_for(4, 1), 39);
    assert_eq!(units.len(), 5 + 7 * 4 + 3 * 1 + 3);
    // 5 head-free units, 4 head blocks of 7, 1 group block of 3, 3 tail units
    assert_eq!(&units[..5], &["swiglu", "normed_batch", "normed_wide_join", "mlp_norm", "x2_batch"]);
    assert_eq!(units[5], "av_mm");
    assert_eq!(&units[33..36], &["k_batch", "k_rope", "v_batch"]);
    assert_eq!(&units[36..], &["n1_batch", "n1_norm", "x_batch"]);
    let e = formb_edge_list_full();
    assert_eq!((e.len(), formb_b_per_layer(), formb_b_per_layer_for(4)), (39, 39, 4 * 9 + 3));
    assert_eq!(e[2], (37, 0, 38, 1), "tail edge: n1_norm to x_batch");
    assert_eq!((units[37], units[38]), ("n1_norm", "x_batch"));
    // group size 4: head h reads the one kv group at ports 4 (h mod 4) + j
    assert!(e.contains(&(6, 1, 33, 0)) && e.contains(&(30, 1, 33, 15)) && e.contains(&(26, 1, 35, 3)));
    assert!(e.iter().all(|&(s, _, d, _)| s < d && d < units.len()));
    assert_eq!((vf_all_per_layer_for(4, 1), vf_class_a_for(4, 1), vf_class_c_for(4, 1)), (21, 15, 6));
    assert_eq!(vf_per_layer(), 21);
    assert_eq!((finals_per_layer(), finals_per_layer_for(4, 1)), (60, 60));
    let l = vf_list();
    let at = |site: &str, kind: &str| l.iter().find(|x| x.0 == site && x.1 == kind && x.2 == 0).map(|x| x.3);
    assert_eq!((at("av_mm", "mm"), at("q_join", "batch"), at("k_batch", "batch"), at("v_batch", "batch")), (Some(4), Some(4), Some(1), Some(1)));
    assert_eq!((at("q_rope", "rope"), at("k_rope", "rope"), at("swiglu", "hadamard")), (Some(4), Some(1), Some(1)));
}

#[test]
fn the_guard_restores_the_previous_shape_and_bad_shapes_are_refused_by_name() {
    reset_heads();
    {
        let _g = HeadsGuard::new(4, 1).unwrap();
        assert_eq!(heads(), (4, 1));
    }
    assert_eq!(heads(), HEADS_1B);
    for (q, kv) in [(0, 0), (4, 0), (0, 1), (6, 4), (3, 2)] {
        assert!(check_heads(q, kv).unwrap_err().starts_with(NAME_HEADS), "({q}, {kv})");
        assert!(set_heads(q, kv).is_err() && HeadsGuard::new(q, kv).is_err());
        assert_eq!(heads(), HEADS_1B, "a refused shape leaves the shape unchanged");
        assert!(formb_edge_list_for(q, kv).is_empty());
    }
    set_heads(4, 1).unwrap();
    assert_eq!(heads(), HEADS_NANO);
    reset_heads();
}

#[test]
fn the_nano_layer_checks_pass_on_an_honest_layer_and_refuse_the_paired_mutants() {
    let _g = HeadsGuard::new(4, 1).unwrap();
    let (sites, edges) = formb_layer();
    assert_eq!((sites.len(), edges.len()), (39, 39));
    let cl = closings(&sites, &edges);
    assert_eq!(formb_layer_check(&cl), Ok(39), "control: the honest Nano layer is bound");
    // M2-b: the tail edge is not bound by its receiver
    let tail = edges[2];
    assert_eq!(tail, (37, 0, 38, 1));
    let mut lost = closings(&sites, &edges);
    lost[tail.0].bound[tail.1] = false;
    let e = formb_layer_check(&lost).unwrap_err();
    assert!(e.starts_with(NAME_EDGE_UNBOUND) && e.ends_with("37.0 -> 38.1"), "{e}");
    // M2-b': the tail edge is dropped from the list but still bound: the count refuses
    let short: Vec<FormbEdge> = edges.iter().copied().filter(|&x| x != tail).collect();
    EDGES_TEST.with(|c| *c.borrow_mut() = Some((sites.clone(), short)));
    let e = formb_layer_check(&cl).unwrap_err();
    EDGES_TEST.with(|c| *c.borrow_mut() = None);
    assert!(e.starts_with(NAME_EDGE_COUNT), "{e}");
}

#[test]
fn m2a_the_1b_lists_at_nano_closings_are_refused() {
    let nano = {
        let _g = HeadsGuard::new(4, 1).unwrap();
        let (sites, edges) = formb_layer();
        closings(&sites, &edges)
    };
    // M2-a: the shape stays at 0..32 / 0..8 while the layer has 4 heads
    reset_heads();
    let e = formb_layer_check(&nano).unwrap_err();
    assert!(e.starts_with(NAME_EDGE_SITE), "{e}");
    assert_ne!(vf_per_layer(), 21);
    assert_ne!(formb_b_per_layer(), 39);
    // control: the same layer under its own shape passes
    let _g = HeadsGuard::new(4, 1).unwrap();
    assert_eq!(formb_layer_check(&nano), Ok(39));
}
