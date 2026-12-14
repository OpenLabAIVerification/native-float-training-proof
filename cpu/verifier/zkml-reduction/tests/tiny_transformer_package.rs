//! Package metadata and routing tests only. Synthetic roots are not proofs.
use std::sync::OnceLock;
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Root},
    hash_pcs::LigeroCommitment,
    private_training::{
        tiny_transformer as tiny, tiny_transformer_inputs as inputs,
        tiny_transformer_layout as layout, tiny_transformer_model_graph as model,
        tiny_transformer_package::{
            Coordinator, Event, Header, HelperRole, JoinKind, Plan, RootRef,
        },
        tiny_transformer_word_join as join,
    },
};
fn fixture() -> &'static (layout::Layout, Plan) {
    static DATA: OnceLock<(layout::Layout, Plan)> = OnceLock::new();
    DATA.get_or_init(|| {
        let recipe = model::recipe().unwrap();
        let l = layout::plan(&recipe).unwrap();
        let p = Plan::from_layout(&l).unwrap();
        (l, p)
    })
}
fn root(tag: usize) -> Root {
    let mut digest = [0xa5; 32];
    digest[..8].copy_from_slice(&(tag as u64 + 1).to_le_bytes());
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(digest, true),
    }
}
fn statement() -> tiny::Statement {
    tiny::statement_with_roots([0x79; 32], &(0..35).map(root).collect::<Vec<_>>()).unwrap()
}
fn header(plan: &Plan) -> Header {
    Header::new(
        &statement(),
        plan,
        (35..35 + plan.helpers.len()).map(root).collect(),
    )
    .unwrap()
}
#[test]
fn deterministic_census_covers_all_roots_without_resetting_a_budget() {
    let (l, p) = fixture();
    p.validate().unwrap();
    // Independent candidate diagnostic after exact finite unit-product/negation
    // simplifications, ordinary/repeated fixtures. Native reference unchanged.
    assert_eq!(
        (
            l.graph_nodes,
            l.source_words,
            l.page_count,
            l.parts.len(),
            p.helpers.len(),
            p.joins.len(),
            p.events.len(),
        ),
        (187565, 26984, 12, 195, 211, 14, 211)
    );
    assert_eq!(
        p.helpers
            .iter()
            .filter(|h| matches!(h.role, HelperRole::GlobalPage(_)))
            .count(),
        l.page_count
    );
    for page in 0..l.page_count {
        assert_eq!(p.helpers[page].role, HelperRole::GlobalPage(page));
        assert_eq!(p.helpers[page].words, layout::PAGE_WORDS);
    }
    assert!(p
        .helpers
        .iter()
        .all(|h| h.words > 0 && h.words <= layout::PAGE_WORDS));
    assert_eq!(p.joins[0].kind, JoinKind::Sources);
    assert_eq!(p.joins[0].roots.len(), 16);
    assert_eq!(p.joins[1].kind, JoinKind::Outputs);
    assert!(p.joins[1].roots.len() <= 32);
    assert!(p.expected_openings.iter().all(|&n| n > 0 && n <= 5));
    for i in 0..l.parts.len() {
        let helper = l.page_count + i;
        assert_eq!(p.helpers[helper].role, HelperRole::PacketPort(i));
        assert_eq!(p.helpers[helper].words, l.parts[i].port_nodes.len());
        assert_eq!(p.expected_openings[tiny::role_specs().len() + helper], 2);
        let occurrences = p
            .joins
            .iter()
            .filter(|j| j.roots.contains(&RootRef::Helper(helper)))
            .count();
        assert_eq!(
            occurrences, 1,
            "whole port {i} must occur in one aggregate join"
        );
    }
    for j in &p.joins {
        j.plan.validate().unwrap();
        assert!(j.roots.len() <= 32);
        let mut seen = std::collections::BTreeSet::new();
        assert!(j.roots.iter().all(|r| seen.insert(*r)));
    }
    let expected_events = (0..inputs::components_for(l.step).len())
        .map(Event::Input)
        .chain((0..p.joins.len()).map(Event::WordJoin))
        .chain((0..l.parts.len()).map(Event::Arithmetic))
        .collect::<Vec<_>>();
    assert_eq!(p.events, expected_events);
    let replicas = p
        .helpers
        .iter()
        .filter(|h| matches!(h.role, HelperRole::PageReplica { .. }))
        .count();
    eprintln!("package census: pages={} parts={} replicas={replicas} helpers={} joins={} events={} max_endpoint_openings={}",l.page_count,l.parts.len(),p.helpers.len(),p.joins.len(),p.events.len(),p.expected_openings.iter().max().unwrap());
}
#[test]
fn every_join_matches_the_approved_public_cell_map_and_padding_zero() {
    let (l, p) = fixture();
    let values = l.control_values();
    let mut boundaries = vec![Vec::new(); 35];
    for map in l.sources.iter().chain(&l.outputs) {
        let index = tiny::role_specs()
            .iter()
            .position(|s| s.role == map.role)
            .unwrap();
        boundaries[index] = map
            .words
            .iter()
            .map(|w| zkml_reduction::goldilocks::Goldilocks::from(values[w.node()]))
            .collect();
    }
    let helpers = p
        .helpers
        .iter()
        .map(|spec| match spec.role {
            HelperRole::GlobalPage(page) | HelperRole::PageReplica { page, .. } => {
                let mut page_words =
                    vec![zkml_reduction::goldilocks::Goldilocks::from(0u64); layout::PAGE_WORDS];
                for (out, &raw) in page_words
                    .iter_mut()
                    .zip(values.iter().skip(page * layout::PAGE_WORDS))
                {
                    *out = zkml_reduction::goldilocks::Goldilocks::from(raw);
                }
                page_words
            }
            HelperRole::PacketPort(part) => l.parts[part]
                .port_nodes
                .iter()
                .map(|&node| zkml_reduction::goldilocks::Goldilocks::from(values[node]))
                .collect(),
        })
        .collect::<Vec<_>>();
    for spec in &p.joins {
        let columns = spec
            .roots
            .iter()
            .map(|r| match r {
                RootRef::Boundary(i) => boundaries[*i].as_slice(),
                RootRef::Helper(i) => helpers[*i].as_slice(),
            })
            .collect::<Vec<_>>();
        join::check_values(&spec.plan, &columns).unwrap();
    }
    let output = &p.joins[1];
    assert_eq!(output.kind, JoinKind::Outputs);
    let last_page = l.page_count.checked_sub(1).unwrap();
    let logical = l.page_logical_words(last_page).unwrap();
    let last_helper = p
        .helpers
        .iter()
        .position(|h| h.role == HelperRole::GlobalPage(last_page))
        .unwrap();
    let last = output
        .roots
        .iter()
        .position(|r| *r == RootRef::Helper(last_helper))
        .unwrap();
    let padding = output
        .plan
        .pairs
        .iter()
        .filter(|pair| pair.left_slot == last && pair.left_index >= logical)
        .map(|pair| pair.left_index)
        .collect::<Vec<_>>();
    assert_eq!(
        padding,
        (logical..layout::PAGE_WORDS).collect::<Vec<_>>(),
        "every unused page word must be joined exactly once to an arithmetic +0 constant"
    );
}
#[test]
fn header_is_exact_bounded_expected_and_binds_later_helpers_before_challenges() {
    let (_, p) = fixture();
    let st = statement();
    let h = header(p);
    let encoded = h.to_bytes();
    let decoded = Header::from_bytes(&encoded, &st, p).unwrap();
    assert_eq!(decoded.digest(), h.digest());
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(Header::from_bytes(&trailing, &st, p).is_err());
    let mut forged = encoded.clone();
    let count_offset = 8 + 8 + st.to_bytes().len() + 96;
    forged[count_offset..count_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Header::from_bytes(&forged, &st, p).is_err());
    let mut altered = h.clone();
    altered.helpers[0] = root(0);
    assert!(altered.validate(&st, p).is_err());
    altered = h.clone();
    altered.helpers[0].variables += 1;
    assert!(altered.validate(&st, p).is_err());
    altered = h.clone();
    altered.helpers[0].commitment.hide = false;
    assert!(altered.validate(&st, p).is_err());
    altered = h.clone();
    altered.graph_sha256[0] ^= 1;
    assert!(altered.validate(&st, p).is_err());
    altered = h.clone();
    altered.statement.run[0] ^= 1;
    assert!(altered.validate(&st, p).is_err());
    let mut changed = p.clone();
    changed.helpers[0].words -= 1;
    assert!(changed.validate().is_err());
    let mut other_helpers = h.helpers.clone();
    *other_helpers.last_mut().unwrap() = root(999_999);
    let other = Header::new(&st, p, other_helpers).unwrap();
    let context = zkml_reduction::private_training::tiny_transformer_package::event_context;
    assert_ne!(
        context(&h, p, Event::WordJoin(0)).unwrap(),
        context(&other, p, Event::WordJoin(0)).unwrap()
    );
    assert_ne!(
        context(&h, p, Event::Arithmetic(0)).unwrap(),
        context(&other, p, Event::Arithmetic(0)).unwrap()
    );
    assert_eq!(
        context(&h, p, Event::Input(0)).unwrap(),
        context(&other, p, Event::Input(0)).unwrap()
    );
    assert!(Coordinator::new(&st, &h, p)
        .unwrap()
        .finish_inventory()
        .is_err());
    let mut session = Coordinator::new(&st, &h, p).unwrap();
    let empty = join::Proof {
        opening: pcs::Proof { responses: vec![] },
    };
    assert!(session.verify_join(0, &empty).is_err());
    assert_eq!(session.verified_events(), 0);
    assert!(session.finish_inventory().is_err());
    assert!(tiny::require_complete_proof(&st).is_err());
}
