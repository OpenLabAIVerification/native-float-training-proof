//! Llama Nano 8M proof-end layout (TV M1 spec sections 1.1 and 3.1, author
//! Deepak Buddha): the oracle-5 census (9,699,328 cells), the oracle-6
//! censuses (909,568 forward cells, `(20, 3)`; 9,564,672 with the gradient
//! slots, `(24, 3)`), the 1B layouts unchanged, the Ligero width floor, and
//! the paired mutants M1-a (a 1B slot log kept at Nano) and M1-b (the
//! `NAME_PE_DIMS` check removed).
//!
//! Spec 1.1 sizes oracle 5 with 512 pads per row, `(24, 6)`. A mode-7 row
//! carries `2^19` pad coefficients (`ZK_PAD_COEFFS_MODEL`), so the registered
//! shape is `(26, 6)`; both numbers are asserted below.
//!
//! Run: `cargo test --features skel --test tv_nano_layout`.
#![cfg(feature = "skel")]

use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::skel::v4::{dims_1b, dims_nano, end, pd_dims, EndLayout, EndSlot, NAME_PE_DIMS};

const MODEL: u32 = 5;
const BOUNDARY: u32 = 6;

fn nano(bwd: bool) -> EndLayout {
    EndLayout::pe_dims(&dims_nano(256, 8), bwd).expect("Nano layout")
}

fn log(l: &EndLayout, name: &str, oracle: u32) -> u32 {
    l.slot(name, oracle).unwrap_or_else(|| panic!("no slot {name}")).log_size
}

fn cells_of(l: &EndLayout, oracle: u32, pred: impl Fn(&EndSlot) -> bool) -> u64 {
    l.slots.iter().filter(|s| s.oracle == oracle && pred(s)).map(|s| 1u64 << s.log_size).sum()
}

fn render(l: &EndLayout) -> String {
    let mut o = format!("PE 1 {} {} model {} {} boundary {} {}\n", l.seq, l.layers, l.model.0, l.model.1, l.boundary.0, l.boundary.1);
    for s in &l.slots {
        o += &format!("{} {} {} {}\n", s.oracle, s.name, s.offset, s.log_size);
    }
    o
}

/// The expected log of a Nano slot by name (the layout KAT of this file).
fn kat_log(name: &str) -> Option<u32> {
    if name == "x0" {
        return Some(16);
    }
    let kind = name.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end_matches('_');
    Some(match kind {
        "embedding" | "unembedding" | "g_embedding" => 20,
        "gate" | "up" | "down" | "g_gate" | "g_up" | "g_down" => 18,
        "wq" | "wo" | "g_wq" | "g_wo" => 16,
        "wk" | "wv" | "g_wk" | "g_wv" => 14,
        "x0" => 16,
        "rowscale_mult" => 19,
        "msc" => 18,
        "logit_col" => 12,
        "logit_limb_mult" => 15,
        "rowscale_vec" | "drms_dot" | "ce_denom" => 8,
        "g_attn_norm" | "g_mlp_norm" | "g_final_norm" => 8,
        "tgt" => 20,
        "attn_norm" | "mlp_norm" | "final_norm" => 8,
        _ => return None,
    })
}

fn kat_ok(l: &EndLayout) -> bool {
    l.slots.iter().all(|s| kat_log(&s.name) == Some(s.log_size))
}

fn heads(n: usize) -> Vec<Vec<B>> {
    vec![vec![B::from(0u64); 1 << 14]; n]
}

/// The detectors that fire on a Nano layout: the dims derivation, the layout
/// KAT and the fused head matrix of `wq_0` (4 heads of 2^14) and `wk_0` (1).
fn detectors(l: &EndLayout) -> Vec<&'static str> {
    let mut d = Vec::new();
    if l.validate_for_dims().is_err() {
        d.push("derivation");
    }
    if !kat_ok(l) {
        d.push("kat");
    }
    let mut out = end::SlotData::new();
    if end::fused(&mut out, l, "wq_0", &heads(4)).is_err() || end::fused(&mut out, l, "wk_0", &heads(1)).is_err() {
        d.push("fused");
    }
    d
}

#[test]
fn oracle_5_census_is_9_699_328_cells_at_24_6() {
    let l = nano(false);
    assert_eq!(l.cells(MODEL), 2 * (1 << 20) + 8 * 950_272);
    assert_eq!(l.cells(MODEL), 9_699_328);
    assert_eq!(l.model, (26, 6), "mode-7 pads of 2^19 per row");
    // Spec 1.1 (512 pads per row): 24. A row of 2^18 cannot hold 2^19 pad coefficients.
    assert_eq!((l.cells(MODEL) + (512 << 6)).next_power_of_two().trailing_zeros(), 24);
    assert_eq!((l.slots.iter().filter(|s| s.oracle == MODEL).count(), l.layers, l.seq), (2 + 7 * 8, 8, 256));
    assert_eq!((log(&l, "embedding", MODEL), log(&l, "unembedding", MODEL)), (20, 20));
    for i in 0..8 {
        let at = |n: &str| log(&l, &format!("{n}_{i}"), MODEL);
        assert_eq!([at("gate"), at("up"), at("down")], [18; 3]);
        assert_eq!([at("wq"), at("wo")], [16; 2]);
        assert_eq!([at("wk"), at("wv")], [14; 2]);
    }
    assert!(l.cells(MODEL) <= l.pad_start(MODEL), "slots end below the mode-7 pad slot");
}

#[test]
fn oracle_6_forward_census_is_909_568_cells_at_20_3() {
    let l = nano(false);
    assert_eq!(l.cells(BOUNDARY), (1 << 16) + (1 << 19) + (1 << 18) + 5 * (1 << 12) + (1 << 15) + 17 * (1 << 8));
    assert_eq!(l.cells(BOUNDARY), 909_568);
    assert_eq!(l.boundary, (20, 3));
    assert_eq!(log(&l, "x0", BOUNDARY), 16, "x0 row log is d_model: 8, plus 8 for S");
    for j in 0..5 {
        assert_eq!(log(&l, &format!("logit_col_{j}"), BOUNDARY), 12);
    }
    assert_eq!(l.slots.iter().filter(|s| s.oracle == BOUNDARY && s.name.starts_with("rowscale_vec_")).count(), 17);
    assert!(l.slots.iter().all(|s| !s.name.starts_with("g_") && s.name != "tgt" && !s.name.starts_with("drms_dot_")));
    assert!(l.cells(BOUNDARY) <= l.pad_start(BOUNDARY));
}

#[test]
fn oracle_6_with_gradients_is_9_564_672_cells_at_24_3() {
    let (f, w) = (nano(false), nano(true));
    let grads = cells_of(&w, BOUNDARY, |s| s.name.starts_with("g_"));
    assert_eq!(grads, 8_655_104, "1 gradient cell per parameter, gains unfolded");
    assert_eq!(f.cells(BOUNDARY) + grads, 9_564_672);
    assert_eq!((w.boundary, w.model), ((24, 3), (26, 6)));
    // Spec 2.5 slots on top of the census above: tgt (S x V), drms_dot_0..2L, ce_denom (S).
    assert_eq!(log(&w, "tgt", BOUNDARY), 20);
    assert_eq!((0..17).map(|r| log(&w, &format!("drms_dot_{r}"), BOUNDARY)).collect::<Vec<_>>(), vec![8; 17]);
    assert_eq!(log(&w, "ce_denom", BOUNDARY), 8);
    assert_eq!(w.cells(BOUNDARY), 9_564_672 + (1 << 20) + 18 * 256);
    assert_eq!(w.cells(BOUNDARY), 10_617_856);
    let (e, g) = (log(&w, "g_embedding", BOUNDARY), |n: &str, i: u32| log(&w, &format!("g_{n}_{i}"), BOUNDARY));
    assert_eq!(e, 20, "g_embedding covers both vocab uses of the tied embedding");
    assert_eq!([g("gate", 7), g("up", 7), g("down", 7), g("wq", 7), g("wo", 7), g("wk", 7), g("wv", 7)], [18, 18, 18, 16, 16, 14, 14]);
    assert_eq!([g("attn_norm", 7), g("mlp_norm", 7), log(&w, "g_final_norm", BOUNDARY)], [8; 3]);
    assert!(w.cells(BOUNDARY) <= w.pad_start(BOUNDARY));
    assert_eq!(w.ell_max(), 21, "boundary 24 - 3");
    // bwd adds only the 17 norm gains to oracle 5; the weight slots keep their offsets.
    let (mf, mw): (Vec<_>, Vec<_>) = (f.slots.iter().filter(|s| s.oracle == MODEL).collect(), w.slots.iter().filter(|s| s.oracle == MODEL).collect());
    assert_eq!(mw[..mf.len()], mf[..]);
    assert_eq!(mw.len() - mf.len(), 17);
    assert_eq!(w.cells(MODEL), 9_699_328 + 17 * 256);
    assert!(w.cells(MODEL) <= w.pad_start(MODEL));
    // Rung C3 (gains folded into the weights): no gain slots, no gain gradients.
    let c3 = EndLayout::pe_dims_opts(&dims_nano(256, 8), true, false).unwrap();
    assert_eq!(c3.cells(MODEL), 9_699_328);
    assert_eq!(cells_of(&c3, BOUNDARY, |s| s.name.starts_with("g_")), 8_650_752);
    assert!(c3.slot("g_final_norm", BOUNDARY).is_none() && c3.slot("final_norm", MODEL).is_none());
    assert_eq!(c3.boundary, (24, 3));
}

#[test]
fn every_nano_slot_is_aligned_disjoint_and_named_by_the_kat() {
    for l in [nano(false), nano(true)] {
        for o in [MODEL, BOUNDARY] {
            let mut v: Vec<&EndSlot> = l.slots.iter().filter(|s| s.oracle == o).collect();
            v.sort_by_key(|s| s.offset);
            let mut end = 0u64;
            for s in v {
                assert!(s.offset >= end, "{} overlaps", s.name);
                assert_eq!(s.offset % (1u64 << s.log_size), 0, "{} is aligned", s.name);
                end = s.offset + (1u64 << s.log_size);
            }
        }
        assert!(kat_ok(&l), "layout KAT, bwd={}", l.bwd);
        assert!(l.validate_for_dims().is_ok());
        assert!(l.check_pd_dims([8, 256, 256, 4, 1, 64, 1024]).is_ok());
        let mut names: Vec<_> = l.slots.iter().map(|s| (s.oracle, s.name.clone())).collect();
        names.sort();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "slot names are unique");
    }
}

#[test]
fn the_fused_head_matrix_passes_at_nano() {
    let l = nano(false);
    let mut out = end::SlotData::new();
    // 16 = 14 + 2 (4 heads) for wq and wo; 14 = 14 + 0 (1 head) for wk and wv.
    for (n, h) in [("wq_3", 4), ("wo_3", 4), ("wk_3", 1), ("wv_3", 1)] {
        assert!(end::fused(&mut out, &l, n, &heads(h)).is_ok(), "{n}");
    }
    assert_eq!(out.len(), 4 + 4 + 1 + 1);
    assert!(end::fused(&mut out, &l, "wk_3", &heads(2)).is_err(), "2 heads do not fill a 2^14 slot");
    assert!(end::fused(&mut out, &l, "wq_3", &heads(1)).is_err(), "1 head does not fill a 2^16 slot");
}

#[test]
fn the_1b_layouts_are_unchanged() {
    let want = include_str!("../src/skel/testdata/pe_slots_9da02bf6.txt");
    let got: String = [(128, 1), (128, 16), (4096, 16)].iter().map(|&(s, l)| render(&EndLayout::pe(1, s, l).unwrap())).collect();
    assert_eq!(got, want, "pe(1, S, L) is the exact 1B wrapper");
    for (s, l) in [(128u32, 1u32), (128, 16), (4096, 16)] {
        assert_eq!(EndLayout::pe(1, s, l).unwrap(), EndLayout::pe_dims(&dims_1b(s, l), false).unwrap());
    }
    let c = EndLayout::pe(1, 4096, 16).unwrap();
    assert_eq!((c.model, c.boundary, c.cells(MODEL), c.cells(BOUNDARY)), ((31, 6), (24, 3), 1_509_949_440, 9_998_336));
    assert_eq!(c.msc_base(), 8_912_896);
}

#[test]
fn private_weights_at_nano_do_not_reach_the_ligero_width_floor() {
    // S 256 x d_h 64 = 2^14 cells; the first width that hides at T = 342 is 2^13.
    assert_eq!(zkml_reduction::resident::reduce::activation_width_refusal(8, 6), None);
    // Control: 2^12 cells refuse by name, so the check is live.
    let e = zkml_reduction::resident::reduce::activation_width_refusal(6, 6).expect("2^12 must refuse");
    assert!(e.contains("below the narrowest width"), "{e}");
}

#[test]
fn the_registry_holds_the_derived_shapes() {
    let d = dims_nano(256, 8);
    for (bwd, gains) in [(false, false), (false, true), (true, true), (true, false)] {
        let lay = EndLayout::pe_dims_registered_opts(&d, bwd, gains).unwrap_or_else(|e| panic!("bwd {bwd} gains {gains}: {e}"));
        assert_eq!((lay.bwd, lay.gains), (bwd, gains));
    }
    assert_eq!(EndLayout::pe_dims_registered(&d, false).unwrap(), nano(false));
    assert_eq!(EndLayout::pe_dims_registered(&d, true).unwrap(), nano(true));
    assert!(EndLayout::pe_dims_registered(&dims_nano(256, 8), true).is_ok());
    let e = EndLayout::pe_dims_registered(&dims_nano(256, 3), false).unwrap_err();
    assert!(e.contains("is not registered"), "{e}");
    // The 1B dims at the 1B registered shapes only.
    assert!(EndLayout::pe_dims_registered(&dims_1b(4096, 16), false).is_ok());
    assert!(EndLayout::pe_dims_registered(&dims_1b(4096, 16), true).is_err());
}

#[test]
fn bad_dims_are_refused_not_wrapped() {
    let mut d = dims_nano(256, 8);
    d.n_layers = 0;
    assert!(EndLayout::pe_dims(&d, false).is_err());
    d.n_layers = 257;
    assert!(EndLayout::pe_dims(&d, false).is_err());
    let mut d = dims_nano(256, 8);
    d.n_q_heads = 3;
    d.n_kv_heads = 2;
    assert!(EndLayout::pe_dims(&d, false).is_err(), "q heads must be a multiple of kv heads");
    // Nano is not a 1B layout: the 1B wrapper never answers for it.
    assert!(EndLayout::pe(1, 256, 8).is_err());
}

/// M1-a: a 1B slot log kept at Nano. The detectors are silent on the real
/// layout (control) and fire on each mutant.
#[test]
fn m1_a_a_1b_slot_log_at_nano_is_refused() {
    assert!(detectors(&nano(false)).is_empty(), "control: the real layout trips nothing");
    assert!(detectors(&nano(true)).is_empty());
    // Gate, up and down keep log 24.
    let mut gate24 = nano(false);
    for s in gate24.slots.iter_mut().filter(|s| matches!(s.name.split('_').next(), Some("gate" | "up" | "down")) && s.oracle == MODEL) {
        s.log_size = 24;
    }
    let d = detectors(&gate24);
    assert!(d.contains(&"derivation") && d.contains(&"kat"), "gate 24: {d:?}");
    // wq, wo, wk and wv keep their 1B logs 22 and 20: the fused check refuses.
    let mut heads1b = nano(false);
    for s in heads1b.slots.iter_mut().filter(|s| s.oracle == MODEL) {
        match s.name.split('_').next() {
            Some("wq" | "wo") => s.log_size = 22,
            Some("wk" | "wv") => s.log_size = 20,
            _ => {}
        }
    }
    let d = detectors(&heads1b);
    assert!(d.contains(&"fused") && d.contains(&"derivation") && d.contains(&"kat"), "1B head logs: {d:?}");
    // The whole 1B table at the Nano dims.
    let mut all = EndLayout::pe(1, 128, 1).unwrap();
    all.dims = nano(false).dims;
    assert!(all.validate_for_dims().is_err());
}

/// M1-b: the `NAME_PE_DIMS` check removed. The gate asks the checker to refuse
/// a statement whose dims are not the layout's; the real checker passes the
/// gate, the mutant (no check) fails it.
#[test]
fn m1_b_the_pe_dims_check_is_what_refuses_a_1b_statement_on_a_nano_layout() {
    type Check = dyn Fn(&EndLayout, [u32; 7]) -> Result<(), String>;
    fn gate(check: &Check) -> bool {
        let n = nano(false);
        let one_b = pd_dims(&dims_1b(4096, 16));
        let honest = check(&n, pd_dims(&dims_nano(256, 8))).is_ok() && check(&EndLayout::pe(1, 4096, 16).unwrap(), one_b).is_ok();
        let forged_1b_on_nano = check(&n, one_b).is_err_and(|e| e.starts_with(NAME_PE_DIMS));
        let forged_nano_on_1b = check(&EndLayout::pe(1, 4096, 16).unwrap(), pd_dims(&dims_nano(256, 8))).is_err();
        // One changed field (layers) is enough.
        let mut near = pd_dims(&dims_nano(256, 8));
        near[0] = 7;
        honest && forged_1b_on_nano && forged_nano_on_1b && check(&n, near).is_err()
    }
    let real: &Check = &|l, pd| l.check_pd_dims(pd);
    let mutant: &Check = &|_, _| Ok(());
    assert!(gate(real), "control: the real check passes the gate");
    assert!(!gate(mutant), "M1-b: with the check removed, a 1B-dims statement on a Nano layout passes and the gate fails");
}
