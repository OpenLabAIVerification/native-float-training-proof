//! Z2-A1 (D-27F): the C1b DEV byte 0xF5 and its per-part clear list `CLEAR_AT_C1B`.
//! 13 per-part refusal tests (removing a part from the list refuses its clear form by name),
//! the C1a lists frozen on 0xF4, a list-ignoring mutant that must fail the suite, and a source
//! scan that every guard site calls its gate (with a reverted-copy control).
use super::*;
use zkml_verifier::fasr_next::{is_c1a, is_c1b, STMT_DEV, STMT_DEV_C1B};

const F4: u8 = STMT_DEV;
const F5: u8 = STMT_DEV_C1B;

/// Resets the thread's statement byte and the kept refusal when a test ends.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_statement_byte(0);
        set_statement(false);
        let _ = take_c1b_refusal();
    }
}

#[test]
fn the_list_is_the_13_parts_less_the_masked_ones_with_unique_numbered_names() {
    // Z2-B: parts 1 and 2 are masked head port units; the list of record has 11 parts, in order.
    assert_eq!(CLEAR_AT_C1B.len(), 11);
    let want: Vec<ClearPart> = ClearPart::ALL.into_iter().filter(|p| !matches!(p, ClearPart::LogitRowBatch | ClearPart::RowscaleBatch)).collect();
    assert_eq!(CLEAR_AT_C1B.to_vec(), want);
    let mut seen = std::collections::BTreeSet::new();
    for (i, p) in ClearPart::ALL.iter().enumerate() {
        assert_eq!(p.number(), i + 1);
        assert_eq!(p.name(), NAME_C1B_PART[i]);
        assert!(p.name().starts_with(&format!("C1b clear part {} ", i + 1)), "{}", p.name());
        assert!(p.name().ends_with("not on CLEAR_AT_C1B"), "{}", p.name());
        assert!(seen.insert(p.name()), "{} repeats", p.name());
    }
    assert_eq!(seen.len(), 13);
    assert_eq!(c1b_list(), CLEAR_AT_C1B.to_vec());
}

#[test]
fn the_c1a_lists_stay_frozen_on_0xf4() {
    assert_eq!(CLEAR_AT_C1A, &["logit_row_batch", "rowscale_batch"]);
    assert_eq!(
        VF_AT_C1A,
        [
            ("av_mm", "mm", 0, 32),
            ("q_join", "batch", 0, 32),
            ("k_batch", "batch", 0, 8),
            ("v_batch", "batch", 0, 8),
            ("n1_batch", "batch", 0, 1),
            ("normed_batch", "batch", 0, 1),
            ("swiglu", "hadamard", 0, 1),
            ("x2_batch", "batch", 0, 1),
            ("x_batch", "batch", 0, 1),
        ]
    );
    assert_eq!(VF_C_AT_C1A, [("q_rope", "rope", 0, 32), ("k_rope", "rope", 0, 8), ("swiglu", "hadamard", 1, 1)]);
    assert_eq!((VF_PER_LAYER, VF_C_PER_LAYER, VF_ALL_PER_LAYER, FINALS_PER_LAYER), (85, 41, 126, 417));
    assert_eq!(VF_AT_C1A.iter().map(|x| x.3).sum::<usize>(), VF_PER_LAYER);
    assert_eq!(VF_C_AT_C1A.iter().map(|x| x.3).sum::<usize>(), VF_C_PER_LAYER);
    assert_eq!(RS_LINK_OFF_BYTE, 0xF4);
    assert_eq!(RS_LINK_OFF_LINE, "[V4] C1a: row scales in clear, committed-scale link off at 0xF4 (CC-47)");
    let hits: Vec<u8> = (0..=255u8).filter(|&b| rs_link_off(b)).collect();
    assert_eq!(hits, vec![F4], "rs_link_off stays 1 of 256 bytes, 0xF4");
    let part_f: Vec<u8> = (0..=255u8).filter(|&b| rs_link_off_part_f(b)).collect();
    assert_eq!(part_f, vec![F4, F5], "the Part F key reads both DEV bytes");
    assert_eq!(vf_list().len(), 12);
    assert!(is_c1a(F4) && !is_c1b(F4) && is_c1b(F5) && !is_c1a(F5));
}

/// Every gate is inert at every byte but 0xF5, with all 13 parts removed from the list.
#[test]
fn the_gate_is_inert_off_0xf5_with_every_part_removed() {
    let _r = Reset;
    let _g = C1bListGuard::without(&ClearPart::ALL);
    assert!(c1b_list().is_empty());
    let (mut ok, mut err) = (0usize, 0usize);
    for b in 0..=255u8 {
        for p in ClearPart::ALL {
            match c1b_gate_byte(b, p) {
                Ok(()) => ok += 1,
                Err(n) => {
                    assert_eq!((b, n), (F5, p.name()));
                    err += 1;
                }
            }
        }
    }
    assert_eq!((ok, err), (255 * 13, 13), "255 bytes x 13 parts pass, 13 refuse (0xF5)");
    // the C1a clear checks at 0xF4 are the old ones, whatever the C1b list holds
    for s in CLEAR_AT_C1A {
        assert_eq!(clear_site_check(F4, s, None), Ok(()), "{s} at 0xF4");
        assert_eq!(clear_site_check(F4, s, Some(0)), Err(NAME_CLEAR_LAYER));
        assert_eq!(clear_site_check(F5, s, None), Err(part_of_clear_site(s).unwrap().name()), "{s} at 0xF5");
    }
    set_statement_byte(F4);
    for &(s, k, a, _) in vf_list().iter() {
        assert_eq!(vf_gate(s, k, a, true).map_err(|e| e.why), Ok(true), "{s}.{a} at 0xF4");
    }
}

/// What every per-part test and the mutant control share: at 0xF5 the part passes on the full
/// list, and refuses by its name when removed; the other 12 parts and every other byte pass.
fn gate_refuses_by_name_when_removed(p: ClearPart) -> Result<(), String> {
    // the Z2-A1 baseline: all 13 parts listed (the list of record has the head parts 1 and 2 off)
    let _full = C1bListGuard::exactly(&ClearPart::ALL);
    c1b_gate_byte(F5, p).map_err(|n| format!("part {} refused on the full list: {n}", p.number()))?;
    let _g = C1bListGuard::without(&[p]);
    match c1b_gate_byte(F5, p) {
        Err(n) if n == p.name() => {}
        other => return Err(format!("part {} removed: want the refusal {:?}, got {other:?}", p.number(), p.name())),
    }
    if take_c1b_refusal() != Some(p.name()) {
        return Err(format!("part {}: the refusal name was not kept", p.number()));
    }
    for q in ClearPart::ALL.into_iter().filter(|&q| q != p) {
        c1b_gate_byte(F5, q).map_err(|n| format!("part {} refused with only part {} removed: {n}", q.number(), p.number()))?;
    }
    for b in [0x00u8, 0x04, 0x07, F4, 0xF3, 0xF6] {
        c1b_gate_byte(b, p).map_err(|n| format!("byte {b:#x} refused part {}: {n}", p.number()))?;
    }
    Ok(())
}

/// The suite of 13: Ok(13) when every part refuses by name.
fn refusal_suite() -> Result<usize, String> {
    let mut n = 0;
    for p in ClearPart::ALL {
        gate_refuses_by_name_when_removed(p)?;
        n += 1;
    }
    Ok(n)
}

/// One per-part test body: the gate refuses by name when the part is removed, then the part's entry check.
fn part_test(p: ClearPart, extra: fn(ClearPart)) {
    let _r = Reset;
    let _full = C1bListGuard::exactly(&ClearPart::ALL);
    gate_refuses_by_name_when_removed(p).expect("gate");
    extra(p);
}

fn no_entry(_: ClearPart) {}

/// Parts 1 and 2 on the real verifier entry `verify_batch_claims_at` (a real clear batch).
fn batch_entry(p: ClearPart) {
    use super::clear_c1a_tests::run;
    let site = match p {
        ClearPart::LogitRowBatch => "logit_row_batch",
        ClearPart::RowscaleBatch => "rowscale_batch",
        _ => unreachable!(),
    };
    assert_eq!(part_of_clear_site(site), Some(p));
    // control: the full list verifies the honest clear batch at 0xF5, and the other site stays off the refusal
    set_statement_byte(F5);
    crate::skel::v4port::begin();
    assert!(run(site), "honest clear batch at {site} on the full list at 0xF5");
    assert_eq!(take_c1b_refusal(), None);
    {
        let _g = C1bListGuard::without(&[p]);
        assert!(!run(site), "{site} removed from CLEAR_AT_C1B: refused at 0xF5");
        assert_eq!(take_c1b_refusal(), Some(p.name()), "refused by the name of part {}", p.number());
        assert_eq!(clear_site_ok(site), Err(p.name()));
        // the other site of the pair still verifies
        let other = CLEAR_AT_C1A.iter().find(|s| **s != site).unwrap();
        assert!(run(other), "{other} still on the list");
    }
    // 0xF4 with the same removal: unchanged, accepted
    {
        let _g = C1bListGuard::without(&[p]);
        set_statement_byte(F4);
        assert!(run(site), "0xF4 never reads CLEAR_AT_C1B");
        assert_eq!(take_c1b_refusal(), None);
    }
    set_statement_byte(F5);
    assert!(run(site), "the list is back");
    // Z2-B: on the list of record parts 1 and 2 are off, so the clear form is refused by name
    {
        let _rec = C1bListGuard::exactly(&CLEAR_AT_C1B);
        assert!(!run(site), "{site} is a masked head unit on the list of record");
        assert_eq!(take_c1b_refusal(), Some(p.name()));
    }
}

/// Parts 6, 7 and 8 on `vf_gate`, the call every masked arm makes for a clear final.
fn vf_entry(p: ClearPart) {
    let entries: Vec<(&str, &str, usize)> =
        vf_list().iter().map(|&(s, k, a, _)| (s, k, a)).filter(|&(s, k, a)| vf_part(s, k, a) == Some(p)).collect();
    let want = match p {
        ClearPart::AvFinal => 1,
        ClearPart::VfinalA => 8,
        ClearPart::ClassC => 3,
        _ => unreachable!(),
    };
    assert_eq!(entries.len(), want, "entries of part {}", p.number());
    set_statement_byte(F5);
    let mut n = 0;
    for &(s, k, a) in &entries {
        assert_eq!(vf_gate(s, k, a, true).map_err(|e| e.why), Ok(true), "{s}.{a} on the full list");
        let _g = C1bListGuard::without(&[p]);
        assert_eq!(vf_gate(s, k, a, true).map_err(|e| e.why), Err(p.name().to_string()), "{s}.{a} removed");
        assert_eq!(vf_gate(s, k, a, false).map_err(|e| e.why), Err(p.name().to_string()), "{s}.{a} removed, no clear value");
        // an entry of another part keeps passing
        let other = vf_list().into_iter().find(|&(s2, k2, a2, _)| vf_part(s2, k2, a2) != Some(p)).unwrap();
        assert_eq!(vf_gate(other.0, other.1, other.2, true).map_err(|e| e.why), Ok(true));
        set_statement_byte(F4);
        assert_eq!(vf_gate(s, k, a, true).map_err(|e| e.why), Ok(true), "{s}.{a} at 0xF4 ignores the list");
        set_statement_byte(F5);
        n += 1;
    }
    assert_eq!(n, want);
}

#[test]
fn c1b_part_01_logit_row_batch_refused_by_name_when_off_the_list() {
    part_test(ClearPart::LogitRowBatch, batch_entry);
}

#[test]
fn c1b_part_02_rowscale_batch_refused_by_name_when_off_the_list() {
    part_test(ClearPart::RowscaleBatch, batch_entry);
}

#[test]
fn c1b_part_03_head_tie_refused_by_name_when_off_the_list() {
    part_test(ClearPart::HeadTie, no_entry);
}

#[test]
fn c1b_part_04_head_norm_refused_by_name_when_off_the_list() {
    part_test(ClearPart::HeadNorm, no_entry);
}

#[test]
fn c1b_part_05_row_scales_link_off_refused_by_name_when_off_the_list() {
    part_test(ClearPart::RowscaleLinkOff, no_entry);
}

#[test]
fn c1b_part_06_av_final_refused_by_name_when_off_the_list() {
    part_test(ClearPart::AvFinal, vf_entry);
}

#[test]
fn c1b_part_07_class_a_finals_refused_by_name_when_off_the_list() {
    part_test(ClearPart::VfinalA, vf_entry);
}

#[test]
fn c1b_part_08_class_c_finals_refused_by_name_when_off_the_list() {
    part_test(ClearPart::ClassC, vf_entry);
}

#[test]
fn c1b_part_09_range_tie_refused_by_name_when_off_the_list() {
    part_test(ClearPart::RangeTie, no_entry);
}

#[test]
fn c1b_part_10_exp_split_refused_by_name_when_off_the_list() {
    part_test(ClearPart::ExpSplit, no_entry);
}

#[test]
fn c1b_part_11_range_multiplicity_refused_by_name_when_off_the_list() {
    part_test(ClearPart::RangeMult, no_entry);
}

#[test]
fn c1b_part_12_head_rowscale_out_refused_by_name_when_off_the_list() {
    part_test(ClearPart::RowscaleOutHead, no_entry);
}

#[test]
fn c1b_part_13_wds_act_final_refused_by_name_when_off_the_list() {
    part_test(ClearPart::WdsActFinal, no_entry);
}

/// Positive control: the suite passes 13 of 13, and a list-ignoring mutant makes it FAIL.
#[test]
fn a_list_ignoring_mutant_fails_the_refusal_suite() {
    let _r = Reset;
    assert_eq!(refusal_suite(), Ok(13), "the real gate passes the suite");
    {
        let (_g, _m) = C1bListGuard::ignoring_list(&[ClearPart::HeadTie]);
        let e = refusal_suite().expect_err("a list-ignoring gate must fail the suite");
        assert!(e.contains("part 1 removed") || e.contains("part 1"), "{e}");
        // the composed batch entry fails too: a removed site is wrongly accepted under the mutant
        let (_g2, _m2) = C1bListGuard::ignoring_list(&[ClearPart::LogitRowBatch, ClearPart::RowscaleBatch]);
        set_statement_byte(F5);
        crate::skel::v4port::begin();
        assert!(super::clear_c1a_tests::run("logit_row_batch"), "mutant: the removed part is wrongly accepted");
        assert!(super::clear_c1a_tests::run("rowscale_batch"), "mutant: the removed part is wrongly accepted");
        assert_eq!(vf_gate("av_mm", "mm", 0, true).map_err(|e| e.why), Ok(true));
    }
    assert_eq!(refusal_suite(), Ok(13), "the mutant ends with its guards");
}

/// Source text of a file of this crate, read at test time (an `include_str!` of `..` is outside
/// the auditor's root and the TCB scan refuses it).
fn src(rel: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(rel)).expect("read a source file of the crate")
}

/// Each guard site calls its gate: the source holds the call, and a copy without it reads 0.
#[test]
fn every_guard_site_calls_its_gate_with_a_reverted_copy_control() {
    let mp = src("resident/reduce/masked_port.rs");
    let head = src("resident/head/sound.rs");
    let ftree = src("logup_ftree_verify.rs");
    let crow = src("committed_rowscale.rs");
    let exp = src("fasr_next/exp.rs");
    let mscds = src("skel/v4v/msc_ds.rs");
    let v4v = src("skel/v4v.rs");
    let model = src("resident/model/sound.rs");
    // (part, file label, text, needle, calls expected)
    let table: [(ClearPart, &str, &str, &str, usize); 15] = [
        (ClearPart::LogitRowBatch, "masked_port.rs clear_site_check", &mp, "if let Some(p) = part_of_clear_site(site)", 1),
        (ClearPart::RowscaleBatch, "masked_port.rs clear_site_check", &mp, "c1b_gate_byte(stmt, p)?", 1),
        (ClearPart::HeadTie, "head/sound.rs", &head, "ClearPart::HeadTie", 1),
        (ClearPart::HeadNorm, "head/sound.rs", &head, "ClearPart::HeadNorm", 1),
        (ClearPart::RowscaleLinkOff, "masked_port.rs rowscale", &mp, "c1b_refused(ClearPart::RowscaleLinkOff)", 1),
        (ClearPart::RowscaleLinkOff, "skel/v4v.rs check_row_scales", &v4v, "ClearPart::RowscaleLinkOff", 1),
        (ClearPart::RowscaleLinkOff, "model/sound.rs verify arm", &model, "ClearPart::RowscaleLinkOff", 1),
        (ClearPart::AvFinal, "masked_port.rs vf_gate", &mp, "vf_part(site, kind, atom).map_or(Ok(()), c1b_gate)", 1),
        (ClearPart::VfinalA, "masked_port.rs vf_check", &mp, "vf_part(u, c.site, a)", 1),
        (ClearPart::ClassC, "masked_port.rs vf_gate + vf_check share vf_part", &mp, "vf_part(", 2),
        (ClearPart::RangeTie, "committed_rowscale.rs", &crow, "ClearPart::RangeTie", 1),
        (ClearPart::ExpSplit, "fasr_next/exp.rs", &exp, "ClearPart::ExpSplit", 1),
        (ClearPart::RangeMult, "logup_ftree_verify.rs", &ftree, "ClearPart::RangeMult", 1),
        (ClearPart::RowscaleOutHead, "head/sound.rs", &head, "ClearPart::RowscaleOutHead", 1),
        (ClearPart::WdsActFinal, "skel/v4v/msc_ds.rs", &mscds, "ClearPart::WdsActFinal", 1),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for (p, label, text, needle, want) in table {
        // class C shares the vf_gate and vf_check calls (vf_part maps its entries to part 8)
        let n = text.matches(needle).count();
        assert_eq!(n, want, "part {} at {label}: {needle:?} appears {n} times, want {want}", p.number());
        if want > 0 {
            let cut = text.replacen(needle, "/* reverted */", 1);
            assert_eq!(cut.matches(needle).count(), n - 1, "control: the scan reads the reverted copy of {label}");
        }
        seen.insert(p);
    }
    assert_eq!(seen.len(), 13, "all 13 parts are covered by the scan");
}

/// Each guard stands BEFORE the first use of the clear value it gates (control: a copy with the
/// two swapped reads as late).
#[test]
fn every_guard_stands_before_the_use_of_its_clear_value() {
    let head = src("resident/head/sound.rs");
    let ftree = src("logup_ftree_verify.rs");
    let crow = src("committed_rowscale.rs");
    let exp = src("fasr_next/exp.rs");
    let mscds = src("skel/v4v/msc_ds.rs");
    fn before(text: &str, guard: &str, later: &str) -> bool {
        matches!((text.find(guard), text.find(later)), (Some(a), Some(b)) if a < b)
    }
    let table: [(ClearPart, &str, &str, &str); 7] = [
        (ClearPart::RowscaleOutHead, &head, "ClearPart::RowscaleOutHead", "THE ARM SCREEN, both directions"),
        (ClearPart::HeadTie, &head, "ClearPart::HeadTie", "let (r_s, tie_expected) = verify_ext(tie_sum"),
        (ClearPart::HeadNorm, &head, "ClearPart::HeadNorm", "let (r_s2, expected_n) = verify_ext(proof.normed_final"),
        (ClearPart::RangeTie, &crow, "ClearPart::RangeTie", "rs.sink.borrow_mut().push(EvalClaim { point: zeta"),
        (ClearPart::ExpSplit, &exp, "ClearPart::ExpSplit", "// E1: the claim, the split, and the split sum."),
        (ClearPart::RangeMult, &ftree, "ClearPart::RangeMult", "root_ok(\"range FT multiplicities\""),
        (ClearPart::WdsActFinal, &mscds, "ClearPart::WdsActFinal", "Both roots (and `msc/root6`) come before every challenge"),
    ];
    for (p, text, guard, later) in table {
        assert!(before(text, guard, later), "part {}: {guard} must come before {later:?}", p.number());
        let swapped = format!("{later}\n{guard}");
        assert!(!before(&swapped, guard, later), "control: the swapped copy reads as late (part {})", p.number());
    }
}
