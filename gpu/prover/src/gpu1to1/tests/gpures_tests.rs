//! GR-1 host tests, on the Sizer only. Each check has a positive control
//! that fails; the gate script checks the passed count against `EXPECTED`.

use super::*;


pub const EXPECTED: usize = 46;

fn aud(policy: u8, mode: u8) -> Auditor {
    let st = HeldStatement::from_statement(1, 4096, 16, 4, policy, mode, 8);
    Auditor::from_statement(&st, Arch::Sm90).unwrap()
}

fn ledger(fs: &[u8]) -> P1Ledger {
    let layer: Vec<LedgerLeg> = fs
        .iter()
        .enumerate()
        .map(|(i, f)| LedgerLeg { site: SiteKey(10 + i as u32), leg: LegId(0), kind: LegKind::Tight { f: *f } })
        .collect();
    P1Ledger { layers: vec![layer.clone(), layer], ..P1Ledger::default() }
}

const LEG_SITES: [&str; 3] = ["leg0 refused", "leg1 refused", "leg2 refused"];

/// 1 kernel op per leg; its launch depends on the limb count only.
struct LegPart;
impl Part for LegPart {
    fn name(&self) -> &'static str {
        "leg_part"
    }
    fn plan(&self, a: &mut dyn GAlloc, io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        let mut ops: Vec<Box<dyn Op>> = vec![];
        for (i, (s, _l, n)) in io.input.limbs.legs.iter().enumerate() {
            let site = GAlloc::guarded_site(a, LEG_SITES[i], GuardPoint::Gp1)?;
            let mut op = StubOp::named("leg", OpKind::Kernel);
            op.meta.sites.push(site);
            op.meta.launches.push(LaunchRec { kernel: "k_leg", grid: [*n as u32, s.0, 1], block: [128, 1, 1], smem: 0 });
            ops.push(Box::new(op));
        }
        Ok(ops)
    }
}

fn input(a: Auditor, v: Variant, fs: &[u8]) -> PlanIn {
    PlanIn { aud: a, variant: v, layer: 0, limbs: LimbProfile::from_ledger(&ledger(fs), v, 0).unwrap(), bits: 0 }
}

fn registry_for(a: &Auditor) -> TaintRegistry {
    let mut r = TaintRegistry::default();
    r.passes.insert(("k_leg", a.arch()), [1; 32]);
    r
}

#[test]
fn auditor_refuses_any_value_not_from_the_statement() {
    let untrusted = [
        HeldStatement::from_proof(1, 4096, 16, 4, 0x00, 0, 8),
        HeldStatement::from_env(1, 4096, 16, 4, 0x00, 0, 8),
        HeldStatement::from_layer_content(1, 4096, 16, 4, 0x00, 0, 8),
    ];
    for st in untrusted {
        let e = Auditor::from_statement(&st, Arch::Sm90).unwrap_err();
        assert!(e.0.starts_with("gpures: auditor value not from the statement"), "{e}");
    }
    let bad = [
        HeldStatement::from_statement(1, 4096, 16, 3, 0, 0, 8),
        HeldStatement::from_statement(1, 4096, 16, 4, 0x05, 0, 8),
        HeldStatement::from_statement(1, 4096, 16, 4, 0, 3, 8),
        HeldStatement::from_statement(1, 4096, 16, 4, 0, 0, 0),
        HeldStatement::from_statement(1, 4096, 257, 4, 0, 0, 8),
        // Illegal policy and mode pairs.
        HeldStatement::from_statement(1, 4096, 16, 4, 0x00, 7, 8),
        HeldStatement::from_statement(1, 4096, 16, 4, 0x07, 0, 8),
    ];
    for st in bad {
        assert!(Auditor::from_statement(&st, Arch::Sm90).is_err());
    }
    let pair = Auditor::from_statement(&HeldStatement::from_statement(1, 4096, 16, 4, 0x07, 0, 8), Arch::Sm90);
    assert_eq!(pair.unwrap_err().0, "gpures: policy 0x07 with mode 0 is not a legal pair");
    assert!(Auditor::from_statement(&HeldStatement::from_statement(1, 4096, 16, 4, 7, 7, 8), Arch::Sm120).is_ok());
    assert!(Auditor::from_statement(&HeldStatement::from_statement(1, 4096, 16, 4, 0, 0, 8), Arch::Sm120).is_ok());
}

/// The typed version gate of `Auditor::from_statement` (key.rs:88): version 4 and the DEV bytes
/// 0xF4 and 0xF5 are admitted; 0xF3, 0xF6, 3 and 5 are refused by name; 260 is refused above 255
/// and never aliases 4. The 0xF6 row fails a gate that tests only the high nibble.
#[test]
fn auditor_version_gate_admits_only_4_and_the_two_dev_bytes() {
    let held = |v: u32| HeldStatement::from_statement(1, 4096, 16, v, 0x07, 7, 8);
    let n_ok = [0x04u32, 0xF4, 0xF5]
        .into_iter()
        .filter(|v| Auditor::from_statement(&held(*v), Arch::Sm90).is_ok())
        .count();
    assert_eq!(n_ok, 3, "0x04, 0xF4 and 0xF5 must all be admitted");
    for v in [0xF3u32, 0xF6, 5, 3] {
        let e = Auditor::from_statement(&held(v), Arch::Sm90).unwrap_err();
        assert_eq!(e.0, "gpures: statement version is not 4", "version 0x{v:02x}");
    }
    let e = Auditor::from_statement(&held(260), Arch::Sm90).unwrap_err();
    assert_eq!(e.0, "gpures: statement version 260 above 255");
    // 0x1F4 would alias 0xF4 under a bare `as u8` cast: it stays refused by name.
    let e = Auditor::from_statement(&held(0x1F4), Arch::Sm90).unwrap_err();
    assert!(e.0.ends_with("above 255"), "{e}");
}

#[test]
fn limb_counts_follow_spec_1_6_3() {
    let l = |f| LimbProfile::from_ledger(&ledger(&[f]), Variant::P2, 0).map(|p| p.legs[0].2);
    assert_eq!(l(10).unwrap(), 0);
    assert_eq!(l(18).unwrap(), 0);
    assert_eq!(l(19).unwrap(), 1);
    assert_eq!(l(42).unwrap(), 1);
    assert_eq!(l(43).unwrap(), 2);
    assert_eq!(l(53).unwrap(), 2);
    assert!(l(9).is_err() && l(54).is_err());
}

#[test]
fn plan_key_determinism() {
    let a = aud(0, 0);
    let p1 = LimbProfile::from_ledger(&ledger(&[20, 30]), Variant::P2, 0).unwrap();
    let p2 = LimbProfile::from_ledger(&ledger(&[20, 30]), Variant::P2, 1).unwrap();
    let p3 = LimbProfile::from_ledger(&ledger(&[20, 50]), Variant::P2, 0).unwrap();
    assert_eq!(PlanKey::new(a, Variant::P2, &p1), PlanKey::new(a, Variant::P2, &p2));
    assert_ne!(PlanKey::new(a, Variant::P2, &p1), PlanKey::new(a, Variant::P2, &p3));
    assert_ne!(PlanKey::new(a, Variant::P2, &p1), PlanKey::new(a, Variant::P4 { last: false }, &p1));
    // Every variant is keyed by its own profile (R2-3); empty is all zero.
    let empty = LimbProfile::from_ledger(&ledger(&[20]), Variant::Head, 0).unwrap();
    assert!(empty.legs.is_empty());
    assert_eq!(PlanKey::new(a, Variant::Head, &empty).limbs, [0; 32]);
    assert_ne!(PlanKey::new(a, Variant::Head, &p1), PlanKey::new(a, Variant::Head, &p3));
    let mut led = ledger(&[20]);
    led.end = vec![LedgerLeg { site: SiteKey(1), leg: LegId(0), kind: LegKind::Tight { f: 30 } }];
    let end = LimbProfile::from_ledger(&led, Variant::End, 0).unwrap();
    assert_ne!(PlanKey::new(a, Variant::End, &end).limbs, [0; 32]);
    assert_ne!(PlanKey::new(a, Variant::P2, &p1).limbs, [0; 32]);
    assert_ne!(PlanKey::new(aud(0, 0), Variant::P2, &p1), PlanKey::new(aud(7, 7), Variant::P2, &p1));
}

#[test]
fn launch_list_is_a_function_of_the_plan_key() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let build = |fs: &[u8]| build_plan(&[&LegPart], input(a, Variant::P2, fs), &t, false).unwrap();
    let base = build(&[20, 30, 45]);
    // f changes inside the same limb count: equal key, equal list.
    let same = build(&[22, 33, 47]);
    assert_eq!(base.key, same.key);
    assert_eq!(launch_list(&base.ops), launch_list(&same.ops));
    // 1 changed profile (site 1: f 30 -> 10, limbs 1 -> 0): only its op changes.
    let chg = build(&[20, 10, 45]);
    assert_ne!(base.key, chg.key);
    let (x, y) = (launch_list(&base.ops), launch_list(&chg.ops));
    assert_eq!(x.len(), 3);
    assert_eq!(x.len(), y.len());
    let diff: Vec<usize> = (0..x.len()).filter(|i| x[*i] != y[*i]).collect();
    assert_eq!(diff, vec![1]);
}

#[test]
fn every_site_has_a_guard_point() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let p = build_plan(&[&LegPart], input(a, Variant::P2, &[20, 30]), &t, false).unwrap();
    assert_eq!(p.sizer.sites().len(), 2);
    for (name, g) in p.sizer.sites() {
        assert!(!name.is_empty() && !g.reads().is_empty());
    }
    // A site with no guard point is refused by name.
    let mut s = GSizer::new();
    let e = Alloc::site(&mut s, "orphan").unwrap_err();
    assert_eq!(e, ArenaErr::Refused("gpures: site without a guard point: orphan".into()));
}

#[test]
fn clamp_rule_with_positive_control() {
    let mut op = StubOp::named("gather", OpKind::Kernel);
    op.meta.secret_index = Some(RegisterId { name: "k_head", kind: RegisterKind::Listed });
    let ops: Vec<Box<dyn Op>> = vec![Box::new(op.clone())];
    let e = check_clamps(&ops).unwrap_err();
    assert!(e.0.contains("no clamp: gather"));
    let mut s = GSizer::new();
    let site = GAlloc::guarded_site(&mut s, "idx clamp", GuardPoint::Gp3).unwrap();
    op.meta.clamps.push(Clamp { site, what: ClampKind::Index { bound: 8 } });
    assert!(check_clamps(&[Box::new(op) as Box<dyn Op>]).is_ok());
}

#[test]
fn squeeze_with_k_not_3_is_refused_by_name() {
    let mut s = GSizer::new();
    let d = GAlloc::public_slice(&mut s, "c", 3, Elem::Gl64).unwrap();
    for k in [1u32, 2, 4] {
        let e = TxSqueeze::new(Chain::T, "ls/beta", k, d).unwrap_err();
        assert_eq!(e.0, "REFUSED: base-field challenge at statement version 4 (ls/beta)");
    }
    assert!(TxSqueeze::new(Chain::T, "ls/beta", 3, d).is_ok());
}

fn plan_with_op(op: Box<dyn Op>) -> Vec<Box<dyn Op>> {
    vec![op]
}

#[test]
fn no_handoff_op_when_gpures_is_all_device() {
    let ex: Vec<Box<dyn Op>> = plan_with_op(Box::new(TxExport::new(Chain::T, PinnedSlot(0))));
    let im: Vec<Box<dyn Op>> = plan_with_op(Box::new(TxImport::new(Chain::C(0), PinnedSlot(1))));
    assert!(check_no_handoff(true, &ex).is_err());
    assert!(check_no_handoff(true, &im).is_err());
    assert!(check_no_handoff(false, &ex).is_ok());
    let none: Vec<Box<dyn Op>> = plan_with_op(Box::new(StubOp::new(OpKind::Event)));
    assert!(check_no_handoff(true, &none).is_ok());
}

#[test]
fn arena_fits_the_largest_plan_key() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let p_small = build_plan(&[&SizePart(1)], input(a, Variant::P2, &[20]), &t, false).unwrap();
    let p_big = build_plan(&[&SizePart(100)], input(a, Variant::P4 { last: false }, &[20]), &t, false).unwrap();
    let mut set = PlanSet::default();
    set.insert(p_small);
    set.insert(p_big);
    assert_eq!(set.plans.len(), 2);
    let cap = set.arena_bytes();
    assert_eq!(cap, 100 * 8_usize.div_ceil(256).max(1) * 256);
    for p in set.plans.values() {
        assert!(assert_fits(0, p.sizer.total_bytes(), cap).is_ok());
    }
    let e = assert_fits(3, cap, cap - 256).unwrap_err();
    assert_eq!(e.0, "gpures: layer 3 plan exceeds the arena");
}

struct SizePart(usize);
impl Part for SizePart {
    fn name(&self) -> &'static str {
        "size_part"
    }
    fn plan(&self, a: &mut dyn GAlloc, _io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        GAlloc::public_slice(a, "blob", self.0 * 32, Elem::Gl64)?;
        Ok(vec![])
    }
}

/// Secret region -> MaskOp -> t absorb and log append.
struct PrivPart {
    clear: bool,
}
impl Part for PrivPart {
    fn name(&self) -> &'static str {
        "priv_part"
    }
    fn plan(&self, a: &mut dyn GAlloc, io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        let aud = io.input.aud;
        let s = GAlloc::secret_slice(a, "msg_raw", 4, Elem::Gl64)?;
        let kind = if self.clear { MaskKind::Clear } else { MaskKind::Msc { instance: 0 } };
        let label = SeedLabel { layer: 0, oracle: 7, slot: 0 };
        let m = MaskOp::new(&aud, a, "msg_masked", kind, s, label, 4, Elem::Gl64)
            .map_err(|e| ArenaErr::Refused(e.0))?;
        let dst = m.dst();
        let mut log = ProofLog::new();
        let item = log.item(a, "msg_item", Section::P2, ItemKind::RoundMsgs, 64)?;
        let abs = TxAbsorb::new(Chain::T, Frame::Legacy(Method::Ext3), dst, Len::Fixed(32), None)
            .map_err(|e| ArenaErr::Refused(e.0))?;
        let app = LogAppend::new(&aud, item, dst, Len::Fixed(32)).map_err(|e| ArenaErr::Refused(e.0))?;
        Ok(vec![Box::new(m), Box::new(abs), Box::new(app)])
    }
}

#[test]
fn plan_privacy_boundary_holds_and_fails() {
    let t = TaintRegistry::default();
    let p7 = aud(7, 7);
    let ok = build_plan(&[&PrivPart { clear: false }], input(p7, Variant::P4 { last: false }, &[20]), &t, false);
    let ok = ok.unwrap();
    assert_eq!(ok.ops.len(), 3);
    assert!(plan_privacy_boundary(&p7, &ok.ops, &Declared::default()).is_ok());
    // A Clear mask is refused at 0x07 where it is built.
    let e = build_plan(&[&PrivPart { clear: true }], input(p7, Variant::P4 { last: false }, &[20]), &t, false)
        .err()
        .unwrap();
    assert!(e.0.contains("clear export of a secret region under private weights: msg_masked"), "{e}");
    // The open profile may export clear, and the same plan fails the check under 0x07.
    let p0 = aud(0, 0);
    let open = build_plan(&[&PrivPart { clear: true }], input(p0, Variant::P4 { last: false }, &[20]), &t, false)
        .unwrap();
    assert!(plan_privacy_boundary(&p0, &open.ops, &Declared::default()).is_ok());
    assert!(plan_privacy_boundary(&p7, &open.ops, &Declared::default()).is_err());
}

#[test]
fn log_append_refuses_a_sec_slice_source() {
    let a = aud(7, 7);
    let mut s = GSizer::new();
    let mut log = ProofLog::new();
    let item = log.item(&mut s, "it", Section::P4, ItemKind::Claims, 64).unwrap();
    let sec = GAlloc::secret_slice(&mut s, "raw", 4, Elem::Gl64).unwrap();
    let e = LogAppend::try_new(&a, item, LogSrc::Sec(sec), Len::Fixed(8)).unwrap_err();
    assert_eq!(e.0, "gpures: LogAppend source is a SecSlice (mask it first)");
    let p = GAlloc::public_slice(&mut s, "pub", 4, Elem::Gl64).unwrap();
    assert!(LogAppend::try_new(&a, item, LogSrc::Pub(p), Len::Fixed(8)).is_ok());
    // A length beyond the item is refused.
    assert!(LogAppend::try_new(&a, item, LogSrc::Pub(p), Len::Fixed(65)).is_err());
}

#[test]
fn layer_words_export_takes_no_devonly_field_at_0x07() {
    let w = LayerWords::standard();
    let p7 = aud(7, 7);
    let t = w.export_table(&p7);
    assert!(t.names.len() >= 8);
    assert!(w.validate_export(&t, &p7).is_ok());
    for n in &t.names {
        let f = w.fields.iter().find(|f| f.name == *n).unwrap();
        assert!(f.class.host_readable());
    }
    // Planted Secret (DevOnly) fields in the export table fail.
    for planted in ["fwdmod_scalars", "bit_counts_budgets"] {
        let mut bad = t.clone();
        bad.names.push(planted);
        let e = w.validate_export(&bad, &p7).unwrap_err();
        assert!(e.0.contains("DevOnly word in the host export set"), "{e}");
    }
    // Diagnostics at 0x00 may read them; 0x07 never does.
    let p0 = aud(0, 0);
    assert!(w.export_table(&p0).names.contains(&"fwdmod_scalars"));
    assert!(!t.names.contains(&"fwdmod_scalars"));
}

#[test]
fn refusal_word_semantics() {
    assert!(!RefusalWord(0).fired());
    assert!(RefusalWord(1).fired());
    let ws = [RefusalWord(0), RefusalWord(0), RefusalWord(1)];
    assert_eq!(first_fired(&ws), Some((2, RefusalWord(1))));
    assert_eq!(first_fired(&[RefusalWord(0)]), None);
}

#[test]
fn claim_slots_follow_sink_order() {
    let mut s = GSizer::new();
    let c = |s: &mut GSizer, l, k, j| GAlloc::claim_slot(s, l, SiteKey(k), CommitId(0), j);
    assert_eq!(c(&mut s, 0, 1, 0).unwrap(), ClaimSlot(0));
    assert_eq!(c(&mut s, 0, 1, 1).unwrap(), ClaimSlot(1));
    assert_eq!(c(&mut s, 0, 2, 0).unwrap(), ClaimSlot(2));
    assert_eq!(c(&mut s, 1, 0, 0).unwrap(), ClaimSlot(3));
    let e = c(&mut s, 0, 9, 0).unwrap_err();
    assert_eq!(e, ArenaErr::Refused("gpures: claim slot out of sink order".into()));
    assert!(c(&mut s, 1, 0, 0).is_err());
    assert_eq!(s.claim_count(), 4);
}

#[test]
fn claim_value_class_follows_policy_and_compare_returns_a_word() {
    let (a0, a7) = (aud(0, 0), aud(7, 7));
    let mut s = GSizer::new();
    let pt = GAlloc::public_slice(&mut s, "pt", 3, Elem::Gl64).unwrap();
    let pv = GAlloc::public_slice(&mut s, "pv", 1, Elem::Gl64).unwrap();
    let sv = GAlloc::secret_slice(&mut s, "sv", 1, Elem::Gl64).unwrap();
    assert!(ClaimPush::new(&a0, ClaimSlot(0), pt, ValueRef::Pub(pv)).is_ok());
    assert!(ClaimPush::new(&a0, ClaimSlot(0), pt, ValueRef::Sec(sv)).is_err());
    assert!(ClaimPush::new(&a7, ClaimSlot(0), pt, ValueRef::Sec(sv)).is_ok());
    assert!(ClaimPush::new(&a7, ClaimSlot(0), pt, ValueRef::Pub(pv)).is_err());
    assert_eq!(claim_log_class(&a7), Class::Secret);
    assert_eq!(claim_log_class(&a0), Class::Public);
    let site = GAlloc::guarded_site(&mut s, CLAIM_DIFFERS_SITE, GuardPoint::Gp4).unwrap();
    let cl = GAlloc::secret_slice(&mut s, "claim_log", 3, Elem::Gl64).unwrap();
    let masks = vec![MaskKind::LinClaim { slot: 0 }; 3];
    assert!(ClaimCheck::new(&a7, ClaimSlot(0)..ClaimSlot(3), cl, pv, masks.clone(), site).is_ok());
    assert!(ClaimCheck::new(&a7, ClaimSlot(0)..ClaimSlot(2), cl, pv, masks.clone(), site).is_err());
    assert!(ClaimCheck::new(&a7, ClaimSlot(3)..ClaimSlot(3), cl, pv, vec![], site).is_err());
    // A Clear mask in a claim check is refused at 0x07 only.
    let clear = vec![MaskKind::Clear; 3];
    assert!(ClaimCheck::new(&a7, ClaimSlot(0)..ClaimSlot(3), cl, pv, clear.clone(), site).is_err());
    assert!(ClaimCheck::new(&a0, ClaimSlot(0)..ClaimSlot(3), cl, pv, clear, site).is_ok());
    assert_eq!(claim_compare(&[1, 2, 3], &[1, 2, 3]).word, RefusalWord(0));
    // A mismatch sets the word to 1; the slot goes to the DevOnly index.
    let c = claim_compare(&[1, 2, 3], &[1, 9, 3]);
    assert_eq!(c.word, RefusalWord(1));
    assert_eq!(c.index.host_read(&a0, false).unwrap(), Some(1));
    assert!(c.index.host_read(&a7, false).is_err());
    assert_eq!(c.index.host_read(&a7, true).unwrap(), Some(1));
    assert_eq!(claim_compare(&[], &[]).word, RefusalWord(1));
    assert_eq!(claim_compare(&[1], &[1, 2]).word, RefusalWord(1));
    assert_eq!(download_raw_for_test(&[7]), vec![7]);
}

#[test]
fn kernel_clearance_under_private_weights() {
    let t0 = TaintRegistry::default();
    let p7 = aud(7, 7);
    let e = build_plan(&[&LegPart], input(p7, Variant::P2, &[20]), &t0, false).err().unwrap();
    assert_eq!(e.0, "gpures: kernel not cleared for private weights: k_leg");
    assert!(build_plan(&[&LegPart], input(p7, Variant::P2, &[20]), &registry_for(&p7), false).is_ok());
    // The other arch's pass does not clear this arch.
    let mut other = TaintRegistry::default();
    other.passes.insert(("k_leg", Arch::Sm120), [1; 32]);
    assert!(build_plan(&[&LegPart], input(p7, Variant::P2, &[20]), &other, false).is_err());
    // The open profile has no such rule.
    assert!(build_plan(&[&LegPart], input(aud(0, 0), Variant::P2, &[20]), &t0, false).is_ok());
}

#[test]
fn stubs_refuse_by_name_with_positive_control() {
    let cx = ExecCx::stub();
    let mut names = std::collections::HashSet::new();
    for k in OpKind::ALL {
        let op = StubOp::new(k);
        assert!(names.insert(op.name()));
        let e = op.run(&cx).unwrap_err();
        assert_eq!(e.to_string(), format!("gpures: {} not built", k.stub_name()));
        // Control: the wrong name must not match.
        assert_ne!(e.to_string(), not_built_text("wrong_name"));
        assert_eq!(e, ExecErr::NotBuilt(k.stub_name()));
    }
    assert_eq!(names.len(), 16);
    let a = aud(0, 0);
    let key = PlanKey::new(a, Variant::Setup, &LimbProfile { legs: vec![] });
    let mut ex = Exec::new(cx);
    assert_eq!(ex.run(&key, 0).unwrap_err().to_string(), "gpures: exec not built");
    let mut s = GSizer::new();
    let d = GAlloc::public_slice(&mut s, "d", 3, Elem::Gl64).unwrap();
    let sq = TxSqueeze::new(Chain::C(0), "rg/mu", 3, d).unwrap();
    assert_eq!(sq.run(&cx).unwrap_err().to_string(), "gpures: tx_squeeze not built");
    let sy = TxSync::new(Chain::T, Chain::C(0), SyncFrame::SkelSync).unwrap();
    assert_eq!(sy.run(&cx).unwrap_err().to_string(), "gpures: tx_sync not built");
    assert!(TxSync::new(Chain::T, Chain::T, SyncFrame::PortSync).is_err());
}

#[test]
fn tx_builders_refuse_malformed_ops() {
    let mut s = GSizer::new();
    let d = GAlloc::public_slice(&mut s, "d", 3, Elem::Gl64).unwrap();
    let w = GAlloc::word(&mut s, "len_word", WordClass::Public).unwrap();
    let lw = Len::Word { id: w, cap: 809 };
    assert!(TxAbsorb::new(Chain::T, Frame::Typed("x"), d, lw, None).is_err());
    // A length word must be Public (F5): DevOnly and Refusal words are refused.
    for bad in [WordClass::DevOnly, WordClass::Refusal] {
        let nm = if bad == WordClass::DevOnly { "dev_word" } else { "ref_word" };
        let id = GAlloc::word(&mut s, nm, bad).unwrap();
        let sx = GAlloc::guarded_site(&mut s, nm, GuardPoint::Gp3).unwrap();
        let e = TxAbsorb::new(Chain::T, Frame::Typed("x"), d, Len::Word { id, cap: 8 }, Some(sx)).unwrap_err();
        assert_eq!(e.0, "gpures: a word that is not Public sets an absorbed length: tx_absorb");
    }
    let site = GAlloc::guarded_site(&mut s, "len clamp", GuardPoint::Gp3).unwrap();
    let ok = TxAbsorb::new(Chain::T, Frame::Typed("x"), d, lw, Some(site)).unwrap();
    assert_eq!(ok.clamps().len(), 1);
    assert!(TxSeed::new(Chain::T, d).is_err());
    assert!(TxSeed::new(Chain::C(3), d).is_ok());
    assert!(TxGrind::new(Chain::C(0), 0, d).is_err());
    assert!(TxGrind::new(Chain::C(0), 20, d).is_ok());
    assert!(TxIndex::new(Chain::C(0), "c2p/q", 0, d).is_err());
}

#[test]
fn sizer_names_are_unique_and_secret_bytes_counted() {
    let mut s = GSizer::new();
    GAlloc::public_slice(&mut s, "a", 1, Elem::U8).unwrap();
    assert_eq!(GAlloc::public_slice(&mut s, "a", 1, Elem::U8).unwrap_err(), ArenaErr::Dup("a"));
    GAlloc::secret_slice(&mut s, "b", 1, Elem::U8).unwrap();
    assert_eq!(s.secret_bytes(), 256);
    assert_eq!(s.total_bytes(), 512);
    let p = GAlloc::alloc_prooflog(&mut s, "log", 1000).unwrap();
    assert_eq!(p.class(), Class::ProofLog);
    assert_eq!(s.prooflog_bytes(), 1000);
}

#[test]
fn ledger_order_and_proof_log_sections() {
    let mut l = ledger(&[20, 30]);
    l.layers[0].swap(0, 1);
    assert_eq!(LimbProfile::from_ledger(&l, Variant::P2, 0).unwrap_err().0, "gpures: ledger legs out of order");
    assert!(LimbProfile::from_ledger(&l, Variant::P2, 5).is_err());
    let mut s = GSizer::new();
    let mut log = ProofLog::new();
    log.item(&mut s, "r", Section::P2, ItemKind::Roots, 100).unwrap();
    log.item(&mut s, "m", Section::P2, ItemKind::RoundMsgs, 50).unwrap();
    log.item(&mut s, "e", Section::End, ItemKind::Nonce, 8).unwrap();
    assert_eq!(log.len(), 3);
    assert_eq!(log.section_max_bytes(Section::P2), 150);
    assert_eq!(log.section_max_bytes(Section::Head), 0);
}

const SRC: [(&str, &str); 11] = [
    ("alloc.rs", include_str!("../gpures/alloc.rs")),
    ("chain.rs", include_str!("../gpures/chain.rs")),
    ("claimlog.rs", include_str!("../gpures/claimlog.rs")),
    ("exec.rs", include_str!("../gpures/exec.rs")),
    ("key.rs", include_str!("../gpures/key.rs")),
    ("mod.rs", include_str!("../gpures/mod.rs")),
    ("op.rs", include_str!("../gpures/op.rs")),
    ("plan.rs", include_str!("../gpures/plan.rs")),
    ("prooflog.rs", include_str!("../gpures/prooflog.rs")),
    ("region.rs", include_str!("../gpures/region.rs")),
    ("words.rs", include_str!("../gpures/words.rs")),
];

/// Hits for a conversion between slices or a mint outside its callers.
fn slice_hits(file: &str, src: &str) -> Vec<String> {
    let mut v = vec![];
    for p in ["From<SecSlice>", "From<PubSlice>", "Into<PubSlice>", "Into<SecSlice>", "transmute"] {
        if src.contains(p) {
            v.push(format!("{file}: {p}"));
        }
    }
    if !["region.rs", "alloc.rs", "prooflog.rs"].contains(&file) {
        for p in ["mint_pub(", "mint_sec("] {
            if src.contains(p) {
                v.push(format!("{file}: {p}"));
            }
        }
    }
    if file != "key.rs" && src.contains("HeldStatement::from_statement(") {
        v.push(format!("{file}: HeldStatement::from_statement("));
    }
    if !["alloc.rs", "exec.rs"].contains(&file) {
        for p in ["Region { ptr", "secret: false"] {
            if src.contains(p) {
                v.push(format!("{file}: {p}"));
            }
        }
    }
    if file != "region.rs" {
        for p in ["PubSlice { r", "SecSlice { r"] {
            if src.contains(p) {
                v.push(format!("{file}: {p}"));
            }
        }
    }
    v
}

#[test]
fn no_conversion_between_pub_and_sec_slices() {
    for (f, s) in SRC {
        assert_eq!(slice_hits(f, s), Vec::<String>::new());
    }
    // Controls: the scan must catch each planted form.
    assert!(!slice_hits("op.rs", "let x = mint_sec(r, 0, 1);").is_empty());
    assert!(!slice_hits("chain.rs", "impl From<SecSlice> for PubSlice {}").is_empty());
    assert!(!slice_hits("plan.rs", "PubSlice { r, off, len, prov }").is_empty());
    assert!(slice_hits("alloc.rs", "mint_pub(r, 0, 1, p)").is_empty());
    assert!(!slice_hits("op.rs", "let r = Region { ptr: 0, ..x };").is_empty());
    assert!(!slice_hits("plan.rs", "Region { secret: false, ..s.r }").is_empty());
    assert!(!slice_hits("exec.rs", "HeldStatement::from_statement(1, 2, 3, 4, 0, 0, 1)").is_empty());
    assert!(slice_hits("key.rs", "HeldStatement::from_statement(1, 2, 3, 4, 0, 0, 1)").is_empty());
}

#[test]
fn flag_names_are_registered_as_the_design_lists_them() {
    assert_eq!(FLAG_GPURES, "ZKML_GPURES");
    assert_eq!(FLAG_GPURES_STEPS.len(), 10);
    assert!(FLAG_GPURES_STEPS.iter().all(|f| f.starts_with("ZKML_GPURES_")));
    assert_eq!(H1_LAG_LAYERS, 1);
    assert_eq!(MAX_HOST_WAITS_PER_LAYER, 4);
    assert_eq!(DevScalars::A.end, DevScalars::M.start);
    assert_eq!(DevScalars::M.end, DevScalars::H.start);
}

#[test]
fn guard_points_are_ordered_documented_and_gp3_is_the_one_exception() {
    let g = GuardPoint::ALL;
    assert_eq!(g.len(), 7);
    assert!(g.windows(2).all(|w| w[0] < w[1]));
    assert!(g.iter().all(|p| p.reads().len() > 10));
    assert!(g.contains(&GuardPoint::GpP2) && g.contains(&GuardPoint::GpF2));
    let ex: Vec<_> = g.iter().filter(|p| p.is_named_exception()).collect();
    assert_eq!(ex, vec![&GuardPoint::Gp3]);
    // A plan can register every point as a site.
    let mut s = GSizer::new();
    let names = ["a", "b", "c", "d", "e", "f", "g"];
    for (n, p) in names.iter().zip(g) {
        GAlloc::guarded_site(&mut s, n, p).unwrap();
    }
    assert_eq!(s.sites().len(), 7);
}

/// An op that reads `reads` and writes `writes` with a declass kind.
fn rw_op(reads: &[Region], writes: &[Region], d: Declass, kind: OpKind) -> Box<dyn Op> {
    let mut op = StubOp::named("leaky", kind);
    op.meta.reads.extend_from_slice(reads);
    op.meta.writes.extend_from_slice(writes);
    op.meta.declass = d;
    Box::new(op)
}

const LEAKY: &str = "gpures: secret to public without a declass kind: leaky";

#[test]
fn declass_conditions_are_enforced_at_0x07() {
    let (p7, p0) = (aud(7, 7), aud(0, 0));
    let mut s = GSizer::new();
    let sec = GAlloc::secret_slice(&mut s, "sec", 4, Elem::Gl64).unwrap();
    let out = GAlloc::public_slice(&mut s, "out", 4, Elem::Gl64).unwrap();
    let other = GAlloc::public_slice(&mut s, "other", 4, Elem::Gl64).unwrap();
    let none = Declared::default();
    let check = |ops: &[Box<dyn Op>], d: &Declared| plan_privacy_boundary(&p7, ops, d);
    let refused = |ops: &[Box<dyn Op>], d: &Declared| assert_eq!(check(ops, d).unwrap_err().0, LEAKY);
    let kinds = [OpKind::Kernel, OpKind::Copy];
    // Bare kinds on a Copy or a Kernel are refused (planted controls).
    for k in kinds {
        for d in [
            Declass::None,
            Declass::Masked,
            Declass::HidingCommit,
            Declass::DeclaredLeak(LeakRow(11)),
            Declass::MaskOp,
            Declass::Refusal,
        ] {
            refused(&[rw_op(&[sec.r], &[out.r], d, k)], &none);
        }
    }
    // HidingCommit: the destination must be a declared commitment output.
    let commit = Declared { commit_outputs: vec![out.r], leaks: vec![] };
    let hc = || rw_op(&[sec.r], &[out.r], Declass::HidingCommit, OpKind::Kernel);
    assert!(check(&[hc()], &commit).is_ok());
    refused(&[rw_op(&[sec.r], &[other.r], Declass::HidingCommit, OpKind::Kernel)], &commit);
    refused(&[rw_op(&[sec.r], &[out.r, other.r], Declass::HidingCommit, OpKind::Kernel)], &commit);
    // DeclaredLeak(row): allowed row, region declared for that row.
    let leak11 = Declared { commit_outputs: vec![], leaks: vec![(LeakRow(11), out.r)] };
    let dl = |row| rw_op(&[sec.r], &[out.r], Declass::DeclaredLeak(LeakRow(row)), OpKind::Kernel);
    assert!(check(&[dl(11)], &leak11).is_ok());
    refused(&[dl(13)], &leak11);
    refused(&[rw_op(&[sec.r], &[other.r], Declass::DeclaredLeak(LeakRow(11)), OpKind::Kernel)], &leak11);
    let leak99 = Declared { commit_outputs: vec![], leaks: vec![(LeakRow(99), out.r)] };
    refused(&[dl(99)], &leak99);
    assert!(GAlloc::declare_leak(&mut s, LeakRow(99), &out).is_err());
    assert!(GAlloc::declare_leak(&mut s, LeakRow(11), &out).is_ok());
    assert!(GAlloc::declare_commit_output(&mut s, &out).is_ok());
    assert_eq!(s.declared().leaks.len(), 1);
    assert_eq!(s.declared().commit_outputs.len(), 1);
    // Masked: a Kernel that reads a non-Clear MaskOp output on its path.
    let lab = SeedLabel { layer: 0, oracle: 7, slot: 0 };
    let mk = MaskOp::new(&p7, &mut s, "mk", MaskKind::Msc { instance: 0 }, sec, lab, 4, Elem::Gl64).unwrap();
    let md = mk.dst().r;
    let masked = |k| rw_op(&[sec.r, md], &[out.r], Declass::Masked, k);
    assert!(check(&[Box::new(mk.clone()) as Box<dyn Op>, masked(OpKind::Kernel)], &none).is_ok());
    refused(&[masked(OpKind::Kernel)], &none); // no MaskOp on the path
    refused(&[Box::new(mk.clone()) as Box<dyn Op>, masked(OpKind::Copy)], &none); // a Copy gets no Masked
    refused(&[Box::new(mk) as Box<dyn Op>, rw_op(&[sec.r], &[out.r], Declass::Masked, OpKind::Kernel)], &none);
    // The open profile has no secret regions to declassify.
    assert!(plan_privacy_boundary(&p0, &[rw_op(&[sec.r], &[out.r], Declass::None, OpKind::Kernel)], &none).is_ok());
}

#[test]
fn clear_mask_op_is_refused_by_the_boundary_at_0x07() {
    let (p7, p0) = (aud(7, 7), aud(0, 0));
    let mut s = GSizer::new();
    let sec = GAlloc::secret_slice(&mut s, "sec", 4, Elem::Gl64).unwrap();
    let lab = SeedLabel { layer: 0, oracle: 7, slot: 0 };
    // The builder refuses at 0x07; the open profile may build it.
    assert!(MaskOp::new(&p7, &mut s, "c7", MaskKind::Clear, sec, lab, 4, Elem::Gl64).is_err());
    let clear = MaskOp::new(&p0, &mut s, "c0", MaskKind::Clear, sec, lab, 4, Elem::Gl64).unwrap();
    assert_eq!(clear.kind(), MaskKind::Clear);
    let ops: Vec<Box<dyn Op>> = vec![Box::new(clear)];
    assert!(plan_privacy_boundary(&p0, &ops, &Declared::default()).is_ok());
    // The same op in a 0x07 plan is refused from its mask kind alone.
    let e = plan_privacy_boundary(&p7, &ops, &Declared::default()).unwrap_err();
    assert_eq!(e.0, "gpures: clear export of a secret region under private weights: c0");
    // A hand-made op with a Clear kind and a MaskOp declass is refused too.
    let mut fake = StubOp::named("fake", OpKind::MaskOp);
    fake.meta.mask_kind = Some(MaskKind::Clear);
    fake.meta.declass = Declass::MaskOp;
    let out = GAlloc::public_slice(&mut s, "fo", 4, Elem::Gl64).unwrap();
    fake.meta.reads.push(sec.r);
    fake.meta.writes.push(out.r);
    assert!(plan_privacy_boundary(&p7, &[Box::new(fake) as Box<dyn Op>], &Declared::default()).is_err());
}

#[test]
fn refusal_declass_is_not_vacuous_for_decl_check_and_claim_check() {
    let p7 = aud(7, 7);
    let mut s = GSizer::new();
    let dev = GAlloc::secret_slice(&mut s, "dev", 1, Elem::Gl64).unwrap();
    let decl = GAlloc::public_slice(&mut s, "decl", 1, Elem::Gl64).unwrap();
    let extra = GAlloc::public_slice(&mut s, "extra", 1, Elem::Gl64).unwrap();
    let site = GAlloc::guarded_site(&mut s, "frac differs", GuardPoint::GpF2).unwrap();
    let none = Declared::default();
    let dc = DeclCheck::new(site, dev, decl, DeclRule::Equal);
    assert_eq!(dc.declass(), Declass::Refusal);
    // It reads a Secret region and writes its word region: the rule is entered and holds.
    assert!(dc.reads().iter().any(|r| r.secret));
    assert_eq!(dc.writes(), &[site.word_region(), site.index_region()]);
    assert!(plan_privacy_boundary(&p7, &[Box::new(dc.clone()) as Box<dyn Op>], &none).is_ok());
    // Planted: 1 extra Public write must fail.
    let mut bad = dc.clone();
    bad.meta.writes.push(extra.r);
    assert_eq!(plan_privacy_boundary(&p7, &[Box::new(bad) as Box<dyn Op>], &none).unwrap_err().0.contains("declass"), true);
    // Planted: the word region of another site is not this op's.
    let site2 = GAlloc::guarded_site(&mut s, "other site", GuardPoint::GpF2).unwrap();
    let mut wrong = dc;
    wrong.meta.writes = vec![site2.word_region()];
    assert!(plan_privacy_boundary(&p7, &[Box::new(wrong) as Box<dyn Op>], &none).is_err());
    let cl = GAlloc::secret_slice(&mut s, "cl", 1, Elem::Gl64).unwrap();
    let cc = ClaimCheck::new(&p7, ClaimSlot(0)..ClaimSlot(1), cl, decl, vec![MaskKind::LinClaim { slot: 0 }], site2)
        .unwrap();
    assert!(cc.reads().iter().any(|r| r.secret));
    assert_eq!(cc.writes(), &[site2.word_region(), site2.index_region()]);
    assert!(plan_privacy_boundary(&p7, &[Box::new(cc.clone()) as Box<dyn Op>], &none).is_ok());
    let mut bad = cc;
    bad.meta.writes.push(extra.r);
    assert!(plan_privacy_boundary(&p7, &[Box::new(bad) as Box<dyn Op>], &none).is_err());
}

/// Registers 1 site at a guard point.
struct GuardPart(GuardPoint);
impl Part for GuardPart {
    fn name(&self) -> &'static str {
        "guard_part"
    }
    fn plan(&self, a: &mut dyn GAlloc, _io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        GAlloc::guarded_site(a, "guard word", self.0)?;
        Ok(vec![])
    }
}

#[test]
fn sites_must_be_issued_by_the_plan_sizer() {
    let t = TaintRegistry::default();
    let a = aud(0, 0);
    // A site from another sizer is refused (planted).
    let mut other = GSizer::new();
    let foreign = GAlloc::guarded_site(&mut other, "foreign", GuardPoint::Gp3).unwrap();
    let mut op = StubOp::named("uses_foreign", OpKind::Kernel);
    op.meta.sites.push(foreign);
    let mut mine = GSizer::new();
    let own = GAlloc::guarded_site(&mut mine, "own", GuardPoint::Gp3).unwrap();
    assert!(mine.owns(&own) && !mine.owns(&foreign));
    let e = check_sites(&mine, &[Box::new(op) as Box<dyn Op>]).unwrap_err();
    assert_eq!(e.0, "gpures: op uses a site the plan did not register: uses_foreign");
    let mut ok = StubOp::named("uses_own", OpKind::Kernel);
    ok.meta.sites.push(own);
    ok.meta.clamps.push(Clamp { site: own, what: ClampKind::Len { cap: 4 } });
    assert!(check_sites(&mine, &[Box::new(ok) as Box<dyn Op>]).is_ok());
    let mut bad_clamp = StubOp::named("clamp_foreign", OpKind::Kernel);
    bad_clamp.meta.clamps.push(Clamp { site: foreign, what: ClampKind::Len { cap: 4 } });
    assert!(check_sites(&mine, &[Box::new(bad_clamp) as Box<dyn Op>]).is_err());
    // Real plans pass.
    assert!(build_plan(&[&LegPart], input(a, Variant::P2, &[20, 30]), &t, false).is_ok());
}

#[test]
fn guard_points_gp_p2_and_gp_f2_exist_for_every_layer() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let k2 = input(a, Variant::P2, &[]).key();
    let k4 = input(a, Variant::P4 { last: false }, &[]).key();
    let k4l = input(a, Variant::P4 { last: true }, &[]).key();
    let build = |v: Variant, g: GuardPoint| build_plan(&[&GuardPart(g)], input(a, v, &[]), &t, false).unwrap();
    let mut set = PlanSet::default();
    set.insert(build(Variant::P2, GuardPoint::GpP2));
    set.insert(build(Variant::P4 { last: false }, GuardPoint::GpF2));
    set.insert(build(Variant::P4 { last: true }, GuardPoint::GpF2));
    let p2k = vec![k2; 16];
    let mut p4k = vec![k4; 15];
    p4k.push(k4l);
    assert!(check_guard_coverage(&a, &set, &p2k, &p4k).is_ok());
    // Planted: a P4 plan with no GP-F2 fails; so does a P2 plan with no GP-P2.
    let mut no_f2 = PlanSet::default();
    no_f2.insert(build(Variant::P2, GuardPoint::GpP2));
    no_f2.insert(build(Variant::P4 { last: false }, GuardPoint::Gp3));
    no_f2.insert(build(Variant::P4 { last: true }, GuardPoint::GpF2));
    assert!(check_guard_coverage(&a, &no_f2, &p2k, &p4k).unwrap_err().0.contains("GP-F2"));
    let mut no_p2 = PlanSet::default();
    no_p2.insert(build(Variant::P2, GuardPoint::Gp1));
    no_p2.insert(build(Variant::P4 { last: false }, GuardPoint::GpF2));
    no_p2.insert(build(Variant::P4 { last: true }, GuardPoint::GpF2));
    assert!(check_guard_coverage(&a, &no_p2, &p2k, &p4k).unwrap_err().0.contains("GP-P2"));
    // Too few layers, and a missing plan, fail.
    assert!(check_guard_coverage(&a, &set, &p2k[..15], &p4k).is_err());
    assert!(check_guard_coverage(&a, &PlanSet::default(), &p2k, &p4k).is_err());
}

/// FRESH_GR1 R1: the key of each slot has the variant of its slot.
#[test]
fn guard_coverage_checks_the_variant_of_each_key() {
    let t = TaintRegistry::default();
    let aud4 = Auditor::from_statement(&HeldStatement::from_statement(1, 4096, 4, 4, 0, 0, 2), Arch::Sm90).unwrap();
    let set4 = {
        let mut s4 = PlanSet::default();
        for (v, g) in
            [(Variant::P2, GuardPoint::GpP2), (Variant::P4 { last: false }, GuardPoint::GpF2), (Variant::P4 { last: true }, GuardPoint::GpF2), (Variant::Head, GuardPoint::GpP2)]
        {
            s4.insert(build_plan(&[&GuardPart(g)], input(aud4, v, &[]), &t, false).unwrap());
        }
        s4
    };
    let k = |v: Variant| input(aud4, v, &[]).key();
    let (p2, p4, p4l, ph) = (k(Variant::P2), k(Variant::P4 { last: false }), k(Variant::P4 { last: true }), k(Variant::Head));
    let good_p4 = vec![p4, p4, p4, p4l];
    // Positive control.
    assert!(check_guard_coverage(&aud4, &set4, &vec![p2; 4], &good_p4).is_ok());
    // A Head key (whose plan holds a GP-P2 site) in a P2 slot is refused by variant.
    let e = check_guard_coverage(&aud4, &set4, &[p2, ph, p2, p2], &good_p4).unwrap_err();
    assert_eq!(e.0, "gpures: layer 1 P2 key is not variant P2");
    // The last layer needs P4 { last: true }; a non-last P4 key there is refused, and so is a last one early.
    let e = check_guard_coverage(&aud4, &set4, &vec![p2; 4], &[p4, p4, p4, p4]).unwrap_err();
    assert_eq!(e.0, "gpures: layer 3 P4 key is not variant P4 with last = true");
    let e = check_guard_coverage(&aud4, &set4, &vec![p2; 4], &[p4, p4l, p4, p4l]).unwrap_err();
    assert_eq!(e.0, "gpures: layer 1 P4 key is not variant P4 with last = false");
}

#[test]
fn f0_export_list_at_0x07_is_the_allow_list_element_by_element() {
    let p7 = aud(7, 7);
    let want = [
        "ledger.layer_fracs",
        "ledger.f_flo_normed_op",
        "ledger.weight_leaf_fracs",
        "ledger.embedding_frac",
        "ledger.rowscale_leaf_fracs",
        "ledger.cast_req_params",
        "refusal_words",
    ];
    assert_eq!(f0_export_list(&p7, FwdStage::F0), want.to_vec());
    assert_eq!(f0_export_list(&p7, FwdStage::F1), vec!["refusal_words"]);
    assert_eq!(f0_export_list(&p7, FwdStage::F2), vec!["refusal_words"]);
    assert_eq!(F0_LEAK_ROWS, [5, 7, 9, 13]);
    assert!(validate_f0_export(&p7, FwdStage::F0, &want).is_ok());
    // Planted: DevOnly scalars in the export fail, at every stage.
    for st in [FwdStage::F0, FwdStage::F1, FwdStage::F2] {
        for bad in ["bit_counts_budgets", "fwdmod_scalars", "out_bound"] {
            assert!(validate_f0_export(&p7, st, &["refusal_words", bad]).is_err());
        }
    }
    assert!(validate_f0_export(&p7, FwdStage::F1, &["ledger.layer_fracs"]).is_err());
    assert!(validate_f0_export(&p7, FwdStage::F0, &[]).is_err());
    // Diagnostics at 0x00 may read the scalars.
    let p0 = aud(0, 0);
    assert!(validate_f0_export(&p0, FwdStage::F1, &["fwdmod_scalars"]).is_ok());
    assert!(f0_export_list(&p0, FwdStage::F0).contains(&"bit_counts_budgets"));
}

#[test]
fn per_op_compare_is_refused_at_0x07_outside_the_test_seed_build() {
    let (p7, p0) = (aud(7, 7), aud(0, 0));
    let e = check_compare_flag(&p7, false).unwrap_err();
    assert_eq!(e.0, "gpures: per-op compare under private weights needs the test-seed build");
    assert!(check_compare_flag(&p7, true).is_ok());
    assert!(check_compare_flag(&p0, false).is_ok());
    assert_eq!(FLAG_GPURES_COMPARE, "ZKML_GPURES_COMPARE");
}

#[test]
fn refusal_word_is_0_or_1_and_the_index_is_devonly_at_0x07() {
    let (p0, p7) = (aud(0, 0), aud(7, 7));
    let w = LayerWords::standard();
    for raw in [0u32, 1] {
        assert_eq!(RefusalWord::host_read(&p7, raw).unwrap(), RefusalWord(raw));
    }
    // Planted: an index in the word (2, 17) is refused at 0x07, accepted at 0x00.
    for raw in [2u32, 17, u32::MAX] {
        let e = RefusalWord::host_read(&p7, raw).unwrap_err();
        assert_eq!(e.0, "gpures: refusal word above 1 under private weights");
        assert!(RefusalWord::host_read(&p0, raw).is_ok());
    }
    // The WITDEV row is a Refusal word: 0 or 1 by name.
    assert_eq!(w.check_host_word(&p7, "witdev_mismatch", 1).unwrap(), 1);
    assert!(w.check_host_word(&p7, "witdev_mismatch", 7).is_err());
    assert!(w.check_host_word(&p7, "refusal", 3).is_err());
    // refusal_index is DevOnly: not in the 0x07 export table, refused by name
    // when read or planted into a table; readable at 0x00.
    let t7 = w.export_table(&p7);
    assert!(t7.names.contains(&"refusal") && !t7.names.contains(&"refusal_index"));
    assert!(w.export_table(&p0).names.contains(&"refusal_index"));
    let e = w.check_host_word(&p7, "refusal_index", 5).unwrap_err();
    assert!(e.0.contains("DevOnly word in the host export set"), "{e}");
    assert_eq!(w.check_host_word(&p0, "refusal_index", 5).unwrap(), 5);
    let mut planted = t7.clone();
    planted.names.push("refusal_index");
    assert!(w.validate_export(&planted, &p7).is_err());
    assert!(w.validate_export(&t7, &p7).is_ok());
}

#[test]
fn every_site_carries_a_secret_index_region_next_to_its_public_word() {
    let mut s = GSizer::new();
    let a = GAlloc::guarded_site(&mut s, "site a", GuardPoint::Gp1).unwrap();
    let b = GAlloc::guarded_site(&mut s, "site b", GuardPoint::Gp3).unwrap();
    for x in [a, b] {
        assert!(!x.word_region().secret && x.index_region().secret);
        assert_ne!(x.word_region().off, x.index_region().off);
    }
    assert_ne!(a.index_region().off, b.index_region().off);
    assert!(s.owns(&a) && s.owns(&b));
    assert!(s.secret_bytes() >= 512);
}

#[test]
fn exec_refused_word_is_clamped_to_1_at_0x07() {
    let (p0, p7) = (aud(0, 0), aud(7, 7));
    assert_eq!(ExecErr::refused(&p7, "cast bound", 9), ExecErr::Refused { site: "cast bound", word: 1 });
    assert_eq!(ExecErr::refused(&p7, "cast bound", 1), ExecErr::Refused { site: "cast bound", word: 1 });
    assert_eq!(ExecErr::refused(&p0, "cast bound", 9), ExecErr::Refused { site: "cast bound", word: 9 });
    let mut c = AttemptCopies::new();
    let e = abort(&p7, &mut c, "frac differs", 42);
    assert_eq!(e.to_string(), "frac differs (word 1)");
}

fn filled() -> AttemptCopies {
    let mut c = AttemptCopies::new();
    c.write(HostCopy::Ring, &[0xA5; 300]);
    c.write(HostCopy::H2Structs, &[0x5A; 120]);
    c.write(HostCopy::H2Buf, &[0xFF; 777]);
    c.write(HostCopy::H1Copies, &[0x11; 64]);
    c
}

#[test]
fn abort_wipe_zeroes_the_ring_h2_and_h1_copies() {
    let p7 = aud(7, 7);
    let mut c = filled();
    for k in HostCopy::ALL {
        assert!(c.high_water(k) > 0);
        assert!(c.nonzero_bytes(k) > 0);
    }
    let e = abort(&p7, &mut c, "claim log differs from LayerV", 1);
    assert!(matches!(e, ExecErr::Refused { .. }));
    for k in HostCopy::ALL {
        assert_eq!(c.nonzero_bytes(k), 0, "{k:?}");
        assert!(c.high_water(k) > 0, "the gate is not vacuous: {k:?}");
    }
    assert_eq!(c.high_water(HostCopy::H2Buf), 777);
}

#[test]
fn a_planted_skip_of_any_wipe_leaves_nonzero_bytes() {
    for skip in HostCopy::ALL {
        let mut c = filled();
        c.abort_wipe_skipping(skip);
        assert!(c.nonzero_bytes(skip) > 0, "skip {skip:?} must be seen by the hook");
        for k in HostCopy::ALL.iter().filter(|k| **k != skip) {
            assert_eq!(c.nonzero_bytes(*k), 0);
        }
    }
    // An empty run proves nothing: high water 0 everywhere.
    let c = AttemptCopies::new();
    assert!(HostCopy::ALL.iter().all(|k| c.high_water(*k) == 0 && c.nonzero_bytes(*k) == 0));
}

#[test]
fn ring_is_also_wiped_after_the_file_write_under_0x07_only() {
    let (p0, p7) = (aud(0, 0), aud(7, 7));
    let mut c7 = filled();
    c7.wipe_ring_after_file(&p7);
    assert_eq!(c7.nonzero_bytes(HostCopy::Ring), 0);
    assert!(c7.nonzero_bytes(HostCopy::H2Buf) > 0, "only the ring is wiped here");
    let mut c0 = filled();
    c0.wipe_ring_after_file(&p0);
    assert!(c0.nonzero_bytes(HostCopy::Ring) > 0, "control: the open profile does not wipe here");
    // Written words only: bytes past the written length are not touched.
    let mut c = AttemptCopies::new();
    c.write(HostCopy::Ring, &[7; 10]);
    c.abort_wipe();
    c.write(HostCopy::Ring, &[9; 4]);
    c.abort_wipe();
    assert_eq!(c.nonzero_bytes(HostCopy::Ring), 0);
}

/// FRESH_GR1 R2: HidingCommit and DeclaredLeak only on Kernel ops.
#[test]
fn hiding_commit_and_declared_leak_only_on_kernel_ops() {
    let p7 = aud(7, 7);
    let mut s = GSizer::new();
    let sec = GAlloc::secret_slice(&mut s, "sec", 4, Elem::Gl64).unwrap();
    let out = GAlloc::public_slice(&mut s, "out", 4, Elem::Gl64).unwrap();
    let commit = Declared { commit_outputs: vec![out.r], leaks: vec![] };
    let leak11 = Declared { commit_outputs: vec![], leaks: vec![(LeakRow(11), out.r)] };
    let check = |op: Box<dyn Op>, d: &Declared| plan_privacy_boundary(&p7, &[op], d);
    // Positive controls: the same declarations pass on a Kernel op.
    assert!(check(rw_op(&[sec.r], &[out.r], Declass::HidingCommit, OpKind::Kernel), &commit).is_ok());
    assert!(check(rw_op(&[sec.r], &[out.r], Declass::DeclaredLeak(LeakRow(11)), OpKind::Kernel), &leak11).is_ok());
    // A Copy writing a declared commitment region or a declared leak region is refused.
    let e = check(rw_op(&[sec.r], &[out.r], Declass::HidingCommit, OpKind::Copy), &commit).unwrap_err();
    assert_eq!(e.0, LEAKY);
    let e = check(rw_op(&[sec.r], &[out.r], Declass::DeclaredLeak(LeakRow(11)), OpKind::Copy), &leak11).unwrap_err();
    assert_eq!(e.0, LEAKY);
}

/// The statement-path files that may mint a HeldStatement outside the gpures tests.
const STMT_MINT_ALLOWED: [&str; 3] = ["src/gpu1to1/gpures/key.rs", "src/gpu1to1/tests/gpures_tests.rs", "src/stmt_v13.rs"];

/// Source with comments and all whitespace removed: a split line, an indent or a comment between
/// the tokens cannot hide or fake a mint call (REVIEW5 Y1).
fn squeeze(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else {
            if !b[i].is_ascii_whitespace() {
                out.push(b[i] as char);
            }
            i += 1;
        }
    }
    out
}

/// FRESH_GR1 R3 and REVIEW5 Y1: every way to reach a HeldStatement mint outside the allowed files:
/// a call (also split across lines), a function-pointer use, an alias (`HeldStatement as X`), a
/// brace or glob import. `from_statement` only from the statement path; `from_proof`, `from_env`
/// and `from_layer_content` never outside key.rs and this test file.
fn mint_hits(rel: &str, src: &str) -> Vec<String> {
    let q = squeeze(src);
    let mut v = vec![];
    let forms = |names: &[&str]| -> Vec<String> {
        let mut f: Vec<String> = names.iter().map(|n| format!("HeldStatement::{n}")).collect();
        f.extend(["HeldStatementas", "HeldStatement::{", "HeldStatement::*"].map(String::from));
        f
    };
    if !STMT_MINT_ALLOWED.contains(&rel) {
        for p in forms(&["from_statement"]) {
            if q.contains(&p) {
                v.push(format!("{rel}: {p}"));
            }
        }
    }
    if !["src/gpu1to1/gpures/key.rs", "src/gpu1to1/tests/gpures_tests.rs"].contains(&rel) {
        for p in forms(&["from_proof", "from_env", "from_layer_content"]) {
            if q.contains(&p) && !v.iter().any(|h| h.ends_with(&p)) {
                v.push(format!("{rel}: {p}"));
            }
        }
    }
    v
}

fn rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                continue;
            }
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn held_statement_mints_come_only_from_the_statement_path() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = vec![];
    for d in ["src", "examples", "tests", "../verifier/zkml-reduction/src", "../verifier/zkml-verifier/src"] {
        rs_files(&root.join(d), &mut files);
    }
    assert!(files.len() > 200, "the scan found {} files: it did not run", files.len());
    let mut hits = vec![];
    for f in &files {
        let rel = f.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        if let Ok(src) = std::fs::read_to_string(f) {
            hits.extend(mint_hits(&rel, &src));
        }
    }
    assert_eq!(hits, Vec::<String>::new());
    // Controls: the scan must catch a planted caller outside the statement path, and accept the allowed ones.
    let call = "let h = HeldStatement::from_statement(1, 4096, 16, 4, 0, 0, 8);";
    assert!(!mint_hits("src/skel/full.rs", call).is_empty());
    assert!(!mint_hits("src/bin/zkml_prove_to_file.rs", call).is_empty());
    assert!(mint_hits("src/stmt_v13.rs", call).is_empty());
    assert!(!mint_hits("src/stmt_v13.rs", "HeldStatement::from_env(1, 4096, 16, 4, 0, 0, 8)").is_empty());
    assert!(!mint_hits("../verifier/zkml-reduction/src/skel.rs", "HeldStatement::from_proof(1, 4096, 16, 4, 0, 0, 8)").is_empty());
    assert!(mint_hits("src/gpu1to1/gpures/key.rs", "HeldStatement::from_proof(1, 2, 3, 4, 0, 0, 1)").is_empty());
    // REVIEW5 Y1 controls: a split line, an alias, a brace import, a function pointer are caught;
    // a mention in a comment is not.
    assert!(!mint_hits("src/skel/full.rs", "let h = HeldStatement\n    ::\n    from_statement(1, 4096, 16, 4, 0, 0, 8);").is_empty());
    assert!(!mint_hits("src/skel/full.rs", "use a::HeldStatement as H; let h = H::from_statement(1, 2, 3, 4, 0, 0, 1);").is_empty());
    assert!(!mint_hits("src/skel/full.rs", "use a::HeldStatement::{from_statement};").is_empty());
    assert!(!mint_hits("src/skel/full.rs", "let f = HeldStatement::from_statement;").is_empty());
    assert!(mint_hits("src/skel/full.rs", "// HeldStatement::from_statement( is only for the loader\n/* HeldStatement::from_proof( */").is_empty());
    assert!(mint_hits("src/stmt_v13.rs", "HeldStatement\n::from_statement(1, 2, 3, 4, 0, 0, 1)").is_empty());
}

// ---- GR-11a Step B: the plan-set builder ----

fn ledger16(f_of_layer: impl Fn(usize) -> Vec<u8>) -> P1Ledger {
    let layers = (0..16)
        .map(|l| {
            f_of_layer(l)
                .iter()
                .enumerate()
                .map(|(i, f)| LedgerLeg { site: SiteKey(10 + i as u32), leg: LegId(0), kind: LegKind::Tight { f: *f } })
                .collect()
        })
        .collect();
    P1Ledger { layers, ..P1Ledger::default() }
}

/// Parts by variant; a part allocates `bytes_p2` or `bytes_p4` public elements besides its guard.
struct VariantParts {
    p2: GuardPart,
    p4: GuardPart,
    secret_leak: Option<LeakPart>,
}

struct LeakPart;
impl Part for LeakPart {
    fn name(&self) -> &'static str {
        "leak_part"
    }
    fn plan(&self, a: &mut dyn GAlloc, _io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        let sec = GAlloc::secret_slice(a, "sec", 4, Elem::Gl64)?;
        let out = GAlloc::public_slice(a, "out", 4, Elem::Gl64)?;
        Ok(vec![rw_op(&[sec.r], &[out.r], Declass::None, OpKind::Kernel)])
    }
}

struct SizedPart(usize);
impl Part for SizedPart {
    fn name(&self) -> &'static str {
        "sized_part"
    }
    fn plan(&self, a: &mut dyn GAlloc, _io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        GAlloc::public_slice(a, "buf", self.0, Elem::Gl64)?;
        Ok(vec![])
    }
}

impl PartSource for VariantParts {
    fn parts(&self, variant: Variant, _bits: u8) -> Vec<&dyn Part> {
        let mut v: Vec<&dyn Part> = match variant {
            Variant::P2 => vec![&self.p2],
            _ => vec![&self.p4],
        };
        if let Some(l) = &self.secret_leak {
            v.push(l);
        }
        v
    }
}

fn parts_ok() -> VariantParts {
    VariantParts { p2: GuardPart(GuardPoint::GpP2), p4: GuardPart(GuardPoint::GpF2), secret_leak: None }
}

#[test]
fn plan_set_shares_plans_by_key_and_not_by_layer() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    // 16 layers with equal profiles: 1 P2 plan, 1 non-last P4 plan, 1 last P4 plan.
    let same = ledger16(|_| vec![20, 30]);
    let b = build_plan_set(&a, &same, &parts_ok(), &t, false, Scope::P2AndP4).unwrap();
    assert_eq!(b.set.plans.len(), 3);
    assert_eq!((b.p2_keys.len(), b.p4_keys.len()), (16, 16));
    assert!(b.p2_keys.iter().all(|k| *k == b.p2_keys[0]));
    assert_eq!(b.p4_keys[15].variant, Variant::P4 { last: true });
    // K0: the P2 variant alone builds 1 plan and no P4 key.
    let k0 = build_plan_set(&a, &same, &parts_ok(), &t, false, Scope::P2Only).unwrap();
    assert_eq!((k0.set.plans.len(), k0.p4_keys.len()), (1, 0));
    // A different profile at layer 5 gives a second P2 plan and a second non-last P4 plan (control).
    let diff = ledger16(|l| if l == 5 { vec![20, 53] } else { vec![20, 30] });
    let d = build_plan_set(&a, &diff, &parts_ok(), &t, false, Scope::P2AndP4).unwrap();
    assert_eq!(d.set.plans.len(), 5);
    assert_ne!(d.p2_keys[5], d.p2_keys[4]);
}

#[test]
fn plan_set_refuses_a_missing_guard_by_name() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let led = ledger16(|_| vec![20]);
    let no_p2 = VariantParts { p2: GuardPart(GuardPoint::Gp1), ..parts_ok() };
    let e = build_plan_set(&a, &led, &no_p2, &t, false, Scope::P2Only).err().unwrap();
    assert_eq!(e.0, "gpures: layer 0 has no GP-P2 guard");
    let no_f2 = VariantParts { p4: GuardPart(GuardPoint::Gp3), ..parts_ok() };
    let e = build_plan_set(&a, &led, &no_f2, &t, false, Scope::P2AndP4).err().unwrap();
    assert_eq!(e.0, "gpures: layer 0 has no GP-F2 guard");
    // The P2-only scope does not need the P4 guard (control).
    assert!(build_plan_set(&a, &led, &no_f2, &t, false, Scope::P2Only).is_ok());
    // A ledger with fewer layers than the statement is refused before any plan.
    let short = P1Ledger { layers: vec![vec![]; 3], ..P1Ledger::default() };
    assert!(build_plan_set(&a, &short, &parts_ok(), &t, false, Scope::P2Only).is_err());
}

#[test]
fn plan_set_runs_the_privacy_boundary_on_every_plan() {
    let p7 = aud(7, 7);
    let t = TaintRegistry::default();
    let led = ledger16(|_| vec![]);
    let leaky = VariantParts { secret_leak: Some(LeakPart), ..parts_ok() };
    let e = build_plan_set(&p7, &led, &leaky, &t, false, Scope::P2Only).err().unwrap();
    assert_eq!(e.0, LEAKY);
    // The same op in the open profile is not a secret to public crossing (control).
    assert!(build_plan_set(&aud(0, 0), &led, &leaky, &t, false, Scope::P2Only).is_ok());
}

#[test]
fn plan_set_arena_is_the_maximum_over_keys() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let led = ledger16(|_| vec![]);
    struct Sized(SizedPart, SizedPart, GuardPart, GuardPart);
    impl PartSource for Sized {
        fn parts(&self, variant: Variant, _bits: u8) -> Vec<&dyn Part> {
            match variant {
                Variant::P2 => vec![&self.0, &self.2],
                _ => vec![&self.1, &self.3],
            }
        }
    }
    let small_p2 = Sized(SizedPart(8), SizedPart(1024), GuardPart(GuardPoint::GpP2), GuardPart(GuardPoint::GpF2));
    let b = build_plan_set(&a, &led, &small_p2, &t, false, Scope::P2AndP4).unwrap();
    let max = b.set.plans.values().map(|p| p.sizer.total_bytes()).max().unwrap();
    assert_eq!(b.set.arena_bytes(), max);
    assert!(max >= 1024 * 8, "the P4 plan is the largest");
    let p2_only = build_plan_set(&a, &led, &small_p2, &t, false, Scope::P2Only).unwrap();
    assert!(p2_only.set.arena_bytes() < max, "the P2-only set does not size the P4 plan (control)");
}

/// A part whose plan depends on the layer index: forbidden (REVIEW5 Y2).
struct LayerSizedPart;
impl Part for LayerSizedPart {
    fn name(&self) -> &'static str {
        "layer_sized"
    }
    fn plan(&self, a: &mut dyn GAlloc, io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr> {
        GAlloc::public_slice(a, "buf", 512 * (1 + io.input.layer as usize), Elem::Gl64)?;
        GAlloc::guarded_site(a, "guard word", GuardPoint::GpP2)?;
        Ok(vec![])
    }
}

struct LayerSource(LayerSizedPart);
impl PartSource for LayerSource {
    fn parts(&self, _variant: Variant, _bits: u8) -> Vec<&dyn Part> {
        vec![&self.0]
    }
}

#[test]
fn plan_set_refuses_a_part_that_depends_on_the_layer() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let led = ledger16(|_| vec![]);
    let e = build_plan_set(&a, &led, &LayerSource(LayerSizedPart), &t, false, Scope::P2Only).err().unwrap();
    assert!(e.0.starts_with("gpures: plan of layer 1 differs from an earlier layer with an equal key"), "{}", e.0);
    // Control: a layer-independent source builds one plan for 16 layers.
    let ok = build_plan_set(&a, &led, &parts_ok(), &t, false, Scope::P2Only).unwrap();
    assert_eq!(ok.set.plans.len(), 1);
}

/// The build bits are part of the key: layers with different bits get different plans (B1SKIP).
struct BitsSource(VariantParts, u16);
impl PartSource for BitsSource {
    fn parts(&self, v: Variant, b: u8) -> Vec<&dyn Part> {
        self.0.parts(v, b)
    }
    fn bits(&self, v: Variant, layer: u16) -> u8 {
        if matches!(v, Variant::P2) && layer + 1 == self.1 { 0 } else { 1 }
    }
}

#[test]
fn build_bits_key_the_plan_and_reserved_bits_are_refused() {
    let a = aud(0, 0);
    let t = TaintRegistry::default();
    let led = ledger16(|_| vec![20, 30]);
    // The last layer keeps the host path (bit 0 clear), the others are device layers: 2 P2 plans.
    let b = build_plan_set(&a, &led, &BitsSource(parts_ok(), 16), &t, false, Scope::P2Only).unwrap();
    assert_eq!(b.set.plans.len(), 2);
    assert_ne!(b.p2_keys[14], b.p2_keys[15]);
    assert_eq!((b.p2_keys[14].bits, b.p2_keys[15].bits), (1, 0));
    // Reserved bits are refused by name.
    struct Reserved(VariantParts);
    impl PartSource for Reserved {
        fn parts(&self, v: Variant, b: u8) -> Vec<&dyn Part> {
            self.0.parts(v, b)
        }
        fn bits(&self, _v: Variant, _l: u16) -> u8 {
            0x02
        }
    }
    let e = build_plan_set(&a, &led, &Reserved(parts_ok()), &t, false, Scope::P2Only).err().unwrap();
    assert_eq!(e.0, "gpures: plan key bits 1 to 7 are reserved");
}
