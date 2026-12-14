//! Second-author CPU tests of PRIVFIX1 (F1, F6, F7, F8, F9). Deepak Buddha.
//! Spec ids S5 to S12 of `brief_sa_privfix1_v2.txt`; from the spec only.
//! A scrub is read by the pipeline hooks and, in a debug form, by `wipe`.

use super::*;
use std::process::Command;
use zkml_reduction::privacy_profile::ProfileOverride;
use zkml_verifier::profile::Profile;

const PRIVATE: [Profile; 3] = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];
const P_GL: u64 = 0xFFFF_FFFF_0000_0001;

fn words(n: usize, seed: u64) -> Vec<B> {
    (0..n as u64).map(|i| B::from(1 + (i.wrapping_mul(7919).wrapping_add(seed)) % 1_000_003)).collect()
}

fn raw(n: usize) -> Vec<u64> {
    (0..n as u64).map(|i| if i % 5 == 4 { P_GL - 1 - i } else { 1 + i.wrapping_mul(0x9E37_79B9) % (P_GL - 1) }).collect()
}

fn as_field(u: &[u64]) -> Vec<B> {
    u.iter().map(|&x| B::from(x)).collect()
}

fn scrubs_seen() -> u64 {
    zkml_reduction::wipe::readback().0
}

/// The count of scrubs is read only where the read-back counter is compiled in.
fn counter_on() -> bool {
    cfg!(debug_assertions)
}

fn view_hook() -> Option<bool> {
    HOST_VIEW_DROP_READBACK.with(|c| c.borrow().clone())
}

fn view_hook_clear() {
    HOST_VIEW_DROP_READBACK.with(|c| *c.borrow_mut() = None);
}

// S7: the view of a lazy buffer is an owned copy, zeroed at its drop.

#[test]
fn sa_s7_an_owned_view_reads_the_old_values_and_is_zeroed_at_drop() {
    for (n, cap_extra) in [(1usize, 0usize), (100, 0), (100, 57), ((1 << 20) + 12_345, 0)] {
        let mut v = words(n, 11);
        v.reserve_exact(cap_extra);
        let want = v.clone();
        view_hook_clear();
        {
            let h = HostView::Owned(v);
            assert_eq!(h.len(), want.len(), "SA_FAIL s7: length of the view");
            assert!(*h == want[..], "SA_FAIL s7: the owned view changed the values or the order (n {n})");
            assert!(h.iter().all(|x| !x.is_zero()), "SA_FAIL s7: planted words must be nonzero");
        }
        assert_eq!(view_hook(), Some(true), "SA_FAIL s7: the owned view was not zeroed at its drop (n {n})");
    }
}

#[test]
fn sa_s7_an_owned_view_is_zeroed_on_a_panic_unwind() {
    view_hook_clear();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let h = HostView::Owned(words(300, 12));
        assert!(!h[0].is_zero());
        panic!("planted unwind");
    }));
    assert!(r.is_err(), "the planted panic must unwind");
    assert_eq!(view_hook(), Some(true), "SA_FAIL s7: the owned view was not zeroed on the unwind path");
}

#[test]
fn sa_s7_a_view_over_a_host_mirror_makes_no_copy_and_zeroes_nothing() {
    for n in [1usize, 64, 5000] {
        let mirror = words(n, 13);
        let want = mirror.clone();
        view_hook_clear();
        {
            let h = HostView::Borrowed(&mirror);
            assert_eq!(h.as_ptr(), mirror.as_ptr(), "SA_FAIL s7: the borrowed view copied");
            assert!(*h == want[..]);
        }
        assert!(mirror == want, "SA_FAIL s7: a view over a mirror zeroed the mirror (n {n})");
        assert!(mirror.iter().all(|x| !x.is_zero()), "SA_FAIL s7: the mirror lost its words");
        assert_eq!(view_hook(), None, "SA_FAIL s7: the borrowed view ran an owned scrub");
    }
}

#[test]
fn sa_s7_the_pipeline_view_of_a_mirror_keeps_the_mirror() {
    let _g = ProfileOverride::on(Profile::PrivateWeights);
    let mut p = GpuPipeline::new();
    let w = words(256, 14);
    let d = p.adopt_resident_base(w.clone());
    {
        let h = HostView::Borrowed(d.host_view());
        assert!(*h == w[..]);
    }
    assert!(d.host_view() == &w[..], "SA_FAIL s7: the mirror changed after a borrowed view");
}

// S9: the download conversion under a hiding profile leaves no raw array.

#[test]
fn sa_s9_the_hiding_conversion_is_in_place_or_scrubbed_at_every_size() {
    let sizes = [0usize, 1, 2, 7, 4096, 65_535, 65_536, 65_537, 131_072 + 9, (1 << 20) + 3];
    for n in sizes {
        for par_from in [0usize, 1 << 16, usize::MAX] {
            let u = raw(n);
            let want = as_field(&u);
            let ptr = u.as_ptr() as usize;
            let before = scrubs_seen();
            let out = d2h_convert(u, true, par_from);
            assert!(out == want, "SA_FAIL s9: values changed (n {n}, par_from {par_from})");
            if n == 0 {
                continue;
            }
            let in_place = out.as_ptr() as usize == ptr;
            let scrubbed = counter_on() && scrubs_seen() > before;
            assert!(in_place || scrubbed, "SA_FAIL s9: a raw array was freed with data (n {n}, par_from {par_from})");
        }
    }
}

#[test]
fn sa_s9_the_open_conversion_keeps_values_and_the_parallel_form() {
    let sizes = [0usize, 1, 7, 4096, 65_535, 65_536, 65_537, (1 << 20) + 3];
    for n in sizes {
        let want = as_field(&raw(n));
        for par_from in [0usize, 1 << 16, usize::MAX] {
            let got = d2h_convert(raw(n), false, par_from);
            assert!(got == want, "SA_FAIL s9: open conversion values (n {n}, par_from {par_from})");
        }
        assert!(crate::backend::conv_from_u64_at(raw(n), 0) == want, "SA_FAIL s9: parallel open form (n {n})");
    }
}

// S10: the download cache under each profile.

fn cache_with_open_entries(ids: &[u64]) -> DlCache {
    let mut c = DlCache::default();
    for &id in ids {
        c.put(id, &words(50 + id as usize, id), false, false);
    }
    c
}

#[test]
fn sa_s10_open_profile_stores_and_serves() {
    let mut c = DlCache::default();
    let w = words(80, 21);
    c.put(1, &w, false, false);
    assert_eq!(c.len(), 1, "SA_FAIL s10: control: the open cache must store");
    assert_eq!(c.counts().1, 1, "SA_FAIL s10: control: one insert");
    let got = c.get(1, false).expect("SA_FAIL s10: control: the open cache must serve");
    assert!(got == w);
    assert_eq!(c.counts().0, 1, "SA_FAIL s10: control: one hit");
    assert!(c.get(2, false).is_none(), "an unknown id is a miss");
}

#[test]
fn sa_s10_hiding_stores_nothing_and_serves_nothing() {
    let w = words(80, 22);
    let mut c = DlCache::default();
    c.put(1, &w, true, false);
    assert_eq!(c.len(), 0, "SA_FAIL s10: a hiding put stored an entry");
    assert!(c.get(1, true).is_none(), "SA_FAIL s10: a hiding get served");
    let mut d = DlCache::default();
    d.put(5, &w, false, false);
    assert_eq!(d.len(), 1);
    assert!(d.get(5, true).is_none(), "SA_FAIL s10: an entry stored before was served to a hiding read");
    assert_eq!(d.counts().0, 0, "SA_FAIL s10: a hiding read counted as a hit");
}

#[test]
fn sa_s10_a_secret_buffer_is_never_stored_under_any_profile() {
    let w = words(80, 23);
    for hiding in [false, true] {
        let mut c = DlCache::default();
        c.put(9, &w, hiding, true);
        assert_eq!(c.len(), 0, "SA_FAIL s10: a secret buffer was stored (hiding {hiding})");
        assert!(c.get(9, false).is_none(), "SA_FAIL s10: a secret buffer was served (hiding {hiding})");
        assert_eq!(c.counts().1, 0, "SA_FAIL s10: a secret put counted as an insert");
    }
}

#[test]
fn sa_s10_every_entry_is_zeroed_when_the_cache_drops() {
    for ids in [vec![1u64], vec![1, 2, 3, 4]] {
        let c = cache_with_open_entries(&ids);
        assert_eq!(c.len(), ids.len());
        DL_CACHE_DROP_READBACK.with(|h| *h.borrow_mut() = None);
        drop(c);
        let seen = DL_CACHE_DROP_READBACK.with(|h| h.borrow().clone());
        let seen = seen.expect("SA_FAIL s10: the drop did not read the entries back");
        assert_eq!(seen.len(), ids.len(), "SA_FAIL s10: entries read back");
        assert!(seen.iter().all(|&z| z), "SA_FAIL s10: an entry was not zeroed before its free");
    }
}

#[test]
fn sa_s10_a_replaced_entry_is_zeroed_before_its_free() {
    let mut c = DlCache::default();
    c.put(3, &words(500, 24), false, false);
    let before = scrubs_seen();
    c.put(3, &words(500, 25), false, false);
    assert_eq!(c.len(), 1);
    if counter_on() {
        assert!(scrubs_seen() > before, "SA_FAIL s10: the replaced entry was freed without a scrub");
    } else {
        println!("SA_NOTE s10: replace scrub is read in the debug form only");
    }
    assert!(c.get(3, false).expect("served") == words(500, 25), "the new entry is served");
}

// S11: hiding is a property of the pipeline, set at its making.

#[test]
fn sa_s11_a_hiding_profile_sets_it_and_a_caller_cannot_clear_it() {
    for pr in PRIVATE {
        let _g = ProfileOverride::on(pr);
        let mut p = GpuPipeline::new();
        assert!(p.is_hiding(), "SA_FAIL s11: not hiding under {}", pr.name());
        p.set_hiding(false);
        assert!(p.is_hiding(), "SA_FAIL s11: a caller cleared hiding under {}", pr.name());
        p.set_hiding(true);
        assert!(p.is_hiding());
    }
}

#[test]
fn sa_s11_the_open_profile_is_not_hiding_and_a_caller_can_set_it() {
    let _g = ProfileOverride::on(Profile::Open);
    let mut p = GpuPipeline::new();
    assert!(!p.is_hiding(), "SA_FAIL s11: control: open is not hiding");
    p.set_hiding(true);
    assert!(p.is_hiding(), "SA_FAIL s11: a caller could not set hiding on");
}

#[test]
fn sa_s11_hiding_stays_with_the_pipeline_after_the_profile_scope_ends() {
    let p = {
        let _g = ProfileOverride::on(Profile::PrivatePrompt);
        GpuPipeline::new()
    };
    assert!(p.is_hiding(), "SA_FAIL s11: hiding is a property of the pipeline object");
}

// S12: a host result adopted under hiding is moved, not copied.

#[test]
fn sa_s12_the_adopt_under_hiding_moves_the_host_buffer() {
    for pr in PRIVATE {
        let _g = ProfileOverride::on(pr);
        let mut p = GpuPipeline::new();
        for n in [1usize, 1000, 70_000] {
            let out = words(n, 31);
            let (ptr, want) = (out.as_ptr(), out.clone());
            let d = p.adopt_resident_base(out);
            assert_eq!(d.host_view().as_ptr(), ptr, "SA_FAIL s12: the adopt copied the buffer ({} n {n})", pr.name());
            assert!(d.host_view() == &want[..], "SA_FAIL s12: values");
        }
    }
}

#[test]
fn sa_s12_the_open_adopt_keeps_the_values() {
    let _g = ProfileOverride::on(Profile::Open);
    let mut p = GpuPipeline::new();
    let out = words(1000, 32);
    let want = out.clone();
    let d = p.adopt_resident_base(out);
    assert!(d.host_view() == &want[..]);
}

// S5, S6: a flag set under a private profile refuses (child process).

const CHILD_MODE: &str = "PF1SA_MODE";

fn child_name() -> String {
    format!("{}::sa_child_probe", module_path!().split_once("::").expect("crate prefix").1)
}

fn run_child(mode: &str, env: &[(&str, &str)], unset: &[&str]) -> (String, String) {
    let mut c = Command::new(std::env::current_exe().expect("exe"));
    c.args(["--exact", &child_name(), "--nocapture", "--test-threads=1"]).env(CHILD_MODE, mode);
    for k in ["ZKML_PRIVACY_PROFILE", "ZKML_1TO1_GATE", "ZKML_FWD5_MARGINS", "ZKML_HIDE"] {
        c.env_remove(k);
    }
    for k in unset {
        c.env_remove(k);
    }
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("child spawn");
    let (so, se) = (String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string());
    assert!(out.status.success(), "SA_FAIL child {mode} failed:\n{so}\n{se}");
    assert!(so.contains("1 passed"), "SA_FAIL child {mode} must run exactly 1 test:\n{so}");
    (so, se)
}

/// The probe lines of a child: `PF1SA <what> <result> <text>`.
fn probe_lines(so: &str) -> Vec<String> {
    so.lines().filter_map(|l| l.find("PF1SA ").map(|i| l[i + 6..].to_string())).collect()
}

fn read_gate() -> String {
    match std::panic::catch_unwind(crate::gpu1to1::flags::gate_mode) {
        Ok(b) => format!("gate value {b}"),
        Err(e) => {
            let t = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
            format!("gate refused {}", t.unwrap_or_default())
        }
    }
}

/// A no-op unless a parent set the mode; the parent reads what it prints.
#[test]
fn sa_child_probe() {
    let Ok(mode) = std::env::var(CHILD_MODE) else { return };
    match mode.as_str() {
        "gate" => println!("PF1SA {}", read_gate()),
        "dl_open" | "dl_hiding" | "dl_none" => {
            let pr = if mode == "dl_open" { Profile::Open } else { Profile::PrivateWeights };
            let _g = ProfileOverride::on(pr);
            let mut p = GpuPipeline::new();
            let w = words(100, 41);
            if mode != "dl_none" {
                let hiding = p.is_hiding();
                p.dl_cache.put(7, &w, hiding, false);
                let got = p.dl_cache.get(7, hiding);
                println!("PF1SA served {}", got.is_some());
            }
            drop(p);
        }
        other => panic!("unknown mode {other}"),
    }
}

#[test]
fn sa_s6_a_set_gate_flag_refuses_by_name_under_each_private_profile() {
    for pr in PRIVATE {
        let (so, _) = run_child("gate", &[("ZKML_1TO1_GATE", "1"), ("ZKML_PRIVACY_PROFILE", pr.name())], &[]);
        let l = probe_lines(&so);
        assert_eq!(l.len(), 1, "SA_FAIL s6: one probe line expected: {l:?}");
        let t = &l[0];
        assert!(t.starts_with("gate refused "), "SA_FAIL s6: not refused under {}: {t}", pr.name());
        assert!(t.contains("ZKML_1TO1_GATE"), "SA_FAIL s6: the text does not name the flag: {t}");
        assert!(t.contains(pr.name()), "SA_FAIL s6: the text does not name the profile: {t}");
        let digits: String = t.replace("ZKML_1TO1_GATE", "").chars().filter(char::is_ascii_digit).collect();
        assert!(digits.is_empty(), "SA_FAIL s6: the text holds a number: {t}");
    }
}

#[test]
fn sa_s6_an_unset_gate_flag_reads_off_and_the_open_profile_keeps_it() {
    for pr in PRIVATE {
        let (so, _) = run_child("gate", &[("ZKML_PRIVACY_PROFILE", pr.name())], &[]);
        assert_eq!(probe_lines(&so), vec!["gate value false".to_string()], "SA_FAIL s6: unset under {}", pr.name());
    }
    let (so, _) = run_child("gate", &[("ZKML_1TO1_GATE", "1")], &[]);
    assert_eq!(probe_lines(&so), vec!["gate value true".to_string()], "SA_FAIL s6: the open profile lost the flag");
    let (so, _) = run_child("gate", &[("ZKML_1TO1_GATE", "1"), ("ZKML_PRIVACY_PROFILE", "open")], &[]);
    assert_eq!(probe_lines(&so), vec!["gate value true".to_string()]);
    let (so, _) = run_child("gate", &[], &[]);
    assert_eq!(probe_lines(&so), vec!["gate value false".to_string()]);
}

// S5, S6: every reader of the 2 flags goes through the refusal (scan).

/// Lines that name `flag` but do not read it through `flag_open_only`.
fn plain_reads(flag: &str, text: &str) -> Vec<usize> {
    let lit = format!("\"{flag}\"");
    let lines: Vec<&str> = text.lines().collect();
    let mut bad = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim();
        if !t.contains(&lit) || t.starts_with("//") {
            continue;
        }
        let code = t.split("//").next().unwrap_or(t);
        let pre = code.split(&lit).next().unwrap_or("");
        let prev = if i > 0 { lines[i - 1].trim() } else { "" };
        let ok = pre.contains("flag_open_only(")
            || pre.contains("flag_open_only_at(")
            || (pre.trim().is_empty() && (prev.ends_with("flag_open_only(") || prev.ends_with("flag_open_only_at(")))
            || (code.trim_end_matches(',') == lit && !prev.ends_with('('));
        if !ok {
            bad.push(i + 1);
        }
    }
    bad
}

fn tree_offences(flag: &str) -> Vec<String> {
    let root = crate::test_census::manifest_dir();
    let me = file!().replace('\\', "/");
    let mut out = Vec::new();
    for dir in ["src", "../verifier/zkml-reduction/src", "examples"] {
        for f in crate::test_census::rust_files(&root.join(dir)) {
            let rel = f.strip_prefix(&root).expect("under root").to_string_lossy().replace('\\', "/");
            if rel == me || rel.ends_with("test_census.rs") || rel.ends_with("privfix1_sa.rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&f) else { continue };
            for n in plain_reads(flag, &text) {
                out.push(format!("{rel}:{n}"));
            }
        }
    }
    out
}

#[test]
fn sa_s5_s6_the_scanner_flags_a_plain_read_and_passes_the_refusal_forms() {
    let f = "ZKML_FWD5_MARGINS";
    for bad in [
        "let m = zkml_reduction::runtime::flag(\"ZKML_FWD5_MARGINS\");",
        "std::env::var(\"ZKML_FWD5_MARGINS\").is_ok()",
        "let m = flag(\"ZKML_FWD5_MARGINS\") || x;",
        "let m = runtime::flag(\n    \"ZKML_FWD5_MARGINS\",\n);",
    ] {
        assert_eq!(plain_reads(f, bad).len(), 1, "SA_FAIL scan: a plain read must be flagged: {bad}");
    }
    for good in [
        "crate::v4_route::flag_open_only(\"ZKML_FWD5_MARGINS\")",
        "    // runtime::flag(\"ZKML_FWD5_MARGINS\") in prose",
        "let a = flag_open_only(\n    \"ZKML_FWD5_MARGINS\"\n);",
        "    \"ZKML_FWD5_MARGINS\",",
        "let m = crate::v4_route::flag_open_only( \"ZKML_FWD5_MARGINS\" ); // x",
    ] {
        assert!(plain_reads(f, good).is_empty(), "SA_FAIL scan: control: an accepted form was flagged: {good}");
    }
}

#[test]
fn sa_s5_every_reader_of_the_margins_flag_refuses_under_a_private_profile() {
    let bad = tree_offences("ZKML_FWD5_MARGINS");
    assert!(bad.is_empty(), "SA_FAIL s5: a reader of ZKML_FWD5_MARGINS skips the refusal: {bad:?}");
    let root = crate::test_census::manifest_dir();
    let n: usize = ["src", "../verifier/zkml-reduction/src"]
        .iter()
        .flat_map(|d| crate::test_census::rust_files(&root.join(d)))
        .filter(|f| !f.ends_with("test_census.rs") && !f.ends_with("privfix1_sa.rs"))
        .filter_map(|f| std::fs::read_to_string(f).ok())
        .map(|t| t.matches("flag_open_only(\"ZKML_FWD5_MARGINS\")").count())
        .sum();
    assert!(n >= 2, "SA_FAIL s5: both readers must name the refusal, found {n}");
}

#[test]
fn sa_s6_every_reader_of_the_gate_flag_refuses_under_a_private_profile() {
    let bad = tree_offences("ZKML_1TO1_GATE");
    assert!(bad.is_empty(), "SA_FAIL s6: a reader of ZKML_1TO1_GATE skips the refusal: {bad:?}");
    let root = crate::test_census::manifest_dir();
    let n: usize = ["src", "../verifier/zkml-reduction/src"]
        .iter()
        .flat_map(|d| crate::test_census::rust_files(&root.join(d)))
        .filter(|f| !f.ends_with("test_census.rs") && !f.ends_with("privfix1_sa.rs"))
        .filter_map(|f| std::fs::read_to_string(f).ok())
        .map(|t| t.matches("flag_open_only(\"ZKML_1TO1_GATE\")").count())
        .sum();
    assert!(n >= 1, "SA_FAIL s6: the reader must name the refusal, found {n}");
}

// S10: the public line of the pipeline drop, read in a child process.

fn dl_lines(se: &str) -> Vec<String> {
    se.lines().filter(|l| l.contains("[DL-CACHE]")).map(|l| l[l.find("[DL-CACHE]").unwrap_or(0)..].trim().to_string()).collect()
}

#[test]
fn sa_s10_the_pipeline_drop_prints_one_public_line_when_a_count_is_nonzero() {
    let (so, se) = run_child("dl_open", &[], &[]);
    assert_eq!(probe_lines(&so), vec!["served true".to_string()], "SA_FAIL s10: control: the open cache must serve");
    assert_eq!(
        dl_lines(&se),
        vec!["[DL-CACHE] hits=1 inserts=1 bytes=800 hiding_skips=0".to_string()],
        "SA_FAIL s10: the open line"
    );
    let (so, se) = run_child("dl_hiding", &[], &[]);
    assert_eq!(probe_lines(&so), vec!["served false".to_string()], "SA_FAIL s10: a hiding read was served");
    assert_eq!(
        dl_lines(&se),
        vec!["[DL-CACHE] hits=0 inserts=0 bytes=0 hiding_skips=1".to_string()],
        "SA_FAIL s10: the hiding line"
    );
    let (_, se) = run_child("dl_none", &[], &[]);
    assert!(dl_lines(&se).is_empty(), "SA_FAIL s10: a pipeline with no count printed a line: {:?}", dl_lines(&se));
}

// S8 and the view site: base_view returns the view type in both arms.

#[test]
fn sa_s8_base_view_returns_the_host_view_type_at_every_use_site() {
    let root = crate::test_census::manifest_dir();
    let text = std::fs::read_to_string(root.join("src/skel/full.rs")).expect("full.rs");
    let at = text.find("fn base_view").expect("base_view exists");
    let sig = &text[at..at + text[at..].find('{').expect("body")];
    assert!(sig.contains("HostView"), "SA_FAIL s8: base_view does not return HostView: {sig}");
    let body = &text[at..at + text[at..].find("\n}\n").expect("end of body")];
    assert!(body.contains("HostView::Owned") && body.contains("HostView::Borrowed"), "SA_FAIL s8: both arms");
}
