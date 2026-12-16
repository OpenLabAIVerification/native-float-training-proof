//! **THE BOUNDARY GATES, INSIDE THE BOUNDARY.**
//!
//! These were `zkml-proto/tests/redteam_auditor_gates.rs` and
//! `zkml-proto/src/verifier_boundary.rs`'s `tests` module — i.e. the gates that
//! certify the auditor's trusted computing base lived in the crate the split
//! exists to make UNTRUSTED. `archive:redteam-auditor-crate` §4 (F6) is the general
//! form of that mistake: *the boundary was drawn for the compile graph and never
//! for the test graph.* They are MOVED, not duplicated — a second copy of a gate
//! is the thing that goes stale when the layout changes, and this repo has
//! `fix-one-grep-for-siblings` written down four times over.
//!
//! Everything here runs under `cargo test -p zkml-reduction`, which is the
//! command an auditor who vendors the two crates actually types.

use super::*;

// ---------------------------------------------------------------------------
// THE SUBSTRATE'S OWN GATES — these are what make the rest non-vacuous
// ---------------------------------------------------------------------------

/// **THE CONSERVATION LAW.**
///
/// An independent filesystem walk from the workspace root must find exactly the
/// set of `.rs` files the manifest-derived enumeration finds. This is the gate
/// that makes "move a file between crates" a safe operation: a file that lands
/// somewhere no workspace crate claims turns THIS red, instead of quietly
/// leaving every other scan short by one file.
///
/// The exclusions are named and pinned rather than implicit — that is the whole
/// difference between an exclusion and a blind spot.
#[test]
fn the_scan_substrate_sees_every_source_file_in_the_workspace() {
    let root = workspace_root();

    // Independent walk. Not `rust_files`, deliberately: this must not share the
    // enumeration it is checking.
    let mut found: Vec<PathBuf> = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if p.is_dir() {
                // PINNED EXCLUSIONS, each with a reason:
                //   target/  build output;   vendor/  a patched third-party crate
                //   .git/    not source;     scripts/ loose probe programs that are
                //                            not a Cargo target of any crate
                // Root-only exclusions: archived proof/source evidence is not a
                // Cargo target; the two dot directories are ignored local checkouts;
                // op3-cpu-spike is an independent RISC0 workspace.
                // Do not exclude these names inside src/tests/examples: a source
                // module with one of these names must remain visible.
                let outside_workspace = d == root && matches!(
                    name.as_str(), "docs" | ".adamw-work" | ".op3-work" | "op3-cpu-spike"
                );
                if outside_workspace || matches!(name.as_str(), "target" | "vendor" | ".git" | "scripts") {
                    continue;
                }
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                found.push(p);
            }
        }
    }
    found.sort();

    let mut claimed: Vec<PathBuf> =
        workspace_crates().iter().flat_map(|c| c.rust_files()).collect();
    claimed.sort();
    claimed.dedup();

    assert!(
        found.len() > 100,
        "the independent walk found only {} .rs files; it is not walking the tree",
        found.len()
    );

    let unclaimed: Vec<&PathBuf> = found.iter().filter(|f| !claimed.contains(f)).collect();
    assert!(
        unclaimed.is_empty(),
        "these source files are in the workspace tree but belong to NO crate the workspace \
         manifest enumerates, so no manifest-derived scan can see them:\n{unclaimed:#?}\n\n\
         This is the failure the substrate exists to make loud. Either the file belongs to a \
         crate (put it under that crate's src/tests/examples/benches), or it is not source \
         (add a PINNED exclusion above, with a reason).",
    );
    // Verify that the enumeration reaches nested files, including the
    // independent training verifier binaries under `src/bin/`.
    let deep_beats_flat = workspace_crates().iter().any(|c| {
        let flat = std::fs::read_dir(c.src())
            .map(|rd| {
                rd.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "rs")).count()
            })
            .unwrap_or(0);
        rust_files(&c.src()).len() > flat
    });
    assert!(
        deep_beats_flat,
        "no crate's recursive file list is longer than its flat `read_dir`, so the recursion \
         in `rust_files` is untested and this substrate proves nothing about the \
         subdirectory case"
    );

    assert_eq!(
        found.len(),
        claimed.len(),
        "the manifest-derived enumeration claims {} files and the independent walk found {}",
        claimed.len(),
        found.len()
    );
}

/// **THE TCB SET IS DERIVED FROM THE DEPENDENCY GRAPH, NOT FROM A PAIR OF
/// DIRECTORY NAMES.**
///
/// Two independent statements:
///
/// 1. every workspace crate that is not the prover is prover-FREE — i.e. the
///    graph-derived [`tcb_crates`] equals the pure enumeration
///    [`non_prover_crates`]. The executed F1 bypass (a
///    `[target."cfg(unix)".dev-dependencies]` on the prover, which Cargo permits
///    because a dev-dependency cycle is not a cycle) breaks this equality
///    without touching any allowlist;
/// 2. the crate that hosts the compiled training stream verifier is in that set.
///    This follows the binary declaration when it moves between crates.
#[test]
fn the_tcb_set_is_derived_and_not_a_hardcoded_pair() {
    let all = workspace_crates();
    let prover = prover_crate();
    let non_prover = non_prover_crates();
    let tcb = tcb_crates();

    assert!(
        all.len() >= 3,
        "the workspace manifest enumerated {} crates ({:?}); the split is three crates deep",
        all.len(),
        all.iter().map(|c| &c.name).collect::<Vec<_>>()
    );
    assert!(
        !non_prover.is_empty(),
        "every workspace crate resolved to the prover; the manifest parse is broken"
    );

    let missing: Vec<&String> = non_prover
        .iter()
        .filter(|c| !tcb.iter().any(|t| t.name == c.name))
        .map(|c| &c.name)
        .collect();
    assert!(
        missing.is_empty(),
        "crate(s) {missing:?} are on the auditor's side of the split but can REACH `{}` \
         through a dependency edge. A dev-dependency counts, and counts most: Cargo permits a \
         dev-dependency cycle, so it compiles and puts the entire prover inside the crate an \
         auditor is asked to read. Executed on 23b153e via \
         `[target.\"cfg(unix)\".dev-dependencies]`, with the allowlist gate green.",
        prover.name
    );

    let bin = "compiled_complete_stream_verify";
    let bin_host: Vec<&CrateInfo> = all.iter().filter(|c| c.declares_bin(bin)).collect();
    assert_eq!(
        bin_host.len(),
        1,
        "exactly one workspace crate must declare `{bin}`; found {:?}",
        bin_host.iter().map(|c| &c.name).collect::<Vec<_>>()
    );
    assert!(
        tcb.iter().any(|c| c.name == bin_host[0].name),
        "`{}` hosts `{bin}` and is not in the derived TCB",
        bin_host[0].name
    );
}

/// The manifest parser, replayed against the exact bypasses that got through its
/// prefix-matching predecessor. If any of these regress, both dependency gates
/// below have gone back to being the gates they replaced.
#[test]
fn the_manifest_parser_sees_every_section_form() {
    const REAL: &str = "[package]\nname = \"zkml-verifier\"\n\n[dependencies]\n";
    assert!(declared_dependencies(REAL).is_empty(), "the honest manifest must be clean");

    // (a) THE EXECUTED F2 BYPASS — a platform-gated dependency. A live, linked
    //     `sha2` entered the "DELIBERATELY EMPTY" crate with the gate green.
    let bypass = format!("{REAL}\n[target.\"cfg(unix)\".dependencies]\nsha2 = \"0.11.0\"\n");
    assert_eq!(
        declared_dependencies(&bypass),
        vec![("dependencies".to_string(), "sha2".to_string())]
    );

    // (b) THE EXECUTED F1 BYPASS — the dev form, which is not a Cargo cycle and
    //     so is the one that can name the prover.
    let prover = prover_crate().name;
    let dev = format!(
        "{REAL}\n[target.\"cfg(unix)\".dev-dependencies]\n{prover} = {{ path = \"..\" }}\n"
    );
    assert_eq!(declared_dependencies(&dev), vec![("dev-dependencies".to_string(), prover.clone())]);

    // (c) the sub-table form, where the crate is named in the HEADER and there is
    //     no `key = value` line carrying it at all.
    let sub = format!("{REAL}\n[dependencies.{prover}]\npath = \"..\"\n");
    assert_eq!(declared_dependencies(&sub), vec![("dependencies".to_string(), prover)]);

    // (d) a non-dependency section must not be mistaken for one.
    let feat = format!("{REAL}\n[features]\ntest-support = []\n");
    assert!(declared_dependencies(&feat).is_empty());
}

/// [`scan_crate_sources`]'s floor is the whole mechanism, so it is tested
/// against the two ways a scan goes vacuous.
#[test]
#[should_panic(expected = "did NOT flag its own positive control")]
fn a_scan_whose_predicate_matches_nothing_panics_rather_than_passing() {
    scan_crate_sources(
        "probe",
        &non_prover_crates(),
        Half::Whole,
        Controls { must_flag: &["a line that should be flagged"], must_pass: &[] },
        &|_, _| false,
    );
}

#[test]
#[should_panic(expected = "contributed ZERO source files")]
fn a_scan_over_a_crate_with_no_sources_panics_rather_than_passing() {
    let mut crates = non_prover_crates();
    crates.push(CrateInfo {
        name: "a-crate-whose-sources-moved-away".to_string(),
        dir: workspace_root().join("no-such-directory"),
        manifest: String::new(),
    });
    scan_crate_sources(
        "probe",
        &crates,
        Half::Whole,
        Controls { must_flag: &["xyzzy"], must_pass: &[] },
        &|_, l| l.contains("xyzzy"),
    );
}

/// **THE CLASS-CLOSER: a `Half::Production` scan must be able to SEE every
/// production item in the workspace.**
///
/// # The defect
///
/// [`production_half`] used to be "everything before the first `#[cfg(test)]`".
/// Anything at all that put that literal near the top of a file — a test-only
/// `use` in the import block, a test-only helper `fn`, a `#[cfg(test)]` gating a
/// statement inside a function body, or the string appearing in a DOC COMMENT —
/// collapsed the scanned region to the header, and every source-text gate over
/// that file passed on an empty subject. `1c02767` fixed three files by hand and
/// claimed a tree-wide check it had not run; the census on 2026-08-21 found
/// **29 files of 197** hiding at least one column-0 production item, this
/// module's own `tcb_scan.rs` among them (ten items, including `production_half`
/// itself).
///
/// # Why this gate and not the alternatives
///
/// A one-off repair of the offending files leaves the next `use` one commit from
/// re-blinding a gate, which is exactly what `1c02767` demonstrated. A RATIO
/// FLOOR ("no production half may be under N% of its file") cannot tell a blinded
/// file from a legitimately test-heavy one, so it needs a per-file allowlist —
/// i.e. a second list to keep honest. A per-file LENGTH PIN churns on every
/// ordinary edit and gets re-baselined rather than read.
///
/// This gate names the actual property instead: for every workspace source file,
/// every line that begins an item at column 0 and is not `#[cfg(test)]`-gated
/// must appear, at its own line number, in what a production scan reads. It has
/// no allowlist, nothing to re-baseline, and it goes red for any shape
/// [`production_half`] fails to parse — including shapes nobody has written yet.
#[test]
fn every_production_item_is_visible_to_the_production_half() {
    let attr = ["#[cfg", "(test)]"].concat(); // split so this file is not its own subject
    let mut blind: Vec<String> = Vec::new();
    let mut items = 0usize;
    let mut files = 0usize;
    for c in workspace_crates() {
        for f in c.rust_files() {
            files += 1;
            let src = std::fs::read_to_string(&f).expect("utf8 source");
            // A whole-file test module (`#![cfg(test)]` first) has no production
            // items to be visible; its tests are gated by the `mod` declaration in
            // the parent. `production_half` blanks it entirely — pinned below.
            if is_test_only_file(&src) {
                continue;
            }
            let source: Vec<&str> = src.split('\n').collect();
            let production = production_half(&src);
            let scanned: Vec<&str> = production.split('\n').collect();
            assert_eq!(
                scanned.len(),
                source.len(),
                "{}: production_half changed the line count, so every hit's line number is a \
                 lie",
                f.display()
            );
            for (i, line) in source.iter().enumerate() {
                // A top-level item starts at column 0 with a letter. Rustfmt
                // indents every continuation, so this needs no list of item
                // keywords and cannot go stale when a new one is used.
                if !line.starts_with(|ch: char| ch.is_ascii_alphabetic()) {
                    continue;
                }
                // Walk back over the item's attributes and doc comments: a
                // `#[cfg(test)]` among them means the item is test-only and
                // SHOULD be invisible.
                let gated = source[..i]
                    .iter()
                    .rev()
                    .take_while(|l| {
                        let t = l.trim_start();
                        t.starts_with("#[") || t.starts_with("//")
                    })
                    .any(|l| l.trim_start().starts_with(&attr));
                if gated {
                    continue;
                }
                items += 1;
                if scanned[i] != *line {
                    blind.push(format!("  {}:{}: {}", f.display(), i + 1, line.trim()));
                }
            }
        }
    }
    // Non-vacuity: the same floor discipline `scan_crate_sources` imposes on its
    // callers. A parse that returned nothing would otherwise pass silently.
    assert!(
        files >= 150 && items >= 3000,
        "this gate stopped seeing the tree: {files} files, {items} production items"
    );
    assert!(
        blind.is_empty(),
        "{} production item(s) are INVISIBLE to every `Half::Production` scan — the gates over \
         them are vacuous, not passing. `production_half` blanks `{attr}`-gated items; \
         something here is being blanked that is not one. Either the item is test-only and its \
         attribute belongs on it, or `production_half` mis-parsed the file.\n{}",
        blind.len(),
        blind.join("\n")
    );
}

/// The positive control for the gate above: a file whose test module sits in the
/// MIDDLE keeps everything on both sides, and a test-only `use` at file scope no
/// longer costs the file its production region.
#[test]
fn production_half_blanks_test_items_in_place_and_keeps_the_rest() {
    let attr = ["#[cfg", "(test)]"].concat();
    let src = format!(
        "{attr}\nuse crate::only_for_tests::Thing;\n\
         pub fn before() {{}}\n\
         {attr}\nmod tests {{\n    fn t() {{ let s = \"an unbalanced }} in a string\"; }}\n\
         // and a }} in a comment\n}}\n\
         pub fn after() {{}}\n\
         /// a doc line naming {attr} in prose\n\
         pub fn last() {{}}\n"
    );
    let half = production_half(&src);
    assert_eq!(half.split('\n').count(), src.split('\n').count(), "line count must be preserved");
    for want in ["pub fn before()", "pub fn after()", "pub fn last()"] {
        assert!(half.contains(want), "{want} was blanked:\n{half}");
    }
    for gone in ["use crate::only_for_tests::Thing;", "mod tests {", "fn t() {"] {
        assert!(!half.contains(gone), "{gone} survived:\n{half}");
    }
}

/// The whole-file form: a sibling `tests.rs` that opens with `#![cfg(test)]` is
/// blanked entirely (same line count), while the same text WITHOUT the marker —
/// a file someone split off and forgot to tag — is read as production, so that
/// its tests surface as un-gated items in the visibility gate rather than
/// vanishing from every scan. Comments and blank lines before the marker are
/// allowed (a `//!` header), anything else is not.
#[test]
fn production_half_blanks_a_whole_file_test_module_and_only_that() {
    let attr = ["#[cfg", "(test)]"].concat();
    let inner = ["#![cfg", "(test)]"].concat();
    let body = format!(
        "//! header prose that mentions {attr} and {inner} in passing\n\n\
         {inner}\nuse super::*;\n\
         fn helper() -> bool {{ true }}\n\
         #[test]\nfn t() {{ assert!(helper()); }}\n"
    );
    assert!(is_test_only_file(&body));
    let half = production_half(&body);
    assert_eq!(half.split('\n').count(), body.split('\n').count(), "line count must be preserved");
    assert!(half.trim().is_empty(), "a whole-file test module must be fully blanked:\n{half}");

    // Negative control: the marker not in first position is not the marker.
    let untagged = body.replacen(&format!("{inner}\n"), "", 1);
    assert!(!is_test_only_file(&untagged));
    let half = production_half(&untagged);
    assert!(half.contains("fn helper() -> bool"), "untagged test file must read as production");
    let late = format!("pub fn first() {{}}\n{inner}\n");
    assert!(!is_test_only_file(&late), "an inner attribute after an item is not the whole-file marker");
}

/// **THE COMMA-TERMINATED CORPUS** (red team round 17, 2026-08-21). Every legal
/// `#[cfg(test)]` site that ends at a `,` rather than at a `{…}` or a `;`, plus
/// the two shapes that end at their PARENT's closer with no comma at all. Each
/// case asserts BOTH directions: the gated item goes, and the production code
/// after it stays. Before the terminator set grew a comma, every one of these
/// blanked to EOF or ate the next item — see
/// [`a_comma_terminated_cfg_test_item_blanks_the_production_code_after_it`] for
/// the payload version.
#[test]
fn production_half_terminates_comma_terminated_test_items_at_their_comma() {
    let attr = ["#[cfg", "(test)]"].concat();
    for (what, src, gone, kept) in [
        (
            "struct field",
            format!(
                "pub struct S {{\n    pub a: u32,\n    {attr}\n    pub probe: Vec<u32>,\n    \
                 pub b: u32,\n}}\npub fn KEEP() -> u32 {{ let y = {{ 1 }}; y }}\n"
            ),
            "pub probe",
            "KEEP",
        ),
        (
            "fn parameter",
            format!(
                "pub fn f(\n    a: u32,\n    {attr}\n    probe: u32,\n    b: u32,\n) -> u32 {{\n \
                 \x20  a + b\n}}\npub fn KEEP() -> u32 {{ 1 }}\n"
            ),
            "probe: u32",
            "KEEP",
        ),
        (
            "match arm",
            format!(
                "pub fn f(k: u32) -> u32 {{\n    match k {{\n        {attr}\n        0 => 9,\n \
                 \x20       _ => 2,\n    }}\n}}\npub fn KEEP() -> u32 {{ 1 }}\n"
            ),
            "0 => 9",
            "KEEP",
        ),
        (
            "enum variant",
            format!(
                "pub enum E {{\n    A,\n    {attr}\n    Probe,\n    B,\n}}\n\
                 pub fn KEEP() -> u32 {{ 1 }}\n"
            ),
            "Probe",
            "KEEP",
        ),
        (
            // No trailing comma: the item ends at the PARENT's `}`, which the
            // scan must stop BEFORE instead of driving the balance negative.
            "last variant, no trailing comma",
            format!("pub enum E {{\n    A,\n    {attr}\n    Probe\n}}\npub fn KEEP() -> u32 {{ 1 }}\n"),
            "Probe",
            "KEEP",
        ),
        (
            // A generic in the field type: the comma inside `<K, V>` stops the
            // scan EARLY, which under-blanks (loud) rather than over-blanks.
            "generic field type",
            format!(
                "pub struct S {{\n    {attr}\n    pub m: HashMap<K, V>,\n    pub b: u32,\n}}\n\
                 pub fn KEEP() -> u32 {{ 1 }}\n"
            ),
            "pub m",
            "KEEP",
        ),
    ] {
        let half = production_half(&src);
        assert_eq!(
            half.split('\n').count(),
            src.split('\n').count(),
            "{what}: line count must be preserved"
        );
        assert!(!half.contains(&gone), "{what}: the gated item survived:\n{half}");
        assert!(half.contains(kept), "{what}: production code after it was BLANKED:\n{half}");
    }
}

// ---------------------------------------------------------------------------
// THE DEPENDENCY TABLES
// ---------------------------------------------------------------------------

/// Every crate the auditor is asked to trust, ENUMERATED PER CRATE. Unknown
/// crate => panic: a new crate on the auditor's side of the split must arrive
/// with a deliberate decision about what it may link, not with a `cargo add`.
fn allowlist(crate_name: &str) -> &'static [&'static str] {
    match crate_name {
        // DELIBERATELY EMPTY. The boundary crate's zero dependencies are what
        // make "a statement cannot hold a prover handle" a compile error.
        "zkml-verifier" => &[],
        "zkml-reduction" => &[
            // runtime TCB. `ark-poly` joined it when `hash_pcs` moved: the Ligero
            // verifier IS Reed-Solomon.
            "ark-ff", "ark-poly", "rayon", "sha2", "sha3", "zkml-verifier",
            // Public-only coordinator and streaming verifier JSON commands/ACKs.
            "serde_json",
            // dev-only (legacy BN254 golden vectors); not linked into a verifier build
            "ark-bn254", "ark-std",
        ],
        other => panic!(
            "`{other}` is on the auditor's side of the split and has no declared dependency \
             allowlist. Every entry in one is a line of the AUDITOR'S trusted computing base, \
             so a new TCB crate arrives with that decision taken out loud."
        ),
    }
}

/// **THE ENFORCEMENT GATE, over EVERY dependency section of EVERY auditor-side
/// crate.** Supersedes `boundary_crate_has_no_dependencies` (F2) and
/// `the_reduction_crate_cannot_reach_the_prover` (F1), both of which decided
/// whether a TOML section was a dependency section by its PREFIX and therefore
/// could not see `[target."cfg(...)".dependencies]`.
#[test]
fn every_auditor_side_manifest_is_an_allowlist_in_every_section() {
    let prover = prover_crate().name;
    let mut total = 0usize;
    for c in non_prover_crates() {
        let allowed = allowlist(&c.name);
        let deps = c.dependencies();
        total += deps.len();
        for (section, name) in &deps {
            assert!(
                !name.contains(&prover),
                "`{}` declared `{name}` in [{section}]. The auditor boundary IS the compile \
                 graph, and a DEV-dependency counts most: Cargo permits a dev-dependency \
                 cycle, so this compiles and puts the entire prover inside the crate an \
                 auditor is asked to read.",
                c.name
            );
            assert!(
                allowed.contains(&name.as_str()),
                "`{}` grew `{name}` in [{section}], which is not on its allowlist {allowed:?}. \
                 Every entry is a line of the AUDITOR'S trusted computing base.",
                c.name
            );
        }
        if allowed.is_empty() {
            assert!(
                deps.is_empty(),
                "`{}` is the empty-dependency BOUNDARY crate and declared {deps:?}. A \
                 `[target.\"cfg(...)\"...]` section counts — that is precisely the form the \
                 prefix-matching gate could not see, and a live, linked `sha2` entered this \
                 crate through it with the gate green.",
                c.name
            );
        }
    }
    // Non-vacuity: the parser must be reading something. The floor is the number
    // of entries the allowlists themselves declare, so it tracks the tree instead
    // of being a hand-written integer that goes stale.
    let declared: usize = non_prover_crates().iter().map(|c| allowlist(&c.name).len()).sum();
    assert!(
        total >= declared,
        "the manifest scan found {total} dependency entries across the auditor-side crates but \
         the allowlists name {declared}. A parser that silently matches nothing reads as a \
         clean tree."
    );
}

// ---------------------------------------------------------------------------
// THE SOURCE TEXT
// ---------------------------------------------------------------------------

/// **EVERY EXEMPTION IN THE SUBSTRATE, PINNED BY FILE AND COUNT.**
///
/// [`EXEMPT`] is what lets a gate live inside the crate it polices: a gate's
/// positive control is, by construction, an offending line in a scanned file.
/// The marker is therefore load-bearing, and an unpinned load-bearing bypass is
/// just a bypass. This is the census that keeps it honest — a new exemption is a
/// diff on this list, in a file the reviewer is already reading.
///
/// Keyed by the path RELATIVE TO THE CRATE'S `src/` (or `tests/`), not the bare
/// filename: once every module keeps its tests in a sibling `tests.rs`, a bare
/// `tests.rs` key would pin the sum over dozens of files and say nothing about
/// which one carries the marker.
const EXEMPT_SITES: &[(&str, usize)] = &[
    // The substrate's own definition of the marker.
    ("src/tcb_scan.rs", 1),
    // The gates' synthetic positive/negative controls. Each is a line that MUST
    // look like an offence, or the control proves nothing.
    ("src/tcb_scan/tests.rs", 7),
    // The link-level gate greps the BUILT BINARY for the prover's mangled crate
    // name; it cannot do that without writing the name down.
    ("tests/verifier_binary.rs", 2),
];

#[test]
fn the_scan_exemptions_are_pinned() {
    let mut per_file: Vec<(String, usize)> = Vec::new();
    for c in non_prover_crates() {
        for f in c.rust_files() {
            let n = std::fs::read_to_string(&f)
                .unwrap_or_default()
                .lines()
                .filter(|l| l.contains(EXEMPT))
                .count();
            if n > 0 {
                let rel = f.strip_prefix(&c.dir).unwrap_or(&f).to_string_lossy().replace('\\', "/");
                per_file.push((rel, n));
            }
        }
    }
    per_file.sort();
    let pinned: Vec<(String, usize)> =
        EXEMPT_SITES.iter().map(|(f, n)| (f.to_string(), *n)).collect();
    assert_eq!(
        per_file, pinned,
        "the set of lines EXEMPTED from every scan in this substrate changed. An unpinned \
         exemption marker is a bypass; this list is what makes each one a decision."
    );
}

/// **NO PROVER NAME ANYWHERE IN THE AUDITOR'S CRATES, RECURSIVELY, IN EVERY
/// COMPILED TARGET.**
///
/// Supersedes `the_reduction_crate_names_no_prover_type`, which was
/// non-recursive (F3: `LayerCapture` and a device pipeline declared in
/// `src/probe/mod.rs` left it green) with a `files >= 12` floor against a real
/// count of 38 (so 26 files could leave the scan before the tripwire fired), and
/// which banned five type names but not the prover CRATE (F4: a
/// `<prover>::hash_pcs::LigeroPcs` in `lib.rs` — a file it DID read — left it
/// green, and that is the prover's PCS handle type).
#[test]
fn the_auditor_crates_name_no_prover_symbol() {
    let banned = banned_prover_names();
    let pred = |_: &Path, line: &str| {
        if is_comment(line) {
            return false;
        }
        banned.iter().any(|b| line.contains(b.as_str()))
    };
    // The controls are assembled at runtime for the same reason
    // `banned_prover_names` is: even with the EXEMPT marker available, the ban
    // list itself must not be spellable from a literal in the crate it polices.
    let flag_decl = format!("pub struct {};", banned[3]);
    let flag_path = format!("use {}::hash_pcs::LigeroPcs;", banned[5]);
    let pass_comment = format!("// {} in prose says what may not be here", banned[3]);
    assert_no_offence(
        "the auditor crates name no prover symbol",
        &non_prover_crates(),
        Half::Whole,
        Controls {
            must_flag: &[&flag_decl, &flag_path],
            must_pass: &[&pass_comment, "pub struct EvalClaim;"],
        },
        "the auditor's crate names a prover object. It must be a pure function of (statement, \
         proof) — no prover object, and no prover CRATE, has a representation here.",
        &|p, l| pred(p, l),
    );
}

/// The positive control for the ban has to be assembled the same way the ban is
/// — see [`banned_prover_names`] — or this file becomes its own first offender.
#[test]
fn the_prover_name_ban_flags_a_real_declaration() {
    let banned = banned_prover_names();
    let offender = format!("pub struct {};", banned[3]); // the capture type
    assert!(banned.iter().any(|b| offender.contains(b.as_str())), "the ban must see {offender:?}");
    let innocent = "pub struct EvalClaim;";
    assert!(!banned.iter().any(|b| innocent.contains(b.as_str())));
    assert!(banned.len() >= 7, "the ban list shrank to {}", banned.len());
    // The prover crate's own name, in both spellings, is on the list.
    let p = prover_crate().name;
    assert!(banned.contains(&p), "the prover crate name {p:?} must be banned outright");
    assert!(banned.contains(&p.replace('-', "_")), "…and so must its module spelling");
}

/// **NO SOURCE TEXT ENTERS THE AUDITOR'S CRATES FROM OUTSIDE THEIR OWN ROOT.**
///
/// The manifest gates read `Cargo.toml` and the source gates read the crate's
/// own `src/`. A relative `include!` / `include_str!` is neither. Executed (F5):
/// an `include_str!("../../src/gpu_pipeline.rs")` in the boundary crate compiled
/// and left all six boundary gates green. A `&str` is inert; `include!` of a
/// prover module is the same move with teeth, and it needs no manifest entry
/// either.
#[test]
fn the_auditor_crates_include_no_source_from_outside_their_root() {
    let pred = |_: &Path, line: &str| {
        let l = line.trim_start();
        if l.starts_with("//") {
            return false;
        }
        ["include!", "include_str!", "include_bytes!"].iter().any(|m| {
            l.find(m).is_some_and(|i| l[i + m.len()..].contains(".."))
        })
    };
    assert_no_offence(
        "the auditor crates include no outside source",
        &non_prover_crates(),
        Half::Whole,
        Controls {
            must_flag: &["const S: &str = include_str!(\"../../src/a_prover_module.rs\");"], // TCB-SCAN-EXEMPT
            must_pass: &[
                "const S: &str = include_str!(\"sound_inference.rs\");",
                "// include_str!(\"../..\") in prose is not a reach", // TCB-SCAN-EXEMPT
            ],
        },
        "the auditor's crates pull source text in from OUTSIDE their own root. No manifest \
         entry is required for this and no dependency gate sees it.",
        &pred,
    );
}

/// **NO PRODUCTION PATH IN THE AUDITOR'S CRATES SEEDS FIAT-SHAMIR FROM WIRE
/// DATA.**
///
/// F7: the original gate walked the PROVER's `src/` only, under a `files >= 50`
/// floor that could not fire because the crate it counted did not shrink — while
/// `Transcript::new_from_label` and most of the moved verifiers had crossed into
/// the auditor's crates. Executed: a production `new_from_label` in
/// `zkml-reduction/src/lib.rs` left it green. The property was still TRUE; the
/// gate was no longer the thing establishing it.
///
/// The definition site is exempted BY CONTENT (the file that declares
/// `pub fn new_from_label`), not by file name, so the exemption follows the
/// definition if it moves.
#[test]
fn no_production_path_in_the_auditor_crates_seeds_a_transcript_from_wire_data() {
    let pred = |p: &Path, line: &str| {
        let l = line.trim_start();
        if l.starts_with("//") || !l.contains("new_from_label(") { // TCB-SCAN-EXEMPT
            return false;
        }
        let defines = std::fs::read_to_string(p)
            .map(|s| s.contains("pub fn new_from_label"))
            .unwrap_or(false);
        !(defines && (l.contains("pub fn new_from_label") || l.contains("Self::new_from_label")))
    };
    assert_no_offence(
        "no auditor-side production path seeds a transcript from wire data",
        &non_prover_crates(),
        Half::Production,
        Controls {
            must_flag: &["let mut t = Transcript::new_from_label(&stmt.transcript_label);"], // TCB-SCAN-EXEMPT
            must_pass: &["let mut t = Transcript::new(SOUND_INFERENCE_LABEL);"],
        },
        "a PRODUCTION path in the auditor's own crates seeds a Fiat-Shamir transcript from a \
         NON-'static label, i.e. possibly from decoded wire data. That is the grinding handle \
         `SOUND_INFERENCE_LABEL` exists to close.",
        &pred,
    );
    // The scanned token must still exist, or the predicate matches nothing for
    // the wrong reason.
    assert!(
        non_prover_crates()
            .iter()
            .flat_map(|c| c.rust_files())
            .any(|f| std::fs::read_to_string(&f)
                .map(|s| s.contains("pub fn new_from_label"))
                .unwrap_or(false)),
        "no auditor-side file declares `new_from_label`; this gate is scanning for a token \
         that no longer exists"
    );
}

/// **NO RELEASE-ONLY TEST IN THE AUDITOR'S CRATES.**
///
/// `test_census::no_test_is_release_only` was written because EIGHT soundness
/// tamper gates were found parked behind `#[cfg_attr(debug_assertions, ignore)]`
/// — and it did not walk the auditor's crates for five TCB passes, so the ban was
/// silently unenforced in exactly the code the split calls trusted. It walks them
/// now, and it walks them from the manifest, so the next crate is covered from
/// the moment it is a member.
#[test]
fn no_test_in_the_auditor_crates_is_release_only() {
    let pred = |_: &Path, line: &str| {
        let t = line.trim();
        t.starts_with("#[cfg_attr(debug_assertions") && t.contains("ignore")
    };
    assert_no_offence(
        "no auditor-side test is release-only",
        &non_prover_crates(),
        Half::Whole,
        Controls {
            must_flag: &["    #[cfg_attr(debug_assertions, ignore)]"],
            must_pass: &["    #[ignore = \"needs a real checkpoint\"]"],
        },
        "RELEASE-ONLY TEST(S) FOUND — `#[cfg_attr(debug_assertions, ignore)]` is banned. Use \
         `#[ignore = \"reason\"]` (which every run reports) or shrink the input.",
        &pred,
    );
}

/// **THE AUDITOR'S TCB DECLARES ITS `unsafe` SURFACE.**
///
/// `zkml-verifier` carries `#![forbid(unsafe_code)]` and must keep it.
/// `zkml-reduction` does not, and contains a 39-line hand-rolled lock-free
/// append-only list behind `Registry::get_or_build`. Read for a defect and none
/// found — nodes are leaked so a reader never dereferences freed memory, the
/// `next` write is on a box this thread exclusively owns until the release CAS
/// publishes it, and racing builders are pure functions of the key. Reported as a
/// TCB DISCLOSURE, not a bug: the crate advertised as the auditor's trusted
/// computing base contains `unsafe` the auditor must hand-verify, and nothing
/// stopped more being added. This is the ratchet. The optional binary-side
/// memory observer additionally declares Darwin task_info and calls it for the
/// current task only. Its C structure is repr(C), size/alignment/offset tested,
/// and a returned count/status mismatch fails the observation. Observation
/// errors never grant proof acceptance. These two sites are pinned explicitly;
/// they do not enlarge the unsafe surface of the proof-verification library.
#[test]
fn the_auditor_crates_unsafe_surface_is_pinned() {
    let boundary: Vec<CrateInfo> =
        non_prover_crates().into_iter().filter(|c| allowlist(&c.name).is_empty()).collect();
    assert_eq!(boundary.len(), 1, "exactly one crate declares zero dependencies");
    let lib = std::fs::read_to_string(boundary[0].src().join("lib.rs")).expect("boundary lib.rs");
    assert!(
        lib.contains("#![forbid(unsafe_code)]"),
        "`{}` dropped `#![forbid(unsafe_code)]`. That attribute is the only mechanical part of \
         the crate's 'plain owned data' claim.",
        boundary[0].name
    );

    let pred = |_: &Path, line: &str| {
        let t = line.trim_start();
        if t.starts_with("//") || t.contains("forbid(unsafe_code)") {
            return false;
        }
        t.contains("unsafe ") || t.contains("unsafe{") // TCB-SCAN-EXEMPT
    };
    let mut sites: Vec<String> = scan_crate_sources(
        "the auditor crates' unsafe surface", // TCB-SCAN-EXEMPT
        &non_prover_crates(),
        Half::Whole,
        Controls {
            must_flag: &["let v = unsafe { ptr.as_ref() };"], // TCB-SCAN-EXEMPT
            must_pass: &["let v = safe_read(ptr);", "#![forbid(unsafe_code)]"],
        },
        &pred,
    )
    .into_iter()
    .map(|h| format!("{}:{}", h.file.strip_prefix(workspace_root()).unwrap().display(), h.line))
    .collect();
    sites.sort();
    assert_eq!(
        sites,
        vec![
            "verifier/zkml-reduction/src/bin/support/resource_metrics.rs:47".to_string(),
            "verifier/zkml-reduction/src/bin/support/resource_metrics.rs:59".to_string(),
            "verifier/zkml-reduction/src/registry.rs:47".to_string(),
            "verifier/zkml-reduction/src/registry.rs:58".to_string(),
        ],
        "the auditor's `unsafe` surface CHANGED: {sites:#?}. The reviewed surface is two \
         lock-free cache sites and two optional Darwin own-task memory-observer sites. \
         Growing it requires an explicit safety review and an edit of this list."
    );
}

/// **THE RATCHET ON F6.** The auditor's crates must not get LESS
/// self-certifying. Counted from the derived crate set, so promoting a gate INTO
/// the TCB registers as the improvement it is and moving one out registers as the
/// regression it is.
///
/// Measured on this commit by running the tree, not by adding a delta to the
/// old number: 189 (`zkml-verifier` 27 + `zkml-reduction` 162), up from the 139
/// the red-team pass recorded. The rise is the F6 repair — nine boundary gates
/// promoted in from `zkml-proto/tests`, three soundness gates that used to need
/// the prover to build their fixture, and the substrate's own gates.
#[test]
fn the_auditor_crates_carry_their_own_gates() {
    let mut per_crate: Vec<(String, usize)> = Vec::new();
    for c in non_prover_crates() {
        let n: usize = c
            .rust_files()
            .iter()
            .map(|f| std::fs::read_to_string(f).unwrap_or_default().matches("#[test]").count())
            .sum();
        per_crate.push((c.name.clone(), n));
    }
    let total: usize = per_crate.iter().map(|(_, n)| n).sum();
    assert!(
        total >= 189,
        "the auditor crates' own gates fell to {total} ({per_crate:?}). A gate moved OUT of the \
         TCB makes the TCB less self-certifying, which archive:redteam-auditor-crate §4 says is \
         already too far: three mutants deleting the Ligero query-count check, the RS \
         codeword-consistency check and the base scale binding all survived \
         `cargo test -p zkml-reduction -p zkml-verifier` when it carried 148."
    );
}

/// **THE TCB HAD NO TEST CENSUS AT ALL — a gap this pass found, not one it was
/// sent for.**
///
/// `zkml_proto::test_census` reconciles *declared* `#[test]` lines against what
/// libtest actually LISTS, so a test you can read but cannot run is a red test.
/// It walks the prover's `src/` — correctly, since it can only interrogate its
/// own binary — and the auditor's crates therefore had no equivalent. They needed
/// one more than the prover does: `field_bound!` MOVED here with the split, so
/// this crate is where the four-tests-per-invocation macro expansion now happens,
/// and 16 of the tests in this binary are emitted by a macro that no textual
/// count sees.
///
/// The arithmetic, measured on this commit:
///
/// ```text
///   declared `#[test]` lines under zkml-reduction/src   159
///   minus the four inside `field_bound!`'s own body      -4   (counted textually, never run)
///   plus 4 invocations x 4 emitted tests                +16
///   => 171, and libtest lists 171
/// ```
///
/// Nothing is pinned: both sides are measured at run time, so this cannot go
/// stale, and a `#[cfg(feature = ...)]` test appearing in the TCB — a test the
/// auditor can read and cannot run — turns it red with the numbers in the
/// message.
#[test]
fn the_auditor_crates_declared_and_executed_test_counts_reconcile() {
    let me = env!("CARGO_PKG_NAME");
    let this = non_prover_crates()
        .into_iter()
        .find(|c| c.name == me)
        .expect("this crate must be on the auditor's side of the split");

    // src/bin is compiled into independent test executables, not this libtest.
    // Its tests remain covered by source/TCB scans and the targeted binary runs.
    let library_files: Vec<_> = rust_files(&this.src()).into_iter()
        .filter(|f| !f.starts_with(this.src().join("bin"))).collect();
    let declared: usize = library_files
        .iter()
        .map(|f| {
            std::fs::read_to_string(f)
                .unwrap_or_default()
                .lines()
                .filter(|l| l.trim() == "#[test]")
                .count()
        })
        .sum();

    // `field_bound!` emits four `#[test]`s per INVOCATION, and its own body
    // carries those four textually. Both corrections are computed, not pinned.
    let mut in_definition = 0usize;
    let mut invocations = 0usize;
    for f in &library_files {
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        // The macro's OWN body, by brace matching from `macro_rules!` — not the
        // whole file, which also holds the module's ordinary tests.
        if let Some(i) = text.find("macro_rules! field_bound") {
            let body = &text[i..];
            let (mut depth, mut end) = (0i32, body.len());
            for (k, c) in body.char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = k;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            in_definition += body[..end].lines().filter(|l| l.trim() == "#[test]").count();
        }
        for l in text.lines() {
            let t = l.trim();
            if t.ends_with("field_bound! {") && !t.starts_with("//") {
                invocations += 1;
            }
        }
    }
    assert!(declared > 100, "the declared-test scan found only {declared}; it is not reading");
    assert!(invocations > 0, "no `field_bound!` invocation found; the macro-delta term is vacuous");
    assert_eq!(in_definition, 4, "`field_bound!`'s body no longer carries four `#[test]` lines");

    let expected = declared - in_definition + invocations * 4;
    let listed = listed_test_count().expect(
        "could not re-invoke this test binary with --list, so the census could not run. This \
         gate must not pass vacuously; fix the environment or delete the gate deliberately.",
    );
    assert_eq!(
        expected, listed,
        "THE AUDITOR'S TEST CENSUS DIVERGED.\n  declared `#[test]` lines under {}/src : {declared}\n  \
         inside `field_bound!`'s own body           : -{in_definition}\n  \
         {invocations} macro invocations x 4 emitted    : +{}\n  \
         => expected                                : {expected}\n  libtest actually lists \
         : {listed}\n\nA test an auditor can READ in the TCB and cannot RUN is not a gate.",
        this.name,
        invocations * 4
    );
}

/// Ask the running test binary how many tests it has. This is the half a
/// hand-maintained census cannot fake.
fn listed_test_count() -> Option<usize> {
    let exe = std::env::current_exe().ok()?;
    let out = std::process::Command::new(exe).args(["--list", "--format", "terse"]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines().rev() {
        if let Some(n) = line.strip_suffix(" benchmarks").and_then(|l| l.split(", ").next()) {
            if let Some(n) = n.strip_suffix(" tests").or_else(|| n.strip_suffix(" test")) {
                return n.trim().parse().ok();
            }
        }
    }
    let n = text.lines().filter(|l| l.ends_with(": test")).count();
    (n > 0).then_some(n)
}

// ===========================================================================
// RED TEAM ROUND 17 (2026-08-21) — EXPOSURES against the `production_half`
// rewrite. The class asked for is OVER-blanking: a parser that hides
// production code is silent, one that under-blanks is loud.
// ===========================================================================

/// **EXPOSURE 3 — `production_half` OVER-BLANKS on any `#[cfg(test)]` item that
/// is terminated by a COMMA.**
///
/// The item scanner terminates on exactly two things: a brace-balanced `{…}`
/// (`opened && depth == 0`) or a `;` at `depth == 0 && !opened`. An enum
/// VARIANT, a struct FIELD, a match ARM and a function PARAMETER are all
/// legal `#[cfg(test)]` sites and none of them is either — they end at a `,`
/// inside their parent's braces. So the scan walks straight through the
/// parent's closing `}`, `depth` goes NEGATIVE, and from there neither
/// terminator can ever fire again: `;` needs `depth == 0 && !opened` and
/// `opened` is latched true by the first `{` it meets, while `opened &&
/// depth == 0` needs the *second* level of a nested block. The scan therefore
/// runs to EOF or to the first doubly-nested brace close, and every line it
/// crosses is blanked.
///
/// Why the batch's own class-closer
/// ([`every_production_item_is_visible_to_the_production_half`]) cannot express
/// it: (a) no such construct exists in the tree today, so the gate is green;
/// and (b) the gate only checks lines that start at COLUMN 0 with a letter, so
/// even when the shape arrives, an over-blank confined to an `impl` block's
/// INDENTED methods is invisible to it. The case below is exactly that shape.
#[test]
fn a_comma_terminated_cfg_test_item_blanks_the_production_code_after_it() {
    let attr = ["#[cfg", "(test)]"].concat();
    // An `impl` whose first method has a `#[cfg(test)]` match arm. Everything
    // after it is ordinary production code, and NOTHING here starts at column
    // 0 with a letter except the `impl`, which is BEFORE the attribute.
    let src = format!(
        "impl Thing {{\n\
         \x20   pub fn pick(&self) -> u32 {{\n\
         \x20       match self.k {{\n\
         \x20           {attr}\n\
         \x20           0 => 1,\n\
         \x20           _ => 2,\n\
         \x20       }}\n\
         \x20   }}\n\
         \n\
         \x20   pub fn PRODUCTION_ONE(&self) -> u32 {{\n\
         \x20       let y = {{ 3 }};\n\
         \x20       y\n\
         \x20   }}\n\
         \n\
         \x20   pub fn PRODUCTION_TWO(&self) -> u32 {{\n\
         \x20       4\n\
         \x20   }}\n\
         }}\n"
    );
    let out = production_half(&src);
    assert_eq!(out.split('\n').count(), src.split('\n').count(), "line count preserved");

    // The attribute's own item SHOULD go. Everything below it should not.
    let hidden: Vec<&str> = ["PRODUCTION_ONE", "PRODUCTION_TWO"]
        .into_iter()
        .filter(|needle| !out.contains(needle))
        .collect();
    assert!(
        hidden.is_empty(),
        "production_half BLANKED production code it was never asked to touch: {hidden:?}\n\
         --- what a `Half::Production` scan actually reads ---\n{out}\n\
         The `{attr}` gates ONE match arm; the scanner has no comma terminator, so it \
         walks past the match's `}}`, past the method's `}}`, drives `depth` negative and \
         cannot recover. A source-text gate over this file is now vacuous over both \
         methods, and the batch's own class-closer cannot see it because neither line \
         starts at column 0."
    );
}

/// The same defect at file scope, where it is at least LOUD — kept as the
/// contrast that shows the class is about the terminator set and not about
/// `impl` blocks. A `#[cfg(test)]` enum variant eats the column-0 item below
/// it, which the class-closer *would* catch; the case above is the silent twin.
#[test]
fn a_cfg_test_enum_variant_eats_the_next_top_level_item() {
    let attr = ["#[cfg", "(test)]"].concat();
    let src = format!(
        "pub enum Half {{\n\
         \x20   Whole,\n\
         \x20   {attr}\n\
         \x20   Probe,\n\
         \x20   Production,\n\
         }}\n\
         \n\
         pub fn PRODUCTION_ITEM() -> u32 {{\n\
         \x20   let y = {{ 1 }};\n\
         \x20   y\n\
         }}\n"
    );
    let out = production_half(&src);
    assert!(
        out.contains("PRODUCTION_ITEM"),
        "a `{attr}` enum VARIANT blanked the top-level item after it:\n{out}"
    );
}

/// **EXPOSURE 4 — the tree-wide measurement of exposure 3: does any real
/// `#[cfg(test)]` site in this workspace already terminate at EOF, or drive the
/// brace balance negative on its way out?**
///
/// This re-runs [`production_half`]'s own scanning loop and reports the two
/// observable symptoms of an over-run. It is the check the batch shipped
/// without: the class-closer asserts an OUTCOME on today's tree, this asserts
/// the PARSE was well-founded, which is what stays true when the tree changes.
#[test]
fn no_cfg_test_item_in_the_tree_over_runs_its_own_braces() {
    const ATTR: &[u8] = b"#[cfg(test)]";
    let mut bad: Vec<String> = Vec::new();
    let mut sites = 0usize;
    for c in workspace_crates() {
        for f in c.rust_files() {
            let src = std::fs::read_to_string(&f).expect("utf8 source");
            let masked = blank_literals_and_comments(&src);
            let lines: Vec<&str> = src.split('\n').collect();
            let mut offs = Vec::with_capacity(lines.len());
            let mut o = 0usize;
            for l in &lines {
                offs.push(o);
                o += l.len() + 1;
            }
            for (i, line) in lines.iter().enumerate() {
                let at = offs[i] + (line.len() - line.trim_start().len());
                if !masked[at..].starts_with(ATTR) {
                    continue;
                }
                sites += 1;
                let (mut depth, mut nest, mut opened, mut went_negative) = (0i32, 0i32, false, false);
                let mut k = at + ATTR.len();
                let end = loop {
                    if k >= masked.len() {
                        break None;
                    }
                    match masked[k] {
                        b'(' | b'[' => nest += 1,
                        b')' | b']' => {
                            if nest == 0 { break Some(k.saturating_sub(1)); }
                            nest -= 1;
                        }
                        b'{' => {
                            depth += 1;
                            nest += 1;
                            opened = true;
                        }
                        b'}' => {
                            // A final struct field / enum variant need not have
                            // a trailing comma. The parent closer is not its body.
                            if nest == 0 { break Some(k.saturating_sub(1)); }
                            depth -= 1;
                            nest -= 1;
                            went_negative |= depth < 0;
                            if opened && depth == 0 {
                                break Some(k);
                            }
                        }
                        b';' if nest == 0 && !opened => break Some(k),
                        b',' if nest == 0 => break Some(k),
                        _ => {}
                    }
                    k += 1;
                };
                if end.is_none() || went_negative {
                    bad.push(format!(
                        "  {}:{}: {} (terminated at {}, brace balance went negative: {})",
                        f.display(),
                        i + 1,
                        line.trim(),
                        if end.is_some() { "a brace/semicolon" } else { "EOF" },
                        went_negative
                    ));
                }
            }
        }
    }
    assert!(sites > 100, "non-vacuity: only {sites} `#[cfg(test)]` sites found");
    assert!(
        bad.is_empty(),
        "{} `#[cfg(test)]` site(s) make `production_half` walk out of their own item — every \
         line from the attribute to wherever it stopped is BLANKED, so every \
         `Half::Production` gate over that region is vacuous:\n{}",
        bad.len(),
        bad.join("\n")
    );
}
