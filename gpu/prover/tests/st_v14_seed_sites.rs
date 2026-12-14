//! CC-42: the 6 call sites of the test-seed guard, and the profile branch at version 2.
#![cfg(feature = "c2p_test_seed")]

use std::path::Path;
use std::process::Command;

const NAME: &str = "REFUSED test-seed build with hiding on (site Prover)";
const CALL: &str = "test_seed_private_refusal()";
const PINNED: [&str; 4] = [
    "src/bin/c2p_gpu_gate.rs",
    "src/bin/p4a_route_gate.rs",
    "src/bin/v4_end_gate.rs",
    "src/bin/zkml_prove_to_file.rs",
];

fn refused(exe: &str, hide: Option<&str>, profile: Option<&str>, version: Option<&str>) -> (i32, String) {
    let mut c = Command::new(exe);
    c.env_remove("ZKML_PRIVACY_PROFILE").env_remove("ZKML_HIDE").env_remove("ZKML_STMT_VERSION");
    if let Some(h) = hide {
        c.env("ZKML_HIDE", h);
    }
    if let Some(p) = profile {
        c.env("ZKML_PRIVACY_PROFILE", p);
    }
    if let Some(v) = version {
        c.env("ZKML_STMT_VERSION", v);
    }
    let o = c.output().expect("run the binary");
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn assert_refused(exe: &str, what: &str) {
    let (rc, err) = refused(exe, Some("weights"), None, None);
    assert_eq!(rc, 2, "{what}: exit 2: {err}");
    assert!(err.lines().any(|l| l == NAME), "{what}: stderr names the refusal: {err}");
}

#[test]
fn zkml_prove_to_file_site_refuses() {
    assert_refused(env!("CARGO_BIN_EXE_zkml_prove_to_file"), "zkml_prove_to_file");
}

#[test]
fn p4a_route_gate_site_refuses() {
    assert_refused(env!("CARGO_BIN_EXE_p4a_route_gate"), "p4a_route_gate");
}

#[test]
fn v4_end_gate_site_refuses() {
    assert_refused(env!("CARGO_BIN_EXE_v4_end_gate"), "v4_end_gate");
}

#[test]
fn c2p_gpu_gate_site_refuses() {
    assert_refused(env!("CARGO_BIN_EXE_c2p_gpu_gate"), "c2p_gpu_gate");
}

// Only the profile branch fires: ZKML_HIDE=0 wins over the profile, the version is not 4.
#[test]
fn profile_branch_alone_refuses_at_version_2() {
    let exe = env!("CARGO_BIN_EXE_zkml_prove_to_file");
    let (rc, err) = refused(exe, Some("0"), Some("private-weights"), None);
    assert_eq!(rc, 2, "exit 2: {err}");
    assert!(err.lines().any(|l| l == NAME), "stderr names the refusal: {err}");
}

fn walk(dir: &Path, out: &mut Vec<(String, String)>, root: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let n = e.file_name().to_string_lossy().into_owned();
        if p.is_dir() {
            if !matches!(n.as_str(), "target" | "vendor" | ".git") {
                walk(&p, out, root);
            }
        } else if n.ends_with(".rs") {
            let rel = p.strip_prefix(root).unwrap().to_string_lossy().into_owned();
            if rel == "tests/st_v14_seed_sites.rs" {
                continue; // this file names the call in its own constant
            }
            out.push((rel, std::fs::read_to_string(&p).unwrap_or_default()));
        }
    }
}

// Ok(sites) when exactly the pinned files call the guard, each as the first statement of main
// with exit(2); Err names the first fault.
fn check_sites(files: &[(String, String)]) -> Result<usize, String> {
    let mut found: Vec<String> = vec![];
    for (path, text) in files {
        let lines: Vec<&str> = text.lines().collect();
        for (i, l) in lines.iter().enumerate() {
            let t = l.trim_start();
            if !t.contains(CALL) || t.starts_with("//") || t.starts_with("pub fn ") {
                continue;
            }
            found.push(path.clone());
            let m = lines.iter().position(|x| x.contains("fn main()")).ok_or(format!("MALFORMED {path}: no main"))?;
            let near_main = i > m && i <= m + 3;
            let exits = lines[i..(i + 4).min(lines.len())].iter().any(|x| x.contains("std::process::exit(2)"));
            if !near_main || !exits {
                return Err(format!("MALFORMED {path}:{}", i + 1));
            }
        }
    }
    found.sort();
    if let Some(p) = found.iter().find(|p| !PINNED.contains(&p.as_str())) {
        return Err(format!("UNPINNED_SITE {p}"));
    }
    if let Some(p) = PINNED.iter().find(|p| found.iter().filter(|f| f == p).count() != 1) {
        return Err(format!("MISSING_SITE {p}"));
    }
    Ok(found.len())
}

#[test]
fn the_guard_has_exactly_the_6_pinned_call_sites() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = vec![];
    walk(root, &mut files, root);
    assert!(files.len() > 100, "the walk found the sources: {}", files.len());
    assert_eq!(check_sites(&files), Ok(PINNED.len()));
    // control 1: a planted 7th site is refused by name
    let mut p = files.clone();
    p.push(("src/bin/planted.rs".into(), format!("fn main() {{\n    if let Some(m) = x::{CALL} {{ std::process::exit(2); }}\n}}\n")));
    assert_eq!(check_sites(&p), Err("UNPINNED_SITE src/bin/planted.rs".to_string()));
    // control 2: a pinned site removed is refused by name
    let q: Vec<_> = files.iter().filter(|(n, _)| n != "src/bin/v4_end_gate.rs").cloned().collect();
    assert_eq!(check_sites(&q), Err("MISSING_SITE src/bin/v4_end_gate.rs".to_string()));
    // control 3: a pinned site whose exit code is changed is refused as malformed
    let r: Vec<_> = files
        .iter()
        .map(|(n, t)| if n == "src/bin/p4a_route_gate.rs" { (n.clone(), t.replacen("std::process::exit(2)", "std::process::exit(0)", 1)) } else { (n.clone(), t.clone()) })
        .collect();
    assert!(check_sites(&r).unwrap_err().starts_with("MALFORMED src/bin/p4a_route_gate.rs"));
}
