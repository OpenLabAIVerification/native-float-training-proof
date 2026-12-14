//! K0: the source-scan gates over `src/gpu1to1/` and `cuda/1to1/`
//! (scans a-f), and the T1 trace tests. Test-only.
//!
//! a. every `pub fn hook_*` is a stub or holds a `TwinProbe`.
//! b. no RNG name in any `gpu1to1` or `cuda/1to1` file.
//! c. no panic path in a device module.
//! d. every CUDA entry clears the error first; no printf, exit, abort,
//!    assert, trap.
//! e. test-only entries sit under the test macro, in .cu and in the Rust
//!    extern blocks.
//! f. no line holds `tcb_scan::EXEMPT`, which would hide it from scans b and c.
//!
//! Each scan has `must_flag` and `must_pass` controls and a floor, so a scan
//! that matches nothing fails. This file is skipped by path, so its controls
//! are not hits. Author: Deepak Buddha.
#![cfg(test)]

use std::path::{Path, PathBuf};
use zkml_reduction::tcb_scan::{self, Controls, Half};

/// The test macro of the device test build; built so the knob scan sees no
/// name.
const TEST_MACRO: &str = concat!("ZKML", "_1TO1_TEST");
/// Least count of `pub fn hook_*`. Change it only in a visible diff.
const HOOK_FLOOR: usize = 47;
/// Least count of `extern "C" int zkml_1to1_*` entries.
const ENTRY_FLOOR: usize = 30;
/// The allowed `1TO1-PANIC-OK` markers: (twin file, cited pin line at
/// `fasr/fasr-port`, the pin's panic text that the twin line repeats). A marker
/// is allowed only on a host-fallback line that repeats that pin panic. Each
/// entry covers one marker. Change this list only in a visible diff.
const PANIC_OK_PIN: [(&str, &str, &str); 2] = [
    ("src/gpu1to1/a2c.rs", "src/committed_cast.rs:375-378", "alpha != w_i whp"),
    ("src/gpu1to1/a6.rs", "src/resident/reduce.rs:441-442", "an honest rowscale reduction's fused point is non-degenerate"),
];
const PANIC_OK: &str = "1TO1-PANIC-OK";
/// Designed fail-closed aborts: (twin file, panic text, reason). A marker
/// `1TO1-PANIC-OK: fail-closed` is allowed on a line of that file that panics
/// with that text. Each entry covers one marker.
const FAIL_CLOSED_OK: [(&str, &str, &str); 3] = [
    (
        "src/gpu1to1/a6.rs",
        "a6 rope: device failure after the first sum-check round with no host resume copy; the proof aborts",
        "designed fail-closed abort: transcript advanced, no host resume path",
    ),
    (
        "src/gpu1to1/wf.rs",
        "[1TO1-ABORT-PRIVATE] wf.acc: no host fallback of Secret data",
        "designed fail-closed abort: the private head sum has no host path; a failed device add must not run the host sum of Secret data",
    ),
    (
        "src/gpu1to1/p2dev.rs",
        "[P2GPU-SCRUB-REFUSED] p2dev: scrub of the device columns failed",
        "designed fail-closed abort: a failed device scrub of Secret columns must refuse the row rather than continue",
    ),
];
/// Hook names that no longer exist. A hit is an error.
const DROPPED_HOOKS: [&str; 6] =
    ["hook_k3_batch", "hook_a2a_open", "hook_a2b_colopen", "hook_a2c_anchor", "hook_a8_tie", "hook_a8_opedge"];
const CUH_REQUIRED: [&str; 4] = ["k1.cuh", "k3.cuh", "k5.cuh", "k6.cuh"];

// ---------------------------------------------------------------- text helpers

/// Comments (`//`, `/* */`) and, unless `keep_strings`, the inside of string
/// and char literals replaced by spaces. Offsets and newlines are kept.
fn blank(src: &str, keep_strings: bool) -> String {
    let b = src.as_bytes();
    let n = b.len();
    let mut o: Vec<u8> = Vec::with_capacity(n);
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let put = |o: &mut Vec<u8>, c: u8, keep: bool| o.push(if keep || c == b'\n' { c } else { b' ' });
    let mut i = 0;
    while i < n {
        let c = b[i];
        let nx = if i + 1 < n { b[i + 1] } else { 0 };
        if c == b'/' && nx == b'/' {
            while i < n && b[i] != b'\n' {
                o.push(b' ');
                i += 1;
            }
        } else if c == b'/' && nx == b'*' {
            o.extend_from_slice(b"  ");
            i += 2;
            while i < n && !(b[i] == b'*' && i + 1 < n && b[i + 1] == b'/') {
                put(&mut o, b[i], false);
                i += 1;
            }
            if i < n {
                o.extend_from_slice(b"  ");
                i += 2;
            }
        } else if c == b'r' && (nx == b'"' || nx == b'#') && (i == 0 || !ident(b[i - 1])) {
            // raw string r"..." or r#"..."#
            let mut j = i + 1;
            let mut hashes = 0;
            while j < n && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && b[j] == b'"' {
                let mut k = j + 1;
                let close = loop {
                    if k >= n {
                        break n;
                    }
                    if b[k] == b'"' && b[k + 1..].len() >= hashes && b[k + 1..k + 1 + hashes].iter().all(|&x| x == b'#') {
                        break k;
                    }
                    k += 1;
                };
                o.extend_from_slice(&b[i..=j]);
                for &x in &b[j + 1..close] {
                    put(&mut o, x, keep_strings);
                }
                let end = (close + 1 + hashes).min(n);
                o.extend_from_slice(&b[close..end]);
                i = end;
            } else {
                o.push(c);
                i += 1;
            }
        } else if c == b'"' {
            o.push(c);
            i += 1;
            while i < n && b[i] != b'"' {
                if b[i] == b'\\' && i + 1 < n {
                    put(&mut o, b[i], keep_strings);
                    put(&mut o, b[i + 1], keep_strings);
                    i += 2;
                } else {
                    put(&mut o, b[i], keep_strings);
                    i += 1;
                }
            }
            if i < n {
                o.push(b'"');
                i += 1;
            }
        } else if c == b'\'' {
            // char literal 'x' or '\n'; otherwise a lifetime
            if nx == b'\\' {
                let mut j = i + 2;
                while j < n && b[j] != b'\'' && b[j] != b'\n' {
                    j += 1;
                }
                if j < n && b[j] == b'\'' {
                    o.push(c);
                    for &x in &b[i + 1..j] {
                        put(&mut o, x, keep_strings);
                    }
                    o.push(b'\'');
                    i = j + 1;
                    continue;
                }
            } else if i + 2 < n && b[i + 2] == b'\'' && nx != b'\'' {
                o.push(c);
                put(&mut o, nx, keep_strings);
                o.push(b'\'');
                i += 3;
                continue;
            }
            o.push(c);
            i += 1;
        } else {
            o.push(c);
            i += 1;
        }
    }
    String::from_utf8_lossy(&o).into_owned()
}

/// The code part of one raw line: a trailing `//` comment cut (string and
/// char literal aware).
fn cut_comment(line: &str) -> &str {
    let b = line.as_bytes();
    let (mut in_str, mut i) = (false, 0);
    while i + 1 < b.len() {
        match b[i] {
            b'\\' if in_str => i += 1,
            b'"' => in_str = !in_str,
            b'\'' if !in_str && b[i + 1] == b'\\' => {
                i += 3;
                while i < b.len() && b[i] != b'\'' {
                    i += 1;
                }
            }
            b'\'' if !in_str && i + 2 < b.len() && b[i + 2] == b'\'' => i += 2,
            b'/' if !in_str && b[i + 1] == b'/' => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

fn ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// `pat` occurs in `s` with a non-identifier character (or the start)
/// before it.
fn has_at_ident_start(s: &str, pat: &str) -> bool {
    s.match_indices(pat).any(|(i, _)| i == 0 || !ident_char(s.as_bytes()[i - 1]))
}

fn norm(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

const SYNTH: &str = "<synthetic-control>";

/// A production `gpu1to1` Rust file (the controls count as one).
fn in_gpu1to1(p: &Path) -> bool {
    let s = norm(p);
    s == SYNTH || (s.contains("/src/gpu1to1/") && !s.ends_with("/src/gpu1to1/model/k0.rs"))
}

fn gpu1to1_root() -> PathBuf {
    tcb_scan::prover_crate().dir.join("src/gpu1to1")
}
fn cuda_root() -> PathBuf {
    tcb_scan::prover_crate().dir.join("cuda/1to1")
}

fn cuda_files() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(cuda_root())
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    v.retain(|p| p.extension().is_some_and(|x| x == "cu" || x == "cuh"));
    v.sort();
    v
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn scan_rust(what: &str, controls: Controls<'_>, pred: &dyn Fn(&Path, &str) -> bool) -> Vec<tcb_scan::Hit> {
    let floor = tcb_scan::rust_files(&gpu1to1_root()).len();
    assert!(floor >= 60, "{what}: only {floor} files under src/gpu1to1 (day 0 has 104)");
    tcb_scan::scan_crate_sources(what, &[tcb_scan::prover_crate()], Half::Production, controls, pred)
}

fn render(hits: &[tcb_scan::Hit]) -> String {
    hits.iter().map(|h| h.to_string()).collect::<Vec<_>>().join("\n")
}

// ------------------------------------------------------------- scan a: hooks

#[derive(Debug, PartialEq)]
struct Hook {
    name: String,
    ok: bool,
}

/// The text before `fn` ends with `pub` or `pub(..)`, then any of `unsafe`,
/// `const`, `async`, `extern` and an ABI string.
fn is_pub_item(pre: &str) -> bool {
    let mut p = pre.trim_end();
    loop {
        if let Some(q) = p.strip_suffix('"') {
            let Some(k) = q.rfind('"') else { return false };
            p = q[..k].trim_end();
            continue;
        }
        let w = p.bytes().rev().take_while(|&c| ident_char(c)).count();
        if !matches!(&p[p.len() - w..], "unsafe" | "const" | "async" | "extern") {
            break;
        }
        p = p[..p.len() - w].trim_end();
    }
    if let Some(q) = p.strip_suffix(')') {
        match q.rfind("pub(") {
            Some(k) if !q[k + 4..].contains(['(', ')']) => p = &p[..k + 3],
            _ => return false,
        }
    }
    p.ends_with("pub") && (p.len() == 3 || !ident_char(p.as_bytes()[p.len() - 4]))
}

/// Every `pub fn hook_*` of a production text and whether its body is a
/// stub (`None`, with `let _ = ..;` lines) or holds a `TwinProbe`.
fn scan_hooks(src: &str) -> Vec<Hook> {
    let masked = blank(src, false);
    let kept = blank(src, true);
    let mut out = Vec::new();
    for (i, _) in masked.match_indices("fn hook_") {
        if (i > 0 && ident_char(masked.as_bytes()[i - 1])) || !is_pub_item(&masked[..i]) {
            continue;
        }
        let name: String = masked[i + 3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        let Some(open) = masked[i..].find('{').map(|k| k + i) else { continue };
        let mut depth = 0i32;
        let mut end = masked.len();
        for (k, c) in masked[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + k;
                        break;
                    }
                }
                _ => {}
            }
        }
        let body = &kept[open + 1..end];
        let probe = body.contains("TwinProbe::new(\"");
        let stub = body
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !(l.starts_with("let _ =") && l.ends_with(';')))
            .all(|l| l == "None");
        out.push(Hook { name, ok: probe || stub });
    }
    out
}

fn tree_hooks() -> Vec<Hook> {
    let mut all = Vec::new();
    for f in tcb_scan::rust_files(&gpu1to1_root()) {
        if !in_gpu1to1(&f) {
            continue;
        }
        all.extend(scan_hooks(&tcb_scan::production_half(&read(&f))));
    }
    all
}

#[test]
fn every_hook_fn_has_a_twin_probe() {
    // controls: the scan must see each synthetic shape
    let stub = "pub fn hook_a(x: &[u8]) -> Option<u8> {\n    None\n}\n";
    let stub_let = "pub fn hook_b(x: u8) -> Option<u8> {\n    let _ = x;\n    None\n}\n";
    let probe = "pub fn hook_c(x: u8) -> Option<u8> {\n    let _p = TwinProbe::new(\"sub.1to1.x.y\");\n    None\n}\n";
    let bad = "pub fn hook_d(x: u8) -> Option<u8> {\n    Some(x)\n}\n";
    let bad2 = "pub fn hook_e(x: u8) -> Option<u8> {\n    let y = x;\n    None\n}\n";
    let in_comment = "pub fn hook_f(x: u8) -> Option<u8> {\n    // TwinProbe::new(\"a\")\n    Some(x)\n}\n";
    let private = "fn hook_g(x: u8) -> Option<u8> {\n    Some(x)\n}\n";
    for (s, name, ok) in [(stub, "hook_a", true), (stub_let, "hook_b", true), (probe, "hook_c", true)] {
        assert_eq!(scan_hooks(s), vec![Hook { name: name.into(), ok }], "control {name}");
    }
    for (s, name) in [(bad, "hook_d"), (bad2, "hook_e"), (in_comment, "hook_f")] {
        assert_eq!(scan_hooks(s), vec![Hook { name: name.into(), ok: false }], "control {name} must flag");
    }
    assert!(scan_hooks(private).is_empty(), "a private fn is not a hook");
    let quals = ["pub unsafe", "pub(crate) unsafe", "pub(super)", "pub(in crate::gpu1to1)", "pub const", "pub extern \"C\""];
    for q in quals {
        let s = format!("{q} fn hook_q(x: u8) -> Option<u8> {{\n    Some(x)\n}}\n");
        assert_eq!(scan_hooks(&s), vec![Hook { name: "hook_q".into(), ok: false }], "control `{q}` must flag");
    }
    for q in ["unsafe", "const", "extern \"C\"", "#[inline]"] {
        let s = format!("{q} fn hook_q(x: u8) -> Option<u8> {{\n    Some(x)\n}}\n");
        assert!(scan_hooks(&s).is_empty(), "`{q} fn` is private, not a hook");
    }

    let hooks = tree_hooks();
    assert!(hooks.len() >= HOOK_FLOOR, "found {} hook fns, floor {HOOK_FLOOR}", hooks.len());
    let bad: Vec<&str> = hooks.iter().filter(|h| !h.ok).map(|h| h.name.as_str()).collect();
    assert!(bad.is_empty(), "hook fns with a body that is neither None nor holds a TwinProbe: {bad:?}");
    for d in DROPPED_HOOKS {
        assert!(hooks.iter().all(|h| h.name != d), "{d} was dropped by D18 and must not exist");
    }
}

// ------------------------------------------------------------- scan b: no RNG

const RNG_PLAIN: [&str; 12] = [
    "curand", "getrandom", "os_rng", "StdRng", "SeedableRng", "thread_rng", "ChaCha", "rand_core", "SmallRng", "OsRng",
    "RngCore", "fastrand",
];
const RNG_IDENT_START: [&str; 2] = ["rand(", "rand::"];

fn rng_hit(code: &str) -> bool {
    RNG_PLAIN.iter().any(|p| code.contains(p)) || RNG_IDENT_START.iter().any(|p| has_at_ident_start(code, p))
}

/// `rng_hit`, except the draw-counter tag `Draw::OsRng` of `trace.rs` (no RNG).
fn rng_line_hit(p: &Path, code: &str) -> bool {
    if !norm(p).ends_with("/src/gpu1to1/trace.rs") {
        return rng_hit(code);
    }
    let c = code.replace("Draw::OsRng", "");
    c.trim() != "OsRng," && rng_hit(&c)
}

#[test]
fn no_rng_in_gpu1to1() {
    assert!(rng_hit("let r = rand(x);") && rng_hit("x = rand::random();"));
    assert!(!rng_hit("let y = operand(x);") && !rng_hit("let y = my_rand_value(x);"));
    let tr = Path::new("/w/src/gpu1to1/trace.rs");
    assert!(!rng_line_hit(tr, "        Draw::OsRng => OS.fetch_add(1, R),") && !rng_line_hit(tr, "    OsRng,"));
    for bad in ["    let r = OsRng;", "    Draw::OsRng => rand_core::OsRng.next_u64(),"] {
        assert!(rng_line_hit(tr, bad), "control: a real RNG in trace.rs must flag: {bad}");
    }
    assert!(rng_line_hit(Path::new("/w/src/gpu1to1/a3.rs"), "    Draw::OsRng,"), "the tag is allowed in trace.rs only");
    let hits = scan_rust(
        "no_rng_in_gpu1to1",
        Controls {
            must_flag: &[
                "    let r = rand(x);",
                "use rand::SeedableRng;",
                "let g = crate::hash_pcs::os_rng();",
                "use rand_core::OsRng;",
                "    OsRng.fill_bytes(&mut b);",
                "    let r = SmallRng::from_entropy();",
                "fn f(r: &mut impl ark_std::rand::RngCore) {}",
            ],
            must_pass: &["    let y = operand(x);", "// curand is banned", "let z = pad.len();"],
        },
        &|p, line| in_gpu1to1(p) && !tcb_scan::is_comment(line) && rng_line_hit(p, cut_comment(line)),
    );
    assert!(hits.is_empty(), "RNG name in a gpu1to1 Rust file (INTERFACES 1 rule 3):\n{}", render(&hits));
    // the CUDA files, with comments stripped
    let mut cu_hits = Vec::new();
    for f in cuda_files() {
        for (n, l) in blank(&read(&f), true).lines().enumerate() {
            if rng_hit(l) {
                cu_hits.push(format!("{}:{}: {}", f.display(), n + 1, l.trim()));
            }
        }
    }
    assert!(cu_hits.is_empty(), "RNG name in a CUDA file:\n{}", cu_hits.join("\n"));
}

// ----------------------------------------------------------- scan c: no panic

const PANIC_TOKENS: [&str; 16] = [
    ".unwrap()", ".expect(", "panic!(", "assert!(", "assert_eq!(", "unreachable!(", "assert_ne!(", "todo!(",
    "unimplemented!(", "::unwrap(", "::expect(", ".unwrap_err()", ".expect_err(", "panic_any(", "std::process",
    "process::",
];

fn panic_scope(p: &Path) -> bool {
    let s = norm(p);
    if s == SYNTH {
        return true;
    }
    in_gpu1to1(p)
        && !s.ends_with("/src/gpu1to1/mod.rs")
        && !s.contains("/src/gpu1to1/model/")
        && !s.contains("/src/gpu1to1/edges/")
        && !s.contains("/src/gpu1to1/tests/")
}

fn panic_hit(line: &str) -> bool {
    !line.contains(PANIC_OK) && PANIC_TOKENS.iter().any(|t| cut_comment(line).contains(t))
}

/// The code part of `line` panics with the text `msg`.
fn panics_with(line: &str, msg: &str) -> bool {
    let code = cut_comment(line);
    code.contains(&format!("\"{msg}\"")) && PANIC_TOKENS.iter().any(|t| code.contains(t))
}

/// Checks one marker line of `file` against `list`. `pin_src` reads a
/// tree file by its repo path. Gives the index of the entry it uses.
fn panic_ok_entry(
    list: &[(&str, &str, &str)],
    file: &str,
    line: &str,
    pin_src: &dyn Fn(&str) -> Option<String>,
) -> Result<usize, String> {
    let at = line.find(PANIC_OK).ok_or("no marker")?;
    let rest = line[at + PANIC_OK.len()..].trim_start();
    let cite = rest
        .strip_prefix(':')
        .and_then(|r| r.trim_start().strip_prefix("pin "))
        .and_then(|r| r.split_whitespace().next())
        .ok_or_else(|| format!("the marker cites no pin line (`{PANIC_OK}: pin <path>:<line>`)"))?;
    let i = list
        .iter()
        .position(|(f, c, _)| *f == file && *c == cite)
        .ok_or_else(|| format!("({file}, {cite}) is not in PANIC_OK_PIN"))?;
    let msg = list[i].2;
    if !panics_with(line, msg) {
        return Err(format!("the line does not repeat the pin panic \"{msg}\""));
    }
    let pin_path = cite.rsplit_once(':').map_or(cite, |(p, _)| p);
    if pin_path.starts_with("src/gpu1to1/") {
        return Err(format!("{pin_path} is a twin file, not a pin file"));
    }
    match pin_src(pin_path) {
        Some(s) if s.lines().any(|l| panics_with(l, msg)) => Ok(i),
        Some(_) => Err(format!("{pin_path} has no panic with the text \"{msg}\"")),
        None => Err(format!("{pin_path} cannot be read")),
    }
}

/// A `fail-closed` marker line of `file`: gives the index of its entry.
fn fail_closed_entry(list: &[(&str, &str, &str)], file: &str, line: &str) -> Result<usize, String> {
    let at = line.find(PANIC_OK).ok_or("no marker")?;
    if !line[at + PANIC_OK.len()..].trim_start().starts_with(": fail-closed") {
        return Err("not a fail-closed marker".to_string());
    }
    list.iter()
        .position(|(f, m, _)| *f == file && panics_with(line, m))
        .ok_or_else(|| format!("({file}) has no FAIL_CLOSED_OK entry for this panic text"))
}

#[test]
fn fail_closed_entry_controls() {
    let list = [("src/gpu1to1/a6.rs", "abort m", "r")];
    let ok = "panic!(\"abort m\") // 1TO1-PANIC-OK: fail-closed";
    assert_eq!(fail_closed_entry(&list, "src/gpu1to1/a6.rs", ok), Ok(0));
    assert!(fail_closed_entry(&list, "src/gpu1to1/a8.rs", ok).is_err(), "other file");
    assert!(fail_closed_entry(&list, "src/gpu1to1/a6.rs", "panic!(\"x\") // 1TO1-PANIC-OK: fail-closed").is_err());
    assert!(fail_closed_entry(&list, "src/gpu1to1/a6.rs", "panic!(\"abort m\") // 1TO1-PANIC-OK: pin src/p.rs:1").is_err());
    assert!(fail_closed_entry(&list, "src/gpu1to1/a6.rs", "let a = \"abort m\"; // 1TO1-PANIC-OK: fail-closed").is_err());
    for (twin, msg, why) in FAIL_CLOSED_OK {
        assert!(twin.starts_with("src/gpu1to1/") && !msg.is_empty() && why.starts_with("designed fail-closed"));
    }
}

#[test]
fn panic_ok_entry_controls() {
    let list = [("src/gpu1to1/a2c.rs", "src/p.rs:10-12", "m != 0")];
    let pin = |p: &str| (p == "src/p.rs").then(|| "    let h = inv(&g).expect(\"m != 0\");\n".to_string());
    let no_pin = |_: &str| -> Option<String> { None };
    let weak_pin = |_: &str| Some("    // inv(&g).expect(\"m != 0\")\n".to_string());
    let f = "src/gpu1to1/a2c.rs";
    let good = "let h = inv(&g).expect(\"m != 0\"); // 1TO1-PANIC-OK: pin src/p.rs:10-12";
    assert_eq!(panic_ok_entry(&list, f, good, &pin), Ok(0));
    let refused: [(&str, &str, &dyn Fn(&str) -> Option<String>); 8] = [
        ("src/gpu1to1/a3.rs", good, &pin),
        (f, "let h = inv(&g).expect(\"m != 0\"); // 1TO1-PANIC-OK: pin src/p.rs:13", &pin),
        (f, "let h = inv(&g).expect(\"m != 0\"); // 1TO1-PANIC-OK: reason", &pin),
        (f, "let h = inv(&g).expect(\"other\"); // 1TO1-PANIC-OK: pin src/p.rs:10-12", &pin),
        (f, "let h = \"m != 0\"; // 1TO1-PANIC-OK: pin src/p.rs:10-12", &pin),
        (f, good, &no_pin),
        (f, good, &weak_pin),
        (f, "let h = inv(&g).unwrap(); // 1TO1-PANIC-OK: pin src/p.rs:10-12 \"m != 0\"", &pin),
    ];
    for (k, (file, line, src)) in refused.iter().enumerate() {
        assert!(panic_ok_entry(&list, file, line, *src).is_err(), "control {k} must be refused: {line}");
    }
    let twin_cite = [("src/gpu1to1/a2c.rs", "src/gpu1to1/a6.rs:5", "m != 0")];
    let line = "let h = inv(&g).expect(\"m != 0\"); // 1TO1-PANIC-OK: pin src/gpu1to1/a6.rs:5";
    assert!(panic_ok_entry(&twin_cite, f, line, &|_: &str| Some(good.to_string())).is_err(), "a twin file is no pin");
    for (twin, cite, msg) in PANIC_OK_PIN {
        assert!(twin.starts_with("src/gpu1to1/") && !cite.starts_with("src/gpu1to1/") && !msg.is_empty());
    }
}

#[test]
fn no_panic_in_device_modules() {
    let hits = scan_rust(
        "no_panic_in_device_modules",
        Controls {
            must_flag: &[
                "    let x = y.unwrap();",
                "    v.expect(\"m\");",
                "    panic!(\"x\");",
                "    assert!(a == b);",
                "    assert_eq!(a, b);",
                "    unreachable!();",
                "    debug_assert!(ok);",
                "    assert_ne!(a, b);",
                "    debug_assert_ne!(a, b);",
                "    todo!()",
                "    unimplemented!(\"x\")",
                "    let x = Option::unwrap(y);",
                "    let x = Result::expect(r, \"m\");",
                "    let e = r.expect_err(\"m\");",
                "    let e = r.unwrap_err();",
                "    std::panic::panic_any(1);",
                "    std::process::abort();",
                "    std::process::exit(1);",
                "    use std::process::{abort, exit};",
                "    let q = '\"'; let s = \"//\"; let x = y.unwrap();",
                "    let q = '\\''; let x = y.unwrap(); // c",
            ],
            must_pass: &[
                "    let x = y.unwrap_or_else(f);",
                "    let x = y.unwrap_or(0);",
                "    // y.unwrap()",
                "    let a = 1; // never panic!(",
                "    let q = '\"'; let r = '\\''; let a = 1; // x.unwrap()",
            ],
        },
        &|p, line| panic_scope(p) && !tcb_scan::is_comment(line) && panic_hit(line),
    );
    assert!(
        hits.is_empty(),
        "panic path in a device module; outside mod.rs, model/, edges/, tests/ use the host fallback \
         (INTERFACES 1 rule 7, D18 G3). A marker needs the lead:\n{}",
        render(&hits)
    );
    let marks = scan_rust(
        "panic_ok_marker_count",
        Controls { must_flag: &["    x.unwrap(); // 1TO1-PANIC-OK: reason"], must_pass: &["    x.unwrap_or(0);"] },
        &|p, line| panic_scope(p) && line.contains(PANIC_OK),
    );
    let root = tcb_scan::prover_crate().dir;
    let pin_src = |p: &str| std::fs::read_to_string(root.join(p)).ok();
    let mut used = [0usize; PANIC_OK_PIN.len()];
    let mut used_fc = [0usize; FAIL_CLOSED_OK.len()];
    let mut bad = Vec::new();
    for h in &marks {
        let rel = norm(h.file.strip_prefix(&root).unwrap_or(h.file.as_path()));
        if h.text.contains(": fail-closed") {
            match fail_closed_entry(&FAIL_CLOSED_OK, &rel, &h.text) {
                Ok(i) => used_fc[i] += 1,
                Err(e) => bad.push(format!("{h}\n    {e}")),
            }
            continue;
        }
        match panic_ok_entry(&PANIC_OK_PIN, &rel, &h.text, &pin_src) {
            Ok(i) => used[i] += 1,
            Err(e) => bad.push(format!("{h}\n    {e}")),
        }
    }
    for (e, n) in PANIC_OK_PIN.iter().zip(used) {
        if n > 1 {
            bad.push(format!("{e:?} covers {n} markers; one marker per entry"));
        }
    }
    for (e, n) in FAIL_CLOSED_OK.iter().zip(used_fc) {
        if n != 1 {
            bad.push(format!("{:?} covers {n} markers; exactly one marker per entry", e.0));
        }
    }
    assert!(bad.is_empty(), "1TO1-PANIC-OK markers outside the PANIC_OK_PIN list (D25 U1):\n{}", bad.join("\n"));
}

// ------------------------------------- scan f: no substrate skip marker

/// Lines that hold the substrate marker; `scan_crate_sources` skips them.
fn exempt_lines(text: &str) -> usize {
    text.lines().filter(|l| l.contains(tcb_scan::EXEMPT)).count()
}

/// Every file under `dir`, at any depth.
fn all_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        let rd = std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { todo.push(p) } else { out.push(p) }
        }
    }
    out.sort();
    out
}

#[test]
fn no_scan_exempt_marker_in_gpu1to1() {
    let m = tcb_scan::EXEMPT;
    assert!(m.len() >= 8, "the substrate marker is not set");
    let marked = format!("let a = 1;\n    let x = y.unwrap(); // {m}\n/* {m} */ int k;\n");
    assert_eq!(exempt_lines(&marked), 2, "control: each marked line must count");
    assert_eq!(exempt_lines("    let x = y.unwrap();\n"), 0, "control: no marker, no count");
    let rs = all_files(&gpu1to1_root());
    let cu = all_files(&cuda_root());
    assert!(rs.len() >= 60 && cu.len() >= 24, "read {} files under src/gpu1to1 and {} under cuda/1to1", rs.len(), cu.len());
    let hits: Vec<String> = rs
        .iter()
        .chain(&cu)
        .filter_map(|f| {
            let bytes = std::fs::read(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
            let n = exempt_lines(&String::from_utf8_lossy(&bytes));
            (n > 0).then(|| format!("{}: {n} line(s)", f.display()))
        })
        .collect();
    assert!(hits.is_empty(), "the substrate skip marker hides lines from scans b and c; only PANIC_OK_PIN may exempt (D25 U1):\n{}", hits.join("\n"));
}

// ---------------- scan c, second half: model fns that device modules call

fn ident_at(s: &str, at: usize) -> &str {
    let n = s[at..].bytes().take_while(|&c| ident_char(c)).count();
    &s[at..at + n]
}

/// `(model file stem, item)` for each `model::` item that a blanked text
/// names: `model::<m>::<f>`, `use ..model::<m>::{f, g}`, `<alias>::<f>`
/// after `use ..model::<m> as <alias>;` or `use ..model::<m>;`. A glob gives
/// item `*`; a form the scan cannot read gives file `?`.
fn model_refs(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut alias = Vec::new();
    for (i, _) in text.match_indices("model::") {
        if i > 0 && ident_char(text.as_bytes()[i - 1]) {
            continue;
        }
        let m = ident_at(text, i + 7);
        let rest = &text[i + 7 + m.len()..];
        if m.is_empty() && rest.starts_with('{') {
            out.push(("?".to_string(), "model::{..}".to_string()));
        } else if rest.starts_with("::*") {
            out.push((m.to_string(), "*".to_string()));
        } else if rest.starts_with(';') {
            alias.push((m.to_string(), m.to_string()));
        } else if let Some(r) = rest.strip_prefix("::{") {
            let list = &r[..r.find('}').unwrap_or(r.len())];
            out.extend(list.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).map(|x| (m.to_string(), x.to_string())));
        } else if let Some(r) = rest.strip_prefix("::") {
            out.push((m.to_string(), ident_at(r, 0).to_string()));
        } else if let Some(r) = rest.strip_prefix(" as ") {
            alias.push((ident_at(r, 0).to_string(), m.to_string()));
        }
    }
    for (a, m) in alias.iter().filter(|(a, _)| !a.is_empty()) {
        let pat = format!("{a}::");
        for (i, _) in text.match_indices(&pat) {
            if i == 0 || !ident_char(text.as_bytes()[i - 1]) {
                let f = ident_at(text, i + pat.len());
                if !f.is_empty() && !text[i + pat.len() + f.len()..].starts_with("::") {
                    out.push((m.clone(), f.to_string()));
                }
            }
        }
    }
    out.retain(|(m, f)| !m.is_empty() && !f.is_empty());
    out
}

/// The bodies of every `fn <name>` in a blanked text.
fn fn_bodies<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let pat = format!("fn {name}");
    text.match_indices(&pat)
        .filter(|(i, _)| {
            let after = text.as_bytes().get(i + pat.len()).copied().unwrap_or(b' ');
            (*i == 0 || !ident_char(text.as_bytes()[i - 1])) && !ident_char(after)
        })
        .filter_map(|(i, _)| {
            // the signature ends at the first `{` or `;` outside () and []
            let mut depth = 0i32;
            for (k, c) in text[i..].char_indices() {
                match c {
                    '(' | '[' => depth += 1,
                    ')' | ']' => depth -= 1,
                    ';' if depth == 0 => return None,
                    '{' if depth == 0 => return brace_body(text, i + k),
                    _ => {}
                }
            }
            None
        })
        .collect()
}

/// Panic lines in the model fns that the production texts reach,
/// following free-fn calls inside each model file. Gives (hits, fns reached).
fn model_reach(prod: &[String], model_src: &dyn Fn(&str) -> Option<String>) -> (Vec<String>, Vec<(String, String)>) {
    let mut todo: Vec<(String, String)> = prod.iter().flat_map(|s| model_refs(&blank(s, false))).collect();
    let mut seen: Vec<(String, String)> = Vec::new();
    let mut hits = Vec::new();
    let mut cache: Vec<(String, Option<String>)> = Vec::new();
    while let Some(item) = todo.pop() {
        if seen.contains(&item) {
            continue;
        }
        let (m, f) = item.clone();
        if m == "?" {
            hits.push(format!("unresolved model import `{f}`: name each item"));
            continue;
        }
        if !cache.iter().any(|(k, _)| *k == m) {
            let text = model_src(&m).map(|s| blank(&tcb_scan::production_half(&s), false));
            cache.push((m.clone(), text));
        }
        let Some(text) = cache.iter().find(|(k, _)| *k == m).and_then(|(_, t)| t.clone()) else { continue };
        if f == "*" {
            for (i, _) in text.match_indices("fn ") {
                if i == 0 || !ident_char(text.as_bytes()[i - 1]) {
                    todo.push((m.clone(), ident_at(&text, i + 3).to_string()));
                }
            }
            continue;
        }
        let bodies = fn_bodies(&text, &f);
        if bodies.is_empty() {
            continue; // a const, type or re-export, not a fn
        }
        seen.push(item);
        for b in bodies {
            for l in b.lines().filter(|l| PANIC_TOKENS.iter().any(|t| l.contains(t))) {
                hits.push(format!("model/{m}.rs fn {f}: {}", l.trim()));
            }
            todo.extend(model_refs(b));
            for (i, _) in b.match_indices('(') {
                let start = b[..i].bytes().rev().take_while(|&c| ident_char(c)).count();
                let callee = &b[i - start..i];
                let pre = b[..i - start].as_bytes().last().copied().unwrap_or(b' ');
                if !callee.is_empty() && pre != b'.' && pre != b':' && !fn_bodies(&text, callee).is_empty() {
                    todo.push((m.clone(), callee.to_string()));
                }
            }
        }
    }
    (hits, seen)
}

#[test]
fn no_panic_in_model_fns_called_from_device_modules() {
    let prod = vec![
        "use crate::gpu1to1::model::k9 as model;\nfn a() { let _ = model::go(1); }\n".to_string(),
        "fn b() { crate::gpu1to1::model::k8::top(); }\nuse crate::gpu1to1::model::k7::{lst, C};\n".to_string(),
        "use crate::gpu1to1::model::k6;\nfn c() { k6::six(); }\nuse crate::gpu1to1::model::k5::*;\n".to_string(),
    ];
    let src = |m: &str| -> Option<String> {
        Some(match m {
            "k9" => "pub fn go(x: [u8; 2]) -> u8 {\n    let _s = \".unwrap()\"; // panic!(\n    helper(x[0])\n}\n\
                     fn helper(x: u8) -> u8 { x.checked_add(1).unwrap() }\npub fn other() { panic!(\"x\") }\n"
                .to_string(),
            "k8" => "pub fn top() { let _ = \"assert!(\"; }\n#[cfg(test)]\nmod tests {\n    fn t() { assert!(false); }\n}\n".to_string(),
            "k7" => "pub const C: u8 = 1;\npub fn lst(v: &[u8]) -> u8 { v.iter().copied().max().expect(\"m\") }\n".to_string(),
            "k6" => "pub fn six() { unreachable!() }\n".to_string(),
            "k5" => "fn any_fn() { assert_eq!(1, 1); }\n".to_string(),
            _ => return None,
        })
    };
    let (hits, seen) = model_reach(&prod, &src);
    assert_eq!(hits.len(), 4, "controls: helper (transitive), lst (use list), six (plain use), any_fn (glob): {hits:?}");
    for f in ["fn helper", "fn lst", "fn six", "fn any_fn"] {
        assert!(hits.iter().any(|h| h.contains(f)), "control {f} must flag: {hits:?}");
    }
    let (odd, _) = model_reach(&["use crate::gpu1to1::model::{k1, k2};\n".to_string()], &src);
    assert_eq!(odd.len(), 1, "control: an import the scan cannot read must flag: {odd:?}");
    assert!(!seen.iter().any(|(_, f)| f == "other"), "an uncalled fn is not reached: {seen:?}");
    assert!(seen.iter().any(|(_, f)| f == "go"), "a fn with `;` in its signature is reached: {seen:?}");
    assert!(seen.iter().any(|(m, f)| m == "k8" && f == "top"), "a full path call is reached: {seen:?}");

    let root = gpu1to1_root();
    let prod: Vec<String> = tcb_scan::rust_files(&root)
        .into_iter()
        .filter(|f| panic_scope(f))
        .map(|f| tcb_scan::production_half(&read(&f)))
        .collect();
    let src = |m: &str| std::fs::read_to_string(root.join("model").join(format!("{m}.rs"))).ok();
    let (hits, seen) = model_reach(&prod, &src);
    eprintln!("model fns reached from device modules: {}", seen.len());
    assert!(seen.len() >= 20, "only {} model fns reached from device modules (4 Nov tip: 31)", seen.len());
    assert!(seen.iter().any(|(m, f)| m == "k5" && f == "commit_parts_model"), "D24 Q7: the K5 fallback model is reached");
    assert!(hits.is_empty(), "panic path in a model fn that a device module calls (D24 Q7, INTERFACES 1 rule 7):\n{}", hits.join("\n"));
}

// ------------------------------------------------------- CUDA entries (d, e)

#[derive(Debug)]
struct Entry {
    name: String,
    body: String,
    line: usize,
    gated: bool,
}

/// Per line: is it inside an `#ifdef`/`#if defined` of the test macro branch.
fn gated_lines(clean: &str) -> Vec<bool> {
    #[derive(Clone, Copy, PartialEq)]
    enum K {
        Ifdef,
        Ifndef,
        Other,
    }
    let mut stack: Vec<(bool, K)> = Vec::new();
    let mut out = Vec::new();
    for line in clean.lines() {
        out.push(stack.iter().any(|s| s.0));
        let t = line.trim_start();
        let Some(d) = t.strip_prefix('#') else { continue };
        let d = d.trim_start();
        let arg = |kw: &str| d[kw.len()..].trim();
        if d.starts_with("ifdef") {
            let hit = arg("ifdef") == TEST_MACRO;
            stack.push((hit, if hit { K::Ifdef } else { K::Other }));
        } else if d.starts_with("ifndef") {
            let hit = arg("ifndef") == TEST_MACRO;
            stack.push((false, if hit { K::Ifndef } else { K::Other }));
        } else if d.starts_with("if") {
            let a = arg("if");
            let gated = !a.contains('!') && (a.contains(&format!("defined({TEST_MACRO})")) || a.contains(&format!("defined {TEST_MACRO}")));
            stack.push((gated, K::Other));
        } else if d.starts_with("elif") {
            if let Some(top) = stack.last_mut() {
                *top = (false, K::Other);
            }
        } else if d.starts_with("else") {
            if let Some(top) = stack.last_mut() {
                *top = (top.1 == K::Ifndef, K::Other);
            }
        } else if d.starts_with("endif") {
            stack.pop();
        }
    }
    out
}

/// A macro body ends its lines with `\`; drop it so the first statement is
/// seen.
fn unjoin(s: &str) -> String {
    s.lines().map(|l| l.trim_end().trim_end_matches('\\')).collect::<Vec<_>>().join("\n")
}

/// Body text of the brace block that opens at or after `from`.
fn brace_body(text: &str, from: usize) -> Option<&str> {
    let open = text[from..].find('{').map(|k| k + from)?;
    let mut depth = 0i32;
    for (k, c) in text[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[open + 1..open + k]);
                }
            }
            _ => {}
        }
    }
    None
}

fn entries(src: &str) -> Vec<Entry> {
    const HEAD: &str = "extern \"C\" int zkml_1to1_";
    let clean = unjoin(&blank(src, true));
    let gated = gated_lines(&clean);
    let mut out = Vec::new();
    for (i, _) in clean.match_indices(HEAD) {
        let name: String = clean[i + HEAD.len() - 10..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        let Some(open) = clean[i..].find(['{', ';']).map(|k| k + i) else { continue };
        if clean[open..].starts_with(';') {
            continue; // a declaration; the entry is counted where it is defined
        }
        let mut depth = 0i32;
        let mut end = clean.len();
        for (k, c) in clean[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + k;
                        break;
                    }
                }
                _ => {}
            }
        }
        let line = clean[..i].matches('\n').count();
        out.push(Entry { name, body: clean[open + 1..end].trim().to_string(), line, gated: gated.get(line).copied().unwrap_or(false) });
    }
    out
}

/// A C cast type such as `int`, `size_t` or `const uint64_t*`.
fn is_cast_type(s: &str) -> bool {
    const BASE: [&str; 9] = ["int", "long", "short", "char", "float", "double", "bool", "void", "unsigned"];
    let t = s.trim().trim_end_matches(['*', ' ']);
    let t = t.strip_prefix("const ").unwrap_or(t).trim();
    let t = t.strip_prefix("unsigned ").unwrap_or(t).trim();
    BASE.contains(&t) || (t.ends_with("_t") && t.bytes().all(ident_char))
}

/// A struct-layout or size query: no CUDA name, launch or `::`, and each `(`
/// follows `sizeof`, `offsetof`, a control keyword, an operator or a cast.
fn pure_host_body(body: &str) -> bool {
    const OK: [&str; 8] = ["sizeof", "offsetof", "alignof", "if", "for", "while", "switch", "return"];
    if body.contains("cuda") || body.contains("<<<") || body.contains("::") {
        return false;
    }
    body.match_indices('(').all(|(i, _)| {
        let pre = body[..i].trim_end();
        let n = pre.bytes().rev().take_while(|&c| ident_char(c)).count();
        if n > 0 {
            return OK.contains(&&pre[pre.len() - n..]);
        }
        match pre.as_bytes().last() {
            None => true,
            Some(b')') => pre.rfind('(').is_some_and(|k| is_cast_type(&pre[k + 1..pre.len() - 1])),
            Some(c) => b"=+-*/%&|^!~?:,;{([".contains(c),
        }
    })
}

/// Host shims with no prover entries (the device pool interposes the CUDA allocator).
const NOT_ENTRY_SHIMS: [&str; 1] = ["s2pool.cu"];

/// The reviewed host helpers a non-`int` extern "C" body may call.
const HOST_CALLEES: [(&str, &str); 4] = [
    ("zkml_1to1_k1_scratch_bytes", "k1::scratch_bytes"),
    ("zkml_1to1_k3_stacked_scratch_bytes", "k3::scratch_bytes"),
    ("zkml_1to1_a1c_zc0_scratch_bytes", "k3::scratch_bytes"),
    ("zkml_1to1_ak3_log_ext", "log4"),
];

/// A pure host body, or one whose only call is the pinned helper of `head`.
fn host_query_ok(head: &str, body: &str) -> bool {
    let pre = head.split('(').next().unwrap_or("").trim_end();
    let name = &pre[pre.len() - pre.bytes().rev().take_while(|&c| ident_char(c)).count()..];
    pure_host_body(body)
        || HOST_CALLEES.iter().any(|&(e, c)| e == name && pure_host_body(&body.replace(&format!("{c}("), "sizeof(")))
}

const CU_BANNED: [&str; 8] = ["printf(", "fprintf(", "exit(", "abort(", "assert(", "__trap(", "__brkpt(", "trap;"];

/// Problems of scan d in one CUDA source.
fn scan_d(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for e in entries(src) {
        if e.name.ends_with("_clear_error") {
            if !e.body.contains("cudaGetLastError") {
                out.push(format!("{}: a clear_error entry must call cudaGetLastError", e.name));
            }
        } else if e.gated && e.name.contains("_test_") {
            // A test injector may leave its error pending on purpose
        } else if !e.body.starts_with("(void)cudaGetLastError();") && !pure_host_body(&e.body) {
            out.push(format!("{}: first statement is not `(void)cudaGetLastError();`", e.name));
        }
    }
    // a non-entry extern "C" may not be a block or touch CUDA (scans miss it)
    let clean = unjoin(&blank(src, true));
    for (i, _) in clean.match_indices("extern \"C\"") {
        if clean[i..].starts_with("extern \"C\" int zkml_1to1_") {
            continue;
        }
        let n = clean[..i].matches('\n').count() + 1;
        let head_end = clean[i..].find(['{', ';']).map(|k| k + i).unwrap_or(clean.len());
        if clean[head_end..].starts_with(';') {
            continue; // a declaration of an outside function (the pin's), not a definition
        }
        let head = clean[i + "extern \"C\"".len()..head_end].trim();
        let is_block = head.is_empty();
        let body = brace_body(&clean, i).unwrap_or("");
        let touches_cuda = body.contains("cuda") || body.contains("<<<");
        if is_block || touches_cuda {
            out.push(format!("line {n}: extern \"C\" `{head}` that is not `int zkml_1to1_*` (the scans would miss it)"));
        } else if !host_query_ok(head, body) {
            out.push(format!("line {n}: extern \"C\" `{head}` calls a helper that is not pinned in HOST_CALLEES"));
        }
    }
    for (n, l) in clean.lines().enumerate() {
        for b in CU_BANNED {
            if has_at_ident_start(l, b) {
                out.push(format!("line {}: `{b}` is banned in device code", n + 1));
            }
        }
    }
    out
}

/// Problems of scan e in one CUDA source (`file` is the file name).
fn scan_e(file: &str, src: &str) -> Vec<String> {
    let file_is_test = file.contains("_test");
    entries(src)
        .into_iter()
        .filter(|e| (e.name.contains("_test") || file_is_test) && !e.gated)
        .map(|e| format!("{}: test-only entry outside `#ifdef {TEST_MACRO}`", e.name))
        .collect()
}

#[test]
fn cuda_entries_follow_the_convention() {
    let ok = "extern \"C\" int zkml_1to1_k9_op(int* a, cudaStream_t s) {\n    (void)cudaGetLastError();\n    return 0;\n}\n";
    let ok_clear = "extern \"C\" int zkml_1to1_k9_clear_error(void) {\n    return (int)cudaGetLastError();\n}\n";
    let ok_multi = "extern \"C\" int zkml_1to1_k9_op(int* a,\n   cudaStream_t s) {\n    (void)cudaGetLastError();\n    static_assert(sizeof(int) == 4, \"x\");\n    return 0;\n}\n";
    let no_clear = "extern \"C\" int zkml_1to1_k9_op(cudaStream_t s) {\n    int rc = 0;\n    (void)cudaGetLastError();\n    return rc;\n}\n";
    let in_comment = "// printf(\"x\"); exit(1);\n/* abort(); assert(x); */\nextern \"C\" int zkml_1to1_k9_op(void) {\n    (void)cudaGetLastError();\n    return 0;\n}\n";
    assert!(scan_d(ok).is_empty() && scan_d(ok_clear).is_empty() && scan_d(ok_multi).is_empty());
    assert!(scan_d(in_comment).is_empty(), "comments are not code: {:?}", scan_d(in_comment));
    assert_eq!(scan_d(no_clear).len(), 1, "control: no clear at the start must flag");
    assert_eq!(entries(ok_multi).len(), 1, "control: a 2-line signature is one entry");
    for bad in ["printf(\"x\");", "exit(1);", "abort();", "assert(p != 0);", "fprintf(stderr, \"x\");", "__trap();", "__brkpt();", "asm volatile(\"trap;\");"] {
        let s = format!("extern \"C\" int zkml_1to1_k9_op(void) {{\n    (void)cudaGetLastError();\n    {bad}\n    return 0;\n}}\n");
        assert_eq!(scan_d(&s).len(), 1, "control must flag: {bad}");
    }
    assert!(scan_d("extern \"C\" int zkml_1to1_k9_clear_error(void) {\n    return 0;\n}\n").len() == 1);
    for odd in ["extern \"C\" size_t zkml_1to1_k9_op(void) {\n    (void)cudaGetLastError();\n    return 0;\n}\n", "extern \"C\" {\nint zkml_1to1_k9_op(void);\n}\n"] {
        assert_eq!(scan_d(odd).len(), 1, "control: an extern C the scan cannot parse must flag: {odd}");
    }
    assert!(scan_d("extern \"C\" size_t zkml_1to1_k9_bytes(size_t n) { return n * 8; }\n").is_empty(), "a pure host query is allowed");
    let layout = "extern \"C\" int zkml_1to1_k9_layout(uint64_t* out, int cap) {\n    const uint64_t v[] = {sizeof(Desc), offsetof(Desc, t)};\n    if (cap < 2) return -2;\n    out[0] = v[0];\n    return 2;\n}\n";
    assert!(scan_d(layout).is_empty(), "a pure layout query needs no clear: {:?}", scan_d(layout));
    for impure in [
        "return (int)cudaMemset(0, 0, 1);",
        "k9::go(); return 0;",
        "kern<<<1, 1>>>(); return 0;",
        "return run(a, n, s);",
        "int rc = go<int>(a); return rc;",
        "return (*fp)(a);",
        "return t[0](a);",
        "return (fp)(a);",
        "static_assert(sizeof(int) == 4, \"x\"); return 0;",
    ] {
        let s = format!("extern \"C\" int zkml_1to1_k9_op(int a, int n, void* s) {{\n    {impure}\n}}\n");
        assert_eq!(scan_d(&s).len(), 1, "control: an entry that may call into CUDA needs the clear: {impure}");
    }
    for host in ["return (int)sizeof(Desc);", "int k = (int)(sizeof(v) / sizeof(v[0]));\n    return k;", "if (n < 0) return -1;\n    return (unsigned long)(n) * 8;"] {
        let s = format!("extern \"C\" int zkml_1to1_k9_bytes(int n) {{\n    {host}\n}}\n");
        assert!(scan_d(&s).is_empty(), "a pure host query needs no clear: {host}: {:?}", scan_d(&s));
    }
    let force = "extern \"C\" void zkml_1to1_k9_force_fail(int step) { s_force = step; }\n";
    assert!(scan_d(force).is_empty(), "a host setter is allowed: {:?}", scan_d(force));
    let pinned = "extern \"C\" size_t zkml_1to1_k1_scratch_bytes(size_t n, size_t elem) { return k1::scratch_bytes(n, elem); }\n";
    assert!(scan_d(pinned).is_empty(), "a pinned (entry, helper) pair is allowed: {:?}", scan_d(pinned));
    for f10 in [
        "extern \"C\" void zkml_1to1_k9_x(int n) { run(n); }\n",
        "extern \"C\" size_t zkml_1to1_k9_bytes(size_t n) { return k9::helper(n); }\n",
        "extern \"C\" size_t zkml_1to1_k9_s(size_t n) { return k3::scratch_bytes(n); }\n",
        "extern \"C\" size_t zkml_1to1_k1_scratch_bytes(size_t n, size_t e) { go(); return k1::scratch_bytes(n, e); }\n",
        "extern \"C\" size_t zkml_1to1_k1_scratch_bytes(size_t n, size_t e) { return k3::scratch_bytes(n); }\n",
    ] {
        assert_eq!(scan_d(f10).len(), 1, "control (F10): a non-int extern C that calls an unpinned helper: {f10}");
    }
    let decl_then_kernel = "extern \"C\" int zkml_1to1_k9_forced(int step);\nstatic __global__ void k9_k(const uint64_t* r) {\n    size_t i = f(r);\n}\n";
    assert!(entries(decl_then_kernel).is_empty() && scan_d(decl_then_kernel).is_empty(), "a declaration is not an entry");
    assert_eq!(entries(&format!("{decl_then_kernel}{ok}")).len(), 1, "control: the definition after a declaration counts");
    let decl_then_entry = "extern \"C\" int zkml_pin_fn(const uint64_t* a,\n   size_t n);\n\nextern \"C\" int zkml_1to1_k9_op(void) {\n    (void)cudaGetLastError();\n    return zkml_pin_fn(0, 0);\n}\n";
    assert!(scan_d(decl_then_entry).is_empty(), "a declaration of an outside fn is not an entry: {:?}", scan_d(decl_then_entry));
    let macro_entry = "#define DEF(S) \\\n    extern \"C\" int zkml_1to1_k9_test_x##S(void) { \\\n        (void)cudaGetLastError(); \\\n        return 0; \\\n    }\nDEF(2)\n";
    assert!(scan_d(macro_entry).is_empty(), "macro line continuations must not hide the first statement: {:?}", scan_d(macro_entry));

    let t = TEST_MACRO;
    let inj = |g: bool, n: &str| {
        let body = format!("extern \"C\" int zkml_1to1_k9_{n}(void) {{\n    (void)cudaMemset(0, 0, 1);\n    return 0;\n}}\n");
        if g { format!("#ifdef {t}\n{body}#endif\n") } else { body }
    };
    assert!(scan_d(&inj(true, "test_bad")).is_empty(), "U11: a gated _test_ entry is exempt");
    assert_eq!(scan_d(&inj(false, "test_bad")).len(), 1, "control: ungated _test_ entry flags");
    assert_eq!(scan_d(&inj(true, "plant_error")).len(), 1, "control: gated, no _test_ in name, flags");
    assert_eq!(scan_d(&inj(true, "op")).len(), 1, "control: gated production name flags");
    let banned = format!("#ifdef {t}\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    printf(\"x\");\n    return 0;\n}}\n#endif\n");
    assert_eq!(scan_d(&banned).len(), 1, "control: the exemption keeps the banned-call scan");

    let mut problems = Vec::new();
    let (mut n_cu, mut n_cuh, mut n_entries) = (0, 0, 0);
    let mut cuh_seen = Vec::new();
    for f in cuda_files() {
        let name = f.file_name().and_then(|x| x.to_str()).unwrap_or("").to_string();
        if NOT_ENTRY_SHIMS.contains(&name.as_str()) {
            continue;
        }
        let src = read(&f);
        if name.ends_with(".cuh") {
            n_cuh += 1;
            cuh_seen.push(name.clone());
        } else {
            n_cu += 1;
        }
        n_entries += entries(&src).len();
        problems.extend(scan_d(&src).into_iter().map(|p| format!("{name}: {p}")));
    }
    assert!(n_cu >= 20 && n_cuh >= 4, "read {n_cu} .cu and {n_cuh} .cuh files (day 0: 26 and 4)");
    for r in CUH_REQUIRED {
        assert!(cuh_seen.iter().any(|x| x == r), "day-0 header {r} not found");
    }
    assert!(n_entries >= ENTRY_FLOOR, "found {n_entries} entries, floor {ENTRY_FLOOR}");
    assert!(problems.is_empty(), "CUDA convention (INTERFACES 2.8):\n{}", problems.join("\n"));
}

/// Rust declarations of test-only entries (name has `_test`) that no
/// `gk_test` cfg guards.
fn rust_test_decls_ungated(src: &str) -> Vec<String> {
    let clean = blank(src, true);
    let lines: Vec<&str> = clean.lines().collect();
    // one attribute line gates if it names gk_test with no `not(` or `any(`
    let attrs_above = |mut j: usize| -> bool {
        let mut gated = false;
        while j > 0 {
            j -= 1;
            let t = lines[j].trim();
            if t.starts_with("#[") {
                gated |= t.contains("gk_test") && !t.contains("not(") && !t.contains("any(");
            } else if !t.is_empty() {
                break;
            }
        }
        gated
    };
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let Some(at) = l.find("fn zkml_1to1_") else { continue };
        let name: String = l[at + 3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        if !name.contains("_test") {
            continue;
        }
        let block = (0..i).rev().find(|&b| {
            let t = lines[b].trim_start();
            t.starts_with("extern \"C\"") || t.starts_with("unsafe extern \"C\"")
        });
        let guarded = block.is_some_and(attrs_above) || attrs_above(i);
        if !guarded {
            out.push(format!("line {}: {name} is declared without a gk_test cfg", i + 1));
        }
    }
    out
}

#[test]
fn rust_test_entry_declarations_are_gated() {
    let ok_block = "#[cfg(all(test, feature = \"gk_test\"))]\nunsafe extern \"C\" {\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n}\n";
    let ok_fn = "unsafe extern \"C\" {\n    #[cfg(feature = \"gk_test\")]\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n    pub(crate) fn zkml_1to1_k3_op(n: usize) -> i32;\n}\n";
    let bad = "unsafe extern \"C\" {\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n}\n";
    let bad_other_cfg = "#[cfg(test)]\nunsafe extern \"C\" {\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n}\n";
    let bad_second = "#[cfg(feature = \"gk_test\")]\nunsafe extern \"C\" {\n}\nunsafe extern \"C\" {\n    pub(crate) fn zkml_1to1_k3_test_y(n: usize) -> i32;\n}\n";
    assert!(rust_test_decls_ungated(ok_block).is_empty() && rust_test_decls_ungated(ok_fn).is_empty());
    let bad_not = "#[cfg(not(feature = \"gk_test\"))]\nunsafe extern \"C\" {\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n}\n";
    let bad_any = "unsafe extern \"C\" {\n    #[cfg(any(test, feature = \"gk_test\"))]\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n}\n";
    let ok_two = "#[cfg(not(miri))]\n#[cfg(feature = \"gk_test\")]\nunsafe extern \"C\" {\n    pub(crate) fn zkml_1to1_k3_test_x(n: usize) -> i32;\n}\n";
    assert!(rust_test_decls_ungated(ok_two).is_empty(), "a second attribute does not undo the gk_test one");
    for b in [bad, bad_other_cfg, bad_second, bad_not, bad_any] {
        assert_eq!(rust_test_decls_ungated(b).len(), 1, "control must flag: {b}");
    }
    let mut problems = Vec::new();
    let mut decls = 0;
    for f in tcb_scan::rust_files(&gpu1to1_root()) {
        if !in_gpu1to1(&f) {
            continue;
        }
        let src = read(&f);
        decls += src.matches("fn zkml_1to1_").count();
        problems.extend(rust_test_decls_ungated(&src).into_iter().map(|p| format!("{}: {p}", f.display())));
    }
    assert!(decls >= 20, "found {decls} FFI declarations under src/gpu1to1 (day 0 has more than 20)");
    assert!(problems.is_empty(), "test-only FFI entries without a gk_test cfg (D17 B10):\n{}", problems.join("\n"));
}

#[test]
fn test_kernels_are_gated() {
    let t = TEST_MACRO;
    let gated = format!("#ifdef {t}\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    (void)cudaGetLastError();\n    return 0;\n}}\n#endif\n");
    let gated_if = format!("#if defined({t})\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    (void)cudaGetLastError();\n    return 0;\n}}\n#endif\n");
    let ungated = "extern \"C\" int zkml_1to1_k9_test_x(void) {\n    (void)cudaGetLastError();\n    return 0;\n}\n";
    let prod = "extern \"C\" int zkml_1to1_k9_op(void) {\n    (void)cudaGetLastError();\n    return 0;\n}\n";
    let in_else = format!("#ifdef {t}\n#else\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    (void)cudaGetLastError();\n    return 0;\n}}\n#endif\n");
    let in_ifndef = format!("#ifndef {t}\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    (void)cudaGetLastError();\n    return 0;\n}}\n#endif\n");
    let after_endif = format!("#ifdef {t}\n#endif\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    (void)cudaGetLastError();\n    return 0;\n}}\n");
    let nested = format!("#ifdef {t}\n#ifdef OTHER\n#endif\nextern \"C\" int zkml_1to1_k9_test_x(void) {{\n    (void)cudaGetLastError();\n    return 0;\n}}\n#endif\n");
    assert!(scan_e("k9_ops.cu", &gated).is_empty() && scan_e("k9_ops.cu", &gated_if).is_empty());
    assert!(scan_e("k9_ops.cu", prod).is_empty() && scan_e("k9_ops.cu", &nested).is_empty());
    assert_eq!(scan_e("k9_ops.cu", ungated).len(), 1, "control: ungated test entry must flag");
    assert_eq!(scan_e("k9_ops.cu", &in_else).len(), 1, "control: #else of the test macro is production");
    assert_eq!(scan_e("k9_ops.cu", &in_ifndef).len(), 1, "control: #ifndef of the test macro is production");
    assert_eq!(scan_e("k9_ops.cu", &after_endif).len(), 1, "control: after #endif is ungated");
    assert_eq!(scan_e("k9_test.cu", prod).len(), 1, "control: any entry in a *_test file must be gated");
    assert!(scan_e("k9_test.cu", &gated).is_empty());

    let mut problems = Vec::new();
    let mut test_entries = 0;
    for f in cuda_files() {
        let name = f.file_name().and_then(|x| x.to_str()).unwrap_or("").to_string();
        let src = read(&f);
        test_entries += entries(&src).iter().filter(|e| e.name.contains("_test")).count();
        problems.extend(scan_e(&name, &src).into_iter().map(|p| format!("{name}: {p}")));
    }
    assert!(test_entries >= 3, "found {test_entries} test entries, day 0 has 3 (k1, k3 x2, k5 = 4)");
    assert!(problems.is_empty(), "test kernels leak into production builds (D17 B10):\n{}", problems.join("\n"));
}

// ----------------------------------------------------------------- T1 trace

mod trace_tests {
    use crate::gpu1to1::flags::{self, Wp};
    use crate::gpu1to1::trace;
    use crate::transcript::Transcript;
    use std::path::PathBuf;

    fn tmp(tag: &str) -> PathBuf {
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        std::env::temp_dir().join(format!("l15_trace_{tag}_{}_{n}.tsv", std::process::id()))
    }

    fn lines(p: &PathBuf) -> Vec<Vec<String>> {
        std::fs::read_to_string(p)
            .unwrap_or_default()
            .lines()
            .map(|l| l.split('\t').map(str::to_string).collect())
            .collect()
    }

    fn hexd(t: &Transcript) -> String {
        t.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn three_marks_give_three_ordered_six_column_lines() {
        let p = tmp("three");
        let mut t = Transcript::new(b"l15-trace");
        let d0 = hexd(&t);
        trace::with_path(Some(&p), || {
            trace::mark("a", &t);
            t.absorb_bytes(b"x");
            trace::mark_label("b");
            trace::mark("c", &t);
            trace::mark_bytes("d", b"abc");
        });
        let l = lines(&p);
        assert_eq!(l.len(), 4);
        assert!(l.iter().all(|c| c.len() == 6), "{l:?}");
        let seqs: Vec<u64> = l.iter().map(|c| c[0].parse().unwrap_or(u64::MAX)).collect();
        assert!(seqs.windows(2).all(|w| w[0] < w[1]), "seq must increase: {seqs:?}");
        let ts: Vec<u128> = l.iter().map(|c| c[4].parse().unwrap_or(0)).collect();
        assert!(ts.windows(2).all(|w| w[0] <= w[1]), "t_ns must not decrease: {ts:?}");
        assert_eq!((l[0][1].as_str(), l[0][2].as_str()), ("a", d0.as_str()));
        assert_eq!((l[1][1].as_str(), l[1][2].as_str()), ("b", "-"));
        assert_eq!((l[2][1].as_str(), l[2][2].as_str()), ("c", hexd(&t).as_str()));
        assert_ne!(l[0][2], l[2][2], "the absorb between the marks must change the digest");
        // sha256("abc")
        assert_eq!(l[3][2], "h:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert!(l.iter().all(|c| c[3] == "-" && c[5] == l[0][5]), "no WP on, one thread: {l:?}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn marks_do_not_change_the_transcript() {
        let (mut a, mut b) = (Transcript::new(b"l15-same"), Transcript::new(b"l15-same"));
        let p = tmp("same");
        trace::with_path(Some(&p), || {
            for i in 0..5u8 {
                trace::mark("m", &a);
                a.absorb_bytes(&[i]);
            }
        });
        for i in 0..5u8 {
            b.absorb_bytes(&[i]);
        }
        assert_eq!(a.digest(), b.digest());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn each_thread_gets_its_own_stable_tid() {
        let a = trace::current_tid();
        assert_eq!(a, trace::current_tid(), "a thread keeps its tid");
        let b = std::thread::spawn(|| (trace::current_tid(), trace::current_tid())).join().unwrap_or((a, a));
        assert_eq!(b.0, b.1);
        assert_ne!(a, b.0, "two threads must not share a tid");
    }

    #[test]
    fn off_writes_no_file() {
        let p = tmp("off");
        let t = Transcript::new(b"l15-off");
        trace::with_path(None, || {
            trace::mark("a", &t);
            trace::mark_label("b");
            trace::mark_bytes("c", b"x");
        });
        assert!(!p.exists());
    }

    #[test]
    fn wp_on_column_lists_the_flags_that_are_on() {
        let p = tmp("wp");
        flags::with(Wp::K3, true, || {
            flags::with(Wp::A1a, true, || {
                trace::with_path(Some(&p), || trace::mark_label("a"));
            })
        });
        assert_eq!(lines(&p)[0][3], "K3,A1a");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn draws_line_has_both_counters() {
        trace::count_draw(trace::Draw::SeededPad);
        let l = trace::draws_line();
        assert!(l.starts_with("[1TO1-DRAWS] os_rng=") && l.contains(" seeded_pad="), "{l}");
    }
}
