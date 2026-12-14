//! T-SC1 at proof level (D1 lift step 3, DEV): the compare of the `[WIT-TSC1]`
//! lines and the proof lengths of 2 prove logs (same shape, different
//! secrets). Rules: equal line count (PG-4), equal fields and hash, nonzero
//! AK3, WX-3 (`k_slots`), WX-4 (`k_e`) and K-ATTN launch counts, equal proof
//! bytes. The mode (each log's own effective `ZKML_WIT_DEV=<v>` line) picks
//! the k_score rule: mode 2 (K-ATTN does the score) needs wx1 == 0, any other
//! mode needs wx1 > 0; a missing or mixed mode is refused. The unit test runs on the GPU box; the example `wit_tsc1_pair` reads 2
//! prove logs of 1 row (exit code 1 on any difference or empty input).
//! T-SC1 shows launch lists do not depend on secrets, not SMEM bank timing.

use std::collections::BTreeMap;

/// The 3 launch lists of one proof (T-SC1): AK3 entries, WX words (4 per
/// launch, id first: 1 is `k_score`, 3 is WX-3 `k_slots`, 4 is WX-4 `k_e`), K-ATTN words (5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tsc1Rec {
    pub ak3: Vec<[u32; 4]>,
    pub wx: Vec<u32>,
    pub kattn: Vec<u32>,
}

impl Tsc1Rec {
    /// FNV-1a over the ordered words (AK3, then WX, then K-ATTN).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in self.ak3.iter().flatten().chain(self.wx.iter()).chain(self.kattn.iter()) {
            h = (h ^ u64::from(*x)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Launches of WX kernel `id` (words come 4 per launch).
    pub fn wx_count(&self, id: u32) -> usize {
        self.wx.chunks(4).filter(|c| c[0] == id).count()
    }

    /// Launches of K-ATTN id `id` (words come 5 per launch; `KATTN_LG_*`:
    /// 5 is `k_pass2`, 6 is `k_av`).
    pub fn kattn_count(&self, id: u32) -> usize {
        self.kattn.chunks(5).filter(|c| c[0] == id).count()
    }

    /// The report line the proof-level compare reads (`tsc1_cmp.rs`).
    pub fn line(&self) -> String {
        format!(
            "[WIT-TSC1] ak3_launches={} wx_launches={} wx3={} wx4={} wx1={} kattn_launches={} kp2={} kav={} hash={:016x}",
            self.ak3.len(),
            self.wx.len() / 4,
            self.wx_count(3),
            self.wx_count(4),
            self.wx_count(1),
            self.kattn.len() / 5,
            self.kattn_count(5),
            self.kattn_count(6),
            self.hash()
        )
    }
}


/// What a passing compare saw (all nonzero).
#[derive(Debug, PartialEq, Eq)]
pub struct Seen {
    pub lines: usize,
    pub ak3: u64,
    pub wx3: u64,
    pub wx4: u64,
    pub wx1: u64,
    pub kattn: u64,
    pub kp2: u64,
    /// `k_av` runs in the wf and FWD5 attention path, not in the exp witness: reported, not required.
    pub kav: u64,
    pub proof_bytes: u64,
}

type Line = BTreeMap<String, String>;

fn parse(log: &str) -> Result<(Vec<Line>, u64), String> {
    let mut lines = Vec::new();
    let mut bytes = None;
    for l in log.lines() {
        if let Some(rest) = l.strip_prefix("[WIT-TSC1] ") {
            let m: Line = rest
                .split_whitespace()
                .filter_map(|kv| kv.split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            lines.push(m);
        } else if let Some(rest) = l.strip_prefix("zkp_bytes:") {
            bytes = rest.trim().parse::<u64>().ok();
        }
    }
    if lines.is_empty() {
        return Err("no [WIT-TSC1] line (empty or wrong log)".into());
    }
    Ok((lines, bytes.ok_or("no zkp_bytes line")?))
}

/// The effective `ZKML_WIT_DEV` of a prove log (the `  C  ZKML_WIT_DEV=<v>` line).
fn mode_of(log: &str) -> Result<String, String> {
    let mut m: Option<String> = None;
    for l in log.lines() {
        if let Some(v) = l.trim().strip_prefix("C  ZKML_WIT_DEV=") {
            let v = v.trim().to_string();
            if m.as_ref().is_some_and(|o| *o != v) {
                return Err("log has 2 different ZKML_WIT_DEV lines".into());
            }
            m = Some(v);
        }
    }
    m.ok_or_else(|| "no effective ZKML_WIT_DEV line in the log".to_string())
}

fn num(l: &Line, k: &str) -> Result<u64, String> {
    l.get(k).ok_or_else(|| format!("field {k} missing"))?.parse::<u64>().map_err(|e| format!("field {k}: {e}"))
}

pub fn compare(a: &str, b: &str) -> Result<Seen, String> {
    compare_with(a, b, true)
}

/// A window's off-arm and on-arm proof files (M-X90 guard).
pub struct Window<'a> {
    pub off: &'a [u8],
    pub on: &'a [u8],
}

/// The same-window off/on proof byte compare: empty or any differing byte is a refusal.
pub fn off_on_bytes_equal(w: &Window, name: &str) -> Result<(), String> {
    if w.off.is_empty() || w.on.is_empty() {
        return Err(format!("M-X90: window {name} has an empty off or on proof"));
    }
    if w.off.len() != w.on.len() {
        return Err(format!("M-X90: window {name} off/on proof lengths differ, {} vs {}", w.off.len(), w.on.len()));
    }
    if let Some(i) = w.off.iter().zip(w.on).position(|(x, y)| x != y) {
        return Err(format!("M-X90: window {name} off/on proofs differ at byte {i}"));
    }
    Ok(())
}

/// Proof-level pair (M-X90): no raw length clause across windows (the wire is
/// variable-length by design); instead each window's off and on proof must be
/// byte-equal, and each on proof's size must equal its log's `zkp_bytes`.
/// Prints nothing as PASS for PG-4: the returned notes say what was not run.
pub fn compare_proof(a: &str, b: &str, wa: &Window, wb: &Window, row: &str) -> Result<(Seen, Vec<String>), String> {
    off_on_bytes_equal(wa, "a")?;
    off_on_bytes_equal(wb, "b")?;
    let s = compare_with(a, b, false)?;
    let (pa, pb) = (parse(a)?.1, parse(b)?.1);
    if pa != wa.on.len() as u64 || pb != wb.on.len() as u64 {
        return Err(format!("M-X90: zkp_bytes of a log differs from its on proof file, {pa}/{pb} vs {}/{}", wa.on.len(), wb.on.len()));
    }
    let notes = vec![
        format!("lengths a={pa} b={pb}"),
        "PG-4 raw length: NOT COMPARED (M-X90)".to_string(),
        format!("PG-4 (pg4_len.py b1, b2): NOT RUN, row {row} OPEN"),
    ];
    Ok((s, notes))
}

/// The pin file a prove log bound: its `S  ZKML_STMT_MANIFEST=<path>` line (1 value).
fn manifest_path_of(log: &str) -> Result<String, String> {
    let mut m: Option<String> = None;
    for l in log.lines() {
        let Some(rest) = l.trim().strip_prefix('S') else { continue };
        let Some(v) = rest.trim_start_matches('!').trim_start().strip_prefix("ZKML_STMT_MANIFEST=") else { continue };
        let v = v.split_whitespace().next().unwrap_or("").to_string();
        if v.is_empty() || v == "<unset>" {
            return Err("T-SC1: a log binds no ZKML_STMT_MANIFEST".into());
        }
        if m.as_ref().is_some_and(|o| *o != v) {
            return Err("T-SC1: a log has 2 different ZKML_STMT_MANIFEST lines".into());
        }
        m = Some(v);
    }
    m.ok_or_else(|| "T-SC1: no ZKML_STMT_MANIFEST line in a log".to_string())
}

/// 1 weight set of the pair: the manifest path its row bound and the manifest text.
pub struct WeightSet<'a> {
    pub path: &'a str,
    pub text: &'a str,
}

/// Refusal of a pair whose 2 rows name 1 weight set.
pub const SAME_WEIGHTS: &str = "T-SC1: the 2 rows name 1 weight set";

/// The 64-hex value of `key` in a manifest (`key=value` lines, the first one wins).
fn manifest_hex(text: &str, key: &str) -> Result<String, String> {
    let v = text
        .lines()
        .find_map(|l| l.split_once('=').filter(|(k, _)| k.trim() == key).map(|(_, v)| v.trim().to_ascii_lowercase()))
        .ok_or_else(|| format!("T-SC1: a manifest has no {key}= line"))?;
    if v.len() != 64 || !v.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("T-SC1: a manifest {key} is not 64 hex digits"));
    }
    Ok(v)
}

/// The pair has 2 weight sets: each log binds its own manifest, and the 2 manifests name
/// different files (`zkll_sha256`) of different weights (`weights_sha256`). Prints no digest.
pub fn weights_differ(a_log: &str, b_log: &str, wa: &WeightSet, wb: &WeightSet) -> Result<(), String> {
    for (log, w, side) in [(a_log, wa, "a"), (b_log, wb, "b")] {
        if manifest_path_of(log)? != w.path {
            return Err(format!("T-SC1: log {side} binds another manifest than the one given for it"));
        }
    }
    let same_file = manifest_hex(wa.text, "zkll_sha256")? == manifest_hex(wb.text, "zkll_sha256")?;
    let same_weights = manifest_hex(wa.text, "weights_sha256")? == manifest_hex(wb.text, "weights_sha256")?;
    if same_file || same_weights {
        return Err(format!("{SAME_WEIGHTS} (zkll_sha256 equal: {same_file}; weights_sha256 equal: {same_weights})"));
    }
    Ok(())
}

/// Refusal of a pair whose declared ledger fracs differ at the input: the launch
/// lists may then differ by a declared value (leak list row 5), so T-SC1 says nothing.
pub const DECLARED_LEDGERS_DIFFER: &str = "T-SC1 precondition: the declared ledgers differ at the input";

/// The declared data-fixed ledger fracs a prove log prints, in log order: `mlp.normed` and
/// `mlp.normed_op` ('[OPERAND-EDGE] mlp normed'), `mlp.h_lo` and `mlp.h_op` ('[SKEL] B1 mlp.h
/// staged'). The requant order row `avn` is not printed: not covered.
fn declared_ledger(log: &str) -> Vec<(&'static str, u64)> {
    let num_after = |l: &str, key: &str| -> Option<u64> {
        let r = l.split(key).nth(1)?;
        r.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    let mut v = Vec::new();
    for l in log.lines() {
        if l.starts_with("[OPERAND-EDGE] mlp normed") {
            if let (Some(n), Some(o)) = (num_after(l, "normed_frac "), num_after(l, "op_frac ")) {
                v.push(("mlp.normed", n));
                v.push(("mlp.normed_op", o));
            }
        } else if l.starts_with("[SKEL] B1 mlp.h staged:") {
            if let (Some(lo), Some(f)) = (num_after(l, " F_lo "), num_after(l, " F ")) {
                v.push(("mlp.h_lo", lo));
                v.push(("mlp.h_op", f));
            }
        }
    }
    v
}

/// The named precondition of a 2-weight-set pair: both logs print the same nonempty list of
/// declared ledger fracs. Returns the count compared.
pub fn ledgers_equal(a: &str, b: &str) -> Result<usize, String> {
    let (la, lb) = (declared_ledger(a), declared_ledger(b));
    if la.is_empty() || lb.is_empty() {
        return Err(format!("{DECLARED_LEDGERS_DIFFER}: a log prints no declared ledger line ({} vs {} values)", la.len(), lb.len()));
    }
    if la != lb {
        let d: Vec<String> = la.iter().zip(&lb).filter(|(x, y)| x != y).map(|(x, y)| format!("{} {} vs {}", x.0, x.1, y.1)).collect();
        return Err(format!("{DECLARED_LEDGERS_DIFFER} ({} vs {} values; {})", la.len(), lb.len(), d.join(", ")));
    }
    Ok(la.len())
}

/// [`compare_proof`] for the private pair of 2 weight sets: [`weights_differ`], then the
/// precondition [`ledgers_equal`], then the FULL launch lists, then the window byte guard.
pub fn compare_pair(a: &str, b: &str, wa: &Window, wb: &Window, row: &str, ma: &WeightSet, mb: &WeightSet) -> Result<(Seen, Vec<String>), String> {
    weights_differ(a, b, ma, mb)?;
    let nl = ledgers_equal(a, b)?;
    let lists = compare_with(a, b, false)?;
    let (s, mut notes) = compare_proof(a, b, wa, wb, row).map_err(|e| format!("the launch lists are equal ({lists:?}); then {e}"))?;
    notes.push("weights: 2 sets (zkll_sha256 and weights_sha256 differ; each log binds its manifest)".to_string());
    notes.push(format!("declared ledgers: {nl} values equal (avn not printed: not covered)"));
    Ok((s, notes))
}

fn compare_with(a: &str, b: &str, same_len: bool) -> Result<Seen, String> {
    let ((la, pa), (lb, pb)) = (parse(a)?, parse(b)?);
    let (ma, mb) = (mode_of(a)?, mode_of(b)?);
    if ma != mb {
        return Err(format!("T-SC1: ZKML_WIT_DEV differs between the logs, {ma} vs {mb}"));
    }
    let kattn_mode = ma == "2";
    if la.len() != lb.len() {
        return Err(format!("PG-4: line counts differ, {} vs {}", la.len(), lb.len()));
    }
    if same_len && pa != pb {
        return Err(format!("PG-4: proof lengths differ, {pa} vs {pb}"));
    }
    let mut s = Seen { lines: la.len(), ak3: 0, wx3: 0, wx4: 0, wx1: 0, kattn: 0, kp2: 0, kav: 0, proof_bytes: pa };
    for (i, (x, y)) in la.iter().zip(&lb).enumerate() {
        for k in ["ak3_launches", "wx_launches", "wx3", "wx4", "wx1", "kattn_launches", "kp2", "kav"] {
            let (u, v) = (num(x, k)?, num(y, k)?);
            if u != v {
                return Err(format!("T-SC1: line {i} field {k} differs, {u} vs {v}"));
            }
        }
        if x.get("hash") != y.get("hash") || x.get("hash").is_none() {
            return Err(format!("T-SC1: line {i} hash differs or is missing"));
        }
        s.ak3 += num(x, "ak3_launches")?;
        s.wx3 += num(x, "wx3")?;
        s.wx4 += num(x, "wx4")?;
        s.wx1 += num(x, "wx1")?;
        s.kattn += num(x, "kattn_launches")?;
        s.kp2 += num(x, "kp2")?;
        s.kav += num(x, "kav")?;
    }
    let mut req = vec![("ak3", s.ak3), ("wx3 (k_slots)", s.wx3), ("wx4 (k_e)", s.wx4), ("kattn", s.kattn), ("kp2 (k_pass2)", s.kp2)];
    if !kattn_mode {
        req.push(("wx1 (k_score)", s.wx1));
    }
    for (n, v) in req {
        if v == 0 {
            return Err(format!("zero {n} launches in both logs: the compare saw nothing"));
        }
    }
    if kattn_mode && s.wx1 != 0 {
        return Err(format!("mode 2 (K-ATTN) must launch no k_score, saw wx1={}", s.wx1));
    }
    Ok(s)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn rec(extra_wx3: usize, wx_ids: &[u32]) -> Tsc1Rec {
        let mut wx = Vec::new();
        for &id in wx_ids.iter().chain(std::iter::repeat_n(&3u32, extra_wx3)) {
            wx.extend_from_slice(&[id, 64, 256, 0]);
        }
        Tsc1Rec { ak3: vec![[1, 8, 256, 0], [2, 8, 256, 0]], wx, kattn: vec![5, 1, 2, 3, 4, 7, 1, 2, 3, 4] }
    }

    fn logm(r: &Tsc1Rec, bytes: u64, mode: &str) -> String {
        format!("ROW p\n  C  ZKML_WIT_DEV={mode}\n{}\nwit_fallback=0\nzkp_bytes: {bytes}\n", r.line())
    }

    /// Mode 1 log (k_score required): the old tests keep their meaning.
    fn log(r: &Tsc1Rec, bytes: u64) -> String {
        logm(r, bytes, "1")
    }

    #[test]
    fn wit_tsc1_proof_pair_byte_cmp() {
        let k2 = rec(0, &[3, 4, 3, 4]);
        let (la, lb) = (logm(&k2, 8, "2"), logm(&k2, 6, "2"));
        let (pa, pb) = (vec![7u8; 8], vec![9u8; 6]);
        let (wa, wb) = (Window { off: &pa, on: &pa }, Window { off: &pb, on: &pb });
        let (_, n) = compare_proof(&la, &lb, &wa, &wb, "R1").expect("unequal lengths pass with equal off/on");
        assert!(n.iter().any(|x| x == "PG-4 raw length: NOT COMPARED (M-X90)"));
        assert!(n.iter().all(|x| !x.contains("PASS")));
        // the unit-level compare keeps its length clause
        assert!(compare(&la, &lb).err().expect("raw length").contains("proof lengths"));
        // control: 1 changed byte in an on proof is refused
        let mut bad = pa.clone();
        bad[3] ^= 1;
        let e = compare_proof(&la, &lb, &Window { off: &pa, on: &bad }, &wb, "R1").err().expect("byte");
        assert!(e.contains("differ at byte 3"), "{e}");
        let e = compare_proof(&la, &lb, &wa, &Window { off: &[], on: &[] }, "R1").err().expect("empty");
        assert!(e.contains("empty"), "{e}");
        let e = compare_proof(&la, &logm(&k2, 5, "2"), &wa, &wb, "R1").err().expect("size");
        assert!(e.contains("zkp_bytes"), "{e}");
        eprintln!("WX_TSC1_BYTECMP_PASS");
    }

    #[test]
    fn wit_tsc1_mode_rule() {
        let k2 = rec(0, &[3, 4, 3, 4]);
        let s = compare(&logm(&k2, 9, "2"), &logm(&k2, 9, "2")).expect("mode 2 with wx1 0 passes");
        assert_eq!((s.wx1, s.wx3, s.wx4, s.kattn, s.kp2), (0, 2, 2, 2, 1));
        let mut nok = k2.clone();
        nok.kattn[0] = 7;
        let e = compare(&logm(&nok, 9, "2"), &logm(&nok, 9, "2")).err().expect("mode 2 kattn kp2 0");
        assert!(e.contains("zero kp2"), "{e}");
        let mut nokat = k2.clone();
        nokat.kattn.clear();
        let e = compare(&logm(&nokat, 9, "2"), &logm(&nokat, 9, "2")).err().expect("mode 2 kattn 0");
        assert!(e.contains("zero kattn"), "{e}");
        let w1 = rec(0, &[1, 3, 4]);
        let e = compare(&logm(&w1, 9, "2"), &logm(&w1, 9, "2")).err().expect("mode 2 wx1 > 0");
        assert!(e.contains("mode 2") && e.contains("no k_score"), "{e}");
        let e = compare(&logm(&k2, 9, "1"), &logm(&k2, 9, "1")).err().expect("mode 1 wx1 0");
        assert!(e.contains("zero wx1"), "{e}");
        let nomode = format!("ROW p\n{}\nzkp_bytes: 9\n", k2.line());
        let e = compare(&nomode, &nomode).err().expect("no mode line");
        assert!(e.contains("no effective ZKML_WIT_DEV"), "{e}");
        let e = compare(&logm(&k2, 9, "2"), &logm(&k2, 9, "1")).err().expect("mixed modes");
        assert!(e.contains("differs between the logs"), "{e}");
        let two = format!("{}  C  ZKML_WIT_DEV=1\n", logm(&k2, 9, "2"));
        assert!(compare(&two, &two).err().expect("2 lines in 1 log").contains("2 different"));
        eprintln!("WX_TSC1_MODE_PASS");
    }

    /// The ledger precondition: equal lists pass; a different mlp.normed_op (the 24 Nov pair) and
    /// a log with no ledger line are refused by name.
    #[test]
    fn wit_tsc1_pair_needs_equal_declared_ledgers() {
        let lg = |op: u64| {
            format!("[OPERAND-EDGE] mlp normed (rmsnorm) [operand edge]: normed_frac 22 -> op_frac {op} (scale 2^4) | n=8\n[SKEL] B1 mlp.h staged: n_h 20 blocks 2^13 F_lo 26 F 39 limbs/leg 2\n")
        };
        assert_eq!(ledgers_equal(&lg(18), &lg(18)), Ok(4), "equal ledgers pass with 4 values");
        let e = ledgers_equal(&lg(18), &lg(19)).expect_err("control: normed_op 18 vs 19");
        assert!(e.starts_with(DECLARED_LEDGERS_DIFFER) && e.contains("mlp.normed_op 18 vs 19"), "{e}");
        let e = ledgers_equal(&lg(18), "no ledger here").expect_err("a log with no ledger line");
        assert!(e.starts_with(DECLARED_LEDGERS_DIFFER), "{e}");
        eprintln!("WX_TSC1_LEDGER_PASS");
    }

    /// The 2-weight-set check at 2 boundaries the oracle statements leave open:
    /// a digest in upper case is still the same weight set, and a manifest with
    /// a missing key is refused by name. Control: 2 weight sets pass.
    #[test]
    fn wit_tsc1_weights_check_is_case_blind_and_needs_both_keys() {
        let (la, lb) = ("S  ZKML_STMT_MANIFEST=/m/a\n", "S  ZKML_STMT_MANIFEST=/m/b\n");
        let (h1, h2, h3, h4) = ("ab".repeat(32), "cd".repeat(32), "ef".repeat(32), "0a".repeat(32));
        let man = |z: &str, w: &str| format!("zkll_sha256={z}\nweights_sha256={w}\n");
        let (ta, tb) = (man(&h1, &h2), man(&h3, &h4));
        let wa = WeightSet { path: "/m/a", text: &ta };
        assert!(weights_differ(la, lb, &wa, &WeightSet { path: "/m/b", text: &tb }).is_ok(), "control: 2 weight sets pass");
        let tu = man(&h1.to_ascii_uppercase(), &h2.to_ascii_uppercase());
        let e = weights_differ(la, lb, &wa, &WeightSet { path: "/m/b", text: &tu }).expect_err("upper case names the same set");
        assert!(e.starts_with(SAME_WEIGHTS), "{e}");
        for (cut, key) in [(format!("zkll_sha256={h3}\n"), "weights_sha256"), (format!("weights_sha256={h4}\n"), "zkll_sha256")] {
            let e = weights_differ(la, lb, &wa, &WeightSet { path: "/m/b", text: &cut }).expect_err("a manifest with a missing key");
            assert!(e.contains(&format!("no {key}= line")), "{e}");
        }
    }

    #[test]
    fn wit_tsc1_compare_has_controls() {
        let base = rec(0, &[1, 3, 4, 3, 4]);
        let a = log(&base, 1000);
        let s = compare(&a, &log(&base.clone(), 1000)).expect("equal logs pass");
        assert_eq!((s.lines, s.wx3, s.wx4, s.wx1, s.ak3, s.kattn, s.kp2, s.kav, s.proof_bytes), (1, 2, 2, 1, 2, 2, 1, 0, 1000), "the compare counts what it read");
        // Planted secret-dependent launch: 1 more WX-3 launch changes the hash and the count.
        let planted = rec(1, &[1, 3, 4, 3, 4]);
        assert_ne!(base.hash(), planted.hash(), "a planted launch must change the hash");
        let e = compare(&a, &log(&planted, 1000)).err().expect("planted launch refused");
        assert!(e.contains("T-SC1") && e.contains("differs"), "{e}");
        // Same counts, other order or argument: only the hash can catch it.
        let mut swapped = base.clone();
        swapped.wx[1] = 65;
        assert_eq!(base.line().split(" hash=").next(), swapped.line().split(" hash=").next(), "counts equal");
        let e = compare(&a, &log(&swapped, 1000)).err().expect("hash-only change refused");
        assert!(e.contains("hash"), "{e}");
        // PG-4: equal proof lengths and equal line counts.
        let e = compare(&a, &log(&base, 1001)).err().expect("length refused");
        assert!(e.contains("PG-4") && e.contains("proof lengths"), "{e}");
        let two = format!("{}{}", a, a);
        let e = compare(&a, &two).err().expect("line count refused");
        assert!(e.contains("PG-4") && e.contains("line counts"), "{e}");
        // An empty compare is FAIL, not EQUAL.
        assert!(compare("", "").err().expect("empty").contains("no [WIT-TSC1] line"));
        let no_wx4 = rec(0, &[3, 3]);
        let e = compare(&log(&no_wx4, 5), &log(&no_wx4, 5)).err().expect("zero WX-4");
        assert!(e.contains("zero wx4"), "{e}");
        // A launch list without k_score (id 1) is refused: the compare saw no score launch.
        let no_wx1 = rec(0, &[3, 4, 3, 4]);
        let e = compare(&log(&no_wx1, 5), &log(&no_wx1, 5)).err().expect("zero k_score");
        assert!(e.contains("zero wx1"), "{e}");
        // One side skipping k_score changes the field and the hash.
        let e = compare(&a, &log(&no_wx1, 1000)).err().expect("skipped k_score refused");
        assert!(e.contains("differs"), "{e}");
        // A K-ATTN launch list without k_pass2 is refused (the compare saw no pass 2).
        let mut no_p2 = rec(0, &[1, 3, 4]);
        no_p2.kattn[0] = 7;
        let e = compare(&log(&no_p2, 5), &log(&no_p2, 5)).err().expect("zero k_pass2");
        assert!(e.contains("zero kp2"), "{e}");
        // A swapped K-ATTN id (same count, other kernel) changes the hash and kp2.
        let mut other = base.clone();
        other.kattn[0] = 6;
        assert_eq!((base.kattn_count(5), base.kattn_count(6), other.kattn_count(5), other.kattn_count(6)), (1, 0, 0, 1));
        assert!(compare(&a, &log(&other, 1000)).err().expect("id change refused").contains("differs"));
        // A log of the older format (no wx3 field) is refused by name.
        let old = "  C  ZKML_WIT_DEV=1\n[WIT-TSC1] ak3_launches=5 wx_launches=1024 kattn_launches=153 hash=86bf071d146965ec\nzkp_bytes: 9\n";
        assert!(compare(old, old).err().expect("old format").contains("field wx3 missing"));
        eprintln!("WX_TSC1_COMPARE_PASS");
    }
}
