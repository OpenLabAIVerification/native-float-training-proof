//! The flags of the 1:1 port, one per twin.
//!
//! Every name here is registered in `zkml-reduction/src/runtime.rs` (C class,
//! `ZKML_1TO1_TRACE` in the `.` class) and has a `FLAGS.md` row.
//! Each value is read once per process, at first use.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wp {
    K2,
    K3,
    K4,
    K5,
    A1a,
    A1b,
    A1c,
    A2a,
    A2b,
    A2c,
    A3,
    A4,
    A5,
    A6,
    A7,
    A8,
    Wf,
    Wfa,
}

/// Every twin with a flag, in `Wp` order.
pub const ALL_WPS: [Wp; 18] = [
    Wp::K2,
    Wp::K3,
    Wp::K4,
    Wp::K5,
    Wp::A1a,
    Wp::A1b,
    Wp::A1c,
    Wp::A2a,
    Wp::A2b,
    Wp::A2c,
    Wp::A3,
    Wp::A4,
    Wp::A5,
    Wp::A6,
    Wp::A7,
    Wp::A8,
    Wp::Wf,
    Wp::Wfa,
];

impl Wp {
    pub const fn env(self) -> &'static str {
        match self {
            Wp::K2 => "ZKML_1TO1_K2",
            Wp::K3 => "ZKML_1TO1_K3",
            Wp::K4 => "ZKML_1TO1_K4",
            Wp::K5 => "ZKML_1TO1_K5",
            Wp::A1a => "ZKML_1TO1_A1A",
            Wp::A1b => "ZKML_1TO1_A1B",
            Wp::A1c => "ZKML_1TO1_A1C",
            Wp::A2a => "ZKML_1TO1_A2A",
            Wp::A2b => "ZKML_1TO1_A2B",
            Wp::A2c => "ZKML_1TO1_A2C",
            Wp::A3 => "ZKML_1TO1_A3",
            Wp::A4 => "ZKML_1TO1_A4",
            Wp::A5 => "ZKML_1TO1_A5",
            Wp::A6 => "ZKML_1TO1_A6",
            Wp::A7 => "ZKML_1TO1_A7",
            Wp::A8 => "ZKML_1TO1_A8",
            Wp::Wf => "ZKML_1TO1_WF",
            Wp::Wfa => "ZKML_1TO1_WFA",
        }
    }

    const fn idx(self) -> usize {
        self as usize
    }
}

/// A set twin flag decides (through `runtime::flag`); an unset one takes
/// `ZKML_1TO1_ALL`. So `ZKML_1TO1_ALL=1 ZKML_1TO1_A4=0` turns off A4 only.
fn read_all() -> [bool; 18] {
    let all = zkml_reduction::runtime::flag("ZKML_1TO1_ALL");
    let mut out = [false; 18];
    for wp in ALL_WPS {
        let name = wp.env();
        out[wp.idx()] = if wp == Wp::Wf || wp == Wp::Wfa || wp == Wp::A6 {
            wf_flag(wp, all)
        } else if std::env::var_os(name).is_some() {
            zkml_reduction::runtime::flag(name)
        } else {
            all
        };
    }
    out
}

/// `ZKML_1TO1_WF`, `_WFA` and `_A6`: only "0" or "1". Any other value, and on
/// with hiding on, gives off (the pin path) and one named line on stderr.
fn wf_flag(wp: Wp, all: bool) -> bool {
    let name = wp.env();
    let env = std::env::var(name).ok();
    let hiding = zkml_reduction::privacy_profile::var("ZKML_HIDE")
        .map(|v| v.split(',').map(str::trim).any(|t| !t.is_empty() && t != "0"))
        .unwrap_or(false);
    let (on, line) = wf_decide(name, env.as_deref(), all, hiding);
    if let Some(l) = line {
        eprintln!("{l}");
    }
    on
}

/// The decision of `wf_flag` without the environment: (on, refusal line).
fn wf_decide(name: &str, env: Option<&str>, all: bool, hiding: bool) -> (bool, Option<String>) {
    let on = match env {
        None => all,
        Some("0") => false,
        Some("1") => true,
        Some(v) => return (false, Some(format!("[1TO1-REFUSED] {name}={v:?} is not 0 or 1: twin off"))),
    };
    if on && hiding {
        let l = format!("[1TO1-REFUSED] {name} is off-limits with hiding on (ZKML_HIDE, profile included): twin off");
        return (false, Some(l));
    }
    (on, None)
}

#[cfg(test)]
#[test]
fn wf_refusal_fires_with_hiding_on() {
    for name in ["ZKML_1TO1_WF", "ZKML_1TO1_WFA", "ZKML_1TO1_A6"] {
        for (env, all) in [(Some("1"), false), (None, true)] {
            let (on, line) = wf_decide(name, env, all, true);
            assert!(!on, "{name} must be off with hiding on");
            let l = line.expect("a named refusal line");
            assert!(l.starts_with("[1TO1-REFUSED]") && l.contains(name) && l.contains("hiding"));
        }
        assert_eq!(wf_decide(name, Some("1"), false, false), (true, None));
        assert_eq!(wf_decide(name, Some("0"), true, true), (false, None));
        assert_eq!(wf_decide(name, None, false, true), (false, None));
        let (on, line) = wf_decide(name, Some("2"), false, false);
        assert!(!on && line.expect("line").contains("not 0 or 1"));
    }
}

/// The wide-exp line printed on refusal (one named line, once per process).
pub(crate) fn wexp_refusal_line() -> String {
    "[1TO1-REFUSED] ZKML_1TO1_A8 wide_exp is off-limits with hiding on (ZKML_HIDE, profile included): twin off"
        .to_string()
}

/// With hiding on the wide-exp twin reads a table at the secret digit on the
/// device: refuse it by name, the host form runs. True means refused.
pub(crate) fn wexp_refusal(hiding: bool) -> bool {
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if hiding && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("{}", wexp_refusal_line());
    }
    hiding
}

#[cfg(test)]
#[test]
fn a8_wexp_refusal_fires_with_hiding_on() {
    for on in [true, false] {
        with(Wp::A8, on, || {
            assert!(wexp_refusal(true), "wide-exp twin must be refused with hiding on");
            assert!(!wexp_refusal(false), "wide-exp twin stays on without hiding");
        });
    }
    let l = wexp_refusal_line();
    assert!(l.starts_with("[1TO1-REFUSED]") && l.contains("ZKML_1TO1_A8") && l.contains("wide_exp") && l.contains("hiding on"));
}

/// Is this twin on? Off by default.
pub fn on(wp: Wp) -> bool {
    #[cfg(test)]
    if let Some(v) = test_override::get(wp) {
        return v;
    }
    static ON: OnceLock<[bool; 18]> = OnceLock::new();
    ON.get_or_init(read_all)[wp.idx()]
}

/// Is any twin on?
pub fn any_on() -> bool {
    ALL_WPS.iter().any(|&wp| on(wp))
}

/// `ZKML_1TO1_GATE`: full mirror checks, secret poison, privacy counters (slow). The mirror
/// checks copy Secret data to plain host vectors, so a set flag under a private profile
/// refuses by name here, before any copy.
pub fn gate_mode() -> bool {
    static G: OnceLock<bool> = OnceLock::new();
    *G.get_or_init(|| crate::v4_route::flag_open_only("ZKML_1TO1_GATE"))
}

/// `ZKML_1TO1_SLAB` (spec R-12, R-13): the Secret slab made before
/// proving and its regions in K5 commits and A7. Unset follows K2.
pub fn slab_on() -> bool {
    #[cfg(test)]
    if let Some(v) = test_override::slab() {
        return v;
    }
    static S: OnceLock<Option<bool>> = OnceLock::new();
    let set = *S.get_or_init(|| {
        std::env::var_os("ZKML_1TO1_SLAB").map(|_| zkml_reduction::runtime::flag("ZKML_1TO1_SLAB"))
    });
    set.unwrap_or_else(|| on(Wp::K2))
}

/// `ZKML_1TO1_SLAB_BYTES`, bytes, decimal: a TEST override of the planned
/// slab size. Unset: `None` (the plan size).
pub fn slab_bytes() -> Option<usize> {
    static A: OnceLock<Option<usize>> = OnceLock::new();
    *A.get_or_init(|| std::env::var("ZKML_1TO1_SLAB_BYTES").ok().and_then(|v| v.trim().parse().ok()))
}

/// Runs `f` with the slab flag forced on or off on this thread (tests only).
#[cfg(test)]
pub fn with_slab(on: bool, f: impl FnOnce()) {
    let prev = test_override::set_slab(Some(on));
    f();
    test_override::set_slab(prev);
}

/// `ZKML_ARENA_MAX_BYTES`, bytes, decimal. Unset or unparseable: `None`.
pub fn arena_max_bytes() -> Option<usize> {
    static A: OnceLock<Option<usize>> = OnceLock::new();
    *A.get_or_init(|| std::env::var("ZKML_ARENA_MAX_BYTES").ok().and_then(|v| v.trim().parse().ok()))
}

/// `ZKML_1TO1_TRACE`: the T1 trace file. Unset or empty: `None`.
pub fn trace_path() -> Option<std::path::PathBuf> {
    static T: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    T.get_or_init(|| {
        std::env::var_os("ZKML_1TO1_TRACE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from)
    })
    .clone()
}

/// Runs `f` with `wp` forced on or off on this thread (tests only).
#[cfg(test)]
pub fn with(wp: Wp, on: bool, f: impl FnOnce()) {
    let prev = test_override::set(wp, Some(on));
    f();
    test_override::set(wp, prev);
}

#[cfg(test)]
mod test_override {
    use super::Wp;
    use std::cell::RefCell;
    thread_local! {
        static OVR: RefCell<[Option<bool>; 18]> = const { RefCell::new([None; 18]) };
    }
    pub(super) fn get(wp: Wp) -> Option<bool> {
        OVR.with(|o| o.borrow()[wp.idx()])
    }
    pub(super) fn set(wp: Wp, v: Option<bool>) -> Option<bool> {
        OVR.with(|o| std::mem::replace(&mut o.borrow_mut()[wp.idx()], v))
    }
    thread_local! {
        static SLAB: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
    pub(super) fn slab() -> Option<bool> {
        SLAB.with(|c| c.get())
    }
    pub(super) fn set_slab(v: Option<bool>) -> Option<bool> {
        SLAB.with(|c| c.replace(v))
    }
}

thread_local! {
    static CAP_LIGHT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive (on this thread) the layer forward may leave the s x s head
/// tensors of its capture empty: the caller reads only the fracs of it.
pub struct CapLight(bool);

impl CapLight {
    pub fn on(enable: bool) -> Self {
        CapLight(CAP_LIGHT.with(|c| c.replace(enable)))
    }
}

impl Drop for CapLight {
    fn drop(&mut self) {
        CAP_LIGHT.with(|c| c.set(self.0));
    }
}

pub fn cap_light() -> bool {
    CAP_LIGHT.with(|c| c.get())
}

/// Which recompute of a layer the forward is serving (FWD5 lean capture):
/// the P2 build (`F1`) or the P4 body (`F2`). `None` for F0 and everything else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    F1,
    F2,
}

thread_local! {
    static LEAN_PHASE: std::cell::Cell<Option<Phase>> = const { std::cell::Cell::new(None) };
}

/// While alive (on this thread) the layer forward knows its phase.
pub struct LeanPhase(Option<Phase>);

impl LeanPhase {
    pub fn on(p: Phase) -> Self {
        LeanPhase(LEAN_PHASE.with(|c| c.replace(Some(p))))
    }
}

impl Drop for LeanPhase {
    fn drop(&mut self) {
        LEAN_PHASE.with(|c| c.set(self.0));
    }
}

pub fn lean_phase() -> Option<Phase> {
    LEAN_PHASE.with(|c| c.get())
}
