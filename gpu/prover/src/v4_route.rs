//! Statement version 4 claim routing, always compiled: the port prover asks
//! here at each former Ligero opening site. Off without the `skel` feature.

use zkml_reduction::goldilocks::Ext;
use zkml_verifier::profile::Profile;

/// The open-only device paths: the record flags that have no private-safe form.
/// Same list as `PRIV_DROP` in `experiments/src/jobs/run_row.sh`.
pub const OPEN_ONLY_FLAGS: [&str; 15] = [
    "ZKML_REQDEV",
    "ZKML_PORTDEV",
    "ZKML_WIT_DEV",
    "ZKML_AK3_DEVTX",
    "ZKML_WITDEV",
    "ZKML_P2GPU",
    "ZKML_FWD_LAZY_EXP",
    "ZKML_WITDEV_B1SKIP",
    "ZKML_WITDEV_HOLD",
    "ZKML_SMAXDEV",
    "ZKML_WF_ACC_PRIV",
    "ZKML_1TO1_A8_WEXP_CF",
    "ZKML_B1_DEV",
    "ZKML_P2C_DEV",
    "ZKML_FWD_HEDGE_CF",
];

/// `Ok` only under the open profile. Reads the profile itself, never through
/// `skel::open_profile_ok`, so no change of the layer gate can widen it.
pub fn open_only_at(p: Profile) -> Result<(), String> {
    if p == Profile::Open {
        Ok(())
    } else {
        Err(format!("the new-design layer runs only under the `open` privacy profile; this run is `{}`", p.name()))
    }
}

/// [`open_only_at`] at the active profile.
pub fn open_only() -> Result<(), String> {
    open_only_at(zkml_reduction::privacy_profile::active())
}

/// A path lifted under the private profiles: (flag, sha of its private test, SIGS row of its kernels).
/// A row is added only at the sha of its recorded D-25E evidence, with its SIGS row.
/// Runtime private rows via `run_row.sh` remain additionally gated by `priv_lifted.tsv` (D-25E).
pub const LIFTED: [(&str, &str, &str); 11] = [
    (
        "ZKML_WIT_DEV",
        "A1 switch-off test sha db075b20ca7a (field_k3: wx_held_zero_secret_d2h_private, wx_tsc1_refusal_holds_by_name_until_recorded_and_lifted); private DEV T-SC1 pair of 2 weight sets by the D-24I checks (i) to (iv), records in A1W STATE and A1GO STATE",
        "sm_90 SASS taint of wx_exp.cu and kattn_api.cu: TAINT_D_PASS mutants=5 at 4bda7768 (A1GO fasr-build5 lanes/A1GO_on/taint/chainD_sm_90_4bda7768.end); the 6 files of that include closure (cuda/wit/wx_exp.cu, cuda/fasr/gl64.cuh, cuda/1to1/kattn_api.cu, cuda/kattn/kattn.h, cuda/kattn/kattn_s1.cu, cuda/kattn/kattn_av.cuh) and src/nvcc_arch.rs have 0 diff lines from 4bda7768 to this tip; build.rs added -DFASR_E3_PTX=1 (re-verified PASS at 3ebdf725310f in READY_T11_C9.txt)",
    ),
    (
        "ZKML_WF_ACC_PRIV",
        "FWDATTN T11 sha 3ebdf725310f (field_k3 + gk_test: wf_acc_priv.rs 6 tests including TwinProbe::new_private fault check; PRIVPAIR x1/x16 EQUAL, copy_probe 0 Secret D2H, T-SC1 pair PASS; READY_T11_C9.txt)",
        "sm_90 SASS taint of a8_add_kernel (cuda/1to1/a8_r4.cu blob c60756c8dd6d + cuda/goldilocks.cuh + cuda/ext_field.cuh): TAINT_PASS branch=0 index=0 guard=0 varlat=0 mutants=4/4 at 3ebdf725310f (READY_T11_C9.txt); Opus A8_ADD_KERNEL_DEC62 PASS (DEC-62 delegated class)",
    ),
    (
        "ZKML_1TO1_A8_WEXP_CF",
        "WIDEXP T11 sha 3ebdf725310f + W9A sha 1abd40f8f9d4 (field_k3 + gk_test: wexp_cf_dev.rs 20 tests incl. 128-bit high-word shifts 16..31 + mutant/corrupt-table controls and structural private cf guard in a8.rs::wide_exp_twin_form; PRIVPAIR x1/x16 EQUAL, copy_probe 0 Secret D2H, T-SC1 pair PASS; READY_T11_C9.txt, READY_W9A_ICACHE_SUB56.txt)",
        "sm_90 SASS taint of a8_wexp_cf_kernel<4,8> (cuda/1to1/a8_wexp.cu blob 1c019b31f4c4, sass_taint.py fab2756b0314c813): TAINT_PASS branch=0 index=0 guard=0 varlat=0 unresolved=0 undecoded=0 100% ELF .text -lineinfo parity, planted secret-branch + secret-index mutants KILLED at 1abd40f8f9d4 (0 CUDA diff to tip; READY_W9A_ICACHE_SUB56.txt); Opus review_w9a_b10fd2d85.txt DEC-62 ELIGIBLE YES (DEC-62 delegated class)",
    ),
    (
        "ZKML_FWD_LAZY_EXP",
        "WIDEXP T11 sha 3ebdf725310f + W9A sha 1abd40f8f9d4 (field_k3: wexp_cf_dev.rs lazy Class::Secret zero-D2H tests; paired with ZKML_WIT_DEV=2 and ZKML_1TO1_A8_WEXP_CF; READY_T11_C9.txt, READY_W9A_ICACHE_SUB56.txt)",
        "zero-kernel lazy host-skip paired with a8_wexp_cf_kernel<4,8> (cuda/1to1/a8_wexp.cu blob 1c019b31f4c4, sass_taint.py fab2756b0314c813 TAINT_PASS 0/0/0/0 + planted branch/index mutants KILLED at 1abd40f8f9d4; DEC-62 delegated class)",
    ),
    (
        "ZKML_P2GPU",
        "P2B/P2K D-25E pack + D-27A (DEC-73) approval (READY_W34_D25E_LIFTS.txt: p2dev_k3 17/17 + sa_k3 6/6 + s2a1_k3 2/2, PRIVPAIR x1/x16 EQUAL with abort plant rc=101, T_SC1_PAIR PASS checks i-iv, quiet ABBA k_witness <0.1% honest delta, half_refused leak eliminated, G-1/G-2 SecretVec unwind scrub closed; Opus review_promote_t11.txt 0 code blockers)",
        "sm_90 SASS taint (TW7 a4b98f5 SIGS live): s2a1::k_witness (cuda/1to1/s2a1_cast.cu blob 189627e9) branch=0 index=6 (named DEC-52/D-27A) guard=0 varlat=0 mutants=3/3; s2p2::k_mr_hist (cuda/1to1/s2p2dev.cu) branch=0 index=1 guard=0 varlat=2 (named DEC-53/D-27A) mutants=1/1; 100% -lineinfo parity",
    ),
    (
        "ZKML_WITDEV",
        "WITDEV L4 D-25E pack + D-27A (READY_W34_D25E_LIFTS.txt: witdev.rs 27/27 + gk_test 25/25, PRIVPAIR x1/x16 EQUAL with abort plant rc=101, T_SC1_PAIR PASS checks i-iv; fixed private refusal text unified; paired with ZKML_WITDEV_HOLD + ZKML_P2GPU + ZKML_WIT_DEV)",
        "sm_90 SASS taint of s2wd::k_cells and s2wd::k_site (cuda/1to1/s2witdev.cu blob 2e17fc32, TW7 a4b98f5 tmax SIGS live): TAINT_PASS branch=0 index=0 guard=0 varlat=0 mutants=3/3, 100% -lineinfo parity; Opus review_witdev_dec62.txt PROMOTE (DEC-62 delegated class)",
    ),
    (
        "ZKML_WITDEV_HOLD",
        "WITDEV L4 hold partner D-25E pack + D-27A (READY_W34_D25E_LIFTS.txt: witdev.rs 27/27 + gk_test 25/25, PRIVPAIR x1/x16 EQUAL, T_SC1_PAIR PASS; requires ZKML_WITDEV + ZKML_P2GPU + ZKML_WIT_DEV via screen_witdev_flags_at; ZKML_WITDEV_B1SKIP stays refused)",
        "device-to-device witness stash paired with s2wd::k_site (cuda/1to1/s2witdev.cu blob 2e17fc32, TAINT_PASS 0/0/0/0 mutants=3/3; DEC-62 delegated class)",
    ),
    (
        "ZKML_B1_DEV",
        "P2C_B1 D-25E pack + D-27A (READY_W34_D25E_LIFTS.txt: p2c_b1.rs 9/9 + gk_test 9/9, PRIVPAIR x1/x16 EQUAL with abort plant rc=101, T_SC1_PAIR PASS checks i-iv; Opus P2CB1_DEC62_ELIGIBLE YES and L1 closed in review_promote_t11.txt; requires ZKML_P2GPU + ZKML_WIT_DEV)",
        "sm_90 SASS taint of p2cb1::k_p2cb1_cells_from_h and k_p2cb1_op_fracs_chk (cuda/1to1/p2c_b1.cu blob 82dfc9eb, SIGS live in TW7 a4b98f5): TAINT_PASS branch=0 index=0 guard=0 varlat=0 mutants=5/5, 100% -lineinfo parity (DEC-62 delegated class)",
    ),
    (
        "ZKML_P2C_DEV",
        "P2C_B1 D-25E pack (READY_W34_D25E_LIFTS.txt: p2c_b1.rs 9/9 + gk_test 9/9, PRIVPAIR x1/x16 EQUAL with abort plant rc=101, T_SC1_PAIR PASS checks i-iv; Opus P2CB1_DEC62_ELIGIBLE YES in review_promote_t11.txt)",
        "sm_90 SASS taint of p2cb1::k_p2cb1_e3_deinterleave and k_p2cb1_mont_to_canon (cuda/1to1/p2c_b1.cu blob 82dfc9eb, SIGS live in TW7 a4b98f5): TAINT_PASS branch=0 index=0 guard=0 varlat=0 mutants=5/5, 100% -lineinfo parity (DEC-62 delegated class)",
    ),
    (
        "ZKML_FWD_HEDGE_CF",
        "W5_FWD_HEDGE sha 19d44d6a0573 (field_k3: fwdm_red.rs fwdm_mlpk_gk D2H copy probe with 3 planted controls, SCRUB_READBACK, 0/1 words or small refusal-kind masks, words[0..2]-only D2H; PRIVPAIR x1/x16 EQUAL + W5 plant abort; 2-weight-set T-SC1 pair PASS; 4-tool compute-sanitizer PASS; Opus review_w5_fwd_hedge_19d44d6a.txt PROMOTE)",
        "sm_90 SASS taint of 13 CF kernels in cuda/1to1/fwdm_mlp.cu (blob 62ab9698b407, SX('den') on fwdm_av_req_cf_kernel, TW8a 657d69d SIGS live): TAINT_PASS 13/13 branch=0 index=0 guard=0 varlat=0 100% lineinfo parity mutants=5/5 (M5_den_branch); DEC-62 delegated class",
    ),
    (
        "ZKML_REQDEV",
        "W5_REQ_PORT sha 4562a38d8323 (field_k3 + gk_test: k3p_req_dev.rs 9/9 + req_dev_k3 3/3 + copy probe + ScrubBuf + ReqHold::finish trim_pool; PRIVPAIR x1/x16 EQUAL + REQDEV plant abort rc=101; T_SC1_PAIR PASS i-iv; 4-tool compute-sanitizer PASS; Opus review_w5_req_port_4562a38d.txt DEC62_REQDEV_ELIGIBLE YES PROMOTE)",
        "sm_90 SASS taint of s2rd::k_rows (rcp64_cf), s2rd::k_witness, s2rd::k_dcols in cuda/1to1/s2a2_reqdev.cu (SIGS live in sass_taint.py): TAINT_PASS 3/3 branch=0 index=0 guard=0 varlat=0 100% lineinfo parity mutants=2/2 (m_req_rows_div, m_req_wit_idx); DEC-62 delegated class",
    ),
];

/// `Ok` when `name` is lifted in `table` (test sha and SIGS row both named) or the profile is open.
/// Any other path under a private profile is refused by name, per path and not per profile.
pub fn private_lift_ok_at(name: &str, p: Profile, table: &[(&str, &str, &str)]) -> Result<(), String> {
    if table.iter().any(|(f, t, s)| *f == name && !t.is_empty() && !s.is_empty()) {
        return Ok(());
    }
    open_only_at(p)
}

/// A set open-only flag under a non-open profile, refused by name unless lifted.
pub fn flag_open_only_at(name: &str, on: bool, p: Profile) -> Result<bool, String> {
    if on {
        private_lift_ok_at(name, p, &LIFTED).map_err(|why| format!("{name} refused: {why}"))?;
    }
    Ok(on)
}

/// The value of the boolean flag `name`; a set flag under a non-open profile
/// panics by name before the path it enables runs.
pub fn flag_open_only(name: &str) -> bool {
    flag_open_only_at(name, zkml_reduction::runtime::flag(name), zkml_reduction::privacy_profile::active())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// The startup screen: the first of the 14 open-only flags that `is_set` reports,
/// under a non-open profile, is refused by name.
pub fn screen_open_only_flags_at(p: Profile, is_set: impl Fn(&str) -> bool) -> Result<(), String> {
    for n in OPEN_ONLY_FLAGS {
        flag_open_only_at(n, is_set(n), p)?;
    }
    screen_witdev_flags_at(p, &is_set)
}

/// The cast witness of a private proof (item L4) runs only held on the device: ZKML_WITDEV and ZKML_WITDEV_HOLD
/// together, with ZKML_P2GPU (the consumer) and ZKML_WIT_DEV (the held exp witness that P2GPU needs). Any other mix of
/// these under a private profile is refused by name, never an inert flag or a silent host form; ZKML_WITDEV_B1SKIP
/// (item L5) stays refused. `ZKML_B1_DEV` likewise requires `ZKML_P2GPU` and `ZKML_WIT_DEV` under private profiles.
/// The text names the profile and the flags, no value.
pub fn screen_witdev_flags_at(p: Profile, is_set: &impl Fn(&str) -> bool) -> Result<(), String> {
    if p == Profile::Open {
        return Ok(());
    }
    let (w, h, b1, b1dev) = (
        is_set("ZKML_WITDEV"),
        is_set("ZKML_WITDEV_HOLD"),
        is_set("ZKML_WITDEV_B1SKIP"),
        is_set("ZKML_B1_DEV"),
    );
    if b1dev && !b1 {
        if !is_set("ZKML_P2GPU") {
            return Err(format!("ZKML_B1_DEV refused: under the `{}` privacy profile ZKML_B1_DEV needs ZKML_P2GPU", p.name()));
        }
        if !is_set("ZKML_WIT_DEV") {
            return Err(format!("ZKML_B1_DEV refused: under the `{}` privacy profile ZKML_B1_DEV needs ZKML_WIT_DEV", p.name()));
        }
    }
    if !w && !h && !b1 {
        return Ok(());
    }
    let why = if b1 {
        Some("ZKML_WITDEV_B1SKIP stays refused")
    } else if w != h {
        Some("ZKML_WITDEV and ZKML_WITDEV_HOLD run together")
    } else if !is_set("ZKML_P2GPU") {
        Some("ZKML_WITDEV_HOLD needs ZKML_P2GPU")
    } else if !is_set("ZKML_WIT_DEV") {
        Some("ZKML_P2GPU needs ZKML_WIT_DEV")
    } else {
        None
    };
    match why {
        Some(why) => Err(format!("ZKML_WITDEV refused: under the `{}` privacy profile the device cast witness runs held only: {why}", p.name())),
        None => Ok(()),
    }
}

/// [`screen_open_only_flags_at`] on the process environment and the active profile.
pub fn screen_open_only_flags() -> Result<(), String> {
    screen_open_only_flags_at(zkml_reduction::privacy_profile::active(), zkml_reduction::runtime::flag)
}

#[cfg(test)]
pub(crate) mod open_only_tests {
    use super::*;

    const PRIVATE: [Profile; 3] = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];

    /// One name: its flag set runs under `open` and is refused by name under every private profile.
    fn refused_by_name(name: &str) {
        assert!(OPEN_ONLY_FLAGS.contains(&name), "{name} is on the open-only list");
        assert_eq!(flag_open_only_at(name, true, Profile::Open), Ok(true), "{name} runs open");
        assert!(screen_open_only_flags_at(Profile::Open, |n| n == name).is_ok(), "{name}: screen passes open");
        for p in PRIVATE {
            let e = flag_open_only_at(name, true, p).expect_err("a set flag is refused");
            assert!(e.starts_with(&format!("{name} refused: ")), "{e}");
            assert!(e.contains(p.name()), "the text names the profile: {e}");
            let s = screen_open_only_flags_at(p, |n| n == name).expect_err("the startup screen refuses it");
            assert_eq!(s, e, "screen and site give 1 text");
            assert_eq!(flag_open_only_at(name, false, p), Ok(false), "{name} unset passes under {}", p.name());
        }
    }

    /// One lifted name: runs under `open` and every private profile when listed in `LIFTED`,
    /// refuses under private profiles if its row is removed (positive control), and enforces
    /// the mix screen when `needs_mix` is true.
    fn lifted_with_removal_control(name: &str, needs_mix: bool) {
        assert!(LIFTED.iter().any(|r| r.0 == name && !r.1.is_empty() && !r.2.is_empty()), "{name} must have a complete LIFTED row");
        assert_eq!(flag_open_only_at(name, true, Profile::Open), Ok(true), "{name} runs open");
        let rest: Vec<_> = LIFTED.iter().copied().filter(|r| r.0 != name).collect();
        for p in PRIVATE {
            assert_eq!(flag_open_only_at(name, true, p), Ok(true), "{name} lifted under {}", p.name());
            assert_eq!(flag_open_only_at(name, false, p), Ok(false), "{name} unset passes under {}", p.name());
            if needs_mix {
                let alone = screen_open_only_flags_at(p, |n| n == name);
                assert!(alone.is_err(), "{name} alone must be refused by the mix screen under {}", p.name());
            } else {
                assert!(screen_open_only_flags_at(p, |n| n == name).is_ok(), "{name} passes screen under {}", p.name());
            }
            let removed = private_lift_ok_at(name, p, &rest);
            assert!(removed.is_err(), "control: removing {name} from LIFTED must restore refusal under {}", p.name());
        }
    }

    #[test]
    fn w0b_reqdev_is_refused_by_name_under_private_profiles() {
        lifted_with_removal_control("ZKML_REQDEV", false);
    }

    #[test]
    fn w0b_portdev_is_refused_by_name_under_private_profiles() {
        refused_by_name("ZKML_PORTDEV");
    }

    #[test]
    fn w0b_wit_dev_is_refused_by_name_until_its_lifted_row_then_runs_alone() {
        if !LIFTED.iter().any(|r| r.0 == "ZKML_WIT_DEV") {
            return refused_by_name("ZKML_WIT_DEV");
        }
        lifted_with_removal_control("ZKML_WIT_DEV", false);
        for p in PRIVATE {
            for other in OPEN_ONLY_FLAGS.iter().filter(|n| !LIFTED.iter().any(|r| r.0 == **n)) {
                let res = screen_open_only_flags_at(p, |n| n == *other);
                assert!(res.is_err(), "{other} stays refused");
            }
        }
    }

    #[test]
    fn w0b_ak3_devtx_is_refused_by_name_under_private_profiles() {
        refused_by_name("ZKML_AK3_DEVTX");
    }

    #[test]
    fn w0b_witdev_is_refused_by_name_under_private_profiles() {
        if LIFTED.iter().any(|r| r.0 == "ZKML_WITDEV") {
            lifted_with_removal_control("ZKML_WITDEV", true);
        } else {
            refused_by_name("ZKML_WITDEV");
        }
    }

    #[test]
    fn w0b_p2gpu_is_refused_by_name_under_private_profiles() {
        if LIFTED.iter().any(|r| r.0 == "ZKML_P2GPU") {
            lifted_with_removal_control("ZKML_P2GPU", false);
        } else {
            refused_by_name("ZKML_P2GPU");
        }
    }

    #[test]
    fn w0b_fwd_lazy_exp_is_refused_by_name_under_private_profiles() {
        if LIFTED.iter().any(|r| r.0 == "ZKML_FWD_LAZY_EXP") {
            lifted_with_removal_control("ZKML_FWD_LAZY_EXP", false);
        } else {
            refused_by_name("ZKML_FWD_LAZY_EXP");
        }
    }

    #[test]
    fn w0b_witdev_b1skip_is_refused_by_name_under_private_profiles() {
        refused_by_name("ZKML_WITDEV_B1SKIP");
    }

    #[test]
    fn w0b_witdev_hold_is_refused_by_name_under_private_profiles() {
        if LIFTED.iter().any(|r| r.0 == "ZKML_WITDEV_HOLD") {
            lifted_with_removal_control("ZKML_WITDEV_HOLD", true);
        } else {
            refused_by_name("ZKML_WITDEV_HOLD");
        }
    }

    /// The 5 flags of the L4 screen, all 32 mixes under each private profile: the open profile passes every mix; a private
    /// profile passes a mix only if it holds none of the 3 L4 flags (any state of the other 2), or exactly the 4 listed ones.
    /// The oracle below is written apart from the screen; the planted weaker screens must each differ from it.
    #[test]
    fn wp_the_witdev_flag_mixes_are_refused_by_name_except_the_listed_one() {
        const F: [&str; 5] = ["ZKML_WITDEV", "ZKML_WITDEV_HOLD", "ZKML_P2GPU", "ZKML_WIT_DEV", "ZKML_WITDEV_B1SKIP"];
        let oracle = |m: u32| {
            let on = |i: usize| m & (1 << i) != 0;
            let l4 = on(0) || on(1) || on(4);
            !l4 || (on(0) && on(1) && on(2) && on(3) && !on(4))
        };
        let set = |m: u32| move |n: &str| F.iter().position(|f| *f == n).map_or(false, |i| m & (1 << i) != 0);
        let (mut passed, mut refused) = (0, 0);
        for p in PRIVATE {
            for m in 0u32..32 {
                let r = screen_witdev_flags_at(p, &set(m));
                assert_eq!(r.is_ok(), oracle(m), "{} mix {m:05b}: {r:?}", p.name());
                match r {
                    Ok(()) => passed += 1,
                    Err(e) => {
                        assert!(e.starts_with("ZKML_WITDEV refused: ") && e.contains(p.name()), "{e}");
                        refused += 1;
                    }
                }
            }
        }
        assert_eq!((passed + refused, passed > 0, refused > 0), (96, true, true), "every mix and profile was checked");
        for m in 0u32..32 {
            assert!(screen_witdev_flags_at(Profile::Open, &set(m)).is_ok(), "open passes the mix {m:05b}");
        }
        // control: each of 4 weaker screens (one rule dropped) differs from the oracle on some mix
        let weaker = |drop: usize, m: u32| {
            let on = |i: usize| m & (1 << i) != 0;
            let (w, h, b1) = (on(0), on(1), on(4));
            if !w && !h && !b1 {
                return true;
            }
            !((b1 && drop != 0) || (w != h && drop != 1) || (!on(2) && drop != 2) || (!on(3) && drop != 3))
        };
        for drop in 0..4 {
            assert!((0u32..32).any(|m| weaker(drop, m) != oracle(m)), "the planted weaker screen {drop} is not seen");
        }
        // the screen of the whole startup list calls it: WITDEV alone is refused whatever the table says
        for p in PRIVATE {
            let res = screen_open_only_flags_at(p, |n| n == "ZKML_WITDEV");
            assert!(res.is_err());
        }
    }

    /// The record row sets ZKML_WIT_DEV=2: the screen reads it through `runtime::flag`, which reads any value but unset, empty
    /// and 0 as set. The text of that reader is pinned, and the screen passes the record mix with the record values.
    #[test]
    fn wp_the_mix_screen_reads_the_record_values_as_set() {
        let rt = include_str!("../../verifier/zkml-reduction/src/runtime.rs");
        let f = rt.split("pub fn flag(name: &str) -> bool {").nth(1).and_then(|r| r.split("\n}\n").next()).expect("runtime::flag body");
        assert!(f.contains("is_some_and(|v| !v.is_empty() && v != \"0\")"), "runtime::flag changed: {f}");
        let record = [("ZKML_WIT_DEV", "2"), ("ZKML_P2GPU", "1"), ("ZKML_WITDEV", "1"), ("ZKML_WITDEV_HOLD", "1")];
        let reads = |v: &str| !v.is_empty() && v != "0";
        let is_set = |n: &str| record.iter().any(|(k, v)| *k == n && reads(v));
        for p in PRIVATE {
            assert!(screen_witdev_flags_at(p, &is_set).is_ok(), "the record mix passes under {}", p.name());
        }
        // controls: ZKML_WIT_DEV=0 reads as unset, and the mix is refused by name
        let off = |n: &str| record.iter().any(|(k, v)| *k == n && reads(if *k == "ZKML_WIT_DEV" { "0" } else { *v }));
        for p in PRIVATE {
            let e = screen_witdev_flags_at(p, &off).expect_err("WIT_DEV=0: refused");
            assert!(e.contains("ZKML_WIT_DEV"), "{e}");
        }
    }

    #[test]
    fn wp_every_flag_not_in_lifted_stays_refused_by_name_under_each_private_profile() {
        const EXPECTED_LIFTED: [&str; 11] = [
            "ZKML_WIT_DEV",
            "ZKML_WF_ACC_PRIV",
            "ZKML_1TO1_A8_WEXP_CF",
            "ZKML_FWD_LAZY_EXP",
            "ZKML_P2GPU",
            "ZKML_WITDEV",
            "ZKML_WITDEV_HOLD",
            "ZKML_B1_DEV",
            "ZKML_P2C_DEV",
            "ZKML_FWD_HEDGE_CF",
            "ZKML_REQDEV",
        ];
        assert_eq!(LIFTED.len(), EXPECTED_LIFTED.len(), "unexpected LIFTED table length: {LIFTED:?}");
        for expected in EXPECTED_LIFTED {
            assert!(
                LIFTED.iter().filter(|r| r.0 == expected && !r.1.is_empty() && !r.2.is_empty()).count() == 1,
                "expected 1 complete row for {expected}: {LIFTED:?}"
            );
        }
        assert!(!LIFTED.iter().any(|r| r.0 == "ZKML_WITDEV_B1SKIP"), "ZKML_WITDEV_B1SKIP must stay refused");
        let (mut refused, mut lifted) = (0, 0);
        for name in OPEN_ONLY_FLAGS {
            let in_table = LIFTED.iter().any(|r| r.0 == name);
            for p in PRIVATE {
                let t = flag_open_only_at(name, true, p);
                if in_table {
                    assert_eq!(t, Ok(true), "{name} lifted under {}", p.name());
                    lifted += 1;
                } else {
                    let e = private_lift_ok_at(name, p, &LIFTED).expect_err("not in the table");
                    assert!(e.contains(p.name()), "{e}");
                    let t = t.expect_err("refused by name");
                    assert!(t.starts_with(&format!("{name} refused: ")), "{t}");
                    refused += 1;
                }
            }
            assert!(private_lift_ok_at(name, Profile::Open, &LIFTED).is_ok());
        }
        let lifted_in_open = OPEN_ONLY_FLAGS.iter().filter(|n| LIFTED.iter().any(|r| r.0 == **n)).count();
        assert_eq!(refused + lifted, 45, "15 flags x 3 private profiles");
        assert_eq!(lifted, 3 * lifted_in_open);
        assert_eq!(refused, 12, "4 unlifted flags x 3 profiles refused: {refused}");
    }

    #[test]
    fn wp_lift_is_per_path_and_needs_its_test_and_sigs_row() {
        let t = [("ZKML_WITDEV", "abc123", "sigs-1")];
        for p in PRIVATE {
            assert!(private_lift_ok_at("ZKML_WITDEV", p, &t).is_ok(), "the listed path is lifted");
            for other in OPEN_ONLY_FLAGS.iter().filter(|n| **n != "ZKML_WITDEV") {
                assert!(private_lift_ok_at(other, p, &t).is_err(), "{other} stays refused");
            }
            // positive control: a row with no test sha, or no SIGS row, lifts nothing
            assert!(private_lift_ok_at("ZKML_WITDEV", p, &[("ZKML_WITDEV", "", "sigs-1")]).is_err());
            assert!(private_lift_ok_at("ZKML_WITDEV", p, &[("ZKML_WITDEV", "abc123", "")]).is_err());
        }
    }

    /// ZKML_SMAXDEV keeps the smax column on the device: open profile only, refused
    /// by name under every private profile (R-201: the guard is `flag_open_only` in
    /// `smax_dev_on`; the source check fails if it is swapped for a bare flag read).
    #[test]
    fn w0b_smaxdev_is_refused_by_name_under_private_and_the_reader_uses_the_guard() {
        let n = "ZKML_SMAXDEV";
        let mut refused = 0;
        for p in PRIVATE {
            let e = flag_open_only_at(n, true, p).expect_err("set under private: refused");
            assert!(e.contains(n) && e.contains("refused"), "{e}");
            assert_eq!(flag_open_only_at(n, false, p), Ok(false), "unset passes {}", p.name());
            refused += 1;
        }
        assert!(refused > 0, "no private profile was checked");
        assert_eq!(flag_open_only_at(n, true, Profile::Open), Ok(true), "open runs it");
        let src = include_str!("gpu1to1/wit_dev.rs");
        let body = src.split("pub fn smax_dev_on() -> bool {").nth(1).and_then(|r| r.split('}').next()).expect("smax_dev_on body");
        assert!(body.contains("flag_open_only(\"ZKML_SMAXDEV\")"), "reader lost its guard: {body}");
        let bare = "pub fn smax_dev_on() -> bool {\n    zkml_reduction::runtime::flag(\"ZKML_SMAXDEV\")\n}";
        let b2 = bare.split("pub fn smax_dev_on() -> bool {").nth(1).and_then(|r| r.split('}').next()).unwrap();
        assert!(!b2.contains("flag_open_only("), "control: a bare read is detected");
    }

    #[test]
    fn w0b_wf_acc_priv_is_refused_by_name_under_private_and_the_reader_uses_the_guard() {
        let n = "ZKML_WF_ACC_PRIV";
        assert!(OPEN_ONLY_FLAGS.contains(&n), "{n} must sit in OPEN_ONLY_FLAGS");
        lifted_with_removal_control(n, false);
        let lifted_row = [(n, "test-sha", "sigs-row")];
        for p in PRIVATE {
            assert!(private_lift_ok_at("ZKML_SMAXDEV", p, &lifted_row).is_err(), "other flags stay refused");
        }
        let src = include_str!("gpu1to1/wf.rs");
        let body = src.split("pub(crate) fn acc_priv_flag() -> bool {").nth(1).and_then(|r| r.split('}').next()).expect("acc_priv_flag body");
        assert!(body.contains("flag_open_only(\"ZKML_WF_ACC_PRIV\")"), "reader lost its guard: {body}");
        let bare = "pub(crate) fn acc_priv_flag() -> bool {\n    zkml_reduction::runtime::flag(\"ZKML_WF_ACC_PRIV\")\n}";
        let b2 = bare.split("pub(crate) fn acc_priv_flag() -> bool {").nth(1).and_then(|r| r.split('}').next()).unwrap();
        assert!(!b2.contains("flag_open_only("), "control: a bare read is detected");
    }

    #[test]
    fn w0b_a8_wexp_cf_is_refused_by_name_under_private_and_in_open_only_list() {
        let n = "ZKML_1TO1_A8_WEXP_CF";
        assert!(OPEN_ONLY_FLAGS.contains(&n), "{n} must sit in OPEN_ONLY_FLAGS");
        lifted_with_removal_control(n, false);
    }

    #[test]
    fn w0b_fwd_hedge_cf_is_refused_by_name_under_private_and_the_reader_uses_the_guard() {
        let n = "ZKML_FWD_HEDGE_CF";
        assert!(OPEN_ONLY_FLAGS.contains(&n), "{n} must sit in OPEN_ONLY_FLAGS");
        lifted_with_removal_control(n, false);
        let lifted_row = [(n, "test-sha", "sigs-row")];
        for p in PRIVATE {
            assert!(private_lift_ok_at("ZKML_SMAXDEV", p, &lifted_row).is_err(), "other flags stay refused");
        }
        let src = include_str!("gpu1to1/fwdmod/hedge_cf.rs");
        let body = src.split("pub fn fwd_hedge_cf_on() -> bool {").nth(1).and_then(|r| r.split('}').next()).expect("fwd_hedge_cf_on body");
        assert!(body.contains("flag_open_only(\"ZKML_FWD_HEDGE_CF\")"), "reader lost its guard: {body}");
        let bare = "pub fn fwd_hedge_cf_on() -> bool {\n    zkml_reduction::runtime::flag(\"ZKML_FWD_HEDGE_CF\")\n}";
        let b2 = bare.split("pub fn fwd_hedge_cf_on() -> bool {").nth(1).and_then(|r| r.split('}').next()).unwrap();
        assert!(!b2.contains("flag_open_only("), "control: a bare read is detected");
    }

    #[test]
    fn w0b_b1_dev_and_p2c_dev_are_refused_by_name_under_private_and_readers_use_guard() {
        let src = include_str!("gpu1to1/p2c_b1.rs");
        let mut checked = 0;
        for (n, fn_sig, needs_mix) in [
            ("ZKML_B1_DEV", "pub fn b1_dev_on() -> bool {", true),
            ("ZKML_P2C_DEV", "pub fn p2c_dev_on() -> bool {", false),
        ] {
            assert!(OPEN_ONLY_FLAGS.contains(&n), "{n} must sit in OPEN_ONLY_FLAGS");
            if LIFTED.iter().any(|r| r.0 == n) {
                lifted_with_removal_control(n, needs_mix);
            } else {
                refused_by_name(n);
            }
            checked += 3;
            let body = src.split(fn_sig).nth(1).and_then(|r| r.split('}').next()).expect("reader body");
            let guard = format!("flag_open_only(\"{n}\")");
            assert!(body.contains(&guard), "{n} reader lost its guard: {body}");
            assert!(!body.replace(&guard, "REMOVED").contains(&guard), "control: removed guard detected");
        }
        // ZKML_B1_DEV mix screen: refused alone under private, passes when paired with ZKML_P2GPU + ZKML_WIT_DEV.
        for p in PRIVATE {
            let alone = screen_witdev_flags_at(p, &|n| n == "ZKML_B1_DEV");
            assert!(alone.is_err(), "B1_DEV alone refused under {}", p.name());
            assert!(
                screen_witdev_flags_at(p, &|n| matches!(n, "ZKML_B1_DEV" | "ZKML_P2GPU" | "ZKML_WIT_DEV")).is_ok(),
                "B1_DEV mix with P2GPU + WIT_DEV passes screen_witdev_flags_at under {}",
                p.name()
            );
        }
        assert_eq!(checked, 6);
    }

    #[test]
    fn w0b_the_list_has_the_15_names_and_nothing_set_passes_every_profile() {
        assert_eq!(OPEN_ONLY_FLAGS.len(), 15);
        let mut v = OPEN_ONLY_FLAGS.to_vec();
        v.sort();
        v.dedup();
        assert_eq!(v.len(), 15, "no repeated name");
        for p in std::iter::once(Profile::Open).chain(PRIVATE) {
            assert!(screen_open_only_flags_at(p, |_| false).is_ok(), "nothing set passes {}", p.name());
        }
    }

    /// (file, guard text, least count): the guard sits at every open-only site.
    const SITES: [(&str, &str, usize); 29] = [
        ("gpu1to1/req_dev.rs", OPEN, 1),
        ("gpu1to1/portdev.rs", OPEN, 1),
        ("gpu1to1/wit_dev.rs", "tsc1_gate(", 3),
        ("gpu1to1/witdev.rs", OPEN, 4),
        ("gpu1to1/witdev.rs", "site_gate_at(p, table)", 1),
        ("skel/full.rs", "wd::site_held(", 1),
        ("skel/full.rs", "if private && hold_ok.is_none() {", 1),
        ("skel/full.rs", "!witdev_on() || crate::v4_route::open_only().is_err()", 1),
        ("skel/full.rs", "wd::refusal_text_at(", 2),
        ("gpu1to1/p2dev.rs", "private_lift_ok_at(\"ZKML_P2GPU\"", 1),
        ("gpu1to1/p2dev.rs", "flag_open_only(\"ZKML_P2GPU\")", 1),
        ("gpu1to1/ak3_layer.rs", "tx::PROFILE_REFUSED", 1),
        ("gpu1to1/a8.rs", "flag_open_only(\"ZKML_FWD_LAZY_EXP\")", 1),
        ("gpu1to1/a8.rs", "flag_open_only(\"ZKML_1TO1_A8_WEXP_CF\")", 2),
        ("gpu1to1/wf.rs", "flag_open_only(\"ZKML_WF_ACC_PRIV\")", 1),
        ("gpu1to1/p2c_b1.rs", "flag_open_only(\"ZKML_B1_DEV\")", 1),
        ("gpu1to1/p2c_b1.rs", "flag_open_only(\"ZKML_P2C_DEV\")", 1),
        ("gpu1to1/fwdmod/hedge_cf.rs", "flag_open_only(\"ZKML_FWD_HEDGE_CF\")", 1),
        ("resident/model/faithful_inference.rs", "hedge_cf::fwd_hedge_cf_on()", 1),
        ("resident/model/sound.rs", "flag_open_only(\"ZKML_FWD_LAZY_EXP\")", 1),
        ("skel/full.rs", "flag_open_only(\"ZKML_WITDEV\")", 1),
        ("skel/full.rs", "flag_open_only(\"ZKML_P2GPU\")", 1),
        ("skel/full.rs", "flag_open_only(\"ZKML_WITDEV_HOLD\")", 1),
        ("skel/full.rs", "flag_open_only(\"ZKML_WITDEV_B1SKIP\")", 1),
        ("resident/model/faithful_inference.rs", OPEN, 1),
        ("gpu1to1/fwdmod/step.rs", OPEN, 1),
        ("resident/model/faithful_inference/fwdmod_hook.rs", OPEN, 1),
        ("gpu1to1/ak3_tx.rs", "privacy_profile::active() == zkml_verifier::profile::Profile::Open", 1),
        ("bin/zkml_prove_to_file.rs", "v4_route::screen_open_only_flags()", 1),
    ];
    const OPEN: &str = "crate::v4_route::open_only()";

    /// No site reads a guarded flag raw: (file, flag names).
    const RAW: [(&str, &[&str]); 8] = [
        ("skel/full.rs", &["ZKML_WITDEV", "ZKML_P2GPU", "ZKML_WITDEV_HOLD", "ZKML_WITDEV_B1SKIP"]),
        ("gpu1to1/p2dev.rs", &["ZKML_P2GPU"]),
        ("gpu1to1/a8.rs", &["ZKML_FWD_LAZY_EXP", "ZKML_1TO1_A8_WEXP_CF"]),
        ("gpu1to1/wf.rs", &["ZKML_WF_ACC_PRIV"]),
        ("gpu1to1/p2c_b1.rs", &["ZKML_B1_DEV", "ZKML_P2C_DEV"]),
        ("gpu1to1/fwdmod/hedge_cf.rs", &["ZKML_FWD_HEDGE_CF"]),
        ("resident/model/faithful_inference.rs", &["ZKML_FWD_HEDGE_CF"]),
        ("resident/model/sound.rs", &["ZKML_FWD_LAZY_EXP"]),
    ];

    fn source(file: &str) -> &'static str {
        match file {
            "gpu1to1/req_dev.rs" => include_str!("gpu1to1/req_dev.rs"),
            "gpu1to1/portdev.rs" => include_str!("gpu1to1/portdev.rs"),
            "gpu1to1/wit_dev.rs" => include_str!("gpu1to1/wit_dev.rs"),
            "gpu1to1/witdev.rs" => include_str!("gpu1to1/witdev.rs"),
            "gpu1to1/p2dev.rs" => include_str!("gpu1to1/p2dev.rs"),
            "gpu1to1/ak3_layer.rs" => include_str!("gpu1to1/ak3_layer.rs"),
            "gpu1to1/ak3_tx.rs" => include_str!("gpu1to1/ak3_tx.rs"),
            "gpu1to1/a8.rs" => include_str!("gpu1to1/a8.rs"),
            "gpu1to1/wf.rs" => include_str!("gpu1to1/wf.rs"),
            "gpu1to1/p2c_b1.rs" => include_str!("gpu1to1/p2c_b1.rs"),
            "gpu1to1/fwdmod/hedge_cf.rs" => include_str!("gpu1to1/fwdmod/hedge_cf.rs"),
            "gpu1to1/fwdmod/step.rs" => include_str!("gpu1to1/fwdmod/step.rs"),
            "resident/model/sound.rs" => include_str!("resident/model/sound.rs"),
            "resident/model/faithful_inference.rs" => include_str!("resident/model/faithful_inference.rs"),
            "resident/model/faithful_inference/fwdmod_hook.rs" => include_str!("resident/model/faithful_inference/fwdmod_hook.rs"),
            "skel/full.rs" => include_str!("skel/full.rs"),
            "bin/zkml_prove_to_file.rs" => include_str!("bin/zkml_prove_to_file.rs"),
            _ => panic!("no source for {file}"),
        }
    }

    /// The scan of every open-only site. `removed` is the positive control: that guard text is
    /// cut from its file first, and the scan must then fail.
    pub(crate) fn scan_open_only_sites(removed: Option<(&str, &str)>) -> Result<(), String> {
        let text = |f: &str| {
            let s = source(f).to_string();
            match removed {
                Some((rf, g)) if rf == f => s.replace(g, "REMOVED"),
                _ => s,
            }
        };
        for (f, g, n) in SITES {
            if text(f).matches(g).count() < n {
                return Err(format!("{f}: the open-only guard `{g}` is gone"));
            }
        }
        for (f, names) in RAW {
            for n in names {
                let bad = format!("runtime::flag(\"{n}\")");
                if text(f).contains(&bad) {
                    return Err(format!("{f}: raw read `{bad}` bypasses the open-only guard"));
                }
            }
        }
        Ok(())
    }

    /// The scan passes on the tree and fails on each site with its guard removed.
    pub(crate) fn scan_open_only_sites_with_control() {
        scan_open_only_sites(None).unwrap_or_else(|e| panic!("{e}"));
        for (f, g, _) in SITES {
            assert!(scan_open_only_sites(Some((f, g))).is_err(), "{f}: the scan cannot see `{g}` removed");
        }
    }

    #[test]
    fn w0b_every_open_only_site_keeps_its_guard_and_the_scan_has_a_positive_control() {
        scan_open_only_sites_with_control();
    }
}

#[cfg(feature = "skel")]
pub fn on() -> bool {
    crate::skel::v4::route::on()
}
#[cfg(not(feature = "skel"))]
pub fn on() -> bool {
    false
}

#[cfg(feature = "skel")]
pub fn claim(kind: &str, point: &[Ext], value: Ext) {
    crate::skel::v4::route::claim(kind, point, value)
}
#[cfg(not(feature = "skel"))]
pub fn claim(_: &str, _: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

#[cfg(feature = "skel")]
pub fn set_layer(l: u32) {
    crate::skel::v4::route::set_layer(l)
}
#[cfg(not(feature = "skel"))]
pub fn set_layer(_: u32) {}

#[cfg(feature = "skel")]
pub fn refuse_private(site: &str) {
    crate::skel::v4::route::refuse_private(site)
}
#[cfg(not(feature = "skel"))]
pub fn refuse_private(_: &str) {}

/// Is the masked weight sum-check route (MSC, private profile) on?
#[cfg(feature = "skel")]
pub fn msc_on() -> bool {
    crate::skel::msc_route::on()
}
#[cfg(not(feature = "skel"))]
pub fn msc_on() -> bool {
    false
}

/// Offset and log size of the oracle-5 slot of a weight kind at the current layer.
#[cfg(feature = "skel")]
pub fn weight_slot(kind: &str, head: Option<(usize, usize)>) -> Option<(u64, u32)> {
    crate::skel::v4::route::weight_slot(kind, head)
}
#[cfg(not(feature = "skel"))]
pub fn weight_slot(_: &str, _: Option<(usize, usize)>) -> Option<(u64, u32)> {
    None
}

/// Private profile at statement version 4: the committed row-scale and logit-row arms go
/// through 11.4 (c2) and erratum E-18 form C (no port Ligero commitment, opening or root absorb).
#[cfg(feature = "skel")]
pub fn c2_on() -> bool {
    on() && zkml_reduction::skel::private_v4()
}
#[cfg(not(feature = "skel"))]
pub fn c2_on() -> bool {
    false
}

/// The wire stand-in of a replaced port commitment (E-18 (1), (4)): 32 zero bytes, the statement's bit.
pub fn c2_zero_commitment(hide: bool) -> zkml_reduction::hash_pcs::LigeroCommitment {
    zkml_reduction::hash_pcs::LigeroCommitment { root: [0u8; 32], hide }
}

/// S1 (E-18 (2)): the row-scale absorb; form C drops the root under [`c2_on`].
pub fn absorb_row_scale_root(
    t: &mut zkml_reduction::transcript::Transcript,
    rows: usize,
    c: &zkml_reduction::hash_pcs::LigeroCommitment,
) {
    if c2_on() {
        t.absorb_bytes(zkml_reduction::committed_rowscale::ROWSCALE_TAG);
        t.absorb_u64s(&[rows as u64]);
    } else {
        zkml_reduction::committed_rowscale::absorb_row_scale_root(t, rows, c);
    }
}

/// Y9 hand-over: the multiplicity column staged for oracle-6 slot `name`
/// (`rowscale_mult`, `logit_limb_mult`), taken once by the lookup that proves it.
/// Keyed by slot name (1 instance per proof), scrubbed when dropped or cleared.
type Mult = Vec<zkml_reduction::goldilocks::Goldilocks>;
thread_local! {
    static STAGED_MULT: std::cell::RefCell<Vec<(&'static str, Mult)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn stage_mult(name: &'static str, m: Mult) {
    STAGED_MULT.with(|c| {
        let mut c = c.borrow_mut();
        assert!(c.iter().all(|(n, _)| *n != name), "STAGED: a second multiplicity column staged for {name}");
        c.push((name, m));
    });
}

/// Takes the column once; `None` if none is staged.
pub fn take_mult(name: &str) -> Option<Mult> {
    STAGED_MULT.with(|c| {
        let mut c = c.borrow_mut();
        let i = c.iter().position(|(n, _)| *n == name)?;
        Some(c.swap_remove(i).1)
    })
}

/// Scrub and drop every staged column (proof end, clear, refusal).
pub fn clear_staged() {
    STAGED_MULT.with(|c| {
        for (_, m) in c.borrow_mut().iter_mut() {
            zkml_reduction::wipe::scrub_vec(m);
        }
        c.borrow_mut().clear();
    });
}

/// Count of columns still staged (the census row: 0 after a proof).
pub fn staged_count() -> usize {
    STAGED_MULT.with(|c| c.borrow().len())
}

/// 1 single claim on an oracle-6 multiplicity slot (`rowscale_mult`, `logit_limb_mult`).
#[cfg(feature = "skel")]
pub fn claim6(slot: &str, point: &[Ext], value: Ext) {
    crate::skel::v4::route::claim6(slot, point, value)
}
#[cfg(not(feature = "skel"))]
pub fn claim6(_: &str, _: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

/// Offset and log size of a named oracle-6 slot of the layout (`g_*`, `tgt`, `drms_dot_*`).
#[cfg(feature = "skel")]
pub fn slot6(name: &str) -> Option<(u64, u32)> {
    crate::skel::v4::route::slot6(name)
}
#[cfg(not(feature = "skel"))]
pub fn slot6(_: &str) -> Option<(u64, u32)> {
    None
}

/// A port joined opening as its (c2) linear claim (`rowscale` or `logit`), from the prover's `(z*, y)`.
#[cfg(feature = "skel")]
pub fn c2_joined(which: &str, point: &[Ext], value: Ext) {
    crate::skel::v4::c2::joined(which, point, value).unwrap_or_else(|e| panic!("statement version 4: {e}"))
}
#[cfg(not(feature = "skel"))]
pub fn c2_joined(_: &str, _: &[Ext], _: Ext) {
    unreachable!("version 4 routing needs the skel feature")
}

/// The version-4 guard of the private profile's secret-derived layer values (exp, casts, requant):
/// the new-design layer (`full,c2p`) under the layer gate, its C2' openings in mode 7, and the
/// weight sum-checks in MSC form D. `None` when all hold; else the refusal names the part that is off.
pub fn v4_private_path_refusal(full_c2p: bool, layer_ok: Result<(), String>, mode: u8, msc: bool) -> Option<String> {
    let mode7 = zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    let why = if !full_c2p {
        "the new-design layer (design full,c2p) is off".to_string()
    } else if let Err(e) = layer_ok {
        format!("the layer gate refuses: {e}")
    } else if mode != mode7 {
        format!("the layer's C2' openings are mode {mode}, not mode {mode7}")
    } else if !msc {
        "the weight sum-checks are not in MSC form D".to_string()
    } else {
        return None;
    };
    Some(format!("REFUSED: private weights at statement version 4 need the new-design layer path (full,c2p, C2' mode 7, MSC form D): {why}"))
}

/// [`v4_private_path_refusal`] on this run's state.
pub fn v4_private_path() -> Result<(), String> {
    let st = zkml_reduction::skel::stages();
    match v4_private_path_refusal(
        st.full && st.c2p,
        zkml_reduction::skel::layer_profile_ok(),
        zkml_reduction::skel::c2p_mode(),
        msc_on(),
    ) {
        None => Ok(()),
        Some(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::v4_private_path_refusal as refusal;
    use zkml_reduction::fasr_next::c2p_verify::verify::{MODE_H1K3E, MODE_OPEN};

    #[test]
    fn the_v4_private_path_guard_refuses_by_name_when_a_part_is_off() {
        assert_eq!(refusal(true, Ok(()), MODE_H1K3E, true), None, "all parts on");
        let cases = [
            (refusal(false, Ok(()), MODE_H1K3E, true), "design full,c2p"),
            (refusal(true, Err("profile".into()), MODE_H1K3E, true), "layer gate refuses"),
            (refusal(true, Ok(()), MODE_OPEN, true), "not mode 7"),
            (refusal(true, Ok(()), MODE_H1K3E, false), "MSC form D"),
        ];
        for (r, part) in cases {
            let e = r.expect("refused");
            assert!(e.starts_with("REFUSED: private weights at statement version 4 need the new-design layer path"), "{e}");
            assert!(e.contains(part), "{part}: {e}");
        }
    }
    #[test]
    fn a_staged_multiplicity_column_is_taken_once_and_clear_empties_the_stash() {
        use super::{clear_staged, stage_mult, staged_count, take_mult};
        use zkml_reduction::goldilocks::Goldilocks as B;
        clear_staged();
        stage_mult("rowscale_mult", vec![B::from(3u64); 4]);
        stage_mult("logit_limb_mult", vec![B::from(5u64); 2]);
        assert_eq!(staged_count(), 2);
        assert_eq!(take_mult("logit_limb_mult"), Some(vec![B::from(5u64); 2]));
        assert_eq!(take_mult("logit_limb_mult"), None, "a column is taken once");
        assert_eq!(staged_count(), 1);
        clear_staged();
        assert_eq!(staged_count(), 0);
        assert_eq!(take_mult("rowscale_mult"), None);
    }

    #[test]
    #[should_panic(expected = "a second multiplicity column")]
    fn a_second_column_for_one_slot_is_refused() {
        use zkml_reduction::goldilocks::Goldilocks as B;
        super::clear_staged();
        super::stage_mult("rowscale_mult", vec![B::from(1u64)]);
        super::stage_mult("rowscale_mult", vec![B::from(1u64)]);
    }
}
