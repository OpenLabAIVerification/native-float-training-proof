//! **THE 1:1 GPU PORT.**
//!
//! A twin is a device version of one host function, with the same inputs and the
//! same output type. The host function stays the oracle and the fallback. Each
//! twin sits behind one hook line in a shared file and one flag (`flags.rs`)
//! (off by default), so with every flag off the prover is the pin, byte for byte.
//!
//! Layout: `core`, `flags`, `trace`, `model`, `edges` are ungated, so the host
//! models and their tests build on every machine. The device modules are
//! `cfg(feature = "cuda_kernels")`. The device tests are
//! `cfg(all(test, feature = "cuda_kernels"))`. Extension values follow
//! `goldilocks::Ext` (GF(p^2), or GF(p^3) in a field_k3 build).

pub mod core;
// Edge vectors and the twin tests are written for GF(p^2) only.
#[cfg(not(feature = "field_k3"))]
pub mod edges;
pub mod flags;
pub mod wexp_cf;
// GPURES interfaces: host-only types, no device code (GR-1).
pub mod gpures;
pub mod fwdmod;
pub mod model;
pub mod residency;
pub mod trace;
pub mod wf_codes;

#[cfg(feature = "cuda_kernels")]
pub mod mirror;

// K modules: kernels and engines.
#[cfg(feature = "cuda_kernels")]
pub mod k1;
#[cfg(feature = "cuda_kernels")]
pub mod k1_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod portdev;
#[cfg(feature = "cuda_kernels")]
pub mod k2;
#[cfg(feature = "cuda_kernels")]
pub mod k2_ffi;
#[cfg(feature = "cuda_kernels")]
pub(crate) mod k2_test_hooks;
#[cfg(feature = "cuda_kernels")]
pub mod k3;
#[cfg(feature = "cuda_kernels")]
pub mod k3_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod k4;
#[cfg(feature = "cuda_kernels")]
pub mod k4_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod k5;
#[cfg(feature = "cuda_kernels")]
pub mod k5_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod k6;
#[cfg(feature = "cuda_kernels")]
pub mod k6_ffi;

// A modules: argument twins.
#[cfg(feature = "cuda_kernels")]
pub mod a1a;
#[cfg(feature = "cuda_kernels")]
pub mod a1a_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a1b;
#[cfg(feature = "cuda_kernels")]
pub mod a1b_ffi;
// The A1b deltas leaf, in its own files.
#[cfg(feature = "cuda_kernels")]
pub mod a1b_deltas;
#[cfg(feature = "cuda_kernels")]
pub mod a1c;
#[cfg(feature = "cuda_kernels")]
pub mod a1c_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a2a;
#[cfg(feature = "cuda_kernels")]
pub mod a2a_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a2b;
#[cfg(feature = "cuda_kernels")]
pub mod a2b_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a2c;
#[cfg(feature = "cuda_kernels")]
pub mod a2c_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a3;
#[cfg(feature = "cuda_kernels")]
pub mod a3_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a4;
#[cfg(feature = "cuda_kernels")]
pub mod a4_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a5;
#[cfg(feature = "cuda_kernels")]
pub mod a5_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a6;
#[cfg(feature = "cuda_kernels")]
pub mod a6_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a7;
#[cfg(feature = "cuda_kernels")]
pub mod a7_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod a8;
#[cfg(feature = "cuda_kernels")]
pub mod a8_ffi;
// Witness-forward twins (the hedge scan; ZKML_1TO1_WF).
#[cfg(feature = "cuda_kernels")]
pub mod wf;
#[cfg(feature = "cuda_kernels")]
pub mod wf_ffi;
// FWD5: device requant of the attention heads (ZKML_FWD5_REQ).
#[cfg(feature = "cuda_kernels")]
pub mod fwd5;

// Exact-cast twins of the new design (not wired into the proof).
#[cfg(feature = "cuda_kernels")]
pub mod s2a1;
#[cfg(feature = "cuda_kernels")]
pub mod s2a1_ffi;

// Form-H requant witness twin (not wired into the proof).
#[cfg(feature = "cuda_kernels")]
pub mod s2a2;
#[cfg(feature = "cuda_kernels")]
pub mod s2a2_ffi;
// LogUp* wide-exp twin of the new design (not wired into the proof).
#[cfg(feature = "cuda_kernels")]
pub mod s2a3;
#[cfg(feature = "cuda_kernels")]
pub mod s2a3_ffi;
// K-ATTN: exact attention witness and av from E4M3 codes (not wired).
#[cfg(feature = "cuda_kernels")]
pub mod kattn;
#[cfg(feature = "cuda_kernels")]
pub mod kattn_ffi;
// GF(p^3) engine for the new arguments (wired only by ak3_layer, ZKML_C3_DEV).
#[cfg(feature = "cuda_kernels")]
pub mod ak3;
#[cfg(feature = "cuda_kernels")]
pub mod ak3_ffi;
#[cfg(feature = "cuda_kernels")]
pub mod ak3_mem;
// GPURES GR-2: the port transcript t on the device (not wired into PROVE).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub mod txs;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub mod txs_ffi;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/txs_k3.rs"]
mod txs_tests;
// T-SC1 launch-list record and the proof-pair compare (no CUDA).
pub mod tsc1_cmp;
#[cfg(test)]
#[path = "tests/tsc1_cmp_oracle.rs"]
mod tsc1_cmp_oracle;
// WX: the P2 exp witness on the device (ZKML_WIT_DEV, same bytes).
#[cfg(all(feature = "cuda_kernels", any(test, feature = "skel")))]
pub mod wit_dev;
// Cast witness {w, code} on the device (lane WITDEV, ZKML_WITDEV).
#[cfg(feature = "cuda_kernels")]
pub mod witdev;
// B1 witness and mlp.h cast DS at statement version 4 (lane AK3B1; not wired).
#[cfg(feature = "cuda_kernels")]
pub mod ak3_b1;
#[cfg(feature = "cuda_kernels")]
pub mod ak3_b1_ffi;
// Staged k = 3 device prover of the new arguments (skel path and AK3 tests).
#[cfg(all(feature = "cuda_kernels", any(test, feature = "skel")))]
pub mod ak3_layer;
// REQDEV: the requant witness built and kept on the device (ZKML_REQDEV).
#[cfg(all(feature = "cuda_kernels", any(test, feature = "skel")))]
pub mod req_dev;
// P2GPU: cast limbs and atoms of the layer prover from the exact-cast witness twin.
#[cfg(all(feature = "cuda_kernels", any(test, feature = "skel")))]
pub mod p2dev;
#[cfg(all(feature = "cuda_kernels", any(test, feature = "skel")))]
pub(crate) mod p2dev_test_hooks;
// Streamed fraction tree (lane E1) as an engine entry next to dev_ft_by.
#[cfg(all(feature = "cuda_kernels", any(test, feature = "skel")))]
pub mod e1_ft;
// Constant-flow GPU form-B1 mlp.h staging and P2C device cells (ZKML_B1_DEV, ZKML_P2C_DEV).
pub mod p2c_b1;
#[cfg(test)]
#[path = "tests/p2c_b1.rs"]
mod p2c_b1_tests;

#[cfg(all(test, feature = "cuda_kernels", not(feature = "field_k3")))]
pub mod tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/ak3_mem_k3.rs"]
mod ak3_mem_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/p2dev_k3.rs"]
mod p2dev_k3_tests; #[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))] #[path = "tests/p2dev_sa_k3.rs"] mod p2dev_sa_k3_tests; #[cfg(all(test, feature = "cuda_kernels"))] #[path = "tests/privfix1_sa.rs"] mod privfix1_sa_tests;
#[cfg(all(test, feature = "cuda_kernels"))]
#[path = "tests/privfix1.rs"]
mod privfix1_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/wit_dev.rs"]
mod wit_dev_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/wit_dev_oracle.rs"]
mod wit_dev_oracle_tests;
// A1 F-1: the AK3 forgery and scratch tests at field_k3 (the other tests of the file stay not(field_k3) until M2 wave 1).
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/ak3.rs"]
#[allow(dead_code, unused_imports)]
mod ak3_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[path = "tests/k3p_req_dev.rs"]
mod k3p_req_dev_tests;
// The exact-cast twin suite (tables, KATs, witness, refusals) at field_k3: the kernels are field-free, the file is unchanged.
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/s2a1.rs"]
mod s2a1_k3_tests;
#[cfg(all(test, feature = "cuda_kernels"))]
#[path = "tests/wf_acc_priv.rs"]
mod wf_acc_priv_tests;
#[cfg(all(test, feature = "cuda_kernels"))]
#[path = "tests/ak3_b1_gate.rs"]
mod ak3_b1_tests;
#[cfg(all(test, feature = "cuda_kernels"))]
#[path = "tests/ak3_fold.rs"]
mod ak3_fold_tests;
#[cfg(all(test, feature = "cuda_kernels"))]
#[path = "tests/witdev.rs"]
mod witdev_tests;
// Device tests of the GF(p^2) `tests` module that also build at field_k3.
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/devtx.rs"]
mod devtx_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/kattn.rs"]
mod kattn_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/req_dev.rs"]
mod req_dev_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/fwdm_red.rs"]
mod fwdm_red_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/wf.rs"]
mod wf_k3_tests;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
#[path = "tests/fwd5.rs"]
mod fwd5_k3_tests;
// Device tests of the cf wide exp (both field builds).
#[cfg(all(test, feature = "cuda_kernels"))]
#[path = "tests/wexp_cf_dev.rs"]
mod wexp_cf_dev_tests;

/// A hook with no transcript argument. `$call` returns `Option<T>`; `None`
/// runs the host path. The flag check is here, so a twin cannot bypass the
/// off-by-default rule. Without `cuda_kernels` the hook is `None` and `$call`
/// is not compiled.
#[macro_export]
macro_rules! gpu1to1_hook {
    ($wp:ident, $label:literal, $call:expr) => {{
        $crate::gpu1to1::trace::mark_label($label);
        #[cfg(feature = "cuda_kernels")]
        let __r = if $crate::gpu1to1::flags::on($crate::gpu1to1::flags::Wp::$wp) { $call } else { None };
        #[cfg(not(feature = "cuda_kernels"))]
        let __r = None;
        __r
    }};
}

/// A hook for a call that takes `&mut Transcript`. A twin that returns `None`
/// after it wrote the transcript would change the proof, so the digest check
/// below fails closed.
#[macro_export]
macro_rules! gpu1to1_hook_t {
    ($wp:ident, $label:literal, $t:expr, $call:expr) => {{
        $crate::gpu1to1::trace::mark($label, &*$t);
        #[cfg(feature = "cuda_kernels")]
        let __r = if $crate::gpu1to1::flags::on($crate::gpu1to1::flags::Wp::$wp) {
            let __d0 = $t.digest();
            let __r = $call;
            if __r.is_none() {
                assert_eq!(__d0, $t.digest(), "gpu1to1 hook {} wrote the transcript, then fell back", $label);
            }
            __r
        } else {
            None
        };
        #[cfg(not(feature = "cuda_kernels"))]
        let __r = None;
        __r
    }};
}

/// The text of a named abort under hiding: names and codes only, never a value.
#[cfg(feature = "cuda_kernels")]
pub(crate) fn hiding_abort_text(site: &str, why: &str) -> String {
    format!("[1TO1-ABORT] {site} under hiding: {why}; no host fallback")
}

/// A twin that fails under hiding aborts by name: the host form would read the secret.
#[cfg(feature = "cuda_kernels")]
pub(crate) fn hiding_abort(site: &str, why: &str) -> ! {
    panic!("{}", hiding_abort_text(site, why))
}
