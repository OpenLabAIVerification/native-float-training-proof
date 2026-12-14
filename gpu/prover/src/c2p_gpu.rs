//! C2' prover on the GPU (`cuda/c2p`, lane B1): commit of a base commitment
//! and 1 batched opening of a layer's commitments with 1 shared tail (spec
//! v1.3.2 10.5-10.7), byte-equal to the CPU reference
//! `zkml_reduction::fasr_next::c2p::pcs` for the same seed and transcript.
//!
//! * The Fiat-Shamir chain stays on the host: the device driver calls back
//!   into the caller's [`FsChain`] for every absorb, challenge and index, in
//!   the T1-T11 order (the device transcript is cut, Z101 (4)).
//! * Salts, H1 pads and ZK mask cells come from a per-proof seed that lives
//!   on the device only ([`GpuSeed`]); never from the transcript.
//! * Cells go in cell order (the prover's column slots); the device builds
//!   the rows, so there is no host transpose.
//! * Hiding modes follow `CommitCfg`: mode 3 (`zk`) and mode 7 (`zk` and
//!   `zk_e`: 2,048 pads per data row, the E-cell mask of
//!   [`GpuCommitment::commit_zk_mask_e`]); mode 3 stays the mode in force
//!   (spec 10.21 rule 2). The floors and the K = 1 refusal are C3's.
//! * OOD must be 0 (the settled point); other `Params` only in tests.
//! * Commitments go in ascending `oracle` order (spec 10.7 T1); others refused.
//! * 1 host thread at a time: the library has lazy globals and test knobs.
//! * Secret device buffers (rows, pads, mask, codewords, tables) are zeroed
//!   at free and when an error unwinds (R-SC3); the seed is zeroed at drop.
//! * The given-seed constructor and the device-upload helper exist only with
//!   the `c2p_test_seed` feature (byte gates); a proof build never has it.

use std::ffi::{c_void, CStr};
use std::marker::PhantomData;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{tags, Claim, CommitCfg, CommitmentRef, Shape};
use zkml_reduction::fasr_next::field::{canon, ChallengeField};
use zkml_reduction::fasr_next::fs::{FsChain, Tag};
use zkml_reduction::goldilocks::Goldilocks as Base;

// `commit_slots` reads `Base` slices as raw words (arkworks Montgomery form).
const _: () = assert!(std::mem::size_of::<Base>() == 8 && std::mem::align_of::<Base>() == 8);

/// 1 run of cells for [`GpuCommitment::commit_slots`]: `cells` start at cell
/// `offset`.
pub struct Slot<'a> {
    pub offset: u64,
    pub cells: &'a [Base],
}

#[repr(C)]
struct ClaimC {
    x: u32,
    log_size: u32,
    offset: u64,
    point: *const u64,
    npoint: u64,
    value: [u64; 3],
}

#[repr(C)]
struct LinTermC {
    x: u32,
    log_size: u32,
    offset: u64,
    point: *const u64,
    npoint: u64,
    coef: [u64; 3],
}

#[repr(C)]
struct LinClaimC {
    terms: *const LinTermC,
    nterms: u64,
    value: [u64; 3],
}

/// Label field of the proof-end opening `O_end` (spec v1.4.3 11.4 (d)):
/// opening index 1 in bits 16-31, layer field 0. Commit oracles 5 (model),
/// 6 (boundary), 8 (`OR14_in`), 9 (`OR14_out`), 10 (tail) with
/// `CommitCfg.layer = END_LAYER`; the mask is oracle 7 (2-oracle) or 15 (ext).
pub const END_LAYER: u32 = 0x0001_0000;
pub const ORACLE_MODEL: u32 = 5;
pub const ORACLE_BOUNDARY: u32 = 6;
pub const ORACLE_END_MASK: u32 = 7;
pub const ORACLE_OPT_IN: u32 = 8;
pub const ORACLE_OPT_OUT: u32 = 9;
pub const ORACLE_TAIL: u32 = 10;
pub const ORACLE_END_MASK_EXT: u32 = 15;
const END_MASK_EXT_LAYER: u32 = END_LAYER | ORACLE_END_MASK_EXT;

/// Label field of the head-backward opening (spec v2.6 6.1): opening index
/// 2. Data oracle 11 (`O_head_bwd`, [`HEAD_SHAPE`]) and its mask 12, mode 7
/// only; base domains `0xC200_000B`, `0xC200_020C`, tails `0xC201_0200 | i`.
pub const HEAD_LAYER: u32 = 0x0002_0000;
pub const ORACLE_HEAD_BWD: u32 = 11;
pub const ORACLE_HEAD_MASK: u32 = 12;
pub const HEAD_SHAPE: Shape = Shape { log_n: 26, log_m: 6 };
/// Commit config of oracle 11.
pub const HEAD_CFG: CommitCfg = CommitCfg { layer: HEAD_LAYER, oracle: ORACLE_HEAD_BWD, salted: true, zk: true, zk_e: true };

/// Pad coefficients per data row for `(mode, oracle)`: `2^19` for oracles 5, 8, 9 in mode 7.
pub fn pad_coeffs_of(mode: u8, oracle: u32) -> usize {
    zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_of(mode, oracle)
}

/// Z-L0 (d') budget: the most openings `Q` of 1 commitment of `oracle` with
/// `A' = P/8 >= t0 Q + 3 (Q - 1) + 1` (worst case `Q* = t0 Q` leaves).
pub fn zl0_max_openings(mode: u8, oracle: u32) -> usize {
    let a = pad_coeffs_of(mode, oracle) / 8;
    (a + 2) / (Params::SETTLED.t0() as usize + 3)
}

/// A term of a linear claim of `O_end` (spec 11.6 (b)) on commitment `x`.
#[derive(Clone, Debug)]
pub struct LinTerm<E> {
    pub x: usize,
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<E>,
    pub coef: E,
}

/// `sum_terms coef * MLE(slot)(point) = value`: at least 2 terms, none on
/// the mask, no repeated (oracle, slot, point).
#[derive(Clone, Debug)]
pub struct LinClaim<E> {
    pub terms: Vec<LinTerm<E>>,
    pub value: E,
}

/// The registered proof-end layout `PE(1, 4096, 16)` (spec v1.4.3 11.4 (a)-(c)).
pub mod pe {
    /// 1 slot of oracle 5 or 6: cells `[offset, offset + 2^log_size)`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PeSlot {
        pub oracle: u32,
        pub name: String,
        pub offset: u64,
        pub log_size: u32,
    }
    /// `(log_n, log_m)` of oracles 5, 6 and the mode-7 mask 7 (in E cells).
    pub const MODEL: (u32, u32) = (31, 6);
    pub const BOUNDARY: (u32, u32) = (24, 3);
    pub const MASK: (u32, u32) = (26, 1);
    pub const LAYERS: u32 = 16;
    /// First cell of the mode-7 pad slot (2,048 pads per row).
    pub fn pad_start(oracle: u32, (log_n, log_m): (u32, u32)) -> u64 {
        (1u64 << log_n) - ((zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(oracle) as u64) << log_m)
    }
    /// Every slot of oracles 5 and 6 in ascending offset.
    pub fn slots() -> Vec<PeSlot> {
        let mut v = Vec::new();
        let mut put = |oracle: u32, name: String, offset: u64, log_size: u32| v.push(PeSlot { oracle, name, offset, log_size });
        put(5, "embedding".into(), 0, 28);
        put(5, "unembedding".into(), 1 << 28, 28);
        for l in 0..LAYERS as u64 {
            for (j, n) in ["gate", "up", "down"].iter().enumerate() {
                put(5, format!("{n}_{l}"), (1u64 << 29) + (3 * l + j as u64) * (1 << 24), 24);
            }
        }
        for l in 0..LAYERS as u64 {
            for (j, n) in ["wq", "wo"].iter().enumerate() {
                put(5, format!("{n}_{l}"), 1_342_177_280 + (2 * l + j as u64) * (1 << 22), 22);
            }
        }
        for l in 0..LAYERS as u64 {
            for (j, n) in ["wk", "wv"].iter().enumerate() {
                put(5, format!("{n}_{l}"), 1_476_395_008 + (2 * l + j as u64) * (1 << 20), 20);
            }
        }
        put(6, "x0".into(), 0, 23);
        put(6, "rowscale_mult".into(), 8_388_608, 19);
        put(6, "msc".into(), 8_912_896, 18);
        for j in 0..5u64 {
            put(6, format!("logit_col_{j}"), 9_175_040 + (j << 17), 17);
        }
        put(6, "logit_limb_mult".into(), 9_830_400, 15);
        for r in 0..(2 * LAYERS as u64 + 1) {
            put(6, format!("rowscale_vec_{r}"), 9_863_168 + (r << 12), 12);
        }
        v
    }
    /// Device slots of 1 oracle from the caller's resident tensors: `f(name)`
    /// gives the device words of a slot (at most `2^log_size`; the rest of
    /// the slot is 0), or `None` for an unused slot (all 0).
    pub fn dev_slots(
        oracle: u32,
        mut f: impl FnMut(&str) -> Option<(*const u64, u64)>,
    ) -> Result<Vec<super::DevSlot>, super::GpuError> {
        let mut out = Vec::new();
        for s in slots().into_iter().filter(|s| s.oracle == oracle) {
            if let Some((ptr, len)) = f(&s.name) {
                if len > 1u64 << s.log_size {
                    return Err(super::GpuError::Refused(format!("slot {} longer than its size", s.name)));
                }
                if len > 0 {
                    out.push(super::DevSlot { offset: s.offset, ptr, len });
                }
            }
        }
        Ok(out)
    }
}

/// 1 run of resident device cells for [`GpuCommitment::commit_dev_slots`].
#[derive(Clone, Copy, Debug)]
pub struct DevSlot {
    pub offset: u64,
    pub ptr: *const u64,
    pub len: u64,
}

#[repr(C)]
struct ParamsC {
    rate0: u32,
    rate_tail: u32,
    fold: u32,
    final_log: u32,
    sec_bits: u32,
    ood: u32,
    t0: u32,
    t_tail: u32,
}

#[repr(C)]
struct TrC {
    ctx: *mut c_void,
    absorb: extern "C" fn(*mut c_void, u32, *const u8, usize) -> i32,
    challenge: extern "C" fn(*mut c_void, u32, *mut u64) -> i32,
    index: extern "C" fn(*mut c_void, u32, u64, *mut u64) -> i32,
}

unsafe extern "C" {
    fn c2p_gpu_last_error() -> *const c_char;
    fn c2p_gpu_seed_os(out: *mut *mut c_void) -> i32;
    #[cfg(feature = "leak_gate_seed")]
    fn c2p_gpu_seed_leak_gate(bytes32: *mut u8, out: *mut *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_seed_bytes(bytes32: *mut u8, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_seed_free(s: *mut c_void);
    fn c2p_gpu_seed_wipe(s: *mut c_void) -> i32;
    fn c2p_gpu_msc_masks(seed: *const c_void, inst: u32, k: u32, out: *mut u64) -> i32;
    fn c2p_gpu_slot_new(cells: u64, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_slot_msc_scatter(
        seed: *const c_void,
        slot: *mut c_void,
        space: u32,
        inst: u32,
        n_rounds: u32,
        deg: *const u32,
        base: *const u32,
    ) -> i32;
    fn c2p_gpu_slot_ftbl_scatter(seed: *const c_void, slot: *mut c_void, space: u32, f: u32, k: u32, frame: u32) -> i32;
    fn c2p_gpu_slot_scal_scatter(seed: *const c_void, slot: *mut c_void, space: u32, q0: u32, nq: u32, base: u32) -> i32;
    fn c2p_gpu_slot_scal_masked_final(slot: *const c_void, base: u32, q0: u32, nq: u32, v: *const u64, r_t: *const u64, a: *mut u64) -> i32;
    fn c2p_gpu_slot_borrow(ptr: *mut u64, cells: u64, out: *mut *mut c_void) -> i32;
    fn c2p_gpu_slot_zero(slot: *mut c_void) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_slot_write_for_test(slot: *mut c_void, off: u64, inp: *const u64, n: u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_slot_read_for_test(slot: *mut c_void, out: *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_d2h_count() -> u64;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_d2h_count_thread() -> u64;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_slot_dev_ptr(slot: *mut c_void) -> *mut u64;
    fn c2p_gpu_slot_free(slot: *mut c_void);
    fn c2p_gpu_msc_masks_in(seed: *const c_void, space: u32, inst: u32, c0: u64, n: u64, out: *mut u64) -> i32;
    fn c2p_gpu_scal_words(seed: *const c_void, space: u32, q0: u32, nq: u32, out: *mut u64) -> i32;
    fn c2p_gpu_msc_masks_dev(seed: *const c_void, space: u32, inst: u32, c0: u64, n: u64, out: *mut *mut u64) -> i32;
    fn c2p_gpu_secdev_free(p: *mut u64, n: u64);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_secdev_read_for_test(p: *const u64, n: u64, out: *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_secdev_nz_for_test(p: *const u64, n: u64, out: *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_secdev_xor_word_for_test(p: *mut u64, n: u64, idx: u64, x: u64) -> i32;
    fn c2p_gpu_commit(
        seed: *const c_void,
        cells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_dev(
        seed: *const c_void,
        dcells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_drop_rows(h: *mut c_void) -> i32;
    fn c2p_gpu_commit_restore(
        h: *mut c_void,
        cells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
    ) -> i32;
    fn c2p_gpu_commit_restore_dev(
        h: *mut c_void,
        dcells: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
    ) -> i32;
    fn c2p_gpu_commit_restore_slots(
        h: *mut c_void,
        nslots: u64,
        ptr: *const *const u64,
        off: *const u64,
        len: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
    ) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_upload(h: *const u64, n: usize, d: *mut *mut u64) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_free(d: *mut u64);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_dcache_plant(bytes: usize) -> i32;
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_test_pin_ring_alloc(bytes: usize) -> i32;
    fn c2p_gpu_commit_zk_mask(
        seed: *const c_void,
        ell_max: u32,
        layer: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_zk_mask_e(
        seed: *const c_void,
        ell_max: u32,
        layer: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_slots(
        seed: *const c_void,
        nslots: u64,
        ptr: *const *const u64,
        off: *const u64,
        len: *const u64,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_commit_dev_slots(
        seed: *const c_void,
        nslots: u64,
        ptr: *const *const u64,
        off: *const u64,
        len: *const u64,
        mont: u32,
        log_n: u32,
        log_m: u32,
        layer: u32,
        oracle: u32,
        salted: u32,
        zk: u32,
        zk_e: u32,
        rate0: u32,
        root: *mut u8,
        out: *mut *mut c_void,
    ) -> i32;
    fn c2p_gpu_open_lin(
        coms: *const *mut c_void,
        k: usize,
        claims: *const ClaimC,
        nclaims: usize,
        lin: *const LinClaimC,
        nlin: usize,
        p: *const ParamsC,
        tr: TrC,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn c2p_gpu_prefix(
        coms: *const *mut c_void,
        k: usize,
        claims: *const ClaimC,
        nclaims: usize,
        p: *const ParamsC,
        tr: TrC,
        spill: u32,
        out_prefix: *mut *mut c_void,
        wire: *mut *mut u8,
        wire_len: *mut usize,
    ) -> i32;
    fn c2p_gpu_prefix_rest(
        prefix: *mut c_void,
        coms: *const *mut c_void,
        k: usize,
        tr: TrC,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn c2p_gpu_prefix_free(prefix: *mut c_void);
    fn c2p_gpu_group_end_begin(prefixes: *const *mut c_void, n: usize, tr: TrC, out_ge: *mut *mut c_void) -> i32;
    fn c2p_gpu_group_end_base(ge: *mut c_void, s: usize, coms: *const *mut c_void, k: usize) -> i32;
    fn c2p_gpu_group_end_finish(ge: *mut c_void, tr: TrC, out: *mut *mut u8, out_len: *mut usize) -> i32;
    fn c2p_gpu_group_end_free(ge: *mut c_void);
    fn c2p_gpu_staging_free();
    fn c2p_gpu_staging_wipe();
    fn c2p_gpu_dcache_drain();
    fn c2p_gpu_dcache_bytes() -> usize;
    fn c2p_gpu_pin_ring_live() -> usize;
    fn c2p_gpu_commit_free(h: *mut c_void);
    fn c2p_gpu_bytes_free(p: *mut u8);
    fn c2p_gpu_set_virtual_rounds(v: i32);
    fn c2p_gpu_set_phase_log(on: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_tab_free_min(cells: u64);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_scrub_audit(on: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_scrub_inject(on: i32);
    #[cfg(feature = "c2p_test_seed")]
    fn c2p_gpu_set_open_rows(rows: i32, cap_bytes: u64);
    fn c2p_gpu_mem_stats(out: *mut u64, reset: i32);
}

/// Memory counters of the opening (gate `tabfree`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemStats {
    /// Reduction levels released after their fold.
    pub tab_rel: u64,
    /// Bytes of the released secret (`f`) levels.
    pub tab_rel_f_bytes: u64,
    /// Released `f` levels whose release did not scrub exactly their bytes.
    pub tab_scrub_miss: u64,
    /// Scrubbed buffers read back (audit on), and those not all zero.
    pub scrub_checked: u64,
    pub scrub_bad: u64,
    /// This process's own peak and live device bytes of ext3 tables.
    pub dbuf_peak: u64,
    pub dbuf_live: u64,
    pub dbuf_sec_scrubbed: u64,
    /// Blocks served from the DBuf cache, and reused secret blocks read back zero (audit on).
    pub dcache_hits: u64,
    pub dcache_zero_checked: u64,
}

/// Test knob: release a reduction level of at least `cells` ext3 cells after
/// its fold (0: the default, 2^22). Bytes do not change.
#[cfg(feature = "c2p_test_seed")]
pub fn set_tab_free_min_for_test(cells: u64) {
    unsafe { c2p_gpu_set_tab_free_min(cells) }
}

/// Opening re-encode: rows per chunk (0: all rows at once, the legacy buffer)
/// and the chunk buffer cap in bytes (0: 2 GiB). Bytes do not change.
#[cfg(feature = "c2p_test_seed")]
pub fn set_open_rows_for_test(rows: i32, cap_bytes: u64) {
    unsafe { c2p_gpu_set_open_rows(rows, cap_bytes) }
}

/// Test knob: every scrub reports a cudaMemset failure.
#[cfg(feature = "c2p_test_seed")]
pub fn set_scrub_inject_for_test(on: bool) {
    unsafe { c2p_gpu_set_scrub_inject(on as i32) }
}

/// Test knob: read back every scrubbed device buffer (slow).
#[cfg(feature = "c2p_test_seed")]
pub fn set_scrub_audit_for_test(on: bool) {
    unsafe { c2p_gpu_set_scrub_audit(on as i32) }
}

/// The memory counters; `reset` zeroes them (peak := live bytes).
pub fn mem_stats(reset: bool) -> MemStats {
    let mut o = [0u64; 10];
    unsafe { c2p_gpu_mem_stats(o.as_mut_ptr(), reset as i32) };
    MemStats {
        tab_rel: o[0],
        tab_rel_f_bytes: o[1],
        tab_scrub_miss: o[2],
        scrub_checked: o[3],
        scrub_bad: o[4],
        dbuf_peak: o[5],
        dbuf_live: o[6],
        dbuf_sec_scrubbed: o[7],
        dcache_hits: o[8],
        dcache_zero_checked: o[9],
    }
}

/// Bench diagnostics: print `C2P_PHASE <name> <ms>` per opening phase (a
/// device sync per phase). Off by default.
pub fn set_phase_log(on: bool) {
    unsafe { c2p_gpu_set_phase_log(on as i32) }
}

/// Test knob: -1 auto (default), 0 never, 2 always run the first 2 reduction
/// rounds of a stretch-0 commitment from the base rows. Bytes do not change.
pub fn set_virtual_rounds_for_test(v: i32) {
    unsafe { c2p_gpu_set_virtual_rounds(v) }
}

#[path = "c2p_gpu_ft.rs"]
pub mod ft;

/// A refusal of the input (`Refused`) or a device fault (`Device`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    Refused(String),
    Device(String),
    /// The caller's transcript panicked inside a callback.
    Transcript,
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(c2p_gpu_last_error()) }.to_string_lossy().into_owned()
}

fn rc(code: i32) -> Result<(), GpuError> {
    match code {
        0 => Ok(()),
        1 => Err(GpuError::Refused(last_error())),
        _ => Err(GpuError::Device(last_error())),
    }
}

/// Seed counters (RZK M3 T-SEED): made, wiped with a zero read-back, wiped
/// with a failure. The count is always kept; the `[SEED]` line needs `seed_probe`.
static SEEDS_MADE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SEEDS_WIPED_ZERO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SEEDS_WIPED_BAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `(made, wiped_zero, wiped_nonzero)`.
pub fn seed_counters() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::SeqCst;
    (SEEDS_MADE.load(SeqCst), SEEDS_WIPED_ZERO.load(SeqCst), SEEDS_WIPED_BAD.load(SeqCst))
}

/// The per-proof secret seed, held on the device, wiped (zero, read back,
/// free) by [`GpuSeed::wipe`] or at drop.
pub struct GpuSeed(*mut c_void);

impl GpuSeed {
    /// 32 bytes of OS entropy, drawn and uploaded by the device library.
    pub fn fresh() -> Result<GpuSeed, GpuError> {
        let mut h = std::ptr::null_mut();
        #[cfg(feature = "leak_gate_seed")]
        {
            let mut b = crate::leak_gate_seed::next_seed("c2p_gpu_seed");
            rc(unsafe { c2p_gpu_seed_leak_gate(b.as_mut_ptr(), &mut h) })?;
        }
        #[cfg(not(feature = "leak_gate_seed"))]
        rc(unsafe { c2p_gpu_seed_os(&mut h) })?;
        SEEDS_MADE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(GpuSeed(h))
    }

    /// A given seed (KATs and byte gates only); `bytes` is zeroed. Only in a
    /// `c2p_test_seed` build: a known seed makes salts, pads and mask known.
    #[cfg(feature = "c2p_test_seed")]
    pub fn from_bytes_for_test(bytes: &mut [u8; 32]) -> Result<GpuSeed, GpuError> {
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_seed_bytes(bytes.as_mut_ptr(), &mut h) })?;
        SEEDS_MADE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Known bytes: salts and pads are public, the reuse guard is moot.
        book().known.insert(h as usize);
        Ok(GpuSeed(h))
    }

    /// The MSC mask values of instance `inst` (spec 11.6 (d)), `9 k` base words
    /// `[9 j + 3 e + t]`. Secret: the caller zeroes the buffer after use.
    pub fn msc_masks(&self, inst: u32, k: usize) -> Result<Vec<u64>, GpuError> {
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds(k as u64);
        let mut out = vec![0u64; 9 * k];
        rc(unsafe { c2p_gpu_msc_masks(self.0, inst, k as u32, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// The MSC mask values `value(space, inst, c0 + u)` for `u < n` (d0 D7 flat counter).
    /// Secret: the caller zeroes the buffer after use.
    pub fn msc_masks_in(&self, space: u32, inst: u32, c0: u64, n: usize) -> Result<Vec<u64>, GpuError> {
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds((n / 9) as u64);
        let mut out = vec![0u64; n];
        rc(unsafe { c2p_gpu_msc_masks_in(self.0, space, inst, c0, n as u64, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// The mask words `value(space, inst, c0 + u)`, `u < n`, left on the device (no D2H):
    /// the device form of [`Self::msc_masks_in`] (MSC-SJE-MASK-WORDS-HOST). Refused by name: 0 words.
    pub fn msc_masks_dev(&self, space: u32, inst: u32, c0: u64, n: usize) -> Result<SecDev, GpuError> {
        if n == 0 {
            return Err(GpuError::Refused("msc masks dev: 0 words".into()));
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds((n / 9) as u64);
        let mut p = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_msc_masks_dev(self.0, space, inst, c0, n as u64, &mut p) })?;
        let buf = SecDev { ptr: p, words: n };
        #[cfg(feature = "c2p_test_seed")]
        if std::env::var("ZKML_TEST_MASK_FLIP").ok().is_some_and(|v| v != "0") {
            buf.xor_word_for_test(0, 1)?;
        }
        Ok(buf)
    }

    /// C1a host form PORT-HOME-SCALAR-HOSTFORM (removal C1b): the home scalar words of groups
    /// `q0 .. q0 + nq` (d0 D6 fasr.zf.scal.v1) as 4 words per group (cell 3 = 0), through D2H.
    /// SECRET-class host copy (R-284): the caller zeroes the buffer right after use.
    pub fn scal_words(&self, space: u32, q0: u32, nq: u32) -> Result<Vec<u64>, GpuError> {
        use zkml_reduction::skel::mask_slot::R_S_GROUPS;
        if q0 as u64 + nq as u64 > R_S_GROUPS {
            return Err(GpuError::Refused(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {}", q0 as u64 + nq as u64)));
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        let mut out = vec![0u64; 4 * nq as usize];
        if let Err(e) = rc(unsafe { c2p_gpu_scal_words(self.0, space, q0, nq, out.as_mut_ptr()) }) {
            // a failed call may have copied words: zero them before the buffer drops (R-284)
            for w in out.iter_mut() {
                // SAFETY: `w` is a valid `&mut u64`.
                unsafe { std::ptr::write_volatile(w, 0) };
            }
            return Err(e);
        }
        Ok(out)
    }

    /// Write the round-mask blocks of 1 unit into the device slot `slot` by kernel (d0 D13, D17
    /// R-B): the word of counter `3 (D_j + e) + t` lands at `base[j] + cell_in_block(deg[j], e,
    /// t)`. The mask words never reach the host. Refused by name: a degree off 2..7, a block past
    /// the slot.
    pub fn msc_scatter(&self, slot: &MaskSlot, space: u32, inst: u32, deg: &[u32], base: &[u32]) -> Result<(), GpuError> {
        if deg.len() != base.len() {
            return Err(GpuError::Device("slot scatter: degree and base lists differ".into()));
        }
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::sc_rounds(deg.len() as u64);
        rc(unsafe {
            c2p_gpu_slot_msc_scatter(self.0, slot.0, space, inst, deg.len() as u32, deg.as_ptr(), base.as_ptr())
        })
    }

    /// Write the FT blinding cells c, d of stack `f` (2^k entries, frame offset `frame` in the
    /// slot, d0 D6 `fasr.zf.ftbl.v1`, D17 R-C) by kernel from the seed (FB-O1 (1): never from the
    /// transcript). The words never reach the host. Refused by name: k over 20, a frame past the slot.
    pub fn ftbl_scatter(&self, slot: &MaskSlot, space: u32, f: u32, k: u32, frame: u32) -> Result<(), GpuError> {
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::derivation();
        rc(unsafe { c2p_gpu_slot_ftbl_scatter(self.0, slot.0, space, f, k, frame) })
    }

    /// Write the scalar groups `q0 .. q0 + nq` of the home opening of space `space` into R-S of
    /// the slot (d0 v7 D6 `fasr.zf.scal.v1`, D8, D14, D17): group `q` at `R_S_START + 4 q`, cells
    /// 0..2 = the value of label `(space, q, t)`, cell 3 = 0, by kernel from the seed. The words
    /// never reach the host. Refused by name: a group past region R-S.
    pub fn scal_scatter(&self, slot: &MaskSlot, space: u32, q0: u32, nq: u32) -> Result<(), GpuError> {
        use zkml_reduction::skel::mask_slot::{R_S_GROUPS, R_S_START};
        if q0 as u64 + nq as u64 > R_S_GROUPS {
            return Err(GpuError::Refused(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {}", q0 as u64 + nq as u64)));
        }
        rc(unsafe { c2p_gpu_slot_scal_scatter(self.0, slot.0, space, q0, nq, R_S_START as u32) })
    }

    /// Zero the device copy, read it back, free it. A failed device call or a
    /// non-zero read-back is the named error "seed scrub failed".
    pub fn wipe(self) -> Result<(), GpuError> {
        let h = std::mem::ManuallyDrop::new(self).0;
        wipe_handle(h)
    }
}

/// Test only: device-to-host copies made through c2p_api.cu (the D2H probe).
#[cfg(feature = "c2p_test_seed")]
pub fn d2h_count_for_test() -> u64 {
    unsafe { c2p_gpu_d2h_count() }
}

/// Test only: D2H copies made by the calling thread (other threads do not count).
#[cfg(feature = "c2p_test_seed")]
pub fn d2h_count_thread_for_test() -> u64 {
    unsafe { c2p_gpu_d2h_count_thread() }
}

/// A secret device buffer of `words` u64 (mask words): never copied to the host outside a
/// test, zeroed and freed at drop (R-SC3). The device form of a host copy of secret words
/// (R-201: the drop scrub replaces the host `write_volatile` zeroing of the removed copy).
pub struct SecDev {
    ptr: *mut u64,
    words: usize,
}

impl SecDev {
    /// The device pointer (valid while `self` lives).
    pub fn ptr(&self) -> *const u64 {
        self.ptr
    }

    pub fn words(&self) -> usize {
        self.words
    }

    /// Test only: the words on the host (a host copy of secret words).
    #[cfg(feature = "c2p_test_seed")]
    pub fn read_for_test(&self) -> Result<Vec<u64>, GpuError> {
        let mut out = vec![0u64; self.words];
        rc(unsafe { c2p_gpu_secdev_read_for_test(self.ptr, self.words as u64, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Test only: xor `x` into word `idx` on the device (the Dev-vs-Host mask-flip control).
    #[cfg(feature = "c2p_test_seed")]
    pub fn xor_word_for_test(&self, idx: u64, x: u64) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_secdev_xor_word_for_test(self.ptr, self.words as u64, idx, x) })
    }

    /// Test only: whether any word is nonzero, counted on the device (only the flag leaves it).
    #[cfg(feature = "c2p_test_seed")]
    pub fn any_nonzero_for_test(&self) -> Result<bool, GpuError> {
        let mut f = 0u64;
        rc(unsafe { c2p_gpu_secdev_nz_for_test(self.ptr, self.words as u64, &mut f) })?;
        Ok(f != 0)
    }
}

impl Drop for SecDev {
    fn drop(&mut self) {
        unsafe { c2p_gpu_secdev_free(self.ptr, self.words as u64) }
    }
}

/// A device slot of mask cells (d0 D17): zero at birth, filled by [`GpuSeed::msc_scatter`], zeroed
/// by [`MaskSlot::zero`] after the commitment, scrubbed and freed at drop. No host copy.
pub struct MaskSlot(*mut c_void, u64);

impl MaskSlot {
    pub fn new(cells: u64) -> Result<MaskSlot, GpuError> {
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_slot_new(cells, &mut h) })?;
        Ok(MaskSlot(h, cells))
    }

    /// A window of `cells` words of device memory owned by the caller (the main cells): never
    /// freed here. Refused by name unless an aligned device pointer.
    ///
    /// # Safety
    /// `ptr` must stay valid for `cells` words while the slot lives and while the scatters run.
    pub unsafe fn borrowed(ptr: *mut u64, cells: u64) -> Result<MaskSlot, GpuError> {
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_slot_borrow(ptr, cells, &mut h) })?;
        Ok(MaskSlot(h, cells))
    }

    pub fn zero(&self) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_slot_zero(self.0) })
    }

    /// Masked rowscale final on the device (d0 D3, D8, D14): `a[i] = v[i] + m kappa(r_t[i])`,
    /// `kappa(Y) = Y (1 - Y)`, i < nq, with `m` = the ext3 scalar of group `q0 + i` of region R-S
    /// (cells `4 q + t`, t = 0..2) read on the device: it never reaches the host. `v`, `r_t`, `a`
    /// are device pointers to `nq` interleaved ext3 elements (3 words, coordinate 0 first); `r_t`
    /// is public; `a == v` is allowed. Refused by name: a group past region R-S, a pointer that is
    /// not an aligned device pointer. `nq = 0` does nothing.
    ///
    /// # Safety
    /// `v`, `r_t`, `a` must stay valid for `3 nq` words until the stream is synchronised.
    pub unsafe fn scal_masked_final(&self, q0: u32, nq: u32, v: *const u64, r_t: *const u64, a: *mut u64) -> Result<(), GpuError> {
        use zkml_reduction::skel::mask_slot::{R_S_GROUPS, R_S_START};
        if q0 as u64 + nq as u64 > R_S_GROUPS {
            return Err(GpuError::Refused(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got {}", q0 as u64 + nq as u64)));
        }
        rc(unsafe { c2p_gpu_slot_scal_masked_final(self.0, R_S_START as u32, q0, nq, v, r_t, a) })
    }

    /// Test only: copy public host words to the slot cells `off..` (inputs of a device check).
    #[cfg(feature = "c2p_test_seed")]
    pub fn write_for_test(&self, off: u64, words: &[u64]) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_slot_write_for_test(self.0, off, words.as_ptr(), words.len() as u64) })
    }

    /// Test only: the device pointer of the slot.
    #[cfg(feature = "c2p_test_seed")]
    pub fn dev_ptr_for_test(&self) -> *mut u64 {
        unsafe { c2p_gpu_slot_dev_ptr(self.0) }
    }

    /// Test read-back (a host copy of secret cells): `c2p_test_seed` builds only.
    #[cfg(feature = "c2p_test_seed")]
    pub fn read_for_test(&self) -> Result<Vec<u64>, GpuError> {
        let mut out = vec![0u64; self.1 as usize];
        rc(unsafe { c2p_gpu_slot_read_for_test(self.0, out.as_mut_ptr()) })?;
        Ok(out)
    }
}

impl Drop for MaskSlot {
    fn drop(&mut self) {
        unsafe { c2p_gpu_slot_free(self.0) };
    }
}

fn wipe_handle(h: *mut c_void) -> Result<(), GpuError> {
    use std::sync::atomic::Ordering::SeqCst;
    let code = unsafe { c2p_gpu_seed_wipe(h) };
    forget_seed(h as usize);
    if code == 0 {
        SEEDS_WIPED_ZERO.fetch_add(1, SeqCst);
        Ok(())
    } else {
        SEEDS_WIPED_BAD.fetch_add(1, SeqCst);
        Err(GpuError::Device("seed scrub failed".into()))
    }
}

impl Drop for GpuSeed {
    fn drop(&mut self) {
        if wipe_handle(self.0).is_err() {
            eprintln!("[SEED] scrub failed at drop");
        }
    }
}

/// T-SEED-3 injectors (`seed_probe` builds only): the next commitment fails.
fn injected() -> Result<(), GpuError> {
    #[cfg(feature = "seed_probe")]
    match std::env::var("ZKML_TEST_ABORT_AT").as_deref() {
        Ok("device_error") => return Err(GpuError::Device("injected device error".into())),
        Ok("alloc_error") => return Err(GpuError::Device("injected allocation error".into())),
        _ => {}
    }
    Ok(())
}

/// 1 base commitment on the device (rows and stored tree levels, kept for
/// the opening). Borrows the seed, or owns it via `OwnedGpuCommitment`.
pub struct GpuCommitment<'s> {
    h: *mut c_void,
    root: [u8; 32],
    shape: Shape,
    cfg: CommitCfg,
    owned_seed: Option<Box<GpuSeed>>,
    /// The device handle of the seed it was committed under (the book key).
    seed_key: usize,
    /// Openings started on this handle, and the cap set by [`Self::cap_opens`].
    opens: std::cell::Cell<u32>,
    open_cap: Option<u32>,
    _seed: PhantomData<&'s GpuSeed>,
}

impl<'s> GpuCommitment<'s> {
    /// Commit `2^log_n` canonical cells in cell order (row `j` = cells `j`,
    /// `j + m`, ...). Under H1 (`cfg.zk`) the pad slot must be 0.
    pub fn commit(
        seed: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        if shape.log_n >= 63 || cells.len() as u64 != 1u64 << shape.log_n {
            return Err(GpuError::Refused("cell count".into()));
        }
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit(
                seed.0,
                cells.as_ptr(),
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        GpuCommitment::fresh(seed, h, root, shape, cfg)
    }

    /// [`GpuCommitment::commit`] from cells already on the device (cell
    /// order, read only): no host scan and no host-to-device copy.
    ///
    /// # Safety
    /// `dcells` must point to `2^shape.log_n` u64 in device (or managed)
    /// memory of the CUDA device and context this library runs on (the
    /// current device of the calling thread), 8-byte aligned, valid and not
    /// written by anyone for the whole call. Writes the caller made on its
    /// own streams must be complete before the call (the library uses the
    /// legacy default stream and synchronizes the device at entry). The
    /// library checks alignment and the pointer's memory type and device
    /// (cudaPointerGetAttributes) before any launch and refuses otherwise; it
    /// cannot check the length.
    pub unsafe fn commit_device(
        seed: &'s GpuSeed,
        dcells: *const u64,
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit_dev(
                seed.0,
                dcells,
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        GpuCommitment::fresh(seed, h, root, shape, cfg)
    }

    /// [`GpuCommitment::commit`] from host slots of base elements (as the
    /// prover holds them, Montgomery words): slot `j` fills cells `offset..`,
    /// every other cell is 0. Slots must be sorted by `offset`, not overlap
    /// and lie inside `2^log_n` (else `Refused`). The library stages them
    /// through pinned chunks and converts to canonical words on the device:
    /// no host cell array and no device cell array. Same root, same
    /// commitment and same opening as `commit` of the canonical cells.
    pub fn commit_slots(
        seed: &'s GpuSeed,
        slots: &[Slot<'_>],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        static REPR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: `Base` is 8 bytes (asserted above).
        let word = |b: Base| unsafe { std::mem::transmute::<Base, u64>(b) };
        if !*REPR.get_or_init(|| word(Base::from(1u64)) == 0xffff_ffff && word(Base::from(0u64)) == 0) {
            return Err(GpuError::Refused("base element is not a Montgomery word".into()));
        }
        let ptr: Vec<*const u64> = slots.iter().map(|s| s.cells.as_ptr() as *const u64).collect();
        let off: Vec<u64> = slots.iter().map(|s| s.offset).collect();
        let len: Vec<u64> = slots.iter().map(|s| s.cells.len() as u64).collect();
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit_slots(
                seed.0,
                slots.len() as u64,
                ptr.as_ptr(),
                off.as_ptr(),
                len.as_ptr(),
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        GpuCommitment::fresh(seed, h, root, shape, cfg)
    }

    /// [`GpuCommitment::commit_slots`] from slots already in device memory
    /// (the resident weights or boundary values): `mont` words are arkworks
    /// Montgomery, else canonical. No host copy and no staging; the cells are
    /// copied on the device into the transposed rows. Same root as `commit`
    /// of the same canonical cells.
    ///
    /// # Safety
    /// Each `ptr` must point to `len` readable words of device memory of the
    /// current device, not written by any stream during the call.
    pub unsafe fn commit_dev_slots(
        seed: &'s GpuSeed,
        slots: &[DevSlot],
        mont: bool,
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let ptr: Vec<*const u64> = slots.iter().map(|s| s.ptr).collect();
        let off: Vec<u64> = slots.iter().map(|s| s.offset).collect();
        let len: Vec<u64> = slots.iter().map(|s| s.len).collect();
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe {
            c2p_gpu_commit_dev_slots(
                seed.0,
                slots.len() as u64,
                ptr.as_ptr(),
                off.as_ptr(),
                len.as_ptr(),
                mont as u32,
                shape.log_n,
                shape.log_m,
                cfg.layer,
                cfg.oracle,
                cfg.salted as u32,
                cfg.zk as u32,
                cfg.zk_e as u32,
                p.rate0(),
                root.as_mut_ptr(),
                &mut h,
            )
        })?;
        GpuCommitment::fresh(seed, h, root, shape, cfg)
    }

    /// Free the rows (scrubbed) and keep the tree levels and the root: the opening
    /// restores them with [`Self::restore_rows`] or [`Self::restore_rows_device`]
    /// instead of committing again. A dropped commitment cannot be opened.
    pub fn drop_rows(&mut self) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_commit_drop_rows(self.h) })
    }

    /// Restore the rows of a dropped commitment from the same canonical cells; refused
    /// unless they equal the dropped rows (digest).
    pub fn restore_rows(&mut self, cells: &[u64], p: &Params) -> Result<(), GpuError> {
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore(
                self.h,
                cells.as_ptr(),
                s.log_n,
                s.log_m,
                c.layer,
                c.oracle,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })
    }

    /// [`Self::restore_rows`] from cells in device memory (cell order).
    ///
    /// # Safety
    /// `dcells` must hold `2^log_n` words of device memory of the current device, written and
    /// synced by the caller, alive for the call.
    pub unsafe fn restore_rows_device(&mut self, dcells: *const u64, p: &Params) -> Result<(), GpuError> {
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore_dev(
                self.h,
                dcells,
                s.log_n,
                s.log_m,
                c.layer,
                c.oracle,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })
    }

    /// [`Self::restore_rows`] from sparse host slots (Montgomery words, as `commit_slots`),
    /// skipping NTT and Merkle hashing; refused unless the restored rows digest matches.
    pub fn restore_rows_slots(&mut self, slots: &[Slot<'_>], p: &Params) -> Result<(), GpuError> {
        static REPR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: `Base` is 8 bytes (checked in `commit_slots`).
        let word = |b: Base| unsafe { std::mem::transmute::<Base, u64>(b) };
        if !*REPR.get_or_init(|| word(Base::from(1u64)) == 0xffff_ffff && word(Base::from(0u64)) == 0) {
            return Err(GpuError::Refused("base element is not a Montgomery word".into()));
        }
        let ptr: Vec<*const u64> = slots.iter().map(|s| s.cells.as_ptr() as *const u64).collect();
        let off: Vec<u64> = slots.iter().map(|s| s.offset).collect();
        let len: Vec<u64> = slots.iter().map(|s| s.cells.len() as u64).collect();
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore_slots(
                self.h,
                slots.len() as u64,
                ptr.as_ptr(),
                off.as_ptr(),
                len.as_ptr(),
                s.log_n,
                s.log_m,
                c.layer,
                c.oracle,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })
    }

    /// Restore a dropped `OR14_out` (9) or `OR14_in` (8) commitment as `OR14_in` (8)
    /// for Step t+1 without recommitting its NTT or Merkle tree (`DOMAIN_OPT` invariant).
    pub fn restore_rows_as_opt_in(&mut self, cells: &[u64], p: &Params) -> Result<(), GpuError> {
        if self.cfg.oracle != ORACLE_OPT_OUT && self.cfg.oracle != ORACLE_OPT_IN {
            return Err(GpuError::Refused("restore_rows_as_opt_in: not an optimizer state oracle".into()));
        }
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore(
                self.h,
                cells.as_ptr(),
                s.log_n,
                s.log_m,
                c.layer,
                ORACLE_OPT_IN,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })?;
        self.cfg.oracle = ORACLE_OPT_IN;
        Ok(())
    }

    /// [`Self::restore_rows_as_opt_in`] from device memory (cell order).
    ///
    /// # Safety
    /// `dcells` must hold `2^log_n` words of device memory of the current device, written and
    /// synced by the caller, alive for the call.
    pub unsafe fn restore_rows_device_as_opt_in(&mut self, dcells: *const u64, p: &Params) -> Result<(), GpuError> {
        if self.cfg.oracle != ORACLE_OPT_OUT && self.cfg.oracle != ORACLE_OPT_IN {
            return Err(GpuError::Refused("restore_rows_as_opt_in: not an optimizer state oracle".into()));
        }
        let (s, c) = (self.shape, self.cfg);
        rc(unsafe {
            c2p_gpu_commit_restore_dev(
                self.h,
                dcells,
                s.log_n,
                s.log_m,
                c.layer,
                ORACLE_OPT_IN,
                c.salted as u32,
                c.zk as u32,
                c.zk_e as u32,
                p.rate0(),
            )
        })?;
        self.cfg.oracle = ORACLE_OPT_IN;
        Ok(())
    }

    /// Free (after a wipe) the pinned staging that `commit_slots` keeps
    /// between calls (2 chunks of 128 MiB at most). The next call pins again.
    pub fn free_staging() {
        unsafe { c2p_gpu_staging_free() }
    }

    /// Volatile-wipe the pinned staging ring without unpinning (G-10, used at `p_begin`).
    pub fn wipe_staging() {
        unsafe { c2p_gpu_staging_wipe() }
    }
}

/// Drain retained C2' `dcache`, `DevNtt` cache, and `OpenScratch` blocks (G-2).
pub fn drain_dcache() {
    unsafe { c2p_gpu_dcache_drain() }
}

/// Live retained bytes in C2' `dcache` + `DevNtt` + `OpenScratch` (G-3).
pub fn dcache_bytes() -> usize {
    unsafe { c2p_gpu_dcache_bytes() }
}

/// Live pinned bytes in `PinRing` staging buffers (G-3 / G-10).
pub fn pin_ring_live() -> usize {
    unsafe { c2p_gpu_pin_ring_live() }
}

/// Test helper: plant a retained `dcache` block for G-2/G-3 controls.
#[cfg(feature = "c2p_test_seed")]
pub fn test_dcache_plant(bytes: usize) -> Result<(), GpuError> {
    rc(unsafe { c2p_gpu_test_dcache_plant(bytes) })
}

/// Test helper: allocate `PinRing` staging buffers for G-3/G-10 controls.
#[cfg(feature = "c2p_test_seed")]
pub fn test_pin_ring_alloc(bytes: usize) -> Result<(), GpuError> {
    rc(unsafe { c2p_gpu_test_pin_ring_alloc(bytes) })
}

impl<'s> GpuCommitment<'s> {

    /// Test only: commit through a device copy of `cells` (the device entry).
    #[cfg(feature = "c2p_test_seed")]
    pub fn commit_via_device_for_test(
        seed: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        if shape.log_n >= 63 || cells.len() as u64 != 1u64 << shape.log_n {
            return Err(GpuError::Refused("cell count".into()));
        }
        let d = TestDeviceCells::new(cells)?;
        unsafe { Self::commit_device(seed, d.ptr(), shape, cfg, p) }
    }

    /// The ZK mask commitment of an H1 opening (`oracle` 4, `m = 4`).
    pub fn commit_zk_mask(seed: &'s GpuSeed, ell_max: u32, layer: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_commit_zk_mask(seed.0, ell_max, layer, p.rate0(), root.as_mut_ptr(), &mut h) })?;
        let shape = Shape { log_n: ell_max + 2, log_m: 2 };
        let cfg = CommitCfg { layer, oracle: 4, salted: true, zk: true, zk_e: false };
        GpuCommitment::fresh(seed, h, root, shape, cfg)
    }

    /// The ZK mask of an H1-K3E opening (mode 7, `oracle` 4, 7, 12 or 15): 2
    /// rows of `2^ell_max` GF(p^3) cells, shape `(ell_max + 1, 1)` in E cells
    /// (as the reference `pcs::commit_zk_mask_e`).
    pub fn commit_zk_mask_e(seed: &'s GpuSeed, ell_max: u32, layer: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        injected()?;
        let mut root = [0u8; 32];
        let mut h = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_commit_zk_mask_e(seed.0, ell_max, layer, p.rate0(), root.as_mut_ptr(), &mut h) })?;
        #[cfg(feature = "skel")]
        crate::skel::mask_audit::padded_opening();
        let shape = Shape { log_n: ell_max + 1, log_m: 1 };
        let (real_layer, oracle) = if layer == END_MASK_EXT_LAYER {
            (END_LAYER, ORACLE_END_MASK_EXT)
        } else if layer == HEAD_LAYER {
            (layer, ORACLE_HEAD_MASK)
        } else if layer >> 16 != 0 {
            (layer, ORACLE_END_MASK)
        } else {
            (layer, 4)
        };
        let cfg = CommitCfg { layer: real_layer, oracle, salted: true, zk: true, zk_e: true };
        GpuCommitment::fresh(seed, h, root, shape, cfg)
    }

    /// Extended `O_end` ZK mask (`oracle = 15`, `domain = 0xC200_010F`) for
    /// Stage C openings with data oracles >= 8 (e.g. `[5, 6, 8, 9 (, 10), 15]`).
    pub fn commit_end_mask_ext(seed: &'s GpuSeed, ell_max: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        Self::commit_zk_mask_e(seed, ell_max, END_MASK_EXT_LAYER, p)
    }

    /// The head-backward mask (`oracle = 12`, `domain = 0xC200_020C`) of a
    /// head opening whose data rows hold `2^ell_max` cells.
    pub fn commit_head_mask(seed: &'s GpuSeed, ell_max: u32, p: &Params) -> Result<GpuCommitment<'s>, GpuError> {
        Self::commit_zk_mask_e(seed, ell_max, HEAD_LAYER, p)
    }

    /// The 2 commitments of the head-backward opening: oracle 11 from
    /// `2^26` canonical cells in cell order (pad slot 0) at [`HEAD_SHAPE`],
    /// and its mask 12 `(21, 1)`, both under `seed`.
    pub fn commit_head_bwd(seed: &'s GpuSeed, cells: &[u64], p: &Params) -> Result<HeadBwdCommit<'s>, GpuError> {
        let data = Self::commit(seed, cells, HEAD_SHAPE, HEAD_CFG, p)?;
        let mask = Self::commit_head_mask(seed, HEAD_SHAPE.log_n - HEAD_SHAPE.log_m, p)?;
        Ok(HeadBwdCommit { data, mask })
    }

    /// [`GpuCommitment::commit_head_bwd`] from cells already on the device.
    ///
    /// # Safety
    /// As [`GpuCommitment::commit_device`], with `2^26` cells.
    pub unsafe fn commit_head_bwd_device(
        seed: &'s GpuSeed,
        dcells: *const u64,
        p: &Params,
    ) -> Result<HeadBwdCommit<'s>, GpuError> {
        let data = unsafe { Self::commit_device(seed, dcells, HEAD_SHAPE, HEAD_CFG, p) }?;
        let mask = Self::commit_head_mask(seed, HEAD_SHAPE.log_n - HEAD_SHAPE.log_m, p)?;
        Ok(HeadBwdCommit { data, mask })
    }

    /// [`GpuCommitment::commit_head_bwd`] from host slots of base elements
    /// (Montgomery words), as [`GpuCommitment::commit_slots`].
    pub fn commit_head_bwd_slots(seed: &'s GpuSeed, slots: &[Slot<'_>], p: &Params) -> Result<HeadBwdCommit<'s>, GpuError> {
        let data = Self::commit_slots(seed, slots, HEAD_SHAPE, HEAD_CFG, p)?;
        let mask = Self::commit_head_mask(seed, HEAD_SHAPE.log_n - HEAD_SHAPE.log_m, p)?;
        Ok(HeadBwdCommit { data, mask })
    }

    pub fn root(&self) -> [u8; 32] {
        self.root
    }

    pub fn public(&self) -> CommitmentRef {
        CommitmentRef { root: self.root, shape: self.shape, cfg: self.cfg }
    }
}

static LIVE_COMMITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Per-seed book: the root of each fresh salted or padded commit by
/// `(seed, layer, commit oracle)`, live commitments per seed, known seeds.
struct SeedBook {
    roots: std::collections::BTreeMap<(usize, u32, u32), [u8; 32]>,
    live: std::collections::BTreeMap<usize, usize>,
    known: std::collections::BTreeSet<usize>,
}

static SEED_BOOK: std::sync::Mutex<SeedBook> = std::sync::Mutex::new(SeedBook {
    roots: std::collections::BTreeMap::new(),
    live: std::collections::BTreeMap::new(),
    known: std::collections::BTreeSet::new(),
});

fn book() -> std::sync::MutexGuard<'static, SeedBook> {
    SEED_BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    static WIPE_TARGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    static SEED_GUARD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static OPEN_CAP_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn seed_guard_off() -> bool {
    #[cfg(test)]
    return SEED_GUARD_OFF.with(|c| c.get());
    #[cfg(not(test))]
    false
}

fn open_cap_off() -> bool {
    #[cfg(test)]
    return OPEN_CAP_OFF.with(|c| c.get());
    #[cfg(not(test))]
    false
}

/// The commit oracle of the salts and pads: `OR14_out` (9) shares 8.
fn commit_oracle(oracle: u32) -> u32 {
    if oracle == ORACLE_OPT_OUT {
        ORACLE_OPT_IN
    } else {
        oracle
    }
}

/// Opaque key of a seed for [`with_wipe_target`] (taken before the wipe).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedKey(usize);

pub fn seed_key(seed: &GpuSeed) -> SeedKey {
    SeedKey(seed.0 as usize)
}

/// Commitments alive now (RZK M3 L2): all of them, or inside
/// [`with_wipe_target`] only those under that seed.
pub fn live_commitments() -> usize {
    match WIPE_TARGET.with(|t| t.get()) {
        Some(k) => book().live.get(&k).copied().unwrap_or(0),
        None => LIVE_COMMITS.load(std::sync::atomic::Ordering::SeqCst),
    }
}

/// Commitments alive now under `seed`.
pub fn live_commitments_under(seed: &GpuSeed) -> usize {
    book().live.get(&(seed.0 as usize)).copied().unwrap_or(0)
}

/// Run `f` (a seed wipe) with [`live_commitments`] counting only the
/// commitments under `key`, so the dangling check of that wipe is exact.
pub fn with_wipe_target<R>(key: SeedKey, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            WIPE_TARGET.with(|t| t.set(self.0));
        }
    }
    let _reset = Reset(WIPE_TARGET.with(|t| t.replace(Some(key.0))));
    f()
}

/// The root of the fresh commit of `(layer, commit oracle)` under `seed`.
pub fn registered_root(seed: &GpuSeed, layer: u32, oracle: u32) -> Option<[u8; 32]> {
    book().roots.get(&(seed.0 as usize, layer, commit_oracle(oracle))).copied()
}

fn untrack(key: usize) {
    LIVE_COMMITS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    let mut b = book();
    if let Some(n) = b.live.get_mut(&key) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            b.live.remove(&key);
        }
    }
}

fn forget_seed(key: usize) {
    let mut b = book();
    b.roots.retain(|k, _| k.0 != key);
    b.known.remove(&key);
}

/// Openings start here: refused once a capped handle reached its cap.
fn note_opens(coms: &[&GpuCommitment<'_>]) -> Result<(), GpuError> {
    for c in coms {
        if let Some(cap) = c.open_cap {
            if c.opens.get() >= cap && !open_cap_off() {
                return Err(GpuError::Refused(format!(
                    "open cap: commitment (layer {:#x}, oracle {}) already opened {cap} time(s)",
                    c.cfg.layer, c.cfg.oracle
                )));
            }
        }
    }
    for c in coms {
        c.opens.set(c.opens.get().saturating_add(1));
    }
    Ok(())
}

/// A commitment handle with no seed borrow, between 2 owners.
struct HandleParts {
    h: *mut c_void,
    root: [u8; 32],
    shape: Shape,
    cfg: CommitCfg,
    prior: Option<Box<GpuSeed>>,
    seed_key: usize,
    opens: u32,
    open_cap: Option<u32>,
}

impl<'s> GpuCommitment<'s> {
    /// A fresh device commitment under `seed`: tracked, then booked. A 2nd
    /// salted or padded commit of the same `(layer, commit oracle)` under 1
    /// seed with another root is refused (its salts and pads repeat).
    fn fresh(
        seed: &'s GpuSeed,
        h: *mut c_void,
        root: [u8; 32],
        shape: Shape,
        cfg: CommitCfg,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        let key = seed.0 as usize;
        LIVE_COMMITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        *book().live.entry(key).or_insert(0) += 1;
        let c = GpuCommitment {
            h,
            root,
            shape,
            cfg,
            owned_seed: None,
            seed_key: key,
            opens: std::cell::Cell::new(0),
            open_cap: None,
            _seed: PhantomData,
        };
        if cfg.salted || cfg.zk {
            let mut b = book();
            if !b.known.contains(&key) {
                let k = (key, cfg.layer, commit_oracle(cfg.oracle));
                match b.roots.get(&k) {
                    Some(r) if *r != root && !seed_guard_off() => {
                        drop(b);
                        drop(c);
                        return Err(GpuError::Refused(format!(
                            "seed reuse: 2nd fresh commit of (layer {:#x}, commit oracle {}) under 1 seed",
                            cfg.layer, k.2
                        )));
                    }
                    Some(_) => {}
                    None => {
                        b.roots.insert(k, root);
                    }
                }
            }
        }
        Ok(c)
    }

    /// Take the handle out (no seed borrow left). Null `h` first so Drop
    /// does not free it or untrack it.
    fn into_parts(mut self) -> HandleParts {
        let h = std::mem::replace(&mut self.h, std::ptr::null_mut());
        HandleParts {
            h,
            root: self.root,
            shape: self.shape,
            cfg: self.cfg,
            prior: self.owned_seed.take(),
            seed_key: self.seed_key,
            opens: self.opens.get(),
            open_cap: self.open_cap,
        }
    }

    /// A `'static` commitment that owns `seed` (unless it already owns one).
    fn owned_from(p: HandleParts, seed: Box<GpuSeed>) -> GpuCommitment<'static> {
        GpuCommitment {
            h: p.h,
            root: p.root,
            shape: p.shape,
            cfg: p.cfg,
            owned_seed: p.prior.or(Some(seed)),
            seed_key: p.seed_key,
            opens: std::cell::Cell::new(p.opens),
            open_cap: p.open_cap,
            _seed: PhantomData,
        }
    }

    /// Cap the openings of this handle at `cap` in total (a retained handle
    /// opened by 2 proofs has cap 2); a lower cap only.
    pub fn cap_opens(&mut self, cap: u32) {
        self.open_cap = Some(self.open_cap.map_or(cap, |c| c.min(cap)));
    }

    /// Openings started on this handle.
    pub fn opens(&self) -> u32 {
        self.opens.get()
    }

    /// Was it committed under `seed`?
    pub fn committed_under(&self, seed: &GpuSeed) -> bool {
        self.seed_key == seed.0 as usize
    }
}

impl Drop for GpuCommitment<'_> {
    fn drop(&mut self) {
        if !self.h.is_null() {
            untrack(self.seed_key);
            unsafe { c2p_gpu_commit_free(self.h) };
            self.h = std::ptr::null_mut();
        }
        // Drop owned seed only after GCommit is freed on the device.
        drop(self.owned_seed.take());
    }
}

/// Device commitment owning both the `GpuCommitment` and its `Box<GpuSeed>`.
/// Always frees `GCommit` before wiping the 32 B GPU seed at drop or wipe_drop.
pub struct OwnedGpuCommitment(GpuCommitment<'static>);

impl OwnedGpuCommitment {
    /// Run `f` with a heap-pinned `GpuSeed` and pack the returned commitment.
    pub fn try_with_seed<E, F>(seed: GpuSeed, f: F) -> Result<Self, E>
    where
        F: for<'s> FnOnce(&'s GpuSeed) -> Result<GpuCommitment<'s>, E>,
    {
        let seed = Box::new(seed);
        let parts = f(&seed)?.into_parts();
        Ok(Self(GpuCommitment::owned_from(parts, seed)))
    }

    /// Run `f` returning `(R, GpuCommitment<'s>)` and own the seed alongside it.
    pub fn try_with_seed_and<R, E, F>(seed: GpuSeed, f: F) -> Result<(R, Self), E>
    where
        F: for<'s> FnOnce(&'s GpuSeed) -> Result<(R, GpuCommitment<'s>), E>,
    {
        let seed = Box::new(seed);
        let (r, c) = f(&seed)?;
        let parts = c.into_parts();
        Ok((r, Self(GpuCommitment::owned_from(parts, seed))))
    }

    /// Commit canonical host cells and own the seed for the commitment lifetime.
    pub fn commit_owned(
        seed: GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<Self, GpuError> {
        Self::try_with_seed(seed, |s| GpuCommitment::commit(s, cells, shape, cfg, p))
    }

    /// Commit device cells and own the seed for the commitment lifetime.
    ///
    /// # Safety
    /// Same preconditions on `dcells` as [`GpuCommitment::commit_device`].
    pub unsafe fn commit_device_owned(
        seed: GpuSeed,
        dcells: *const u64,
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<Self, GpuError> {
        Self::try_with_seed(seed, |s| unsafe { GpuCommitment::commit_device(s, dcells, shape, cfg, p) })
    }

    /// Borrow the underlying commitment.
    pub fn as_ref(&self) -> &GpuCommitment<'_> {
        &self.0
    }

    /// Mutably borrow the underlying commitment (seed travels atomically).
    pub fn as_mut(&mut self) -> &mut GpuCommitment<'static> {
        &mut self.0
    }

    pub fn root(&self) -> [u8; 32] {
        self.0.root()
    }

    pub fn public(&self) -> CommitmentRef {
        self.0.public()
    }

    pub fn drop_rows(&mut self) -> Result<(), GpuError> {
        self.0.drop_rows()
    }

    pub fn restore_rows_as_opt_in(&mut self, cells: &[u64], p: &Params) -> Result<(), GpuError> {
        self.0.restore_rows_as_opt_in(cells, p)
    }

    /// Restore dropped optimizer-state rows from device memory as `OR14_in`.
    ///
    /// # Safety
    /// Same preconditions on `dcells` as `restore_rows_device_as_opt_in`.
    pub unsafe fn restore_rows_device_as_opt_in(
        &mut self,
        dcells: *const u64,
        p: &Params,
    ) -> Result<(), GpuError> {
        unsafe { self.0.restore_rows_device_as_opt_in(dcells, p) }
    }

    /// Free `GCommit` first, then explicitly wipe and free the owned `GpuSeed`.
    pub fn wipe_drop(mut self) -> Result<(), String> {
        if !self.0.h.is_null() {
            untrack(self.0.seed_key);
            unsafe { c2p_gpu_commit_free(self.0.h) };
            self.0.h = std::ptr::null_mut();
        }
        if let Some(seed) = self.0.owned_seed.take() {
            (*seed).wipe().map_err(|e| format!("c2p seed wipe failed: {e:?}"))?;
        }
        Ok(())
    }
}

impl Drop for OwnedGpuCommitment {
    fn drop(&mut self) {
        if !self.0.h.is_null() {
            untrack(self.0.seed_key);
            unsafe { c2p_gpu_commit_free(self.0.h) };
            self.0.h = std::ptr::null_mut();
        }
        // Always drop seed after GCommit is freed on the device.
        drop(self.0.owned_seed.take());
    }
}

/// Tags of the group end of deferred layer openings (spec v1.4.3 9.4, 9.5,
/// 11.7 (d) E1-E5).
pub mod defer_tags {
    use zkml_reduction::fasr_next::fs::Tag;
    pub const DEFER: Tag = Tag::new(b"c2p/defer");
    pub const BETA: Tag = Tag::new(b"c2p/beta");
    pub const DRED_ROUND: Tag = Tag::new(b"c2p/dred_round");
    pub const DRED_CH: Tag = Tag::new(b"c2p/dred_ch");
    pub const DVALS: Tag = Tag::new(b"c2p/dvals");
    pub const DELTA: Tag = Tag::new(b"c2p/delta");
}

const TAGS: [Tag; 21] = [
    tags::OPEN,
    tags::CLAIMS,
    tags::GAMMA,
    tags::RED_ROUND,
    tags::RED_CH,
    tags::ROW_VALS,
    tags::ALPHA,
    tags::ROOT,
    tags::OOD,
    tags::OOD_ANS,
    tags::QUERY,
    tags::COMB,
    tags::SC_ROUND,
    tags::SC_CH,
    tags::FINAL,
    defer_tags::DEFER,
    defer_tags::BETA,
    defer_tags::DRED_ROUND,
    defer_tags::DRED_CH,
    defer_tags::DVALS,
    defer_tags::DELTA,
];

/// Test only: a device copy of host words (freed at drop).
#[cfg(feature = "c2p_test_seed")]
pub struct TestDeviceCells(*mut u64);

#[cfg(feature = "c2p_test_seed")]
impl TestDeviceCells {
    pub fn new(cells: &[u64]) -> Result<TestDeviceCells, GpuError> {
        let mut d = std::ptr::null_mut();
        rc(unsafe { c2p_gpu_test_upload(cells.as_ptr(), cells.len(), &mut d) })?;
        Ok(TestDeviceCells(d))
    }
    pub fn ptr(&self) -> *const u64 {
        self.0
    }
}

#[cfg(feature = "c2p_test_seed")]
impl Drop for TestDeviceCells {
    fn drop(&mut self) {
        unsafe { c2p_gpu_test_free(self.0) }
    }
}

struct Ctx<'a, E> {
    tr: &'a mut dyn FsChain,
    /// Set when a callback panicked or got a bad tag id.
    failed: bool,
    _e: PhantomData<E>,
}

fn with_ctx<E, R>(ctx: *mut c_void, f: impl FnOnce(&mut Ctx<'_, E>) -> Option<R>) -> Option<R> {
    let c = unsafe { &mut *(ctx as *mut Ctx<'_, E>) };
    let r = catch_unwind(AssertUnwindSafe(|| f(&mut *c))).ok().flatten();
    if r.is_none() {
        c.failed = true;
    }
    r
}

extern "C" fn cb_absorb<E>(ctx: *mut c_void, tag: u32, p: *const u8, n: usize) -> i32 {
    let ok = with_ctx::<E, ()>(ctx, |c| {
        let t = *TAGS.get(tag as usize)?;
        let b = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(p, n) } };
        c.tr.absorb(t, b);
        Some(())
    });
    if ok.is_some() { 0 } else { 1 }
}

extern "C" fn cb_challenge<E: ChallengeField>(ctx: *mut c_void, tag: u32, out: *mut u64) -> i32 {
    let v = with_ctx::<E, Vec<u64>>(ctx, |c| {
        let t = *TAGS.get(tag as usize)?;
        let e = E::challenge(&mut c.tr, t);
        Some(e.coords().into_iter().map(canon).collect())
    });
    match v {
        Some(v) if v.len() == 3 => {
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, 3) };
            0
        }
        _ => 1,
    }
}

extern "C" fn cb_index<E>(ctx: *mut c_void, tag: u32, n: u64, out: *mut u64) -> i32 {
    match with_ctx::<E, u64>(ctx, |c| Some(c.tr.index(*TAGS.get(tag as usize)?, n))) {
        Some(q) => {
            unsafe { *out = q };
            0
        }
        None => 1,
    }
}

/// Open `coms` (1 layer, 1 seed) at `claims[x]` for commitment `x`: the wire
/// bytes of `pcs::Opening::to_bytes`. Under H1 the ZK mask's list is empty
/// (the driver builds its 3 claims). `E` must be GF(p^3).
pub fn open<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, &[], params_c(p), tr)
}

/// [`open`] of a layer opening that holds a masked atom (F-O4): T2 holds
/// `u32 n_lin` and the linear claims before the mask's claims. Empty `lin`
/// is [`open`] (the version-4 bytes). `E` must be GF(p^3).
pub fn open_layer_lin<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, params_c(p), tr)
}

/// [`open`] of the proof-end opening `O_end` (commitments at [`END_LAYER`]):
/// T2 holds `u32 n_lin` and the linear claims after the single claims of
/// oracles 5 and 6, before the mask's 3 claims (spec 11.6 (b)).
pub fn open_end<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, params_c(p), tr)
}

/// Multi-seed [`open_end`] for Stage C handoff (`[5, 6, 8, 9 (, 10), 15]`):
/// allows `ORACLE_OPT_IN` (8) to carry `seed_{t-1}` alongside step-`t`
/// commitments (`5, 6, 9, 15`) under `seed_t`.
pub fn open_end_multi_seed<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, params_c(p), tr)
}

/// The 2 commitments of the head-backward opening: `data` (oracle 11) and
/// `mask` (oracle 12), both at [`HEAD_LAYER`] under 1 seed.
pub struct HeadBwdCommit<'s> {
    pub data: GpuCommitment<'s>,
    pub mask: GpuCommitment<'s>,
}

impl HeadBwdCommit<'_> {
    /// The public side of `[data, mask]`, in commitment order.
    pub fn public(&self) -> [CommitmentRef; 2] {
        [self.data.public(), self.mask.public()]
    }
}

/// Open the head-backward opening: linear claims on oracle 11 only (term
/// `x = 0`; at least 2 terms each, no single claim in clear), the driver
/// builds the mask's 3 claims. T2: empty section of 11, `u32 n_lin`, the
/// linear claims, then the mask section. `E` must be GF(p^3).
pub fn open_head_bwd_lin<E: ChallengeField, F: FsChain>(
    h: &HeadBwdCommit<'_>,
    lin: &[LinClaim<E>],
    p: &Params,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    let ok = |c: &CommitCfg, oracle| c.layer == HEAD_LAYER && c.oracle == oracle && c.salted && c.zk && c.zk_e;
    if !ok(&h.data.cfg, ORACLE_HEAD_BWD) || !ok(&h.mask.cfg, ORACLE_HEAD_MASK) {
        return Err(GpuError::Refused("head-backward opening: commitments are not {11, 12} at 0x00020000 in mode 7".into()));
    }
    if lin.is_empty() {
        return Err(GpuError::Refused("head-backward opening without a linear claim".into()));
    }
    open_pc(&[&h.data, &h.mask], &[Vec::new(), Vec::new()], lin, params_c(p), tr)
}

/// Test only: [`open_end`] with another `final_log` (KATs).
#[cfg(feature = "c2p_test_seed")]
pub fn open_end_final_log_for_test<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    final_log: u32,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, lin, ParamsC { final_log, ..params_c(p) }, tr)
}

/// Test only: [`open`] at `p` with another `final_log` (the reference KATs
/// run at `Params::SETTLED.with_final_log(3)`, a test constructor).
#[cfg(feature = "c2p_test_seed")]
pub fn open_final_log_for_test<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    final_log: u32,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    open_pc(coms, claims, &[], ParamsC { final_log, ..params_c(p) }, tr)
}

fn params_c(p: &Params) -> ParamsC {
    ParamsC {
        rate0: p.rate0(),
        rate_tail: p.rate_tail(),
        fold: p.fold(),
        final_log: p.final_log(),
        sec_bits: p.sec_bits(),
        ood: p.ood(),
        t0: p.t0(),
        t_tail: p.t_tail(),
    }
}

/// Calls `f` with a C transcript bound to `tr`; maps a callback failure.
fn with_tr<E: ChallengeField, F: FsChain>(tr: &mut F, f: impl FnOnce(TrC) -> i32) -> Result<(), GpuError> {
    if E::DEGREE != 3 || E::FIELD_ID != 0x474C_0307 {
        return Err(GpuError::Refused("field_id".into()));
    }
    let mut ctx: Ctx<'_, E> = Ctx { tr: tr as &mut dyn FsChain, failed: false, _e: PhantomData };
    let trc = TrC {
        ctx: &mut ctx as *mut Ctx<'_, E> as *mut c_void,
        absorb: cb_absorb::<E>,
        challenge: cb_challenge::<E>,
        index: cb_index::<E>,
    };
    let code = f(trc);
    if ctx.failed {
        return Err(GpuError::Transcript);
    }
    rc(code)
}

fn take_bytes(out: *mut u8, len: usize) -> Vec<u8> {
    let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
    unsafe { c2p_gpu_bytes_free(out) };
    v
}

/// The prefix (10.7 T1-T6) of 1 deferred layer opening (spec v1.4.3 11.7
/// (d) item 2) and its record; `h_l` stays with it (host memory if `spill`,
/// K1) until its group end. Frees and wipes at drop.
pub struct GpuPrefix<'s> {
    h: *mut c_void,
    _seed: PhantomData<&'s GpuSeed>,
}

impl Drop for GpuPrefix<'_> {
    fn drop(&mut self) {
        unsafe { c2p_gpu_prefix_free(self.h) }
    }
}

/// T1-T6 of `coms` (1 layer) on `tr`: the prefix and wire items 0-2. With
/// `p2_main_root` (spec 11.7 (d) item 10 C1), the main commitment (oracle 1)
/// re-committed from the P4 cells must have the P2 root, else a refusal by
/// name before any event.
pub fn open_prefix<'s, E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'s>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
    spill: bool,
    p2_main_root: Option<&[u8; 32]>,
) -> Result<(GpuPrefix<'s>, Vec<u8>), GpuError> {
    open_prefix_pc(coms, claims, params_c(p), tr, spill, p2_main_root)
}

/// Test only: [`open_prefix`] with another `final_log` (the defer KATs).
#[cfg(feature = "c2p_test_seed")]
pub fn open_prefix_final_log_for_test<'s, E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'s>],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    final_log: u32,
    tr: &mut F,
    spill: bool,
    p2_main_root: Option<&[u8; 32]>,
) -> Result<(GpuPrefix<'s>, Vec<u8>), GpuError> {
    open_prefix_pc(coms, claims, ParamsC { final_log, ..params_c(p) }, tr, spill, p2_main_root)
}

fn open_prefix_pc<'s, E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'s>],
    claims: &[Vec<Claim<E>>],
    pc: ParamsC,
    tr: &mut F,
    spill: bool,
    p2_main_root: Option<&[u8; 32]>,
) -> Result<(GpuPrefix<'s>, Vec<u8>), GpuError> {
    if let Some(r) = p2_main_root {
        if !coms.iter().any(|c| c.cfg.oracle == 1 && c.root == *r) {
            return Err(GpuError::Refused("P4 main cells differ from the P2 root".into()));
        }
    }
    let (cc, _points) = claims_c(coms, claims)?;
    note_opens(coms)?;
    let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
    let (mut ph, mut out, mut len) = (std::ptr::null_mut(), std::ptr::null_mut(), 0usize);
    with_tr::<E, F>(tr, |trc| unsafe {
        c2p_gpu_prefix(hs.as_ptr(), hs.len(), cc.as_ptr(), cc.len(), &pc, trc, spill as u32, &mut ph, &mut out, &mut len)
    })?;
    Ok((GpuPrefix { h: ph, _seed: PhantomData }, take_bytes(out, len)))
}

/// `n_g = 1` from a prefix: T7-T11 on its own `h` (wire items 3-8). With
/// the prefix wire this is the bytes of [`open`].
pub fn prefix_rest<E: ChallengeField, F: FsChain>(
    pf: &GpuPrefix<'_>,
    coms: &[&GpuCommitment<'_>],
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
    let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
    with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_prefix_rest(pf.h, hs.as_ptr(), hs.len(), trc, &mut out, &mut len) })?;
    Ok(take_bytes(out, len))
}

/// The group end of `n_g >= 2` deferred layers (spec v1.4.3 11.7 (d) item
/// 3): E1-E5 and T7, T8 at [`group_end_begin`], the base openings of each
/// layer in ascending `l` at [`GpuGroupEnd::base`] (its commitments rebuilt,
/// roots asserted), T9-T11 at [`GpuGroupEnd::finish`].
pub struct GpuGroupEnd<'a> {
    h: *mut c_void,
    _p: PhantomData<&'a GpuPrefix<'a>>,
}

impl Drop for GpuGroupEnd<'_> {
    fn drop(&mut self) {
        unsafe { c2p_gpu_group_end_free(self.h) }
    }
}

/// Start the group end on the chain of `l_b` (`pfs` in ascending `l`, so
/// `l_b` first), right after the prefix of `l_b`.
pub fn group_end_begin<'a, E: ChallengeField, F: FsChain>(
    pfs: &[&'a GpuPrefix<'a>],
    tr: &mut F,
) -> Result<GpuGroupEnd<'a>, GpuError> {
    let hs: Vec<*mut c_void> = pfs.iter().map(|p| p.h).collect();
    let mut g = std::ptr::null_mut();
    with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_group_end_begin(hs.as_ptr(), hs.len(), trc, &mut g) })?;
    Ok(GpuGroupEnd { h: g, _p: PhantomData })
}

impl GpuGroupEnd<'_> {
    /// Base openings of layer `s` of the group (0-based, ascending `l`).
    pub fn base(&mut self, s: usize, coms: &[&GpuCommitment<'_>]) -> Result<(), GpuError> {
        let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
        rc(unsafe { c2p_gpu_group_end_base(self.h, s, hs.as_ptr(), hs.len()) })
    }

    /// T9-T11; the group-end wire (end-reduction rounds, `w` values, then
    /// 10.7 wire items 3-8).
    pub fn finish<E: ChallengeField, F: FsChain>(&mut self, tr: &mut F) -> Result<Vec<u8>, GpuError> {
        let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
        with_tr::<E, F>(tr, |trc| unsafe { c2p_gpu_group_end_finish(self.h, trc, &mut out, &mut len) })?;
        Ok(take_bytes(out, len))
    }
}

type ClaimsC = (Vec<ClaimC>, Vec<Vec<u64>>);

fn claims_c<E: ChallengeField>(coms: &[&GpuCommitment<'_>], claims: &[Vec<Claim<E>>]) -> Result<ClaimsC, GpuError> {
    if claims.len() != coms.len() {
        return Err(GpuError::Refused("commitment count".into()));
    }
    if claims.iter().flatten().any(|c| c.point.len() != c.slot.log_size as usize) {
        return Err(GpuError::Refused("slot size or point length".into()));
    }
    let coords = |e: &E| -> [u64; 3] {
        let c = e.coords();
        [canon(c[0]), canon(c[1]), canon(c[2])]
    };
    let points: Vec<Vec<u64>> =
        claims.iter().flatten().map(|c| c.point.iter().flat_map(|e| coords(e)).collect()).collect();
    let mut cc = Vec::new();
    let mut k = 0usize;
    for (x, cs) in claims.iter().enumerate() {
        for c in cs {
            cc.push(ClaimC {
                x: x as u32,
                log_size: c.slot.log_size,
                offset: c.slot.offset,
                point: points[k].as_ptr(),
                npoint: c.point.len() as u64,
                value: coords(&c.value),
            });
            k += 1;
        }
    }
    Ok((cc, points))
}

fn open_pc<E: ChallengeField, F: FsChain>(
    coms: &[&GpuCommitment<'_>],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    pc: ParamsC,
    tr: &mut F,
) -> Result<Vec<u8>, GpuError> {
    if E::DEGREE != 3 || E::FIELD_ID != 0x474C_0307 {
        return Err(GpuError::Refused("field_id".into()));
    }
    if claims.len() != coms.len() {
        return Err(GpuError::Refused("commitment count".into()));
    }
    // The C side reads 3 x log_size words per point: the lengths must agree.
    if claims.iter().flatten().any(|c| c.point.len() != c.slot.log_size as usize)
        || lin.iter().flat_map(|l| &l.terms).any(|t| t.point.len() != t.log_size as usize)
    {
        return Err(GpuError::Refused("slot size or point length".into()));
    }
    if lin.iter().flat_map(|l| &l.terms).any(|t| t.x >= coms.len()) {
        return Err(GpuError::Refused("claim commitment".into()));
    }
    note_opens(coms)?;
    let coords = |e: &E| -> [u64; 3] {
        let c = e.coords();
        [canon(c[0]), canon(c[1]), canon(c[2])]
    };
    let points: Vec<Vec<u64>> =
        claims.iter().flatten().map(|c| c.point.iter().flat_map(|e| coords(e)).collect()).collect();
    let mut cc = Vec::new();
    let mut k = 0usize;
    for (x, cs) in claims.iter().enumerate() {
        for c in cs {
            cc.push(ClaimC {
                x: x as u32,
                log_size: c.slot.log_size,
                offset: c.slot.offset,
                point: points[k].as_ptr(),
                npoint: c.point.len() as u64,
                value: coords(&c.value),
            });
            k += 1;
        }
    }
    let lpoints: Vec<Vec<Vec<u64>>> =
        lin.iter().map(|l| l.terms.iter().map(|t| t.point.iter().flat_map(|e| coords(e)).collect()).collect()).collect();
    let lterms: Vec<Vec<LinTermC>> = lin
        .iter()
        .zip(&lpoints)
        .map(|(l, pts)| {
            l.terms
                .iter()
                .zip(pts)
                .map(|(t, pt)| LinTermC {
                    x: t.x as u32,
                    log_size: t.log_size,
                    offset: t.offset,
                    point: pt.as_ptr(),
                    npoint: t.point.len() as u64,
                    coef: coords(&t.coef),
                })
                .collect()
        })
        .collect();
    let lc: Vec<LinClaimC> = lin
        .iter()
        .zip(&lterms)
        .map(|(l, ts)| LinClaimC { terms: ts.as_ptr(), nterms: ts.len() as u64, value: coords(&l.value) })
        .collect();
    let hs: Vec<*mut c_void> = coms.iter().map(|c| c.h).collect();
    let mut ctx: Ctx<'_, E> = Ctx { tr: tr as &mut dyn FsChain, failed: false, _e: PhantomData };
    let trc = TrC {
        ctx: &mut ctx as *mut Ctx<'_, E> as *mut c_void,
        absorb: cb_absorb::<E>,
        challenge: cb_challenge::<E>,
        index: cb_index::<E>,
    };
    let mut out = std::ptr::null_mut();
    let mut len = 0usize;
    let code = unsafe {
        c2p_gpu_open_lin(hs.as_ptr(), hs.len(), cc.as_ptr(), cc.len(), lc.as_ptr(), lc.len(), &pc, trc, &mut out, &mut len)
    };
    if ctx.failed {
        return Err(GpuError::Transcript);
    }
    rc(code)?;
    let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
    unsafe { c2p_gpu_bytes_free(out) };
    Ok(v)
}

#[cfg(all(test, feature = "c2p_test_seed"))]
mod msc_mask_tests {
    use super::*;

    /// The device MSC masks equal the CPU reference value for value.
    #[test]
    fn device_msc_masks_equal_the_cpu_reference() {
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut k = key;
        let seed = GpuSeed::from_bytes_for_test(&mut k).expect("seed");
        for (inst, rounds) in [(0u32, 1usize), (5, 11), (1329, 17)] {
            let got = seed.msc_masks(inst, rounds).expect("masks");
            assert_eq!(got.len(), 9 * rounds);
            for j in 0..rounds as u64 {
                for e in 0..3u64 {
                    for t in 0..3u64 {
                        let want = zkml_reduction::skel::msc_prove::mask_value(&key, inst, 3 * (j * 3 + e) + t);
                        assert_eq!(got[(9 * j + 3 * e + t) as usize], want, "inst {inst} j {j} e {e} t {t}");
                    }
                }
            }
        }
    }

    /// The flat-counter kernel with a space equals the CPU reference; space 0 equals the old kernel.
    #[test]
    fn device_msc_masks_in_equal_the_cpu_reference_per_space() {
        use zkml_reduction::skel::msc_prove::mask_value_in;
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut k = key;
        let seed = GpuSeed::from_bytes_for_test(&mut k).expect("seed");
        let mut checked = 0usize;
        for (space, inst, c0, n) in [(0u32, 5u32, 0u64, 99usize), (1, 0, 0, 48), (17, 1329, 3, 1000), (4095, 7, 1 << 33, 70)] {
            let got = seed.msc_masks_in(space, inst, c0, n).expect("masks");
            assert_eq!(got.len(), n);
            for (u, g) in got.iter().enumerate() {
                assert_eq!(*g, mask_value_in(&key, space, inst, c0 + u as u64), "space {space} inst {inst} u {u}");
                checked += 1;
            }
        }
        assert_eq!(checked, 99 + 48 + 1000 + 70);
        let old = seed.msc_masks(5, 11).expect("old");
        assert_eq!(old, seed.msc_masks_in(0, 5, 0, 99).expect("new"));
        // another space changes every value
        let a = seed.msc_masks_in(1, 5, 0, 99).expect("a");
        assert!(a.iter().zip(&old).all(|(x, y)| x != y));
        assert!(seed.msc_masks_in(0, 0, 0, 0).expect("empty").is_empty());
    }

    /// Words that differ between two equal-length slices.
    fn diff_count(a: &[u64], b: &[u64]) -> usize {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x != y).count()
    }

    fn secdev_lock() -> std::sync::MutexGuard<'static, ()> {
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// MSC-SJE-MASK-WORDS-HOST: the device words equal the host form (`msc_masks_in`) and the
    /// CPU reference word for word, for 3 (space, inst) and the port degree tables [2,2,3] and
    /// [4,4,4,4] (d' = 4), and the non-port flat form (9 words per round, `msc_masks`).
    #[test]
    fn secdev_mask_words_equal_the_host_form_and_the_reference() {
        use zkml_reduction::skel::msc_prove::mask_value_in;
        let _g = secdev_lock();
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut k = key;
        let seed = GpuSeed::from_bytes_for_test(&mut k).expect("seed");
        let mut checked = 0usize;
        let cases: [(u32, u32, &[usize]); 3] = [(0, 5, &[2, 2, 3]), (17, 1329, &[4, 4, 4, 4]), (4095, 7, &[2, 3, 7, 2, 2])];
        for (space, inst, degs) in cases {
            let n: usize = 3 * degs.iter().map(|d| d + 1).sum::<usize>();
            let host = seed.msc_masks_in(space, inst, 0, n).expect("host form");
            let dev = seed.msc_masks_dev(space, inst, 0, n).expect("device form");
            assert_eq!(dev.words(), n);
            let got = dev.read_for_test().expect("read");
            assert_eq!(diff_count(&got, &host), 0, "space {space} inst {inst}: device words differ from the host form");
            for (u, g) in got.iter().enumerate() {
                assert_eq!(*g, mask_value_in(&key, space, inst, u as u64), "reference: space {space} inst {inst} u {u}");
            }
            // control: one flipped word is seen
            let mut bad = host.clone();
            bad[n / 2] ^= 1;
            assert_eq!(diff_count(&got, &bad), 1, "the comparison does not see a flipped word");
            checked += n;
        }
        // the non-port flat form: u = 9j + 3e + t
        let flat_host = seed.msc_masks(9, 11).expect("flat host");
        let flat_dev = seed.msc_masks_dev(0, 9, 0, 9 * 11).expect("flat dev").read_for_test().expect("read");
        assert_eq!(diff_count(&flat_dev, &flat_host), 0);
        checked += flat_dev.len();
        assert_eq!(checked, 3 * (3 + 3 + 4) + 3 * (5 * 4) + 3 * (3 + 4 + 8 + 3 + 3) + 99);
        // a device word is never all zero (the data is there to scrub)
        assert!(seed.msc_masks_dev(1, 1, 0, 48).expect("dev").any_nonzero_for_test().expect("nz"));
        // refused by name: 0 words
        let e = seed.msc_masks_dev(0, 0, 0, 0).err().expect("0 words must refuse");
        assert!(format!("{e:?}").contains("msc masks dev: 0 words"), "{e:?}");
    }

    /// Separate-author reference (MREF2 label v2): every `fasr.sc.mask.v1` line equals the
    /// device word (`msc_masks_dev`) and the CPU `mask_value_in`, by value. Env MREF2_KAT_DIR.
    #[test]
    fn mref2_mask_kat_equals_the_device_words_and_the_cpu_reference() {
        use sha2::{Digest as _, Sha256};
        use zkml_reduction::skel::msc_prove::mask_value_in;
        const PIN: &str = "38388d0a86979f1409eed5b5a381a1b44b56a0b3387feacfb6ad130b04a54158";
        let _g = secdev_lock();
        let dir = std::env::var("MREF2_KAT_DIR").expect("MREF2_KAT_DIR not set");
        let raw = std::fs::read(format!("{dir}/mref2_kat_label_v2.txt")).expect("read the KAT");
        let sha: String = Sha256::digest(&raw).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(sha, PIN, "MREF2 KAT file sha256 differs from the pin");
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut k = key;
        let seed = GpuSeed::from_bytes_for_test(&mut k).expect("seed");
        let num = |f: &str, n: &str| -> u64 { f.strip_prefix(n).and_then(|x| x.parse().ok()).expect("field") };
        let (mut dev_n, mut cpu_n) = (0usize, 0usize);
        for line in std::str::from_utf8(&raw).expect("utf8").lines() {
            let f: Vec<&str> = line.split(' ').collect();
            if f.len() < 7 || f[0] != "LABEL" || f[1] != "fasr.sc.mask.v1" {
                continue;
            }
            let (a, b, c) = (num(f[2], "a=") as u32, num(f[3], "b=") as u32, num(f[4], "c="));
            let want = u64::from_str_radix(f[7].strip_prefix("value=").expect("value"), 16).expect("hex");
            let dev = seed.msc_masks_dev(a, b, c, 1).expect("device mask").read_for_test().expect("read");
            assert_eq!(dev, vec![want], "device word differs from MREF2: a {a} b {b} c {c}");
            dev_n += 1;
            assert_eq!(mask_value_in(&key, a, b, c), want, "CPU mask_value_in differs from MREF2: a {a} b {b} c {c}");
            cpu_n += 1;
        }
        eprintln!("MREF2_MASK_KAT compared device {dev_n} cpu {cpu_n}");
        assert_eq!((dev_n, cpu_n), (576, 576), "the count of mask lines compared is not 576");
    }

    /// R-201: the drop of a `SecDev` zeroes the buffer before the free (audit reads it back
    /// zero), and a failed scrub is refused by name at the next call (control: inject).
    #[test]
    fn secdev_drop_scrubs_with_a_read_back_zero_and_a_failed_scrub_is_refused() {
        let _g = secdev_lock();
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut k = key;
        let seed = GpuSeed::from_bytes_for_test(&mut k).expect("seed");
        set_scrub_audit_for_test(true);
        let buf = seed.msc_masks_dev(3, 4, 0, 300).expect("dev");
        assert!(buf.any_nonzero_for_test().expect("nz"), "control: the buffer holds secret words before the drop");
        let _ = mem_stats(true);
        drop(buf);
        let st = mem_stats(false);
        set_scrub_audit_for_test(false);
        assert_eq!(st.scrub_checked, 1, "the drop did not scrub and read back exactly 1 buffer");
        assert_eq!(st.scrub_bad, 0, "the buffer was not zero after the scrub");
        // control that fails: a scrub that errors is counted and refused by name at the next call
        set_scrub_inject_for_test(true);
        let b2 = seed.msc_masks_dev(3, 5, 0, 30).expect("dev");
        drop(b2);
        set_scrub_inject_for_test(false);
        let r = seed.msc_masks_dev(3, 6, 0, 30);
        let named = matches!(&r, Err(GpuError::Device(m) | GpuError::Refused(m)) if m.contains("scrub failed: cudaMemset error"));
        assert!(named, "a failed scrub was not refused by name: {:?}", r.as_ref().err());
        assert!(seed.msc_masks_dev(3, 7, 0, 30).is_ok(), "the next call must recover");
    }

    /// The device scatter into a slot equals the host reference slot cell for cell, and the slot
    /// reads zero after `zero`.
    #[test]
    fn device_scatter_equals_the_host_slot_and_zero_clears_it() {
        use zkml_reduction::skel::mask_slot::{layer_slot_cells, layer_space, plan_slot, Unit, LAYER_SLOT_CELLS, R_B_CELLS};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut k = key;
        let seed = GpuSeed::from_bytes_for_test(&mut k).expect("seed");
        let units = [Unit { inst: 3, degs: vec![2, 3, 4, 2, 7] }, Unit { inst: 9, degs: vec![4, 4, 3] }];
        let layer = 5u32;
        let (_, want) = layer_slot_cells(layer, 26, 6, 0, &units, &[], &[], &[], &mut |sp, inst, n| {
            Ok((0..n).map(|c| zkml_reduction::skel::msc_prove::mask_value_in(&key, sp, inst, c)).collect())
        })
        .expect("host slot");
        let all: Vec<usize> = units.iter().flat_map(|u| u.degs.iter().copied()).collect();
        let plan = plan_slot(&all, 0, 0, 0).expect("plan");
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        assert!(slot.read_for_test().expect("read").iter().all(|&w| w == 0));
        let mut g = 0usize;
        for u in &units {
            let deg: Vec<u32> = u.degs.iter().map(|&d| d as u32).collect();
            let base: Vec<u32> = (0..u.degs.len()).map(|j| plan.blocks[g + j] as u32).collect();
            seed.msc_scatter(&slot, layer_space(layer), u.inst, &deg, &base).expect("scatter");
            g += u.degs.len();
        }
        let got = slot.read_for_test().expect("read");
        assert_eq!(got.len(), want.len());
        assert!(got == want, "device slot differs from the host slot");
        assert!(got[..R_B_CELLS as usize].iter().filter(|&&w| w != 0).count() > 100);
        // refusals by name
        assert!(seed.msc_scatter(&slot, 1, 0, &[8], &[0]).is_err());
        assert!(seed.msc_scatter(&slot, 1, 0, &[4], &[LAYER_SLOT_CELLS as u32 - 31]).is_err());
        slot.zero().expect("zero");
        assert!(slot.read_for_test().expect("read").iter().all(|&w| w == 0));
    }

    /// The device FT blinds equal the CPU reference at every cell (FB-O1 (1): from the seed).
    #[test]
    fn device_ftbl_scatter_equals_the_cpu_reference() {
        use zkml_reduction::skel::mask_slot::{ftbl_cell, ftbl_frames, ftbl_value, LAYER_SLOT_CELLS, R_C_START};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(1));
        let mut kk = key;
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let ks = [4u32, 9, 5];
        let off = ftbl_frames(&ks).expect("frames");
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        let l = 3u32;
        for (f, &k) in ks.iter().enumerate() {
            seed.ftbl_scatter(&slot, 1 + l, f as u32, k, (R_C_START + off[f]) as u32).expect("scatter");
        }
        let got = slot.read_for_test().expect("read");
        let mut checked = 0usize;
        for (f, &k) in ks.iter().enumerate() {
            for u in 0..1u64 << k {
                for w in 0..2 {
                    for t in 0..3 {
                        let cell = ftbl_cell(R_C_START + off[f], k, u, w, t).expect("cell");
                        assert_eq!(got[cell as usize], ftbl_value(&key, 1 + l, f as u32, u, w, t), "f {f} u {u} w {w} t {t}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 6 * (16 + 512 + 32));
        // coordinate t = 3 (the zero cell) stays zero
        assert_eq!(got[ftbl_cell(R_C_START + off[0], 4, 0, 0, 3).unwrap() as usize], 0);
        assert!(seed.ftbl_scatter(&slot, 1, 0, 21, 0).is_err());
        assert!(seed.ftbl_scatter(&slot, 1, 0, 14, (LAYER_SLOT_CELLS - 100) as u32).is_err());
    }

    /// The device scalar groups equal the MREF2 label KAT values at their R-S cells (d0 v7 D6, D8,
    /// D14, D17), cell 3 of every group is 0, nothing outside the written groups moves, and the
    /// refusals are by name.
    #[test]
    fn device_scal_scatter_equals_the_mref2_kat_and_stays_in_r_s() {
        use zkml_reduction::skel::mask_slot::{scal_cell, LAYER_SLOT_CELLS, R_S_GROUPS, R_S_START};
        const KAT: &str = include_str!("../../verifier/zkml-reduction/tests/data/mref2_scal_kat_v2.txt");
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let mut kk = key;
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let field = |line: &str, k: &str| -> String {
            line.split(' ').find_map(|w| w.strip_prefix(k)).expect("field").to_string()
        };
        let nq = 419u32;
        let mut slots = std::collections::BTreeMap::new();
        let (mut kat_n, mut grp_n) = (0usize, 0usize);
        for line in KAT.lines().filter(|l| l.starts_with("LABEL fasr.zf.scal.v1 ")) {
            let (a, b, c): (u32, u32, u64) = (field(line, "a=").parse().unwrap(), field(line, "b=").parse().unwrap(), field(line, "c=").parse().unwrap());
            if !slots.contains_key(&a) {
                let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
                seed.scal_scatter(&slot, a, 0, nq).expect("scatter");
                slots.insert(a, slot.read_for_test().expect("read"));
            }
            let got = &slots[&a];
            let want = u64::from_str_radix(&field(line, "value="), 16).unwrap();
            assert_eq!(got[scal_cell(b as u64, c).unwrap() as usize], want, "{line}");
            kat_n += 1;
        }
        assert_eq!(kat_n, 81);
        assert_eq!(slots.len(), 4);
        for (&a, got) in &slots {
            for q in 0..nq {
                assert_eq!(got[scal_cell(q as u64, 3).unwrap() as usize], 0, "a {a} q {q} cell 3");
                grp_n += 1;
            }
            let lo = R_S_START as usize;
            let hi = lo + 4 * nq as usize;
            assert!(got[..lo].iter().all(|&w| w == 0) && got[hi..].iter().all(|&w| w == 0), "a {a}: a cell outside the groups moved");
            assert!(got[lo..hi].iter().filter(|&&w| w != 0).count() > 3 * nq as usize - 8);
        }
        assert_eq!(grp_n, 4 * nq as usize);
        println!("SCAL_DEV kat_values={kat_n} groups={grp_n} spaces={}", slots.len());
        // D14 groups: every MREF2 SCALGROUP line (filter `SCALGROUP `) at its R-S offset
        const GROUPS: &str = include_str!("../../verifier/zkml-reduction/tests/data/mref2_scal_group_v1.txt");
        let (mut line_n, mut cell_n, mut zero_n) = (0usize, 0usize, 0usize);
        for line in GROUPS.lines().filter(|l| l.starts_with("SCALGROUP ")) {
            let (l, q, off): (u32, u64, usize) = (field(line, "l=").parse().unwrap(), field(line, "q=").parse().unwrap(), field(line, "off=").parse().unwrap());
            let got = slots.get(&(1 + l)).expect("space of the SCALGROUP layer");
            assert_eq!(off as u64, scal_cell(q, 0).unwrap(), "{line}");
            for t in 0..3usize {
                let want = u64::from_str_radix(&field(line, &format!("m{t}=")), 16).unwrap();
                assert_eq!(got[off + t], want, "{line} t {t}");
                cell_n += 1;
            }
            assert_eq!(got[off + 3], 0, "{line}");
            assert_eq!(field(line, "c3="), "0", "{line}");
            zero_n += 1;
            line_n += 1;
        }
        assert_eq!((line_n, cell_n, zero_n), (838, 2514, 838));
        println!("SCAL_DEV scalgroup_lines={line_n} cells={cell_n} zero_cells={zero_n}");
        // a window of groups touches only its own cells; the last group of R-S fits
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        seed.scal_scatter(&slot, 1, 100, 50).expect("window");
        seed.scal_scatter(&slot, 1, R_S_GROUPS as u32 - 1, 1).expect("last group");
        seed.scal_scatter(&slot, 1, 7, 0).expect("empty");
        let got = slot.read_for_test().expect("read");
        for (i, &w) in got.iter().enumerate() {
            let i = i as u64;
            let in_win = (R_S_START + 400..R_S_START + 600).contains(&i) || i >= R_S_START + 4 * (R_S_GROUPS - 1) && i < R_S_START + 4 * R_S_GROUPS;
            assert_eq!(w != 0, in_win && (i - R_S_START) % 4 != 3, "cell {i}");
        }
        // refusals by name: past region R-S (host), past the slot (device)
        assert!(format!("{:?}", seed.scal_scatter(&slot, 1, R_S_GROUPS as u32, 1).unwrap_err()).contains("region R-S"));
        assert!(format!("{:?}", seed.scal_scatter(&slot, 1, 0, R_S_GROUPS as u32 + 1).unwrap_err()).contains("region R-S"));
        let small = MaskSlot::new(1000).expect("small");
        assert!(format!("{:?}", seed.scal_scatter(&small, 1, 0, 1).unwrap_err()).contains("past the slot"));
        slot.zero().expect("zero");
        assert!(slot.read_for_test().expect("read").iter().all(|&w| w == 0));
    }

    /// The device masked final `A = V + m kappa(r_t)` equals the host reference (the formula of
    /// MGLUEB `msc_prove::masked_final` over GF(p^3), m = `scalar_from_words` of the R-S cells,
    /// checked against the MREF2 SCALGROUP m words), in place and out of place; a dropped kappa
    /// term or a neighbouring cell would change it; refusals are by name.
    #[test]
    fn device_scal_masked_final_equals_the_host_reference() {
        use zkml_reduction::fasr_next::field::B;
        use zkml_reduction::goldilocks::Goldilocks3 as C;
        use zkml_reduction::skel::mask_slot::{scal_cell, LAYER_SLOT_CELLS, R_S_GROUPS};
        const GROUPS: &str = include_str!("../../verifier/zkml-reduction/tests/data/mref2_scal_group_v1.txt");
        let one = C::from_base(B::from(1u64));
        let masked_final = |v: C, m: C, r: C| v + m * (r * (one - r));
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let mut kk = key;
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        let nq = 419u32;
        seed.scal_scatter(&slot, 1, 0, nq).expect("scatter");
        let cells = slot.read_for_test().expect("read");
        // the m words of the layer-0 SCALGROUP lines are the cells the kernel reads
        let m_of = |q: u32| -> C {
            let o = scal_cell(q as u64, 0).unwrap() as usize;
            C::from_coords(&[B::from(cells[o]), B::from(cells[o + 1]), B::from(cells[o + 2])]).unwrap()
        };
        let mut seen = 0usize;
        for line in GROUPS.lines().filter(|l| l.starts_with("SCALGROUP l=0 ")) {
            let q: u32 = line.split(' ').find_map(|w| w.strip_prefix("q=")).unwrap().parse().unwrap();
            let w: Vec<u64> = (0..3).map(|t| u64::from_str_radix(line.split(' ').find_map(|x| x.strip_prefix(&format!("m{t}="))).unwrap(), 16).unwrap()).collect();
            assert_eq!(m_of(q).coords().iter().map(|&b| canon(b)).collect::<Vec<_>>(), w, "{line}");
            seen += 1;
        }
        assert_eq!(seen, 419);
        // random public inputs from a splitmix stream, canonical words
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            canon(B::from(z ^ (z >> 31)))
        };
        let (q0, n) = (37u32, 301u32);
        let vw: Vec<u64> = (0..3 * n).map(|_| next()).collect();
        let rw: Vec<u64> = (0..3 * n).map(|_| next()).collect();
        let e = |w: &[u64], i: usize| C::from_coords(&[B::from(w[3 * i]), B::from(w[3 * i + 1]), B::from(w[3 * i + 2])]).unwrap();
        let want: Vec<u64> = (0..n as usize).flat_map(|i| masked_final(e(&vw, i), m_of(q0 + i as u32), e(&rw, i)).coords().iter().map(|&b| canon(b)).collect::<Vec<_>>()).collect();
        let dev = MaskSlot::new(4 * 3 * n as u64).expect("dev buffers");
        let nn = 3 * n as u64;
        dev.write_for_test(0, &vw).expect("v");
        dev.write_for_test(nn, &rw).expect("r");
        let p = dev.dev_ptr_for_test();
        unsafe { slot.scal_masked_final(q0, n, p, p.add(nn as usize), p.add(2 * nn as usize)) }.expect("out of place");
        unsafe { slot.scal_masked_final(q0, n, p, p.add(nn as usize), p) }.expect("in place");
        let got = dev.read_for_test().expect("read");
        assert_eq!(&got[2 * nn as usize..3 * nn as usize], &want[..], "out of place");
        assert_eq!(&got[..nn as usize], &want[..], "in place");
        assert_eq!(&got[nn as usize..2 * nn as usize], &rw[..], "r_t moved");
        // the kappa term is live: A differs from V in every element (r_t not 0, 1)
        let moved = (0..n as usize).filter(|&i| got[3 * i..3 * i + 3] != vw[3 * i..3 * i + 3]).count();
        assert_eq!(moved, n as usize);
        // the neighbouring cell is not the secret: a shifted group gives a different answer
        let shifted: Vec<u64> = (0..n as usize).flat_map(|i| masked_final(e(&vw, i), m_of(q0 + 1 + i as u32), e(&rw, i)).coords().iter().map(|&b| canon(b)).collect::<Vec<_>>()).collect();
        assert!(want.iter().zip(&shifted).filter(|(a, b)| a != b).count() > 3 * n as usize - 8, "control: a shifted cell must differ");
        // hand value of MGLUEB `masked_final_by_hand`: V = 7, m = 5, r = 2 gives -3
        let by_hand = masked_final(C::from_base(B::from(7u64)), C::from_base(B::from(5u64)), C::from_base(B::from(2u64)));
        assert_eq!(by_hand, -C::from_base(B::from(3u64)));
        println!("SCAL_MF compared={} in_place={} moved={}", n, n, moved);
        // nq = 0 is a no-op; refusals by name
        unsafe { slot.scal_masked_final(5, 0, p, p, p) }.expect("empty");
        let e1 = unsafe { slot.scal_masked_final(R_S_GROUPS as u32 - 1, 2, p, p, p) }.unwrap_err();
        assert!(format!("{e1:?}").contains("region R-S"), "{e1:?}");
        let host = vec![0u64; 3];
        let e2 = unsafe { slot.scal_masked_final(0, 1, host.as_ptr(), p, p) }.unwrap_err();
        assert!(format!("{e2:?}").contains("not an aligned device pointer"), "{e2:?}");
        let e3 = unsafe { slot.scal_masked_final(0, 1, p, p, (p as *mut u8).add(1) as *mut u64) }.unwrap_err();
        assert!(format!("{e3:?}").contains("not an aligned device pointer"), "{e3:?}");
        let small = MaskSlot::new(1000).expect("small");
        let e4 = unsafe { small.scal_masked_final(0, 1, p, p, p) }.unwrap_err();
        assert!(format!("{e4:?}").contains("past the slot"), "{e4:?}");
        println!("SCAL_MF refusals=4");
    }

    /// A borrowed window inside larger device memory gets the same cells as an owned slot, leaves
    /// every cell outside the window alone, and zeroes only its window; a host pointer and a
    /// misaligned pointer are refused by name.
    #[test]
    fn borrowed_window_scatter_equals_the_owned_slot_and_stays_inside() {
        use zkml_reduction::skel::mask_slot::{layer_space, plan_slot, LAYER_SLOT_CELLS as L};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(5).wrapping_add(9));
        let mut kk = key;
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let degs = [3usize, 7, 2, 4];
        let plan = plan_slot(&degs, 0, 0, 0).expect("plan");
        let deg: Vec<u32> = degs.iter().map(|&d| d as u32).collect();
        let base: Vec<u32> = (0..degs.len()).map(|j| plan.blocks[j] as u32).collect();
        let owned = MaskSlot::new(L).expect("owned");
        seed.msc_scatter(&owned, layer_space(2), 4, &deg, &base).expect("owned scatter");
        let want = owned.read_for_test().expect("read");
        let parent = MaskSlot::new(4 * L).expect("parent");
        let p = parent.dev_ptr_for_test();
        let (a, b) = unsafe { (MaskSlot::borrowed(p.add(L as usize), L).expect("a"), MaskSlot::borrowed(p.add(2 * L as usize), L).expect("b")) };
        seed.msc_scatter(&a, layer_space(2), 4, &deg, &base).expect("a scatter");
        seed.msc_scatter(&b, layer_space(2), 4, &deg, &base).expect("b scatter");
        let got = parent.read_for_test().expect("read");
        let l = L as usize;
        assert!(got[..l].iter().all(|&w| w == 0) && got[3 * l..].iter().all(|&w| w == 0), "wrote outside the windows");
        assert!(got[l..2 * l] == want[..] && got[2 * l..3 * l] == want[..]);
        assert!(want.iter().filter(|&&w| w != 0).count() > 50);
        // a scatter past the window is refused (the window, not the parent, is the bound)
        assert!(seed.msc_scatter(&a, 1, 0, &[4], &[L as u32 - 31]).is_err());
        a.zero().expect("zero a");
        let got = parent.read_for_test().expect("read");
        assert!(got[l..2 * l].iter().all(|&w| w == 0) && got[2 * l..3 * l] == want[..], "zero left its window");
        let mut host = vec![0u64; 8];
        assert!(unsafe { MaskSlot::borrowed(host.as_mut_ptr(), 8) }.is_err());
        assert!(unsafe { MaskSlot::borrowed((p as *mut u8).add(1) as *mut u64, 8) }.is_err());
    }

    /// The layer stash is keyed (layer, kind, instance): a key twice is refused, a layer's units
    /// are counted alone, `clear_layer` drops only that layer, and an empty layer writes nothing.
    #[cfg(feature = "skel")]
    #[test]
    fn layer_stash_is_keyed_and_cleared_at_layer_end() {
        use crate::skel::msc_route::{clear_layer, layer_units, register_unit, scatter_layer, SlotUnit, KIND_FTBL, KIND_ROUNDS};
        let r = SlotUnit::Rounds { space: 7, deg: vec![2, 3], base: vec![0, 16] };
        let f = SlotUnit::Ftbl { space: 7, k: 4, frame: 0 };
        register_unit((90, KIND_ROUNDS, 1), r.clone()).expect("a");
        register_unit((90, KIND_FTBL, 1), f).expect("b");
        register_unit((91, KIND_ROUNDS, 1), r.clone()).expect("c");
        assert!(register_unit((90, KIND_ROUNDS, 1), r).is_err());
        assert_eq!((layer_units(90), layer_units(91), layer_units(92)), (2, 1, 0));
        assert_eq!(unsafe { scatter_layer(92, std::ptr::null_mut(), 26) }, Ok(0));
        unsafe { clear_layer(90, std::ptr::null_mut(), 26) }.expect("clear");
        assert_eq!((layer_units(90), layer_units(91)), (0, 1));
        unsafe { clear_layer(91, std::ptr::null_mut(), 26) }.expect("clear");
        assert_eq!(layer_units(91), 0);
    }

    /// Seed freshness (Z15 addendum): 2 fresh seeds give slot cells that differ in every written
    /// cell; control: 2 equal known seeds give equal cells with the same nonzero count (so the
    /// comparison can fail). run_row.sh refusing a `c2p_test_seed` MANIFEST is the row-level guard.
    #[test]
    fn two_fresh_seeds_differ_in_every_written_cell_and_a_known_seed_repeats() {
        use zkml_reduction::skel::mask_slot::{plan_slot, LAYER_SLOT_CELLS as L};
        let degs = [2usize, 3, 4, 5, 6, 7, 2, 3];
        let plan = plan_slot(&degs, 0, 0, 0).expect("plan");
        let deg: Vec<u32> = degs.iter().map(|&d| d as u32).collect();
        let base: Vec<u32> = (0..degs.len()).map(|j| plan.blocks[j] as u32).collect();
        let cells = |seed: &GpuSeed| {
            let slot = MaskSlot::new(L).expect("slot");
            seed.msc_scatter(&slot, 3, 11, &deg, &base).expect("scatter");
            slot.read_for_test().expect("read")
        };
        let (a, b) = (cells(&GpuSeed::fresh().expect("a")), cells(&GpuSeed::fresh().expect("b")));
        let written = a.iter().zip(&b).filter(|(x, y)| **x != 0 || **y != 0).count();
        assert!(written >= degs.len(), "written cells {written}");
        assert!(a.iter().zip(&b).all(|(x, y)| (*x == 0) == (*y == 0)), "the written cell sets differ");
        assert!(a.iter().zip(&b).filter(|(x, _)| **x != 0).all(|(x, y)| x != y), "a cell repeats across fresh seeds");
        // control: a known seed twice
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8) ^ 0x5a);
        let (mut k1, mut k2) = (key, key);
        let (c, d) = (cells(&GpuSeed::from_bytes_for_test(&mut k1).expect("c")), cells(&GpuSeed::from_bytes_for_test(&mut k2).expect("d")));
        assert!(c == d && c.iter().filter(|&&w| w != 0).count() == written, "control: equal known seeds must repeat");
    }

    /// C1a host form: `scal_words` equals the MREF2 SCALGROUP m words (all 419 groups of layer 0
    /// and the other layers' lines), cell 3 is 0, the D2H counter moves (control: a device-only
    /// scal_scatter does not move it), and a wrong q or space gives other words.
    #[test]
    fn device_scal_words_equal_the_mref2_scalgroup_words() {
        use zkml_reduction::skel::mask_slot::R_S_GROUPS;
        const GROUPS: &str = include_str!("../../verifier/zkml-reduction/tests/data/mref2_scal_group_v1.txt");
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let mut kk = key;
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let hex = |line: &str, k: &str| u64::from_str_radix(line.split(' ').find_map(|x| x.strip_prefix(k)).unwrap(), 16).unwrap();
        let num = |line: &str, k: &str| -> u32 { line.split(' ').find_map(|x| x.strip_prefix(k)).unwrap().parse().unwrap() };
        let mut checked = 0usize;
        let d0 = d2h_count_for_test();
        for line in GROUPS.lines().filter(|l| l.starts_with("SCALGROUP ")) {
            let (l, q) = (num(line, "l="), num(line, "q="));
            let w = seed.scal_words(1 + l, q, 1).expect("words");
            assert_eq!(w.len(), 4);
            assert_eq!(w[..3], [hex(line, "m0="), hex(line, "m1="), hex(line, "m2=")], "{line}");
            assert_eq!(w[3], 0);
            let wrong_q = seed.scal_words(1 + l, q + 1, 1).expect("wrong q");
            assert!(wrong_q[..3] != w[..3], "control: a wrong q must die: {line}");
            let wrong_s = seed.scal_words(2 + l, q, 1).expect("wrong space");
            assert!(wrong_s[..3] != w[..3], "control: a wrong space must die: {line}");
            checked += 1;
        }
        assert_eq!(checked, 838);
        assert!(d2h_count_for_test() - d0 >= 3 * checked as u64, "the copies go through D2H");
        // batch call equals the 1-group calls
        let b = seed.scal_words(1, 5, 3).expect("batch");
        for i in 0..3u32 {
            assert_eq!(b[4 * i as usize..4 * i as usize + 4], seed.scal_words(1, 5 + i, 1).unwrap()[..]);
        }
        assert!(seed.scal_words(1, 0, 0).expect("empty").is_empty());
        assert!(format!("{:?}", seed.scal_words(1, R_S_GROUPS as u32, 1).unwrap_err()).contains("region R-S"));
        println!("SCAL_WORDS checked={checked}");
    }

    /// REAL path: `GpuSeed::scal_words` on a test seed, then the scrub of `home_scalar_from`.
    /// The buffer is zero after it. Control: the cfg(test) mutant switch skips the scrub on the same
    /// path and the buffer then holds the nonzero words, so the zero assertion on it must fail.
    #[test]
    fn home_scalar_buffer_is_scrubbed_and_control_is_not() {
        use crate::resident::reduce::{home_scalar_from, SKIP_SCRUB};
        use std::sync::atomic::Ordering;
        let mut kk: [u8; 32] = core::array::from_fn(|i| i as u8);
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let raw = seed.scal_words(1, 7, 1).expect("raw");
        assert!(raw[..3].iter().any(|&x| x != 0), "the test seed gives nonzero words");
        let mut buf = Vec::new();
        SKIP_SCRUB.store(false, Ordering::SeqCst);
        let m = home_scalar_from(&seed, 1, 7, &mut buf).expect("m");
        assert_eq!(buf.len(), 4);
        assert!(buf.iter().all(|&x| x == 0), "real path: the buffer must be zero after the scrub");
        // control: the mutant skips the scrub on the real path
        SKIP_SCRUB.store(true, Ordering::SeqCst);
        let mut buf2 = Vec::new();
        let m2 = home_scalar_from(&seed, 1, 7, &mut buf2).expect("m mutant");
        SKIP_SCRUB.store(false, Ordering::SeqCst);
        assert_eq!(m, m2);
        assert_eq!(buf2[..3], raw[..3], "control: the mutant leaves the secret words");
        assert!(!buf2.iter().all(|&x| x == 0), "control: the zero assertion fails on the mutant");
        println!("SCAL_SCRUB checked=1 control_nonzero=1");
    }

    /// Z2-B B-1 (device): the home scalar a head unit's arm reads (`home_scalar_key` of its place)
    /// equals the scalar of the committed head scalar cell (`head_scalar_key`) for both head units.
    /// Control: the key of the head layer under `layer_space` (the old key) gives another scalar.
    #[test]
    fn head_home_scalar_equals_the_committed_head_scalar_and_the_layer_key_differs() {
        use crate::resident::reduce::{home_scalar_from, scal_m_noscrub};
        use crate::skel::msc_route::{head_frame_plan, head_scalar_key, home_scalar_key, HEAD_PORT_LAYER};
        use zkml_reduction::skel::mask_slot::layer_space;
        let mut kk: [u8; 32] = core::array::from_fn(|i| 3 * i as u8 + 1);
        let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
        let plan = head_frame_plan(&[("logit_row_batch", 21), ("rowscale_batch", 18)]);
        let mut checked = 0;
        for (u, f) in plan.iter().enumerate() {
            let (space, q) = home_scalar_key(HEAD_PORT_LAYER, &f.place, 0).expect("key");
            let mut buf = Vec::new();
            let m = home_scalar_from(&seed, space, q, &mut buf).expect("arm scalar");
            let (cs, cq) = head_scalar_key(u as u32);
            let committed = seed.scal_words(cs, cq, 1).expect("committed words");
            assert!(committed[..3].iter().any(|&x| x != 0), "the test seed gives nonzero words");
            assert_eq!(m, scal_m_noscrub(&committed), "unit {u}: the arm scalar is the committed scalar");
            let mut bug = Vec::new();
            let m_bug = home_scalar_from(&seed, layer_space(HEAD_PORT_LAYER), f.place.first_q, &mut bug).expect("old key");
            assert!(m_bug != m, "control: the old layer_space key gives another scalar (unit {u})");
            checked += 1;
        }
        assert_eq!(checked, 2);
        println!("HEAD_HOME_SCALAR checked={checked} control_differs={checked}");
    }

    /// Author: Deepak Buddha. Stage C Lane C1-1 GPU twin test.
    #[test]
    fn c1_1_gpu_or14_multi_seed_handoff_matches_cpu_and_verifies_ext() {
        run_c1_1_gpu_or14_multi_seed_handoff_kat();
    }

    #[test]
    fn head_bwd_gpu_round_trip_verifies_and_refusals_by_name() {
        run_head_bwd_gpu_round_trip();
    }
}

/// Author: Deepak Buddha. Stage C Lane C1-1 live GPU twin verification:
/// 1. Commit `OR14_out` (oracle 9, `commit_oracle 8`, `seed_1`, `2^19` pads) on GPU
///    and assert byte-equal root against CPU `pcs::commit`.
/// 2. Drop rows + `restore_rows_device_as_opt_in` (9 -> 8); drop again and assert
///    refusal on an otherwise-valid `[5, 6, 8, 9, 15]` bundle (P2-9); restore (8 -> 8);
///    open via `open_end_multi_seed` at `Params::SETTLED` alongside Step 2 (`M_2`, `B_2`,
///    `OR14_2`, mask 15 under `seed_2`) and verify on production `verify_end_ext`.
/// 3. Negative controls on GPU: equal seed (same handle AND distinct handles with equal
///    bytes), zero-coef linear term, and reserved oracle 10 all refused on GPU.
#[cfg(feature = "c2p_test_seed")]
pub fn run_c1_1_gpu_or14_multi_seed_handoff_kat() {
    use ark_ff::{Field, Zero};
        use zkml_reduction::fasr_next::c2p::pcs::{self, pad_slot_start};
        use zkml_reduction::fasr_next::c2p_verify::gf::E as VerE;
        use zkml_reduction::fasr_next::c2p_verify::verify::{
            self as ver, Commitment as VerCommitment, LinClaim as VerLinClaim, LinTerm as VerLinTerm,
            Params as VerParams, Regime as VerRegime, Shape as VerShape, Statement as VerStatement,
            FIELD_GF3, MODE_H1K3E,
        };
        use zkml_reduction::fasr_next::field::gl3::Gl3;
        use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain};
        use zkml_reduction::goldilocks::Goldilocks as Gl;

        type E = Gl3;
    let p = Params::SETTLED;
    let sh_big = Shape { log_n: 22, log_m: 2 };
    let sh_b = Shape { log_n: 14, log_m: 2 };
        let cfg = |oracle: u32| CommitCfg { layer: END_LAYER, oracle, salted: true, zk: true, zk_e: true };
        let mk_cells = |shape: Shape, oracle: u32, tag: u64| -> Vec<u64> {
            let n = 1usize << shape.log_n;
            let pad = pad_slot_start(shape, cfg(oracle)) as usize;
            let mut x = tag ^ 0x9E37_79B9_7F4A_7C15u64;
            let mut out = vec![0u64; n];
            for v in &mut out[..pad] {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *v = x % 0xFFFF_FFFF_0000_0001u64;
            }
            out
        };
        let eval_slot = |data: &[u64], offset: u64, log_size: u32, pt: &[E]| -> E {
            let len = 1usize << log_size;
            let mut cur: Vec<E> = data[offset as usize..offset as usize + len]
                .iter()
                .map(|&w| E::from_base_prime_field(Gl::from(w)))
                .collect();
            for &r in pt {
                let half = cur.len() / 2;
                let mut next = Vec::with_capacity(half);
                for i in 0..half {
                    next.push(cur[2 * i] + r * (cur[2 * i + 1] - cur[2 * i]));
                }
                cur = next;
            }
            cur[0]
        };
        let to_ver_e = |v: E| -> VerE {
            let mut raw = [0u8; 24];
            let cs = v.to_base_prime_field_elements();
            for (i, c) in cs.into_iter().take(3).enumerate() {
                let w: u64 = ark_ff::PrimeField::into_bigint(c).0[0];
                raw[8 * i..8 * (i + 1)].copy_from_slice(&w.to_le_bytes());
            }
            VerE::from_bytes(&raw).expect("canonical E")
        };

        let seed1_raw: [u8; 32] = core::array::from_fn(|i| 0x11u8.wrapping_add(i as u8));
        let seed2_raw: [u8; 32] = core::array::from_fn(|i| 0x22u8.wrapping_add(i as u8));
        let mut s1_mut = seed1_raw;
        let mut s2_mut = seed2_raw;
        let mut s2_dup_mut = seed2_raw;
        let s1 = GpuSeed::from_bytes_for_test(&mut s1_mut).expect("s1");
        let s2 = GpuSeed::from_bytes_for_test(&mut s2_mut).expect("s2");
        let s2_dup = GpuSeed::from_bytes_for_test(&mut s2_dup_mut).expect("s2_dup");

        let m2_cells = mk_cells(sh_big, ORACLE_MODEL, 0x2001);
        let b2_cells = mk_cells(sh_b, ORACLE_BOUNDARY, 0x2002);
        let or1_cells = mk_cells(sh_big, ORACLE_OPT_OUT, 0x1004);
        let or2_cells = mk_cells(sh_big, ORACLE_OPT_OUT, 0x2004);

        // 1. GPU OR14_out root matches CPU pcs::commit byte-for-byte.
        let cpu_or1 = pcs::commit(&or1_cells, sh_big, cfg(ORACLE_OPT_OUT), &seed1_raw, &p).expect("cpu or1");
        let mut gpu_or1 = GpuCommitment::commit(&s1, &or1_cells, sh_big, cfg(ORACLE_OPT_OUT), &p).expect("gpu or1");
        assert_eq!(gpu_or1.root(), cpu_or1.root(), "GPU OR14_out root must equal CPU byte-for-byte");
        let step1_or_out_root = gpu_or1.root();

        let g_m2 = GpuCommitment::commit(&s2, &m2_cells, sh_big, cfg(ORACLE_MODEL), &p).expect("g_m2");
        let g_b2 = GpuCommitment::commit(&s2, &b2_cells, sh_b, cfg(ORACLE_BOUNDARY), &p).expect("g_b2");
        let g_or2 = GpuCommitment::commit(&s2, &or2_cells, sh_big, cfg(ORACLE_OPT_OUT), &p).expect("g_or2");
        let g_mask2 = GpuCommitment::commit_end_mask_ext(&s2, 20, &p).expect("g_mask2");
        assert_eq!(g_mask2.public().cfg.oracle, ORACLE_END_MASK_EXT);

        // Build 2 linear claims covering [M_2 (0), B_2 (1), OR14_in (2), OR14_out (3)].
        let pt10: Vec<E> = (0..10u64).map(|i| E::from_base_prime_field(Gl::from(3 + i))).collect();
        let pt12: Vec<E> = (0..12u64).map(|i| E::from_base_prime_field(Gl::from(17 + i))).collect();
        let c1 = E::from_base_prime_field(Gl::from(5u64));
        let c2 = E::from_base_prime_field(Gl::from(7u64));
        let c3 = E::from_base_prime_field(Gl::from(11u64));
        let v_lin0 = c1 * eval_slot(&m2_cells, 0, 12, &pt12)
            + c2 * eval_slot(&or1_cells, 0, 12, &pt12)
            + c3 * eval_slot(&or2_cells, 4096, 12, &pt12);
        let v_lin1 = c1 * eval_slot(&b2_cells, 0, 10, &pt10) + c2 * eval_slot(&or1_cells, 8192, 12, &pt12);
        let lin_gpu = vec![
            LinClaim {
                terms: vec![
                    LinTerm { x: 0, offset: 0, log_size: 12, point: pt12.clone(), coef: c1 },
                    LinTerm { x: 2, offset: 0, log_size: 12, point: pt12.clone(), coef: c2 },
                    LinTerm { x: 3, offset: 4096, log_size: 12, point: pt12.clone(), coef: c3 },
                ],
                value: v_lin0,
            },
            LinClaim {
                terms: vec![
                    LinTerm { x: 1, offset: 0, log_size: 10, point: pt10.clone(), coef: c1 },
                    LinTerm { x: 2, offset: 8192, log_size: 12, point: pt12.clone(), coef: c2 },
                ],
                value: v_lin1,
            },
        ];
        let claims: Vec<Vec<Claim<E>>> = vec![vec![]; 5];

        let mk_tr = || Blake3Chain::new(b"tv/c1_1_gpu_kat", MODE_H1K3E, FIELD_GF3, &[0xA5u8; 32]);

        // 2. Drop rows + restore_rows_device_as_opt_in (9 -> 8); then drop again and verify
        // opening an otherwise-valid [5, 6, 8, 9, 15] bundle is refused (P2-9), then restore (8 -> 8).
        let d_or1 = TestDeviceCells::new(&or1_cells).expect("upload or1");
        gpu_or1.drop_rows().expect("drop_rows 1");
        unsafe { gpu_or1.restore_rows_device_as_opt_in(d_or1.ptr(), &p) }.expect("restore 9->8");
        assert_eq!(gpu_or1.public().cfg.oracle, ORACLE_OPT_IN);
        assert_eq!(gpu_or1.root(), step1_or_out_root);

        gpu_or1.drop_rows().expect("drop_rows 2");
        let mut tr_drop = mk_tr();
        let err_drop = open_end_multi_seed(&[&g_m2, &g_b2, &gpu_or1, &g_or2, &g_mask2], &claims, &lin_gpu, &p, &mut tr_drop)
            .unwrap_err();
        assert!(format!("{err_drop:?}").contains("commitment rows dropped"), "got {err_drop:?}");

        unsafe { gpu_or1.restore_rows_device_as_opt_in(d_or1.ptr(), &p) }.expect("restore 8->8");
        assert_eq!(gpu_or1.public().cfg.oracle, ORACLE_OPT_IN);
        assert_eq!(gpu_or1.root(), step1_or_out_root);

        let mut tr_p = mk_tr();
        let wire = open_end_multi_seed(&[&g_m2, &g_b2, &gpu_or1, &g_or2, &g_mask2], &claims, &lin_gpu, &p, &mut tr_p)
            .expect("gpu open_end_multi_seed");
        let dig_p = tr_p.digest();

        let pubs = [g_m2.public(), g_b2.public(), gpu_or1.public(), g_or2.public(), g_mask2.public()];
        let ver_p = VerParams {
            rate0: p.rate0(),
            rate_tail: p.rate_tail(),
            fold: p.fold(),
            final_log: p.final_log(),
            sec_bits: p.sec_bits(),
            ood: p.ood(),
        };
        let cs: Vec<VerCommitment> = pubs
            .iter()
            .map(|r| VerCommitment {
                root: r.root,
                log_n: r.shape.log_n,
                log_m: r.shape.log_m,
                layer: r.cfg.layer,
                oracle: r.cfg.oracle,
                mode: r.cfg.mode(),
            })
            .collect();
        let st = VerStatement {
            field_id: FIELD_GF3,
            regime: VerRegime::Unique,
            params: ver_p,
            layer: END_LAYER,
            mode: MODE_H1K3E,
            shapes: pubs
                .iter()
                .map(|r| VerShape { log_n: r.shape.log_n, log_m: r.shape.log_m, oracle: r.cfg.oracle })
                .collect(),
        };
        let vlin: Vec<VerLinClaim> = lin_gpu
            .iter()
            .map(|lc| VerLinClaim {
                terms: lc
                    .terms
                    .iter()
                    .map(|t| VerLinTerm {
                        oracle: pubs[t.x].cfg.oracle,
                        offset: t.offset,
                        log_size: t.log_size,
                        point: t.point.iter().copied().map(to_ver_e).collect(),
                        coef: to_ver_e(t.coef),
                    })
                    .collect(),
                value: to_ver_e(lc.value),
            })
            .collect();
        let exp = [
            (ORACLE_MODEL, g_m2.root()),
            (ORACLE_OPT_IN, step1_or_out_root),
            (ORACLE_OPT_OUT, g_or2.root()),
        ];
        let mut tr_v = mk_tr();
        ver::verify_end_ext(&mut tr_v, &st, &ver_p, &cs, &vec![vec![]; 5], &vlin, &exp, &wire)
            .expect("verify_end_ext at SETTLED");
        assert_eq!(tr_v.digest(), dig_p, "GPU prover and CPU verifier transcripts must match");

        // 3. Negative controls on GPU:
        // (a) Equal seed on oracle 8 and oracle 9 (same handle AND distinct handle with identical bytes).
        let g_or1_same_ptr = GpuCommitment::commit(&s2, &or1_cells, sh_big, cfg(ORACLE_OPT_IN), &p).expect("same ptr");
        let err_eq_ptr = open_end_multi_seed(
            &[&g_m2, &g_b2, &g_or1_same_ptr, &g_or2, &g_mask2],
            &claims,
            &lin_gpu,
            &p,
            &mut mk_tr(),
        )
        .unwrap_err();
        assert!(format!("{err_eq_ptr:?}").contains("opt_in and opt_out must not share a seed"), "got {err_eq_ptr:?}");

        let g_or1_same_bytes = GpuCommitment::commit(&s2_dup, &or1_cells, sh_big, cfg(ORACLE_OPT_IN), &p).expect("same bytes");
        let err_eq_bytes = open_end_multi_seed(
            &[&g_m2, &g_b2, &g_or1_same_bytes, &g_or2, &g_mask2],
            &claims,
            &lin_gpu,
            &p,
            &mut mk_tr(),
        )
        .unwrap_err();
        assert!(format!("{err_eq_bytes:?}").contains("opt_in and opt_out must not share a seed"), "got {err_eq_bytes:?}");

        // (b) Zero coefficient on LinTerm refused on GPU.
        let mut lin_zero = lin_gpu.clone();
        lin_zero[0].terms[0].coef = E::zero();
        let err_zero = open_end_multi_seed(
            &[&g_m2, &g_b2, &gpu_or1, &g_or2, &g_mask2],
            &claims,
            &lin_zero,
            &p,
            &mut mk_tr(),
        )
        .unwrap_err();
        assert!(format!("{err_zero:?}").contains("zero coefficient"), "got {err_zero:?}");

        // (c) Oracle 11 refused in O_end; a clear claim on the tail 10 refused in mode 7.
        let err_o11 = GpuCommitment::commit(&s2, &b2_cells, sh_b, cfg(ORACLE_HEAD_BWD), &p).err().expect("oracle 11 refused");
        assert!(format!("{err_o11:?}").contains("oracle id"), "got {err_o11:?}");
        let t2_cells = mk_cells(sh_b, ORACLE_TAIL, 0x200A);
        let g_t2 = GpuCommitment::commit(&s2, &t2_cells, sh_b, cfg(ORACLE_TAIL), &p).expect("oracle 10 in O_end");
        let coms6 = [&g_m2, &g_b2, &gpu_or1, &g_or2, &g_t2, &g_mask2];
        let pt9: Vec<E> = (0..9u64).map(|i| E::from_base_prime_field(Gl::from(41 + i))).collect();
        let mut clear10: Vec<Vec<Claim<E>>> = vec![vec![]; 6];
        clear10[4].push(Claim {
            slot: pcs::Subcube { offset: 0, log_size: 9 },
            point: pt9.clone(),
            value: eval_slot(&t2_cells, 0, 9, &pt9),
        });
        let err_clr = open_end_multi_seed(&coms6, &clear10, &lin_gpu, &p, &mut mk_tr()).unwrap_err();
        assert!(format!("{err_clr:?}").contains("secret claim in clear"), "got {err_clr:?}");

        // (d) O_end [5, 6, 8, 9, 10, 15], a term on 10: open, settled verify.
        let c4 = E::from_base_prime_field(Gl::from(13u64));
        let mut lin6 = lin_gpu.clone();
        lin6[1].terms.push(LinTerm { x: 4, offset: 1024, log_size: 10, point: pt10.clone(), coef: c4 });
        lin6[1].value += c4 * eval_slot(&t2_cells, 1024, 10, &pt10);
        let mut tr6 = mk_tr();
        let wire6 = open_end_multi_seed(&coms6, &vec![vec![]; 6], &lin6, &p, &mut tr6).expect("gpu O_end with 10");
        let pubs6 = [g_m2.public(), g_b2.public(), gpu_or1.public(), g_or2.public(), g_t2.public(), g_mask2.public()];
        let cs6: Vec<VerCommitment> = pubs6
            .iter()
            .map(|r| VerCommitment {
                root: r.root,
                log_n: r.shape.log_n,
                log_m: r.shape.log_m,
                layer: r.cfg.layer,
                oracle: r.cfg.oracle,
                mode: r.cfg.mode(),
            })
            .collect();
        let st6 = VerStatement {
            shapes: pubs6.iter().map(|r| VerShape { log_n: r.shape.log_n, log_m: r.shape.log_m, oracle: r.cfg.oracle }).collect(),
            ..st.clone()
        };
        let vlin6: Vec<VerLinClaim> = lin6
            .iter()
            .map(|lc| VerLinClaim {
                terms: lc
                    .terms
                    .iter()
                    .map(|t| VerLinTerm {
                        oracle: pubs6[t.x].cfg.oracle,
                        offset: t.offset,
                        log_size: t.log_size,
                        point: t.point.iter().copied().map(to_ver_e).collect(),
                        coef: to_ver_e(t.coef),
                    })
                    .collect(),
                value: to_ver_e(lc.value),
            })
            .collect();
        let mut tr_v6 = mk_tr();
        ver::verify_end_ext(&mut tr_v6, &st6, &ver_p, &cs6, &vec![vec![]; 6], &vlin6, &exp, &wire6)
            .expect("verify_end_ext with oracle 10 at SETTLED");
        assert_eq!(tr_v6.digest(), tr6.digest(), "O_end with 10: transcripts must match");
        // Control: the same proof with the value of the claim on 10 moved by 1 is refused.
        let mut vlin6_bad = vlin6.clone();
        vlin6_bad[1].value = vlin6_bad[1].value + VerE::ONE;
        let bad = ver::verify_end_ext(&mut mk_tr(), &st6, &ver_p, &cs6, &vec![vec![]; 6], &vlin6_bad, &exp, &wire6);
        assert!(bad.is_err(), "a false claim on 10 must be refused");
        println!(
            "C1_1_GPU_OR14_HANDOFF PASS gpu_eq_cpu_root=1 settled_verify_ext=1 wire_bytes={} oend_tail10_wire_bytes={} neg_controls=6",
            wire.len(),
            wire6.len()
        );
    }

/// The head-backward opening on the device at the settled shape: commit
/// oracle 11 `(26, 6)` and mask 12, open 2 linear claims, verify on the
/// standalone `verify_head_bwd_opening` at `Params::SETTLED` with equal
/// transcripts; refusals by name on the device and on the verifier.
#[cfg(feature = "c2p_test_seed")]
pub fn run_head_bwd_gpu_round_trip() {
    use ark_ff::{Field, Zero};
    use std::time::Instant;
    use zkml_reduction::fasr_next::c2p::pcs::{pad_slot_start, Subcube};
    use zkml_reduction::fasr_next::c2p_verify::gf::E as VerE;
    use zkml_reduction::fasr_next::c2p_verify::verify::{
        self as ver, Commitment as VerCommitment, LinClaim as VerLinClaim, LinTerm as VerLinTerm, Params as VerParams,
        Regime as VerRegime, Shape as VerShape, Site, Statement as VerStatement, FIELD_GF3, MODE_H1K3E,
    };
    use zkml_reduction::fasr_next::field::gl3::Gl3;
    use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain};
    use zkml_reduction::goldilocks::Goldilocks as Gl;

    type E = Gl3;
    let p = Params::SETTLED;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let pad = pad_slot_start(HEAD_SHAPE, HEAD_CFG) as usize;
    assert_eq!(pad, (1 << 26) - (2048 << 6), "2048 pads per row of oracle 11");
    let mut x = 0x0B0B_1111_2222_3333u64;
    let mut cells = vec![0u64; 1 << HEAD_SHAPE.log_n];
    for v in &mut cells[..pad] {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *v = x % 0xFFFF_FFFF_0000_0001u64;
    }
    let eval_slot = |offset: u64, log_size: u32, pt: &[E]| -> E {
        let mut cur: Vec<E> = cells[offset as usize..(offset as usize) + (1 << log_size)]
            .iter()
            .map(|&w| E::from_base_prime_field(Gl::from(w)))
            .collect();
        for &r in pt {
            cur = (0..cur.len() / 2).map(|i| cur[2 * i] + r * (cur[2 * i + 1] - cur[2 * i])).collect();
        }
        cur[0]
    };
    let to_ver_e = |v: E| -> VerE {
        let mut raw = [0u8; 24];
        for (i, c) in v.to_base_prime_field_elements().into_iter().take(3).enumerate() {
            let w: u64 = ark_ff::PrimeField::into_bigint(c).0[0];
            raw[8 * i..8 * (i + 1)].copy_from_slice(&w.to_le_bytes());
        }
        VerE::from_bytes(&raw).expect("canonical E")
    };
    let pt = |n: u32, base: u64| -> Vec<E> { (0..n as u64).map(|i| E::from_base_prime_field(Gl::from(base + 7 * i))).collect() };
    let c = |v: u64| E::from_base_prime_field(Gl::from(v));
    let term = |offset: u64, log_size: u32, base: u64, coef: u64| LinTerm { x: 0, offset, log_size, point: pt(log_size, base), coef: c(coef) };
    let claim = |terms: Vec<LinTerm<E>>| {
        let value = terms.iter().fold(E::zero(), |a, t| a + t.coef * eval_slot(t.offset, t.log_size, &t.point));
        LinClaim { terms, value }
    };
    let lin = vec![
        claim(vec![term(0, 12, 3, 5), term(1 << 20, 12, 101, 7)]),
        claim(vec![term(7 << 22, 10, 211, 11), term(pad as u64 - 4096, 12, 307, 13), term(1 << 25, 11, 401, 17)]),
    ];
    let mut seed_raw: [u8; 32] = core::array::from_fn(|i| 0x7Bu8.wrapping_add(3 * i as u8));
    let seed = GpuSeed::from_bytes_for_test(&mut seed_raw).expect("seed");
    let mk_tr = || Blake3Chain::new(b"tv/head_bwd_gpu", MODE_H1K3E, FIELD_GF3, &[0xB2u8; 32]);

    // Cold run (engine init), then the timed warm run on fresh commitments.
    let t = Instant::now();
    let h0 = GpuCommitment::commit_head_bwd(&seed, &cells, &p).expect("cold commit");
    let cold_commit = ms(t);
    let t = Instant::now();
    let w0 = open_head_bwd_lin(&h0, &lin, &p, &mut mk_tr()).expect("cold open");
    let cold_open = ms(t);
    let root0 = h0.data.root();
    drop(h0);
    let t = Instant::now();
    let h = GpuCommitment::commit_head_bwd(&seed, &cells, &p).expect("commit_head_bwd");
    let commit_ms = ms(t);
    assert_eq!(h.data.root(), root0, "same seed and cells: same root");
    let mut tr_p = mk_tr();
    let t = Instant::now();
    let wire = open_head_bwd_lin(&h, &lin, &p, &mut tr_p).expect("open_head_bwd_lin");
    let open_ms = ms(t);
    assert_eq!(wire, w0, "the opening is deterministic");
    let pubs = h.public();
    let ids: Vec<_> = pubs.iter().map(|r| (r.cfg.layer, r.cfg.oracle, r.cfg.mode(), r.shape.log_n, r.shape.log_m)).collect();
    assert_eq!(ids, [(HEAD_LAYER, 11, 7, 26, 6), (HEAD_LAYER, 12, 7, 21, 1)]);

    let ver_p = VerParams {
        rate0: p.rate0(),
        rate_tail: p.rate_tail(),
        fold: p.fold(),
        final_log: p.final_log(),
        sec_bits: p.sec_bits(),
        ood: p.ood(),
    };
    let cs: Vec<VerCommitment> = pubs
        .iter()
        .map(|r| VerCommitment {
            root: r.root,
            log_n: r.shape.log_n,
            log_m: r.shape.log_m,
            layer: r.cfg.layer,
            oracle: r.cfg.oracle,
            mode: r.cfg.mode(),
        })
        .collect();
    let st = VerStatement {
        field_id: FIELD_GF3,
        regime: VerRegime::Unique,
        params: ver_p,
        layer: HEAD_LAYER,
        mode: MODE_H1K3E,
        shapes: pubs.iter().map(|r| VerShape { log_n: r.shape.log_n, log_m: r.shape.log_m, oracle: r.cfg.oracle }).collect(),
    };
    let vlin: Vec<VerLinClaim> = lin
        .iter()
        .map(|lc| VerLinClaim {
            terms: lc
                .terms
                .iter()
                .map(|t| VerLinTerm {
                    oracle: pubs[t.x].cfg.oracle,
                    offset: t.offset,
                    log_size: t.log_size,
                    point: t.point.iter().copied().map(to_ver_e).collect(),
                    coef: to_ver_e(t.coef),
                })
                .collect(),
            value: to_ver_e(lc.value),
        })
        .collect();
    let none: Vec<Vec<ver::Claim>> = vec![vec![], vec![]];
    let pins = [(ORACLE_HEAD_BWD, h.data.root())];
    let mut tr_v = mk_tr();
    let t = Instant::now();
    ver::verify_head_bwd_opening(&mut tr_v, &st, &ver_p, &cs, &none, &vlin, &pins, &wire).expect("verify_head_bwd_opening");
    let verify_ms = ms(t);
    assert_eq!(tr_v.digest(), tr_p.digest(), "GPU prover and CPU verifier transcripts must match");

    // Verifier refusals on the real proof.
    let mut n_ver = 0;
    let site = |r: Result<(), ver::Refusal>| r.map_err(|e| (e.site, e.why)).expect_err("refused");
    let mut bad_lin = vlin.clone();
    bad_lin[1].value = bad_lin[1].value + VerE::ONE;
    let (s, why) = site(ver::verify_head_bwd_opening(&mut mk_tr(), &st, &ver_p, &cs, &none, &bad_lin, &pins, &wire));
    assert!(s != Site::Statement && s != Site::Input, "a false linear claim on 11 is caught by the proof: {s:?} {why}");
    n_ver += 1;
    let mut clear = none.clone();
    clear[0].push(ver::Claim { offset: 0, log_size: 12, point: vlin[0].terms[0].point.clone(), value: VerE::ONE });
    assert_eq!(
        site(ver::verify_head_bwd_opening(&mut mk_tr(), &st, &ver_p, &cs, &clear, &vlin, &pins, &wire)),
        (Site::Input, "secret claim in clear".into())
    );
    n_ver += 1;
    let mut cross = vlin.clone();
    cross[0].terms.push(VerLinTerm { oracle: ORACLE_BOUNDARY, offset: 0, log_size: 3, point: vec![VerE::ONE; 3], coef: VerE::ONE });
    assert_eq!(
        site(ver::verify_head_bwd_opening(&mut mk_tr(), &st, &ver_p, &cs, &none, &cross, &pins, &wire)),
        (Site::Input, "oracle id: linear claim term outside the opening".into())
    );
    n_ver += 1;
    let mut tail_flip = wire.clone();
    let at = tail_flip.len() - 40;
    tail_flip[at] ^= 1;
    assert!(ver::verify_head_bwd_opening(&mut mk_tr(), &st, &ver_p, &cs, &none, &vlin, &pins, &tail_flip).is_err(), "flipped tail byte");
    n_ver += 1;
    let mut end_st = st.clone();
    end_st.layer = END_LAYER;
    let (s, _) = site(ver::verify_end_ext(&mut mk_tr(), &end_st, &ver_p, &cs, &none, &vlin, &[], &wire));
    assert_eq!(s, Site::Statement, "the O_end door refuses the head opening");
    n_ver += 1;

    // Device refusals by name.
    let mut n_dev = 0;
    let err = |r: Result<Vec<u8>, GpuError>| format!("{:?}", r.expect_err("refused"));
    let mut one = lin.clone();
    one[0].terms.truncate(1);
    assert!(err(open_head_bwd_lin(&h, &one, &p, &mut mk_tr())).contains("fewer than 2 terms"));
    n_dev += 1;
    let mut on_mask = lin.clone();
    on_mask[0].terms[1].x = 1;
    assert!(err(open_head_bwd_lin(&h, &on_mask, &p, &mut mk_tr())).contains("linear claim term on the mask"));
    n_dev += 1;
    let clear_dev = vec![
        vec![Claim { slot: Subcube { offset: 0, log_size: 12 }, point: lin[0].terms[0].point.clone(), value: eval_slot(0, 12, &lin[0].terms[0].point) }],
        vec![],
    ];
    assert!(err(open_layer_lin(&[&h.data, &h.mask], &clear_dev, &lin, &p, &mut mk_tr())).contains("secret claim in clear"));
    n_dev += 1;
    assert!(err(open_head_bwd_lin::<E, _>(&h, &[], &p, &mut mk_tr())).contains("without a linear claim"));
    n_dev += 1;
    let small = Shape { log_n: 14, log_m: 2 };
    let small_cells = vec![0u64; 1 << small.log_n];
    let refuse = |cfg: CommitCfg| format!("{:?}", GpuCommitment::commit(&seed, &small_cells, small, cfg, &p).err().expect("refused"));
    assert!(refuse(CommitCfg { oracle: ORACLE_BOUNDARY, ..HEAD_CFG }).contains("oracle id"), "6 at the head layer");
    assert!(refuse(CommitCfg { oracle: ORACLE_TAIL, ..HEAD_CFG }).contains("oracle id"), "10 at the head layer");
    assert!(refuse(CommitCfg { layer: END_LAYER, ..HEAD_CFG }).contains("oracle id"), "11 in O_end");
    assert!(refuse(CommitCfg { zk_e: false, ..HEAD_CFG }).contains("mode"), "head in mode 3");
    assert!(refuse(CommitCfg { salted: false, zk: false, zk_e: false, ..HEAD_CFG }).contains("mode"), "head in mode 0");
    assert!(refuse(CommitCfg { layer: HEAD_LAYER | 1, ..HEAD_CFG }).contains("layer"), "layer field 0x00020001");
    n_dev += 6;
    let small_data = GpuCommitment::commit(&seed, &small_cells, small, HEAD_CFG, &p).expect("small head data");
    let end_mask = GpuCommitment::commit_zk_mask_e(&seed, 13, END_LAYER, &p).expect("O_end mask 7");
    let mixed = HeadBwdCommit { data: small_data, mask: end_mask };
    assert!(err(open_head_bwd_lin(&mixed, &lin, &p, &mut mk_tr())).contains("commitments are not {11, 12}"));
    n_dev += 1;
    println!(
        "HEAD_BWD_GPU PASS shape=(26,6)+(21,1) wire_bytes={} commit_ms={commit_ms:.1} open_ms={open_ms:.1} verify_ms={verify_ms:.1} \
         cold_commit_ms={cold_commit:.1} cold_open_ms={cold_open:.1} ver_refusals={n_ver} dev_refusals={n_dev}",
        wire.len()
    );
}

#[cfg(test)]
mod owned_commit_tests {
    use super::*;

    /// OwnedGpuCommitment frees GCommit before wiping its seed on drop/wipe_drop.
    #[test]
    fn owned_gpu_commitment_wipes_seed_after_commit_free_and_supports_swap() {
        let p = Params::SETTLED;
        let sh_b = Shape { log_n: 14, log_m: 2 };
        let cfg_b = CommitCfg { layer: END_LAYER, oracle: ORACLE_BOUNDARY, salted: true, zk: true, zk_e: true };
        let mut cells_a = vec![0u64; 1 << sh_b.log_n];
        let mut cells_b = vec![0u64; 1 << sh_b.log_n];
        cells_a[0] = 11;
        cells_b[0] = 29;

        let (_, w0, b0) = seed_counters();

        // 1. commit_owned + try_with_seed_and + std::mem::swap keeps each seed bound.
        let s1 = GpuSeed::fresh().expect("s1");
        let mut ca = OwnedGpuCommitment::commit_owned(s1, &cells_a, sh_b, cfg_b, &p).expect("ca");
        let root_a = ca.root();
        assert_eq!(ca.as_ref().root(), root_a);
        assert_eq!(ca.public().root, root_a);

        let s2 = GpuSeed::fresh().expect("s2");
        let (tag, mut cb) = OwnedGpuCommitment::try_with_seed_and(s2, |s| {
            let c = GpuCommitment::commit(s, &cells_b, sh_b, cfg_b, &p)?;
            Ok::<_, GpuError>((42usize, c))
        })
        .expect("cb");
        assert_eq!(tag, 42);
        let root_b = cb.root();
        assert_ne!(root_a, root_b);

        std::mem::swap(ca.as_mut(), cb.as_mut());
        assert_eq!(ca.root(), root_b);
        assert_eq!(cb.root(), root_a);

        let (_, w_before_wipe, _) = seed_counters();
        ca.wipe_drop().expect("wipe_drop ca");
        let (_, w_after_wipe, b1) = seed_counters();
        assert_eq!(b1, b0, "zero bad seed wipes");
        assert!(w_after_wipe > w_before_wipe, "wipe_drop must wipe its seed immediately");

        let (_, w_before_drop, _) = seed_counters();
        drop(cb);
        let (_, w_after_drop, b2) = seed_counters();
        assert_eq!(b2, b0, "zero bad seed wipes on Drop");
        assert!(w_after_drop > w_before_drop, "Drop must wipe its seed immediately");

        // 2. Failed closure still wipes the seed immediately.
        let (_, w_before_err, _) = seed_counters();
        let s3 = GpuSeed::fresh().expect("s3");
        let res = OwnedGpuCommitment::try_with_seed(s3, |_s| Err::<GpuCommitment<'_>, &'static str>("boom"));
        assert!(res.is_err());
        let (_, w_after_err, b3) = seed_counters();
        assert_eq!(b3, b0);
        assert!(w_after_err > w_before_err, "error path must wipe seed immediately");

        // 3. Step-handoff drop_rows + restore_rows_as_opt_in + wipe_drop on OR14_out.
        let sh_opt = Shape { log_n: 22, log_m: 2 };
        let cfg_opt = CommitCfg { layer: END_LAYER, oracle: ORACLE_OPT_OUT, salted: true, zk: true, zk_e: true };
        let mut opt_cells = vec![0u64; 1 << sh_opt.log_n];
        opt_cells[0] = 77;
        let s4 = GpuSeed::fresh().expect("s4");
        let mut opt_c = OwnedGpuCommitment::commit_owned(s4, &opt_cells, sh_opt, cfg_opt, &p).expect("opt_c");
        let opt_root = opt_c.root();
        opt_c.drop_rows().expect("drop_rows");
        opt_c.restore_rows_as_opt_in(&opt_cells, &p).expect("restore_rows_as_opt_in");
        assert_eq!(opt_c.root(), opt_root, "restore keeps the OR14 commitment root");
        assert_eq!(opt_c.public().cfg.oracle, ORACLE_OPT_IN);
        opt_c.wipe_drop().expect("wipe_drop opt_c");

        let (_, w_end, b_end) = seed_counters();
        assert_eq!(b_end, b0);
        assert!(w_end >= w0 + 4, "all 4 seeds wiped");
    }
}

#[cfg(test)]
mod seed_book_tests {
    use super::*;
    use zkml_reduction::fasr_next::c2p::pcs::MODE_H1K3E;

    fn cfg(oracle: u32) -> CommitCfg {
        CommitCfg { layer: END_LAYER, oracle, salted: true, zk: true, zk_e: true }
    }

    fn cells(shape: Shape, tag: u64) -> Vec<u64> {
        let mut v = vec![0u64; 1 << shape.log_n];
        v[0] = tag;
        v
    }

    fn refused_as(r: Result<GpuCommitment<'_>, GpuError>, head: &str) -> bool {
        matches!(r, Err(GpuError::Refused(w)) if w.starts_with(head))
    }

    /// P1-5: a 2nd fresh commit of 1 (layer, commit oracle) under 1 seed
    /// with another body is refused; the paired mutant accepts.
    #[test]
    fn seed_book_refuses_2nd_body_of_1_oracle_under_1_seed() {
        let p = Params::SETTLED;
        let sh = Shape { log_n: 14, log_m: 2 };
        let sh_or = Shape { log_n: 22, log_m: 2 };
        let s = GpuSeed::fresh().expect("seed");
        let s2 = GpuSeed::fresh().expect("seed 2");
        let a = GpuCommitment::commit(&s, &cells(sh, 11), sh, cfg(ORACLE_BOUNDARY), &p).expect("BR14 body A");
        assert_eq!(registered_root(&s, END_LAYER, ORACLE_BOUNDARY), Some(a.root()));
        let mut refused = 0usize;
        assert!(refused_as(GpuCommitment::commit(&s, &cells(sh, 29), sh, cfg(ORACLE_BOUNDARY), &p), "seed reuse:"));
        refused += 1;
        let redo = GpuCommitment::commit(&s, &cells(sh, 11), sh, cfg(ORACLE_BOUNDARY), &p).expect("same body: a redo");
        assert_eq!(redo.root(), a.root());
        let other = GpuCommitment::commit(&s2, &cells(sh, 29), sh, cfg(ORACLE_BOUNDARY), &p).expect("body B, other seed");
        let or_in = GpuCommitment::commit(&s, &cells(sh_or, 5), sh_or, cfg(ORACLE_OPT_IN), &p).expect("OR14_in, other oracle");
        assert!(refused_as(GpuCommitment::commit(&s, &cells(sh_or, 6), sh_or, cfg(ORACLE_OPT_OUT), &p), "seed reuse:"));
        refused += 1;
        SEED_GUARD_OFF.with(|c| c.set(true));
        let m1 = GpuCommitment::commit(&s, &cells(sh, 29), sh, cfg(ORACLE_BOUNDARY), &p);
        let m2 = GpuCommitment::commit(&s, &cells(sh_or, 6), sh_or, cfg(ORACLE_OPT_OUT), &p);
        SEED_GUARD_OFF.with(|c| c.set(false));
        let mutants = usize::from(m1.is_ok()) + usize::from(m2.is_ok());
        println!("SEED_BOOK refused={refused} of 2 mutants_accepted={mutants} of 2");
        assert_eq!((refused, mutants), (2, 2));

        // P1-8: exact live counts per seed, also inside a wipe target.
        // a, redo, or_in and the 2 mutant handles; refused commits are freed.
        let live_s = 3 + mutants;
        assert_eq!(live_commitments_under(&s), live_s);
        assert_eq!(live_commitments_under(&s2), 1);
        assert_eq!(with_wipe_target(seed_key(&s2), live_commitments), 1);
        assert_eq!(with_wipe_target(seed_key(&s), live_commitments), live_s);
        drop((m1, m2, a, redo, or_in));
        assert_eq!(with_wipe_target(seed_key(&s), live_commitments), 0);
        drop(other);
        assert_eq!(live_commitments_under(&s2), 0);
        let key = seed_key(&s).0;
        s.wipe().expect("wipe s");
        assert!(!book().roots.keys().any(|k| k.0 == key), "a wipe forgets the seed's roots");
        s2.wipe().expect("wipe s2");
    }

    /// P1-6: a handle capped at 2 openings refuses a 3rd; the mutant accepts.
    #[test]
    fn open_cap_refuses_3rd_opening_of_a_retained_handle() {
        let p = Params::SETTLED;
        let sh = Shape { log_n: 14, log_m: 2 };
        let s = GpuSeed::fresh().expect("seed");
        let mut c = GpuCommitment::commit(&s, &cells(sh, 3), sh, cfg(ORACLE_BOUNDARY), &p).expect("commit");
        c.cap_opens(2);
        c.cap_opens(5);
        note_opens(&[&c]).expect("opening 1");
        note_opens(&[&c]).expect("opening 2");
        let e = note_opens(&[&c]).expect_err("opening 3");
        assert!(matches!(&e, GpuError::Refused(w) if w.starts_with("open cap:")), "{e:?}");
        let at_refusal = c.opens();
        assert_eq!(at_refusal, 2);
        OPEN_CAP_OFF.with(|x| x.set(true));
        let m = note_opens(&[&c]);
        OPEN_CAP_OFF.with(|x| x.set(false));
        assert!(m.is_ok(), "the mutant without the cap accepts");
        let uncapped = GpuCommitment::commit(&s, &cells(sh, 3), sh, cfg(ORACLE_BOUNDARY), &p).expect("redo");
        for _ in 0..3 {
            note_opens(&[&uncapped]).expect("no cap");
        }
        println!("OPEN_CAP refused=1 of 1 cap=2 opens_at_refusal={at_refusal} mutant_accepted=1");
        drop((c, uncapped));
        s.wipe().expect("wipe");
    }

    /// The pad recount of PLAN 16.4a: Z-L0 (d') openings per commitment.
    #[test]
    fn zl0_budget_of_mr14_and_br14() {
        let t0 = Params::SETTLED.t0() as usize;
        let need = |q: usize| t0 * q + 3 * (q - 1) + 1;
        let rows = [
            (ORACLE_MODEL, pad_coeffs_of(MODE_H1K3E, ORACLE_MODEL), zl0_max_openings(MODE_H1K3E, ORACLE_MODEL)),
            (ORACLE_BOUNDARY, pad_coeffs_of(MODE_H1K3E, ORACLE_BOUNDARY), zl0_max_openings(MODE_H1K3E, ORACLE_BOUNDARY)),
        ];
        for (o, pads, q) in rows {
            println!("ZL0 oracle={o} pads={pads} a_prime={} q_max={q} need_q1={} need_q2={}", pads / 8, need(1), need(2));
        }
        assert_eq!(t0, 189);
        assert_eq!(rows[0].1..=rows[0].2, (1 << 19)..=341);
        assert_eq!(rows[1].1..=rows[1].2, 4096..=2);
        assert_eq!((need(1), need(2)), (190, 382));
        assert!(rows[0].1 / 8 >= need(2), "MR14: 2 openings fit");
        assert!(rows[1].1 / 8 >= need(2), "BR14: 2 openings fit under D37 (4096 pads)");
    }
}
