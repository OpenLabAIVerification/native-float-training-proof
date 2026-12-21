//! Lane B3-JOIN: N real Llama Nano 8M training steps (default 2), each
//! written as 1 `TVF8STPC` archive (`step0001.tvf8`, ...) and its 329-byte
//! `0xF9` statement (`step0001.f8stm`, ...) for `tv_m2_verify --f8-step`,
//! `--f8-chain` and `--f8-epoch`. Author: Deepak Buddha.
//!
//! Per step t on batch t (TinyStories `train[0:256]` then `train[8192:8448]`
//! for 2 steps, else `train[(t - 1) 256 : t 256]`), all in this process
//! under the step's `seed_end`:
//! A17 scales and the A11 re-cast of the FP32 master on the GPU, the
//! in-process `0xB9` `--training-mode` chain proof of the step model with
//! B3-H and B3-L (no argmax reveal, no secret file), whose BR14 B3 region
//! holds the B3 engine's 57 wgrads and the tied scatter leg, its
//! verification in a fresh process on the public parts only (`--b8-facts -`:
//! the batch, MR14, forward and backward digests and the 57 PubST scales),
//! then the 19-chunk `TVOPT19v5` optimizer proof at AdamW step t over the
//! real rows and those B3 gradients (COL_EG = the B3 floor sums) at the A17
//! PubST scales, whose `O_end` opens the `0xB9` MR14 (rows restored only
//! from equal cells) and BR14 handles (BR_G and BR_G_SCAT tied to the B3
//! region and the floor blocks tied to the backward casts), and the opening of
//! the batch digest at its slot of the dataset root `H_D` (slot j holds
//! `train[j 256 : (j + 1) 256]`; `H_D` in `--out/dataset_root.hex`). Step 2
//! opens the `OR14_out` commitment of step 1 as its `OR14_in`, so
//! `OR14_out(1) == OR14_in(2)`; its rows are the step 1 outputs read back
//! from the committed cells. Stdout carries no secret-derived scalar unless
//! `--debug-metrics`. With `--verify-bin`, each archive is verified by that
//! zero-prover binary in a fresh process as the run goes (`H_D` pinned), and
//! `epoch_manifest.jsonl` gets 1 public row per step; archives outside
//! `--keep-steps` are removed only after their verify passed.
//!
//! Usage (needs `--features cuda_kernels,field_k3,skel,stmt_dev,test-support`):
//!   tv_f8_m2_prove --out DIR --template ZKLL --manifest FILE --data TRAIN_BIN
//!     [--cpu-twin-all] [--steps N] [--verify-bin BIN] [--keep-steps all|CSV]
//!     [--debug-metrics] [--capture-nano-m1 PRIVATE_DIR]
//!   tv_f8_m2_prove --b8-facts EXPECT MAIN B3H B3L | --b8-facts -
//!   tv_f8_m2_prove --tamper KIND IN OUT | --tamper dupbatch|swapb8|stepswap IN OUT FROM

#[allow(dead_code)]
#[path = "../../../verifier/zkml-reduction/src/bin/tv_opt19_verify.rs"]
mod vsrc;

// The standalone verifier's protocol is on stdout. Keep its structured
// response separate from diagnostics, which can also mention "REFUSED".
#[cfg(any(test, all(feature = "cuda_kernels", feature = "field_k3", feature = "skel", feature = "test-support")))]
mod controls {
    #[derive(Debug, PartialEq)]
    pub(super) enum Verdict<'a> {
        Verified,
        OptimizerRefused(&'a str),
        ProtocolError,
    }

    pub(super) fn classify(code: Option<i32>, stdout: &str, receipt_matches: bool) -> Verdict<'_> {
        let mut replies = stdout.lines().filter(|l| l.starts_with("REFUSED") || l.starts_with("TV_F8_STEP VERIFIED"));
        match (code, replies.next(), replies.next()) {
            (Some(0), Some(line), None) if receipt_matches && line.starts_with("TV_F8_STEP VERIFIED ") => Verdict::Verified,
            (Some(1), Some(line), None) if !receipt_matches && line.starts_with("REFUSED F8Step Optimizer (TV_OPT19 REFUSED site=")
                && line.ends_with(')') => Verdict::OptimizerRefused(line),
            _ => Verdict::ProtocolError,
        }
    }

    /// Pick two adjacent, nonzero E4M3 codes of the same sign in one tensor.
    /// Reusing a smaller weight below the maximum preserves the A17 scale.
    pub(super) fn recast_pair(codes: &[u8]) -> Option<(usize, usize)> {
        let largest = codes.iter().map(|c| c & 0x7f).max()?;
        if largest == 0x7f {
            return None;
        }
        let mut positions = [None; 256];
        for (i, &code) in codes.iter().enumerate() {
            positions[usize::from(code)] = Some(i);
        }
        codes.iter().enumerate().find_map(|(i, &code)| {
            let magnitude = code & 0x7f;
            if magnitude > 1 && magnitude < largest {
                positions[usize::from(code - 1)].map(|j| (i, j))
            } else {
                None
            }
        })
    }

    #[cfg(test)]
    mod tests {
        use super::{classify, Verdict::*};

        #[test]
        fn recast_control_keeps_one_scale_and_one_changed_code() {
            use zkml_reduction::tv::recast_a11_ref::recast_fp32_bits;
            for sign in [-1.0_f32, 1.0] {
                let mut words = [1.125_f32, 2.0, 1.0, 0.0].map(|v| (sign * v).to_bits());
                let encode = |w| recast_fp32_bits(w, 0).unwrap().code;
                let codes = words.map(encode);
                let (i, j) = super::recast_pair(&codes).unwrap();
                assert_eq!((i, j), (0, 2));
                words[i] = words[j];
                let other = words.map(encode);
                assert_eq!(codes[i] - other[i], 1);
                assert_eq!(codes.iter().zip(other).filter(|(a, b)| **a != *b).count(), 1);
                assert_eq!(other[1], codes[1]);
            }
            for bad in [&[][..], &[0, 1, 2], &[4, 5], &[3, 0x84, 6], &[3, 4, 0xff]] {
                assert_eq!(super::recast_pair(bad), None);
            }
        }

        #[test]
        fn only_a_single_named_optimizer_refusal_counts() {
            let refusal = "REFUSED F8Step Optimizer (TV_OPT19 REFUSED site=o_end/c2p why=ScReduce)";
            let ok = "TV_F8_STEP VERIFIED step=1";
            assert_eq!(classify(Some(1), refusal, false), OptimizerRefused(refusal));
            assert_eq!(classify(Some(0), ok, true), Verified);
            for code in [None, Some(0), Some(2), Some(101)] {
                assert_eq!(classify(code, refusal, false), ProtocolError);
            }
            for out in ["", "no REFUSED line and no echo of this step", "REFUSED F8Step ArchiveCodec (bad magic)",
                        "REFUSED F8Step Optimizer (read failed)", &format!("{refusal}\n{ok}"), &format!("{refusal}\n{refusal}")] {
                assert_eq!(classify(Some(1), out, false), ProtocolError, "{out}");
            }
            assert_eq!(classify(Some(0), ok, false), ProtocolError);
            assert_eq!(classify(Some(1), refusal, true), ProtocolError);
        }
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel", feature = "test-support"))]
mod prove {
    use std::ffi::c_void;
    use std::io::Write;
    use std::ops::{Deref, DerefMut};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::ptr::{null, null_mut, write_volatile};
    use std::sync::atomic::{compiler_fence, AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use ark_ff::Zero;
    use sha2::{Digest, Sha256};
    use zkml_proto::c2p_gpu::{
        drain_dcache, open_end, open_end_multi_seed, seed_counters, GpuCommitment, GpuSeed, LinClaim as GLinClaim,
        LinTerm as GLinTerm, OwnedGpuCommitment, END_LAYER, ORACLE_BOUNDARY, ORACLE_END_MASK, ORACLE_END_MASK_EXT,
        ORACLE_MODEL, ORACLE_OPT_IN, ORACLE_OPT_OUT, ORACLE_TAIL,
    };
    use zkml_proto::tv::adamw_gpu::{
        a10_clip, nano_model_specs, AdamRecipe, DevSlice, HostScrub, StepTamper, TensorSpec, LLAMA_NANO_8M_PARAMS,
        NANO_LAYERS,
    };
    use zkml_proto::tv::b3_gemm_gpu::{write_br14_wgrads, B3HostGrads, B3Wgrads};
    use zkml_proto::tv::b8_inproc::{self as b8i, B8InProcInput, InProcManifest};
    use zkml_proto::tv::bwd_engine;
    use zkml_proto::tv::nano_m1_capture as capture;
    use zkml_proto::tv::recast_a11_gpu::{recast_master_dev, A11DevScales};
    use zkml_proto::tv::deg5_zc_gpu::{
        replay_on_host_chain, zc_scrub_failures, Kc2HostStatement, Kc2ZcPlanDev, ZcDevOracle,
    };
    use zkml_proto::tv::opt_lean_pack_gpu::{
        self as olp, a17_pack_chunk_dev, a17_pack_otail_dev, a17_rg_patch_dev, check_b3_chunk_dev,
        lookups_b3_chunk_dev, pack_b3_chunk_dev, A17ChunkAt, OptLeanB3ChunkDev, OptLeanB3Geom, OptLeanB3Inputs,
        TvOptLeanHyper,
    };
    use zkml_proto::tv::rg_table_gpu::{
        self as rgg, ext_words, rg_layout, RgDesc, RgInputs, RgLeavesDev, RgMultDev, RgSource, RgTableDev,
        ZkmlTvRgCh, RG_KIND_RANGE,
    };
    use zkml_proto::tv::scale_a17_gpu::{
        self as a17, compute_a17_scales_dev, verify_a17_scales_dev, A17DevBuf, A17DevWord, A17TileShape, A17_TILE,
    };
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{Claim, Shape};
    use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
    use zkml_reduction::fasr_next::fs::{ext_bytes, Blake3Chain, FsChain};
    use zkml_reduction::fasr_next::ft::masked::{ftm_degs, FtmGeom, FtmLayer, FTM_CHILDREN, FTM_LAM, FTM_XI};
    use zkml_reduction::fasr_next::ft_stack::masked::{
        eq_table, ftm_frames, ftm_k, verify_ft_stack_masked, FtmLeaf, FtmLevel, FtmStackOut, FtmStackProof,
        FTM_ROOTS, FTM_ZETA,
    };
    use zkml_reduction::fasr_next::msc::LinClaim;
    use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
    use zkml_reduction::goldilocks::Ext as E;
    use zkml_reduction::skel::msc_prove::cell_in_block;
    use zkml_reduction::tv::a17_opt19_arm as a17a;
    use zkml_reduction::tv::b3_gemm_ver as b3v;
    use zkml_reduction::tv::deg5_zc::prover::ZcMasks;
    use zkml_reduction::tv::dataset_merkle::{self as dm, DatasetTree};
    use zkml_reduction::tv::deg5_zc::ZcPlan;
    use zkml_reduction::tv::f8_contract::{self as f8, F8Mode, F8StepStatement};
    use zkml_reduction::tv::f8_step_wire::{self as sw, F8StepArchive};
    use zkml_reduction::tv::fp32_rne_ref as r;
    use zkml_reduction::tv::m1_bwd_chain::{head_b3::HeadB3Wire, layers_b3::LayersB3Wire};
    use zkml_reduction::tv::opt_lean_gates::{
        otail_helpers, OptForm, N_OTAIL_ATOMS, OT_CE, OT_CF, OT_ST, SC_CE, SC_CF, SC_ST,
    };
    use zkml_reduction::tv::opt_lean_ref::{self as lr, B3ParamIn, GradInt, LeanParamRecord, StepIn};
    use zkml_reduction::tv::run_registration::{batch_offsets, dataset_tree, decode_tokens};
    use zkml_verifier::fasr_next::{DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_STEP_DECLARED, STMT_DEV};
    use zkml_verifier::sound_inference::LeafFracs;

    use super::vsrc::opt19::{self as v, chunk_geo, fe, ChunkGeo, Kind, Pub, Res, GAIN_CHUNK, N, N_CHUNKS};

    const MIB: f64 = 1024.0 * 1024.0;
    /// The declared lr, 6e-4.
    const LR_BITS: u32 = 0x3A1D_4952;
    const GAIN_KV: usize = 1 << 18;
    const CTRL_ROW: usize = 5;
    const ST_CTRL_TILE: usize = 31;
    /// Rows of all 19 chunks in the flat order (17 x 2^19).
    const TOTAL_ROWS: usize = 17 << 19;
    /// `2^62 - 1`, the largest cast-in magnitude.
    const LIM: i64 = (1 << 62) - 1;
    /// Device scratch of the tie evaluator: units, points, partial blocks.
    const OL_UNITS: usize = 256;
    const OL_PTS: usize = 64;
    const OL_PT_WORDS: usize = 72;
    const OL_PARTS: usize = 1 << 16;

    unsafe extern "C" {
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: i32) -> i32;
        fn cudaMemcpy2D(
            dst: *mut c_void,
            dpitch: usize,
            src: *const c_void,
            spitch: usize,
            width: usize,
            height: usize,
            kind: i32,
        ) -> i32;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
        fn zkml_e1ft_prove_masked(inp: *const MftIn, tx: *const MftTx, stream: *mut c_void, st: *mut MftStats) -> i32;
        fn zkml_tv_olin_eval(
            d_src: *const u64,
            src_len: u64,
            h_units: *const u64,
            n_units: u32,
            h_pts: *const u64,
            n_pts: u32,
            d_units: *mut u64,
            d_pts: *mut u64,
            d_part: *mut u64,
            n_part: u64,
            d_out: *mut u64,
            h_out: *mut u64,
            stream: *mut c_void,
        ) -> i32;
    }

    /// `zkml_e1ft_mft_in` of `cuda/e1ft/e1_ft.cu`.
    #[repr(C)]
    #[allow(dead_code)] // fields read by the C side
    struct MftIn {
        t: u32,
        depth: u32,
        leaves: *const u64,
        slot: *const u64,
        slot_cells: u64,
        tail: *const u64,
        tail_cells: u64,
        rb: u64,
        rf: u64,
        rc: u64,
    }

    /// `zkml_e1ft_mft_stats`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    struct MftStats {
        ms_levels: f32,
        ms_ragged: f32,
        ms_deep: f32,
        ms_total: f32,
        dev_b: u64,
        need_b: u64,
        used_b: u64,
        held_b: u64,
        k: u32,
        rounds: u32,
        absorbs: u32,
        squeezes: u32,
        scrubbed: i32,
        scrub_fail: i32,
    }

    /// `zkml_e1ft_tx`.
    #[repr(C)]
    #[allow(dead_code)] // fields read by the C side
    struct MftTx {
        ctx: *mut c_void,
        absorb: unsafe extern "C" fn(*mut c_void, u32, *const u64, u64) -> i32,
        challenge: unsafe extern "C" fn(*mut c_void, u32, *mut u64) -> i32,
    }

    const _: () = {
        use std::mem::{offset_of, size_of};
        assert!(size_of::<MftIn>() == 72 && offset_of!(MftIn, leaves) == 8 && offset_of!(MftIn, rc) == 64);
        assert!(size_of::<MftStats>() == 72 && offset_of!(MftStats, k) == 48 && offset_of!(MftStats, scrubbed) == 64);
        assert!(size_of::<MftTx>() == 24);
    };

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e3
    }

    fn addp(a: u64, b: u64) -> u64 {
        ((u128::from(a) + u128::from(b)) % u128::from(P)) as u64
    }

    fn subp(a: u64, b: u64) -> u64 {
        addp(a, P - b % P)
    }

    /// `out[i] = f(i)` in place on scoped threads; the first error wins.
    fn par_fill<T: Send>(out: &mut [T], f: impl Fn(usize) -> Res<T> + Sync) -> Res<()> {
        let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8).min(64);
        let chunk = out.len().div_ceil(threads).max(1);
        let err = std::sync::Mutex::new(None::<String>);
        std::thread::scope(|s| {
            for (ci, slot) in out.chunks_mut(chunk).enumerate() {
                let (f, err) = (&f, &err);
                s.spawn(move || {
                    for (i, o) in slot.iter_mut().enumerate() {
                        match f(ci * chunk + i) {
                            Ok(x) => *o = x,
                            Err(e) => {
                                if let Ok(mut g) = err.lock() {
                                    g.get_or_insert(e);
                                }
                                return;
                            }
                        }
                    }
                });
            }
        });
        match err.into_inner() {
            Ok(None) => Ok(()),
            Ok(Some(e)) => Err(e),
            Err(_) => Err("par_fill: a worker panicked".into()),
        }
    }

    /// `--debug-metrics`: secret-derived scalars on stdout (off by default).
    static DEBUG_METRICS: AtomicBool = AtomicBool::new(false);
    const DEBUG_TAG: &str = "[DEBUG-METRICS, NOT CLOSED-WEIGHTS]";

    /// `--forge KIND`: a malicious prover of 1 step, never a row of record.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum Forge {
        None = 0,
        /// AdamW on the swapped gradients of `gate_0` and `up_0`.
        GradSwap = 1,
        /// AdamW with a clip factor off the A10 rule of the gradient norm.
        Clip = 2,
        /// Forward and backward use the same one-code variant. AdamW keeps the original masters.
        Recast = 3,
    }

    const FORGES: [(&str, Forge, &str); 3] =
        [("gradswap", Forge::GradSwap, "F-grad-swap"), ("clip", Forge::Clip, "F-clip"), ("recast", Forge::Recast, "F-recast")];

    const ALL_FORGES: [Forge; 3] = [Forge::GradSwap, Forge::Clip, Forge::Recast];

    static FORGE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

    fn forge() -> Forge {
        match FORGE.load(Ordering::Relaxed) {
            1 => Forge::GradSwap,
            2 => Forge::Clip,
            3 => Forge::Recast,
            _ => Forge::None,
        }
    }

    fn forge_name(f: Forge) -> (&'static str, &'static str) {
        FORGES.iter().find(|x| x.1 == f).map_or(("none", "none"), |x| (x.0, x.2))
    }

    /// Under a forge in `kinds`, a refused prover self-check is noted, not fatal.
    fn forge_pass(what: &str, kinds: &[Forge], r: Res<()>) -> Res<()> {
        match (r, forge()) {
            (Err(e), f) if f != Forge::None && kinds.contains(&f) => {
                eprintln!("TV_F8_FORGE prover_check_bypassed kind={} check=\"{what}\": {e}", forge_name(f).0);
                Ok(())
            }
            (r, _) => r,
        }
    }

    fn dbg_on() -> bool {
        DEBUG_METRICS.load(Ordering::Relaxed)
    }

    /// `--debug-join-no-b3`: keep opt19's MR14 cells after a refused restore.
    static JOIN_PROBE: AtomicBool = AtomicBool::new(false);
    thread_local! {
        static PROBE_MR14: std::cell::RefCell<Option<HostScrub<u64>>> = const { std::cell::RefCell::new(None) };
        /// `--forge recast`: (MR14 cell, A11 value, forged 0xB9 value).
        static RECAST_CELLS: std::cell::RefCell<Option<HostScrub<(usize, u64, u64)>>> = const { std::cell::RefCell::new(None) };
    }

    /// A secret-derived value in an error text, shown only with `--debug-metrics`.
    fn redact(x: impl std::fmt::Display) -> String {
        if dbg_on() { x.to_string() } else { "<redacted>".into() }
    }

    // ---- Device helpers

    fn h2d(dst: &mut A17DevBuf<u64>, at: usize, src: &[u64]) -> Res<()> {
        if at.checked_add(src.len()).is_none_or(|e| e > dst.len()) {
            return Err(format!("h2d [{at}, +{}) past {} words", src.len(), dst.len()));
        }
        // SAFETY: the span was checked against `dst`.
        let rc = unsafe {
            cudaMemcpy(dst.as_mut_ptr().add(at) as *mut c_void, src.as_ptr() as *const c_void, 8 * src.len(), 1)
        };
        if rc != 0 { Err(format!("h2d cudaMemcpy rc={rc}")) } else { Ok(()) }
    }

    fn d2d(dst: &mut A17DevBuf<u64>, at: usize, src: &A17DevBuf<u64>, src_at: usize, n: usize) -> Res<()> {
        if src_at.checked_add(n).is_none_or(|e| e > src.len()) || at.checked_add(n).is_none_or(|e| e > dst.len()) {
            return Err(format!("d2d [{src_at}, +{n}) of {} into [{at}, +{n}) of {} words", src.len(), dst.len()));
        }
        // SAFETY: both spans were checked.
        let rc = unsafe {
            cudaMemcpy(dst.as_mut_ptr().add(at) as *mut c_void, src.as_ptr().add(src_at) as *const c_void, 8 * n, 3)
        };
        if rc != 0 { Err(format!("d2d cudaMemcpy rc={rc}")) } else { Ok(()) }
    }

    /// `n` words inside 1 buffer, the 2 spans apart.
    fn d2d_in(b: &mut A17DevBuf<u64>, at: usize, src_at: usize, n: usize) -> Res<()> {
        let fits = at.max(src_at).checked_add(n).is_some_and(|e| e <= b.len());
        if !fits || (at < src_at + n && src_at < at + n) {
            return Err(format!("d2d_in [{src_at}, +{n}) to [{at}, +{n}) of {} words", b.len()));
        }
        let dst = b.as_mut_ptr().wrapping_add(at) as *mut c_void;
        let src = b.as_ptr().wrapping_add(src_at) as *const c_void;
        // SAFETY: both spans lie inside `b` and do not overlap.
        let rc = unsafe { cudaMemcpy(dst, src, 8 * n, 3) };
        if rc != 0 { Err(format!("d2d_in cudaMemcpy rc={rc}")) } else { Ok(()) }
    }

    fn copy_u32(dst: *mut u32, src: *const u32) -> Res<()> {
        // SAFETY: both are live 1-word device allocations.
        let rc = unsafe { cudaMemcpy(dst as *mut c_void, src as *const c_void, 4, 3) };
        if rc != 0 { Err(format!("clip word d2d rc={rc}")) } else { Ok(()) }
    }

    fn read_u32(src: *const u32) -> Res<u32> {
        let mut w = 0u32;
        // SAFETY: `src` is a live 1-word device allocation.
        let rc = unsafe { cudaMemcpy(&mut w as *mut u32 as *mut c_void, src as *const c_void, 4, 2) };
        if rc != 0 { Err(format!("clip word d2h rc={rc}")) } else { Ok(w) }
    }

    fn sync() -> Res<()> {
        // SAFETY: no arguments.
        let rc = unsafe { cudaDeviceSynchronize() };
        if rc != 0 { Err(format!("cudaDeviceSynchronize rc={rc}")) } else { Ok(()) }
    }

    fn dev_used() -> u64 {
        let (mut f, mut t) = (0usize, 0usize);
        // SAFETY: 2 out pointers to locals.
        if unsafe { cudaMemGetInfo(&mut f, &mut t) } != 0 {
            return 0;
        }
        t.saturating_sub(f) as u64
    }

    /// Device-wide used bytes, polled every 5 ms on a side thread.
    struct VramSampler {
        peak: Arc<AtomicU64>,
        stop: Arc<AtomicBool>,
        h: Option<std::thread::JoinHandle<()>>,
    }

    impl VramSampler {
        fn start() -> Self {
            let peak = Arc::new(AtomicU64::new(dev_used()));
            let stop = Arc::new(AtomicBool::new(false));
            let (pk, st) = (peak.clone(), stop.clone());
            let h = std::thread::spawn(move || {
                while !st.load(Ordering::Relaxed) {
                    pk.fetch_max(dev_used(), Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(5));
                }
            });
            Self { peak, stop, h: Some(h) }
        }
        fn peak(&self) -> u64 {
            self.peak.fetch_max(dev_used(), Ordering::Relaxed).max(dev_used())
        }
    }

    impl Drop for VramSampler {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.h.take() {
                let _ = h.join();
            }
        }
    }

    /// Volatile zero writes over the whole capacity, then a fence.
    fn wipe_vec<T: Copy>(v: &mut Vec<T>, z: T) {
        let p = v.as_mut_ptr();
        for i in 0..v.capacity() {
            // SAFETY: `i` is inside the allocation and the write reads nothing.
            unsafe { write_volatile(p.add(i), z) };
        }
        compiler_fence(Ordering::SeqCst);
    }

    trait Blank: Copy {
        const ZERO: Self;
    }

    impl Blank for u8 {
        const ZERO: u8 = 0;
    }

    impl Blank for u32 {
        const ZERO: u32 = 0;
    }

    impl Blank for i32 {
        const ZERO: i32 = 0;
    }

    impl Blank for i64 {
        const ZERO: i64 = 0;
    }

    impl Blank for u64 {
        const ZERO: u64 = 0;
    }

    impl Blank for B3ParamIn {
        const ZERO: B3ParamIn =
            B3ParamIn { w: 0, m: 0, v: 0, g: GradInt { n: 0, e_g: 0 }, g_scat: None, dmask: false };
    }

    impl Blank for [u64; 3] {
        const ZERO: [u64; 3] = [0; 3];
    }

    impl Blank for E {
        const ZERO: E = <E as ark_ff::AdditiveGroup>::ZERO;
    }

    impl Blank for B {
        const ZERO: B = <B as ark_ff::AdditiveGroup>::ZERO;
    }

    impl Blank for (u64, u64) {
        const ZERO: (u64, u64) = (0, 0);
    }

    impl Blank for (u32, u32, u32) {
        const ZERO: (u32, u32, u32) = (0, 0, 0);
    }

    const ZERO_ATOMS: lr::Atoms = lr::Atoms {
        w: 0,
        m: 0,
        v: 0,
        g: 0,
        g_scat: 0,
        c: 0,
        c_e: 0,
        c_f: 0,
        s_t: 0,
        w_next: 0,
        m_next: 0,
        v_next: 0,
        g_sq: 0,
        w8_code: 0,
        w8_field: 0,
    };

    /// A library record (secret cells and atoms), wiped on drop.
    struct RecWipe(LeanParamRecord);

    impl Deref for RecWipe {
        type Target = LeanParamRecord;
        fn deref(&self) -> &LeanParamRecord {
            &self.0
        }
    }

    impl Drop for RecWipe {
        fn drop(&mut self) {
            wipe_vec(&mut self.0.cells, 0);
            // SAFETY: `atoms` is a live exclusive place and the write reads nothing.
            unsafe { write_volatile(&mut self.0.atoms, ZERO_ATOMS) };
            compiler_fence(Ordering::SeqCst);
        }
    }

    fn pack_rec(p: &B3ParamIn, kids: (u32, u32), st: &StepIn) -> Result<RecWipe, lr::LeanError> {
        lr::pack_b3_record(p, kids, st).map(RecWipe)
    }

    /// Secret host words, wiped on drop (every exit path, `?` included).
    struct Wiped<T: Blank>(Vec<T>);

    impl<T: Blank> Default for Wiped<T> {
        fn default() -> Self {
            Wiped(Vec::new())
        }
    }

    impl<T: Blank> Deref for Wiped<T> {
        type Target = Vec<T>;
        fn deref(&self) -> &Vec<T> {
            &self.0
        }
    }

    impl<T: Blank> DerefMut for Wiped<T> {
        fn deref_mut(&mut self) -> &mut Vec<T> {
            &mut self.0
        }
    }

    impl<T: Blank> Drop for Wiped<T> {
        fn drop(&mut self) {
            wipe_vec(&mut self.0, T::ZERO);
        }
    }

    /// ZC mask cells drawn by the library, wiped on drop.
    struct ZcWipe(ZcMasks);

    impl Drop for ZcWipe {
        fn drop(&mut self) {
            for b in self.0.blocks.iter_mut() {
                wipe_vec(b, B::zero());
            }
            wipe_vec(&mut self.0.homes, [B::zero(); 4]);
        }
    }

    /// OS entropy for the mask cells, uniform below p; wiped on drop.
    struct Ent {
        buf: Wiped<u8>,
        at: usize,
    }

    impl Ent {
        fn new() -> Self {
            Ent { buf: Wiped::default(), at: 0 }
        }
        fn fe(&mut self) -> Res<u64> {
            loop {
                if self.at + 8 > self.buf.len() {
                    self.buf.resize(1 << 16, 0);
                    getrandom::getrandom(&mut self.buf[..]).map_err(|e| format!("getrandom: {e}"))?;
                    self.at = 0;
                }
                let mut w = [0u8; 8];
                w.copy_from_slice(&self.buf[self.at..self.at + 8]);
                self.at += 8;
                let x = u64::from_le_bytes(w);
                if x < P {
                    return Ok(x);
                }
            }
        }
    }
    /// s_T of tile t of chunk k: the public PubST column (0 off the real tiles).
    fn tile_st(pb: &Pub, k: usize, t: usize) -> i32 {
        pb.pst.column.get(v::ST_SLICE as usize * k + t).map_or(0, |&s| s as i32)
    }

    /// The signed integer of a cast-in field word.
    fn n_of(w: u64) -> i64 {
        if w < 1 << 62 { w as i64 } else { -((P - w) as i64) }
    }

    /// e_G of row x of chunk k on 1 leg: its piece's floor sum plus the
    /// constant; 0 off the pieces (the chunk 18 gains and padding).
    fn row_eg(pb: &Pub, fl: &[i32], k: usize, x: usize, scat: bool) -> i32 {
        let x = x as u64;
        let Some(p) = pb.pieces.iter().find(|p| p.chunk == k && p.scat == scat && p.row <= x && x < p.row + (1 << p.m))
        else {
            return 0;
        };
        p.terms.iter().fold(p.cst as i32, |a, t| {
            let i = t.slot + (((x - p.row) >> t.lo) & ((1 << (t.hi - t.lo)) - 1));
            a + fl[t.blk * v::FL_BLK as usize + i as usize]
        })
    }

    /// The FP32 gradient word of a row: the cast-in of N at e_G (the tied
    /// embedding: the RNE sum of both legs).
    fn g_word(p: &B3ParamIn) -> Res<u32> {
        let c = |g: GradInt| r::cast_in(g.n, g.e_g).map_err(|e| format!("cast_in: {e:?}"));
        match p.g_scat {
            Some(s) => r::add(c(p.g)?, c(s)?).map_err(|e| format!("tied add: {e:?}")),
            None => c(p.g),
        }
    }

    /// The circuit atoms of 1 record: cells, bridges (the tied embedding adds
    /// the scatter integer last), scalars, then the 4 A17 atoms.
    fn row_atoms(kd: &Kind, rec: &LeanParamRecord, k: usize, x: usize, a17: [u64; 4]) -> Res<Wiped<u64>> {
        let a = &rec.atoms;
        let mut vals = Wiped(Vec::with_capacity(rec.cells.len() + 19));
        vals.extend_from_slice(&rec.cells);
        vals.extend([a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field]);
        if kd.form == OptForm::B3Embed {
            vals.push(a.g_scat);
        }
        vals.extend([a.c, a.c_e, a.c_f, a.s_t]);
        vals.extend(a17);
        if vals.len() != kd.nf {
            return Err(format!("chunk {k} row {x}: {} atoms, the circuit has {}", vals.len(), kd.nf));
        }
        Ok(vals)
    }

    /// Heap kids of row x: nodes 2x and 2x + 1; row 0 adds +0 and +0.
    fn kids(heap: &[u32], x: usize) -> (u32, u32) {
        if x == 0 { (0, 0) } else { (heap[2 * x], heap[2 * x + 1]) }
    }

    /// The atoms of row x of chunk k packed from `p` with heap kids `kd2`.
    fn atoms_of(pb: &Pub, w: &Wit, k: usize, x: usize, p: &B3ParamIn, kd2: (u32, u32)) -> Res<Wiped<u64>> {
        let geo = chunk_geo(k);
        let stx = StepIn { s_t: tile_st(pb, k, x >> geo.tile_shift), ..w.st };
        let rec = pack_rec(p, kd2, &stx).map_err(|e| format!("chunk {k} row {x}: {e:?}"))?;
        row_atoms(&pb.kinds[geo.kind], &rec, k, x, a17_atoms(w, k, x, p.w)?)
    }

    /// Per chunk and tile: the A17 amax key and its first row in the tile.
    fn a17_tiles(rows: &[Wiped<B3ParamIn>]) -> Vec<Vec<(u32, usize)>> {
        rows.iter()
            .enumerate()
            .map(|(k, r)| {
                let geo = chunk_geo(k);
                r.chunks(1 << (geo.log - geo.top_bits))
                    .map(|t| {
                        t.iter().enumerate().fold((0u32, 0usize), |b, (i, p)| if a17a::a17_key(p.w) > b.0 { (a17a::a17_key(p.w), i) } else { b })
                    })
                    .collect()
            })
            .collect()
    }

    /// The 2^11 T_ST slot amax keys (0 off the 19 chunk slices).
    fn a17_slot_keys(a17t: &[Vec<(u32, usize)>]) -> Vec<u32> {
        let mut keys = vec![0u32; a17a::A17_OT_ROWS];
        for (k, ts) in a17t.iter().enumerate() {
            for (t, &(key, _)) in ts.iter().enumerate() {
                keys[v::ST_SLICE as usize * k + t] = key;
            }
        }
        keys
    }

    /// The A17 atoms (sel, gap_lo, gap_hi, amax) of row x of chunk k for word `w`.
    fn a17_atoms(wit: &Wit, k: usize, x: usize, w: u32) -> Res<[u64; 4]> {
        let geo = chunk_geo(k);
        let ts = geo.log - geo.top_bits;
        let &(amax, arg) = wit.a17t[k].get(x >> ts).ok_or_else(|| format!("chunk {k} row {x}: no A17 tile"))?;
        let c = a17a::pack_a17_row(w, amax, x & ((1 << ts) - 1) == arg);
        Ok([c.sel, c.gap_lo, c.gap_hi, u64::from(amax)])
    }

    /// The host twin of the 11 A17 O_tail columns (column-major, 2^11 each).
    fn a17_otail_twin(pb: &Pub, wit: &Wit, st: &[u64]) -> Res<Wiped<u64>> {
        let keys = a17_slot_keys(&wit.a17t);
        let cells = a17a::pack_a17_otail(&keys, &st_of_words(st), &pb.ot.tile_map, a17a::A17_GRAIN_D32)?;
        let n = a17a::A17_OT_ROWS;
        let mut out = Wiped(vec![0u64; a17a::A17_OT_CELLS * n]);
        for (s, row) in cells.iter().enumerate() {
            for (c, &x) in row.iter().enumerate() {
                out[c * n + s] = x;
            }
        }
        Ok(out)
    }

    /// The signed T_ST of each field word.
    fn st_of_words(st: &[u64]) -> Vec<i64> {
        st.iter().map(|&x| if x > P / 2 { -((P - x) as i64) } else { x as i64 }).collect()
    }

    /// Chunk and row of flat row `i` over all 19 chunks (padding rows last).
    fn flat_row(i: usize) -> (usize, usize) {
        v::chunk_of_flat(i as u64)
    }

    /// The A10 top over the 19 heap roots in the 2^24 tree's order: the 4
    /// embedding roots in pairs, then the 15 dense roots, 13 pads of +0, then
    /// 5 levels of FP32 RNE adds.
    fn top_nu(roots: &[u32]) -> Res<u32> {
        if roots.len() != N_CHUNKS {
            return Err(format!("A10 top: {} roots", roots.len()));
        }
        let e = |x: r::Refusal| format!("A10 top: {x:?}");
        let mut lvl = Wiped(vec![0u32; 1 << (r::NORM_TREE_LOG - v::K as u32)]);
        lvl[0] = r::add(roots[0], roots[1]).map_err(e)?;
        lvl[1] = r::add(roots[2], roots[3]).map_err(e)?;
        lvl[2..2 + N_CHUNKS - v::N_EMB_CHUNKS].copy_from_slice(&roots[v::N_EMB_CHUNKS..]);
        let mut n = lvl.len();
        while n > 1 {
            for i in 0..n / 2 {
                lvl[i] = r::add(lvl[2 * i], lvl[2 * i + 1]).map_err(e)?;
            }
            n /= 2;
        }
        Ok(lvl[0])
    }

    /// The A10 top cells at `T_TOP`: per add the Tree cells of a B.3 record
    /// with kids (l, r); the Sv, Den, U cells of 1 clip record (`m =
    /// max_norm`, `v = nu`, `g = +0`, `b1 = b2 = bc2s = 1`, `eps = clip_eps`);
    /// the min. Every output against FP32 RNE; returns the cells and checks.
    fn top_witness(pb: &Pub, ah: &r::AdamHyper, roots: &[u32]) -> Res<(Wiped<u64>, usize)> {
        let [max_norm, clip_eps] = v::CLIP_BITS;
        let rec = AdamRecipe::NANO;
        if (max_norm, clip_eps) != (rec.max_norm, rec.clip_eps) || v::NORM_TREE_LOG != r::NORM_TREE_LOG {
            return Err("the verifier's A10 words differ from AdamRecipe::NANO".into());
        }
        let hyper = r::AdamHyper { b1: r::ONE, b2: r::ONE, bc2s: r::ONE, eps: clip_eps, ..*ah };
        let st = StepIn { hyper, c: r::ONE, s_t: 0 };
        let p0 = B3ParamIn { w: 0, m: 0, v: 0, g: GradInt { n: 0, e_g: 0 }, g_scat: None, dmask: true };
        let pack = |p: &B3ParamIn, kids: (u32, u32)| {
            pack_rec(p, kids, &st).map(|mut x| Wiped(std::mem::take(&mut x.0.cells))).map_err(|e| format!("A10 top record: {e:?}"))
        };
        let fail = |x: r::Refusal| format!("A10 top: {x:?}");
        let three = |c: &[u64], at: usize| [c[at], c[at + 1], c[at + 2]];
        let [tree, sv, den, u] = pb.ot.spans;
        if roots.len() != N_CHUNKS {
            return Err(format!("A10 top: {} roots", roots.len()));
        }
        let (mut words, mut adds) = (Wiped(Vec::with_capacity(v::TOP_ADDS)), Vec::with_capacity(v::TOP_ADDS));
        let mut checks = 0usize;
        for &(l, rr) in &v::top_adds()? {
            let word = |n: v::TopIn| match n {
                v::TopIn::Root(k) => roots[k],
                v::TopIn::Add(j) => words[j],
            };
            let (a, b) = (word(l), word(rr));
            let cells = pack(&p0, (a, b))?;
            let s = r::add(a, b).map_err(fail)?;
            if three(&cells, tree.0 + v::TREE_OUT) != v::efh(s) {
                return Err(format!("A10 top add {}: the Tree output differs from FP32 RNE", adds.len()));
            }
            words.push(s);
            adds.push(cells);
            checks += 1;
        }
        let nu = words[v::TOP_ADDS - 1];
        if nu != top_nu(roots)? {
            return Err("A10 top: the 18 adds differ from the 2^24 tree's top".into());
        }
        let ct = r::clip_tail(nu, max_norm, clip_eps).map_err(fail)?;
        let clip = pack(&B3ParamIn { m: max_norm, v: nu, ..p0 }, (0, 0))?;
        let sv_out = [clip[sv.0 + sv.1 - 2], clip[sv.0 + sv.1 - 1], u64::from(clip[sv.0 + 3] == 0)];
        let outs = [(sv_out, ct.norm), (three(&clip, den.0 + den.1 - 3), ct.denom), (three(&clip, u.0 + u.1 - 3), ct.ratio)];
        for (i, (got, want)) in outs.iter().enumerate() {
            if *got != v::efh(*want) {
                return Err(format!("A10 clip record output {i} (sqrt, +clip_eps, div) differs from FP32 RNE"));
            }
            checks += 1;
        }
        let (key, k1) = ((clip[u.0 + u.1 - 3] << 23) + clip[u.0 + u.1 - 2], u64::from(v::ONE_W));
        let b = u64::from(key >= k1);
        let t = if b == 1 { key - k1 } else { k1 - 1 - key };
        if t >> 31 != 0 || (if b == 1 { v::ONE_W } else { ct.ratio }) != ct.c {
            return Err("A10 top: the min differs from the clip tail".into());
        }
        checks += 1;
        let mins = Wiped(vec![b, t & 0xFF_FFFF, t >> 24]);
        let mut top = Wiped(vec![0u64; v::TOP_SPAN as usize]);
        for &(at, src) in &pb.ot.top {
            top[(at - v::T_TOP) as usize] = match src {
                v::TopSrc::Add(i, j) => adds[i][j],
                v::TopSrc::Clip(j) => clip[j],
                v::TopSrc::Min(j) => mins[j],
            };
        }
        Ok((top, checks))
    }

    /// The O_tail home of tie scalar `sc`.
    fn tie_home(sc: usize) -> Res<u64> {
        v::TIE_SCALARS.iter().position(|&s| s == sc).map(|j| v::T_SCAL + j as u64).ok_or_else(|| "tie home".into())
    }

    /// An O_tail cell the checks read (c, c_e, c_f, helpers, s_T, root
    /// slots, top cells); `over` replaces cells, the helpers follow c_e.
    fn ot_cell(cx: &Ctx, st: &[u64], over: &[(u64, u64)], at: u64) -> Res<u64> {
        if let Some(&(_, x)) = over.iter().find(|o| o.0 == at) {
            return Ok(x);
        }
        let s0 = &cx.scal[0];
        let rel = |lo: u64, n: u64| at.checked_sub(lo).filter(|&i| i < n).map(|i| i as usize);
        if let Some(j) = rel(v::T_SCAL, v::TIE_SCALARS.len() as u64) {
            return Ok(s0[v::TIE_SCALARS[j]]);
        }
        if let Some(j) = rel(v::T_HELP, 2) {
            return Ok(otail_helpers(ot_cell(cx, st, over, tie_home(SC_CE)?)?)?[j]);
        }
        if let Some(j) = rel(v::T_ST, v::OT_N as u64) {
            return Ok(st[j]);
        }
        if let Some(j) = rel(v::T_ROOT, v::ROOT_SPAN) {
            return Ok(cx.rootc[j]);
        }
        if let Some(j) = rel(v::T_TOP, v::TOP_SPAN) {
            return Ok(cx.top[j]);
        }
        if let Some(j) = rel(a17a::A17_OT_BASE, cx.a17ot.len() as u64) {
            return Ok(cx.a17ot[j]);
        }
        Err(format!("O_tail check cell {at} is not read"))
    }

    /// The O_tail-check atom values of row x.
    fn ot_row(cx: &Ctx, st: &[u64], over: &[(u64, u64)], x: usize) -> Res<Wiped<B>> {
        let atoms = &cx.pb.ot.checks.atoms;
        let mut vals = Wiped(Vec::with_capacity(atoms.len()));
        for a in atoms {
            if a.oracle != ORACLE_TAIL || a.log_size as usize > v::OT_K {
                return Err(format!("O_tail check atom {a:?}"));
            }
            vals.push(B::from(ot_cell(cx, st, over, a.offset + ((x as u64) >> (v::OT_K as u32 - a.log_size)))?));
        }
        Ok(vals)
    }

    /// Per chunk on the device: B.3 pack, lookups and gate check, then the
    /// heap read back (kids of sampled and forged rows, the 19 roots); on
    /// sampled rows the CPU circuit check and the device-CPU parity of every
    /// cell and bridge. Returns the heaps and (chunks, rows, checks, words).
    fn device_check(cx: &Ctx, w: &Wit, di: &DevIns) -> Res<(Vec<Wiped<u32>>, [usize; 4])> {
        let pb = &cx.pb;
        let mut heaps: Vec<Option<Wiped<u32>>> = (0..N_CHUNKS).map(|_| None).collect();
        let mut cnt = [0usize; 4];
        for kind in 0..3 {
            let kd = &pb.kinds[kind];
            let mut chk = OptLeanB3ChunkDev::alloc(cx.geoms[kind], true)?;
            for k in (0..N_CHUNKS).filter(|&k| chunk_geo(k).kind == kind) {
                let geo = chunk_geo(k);
                let n = geo.rows();
                let inp = di.pack(k);
                pack_b3_chunk_dev(&mut chk, &inp, &cx.hyper, 0)?;
                lookups_b3_chunk_dev(&mut chk, &inp)?;
                check_b3_chunk_dev(&mut chk, &inp, None)?;
                if !chk.is_verified() {
                    return Err(format!("device check of chunk {k} did not verify"));
                }
                cnt[0] += 1;
                let node = Wiped(chk.download_node_for_gate_test()?);
                let heap = Wiped(node[..2 * n].to_vec());
                drop(node);
                let mut xs = vec![0, 1, CTRL_ROW, 8191, 16_384, n / 2 - 1, n / 2, n - 1];
                if k == GAIN_CHUNK {
                    xs.extend([GAIN_KV - 1, GAIN_KV, GAIN_KV + 4350, v::GAIN_REAL - 1, v::GAIN_REAL, ST_CTRL_TILE << geo.tile_shift]);
                }
                let (cols, br) = (chk.cols()?, chk.bridge()?);
                for x in xs {
                    let p = &w.rows[k][x];
                    let stx = StepIn { s_t: tile_st(pb, k, x >> geo.tile_shift), ..w.st };
                    let rec = pack_rec(p, kids(&heap, x), &stx).map_err(|e| format!("chunk {k} row {x}: {e:?}"))?;
                    let a = row_atoms(kd, &rec, k, x, a17_atoms(w, k, x, p.w)?)?;
                    cnt[2] += kd.circ.check_row(x, &|i| B::from(a[i])).map_err(|e| format!("chunk {k} row {x}: {e:?}"))?;
                    for (j, &c) in rec.cells.iter().enumerate() {
                        let got = cols.read_secret_for_gate_test(j * n + x)?;
                        if got != c {
                            return Err(format!("chunk {k} row {x} cell {j}: device {}, CPU {}", redact(got), redact(c)));
                        }
                    }
                    for b in 0..kd.form.n_bridge() {
                        let (got, want) = (br.read_secret_for_gate_test(b * n + x)?, a[kd.form.bridge_atom(b)]);
                        if got != want {
                            return Err(format!("chunk {k} row {x} bridge {b}: device {}, CPU {}", redact(got), redact(want)));
                        }
                    }
                    cnt[1] += 1;
                    cnt[3] += rec.cells.len() + kd.form.n_bridge();
                }
                heaps[k] = Some(heap);
            }
            chk.scrub()?;
        }
        let heaps = heaps.into_iter().map(|h| h.ok_or_else(|| "a chunk heap is missing".to_string())).collect::<Res<_>>()?;
        Ok((heaps, cnt))
    }

    /// The scalar block of C_k: c, c_e, c_f, then the s_T slice at `ST_SLICE`.
    fn chunk_scalars(pb: &Pub, w: &Wit, k: usize) -> Res<Wiped<u64>> {
        let geo = chunk_geo(k);
        let kd = &pb.kinds[geo.kind];
        let mut sc = Wiped(vec![0u64; v::SCALAR_SPAN]);
        let a0 = atoms_of(pb, w, k, 0, &w.rows[k][0], (0, 0))?;
        for &s in &v::TIE_SCALARS {
            sc[s] = a0[kd.form.scalar_atom(s)];
        }
        for t in 0..1usize << geo.top_bits {
            let x = t << geo.tile_shift;
            sc[v::ST_SLICE as usize + t] = atoms_of(pb, w, k, x, &w.rows[k][x], (0, 0))?[kd.form.scalar_atom(SC_ST)];
        }
        Ok(sc)
    }

    /// The chunk map against `nano_model_specs`: 74 tensors, every chunk edge a
    /// tensor edge, decay on every row but the 17 frozen gains, each decaying
    /// tensor segment (the embedding: both legs) tiled by e_G pieces, and the
    /// floor cells of every word in the engine's order (`check_eg_layout`).
    fn check_specs(pb: &Pub) -> Res<usize> {
        let specs = nano_model_specs(NANO_LAYERS);
        let total: usize = specs.iter().map(|s| s.len).sum();
        if specs.len() != v::N_TENSORS || total != LLAMA_NANO_8M_PARAMS || total as u64 != v::N_PARAMS {
            return Err(format!("{} tensors of {total} words", specs.len()));
        }
        let mut off = 0usize;
        let mut edges = Vec::with_capacity(specs.len() + 1);
        let mut matched = 0usize;
        for (ti, s) in specs.iter().enumerate() {
            edges.push(off as u64);
            let (k, x) = flat_row(off);
            let want = k != GAIN_CHUNK || x < GAIN_KV;
            if s.decay != want || x + s.len.min(1 << chunk_geo(k).log) > chunk_geo(k).n_real {
                return Err(format!("tensor {} at chunk {k} row {x}: decay {}", s.name, s.decay));
            }
            let mut at = off;
            while s.decay && at < off + s.len {
                let (kk, xx) = flat_row(at);
                let n = s.len.min(chunk_geo(kk).n_real - xx);
                let (lo, hi) = (xx as u64, (xx + n) as u64);
                let legs: &[bool] = if ti == 0 { &[false, true] } else { &[false] };
                for &scat in legs {
                    let inside = pb.pieces.iter().filter(|p| p.chunk == kk && p.scat == scat && p.row >= lo && p.row + (1u64 << p.m) <= hi);
                    let cover: u64 = inside.clone().map(|p| 1u64 << p.m).sum();
                    if cover != n as u64 || inside.clone().any(|p| scat != (p.cst == -9)) {
                        return Err(format!("tensor {} rows [{xx}, +{n}) of chunk {kk}: leg {scat} not tiled", s.name));
                    }
                    matched += inside.count();
                }
                at += n;
            }
            off += s.len;
        }
        if matched != pb.pieces.len() || matched != v::N_PIECES {
            return Err(format!("{matched} of {} COL_EG pieces match a tensor", pb.pieces.len()));
        }
        let split = |k: usize| !edges.contains(&chunk_geo(k).flat_off);
        if specs[0].len != v::N_EMB_CHUNKS << v::K_EMB || (v::N_EMB_CHUNKS..N_CHUNKS).any(split) {
            return Err("a chunk edge splits a tensor".into());
        }
        if pb.kinds[1].dm != (0, GAIN_KV as u64) || chunk_geo(GAIN_CHUNK).n_train() != GAIN_KV {
            return Err(format!("chunk 18 decay set {:?}", pb.kinds[1].dm));
        }
        let sl: Vec<(&str, usize)> = specs.iter().map(|s| (s.name.as_str(), s.len)).collect();
        let words = check_eg_layout(&pb.pieces, &sl)?;
        let plant = |name: &str, f: &dyn Fn(&mut v::Piece)| -> Res<()> {
            let mut bad = pb.pieces.clone();
            let p = bad.iter_mut().find(|p| p.name == name).ok_or(format!("no piece {name}"))?;
            f(p);
            match check_eg_layout(&bad, &sl) {
                Err(_) => Ok(()),
                Ok(_) => Err(format!("layout control {name}: a wrong layout passed")),
            }
        };
        plant("gate0", &|p| {
            p.terms[0].lo = 8;
            p.terms[0].hi = 18;
            p.terms[1].lo = 0;
            p.terms[1].hi = 8;
        })?;
        plant("wq0h1", &|p| p.terms[0].slot = v::LA_GQP)?;
        Ok(words)
    }

    /// The 2 (or 1, scatter leg) floor cells `(block, cell)` of word `e` of a
    /// tensor, from the engine's word order: only the embedding is transposed
    /// (to d x V); gate, up [d, ff]; down [ff, d]; wq [4, d, dh]; wo [4, dh, d];
    /// wk, wv [d, dh].
    fn want_cells(name: &str, e: u64, scat: bool) -> Res<[(usize, u64); 2]> {
        let (kind, l) = match name.rsplit_once('_') {
            Some((a, b)) if b.bytes().all(|c| c.is_ascii_digit()) => (a, b.parse::<usize>().map_err(|x| x.to_string())?),
            _ => (name, 0),
        };
        let h = v::HEAD_BLK;
        let none = (usize::MAX, 0);
        Ok(match (kind, scat) {
            ("embedding", false) => [(h, v::HA_DL + (e & 4095)), (h, v::HB_NF + (e >> 12))],
            ("embedding", true) => [(h, v::HA_X0 + (e >> 12)), none],
            ("gate", false) => [(l, v::LA_GA + (e & 1023)), (l, v::LB_NORMED + (e >> 10))],
            ("up", false) => [(l, v::LA_GB + (e & 1023)), (l, v::LB_NORMED + (e >> 10))],
            ("down", false) => [(l, v::LA_GOUT + (e & 255)), (l, v::LB_HOP + (e >> 8))],
            ("wq", false) => [(l, v::LA_GQP + 64 * (e >> 14) + (e & 63)), (l, v::LB_N1 + ((e >> 6) & 255))],
            ("wo", false) => [(l, v::LA_GATTN + (e & 255)), (l, v::LB_AVN + 64 * (e >> 14) + ((e >> 8) & 63))],
            ("wk", false) => [(l, v::LA_GKP + (e & 63)), (l, v::LB_N1 + (e >> 6))],
            ("wv", false) => [(l, v::LA_GV + (e & 63)), (l, v::LB_N1 + (e >> 6))],
            _ => return Err(format!("tensor {name}: no floor layout (scatter leg {scat})")),
        })
    }

    /// Every word of every piece: the floor cells its terms read equal
    /// `want_cells` (pieces tile the tensors, so this covers every word).
    fn check_eg_layout(pieces: &[v::Piece], specs: &[(&str, usize)]) -> Res<usize> {
        let mut offs = Vec::with_capacity(specs.len());
        let mut off = 0u64;
        for &(_, len) in specs {
            offs.push(off);
            off += len as u64;
        }
        let mut words = 0usize;
        for p in pieces {
            let f0 = chunk_geo(p.chunk).flat_off + p.row;
            let ti = offs.partition_point(|&o| o <= f0) - 1;
            let (name, len) = specs[ti];
            if f0 + (1u64 << p.m) > offs[ti] + len as u64 || p.terms.len() > 2 || p.terms.is_empty() {
                return Err(format!("piece {} crosses tensor {name} or has {} terms", p.name, p.terms.len()));
            }
            let scat = p.scat;
            for r in 0..1u64 << p.m {
                let mut got = [(usize::MAX, 0u64); 2];
                for (g, t) in got.iter_mut().zip(&p.terms) {
                    *g = (t.blk, t.slot + ((r >> t.lo) & ((1u64 << (t.hi - t.lo)) - 1)));
                }
                let w = want_cells(name, f0 - offs[ti] + r, scat)?;
                if !(got == w || got == [w[1], w[0]]) {
                    return Err(format!("piece {} word {r} of {name}: floor cells {got:?}, engine order {w:?}", p.name));
                }
            }
            words += 1usize << p.m;
        }
        if words as u64 != f8::N_TRAINABLE_PARAMS + ((v::N_EMB_CHUNKS as u64) << v::K_EMB) {
            return Err(format!("{words} piece words, owed the trainable params plus the scatter leg"));
        }
        Ok(words)
    }

    // ---- Device state

    /// 1 device column from host words (the staging copy wiped on drop).
    fn upload<T: A17DevWord + Blank>(xs: Wiped<T>, secret: bool) -> Res<A17DevBuf<T>> {
        let mut b = A17DevBuf::<T>::alloc(xs.len(), secret)?;
        b.upload_prefix(&xs)?;
        Ok(b)
    }

    struct DevChunk {
        w: A17DevBuf<u32>,
        m: A17DevBuf<u32>,
        v: A17DevBuf<u32>,
        gn: A17DevBuf<u64>,
        geg: A17DevBuf<i32>,
        scat: Option<(A17DevBuf<u64>, A17DevBuf<i32>)>,
        dm: Option<A17DevBuf<u8>>,
        tiles: A17DevBuf<i32>,
    }

    struct DevIns {
        ch: Vec<DevChunk>,
        c: A17DevBuf<u32>,
        ones: A17DevBuf<u8>,
        floors: A17DevBuf<u64>,
    }

    impl DevIns {
        fn upload(pb: &Pub, w: &Wit) -> Res<Self> {
            let mut ch = Vec::with_capacity(N_CHUNKS);
            for (k, rows) in w.rows.iter().enumerate() {
                let geo = chunk_geo(k);
                let u32s = |f: fn(&B3ParamIn) -> u32| upload(Wiped(rows.iter().map(f).collect()), true);
                let leg = |f: fn(&B3ParamIn) -> GradInt| -> Res<(A17DevBuf<u64>, A17DevBuf<i32>)> {
                    let gn = upload(Wiped(rows.iter().map(|p| f(p).n).collect()), true)?;
                    Ok((gn, upload(Wiped(rows.iter().map(|p| f(p).e_g).collect()), true)?))
                };
                let (gn, geg) = leg(|p| p.g)?;
                let scat = if geo.kind == 2 { Some(leg(|p| p.g_scat.unwrap_or(GradInt { n: 0, e_g: 0 }))?) } else { None };
                let dm = if geo.kind == 1 {
                    Some(upload(Wiped(rows.iter().map(|p| u8::from(p.dmask)).collect()), false)?)
                } else {
                    None
                };
                let nt = ((geo.rows() - 1) >> geo.tile_shift) + 1;
                let tiles = upload(Wiped((0..nt).map(|t| tile_st(pb, k, t)).collect()), true)?;
                ch.push(DevChunk { w: u32s(|p| p.w)?, m: u32s(|p| p.m)?, v: u32s(|p| p.v)?, gn, geg, scat, dm, tiles });
            }
            let mut c = A17DevBuf::<u32>::alloc(1, true)?;
            c.upload_prefix(&[w.c_word])?;
            let mut ones = A17DevBuf::<u8>::alloc(N, false)?;
            ones.upload_prefix(&vec![1u8; N])?;
            let mut floors = A17DevBuf::<u64>::alloc(w.floors.words.len(), true)?;
            floors.upload_prefix(&w.floors.words)?;
            Ok(DevIns { ch, c, ones, floors })
        }

        fn pack(&self, k: usize) -> OptLeanB3Inputs<'_> {
            let c = &self.ch[k];
            OptLeanB3Inputs {
                w: &c.w,
                m: &c.m,
                v: &c.v,
                gn: &c.gn,
                geg: &c.geg,
                scat: c.scat.as_ref().map(|(n, e)| (n, e)),
                dmask: c.dm.as_ref(),
                off: 0,
                c: &self.c,
                tiles: &c.tiles,
                tiles_off: 0,
            }
        }

        fn rg(&self, k: usize, desc: &RgDesc) -> RgInputs<'_> {
            let c = &self.ch[k];
            let dmask = match &c.dm {
                Some(d) => Some(d),
                None if desc.has_dmask_coef() => Some(&self.ones),
                None => None,
            };
            RgInputs { dmask, c: &self.c, tiles: &c.tiles, tiles_off: 0, tile_shift: chunk_geo(k).tile_shift }
        }

        /// The O_tail-check leaves read only the 3 source columns.
        fn ot_inputs(&self) -> RgInputs<'_> {
            RgInputs { dmask: None, c: &self.c, tiles: &self.ch[0].tiles, tiles_off: 0, tile_shift: v::OT_K as u32 }
        }
    }

    struct Bufs {
        cbuf: A17DevBuf<u64>,
        d: Vec<A17DevBuf<u64>>,
        or_in: A17DevBuf<u64>,
        or_out: A17DevBuf<u64>,
        mr14: A17DevBuf<u64>,
        /// The BR14 stand-in: 2^24 zero cells under oracle 6.
        br14: A17DevBuf<u64>,
        otail: A17DevBuf<u64>,
        /// The 19 heap roots (e, f, h) for the O_tail root slots.
        roots: A17DevBuf<u64>,
        /// The O_tail-check RG source: columns c_e, c_f, s_T of 2^11 rows.
        osrc: A17DevBuf<u64>,
        /// The A17 amax key of every T_ST slot (the chunk packs write it).
        amax: A17DevBuf<u32>,
        mult: RgMultDev,
        tab: RgTableDev,
        packs: [OptLeanB3ChunkDev; 3],
        ol: Olin,
    }

    fn zeroed(n: usize) -> Res<A17DevBuf<u64>> {
        let mut b = A17DevBuf::<u64>::alloc(n, true)?;
        b.memset_prefix(n, 0)?;
        Ok(b)
    }

    impl Bufs {
        fn alloc(geoms: &[OptLeanB3Geom; 3]) -> Res<Self> {
            let e = 1usize << v::E_LOG_N;
            Ok(Bufs {
                cbuf: zeroed(1 << v::LOG_N)?,
                d: (0..N_CHUNKS).map(|_| zeroed(1 << v::D_LOG_N)).collect::<Res<Vec<_>>>()?,
                or_in: zeroed(e)?,
                or_out: zeroed(e)?,
                mr14: zeroed(e)?,
                br14: zeroed(1 << v::BR_LOG_N)?,
                otail: zeroed(e)?,
                roots: zeroed(v::ROOT_SPAN as usize)?,
                osrc: zeroed(rgg::RG_NCELLS * v::OT_N)?,
                amax: {
                    let mut b = A17DevBuf::<u32>::alloc(a17a::A17_OT_ROWS, true)?;
                    b.memset_prefix(a17a::A17_OT_ROWS, 0)?;
                    b
                },
                mult: RgMultDev::alloc()?,
                tab: RgTableDev::alloc()?,
                packs: [
                    OptLeanB3ChunkDev::alloc(geoms[0], false)?,
                    OptLeanB3ChunkDev::alloc(geoms[1], false)?,
                    OptLeanB3ChunkDev::alloc(geoms[2], false)?,
                ],
                ol: Olin::alloc()?,
            })
        }
    }

    /// The O_tail-check source from O_tail: c_e and c_f broadcast, s_T, then
    /// each leaf-read scalar of the A10 top (roots, top cells) broadcast, then
    /// the A17 columns the leaves read (2^11 cells each, last).
    fn fill_osrc(bf: &mut Bufs, ot: &v::OtK) -> Res<()> {
        let n = v::OT_N;
        for (a, sc) in [(OT_CE, SC_CE), (OT_CF, SC_CF)] {
            d2d(&mut bf.osrc, a * n, &bf.otail, tie_home(sc)? as usize, 1)?;
            let mut w = 1;
            while w < n {
                d2d_in(&mut bf.osrc, a * n + w, a * n, w)?;
                w *= 2;
            }
        }
        d2d(&mut bf.osrc, OT_ST * n, &bf.otail, v::T_ST as usize, n)?;
        let (lo, end) = (N_OTAIL_ATOMS, ot.n_src);
        if end * n > bf.osrc.len() || end > ot.checks.atoms.len() {
            return Err(format!("O_tail source: {end} columns of {n}"));
        }
        let is_col = |j: usize| ot.a17_atoms.contains(&j);
        let hi = (lo..end).find(|&j| is_col(j)).unwrap_or(end);
        if (hi..end).any(|j| !is_col(j)) {
            return Err("O_tail source: an A10 scalar after the A17 columns".into());
        }
        for j in hi..end {
            let a = &ot.checks.atoms[j];
            if a.oracle != ORACLE_TAIL || a.log_size as usize != v::OT_K {
                return Err(format!("O_tail leaf atom {j} is not an A17 O_tail column"));
            }
            d2d(&mut bf.osrc, j * n, &bf.otail, a.offset as usize, n)?;
        }
        for (j, a) in ot.checks.atoms.iter().enumerate().take(hi).skip(lo) {
            if a.oracle != ORACLE_TAIL || a.log_size != 0 {
                return Err(format!("O_tail leaf atom {j} is not an O_tail scalar"));
            }
            d2d(&mut bf.osrc, j * n, &bf.otail, a.offset as usize, 1)?;
        }
        let base = bf.osrc.as_mut_ptr().wrapping_add(lo * n);
        let mut w = 1;
        while w < n && hi > lo {
            // SAFETY: columns [lo, hi) of n words lie inside osrc; per column
            // the 2 spans [0, w) and [w, 2w) are disjoint.
            let rc = unsafe {
                cudaMemcpy2D(base.wrapping_add(w) as *mut c_void, 8 * n, base as *const c_void, 8 * n, 8 * w, hi - lo, 3)
            };
            if rc != 0 {
                return Err(format!("O_tail source broadcast cudaMemcpy2D rc={rc}"));
            }
            w *= 2;
        }
        Ok(())
    }

    struct Ctx {
        pb: Pub,
        hosts: [Kc2HostStatement; 3],
        descs: [RgDesc; 3],
        host_ot: Kc2HostStatement,
        odesc: RgDesc,
        hyper: TvOptLeanHyper,
        geoms: [OptLeanB3Geom; 3],
        scal: Vec<Wiped<u64>>,
        /// The A10 top cells (`TOP_SPAN` from `T_TOP`).
        top: Wiped<u64>,
        /// The 19 root slots (e, f, h, 0) as the device copies them.
        rootc: Wiped<u64>,
        /// Host twin of the A17 O_tail columns, for the CPU checks only.
        a17ot: Wiped<u64>,
    }

    // ---- Masks (host, OS entropy)

    /// Mask cells staged on the host: a C_k region (oracle 5) and a D_k
    /// (oracle 6) or O_tail (oracle 10) region.
    struct Regions {
        five: Wiped<u64>,
        five_base: u64,
        six: Wiped<u64>,
        six_base: u64,
        six_oracle: u32,
    }

    impl Regions {
        fn at(&mut self, oracle: u32, cell: u64) -> Res<&mut u64> {
            let (x, base) = if oracle == ORACLE_MODEL {
                (&mut self.five, self.five_base)
            } else if oracle == self.six_oracle {
                (&mut self.six, self.six_base)
            } else {
                return Err(format!("mask cell on oracle {oracle}"));
            };
            let i = cell.checked_sub(base).map(|i| i as usize).filter(|&i| i < x.len());
            let i = i.ok_or_else(|| format!("mask cell {cell} of oracle {oracle} off its region"))?;
            Ok(&mut x[i])
        }
        fn put(&mut self, oracle: u32, cell: u64, val: u64) -> Res<()> {
            let c = self.at(oracle, cell)?;
            if *c != 0 {
                return Err(format!("mask cell {cell} of oracle {oracle} written twice"));
            }
            *c = val;
            Ok(())
        }
    }

    /// The R-B, R-F and R-C cells of 1 stack; returns each unit's `c`.
    fn fill_ft(g: &FtmGeom, t: usize, depth: usize, rg: &mut Regions, ent: &mut Ent) -> Res<Wiped<[u64; 3]>> {
        let k = ftm_k(t);
        let mut degs = ftm_degs(k);
        degs.extend(ftm_degs(k));
        (0..depth).for_each(|j| degs.extend(ftm_degs(k + j)));
        if degs.len() as u64 != ftm_frames(k, depth) {
            return Err("R-B frame count".into());
        }
        for (f, &d) in degs.iter().enumerate() {
            let at = g.round_cell(f as u64);
            for e in 0..=d {
                for c in 0..3 {
                    rg.put(g.oracle, at + cell_in_block(d, e, c)? as u64, ent.fe()?)?;
                }
            }
        }
        for lv in 0..(2 + depth) as u64 {
            for h in 0..if lv < 2 { 2 } else { 4 } {
                for c in 0..3 {
                    rg.put(g.oracle, g.group_cell(lv, h) + c, ent.fe()?)?;
                }
            }
        }
        let mut cs = Wiped(Vec::with_capacity(t));
        for u in 0..t as u64 {
            let mut cu = [0u64; 3];
            for w in 0..2 {
                for c in 0..3u64 {
                    let x = ent.fe()?;
                    if w == 0 {
                        cu[c as usize] = x;
                    }
                    rg.put(g.rc_oracle, g.rc_cell(k, u, w, c), x)?;
                }
            }
            cs.push(cu);
        }
        for lv in 0..2 {
            for c in 0..3 {
                rg.put(g.rc_oracle, g.rc_group_cell(k, lv) + c, ent.fe()?)?;
            }
        }
        Ok(cs)
    }

    /// 1 chunk's masks: ZC blocks on the zc column, the stack slot on the slot
    /// column, and D_k (R-C frame, tie mask R_k, c-sum tie mask R^c_k, bridge
    /// masks).
    struct MaskSet {
        zc_lo: usize,
        zc: Wiped<u64>,
        slot: Wiped<u64>,
        d: Wiped<u64>,
        cs: Wiped<[u64; 3]>,
    }

    fn draw_zc(plan: &ZcPlan, nf: usize, ent: &mut Ent) -> Res<ZcWipe> {
        let mut err = None;
        let mk = ZcWipe(ZcMasks::from_fn(plan, nf, || match ent.fe() {
            Ok(x) => B::from(x),
            Err(e) => {
                err.get_or_insert(e);
                B::from(1u64)
            }
        })?);
        match err {
            Some(e) => Err(e),
            None => Ok(mk),
        }
    }

    fn gen_masks(pb: &Pub, g: &ChunkGeo, ent: &mut Ent) -> Res<MaskSet> {
        let kd = &pb.kinds[g.kind];
        let cl = g.cols();
        let mk = draw_zc(&kd.plan, kd.nf, ent)?;
        let (lay, lo) = (&kd.st.layout, g.col(cl.zc));
        let mut spans: Vec<(u64, Wiped<u64>)> =
            mk.0.blocks.iter().zip(&lay.blocks).map(|(b, &at)| (at, Wiped(b.iter().map(|&x| canon(x)).collect()))).collect();
        spans.extend(mk.0.homes.iter().zip(&lay.homes).map(|(h, &at)| (at, Wiped(h.iter().map(|&x| canon(x)).collect()))));
        let end = spans.iter().map(|(at, x)| at + x.len() as u64).max().unwrap_or(lo);
        if spans.iter().any(|(at, _)| *at < lo) || end > g.col(cl.slot) {
            return Err(format!("ZC masks [{lo}, {end}) leave column {}", cl.zc));
        }
        let mut zc = Wiped(vec![0u64; (end - lo) as usize]);
        for (at, x) in &spans {
            zc[(*at - lo) as usize..(*at - lo) as usize + x.len()].copy_from_slice(x);
        }
        let mut rg = Regions {
            five: Wiped(vec![0u64; v::SLOT_SPAN]),
            five_base: g.col(cl.slot),
            six: Wiped(vec![0u64; v::D_SMALL]),
            six_base: 0,
            six_oracle: ORACLE_BOUNDARY,
        };
        let cs = fill_ft(&kd.geom_c, kd.nlook, g.log as usize, &mut rg, ent)?;
        let np = pb.pieces.iter().filter(|p| p.chunk == g.idx).count() as u64;
        let mut cells = vec![v::D_TIE, v::D_CTIE];
        cells.extend((0..np).map(|j| v::D_EG + 4 * j));
        if g.idx == GAIN_CHUNK {
            cells.extend((0..v::N_FLOOR_BLK as u64).map(|b| v::D_FLTIE + 4 * b));
        }
        for at in cells {
            for t in 0..3 {
                rg.put(ORACLE_BOUNDARY, at + t, ent.fe()?)?;
            }
        }
        Ok(MaskSet { zc_lo: lo as usize, zc, slot: std::mem::take(&mut rg.five), d: std::mem::take(&mut rg.six), cs })
    }

    /// The O_tail-check masks: ZC blocks and homes into `small`, then the
    /// stack slot `[T_OFT, T_END)`; returns the slot and each unit's `c`.
    fn gen_otail_masks(ot: &v::OtK, ent: &mut Ent, small: &mut [u64]) -> Res<(Wiped<u64>, Wiped<[u64; 3]>)> {
        let mk = draw_zc(&ot.plan, ot.nf, ent)?;
        let lay = &ot.st.layout;
        let mut put = |at: u64, x: B| -> Res<()> {
            if !(v::T_OZ..v::T_SMALL_END).contains(&at) {
                return Err(format!("O_tail ZC mask cell {at} off [{}, {})", v::T_OZ, v::T_SMALL_END));
            }
            let c = &mut small[(at - v::T_SCAL) as usize];
            if *c != 0 {
                return Err(format!("O_tail ZC mask cell {at} written twice"));
            }
            *c = canon(x);
            Ok(())
        };
        for (b, &at) in mk.0.blocks.iter().zip(&lay.blocks) {
            for (i, &x) in b.iter().enumerate() {
                put(at + i as u64, x)?;
            }
        }
        for (h, &at) in mk.0.homes.iter().zip(&lay.homes) {
            for (i, &x) in h.iter().enumerate() {
                put(at + i as u64, x)?;
            }
        }
        let mut rg = Regions {
            five: Wiped::default(),
            five_base: 0,
            six: Wiped(vec![0u64; v::TAIL_SPAN]),
            six_base: v::T_OFT,
            six_oracle: ORACLE_TAIL,
        };
        let cs = fill_ft(&ot.geom, v::OT_LOOK, v::OT_K, &mut rg, ent)?;
        Ok((std::mem::take(&mut rg.six), cs))
    }

    /// The table stack's cells on O_tail; its last unit's `c` makes
    /// `sum c_table = sum c_chunks + sum c_otail`.
    fn gen_table_masks(pb: &Pub, ent: &mut Ent, cs_sum: &[u64]) -> Res<Wiped<u64>> {
        let mut rg = Regions {
            five: Wiped::default(),
            five_base: 0,
            six: Wiped(vec![0u64; v::TAIL_SPAN]),
            six_base: v::T_TAIL,
            six_oracle: ORACLE_TAIL,
        };
        let ct = fill_ft(&pb.geom_t, v::T_TAB, v::D_TAB, &mut rg, ent)?;
        let kt = ftm_k(v::T_TAB);
        for (c, &s) in cs_sum.iter().enumerate() {
            let last = ct[..v::T_TAB - 1].iter().fold(s, |a, u| subp(a, u[c]));
            *rg.at(ORACLE_TAIL, pb.geom_t.rc_cell(kt, (v::T_TAB - 1) as u64, 0, c as u64))? = last;
        }
        Ok(std::mem::take(&mut rg.six))
    }

    /// O_tail cells `[T_SCAL, T_SMALL_END)`: c, c_e, c_f, the helpers
    /// `[top, inv]`, the copies R'_k, `sum R^c_k`, the bridge mask copies,
    /// the 19 s_T slices and the A10 top cells; the root slots stay 0 here
    /// (device copies).
    fn tail_small(pb: &Pub, scal: &[Wiped<u64>], masks: &[MaskSet], top: &[u64]) -> Res<Wiped<u64>> {
        let mut s = Wiped(vec![0u64; (v::T_SMALL_END - v::T_SCAL) as usize]);
        let tt = (v::T_TOP - v::T_SCAL) as usize;
        if top.len() != v::TOP_SPAN as usize {
            return Err(format!("A10 top: {} cells, owed {}", top.len(), v::TOP_SPAN));
        }
        s[tt..tt + top.len()].copy_from_slice(top);
        let (tie, ctie, st) = ((v::T_TIE - v::T_SCAL) as usize, (v::T_CTIE - v::T_SCAL) as usize, (v::T_ST - v::T_SCAL) as usize);
        for (j, &sc) in v::TIE_SCALARS.iter().enumerate() {
            s[j] = scal[0][sc];
        }
        let help = (v::T_HELP - v::T_SCAL) as usize;
        s[help..help + 2].copy_from_slice(&otail_helpers(scal[0][SC_CE])?);
        for k in 0..N_CHUNKS {
            if v::TIE_SCALARS.iter().any(|&sc| scal[k][sc] != scal[0][sc]) {
                return Err(format!("chunk {k} scalars differ from chunk 0"));
            }
            for t in 0..3 {
                s[tie + 4 * k + t] = masks[k].d[v::D_TIE as usize + t];
            }
            for i in 0..1usize << chunk_geo(k).top_bits {
                s[st + v::ST_SLICE as usize * k + i] = scal[k][v::ST_SLICE as usize + i];
            }
        }
        for t in 0..3 {
            s[ctie + t] = masks.iter().fold(0, |a, m| addp(a, m.d[v::D_CTIE as usize + t]));
        }
        let rel = |at: u64| (at - v::T_SCAL) as usize;
        let mut copy = |dst: u64, k: usize, src: u64| {
            for t in 0..3 {
                s[rel(dst) + t] = masks[k].d[src as usize + t];
            }
        };
        let mut u = 0u64;
        for k in 0..N_CHUNKS {
            for j in 0..pb.pieces.iter().filter(|p| p.chunk == k).count() as u64 {
                copy(v::T_EGTIE + 4 * u, k, v::D_EG + 4 * j);
                u += 1;
            }
        }
        for b in 0..v::N_FLOOR_BLK as u64 {
            copy(v::T_FLTIE + 4 * b, GAIN_CHUNK, v::D_FLTIE + 4 * b);
        }
        Ok(s)
    }

    // ---- Tie values: device sums (bwd_otail_lin.cu), host cells for masks

    fn e_of3(w: [u64; 3]) -> Res<E> {
        if w.iter().any(|&x| x >= P) {
            return Err("non-canonical device E".into());
        }
        E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).ok_or_else(|| "3 coordinates".into())
    }

    fn slot_mle(cells: &[u64], at: usize, point: &[E]) -> E {
        if point.is_empty() {
            return fe(cells[at]);
        }
        eq_table(point).iter().enumerate().fold(E::zero(), |a, (i, e)| a + *e * fe(cells[at + i]))
    }

    /// Device scratch of the tie evaluator; the C side zeroes the partials
    /// and outputs before each return.
    struct Olin {
        units: A17DevBuf<u64>,
        pts: A17DevBuf<u64>,
        part: A17DevBuf<u64>,
        out: A17DevBuf<u64>,
        calls: u64,
        units_done: u64,
    }

    impl Olin {
        fn alloc() -> Res<Self> {
            Ok(Olin {
                units: zeroed(3 * OL_UNITS)?,
                pts: zeroed(OL_PT_WORDS * OL_PTS)?,
                part: zeroed(3 * OL_PARTS)?,
                out: zeroed(3 * OL_UNITS)?,
                calls: 0,
                units_done: 0,
            })
        }

        /// The values of `units` (offset, log size, point) over `src`; unmasked
        /// sums, so they stay in wiped buffers.
        fn eval(&mut self, src: &A17DevBuf<u64>, units: &[(u64, u32, &[E])]) -> Res<Wiped<E>> {
            let mut out = Wiped(Vec::with_capacity(units.len()));
            let mut i = 0;
            while i < units.len() {
                let (mut uw, mut pw, mut pts, mut used) = (Vec::new(), Vec::new(), Vec::<&[E]>::new(), 0u64);
                while i < units.len() && uw.len() < 3 * OL_UNITS {
                    let (off, m, pt) = units[i];
                    if pt.len() != m as usize || m > 24 {
                        return Err(format!("unit of 2^{m} rows with a point of {}", pt.len()));
                    }
                    let nb = 1u64 << (m - m.min(10));
                    let fresh = !pts.iter().any(|p| *p == pt);
                    if used + nb > OL_PARTS as u64 || (fresh && pts.len() == OL_PTS) {
                        break;
                    }
                    let pi = match pts.iter().position(|p| *p == pt) {
                        Some(j) => j,
                        None => {
                            pts.push(pt);
                            let mut w = vec![0u64; OL_PT_WORDS];
                            for (j, &x) in pt.iter().enumerate() {
                                w[3 * j..3 * j + 3].copy_from_slice(&ext_words(x));
                            }
                            pw.extend(w);
                            pts.len() - 1
                        }
                    };
                    uw.extend([off, u64::from(m) | ((pi as u64) << 16), used]);
                    used += nb;
                    i += 1;
                }
                if uw.is_empty() {
                    return Err("tie evaluator: an empty batch".into());
                }
                let n = uw.len() / 3;
                let mut h = Wiped(vec![0u64; 3 * n]);
                // SAFETY: the tables were sized above; the scratch holds OL_* entries.
                let rc = unsafe {
                    zkml_tv_olin_eval(
                        src.as_ptr(),
                        src.len() as u64,
                        uw.as_ptr(),
                        n as u32,
                        pw.as_ptr(),
                        pts.len() as u32,
                        self.units.as_mut_ptr(),
                        self.pts.as_mut_ptr(),
                        self.part.as_mut_ptr(),
                        OL_PARTS as u64,
                        self.out.as_mut_ptr(),
                        h.as_mut_ptr(),
                        null_mut(),
                    )
                };
                if rc != 0 {
                    return Err(format!("zkml_tv_olin_eval rc={rc}"));
                }
                self.calls += 1;
                self.units_done += n as u64;
                for c in h.chunks_exact(3) {
                    out.push(e_of3([c[0], c[1], c[2]])?);
                }
            }
            Ok(out)
        }
    }

    /// Device and host sources of claim terms: a term inside a host region
    /// reads the host, any other term the device buffer of its oracle.
    struct Src<'a> {
        dev: Vec<(u32, &'a A17DevBuf<u64>)>,
        host: Vec<(u32, &'a [u64], u64)>,
    }

    /// The values of `cls` (their own values ignored), all device terms of
    /// all claims in 1 batch per oracle.
    fn eval_claims(ol: &mut Olin, cls: &[LinClaim<E>], src: &Src<'_>) -> Res<Wiped<E>> {
        let mut acc = Wiped(vec![E::zero(); cls.len()]);
        let mut dev: Vec<Vec<(usize, E, u64, u32, &[E])>> = vec![Vec::new(); src.dev.len()];
        for (ci, cl) in cls.iter().enumerate() {
            for t in &cl.terms {
                let n = 1u64 << t.log_size;
                let host = src.host.iter().find(|h| h.0 == t.oracle && t.offset >= h.2 && t.offset + n <= h.2 + h.1.len() as u64);
                if let Some(&(_, cells, base)) = host {
                    acc[ci] += t.coef * slot_mle(cells, (t.offset - base) as usize, &t.point);
                    continue;
                }
                let d = src.dev.iter().position(|d| d.0 == t.oracle).ok_or_else(|| format!("no device oracle {}", t.oracle))?;
                dev[d].push((ci, t.coef, t.offset, t.log_size, &t.point));
            }
        }
        sync()?;
        for (d, terms) in dev.iter().enumerate() {
            if terms.is_empty() {
                continue;
            }
            let units: Vec<(u64, u32, &[E])> = terms.iter().map(|t| (t.2, t.3, t.4)).collect();
            let vals = ol.eval(src.dev[d].1, &units)?;
            for (t, x) in terms.iter().zip(vals.iter()) {
                acc[t.0] += t.1 * *x;
            }
        }
        Ok(acc)
    }

    /// The device sum against `slot_mle` on a random column and 4 shapes
    /// (fails closed on any difference, so a bit-order slip cannot ship).
    fn olin_twin(ol: &mut Olin) -> Res<usize> {
        let n = 1usize << 13;
        let vals: Vec<u64> = (0..n as u64).map(|i| (i * i * 7919 + 13 * i + 5) % P).collect();
        let mut buf = A17DevBuf::<u64>::alloc(n, false)?;
        buf.upload_prefix(&vals)?;
        let z: Vec<E> =
            (0..13u64).map(|i| fe(3 + i) + E::basis(1) * fe(11 * i + 1) + E::basis(2) * fe(5 + 2 * i)).collect();
        let shapes: [(u64, usize, usize); 4] = [(0, 13, 0), (256, 8, 2), (4096, 12, 1), (77, 0, 0)];
        let units: Vec<(u64, u32, &[E])> = shapes.iter().map(|&(o, m, s)| (o, m as u32, &z[s..s + m])).collect();
        let got = ol.eval(&buf, &units)?;
        for (&(o, m, s), g) in shapes.iter().zip(got.iter()) {
            if *g != slot_mle(&vals, o as usize, &z[s..s + m]) {
                return Err(format!("device tie sum differs from the host MLE at (offset {o}, 2^{m})"));
            }
        }
        Ok(got.len())
    }

    // ---- The masked stack prover through the e1ft callback

    struct Unit {
        mu_t: E,
        rounds: Vec<Vec<E>>,
        children: Vec<E>,
    }

    struct Rec<'a> {
        ch: &'a mut Blake3Chain,
        roots: Vec<E>,
        units: Vec<Unit>,
        err: Option<String>,
    }

    fn words_to_e(w: &[u64]) -> Res<Vec<E>> {
        if w.len() % 3 != 0 {
            return Err(format!("{} words, not E values", w.len()));
        }
        w.chunks_exact(3).map(|c| e_of3([c[0], c[1], c[2]])).collect()
    }

    impl Rec<'_> {
        fn absorb(&mut self, tag: u32, w: &[u64]) -> Res<()> {
            let es = words_to_e(w)?;
            let t = match tag {
                2 => SC_ROUND,
                16 => FTM_ROOTS,
                19 => FTM_CHILDREN,
                21 => MSC_MU_T,
                _ => return Err(format!("absorb tag {tag}")),
            };
            self.ch.absorb(t, &ext_bytes(&es));
            match tag {
                16 => self.roots = es,
                21 => {
                    let [mu_t] = es[..] else { return Err("mu_t of 1 value".into()) };
                    self.units.push(Unit { mu_t, rounds: Vec::new(), children: Vec::new() });
                }
                2 => self.units.last_mut().ok_or("round before mu_t")?.rounds.push(es),
                _ => self.units.last_mut().ok_or("children before mu_t")?.children = es,
            }
            Ok(())
        }

        fn challenge(&mut self, tag: u32) -> Res<[u64; 3]> {
            let t = match tag {
                3 => SC_CH,
                17 => FTM_ZETA,
                18 => FTM_LAM,
                20 => FTM_XI,
                22 => MSC_EPS,
                _ => return Err(format!("challenge tag {tag}")),
            };
            Ok(ext_words(E::challenge(&mut *self.ch, t)))
        }
    }

    unsafe extern "C" fn cb_absorb(ctx: *mut c_void, tag: u32, w: *const u64, nw: u64) -> i32 {
        // SAFETY: `ctx` is the live `Rec` of `run_ft`; `w` holds `nw` words.
        let r = unsafe { &mut *(ctx as *mut Rec<'_>) };
        let ws: &[u64] = if nw == 0 || w.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(w, nw as usize) } };
        match catch_unwind(AssertUnwindSafe(|| r.absorb(tag, ws))) {
            Ok(Ok(())) => 0,
            Ok(Err(e)) => {
                r.err.get_or_insert(e);
                1
            }
            Err(_) => {
                r.err.get_or_insert_with(|| "absorb panicked".into());
                1
            }
        }
    }

    unsafe extern "C" fn cb_challenge(ctx: *mut c_void, tag: u32, out: *mut u64) -> i32 {
        // SAFETY: `ctx` is the live `Rec` of `run_ft`; `out` holds 3 words.
        let r = unsafe { &mut *(ctx as *mut Rec<'_>) };
        match catch_unwind(AssertUnwindSafe(|| r.challenge(tag))) {
            Ok(Ok(c)) => {
                unsafe { std::slice::from_raw_parts_mut(out, 3) }.copy_from_slice(&c);
                0
            }
            Ok(Err(e)) => {
                r.err.get_or_insert(e);
                1
            }
            Err(_) => {
                r.err.get_or_insert_with(|| "challenge panicked".into());
                1
            }
        }
    }

    fn run_ft(ch: &mut Blake3Chain, inp: &MftIn) -> Res<(FtmStackProof, MftStats)> {
        let (t, depth) = (inp.t as usize, inp.depth as usize);
        let mut rec = Rec { ch, roots: Vec::new(), units: Vec::new(), err: None };
        let tx = MftTx { ctx: &mut rec as *mut Rec<'_> as *mut c_void, absorb: cb_absorb, challenge: cb_challenge };
        let mut st = MftStats::default();
        // SAFETY: `inp` spans were sized by the caller; `rec` outlives the call.
        let rc = unsafe { zkml_e1ft_prove_masked(inp, &tx, null_mut(), &mut st) };
        if let Some(e) = rec.err.take() {
            return Err(format!("e1ft callback: {e} (rc={rc})"));
        }
        if rc != 0 {
            return Err(format!("zkml_e1ft_prove_masked rc={rc} need_B={} dev_B={}", st.need_b, st.dev_b));
        }
        if rec.roots.len() != 2 * t || rec.units.len() != 2 + depth {
            return Err(format!("e1ft events: {} roots, {} units", rec.roots.len(), rec.units.len()));
        }
        let broots = rec.roots.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let mut units = rec.units.into_iter();
        let mut level = || -> Res<FtmLevel> {
            let u = units.next().ok_or("level unit")?;
            let [x, y, z] = u.children[..] else { return Err("level children".into()) };
            Ok(FtmLevel { mu_t: u.mu_t, rounds: u.rounds, children: [x, y, z] })
        };
        let level_a = level()?;
        let level_b = level()?;
        let layers = units
            .map(|u| {
                let [a, b, c, d] = u.children[..] else { return Err("layer children".to_string()) };
                Ok(FtmLayer { mu_t: u.mu_t, rounds: u.rounds, children: [a, b, c, d] })
            })
            .collect::<Res<Vec<_>>>()?;
        Ok((FtmStackProof { broots, level_a, level_b, layers }, st))
    }

    /// 1 stack on `ch`, then its claims from the verifier on a copy of the
    /// chain before it; the 2 chains must agree.
    fn stack(
        ch: &mut Blake3Chain,
        inp: &MftIn,
        geom: &FtmGeom,
        leaf: &dyn Fn(usize, &[E]) -> FtmLeaf,
    ) -> Res<(FtmStackProof, FtmStackOut, MftStats)> {
        let mut chv = ch.clone();
        let (pr, st) = run_ft(ch, inp)?;
        let out = verify_ft_stack_masked(inp.t as usize, inp.depth as usize, geom, &pr, leaf, &mut chv)
            .map_err(|r| format!("stack self-verify: {}: {}", r.name, r.why))?;
        if chv.digest() != ch.digest() {
            return Err("host stack chain differs from the device stack chain".into());
        }
        Ok((pr, out, st))
    }

    fn gpu_claim(c: &LinClaim<E>, order: &[u32]) -> Res<GLinClaim<E>> {
        let terms = c
            .terms
            .iter()
            .map(|t| {
                let x = order.iter().position(|&o| o == t.oracle).ok_or_else(|| format!("claim term on oracle {}", t.oracle))?;
                Ok(GLinTerm { x, offset: t.offset, log_size: t.log_size, point: t.point.clone(), coef: t.coef })
            })
            .collect::<Res<Vec<_>>>()?;
        Ok(GLinClaim { terms, value: c.value })
    }

    // ---- The composed prover

    /// The 11 A17 O_tail columns on the device from the slot amax keys and
    /// the T_ST cells `st` (public field words).
    fn a17_otail(pb: &Pub, bf: &mut Bufs, st: &[u64]) -> Res<()> {
        a17_pack_otail_dev(&bf.amax, &st_of_words(st), &pb.ot.tile_map, &mut bf.otail, a17a::A17_OT_BASE as usize)
    }

    /// The A17 device cells against the host twin: each tile's amax (slot
    /// and C_k slice), sel and gaps on its argmax, first and last rows, then
    /// every A17 O_tail cell. Returns the words compared.
    fn a17_parity(cx: &Ctx, w: &Wit, di: &DevIns, bf: &mut Bufs, st: &[u64]) -> Res<usize> {
        let mut n = 0usize;
        for k in 0..N_CHUNKS {
            let geo = chunk_geo(k);
            a17_chunk(di, bf, k)?;
            let [sel, lo, hi, amax] = v::a17_cols(&geo).map(|c| c as usize);
            let ts = geo.log - geo.top_bits;
            for (t, &(key, arg)) in w.a17t[k].iter().enumerate() {
                let slot = v::ST_SLICE as usize * k + t;
                let got = (bf.cbuf.read_secret_for_gate_test(amax + t)?, bf.amax.read_secret_for_gate_test(slot)?);
                if got != (u64::from(key), key) {
                    return Err(format!("A17 chunk {k} tile {t}: device and CPU amax keys differ"));
                }
                n += 2;
                for x in [(t << ts) + arg, t << ts, ((t + 1) << ts) - 1] {
                    let want = a17_atoms(w, k, x, w.rows[k][x].w)?;
                    for (j, c) in [sel, lo, hi].into_iter().enumerate() {
                        if bf.cbuf.read_secret_for_gate_test(c + x)? != want[j] {
                            return Err(format!("A17 chunk {k} row {x} cell {j}: device and CPU differ"));
                        }
                        n += 1;
                    }
                }
            }
        }
        a17_otail(&cx.pb, bf, st)?;
        let m = cx.a17ot.len();
        let mut tmp = A17DevBuf::<u64>::alloc(m, true)?;
        d2d(&mut tmp, 0, &bf.otail, a17a::A17_OT_BASE as usize, m)?;
        let mut got = Wiped(vec![0u64; m]);
        tmp.download_secret_for_gate_test(&mut got)?;
        if let Some(i) = (0..m).find(|&i| got[i] != cx.a17ot[i]) {
            let (c, t) = (i / a17a::A17_OT_ROWS, i % a17a::A17_OT_ROWS);
            return Err(format!("A17 O_tail cell {c} slot {t}: device and CPU differ"));
        }
        Ok(n + m)
    }

    /// Adds the A17 gap limbs of C_k to the 2 gap trees folded with key 0.
    fn a17_patch(cbuf: &A17DevBuf<u64>, geo: &ChunkGeo, kd: &Kind, l: &mut RgLeavesDev, leaf: bool) -> Res<()> {
        let cols = v::a17_cols(geo).map(|c| c as usize);
        let [lo, hi] = v::a17_leaf_atoms(kd)?.map(|a| cols[a]);
        let n0 = kd.nlook - a17a::A17_LEAVES;
        a17_rg_patch_dev(cbuf, lo, hi, geo.rows(), l, [n0, n0 + 1], leaf)
    }

    /// The A17 cells of chunk k on the device: sel, gap_lo, gap_hi, the amax
    /// slice of C_k and the chunk's T_ST slots of `bf.amax`.
    fn a17_chunk(di: &DevIns, bf: &mut Bufs, k: usize) -> Res<()> {
        let geo = chunk_geo(k);
        let ts = geo.log - geo.top_bits;
        if ts != geo.tile_shift {
            return Err(format!("chunk {k}: A17 tiles of 2^{ts} rows, the PubST tiles 2^{}", geo.tile_shift));
        }
        let [sel, lo, hi, amax] = v::a17_cols(&geo).map(|c| c as usize);
        let at = A17ChunkAt { sel, lo, hi, amax };
        a17_pack_chunk_dev(&di.ch[k].w, ts, 1 << geo.top_bits, &mut bf.cbuf, at, &mut bf.amax, v::ST_SLICE as usize * k)
    }

    /// C_k of chunk `k`: the B.3 pack (cells with the CastIn e_G and the heap
    /// node, bridges), scalars, the A17 cells, then masks.
    fn regen(cx: &Ctx, di: &DevIns, bf: &mut Bufs, k: usize, scal: &[u64], mk: &MaskSet) -> Res<()> {
        let geo = chunk_geo(k);
        let cl = geo.cols();
        let n = bf.cbuf.len();
        bf.cbuf.memset_prefix(n, 0)?;
        let inp = di.pack(k);
        let pk = &mut bf.packs[geo.kind];
        pack_b3_chunk_dev(pk, &inp, &cx.hyper, 0)?;
        let g = &cx.geoms[geo.kind];
        d2d(&mut bf.cbuf, 0, pk.cols()?, 0, g.cols_words())?;
        d2d(&mut bf.cbuf, geo.col(cl.bridge) as usize, pk.bridge()?, 0, g.bridge_words())?;
        h2d(&mut bf.cbuf, geo.col(cl.scalar) as usize, scal)?;
        a17_chunk(di, bf, k)?;
        h2d(&mut bf.cbuf, mk.zc_lo, &mk.zc)?;
        h2d(&mut bf.cbuf, geo.col(cl.slot) as usize, &mk.slot)?;
        Ok(())
    }

    /// Chunk k's w, m, v into OR14_in, w', m', v' into OR14_out, w8 into MR14
    /// (the embedding also at the unembedding offset), its 3 heap root cells
    /// into the root slots.
    fn fill_end_slices(cx: &Ctx, bf: &mut Bufs, k: usize) -> Res<()> {
        let geo = chunk_geo(k);
        let kd = &cx.pb.kinds[geo.kind];
        let (at, n, br) = (geo.flat_off as usize, geo.rows(), geo.cols().bridge);
        let tb = v::TIE_BRIDGES;
        let bases = [v::OR_W, v::OR_M, v::OR_V];
        for j in 0..3 {
            d2d(&mut bf.or_in, bases[j] as usize + at, &bf.cbuf, geo.col(br + tb[j]) as usize, n)?;
            d2d(&mut bf.or_out, bases[j] as usize + at, &bf.cbuf, geo.col(br + tb[3 + j]) as usize, n)?;
        }
        let w8 = geo.col(br + tb[6]) as usize;
        d2d(&mut bf.mr14, v::mr14_off(k) as usize, &bf.cbuf, w8, n)?;
        if geo.kind == 2 {
            d2d(&mut bf.mr14, (f8::UNEMB_OFF + geo.flat_off) as usize, &bf.cbuf, w8, n)?;
        }
        for c in 0..3 {
            d2d(&mut bf.roots, 4 * k + c, &bf.cbuf, v::root_cell(kd, &geo, c) as usize, 1)?;
        }
        Ok(())
    }

    #[derive(Clone, Copy, Default)]
    struct Phases {
        a10: f64,
        mask_gen: f64,
        p1_pack: f64,
        p1_rg: f64,
        p1_fill: f64,
        p1_commit: f64,
        p1_end: f64,
        pass1: f64,
        p2_regen: f64,
        p2_mask: f64,
        p2_zc: f64,
        p2_rg: f64,
        p2_ft: f64,
        p2_tie: f64,
        p2_open: f64,
        p2_otail: f64,
        pass2: f64,
        tab_build: f64,
        tab_ft: f64,
        end_open: f64,
        total: f64,
    }

    struct Proved {
        bytes: Vec<u8>,
        ph: Phases,
        pass1_peak: u64,
        peak: u64,
        post_used: u64,
        claims: usize,
        terms: usize,
        digest: [u8; 32],
        or_in: [u8; 32],
        or_out: [u8; 32],
        mr: [u8; 32],
        e1: Vec<MftStats>,
        self_checks: usize,
    }

    /// The proof-end handle `c` is `oracle` at `shape` in mode 7 under `seed`.
    fn end_handle_ok(c: &GpuCommitment<'_>, oracle: u32, shape: Shape, seed: &GpuSeed) -> bool {
        c.public().cfg == v::cfg(oracle) && c.public().shape == shape && c.committed_under(seed)
    }

    /// The honest optimizer proof. `OR14_out` is committed under the caller's
    /// `seed_end` and returned with its rows dropped; with `prev` (the previous
    /// step's `OR14_out`), `OR14_in` is that commitment restored on these cells.
    /// `mr` (rows dropped) and `br` are the `0xB9` proof's MR14 and BR14 under
    /// `seed_end`; MR14's rows come back only from cells equal to its own.
    #[allow(clippy::too_many_arguments)]
    fn prove<'s>(
        cx: &Ctx,
        w: &Wit,
        di: &mut DevIns,
        bf: &mut Bufs,
        vs: &VramSampler,
        seed_end: &'s GpuSeed,
        mut prev: Option<&mut GpuCommitment<'_>>,
        mr: &mut GpuCommitment<'_>,
        br: &GpuCommitment<'_>,
        flags: u64,
    ) -> Res<(Proved, GpuCommitment<'s>)> {
        let pb = &cx.pb;
        let p = Params::SETTLED;
        let mut ph = Phases::default();
        let t_all = Instant::now();

        // This copy stays on device. The separate A10 consistency check
        // reads the clip word back to compare with the CPU reference.
        let t = Instant::now();
        {
            let a10 = a10_clip(&w.g_flat, LLAMA_NANO_8M_PARAMS, &AdamRecipe::NANO, StepTamper::None)?;
            if a10.report.refused != 0 {
                return Err(format!("A10 refused {} records", a10.report.refused));
            }
            copy_u32(di.c.as_mut_ptr(), a10.clip.as_ptr())?;
            if forge() == Forge::Clip {
                di.c.upload_prefix(&[w.c_word]).map_err(|e| format!("upload forged c: {e:?}"))?;
            }
        }
        let scal: &[Wiped<u64>] = &cx.scal;
        ph.a10 = ms(t);

        let seeds =
            (0..N_CHUNKS + 1).map(|_| GpuSeed::fresh().map_err(|e| format!("seed: {e:?}"))).collect::<Res<Vec<_>>>()?;
        let seed_in = &seeds[N_CHUNKS];

        let t = Instant::now();
        let mut ent = Ent::new();
        let masks = (0..N_CHUNKS).map(|k| gen_masks(pb, &chunk_geo(k), &mut ent)).collect::<Res<Vec<_>>>()?;
        let mut small = tail_small(pb, scal, &masks, &cx.top)?;
        let (oft, cs_ot) = gen_otail_masks(&pb.ot, &mut ent, &mut small)?;
        let mut cs_sum = Wiped(vec![0u64; 3]);
        for u in masks.iter().flat_map(|m| m.cs.iter()).chain(cs_ot.iter()) {
            for c in 0..3 {
                cs_sum[c] = addp(cs_sum[c], u[c]);
            }
        }
        let tail = gen_table_masks(pb, &mut ent, &cs_sum)?;
        drop(ent);
        ph.mask_gen = ms(t);

        // Pass 1: stream the 19 chunks into their commitments
        let t1 = Instant::now();
        bf.mult.zero()?;
        let [(s5, o5), (s6, o6), (s7, o7)] = v::chunk_shapes();
        let mut idx: Option<(usize, RgLeavesDev)> = None;
        let mut coms_c = Vec::with_capacity(N_CHUNKS);
        let mut coms_d = Vec::with_capacity(N_CHUNKS);
        let (mut root_c, mut root_d) = (Vec::with_capacity(N_CHUNKS), Vec::with_capacity(N_CHUNKS));
        for k in 0..N_CHUNKS {
            let geo = chunk_geo(k);
            let kd = &pb.kinds[geo.kind];
            let desc = &cx.descs[geo.kind];
            let t = Instant::now();
            regen(cx, di, bf, k, &scal[k], &masks[k])?;
            ph.p1_pack += ms(t);

            let t = Instant::now();
            let n = geo.rows();
            if idx.as_ref().map(|x| x.0) != Some(geo.kind) {
                drop(idx.take());
                idx = Some((geo.kind, RgLeavesDev::alloc(kd.nlook, n as u64, false, true)?));
            }
            let li = &mut idx.as_mut().ok_or("index leaves")?.1;
            {
                let bat = geo.col(geo.cols().bridge) as usize;
                let src = RgSource::from_parts_form(&bf.cbuf, 0, n as u64, &bf.cbuf, bat, n as u64, n, kd.form)?;
                let inp = di.rg(k, desc);
                li.index_pass(desc, &src, &inp)?;
            }
            a17_patch(&bf.cbuf, &geo, kd, li, false)?;
            bf.mult.accum(li, n)?;
            ph.p1_rg += ms(t);

            let t = Instant::now();
            fill_end_slices(cx, bf, k)?;
            ph.p1_fill += ms(t);

            let t = Instant::now();
            // SAFETY: C_k and D_k hold 2^log_n canonical cells each.
            let mut c = unsafe { GpuCommitment::commit_device(&seeds[k], bf.cbuf.as_ptr(), s5, v::cfg(o5), &p) }
                .map_err(|e| format!("commit C{k}: {e:?}"))?;
            c.drop_rows().map_err(|e| format!("drop rows C{k}: {e:?}"))?;
            h2d(&mut bf.d[k], 0, &masks[k].d)?;
            if k == GAIN_CHUNK {
                d2d(&mut bf.d[k], v::D_FLOOR as usize, &di.floors, 0, di.floors.len())?;
            }
            // SAFETY: D_k holds 2^log_n canonical cells.
            let d = unsafe { GpuCommitment::commit_device(&seeds[k], bf.d[k].as_ptr(), s6, v::cfg(o6), &p) }
                .map_err(|e| format!("commit D{k}: {e:?}"))?;
            root_c.push(c.root());
            root_d.push(d.root());
            coms_c.push(Some(c));
            coms_d.push(Some(d));
            ph.p1_commit += ms(t);
        }
        drop(idx);

        let t = Instant::now();
        h2d(&mut bf.otail, v::T_TAIL as usize, &tail)?;
        h2d(&mut bf.otail, v::T_SCAL as usize, &small)?;
        d2d(&mut bf.otail, v::T_ROOT as usize, &bf.roots, 0, v::ROOT_SPAN as usize)?;
        h2d(&mut bf.otail, v::T_OFT as usize, &oft)?;
        d2d(&mut bf.otail, v::T_FLOOR as usize, &di.floors, 0, di.floors.len())?;
        let st0 = (v::T_ST - v::T_SCAL) as usize;
        a17_otail(pb, bf, &small[st0..st0 + v::OT_N])?;
        fill_osrc(bf, &pb.ot)?;
        {
            let mut li = RgLeavesDev::alloc(v::OT_LOOK, v::OT_N as u64, false, true)?;
            let src = RgSource::from_oracle(&bf.osrc, 0, 0, v::OT_N as u64, v::OT_N, false)?;
            let inp = di.ot_inputs();
            li.index_pass(&cx.odesc, &src, &inp)?;
            bf.mult.accum(&li, v::OT_N)?;
            li.scrub()?;
        }
        d2d(&mut bf.otail, 0, bf.mult.mult(), 0, v::RG_NTAB)?;
        let [(e5, _), (e6, _), (e8, _), (e9, _), (e10, _), (e15, _)] = v::end_shapes();
        let c_in_own = match prev.as_deref_mut() {
            Some(pc) => {
                // SAFETY: OR14_in holds the cells the previous step committed as OR14_out.
                unsafe { pc.restore_rows_device_as_opt_in(bf.or_in.as_ptr(), &p) }
                    .map_err(|e| format!("restore OR14_in: {e:?}"))?;
                None
            }
            // SAFETY: OR14_in holds its shape's canonical cells.
            None => Some(
                unsafe { GpuCommitment::commit_device(seed_in, bf.or_in.as_ptr(), e8, v::cfg(ORACLE_OPT_IN), &p) }
                    .map_err(|e| format!("commit OR14_in: {e:?}"))?,
            ),
        };
        let c_in: &GpuCommitment<'_> = match (&c_in_own, prev.as_deref()) {
            (Some(c), _) => c,
            (None, Some(pc)) => pc,
            (None, None) => return Err("no OR14_in commitment".into()),
        };
        if c_in.public().cfg != v::cfg(ORACLE_OPT_IN) || c_in.public().shape != e8 {
            return Err(format!("OR14_in commitment {:?}", c_in.public()));
        }
        // SAFETY: the 4 other proof-end buffers hold their shapes' canonical cells.
        let mut c_out = unsafe { GpuCommitment::commit_device(seed_end, bf.or_out.as_ptr(), e9, v::cfg(ORACLE_OPT_OUT), &p) }
            .map_err(|e| format!("commit OR14_out: {e:?}"))?;
        if !end_handle_ok(mr, ORACLE_MODEL, e5, seed_end) || !end_handle_ok(br, ORACLE_BOUNDARY, e6, seed_end) {
            return Err(format!("0xB9 MR14 {:?} or BR14 {:?}: not the proof-end shapes under seed_end", mr.public(), br.public()));
        }
        if forge() == Forge::Recast {
            let d = RECAST_CELLS.with(|c| c.borrow_mut().take()).ok_or("recast: no forged MR14 cells staged")?;
            let mut h = HostScrub::<u64>::zeroed(bf.mr14.len());
            bf.mr14.download_secret_for_gate_test(&mut h)?;
            for &(i, was, now) in d.iter() {
                if h.get(i) != Some(&was) {
                    return Err(format!("recast: MR14 cell {i} is not the optimizer's A11 cell"));
                }
                h[i] = now;
            }
            bf.mr14.upload_prefix(&h)?;
            eprintln!("TV_F8_FORGE recast: {} optimizer MR14 cell(s) set to the 0xB9 forged model, 1 commitment", d.len());
        }
        // SAFETY: MR14 holds the 2^log_n canonical cells pass 1 filled.
        if let Err(e) = unsafe { mr.restore_rows_device(bf.mr14.as_ptr(), &p) } {
            if JOIN_PROBE.load(Ordering::Relaxed) {
                let mut h = HostScrub::<u64>::zeroed(bf.mr14.len());
                if bf.mr14.download_secret_for_gate_test(&mut h).is_ok() {
                    PROBE_MR14.with(|c| *c.borrow_mut() = Some(h));
                }
            }
            return Err(format!("MR14: the optimizer's A11 cells differ from the 0xB9 committed model ({e:?})"));
        }
        let c_tail = unsafe { GpuCommitment::commit_device(seed_end, bf.otail.as_ptr(), e10, v::cfg(ORACLE_TAIL), &p) }
            .map_err(|e| format!("commit O_tail: {e:?}"))?;
        ph.p1_end = ms(t);
        ph.pass1 = ms(t1);
        let pass1_peak = vs.peak();

        // every root, then (gamma, beta, mu) and the tie challenges
        let mut ch = v::chain(pb, flags);
        let roots6 = [mr.root(), br.root(), c_in.root(), c_out.root(), c_tail.root(), [0u8; 32]];
        v::absorb_roots(&mut ch, &v::all_roots(&root_c, &root_d, &roots6));
        let rg = v::squeeze_rg(&mut ch);
        let tc = v::squeeze_tie(&mut ch)?;
        let bc = v::squeeze_bridge(&mut ch)?;
        let rch = ZkmlTvRgCh::from_ext(rg.gamma, rg.beta, rg.mu);

        // Pass 2: per chunk, the zero-check, the stack, the ties and the opening
        let t2 = Instant::now();
        let mut leaves: Option<(usize, RgLeavesDev)> = None;
        let mut cws = Vec::with_capacity(N_CHUNKS);
        let mut root_mask = Vec::with_capacity(N_CHUNKS);
        let mut vals = Vec::with_capacity(N_CHUNKS);
        let mut bvals: Vec<Vec<E>> = Vec::with_capacity(N_CHUNKS);
        let mut blinded = E::zero();
        let mut e1 = Vec::with_capacity(N_CHUNKS + 1);
        let (mut claims_n, mut terms_n, mut self_checks) = (0usize, 0usize, 0usize);
        for k in 0..N_CHUNKS {
            let geo = chunk_geo(k);
            let kd = &pb.kinds[geo.kind];
            let desc = &cx.descs[geo.kind];
            let t = Instant::now();
            regen(cx, di, bf, k, &scal[k], &masks[k])?;
            ph.p2_regen += ms(t);

            let t = Instant::now();
            let mk = GpuCommitment::commit_zk_mask_e(&seeds[k], v::ELL_MAX, END_LAYER, &p)
                .map_err(|e| format!("mask {k}: {e:?}"))?;
            if mk.public().cfg != v::cfg(o7) || mk.public().shape != s7 {
                return Err(format!("mask commitment {k}: {:?}", mk.public()));
            }
            v::absorb_mask_root(&mut ch, &mk.root());
            root_mask.push(mk.root());
            ph.p2_mask += ms(t);

            let t = Instant::now();
            let (pf, tx) = {
                let oracles = [ZcDevOracle { oracle: ORACLE_MODEL, cells: &bf.cbuf }];
                let mut plan = Kc2ZcPlanDev::from_host(&cx.hosts[geo.kind], &oracles)?;
                plan.prove_to_rust_proof(&ch)?
            };
            let zo = replay_on_host_chain(&mut ch, &kd.st, &pf, &tx)?;
            ph.p2_zc += ms(t);

            let t = Instant::now();
            let n = geo.rows();
            if leaves.as_ref().map(|x| x.0) != Some(geo.kind) {
                drop(leaves.take());
                leaves = Some((geo.kind, RgLeavesDev::alloc(kd.nlook, n as u64, true, false)?));
            }
            let lo = &mut leaves.as_mut().ok_or("leaf buffer")?.1;
            {
                let bat = geo.col(geo.cols().bridge) as usize;
                let src = RgSource::from_parts_form(&bf.cbuf, 0, n as u64, &bf.cbuf, bat, n as u64, n, kd.form)?;
                let inp = di.rg(k, desc);
                lo.leaf_pass(desc, &rch, &src, &inp)?;
            }
            a17_patch(&bf.cbuf, &geo, kd, lo, true)?;
            ph.p2_rg += ms(t);

            let t = Instant::now();
            let inc = MftIn {
                t: kd.nlook as u32,
                depth: geo.log,
                leaves: lo.out().ok_or("no leaf buffer")?.as_ptr(),
                slot: bf.cbuf.as_ptr().wrapping_add(geo.col(geo.cols().slot) as usize),
                slot_cells: n as u64,
                tail: bf.d[k].as_ptr(),
                tail_cells: v::D_RC_SPAN as u64,
                rb: 0,
                rf: v::SLOT_RF,
                rc: 0,
            };
            let (prc, oc, st) = stack(&mut ch, &inc, &kd.geom_c, &|t, z| v::chunk_leaf(kd, &rg, t, z))?;
            lo.scrub()?;
            e1.push(st);
            ph.p2_ft += ms(t);

            let t = Instant::now();
            let (val, valc, bv) = {
                let src = Src {
                    dev: vec![(ORACLE_MODEL, &bf.cbuf), (ORACLE_BOUNDARY, &bf.d[k])],
                    host: vec![
                        (ORACLE_MODEL, &scal[k][..v::SCALAR_HOST], geo.col(geo.cols().scalar)),
                        (ORACLE_BOUNDARY, &masks[k].d[..], 0),
                    ],
                };
                let nb = v::n_bridge_vals(pb, k);
                let mut cls = vec![v::tie_chunk(kd, &tc, &geo, E::zero()), v::ctie_chunk(kd, &tc, E::zero())];
                cls.extend(v::bridge_chunk(pb, &bc, k, &vec![E::zero(); nb]));
                cls.extend(v::copy_claims(kd, &geo, &tc));
                cls.push(tc.sel[k].clone());
                let got = eval_claims(&mut bf.ol, &cls, &src)?;
                let (sel, copies) = got[2 + nb..].split_last().ok_or("chunk claims: no A17 sel sum")?;
                for (i, x) in copies.iter().enumerate() {
                    if !x.is_zero() {
                        return Err(format!("chunk {k}: heap copy tie {i} does not hold on C_k"));
                    }
                    self_checks += 1;
                }
                if *sel != tc.sel[k].value {
                    return Err(format!("chunk {k}: an A17 tile sel sum is off 1 on C_k"));
                }
                self_checks += 1;
                (got[0], got[1], got[2..2 + nb].to_vec())
            };
            {
                let (r0, r1) = ((v::T_ROOT - v::T_SCAL) as usize, (v::T_ROOT + v::ROOT_SPAN - v::T_SCAL) as usize);
                let end = Src {
                    dev: vec![
                        (ORACLE_OPT_IN, &bf.or_in),
                        (ORACLE_OPT_OUT, &bf.or_out),
                        (ORACLE_MODEL, &bf.mr14),
                        (ORACLE_BOUNDARY, &bf.br14),
                        (ORACLE_TAIL, &bf.otail),
                    ],
                    host: vec![(ORACLE_TAIL, &small[..r0], v::T_SCAL), (ORACLE_TAIL, &small[r1..], v::T_ROOT + v::ROOT_SPAN)],
                };
                if eval_claims(&mut bf.ol, &[v::tie_end(&tc, &geo, E::zero())], &end)?[0] != val {
                    let why = format!("chunk {k}: tie value of C_k differs from the proof-end oracles");
                    forge_pass("chunk tie to MR14 and BR14", &[Forge::Recast, Forge::GradSwap], Err(why))?;
                }
                self_checks += 1;
            }
            v::absorb_tie_vals(&mut ch, val, valc);
            v::absorb_bridge_vals(&mut ch, &bv);
            let claims = v::chunk_claims(pb, &geo, &tc, &bc, &zo, &oc, val, valc, &bv);
            claims_n += claims.len();
            terms_n += claims.iter().map(|c| c.terms.len()).sum::<usize>();
            let lin = claims
                .iter()
                .map(|c| gpu_claim(c, &[ORACLE_MODEL, ORACLE_BOUNDARY, ORACLE_END_MASK]))
                .collect::<Res<Vec<_>>>()?;
            ph.p2_tie += ms(t);

            let t = Instant::now();
            let mut c = coms_c[k].take().ok_or("C_k commitment")?;
            let d = coms_d[k].take().ok_or("D_k commitment")?;
            // SAFETY: C_k holds the committed cells; every write was synced.
            unsafe { c.restore_rows_device(bf.cbuf.as_ptr(), &p) }.map_err(|e| format!("restore C{k}: {e:?}"))?;
            let singles: Vec<Vec<Claim<E>>> = (0..3).map(|_| Vec::new()).collect();
            let c2p = open_end(&[&c, &d, &mk], &singles, &lin, &p, &mut ch).map_err(|e| format!("open chunk {k}: {e:?}"))?;
            drop((c, d, mk));
            ph.p2_open += ms(t);
            blinded += oc.blinded_sum;
            vals.push((val, valc));
            cws.push(v::ChunkWire { zc: v::zc_words(&pf), ft: v::ft_elems(&prc), v: val, vc: valc, bv: bv.clone(), c2p });
            bvals.push(bv);
        }
        drop(leaves);
        ph.pass2 = ms(t2);

        // the O_tail checks: the zero-check on O_tail, then their stack
        let t = Instant::now();
        let (opf, otx) = {
            let oracles = [ZcDevOracle { oracle: ORACLE_TAIL, cells: &bf.otail }];
            let mut plan = Kc2ZcPlanDev::from_host(&cx.host_ot, &oracles)?;
            plan.prove_to_rust_proof(&ch)?
        };
        let oz = replay_on_host_chain(&mut ch, &pb.ot.st, &opf, &otx)?;
        let (pro, oo) = {
            let mut lo = RgLeavesDev::alloc(v::OT_LOOK, v::OT_N as u64, true, false)?;
            {
                let src = RgSource::from_oracle(&bf.osrc, 0, 0, v::OT_N as u64, v::OT_N, false)?;
                let inp = di.ot_inputs();
                lo.leaf_pass(&cx.odesc, &rch, &src, &inp)?;
            }
            let ino = MftIn {
                t: v::OT_LOOK as u32,
                depth: v::OT_K as u32,
                leaves: lo.out().ok_or("no O_tail leaf buffer")?.as_ptr(),
                slot: bf.otail.as_ptr().wrapping_add(v::T_OFT as usize),
                slot_cells: v::TAIL_SPAN as u64,
                tail: null(),
                tail_cells: 0,
                rb: v::TAB_RB,
                rf: v::TAB_RF,
                rc: v::TAB_RC,
            };
            let (pro, oo, st) = stack(&mut ch, &ino, &pb.ot.geom, &|t, z| v::otail_leaf(&pb.ot, &rg, t, z))?;
            lo.scrub()?;
            e1.push(st);
            (pro, oo)
        };
        blinded += oo.blinded_sum;
        ph.p2_otail = ms(t);

        // the shared table, sum_chunks + sum_otail == sum_table, the O_end opening
        let t = Instant::now();
        bf.tab.build_form(&rch, &bf.mult, OptForm::B3Dense)?;
        bf.mult.scrub()?;
        ph.tab_build = ms(t);
        let t = Instant::now();
        let int = MftIn {
            t: v::T_TAB as u32,
            depth: v::D_TAB as u32,
            leaves: bf.tab.tab().as_ptr(),
            slot: bf.otail.as_ptr().wrapping_add(v::T_TAIL as usize),
            slot_cells: v::TAIL_SPAN as u64,
            tail: null(),
            tail_cells: 0,
            rb: v::TAB_RB,
            rf: v::TAB_RF,
            rc: v::TAB_RC,
        };
        let (prt, ot, st) = stack(&mut ch, &int, &pb.geom_t, &|t, z| v::table_leaf(&pb.tab, &rg, t, z))?;
        bf.tab.scrub()?;
        e1.push(st);
        ph.tab_ft = ms(t);
        if blinded != ot.blinded_sum {
            return Err("honest prover: blinded sum over 19 chunks != sum of the table".into());
        }

        let t = Instant::now();
        let me = GpuCommitment::commit_end_mask_ext(seed_end, v::E_ELL, &p).map_err(|e| format!("O_end mask: {e:?}"))?;
        if me.public().cfg != v::cfg(ORACLE_END_MASK_EXT) || me.public().shape != e15 {
            return Err(format!("O_end mask commitment {:?}", me.public()));
        }
        v::absorb_mask_root(&mut ch, &me.root());
        let ec = v::squeeze_end(&mut ch, pb)?;
        let claims = v::end_claims_for_flags(pb, &tc, &bc, &ec, &ot, &oz, &oo, &vals, &bvals, flags);
        {
            let (r0, r1) = ((v::T_ROOT - v::T_SCAL) as usize, (v::T_ROOT + v::ROOT_SPAN - v::T_SCAL) as usize);
            let end = Src {
                dev: vec![
                    (ORACLE_OPT_IN, &bf.or_in),
                    (ORACLE_OPT_OUT, &bf.or_out),
                    (ORACLE_MODEL, &bf.mr14),
                    (ORACLE_BOUNDARY, &bf.br14),
                    (ORACLE_TAIL, &bf.otail),
                ],
                host: vec![
                    (ORACLE_TAIL, &tail[..], v::T_TAIL),
                    (ORACLE_TAIL, &small[..r0], v::T_SCAL),
                    (ORACLE_TAIL, &small[r1..], v::T_ROOT + v::ROOT_SPAN),
                    (ORACLE_TAIL, &oft[..], v::T_OFT),
                ],
            };
            let ties = claims.len().checked_sub(v::n_end_ties_for_flags(pb, flags)).ok_or("O_end claims fewer than the ties")?;
            let got = eval_claims(&mut bf.ol, &claims[ties..], &end)?;
            for (i, (cl, g)) in claims[ties..].iter().zip(got.iter()).enumerate() {
                if *g != cl.value {
                    let why = format!("O_end tie claim {i} of {} does not hold on the committed cells", got.len());
                    forge_pass("O_end tie claim", &[Forge::Recast, Forge::GradSwap], Err(why))?;
                }
                self_checks += 1;
            }
        }
        claims_n += claims.len();
        terms_n += claims.iter().map(|c| c.terms.len()).sum::<usize>();
        let order = [ORACLE_MODEL, ORACLE_BOUNDARY, ORACLE_OPT_IN, ORACLE_OPT_OUT, ORACLE_TAIL, ORACLE_END_MASK_EXT];
        let lin = claims.iter().map(|c| gpu_claim(c, &order)).collect::<Res<Vec<_>>>()?;
        let singles: Vec<Vec<Claim<E>>> = (0..6).map(|_| Vec::new()).collect();
        let c2p_end = open_end_multi_seed(&[&*mr, br, c_in, &c_out, &c_tail, &me], &singles, &lin, &p, &mut ch)
            .map_err(|e| format!("O_end open: {e:?}"))?;
        ph.end_open = ms(t);
        ph.total = ms(t_all);
        let peak = vs.peak();

        let root_end = [mr.root(), br.root(), c_in.root(), c_out.root(), c_tail.root(), me.root()];
        c_out.drop_rows().map_err(|e| format!("drop rows OR14_out: {e:?}"))?;
        mr.drop_rows().map_err(|e| format!("drop rows MR14: {e:?}"))?;
        drop((c_tail, c_in_own, me));
        drop((coms_c, coms_d));
        for s in seeds {
            s.wipe().map_err(|e| format!("seed wipe: {e:?}"))?;
        }
        drain_dcache();
        let ns = bf.osrc.len();
        bf.osrc.memset_prefix(ns, 0)?;
        drop((tail, small, oft, cs_ot, cs_sum, masks));
        sync()?;
        let post_used = dev_used();

        let wire = v::Wire {
            hyper: pb.hyper,
            step_t: pb.step_t,
            flags,
            scales: pb.pst.scales,
            root_c,
            root_d,
            root_mask,
            root_end,
            chunks: cws,
            ot_zc: v::zc_words(&opf),
            ot_ft: v::ft_elems(&pro),
            ftt: v::ft_elems(&prt),
            c2p_end,
        };
        let (bytes, _) = v::wire_bytes(&wire);
        Ok((Proved {
            bytes,
            ph,
            pass1_peak,
            peak,
            post_used,
            claims: claims_n,
            terms: terms_n,
            digest: ch.digest(),
            or_in: root_end[2],
            or_out: root_end[3],
            mr: root_end[0],
            e1,
            self_checks,
        }, c_out))
    }

    fn scrub_total(e1: &[MftStats]) -> u64 {
        let e1_fail: u64 = e1.iter().map(|s| u64::from(s.scrub_fail != 0) + u64::from(s.scrubbed != 1)).sum();
        olp::scrub_failures()
            + olp::chunk_scrub_failures()
            + zc_scrub_failures()
            + rgg::rg_scrub_failures()
            + a17::scrub_failures()
            + e1_fail
    }


    // ---- Host helpers, checkpoint I/O, secret files

    fn scrub<T: Copy + Default>(v: &mut [T]) {
        for x in v.iter_mut() {
            // SAFETY: `x` is a valid exclusive reference into the live slice.
            unsafe { std::ptr::write_volatile(x as *mut T, T::default()) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }

    fn dup<T: Copy + Default>(a: &[T]) -> HostScrub<T> {
        let mut c = HostScrub::zeroed(a.len());
        c.copy_from_slice(a);
        c
    }

    /// Move a library-returned vector into a scrubbed buffer and zero the original.
    fn own<T: Copy + Default>(mut v: Vec<T>) -> HostScrub<T> {
        let c = dup(&v);
        scrub(&mut v);
        c
    }

    /// Master offsets of the 74 tensors by name.
    struct Offs(std::collections::HashMap<String, (usize, usize)>);

    impl Offs {
        fn new(specs: &[TensorSpec]) -> Self {
            let mut m = std::collections::HashMap::new();
            let mut off = 0;
            for s in specs {
                m.insert(s.name.clone(), (off, s.len));
                off += s.len;
            }
            Self(m)
        }
        fn at(&self, name: &str) -> (usize, usize) {
            self.0[name]
        }
    }

    fn e4m3(c: u8) -> f64 {
        let s = if c & 0x80 != 0 { -1.0 } else { 1.0 };
        let (e, m) = ((c >> 3) & 0xF, c & 7);
        if e == 0 {
            s * (m as f64 / 8.0) * 2f64.powi(-6)
        } else {
            s * (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7)
        }
    }

    struct Zkll {
        header: serde_json::Value,
        data: HostScrub<u8>,
        offs: std::collections::HashMap<String, usize>,
    }

    fn read_zkll(path: &Path) -> Result<Zkll, String> {
        let b = own(std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?);
        if b.len() < 16 || &b[..8] != b"ZKLL3C\0\0" {
            return Err("template is not ZKLL3C".into());
        }
        let hl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        if 16 + hl > b.len() {
            return Err("template header length".into());
        }
        let header: serde_json::Value = serde_json::from_slice(&b[16..16 + hl]).map_err(|e| format!("header: {e}"))?;
        let mut offs = std::collections::HashMap::new();
        for t in header["tensors"].as_array().ok_or("no tensors")? {
            offs.insert(t["name"].as_str().ok_or("name")?.to_string(), t["offset"].as_u64().ok_or("offset")? as usize);
        }
        Ok(Zkll { header, data: dup(&b[16 + hl..]), offs })
    }

    fn zkll_spans(l: usize, kind: &str) -> Vec<(String, usize)> {
        match kind {
            "wq" | "wo" => (0..H).map(|h| (format!("h{l}.{kind}.{h}"), D * HD)).collect(),
            "wk" | "wv" => vec![(format!("h{l}.{kind}.0"), D * HD)],
            _ => vec![(format!("h{l}.w_{kind}"), D * F)],
        }
    }

    // ---- Lane B3-JOIN: the real step

    const V: usize = 4096;
    const D: usize = 256;
    const L: usize = 8;
    const H: usize = 4;
    const HD: usize = 64;
    const F: usize = 1024;
    const S: usize = 256;
    const GAIN_WORDS: usize = 17 * 256;

    struct Floors {
        vals: Wiped<i32>,
        words: Wiped<u64>,
    }

    impl Floors {
        fn copy(&self) -> Floors {
            Floors { vals: Wiped(self.vals.to_vec()), words: Wiped(self.words.to_vec()) }
        }
    }

    /// The B3 gradients of 1 step in the flat order (each tensor in its BR14
    /// order): leg A `N` and `e_G` per word (0 on the gains), the scatter leg
    /// per embedding word, and the opt19 FLOOR blocks from the floor rows of
    /// each GEMM's operand casts.
    struct Grads {
        n: Wiped<i64>,
        eg: Wiped<i32>,
        sn: Wiped<i64>,
        seg: Wiped<i32>,
        floors: Floors,
    }

    /// `hg` in the flat order with its FLOOR blocks: cell 0 of `want_cells`
    /// takes the out-side floor row, cell 1 the in-side one; a cell that 2
    /// tensors set apart is refused.
    fn b3_grads(offs: &Offs, hg: &B3HostGrads) -> Res<Grads> {
        let fl = v::FL_BLK as usize;
        let mut vals = Wiped(vec![0i32; v::N_FLOOR_BLK * fl]);
        let mut set = vec![false; vals.len()];
        let mut n = Wiped(vec![0i64; LLAMA_NANO_8M_PARAMS]);
        let mut eg = Wiped(vec![0i32; LLAMA_NANO_8M_PARAMS]);
        let (mut sn, mut seg) = (Wiped(vec![0i64; D * V]), Wiped(vec![0i32; D * V]));
        if offs.at("embedding") != (0, D * V) || hg.rows.len() != f8::N_SCALES + 1 {
            return Err(format!("B3 gradients: {} rows, embedding at {:?}", hg.rows.len(), offs.at("embedding")));
        }
        let mut put = |blk: usize, cell: u64, x: i32| -> Res<()> {
            let at = blk * fl + cell as usize;
            if set[at] && vals[at] != x {
                return Err(format!("FLOOR block {blk} cell {cell}: 2 tensors set it apart"));
            }
            (vals[at], set[at]) = (x, true);
            Ok(())
        };
        for (i, r) in hg.rows.iter().enumerate() {
            let scat = r.slot == "emb.scatter";
            let name = if scat { "embedding" } else { r.slot.strip_prefix("g_").ok_or_else(|| format!("B3 row {}", r.slot))? };
            let (off, len) = offs.0.get(name).copied().ok_or_else(|| format!("B3 row {}: no tensor {name}", r.slot))?;
            if len != 1usize << r.log_size || hg.n[i].len() != len || hg.e_g[i].len() != len {
                return Err(format!("B3 row {}: {} words, tensor {name} of {len}", r.slot, hg.n[i].len()));
            }
            if scat {
                sn.copy_from_slice(&hg.n[i]);
                seg.copy_from_slice(&hg.e_g[i]);
            } else {
                n[off..off + len].copy_from_slice(&hg.n[i]);
                eg[off..off + len].copy_from_slice(&hg.e_g[i]);
            }
            let sp = &r.spec;
            let (out_rows, in_rows) = if scat { (&[][..], &hg.a[i][..]) } else { (&hg.a[i][..], &hg.b[i][..]) };
            for (iv, &x) in out_rows.iter().enumerate() {
                let [(b0, c0), _] = want_cells(name, sp.out_slot_index(0, iv, 0) as u64, false)?;
                put(b0, c0, x)?;
            }
            for (jv, &x) in in_rows.iter().enumerate() {
                let w = want_cells(name, sp.out_slot_index(0, 0, jv) as u64, scat)?;
                let (b1, c1) = if scat { w[0] } else { w[1] };
                put(b1, c1, x)?;
            }
        }
        let words = Wiped(vals.iter().map(|&x| v::word_i(i64::from(x))).collect());
        Ok(Grads { n, eg, sn, seg, floors: Floors { vals, words } })
    }

    struct Wit {
        rows: Vec<Wiped<B3ParamIn>>,
        st: StepIn,
        c_word: u32,
        /// The CPU norm tree's square sum (the clip tail's input).
        nu: u32,
        a10_records: u64,
        g_flat: DevSlice<u32>,
        floors: Floors,
        /// Host twin for the CPU checks: per chunk and tile, the A17 amax key
        /// and its first row.
        a17t: Vec<Vec<(u32, usize)>>,
    }

    /// The master state words of 1 step input, flat `nano_model_specs` order.
    struct StateIn<'a> {
        w: &'a [u32],
        m: &'a [u32],
        v: &'a [u32],
    }

    /// Row x of chunk k from the real state and the B3 gradient legs (the
    /// scatter leg on the tied embedding); gains frozen, padding 0. Its COL_EG
    /// floor sum must equal the B3 engine's `e_G` of the word.
    fn real_row(pb: &Pub, gr: &Grads, k: usize, x: usize, st: &StateIn<'_>) -> Res<B3ParamIn> {
        let geo = chunk_geo(k);
        let zero = GradInt { n: 0, e_g: 0 };
        let tied = geo.kind == 2;
        let i = geo.flat_off as usize + x;
        if x >= geo.n_train() {
            if x >= geo.n_real {
                return Ok(B3ParamIn { w: 0, m: 0, v: 0, g: zero, g_scat: tied.then_some(zero), dmask: false });
            }
            if (st.w[i], st.m[i], st.v[i]) != (r::ONE, 0, 0) {
                let s = redact(format!("{:#x}, {:#x}, {:#x}", st.w[i], st.m[i], st.v[i]));
                return Err(format!("gain row {i}: state ({s}) is not (1.0, 0, 0)"));
            }
            return Ok(B3ParamIn { w: r::ONE, m: 0, v: 0, g: zero, g_scat: tied.then_some(zero), dmask: false });
        }
        let leg = |scat: bool| -> Res<GradInt> {
            let (n, want) = if scat { (gr.sn[i], gr.seg[i]) } else { (gr.n[i], gr.eg[i]) };
            let e_g = row_eg(pb, &gr.floors.vals, k, x, scat);
            if e_g != want {
                return Err(format!("chunk {k} row {x} leg {scat}: the COL_EG floor sum is off the B3 e_G"));
            }
            if n.unsigned_abs() > LIM as u64 {
                return Err(format!("chunk {k} row {x} leg {scat}: a B3 N leaves |N| < 2^62"));
            }
            Ok(GradInt { n: v::word_i(n), e_g })
        };
        let g = leg(false)?;
        let g_scat = if tied { Some(leg(true)?) } else { None };
        Ok(B3ParamIn { w: st.w[i], m: st.m[i], v: st.v[i], g, g_scat, dmask: true })
    }

    /// The real rows, their FP32 gradient words and the A10 clip word on the
    /// GPU, checked against the CPU tree and tail, at AdamW step `t`. Returns
    /// the witness, its public line and its secret-derived debug line.
    fn real_witness(pb: &Pub, t: u32, st: &StateIn<'_>, gr: &Grads) -> Res<(Wit, String, String)> {
        if t != pb.step_t {
            return Err(format!("witness at AdamW step {t}, statement at step {}", pb.step_t));
        }
        let [lr_, wd, b1, b2, eps] = v::RECIPE_BITS;
        let hyper = r::adam_hyper(t, lr_, wd, b1, b2, eps).map_err(|e| format!("hyper: {e:?}"))?;
        if TvOptLeanHyper::from_device_words(&hyper.words())?.words() != pb.hyper {
            return Err(format!("witness hyper words differ from the statement at step {t}"));
        }
        let floors = gr.floors.copy();
        let t = Instant::now();
        let mut rows: Vec<Wiped<B3ParamIn>> = (0..N_CHUNKS).map(|k| Wiped(vec![B3ParamIn::ZERO; chunk_geo(k).rows()])).collect();
        if rows.iter().map(|r| r.len()).sum::<usize>() != TOTAL_ROWS {
            return Err("the 19 chunks do not cover the flat rows".into());
        }
        let mut at = 0usize;
        for (k, r) in rows.iter_mut().enumerate() {
            let n = r.len();
            if flat_row(at) != (k, 0) || flat_row(at + n - 1) != (k, n - 1) {
                return Err(format!("chunk {k}: the flat row order differs from the chunk rows"));
            }
            par_fill(&mut r[..], |x| real_row(pb, gr, k, x, st))?;
            at += n;
        }
        let rows_ms = ms(t);
        let t = Instant::now();
        let mut flat = Wiped(vec![0u32; LLAMA_NANO_8M_PARAMS]);
        par_fill(&mut flat[..], |i| {
            let (k, x) = flat_row(i);
            g_word(&rows[k][x]).map_err(|e| format!("chunk {k} row {x}: {e}"))
        })?;
        let mut g_flat = DevSlice::<u32>::alloc(flat.len(), true)?;
        g_flat.upload_prefix(&flat)?;
        let a10 = a10_clip(&g_flat, flat.len(), &AdamRecipe::NANO, StepTamper::None)?;
        if a10.report.refused != 0 {
            return Err(format!("A10 refused {} records", a10.report.refused));
        }
        let c_word = read_u32(a10.clip.as_ptr())?;
        if read_u32(a10.verified.as_ptr())? != c_word {
            return Err("A10 prover and verifier clip words differ".into());
        }
        let nu = r::sq_tree_sum(&flat, r::NORM_TREE_LOG).map_err(|e| format!("CPU norm tree: {e:?}"))?;
        let ct = r::clip_tail(nu, AdamRecipe::NANO.max_norm, AdamRecipe::NANO.clip_eps)
            .map_err(|e| format!("CPU clip tail: {e:?}"))?;
        if ct.c != c_word {
            return Err("the GPU clip word differs from the CPU norm tree and tail".into());
        }
        // either branch is off the A10 rule; which one stays secret (D19)
        let c_word = if forge() == Forge::Clip { if c_word == r::ONE { 0x3F00_0000 } else { r::ONE } } else { c_word };
        if capture::enabled() {
            capture::u32s("optimizer.gradient", &[flat.len()], &flat)?;
            capture::u32s("optimizer.norm_squared", &[1], &[nu])?;
            capture::u32s("optimizer.clip", &[1], &[c_word])?;
            capture::i32s("optimizer.floor_blocks", &[v::N_FLOOR_BLK, v::FL_BLK as usize], &floors.vals)?;
        }
        drop(flat);
        let a10_ms = ms(t);
        let stp = StepIn { hyper, c: c_word, s_t: 0 };
        let eg_words = rows.iter().flat_map(|r| r.iter()).filter(|p| p.dmask).map(|p| 1 + usize::from(p.g_scat.is_some())).sum::<usize>();
        let line = format!("rows_ms={rows_ms:.0} a10_ms={a10_ms:.0} b3_eg_parity_words={eg_words}");
        let dline = if dbg_on() {
            let mut legs = [0usize; 4];
            for p in rows.iter().flat_map(|r| r.iter()).filter(|p| p.dmask) {
                for g in std::iter::once(p.g).chain(p.g_scat) {
                    let n = n_of(g.n).unsigned_abs();
                    legs[0] += usize::from(n == 0);
                    legs[1] += usize::from(n >= 1 << 55);
                    legs[2] += 1;
                    legs[3] = legs[3].max(64 - n.leading_zeros() as usize);
                }
            }
            format!(
                "legs[N=0,>=2^55,all]=[{}, {}, {}] max_n_bits={} c_word={c_word:#010x}",
                legs[0], legs[1], legs[2], legs[3]
            )
        } else {
            String::new()
        };
        let a17t = a17_tiles(&rows);
        a17a::verify_a17_otail(&a17_slot_keys(&a17t), &pb.pst.scales, &pb.ot.tile_map)
            .map_err(|e| format!("the 0xB8 PubST scales break the A17 rule of the master: {e}"))?;
        let wit = Wit { rows, st: stp, c_word, nu, a10_records: a10.report.records, g_flat, floors, a17t };
        Ok((wit, line, dline))
    }

    /// Rows per chunk of the sampled CPU twin, beside its edge and gain rows.
    const TWIN_PER_CHUNK: usize = 4096;

    /// The flat rows of the CPU twin: all, or per chunk its edges and a fixed
    /// LCG sample, then every gain row.
    fn twin_rows(all: bool) -> Vec<usize> {
        if all {
            return (0..TOTAL_ROWS).collect();
        }
        let mut s = std::collections::BTreeSet::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for k in 0..N_CHUNKS {
            let g = chunk_geo(k);
            let (off, rows) = (g.flat_off as usize, g.rows());
            for e in [0, 1, g.n_train().saturating_sub(1), g.n_train(), g.n_real.saturating_sub(1), g.n_real, rows - 1] {
                if e < rows {
                    s.insert(off + e);
                }
            }
            for _ in 0..TWIN_PER_CHUNK {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                s.insert(off + (x >> 33) as usize % rows);
            }
        }
        let g = chunk_geo(GAIN_CHUNK);
        s.extend(g.flat_off as usize + g.n_train()..g.flat_off as usize + g.n_real);
        s.into_iter().collect()
    }

    /// The CPU twin of the device pack on `idx` (flat rows): (w', m', v').
    fn cpu_next(pb: &Pub, rows: &[Wiped<B3ParamIn>], stp: StepIn, idx: &[usize]) -> Res<Wiped<(u32, u32, u32)>> {
        let fails = std::sync::Mutex::new(std::collections::BTreeMap::<String, u64>::new());
        let bad = AtomicU64::new(0);
        let mut out = Wiped(vec![(0u32, 0u32, 0u32); idx.len()]);
        par_fill(&mut out[..], |j| {
            let (k, x) = flat_row(idx[j]);
            let p = &rows[k][x];
            let stx = StepIn { s_t: tile_st(pb, k, x >> chunk_geo(k).tile_shift), ..stp };
            let why = match pack_rec(p, (0, 0), &stx) {
                Ok(rec) => {
                    let a = &rec.atoms;
                    let w32 = |x: u64| u32::try_from(x).ok();
                    if (a.w, a.m, a.v) != (u64::from(p.w), u64::from(p.m), u64::from(p.v)) {
                        "state atoms are not the FP32 words".to_string()
                    } else if let (Some(w), Some(m), Some(vv)) = (w32(a.w_next), w32(a.m_next), w32(a.v_next)) {
                        return Ok((w, m, vv));
                    } else {
                        "a next-state atom above 2^32".to_string()
                    }
                }
                Err(e) => format!("chunk {} {e:?}", if k < v::N_EMB_CHUNKS { "emb" } else if k == GAIN_CHUNK { "c18" } else { "dense" }),
            };
            bad.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut f) = fails.lock() {
                *f.entry(why.chars().take(90).collect()).or_default() += 1;
            }
            Ok((0, 0, 0))
        })?;
        let bad = bad.into_inner();
        if bad != 0 {
            let f = fails.lock().map(|f| format!("{:?}", f.iter().take(8).collect::<Vec<_>>())).unwrap_or_default();
            return Err(format!("{bad} of {} twin rows do not pack on the CPU: {f}", idx.len()));
        }
        Ok(out)
    }

    /// The optimizer step of 1 training step: statement at the forward's
    /// PubST, real witness, device checks, the proof, its in-process verify,
    /// then the next state from the committed `OR14_out` cells, against the
    /// CPU twin on the twin rows.
    struct Opt19Run<'s> {
        pr: Proved,
        c_out: GpuCommitment<'s>,
        next: [Wiped<u32>; 3],
        olin_resid: u64,
        line: String,
        dline: String,
    }

    #[allow(clippy::too_many_arguments)]
    fn opt19_step<'s>(
        step_t: u32,
        scales: &[i32; f8::N_SCALES],
        st: &StateIn<'_>,
        gr: &Grads,
        wg: &B3Wgrads,
        pin_in: Option<[u8; 32]>,
        seed_end: &'s GpuSeed,
        prev: Option<&mut GpuCommitment<'_>>,
        mr: &mut GpuCommitment<'_>,
        br: &GpuCommitment<'_>,
        twin_all: bool,
        bind_floor_br14: bool,
    ) -> Res<Opt19Run<'s>> {
        let t = Instant::now();
        let flags = if bind_floor_br14 { v::FLOOR_BR14_FLAGS } else { v::COND_FLAGS };
        v::check_params()?;
        let rec = AdamRecipe::NANO;
        if rec.lr != LR_BITS || [rec.lr, rec.wd, rec.beta1, rec.beta2, rec.eps] != v::RECIPE_BITS {
            return Err("AdamRecipe::NANO differs from the verifier's recipe words (lr 6e-4)".into());
        }
        if (rgg::RG_R0, rgg::RG_TOFF, rgg::RG_NTAB) != (v::RG_R0, v::RG_TOFF, v::RG_NTAB) {
            return Err("device table constants differ from the verifier's".into());
        }
        let [lr_, wd, b1, b2, eps] = v::RECIPE_BITS;
        let ah = r::adam_hyper(step_t, lr_, wd, b1, b2, eps).map_err(|e| format!("hyper: {e:?}"))?;
        let hyper = TvOptLeanHyper::from_device_words(&ah.words())?;
        if hyper.words() != v::recipe_hyper(step_t)? {
            return Err(format!("device hyper words differ from the verifier's recipe at step {step_t}"));
        }
        let pb = v::build_pub(step_t, hyper.words(), scales)?;
        let eg_words = check_specs(&pb)?;
        let host = |kd: &Kind| Kc2HostStatement::from_opt_lean_csr(&kd.circ.csr(), &kd.st);
        let hosts = [host(&pb.kinds[0])?, host(&pb.kinds[1])?, host(&pb.kinds[2])?];
        let desc = |kd: &Kind| RgDesc::compile_form(&v::fold_lookups(kd)?, kd.form);
        let descs = [desc(&pb.kinds[0])?, desc(&pb.kinds[1])?, desc(&pb.kinds[2])?];
        let host_ot = Kc2HostStatement::from_opt_lean_csr(&pb.ot.csr()?, &pb.ot.st)?;
        let odesc = RgDesc::compile(&pb.ot.checks.lookups, false)?;
        for &(b, base) in &pb.tab.blocks {
            let (dbase, cnt) = rg_layout(RG_KIND_RANGE, b as u32)?;
            if (dbase, cnt) != (base, 1u64 << b) {
                return Err(format!("table block {b}: device ({dbase}, {cnt}), verifier map ({base}, {})", 1u64 << b));
            }
        }
        let geo_of = |kind: usize| (0..N_CHUNKS).map(chunk_geo).find(|g| g.kind == kind).ok_or("chunk kind");
        let (g0, g18, ge) = (geo_of(0)?, geo_of(1)?, geo_of(2)?);
        let geoms = [
            OptLeanB3Geom::dense(v::form_of(0), g0.rows(), g0.tile_shift)?,
            OptLeanB3Geom::dense(v::form_of(1), g18.rows(), g18.tile_shift)?,
            OptLeanB3Geom::dense(v::form_of(2), ge.rows(), ge.tile_shift)?,
        ];
        for (kd, g) in pb.kinds.iter().zip(&geoms) {
            let a17_ok = kd.nf == kd.form.n_atoms() + a17a::A17_ATOMS;
            if g.ncells() != kd.form.n_cells() || g.nbridge() != kd.form.n_bridge() || g.nlooks() + a17a::A17_LEAVES != kd.nlook || !a17_ok {
                return Err(format!("kind {}: device geometry differs from the circuit", kd.id));
            }
        }
        let stmt_ms = ms(t);

        let t = Instant::now();
        let (wit, wline, dline) = real_witness(&pb, step_t, st, gr)?;
        let scal = (0..N_CHUNKS).map(|k| chunk_scalars(&pb, &wit, k)).collect::<Res<Vec<_>>>()?;
        let mut st_all = Wiped(vec![0u64; v::OT_N]);
        for (k, sc) in scal.iter().enumerate() {
            for i in 0..1usize << chunk_geo(k).top_bits {
                st_all[v::ST_SLICE as usize * k + i] = sc[v::ST_SLICE as usize + i];
            }
        }
        let wit_ms = ms(t);

        let t = Instant::now();
        let mut di = DevIns::upload(&pb, &wit)?;
        let mut bf = Bufs::alloc(&geoms)?;
        let br14_cells = write_br14_wgrads(&mut bf.br14, wg)?;
        if !wg.has_scatter() || br14_cells != b3v::BR14_B3_CELLS {
            return Err(format!("BR14 B3 region: {br14_cells} cells written, owed {}", b3v::BR14_B3_CELLS));
        }
        if bind_floor_br14 {
            use zkml_reduction::tv::b3_gradient_bridge::{FLOOR_BLOCK_CELLS, FLOOR_BLOCKS, FLOOR_BR14_BASE};
            let floor_cells = FLOOR_BLOCKS * FLOOR_BLOCK_CELLS as usize;
            if di.floors.len() != floor_cells {
                return Err("optimizer floor words differ from the BR14 floor layout".into());
            }
            // This buffer supplies the local evaluation twin. The proof opens
            // the retained 0xB9 BR14 commitment passed in as `br`.
            d2d(&mut bf.br14, FLOOR_BR14_BASE as usize, &di.floors, 0, floor_cells)?;
        }
        let twin = olin_twin(&mut bf.ol)?;
        let a17ot = a17_otail_twin(&pb, &wit, &st_all)?;
        let mut cx =
            Ctx { pb, hosts, descs, host_ot, odesc, hyper, geoms, scal, top: Wiped::default(), rootc: Wiped::default(), a17ot };
        let (heaps, dc) = device_check(&cx, &wit, &di)?;
        let mut roots = Wiped(Vec::with_capacity(N_CHUNKS));
        roots.extend((0..N_CHUNKS).map(|k| heaps[k][1]));
        drop(heaps);
        let nu = top_nu(&roots)?;
        let ct = r::clip_tail(nu, rec.max_norm, rec.clip_eps).map_err(|e| format!("clip tail: {e:?}"))?;
        if nu != wit.nu {
            return Err("the 19 device heap roots do not reduce to the CPU tree's sum and clip word".into());
        }
        if ct.c != wit.c_word {
            forge_pass("A10 clip word", &[Forge::Clip], Err("the 19 device heap roots do not reduce to the CPU tree's clip word".into()))?;
        }
        let (top, top_checks) = top_witness(&cx.pb, &wit.st.hyper, &roots)?;
        let mut rootc = Wiped(vec![0u64; v::ROOT_SPAN as usize]);
        for (k, &w) in roots.iter().enumerate() {
            rootc[4 * k..4 * k + 3].copy_from_slice(&v::efh(w));
        }
        cx.top = top;
        cx.rootc = rootc;
        let (mut ot_checks, mut ot_bad) = (0usize, 0usize);
        for x in 0..v::OT_N {
            let vals = ot_row(&cx, &st_all, &[], x)?;
            match cx.pb.ot.check_row(x, &vals) {
                Ok(n) => ot_checks += n,
                Err(e) => {
                    ot_bad += 1;
                    if ot_bad == 1 {
                        forge_pass("O_tail check rows", &[Forge::Clip], Err(e))?;
                    }
                }
            }
        }
        if ot_bad > 1 {
            eprintln!("TV_F8_FORGE otail_rows_refused={ot_bad}");
        }
        let a17_words = a17_parity(&cx, &wit, &di, &mut bf, &st_all)?;
        let dev_ms = ms(t);

        sync()?;
        let vs = VramSampler::start();
        let restored = prev.is_some();
        let (pr, c_out) = prove(&cx, &wit, &mut di, &mut bf, &vs, seed_end, prev, mr, br, flags)?;
        let t = Instant::now();
        let pin = pin_in.unwrap_or(pr.or_in);
        let vo = match v::verify(&pr.bytes, &pin, step_t) {
            Ok(vo) => Some(vo),
            Err(e) => {
                forge_pass("optimizer self-verify", &ALL_FORGES, Err(format!("optimizer self-verify REFUSED at {}: {}", e.site, e.why)))?;
                None
            }
        };
        let vo_ms = ms(t);
        if let Some(vo) = &vo {
            let same = vo.digest == pr.digest && vo.or14_out == pr.or_out && vo.mr14 == pr.mr && pr.mr == mr.root() && pr.or_in == pin;
            if !same || vo.step_t != step_t {
                return Err("optimizer: prover and verifier chains, roots or AdamW steps differ".into());
            }
            let expected_floor_blocks = if bind_floor_br14 { v::N_FLOOR_BLK } else { 0 };
            if vo.floor_br14_blocks != expected_floor_blocks {
                return Err("optimizer: verifier floor bridge coverage differs from the proof version".into());
            }
        }

        // the next state from the committed OR14_out cells; OR14_in against the input
        let t = Instant::now();
        let base = [f8::OR14_W as usize, f8::OR14_M as usize, f8::OR14_V as usize];
        let span = base.iter().max().copied().unwrap_or(0) + TOTAL_ROWS;
        let mut cells = Wiped(vec![0u64; span]);
        bf.or_out.download_secret_for_gate_test(&mut cells)?;
        let mut next = [Wiped(vec![0u32; TOTAL_ROWS]), Wiped(vec![0u32; TOTAL_ROWS]), Wiped(vec![0u32; TOTAL_ROWS])];
        for j in 0..3 {
            for i in 0..TOTAL_ROWS {
                next[j][i] = u32::try_from(cells[base[j] + i]).map_err(|_| format!("OR14_out cell {j}/{i} above 2^32"))?;
            }
        }
        bf.or_in.download_secret_for_gate_test(&mut cells)?;
        let ins = [st.w, st.m, st.v];
        let mut in_bad = 0usize;
        for j in 0..3 {
            in_bad += (0..TOTAL_ROWS).filter(|&i| cells[base[j] + i] != ins[j].get(i).map_or(0, |&x| u64::from(x))).count();
        }
        drop(cells);
        let parity_ms = ms(t);
        let t = Instant::now();
        let idx = twin_rows(twin_all);
        let tw_next = cpu_next(&cx.pb, &wit.rows, wit.st, &idx)?;
        let out_bad = idx.iter().zip(tw_next.iter()).filter(|&(&i, &tw)| (next[0][i], next[1][i], next[2][i]) != tw).count();
        drop(tw_next);
        let twin_ms = ms(t);
        if out_bad + in_bad != 0 {
            return Err(format!(
                "OR14 cells: {out_bad} of {} twin rows of OR14_out differ from the CPU pack, {in_bad} OR14_in cells from the input",
                idx.len()
            ));
        }

        sync()?;
        let mut olin_resid = 0u64;
        for b in [&bf.ol.part, &bf.ol.out] {
            let mut w = Wiped(vec![0u64; b.len()]);
            b.download_secret_for_gate_test(&mut w)?;
            olin_resid += w.iter().filter(|&&x| x != 0).count() as u64;
        }
        let line = format!(
            "opt19_stmt_ms={stmt_ms:.0} eg_layout_words={eg_words} opt19_witness_ms={wit_ms:.0} ({wline}) \
             opt19_devcheck_ms={dev_ms:.0} device_check={}/{N_CHUNKS} cpu_sample_rows={} cpu_checks={} parity_words={} \
             a10_records={} a10_top_checks={top_checks} otail_checks={ot_checks} a17_parity_words={a17_words} \
             a17_checks=(sel, gap per row, 19 sel sums, amax tie, 57-tensor sum) olin_twin={twin} \
             OPT19_PROVE_S={:.3} OPT19_PEAK_VRAM_MIB={:.0} opt19_pass1_peak_mib={:.0} opt19_post_used_mib={:.0} \
             opt19_bytes={} claims={} terms={} \
             self_checks={} opt19_selfverify_ms={vo_ms:.1} or14_in={} ({}) or14_out={} mr14_opt19={} \
             or14_in_cells_eq_input={}/{} next_state=OR14_out_cells ({parity_ms:.0} ms) \
             cpu_twin_rows={}/{TOTAL_ROWS} ({}) cpu_twin_eq={}/{} cpu_twin_ms={twin_ms:.0}",
            dc[0],
            dc[1],
            dc[2],
            dc[3],
            wit.a10_records,
            pr.ph.total / 1e3,
            pr.peak as f64 / MIB,
            pr.pass1_peak as f64 / MIB,
            pr.post_used as f64 / MIB,
            pr.bytes.len(),
            pr.claims,
            pr.terms,
            pr.self_checks,
            v::hex(&pr.or_in),
            if restored && step_t > 1 { "restored OR14_out of the previous step" }
            else if restored { "registered start" }
            else { "committed start" },
            v::hex(&pr.or_out),
            v::hex(&pr.mr),
            3 * TOTAL_ROWS - in_bad,
            3 * TOTAL_ROWS,
            idx.len(),
            if twin_all { "all rows" } else { "edges, gains, LCG sample" },
            idx.len() - out_bad,
            idx.len(),
        );
        drop(vs);
        drop(bf);
        drop(di);
        drop(wit);
        drop(cx);
        drain_dcache();
        Ok(Opt19Run { pr, c_out, next, olin_resid, line, dline })
    }

    // ---- The 0xB8 step proof (child processes)

    /// Which `.tvf8` archives stay after their out-of-process verify.
    enum Keep {
        All,
        Steps(std::collections::BTreeSet<u32>),
    }

    impl Keep {
        fn keeps(&self, t: u32) -> bool {
            match self {
                Keep::All => true,
                Keep::Steps(s) => s.contains(&t),
            }
        }

        fn label(&self) -> String {
            match self {
                Keep::All => "all".into(),
                Keep::Steps(s) => s.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
            }
        }
    }

    struct Cli {
        out: PathBuf,
        template: PathBuf,
        manifest: PathBuf,
        data: PathBuf,
        /// The CPU twin on all rows, not the edges, gains and sample.
        twin_all: bool,
        debug_metrics: bool,
        /// 0xB9 with B3 off, then opt19 on its handles; no statement or archive.
        join_probe: bool,
        steps: u32,
        verify_bin: Option<PathBuf>,
        keep: Keep,
        forge: Forge,
        register_start: bool,
        capture_dir: Option<PathBuf>,
    }

    const VALUE_FLAGS: [&str; 9] =
        ["--out", "--template", "--manifest", "--data", "--steps", "--verify-bin", "--keep-steps", "--forge", "--capture-nano-m1"];
    const BARE_FLAGS: [&str; 4] = ["--cpu-twin-all", "--debug-metrics", "--debug-join-no-b3", "--register-start"];

    /// Strict flags: each at most once, none unknown.
    fn parse_cli(args: &[String]) -> Res<Cli> {
        let mut vals = std::collections::HashMap::<&str, &str>::new();
        let mut bare = std::collections::HashSet::<&str>::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let a = a.as_str();
            if let Some(&k) = VALUE_FLAGS.iter().find(|&&k| k == a) {
                let x = it.next().ok_or_else(|| format!("{k} needs a value"))?;
                if vals.insert(k, x.as_str()).is_some() {
                    return Err(format!("{k} given twice"));
                }
            } else if let Some(&k) = BARE_FLAGS.iter().find(|&&k| k == a) {
                if !bare.insert(k) {
                    return Err(format!("{k} given twice"));
                }
            } else {
                return Err(format!("unknown argument `{a}`"));
            }
        }
        let path = |k: &str| vals.get(k).map(|x| PathBuf::from(*x)).ok_or_else(|| format!("missing {k}"));
        let max = sw::MAX_EPOCH_STEPS as u32;
        let steps = match vals.get("--steps") {
            None => 2,
            Some(x) => x.parse::<u32>().ok().filter(|n| (1..=max).contains(n)).ok_or_else(|| format!("--steps {x}: owed 1 to {max}"))?,
        };
        let keep = match vals.get("--keep-steps").copied() {
            None | Some("all") => Keep::All,
            Some(x) => {
                let mut set = std::collections::BTreeSet::new();
                for p in x.split(',') {
                    let t: u32 = p.trim().parse().map_err(|_| format!("--keep-steps: `{p}` is not a step"))?;
                    if t == 0 || t > steps {
                        return Err(format!("--keep-steps: step {t} lies outside 1 to {steps}"));
                    }
                    set.insert(t);
                }
                Keep::Steps(set)
            }
        };
        if bare.contains("--debug-join-no-b3") {
            return Err("--debug-join-no-b3: the B3 backward is the only gradient source (BR14 tie), so B3 stays on".into());
        }
        let forge = match vals.get("--forge") {
            None => Forge::None,
            Some(x) => {
                let f = FORGES.iter().find(|f| f.0 == *x).map(|f| f.1).ok_or_else(|| {
                    format!("--forge {x}: owed one of {}", FORGES.map(|f| f.0).join(", "))
                })?;
                if steps != 1 || !vals.contains_key("--verify-bin") || bare.contains("--debug-join-no-b3") {
                    return Err("--forge needs --steps 1 and --verify-bin, without --debug-join-no-b3".into());
                }
                f
            }
        };
        let register_start = bare.contains("--register-start");
        if register_start && (!matches!(keep, Keep::All) || forge != Forge::None) {
            return Err("--register-start requires complete archive retention and an ordinary run".into());
        }
        let capture_dir = path("--capture-nano-m1").ok();
        if capture_dir.is_some() && (steps != 1 || !register_start || !vals.contains_key("--verify-bin")) {
            return Err("--capture-nano-m1 requires --steps 1, --register-start and --verify-bin".into());
        }
        Ok(Cli {
            out: path("--out")?,
            template: path("--template")?,
            manifest: path("--manifest")?,
            data: path("--data")?,
            twin_all: bare.contains("--cpu-twin-all") || capture_dir.is_some(),
            debug_metrics: bare.contains("--debug-metrics"),
            join_probe: bare.contains("--debug-join-no-b3"),
            steps,
            verify_bin: vals.get("--verify-bin").map(|x| PathBuf::from(*x)),
            keep,
            forge,
            register_start,
            capture_dir,
        })
    }

    /// What the out-of-process `--b8-facts` verification of the `0xB8` proof fixed.
    struct Facts {
        batch: [u8; 32],
        mr14: [u8; 32],
        br14: [u8; 32],
        fwd: [u8; 32],
        bwd: [u8; 32],
        w_unemb_frac: u32,
        stmt_byte: u8,
        design: u8,
        scales: [i32; f8::N_SCALES],
        verify_ms: f64,
        wall_ms: f64,
    }

    fn field<'a>(line: &'a str, key: &str) -> Res<&'a str> {
        line.split_whitespace().find_map(|w| w.strip_prefix(key)).ok_or_else(|| format!("no {key} in the facts line"))
    }

    fn parse_facts(text: &str, wall_ms: f64) -> Res<Facts> {
        let line = text.lines().find(|l| l.starts_with("TV_F8_B8_FACTS ")).ok_or_else(|| {
            let why = text.lines().find(|l| l.contains("REFUSED")).unwrap_or("no facts line");
            format!("0xB8 verification: {why}")
        })?;
        let h = |k: &str| -> Res<[u8; 32]> { sw::hex32(field(line, k)?).ok_or_else(|| format!("{k} is not 32 hex bytes")) };
        let sc: Vec<i32> = field(line, "scales=")?.split(',').map(|x| x.parse::<i32>().map_err(|e| e.to_string())).collect::<Res<_>>()?;
        let scales: [i32; f8::N_SCALES] = sc.try_into().map_err(|_| "facts: not 57 scales".to_string())?;
        let byte = |k: &str| -> Res<u8> { u8::from_str_radix(field(line, k)?.trim_start_matches("0x"), 16).map_err(|e| e.to_string()) };
        let (stmt_byte, design) = (byte("stmt_byte=")?, byte("design=")?);
        let verify_ms = text
            .lines()
            .find_map(|l| l.strip_prefix("TV_F8_B8_FACTS_MS verify_ms="))
            .and_then(|x| x.trim().parse().ok())
            .unwrap_or(f64::NAN);
        Ok(Facts {
            batch: h("batch=")?,
            mr14: h("mr14=")?,
            br14: h("br14=")?,
            fwd: h("fwd=")?,
            bwd: h("bwd=")?,
            w_unemb_frac: field(line, "w_unemb_frac=")?.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            stmt_byte,
            design,
            scales,
            verify_ms,
            wall_ms,
        })
    }

    /// The in-process `0xB9` proof of 1 step: its 4 public parts, the live
    /// MR14 (rows dropped) and BR14 handles under `seed_end`, and its facts.
    struct B9<'s> {
        expect: Vec<u8>,
        main: Vec<u8>,
        head: Vec<u8>,
        layers: Vec<u8>,
        wgrads: Option<zkml_reduction::tv::b3_wgrad_wire::B3WgradPayload>,
        gradient_bridge: Option<zkml_reduction::tv::b3_gradient_bridge::GradientBridgePayload>,
        mr14: GpuCommitment<'s>,
        br14: GpuCommitment<'s>,
        prove_ms: f64,
        peak_mib: f64,
        /// The B3 gradients of the step: the device wgrads and scatter leg
        /// (the BR14 B3 region) and their host twin; `None` on the join probe.
        grads: Option<(B3Wgrads, B3HostGrads)>,
        /// `None` only on the join probe, which never writes a statement.
        facts: Option<Facts>,
    }

    /// Residency and witness knobs the `0xB8` CLI child had; cost only.
    const B9_ENV: [(&str, &str); 14] = [
        ("ZKML_GPU_RESIDENT", "1"),
        ("ZKML_LAZY_MIRROR", "1"),
        ("ZKML_GPU_MIN_SCALARS", "1"),
        ("ZKML_DEVPOOL", "1"),
        ("ZKML_DEVPOOL_ARENA", "1"),
        ("ZKML_P2GPU", "1"),
        ("ZKML_REQDEV", "1"),
        ("ZKML_B1_DEV", "1"),
        ("ZKML_P2C_DEV", "1"),
        ("ZKML_1TO1_A8_WEXP_CF", "1"),
        ("ZKML_FWD_HEDGE_CF", "1"),
        ("ZKML_WF_ACC_PRIV", "1"),
        ("ZKML_SELFCHECK", "oop"),
        ("ZKML_WIT_DEV", "2"),
    ];

    /// Set [`B9_ENV`] before any thread or proof reads it.
    fn set_b9_env() {
        for (k, val) in B9_ENV {
            // SAFETY: called once in `run` before any thread starts.
            unsafe { std::env::set_var(k, val) };
        }
    }

    /// Keys whose values a non-debug child failure line may show.
    const SAFE_KEYS: [&str; 10] = ["site", "class", "name", "step", "t", "design", "stage", "chunk", "layer", "oracle"];
    /// Prefixes of the child lines a non-debug failure keeps.
    const SAFE_LINES: [&str; 4] = ["REFUSED", "TV_OPT19 REFUSED", "FAIL CLOSED", "C2P_OOM"];
    const SAFE_MAX_LINES: usize = 4;
    const SAFE_MAX_CHARS: usize = 240;

    /// Each run of hex digits that holds a decimal digit (a `0x` prefix
    /// included) as `<N>`.
    fn redact_runs(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = String::with_capacity(s.len());
        let mut i = 0;
        while i < b.len() {
            if !b[i].is_ascii_hexdigit() {
                let ch = s[i..].chars().next().unwrap_or('?');
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            let mut j = i;
            if b[i] == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X')) && b.get(i + 2).is_some_and(u8::is_ascii_hexdigit) {
                j += 2;
            }
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            if b[i..j].iter().any(u8::is_ascii_digit) {
                out.push_str("<N>");
            } else {
                out.push_str(&s[i..j]);
            }
            i = j;
        }
        out
    }

    /// `key=value` tokens: the value of a key off [`SAFE_KEYS`] (quoted,
    /// bracketed or bare) as `<redacted>`; the other text kept.
    fn redact_kv(line: &str) -> String {
        let b = line.as_bytes();
        let is_key = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c == b'-';
        let mut out = String::with_capacity(line.len());
        let (mut i, mut from) = (0usize, 0usize);
        while i < b.len() {
            let starts = is_key(b[i]) && (i == 0 || b[i - 1].is_ascii_whitespace() || b[i - 1] == b'(');
            if !starts {
                i += 1;
                continue;
            }
            let mut k = i;
            while k < b.len() && is_key(b[k]) {
                k += 1;
            }
            if k >= b.len() || b[k] != b'=' {
                i = k.max(i + 1);
                continue;
            }
            let mut e = k + 1;
            if b.get(e) == Some(&b'"') {
                e += 1;
                while e < b.len() && b[e] != b'"' {
                    e += if b[e] == b'\\' { 2 } else { 1 };
                }
                e = (e + 1).min(b.len());
            } else if matches!(b.get(e), Some(b'[' | b'{' | b'(')) {
                let mut depth = 0usize;
                while e < b.len() {
                    depth = match b[e] {
                        b'[' | b'{' | b'(' => depth + 1,
                        b']' | b'}' | b')' => depth.saturating_sub(1),
                        _ => depth,
                    };
                    e += 1;
                    if depth == 0 {
                        break;
                    }
                }
            } else {
                while e < b.len() && !b[e].is_ascii_whitespace() && b[e] != b')' {
                    e += 1;
                }
            }
            out.push_str(&line[from..=k]);
            if SAFE_KEYS.contains(&&line[i..k]) {
                out.push_str(&line[k + 1..e]);
            } else {
                out.push_str("<redacted>");
            }
            (i, from) = (e, e);
        }
        out.push_str(&line[from..]);
        out
    }

    fn clip_chars(s: &str, n: usize) -> String {
        if s.chars().count() <= n {
            s.to_string()
        } else {
            s.chars().take(n).collect::<String>() + "..."
        }
    }

    /// The public part of a failed child's output: its refusal lines with
    /// non-allow-listed key values redacted, and a panic's location with its
    /// message's numbers redacted. No weight, activation or token survives.
    fn safe_child_failure(text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let mut keep: Vec<String> = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            if keep.len() == SAFE_MAX_LINES {
                break;
            }
            let t = l.trim_start();
            if SAFE_LINES.iter().any(|p| t.starts_with(p) || t.contains(&format!(" {p}"))) {
                keep.push(clip_chars(&redact_kv(t), SAFE_MAX_CHARS));
                continue;
            }
            let Some((_, rest)) = t.split_once("panicked at ") else { continue };
            let (loc, msg) = match rest.strip_suffix(':') {
                Some(loc) => (loc, lines.get(i + 1).copied().unwrap_or("")),
                None => match rest.rsplit_once(", ") {
                    Some((m, loc)) => (loc, m.trim_matches('\'')),
                    None => (rest, ""),
                },
            };
            let mut parts = loc.rsplitn(3, ':');
            let (col, line_no, file) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
            let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
            let safe_file = !file.is_empty() && file.bytes().all(|c| c.is_ascii_graphic() && c != b'=' && c != b'"');
            let at = if safe_file && digits(line_no) && digits(col) { format!("{file}:{line_no}:{col}") } else { "<unparsed>".into() };
            let msg = clip_chars(&redact_runs(&redact_kv(msg.trim())), SAFE_MAX_CHARS);
            keep.push(format!("panic_loc={at} panic_msg={msg:?}"));
        }
        if keep.is_empty() {
            return format!("no REFUSED, FAIL CLOSED, C2P_OOM or panic line in {} lines (shown with --debug-metrics)", lines.len());
        }
        format!("{keep:?}")
    }

    /// Public proof parts on stdin: `u64` LE length, then the bytes.
    fn frame_parts(parts: &[&[u8]]) -> Vec<u8> {
        let mut b = Vec::with_capacity(parts.iter().map(|p| p.len() + 8).sum());
        for p in parts {
            b.extend_from_slice(&(p.len() as u64).to_le_bytes());
            b.extend_from_slice(p);
        }
        b
    }

    fn unframe_parts(b: &[u8]) -> Option<([Vec<u8>; 4], Option<Vec<u8>>, Option<Vec<u8>>)> {
        let mut at = 0usize;
        let mut out: [Vec<u8>; 4] = Default::default();
        let take_part = |start: &mut usize| {
            let data = (*start).checked_add(8)?;
            let n = usize::try_from(u64::from_le_bytes(b.get(*start..data)?.try_into().ok()?)).ok()?;
            let end = data.checked_add(n)?;
            let part = b.get(data..end)?.to_vec();
            *start = end;
            Some(part)
        };
        for p in &mut out {
            *p = take_part(&mut at)?;
        }
        let wgrads = if at == b.len() { None } else { Some(take_part(&mut at)?) };
        let bridge = if at == b.len() { None } else { Some(take_part(&mut at)?) };
        (at == b.len()).then_some((out, wgrads, bridge))
    }

    /// `--b8-facts -` in a fresh process with a clean environment, the
    /// public parts on its stdin. A failure gives [`safe_child_failure`].
    fn facts_child(parts: &[&[u8]]) -> Res<(String, f64)> {
        let me = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut c = Command::new(me);
        c.env_clear().arg("--b8-facts").arg("-").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        for k in ["PATH", "LD_LIBRARY_PATH", "HOME", "ZKML_EXP_TRACE"] {
            if let Ok(x) = std::env::var(k) {
                c.env(k, x);
            }
        }
        let t0 = Instant::now();
        let mut ch = c.spawn().map_err(|e| format!("spawn the facts child: {e}"))?;
        let framed = frame_parts(parts);
        let fed = ch.stdin.take().ok_or("facts child stdin")?.write_all(&framed);
        let out = ch.wait_with_output().map_err(|e| format!("facts child: {e}"))?;
        let wall = ms(t0);
        let mut text = String::from_utf8_lossy(&out.stdout).to_string();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        if !out.status.success() || fed.is_err() {
            let why = if dbg_on() {
                format!("{DEBUG_TAG} tail {:?}", text.lines().rev().take(6).collect::<Vec<_>>())
            } else {
                safe_child_failure(&text)
            };
            return Err(format!("facts child failed ({}, stdin {:?}): {why}", out.status, fed.err().map(|e| e.kind())));
        }
        Ok((text, wall))
    }

    /// A facts child that refused the PubST scales: fail closed, by name.
    fn pub_st_refusal(t: u32, e: String) -> String {
        if e.contains(f8::NAME_SINGLE_SCALE) {
            format!(
                "step {t}: FAIL CLOSED ({}): the verified 0xB8 forward has per-head wq or wo leaf fracs that differ, so \
                 build_pub_st gives no single PubST scale for that tensor and no proof of this step is written: {e}",
                f8::NAME_SINGLE_SCALE
            )
        } else if e.contains(sw::NAME_PUB_ST) {
            format!("step {t}: FAIL CLOSED ({}): build_pub_st refused the verified 0xB8 forward; no proof of this step is written: {e}", sw::NAME_PUB_ST)
        } else {
            e
        }
    }

    /// The in-process `0xB9` `--training-mode` chain proof of the step model
    /// (B3-H and B3-L on, B3 masters staged) with its proof-end under
    /// `seed_end`, then its verify on the public parts in a fresh process.
    #[allow(clippy::too_many_arguments)]
    fn prove_b9<'s>(
        rn: &Run,
        t: u32,
        codes: &[u8],
        s_t: &[i32],
        s57: &[i32; f8::N_SCALES],
        tokens: &[u32],
        masters: &[u32],
        seed_end: &'s GpuSeed,
    ) -> Res<B9<'s>> {
        let (model, s_unemb) = b8i::build_nano_model(codes, s_t, &rn.specs, tokens, &rn.man)?;
        let b3 = !rn.cli.join_probe;
        if b3 {
            bwd_engine::stage_b3_masters(masters, s57);
        }
        let vs = VramSampler::start();
        let t0 = Instant::now();
        let r = b8i::prove_inproc(
            B8InProcInput {
                model,
                s_unemb,
                a17_s_t: *s57,
                manifest: &rn.man,
                stmt_version: STMT_DEV,
                design_byte: DESIGN_M1_CHAIN_DECLARED,
                r_frac: 6,
                n_g: zkml_proto::stmt_v13::n_g_from_env(),
                head_b3: b3,
                layers_b3: b3,
            },
            seed_end,
        );
        let prove_ms = ms(t0);
        let peak_mib = vs.peak() as f64 / MIB;
        drop(vs);
        let grads = bwd_engine::take_b3_wgrads().zip(bwd_engine::take_b3_host_grads());
        bwd_engine::clear_b3_inputs();
        let mut o = r.map_err(|e| format!("step {t}: in-process 0xB9: {e}"))?;
        if o.scales != *s57 || o.mr14.root() != o.mr14_root || o.br14.root() != o.br14_root {
            return Err(format!("step {t}: the 0xB9 PubST or handles differ from its proof-end record"));
        }
        if (o.mr14.opens(), o.br14.opens()) != (1, 1) {
            return Err(format!("step {t}: the 0xB9 handles were opened {} and {} times, owed 1", o.mr14.opens(), o.br14.opens()));
        }
        o.mr14.drop_rows().map_err(|e| format!("step {t}: drop rows 0xB9 MR14: {e:?}"))?;
        let facts = if b3 {
            let wgrads = o.wgrads.as_ref().ok_or("missing Nano wgrad reductions")?.encode()
                .map_err(|e| format!("encode Nano wgrad reductions: {e}"))?;
            let bridge = o.gradient_bridge.as_ref().ok_or("missing Nano gradient bridge")?.encode()
                .map_err(|e| format!("encode Nano gradient bridge: {e}"))?;
            let (text, wall) = facts_child(&[&o.expect, &o.archive, &o.head, &o.layers, &wgrads, &bridge])
                .map_err(|e| pub_st_refusal(t, e))?;
            let fx = parse_facts(&text, wall).map_err(|e| pub_st_refusal(t, e))?;
            let same = (fx.mr14, fx.br14, fx.scales, fx.w_unemb_frac) == (o.mr14_root, o.br14_root, *s57, o.w_unemb_frac);
            if !same || (fx.stmt_byte, fx.design) != (STMT_DEV, DESIGN_M1_CHAIN_DECLARED) {
                return Err(format!("step {t}: the verified 0xB9 facts differ from the in-process proof"));
            }
            Some(fx)
        } else {
            None
        };
        Ok(B9 {
            expect: o.expect,
            main: o.archive,
            head: o.head,
            layers: o.layers,
            wgrads: o.wgrads,
            gradient_bridge: o.gradient_bridge,
            mr14: o.mr14,
            br14: o.br14,
            prove_ms,
            peak_mib,
            grads,
            facts,
        })
    }

    /// Join probe: the 0xB9 model slots where opt19's MR14 cells differ
    /// (counts, a class and a power-of-2 ratio; never a cell value).
    fn probe_mr14_diff(rn: &Run, codes: &[u8], s_t: &[i32], tokens: &[u32]) {
        let Some(got) = PROBE_MR14.with(|c| c.borrow_mut().take()) else { return };
        let res = (|| -> Res<String> {
            let (m, _) = b8i::build_nano_model(codes, s_t, &rn.specs, tokens, &rn.man)?;
            let lay = zkml_proto::skel::v4::EndLayout::pe_dims_registered_ex(&m.dims, true, true, true)?;
            let slots = zkml_proto::skel::v4::end::model_slot_data(&lay, &m.w_embed, &m.w_unemb, &m.field_weights())?;
            let mut want = HostScrub::<u64>::zeroed(got.len());
            for (at, c) in &slots {
                let at = *at as usize;
                if at + c.len() > want.len() {
                    return Err(format!("slot at {at} past {} cells", want.len()));
                }
                for (i, &x) in c.iter().enumerate() {
                    want[at + i] = canon(x);
                }
            }
            let ratio = |i: usize| -> String {
                let (g, w) = (B::from(got[i]), B::from(want[i]));
                let class = if got[i] == 0 {
                    "opt19_zero"
                } else if want[i] == 0 {
                    "b9_zero"
                } else {
                    "other"
                };
                (-80..=80).find(|&k| g == w * zkml_reduction::wide::pow2::<B>(k)).map_or(class.to_string(), |k| format!("2^{k}"))
            };
            let total = (0..got.len()).filter(|&i| got[i] != want[i]).count();
            let (mut in_slots, mut parts) = (0usize, Vec::new());
            for s in lay.slots.iter().filter(|s| s.oracle == ORACLE_MODEL) {
                let (lo, n) = (s.offset as usize, 1usize << s.log_size);
                let bad: Vec<usize> = (lo..lo + n).filter(|&i| got[i] != want[i]).collect();
                in_slots += bad.len();
                if let Some(&f) = bad.first() {
                    parts.push(format!("{}:{}/{n}@{}({})", s.name, bad.len(), f - lo, ratio(f)));
                }
            }
            let out = (0..got.len()).find(|&i| got[i] != want[i] && !lay.slots.iter().any(|s| {
                s.oracle == ORACLE_MODEL && (s.offset as usize..s.offset as usize + (1usize << s.log_size)).contains(&i)
            }));
            Ok(format!(
                "cells={} differ={total} in_slots={in_slots} outside={} first_outside={out:?} slots_differ={} [{}]",
                got.len(),
                total - in_slots,
                parts.len(),
                parts.join(" ")
            ))
        })();
        println!("TV_F8_DEBUG_MR14_DIFF {} (not a step proof)", res.unwrap_or_else(|e| format!("error={e}")));
    }

    // ---- 1 training step

    struct Run {
        cli: Cli,
        specs: Vec<TensorSpec>,
        offs: Offs,
        tpl: Zkll,
        man: InProcManifest,
        train: Vec<u16>,
        /// The token offset of each step's batch.
        offsets: Vec<usize>,
        /// `H_D`: slot j holds the batch digest of `train[j S : (j + 1) S]`.
        dataset: DatasetTree,
    }

    /// A17 per-tensor scales of the FP32 master and its A11 E4M3 codes (GPU).
    fn a17_a11(rn: &Run, w: &[u32]) -> Res<(Vec<i32>, HostScrub<u8>, usize)> {
        let n = w.len();
        let mut d_master = A17DevBuf::<u32>::alloc(n, true)?;
        d_master.upload_prefix(w)?;
        let mut s_t = vec![0i32; rn.specs.len()];
        let mut verified = 0usize;
        for (ti, sp) in rn.specs.iter().enumerate() {
            if !sp.decay {
                continue;
            }
            let (off, len) = rn.offs.at(&sp.name);
            let mut buf = A17DevBuf::<u32>::alloc(len, true)?;
            buf.upload_prefix(&w[off..off + len])?;
            let sc = compute_a17_scales_dev(&buf, A17TileShape::new(len / A17_TILE, A17_TILE, 1)?)?;
            if !verify_a17_scales_dev(&sc)?.is_ok() {
                return Err(format!("A17 verify refused tensor {}", sp.name));
            }
            verified += 1;
            let e = own(sc.download_e_clamped()?);
            let nz = own(sc.download_nz()?);
            let emax = e.iter().zip(nz.iter()).filter(|(_, z)| **z != 0).map(|(x, _)| *x).max();
            s_t[ti] = emax.map_or(0, |m| (-m).clamp(-9, 126));
        }
        let a11 = recast_master_dev(&d_master, &rn.specs, &A11DevScales::upload(&s_t)?, true)?;
        drop(d_master);
        let mut codes = HostScrub::<u8>::zeroed(n);
        a11.code.download_secret_for_gate_test(&mut codes)?;
        Ok((s_t, codes, verified))
    }

    /// The 57 PubST scales the A17 scales owe (`s_T = frac - 9`, frac = s + 9).
    fn a17_pub_st(rn: &Run, s_t: &[i32]) -> Res<[i32; f8::N_SCALES]> {
        let s = |name: &str| -> Res<u32> {
            let ti = rn.specs.iter().position(|x| x.name == name).ok_or_else(|| format!("no tensor {name}"))?;
            u32::try_from(i64::from(s_t[ti]) + f8::FRAC_BIAS).map_err(|_| format!("scale of {name} below -9"))
        };
        let mut leaves = Vec::with_capacity(L);
        for l in 0..L {
            let q = |k: &str| s(&format!("{k}_{l}"));
            leaves.push(LeafFracs {
                wq: vec![q("wq")?; H],
                wo: vec![q("wo")?; H],
                wk: vec![q("wk")?],
                wv: vec![q("wv")?],
                gate: q("gate")?,
                up: q("up")?,
                down: q("down")?,
            });
        }
        Ok(f8::build_pub_st(&leaves, s("embedding")?).map_err(|r| r.line())?.scales)
    }

    struct StepOut {
        next: [Wiped<u32>; 3],
        codes: HostScrub<u8>,
        stmt: F8StepStatement,
        stmt_bytes: Vec<u8>,
        olin_resid: u64,
        e1: Vec<MftStats>,
        line: String,
        dline: String,
        m: StepMetrics,
    }

    /// The public facts of 1 written archive and its timing.
    struct StepMetrics {
        path: PathBuf,
        seal: [u8; 32],
        sha256: [u8; 32],
        bytes: usize,
        b8_ms: f64,
        opt19_ms: f64,
        peak_mib: f64,
    }

    /// Write through a `.part` file and a rename: no reader sees half a file.
    fn write_atomic(path: &Path, bytes: &[u8]) -> Res<()> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".part");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
    }

    /// The B.3 witness derives its weights from masters. Give both passes
    /// the same control tensor and check the real GPU recast before proving.
    /// The optimizer uses the original step's master weights.
    fn recast_fixture(
        rn: &Run, masters: &[u32], codes: &[u8], scales: &[i32],
    ) -> Res<(HostScrub<u32>, HostScrub<u8>)> {
        let (start, len) = rn.offs.at("wq_0");
        let (i, j) = super::controls::recast_pair(&codes[start..start + len])
            .ok_or("recast control requires adjacent nonzero codes below the tensor maximum")?;
        let mut words = HostScrub::<u32>::zeroed(masters.len());
        words.copy_from_slice(masters);
        words[start + i] = masters[start + j];
        let (other_scales, other, _) = a17_a11(rn, &words)?;
        let at = start + i;
        if other_scales != scales || other.len() != codes.len() || other[at] != codes[start + j]
            || other[..at] != codes[..at] || other[at + 1..] != codes[at + 1..]
        {
            return Err("recast control must change exactly one code with unchanged scales".into());
        }
        Ok((words, other))
    }

    /// The MR14 cells where the forged model and the A11 model differ.
    fn stage_recast_cells(rn: &Run, codes: &[u8], forged: &[u8], s_t: &[i32], tokens: &[u32]) -> Res<()> {
        let build = |c: &[u8]| -> Res<_> {
            let (m, _) = b8i::build_nano_model(c, s_t, &rn.specs, tokens, &rn.man)?;
            let lay = zkml_proto::skel::v4::EndLayout::pe_dims_registered_ex(&m.dims, true, true, true)?;
            Ok(zkml_proto::skel::v4::end::model_slot_data(&lay, &m.w_embed, &m.w_unemb, &m.field_weights())?)
        };
        let (a, b) = (build(codes)?, build(forged)?);
        let diff = || {
            a.iter().zip(b.iter()).flat_map(|((at, x), (_, y))| {
                x.iter().zip(y.iter()).enumerate().filter(|(_, (p, q))| canon(**p) != canon(**q)).map(move |(i, (p, q))| {
                    (*at as usize + i, canon(*p), canon(*q))
                })
            })
        };
        if a.len() != b.len() || a.iter().zip(b.iter()).any(|((p, x), (q, y))| p != q || x.len() != y.len()) {
            return Err("recast: the 2 MR14 slot layouts differ".into());
        }
        let n = diff().count();
        if n == 0 {
            return Err("recast: the forged code moves no MR14 cell".into());
        }
        let mut h = HostScrub::<(usize, u64, u64)>::zeroed(n);
        for (slot, x) in h.iter_mut().zip(diff()) {
            *slot = x;
        }
        RECAST_CELLS.with(|c| *c.borrow_mut() = Some(h));
        Ok(())
    }

    fn run_step<'s>(
        rn: &Run,
        t: u32,
        st: &StateIn<'_>,
        seed_end: &'s GpuSeed,
        prev: Option<&mut GpuCommitment<'_>>,
        pin_in: Option<[u8; 32]>,
    ) -> Res<(StepOut, GpuCommitment<'s>)> {
        let t_step = Instant::now();
        let n = st.w.len();
        let base = *rn.offsets.get((t - 1) as usize).ok_or_else(|| format!("no batch for step {t}"))?;
        let tokens: Vec<u32> = rn.train[base..base + S].iter().map(|&x| u32::from(x)).collect();
        let bd = sw::batch_digest(&tokens);
        let slot = (base / S) as u64;
        let ds = rn.dataset.open(slot).map_err(|e| format!("step {t}: H_D slot {slot}: {e}"))?;
        ds.verify(&bd, rn.dataset.seq_len, &rn.dataset.root()).map_err(|e| format!("step {t}: H_D self-check: {e}"))?;

        let t0 = Instant::now();
        let (s_t, codes, a17_n) = a17_a11(rn, st.w)?;
        let a17_ms = ms(t0);
        if capture::enabled() {
            capture::u32s("inputs.tokens", &[S], &tokens)?;
            capture::u32s("inputs.masters", &[n], st.w)?;
            capture::u32s("inputs.moment1", &[n], st.m)?;
            capture::u32s("inputs.moment2", &[n], st.v)?;
            capture::u8s("weights.codes", &[n], &codes)?;
            capture::i32s("weights.scales", &[f8::N_SCALES], &s_t[..f8::N_SCALES])?;
        }

        let s57 = a17_pub_st(rn, &s_t)?;
        let mut b9 = if forge() == Forge::Recast {
            let (words, other) = recast_fixture(rn, st.w, &codes, &s_t)?;
            stage_recast_cells(rn, &codes, &other, &s_t, &tokens)?;
            prove_b9(rn, t, &other, &s_t, &s57, &tokens, &words, seed_end)?
        } else {
            prove_b9(rn, t, &codes, &s_t, &s57, &tokens, st.w, seed_end)?
        };
        if b9.facts.as_ref().is_some_and(|fx| fx.batch != bd) {
            return Err(format!("step {t}: the verified 0xB9 batch digest is not train[{base}:{}]", base + S));
        }
        let pst_set: std::collections::BTreeSet<i32> = s57.iter().copied().collect();

        // the 0xB9 backward's B3 gradients: its BR14 B3 region and opt19's (N, e_G)
        let t0 = Instant::now();
        let (wg, hg) = b9.grads.take().ok_or_else(|| format!("step {t}: the 0xB9 proof gave no B3 gradients"))?;
        let wgrad_rows = wg.rows.len();
        let mut gr = b3_grads(&rn.offs, &hg)?;
        drop(hg);
        if forge() == Forge::GradSwap {
            let ((a, la), (b, lb)) = (rn.offs.at("gate_0"), rn.offs.at("up_0"));
            if la != lb || (a + la > b && b + lb > a) {
                return Err(format!("gradswap: gate_0 ({a}, {la}) and up_0 ({b}, {lb}) do not swap"));
            }
            for k in 0..la {
                gr.n.swap(a + k, b + k);
            }
            eprintln!("TV_F8_FORGE gradswap: AdamW gets the gate_0 and up_0 B3 gradients N swapped ({la} each), BR14 keeps the real ones");
        }
        let grad_ms = ms(t0);
        let bind_floor = b9.gradient_bridge.is_some();
        let o = opt19_step(t, &s57, st, &gr, &wg, pin_in, seed_end, prev, &mut b9.mr14, &b9.br14, rn.cli.twin_all, bind_floor)
            .inspect_err(|_| probe_mr14_diff(rn, &codes, &s_t, &tokens))?;
        if capture::enabled() {
            for (name, values) in ["optimizer.weight_out", "optimizer.moment1_out", "optimizer.moment2_out"].into_iter().zip(&o.next) {
                capture::u32s(name, &[TOTAL_ROWS], values)?;
            }
        }
        drop((gr, wg));
        let B9 { expect, main, head, layers, wgrads, gradient_bridge, mr14, br14, prove_ms: b9_ms, peak_mib: b9_peak, grads: _, facts } = b9;
        let (mr_opens, br_opens, mr_root) = (mr14.opens(), br14.opens(), mr14.root());
        drop((mr14, br14));
        let Some(fx) = facts else {
            println!(
                "TV_F8_DEBUG_JOIN step={t} b3=off mr14_restore=ok opt19_mr14_eq_0xb9={} mr14_opens={mr_opens}/2 br14_opens={br_opens}/2 \
                 b9_prove_ms={b9_ms:.0} b9_peak_vram_mib={b9_peak:.0} opt19_ms={:.0} archive_bytes={} (not a step proof)",
                o.pr.mr == mr_root,
                o.pr.ph.total,
                main.len()
            );
            return Err(format!("step {t}: --debug-join-no-b3 stops before the step statement (not a step proof)"));
        };
        if o.pr.mr != fx.mr14 || (mr_opens, br_opens) != (2, 2) {
            return Err(format!("step {t}: the optimizer did not open the 0xB9 MR14 and BR14 (opens {mr_opens}, {br_opens})"));
        }

        let mut stmt = F8StepStatement::nano(t, fx.stmt_byte).map_err(|r| r.line())?;
        stmt.design = DESIGN_M1_STEP_DECLARED;
        stmt.batch_digest = fx.batch;
        stmt.or14_in_root = o.pr.or_in;
        stmt.or14_out_root = o.pr.or_out;
        stmt.mr14_in_root = o.pr.mr;
        stmt.fwd_stmt_digest = fx.fwd;
        stmt.bwd_stmt_digest = fx.bwd;
        sw::check_statement(&stmt, F8Mode::Dev).map_err(|r| r.line())?;
        let arch = F8StepArchive {
            stmt: stmt.encode(),
            expect,
            main_0xb8: main,
            head_b3: head,
            layers_b3: layers,
            opt19: o.pr.bytes.clone(),
            dataset: ds.encode(),
        };
        let arch = sw::F8GradientStepArchive {
            step: arch,
            wgrads: wgrads.ok_or("missing Nano wgrad reductions")?,
            gradient_bridge: gradient_bridge.ok_or("missing Nano gradient bridge")?,
        };
        let bytes = arch.encode().map_err(|r| r.line())?;
        if !bytes.starts_with(sw::MASKED_ROW_ARCHIVE_MAGIC) {
            return Err(format!("step {t}: the Nano proof is missing its authenticated embedding fraction"));
        }
        let seal = arch.seal().map_err(|r| r.line())?;
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&Sha256::digest(&bytes));
        let path = rn.cli.out.join(format!("step{t:04}.tvf8"));
        write_atomic(&path, &bytes)?;
        write_atomic(&rn.cli.out.join(format!("step{t:04}.f8stm")), &arch.step.stmt)?;

        // the state change of this step (FP32 words) and the frozen gains
        let ins = [st.w, st.m, st.v];
        let changed: Vec<usize> = (0..3).map(|j| (0..n).filter(|&i| o.next[j][i] != ins[j][i]).count()).collect();
        let nz: Vec<usize> = (1..3).map(|j| o.next[j][..n].iter().filter(|&&x| x != 0).count()).collect();
        let gains_ok = (n - GAIN_WORDS..n).filter(|&i| (o.next[0][i], o.next[1][i], o.next[2][i]) == (r::ONE, 0, 0)).count();
        let s_set: std::collections::BTreeSet<i32> = rn.specs.iter().zip(&s_t).filter(|(s, _)| s.decay).map(|(_, &x)| x).collect();
        let step_ms = ms(t_step);
        let capture_mode = if capture::enabled() { "mode_trace=private" } else { "n_secret_files=0" };
        let line = format!(
            "TV_F8_STEP_PROVE t={t} adam_t={t} batch=train[{base}:{}] batch_digest={} dataset_slot_idx={slot} a17_a11_ms={a17_ms:.0} \
             a17_verified={a17_n}/57 grad_ms={grad_ms:.0} mode_b9=in_process design=0xf9 design=0xb9 {capture_mode} \
             B9_PROVE_MS={:.0} B9_PEAK_VRAM_MIB={:.0} mode_training=1 b3_wgrad_rows={wgrad_rows}/57 \
             b3_br14_cells={} (57 wgrads + scatter leg in the BR14 B3 region, tied to opt19 BR_G and BR_G_SCAT) \
             b9_facts_wall_ms={:.0} b9_verify_ms={:.1} mr14={} br14={} mr14_opens={mr_opens}/2 br14_opens={br_opens}/2 {} \
             STEP_WALL_MS={step_ms:.0} parts(expect {} main {} head {} layers {} opt19 {} dataset {} wgrads {}) TVF8_BYTES={} \
             seal={} stmt={} tvf8_sha256={} gains_frozen={gains_ok}/{GAIN_WORDS}",
            base + S,
            sw::hex(&bd),
            b9_ms,
            b9_peak,
            b3v::BR14_B3_CELLS,
            fx.wall_ms,
            fx.verify_ms,
            sw::hex(&fx.mr14),
            sw::hex(&fx.br14),
            o.line,
            arch.step.expect.len(),
            arch.step.main_0xb8.len(),
            arch.step.head_b3.len(),
            arch.step.layers_b3.len(),
            arch.step.opt19.len(),
            arch.step.dataset.len(),
            zkml_reduction::tv::b3_wgrad_wire::encoded_len().map_err(|e| format!("Nano wgrad message length: {e}"))?,
            bytes.len(),
            sw::hex(&seal),
            sw::hex(&stmt.digest()),
            sw::hex(&sha256),
        );
        let dline = if dbg_on() {
            format!(
                "TV_F8_STEP_DEBUG {DEBUG_TAG} t={t} s_T={s_set:?} w_unemb_frac={} pub_st_set={pst_set:?} \
                 {} w_changed={}/{n} m_changed={} v_changed={} m_nonzero={} v_nonzero={}",
                fx.w_unemb_frac, o.dline, changed[0], changed[1], changed[2], nz[0], nz[1],
            )
        } else {
            String::new()
        };
        if gains_ok != GAIN_WORDS || changed[0] == 0 {
            return Err(format!("step {t}: gains frozen {gains_ok}/{GAIN_WORDS}, w changed {}", redact(changed[0])));
        }
        let e1 = o.pr.e1.clone();
        let m = StepMetrics {
            path,
            seal,
            sha256,
            bytes: bytes.len(),
            b8_ms: b9_ms,
            opt19_ms: o.pr.ph.total,
            peak_mib: b9_peak.max(o.pr.peak as f64 / MIB),
        };
        let stmt_bytes = arch.step.stmt;
        let so = StepOut { next: o.next, codes, stmt, stmt_bytes, olin_resid: o.olin_resid, e1, line, dline, m };
        Ok((so, o.c_out))
    }

    // ---- The chain of N steps

    const MANIFEST: &str = "epoch_manifest.jsonl";

    /// Commit the first optimizer state using the same cells and padding the
    /// optimizer restores later. The registrar must approve this exact root
    /// before the first forward pass. The prover keeps the live owner and seed.
    fn register_start(w: &[u32]) -> Res<OwnedGpuCommitment> {
        let e8 = v::end_shapes()[2].0;
        let mut cells = zeroed(1 << v::E_LOG_N)?;
        let words = Wiped(w.iter().map(|&word| u64::from(word)).collect());
        h2d(&mut cells, v::OR_W as usize, &words)?;
        let seed = GpuSeed::fresh().map_err(|e| format!("start commitment seed: {e:?}"))?;
        // SAFETY: cells has the full optimizer-state shape in canonical order.
        let mut commitment = unsafe {
            OwnedGpuCommitment::commit_device_owned(seed, cells.as_ptr(), e8, v::cfg(ORACLE_OPT_IN), &Params::SETTLED)
        }.map_err(|e| format!("commit initial optimizer state: {e:?}"))?;
        commitment.drop_rows().map_err(|e| format!("drop initial commitment rows: {e:?}"))?;
        drop(cells);
        let root = commitment.root();
        println!("TV_F8_REGISTRATION_REQUEST start_or14={}", sw::hex(&root));
        std::io::stdout().flush().map_err(|e| format!("send registration request: {e}"))?;
        let mut approval = String::new();
        std::io::stdin().read_line(&mut approval).map_err(|e| format!("read registration approval: {e}"))?;
        if sw::hex32(approval.trim_end()) != Some(root) {
            return Err("the registrar did not approve the initial optimizer state".into());
        }
        Ok(commitment)
    }

    /// `--out` holds no step file and no manifest of an earlier run.
    fn fresh_out(out: &Path) -> Res<()> {
        for ent in std::fs::read_dir(out).map_err(|e| format!("read {}: {e}", out.display()))? {
            let name = ent.map_err(|e| e.to_string())?.file_name().to_string_lossy().to_string();
            let step = name.starts_with("step") && [".f8stm", ".tvf8", ".part"].iter().any(|x| name.ends_with(x));
            if step || name == MANIFEST {
                return Err(format!("--out {} already holds {name}: give a fresh directory", out.display()));
            }
        }
        Ok(())
    }

    fn rss_mib() -> f64 {
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let kb = s.lines().find_map(|l| l.strip_prefix("VmRSS:")).and_then(|x| x.split_whitespace().next()?.parse::<f64>().ok());
        kb.map_or(f64::NAN, |k| k / 1024.0)
    }

    fn r1(x: f64) -> f64 {
        (x * 10.0).round() / 10.0
    }

    /// SHA-256 of the binary at `p`; a bare name would resolve via `PATH`.
    fn sha256_file(p: &Path) -> Res<String> {
        if p.parent().is_none_or(|d| d.as_os_str().is_empty()) {
            return Err(format!("{}: give a path, not a PATH name, so the pin is the binary run", p.display()));
        }
        let b = std::fs::read(p).map_err(|e| format!("pin {}: {e}", p.display()))?;
        let mut d = [0u8; 32];
        d.copy_from_slice(&Sha256::digest(&b));
        Ok(sw::hex(&d))
    }

    struct VerifyFailure {
        diagnostic: String,
        optimizer_refusal: Option<String>,
    }

    /// `--f8-step` of the written archive in a fresh zero-prover process,
    /// pinned to the step's `OR14_in`, batch and `H_D`; the child must echo
    /// the seal and the statement digest of this step.
    fn verify_oop(bin: &Path, so: &StepOut, t: u32, out: &Path, h_d: &[u8; 32]) -> Result<(f64, String), VerifyFailure> {
        use super::controls::{classify, Verdict};
        let s = &so.stmt;
        let mut c = Command::new(bin);
        c.env_clear().arg("--f8-step").arg(&so.m.path);
        c.arg("--expect-or14-in").arg(sw::hex(&s.or14_in_root)).arg("--expect-batch").arg(sw::hex(&s.batch_digest));
        c.arg("--expect-dataset-root").arg(dm::hex(h_d));
        for k in ["PATH", "LD_LIBRARY_PATH", "HOME"] {
            if let Ok(x) = std::env::var(k) {
                c.env(k, x);
            }
        }
        let t0 = Instant::now();
        let o = c.output().map_err(|e| VerifyFailure {
            diagnostic: format!("step {t}: spawn {}: {e}", bin.display()),
            optimizer_refusal: None,
        })?;
        let wall = ms(t0);
        let text = String::from_utf8_lossy(&o.stdout);
        let echo = text.lines().find_map(sw::F8StepEcho::parse);
        let same = echo.is_some_and(|e| e.step == t && e.seal == so.m.seal && e.stmt_digest == s.digest() && e.checked_nano_masked_row());
        let verdict = classify(o.status.code(), &text, same);
        if verdict != Verdict::Verified {
            let log = out.join(format!("verify_fail_step{t:04}.log"));
            let _ = std::fs::write(&log, format!("{text}\n{}", String::from_utf8_lossy(&o.stderr)));
            let why = text.lines().find(|l| l.starts_with("REFUSED")).unwrap_or("missing or mismatched step receipt");
            return Err(VerifyFailure {
                diagnostic: format!("step {t}: out-of-process verify failed ({}): {why}; log {}", o.status, log.display()),
                optimizer_refusal: if let Verdict::OptimizerRefused(line) = verdict { Some(line.to_owned()) } else { None },
            });
        }
        let mine: Vec<&str> = text.lines().filter(|l| l.starts_with("TV_F8_STEP")).collect();
        Ok((wall, mine.join("\n")))
    }

    /// The standalone verifier's word on a forged step; an accept fails the run.
    fn forge_verdict(f: Forge, r: Result<(f64, String), VerifyFailure>, path: &Path) -> Res<()> {
        let (k, c) = forge_name(f);
        match r {
            Err(e) => match e.optimizer_refusal {
                Some(site) => {
                    println!("TV_F8_FORGE_CTRL name={k} class={c} refused=true archive={} site=\"{site}\"", path.display());
                    Ok(())
                }
                None => {
                    println!("TV_F8_FORGE_CTRL name={k} class={c} refused=error archive={} site=NONE", path.display());
                    Err(format!("forge {k}: expected an optimizer refusal: {}", e.diagnostic))
                }
            },
            Ok(_) => {
                println!("TV_F8_FORGE_CTRL name={k} class={c} refused=false archive={} site=NONE", path.display());
                Err(format!("forge {k} ({c}): the standalone verifier ACCEPTED the forged step"))
            }
        }
    }

    fn run_chain(args: &[String]) -> Res<()> {
        let t_all = Instant::now();
        let cli = parse_cli(args)?;
        DEBUG_METRICS.store(cli.debug_metrics, Ordering::SeqCst);
        JOIN_PROBE.store(cli.join_probe, Ordering::SeqCst);
        FORGE.store(cli.forge as u8, Ordering::SeqCst);
        if cli.forge != Forge::None {
            let (k, c) = forge_name(cli.forge);
            println!("TV_F8_FORGE_RUN kind={k} class={c} (a malicious prover of 1 step: never a row of record)");
        }
        let n_steps = cli.steps as usize;
        let tag = if n_steps == 2 { "TV_F8_M2" } else { "TV_F8_EPOCH" };
        std::fs::create_dir_all(&cli.out).map_err(|e| e.to_string())?;
        fresh_out(&cli.out)?;
        if let Some(dir) = &cli.capture_dir {
            let parent = dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
            let base = dir.file_name().ok_or("Nano M1 capture needs a new directory name")?;
            let private_path = parent.canonicalize().map_err(|e| format!("resolve capture parent: {e}"))?.join(base);
            let proof_path = cli.out.canonicalize().map_err(|e| format!("resolve proof directory: {e}"))?;
            if private_path.starts_with(proof_path) {
                return Err("Nano M1 capture needs a separate directory outside the proof output".into());
            }
        }
        let man_text = std::fs::read_to_string(&cli.manifest).map_err(|e| format!("read --manifest: {e}"))?;
        let man = InProcManifest::from_manifest_str(&man_text).map_err(|e| format!("--manifest: {e}"))?;
        let man_sha = sw::hex(&Sha256::digest(man_text.as_bytes()));
        drop(man_text);
        let specs = nano_model_specs(NANO_LAYERS);
        let n: usize = specs.iter().map(|s| s.len).sum();
        if n != LLAMA_NANO_8M_PARAMS || n as u64 != v::N_PARAMS || specs.last().map(|s| s.decay) != Some(false) {
            return Err(format!("param count {n}"));
        }
        let offs = Offs::new(&specs);
        let tb = std::fs::read(&cli.data).map_err(|e| format!("read data: {e}"))?;
        let train = decode_tokens(&tb)?;
        let offsets = batch_offsets(n_steps, train.len())?;
        let mut seen = std::collections::HashMap::with_capacity(n_steps);
        for (i, &b) in offsets.iter().enumerate() {
            let tokens: Vec<u32> = train[b..b + S].iter().map(|&x| u32::from(x)).collect();
            if let Some(j) = seen.insert(sw::batch_digest(&tokens), i + 1) {
                return Err(format!("steps {j} and {} have 1 batch digest: the chain refuses a repeated batch", i + 1));
            }
        }
        let dataset = dataset_tree(&train)?;
        let tpl = read_zkll(&cli.template)?;
        let rn = Run { cli, specs, offs, tpl, man, train, offsets, dataset };

        // the committed private start W_0: template layer codes, tied E, gains 1
        let mut w0 = Wiped(vec![0u32; n]);
        let ls = &rn.tpl.header["layer_scales"];
        for l in 0..L {
            for kind in ["wq", "wo", "wk", "wv", "gate", "up", "down"] {
                let s0 = ls[l][kind].as_i64().ok_or("layer scale")? as i32;
                let (mut cur, _) = rn.offs.at(&format!("{kind}_{l}"));
                for (zn, len) in zkll_spans(l, kind) {
                    let zo = rn.tpl.offs[&zn];
                    for &c in &rn.tpl.data[zo..zo + len] {
                        w0[cur] = ((e4m3(c) * 2f64.powi(-s0)) as f32).to_bits();
                        cur += 1;
                    }
                }
            }
        }
        let (eo, _) = rn.offs.at("embedding");
        let te = rn.tpl.offs["tok_emb"];
        for vv in 0..V {
            for k in 0..D {
                let b = u16::from_le_bytes([rn.tpl.data[te + 2 * (vv * D + k)], rn.tpl.data[te + 2 * (vv * D + k) + 1]]);
                w0[eo + k * V + vv] = u32::from(b) << 16;
            }
        }
        for s in rn.specs.iter().filter(|s| !s.decay) {
            let (o, len) = rn.offs.at(&s.name);
            for x in &mut w0[o..o + len] {
                *x = r::ONE;
            }
        }
        let zeros = Wiped(vec![0u32; n]);
        let last = rn.offsets[n_steps - 1];
        let batches = if n_steps == 2 { "train[0:256],train[8192:8448]".to_string() } else { format!("train[0:256]..train[{last}:{}] (consecutive)", last + S) };
        let self_exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let pins = [Some(&self_exe), rn.cli.verify_bin.as_ref()].map(|p| p.map_or_else(|| Ok("none".to_string()), |p| sha256_file(p)));
        let [pin_self, pin_verify] = pins;
        let lr_ok = LR_BITS == 6e-4f32.to_bits() && [AdamRecipe::NANO.lr, v::RECIPE_BITS[0], f8::NANO_HYPER[0]] == [LR_BITS; 3];
        let s_ok = usize::from(f8::NANO_SHAPE.seq) == S && S == 256;
        let recipe_diff = format!(
            "(lr=6e-4:{},step_t=dynamic:MATCH,S={S}:{},gains=frozen:RULED_DEV_CUT_D32,scales=tensor_wide:RULED_DEV_CUT_D32,\
             weight_fracs=declared_9+s_T:MATCH,grads=br14_gemm_claims_required,rope_grid=fp8_cr:DIFF(K1-8_Q14),\
             a17_s_T=[-9,126]:DIFF(D12 [-126,126]))",
            if lr_ok { "MATCH" } else { "DIFF" },
            if s_ok { "RULED_DEV_CUT_D32" } else { "DIFF" },
        );
        let h_d = rn.dataset.root();
        let capture_mode = if rn.cli.capture_dir.is_some() { "mode_trace=private" } else { "n_secret_files=0" };
        println!(
            "{tag}_SHAPE model=llama-nano-8m params={n} trainable={} tensors={} gains=17 frozen 1.0 steps={n_steps} \
             batches={batches} loss_mask=Full(255/256) recipe=lr6e-4,b0.9/0.95,wd0.1,eps1e-8,clip1.0 \
             opt19_hyper=dynamic(1..={n_steps}) scales=tensor_wide recipe_diff_words={recipe_diff} dataset_root={} \
             n_dataset_slots={} mode_b8=training mode_b9=in_process design=0xf9 design=0xb9 {capture_mode} manifest_sha256={man_sha} \
             self_exe_sha256={} verify_bin_sha256={} e_G=b3_floor_sums out_of_process_verify={} keep_steps={} debug_metrics={}",
            f8::N_TRAINABLE_PARAMS,
            rn.specs.len(),
            dm::hex(&h_d),
            rn.dataset.n_slots,
            pin_self?,
            pin_verify?,
            rn.cli.verify_bin.is_some(),
            rn.cli.keep.label(),
            if dbg_on() { DEBUG_TAG } else { "off" },
        );
        if !(lr_ok && s_ok) {
            return Err(format!("recipe_diff_words={recipe_diff}: the run is off the declared recipe"));
        }
        let out = rn.cli.out.clone();
        let has_verify = rn.cli.verify_bin.is_some();
        let mut man = std::fs::OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(out.join(MANIFEST))
            .map_err(|e| format!("create {MANIFEST}: {e}"))?;
        let mut vlog = match &rn.cli.verify_bin {
            Some(_) => Some(std::fs::OpenOptions::new().create_new(true).append(true).open(out.join("epoch_verify.log")).map_err(|e| e.to_string())?),
            None => None,
        };
        let put_hex = |name: &str, x: &[u8; 32]| std::fs::write(out.join(name), sw::hex(x)).map_err(|e| e.to_string());
        put_hex("dataset_root.hex", &h_d)?;

        // each commitment owns its seed; wiped when the next step replaces it
        let mut prev_c = rn.cli.register_start.then(|| register_start(&w0)).transpose()?;
        let mut prev: Option<(F8StepStatement, Vec<u8>)> = None;
        let mut prev_codes: Option<HostScrub<u8>> = None;
        let mut state = [w0, zeros, Wiped(vec![0u32; n])];
        let (mut start, mut walls, mut e1_all) = ([0u8; 32], Vec::with_capacity(n_steps), Vec::new());
        let (mut olin_resid, mut obligations, mut verified, mut kept, mut moved) = (0u64, 0usize, 0usize, 0usize, 0usize);
        let mut code_changes = Vec::new();
        for t in 1..=rn.cli.steps {
            if let Some(dir) = &rn.cli.capture_dir {
                capture::start(dir)?;
            }
            let fresh = GpuSeed::fresh().map_err(|e| format!("seed {t}: {e:?}"))?;
            let pin = prev_c.as_ref().map(OwnedGpuCommitment::root);
            let t0 = Instant::now();
            let st = StateIn { w: &state[0][..n], m: &state[1][..n], v: &state[2][..n] };
            let r = OwnedGpuCommitment::try_with_seed_and(fresh, |seed| run_step(&rn, t, &st, seed, prev_c.as_mut().map(|c| c.as_mut()), pin));
            if let (Err(e), Forge::GradSwap | Forge::Clip | Forge::Recast) = (&r, rn.cli.forge) {
                let (k, c) = forge_name(rn.cli.forge);
                println!("TV_F8_FORGE_CTRL name={k} class={c} refused=prover_side site=\"{e}\"");
            }
            let (so, c) = r?;
            let wall = ms(t0);
            if let Some(old) = prev_c.replace(c) {
                old.wipe_drop().map_err(|e| format!("step {t}: wipe the step {} commitment: {e}", t - 1))?;
            }
            drain_dcache();
            GpuCommitment::free_staging();
            println!("{}", so.line);
            if dbg_on() {
                println!("{}", so.dline);
            }
            match &prev {
                None => {
                    f8::check_start_pin(&so.stmt, &so.stmt.or14_in_root).map_err(|r| r.line())?;
                    start = so.stmt.or14_in_root;
                    put_hex("start.or14.hex", &start)?;
                    put_hex("or14_out1.hex", &so.stmt.or14_out_root)?;
                    put_hex("batch1.hex", &so.stmt.batch_digest)?;
                }
                Some((ps, pb)) => {
                    let (a, b) = (F8StepStatement::decode(pb).map_err(|r| r.line())?, F8StepStatement::decode(&so.stmt_bytes).map_err(|r| r.line())?);
                    let ho = f8::verify_m2_f8_handoff_in(&a, &b, F8Mode::Dev).map_err(|r| format!("steps {}->{t}: {}", t - 1, r.line()))?;
                    if ho.steps != (t - 1, t) || ho.link_root != ps.or14_out_root || ho.obligations != 6 {
                        return Err(format!("steps {}->{t}: the handoff bound other steps", t - 1));
                    }
                    obligations += ho.obligations;
                    if t == 2 {
                        put_hex("batch2.hex", &so.stmt.batch_digest)?;
                    }
                }
            }
            if rn.cli.forge != Forge::None {
                let bin = rn.cli.verify_bin.as_ref().ok_or("--forge needs --verify-bin")?;
                let r = verify_oop(bin, &so, t, &out, &h_d);
                if let Some(c) = prev_c.take() {
                    c.wipe_drop().map_err(|e| format!("forge: wipe the step commitment: {e}"))?;
                }
                return forge_verdict(rn.cli.forge, r, &so.m.path);
            }
            let vres = match &rn.cli.verify_bin {
                Some(bin) => Some(verify_oop(bin, &so, t, &out, &h_d).map_err(|e| e.diagnostic)?),
                None => None,
            };
            if capture::enabled() {
                capture::finish(Some(&sw::hex(&so.m.sha256)))?;
            }
            if let (Some((_, lines)), Some(f)) = (&vres, vlog.as_mut()) {
                writeln!(f, "{lines}").and_then(|_| f.flush()).map_err(|e| e.to_string())?;
                verified += 1;
            }
            let keep = vres.is_none() || rn.cli.keep.keeps(t);
            if !keep {
                std::fs::remove_file(&so.m.path).map_err(|e| format!("remove {}: {e}", so.m.path.display()))?;
            }
            kept += usize::from(keep);
            let row = serde_json::json!({
                "step": t,
                "batch_hex": sw::hex(&so.stmt.batch_digest),
                "or14_in": sw::hex(&so.stmt.or14_in_root),
                "or14_out": sw::hex(&so.stmt.or14_out_root),
                "tvf8_sha256": sw::hex(&so.m.sha256),
                "tvf8_bytes": so.m.bytes,
                "prove_ms": r1(wall),
                "b8_ms": r1(so.m.b8_ms),
                "opt19_ms": r1(so.m.opt19_ms),
                "verify_ms": vres.as_ref().map(|x| r1(x.0)),
                "peak_vram_mib": r1(so.m.peak_mib),
                "verified_ok": vres.is_some(),
            });
            writeln!(man, "{row}").and_then(|_| man.flush()).map_err(|e| format!("{MANIFEST}: {e}"))?;
            println!(
                "TV_F8_EPOCH_STEP t={t}/{n_steps} step_wall_s={:.3} verified_out_of_process={} verify_ms={} tvf8_kept={keep} \
                 host_rss_mib={:.0} dev_used_mib={:.0} live_commitments={} elapsed_s={:.0}",
                wall / 1e3,
                vres.is_some(),
                vres.as_ref().map_or("none".into(), |x| format!("{:.0}", x.0)),
                rss_mib(),
                dev_used() as f64 / MIB,
                zkml_proto::c2p_gpu::live_commitments(),
                ms(t_all) / 1e3,
            );
            if let Some(pc) = &prev_codes {
                let d = pc.iter().zip(so.codes.iter()).filter(|(x, y)| x != y).count();
                moved += usize::from(d > 0);
                if dbg_on() {
                    code_changes.push(d);
                }
            }
            walls.push(wall);
            e1_all.extend(so.e1.iter().copied());
            olin_resid += so.olin_resid;
            prev_codes = Some(so.codes);
            prev = Some((so.stmt, so.stmt_bytes));
            state = so.next;
        }
        if let Some(c) = prev_c.take() {
            c.wipe_drop().map_err(|e| format!("wipe the last commitment: {e}"))?;
        }

        // the model after the last step, then the chain facts
        let (_, codes_after, _) = a17_a11(&rn, &state[0][..n])?;
        if let Some(pc) = &prev_codes {
            let d = pc.iter().zip(codes_after.iter()).filter(|(x, y)| x != y).count();
            moved += usize::from(d > 0);
            if dbg_on() {
                code_changes.push(d);
            }
        }
        let nz_after = if dbg_on() { codes_after.iter().filter(|&&c| c & 0x7F != 0).count() } else { 0 };
        drop(codes_after);
        drop(prev_codes);
        let gains_after = (n - GAIN_WORDS..n).filter(|&i| (state[0][i], state[1][i], state[2][i]) == (r::ONE, 0, 0)).count();
        drop(state);
        let (last_s, _) = prev.ok_or("no step ran")?;
        put_hex("last.or14.hex", &last_s.or14_out_root)?;
        drop(rn);
        drain_dcache();
        GpuCommitment::free_staging();
        let (smade, swiped, sbad) = seed_counters();
        let seed_fail = (sbad + smade.abs_diff(swiped)) as u64;
        let scrub = scrub_total(&e1_all) + olin_resid + seed_fail;
        println!(
            "{tag}_SCRUB total={scrub} rg={} zc={} pack={} pack_chunk={} a17={} olin_resid={olin_resid} e1ft_runs={} \
             seeds=(made {smade} wiped {swiped} bad {sbad})",
            rgg::rg_scrub_failures(),
            zc_scrub_failures(),
            olp::scrub_failures(),
            olp::chunk_scrub_failures(),
            a17::scrub_failures(),
            e1_all.len()
        );
        let links = n_steps - 1;
        let want_v = if has_verify { n_steps } else { 0 };
        let checks = [
            ("handoffs", obligations == 6 * links),
            ("e4m3_model_moved", moved == n_steps),
            ("gains_frozen", gains_after == GAIN_WORDS),
            ("scrub", scrub == 0),
            ("verified_out_of_process", verified == want_v),
        ];
        let failed: Vec<&str> = checks.iter().filter(|c| !c.1).map(|c| c.0).collect();
        let pass = failed.is_empty();
        let word = if pass { "PASS" } else { "FAIL" };
        let total_s = ms(t_all) / 1e3;
        if n_steps == 2 {
            println!(
                "TV_F8_M2_CHAIN {word} steps=2 or14_out1_eq_or14_in2={} handoff_obligations={obligations}/6 start_or14={} \
                 gains_frozen_after={gains_after}/{GAIN_WORDS} STEP1_WALL_S={:.3} STEP2_WALL_S={:.3} TOTAL_WALL_S={total_s:.3} \
                 verified_out_of_process={verified}/2 tvf8_kept={kept}/2 scrub_failures={scrub} failed_checks={failed:?}",
                obligations == 6,
                sw::hex(&start),
                walls[0] / 1e3,
                walls[1] / 1e3,
            );
        } else {
            let mut w = walls.clone();
            w.sort_by(f64::total_cmp);
            println!(
                "TV_F8_EPOCH_CHAIN {word} steps={n_steps} or14_links={links}/{links} handoff_obligations={obligations}/{} \
                 start_or14={} last_or14_out={} batches={batches} batches_distinct={n_steps}/{n_steps} \
                 gains_frozen_after={gains_after}/{GAIN_WORDS} step_wall_s=(min {:.3} median {:.3} max {:.3} mean {:.3}) \
                 TOTAL_WALL_S={total_s:.3} verified_out_of_process={verified}/{n_steps} tvf8_kept={kept}/{n_steps} \
                 scrub_failures={scrub} failed_checks={failed:?}",
                6 * links,
                sw::hex(&start),
                sw::hex(&last_s.or14_out_root),
                w[0] / 1e3,
                w[w.len() / 2] / 1e3,
                w[w.len() - 1] / 1e3,
                walls.iter().sum::<f64>() / walls.len() as f64 / 1e3,
            );
        }
        if dbg_on() {
            println!("TV_F8_CHAIN_DEBUG {DEBUG_TAG} e4m3_code_changes={code_changes:?} of {n} nonzero_codes_after={nz_after}/{n}");
        }
        if pass { Ok(()) } else { Err(format!("chain checks failed: {failed:?}")) }
    }

    // ---- Child modes

    /// Verify one step's public component proofs, with optional wgrad messages.
    fn facts_main(args: &[String]) -> i32 {
        let parts = match args {
            [d] if d == "-" => {
                let mut b = Vec::new();
                std::io::Read::read_to_end(&mut std::io::stdin(), &mut b).ok().and_then(|_| unframe_parts(&b))
            }
            [e, m, h, l] => {
                let rd = |p: &String| std::fs::read(p).ok();
                (|| Some(([rd(e)?, rd(m)?, rd(h)?, rd(l)?], None, None)))()
            }
            _ => {
                eprintln!("usage: tv_f8_m2_prove --b8-facts EXPECT MAIN B3H B3L | --b8-facts -");
                return 2;
            }
        };
        let Some(([pe, pm, ph, pl], messages, bridge)) = parts else {
            println!("REFUSED F8Step StepRunner (a 0xB8 part is unreadable)");
            return 2;
        };
        let wgrads = match messages.as_deref().map(zkml_reduction::tv::b3_wgrad_wire::B3WgradPayload::decode).transpose() {
            Ok(wgrads) => wgrads,
            Err(err) => {
                println!("REFUSED F8Step invalid weight-gradient messages: {err}");
                return 2;
            }
        };
        let bridge = match bridge.as_deref().map(zkml_reduction::tv::b3_gradient_bridge::GradientBridgePayload::decode).transpose() {
            Ok(bridge) => bridge,
            Err(err) => {
                println!("REFUSED F8Step invalid gradient bridge messages: {err}");
                return 2;
            }
        };
        match sw::verify_b8_parts_with_gradient_bridge(&pe, &pm, &ph, &pl, wgrads, bridge)
            .and_then(|f| f.facts_line().map(|line| (line, f.ms))) {
            Ok((line, ms)) => {
                println!("{line}");
                println!("TV_F8_B8_FACTS_MS verify_ms={ms:.1}");
                0
            }
            Err(r) => {
                println!("{}", r.line());
                1
            }
        }
    }

    const FROM_KINDS: [&str; 4] = ["dupbatch", "swapb8", "stepswap", "recast"];

    /// `--tamper KIND IN OUT [FROM]`: 1 forged part (or the statement), then
    /// a fresh seal. With FROM: `dupbatch` copies its batch digest, `swapb8`
    /// its real 0xB9 side (model, batch, H_D slot) under IN's optimizer,
    /// `stepswap` relabels its whole real step as IN's step index, and
    /// `recast` names its real MR14 (another A11 cast) in IN's statement.
    /// `clip` declares max_norm 2.0; `mask` declares the open C2' mode.
    fn tamper(args: &[String]) -> Res<String> {
        let (kind, inp, out, from) = match args {
            [k, i, o] if !FROM_KINDS.contains(&k.as_str()) => (k, i, o, None),
            [k, i, o, f] if FROM_KINDS.contains(&k.as_str()) => (k, i, o, Some(f)),
            _ => {
                return Err("usage: tv_f8_m2_prove --tamper main|head|layers3|opt19|opt19scale|or14link|clip|mask IN OUT \
                            | dupbatch|swapb8|stepswap|recast IN OUT FROM"
                    .into());
            }
        };
        let b = std::fs::read(inp).map_err(|e| format!("read {inp}: {e}"))?;
        let (mut a, mut wgrads, mut bridge, _) = sw::decode_step_archive_with_gradient_bridge(&b).map_err(|r| r.line())?;
        let mut read_from = |take_model: bool| -> Res<(F8StepArchive, F8StepStatement)> {
            let from = from.ok_or("this kind needs FROM")?;
            let fb = std::fs::read(from).map_err(|e| format!("read {from}: {e}"))?;
            if fb.get(..12) != b.get(..12) {
                return Err("IN and FROM must use the same archive version".into());
            }
            let (fa, fw, fg, _) = sw::decode_step_archive_with_gradient_bridge(&fb).map_err(|r| r.line())?;
            if take_model {
                (wgrads, bridge) = (fw, fg);
            }
            let fs = F8StepStatement::decode(&fa.stmt).map_err(|r| r.line())?;
            Ok((fa, fs))
        };
        let mid = |x: &mut Vec<u8>| -> usize {
            let i = x.len() / 2;
            x[i] ^= 1;
            i
        };
        let what = match kind.as_str() {
            "main" => format!("main_0xb8 byte {} of {}", mid(&mut a.main_0xb8), a.main_0xb8.len()),
            "head" => {
                let mut hw = HeadB3Wire::decode(&a.head_b3)?;
                let i = mid(&mut hw.opening);
                a.head_b3 = hw.encode();
                format!("head_b3 opening byte {i} of {}", hw.opening.len())
            }
            "layers3" => {
                let mut lw = LayersB3Wire::decode(&a.layers_b3)?;
                let l3 = lw.layers.iter_mut().find(|x| x.l == 3).ok_or("no layer 3 section")?;
                let i = mid(&mut l3.opening);
                let nl = l3.opening.len();
                a.layers_b3 = lw.encode();
                format!("layers_b3 layer 3 opening byte {i} of {nl}")
            }
            "opt19" => format!("opt19 byte {} of {}", mid(&mut a.opt19), a.opt19.len()),
            "opt19scale" => {
                let i = 7usize;
                let at = v::HEADER_LEN - 4 * (f8::N_SCALES - i);
                let h0 = v::parse_header(&a.opt19)?;
                let w = h0.scales[i] - 1;
                a.opt19[at..at + 4].copy_from_slice(&w.to_le_bytes());
                if v::parse_header(&a.opt19)?.scales[i] != w {
                    return Err(format!("opt19 scale {i} is not at byte {at}"));
                }
                format!("opt19 header A17 scale {i} lowered 1 binade, {} to {w}", h0.scales[i])
            }
            "swapb8" => {
                let (fa, fs) = read_from(true)?;
                let mut s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
                if fa.main_0xb8 == a.main_0xb8 || fs.mr14_in_root == s.mr14_in_root {
                    return Err("model swap needs two distinct model commitments and proofs".into());
                }
                if fs.step_index == s.step_index {
                    // Isolate the model tie on the same batch. A cross-step
                    // pair can be refused earlier at DeclaredFracs57.
                    if fs.batch_digest != s.batch_digest
                        || v::parse_header(&a.opt19)?.scales != v::parse_header(&fa.opt19)?.scales
                    {
                        return Err("same-step model swap requires identical batch and scales".into());
                    }
                } else if fs.batch_digest == s.batch_digest {
                    return Err("cross-step model swap requires distinct batches".into());
                }
                (s.batch_digest, s.fwd_stmt_digest, s.bwd_stmt_digest) = (fs.batch_digest, fs.fwd_stmt_digest, fs.bwd_stmt_digest);
                a.stmt = s.encode();
                (a.expect, a.main_0xb8, a.head_b3, a.layers_b3, a.dataset) = (fa.expect, fa.main_0xb8, fa.head_b3, fa.layers_b3, fa.dataset);
                format!("0xB9 side (model, batch, H_D slot, fwd and bwd digests) of step {} under step {}'s optimizer", fs.step_index, s.step_index)
            }
            "stepswap" => {
                let (fa, mut fs) = read_from(true)?;
                let si = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?.step_index;
                if fs.step_index == si {
                    return Err("IN and FROM hold 1 step index".into());
                }
                let was = fs.step_index;
                fs.step_index = si;
                a = fa;
                a.stmt = fs.encode();
                format!("real step {was} (AdamW bias-correction words of t={was}) relabelled as step {si}")
            }
            "or14link" => {
                let mut s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
                s.or14_in_root[0] ^= 1;
                a.stmt = s.encode();
                "statement OR14_in root byte 0".to_string()
            }
            "dupbatch" => {
                let (_, fs) = read_from(false)?;
                let mut s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
                if s.batch_digest == fs.batch_digest {
                    return Err("IN and FROM already share 1 batch digest".into());
                }
                s.batch_digest = fs.batch_digest;
                a.stmt = s.encode();
                format!("statement batch digest set to step {}'s", fs.step_index)
            }
            "recast" => {
                let (_, fs) = read_from(false)?;
                let mut s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
                if s.mr14_in_root == fs.mr14_in_root {
                    return Err("IN and FROM already share 1 MR14 root".into());
                }
                s.mr14_in_root = fs.mr14_in_root;
                a.stmt = s.encode();
                format!("statement MR14_in root set to step {}'s (another A11 cast)", fs.step_index)
            }
            "clip" => {
                let mut s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
                let was = s.hyper[5];
                s.hyper[5] = 2f32.to_bits();
                a.stmt = s.encode();
                format!("statement clip max_norm {was:#010x} set to 2.0")
            }
            "mask" => {
                use zkml_verifier::statement_v14::MODE_OPEN;
                let mut e = zkml_verifier::expectation::ModelExpectation::from_bytes(&a.expect)
                    .map_err(|e| format!("decode expect: {e:?}"))?;
                let s = F8StepStatement::decode(&a.stmt).map_err(|r| r.line())?;
                let p = e.v4.as_mut().ok_or("the expectation holds no v4 pins")?;
                let was = p.mode;
                p.mode = MODE_OPEN;
                (p.model.mode, p.boundary.mode) = (MODE_OPEN, MODE_OPEN);
                (p.model.root, p.boundary.root) = (s.mr14_in_root, s.or14_in_root);
                a.expect = e.to_bytes();
                format!("expectation v4 C2' mode {was} set to {MODE_OPEN} (unmasked openings declared)")
            }
            x => return Err(format!("unknown tamper kind {x}")),
        };
        let encoded = sw::encode_control_archive(a, wgrads, bridge).map_err(|r| r.line())?;
        if encoded.get(..12) != b.get(..12) {
            return Err("control changed the archive version".into());
        }
        std::fs::write(out, encoded).map_err(|e| format!("write {out}: {e}"))?;
        Ok(format!("TV_F8_TAMPER kind={kind} {what} resealed out={out}"))
    }

    pub fn run() -> i32 {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args.first().map(String::as_str) {
            Some("--b8-facts") => return facts_main(&args[1..]),
            Some("--tamper") => {
                return match tamper(&args[1..]) {
                    Ok(l) => {
                        println!("{l}");
                        0
                    }
                    Err(e) => {
                        eprintln!("TV_F8_TAMPER ERROR {e}");
                        2
                    }
                };
            }
            _ => {}
        }
        // after the facts dispatch: the guard resolves the privacy profile
        set_b9_env();
        if let Err(e) = zkml_reduction::privacy_profile::adopt(zkml_verifier::profile::Profile::PrivateWeights) {
            eprintln!("TV_F8_M2_PROVE ERROR {e}");
            return 2;
        }
        if let Some(m) = zkml_proto::resident::model::sound::test_seed_private_refusal() {
            eprintln!("{m}");
            return 2;
        }
        match run_chain(&args) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("TV_F8_M2_PROVE ERROR {e}");
                println!("TV_F8_M2_CHAIN FAIL error={e:?}");
                1
            }
        }
    }
}

fn main() {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel", feature = "test-support"))]
    {
        std::process::exit(prove::run());
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel", feature = "test-support")))]
    {
        eprintln!("tv_f8_m2_prove needs --features cuda_kernels,field_k3,skel,stmt_dev,test-support");
        std::process::exit(2);
    }
}
