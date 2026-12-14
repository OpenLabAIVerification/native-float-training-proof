//! Stage B.3 -> C.2: the Llama Nano 8M optimizer step proof on the GPU over
//! the B.3 records (CastIn of the integer gradient, A10 leaf square and heap
//! node, A9, A11) of 8,655,104 parameters (8,650,752 trainable, the 17 gains
//! frozen) in 19 canonical (28, 4) chunks (4 tied-embedding chunks of 2^18
//! rows, 15 of 2^19), written as `opt19_step.zkp` (`TVOPT19v3`) for the
//! standalone `tv_opt19_verify`, at AdamW step `--step-t` (default 2).
//! Author: Deepak Buddha.
//!
//! Pass 1 streams the 19 chunks: B.3 pack (cells, bridges, heap), ZC masks,
//! RG indices and multiplicities, the OR14 and MR14 slices (the embedding
//! also at the unembedding offset), the 3 heap root cells for O_tail, then
//! the commitments of C_k and D_k (rows dropped; D_18 holds the FLOOR
//! stand-in). The O_tail-check indices join the multiplicities, the roots and
//! the FLOOR mirror join O_tail, the 5 proof-end data oracles are committed,
//! then every challenge is squeezed. Pass 2 regenerates each chunk: mask
//! commitment, masked zero-check, RG leaves, masked LogUp-GKR stack, 2 masked
//! ties, the 4 heap copy ties, the masked CastIn e_G piece ties (chunk 18:
//! also the FLOOR ties) and 1 C2' opening. Then the O_tail checks (the domain
//! of c, then the A10 top: 18 adds over the 19 root slots, sqrt, +clip_eps,
//! div, min onto c), the table stack, the sum identity and the multi-seed
//! O_end opening of oracles
//! [5, 6, 8, 9, 10, 15] with the BR14 stand-in, the embedding tie and PubST.
//! Every multilinear tie value is a device sum (`cuda/tv/bwd_otail_lin.cu`).
//!
//! Usage (needs `--features cuda_kernels,field_k3,skel,test-support`):
//!   tv_opt19_prove --out DIR [--reps N] [--seed S] [--step-t N]
//!     [--no-controls] [--ctrl NAME] [--verifier PATH]

#[allow(dead_code)]
#[path = "../../../verifier/zkml-reduction/src/bin/tv_opt19_verify.rs"]
mod vsrc;

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "test-support"))]
mod prove {
    use std::ffi::c_void;
    use std::ops::{Deref, DerefMut};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::ptr::{null, null_mut, write_volatile};
    use std::sync::atomic::{compiler_fence, AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use ark_ff::{Field, Zero};
    use zkml_proto::c2p_gpu::{
        drain_dcache, open_end, open_end_multi_seed, seed_counters, GpuCommitment, GpuSeed, LinClaim as GLinClaim,
        LinTerm as GLinTerm, END_LAYER, ORACLE_BOUNDARY, ORACLE_END_MASK, ORACLE_END_MASK_EXT, ORACLE_MODEL,
        ORACLE_OPT_IN, ORACLE_OPT_OUT, ORACLE_TAIL,
    };
    use zkml_proto::tv::adamw_gpu::{
        a10_clip, nano_model_specs, AdamRecipe, DevSlice, StepTamper, LLAMA_NANO_8M_PARAMS, NANO_LAYERS,
    };
    use zkml_proto::tv::deg5_zc_gpu::{
        replay_on_host_chain, zc_scrub_failures, Kc2HostStatement, Kc2ZcPlanDev, ZcDevOracle,
    };
    use zkml_proto::tv::opt_lean_pack_gpu::{
        self as olp, a17_pack_chunk_dev, a17_pack_otail_dev, a17_rg_patch_dev, a17_rg_patch_keep_for_gate_test,
        check_b3_chunk_dev, lookups_b3_chunk_dev, pack_b3_chunk_dev, A17ChunkAt, OptLeanB3ChunkDev, OptLeanB3Geom,
        OptLeanB3Inputs, TvOptLeanHyper,
    };
    use zkml_proto::tv::rg_table_gpu::{
        self as rgg, ext_words, rg_layout, RgDesc, RgInputs, RgLeavesDev, RgMultDev, RgSource, RgTableDev,
        ZkmlTvRgCh, RG_KIND_RANGE,
    };
    use zkml_proto::tv::scale_a17_gpu::{self as a17, A17DevBuf, A17DevWord};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::Claim;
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
    use zkml_reduction::tv::deg5_zc::prover::ZcMasks;
    use zkml_reduction::tv::deg5_zc::ZcPlan;
    use zkml_reduction::tv::f8_contract as f8;
    use zkml_reduction::tv::fp32_rne_ref as r;
    use zkml_reduction::tv::opt_lean_gates::{
        otail_domain_ok, otail_helpers, CheckItem, OptForm, OptLeanCircuit, BR_G, BR_G_SCAT, BR_M_NEXT, BR_W8_FIELD,
        BR_W_NEXT, N_OTAIL_ATOMS, OT_CE, OT_CF, OT_ST, SC_C, SC_CE, SC_CF, SC_ST,
    };
    use zkml_reduction::tv::opt_lean_ref::{self as lr, B3ParamIn, GradInt, LeanParamRecord, StepIn};
    use zkml_reduction::tv::SplitMix;

    use super::vsrc::opt19::{self as v, chunk_geo, fe, ChunkGeo, Kind, Pub, Res, GAIN_CHUNK, N, N_CHUNKS};

    const MIB: f64 = 1024.0 * 1024.0;
    const BAR_VRAM_MIB: f64 = 73.0 * 1024.0;
    const BAR_PASS1_MIB: f64 = 35.0 * 1024.0;
    /// Below 1 cudaMemGetInfo granule: the bar for VRAM growth across reps.
    const BAR_CREEP_MIB: f64 = 2.0;
    const GAIN_KV: usize = 1 << 18;
    const CTRL_ROW: usize = 5;
    const ST_CTRL_TILE: usize = 31;
    const WRAP_CHUNK: usize = 16;
    /// The bridge, copy and root controls: tied embedding, dense, dense.
    const EMB_CTRL_CHUNK: usize = 0;
    const EG_CTRL_CHUNK: usize = 4;
    const COPY_CTRL_CHUNK: usize = 5;
    const ROOT_CTRL_CHUNK: usize = 6;
    /// a_ga[5] of layer 1 (read by the gate1 piece) in the FLOOR blocks.
    const FLOOR_CTRL_CELL: usize = 8192 + 5;
    /// The A17 chunk controls: a dense chunk off the other controls.
    const A17_CTRL_CHUNK: usize = 9;
    /// 35 forged proofs, 4 wire flips, 2 wrong pins (OR14_in, step_t) and 8
    /// A17 forgeries, each with a paired mutant that accepts.
    const CTRL_TOTAL: usize = 49;
    /// The AdamW step proved without `--step-t`.
    const DEFAULT_STEP_T: u32 = 2;
    /// The declared lr, 6e-4.
    const LR_BITS: u32 = 0x3A1D_4952;
    /// The top add whose output the top-tree control flips (level 3).
    const TOP_CTRL_ADD: usize = 10;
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

    impl MftStats {
        fn line(&self) -> String {
            format!(
                "ms(levels {:.1} ragged {:.1} deep {:.1} total {:.1}) bytes(dev {} need {} used {} held {}) \
                 k {} rounds {} absorbs {} squeezes {} scrub {}/{}",
                self.ms_levels,
                self.ms_ragged,
                self.ms_deep,
                self.ms_total,
                self.dev_b,
                self.need_b,
                self.used_b,
                self.held_b,
                self.k,
                self.rounds,
                self.absorbs,
                self.squeezes,
                self.scrubbed,
                self.scrub_fail
            )
        }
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

    fn flip_low(x: u64) -> u64 {
        if x ^ 1 < P { x ^ 1 } else { x ^ 2 }
    }

    fn median(mut xs: Vec<f64>) -> f64 {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if xs.is_empty() { 0.0 } else { xs[xs.len() / 2] }
    }

    fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8).min(64);
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        let chunk = n.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, slot) in out.chunks_mut(chunk).enumerate() {
                let f = &f;
                s.spawn(move || {
                    for (i, o) in slot.iter_mut().enumerate() {
                        *o = Some(f(ci * chunk + i));
                    }
                });
            }
        });
        out.into_iter().map(|x| x.expect("filled")).collect()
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
        fn reset(&self) {
            self.peak.store(dev_used(), Ordering::Relaxed);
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

    // ---- Witness rows (host, synthetic SplitMix weights and integer gradients)

    /// The 57 PubST scales of the header, -9 to 126 (wv7 reads 126).
    fn pub_scales() -> [i32; f8::N_SCALES] {
        std::array::from_fn(|i| -9 + ((135 * i + 28) / 56) as i32)
    }

    /// s_T of tile t of chunk k: the public PubST column (0 off the real tiles).
    fn tile_st(pb: &Pub, k: usize, t: usize) -> i32 {
        pb.pst.column.get(v::ST_SLICE as usize * k + t).map_or(0, |&s| s as i32)
    }

    fn row_key(k: usize, x: usize) -> u64 {
        (((k as u64) << 32) | x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
        let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
        let s = if signed { r.below(2) as u32 } else { 0 };
        (s << 31) | (e << 23) | r.below(1 << 23) as u32
    }

    /// The signed integer of a cast-in field word.
    fn n_of(w: u64) -> i64 {
        if w < 1 << 62 { w as i64 } else { -((P - w) as i64) }
    }

    /// The 9 FLOOR blocks: SplitMix exponents in the floor slots (head x0 in
    /// [-84, -51], every other slot in [-37, -21], so each e_G lies in
    /// [-93, -60]); the gain pair slots stay 0.
    struct Floors {
        vals: Wiped<i32>,
        words: Wiped<u64>,
    }

    fn gen_floors(seed: u64) -> Floors {
        let fl = v::FL_BLK as usize;
        let mut vals = Wiped(vec![0i32; v::N_FLOOR_BLK * fl]);
        for b in 0..v::N_FLOOR_BLK {
            let mut rng = SplitMix(seed ^ 0xF100_A5E9_7C3B_D211 ^ ((b as u64) << 40));
            for (off, log) in v::floor_slots(b) {
                let (lo, span) = if b == v::HEAD_BLK && off == v::HA_X0 { (-84, 34) } else { (-37, 17) };
                for i in 0..1usize << log {
                    vals[b * fl + off as usize + i] = lo + rng.below(span) as i32;
                }
            }
        }
        let words = Wiped(vals.iter().map(|&x| v::word_i(i64::from(x))).collect());
        Floors { vals, words }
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

    /// N at e_G: 1/1024 zero, 1/1024 (e_G <= -70) +-(2^62 - 1), else a random
    /// sign and bit length in [max(20, -31 - e_G), min(62, -8 - e_G)], so the
    /// FP32 cast lies in [2^-32, 2^-8).
    fn draw_n(rng: &mut SplitMix, e_g: i32) -> Res<i64> {
        let (lo, hi) = ((-31 - e_g).max(20), (-8 - e_g).min(62));
        if hi < lo {
            return Err(format!("e_G = {e_g} leaves no bit length"));
        }
        let u = rng.below(1024);
        let sign = if rng.below(2) == 0 { 1 } else { -1 };
        if u == 0 {
            return Ok(0);
        }
        if u == 1 && e_g <= -70 {
            return Ok(sign * LIM);
        }
        let b = (lo + rng.below((hi - lo + 1) as u64) as i32) as u32;
        Ok(sign * ((1i64 << (b - 1)) | rng.below(1u64 << (b - 1)) as i64))
    }

    /// Row x of chunk k: the integer gradient legs at their e_G, then w, m, v
    /// (the first draw; the device check covers every row). Chunk 18 gains:
    /// w = 1.0, m = v = 0, N = 0, no decay; padding rows all 0.
    fn draw_row(pb: &Pub, fl: &[i32], k: usize, x: usize, seed: u64) -> Res<B3ParamIn> {
        let geo = chunk_geo(k);
        let zero = GradInt { n: 0, e_g: 0 };
        let tied = geo.kind == 2;
        if x >= geo.n_train() {
            let w = if x < geo.n_real { r::ONE } else { 0 };
            return Ok(B3ParamIn { w, m: 0, v: 0, g: zero, g_scat: tied.then_some(zero), dmask: false });
        }
        let mut rng = SplitMix(seed ^ row_key(k, x));
        let mut leg = |scat: bool| -> Res<GradInt> {
            let e_g = row_eg(pb, fl, k, x, scat);
            Ok(GradInt { n: v::word_i(draw_n(&mut rng, e_g).map_err(|e| format!("chunk {k} row {x}: {e}"))?), e_g })
        };
        let g = leg(false)?;
        let g_scat = if tied { Some(leg(true)?) } else { None };
        let s = tile_st(pb, k, x >> geo.tile_shift);
        let ehi = (135 - s).clamp(1, 254) as u32;
        let mut w = rw(&mut rng, (121 - s).clamp(1, 254) as u32, ehi, true);
        // A17: a top-binade word keeps g = ex + [mt > 0x600000] at 135 - s_T
        if (w >> 23) & 0xFF == ehi {
            w = (w & !0x7F_FFFF) | ((w & 0x7F_FFFF) % (a17a::A17_MAN_175 + 1));
        }
        let (m, vv) = (rw(&mut rng, 95, 118, true), rw(&mut rng, 70, 105, false));
        Ok(B3ParamIn { w, m, v: vv, g, g_scat, dmask: true })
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

    /// CPU only: the first draws of sample rows packed at c = 0.48 with kids
    /// +0: refusals by reason, the e_G range and the |N| bit lengths.
    fn probe_witness(seed: u64, step_t: u32) -> Res<()> {
        let [lr_, wd, b1, b2, eps] = v::RECIPE_BITS;
        let hyper = r::adam_hyper(step_t, lr_, wd, b1, b2, eps).map_err(|e| format!("hyper: {e:?}"))?;
        let pb = v::build_pub(step_t, TvOptLeanHyper::from_device_words(&hyper.words())?.words(), &pub_scales())?;
        let fl = gen_floors(seed);
        let st = StepIn { hyper, c: 0x3EF5_C28F, s_t: 0 };
        for k in [0usize, 4, 16, GAIN_CHUNK] {
            let geo = chunk_geo(k);
            let mut xs: Vec<usize> = (0..4096).map(|i| (i * 977 + 13) % geo.n_train()).collect();
            if k == GAIN_CHUNK {
                xs.extend((0..512).map(|i| geo.n_train() + (i * 7) % (geo.n_real - geo.n_train())));
            }
            let t = Instant::now();
            let res = par_map(xs.len(), |i| -> Res<(i32, u32, Option<String>)> {
                let x = xs[i];
                let p = draw_row(&pb, &fl.vals, k, x, seed)?;
                let stx = StepIn { s_t: tile_st(&pb, k, x >> geo.tile_shift), ..st };
                let why = lr::pack_b3_record(&p, (0, 0), &stx).err().map(|e| format!("{e:?}"));
                Ok((p.g.e_g, 64 - n_of(p.g.n).unsigned_abs().leading_zeros(), why))
            });
            let wall = t.elapsed().as_secs_f64();
            let (mut reasons, mut fails) = (std::collections::BTreeMap::<String, u64>::new(), 0u64);
            let (mut eg, mut bits) = ((i32::MAX, i32::MIN), [0u64; 5]);
            for r in res {
                let (e, b, why) = r?;
                eg = (eg.0.min(e), eg.1.max(e));
                bits[[0u32, 54, 60, 61].iter().position(|&h| b <= h).unwrap_or(4)] += 1;
                if let Some(w) = why {
                    fails += 1;
                    *reasons.entry(w.chars().take(60).collect()).or_default() += 1;
                }
            }
            let mut top: Vec<_> = reasons.into_iter().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1));
            top.truncate(6);
            println!(
                "TV_OPT19_PROBE chunk={k} rows={} fails={fails} e_G=[{}, {}] nbits[0,<=54,<=60,61,62]={bits:?} \
                 wall_s={wall:.3} reasons={top:?}",
                xs.len(),
                eg.0,
                eg.1,
            );
        }
        Ok(())
    }

    /// The circuit atoms of 1 record: cells, bridges (the tied embedding adds
    /// the scatter integer last), scalars, then the 4 A17 atoms.
    fn row_atoms(kd: &Kind, rec: &LeanParamRecord, k: usize, x: usize, a17: [u64; 4]) -> Res<Vec<u64>> {
        let a = &rec.atoms;
        let mut vals = rec.cells.clone();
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
    fn atoms_of(pb: &Pub, w: &Wit, k: usize, x: usize, p: &B3ParamIn, kd2: (u32, u32)) -> Res<Vec<u64>> {
        let geo = chunk_geo(k);
        let stx = StepIn { s_t: tile_st(pb, k, x >> geo.tile_shift), ..w.st };
        let rec = lr::pack_b3_record(p, kd2, &stx).map_err(|e| format!("chunk {k} row {x}: {e:?}"))?;
        row_atoms(&pb.kinds[geo.kind], &rec, k, x, a17_atoms(w, k, x, p.w)?)
    }

    fn gates_off(circ: &OptLeanCircuit, x: usize, vals: &[u64]) -> Vec<usize> {
        let at = |a: usize| B::from(vals[a]);
        circ.gates
            .iter()
            .enumerate()
            .filter(|(_, g)| circ.sel_on(g.sel, x) && !g.poly.eval(&at).is_zero())
            .map(|(i, _)| i)
            .collect()
    }

    fn leaves_off(circ: &OptLeanCircuit, x: usize, vals: &[u64]) -> usize {
        circ.row_leaves(x, &|a| B::from(vals[a])).iter().filter(|l| !l.0).count()
    }

    /// The C_k cell of atom `a` on row `x`.
    fn cell_of(kd: &Kind, a: usize, x: usize) -> usize {
        let s = kd.circ.atoms[a];
        (s.offset + ((x as u64) >> (kd.log - s.log_size))) as usize
    }

    /// The `|N| = 2^62` wrap of an honest `N = 2^62 - 1` row: the CastIn
    /// front and core rebuilt for 2^62 with the honest output (e, f, h) and
    /// BR_G = 2^62; every gate holds, the top limb leaves Range(14).
    fn wrap_vals(kd: &Kind, honest: &[u64], e_g: i32) -> Res<Vec<u64>> {
        let lim = 1u64 << 62;
        let m24 = (1u64 << 24) - 1;
        let e_out = v::word_i(i64::from(e_g) + 150 + 39);
        let at = kd.eg;
        if honest[kd.form.bridge_atom(BR_G)] != LIM as u64 || honest[at + 27..at + 30] != [e_out, 0, 1] {
            return Err("the wrap row is not an honest N = 2^62 - 1 cast at its e_G".into());
        }
        let inv = canon(B::from(lim).inverse().ok_or("2^62 has no inverse")?);
        let front = [0, lim, 0, 0, 0, inv];
        let core = [39, (1u64 << 38) - 1, 1, 1 << 23, 0, 1, 0, 0, 1, 0, 0, 0, 0, m24, (1 << 14) - 1, 0, 0, 0, 0, 0, e_out, 0, 1];
        let mut a = honest.to_vec();
        a[at + 1..at + 7].copy_from_slice(&front);
        a[at + 7..at + 30].copy_from_slice(&core);
        a[kd.form.bridge_atom(BR_G)] = lim;
        Ok(a)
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
        /// Trainable legs: N = 0, |N| = 2^62 - 1, |N| >= 2^55, all.
        legs: [usize; 4],
        /// Host twin for the CPU checks: per chunk and tile, the A17 amax key
        /// and its first row in the tile.
        a17t: Vec<Vec<(u32, usize)>>,
        fix: A17Fix,
    }

    /// The planted A17 control rows (public positions of synthetic words).
    #[derive(Clone, Copy, Debug)]
    struct A17Fix {
        /// Chunk and tile with rows: the first max, its duplicate, max - 1.
        k: usize,
        t: usize,
        rows: [usize; 3],
        /// A tensor with 1 tile (T_ST slot `low_slot`) of g = g_max - 1.
        tensor: usize,
        low_slot: usize,
    }

    /// Plants the A17 control rows of [`A17Fix`] in the drawn words; the
    /// amax key of the chunk tile keeps its binade and up bit at +-1.
    fn plant_a17(pb: &Pub, rows: &mut [Wiped<B3ParamIn>]) -> Res<A17Fix> {
        let k = A17_CTRL_CHUNK;
        let geo = chunk_geo(k);
        let ts = geo.tile_shift as usize;
        let edge = |m: u32| [0, a17a::A17_MAN_175, a17a::A17_MAN_175 + 1, 0x7F_FFFF].contains(&m);
        let first_max = |r: &[B3ParamIn]| {
            r.iter().enumerate().fold((0u32, 0usize), |b, (i, p)| if a17a::a17_key(p.w) > b.0 { (a17a::a17_key(p.w), i) } else { b })
        };
        let (t, key, arg) = (1..1usize << geo.top_bits)
            .map(|t| (t, first_max(&rows[k][t << ts..(t + 1) << ts])))
            .find(|&(_, (key, arg))| arg >= 2 && !edge(key & 0x7F_FFFF))
            .map(|(t, (key, arg))| (t, key, arg))
            .ok_or("A17 fixture: no tile of the control chunk fits")?;
        let x0 = t << ts;
        let set = |p: &mut B3ParamIn, key: u32| p.w = (p.w & 0x8000_0000) | key;
        set(&mut rows[k][x0 + 1], key);
        set(&mut rows[k][x0], key - 1);
        let fix_rows = [x0 + 1, x0 + arg, x0];

        let tiles = a17a::a17_tensor_tiles(&pb.ot.tile_map)?;
        let st = v::ST_SLICE as usize;
        let free = |slot: usize| slot % st != 0 && ![k, WRAP_CHUNK, GAIN_CHUNK].contains(&(slot / st));
        let (tensor, low_slot, s) = tiles
            .iter()
            .enumerate()
            .filter(|(i, v)| v.len() >= 2 && (f8::ST_MIN + 1..f8::ST_MAX - 1).contains(&i64::from(pb.pst.scales[*i])))
            .find_map(|(i, v)| v.iter().rev().copied().find(|&sl| free(sl)).map(|sl| (i, sl, pb.pst.scales[i])))
            .ok_or("A17 fixture: no tensor fits")?;
        let (kk, tt) = (low_slot / st, low_slot % st);
        let g2 = chunk_geo(kk);
        let ehi = (135 - s) as u32;
        let mut hit = 0usize;
        for x in tt << g2.tile_shift..((tt + 1) << g2.tile_shift).min(g2.n_train()) {
            let p = &mut rows[kk][x];
            if (p.w >> 23) & 0xFF >= ehi - 1 {
                p.w = (p.w & 0x8000_0000) | ((ehi - 1) << 23) | ((p.w & 0x7F_FFFF) % (a17a::A17_MAN_175 + 1));
                hit += 1;
            }
        }
        if hit == 0 {
            return Err(format!("A17 fixture: tile {tt} of chunk {kk} has no word near 2^{ehi}"));
        }
        Ok(A17Fix { k, t, rows: fix_rows, tensor, low_slot })
    }

    /// Per chunk and tile: the A17 amax key and its first row in the tile.
    fn a17_tiles(rows: &[Wiped<B3ParamIn>]) -> Vec<Vec<(u32, usize)>> {
        (0..N_CHUNKS)
            .map(|k| {
                let geo = chunk_geo(k);
                let first_max = |t: &[B3ParamIn]| {
                    t.iter().enumerate().fold((0u32, 0usize), |b, (i, p)| if a17a::a17_key(p.w) > b.0 { (a17a::a17_key(p.w), i) } else { b })
                };
                rows[k].chunks(1 << (geo.log - geo.top_bits)).map(first_max).collect()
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
        for (t, c) in cells.iter().enumerate() {
            for (j, &x) in c.iter().enumerate() {
                out[j * n + t] = x;
            }
        }
        Ok(out)
    }

    /// An A17 control: the forgery, its composed site, its paired mutant and
    /// the forged PubST scales (`None`: the statement's).
    struct A17Ctrl {
        name: String,
        forge: Forge,
        want: String,
        mutant: v::A17Mut,
        scales: Option<[i32; f8::N_SCALES]>,
        diag: String,
    }

    /// The A17 cells of tile t of chunk k with amax key `amax` and sel values
    /// `sel` (row, value; 0 elsewhere): the C_k cells off the honest pack and
    /// the forged (row, sel, gap_lo, gap_hi, amax) of every tile row.
    #[allow(clippy::type_complexity)]
    fn a17_tile_forge(w: &Wit, k: usize, t: usize, amax: u32, sel: &[(usize, u64)]) -> Res<(Vec<(usize, u64)>, Vec<(usize, [u64; 4])>)> {
        let geo = chunk_geo(k);
        let ts = geo.tile_shift as usize;
        let [cs, cl, ch, ca] = v::a17_cols(&geo).map(|c| c as usize);
        let (mut cells, mut rows) = (Vec::new(), Vec::with_capacity(1 << ts));
        for x in t << ts..(t + 1) << ts {
            let word = w.rows[k][x].w;
            let h = a17_atoms(w, k, x, word)?;
            let c = a17a::pack_a17_row(word, amax, false);
            let s = sel.iter().find(|p| p.0 == x).map_or(0, |p| p.1);
            let f = [s, c.gap_lo, c.gap_hi, u64::from(amax)];
            for (j, col) in [cs, cl, ch].into_iter().enumerate() {
                if f[j] != h[j] {
                    cells.push((col + x, f[j]));
                }
            }
            rows.push((x, f));
        }
        if amax != w.a17t[k][t].0 {
            cells.push((ca + t, u64::from(amax)));
        }
        Ok((cells, rows))
    }

    /// The A17 O_tail cells at T_ST column `st` with slot keys `keys` and sel
    /// values `sel` (slot, value) forged: the cells off the pack of the honest
    /// keys (absolute, value), and every forged slot row.
    #[allow(clippy::type_complexity)]
    fn a17_ot_forge(
        pb: &Pub,
        w: &Wit,
        st: &[i64],
        keys: &[(usize, u32)],
        sel: &[(usize, u64)],
    ) -> Res<(Vec<(u64, u64)>, Vec<[u64; a17a::A17_OT_CELLS]>)> {
        let hk = a17_slot_keys(&w.a17t);
        let mut fk = hk.clone();
        for &(s, key) in keys {
            fk[s] = key;
        }
        let (map, g) = (&pb.ot.tile_map, a17a::A17_GRAIN_D32);
        let h = a17a::pack_a17_otail(&hk, st, map, g)?;
        let mut f = a17a::pack_a17_otail(&fk, st, map, g)?;
        for &(s, x) in sel {
            f[s][a17a::OTC_SEL] = x;
        }
        let mut out = Vec::new();
        for s in 0..a17a::A17_OT_ROWS {
            for c in 0..a17a::A17_OT_CELLS {
                if f[s][c] != h[s][c] {
                    out.push((a17a::a17_ot_col(c) + s as u64, f[s][c]));
                }
            }
        }
        Ok((out, f))
    }

    /// The first A17 O_tail check the forged slot rows fail, then the tensor sums.
    fn a17_ot_site(pb: &Pub, cells: &[[u64; a17a::A17_OT_CELLS]]) -> &'static str {
        match pb.ot.a17.check_all(cells, &pb.pst.column) {
            Err(e) => e.name,
            Ok(_) if a17a::verify_a17_tensor_sums(cells, &pb.ot.tile_map).is_err() => a17a::NAME_A17_OT_SUM,
            Ok(_) => "none",
        }
    }

    /// Chunk and row of flat row `i` over all 19 chunks (padding rows last).
    fn flat_row(i: usize) -> (usize, usize) {
        v::chunk_of_flat(i as u64)
    }

    /// The integer gradients first (e_G from the FLOOR blocks), their FP32
    /// words, the A10 clip word on the GPU (against the CPU tree and tail),
    /// then w, m, v; sampled rows must pack on the CPU.
    fn gen_witness(pb: &Pub, seed: u64) -> Res<Wit> {
        let [lr_, wd, b1, b2, eps] = v::RECIPE_BITS;
        let hyper = r::adam_hyper(pb.step_t, lr_, wd, b1, b2, eps).map_err(|e| format!("hyper: {e:?}"))?;
        if TvOptLeanHyper::from_device_words(&hyper.words())?.words() != pb.hyper {
            return Err(format!("witness hyper words differ from the statement at step_t {}", pb.step_t));
        }
        let floors = gen_floors(seed);
        let t = Instant::now();
        let ps = par_map(TOTAL_ROWS, |i| {
            let (k, x) = flat_row(i);
            draw_row(pb, &floors.vals, k, x, seed)
        });
        let mut it = ps.into_iter();
        let mut rows = Vec::with_capacity(N_CHUNKS);
        for k in 0..N_CHUNKS {
            rows.push(Wiped(it.by_ref().take(chunk_geo(k).rows()).collect::<Res<Vec<_>>>()?));
        }
        if it.next().is_some() || rows.iter().map(|r| r.len()).sum::<usize>() != TOTAL_ROWS {
            return Err("the 19 chunks do not cover the flat rows".into());
        }
        let fix = plant_a17(pb, &mut rows)?;
        let draw_ms = ms(t);
        let t = Instant::now();
        let flat = Wiped(
            par_map(LLAMA_NANO_8M_PARAMS, |i| {
                let (k, x) = flat_row(i);
                g_word(&rows[k][x]).map_err(|e| format!("chunk {k} row {x}: {e}"))
            })
            .into_iter()
            .collect::<Res<Vec<u32>>>()?,
        );
        let mut g_flat = DevSlice::<u32>::alloc(flat.len(), true)?;
        g_flat.upload_prefix(&flat)?;
        let g_ms = ms(t);
        let t = Instant::now();
        let a10 = a10_clip(&g_flat, flat.len(), &AdamRecipe::NANO, StepTamper::None)?;
        let a10_ms = ms(t);
        if a10.report.refused != 0 {
            return Err(format!("A10 refused {} records", a10.report.refused));
        }
        let c_word = read_u32(a10.clip.as_ptr())?;
        if read_u32(a10.verified.as_ptr())? != c_word {
            return Err("A10 prover and verifier clip words differ".into());
        }
        let t = Instant::now();
        let nu = r::sq_tree_sum(&flat, r::NORM_TREE_LOG).map_err(|e| format!("CPU norm tree: {e:?}"))?;
        let ct = r::clip_tail(nu, AdamRecipe::NANO.max_norm, AdamRecipe::NANO.clip_eps)
            .map_err(|e| format!("CPU clip tail: {e:?}"))?;
        if ct.c != c_word {
            return Err("the GPU clip word differs from the CPU norm tree and tail".into());
        }
        let cpu_ms = ms(t);
        let st = StepIn { hyper, c: c_word, s_t: 0 };
        let t = Instant::now();
        let mut sampled = 0usize;
        for i in (0..TOTAL_ROWS).step_by(4099) {
            let (k, x) = flat_row(i);
            let stx = StepIn { s_t: tile_st(pb, k, x >> chunk_geo(k).tile_shift), ..st };
            lr::pack_b3_record(&rows[k][x], (0, 0), &stx).map_err(|e| format!("chunk {k} row {x} does not pack: {e:?}"))?;
            sampled += 1;
        }
        let mut legs = [0usize; 4];
        for p in rows.iter().flat_map(|r| r.iter()).filter(|p| p.dmask) {
            for g in std::iter::once(p.g).chain(p.g_scat) {
                let n = n_of(g.n).unsigned_abs();
                legs[0] += usize::from(n == 0);
                legs[1] += usize::from(n == LIM as u64);
                legs[2] += usize::from(n >= 1 << 55);
                legs[3] += 1;
            }
        }
        println!(
            "TV_OPT19_WITNESS_STAGE draw_ms={draw_ms:.0} g_ms={g_ms:.0} a10_ms={a10_ms:.0} cpu_tree_ms={cpu_ms:.0} \
             cpu_pack_rows={sampled} cpu_pack_ms={:.0} legs[N=0,edge,>=2^55,all]={legs:?}",
            ms(t)
        );
        if legs[1] == 0 || legs[2] == 0 {
            return Err(format!("the witness misses the edge or large-N rows: {legs:?}"));
        }
        let a17t = a17_tiles(&rows);
        a17a::verify_a17_otail(&a17_slot_keys(&a17t), &pb.pst.scales, &pb.ot.tile_map)
            .map_err(|e| format!("the witness breaks the A17 rule of the PubST scales: {e}"))?;
        Ok(Wit { rows, st, c_word, nu, a10_records: a10.report.records, g_flat, floors, legs, a17t, fix })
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
            lr::pack_b3_record(p, kids, &st).map(|x| Wiped(x.cells)).map_err(|e| format!("A10 top record: {e:?}"))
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

    /// A clip word 1 ulp from `c`, still a normal in (0, 1].
    fn forged_c(c: u32) -> u32 {
        if c == r::ONE { r::ONE - 1 } else { c ^ 1 }
    }

    /// The O_tail home of tie scalar `sc`.
    fn tie_home(sc: usize) -> Res<u64> {
        v::TIE_SCALARS.iter().position(|&s| s == sc).map(|j| v::T_SCAL + j as u64).ok_or_else(|| "tie home".into())
    }

    /// The O_tail cells (c, c_e, c_f) of clip word `c`.
    fn c_cells(c: u32) -> Res<Wiped<(u64, u64)>> {
        let homes = [tie_home(SC_C)?, tie_home(SC_CE)?, tie_home(SC_CF)?];
        Ok(Wiped(vec![(homes[0], u64::from(c)), (homes[1], u64::from(c >> 23)), (homes[2], u64::from(c & 0x7F_FFFF))]))
    }

    /// The scalar blocks of every chunk with clip word `c`.
    fn scal_with_c(scal: &[Wiped<u64>], c: u32) -> Vec<Wiped<u64>> {
        scal.iter()
            .map(|s| {
                let mut f = Wiped(s.to_vec());
                f[SC_C] = u64::from(c);
                f[SC_CE] = u64::from(c >> 23);
                f[SC_CF] = u64::from(c & 0x7F_FFFF);
                f
            })
            .collect()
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

    /// Rows of the O_tail checks with a gate off, with a leaf off the table,
    /// and the first refusal in check order.
    fn ot_scan(cx: &Ctx, st: &[u64], over: &[(u64, u64)]) -> Res<(usize, usize, String)> {
        let ck = &cx.pb.ot.checks;
        let (mut rows_g, mut rows_l, mut first) = (0usize, 0usize, None);
        for x in 0..v::OT_N {
            let vals = ot_row(cx, st, over, x)?;
            let at = |a: usize| vals[a];
            let (mut g_off, mut l_off) = (false, false);
            for item in &ck.order {
                let why = match *item {
                    CheckItem::Gate(i) if cx.pb.ot.gate_live(i, x) && !ck.gates[i].poly.eval(&at).is_zero() => {
                        g_off = true;
                        let g = &ck.gates[i];
                        format!("row {x} gate {i} ({:?} {:?} ref {})", g.op, g.fam, g.ref_index)
                    }
                    CheckItem::Lookup(j) if !ck.lookups[j].check(&at, false).0 => {
                        l_off = true;
                        let l = &ck.lookups[j];
                        format!("row {x} leaf {j} ({:?} {:?} ref {})", l.op, l.kind, l.ref_index)
                    }
                    _ => continue,
                };
                if first.is_none() {
                    first = Some(why);
                }
            }
            rows_g += usize::from(g_off);
            rows_l += usize::from(l_off);
        }
        Ok((rows_g, rows_l, first.unwrap_or_else(|| "none".into())))
    }

    /// The C_k cells where the forged atoms `f` differ from `h` on row x.
    fn diff_cells(kd: &Kind, x: usize, h: &[u64], f: &[u64]) -> Vec<(usize, u64)> {
        (0..h.len()).filter(|&i| h[i] != f[i]).map(|i| (cell_of(kd, i, x), f[i])).collect()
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
                    let rec = lr::pack_b3_record(p, kids(&heap, x), &stx).map_err(|e| format!("chunk {k} row {x}: {e:?}"))?;
                    let a = row_atoms(kd, &rec, k, x, a17_atoms(w, k, x, p.w)?)?;
                    cnt[2] += kd.circ.check_row(x, &|i| B::from(a[i])).map_err(|e| format!("chunk {k} row {x}: {e:?}"))?;
                    for (j, &c) in rec.cells.iter().enumerate() {
                        let got = cols.read_secret_for_gate_test(j * n + x)?;
                        if got != c {
                            return Err(format!("chunk {k} row {x} cell {j}: device {got}, CPU {c}"));
                        }
                    }
                    for b in 0..kd.form.n_bridge() {
                        let (got, want) = (br.read_secret_for_gate_test(b * n + x)?, a[kd.form.bridge_atom(b)]);
                        if got != want {
                            return Err(format!("chunk {k} row {x} bridge {b}: device {got}, CPU {want}"));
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

    /// The first N = 2^62 - 1 row of chunk 16 whose 2^62 wrap holds every
    /// gate and leaves a leaf off; returns the row, its forged cells and a note.
    fn find_wrap(pb: &Pub, w: &Wit, heap: &[u32]) -> Res<(usize, Vec<(usize, u64)>, String)> {
        let kd = &pb.kinds[chunk_geo(WRAP_CHUNK).kind];
        for x in 1..chunk_geo(WRAP_CHUNK).n_train() {
            let p = &w.rows[WRAP_CHUNK][x];
            if p.g.n != LIM as u64 {
                continue;
            }
            let h = atoms_of(pb, w, WRAP_CHUNK, x, p, kids(heap, x))?;
            let f = wrap_vals(kd, &h, p.g.e_g)?;
            let (go, lo) = (gates_off(&kd.circ, x, &f).len(), leaves_off(&kd.circ, x, &f));
            if go == 0 && lo > 0 {
                let cells = diff_cells(kd, x, &h, &f);
                let d = format!(
                    "wrap chunk={WRAP_CHUNK} row={x} e_G={} N=2^62 (honest 2^62-1) cells={} cpu_gates_off=0 cpu_leaves_off={lo}",
                    p.g.e_g,
                    cells.len()
                );
                return Ok((x, cells, d));
            }
        }
        Err("no N = 2^62 - 1 row of chunk 16 holds every gate under the 2^62 wrap".into())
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

        /// The per-tile s_T of every chunk from the PubST column of `pb`.
        fn set_tiles(&mut self, pb: &Pub) -> Res<()> {
            for (k, c) in self.ch.iter_mut().enumerate() {
                let geo = chunk_geo(k);
                let nt = ((geo.rows() - 1) >> geo.tile_shift) + 1;
                c.tiles = upload(Wiped((0..nt).map(|t| tile_st(pb, k, t)).collect()), true)?;
            }
            Ok(())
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
        /// The BR14 stand-in under oracle 6: each chunk's g (and g_scat) at
        /// the B3 region, zero elsewhere.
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

    /// The T_ST words of the 2^11 slots from the chunk scalars.
    fn st_words(scal: &[Wiped<u64>]) -> Wiped<u64> {
        let mut st = Wiped(vec![0u64; v::OT_N]);
        for (k, s) in scal.iter().enumerate() {
            let n = 1usize << chunk_geo(k).top_bits;
            let at = v::ST_SLICE as usize * k;
            st[at..at + n].copy_from_slice(&s[v::ST_SLICE as usize..v::ST_SLICE as usize + n]);
        }
        st
    }

    /// A control context on `pb` (a paired mutant or forged scales) over the
    /// witness `w`; the A10 top cells and root slots are those of `base`.
    fn ctx_of(pb: Pub, base: &Ctx, w: &Wit) -> Res<Ctx> {
        let host = |kd: &Kind| Kc2HostStatement::from_opt_lean_csr(&kd.circ.csr(), &kd.st);
        let hosts = [host(&pb.kinds[0])?, host(&pb.kinds[1])?, host(&pb.kinds[2])?];
        let desc = |kd: &Kind| RgDesc::compile_form(&v::fold_lookups(kd)?, kd.form);
        let descs = [desc(&pb.kinds[0])?, desc(&pb.kinds[1])?, desc(&pb.kinds[2])?];
        let host_ot = Kc2HostStatement::from_opt_lean_csr(&pb.ot.csr()?, &pb.ot.st)?;
        let odesc = RgDesc::compile(&pb.ot.checks.lookups, false)?;
        let scal = (0..N_CHUNKS).map(|k| chunk_scalars(&pb, w, k)).collect::<Res<Vec<_>>>()?;
        let a17ot = a17_otail_twin(&pb, w, &st_words(&scal))?;
        let (top, rootc) = (Wiped(base.top.0.clone()), Wiped(base.rootc.0.clone()));
        Ok(Ctx { pb, hosts, descs, host_ot, odesc, hyper: base.hyper, geoms: base.geoms, scal, top, rootc, a17ot })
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

    /// The signed T_ST of each field word.
    fn st_of_words(st: &[u64]) -> Vec<i64> {
        st.iter().map(|&x| if x > P / 2 { -((P - x) as i64) } else { x as i64 }).collect()
    }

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
                    return Err(format!("A17 chunk {k} tile {t}: device amax {got:?}, CPU {key}"));
                }
                n += 2;
                for x in [(t << ts) + arg, t << ts, ((t + 1) << ts) - 1] {
                    let want = a17_atoms(w, k, x, w.rows[k][x].w)?;
                    for (j, c) in [sel, lo, hi].into_iter().enumerate() {
                        let g = bf.cbuf.read_secret_for_gate_test(c + x)?;
                        if g != want[j] {
                            return Err(format!("A17 chunk {k} row {x} cell {j}: device {g}, CPU {}", want[j]));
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
            return Err(format!("A17 O_tail cell {c} slot {t}: device {}, CPU {}", got[i], cx.a17ot[i]));
        }
        Ok(n + m)
    }

    /// Adds the A17 gap limbs of C_k to the 2 gap trees folded with key 0;
    /// `keep`: off-table limbs are kept and counted (a forged witness).
    fn a17_patch(cbuf: &A17DevBuf<u64>, geo: &ChunkGeo, kd: &Kind, l: &mut RgLeavesDev, leaf: bool, keep: bool) -> Res<u64> {
        let cols = v::a17_cols(geo).map(|c| c as usize);
        let [lo, hi] = v::a17_leaf_atoms(kd)?.map(|a| cols[a]);
        let n0 = kd.nlook - a17a::A17_LEAVES;
        if keep {
            return a17_rg_patch_keep_for_gate_test(cbuf, lo, hi, geo.rows(), l, [n0, n0 + 1], leaf);
        }
        a17_rg_patch_dev(cbuf, lo, hi, geo.rows(), l, [n0, n0 + 1], leaf)?;
        Ok(0)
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
    /// node, bridges), scalars, the A17 cells, a forged witness, then masks.
    fn regen(cx: &Ctx, di: &DevIns, bf: &mut Bufs, k: usize, scal: &[u64], mk: &MaskSet, wit: &[(usize, u64)]) -> Res<()> {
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
        for &(at, x) in wit {
            bf.cbuf.write_one(at, x)?;
        }
        h2d(&mut bf.cbuf, mk.zc_lo, &mk.zc)?;
        h2d(&mut bf.cbuf, geo.col(cl.slot) as usize, &mk.slot)?;
        Ok(())
    }

    /// Chunk k's w, m, v into OR14_in, w', m', v' into OR14_out, w8 into MR14
    /// (the embedding also at the unembedding offset), g (and g_scat) into
    /// the BR14 B3 region, its 3 heap root cells into the root slots.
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
        d2d(&mut bf.br14, v::br14_off(&geo, false) as usize, &bf.cbuf, geo.col(br + BR_G) as usize, n)?;
        if geo.kind == 2 {
            d2d(&mut bf.br14, v::br14_off(&geo, true) as usize, &bf.cbuf, geo.col(br + BR_G_SCAT) as usize, n)?;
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

    enum Forge {
        Honest,
        /// Committed C_k cells forged; the rest of the proof on the honest witness.
        CommitOnly(usize, Vec<(usize, u64)>),
        /// C_k cells forged before the RG passes; off-table leaves kept.
        Witness(usize, Vec<(usize, u64)>),
        /// C_k cells forged in the rows the zero-check proves and C_k commits.
        WitnessZc(usize, Vec<(usize, u64)>),
        /// 1 cell of OR14_out, MR14 or O_tail (oracle, cell) flipped before its commit.
        EndOnly(u32, usize),
        /// O_tail cells (absolute, value) forged before the O_tail checks and the commit.
        Otail(Vec<(u64, u64)>),
        /// A17 O_tail cells (absolute, value) written after the A17 pack.
        OtailA17(Vec<(u64, u64)>),
        /// A17 cells of chunk k (after its A17 pack) and of O_tail together.
        A17(usize, Vec<(usize, u64)>, Vec<(u64, u64)>),
        /// OR14_in committed under the O_end seed.
        SeedReuse,
        /// 1 FLOOR cell (index in the 9 blocks, value) forged in the O_tail mirror only.
        FloorMirror(usize, u64),
        /// 1 FLOOR cell forged in both the D_18 stand-in and the O_tail mirror.
        FloorBoth(usize, u64),
        /// 1 clip word in every chunk's records and scalars and in O_tail.
        Clip(u32),
    }

    struct Proved {
        bytes: Vec<u8>,
        split: v::Split,
        ph: Phases,
        pass1_peak: u64,
        peak: u64,
        post_used: u64,
        claims: usize,
        terms: usize,
        digest: [u8; 32],
        or_in: [u8; 32],
        /// Off-table leaves kept: chunk (index, accum, leaf), then O_tail.
        rg_bad: [u64; 6],
        e1: Vec<MftStats>,
        open_err: Option<String>,
        sums_eq: bool,
        self_checks: usize,
    }

    fn prove(cx: &Ctx, w: &Wit, di: &mut DevIns, bf: &mut Bufs, forge: &Forge, vs: &VramSampler) -> Res<Proved> {
        let pb = &cx.pb;
        let p = Params::SETTLED;
        let malicious = !matches!(forge, Forge::Honest);
        let (wit_k, wit_cells): (Option<usize>, &[(usize, u64)]) = match forge {
            Forge::Witness(k, c) | Forge::WitnessZc(k, c) | Forge::A17(k, c, _) => (Some(*k), c),
            _ => (None, &[]),
        };
        let (com_k, com_cells): (Option<usize>, &[(usize, u64)]) = match forge {
            Forge::CommitOnly(k, c) => (Some(*k), c),
            _ => (None, &[]),
        };
        let ot_a17: &[(u64, u64)] = match forge {
            Forge::OtailA17(c) | Forge::A17(_, _, c) => c,
            _ => &[],
        };
        let ot_forged = matches!(forge, Forge::Otail(_) | Forge::OtailA17(_) | Forge::A17(..));
        let mut ph = Phases::default();
        let t_all = Instant::now();

        // the clip word stays on the device: no host read in the proof path
        let t = Instant::now();
        {
            let a10 = a10_clip(&w.g_flat, LLAMA_NANO_8M_PARAMS, &AdamRecipe::NANO, StepTamper::None)?;
            if a10.report.refused != 0 {
                return Err(format!("A10 refused {} records", a10.report.refused));
            }
            copy_u32(di.c.as_mut_ptr(), a10.clip.as_ptr())?;
        }
        let fscal: Vec<Wiped<u64>>;
        let scal: &[Wiped<u64>] = match forge {
            Forge::Clip(c2) => {
                di.c.upload_prefix(&[*c2])?;
                fscal = scal_with_c(&cx.scal, *c2);
                &fscal
            }
            _ => &cx.scal,
        };
        ph.a10 = ms(t);

        let seeds =
            (0..N_CHUNKS + 2).map(|_| GpuSeed::fresh().map_err(|e| format!("seed: {e:?}"))).collect::<Res<Vec<_>>>()?;
        let (seed_in, seed_end) = (&seeds[N_CHUNKS], &seeds[N_CHUNKS + 1]);
        let seed_or_in = if matches!(forge, Forge::SeedReuse) { seed_end } else { seed_in };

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
        let flip = |x: u64| if x == 0 { 1 } else { 0 };
        if let Forge::Otail(cells) = forge {
            for &(at, x) in cells {
                let rel = at.checked_sub(v::T_SCAL).filter(|&r| r < small.len() as u64);
                *small.get_mut(rel.ok_or(format!("O_tail forge cell {at} off the small span"))? as usize).ok_or("cell")? = x;
            }
        }
        ph.mask_gen = ms(t);

        let floor_forge = |b: &mut A17DevBuf<u64>, base: usize, d18: bool| -> Res<()> {
            match forge {
                Forge::FloorMirror(i, x) if !d18 => b.write_one(base + i, *x),
                Forge::FloorBoth(i, x) => b.write_one(base + i, *x),
                _ => Ok(()),
            }
        };

        // Pass 1: stream the 19 chunks into their commitments
        let t1 = Instant::now();
        bf.mult.zero()?;
        let [(s5, o5), (s6, o6), (s7, o7)] = v::chunk_shapes();
        let mut idx: Option<(usize, RgLeavesDev)> = None;
        let mut coms_c = Vec::with_capacity(N_CHUNKS);
        let mut coms_d = Vec::with_capacity(N_CHUNKS);
        let (mut root_c, mut root_d) = (Vec::with_capacity(N_CHUNKS), Vec::with_capacity(N_CHUNKS));
        let mut rg_bad = [0u64; 6];
        for k in 0..N_CHUNKS {
            let geo = chunk_geo(k);
            let kd = &pb.kinds[geo.kind];
            let desc = &cx.descs[geo.kind];
            let t = Instant::now();
            regen(cx, di, bf, k, &scal[k], &masks[k], if wit_k == Some(k) { wit_cells } else { &[] })?;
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
                if wit_k == Some(k) {
                    rg_bad[0] += li.index_pass_keep_off_table_for_gate_test(desc, &src, &inp)?;
                } else {
                    li.index_pass(desc, &src, &inp)?;
                }
            }
            rg_bad[0] += a17_patch(&bf.cbuf, &geo, kd, li, false, wit_k == Some(k))?;
            if wit_k == Some(k) {
                rg_bad[1] += bf.mult.accum_keep_off_table_for_gate_test(li, n)?;
            } else {
                bf.mult.accum(li, n)?;
            }
            ph.p1_rg += ms(t);

            let t = Instant::now();
            fill_end_slices(cx, bf, k)?;
            ph.p1_fill += ms(t);
            if com_k == Some(k) {
                for &(at, x) in com_cells {
                    bf.cbuf.write_one(at, x)?;
                }
            }

            let t = Instant::now();
            // SAFETY: C_k and D_k hold 2^log_n canonical cells each.
            let mut c = unsafe { GpuCommitment::commit_device(&seeds[k], bf.cbuf.as_ptr(), s5, v::cfg(o5), &p) }
                .map_err(|e| format!("commit C{k}: {e:?}"))?;
            c.drop_rows().map_err(|e| format!("drop rows C{k}: {e:?}"))?;
            h2d(&mut bf.d[k], 0, &masks[k].d)?;
            if k == GAIN_CHUNK {
                d2d(&mut bf.d[k], v::D_FLOOR as usize, &di.floors, 0, di.floors.len())?;
                floor_forge(&mut bf.d[k], v::D_FLOOR as usize, true)?;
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
        floor_forge(&mut bf.otail, v::T_FLOOR as usize, false)?;
        let st0 = (v::T_ST - v::T_SCAL) as usize;
        a17_otail(pb, bf, &small[st0..st0 + v::OT_N])?;
        for &(at, x) in ot_a17 {
            bf.otail.write_one(at as usize, x)?;
        }
        fill_osrc(bf, &pb.ot)?;
        {
            let mut li = RgLeavesDev::alloc(v::OT_LOOK, v::OT_N as u64, false, true)?;
            let src = RgSource::from_oracle(&bf.osrc, 0, 0, v::OT_N as u64, v::OT_N, false)?;
            let inp = di.ot_inputs();
            if ot_forged {
                rg_bad[3] += li.index_pass_keep_off_table_for_gate_test(&cx.odesc, &src, &inp)?;
                rg_bad[4] += bf.mult.accum_keep_off_table_for_gate_test(&li, v::OT_N)?;
            } else {
                li.index_pass(&cx.odesc, &src, &inp)?;
                bf.mult.accum(&li, v::OT_N)?;
            }
            li.scrub()?;
        }
        d2d(&mut bf.otail, 0, bf.mult.mult(), 0, v::RG_NTAB)?;
        if let Forge::EndOnly(o, at) = forge {
            let b = match *o {
                ORACLE_OPT_OUT => Some(&mut bf.or_out),
                ORACLE_MODEL => Some(&mut bf.mr14),
                ORACLE_TAIL => Some(&mut bf.otail),
                _ => None,
            };
            if let Some(b) = b {
                let x = b.read_secret_for_gate_test(*at)?;
                b.write_one(*at, flip(x))?;
            }
        }
        let [(e5, _), (e6, _), (e8, _), (e9, _), (e10, _), (e15, _)] = v::end_shapes();
        // SAFETY: the 5 proof-end buffers hold their shapes' canonical cells.
        let c_in = unsafe { GpuCommitment::commit_device(seed_or_in, bf.or_in.as_ptr(), e8, v::cfg(ORACLE_OPT_IN), &p) }
            .map_err(|e| format!("commit OR14_in: {e:?}"))?;
        let c_out = unsafe { GpuCommitment::commit_device(seed_end, bf.or_out.as_ptr(), e9, v::cfg(ORACLE_OPT_OUT), &p) }
            .map_err(|e| format!("commit OR14_out: {e:?}"))?;
        let c_mr = unsafe { GpuCommitment::commit_device(seed_end, bf.mr14.as_ptr(), e5, v::cfg(ORACLE_MODEL), &p) }
            .map_err(|e| format!("commit MR14: {e:?}"))?;
        let c_br = unsafe { GpuCommitment::commit_device(seed_end, bf.br14.as_ptr(), e6, v::cfg(ORACLE_BOUNDARY), &p) }
            .map_err(|e| format!("commit BR14: {e:?}"))?;
        let c_tail = unsafe { GpuCommitment::commit_device(seed_end, bf.otail.as_ptr(), e10, v::cfg(ORACLE_TAIL), &p) }
            .map_err(|e| format!("commit O_tail: {e:?}"))?;
        ph.p1_end = ms(t);
        ph.pass1 = ms(t1);
        let pass1_peak = vs.peak();

        // every root, then (gamma, beta, mu) and the tie challenges
        let mut ch = v::chain(pb, v::COND_FLAGS);
        let roots6 = [c_mr.root(), c_br.root(), c_in.root(), c_out.root(), c_tail.root(), [0u8; 32]];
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
        let mut open_err = None;
        let (mut claims_n, mut terms_n, mut self_checks) = (0usize, 0usize, 0usize);
        for k in 0..N_CHUNKS {
            let geo = chunk_geo(k);
            let kd = &pb.kinds[geo.kind];
            let desc = &cx.descs[geo.kind];
            let t = Instant::now();
            regen(cx, di, bf, k, &scal[k], &masks[k], if wit_k == Some(k) { wit_cells } else { &[] })?;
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
                if wit_k == Some(k) {
                    rg_bad[2] += lo.leaf_pass_keep_off_table_for_gate_test(desc, &rch, &src, &inp)?;
                } else {
                    lo.leaf_pass(desc, &rch, &src, &inp)?;
                }
            }
            rg_bad[2] += a17_patch(&bf.cbuf, &geo, kd, lo, true, wit_k == Some(k))?;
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
                if !malicious {
                    cls.extend(v::copy_claims(kd, &geo, &tc));
                    cls.push(tc.sel[k].clone());
                }
                let got = eval_claims(&mut bf.ol, &cls, &src)?;
                let n_copy = got.len().saturating_sub(2 + nb + usize::from(!malicious));
                for (i, x) in got[2 + nb..2 + nb + n_copy].iter().enumerate() {
                    if !x.is_zero() {
                        return Err(format!("chunk {k}: heap copy tie {i} does not hold on C_k"));
                    }
                    self_checks += 1;
                }
                if !malicious {
                    if got[got.len() - 1] != tc.sel[k].value {
                        return Err(format!("chunk {k}: an A17 tile sel sum is off 1 on C_k"));
                    }
                    self_checks += 1;
                }
                (got[0], got[1], got[2..2 + nb].to_vec())
            };
            if !malicious {
                let (r0, r1) = ((v::T_ROOT - v::T_SCAL) as usize, (v::T_ROOT + v::ROOT_SPAN - v::T_SCAL) as usize);
                let end = Src {
                    dev: vec![
                        (ORACLE_OPT_IN, &bf.or_in),
                        (ORACLE_OPT_OUT, &bf.or_out),
                        (ORACLE_MODEL, &bf.mr14),
                        (ORACLE_TAIL, &bf.otail),
                    ],
                    host: vec![(ORACLE_TAIL, &small[..r0], v::T_SCAL), (ORACLE_TAIL, &small[r1..], v::T_ROOT + v::ROOT_SPAN)],
                };
                if eval_claims(&mut bf.ol, &[v::tie_end(&tc, &geo, E::zero())], &end)?[0] != val {
                    return Err(format!("chunk {k}: tie value of C_k differs from the proof-end oracles"));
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
            if com_k == Some(k) {
                for &(at, x) in com_cells {
                    bf.cbuf.write_one(at, x)?;
                }
            }
            let mut c = coms_c[k].take().ok_or("C_k commitment")?;
            let d = coms_d[k].take().ok_or("D_k commitment")?;
            // SAFETY: C_k holds the committed cells; every write was synced.
            unsafe { c.restore_rows_device(bf.cbuf.as_ptr(), &p) }.map_err(|e| format!("restore C{k}: {e:?}"))?;
            let singles: Vec<Vec<Claim<E>>> = (0..3).map(|_| Vec::new()).collect();
            let c2p = match open_end(&[&c, &d, &mk], &singles, &lin, &p, &mut ch) {
                Ok(b) => b,
                Err(e) if malicious => {
                    open_err.get_or_insert(format!("chunk {k}: {e:?}"));
                    Vec::new()
                }
                Err(e) => return Err(format!("open chunk {k}: {e:?}")),
            };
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
                if ot_forged {
                    rg_bad[5] += lo.leaf_pass_keep_off_table_for_gate_test(&cx.odesc, &rch, &src, &inp)?;
                } else {
                    lo.leaf_pass(&cx.odesc, &rch, &src, &inp)?;
                }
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
        let sums_eq = blinded == ot.blinded_sum;
        if !sums_eq && !malicious {
            return Err("honest prover: blinded sum over 19 chunks != sum of the table".into());
        }

        let t = Instant::now();
        let me = GpuCommitment::commit_end_mask_ext(seed_end, v::E_ELL, &p).map_err(|e| format!("O_end mask: {e:?}"))?;
        if me.public().cfg != v::cfg(ORACLE_END_MASK_EXT) || me.public().shape != e15 {
            return Err(format!("O_end mask commitment {:?}", me.public()));
        }
        v::absorb_mask_root(&mut ch, &me.root());
        let ec = v::squeeze_end(&mut ch, pb)?;
        let claims = v::end_claims(pb, &tc, &bc, &ec, &ot, &oz, &oo, &vals, &bvals);
        if !malicious {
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
            let ties = claims.len().checked_sub(v::n_end_ties(pb)).ok_or("O_end claims fewer than the ties")?;
            let got = eval_claims(&mut bf.ol, &claims[ties..], &end)?;
            for (i, (cl, g)) in claims[ties..].iter().zip(got.iter()).enumerate() {
                if *g != cl.value {
                    return Err(format!("O_end tie claim {i} of {} does not hold on the committed cells", got.len()));
                }
                self_checks += 1;
            }
        }
        claims_n += claims.len();
        terms_n += claims.iter().map(|c| c.terms.len()).sum::<usize>();
        let order = [ORACLE_MODEL, ORACLE_BOUNDARY, ORACLE_OPT_IN, ORACLE_OPT_OUT, ORACLE_TAIL, ORACLE_END_MASK_EXT];
        let lin = claims.iter().map(|c| gpu_claim(c, &order)).collect::<Res<Vec<_>>>()?;
        let singles: Vec<Vec<Claim<E>>> = (0..6).map(|_| Vec::new()).collect();
        let c2p_end = match open_end_multi_seed(&[&c_mr, &c_br, &c_in, &c_out, &c_tail, &me], &singles, &lin, &p, &mut ch) {
            Ok(b) => b,
            Err(e) if malicious => {
                open_err.get_or_insert(format!("O_end: {e:?}"));
                Vec::new()
            }
            Err(e) => return Err(format!("O_end open: {e:?}")),
        };
        ph.end_open = ms(t);
        ph.total = ms(t_all);
        let peak = vs.peak();

        let root_end = [c_mr.root(), c_br.root(), c_in.root(), c_out.root(), c_tail.root(), me.root()];
        drop((c_mr, c_br, c_tail, c_in, c_out, me));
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
            flags: v::COND_FLAGS,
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
        let (bytes, split) = v::wire_bytes(&wire);
        Ok(Proved {
            bytes,
            split,
            ph,
            pass1_peak,
            peak,
            post_used,
            claims: claims_n,
            terms: terms_n,
            digest: ch.digest(),
            or_in: root_end[2],
            rg_bad,
            e1,
            open_err,
            sums_eq,
            self_checks,
        })
    }

    // ---- The run

    struct Opts {
        out: PathBuf,
        reps: usize,
        seed: u64,
        /// The AdamW step of the statement, in `1..=v::MAX_STEP_T`.
        step_t: u32,
        controls: bool,
        /// Run only the control of this name (a partial run; the verdict fails).
        only: Option<String>,
        verifier: Option<PathBuf>,
    }

    fn parse() -> Res<Opts> {
        let mut o =
            Opts { out: PathBuf::new(), reps: 1, seed: 0x7_0F19_5EED, step_t: DEFAULT_STEP_T, controls: true, only: None, verifier: None };
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            match a.as_str() {
                "--out" => o.out = it.next().map(PathBuf::from).ok_or("--out DIR")?,
                "--reps" => o.reps = it.next().and_then(|x| x.parse().ok()).ok_or("--reps N")?,
                "--seed" => o.seed = it.next().and_then(|x| x.parse().ok()).ok_or("--seed S")?,
                "--step-t" => {
                    o.step_t = it
                        .next()
                        .and_then(|x| x.parse::<u32>().ok())
                        .filter(|t| (1..=v::MAX_STEP_T).contains(t))
                        .ok_or_else(|| format!("--step-t N in 1..={}", v::MAX_STEP_T))?
                }
                "--no-controls" => o.controls = false,
                "--ctrl" => o.only = Some(it.next().ok_or("--ctrl NAME")?),
                "--verifier" => o.verifier = Some(it.next().map(PathBuf::from).ok_or("--verifier PATH")?),
                x => return Err(format!("unknown option {x}")),
            }
        }
        if o.out.as_os_str().is_empty() || o.reps == 0 {
            return Err("usage: tv_opt19_prove --out DIR [--reps N] [--seed S] [--step-t N] [--no-controls] [--ctrl NAME] \
                        [--verifier PATH]"
                .into());
        }
        Ok(o)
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

    /// The standalone verifier out of process, on core 0 when `taskset` exists.
    fn run_verifier(bin: &Path, file: &Path, pin: &[u8; 32], step_t: u32) -> Res<(Option<i32>, f64, String)> {
        let mut cmd = if Path::new("/usr/bin/taskset").exists() {
            let mut c = Command::new("/usr/bin/taskset");
            c.arg("-c").arg("0").arg(bin);
            c
        } else {
            Command::new(bin)
        };
        cmd.arg(file).arg("--expect-or14-in").arg(v::hex(pin)).arg("--expect-step-t").arg(step_t.to_string());
        cmd.arg("--threads").arg("1");
        let t = Instant::now();
        let out = cmd.output().map_err(|e| format!("spawn {}: {e}", bin.display()))?;
        let wall = t.elapsed().as_secs_f64();
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        Ok((out.status.code(), wall, text))
    }

    /// 1 control file through both verifiers: refused, and at `want`.
    fn judge(bin: Option<&Path>, path: &Path, bytes: &[u8], pin: &[u8; 32], step_t: u32, want: &str) -> Res<(bool, String, String)> {
        let inproc = v::verify(bytes, pin, step_t).err().map_or("ACCEPTED".to_string(), |e| format!("{}: {}", e.site, e.why));
        let in_ok = inproc.split(": ").next() == Some(want);
        let (sa_ok, out) = match bin {
            Some(b) => {
                let (code, _, text) = run_verifier(b, path, pin, step_t)?;
                let line = last_line(&text, "TV_OPT19 REFUSED");
                (code == Some(1) && field_of(&line, "site=") == want, last_line(&text, "TV_OPT19"))
            }
            None => (true, "standalone not run".to_string()),
        };
        Ok((in_ok && sa_ok, out, inproc))
    }

    fn field_of<'a>(text: &'a str, key: &str) -> &'a str {
        text.split_whitespace().find_map(|w| w.strip_prefix(key)).unwrap_or("?")
    }

    fn last_line(text: &str, tag: &str) -> String {
        text.lines().filter(|l| l.contains(tag)).last().unwrap_or("").to_string()
    }

    fn write(path: &Path, b: &[u8]) -> Res<()> {
        std::fs::write(path, b).map_err(|e| format!("write {}: {e}", path.display()))
    }

    fn rep_line(tag: &str, pr: &Proved, inproc_ms: f64) -> String {
        let ph = &pr.ph;
        let s = &pr.split;
        format!(
            "{tag} a10_ms={:.1} mask_gen_ms={:.1} PASS1_MS={:.1} (pack {:.1} rg_index_accum {:.1} or14_fill {:.1} \
             commit {:.1} end_commit {:.1}) PASS2_MS={:.1} (regen {:.1} mask_commit {:.1} zc {:.1} rg_fold {:.1} \
             logup_chunk {:.1} tie {:.1} c2p_open {:.1}) OTAIL_MS={:.1} TABLE_MS={:.1} (build {:.1} logup_table \
             {:.1}) end_open_ms={:.1} TOTAL_PROVE_WALL_S={:.3} PASS1_PEAK_VRAM_MIB={:.0} PEAK_VRAM_MIB={:.0} \
             POST_USED_MIB={:.0} PROOF_BYTES={} (c2p {} zc {} ft_chunk {} ft_otail {} ft_table {} ties {} bridge {} header {}) \
             claims={} terms={} self_checks={} inproc_verify_ms={inproc_ms:.1}",
            ph.a10,
            ph.mask_gen,
            ph.pass1,
            ph.p1_pack,
            ph.p1_rg,
            ph.p1_fill,
            ph.p1_commit,
            ph.p1_end,
            ph.pass2,
            ph.p2_regen,
            ph.p2_mask,
            ph.p2_zc,
            ph.p2_rg,
            ph.p2_ft,
            ph.p2_tie,
            ph.p2_open,
            ph.p2_otail,
            ph.tab_build + ph.tab_ft,
            ph.tab_build,
            ph.tab_ft,
            ph.end_open,
            ph.total / 1e3,
            pr.pass1_peak as f64 / MIB,
            pr.peak as f64 / MIB,
            pr.post_used as f64 / MIB,
            pr.bytes.len(),
            s.c2p,
            s.zc,
            s.ft_chunk,
            s.ft_otail,
            s.ft_table,
            s.ties,
            s.bridge,
            s.header,
            pr.claims,
            pr.terms,
            pr.self_checks,
        )
    }

    fn run_inner() -> Res<bool> {
        let o = parse()?;
        std::fs::create_dir_all(&o.out).map_err(|e| format!("mkdir {}: {e}", o.out.display()))?;
        v::check_params()?;

        // statement
        let t = Instant::now();
        let rec = AdamRecipe::NANO;
        if rec.lr != LR_BITS || [rec.lr, rec.wd, rec.beta1, rec.beta2, rec.eps] != v::RECIPE_BITS {
            return Err("AdamRecipe::NANO differs from the verifier's recipe words (lr 6e-4)".into());
        }
        if (rgg::RG_R0, rgg::RG_TOFF, rgg::RG_NTAB) != (v::RG_R0, v::RG_TOFF, v::RG_NTAB) {
            return Err("device table constants differ from the verifier's".into());
        }
        let step_t = o.step_t;
        let [lr_, wd, b1, b2, eps] = v::RECIPE_BITS;
        let ah = r::adam_hyper(step_t, lr_, wd, b1, b2, eps).map_err(|e| format!("hyper: {e:?}"))?;
        let hyper = TvOptLeanHyper::from_device_words(&ah.words())?;
        if hyper.words() != v::recipe_hyper(step_t)? {
            return Err(format!("device hyper words differ from the verifier's recipe at step_t {step_t}"));
        }
        let pb = v::build_pub(step_t, hyper.words(), &pub_scales())?;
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
        let lookups = v::lookups(&pb);
        let kline = |kd: &Kind| {
            format!(
                "{:?} rows 2^{} atoms {} gates {} lookups {} castin_eg {}/{:?} tree {} sq {} zc_degs {:?}",
                kd.form, kd.log, kd.nf, kd.ngates, kd.nlook, kd.eg, kd.egs, kd.tree, kd.sq, kd.plan.degs
            )
        };
        println!(
            "TV_OPT19_SHAPE chunks={N_CHUNKS} (4x2^18 + 15x2^19) params={} trainable={} tensors={} tiles={} \
             pieces={} floor_ties={} pub_st_scales={} eg_layout_words={eg_words} step_t={step_t} hyper_words={:08x?} \
             dense=({}) c18=({}) embed=({}) otail=(atoms {} gates {} lookups {} src_cols {} top_cells {} rows 2^{} \
             zc_degs {:?}) c_k=({},{}) \
             d_k=({},{}) o_end=[5,6,8,9,10,15] (e {},{}; br14 {},{}; mask ell {}) lookups_total={} stmt_ms={:.1}",
            v::group(v::N_PARAMS),
            v::group(f8::N_TRAINABLE_PARAMS),
            v::N_TENSORS,
            v::N_TILES_ALL,
            pb.pieces.len(),
            v::N_FLOOR_BLK,
            f8::N_SCALES,
            hyper.words(),
            kline(&pb.kinds[0]),
            kline(&pb.kinds[1]),
            kline(&pb.kinds[2]),
            pb.ot.nf,
            pb.ot.ngates,
            v::OT_LOOK,
            pb.ot.n_src,
            pb.ot.top.len(),
            v::OT_K,
            pb.ot.plan.degs,
            v::LOG_N,
            v::LOG_M,
            v::D_LOG_N,
            v::D_LOG_M,
            v::E_LOG_N,
            v::E_LOG_M,
            v::BR_LOG_N,
            v::BR_LOG_M,
            v::E_ELL,
            v::group(lookups),
            ms(t),
        );

        // witness
        let t = Instant::now();
        let wit = gen_witness(&pb, o.seed)?;
        let scal = (0..N_CHUNKS).map(|k| chunk_scalars(&pb, &wit, k)).collect::<Res<Vec<_>>>()?;
        let (mut st_real, mut ot_checks) = (0usize, 0usize);
        let mut st_all = Wiped(vec![0u64; v::OT_N]);
        for k in 0..N_CHUNKS {
            for i in 0..1usize << chunk_geo(k).top_bits {
                st_all[v::ST_SLICE as usize * k + i] = scal[k][v::ST_SLICE as usize + i];
                st_real += 1;
            }
        }
        let rows_ms = ms(t);

        // device state, then the B.3 device check of every chunk
        let t = Instant::now();
        let mut di = DevIns::upload(&pb, &wit)?;
        let mut bf = Bufs::alloc(&geoms)?;
        let twin = olin_twin(&mut bf.ol)?;
        let a17ot = a17_otail_twin(&pb, &wit, &st_all)?;
        let mut cx =
            Ctx { pb, hosts, descs, host_ot, odesc, hyper, geoms, scal, top: Wiped::default(), rootc: Wiped::default(), a17ot };
        let pb = &cx.pb;
        let (heaps, dc) = device_check(&cx, &wit, &di)?;
        let mut roots = Wiped(Vec::with_capacity(N_CHUNKS));
        roots.extend((0..N_CHUNKS).map(|k| heaps[k][1]));
        let nu = top_nu(&roots)?;
        let ct = r::clip_tail(nu, rec.max_norm, rec.clip_eps).map_err(|e| format!("clip tail: {e:?}"))?;
        if nu != wit.nu || ct.c != wit.c_word {
            return Err("the 19 device heap roots do not reduce to the CPU tree's sum and clip word".into());
        }
        let dev_ms = ms(t);

        // the A10 top cells, then the O_tail checks on the CPU (honest, forged c)
        let t = Instant::now();
        let (top, top_checks) = top_witness(pb, &wit.st.hyper, &roots)?;
        let mut rootc = Wiped(vec![0u64; v::ROOT_SPAN as usize]);
        for (k, &w) in roots.iter().enumerate() {
            rootc[4 * k..4 * k + 3].copy_from_slice(&v::efh(w));
        }
        cx.top = top;
        cx.rootc = rootc;
        for x in 0..v::OT_N {
            let vals = ot_row(&cx, &st_all, &[], x)?;
            ot_checks += pb.ot.check_row(x, &vals)?;
        }
        let t17 = Instant::now();
        let a17_words = a17_parity(&cx, &wit, &di, &mut bf, &st_all)?;
        println!(
            "TV_OPT19_A17 device_cpu_parity_words={a17_words} chunks={N_CHUNKS} slots={} otail_cells={} grain={:?} \
             live_otail_gates={} ms={:.0}",
            a17a::A17_OT_ROWS,
            a17a::A17_OT_CELLS * a17a::A17_OT_ROWS,
            a17a::A17_GRAIN_D32,
            pb.ot.a17.live_gates().len(),
            ms(t17)
        );
        let c2 = forged_c(wit.c_word);
        let (fg, fl, ffirst) = ot_scan(&cx, &st_all, &c_cells(c2)?[..])?;
        let old_ok = otail_domain_ok(u64::from(c2 >> 23), u64::from(c2 & 0x7F_FFFF), 126).is_ok();
        if fg + fl == 0 || !old_ok {
            return Err(format!("forged clip word: domain ok {old_ok}, rows off {fg}+{fl}: not a positive control"));
        }
        let (wrap_row, wrap_cells, wrap_diag) = find_wrap(pb, &wit, &heaps[WRAP_CHUNK])?;
        println!(
            "TV_OPT19_WITNESS rows_ms={rows_ms:.0} synthetic=SplitMix seed={:#x} a10_records={} legs[N=0,edge,>=2^55,all]={:?} \
             wrap=chunk{WRAP_CHUNK}/row{wrap_row} device_check=VERIFIED {}/{N_CHUNKS} cpu_sample_rows={} cpu_honest_checks={} \
             device_cpu_parity_words={} heap_roots_to_c=match (19 roots, top 2^5, clip tail) dev_check_ms={dev_ms:.0} \
             a10_top=(adds {} cells {} fp32_rne_self_checks {top_checks}) otail_cpu=(rows {} s_T_real {st_real} checks \
             {ot_checks}) forged_c_cpu=(old_domain_ok {old_ok} rows_off gates {fg} leaves {fl} first [{ffirst}]) \
             top_ms={:.0}",
            o.seed,
            wit.a10_records,
            wit.legs,
            dc[0],
            dc[1],
            dc[2],
            dc[3],
            v::TOP_ADDS,
            pb.ot.top.len(),
            v::OT_N,
            ms(t)
        );
        sync()?;
        let vs = VramSampler::start();
        let base_mib = dev_used() as f64 / MIB;

        // warm-up (not timed), then the C_18 parity of sampled rows
        let warm = prove(&cx, &wit, &mut di, &mut bf, &Forge::Honest, &vs)?;
        let wv = v::verify(&warm.bytes, &warm.or_in, step_t).map_err(|e| format!("honest warm-up REFUSED at {}: {}", e.site, e.why))?;
        if wv.digest != warm.digest || wv.step_t != step_t {
            return Err("warm-up: prover and verifier chains or AdamW steps differ".into());
        }
        let (mut parity, mut eg_parity) = (0usize, 0usize);
        let kd18 = &pb.kinds[1];
        let g18 = chunk_geo(GAIN_CHUNK);
        let h18 = &heaps[GAIN_CHUNK];
        for x in [0, 1, CTRL_ROW, 16_389, GAIN_KV - 1, GAIN_KV, GAIN_KV + 4350, v::GAIN_REAL - 1, v::GAIN_REAL, N - 1] {
            let p = &wit.rows[GAIN_CHUNK][x];
            for (a, &want) in atoms_of(pb, &wit, GAIN_CHUNK, x, p, kids(h18, x))?.iter().enumerate() {
                let got = bf.cbuf.read_secret_for_gate_test(cell_of(kd18, a, x))?;
                if got != want {
                    return Err(format!("C_18 row {x} atom {a}: device {got}, CPU {want}"));
                }
                parity += 1;
            }
            let want = v::word_i(i64::from(row_eg(pb, &wit.floors.vals, GAIN_CHUNK, x, false)));
            let got = bf.cbuf.read_secret_for_gate_test(g18.col(kd18.eg) as usize + x)?;
            if got != want || want != v::word_i(i64::from(p.g.e_g)) {
                return Err(format!("C_18 CastIn e_G row {x}: device {got}, floors {want}"));
            }
            eg_parity += 1;
        }
        println!(
            "TV_OPT19_WARM c18_cpu_parity={parity}/{parity} castin_eg_floor_parity={eg_parity}/{eg_parity} \
             olin_twin={twin}/{twin} total_prove_s={:.3} proof_bytes={} base_used_mib={base_mib:.0} (not timed)",
            warm.ph.total / 1e3,
            warm.bytes.len()
        );
        if let (Some(c0), Some(tb)) = (warm.e1.first(), warm.e1.last()) {
            println!("TV_OPT19_E1FT chunk0=[{}] table=[{}]", c0.line(), tb.line());
        }
        let mut e1_all = warm.e1.clone();

        // timed reps
        let mut reps = Vec::with_capacity(o.reps);
        for rep in 0..o.reps {
            vs.reset();
            let pr = prove(&cx, &wit, &mut di, &mut bf, &Forge::Honest, &vs)?;
            let t = Instant::now();
            let vo = v::verify(&pr.bytes, &pr.or_in, step_t).map_err(|e| format!("rep {rep} REFUSED at {}: {}", e.site, e.why))?;
            let inproc = ms(t);
            if vo.digest != pr.digest {
                return Err(format!("rep {rep}: prover and verifier chains differ"));
            }
            println!("{}", rep_line(&format!("TV_OPT19_REP rep={rep}"), &pr, inproc));
            e1_all.extend(pr.e1.iter().copied());
            reps.push(pr);
        }
        let med = |f: &dyn Fn(&Proved) -> f64| median(reps.iter().map(f).collect());
        let prove_s = med(&|r| r.ph.total) / 1e3;
        let peak_mib = reps.iter().map(|r| r.peak as f64 / MIB).fold(0.0, f64::max);
        let pass1_mib = reps.iter().map(|r| r.pass1_peak as f64 / MIB).fold(0.0, f64::max);
        let creep = |f: &dyn Fn(&Proved) -> u64| reps.iter().map(|r| (f(r) as f64 - f(&reps[0]) as f64) / MIB).fold(0.0, f64::max);
        let (cr_peak, cr_p1, cr_post) = (creep(&|r| r.peak), creep(&|r| r.pass1_peak), creep(&|r| r.post_used));
        let pass_creep = reps.len() >= 3 && cr_peak.max(cr_p1).max(cr_post) <= BAR_CREEP_MIB;
        println!(
            "TV_OPT19_VRAM_CREEP reps={} post_used_mib=[{}] creep_vs_rep0_mib=(peak {cr_peak:.1} pass1 {cr_p1:.1} post \
             {cr_post:.1}) bar={BAR_CREEP_MIB:.1} ({})",
            reps.len(),
            reps.iter().map(|r| format!("{:.0}", r.post_used as f64 / MIB)).collect::<Vec<_>>().join(","),
            if pass_creep { "ok" } else if reps.len() < 3 { "unmeasured, under 3 reps" } else { "over" },
        );
        let honest = &reps[0];
        let file = o.out.join("opt19_step.zkp");
        write(&file, &honest.bytes)?;
        write(&o.out.join("opt19_step.or14_in.hex"), v::hex(&honest.or_in).as_bytes())?;
        println!(
            "TV_OPT19_FILE path={} bytes={} or14_in={} digest={}",
            file.display(),
            honest.bytes.len(),
            v::hex(&honest.or_in),
            v::hex(&honest.digest)
        );

        // the standalone verifier, out of process
        let mut standalone_ok = o.verifier.is_none();
        let mut verify_s = String::from("not run");
        if let Some(bin) = &o.verifier {
            let (code, wall, text) = run_verifier(bin, &file, &honest.or_in, step_t)?;
            standalone_ok = code == Some(0) && text.contains("TV_OPT19 VERIFIED");
            verify_s = field_of(&text, "verify_s=").to_string();
            println!(
                "TV_OPT19_STANDALONE exit={code:?} STANDALONE_VERIFY_S={verify_s} process_wall_s={wall:.3} threads=1 \
                 core=0 stats=[{}]",
                last_line(&text, "TV_OPT19_VERIFY_STATS")
            );
            println!("{}", last_line(&text, "TV_OPT19 VERIFIED"));
        }

        // controls: each refused by both verifiers at its expected site
        let mut rows: Vec<bool> = Vec::new();
        if o.controls {
            let atoms = |k: usize, x: usize| atoms_of(pb, &wit, k, x, &wit.rows[k][x], kids(&heaps[k], x));
            let cell = |name: &str, k: usize, x: usize, a: usize, val: Option<u64>| -> Res<((usize, u64), String)> {
                let kd = &pb.kinds[chunk_geo(k).kind];
                let mut vals = atoms(k, x)?;
                let old = vals[a];
                let new = val.unwrap_or_else(|| flip_low(old));
                vals[a] = new;
                let off = gates_off(&kd.circ, x, &vals);
                let diag = format!("{name} chunk={k} row={x} atom={a} {old}->{new} cpu_gates_off={}", off.len());
                Ok(((cell_of(kd, a, x), new), diag))
            };
            let fa = |k: usize| pb.kinds[chunk_geo(k).kind].form;
            let st_row = ST_CTRL_TILE << chunk_geo(GAIN_CHUNK).tile_shift;
            if atoms(GAIN_CHUNK, st_row)?[fa(GAIN_CHUNK).scalar_atom(SC_ST)] != 126 {
                return Err("chunk 18 tile 31 does not hold s_T = 126".into());
            }
            let flips = [
                ("w_next", 0, CTRL_ROW, fa(0).bridge_atom(BR_W_NEXT), None, "w_next_bitflip_chunk0"),
                ("m_next", 7, CTRL_ROW, fa(7).bridge_atom(BR_M_NEXT), None, "m_next_bitflip_chunk7"),
                ("mr14_w8", GAIN_CHUNK, CTRL_ROW, fa(GAIN_CHUNK).bridge_atom(BR_W8_FIELD), None, "mr14_w8_bitflip_chunk18"),
                ("s_T", GAIN_CHUNK, st_row, fa(GAIN_CHUNK).scalar_atom(SC_ST), Some(125), "tile_sT_126_to_125_chunk18"),
            ];
            let mut plan: Vec<(String, Forge, String, String)> = Vec::new();
            let mut zc_plan = Vec::new();
            for &(name, k, x, a, val, tag) in &flips {
                let (c, d) = cell(name, k, x, a, val)?;
                plan.push((tag.to_string(), Forge::CommitOnly(k, vec![c]), format!("chunk{k}/c2p"), d.clone()));
                zc_plan.push((format!("{tag}_witness_zc"), Forge::WitnessZc(k, vec![c]), format!("chunk{k}/c2p"), d));
            }
            plan.insert(2, ("wrap_2p62_castin_chunk16".into(), Forge::Witness(WRAP_CHUNK, wrap_cells), "logup_sum".into(), wrap_diag));
            plan.extend(zc_plan);

            // the B.3 classes: CastIn e_G cells, heap copies, BR_G_SCAT, roots
            let mut b3: Vec<(String, Forge, String, String)> = Vec::new();
            let (kd4, kd0) = (&pb.kinds[chunk_geo(EG_CTRL_CHUNK).kind], &pb.kinds[chunk_geo(EMB_CTRL_CHUNK).kind]);
            let wzc = |name: &str, k: usize, a: usize, want: String| -> Res<(String, Forge, String, String)> {
                let (c, d) = cell(name, k, CTRL_ROW, a, None)?;
                Ok((format!("{name}_bitflip_chunk{k}_witness_zc"), Forge::WitnessZc(k, vec![c]), want, d))
            };
            b3.push(wzc("castin_eg_cell11", EG_CTRL_CHUNK, kd4.eg, format!("chunk{EG_CTRL_CHUNK}/c2p"))?);
            let egs = kd0.egs.ok_or("the embedding kind has no CastInS")?;
            b3.push(wzc("castins_eg_cell41", EMB_CTRL_CHUNK, egs, format!("chunk{EMB_CTRL_CHUNK}/c2p"))?);
            let rescale = |k: usize, scat: bool| -> Res<(String, Forge, String, String)> {
                let kd = &pb.kinds[chunk_geo(k).kind];
                for x in CTRL_ROW..chunk_geo(k).n_train() {
                    let p = wit.rows[k][x];
                    let g = if scat { p.g_scat.ok_or("no scatter leg")? } else { p.g };
                    let n = n_of(g.n);
                    if n == 0 || n.unsigned_abs() >= 1 << 61 {
                        continue;
                    }
                    let g2 = GradInt { n: v::word_i(2 * n), e_g: g.e_g - 1 };
                    let mut q = p;
                    if scat {
                        q.g_scat = Some(g2);
                    } else {
                        q.g = g2;
                    }
                    if g_word(&q)? != g_word(&p)? {
                        return Err("the rescaled cast differs".into());
                    }
                    let kk = kids(&heaps[k], x);
                    let h = atoms_of(pb, &wit, k, x, &p, kk)?;
                    let Ok(f) = atoms_of(pb, &wit, k, x, &q, kk) else { continue };
                    if gates_off(&kd.circ, x, &f).is_empty() && leaves_off(&kd.circ, x, &f) == 0 {
                        let cells = diff_cells(kd, x, &h, &f);
                        let leg = if scat { "scatter" } else { "dU" };
                        let d = format!(
                            "rescale chunk={k} row={x} leg={leg} e_G {}->{} N x2 (same FP32 g) cells={} cpu_gates_off=0 \
                             cpu_leaves_off=0 (only the e_G bridge binds it)",
                            g.e_g,
                            g.e_g - 1,
                            cells.len()
                        );
                        let name = format!("castin_{leg}_consistent_rescale_chunk{k}");
                        return Ok((name, Forge::WitnessZc(k, cells), "o_end/c2p".into(), d));
                    }
                }
                Err(format!("no row of chunk {k} rescales"))
            };
            b3.push(rescale(EG_CTRL_CHUNK, false)?);
            b3.push(rescale(EMB_CTRL_CHUNK, true)?);
            {
                let (k, x) = (COPY_CTRL_CHUNK, CTRL_ROW);
                let kd = &pb.kinds[chunk_geo(k).kind];
                let (l, r) = kids(&heaps[k], x);
                let p = wit.rows[k][x];
                let h = atoms_of(pb, &wit, k, x, &p, (l, r))?;
                let f = atoms_of(pb, &wit, k, x, &p, (l ^ 1, r))?;
                let cells = diff_cells(kd, x, &h, &f);
                let d = format!(
                    "heap copy chunk={k} row={x} kid node {} {l:#010x}->{:#010x} cells={} cpu_gates_off={} cpu_leaves_off={}",
                    2 * x,
                    l ^ 1,
                    cells.len(),
                    gates_off(&kd.circ, x, &f).len(),
                    leaves_off(&kd.circ, x, &f)
                );
                b3.push((format!("a10_child_copy_chunk{k}"), Forge::WitnessZc(k, cells), format!("chunk{k}/c2p"), d));
                let (k, x) = (EG_CTRL_CHUNK, 0);
                let p = wit.rows[k][x];
                let big = 0x7180_0000;
                if r::add(big, r::ONE).ok() != Some(big) {
                    return Err("row 0 control: 2^100 + 1.0 does not round to 2^100".into());
                }
                let h = atoms_of(pb, &wit, k, x, &p, (0, 0))?;
                let f = atoms_of(pb, &wit, k, x, &p, (big, r::ONE))?;
                let cells = diff_cells(kd4, x, &h, &f);
                let d = format!(
                    "row 0 chunk={k} kids (2^100, 1.0): Tree_out(0) = 2^100 = Tree_l(0) (FP32 absorption, copy tie 2 holds), \
                     Tree_r(0) = 1.0 (only the Tree_r(0) = 0 tie binds it) cells={} cpu_gates_off={} cpu_leaves_off={}",
                    cells.len(),
                    gates_off(&kd4.circ, x, &f).len(),
                    leaves_off(&kd4.circ, x, &f)
                );
                b3.push((format!("a10_row0_tree_r_nonzero_chunk{k}"), Forge::WitnessZc(k, cells), format!("chunk{k}/c2p"), d));
            }
            b3.push(wzc("br_g_scat", EMB_CTRL_CHUNK, fa(EMB_CTRL_CHUNK).bridge_atom(BR_G_SCAT), format!("chunk{EMB_CTRL_CHUNK}/c2p"))?);
            {
                let k = ROOT_CTRL_CHUNK;
                let (geo, kd) = (chunk_geo(k), &pb.kinds[chunk_geo(k).kind]);
                let at = v::root_cell(kd, &geo, 0) as usize;
                let old = atoms(k, 1)?[kd.tree + v::TREE_OUT];
                let d = format!("C_{k} heap root cell e (row 1) {old}->{} committed only", flip_low(old));
                b3.push((format!("heap_root_cell_chunk{k}"), Forge::CommitOnly(k, vec![(at, flip_low(old))]), format!("chunk{k}/c2p"), d));
            }
            let o_end = || "o_end/c2p".to_string();
            let or_cell = v::OR_W as usize + CTRL_ROW;
            plan.push((
                "end_or14_out_flip".into(),
                Forge::EndOnly(ORACLE_OPT_OUT, or_cell),
                o_end(),
                format!("oracle=OR14_out cell={or_cell}"),
            ));
            plan.push(("end_mr14_flip".into(), Forge::EndOnly(ORACLE_MODEL, CTRL_ROW), o_end(), format!("oracle=MR14 cell={CTRL_ROW}")));
            plan.push((
                "end_otail_tie_flip".into(),
                Forge::EndOnly(ORACLE_TAIL, v::T_TIE as usize),
                o_end(),
                format!("oracle=O_tail cell={} (copy R'_0)", v::T_TIE),
            ));
            let home = tie_home(SC_CF)?;
            let [top, _] = otail_helpers(cx.scal[0][SC_CE])?;
            let ot_cpu = |over: &[(u64, u64)]| -> Res<String> {
                let (g, l, first) = ot_scan(&cx, &st_all, over)?;
                Ok(format!("cpu_otail_refused={} (rows off: gates {g} leaves {l}) first=[{first}]", g + l > 0))
            };
            let st_at = v::T_ST + v::ST_SLICE * GAIN_CHUNK as u64 + ST_CTRL_TILE as u64;
            let cf_bad = P - (1 << 23);
            plan.push(("otail_cf_p_minus_2p23".into(), Forge::Otail(vec![(home, cf_bad)]), "logup_sum".into(), ot_cpu(&[(home, cf_bad)])?));
            plan.push(("otail_sT_127_chunk18".into(), Forge::Otail(vec![(st_at, 127)]), "logup_sum".into(), ot_cpu(&[(st_at, 127)])?));
            plan.push(("otail_top_flip".into(), Forge::Otail(vec![(v::T_HELP, 1 - top)]), o_end(), ot_cpu(&[(v::T_HELP, 1 - top)])?));
            plan.push(("seed_reuse_or14_in".into(), Forge::SeedReuse, o_end(), "OR14_in committed under the O_end seed".into()));
            plan.extend(b3);

            // the proof-end tampers of class 5: heap root slot, c, PubST, emb
            let rs = v::root_slot(EG_CTRL_CHUNK, 0) as usize;
            plan.push((
                "otail_heap_root_slot_flip".into(),
                Forge::EndOnly(ORACLE_TAIL, rs),
                o_end(),
                format!("oracle=O_tail cell={rs} (root e of chunk {EG_CTRL_CHUNK})"),
            ));
            plan.push((
                "otail_clip_c_flip".into(),
                Forge::EndOnly(ORACLE_TAIL, v::T_SCAL as usize),
                o_end(),
                format!("oracle=O_tail cell={} (c, tied to every chunk)", v::T_SCAL),
            ));
            let dummy = v::T_ST + 16;
            if pb.pst.column[16] != 0 {
                return Err("PubST control: chunk 0 tile 16 is a real tile".into());
            }
            let s9 = v::word_i(-9);
            plan.push((
                "pub_st_dummy_tile_chunk0".into(),
                Forge::Otail(vec![(dummy, s9)]),
                o_end(),
                format!("O_tail cell={dummy} (chunk 0 dummy tile 16) 0->-9 {}", ot_cpu(&[(dummy, s9)])?),
            ));
            let ue = (f8::UNEMB_OFF as usize) + CTRL_ROW;
            plan.push(("mr14_unemb_flip".into(), Forge::EndOnly(ORACLE_MODEL, ue), o_end(), format!("oracle=MR14 cell={ue} (emb != unemb)")));

            // the FLOOR controls run after the wire flips and the pin
            let mut bridge: Vec<(String, Forge, String, String)> = Vec::new();
            {
                let x = flip_low(wit.floors.words[FLOOR_CTRL_CELL]);
                let d = format!("floor cell={FLOOR_CTRL_CELL} (block 1 a_ga[5]) in the O_tail mirror only, D_18 honest");
                bridge.push(("floor_mirror_otail_blk1".into(), Forge::FloorMirror(FLOOR_CTRL_CELL, x), o_end(), d));
                let d = format!("floor cell={FLOOR_CTRL_CELL} (block 1 a_ga[5]) in D_18 and the O_tail mirror (gate1 piece)");
                bridge.push(("floor_both_blk1_gate1".into(), Forge::FloorBoth(FLOOR_CTRL_CELL, x), o_end(), d));
            }

            // the A10 top: a consistent forged c, then 1 cell of the top tree, sqrt, div, min
            let mut tops: Vec<(String, Forge, String, String)> = Vec::new();
            {
                let c2 = forged_c(wit.c_word);
                let d = format!(
                    "c -> c' (1 ulp) in all 19 chunks (records packed under c', scalars, ties) and O_tail c, c_e, c_f; \
                     old domain checks accept c' ({}); {}",
                    otail_domain_ok(u64::from(c2 >> 23), u64::from(c2 & 0x7F_FFFF), 126).is_ok(),
                    ot_cpu(&c_cells(c2)?[..])?
                );
                tops.push(("a10_top_consistent_forged_c".into(), Forge::Clip(c2), o_end(), d));
                let [tree, sv, _, u] = pb.ot.spans;
                let cells = [
                    ("a10_top_add10_sum_f_flip", v::TopSrc::Add(TOP_CTRL_ADD, tree.0 + v::TREE_OUT + 1)),
                    ("a10_top_sqrt_f_flip", v::TopSrc::Clip(sv.0 + sv.1 - 1)),
                    ("a10_top_div_f_flip", v::TopSrc::Clip(u.0 + u.1 - 2)),
                    ("a10_top_min_b_flip", v::TopSrc::Min(0)),
                ];
                for (name, src) in cells {
                    let i = pb.ot.top.iter().position(|t| t.1 == src).ok_or_else(|| format!("{name}: no top cell {src:?}"))?;
                    let (at, old) = (pb.ot.top[i].0, cx.top[i]);
                    let new = if matches!(src, v::TopSrc::Min(_)) { 1 - old } else { flip_low(old) };
                    let (g, l, _) = ot_scan(&cx, &st_all, &[(at, new)])?;
                    if g + l == 0 {
                        return Err(format!("{name}: the forged top cell holds every O_tail check"));
                    }
                    let want = if l > 0 { "logup_sum" } else { "o_end/c2p" };
                    let d = format!("O_tail cell={at} {src:?} {old}->{new} {}", ot_cpu(&[(at, new)])?);
                    tops.push((name.into(), Forge::Otail(vec![(at, new)]), want.into(), d));
                }
            }

            let mut forged = |id: usize, name: &str, forge: &Forge, want: &str, diag: &str| -> Res<bool> {
                let pr = prove(&cx, &wit, &mut di, &mut bf, forge, &vs)?;
                e1_all.extend(pr.e1.iter().copied());
                let path = o.out.join(format!("ctrl{id}_{name}.zkp"));
                write(&path, &pr.bytes)?;
                write(&o.out.join(format!("ctrl{id}_{name}.or14_in.hex")), v::hex(&pr.or_in).as_bytes())?;
                let (mut ok, out, inproc) = judge(o.verifier.as_deref(), &path, &pr.bytes, &pr.or_in, step_t, want)?;
                if matches!(forge, Forge::SeedReuse) {
                    ok &= pr.open_err.as_deref().is_some_and(|e| e.contains("share a seed"));
                }
                let b = &pr.rg_bad;
                println!(
                    "TV_OPT19_CTRL id={id} name={name} want={want} refused={ok} standalone=[{out}] inproc=[{inproc}] \
                     {diag} rg_off_table=(chunk {},{},{} otail {},{},{}) prover_sums_eq={} prover_open_err={:?}",
                    b[0], b[1], b[2], b[3], b[4], b[5], pr.sums_eq, pr.open_err
                );
                Ok(ok)
            };
            let keep = |name: &str| o.only.as_deref().is_none_or(|s| s == name);
            let mut id = 0usize;
            for (name, forge, want, diag) in &plan {
                id += 1;
                if keep(name.as_str()) {
                    rows.push(forged(id, name, forge, want, diag)?);
                }
            }
            let s = &honest.split;
            let wire = [
                ("wire_c2p_chunk0", s.at_c2p0.0 + s.at_c2p0.1 / 2, "chunk0/c2p"),
                ("wire_zc_chunk0", s.at_zc0.0 + 8 * (s.at_zc0.1 / 16), "chunk0/c2p"),
                ("wire_zc_otail", s.at_otzc.0 + 8 * (s.at_otzc.1 / 16), "o_end/c2p"),
                ("wire_ft_table", s.at_ftt.0 + 24 * (s.at_ftt.1 / 48), "o_end/c2p"),
            ];
            for (tag, at, want) in wire {
                id += 1;
                if !keep(tag) {
                    continue;
                }
                let mut bad = honest.bytes.clone();
                bad[at] ^= 1;
                let path = o.out.join(format!("ctrl{id}_{tag}.zkp"));
                write(&path, &bad)?;
                let (ok, out, inproc) = judge(o.verifier.as_deref(), &path, &bad, &honest.or_in, step_t, want)?;
                rows.push(ok);
                println!(
                    "TV_OPT19_CTRL id={id} name={tag} want={want} byte={at} refused={ok} standalone=[{out}] inproc=[{inproc}]"
                );
            }
            id += 1;
            if keep("wrong_or14_in_pin") {
                let mut pin = honest.or_in;
                pin[0] ^= 1;
                let (ok, out, inproc) = judge(o.verifier.as_deref(), &file, &honest.bytes, &pin, step_t, "or14_pin")?;
                rows.push(ok);
                println!(
                    "TV_OPT19_CTRL id={id} name=wrong_or14_in_pin want=or14_pin refused={ok} standalone=[{out}] inproc=[{inproc}]"
                );
            }
            id += 1;
            if keep("wrong_step_t_pin") {
                let wrong = if step_t < v::MAX_STEP_T { step_t + 1 } else { step_t - 1 };
                let (ok, out, inproc) = judge(o.verifier.as_deref(), &file, &honest.bytes, &honest.or_in, wrong, "step_t")?;
                rows.push(ok);
                println!(
                    "TV_OPT19_CTRL id={id} name=wrong_step_t_pin want=step_t pin={wrong} header={step_t} refused={ok} \
                     standalone=[{out}] inproc=[{inproc}]"
                );
            }
            for (name, forge, want, diag) in bridge.iter().chain(&tops) {
                id += 1;
                if keep(name.as_str()) {
                    rows.push(forged(id, name, forge, want, diag)?);
                }
            }

            // the A17 forgeries: each refused at its site, its paired mutant accepts
            let mut a17c: Vec<A17Ctrl> = Vec::new();
            {
                use v::A17Mut as M;
                let fx = wit.fix;
                let (k, t) = (fx.k, fx.t);
                let kd = &pb.kinds[chunk_geo(k).kind];
                let nf0 = kd.form.n_atoms();
                let [r0, r1, r2] = fx.rows;
                let (key, arg) = wit.a17t[k][t];
                if (t << chunk_geo(k).tile_shift) + arg != r0 {
                    return Err(format!("A17 fixture: chunk {k} tile {t} first max at row {arg}, planted {r0}"));
                }
                let slot = v::ST_SLICE as usize * k + t;
                let st0 = &pb.pst.column;
                let chunk_site = |rows: &[(usize, [u64; 4])]| -> Res<&'static str> {
                    for &(x, f) in rows {
                        let mut vals = atoms(k, x)?;
                        vals[nf0..nf0 + 4].copy_from_slice(&f);
                        if let Err(e) = kd.circ.check_row(x, &|a| B::from(vals[a])) {
                            return Ok(a17a::a17_site(&e).unwrap_or("not an A17 site"));
                        }
                    }
                    let sum = rows.iter().fold(0u64, |s, r| addp(s, r.1[0]));
                    Ok(if sum == 1 { "none" } else { a17a::NAME_A17_SEL_SUM })
                };
                let c2p = format!("chunk{k}/c2p");
                let chunk = |name: &str, amax: u32, sel: &[(usize, u64)], want: &str, m: M, site: &str| -> Res<A17Ctrl> {
                    let (cc, frows) = a17_tile_forge(&wit, k, t, amax, sel)?;
                    let (oc, ocells) = a17_ot_forge(pb, &wit, st0, &[(slot, amax)], &[])?;
                    let (got, ot) = (chunk_site(&frows)?, a17_ot_site(pb, &ocells));
                    if got != site || ot != "none" {
                        return Err(format!("{name}: CPU chunk site {got:?}, O_tail {ot:?}; owed {site:?} only"));
                    }
                    let diag = format!(
                        "chunk={k} tile={t} rows=[{r0},{r1},{r2}] amax {key:#x}->{amax:#x} c_k_cells={} otail_cells={} \
                         cpu_site=\"{got}\"",
                        cc.len(),
                        oc.len()
                    );
                    Ok(A17Ctrl { name: format!("{name}_chunk{k}"), forge: Forge::A17(k, cc, oc), want: want.into(), mutant: m, scales: None, diag })
                };
                a17c.push(chunk("a17_amax_plus_1", key + 1, &[(r0, 1)], &c2p, M::NoSelGap, a17a::NAME_A17_SEL_GAP)?);
                a17c.push(chunk("a17_amax_minus_1", key - 1, &[(r2, 1)], "logup_sum", M::NoGapHi, a17a::NAME_A17_GAP_RANGE)?);
                a17c.push(chunk("a17_sel_2_and_minus_1", key, &[(r0, 2), (r1, P - 1)], &c2p, M::NoSelBool, a17a::NAME_A17_SEL_BOOL)?);
                a17c.push(chunk("a17_sel_sum_0", key, &[], &c2p, M::NoSelSum, a17a::NAME_A17_SEL_SUM)?);
                a17c.push(chunk("a17_sel_sum_2", key, &[(r0, 1), (r1, 1)], &c2p, M::NoSelSum, a17a::NAME_A17_SEL_SUM)?);

                let i = fx.tensor;
                let shifted = |d: i32| -> Res<(Pub, [i32; f8::N_SCALES])> {
                    let mut sc = pb.pst.scales;
                    sc[i] += d;
                    Ok((v::build_pub(step_t, pb.hyper, &sc)?, sc))
                };
                let scaled = |name: String, p: &Pub, sc, sel: &[(usize, u64)], want: &str, m: M, site: &str| -> Res<A17Ctrl> {
                    let (oc, cells) = a17_ot_forge(p, &wit, &p.pst.column, &[], sel)?;
                    let got = a17_ot_site(p, &cells);
                    if got != site {
                        return Err(format!("{name}: CPU O_tail site {got:?}, owed {site:?}"));
                    }
                    let d = format!(
                        "tensor={i} s_T {}->{} (C_k records packed under it, PubST in the header) low_tile_slot={} \
                         otail_cells={} cpu_site=\"{got}\"",
                        pb.pst.scales[i],
                        p.pst.scales[i],
                        fx.low_slot,
                        oc.len()
                    );
                    Ok(A17Ctrl { name, forge: Forge::OtailA17(oc), want: want.into(), mutant: m, scales: Some(sc), diag: d })
                };
                let (pp, sp) = shifted(1)?;
                let up = a17a::NAME_A17_OT_UPPER;
                a17c.push(scaled(format!("a17_fscale_sT_plus_1_tensor{i}"), &pp, sp, &[], "logup_sum", M::NoOtRule, up)?);
                let (_, packed) = a17_ot_forge(&pp, &wit, &pp.pst.column, &[], &[])?;
                let top = (0..a17a::A17_OT_ROWS)
                    .find(|&s| pp.ot.tile_map[s] == Some(i as u8) && packed[s][a17a::OTC_SEL] == 1)
                    .ok_or("A17 control: no selected tile in the shifted tensor")?;
                let low = [(top, 0), (fx.low_slot, 1)];
                a17c.push(scaled(format!("a17_sT_plus_1_sel_low_tile_tensor{i}"), &pp, sp, &low, "logup_sum", M::NoOtUpper, up)?);
                let (pm, sm) = shifted(-1)?;
                let tight = a17a::NAME_A17_OT_TIGHT;
                a17c.push(scaled(format!("a17_sT_minus_1_tensor{i}"), &pm, sm, &[], "o_end/c2p", M::NoOtTight, tight)?);
            }
            for c in &a17c {
                id += 1;
                if !keep(c.name.as_str()) {
                    continue;
                }
                let cf = match c.scales {
                    Some(sc) => Some(ctx_of(v::build_pub(step_t, pb.hyper, &sc)?, &cx, &wit)?),
                    None => None,
                };
                let cr = cf.as_ref().unwrap_or(&cx);
                if cf.is_some() {
                    di.set_tiles(&cr.pb)?;
                }
                let pr = prove(cr, &wit, &mut di, &mut bf, &c.forge, &vs)?;
                e1_all.extend(pr.e1.iter().copied());
                let path = o.out.join(format!("ctrl{id}_{}.zkp", c.name));
                write(&path, &pr.bytes)?;
                let (ok, out, inproc) = judge(o.verifier.as_deref(), &path, &pr.bytes, &pr.or_in, step_t, &c.want)?;
                let cm = ctx_of(v::build_pub_m(step_t, pb.hyper, &cr.pb.pst.scales, c.mutant)?, &cx, &wit)?;
                let pm = prove(&cm, &wit, &mut di, &mut bf, &c.forge, &vs)?;
                e1_all.extend(pm.e1.iter().copied());
                if cf.is_some() {
                    di.set_tiles(pb)?;
                }
                let acc = v::verify_m(&pm.bytes, &pm.or_in, step_t, c.mutant).err().map_or("ACCEPTED".to_string(), |e| format!("{}: {}", e.site, e.why));
                let rec = v::verify(&pm.bytes, &pm.or_in, step_t).err().map_or("ACCEPTED".to_string(), |e| e.site.to_string());
                let pair = acc == "ACCEPTED" && pm.open_err.is_none() && pm.sums_eq && rec != "ACCEPTED";
                rows.push(ok && pair);
                let b = &pr.rg_bad;
                println!(
                    "TV_OPT19_CTRL id={id} name={} want={} refused={ok} standalone=[{out}] inproc=[{inproc}] {} \
                     rg_off_table=(chunk {},{},{} otail {},{},{}) paired_mutant={:?} mutant_verify=[{acc}] \
                     mutant_on_record_verifier=[{rec}] mutant_open_err={:?} pair_ok={pair}",
                    c.name, c.want, c.diag, b[0], b[1], b[2], b[3], b[4], b[5], c.mutant, pm.open_err
                );
            }
            if o.only.is_some() && rows.is_empty() {
                return Err(format!("--ctrl {:?} names no control", o.only));
            }
        }
        let (refused, n_ctrl) = (rows.iter().filter(|&&x| x).count(), rows.len());

        // the evaluator scratch after the last call: every word must be 0
        sync()?;
        let ol = &bf.ol;
        let mut olin_resid = 0u64;
        for b in [&ol.part, &ol.out] {
            let mut w = Wiped(vec![0u64; b.len()]);
            b.download_secret_for_gate_test(&mut w)?;
            olin_resid += w.iter().filter(|&&x| x != 0).count() as u64;
        }
        let (ol_calls, ol_units) = (ol.calls, ol.units_done);
        drop(vs);
        drop(bf);
        drop(di);
        drop(wit);
        drop(cx);
        drain_dcache();
        GpuCommitment::free_staging();
        let (smade, swiped, sbad) = seed_counters();
        let seed_fail = (sbad + smade.abs_diff(swiped)) as u64;
        let scrub = scrub_total(&e1_all) + olin_resid + seed_fail;
        println!(
            "TV_OPT19_SCRUB total={scrub} rg={} zc={} pack={} pack_chunk={} a17={} olin_resid={olin_resid} \
             (calls {ol_calls} units {ol_units}) e1ft_runs={} seeds=(made {smade} wiped {swiped} bad {sbad})",
            rgg::rg_scrub_failures(),
            zc_scrub_failures(),
            olp::scrub_failures(),
            olp::chunk_scrub_failures(),
            a17::scrub_failures(),
            e1_all.len()
        );
        let pass_m = peak_mib <= BAR_VRAM_MIB;
        let pass_c = o.controls && refused == n_ctrl && n_ctrl == CTRL_TOTAL;
        let pass = standalone_ok && pass_m && pass_c && pass_creep && scrub == 0;
        println!(
            "TV_OPT19_VERDICT: {} TOTAL_PROVE_WALL_S={prove_s:.3} (median of {}) STANDALONE_VERIFY_S={verify_s} \
             PEAK_VRAM_MIB={peak_mib:.0}/{BAR_VRAM_MIB:.0} ({}) PASS1_PEAK_VRAM_MIB={pass1_mib:.0} (target \
             {BAR_PASS1_MIB:.0}, {}) VRAM_CREEP_MIB={:.1} ({}) controls={refused}/{n_ctrl} of {CTRL_TOTAL} ({}) \
             scrub_failures={scrub} standalone={}",
            if pass { "PASS" } else { "FAIL" },
            o.reps,
            if pass_m { "ok" } else { "over" },
            if pass1_mib <= BAR_PASS1_MIB { "met" } else { "missed" },
            cr_peak.max(cr_p1).max(cr_post),
            if pass_creep { "ok" } else { "not met" },
            if pass_c { "ok" } else { "short" },
            if o.verifier.is_some() { if standalone_ok { "VERIFIED" } else { "FAILED" } } else { "not run" },
        );
        println!("TV_OPT19_OPEN conditions ({}):", v::COND_NAMES.len());
        for (i, c) in v::COND_NAMES.iter().enumerate() {
            println!("TV_OPT19_OPEN c{} {c}", i + 1);
        }
        Ok(pass)
    }

    pub fn run() -> i32 {
        if std::env::args().any(|a| a == "--probe-witness") {
            return match probe_witness(0x7_0F19_5EED, DEFAULT_STEP_T) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("TV_OPT19_PROBE ERROR {e}");
                    1
                }
            };
        }
        match run_inner() {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(e) => {
                eprintln!("TV_OPT19_PROVE ERROR {e}");
                println!("TV_OPT19_VERDICT: FAIL error={e:?}");
                1
            }
        }
    }
}

fn main() {
    if let Some(m) = zkml_proto::resident::model::sound::test_seed_private_refusal() {
        eprintln!("{m}");
        std::process::exit(2);
    }
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "test-support"))]
    {
        std::process::exit(prove::run());
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3", feature = "test-support")))]
    {
        eprintln!("tv_opt19_prove needs --features cuda_kernels,field_k3,skel,test-support (skel for the library)");
        std::process::exit(2);
    }
}
