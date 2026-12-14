//! A9 exact FP32 RNE AdamW and the A10 global clip: GPU FFI and the device-resident
//! optimizer driver. Author: Deepak Buddha.
//!
//! Wraps the constant-flow `sm_90` kernels of `cuda/tv/fp32_rne.cu`; device first, no
//! host fallback on any GPU entry point.
//!
//! * A10 (TV-C07): `nu = SUM g_i^2` as 1 FP32 RNE pairwise tree over `2^24` leaves
//!   (decision C-D2), then `c = min(max_norm / (sqrt(nu) + clip_eps), 1)`. `c` lives in
//!   1 device word; the AdamW kernels read it by pointer, never as an argument. The A10
//!   verifier writes its own copy of the verified `c`, and the A9 verifier reads only
//!   that copy, so a `c` changed after A10 verifies is refused.
//! * C-D4: the public step words come from an FP32 RNE chain on device
//!   ([`hyper_gpu`]), the twin of `fp32_rne_ref::adam_hyper`; no `f64`, no `powi`.
//! * TV-C06: [`AdamRecipe::validate`] refuses `lr <= 0` and every word outside its
//!   domain at each entry point, and the device chain refuses them again.
//! * [`AdamwDevState`] keeps W, m and v on device from step to step; no secret word
//!   goes to the host. Secret device buffers are zeroed before release (R-SC3); host
//!   test buffers are zeroed on drop ([`HostScrub`]). [`StepHooks`] run between each
//!   prover and its verifier with the records still on device (Stage C.1 and C.2).
//! * P1-5: [`oracle6_to_master_grad`] moves `g_embedding` from the Oracle-6 order
//!   (V x d) to the master order, which is the Oracle-5 order (d x V), on device.

#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
#[cfg(feature = "cuda_kernels")]
use std::marker::PhantomData;
#[cfg(feature = "cuda_kernels")]
use std::ptr::null_mut;
#[cfg(feature = "cuda_kernels")]
use std::time::Instant;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const TV_P: u64 = 0xFFFF_FFFF_0000_0001;
/// FP32 bit pattern of `1.0f32`.
pub const ONE_F32_BITS: u32 = 0x3F80_0000;
/// Cells per single FP32 RNE gadget record (`TV_CELLS`).
pub const TV_CELLS: usize = 48;
/// Start offset of the shared rounding core in a 48-cell record (`TV_CORE0`).
pub const TV_CORE0: usize = 24;
/// Exact FP32 RNE op records per AdamW parameter (`TV_ADAM_OPS`).
pub const TV_ADAM_OPS: usize = 15;
/// Total Goldilocks `u64` witness cells per AdamW parameter (`15 * 48 = 720`).
pub const TV_ADAM_CELLS_PER_PARAM: usize = TV_ADAM_OPS * TV_CELLS;
/// Llama Nano 8M trainable parameter count (tied embedding + 8 layers + final norm).
pub const LLAMA_NANO_8M_PARAMS: usize = 8_655_104;
/// A9 records per chunk (`524,288` params -> 2.81 GiB of records on device).
pub const DEFAULT_CHUNK_ELEMS: usize = 1 << 19;
/// Leaves of the A10 norm tree at Llama Nano 8M.
pub const NORM_TREE_LOG: u32 = 24;
/// Words of the C-D4 chain (`TV_HYPER_WORDS`).
pub const TV_HYPER_WORDS: usize = 14;
/// A10 tail records: sqrt, add, div, min (`A10_TAIL`).
pub const A10_TAIL: u64 = 4;

// Refusal status bits matching `cuda/tv/fp32_rne.cu`.
pub const TV_ERR_NANINF: u32 = 1;
pub const TV_ERR_OVERFLOW: u32 = 2;
pub const TV_ERR_DIV0: u32 = 4;
pub const TV_ERR_NEGSQRT: u32 = 8;
pub const TV_ERR_RANGE: u32 = 16;
pub const TV_ERR_SIGN: u32 = 32;
pub const TV_ERR_HYPER: u32 = 64;

/// Llama Nano 8M shape: vocab `2^12`, width 256, 8 layers.
pub const NANO_VOCAB_LOG: u32 = 12;
pub const NANO_VOCAB: usize = 1 << NANO_VOCAB_LOG;
pub const NANO_D_MODEL: usize = 256;
pub const NANO_LAYERS: usize = 8;
/// The 75th `ORACLE_MODEL` slot: the tied unembedding, the embedding's words.
pub const UNEMBEDDING_SLOT: &str = "unembedding";

// AdamW 15-op record indices matching `enum { AO_G1 = 0, ..., AO_W2 }`.
pub const AO_G1: usize = 0;
pub const AO_W1: usize = 1;
pub const AO_T1: usize = 2;
pub const AO_T2: usize = 3;
pub const AO_M1: usize = 4;
pub const AO_GG: usize = 5;
pub const AO_T3: usize = 6;
pub const AO_T4: usize = 7;
pub const AO_V1: usize = 8;
pub const AO_SV: usize = 9;
pub const AO_DD: usize = 10;
pub const AO_DEN: usize = 11;
pub const AO_U: usize = 12;
pub const AO_T5: usize = 13;
pub const AO_W2: usize = 14;

// Core cell offsets (+ TV_CORE0) matching `cuda/tv/fp32_rne.cu`.
pub const K_S: usize = 0;
pub const K_N: usize = 1;
pub const K_EX: usize = 2;
pub const K_ERAW: usize = 3;
pub const K_L: usize = 4;
pub const K_D: usize = 5;
pub const K_LSH: usize = 6;
pub const K_DPOS: usize = 7;
pub const K_NSH: usize = 8;
pub const K_Q: usize = 9;
pub const K_G: usize = 10;
pub const K_RLO: usize = 11;
pub const K_SR: usize = 12;
pub const K_SS: usize = 13;
pub const K_INV: usize = 14;
pub const K_LSB: usize = 15;
pub const K_INC: usize = 16;
pub const K_OUT: usize = 17;
pub const K_CARRY: usize = 18;
pub const K_E1: usize = 19;
pub const K_EFIN: usize = 20;
pub const K_E: usize = 21;
pub const K_F: usize = 22;
pub const K_H: usize = 23;

/// The public optimizer recipe as FP32 bit patterns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdamRecipe {
    pub lr: u32,
    pub wd: u32,
    pub beta1: u32,
    pub beta2: u32,
    pub eps: u32,
    pub max_norm: u32,
    pub clip_eps: u32,
}

impl AdamRecipe {
    /// Llama Nano 8M: lr 6e-4, weight decay 0.1, betas (0.9, 0.95), eps 1e-8, max_norm 1.0,
    /// clip eps 1e-6 (PyTorch `clip_grad_norm_`).
    pub const NANO: AdamRecipe = AdamRecipe {
        lr: 0x3A1D_4952,
        wd: 0x3DCC_CCCD,
        beta1: 0x3F66_6666,
        beta2: 0x3F73_3333,
        eps: 0x322B_CC77,
        max_norm: 0x3F80_0000,
        clip_eps: 0x3586_37BD,
    };

    /// TV-C06: finite `lr > 0`, `wd >= 0`, `0 <= beta1 < 1`, `0 <= beta2 < 1`,
    /// `eps > 0`, `max_norm > 0`, `clip_eps > 0` (`-0` is 0). Public words only.
    pub fn validate(&self) -> Result<(), String> {
        let key = |b: u32| b & 0x7FFF_FFFF;
        let pos = |b: u32| (b >> 31) == 0 && key(b) != 0 && key(b) < 0x7F80_0000;
        let nonneg = |b: u32| ((b >> 31) == 0 || key(b) == 0) && key(b) < 0x7F80_0000;
        let unit = |b: u32| ((b >> 31) == 0 || key(b) == 0) && key(b) < ONE_F32_BITS;
        let checks = [
            ("lr", self.lr, pos(self.lr), "> 0"),
            ("wd", self.wd, nonneg(self.wd), ">= 0"),
            ("beta1", self.beta1, unit(self.beta1), "in [0, 1)"),
            ("beta2", self.beta2, unit(self.beta2), "in [0, 1)"),
            ("eps", self.eps, pos(self.eps), "> 0"),
            ("max_norm", self.max_norm, pos(self.max_norm), "> 0"),
            ("clip_eps", self.clip_eps, pos(self.clip_eps), "> 0"),
        ];
        for (name, bits, ok, want) in checks {
            if !ok {
                return Err(format!("AdamRecipe: {name} = {bits:#010x} must be finite and {want}"));
            }
        }
        Ok(())
    }
}

/// 1 trainable tensor in the `ORACLE_MODEL` (master) order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub len: usize,
    /// Weight decay applies (matrices and the embedding; not the norm gains).
    pub decay: bool,
}

/// The trainable tensors of the Llama Nano 8M shape with `layers` layers, in the
/// `ORACLE_MODEL` order: embedding (d x V), gate/up/down, wq/wo, wk/wv, the layer
/// norms, final_norm. At 8 layers: 74 tensors, `8,655,104` words; the 75th slot,
/// [`UNEMBEDDING_SLOT`], holds the embedding's words in the same (d x V) order.
pub fn nano_model_specs(layers: usize) -> Vec<TensorSpec> {
    let mut v = Vec::with_capacity(2 + layers * 9);
    let mut push = |name: String, len: usize, decay: bool| v.push(TensorSpec { name, len, decay });
    push("embedding".into(), NANO_VOCAB * NANO_D_MODEL, true);
    for l in 0..layers {
        for kind in ["gate", "up", "down"] {
            push(format!("{kind}_{l}"), 1 << 18, true);
        }
    }
    for l in 0..layers {
        for kind in ["wq", "wo"] {
            push(format!("{kind}_{l}"), 1 << 16, true);
        }
    }
    for l in 0..layers {
        for kind in ["wk", "wv"] {
            push(format!("{kind}_{l}"), 1 << 14, true);
        }
    }
    for l in 0..layers {
        push(format!("attn_norm_{l}"), NANO_D_MODEL, false);
        push(format!("mlp_norm_{l}"), NANO_D_MODEL, false);
    }
    push("final_norm".into(), NANO_D_MODEL, false);
    v
}

/// The public A9 words of 1 step. Byte-exact mirror of `struct TvAdamHyper` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TvAdamHyper {
    /// `1 - lr * wd`.
    pub wdfac: u32,
    pub b1: u32,
    /// `1 - beta1`.
    pub omb1: u32,
    pub b2: u32,
    /// `1 - beta2`.
    pub omb2: u32,
    /// `sqrt(1 - beta2^t)`.
    pub bc2s: u32,
    pub eps: u32,
    /// `-(lr / (1 - beta1^t))`.
    pub negstep: u32,
}

const _: () = assert!(std::mem::size_of::<TvAdamHyper>() == 32);
const _: () = assert!(std::mem::align_of::<TvAdamHyper>() == 4);

impl TvAdamHyper {
    /// The first 8 of the 14 C-D4 words (the A9 op order uses these).
    pub fn from_words(w: &[u32; TV_HYPER_WORDS]) -> Self {
        Self { wdfac: w[0], b1: w[1], omb1: w[2], b2: w[3], omb2: w[4], bc2s: w[5], eps: w[6], negstep: w[7] }
    }

    /// Refuse NaN or Inf in any word and a zero `bc2s` divisor.
    pub fn validate(&self) -> Result<(), String> {
        let fields = [
            ("wdfac", self.wdfac),
            ("b1", self.b1),
            ("omb1", self.omb1),
            ("b2", self.b2),
            ("omb2", self.omb2),
            ("bc2s", self.bc2s),
            ("eps", self.eps),
            ("negstep", self.negstep),
        ];
        for (name, bits) in fields {
            if ((bits >> 23) & 0xFF) == 0xFF {
                return Err(format!("TvAdamHyper: {name} is NaN or Inf ({bits:#010x})"));
            }
        }
        if (self.bc2s & 0x7FFF_FFFF) == 0 {
            return Err("TvAdamHyper: bc2s must be nonzero".into());
        }
        Ok(())
    }
}

/// `log2` of the A10 tree size for `n` leaves (`2^24` at Llama Nano 8M).
pub fn norm_tree_log(n: usize) -> u32 {
    n.max(1).next_power_of_two().trailing_zeros()
}

/// A host vector zeroed with volatile writes on drop (test and init buffers). Build it
/// at its final length ([`HostScrub::zeroed`]) so no reallocation leaves a stale copy.
pub struct HostScrub<T: Copy + Default>(Vec<T>);

impl<T: Copy + Default> HostScrub<T> {
    pub fn zeroed(n: usize) -> Self {
        Self(vec![T::default(); n])
    }
}

impl<T: Copy + Default> std::ops::Deref for HostScrub<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Copy + Default> std::ops::DerefMut for HostScrub<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T: Copy + Default> Drop for HostScrub<T> {
    fn drop(&mut self) {
        for x in self.0.iter_mut() {
            // SAFETY: `x` is a valid exclusive reference into the live vector.
            unsafe { std::ptr::write_volatile(x as *mut T, T::default()) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Host twin of [`oracle6_to_master_grad`]: `out[k V + v] = g6[v d + k]` on the first
/// `V d` words, the rest copied.
pub fn oracle6_to_master_host(g6: &[u32], vocab: usize, d_model: usize) -> Result<HostScrub<u32>, String> {
    let e = vocab
        .checked_mul(d_model)
        .filter(|&e| e <= g6.len())
        .ok_or_else(|| format!("oracle6_to_master_host: V {vocab} x d {d_model} exceeds n {}", g6.len()))?;
    let mut out = HostScrub::zeroed(g6.len());
    for v in 0..vocab {
        for k in 0..d_model {
            out[k * vocab + v] = g6[v * d_model + k];
        }
    }
    out[e..].copy_from_slice(&g6[e..]);
    Ok(out)
}

/// Planted tampers of 1 step (negative controls). Each acts on device between the
/// prover and the verifier of its stage; no secret word is read on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepTamper {
    None,
    /// Flip `bit_mask` in `w_next[index]`.
    FlipWNext { index: usize, bit_mask: u32 },
    /// Flip `bit_mask` in `m_next[index]`.
    FlipMNext { index: usize, bit_mask: u32 },
    /// Flip `bit_mask` in `v_next[index]`.
    FlipVNext { index: usize, bit_mask: u32 },
    /// Flip the low bit (kept canonical) of A9 cell `(index, op, cell)`.
    FlipRecordCell { index: usize, op: usize, cell: usize },
    /// Flip `bit_mask` in the device clip word after the A10 prover.
    FlipClip { bit_mask: u32 },
    /// Overwrite the device clip word with `1.0` after the A10 prover.
    ForceClipOne,
    /// Flip the low bit (kept canonical) of A10 cell `(record, cell)`.
    FlipNormCell { record: u64, cell: usize },
    /// Flip `bit_mask` in the prover's clip word after the A10 verifier and
    /// before the A9 prover (the split between the 2 verifiers).
    FlipClipAfterA10 { bit_mask: u32 },
}

impl StepTamper {
    /// Refuse a tamper that names an item outside `n` parameters.
    pub fn check(&self, n: usize) -> Result<(), String> {
        match *self {
            StepTamper::FlipWNext { index, .. } | StepTamper::FlipMNext { index, .. } | StepTamper::FlipVNext { index, .. }
                if index >= n =>
            {
                Err(format!("StepTamper: index {index} >= n {n}"))
            }
            StepTamper::FlipRecordCell { index, op, cell } if index >= n || op >= TV_ADAM_OPS || cell >= TV_CELLS => {
                Err(format!("StepTamper: A9 cell ({index}, {op}, {cell}) outside (n {n}, 15, 48)"))
            }
            StepTamper::FlipNormCell { cell, .. } if cell >= TV_CELLS => Err(format!("StepTamper: A10 cell {cell} >= 48")),
            _ => Ok(()),
        }
    }
}

/// The A10 run of 1 step.
#[derive(Clone, Copy, Debug, Default)]
pub struct A10Report {
    pub records: u64,
    pub reject: u64,
    pub accept: u64,
    pub refused: u64,
    pub clip_ms: f64,
    pub verify_ms: f64,
}

/// 1 composed step (A10 then A9) and its verifier counts.
#[derive(Clone, Copy, Debug)]
pub struct StepReport {
    pub t: u32,
    pub hyper: [u32; TV_HYPER_WORDS],
    pub a10: A10Report,
    pub params: u64,
    pub a9_reject: u64,
    pub a9_accept: u64,
    pub a9_refused: u64,
    pub step_ms: f64,
    pub verify_ms: f64,
    pub committed: bool,
}

impl StepReport {
    /// Rejected items over both verifiers.
    pub fn rejects(&self) -> u64 {
        self.a10.reject + self.a9_reject
    }
    /// Every record accepted, every parameter accepted, no refusal.
    pub fn clean(&self) -> bool {
        self.rejects() == 0
            && self.a10.refused == 0
            && self.a9_refused == 0
            && self.a10.accept == self.a10.records
            && self.a9_accept == self.params
    }
}

/// Options of [`AdamwDevState::step`]: `commit` swaps in the new state when the step
/// verifies clean; a tampered step never commits.
#[derive(Clone, Copy, Debug)]
pub struct StepOpts {
    pub commit: bool,
    pub tamper: StepTamper,
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn tv_fp32_rne_adamw_dc_launch(
        n: u32,
        w: *const u32,
        m: *const u32,
        v: *const u32,
        g: *const u32,
        dmask: *const u8,
        h: TvAdamHyper,
        d_clip_c: *const u32,
        w_out: *mut u32,
        m_out: *mut u32,
        v_out: *mut u32,
        st: *mut u32,
        cells: *mut u64,
        stream: *mut c_void,
    ) -> i32;
    fn tv_fp32_rne_adamw_dc_verify_launch(
        n: u32,
        w: *const u32,
        m: *const u32,
        v: *const u32,
        g: *const u32,
        dmask: *const u8,
        h: TvAdamHyper,
        d_clip_c: *const u32,
        w_out: *const u32,
        m_out: *const u32,
        v_out: *const u32,
        cells: *const u64,
        fail: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn tv_a10_record_count(n: u32, log_n: u32) -> u64;
    fn tv_a10_clip_launch(
        n: u32,
        log_n: u32,
        g: *const u32,
        rec: *mut u64,
        rec_cap: u64,
        va: *mut u32,
        vb: *mut u32,
        max_norm: u32,
        clip_eps: u32,
        d_clip_c: *mut u32,
        st: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn tv_a10_verify_launch(
        n: u32,
        log_n: u32,
        g: *const u32,
        rec: *const u64,
        rec_cap: u64,
        max_norm: u32,
        clip_eps: u32,
        d_clip_c: *const u32,
        d_clip_v: *mut u32,
        cnt: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn tv_a10_forge_spine_launch(
        n: u32,
        log_n: u32,
        rec: *mut u64,
        rec_cap: u64,
        max_norm: u32,
        clip_eps: u32,
        d_clip_c: *mut u32,
        q: u64,
        g: u64,
        rlo: u64,
        stream: *mut c_void,
    ) -> i32;
    fn tv_adamw_forge_gg_launch(
        h: TvAdamHyper,
        i: u32,
        cells: *mut u64,
        w_out: *mut u32,
        v_out: *mut u32,
        q: u64,
        g: u64,
        rlo: u64,
        stream: *mut c_void,
    ) -> i32;
    fn tv_adam_hyper_launch(hp: *const u32, t: u32, out: *mut u32, st: *mut u32, stream: *mut c_void) -> i32;
    fn tv_opt_transpose_launch(log_rows: u32, cols: u32, src: *const u32, dst: *mut u32, stream: *mut c_void) -> i32;
    fn tv_opt_copy_launch(n: u32, src: *const u32, dst: *mut u32, stream: *mut c_void) -> i32;
    fn tv_opt_mont_launch(n: u32, src: *const u32, dst: *mut u64, stream: *mut c_void) -> i32;
    fn tv_opt_xor_launch(buf: *mut u32, idx: u64, mask: u32, stream: *mut c_void) -> i32;
    fn tv_opt_flip_launch(buf: *mut u64, idx: u64, stream: *mut c_void) -> i32;
    fn tv_opt_set_launch(buf: *mut u32, idx: u64, val: u32, stream: *mut c_void) -> i32;
    fn tv_opt_cmp_launch(n: u32, a: *const u32, b: *const u32, cnt: *mut u32, stream: *mut c_void) -> i32;
    fn tv_opt_nz_launch(n: u32, a: *const u32, cnt: *mut u32, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda_kernels")]
fn rc(site: &str, code: i32) -> Result<(), String> {
    if code == 0 { Ok(()) } else { Err(format!("{site}: CUDA error {code}")) }
}

#[cfg(feature = "cuda_kernels")]
fn n32(site: &str, n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{site}: n={n} exceeds u32::MAX"))
}

/// Marker for plain integer device buffer elements.
#[cfg(feature = "cuda_kernels")]
pub trait DevWord: Copy {}
#[cfg(feature = "cuda_kernels")]
impl DevWord for u8 {}
#[cfg(feature = "cuda_kernels")]
impl DevWord for u32 {}
#[cfg(feature = "cuda_kernels")]
impl DevWord for u64 {}

/// RAII typed device allocation routed through `k2_ffi` (devpool + R-SC3 scrub). A
/// secret buffer is zeroed before release and refuses every copy to the host.
#[cfg(feature = "cuda_kernels")]
pub struct DevSlice<T: DevWord> {
    ptr: *mut c_void,
    len: usize,
    bytes: usize,
    secret: bool,
    _t: PhantomData<T>,
}

#[cfg(feature = "cuda_kernels")]
impl<T: DevWord> DevSlice<T> {
    /// Allocate `len` elements on device.
    pub fn alloc(len: usize, secret: bool) -> Result<Self, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("DevSlice::alloc: byte size overflow")?;
        if bytes == 0 {
            return Ok(Self { ptr: null_mut(), len: 0, bytes: 0, secret, _t: PhantomData });
        }
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: `ptr` is a valid out-pointer for `zkml_1to1_k2_malloc`.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_malloc(&mut ptr, bytes) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("DevSlice::alloc({bytes} B): CUDA malloc failed (rc={rc})"));
        }
        Ok(Self { ptr, len, bytes, secret, _t: PhantomData })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_secret(&self) -> bool {
        self.secret
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    /// Device pointer to element `off < len`.
    pub fn ptr_at(&self, off: usize) -> Result<*const T, String> {
        if off >= self.len {
            return Err(format!("DevSlice::ptr_at: off {off} >= len {}", self.len));
        }
        // SAFETY: `off < len`, so the offset stays inside the allocation.
        Ok(unsafe { (self.ptr as *const T).add(off) })
    }

    /// Mutable device pointer to element `off < len`.
    pub fn mut_ptr_at(&mut self, off: usize) -> Result<*mut T, String> {
        if off >= self.len {
            return Err(format!("DevSlice::mut_ptr_at: off {off} >= len {}", self.len));
        }
        // SAFETY: `off < len`, so the offset stays inside the allocation.
        Ok(unsafe { (self.ptr as *mut T).add(off) })
    }

    /// Fill the first `count` elements with byte `val` on stream 0 (synced).
    pub fn memset_prefix(&mut self, count: usize, val: u8) -> Result<(), String> {
        if count > self.len {
            return Err(format!("DevSlice::memset_prefix: count {count} > len {}", self.len));
        }
        let nbytes = count * std::mem::size_of::<T>();
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: `[self.ptr .. self.ptr + nbytes)` is a live device range.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset(self.ptr, val as i32, nbytes, null_mut()) };
        if rc != 0 {
            return Err(format!("DevSlice::memset_prefix({nbytes} B): failed (rc={rc})"));
        }
        Ok(())
    }

    /// Copy `src` from host into the prefix `[0..src.len())` on stream 0 (synced).
    pub fn upload_prefix(&mut self, src: &[T]) -> Result<(), String> {
        if src.len() > self.len {
            return Err(format!("DevSlice::upload_prefix: src {} > cap {}", src.len(), self.len));
        }
        let nbytes = std::mem::size_of_val(src);
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` holds at least `nbytes` of device memory; `src` is valid.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(self.ptr, src.as_ptr() as *const c_void, nbytes, null_mut(), 0)
        };
        if rc != 0 {
            return Err(format!("DevSlice::upload_prefix({nbytes} B): H2D failed (rc={rc})"));
        }
        Ok(())
    }

    /// Copy the prefix `[0..dst.len())` to the host (stream 0, synced). Refused on a
    /// secret buffer.
    pub fn download_prefix(&self, dst: &mut [T]) -> Result<(), String> {
        if self.secret {
            return Err("DevSlice::download_prefix: refused on a secret buffer".into());
        }
        if dst.len() > self.len {
            return Err(format!("DevSlice::download_prefix: dst {} > cap {}", dst.len(), self.len));
        }
        let nbytes = std::mem::size_of_val(dst);
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` holds at least `nbytes` of device memory; `dst` is valid.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr as *const c_void, nbytes, null_mut())
        };
        if rc != 0 {
            return Err(format!("DevSlice::download_prefix({nbytes} B): D2H failed (rc={rc})"));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda_kernels")]
impl<T: DevWord> Drop for DevSlice<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        // SAFETY: `self.ptr` was allocated by `zkml_1to1_k2_malloc` of size `self.bytes`.
        unsafe {
            if self.secret && self.bytes > 0 {
                let _ = crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset(self.ptr, 0, self.bytes, null_mut());
                let _ = crate::gpu1to1::k2_ffi::zkml_1to1_k2_free_scrubbed(self.ptr, null_mut());
            } else {
                let _ = crate::gpu1to1::k2_ffi::zkml_1to1_k2_free(self.ptr);
            }
        }
        self.ptr = null_mut();
    }
}

#[cfg(feature = "cuda_kernels")]
fn sync_stream0(site: &str) -> Result<(), String> {
    // SAFETY: synchronizes legacy stream 0 with no pointer arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 {
        return Err(format!("{site}: stream sync failed (rc={rc})"));
    }
    Ok(())
}

/// `[reject, accept]` counters on device; only these 2 public words reach the host.
#[cfg(feature = "cuda_kernels")]
struct DevCount(DevSlice<u32>);

#[cfg(feature = "cuda_kernels")]
impl DevCount {
    fn new() -> Result<Self, String> {
        let mut d = DevSlice::<u32>::alloc(2, false)?;
        d.memset_prefix(2, 0)?;
        Ok(Self(d))
    }
    fn ptr(&mut self) -> *mut u32 {
        self.0.as_mut_ptr()
    }
    fn read(&self) -> Result<(u64, u64), String> {
        sync_stream0("DevCount::read")?;
        let mut h = [0u32; 2];
        self.0.download_prefix(&mut h)?;
        Ok((h[0] as u64, h[1] as u64))
    }
}

#[cfg(feature = "cuda_kernels")]
fn need(site: &str, name: &str, have: usize, n: usize) -> Result<(), String> {
    if have < n { Err(format!("{site}: buffer {name} len {have} < {n}")) } else { Ok(()) }
}

/// Device compare of the first `n` words: `(mismatches, matches)`.
#[cfg(feature = "cuda_kernels")]
pub fn cmp_dev(a: &DevSlice<u32>, b: &DevSlice<u32>, n: usize) -> Result<(u64, u64), String> {
    need("cmp_dev", "a", a.len(), n)?;
    need("cmp_dev", "b", b.len(), n)?;
    let mut cnt = DevCount::new()?;
    // SAFETY: both buffers hold at least `n` words; `cnt` holds 2.
    rc("tv_opt_cmp_launch", unsafe { tv_opt_cmp_launch(n32("cmp_dev", n)?, a.as_ptr(), b.as_ptr(), cnt.ptr(), null_mut()) })?;
    cnt.read()
}

/// `(nonzero, zero)` counts of the first `n` words, on device.
#[cfg(feature = "cuda_kernels")]
pub fn nz_dev(a: &DevSlice<u32>, n: usize) -> Result<(u64, u64), String> {
    need("nz_dev", "a", a.len(), n)?;
    let mut cnt = DevCount::new()?;
    // SAFETY: `a` holds at least `n` words; `cnt` holds 2.
    rc("tv_opt_nz_launch", unsafe { tv_opt_nz_launch(n32("nz_dev", n)?, a.as_ptr(), cnt.ptr(), null_mut()) })?;
    cnt.read()
}

/// Montgomery words `x R mod p` (`R = 2^64 mod p`) of the first `n` words of `src`:
/// the field elements of the FP32 bit patterns in the form the C2' commit reads.
#[cfg(feature = "cuda_kernels")]
pub fn mont_dev(src: &DevSlice<u32>, dst: &mut DevSlice<u64>, n: usize) -> Result<(), String> {
    need("mont_dev", "src", src.len(), n)?;
    need("mont_dev", "dst", dst.len(), n)?;
    // SAFETY: both buffers hold at least `n` elements.
    rc("tv_opt_mont_launch", unsafe { tv_opt_mont_launch(n32("mont_dev", n)?, src.as_ptr(), dst.as_mut_ptr(), null_mut()) })?;
    sync_stream0("mont_dev")
}

/// Device copy of the first `n` words.
#[cfg(feature = "cuda_kernels")]
pub fn copy_dev(src: &DevSlice<u32>, dst: &mut DevSlice<u32>, n: usize) -> Result<(), String> {
    need("copy_dev", "src", src.len(), n)?;
    need("copy_dev", "dst", dst.len(), n)?;
    // SAFETY: both buffers hold at least `n` words.
    rc("tv_opt_copy_launch", unsafe { tv_opt_copy_launch(n32("copy_dev", n)?, src.as_ptr(), dst.as_mut_ptr(), null_mut()) })?;
    sync_stream0("copy_dev")
}

/// Flip `mask` in word `idx` on device (tamper controls; no host read).
#[cfg(feature = "cuda_kernels")]
pub fn xor_dev(buf: &mut DevSlice<u32>, idx: usize, mask: u32) -> Result<(), String> {
    let p = buf.mut_ptr_at(idx)?;
    // SAFETY: `p` points at a live word of `buf`; the kernel touches only it.
    rc("tv_opt_xor_launch", unsafe { tv_opt_xor_launch(p, 0, mask, null_mut()) })?;
    sync_stream0("xor_dev")
}

#[cfg(feature = "cuda_kernels")]
fn set_dev(buf: &mut DevSlice<u32>, idx: usize, val: u32) -> Result<(), String> {
    let p = buf.mut_ptr_at(idx)?;
    // SAFETY: `p` points at a live word of `buf`.
    rc("tv_opt_set_launch", unsafe { tv_opt_set_launch(p, 0, val, null_mut()) })?;
    sync_stream0("set_dev")
}

#[cfg(feature = "cuda_kernels")]
fn flip_cell_dev(buf: &mut DevSlice<u64>, idx: usize) -> Result<(), String> {
    let p = buf.mut_ptr_at(idx)?;
    // SAFETY: `p` points at a live cell of `buf`.
    rc("tv_opt_flip_launch", unsafe { tv_opt_flip_launch(p, 0, null_mut()) })?;
    sync_stream0("flip_cell_dev")
}

/// P1-5 layout adapter on device: `g6` holds `g_embedding` as Oracle 6 does, (V x d)
/// with `V = 2^vocab_log`; `g` gets the master order, (d x V) on the first `V d` words
/// (the Oracle-5 order of both vocab slots), every later word copied.
#[cfg(feature = "cuda_kernels")]
pub fn oracle6_to_master_grad(
    g6: &DevSlice<u32>,
    g: &mut DevSlice<u32>,
    n: usize,
    vocab_log: u32,
    d_model: usize,
) -> Result<(), String> {
    if vocab_log > 31 {
        return Err(format!("oracle6_to_master_grad: vocab_log {vocab_log} > 31"));
    }
    let e = (1usize << vocab_log).checked_mul(d_model).ok_or("oracle6_to_master_grad: V d overflows")?;
    if e > n {
        return Err(format!("oracle6_to_master_grad: vocab block {e} > n {n}"));
    }
    need("oracle6_to_master_grad", "g6", g6.len(), n)?;
    need("oracle6_to_master_grad", "g", g.len(), n)?;
    let d = n32("oracle6_to_master_grad", d_model)?;
    // SAFETY: both buffers hold at least `n >= V d` words.
    rc("tv_opt_transpose_launch", unsafe { tv_opt_transpose_launch(vocab_log, d, g6.as_ptr(), g.as_mut_ptr(), null_mut()) })?;
    if n > e {
        let (src, dst) = (g6.ptr_at(e)?, g.mut_ptr_at(e)?);
        // SAFETY: `[e, n)` lies inside both buffers.
        rc("tv_opt_copy_launch", unsafe { tv_opt_copy_launch(n32("oracle6_to_master_grad", n - e)?, src, dst, null_mut()) })?;
    }
    sync_stream0("oracle6_to_master_grad")
}

/// The 14 C-D4 words of step `t` on device: `{wdfac, b1, omb1, b2, omb2, bc2s, eps,
/// negstep, b1_pow, b2_pow, bc1, bc2, inv_bc1, inv_sqrt_bc2}`. Public words.
#[cfg(feature = "cuda_kernels")]
pub fn hyper_gpu(r: &AdamRecipe, t: u32) -> Result<[u32; TV_HYPER_WORDS], String> {
    r.validate()?;
    if t == 0 {
        return Err("hyper_gpu: step index t starts at 1".into());
    }
    let (w, s) = hyper_dev_status(r.lr, r.wd, r.beta1, r.beta2, r.eps, t)?;
    if s != 0 {
        return Err(format!("hyper_gpu: t={t} refused on device (status {s:#x})"));
    }
    Ok(w)
}

/// The device C-D4 chain with no host check: the 14 words and the device status
/// (`TV_ERR_HYPER` for a word outside its domain). The launcher refuses `t = 0`.
/// For the TV-C06 controls; [`hyper_gpu`] is the checked entry.
#[cfg(feature = "cuda_kernels")]
pub fn hyper_dev_status(
    lr: u32,
    wd: u32,
    beta1: u32,
    beta2: u32,
    eps: u32,
    t: u32,
) -> Result<([u32; TV_HYPER_WORDS], u32), String> {
    let mut hp = DevSlice::<u32>::alloc(5, false)?;
    hp.upload_prefix(&[lr, wd, beta1, beta2, eps])?;
    let mut out = DevSlice::<u32>::alloc(TV_HYPER_WORDS, false)?;
    out.memset_prefix(TV_HYPER_WORDS, 0)?;
    let mut st = DevSlice::<u32>::alloc(1, false)?;
    st.memset_prefix(1, 0)?;
    // SAFETY: `hp` holds 5 words, `out` 14, `st` 1.
    rc("tv_adam_hyper_launch", unsafe { tv_adam_hyper_launch(hp.as_ptr(), t, out.as_mut_ptr(), st.as_mut_ptr(), null_mut()) })?;
    sync_stream0("hyper_dev_status")?;
    let mut s = [0u32; 1];
    st.download_prefix(&mut s)?;
    let mut w = [0u32; TV_HYPER_WORDS];
    out.download_prefix(&mut w)?;
    Ok((w, s[0]))
}

/// The A10 clip coefficient: 1 secret device word. No method reads it on the host.
#[cfg(feature = "cuda_kernels")]
pub struct DevClip {
    c: DevSlice<u32>,
}

#[cfg(feature = "cuda_kernels")]
impl DevClip {
    fn new() -> Result<Self, String> {
        Ok(Self { c: DevSlice::alloc(1, true)? })
    }
    pub fn as_ptr(&self) -> *const u32 {
        self.c.as_ptr()
    }
}

/// 1 A10 run: the prover's clip word, the A10 verifier's copy of the verified
/// word, and the counts. The A9 prover reads `clip`; the A9 verifier reads
/// `verified`.
#[cfg(feature = "cuda_kernels")]
pub struct A10Out {
    pub clip: DevClip,
    pub verified: DevClip,
    pub report: A10Report,
}

/// The A10 witness between its prover and its verifier, on device (hook view):
/// `records` records of 48 cells in `rec`, and the prover's clip word.
#[cfg(feature = "cuda_kernels")]
pub struct A10Witness<'a> {
    pub n: usize,
    pub log_n: u32,
    pub records: u64,
    pub recipe: AdamRecipe,
    pub rec: &'a mut DevSlice<u64>,
    pub clip: &'a mut DevClip,
}

/// 1 A9 chunk between its prover and its verifier, on device (hook view). The
/// chunk is parameters `[off, off + len)`; `cells` holds its `len * 15` records;
/// the `*_next` buffers hold all `n` words of the new state.
#[cfg(feature = "cuda_kernels")]
pub struct A9Chunk<'a> {
    pub t: u32,
    pub off: usize,
    pub len: usize,
    pub hyper: TvAdamHyper,
    pub cells: &'a mut DevSlice<u64>,
    pub clip: &'a DevClip,
    pub w_next: &'a mut DevSlice<u32>,
    pub m_next: &'a mut DevSlice<u32>,
    pub v_next: &'a mut DevSlice<u32>,
}

/// Callbacks of 1 step, each run between a prover and its verifier while the
/// records are still on device. Stage C.1 and C.2 commit the records here.
#[cfg(feature = "cuda_kernels")]
pub trait StepHooks {
    fn a10(&mut self, _w: &mut A10Witness<'_>) -> Result<(), String> {
        Ok(())
    }
    fn a9_chunk(&mut self, _c: &mut A9Chunk<'_>) -> Result<(), String> {
        Ok(())
    }
}

/// No callbacks.
#[cfg(feature = "cuda_kernels")]
pub struct NoHooks;

#[cfg(feature = "cuda_kernels")]
impl StepHooks for NoHooks {}

/// Negative control on public debug data: a malicious prover's consistent forgery
/// of the A10 leaf-0 split `(q, g, rlo)`. Record 0, node 0 of every level, the tail
/// and the clip word are proved again from the forged word, so only record 0 can
/// break a check.
#[cfg(feature = "cuda_kernels")]
pub fn forge_a10_leaf0_split(w: &mut A10Witness<'_>, q: u64, g: u64, rlo: u64) -> Result<(), String> {
    let nn = n32("forge_a10_leaf0_split", w.n)?;
    let cells = usize::try_from(w.records).ok().and_then(|x| x.checked_mul(TV_CELLS));
    if cells.is_none_or(|c| c > w.rec.len()) {
        return Err("forge_a10_leaf0_split: records exceed the buffer".into());
    }
    // SAFETY: `rec` holds `records` records and `clip` 1 word; 1 thread.
    rc("tv_a10_forge_spine_launch", unsafe {
        tv_a10_forge_spine_launch(
            nn,
            w.log_n,
            w.rec.as_mut_ptr(),
            w.records,
            w.recipe.max_norm,
            w.recipe.clip_eps,
            w.clip.c.as_mut_ptr(),
            q,
            g,
            rlo,
            null_mut(),
        )
    })?;
    sync_stream0("forge_a10_leaf0_split")
}

/// Negative control on public debug data: the same forgery on record `AO_GG` of
/// parameter `index`, then `AO_T4 .. AO_W2`, `w_next` and `v_next` proved again.
/// `Ok(false)` when `index` is outside the chunk.
#[cfg(feature = "cuda_kernels")]
pub fn forge_a9_gg_split(c: &mut A9Chunk<'_>, index: usize, q: u64, g: u64, rlo: u64) -> Result<bool, String> {
    if index < c.off || index >= c.off + c.len {
        return Ok(false);
    }
    let i = index - c.off;
    need("forge_a9_gg_split", "cells", c.cells.len(), (i + 1) * TV_ADAM_CELLS_PER_PARAM)?;
    need("forge_a9_gg_split", "w_next", c.w_next.len(), index + 1)?;
    need("forge_a9_gg_split", "v_next", c.v_next.len(), index + 1)?;
    let (wp, vp) = (c.w_next.mut_ptr_at(c.off)?, c.v_next.mut_ptr_at(c.off)?);
    // SAFETY: `cells`, `wp` and `vp` hold item `i` (checked above); 1 thread.
    rc("tv_adamw_forge_gg_launch", unsafe {
        tv_adamw_forge_gg_launch(c.hyper, n32("forge_a9_gg_split", i)?, c.cells.as_mut_ptr(), wp, vp, q, g, rlo, null_mut())
    })?;
    sync_stream0("forge_a9_gg_split")?;
    Ok(true)
}

/// A10 on device: the tree, the tail, then the verifier over every record. `tamper`
/// acts between the prover and the verifier (clip and norm-cell controls only).
#[cfg(feature = "cuda_kernels")]
pub fn a10_clip(g: &DevSlice<u32>, n: usize, r: &AdamRecipe, tamper: StepTamper) -> Result<A10Out, String> {
    a10_clip_with_hooks(g, n, r, tamper, &mut NoHooks)
}

/// [`a10_clip`] with [`StepHooks::a10`] run after `tamper` and before the verifier.
#[cfg(feature = "cuda_kernels")]
pub fn a10_clip_with_hooks(
    g: &DevSlice<u32>,
    n: usize,
    r: &AdamRecipe,
    tamper: StepTamper,
    hooks: &mut dyn StepHooks,
) -> Result<A10Out, String> {
    r.validate()?;
    let nn = n32("a10_clip", n)?;
    if n == 0 {
        return Err("a10_clip: empty gradient".into());
    }
    need("a10_clip", "g", g.len(), n)?;
    let log_n = norm_tree_log(n);
    // SAFETY: a pure host function of 2 integers.
    let recs = unsafe { tv_a10_record_count(nn, log_n) };
    let cells = usize::try_from(recs).ok().and_then(|x| x.checked_mul(TV_CELLS)).ok_or("a10_clip: record size overflow")?;
    let mut rec = DevSlice::<u64>::alloc(cells, true)?;
    let mut va = DevSlice::<u32>::alloc(n, true)?;
    let mut vb = DevSlice::<u32>::alloc(n, true)?;
    let mut st = DevSlice::<u32>::alloc(n, true)?;
    let mut clip = DevClip::new()?;
    let mut verified = DevClip::new()?;
    let t0 = Instant::now();
    // SAFETY: `rec` holds `recs` records, `va`, `vb`, `st` n words, `clip` 1 word.
    rc("tv_a10_clip_launch", unsafe {
        tv_a10_clip_launch(
            nn,
            log_n,
            g.as_ptr(),
            rec.as_mut_ptr(),
            recs,
            va.as_mut_ptr(),
            vb.as_mut_ptr(),
            r.max_norm,
            r.clip_eps,
            clip.c.as_mut_ptr(),
            st.as_mut_ptr(),
            null_mut(),
        )
    })?;
    sync_stream0("a10_clip")?;
    let clip_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (refused, _) = nz_dev(&st, n)?;
    match tamper {
        StepTamper::FlipClip { bit_mask } => xor_dev(&mut clip.c, 0, bit_mask)?,
        StepTamper::ForceClipOne => set_dev(&mut clip.c, 0, ONE_F32_BITS)?,
        StepTamper::FlipNormCell { record, cell } => {
            if record >= recs || cell >= TV_CELLS {
                return Err(format!("a10_clip: norm cell ({record}, {cell}) out of range"));
            }
            flip_cell_dev(&mut rec, record as usize * TV_CELLS + cell)?;
        }
        _ => {}
    }
    hooks.a10(&mut A10Witness { n, log_n, records: recs, recipe: *r, rec: &mut rec, clip: &mut clip })?;
    let mut cnt = DevCount::new()?;
    let t1 = Instant::now();
    // SAFETY: as for the prover; `verified` holds 1 word, `cnt` 2.
    rc("tv_a10_verify_launch", unsafe {
        tv_a10_verify_launch(
            nn,
            log_n,
            g.as_ptr(),
            rec.as_ptr(),
            recs,
            r.max_norm,
            r.clip_eps,
            clip.as_ptr(),
            verified.c.as_mut_ptr(),
            cnt.ptr(),
            null_mut(),
        )
    })?;
    sync_stream0("a10_verify")?;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    let (reject, accept) = cnt.read()?;
    let report = A10Report { records: recs, reject, accept, refused, clip_ms, verify_ms };
    Ok(A10Out { clip, verified, report })
}

/// W, m and v of every parameter, resident on device from step to step. No `Clone`, no
/// `Debug`, no method that copies a secret word to the host.
#[cfg(feature = "cuda_kernels")]
pub struct AdamwDevState {
    n: usize,
    t: u32,
    recipe: AdamRecipe,
    chunk: usize,
    w: DevSlice<u32>,
    m: DevSlice<u32>,
    v: DevSlice<u32>,
    w2: DevSlice<u32>,
    m2: DevSlice<u32>,
    v2: DevSlice<u32>,
    dmask: DevSlice<u8>,
}

#[cfg(feature = "cuda_kernels")]
impl AdamwDevState {
    /// Upload the start state (master order) and the public decay mask; `t = 0`.
    pub fn upload(w: &[u32], m: &[u32], v: &[u32], decay: &[u8], recipe: AdamRecipe) -> Result<Self, String> {
        recipe.validate()?;
        let n = w.len();
        if n == 0 || m.len() != n || v.len() != n || decay.len() != n {
            return Err(format!("AdamwDevState::upload: lengths w={n} m={} v={} decay={}", m.len(), v.len(), decay.len()));
        }
        n32("AdamwDevState::upload", n)?;
        let mut s = Self {
            n,
            t: 0,
            recipe,
            chunk: DEFAULT_CHUNK_ELEMS.min(n),
            w: DevSlice::alloc(n, true)?,
            m: DevSlice::alloc(n, true)?,
            v: DevSlice::alloc(n, true)?,
            w2: DevSlice::alloc(n, true)?,
            m2: DevSlice::alloc(n, true)?,
            v2: DevSlice::alloc(n, true)?,
            dmask: DevSlice::alloc(n, false)?,
        };
        s.w.upload_prefix(w)?;
        s.m.upload_prefix(m)?;
        s.v.upload_prefix(v)?;
        s.dmask.upload_prefix(decay)?;
        Ok(s)
    }

    /// A device-resident start with no host copy: `w`, `m`, `v` secret buffers of
    /// `n` words in the master order, `dmask` `n` public mask bytes, `t_done` the
    /// steps already taken (the next step is `t_done + 1`).
    pub fn from_dev(
        w: DevSlice<u32>,
        m: DevSlice<u32>,
        v: DevSlice<u32>,
        dmask: DevSlice<u8>,
        recipe: AdamRecipe,
        t_done: u32,
    ) -> Result<Self, String> {
        recipe.validate()?;
        let n = w.len();
        if n == 0 || m.len() != n || v.len() != n || dmask.len() != n {
            return Err(format!("AdamwDevState::from_dev: lengths w={n} m={} v={} dmask={}", m.len(), v.len(), dmask.len()));
        }
        if !w.is_secret() || !m.is_secret() || !v.is_secret() {
            return Err("AdamwDevState::from_dev: W, m and v must be secret buffers".into());
        }
        if t_done == u32::MAX {
            return Err("AdamwDevState::from_dev: t_done leaves no next step".into());
        }
        n32("AdamwDevState::from_dev", n)?;
        Ok(Self {
            n,
            t: t_done,
            recipe,
            chunk: DEFAULT_CHUNK_ELEMS.min(n),
            w,
            m,
            v,
            w2: DevSlice::alloc(n, true)?,
            m2: DevSlice::alloc(n, true)?,
            v2: DevSlice::alloc(n, true)?,
            dmask,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }
    /// Steps committed so far.
    pub fn t(&self) -> u32 {
        self.t
    }
    pub fn recipe(&self) -> &AdamRecipe {
        &self.recipe
    }
    /// Parameters per A9 chunk.
    pub fn chunk(&self) -> usize {
        self.chunk
    }
    /// Set the A9 chunk (clamped to `n`); 0 is refused.
    pub fn set_chunk(&mut self, chunk: usize) -> Result<(), String> {
        if chunk == 0 {
            return Err("AdamwDevState::set_chunk: chunk 0".into());
        }
        self.chunk = chunk.min(self.n);
        Ok(())
    }
    pub fn w_dev(&self) -> &DevSlice<u32> {
        &self.w
    }
    pub fn m_dev(&self) -> &DevSlice<u32> {
        &self.m
    }
    pub fn v_dev(&self) -> &DevSlice<u32> {
        &self.v
    }
    pub fn dmask_dev(&self) -> &DevSlice<u8> {
        &self.dmask
    }

    /// 1 composed step on the master-order gradient `g`: C-D4 words, A10 (prover and
    /// verifier), then A9 in chunks (prover and verifier). `opts.tamper` acts between a
    /// prover and its verifier. The new state replaces the old only if `opts.commit`
    /// and every record and parameter verifies with no refusal.
    pub fn step(&mut self, g: &DevSlice<u32>, opts: StepOpts) -> Result<StepReport, String> {
        self.step_with_hooks(g, opts, &mut NoHooks)
    }

    /// [`Self::step`] with `hooks` run between each prover and its verifier, after
    /// `opts.tamper`.
    pub fn step_with_hooks(&mut self, g: &DevSlice<u32>, opts: StepOpts, hooks: &mut dyn StepHooks) -> Result<StepReport, String> {
        let n = self.n;
        need("AdamwDevState::step", "g", g.len(), n)?;
        opts.tamper.check(n)?;
        let t = self.t.checked_add(1).ok_or("AdamwDevState::step: t overflow")?;
        let hyper = hyper_gpu(&self.recipe, t)?;
        let h = TvAdamHyper::from_words(&hyper);
        h.validate()?;
        let mut a10 = a10_clip_with_hooks(g, n, &self.recipe, opts.tamper, hooks)?;
        if let StepTamper::FlipClipAfterA10 { bit_mask } = opts.tamper {
            xor_dev(&mut a10.clip.c, 0, bit_mask)?;
        }

        let chunk = self.chunk;
        let mut cells = DevSlice::<u64>::alloc(chunk * TV_ADAM_CELLS_PER_PARAM, true)?;
        let mut st = DevSlice::<u32>::alloc(chunk, true)?;
        let mut fail = DevSlice::<u32>::alloc(chunk, true)?;
        let mut st_cnt = DevCount::new()?;
        let mut cnt = DevCount::new()?;
        let (mut step_ms, mut verify_ms) = (0.0f64, 0.0f64);
        let mut off = 0usize;
        while off < n {
            let len = chunk.min(n - off);
            let ln = n32("AdamwDevState::step", len)?;
            let t0 = Instant::now();
            // SAFETY: every pointer is checked in range at `off`, and each buffer holds
            // `off + len` words (state) or `len` items (chunk scratch).
            rc("tv_fp32_rne_adamw_dc_launch", unsafe {
                tv_fp32_rne_adamw_dc_launch(
                    ln,
                    self.w.ptr_at(off)?,
                    self.m.ptr_at(off)?,
                    self.v.ptr_at(off)?,
                    g.ptr_at(off)?,
                    self.dmask.ptr_at(off)?,
                    h,
                    a10.clip.as_ptr(),
                    self.w2.mut_ptr_at(off)?,
                    self.m2.mut_ptr_at(off)?,
                    self.v2.mut_ptr_at(off)?,
                    st.as_mut_ptr(),
                    cells.as_mut_ptr(),
                    null_mut(),
                )
            })?;
            sync_stream0("tv_fp32_rne_adamw_dc_launch")?;
            step_ms += t0.elapsed().as_secs_f64() * 1e3;
            // SAFETY: `st` holds `len` words; `st_cnt` 2.
            rc("tv_opt_nz_launch", unsafe { tv_opt_nz_launch(ln, st.as_ptr(), st_cnt.ptr(), null_mut()) })?;
            let here = |i: usize| i >= off && i < off + len;
            match opts.tamper {
                StepTamper::FlipWNext { index, bit_mask } if here(index) => xor_dev(&mut self.w2, index, bit_mask)?,
                StepTamper::FlipMNext { index, bit_mask } if here(index) => xor_dev(&mut self.m2, index, bit_mask)?,
                StepTamper::FlipVNext { index, bit_mask } if here(index) => xor_dev(&mut self.v2, index, bit_mask)?,
                StepTamper::FlipRecordCell { index, op, cell } if here(index) => {
                    flip_cell_dev(&mut cells, ((index - off) * TV_ADAM_OPS + op) * TV_CELLS + cell)?;
                }
                _ => {}
            }
            hooks.a9_chunk(&mut A9Chunk {
                t,
                off,
                len,
                hyper: h,
                cells: &mut cells,
                clip: &a10.clip,
                w_next: &mut self.w2,
                m_next: &mut self.m2,
                v_next: &mut self.v2,
            })?;
            let t1 = Instant::now();
            // SAFETY: as for the prover; `fail` holds `len` words.
            rc("tv_fp32_rne_adamw_dc_verify_launch", unsafe {
                tv_fp32_rne_adamw_dc_verify_launch(
                    ln,
                    self.w.ptr_at(off)?,
                    self.m.ptr_at(off)?,
                    self.v.ptr_at(off)?,
                    g.ptr_at(off)?,
                    self.dmask.ptr_at(off)?,
                    h,
                    a10.verified.as_ptr(),
                    self.w2.ptr_at(off)?,
                    self.m2.ptr_at(off)?,
                    self.v2.ptr_at(off)?,
                    cells.as_ptr(),
                    fail.as_mut_ptr(),
                    null_mut(),
                )
            })?;
            sync_stream0("tv_fp32_rne_adamw_dc_verify_launch")?;
            verify_ms += t1.elapsed().as_secs_f64() * 1e3;
            // SAFETY: `fail` holds `len` words; `cnt` 2.
            rc("tv_opt_nz_launch", unsafe { tv_opt_nz_launch(ln, fail.as_ptr(), cnt.ptr(), null_mut()) })?;
            off += len;
        }
        let (a9_reject, a9_accept) = cnt.read()?;
        let (a9_refused, _) = st_cnt.read()?;
        let mut rep = StepReport {
            t,
            hyper,
            a10: a10.report,
            params: n as u64,
            a9_reject,
            a9_accept,
            a9_refused,
            step_ms,
            verify_ms,
            committed: false,
        };
        if opts.commit && opts.tamper == StepTamper::None && rep.clean() {
            std::mem::swap(&mut self.w, &mut self.w2);
            std::mem::swap(&mut self.m, &mut self.m2);
            std::mem::swap(&mut self.v, &mut self.v2);
            self.t = t;
            rep.committed = true;
        }
        Ok(rep)
    }
}

/// The C-D4 words of step `t` on the CPU twin (`fp32_rne_ref::adam_hyper`).
#[cfg(any(test, feature = "skel"))]
pub fn hyper_cpu(r: &AdamRecipe, t: u32) -> Result<[u32; TV_HYPER_WORDS], String> {
    r.validate()?;
    if t == 0 {
        return Err("hyper_cpu: step index t starts at 1".into());
    }
    zkml_reduction::tv::fp32_rne_ref::adam_hyper(t, r.lr, r.wd, r.beta1, r.beta2, r.eps)
        .map(|h| h.words())
        .map_err(|e| format!("hyper_cpu t={t}: {}", e.name()))
}

/// Separate-author integer-only CPU reference for 1 AdamW parameter using
/// `zkml_reduction::tv::fp32_rne_ref` (`RneCfg::SPEC`, PyTorch non-fused order).
#[cfg(any(test, feature = "skel"))]
pub fn adamw_step_cpu_ref(
    w: u32,
    m: u32,
    v: u32,
    g: u32,
    decay: bool,
    p: &TvAdamHyper,
    c: u32,
) -> Result<(u32, u32, u32), zkml_reduction::tv::fp32_rne_ref::Refusal> {
    use zkml_reduction::tv::fp32_rne_ref::{add, div, mul, sqrt, unpack};
    for s in [c, p.wdfac, p.b1, p.omb1, p.b2, p.omb2, p.bc2s, p.eps, p.negstep] {
        let _ = unpack(s)?;
    }
    let fac = if decay { p.wdfac } else { ONE_F32_BITS };
    let g1 = mul(g, c)?;
    let w1 = mul(w, fac)?;
    let t1 = mul(p.b1, m)?;
    let t2 = mul(p.omb1, g1)?;
    let m1 = add(t1, t2)?;
    let gg = mul(g1, g1)?;
    let t3 = mul(p.b2, v)?;
    let t4 = mul(p.omb2, gg)?;
    let v1 = add(t3, t4)?;
    let sv = sqrt(v1)?;
    let dd = div(sv, p.bc2s)?;
    let den = add(dd, p.eps)?;
    let u = div(m1, den)?;
    let t5 = mul(p.negstep, u)?;
    let w2 = add(w1, t5)?;
    Ok((w2, m1, v1))
}

/// The CPU twin of 1 whole step. `c` stays private: only the regime is exposed.
#[cfg(any(test, feature = "skel"))]
pub struct CpuStep {
    pub w: HostScrub<u32>,
    pub m: HostScrub<u32>,
    pub v: HostScrub<u32>,
    c: u32,
}

#[cfg(any(test, feature = "skel"))]
impl CpuStep {
    /// `c < 1`: the clip scaled the gradient.
    pub fn clipped(&self) -> bool {
        self.c != ONE_F32_BITS
    }
}

/// The whole step on the CPU twin, on all cores: A10 on `g` (master order), then A9 on
/// every parameter. Synthetic test data only.
#[cfg(any(test, feature = "skel"))]
pub fn step_cpu_ref(
    w: &[u32],
    m: &[u32],
    v: &[u32],
    g: &[u32],
    decay: &[u8],
    r: &AdamRecipe,
    t: u32,
) -> Result<CpuStep, String> {
    use zkml_reduction::tv::fp32_rne_ref::{clip_tail, sq_tree_sum};
    r.validate()?;
    let n = w.len();
    if n == 0 || m.len() != n || v.len() != n || g.len() != n || decay.len() != n {
        return Err("step_cpu_ref: length mismatch".into());
    }
    let h = TvAdamHyper::from_words(&hyper_cpu(r, t)?);
    let nu = sq_tree_sum(g, norm_tree_log(n)).map_err(|e| format!("step_cpu_ref A10 tree: {}", e.name()))?;
    let c = clip_tail(nu, r.max_norm, r.clip_eps).map_err(|e| format!("step_cpu_ref A10 tail: {}", e.name()))?.c;
    let (mut ow, mut om, mut ov) = (HostScrub::zeroed(n), HostScrub::zeroed(n), HostScrub::zeroed(n));
    let th = std::thread::available_parallelism().map_or(8, |x| x.get()).clamp(1, 128);
    let per = n.div_ceil(th);
    std::thread::scope(|s| {
        let hs: Vec<_> = ow
            .chunks_mut(per)
            .zip(om.chunks_mut(per))
            .zip(ov.chunks_mut(per))
            .enumerate()
            .map(|(k, ((cw, cm), cv))| {
                let h = &h;
                s.spawn(move || -> Result<(), String> {
                    for j in 0..cw.len() {
                        let i = k * per + j;
                        let (a, b, d) = adamw_step_cpu_ref(w[i], m[i], v[i], g[i], decay[i] != 0, h, c)
                            .map_err(|e| format!("step_cpu_ref A9 param {i}: {}", e.name()))?;
                        cw[j] = a;
                        cm[j] = b;
                        cv[j] = d;
                    }
                    Ok(())
                })
            })
            .collect();
        hs.into_iter().try_for_each(|x| x.join().map_err(|_| "step_cpu_ref: thread panicked".to_string())?)
    })?;
    Ok(CpuStep { w: ow, m: om, v: ov, c })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn tv_adam_hyper_layout_matches_cuda() {
        assert_eq!(size_of::<TvAdamHyper>(), 32);
        assert_eq!(align_of::<TvAdamHyper>(), 4);
        assert_eq!(offset_of!(TvAdamHyper, wdfac), 0);
        assert_eq!(offset_of!(TvAdamHyper, b1), 4);
        assert_eq!(offset_of!(TvAdamHyper, omb1), 8);
        assert_eq!(offset_of!(TvAdamHyper, b2), 12);
        assert_eq!(offset_of!(TvAdamHyper, omb2), 16);
        assert_eq!(offset_of!(TvAdamHyper, bc2s), 20);
        assert_eq!(offset_of!(TvAdamHyper, eps), 24);
        assert_eq!(offset_of!(TvAdamHyper, negstep), 28);
    }

    #[test]
    fn nano_recipe_words_are_the_declared_values() {
        let r = AdamRecipe::NANO;
        let want = [6e-4f32, 0.1, 0.9, 0.95, 1e-8, 1.0, 1e-6].map(f32::to_bits);
        assert_eq!([r.lr, r.wd, r.beta1, r.beta2, r.eps, r.max_norm, r.clip_eps], want);
        assert_eq!(want, zkml_reduction::tv::f8_contract::NANO_HYPER);
    }

    #[test]
    fn hyper_cpu_at_t1_equals_the_old_rule() {
        let r = AdamRecipe::NANO;
        let h = TvAdamHyper::from_words(&hyper_cpu(&r, 1).unwrap());
        let (lr, b1, b2) = (f32::from_bits(r.lr), f32::from_bits(r.beta1), f32::from_bits(r.beta2));
        let bc1 = (1.0f64 - (b1 as f64).powi(1)) as f32;
        let bc2 = (1.0f64 - (b2 as f64).powi(1)) as f32;
        assert_eq!(h.bc2s, bc2.sqrt().to_bits());
        assert_eq!(h.negstep, (-(lr / bc1)).to_bits());
        assert!(hyper_cpu(&r, 0).is_err());
    }

    #[test]
    fn cpu_ref_respects_decay_and_the_clip_identity() {
        let h = TvAdamHyper::from_words(&hyper_cpu(&AdamRecipe::NANO, 7).unwrap());
        let (w, m, v, g) = (0.25f32.to_bits(), (-1.5e-4f32).to_bits(), 2.5e-6f32.to_bits(), 0.0125f32.to_bits());
        let dec = adamw_step_cpu_ref(w, m, v, g, true, &h, ONE_F32_BITS).unwrap();
        let nod = adamw_step_cpu_ref(w, m, v, g, false, &h, ONE_F32_BITS).unwrap();
        assert_eq!((dec.1, dec.2), (nod.1, nod.2));
        assert_ne!(dec.0, nod.0, "decay mask must affect w_next");
        let clipped = adamw_step_cpu_ref(w, m, v, g, true, &h, 0.5f32.to_bits()).unwrap();
        assert_ne!(clipped.1, dec.1, "c < 1 must scale the gradient");
    }

    #[test]
    fn layout_adapter_host_transposes_only_the_vocab_block() {
        let (vocab, d) = (4usize, 2usize);
        let g6: Vec<u32> = (0..12).collect();
        let g = oracle6_to_master_host(&g6, vocab, d).unwrap();
        assert_eq!(&g[..8], &[0, 2, 4, 6, 1, 3, 5, 7]);
        assert_eq!(&g[8..], &[8, 9, 10, 11]);
        assert!(oracle6_to_master_host(&g6, 8, 2).is_err());
        assert!(oracle6_to_master_host(&g6, usize::MAX, 2).is_err());
    }

    fn with(f: impl Fn(&mut AdamRecipe)) -> AdamRecipe {
        let mut r = AdamRecipe::NANO;
        f(&mut r);
        r
    }

    #[test]
    fn recipe_validate_refuses_tv_c06_words_at_every_host_entry() {
        assert!(AdamRecipe::NANO.validate().is_ok());
        let bad = [
            ("lr=+0", with(|r| r.lr = 0x0000_0000)),
            ("lr=-0", with(|r| r.lr = 0x8000_0000)),
            ("lr=-6e-4", with(|r| r.lr = (-6e-4f32).to_bits())),
            ("lr=nan", with(|r| r.lr = 0x7FC0_0000)),
            ("lr=inf", with(|r| r.lr = 0x7F80_0000)),
            ("max_norm=-0", with(|r| r.max_norm = 0x8000_0000)),
            ("max_norm=inf", with(|r| r.max_norm = 0x7F80_0000)),
            ("clip_eps=0", with(|r| r.clip_eps = 0)),
            ("wd=-0.1", with(|r| r.wd = (-0.1f32).to_bits())),
            ("beta1=1", with(|r| r.beta1 = ONE_F32_BITS)),
            ("beta2=-0.1", with(|r| r.beta2 = (-0.1f32).to_bits())),
            ("eps=0", with(|r| r.eps = 0)),
        ];
        let (w, z, dm) = (vec![0.5f32.to_bits(); 64], vec![0u32; 64], vec![1u8; 64]);
        for (name, r) in &bad {
            assert!(r.validate().is_err(), "{name}: validate accepted");
            assert!(hyper_cpu(r, 1).is_err(), "{name}: hyper_cpu accepted");
            assert!(step_cpu_ref(&w, &z, &z, &w, &dm, r, 1).is_err(), "{name}: step_cpu_ref accepted");
        }
        assert!(hyper_cpu(&AdamRecipe::NANO, 0).is_err(), "t=0 accepted");
        assert!(step_cpu_ref(&w, &z, &z, &w, &dm, &AdamRecipe::NANO, 0).is_err(), "t=0 accepted");
        let edge = [with(|r| r.wd = 0x8000_0000), with(|r| r.wd = 0), with(|r| r.beta1 = 0x8000_0000)];
        for r in &edge {
            assert!(r.validate().is_ok() && hyper_cpu(r, 1).is_ok(), "an in-domain edge was refused");
        }
    }

    #[test]
    fn recipe_validate_agrees_with_the_reference_domains() {
        use zkml_reduction::tv::fp32_rne_ref::{is_finite_nonneg, is_finite_pos, is_unit_interval};
        let mut words: Vec<u32> = vec![
            0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, 0x3F7F_FFFF, ONE_F32_BITS, 0x3F80_0001,
            0xBF80_0000, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFFF_FFFF,
        ];
        let mut s = 0x7C06_5EEDu64;
        for _ in 0..4096 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            words.push((s >> 32) as u32);
        }
        let mut n = 0usize;
        for &b in &words {
            assert_eq!(with(|r| r.lr = b).validate().is_ok(), is_finite_pos(b), "lr {b:#010x}");
            assert_eq!(with(|r| r.eps = b).validate().is_ok(), is_finite_pos(b), "eps {b:#010x}");
            assert_eq!(with(|r| r.max_norm = b).validate().is_ok(), is_finite_pos(b), "max_norm {b:#010x}");
            assert_eq!(with(|r| r.clip_eps = b).validate().is_ok(), is_finite_pos(b), "clip_eps {b:#010x}");
            assert_eq!(with(|r| r.wd = b).validate().is_ok(), is_finite_nonneg(b), "wd {b:#010x}");
            assert_eq!(with(|r| r.beta1 = b).validate().is_ok(), is_unit_interval(b), "beta1 {b:#010x}");
            assert_eq!(with(|r| r.beta2 = b).validate().is_ok(), is_unit_interval(b), "beta2 {b:#010x}");
            n += 1;
        }
        assert_eq!(n, 4111);
    }

    #[test]
    fn nano_model_specs_match_llama_nano_8m() {
        let s = nano_model_specs(NANO_LAYERS);
        assert_eq!(s.len(), 74);
        assert_eq!(s.iter().map(|t| t.len).sum::<usize>(), LLAMA_NANO_8M_PARAMS);
        assert_eq!((s[0].name.as_str(), s[0].len, s[0].decay), ("embedding", NANO_VOCAB * NANO_D_MODEL, true));
        assert_eq!((s[73].name.as_str(), s[73].len, s[73].decay), ("final_norm", NANO_D_MODEL, false));
        let names: std::collections::HashSet<_> = s.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names.len(), 74);
        assert!(!names.contains(UNEMBEDDING_SLOT));
        assert_eq!(s.iter().filter(|t| !t.decay).count(), 17);
    }

    #[test]
    fn step_tamper_check_refuses_items_outside_n() {
        let n = 10;
        assert!(StepTamper::FlipWNext { index: n, bit_mask: 1 }.check(n).is_err());
        assert!(StepTamper::FlipMNext { index: n, bit_mask: 1 }.check(n).is_err());
        assert!(StepTamper::FlipVNext { index: n, bit_mask: 1 }.check(n).is_err());
        assert!(StepTamper::FlipRecordCell { index: n, op: 0, cell: 0 }.check(n).is_err());
        assert!(StepTamper::FlipRecordCell { index: 0, op: TV_ADAM_OPS, cell: 0 }.check(n).is_err());
        assert!(StepTamper::FlipRecordCell { index: 0, op: 0, cell: TV_CELLS }.check(n).is_err());
        assert!(StepTamper::FlipNormCell { record: 0, cell: TV_CELLS }.check(n).is_err());
        assert!(StepTamper::FlipWNext { index: n - 1, bit_mask: 1 }.check(n).is_ok());
        assert!(StepTamper::FlipClipAfterA10 { bit_mask: 1 }.check(n).is_ok());
    }

    #[test]
    fn step_cpu_ref_covers_both_clip_regimes() {
        let n = 1000;
        let w: Vec<u32> = (0..n).map(|i| (0.01f32 * (i as f32 - 500.0)).to_bits()).collect();
        let z = vec![0u32; n];
        let dm = vec![1u8; n];
        let big: Vec<u32> = (0..n).map(|i| (0.1f32 * ((i % 7) as f32 - 3.0)).to_bits()).collect();
        let small: Vec<u32> = (0..n).map(|i| (1e-4f32 * ((i % 7) as f32 - 3.0)).to_bits()).collect();
        let r = AdamRecipe::NANO;
        assert!(step_cpu_ref(&w, &z, &z, &big, &dm, &r, 1).unwrap().clipped());
        assert!(!step_cpu_ref(&w, &z, &z, &small, &dm, &r, 1).unwrap().clipped());
        assert!(step_cpu_ref(&w, &z, &z, &big[..10], &dm, &r, 1).is_err());
    }
}
