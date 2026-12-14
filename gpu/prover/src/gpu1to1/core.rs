//! Shared core types.
//! Ungated, so the host models compile on every build.

use std::collections::BTreeSet;
use std::sync::Mutex;

pub type B = crate::goldilocks::Goldilocks;
pub type E = crate::goldilocks::Ext;
/// An extension element as `EXT_D` canonical u64 limbs, the same as `spec_gl::S`.
pub type S = crate::spec_gl::S;
/// u64 limbs per extension element on the device (ext_field.cuh `EXT_D`).
pub const EXT_D: usize = crate::goldilocks::EXT_DEGREE;

/// An extension element as `EXT_D` canonical u64, coordinate 0 first.
#[inline]
pub fn e_limbs(x: &E) -> S {
    crate::goldilocks::ext_coords(x).map(crate::spec_gl::to_u64)
}

/// Inverse of [`e_limbs`] on the first `EXT_D` entries of `c`.
#[inline]
pub fn e_of_limbs(c: &[u64]) -> E {
    crate::goldilocks::ext_from_coords(std::array::from_fn(|i| crate::spec_gl::from_u64(c[i])))
}
pub type Digest = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevErr {
    /// `gpu_dispatch::kernels_in_binary()` is false.
    NoKernels,
    /// A stub for a twin that has no device path yet.
    Unimplemented(&'static str),
    Alloc { bytes: usize, rc: i32 },
    /// `rc`: a `cudaError_t`, or a negative code of ours.
    Cuda { rc: i32, at: &'static str },
    /// `ZKML_ARENA_MAX_BYTES`, after eviction.
    OverCap { bytes: usize, cap: usize },
    /// The host path accepts this input, this twin does not.
    Shape(&'static str),
    /// The K3 mailbox saw no message in time.
    Timeout { at: &'static str },
}

pub type DevResult<T> = Result<T, DevErr>;

impl DevErr {
    /// The code for `Probe::launch_failed_rc`.
    pub fn rc(&self) -> i32 {
        match *self {
            DevErr::NoKernels => -1,
            DevErr::Unimplemented(_) => -2,
            DevErr::Alloc { rc, .. } => rc,
            DevErr::Cuda { rc, .. } => rc,
            DevErr::OverCap { .. } => -3,
            DevErr::Shape(_) => -4,
            DevErr::Timeout { .. } => -5,
        }
    }
}

/// Device layout of a host element. Field elements are canonical u64 limbs.
///
/// # Safety
/// `BYTES` is the exact device size of one element, and `unpack(pack(x)) == x`.
pub unsafe trait DevElem: Copy + Send + Sync + 'static {
    const BYTES: usize;
    fn pack(src: &[Self], dst: &mut [u8]);
    fn unpack(src: &[u8]) -> Vec<Self>;

    /// Append unpacked elements from `src` into `dst` without an intermediate `Vec`.
    fn unpack_into_vec(src: &[u8], dst: &mut Vec<Self>) {
        dst.extend(Self::unpack(src));
    }

    /// Unpack `src` directly into pre-allocated `dst`; returns `false` on size mismatch.
    fn unpack_into_slice(src: &[u8], dst: &mut [Self]) -> bool {
        if src.len() != dst.len().saturating_mul(Self::BYTES) {
            return false;
        }
        let v = Self::unpack(src);
        if v.len() != dst.len() {
            return false;
        }
        dst.copy_from_slice(&v);
        true
    }
}

const PAR_MIN: usize = 1 << 14;

fn pack_with<T: Sync, const N: usize>(src: &[T], dst: &mut [u8], f: impl Fn(&T) -> [u8; N] + Sync) {
    use rayon::prelude::*;
    if src.len() >= PAR_MIN {
        dst.par_chunks_exact_mut(N).zip(src.par_iter()).for_each(|(d, s)| d.copy_from_slice(&f(s)));
    } else {
        for (d, s) in dst.chunks_exact_mut(N).zip(src) {
            d.copy_from_slice(&f(s));
        }
    }
}

fn unpack_with<T: Send, const N: usize>(src: &[u8], f: impl Fn(&[u8; N]) -> T + Sync) -> Vec<T> {
    use rayon::prelude::*;
    let conv = |c: &[u8]| {
        let mut a = [0u8; N];
        a.copy_from_slice(c);
        f(&a)
    };
    if src.len() / N.max(1) >= PAR_MIN {
        src.par_chunks_exact(N).map(conv).collect()
    } else {
        src.chunks_exact(N).map(conv).collect()
    }
}

fn unpack_slice_with<T: Send, const N: usize>(
    src: &[u8],
    dst: &mut [T],
    f: impl Fn(&[u8; N]) -> T + Sync,
) -> bool {
    use rayon::prelude::*;
    if src.len() != dst.len().saturating_mul(N) {
        return false;
    }
    let conv = |c: &[u8]| {
        let mut a = [0u8; N];
        a.copy_from_slice(c);
        f(&a)
    };
    if dst.len() >= PAR_MIN {
        dst.par_iter_mut()
            .zip(src.par_chunks_exact(N))
            .for_each(|(d, c)| *d = conv(c));
    } else {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(N)) {
            *d = conv(c);
        }
    }
    true
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[8 * i..8 * i + 8]);
    u64::from_le_bytes(a)
}

unsafe impl DevElem for B {
    const BYTES: usize = 8;
    fn pack(src: &[Self], dst: &mut [u8]) {
        pack_with::<_, 8>(src, dst, |x| crate::spec_gl::to_u64(*x).to_le_bytes())
    }
    fn unpack(src: &[u8]) -> Vec<Self> {
        unpack_with::<_, 8>(src, |a| crate::spec_gl::from_u64(u64::from_le_bytes(*a)))
    }
    fn unpack_into_slice(src: &[u8], dst: &mut [Self]) -> bool {
        unpack_slice_with::<_, 8>(src, dst, |a| crate::spec_gl::from_u64(u64::from_le_bytes(*a)))
    }
}

unsafe impl DevElem for E {
    const BYTES: usize = 8 * EXT_D;
    fn pack(src: &[Self], dst: &mut [u8]) {
        pack_with::<_, { 8 * EXT_D }>(src, dst, |x| {
            let mut a = [0u8; 8 * EXT_D];
            for (i, c) in crate::goldilocks::ext_coords(x).iter().enumerate() {
                a[8 * i..8 * i + 8].copy_from_slice(&crate::spec_gl::to_u64(*c).to_le_bytes());
            }
            a
        })
    }
    fn unpack(src: &[u8]) -> Vec<Self> {
        unpack_with::<_, { 8 * EXT_D }>(src, |a| {
            crate::goldilocks::ext_from_coords(std::array::from_fn(|i| crate::spec_gl::from_u64(u64_at(a, i))))
        })
    }
    fn unpack_into_slice(src: &[u8], dst: &mut [Self]) -> bool {
        unpack_slice_with::<_, { 8 * EXT_D }>(src, dst, |a| {
            crate::goldilocks::ext_from_coords(std::array::from_fn(|i| crate::spec_gl::from_u64(u64_at(a, i))))
        })
    }
}

unsafe impl DevElem for S {
    const BYTES: usize = 8 * EXT_D;
    fn pack(src: &[Self], dst: &mut [u8]) {
        pack_with::<_, { 8 * EXT_D }>(src, dst, |x| {
            let mut a = [0u8; 8 * EXT_D];
            for (i, c) in x.iter().enumerate() {
                a[8 * i..8 * i + 8].copy_from_slice(&c.to_le_bytes());
            }
            a
        })
    }
    fn unpack(src: &[u8]) -> Vec<Self> {
        unpack_with::<_, { 8 * EXT_D }>(src, |a| std::array::from_fn(|i| u64_at(a, i)))
    }
    fn unpack_into_slice(src: &[u8], dst: &mut [Self]) -> bool {
        unpack_slice_with::<_, { 8 * EXT_D }>(src, dst, |a| std::array::from_fn(|i| u64_at(a, i)))
    }
}

macro_rules! dev_elem_int {
    ($t:ty, $n:literal) => {
        unsafe impl DevElem for $t {
            const BYTES: usize = $n;
            fn pack(src: &[Self], dst: &mut [u8]) {
                #[cfg(target_endian = "little")]
                {
                    if dst.len() == src.len().saturating_mul($n) {
                        // SAFETY: `$t` is a plain little-endian integer of `$n` bytes; non-overlapping.
                        unsafe {
                            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst.as_mut_ptr(), dst.len());
                        }
                        return;
                    }
                }
                pack_with::<_, $n>(src, dst, |x| x.to_le_bytes())
            }
            fn unpack(src: &[u8]) -> Vec<Self> {
                let mut out = Vec::with_capacity(src.len() / $n);
                Self::unpack_into_vec(src, &mut out);
                out
            }
            fn unpack_into_vec(src: &[u8], dst: &mut Vec<Self>) {
                #[cfg(target_endian = "little")]
                {
                    let cnt = src.len() / $n;
                    let bytes = cnt * $n;
                    dst.reserve(cnt);
                    let cur = dst.len();
                    // SAFETY: `dst` has space for `cnt` `$t` elements; `$t` is a plain LE integer.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            dst.as_mut_ptr().add(cur) as *mut u8,
                            bytes,
                        );
                        dst.set_len(cur + cnt);
                    }
                    return;
                }
                #[cfg(not(target_endian = "little"))]
                dst.extend(unpack_with::<_, $n>(src, |a| <$t>::from_le_bytes(*a)));
            }
            fn unpack_into_slice(src: &[u8], dst: &mut [Self]) -> bool {
                if src.len() != dst.len().saturating_mul($n) {
                    return false;
                }
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: `$t` is a plain LE integer of `$n` bytes; slices do not overlap.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut u8, src.len());
                    }
                    return true;
                }
                #[cfg(not(target_endian = "little"))]
                unpack_slice_with::<_, $n>(src, dst, |a| <$t>::from_le_bytes(*a))
            }
        }
    };
}
dev_elem_int!(u64, 8);
dev_elem_int!(u32, 4);
dev_elem_int!(i64, 8);
dev_elem_int!(u8, 1);

unsafe impl DevElem for Digest {
    const BYTES: usize = 32;
    fn pack(src: &[Self], dst: &mut [u8]) {
        if dst.len() == src.len().saturating_mul(32) {
            // SAFETY: `[u8; 32]` is 32 contiguous bytes; slices do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst.as_mut_ptr(), dst.len());
            }
            return;
        }
        pack_with::<_, 32>(src, dst, |x| *x)
    }
    fn unpack(src: &[u8]) -> Vec<Self> {
        let mut out = Vec::with_capacity(src.len() / 32);
        Self::unpack_into_vec(src, &mut out);
        out
    }
    fn unpack_into_vec(src: &[u8], dst: &mut Vec<Self>) {
        let cnt = src.len() / 32;
        dst.reserve(cnt);
        let cur = dst.len();
        // SAFETY: `dst` has space for `cnt` `[u8; 32]` elements; non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().add(cur) as *mut u8, cnt * 32);
            dst.set_len(cur + cnt);
        }
    }
    fn unpack_into_slice(src: &[u8], dst: &mut [Self]) -> bool {
        if src.len() != dst.len().saturating_mul(32) {
            return false;
        }
        // SAFETY: `[u8; 32]` is 32 contiguous bytes; slices do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut u8, src.len());
        }
        true
    }
}

/// The census probe of a twin. It calls `hit()` only at drop, and only when
/// no step fell back, so a partial fallback shows as `launch_failed`.
pub struct TwinProbe {
    p: crate::gpu_dispatch::Probe,
    site: &'static str,
    dev_steps: u32,
    failed: Option<DevErr>,
    /// A private-profile probe prints 1 fixed line at a failure: no error value, no return code.
    private: bool,
}

/// The line a failed probe prints once per site: the error for an open run, a fixed text for a private one.
pub(crate) fn failure_line(site: &str, e: &DevErr, private: bool) -> String {
    if private {
        format!("[1TO1-FALLBACK] site={site} private profile: the error is not printed")
    } else {
        format!("[1TO1-FALLBACK] site={site} err={e:?}")
    }
}

#[cfg(test)]
thread_local! {
    /// The last failure line of a probe on this thread (tests read what Drop printed).
    pub(crate) static LAST_FAILURE_LINE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

impl TwinProbe {
    /// `site` is a declared `sub.1to1.*` key, as a literal.
    pub fn new(site: &'static str) -> Self {
        TwinProbe { p: crate::gpu_dispatch::Probe::new(site), site, dev_steps: 0, failed: None, private: false }
    }

    /// The probe of a path that runs under a private profile: same census, no error text.
    pub fn new_private(site: &'static str) -> Self {
        let mut t = Self::new(site);
        t.private = true;
        t
    }

    /// Before any transcript write. `None`: the caller runs the host path.
    pub fn try_dev<T>(&mut self, dev: impl FnOnce() -> DevResult<T>) -> Option<T> {
        match dev() {
            Ok(v) => {
                self.dev_steps += 1;
                Some(v)
            }
            Err(e) => {
                self.fail(e);
                None
            }
        }
    }

    /// After a transcript write (or any time): the device, else the host body.
    pub fn step<T>(&mut self, dev: impl FnOnce() -> DevResult<T>, host: impl FnOnce() -> T) -> T {
        match dev() {
            Ok(v) => {
                self.dev_steps += 1;
                v
            }
            Err(e) => {
                self.fail(e);
                host()
            }
        }
    }

    fn fail(&mut self, e: DevErr) {
        if self.failed.is_none() {
            self.failed = Some(e);
        }
    }
}

impl Drop for TwinProbe {
    fn drop(&mut self) {
        if let Some(e) = self.failed {
            if self.private {
                self.p.launch_failed();
            } else {
                self.p.launch_failed_rc(e.rc());
            }
            #[cfg(test)]
            LAST_FAILURE_LINE.with(|c| *c.borrow_mut() = Some(failure_line(self.site, &e, self.private)));
            fallback_line_once_in(self.site, &e, self.private);
        } else if self.dev_steps > 0 {
            self.p.hit();
        } else {
            self.p.not_resident();
        }
    }
}

/// One `[1TO1-FALLBACK]` line per site per process.
pub(crate) fn fallback_line_once(site: &'static str, e: &DevErr) {
    fallback_line_once_in(site, e, false);
}

/// [`fallback_line_once`] for a path that may run under a private profile (`private`: the fixed text).
pub(crate) fn fallback_line_once_in(site: &'static str, e: &DevErr, private: bool) {
    static SEEN: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let first = match SEEN.lock() {
        Ok(mut g) => g.insert(site),
        Err(p) => p.into_inner().insert(site),
    };
    if first {
        eprintln!("{}", failure_line(site, e, private));
    }
}
