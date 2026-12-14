//! One arena per forward module. Sized once from the plan, then carved.
//!
//! Every module buffer comes from here: no `cudaMalloc` inside A or M.
//! Pass 1 runs the plan on a `Sizer` (host only, no device). Pass 2 runs the
//! same plan on the `Arena` built from the sizer's total.

/// 256 byte alignment of every region (a8 and Ozaki entries need 16, TMA 128).
pub const ALIGN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// Goldilocks field element, `u64`.
    Gl64,
    /// Bytes: E4M3 codes.
    U8,
    /// 16 bit words: BF16 codes.
    U16,
    /// `u32` words: refusal flags, row indices.
    U32,
    /// Signed 128 bit integers as 2 words (denominators, requant numerators).
    I128,
}

impl Elem {
    pub fn bytes(self) -> usize {
        match self {
            Elem::Gl64 => 8,
            Elem::U8 => 1,
            Elem::U16 => 2,
            Elem::U32 => 4,
            Elem::I128 => 16,
        }
    }
}

/// A carved range. `ptr` is the device address (0 while sizing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub ptr: usize,
    pub off: usize,
    pub len: usize,
    pub elem: Elem,
    /// Secret regions are zeroed at layer end (R-SC3) and never read back
    /// except through a counted `DevCapture` download.
    pub secret: bool,
}

impl Region {
    pub fn bytes(&self) -> usize {
        self.len * self.elem.bytes()
    }
    pub fn dev_ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ArenaErr {
    /// A real arena ran out: the plan pass undercounted (a bug, not a retry).
    Exhausted { name: &'static str, need: usize, free: usize },
    Dup(&'static str),
    Device(String),
}

/// The allocation interface A, M and H write against. Both the `Sizer` and the
/// device `Arena` implement it, so a plan runs twice with the same code.
pub trait Alloc {
    fn alloc(
        &mut self,
        name: &'static str,
        len: usize,
        elem: Elem,
        secret: bool,
    ) -> Result<Region, ArenaErr>;
    /// A named refusal site (one device word); see `refusal.rs`.
    fn site(&mut self, name: &'static str) -> Result<crate::gpu1to1::fwdmod::refusal::Site, ArenaErr>;

    fn alloc_secret(&mut self, name: &'static str, len: usize, elem: Elem) -> Result<Region, ArenaErr> {
        self.alloc(name, len, elem, true)
    }
    fn alloc_public(&mut self, name: &'static str, len: usize, elem: Elem) -> Result<Region, ArenaErr> {
        self.alloc(name, len, elem, false)
    }
    /// Byte form for callers that size in bytes (`U8` elements).
    fn alloc_secret_bytes(&mut self, name: &'static str, bytes: usize) -> Result<Region, ArenaErr> {
        self.alloc(name, bytes, Elem::U8, true)
    }
    fn alloc_public_bytes(&mut self, name: &'static str, bytes: usize) -> Result<Region, ArenaErr> {
        self.alloc(name, bytes, Elem::U8, false)
    }
}

fn round_up(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// Names must be unique per layer: the compare harness and the census key on them.
#[derive(Default)]
pub struct Sizer {
    cursor: usize,
    names: Vec<&'static str>,
    sites: Vec<&'static str>,
    secret_bytes: usize,
}

impl Sizer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn total_bytes(&self) -> usize {
        self.cursor
    }
    pub fn secret_bytes(&self) -> usize {
        self.secret_bytes
    }
    pub fn site_names(&self) -> &[&'static str] {
        &self.sites
    }
    pub fn region_names(&self) -> &[&'static str] {
        &self.names
    }
}

impl Alloc for Sizer {
    fn alloc(&mut self, name: &'static str, len: usize, elem: Elem, secret: bool) -> Result<Region, ArenaErr> {
        if self.names.contains(&name) {
            return Err(ArenaErr::Dup(name));
        }
        self.names.push(name);
        let off = self.cursor;
        let bytes = round_up(len * elem.bytes());
        self.cursor += bytes;
        if secret {
            self.secret_bytes += bytes;
        }
        Ok(Region { ptr: 0, off, len, elem, secret })
    }
    fn site(&mut self, name: &'static str) -> Result<crate::gpu1to1::fwdmod::refusal::Site, ArenaErr> {
        if self.sites.contains(&name) {
            return Err(ArenaErr::Dup(name));
        }
        self.sites.push(name);
        Ok(crate::gpu1to1::fwdmod::refusal::Site(self.sites.len() as u16 - 1))
    }
}

/// The arena's one device allocation, shared by the arena and by every
/// `GpuMatrix::borrowed` view of it. `Class::Secret`: scrubbed and freed when the
/// last holder drops.
#[cfg(feature = "cuda_kernels")]
pub struct ArenaBuf(crate::gpu1to1::ak3_mem::DevBuf<u64>);

// SAFETY: the device address is used only through the FFI and never
// dereferenced on the host; holders keep it alive, none launch through it
// concurrently (one stream per layer call).
#[cfg(feature = "cuda_kernels")]
unsafe impl Send for ArenaBuf {}
// SAFETY: as above; shared only as an opaque owner of the allocation.
#[cfg(feature = "cuda_kernels")]
unsafe impl Sync for ArenaBuf {}

/// The device arena: one allocation, bump carved, reset per layer call.
#[cfg(feature = "cuda_kernels")]
pub struct Arena {
    buf: std::sync::Arc<ArenaBuf>,
    cap: usize,
    cursor: usize,
    high: usize,
    names: Vec<&'static str>,
    sites: Vec<&'static str>,
    secret: Vec<(usize, usize)>,
}

#[cfg(feature = "cuda_kernels")]
impl Arena {
    /// `sizer` came from running the plan once. The one device allocation is
    /// `Class::Secret` (scrubbed and freed at drop, never pooled).
    pub fn new(sizer: &Sizer, s: crate::gpu1to1::ak3_mem::Stream) -> Result<Self, ArenaErr> {
        use crate::gpu1to1::ak3_mem::{Class, DevBuf};
        let words = sizer.total_bytes().div_ceil(8).max(1);
        let buf = DevBuf::<u64>::zeroed_on(words, Class::Secret, s).map_err(|e| ArenaErr::Device(format!("{e:?}")))?;
        Ok(Arena { buf: std::sync::Arc::new(ArenaBuf(buf)), cap: words * 8, cursor: 0, high: 0, names: vec![], sites: vec![], secret: vec![] })
    }
    pub fn high_water_bytes(&self) -> usize {
        self.high
    }
    /// Start the next layer call: the cursor returns to 0, names clear.
    /// Secret ranges of the previous call must have been scrubbed by `scrub_secret`.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.names.clear();
        self.sites.clear();
        self.secret.clear();
    }
    /// Zero every secret range on `s` (layer end and abort).
    pub fn scrub_secret(&mut self, s: crate::gpu1to1::ak3_mem::Stream) -> Result<(), ArenaErr> {
        let base = self.buf.0.ptr() as usize;
        for &(off, bytes) in &self.secret {
            // SAFETY: [base+off, +bytes) lies inside the arena allocation.
            let rc = unsafe { crate::gpu1to1::fwdmod::ffi::zkml_1to1_fwdm_memset((base + off) as *mut u8, 0, bytes, s.raw()) };
            if rc != 0 {
                return Err(ArenaErr::Device(format!("scrub rc={rc}")));
            }
        }
        self.secret.clear();
        Ok(())
    }
}

#[cfg(feature = "cuda_kernels")]
impl Arena {
    /// The owner a borrowed view keeps alive (the allocation).
    pub fn owner(&self) -> std::sync::Arc<dyn std::any::Any + Send + Sync> {
        self.buf.clone()
    }
    /// A `GpuMatrix` view of a `Gl64` region. Valid while any view or the
    /// arena lives; drop frees nothing.
    pub fn view(&self, r: &Region) -> crate::gpu_ntt::GpuMatrix {
        crate::gpu_ntt::GpuMatrix::borrowed(r.ptr, r.len, self.owner())
    }
}

#[cfg(feature = "cuda_kernels")]
impl Arena {
    /// Host to region copy on `s`, waited (tests and the weight upload).
    pub fn write(&self, r: &Region, host: &[u8], s: crate::gpu1to1::ak3_mem::Stream) -> Result<(), ArenaErr> {
        if host.len() > r.bytes() {
            return Err(ArenaErr::Device(format!("write of {} B into a {} B region", host.len(), r.bytes())));
        }
        // SAFETY: `r` lies in this arena; `host` is `host.len()` readable bytes.
        let rc = unsafe { crate::gpu1to1::fwdmod::ffi::zkml_1to1_fwdm_write(r.dev_ptr(), host.as_ptr(), host.len(), s.raw()) };
        if rc != 0 { Err(ArenaErr::Device(format!("write rc={rc}"))) } else { Ok(()) }
    }
    /// Region to host copy (compare gate and tests), waited.
    pub fn read(&self, r: &Region, s: crate::gpu1to1::ak3_mem::Stream) -> Result<Vec<u8>, ArenaErr> {
        let mut v = vec![0u8; r.bytes()];
        // SAFETY: `r` lies in this arena; `v` holds `r.bytes()`.
        let rc = unsafe { crate::gpu1to1::fwdmod::ffi::zkml_1to1_fwdm_read(v.as_mut_ptr(), r.dev_ptr(), r.bytes(), s.raw()) };
        if rc != 0 { Err(ArenaErr::Device(format!("read rc={rc}"))) } else { Ok(v) }
    }
}

#[cfg(feature = "cuda_kernels")]
impl Alloc for Arena {
    fn alloc(&mut self, name: &'static str, len: usize, elem: Elem, secret: bool) -> Result<Region, ArenaErr> {
        if self.names.contains(&name) {
            return Err(ArenaErr::Dup(name));
        }
        let bytes = round_up(len * elem.bytes());
        if self.cursor + bytes > self.cap {
            return Err(ArenaErr::Exhausted { name, need: bytes, free: self.cap - self.cursor });
        }
        self.names.push(name);
        let off = self.cursor;
        self.cursor += bytes;
        self.high = self.high.max(self.cursor);
        if secret {
            self.secret.push((off, bytes));
        }
        Ok(Region { ptr: self.buf.0.ptr() as usize + off, off, len, elem, secret })
    }
    fn site(&mut self, name: &'static str) -> Result<crate::gpu1to1::fwdmod::refusal::Site, ArenaErr> {
        if self.sites.contains(&name) {
            return Err(ArenaErr::Dup(name));
        }
        self.sites.push(name);
        Ok(crate::gpu1to1::fwdmod::refusal::Site(self.sites.len() as u16 - 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizer_aligns_and_refuses_duplicates() {
        let mut z = Sizer::new();
        let a = z.alloc_public("a", 3, Elem::Gl64).unwrap();
        let b = z.alloc_secret("b", 5, Elem::U8).unwrap();
        assert_eq!(a.off, 0);
        assert_eq!(b.off, ALIGN);
        assert_eq!(z.total_bytes(), 2 * ALIGN);
        assert_eq!(z.secret_bytes(), ALIGN);
        assert_eq!(z.alloc_public("a", 1, Elem::U32), Err(ArenaErr::Dup("a")));
        assert_eq!(z.site("s0").unwrap().0, 0);
        assert!(z.site("s0").is_err());
    }
}
