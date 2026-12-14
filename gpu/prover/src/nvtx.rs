//! NVTX ranges for nsys, `ZKML_NVTX=1` (default off). No proof byte reads them.
//! The shim `cuda/nvtx_shim.c` exists only under `cfg(zkml_nvtx)` (`build.rs`).
//! [`install`] also makes every `profile` scope, region and `fs.*` op a range.

use std::marker::PhantomData;
use std::sync::OnceLock;

#[cfg(zkml_nvtx)]
mod ffi {
    unsafe extern "C" {
        pub fn zkml_nvtx_push(p: *const u8, n: usize) -> i32;
        pub fn zkml_nvtx_pop() -> i32;
        pub fn zkml_nvtx_mark(p: *const u8, n: usize);
    }
}

/// True when this binary carries the NVTX shim.
pub const SHIM_BUILT: bool = cfg!(zkml_nvtx);

fn push(name: &str) {
    #[cfg(zkml_nvtx)]
    // SAFETY: the shim copies at most `n` bytes from `p` before it returns.
    unsafe {
        ffi::zkml_nvtx_push(name.as_ptr(), name.len());
    }
    #[cfg(not(zkml_nvtx))]
    let _ = name;
}

fn pop() {
    #[cfg(zkml_nvtx)]
    // SAFETY: no arguments; NVTX ignores a pop on an empty stack.
    unsafe {
        ffi::zkml_nvtx_pop();
    }
}

fn mark_raw(name: &str) {
    #[cfg(zkml_nvtx)]
    // SAFETY: as in `push`.
    unsafe {
        ffi::zkml_nvtx_mark(name.as_ptr(), name.len());
    }
    #[cfg(not(zkml_nvtx))]
    let _ = name;
}

static ON: OnceLock<bool> = OnceLock::new();

/// Read `ZKML_NVTX` once; when on and the shim is built, route the profile
/// hooks to NVTX. Idempotent. Returns whether ranges are live.
pub fn install() -> bool {
    *ON.get_or_init(|| {
        if !crate::runtime::flag("ZKML_NVTX") {
            return false;
        }
        if !SHIM_BUILT {
            eprintln!("[NVTX] ZKML_NVTX=1 but this build has no NVTX shim; ranges off");
            return false;
        }
        let hooks = crate::profile::RangeHooks { push, pop, mark: mark_raw };
        if !crate::profile::set_range_hooks(hooks) {
            eprintln!("[NVTX] profile range hooks were already set; scope ranges off");
        }
        eprintln!("[NVTX] on: profile scopes, regions and transcript ops are ranges");
        true
    })
}

/// True when NVTX ranges are live (reads the flag on first use).
#[inline]
pub fn on() -> bool {
    install()
}

/// One NVTX range; pops on drop, on the thread that pushed it.
pub struct Range {
    live: bool,
    _not_send: PhantomData<*const ()>,
}

/// Open a range named `name`. Inert unless [`on`].
#[must_use = "the range closes when this guard drops"]
pub fn range(name: &str) -> Range {
    let live = on();
    if live {
        push(name);
    }
    Range { live, _not_send: PhantomData }
}

/// [`range`] with a name built only when ranges are live.
#[must_use = "the range closes when this guard drops"]
pub fn range_with(name: impl FnOnce() -> String) -> Range {
    let live = on();
    if live {
        push(&name());
    }
    Range { live, _not_send: PhantomData }
}

impl Drop for Range {
    fn drop(&mut self) {
        if self.live {
            pop();
        }
    }
}

/// A point event. Inert unless [`on`].
pub fn mark(name: &str) {
    if on() {
        mark_raw(name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without the shim the guards are inert whatever `ZKML_NVTX` says.
    #[test]
    fn without_the_shim_every_range_is_inert() {
        if SHIM_BUILT {
            return;
        }
        assert!(!on());
        let r = range("PROVE");
        assert!(!r.live);
        let mut built = false;
        let l = range_with(|| {
            built = true;
            "layer 0".to_string()
        });
        assert!(!l.live && !built, "a name was built for an inert range");
        mark("PROVE");
    }
}
