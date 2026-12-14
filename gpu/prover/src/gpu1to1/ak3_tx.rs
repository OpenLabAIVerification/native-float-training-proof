//! The sync-free sum-check loop with a device transcript twin (GPU-TX2).
//!
//! Per round the device runs `sc_round`, `k_tx_round` (absorb the round
//! polynomial, squeeze 3 coordinates, ratchet) and a fold that reads the
//! challenge from device memory. The host does not wait inside the loop: 1
//! download of the rounds log, the challenges and the finals ends it. The
//! caller then replays every round on its own chain (the reference) and
//! refuses the proof if one device challenge differs from the host one, so a
//! device fault can abort a proof but never change its bytes.
//!
//! Scrub (R-SC3): the table, its ping-pong twin, the scratch of table 0 of
//! the first in-place fold (no copy-back of the other tables) and the log are `ScrubBuf`s (full capacity zeroed at drop, on every error
//! path). The per-round scrub of the retired table is deferred to the end of
//! the loop: the older half of a fold level stays in device memory until then.

use super::*;
use std::sync::OnceLock;

/// The chain gave no device state: the device loop is refused (never a host fallback).
pub const NO_STATE: &str = "ak3 devtx: chain has no device state";
/// The flag is refused under a private profile until T-SC1 logs the k_fold_dev and
/// tx_round launches (R-SC6 register row and launch-log entry).
pub const PROFILE_REFUSED: &str =
    "ak3 devtx: refused under a private profile (T-SC1 does not log k_fold_dev and tx_round)";
/// A form (b) sum-check (version-4 port FT: 3 of the d + 1 values absorbed) has no device loop.
pub const FORM_B_REFUSED: &str = "ak3 devtx: refused for a form (b) sum-check (no device loop, no KAT)";

/// A device challenge differs from the host chain's (the caller adds the round).
pub const FS_DEVICE_MISMATCH: &str = "ak3 devtx: device challenge differs from the host chain";

static LOOPS: AtomicU64 = AtomicU64::new(0);
static ROUNDS: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static SYNCS: AtomicU64 = AtomicU64::new(0);

/// Test hooks of this thread: the mode, a challenge tag flipped at one round, a
/// non-canonical word planted into one round polynomial (planted device faults).
#[cfg(test)]
pub(crate) mod hooks {
    use std::cell::Cell;
    thread_local! {
        pub(crate) static MODE: Cell<Option<u8>> = const { Cell::new(None) };
        pub(crate) static FLIP: Cell<Option<usize>> = const { Cell::new(None) };
        pub(crate) static PLANT: Cell<Option<usize>> = const { Cell::new(None) };
    }
}

/// A device loop was refused because the chain has no state.
pub fn count_fallback() {
    FALLBACK.fetch_add(1, Ordering::Relaxed);
}

/// (loops, rounds, refused, syncs) since process start.
pub fn counts() -> (u64, u64, u64, u64) {
    (
        LOOPS.load(Ordering::Relaxed),
        ROUNDS.load(Ordering::Relaxed),
        FALLBACK.load(Ordering::Relaxed),
        SYNCS.load(Ordering::Relaxed),
    )
}

/// One line per proof; a row labelled flag-on needs `loops > 0` and `fallback=0`.
pub fn report() {
    let (l, r, f, s) = counts();
    if l + f > 0 || devtx_mode().unwrap_or(0) > 0 {
        eprintln!("[AK3-DEVTX] loops={l} rounds={r} fallback={f} syncs={s}");
    }
}

/// `ZKML_AK3_DEVTX`: unset is `1` under the open profile (`0` otherwise and in
/// this crate's tests); `0` off; `1` device loop with the replay compare;
/// `2` the same with a lock-step check of the 2 chain states after every round
/// (test only). Anything else is refused; `1` under a private profile is
/// refused by name in `dev_rounds_tx`.
pub fn devtx_mode() -> Result<u8, String> {
    #[cfg(test)]
    if let Some(m) = hooks::MODE.with(|c| c.get()) {
        return Ok(m);
    }
    match std::env::var("ZKML_AK3_DEVTX") {
        Err(_) => Ok(u8::from(
            !cfg!(test) && zkml_reduction::privacy_profile::active() == zkml_verifier::profile::Profile::Open,
        )),
        Ok(v) => match v.as_str() {
            "" | "0" => Ok(0),
            "1" => Ok(1),
            "2" => Ok(2),
            _ => Err(format!("ak3 devtx: ZKML_AK3_DEVTX={v:?} must be 0, 1 or 2")),
        },
    }
}

fn keys() -> Result<[u8; 96], String> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    static K: OnceLock<Result<[u8; 96], String>> = OnceLock::new();
    K.get_or_init(|| {
        let mut k = [0u8; 96];
        // SAFETY: 96 writable bytes.
        let rc = unsafe { ffi::zkml_1to1_ak3_tx_keys(k.as_mut_ptr()) };
        if rc != 0 { Err(format!("ak3 devtx: context keys: rc {rc}")) } else { Ok(k) }
    })
    .clone()
}

fn de<T>(r: DevResult<T>, w: &str) -> Result<T, String> {
    r.map_err(|e| format!("ak3 devtx: {w}: {e:?}"))
}

fn rc(rc: i32, w: &str) -> Result<(), String> {
    if rc != 0 { Err(format!("ak3 devtx: {w}: rc {rc}")) } else { Ok(()) }
}

fn state_words(s: &[u8; 32], idx: u64) -> [u64; 5] {
    let mut w = [0u64; 5];
    for (i, c) in s.chunks_exact(8).enumerate() {
        w[i] = u64::from_le_bytes(c.try_into().unwrap_or([0; 8]));
    }
    w[4] = idx;
    w
}

fn state_of(w: &[u64]) -> ([u8; 32], u64) {
    let mut s = [0u8; 32];
    for i in 0..4 {
        s[8 * i..8 * i + 8].copy_from_slice(&w[i].to_le_bytes());
    }
    (s, w[4])
}

/// After each round (lock-step mode): `(round, polynomial words, challenge,
/// device chain state)`.
pub type Step<'a> = &'a mut dyn FnMut(usize, &[u64], E3, ([u8; 32], u64)) -> Result<(), String>;

/// What the loop leaves for the host.
pub struct TxOut {
    /// The round polynomials, `3 (d + 1)` words each, as the device absorbed them.
    pub polys: Vec<Vec<u64>>,
    /// The device challenge of each round.
    pub chals: Vec<E3>,
    /// The table values once every variable is bound.
    pub finals: Vec<E3>,
}

impl Sc {
    /// All rounds of this sum-check on the device from the chain state `st0`
    /// (the host chain's `(s, idx)`), with the tags of the round frame `tags.0`
    /// and the challenge `tags.1`. The frame carries `3 (d + 1)` words.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rounds_dev(
        mut self,
        eng: &Eng,
        prog: &DevBuf<u64>,
        nmono: usize,
        d: usize,
        tags: (&[u8], &[u8]),
        st0: ([u8; 32], u64),
        mut step: Option<Step<'_>>,
    ) -> Result<TxOut, String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if d > DEG_MAX || prog.len() < MONO_WORDS * nmono || !self.len.is_power_of_two() {
            return Err("ak3 devtx: shape".to_string());
        }
        if tags.0.len() > 64 || tags.1.len() > 64 {
            return Err("ak3 devtx: tag over 64 bytes".to_string());
        }
        let keys = keys()?;
        let ntab = self.ntab;
        let n = self.len.trailing_zeros() as usize;
        let nw = 3 * (d + 1);
        let (o_chal, o_fin) = (n * nw, n * nw + 3 * n);
        let o_err = o_fin + 3 * ntab;
        let mut lg = de(eng.zeroed(o_err + 2), "log alloc")?;
        let mut stb = de(eng.upload(&state_words(&st0.0, st0.1)), "state upload")?;
        let stp = stb.ptr_mut() as *mut c_void;
        let base = lg.ptr_mut();
        // SAFETY: offsets inside the `o_err + 2` words of the log.
        let (rlog, chal, fin, errp) =
            unsafe { (base, base.add(o_chal), base.add(o_fin), base.add(o_err) as *mut u32) };
        if step.is_some() {
            let sw = de(stb.download_on(eng.s), "state read")?;
            SYNCS.fetch_add(1, Ordering::Relaxed);
            if state_of(&sw) != st0 {
                return Err(format!("{FS_DEVICE_MISMATCH}: start state"));
            }
        }
        let a = self.buf.ptr_mut();
        let cap = self.buf.len() / 3;
        let (mut off, mut mid) = (self.off, self.mid);
        // SAFETY: slot 0 of the tables is at entry `off` of the buffer.
        let (mut cur, mut in_a, mut len) = (unsafe { a.add(3 * off) }, true, self.len);
        let (mut bbuf, mut tmp): (Option<ScrubBuf>, Option<ScrubBuf>) = (None, None);
        let mut tail_done = false;
        for k in 0..n {
            // SAFETY: slot k of the log; `cur` holds `ntab` tables of `len` entries.
            let (pk, ck) = unsafe { (rlog.add(k * nw), chal.add(3 * k)) };
            let h = len / 2;
            let hook_active = {
                #[cfg(test)]
                {
                    hooks::PLANT.with(|c| c.get()).is_some() || hooks::FLIP.with(|c| c.get()).is_some()
                }
                #[cfg(not(test))]
                {
                    false
                }
            };
            // 1-block fused tail loop: runs all remaining rounds (sc_round + tx_round + fold)
            // and writes finals in one launch when the working set fits L2 and skips in-place fold.
            if step.is_none()
                && !hook_active
                && len <= 512
                && 24 * ntab * h < inplace_min()
                && nmono * h <= 4096
                && ntab * h <= 8192
            {
                let buf1: *mut u64 = if in_a {
                    if bbuf.is_none() {
                        bbuf = Some(de(eng.uninit(3 * ntab * h), "ping-pong table")?);
                    }
                    bbuf.as_mut().map(|b| b.ptr_mut()).ok_or("ak3 devtx: table")?
                } else {
                    a
                };
                rc(
                    unsafe {
                        ffi::zkml_1to1_ak3_tail_loop(
                            cur,
                            buf1,
                            len as u64,
                            ntab as u32,
                            prog.ptr(),
                            nmono as u32,
                            d as u32,
                            keys.as_ptr(),
                            stp,
                            tags.0.as_ptr(),
                            tags.0.len() as u32,
                            tags.1.as_ptr(),
                            tags.1.len() as u32,
                            pk,
                            ck,
                            fin,
                            errp,
                            eng.st(),
                        )
                    },
                    "tail_loop",
                )?;
                tail_done = true;
                break;
            }
            #[cfg(test)]
            let plant_k = hooks::PLANT.with(|c| c.get()) == Some(k);
            #[cfg(not(test))]
            let plant_k = false;
            #[cfg(test)]
            let tcv: Vec<u8> = {
                let mut v = tags.1.to_vec();
                if hooks::FLIP.with(|c| c.get()) == Some(k) {
                    v[0] ^= 1;
                }
                v
            };
            #[cfg(test)]
            let tc: &[u8] = &tcv;
            #[cfg(not(test))]
            let tc: &[u8] = tags.1;
            if plant_k {
                rc(
                    unsafe {
                        ffi::zkml_1to1_ak3_sc_round(
                            cur,
                            len as u64,
                            ntab as u32,
                            prog.ptr(),
                            nmono as u32,
                            d as u32,
                            eng.partials.ptr() as *mut u64,
                            pk,
                            eng.st(),
                        )
                    },
                    "sc_round",
                )?;
                #[cfg(test)]
                {
                    let bad = de(eng.upload(&[P, 0, 0]), "planted word")?;
                    de(eng.lincomb_into(&[(bad.ptr(), ONE)], 1, pk), "planted word")?;
                }
                rc(
                    unsafe {
                        ffi::zkml_1to1_ak3_tx_round(
                            keys.as_ptr(),
                            stp,
                            tags.0.as_ptr(),
                            tags.0.len() as u32,
                            tc.as_ptr(),
                            tc.len() as u32,
                            pk,
                            nw as u32,
                            ck,
                            errp,
                            eng.st(),
                        )
                    },
                    "tx_round",
                )?;
            } else {
                let mut g = 0u32;
                rc(
                    unsafe {
                        ffi::zkml_1to1_ak3_sc_round_partials(
                            cur,
                            len as u64,
                            ntab as u32,
                            prog.ptr(),
                            nmono as u32,
                            d as u32,
                            eng.partials.ptr() as *mut u64,
                            &mut g,
                            eng.st(),
                        )
                    },
                    "sc_round_partials",
                )?;
                rc(
                    unsafe {
                        ffi::zkml_1to1_ak3_final_tx_round(
                            eng.partials.ptr(),
                            g,
                            d as u32,
                            keys.as_ptr(),
                            stp,
                            tags.0.as_ptr(),
                            tags.0.len() as u32,
                            tc.as_ptr(),
                            tc.len() as u32,
                            pk,
                            ck,
                            errp,
                            eng.st(),
                        )
                    },
                    "final_tx_round",
                )?;
            }
            if 24 * ntab * h >= inplace_min() && h > 0 {
                // In place on the table (large): no copy-back (`fold_inplace`).
                // SAFETY: `fold_inplace` gives `m` slots of `len` entries at `src`
                // and room for `m h` entries at `dst`; `ck` is this round's challenge.
                let mut f = |src: *const u64, m: usize, dst: *mut u64| {
                    rc_ok(unsafe { ffi::zkml_1to1_ak3_fold_dev(src, len as u64, m as u32, ck, dst, eng.st()) }, "fold_dev")
                };
                off = de(fold_inplace(eng, a, cap, ntab, len, off, &mut mid, &mut tmp, &mut f), "fold in place")?;
                // SAFETY: `off` is 0 or the other half of the buffer (checked there).
                cur = unsafe { a.add(3 * off) };
            } else {
                // Ping-pong: round k reads one table and writes the other; the older level
                // is not scrubbed until the end of the loop.
                let dst: *mut u64 = if in_a {
                    if bbuf.is_none() {
                        bbuf = Some(de(eng.uninit(3 * ntab * h), "ping-pong table")?);
                    }
                    bbuf.as_mut().map(|b| b.ptr_mut()).ok_or("ak3 devtx: table")?
                } else {
                    a
                };
                rc(
                    unsafe { ffi::zkml_1to1_ak3_fold_dev(cur, len as u64, ntab as u32, ck, dst, eng.st()) },
                    "fold_dev",
                )?;
                cur = dst;
                in_a = !in_a;
            }
            len = h;
            if let Some(step) = step.as_mut() {
                let w = de(lg.download_on(eng.s), "log read")?;
                let sw = de(stb.download_on(eng.s), "state read")?;
                SYNCS.fetch_add(2, Ordering::Relaxed);
                let c: E3 = [w[o_chal + 3 * k], w[o_chal + 3 * k + 1], w[o_chal + 3 * k + 2]];
                step(k, &w[k * nw..(k + 1) * nw], c, state_of(&sw))?;
            }
        }
        if !tail_done {
            de(eng.lincomb_into(&[(cur, ONE)], ntab, fin), "finals copy")?;
        }
        let w = de(lg.download_on(eng.s), "log read")?;
        SYNCS.fetch_add(1, Ordering::Relaxed);
        LOOPS.fetch_add(1, Ordering::Relaxed);
        ROUNDS.fetch_add(n as u64, Ordering::Relaxed);
        if w[o_err] as u32 != 0 {
            return Err(format!("ak3 devtx: frame over a chunk (err {})", w[o_err] as u32));
        }
        let polys: Vec<Vec<u64>> = (0..n).map(|k| w[k * nw..(k + 1) * nw].to_vec()).collect();
        if let Some((k, _)) = polys.iter().enumerate().find(|(_, p)| p.iter().any(|&x| x >= P)) {
            return Err(format!("{FS_DEVICE_MISMATCH}: non-canonical round word at round {k} of {n}"));
        }
        Ok(TxOut {
            polys,
            chals: w[o_chal..o_fin].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            finals: unflat(&w[o_fin..o_err]),
        })
    }
}
