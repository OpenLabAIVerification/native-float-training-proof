// Merged-pool tests of ak3_mem (field_k3 builds); the panic scan skips tests/.
use crate::gpu1to1::ak3_mem::*;
use crate::gpu1to1::ak3::{self as engine, Eng, scrub_test};

fn env(pairs: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    let v: Vec<(String, String)> = pairs.iter().map(|(k, x)| (k.to_string(), x.to_string())).collect();
    move |k| v.iter().find(|(n, _)| n == k).map(|(_, x)| x.clone())
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_pool_flags_are_refused_by_name() {
    let total = Some(80u64 << 30);
    let d = parse_pool_cfg(env(&[]), total).expect("defaults");
    assert_eq!((d.work, d.secret, d.sum), (1 << 30, 1 << 30, 2 << 30));
    let off = parse_pool_cfg(env(&[("ZKML_AK3_POOL", "0")]), total).expect("off");
    assert_eq!((off.work, off.secret, off.sum), (0, 0, 0));
    let ok = parse_pool_cfg(env(&[("ZKML_AK3_POOL_MIB", "512"), ("ZKML_AK3_POOL_WORK_MIB", "256")]), total);
    assert_eq!(ok.map(|c| (c.work, c.secret)), Ok((256 << 20, 512 << 20)));
    let bad: &[(&[(&str, &str)], &str)] = &[
        (&[("ZKML_AK3_POOL", "2")], "ZKML_AK3_POOL"),
        (&[("ZKML_AK3_POOL", "")], "ZKML_AK3_POOL"),
        (&[("ZKML_AK3_POOL", "off")], "ZKML_AK3_POOL"),
        (&[("ZKML_AK3_POOL_MIB", "abc")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_MIB", "")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_MIB", "-1")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_MIB", "1.5")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_MIB", "17592186044416")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_MIB", "18446744073709551615")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_WORK_MIB", "x")], "ZKML_AK3_POOL_WORK_MIB"),
        (&[("ZKML_AK3_POOL_WORK_MIB", "17592186044416")], "ZKML_AK3_POOL_WORK_MIB"),
        (&[("ZKML_AK3_POOL_SUM_MIB", "-5")], "ZKML_AK3_POOL_SUM_MIB"),
        (&[("ZKML_AK3_POOL_MIB", "4096")], "ZKML_AK3_POOL_MIB"),
        (&[("ZKML_AK3_POOL_WORK_MIB", "4096")], "ZKML_AK3_POOL_WORK_MIB"),
        (&[("ZKML_AK3_POOL_SUM_MIB", "99999999")], "ZKML_AK3_POOL_SUM_MIB"),
        (&[("ZKML_AK3_POOL_GIB", "8")], "ZKML_AK3_POOL_GIB"),
    ];
    for (kv, name) in bad {
        let r = parse_pool_cfg(env(kv), total);
        let e = r.expect_err(&format!("{kv:?} must be refused"));
        assert!(e.contains(name), "{kv:?}: the refusal {e:?} does not name {name}");
    }
    println!("AK3_POOL_FLAGS_PASS refused={}", bad.len());
}

/// A Secret block waits in the engine pool; a Work block waits in the
/// Work pool; one fresh allocation fails twice (the Work retry, then the
/// first AK3 try) and must succeed after the flush and the drain.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_merged_pools_alloc_failure_flush_drain_retry() {
    let _g = pool_iso::hooks();
    let eng = Eng::new().expect("engine");
    trim_pool();
    // Other engines may hold idle Secret blocks; none changes while the lock is held.
    let idle0 = secret_idle_bytes();
    let s = eng.stream();
    let n = 1usize << 18;
    scrub_test::start(false);
    // Secret pool: 1 block of n words; 1 more freed block waits for a sync.
    drop(eng.zeroed(n).expect("zeroed"));
    eng.flush_scrubs();
    drop(eng.zeroed(n + 1).expect("zeroed"));
    assert_eq!(eng.pool_held().0, 1);
    assert_eq!(eng.scrub_pending().0, 1, "a freed block waits for a sync");
    // Work pool: 2 blocks.
    let w0 = pooled_bytes();
    drop(DevBuf::<u64>::zeroed_on(n + 2, Class::Work, s).expect("work"));
    drop(DevBuf::<u64>::zeroed_on(n + 3, Class::Work, s).expect("work"));
    assert!(pooled_bytes() > w0, "the Work pool holds blocks");
    assert!(secret_idle_bytes() > idle0, "the sum accounting sees the Secret pool");
    let (_, syncs0) = engine::scrub_calls();
    inject_malloc_fail(0, 2);
    let b = eng.zeroed(n + 100).expect("the retry after flush and drain must succeed");
    assert_eq!(inject_left(), 0, "both injected failures were used");
    assert_eq!(eng.pool_held(), (0, 0), "the Secret pool was not drained");
    assert_eq!(eng.scrub_pending(), (0, 0), "the pending blocks were not flushed");
    assert_eq!(pooled_bytes(), 0, "the Work pool was not trimmed");
    assert_eq!(secret_idle_bytes(), idle0, "the Secret idle count is stale");
    assert_eq!(engine::scrub_calls().1, syncs0 + 1, "the flush is 1 sync");
    drop(b);
    // No pool to free: a failure that persists is a named Err.
    let eng2 = Eng::new().expect("engine");
    inject_malloc_fail(0, 100);
    assert!(eng2.zeroed(n + 200).is_err(), "a persistent failure must refuse");
    inject_malloc_fail(0, 0);
    let (_, nz, _, dnz) = scrub_test::reuse_counts();
    scrub_test::stop();
    assert_eq!((nz, dnz), (0, 0));
    println!("AK3_POOL_FAIL_PASS flush drain retry");
}

/// Both pools full: a Work block and a Secret block never cross class,
/// the sum of both stays under the cap, and the dirty block read at its
/// reuse is zero.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_merged_pools_class_sum_and_zero() {
    let _g = pool_iso::hooks();
    let eng = Eng::new().expect("engine");
    trim_pool();
    let s = eng.stream();
    let cfg = pool_cfg().expect("cfg");
    let n = 1usize << 20;
    let secret: Vec<u64> = (0..n as u64).map(|x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1).collect();
    let nz_of = |b: &DevBuf<u64>| b.download_on(s).expect("download").iter().filter(|&&w| w != 0).count();
    scrub_test::start(false);
    // Order: the zero block first, the dirty one last, so the LIFO pool
    // serves the block that held the secret.
    let (x, y) = (eng.zeroed(n).expect("zeroed"), eng.upload(&secret).expect("upload"));
    let dirty = y.ptr() as usize;
    drop(x);
    drop(y);
    eng.flush_scrubs();
    assert_eq!(eng.pool_held().0, 2);
    // A Work block of the same size: freed into the Work pool, never served to the engine.
    let w = DevBuf::<u64>::zeroed_on(n, Class::Work, s).expect("work");
    let wat = w.ptr() as usize;
    assert!(wat != dirty, "a pooled Secret block went to a Work request");
    let w_before = pooled_bytes();
    drop(w);
    assert_eq!(pooled_bytes(), w_before + 8 * n, "the Work block was not pooled");
    assert!(work_pool_addrs().contains(&wat));
    let z = eng.zeroed(n).expect("zeroed");
    assert_eq!(z.ptr() as usize, dirty, "the dirty block was not served");
    assert!(z.ptr() as usize != wat, "a Work block went to a Secret request");
    assert_eq!(nz_of(&z), 0, "the reused block read nonzero");
    // A Work request of the same size gets the Work block, not a Secret one.
    let w2 = DevBuf::<u64>::zeroed_on(n, Class::Work, s).expect("work");
    assert_eq!(w2.ptr() as usize, wat, "the Work request did not get the Work pool block");
    drop(w2);
    // Draining the Secret pool puts no block into the Work pool.
    let wb = pooled_bytes();
    let held = eng.pool_held().1;
    assert!(held > 0);
    let mut addrs: Vec<usize> = Vec::new();
    drop(z);
    eng.flush_scrubs();
    eng.set_pool_cap(0);
    assert_eq!(eng.pool_held(), (0, 0));
    assert_eq!(pooled_bytes(), wb, "a drained Secret block entered the Work pool");
    addrs.extend(work_pool_addrs());
    assert!(!addrs.contains(&dirty) || dirty == wat, "a Secret block address sits in the Work pool");
    // Sum cap: Work holds 8n bytes; Secret may add up to sum - Work.
    eng.set_pool_cap(cfg.sum);
    let room = (cfg.sum as usize).saturating_sub(pooled_bytes() + secret_idle_bytes());
    let blk = 1usize << 27; // 1 GiB
    let k = room / (8 * blk) + 2;
    let bufs: Vec<_> = (0..k).map(|_| eng.zeroed(blk).expect("big")).collect();
    drop(bufs);
    eng.flush_scrubs();
    let total = pooled_bytes() + secret_idle_bytes();
    assert!(total as u64 <= cfg.sum, "both pools passed the sum cap: {total} > {}", cfg.sum);
    assert!(eng.pool_held().1 as u64 <= cfg.sum);
    let (_, nz, _, dnz) = scrub_test::reuse_counts();
    scrub_test::stop();
    assert_eq!((nz, dnz), (0, 0));
    println!("AK3_POOL_MERGED_PASS sum {} of cap {}", total, cfg.sum);
}

/// A1 row 18 (D-23H (1)): a D2H count of another thread waits out a counter hold;
/// control: a bypassing thread's count lands in the held window.
#[cfg(feature = "cuda_kernels")]
#[test]
fn test_iso_d2h_hold_excludes_other_threads() {
    let g = pool_iso::hooks();
    let (c0, y0) = all_d2h_count();
    std::thread::spawn(|| {
        pool_iso::bypass(true);
        note_d2h(4);
    })
    .join()
    .expect("control thread");
    let (c1, y1) = all_d2h_count();
    assert_eq!((c1 - c0, y1 - y0), (1, 4), "control: a bypassing count lands in the held window");
    let (tx, rx) = std::sync::mpsc::channel();
    let other = std::thread::spawn(move || {
        note_d2h(4);
        let _ = tx.send(());
    });
    let early = rx.recv_timeout(std::time::Duration::from_millis(1500));
    assert!(early.is_err(), "a D2H count of another thread ran inside the hold");
    assert_eq!(all_d2h_count(), (c1, y1), "the held counter is unchanged");
    drop(g);
    other.join().expect("other thread");
    assert!(rx.try_recv().is_ok(), "after the hold the count lands");
    eprintln!("TEST_ISO_D2H_HOLD control_landed=1 waited=1 after_ok=1");
}

/// A1 row 18: an engine launch of another thread waits out a log hold; control: a
/// bypassing thread's launch lands in the held log.
#[cfg(feature = "cuda_kernels")]
#[test]
fn test_iso_log_hold_excludes_other_threads() {
    let g = pool_iso::hooks();
    engine::launch_log_start();
    std::thread::spawn(|| {
        pool_iso::bypass(true);
        let eng = Eng::new().expect("engine");
        drop(eng.eq(&[engine::ONE]).expect("eq"));
    })
    .join()
    .expect("control thread");
    let ctl = engine::launch_log_take();
    assert!(!ctl.is_empty(), "control: a launch without the lock lands in the held log");
    engine::launch_log_start();
    let (tx, rx) = std::sync::mpsc::channel();
    let other = std::thread::spawn(move || {
        let eng = Eng::new().expect("engine");
        drop(eng.eq(&[engine::ONE]).expect("eq"));
        let _ = tx.send(());
    });
    let early = rx.recv_timeout(std::time::Duration::from_millis(1500));
    assert!(early.is_err(), "an engine launch of another thread ran inside the hold");
    let held = engine::launch_log_take();
    assert!(held.is_empty(), "the held log is unchanged: {held:?}");
    drop(g);
    other.join().expect("other thread");
    assert!(rx.try_recv().is_ok(), "after the hold the launch runs");
    eprintln!("TEST_ISO_LOG_HOLD control_landed={} waited=1 after_ok=1", ctl.len());
}

/// The fns of `src` with a line that `call` matches and no `pool_iso::entry()` between
/// their header and that line (a declaration line is a header itself and is skipped).
fn iso_missing(src: &str, call: &dyn Fn(&str) -> bool) -> (usize, Vec<String>) {
    let lines: Vec<&str> = src.lines().collect();
    let is_fn = |l: &str| {
        let t = l.trim_start();
        let t = ["pub(crate) ", "pub(super) ", "pub "].iter().find_map(|p| t.strip_prefix(p)).unwrap_or(t);
        t.strip_prefix("unsafe ").unwrap_or(t).starts_with("fn ")
    };
    let (mut calls, mut out) = (0usize, Vec::new());
    for (i, l) in lines.iter().enumerate() {
        if l.trim_start().starts_with("//") || !call(l) || is_fn(l) {
            continue;
        }
        calls += 1;
        match (0..i).rev().find(|&j| is_fn(lines[j])) {
            Some(h) if lines[h..i].iter().any(|x| x.contains("pool_iso::entry()")) => {}
            Some(h) => out.push(lines[h].trim().to_string()),
            None => out.push(format!("line {}", i + 1)),
        }
    }
    (calls, out)
}

/// A1 row 18: every fn that launches a logged kernel (ak3 engine, WX, K-ATTN) holds the
/// read side. Planted control: a fn without it is found.
#[cfg(feature = "cuda_kernels")]
#[test]
fn test_iso_entry_at_every_logged_site() {
    let ak3 = |l: &str| l.contains("ffi::zkml_1to1_ak3_");
    let wx = |l: &str| l.contains("zkml_wx_") && l.contains('(');
    let kat = |l: &str| l.contains("ffi::kattn_run(") || l.contains("ffi::kattn_tj_from_tab(");
    let files: [(&str, &str, &dyn Fn(&str) -> bool); 4] = [
        ("ak3.rs", include_str!("../ak3.rs"), &ak3),
        ("ak3_tx.rs", include_str!("../ak3_tx.rs"), &ak3),
        ("wit_dev.rs", include_str!("../wit_dev.rs"), &wx),
        ("kattn.rs", include_str!("../kattn.rs"), &kat),
    ];
    let mut total = 0;
    for (name, src, call) in files {
        let (n, miss) = iso_missing(src, call);
        assert!(n > 0, "{name}: no logged call line found: the scan checks nothing");
        assert!(miss.is_empty(), "{name}: fns without pool_iso::entry(): {miss:?}");
        total += n;
    }
    let planted = "pub fn f() {\n    let x = 1;\n    unsafe { ffi::zkml_1to1_ak3_eq(x) };\n}\n";
    assert_eq!(iso_missing(planted, &ak3), (1, vec!["pub fn f() {".to_string()]), "control: the planted fn is found");
    eprintln!("TEST_ISO_ENTRY_SCAN calls={total} planted_found=1");
}
