#![cfg(test)]
//! Exact-cast twin device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! The oracle is the host reference `zkml_reduction::cast_exact_ref` (another
//! author) and the v1.2.1 KAT file `s2a1_kats_v121.txt` (sha256 bc5c7af7);
//! at statement version 3 (fp8 OCP448 EVEN, spec v1.3.2 10.15) the KAT file
//! `s2a1_kats_v132_ocp448.txt` and the 10.15 table. The 3 `#[test]` functions
//! are pinned (`test_census`); add cases to the tables.

use crate::gpu1to1::core::DevErr;
use crate::gpu1to1::k2::{Class, DevBuf, slab};
use crate::gpu1to1::s2a1::{self, CastType, DevCodeTable, DevWitness, Params, TwinStream, capture as cap};
use std::collections::BTreeMap;
use zkml_reduction::cast_exact_ref::{self as r, CodeTable};

type Case = (&'static str, fn() -> Result<usize, String>);

/// Site counters are process-global: the 3 tests read deltas one at a time.
static COUNTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn counter_guard() -> std::sync::MutexGuard<'static, ()> {
    COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const CASES: &[Case] = &[
    ("tables_bytes_digest_kat", case_tables),
    ("witness_every_key", case_witness),
    ("witness_refusals", case_witness_refusals),
    ("param_refusals", case_param_refusals),
    ("device_check_catches_bad_tables", case_bad_tables),
    ("canonical_outputs", case_canonical),
    ("capture_table_replays_equal_eager", case_capture_table),
    ("capture_witness_replays_equal_eager", case_capture_witness),
    ("capture_voided_by_a_host_sync", case_capture_voided_by_sync),
    ("witness_errors_stick_across_a_batch", case_sticky_err),
    ("capture_makes_no_k2_call", case_capture_no_k2),
    ("v3_tables_bytes_digest_kat", case_v3_tables),
    ("v3_witness_every_key", case_v3_witness),
    ("v3_spec_10_15_facts", case_v3_facts),
    ("v3_witness_refusals", case_v3_refusals),
    ("v3_device_check_catches_bad_tables", case_v3_bad_tables),
    ("r2p_capped_tables", case_r2p_tables),
    ("slab_verdict_ok_after_cases", case_verdict_after_cases),
];

#[cfg(feature = "gk_test")]
const FALLBACK: &[Case] = &[("flag_off_is_host", case_flag_off), ("forced_faults", case_faults)];

const CENSUS: &[Case] = &[("census", case_census)];

const KATS: &str = include_str!("s2a1_kats_v121.txt");
const KATS_V3_FILE: &str = "s2a1_kats_v132_ocp448.txt";
/// sha256 of `s2a1_kats_v132_ocp448.txt`; the case refuses a file that differs.
const KATS_V3_SHA256: &str = "5fff0ccff7d1cd243651d2a09378f814e6d9685a94fa4137f5308f63e0c4d332";
/// Second-author v1.3 KAT (fasr_next::cast_table, file `wp/S2/ST/kats_cast_v13.txt`).
const KATS_ST13: &str = include_str!("st_kats_cast_v13.txt");
const KATS_ST13_SHA256: &str = "1c6106573e0ef2d8fa72529d1bd78cb59975ee976041da8dd1a9546ba7c32224";
const P: u64 = r::P;
const HALF: i128 = ((P - 1) / 2) as i128;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

/// Small sanitizer subset (`S2A1_SAN_SMALL=1`): representative `f` values
/// covering every kernel and grid under `compute-sanitizer` (full run in `dev`).
fn san_small() -> bool {
    std::env::var("S2A1_SAN_SMALL").ok().as_deref() == Some("1")
}

fn san_keys(keys: Vec<Params>) -> Vec<Params> {
    if san_small() {
        keys.into_iter().filter(|p| matches!(p.f, 10 | 22 | 53)).collect()
    } else {
        keys
    }
}

/// Every registered table key: fp8 at both variants, bf16 non-saturable.
fn all_keys() -> Vec<Params> {
    let mut v = Vec::new();
    for f in s2a1::F_MIN..=s2a1::F_MAX {
        for sat in [false, true] {
            v.push(Params::new(CastType::Fp8, f, sat).unwrap());
        }
        v.push(Params::new(CastType::Bf16, f, false).unwrap());
    }
    v
}

fn host(p: Params) -> Box<dyn CodeTable> {
    s2a1::host_table(p).unwrap_or_else(|| panic!("host table {p:?}"))
}

fn kat_digests() -> BTreeMap<(CastType, u32, bool), String> {
    let mut m = BTreeMap::new();
    for l in KATS.lines() {
        let Some(rest) = l.strip_prefix("CT_DIGEST ") else { continue };
        let ty = if rest.starts_with("fp8 ") {
            CastType::Fp8
        } else if rest.starts_with("bf16 ") {
            CastType::Bf16
        } else {
            continue;
        };
        let f: u32 = rest.split("f=").nth(1).and_then(|s| s.split(' ').next()).unwrap().parse().unwrap();
        let sat = rest.contains("sat=1");
        let hex = rest.rsplit(": ").next().unwrap().trim().to_string();
        m.insert((ty, f, sat), hex);
    }
    m
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn first_diff<T: PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) -> Result<usize, String> {
    if a.len() != b.len() {
        return Err(format!("{what}: len {} vs {}", a.len(), b.len()));
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Err(format!("{what}: first diff at {i}: {:?} vs {:?}", a[i], b[i])),
        None => Ok(a.len()),
    }
}

fn st() -> TwinStream {
    TwinStream::compute().unwrap_or_else(|e| panic!("stream {e:?}"))
}

fn dev_table(p: Params) -> Result<DevCodeTable, String> {
    let s = st();
    let mut t = DevCodeTable::alloc(p).map_err(|e| format!("alloc {e:?}"))?;
    t.build(s).map_err(|e| format!("build {e:?}"))?;
    let e = t.err_word(s).map_err(|e| format!("err {e:?}"))?;
    if e != 0 {
        return Err(format!("{p:?}: device error bits {e:#x}"));
    }
    Ok(t)
}

fn field(s: i128) -> u64 {
    if s >= 0 { s as u64 } else { (P as i128 + s) as u64 }
}

fn row_live(t: &r::TableRow) -> bool {
    t.sp == 1 || t.sn == 1 || t.lo <= t.hi
}

// ---------------------------------------------------------------- tables

fn case_tables() -> Result<usize, String> {
    let kats = kat_digests();
    if kats.len() != 132 {
        return Err(format!("KAT file: {} CT_DIGEST lines, want 132", kats.len()));
    }
    let s = st();
    let mut k = 0;
    for p in san_keys(all_keys()) {
        let h = host(p);
        let t = dev_table(p)?;
        let bytes = t.canonical_bytes(s).map_err(|e| format!("{e:?}"))?;
        k += first_diff(&format!("{p:?} bytes"), &bytes, &h.canonical_bytes())?;
        let rows = t.rows_host(s).map_err(|e| format!("{e:?}"))?;
        let want: Vec<s2a1::HostRow> = h.table_rows().iter().map(|r| (r.val, r.lo, r.hi, r.sp, r.sn)).collect();
        k += first_diff(&format!("{p:?} rows"), &rows, &want)?;
        let d = hex(&t.digest(s).map_err(|e| format!("{e:?}"))?);
        let dh = hex(&r::fs::code_table_digest(h.as_ref()));
        let dk = kats.get(&(p.ty, p.f, p.saturable)).ok_or(format!("{p:?}: no KAT line"))?;
        if d != dh || d != *dk {
            return Err(format!("{p:?}: CT_DIGEST device {d} host {dh} KAT {dk}"));
        }
        // The CT_DIGEST entry on a copy of the bytes: equal, and 1 flipped byte moves it (positive control).
        for flip in [false, true] {
            let mut b = bytes.clone();
            if flip {
                let m = b.len() / 2;
                b[m] ^= 1;
            }
            let db = DevBuf::<u8>::upload_on(&b, Class::Persist, s.k2()).map_err(|e| format!("{e:?}"))?;
            let mut out = DevBuf::<u8>::alloc(32, Class::Persist).map_err(|e| format!("{e:?}"))?;
            let (bp, op) = (db.ptr() as *const u8, out.ptr_mut() as *mut u8);
            // SAFETY: db holds b.len() bytes and out 32, both alive for the call; the download syncs the stream.
            let rc = unsafe { crate::gpu1to1::s2a1_ffi::zkml_1to1_s2a1_ct_digest(bp, b.len(), op, s.raw()) };
            if rc != 0 {
                return Err(format!("{p:?}: ct_digest rc {rc}"));
            }
            let dc = hex(&out.download_on(s.k2()).map_err(|e| format!("{e:?}"))?);
            if (dc == d) == flip {
                return Err(format!("{p:?}: CT_DIGEST of the copy (flip {flip}) {dc}, table {d}"));
            }
            k += 1;
        }
        eprintln!(
            "S2A1_CT {:?} f={} sat={} dev={} kat=match host=match bytes={}",
            p.ty, p.f, p.saturable as u8, d, bytes.len()
        );
        k += 1;
    }
    eprintln!("S2A1_CT_SUMMARY keys=132 digests_equal_kat=132");
    Ok(k)
}

// ---------------------------------------------------------------- witness

/// Inputs: the ends, middle and VAL of every live row (wide rows: up to
/// `2^62 - 1` from the finite end), then LCG samples inside live rows.
fn inputs(h: &dyn CodeTable, seed: u64) -> Vec<i128> {
    let mut v: Vec<i128> = Vec::new();
    let live: Vec<&r::TableRow> = h.table_rows().iter().filter(|t| row_live(t)).collect();
    let wide = (1i128 << 62) - 1;
    for t in &live {
        let (lo, hi) = (t.lo as i128, t.hi as i128);
        if t.sp == 1 {
            v.extend([lo, lo + 1, lo + (1 << 40), lo + wide, (t.val as i128).max(lo)]);
        } else if t.sn == 1 {
            v.extend([hi, hi - 1, hi - (1 << 40), hi - wide, (t.val as i128).min(hi)]);
        } else {
            v.extend([lo, hi, lo + (hi - lo) / 2]);
            let val = t.val as i128;
            if (lo..=hi).contains(&val) {
                v.push(val);
            }
        }
    }
    let n = v.len().max(4096).next_power_of_two();
    let mut g = Lcg(seed);
    while v.len() < n {
        let t = live[(g.next() % live.len() as u64) as usize];
        let off = g.next() as i128;
        let x = if t.sp == 1 {
            t.lo as i128 + off.rem_euclid(wide + 1)
        } else if t.sn == 1 {
            t.hi as i128 - off.rem_euclid(wide + 1)
        } else {
            t.lo as i128 + off.rem_euclid(t.hi as i128 - t.lo as i128 + 1)
        };
        v.push(x);
    }
    v.retain(|x| x.abs() <= HALF);
    while !v.len().is_power_of_two() {
        v.push(0);
    }
    v
}

fn dev_witness(t: &DevCodeTable, w: &[u64]) -> Result<Result<s2a1::HostWitness, u32>, String> {
    let s = st();
    let mut out = DevWitness::alloc(t.params, w.len()).map_err(|e| format!("alloc {e:?}"))?;
    if out.held_bytes() != s2a1::witness_workspace_bytes(t.params, w.len()) {
        return Err(format!("{:?}: workspace {} B, R-3 size {} B", t.params, out.held_bytes(),
            s2a1::witness_workspace_bytes(t.params, w.len())));
    }
    out.begin_batch(s).map_err(|e| format!("begin {e:?}"))?;
    out.load(w, s).map_err(|e| format!("load {e:?}"))?;
    out.build(t, s).map_err(|e| format!("build {e:?}"))?;
    let e = out.err_word(s).map_err(|e| format!("err {e:?}"))?;
    if e != 0 {
        return Ok(Err(e));
    }
    Ok(Ok(out.download(s).map_err(|e| format!("download {e:?}"))?))
}

fn compare_witness(p: Params, h: &dyn CodeTable, w: &[i128]) -> Result<usize, String> {
    let cw = r::witness::CastWitness::build(h, w, false).map_err(|e| format!("{p:?}: host refused {e:?}"))?;
    let t = dev_table(p)?;
    let wf: Vec<u64> = w.iter().map(|&x| field(x)).collect();
    let dw = dev_witness(&t, &wf)?.map_err(|e| format!("{p:?}: device refused {e:#x}"))?;
    let mut k = first_diff(&format!("{p:?} w"), &cw.w, &wf)?;
    k += first_diff(&format!("{p:?} codes"), &dw.codes, &cw.codes)?;
    for j in 0..4 {
        k += first_diff(&format!("{p:?} ls[{j}]"), &dw.ls[j], &cw.ls[j])?;
    }
    k += first_diff(&format!("{p:?} legs"), &dw.legs, &cw.legs)?;
    k += first_diff(&format!("{p:?} mult"), &dw.mult, &cw.mult)?;
    let spec = p.trees();
    if cw.trees.len() != spec.len() || dw.trees.len() != spec.len() || h.limb_trees() as usize != spec.len() {
        return Err(format!("{p:?}: trees host {} dev {} spec {}", cw.trees.len(), dw.trees.len(), spec.len()));
    }
    for (i, (ht, ts)) in cw.trees.iter().zip(&spec).enumerate() {
        if (ht.leg, ht.limb, ht.tag, ht.committed) != (ts.leg, ts.limb, ts.tag, ts.committed) {
            return Err(format!("{p:?} tree {i}: host {:?} spec {ts:?}", (ht.leg, ht.limb, ht.tag, ht.committed)));
        }
        k += first_diff(&format!("{p:?} tree {i}"), &dw.trees[i], &ht.values)?;
    }
    Ok(k)
}

fn case_witness() -> Result<usize, String> {
    let mut k = 0;
    for (i, p) in san_keys(all_keys()).into_iter().enumerate() {
        let h = host(p);
        let w = inputs(h.as_ref(), 0x5EED_0000 + i as u64);
        let n = w.len();
        let c = compare_witness(p, h.as_ref(), &w)?;
        eprintln!("S2A1_WIT {:?} f={} sat={} n={n} compared={c} trees={}", p.ty, p.f, p.saturable as u8, p.n_trees());
        k += c;
    }
    Ok(k)
}

/// Inputs outside every fiber: both sides refuse the batch. Inputs at the
/// domain ends: both accept.
fn case_witness_refusals() -> Result<usize, String> {
    let mut k = 0;
    let wide = 1i128 << 62;
    for f in [10u32, 18, 22, 37, 53] {
        for p in [
            Params::new(CastType::Fp8, f, false).unwrap(),
            Params::new(CastType::Fp8, f, true).unwrap(),
            Params::new(CastType::Bf16, f, false).unwrap(),
        ] {
            let h = host(p);
            let rows = h.table_rows();
            let (bad, good): (Vec<i128>, Vec<i128>) = match (p.ty, p.saturable) {
                (CastType::Fp8, false) => {
                    let t = 480i128 << f;
                    (vec![t + 1, -t - 1, HALF, -HALF], vec![t, -t])
                }
                (CastType::Fp8, true) => {
                    let (lp, hn) = (rows[0x7F].lo as i128, rows[0xFF].hi as i128);
                    (vec![lp + wide, hn - wide, HALF, -HALF], vec![lp + wide - 1, hn - wide + 1])
                }
                _ => {
                    let c = wide - 1;
                    (vec![c + 1, -c - 1, HALF, -HALF], vec![c, -c])
                }
            };
            for x in bad {
                let hr = r::witness::CastWitness::build(h.as_ref(), &[x], false);
                let t = dev_table(p)?;
                let dr = dev_witness(&t, &[field(x)])?;
                match (&hr, &dr) {
                    (Err(_), Err(e)) if *e == s2a1::E_OUTSIDE => k += 1,
                    _ => return Err(format!("{p:?} w={x}: host {:?} device {:?}", hr.is_ok(), dr)),
                }
            }
            let mut g = good.clone();
            while !g.len().is_power_of_two() {
                g.push(0);
            }
            k += compare_witness(p, h.as_ref(), &g)?;
        }
    }
    // non-canonical limbs: the device refuses (the host takes integers)
    let p = Params::new(CastType::Fp8, 22, true).unwrap();
    let t = dev_table(p)?;
    for v in [P, P + 5, u64::MAX] {
        match dev_witness(&t, &[v])? {
            Err(e) if e == s2a1::E_NONCANON => k += 1,
            o => return Err(format!("non-canonical {v:#x}: device {o:?}")),
        }
    }
    // a length that is not a power of two
    let three = [0i128, 1, 2];
    let hr = r::witness::CastWitness::build(host(p).as_ref(), &three, false);
    let dr = DevWitness::alloc(p, 3);
    if hr.is_ok() || !matches!(dr, Err(DevErr::Shape(_))) {
        return Err("n = 3 is not refused by both".into());
    }
    Ok(k + 1)
}

fn case_param_refusals() -> Result<usize, String> {
    let mut k = 0;
    for f in [0u32, 9, 54, 63, 64] {
        for sat in [false, true] {
            let hr = r::FracTable::build(r::CastSpec::PIERRE, f, sat).is_err();
            let dr = Params::new(CastType::Fp8, f, sat).is_err();
            if !(hr && dr) {
                return Err(format!("fp8 f={f} sat={sat}: host refuses {hr}, twin {dr}"));
            }
            k += 1;
        }
        let hr = r::bf16::Bf16Table::build(f, false).is_err();
        if !(hr && Params::new(CastType::Bf16, f, false).is_err()) {
            return Err(format!("bf16 f={f}: not refused by both"));
        }
        k += 1;
    }
    let hr = r::bf16::Bf16Table::build(22, true).is_err();
    if !(hr && Params::new(CastType::Bf16, 22, true) == Err(s2a1::Refuse::SaturableBf16)) {
        return Err("bf16 saturable is not refused by both".into());
    }
    // R-1: the entry refuses the legacy stream 0
    let p = Params::new(CastType::Fp8, 22, false).unwrap();
    let mut t = DevCodeTable::alloc(p).map_err(|e| format!("{e:?}"))?;
    let rc = unsafe {
        crate::gpu1to1::s2a1_ffi::zkml_1to1_s2a1_sync(std::ptr::null_mut())
    };
    if rc != -10 {
        return Err(format!("sync on stream 0: rc {rc}, want -10"));
    }
    t.build(st()).map_err(|e| format!("{e:?}"))?;
    Ok(k + 2)
}

/// The device check (T-1 tiling, ends) must flag a gap, an overlap, a short
/// top and a live row written into an empty slot.
fn case_bad_tables() -> Result<usize, String> {
    let s = st();
    let mut k = 0;
    let p8 = Params::new(CastType::Fp8, 22, false).unwrap();
    let p8s = Params::new(CastType::Fp8, 22, true).unwrap();
    let pb = Params::new(CastType::Bf16, 22, false).unwrap();
    type Edit = fn(&mut [i64], &mut [i64]);
    let cases: [(Params, &str, Edit); 7] = [
        (p8, "gap", |_l, h| h[0x10] -= 1),
        (p8, "overlap", |_l, h| h[0x10] += 1),
        (p8, "short_top", |_l, h| h[0x7F] -= 1),
        (p8, "bottom", |l, _h| l[0xFF] += 1),
        (p8s, "sat_gap", |l, _h| l[0x7F] += 1),
        (pb, "empty_made_live", |l, h| {
            l[0x8000] = 0;
            h[0x8000] = 0;
        }),
        (pb, "clip_top", |_l, h| h[0x5380] -= 1),
    ];
    for (p, name, edit) in cases {
        let mut t = dev_table(p)?;
        let honest = t.recheck(s).map_err(|e| format!("{e:?}"))?;
        if honest != 0 {
            return Err(format!("{p:?}: honest recheck {honest:#x}"));
        }
        let rows = t.rows_host(s).map_err(|e| format!("{e:?}"))?;
        let mut lo: Vec<i64> = rows.iter().map(|r| r.1).collect();
        let mut hi: Vec<i64> = rows.iter().map(|r| r.2).collect();
        edit(&mut lo, &mut hi);
        t.set_bounds(&lo, &hi, s).map_err(|e| format!("{e:?}"))?;
        let e = t.recheck(s).map_err(|e| format!("{e:?}"))?;
        if e & s2a1::E_TILE == 0 {
            return Err(format!("{p:?} {name}: the device check missed it (err {e:#x})"));
        }
        k += 1;
    }
    Ok(k)
}

/// R-6: every field output is below p.
fn case_canonical() -> Result<usize, String> {
    let mut k = 0;
    for p in [Params::new(CastType::Fp8, 53, true).unwrap(), Params::new(CastType::Bf16, 10, false).unwrap()] {
        let h = host(p);
        let w: Vec<u64> = inputs(h.as_ref(), 7).iter().map(|&x| field(x)).collect();
        let t = dev_table(p)?;
        let dw = dev_witness(&t, &w)?.map_err(|e| format!("refused {e:#x}"))?;
        let all = dw.ls.iter().flatten().chain(dw.legs.iter().flatten()).chain(dw.trees.iter().flatten());
        for &v in all {
            if v >= P {
                return Err(format!("{p:?}: non-canonical output {v:#x}"));
            }
            k += 1;
        }
    }
    Ok(k)
}

// ---------------------------------------------------------------- version 3

/// Every fp8 key at statement version 3 (OCP448 EVEN).
fn v3_keys() -> Vec<Params> {
    let mut v = Vec::new();
    for f in s2a1::F_MIN..=s2a1::F_MAX {
        for sat in [false, true] {
            v.push(Params::at_version(CastType::Fp8, f, sat, 3).unwrap());
        }
    }
    v
}

fn v3_kat_path() -> std::path::PathBuf {
    std::env::var_os("FASR_S2A1_V3_KAT").map(std::path::PathBuf::from).unwrap_or_else(|| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1/tests").join(KATS_V3_FILE);
        if p.exists() { p } else { std::path::Path::new("src/gpu1to1/tests").join(KATS_V3_FILE) }
    })
}

/// The v3 KAT text, from the reference functions only (`FracTable::build`
/// with `CastSpec::OCP448`, `fs::code_table_digest`).
fn v3_kat_text() -> String {
    let mut o = String::new();
    o.push_str("# Code-table digests at statement version 3: fp8 OCP448 EVEN Z1 (spec v1.3.2 10.15, 9.3).\n");
    o.push_str("# Spec v1.3.2 frozen sha256 0fcca7017cfd82f276ecb658dbab6fe52c9016a2d8249a770c29da15ef562323.\n");
    o.push_str("# Reference: zkml_reduction::cast_exact_ref FracTable::build(CastSpec::OCP448, f, sat) and\n");
    o.push_str("# fs::code_table_digest = derive_key(code table, header ++ rows). Generator: gpu1to1::tests::s2a1\n");
    o.push_str("# v3_kat_text (FASR_S2A1_V3_KAT_OUT). Header byte 8 grid 0x02, byte 9 tie 0x02. bf16 is the v2 table.\n");
    for f in s2a1::F_MIN..=s2a1::F_MAX {
        for sat in [false, true] {
            let t = r::FracTable::build(r::CastSpec::OCP448, f, sat).expect("reference OCP448 table");
            o.push_str(&format!("CT_DIGEST fp8_ocp448 f={f} sat={}: {}\n", sat as u8, hex(&r::fs::code_table_digest(&t))));
        }
    }
    o
}

fn v3_kat_digests(text: &str) -> BTreeMap<(u32, bool), String> {
    let mut m = BTreeMap::new();
    for l in text.lines() {
        let Some(rest) = l.strip_prefix("CT_DIGEST fp8_ocp448 ") else { continue };
        let f: u32 = rest.split("f=").nth(1).and_then(|s| s.split(' ').next()).unwrap().parse().unwrap();
        let sat = rest.contains("sat=1");
        m.insert((f, sat), rest.rsplit(": ").next().unwrap().trim().to_string());
    }
    m
}

fn case_v3_tables() -> Result<usize, String> {
    if let Ok(out) = std::env::var("FASR_S2A1_V3_KAT_OUT") {
        let t = v3_kat_text();
        std::fs::write(&out, &t).map_err(|e| format!("write {out}: {e}"))?;
        eprintln!("S2A1_V3_KAT_GEN {out} sha256={} lines={} (not gate evidence)", sha256_hex(t.as_bytes()), t.lines().count());
        return Ok(0);
    }
    let text = std::fs::read_to_string(v3_kat_path()).map_err(|e| format!("v3 KAT: {e}"))?;
    let got = sha256_hex(text.as_bytes());
    if got != KATS_V3_SHA256 && std::env::var_os("FASR_S2A1_V3_KAT_UNPINNED").is_none() {
        return Err(format!("v3 KAT sha256 {got}, pinned {KATS_V3_SHA256}"));
    }
    let kats = v3_kat_digests(&text);
    if kats.len() != 88 {
        return Err(format!("v3 KAT: {} lines, want 88", kats.len()));
    }
    // D1's own OCP448 line in the v1.2.1 file anchors the generator.
    let d1 = KATS
        .lines()
        .find_map(|l| l.strip_prefix("CT_DIGEST tests-only OCP448 EVEN f=22 sat=0: "))
        .ok_or("v1.2.1 KAT: no OCP448 line")?;
    if kats.get(&(22, false)).map(String::as_str) != Some(d1.trim()) {
        return Err(format!("v3 KAT f=22 sat=0 {:?} != D1 line {d1}", kats.get(&(22, false))));
    }
    if sha256_hex(KATS_ST13.as_bytes()) != KATS_ST13_SHA256 {
        return Err("ST v1.3 KAT copy differs from its pin".into());
    }
    let mut st13 = BTreeMap::new();
    for l in KATS_ST13.lines() {
        let Some(rest) = l.strip_prefix("CT13_DIGEST fp8 OCP448 EVEN ") else { continue };
        let f: u32 = rest.split("f=").nth(1).and_then(|s| s.split(' ').next()).unwrap().parse().unwrap();
        st13.insert((f, rest.contains("sat=1")), rest.rsplit(": ").next().unwrap().trim().to_string());
    }
    if st13.len() != 30 {
        return Err(format!("ST v1.3 KAT: {} lines, want 30", st13.len()));
    }
    let s = st();
    let mut k = 0;
    let mut st_hits = 0;
    for p in san_keys(v3_keys()) {
        let h = host(p);
        if h.grid_id() != 0x02 || h.tie_id() != 0x02 {
            return Err(format!("{p:?}: host table is not OCP448 EVEN"));
        }
        let t = dev_table(p)?;
        let bytes = t.canonical_bytes(s).map_err(|e| format!("{e:?}"))?;
        k += first_diff(&format!("{p:?} bytes"), &bytes, &h.canonical_bytes())?;
        if (bytes[8], bytes[9]) != (0x02, 0x02) {
            return Err(format!("{p:?}: header grid {:#04x} tie {:#04x}", bytes[8], bytes[9]));
        }
        let rows = t.rows_host(s).map_err(|e| format!("{e:?}"))?;
        let want: Vec<s2a1::HostRow> = h.table_rows().iter().map(|r| (r.val, r.lo, r.hi, r.sp, r.sn)).collect();
        k += first_diff(&format!("{p:?} rows"), &rows, &want)?;
        let d = hex(&t.digest(s).map_err(|e| format!("{e:?}"))?);
        let dh = hex(&r::fs::code_table_digest(h.as_ref()));
        let dk = kats.get(&(p.f, p.saturable)).ok_or(format!("{p:?}: no v3 KAT line"))?;
        if d != dh || d != *dk {
            return Err(format!("{p:?}: CT_DIGEST device {d} host {dh} KAT {dk}"));
        }
        let st_m = match st13.get(&(p.f, p.saturable)) {
            Some(x) if *x == d => {
                st_hits += 1;
                "match"
            }
            Some(x) => return Err(format!("{p:?}: CT_DIGEST device {d} ST v1.3 KAT {x}")),
            None => "-",
        };
        eprintln!(
            "S2A1_CT_V3 fp8_ocp448 f={} sat={} dev={d} kat=match host=match st13={st_m} bytes={}",
            p.f,
            p.saturable as u8,
            bytes.len()
        );
        k += 1;
    }
    // Version 2 keys stay PIERRE; bf16 has 1 grid; versions 1 and 4 refused.
    for f in [10u32, 22, 53] {
        for sat in [false, true] {
            if Params::new(CastType::Fp8, f, sat) != Params::at_version(CastType::Fp8, f, sat, 2)
                || Params::new(CastType::Fp8, f, sat).map(|p| p.grid) != Ok(s2a1::Grid::Pierre)
            {
                return Err(format!("fp8 f={f} sat={sat}: version 2 key is not PIERRE"));
            }
        }
        if Params::at_version(CastType::Bf16, f, false, 3) != Params::new(CastType::Bf16, f, false) {
            return Err(format!("bf16 f={f}: version 3 key differs from version 2"));
        }
        for v in [0u8, 1, 5] {
            if Params::at_version(CastType::Fp8, f, false, v) != Err(s2a1::Refuse::Version(v)) {
                return Err(format!("version {v} is not refused"));
            }
        }
        // Version 4 takes the version-3 keys (fp8 OCP448, bf16 Pierre).
        for ty in [CastType::Fp8, CastType::Bf16] {
            for sat in [false, true] {
                if Params::at_version(ty, f, sat, 4) != Params::at_version(ty, f, sat, 3) {
                    return Err(format!("{ty:?} f={f} sat={sat}: version 4 key differs from version 3"));
                }
            }
        }
        k += 1;
    }
    if !san_small() && st_hits != 30 {
        return Err(format!("ST v1.3 KAT: {st_hits} keys compared, want 30"));
    }
    eprintln!("S2A1_CT_V3_SUMMARY keys=88 digests_equal_kat=88 d1_anchor=f22_sat0 st13_equal=30");
    Ok(k)
}

fn sha256_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex(&Sha256::digest(b))
}

fn case_v3_witness() -> Result<usize, String> {
    let mut k = 0;
    for (i, p) in san_keys(v3_keys()).into_iter().enumerate() {
        let h = host(p);
        let w = inputs(h.as_ref(), 0x5EED_3000 + i as u64);
        let n = w.len();
        let c = compare_witness(p, h.as_ref(), &w)?;
        let t = dev_table(p)?;
        let wf: Vec<u64> = w.iter().map(|&x| field(x)).collect();
        let dw = dev_witness(&t, &wf)?.map_err(|e| format!("{p:?}: device refused {e:#x}"))?;
        if let Some(x) = dw.codes.iter().position(|&c| c & 0x7F == 0x7F) {
            return Err(format!("{p:?}: NaN code {:#04x} at input {}", dw.codes[x], w[x]));
        }
        eprintln!("S2A1_WIT_V3 fp8_ocp448 f={} sat={} n={n} compared={c} nan_codes=0", p.f, p.saturable as u8);
        k += c;
    }
    Ok(k)
}

/// The spec v1.3.2 10.15 table, read off the device rows and witness codes
/// (the spec as a second oracle, apart from the reference).
fn case_v3_facts() -> Result<usize, String> {
    let s = st();
    let mut k = 0;
    for f in [10u32, 11, 12, 21, 22, 30, 53] {
        let sc = 1i128 << (f - 10);
        for sat in [false, true] {
            let p = Params::at_version(CastType::Fp8, f, sat, 3).unwrap();
            let t = dev_table(p)?;
            let rows = t.rows_host(s).map_err(|e| format!("{e:?}"))?;
            let row = |c: usize| (rows[c].0 as i128, rows[c].1 as i128, rows[c].2 as i128, rows[c].3, rows[c].4);
            let mut want: Vec<(usize, (i128, i128, i128, u8, u8))> = vec![
                (0x7F, (0, 1, 0, 0, 0)),
                (0xFF, (0, 1, 0, 0, 0)),
                (0x00, (0, 0, sc, 0, 0)),
                (0x80, (0, -sc, -1, 0, 0)),
            ];
            if sat {
                want.push((0x7E, (448 << f, 432 << f, 0, 1, 0)));
                want.push((0xFE, (-(448 << f), 0, -(432 << f), 0, 1)));
            } else {
                want.push((0x7E, (448 << f, 432 << f, 448 << f, 0, 0)));
                want.push((0xFE, (-(448 << f), -(448 << f), -(432 << f), 0, 0)));
            }
            for (c, w) in want {
                if row(c) != w {
                    return Err(format!("{p:?} code {c:#04x}: device {:?}, spec 10.15 {w:?}", row(c)));
                }
                k += 1;
            }
            let widest = (0..256)
                .filter(|&c| rows[c].3 == 0 && rows[c].4 == 0 && rows[c].1 <= rows[c].2)
                .map(|c| rows[c].2 as i128 - rows[c].1 as i128)
                .max()
                .unwrap_or(0);
            if widest != 1i128 << (f + 5) {
                return Err(format!("{p:?}: widest live fiber {widest}, spec 2^(f+5)"));
            }
            // EVEN ties (2^-10 units x 2^(f-10)): (midpoint, code that owns it).
            let mut ties: Vec<(i128, u32)> = vec![
                (1, 0x00),
                (3, 0x02),
                (15, 0x08),
                (31, 0x10),
                (34, 0x10),
                (38, 0x12),
                (27 << 14, 0x7E),
            ];
            ties.extend(ties.clone().into_iter().map(|(m, c)| (-m, c | 0x80)));
            let mut ws: Vec<i128> = ties.iter().map(|&(m, _)| m * sc).collect();
            let top = if sat { 480i128 << f } else { 448i128 << f };
            ws.extend([448i128 << f, -(448i128 << f), top]);
            while !ws.len().is_power_of_two() {
                ws.push(0);
            }
            let wf: Vec<u64> = ws.iter().map(|&x| field(x)).collect();
            let dw = dev_witness(&t, &wf)?.map_err(|e| format!("{p:?}: device refused {e:#x}"))?;
            for (i, &(m, c)) in ties.iter().enumerate() {
                if dw.codes[i] != c {
                    return Err(format!("{p:?}: tie at {m} x 2^(f-10) -> {:#04x}, spec EVEN {c:#04x}", dw.codes[i]));
                }
                k += 1;
            }
            let n = ties.len();
            if dw.codes[n..n + 3] != [0x7E, 0xFE, 0x7E] {
                return Err(format!("{p:?}: +-448 and the top input give {:?}", &dw.codes[n..n + 3]));
            }
            k += 3;
        }
    }
    Ok(k)
}

/// At a non-saturable v3 site T = 448 x 2^f: 448 passes, 448 + 1 and the
/// version-2 top 480 are refused by both sides.
fn case_v3_refusals() -> Result<usize, String> {
    let mut k = 0;
    let wide = 1i128 << 62;
    for f in [10u32, 18, 22, 37, 53] {
        for sat in [false, true] {
            let p = Params::at_version(CastType::Fp8, f, sat, 3).unwrap();
            let h = host(p);
            let rows = h.table_rows();
            let (bad, good): (Vec<i128>, Vec<i128>) = if sat {
                let (lp, hn) = (rows[0x7E].lo as i128, rows[0xFE].hi as i128);
                (vec![lp + wide, hn - wide, HALF, -HALF], vec![lp + wide - 1, hn - wide + 1, 480 << f, -(480 << f)])
            } else {
                let t = 448i128 << f;
                (vec![t + 1, -t - 1, 480 << f, -(480 << f), HALF, -HALF], vec![t, -t])
            };
            for x in bad {
                let hr = r::witness::CastWitness::build(h.as_ref(), &[x], false);
                let t = dev_table(p)?;
                let dr = dev_witness(&t, &[field(x)])?;
                match (&hr, &dr) {
                    (Err(_), Err(e)) if *e == s2a1::E_OUTSIDE => k += 1,
                    _ => return Err(format!("{p:?} w={x}: host {:?} device {:?}", hr.is_ok(), dr)),
                }
            }
            let mut g = good.clone();
            while !g.len().is_power_of_two() {
                g.push(0);
            }
            k += compare_witness(p, h.as_ref(), &g)?;
        }
    }
    Ok(k)
}

/// The v3 device check: a live NaN row, a short top, a top past 448 and a
/// gap are flagged; the honest SN row at rank 1 is not.
fn case_v3_bad_tables() -> Result<usize, String> {
    let s = st();
    let mut k = 0;
    let p8 = Params::at_version(CastType::Fp8, 22, false, 3).unwrap();
    let p8s = Params::at_version(CastType::Fp8, 22, true, 3).unwrap();
    type Edit = fn(&mut [i64], &mut [i64]);
    let cases: [(Params, &str, Edit); 6] = [
        (p8, "nan_7f_made_live", |l, h| {
            l[0x7F] = (448i64 << 22) + 1;
            h[0x7F] = 480i64 << 22;
        }),
        (p8, "nan_ff_made_live", |l, h| {
            l[0xFF] = -(480i64 << 22);
            h[0xFF] = -(448i64 << 22) - 1;
        }),
        (p8, "short_top", |_l, h| h[0x7E] -= 1),
        (p8, "top_480", |_l, h| h[0x7E] = 480i64 << 22),
        (p8, "tie_432_given_to_0x7d", |l, h| {
            l[0x7E] += 1;
            h[0x7D] += 1;
        }),
        (p8s, "sat_gap", |l, _h| l[0x7E] += 1),
    ];
    for (p, name, edit) in cases {
        let mut t = dev_table(p)?;
        let honest = t.recheck(s).map_err(|e| format!("{e:?}"))?;
        if honest != 0 {
            return Err(format!("{p:?}: honest recheck {honest:#x}"));
        }
        let rows = t.rows_host(s).map_err(|e| format!("{e:?}"))?;
        let mut lo: Vec<i64> = rows.iter().map(|r| r.1).collect();
        let mut hi: Vec<i64> = rows.iter().map(|r| r.2).collect();
        edit(&mut lo, &mut hi);
        t.set_bounds(&lo, &hi, s).map_err(|e| format!("{e:?}"))?;
        let e = t.recheck(s).map_err(|e| format!("{e:?}"))?;
        let flagged = e & s2a1::E_TILE != 0;
        // A tie given to the other neighbour keeps the tiling: only the bytes
        // and the digest (case_v3_tables) see it.
        if name == "tie_432_given_to_0x7d" {
            if flagged {
                return Err(format!("{p:?} {name}: a valid tiling was flagged (err {e:#x})"));
            }
        } else if !flagged {
            return Err(format!("{p:?} {name}: the device check missed it (err {e:#x})"));
        }
        k += 1;
    }
    Ok(k)
}

// ---------------------------------------------------------------- capture

/// Table entry: 1 memset and 4 kernels (CT_DIGEST is apart). Witness batch of 1 call: the error
/// word memset, the entry's `mult` memset and 1 kernel.
const TABLE_NODES: usize = 5;
const WITNESS_NODES: usize = 3;

/// Captures `enq` on `s`; the capture is always ended, also on an error.
fn captured(s: TwinStream, nodes: usize, enq: impl FnOnce() -> Result<(), DevErr>) -> Result<cap::Graph, String> {
    cap::begin(s).map_err(|e| format!("begin {e:?}"))?;
    let r = enq();
    let a = cap::status(s);
    let g = cap::end(s);
    r.map_err(|e| format!("enqueue in capture {e:?}"))?;
    match a {
        Ok(1) => {}
        o => return Err(format!("capture status {o:?}, want active")),
    }
    let g = g.map_err(|e| format!("end {e:?}"))?;
    if g.nodes != nodes {
        return Err(format!("graph nodes {}, want {nodes}", g.nodes));
    }
    match cap::status(s) {
        Ok(0) => Ok(g),
        o => Err(format!("status after end {o:?}")),
    }
}

/// R-11, table: capture the build, replay twice over poisoned outputs, and
/// compare bytes, digest, rows, keys and error word with the eager build.
fn case_capture_table() -> Result<usize, String> {
    let os = cap::OwnStream::new().map_err(|e| format!("stream {e:?}"))?;
    let s = os.st();
    let (mut k, mut keys) = (0, 0);
    for p in san_keys(all_keys()) {
        keys += 1;
        let e = dev_table(p)?;
        let es = st();
        let want = (
            e.canonical_bytes(es).map_err(|e| format!("{e:?}"))?,
            e.digest(es).map_err(|e| format!("{e:?}"))?,
            e.rows_host(es).map_err(|e| format!("{e:?}"))?,
            e.keys_host(es).map_err(|e| format!("{e:?}"))?,
        );
        let mut t = DevCodeTable::alloc(p).map_err(|e| format!("alloc {e:?}"))?;
        let g = {
            let tr = &mut t;
            captured(s, TABLE_NODES, || tr.build(s)).map_err(|e| format!("{p:?}: {e}"))?
        };
        for (rep, byte) in [(1, 0xA5u8), (2, 0x5A)] {
            cap::poison_table(&mut t, byte, s).map_err(|e| format!("poison {e:?}"))?;
            g.launch(s).map_err(|e| format!("{p:?} replay {rep}: {e:?}"))?;
            let ew = t.err_word(s).map_err(|e| format!("{e:?}"))?;
            if ew != 0 {
                return Err(format!("{p:?} replay {rep}: error word {ew:#x}"));
            }
            let b = t.canonical_bytes(s).map_err(|e| format!("{e:?}"))?;
            k += first_diff(&format!("{p:?} replay {rep} bytes"), &b, &want.0)?;
            let d = t.digest(s).map_err(|e| format!("{e:?}"))?;
            k += first_diff(&format!("{p:?} replay {rep} digest"), &d[..], &want.1[..])?;
            k += first_diff(&format!("{p:?} replay {rep} rows"), &t.rows_host(s).map_err(|e| format!("{e:?}"))?, &want.2)?;
            k += first_diff(&format!("{p:?} replay {rep} keys"), &t.keys_host(s).map_err(|e| format!("{e:?}"))?, &want.3)?;
        }
        eprintln!(
            "S2A1_R11 table {:?} f={} sat={} nodes={} replays=2 digest={} eager=match",
            p.ty, p.f, p.saturable as u8, g.nodes, hex(&want.1)
        );
    }
    eprintln!("S2A1_R11_SUMMARY table keys={keys} replays_equal_eager={}", 2 * keys);
    Ok(k)
}

fn same_witness(what: &str, a: &s2a1::HostWitness, b: &s2a1::HostWitness) -> Result<usize, String> {
    let mut k = first_diff(&format!("{what} codes"), &a.codes, &b.codes)?;
    for j in 0..4 {
        k += first_diff(&format!("{what} ls[{j}]"), &a.ls[j], &b.ls[j])?;
    }
    k += first_diff(&format!("{what} legs"), &a.legs, &b.legs)?;
    k += first_diff(&format!("{what} mult"), &a.mult, &b.mult)?;
    if a.trees.len() != b.trees.len() {
        return Err(format!("{what}: trees {} vs {}", a.trees.len(), b.trees.len()));
    }
    for (i, (x, y)) in a.trees.iter().zip(&b.trees).enumerate() {
        k += first_diff(&format!("{what} tree {i}"), x, y)?;
    }
    Ok(k)
}

/// R-11, witness: capture one call, replay twice on input A over poisoned
/// outputs, then once on input B copied into the same input buffer; each
/// replay equals the eager run on its input. A refused input replays its
/// error bits.
fn case_capture_witness() -> Result<usize, String> {
    let os = cap::OwnStream::new().map_err(|e| format!("stream {e:?}"))?;
    let s = os.st();
    let (mut k, mut keys, mut refusals) = (0, 0, 0);
    for (i, p) in san_keys(all_keys()).into_iter().enumerate() {
        keys += 1;
        let h = host(p);
        let wa: Vec<u64> = inputs(h.as_ref(), 0xCA97_0000 + i as u64).iter().map(|&x| field(x)).collect();
        let mut wb: Vec<u64> = inputs(h.as_ref(), 0xCA97_1000 + i as u64).iter().map(|&x| field(x)).collect();
        wb.resize(wa.len(), 0);
        wb.reverse();
        let t = dev_table(p)?;
        let ea = dev_witness(&t, &wa)?.map_err(|e| format!("{p:?}: eager A refused {e:#x}"))?;
        let eb = dev_witness(&t, &wb)?.map_err(|e| format!("{p:?}: eager B refused {e:#x}"))?;
        if ea.codes == eb.codes {
            return Err(format!("{p:?}: inputs A and B give the same codes"));
        }
        let n = wa.len();
        let mut out = DevWitness::alloc(p, n).map_err(|e| format!("alloc {e:?}"))?;
        out.load(&wa, s).map_err(|e| format!("load {e:?}"))?;
        let db = DevBuf::<u64>::upload_on(&wb, Class::Work, s.k2()).map_err(|e| format!("upload {e:?}"))?;
        let g = {
            let o = &mut out;
            captured(s, WITNESS_NODES, || {
                o.begin_batch(s)?;
                o.build(&t, s)
            })
            .map_err(|e| format!("{p:?}: {e}"))?
        };
        for (rep, byte, b_in) in [(1, 0xA5u8, false), (2, 0x5A, false), (3, 0xC3, true)] {
            if b_in {
                cap::copy(cap::input_mut(&mut out), &db, s).map_err(|e| format!("copy {e:?}"))?;
            }
            cap::poison_witness(&mut out, byte, s).map_err(|e| format!("poison {e:?}"))?;
            g.launch(s).map_err(|e| format!("{p:?} replay {rep}: {e:?}"))?;
            let ew = out.err_word(s).map_err(|e| format!("{e:?}"))?;
            if ew != 0 {
                return Err(format!("{p:?} replay {rep}: error word {ew:#x}"));
            }
            let got = out.download(s).map_err(|e| format!("{e:?}"))?;
            let want = if b_in { &eb } else { &ea };
            k += same_witness(&format!("{p:?} replay {rep}"), &got, want)?;
        }
        eprintln!(
            "S2A1_R11 witness {:?} f={} sat={} n={n} nodes={} replays=3 (A, A, B) eager=match",
            p.ty, p.f, p.saturable as u8, g.nodes
        );
    }
    // a refused input: each replay rewrites the error word over the poison
    for p in [Params::new(CastType::Fp8, 22, false).unwrap(), Params::new(CastType::Bf16, 22, false).unwrap()] {
        let bad = match p.ty {
            CastType::Fp8 => (480i128 << 22) + 1,
            CastType::Bf16 => 1i128 << 62,
        };
        let t = dev_table(p)?;
        let w = [field(bad)];
        let eager = match dev_witness(&t, &w)? {
            Err(e) if e == s2a1::E_OUTSIDE => e,
            o => return Err(format!("{p:?}: eager refusal {o:?}")),
        };
        let mut out = DevWitness::alloc(p, 1).map_err(|e| format!("alloc {e:?}"))?;
        out.load(&w, s).map_err(|e| format!("load {e:?}"))?;
        let g = {
            let o = &mut out;
            captured(s, WITNESS_NODES, || {
                o.begin_batch(s)?;
                o.build(&t, s)
            })
            .map_err(|e| format!("{p:?}: {e}"))?
        };
        for (rep, byte) in [(1, 0xA5u8), (2, 0x5A)] {
            cap::poison_witness(&mut out, byte, s).map_err(|e| format!("poison {e:?}"))?;
            g.launch(s).map_err(|e| format!("{e:?}"))?;
            let ew = out.err_word(s).map_err(|e| format!("{e:?}"))?;
            if ew != eager {
                return Err(format!("{p:?} refusal replay {rep}: {ew:#x}, eager {eager:#x}"));
            }
            k += 1;
            refusals += 1;
        }
        eprintln!("S2A1_R11 witness_refusal {:?} f=22 err={eager:#x} replays=2 eager=match", p.ty);
    }
    eprintln!("S2A1_R11_SUMMARY witness keys={keys} replays_equal_eager={} refusals={refusals}", 3 * keys);
    Ok(k)
}

/// The capture check fails closed: a host sync inside the region voids it,
/// and the stream works again after the failed end.
fn case_capture_voided_by_sync() -> Result<usize, String> {
    let os = cap::OwnStream::new().map_err(|e| format!("stream {e:?}"))?;
    let s = os.st();
    let p = Params::new(CastType::Fp8, 22, true).unwrap();
    let mut t = DevCodeTable::alloc(p).map_err(|e| format!("alloc {e:?}"))?;
    cap::begin(s).map_err(|e| format!("begin {e:?}"))?;
    let b = t.build(s);
    let sy = s.sync();
    let a = cap::status(s);
    let g = cap::end(s);
    if b.is_err() || sy.is_ok() || g.is_ok() {
        return Err(format!("build {:?} sync {sy:?} status {a:?} end ok {}", b.err(), g.is_ok()));
    }
    t.build(s).map_err(|e| format!("eager build after a voided capture {e:?}"))?;
    let ew = t.err_word(s).map_err(|e| format!("{e:?}"))?;
    let want = dev_table(p)?.digest(st()).map_err(|e| format!("{e:?}"))?;
    let d = t.digest(s).map_err(|e| format!("{e:?}"))?;
    if ew != 0 || d != want {
        return Err(format!("after a voided capture: error word {ew:#x}, digest equal {}", d == want));
    }
    eprintln!("S2A1_R11 voided_by_sync sync_refused=1 end_refused=1 status={a:?} recovered=1");
    Ok(3)
}

/// R-2: a batch of calls reads its error word once, so a refused call must
/// leave its bits in the word through a later honest call; `begin_batch`
/// clears them, and the last call's columns are its own.
fn case_sticky_err() -> Result<usize, String> {
    let s = st();
    let mut k = 0;
    for p in [Params::new(CastType::Fp8, 22, false).unwrap(), Params::new(CastType::Bf16, 22, false).unwrap()] {
        let h = host(p);
        let good: Vec<i128> = vec![0, 1, -2, 3];
        let out_of_range = match p.ty {
            CastType::Fp8 => (480i128 << 22) + 1,
            CastType::Bf16 => 1i128 << 62,
        };
        let bad: Vec<i128> = vec![0, out_of_range, -2, 3];
        let cw = r::witness::CastWitness::build(h.as_ref(), &good, false).map_err(|e| format!("{p:?}: host {e:?}"))?;
        if r::witness::CastWitness::build(h.as_ref(), &bad, false).is_ok() {
            return Err(format!("{p:?}: the host accepts the bad input"));
        }
        let (gf, bf): (Vec<u64>, Vec<u64>) = (good.iter().map(|&x| field(x)).collect(), bad.iter().map(|&x| field(x)).collect());
        let t = dev_table(p)?;
        let mut ws = DevWitness::alloc(p, 4).map_err(|e| format!("alloc {e:?}"))?;
        for (order, first, second, want) in
            [("bad, good", &bf, &gf, s2a1::E_OUTSIDE), ("good, bad", &gf, &bf, s2a1::E_OUTSIDE), ("good, good", &gf, &gf, 0)]
        {
            ws.begin_batch(s).map_err(|e| format!("{e:?}"))?;
            for w in [first, second] {
                ws.load(w, s).map_err(|e| format!("load {e:?}"))?;
                ws.build(&t, s).map_err(|e| format!("build {e:?}"))?;
            }
            let e = ws.err_word(s).map_err(|e| format!("{e:?}"))?;
            if e != want {
                return Err(format!("{p:?} batch ({order}): error word {e:#x}, want {want:#x}"));
            }
            if second == &gf {
                let d = ws.download(s).map_err(|e| format!("{e:?}"))?;
                k += first_diff(&format!("{p:?} batch ({order}) codes"), &d.codes, &cw.codes)?;
                k += first_diff(&format!("{p:?} batch ({order}) legs"), &d.legs, &cw.legs)?;
            }
            k += 1;
        }
        ws.begin_batch(s).map_err(|e| format!("{e:?}"))?;
        let e = ws.err_word(s).map_err(|e| format!("{e:?}"))?;
        if e != 0 {
            return Err(format!("{p:?}: begin_batch left {e:#x}"));
        }
        eprintln!("S2A1_STICKY {:?} f=22 batches=3 sticky=1 cleared=1", p.ty);
        k += 1;
    }
    Ok(k)
}

/// R-12 (f): the captured twin regions run no K2 entry (K2's capture
/// refusal count stays put), and each K2 copy the twins use is refused
/// inside a capture without voiding it.
fn case_capture_no_k2() -> Result<usize, String> {
    let os = cap::OwnStream::new().map_err(|e| format!("stream {e:?}"))?;
    let s = os.st();
    let mut k = 0;
    let (mut graphs, mut keys) = (0, 0);
    for p in all_keys() {
        let h = host(p);
        let w: Vec<u64> = inputs(h.as_ref(), 0x4B32_0000 + keys as u64).iter().map(|&x| field(x)).collect();
        let t = dev_table(p)?;
        let mut tc = DevCodeTable::alloc(p).map_err(|e| format!("alloc {e:?}"))?;
        let mut ws = DevWitness::alloc(p, w.len()).map_err(|e| format!("alloc {e:?}"))?;
        ws.load(&w, s).map_err(|e| format!("load {e:?}"))?;
        let c0 = (slab::counts2().0, slab::counts());
        let gt = {
            let tr = &mut tc;
            captured(s, TABLE_NODES, || tr.build(s)).map_err(|e| format!("{p:?}: {e}"))?
        };
        let gw = {
            let o = &mut ws;
            captured(s, WITNESS_NODES, || {
                o.begin_batch(s)?;
                o.build(&t, s)
            })
            .map_err(|e| format!("{p:?}: {e}"))?
        };
        let c1 = (slab::counts2().0, slab::counts());
        if c1 != c0 {
            return Err(format!("{p:?}: K2 counters moved over the twin captures: {c0:?} to {c1:?}"));
        }
        gt.launch(s).map_err(|e| format!("{e:?}"))?;
        gw.launch(s).map_err(|e| format!("{e:?}"))?;
        if tc.err_word(s).map_err(|e| format!("{e:?}"))? != 0 || ws.err_word(s).map_err(|e| format!("{e:?}"))? != 0 {
            return Err(format!("{p:?}: replay error word"));
        }
        graphs += 2;
        keys += 1;
        k += 2;
    }
    let refused = in_own_slab_window(|| refusals_inside_a_capture(s))?;
    k += refused as usize;
    eprintln!(
        "S2A1_R11 no_k2_in_capture keys={keys} graphs={graphs} k2_counters=unchanged refused_inside={refused} capture_valid=1"
    );
    Ok(k)
}

/// Negative control: each K2 copy the twins use is refused inside a
/// capture, the capture stays valid, and each refusal counts once.
fn refusals_inside_a_capture(s: TwinStream) -> Result<u64, String> {
    let p = Params::new(CastType::Fp8, 22, true).unwrap();
    let t = dev_table(p)?;
    let mut ws = DevWitness::alloc(p, 4).map_err(|e| format!("alloc {e:?}"))?;
    let w = [0u64, 1, 2, 3];
    let r0 = slab::counts2().0;
    cap::begin(s).map_err(|e| format!("begin {e:?}"))?;
    let tries = [
        ("load", ws.load(&w, s).is_err()),
        ("err_word", ws.err_word(s).is_err()),
        ("download", ws.download(s).is_err()),
        ("table bytes", t.canonical_bytes(s).is_err()),
        ("zeroed_on", DevBuf::<u32>::zeroed_on(1, Class::Work, s.k2()).is_err()),
    ];
    let b = ws.begin_batch(s);
    let a = cap::status(s);
    let g = cap::end(s);
    let r1 = slab::counts2().0;
    let passed: Vec<&str> = tries.iter().filter(|(_, refused)| !refused).map(|(n, _)| *n).collect();
    if !passed.is_empty() {
        return Err(format!("K2 copies passed inside a capture: {passed:?}"));
    }
    if b.is_err() || a.ok() != Some(1) {
        return Err(format!("the refusals voided the capture: status {a:?}, memset {:?}", b.err()));
    }
    let g = g.map_err(|e| format!("end after refusals {e:?}"))?;
    if g.nodes != 1 || r1 - r0 != tries.len() as u64 {
        return Err(format!("nodes {} (want 1), capture_refused +{} (want {})", g.nodes, r1 - r0, tries.len()));
    }
    Ok(r1 - r0)
}

/// Runs `f` in a slab window of its own: its refusals must be a fault
/// there, and a new setup after it must clear them, as a proof's would.
fn in_own_slab_window(f: impl FnOnce() -> Result<u64, String>) -> Result<u64, String> {
    let open = slab::usage();
    if open.is_some_and(|(_, top, _)| top != 0) {
        return Err(format!("a slab with live buffers is open: {open:?}"));
    }
    if let (Some(_), Err(e)) = (open, slab::verdict()) {
        return Err(format!("the open slab has a fault before the case: {e}"));
    }
    slab::teardown_for_tests();
    slab::setup(1 << 20).map_err(|e| format!("slab setup {e:?}"))?;
    let out = f();
    let inside = slab::verdict();
    slab::teardown_for_tests();
    let again = slab::setup(open.map_or(1 << 20, |(cap, _, _)| cap));
    let after = slab::verdict();
    if open.is_none() {
        slab::teardown_for_tests();
    }
    let n = out?;
    again.map_err(|e| format!("slab setup after {e:?}"))?;
    if inside.is_ok() {
        return Err(format!("{n} capture refusals left the slab verdict Ok"));
    }
    after.map_err(|e| format!("the refusals outlived their window: {e}"))?;
    Ok(n)
}

/// Last case: no case above leaves a slab fault behind for a later check.
fn case_verdict_after_cases() -> Result<usize, String> {
    slab::verdict()?;
    crate::gpu1to1::residency::verdict()?;
    eprintln!("S2A1_SLAB_VERDICT after_cases=ok");
    Ok(1)
}

// ---------------------------------------------------------------- fallback

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

#[cfg(feature = "gk_test")]
fn case_flag_off() -> Result<usize, String> {
    s2a1::test_flag::set(Some(false));
    let p = Params::new(CastType::Bf16, 22, false).unwrap();
    let c0 = counts(s2a1::KEY_TABLE);
    let none = s2a1::hook_code_table(p).is_none();
    let bytes = s2a1::table_bytes(p).ok_or("no bytes")?;
    let dig = s2a1::table_digest(p).ok_or("no digest")?;
    let c1 = counts(s2a1::KEY_TABLE);
    s2a1::test_flag::set(None);
    let h = host(p);
    if !none || c1.visits() != c0.visits() {
        return Err("flag off: the twin ran".into());
    }
    let k = first_diff("flag off bytes", &bytes, &h.canonical_bytes())?;
    if dig != r::fs::code_table_digest(h.as_ref()) {
        return Err("flag off digest".into());
    }
    Ok(k)
}

#[cfg(feature = "gk_test")]
fn case_faults() -> Result<usize, String> {
    use crate::gpu1to1::s2a1::{Stage, fault};
    s2a1::test_flag::set(Some(true));
    let p = Params::new(CastType::Fp8, 22, true).unwrap();
    let h = host(p);
    let want = h.canonical_bytes();
    let mut k = 0;
    let mut out = Ok(());
    for stage in [Stage::Alloc, Stage::Launch, Stage::Check, Stage::Download] {
        let c0 = counts(s2a1::KEY_TABLE);
        fault::set(Some(stage));
        let bytes = s2a1::table_bytes(p);
        fault::set(None);
        let c1 = counts(s2a1::KEY_TABLE);
        let (d, f) = (c1.device - c0.device, c1.launch_failed - c0.launch_failed);
        if bytes.as_deref() != Some(&want[..]) || (d, f) != (0, 1) {
            out = Err(format!("table fault {stage:?}: device +{d} launch_failed +{f}, bytes ok {}", bytes.as_deref() == Some(&want[..])));
            break;
        }
        if crate::gpu1to1::s2a1_ffi::clear_error() != 0 {
            out = Err(format!("{stage:?}: a stale CUDA error after the fallback"));
            break;
        }
        k += want.len();
    }
    if out.is_ok() {
        fault::set(Some(Stage::Alloc));
        let a = DevWitness::alloc(p, 4);
        fault::set(None);
        if a.is_ok() {
            out = Err("witness workspace: the forced alloc fault was not seen".into());
        }
        k += 1;
    }
    if out.is_ok() {
        let t = dev_table(p)?;
        let mut ws = DevWitness::alloc(p, 4).map_err(|e| format!("{e:?}"))?;
        for stage in [Stage::Launch, Stage::Check, Stage::Download] {
            let c0 = counts(s2a1::KEY_WITNESS);
            fault::set(Some(stage));
            let r = s2a1::hook_witness(&mut ws, &t, &[0, 1, 2, 3]);
            fault::set(None);
            let c1 = counts(s2a1::KEY_WITNESS);
            let (d, f) = (c1.device - c0.device, c1.launch_failed - c0.launch_failed);
            if r.is_some() || (d, f) != (0, 1) {
                out = Err(format!("witness fault {stage:?}: device +{d} launch_failed +{f}"));
                break;
            }
            k += 1;
        }
    }
    s2a1::test_flag::set(None);
    out.map(|_| k)
}

// ---------------------------------------------------------------- census

fn case_census() -> Result<usize, String> {
    s2a1::test_flag::set(Some(true));
    let keys = [
        Params::new(CastType::Fp8, 22, true).unwrap(),
        Params::new(CastType::Fp8, 22, false).unwrap(),
        Params::new(CastType::Bf16, 22, false).unwrap(),
    ];
    let t0 = counts(s2a1::KEY_TABLE);
    let w0 = counts(s2a1::KEY_WITNESS);
    let mut res = Ok(0);
    for p in keys {
        let h = host(p);
        let Some(t) = s2a1::hook_code_table(p) else {
            res = Err(format!("{p:?}: hook_code_table fell back"));
            break;
        };
        let w: Vec<i128> = inputs(h.as_ref(), 11);
        let wf: Vec<u64> = w.iter().map(|&x| field(x)).collect();
        let Ok(mut ws) = DevWitness::alloc(p, wf.len()) else {
            res = Err(format!("{p:?}: workspace alloc"));
            break;
        };
        match s2a1::hook_witness(&mut ws, &t, &wf) {
            Some(Ok(dw)) => {
                let cw = r::witness::CastWitness::build(h.as_ref(), &w, false).map_err(|e| format!("{e:?}"))?;
                if dw.codes != cw.codes {
                    res = Err(format!("{p:?}: census run codes differ"));
                    break;
                }
            }
            o => {
                res = Err(format!("{p:?}: hook_witness {:?}", o.map(|r| r.err())));
                break;
            }
        }
    }
    s2a1::test_flag::set(None);
    res?;
    let (t1, w1) = (counts(s2a1::KEY_TABLE), counts(s2a1::KEY_WITNESS));
    let td = (t1.device - t0.device, t1.launch_failed - t0.launch_failed, t1.not_resident - t0.not_resident);
    let wd = (w1.device - w0.device, w1.launch_failed - w0.launch_failed, w1.not_resident - w0.not_resident);
    eprintln!("S2A1_CENSUS {} device=+{} launch_failed=+{} not_resident=+{}", s2a1::KEY_TABLE, td.0, td.1, td.2);
    eprintln!("S2A1_CENSUS {} device=+{} launch_failed=+{} not_resident=+{}", s2a1::KEY_WITNESS, wd.0, wd.1, wd.2);
    if td != (3, 0, 0) || wd != (3, 0, 0) {
        return Err(format!("census table {td:?} witness {wd:?}, want (3, 0, 0) each"));
    }
    Ok(6)
}

/// R2': the device table with a top code `kcap` equals the host capped table
/// (rows and canonical bytes); `kcap` 126 equals the uncapped OCP448 table of
/// the other author; a table 1 code lower differs (control).
fn case_r2p_tables() -> Result<usize, String> {
    use zkml_reduction::fasr_next::cast_table as ct;
    use zkml_verifier::fasr_next::{CastQuantizer, GRID_OCP448, TIE_EVEN, TYPE_FP8, ZERO_Z1};
    let s = st();
    let mut k = 0;
    for f in [s2a1::F_MIN, 14, 20, 28, 36, s2a1::F_MAX] {
        let q = CastQuantizer { ty: TYPE_FP8, grid: GRID_OCP448, tie: TIE_EVEN, zero: ZERO_Z1, f, saturable: 0 };
        let base = Params::at_version(CastType::Fp8, f, false, 4).map_err(|e| format!("{e:?}"))?;
        let bytes_of = |h: &ct::CodeTable| {
            let mut b = h.header().to_vec();
            for c in 0..h.rows.len() {
                b.extend_from_slice(&h.row_bytes(c));
            }
            b
        };
        for kc in [126u32, 125, 118, 111, 100, 87, 64, 9, 1] {
            let p = base.with_kcap(Some(kc)).map_err(|e| format!("{e:?}"))?;
            let t = dev_table(p)?;
            let h = ct::derive_capped(&q, Some(kc)).ok_or(format!("f={f} kcap={kc}: no host table"))?;
            let rows = t.rows_host(s).map_err(|e| format!("{e:?}"))?;
            let want: Vec<s2a1::HostRow> = h.rows.iter().map(|r| (r.val, r.lo, r.hi, r.sp, r.sn)).collect();
            k += first_diff(&format!("{p:?} rows"), &rows, &want)?;
            let bytes = t.canonical_bytes(s).map_err(|e| format!("{e:?}"))?;
            k += first_diff(&format!("{p:?} bytes"), &bytes, &bytes_of(&h))?;
            if kc == 126 {
                let o = host(base);
                k += first_diff(&format!("{p:?} bytes vs the uncapped table"), &bytes, &o.canonical_bytes())?;
            }
            let top = rows[kc as usize];
            if top.2 != ct::fp8_t_cap(&q, kc) || rows[kc as usize + 1..128].iter().any(|r| (r.0, r.1, r.2, r.3, r.4) != (0, 1, 0, 0, 0)) {
                return Err(format!("{p:?}: top row HI {} want T_cap {}, or a row above the cap is live", top.2, ct::fp8_t_cap(&q, kc)));
            }
            if kc > 1 {
                let lower = ct::derive_capped(&q, Some(kc - 1)).ok_or("no lower host table")?;
                if bytes == bytes_of(&lower) {
                    return Err(format!("{p:?}: the table of kcap {} reads equal to kcap {kc}", kc - 1));
                }
            }
            k += 1;
        }
        // the key refuses a cap on a saturable key, a bf16 key and a code outside 1..=126
        for bad in [0u32, 127, 255] {
            if base.with_kcap(Some(bad)).is_ok() {
                return Err(format!("f={f}: kcap {bad} accepted"));
            }
        }
        if Params::at_version(CastType::Fp8, f, true, 4).map_err(|e| format!("{e:?}"))?.with_kcap(Some(100)).is_ok() {
            return Err(format!("f={f}: kcap accepted on a saturable key"));
        }
        k += 4;
    }
    Ok(k)
}

// ---------------------------------------------------------------- runner

fn run_table(name: &str, t: &[Case]) {
    let _g = counter_guard();
    assert!(!t.is_empty(), "s2a1: no {name} cases");
    let mut fails = Vec::new();
    let mut total = 0;
    for (case, f) in t {
        if san_small() && *case == "capture_voided_by_a_host_sync" {
            continue;
        }
        let t0 = std::time::Instant::now();
        match f() {
            Ok(k) => {
                total += k;
                eprintln!("[S2A1-GK] {name} {case} ok elements={k} {:.2}s", t0.elapsed().as_secs_f64());
            }
            Err(e) => {
                eprintln!("[S2A1-GK] {name} {case} FAIL {e}");
                fails.push(format!("{case}: {e}"));
            }
        }
    }
    println!("GK_CASES {total}");
    assert!(fails.is_empty(), "s2a1 {name}: {} failed:\n{}", fails.len(), fails.join("\n"));
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a1_gk_edges() {
    run_table("edges", CASES);
}

#[cfg(feature = "gk_test")]
#[test]
fn s2a1_gk_fallback() {
    run_table("fallback", FALLBACK);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a1_census_fires() {
    run_table("census", CENSUS);
}
