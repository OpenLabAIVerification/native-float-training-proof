#![cfg(test)]
//! Form-H requant twin device tests; oracle `cast_exact_ref`; 3 pinned tests.

use crate::gpu1to1::k2::{Class, DevBuf, slab};
use crate::gpu1to1::s2a2::{self, DevReq, HostCols, N_COLS, P, Params, Refuse, SPLIT, Shape, TwinStream, capture as cap};
use zkml_reduction::cast_exact_ref::{self as r, ReqParams};

type Case = (&'static str, fn() -> Result<usize, String>);

const CASES: &[Case] = &[
    ("v1_random", case_v1_random),
    ("v1_edges_near_half_d", case_v1_edges),
    ("q_zero_sigma_rule", case_q_zero),
    ("input_refusals", case_refusals),
    ("param_refusals", case_params),
    ("capture_replays_equal_eager", case_capture),
    ("capture_voided_by_a_host_sync", case_capture_voided),
    ("capture_makes_no_k2_call", case_capture_no_k2),
    ("flag_off_is_host", case_flag_off),
];

const SWEEP: &[Case] = &[("every_d_dmb25", case_every_d_dmb25), ("v1_d_ends", case_v1_d_ends)];

const CENSUS: &[Case] = &[("census", case_census)];

const HALF: u64 = (P - 1) / 2;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
    fn below(&mut self, k: u64) -> u64 {
        ((self.next() as u128 * k as u128) >> 64) as u64
    }
}

fn field(x: i128) -> u64 {
    x.rem_euclid(P as i128) as u64
}

fn centred(z: u64) -> i128 {
    if z > HALF { z as i128 - P as i128 } else { z as i128 }
}

fn rp(p: Params) -> ReqParams {
    ReqParams { dmb: p.dmb, qb: p.qb }
}

/// Expected 8 words of one element from the reference, or the refusal bit.
fn oracle_one(p: Params, z: u64, d: u64) -> Result<[u64; N_COLS], u32> {
    if z >= P {
        return Err(s2a2::E_NONCANON);
    }
    if d == 0 || d > 1u64 << p.dmb {
        return Err(s2a2::E_DENOM);
    }
    let zc = centred(z);
    let w = r::requant_witness(zc, d, rp(p)).ok_or(s2a2::E_QWIDE)?;
    let q = r::requant_ref(zc, d as i128);
    let m = w.m_lo + (w.m_hi << SPLIT);
    let (a, b) = r::req_legs(z, d, w.sigma, m);
    Ok([w.sigma, w.m_lo, w.m_hi, w.a_lo, w.b_lo, field(q), a >> SPLIT, b >> SPLIT])
}

/// Range and checker screen of one device element (R-6, form H).
fn screen_one(p: Params, z: u64, d: u64, got: &[u64; N_COLS]) -> Result<(), String> {
    let [sigma, m_lo, m_hi, a_lo, b_lo, q, a_hi, b_hi] = *got;
    let lim = [2, 1 << SPLIT, 1 << (p.qb - SPLIT), 1 << SPLIT, 1 << SPLIT, P, 1 << (p.dmb - SPLIT), 1 << (p.dmb - SPLIT)];
    if let Some(c) = (0..N_COLS).find(|&c| got[c] >= lim[c]) {
        return Err(format!("column {c} = {} not below {}", got[c], lim[c]));
    }
    if sigma != (z > HALF) as u64 {
        return Err(format!("sigma {sigma} breaks the honest rule"));
    }
    let w = r::ReqWitness { sigma, m_lo, m_hi, a_lo, b_lo };
    let qc = r::check_requant(z, d, &w, rp(p)).map_err(|e| format!("reference checker refused: {e:?}"))?;
    if field(qc) != q {
        return Err(format!("q {q} vs checker {qc}"));
    }
    let a = a_lo + (a_hi << SPLIT);
    let b = b_lo + (b_hi << SPLIT);
    if a + b + 1 != d {
        return Err(format!("A' + B' + 1 = {} vs D {d}", a + b + 1));
    }
    Ok(())
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16)
}

/// Device vs reference on every element; returns the element count.
fn compare(tag: &str, p: Params, s: Shape, d: &[u64], z: &[u64], dev: &HostCols) -> Result<usize, String> {
    let n = s.n();
    if dev.n != n || dev.words.len() != N_COLS * n {
        return Err(format!("{tag}: device shape"));
    }
    let cv = s.col_vars();
    let t = threads();
    let per = n.div_ceil(t);
    let errs: Vec<Option<String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..t)
            .map(|k| {
                sc.spawn(move || {
                    for i in k * per..((k + 1) * per).min(n) {
                        let dv = d[i >> cv];
                        let got: [u64; N_COLS] = std::array::from_fn(|c| dev.words[c * n + i]);
                        let want = match oracle_one(p, z[i], dv) {
                            Ok(w) => w,
                            Err(e) => return Some(format!("i={i} z={} D={dv}: reference refused {e}", z[i])),
                        };
                        if got != want {
                            return Some(format!("i={i} z^={} D={dv}: device {got:?} vs reference {want:?}", centred(z[i])));
                        }
                        if let Err(e) = screen_one(p, z[i], dv, &got) {
                            return Some(format!("i={i} z^={} D={dv}: {e}", centred(z[i])));
                        }
                    }
                    None
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or(Some("oracle thread panicked".into()))).collect()
    });
    if let Some(e) = errs.into_iter().flatten().next() {
        return Err(format!("{tag}: {e}"));
    }
    let host = s2a2::host_requant(p, s, d, z).map_err(|e| format!("{tag}: host fallback refused {e}"))?;
    if host.canonical_bytes() != dev.canonical_bytes() {
        return Err(format!("{tag}: device bytes differ from the host fallback"));
    }
    Ok(n)
}

/// One device run in the workspace `w` on the twin stream.
fn dev_run(w: &mut DevReq, d: &[u64], z: &[u64]) -> Result<(u32, HostCols), String> {
    let st = TwinStream::compute().map_err(|e| format!("{e:?}"))?;
    let want = s2a2::workspace_bytes(w.s) + s2a2::input_bytes(w.s);
    if w.held_bytes() != want {
        return Err(format!("workspace holds {} B, want {want} B", w.held_bytes()));
    }
    w.load(d, z, st).map_err(|e| format!("{e:?}"))?;
    w.enqueue(st).map_err(|e| format!("{e:?}"))?;
    let e = w.err_word(st).map_err(|e| format!("{e:?}"))?;
    let c = w.download(st).map_err(|e| format!("{e:?}"))?;
    Ok((e, c))
}

fn run_ok(tag: &str, p: Params, s: Shape, d: &[u64], z: &[u64]) -> Result<usize, String> {
    let mut w = DevReq::alloc(p, s).map_err(|e| format!("{tag}: {e:?}"))?;
    let (e, c) = dev_run(&mut w, d, z)?;
    if e != 0 {
        return Err(format!("{tag}: device error word {e:#x}"));
    }
    compare(tag, p, s, d, z, &c)
}

/// 8 centred values per row around ties and the q limits.
fn row_zs(p: Params, dv: u64, k: u64) -> [i128; 8] {
    let (d, h1, h2) = (dv as i128, ((dv - 1) / 2) as i128, (dv / 2) as i128);
    let qmax = (1i128 << p.qb) - 1;
    let kk = (k as i128) % qmax;
    [h2, -h2, h1, -h1, h2 + 1, -(h2 + 1), kk * d + h2, -(qmax * d + h2)]
}

fn case_v1_random() -> Result<usize, String> {
    let p = Params::V1;
    let s = Shape::new(16, 8).map_err(|e| format!("{e:?}"))?;
    let mut g = Lcg(0xA2A2_0001);
    let d: Vec<u64> = (0..s.rows())
        .map(|i| match i % 4 {
            0 => 1u64 << 32,
            1 => 1 + g.below(1 << 32),
            2 => 1 + g.below(1 << 12),
            _ => 1 + g.below(64),
        })
        .collect();
    let z: Vec<u64> = (0..s.n())
        .map(|i| {
            let dv = d[i >> s.col_vars()];
            if dv == 1u64 << 32 {
                // At D = 2^32 every field value has an honest witness.
                g.below(P)
            } else {
                let q = g.below(1 << 31) as i128 - (1i128 << 30);
                let rr = g.below(2 * dv + 1) as i128 - dv as i128;
                let zc = (q * dv as i128 + rr).clamp(-((1i128 << 31) - 1) * dv as i128, ((1i128 << 31) - 1) * dv as i128);
                field(zc)
            }
        })
        .collect();
    run_ok("v1_random", p, s, &d, &z)
}

fn case_v1_edges() -> Result<usize, String> {
    let p = Params::V1;
    let mut ds: Vec<u64> = (1..=64).collect();
    for k in 2..=32 {
        ds.extend([(1u64 << k) - 1, 1u64 << k, (1u64 << k) + 1]);
    }
    ds.retain(|&v| v <= 1u64 << 32);
    ds.extend([3_000_000_019, 4_294_967_291, 0x8000_0001]);
    let s = Shape::new(4 + (ds.len().next_power_of_two().trailing_zeros()), ds.len().next_power_of_two().trailing_zeros())
        .map_err(|e| format!("{e:?}"))?;
    let mut d = vec![1u64 << 32; s.rows()];
    d[..ds.len()].copy_from_slice(&ds);
    let mut z = vec![0u64; s.n()];
    let per = 1usize << s.col_vars();
    for (row, &dv) in d.iter().enumerate() {
        let zs = row_zs(p, dv, (row as u64).wrapping_mul(0x9E37_79B9));
        let extra = [0i128, 1, -1, (dv as i128) - 1, -(dv as i128) + 1, dv as i128, -(dv as i128), 3 * (dv as i128) / 2];
        for c in 0..per {
            let zc = if c < 8 { zs[c] } else { extra[c - 8] };
            z[row * per + c] = field(zc);
        }
    }
    // Field ends at D = 2^32: (p-1)/2, its negative and their neighbours.
    let last = s.n() - 4;
    z[last..].copy_from_slice(&[HALF, HALF + 1, HALF - 1, P - 1]);
    run_ok("v1_edges", p, s, &d, &z)
}

/// q = 0: sigma follows the sign of the centred z, also at z = -D/2.
fn case_q_zero() -> Result<usize, String> {
    let p = Params::V1;
    let s = Shape::new(10, 7).map_err(|e| format!("{e:?}"))?;
    let d: Vec<u64> = (0..s.rows() as u64).map(|i| 2 * (i + 1)).collect();
    let mut z = vec![0u64; s.n()];
    for (row, &dv) in d.iter().enumerate() {
        let h = (dv / 2) as i128;
        let zs = [-h, h, -(h - 1), h - 1, 0, -1, 1, -h];
        for (c, &zc) in zs.iter().enumerate() {
            z[row * 8 + c] = field(zc);
        }
    }
    let k = run_ok("q_zero", p, s, &d, &z)?;
    let mut w = DevReq::alloc(p, s).map_err(|e| format!("{e:?}"))?;
    let (_, c) = dev_run(&mut w, &d, &z)?;
    for (i, &zi) in z.iter().enumerate() {
        let m = c.col(s2a2::C_MLO)[i] + (c.col(s2a2::C_MHI)[i] << SPLIT);
        if centred(zi) < 0 && m == 0 && c.col(s2a2::C_SIGMA)[i] != 1 {
            return Err(format!("i={i}: q = 0 with z^ < 0 needs sigma = 1"));
        }
        if m == 0 && c.col(s2a2::C_Q)[i] != 0 {
            return Err(format!("i={i}: q = 0 is not canonical 0"));
        }
    }
    Ok(k)
}

fn refusal(tag: &str, p: Params, s: Shape, d: &[u64], z: &[u64], want: u32) -> Result<usize, String> {
    let mut w = DevReq::alloc(p, s).map_err(|e| format!("{tag}: {e:?}"))?;
    let (e, _) = dev_run(&mut w, d, z)?;
    if e != want {
        return Err(format!("{tag}: device error word {e:#x}, want {want:#x}"));
    }
    let h = s2a2::host_requant(p, s, d, z).err();
    if h != Some(want) {
        return Err(format!("{tag}: host fallback {h:?}, want {want:#x}"));
    }
    let cv = s.col_vars();
    let any_ref = z.iter().enumerate().any(|(i, &zi)| oracle_one(p, zi, d[i >> cv]).is_err());
    if !any_ref {
        return Err(format!("{tag}: the reference accepts every element"));
    }
    Ok(z.len())
}

fn case_refusals() -> Result<usize, String> {
    let p = Params::V1;
    let s = Shape::new(4, 2).map_err(|e| format!("{e:?}"))?;
    let ok_d = vec![7u64, 1 << 32, 1, 1000];
    let ok_z: Vec<u64> = (0..16u64).map(|i| field(i as i128 - 8)).collect();
    let mut k = run_ok("refusal_control", p, s, &ok_d, &ok_z)?;
    for bad in [0u64, (1 << 32) + 1, u64::MAX] {
        let mut d = ok_d.clone();
        d[2] = bad;
        k += refusal("denom", p, s, &d, &ok_z, s2a2::E_DENOM)?;
    }
    for bad in [P, P + 1, u64::MAX] {
        let mut z = ok_z.clone();
        z[5] = bad;
        k += refusal("noncanon", p, s, &ok_d, &z, s2a2::E_NONCANON)?;
    }
    // |q| = 2^31 at D = 1 and at D = 7 (just past the qb limit).
    for (row, zc) in [(2usize, 1i128 << 31), (2, -(1i128 << 31)), (0, 7 * (1i128 << 31) - 3), (0, -(7 * (1i128 << 31)) + 3)] {
        let mut z = ok_z.clone();
        z[row * 4 + 1] = field(zc);
        k += refusal("qwide", p, s, &ok_d, &z, s2a2::E_QWIDE)?;
    }
    // The last honest |q| = 2^31 - 1 at D = 1 passes.
    let mut z = ok_z.clone();
    z[9] = field((1i128 << 31) - 1);
    z[10] = field(-((1i128 << 31) - 1));
    k += run_ok("qmax", p, s, &ok_d, &z)?;
    let s2 = Shape::new(8, 3).map_err(|e| format!("{e:?}"))?;
    let mut w = DevReq::alloc(p, s2).map_err(|e| format!("{e:?}"))?;
    let st = TwinStream::compute().map_err(|e| format!("{e:?}"))?;
    if w.load(&ok_d, &ok_z, st).is_ok() {
        return Err("a length mismatch was loaded".into());
    }
    s2a2::test_flag::set(Some(true));
    let hooked = s2a2::hook_requant(&mut w, &ok_d, &ok_z).is_none();
    s2a2::test_flag::set(None);
    if !hooked {
        return Err("the hook ran on a length mismatch".into());
    }
    Ok(k)
}

fn case_params() -> Result<usize, String> {
    let mut k = 0;
    for dmb in 0..=40u32 {
        for qb in 0..=70u32 {
            let host = Params::new(dmb, qb);
            let dev = unsafe { crate::gpu1to1::s2a2_ffi::zkml_1to1_s2a2_params_ok(dmb, qb) } == 1;
            let d1 = ReqParams { dmb, qb }.no_wrap_ok();
            if host.is_ok() != dev || host.is_ok() != d1 {
                return Err(format!("(dmb, qb) = ({dmb}, {qb}): host {host:?} device {dev} reference {d1}"));
            }
            k += 1;
        }
    }
    let want = [
        ((24, 31), Err(Refuse::Limbs)),
        ((25, 24), Err(Refuse::Limbs)),
        ((33, 31), Err(Refuse::Limbs)),
        ((32, 32), Err(Refuse::NoWrap)),
        ((25, 38), Err(Refuse::NoWrap)),
        ((25, 37), Ok(())),
        ((32, 31), Ok(())),
    ];
    for ((dmb, qb), w) in want {
        if Params::new(dmb, qb).map(|_| ()) != w {
            return Err(format!("({dmb}, {qb}): {:?}, want {w:?}", Params::new(dmb, qb)));
        }
    }
    // The device entry refuses a bad set before any launch.
    let st = TwinStream::compute().map_err(|e| format!("{e:?}"))?;
    let s = Shape::new(2, 1).map_err(|e| format!("{e:?}"))?;
    let mut w = DevReq::alloc(Params::V1, s).map_err(|e| format!("{e:?}"))?;
    w.load(&[1, 1], &[0, 0, 0, 0], st).map_err(|e| format!("{e:?}"))?;
    let (dd, dz) = (w.d_buf(), w.z_buf());
    let mut ws = DevBuf::<u64>::alloc(4 * 2 + 8 * 4, Class::Work).map_err(|e| format!("{e:?}"))?;
    let base = ws.ptr_mut();
    let rc = unsafe {
        crate::gpu1to1::s2a2_ffi::zkml_1to1_s2a2_requant(
            32,
            32,
            2,
            1,
            dd.ptr(),
            dz.ptr(),
            base,
            base.add(8),
            w.err_buf().ptr() as *mut u32,
            st.raw(),
        )
    };
    if rc != -11 {
        return Err(format!("device entry at (32, 32): rc {rc}, want -11"));
    }
    Ok(k)
}

fn case_every_d_dmb25() -> Result<usize, String> {
    let p = Params::new(25, 31).map_err(|e| format!("{e:?}"))?;
    sweep_d("every_d_dmb25", p, 1, 1u64 << 25)
}

fn case_v1_d_ends() -> Result<usize, String> {
    let p = Params::V1;
    let k = sweep_d("v1_d_low", p, 1, 1 << 20)?;
    Ok(k + sweep_d("v1_d_high", p, (1u64 << 32) - (1 << 20) + 1, 1u64 << 32)?)
}

/// Every D in [lo, hi] with the 8 values of `row_zs`, 2^20 rows per chunk.
fn sweep_d(tag: &str, p: Params, lo: u64, hi: u64) -> Result<usize, String> {
    let s = Shape::new(23, 20).map_err(|e| format!("{e:?}"))?;
    let mut w = DevReq::alloc(p, s).map_err(|e| format!("{e:?}"))?;
    let mut k = 0;
    let mut start = lo;
    while start <= hi {
        let d: Vec<u64> = (0..s.rows() as u64).map(|i| (start + i).min(hi)).collect();
        let mut z = vec![0u64; s.n()];
        for (row, &dv) in d.iter().enumerate() {
            let zs = row_zs(p, dv, (dv.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 33);
            for (c, &zc) in zs.iter().enumerate() {
                z[row * 8 + c] = field(zc);
            }
        }
        let (e, c) = dev_run(&mut w, &d, &z)?;
        if e != 0 {
            return Err(format!("{tag}: chunk at D = {start}: error word {e:#x}"));
        }
        k += compare(&format!("{tag} chunk D = {start}"), p, s, &d, &z, &c)?;
        start += s.rows() as u64;
    }
    eprintln!("S2A2_SWEEP {tag} dmb={} qb={} D={lo}..={hi} elements={k} equal", p.dmb, p.qb);
    Ok(k)
}

/// R-11: capture the twin entry, replay twice over poison, equal the eager run.
fn case_capture() -> Result<usize, String> {
    let e = |x: crate::gpu1to1::core::DevErr| format!("{x:?}");
    let p = Params::V1;
    let s = Shape::new(12, 6).map_err(|x| format!("{x:?}"))?;
    let own = cap::OwnStream::new().map_err(e)?;
    let st = own.st();
    let mut g = Lcg(0xA2A2_0002);
    let d: Vec<u64> = (0..s.rows()).map(|_| 1 + g.below(1 << 32)).collect();
    let mk = |g: &mut Lcg| -> Vec<u64> {
        (0..s.n())
            .map(|i| {
                let dv = d[i >> s.col_vars()] as i128;
                field((g.below(1 << 20) as i128 - (1 << 19)) * dv + g.below(dv as u64) as i128 - dv / 2)
            })
            .collect()
    };
    let (za, zb) = (mk(&mut g), mk(&mut g));
    let mut bad = za.clone();
    bad[17] = P;
    let up = |v: &[u64]| DevBuf::<u64>::upload_on(v, Class::Work, st.k2()).map_err(e);
    let (da, db, dbad) = (up(&za)?, up(&zb)?, up(&bad)?);
    let mut w = DevReq::alloc(p, s).map_err(e)?;
    w.load(&d, &za, st).map_err(e)?;
    // Eager runs on the own stream, each input copied into the workspace.
    let eager = |w: &mut DevReq, z: &DevBuf<u64>| -> Result<(u32, Vec<u64>), String> {
        cap::copy(w.z_buf(), z, st).map_err(e)?;
        w.enqueue(st).map_err(e)?;
        let er = w.err_word(st).map_err(e)?;
        Ok((er, w.download(st).map_err(e)?.words))
    };
    let (ea, ca) = eager(&mut w, &da)?;
    let (eb, cb) = eager(&mut w, &db)?;
    let (ebad, _) = eager(&mut w, &dbad)?;
    if ea != 0 || eb != 0 || ebad != s2a2::E_NONCANON {
        return Err(format!("eager error words {ea:#x} {eb:#x} {ebad:#x}"));
    }
    compare("capture eager a", p, s, &d, &za, &HostCols { n: s.n(), words: ca.clone() })?;
    let poison = |w: &DevReq, byte: u8| -> Result<(), String> {
        cap::fill(w.cols_buf(), byte, st).map_err(e)?;
        cap::fill(w.rw_buf(), byte, st).map_err(e)?;
        cap::fill(w.err_buf(), byte, st).map_err(e)?;
        st.sync().map_err(e)
    };
    cap::copy(w.z_buf(), &da, st).map_err(e)?;
    poison(&w, 0xA5)?;
    let k0 = (slab::counts2().0, slab::counts());
    cap::begin(st).map_err(e)?;
    let en = w.enqueue(st);
    let active = cap::status(st).map_err(e)?;
    let graph = cap::end(st).map_err(e)?;
    let k1 = (slab::counts2().0, slab::counts());
    en.map_err(e)?;
    if active != 1 || cap::status(st).map_err(e)? != 0 {
        return Err(format!("capture status during {active}"));
    }
    if graph.nodes != 3 {
        return Err(format!("graph nodes {}, want 3 (memset, 2 kernels)", graph.nodes));
    }
    if k1 != k0 {
        return Err(format!("K2 counters moved over the capture: {k0:?} to {k1:?}"));
    }
    let mut reps = 0;
    for (i, byte) in [0x5Au8, 0xFF].into_iter().enumerate() {
        poison(&w, byte)?;
        graph.launch(st).map_err(e)?;
        let er = w.err_word(st).map_err(e)?;
        let c = w.download(st).map_err(e)?.words;
        if er != 0 || c != ca {
            return Err(format!("replay {i} on input a differs from eager (err {er:#x})"));
        }
        reps += 1;
    }
    // Replay 3: input b copied into the captured input buffer.
    cap::copy(w.z_buf(), &db, st).map_err(e)?;
    poison(&w, 0x33)?;
    graph.launch(st).map_err(e)?;
    let er = w.err_word(st).map_err(e)?;
    if er != 0 || w.download(st).map_err(e)?.words != cb {
        return Err(format!("replay on input b differs from eager (err {er:#x})"));
    }
    // Replay 4: a refused input gives the eager error word over poison.
    cap::copy(w.z_buf(), &dbad, st).map_err(e)?;
    poison(&w, 0xFF)?;
    graph.launch(st).map_err(e)?;
    let er = w.err_word(st).map_err(e)?;
    if er != ebad {
        return Err(format!("replay on a refused input: err {er:#x}, eager {ebad:#x}"));
    }
    st.sync().map_err(e)?;
    eprintln!(
        "S2A2_R11 capture nodes={} replays_equal_eager={} refused_replay_err={er:#x} k2_counters=unchanged",
        graph.nodes,
        reps + 1
    );
    Ok(3 * s.n())
}

/// R-12 (f): K2 copies are refused and counted in a capture; it stays valid.
fn case_capture_no_k2() -> Result<usize, String> {
    let e = |x: crate::gpu1to1::core::DevErr| format!("{x:?}");
    let own = cap::OwnStream::new().map_err(e)?;
    let st = own.st();
    let s = Shape::new(4, 2).map_err(|x| format!("{x:?}"))?;
    let (d, z) = ([3u64, 5, 7, 9], [1u64; 16]);
    let mut w = DevReq::alloc(Params::V1, s).map_err(e)?;
    w.load(&d, &z, st).map_err(e)?;
    let r0 = slab::counts2().0;
    cap::begin(st).map_err(e)?;
    let tries = [
        ("load", w.load(&d, &z, st).is_err()),
        ("err_word", w.err_word(st).is_err()),
        ("download", w.download(st).is_err()),
    ];
    let en = w.enqueue(st);
    let active = cap::status(st);
    let graph = cap::end(st);
    let r1 = slab::counts2().0;
    let passed: Vec<&str> = tries.iter().filter(|(_, refused)| !refused).map(|(n, _)| *n).collect();
    if !passed.is_empty() {
        return Err(format!("K2 copies passed inside a capture: {passed:?}"));
    }
    if en.is_err() || active.ok() != Some(1) {
        return Err(format!("the refusals voided the capture: status {active:?}, enqueue {:?}", en.err()));
    }
    let graph = graph.map_err(|x| format!("end after refusals {x:?}"))?;
    if graph.nodes != 3 || r1 - r0 != tries.len() as u64 {
        return Err(format!("nodes {} (want 3), capture_refused +{} (want {})", graph.nodes, r1 - r0, tries.len()));
    }
    graph.launch(st).map_err(e)?;
    let er = w.err_word(st).map_err(e)?;
    if er != 0 {
        return Err(format!("replay after the refusals: error word {er:#x}"));
    }
    compare("no_k2 replay", Params::V1, s, &d, &z, &w.download(st).map_err(e)?)?;
    eprintln!("S2A2_R11 no_k2_in_capture refused_inside={} capture_valid=1 nodes={}", r1 - r0, graph.nodes);
    Ok(tries.len())
}

/// Negative control: a host sync voids the capture; the stream recovers.
fn case_capture_voided() -> Result<usize, String> {
    let e = |x: crate::gpu1to1::core::DevErr| format!("{x:?}");
    let own = cap::OwnStream::new().map_err(e)?;
    let st = own.st();
    let p = Params::V1;
    let s = Shape::new(6, 3).map_err(|x| format!("{x:?}"))?;
    let d: Vec<u64> = (1..=8).collect();
    let z: Vec<u64> = (0..64u64).map(|i| field(i as i128 * 3 - 90)).collect();
    let mut w = DevReq::alloc(p, s).map_err(e)?;
    w.load(&d, &z, st).map_err(e)?;
    cap::begin(st).map_err(e)?;
    let _ = w.enqueue(st);
    let rc = cap::host_sync(st);
    let status = cap::status(st).map_err(e)?;
    let end = cap::end(st);
    let _ = crate::gpu1to1::s2a2_ffi::clear_error();
    if rc == 0 || status != -1 || end.is_ok() {
        return Err(format!("host sync in a capture: rc {rc} status {status} end ok {}", end.is_ok()));
    }
    w.enqueue(st).map_err(e)?;
    let er = w.err_word(st).map_err(e)?;
    if er != 0 {
        return Err(format!("recovered run error word {er:#x}"));
    }
    let c = w.download(st).map_err(e)?;
    let k = compare("capture voided recovery", p, s, &d, &z, &c)?;
    eprintln!("S2A2_R11 voided status={status} recovered=1");
    Ok(k)
}

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

fn case_flag_off() -> Result<usize, String> {
    let p = Params::V1;
    let s = Shape::new(8, 4).map_err(|e| format!("{e:?}"))?;
    let d: Vec<u64> = (0..16u64).map(|i| 3 + 1000 * i).collect();
    let z: Vec<u64> = (0..256u64).map(|i| field((i as i128 - 128) * 77)).collect();
    let mut w = DevReq::alloc(p, s).map_err(|e| format!("{e:?}"))?;
    let mut other = DevReq::alloc(p, Shape::new(8, 3).map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
    s2a2::test_flag::set(Some(false));
    let c0 = counts(s2a2::KEY);
    let none = s2a2::hook_requant(&mut w, &d, &z).is_none();
    let cols = s2a2::requant_cols(p, s, Some(&mut w), &d, &z);
    let c1 = counts(s2a2::KEY);
    s2a2::test_flag::set(Some(true));
    let no_ws = s2a2::requant_cols(p, s, None, &d, &z);
    let wrong_ws = s2a2::requant_cols(p, s, Some(&mut other), &d, &z);
    let c2 = counts(s2a2::KEY);
    let on = s2a2::requant_cols(p, s, Some(&mut w), &d, &z);
    let c3 = counts(s2a2::KEY);
    s2a2::test_flag::set(None);
    if !none || c1.visits() != c0.visits() {
        return Err("flag off: the twin ran".into());
    }
    if c2.visits() != c1.visits() || c3.device != c2.device + 1 {
        return Err(format!("flag on: visits without a fitting workspace +{}, device +{}", c2.visits() - c1.visits(), c3.device - c2.device));
    }
    let host = s2a2::host_requant(p, s, &d, &z).map_err(|e| format!("host {e}"))?;
    for (tag, r) in [("flag off", &cols), ("no workspace", &no_ws), ("other shape", &wrong_ws), ("flag on", &on)] {
        if r.as_ref().map_err(|e| format!("{tag} refused {e}"))? != &host {
            return Err(format!("{tag}: bytes differ from the host reference"));
        }
    }
    compare("flag on", p, s, &d, &z, on.as_ref().map_err(|e| format!("{e}"))?)
}

fn case_census() -> Result<usize, String> {
    s2a2::test_flag::set(Some(true));
    let p = Params::V1;
    let s = Shape::new(6, 2).map_err(|e| format!("{e:?}"))?;
    let c0 = counts(s2a2::KEY);
    let mut res = Ok(0);
    let mut w = match DevReq::alloc(p, s) {
        Ok(w) => w,
        Err(e) => {
            s2a2::test_flag::set(None);
            return Err(format!("{e:?}"));
        }
    };
    for t in 0..3u64 {
        let d: Vec<u64> = (0..4u64).map(|i| 1 + t + 5 * i).collect();
        let z: Vec<u64> = (0..64u64).map(|i| field(i as i128 * (t as i128 + 2) - 40)).collect();
        match s2a2::hook_requant(&mut w, &d, &z) {
            Some(Ok(c)) => match compare("census", p, s, &d, &z, &c) {
                Ok(k) => res = res.map(|a| a + k),
                Err(e) => {
                    res = Err(e);
                    break;
                }
            },
            o => {
                res = Err(format!("hook_requant {:?}", o.map(|r| r.err())));
                break;
            }
        }
    }
    s2a2::test_flag::set(None);
    let c1 = counts(s2a2::KEY);
    let (dv, lf) = (c1.device - c0.device, c1.launch_failed - c0.launch_failed);
    eprintln!("S2A2_CENSUS {} device=+{dv} launch_failed=+{lf}", s2a2::KEY);
    if (dv, lf) != (3, 0) {
        return Err(format!("census device +{dv} launch_failed +{lf}, want +3 +0"));
    }
    res
}

fn run_table(name: &str, t: &[Case]) {
    assert!(!t.is_empty(), "s2a2: no {name} cases");
    let mut fails = Vec::new();
    let mut total = 0;
    for (case, f) in t {
        let t0 = std::time::Instant::now();
        match f() {
            Ok(k) => {
                total += k;
                eprintln!("[S2A2-GK] {name} {case} ok elements={k} {:.2}s", t0.elapsed().as_secs_f64());
            }
            Err(e) => {
                eprintln!("[S2A2-GK] {name} {case} FAIL {e}");
                fails.push(format!("{case}: {e}"));
            }
        }
    }
    println!("S2A2_CASES {name} {total}");
    assert!(fails.is_empty(), "s2a2 {name}: {} failed:\n{}", fails.len(), fails.join("\n"));
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a2_gk_edges() {
    run_table("edges", CASES);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a2_gk_sweep() {
    run_table("sweep", SWEEP);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn s2a2_census_fires() {
    run_table("census", CENSUS);
}
