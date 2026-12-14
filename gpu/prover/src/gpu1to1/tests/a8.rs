#![cfg(test)]
//! A8: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Every edge case compares device == model (`model::a8`) == pin oracle, element
//! by element. Extra edge cases: `edges::a8`.

use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::gpu1to1::a8;
use crate::gpu1to1::core::{DevErr, B};
use crate::gpu1to1::k2::{Class, DevBuf};
use crate::gpu1to1::model::a8 as m;
use crate::gpu_ref_models::to_u64;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::wide_exp::{WideExpConfig as WCfg, WideExpTables};

type Case = (&'static str, fn() -> Result<usize, String>);

/// The cases (`edges::a8` adds its own). Returns compared elements.
const CASES: &[Case] = &[
    ("rope", case_rope),
    ("wexp", case_wexp),
    ("wexp_4096", case_wexp_4096),
    ("wexp_capacity", case_wexp_capacity),
    ("wexp_lazy", case_wexp_lazy),
    ("wexp_scrub", case_wexp_scrub),
    ("cast", case_cast),
    ("cast_ocp448", case_cast_ocp448),
    ("cast_dense", case_cast_dense),
    ("cast_codes", case_cast_codes),
    ("cast_refusal", case_cast_refusal),
    ("cast_tables", case_cast_tables),
    ("r4_tie", case_r4_tie),
    ("r4_opedge", case_r4_opedge),
    ("r4_gather", case_r4_gather),
    ("r4_residual", case_r4_residual),
    ("r4_num_int", case_r4_num_int),
    ("r4_refusals", case_r4_refusals),
    ("r4_bench", case_r4_bench),
    ("r4_cutoff", case_r4_cutoff),
];

const FALLBACK: &[Case] =
    &[("fallback_all_stages", case_fallback), ("stale_error_cleared", case_stale_error), ("r4_fallback", case_r4_fallback)];

const CENSUS: &[Case] =
    &[("census_fires", case_census), ("census_fires_lazy", case_census_lazy), ("r4_census", case_r4_census)];

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

fn eq<T: PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) -> Result<usize, String> {
    if a.len() != b.len() {
        return Err(format!("{what}: len {} vs {}", a.len(), b.len()));
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Err(format!("{what}: first diff at {i}: {:?} vs {:?}", a[i], b[i])),
        None => Ok(a.len()),
    }
}

fn gb(v: &[u64]) -> Vec<B> {
    v.iter().map(|&x| B::from(x)).collect()
}
fn gu(v: &[B]) -> Vec<u64> {
    v.iter().map(|&x| to_u64(x)).collect()
}
fn up(v: &[u64]) -> Result<crate::gpu1to1::mirror::DevView<B>, String> {
    Ok(DevBuf::<B>::upload(&gb(v), Class::Work).map_err(|e| format!("upload {e:?}"))?.view())
}

// ---------------------------------------------------------------------------
// RoPE.
// ---------------------------------------------------------------------------

fn rope_cfgs(nr: usize, nc: usize) -> Vec<crate::rope::RopeConfig> {
    use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
    let l3 = Llama3RopeScaling { factor: 32.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position: 8192 };
    let mut v = Vec::new();
    for q_base in [0usize, 5, 4095] {
        for table_format in [RopeTableFormat::Fp8, RopeTableFormat::Bf16] {
            for llama3_scaling in [None, Some(l3)] {
                v.push(RopeConfig { n_seq_vars: nr, n_dim_vars: nc, q_base, theta_base: 500_000.0, llama3_scaling, table_format });
            }
        }
    }
    v
}

fn case_rope() -> Result<usize, String> {
    let mut r = Lcg(43);
    let mut k = 0;
    for (nr, nc) in [(0usize, 1usize), (0, 6), (7, 6), (12, 6)] {
        for cfg in rope_cfgs(nr, nc) {
            let n = (1usize << nr) << nc;
            let mut x: Vec<u64> = (0..n).map(|_| r.next() % m::P).collect();
            x[0] = 0;
            x[1] = 1;
            if n > 2 {
                x[2] = m::P - 1;
            }
            let spec = cfg.spec();
            let gm = a8::dev_rope(&up(&x)?, &spec, 1 << nc).map_err(|e| format!("rope dev {e:?}"))?;
            let dev = gm.download_u64().map_err(|e| format!("rope download {e}"))?;
            let c = gu(&spec.cos);
            let s = gu(&spec.sin);
            let model = m::rope_model(&x, &c, &s, 1 << nc).ok_or("rope model refused")?;
            let xm = crate::matmul::Matrix::new(gb(&x), nr, nc);
            let pin = gu(&crate::rope::rope_apply(&cfg, &xm).evals);
            eq("rope dev/model", &dev, &model)?;
            k += eq(&format!("rope dev/pin {nr}x{nc} {cfg:?}"), &dev, &pin)?;
        }
    }
    Ok(k)
}

// ---------------------------------------------------------------------------
// Wide-exp.
// ---------------------------------------------------------------------------

fn wcfgs() -> Vec<WCfg> {
    vec![
        zkml_reduction::stark::layer_ext::attn_exp_cfg(6),
        WCfg { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
        WCfg { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 },
        WCfg { digit_bits: 4, num_digits: 8, frac_bits: 12, out_frac_bits: 30 },
        WCfg { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 },
        WCfg { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 },
        WCfg { digit_bits: 8, num_digits: 8, frac_bits: 20, out_frac_bits: 48 },
    ]
}

fn mw(c: &WCfg) -> m::WexpCfg {
    m::WexpCfg { digit_bits: c.digit_bits, num_digits: c.num_digits, frac_bits: c.frac_bits, out_frac_bits: c.out_frac_bits }
}

fn pin_wexp(s: &[u64], rows: usize, cols: usize, c: &WCfg, t: &WideExpTables<B>) -> Vec<u64> {
    let g = gb(s);
    let mut out = Vec::with_capacity(s.len());
    for i in 0..rows {
        let (_m, d) = crate::wide_exp::score_deltas(&g[i * cols..(i + 1) * cols], c);
        out.extend(d.into_iter().map(|d| to_u64(B::from(t.exp_fixed_from_delta(d)))));
    }
    out
}

/// Scores at `frac`: random of `span` bits, signs mixed, plus the classes.
fn wscores(rows: usize, cols: usize, c: &WCfg, seed: u64, span: u32, class: u32) -> Vec<u64> {
    let inv = m::pow2(-(c.frac_bits as i32)).unwrap_or(0);
    let enc = |neg: bool, mag: u64| {
        let v = m::gl_mul(mag, inv);
        if neg { m::gl_neg(v) } else { v }
    };
    let mut r = Lcg(seed);
    let mut s: Vec<u64> = (0..rows * cols).map(|_| enc(r.next() & 1 == 1, r.next() >> (64 - span))).collect();
    for row in 0..rows {
        let o = row * cols;
        match class {
            1 => s[o..o + cols].iter_mut().for_each(|v| *v = enc(true, 77)),
            2 => s[o] = enc(false, 1 << (span - 1)),
            3 => s[o + cols - 1] = enc(false, 1 << (span - 1)),
            4 if cols > 1 && c.num_digits * c.digit_bits >= 64 => {
                let mask = 1u64 << zkml_reduction::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2;
                for v in &mut s[o + cols / 2..o + cols] {
                    *v = m::gl_add(*v, m::gl_neg(mask));
                }
            }
            _ => {}
        }
    }
    s
}

fn wexp_one(s: &[u64], rows: usize, cols: usize, c: &WCfg) -> Result<usize, String> {
    let t = WideExpTables::<B>::new(*c);
    let flat = a8::flat_tables(&t).map_err(|e| format!("flat {e:?}"))?;
    let r = a8::dev_wide_exp(&up(s)?, &flat, mw(c), mw(c), rows, cols);
    // The open-only cf flag refuses a table it cannot take by name; wexp_cf_dev covers those.
    if matches!(r, Err(DevErr::Shape(w)) if w.starts_with("a8: wide-exp cf ")) {
        return Ok(0);
    }
    let gm = r.map_err(|e| format!("wexp dev {c:?} {e:?}"))?;
    let dev = gm.download_u64().map_err(|e| format!("wexp download {e}"))?;
    let model = m::wexp_model(s, rows, cols, &mw(c), &mw(c), &flat).map_err(|e| format!("wexp model {e:?}"))?;
    eq("wexp dev/model", &dev, &model)?;
    eq(&format!("wexp dev/pin {c:?} {rows}x{cols}"), &dev, &pin_wexp(s, rows, cols, c, &t))
}

fn case_wexp() -> Result<usize, String> {
    let mut k = 0;
    for c in wcfgs() {
        let cap = c.num_digits * c.digit_bits;
        let span = if cap < 64 { cap - 2 } else { 40 };
        for (rows, cols) in [(1usize, 1usize), (1, 128), (5, 7), (128, 128), (3, 1000)] {
            for class in 0..5 {
                let s = wscores(rows, cols, &c, (rows * 31 + cols) as u64 + class as u64, span, class);
                k += wexp_one(&s, rows, cols, &c)?;
            }
        }
        if cap >= 64 {
            // The centred sign flip, and values that are not dyadic at frac.
            let mut r = Lcg(47);
            let mut s = vec![(m::P - 1) / 2 - 1, (m::P - 1) / 2, (m::P + 1) / 2, (m::P + 1) / 2 + 1, 0, 1, m::P - 1, 3];
            s.extend((0..8).map(|_| r.next() % m::P));
            k += wexp_one(&s, 2, 8, &c)?;
        }
    }
    Ok(k)
}

fn case_wexp_4096() -> Result<usize, String> {
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let s = wscores(4096, 4096, &c, 4096, 40, 4);
    wexp_one(&s, 4096, 4096, &c)
}

/// The lazy exp buffer is absent: `host_view` refuses, `materialize`,
/// `download_base` and `host_of` give the eager bytes; the flag refuses by name.
fn case_wexp_lazy() -> Result<usize, String> {
    let i = inputs();
    let t = WideExpTables::<B>::new(i.wcfg);
    let mut p = GpuPipeline::new();
    p.lazy_mirror = true;
    let s = p.adopt_resident_base(gb(&i.scaled));
    let eager = a8::wide_exp_twin(&mut p, &s, &t, &i.wcfg, 8, 64, false).map_err(|e| format!("eager {e:?}"))?;
    let lazy = a8::wide_exp_twin(&mut p, &s, &t, &i.wcfg, 8, 64, true).map_err(|e| format!("lazy {e:?}"))?;
    if eager.is_absent() || !lazy.is_absent() {
        return Err("absent flag: eager must be present, lazy absent".into());
    }
    let want = eager.host_view().to_vec();
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lazy.host_view().len())).is_err();
    if !refused {
        return Err("host_view of a lazy buffer did not refuse".into());
    }
    let mut k = eq("materialize", &p.materialize(&lazy), &want)?;
    k += eq("download_base", &p.download_base(&lazy), &want)?;
    k += eq("host_of", &a8::host_of(&mut p, &lazy), &want)?;
    for (f, w, refused) in [(true, 0u8, true), (true, 1, true), (true, 2, false), (false, 0, false)] {
        let m = zkml_reduction::runtime::fwd_lazy_exp_refusal(f, w);
        if m.is_some() != refused || m.is_some_and(|m| !(m.contains("ZKML_FWD_LAZY_EXP") && m.contains("ZKML_WIT_DEV"))) {
            return Err(format!("lazy_exp screen ({f},{w}): {m:?}"));
        }
    }
    if a8::lazy_exp(true, true, 2) || !a8::lazy_exp(false, true, 2) || a8::lazy_exp(false, false, 0) || a8::lazy_exp(false, true, 0) {
        return Err("lazy_exp truth table".into());
    }
    Ok(k)
}

/// R-SC3: the wide-exp device output holds data while alive and reads zero at
/// the free (the scratch hook reads the block back after the scrub).
fn case_wexp_scrub() -> Result<usize, String> {
    use crate::gpu_ntt::SCRUB_READBACK;
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (rows, cols) = (8usize, 64usize);
    let s = wscores(rows, cols, &c, 9, 40, 4);
    let t = WideExpTables::<B>::new(c);
    let flat = a8::flat_tables(&t).map_err(|e| format!("flat {e:?}"))?;
    let gm = a8::dev_wide_exp(&up(&s)?, &flat, mw(&c), mw(&c), rows, cols).map_err(|e| format!("wexp {e:?}"))?;
    let live = gm.download_u64().map_err(|e| format!("download {e}"))?;
    if live.iter().all(|&v| v == 0) {
        return Err("exp output is all zero before the drop".into());
    }
    SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
    drop(gm);
    let back = SCRUB_READBACK.with(|c| c.borrow_mut().take()).ok_or("scrub hook did not run: buffer not Secret")?;
    if back.len() != rows * cols || back.iter().any(|&v| v != 0) {
        return Err(format!("freed exp block not zero (len {})", back.len()));
    }
    Ok(back.len())
}

fn case_wexp_capacity() -> Result<usize, String> {
    let c = WCfg { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 };
    let t = WideExpTables::<B>::new(c);
    let flat = a8::flat_tables(&t).map_err(|e| format!("{e:?}"))?;
    let inv = m::pow2(-16).unwrap_or(0);
    let edge = vec![0u64, m::gl_neg(m::gl_mul((1 << 32) - 1, inv))];
    let k = wexp_one(&edge, 1, 2, &c)?;
    let over = vec![0u64, m::gl_neg(m::gl_mul(1 << 32, inv)), 5];
    let dev = a8::dev_wide_exp(&up(&over)?, &flat, mw(&c), mw(&c), 1, 3);
    let model = m::wexp_model(&over, 1, 3, &mw(&c), &mw(&c), &flat);
    if dev.is_ok() || model.is_ok() {
        return Err(format!("capacity: dev ok {}, model ok {}", dev.is_ok(), model.is_ok()));
    }
    Ok(k + 1)
}

// ---------------------------------------------------------------------------
// Cast.
// ---------------------------------------------------------------------------

fn cast_vals(wf: u32, seed: u64) -> Vec<u64> {
    let inv = m::pow2(-(wf as i32)).unwrap_or(0);
    let enc = |neg: bool, mag: u64| {
        let v = m::gl_mul(mag % m::P, inv);
        if neg { m::gl_neg(v) } else { v }
    };
    let mut v = Vec::new();
    let mut mags = vec![0u64, 1, 2, 3, 7, 8, 15, 16, 17, 255, 256, 257, (1 << 53) - 1, (1 << 53) + 1, (1 << 62) - 1];
    for b in [6u32, 9, 12, 20, 27, 40, 52, 61] {
        mags.extend([(1u64 << b) - 1, 1 << b, (1 << b) + 1, 3 << (b - 1), (3 << (b - 1)) + 1, (15 << (b - 3)) + 1]);
    }
    for &mg in &mags {
        v.push(enc(false, mg));
        v.push(enc(true, mg));
    }
    let mut r = Lcg(seed);
    for _ in 0..3000 {
        let mg = r.next() >> (2 + r.next() % 62);
        v.push(enc(r.next() & 1 == 1, mg));
    }
    v
}

fn cast_one<T: Dyadic>(fmt: m::QFmt, vals: &[u64], wf: u32, tf: u32) -> Result<usize, String> {
    let (gm, bytes) = a8::with_cast_table::<T, _>(fmt, |t| a8::dev_cast(&up(vals).map_err(|_| crate::gpu1to1::core::DevErr::Shape("up"))?, fmt, &t.dev, wf, tf))
        .map_err(|e| format!("cast dev {fmt:?} {wf}/{tf}: {e:?}"))?;
    let dev_re = gm.download_u64().map_err(|e| format!("cast download {e}"))?;
    let dev_bits: Vec<u32> = match fmt {
        m::QFmt::Fp8 => bytes.iter().map(|&b| b as u32).collect(),
        m::QFmt::Bf16 => bytes.chunks_exact(2).map(|w| w[0] as u32 | (w[1] as u32) << 8).collect(),
    };
    let (mb, mr) = m::cast_model(fmt, vals, wf, tf).map_err(|i| format!("cast model refused at {i}"))?;
    let pin = crate::cast::cast_values_scaled_checked::<B, T>(&gb(vals), wf, tf).map_err(|e| format!("pin {e:?}"))?;
    let pin_bits: Vec<u32> = pin.iter().map(|v| v.to_bits()).collect();
    let pin_re: Vec<u64> = pin.iter().map(|v| to_u64(v.to_field::<B>())).collect();
    eq("cast bits dev/model", &dev_bits, &mb.iter().map(|&b| b as u32).collect::<Vec<_>>())?;
    eq(&format!("cast bits dev/pin {fmt:?} {wf}/{tf}"), &dev_bits, &pin_bits)?;
    eq("cast re dev/model", &dev_re, &mr)?;
    eq("cast re dev/pin", &dev_re, &pin_re)?;
    for (b, q) in dev_bits.iter().zip(&pin) {
        if T::from_bits(*b) != *q || q.to_bits() != *b {
            return Err(format!("cast round trip {fmt:?} bits {b}"));
        }
    }
    Ok(vals.len())
}

fn case_cast() -> Result<usize, String> {
    let mut k = 0;
    for (wf, tf) in [(0u32, 0u32), (6, 6), (12, 12), (20, 6), (6, 20), (30, 14), (53, 53), (16, 0), (62, 62)] {
        let vals = cast_vals(wf, (wf * 100 + tf) as u64);
        k += cast_one::<Fp8>(m::QFmt::Fp8, &vals, wf, tf)?;
        k += cast_one::<Bf16>(m::QFmt::Bf16, &vals, wf, tf)?;
    }
    Ok(k)
}

/// OCP448: device == model == host `quantize_dyadic_on` over the model's
/// OCP448 sweep at 3 fracs; no 0x7F/0xFF.
fn case_cast_ocp448() -> Result<usize, String> {
    use crate::fp8::{Fp8Grid::Ocp448, Fp8GridOverride};
    let _g = Fp8GridOverride::set(Ocp448);
    let fmt = m::QFmt::Fp8;
    let mut k = 0;
    for tf in [21u32, 40, 61] {
        let inv = m::pow2(-(tf as i32)).ok_or("pow2")?;
        let (mut vals, mut want) = (Vec::new(), Vec::new());
        for (s, mag, e) in m::fp8_ocp448_sweep() {
            let sh = e + tf as i32;
            if !(0..62).contains(&sh) || mag >> (62 - sh) != 0 {
                continue;
            }
            let v = m::gl_mul(mag << sh, inv);
            vals.push(if s { m::gl_neg(v) } else { v });
            want.push(Fp8::quantize_dyadic_on(Ocp448, s, mag, e).to_bits());
        }
        let x = up(&vals)?;
        let (gm, bytes) = a8::with_cast_table::<Fp8, _>(fmt, |t| a8::dev_cast(&x, fmt, &t.dev, tf, tf))
            .map_err(|e| format!("cast ocp448 dev {tf}: {e:?}"))?;
        let dev_re = gm.download_u64().map_err(|e| format!("cast ocp448 download {e}"))?;
        let dev_bits: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        let (mb, mr) =
            m::cast_model_on(fmt, Ocp448, &vals, tf, tf).map_err(|i| format!("ocp448 model refused at {i}"))?;
        eq(&format!("ocp448 bits dev/host tf {tf}"), &dev_bits, &want)?;
        eq("ocp448 bits dev/model", &dev_bits, &mb.iter().map(|&b| b as u32).collect::<Vec<_>>())?;
        eq("ocp448 re dev/model", &dev_re, &mr)?;
        if let Some(b) = dev_bits.iter().find(|&&b| b & 0x7F == 0x7F) {
            return Err(format!("ocp448 NaN code {b:#x} at tf {tf}"));
        }
        k += vals.len();
    }
    Ok(k)
}

/// Dense sweep for the constant-flow cast: every frac pair on a ladder, mags
/// (m << s) + d around each binade and tie, both signs, both formats, and the
/// OCP448 grid against the model.
fn case_cast_dense() -> Result<usize, String> {
    let mut k = 0;
    let mut pairs: Vec<(u32, u32)> = (0..=62).map(|f| (f, f)).collect();
    pairs.extend([(62, 0), (0, 20), (40, 3), (25, 50), (53, 6), (12, 30), (30, 62)]);
    for (wf, tf) in pairs {
        let inv = m::pow2(-(wf as i32)).unwrap_or(0);
        let mut vals = Vec::new();
        for sh in 0..=57u32 {
            for mm in (1..=40u64).chain([63, 64, 65, 127, 128, 129, 255, 256, 257]) {
                for d in [-1i64, 0, 1] {
                    let mag = ((mm << sh) as i64 + d).max(0) as u64;
                    if mag >= 1 << 62 {
                        continue;
                    }
                    let v = m::gl_mul(mag, inv);
                    vals.push(v);
                    vals.push(m::gl_neg(v));
                }
            }
        }
        k += cast_one::<Fp8>(m::QFmt::Fp8, &vals, wf, tf)?;
        k += cast_one::<Bf16>(m::QFmt::Bf16, &vals, wf, tf)?;
        let _g = crate::fp8::Fp8GridOverride::set(crate::fp8::Fp8Grid::Ocp448);
        let fmt = m::QFmt::Fp8;
        let (gm, bytes) = a8::with_cast_table::<Fp8, _>(fmt, |t| a8::dev_cast(&up(&vals).map_err(|_| crate::gpu1to1::core::DevErr::Shape("up"))?, fmt, &t.dev, wf, tf))
            .map_err(|e| format!("cast dense ocp448 {wf}/{tf}: {e:?}"))?;
        let (mb, mr) = m::cast_model_on(fmt, crate::fp8::Fp8Grid::Ocp448, &vals, wf, tf).map_err(|i| format!("ocp448 model refused at {i}"))?;
        eq("dense ocp448 bits", &bytes.iter().map(|&b| b as u32).collect::<Vec<_>>(), &mb.iter().map(|&b| b as u32).collect::<Vec<_>>())?;
        k += eq("dense ocp448 re", &gm.download_u64().map_err(|e| format!("{e}"))?, &mr)?;
    }
    Ok(k)
}

/// Every code the kernel can produce: its exact value goes in, the same code and
/// the table's embedding come out (the embed is arithmetic, no table read).
fn case_cast_codes() -> Result<usize, String> {
    let mut k = 0;
    for fmt in [m::QFmt::Fp8, m::QFmt::Bf16] {
        let mut by_tf: Vec<Vec<(u32, u64)>> = vec![Vec::new(); 63];
        for b in 0..1u32 << fmt.table_bits() {
            let (s, mm, e) = m::unpack_dyadic(fmt, b as u16);
            let nan = match fmt {
                m::QFmt::Fp8 => b & 0x7F == 0x7F,
                m::QFmt::Bf16 => (b >> 7) & 0xFF == 0xFF,
            };
            // BF16 flushes below 2^-14 (e < 113), subnormals included.
            let sub = fmt == m::QFmt::Bf16 && (b >> 7) & 0xFF < 113 && (b & 0x7FFF) != 0;
            if nan || sub || (mm == 0 && b != 0) {
                continue;
            }
            let tf = (-e).clamp(0, 62) as u32;
            let sh = e + tf as i32;
            if mm != 0 && (sh < 0 || ((mm as u128) << sh) >= (1u128 << 62)) {
                continue;
            }
            let mag = if mm == 0 { 0 } else { (mm as u64) << sh };
            let v = m::gl_mul(mag, m::pow2(-(tf as i32)).ok_or("pow2")?);
            by_tf[tf as usize].push((b, if s { m::gl_neg(v) } else { v }));
        }
        for (tf, list) in by_tf.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let vals: Vec<u64> = list.iter().map(|x| x.1).collect();
            let (gm, bytes) = match fmt {
                m::QFmt::Fp8 => a8::with_cast_table::<Fp8, _>(fmt, |t| a8::dev_cast(&up(&vals).map_err(|_| crate::gpu1to1::core::DevErr::Shape("up"))?, fmt, &t.dev, tf as u32, tf as u32)),
                m::QFmt::Bf16 => a8::with_cast_table::<Bf16, _>(fmt, |t| a8::dev_cast(&up(&vals).map_err(|_| crate::gpu1to1::core::DevErr::Shape("up"))?, fmt, &t.dev, tf as u32, tf as u32)),
            }
            .map_err(|e| format!("cast codes {fmt:?} tf {tf}: {e:?}"))?;
            let got: Vec<u32> = match fmt {
                m::QFmt::Fp8 => bytes.iter().map(|&b| b as u32).collect(),
                m::QFmt::Bf16 => bytes.chunks_exact(2).map(|w| w[0] as u32 | (w[1] as u32) << 8).collect(),
            };
            let want: Vec<u32> = list.iter().map(|x| x.0).collect();
            eq(&format!("codes {fmt:?} tf {tf}"), &got, &want)?;
            let re: Vec<u64> = list.iter().map(|x| m::reembed_model(fmt, x.0 as u16)).collect();
            k += eq(&format!("embed {fmt:?} tf {tf}"), &gm.download_u64().map_err(|e| format!("{e}"))?, &re)?;
        }
    }
    Ok(k)
}

fn case_cast_refusal() -> Result<usize, String> {
    let wf = 6u32;
    let inv = m::pow2(-6).unwrap_or(0);
    let bad = m::gl_mul(1 << 62, inv);
    let mut vals = vec![m::gl_mul(5, inv); 300];
    vals[200] = bad;
    vals[37] = m::gl_neg(bad);
    for fmt in [m::QFmt::Fp8, m::QFmt::Bf16] {
        let dev = match fmt {
            m::QFmt::Fp8 => a8::with_cast_table::<Fp8, _>(fmt, |t| a8::dev_cast(&up(&vals).map_err(|_| crate::gpu1to1::core::DevErr::Shape("up"))?, fmt, &t.dev, wf, wf)).map(|_| ()),
            m::QFmt::Bf16 => a8::with_cast_table::<Bf16, _>(fmt, |t| a8::dev_cast(&up(&vals).map_err(|_| crate::gpu1to1::core::DevErr::Shape("up"))?, fmt, &t.dev, wf, wf)).map(|_| ()),
        };
        if dev != Err(crate::gpu1to1::core::DevErr::Shape("cast decode")) {
            return Err(format!("cast refusal {fmt:?}: dev {dev:?}"));
        }
        if m::cast_model(fmt, &vals, wf, wf).map(|_| ()) != Err(37) {
            return Err("cast refusal: model index".into());
        }
    }
    match crate::cast::cast_values_scaled_checked::<B, Fp8>(&gb(&vals), wf, wf) {
        Err(crate::cast::CastError::RoundingViolation { index: 37 }) => Ok(2),
        other => Err(format!("cast refusal pin: {:?}", other.map(|_| ()))),
    }
}

fn case_cast_tables() -> Result<usize, String> {
    let mut k = 0;
    let f8 = a8::with_cast_table::<Fp8, _>(m::QFmt::Fp8, |t| t.dev.download()).map_err(|e| format!("{e:?}"))?;
    let p8: Vec<u64> = (0..256u32).map(|b| to_u64(Fp8::from_bits(b).to_field::<B>())).collect();
    eq("fp8 table dev/model", &gu(&f8), &m::reembed_table_model(m::QFmt::Fp8))?;
    k += eq("fp8 table dev/pin", &gu(&f8), &p8)?;
    let f16 = a8::with_cast_table::<Bf16, _>(m::QFmt::Bf16, |t| t.dev.download()).map_err(|e| format!("{e:?}"))?;
    let p16: Vec<u64> = (0..65536u32).map(|b| to_u64(Bf16::from_bits(b).to_field::<B>())).collect();
    eq("bf16 table dev/model", &gu(&f16), &m::reembed_table_model(m::QFmt::Bf16))?;
    k += eq("bf16 table dev/pin", &gu(&f16), &p16)?;
    Ok(k)
}

// ---------------------------------------------------------------------------
// Pipeline-level runs: the 4 pin ops with A8 on and off.
// ---------------------------------------------------------------------------

struct Inputs {
    scaled: Vec<u64>,
    wcfg: WCfg,
    rope_x: Vec<u64>,
    rope_cfg: crate::rope::RopeConfig,
    num: Vec<i128>,
    den: Vec<u128>,
    cast_v: Vec<u64>,
}

fn inputs() -> Inputs {
    let wcfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let mut r = Lcg(53);
    Inputs {
        scaled: wscores(8, 64, &wcfg, 9, 40, 4),
        wcfg,
        rope_x: (0..8 * 64).map(|_| r.next() % m::P).collect(),
        rope_cfg: crate::rope::RopeConfig::llama(3, 6, 0),
        num: (0..8 * 64).map(|i| (r.next() >> 20) as i128 - (i as i128) * 1000).collect(),
        den: (0..8).map(|i| 1000 + i as u128 * 7).collect(),
        cast_v: cast_vals(6, 7)[..512].to_vec(),
    }
}

type Outs = (Vec<B>, Vec<B>, Vec<crate::resident::attn::ops::RequantCell>, Vec<B>, Vec<Fp8>, Vec<B>, Vec<Bf16>);

fn host(p: &mut GpuPipeline, d: &DeviceResident<B>) -> Vec<B> {
    if d.is_absent() { p.materialize(d) } else { d.host_view().to_vec() }
}

/// The 4 pin ops on one pipeline (5 calls: the cast runs for Fp8 and Bf16).
fn run_ops(lazy: bool, a8_on: bool) -> Outs {
    let i = inputs();
    let mut out = None;
    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::A8, a8_on, || {
        let mut p = GpuPipeline::new();
        p.lazy_mirror = lazy;
        let t = WideExpTables::<B>::new(i.wcfg);
        let s = p.adopt_resident_base(gb(&i.scaled));
        let e = p.wide_exp_resident(&s, &t, &i.wcfg, 8, 64);
        let x = p.adopt_resident_base(gb(&i.rope_x));
        let y = p.rope_resident(&x, &i.rope_cfg, 3, 6);
        let q = p.requant(&i.num, &i.den, 5, 8, 64);
        let c = p.adopt_resident_base(gb(&i.cast_v));
        let (c8, q8) = p.cast_resident_scaled::<Fp8>(&c, 6, 6);
        let (c16, q16) = p.cast_resident_scaled::<Bf16>(&c, 6, 3);
        let (e, y, c8, c16) = (host(&mut p, &e), host(&mut p, &y), host(&mut p, &c8), host(&mut p, &c16));
        out = Some((e, y, q, c8, q8, c16, q16));
    });
    out.unwrap_or_default()
}

fn same(a: &Outs, b: &Outs) -> Result<usize, String> {
    let mut k = eq("wide_exp", &a.0, &b.0)?;
    k += eq("rope", &a.1, &b.1)?;
    k += eq("requant", &a.2, &b.2)?;
    k += eq("cast fp8 re", &a.3, &b.3)?;
    k += eq("cast fp8 q", &a.4, &b.4)?;
    k += eq("cast bf16 re", &a.5, &b.5)?;
    k += eq("cast bf16 q", &a.6, &b.6)?;
    Ok(k)
}

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

fn all_counts() -> [crate::gpu_dispatch::Counts; 3] {
    [counts(a8::KEYS[0]), counts(a8::KEYS[1]), counts(a8::KEYS[2])]
}

/// Expected calls per key in one `run_ops`: wide_exp, rope, cast x2.
const CALLS: [u64; 3] = [1, 1, 2];

fn census_run(lazy: bool) -> Result<usize, String> {
    let pin = run_ops(lazy, false);
    let c0 = all_counts();
    let dev = run_ops(lazy, true);
    let c1 = all_counts();
    for (j, key) in a8::KEYS.iter().enumerate() {
        let (d, f) = (c1[j].device - c0[j].device, c1[j].launch_failed - c0[j].launch_failed);
        if d != CALLS[j] || f != 0 {
            return Err(format!("{key} lazy={lazy}: device +{d} launch_failed +{f}, want +{} +0", CALLS[j]));
        }
    }
    same(&dev, &pin)
}

fn case_census() -> Result<usize, String> {
    census_run(false)
}

fn case_census_lazy() -> Result<usize, String> {
    census_run(true)
}

/// Does a forced fault at `st` reach key `j`? RoPE has no flag, and under lazy
/// no download (its output keeps an empty mirror), except in gate mode.
fn faults(j: usize, st: a8::Stage, lazy: bool) -> bool {
    let no_dl = lazy && !crate::gpu1to1::flags::gate_mode();
    !(j == 1 && (st == a8::Stage::Flag || (st == a8::Stage::Download && no_dl)))
}

#[cfg(feature = "gk_test")]
fn case_fallback() -> Result<usize, String> {
    let pin = run_ops(false, false);
    let mut k = 0;
    for st in [a8::Stage::Upload, a8::Stage::Launch, a8::Stage::Flag, a8::Stage::Download, a8::Stage::Wrap] {
        for lazy in [false, true] {
            let c0 = all_counts();
            a8::fault::set(Some(st));
            let dev = run_ops(lazy, true);
            a8::fault::set(None);
            let c1 = all_counts();
            for (j, key) in a8::KEYS.iter().enumerate() {
                let (d, f) = (c1[j].device - c0[j].device, c1[j].launch_failed - c0[j].launch_failed);
                let want = if faults(j, st, lazy) { (0, CALLS[j]) } else { (CALLS[j], 0) };
                if (d, f) != want {
                    return Err(format!("{key} {st:?} lazy={lazy}: device +{d} launch_failed +{f}, want {want:?}"));
                }
            }
            k += same(&dev, &pin)?;
            if crate::gpu1to1::a8_ffi::clear_error() != 0 {
                return Err(format!("{st:?}: a stale CUDA error after the fallback"));
            }
        }
    }
    Ok(k)
}

#[cfg(feature = "gk_test")]
fn case_stale_error() -> Result<usize, String> {
    let i = inputs();
    let mut res = Err("not run".to_string());
    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::A8, true, || {
        let mut p = GpuPipeline::new();
        let x = p.adopt_resident_base(gb(&i.cast_v));
        a8::fault::set(Some(a8::Stage::Download));
        let q = a8::hook_num_int(&mut p, &x, 6);
        a8::fault::set(None);
        if q.is_some() {
            res = Err("hook answered under a fault".into());
            return;
        }
        // A pin device op right after the fallback must see a clean state.
        let v: Vec<u64> = (1..=1000).collect();
        res = match crate::gpu_ntt::GpuMatrix::register(&v).map(|g| g.download_u64()) {
            Some(Ok(back)) if back == v => Ok(v.len()),
            other => Err(format!("pin device op after fallback: {:?}", other.map(|r| r.map(|b| b.len())))),
        };
    });
    res
}

#[cfg(not(feature = "gk_test"))]
fn case_fallback() -> Result<usize, String> {
    let _ = faults;
    Err("the fault cases need --features gk_test (INTERFACES 13.2)".into())
}

#[cfg(not(feature = "gk_test"))]
fn case_stale_error() -> Result<usize, String> {
    Err("the fault cases need --features gk_test (INTERFACES 13.2)".into())
}

// ---------------------------------------------------------------------------
// The tie, opedge, gather, residual and num_int hooks.
// ---------------------------------------------------------------------------

type E = crate::gpu1to1::core::E;

fn ge(v: &[m::Gl2]) -> Vec<E> {
    let flat: Vec<u64> = v.iter().flat_map(|&(a, b)| [a, b]).collect();
    crate::backend::conv_ext_from_u64(&flat)
}
fn ue(v: &[E]) -> Vec<m::Gl2> {
    v.iter().map(|e| (to_u64(e.c0), to_u64(e.c1))).collect()
}
fn rand_e(r: &mut Lcg, n: usize) -> Vec<m::Gl2> {
    (0..n).map(|_| (r.next() % m::P, r.next() % m::P)).collect()
}

fn case_r4_tie() -> Result<usize, String> {
    let mut r = Lcg(71);
    let mut k = 0;
    for (s, nv) in [(1usize, 1usize), (2, 3), (8, 6), (16, 10), (128, 12), (3, 17)] {
        let v = 1usize << nv;
        let lg: Vec<u64> = (0..s * v).map(|i| match i % 11 { 0 => m::P - 1, 1 => 0, _ => r.next() % m::P }).collect();
        let rv = rand_e(&mut r, nv);
        let (lb, pt) = (gb(&lg), ge(&rv));
        let dev = a8::dev_tie(&lb, &pt, s, v).map_err(|e| format!("tie dev {e:?}"))?;
        let model = m::tie_model(&lg, &rv, s, v).ok_or("tie model refused")?;
        let pin: Vec<E> =
            (0..s).map(|i| zkml_reduction::sumcheck_ext::eval_base_at_ext(&lb[i * v..(i + 1) * v], &pt)).collect();
        k += eq("tie dev/model", &ue(&dev), &model)?;
        k += eq("tie dev/pin", &dev, &pin)?;
    }
    Ok(k)
}

fn fp8s(r: &mut Lcg, n: usize, top: bool) -> Vec<Fp8> {
    (0..n).map(|i| Fp8::from_bits(if top && i % 3 == 0 { 0x7F } else { (r.next() & 0xFF) as u32 })).collect()
}

/// The pin's `operand_reading` meets `0 <= e < 128` and its row sums fit u128.
fn pin_opedge_defined(q: &[Fp8], fr: &[u32], block: usize, tf: u32, of: u32, contract: usize) -> bool {
    let mut l1 = 0u128;
    for (i, t) in q.iter().enumerate() {
        let (_, mag, k) = t.dyadic();
        if mag != 0 {
            let e = of as i64 + k as i64 - (tf as i64 - fr[i / block] as i64);
            let Some(v) = (0..128).contains(&e).then(|| l1.checked_add((mag as u128) << e)).flatten() else { return false };
            l1 = v;
        }
        if contract > 0 && (i + 1) % contract == 0 {
            l1 = 0;
        }
    }
    true
}

fn case_r4_opedge() -> Result<usize, String> {
    let mut r = Lcg(73);
    let mut k = 0;
    // (n, block, contract, tensor_frac, operand_frac): partial rows, one row,
    // e <= 0, e >= 128 (masked shift), wrapping row sums, n = one element.
    let shapes = [
        (4096usize, 128usize, 512usize, 20u32, 12u32),
        (1000, 7, 33, 9, 30),
        (900, 9, 0, 5, 140),
        (640, 4, 8, 0, 250),
        (777, 64, 100, 40, 0),
        (8192, 128, 8192, 30, 126),
        (1, 1, 1, 3, 3),
    ];
    for (n, block, contract, tf, of) in shapes {
        for top in [false, true] {
            let q = fp8s(&mut r, n, top);
            let fr: Vec<u32> = (0..n.div_ceil(block)).map(|_| (r.next() % 40) as u32).collect();
            let bits: Vec<u8> = q.iter().map(|t| t.to_bits() as u8).collect();
            let dev = a8::dev_opedge(&q, &fr, block, tf, of, contract).map_err(|e| format!("opedge dev {e:?}"))?;
            let model = m::opedge_model(&bits, &fr, block, tf, of, contract).ok_or("opedge model refused")?;
            k += eq("opedge dev/model", &[(dev.max_mag, dev.row_l1)], &[model])?;
            if pin_opedge_defined(&q, &fr, block, tf, of, contract) {
                let pin = crate::resident::mlp::sound::operand_reading(&q, &fr, block, tf, of, contract);
                k += eq("opedge dev/pin", &[dev], &[pin])?;
            }
        }
    }
    // All zero: both readings 0.
    let z = vec![Fp8::from_bits(0); 300];
    let dev = a8::dev_opedge(&z, &[0; 3], 100, 5, 5, 10).map_err(|e| format!("opedge zero {e:?}"))?;
    k += eq("opedge zero", &[dev], &[crate::resident::mlp::sound::operand_reading(&z, &[0; 3], 100, 5, 5, 10)])?;
    Ok(k)
}

fn case_r4_gather() -> Result<usize, String> {
    let mut r = Lcg(79);
    let mut k = 0;
    for (ns, nv, kind) in [(1usize, 2usize, 0u32), (3, 4, 1), (7, 17, 0), (12, 17, 2), (5, 5, 3)] {
        let v = 1usize << nv;
        let ids: Vec<usize> = (0..1usize << ns)
            .map(|i| match kind {
                1 => v - 1,
                2 => i % 3,
                3 => (i * 7) % v,
                _ => r.next() as usize % v,
            })
            .collect();
        let ri = rand_e(&mut r, ns);
        let pt = ge(&ri);
        let (gm, f) = a8::dev_gather(&ids, &pt, nv).map_err(|e| format!("gather dev {e:?}"))?;
        let back = gm.download_u64().map_err(|rc| format!("gather handle download rc {rc}"))?;
        let model = m::gather_model(&ids, &ri, nv).ok_or("gather model refused")?;
        let eqw = crate::resident::reduce::eq_weights_ext(&pt);
        let pin = zkml_reduction::embed_scatter::gather_operand(&ids, &eqw, nv);
        k += eq("gather dev/model", &ue(&f), &model)?;
        k += eq("gather dev/pin", &f, &pin)?;
        k += eq("gather handle/mirror", &crate::backend::conv_ext_from_u64(&back), &f)?;
    }
    // The hook: a resident ext operand whose handle the sum-check reads.
    let mut p = GpuPipeline::new();
    let ids: Vec<usize> = (0..16).map(|i| (i * 5) % 32).collect();
    let pt = ge(&rand_e(&mut r, 4));
    let d = a8::hook_gather(&mut p, &ids, &pt, 5).ok_or("hook_gather declined")?;
    let pin = zkml_reduction::embed_scatter::gather_operand(&ids, &crate::resident::reduce::eq_weights_ext(&pt), 5);
    let up = p.upload_ext(&pin);
    if !d.on_device() || d.len() != up.len() || d.is_absent() {
        return Err(format!("gather resident: on_device {} len {} absent {}", d.on_device(), d.len(), d.is_absent()));
    }
    let g = p.upload_ext(&ge(&rand_e(&mut r, 32)));
    let mut t1 = crate::transcript::Transcript::new(b"a8-r4-gather");
    let mut t2 = crate::transcript::Transcript::new(b"a8-r4-gather");
    let a = p.sumcheck_resident(&d, &g, &mut t1);
    let b = p.sumcheck_resident(&up, &g, &mut t2);
    if (a.claimed_sum, a.point.clone(), a.f_final, a.g_final) != (b.claimed_sum, b.point.clone(), b.f_final, b.g_final)
        || t1.digest() != t2.digest()
    {
        return Err("gather: sum-check on the twin operand differs from the pin upload".into());
    }
    Ok(k + 1)
}

fn case_r4_residual() -> Result<usize, String> {
    let mut r = Lcg(83);
    let mut k = 0;
    for n in [1usize, 255, 256, 257, 4096, 100_000] {
        let a: Vec<u64> = (0..n).map(|i| if i % 9 == 0 { m::P - 1 } else { r.next() % m::P }).collect();
        let b: Vec<u64> = (0..n).map(|i| if i % 9 == 0 { m::P - 1 - (i as u64 % 3) } else { r.next() % m::P }).collect();
        let (da, db) = (up(&a)?, up(&b)?);
        let gm = a8::dev_add(&da, &db).map_err(|e| format!("add dev {e:?}"))?;
        let dev = gm.download_u64().map_err(|rc| format!("add download rc {rc}"))?;
        let model = m::residual_model(&a, &b).ok_or("residual model refused")?;
        let pin: Vec<u64> = gb(&a).iter().zip(&gb(&b)).map(|(&x, &y)| to_u64(x + y)).collect();
        k += eq("residual dev/model", &dev, &model)?;
        k += eq("residual dev/pin", &dev, &pin)?;
        // Both hooks on a pipeline, with the pin's own resident input.
        let mut p = GpuPipeline::new();
        let x = p.adopt_resident_base(gb(&a));
        let y = p.adopt_resident_base(gb(&b));
        let d = a8::hook_residual(&mut p, &x, &gb(&b)).ok_or("hook_residual declined")?;
        if d.is_absent() || !d.on_device() {
            return Err("hook_residual: output must keep its mirror and handle".into());
        }
        k += eq("hook_residual mirror", &gu(d.host_view()), &pin)?;
        let back = p.materialize(&d);
        k += eq("hook_residual materialize", &gu(&back), &pin)?;
        drop(y);
    }
    Ok(k)
}

/// Field values that decode at `frac` to the integers `n`.
fn enc_ints(n: &[i128], frac: u32) -> Vec<u64> {
    let inv = m::pow2(-(frac as i32)).unwrap_or(0);
    n.iter()
        .map(|&x| {
            let mag = m::gl_mul(x.unsigned_abs() as u64 % m::P, inv);
            if x < 0 { m::gl_neg(mag) } else { mag }
        })
        .collect()
}

fn case_r4_num_int() -> Result<usize, String> {
    let mut r = Lcg(89);
    let mut k = 0;
    for frac in [0u32, 1, 9, 31, 62] {
        for n in [1usize, 300, 70_000] {
            let ints: Vec<i128> = (0..n)
                .map(|i| match i % 13 {
                    0 => (1 << 62) - 1,
                    1 => -((1 << 62) - 1),
                    2 => 0,
                    3 => -1,
                    _ => (r.next() >> 2) as i128 - (1 << 61),
                })
                .collect();
            let v = enc_ints(&ints, frac);
            let dv = up(&v)?;
            let dev = a8::dev_num_int(&dv, frac).map_err(|e| format!("num_int dev {e:?}"))?;
            let model = m::num_int_model(&v, frac).map_err(|i| format!("num_int model refused {i}"))?;
            k += eq("num_int dev/model", &dev, &model)?;
            k += eq("num_int dev/ints", &dev, &ints)?;
            let mut p = GpuPipeline::new();
            let x = p.adopt_resident_base(gb(&v));
            let h = a8::hook_num_int(&mut p, &x, frac).ok_or("hook_num_int declined")?;
            k += eq("hook_num_int", &h, &ints)?;
        }
    }
    Ok(k)
}

/// Best of 3 wall times of `f`, in ms.
fn best_ms(mut f: impl FnMut()) -> f64 {
    (0..3)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// Bench (`A8_BENCH=1`; not timing of record): each slow-candidate twin's
/// hook against the whole pin body at its site, per size. Off: 0 elements.
fn case_r4_bench() -> Result<usize, String> {
    if std::env::var("A8_BENCH").ok().as_deref() != Some("1") {
        return Ok(0);
    }
    use rayon::prelude::*;
    let mut r = Lcg(97);
    let mut k = 0;
    for lg in [12u32, 16, 20, 22, 24] {
        let n = 1usize << lg;
        let mut p = GpuPipeline::new();
        let ints: Vec<i128> = (0..n).map(|_| (r.next() >> 2) as i128 - (1 << 61)).collect();
        let x = p.adopt_resident_base(gb(&enc_ints(&ints, 9)));
        let pin = best_ms(|| {
            let v = p.materialize(&x);
            drop(crate::resident::model::faithful_inference::dyadic_ints(&v, 9, "bench"))
        });
        let dev = best_ms(|| drop(a8::hook_num_int(&mut p, &x, 9)));
        eprintln!("[A8-BENCH] num_int n=2^{lg} pin_ms={pin:.3} hook_ms={dev:.3}");
        let attn = gb(&(0..n).map(|_| r.next() % m::P).collect::<Vec<_>>());
        let pin = best_ms(|| {
            let xv = p.materialize(&x);
            let w: Vec<B> = (0..n).map(|i| xv[i] + attn[i]).collect();
            drop(p.adopt_resident_base(w))
        });
        let dev = best_ms(|| drop(a8::hook_residual(&mut p, &x, &attn)));
        eprintln!("[A8-BENCH] residual n=2^{lg} pin_ms={pin:.3} hook_ms={dev:.3}");
        k += 2;
    }
    for (s, nv) in [(128usize, 17usize), (1024, 17), (2048, 17)] {
        let v = 1usize << nv;
        let lgt = gb(&(0..s * v).map(|_| r.next() % m::P).collect::<Vec<_>>());
        let rv = ge(&rand_e(&mut r, nv));
        let p = GpuPipeline::new();
        let pin = best_ms(|| {
            let g: Vec<E> = (0..s)
                .into_par_iter()
                .map(|i| zkml_reduction::sumcheck_ext::eval_base_at_ext(&lgt[i * v..(i + 1) * v], &rv))
                .collect();
            drop(g)
        });
        let dev = best_ms(|| drop(a8::hook_tie(&p, &lgt, &rv, s, v)));
        eprintln!("[A8-BENCH] tie s={s} vocab=2^{nv} pin_ms={pin:.3} hook_ms={dev:.3}");
        k += 1;
    }
    Ok(k)
}

/// Limits: each hook declines just outside its range (no census record,
/// the pin body runs) and answers the pin value at the edge inside it.
fn case_r4_cutoff() -> Result<usize, String> {
    a8::cut::no_cutoff(false);
    let mut r = Lcg(101);
    let mut k = 0;
    let mut p = GpuPipeline::new();
    let quiet = |key: &str, what: &str, got: bool, c0: crate::gpu_dispatch::Counts| -> Result<usize, String> {
        if got || counts(key) != c0 {
            return Err(format!("{what}: the hook must decline with no census record"));
        }
        Ok(1)
    };
    let edge = |n: usize, r: &mut Lcg| gb(&(0..n).map(|_| r.next() % m::P).collect::<Vec<_>>());
    let n = a8::RESIDUAL_MIN;
    let (a, b) = (edge(n, &mut r), edge(n, &mut r));
    let x = p.adopt_resident_base(a.clone());
    let c0 = counts("sub.1to1.a8.residual");
    let x1 = p.adopt_resident_base(a[..n - 1].to_vec());
    let got = a8::hook_residual(&mut p, &x1, &b[..n - 1]).is_some();
    k += quiet("sub.1to1.a8.residual", "residual n = min - 1", got, c0)?;
    let d = a8::hook_residual(&mut p, &x, &b).ok_or("residual n = min declined")?;
    let pin: Vec<B> = a.iter().zip(&b).map(|(&u, &v)| u + v).collect();
    k += eq("residual at min", &d.host_view()[..], &pin)?;
    let n = a8::NUM_INT_MAX;
    let ints: Vec<i128> = (0..n + 1).map(|_| (r.next() >> 2) as i128 - (1 << 61)).collect();
    let v = gb(&enc_ints(&ints, 9));
    let x = p.adopt_resident_base(v[..n].to_vec());
    let h = a8::hook_num_int(&mut p, &x, 9).ok_or("num_int n = max declined")?;
    k += eq("num_int at max", &h, &ints[..n])?;
    let x1 = p.adopt_resident_base(v);
    let c0 = counts("sub.1to1.a8.num_int");
    let got = a8::hook_num_int(&mut p, &x1, 9).is_some();
    k += quiet("sub.1to1.a8.num_int", "num_int n = max + 1", got, c0)?;
    let v = a8::TIE_MIN;
    let lg = edge(v, &mut r);
    let rv = ge(&rand_e(&mut r, 27));
    let c0 = counts("sub.1to1.a8.tie");
    let got = a8::hook_tie(&p, &lg[..v / 2], &rv[..26], 1, v / 2).is_some();
    k += quiet("sub.1to1.a8.tie", "tie n = min / 2", got, c0)?;
    let g = a8::hook_tie(&p, &lg, &rv, 1, v).ok_or("tie n = min declined")?;
    k += eq("tie at min", &g, &[zkml_reduction::sumcheck_ext::eval_base_at_ext(&lg, &rv)])?;
    Ok(k)
}

/// Each twin refuses what the pin refuses (or cannot index): `Err`, never a value.
fn case_r4_refusals() -> Result<usize, String> {
    let mut k = 0;
    let mut want_err = |what: &str, ok: bool| -> Result<(), String> {
        k += 1;
        if ok { Err(format!("{what}: the twin answered an input it must refuse")) } else { Ok(()) }
    };
    let pt = ge(&[(3, 4), (5, 6)]);
    want_err("tie r_v length", a8::dev_tie(&gb(&[1; 16]), &pt, 2, 8).is_ok())?;
    want_err("tie logits length", a8::dev_tie(&gb(&[1; 15]), &pt, 4, 4).is_ok())?;
    let q = vec![Fp8::from_bits(0x40); 10];
    want_err("opedge block 0", a8::dev_opedge(&q, &[1; 10], 0, 1, 1, 2).is_ok())?;
    want_err("opedge fracs short", a8::dev_opedge(&q, &[1; 2], 4, 1, 1, 2).is_ok())?;
    let bad = vec![Fp8 { sign: false, exp: 16, mantissa: 0 }; 4];
    want_err("opedge fp8 exp 16", a8::dev_opedge(&bad, &[1; 4], 1, 1, 1, 2).is_ok())?;
    want_err("opedge empty", a8::dev_opedge(&[], &[], 1, 1, 1, 2).is_ok())?;
    want_err("gather id = vocab", a8::dev_gather(&[0, 4], &ge(&[(2, 0)]), 2).is_ok())?;
    want_err("gather ids not 2^len(r)", a8::dev_gather(&[0, 1, 2], &ge(&[(2, 0)]), 2).is_ok())?;
    let (a, b) = (up(&[1, 2, 3])?, up(&[1, 2])?);
    want_err("add lengths", a8::dev_add(&a, &b).is_ok())?;
    // num_int: the lowest index at the 62-bit cap is refused, at any frac.
    for frac in [0u32, 7] {
        let mut v = enc_ints(&[5, -5, 9], frac);
        v.push(enc_ints(&[1 << 62], frac)[0]);
        let dv = up(&v)?;
        want_err("num_int 2^62", a8::dev_num_int(&dv, frac).is_ok())?;
        if m::num_int_model(&v, frac) != Err(3) {
            return Err(format!("num_int model: want Err(3) at frac {frac}"));
        }
    }
    Ok(k)
}

fn r4_counts() -> Vec<crate::gpu_dispatch::Counts> {
    a8::R4_KEYS.iter().map(|k| counts(k)).collect()
}

/// One call of every tie, opedge, gather, residual and num_int hook.
/// `Some` flags per key.
fn r4_calls(p: &mut GpuPipeline) -> [bool; 5] {
    let mut r = Lcg(97);
    let lg = gb(&(0..4 * 64).map(|_| r.next() % m::P).collect::<Vec<_>>());
    let pt = ge(&rand_e(&mut r, 6));
    let tie = a8::hook_tie(p, &lg, &pt, 4, 64).is_some();
    let q = fp8s(&mut r, 512, true);
    let op = a8::hook_opedge(&q, &[3; 8], 64, 10, 12, 128).is_some();
    let ids: Vec<usize> = (0..8).map(|i| i * 3).collect();
    let ga = a8::hook_gather(p, &ids, &ge(&rand_e(&mut r, 3)), 5).is_some();
    let a = gb(&(0..1000).map(|_| r.next() % m::P).collect::<Vec<_>>());
    let x = p.adopt_resident_base(a.clone());
    let re = a8::hook_residual(p, &x, &a).is_some();
    let v = p.adopt_resident_base(gb(&enc_ints(&[7, -7, 0, 99], 3)));
    let ni = a8::hook_num_int(p, &v, 3).is_some();
    [tie, op, ga, re, ni]
}

fn case_r4_census() -> Result<usize, String> {
    for lazy in [false, true] {
        let c0 = r4_counts();
        let mut p = GpuPipeline::new();
        p.lazy_mirror = lazy;
        let got = r4_calls(&mut p);
        let c1 = r4_counts();
        if got != [true; 5] {
            return Err(format!("lazy={lazy}: a hook declined: {got:?}"));
        }
        for (j, key) in a8::R4_KEYS.iter().enumerate() {
            let (d, f) = (c1[j].device - c0[j].device, c1[j].launch_failed - c0[j].launch_failed);
            let want = 1;
            if d != want || f != 0 {
                return Err(format!("{key} lazy={lazy}: device +{d} launch_failed +{f}, want +{want} +0"));
            }
        }
    }
    Ok(a8::R4_KEYS.len())
}

#[cfg(feature = "gk_test")]
fn case_r4_fallback() -> Result<usize, String> {
    use a8::Stage::*;
    // The stages each twin passes through (others leave it on the device).
    let reach: [&[a8::Stage]; 5] = [
        &[Upload, Launch, Download],
        &[Upload, Launch, Download],
        &[Upload, Launch, Wrap, Download],
        &[Upload, Launch, Wrap, Download],
        &[Upload, Launch, Flag, Download],
    ];
    let mut k = 0;
    for st in [Upload, Launch, Flag, Download, Wrap] {
        let mut p = GpuPipeline::new();
        a8::fault::set(Some(st));
        let got = r4_calls(&mut p);
        a8::fault::set(None);
        for (j, ok) in got.iter().enumerate() {
            let want = !reach[j].contains(&st);
            if *ok != want {
                return Err(format!("hook {j} at {st:?}: answered {ok}, want {want}"));
            }
            k += 1;
        }
        if crate::gpu1to1::a8_ffi::clear_error() != 0 {
            return Err(format!("{st:?}: a stale CUDA error after the r4 fallback"));
        }
    }
    Ok(k)
}

#[cfg(not(feature = "gk_test"))]
fn case_r4_fallback() -> Result<usize, String> {
    Err("the fault cases need --features gk_test (INTERFACES 13.2)".into())
}

fn run_table(name: &str, t: &[Case]) {
    assert!(!t.is_empty(), "a8: no {name} cases");
    let mut fails = Vec::new();
    for (case, f) in t {
        let t0 = std::time::Instant::now();
        // Cases test the twins; `r4_cutoff` turns the cutoff limits back on.
        a8::cut::no_cutoff(true);
        let res = f();
        a8::cut::no_cutoff(false);
        match res {
            Ok(k) => eprintln!("[A8-GK] {name} {case} ok elements={k} {:.2}s", t0.elapsed().as_secs_f64()),
            Err(e) => {
                eprintln!("[A8-GK] {name} {case} FAIL {e}");
                fails.push(format!("{case}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "a8 {name}: {} failed: {fails:?}", fails.len());
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a8_gk_edges() {
    run_table("edges", CASES);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a8_gk_fallback() {
    run_table("fallback", FALLBACK);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a8_census_fires() {
    run_table("census", CENSUS);
}
