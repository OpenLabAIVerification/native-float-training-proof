#![cfg(test)]
//! Device tests of the cf wide exp; no field type, so both lib builds run them.

use crate::gpu1to1::a8;
use crate::gpu1to1::core::B;
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::DevView;
use crate::gpu1to1::model::a8 as m;
use crate::gpu1to1::wexp_cf::cf_refusal;
use crate::gpu_ref_models::to_u64;
use crate::wide_exp::{WideExpConfig as WCfg, WideExpTables};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

fn gb(v: &[u64]) -> Vec<B> {
    v.iter().map(|&x| B::from(x)).collect()
}

fn up(v: &[u64]) -> Result<DevView<B>, String> {
    Ok(DevBuf::<B>::upload_on(&gb(v), Class::Work, Stream::main()).map_err(|e| format!("upload {e:?}"))?.view())
}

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

/// The host form: the max, delta = max - score, the digit chain.
fn pin(s: &[u64], rows: usize, cols: usize, c: &WCfg, t: &WideExpTables<B>) -> Vec<u64> {
    let g = gb(s);
    let mut out = Vec::with_capacity(s.len());
    for i in 0..rows {
        let (_m, d) = crate::wide_exp::score_deltas(&g[i * cols..(i + 1) * cols], c);
        out.extend(d.into_iter().map(|d| to_u64(B::from(t.exp_fixed_from_delta(d)))));
    }
    out
}

/// Scores at `frac`: `span` random bits, mixed signs, plus the classes.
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

fn flat_of(c: &WCfg) -> Result<(WideExpTables<B>, Vec<u64>), String> {
    let t = WideExpTables::<B>::new(*c);
    let flat = a8::flat_tables(&t).map_err(|e| format!("flat {e:?}"))?;
    Ok((t, flat))
}

fn run(s: &[u64], rows: usize, cols: usize, c: &WCfg, flat: &[u64], cf: bool, cut: Option<(usize, u32)>) -> Result<Vec<u64>, String> {
    let gm = a8::dev_wide_exp_form(&up(s)?, flat, mw(c), mw(c), rows, cols, cf, cut)
        .map_err(|e| format!("cf={cf} {c:?} {rows}x{cols} {e:?}"))?;
    gm.download_u64().map_err(|e| format!("download {e}"))
}

/// The launches of the 2 entry points of a8_wexp.cu since `base`, as the line the sanitizer set reads; the test fails on a wrong count.
fn san_pass(name: &str, base: (u32, u32), want: (u32, u32)) {
    let now = a8::wexp_launches();
    let got = (now.0 - base.0, now.1 - base.1);
    eprintln!("WEXP_SAN_PASS test={name} gather={} cf={}", got.0, got.1);
    assert_eq!(got, want, "{name}: launches of (gather, cf)");
}

fn first_diff(what: &str, a: &[u64], b: &[u64]) -> Result<usize, String> {
    if a.len() != b.len() {
        return Err(format!("{what}: len {} vs {}", a.len(), b.len()));
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Err(format!("{what}: first diff at {i}: {} vs {}", a[i], b[i])),
        None => Ok(a.len()),
    }
}

/// Gather and cf kernels equal the host form; a wide span gives mostly zeros.
#[test]
fn wexp_cf_equals_the_host_form() {
    let mut k = 0usize;
    let mut nonzero = 0usize;
    let (mut gather_cases, mut cf_cases, mut refused) = (0usize, 0usize, 0usize);
    for c in wcfgs() {
        let (t, flat) = flat_of(&c).expect("tables");
        let why = cf_refusal(&flat, c.num_digits, c.digit_bits);
        let cap = c.num_digits * c.digit_bits;
        let wide = if cap < 64 { cap - 2 } else { 40 };
        for span in [wide, wide.min(24)] {
            for (rows, cols) in [(1usize, 1usize), (1, 128), (5, 7), (128, 128), (3, 1000), (4, 4096)] {
                for class in 0..5 {
                    let s = wscores(rows, cols, &c, (rows * 31 + cols) as u64 + class as u64 + span as u64, span, class);
                    let want = pin(&s, rows, cols, &c, &t);
                    nonzero += want.iter().filter(|&&v| v != 0).count();
                    let got = run(&s, rows, cols, &c, &flat, false, None).expect("gather");
                    k += first_diff(&format!("gather {c:?} {rows}x{cols} class {class} span {span}"), &got, &want).expect("equal");
                    gather_cases += 1;
                    match why {
                        None => {
                            let got = run(&s, rows, cols, &c, &flat, true, None).expect("cf");
                            k += first_diff(&format!("cf {c:?} {rows}x{cols} class {class} span {span}"), &got, &want).expect("equal");
                            cf_cases += 1;
                        }
                        Some(w) => {
                            let e = run(&s, rows, cols, &c, &flat, true, None).expect_err("a table the kernel cannot take");
                            assert!(e.contains(w), "{c:?}: want {w}, got {e}");
                            refused += 1;
                        }
                    }
                }
            }
        }
        if cap >= 64 {
            // The centred sign flip, and values that are not dyadic at frac.
            let mut r = Lcg(47);
            let mut s = vec![(m::P - 1) / 2 - 1, (m::P - 1) / 2, (m::P + 1) / 2, (m::P + 1) / 2 + 1, 0, 1, m::P - 1, 3];
            s.extend((0..8).map(|_| r.next() % m::P));
            let want = pin(&s, 2, 8, &c, &t);
            for cf in [false, true] {
                if cf && why.is_some() {
                    continue;
                }
                let got = run(&s, 2, 8, &c, &flat, cf, None).expect("run");
                k += first_diff(&format!("sign flip cf={cf}"), &got, &want).expect("equal");
                if cf {
                    cf_cases += 1;
                } else {
                    gather_cases += 1;
                }
            }
        }
    }
    eprintln!("WEXP_CF_PASS elements={k} nonzero={nonzero} gather_cases={gather_cases} cf_cases={cf_cases} refused={refused}");
    assert!(k > 100_000 && nonzero > 500_000 && cf_cases > 0 && refused > 0, "the case set ran: {k} {nonzero} {cf_cases} {refused}");
}

/// The same equalities on small shapes: the body of the sanitizer set (compute-sanitizer runs it in seconds).
#[test]
fn wexp_cf_small_shapes_for_the_sanitizer() {
    let base = a8::wexp_launches();
    let (mut cases, mut nonzero) = (0usize, 0usize);
    for c in wcfgs().into_iter().take(3) {
        let (t, flat) = flat_of(&c).expect("tables");
        if cf_refusal(&flat, c.num_digits, c.digit_bits).is_some() {
            continue;
        }
        let cap = c.num_digits * c.digit_bits;
        let span = if cap < 64 { cap - 2 } else { 40 };
        for (rows, cols) in [(1usize, 1usize), (2, 17), (3, 128)] {
            for class in 0..5 {
                let s = wscores(rows, cols, &c, (rows * 13 + cols) as u64 + class as u64, span, class);
                let want = pin(&s, rows, cols, &c, &t);
                nonzero += want.iter().filter(|&&v| v != 0).count();
                for cf in [false, true] {
                    let got = run(&s, rows, cols, &c, &flat, cf, None).expect("run");
                    first_diff(&format!("cf={cf} {c:?} {rows}x{cols} class {class}"), &got, &want).expect("equal");
                    cases += 1;
                }
            }
        }
    }
    assert!(cases >= 30 && nonzero > 50, "the small case set ran: {cases} {nonzero}");
    san_pass("cf_small_shapes_for_the_sanitizer", base, (45, 45));
}

/// Control: a cut prefix (on group borders) must change the output.
#[test]
fn wexp_cf_cut_prefix_changes_the_output() {
    let base = a8::wexp_launches();
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (8usize, 4096usize);
    let s = wscores(rows, cols, &c, 77, 24, 0);
    let want = pin(&s, rows, cols, &c, &t);
    assert!(want.iter().filter(|&&v| v != 0).count() * 2 > want.len(), "the control needs mostly nonzero outputs");
    assert!(run(&s, rows, cols, &c, &flat, true, None).expect("run") == want, "the uncut kernel equals the host form");
    for cut in [(3usize, 1u32), (1, 128), (2, 240), (0, 224)] {
        let got = run(&s, rows, cols, &c, &flat, true, Some(cut)).expect("run");
        let n = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert!(n > 0, "cut {cut:?}: the output must differ");
        eprintln!("WEXP_CF_CONTROL cut={cut:?} differing={n}");
    }
    san_pass("cf_cut_prefix_changes_the_output", base, (0, 5));
}

/// A delta over the capacity is refused by both kernels; the edge passes.
#[test]
fn wexp_cf_capacity_is_refused_by_both_kernels() {
    let base = a8::wexp_launches();
    let c = WCfg { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 };
    let (_t, flat) = flat_of(&c).expect("tables");
    let inv = m::pow2(-16).unwrap_or(0);
    let edge = vec![0u64, m::gl_neg(m::gl_mul((1 << 32) - 1, inv))];
    let over = vec![0u64, m::gl_neg(m::gl_mul(1 << 32, inv)), 5];
    for cf in [false, true] {
        assert!(run(&edge, 1, 2, &c, &flat, cf, None).is_ok(), "cf={cf}: the edge passes");
        let e = run(&over, 1, 3, &c, &flat, cf, None).expect_err("over the capacity");
        assert!(e.contains("delta capacity"), "cf={cf}: {e}");
        assert!(!e.contains(&format!("{}", over[1])), "the text carries no score value: {e}");
    }
    san_pass("cf_capacity_is_refused_by_both_kernels", base, (2, 2));
}

/// A table cf cannot take is refused by name; the gather kernel runs it.
#[test]
fn wexp_cf_refuses_tables_it_cannot_take_by_name() {
    let cases = [
        (WCfg { digit_bits: 8, num_digits: 8, frac_bits: 20, out_frac_bits: 48 }, "entry width"),
        (WCfg { digit_bits: 8, num_digits: 5, frac_bits: 16, out_frac_bits: 30 }, "digit count"),
        (WCfg { digit_bits: 3, num_digits: 8, frac_bits: 12, out_frac_bits: 30 }, "digit width"),
    ];
    for (c, what) in cases {
        let (t, flat) = flat_of(&c).expect("tables");
        let cap = c.num_digits * c.digit_bits;
        let s = wscores(2, 8, &c, 5, if cap < 64 { cap - 2 } else { 40 }, 0);
        let e = run(&s, 2, 8, &c, &flat, true, None).expect_err("refused");
        assert!(e.contains(what) && e.contains("wide-exp cf"), "{c:?}: want {what}, got {e}");
        let got = run(&s, 2, 8, &c, &flat, false, None).expect("the gather kernel runs it");
        first_diff(&format!("gather {c:?}"), &got, &pin(&s, 2, 8, &c, &t)).expect("equal");
    }
}

/// R-SC3: the output reads zero after the free (the scrub hook reads it back).
#[test]
fn wexp_cf_output_is_scrubbed_at_free() {
    let base = a8::wexp_launches();
    use crate::gpu_ntt::SCRUB_READBACK;
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (_t, flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (8usize, 64usize);
    let s = wscores(rows, cols, &c, 9, 24, 0);
    let gm = a8::dev_wide_exp_form(&up(&s).expect("upload"), &flat, mw(&c), mw(&c), rows, cols, true, None).expect("launch");
    let live = gm.download_u64().expect("download");
    assert!(live.iter().any(|&v| v != 0), "the output is all zero before the drop");
    SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
    drop(gm);
    let back = SCRUB_READBACK.with(|c| c.borrow_mut().take()).expect("scrub hook did not run: buffer not Secret");
    assert!(back.len() == rows * cols && back.iter().all(|&v| v == 0), "the freed block is not zero");
    san_pass("cf_output_is_scrubbed_at_free", base, (0, 1));
}

/// By hand under nsys (--ignored): both kernels at 4096 x 4096, N launches.
#[test]
#[ignore = "timing: run by hand under nsys"]
fn wexp_cf_time_4096() {
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, flat) = flat_of(&c).expect("tables");
    let s = wscores(4096, 4096, &c, 4096, 24, 0);
    let want = pin(&s, 4096, 4096, &c, &t);
    assert!(want.iter().filter(|&&v| v != 0).count() * 2 > want.len(), "mostly nonzero outputs");
    let view = up(&s).expect("upload");
    let n: usize = std::env::var("WEXP_CF_N").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    for cf in [false, true] {
        let launch = || a8::dev_wide_exp_form(&view, &flat, mw(&c), mw(&c), 4096, 4096, cf, None).expect("launch");
        let first = launch().download_u64().expect("download");
        first_diff(&format!("cf={cf} 4096x4096"), &first, &want).expect("equal on 4096 x 4096");
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            drop(launch());
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        eprintln!("[WEXP-CF-TIME] cf={} n={n} wall_ms_per_launch={ms:.3} (wall incl. malloc, scrub; kernel time: nsys)", cf as u8);
    }
}

/// The lazy exp: a host read of it is counted with its origin; the same read of another lazy buffer says `other`.
#[test]
fn wexp_lazy_exp_host_read_is_counted_with_its_origin() {
    let base = a8::wexp_launches();
    use crate::gpu_pipeline::GpuPipeline;
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (8usize, 64usize);
    let s = wscores(rows, cols, &c, 11, 24, 0);
    let mut p = GpuPipeline::new();
    let sd = p.adopt_resident_base(gb(&s));
    let r = a8::wide_exp_twin(&mut p, &sd, &t, &c, rows, cols, true).expect("twin");
    let loc = std::panic::Location::caller();
    let line = p.lazy_read_line(&r, loc, true).expect("a host read of the lazy exp is counted");
    assert!(line.starts_with("[LAZY-HOSTREAD] site=") && line.contains("origin=exp"), "{line}");
    assert!(line.contains(&format!("bytes={}", rows * cols * 8)), "{line}");
    eprintln!("[WEXP-LAZY-LINE] {line}");
    assert!(p.lazy_read_line(&r, loc, false).is_none(), "no line without hiding");
    // The planted read: it copies the exp to the host (the copy the line exists to show) and is right.
    let got: Vec<u64> = p.materialize(&r).iter().map(|&v| to_u64(v)).collect();
    first_diff("lazy exp read back", &got, &pin(&s, rows, cols, &c, &t)).expect("equal");
    let gm = a8::dev_wide_exp_form(&up(&s).expect("upload"), &flat, mw(&c), mw(&c), rows, cols, false, None).expect("launch");
    let other = p.adopt_device(gm, Vec::new(), true);
    let l2 = p.lazy_read_line(&other, loc, true).expect("counted");
    assert!(l2.contains("origin=other"), "{l2}");
    let eager = p.adopt_resident_base(gb(&s));
    assert!(p.lazy_read_line(&eager, loc, true).is_none(), "a buffer with a host mirror is not a lazy read");
    san_pass("lazy_exp_host_read_is_counted_with_its_origin", base, (2, 0));
}

/// Under hiding the twin runs only with all of: the cf flag, the lazy exp, a table the kernel takes, a capacity of 64 bits.
#[test]
fn wexp_private_call_needs_all_four() {
    for bits in 0..16u8 {
        let (cf, lazy, table_ok, cap_ok) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0);
        assert_eq!(a8::private_call_ok(cf, lazy, table_ok, cap_ok), bits == 15, "cf {cf} lazy {lazy} table_ok {table_ok} cap_ok {cap_ok}");
    }
}

/// The capacity check of the kernel is a zero mask at 64 digit bits: the model config has them, a 4 x 8 config does not.
#[test]
fn wexp_private_capacity_is_64_bits_at_the_model_config() {
    let model = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    assert_eq!(model.num_digits * model.digit_bits, 64, "the model config: 8 digits x 8 bits");
    assert!(a8::private_cap_ok(&model));
    let narrow = WCfg { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 };
    assert!(!a8::private_cap_ok(&narrow), "4 x 8 bits: the capacity check can fire on the secret scores");
    // At 64 bits the kernel never reports a capacity fault, even for a delta that is wider than 32 bits.
    let (_t, flat) = flat_of(&model).expect("tables");
    let inv = m::pow2(-(model.frac_bits as i32)).unwrap_or(0);
    let wide = vec![0u64, m::gl_neg(m::gl_mul(1 << 40, inv)), 5];
    assert!(run(&wide, 1, 3, &model, &flat, true, None).is_ok(), "no capacity fault at 64 bits");
}

/// A private call takes the input as it is on the device: a buffer with no device view aborts, never a copy.
#[test]
fn wexp_private_input_needs_a_device_view() {
    let base = a8::wexp_launches();
    use crate::gpu_pipeline::GpuPipeline;
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, _flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (4usize, 16usize);
    let s = wscores(rows, cols, &c, 21, 24, 0);
    let mut p = GpuPipeline::new();
    let mut x = p.adopt_resident_base(gb(&s));
    assert!(a8::input_view_private(&x).is_ok(), "a device-backed input has a view");
    assert!(a8::wide_exp_twin_form(&mut p, &x, &t, &c, rows, cols, true, true).is_ok(), "the private twin runs on a device input");
    x.release_device();
    let e = match a8::input_view_private(&x) {
        Err(e) => e,
        Ok(_) => panic!("no device view expected"),
    };
    assert!(matches!(e, crate::gpu1to1::core::DevErr::Shape(w) if w.contains("no device view")), "{e:?}");
    // The control: the open form copies the host mirror up; the private form must not.
    assert!(a8::wide_exp_twin_form(&mut p, &x, &t, &c, rows, cols, false, false).is_ok(), "the open form uploads the host copy");
    assert!(a8::wide_exp_twin_form(&mut p, &x, &t, &c, rows, cols, true, true).is_err(), "the private form refuses it");
    san_pass("private_input_needs_a_device_view", base, (1, 1));
}

/// The line a failed probe prints under a private profile: 1 fixed text, no error, no return code.
#[test]
fn wexp_private_failure_line_is_fixed() {
    use crate::gpu1to1::core::{failure_line, DevErr, TwinProbe};
    let e1 = DevErr::Shape("delta capacity");
    let e2 = DevErr::Cuda { rc: 700, at: "a8: wide-exp kernel" };
    assert_eq!(failure_line("sub.1to1.a8.wide_exp", &e1, true), failure_line("sub.1to1.a8.wide_exp", &e2, true));
    assert_ne!(failure_line("sub.1to1.a8.wide_exp", &e1, false), failure_line("sub.1to1.a8.wide_exp", &e2, false), "the control: the open line carries the error");
    for (private, same) in [(true, true), (false, false)] {
        let mut seen = Vec::new();
        for e in [e1, e2] {
            let mut pr = if private { TwinProbe::new_private("sub.1to1.a8.wide_exp") } else { TwinProbe::new("sub.1to1.a8.wide_exp") };
            assert!(pr.try_dev::<()>(|| Err(e)).is_none());
            drop(pr);
            seen.push(crate::gpu1to1::core::LAST_FAILURE_LINE.with(|c| c.borrow().clone()).expect("a failure line"));
        }
        assert_eq!(seen[0] == seen[1], same, "private {private}: {seen:?}");
        assert_eq!(seen[0].contains("err="), !private, "{seen:?}");
    }
}

/// The source form of the private path: its probe is the private one (a mutant that restores the print fails here too).
#[test]
fn wexp_private_path_uses_the_private_probe() {
    let src = include_str!("../a8.rs");
    let body = src.split("pub(crate) fn private_wide_exp(").nth(1).and_then(|r| r.split("\n}\n").next()).expect("private_wide_exp");
    assert!(body.contains("TwinProbe::new_private(\"sub.1to1.a8.wide_exp\")"), "the private probe");
    assert!(!body.contains("TwinProbe::new("), "no open probe on the private path");
    assert!(body.contains("wide_exp_twin_form(p, scaled, tables, cfg, rows, cols, true, true)"), "the private twin form");
}

/// Injected faults under hiding (gk_test only): each aborts with the 1 fixed text, the census sees launch_failed, the probe prints the fixed line.
#[cfg(feature = "gk_test")]
#[test]
fn wexp_private_fault_aborts_with_a_fixed_text() {
    use crate::gpu_pipeline::GpuPipeline;
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, _flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (4usize, 16usize);
    let s = wscores(rows, cols, &c, 31, 24, 0);
    let mut texts = Vec::new();
    let mut lines = Vec::new();
    for st in [a8::Stage::Launch, a8::Stage::Flag, a8::Stage::Download] {
        let mut p = GpuPipeline::new();
        let sd = p.adopt_resident_base(gb(&s));
        let before = crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == "sub.1to1.a8.wide_exp").map(|(_, c)| c.launch_failed).unwrap_or(0);
        a8::fault::set(Some(st));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = a8::private_wide_exp(&mut p, &sd, &t, &c, rows, cols, true, true);
        }));
        a8::fault::set(None);
        let _ = crate::gpu1to1::a8_ffi::clear_error();
        let e = r.expect_err("a twin fault under hiding must abort");
        texts.push(e.downcast_ref::<String>().cloned().unwrap_or_default());
        lines.push(crate::gpu1to1::core::LAST_FAILURE_LINE.with(|c| c.borrow().clone()).expect("the probe line"));
        let after = crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == "sub.1to1.a8.wide_exp").map(|(_, c)| c.launch_failed).unwrap_or(0);
        assert_eq!(after, before + 1, "{st:?}: the census sees the failed launch");
    }
    assert!(texts.iter().all(|x| *x == texts[0]) && lines.iter().all(|x| *x == lines[0]), "byte-equal over 3 faults: {texts:?} {lines:?}");
    assert_eq!(texts[0], "[1TO1-ABORT] a8 wide_exp under hiding: the twin failed; no host fallback");
    assert!(!lines[0].contains("err="), "{}", lines[0]);
}

/// The named abort under hiding: a fixed form with the site and the error name only.
#[test]
fn wexp_hiding_abort_text_is_named_and_aborts() {
    let t = crate::gpu1to1::hiding_abort_text("a8 wide_exp", "Cuda { rc: 700, at: \"a8 test\" }");
    assert_eq!(t, "[1TO1-ABORT] a8 wide_exp under hiding: Cuda { rc: 700, at: \"a8 test\" }; no host fallback");
    let e = std::panic::catch_unwind(|| {
        crate::gpu1to1::hiding_abort("a8 wide_exp", "Shape(\"x\")");
    }).expect_err("it must not return");
    let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
    assert_eq!(m, "[1TO1-ABORT] a8 wide_exp under hiding: Shape(\"x\"); no host fallback");
}

/// The abort text of the hook under hiding: the fixed text, no fault and no score value in it.
fn abort_text() -> String {
    let e = std::panic::catch_unwind(|| {
        let _ = a8::private_wexp_result(None);
    })
    .expect_err("a twin error under hiding must abort");
    e.downcast_ref::<String>().cloned().unwrap_or_default()
}

/// The hook's result under hiding: the buffer, or an abort by name with a fixed text and no host fallback.
#[test]
fn wexp_private_result_aborts_by_name_on_a_twin_error() {
    use crate::gpu_pipeline::GpuPipeline;
    let mut p = GpuPipeline::new();
    let d = p.adopt_resident_base(gb(&[1, 2, 3]));
    assert_eq!(a8::private_wexp_result(Some(d)).len(), 3);
    assert_eq!(abort_text(), "[1TO1-ABORT] a8 wide_exp under hiding: the twin failed; no host fallback");
}

/// 2 different faults (a capacity fault that depends on the secret scores, a refused public table), each from different
/// secret scores, give byte-equal abort texts that hold no score value; a text that carried the fault would differ.
#[test]
fn wexp_abort_text_is_byte_equal_for_different_faults() {
    let c4 = WCfg { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 };
    let (_t4, flat4) = flat_of(&c4).expect("tables");
    let inv = m::pow2(-16).unwrap_or(0);
    let over_a = vec![0u64, m::gl_neg(m::gl_mul(1 << 32, inv)), 5];
    let over_b = vec![7u64, m::gl_neg(m::gl_mul((1 << 32) + 12345, inv)), 9];
    let c5 = WCfg { digit_bits: 8, num_digits: 5, frac_bits: 16, out_frac_bits: 30 };
    let (_t5, flat5) = flat_of(&c5).expect("tables");
    let s5 = wscores(2, 8, &c5, 3, 40, 0);
    let f1 = run(&over_a, 1, 3, &c4, &flat4, true, None).expect_err("capacity fault");
    let f2 = run(&over_b, 1, 3, &c4, &flat4, true, None).expect_err("capacity fault, other scores");
    let f3 = run(&s5, 2, 8, &c5, &flat5, true, None).expect_err("table fault");
    assert!(f1 == f2 && f1.contains("delta capacity") && f3.contains("digit count") && f1 != f3, "2 different faults: {f1} / {f3}");
    let (t1, t2, t3) = (abort_text(), abort_text(), abort_text());
    assert!(t1 == t2 && t2 == t3, "the abort text must not depend on the fault");
    for v in over_a.iter().chain(over_b.iter()).chain(s5.iter()).filter(|&&v| v > 99_999) {
        assert!(!t1.contains(&v.to_string()), "the text holds a score value");
    }
    assert_ne!(format!("{t1} {f1}"), format!("{t3} {f3}"), "the control: a text that carried the fault differs");
}

/// The copy probe by site name (D-25E): the private call downloads no Secret matrix; the open eager form does (1 site in a8.rs) and so does a planted read of the lazy exp (the control).
#[test]
fn wexp_private_call_adds_no_secret_download_site() {
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    let base = a8::wexp_launches();
    use crate::gpu1to1::ak3_mem::secret_d2h_count;
    use crate::gpu_ntt::secret_dl;
    use crate::gpu_pipeline::GpuPipeline;
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, _flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (4usize, 16usize);
    let s = wscores(rows, cols, &c, 41, 24, 0);
    let mut p = GpuPipeline::new();
    let sd = p.adopt_resident_base(gb(&s));
    let (sites0, sec0) = (secret_dl::sites().len(), secret_d2h_count());
    let r = a8::wide_exp_twin_form(&mut p, &sd, &t, &c, rows, cols, true, true).expect("private twin");
    assert_eq!(secret_dl::sites().len(), sites0, "the private call downloads no Secret matrix: {:?}", &secret_dl::sites()[sites0..]);
    assert_eq!(secret_d2h_count(), sec0, "and no Secret DevBuf");
    // The control 1: the open eager form downloads the exp at 1 site of a8.rs, rows x cols words.
    let _e = a8::wide_exp_twin_form(&mut p, &sd, &t, &c, rows, cols, false, false).expect("open twin");
    let d1 = &secret_dl::sites()[sites0..];
    assert_eq!(d1.len(), 1, "{d1:?}");
    assert!(d1[0].0.ends_with("a8.rs") && d1[0].2 == rows * cols, "{d1:?}");
    // The control 2: a planted read of the lazy exp through its device handle shows at this file.
    let n1 = secret_dl::sites().len();
    let _ = r.device_handle().expect("device handle").download_u64().expect("planted download");
    let d2 = &secret_dl::sites()[n1..];
    assert_eq!(d2.len(), 1, "{d2:?}");
    assert!(d2[0].0.ends_with("wexp_cf_dev.rs") && d2[0].2 == rows * cols, "{d2:?}");
    eprintln!("[WEXP-D2H-SITES] private 0; open eager {}:{} words {}; planted {}:{} words {}", d1[0].0, d1[0].1, d1[0].2, d2[0].0, d2[0].1, d2[0].2);
    san_pass("private_call_adds_no_secret_download_site", base, (1, 1));
}

/// Structural constant-flow guard on `wide_exp_twin_form`: with `ZKML_1TO1_A8_WEXP_CF`
/// unset, `private = true` always runs the constant-flow kernel (`(gather=0, cf=1)`),
/// making the secret-index gather kernel unreachable on private data. Control:
/// `private = false` runs the gather kernel (`(gather=1, cf=0)`).
#[test]
fn wexp_private_twin_form_forces_cf_even_with_flag_off() {
    use crate::gpu_pipeline::GpuPipeline;
    assert!(!crate::v4_route::flag_open_only("ZKML_1TO1_A8_WEXP_CF"), "test expects cf flag unset");
    let c = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (t, _flat) = flat_of(&c).expect("tables");
    let (rows, cols) = (4usize, 16usize);
    let s = wscores(rows, cols, &c, 73, 24, 0);
    let mut p = GpuPipeline::new();
    let sd = p.adopt_resident_base(gb(&s));
    let b0 = a8::wexp_launches();
    let _r_priv = a8::wide_exp_twin_form(&mut p, &sd, &t, &c, rows, cols, true, true).expect("private cf");
    san_pass("private_twin_form_forces_cf", b0, (0, 1));
    let b1 = a8::wexp_launches();
    let _r_open = a8::wide_exp_twin_form(&mut p, &sd, &t, &c, rows, cols, false, false).expect("open gather control");
    san_pass("private_twin_form_open_control", b1, (1, 0));
}

/// Model of `a8_mul128x32_shr`; `drop_hi32` drops the `(hi >> 32) * b` term in `w3` (mutant control).
fn mul128x32_shr_model(lo: u64, hi: u64, b: u32, shift: u32, drop_hi32: bool) -> (u64, u64) {
    let b64 = b as u64;
    let p0 = (lo as u32 as u64) * b64;
    let p1 = ((lo >> 32) as u32 as u64) * b64 + (p0 >> 32);
    let p2 = (hi as u32 as u64) * b64 + (p1 >> 32);
    let (w0, w1, w2) = (p0 as u32, p1 as u32, p2 as u32);
    let hi_term = if drop_hi32 { 0u32 } else { ((hi >> 32) as u32).wrapping_mul(b) };
    let w3 = hi_term.wrapping_add((p2 >> 32) as u32);
    let fshr = |a: u32, c: u32, s: u32| -> u32 { (((c as u64) << 32 | a as u64) >> (s & 31)) as u32 };
    let (r0, r1, r2, r3) = (fshr(w0, w1, shift), fshr(w1, w2, shift), fshr(w2, w3, shift), w3 >> shift);
    (((r1 as u64) << 32) | r0 as u64, ((r3 as u64) << 32) | r2 as u64)
}

/// Production `a8_wexp_cf_kernel<8>` across shifts 16..=31 on synthetic 32-bit tables
/// (`0xFFFF_FFFF` and deterministic random) exercising nonzero 128-bit high words,
/// `hi >> 32`, `2^128` wrap, and canonical `GL_P` subtract, with mutant & corrupt-table controls.
#[test]
fn wexp_cf_128bit_high_word_shifts_16_to_31_matches_cpu_with_mutant_control() {
    use crate::gpu1to1::wexp_cf::{chain, prefix_lens, Sel};
    let half = (m::P - 1) / 2;
    let enc_delta = |delta: u64| -> u64 {
        debug_assert!(delta < m::P);
        let cv = half as i128 - delta as i128;
        if cv >= 0 { cv as u64 } else { (m::P as i128 + cv) as u64 }
    };
    let mut rng = Lcg(0xA812_8B17_C0DE_5678);
    let len_shapes: [[u32; 8]; 5] = [
        [256, 256, 256, 2, 1, 1, 1, 1],
        [256, 256, 256, 4, 1, 1, 1, 1],
        [256, 256, 256, 3, 1, 0, 1, 1],
        [256, 256, 256, 1, 0, 1, 1, 0],
        [256, 256, 256, 0, 1, 1, 0, 1],
    ];
    let (mut total_elems, mut hi_nz, mut hi32_nz, mut wrap128, mut red_p) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut mut_w3_diffs, mut corrupt_tab_diffs) = (0usize, 0usize);

    for shift in 16u32..=31u32 {
        let cfg = WCfg { digit_bits: 8, num_digits: 8, frac_bits: 0, out_frac_bits: shift };
        for mode in 0..2u32 {
            let ls = if mode == 0 {
                [256, 256, 256, (shift % 4) + 1, 1, 1, 1, 1]
            } else if shift == 20 {
                [256, 256, 256, 2, 1, 1, 1, 1]
            } else {
                len_shapes[(shift as usize) % len_shapes.len()]
            };
            let mut flat = vec![0u64; 8 * 256];
            for j in 0..8usize {
                for d in 0..ls[j] as usize {
                    flat[j * 256 + d] = if mode == 0 {
                        0xFFFF_FFFFu64
                    } else {
                        ((rng.next() as u32) | 0x8000_0001u32) as u64
                    };
                }
            }
            if mode == 1 && shift == 20 {
                // Plant delta=0x0001_0101 -> acc_lo = 0xFFFF_FFFF_FFFF_EF3C >= GL_P (canonical subtract).
                flat[1] = 0xFFFF_FFFFu64;
                flat[256 + 1] = 0xFFFF_FFFFu64;
                flat[2 * 256 + 1] = 0x1000_0001u64;
                flat[3 * 256] = 0xFFFF_FFF2u64;
                for j in 4..8usize {
                    flat[j * 256] = 1u64 << 20;
                }
            }
            let lens = prefix_lens(&flat, 8, 8).expect("prefix_lens");
            assert_eq!(&lens[..8], &ls, "shift={shift} mode={mode}");

            // Build 2 rows x 32 cols of exact deltas with digits 4..7 both zero and nonzero.
            let (rows, cols) = (2usize, 32usize);
            let mut deltas = vec![0u64; rows * cols];
            for r in 0..rows {
                let o = r * cols;
                deltas[o] = 0; // guarantees row max == half
                let fixed: [u64; 15] = [
                    0, 1, 127, 128, 255, 0x0001_0101, 0x0001_0203, 0x01FF_807F, 0x02AB_CDEF,
                    0x0355_AA11, 0x0412_3456, 0xFF00_0001, 1u64 << 32,
                    (1u64 << 40) | 0x0102_0304, m::P - 1,
                ];
                for (i, &d) in fixed.iter().enumerate() {
                    deltas[o + 1 + i] = d;
                }
                for c in (1 + fixed.len())..cols {
                    let v = rng.next();
                    deltas[o + c] = if c % 2 == 0 {
                        // digits 4..7 zero, digit 3 mostly in 0..=4
                        ((v & 0x00FF_FFFF) | (((v >> 24) % 5) << 24))
                    } else {
                        // digits 4..7 nonzero (full < GL_P span)
                        (v % (m::P - (1u64 << 32))) + (1u64 << 32)
                    };
                }
            }
            let scores: Vec<u64> = deltas.iter().map(|&d| enc_delta(d)).collect();
            let mut want = Vec::with_capacity(deltas.len());
            let mut mut_w3_out = Vec::with_capacity(deltas.len());
            for &delta in &deltas {
                let raw = chain(&flat, &lens, 8, 8, shift, delta, Sel::Gather);
                let canon = if raw >= m::P { red_p += 1; raw - m::P } else { raw };
                want.push(canon);

                // Verify high-word / wrap coverage and run exact + mutant 128-bit step model.
                let (mut lo_ok, mut hi_ok) = (1u64 << shift, 0u64);
                let (mut lo_m, mut hi_m) = (1u64 << shift, 0u64);
                let mut acc128 = 1u128 << shift;
                for j in 0..8usize {
                    let dj = ((delta >> (j * 8)) & 255) as usize;
                    let e = flat[j * 256 + dj] as u32;
                    let (prod, ovf) = acc128.overflowing_mul(e as u128);
                    if ovf { wrap128 += 1; }
                    acc128 = prod >> shift;
                    if (acc128 >> 64) != 0 { hi_nz += 1; }
                    if (acc128 >> 96) != 0 { hi32_nz += 1; }
                    (lo_ok, hi_ok) = mul128x32_shr_model(lo_ok, hi_ok, e, shift, false);
                    (lo_m, hi_m) = mul128x32_shr_model(lo_m, hi_m, e, shift, true);
                }
                assert_eq!(((hi_ok as u128) << 64) | lo_ok as u128, acc128, "exact model mismatch");
                let mc = if lo_m >= m::P { lo_m - m::P } else { lo_m };
                mut_w3_out.push(mc);
            }

            let got_cf = run(&scores, rows, cols, &cfg, &flat, true, None).expect("cf run");
            let got_g = run(&scores, rows, cols, &cfg, &flat, false, None).expect("gather run");
            first_diff(&format!("cf128 shift={shift} mode={mode}"), &got_cf, &want).expect("cf == cpu");
            first_diff(&format!("gather128 shift={shift} mode={mode}"), &got_g, &want).expect("gather == cpu");
            total_elems += got_cf.len();
            mut_w3_diffs += got_cf.iter().zip(&mut_w3_out).filter(|(a, b)| a != b).count();

            // Positive control on device: corrupt 1 live entry in digit 3 or 0 and verify cf output changes.
            if mode == 0 && (shift == 16 || shift == 20) {
                let mut bad_flat = flat.clone();
                let idx = if ls[3] > 0 { 3 * 256 } else { 0 };
                bad_flat[idx] ^= 0x0001_0001;
                let got_bad = run(&scores, rows, cols, &cfg, &bad_flat, true, None).expect("corrupt run");
                corrupt_tab_diffs += got_bad.iter().zip(&want).filter(|(a, b)| a != b).count();
            }
        }
    }
    eprintln!(
        "WEXP_CF_128BIT_PASS elems={total_elems} hi_nz={hi_nz} hi32_nz={hi32_nz} wrap128={wrap128} red_p={red_p} mut_w3_diffs={mut_w3_diffs} corrupt_tab_diffs={corrupt_tab_diffs}"
    );
    assert!(total_elems == 16 * 2 * 64, "all 16 shifts x 2 modes ran: {total_elems}");
    assert!(hi_nz > 0 && hi32_nz > 0 && wrap128 > 0 && red_p > 0, "128-bit path exercised: {hi_nz} {hi32_nz} {wrap128} {red_p}");
    assert!(mut_w3_diffs > 0, "w3 (hi>>32)*b mutant control must fail");
    assert!(corrupt_tab_diffs > 0, "corrupted-table device control must fail");
}
