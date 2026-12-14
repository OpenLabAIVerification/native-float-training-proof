#![cfg(test)]
//! fwdm_red: the device reduction and its closed-form host rules against the
//! pin's own host scans (`required_mantissa_bits`, `max_magnitude_at`,
//! `guard_budget`, `operand_frac`), element by element on edge and random data.

use crate::gpu1to1::core::B;
use crate::gpu1to1::fwdmod::red;
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::scale::Frac;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

/// `m * 2^-frac` in the field, `m` signed.
fn dy(m: i64, frac: u32) -> B {
    let mag = B::from(m.unsigned_abs());
    let v = mag * crate::wide::pow2::<B>(-(frac as i32));
    if m < 0 { -v } else { v }
}

fn check(name: &str, hv: &[B], frac: u32) -> Result<usize, String> {
    let x = DevBuf::<B>::upload_on(hv, Class::Work, Stream::main()).map_err(|e| format!("{name}: upload {e:?}"))?.view();
    let w = red::launch(&x, frac).and_then(|r| r.read()).map_err(|e| format!("{name}: dev {e:?}"))?;
    let f = Frac(frac);
    let want_max = crate::scale::max_magnitude_at(hv, f);
    if w.max != want_max {
        return Err(format!("{name}: max {} != {}", w.max, want_max));
    }
    let want_bits = crate::scale::required_mantissa_bits(hv, f);
    if red::mantissa_bits(&w) != want_bits {
        return Err(format!("{name}: bits {} != {}", red::mantissa_bits(&w), want_bits));
    }
    // guard_budget panics over the budget: compare only inside it.
    if want_bits <= crate::scale::MANTISSA_BITS {
        let pin = crate::scale::guard_budget("fwdm test", hv, f).map_err(|e| format!("{name}: pin {e}"))?.get();
        let got = red::tight(&w, frac).map_or(0, |t| t.0);
        if got != pin {
            return Err(format!("{name}: tight frac {got} != pin {pin}"));
        }
    }
    let want_op = crate::scale::operand_frac::<crate::fp8::Fp8>(want_max);
    if red::op_frac(&w) != want_op {
        return Err(format!("{name}: op_frac {} != {want_op}", red::op_frac(&w)));
    }
    Ok(hv.len())
}

fn case_red_edges() -> Result<usize, String> {
    let mut k = 0;
    k += check("zeros", &vec![B::from(0u64); 777], 9)?;
    k += check("one", &[dy(1, 20)], 20)?;
    k += check("pm1", &(0..1000).map(|i| dy(if i % 2 == 0 { 1 } else { -1 }, 0)).collect::<Vec<_>>(), 0)?;
    // widest magnitude inside the budget (61 bits) at a nonzero drop, a single outlier
    let v: Vec<B> = (0..4097).map(|i| dy(if i == 4000 { (1i64 << 61) - 1 } else { 1 << 3 }, 30)).collect();
    k += check("wide61", &v, 30)?;
    // all values multiples of 2^20 at frac 4: drop larger than the analytic frac
    let v: Vec<B> = (0..513).map(|i| dy(((i as i64) - 100) << 20, 4)).collect();
    k += check("drop_gt_frac", &v, 4)?;
    // centred edge: +-(p-1)/2 words (63 magnitude bits, over budget: max and bits only)
    let half = (crate::spec_gl::P - 1) / 2;
    let v = vec![B::from(half), -B::from(half), B::from(half + 1), B::from(0u64)];
    k += check("centred_edge", &v, 0)?;
    // sizes that cross the grid (1 block, many blocks, 4096-block cap)
    for n in [1usize, 255, 256, 2047, 2048, 2049, 1 << 20, (1 << 23) + 5] {
        let mut r = Lcg(n as u64 | 1);
        let v: Vec<B> = (0..n).map(|_| dy((r.next() >> 24) as i64 - (1 << 39), 12)).collect();
        k += check(&format!("random n={n}"), &v, 12)?;
    }
    Ok(k)
}

type Case = (&'static str, fn() -> Result<usize, String>);
const CASES: &[Case] = &[("red_edges", case_red_edges)];

#[cfg(feature = "cuda_kernels")]
#[test]
fn fwdm_red_gk() {
    let mut fails = vec![];
    for (name, f) in CASES {
        match f() {
            Ok(k) => eprintln!("[FWDM-RED] {name} ok elements={k}"),
            Err(e) => {
                eprintln!("[FWDM-RED] {name} FAIL {e}");
                fails.push(format!("{name}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "fwdm_red: {} failed: {fails:?}", fails.len());
}

// ---------------------------------------------------------------------------
// The h operand edge chain (mlpk): scan, block fracs, blocked cast, opedge,
// bound words, against the pin's host functions on the same values.
// ---------------------------------------------------------------------------

use crate::fp8::Fp8;
use crate::gpu1to1::fwdmod::mlpk;

fn dbuf<T: crate::gpu1to1::core::DevElem>(v: &[T]) -> Result<DevBuf<T>, String> {
    DevBuf::<T>::upload_on(v, Class::Work, Stream::main()).map_err(|e| format!("upload {e:?}"))
}

fn chain(name: &str, hv: &[B], analytic: u32, block: usize, contract: usize, down_bits: u32) -> Result<usize, String> {
    let n = hv.len();
    let nb = n.div_ceil(block);
    let p2 = crate::gpu1to1::model::a8::pow2(analytic as i32).ok_or("pow2")?;
    // ---- device chain, one stream, no sync until the downloads
    let x = dbuf(&crate::backend::conv_to_u64(hv))?;
    let mut bmax = DevBuf::<u64>::zeroed_on(nb, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut glob = DevBuf::<u64>::zeroed_on(2, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut fbuf = DevBuf::<u32>::zeroed_on(nb, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut bexp = DevBuf::<u32>::zeroed_on(nb, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut bfac = DevBuf::<u64>::zeroed_on(nb, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut words = dbuf(&[0u32, u32::MAX, 0])?;
    let sat = <Fp8 as crate::dyadic::Dyadic>::max_dyadic();
    // SAFETY: buffers sized above.
    unsafe {
        mlpk::hscan(x.ptr(), n, p2, block, bmax.ptr_mut(), glob.ptr_mut()).map_err(|e| format!("{e:?}"))?;
        mlpk::fb(bmax.ptr(), nb, glob.ptr(), (sat.0, sat.1), fbuf.ptr_mut() as *mut u32, bexp.ptr_mut() as *mut i32, bfac.ptr_mut(), words.ptr_mut() as *mut u32)
            .map_err(|e| format!("{e:?}"))?;
    }
    let mut codes = DevBuf::<u8>::zeroed_on(n, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut out = DevBuf::<u64>::zeroed_on(n, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut refuse = DevBuf::<u32>::zeroed_on(4, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let rows = n.div_ceil(contract);
    let mut sums = DevBuf::<u64>::zeroed_on(2 * rows, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut maxs = DevBuf::<u64>::zeroed_on(2 * rows, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut sp = DevBuf::<u64>::zeroed_on(4, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let mut bw = DevBuf::<u32>::zeroed_on(3, Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    let kneg = crate::committed_cast_lean::K_MIN; // -9: the kernel takes -K_MIN
    crate::gpu1to1::a8::with_cast_table::<Fp8, _>(crate::gpu1to1::model::a8::QFmt::Fp8, |t| {
        // SAFETY: buffers sized above, table 256 words.
        unsafe {
            mlpk::castb(x.ptr(), n, p2, block, bexp.ptr() as *const i32, bfac.ptr(), t.dev.ptr(), codes.ptr_mut() as *mut u8, out.ptr_mut(), refuse.ptr_mut() as *mut u32, crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448)?;
            mlpk::opedge(codes.ptr() as *const u8, n, fbuf.ptr() as *const u32, block, words.ptr() as *const u32, -kneg, contract, sums.ptr_mut(), maxs.ptr_mut())?;
            mlpk::spread(sums.ptr(), maxs.ptr(), rows, sp.ptr_mut())?;
            mlpk::bound(sp.ptr(), down_bits, crate::scale::MANTISSA_BITS, bw.ptr_mut() as *mut u32, refuse.ptr_mut().cast::<u32>().add(1))
        }
    })
    .map_err(|e| format!("{name}: dev chain {e:?}"))?;
    // ---- downloads
    let d_codes = codes.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let d_out = out.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let d_fb = fbuf.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let d_words = words.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let d_sp = sp.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let d_bw = bw.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let d_ref = refuse.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    // ---- pin: declared mode scan, blocked cast, re-embed, opedge reading
    let pin = crate::gpu1to1::wf::host_scan_mode(hv, Frac(analytic), block, true).map_err(|e| format!("{name}: pin scan {e:?}"))?;
    if d_fb != pin.block_fracs {
        return Err(format!("{name}: block fracs differ"));
    }
    if d_words[0] != pin.h_op_frac {
        return Err(format!("{name}: tf {} != {}", d_words[0], pin.h_op_frac));
    }
    let q = crate::cast::cast_values_blocked_checked::<B, Fp8>(hv, analytic, &pin.block_fracs, block).map_err(|_| format!("{name}: pin cast refused"))?;
    let want_codes: Vec<u8> = q.iter().map(|t| crate::dyadic::Dyadic::to_bits(*t) as u8).collect();
    if d_codes != want_codes {
        let i = (0..n).find(|&i| d_codes[i] != want_codes[i]).unwrap_or(0);
        return Err(format!("{name}: codes differ at {i}: {} != {}", d_codes[i], want_codes[i]));
    }
    let re = crate::backend::conv_to_u64(&crate::cast::blocked_operand_field::<B, Fp8>(&q, &pin.block_fracs, block, pin.h_op_frac));
    if d_out != re {
        let i = (0..n).find(|&i| d_out[i] != re[i]).unwrap_or(0);
        return Err(format!("{name}: re-embed differs at {i}"));
    }
    let h_s = zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&pin.block_fracs, pin.h_op_frac);
    let rd = crate::resident::mlp::sound::operand_reading(&q, &pin.block_fracs, block, pin.h_op_frac, h_s, contract);
    let l1 = (d_sp[0] as u128) | (d_sp[1] as u128) << 64;
    let mx = (d_sp[2] as u128) | (d_sp[3] as u128) << 64;
    if l1 != rd.row_l1 || mx != rd.max_mag {
        return Err(format!("{name}: opedge l1/max {l1}/{mx} != {}/{}", rd.row_l1, rd.max_mag));
    }
    if d_bw[0] != rd.row_l1_bits || d_bw[1] != rd.max_bits || d_bw[2] != rd.row_l1_bits + down_bits {
        return Err(format!("{name}: bound words {:?} != ({}, {}, {})", d_bw, rd.row_l1_bits, rd.max_bits, rd.row_l1_bits + down_bits));
    }
    let want_refuse = (rd.row_l1_bits + down_bits > crate::scale::MANTISSA_BITS) as u32;
    if d_ref[0] != 0 || d_ref[1] != want_refuse {
        return Err(format!("{name}: refusal words {:?}, want cast 0 bound {want_refuse}", &d_ref[..2]));
    }
    Ok(n)
}

fn case_chain_random() -> Result<usize, String> {
    let mut k = 0;
    let mut r = Lcg(5);
    for (n, block, contract, analytic, bits, tz) in [
        (128usize, 128usize, 128usize, 20u32, 30u32, 0u32),
        (1024, 128, 256, 24, 40, 3),
        (5000, 128, 1000, 30, 45, 0),
        (1 << 16, 128, 4096, 26, 38, 5),
        (777, 64, 111, 12, 22, 2),
    ] {
        let hv: Vec<B> = (0..n)
            .map(|i| {
                // a few outliers so the block fracs differ across blocks
                let b = if i % 997 == 3 { bits + 12 } else { bits };
                let m = ((r.next() >> (64 - b)) as i64 >> tz) << tz;
                dy(if r.next() & 1 == 1 { -m } else { m }, analytic)
            })
            .collect();
        k += chain(&format!("random n={n}"), &hv, analytic, block, contract, 9)?;
    }
    Ok(k)
}

fn case_chain_edges() -> Result<usize, String> {
    let mut k = 0;
    k += chain("zeros", &vec![B::from(0u64); 256], 10, 128, 128, 9)?;
    k += chain("one block one value", &(0..128).map(|i| dy(if i == 7 { 1 } else { 0 }, 10)).collect::<Vec<_>>(), 10, 128, 128, 9)?;
    // all blocks equal magnitude: spread 0; and a block of tiny values beside a huge one
    let v: Vec<B> = (0..512).map(|i| dy(if i < 128 { 1 } else { 1 << 40 }, 20)).collect();
    k += chain("tiny beside huge", &v, 20, 128, 128, 9)?;
    // the bound refusal: a long row of equal large values and large down bits
    let v: Vec<B> = (0..2048).map(|_| dy((1i64 << 50) + 12345, 20)).collect();
    k += chain("bound refusal", &v, 20, 128, 2048, 62)?;
    Ok(k)
}

fn case_add() -> Result<usize, String> {
    let mut r = Lcg(11);
    let p = crate::spec_gl::P;
    let mut a: Vec<u64> = (0..5000).map(|_| r.next() % p).collect();
    let mut b: Vec<u64> = (0..5000).map(|_| r.next() % p).collect();
    // field edges: 0, 1, p - 1 in every pairing
    for (i, (x, y)) in [(0u64, 0u64), (0, p - 1), (p - 1, 1), (p - 1, p - 1), (1, p - 1)].iter().enumerate() {
        a[i] = *x;
        b[i] = *y;
    }
    let da = dbuf(&a)?;
    let db = dbuf(&b)?;
    let mut dy_ = DevBuf::<u64>::zeroed_on(a.len(), Class::Work, Stream::main()).map_err(|e| format!("{e:?}"))?;
    // SAFETY: 5000 words each.
    unsafe { mlpk::add(da.ptr(), db.ptr(), a.len(), dy_.ptr_mut()).map_err(|e| format!("{e:?}"))? };
    let got = dy_.download_on(Stream::main()).map_err(|e| format!("{e:?}"))?;
    let want: Vec<u64> = a.iter().zip(&b).map(|(x, y)| ((*x as u128 + *y as u128) % p as u128) as u64).collect();
    if got != want {
        return Err("add differs".into());
    }
    Ok(a.len())
}

fn normed_arena(name: &str, vals: &[B], frac: u32, declared: Option<u32>) -> Result<usize, String> {
    let n = vals.len();
    let plan = |a: &mut dyn Alloc| -> Result<(RefusalWords, Region, Region, Vec<Box<dyn crate::gpu1to1::fwdmod::step::Op>>, mlp::NormedOut), String> {
        let rb = a.alloc_public("test.refusal", 256, Elem::U32).map_err(|e| format!("{e:?}"))?;
        let sc = a.alloc_public("test.scalars", 64, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let x = a.alloc_secret("test.normed", n, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let refusal = RefusalWords { base: rb, n_sites: 256 };
        let (ops, out) = mlp::plan_normed_edge(a, refusal, sc, x, n, frac, declared).map_err(|e| format!("{e:?}"))?;
        Ok((refusal, sc, x, ops, out))
    };
    let mut sz = Sizer::new();
    plan(&mut sz)?;
    let st = crate::gpu1to1::ak3_mem::Stream::compute();
    let mut arena = Arena::new(&sz, st).map_err(|e| format!("{e:?}"))?;
    let (refusal, sc, x, ops, out) = plan(&mut arena)?;
    let words = crate::backend::conv_to_u64(vals);
    // SAFETY: `x` holds n words inside the arena.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(x.dev_ptr() as *mut _, words.as_ptr() as *const _, n * 8, st.raw(), 0) };
    if rc != 0 {
        return Err(format!("{name}: h2d rc {rc}"));
    }
    for op in &ops {
        op.run(&StepCx { stream: st }).map_err(|e| format!("{name}: op {e:?}"))?;
    }
    let d_sc = u64s(&read_region(&sc, st)?);
    let d_ref: Vec<u32> = read_region(&refusal.base, st)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let f = Frac(frac);
    let bits = crate::scale::required_mantissa_bits(vals, f);
    let max = crate::scale::max_magnitude_at(vals, f);
    let of = crate::scale::operand_frac::<Fp8>(max);
    if d_sc[mlp::SC_N_OP_FRAC.0 as usize] != of as u64 || d_sc[mlp::SC_N_BITS.0 as usize] != bits as u64 {
        return Err(format!("{name}: words {} {} != {of} {bits}", d_sc[mlp::SC_N_OP_FRAC.0 as usize], d_sc[mlp::SC_N_BITS.0 as usize]));
    }
    let mut want: Vec<usize> = vec![];
    if bits > crate::scale::MANTISSA_BITS {
        want.extend([0, 1]);
    } else {
        let q = crate::cast::cast_values_scaled_checked::<B, Fp8>(vals, frac, of).map_err(|_| format!("{name}: pin cast"))?;
        let want_codes: Vec<u8> = q.iter().map(|t| crate::dyadic::Dyadic::to_bits(*t) as u8).collect();
        if read_region(&out.q, st)? != want_codes {
            return Err(format!("{name}: codes differ"));
        }
        let re: Vec<u64> = crate::backend::conv_to_u64(&q.iter().map(|t| crate::dyadic::Dyadic::to_field::<B>(*t)).collect::<Vec<B>>());
        if u64s(&read_region(&out.op, st)?) != re {
            return Err(format!("{name}: operand differs"));
        }
    }
    if matches!(declared, Some(d) if d != of) {
        want.push(2);
    }
    let fired: Vec<usize> = d_ref.iter().enumerate().filter(|(_, v)| **v != 0).map(|(i, _)| i).collect();
    if fired != want {
        return Err(format!("{name}: sites fired {fired:?}, want {want:?}"));
    }
    Ok(n)
}

fn case_normed_arena() -> Result<usize, String> {
    let mut r = Lcg(33);
    let mut k = 0;
    let vals: Vec<B> = (0..4096).map(|_| dy(((r.next() >> 30) as i64) - (1 << 33), 14)).collect();
    let of = crate::scale::operand_frac::<Fp8>(crate::scale::max_magnitude_at(&vals, Frac(14)));
    k += normed_arena("declared ok", &vals, 14, Some(of))?;
    k += normed_arena("f0 form", &vals, 14, None)?;
    k += normed_arena("declared wrong", &vals, 14, Some(of + 2))?;
    let mut big = vals.clone();
    big[17] = dy((1i64 << 62) + 1, 14);
    k += normed_arena("over budget", &big, 14, None)?;
    k += normed_arena("zeros", &vec![B::from(0u64); 512], 9, Some(0))?;
    Ok(k)
}

use crate::gpu1to1::fwdmod::tail;
use crate::bf16::Bf16;

fn tail_arena(name: &str, x2v: &[B], outv: &[B], cfg: tail::TailCfg, x3_declared_override: Option<u32>) -> Result<usize, String> {
    let n = x2v.len();
    let mut cfg = cfg;
    cfg.n = n;
    if let Some(d) = x3_declared_override {
        cfg.x3_declared = d;
    }
    let plan = |a: &mut dyn Alloc| -> Result<(RefusalWords, Region, Region, Region, Vec<Box<dyn crate::gpu1to1::fwdmod::step::Op>>, tail::TailOut), String> {
        let rb = a.alloc_public("test.refusal", 256, Elem::U32).map_err(|e| format!("{e:?}"))?;
        let sc = a.alloc_public("test.scalars", 64, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let x2 = a.alloc_secret("test.x2", n, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let out = a.alloc_secret("test.out", n, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let refusal = RefusalWords { base: rb, n_sites: 256 };
        let (ops, t) = tail::plan_tail(a, refusal, sc, x2, out, cfg).map_err(|e| format!("{e:?}"))?;
        Ok((refusal, sc, x2, out, ops, t))
    };
    let mut sz = Sizer::new();
    plan(&mut sz)?;
    let st = crate::gpu1to1::ak3_mem::Stream::compute();
    let mut arena = Arena::new(&sz, st).map_err(|e| format!("{e:?}"))?;
    let (refusal, sc, x2, out, ops, t) = plan(&mut arena)?;
    for (r, v) in [(x2, x2v), (out, outv)] {
        let w = crate::backend::conv_to_u64(v);
        // SAFETY: the region holds n words inside the arena.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(r.dev_ptr() as *mut _, w.as_ptr() as *const _, n * 8, st.raw(), 0) };
        if rc != 0 {
            return Err(format!("{name}: h2d rc {rc}"));
        }
    }
    for op in &ops {
        op.run(&StepCx { stream: st }).map_err(|e| format!("{name}: op {e:?}"))?;
    }
    let d_ref: Vec<u32> = read_region(&refusal.base, st)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let d_sc = u64s(&read_region(&sc, st)?);
    // pin
    let qo = crate::cast::cast_values_scaled_checked::<B, Bf16>(outv, cfg.out_wide, cfg.out_target).map_err(|_| format!("{name}: pin out cast"))?;
    let outc: Vec<B> = qo.iter().map(|q| crate::dyadic::Dyadic::to_field::<B>(*q)).collect();
    let bytes = |q: &[Bf16]| -> Vec<u8> { q.iter().flat_map(|v| (crate::dyadic::Dyadic::to_bits(*v) as u16).to_le_bytes()).collect() };
    if read_region(&t.out_c_q, st)? != bytes(&qo) || u64s(&read_region(&t.out_c, st)?) != crate::backend::conv_to_u64(&outc) {
        return Err(format!("{name}: out_c differs"));
    }
    let x3: Vec<B> = x2v.iter().zip(&outc).map(|(a, b)| *a + *b).collect();
    if u64s(&read_region(&t.x3, st)?) != crate::backend::conv_to_u64(&x3) {
        return Err(format!("{name}: x3 differs"));
    }
    let tight = crate::scale::guard_budget("fwdm test x3", &x3, Frac(cfg.x3_analytic)).map_err(|e| format!("{name}: {e}"))?.get();
    let fin = if cfg.x3_committed { cfg.x3_analytic } else { tight };
    if d_sc[tail::SC_X3_FRAC.0 as usize] != fin as u64 {
        return Err(format!("{name}: x3 frac {} != {fin}", d_sc[tail::SC_X3_FRAC.0 as usize]));
    }
    let want_sites: Vec<usize> = if fin != cfg.x3_declared { vec![2] } else { vec![] };
    let fired: Vec<usize> = d_ref.iter().enumerate().filter(|(_, v)| **v != 0).map(|(i, _)| i).collect();
    if fired != want_sites {
        return Err(format!("{name}: sites fired {fired:?}, want {want_sites:?}"));
    }
    if fired.is_empty() {
        let qx = crate::cast::cast_values_scaled_checked::<B, Bf16>(&x3, cfg.x3_declared, cfg.x3_declared).map_err(|_| format!("{name}: pin x3 cast"))?;
        let xc: Vec<B> = qx.iter().map(|q| crate::dyadic::Dyadic::to_field::<B>(*q)).collect();
        if read_region(&t.x3c_q, st)? != bytes(&qx) || u64s(&read_region(&t.x3c, st)?) != crate::backend::conv_to_u64(&xc) {
            return Err(format!("{name}: x3c differs"));
        }
    }
    Ok(n)
}

fn case_tail_arena() -> Result<usize, String> {
    let mut r = Lcg(77);
    let n = 2048usize;
    // x2 at frac 12 and out at frac 20 with a descale to target 12 (bf16 grid values after the cast)
    let x2: Vec<B> = (0..n).map(|_| dy(((r.next() >> 40) as i64) - (1 << 23), 12)).collect();
    let out: Vec<B> = (0..n).map(|_| dy(((r.next() >> 44) as i64) - (1 << 19), 20)).collect();
    let cfg = tail::TailCfg { n, out_wide: 20, out_target: 12, x3_analytic: 12, x3_committed: false, x3_declared: 0 };
    // find the frac the host derives, then declare it (F1/F2) and a wrong one
    let qo = crate::cast::cast_values_scaled_checked::<B, Bf16>(&out, 20, 12).map_err(|_| "pin".to_string())?;
    let outc: Vec<B> = qo.iter().map(|q| crate::dyadic::Dyadic::to_field::<B>(*q)).collect();
    let x3: Vec<B> = x2.iter().zip(&outc).map(|(a, b)| *a + *b).collect();
    let tight = crate::scale::guard_budget("fwdm test x3", &x3, Frac(12)).map_err(|e| e)?.get();
    let mut k = 0;
    k += tail_arena("declared ok", &x2, &out, cfg, Some(tight))?;
    k += tail_arena("declared wrong", &x2, &out, cfg, Some(tight + 1))?;
    let mut c2 = cfg;
    c2.x3_committed = true;
    k += tail_arena("committed", &x2, &out, c2, Some(12))?;
    // trailing zeros: tight frac < analytic, so committed and tight differ (kills a mode swap)
    let x2e: Vec<B> = (0..n).map(|_| dy((((r.next() >> 40) as i64) - (1 << 23)) << 4, 12)).collect();
    let oute = vec![B::from(0u64); n];
    let tight_e = crate::scale::guard_budget("fwdm test x3 even", &x2e, Frac(12)).map_err(|e| e)?.get();
    if tight_e >= 12 {
        return Err(format!("even case: tight {tight_e} not below the analytic frac"));
    }
    k += tail_arena("even, tight declared", &x2e, &oute, cfg, Some(tight_e))?;
    k += tail_arena("even, committed declared", &x2e, &oute, c2, Some(12))?;
    Ok(k)
}

use crate::gpu1to1::fwdmod::cast::{self, CastFmt};

fn cast_arena<T: crate::dyadic::Dyadic>(name: &str, vals: &[B], fmt: CastFmt, wide: u32, target: u32, expect_refusal: Option<usize>, nonsat: Option<&'static str>, expect_nonsat: Option<usize>) -> Result<usize, String> {
    let n = vals.len();
    let plan = |a: &mut dyn Alloc| -> Result<(RefusalWords, Region, Vec<Box<dyn crate::gpu1to1::fwdmod::step::Op>>, cast::CastOut), String> {
        let rb = a.alloc_public("test.refusal", 256, Elem::U32).map_err(|e| format!("{e:?}"))?;
        let x = a.alloc_secret("test.x", n, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let refusal = RefusalWords { base: rb, n_sites: 256 };
        let (op, out) = cast::plan_cast(a, "test.cast", "test.codes", "test.recast", "test.cast.refusal", refusal, x, fmt, wide, target, nonsat, None).map_err(|e| format!("{e:?}"))?;
        Ok((refusal, x, vec![op], out))
    };
    let mut sz = Sizer::new();
    plan(&mut sz)?;
    let st = crate::gpu1to1::ak3_mem::Stream::compute();
    let mut arena = Arena::new(&sz, st).map_err(|e| format!("{e:?}"))?;
    let (refusal, x, ops, out) = plan(&mut arena)?;
    let w = crate::backend::conv_to_u64(vals);
    // SAFETY: `x` holds n words inside the arena.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(x.dev_ptr() as *mut _, w.as_ptr() as *const _, n * 8, st.raw(), 0) };
    if rc != 0 {
        return Err(format!("{name}: h2d rc {rc}"));
    }
    for op in &ops {
        op.run(&StepCx { stream: st }).map_err(|e| format!("{name}: op {e:?}"))?;
    }
    let d_ref: Vec<u32> = read_region(&refusal.base, st)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if let Some(i) = expect_refusal {
        return if d_ref[0] as usize == i + 1 { Ok(n) } else { Err(format!("{name}: refusal word {} want {}", d_ref[0], i + 1)) };
    }
    if let Some(i) = expect_nonsat {
        return if d_ref[1] as usize == i + 1 && d_ref[0] == 0 { Ok(n) } else { Err(format!("{name}: nonsat word {} want {} (decode word {})", d_ref[1], i + 1, d_ref[0])) };
    }
    if d_ref[0] != 0 || d_ref[1] != 0 {
        return Err(format!("{name}: refusal fired {} {}", d_ref[0], d_ref[1]));
    }
    let q = crate::cast::cast_values_scaled_checked::<B, T>(vals, wide, target).map_err(|_| format!("{name}: pin cast"))?;
    let bytes: Vec<u8> = match fmt {
        CastFmt::Fp8 => q.iter().map(|t| crate::dyadic::Dyadic::to_bits(*t) as u8).collect(),
        CastFmt::Bf16 => q.iter().flat_map(|t| (crate::dyadic::Dyadic::to_bits(*t) as u16).to_le_bytes()).collect(),
    };
    if read_region(&out.codes, st)? != bytes {
        return Err(format!("{name}: codes differ"));
    }
    let re = crate::backend::conv_to_u64(&q.iter().map(|t| crate::dyadic::Dyadic::to_field::<B>(*t)).collect::<Vec<B>>());
    if u64s(&read_region(&out.recast, st)?) != re {
        return Err(format!("{name}: recast differs"));
    }
    Ok(n)
}

fn case_cast_arena() -> Result<usize, String> {
    let mut r = Lcg(99);
    let mut k = 0;
    let vals: Vec<B> = (0..4096).map(|_| dy(((r.next() >> 38) as i64) - (1 << 25), 16)).collect();
    k += cast_arena::<Fp8>("fp8", &vals, CastFmt::Fp8, 16, 9, None, None, None)?;
    k += cast_arena::<Bf16>("bf16", &vals, CastFmt::Bf16, 16, 9, None, None, None)?;
    k += cast_arena::<Bf16>("bf16 retarget", &vals, CastFmt::Bf16, 16, 14, None, None, None)?;
    // dense small values: fp8 subnormals and ties, bf16 values below the flush exponent
    let small: Vec<B> = (-2048i64..2048).map(|i| dy(i, 16)).collect();
    k += cast_arena::<Fp8>("fp8 small", &small, CastFmt::Fp8, 16, 9, None, None, None)?;
    k += cast_arena::<Bf16>("bf16 small", &small, CastFmt::Bf16, 16, 16, None, None, None)?;
    let mut bad = vals.clone();
    bad[1234] = dy((1i64 << 62) + 1, 16);
    k += cast_arena::<Fp8>("refusal", &bad, CastFmt::Fp8, 16, 9, Some(1234), None, None)?;
    // non-saturable bound at f = 9: |value| <= 448 passes, 448 + 1 refuses at its index
    let (sm, sk) = <Fp8 as crate::dyadic::Dyadic>::max_dyadic();
    let maxv = (sm as i64) << sk; // 448 on OCP448, 480 on Pierre480
    let ok: Vec<B> = (0..1024).map(|i| dy(((i as i64 % (2 * maxv + 1)) - maxv) << 9, 9)).collect();
    k += cast_arena::<Fp8>("nonsat inside", &ok, CastFmt::Fp8, 9, 9, None, Some("test.nonsat"), None)?;
    let mut over = ok.clone();
    over[500] = dy((maxv + 1) << 9, 9);
    k += cast_arena::<Fp8>("nonsat over", &over, CastFmt::Fp8, 9, 9, None, Some("test.nonsat"), Some(500))?;
    Ok(k)
}

const CASES2: &[Case] = &[
    ("chain_random", case_chain_random),
    ("chain_edges", case_chain_edges),
    ("add", case_add),
    ("h_edge_arena", case_h_edge_arena),
    ("normed_arena", case_normed_arena),
    ("tail_arena", case_tail_arena),
    ("cast_arena", case_cast_arena),
    ("hedge_cf", case_hedge_cf),
    ("pre_edge_cf", case_pre_edge_cf),
    ("tail_cf", case_tail_cf),
    ("attn_req_cf", case_attn_req_cf),
    ("silu_gather_cf", case_silu_gather_cf),
    ("w5_d2h_copy_probe", case_w5_d2h_copy_probe),
    ("w5_edge_checks", case_w5_edge_checks),
];

#[cfg(feature = "cuda_kernels")]
#[test]
fn fwdm_mlpk_gk() {
    let mut fails = vec![];
    for (name, f) in CASES2 {
        match f() {
            Ok(k) => eprintln!("[FWDM-MLPK] {name} ok elements={k}"),
            Err(e) => {
                eprintln!("[FWDM-MLPK] {name} FAIL {e}");
                fails.push(format!("{name}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "fwdm_mlpk: {} failed: {fails:?}", fails.len());
}

// ---------------------------------------------------------------------------
// The h edge as an op group on arena regions (mlp.rs), against the pin.
// ---------------------------------------------------------------------------

use crate::gpu1to1::fwdmod::arena::{Alloc, Arena, Elem, Region, Sizer};
use crate::gpu1to1::fwdmod::mlp;
use crate::gpu1to1::fwdmod::refusal::RefusalWords;
use crate::gpu1to1::fwdmod::step::StepCx;

fn read_region(r: &Region, st: crate::gpu1to1::ak3_mem::Stream) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; r.bytes()];
    // SAFETY: the region lies inside the live arena; `out` holds its bytes.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h(out.as_mut_ptr() as *mut _, r.dev_ptr() as *const _, out.len(), st.raw()) };
    if rc != 0 { Err(format!("d2h rc {rc}")) } else { Ok(out) }
}

fn u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

struct OutCase {
    vals: Vec<B>,
    s_down: u32,
    declared_out: Option<u32>,
}

fn h_edge_arena(name: &str, hv: &[B], analytic: u32, block: usize, contract: usize, down_bits: u32, declared: Option<u32>, oc: Option<&OutCase>) -> Result<usize, String> {
    let n = hv.len();
    let cfg = mlp::HEdgeCfg { n, block, contract, analytic, declared_h_op: declared, down_bits };
    // One plan, run on a sizer and then on the arena.
    let plan = |a: &mut dyn Alloc| -> Result<(RefusalWords, Region, Region, Vec<Box<dyn crate::gpu1to1::fwdmod::step::Op>>, mlp::HEdgeOut, Option<Region>), String> {
        let rb = a.alloc_public("test.refusal", 256, Elem::U32).map_err(|e| format!("{e:?}"))?;
        let sc = a.alloc_public("test.scalars", 64, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let h = a.alloc_secret("test.h", n, Elem::Gl64).map_err(|e| format!("{e:?}"))?;
        let refusal = RefusalWords { base: rb, n_sites: 256 };
        let (mut ops, out) = mlp::plan_h_edge(a, refusal, sc, h, cfg).map_err(|e| format!("{e:?}"))?;
        let mut oreg = None;
        if let Some(c) = oc {
            let o = a.alloc_secret("test.out", c.vals.len(), Elem::Gl64).map_err(|e| format!("{e:?}"))?;
            ops.extend(mlp::plan_out_check(a, refusal, sc, &out, o, c.vals.len(), c.s_down, c.declared_out).map_err(|e| format!("{e:?}"))?);
            oreg = Some(o);
        }
        Ok((refusal, sc, h, ops, out, oreg))
    };
    let mut sz = Sizer::new();
    plan(&mut sz)?;
    let st = crate::gpu1to1::ak3_mem::Stream::compute();
    let mut arena = Arena::new(&sz, st).map_err(|e| format!("{e:?}"))?;
    let (refusal, sc, h, ops, out, oreg) = plan(&mut arena)?;
    let words = crate::backend::conv_to_u64(hv);
    // SAFETY: `h` holds n words inside the arena.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(h.dev_ptr() as *mut _, words.as_ptr() as *const _, n * 8, st.raw(), 0) };
    if rc != 0 {
        return Err(format!("{name}: h2d rc {rc}"));
    }
    if let (Some(o), Some(c)) = (oreg, oc) {
        let ow = crate::backend::conv_to_u64(&c.vals);
        // SAFETY: `o` holds the out words inside the arena.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(o.dev_ptr() as *mut _, ow.as_ptr() as *const _, ow.len() * 8, st.raw(), 0) };
        if rc != 0 {
            return Err(format!("{name}: out h2d rc {rc}"));
        }
    }
    for op in &ops {
        op.run(&StepCx { stream: st }).map_err(|e| format!("{name}: op {e:?}"))?;
    }
    let d_codes = read_region(&out.h_q, st)?;
    let d_op = u64s(&read_region(&out.h_op, st)?);
    let d_sc = u64s(&read_region(&sc, st)?);
    let d_ref: Vec<u32> = read_region(&refusal.base, st)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    // pin
    let pin = crate::gpu1to1::wf::host_scan_mode(hv, Frac(analytic), block, true).map_err(|e| format!("{name}: pin {e:?}"))?;
    let q = crate::cast::cast_values_blocked_checked::<B, Fp8>(hv, analytic, &pin.block_fracs, block).map_err(|_| format!("{name}: pin cast"))?;
    let want_codes: Vec<u8> = q.iter().map(|t| crate::dyadic::Dyadic::to_bits(*t) as u8).collect();
    if d_codes != want_codes {
        return Err(format!("{name}: codes differ"));
    }
    let re = crate::backend::conv_to_u64(&crate::cast::blocked_operand_field::<B, Fp8>(&q, &pin.block_fracs, block, pin.h_op_frac));
    if d_op != re {
        return Err(format!("{name}: operand differs"));
    }
    let h_s = zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&pin.block_fracs, pin.h_op_frac);
    let rd = crate::resident::mlp::sound::operand_reading(&q, &pin.block_fracs, block, pin.h_op_frac, h_s, contract);
    let get = |id: crate::gpu1to1::fwdmod::scalars::ScalarId| d_sc[id.0 as usize];
    let want = [
        (mlp::SC_H_OP_FRAC, pin.h_op_frac as u64),
        (mlp::SC_H_MIN_FB, *pin.block_fracs.iter().min().unwrap() as u64),
        (mlp::SC_H_MAX_FB, *pin.block_fracs.iter().max().unwrap() as u64),
        (mlp::SC_H_ROW_L1_BITS, rd.row_l1_bits as u64),
        (mlp::SC_H_MAX_BITS, rd.max_bits as u64),
        (mlp::SC_H_IMPLIED_BITS, (rd.row_l1_bits + down_bits) as u64),
    ];
    for (id, w) in want {
        if get(id) != w {
            return Err(format!("{name}: scalar {} = {} != {w}", id.0, get(id)));
        }
    }
    let bound_fired = rd.row_l1_bits + down_bits > crate::scale::MANTISSA_BITS;
    let nonzero: Vec<usize> = d_ref.iter().enumerate().filter(|(_, v)| **v != 0).map(|(i, _)| i).collect();
    let want_sites: Vec<usize> = if bound_fired { vec![1] } else { vec![] };
    let want_sites = match declared {
        Some(d) if d != pin.h_op_frac => { let mut v = want_sites; v.push(2); v }
        _ => want_sites,
    };
    let mut want_sites = want_sites;
    if let Some(c) = oc {
        let f = h_s + c.s_down;
        let bits = crate::scale::required_mantissa_bits(&c.vals, Frac(f));
        if get(mlp::SC_OUT_FRAC) != f as u64 {
            return Err(format!("{name}: out frac {} != {f}", get(mlp::SC_OUT_FRAC)));
        }
        if get(mlp::SC_OUT_BITS) != bits as u64 {
            return Err(format!("{name}: out bits {} != {bits}", get(mlp::SC_OUT_BITS)));
        }
        if bits > rd.row_l1_bits + down_bits || bits > crate::scale::MANTISSA_BITS {
            want_sites.push(3);
        }
        if matches!(c.declared_out, Some(d) if d != f) {
            want_sites.push(4);
        }
    }
    if nonzero != want_sites {
        return Err(format!("{name}: refusal sites fired {nonzero:?}, want {want_sites:?}"));
    }
    Ok(n)
}

fn case_h_edge_arena() -> Result<usize, String> {
    let mut r = Lcg(21);
    let mut k = 0;
    let hv: Vec<B> = (0..4096)
        .map(|i| {
            let b = if i % 997 == 3 { 50 } else { 38 };
            let m = (r.next() >> (64 - b)) as i64;
            dy(if r.next() & 1 == 1 { -m } else { m }, 24)
        })
        .collect();
    let pin = crate::gpu1to1::wf::host_scan_mode(&hv, Frac(24), 128, true).map_err(|e| format!("{e:?}"))?;
    // F1/F2 form: declared equals the scan; F0 form: nothing declared; a wrong declared value fires site 2.
    k += h_edge_arena("declared ok", &hv, 24, 128, 512, 9, Some(pin.h_op_frac), None)?;
    k += h_edge_arena("f0 form", &hv, 24, 128, 512, 9, None, None)?;
    k += h_edge_arena("declared wrong", &hv, 24, 128, 512, 9, Some(pin.h_op_frac + 1), None)?;
    k += h_edge_arena("bound refusal", &hv, 24, 128, 4096, 62, None, None)?;
    // out check: small values (no fire), then declared out frac wrong, then a 63-bit value (budget fires)
    let h_s = zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&pin.block_fracs, pin.h_op_frac);
    let f = h_s + 5;
    let small: Vec<B> = (0..2048).map(|i| dy((i as i64 % 1000) - 500, f)).collect();
    k += h_edge_arena("out ok", &hv, 24, 128, 512, 9, Some(pin.h_op_frac), Some(&OutCase { vals: small.clone(), s_down: 5, declared_out: Some(f) }))?;
    k += h_edge_arena("out frac wrong", &hv, 24, 128, 512, 9, None, Some(&OutCase { vals: small, s_down: 5, declared_out: Some(f + 1) }))?;
    let mut big: Vec<B> = (0..2048).map(|i| dy((i as i64 % 1000) - 500, f)).collect();
    big[7] = dy((1i64 << 62) + 1, f);
    k += h_edge_arena("out over budget", &hv, 24, 128, 512, 9, None, Some(&OutCase { vals: big, s_down: 5, declared_out: None }))?;
    Ok(k)
}

#[cfg(feature = "cuda_kernels")]
fn upload_resident(p: &mut crate::gpu_pipeline::GpuPipeline, vals: &[B]) -> Result<crate::gpu_pipeline::DeviceResident<B>, String> {
    let w = crate::backend::conv_to_u64(vals);
    let ptr = mlpk::alloc_u64(w.len()).map_err(|e| format!("alloc: {e:?}"))?;
    let gm = crate::gpu_ntt::GpuMatrix::from_device_secret(ptr as usize, w.len());
    // SAFETY: `ptr` holds `w.len()` u64 words on the main stream.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(ptr as *mut _, w.as_ptr() as *const _, w.len() * 8, Stream::main().raw(), 0)
    };
    if rc != 0 {
        return Err(format!("h2d rc {rc}"));
    }
    Ok(p.adopt_device(gm, Vec::new(), true))
}

#[cfg(feature = "cuda_kernels")]
fn read_resident_u64(r: &crate::gpu_pipeline::DeviceResident<B>) -> Result<Vec<u64>, String> {
    let v = crate::gpu1to1::mirror::from_resident(r).ok_or("not device resident")?;
    let mut out = vec![0u64; v.len()];
    // SAFETY: `v` holds `v.len()` u64 words on the main stream.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(out.as_mut_ptr() as *mut _, v.ptr() as *const _, out.len() * 8, Stream::main().raw(), 1)
    };
    if rc != 0 {
        return Err(format!("d2h rc {rc}"));
    }
    Ok(out)
}

#[cfg(feature = "cuda_kernels")]
fn case_hedge_cf() -> Result<usize, String> {
    use crate::gpu1to1::fwdmod::hedge_cf;
    use zkml_verifier::profile::Profile;

    let mut r = Lcg(9101);
    let mut k = 0usize;
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);

    // 1. Skewed multi-block random + zeros + negatives + subnormal/tie edges.
    let n = 4096usize;
    let d_ff = 512usize;
    let block = crate::scale::operand_block(n);
    let analytic = 24u32;
    let mut hv: Vec<B> = (0..n)
        .map(|i| {
            if i % 67 == 0 {
                return B::from(0u64);
            }
            let b = if i % 997 == 3 { 50 } else if i % 257 == 5 { 18 } else { 36 };
            let m = (r.next() >> (64 - b)) as i64;
            dy(if r.next() & 1 == 1 { -m } else { m }, analytic)
        })
        .collect();
    // Exact FP8 tie-to-even values at frac 24.
    hv[1] = dy((1i64 << 14) + (1i64 << 13), analytic);
    hv[2] = dy(-((1i64 << 14) + (1i64 << 13)), analytic);

    let h_dev = upload_resident(&mut p, &hv)?;
    let out_priv = hedge_cf::hedge_cf(&mut p, &h_dev, Frac(analytic), 9, d_ff, false, true)
        .map_err(|e| format!("hedge_cf priv: {e:?}"))?;
    let out_open = hedge_cf::hedge_cf(&mut p, &h_dev, Frac(analytic), 9, d_ff, true, false)
        .map_err(|e| format!("hedge_cf open: {e:?}"))?;

    let pin = crate::gpu1to1::wf::host_scan_mode(&hv, Frac(analytic), block, true)
        .map_err(|e| format!("pin: {e:?}"))?;
    let pin_q = crate::cast::cast_values_blocked_checked::<B, Fp8>(&hv, analytic, &pin.block_fracs, block)
        .map_err(|_| "pin cast".to_string())?;
    let pin_op = crate::backend::conv_to_u64(&crate::cast::blocked_operand_field::<B, Fp8>(
        &pin_q, &pin.block_fracs, block, pin.h_op_frac,
    ));
    let pin_hs = zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&pin.block_fracs, pin.h_op_frac);
    let pin_rd = crate::resident::mlp::sound::operand_reading(&pin_q, &pin.block_fracs, block, pin.h_op_frac, pin_hs, d_ff);

    if out_priv.h_frac != analytic || out_priv.h_op_frac != pin.h_op_frac || out_priv.h_s != pin_hs || out_priv.block != block {
        return Err(format!("hedge_cf scalars mismatch: got ({},{},{},{}) want ({},{},{},{})",
            out_priv.h_frac, out_priv.h_op_frac, out_priv.h_s, out_priv.block, analytic, pin.h_op_frac, pin_hs, block));
    }
    if !out_priv.h_q.is_empty() {
        return Err("hedge_cf priv returned non-empty h_q".into());
    }
    if out_open.h_q != pin_q {
        return Err("hedge_cf open h_q mismatch".into());
    }
    if read_resident_u64(&out_priv.h_op)? != pin_op || read_resident_u64(&out_open.h_op)? != pin_op {
        return Err("hedge_cf h_op device mismatch".into());
    }
    let bd = out_priv.bound_dev.download_on(Stream::main()).map_err(|e| format!("bd: {e:?}"))?;
    if bd != [pin_rd.row_l1_bits, pin_rd.max_bits, pin_rd.row_l1_bits + 9] {
        return Err(format!("hedge_cf bound_dev {bd:?} != {:?}", [pin_rd.row_l1_bits, pin_rd.max_bits, pin_rd.row_l1_bits + 9]));
    }
    k += n;

    // 2. Both FP8 grids (OCP448 vs Pierre480) direct check on boundary magnitudes 448..480.
    let grid_n = 256usize;
    let gv: Vec<B> = (0..grid_n).map(|i| dy(if i & 1 == 1 { -((440 + (i as i64 % 50)) << 4) } else { (440 + (i as i64 % 50)) << 4 }, 4)).collect();
    let gw = crate::backend::conv_to_u64(&gv);
    let g_dev = DevBuf::<u64>::upload_on(&gw, Class::Secret, Stream::main()).map_err(|e| format!("g up: {e:?}"))?;
    let fb0 = DevBuf::<u32>::upload_on(&[4u32], Class::Secret, Stream::main()).map_err(|e| format!("fb up: {e:?}"))?;
    let bf0 = DevBuf::<u64>::upload_on(&[1u64], Class::Secret, Stream::main()).map_err(|e| format!("bf up: {e:?}"))?;
    let p2_4 = crate::gpu1to1::model::a8::pow2(4).ok_or("pow2")?;
    for (grid_ocp, grid_e) in [(false, crate::fp8::Fp8Grid::Pierre480), (true, crate::fp8::Fp8Grid::Ocp448)] {
        let mut cbuf = DevBuf::<u8>::zeroed_on(grid_n, Class::Secret, Stream::main()).map_err(|e| format!("cb: {e:?}"))?;
        let mut obuf = DevBuf::<u64>::zeroed_on(grid_n, Class::Secret, Stream::main()).map_err(|e| format!("ob: {e:?}"))?;
        let mut rbuf = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main()).map_err(|e| format!("rb: {e:?}"))?;
        mlpk::set_stream(Stream::main().raw());
        // SAFETY: buffers allocated above with exact sizes.
        unsafe {
            mlpk::castb_cf(
                g_dev.ptr(), grid_n, p2_4, grid_n,
                fb0.ptr() as *const u32, bf0.ptr(),
                cbuf.ptr_mut() as *mut u8, obuf.ptr_mut(), rbuf.ptr_mut() as *mut u32, grid_ocp,
            )
            .map_err(|e| format!("castb grid {grid_ocp}: {e:?}"))?;
        }
        let got_c = cbuf.download_on(Stream::main()).map_err(|e| format!("dl c: {e:?}"))?;
        let got_o = obuf.download_on(Stream::main()).map_err(|e| format!("dl o: {e:?}"))?;
        let got_r = rbuf.download_on(Stream::main()).map_err(|e| format!("dl r: {e:?}"))?;
        if got_r[0] != 0 {
            return Err(format!("castb grid {grid_ocp} refused {}", got_r[0]));
        }
        for i in 0..grid_n {
            let mag = (440 + (i as u64 % 50)) << 4;
            let sign = (i & 1) == 1;
            let want = crate::fp8::Fp8::quantize_dyadic_on(grid_e, sign, mag, -4);
            let wb = crate::dyadic::Dyadic::to_bits(want) as u8;
            if got_c[i] != wb {
                return Err(format!("castb grid {grid_ocp} idx {i}: code {:02x} != {wb:02x}", got_c[i]));
            }
            let wf = crate::backend::conv_to_u64(&[crate::dyadic::Dyadic::to_field::<B>(want)])[0];
            if got_o[i] != wf {
                return Err(format!("castb grid {grid_ocp} idx {i}: reembed {} != {wf}", got_o[i]));
            }
        }
    }
    k += grid_n;

    // 3. All-zero buffer.
    let zv = vec![B::from(0u64); 512];
    let z_dev = upload_resident(&mut p, &zv)?;
    let zo = hedge_cf::hedge_cf(&mut p, &z_dev, Frac(16), 9, 64, false, true)
        .map_err(|e| format!("hedge_cf zero: {e:?}"))?;
    if zo.h_op_frac != 0 || zo.h_s != 9 || read_resident_u64(&zo.h_op)?.iter().any(|&w| w != 0) {
        return Err("hedge_cf zero mismatch".into());
    }
    k += 512;

    // 4. outbits_cf: pass, wall-7 bound refusal, budget refusal.
    let f = pin_hs + 5;
    let small: Vec<B> = (0..1024).map(|i| dy((i as i64 % 500) - 250, f)).collect();
    let s_dev = upload_resident(&mut p, &small)?;
    hedge_cf::outbits_cf(&s_dev, f, &out_priv.bound_dev).map_err(|e| format!("outbits pass: {e:?}"))?;
    let tight_b = DevBuf::<u32>::upload_on(&[4, 4, 4], Class::Secret, Stream::main()).map_err(|e| format!("tb: {e:?}"))?;
    if hedge_cf::outbits_cf(&s_dev, f, &tight_b).is_ok() {
        return Err("outbits_cf accepted bits > wall-7 bound".into());
    }
    let mut big = small;
    big[11] = dy((1i64 << 62) + 3, f);
    let b_dev = upload_resident(&mut p, &big)?;
    let loose_b = DevBuf::<u32>::upload_on(&[64, 64, 64], Class::Secret, Stream::main()).map_err(|e| format!("lb: {e:?}"))?;
    if hedge_cf::outbits_cf(&b_dev, f, &loose_b).is_ok() {
        return Err("outbits_cf accepted bits > MANTISSA_BITS".into());
    }

    // 5. Refusals & privacy checks.
    if hedge_cf::hedge_cf(&mut p, &h_dev, Frac(analytic), 62, d_ff, false, true).is_ok() {
        return Err("hedge_cf accepted spread > 62".into());
    }
    if hedge_cf::hedge_cf(&mut p, &h_dev, Frac(analytic), 9, d_ff, true, true).is_ok() {
        return Err("hedge_cf accepted want_h_q under private".into());
    }
    let mut hv_big = hv.clone();
    hv_big[33] = dy((1i64 << 62) + 5, analytic);
    let hbig_dev = upload_resident(&mut p, &hv_big)?;
    if hedge_cf::hedge_cf(&mut p, &hbig_dev, Frac(analytic), 9, d_ff, false, true).is_ok() {
        return Err("hedge_cf accepted |h| >= 2^62".into());
    }
    let mut pe = crate::gpu_pipeline::GpuPipeline::new();
    pe.set_lazy_mirror(false);
    if !pe.skip_witness_oracle() && hedge_cf::hedge_cf(&mut pe, &h_dev, Frac(analytic), 9, d_ff, false, true).is_ok() {
        return Err("hedge_cf accepted eager mirror under private".into());
    }
    let msg = hedge_cf::refusal_text(Profile::PrivateWeights, "fwd.mlp.hedge.edge", &crate::gpu1to1::core::DevErr::Shape("secret_12345"));
    if !msg.contains("W5-CF-REFUSED") || msg.contains("12345") {
        return Err(format!("refusal_text leaked under private: {msg}"));
    }
    Ok(k)
}

#[cfg(feature = "cuda_kernels")]
fn case_pre_edge_cf() -> Result<usize, String> {
    use crate::gpu1to1::fwdmod::hedge_cf;
    let mut r = Lcg(9202);
    let n = 2048usize;
    let frac = Frac(16);
    let nv: Vec<B> = (0..n).map(|i| if i % 31 == 0 { B::from(0u64) } else { dy(((r.next() >> 36) as i64) - (1 << 27), frac.get()) }).collect();
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);
    let n_dev = upload_resident(&mut p, &nv)?;
    let got = hedge_cf::pre_edge_cf(&mut p, &n_dev, frac).map_err(|e| format!("pre_edge_cf: {e:?}"))?;
    let mut p2 = crate::gpu_pipeline::GpuPipeline::new();
    let n_host = p2.adopt_resident_base(nv.clone());
    let pin = crate::resident::mlp::sound::cast_normed_operand(&mut p2, &n_host, frac);
    if got.frac != pin.frac || got.op_frac != pin.op_frac || got.s != pin.s || got.q != pin.q {
        return Err(format!("pre_edge_cf scalars/q mismatch: ({},{},{}) != ({},{},{})",
            got.frac, got.op_frac, got.s, pin.frac, pin.op_frac, pin.s));
    }
    let got_op = crate::backend::conv_to_u64(&p.materialize(&got.op));
    let pin_op = crate::backend::conv_to_u64(&p2.materialize(&pin.op));
    if got_op != pin_op {
        return Err("pre_edge_cf op mismatch".into());
    }
    // Over-budget refusal.
    let mut bad = nv;
    bad[5] = dy((1i64 << 62) + 7, frac.get());
    let b_dev = upload_resident(&mut p, &bad)?;
    if hedge_cf::pre_edge_cf(&mut p, &b_dev, frac).is_ok() {
        return Err("pre_edge_cf accepted bits > 62".into());
    }
    Ok(n)
}

#[cfg(feature = "cuda_kernels")]
fn case_tail_cf() -> Result<usize, String> {
    use crate::gpu1to1::fwdmod::hedge_cf;
    let mut r = Lcg(9303);
    let n = 2048usize;
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);

    let x2: Vec<B> = (0..n).map(|_| dy((((r.next() >> 40) as i64) - (1 << 23)) << 3, 14)).collect();
    let oc: Vec<B> = (0..n).map(|_| dy((((r.next() >> 42) as i64) - (1 << 21)) << 3, 14)).collect();
    let x2_d = upload_resident(&mut p, &x2)?;
    let oc_d = upload_resident(&mut p, &oc)?;
    let pin_x3: Vec<B> = x2.iter().zip(&oc).map(|(a, b)| *a + *b).collect();
    let pin_tight = crate::scale::guard_budget("tail pin", &pin_x3, Frac(14)).map_err(|e| e)?.get();
    if pin_tight >= 14 {
        return Err(format!("tail_cf fixture tight {pin_tight} not < 14"));
    }

    let (x3_t, f_t) = hedge_cf::tail_cf(&mut p, &x2_d, &oc_d, Frac(14), false, true)
        .map_err(|e| format!("tail_cf tight: {e:?}"))?;
    let (x3_c, f_c) = hedge_cf::tail_cf(&mut p, &x2_d, &oc_d, Frac(14), true, true)
        .map_err(|e| format!("tail_cf comm: {e:?}"))?;
    if f_t != pin_tight || f_c != 14 {
        return Err(format!("tail_cf frac ({f_t},{f_c}) != ({pin_tight},14)"));
    }
    let want_u = crate::backend::conv_to_u64(&pin_x3);
    if read_resident_u64(&x3_t)? != want_u || read_resident_u64(&x3_c)? != want_u {
        return Err("tail_cf x3 mismatch".into());
    }
    // Over-budget refusal.
    let mut x2_bad = x2;
    x2_bad[9] = dy((1i64 << 62) + 1, 14);
    let x2_bd = upload_resident(&mut p, &x2_bad)?;
    if hedge_cf::tail_cf(&mut p, &x2_bd, &oc_d, Frac(14), true, true).is_ok() {
        return Err("tail_cf accepted over-budget x3".into());
    }
    Ok(n)
}

#[cfg(feature = "cuda_kernels")]
fn case_attn_req_cf() -> Result<usize, String> {
    use crate::gpu1to1::fwdmod::hedge_cf::AttnReqLayer;
    let mut r = Lcg(9404);
    let s = 32usize;
    let cols = 64usize;
    let n = s * cols;
    let inv2 = crate::wide::pow2::<B>(-1);
    let inv2_w = crate::backend::conv_to_u64(&[inv2])[0];
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);

    let ups = [0u32, 1u32, 8u32, 22u32];
    let nfs = [9u32, 12u32, 9u32, 6u32];
    let mut denoms: Vec<Vec<u128>> = Vec::new();
    let mut av_ints: Vec<Vec<i128>> = Vec::new();
    let mut av_devs = Vec::new();
    for h in 0..4 {
        let mut d = Vec::with_capacity(s);
        for row in 0..s {
            d.push(if row == 0 {
                16u128
            } else if row == 1 {
                1u128 << 30
            } else {
                ((r.next() >> 28) as u128).max(1u128 << 10)
            });
        }
        let mut ints = Vec::with_capacity(n);
        let mut fields = Vec::with_capacity(n);
        for row in 0..s {
            for col in 0..cols {
                let v: i64 = if row == 0 && col < 8 {
                    // Exact ties (halfway) for d=16 plus large |av| within |q| < 2^64.
                    match col {
                        0 => 0,
                        1 => 8,
                        2 => -8,
                        3 => 24,
                        4 => -24,
                        5 => 40,
                        6 => -40,
                        _ => (1i64 << (45 - ups[h].min(24))) - 1,
                    }
                } else if row == 1 && col == 0 {
                    // Near-2^50 |av| with large denominator (row 1 has d ~ 2^35).
                    (1i64 << 49) - 1
                } else {
                    let m = (r.next() >> 22) as i64;
                    if r.next() & 1 == 1 { -m } else { m }
                };
                ints.push(v as i128);
                fields.push(dy(v, nfs[h]));
            }
        }
        av_devs.push(upload_resident(&mut p, &fields)?);
        av_ints.push(ints);
        denoms.push(d);
    }

    let drefs: Vec<&[u128]> = denoms.iter().map(|v| v.as_slice()).collect();
    let mut layer_priv = AttnReqLayer::new(&drefs, s).map_err(|e| format!("new priv: {e:?}"))?;
    let mut layer_open = AttnReqLayer::new(&drefs, s).map_err(|e| format!("new open: {e:?}"))?;
    let mut outs_priv = Vec::new();
    for h in 0..4 {
        let (avn_p, cp) = layer_priv.run_head(&mut p, h, &av_devs[h], nfs[h], ups[h], cols, inv2_w, false, true)
            .map_err(|e| format!("run_head priv {h}: {e:?}"))?;
        if !cp.is_empty() {
            return Err("attn_req_cf priv returned cells".into());
        }
        let (avn_o, co) = layer_open.run_head(&mut p, h, &av_devs[h], nfs[h], ups[h], cols, inv2_w, true, false)
            .map_err(|e| format!("run_head open {h}: {e:?}"))?;
        let pin_cells = p.requant_head(&av_ints[h], &denoms[h], ups[h], s, cols);
        let pin_q: Vec<B> = pin_cells
            .iter()
            .map(|c| if c.q_sign { -B::from(c.q_mag) * inv2 } else { B::from(c.q_mag) * inv2 })
            .collect();
        let pin_u = crate::backend::conv_to_u64(&pin_q);
        if co != pin_cells {
            return Err(format!("attn_req_cf open cells mismatch head {h}"));
        }
        if read_resident_u64(&avn_o)? != pin_u {
            return Err(format!("attn_req_cf open quot mismatch head {h}"));
        }
        outs_priv.push((avn_p, pin_u));
    }
    layer_priv.finish().map_err(|e| format!("finish priv: {e:?}"))?;
    layer_open.finish().map_err(|e| format!("finish open: {e:?}"))?;
    for (h, (avn_p, pin_u)) in outs_priv.iter().enumerate() {
        if read_resident_u64(avn_p)? != *pin_u {
            return Err(format!("attn_req_cf priv quot mismatch head {h}"));
        }
    }

    // Refusal tests: den == 0, den >= 2^62, |av| >= 2^50, |q| >= 2^64, want_cells under private.
    let zero_d = vec![0u128; s];
    if AttnReqLayer::new(&[zero_d.as_slice()], s).is_ok() {
        return Err("attn_req_cf accepted denom == 0".into());
    }
    let big_d = vec![1u128 << 62; s];
    if AttnReqLayer::new(&[big_d.as_slice()], s).is_ok() {
        return Err("attn_req_cf accepted denom >= 2^62".into());
    }
    let one_d = vec![1u128; s];
    let mut l_bad = AttnReqLayer::new(&[one_d.as_slice()], s).map_err(|e| format!("l_bad: {e:?}"))?;
    if l_bad.run_head(&mut p, 0, &av_devs[0], nfs[0], 0, cols, inv2_w, true, true).is_ok() {
        return Err("attn_req_cf accepted want_cells under private".into());
    }
    let mut big_av = vec![B::from(0u64); n];
    big_av[3] = dy(1i64 << 50, 9);
    let big_av_d = upload_resident(&mut p, &big_av)?;
    let _ = l_bad.run_head(&mut p, 0, &big_av_d, 9, 0, cols, inv2_w, false, true)
        .map_err(|e| format!("launch big_av: {e:?}"))?;
    if l_bad.finish().is_ok() {
        return Err("attn_req_cf accepted |av| >= 2^50".into());
    }
    let mut ovf_av = vec![B::from(0u64); n];
    ovf_av[5] = dy((1i64 << 49) - 1, 9);
    let ovf_av_d = upload_resident(&mut p, &ovf_av)?;
    let mut l_ovf = AttnReqLayer::new(&[one_d.as_slice()], s).map_err(|e| format!("l_ovf: {e:?}"))?;
    let _ = l_ovf.run_head(&mut p, 0, &ovf_av_d, 9, 20, cols, inv2_w, false, true)
        .map_err(|e| format!("launch ovf: {e:?}"))?;
    if l_ovf.finish().is_ok() {
        return Err("attn_req_cf accepted |q| >= 2^64".into());
    }
    Ok(4 * n)
}

#[cfg(feature = "cuda_kernels")]
fn case_w5_d2h_copy_probe() -> Result<usize, String> {
    use crate::gpu1to1::ak3_mem;
    use crate::gpu1to1::fwdmod::hedge_cf::{self, AttnReqLayer};
    use crate::gpu_ntt::{secret_dl, SCRUB_READBACK};
    use std::collections::BTreeMap;

    // Parse exact allowed (line_number, expected_bytes) from `// D2H-SITE <tag>` in hedge_cf.rs.
    let src = include_str!("../fwdmod/hedge_cf.rs");
    let expected_bytes_for = |tag: &str| -> Option<u64> {
        match tag {
            "hedge_cf.refuse" => Some(12),
            "hedge_cf.words" => Some(8), // words[0..2] (F, F_lo) ONLY; words[2] stays on device
            "outbits_cf.refuse" | "pre_edge_cf.refuse" | "pre_edge_cf.op_out"
            | "tail_cf.refuse" | "tail_cf.frac_out" | "attn_req_cf.err" => Some(4),
            _ => None,
        }
    };
    let mut allowed: BTreeMap<u32, (String, u64)> = BTreeMap::new();
    for (idx, line) in src.lines().enumerate() {
        if let Some(pos) = line.find("// D2H-SITE ") {
            let tag = line[pos + "// D2H-SITE ".len()..].split_whitespace().next().unwrap_or("");
            let want = expected_bytes_for(tag)
                .ok_or_else(|| format!("unknown D2H-SITE tag `{tag}` at line {}", idx + 1))?;
            allowed.insert((idx + 1) as u32, (tag.to_string(), want));
        }
    }
    if allowed.len() != 8 {
        return Err(format!("expected 8 D2H-SITE lines in hedge_cf.rs, found {}", allowed.len()));
    }

    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);
    let mut r = Lcg(0xC091_940B);
    let (n, d_ff, analytic, s, cols) = (2048usize, 64usize, 12u32, 32usize, 64usize);
    let hv: Vec<B> = (0..n).map(|_| dy(((r.next() >> 44) as i64) - (1 << 19), analytic)).collect();
    let h_dev = upload_resident(&mut p, &hv)?;
    let small: Vec<B> = (0..n).map(|i| dy((i as i64 % 200) - 100, 14)).collect();
    let s_dev = upload_resident(&mut p, &small)?;
    let x2_v: Vec<B> = (0..n).map(|_| dy(((r.next() >> 46) as i64) - (1 << 17), 14)).collect();
    let oc_v: Vec<B> = (0..n).map(|_| dy(((r.next() >> 46) as i64) - (1 << 17), 14)).collect();
    let x2_d = upload_resident(&mut p, &x2_v)?;
    let oc_d = upload_resident(&mut p, &oc_v)?;
    let av_v: Vec<B> = (0..s * cols).map(|_| dy(((r.next() >> 46) as i64) - (1 << 17), 9)).collect();
    let av_d = upload_resident(&mut p, &av_v)?;
    let den: Vec<u128> = (0..s).map(|_| ((r.next() >> 30) as u128).max(16)).collect();
    let inv2_w = crate::backend::conv_to_u64(&[crate::wide::pow2::<B>(-12)])[0];
    let tab_v: Vec<B> = (0..256u64).map(|i| B::from(i * 1009 + 7)).collect();
    let tab_dev = upload_resident(&mut p, &tab_v)?;

    let _hooks = ak3_mem::pool_iso::hooks();
    let before = ak3_mem::d2h_sites();
    let sdl0 = secret_dl::sites().len();
    let led0 = p.ledger();

    // Run all 5 W5 sites under hiding = true.
    let h_out = hedge_cf::hedge_cf(&mut p, &h_dev, Frac(analytic), 9, d_ff, false, true)
        .map_err(|e| format!("probe hedge_cf: {e:?}"))?;
    hedge_cf::outbits_cf(&s_dev, 14, &h_out.bound_dev)
        .map_err(|e| format!("probe outbits_cf: {e:?}"))?;
    let _op_frac = hedge_cf::pre_edge_prep_cf(&s_dev, Frac(14))
        .map_err(|e| format!("probe pre_edge_prep_cf: {e:?}"))?;
    let (x3_dev, _x3_frac) = hedge_cf::tail_cf(&mut p, &x2_d, &oc_d, Frac(14), true, true)
        .map_err(|e| format!("probe tail_cf: {e:?}"))?;
    let mut req_layer = AttnReqLayer::new(&[den.as_slice()], s)
        .map_err(|e| format!("probe attn_req new: {e:?}"))?;
    let (avn_dev, cells) = req_layer
        .run_head(&mut p, 0, &av_d, 9, 3, cols, inv2_w, false, true)
        .map_err(|e| format!("probe attn_req head: {e:?}"))?;
    if !cells.is_empty() {
        return Err("probe attn_req returned host cells under hiding".into());
    }
    req_layer.finish().map_err(|e| format!("probe attn_req finish: {e:?}"))?;
    let silu_dev = hedge_cf::silu_gather_cf(&mut p, &tab_dev, &h_dev, analytic, 0, true)
        .map_err(|e| format!("probe silu_gather_cf: {e:?}"))?;

    let after = ak3_mem::d2h_sites();
    let sdl1 = secret_dl::sites().len();
    let led1 = p.ledger();

    if sdl1 != sdl0 {
        return Err(format!("W5 hiding path called GpuMatrix::download_u64 on Secret output: delta={}", sdl1 - sdl0));
    }
    if led1.d2h_calls != led0.d2h_calls {
        return Err(format!("W5 hiding path moved pipeline d2h_calls: {} -> {}", led0.d2h_calls, led1.d2h_calls));
    }

    let mut seen_sites: BTreeMap<u32, u64> = BTreeMap::new();
    let mut total_d2h_bytes = 0u64;
    for (&(file, line, bytes), &cnt) in &after {
        let prev = before.get(&(file, line, bytes)).copied().unwrap_or(0);
        if cnt <= prev {
            continue;
        }
        let dc = cnt - prev;
        if !file.ends_with("hedge_cf.rs") {
            return Err(format!("unexpected D2H outside hedge_cf.rs: {file}:{line} bytes={bytes} count={dc}"));
        }
        let Some((tag, want_bytes)) = allowed.get(&line) else {
            return Err(format!("unexpected D2H at unmarked line {file}:{line} bytes={bytes}"));
        };
        if bytes != *want_bytes {
            return Err(format!("D2H size mismatch at {tag} ({file}:{line}): got {bytes} B, want {want_bytes} B"));
        }
        *seen_sites.entry(line).or_insert(0) += dc;
        total_d2h_bytes += bytes * dc;
    }
    if seen_sites.len() != 8 || total_d2h_bytes != 44 {
        return Err(format!("expected all 8 D2H-SITE entries totaling 44 B, got {} sites {} B", seen_sites.len(), total_d2h_bytes));
    }

    // Positive control 1: materializing a returned Secret output MUST trip secret_dl and ledger.
    let _leaked = p.materialize(&h_out.h_op);
    if secret_dl::sites().len() <= sdl1 || p.ledger().d2h_calls <= led1.d2h_calls {
        return Err("control 1 failed: materialize on Secret output was not caught by copy probe".into());
    }

    // Positive control 2: downloading a Secret scratch DevBuf MUST trip the D2H-SITE whitelist.
    let snap_c2 = ak3_mem::d2h_sites();
    let c2_s = ak3_mem::Stream::compute();
    let secret_scratch = ak3_mem::DevBuf::<u64>::zeroed_on(4, ak3_mem::Class::Secret, c2_s)
        .map_err(|e| format!("c2 alloc: {e:?}"))?;
    let _leaked_s = secret_scratch.download_on(c2_s).map_err(|e| format!("c2 dl: {e:?}"))?;
    let after_c2 = ak3_mem::d2h_sites();
    let caught_c2 = after_c2.iter().any(|(&(file, line, bytes), &cnt)| {
        cnt > snap_c2.get(&(file, line, bytes)).copied().unwrap_or(0)
            && (!file.ends_with("hedge_cf.rs") || !allowed.contains_key(&line))
    });
    if !caught_c2 {
        return Err("control 2 failed: Secret scratch DevBuf download was not caught by whitelist".into());
    }

    // Positive control 3: source-level D2H audit on hedge_cf.rs + planted-copy controls.
    let scan_src = |text: &str| -> Result<(), String> {
        if text.contains("words.download(") || text.contains("words.download_on(") {
            return Err("raw words download found".into());
        }
        let mut open_hits = [0usize; 4];
        let open_pats = ["codes.download_on(", "qmag.download_on(", "rmag.download_on(", "flg.download_on("];
        for (i, ln) in text.lines().enumerate() {
            let t = ln.trim();
            if t.starts_with("//") {
                continue;
            }
            if t.contains(".download(") || t.contains(".download_on(") {
                let mut matched = false;
                for (k, pat) in open_pats.iter().enumerate() {
                    if t.contains(pat) {
                        open_hits[k] += 1;
                        matched = true;
                        if open_hits[k] > 1 {
                            return Err(format!("duplicate open-only {pat} at line {}: {t}", i + 1));
                        }
                    }
                }
                if !matched {
                    return Err(format!("unwhitelisted download at line {}: {t}", i + 1));
                }
            }
            if t.contains("d2h_u32_words(") && !t.starts_with("fn d2h_u32_words(") && !t.contains("// D2H-SITE ") {
                return Err(format!("untagged d2h_u32_words at line {}: {t}", i + 1));
            }
        }
        Ok(())
    };
    scan_src(src)?;
    let planted_src = format!("{src}\nlet _leak = glob.download_on(Stream::main())?;\n");
    if scan_src(&planted_src).is_ok() {
        return Err("control 3 failed: planted glob download_on was not caught by source audit".into());
    }
    let planted_dup = format!("{src}\nlet _leak = codes.download_on(Stream::main())?;\n");
    if scan_src(&planted_dup).is_ok() {
        return Err("control 3b failed: duplicate codes download_on was not caught by source audit".into());
    }

    // 7.3 SCRUB_READBACK: every returned Secret GpuMatrix reads all zero on drop.
    for (name, dev, want_len) in [
        ("hedge_cf.h_op", h_out.h_op, n),
        ("tail_cf.x3", x3_dev, n),
        ("attn_req_cf.av_norm", avn_dev, s * cols),
        ("silu_gather_cf.out", silu_dev, n),
    ] {
        SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
        drop(dev);
        let back = SCRUB_READBACK
            .with(|c| c.borrow_mut().take())
            .ok_or_else(|| format!("{name}: SCRUB_READBACK did not run (not Class::Secret)"))?;
        if back.len() != want_len || back.iter().any(|&w| w != 0) {
            return Err(format!("{name}: freed device buffer not all zero"));
        }
    }
    Ok(n)
}

#[cfg(feature = "cuda_kernels")]
fn case_w5_edge_checks() -> Result<usize, String> {
    use crate::gpu1to1::fwdmod::hedge_cf::{self, AttnReqLayer};
    use crate::gpu1to1::fwdmod::mlpk;

    // 1. K2 / 7.3: castb_cf r1-only refusal (bypassing hchk_cf) MUST return strict boolean 1,
    // never a Secret-derived element index (tested at positions 0, 73, 127).
    let cn = 128usize;
    let p2_4 = crate::gpu1to1::model::a8::pow2(4).ok_or("pow2(4)")?;
    let fb0 = DevBuf::<u32>::upload_on(&[4u32], Class::Secret, Stream::main()).map_err(|e| format!("fb0: {e:?}"))?;
    let bf0 = DevBuf::<u64>::upload_on(&[1u64], Class::Secret, Stream::main()).map_err(|e| format!("bf0: {e:?}"))?;
    for bad_idx in [0usize, 73usize, 127usize] {
        let mut hv = vec![B::from(0u64); cn];
        hv[bad_idx] = dy((1i64 << 62) + 9, 4);
        let hw = crate::backend::conv_to_u64(&hv);
        let h_dev = DevBuf::<u64>::upload_on(&hw, Class::Secret, Stream::main()).map_err(|e| format!("h_dev: {e:?}"))?;
        let mut codes = DevBuf::<u8>::zeroed_on(cn, Class::Secret, Stream::main()).map_err(|e| format!("codes: {e:?}"))?;
        let mut out = DevBuf::<u64>::zeroed_on(cn, Class::Secret, Stream::main()).map_err(|e| format!("out: {e:?}"))?;
        let mut refuse = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main()).map_err(|e| format!("refuse: {e:?}"))?;
        mlpk::set_stream(Stream::main().raw());
        // SAFETY: buffers allocated above with exact sizes.
        unsafe {
            mlpk::castb_cf(
                h_dev.ptr(), cn, p2_4, cn,
                fb0.ptr() as *const u32, bf0.ptr(),
                codes.ptr_mut() as *mut u8, out.ptr_mut(), refuse.ptr_mut() as *mut u32, true,
            )
            .map_err(|e| format!("castb_cf r1 idx {bad_idx}: {e:?}"))?;
        }
        let rf = refuse.download_on(Stream::main()).map_err(|e| format!("r1 dl: {e:?}"))?;
        if rf != [1u32] {
            return Err(format!("K2 violation: castb_cf r1 at idx {bad_idx} returned {rf:?}, want strict [1]"));
        }
    }

    // 2. 7.3: normal-binade half-ULP ties with fb < tf across heterogeneous blocks.
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);
    let (n, d_ff, analytic) = (512usize, 64usize, 12u32);
    let block = crate::scale::operand_block(n);
    if block >= n {
        return Err(format!("expected multi-block fixture, got block={block} n={n}"));
    }
    let mut hv = vec![dy(10 << 12, analytic); n];
    // Block 0 has larger max -> larger fb[0] = tf (11); block 1 has smaller max -> fb[1] = 7 < tf.
    hv[0] = dy(200 << 12, analytic);
    // Exact normal-binade halfway ties inside block 1 (fb[1] = 7 < tf = 11; ULP scales by 2^7).
    for (j, &(val, sign)) in [
        (17i64 << 6, false),
        (19i64 << 6, false),
        (17i64 << 6, true),
        (19i64 << 6, true),
        (17i64 << 7, false),
        (19i64 << 7, true),
        (17i64 << 8, false),
        (19i64 << 8, true),
    ]
    .iter()
    .enumerate()
    {
        hv[block + j] = dy(if sign { -val } else { val }, analytic);
    }
    let pin = crate::gpu1to1::wf::host_scan_mode(&hv, Frac(analytic), block, true)
        .map_err(|e| format!("normal-binade pin: {e:?}"))?;
    if pin.block_fracs[1] >= pin.h_op_frac {
        return Err(format!("fixture did not hit fb < tf: fb1={} tf={}", pin.block_fracs[1], pin.h_op_frac));
    }
    let h_dev = upload_resident(&mut p, &hv)?;
    let got = hedge_cf::hedge_cf(&mut p, &h_dev, Frac(analytic), 9, d_ff, true, false)
        .map_err(|e| format!("normal-binade tie hedge_cf: {e:?}"))?;
    let pin_q = crate::cast::cast_values_blocked_checked::<B, Fp8>(&hv, analytic, &pin.block_fracs, block)
        .map_err(|e| format!("pin cast blocked: {e:?}"))?;
    if got.h_q != pin_q || got.h_op_frac != pin.h_op_frac {
        return Err("normal-binade tie with fb < tf mismatched pin".into());
    }
    let pin_op = crate::backend::conv_to_u64(&crate::cast::blocked_operand_field::<B, Fp8>(
        &pin_q, &pin.block_fracs, block, pin.h_op_frac,
    ));
    if read_resident_u64(&got.h_op)? != pin_op {
        return Err("normal-binade tie h_op device mismatch".into());
    }

    // 3. 7.3: AttnReqLayer::run_head host refusal on up >= REQUANT_MAX_UP (64).
    let (s, cols) = (16usize, 32usize);
    let den = vec![16u128; s];
    let av_d = upload_resident(&mut p, &vec![B::from(0u64); s * cols])?;
    let inv2_w = crate::backend::conv_to_u64(&[crate::wide::pow2::<B>(-12)])[0];
    let mut layer = AttnReqLayer::new(&[den.as_slice()], s).map_err(|e| format!("up64 new: {e:?}"))?;
    if layer.run_head(&mut p, 0, &av_d, 9, crate::resident::attn::ops::REQUANT_MAX_UP, cols, inv2_w, false, true).is_ok() {
        return Err("attn_req_cf accepted up == REQUANT_MAX_UP (64)".into());
    }
    if layer.run_head(&mut p, 0, &av_d, 9, 99, cols, inv2_w, false, true).is_ok() {
        return Err("attn_req_cf accepted up == 99".into());
    }

    Ok(cn + n)
}

#[cfg(feature = "cuda_kernels")]
fn case_silu_gather_cf() -> Result<usize, String> {
    use crate::gpu1to1::fwdmod::{hedge_cf, mlpk};
    use crate::resident::mlp::sound::silu_index;

    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    p.set_lazy_mirror(true);

    // Distinct 256-entry public table so any rank mismatch is immediately visible.
    let tab_v: Vec<B> = (0..256u64).map(|i| B::from((i + 1) * 0x0001_0001u64 + 17)).collect();
    let tab_u64 = crate::backend::conv_to_u64(&tab_v);
    let tab_dev = upload_resident(&mut p, &tab_v)?;

    // Build exhaustive edge + random vector covering 0, +-1, subnormal/normal edges,
    // exact ties, saturation (432, 448, 464, 480, 500), +-2^61, non-dyadic >= 2^62.
    let mut r = Lcg(0x5110_C0DE);
    let mut vals: Vec<B> = Vec::with_capacity(4096);
    let fixed_frac = 12u32;
    let special_mags: &[i64] = &[
        0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256,
        (1 << 12) - 1, 1 << 12, (1 << 12) + 1,
        432 << 12, 440 << 12, 448 << 12, 456 << 12, 464 << 12, 480 << 12, 512 << 12,
        (1 << 40) - 1, 1 << 40, (1 << 61) - 1, 1 << 61, (1 << 62) - 1,
    ];
    for &m in special_mags {
        vals.push(dy(m, fixed_frac));
        if m != 0 {
            vals.push(dy(-m, fixed_frac));
        }
    }
    // Non-dyadic field values (|v| >= 2^62 in signed representation).
    let two62 = B::from(1u64 << 62);
    vals.push(two62);
    vals.push(-two62);
    vals.push(B::from((1u64 << 62) + 12345));
    // Random values across multiple scales so all 256 ranks are exercised.
    while vals.len() < 4096 {
        let shift = (r.next() % 32) as u32;
        let mag = (r.next() >> (64 - shift.max(1))) as i64;
        let sgn = if (r.next() & 1) == 0 { 1i64 } else { -1i64 };
        vals.push(dy(sgn.saturating_mul(mag), fixed_frac));
    }

    let gate_dev = upload_resident(&mut p, &vals)?;
    let mut total = 0usize;
    for &(gfrac, gshift) in &[
        (0u32, 0i64),
        (9, 0),
        (12, 0),
        (12, -5),
        (12, 6),
        (14, -10),
        (30, 8),
        (62, 0),
        (63, 0),
    ] {
        let out_priv = hedge_cf::silu_gather_cf(&mut p, &tab_dev, &gate_dev, gfrac, gshift, true)
            .map_err(|e| format!("silu_gather_cf priv ({gfrac},{gshift}): {e:?}"))?;
        let out_open = hedge_cf::silu_gather_cf(&mut p, &tab_dev, &gate_dev, gfrac, gshift, false)
            .map_err(|e| format!("silu_gather_cf open ({gfrac},{gshift}): {e:?}"))?;
        let got_priv = read_resident_u64(&out_priv)?;
        let got_open = read_resident_u64(&out_open)?;
        if got_priv != got_open {
            return Err(format!("silu_gather_cf priv != open at ({gfrac},{gshift})"));
        }
        let want: Vec<u64> = vals.iter().map(|&v| tab_u64[silu_index(v, gfrac, gshift)]).collect();
        if got_priv != want {
            let idx = got_priv.iter().zip(&want).position(|(a, b)| a != b).unwrap();
            return Err(format!(
                "silu_gather_cf mismatch at ({gfrac},{gshift}) i={idx}: got={} want={} ref_rank={}",
                got_priv[idx],
                want[idx],
                silu_index(vals[idx], gfrac, gshift),
            ));
        }
        total += vals.len();
    }

    // Also test Pierre480 saturation path (`ocp = 0`) directly via FFI against OCP448 (`ocp = 1`).
    {
        let p480_vals: Vec<B> = [432i64, 448, 456, 464, 472, 480, 496, -448, -464, -480]
            .iter()
            .map(|&m| dy(m, 0))
            .collect();
        let g480 = upload_resident(&mut p, &p480_vals)?;
        let gh = g480.device_handle().ok_or("g480 handle")?;
        let th = tab_dev.device_handle().ok_or("tab handle")?;
        let s = Stream::main();
        mlpk::set_stream(s.raw());
        let mut out_ocp = DevBuf::<u64>::zeroed_on(p480_vals.len(), Class::Work, s)
            .map_err(|e| format!("out_ocp: {e:?}"))?;
        let mut out_p480 = DevBuf::<u64>::zeroed_on(p480_vals.len(), Class::Work, s)
            .map_err(|e| format!("out_p480: {e:?}"))?;
        // SAFETY: valid device buffers of length p480_vals.len() and 256 on main stream.
        unsafe {
            mlpk::silu_gather_cf(gh.dev_ptr(), th.dev_ptr(), p480_vals.len(), 1u64, 0, true, true, out_ocp.ptr_mut())
                .map_err(|e| format!("ocp=1: {e:?}"))?;
            mlpk::silu_gather_cf(gh.dev_ptr(), th.dev_ptr(), p480_vals.len(), 1u64, 0, true, false, out_p480.ptr_mut())
                .map_err(|e| format!("ocp=0: {e:?}"))?;
        }
        let go = out_ocp.download_on(s).map_err(|e| format!("dl ocp: {e:?}"))?;
        let gp = out_p480.download_on(s).map_err(|e| format!("dl p480: {e:?}"))?;
        // Under OCP448, 472/480/496 all saturate to 448; under Pierre480, 472 rounds to 480 != 448 and 496 saturates to 480.
        if go[4] != go[1] || go[5] != go[1] || go[6] != go[1] || gp[4] != gp[5] || gp[5] == gp[1] || gp[6] != gp[5] {
            return Err(format!("ocp/pierre480 saturation check failed: ocp={go:?} p480={gp:?}"));
        }
        total += p480_vals.len();
    }

    // Refusal check: hiding=true MUST refuse eager mirror (!skip_witness_oracle).
    let mut pe = crate::gpu_pipeline::GpuPipeline::new();
    pe.set_lazy_mirror(false);
    if !pe.skip_witness_oracle()
        && hedge_cf::silu_gather_cf(&mut pe, &tab_dev, &gate_dev, 12, 0, true).is_ok()
    {
        return Err("silu_gather_cf accepted eager mirror under private".into());
    }

    Ok(total)
}
