//! A6: matmul, norm and RoPE reductions (hooks H30-H32). Each hook has the
//! same arguments and return as the function it twins, in `Option`. All device
//! work goes before the absorb.
//!
//! Built: H30 (matmul top, bt), H31' (rowscale), H32 (rope). The other norm
//! provers (`drmsnorm_reduce`, `prove_rmsnorm_*chained_ext`) have no hook:
//! only the training and `stark::*` host provers reach them.

use crate::gpu1to1::a6_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult, B, E, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::DevView;
use crate::gpu1to1::{k3, mirror};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::{EvalClaim, Matrix};
use crate::resident::reduce::{
    eq_weights_ext, MatmulBtReduceProof, MatmulReduceProof, RowscaleReduceProof,
};
use crate::stark::attn::ext::GenRopeProofExt;
use crate::transcript::Transcript;
use zkml_reduction::resident::reduce::absorb_row_scales;

pub const KEYS: &[&str] = &["sub.1to1.a6.matmul", "sub.1to1.a6.norm", "sub.1to1.a6.rope"];

/// A restricted operand: the device copy (if K3 made one) and its host copy,
/// the resume source of `prove2`.
pub(crate) struct Opnd {
    pub dev: Option<DevView<E>>,
    pub host: Vec<E>,
}

impl Opnd {
    fn src(&self) -> k3::Src<'_, E> {
        match &self.dev {
            Some(d) => k3::Src::Dev { dev: d.clone(), host: Some(&self.host) },
            None => k3::Src::Host(&self.host),
        }
    }
}

/// `restrict(m, eq(r))` by `k3::eq` and `k3::restrict`. With no device copy
/// of `m` (`from_resident` gives `None`) the pin's own restrict runs.
pub(crate) fn restrict_opnd(
    p: &mut GpuPipeline,
    m: &DeviceResident<B>,
    r: &[E],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    at: &'static str,
) -> DevResult<Opnd> {
    inject(at)?;
    if let Some(mv) = mirror::from_resident(m) {
        let eq_d = k3::eq(r, Stream::main())?;
        let d = k3::restrict(&mv, &eq_d.view(), rows, cols, collapse_rows, Stream::main())?;
        let host = d.download()?;
        return Ok(Opnd { dev: Some(d.view()), host });
    }
    inject("restrict.host")?;
    let out = p.restrict(m, &eq_weights_ext(r), rows, cols, collapse_rows);
    Ok(Opnd { dev: None, host: p.materialize_ext(&out) })
}

/// H30 (`resident/reduce.rs`, first statement of `matmul_reduce_top`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn hook_matmul_reduce_top(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    point: &[E],
    t: &mut Transcript,
) -> Option<(E, EvalClaim<E>, EvalClaim<E>, MatmulReduceProof)> {
    let mut pr = TwinProbe::new("sub.1to1.a6.matmul");
    let (a_rows, k, b_cols) = (1usize << n_a_row_vars, 1usize << n_k_vars, 1usize << n_b_col_vars);
    if a.len() != a_rows * k || b.len() != k * b_cols || point.len() != n_b_col_vars + n_a_row_vars {
        return None;
    }
    let (r_j, r_i) = point.split_at(n_b_col_vars);
    let r = crate::profile::timed("sub.1to1.a6.matmul", || {
        pr.try_dev(|| {
            let f = restrict_opnd(p, a, r_i, a_rows, k, true, "matmul.restrict_a")?;
            let g = restrict_opnd(p, b, r_j, k, b_cols, false, "matmul.restrict_b")?;
            inject("matmul.prove2")?;
            let mut fs = k3::fs2(t);
            let sc = k3::prove2(f.src(), g.src(), &mut fs)?;
            let a_point: Vec<E> = sc.point.iter().chain(r_i).copied().collect();
            let b_point: Vec<E> = r_j.iter().chain(&sc.point).copied().collect();
            Ok((
                sc.claimed_sum,
                EvalClaim { point: a_point, value: sc.f_final },
                EvalClaim { point: b_point, value: sc.g_final },
                MatmulReduceProof { sumcheck: sc.proof, a_final: sc.f_final, b_final: sc.g_final, mu_t: None, masked: None },
            ))
        })
    });
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// H30 (`resident/reduce.rs`, first statement of `matmul_reduce_bt`).
#[allow(clippy::too_many_arguments)]
pub fn hook_matmul_reduce_bt(
    p: &mut GpuPipeline,
    grad_out: &DeviceResident<B>,
    w: &DeviceResident<B>,
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, EvalClaim<E>, MatmulBtReduceProof)> {
    let mut pr = TwinProbe::new("sub.1to1.a6.matmul");
    let (s, v, dm) = (1usize << n_s_vars, 1usize << n_v_vars, 1usize << n_w_row_vars);
    if grad_out.len() != s * v || w.len() != dm * v || grad_in_claim.point.len() != n_w_row_vars + n_s_vars {
        return None;
    }
    let (r_k, r_i) = grad_in_claim.point.split_at(n_w_row_vars);
    let r = crate::profile::timed("sub.1to1.a6.matmul", || {
        pr.try_dev(|| {
            let f = restrict_opnd(p, grad_out, r_i, s, v, true, "matmul.restrict_a")?;
            let g = restrict_opnd(p, w, r_k, dm, v, true, "matmul.restrict_b")?;
            inject("matmul.prove2")?;
            let mut fs = k3::fs2(t);
            let sc = k3::prove2(f.src(), g.src(), &mut fs)?;
            let go_point: Vec<E> = sc.point.iter().chain(r_i).copied().collect();
            let w_point: Vec<E> = sc.point.iter().chain(r_k).copied().collect();
            Ok((
                EvalClaim { point: go_point, value: sc.f_final },
                EvalClaim { point: w_point, value: sc.g_final },
                MatmulBtReduceProof { sumcheck: sc.proof, grad_out_final: sc.f_final, w_final: sc.g_final, mu_t: None },
            ))
        })
    });
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// `u[r] = eq(r_r)[r] * lift(scale[r])` by `k1::zip_base_ext`.
pub(crate) fn rowscale_u(r_r: &[E], scale: &[B]) -> DevResult<Opnd> {
    let eq_h = eq_weights_ext(r_r);
    inject("norm.u")?;
    let d_s = crate::gpu1to1::a2c::lookup_or_upload(scale)?;
    let d_eq = DevBuf::<E>::upload(&eq_h, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(scale.len(), Class::Work)?;
    crate::gpu1to1::k1::zip_base_ext(crate::gpu1to1::k1::ZipOp::Mul, &d_s, &d_eq.view(), E::from(0u64), &mut out, Stream::main())?;
    let host = out.download()?;
    Ok(Opnd { dev: Some(out.view()), host })
}

/// H31' (`resident/reduce.rs`, first statement of `rowscale_reduce_arm`): the
/// RMSNorm proof the inference prover runs. Device work goes before the absorb.
#[allow(clippy::too_many_arguments)]
pub fn hook_rowscale(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    scale: &[B],
    link: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, RowscaleReduceProof)> {
    let mut pr = TwinProbe::new("sub.1to1.a6.norm");
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if x.len() != rows * cols || scale.len() != rows || n_claim.point.len() != n_row_vars + n_col_vars {
        return None;
    }
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    let ops = crate::profile::timed("sub.1to1.a6.norm", || {
        pr.try_dev(|| {
            let u = rowscale_u(r_r, scale)?;
            let xr = restrict_opnd(p, x, r_c, rows, cols, false, "norm.restrict")?;
            Ok((u, xr))
        })
    });
    let Some((u, xr)) = ops else {
        let _ = ffi::clear_error();
        return None;
    };
    // commit: the pin absorb, then the sum-check (host body on a device error).
    match link {
        None => absorb_row_scales(t, scale),
        Some(rs) => crate::v4_route::absorb_row_scale_root(t, rows, rs.c),
    }
    let tc = std::cell::RefCell::new(t);
    let (_claimed_sum, proof, point, u_final, x_final) = crate::profile::timed("sub.1to1.a6.norm", || {
        pr.step(
            || {
                inject("norm.prove2")?;
                let mut tg = tc.borrow_mut();
                let mut fs = k3::fs2(&mut tg);
                let sc = k3::prove2(u.src(), xr.src(), &mut fs)?;
                Ok((sc.claimed_sum, sc.proof, sc.point, sc.f_final, sc.g_final))
            },
            || {
                let _ = ffi::clear_error();
                crate::sumcheck_ext::prove_ext(&u.host, &xr.host, &mut tc.borrow_mut())
            },
        )
    });
    if let Some(link) = link {
        link.push_u_final(r_r, &point, u_final).expect("an honest rowscale reduction's fused point is non-degenerate"); // 1TO1-PANIC-OK: pin src/resident/reduce.rs:441-442
    }
    let x_point: Vec<E> = r_c.iter().chain(&point).copied().collect();
    Some((
        EvalClaim { point: x_point, value: x_final },
        RowscaleReduceProof { sumcheck: proof, u_final, x_final, masked: None },
    ))
}

/// Test-only fault injection: the step at which the next twin call fails.
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;
    thread_local! { static AT: Cell<Option<&'static str>> = const { Cell::new(None) }; }
    pub(crate) fn set(at: Option<&'static str>) {
        AT.with(|c| c.set(at));
    }
    pub(crate) fn hit(at: &'static str) -> bool {
        AT.with(|c| c.get() == Some(at))
    }
}

#[inline]
fn inject(at: &'static str) -> DevResult<()> {
    #[cfg(test)]
    if fault::hit(at) {
        return Err(DevErr::Cuda { rc: -99, at });
    }
    let _ = at;
    Ok(())
}

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

/// Device copies of the public rope tables, kept across calls within one proof
/// (`ZKML_PORTDEV` bit 2): the registry lookup hashes every byte of the host table
/// on each call. Entry: (host address, length, 1024-sample fingerprint, full content
/// hash taken at insertion, hits, device view). A hit checks address, length and
/// fingerprint; every 8th hit re-checks the full hash. Cleared by portdev begin
/// and end (the tables are public, Class::Work, nothing to scrub). The masked
/// unit uses it on any profile.
type RopeEntry = ((usize, usize, u64), u64, u64, DevView<B>);
static ROPE_TABLES: std::sync::Mutex<Vec<RopeEntry>> = std::sync::Mutex::new(Vec::new());

pub(crate) fn clear_rope_tables() {
    ROPE_TABLES.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// 1024 samples: 16 shifted 64-sample fingerprints.
fn rope_fp(h: &[B]) -> u64 {
    (0..16.min(h.len())).fold(0xcbf2_9ce4_8422_2325u64, |a, k| (a ^ mirror::fingerprint(&h[k..])).wrapping_mul(0x100_0000_01b3))
}

fn rope_table(h: &[B]) -> DevResult<DevView<B>> {
    if !crate::gpu1to1::portdev::portdev_on(2) {
        return crate::gpu1to1::a2c::lookup_or_upload(h);
    }
    rope_table_cached(h)
}

/// Cached tables on any profile: they are public (Class Work).
fn rope_table_cached(h: &[B]) -> DevResult<DevView<B>> {
    use std::sync::atomic::Ordering::Relaxed;
    let key = (h.as_ptr() as usize, h.len(), rope_fp(h));
    let mut g = ROPE_TABLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g.iter().position(|e| e.0 == key) {
        g[i].2 += 1;
        if g[i].2 % 8 != 0 || mirror::content_hash(h) == g[i].1 {
            crate::gpu1to1::portdev::ROPE_HITS.fetch_add(1, Relaxed);
            return Ok(g[i].3.clone());
        }
        g.remove(i);
    }
    crate::gpu1to1::portdev::ROPE_MISSES.fetch_add(1, Relaxed);
    let v = DevBuf::upload(h, Class::Work)?.view();
    if g.len() >= 8 {
        g.remove(0);
    }
    g.push((key, mirror::content_hash(h), 0, v.clone()));
    Ok(v)
}

/// The rope weights on the device (as the pin's `gen_rope_weights`).
pub(crate) fn rope_w_dev(point: &[E], c: &[B], s: &[B]) -> DevResult<DevBuf<E>> {
    rope_w_dev_with(point, c, s, rope_table)
}

/// [`rope_w_dev`] for the masked unit: no PORTDEV flag, any profile.
pub(crate) fn rope_w_dev_masked(point: &[E], c: &[B], s: &[B]) -> DevResult<DevBuf<E>> {
    rope_w_dev_with(point, c, s, rope_table_cached)
}

fn rope_w_dev_with(
    point: &[E],
    c: &[B],
    s: &[B],
    table: fn(&[B]) -> DevResult<DevView<B>>,
) -> DevResult<DevBuf<E>> {
    let n = c.len();
    if s.len() != n || n % 2 != 0 || n != 1usize << point.len() {
        return Err(DevErr::Shape("a6: rope shape"));
    }
    let d_eq = k3::eq(point, Stream::main())?;
    let (d_c, d_s) = (table(c)?, table(s)?);
    let mut w = DevBuf::<E>::alloc(n, Class::Work)?;
    inject("rope.w")?;
    // SAFETY: all buffers hold `n` elements of the types the entry reads.
    let rc = unsafe { ffi::zkml_1to1_a6_rope_w(d_eq.ptr(), d_c.ptr(), d_s.ptr(), n as u64, w.ptr_mut(), Stream::main().raw()) };
    rc_ok(rc, "a6::rope_w")?;
    Ok(w)
}

/// `x` lifted to the build's extension on the device.
pub(crate) fn lift_dev(x: &[B]) -> DevResult<DevBuf<E>> {
    lift_dev_in(x, Class::Work)
}

/// The lifted activation of the rope hook: witness data, so `Secret`.
pub(crate) fn rope_xf(x: &[B]) -> DevResult<DevBuf<E>> {
    lift_dev_in(x, Class::Secret)
}

/// [`lift_dev`] into a block of `class` (`Secret`: scrubbed when it drops).
pub(crate) fn lift_dev_in(x: &[B], class: Class) -> DevResult<DevBuf<E>> {
    let d_x = crate::gpu1to1::a2c::lookup_or_upload(x)?;
    let mut out = DevBuf::<E>::alloc(x.len(), class)?;
    inject("rope.lift")?;
    // SAFETY: `d_x` holds `x.len()` B, `out` as many E.
    let rc = unsafe { ffi::zkml_1to1_a6_lift(d_x.ptr(), x.len() as u64, out.ptr_mut(), Stream::main().raw()) };
    rc_ok(rc, "a6::lift")?;
    Ok(out)
}

/// H32 (`stark/attn/ext.rs`, first statement of `prove_gen_rope_chained_ext`).
pub fn hook_gen_rope(
    x: &Matrix<B>,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, GenRopeProofExt)> {
    let mut p = TwinProbe::new("sub.1to1.a6.rope");
    let n = x.evals.len();
    if c.len() != n || s.len() != n || y_claim.point.len() != x.n_row_vars + x.n_col_vars || n < 2 {
        return None;
    }
    let r = crate::profile::timed("sub.1to1.a6.rope", || {
        p.try_dev(|| {
            // Operands, all before the first write.
            let r_w = crate::nvtx::range("rope.w_dev");
            let w = rope_w_dev(&y_claim.point, c, s)?;
            drop(r_w);
            let r_l = crate::nvtx::range("rope.lift");
            // The lifted activation is witness data: Secret, scrubbed on every exit.
            let xf = rope_xf(&x.evals)?;
            drop(r_l);
            let _bkt = crate::profile::scope_cpu("bkt.rope");
            crate::profile::hist("bkt.rope.elems", (x.n_row_vars + x.n_col_vars) as u64, n as u128);
            inject("rope.prove2")?;
            let d0 = t.digest();
            let mut fs = k3::fs2(&mut *t);
            // No host resume copy: any device failure after the first round aborts
            // by name (the row reruns); it never falls back on a moved transcript.
            let r = k3::prove2(
                k3::Src::Dev { dev: w.view(), host: None },
                k3::Src::Dev { dev: xf.view(), host: None },
                &mut fs,
            );
            drop(fs);
            let sc = match r {
                Ok(sc) => sc,
                Err(_) if t.digest() != d0 => {
                    panic!("a6 rope: device failure after the first sum-check round with no host resume copy; the proof aborts") // 1TO1-PANIC-OK: fail-closed
                }
                Err(e) => return Err(e),
            };
            Ok((
                EvalClaim { point: sc.point, value: sc.g_final },
                GenRopeProofExt { sumcheck: sc.proof, x_final: sc.g_final, masked: None },
            ))
        })
    });
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}
