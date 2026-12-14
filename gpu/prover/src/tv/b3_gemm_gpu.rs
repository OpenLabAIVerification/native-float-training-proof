//! Stage B.3 generic table-driven scaled GEMM masked sum-check prover
//! (`TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6 Theorems 2.1 and 2.1b). Author:
//! Deepak Buddha.
//!
//! Factored 5-phase `GF(p^3)` prover (`u -> t -> i -> [j] -> [h]`) matching
//! `zkml_reduction::tv::b3_gemm_ver::verify_b3_gemm_unit` bit for bit:
//! * Complexity `O(H * (M * K + N * K))` instead of `O(2^{total_rounds})`, so
//!   even `head.dU` (`4096 x 256 x 256`) runs in milliseconds.
//! * Optional GPU `MR14` weight restriction via `gpu1to1::k3::{eq, restrict}`
//!   in `prove_b3_gemm_unit_dev` when `cuda_kernels` is enabled.
//! * R-SC3 host buffer hygiene: every secret folded buffer and mask block is
//!   volatile-scrubbed via `zkml_reduction::wipe::scrub_vec` on drop.

#![cfg(feature = "field_k3")]

use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

use zkml_reduction::fasr_next::b1_k17::m0_of;
use zkml_reduction::fasr_next::field::{canon, embed_i128, ChallengeField, B};
use zkml_reduction::fasr_next::fs::{absorb_ext, FsChain};
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use zkml_reduction::goldilocks::{lift, Ext as E};
use zkml_reduction::resident::reduce::masked_arm::{block, interp_nodes, kappa};
use zkml_reduction::tv::b3_gemm_ver::{
    block_cells, block_value, br14_b3_scatter_offset, br14_tie_point, br14_wgrad_cells_for_spec, build_b3_gemm_out,
    encode_b3_gemm_statement, eval_b3_gemm_phi, home_value, nano_br14_wgrad_mask_slots,
    nano_br14_wgrad_rows, nano_wgrad_scope_rows, pow2_e,
    B3GemmLayout, B3GemmOut, B3GemmPlan, B3GemmProof, B3GemmSpec, B3MatrixOrder, B3OperandSrc,
    B3OutClaim, B3OutMask, Br14TieUnit, Br14WgradRow, B3_GEMM_DEG_MAX, B3_GEMM_STMT,
    BR14_TIE_ROOT, BR14_WGRAD_MASK_BASE, BR14_WGRAD_MASK_LIMIT, NANO_BR14_WGRADS,
};
use zkml_reduction::tv::b3_trace::{B3Trace, CastTrace};
use zkml_reduction::tv::bwd_e4m3_ref::{cast_e4m3, CastIn};
use zkml_reduction::tv::deg5_zc::eq_table;
use zkml_reduction::tv::f8_contract::ORACLE_BR14;
use zkml_reduction::wipe::{scrub_vec, SecretVec};

#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::k2::Stream;
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::k3;
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::mirror::DevView;

const _: () = assert!(<E as ChallengeField>::DEGREE == 3);

/// Error prefix for Stage B.3 GEMM prover failures.
pub const NAME_GEMM_PROVER: &str = "b3 gemm prover";

/// Secret host vector volatile-scrubbed over its full capacity on drop (R-SC3).
struct ScrubVec<T: Copy>(Vec<T>);

impl<T: Copy> ScrubVec<T> {
    fn new(v: Vec<T>) -> Self {
        ScrubVec(v)
    }
    fn as_slice(&self) -> &[T] {
        &self.0
    }
    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.0
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<T: Copy> Drop for ScrubVec<T> {
    fn drop(&mut self) {
        if self.0.capacity() > 0 {
            scrub_vec(&mut self.0);
        }
    }
}

/// Names the refusal of a mask block cell above the round degree.
pub const NAME_MASK_DEG: &str = "b3 gemm prover: mask block past the round degree";

/// Secret mask cells for one Stage B.3 GEMM unit, volatile-scrubbed on drop.
pub struct B3GemmMasks {
    pub blocks: Vec<Vec<B>>,
    pub homes: Vec<[B; 4]>,
    out_home_buf: Vec<[B; 4]>,
}

impl B3GemmMasks {
    /// Wraps mask round blocks, atom home groups, and optional output home.
    pub fn new(blocks: Vec<Vec<B>>, homes: Vec<[B; 4]>, out_home: Option<[B; 4]>) -> Self {
        let out_home_buf = out_home.map(|h| vec![h]).unwrap_or_default();
        B3GemmMasks {
            blocks,
            homes,
            out_home_buf,
        }
    }

    /// Generates fresh mask cells for `plan` using caller-supplied base draws.
    pub fn from_fn<F: FnMut() -> B>(
        plan: &B3GemmPlan,
        n_atoms: usize,
        with_out_home: bool,
        mut draw: F,
    ) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(plan.degs.len());
        for &d in &plan.degs {
            let n = block_cells(d).map_err(|e| e.why)? as usize;
            let ne = block::block_shape(d).map_err(|e| e.to_string())?.0;
            let mut b = Vec::with_capacity(n);
            for i in 0..n {
                b.push(if i % (1 << ne) <= d {
                    draw()
                } else {
                    B::zero()
                });
            }
            blocks.push(b);
        }
        let mut homes = Vec::with_capacity(n_atoms);
        for _ in 0..n_atoms {
            homes.push([draw(), draw(), draw(), draw()]);
        }
        let out_home = if with_out_home {
            Some([draw(), draw(), draw(), draw()])
        } else {
            None
        };
        Ok(Self::new(blocks, homes, out_home))
    }

    /// Returns the optional output-claim mask home group.
    pub fn out_home(&self) -> Option<[B; 4]> {
        self.out_home_buf.first().copied()
    }
}

impl Drop for B3GemmMasks {
    fn drop(&mut self) {
        for b in &mut self.blocks {
            if b.capacity() > 0 {
                scrub_vec(b);
            }
        }
        if self.homes.capacity() > 0 {
            scrub_vec(&mut self.homes);
        }
        if self.out_home_buf.capacity() > 0 {
            scrub_vec(&mut self.out_home_buf);
        }
    }
}

/// Base-field operand slices for one Stage B.3 GEMM proof.
///
/// Layout conventions (all LSB-first in memory):
/// * `m0_a`: `2^{lb + lm + lk}`, idx `(((h << lm) | i) << lk) | k`.
/// * `tmul_a`: `2^{log_batch + log_m + bk}`, idx `(((h << lm) | i) << bk) | t`.
/// * `m0_b`:
///   * Deg4: `2^{log_b_batch + log_n + log_k}`, `(((hb << ln) | j) << lk) | k`.
///   * Deg3 (`MR14`): `2^{ln + lk}` in `spec.mr14_weight_index(k, j)` order:
///     `(k << ln) | j`, `(j << lk) | k` or `wq [4, d, dh]`.
/// * `tmul_b`: `Some(2^{log_b_batch + log_n + bk})` on Deg4, `None` on Deg3.
#[derive(Clone, Copy)]
pub struct B3GemmWitness<'a> {
    pub m0_a: &'a [B],
    pub tmul_a: &'a [B],
    pub m0_b: &'a [B],
    pub tmul_b: Option<&'a [B]>,
}

/// Folds the LSB axis of a secret buffer by `r`, scrubbing any old storage.
fn fold_scrub(v: &mut ScrubVec<E>, r: E) {
    let half = v.len() / 2;
    if half < 2048 {
        let s = v.as_mut_slice();
        for i in 0..half {
            let v0 = s[2 * i];
            let v1 = s[2 * i + 1];
            s[i] = v0 + r.mul_fast(v1 - v0);
        }
        v.0.truncate(half);
    } else {
        let src = v.as_slice();
        let next: Vec<E> = (0..half)
            .into_par_iter()
            .map(|i| {
                let v0 = src[2 * i];
                let v1 = src[2 * i + 1];
                v0 + r.mul_fast(v1 - v0)
            })
            .collect();
        *v = ScrubVec::new(next);
    }
}

/// Adds a constant shift to every entry of a secret buffer.
fn add_shift(v: &mut ScrubVec<E>, shift: E) {
    if shift.is_zero() {
        return;
    }
    if v.len() < 4096 {
        for x in v.as_mut_slice() {
            *x += shift;
        }
    } else {
        v.as_mut_slice().par_iter_mut().for_each(|x| *x += shift);
    }
}

/// Precomputes `kappa(x)` at evaluation nodes `0, 2, 3, ..., d`.
fn kappa_nodes(d: usize) -> [E; B3_GEMM_DEG_MAX] {
    let mut out = [E::zero(); B3_GEMM_DEG_MAX];
    out[0] = kappa(E::zero());
    for p in 1..d {
        out[p] = kappa(lift(B::from((p + 1) as u64)));
    }
    out
}

/// Accumulates `[E; B3_GEMM_DEG_MAX]` + optional `x = 1` sum across workers.
#[inline]
fn merge_acc(
    mut a: ([E; B3_GEMM_DEG_MAX], E),
    b: ([E; B3_GEMM_DEG_MAX], E),
    d: usize,
) -> ([E; B3_GEMM_DEG_MAX], E) {
    for p in 0..d {
        a.0[p] += b.0[p];
    }
    a.1 += b.1;
    a
}

/// Contracts `m0` and `tmul` over the row axis (`i` or `j`) into `(batch,T,U)`.
///
/// Parallel over `(batch, t, u_chunk)`, reusing `eq_row[r] * tmul[r, t]`
/// across all `u` entries in the chunk.
fn contract_rows_into_tu(
    m0: &[B],
    tmul: &[B],
    eq_row: &[E],
    n_batch: usize,
    log_rows: usize,
    log_k: usize,
    tile_log: usize,
    need_unweighted: bool,
) -> (ScrubVec<E>, Option<ScrubVec<E>>) {
    let bk = log_k - tile_log;
    let n_rows = 1usize << log_rows;
    let n_t = 1usize << bk;
    let n_u = 1usize << tile_log;
    let chunk_u = n_u.min(16);
    let chunks_per_t = n_u / chunk_u;
    let total_chunks = n_batch * n_t * chunks_per_t;

    let mut f_buf = vec![E::zero(); n_batch * n_t * n_u];
    let mut u_buf = if need_unweighted {
        vec![E::zero(); n_batch * n_t * n_u]
    } else {
        Vec::new()
    };

    if need_unweighted {
        f_buf
            .par_chunks_mut(chunk_u)
            .zip(u_buf.par_chunks_mut(chunk_u))
            .enumerate()
            .for_each(|(cid, (fc, uc))| {
                let bt = cid / chunks_per_t;
                let u0 = (cid % chunks_per_t) * chunk_u;
                let b = bt >> bk;
                let t = bt & (n_t - 1);
                let t_off = (t << tile_log) | u0;
                let row_base = b << log_rows;
                for r in 0..n_rows {
                    let row = row_base | r;
                    let er = eq_row[r];
                    let wr = er.mul_base(tmul[(row << bk) | t]);
                    let src = &m0[(row << log_k) + t_off..(row << log_k) + t_off + chunk_u];
                    for u in 0..chunk_u {
                        let c = src[u];
                        fc[u] += wr.mul_base(c);
                        uc[u] += er.mul_base(c);
                    }
                }
            });
        (ScrubVec::new(f_buf), Some(ScrubVec::new(u_buf)))
    } else {
        debug_assert_eq!(total_chunks * chunk_u, f_buf.len());
        f_buf
            .par_chunks_mut(chunk_u)
            .enumerate()
            .for_each(|(cid, fc)| {
                let bt = cid / chunks_per_t;
                let u0 = (cid % chunks_per_t) * chunk_u;
                let b = bt >> bk;
                let t = bt & (n_t - 1);
                let t_off = (t << tile_log) | u0;
                let row_base = b << log_rows;
                for r in 0..n_rows {
                    let row = row_base | r;
                    let wr = eq_row[r].mul_base(tmul[(row << bk) | t]);
                    let src = &m0[(row << log_k) + t_off..(row << log_k) + t_off + chunk_u];
                    for u in 0..chunk_u {
                        fc[u] += wr.mul_base(src[u]);
                    }
                }
            });
        (ScrubVec::new(f_buf), None)
    }
}

/// The `MR14` storage order of the Deg3 weight operand (`RowMajor` off `MR14`).
fn weight_order(spec: &B3GemmSpec) -> B3MatrixOrder {
    spec.mr14_weight_order().unwrap_or(B3MatrixOrder::RowMajor)
}

/// Restricts a Deg3 `MR14` weight matrix along `j` using `eq_j` via Rayon.
fn restrict_weight_cpu(
    w: &[B],
    eq_j: &[E],
    log_k: usize,
    log_n: usize,
    order: B3MatrixOrder,
) -> ScrubVec<E> {
    let k = 1usize << log_k;
    let n = 1usize << log_n;
    let out: Vec<E> = (0..k)
        .into_par_iter()
        .map(|kv| {
            let mut acc = E::zero();
            match order {
                B3MatrixOrder::RowMajor => {
                    let row = &w[(kv << log_n)..(kv << log_n) + n];
                    for jv in 0..n {
                        acc += eq_j[jv].mul_base(row[jv]);
                    }
                }
                B3MatrixOrder::Transposed => {
                    for jv in 0..n {
                        acc += eq_j[jv].mul_base(w[(jv << log_k) | kv]);
                    }
                }
                B3MatrixOrder::HeadGrouped { dh_bits } => {
                    let dh = dh_bits as usize;
                    let base = ((kv >> dh) << (log_n + dh)) | (kv & ((1usize << dh) - 1));
                    for jv in 0..n {
                        acc += eq_j[jv].mul_base(w[base | (jv << dh)]);
                    }
                }
            }
            acc
        })
        .collect();
    ScrubVec::new(out)
}

/// Restricts a Deg3 `MR14` weight along `j` on GPU via `k3::eq` + `restrict`;
/// `HeadGrouped` restricts each `[N, dh]` head block over its rows.
#[cfg(feature = "cuda_kernels")]
fn restrict_weight_gpu(
    dev_w: &DevView<B>,
    r_j: &[E],
    log_k: usize,
    log_n: usize,
    order: B3MatrixOrder,
) -> Result<ScrubVec<E>, String> {
    let k = 1usize << log_k;
    let n = 1usize << log_n;
    if dev_w.len() != k * n {
        return Err(format!(
            "{NAME_GEMM_PROVER}: dev_w len {} != {}",
            dev_w.len(),
            k * n
        ));
    }
    let s = Stream::main();
    let eq_dev = k3::eq(r_j, s)
        .map_err(|e| format!("{NAME_GEMM_PROVER}: k3::eq failed: {e:?}"))?
        .view();
    let run = |m: &DevView<B>,
               rows: usize,
               cols: usize,
               collapse_rows: bool|
     -> Result<ScrubVec<E>, String> {
        let res = k3::restrict(m, &eq_dev, rows, cols, collapse_rows, s)
            .map_err(|e| format!("{NAME_GEMM_PROVER}: k3::restrict failed: {e:?}"))?;
        res.download()
            .map(ScrubVec::new)
            .map_err(|e| format!("{NAME_GEMM_PROVER}: k3::restrict download failed: {e:?}"))
    };
    match order {
        B3MatrixOrder::RowMajor => run(dev_w, k, n, false),
        B3MatrixOrder::Transposed => run(dev_w, n, k, true),
        B3MatrixOrder::HeadGrouped { dh_bits } => {
            let dh = 1usize << dh_bits;
            if dh_bits as usize >= log_k {
                return Err(format!(
                    "{NAME_GEMM_PROVER}: HeadGrouped dh 2^{dh_bits} >= K 2^{log_k}"
                ));
            }
            let mut out = ScrubVec::new(Vec::with_capacity(k));
            for h in 0..k / dh {
                // B is 1 u64 word; dev_w stays borrowed for the sub-view's life.
                let sub = DevView::<B>::from_raw(
                    dev_w.ptr().wrapping_add(h * n * dh) as usize,
                    n * dh,
                    dev_w.class(),
                );
                out.0.extend_from_slice(run(&sub, n, dh, true)?.as_slice());
            }
            Ok(out)
        }
    }
}

/// Contracts `m0` along `u` via `eq_u` into `(batch, rows, T)` + lifts `tmul`.
fn contract_u_to_t(
    m0: &[B],
    tmul: &[B],
    eq_u: &[E],
    shift_tmul: E,
    n_batch: usize,
    log_rows: usize,
    log_k: usize,
    tile_log: usize,
) -> (ScrubVec<E>, ScrubVec<E>) {
    let bk = log_k - tile_log;
    let n_rows_tot = n_batch << log_rows;
    let n_t = 1usize << bk;
    let n_u = 1usize << tile_log;

    let m0_t: Vec<E> = (0..n_rows_tot * n_t)
        .into_par_iter()
        .map(|rt| {
            let row = rt >> bk;
            let t = rt & (n_t - 1);
            let base = (row << log_k) | (t << tile_log);
            let mut acc = E::zero();
            for u in 0..n_u {
                acc += eq_u[u].mul_base(m0[base + u]);
            }
            acc
        })
        .collect();

    let tm_t: Vec<E> = tmul.par_iter().map(|&v| lift(v) + shift_tmul).collect();

    (ScrubVec::new(m0_t), ScrubVec::new(tm_t))
}

/// Evaluates `N~(out_point)` in `O(H * (M * K + N * K))` without building `N`.
pub fn eval_b3_gemm_out_at(
    spec: &B3GemmSpec,
    weight_scale: E,
    witness: &B3GemmWitness<'_>,
    out_point: &[E],
) -> Result<E, String> {
    spec.validate().map_err(|e| e.why)?;
    if out_point.len() != spec.out_log_size() as usize {
        return Err(format!(
            "{NAME_GEMM_PROVER}: out_point len {} != {}",
            out_point.len(),
            spec.out_log_size()
        ));
    }
    check_witness_lens(spec, witness)?;

    let (lk, lm, ln, tl, lb, lbb) = (
        spec.log_k as usize,
        spec.log_m as usize,
        spec.log_n as usize,
        spec.tile_log as usize,
        spec.log_batch as usize,
        spec.log_b_batch as usize,
    );
    let (h_cnt, hb_cnt, k, gqa) = (1usize << lb, 1 << lbb, 1 << lk, lb - lbb);
    let eq_j = eq_table(&out_point[..ln]);
    let eq_i = eq_table(&out_point[ln..ln + lm]);
    let eq_h = eq_table(&out_point[ln + lm..]);

    let (f_a, _) = contract_rows_into_tu(
        witness.m0_a,
        witness.tmul_a,
        &eq_i,
        h_cnt,
        lm,
        lk,
        tl,
        false,
    );

    if spec.kind.has_tmul_b() {
        let tb = witness
            .tmul_b
            .ok_or_else(|| format!("{NAME_GEMM_PROVER}: missing tmul_b"))?;
        let (f_b, _) = contract_rows_into_tu(witness.m0_b, tb, &eq_j, hb_cnt, ln, lk, tl, false);
        let fa = f_a.as_slice();
        let fb = f_b.as_slice();
        let total = (0..h_cnt)
            .into_par_iter()
            .map(|h| {
                let hb = h >> gqa;
                let a_sl = &fa[h * k..(h + 1) * k];
                let b_sl = &fb[hb * k..(hb + 1) * k];
                let mut dot = E::zero();
                for kv in 0..k {
                    dot += a_sl[kv].mul_fast(b_sl[kv]);
                }
                eq_h[h].mul_fast(dot)
            })
            .reduce(E::zero, |a, b| a + b);
        Ok(total)
    } else {
        let w_vec = restrict_weight_cpu(witness.m0_b, &eq_j, lk, ln, weight_order(spec));
        let fa = f_a.as_slice();
        let wv = w_vec.as_slice();
        let total = (0..h_cnt)
            .into_par_iter()
            .map(|h| {
                let a_sl = &fa[h * k..(h + 1) * k];
                let mut dot = E::zero();
                for kv in 0..k {
                    dot += a_sl[kv].mul_fast(wv[kv]);
                }
                eq_h[h].mul_fast(dot)
            })
            .reduce(E::zero, |a, b| a + b);
        Ok(weight_scale.mul_fast(total))
    }
}

/// Builds the `768`-cell `O2 Y2(c)` table for point `rho2` in parallel.
///
/// Cell `limb * 256 + c` holds coord `limb` of `sum_{code[x] == c} eq(rho2,x)`.
pub fn build_o2_y2_cells(codes: &[u8], rho2: &[E]) -> Vec<B> {
    assert_eq!(
        codes.len(),
        1usize << rho2.len(),
        "build_o2_y2_cells length mismatch"
    );
    let eq = eq_table(rho2);
    let chunk = 4096usize.min(codes.len().max(1));
    let buckets = codes
        .par_chunks(chunk)
        .zip(eq.par_chunks(chunk))
        .fold(
            || [E::zero(); 256],
            |mut acc, (cs, es)| {
                for (&c, &w) in cs.iter().zip(es) {
                    acc[c as usize] += w;
                }
                acc
            },
        )
        .reduce(
            || [E::zero(); 256],
            |mut a, b| {
                for i in 0..256 {
                    a[i] += b[i];
                }
                a
            },
        );
    let mut y2 = vec![B::zero(); 768];
    for c in 0..256 {
        let cs = buckets[c].coords();
        y2[c] = cs[0];
        y2[256 + c] = cs[1];
        y2[512 + c] = cs[2];
    }
    y2
}

fn check_witness_lens(spec: &B3GemmSpec, w: &B3GemmWitness<'_>) -> Result<(), String> {
    let want_a0 = 1usize << spec.a_m0_log_size();
    let want_a1 = 1usize << spec.a_tmul_log_size();
    let want_b0 = 1usize << spec.b_m0_log_size();
    if w.m0_a.len() != want_a0 {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: m0_a len {} != {want_a0}",
            spec.name,
            w.m0_a.len()
        ));
    }
    if w.tmul_a.len() != want_a1 {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: tmul_a len {} != {want_a1}",
            spec.name,
            w.tmul_a.len()
        ));
    }
    if w.m0_b.len() != want_b0 {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: m0_b len {} != {want_b0}",
            spec.name,
            w.m0_b.len()
        ));
    }
    match (spec.b_tmul_log_size(), w.tmul_b) {
        (Some(lb1), Some(tb)) if tb.len() == (1usize << lb1) => Ok(()),
        (None, None) => Ok(()),
        _ => Err(format!(
            "{NAME_GEMM_PROVER}: {}: tmul_b presence or len mismatch",
            spec.name
        )),
    }
}

fn check_masks(
    spec: &B3GemmSpec,
    plan: &B3GemmPlan,
    has_output_mask: bool,
    masks: &B3GemmMasks,
) -> Result<(), String> {
    if masks.blocks.len() != plan.total_rounds {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: mask blocks {} != {}",
            spec.name,
            masks.blocks.len(),
            plan.total_rounds
        ));
    }
    for (j, (&d, blk)) in plan.degs.iter().zip(&masks.blocks).enumerate() {
        let want = block_cells(d).map_err(|e| e.why)? as usize;
        if blk.len() != want {
            return Err(format!(
                "{NAME_GEMM_PROVER}: {}: mask block[{j}] len {} != {want}",
                spec.name,
                blk.len()
            ));
        }
        // A round message carries degree d: a block cell of g-degree > d is 0.
        let ne = block::block_shape(d).map_err(|e| e.to_string())?.0;
        if let Some(i) = (0..want).find(|&i| i % (1 << ne) > d && blk[i] != B::zero()) {
            return Err(format!(
                "{NAME_MASK_DEG}: {}: mask block[{j}] cell {i} past degree {d}",
                spec.name
            ));
        }
    }
    if masks.homes.len() != spec.kind.n_atoms() {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: mask homes {} != {}",
            spec.name,
            masks.homes.len(),
            spec.kind.n_atoms()
        ));
    }
    if has_output_mask == masks.out_home_buf.is_empty() {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: out_claim.mask_home disagrees with masks.out_home",
            spec.name
        ));
    }
    Ok(())
}

/// Shared round transcript and mask accumulator across all 5 phases.
struct RoundState<'a, F: FsChain> {
    plan: &'a B3GemmPlan,
    blocks: &'a [Vec<B>],
    nes: Vec<usize>,
    s_sum: Vec<E>,
    eps: E,
    c_out: E,
    expected: E,
    mask_prefix: E,
    rounds: Vec<Vec<E>>,
    point: Vec<E>,
    t: &'a mut F,
    #[cfg(test)]
    shadow: Option<Shadow>,
}

/// Test-only dense twin of the raw round sums (small shapes).
#[cfg(test)]
struct Shadow {
    w_eq: Vec<E>,
    a: Vec<Vec<E>>,
    ts: Vec<usize>,
    m: Vec<E>,
}

#[cfg(test)]
impl Shadow {
    fn new(
        spec: &B3GemmSpec,
        w: &B3GemmWitness<'_>,
        ws: E,
        point: &[E],
        ts: &[usize],
        m: &[E],
    ) -> Option<Self> {
        let (lk, lm, ln, tl, lb, lbb) = (
            spec.log_k as usize,
            spec.log_m as usize,
            spec.log_n as usize,
            spec.tile_log as usize,
            spec.log_batch as usize,
            spec.log_b_batch as usize,
        );
        let deg4 = spec.kind.has_tmul_b();
        let n_tot = if deg4 {
            lk + lm + ln + lb
        } else {
            lk + lm + lb
        };
        if n_tot > 16 {
            return None;
        }
        let (eq_j, eq_i, eq_h) = (
            eq_table(&point[..ln]),
            eq_table(&point[ln..ln + lm]),
            eq_table(&point[ln + lm..]),
        );
        let wv = if deg4 {
            Vec::new()
        } else {
            restrict_weight_cpu(w.m0_b, &eq_j, lk, ln, weight_order(spec))
                .0
                .clone()
        };
        let (mut w_eq, mut a) = (Vec::new(), vec![Vec::new(); if deg4 { 4 } else { 3 }]);
        for x in 0..1usize << n_tot {
            let kv = x & ((1 << lk) - 1);
            let tv = kv >> tl;
            let iv = (x >> lk) & ((1 << lm) - 1);
            if deg4 {
                let jv = (x >> (lk + lm)) & ((1 << ln) - 1);
                let hv = x >> (lk + lm + ln);
                let (ar, br) = ((hv << lm) | iv, ((hv >> (lb - lbb)) << ln) | jv);
                a[0].push(lift(w.m0_a[(ar << lk) | kv]));
                a[1].push(lift(w.tmul_a[(ar << (lk - tl)) | tv]));
                a[2].push(lift(w.m0_b[(br << lk) | kv]));
                a[3].push(lift(w.tmul_b.unwrap()[(br << (lk - tl)) | tv]));
                w_eq.push(eq_h[hv] * eq_i[iv] * eq_j[jv]);
            } else {
                let hv = x >> (lk + lm);
                let ar = (hv << lm) | iv;
                a[0].push(lift(w.m0_a[(ar << lk) | kv]));
                a[1].push(lift(w.tmul_a[(ar << (lk - tl)) | tv]));
                a[2].push(wv[kv]);
                w_eq.push(ws * eq_h[hv] * eq_i[iv]);
            }
        }
        Some(Shadow {
            w_eq,
            a,
            ts: ts.to_vec(),
            m: m.to_vec(),
        })
    }

    fn at(&self, r: usize, x: E) -> E {
        let (one_m, kap) = (E::one() - x, kappa(x));
        let lin = |v: &[E], i: usize| one_m * v[2 * i] + x * v[2 * i + 1];
        (0..self.w_eq.len() / 2)
            .map(|i| {
                self.a
                    .iter()
                    .enumerate()
                    .fold(lin(&self.w_eq, i), |acc, (q, v)| {
                        let mut y = lin(v, i);
                        if self.ts[q] == r {
                            y += self.m[q] * kap;
                        }
                        acc * y
                    })
            })
            .fold(E::zero(), |s, y| s + y)
    }

    fn check(&self, r: usize, sums: &[E]) -> Result<(), String> {
        for (p, &s) in sums.iter().enumerate() {
            let x = if p == 0 {
                E::zero()
            } else {
                lift(B::from((p + 1) as u64))
            };
            if self.at(r, x) != s {
                return Err(format!(
                    "{NAME_GEMM_PROVER}: shadow: round {r} node {p} differs"
                ));
            }
        }
        Ok(())
    }

    fn fold(&mut self, r: usize, ch: E) {
        let f = |v: &mut Vec<E>| {
            *v = (0..v.len() / 2)
                .map(|i| v[2 * i] + ch * (v[2 * i + 1] - v[2 * i]))
                .collect()
        };
        f(&mut self.w_eq);
        for (q, v) in self.a.iter_mut().enumerate() {
            f(v);
            if self.ts[q] == r {
                let sh = self.m[q] * kappa(ch);
                v.iter_mut().for_each(|y| *y += sh);
            }
        }
    }
}

impl<'a, F: FsChain> RoundState<'a, F> {
    fn finish_round(&mut self, r: usize, sums: &[E], sum1_r0: Option<E>) -> Result<E, String> {
        let d = self.plan.degs[r];
        let rem = self.plan.total_rounds - 1 - r;
        let suf = if rem > 0 {
            pow2_e(rem - 1).mul_fast(
                self.s_sum[r + 1..]
                    .iter()
                    .copied()
                    .fold(E::zero(), |a, x| a + x),
            )
        } else {
            E::zero()
        };
        let p2_rem = pow2_e(rem);
        let c_rnd = self
            .c_out
            .mul_fast(pow2_e(r + 1).inverse().ok_or("pow2 not invertible")?);

        let eval_msg = |raw: E, x: E| -> E {
            let s_r = p2_rem
                .mul_fast(self.mask_prefix + block_value(&self.blocks[r], self.nes[r], x))
                + suf;
            self.eps.mul_fast(raw + c_rnd) + s_r
        };

        #[cfg(test)]
        if let Some(sh) = &self.shadow {
            sh.check(r, &sums[..d])?;
        }
        let mut msg = Vec::with_capacity(d);
        msg.push(eval_msg(sums[0], E::zero()));
        let h1 = self.expected - msg[0];
        if r == 0 {
            if let Some(s1) = sum1_r0 {
                if eval_msg(s1, E::one()) != h1 {
                    return Err(format!(
                        "{NAME_GEMM_PROVER}: out_claim.value disagrees with witness"
                    ));
                }
            }
        }
        for p in 1..d {
            msg.push(eval_msg(sums[p], lift(B::from((p + 1) as u64))));
        }

        absorb_ext(self.t, SC_ROUND, &msg);
        let ch = E::challenge(self.t, SC_CH);
        if self.plan.ts.contains(&r) && (ch.is_zero() || ch.is_one()) {
            return Err(format!(
                "{NAME_GEMM_PROVER}: boolean challenge on raised round {r}"
            ));
        }
        let mut nodes = [E::zero(); B3_GEMM_DEG_MAX + 1];
        nodes[0] = msg[0];
        nodes[1] = h1;
        nodes[2..=d].copy_from_slice(&msg[1..d]);
        self.expected = interp_nodes(&nodes[..=d], ch);
        #[cfg(test)]
        if let Some(sh) = &mut self.shadow {
            sh.fold(r, ch);
        }
        self.mask_prefix += block_value(&self.blocks[r], self.nes[r], ch);
        self.rounds.push(msg);
        self.point.push(ch);
        Ok(ch)
    }
}

/// Proves one Stage B.3 degree-3 or degree-4 masked GEMM sum-check on `t`.
///
/// Uses the factored 5-phase `GF(p^3)` prover (`u -> t -> i -> [j] -> [h]`)
/// with Rayon parallelism and R-SC3 scrubbed buffers. Output `(proof, out)`
/// matches `verify_b3_gemm_unit` on the same transcript state.
pub fn prove_b3_gemm_unit<F: FsChain>(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    out_claim: &B3OutClaim,
    witness: &B3GemmWitness<'_>,
    masks: &B3GemmMasks,
    t: &mut F,
) -> Result<(B3GemmProof, B3GemmOut), String> {
    prove_b3_gemm_inner(spec, layout, out_claim, witness, None, masks, t)
}

/// GPU variant using `k3::eq` + `k3::restrict` when `dev_w` is `Some` on Deg3.
#[cfg(feature = "cuda_kernels")]
pub fn prove_b3_gemm_unit_dev<F: FsChain>(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    out_claim: &B3OutClaim,
    witness: &B3GemmWitness<'_>,
    dev_w: Option<&DevView<B>>,
    masks: &B3GemmMasks,
    t: &mut F,
) -> Result<(B3GemmProof, B3GemmOut), String> {
    let w_gpu = match (spec.kind.has_tmul_b(), dev_w) {
        (false, Some(dw)) => {
            let ln = spec.log_n as usize;
            let lk = spec.log_k as usize;
            if out_claim.point.len() != spec.out_log_size() as usize {
                return Err(format!(
                    "{NAME_GEMM_PROVER}: out_claim.point arity mismatch"
                ));
            }
            Some(restrict_weight_gpu(
                dw,
                &out_claim.point[..ln],
                lk,
                ln,
                weight_order(spec),
            )?)
        }
        (true, Some(_)) => {
            return Err(format!(
                "{NAME_GEMM_PROVER}: dev_w is only valid on DgradDeg3"
            ));
        }
        _ => None,
    };
    prove_b3_gemm_inner(spec, layout, out_claim, witness, w_gpu, masks, t)
}

fn prove_b3_gemm_inner<F: FsChain>(
    spec: &B3GemmSpec,
    layout: &B3GemmLayout,
    out_claim: &B3OutClaim,
    witness: &B3GemmWitness<'_>,
    pre_w_vec: Option<ScrubVec<E>>,
    masks: &B3GemmMasks,
    t: &mut F,
) -> Result<(B3GemmProof, B3GemmOut), String> {
    let plan = spec.plan().map_err(|e| e.why)?;
    layout.check(spec, &plan).map_err(|e| e.why)?;
    if out_claim.point.len() != spec.out_log_size() as usize {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: out_claim.point len {} != {}",
            spec.name,
            out_claim.point.len(),
            spec.out_log_size()
        ));
    }
    if let Some(om) = out_claim.mask_home {
        if om.kappa.is_zero() {
            return Err(format!(
                "{NAME_GEMM_PROVER}: {}: zero out_claim mask kappa",
                spec.name
            ));
        }
    }
    check_witness_lens(spec, witness)?;
    check_masks(spec, &plan, out_claim.mask_home.is_some(), masks)?;

    let (lk, lm, ln, tl, lb, lbb) = (
        spec.log_k as usize,
        spec.log_m as usize,
        spec.log_n as usize,
        spec.tile_log as usize,
        spec.log_batch as usize,
        spec.log_b_batch as usize,
    );
    let bk = lk - tl;
    let gqa = lb - lbb;
    let deg4 = spec.kind.has_tmul_b();
    let (h_cnt, hb_cnt, n_t) = (1usize << lb, 1 << lbb, 1 << bk);

    let r_j = &out_claim.point[..ln];
    let r_i = &out_claim.point[ln..ln + lm];
    let r_h = &out_claim.point[ln + lm..];
    let mut eq_j = ScrubVec::new(eq_table(r_j));
    let mut eq_i = ScrubVec::new(eq_table(r_i));
    let mut eq_h = ScrubVec::new(eq_table(r_h));

    let m_vals: Vec<E> = masks.homes.iter().map(home_value).collect();
    let nes: Vec<usize> = plan
        .degs
        .iter()
        .map(|&d| {
            block::block_shape(d)
                .map(|s| s.0)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    let s_sum: Vec<E> = masks
        .blocks
        .iter()
        .zip(&nes)
        .map(|(b, &ne)| block_value(b, ne, E::zero()) + block_value(b, ne, E::one()))
        .collect();
    let mu_t =
        pow2_e(plan.total_rounds - 1).mul_fast(s_sum.iter().copied().fold(E::zero(), |a, x| a + x));

    let c_out = match (out_claim.mask_home, masks.out_home()) {
        (Some(om), Some(oh)) => om.kappa.mul_fast(home_value(&oh)),
        (None, None) => E::zero(),
        _ => unreachable!("checked in check_masks"),
    };

    t.absorb(
        B3_GEMM_STMT,
        &encode_b3_gemm_statement(spec, layout, &plan, out_claim),
    );
    absorb_ext(t, MSC_MU_T, &[mu_t]);
    let eps = E::challenge(t, MSC_EPS);
    if eps.is_zero() {
        return Err(format!("{NAME_GEMM_PROVER}: zero eps challenge"));
    }

    let mut rs = RoundState {
        plan: &plan,
        blocks: &masks.blocks,
        nes,
        s_sum,
        eps,
        c_out,
        expected: eps.mul_fast(out_claim.value) + mu_t,
        mask_prefix: E::zero(),
        rounds: Vec::with_capacity(plan.total_rounds),
        point: Vec::with_capacity(plan.total_rounds),
        t,
        #[cfg(test)]
        shadow: Shadow::new(
            spec,
            witness,
            layout.weight_scale,
            &out_claim.point,
            &plan.ts,
            &m_vals,
        ),
    };

    let mut w_vec: ScrubVec<E> = if deg4 {
        ScrubVec::new(Vec::new())
    } else if let Some(wv) = pre_w_vec {
        wv
    } else {
        restrict_weight_cpu(witness.m0_b, eq_j.as_slice(), lk, ln, weight_order(spec))
    };

    // Raised-round shifts applied during Phase 1 (tiny fallback only).
    let mut shift_tmul_a = E::zero();
    let mut shift_tmul_b = E::zero();

    // ---------------- Phase 1: u rounds (0 .. tile_log)
    let mut r_u = Vec::with_capacity(tl);
    if tl > 0 {
        let need_u_a = plan.ts[1] < tl;
        let need_u_b = deg4 && plan.ts[3] < tl;
        let (mut f_a, mut m0_a_sum) = contract_rows_into_tu(
            witness.m0_a,
            witness.tmul_a,
            eq_i.as_slice(),
            h_cnt,
            lm,
            lk,
            tl,
            need_u_a,
        );
        let (mut f_b, mut m0_b_sum) = if deg4 {
            contract_rows_into_tu(
                witness.m0_b,
                witness.tmul_b.unwrap(),
                eq_j.as_slice(),
                hb_cnt,
                ln,
                lk,
                tl,
                need_u_b,
            )
        } else {
            (ScrubVec::new(Vec::new()), None)
        };

        for r in 0..tl {
            let d = plan.degs[r];
            let u_half = 1usize << (tl - 1 - r);
            let u_cur = 2 * u_half;
            let kaps = kappa_nodes(d);
            let hit_a1 = plan.ts[1] == r;
            let hit_b3 = deg4 && plan.ts[3] == r;
            let hit_w2 = !deg4 && plan.ts[2] == r;
            let check_r0 = r == 0;

            let fa = f_a.as_slice();
            let fb = f_b.as_slice();
            let ua = m0_a_sum.as_ref().map(ScrubVec::as_slice);
            let ub = m0_b_sum.as_ref().map(ScrubVec::as_slice);
            let wv = w_vec.as_slice();
            let eh = eq_h.as_slice();
            let ws = layout.weight_scale;
            let m1 = m_vals[1];
            let m2 = m_vals[2];
            let m3 = if deg4 { m_vals[3] } else { E::zero() };

            let (sums, sum1) = (0..(h_cnt * n_t * u_half))
                .into_par_iter()
                .fold(
                    || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                    |mut acc, idx| {
                        let uh = idx & (u_half - 1);
                        let ht = idx >> (tl - 1 - r);
                        let h = ht >> bk;
                        let tv = ht & (n_t - 1);
                        let a_idx0 = ht * u_cur + 2 * uh;
                        let a0 = fa[a_idx0];
                        let a1 = fa[a_idx0 + 1];
                        let da = a1 - a0;

                        let (ua0, dua) = if hit_a1 {
                            let s = ua.unwrap();
                            (s[a_idx0], s[a_idx0 + 1] - s[a_idx0])
                        } else {
                            (E::zero(), E::zero())
                        };

                        let (b0, b1, db, ub0, dub) = if deg4 {
                            let hb = h >> gqa;
                            let b_idx0 = ((hb << bk) | tv) * u_cur + 2 * uh;
                            let v0 = fb[b_idx0];
                            let v1 = fb[b_idx0 + 1];
                            let (u0, du) = if hit_b3 {
                                let s = ub.unwrap();
                                (s[b_idx0], s[b_idx0 + 1] - s[b_idx0])
                            } else {
                                (E::zero(), E::zero())
                            };
                            (v0, v1, v1 - v0, u0, du)
                        } else {
                            let w_idx0 = tv * u_cur + 2 * uh;
                            let v0 = wv[w_idx0];
                            let v1 = wv[w_idx0 + 1];
                            (v0, v1, v1 - v0, E::zero(), E::zero())
                        };

                        let w_h = if deg4 { eh[h] } else { ws.mul_fast(eh[h]) };
                        acc.0[0] += w_h.mul_fast(a0).mul_fast(b0);
                        if check_r0 {
                            acc.1 += w_h.mul_fast(a1).mul_fast(b1);
                        }

                        let mut cur_a = a1;
                        let mut cur_b = b1;
                        let mut cur_ua = ua0 + dua;
                        let mut cur_ub = ub0 + dub;
                        for p in 1..d {
                            cur_a += da;
                            cur_b += db;
                            let mut va = cur_a;
                            if hit_a1 {
                                cur_ua += dua;
                                va += m1.mul_fast(kaps[p]).mul_fast(cur_ua);
                            }
                            let mut vb = cur_b;
                            if hit_b3 {
                                cur_ub += dub;
                                vb += m3.mul_fast(kaps[p]).mul_fast(cur_ub);
                            } else if hit_w2 {
                                vb += m2.mul_fast(kaps[p]);
                            }
                            acc.0[p] += w_h.mul_fast(va).mul_fast(vb);
                        }
                        acc
                    },
                )
                .reduce(
                    || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                    |a, b| merge_acc(a, b, d),
                );

            let ch = rs.finish_round(r, &sums[..d], if check_r0 { Some(sum1) } else { None })?;
            r_u.push(ch);

            fold_scrub(&mut f_a, ch);
            if let Some(ref mut ua_buf) = m0_a_sum {
                fold_scrub(ua_buf, ch);
            }
            if hit_a1 {
                let s1 = m_vals[1].mul_fast(kappa(ch));
                shift_tmul_a += s1;
                let ua_sl = m0_a_sum.as_ref().unwrap().as_slice();
                f_a.as_mut_slice()
                    .par_iter_mut()
                    .zip(ua_sl.par_iter())
                    .for_each(|(dst, &u)| *dst += s1.mul_fast(u));
            }
            if deg4 {
                fold_scrub(&mut f_b, ch);
                if let Some(ref mut ub_buf) = m0_b_sum {
                    fold_scrub(ub_buf, ch);
                }
                if hit_b3 {
                    let s3 = m_vals[3].mul_fast(kappa(ch));
                    shift_tmul_b += s3;
                    let ub_sl = m0_b_sum.as_ref().unwrap().as_slice();
                    f_b.as_mut_slice()
                        .par_iter_mut()
                        .zip(ub_sl.par_iter())
                        .for_each(|(dst, &u)| *dst += s3.mul_fast(u));
                }
            } else {
                fold_scrub(&mut w_vec, ch);
                if hit_w2 {
                    add_shift(&mut w_vec, m_vals[2].mul_fast(kappa(ch)));
                }
            }
        }
    }

    // ---------------- Transition u -> t: materialize (batch, rows, T) tables
    let eq_u = ScrubVec::new(eq_table(&r_u));
    let (mut a_m0, mut a_tm) = contract_u_to_t(
        witness.m0_a,
        witness.tmul_a,
        eq_u.as_slice(),
        shift_tmul_a,
        h_cnt,
        lm,
        lk,
        tl,
    );
    let (mut b_m0, mut b_tm) = if deg4 {
        contract_u_to_t(
            witness.m0_b,
            witness.tmul_b.unwrap(),
            eq_u.as_slice(),
            shift_tmul_b,
            hb_cnt,
            ln,
            lk,
            tl,
        )
    } else {
        (ScrubVec::new(Vec::new()), ScrubVec::new(Vec::new()))
    };
    drop(eq_u);

    // ---------------- Phase 2: t rounds (tile_log .. log_k)
    let m_rows = 1usize << lm;
    let n_rows = 1usize << ln;
    for r in tl..lk {
        let d = plan.degs[r];
        let t_half = 1usize << (lk - 1 - r);
        let t_cur = 2 * t_half;
        let kaps = kappa_nodes(d);
        let hit_a1 = plan.ts[1] == r;
        let hit_b3 = deg4 && plan.ts[3] == r;
        let hit_w2 = !deg4 && plan.ts[2] == r;
        let check_r0 = r == 0;

        let a0s = a_m0.as_slice();
        let a1s = a_tm.as_slice();
        let ei = eq_i.as_slice();
        let m1 = m_vals[1];

        // Evaluate per-(h, th) quadratic sum_i eq_i[i] * a0_i(x) * a1_i(x).
        let ga: Vec<([E; B3_GEMM_DEG_MAX], E)> = (0..h_cnt * t_half)
            .into_par_iter()
            .map(|ht| {
                let h = ht / t_half;
                let th = ht % t_half;
                let row_base = h << lm;
                (0..m_rows)
                    .into_par_iter()
                    .fold(
                        || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                        |mut acc, i| {
                            let idx0 = (row_base | i) * t_cur + 2 * th;
                            let u0 = a0s[idx0];
                            let u1 = a0s[idx0 + 1];
                            let du = u1 - u0;
                            let v0 = a1s[idx0];
                            let v1 = a1s[idx0 + 1];
                            let dv = v1 - v0;
                            let w = ei[i];
                            acc.0[0] += w.mul_fast(u0).mul_fast(v0);
                            if check_r0 {
                                acc.1 += w.mul_fast(u1).mul_fast(v1);
                            }
                            let mut cu = u1;
                            let mut cv = v1;
                            for p in 1..d {
                                cu += du;
                                cv += dv;
                                let vt = if hit_a1 {
                                    cv + m1.mul_fast(kaps[p])
                                } else {
                                    cv
                                };
                                acc.0[p] += w.mul_fast(cu).mul_fast(vt);
                            }
                            acc
                        },
                    )
                    .reduce(
                        || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                        |a, b| merge_acc(a, b, d),
                    )
            })
            .collect();

        let (sums, sum1) = if deg4 {
            let b0s = b_m0.as_slice();
            let b1s = b_tm.as_slice();
            let ej = eq_j.as_slice();
            let m3 = m_vals[3];
            let gb: Vec<([E; B3_GEMM_DEG_MAX], E)> = (0..hb_cnt * t_half)
                .into_par_iter()
                .map(|ht| {
                    let hb = ht / t_half;
                    let th = ht % t_half;
                    let row_base = hb << ln;
                    (0..n_rows)
                        .into_par_iter()
                        .fold(
                            || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                            |mut acc, j| {
                                let idx0 = (row_base | j) * t_cur + 2 * th;
                                let u0 = b0s[idx0];
                                let u1 = b0s[idx0 + 1];
                                let du = u1 - u0;
                                let v0 = b1s[idx0];
                                let v1 = b1s[idx0 + 1];
                                let dv = v1 - v0;
                                let w = ej[j];
                                acc.0[0] += w.mul_fast(u0).mul_fast(v0);
                                if check_r0 {
                                    acc.1 += w.mul_fast(u1).mul_fast(v1);
                                }
                                let mut cu = u1;
                                let mut cv = v1;
                                for p in 1..d {
                                    cu += du;
                                    cv += dv;
                                    let vt = if hit_b3 {
                                        cv + m3.mul_fast(kaps[p])
                                    } else {
                                        cv
                                    };
                                    acc.0[p] += w.mul_fast(cu).mul_fast(vt);
                                }
                                acc
                            },
                        )
                        .reduce(
                            || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                            |a, b| merge_acc(a, b, d),
                        )
                })
                .collect();

            let mut tot = ([E::zero(); B3_GEMM_DEG_MAX], E::zero());
            let eh = eq_h.as_slice();
            for h in 0..h_cnt {
                let hb = h >> gqa;
                let w_h = eh[h];
                for th in 0..t_half {
                    let a_v = &ga[h * t_half + th];
                    let b_v = &gb[hb * t_half + th];
                    for p in 0..d {
                        tot.0[p] += w_h.mul_fast(a_v.0[p]).mul_fast(b_v.0[p]);
                    }
                    if check_r0 {
                        tot.1 += w_h.mul_fast(a_v.1).mul_fast(b_v.1);
                    }
                }
            }
            tot
        } else {
            let mut tot = ([E::zero(); B3_GEMM_DEG_MAX], E::zero());
            let eh = eq_h.as_slice();
            let wv = w_vec.as_slice();
            let ws = layout.weight_scale;
            let m2 = m_vals[2];
            for th in 0..t_half {
                let w0 = wv[2 * th];
                let w1 = wv[2 * th + 1];
                let dw = w1 - w0;
                for h in 0..h_cnt {
                    let a_v = &ga[h * t_half + th];
                    let w_h = ws.mul_fast(eh[h]);
                    tot.0[0] += w_h.mul_fast(a_v.0[0]).mul_fast(w0);
                    if check_r0 {
                        tot.1 += w_h.mul_fast(a_v.1).mul_fast(w1);
                    }
                    let mut cw = w1;
                    for p in 1..d {
                        cw += dw;
                        let vw = if hit_w2 {
                            cw + m2.mul_fast(kaps[p])
                        } else {
                            cw
                        };
                        tot.0[p] += w_h.mul_fast(a_v.0[p]).mul_fast(vw);
                    }
                }
            }
            tot
        };

        let ch = rs.finish_round(r, &sums[..d], if check_r0 { Some(sum1) } else { None })?;
        fold_scrub(&mut a_m0, ch);
        fold_scrub(&mut a_tm, ch);
        if hit_a1 {
            add_shift(&mut a_tm, m_vals[1].mul_fast(kappa(ch)));
        }
        if deg4 {
            fold_scrub(&mut b_m0, ch);
            fold_scrub(&mut b_tm, ch);
            if hit_b3 {
                add_shift(&mut b_tm, m_vals[3].mul_fast(kappa(ch)));
            }
        } else {
            fold_scrub(&mut w_vec, ch);
            if hit_w2 {
                add_shift(&mut w_vec, m_vals[2].mul_fast(kappa(ch)));
            }
        }
    }

    // ---------------- Phase 3: i rounds (log_k .. log_k + log_m)
    let w_head = ScrubVec::new(if deg4 {
        let b0s = b_m0.as_slice();
        let b1s = b_tm.as_slice();
        let ej = eq_j.as_slice();
        let b_head: Vec<E> = (0..hb_cnt)
            .map(|hb| {
                let base = hb << ln;
                (0..n_rows).fold(E::zero(), |acc, j| {
                    acc + ej[j].mul_fast(b0s[base + j]).mul_fast(b1s[base + j])
                })
            })
            .collect();
        (0..h_cnt)
            .map(|h| eq_h.as_slice()[h].mul_fast(b_head[h >> gqa]))
            .collect()
    } else {
        let w_sc = layout.weight_scale.mul_fast(w_vec.as_slice()[0]);
        (0..h_cnt)
            .map(|h| eq_h.as_slice()[h].mul_fast(w_sc))
            .collect()
    });

    for r in lk..lk + lm {
        let d = plan.degs[r];
        let i_half = 1usize << (lm - 1 - (r - lk));
        let i_cur = 2 * i_half;
        let kaps = kappa_nodes(d);
        let hit_a0 = plan.ts[0] == r;
        let hit_a1 = plan.ts[1] == r;

        let a0s = a_m0.as_slice();
        let a1s = a_tm.as_slice();
        let ei = eq_i.as_slice();
        let wh = w_head.as_slice();
        let m0 = m_vals[0];
        let m1 = m_vals[1];

        let (sums, _) = (0..h_cnt * i_half)
            .into_par_iter()
            .fold(
                || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                |mut acc, idx| {
                    let h = idx / i_half;
                    let ih = idx % i_half;
                    let e0 = ei[2 * ih];
                    let e1 = ei[2 * ih + 1];
                    let de = e1 - e0;
                    let idx0 = h * i_cur + 2 * ih;
                    let u0 = a0s[idx0];
                    let u1 = a0s[idx0 + 1];
                    let du = u1 - u0;
                    let v0 = a1s[idx0];
                    let v1 = a1s[idx0 + 1];
                    let dv = v1 - v0;
                    let w = wh[h];
                    acc.0[0] += w.mul_fast(e0).mul_fast(u0).mul_fast(v0);
                    let mut ce = e1;
                    let mut cu = u1;
                    let mut cv = v1;
                    for p in 1..d {
                        ce += de;
                        cu += du;
                        cv += dv;
                        let va = if hit_a0 {
                            cu + m0.mul_fast(kaps[p])
                        } else {
                            cu
                        };
                        let vt = if hit_a1 {
                            cv + m1.mul_fast(kaps[p])
                        } else {
                            cv
                        };
                        acc.0[p] += w.mul_fast(ce).mul_fast(va).mul_fast(vt);
                    }
                    acc
                },
            )
            .reduce(
                || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                |a, b| merge_acc(a, b, d),
            );

        let ch = rs.finish_round(r, &sums[..d], None)?;
        fold_scrub(&mut eq_i, ch);
        fold_scrub(&mut a_m0, ch);
        fold_scrub(&mut a_tm, ch);
        if hit_a0 {
            add_shift(&mut a_m0, m_vals[0].mul_fast(kappa(ch)));
        }
        if hit_a1 {
            add_shift(&mut a_tm, m_vals[1].mul_fast(kappa(ch)));
        }
    }
    drop(w_head);

    // ---------------- Phase 4: j rounds (Deg4 only, log_k + log_m .. + log_n)
    if deg4 {
        let eq_i0 = eq_i.as_slice()[0];
        let mut a_hb_v = vec![E::zero(); hb_cnt];
        for h in 0..h_cnt {
            let hb = h >> gqa;
            a_hb_v[hb] += eq_h.as_slice()[h]
                .mul_fast(eq_i0)
                .mul_fast(a_m0.as_slice()[h])
                .mul_fast(a_tm.as_slice()[h]);
        }
        let a_hb = ScrubVec::new(a_hb_v);

        let j_start = lk + lm;
        for r in j_start..j_start + ln {
            let d = plan.degs[r];
            let j_half = 1usize << (ln - 1 - (r - j_start));
            let j_cur = 2 * j_half;
            let kaps = kappa_nodes(d);
            let hit_b2 = plan.ts[2] == r;
            let hit_b3 = plan.ts[3] == r;

            let b0s = b_m0.as_slice();
            let b1s = b_tm.as_slice();
            let ej = eq_j.as_slice();
            let ahb = a_hb.as_slice();
            let m2 = m_vals[2];
            let m3 = m_vals[3];

            let (sums, _) = (0..hb_cnt * j_half)
                .into_par_iter()
                .fold(
                    || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                    |mut acc, idx| {
                        let hb = idx / j_half;
                        let jh = idx % j_half;
                        let e0 = ej[2 * jh];
                        let e1 = ej[2 * jh + 1];
                        let de = e1 - e0;
                        let idx0 = hb * j_cur + 2 * jh;
                        let u0 = b0s[idx0];
                        let u1 = b0s[idx0 + 1];
                        let du = u1 - u0;
                        let v0 = b1s[idx0];
                        let v1 = b1s[idx0 + 1];
                        let dv = v1 - v0;
                        let w = ahb[hb];
                        acc.0[0] += w.mul_fast(e0).mul_fast(u0).mul_fast(v0);
                        let mut ce = e1;
                        let mut cu = u1;
                        let mut cv = v1;
                        for p in 1..d {
                            ce += de;
                            cu += du;
                            cv += dv;
                            let vb = if hit_b2 {
                                cu + m2.mul_fast(kaps[p])
                            } else {
                                cu
                            };
                            let vt = if hit_b3 {
                                cv + m3.mul_fast(kaps[p])
                            } else {
                                cv
                            };
                            acc.0[p] += w.mul_fast(ce).mul_fast(vb).mul_fast(vt);
                        }
                        acc
                    },
                )
                .reduce(
                    || ([E::zero(); B3_GEMM_DEG_MAX], E::zero()),
                    |a, b| merge_acc(a, b, d),
                );

            let ch = rs.finish_round(r, &sums[..d], None)?;
            fold_scrub(&mut eq_j, ch);
            fold_scrub(&mut b_m0, ch);
            fold_scrub(&mut b_tm, ch);
            if hit_b2 {
                add_shift(&mut b_m0, m_vals[2].mul_fast(kappa(ch)));
            }
            if hit_b3 {
                add_shift(&mut b_tm, m_vals[3].mul_fast(kappa(ch)));
            }
        }
    }

    // ---------------- Phase 5: h rounds (log_batch > 0, GQA-aware)
    if lb > 0 {
        let h_start = if deg4 { lk + lm + ln } else { lk + lm };
        let const_sc = if deg4 {
            eq_i.as_slice()[0].mul_fast(eq_j.as_slice()[0])
        } else {
            layout
                .weight_scale
                .mul_fast(eq_i.as_slice()[0])
                .mul_fast(w_vec.as_slice()[0])
        };

        for b_idx in 0..lb {
            let r = h_start + b_idx;
            let d = plan.degs[r];
            let h_half = 1usize << (lb - 1 - b_idx);
            let fold_b = deg4 && b_idx >= gqa;
            let cur_gqa = gqa.saturating_sub(b_idx);

            let eh = eq_h.as_slice();
            let a0s = a_m0.as_slice();
            let a1s = a_tm.as_slice();
            let b0s = b_m0.as_slice();
            let b1s = b_tm.as_slice();

            let mut sums = [E::zero(); B3_GEMM_DEG_MAX];
            for hh in 0..h_half {
                let (e0, e1) = (eh[2 * hh], eh[2 * hh + 1]);
                let de = e1 - e0;
                let (u0, u1) = (a0s[2 * hh], a0s[2 * hh + 1]);
                let du = u1 - u0;
                let (v0, v1) = (a1s[2 * hh], a1s[2 * hh + 1]);
                let dv = v1 - v0;

                if deg4 {
                    let (bu0, bu1, dbu, bv0, bv1, dbv) = if fold_b {
                        let (x0, x1) = (b0s[2 * hh], b0s[2 * hh + 1]);
                        let (y0, y1) = (b1s[2 * hh], b1s[2 * hh + 1]);
                        (x0, x1, x1 - x0, y0, y1, y1 - y0)
                    } else {
                        let hb = hh >> (cur_gqa - 1);
                        (b0s[hb], b0s[hb], E::zero(), b1s[hb], b1s[hb], E::zero())
                    };
                    sums[0] += const_sc
                        .mul_fast(e0)
                        .mul_fast(u0)
                        .mul_fast(v0)
                        .mul_fast(bu0)
                        .mul_fast(bv0);
                    let (mut ce, mut cu, mut cv, mut cbu, mut cbv) = (e1, u1, v1, bu1, bv1);
                    for p in 1..d {
                        ce += de;
                        cu += du;
                        cv += dv;
                        cbu += dbu;
                        cbv += dbv;
                        sums[p] += const_sc
                            .mul_fast(ce)
                            .mul_fast(cu)
                            .mul_fast(cv)
                            .mul_fast(cbu)
                            .mul_fast(cbv);
                    }
                } else {
                    sums[0] += const_sc.mul_fast(e0).mul_fast(u0).mul_fast(v0);
                    let (mut ce, mut cu, mut cv) = (e1, u1, v1);
                    for p in 1..d {
                        ce += de;
                        cu += du;
                        cv += dv;
                        sums[p] += const_sc.mul_fast(ce).mul_fast(cu).mul_fast(cv);
                    }
                }
            }

            let ch = rs.finish_round(r, &sums[..d], None)?;
            fold_scrub(&mut eq_h, ch);
            fold_scrub(&mut a_m0, ch);
            fold_scrub(&mut a_tm, ch);
            if fold_b {
                fold_scrub(&mut b_m0, ch);
                fold_scrub(&mut b_tm, ch);
            }
        }
    }

    // ---------------- Finals and closing claims
    let finals = if deg4 {
        debug_assert!(!b_m0.is_empty() && !b_tm.is_empty());
        vec![
            a_m0.as_slice()[0],
            a_tm.as_slice()[0],
            b_m0.as_slice()[0],
            b_tm.as_slice()[0],
        ]
    } else {
        vec![a_m0.as_slice()[0], a_tm.as_slice()[0], w_vec.as_slice()[0]]
    };
    absorb_ext(rs.t, SC_FINALS, &finals);

    let inv_2n = pow2_e(plan.total_rounds)
        .inverse()
        .ok_or("pow2 not invertible")?;
    let sigma = rs.mask_prefix + rs.eps.mul_fast(c_out).mul_fast(inv_2n);
    let phi = eval_b3_gemm_phi(
        spec,
        layout.weight_scale,
        &out_claim.point,
        &rs.point,
        &finals,
    );
    if rs.expected - rs.eps.mul_fast(phi) != sigma {
        #[cfg(test)]
        if let Some(sh) = &rs.shadow {
            let fin: Vec<bool> = (0..finals.len()).map(|q| sh.a[q][0] == finals[q]).collect();
            let raw = sh.a.iter().fold(sh.w_eq[0], |acc, v| acc * v[0]);
            return Err(format!(
                "{NAME_GEMM_PROVER}: {}: shadow: finals {fin:?} phi_eq {} pts {} mask {}",
                spec.name,
                raw == phi,
                rs.point.len(),
                rs.expected - rs.eps.mul_fast(raw) == sigma
            ));
        }
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: closing sigma self-check failed",
            spec.name
        ));
    }
    let kappas: Vec<E> = plan.ts.iter().map(|&ta| kappa(rs.point[ta])).collect();

    let proof = B3GemmProof {
        mu_t,
        rounds: rs.rounds,
        finals: finals.clone(),
    };
    let out = build_b3_gemm_out(
        spec,
        layout,
        plan.clone(),
        out_claim,
        rs.eps,
        rs.point,
        sigma,
        kappas,
        &finals,
        plan.total_rounds + 1,
    )
    .map_err(|e| e.why)?;

    Ok((proof, out))
}

// ------------------------------------------------- BR14 wgrads of 1 step

/// The B3 device twin's name of a B3 gradient tensor (`l3.wq` is `l3.g_q`).
pub fn dev_twin_name(tensor: &str) -> Option<String> {
    if tensor == "embedding" {
        return Some("head.g_dU".into());
    }
    let (l, t) = tensor.split_once('.')?;
    let g = match t {
        "wq" => "g_q",
        "wk" => "g_k",
        "wv" => "g_v",
        "wo" => "g_o",
        "w_gate" => "g_gate",
        "w_up" => "g_up",
        "w_down" => "g_down",
        _ => return None,
    };
    Some(format!("{l}.{g}"))
}

/// The secret `N` of the 57 Llama Nano 8M wgrads of 1 step, in
/// [`nano_br14_wgrad_rows`] order (the cells that `BR14` holds). A set from
/// [`Self::from_device`] stays on the device; its host words are fetched
/// only on a call of [`Self::n`] or [`Self::cells`].
pub struct B3Wgrads {
    pub rows: Vec<Br14WgradRow>,
    n: std::sync::OnceLock<Vec<SecretVec<i64>>>,
    /// The tied embedding's scatter leg `[V, d]` (host), if set.
    scat: Option<SecretVec<i64>>,
    #[cfg(feature = "cuda_kernels")]
    dev: Vec<crate::gpu1to1::k2::DevBuf<i64>>,
    #[cfg(feature = "cuda_kernels")]
    scat_dev: Option<crate::gpu1to1::k2::DevBuf<i64>>,
}

/// The scatter leg as a row: the `g_embedding` GEMM order at the `BR14`
/// image of the unembedding slot.
fn scatter_row(rows: &[Br14WgradRow]) -> Result<Br14WgradRow, String> {
    let emb = rows
        .iter()
        .find(|r| r.slot == "g_embedding")
        .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no g_embedding row"))?;
    let (at, log) = br14_b3_scatter_offset().map_err(|e| e.why)?;
    if log != emb.log_size {
        return Err(format!("{NAME_GEMM_PROVER}: scatter 2^{log}, g_embedding 2^{}", emb.log_size));
    }
    Ok(Br14WgradRow { slot: "emb.scatter".into(), offset: at, ..emb.clone() })
}

impl B3Wgrads {
    /// `N` of each row from `get(row)`; refuses a length off the slot.
    pub fn from_fn(
        mut get: impl FnMut(&Br14WgradRow) -> Result<SecretVec<i64>, String>,
    ) -> Result<Self, String> {
        let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
        let mut n = Vec::with_capacity(rows.len());
        for r in &rows {
            let v = get(r)?;
            if v.len() != 1usize << r.log_size {
                return Err(format!(
                    "{NAME_GEMM_PROVER}: {}: {} cells, slot 2^{}",
                    r.slot,
                    v.len(),
                    r.log_size
                ));
            }
            n.push(v);
        }
        Ok(B3Wgrads {
            rows,
            n: std::sync::OnceLock::from(n),
            scat: None,
            #[cfg(feature = "cuda_kernels")]
            dev: Vec::new(),
            #[cfg(feature = "cuda_kernels")]
            scat_dev: None,
        })
    }

    /// Adds the host scatter leg (`[V, d]`, the `g_embedding` cell count).
    pub fn with_scatter(mut self, s: SecretVec<i64>) -> Result<Self, String> {
        let r = scatter_row(&self.rows)?;
        if s.len() != 1usize << r.log_size {
            return Err(format!("{NAME_GEMM_PROVER}: scatter leg of {} cells, owed 2^{}", s.len(), r.log_size));
        }
        self.scat = Some(s);
        Ok(self)
    }

    /// Adds the device twin's `Secret` scatter leg (`emb.scatter`).
    #[cfg(feature = "cuda_kernels")]
    pub fn with_scatter_dev(mut self, b: crate::gpu1to1::k2::DevBuf<i64>) -> Result<Self, String> {
        let r = scatter_row(&self.rows)?;
        if b.len() != 1usize << r.log_size || b.class() != crate::gpu1to1::k2::Class::Secret {
            return Err(format!("{NAME_GEMM_PROVER}: device scatter of {} cells, class {:?}", b.len(), b.class()));
        }
        self.scat_dev = Some(b);
        Ok(self)
    }

    /// Whether the scatter leg is set (host or device).
    pub fn has_scatter(&self) -> bool {
        #[cfg(feature = "cuda_kernels")]
        {
            if self.scat_dev.is_some() {
                return true;
            }
        }
        self.scat.is_some()
    }

    /// The device twin's `Secret` wgrad tensors by name (`B3TraceDev::take_i64`),
    /// kept on the device; refuses a length off the slot or a public buffer.
    #[cfg(feature = "cuda_kernels")]
    pub fn from_device(
        mut take: impl FnMut(&str) -> Result<crate::gpu1to1::k2::DevBuf<i64>, String>,
    ) -> Result<Self, String> {
        let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
        let mut dev = Vec::with_capacity(rows.len());
        for r in &rows {
            let name = dev_twin_name(&r.tensor)
                .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no twin name for {}", r.tensor))?;
            let b = take(&name)?;
            if b.len() != 1usize << r.log_size || b.class() != crate::gpu1to1::k2::Class::Secret {
                return Err(format!(
                    "{NAME_GEMM_PROVER}: {}: {} device cells of class {:?}, slot 2^{} Secret",
                    r.slot,
                    b.len(),
                    b.class(),
                    r.log_size
                ));
            }
            dev.push(b);
        }
        Ok(B3Wgrads { rows, n: std::sync::OnceLock::new(), scat: None, dev, scat_dev: None })
    }

    /// Whether the cells live on the device (BR14 is written D2D).
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "cuda_kernels")]
        {
            !self.dev.is_empty()
        }
        #[cfg(not(feature = "cuda_kernels"))]
        false
    }

    fn host(&self) -> &[SecretVec<i64>] {
        self.n.get_or_init(|| {
            #[cfg(feature = "cuda_kernels")]
            {
                self.dev
                    .iter()
                    .map(|b| {
                        SecretVec::new(b.download().unwrap_or_else(|e| {
                            panic!("{NAME_GEMM_PROVER}: wgrad download: {e:?}")
                        }))
                    })
                    .collect()
            }
            #[cfg(not(feature = "cuda_kernels"))]
            Vec::new()
        })
    }

    /// From the CPU trace: `GradLegs::n` (leg A only for `embedding`).
    pub fn from_trace(tr: &B3Trace) -> Result<Self, String> {
        Self::from_fn(|r| {
            let g = tr
                .grads
                .iter()
                .find(|g| g.name == r.tensor)
                .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no B3 gradient {}", r.tensor))?;
            Ok(SecretVec::new(g.n.to_vec()))
        })
    }

    /// From the device twin's tensors by name (`B3TraceDev::get`).
    pub fn from_named(
        mut get: impl FnMut(&str) -> Result<SecretVec<i64>, String>,
    ) -> Result<Self, String> {
        Self::from_fn(|r| {
            get(&dev_twin_name(&r.tensor)
                .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no twin name for {}", r.tensor))?)
        })
    }

    /// `N` of row `i` (`N[out, in]` row-major).
    pub fn n(&self, i: usize) -> &[i64] {
        &self.host()[i]
    }

    /// The BR14 cells of row `i`: `from_i64(N)` in the slot order of
    /// `br14_wgrad_cells_for_spec` (`[in, out]`, `wq [4, d, dh]`) (secret).
    pub fn cells(&self, i: usize) -> SecretVec<B> {
        let r = &self.rows[i];
        let c = br14_wgrad_cells_for_spec(&r.spec, self.n(i))
            .unwrap_or_else(|e| panic!("{NAME_GEMM_PROVER}: {}: {}", r.slot, e.why));
        SecretVec::new(c)
    }
}

/// `src` (`[out, in]` row-major) in the `BR14` order of `spec`.
fn to_br14_order<T: Copy + Default>(spec: &B3GemmSpec, src: &[T]) -> Result<SecretVec<T>, String> {
    let (m, n, ln) = (1usize << spec.log_m, 1usize << spec.log_n, spec.log_n as usize);
    if src.len() != m * n || spec.log_batch != 0 {
        return Err(format!("{NAME_GEMM_PROVER}: {}: {} cells for [2^{}, 2^{}]", spec.name, src.len(), spec.log_m, spec.log_n));
    }
    let mut out = SecretVec::new(vec![T::default(); m * n]);
    for iv in 0..m {
        for jv in 0..n {
            out[spec.out_slot_index(0, iv, jv)] = src[(iv << ln) | jv];
        }
    }
    Ok(out)
}

/// The host B3 gradients of 1 step (secret), each in `BR14` order: the 57
/// wgrads of [`nano_br14_wgrad_rows`] then the scatter leg (index 57), with
/// per-cell `e_G` and the floor rows `a` (out side) and `b` (in side; empty
/// for the scatter leg), `e_G = a[out] + b[in] - 18` (scatter: `a[in] - 9`).
pub struct B3HostGrads {
    pub rows: Vec<Br14WgradRow>,
    pub n: Vec<SecretVec<i64>>,
    pub e_g: Vec<SecretVec<i32>>,
    pub a: Vec<SecretVec<i32>>,
    pub b: Vec<SecretVec<i32>>,
}

impl B3HostGrads {
    /// From the CPU trace; refuses a tensor whose `e_G` is not its floor sum.
    pub fn from_trace(tr: &B3Trace) -> Result<Self, String> {
        let mut rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
        rows.push(scatter_row(&rows)?);
        let cap = rows.len();
        let (mut n, mut e_g, mut a, mut b) = (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
        for r in &rows {
            let scat = r.slot == "emb.scatter";
            let g = tr
                .grads
                .iter()
                .find(|g| g.name == r.tensor)
                .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no B3 gradient {}", r.tensor))?;
            let bad = || format!("{NAME_GEMM_PROVER}: {}: e_G off its floor rows", r.slot);
            let (gn, ge, fa, fb): (&[i64], &[i32], &[i32], &[i32]) = if scat {
                let (sn, se) = g.scatter.as_ref().ok_or_else(bad)?;
                (&sn[..], &se[..], &g.scat_a.as_ref().ok_or_else(bad)?[..], &[])
            } else {
                let (fa, fb) = g.ab.as_ref().ok_or_else(bad)?;
                (&g.n[..], &g.e_g[..], &fa[..], &fb[..])
            };
            let (rn, cn) = (1usize << r.spec.log_m, 1usize << r.spec.log_n);
            if (g.rows, g.cols) != (rn, cn) || fa.len() != if scat { cn } else { rn } || (!scat && fb.len() != cn) {
                return Err(bad());
            }
            let ok = (0..rn * cn).all(|i| {
                let (iv, jv) = (i / cn, i % cn);
                ge[i] == if scat { fa[jv] - 9 } else { fa[iv] + fb[jv] - 18 }
            });
            if !ok {
                return Err(bad());
            }
            n.push(to_br14_order(&r.spec, gn)?);
            e_g.push(to_br14_order(&r.spec, ge)?);
            a.push(SecretVec::new(fa.to_vec()));
            b.push(SecretVec::new(fb.to_vec()));
        }
        Ok(B3HostGrads { rows, n, e_g, a, b })
    }

    /// The `BR14` B3 region runs `(offset, from_i64(N))` (secret).
    pub fn region(&self) -> Vec<(u64, Vec<B>)> {
        self.rows.iter().zip(&self.n).map(|(r, n)| (r.offset, n.iter().map(|&x| embed_i128(i128::from(x))).collect())).collect()
    }
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_b3_i64_to_gl_order_dev(
        d_in: *const i64,
        d_out: *mut u64,
        log_m: std::os::raw::c_int,
        log_n: std::os::raw::c_int,
        order_kind: std::os::raw::c_int,
        dh_bits: std::os::raw::c_int,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut std::ffi::c_void,
    ) -> std::os::raw::c_int;
}

/// `(order_kind, dh_bits)` of `zkml_tv_b3_i64_to_gl_order_dev` for row `r`.
#[cfg(feature = "cuda_kernels")]
fn br14_order_args(r: &Br14WgradRow) -> Result<(i32, i32), String> {
    let s = &r.spec;
    if s.log_batch != 0 || s.log_m + s.log_n != r.log_size {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: GEMM [2^{}, 2^{}] x 2^{} off slot 2^{}",
            r.slot, s.log_m, s.log_n, s.log_batch, r.log_size
        ));
    }
    match s.br14_wgrad_order() {
        Some(B3MatrixOrder::RowMajor) => Ok((0, 0)),
        Some(B3MatrixOrder::Transposed) => Ok((1, 0)),
        Some(B3MatrixOrder::HeadGrouped { dh_bits }) => Ok((2, dh_bits as i32)),
        None => Err(format!("{NAME_GEMM_PROVER}: {}: no BR14 wgrad order", r.slot)),
    }
}

/// `[at, at + 2^log_size)` of row `r` inside a `BR14` buffer of `len` cells.
#[cfg(feature = "cuda_kernels")]
fn br14_span(r: &Br14WgradRow, len: usize) -> Result<(usize, usize), String> {
    let n = 1usize << r.log_size;
    let at = usize::try_from(r.offset).map_err(|_| format!("{NAME_GEMM_PROVER}: {} offset", r.slot))?;
    if at.checked_add(n).is_none_or(|e| e > len) {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {} cells [{at}, +{n}) off BR14 ({len} cells)",
            r.slot
        ));
    }
    Ok((at, n))
}

/// The device set into `br14` by `zkml_tv_b3_i64_to_gl_order_dev` in the
/// slot order of `br14_wgrad_cells_for_spec` (no host copy); refuses the
/// whole write if a word lies outside `|v| < 2^62`.
#[cfg(feature = "cuda_kernels")]
fn write_br14_dev(
    br14: &mut crate::tv::scale_a17_gpu::A17DevBuf<u64>,
    g: &B3Wgrads,
) -> Result<u64, String> {
    use crate::tv::scale_a17_gpu::A17DevBuf;
    if g.dev.len() != g.rows.len() {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {} device wgrads for {} rows",
            g.dev.len(),
            g.rows.len()
        ));
    }
    Stream::main()
        .sync()
        .map_err(|e| format!("{NAME_GEMM_PROVER}: wgrad stream: {e:?}"))?;
    let mut bad = A17DevBuf::<u64>::alloc(1, false)?;
    let mut why = A17DevBuf::<u32>::alloc(1, false)?;
    bad.memset_prefix(1, 0)?;
    why.memset_prefix(1, 0)?;
    let mut n = 0u64;
    let srow = match &g.scat_dev {
        Some(s) => Some((scatter_row(&g.rows)?, s)),
        None => None,
    };
    let jobs = g.rows.iter().zip(&g.dev).chain(srow.as_ref().map(|(r, s)| (r, *s)));
    for (r, src) in jobs {
        let (at, len) = br14_span(r, br14.len())?;
        if src.len() != len {
            return Err(format!("{NAME_GEMM_PROVER}: {}: {} device cells", r.slot, src.len()));
        }
        let (kind, dh) = br14_order_args(r)?;
        // SAFETY: `[at, at + len)` lies in `br14`; `src` holds `len` words,
        // `len = 2^(log_m + log_n)` (checked in `br14_order_args`).
        let rc = unsafe {
            zkml_tv_b3_i64_to_gl_order_dev(
                src.ptr() as *const i64,
                br14.as_mut_ptr().add(at),
                r.spec.log_m as i32,
                r.spec.log_n as i32,
                kind,
                dh,
                bad.as_mut_ptr(),
                why.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("{NAME_GEMM_PROVER}: {}: BR14 conversion rc {rc}", r.slot));
        }
        n += len as u64;
    }
    let nb = bad.read_one(0)?;
    if nb != 0 {
        return Err(format!(
            "{NAME_GEMM_PROVER}: BR14 conversion refused {nb} words (why {:#x})",
            why.read_one(0)?
        ));
    }
    Ok(n)
}

/// Writes the 57 wgrads and the scatter leg (if set) into their B3 region
/// cells of the `BR14` buffer (canonical words); returns the cells written.
/// The rest of `br14` is left as it is. A device set is converted on the
/// device (no upload).
#[cfg(feature = "cuda_kernels")]
pub fn write_br14_wgrads(
    br14: &mut crate::tv::scale_a17_gpu::A17DevBuf<u64>,
    g: &B3Wgrads,
) -> Result<u64, String> {
    let mut n = if g.on_device() { write_br14_dev(br14, g)? } else { 0 };
    let scat = match &g.scat {
        Some(s) => {
            let r = scatter_row(&g.rows)?;
            let c = br14_wgrad_cells_for_spec(&r.spec, s).map_err(|e| e.why)?;
            Some((r, SecretVec::new(c)))
        }
        None => None,
    };
    let n_host = if g.on_device() { 0 } else { g.rows.len() };
    let jobs = (0..n_host).map(|i| (g.rows[i].clone(), g.cells(i))).chain(scat);
    for (r, cells) in jobs {
        let (at, len) = br14_span(&r, br14.len())?;
        if cells.len() != len {
            return Err(format!("{NAME_GEMM_PROVER}: {}: {} host cells", r.slot, cells.len()));
        }
        let mut w = SecretVec::with_capacity(len);
        for &x in cells.iter() {
            w.push(canon(x));
        }
        // SAFETY: `[at, at + len)` lies in `br14` (checked); `w` is live.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                br14.as_mut_ptr().add(at) as *mut std::ffi::c_void,
                w.as_ptr() as *const std::ffi::c_void,
                8 * len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return Err(format!(
                "{NAME_GEMM_PROVER}: {}: BR14 upload rc {rc}",
                r.slot
            ));
        }
        n += len as u64;
    }
    Ok(n)
}

/// The `m0` and `tile_mul` operand of 1 cast site (secret).
pub struct CastOperand {
    pub codes: SecretVec<u8>,
    pub m0: SecretVec<B>,
    pub tmul: SecretVec<B>,
}

/// The operand of trace cast `c`: `m0 = m0_of(code)` (`[row, k]`) and
/// `tile_mul` per `(row, tile)`, as the B3 reference casts it.
pub fn cast_operand(c: &CastTrace) -> Result<CastOperand, String> {
    let cin = CastIn {
        w: c.w.to_vec(),
        rows: c.rows,
        k: c.k,
        tile: c.tile,
        grid: c.grid.to_vec(),
        group: c.group.clone(),
        n_groups: c.e_floor.len(),
        b_bits: c.b_bits,
    };
    let mut cw =
        cast_e4m3(cin).map_err(|e| format!("{NAME_GEMM_PROVER}: cast {}: {e:?}", c.site))?;
    let codes = SecretVec::new(std::mem::take(&mut cw.code));
    let mut m0 = SecretVec::with_capacity(codes.len());
    for &x in codes.iter() {
        m0.push(embed_i128(m0_of(x)));
    }
    let mut tmul = SecretVec::with_capacity(cw.tile_mul.len());
    for &x in &cw.tile_mul {
        tmul.push(embed_i128(i128::from(x)));
    }
    scrub_vec(&mut cw.w);
    scrub_vec(&mut cw.tile_mul);
    Ok(CastOperand { codes, m0, tmul })
}

/// The trace cast that GEMM operand `src` reads; refuses an `MR14` weight.
pub fn trace_cast<'t>(tr: &'t B3Trace, src: &B3OperandSrc) -> Result<&'t CastTrace, String> {
    let (casts, site) = match src {
        B3OperandSrc::LayerCast { layer, site } => {
            let lt = tr
                .layers
                .get(*layer as usize)
                .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no layer {layer}"))?;
            (&lt.casts, format!("{site:?}"))
        }
        B3OperandSrc::HeadCast { arm } => (&tr.head.casts, format!("{arm:?}")),
        B3OperandSrc::Mr14Weight { .. } => {
            return Err(format!(
                "{NAME_GEMM_PROVER}: an MR14 weight is no trace cast"
            ))
        }
    };
    casts
        .iter()
        .find(|c| c.site == site)
        .ok_or_else(|| format!("{NAME_GEMM_PROVER}: no trace cast {site}"))
}

/// The 2 operands of wgrad `spec` from the trace, sized to the spec.
pub fn wgrad_operands(
    tr: &B3Trace,
    spec: &B3GemmSpec,
) -> Result<(CastOperand, CastOperand), String> {
    let a = cast_operand(trace_cast(tr, &spec.op_a)?)?;
    let b = cast_operand(trace_cast(tr, &spec.op_b)?)?;
    let tb = spec
        .b_tmul_log_size()
        .ok_or_else(|| format!("{NAME_GEMM_PROVER}: {}: no tmul_b", spec.name))?;
    let ok = a.m0.len() == 1usize << spec.a_m0_log_size()
        && a.tmul.len() == 1usize << spec.a_tmul_log_size()
        && b.m0.len() == 1usize << spec.b_m0_log_size()
        && b.tmul.len() == 1usize << tb;
    if !ok {
        return Err(format!(
            "{NAME_GEMM_PROVER}: {}: trace operands off the spec",
            spec.name
        ));
    }
    Ok((a, b))
}

/// Packs the reserved BR14 span before its commitment. Each GEMM uses the
/// same output mask home for the gradient and round-mask claims.
pub fn pack_br14_wgrad_masks(masks: &[B3GemmMasks]) -> Result<SecretVec<B>, String> {
    let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
    let slots = nano_br14_wgrad_mask_slots().map_err(|e| e.why)?;
    if masks.len() != rows.len() {
        return Err(format!("{NAME_GEMM_PROVER}: expected {} BR14 mask sets", rows.len()));
    }
    let mut packed = SecretVec::new(vec![B::zero(); (BR14_WGRAD_MASK_LIMIT - BR14_WGRAD_MASK_BASE) as usize]);
    for ((row, slot), masks) in rows.iter().zip(&slots).zip(masks) {
        let plan = row.spec.plan().map_err(|e| e.why)?;
        check_masks(&row.spec, &plan, true, masks)?;
        for (&offset, block) in slot.blocks.iter().zip(&masks.blocks) {
            let start = (offset - BR14_WGRAD_MASK_BASE) as usize;
            packed[start..start + block.len()].copy_from_slice(block);
        }
        let start = (slot.out_home - BR14_WGRAD_MASK_BASE) as usize;
        packed[start..start + 4].copy_from_slice(&masks.out_home_buf[0]);
    }
    Ok(packed)
}

/// Proves the masked BR14 wgrad reductions in the verifier's row order.
///
/// The caller must bind the source and mask commitments before deriving
/// points and authenticate the returned claims in the opening schedule.
/// This helper absorbs the BR14 root and produces the reductions; it does
/// not open any commitment.
pub fn prove_br14_wgrad_section<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    layouts: &[B3GemmLayout],
    wit: &[B3GemmWitness<'_>],
    masks: &[B3GemmMasks],
    out_masks: &[B3OutMask],
) -> Result<(Vec<Br14TieUnit>, Vec<B3GemmOut>), String> {
    prove_br14_wgrad_range(t, br14_root, 0..NANO_BR14_WGRADS, layouts, wit, masks, out_masks)
}

/// Prove the head's or one layer's canonical GEMM reductions on a fork
/// already bound to that producer's commitments.
pub fn prove_nano_br14_wgrad_subset<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    layer: Option<u32>,
    layouts: &[B3GemmLayout],
    wit: &[B3GemmWitness<'_>],
    masks: &[B3GemmMasks],
    out_masks: &[B3OutMask],
) -> Result<(Vec<Br14TieUnit>, Vec<B3GemmOut>), String> {
    let scope = nano_wgrad_scope_rows(layer).map_err(|e| e.why)?;
    prove_br14_wgrad_range(t, br14_root, scope, layouts, wit, masks, out_masks)
}

fn prove_br14_wgrad_range<F: FsChain>(
    t: &mut F,
    br14_root: &[u8; 32],
    scope: std::ops::Range<usize>,
    layouts: &[B3GemmLayout],
    wit: &[B3GemmWitness<'_>],
    masks: &[B3GemmMasks],
    out_masks: &[B3OutMask],
) -> Result<(Vec<Br14TieUnit>, Vec<B3GemmOut>), String> {
    let rows = nano_br14_wgrad_rows().map_err(|e| e.why)?;
    let slots = nano_br14_wgrad_mask_slots().map_err(|e| e.why)?;
    let rows = &rows[scope.clone()];
    let slots = &slots[scope];
    let n = rows.len();
    if layouts.len() != n || wit.len() != n || masks.len() != n || out_masks.len() != n {
        return Err(format!(
            "{NAME_GEMM_PROVER}: BR14 tie inputs off the {n} wgrad rows"
        ));
    }
    for (i, (row, slot)) in rows.iter().zip(slots).enumerate() {
        let lay = &layouts[i];
        if lay.out_offset != row.offset {
            return Err(format!(
                "{NAME_GEMM_PROVER}: {}: out at {}, slot at {}",
                row.slot, lay.out_offset, row.offset
            ));
        }
        let mask = out_masks[i];
        if lay.mask_oracle != ORACLE_BR14
            || lay.blocks != slot.blocks
            || mask.out_home_oracle != ORACLE_BR14
            || mask.rb_home_oracle != ORACLE_BR14
            || mask.out_home_cell != slot.out_home
            || mask.rb_home_cell != slot.out_home
            || mask.kappa.is_zero()
        {
            return Err(format!(
                "{NAME_GEMM_PROVER}: {}: output and round masks must use their BR14 slots",
                row.slot
            ));
        }
        let plan = row.spec.plan().map_err(|e| e.why)?;
        lay.check(&row.spec, &plan).map_err(|e| e.why)?;
        check_witness_lens(&row.spec, &wit[i])?;
        check_masks(&row.spec, &plan, true, &masks[i])?;
    }

    t.absorb(BR14_TIE_ROOT, br14_root);
    let (mut units, mut outs) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (i, row) in rows.iter().enumerate() {
        let lay = &layouts[i];
        let mask = out_masks[i];
        let home = &masks[i].out_home_buf[0];
        let point = br14_tie_point(t, &row.spec);
        let raw = eval_b3_gemm_out_at(&row.spec, lay.weight_scale, &wit[i], &point)?;
        let value = raw + mask.kappa * home_value(home);
        let claim = B3OutClaim {
            point,
            value,
            mask_home: Some(mask),
        };
        let (proof, out) = prove_b3_gemm_unit(&row.spec, lay, &claim, &wit[i], &masks[i], t)?;
        units.push(Br14TieUnit {
            layout: lay.clone(),
            value,
            mask_home: Some(mask),
            proof,
        });
        outs.push(out);
    }
    Ok((units, outs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::fasr_next::b1_k17::m0_of;
    use zkml_reduction::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
    use zkml_reduction::fasr_next::field::embed_i128;
    use zkml_reduction::fasr_next::fs::Blake3Chain;
    use zkml_reduction::fasr_next::msc::{check_rows, CellSource, LinClaim};
    use zkml_reduction::tv::b3_gemm_ver::{
        br14_wgrad_offset, check_b3_gemm_closings, mr14_weight_offset, nano_head_gemm_table,
        nano_layer_gemm_table, pack_mask_cells, verify_b3_gemm_unit, B3ColPlacement, B3GemmKind,
        B3M0Placement, B3OutMask, B3OutSlot,
    };
    use zkml_reduction::tv::f8_contract::{
        TensorKind, ORACLE_BR14, ORACLE_HEAD_BWD, ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN,
        ORACLE_MR14,
    };
    use zkml_reduction::tv::layer_bwd_oracle::{CastSite, NormSite, O2_SITE_CELLS};
    use zkml_reduction::tv::SplitMix;
    use zkml_reduction::wipe::readback;

    /// Region-backed oracle table with `O(1)` lookup for full-size Nano tests.
    struct RegionOracles(Vec<(u32, u64, Vec<B>)>);

    impl RegionOracles {
        fn new() -> Self {
            RegionOracles(Vec::new())
        }
        fn put(&mut self, oracle: u32, base: u64, vals: Vec<B>) {
            self.0.push((oracle, base, vals));
        }
    }

    impl CellSource for RegionOracles {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            for (o, base, v) in &self.0 {
                if *o == oracle && idx >= *base && idx < *base + v.len() as u64 {
                    return v[(idx - *base) as usize];
                }
            }
            B::zero()
        }
    }

    fn chain(seed: u8) -> Blake3Chain {
        Blake3Chain::new(b"TV-B3-GEMM-GPU-TEST", MODE_H1K3E, FIELD_GF3, &[seed; 32])
    }

    fn rand_b(rng: &mut SplitMix) -> B {
        B::from(rng.next_u64() % 0xFFFF_FFFF_0000_0001u64)
    }

    fn rand_e(rng: &mut SplitMix) -> E {
        E::from_coords(&[rand_b(rng), rand_b(rng), rand_b(rng)]).unwrap()
    }

    fn pick_e4m3(rng: &mut SplitMix) -> u8 {
        loop {
            let c = (rng.next_u64() & 0xFF) as u8;
            if c & 0x7F != 0x7F {
                return c;
            }
        }
    }

    fn align_up(x: u64, a: u64) -> u64 {
        (x + a - 1) & !(a - 1)
    }

    /// Synthesizes a valid non-overlapping `B3GemmLayout` for any Nano `spec`.
    fn synth_layout(
        spec: &B3GemmSpec,
        plan: &B3GemmPlan,
        rng: &mut SplitMix,
    ) -> (B3GemmLayout, u64) {
        let mask_oracle = match spec.op_a {
            B3OperandSrc::LayerCast { .. } => ORACLE_LAYER_MAIN,
            B3OperandSrc::HeadCast { .. } => ORACLE_HEAD_BWD,
            B3OperandSrc::Mr14Weight { .. } => ORACLE_LAYER_MAIN,
        };
        let out_offset = match &spec.out_slot {
            B3OutSlot::Br14Wgrad { name, .. } => br14_wgrad_offset(name).unwrap().0,
            B3OutSlot::LayerNorm { .. } | B3OutSlot::HeadNorm { .. } => 0,
        };

        // Start cursor above any out_slot on mask_oracle.
        let mut cur = if spec.out_slot.oracle() == mask_oracle {
            1u64 << spec.out_log_size()
        } else {
            0
        };

        let mut alloc_col = |log_sz: u32| -> u64 {
            let sz = 1u64 << log_sz;
            cur = align_up(cur, sz);
            let off = cur;
            cur += sz;
            off
        };

        let tmul_a_off = alloc_col(spec.a_tmul_log_size());
        let tmul_b_off = spec.b_tmul_log_size().map(&mut alloc_col);

        let m0_a_direct = matches!(spec.op_a, B3OperandSrc::HeadCast { .. })
            .then(|| alloc_col(spec.a_m0_log_size()));
        let m0_b_direct = match spec.op_b {
            B3OperandSrc::HeadCast { .. } => Some(alloc_col(spec.b_m0_log_size())),
            B3OperandSrc::Mr14Weight {
                kind, layer, unemb, ..
            } => Some(mr14_weight_offset(kind, layer, unemb).unwrap().0),
            B3OperandSrc::LayerCast { .. } => None,
        };

        let n_homes = spec.kind.n_atoms() + 1;
        let (blocks, home_offs, _end) = pack_mask_cells(cur, &plan.degs, n_homes).unwrap();

        let m0_a = match spec.op_a {
            B3OperandSrc::LayerCast { site, .. } => B3M0Placement::LayerO2Y2 {
                y1: site.id() * O2_SITE_CELLS,
                home_oracle: mask_oracle,
                home_cell: home_offs[0],
            },
            B3OperandSrc::HeadCast { .. } => B3M0Placement::DirectCol {
                oracle: ORACLE_HEAD_BWD,
                offset: m0_a_direct.unwrap(),
                home_oracle: mask_oracle,
                home_cell: home_offs[0],
            },
            B3OperandSrc::Mr14Weight { .. } => unreachable!(),
        };

        let m0_b = match spec.op_b {
            B3OperandSrc::LayerCast { site, .. } => B3M0Placement::LayerO2Y2 {
                y1: site.id() * O2_SITE_CELLS,
                home_oracle: mask_oracle,
                home_cell: home_offs[2],
            },
            B3OperandSrc::HeadCast { .. } => B3M0Placement::DirectCol {
                oracle: ORACLE_HEAD_BWD,
                offset: m0_b_direct.unwrap(),
                home_oracle: mask_oracle,
                home_cell: home_offs[2],
            },
            B3OperandSrc::Mr14Weight { .. } => B3M0Placement::DirectCol {
                oracle: ORACLE_MR14,
                offset: m0_b_direct.unwrap(),
                home_oracle: mask_oracle,
                home_cell: home_offs[2],
            },
        };

        let tmul_a = B3ColPlacement {
            oracle: mask_oracle,
            offset: tmul_a_off,
            home_oracle: mask_oracle,
            home_cell: home_offs[1],
        };
        let tmul_b = tmul_b_off.map(|off| B3ColPlacement {
            oracle: mask_oracle,
            offset: off,
            home_oracle: mask_oracle,
            home_cell: home_offs[3],
        });

        let weight_scale = if spec.kind.has_tmul_b() {
            E::one()
        } else {
            pow2_e(9 + (rng.next_u64() % 5) as usize)
        };

        let layout = B3GemmLayout {
            mask_oracle,
            blocks,
            out_offset,
            m0_a,
            tmul_a,
            m0_b,
            tmul_b,
            weight_scale,
        };
        (layout, home_offs[spec.kind.n_atoms()])
    }

    fn dense_gemm(spec: &B3GemmSpec, weight_scale: E, w: &B3GemmWitness<'_>) -> Vec<B> {
        let (lk, lm, ln, tl, lb, lbb) = (
            spec.log_k as usize,
            spec.log_m as usize,
            spec.log_n as usize,
            spec.tile_log as usize,
            spec.log_batch as usize,
            spec.log_b_batch as usize,
        );
        let (m, n, k, h_cnt, bk, gqa) =
            (1usize << lm, 1 << ln, 1 << lk, 1 << lb, lk - tl, lb - lbb);
        let ws = weight_scale.coords()[0];
        let mut out = vec![B::zero(); 1usize << spec.out_log_size()];
        for hv in 0..h_cnt {
            let hbv = hv >> gqa;
            for iv in 0..m {
                let a_row = (hv << lm) | iv;
                for jv in 0..n {
                    let b_row = (hbv << ln) | jv;
                    let mut acc = B::zero();
                    for kv in 0..k {
                        let tv = kv >> tl;
                        let av = w.m0_a[(a_row << lk) | kv] * w.tmul_a[(a_row << bk) | tv];
                        let bv = if let Some(tb) = w.tmul_b {
                            w.m0_b[(b_row << lk) | kv] * tb[(b_row << bk) | tv]
                        } else {
                            w.m0_b[spec.mr14_weight_index(kv, jv).unwrap()] * ws
                        };
                        acc += av * bv;
                    }
                    out[spec.out_slot_index(hv, iv, jv)] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn roundtrip_all_nano_head_and_layer0_gemms() {
        let mut specs = nano_head_gemm_table();
        specs.extend(nano_layer_gemm_table(0));
        assert_eq!(specs.len(), 20);

        for (idx, spec) in specs.iter().enumerate() {
            let mut rng = SplitMix(0xB300_0000 + idx as u64);
            let plan = spec.plan().unwrap();
            let (layout, out_home_cell) = synth_layout(spec, &plan, &mut rng);

            let codes_a: Vec<u8> = (0..1usize << spec.a_m0_log_size())
                .map(|_| pick_e4m3(&mut rng))
                .collect();
            let m0_a: Vec<B> = codes_a.iter().map(|&c| embed_i128(m0_of(c))).collect();
            let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
                .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
                .collect();

            let (codes_b, m0_b, tmul_b) = if spec.kind.has_tmul_b() {
                let cb: Vec<u8> = (0..1usize << spec.b_m0_log_size())
                    .map(|_| pick_e4m3(&mut rng))
                    .collect();
                let mb: Vec<B> = cb.iter().map(|&c| embed_i128(m0_of(c))).collect();
                let tb: Vec<B> = (0..1usize << spec.b_tmul_log_size().unwrap())
                    .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
                    .collect();
                (cb, mb, Some(tb))
            } else {
                let wf: Vec<B> = (0..1usize << spec.b_m0_log_size())
                    .map(|_| rand_b(&mut rng))
                    .collect();
                (Vec::new(), wf, None)
            };

            let witness = B3GemmWitness {
                m0_a: &m0_a,
                tmul_a: &tmul_a,
                m0_b: &m0_b,
                tmul_b: tmul_b.as_deref(),
            };

            let out_point: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
            let raw_val =
                eval_b3_gemm_out_at(spec, layout.weight_scale, &witness, &out_point).unwrap();

            let masked_out = idx % 2 == 0;
            let masks =
                B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), masked_out, || rand_b(&mut rng))
                    .unwrap();
            let (value, mask_home) = if masked_out {
                let ko = rand_e(&mut rng);
                let om = if spec.out_slot.oracle() == layout.mask_oracle {
                    B3OutMask::same_oracle(layout.mask_oracle, out_home_cell, ko)
                } else {
                    let br14_home = align_up(layout.out_offset + (1u64 << spec.out_log_size()), 4);
                    B3OutMask {
                        out_home_oracle: ORACLE_BR14,
                        out_home_cell: br14_home,
                        rb_home_oracle: layout.mask_oracle,
                        rb_home_cell: out_home_cell,
                        kappa: ko,
                    }
                };
                (
                    raw_val + ko.mul_fast(home_value(&masks.out_home().unwrap())),
                    Some(om),
                )
            } else {
                (raw_val, None)
            };
            let out_claim = B3OutClaim {
                point: out_point,
                value,
                mask_home,
            };

            let mut ch_p = chain(0x70 + idx as u8);
            let (proof, out_p) =
                prove_b3_gemm_unit(spec, &layout, &out_claim, &witness, &masks, &mut ch_p)
                    .unwrap_or_else(|e| panic!("prove failed on {}: {e}", spec.name));

            let mut ch_v = chain(0x70 + idx as u8);
            let out_v = verify_b3_gemm_unit(spec, &layout, &out_claim, &mut ch_v, &proof)
                .unwrap_or_else(|e| panic!("verify failed on {}: {}", spec.name, e.why));

            assert_eq!(
                ch_p.digest(),
                ch_v.digest(),
                "{}: transcript digest mismatch",
                spec.name
            );
            assert_eq!(out_p, out_v, "{}: prover/verifier out mismatch", spec.name);

            // Populate opened regions and check all non-out closing claims.
            let mut oracles = RegionOracles::new();
            for (&b_off, b_cells) in layout.blocks.iter().zip(&masks.blocks) {
                oracles.put(layout.mask_oracle, b_off, b_cells.clone());
            }
            match layout.m0_a {
                B3M0Placement::LayerO2Y2 {
                    y1,
                    home_oracle,
                    home_cell,
                } => {
                    oracles.put(
                        ORACLE_LAYER_CAST_Y,
                        y1 + 768,
                        build_o2_y2_cells(&codes_a, &out_v.m0_a.rho2),
                    );
                    oracles.put(home_oracle, home_cell, masks.homes[0].to_vec());
                }
                B3M0Placement::DirectCol {
                    oracle,
                    offset,
                    home_oracle,
                    home_cell,
                } => {
                    oracles.put(oracle, offset, m0_a);
                    oracles.put(home_oracle, home_cell, masks.homes[0].to_vec());
                }
            }
            oracles.put(layout.tmul_a.oracle, layout.tmul_a.offset, tmul_a);
            oracles.put(
                layout.tmul_a.home_oracle,
                layout.tmul_a.home_cell,
                masks.homes[1].to_vec(),
            );
            match layout.m0_b {
                B3M0Placement::LayerO2Y2 {
                    y1,
                    home_oracle,
                    home_cell,
                } => {
                    oracles.put(
                        ORACLE_LAYER_CAST_Y,
                        y1 + 768,
                        build_o2_y2_cells(&codes_b, &out_v.m0_b.rho2),
                    );
                    oracles.put(home_oracle, home_cell, masks.homes[2].to_vec());
                }
                B3M0Placement::DirectCol {
                    oracle,
                    offset,
                    home_oracle,
                    home_cell,
                } => {
                    oracles.put(oracle, offset, m0_b);
                    oracles.put(home_oracle, home_cell, masks.homes[2].to_vec());
                }
            }
            if let (Some(tb_pl), Some(tb_vec)) = (layout.tmul_b, tmul_b) {
                oracles.put(tb_pl.oracle, tb_pl.offset, tb_vec);
                oracles.put(tb_pl.home_oracle, tb_pl.home_cell, masks.homes[3].to_vec());
            }
            if let (Some(om), Some(oh)) = (mask_home, masks.out_home()) {
                oracles.put(om.rb_home_oracle, om.rb_home_cell, oh.to_vec());
                oracles.put(om.out_home_oracle, om.out_home_cell, oh.to_vec());
            }

            let mut check_list: Vec<LinClaim<E>> = vec![
                out_v.sigma_claim.clone(),
                out_v.m0_a.claim.clone(),
                out_v.tmul_a_claim.clone(),
                out_v.m0_b.claim.clone(),
            ];
            if let Some(tb) = &out_v.tmul_b_claim {
                check_list.push(tb.clone());
            }
            assert!(
                check_rows(&oracles, &check_list).is_some(),
                "{}: closing claims failed check_rows",
                spec.name
            );
            let want_out = raw_val
                + mask_home
                    .map(|om| om.kappa.mul_fast(home_value(&masks.out_home().unwrap())))
                    .unwrap_or_else(E::zero);
            assert_eq!(
                out_v.out_lin_claim.value, want_out,
                "{}: out_lin_claim value mismatch",
                spec.name
            );
        }
    }

    #[test]
    fn roundtrip_dense_all_kinds_and_edge_cases() {
        // Tests all GEMM kinds, k_major, GQA, tile_log edge cases, and tiny
        // fallback raised rounds, checking all 6 closing claims densely.
        let cases: Vec<(B3GemmSpec, bool)> = vec![
            // 1. WgradDeg4 normal masked
            (
                B3GemmSpec {
                    name: "case.wgrad_norm".into(),
                    layer: Some(0),
                    kind: B3GemmKind::WgradDeg4,
                    log_m: 3,
                    log_k: 4,
                    log_n: 3,
                    tile_log: 2,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L2,
                    },
                    op_b: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L23,
                    },
                    out_slot: B3OutSlot::Br14Wgrad {
                        name: "g_down_0".into(),
                        log_size: 6,
                    },
                },
                true,
            ),
            // 2. WgradDeg4 tiny fallback (log_m=1, log_n=1, tile_log=log_k)
            (
                B3GemmSpec {
                    name: "case.wgrad_tiny_tl_eq_lk".into(),
                    layer: Some(0),
                    kind: B3GemmKind::WgradDeg4,
                    log_m: 1,
                    log_k: 3,
                    log_n: 1,
                    tile_log: 3,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L4,
                    },
                    op_b: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L24,
                    },
                    out_slot: B3OutSlot::Br14Wgrad {
                        name: "g_gate_0".into(),
                        log_size: 2,
                    },
                },
                true,
            ),
            // 3. WgradDeg4 tile_log=0 (no Phase 1 u rounds)
            (
                B3GemmSpec {
                    name: "case.wgrad_tl0".into(),
                    layer: Some(0),
                    kind: B3GemmKind::WgradDeg4,
                    log_m: 2,
                    log_k: 3,
                    log_n: 2,
                    tile_log: 0,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L6,
                    },
                    op_b: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L24,
                    },
                    out_slot: B3OutSlot::Br14Wgrad {
                        name: "g_up_0".into(),
                        log_size: 4,
                    },
                },
                false,
            ),
            // 4. DgradDeg3 k_major=true, tile_log=log_k, tiny log_m=1
            (
                B3GemmSpec {
                    name: "case.deg3_kmaj_tiny".into(),
                    layer: Some(0),
                    kind: B3GemmKind::DgradDeg3,
                    log_m: 1,
                    log_k: 3,
                    log_n: 2,
                    tile_log: 3,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L18,
                    },
                    op_b: B3OperandSrc::Mr14Weight {
                        kind: TensorKind::Wk,
                        layer: 0,
                        unemb: false,
                        k_major: true,
                    },
                    out_slot: B3OutSlot::LayerNorm {
                        layer: 0,
                        site: NormSite::N12N14,
                        leg: 1,
                        log_size: 3,
                    },
                },
                true,
            ),
            // 5. DgradDeg3 k_major=false (row-major W[j, k]), tile_log=0
            (
                B3GemmSpec {
                    name: "case.deg3_jmaj_tl0".into(),
                    layer: Some(0),
                    kind: B3GemmKind::DgradDeg3,
                    log_m: 2,
                    log_k: 3,
                    log_n: 2,
                    tile_log: 0,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L1,
                    },
                    op_b: B3OperandSrc::Mr14Weight {
                        kind: TensorKind::Down,
                        layer: 0,
                        unemb: false,
                        k_major: false,
                    },
                    out_slot: B3OutSlot::LayerNorm {
                        layer: 0,
                        site: NormSite::N1,
                        leg: 0,
                        log_size: 4,
                    },
                },
                true,
            ),
            // 6. DgradDeg4 partial GQA (lb=3, lbb=1) with out_block_bits=1
            (
                B3GemmSpec {
                    name: "case.deg4_partial_gqa".into(),
                    layer: Some(0),
                    kind: B3GemmKind::DgradDeg4,
                    log_m: 2,
                    log_k: 3,
                    log_n: 2,
                    tile_log: 2,
                    log_batch: 3,
                    log_b_batch: 1,
                    out_block_bits: 1,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L14,
                    },
                    op_b: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L27,
                    },
                    out_slot: B3OutSlot::LayerNorm {
                        layer: 0,
                        site: NormSite::N9,
                        leg: 0,
                        log_size: 7,
                    },
                },
                true,
            ),
            // 7. DgradDeg3 wq HeadGrouped MR14 weight [2, n, 64], tile_log=6
            (
                B3GemmSpec {
                    name: "case.deg3_wq_head_grouped".into(),
                    layer: Some(0),
                    kind: B3GemmKind::DgradDeg3,
                    log_m: 2,
                    log_k: 7,
                    log_n: 2,
                    tile_log: 6,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L16,
                    },
                    op_b: B3OperandSrc::Mr14Weight {
                        kind: TensorKind::Wq,
                        layer: 0,
                        unemb: false,
                        k_major: false,
                    },
                    out_slot: B3OutSlot::LayerNorm {
                        layer: 0,
                        site: NormSite::N12N14,
                        leg: 0,
                        log_size: 4,
                    },
                },
                true,
            ),
            // 8. WgradDeg4 g_wq HeadGrouped BR14 out [2, n, 64]
            (
                B3GemmSpec {
                    name: "case.wgrad_wq_head_grouped".into(),
                    layer: Some(0),
                    kind: B3GemmKind::WgradDeg4,
                    log_m: 7,
                    log_k: 3,
                    log_n: 2,
                    tile_log: 2,
                    log_batch: 0,
                    log_b_batch: 0,
                    out_block_bits: 0,
                    op_a: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L16,
                    },
                    op_b: B3OperandSrc::LayerCast {
                        layer: 0,
                        site: CastSite::L14,
                    },
                    out_slot: B3OutSlot::Br14Wgrad {
                        name: "g_wq_0".into(),
                        log_size: 9,
                    },
                },
                true,
            ),
        ];
        let orders: Vec<_> = cases
            .iter()
            .map(|(s, _)| (s.mr14_weight_order(), s.br14_wgrad_order()))
            .collect();
        let hg = B3MatrixOrder::HeadGrouped { dh_bits: 6 };
        assert_eq!(orders[6].0, Some(hg), "case 7 weight order");
        assert_eq!(orders[7].1, Some(hg), "case 8 BR14 order");
        assert_eq!(orders[0].1, Some(B3MatrixOrder::Transposed), "case 1 BR14 order");

        for (idx, (spec, masked_out)) in cases.iter().enumerate() {
            let mut rng = SplitMix(0xD300 + idx as u64);
            let plan = spec.plan().unwrap();
            let mask_oracle = ORACLE_LAYER_MAIN;
            let out_offset = 0u64;
            let mut cur = if spec.out_slot.oracle() == mask_oracle {
                1u64 << spec.out_log_size()
            } else {
                0
            };
            let mut alloc = |log_sz: u32| -> u64 {
                let sz = 1u64 << log_sz;
                cur = align_up(cur, sz);
                let off = cur;
                cur += sz;
                off
            };
            let tmul_a_off = alloc(spec.a_tmul_log_size());
            let tmul_b_off = spec.b_tmul_log_size().map(&mut alloc);
            let (blocks, home_offs, _) =
                pack_mask_cells(cur, &plan.degs, spec.kind.n_atoms() + 1).unwrap();

            let layout = B3GemmLayout {
                mask_oracle,
                blocks,
                out_offset,
                m0_a: B3M0Placement::LayerO2Y2 {
                    y1: 0,
                    home_oracle: mask_oracle,
                    home_cell: home_offs[0],
                },
                tmul_a: B3ColPlacement {
                    oracle: mask_oracle,
                    offset: tmul_a_off,
                    home_oracle: mask_oracle,
                    home_cell: home_offs[1],
                },
                m0_b: if spec.kind.has_tmul_b() {
                    B3M0Placement::LayerO2Y2 {
                        y1: O2_SITE_CELLS,
                        home_oracle: mask_oracle,
                        home_cell: home_offs[2],
                    }
                } else {
                    B3M0Placement::DirectCol {
                        oracle: ORACLE_MR14,
                        offset: 0,
                        home_oracle: mask_oracle,
                        home_cell: home_offs[2],
                    }
                },
                tmul_b: tmul_b_off.map(|off| B3ColPlacement {
                    oracle: mask_oracle,
                    offset: off,
                    home_oracle: mask_oracle,
                    home_cell: home_offs[3],
                }),
                weight_scale: if spec.kind.has_tmul_b() {
                    E::one()
                } else {
                    pow2_e(11)
                },
            };

            let codes_a: Vec<u8> = (0..1usize << spec.a_m0_log_size())
                .map(|_| pick_e4m3(&mut rng))
                .collect();
            let m0_a: Vec<B> = codes_a.iter().map(|&c| embed_i128(m0_of(c))).collect();
            let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
                .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
                .collect();
            let (codes_b, m0_b, tmul_b) = if spec.kind.has_tmul_b() {
                let cb: Vec<u8> = (0..1usize << spec.b_m0_log_size())
                    .map(|_| pick_e4m3(&mut rng))
                    .collect();
                let mb: Vec<B> = cb.iter().map(|&c| embed_i128(m0_of(c))).collect();
                let tb: Vec<B> = (0..1usize << spec.b_tmul_log_size().unwrap())
                    .map(|_| B::from(1u64 << (rng.next_u64() % 7)))
                    .collect();
                (cb, mb, Some(tb))
            } else {
                let wf: Vec<B> = (0..1usize << spec.b_m0_log_size())
                    .map(|_| rand_b(&mut rng))
                    .collect();
                (Vec::new(), wf, None)
            };

            let witness = B3GemmWitness {
                m0_a: &m0_a,
                tmul_a: &tmul_a,
                m0_b: &m0_b,
                tmul_b: tmul_b.as_deref(),
            };
            let out_dense = dense_gemm(spec, layout.weight_scale, &witness);
            let out_point: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
            let raw_fast =
                eval_b3_gemm_out_at(spec, layout.weight_scale, &witness, &out_point).unwrap();
            let eq_out = eq_table(&spec.out_slot_point(&out_point));
            let raw_dense = eq_out
                .iter()
                .zip(&out_dense)
                .fold(E::zero(), |a, (&w, &v)| a + w.mul_base(v));
            assert_eq!(
                raw_fast, raw_dense,
                "{}: fast vs dense MLE mismatch",
                spec.name
            );

            let masks =
                B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), *masked_out, || rand_b(&mut rng))
                    .unwrap();
            let (value, mask_home) = if *masked_out {
                let ko = rand_e(&mut rng);
                let out_hc = home_offs[spec.kind.n_atoms()];
                let om = if spec.out_slot.oracle() == mask_oracle {
                    B3OutMask::same_oracle(mask_oracle, out_hc, ko)
                } else {
                    B3OutMask {
                        out_home_oracle: ORACLE_BR14,
                        out_home_cell: 8192,
                        rb_home_oracle: mask_oracle,
                        rb_home_cell: out_hc,
                        kappa: ko,
                    }
                };
                (
                    raw_dense + ko.mul_fast(home_value(&masks.out_home().unwrap())),
                    Some(om),
                )
            } else {
                (raw_dense, None)
            };
            let out_claim = B3OutClaim {
                point: out_point,
                value,
                mask_home,
            };

            let (r_lo, hi) = (0..plan.total_rounds)
                .find_map(|r| {
                    let (d, ne) = (plan.degs[r], block::block_shape(plan.degs[r]).unwrap().0);
                    let n = masks.blocks[r].len();
                    (0..n).find(|&i| i % (1 << ne) > d).map(|i| (r, i))
                })
                .unwrap();
            let mut bad =
                B3GemmMasks::new(masks.blocks.clone(), masks.homes.clone(), masks.out_home());
            bad.blocks[r_lo][hi] = B::from(7u64);
            let e = prove_b3_gemm_unit(spec, &layout, &out_claim, &witness, &bad, &mut chain(1))
                .unwrap_err();
            assert!(e.contains(NAME_MASK_DEG), "{}: {e}", spec.name);

            let mut ch_p = chain(0x90 + idx as u8);
            let (proof, out_p) =
                prove_b3_gemm_unit(spec, &layout, &out_claim, &witness, &masks, &mut ch_p).unwrap();
            let mut ch_v = chain(0x90 + idx as u8);
            let out_v = verify_b3_gemm_unit(spec, &layout, &out_claim, &mut ch_v, &proof).unwrap();
            assert_eq!(ch_p.digest(), ch_v.digest());
            assert_eq!(out_p, out_v);

            let mut oracles = RegionOracles::new();
            oracles.put(spec.out_slot.oracle(), out_offset, out_dense);
            for (&b_off, b_cells) in layout.blocks.iter().zip(&masks.blocks) {
                oracles.put(mask_oracle, b_off, b_cells.clone());
            }
            oracles.put(
                ORACLE_LAYER_CAST_Y,
                768,
                build_o2_y2_cells(&codes_a, &out_v.m0_a.rho2),
            );
            oracles.put(mask_oracle, home_offs[0], masks.homes[0].to_vec());
            oracles.put(mask_oracle, tmul_a_off, tmul_a);
            oracles.put(mask_oracle, home_offs[1], masks.homes[1].to_vec());
            if spec.kind.has_tmul_b() {
                oracles.put(
                    ORACLE_LAYER_CAST_Y,
                    O2_SITE_CELLS + 768,
                    build_o2_y2_cells(&codes_b, &out_v.m0_b.rho2),
                );
                oracles.put(mask_oracle, home_offs[2], masks.homes[2].to_vec());
                oracles.put(mask_oracle, tmul_b_off.unwrap(), tmul_b.unwrap());
                oracles.put(mask_oracle, home_offs[3], masks.homes[3].to_vec());
            } else {
                oracles.put(ORACLE_MR14, 0, m0_b);
                oracles.put(mask_oracle, home_offs[2], masks.homes[2].to_vec());
            }
            if let (Some(om), Some(oh)) = (mask_home, masks.out_home()) {
                oracles.put(om.rb_home_oracle, om.rb_home_cell, oh.to_vec());
                oracles.put(om.out_home_oracle, om.out_home_cell, oh.to_vec());
            }

            check_b3_gemm_closings(&oracles, &out_v).unwrap_or_else(|e| {
                panic!("{}: check_b3_gemm_closings failed: {}", spec.name, e.why)
            });
        }
    }

    #[test]
    fn prover_refuses_inconsistent_out_claim_and_bad_shapes() {
        let spec = &nano_layer_gemm_table(0)[0];
        let plan = spec.plan().unwrap();
        let mut rng = SplitMix(0xE001);
        let (layout, out_hc) = synth_layout(spec, &plan, &mut rng);

        let m0_a: Vec<B> = (0..1usize << spec.a_m0_log_size())
            .map(|_| rand_b(&mut rng))
            .collect();
        let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
            .map(|_| rand_b(&mut rng))
            .collect();
        let m0_b: Vec<B> = (0..1usize << spec.b_m0_log_size())
            .map(|_| rand_b(&mut rng))
            .collect();
        let witness = B3GemmWitness {
            m0_a: &m0_a,
            tmul_a: &tmul_a,
            m0_b: &m0_b,
            tmul_b: None,
        };
        let out_point: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let raw_val = eval_b3_gemm_out_at(spec, layout.weight_scale, &witness, &out_point).unwrap();

        let masks =
            B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), true, || rand_b(&mut rng)).unwrap();
        let ko = rand_e(&mut rng);
        let om = B3OutMask::same_oracle(layout.mask_oracle, out_hc, ko);
        let good_val = raw_val + ko.mul_fast(home_value(&masks.out_home().unwrap()));

        // Positive control: out_claim + 1 refused by prover at round 0.
        let bad_claim = B3OutClaim {
            point: out_point.clone(),
            value: good_val + E::one(),
            mask_home: Some(om),
        };
        let err = prove_b3_gemm_unit(
            spec,
            &layout,
            &bad_claim,
            &witness,
            &masks,
            &mut chain(0x11),
        )
        .unwrap_err();
        assert!(err.contains("disagrees with witness"), "got: {err}");

        // Bad witness length refused before touching transcript.
        let short_w = B3GemmWitness {
            m0_a: &m0_a[..4],
            ..witness
        };
        let good_claim = B3OutClaim {
            point: out_point,
            value: good_val,
            mask_home: Some(om),
        };
        let err = prove_b3_gemm_unit(
            spec,
            &layout,
            &good_claim,
            &short_w,
            &masks,
            &mut chain(0x11),
        )
        .unwrap_err();
        assert!(err.contains("m0_a len"), "got: {err}");
    }

    #[test]
    fn r_sc3_scrub_readback_clean() {
        let (c0, d0) = readback();
        {
            let spec = B3GemmSpec {
                name: "scrub.deg4".into(),
                layer: Some(0),
                kind: B3GemmKind::WgradDeg4,
                log_m: 2,
                log_k: 3,
                log_n: 2,
                tile_log: 2,
                log_batch: 0,
                log_b_batch: 0,
                out_block_bits: 0,
                op_a: B3OperandSrc::LayerCast {
                    layer: 0,
                    site: CastSite::L2,
                },
                op_b: B3OperandSrc::LayerCast {
                    layer: 0,
                    site: CastSite::L23,
                },
                out_slot: B3OutSlot::Br14Wgrad {
                    name: "g_down_0".into(),
                    log_size: 4,
                },
            };
            let plan = spec.plan().unwrap();
            let mut rng = SplitMix(0x5C3B);
            let (blocks, home_offs, _) = pack_mask_cells(1024, &plan.degs, 5).unwrap();
            let layout = B3GemmLayout {
                mask_oracle: ORACLE_LAYER_MAIN,
                blocks,
                out_offset: 0,
                m0_a: B3M0Placement::LayerO2Y2 {
                    y1: 0,
                    home_oracle: ORACLE_LAYER_MAIN,
                    home_cell: home_offs[0],
                },
                tmul_a: B3ColPlacement {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: 64,
                    home_oracle: ORACLE_LAYER_MAIN,
                    home_cell: home_offs[1],
                },
                m0_b: B3M0Placement::LayerO2Y2 {
                    y1: O2_SITE_CELLS,
                    home_oracle: ORACLE_LAYER_MAIN,
                    home_cell: home_offs[2],
                },
                tmul_b: Some(B3ColPlacement {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: 128,
                    home_oracle: ORACLE_LAYER_MAIN,
                    home_cell: home_offs[3],
                }),
                weight_scale: E::one(),
            };
            let m0_a: Vec<B> = (0..1usize << spec.a_m0_log_size())
                .map(|_| rand_b(&mut rng))
                .collect();
            let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
                .map(|_| rand_b(&mut rng))
                .collect();
            let m0_b: Vec<B> = (0..1usize << spec.b_m0_log_size())
                .map(|_| rand_b(&mut rng))
                .collect();
            let tmul_b: Vec<B> = (0..1usize << spec.b_tmul_log_size().unwrap())
                .map(|_| rand_b(&mut rng))
                .collect();
            let w = B3GemmWitness {
                m0_a: &m0_a,
                tmul_a: &tmul_a,
                m0_b: &m0_b,
                tmul_b: Some(&tmul_b),
            };
            let pt: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
            let raw = eval_b3_gemm_out_at(&spec, E::one(), &w, &pt).unwrap();
            let masks = B3GemmMasks::from_fn(&plan, 4, true, || rand_b(&mut rng)).unwrap();
            let ko = rand_e(&mut rng);
            let om = B3OutMask {
                out_home_oracle: ORACLE_BR14,
                out_home_cell: 8192,
                rb_home_oracle: ORACLE_LAYER_MAIN,
                rb_home_cell: home_offs[4],
                kappa: ko,
            };
            let oc = B3OutClaim {
                point: pt,
                value: raw + ko.mul_fast(home_value(&masks.out_home().unwrap())),
                mask_home: Some(om),
            };
            let _ = prove_b3_gemm_unit(&spec, &layout, &oc, &w, &masks, &mut chain(0x33)).unwrap();
        }
        let (c1, d1) = readback();
        if cfg!(debug_assertions) {
            assert!(
                c1 > c0,
                "expected scrubbed secret buffers to trigger readbacks"
            );
        }
        assert_eq!(d1, d0, "expected zero dirty readbacks after R-SC3 scrub");
        let mut probe = vec![B::from(42u64); 16];
        scrub_vec(&mut probe);
        assert!(
            probe.iter().all(|&x| x == B::zero()),
            "scrub_vec must zero all cells"
        );
    }

    /// The operand, mask and home cells that 1 unit's closings read.
    fn unit_oracles(
        layout: &B3GemmLayout,
        masks: &B3GemmMasks,
        a: &CastOperand,
        b: &CastOperand,
        out: &B3GemmOut,
        om: Option<B3OutMask>,
    ) -> RegionOracles {
        let mut o = RegionOracles::new();
        for (&off, cells) in layout.blocks.iter().zip(&masks.blocks) {
            o.put(layout.mask_oracle, off, cells.clone());
        }
        for (pl, op, rho2, h) in [
            (&layout.m0_a, a, &out.m0_a.rho2, 0),
            (&layout.m0_b, b, &out.m0_b.rho2, 2),
        ] {
            match *pl {
                B3M0Placement::LayerO2Y2 {
                    y1,
                    home_oracle,
                    home_cell,
                } => {
                    o.put(
                        ORACLE_LAYER_CAST_Y,
                        y1 + 768,
                        build_o2_y2_cells(&op.codes, rho2),
                    );
                    o.put(home_oracle, home_cell, masks.homes[h].to_vec());
                }
                B3M0Placement::DirectCol {
                    oracle,
                    offset,
                    home_oracle,
                    home_cell,
                } => {
                    o.put(oracle, offset, op.m0.to_vec());
                    o.put(home_oracle, home_cell, masks.homes[h].to_vec());
                }
            }
        }
        let tb = layout.tmul_b.expect("a wgrad has tmul_b");
        for (pl, op, h) in [(&layout.tmul_a, a, 1), (&tb, b, 3)] {
            o.put(pl.oracle, pl.offset, op.tmul.to_vec());
            o.put(pl.home_oracle, pl.home_cell, masks.homes[h].to_vec());
        }
        if let (Some(om), Some(oh)) = (om, masks.out_home()) {
            o.put(om.rb_home_oracle, om.rb_home_cell, oh.to_vec());
        }
        o
    }

    /// The root the Nano BR14 tie section tests absorb.
    const TIE_ROOT: [u8; 32] = [0x14u8; 32];

    struct NanoTieInputs {
        g: B3Wgrads,
        ops: Vec<(CastOperand, CastOperand)>,
        layouts: Vec<B3GemmLayout>,
        masks: Vec<B3GemmMasks>,
        oms: Vec<B3OutMask>,
    }

    /// The honest BR14 tie section on a Llama Nano 8M trace.
    struct NanoTie {
        g: B3Wgrads,
        ops: Vec<(CastOperand, CastOperand)>,
        layouts: Vec<B3GemmLayout>,
        masks: Vec<B3GemmMasks>,
        oms: Vec<B3OutMask>,
        ch_p: Blake3Chain,
        units: Vec<Br14TieUnit>,
        outs_p: Vec<B3GemmOut>,
    }

    fn nano_tie_inputs() -> NanoTieInputs {
        use zkml_reduction::tv::b3_gemm_ver::nano_br14_wgrad_rows;
        use zkml_reduction::tv::bwd_e4m3_ref::{
            run_b3_backward_traced, synth_fwd_witness_for, Dims, RecipeVer, RunOpts, Step,
        };
        let w =
            synth_fwd_witness_for(Dims::NANO, 0xB3_1B00_0001, Step::One, RecipeVer::V2_6).unwrap();
        let (_, tr) = run_b3_backward_traced(&w, RunOpts::default()).unwrap();
        let g = B3Wgrads::from_trace(&tr).unwrap();
        assert_eq!(g.rows, nano_br14_wgrad_rows().unwrap());
        assert_eq!(g.rows.len(), 57);
        let ops: Vec<(CastOperand, CastOperand)> = g
            .rows
            .iter()
            .map(|r| wgrad_operands(&tr, &r.spec).unwrap())
            .collect();
        let slots = nano_br14_wgrad_mask_slots().unwrap();
        let mut rng = SplitMix(0xB314_0057);
        let (mut layouts, mut masks, mut oms) = (Vec::new(), Vec::new(), Vec::new());
        for (r, slot) in g.rows.iter().zip(slots) {
            let plan = r.spec.plan().unwrap();
            let (mut lay, _) = synth_layout(&r.spec, &plan, &mut rng);
            lay.mask_oracle = ORACLE_BR14;
            lay.blocks = slot.blocks;
            masks.push(
                B3GemmMasks::from_fn(&plan, r.spec.kind.n_atoms(), true, || rand_b(&mut rng))
                    .unwrap(),
            );
            oms.push(B3OutMask::same_oracle(ORACLE_BR14, slot.out_home, rand_e(&mut rng)));
            layouts.push(lay);
        }
        NanoTieInputs { g, ops, layouts, masks, oms }
    }

    /// The 57 wgrad GEMMs of a Nano trace proved on the trace casts.
    fn nano_tie_section() -> NanoTie {
        let NanoTieInputs { g, ops, layouts, masks, oms } = nano_tie_inputs();
        let mut ch_p = chain(0x57);
        let (units, outs_p) = {
            let wit: Vec<B3GemmWitness<'_>> = ops
                .iter()
                .map(|(a, b)| B3GemmWitness {
                    m0_a: &a.m0,
                    tmul_a: &a.tmul,
                    m0_b: &b.m0,
                    tmul_b: Some(&b.tmul),
                })
                .collect();
            prove_br14_wgrad_section(&mut ch_p, &TIE_ROOT, &layouts, &wit, &masks, &oms).unwrap()
        };
        NanoTie {
            g,
            ops,
            layouts,
            masks,
            oms,
            ch_p,
            units,
            outs_p,
        }
    }

    #[test]
    fn br14_wgrad_end_claims_read_the_packed_mask_region() {
        use zkml_reduction::tv::b3_gemm_ver::{
            br14_wgrad_end_from_outputs, verify_nano_br14_wgrad_subset,
        };
        use zkml_reduction::tv::b3_wgrad_schedule::nano_wgrad_chain;

        let tie = nano_tie_inputs();
        let mut subsets = Vec::new();
        for layer in std::iter::once(None).chain((0..8).map(Some)) {
            let scope = nano_wgrad_scope_rows(layer).unwrap();
            let wit: Vec<_> = tie.ops[scope.clone()].iter().map(|(a, b)| {
                B3GemmWitness { m0_a: &a.m0, tmul_a: &a.tmul, m0_b: &b.m0, tmul_b: Some(&b.tmul) }
            }).collect();
            let roots = [[0x11; 32], [0x22; 32], [0x33; 32]];
            let roots = &roots[..if layer.is_some() { 3 } else { 2 }];
            let mut prover = nano_wgrad_chain(&TIE_ROOT, layer, roots);
            let mut verifier = prover.clone();
            let (units, outs) = prove_nano_br14_wgrad_subset(
                &mut prover, &TIE_ROOT, layer, &tie.layouts[scope.clone()], &wit,
                &tie.masks[scope.clone()], &tie.oms[scope.clone()],
            ).unwrap();
            let subset = verify_nano_br14_wgrad_subset(&mut verifier, &TIE_ROOT, layer, &units).unwrap();
            assert_eq!(prover.digest(), verifier.digest());
            assert!(subset.indexed_outputs().eq(scope.zip(&outs)));
            subsets.push(subset);
        }
        let (_, outs) = br14_wgrad_end_from_outputs(&TIE_ROOT, subsets).unwrap();
        let mut br14 = RegionOracles::new();
        let packed = pack_br14_wgrad_masks(&tie.masks).unwrap();
        br14.put(ORACLE_BR14, BR14_WGRAD_MASK_BASE, packed.to_vec());
        for (i, row) in tie.g.rows.iter().enumerate() {
            br14.put(ORACLE_BR14, row.offset, tie.g.cells(i).to_vec());
        }
        for (row, out) in tie.g.rows.iter().zip(outs) {
            assert!(
                check_rows(&br14, &[out.out_lin_claim, out.sigma_claim]).is_some(),
                "{}: BR14 proof-end claims",
                row.slot
            );
        }
    }

    /// F-grad-swap at section level on a Llama Nano 8M trace: the 57 wgrad
    /// GEMMs on the trace casts tie to the BR14 image of `GradLegs::n`; 2
    /// swapped cells of `g_down_0` are refused at the tie; skip-tie accepts.
    #[test]
    fn br14_tie_section_refuses_a_grad_swap_on_a_nano_trace() {
        use zkml_reduction::tv::b3_gemm_ver::{
            verify_br14_wgrad_section, verify_br14_wgrad_section_skip_tie, CellRegions,
            NAME_BR14_TIE,
        };
        let NanoTie {
            g,
            ops,
            layouts,
            masks,
            oms,
            ch_p,
            units,
            outs_p,
        } = nano_tie_section();
        let root = TIE_ROOT;

        let mut br14 = CellRegions::default();
        for (i, r) in g.rows.iter().enumerate() {
            br14.0.push((ORACLE_BR14, r.offset, g.cells(i).to_vec()));
            let h = masks[i].out_home().unwrap();
            br14.0.push((ORACLE_BR14, oms[i].out_home_cell, h.to_vec()));
        }
        let mut ch_v = chain(0x57);
        let outs = verify_br14_wgrad_section(&mut ch_v, &root, &g.rows, &units, &br14)
            .unwrap_or_else(|e| panic!("honest: {}", e.why));
        assert_eq!(ch_p.digest(), ch_v.digest());
        assert_eq!(outs, outs_p);
        let mut closed = 0usize;
        for (i, out) in outs.iter().enumerate() {
            let (a, b) = &ops[i];
            let o = unit_oracles(&layouts[i], &masks[i], a, b, out, Some(oms[i]));
            let list = vec![
                out.sigma_claim.clone(),
                out.m0_a.claim.clone(),
                out.tmul_a_claim.clone(),
                out.m0_b.claim.clone(),
                out.tmul_b_claim.clone().unwrap(),
            ];
            assert!(
                check_rows(&o, &list).is_some(),
                "{}: operand closings",
                g.rows[i].slot
            );
            closed += 1;
        }
        assert_eq!(closed, 57);

        let i0 = g.rows.iter().position(|r| r.slot == "g_down_0").unwrap();
        let c0 = g.cells(i0);
        let j = (1..c0.len())
            .find(|&j| c0[j] != c0[0])
            .expect("2 distinct cells in g_down_0");
        let mut forged = CellRegions(br14.0.clone());
        let cells = &mut forged
            .0
            .iter_mut()
            .find(|x| x.1 == g.rows[i0].offset)
            .unwrap()
            .2;
        cells.swap(0, j);
        let e = verify_br14_wgrad_section(&mut chain(0x57), &root, &g.rows, &units, &forged)
            .expect_err("a swapped BR14 cell");
        assert!(
            e.why.contains(NAME_BR14_TIE) && e.why.contains("g_down_0: out_lin_claim"),
            "{}",
            e.why
        );
        assert!(
            verify_br14_wgrad_section_skip_tie(&mut chain(0x57), &root, &g.rows, &units, &forged)
                .is_ok(),
            "the skip-tie mutant accepts"
        );
        let mut short = units.clone();
        short.pop();
        assert!(
            verify_br14_wgrad_section(&mut chain(0x57), &root, &g.rows, &short, &br14).is_err(),
            "56 units are refused"
        );
        println!(
            "BR14 tie: 57 units tied, 57 closings, swap at g_down_0 refused, skip-tie accepts"
        );
    }

    /// The device BR14 write of a device wgrad set equals the host write of
    /// the same words; a word `2^62` and a public buffer are refused.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn br14_device_write_equals_the_host_write() {
        use crate::gpu1to1::k2::{Class, DevBuf};
        use crate::tv::scale_a17_gpu::A17DevBuf;
        let mut rng = SplitMix(0xB314_DE71);
        let host = B3Wgrads::from_fn(|r| {
            Ok(SecretVec::new(
                (0..1usize << r.log_size)
                    .map(|_| (rng.next_u64() >> 23) as i64 - (1 << 40))
                    .collect(),
            ))
        })
        .unwrap();
        let up = |v: &[i64], c: Class| DevBuf::upload(v, c).map_err(|e| format!("{e:?}"));
        let mut i = 0usize;
        let dev = B3Wgrads::from_device(|_| {
            i += 1;
            up(host.n(i - 1), Class::Secret)
        })
        .unwrap();
        assert!(dev.on_device() && !host.on_device());
        let cells = 1usize << zkml_reduction::tv::b3_gemm_ver::BR14_LOG_N;
        let mut bh = A17DevBuf::<u64>::alloc(cells, true).unwrap();
        let mut bd = A17DevBuf::<u64>::alloc(cells, true).unwrap();
        bh.memset_prefix(cells, 0).unwrap();
        bd.memset_prefix(cells, 0).unwrap();
        let nh = write_br14_wgrads(&mut bh, &host).unwrap();
        let nd = write_br14_wgrads(&mut bd, &dev).unwrap();
        assert!(nd > 0 && nh == nd, "cells written: host {nh}, device {nd}");
        let (mut vh, mut vd) = (vec![0u64; cells], vec![0u64; cells]);
        bh.download_secret_for_gate_test(&mut vh).unwrap();
        bd.download_secret_for_gate_test(&mut vd).unwrap();
        let diffs = vh.iter().zip(&vd).filter(|(a, b)| a != b).count();
        assert_eq!(diffs, 0, "device BR14 differs from the host BR14");
        let lazy = (0..dev.rows.len()).filter(|&r| dev.n(r) != host.n(r)).count();
        assert_eq!(lazy, 0, "the lazy host view differs");

        let mut j = 0usize;
        let forged = B3Wgrads::from_device(|_| {
            let mut v = host.n(j).to_vec();
            if j == 3 {
                v[5] = 1 << 62;
            }
            j += 1;
            up(&v, Class::Secret)
        })
        .unwrap();
        let e = write_br14_wgrads(&mut bd, &forged).unwrap_err();
        assert!(e.contains("BR14 conversion refused 1 words"), "{e}");
        let mut k = 0usize;
        let e = B3Wgrads::from_device(|_| {
            k += 1;
            up(host.n(k - 1), Class::Work)
        })
        .err()
        .expect("a public wgrad buffer was taken");
        assert!(e.contains("class Work"), "{e}");
        println!(
            "BR14 device write: {} rows, {nd} cells, diffs={diffs}, refusals 2/2 (2^62 word, public buffer)",
            dev.rows.len()
        );
    }

    /// Cross-boundary parity on a Nano trace: the device BR14 write of the 57
    /// wgrads equals `br14_wgrad_cells_for_spec` cell for cell, and the 342
    /// C2' claims of the tie section hold on those device cells; 2 swapped
    /// `g_down_0` cells fail `out_lin_claim`; the skip-out mutant accepts.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn br14_device_write_matches_spec_cells_and_c2p_on_a_nano_trace() {
        use crate::gpu1to1::k2::{Class, DevBuf};
        use crate::tv::scale_a17_gpu::A17DevBuf;
        use zkml_reduction::tv::b3_gemm_ver::{
            verify_br14_wgrad_section_c2p, verify_br14_wgrad_section_c2p_skip_out_claims,
        };
        let t = nano_tie_section();
        let g = &t.g;
        let mut k = 0usize;
        let dev = B3Wgrads::from_device(|_| {
            k += 1;
            DevBuf::upload(g.n(k - 1), Class::Secret).map_err(|e| format!("{e:?}"))
        })
        .unwrap();
        let cells = 1usize << zkml_reduction::tv::b3_gemm_ver::BR14_LOG_N;
        let mut bd = A17DevBuf::<u64>::alloc(cells, true).unwrap();
        bd.memset_prefix(cells, 0).unwrap();
        let nd = write_br14_wgrads(&mut bd, &dev).unwrap();
        let mut vd = vec![0u64; cells];
        bd.download_secret_for_gate_test(&mut vd).unwrap();
        let (mut n_cells, mut diffs, mut moved, mut n_hg, mut n_tr) = (0usize, 0, 0, 0, 0);
        for (i, r) in g.rows.iter().enumerate() {
            let want = br14_wgrad_cells_for_spec(&r.spec, g.n(i)).unwrap();
            let got = &vd[r.offset as usize..r.offset as usize + want.len()];
            diffs += want.iter().zip(got).filter(|(w, d)| canon(**w) != **d).count();
            moved += g
                .n(i)
                .iter()
                .zip(got)
                .filter(|(x, d)| canon(embed_i128(i128::from(**x))) != **d)
                .count();
            n_cells += want.len();
            match r.spec.br14_wgrad_order() {
                Some(B3MatrixOrder::HeadGrouped { dh_bits: 6 }) => n_hg += 1,
                Some(B3MatrixOrder::Transposed) => n_tr += 1,
                o => panic!("{}: BR14 order {o:?}", r.slot),
            }
        }
        assert_eq!((n_cells, nd), (8_650_752, 8_650_752), "cells written");
        assert_eq!((n_hg, n_tr), (8, 49), "HeadGrouped and Transposed rows");
        assert_eq!(diffs, 0, "device BR14 off br14_wgrad_cells_for_spec");
        assert!(moved > 0, "control: the device BR14 is not the [out, in] image");

        let mut ch_v = chain(0x57);
        let (outs, claims) = verify_br14_wgrad_section_c2p(&mut ch_v, &TIE_ROOT, &g.rows, &t.units)
            .unwrap_or_else(|e| panic!("honest C2' section: {}", e.why));
        assert_eq!(ch_v.digest(), t.ch_p.digest());
        assert_eq!(outs, t.outs_p);
        assert_eq!(claims.len(), 342);
        let unit_src = |i: usize, br: &[u64]| {
            let r = &g.rows[i];
            let (a, b) = &t.ops[i];
            let mut o = unit_oracles(&t.layouts[i], &t.masks[i], a, b, &outs[i], Some(t.oms[i]));
            let at = r.offset as usize;
            let slot = &br[at..at + (1usize << r.log_size)];
            o.put(ORACLE_BR14, r.offset, slot.iter().map(|&x| B::from(x)).collect());
            let h = t.masks[i].out_home().unwrap();
            o.put(ORACLE_BR14, t.oms[i].out_home_cell, h.to_vec());
            o
        };
        let mut held = 0usize;
        for i in 0..g.rows.len() {
            let list = &claims[i * 6..i * 6 + 6];
            assert!(
                check_rows(&unit_src(i, &vd), list).is_some(),
                "{}: C2' claims on the device BR14",
                g.rows[i].slot
            );
            held += list.len();
        }
        assert_eq!(held, 342);

        let i0 = g.rows.iter().position(|r| r.slot == "g_down_0").unwrap();
        let at0 = g.rows[i0].offset as usize;
        let j = (1..1usize << g.rows[i0].log_size)
            .find(|&j| vd[at0 + j] != vd[at0])
            .expect("2 distinct cells in g_down_0");
        vd.swap(at0, at0 + j);
        let forged = unit_src(i0, &vd);
        assert!(
            check_rows(&forged, &claims[i0 * 6..i0 * 6 + 1]).is_none(),
            "F-grad-swap: out_lin_claim accepts 2 swapped BR14 cells"
        );
        assert!(check_rows(&forged, &claims[i0 * 6 + 1..i0 * 6 + 6]).is_some());
        let (_, skip) = verify_br14_wgrad_section_c2p_skip_out_claims(
            &mut chain(0x57),
            &TIE_ROOT,
            &g.rows,
            &t.units,
        )
        .unwrap();
        assert_eq!(skip.len(), 285);
        assert!(
            check_rows(&forged, &skip[i0 * 5..i0 * 5 + 5]).is_some(),
            "the skip-out mutant accepts the swap"
        );
        println!(
            "BR14 device parity: 57 rows ({n_hg} HeadGrouped, {n_tr} Transposed), {n_cells} cells, \
             diffs={diffs}, moved={moved}; C2' claims {held}/342 held; F-grad-swap at g_down_0 \
             refused; skip-out mutant accepts ({} claims)",
            skip.len()
        );
    }

    /// The GPU `MR14` restriction equals the host one in all 3 weight orders,
    /// and a `wq` dgrad proved with the device weight equals the host proof.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn restrict_weight_gpu_matches_cpu_in_all_3_orders() {
        use crate::gpu1to1::k2::{Class, DevBuf};
        let tab = nano_layer_gemm_table(0);
        let pick = |n: &str| tab.iter().find(|s| s.name == n).unwrap().clone();
        let mut kmaj = pick("l0.gn1_k");
        if let B3OperandSrc::Mr14Weight { k_major, .. } = &mut kmaj.op_b {
            *k_major = true;
        }
        let hg = B3MatrixOrder::HeadGrouped { dh_bits: 6 };
        let cases = [
            (pick("l0.gn1_q"), hg),
            (pick("l0.gh"), B3MatrixOrder::Transposed),
            (kmaj, B3MatrixOrder::RowMajor),
        ];
        let mut rng = SplitMix(0xB3_6E57);
        for (spec, order) in &cases {
            assert_eq!(weight_order(spec), *order, "{}", spec.name);
            let (lk, ln) = (spec.log_k as usize, spec.log_n as usize);
            let w: Vec<B> = (0..1usize << (lk + ln)).map(|_| rand_b(&mut rng)).collect();
            let r_j: Vec<E> = (0..ln).map(|_| rand_e(&mut rng)).collect();
            let eq_j = eq_table(&r_j);
            let cpu = restrict_weight_cpu(&w, &eq_j, lk, ln, *order);
            let view = DevBuf::upload(&w, Class::Secret).unwrap().view();
            let gpu = restrict_weight_gpu(&view, &r_j, lk, ln, *order).unwrap();
            assert_eq!(cpu.as_slice(), gpu.as_slice(), "{}: GPU restrict", spec.name);
            if *order == hg {
                let tr = restrict_weight_cpu(&w, &eq_j, lk, ln, B3MatrixOrder::Transposed);
                assert_ne!(tr.as_slice(), cpu.as_slice(), "control: wq order matters");
            }
        }

        let spec = &cases[0].0;
        let plan = spec.plan().unwrap();
        let (layout, out_hc) = synth_layout(spec, &plan, &mut rng);
        let m0_a: Vec<B> = (0..1usize << spec.a_m0_log_size()).map(|_| rand_b(&mut rng)).collect();
        let tmul_a: Vec<B> = (0..1usize << spec.a_tmul_log_size())
            .map(|_| rand_b(&mut rng))
            .collect();
        let m0_b: Vec<B> = (0..1usize << spec.b_m0_log_size()).map(|_| rand_b(&mut rng)).collect();
        let wit = B3GemmWitness {
            m0_a: &m0_a,
            tmul_a: &tmul_a,
            m0_b: &m0_b,
            tmul_b: None,
        };
        let point: Vec<E> = (0..spec.out_log_size()).map(|_| rand_e(&mut rng)).collect();
        let raw = eval_b3_gemm_out_at(spec, layout.weight_scale, &wit, &point).unwrap();
        let masks =
            B3GemmMasks::from_fn(&plan, spec.kind.n_atoms(), true, || rand_b(&mut rng)).unwrap();
        let ko = rand_e(&mut rng);
        let claim = B3OutClaim {
            point,
            value: raw + ko.mul_fast(home_value(&masks.out_home().unwrap())),
            mask_home: Some(B3OutMask::same_oracle(layout.mask_oracle, out_hc, ko)),
        };
        let view = DevBuf::upload(&m0_b, Class::Secret).unwrap().view();
        let (p_dev, o_dev) = prove_b3_gemm_unit_dev(
            spec,
            &layout,
            &claim,
            &wit,
            Some(&view),
            &masks,
            &mut chain(0x6E),
        )
        .unwrap();
        let (p_cpu, o_cpu) =
            prove_b3_gemm_unit(spec, &layout, &claim, &wit, &masks, &mut chain(0x6E)).unwrap();
        assert!(p_dev == p_cpu && o_dev == o_cpu, "device-weight proof differs");
        let o_v = verify_b3_gemm_unit(spec, &layout, &claim, &mut chain(0x6E), &p_dev)
            .unwrap_or_else(|e| panic!("{}: {}", spec.name, e.why));
        assert_eq!(o_v, o_dev);
        println!("MR14 restrict: GPU = CPU in 3/3 orders; l0.gn1_q device-weight proof verifies");
    }
}
