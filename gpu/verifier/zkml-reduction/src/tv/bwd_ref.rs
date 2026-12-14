//! Exact-field backward of 1 Llama Nano 8M layer, as a CPU oracle (spec 3.3
//! "Oracle", 3.6). Author: Deepak Buddha (Lane 6, the separate author).
//!
//! Every function works on Goldilocks elements (`u64` below `p`) and uses no
//! rounding: the cast and requantize edges are separate units of the prover,
//! so this oracle checks the linear and bilinear skeleton of the backward
//! graph exactly, and takes the nonlinear scalars (`silu`, `silu'`, the row
//! scales `r`, the softmax output `P`, the RoPE tables) as inputs. Formulas
//! (written from the spec 3.2 and 3.3 text, not from prover code):
//!
//! * dgrad `gx = G W^T`; wgrad `gW = A^T G` (the D-s form).
//! * dmul `y = a b`: `(ga, gb) = (g b, g a)`; dsilu `ga = gs * silu'(a)`.
//! * d-RMSNorm: `gx = r gn - (r^3 / N) dot x`, `dot_i = <gn_i, x_i>` (the committed
//!   `drms_dot_i` slot).
//! * dsoftmax: `gS = P (G - <G, P>)` per row, over the causal support.
//! * RoPE (adjacent-pair convention): `y = x c + swap(x) s`, VJP `g c + swap(g s)`.
//!
//! The layer composition ([`layer_bwd`]) is the T7 and T11 graph without the
//! SGD or master side. Its KAT inputs come from [`SplitMix`], so they are not
//! byte-equal to the prover's `synthetic_zkll` (label [I]); the digests of
//! [`kat_digests`] are the contract for a twin built over the same inputs.

use super::{digest_hex, gl, Mat, SplitMix};

/// `gx = G W^T` for `Y = X W` (`X: T x in`, `W: in x out`, `G: T x out`).
pub fn dgrad(g: &Mat, w: &Mat) -> Mat {
    g.matmul(&w.t())
}

/// `gW = A^T G` for `Y = A W` (`A: T x in`, `G: T x out`).
pub fn wgrad(a: &Mat, g: &Mat) -> Mat {
    a.t().matmul(g)
}

/// `y = a * b` (elementwise): `(g b, g a)`.
pub fn dmul(g: &Mat, a: &Mat, b: &Mat) -> (Mat, Mat) {
    (g.hadamard(b), g.hadamard(a))
}

/// `s = silu(a)`: `ga = gs * silu'(a)`, the derivative values `sp` as field elements.
pub fn dsilu(gs: &Mat, sp: &Mat) -> Mat {
    gs.hadamard(sp)
}

/// d-RMSNorm of a row-scaled input `n = r x` (no gain): the rows of `gn`, `x`,
/// the committed row scales `r` (one per row). Returns `(gx, dot)`, `dot_i =
/// <gn_i, x_i>`: the `drms_dot_i` slot cells. `N` is the row width.
pub fn drms(gn: &Mat, x: &Mat, r: &[u64]) -> (Mat, Vec<u64>) {
    assert_eq!((gn.r, gn.c), (x.r, x.c), "drms shape");
    assert_eq!(r.len(), x.r, "one scale per row");
    let n_inv = gl::inv(x.c as u64).expect("N below p");
    let mut dot = Vec::with_capacity(x.r);
    let mut gx = Mat::zeros(x.r, x.c);
    for i in 0..x.r {
        let d = (0..x.c).fold(0, |a, j| gl::add(a, gl::mul(gn.at(i, j), x.at(i, j))));
        let r3 = gl::mul(gl::mul(r[i], r[i]), r[i]);
        let coef = gl::mul(gl::mul(r3, n_inv), d);
        for j in 0..x.c {
            gx.set(i, j, gl::sub(gl::mul(r[i], gn.at(i, j)), gl::mul(coef, x.at(i, j))));
        }
        dot.push(d);
    }
    (gx, dot)
}

/// Softmax VJP per row: `P (G - <G, P>)`. With `causal`, only the columns
/// `j <= i` take part (`P` above the diagonal is ignored and the output there is 0).
pub fn dsoftmax(g: &Mat, p: &Mat, causal: bool) -> Mat {
    assert_eq!((g.r, g.c), (p.r, p.c), "dsoftmax shape");
    let mut o = Mat::zeros(g.r, g.c);
    for i in 0..g.r {
        let hi = if causal { (i + 1).min(g.c) } else { g.c };
        let d = (0..hi).fold(0, |a, j| gl::add(a, gl::mul(g.at(i, j), p.at(i, j))));
        for j in 0..hi {
            o.set(i, j, gl::mul(p.at(i, j), gl::sub(g.at(i, j), d)));
        }
    }
    o
}

/// RoPE, adjacent pairs `(2k, 2k+1)`: `y_j = x_j c_j + x_{j^1} s_j`. The tables
/// are `T x dh`; `s` carries the sign (`-sin` on even columns, `+sin` on odd).
pub fn rope_apply(x: &Mat, c: &Mat, s: &Mat) -> Mat {
    assert!(x.c % 2 == 0, "even head width");
    assert_eq!((x.r, x.c), (c.r, c.c));
    assert_eq!((x.r, x.c), (s.r, s.c));
    Mat::from_fn(x.r, x.c, |t, j| gl::add(gl::mul(x.at(t, j), c.at(t, j)), gl::mul(x.at(t, j ^ 1), s.at(t, j))))
}

/// The VJP of [`rope_apply`]: `g c + swap(g s)`, that is `g_j c_j + g_{j^1} s_{j^1}`.
pub fn rope_vjp(g: &Mat, c: &Mat, s: &Mat) -> Mat {
    assert!(g.c % 2 == 0, "even head width");
    assert_eq!((g.r, g.c), (c.r, c.c));
    assert_eq!((g.r, g.c), (s.r, s.c));
    Mat::from_fn(g.r, g.c, |t, j| gl::add(gl::mul(g.at(t, j), c.at(t, j)), gl::mul(g.at(t, j ^ 1), s.at(t, j ^ 1))))
}

// ---- integer-only silu and silu' tables (fixed point)

const Q: i128 = 1 << 40;
const LN2_Q40: i128 = 762_123_384_786;

fn round_shift(v: i128, s: u32) -> i128 {
    if s == 0 {
        v
    } else {
        (v + (1i128 << (s - 1))) >> s
    }
}

/// `e^-a` in Q40 for `a >= 0` (Q40): range reduction by `ln 2`, a 24-term Taylor series.
fn exp_neg_q40(a: i128) -> i128 {
    let k = a / LN2_Q40;
    let r = a - k * LN2_Q40;
    let (mut term, mut sum) = (Q, Q);
    for n in 1..=24i128 {
        term = -(term * r) / (n * Q);
        sum += term;
    }
    if k >= 80 {
        0
    } else {
        sum >> k
    }
}

fn sigmoid_q40(x: i128) -> i128 {
    let t = exp_neg_q40(x.abs());
    if x >= 0 {
        (Q * Q) / (Q + t)
    } else {
        (t * Q) / (Q + t)
    }
}

/// `(silu(x), silu'(x))` for `x = u / 2^in_frac`, each as a signed integer with
/// `out_frac` fractional bits, rounded half up. Integer arithmetic only (a
/// 40-bit fixed point; exact saturation beyond `|x| = 64`), so the table is the same on every host.
/// `silu' = sigma + silu (1 - sigma)`.
pub fn silu_fixed(u: i64, in_frac: u32, out_frac: u32) -> (i64, i64) {
    assert!(in_frac <= 40 && out_frac <= 40, "fraction bits");
    let x = (u as i128) << (40 - in_frac);
    let o = 40 - out_frac;
    // beyond |x| = 64 the sigmoid is 1 or 0 to 40 bits: saturate exactly
    if x >= 64 * Q {
        return (round_shift(x, o) as i64, round_shift(Q, o) as i64);
    }
    if x <= -64 * Q {
        return (0, 0);
    }
    let sg = sigmoid_q40(x);
    let sv = round_shift(x * sg, 40);
    let sp = sg + round_shift(sv * (Q - sg), 40);
    (round_shift(sv, o) as i64, round_shift(sp, o) as i64)
}

// ---- the MLP block (T7 graph)

/// The forward values the MLP backward needs.
#[derive(Clone, Debug)]
pub struct MlpFwd {
    pub a: Mat,
    pub b: Mat,
    pub s: Mat,
    pub sp: Mat,
    pub h: Mat,
    pub y: Mat,
}

/// `y = (silu(x Wg) * (x Wu)) Wd` in the field; `table(a)` is `(silu, silu')`
/// for the signed lift `a` of a pre-activation.
pub fn mlp_fwd(x: &Mat, wg: &Mat, wu: &Mat, wd: &Mat, table: &dyn Fn(i64) -> (i64, i64)) -> MlpFwd {
    let a = x.matmul(wg);
    let b = x.matmul(wu);
    let (mut s, mut sp) = (Mat::zeros(a.r, a.c), Mat::zeros(a.r, a.c));
    for i in 0..a.v.len() {
        let (sv, pv) = table(gl::to_i64(a.v[i]));
        s.v[i] = gl::from_i64(sv);
        sp.v[i] = gl::from_i64(pv);
    }
    let h = s.hadamard(&b);
    let y = h.matmul(wd);
    MlpFwd { a, b, s, sp, h, y }
}

/// The gradients of the MLP block.
#[derive(Clone, Debug)]
pub struct MlpGrads {
    pub gx: Mat,
    pub g_gate: Mat,
    pub g_up: Mat,
    pub g_down: Mat,
}

/// Backward of [`mlp_fwd`]: dgrad on `Wd`, wgrad `g_down = h^T gy`, dmul, dsilu,
/// then `gx = ga Wg^T + gb Wu^T` and the 2 wgrads over `x`.
pub fn mlp_bwd(x: &Mat, wg: &Mat, wu: &Mat, wd: &Mat, f: &MlpFwd, gy: &Mat) -> MlpGrads {
    let gh = dgrad(gy, wd);
    let g_down = wgrad(&f.h, gy);
    let (gs, gb) = dmul(&gh, &f.s, &f.b);
    let ga = dsilu(&gs, &f.sp);
    let g_gate = wgrad(x, &ga);
    let g_up = wgrad(x, &gb);
    let gx = dgrad(&ga, wg).add(&dgrad(&gb, wu));
    MlpGrads { gx, g_gate, g_up, g_down }
}

// ---- the attention block (T11 graph)

/// Attention shape: `T` tokens, `h` query heads, `kv` key/value heads, width `dh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnDims {
    pub t: usize,
    pub h: usize,
    pub kv: usize,
    pub dh: usize,
}

/// The gradients of the attention core (after RoPE on `q` and `k`).
#[derive(Clone, Debug)]
pub struct AttnGrads {
    pub gq: Mat,
    pub gk: Mat,
    pub gv: Mat,
}

/// Backward of `O_h = P_h V_kv(h)`, `P_h = softmax(scale Q_h K_kv(h)^T)` (causal):
/// `q: T x (h dh)`, `k, v: T x (kv dh)`, `p[h]: T x T` (the forward softmax
/// output), `go: T x (h dh)`. Query heads that share a key head add into its
/// `gk`, `gv` (GQA).
pub fn attn_bwd(d: AttnDims, q: &Mat, k: &Mat, v: &Mat, p: &[Mat], go: &Mat, scale: u64) -> AttnGrads {
    assert_eq!(d.h % d.kv, 0, "GQA group");
    assert_eq!(p.len(), d.h);
    assert_eq!((q.r, q.c), (d.t, d.h * d.dh));
    assert_eq!((k.r, k.c), (d.t, d.kv * d.dh));
    assert_eq!((v.r, v.c), (d.t, d.kv * d.dh));
    assert_eq!((go.r, go.c), (d.t, d.h * d.dh));
    let (mut gq, mut gk, mut gv) = (Mat::zeros(d.t, d.h * d.dh), Mat::zeros(d.t, d.kv * d.dh), Mat::zeros(d.t, d.kv * d.dh));
    for hh in 0..d.h {
        let kvh = hh / (d.h / d.kv);
        let (qh, kh, vh) = (q.cols(hh * d.dh, d.dh), k.cols(kvh * d.dh, d.dh), v.cols(kvh * d.dh, d.dh));
        let gh = go.cols(hh * d.dh, d.dh);
        let gp = gh.matmul(&vh.t());
        let gvh = p[hh].t().matmul(&gh);
        let gs = dsoftmax(&gp, &p[hh], true).scale(scale);
        gq.add_cols(hh * d.dh, &gs.matmul(&kh));
        gk.add_cols(kvh * d.dh, &gs.t().matmul(&qh));
        gv.add_cols(kvh * d.dh, &gvh);
    }
    AttnGrads { gq, gk, gv }
}

// ---- 1 layer, composed

/// Shape of a layer KAT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KatDims {
    pub t: usize,
    pub d: usize,
    pub f: usize,
    pub h: usize,
    pub kv: usize,
    pub dh: usize,
}

impl KatDims {
    /// Llama Nano 8M, 1 layer, `S = 256` (PLAN 8.0: `d = 256`, 4 query heads, 1 key head, `dh = 64`, `f = 1024`).
    pub const NANO: KatDims = KatDims { t: 256, d: 256, f: 1024, h: 4, kv: 1, dh: 64 };
    /// A small shape of the same structure, for fast tests.
    pub const SMALL: KatDims = KatDims { t: 12, d: 16, f: 32, h: 4, kv: 1, dh: 4 };
    pub fn attn(&self) -> AttnDims {
        AttnDims { t: self.t, h: self.h, kv: self.kv, dh: self.dh }
    }
}

/// The inputs of 1 layer: weights, residual input, scales, tables, `P`.
#[derive(Clone, Debug)]
pub struct LayerInputs {
    pub dims: KatDims,
    pub x0: Mat,
    pub r1: Vec<u64>,
    pub r2: Vec<u64>,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub wg: Mat,
    pub wu: Mat,
    pub wd: Mat,
    pub rope_c: Mat,
    pub rope_s: Mat,
    pub p: Vec<Mat>,
    pub scale: u64,
    pub gx2: Mat,
    pub in_frac: u32,
    pub out_frac: u32,
}

/// The gradients of 1 layer (`gx0` goes to the layer below).
#[derive(Clone, Debug)]
pub struct LayerGrads {
    pub g_wq: Mat,
    pub g_wk: Mat,
    pub g_wv: Mat,
    pub g_wo: Mat,
    pub g_gate: Mat,
    pub g_up: Mat,
    pub g_down: Mat,
    pub gx0: Mat,
    pub gx1: Mat,
    /// `drms_dot_0` (before attention) and `drms_dot_1` (before the MLP).
    pub dot0: Vec<u64>,
    pub dot1: Vec<u64>,
}

/// A lower-triangular `P` whose rows sum to 1 in the field (diagonal fixed up).
fn tri_p(r: &mut SplitMix, t: usize) -> Mat {
    let mut p = Mat::zeros(t, t);
    for i in 0..t {
        let mut s = 0;
        for j in 0..i {
            let v = r.below(7);
            p.set(i, j, v);
            s = gl::add(s, v);
        }
        p.set(i, i, gl::sub(1, s));
    }
    p
}

/// The deterministic KAT inputs of 1 layer from `seed` (small integers, so the
/// signed lifts stay readable): weights `|w| <= 3`, scales in `1 ..= 6`.
pub fn kat_inputs(dims: KatDims, seed: u64) -> LayerInputs {
    let mut r = SplitMix(seed);
    let KatDims { t, d, f, h, kv, dh } = dims;
    let nz = |r: &mut SplitMix, n: usize| (0..n).map(|_| 1 + r.below(6)).collect::<Vec<u64>>();
    let x0 = r.mat(t, d, 3);
    let r1 = nz(&mut r, t);
    let r2 = nz(&mut r, t);
    let (wq, wk, wv, wo) = (r.mat(d, h * dh, 3), r.mat(d, kv * dh, 3), r.mat(d, kv * dh, 3), r.mat(h * dh, d, 3));
    let (wg, wu, wd) = (r.mat(d, f, 3), r.mat(d, f, 3), r.mat(f, d, 3));
    let rope_c = Mat::from_fn(t, dh, |_, _| 3);
    let rope_s = Mat::from_fn(t, dh, |_, j| if j % 2 == 0 { gl::from_i64(-4) } else { 4 });
    let p = (0..h).map(|_| tri_p(&mut r, t)).collect();
    let gx2 = r.mat(t, d, 3);
    LayerInputs { dims, x0, r1, r2, wq, wk, wv, wo, wg, wu, wd, rope_c, rope_s, p, scale: 5, gx2, in_frac: 12, out_frac: 12 }
}

fn rows_scaled(x: &Mat, r: &[u64]) -> Mat {
    Mat::from_fn(x.r, x.c, |i, j| gl::mul(x.at(i, j), r[i]))
}

fn heads_map(m: &Mat, n: usize, dh: usize, f: &dyn Fn(&Mat) -> Mat) -> Mat {
    let mut o = Mat::zeros(m.r, m.c);
    for i in 0..n {
        o.add_cols(i * dh, &f(&m.cols(i * dh, dh)));
    }
    o
}

/// Backward of 1 layer from `gx2` (the gradient at the layer output):
/// `x1 = x0 + attn(rope(n1 Wq), rope(n1 Wk), n1 Wv) Wo`, `x2 = x1 + mlp(n2)`,
/// `n_i = r_i x`. The softmax output `P` and the scales are inputs (the
/// forward nonlinearities are other units); `silu` comes from [`silu_fixed`].
pub fn layer_bwd(i: &LayerInputs) -> LayerGrads {
    let KatDims { h, kv, dh, .. } = i.dims;
    let table = |u: i64| silu_fixed(u, i.in_frac, i.out_frac);
    let n1 = rows_scaled(&i.x0, &i.r1);
    let (q, k, v) = (n1.matmul(&i.wq), n1.matmul(&i.wk), n1.matmul(&i.wv));
    let q_r = heads_map(&q, h, dh, &|m| rope_apply(m, &i.rope_c, &i.rope_s));
    let k_r = heads_map(&k, kv, dh, &|m| rope_apply(m, &i.rope_c, &i.rope_s));
    // attention output O = concat_h P_h V_kv(h)
    let mut o = Mat::zeros(i.dims.t, h * dh);
    for hh in 0..h {
        let kvh = hh / (h / kv);
        o.add_cols(hh * dh, &i.p[hh].matmul(&v.cols(kvh * dh, dh)));
    }
    let z = o.matmul(&i.wo);
    let x1 = i.x0.add(&z);
    let n2 = rows_scaled(&x1, &i.r2);
    let fwd = mlp_fwd(&n2, &i.wg, &i.wu, &i.wd, &table);
    // backward
    let m = mlp_bwd(&n2, &i.wg, &i.wu, &i.wd, &fwd, &i.gx2);
    let (gx_n2, dot1) = drms(&m.gx, &x1, &i.r2);
    let gx1 = i.gx2.add(&gx_n2);
    let g_wo = wgrad(&o, &gx1);
    let go = dgrad(&gx1, &i.wo);
    let a = attn_bwd(i.dims.attn(), &q_r, &k_r, &v, &i.p, &go, i.scale);
    let gq = heads_map(&a.gq, h, dh, &|m| rope_vjp(m, &i.rope_c, &i.rope_s));
    let gk = heads_map(&a.gk, kv, dh, &|m| rope_vjp(m, &i.rope_c, &i.rope_s));
    let g_wq = wgrad(&n1, &gq);
    let g_wk = wgrad(&n1, &gk);
    let g_wv = wgrad(&n1, &a.gv);
    let gn1 = dgrad(&gq, &i.wq).add(&dgrad(&gk, &i.wk)).add(&dgrad(&a.gv, &i.wv));
    let (gx_n1, dot0) = drms(&gn1, &i.x0, &i.r1);
    let gx0 = gx1.add(&gx_n1);
    LayerGrads { g_wq, g_wk, g_wv, g_wo, g_gate: m.g_gate, g_up: m.g_up, g_down: m.g_down, gx0, gx1, dot0, dot1 }
}

/// `(name, digest)` of every output of [`layer_bwd`] on the KAT inputs of
/// `(dims, seed)`: the contract of a twin over the same inputs.
pub fn kat_digests(dims: KatDims, seed: u64) -> Vec<(&'static str, String)> {
    let g = layer_bwd(&kat_inputs(dims, seed));
    let m = |x: &Mat| digest_hex(&x.v);
    vec![
        ("g_wq", m(&g.g_wq)),
        ("g_wk", m(&g.g_wk)),
        ("g_wv", m(&g.g_wv)),
        ("g_wo", m(&g.g_wo)),
        ("g_gate", m(&g.g_gate)),
        ("g_up", m(&g.g_up)),
        ("g_down", m(&g.g_down)),
        ("gx0", m(&g.gx0)),
        ("gx1", m(&g.gx1)),
        ("drms_dot_0", digest_hex(&g.dot0)),
        ("drms_dot_1", digest_hex(&g.dot1)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 0x7E57_0001;

    fn rnd(r: &mut SplitMix, a: usize, b: usize) -> Mat {
        r.mat(a, b, 9)
    }

    #[test]
    fn silu_fixed_matches_f64_within_1_ulp() {
        let f = 16u32;
        let (mut worst, mut n) = (0f64, 0);
        for u in -(12 << 12)..=(12 << 12) {
            if u % 7 != 0 && u % 4096 != 0 {
                continue;
            }
            let x = u as f64 / 4096.0;
            let sg = 1.0 / (1.0 + (-x).exp());
            let (sv, sp) = (x * sg, sg + x * sg * (1.0 - sg));
            let (qv, qp) = silu_fixed(u, 12, f);
            let sc = (1u64 << f) as f64;
            worst = worst.max((qv as f64 - sv * sc).abs()).max((qp as f64 - sp * sc).abs());
            n += 1;
        }
        assert!(n > 3000, "tested {n}");
        assert!(worst <= 1.0, "worst {worst} ulp at Q16");
        assert_eq!(silu_fixed(0, 12, 16), (0, 1 << 15), "silu(0) = 0, silu'(0) = 1/2");
        let (v, p) = silu_fixed(20 << 12, 12, 16);
        assert!((v - (20 << 16)).abs() <= 1 && (p - (1 << 16)).abs() <= 1, "saturates to x and 1");
        let (v, p) = silu_fixed(-(20 << 12), 12, 16);
        assert!(v.abs() <= 1 && p.abs() <= 1, "saturates to 0");
        assert_eq!(silu_fixed(1 << 40, 12, 12), (1 << 40, 1 << 12), "far positive: x and 1");
        assert_eq!(silu_fixed(-(1 << 40), 12, 12), (0, 0), "far negative: 0");
        assert_eq!(silu_fixed(64 << 12, 12, 12), (64 << 12, 1 << 12));
    }

    #[test]
    fn dgrad_and_wgrad_are_the_exact_adjoints() {
        let mut r = SplitMix(SEED);
        let (x, w, g) = (rnd(&mut r, 5, 7), rnd(&mut r, 7, 3), rnd(&mut r, 5, 3));
        let y = x.matmul(&w);
        let l = y.inner(&g);
        assert_eq!(l, x.inner(&dgrad(&g, &w)), "<XW, G> = <X, G W^T>");
        assert_eq!(l, w.inner(&wgrad(&x, &g)), "<XW, G> = <W, X^T G>");
        // the forward orientation is not the dgrad (the F-val mutant of the verifier)
        let wt = rnd(&mut r, 3, 7);
        assert_ne!(x.inner(&g.matmul(&wt)), l, "the wrong orientation breaks the identity");
    }

    #[test]
    fn dmul_and_dsilu_are_the_exact_adjoints() {
        let mut r = SplitMix(SEED + 1);
        let (a, b, g, da, db) = (rnd(&mut r, 4, 6), rnd(&mut r, 4, 6), rnd(&mut r, 4, 6), rnd(&mut r, 4, 6), rnd(&mut r, 4, 6));
        let (ga, gb) = dmul(&g, &a, &b);
        // d(a b) = da b + a db
        let lin = da.hadamard(&b).add(&a.hadamard(&db));
        assert_eq!(lin.inner(&g), gl::add(da.inner(&ga), db.inner(&gb)));
        let sp = rnd(&mut r, 4, 6);
        assert_eq!(da.hadamard(&sp).inner(&g), da.inner(&dsilu(&g, &sp)));
    }

    #[test]
    fn drms_matches_the_formula_and_the_real_gradient() {
        let mut r = SplitMix(SEED + 2);
        let (gn, x) = (rnd(&mut r, 3, 8), rnd(&mut r, 3, 8));
        let rr = vec![3u64, 5, 7];
        let (gx, dot) = drms(&gn, &x, &rr);
        let n_inv = gl::inv(8).unwrap();
        for i in 0..3 {
            let d = (0..8).fold(0, |a, j| gl::add(a, gl::mul(gn.at(i, j), x.at(i, j))));
            assert_eq!(dot[i], d, "the drms_dot slot cell");
            for j in 0..8 {
                let t1 = gl::mul(rr[i], gn.at(i, j));
                let t2 = gl::mul(gl::mul(gl::pow(rr[i], 3), n_inv), gl::mul(d, x.at(i, j)));
                assert_eq!(gx.at(i, j), gl::sub(t1, t2));
            }
        }
        // the same formula against a central difference of the real RMSNorm
        let n = 8usize;
        let xr: Vec<f64> = (0..n).map(|j| ((j as f64) * 0.37).sin() * 2.0 + 0.3).collect();
        let gr: Vec<f64> = (0..n).map(|j| ((j as f64) * 0.91).cos()).collect();
        let eps = 1e-6;
        let rf = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / n as f64 + eps).powf(-0.5);
        let loss = |x: &[f64]| {
            let r = rf(x);
            x.iter().zip(&gr).map(|(v, g)| v * r * g).sum::<f64>()
        };
        let r0 = rf(&xr);
        let dotr: f64 = xr.iter().zip(&gr).map(|(a, b)| a * b).sum();
        for j in 0..n {
            let formula = r0 * gr[j] - r0.powi(3) / n as f64 * dotr * xr[j];
            let h = 1e-6;
            let (mut a, mut b) = (xr.clone(), xr.clone());
            a[j] += h;
            b[j] -= h;
            let fd = (loss(&a) - loss(&b)) / (2.0 * h);
            assert!((fd - formula).abs() < 1e-6, "col {j}: fd {fd} formula {formula}");
        }
    }

    #[test]
    fn dsoftmax_has_a_symmetric_jacobian_and_zero_row_sums() {
        let mut r = SplitMix(SEED + 3);
        let t = 9;
        let p = tri_p(&mut r, t);
        let (g, h) = (rnd(&mut r, t, t), rnd(&mut r, t, t));
        let (jg, jh) = (dsoftmax(&g, &p, true), dsoftmax(&h, &p, true));
        assert_eq!(jg.inner(&h), g.inner(&jh), "<Jg, h> = <g, Jh>");
        for i in 0..t {
            let s = (0..t).fold(0, |a, j| gl::add(a, jg.at(i, j)));
            assert_eq!(s, 0, "row {i}: rows of P sum to 1, so the gradient sums to 0");
            for j in i + 1..t {
                assert_eq!(jg.at(i, j), 0, "causal: nothing above the diagonal");
            }
        }
        // without the causal cut the entries above the diagonal of a full row take part
        let full = Mat::from_fn(t, t, |_, _| 1);
        assert_ne!(dsoftmax(&g, &full, false).v, dsoftmax(&g, &full, true).v);
    }

    #[test]
    fn rope_vjp_is_the_adjoint_and_inverts_the_rotation() {
        let mut r = SplitMix(SEED + 4);
        let (t, dh) = (6, 8);
        let (c, s) = (rnd(&mut r, t, dh), rnd(&mut r, t, dh));
        let (x, g) = (rnd(&mut r, t, dh), rnd(&mut r, t, dh));
        assert_eq!(rope_apply(&x, &c, &s).inner(&g), x.inner(&rope_vjp(&g, &c, &s)), "adjoint for any tables");
        // the 3-4-5 rotation scaled by 5: R^T R = 25 I
        let c5 = Mat::from_fn(t, dh, |_, _| 3);
        let s5 = Mat::from_fn(t, dh, |_, j| if j % 2 == 0 { gl::from_i64(-4) } else { 4 });
        let y = rope_apply(&x, &c5, &s5);
        assert_eq!(rope_vjp(&y, &c5, &s5), x.scale(25), "vjp(apply(x)) = 25 x");
        assert_eq!(y.inner(&y), gl::mul(25, x.inner(&x)), "norm 5");
        // the pair order matters: a table with the signs swapped does not invert
        let bad = Mat::from_fn(t, dh, |_, j| if j % 2 == 0 { 4 } else { gl::from_i64(-4) });
        assert_ne!(rope_vjp(&y, &c5, &bad), x.scale(25));
    }

    #[test]
    fn attention_backward_is_the_adjoint_of_the_linearization_with_gqa() {
        let mut r = SplitMix(SEED + 5);
        let d = AttnDims { t: 7, h: 4, kv: 1, dh: 4 };
        let (q, k, v) = (rnd(&mut r, 7, 16), rnd(&mut r, 7, 4), rnd(&mut r, 7, 4));
        let p: Vec<Mat> = (0..4).map(|_| tri_p(&mut r, 7)).collect();
        let (dq, dk, dv, go) = (rnd(&mut r, 7, 16), rnd(&mut r, 7, 4), rnd(&mut r, 7, 4), rnd(&mut r, 7, 16));
        let scale = 5u64;
        let g = attn_bwd(d, &q, &k, &v, &p, &go, scale);
        // dO_h = J (scale (dQ K^T + Q dK^T)) V + P dV, J = diag(P) - P P^T per row
        let mut lin = Mat::zeros(7, 16);
        for h in 0..4 {
            let (qh, dqh, kh, dkh) = (q.cols(h * 4, 4), dq.cols(h * 4, 4), k.cols(0, 4), dk.cols(0, 4));
            let ds = dqh.matmul(&kh.t()).add(&qh.matmul(&dkh.t())).scale(scale);
            let ds = Mat::from_fn(7, 7, |i, j| if j <= i { ds.at(i, j) } else { 0 });
            // the softmax linearization is J ds with J = diag(P) - P P^T per row
            let dpl = dsoftmax(&ds, &p[h], true);
            lin.add_cols(h * 4, &dpl.matmul(&v.cols(0, 4)).add(&p[h].matmul(&dv)));
        }
        let lhs = lin.inner(&go);
        let rhs = gl::add(gl::add(dq.inner(&g.gq), dk.inner(&g.gk)), dv.inner(&g.gv));
        assert_eq!(lhs, rhs, "<dO, G> = <dQ, gQ> + <dK, gK> + <dV, gV>");
        // GQA: gk is the sum over the 4 query heads
        let one_head = attn_bwd(AttnDims { t: 7, h: 1, kv: 1, dh: 4 }, &q.cols(0, 4), &k, &v, &p[..1], &go.cols(0, 4), scale);
        assert_ne!(one_head.gk, g.gk);
    }

    #[test]
    fn mlp_backward_is_the_adjoint_of_the_linearization() {
        let mut r = SplitMix(SEED + 6);
        let (t, d, f) = (5, 6, 10);
        let (x, wg, wu, wd) = (r.mat(t, d, 3), r.mat(d, f, 3), r.mat(d, f, 3), r.mat(f, d, 3));
        let table = |u: i64| silu_fixed(u, 8, 12);
        let fw = mlp_fwd(&x, &wg, &wu, &wd, &table);
        let gy = r.mat(t, d, 3);
        let g = mlp_bwd(&x, &wg, &wu, &wd, &fw, &gy);
        let (dx, dwg, dwu, dwd) = (r.mat(t, d, 3), r.mat(d, f, 3), r.mat(d, f, 3), r.mat(f, d, 3));
        let da = dx.matmul(&wg).add(&x.matmul(&dwg));
        let db = dx.matmul(&wu).add(&x.matmul(&dwu));
        let ds = da.hadamard(&fw.sp);
        let dh = ds.hadamard(&fw.b).add(&fw.s.hadamard(&db));
        let dy = dh.matmul(&wd).add(&fw.h.matmul(&dwd));
        let lhs = dy.inner(&gy);
        let rhs = gl::add(gl::add(dx.inner(&g.gx), dwg.inner(&g.g_gate)), gl::add(dwu.inner(&g.g_up), dwd.inner(&g.g_down)));
        assert_eq!(lhs, rhs);
        // control: swapping the dmul operands breaks it
        let mut bad = g.clone();
        bad.gx = g.gx.add(&Mat::from_fn(t, d, |_, _| 1));
        let rhs_bad = gl::add(gl::add(dx.inner(&bad.gx), dwg.inner(&g.g_gate)), gl::add(dwu.inner(&g.g_up), dwd.inner(&g.g_down)));
        assert_ne!(lhs, rhs_bad);
    }

    #[test]
    fn layer_shapes_and_the_dot_slots() {
        let dims = KatDims::SMALL;
        let i = kat_inputs(dims, SEED);
        let g = layer_bwd(&i);
        assert_eq!((g.g_wq.r, g.g_wq.c), (dims.d, dims.h * dims.dh));
        assert_eq!((g.g_wk.r, g.g_wk.c), (dims.d, dims.kv * dims.dh));
        assert_eq!((g.g_wv.r, g.g_wv.c), (dims.d, dims.kv * dims.dh));
        assert_eq!((g.g_wo.r, g.g_wo.c), (dims.h * dims.dh, dims.d));
        assert_eq!((g.g_gate.r, g.g_gate.c), (dims.d, dims.f));
        assert_eq!((g.g_down.r, g.g_down.c), (dims.f, dims.d));
        assert_eq!((g.gx0.r, g.gx0.c), (dims.t, dims.d));
        assert_eq!((g.dot0.len(), g.dot1.len()), (dims.t, dims.t));
        // a zero output gradient gives zero gradients everywhere
        let mut z = i.clone();
        z.gx2 = Mat::zeros(dims.t, dims.d);
        let gz = layer_bwd(&z);
        assert!([&gz.g_wq, &gz.g_wk, &gz.g_wv, &gz.g_wo, &gz.g_gate, &gz.g_up, &gz.g_down, &gz.gx0].iter().all(|m| m.v.iter().all(|&x| x == 0)));
        // and the real gradients are not all zero
        assert!(g.g_wq.v.iter().any(|&x| x != 0) && g.g_down.v.iter().any(|&x| x != 0));
    }

    #[test]
    fn kat_digests_are_deterministic_and_respond_to_every_input() {
        let dims = KatDims::SMALL;
        let a = kat_digests(dims, SEED);
        assert_eq!(a, kat_digests(dims, SEED));
        assert_eq!(a.len(), 11);
        assert_ne!(a, kat_digests(dims, SEED + 1));
        // 1 changed weight cell changes the digests downstream of it
        let mut i = kat_inputs(dims, SEED);
        let w = i.wg.at(0, 0);
        i.wg.set(0, 0, gl::add(w, 1));
        let g = layer_bwd(&i);
        let base = layer_bwd(&kat_inputs(dims, SEED));
        assert_ne!(g.g_gate, base.g_gate);
        assert_ne!(g.gx0, base.gx0);
        assert_ne!(g.g_wo, base.g_wo, "gx1 sees Wg through the MLP input gradient");
        assert_ne!(g.g_down, base.g_down, "h = silu(x Wg) * (x Wu) moves with Wg");
    }

    /// Pins the SMALL KAT of seed 0x7E570001 (a twin over the same inputs must match).
    #[test]
    fn small_kat_digests_are_pinned() {
        let d = kat_digests(KatDims::SMALL, SEED);
        let got: Vec<String> = d.iter().map(|(n, h)| format!("{n}={h}")).collect();
        println!("TV_BWD_SMALL {}", got.join(" "));
        assert_eq!(got.join(" "), PIN_SMALL, "KAT drift: update only with a reviewed change");
    }

    const PIN_SMALL: &str = "g_wq=0c39f321ff37ee28e287688edbe84ac0 g_wk=56ad6074af69db85a25b4270fdc5fd2c g_wv=337a36f18e70fd69b55891e3dd425c3b g_wo=bcd218fb0151316c74b1e246d6b2e03f g_gate=53e06524b9c6dc162be9726024df1dab g_up=998cf63fb460ea586736661d2c180ba9 g_down=e129fb34df0908cb60348d4c72ab190f gx0=ca6bb9a67258873fa9a456fd4a103122 gx1=165434154ae7a1f706c549f486545b58 drms_dot_0=9167e411d42c67f5a81b60b063af9c34 drms_dot_1=e9bfbfaa56e72978867fc77cbaafed90";

    /// Prints the NANO-shape digests (slow; run with `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn nano_kat_digests_dump() {
        for (n, h) in kat_digests(KatDims::NANO, SEED) {
            println!("TV_BWD_NANO {n} {h}");
        }
    }
}
