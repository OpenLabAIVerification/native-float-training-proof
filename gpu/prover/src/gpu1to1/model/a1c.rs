//! A1C: ungated host model. It shares no code with the pin oracle:
//! every value comes from an index formula. The laptop test
//! compares the two; the device test (`tests/a1c.rs`) compares the device with
//! both. The input generators at the end are shared by both test files.

use crate::committed_wide_exp::{TabExp, WexpParams, WexpWitness};
use crate::gpu1to1::core::{B, E};
use crate::wide_exp::WideExpConfig;
use ark_ff::{One, Zero};

/// Slots of the wide-exp zero-check that carry a constraint (3 of 4).
pub const LIVE: [bool; 4] = [true, true, true, false];

/// One stacked row: `(w, [[f, g]; 4])`.
pub type Row = (E, [[E; 2]; 4]);

/// The fused element message: `msg[t]` is column `t / n` at `t % n` while a
/// column exists there, else zero, for `t < 2^cnv`.
pub fn fused_col_msg_model(cols: &[Vec<B>], cnv: usize) -> Vec<B> {
    let n = cols.first().map_or(1, |c| c.len().max(1));
    (0..1usize << cnv)
        .map(|t| cols.get(t / n).and_then(|c| c.get(t % n)).copied().unwrap_or_else(B::zero))
        .collect()
}

/// The fused row message: 4 slots of `2^sm_nv`, limb `s` at the start of slot
/// `s`, zero elsewhere (slot 3 and each limb's tail).
pub fn fused_sm_msg_model(sm: &[Vec<B>], sm_nv: usize) -> Vec<B> {
    let rows = 1usize << sm_nv;
    (0..4 * rows)
        .map(|t| sm.get(t / rows).and_then(|c| c.get(t % rows)).copied().unwrap_or_else(B::zero))
        .collect()
}

/// `eq(tau, i)`: the product over bits, bit `k` of `i` picks `tau[k]`.
pub fn eq_model(tau: &[E], i: usize) -> E {
    tau.iter()
        .enumerate()
        .fold(E::one(), |acc, (k, &t)| acc * if (i >> k) & 1 == 1 { t } else { E::one() - t })
}

fn ext(b: B) -> E {
    crate::goldilocks::lift(b)
}

/// The zero-check row at `i`, from the constraint formulas.
/// Columns in order lo, hi, t0, zm, hinv, e, att; `e` is not read.
pub fn zc_row_model(cols: &[Vec<B>], mm: &[B], nu: &[E], tau: &[E], live_bits: u32, i: usize) -> Row {
    let (lo, hi, t0, zm, hinv, att) = (cols[0][i], cols[1][i], cols[2][i], cols[3][i], cols[4][i], cols[6][i]);
    let m = mm[i];
    let shift = B::from(1u64 << live_bits);
    let u = lo + shift * hi;
    let f0 = ext(zm) + nu[1] * ext(hinv);
    let g0 = ext(hi + m);
    let f1 = ext(att);
    let g1 = ext(att - B::one()) + nu[2] * ext(m) + nu[3] * ext(u);
    let f2 = E::zero() - nu[4] * ext(zm);
    let g2 = ext(t0);
    (eq_model(tau, i), [[f0, g0], [f1, g1], [f2, g2], [E::zero(), E::zero()]])
}

/// `a + x (b - a)`: the line through `(a, b)` at `x`.
fn at_x(a: E, b: E, x: u64) -> E {
    a + E::from(x) * (b - a)
}

/// Round-0 message: for `x` in 0..4, the sum over pairs `(2k, 2k+1)` of
/// `w(x) * sum over live j of f_j(x) g_j(x)`.
pub fn round0_msg_model(n: usize, live: [bool; 4], at: &dyn Fn(usize) -> Row) -> [E; 4] {
    let mut msg = [E::zero(); 4];
    for k in 0..n / 2 {
        let (a, b) = (at(2 * k), at(2 * k + 1));
        for (x, m) in msg.iter_mut().enumerate() {
            let x = x as u64;
            let mut s = E::zero();
            for j in (0..4).filter(|&j| live[j]) {
                s += at_x(a.1[j][0], b.1[j][0], x) * at_x(a.1[j][1], b.1[j][1], x);
            }
            *m += at_x(a.0, b.0, x) * s;
        }
    }
    msg
}

/// Round-0 folds by `r`: column `x` (w, f, g), slot `j`, pair `k` at
/// `out[x][j * n/2 + k]`; a dead slot is zero.
pub fn round0_fold_model(n: usize, live: [bool; 4], at: &dyn Fn(usize) -> Row, r: E) -> [Vec<E>; 3] {
    let half = n / 2;
    let mut out: [Vec<E>; 3] = std::array::from_fn(|_| vec![E::zero(); 4 * half]);
    for k in 0..half {
        let (a, b) = (at(2 * k), at(2 * k + 1));
        for j in (0..4).filter(|&j| live[j]) {
            out[0][j * half + k] = a.0 + r * (b.0 - a.0);
            for c in 0..2 {
                out[c + 1][j * half + k] = a.1[j][c] + r * (b.1[j][c] - a.1[j][c]);
            }
        }
    }
    out
}

// ---- input generators (test inputs, not models) ------------------------------

/// The small config the pin's own wide-exp gates use.
pub const CFG: WideExpConfig = WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 };

/// xorshift64, never zero.
pub struct Xs(u64);
impl Xs {
    pub fn new(seed: u64) -> Self {
        Xs(seed | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn b(&mut self) -> B {
        B::from(self.next())
    }
    pub fn e(&mut self) -> E {
        crate::goldilocks::ext_from_coords(std::array::from_fn(|_| self.b()))
    }
}

/// Column fill for the edge sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Random,
    Zero,
    PMinus1,
}

pub fn fill_cols(k: usize, n: usize, fill: Fill, rng: &mut Xs) -> Vec<Vec<B>> {
    (0..k)
        .map(|_| {
            (0..n)
                .map(|_| match fill {
                    Fill::Random => rng.b(),
                    Fill::Zero => B::zero(),
                    Fill::PMinus1 => -B::one(),
                })
                .collect()
        })
        .collect()
}

/// `n_dim_vars = 0`, as the pin's `committed_wide_exp` tests.
pub fn params(nrv: usize, ncv: usize, mask: Option<usize>) -> WexpParams {
    WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: 0, cfg: CFG }
}

/// An honest block from `build_witness`: per-row causal max as `s_max`, `rho`
/// the residual against the raw score. `None` if the pin refuses it.
pub fn honest_block(p: &WexpParams, seed: u64) -> Option<(TabExp, WexpWitness)> {
    let tab = TabExp::new(p.cfg)?;
    let (rows, cols) = (p.rows(), p.cols());
    let mut rng = Xs::new(seed);
    let mut s_max = Vec::with_capacity(rows);
    let mut rho = vec![0i64; rows * cols];
    let fb = p.cfg.frac_bits;
    for row in 0..rows {
        let raw: Vec<i64> =
            (0..cols).map(|_| (rng.next() % (1 << (fb + 4))) as i64 - (1i64 << (fb + 3))).collect();
        let m = (0..cols)
            .filter(|&c| !crate::stark::wide_exp_ext::is_masked(p.mask, row, c))
            .map(|c| raw[c])
            .max()?;
        s_max.push(crate::wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), fb));
        for c in 0..cols {
            rho[row * cols + c] = m - raw[c];
        }
    }
    let wit = crate::committed_wide_exp::build_witness(p, &tab, &s_max, &rho)?;
    Some((tab, wit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::committed_wide_exp::{
        block_mask_column, fused_col_message, fused_col_n_vars_at, fused_sm_message, sm_n_vars, zc_rows,
        N_COLS, N_SM_COLS,
    };
    use crate::transcript::Transcript;

    const SHAPES: &[(usize, usize)] = &[(1, 1), (2, 3), (4, 4), (4, 5), (6, 7), (9, 10)];

    fn pin_col_msg(cols: &[Vec<B>], cnv: usize) -> Vec<B> {
        let mut m = fused_col_message(cols, cnv);
        m.resize(1usize << cnv, B::zero());
        m
    }

    #[test]
    fn a1c_model_fused_col_message_is_the_pin() {
        let mut rng = Xs::new(0xA1C0);
        let mut cases = 0;
        for &(nrv, ncv) in SHAPES {
            for hide in [false, true] {
                for mask in [None, Some(1usize << nrv)] {
                    let p = params(nrv, ncv, mask);
                    let cnv = fused_col_n_vars_at(&p, hide);
                    let n = p.rows() * p.cols();
                    let mut sets: Vec<Vec<Vec<B>>> = [Fill::Random, Fill::Zero, Fill::PMinus1]
                        .iter()
                        .map(|&f| fill_cols(N_COLS, n, f, &mut rng))
                        .collect();
                    if let Some((_, w)) = honest_block(&p, 7 + nrv as u64) {
                        sets.push(w.cols);
                    }
                    for cols in &sets {
                        let m = fused_col_msg_model(cols, cnv);
                        assert_eq!(m.len(), 1usize << cnv);
                        assert!(m == pin_col_msg(cols, cnv), "col msg {nrv}x{ncv} hide={hide} mask={mask:?}");
                        cases += 1;
                    }
                }
            }
        }
        assert!(cases >= 6 * 2 * 2 * 3);
    }

    #[test]
    fn a1c_model_fused_sm_message_is_the_pin() {
        let mut rng = Xs::new(0xA1C1);
        for &(nrv, ncv) in SHAPES {
            for private in [false, true] {
                let p = params(nrv, ncv, None);
                let sm_nv = sm_n_vars(nrv, private);
                for fill in [Fill::Random, Fill::Zero, Fill::PMinus1] {
                    let sm = fill_cols(N_SM_COLS, p.rows(), fill, &mut rng);
                    assert!(
                        fused_sm_msg_model(&sm, sm_nv) == fused_sm_message(&sm, sm_nv),
                        "sm msg nrv={nrv} private={private} {fill:?}"
                    );
                }
                if let Some((_, w)) = honest_block(&p, 11 + nrv as u64) {
                    assert!(fused_sm_msg_model(&w.sm, sm_nv) == fused_sm_message(&w.sm, sm_nv));
                }
            }
        }
    }

    /// One zero-check input set: columns, mask, `nu`, `tau`, `live_bits`.
    pub(crate) struct Zc {
        pub cols: Vec<Vec<B>>,
        pub mm: Vec<B>,
        pub nu: [E; 8],
        pub tau: Vec<E>,
        pub tab: TabExp,
    }

    fn nu_from(nu0: E) -> [E; 8] {
        let mut nu = [E::one(); 8];
        for k in 1..8 {
            nu[k] = nu[k - 1] * nu0;
        }
        nu
    }

    /// The edge sets (zero-check axes), bounded for a laptop.
    fn zc_sets() -> Vec<(String, Zc)> {
        let mut rng = Xs::new(0xA1C2);
        let mut v = Vec::new();
        for log_n in [1usize, 2, 8, 13, 16, 20] {
            let n = 1usize << log_n;
            for (mi, nu_kind) in [(0usize, 0usize), (1, 1), (2, 2)] {
                let mm: Vec<B> = match mi {
                    0 => vec![B::zero(); n],
                    1 => vec![B::one(); n],
                    _ => {
                        let ncv = log_n.div_ceil(2);
                        let p = params(log_n - ncv, ncv, Some(0));
                        block_mask_column(&p)
                    }
                };
                let nu0 = match nu_kind {
                    0 => E::zero(),
                    1 => E::one(),
                    _ => rng.e(),
                };
                let mut tau: Vec<E> = (0..log_n).map(|_| rng.e()).collect();
                if nu_kind == 1 {
                    tau[0] = E::zero();
                    tau[log_n - 1] = E::one();
                }
                let mut tab = TabExp::new(CFG).expect("CFG is tabulable");
                if mi == 1 {
                    tab.live_bits = 0;
                }
                let cols = fill_cols(N_COLS, n, Fill::Random, &mut rng);
                v.push((format!("n=2^{log_n} mm={mi} nu={nu_kind}"), Zc { cols, mm, nu: nu_from(nu0), tau, tab }));
            }
        }
        for (nrv, ncv, mask) in [(2usize, 3usize, Some(0usize)), (4, 5, None), (6, 7, Some(64))] {
            let p = params(nrv, ncv, mask);
            if let Some((tab, w)) = honest_block(&p, 23 + nrv as u64) {
                let tau = (0..p.n_vars()).map(|_| rng.e()).collect();
                let nu = nu_from(rng.e());
                v.push((format!("real {nrv}x{ncv} mask={mask:?}"), Zc { cols: w.cols, mm: w.mm, nu, tau, tab }));
            }
        }
        v
    }

    #[test]
    fn a1c_model_zc_rows_are_the_pin() {
        let sets = zc_sets();
        assert!(sets.iter().any(|(l, _)| l.starts_with("real")), "no real block built");
        for (label, z) in &sets {
            let n = z.mm.len();
            let (live, at) = zc_rows(&z.tab, &z.cols, &z.mm, &z.nu, &z.tau);
            assert_eq!(live, LIVE, "{label}");
            let step = if n > 1 << 13 { 97 } else { 1 };
            for i in (0..n).step_by(step).chain([n - 1]) {
                let m = zc_row_model(&z.cols, &z.mm, &z.nu, &z.tau, z.tab.live_bits, i);
                assert!(m == at(i), "{label} row {i}");
            }
        }
    }

    #[test]
    fn a1c_model_round0_is_stacked_round0() {
        for (label, z) in &zc_sets() {
            let n = z.mm.len();
            let (live, at) = zc_rows(&z.tab, &z.cols, &z.mm, &z.nu, &z.tau);
            let (mut t, mut t2) = (Transcript::new(b"a1c-model"), Transcript::new(b"a1c-model"));
            t.absorb_bytes(label.as_bytes());
            t2.absorb_bytes(label.as_bytes());
            let (rp, r, folds) = crate::sumcheck_ext::stacked_round0(n, live, &at, &mut t);
            let row = |i: usize| zc_row_model(&z.cols, &z.mm, &z.nu, &z.tau, z.tab.live_bits, i);
            assert!(round0_msg_model(n, LIVE, &row) == rp, "{label} message");
            assert!(round0_fold_model(n, LIVE, &row, r) == folds, "{label} folds");
            zkml_reduction::sumcheck_form_b::absorb_round4(&mut t2, &rp);
            assert!(crate::goldilocks::challenge_goldilocks2(&mut t2) == r, "{label} challenge");
        }
    }
}
