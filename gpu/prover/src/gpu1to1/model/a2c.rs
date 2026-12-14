//! A2C: ungated host model. Plain `u64` arithmetic mod p on
//! canonical limbs, no arkworks and no call into the pin. It shares no code
//! with the pin oracle; the laptop test compares the two.

use crate::committed_cast_lean::Slot;
use std::collections::BTreeMap;

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// GF(p^2) as canonical `(c0, c1)`.
pub type Ext = [u64; 2];

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

/// The slot tag of `s`: 0 for `Fold`, else 1 + the index of its width.
/// `None` where the pin's `slot_tag` would panic (width not registered).
pub fn tag_of(widths: &[u32], s: Slot) -> Option<u64> {
    match s {
        Slot::Fold => Some(0),
        Slot::Range(_, b) | Slot::Pad(b) => widths.iter().position(|&x| x == b).map(|i| 1 + i as u64),
    }
}

/// The merged lookup's witness values, slot-major in `sl` order, canonical.
/// `Fold`: `a + lambda * q`; `Range(c, _)`: `cols[c] + mu * tag`; `Pad`:
/// `mu * tag`. `None` on a width the pin would not accept or a short column.
pub fn wvals_model(
    cols: &[Vec<u64>],
    lambda: u64,
    mu: u64,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
) -> Option<Vec<u64>> {
    const COL_A: usize = 1;
    const COL_Q: usize = 2;
    let mut out = Vec::with_capacity(sl.len() * n);
    for &s in sl {
        let tag = mul(mu, tag_of(widths, s)?);
        match s {
            Slot::Fold => {
                let (a, q) = (cols.get(COL_A)?, cols.get(COL_Q)?);
                if a.len() < n || q.len() < n {
                    return None;
                }
                for i in 0..n {
                    out.push(add(a[i], mul(lambda, q[i])));
                }
            }
            Slot::Range(c, _) => {
                let col = cols.get(c)?;
                if col.len() < n {
                    return None;
                }
                for &v in &col[..n] {
                    out.push(add(v, tag));
                }
            }
            Slot::Pad(_) => out.extend(std::iter::repeat_n(tag, n)),
        }
    }
    Some(out)
}

/// Multiplicity of each table position among `w`. A value at several
/// positions counts at its LAST position only; a `w` value in no position
/// gives `None` (the pin's `multiplicities_ext` contract).
pub fn mult_model(w: &[Ext], table: &[Ext]) -> Option<Vec<u64>> {
    let mut last: BTreeMap<Ext, usize> = BTreeMap::new();
    for (j, &t) in table.iter().enumerate() {
        last.insert(t, j);
    }
    let mut m = vec![0u64; table.len()];
    for v in w {
        m[*last.get(v)?] += 1;
    }
    Some(m)
}

// ---------------------------------------------------------------------------
// Phase 3: the MLP gate LogUp (`prove_logup_virtual_ext_hiding`), GF(p^2) only.
// The arithmetic is plain `u64`; the transcript, commit and open calls are the
// pin's, in the pin's order.
// ---------------------------------------------------------------------------

#[cfg(not(feature = "field_k3"))]
use crate::gpu1to1::model::a6::{eadd, emul, eq_model, esub, sc2_model, sub, Sc2Model};
#[cfg(not(feature = "field_k3"))]
use crate::transcript::Transcript;

#[cfg(not(feature = "field_k3"))]
fn pow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

#[cfg(not(feature = "field_k3"))]
/// Inverse in GF(p^2) by the norm: `(a0 - a1 X) / (a0^2 - 7 a1^2)`.
pub fn einv(a: Ext) -> Option<Ext> {
    let d = sub(mul(a[0], a[0]), mul(7, mul(a[1], a[1])));
    if d == 0 {
        return None;
    }
    let di = pow(d, P - 2);
    Some([mul(a[0], di), mul(sub(0, a[1]), di)])
}

#[cfg(not(feature = "field_k3"))]
/// Montgomery batch inverse: prefix products, one inverse, a backward pass.
/// `None` if any entry is zero.
pub fn batch_inverse_model(v: &[Ext]) -> Option<Vec<Ext>> {
    let mut prefix = Vec::with_capacity(v.len());
    let mut acc = [1u64, 0];
    for &x in v {
        acc = emul(acc, x);
        prefix.push(acc);
    }
    let mut inv = einv(acc)?;
    let mut out = vec![[0u64, 0]; v.len()];
    for i in (0..v.len()).rev() {
        out[i] = if i == 0 { inv } else { emul(inv, prefix[i - 1]) };
        inv = emul(inv, v[i]);
    }
    Some(out)
}

#[cfg(not(feature = "field_k3"))]
/// `s = sum_j m_j / (alpha - t_j)` over the hit rows only.
pub fn rhs_sum_model(alpha: Ext, table: &[Ext], m: &[u64]) -> Option<Ext> {
    if m.len() != table.len() {
        return None;
    }
    let hits: Vec<usize> = (0..m.len()).filter(|&j| m[j] != 0).collect();
    let dens: Vec<Ext> = hits.iter().map(|&j| esub(alpha, table[j])).collect();
    let invs = batch_inverse_model(&dens)?;
    Some(hits.iter().zip(&invs).fold([0, 0], |s, (&j, &iv)| eadd(s, emul([m[j] % P, 0], iv))))
}

#[cfg(not(feature = "field_k3"))]
/// The two limbs of `h`, each zero-extended to `2^nv`.
pub fn split_extend_model(h: &[Ext], nv: usize) -> (Vec<u64>, Vec<u64>) {
    let mut h0: Vec<u64> = h.iter().map(|x| x[0]).collect();
    let mut h1: Vec<u64> = h.iter().map(|x| x[1]).collect();
    h0.resize(1usize << nv, 0);
    h1.resize(1usize << nv, 0);
    (h0, h1)
}

#[cfg(not(feature = "field_k3"))]
/// One degree-3 sum-check transcript of `sum f g h`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sc3Model {
    pub sum: Ext,
    pub round_polys: Vec<[Ext; 4]>,
    pub point: Vec<Ext>,
    pub finals: [Ext; 3],
}

#[cfg(not(feature = "field_k3"))]
/// The degree-3 product sum-check (evaluations at 0..3, LSB pairs first).
/// `n = 0` gives sum 0 and the inputs as finals, as the pin's `prove3_ext`.
pub fn sc3_model(f: &[Ext], g: &[Ext], h: &[Ext], t: &mut Transcript) -> Option<Sc3Model> {
    if f.len() != g.len() || f.len() != h.len() || !f.len().is_power_of_two() {
        return None;
    }
    let n = f.len().trailing_zeros() as usize;
    let mut cols = [f.to_vec(), g.to_vec(), h.to_vec()];
    let (mut round_polys, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut sum = [0u64, 0];
    for round in 0..n {
        let mut s = [[0u64, 0]; 4];
        for k in 0..cols[0].len() / 2 {
            let mut ev = [[[0u64, 0]; 4]; 3];
            for (c, col) in cols.iter().enumerate() {
                let (x0, x1) = (col[2 * k], col[2 * k + 1]);
                let d = esub(x1, x0);
                ev[c][0] = x0;
                ev[c][1] = x1;
                ev[c][2] = eadd(x1, d);
                ev[c][3] = eadd(ev[c][2], d);
            }
            for x in 0..4 {
                s[x] = eadd(s[x], emul(emul(ev[0][x], ev[1][x]), ev[2][x]));
            }
        }
        if round == 0 {
            sum = eadd(s[0], s[1]);
        }
        let limbs: Vec<crate::goldilocks::Goldilocks> =
            s.iter().flat_map(|x| [gl(x[0]), gl(x[1])]).collect();
        t.absorb_field_elements(&limbs);
        let r = ext_of(crate::goldilocks::challenge_goldilocks2(t));
        round_polys.push(s);
        point.push(r);
        for col in cols.iter_mut() {
            *col = (0..col.len() / 2).map(|k| eadd(col[2 * k], emul(r, esub(col[2 * k + 1], col[2 * k])))).collect();
        }
    }
    Some(Sc3Model { sum, round_polys, point, finals: [cols[0][0], cols[1][0], cols[2][0]] })
}

#[cfg(not(feature = "field_k3"))]
pub(crate) fn gl(x: u64) -> crate::goldilocks::Goldilocks {
    crate::spec_gl::from_u64(x)
}
#[cfg(not(feature = "field_k3"))]
pub(crate) fn e_of(x: Ext) -> crate::goldilocks::Ext {
    crate::goldilocks::Ext::new(gl(x[0]), gl(x[1]))
}
#[cfg(not(feature = "field_k3"))]
pub(crate) fn ext_of(x: crate::goldilocks::Ext) -> Ext {
    [crate::spec_gl::to_u64(x.c0), crate::spec_gl::to_u64(x.c1)]
}

#[cfg(not(feature = "field_k3"))]
/// Everything of the LogUp that is not a commit, an open or the claim object:
/// the host data a twin step falls back to.
#[derive(Clone, Debug)]
pub struct LogupCore {
    pub m: Vec<u64>,
    pub alpha: Ext,
    pub g: Vec<Ext>,
    pub h: Vec<Ext>,
    pub e: usize,
    pub sc_a: Sc2Model,
    pub tau: Vec<Ext>,
    pub sc_b: Sc3Model,
}

#[cfg(not(feature = "field_k3"))]
/// Twin of the pin's `prove_logup_virtual_ext_hiding`. `None` exactly where
/// the pin returns `None`; panics where the pin panics (a zero in `g`).
#[allow(clippy::type_complexity)]
pub fn logup_model(
    w: &[crate::goldilocks::Ext],
    table: &[crate::goldilocks::Ext],
    pcs: &crate::hash_pcs::LigeroPcs,
    t: &mut Transcript,
    hide: bool,
) -> Option<(zkml_reduction::committed_cast_logup::LogupInstVirtual, Vec<crate::goldilocks::Ext>, LogupCore)> {
    use crate::goldilocks::Goldilocks as B;
    use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve};
    use crate::sumcheck_ext::{Sumcheck3ExtProof, SumcheckExtProof};
    use zkml_reduction::committed_cast_logup::{
        absorb_logup_public_ext, helper_pad_vars, zero_extended, LogupInstVirtual,
    };
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return None;
    }
    let wc: Vec<Ext> = w.iter().map(|&x| ext_of(x)).collect();
    let tc: Vec<Ext> = table.iter().map(|&x| ext_of(x)).collect();
    let m = mult_model(&wc, &tc)?;
    absorb_logup_public_ext(t, table, &m);
    let alpha = ext_of(crate::goldilocks::challenge_goldilocks2(t));
    let g: Vec<Ext> = wc.iter().map(|&x| esub(alpha, x)).collect();
    let h = batch_inverse_model(&g).expect("alpha != w_i whp");
    rhs_sum_model(alpha, &tc, &m)?;
    let e = helper_pad_vars(n, pcs.queries, hide);
    let nv = n + e;
    let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
    let (h0, h1) = split_extend_model(&h, nv);
    let commit = |c: Vec<u64>| {
        let col: Vec<B> = c.into_iter().map(gl).collect();
        MultilinearPcs::<B>::commit_owned_with_pad(pcs, col, nv, Some(pad))
    };
    let (h0_prover, h0_comm) = commit(h0);
    let (h1_prover, h1_comm) = commit(h1);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, t);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, t);
    let sc_a = sc2_model(&h, &vec![[1, 0]; w.len()], t)?;
    let tau: Vec<Ext> = (0..n).map(|_| ext_of(crate::goldilocks::challenge_goldilocks2(t))).collect();
    let sc_b = sc3_model(&eq_model(&tau), &h, &g, t)?;
    let pt = |p: &[Ext]| -> Vec<crate::goldilocks::Ext> { p.iter().map(|&x| e_of(x)).collect() };
    let (pt_a, pt_b) = (pt(&sc_a.point), pt(&sc_b.point));
    let (xa, xb) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e));
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &xa, t);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &xa, t);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &xb, t);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &xb, t);
    let inst = LogupInstVirtual {
        multiplicities: m.clone(),
        h0_comm,
        h1_comm,
        sc_a: SumcheckExtProof {
            round_polys: sc_a.round_polys.iter().map(|r| [e_of(r[0]), e_of(r[1]), e_of(r[2])]).collect(),
        },
        sc_b: Sumcheck3ExtProof {
            round_polys: sc_b.round_polys.iter().map(|r| [e_of(r[0]), e_of(r[1]), e_of(r[2]), e_of(r[3])]).collect(),
        },
        h0_a,
        h1_a,
        h0_a_proof,
        h1_a_proof,
        h0_b,
        h1_b,
        h0_b_proof,
        h1_b_proof,
    };
    Some((inst, pt_b, LogupCore { m, alpha, g, h, e, sc_a, tau, sc_b }))
}

#[cfg(test)]
// A field_k3 build uses only `Rng` (the a6 test).
#[cfg_attr(feature = "field_k3", allow(dead_code, unused_imports))]
pub(crate) mod testkit {
    //! Test oracles and inputs, shared with the device test (`tests/a2c.rs`).
    use super::*;
    use crate::committed_cast_lean::{build_witness, slot_tag, Alphabet, LeanParams, L_A, L_Q};
    use crate::goldilocks::{Goldilocks as B, Ext as E};

    pub(crate) fn c(x: B) -> u64 {
        crate::spec_gl::to_u64(x)
    }
    pub(crate) fn b(x: u64) -> B {
        crate::spec_gl::from_u64(x)
    }
    #[cfg(not(feature = "field_k3"))]
    pub(crate) fn ce(x: E) -> Ext {
        [c(x.c0), c(x.c1)]
    }
    #[cfg(not(feature = "field_k3"))]
    pub(crate) fn ext(c0: u64, c1: u64) -> E {
        E::new(b(c0), b(c1))
    }

    /// Literal transcription of the pin's private `lookup_wvals`
    /// (`src/committed_cast_lean.rs`, Decision 3 asks for `pub(crate)`).
    pub(crate) fn pin_lookup_wvals(cols: &[Vec<B>], lambda: B, mu: B, sl: &[Slot], widths: &[u32], n: usize) -> Vec<B> {
        let mut wvals: Vec<B> = Vec::with_capacity(sl.len() * n);
        for &s in sl {
            let tag = mu * B::from(slot_tag(widths, s));
            match s {
                Slot::Fold => {
                    for i in 0..n {
                        wvals.push(cols[L_A][i] + lambda * cols[L_Q][i]);
                    }
                }
                Slot::Range(c, _) => {
                    for i in 0..n {
                        wvals.push(cols[c][i] + tag);
                    }
                }
                Slot::Pad(_) => {
                    for _ in 0..n {
                        wvals.push(tag);
                    }
                }
            }
        }
        wvals
    }

    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub(crate) fn field(&mut self) -> u64 {
            self.next() % P
        }
    }

    pub(crate) fn params() -> Vec<(&'static str, LeanParams)> {
        let fp8 = |f: u32, r: u32, bw: bool| LeanParams { frac_bits: f, range_bits: r, bound_w: bw, alphabet: Alphabet::Fp8 };
        let bf16 = |f: u32, r: u32, bw: bool| LeanParams { frac_bits: f, range_bits: r, bound_w: bw, alphabet: Alphabet::Bf16 };
        vec![
            ("fp8 direct f10 r16", fp8(10, 16, false)),
            ("fp8 limbed f20 r16", fp8(20, 16, false)),
            ("fp8 site f10", crate::committed_cast_lean::site_params(10)),
            ("fp8 site f20", crate::committed_cast_lean::site_params(20)),
            ("fp8 site f40", crate::committed_cast_lean::site_params(40)),
            ("fp8 site f41", crate::committed_cast_lean::site_params(41)),
            ("fp8 site f53", crate::committed_cast_lean::site_params(53)),
            ("bf16 f10 r16", bf16(10, 16, false)),
            ("bf16 site f20", crate::committed_cast_lean::site_params_of::<crate::bf16::Bf16>(20)),
            ("bf16 site f0", crate::committed_cast_lean::site_params_of::<crate::bf16::Bf16>(0)),
        ]
    }

    pub(crate) fn special(i: usize, r: &mut Rng) -> u64 {
        match i % 7 {
            0 => 0,
            1 => P - 1,
            2 => 1,
            3 => 1 << 32,
            _ => r.field(),
        }
    }

    pub(crate) fn honest_cols(p: &LeanParams, n: usize, r: &mut Rng) -> Option<Vec<Vec<B>>> {
        let f = p.frac_bits;
        let max_mag: u64 = 1u64 << (f + 6).min(60);
        let mut sgn = Vec::with_capacity(n);
        let mut mag = Vec::with_capacity(n);
        for i in 0..n {
            sgn.push(r.next() & 1 == 1);
            mag.push(match i % 5 {
                0 => 0,
                1 => 1,
                _ => r.next() % max_mag,
            });
        }
        let wide: Vec<B> = (0..n).map(|i| crate::wide::fixed_point_to_field::<B>(sgn[i], mag[i], f)).collect();
        use crate::dyadic::Dyadic;
        let wit = match p.alphabet {
            Alphabet::Fp8 => {
                let out: Vec<crate::fp8::Fp8> = (0..n)
                    .map(|i| <crate::fp8::Fp8 as Dyadic>::quantize_dyadic(sgn[i], mag[i], -(f as i32)))
                    .collect();
                build_witness(&wide, &out, p)?
            }
            Alphabet::Bf16 => {
                let out: Vec<crate::bf16::Bf16> = (0..n)
                    .map(|i| <crate::bf16::Bf16 as Dyadic>::quantize_dyadic(sgn[i], mag[i], -(f as i32)))
                    .collect();
                build_witness(&wide, &out, p)?
            }
        };
        Some(wit.cols)
    }

    #[cfg(not(feature = "field_k3"))]
    pub(crate) fn rand_ext(r: &mut Rng, wide: bool) -> E {
        ext(r.field(), if wide { r.field() } else { 0 })
    }

}

// The mult and LogUp models are GF(p^2) only (`Ext = [u64; 2]`).
#[cfg(all(test, not(feature = "field_k3")))]
mod tests {
    use super::testkit::*;
    use super::*;
    use crate::committed_cast_lean::{active_slots, merged_table_active, slots};
    use crate::goldilocks::{Goldilocks as B, Ext as E};
    use zkml_reduction::committed_cast_logup::multiplicities_ext;

    fn check_wvals(tag: &str, cols: &[Vec<B>], lambda: B, mu: B, sl: &[Slot], widths: &[u32], n: usize) -> usize {
        let want: Vec<u64> = pin_lookup_wvals(cols, lambda, mu, sl, widths, n).into_iter().map(c).collect();
        let cu: Vec<Vec<u64>> = cols.iter().map(|v| v.iter().map(|&x| c(x)).collect()).collect();
        let got = wvals_model(&cu, c(lambda), c(mu), sl, widths, n).expect("model refused a pin input");
        assert_eq!(got.len(), want.len(), "{tag}: length");
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{tag}: element {k}");
        }
        1
    }

    #[test]
    fn wvals_model_equals_the_pin_on_random_columns() {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        let mut cases = 0;
        let hand = (
            vec![Slot::Fold, Slot::Range(0, 16), Slot::Pad(16), Slot::Range(1, 8), Slot::Pad(8), Slot::Range(2, 16)],
            vec![16u32, 8],
        );
        let mut lists: Vec<(String, Vec<Slot>, Vec<u32>)> = vec![("hand".into(), hand.0, hand.1)];
        for (name, p) in params() {
            if !p.supported() {
                continue;
            }
            let (s, w) = slots(&p);
            lists.push((name.into(), s, w));
        }
        for (name, sl, widths) in &lists {
            let n_cols = sl.iter().map(|s| if let Slot::Range(c, _) = s { *c + 1 } else { 3 }).max().unwrap_or(3).max(3);
            for n in [2usize, 32, 4096] {
                for (li, (lambda, mu)) in
                    [(0, 0), (1, 1), (P - 1, P - 1), (r.field(), r.field()), (0, r.field()), (r.field(), 1)]
                        .into_iter()
                        .enumerate()
                {
                    let cols: Vec<Vec<B>> =
                        (0..n_cols).map(|_| (0..n).map(|i| b(special(i, &mut r))).collect()).collect();
                    let tag = format!("{name} n={n} ls={li}");
                    cases += check_wvals(&tag, &cols, b(lambda), b(mu), sl, widths, n);
                }
            }
        }
        eprintln!("[A2C-GK-MODEL] wvals random cases={cases}");
        assert!(cases >= 60);
    }

    /// Honest columns from the pin's `build_witness`: the model equals the pin,
    /// and every value is in the pin's merged table (the lookup holds).
    #[test]
    fn wvals_model_equals_the_pin_on_honest_columns() {
        let mut r = Rng(0x1234_5678_9ABC_DEF1);
        let mut cases = 0;
        let mut built = 0;
        for (name, p) in params() {
            if !p.supported() {
                continue;
            }
            for n in [2usize, 32, 4096] {
                let Some(cols) = honest_cols(&p, n, &mut r) else { continue };
                built += 1;
                let (sl, widths) = active_slots(&p);
                let (lambda, mu) = (b(r.field()), b(r.field()));
                cases += check_wvals(&format!("honest {name} n={n}"), &cols, lambda, mu, &sl, &widths, n);
                let cu: Vec<Vec<u64>> = cols.iter().map(|v| v.iter().map(|&x| c(x)).collect()).collect();
                let wv = wvals_model(&cu, c(lambda), c(mu), &sl, &widths, n).unwrap();
                let table = merged_table_active(&p, lambda, mu, &sl, &widths);
                let we: Vec<E> = wv.iter().map(|&x| ext(x, 0)).collect();
                let te: Vec<E> = table.iter().map(|&x| crate::goldilocks::lift(x)).collect();
                assert!(multiplicities_ext(&we, &te).is_some(), "honest {name} n={n}: a value is off-table");
            }
        }
        eprintln!("[A2C-GK-MODEL] wvals honest cases={cases} built={built}");
        assert!(built >= 10, "too few honest witnesses built: {built}");
    }

    /// The mutation slot lists `mutf(0)`, `mutf(1)` (test-support only).
    #[test]
    fn wvals_model_follows_the_mutated_slot_lists() {
        use zkml_reduction::committed_cast_lean::{MUT_DROP_ALPHABET, MUT_DROP_RANGE};
        let mut r = Rng(77);
        let p = crate::committed_cast_lean::site_params(20);
        let n = 32;
        let mut cases = 0;
        for which in 0..2 {
            let cell = if which == 0 { &MUT_DROP_RANGE } else { &MUT_DROP_ALPHABET };
            cell.with(|x| x.set(true));
            let (sl, widths) = active_slots(&p);
            cell.with(|x| x.set(false));
            assert_ne!(sl, slots(&p).0, "mutf({which}) did not change the slot list");
            let n_cols = crate::committed_cast_lean::layout(&p).n_cols;
            let cols: Vec<Vec<B>> = (0..n_cols).map(|_| (0..n).map(|i| b(special(i, &mut r))).collect()).collect();
            cases += check_wvals(&format!("mutf({which})"), &cols, b(r.field()), b(r.field()), &sl, &widths, n);
        }
        assert_eq!(cases, 2);
    }

    #[test]
    fn wvals_model_refuses_an_unregistered_width() {
        let cols = vec![vec![0u64; 4]; 4];
        assert!(wvals_model(&cols, 1, 1, &[Slot::Range(3, 9)], &[8], 4).is_none());
        assert!(wvals_model(&cols, 1, 1, &[Slot::Range(9, 8)], &[8], 4).is_none());
    }

    fn check_mult(tag: &str, w: &[E], t: &[E]) -> usize {
        let want = multiplicities_ext(w, t);
        let wc: Vec<Ext> = w.iter().map(|&x| ce(x)).collect();
        let tc: Vec<Ext> = t.iter().map(|&x| ce(x)).collect();
        let got = mult_model(&wc, &tc);
        assert_eq!(got.is_some(), want.is_some(), "{tag}: refusal differs");
        if let (Some(g), Some(wm)) = (got, want) {
            assert_eq!(g.len(), wm.len(), "{tag}: length");
            for (j, (a, bb)) in g.iter().zip(&wm).enumerate() {
                assert_eq!(a, bb, "{tag}: position {j}");
            }
        }
        1
    }

    /// The 7.2 multiplicity edges against the pin's `multiplicities_ext`.
    #[test]
    fn mult_model_equals_the_pin_on_the_edges() {
        let mut r = Rng(0xDEAD_BEEF_1234_5678);
        let mut cases = 0;
        // duplicates at 2 and 3 positions: last wins
        let t: Vec<E> = vec![ext(5, 0), ext(7, 0), ext(5, 0), ext(9, 1), ext(7, 0), ext(7, 0)];
        let w: Vec<E> = vec![ext(5, 0), ext(7, 0), ext(7, 0), ext(9, 1), ext(5, 0)];
        cases += check_mult("dup last wins", &w, &t);
        // table of length 1, non-power-of-two table
        cases += check_mult("table len 1", &[ext(3, 4); 8], &[ext(3, 4)]);
        let t5: Vec<E> = (0..5).map(|i| ext(i, 0)).collect();
        cases += check_mult("table len 5", &(0..16).map(|i| ext(i % 5, 0)).collect::<Vec<_>>(), &t5);
        // out-of-table at index 0 and at the last index
        let tt: Vec<E> = (0..16).map(|i| ext(i, 0)).collect();
        let mut w0: Vec<E> = (0..16).map(|i| ext(i % 16, 0)).collect();
        w0[0] = ext(99, 0);
        cases += check_mult("off-table first", &w0, &tt);
        let mut wl: Vec<E> = (0..16).map(|i| ext(i % 16, 0)).collect();
        wl[15] = ext(99, 0);
        cases += check_mult("off-table last", &wl, &tt);
        // keys that differ only in c1
        let tc1 = vec![ext(1, 0), ext(1, 1), ext(1, P - 1)];
        cases += check_mult("c1 only", &[ext(1, 1), ext(1, 1), ext(1, P - 1), ext(1, 0)], &tc1);
        cases += check_mult("c1 off", &[ext(1, 2)], &tc1);
        // keys 0 and p-1 in each limb
        let tz = vec![ext(0, 0), ext(P - 1, 0), ext(0, P - 1), ext(P - 1, P - 1)];
        cases += check_mult("0 and p-1", &[ext(P - 1, P - 1), ext(0, 0), ext(0, P - 1), ext(P - 1, 0), ext(0, 0)], &tz);
        // every bucket hit once; all equal (hot key)
        let t1k: Vec<E> = (0..1024).map(|_| rand_ext(&mut r, true)).collect();
        cases += check_mult("each once", &t1k, &t1k);
        cases += check_mult("hot key", &vec![t1k[17]; 4096], &t1k);
        eprintln!("[A2C-GK-MODEL] mult edge cases={cases}");
        assert_eq!(cases, 10);
    }

    /// The pin's 3 host shapes (`count_into`): one answer from the model.
    #[test]
    fn mult_model_equals_the_pin_on_all_three_host_shapes() {
        let mut r = Rng(42);
        let mut cases = 0;
        for (tag, t_len, w_len, dups) in [
            ("hist 2^10", 1usize << 10, 1usize << 12, true),
            ("probe 2^19 w>t", 1 << 19, 1 << 20, true),
            ("witness 2^19 w<t", 1 << 19, 1 << 12, true),
            ("witness 2^19 w<t, wide, no dups", 1 << 19, 1 << 14, false),
        ] {
            let mut t: Vec<E> = (0..t_len).map(|_| rand_ext(&mut r, !dups)).collect();
            if dups {
                for k in 0..64 {
                    let a = (r.next() as usize) % t_len;
                    let bb = (r.next() as usize) % t_len;
                    t[bb] = t[a];
                    let _ = k;
                }
            }
            let w: Vec<E> = (0..w_len).map(|_| t[(r.next() as usize) % t_len]).collect();
            cases += check_mult(tag, &w, &t);
            let mut wbad = w.clone();
            wbad[w_len / 2] = ext(P - 2, P - 3);
            cases += check_mult(&format!("{tag} off-table"), &wbad, &t);
        }
        eprintln!("[A2C-GK-MODEL] mult shape cases={cases}");
        assert_eq!(cases, 8);
    }

    /// The real cast table: the model counts the honest `wvals` as the pin does.
    #[test]
    fn mult_model_equals_the_pin_on_honest_cast_lookups() {
        let mut r = Rng(5);
        let mut cases = 0;
        for (name, p) in params() {
            if !p.supported() {
                continue;
            }
            let n = 1024;
            let Some(cols) = honest_cols(&p, n, &mut r) else { continue };
            let (sl, widths) = active_slots(&p);
            let (lambda, mu) = (b(r.field()), b(r.field()));
            let cu: Vec<Vec<u64>> = cols.iter().map(|v| v.iter().map(|&x| c(x)).collect()).collect();
            let wv = wvals_model(&cu, c(lambda), c(mu), &sl, &widths, n).unwrap();
            let table = merged_table_active(&p, lambda, mu, &sl, &widths);
            let we: Vec<E> = wv.iter().map(|&x| ext(x, 0)).collect();
            let te: Vec<E> = table.iter().map(|&x| crate::goldilocks::lift(x)).collect();
            cases += check_mult(&format!("honest {name}"), &we, &te);
        }
        eprintln!("[A2C-GK-MODEL] mult honest cases={cases}");
        assert!(cases >= 8);
    }

    // ---- phase 3: the MLP gate LogUp ----

    use crate::committed_cast::prove_logup_virtual_ext_hiding;
    use crate::hash_pcs::LigeroPcs;
    use crate::transcript::Transcript;
    use zkml_reduction::committed_cast_logup::LogupInstVirtual;

    fn tr(seed: u64) -> Transcript {
        let mut t = Transcript::new(b"l11-logup-gk");
        t.absorb_u64s(&[seed]);
        t
    }
    const PCS: LigeroPcs = LigeroPcs { queries: 40 };
    /// `hide` needs the shipped `T`: below it `pad_len` is 0 and nothing hides.
    fn pcs_for(hide: bool) -> LigeroPcs {
        if hide { LigeroPcs::shipped() } else { PCS }
    }

    fn same_inst(tag: &str, a: &LogupInstVirtual, b: &LogupInstVirtual, hide: bool) {
        assert_eq!(a.multiplicities, b.multiplicities, "{tag}: m");
        assert_eq!((a.h0_comm.hide, a.h1_comm.hide), (b.h0_comm.hide, b.h1_comm.hide), "{tag}: hide");
        assert_eq!(a.sc_a.round_polys.len(), b.sc_a.round_polys.len(), "{tag}: sc_a rounds");
        assert_eq!(a.sc_b.round_polys.len(), b.sc_b.round_polys.len(), "{tag}: sc_b rounds");
        if hide {
            // fresh pads: roots and everything after them differ; both verify
            return;
        }
        assert_eq!(a.h0_comm.root, b.h0_comm.root, "{tag}: h0 root");
        assert_eq!(a.h1_comm.root, b.h1_comm.root, "{tag}: h1 root");
        assert_eq!(a.sc_a.round_polys, b.sc_a.round_polys, "{tag}: sc_a");
        assert_eq!(a.sc_b.round_polys, b.sc_b.round_polys, "{tag}: sc_b");
        assert_eq!([a.h0_a, a.h1_a, a.h0_b, a.h1_b], [b.h0_a, b.h1_a, b.h0_b, b.h1_b], "{tag}: opened values");
        let pa = [&a.h0_a_proof, &a.h1_a_proof, &a.h0_b_proof, &a.h1_b_proof];
        let pb = [&b.h0_a_proof, &b.h1_a_proof, &b.h0_b_proof, &b.h1_b_proof];
        for (k, (x, y)) in pa.iter().zip(pb).enumerate() {
            let masked = x.mask_parts().0.is_some();
            assert_eq!(masked, y.mask_parts().0.is_some(), "{tag}: proof {k} mask presence");
            assert!(hide || !masked, "{tag}: proof {k} masked with hide off");
            if !masked {
                assert_eq!(x.v(), y.v(), "{tag}: proof {k} v");
                assert_eq!(x.cols(), y.cols(), "{tag}: proof {k} cols");
            }
        }
    }

    /// Pin vs model from the same transcript state. Returns `e`, or `None` for
    /// a refusal (digest unchanged on both sides).
    fn check_logup(tag: &str, seed: u64, w: &[E], table: &[E], hide: bool) -> Option<usize> {
        let (mut tp, mut tm) = (tr(seed), tr(seed));
        let pcs = pcs_for(hide);
        let want = prove_logup_virtual_ext_hiding(w, table, &pcs, &mut tp, hide);
        let got = logup_model(w, table, &pcs, &mut tm, hide);
        assert_eq!(want.is_some(), got.is_some(), "{tag}: refusal differs");
        let (Some((wi, wpt)), Some((gi, gpt, core))) = (want, got) else {
            assert_eq!(tp.digest(), tr(seed).digest(), "{tag}: pin refusal moved the transcript");
            assert_eq!(tm.digest(), tr(seed).digest(), "{tag}: model refusal moved the transcript");
            return None;
        };
        same_inst(tag, &wi, &gi, hide);
        assert_eq!(core.sc_b.sum, [1, 0], "{tag}: well-formedness sum");
        if !hide {
            assert_eq!(wpt, gpt, "{tag}: pt_b");
            assert_eq!(tp.digest(), tm.digest(), "{tag}: digest after");
        }
        let n = w.len().trailing_zeros() as usize;
        for (side, inst, pt) in [("pin", &wi, &wpt), ("model", &gi, &gpt)] {
            let v = zkml_reduction::committed_cast_logup::verify_logup_virtual_ext_hiding(
                table, n, &pcs, &mut tr(seed), inst, hide,
            );
            let (vp, wv) = v.unwrap_or_else(|| panic!("{tag}: the verifier refused the {side} instance"));
            assert_eq!(&vp, pt, "{tag}: {side} verifier point");
            let eq = crate::gpu1to1::model::a6::eq_model(&vp.iter().map(|&x| ce(x)).collect::<Vec<_>>());
            let want = w.iter().zip(&eq).fold([0u64, 0], |acc, (&x, &q)| eadd(acc, emul(ce(x), q)));
            assert_eq!(ce(wv), want, "{tag}: {side} w(pt_b)");
        }
        Some(core.e)
    }

    fn rows(r: &mut Rng, k: usize, wide: bool) -> Vec<E> {
        (0..k).map(|_| rand_ext(r, wide)).collect()
    }
    fn draw(r: &mut Rng, t: &[E], n: usize) -> Vec<E> {
        (0..1usize << n).map(|_| t[(r.next() as usize) % t.len()]).collect()
    }
    /// The pin's `alpha` for `(w, table)` from `tr(seed)` (the table's contents
    /// are not absorbed, only its shape and `m`).
    fn alpha_for(seed: u64, w: &[E], table: &[E]) -> E {
        let mut t = tr(seed);
        let m = multiplicities_ext(w, table).unwrap();
        zkml_reduction::committed_cast_logup::absorb_logup_public_ext(&mut t, table, &m);
        crate::goldilocks::challenge_goldilocks2(&mut t)
    }

    #[test]
    fn logup_model_equals_the_pin_hide_off() {
        let mut r = Rng(0x10C0_FFEE);
        let mut cases = 0;
        for (k, n) in [1usize, 2, 5, 12].into_iter().enumerate() {
            let one = vec![rand_ext(&mut r, true)];
            check_logup(&format!("1 row n={n}"), 100 + k as u64, &vec![one[0]; 1 << n], &one, false).unwrap();
            let t255 = rows(&mut r, 255, true);
            check_logup(&format!("255 rows n={n}"), 200 + k as u64, &draw(&mut r, &t255, n), &t255, false).unwrap();
            let base = rows(&mut r, 255, false);
            check_logup(&format!("255 base rows n={n}"), 300 + k as u64, &draw(&mut r, &base, n), &base, false).unwrap();
            cases += 3;
        }
        for n in [8usize, 12] {
            let t = rows(&mut r, 255, true);
            let w: Vec<E> = (0..1usize << n).map(|i| t[i % 255]).collect();
            check_logup(&format!("every row n={n}"), 400 + n as u64, &w, &t, false).unwrap();
            let hot = vec![t[254]; 1 << n];
            check_logup(&format!("all equal n={n}"), 500 + n as u64, &hot, &t, false).unwrap();
            cases += 2;
        }
        // duplicate rows: last wins in m, the other copy has m = 0
        let mut t = rows(&mut r, 32, true);
        t[20] = t[3];
        t[31] = t[3];
        check_logup("dup rows", 600, &draw(&mut r, &t, 6), &t, false).unwrap();
        // 0 and p-1 limbs in the table and the witness
        let tz = vec![ext(0, 0), ext(P - 1, 0), ext(0, P - 1), ext(P - 1, P - 1), ext(1, 0)];
        check_logup("0 and p-1", 601, &draw(&mut r, &tz, 5), &tz, false).unwrap();
        cases += 2;
        eprintln!("[A2C-GK-MODEL] logup hide-off cases={cases}");
        assert_eq!(cases, 18);
    }

    #[test]
    fn logup_model_refuses_where_the_pin_refuses() {
        let mut r = Rng(0xBAD_10C);
        let t = rows(&mut r, 16, true);
        let mut cases = 0;
        let mut w0 = draw(&mut r, &t, 5);
        w0[0] = ext(P - 2, 5);
        assert!(check_logup("off-table first", 1, &w0, &t, false).is_none());
        let mut wl = draw(&mut r, &t, 5);
        wl[31] = ext(3, P - 3);
        assert!(check_logup("off-table last", 2, &wl, &t, false).is_none());
        assert!(check_logup("off-table hide", 3, &wl, &t, true).is_none());
        let w6: Vec<E> = (0..6).map(|i| t[i]).collect();
        assert!(check_logup("non-pow2 w", 4, &w6, &t, false).is_none());
        cases += 4;
        // alpha equal to a row with m = 0: rhs_sum skips it, both prove
        let w = draw(&mut r, &t[..8], 5);
        let mut ta = t.clone();
        ta[12] = alpha_for(5, &w, &t);
        check_logup("alpha = zero-m row", 5, &w, &ta, false).unwrap();
        cases += 1;
        // alpha equal to a hit row: a zero in g, the pin panics, so does the model
        let mut w = draw(&mut r, &t[..8], 5);
        w[7] = t[10];
        w[19] = t[10];
        let a = alpha_for(6, &w, &t);
        let mut tz = t.clone();
        tz[10] = a;
        w[7] = a;
        w[19] = a;
        let pin = std::panic::catch_unwind(|| prove_logup_virtual_ext_hiding(&w, &tz, &PCS, &mut tr(6), false).is_some());
        let model = std::panic::catch_unwind(|| logup_model(&w, &tz, &PCS, &mut tr(6), false).is_some());
        assert!(pin.is_err() && model.is_err(), "zero in g: pin {:?} model {:?}", pin.is_err(), model.is_err());
        cases += 1;
        eprintln!("[A2C-GK-MODEL] logup refusal cases={cases}");
        assert_eq!(cases, 6);
    }

    /// `hide` true: fresh pads and masks, so the roots differ; both sides must
    /// verify and agree on `m`, the hide flags and the round counts.
    #[test]
    fn logup_model_equals_the_pin_hide_on() {
        let mut r = Rng(0x41DE);
        let (mut cases, mut e_pos, mut e_zero) = (0, 0, 0);
        for n in [1usize, 2, 5, 12] {
            let t = rows(&mut r, 255, true);
            let e = check_logup(&format!("hide n={n}"), 700 + n as u64, &draw(&mut r, &t, n), &t, true).unwrap();
            if e > 0 { e_pos += 1 } else { e_zero += 1 }
            cases += 1;
        }
        let e = check_logup("hide-off e", 799, &draw(&mut r, &[ext(4, 4)], 3), &[ext(4, 4)], false).unwrap();
        assert_eq!(e, 0);
        e_zero += 1;
        cases += 1;
        eprintln!("[A2C-GK-MODEL] logup hide-on cases={cases} e>0={e_pos} e=0={e_zero}");
        assert!(e_pos >= 1 && e_zero >= 1);
    }

    #[test]
    fn logup_kernel_models_equal_the_pin_helpers() {
        use zkml_reduction::committed_cast_logup::{batch_inverse, rhs_sum_ext};
        let mut r = Rng(0x1A7E);
        let mut cases = 0;
        for len in [1usize, 2, 7, 1000, 5000] {
            let v = rows(&mut r, len, len % 2 == 0);
            let want: Vec<Ext> = batch_inverse(&v).unwrap().into_iter().map(ce).collect();
            let vc: Vec<Ext> = v.iter().map(|&x| ce(x)).collect();
            assert_eq!(batch_inverse_model(&vc).unwrap(), want, "inverse len {len}");
            let mut vz = vc.clone();
            vz[len / 2] = [0, 0];
            assert!(batch_inverse_model(&vz).is_none());
            let mut ez = v.clone();
            ez[len / 2] = ext(0, 0);
            assert!(batch_inverse(&ez).is_none());
            let m: Vec<u64> = (0..len).map(|j| if j % 3 == 0 { 0 } else { r.next() % 1000 }).collect();
            let alpha = rand_ext(&mut r, true);
            assert_eq!(rhs_sum_model(ce(alpha), &vc, &m), rhs_sum_ext(alpha, &v, &m).map(ce), "rhs len {len}");
            cases += 1;
        }
        eprintln!("[A2C-GK-MODEL] logup helper cases={cases}");
        assert_eq!(cases, 5);
    }
}
