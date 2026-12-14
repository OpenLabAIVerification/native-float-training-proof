//! Bounded private one-head original CPU attention forward and backward.
//!
//! This is the original FIELD/fixed-point recipe: FP8 operand casts, public
//! RoPE tables, causal-mask wide-exp digit/rescale chain, exact requant with
//! nearest ties toward zero, BF16 residual cast, and the original straight-
//! through adjoint. The forward's quotient is NOT replaced with rounded P*V:
//! head-domain AV/D and legacy U-domain (AV*Wo)/D are distinguished explicitly.
//! Backward uses the separately rounded normalized P at 16 fractional bits.
//!
//! RMSNorm and its VJP are adjoining relations: `normed` and `grad_normed` are
//! the wide boundaries those proofs must connect. The residual contributes
//! grad_x2 directly to the final input gradient in the enclosing compiler.
//! Public scales must be approved fixed metadata, not disclosed adaptive secret
//! statistics. This module does not prove generic adaptive scale selection or
//! stock GPU floating-point agreement. Source signed integers are strictly
//! bounded; expanded quotient numerators <2^59 and q<2^36 keep every integer
//! relation below the Goldilocks modulus. Out-of-domain values are refused.
use super::arithmetic::{Circuit, Linear, Wire};
use crate::goldilocks::Goldilocks as B;
use crate::private_training::numeric_circuit::{self as numeric, CastProfile, Format};
use crate::rope::{RopeConfig, RopeTableFormat};
use crate::stark::{layer_ext, requant_ext::round_div_i128};
use crate::wide;
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::{Field, One, PrimeField, Zero};

/// Original CPU attention backward probability grid (`stark::attn::faithful_ext::ATTN_P_FRAC`).
/// Distinct from both the 20-bit exp numerator scale and 20-bit LM-head probabilities.
pub const BACKWARD_PROBABILITY_FRAC: u32 = 16;

pub const ROLES: [&str; 13] = [
    "attention-input",
    "attention-normalized",
    "attention-output",
    "attention-output-gradient",
    "attention-normalized-gradient",
    "attention-wq",
    "attention-wk",
    "attention-wv",
    "attention-wo",
    "attention-grad-wq",
    "attention-grad-wk",
    "attention-grad-wv",
    "attention-grad-wo",
];
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub sequence: usize,
    pub features: usize,
    pub n1_frac: u32,
    pub rope_out_frac: u32,
    pub v_pre_frac: u32,
    pub requant_frac: u32,
    pub attn_frac: u32,
    pub head_domain: bool,
    pub rope: RopeConfig,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Length,
    Domain,
    Numeric,
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    /// Actual constrained forward-leaf wires, not independently allocated copies.
    /// An enclosing numeric profile can authenticate these before conversion.
    pub forward_anchors: Vec<(String, Vec<Wire>)>,
}
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        // Explicitly bounded first correctness case; shape extensions need new
        // checked integer and witness budgets, not an unchecked allocation.
        if self.sequence != 4
            || self.features != 4
            || [
                self.n1_frac,
                self.rope_out_frac,
                self.v_pre_frac,
                self.requant_frac,
                self.attn_frac,
            ]
            .iter()
            .any(|&f| f > 40)
            || self.rope.n_seq_vars != 2
            || self.rope.n_dim_vars != 2
            || self.rope.q_base != 0
            || self.rope.theta_base.to_bits() != 10000f64.to_bits()
            || self.rope.llama3_scaling.is_some()
            || self.rope.table_format != RopeTableFormat::Fp8
            || (!self.head_domain && self.requant_frac != self.attn_frac)
            || (self.head_domain && self.attn_frac < self.requant_frac)
        {
            return Err(Error::Profile);
        }
        Ok(())
    }
    pub fn lengths(&self) -> Result<Vec<usize>, Error> {
        self.validate()?;
        Ok(vec![16; ROLES.len()])
    }
    pub fn exp_config(&self) -> Result<WideExpConfig, Error> {
        self.validate()?;
        Ok(layer_ext::attn_exp_cfg(2))
    }
}
struct Builder {
    circuit: Circuit,
}
fn signed(value: i128) -> B {
    if value < 0 {
        -B::from(value.unsigned_abs() as u64)
    } else {
        B::from(value as u64)
    }
}
fn decode(value: B, frac: u32, bits: u32) -> Result<i128, Error> {
    let (sign, m) = wide::decompose_exact_dyadic(value, frac, bits).ok_or(Error::Domain)?;
    Ok(if sign { -(m as i128) } else { m as i128 })
}
impl Builder {
    fn new() -> Self {
        let mut b = Self {
            circuit: Circuit::new(),
        };
        b.zero(vec![(1, B::one())]);
        b
    }
    fn value(&self, w: Wire) -> B {
        self.circuit.witness[w]
    }
    fn integer(&self, w: Wire) -> u64 {
        self.value(w).into_bigint().as_ref()[0]
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.circuit.alloc(v)
    }
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.circuit.assert_product(a, b, c)
    }
    fn zero(&mut self, a: Linear) {
        self.circuit.assert_zero(a)
    }
    fn equal(&mut self, a: Wire, b: Wire) {
        self.zero(vec![(a, B::one()), (b, -B::one())])
    }
    fn constant(&mut self, v: u64) -> Wire {
        let w = self.alloc(B::from(v));
        self.zero(vec![(w, B::one()), (0, -B::from(v))]);
        w
    }
    fn bit(&mut self, v: bool) -> Wire {
        let w = self.alloc(B::from(u64::from(v)));
        self.gate(
            vec![(w, B::one())],
            vec![(w, B::one()), (0, -B::one())],
            vec![],
        );
        w
    }
    fn range(&mut self, v: u64, n: usize) -> (Wire, Vec<Wire>) {
        assert!(n < 63);
        let w = self.alloc(B::from(v));
        let mut eq = vec![(w, -B::one())];
        let mut bits = Vec::new();
        for j in 0..n {
            let bit = self.bit((v >> j) & 1 != 0);
            bits.push(bit);
            eq.push((bit, B::from(1u64 << j)));
        }
        self.zero(eq);
        (w, bits)
    }
    fn power_bound(&mut self, v: u64, n: usize) -> Wire {
        let (w, b) = self.range(v, n + 1);
        self.gate(
            vec![(b[n], B::one())],
            b[..n].iter().map(|&w| (w, B::one())).collect(),
            vec![],
        );
        w
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        let w = self.alloc(self.value(a) * self.value(b));
        self.gate(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(w, B::one())],
        );
        w
    }
    fn linear(&mut self, terms: Linear) -> Wire {
        let value = terms.iter().map(|&(w, c)| self.value(w) * c).sum();
        let out = self.alloc(value);
        let mut eq = terms;
        eq.push((out, -B::one()));
        self.zero(eq);
        out
    }
    fn signed_scaled(
        &mut self,
        input: Wire,
        frac: u32,
        bits: usize,
    ) -> Result<(Wire, Wire, i128), Error> {
        let n = decode(self.value(input), frac, bits as u32)?;
        let sign = self.bit(n < 0);
        let mag = self.range(n.unsigned_abs() as u64, bits).0;
        self.gate(
            vec![(0, B::one()), (sign, -B::from(2u64))],
            vec![(mag, B::one())],
            vec![(input, wide::pow2::<B>(frac as i32))],
        );
        Ok((sign, mag, n))
    }
    fn zero_indicator(&mut self, x: Wire) -> Wire {
        let z = self.bit(self.value(x).is_zero());
        let inv = self.alloc(self.value(x).inverse().unwrap_or(B::zero()));
        self.gate(
            vec![(x, B::one())],
            vec![(inv, B::one())],
            vec![(0, B::one()), (z, -B::one())],
        );
        self.gate(vec![(x, B::one())], vec![(z, B::one())], vec![]);
        z
    }
    fn matmul(
        &mut self,
        a: &[Wire],
        b: &[Wire],
        m: usize,
        k: usize,
        n: usize,
        ta: bool,
        tb: bool,
    ) -> Vec<Wire> {
        let mut out = Vec::new();
        for i in 0..m {
            for j in 0..n {
                let mut terms = Vec::new();
                for q in 0..k {
                    let ai = if ta { q * m + i } else { i * k + q };
                    let bi = if tb { j * k + q } else { q * n + j };
                    let p = self.mul(a[ai], b[bi]);
                    terms.push((p, B::one()));
                }
                out.push(self.linear(terms));
            }
        }
        out
    }
    fn rope(&mut self, x: &[Wire], cos: &[B], sin: &[B], transpose: bool) -> Vec<Wire> {
        (0..x.len())
            .map(|j| {
                self.linear(vec![
                    (x[j], cos[j]),
                    (x[j ^ 1], sin[if transpose { j ^ 1 } else { j }]),
                ])
            })
            .collect()
    }
    /// One private mux tree over approved constant digits, not direct host
    /// indexing claimed as a lookup proof. Coefficients depend only on tables.
    fn table(&mut self, index: &[Wire], table: &[u64]) -> Wire {
        let mut level = Vec::new();
        for pair in table.chunks_exact(2) {
            let v = pair[usize::from(!self.value(index[0]).is_zero())];
            let out = self.alloc(B::from(v));
            self.gate(
                vec![(index[0], B::one())],
                vec![(0, B::from(pair[1]) - B::from(pair[0]))],
                vec![(out, B::one()), (0, -B::from(pair[0]))],
            );
            level.push(out);
        }
        for &bit in &index[1..] {
            let mut next = Vec::new();
            for pair in level.chunks_exact(2) {
                let out = self.alloc(self.value(pair[usize::from(!self.value(bit).is_zero())]));
                self.gate(
                    vec![(bit, B::one())],
                    vec![(pair[1], B::one()), (pair[0], -B::one())],
                    vec![(out, B::one()), (pair[0], -B::one())],
                );
                next.push(out);
            }
            level = next;
        }
        level[0]
    }
    fn exp_rows(
        &mut self,
        scaled: &[Wire],
        s: usize,
        cfg: WideExpConfig,
    ) -> Result<(Vec<Wire>, Vec<Wire>), Error> {
        let tables = WideExpTables::<B>::new(cfg);
        let mut exp = Vec::new();
        let mut denominators = Vec::new();
        let out_scale = 1u64 << cfg.out_frac_bits;
        let mut ints = Vec::new();
        let mut scaled_int = Vec::new();
        for &w in scaled {
            let (_, _, n) = self.signed_scaled(w, cfg.frac_bits, 55)?;
            ints.push(n);
            scaled_int.push(self.linear(vec![(w, wide::pow2::<B>(cfg.frac_bits as i32))]));
        }
        for row in 0..s {
            let max = *ints[row * s..row * s + s]
                .iter()
                .max()
                .ok_or(Error::Domain)?;
            let maximum = self.alloc(signed(max));
            self.signed_scaled(maximum, 0, 55)?;
            let mut attained = Vec::new();
            let mut row_exp = Vec::new();
            for column in 0..s {
                let delta = max - ints[row * s + column];
                if !(0..1i128 << 56).contains(&delta) {
                    return Err(Error::Domain);
                }
                let (dw, mut bits) = self.range(delta as u64, 56);
                bits.resize(64, 1);
                self.zero(vec![
                    (dw, B::one()),
                    (maximum, -B::one()),
                    (scaled_int[row * s + column], B::one()),
                ]);
                attained.push(self.zero_indicator(dw));
                let mut acc = self.constant(out_scale);
                for (digit, table) in bits.chunks_exact(8).zip(&tables.int_tables) {
                    let f = self.table(digit, table);
                    let product = self.integer(acc) as u128 * self.integer(f) as u128;
                    let q = self.power_bound(
                        (product >> cfg.out_frac_bits) as u64,
                        cfg.out_frac_bits as usize,
                    );
                    let rem = self
                        .range(
                            (product as u64) & (out_scale - 1),
                            cfg.out_frac_bits as usize,
                        )
                        .0;
                    self.gate(
                        vec![(acc, B::one())],
                        vec![(f, B::one())],
                        vec![(q, B::from(out_scale)), (rem, B::one())],
                    );
                    acc = q;
                }
                row_exp.push(acc);
                exp.push(acc);
            }
            let count = self.linear(attained.iter().map(|&w| (w, B::one())).collect());
            let inv = self.alloc(self.value(count).inverse().unwrap_or(B::zero()));
            self.gate(
                vec![(count, B::one())],
                vec![(inv, B::one())],
                vec![(0, B::one())],
            );
            let sum: u64 = row_exp.iter().map(|&w| self.integer(w)).sum();
            let den = self.range(sum, 23).0;
            let mut eq = row_exp.iter().map(|&w| (w, B::one())).collect::<Vec<_>>();
            eq.push((den, -B::one()));
            self.zero(eq);
            let inv = self.alloc(self.value(den).inverse().unwrap_or(B::zero()));
            self.gate(
                vec![(den, B::one())],
                vec![(inv, B::one())],
                vec![(0, B::one())],
            );
            denominators.push(den);
        }
        Ok((exp, denominators))
    }
    /// q=round_ties_toward_zero(numerator*2^fraction/D), reembedded at fraction.
    /// Sign is private. Apply the positive-magnitude interval -D<2r<=D, so
    /// exact half ties never round away from zero. All products stay <2^60.
    fn divide(&mut self, numerator: Wire, denominator: Wire, fraction: u32) -> Result<Wire, Error> {
        let (sign, n, n_signed) = self.signed_scaled(numerator, fraction, 59)?;
        let d = self.integer(denominator) as i128;
        if d <= 0 || d >= (1i128 << 23) {
            return Err(Error::Domain);
        }
        let q = round_div_i128(n_signed, d);
        if q.unsigned_abs() >= (1u128 << 36) {
            return Err(Error::Domain);
        }
        let qm = self.range(q.unsigned_abs() as u64, 36).0;
        let output = self.alloc(signed(q) * wide::pow2::<B>(-(fraction as i32)));
        self.gate(
            vec![(0, B::one()), (sign, -B::from(2u64))],
            vec![(qm, B::one())],
            vec![(output, wide::pow2::<B>(fraction as i32))],
        );
        let qd = self.mul(qm, denominator);
        let residual = 2 * (n_signed.unsigned_abs() as i128 - (q.unsigned_abs() as i128) * d);
        let lo = self
            .range(u64::try_from(residual + d - 1).unwrap_or(0), 25)
            .0;
        let hi = self.range(u64::try_from(d - residual).unwrap_or(0), 25).0;
        self.zero(vec![
            (lo, B::one()),
            (n, -B::from(2u64)),
            (qd, B::from(2u64)),
            (denominator, -B::one()),
            (0, B::one()),
        ]);
        self.zero(vec![
            (hi, B::one()),
            (denominator, -B::one()),
            (n, B::from(2u64)),
            (qd, -B::from(2u64)),
        ]);
        Ok(output)
    }
    /// Merge the numeric compiler by IDENTIFYING boundary wires. No private
    /// value is copied into a public coefficient and no unconstrained host cast
    /// is accepted. Every internal gate is retained with its mapped wire IDs.
    fn cast(&mut self, input: &[Wire], format: Format, frac: u32) -> Result<Vec<Wire>, Error> {
        let values = input.iter().map(|&w| self.value(w)).collect::<Vec<_>>();
        let profile = CastProfile {
            format,
            source_frac: frac,
            target_frac: frac,
        };
        let outputs = numeric::cast_values(&profile, &values).map_err(|_| Error::Numeric)?;
        let out = outputs.iter().map(|&v| self.alloc(v)).collect::<Vec<_>>();
        let compiled =
            numeric::compile_cast(&profile, &values, &outputs).map_err(|_| Error::Numeric)?;
        self.append(compiled.circuit, &compiled.groups, &[input, &out])?;
        Ok(out)
    }
    fn append(
        &mut self,
        c: Circuit,
        groups: &[(String, Vec<Wire>)],
        targets: &[&[Wire]],
    ) -> Result<(), Error> {
        if groups.len() != targets.len() {
            return Err(Error::Numeric);
        }
        let mut map = vec![None; c.witness.len()];
        map[0] = Some(0);
        map[1] = Some(1);
        for ((_, group), target) in groups.iter().zip(targets) {
            if group.len() != target.len() {
                return Err(Error::Numeric);
            }
            for (&old, &new) in group.iter().zip(*target) {
                if let Some(previous) = map[old] {
                    if previous != new {
                        return Err(Error::Numeric);
                    }
                } else {
                    map[old] = Some(new)
                }
            }
        }
        for (old, &v) in c.witness.iter().enumerate() {
            if map[old].is_none() {
                map[old] = Some(self.alloc(v));
            }
        }
        let mapping = map.into_iter().map(Option::unwrap).collect::<Vec<_>>();
        self.circuit.append_mapped(&c, &mapping);
        Ok(())
    }
}

pub fn compile(profile: &Profile, values: &[&[B]]) -> Result<Compiled, Error> {
    let lengths = profile.lengths()?;
    if values.len() != ROLES.len() || values.iter().zip(lengths).any(|(v, n)| v.len() != n) {
        return Err(Error::Length);
    }
    let mut b = Builder::new();
    let mut groups = Vec::new();
    for (role, values) in ROLES.iter().zip(values) {
        let wires = values.iter().map(|&v| b.alloc(v)).collect::<Vec<_>>();
        groups.push(((*role).into(), wires));
    }
    let x = groups[0].1.clone();
    let normed = groups[1].1.clone();
    let claimed_output = groups[2].1.clone();
    let incoming = groups[3].1.clone();
    let claimed_grad_norm = groups[4].1.clone();
    let wq = groups[5].1.clone();
    let wk = groups[6].1.clone();
    let wv = groups[7].1.clone();
    let wo = groups[8].1.clone();
    // Shadow membership is checked as an exact original-format roundtrip; the
    // enclosing master-to-shadow relation supplies model-weight provenance.
    for weights in [&wq, &wk, &wv, &wo] {
        let rounded = b.cast(weights, Format::Fp8, 9)?;
        for (&a, &z) in weights.iter().zip(&rounded) {
            b.equal(a, z)
        }
    }
    let n1 = b.cast(&normed, Format::Fp8, profile.n1_frac)?;
    let q_pre = b.matmul(&n1, &wq, 4, 4, 4, false, false);
    let k_pre = b.matmul(&n1, &wk, 4, 4, 4, false, false);
    let v_pre = b.matmul(&n1, &wv, 4, 4, 4, false, false);
    let (cos, sin) = profile.rope.tables::<B>();
    let q_rope = b.rope(&q_pre, &cos.evals, &sin.evals, false);
    let k_rope = b.rope(&k_pre, &cos.evals, &sin.evals, false);
    let q = b.cast(&q_rope, Format::Fp8, profile.rope_out_frac)?;
    let k = b.cast(&k_rope, Format::Fp8, profile.rope_out_frac)?;
    let v = b.cast(&v_pre, Format::Fp8, profile.v_pre_frac)?;
    let scores = b.matmul(&q, &k, 4, 4, 4, false, true);
    let scale = wide::pow2::<B>(-1);
    let mask = -wide::pow2::<B>(layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let scaled = scores
        .iter()
        .enumerate()
        .map(|(p, &w)| {
            b.linear(vec![
                (w, scale),
                (0, if p % 4 > p / 4 { mask } else { B::zero() }),
            ])
        })
        .collect::<Vec<_>>();
    let (exp, den) = b.exp_rows(&scaled, 4, profile.exp_config()?)?;
    let av = b.matmul(&exp, &v, 4, 4, 4, false, false);
    let quotient_source = if profile.head_domain {
        av.clone()
    } else {
        b.matmul(&av, &wo, 4, 4, 4, false, false)
    };
    let mut quotient = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            quotient.push(b.divide(quotient_source[i * 4 + j], den[i], profile.requant_frac)?);
        }
    }
    let attn = if profile.head_domain {
        b.matmul(&quotient, &wo, 4, 4, 4, false, false)
    } else {
        quotient
    };
    let residual = x
        .iter()
        .zip(&attn)
        .map(|(&x, &a)| b.linear(vec![(x, B::one()), (a, B::one())]))
        .collect::<Vec<_>>();
    let output = b.cast(&residual, Format::Bf16, profile.attn_frac)?;
    for (&a, &z) in output.iter().zip(&claimed_output) {
        b.equal(a, z)
    }
    // Normalized P is a separate rounded parameterization of the backward.
    let mut p = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            p.push(b.divide(exp[i * 4 + j], den[i], BACKWARD_PROBABILITY_FRAC)?);
        }
    }
    let grad_av = b.matmul(&incoming, &wo, 4, 4, 4, false, true);
    let grad_p = b.matmul(&grad_av, &v, 4, 4, 4, false, true);
    let grad_v = b.matmul(&p, &grad_av, 4, 4, 4, true, false);
    let mut grad_scores = Vec::new();
    for i in 0..4 {
        let terms = (0..4)
            .map(|j| {
                let w = b.mul(p[i * 4 + j], grad_p[i * 4 + j]);
                (w, B::one())
            })
            .collect();
        let dot = b.linear(terms);
        for j in 0..4 {
            let diff = b.linear(vec![(grad_p[i * 4 + j], B::one()), (dot, -B::one())]);
            let product = b.mul(p[i * 4 + j], diff);
            grad_scores.push(b.linear(vec![(product, scale)]));
        }
    }
    let grad_q_rope = b.matmul(&grad_scores, &k, 4, 4, 4, false, false);
    let grad_k_rope = b.matmul(&grad_scores, &q, 4, 4, 4, true, false);
    let grad_q = b.rope(&grad_q_rope, &cos.evals, &sin.evals, true);
    let grad_k = b.rope(&grad_k_rope, &cos.evals, &sin.evals, true);
    let grad_wq = b.matmul(&n1, &grad_q, 4, 4, 4, true, false);
    let grad_wk = b.matmul(&n1, &grad_k, 4, 4, 4, true, false);
    let grad_wv = b.matmul(&n1, &grad_v, 4, 4, 4, true, false);
    let av_normalized = b.matmul(&p, &v, 4, 4, 4, false, false);
    let grad_wo = b.matmul(&av_normalized, &incoming, 4, 4, 4, true, false);
    for (actual, claimed) in [&grad_wq, &grad_wk, &grad_wv, &grad_wo]
        .into_iter()
        .zip(&groups[9..])
    {
        for (&a, &z) in actual.iter().zip(&claimed.1) {
            b.equal(a, z)
        }
    }
    let gq = b.matmul(&grad_q, &wq, 4, 4, 4, false, true);
    let gk = b.matmul(&grad_k, &wk, 4, 4, 4, false, true);
    let gv = b.matmul(&grad_v, &wv, 4, 4, 4, false, true);
    for i in 0..16 {
        let sum = b.linear(vec![
            (gq[i], B::one()),
            (gk[i], B::one()),
            (gv[i], B::one()),
        ]);
        b.equal(sum, claimed_grad_norm[i]);
    }
    Ok(Compiled {
        circuit: b.circuit,
        groups,
        forward_anchors: vec![
            ("attention/operand".into(), n1),
            ("attention/q".into(), q),
            ("attention/k".into(), k),
            ("attention/v".into(), v),
            ("attention/p16".into(), p),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Profile {
        Profile {
            sequence: 4,
            features: 4,
            n1_frac: 12,
            rope_out_frac: 17,
            v_pre_frac: 8,
            requant_frac: 12,
            attn_frac: 16,
            head_domain: true,
            rope: RopeConfig::llama(2, 2, 0),
        }
    }
    #[test]
    fn attention_backward_probability_grid_is_16_bits_not_the_head_20_bit_grid() {
        // Original normalized_p uses ATTN_P_FRAC=16. A three-key row makes
        // this numerically distinguishable from the separate head/exp scales.
        let mut b = Builder::new();
        let exp = b.constant(1 << 20);
        let denominator = b.constant(3 << 20);
        let backward = b
            .divide(exp, denominator, BACKWARD_PROBABILITY_FRAC)
            .unwrap();
        let head_precision = b.divide(exp, denominator, 20).unwrap();
        assert_eq!(b.value(backward), B::from(21_845u64) * wide::pow2::<B>(-16));
        assert_eq!(
            b.value(head_precision),
            B::from(349_525u64) * wide::pow2::<B>(-20)
        );
        assert_ne!(b.value(backward), b.value(head_precision));
        b.circuit.check().unwrap();
    }
    #[test]
    fn attention_signed_quotients_match_original_ties_toward_zero() {
        for n in [-17i128, -15, -9, -3, -1, 0, 1, 3, 9, 15, 17] {
            for d in [2i128, 3, 6] {
                let mut b = Builder::new();
                let nw = b.alloc(signed(n));
                let dw = b.constant(d as u64);
                let out = b.divide(nw, dw, 0).unwrap();
                assert_eq!(b.value(out), signed(round_div_i128(n, d)));
                b.circuit.check().unwrap();
                b.circuit.witness[out] += B::one();
                assert!(b.circuit.check().is_err());
            }
        }
        let mut b = Builder::new();
        let n = b.alloc(B::from(1u64 << 59));
        let d = b.constant(1);
        assert_eq!(b.divide(n, d, 0), Err(Error::Domain));
    }
    #[test]
    fn attention_exp_exactly_preserves_original_eight_digit_rescale_chain() {
        let p = profile();
        let cfg = p.exp_config().unwrap();
        let tables = WideExpTables::<B>::new(cfg);
        let mut values = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                let base = B::from((3 * i + j + 1) as u64) * wide::pow2::<B>(-3);
                values.push(
                    base - if j > i {
                        wide::pow2::<B>(layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32)
                    } else {
                        B::zero()
                    },
                );
            }
        }
        let mut b = Builder::new();
        let wires = values.iter().map(|&v| b.alloc(v)).collect::<Vec<_>>();
        let (exp, den) = b.exp_rows(&wires, 4, cfg).unwrap();
        for i in 0..4 {
            let (_, digits) = crate::wide_exp::score_digits(&values[i * 4..i * 4 + 4], &cfg);
            let expected = digits
                .iter()
                .map(|d| tables.exp_fixed_from_digits(d))
                .collect::<Vec<_>>();
            for j in 0..4 {
                assert_eq!(b.integer(exp[i * 4 + j]), expected[j]);
                if j > i {
                    assert_eq!(expected[j], 0)
                }
            }
            assert_eq!(b.integer(den[i]), expected.iter().sum::<u64>());
        }
        b.circuit.check().unwrap();
        b.circuit.witness[exp[0]] += B::one();
        assert!(b.circuit.check().is_err());
    }
    #[test]
    fn attention_exp_topology_does_not_depend_on_private_maxima_or_digits() {
        let cfg = profile().exp_config().unwrap();
        let compile = |values: Vec<B>| {
            let mut b = Builder::new();
            let w = values.iter().map(|&v| b.alloc(v)).collect::<Vec<_>>();
            b.exp_rows(&w, 4, cfg).unwrap();
            b.circuit
        };
        let a = compile(vec![B::zero(); 16]);
        let c = compile(
            (0..16)
                .map(|i| signed(i - 8) * wide::pow2::<B>(-3))
                .collect(),
        );
        assert_eq!(a.program, c.program);
        assert_eq!(a.witness.len(), c.witness.len());
        a.check().unwrap();
        c.check().unwrap();
    }
    #[test]
    fn attention_rope_vjp_uses_partner_sine_not_forward_sine() {
        let p = profile();
        let (c, s) = p.rope.tables::<B>();
        let mut b = Builder::new();
        let g = (1u64..=16).map(|v| b.alloc(B::from(v))).collect::<Vec<_>>();
        let out = b.rope(&g, &c.evals, &s.evals, true);
        for j in 0..16 {
            assert_eq!(
                b.value(out[j]),
                b.value(g[j]) * c.evals[j] + b.value(g[j ^ 1]) * s.evals[j ^ 1]
            );
        }
        b.circuit.check().unwrap();
        assert!((0..16).any(
            |j| b.value(out[j]) != b.value(g[j]) * c.evals[j] + b.value(g[j ^ 1]) * s.evals[j]
        ));
    }
    #[test]
    fn attention_profile_refuses_unbounded_or_unapproved_metadata() {
        let p = profile();
        p.validate().unwrap();
        assert_eq!(p.lengths().unwrap(), vec![16; 13]);
        let mut bad = p;
        bad.sequence = 128;
        assert_eq!(bad.validate(), Err(Error::Profile));
        let mut bad = p;
        bad.features = 8;
        assert_eq!(bad.validate(), Err(Error::Profile));
        let mut bad = p;
        bad.attn_frac = 41;
        assert_eq!(bad.validate(), Err(Error::Profile));
        let mut bad = p;
        bad.rope.theta_base = f64::NAN;
        assert_eq!(bad.validate(), Err(Error::Profile));
        let mut bad = p;
        bad.head_domain = false;
        assert_eq!(bad.validate(), Err(Error::Profile));
    }
}
