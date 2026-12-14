//! Provisional CPU scalar loss and CE-style surrogate backward. This is NOT
//! stock cross entropy, nor the derivative through the rounded log algorithm.
//! Probability production is proved separately on the SAME probability wires.
//! Shifted mean uses bounded signed Q20 rounding, preserving a dyadic gradient
//! for the CPU training/AdamW conversion boundary; the last row has zero delta.
use super::arithmetic::{Circuit, Linear, Wire};
use super::token_binding_circuit::LabelRule;
use crate::goldilocks::Goldilocks as B;
use ark_ff::{Field, One, PrimeField, Zero};
pub const Q20: u64 = 1 << 20;
pub const Q30: u64 = 1 << 30;
pub const LN2_Q30: u64 = 744_261_118;
pub const ROLES: [&str; 4] = ["probabilities", "tokens", "loss", "logit-gradient"];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub sequence: usize,
    pub vocab: usize,
    pub label_rule: LabelRule,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Probability,
    Token,
    Domain,
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
}
pub struct Evaluation {
    pub loss: B,
    pub gradient: Vec<B>,
    pub nll_q30: Vec<u64>,
}
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        if !matches!(self.sequence, 2 | 4) || !(2..=4).contains(&self.vocab) {
            return Err(Error::Shape);
        }
        Ok(())
    }
    fn rows(&self) -> usize {
        match self.label_rule {
            LabelRule::RowAligned => self.sequence,
            LabelRule::ShiftedNextToken => self.sequence - 1,
        }
    }
}
fn round(n: u64, d: u64) -> u64 {
    n / d + u64::from(2 * (n % d) >= d)
}
pub fn approximate_nll(q: u64) -> Result<u64, Error> {
    if q > Q20 {
        return Err(Error::Probability);
    }
    let q = q.max(1);
    let k = 63 - q.leading_zeros() as u64;
    let m = q << (30 - k);
    let z = round((m - Q30) * Q30, m + Q30);
    let z2 = round(z * z, Q30);
    let mut power = z;
    let mut sum = 0;
    for j in 0..8 {
        sum += round(power, 2 * j + 1);
        if j != 7 {
            power = round(power * z2, Q30)
        }
    }
    (20 - k)
        .checked_mul(LN2_Q30)
        .and_then(|x| x.checked_sub(2 * sum))
        .ok_or(Error::Domain)
}
fn integers(
    p: &Profile,
    probabilities: &[B],
    tokens: &[B],
) -> Result<(Vec<u64>, Vec<usize>), Error> {
    p.validate()?;
    if probabilities.len() != p.sequence * p.vocab || tokens.len() != p.sequence {
        return Err(Error::Shape);
    }
    let scale = B::from(Q20);
    let q = probabilities
        .iter()
        .map(|x| {
            let n = (*x * scale).into_bigint().0[0];
            if n > Q20 {
                Err(Error::Probability)
            } else {
                Ok(n)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ids = tokens
        .iter()
        .map(|x| {
            let n = x.into_bigint().0[0] as usize;
            if n >= p.vocab {
                Err(Error::Token)
            } else {
                Ok(n)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((q, ids))
}
pub fn evaluate(p: &Profile, probabilities: &[B], tokens: &[B]) -> Result<Evaluation, Error> {
    let (q, ids) = integers(p, probabilities, tokens)?;
    let mut nll = Vec::new();
    let mut gradient = vec![B::zero(); q.len()];
    let inv = B::from(Q20).inverse().unwrap();
    let shift = usize::from(p.label_rule == LabelRule::ShiftedNextToken);
    let d = if shift == 1 { p.rows() as u64 } else { 1 };
    for i in 0..p.rows() {
        let target = ids[i + shift];
        nll.push(approximate_nll(q[i * p.vocab + target])?);
        for v in 0..p.vocab {
            let n = q[i * p.vocab + v] as i64 - if v == target { Q20 as i64 } else { 0 };
            let m = round(n.unsigned_abs(), d);
            gradient[i * p.vocab + v] = if n < 0 {
                -B::from(m) * inv
            } else {
                B::from(m) * inv
            };
        }
    }
    let sum = nll.iter().sum();
    let loss = if shift == 1 {
        round(sum, p.rows() as u64)
    } else {
        sum
    };
    Ok(Evaluation {
        loss: B::from(loss) * B::from(Q30).inverse().unwrap(),
        gradient,
        nll_q30: nll,
    })
}
struct Builder {
    c: Circuit,
}
impl Builder {
    fn new() -> Self {
        Self { c: Circuit::new() }
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.c.alloc(v)
    }
    fn zero(&mut self, l: Linear) {
        self.c.assert_zero(l)
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        let w = self.alloc(self.c.witness[a] * self.c.witness[b]);
        self.c.assert_product(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(w, B::one())],
        );
        w
    }
    fn linear(&mut self, l: Linear) -> Wire {
        let v = l.iter().map(|&(w, c)| self.c.witness[w] * c).sum();
        let w = self.alloc(v);
        let mut l = l;
        l.push((w, -B::one()));
        self.zero(l);
        w
    }
    fn constant(&mut self, v: u64) -> Wire {
        self.linear(vec![(0, B::from(v))])
    }
    fn bits(&mut self, w: Wire, width: usize) {
        let n = self.c.witness[w].into_bigint().0[0];
        let mut l = vec![(w, -B::one())];
        for j in 0..width {
            let b = self.alloc(B::from((n >> j) & 1));
            self.c.assert_product(
                vec![(b, B::one())],
                vec![(b, B::one()), (0, -B::one())],
                vec![],
            );
            l.push((b, B::from(1u64 << j)))
        }
        self.zero(l)
    }
    fn bounded(&mut self, v: u64, width: usize) -> Wire {
        let w = self.alloc(B::from(v));
        self.bits(w, width);
        w
    }
    fn eq(&mut self, a: Wire, b: Wire) {
        self.zero(vec![(a, B::one()), (b, -B::one())])
    }
    fn is_zero(&mut self, w: Wire) -> Wire {
        let v = self.c.witness[w];
        let bit = self.alloc(B::from(u64::from(v.is_zero())));
        let inv = self.alloc(v.inverse().unwrap_or(B::zero()));
        self.c.assert_product(
            vec![(w, B::one())],
            vec![(inv, B::one())],
            vec![(0, B::one()), (bit, -B::one())],
        );
        self.c
            .assert_product(vec![(w, B::one())], vec![(bit, B::one())], vec![]);
        bit
    }
    /// Positive nearest, half away. Nonconstant denominators have n<2^61,d<2^32,q<2^30.
    /// The scalar mean uses q<2^35 and a constrained public denominator<=3.
    /// qD<2^62 and both signed slack equalities have magnitude<p; no modular alias.
    fn divide(&mut self, n: Wire, d: Wire, qbits: usize) -> Wire {
        let nv = self.c.witness[n].into_bigint().0[0];
        let dv = self.c.witness[d].into_bigint().0[0];
        let qv = if dv == 0 { 0 } else { round(nv, dv) };
        let q = self.bounded(qv, qbits);
        self.bits(n, 61);
        self.bits(d, 32);
        let di = self.alloc(self.c.witness[d].inverse().unwrap_or(B::zero()));
        self.c.assert_product(
            vec![(d, B::one())],
            vec![(di, B::one())],
            vec![(0, B::one())],
        );
        let qd = self.mul(q, d);
        let lo = self.linear(vec![
            (n, B::from(2u64)),
            (qd, -B::from(2u64)),
            (d, B::one()),
        ]);
        let hi = self.linear(vec![
            (qd, B::from(2u64)),
            (d, B::one()),
            (n, -B::from(2u64)),
            (0, -B::one()),
        ]);
        self.bits(lo, 33);
        self.bits(hi, 33);
        q
    }
    fn nll(&mut self, q: Wire) -> Wire {
        let zero = self.is_zero(q);
        let floor = self.linear(vec![(q, B::one()), (zero, B::one())]);
        let qv = self.c.witness[floor].into_bigint().0[0].max(1);
        let k = 63 - qv.leading_zeros() as usize;
        let mut selectors = Vec::new();
        let mut terms = Vec::new();
        let mut choices = Vec::new();
        for j in 0..=20 {
            let t = self.bounded(u64::from(j == k), 1);
            selectors.push(t);
            choices.push((t, B::from(1u64 << (30 - j))));
            terms.push((t, B::from(j as u64)));
        }
        self.zero(
            selectors
                .iter()
                .map(|&w| (w, B::one()))
                .chain(std::iter::once((0, -B::one())))
                .collect(),
        );
        let scale = self.linear(choices);
        let m = self.mul(floor, scale);
        let low = self.linear(vec![(m, B::one()), (0, -B::from(Q30))]);
        let high = self.linear(vec![(0, B::from(2 * Q30 - 1)), (m, -B::one())]);
        self.bits(low, 30);
        self.bits(high, 30);
        let numerator = self.linear(vec![(low, B::from(Q30))]);
        let denominator = self.linear(vec![(m, B::one()), (0, B::from(Q30))]);
        let z = self.divide(numerator, denominator, 30);
        let zsq = self.mul(z, z);
        let q30 = self.constant(Q30);
        let z2 = self.divide(zsq, q30, 30);
        let mut power = z;
        let mut sum = Vec::new();
        for j in 0..8 {
            let denom = self.constant(2 * j + 1);
            let term = self.divide(power, denom, 30);
            sum.push((term, B::from(2u64)));
            if j != 7 {
                let prod = self.mul(power, z2);
                power = self.divide(prod, q30, 30)
            }
        }
        let logm = self.linear(sum);
        let kw = self.linear(terms);
        let out = self.linear(vec![
            (0, B::from(20 * LN2_Q30)),
            (kw, -B::from(LN2_Q30)),
            (logm, -B::one()),
        ]);
        self.bits(out, 35);
        out
    }
}
pub fn compile(p: &Profile, values: &[&[B]]) -> Result<Compiled, Error> {
    p.validate()?;
    if values.len() != 4 || values[2].len() != 1 || values[3].len() != p.sequence * p.vocab {
        return Err(Error::Shape);
    }
    let (q, ids) = integers(p, values[0], values[1])?;
    let mut b = Builder::new();
    let mut groups = Vec::new();
    for (name, v) in ROLES.iter().zip(values) {
        let wires = v.iter().map(|&x| b.alloc(x)).collect::<Vec<_>>();
        groups.push((name.to_string(), wires));
    }
    let mut qs = Vec::new();
    for &w in &groups[0].1 {
        let qw = b.linear(vec![(w, B::from(Q20))]);
        b.bits(qw, 21);
        let slack = b.linear(vec![(0, B::from(Q20)), (qw, -B::one())]);
        b.bits(slack, 21);
        qs.push(qw)
    }
    let mut selectors = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        let mut row = Vec::new();
        let mut sum = Vec::new();
        let mut token = vec![(groups[1].1[i], -B::one())];
        for v in 0..p.vocab {
            let w = b.bounded(u64::from(v == id), 1);
            row.push(w);
            sum.push((w, B::one()));
            token.push((w, B::from(v as u64)))
        }
        sum.push((0, -B::one()));
        b.zero(sum);
        b.zero(token);
        selectors.push(row)
    }
    let shift = usize::from(p.label_rule == LabelRule::ShiftedNextToken);
    let denominator = if shift == 1 { p.rows() as u64 } else { 1 };
    let mut losses = Vec::new();
    for i in 0..p.sequence {
        if i < p.rows() {
            let mut selected = Vec::new();
            for v in 0..p.vocab {
                let sel = selectors[i + shift][v];
                let term = b.mul(sel, qs[i * p.vocab + v]);
                selected.push((term, B::one()));
                let numerator =
                    b.linear(vec![(qs[i * p.vocab + v], B::one()), (sel, -B::from(Q20))]);
                // Target entries are nonpositive; other entries nonnegative. Since q<=Q20,
                // the selection bit fixes the sign without a private unconstrained branch.
                let signfactor = b.linear(vec![(0, B::one()), (sel, -B::from(2u64))]);
                let magnitude = b.mul(numerator, signfactor);
                b.bits(magnitude, 21);
                let den = b.constant(denominator);
                let rounded = b.divide(magnitude, den, 21);
                let signed = b.mul(rounded, signfactor);
                b.zero(vec![
                    (signed, B::one()),
                    (groups[3].1[i * p.vocab + v], -B::from(Q20)),
                ]);
            }
            let target = b.linear(selected);
            losses.push(b.nll(target));
        } else {
            for v in 0..p.vocab {
                b.zero(vec![(groups[3].1[i * p.vocab + v], B::one())])
            }
        }
    }
    let sum = b.linear(losses.iter().map(|&w| (w, B::one())).collect());
    b.bits(sum, 37);
    let loss = if shift == 1 {
        let den = b.constant(p.rows() as u64);
        b.divide(sum, den, 35)
    } else {
        sum
    };
    b.zero(vec![(loss, B::one()), (groups[2].1[0], -B::from(Q30))]);
    let _ = q;
    Ok(Compiled {
        circuit: b.c,
        groups,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn case(rule: LabelRule) -> (Profile, Vec<B>, Vec<B>, Evaluation) {
        let p = Profile {
            sequence: 4,
            vocab: 4,
            label_rule: rule,
        };
        let probabilities = [1u64, 2, 1, 0]
            .iter()
            .map(|&x| B::from(x) * B::from(4u64).inverse().unwrap())
            .cycle()
            .take(16)
            .collect::<Vec<_>>();
        let tokens = [1u64, 2, 1, 3]
            .iter()
            .copied()
            .map(B::from)
            .collect::<Vec<_>>();
        let e = evaluate(&p, &probabilities, &tokens).unwrap();
        (p, probabilities, tokens, e)
    }
    #[test]
    fn scalar_loss_and_dyadic_mean_both_label_rules() {
        for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
            let (p, prob, tok, e) = case(rule);
            compile(&p, &[&prob, &tok, &[e.loss], &e.gradient])
                .unwrap()
                .circuit
                .check()
                .unwrap();
            if rule == LabelRule::ShiftedNextToken {
                assert!(e.gradient[12..].iter().all(Zero::is_zero));
            }
        }
    }
    #[test]
    fn scalar_loss_or_gradient_tampering_fails_same_topology() {
        let (p, prob, tok, e) = case(LabelRule::ShiftedNextToken);
        let good = compile(&p, &[&prob, &tok, &[e.loss], &e.gradient]).unwrap();
        let bad = compile(&p, &[&prob, &tok, &[e.loss + B::one()], &e.gradient]).unwrap();
        assert_eq!(good.circuit.program, bad.circuit.program);
        assert!(bad.circuit.check().is_err());
        let mut grad = e.gradient;
        grad[0] += B::one();
        assert!(
            compile(&p, &[&prob, &tok, &[e.loss], &grad])
                .unwrap()
                .circuit
                .check()
                .is_err()
        );
    }
    #[test]
    fn logarithm_endpoints_and_invalid_probability() {
        assert_eq!(approximate_nll(0).unwrap(), 20 * LN2_Q30);
        assert_eq!(approximate_nll(1).unwrap(), 20 * LN2_Q30);
        assert_eq!(approximate_nll(Q20).unwrap(), 0);
        assert!(approximate_nll(Q20 + 1).is_err());
    }
}
