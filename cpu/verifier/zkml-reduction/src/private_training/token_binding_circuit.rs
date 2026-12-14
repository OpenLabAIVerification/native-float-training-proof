//! Compact hidden ordered IDs, label consistency and implicit selector evaluation.
//! O(sequence * log(vocabulary)) index arithmetic; no sequence-by-vocabulary matrix.
//! The selector's two extension-field limbs remain PRIVATE. Consumers must bind
//! the same ordered token root and authenticate the requested evaluation point.
//! This component is not an embedding-gather proof, dataset-provenance proof or
//! claim that the surrounding training transcript is zero knowledge.
use super::arithmetic::{Circuit, Linear, Wire};
use crate::adamw_ssa::Program;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use ark_ff::{One, Zero};

pub const MAX_SEQUENCE: usize = 128;
pub const MAX_LOGICAL_VOCAB: usize = 131_072;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelRule {
    RowAligned,
    ShiftedNextToken,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub sequence: usize,
    pub logical_vocab: usize,
    pub label_rule: LabelRule,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Challenge,
    Length,
    TokenRange,
    LabelRange,
}
impl Shape {
    pub fn validate(self) -> Result<(), Error> {
        if !(2..=MAX_SEQUENCE).contains(&self.sequence)
            || !self.sequence.is_power_of_two()
            || !(2..=MAX_LOGICAL_VOCAB).contains(&self.logical_vocab)
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    pub fn storage_vocab(self) -> Result<usize, Error> {
        self.validate()?;
        self.logical_vocab
            .checked_next_power_of_two()
            .ok_or(Error::Shape)
    }
    pub fn vocab_bits(self) -> Result<usize, Error> {
        Ok(self.storage_vocab()?.trailing_zeros() as usize)
    }
    pub fn sequence_bits(self) -> Result<usize, Error> {
        self.validate()?;
        Ok(self.sequence.trailing_zeros() as usize)
    }
    pub fn label_count(self) -> Result<usize, Error> {
        self.validate()?;
        Ok(match self.label_rule {
            LabelRule::RowAligned => self.sequence,
            LabelRule::ShiftedNextToken => self.sequence - 1,
        })
    }
}
#[derive(Clone, Debug)]
pub struct TokenBindingCircuit {
    pub program: Program,
    pub witness: Vec<B>,
    pub token_wires: Vec<Wire>,
    /// The same constrained ID bits, LSB first, available to private consumers.
    pub token_bit_wires: Vec<Vec<Wire>>,
    pub label_wires: Vec<Wire>,
    /// Private selector c0/c1 output limbs, not public evaluation claims.
    pub selector_wires: [Wire; 2],
}
impl TokenBindingCircuit {
    pub fn gate_count(&self) -> usize {
        self.program.linear.len() + self.program.mul.len()
    }
    pub fn check(&self) -> Result<(), usize> {
        self.program.check(&self.witness).map_err(|_| usize::MAX)
    }
    pub fn selector(&self) -> E {
        E::new(
            self.witness[self.selector_wires[0]],
            self.witness[self.selector_wires[1]],
        )
    }
}
struct Builder {
    c: Circuit,
}
impl Builder {
    fn new(_wires: usize, _gates: usize) -> Self {
        Self { c: Circuit::new() }
    }
    fn alloc(&mut self, value: B) -> Wire {
        self.c.alloc(value)
    }
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.c.assert_product(a, b, c);
    }
    fn enforce_zero(&mut self, l: Linear) {
        self.c.assert_zero(l);
    }
    fn bit(&mut self, value: bool) -> Wire {
        let w = self.alloc(B::from(u64::from(value)));
        self.gate(
            vec![(w, B::one())],
            vec![(w, B::one()), (0, -B::one())],
            vec![],
        );
        w
    }
    /// Both ID and slack are k-bit unsigned integers. k<=17, so their sum
    /// is at most262142, well below p: the integer range equality cannot wrap.
    fn bounded_index(
        &mut self,
        value: u32,
        slack: u32,
        k: usize,
        vocab: usize,
    ) -> (Wire, Vec<Wire>) {
        let raw = self.alloc(B::from(value as u64));
        let bits: Vec<_> = (0..k).map(|j| self.bit((value >> j) & 1 != 0)).collect();
        let slack_bits: Vec<_> = (0..k).map(|j| self.bit((slack >> j) & 1 != 0)).collect();
        let mut reconstruction = vec![(raw, B::one())];
        for (j, &w) in bits.iter().enumerate() {
            reconstruction.push((w, -B::from(1u64 << j)));
        }
        self.enforce_zero(reconstruction);
        let mut range = vec![(raw, B::one()), (0, -B::from((vocab - 1) as u64))];
        for (j, &w) in slack_bits.iter().enumerate() {
            range.push((w, B::from(1u64 << j)));
        }
        self.enforce_zero(range);
        (raw, bits)
    }
    /// Multiply by (1-r)+bit*(2r-1) in B[X]/(X^2-7), using direct SSA gates.
    /// Every coefficient involving r is public; both accumulator limbs private.
    fn selector_factor(&mut self, previous: [Wire; 2], bit: Wire, r: E) -> [Wire; 2] {
        let a = E::new(self.c.witness[previous[0]], self.c.witness[previous[1]]);
        let factor = E::one() - r + lift(self.c.witness[bit]) * (r + r - E::one());
        let value = a * factor;
        let out = [self.alloc(value.c0), self.alloc(value.c1)];
        let two_r0_minus_one = r.c0 + r.c0 - B::one();
        let two_r1 = r.c1 + r.c1;
        let seven = B::from(7u64);
        self.gate(
            vec![
                (previous[0], two_r0_minus_one),
                (previous[1], seven * two_r1),
            ],
            vec![(bit, B::one())],
            vec![
                (out[0], B::one()),
                (previous[0], r.c0 - B::one()),
                (previous[1], seven * r.c1),
            ],
        );
        self.gate(
            vec![(previous[0], two_r1), (previous[1], two_r0_minus_one)],
            vec![(bit, B::one())],
            vec![
                (out[1], B::one()),
                (previous[0], r.c1),
                (previous[1], r.c0 - B::one()),
            ],
        );
        out
    }
}
/// The verifier reconstructs this program from dummy zero private inputs.
/// Bad in-range labels give an unsatisfied witness, not a different topology.
pub fn compile(
    shape: Shape,
    challenge: &[E],
    tokens: &[u32],
    labels: &[u32],
) -> Result<TokenBindingCircuit, Error> {
    shape.validate()?;
    let k = shape.vocab_bits()?;
    let ns = shape.sequence_bits()?;
    let nl = shape.label_count()?;
    if challenge.len() != k.checked_add(ns).ok_or(Error::Shape)? {
        return Err(Error::Challenge);
    }
    if tokens.len() != shape.sequence || labels.len() != nl {
        return Err(Error::Length);
    }
    if tokens.iter().any(|&id| id as usize >= shape.logical_vocab) {
        return Err(Error::TokenRange);
    }
    if labels.iter().any(|&id| id as usize >= shape.logical_vocab) {
        return Err(Error::LabelRange);
    }
    let wires = shape
        .sequence
        .checked_mul(4 * k + 1)
        .and_then(|n| n.checked_add(nl))
        .and_then(|n| n.checked_add(4))
        .ok_or(Error::Shape)?;
    let rows = shape
        .sequence
        .checked_mul(4 * k + 2)
        .and_then(|n| n.checked_add(nl))
        .and_then(|n| n.checked_add(3))
        .ok_or(Error::Shape)?;
    let mut b = Builder::new(wires, rows);
    let mut token_wires = Vec::with_capacity(shape.sequence);
    let mut all_bits = Vec::with_capacity(shape.sequence);
    for &id in tokens {
        let slack = (shape.logical_vocab - 1)
            .checked_sub(id as usize)
            .ok_or(Error::TokenRange)?;
        let (raw, bits) = b.bounded_index(id, slack as u32, k, shape.logical_vocab);
        token_wires.push(raw);
        all_bits.push(bits);
    }
    let offset = match shape.label_rule {
        LabelRule::RowAligned => 0,
        LabelRule::ShiftedNextToken => 1,
    };
    let mut label_wires = Vec::with_capacity(nl);
    for (i, &label) in labels.iter().enumerate() {
        let w = b.alloc(B::from(label as u64));
        b.enforce_zero(vec![(w, B::one()), (token_wires[i + offset], -B::one())]);
        label_wires.push(w);
    }
    let (rv, rs) = challenge.split_at(k);
    // Only O(sequence) public position weights; no vocabulary-sized eq vector.
    let sequence_weights = eq_weights(rs);
    let mut products = Vec::with_capacity(shape.sequence);
    for bits in &all_bits {
        let mut product = [0, 1];
        for (&bit, &r) in bits.iter().zip(rv) {
            product = b.selector_factor(product, bit, r);
        }
        products.push(product);
    }
    let value: E = products
        .iter()
        .zip(&sequence_weights)
        .map(|(p, &w)| w * E::new(b.c.witness[p[0]], b.c.witness[p[1]]))
        .sum();
    let selector_wires = [b.alloc(value.c0), b.alloc(value.c1)];
    let mut c0 = vec![(selector_wires[0], B::one())];
    let mut c1 = vec![(selector_wires[1], B::one())];
    for (p, &w) in products.iter().zip(&sequence_weights) {
        c0.extend([(p[0], -w.c0), (p[1], -B::from(7u64) * w.c1)]);
        c1.extend([(p[0], -w.c1), (p[1], -w.c0)]);
    }
    b.enforce_zero(c0);
    b.enforce_zero(c1);
    Ok(TokenBindingCircuit {
        program: b.c.program,
        witness: b.c.witness,
        token_wires,
        token_bit_wires: all_bits,
        label_wires,
        selector_wires,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed_scatter::public_onehot_eval;
    fn shape(rule: LabelRule) -> Shape {
        Shape {
            sequence: 4,
            logical_vocab: 10,
            label_rule: rule,
        }
    }
    fn point(s: Shape) -> Vec<E> {
        (0..s.vocab_bits().unwrap() + s.sequence_bits().unwrap())
            .map(|i| E::new(B::from((3 + 2 * i) as u64), B::from((5 + 3 * i) as u64)))
            .collect()
    }
    fn labels(r: LabelRule, t: &[u32]) -> Vec<u32> {
        match r {
            LabelRule::RowAligned => t.to_vec(),
            LabelRule::ShiftedNextToken => t[1..].to_vec(),
        }
    }
    #[test]
    fn token_binding_circuit_repeated_ids_match_existing_implicit_evaluator() {
        for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
            let s = shape(rule);
            let p = point(s);
            let t = [2, 1, 2, 9];
            let c = compile(s, &p, &t, &labels(rule, &t)).unwrap();
            assert_eq!(c.check(), Ok(()));
            assert!(c.program.shape_ok());
            let ids: Vec<_> = t.iter().map(|&id| id as usize).collect();
            assert_eq!(c.selector(), public_onehot_eval(&ids, 2, 4, &p));
        }
    }
    #[test]
    fn token_binding_circuit_logical_range_excludes_padding_even_with_forged_host_witness() {
        let s = shape(LabelRule::RowAligned);
        let p = point(s);
        assert_eq!(s.storage_vocab(), Ok(16));
        assert_eq!(
            compile(s, &p, &[0, 9, 10, 1], &[0, 9, 10, 1]).err(),
            Some(Error::TokenRange)
        );
        assert_eq!(
            compile(s, &p, &[0, 9, 1, 1], &[0, 9, 10, 1]).err(),
            Some(Error::LabelRange)
        );
        let mut b = Builder::new(64, 64);
        let (raw, _) = b.bounded_index(10, 15, 4, 10);
        let forged = TokenBindingCircuit {
            program: b.c.program,
            witness: b.c.witness,
            token_wires: vec![raw],
            token_bit_wires: vec![],
            label_wires: vec![],
            selector_wires: [0, 1],
        };
        assert!(forged.check().is_err());
    }
    #[test]
    fn token_binding_circuit_wrong_labels_fail_both_rules_without_shape_change() {
        for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
            let s = shape(rule);
            let p = point(s);
            let t = [1, 2, 1, 3];
            let good = labels(rule, &t);
            let a = compile(s, &p, &t, &good).unwrap();
            let mut bad = good;
            bad[0] = 8;
            let b = compile(s, &p, &t, &bad).unwrap();
            assert_eq!(a.check(), Ok(()));
            assert!(b.check().is_err());
            assert_eq!(a.program, b.program);
        }
    }
    #[test]
    fn token_binding_circuit_bits_slack_raw_zero_and_outputs_are_constrained() {
        let s = shape(LabelRule::RowAligned);
        let c = compile(s, &point(s), &[2, 1, 2, 9], &[2, 1, 2, 9]).unwrap();
        let raw = c.token_wires[0];
        for (wire, value) in [
            (c.token_bit_wires[0][0], B::from(2u64)),
            (
                c.token_bit_wires[0][1],
                B::one() - c.witness[c.token_bit_wires[0][1]],
            ),
            (raw, c.witness[raw] + B::one()),
            (1, B::one()),
            (
                c.selector_wires[0],
                c.witness[c.selector_wires[0]] + B::one(),
            ),
            (
                c.selector_wires[1],
                c.witness[c.selector_wires[1]] + B::one(),
            ),
        ] {
            let mut bad = c.clone();
            bad.witness[wire] = value;
            assert!(bad.check().is_err());
        }
    }
    #[test]
    fn token_binding_circuit_sequence_order_is_bound_not_only_multiset() {
        let s = shape(LabelRule::RowAligned);
        let p = point(s);
        let a = compile(s, &p, &[1, 2, 3, 1], &[1, 2, 3, 1]).unwrap();
        let b = compile(s, &p, &[2, 1, 3, 1], &[2, 1, 3, 1]).unwrap();
        a.check().unwrap();
        b.check().unwrap();
        assert_ne!(a.selector(), b.selector());
        assert_eq!(a.program, b.program);
    }
    #[test]
    fn token_binding_circuit_topology_does_not_depend_on_private_values() {
        for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
            let s = shape(rule);
            let p = point(s);
            let zero = [0; 4];
            let t = [9, 1, 9, 7];
            let a = compile(s, &p, &zero, &labels(rule, &zero)).unwrap();
            let b = compile(s, &p, &t, &labels(rule, &t)).unwrap();
            assert_eq!(a.program, b.program);
            assert_eq!(a.witness.len(), b.witness.len());
            assert_eq!(a.token_wires, b.token_wires);
            assert_eq!(a.label_wires, b.label_wires);
            assert_eq!(a.selector_wires, b.selector_wires);
            assert_eq!(a.program.digest(), b.program.digest());
        }
    }
    #[test]
    fn token_binding_circuit_boolean_queries_use_same_extension_relation() {
        let s = shape(LabelRule::RowAligned);
        let t = [2, 1, 2, 9];
        let ids = vec![2, 1, 2, 9];
        for x in [E::zero(), E::one()] {
            let p = vec![x; 6];
            let c = compile(s, &p, &t, &t).unwrap();
            c.check().unwrap();
            assert_eq!(c.selector(), public_onehot_eval(&ids, 2, 4, &p));
        }
    }
    #[test]
    fn token_binding_circuit_invalid_shape_arity_and_lengths_fail() {
        for bad in [
            Shape {
                sequence: 0,
                ..shape(LabelRule::RowAligned)
            },
            Shape {
                sequence: 1,
                ..shape(LabelRule::RowAligned)
            },
            Shape {
                sequence: 3,
                ..shape(LabelRule::RowAligned)
            },
            Shape {
                sequence: 256,
                ..shape(LabelRule::RowAligned)
            },
            Shape {
                logical_vocab: 0,
                ..shape(LabelRule::RowAligned)
            },
            Shape {
                logical_vocab: 1,
                ..shape(LabelRule::RowAligned)
            },
            Shape {
                logical_vocab: 131073,
                ..shape(LabelRule::RowAligned)
            },
        ] {
            assert_eq!(bad.validate(), Err(Error::Shape));
        }
        let s = shape(LabelRule::ShiftedNextToken);
        let p = point(s);
        assert_eq!(
            compile(s, &p[..5], &[0; 4], &[0; 3]).err(),
            Some(Error::Challenge)
        );
        assert_eq!(compile(s, &p, &[0; 3], &[0; 3]).err(), Some(Error::Length));
        assert_eq!(compile(s, &p, &[0; 4], &[0; 4]).err(), Some(Error::Length));
    }
    #[test]
    fn token_binding_circuit_sequence128_full_vocab_cost_is_linear_in_bit_width() {
        let s = Shape {
            sequence: 128,
            logical_vocab: 128256,
            label_rule: LabelRule::ShiftedNextToken,
        };
        let tokens: Vec<_> = (0..128).map(|i| [0, 128255, 42, 42][i % 4]).collect();
        let c = compile(s, &point(s), &tokens, &tokens[1..]).unwrap();
        c.check().unwrap();
        assert!(c.witness.len() < 1 << 18);
        assert!(c.gate_count() < 1 << 18);
        let smaller = Shape {
            logical_vocab: 65536,
            ..s
        };
        let zeros = vec![0; 128];
        let small = compile(smaller, &point(smaller), &zeros, &zeros[1..]).unwrap();
        // Increasing logical vocabulary from 2^16 to at most2^17 adds one
        // ID/slack bit and selector factor per sequence row, not a dense table.
        assert!(c.gate_count() > small.gate_count());
        assert!(c.gate_count() < small.gate_count() * 5 / 4);
        assert!(c.witness.len() > small.witness.len());
        assert!(c.witness.len() < small.witness.len() * 5 / 4);
    }
}
