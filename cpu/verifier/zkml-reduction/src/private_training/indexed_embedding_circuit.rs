//! Compact private selector endpoints for embedding gather, loss targets and
//! embedding-gradient scatter. These are exact field relations, not assertions
//! of GPU/native floating-point agreement. External tensor commitments and the
//! authentication of every query belong to the consuming proof protocol.
//!
//! The same constrained ordered ID bits drive all three relations. The scatter
//! endpoint sums repeated-token contributions and uses only O(S log V) gates;
//! no S-by-V selector or vocabulary-sized circuit witness is constructed.
use super::arithmetic::{Circuit, Linear, Wire};
use super::token_binding_circuit::{self as token, LabelRule, Shape};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use ark_ff::{One, Zero};

/// Public authenticated terminal points, all LSB first. Both selector points
/// have vocabulary coordinates followed by sequence coordinates. For shifted
/// targets only the first S-1 rows contribute; the final sequence row is zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Queries {
    pub forward: Vec<E>,
    pub scatter_vocab: Vec<E>,
    pub target: Vec<E>,
}
impl Queries {
    pub fn validate(&self, shape: Shape) -> Result<(), Error> {
        let k = shape.vocab_bits().map_err(Error::Token)?;
        let ns = shape.sequence_bits().map_err(Error::Token)?;
        if self.forward.len() != k + ns
            || self.scatter_vocab.len() != k
            || self.target.len() != k + ns
        {
            return Err(Error::Challenge);
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Token(token::Error),
    Challenge,
    Length,
}
#[derive(Clone, Debug)]
pub struct IndexedCircuit {
    pub circuit: Circuit,
    /// Ordered tokens, ordered labels, q limbs and the six endpoint limbs.
    pub groups: Vec<(String, Vec<Wire>)>,
    /// [H_forward.c0, H_forward.c1, scatter.c0, scatter.c1,
    ///  H_target.c0, H_target.c1]. These remain private witness wires.
    pub output_wires: [Wire; 6],
    /// [q[0].c0,...,q[S-1].c0,q[0].c1,...,q[S-1].c1].
    pub q_wires: Vec<Wire>,
}
impl IndexedCircuit {
    pub fn outputs(&self) -> [E; 3] {
        std::array::from_fn(|i| {
            E::new(
                self.circuit.witness[self.output_wires[2 * i]],
                self.circuit.witness[self.output_wires[2 * i + 1]],
            )
        })
    }
}
struct Builder {
    c: Circuit,
}
impl Builder {
    fn alloc(&mut self, value: B) -> Wire {
        self.c.alloc(value)
    }
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.c.assert_product(a, b, c);
    }
    fn zero(&mut self, a: Linear) {
        self.c.assert_zero(a);
    }
    fn value(&self, a: [Wire; 2]) -> E {
        E::new(self.c.witness[a[0]], self.c.witness[a[1]])
    }
    /// Multiply by (1-r)+bit*(2r-1), using two multiplication relations in
    /// B[X]/(X^2-7). The input bit is already constrained by the token compiler.
    fn factor(&mut self, previous: [Wire; 2], bit: Wire, r: E) -> [Wire; 2] {
        let value =
            self.value(previous) * (E::one() - r + lift(self.c.witness[bit]) * (r + r - E::one()));
        let out = [self.alloc(value.c0), self.alloc(value.c1)];
        let seven = B::from(7u64);
        self.gate(
            vec![
                (previous[0], r.c0 + r.c0 - B::one()),
                (previous[1], seven * (r.c1 + r.c1)),
            ],
            vec![(bit, B::one())],
            vec![
                (out[0], B::one()),
                (previous[0], r.c0 - B::one()),
                (previous[1], seven * r.c1),
            ],
        );
        self.gate(
            vec![
                (previous[0], r.c1 + r.c1),
                (previous[1], r.c0 + r.c0 - B::one()),
            ],
            vec![(bit, B::one())],
            vec![
                (out[1], B::one()),
                (previous[0], r.c1),
                (previous[1], r.c0 - B::one()),
            ],
        );
        out
    }
    fn selector(&mut self, bits: &[Wire], point: &[E]) -> [Wire; 2] {
        // The base token compiler has w[0]=1 and constrained w[1]=0.
        let mut value = [0, 1];
        for (&bit, &r) in bits.iter().zip(point) {
            value = self.factor(value, bit, r);
        }
        value
    }
    /// Three products (Karatsuba) and two linear output relations.
    fn multiply(&mut self, a: [Wire; 2], b: [Wire; 2]) -> [Wire; 2] {
        let p0 = self.alloc(self.c.witness[a[0]] * self.c.witness[b[0]]);
        self.gate(
            vec![(a[0], B::one())],
            vec![(b[0], B::one())],
            vec![(p0, B::one())],
        );
        let p1 = self.alloc(self.c.witness[a[1]] * self.c.witness[b[1]]);
        self.gate(
            vec![(a[1], B::one())],
            vec![(b[1], B::one())],
            vec![(p1, B::one())],
        );
        let p2 = self.alloc(
            (self.c.witness[a[0]] + self.c.witness[a[1]])
                * (self.c.witness[b[0]] + self.c.witness[b[1]]),
        );
        self.gate(
            vec![(a[0], B::one()), (a[1], B::one())],
            vec![(b[0], B::one()), (b[1], B::one())],
            vec![(p2, B::one())],
        );
        let out = [
            self.alloc(self.c.witness[p0] + B::from(7u64) * self.c.witness[p1]),
            self.alloc(self.c.witness[p2] - self.c.witness[p0] - self.c.witness[p1]),
        ];
        self.zero(vec![
            (out[0], B::one()),
            (p0, -B::one()),
            (p1, -B::from(7u64)),
        ]);
        self.zero(vec![
            (out[1], B::one()),
            (p2, -B::one()),
            (p0, B::one()),
            (p1, B::one()),
        ]);
        out
    }
    fn weighted_sum(&mut self, values: &[[Wire; 2]], weights: &[E]) -> [Wire; 2] {
        let total: E = values
            .iter()
            .zip(weights)
            .map(|(&v, &w)| self.value(v) * w)
            .sum();
        let out = [self.alloc(total.c0), self.alloc(total.c1)];
        let mut c0 = vec![(out[0], B::one())];
        let mut c1 = vec![(out[1], B::one())];
        for (&v, &w) in values.iter().zip(weights) {
            c0.extend([(v[0], -w.c0), (v[1], -B::from(7u64) * w.c1)]);
            c1.extend([(v[0], -w.c1), (v[1], -w.c0)]);
        }
        self.zero(c0);
        self.zero(c1);
        out
    }
}
/// q[i] is the private feature-folded input gradient for sequence row i.
/// Its equality to the actual G_X tensor must be authenticated externally.
/// All circuit topology depends only on public shape and Queries.
pub fn compile(
    shape: Shape,
    queries: &Queries,
    tokens: &[u32],
    labels: &[u32],
    q: &[E],
) -> Result<IndexedCircuit, Error> {
    queries.validate(shape)?;
    if q.len() != shape.sequence {
        return Err(Error::Length);
    }
    let base = token::compile(shape, &queries.forward, tokens, labels).map_err(Error::Token)?;
    let k = shape.vocab_bits().map_err(Error::Token)?;
    let nl = shape.label_count().map_err(Error::Token)?;
    let mut b = Builder {
        c: Circuit {
            witness: base.witness,
            program: base.program,
        },
    };
    let mut q_wires = Vec::with_capacity(2 * shape.sequence);
    for value in q {
        q_wires.push(b.alloc(value.c0));
    }
    for value in q {
        q_wires.push(b.alloc(value.c1));
    }
    let mut products = Vec::with_capacity(shape.sequence);
    for (i, bits) in base.token_bit_wires.iter().enumerate() {
        let h = b.selector(bits, &queries.scatter_vocab);
        products.push(b.multiply(h, [q_wires[i], q_wires[shape.sequence + i]]));
    }
    let scatter = b.weighted_sum(&products, &vec![E::one(); shape.sequence]);
    let offset = match shape.label_rule {
        LabelRule::RowAligned => 0,
        LabelRule::ShiftedNextToken => 1,
    };
    let mut target_products = Vec::with_capacity(nl);
    for i in 0..nl {
        target_products.push(b.selector(&base.token_bit_wires[i + offset], &queries.target[..k]));
    }
    let weights = eq_weights(&queries.target[k..]);
    let target = b.weighted_sum(&target_products, &weights[..nl]);
    let output_wires = [
        base.selector_wires[0],
        base.selector_wires[1],
        scatter[0],
        scatter[1],
        target[0],
        target[1],
    ];
    let groups = vec![
        ("ordered-token-ids".into(), base.token_wires),
        ("ordered-label-ids".into(), base.label_wires),
        ("private-folded-input-gradients".into(), q_wires.clone()),
        (
            "private-indexed-endpoint-values".into(),
            output_wires.to_vec(),
        ),
    ];
    Ok(IndexedCircuit {
        circuit: b.c,
        groups,
        output_wires,
        q_wires,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(x: usize) -> E {
        E::new(B::from((3 * x + 2) as u64), B::from((7 * x + 1) as u64))
    }
    fn shape(rule: LabelRule) -> Shape {
        Shape {
            sequence: 4,
            logical_vocab: 10,
            label_rule: rule,
        }
    }
    fn queries(s: Shape) -> Queries {
        let k = s.vocab_bits().unwrap();
        let ns = s.sequence_bits().unwrap();
        Queries {
            forward: (0..k + ns).map(e).collect(),
            scatter_vocab: (20..20 + k).map(e).collect(),
            target: (40..40 + k + ns).map(e).collect(),
        }
    }
    fn labels(rule: LabelRule, ids: &[u32]) -> Vec<u32> {
        match rule {
            LabelRule::RowAligned => ids.to_vec(),
            LabelRule::ShiftedNextToken => ids[1..].to_vec(),
        }
    }
    // Independent dense truth-table oracle used only on tiny fixtures.
    fn mle(mut table: Vec<E>, point: &[E]) -> E {
        assert_eq!(table.len(), 1 << point.len());
        for &r in point {
            table = table
                .chunks_exact(2)
                .map(|p| p[0] * (E::one() - r) + p[1] * r)
                .collect();
        }
        table[0]
    }
    fn oracle(s: Shape, qs: &Queries, ids: &[u32], label: &[u32], q: &[E]) -> [E; 3] {
        let v = s.storage_vocab().unwrap();
        let mut forward = vec![E::zero(); s.sequence * v];
        let mut target = vec![E::zero(); s.sequence * v];
        let mut scatter = vec![E::zero(); v];
        for (i, &id) in ids.iter().enumerate() {
            forward[i * v + id as usize] = E::one();
            scatter[id as usize] += q[i];
        }
        for (i, &id) in label.iter().enumerate() {
            target[i * v + id as usize] = E::one();
        }
        [
            mle(forward, &qs.forward),
            mle(scatter, &qs.scatter_vocab),
            mle(target, &qs.target),
        ]
    }
    #[test]
    fn indexed_embedding_endpoints_match_dense_oracles_for_both_label_rules() {
        for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
            let s = shape(rule);
            let qs = queries(s);
            let ids = [2, 1, 2, 9];
            let ls = labels(rule, &ids);
            let q: Vec<_> = (100..104).map(e).collect();
            let c = compile(s, &qs, &ids, &ls, &q).unwrap();
            c.circuit.check().unwrap();
            assert!(c.circuit.program.shape_ok());
            assert_eq!(c.outputs(), oracle(s, &qs, &ids, &ls, &q));
            assert_eq!(c.groups.len(), 4);
            assert_eq!(c.q_wires.len(), 8);
        }
    }
    #[test]
    fn indexed_embedding_repeated_tokens_sum_instead_of_overwriting() {
        let s = shape(LabelRule::ShiftedNextToken);
        let qs = queries(s);
        let ids = [2, 2, 2, 9];
        let q: Vec<_> = (20..24).map(e).collect();
        let c = compile(s, &qs, &ids, &ids[1..], &q).unwrap();
        c.circuit.check().unwrap();
        let mut wrong = vec![E::zero(); s.storage_vocab().unwrap()];
        for (i, &id) in ids.iter().enumerate() {
            wrong[id as usize] = q[i];
        }
        assert_ne!(c.outputs()[1], mle(wrong, &qs.scatter_vocab));
        assert_eq!(c.outputs()[1], oracle(s, &qs, &ids, &ids[1..], &q)[1]);
    }
    #[test]
    fn indexed_embedding_private_inputs_do_not_change_approved_constraints() {
        for rule in [LabelRule::RowAligned, LabelRule::ShiftedNextToken] {
            let s = shape(rule);
            let qs = queries(s);
            let ids = [9, 0, 9, 8];
            let zeros = [0; 4];
            let a = compile(
                s,
                &qs,
                &ids,
                &labels(rule, &ids),
                &(10..14).map(e).collect::<Vec<_>>(),
            )
            .unwrap();
            let b = compile(s, &qs, &zeros, &labels(rule, &zeros), &[E::zero(); 4]).unwrap();
            assert_eq!(a.circuit.program, b.circuit.program);
            assert_eq!(a.groups, b.groups);
            assert_eq!(a.output_wires, b.output_wires);
            assert_eq!(a.circuit.program.digest(), b.circuit.program.digest());
        }
    }
    #[test]
    fn indexed_embedding_all_output_limbs_and_q_are_constrained() {
        let s = shape(LabelRule::ShiftedNextToken);
        let ids = [2, 1, 2, 9];
        let c = compile(
            s,
            &queries(s),
            &ids,
            &ids[1..],
            &(10..14).map(e).collect::<Vec<_>>(),
        )
        .unwrap();
        for w in c.output_wires.into_iter().chain(c.q_wires.iter().copied()) {
            let mut bad = c.clone();
            bad.circuit.witness[w] += B::one();
            assert!(bad.circuit.check().is_err(), "wire {w} was not constrained");
        }
    }
    #[test]
    fn indexed_embedding_shifted_final_target_row_is_zero() {
        let s = shape(LabelRule::ShiftedNextToken);
        let mut qs = queries(s);
        let k = s.vocab_bits().unwrap();
        qs.target[k..].fill(E::one()); // sequence row three, omitted from shifted loss
        let ids = [2, 1, 2, 9];
        let c = compile(s, &qs, &ids, &ids[1..], &[E::zero(); 4]).unwrap();
        c.circuit.check().unwrap();
        assert_eq!(c.outputs()[2], E::zero());
        let row = shape(LabelRule::RowAligned);
        let row_c = compile(row, &qs, &ids, &ids, &[E::zero(); 4]).unwrap();
        row_c.circuit.check().unwrap();
        assert_ne!(row_c.outputs()[2], E::zero());
    }
    #[test]
    fn indexed_embedding_bad_public_queries_lengths_and_private_labels_reject() {
        let s = shape(LabelRule::ShiftedNextToken);
        let qs = queries(s);
        let ids = [2, 1, 2, 9];
        for which in 0..3 {
            let mut bad = qs.clone();
            match which {
                0 => {
                    bad.forward.pop();
                }
                1 => {
                    bad.scatter_vocab.pop();
                }
                _ => {
                    bad.target.pop();
                }
            }
            assert_eq!(
                compile(s, &bad, &ids, &ids[1..], &[E::zero(); 4]).err(),
                Some(Error::Challenge)
            );
        }
        assert_eq!(
            compile(s, &qs, &ids, &ids[1..], &[E::zero(); 3]).err(),
            Some(Error::Length)
        );
        let bad = compile(s, &qs, &ids, &[1, 2, 8], &[E::zero(); 4]).unwrap();
        assert!(bad.circuit.check().is_err());
        assert_eq!(
            compile(s, &qs, &[2, 1, 2, 10], &[1, 2, 10], &[E::zero(); 4]).err(),
            Some(Error::Token(token::Error::TokenRange))
        );
    }
    #[test]
    fn indexed_embedding_sequence128_full_vocab_scales_only_with_id_bits() {
        let s = Shape {
            sequence: 128,
            logical_vocab: 128256,
            label_rule: LabelRule::ShiftedNextToken,
        };
        let ids: Vec<_> = (0..128).map(|i| [0, 128255, 42, 42][i % 4]).collect();
        let c = compile(
            s,
            &queries(s),
            &ids,
            &ids[1..],
            &(0..128).map(e).collect::<Vec<_>>(),
        )
        .unwrap();
        c.circuit.check().unwrap();
        assert!(c.circuit.witness.len() < 1 << 18);
        assert!(c.circuit.gate_count() < 1 << 18);
        let smaller = Shape {
            logical_vocab: 65536,
            ..s
        };
        let zeros = vec![0; 128];
        let small = compile(
            smaller,
            &queries(smaller),
            &zeros,
            &zeros[1..],
            &[E::zero(); 128],
        )
        .unwrap();
        // The next vocabulary bit adds per-position index/range and selector
        // work, not a sequence-by-vocabulary witness or constraint table.
        assert!(c.circuit.witness.len() > small.circuit.witness.len());
        assert!(c.circuit.witness.len() < small.circuit.witness.len() * 5 / 4);
        assert!(c.circuit.gate_count() > small.circuit.gate_count());
        assert!(c.circuit.gate_count() < small.circuit.gate_count() * 5 / 4);
    }
}
