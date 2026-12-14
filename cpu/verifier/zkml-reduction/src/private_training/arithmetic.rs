//! Direct linear/multiplication-gate frontend for private training.
//! No constraint matrices or legacy arithmetic-proof conversion are constructed.
use crate::adamw_ssa::{CircuitError, LinearGate, MulGate, Program};
use crate::goldilocks::Goldilocks as B;
use ark_ff::{One, Zero};
use std::collections::BTreeMap;
pub type Wire = usize;
pub type Linear = Vec<(Wire, B)>;
#[derive(Clone, Debug)]
pub struct Circuit {
    pub witness: Vec<B>,
    pub program: Program,
}
fn compact(terms: Linear) -> Linear {
    let mut coefficients = BTreeMap::<Wire, B>::new();
    for (w, c) in terms {
        *coefficients.entry(w).or_insert_with(B::zero) += c;
    }
    coefficients
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .collect()
}
impl Default for Circuit {
    fn default() -> Self {
        Self::new()
    }
}
impl Circuit {
    pub fn new() -> Self {
        let mut program = Program::empty(2);
        program.linear.push(LinearGate {
            left: 0,
            right: 0,
            out: 1,
            ca: B::zero(),
            cb: B::zero(),
            constant: B::zero(),
        });
        Self {
            witness: vec![B::one(), B::zero()],
            program,
        }
    }
    pub fn alloc(&mut self, value: B) -> Wire {
        let w = self.witness.len();
        self.witness.push(value);
        self.program.wires = self.witness.len();
        w
    }
    pub fn gate_count(&self) -> usize {
        self.program.linear.len() + self.program.mul.len()
    }
    pub fn check(&self) -> Result<(), CircuitError> {
        self.program.check(&self.witness)
    }
    pub fn linear(&mut self, terms: Linear) -> Wire {
        let terms = compact(terms);
        if terms.is_empty() {
            return 1;
        }
        if terms.len() == 1 && terms[0].1 == B::one() {
            return terms[0].0;
        }
        let (first, ca) = terms[0];
        let (second, cb) = terms.get(1).copied().unwrap_or((1, B::zero()));
        let mut out = self.alloc(ca * self.witness[first] + cb * self.witness[second]);
        self.program.linear.push(LinearGate {
            left: first,
            right: second,
            out,
            ca,
            cb,
            constant: B::zero(),
        });
        for &(right, cb) in terms.iter().skip(2) {
            let left = out;
            out = self.alloc(self.witness[left] + cb * self.witness[right]);
            self.program.linear.push(LinearGate {
                left,
                right,
                out,
                ca: B::one(),
                cb,
                constant: B::zero(),
            });
        }
        out
    }
    pub fn assert_zero(&mut self, terms: Linear) {
        let mut terms = compact(terms);
        if terms.is_empty() {
            return;
        }
        let (right, cb) = terms.pop().unwrap();
        let left = self.linear(terms);
        self.program.linear.push(LinearGate {
            left,
            right,
            out: 1,
            ca: B::one(),
            cb,
            constant: B::zero(),
        });
    }
    pub fn assert_product(&mut self, a: Linear, b: Linear, c: Linear) {
        let a = compact(a);
        let b = compact(b);
        let c = compact(c);
        if a.is_empty() || b.is_empty() {
            self.assert_zero(c);
            return;
        }
        if a == vec![(0, B::one())] {
            let mut terms = b;
            terms.extend(c.into_iter().map(|(w, v)| (w, -v)));
            self.assert_zero(terms);
            return;
        }
        if b == vec![(0, B::one())] {
            let mut terms = a;
            terms.extend(c.into_iter().map(|(w, v)| (w, -v)));
            self.assert_zero(terms);
            return;
        }
        // Booleanity is the direct gate w*w=w, rather than an expanded product.
        if c.is_empty() && a.len() == 1 && a[0].1 == B::one() {
            let w = a[0].0;
            if b == compact(vec![(w, B::one()), (0, -B::one())]) {
                self.program.mul.push(MulGate {
                    left: w,
                    right: w,
                    out: w,
                });
                return;
            }
        }
        let left = self.linear(a);
        let right = self.linear(b);
        let out = self.linear(c);
        self.program.mul.push(MulGate { left, right, out });
    }
    pub fn append_mapped(&mut self, child: &Circuit, map: &[Wire]) {
        assert_eq!(map.len(), child.witness.len());
        assert!(map.iter().all(|&w| w < self.witness.len()));
        assert_eq!(child.program.wires, child.witness.len());
        assert!(
            child.program.shape_ok(),
            "child program must have canonical shape"
        );
        // The enclosing kernel proves ONE only for parent wire0. Child
        // constants must retain that identity, rather than becoming ordinary
        // unconstrained parent inputs during composition.
        assert_eq!(map[0], 0, "child one wire must map to parent one");
        assert_eq!(map[1], 1, "child zero wire must map to parent zero");
        for g in &child.program.linear {
            self.program.linear.push(LinearGate {
                left: map[g.left],
                right: map[g.right],
                out: map[g.out],
                ca: g.ca,
                cb: g.cb,
                constant: g.constant,
            });
        }
        for g in &child.program.mul {
            self.program.mul.push(MulGate {
                left: map[g.left],
                right: map[g.right],
                out: map[g.out],
            });
        }
        self.program
            .byte_queries
            .extend(child.program.byte_queries.iter().map(|&w| map[w]));
        self.program.wires = self.witness.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expression(values: [u64; 4]) -> (Circuit, [Wire; 4], [Wire; 2], Wire) {
        let mut c = Circuit::new();
        let inputs = values.map(|x| c.alloc(B::from(x)));
        let products = [
            c.alloc(B::from(values[0] * values[1])),
            c.alloc(B::from(values[2] * values[3])),
        ];
        for i in 0..2 {
            c.assert_product(
                vec![(inputs[2 * i], B::one())],
                vec![(inputs[2 * i + 1], B::one())],
                vec![(products[i], B::one())],
            );
        }
        let output = c.alloc(B::from(values[0] * values[1] + values[2] * values[3]));
        c.assert_zero(vec![
            (output, B::one()),
            (products[0], -B::one()),
            (products[1], -B::one()),
        ]);
        (c, inputs, products, output)
    }

    #[test]
    fn direct_arithmetic_tiny_expression_rejects_altered_inputs_intermediates_and_output() {
        let (c, inputs, products, output) = expression([2, 3, 4, 5]);
        assert_eq!(c.witness[output], B::from(26u64));
        c.check().unwrap();
        for wire in inputs.into_iter().chain(products).chain([output]) {
            let mut bad = c.clone();
            bad.witness[wire] += B::one();
            assert!(bad.check().is_err(), "unbound arithmetic wire {wire}");
        }
        // Include affine helper wires, rather than testing only named outputs.
        for wire in output + 1..c.witness.len() {
            let mut bad = c.clone();
            bad.witness[wire] += B::one();
            assert!(bad.check().is_err(), "unbound helper wire {wire}");
        }
    }

    #[test]
    fn direct_arithmetic_program_is_independent_of_private_assignments() {
        let (a, _, _, _) = expression([2, 3, 4, 5]);
        let (b, _, _, _) = expression([7, 9, 11, 13]);
        a.check().unwrap();
        b.check().unwrap();
        assert_eq!(a.program, b.program);
        assert_eq!(a.program.digest(), b.program.digest());
        assert_ne!(a.witness, b.witness);
    }

    #[test]
    fn direct_arithmetic_compacts_zero_terms_and_enforces_linear_product_shortcuts() {
        let mut c = Circuit::new();
        let input = c.alloc(B::from(7u64));
        let before = c.gate_count();
        assert_eq!(c.linear(vec![]), 1);
        assert_eq!(
            c.linear(vec![(input, B::from(2u64)), (input, -B::from(2u64))]),
            1
        );
        assert_eq!(c.linear(vec![(input, B::one())]), input);
        c.assert_zero(vec![(input, B::one()), (input, -B::one())]);
        c.assert_product(vec![], vec![(input, B::one())], vec![]);
        assert_eq!(c.gate_count(), before);
        let equal = c.alloc(B::from(7u64));
        c.assert_product(
            vec![(0, B::one())],
            vec![(input, B::one())],
            vec![(equal, B::one())],
        );
        let zero = c.alloc(B::zero());
        c.assert_product(vec![(input, B::one())], vec![], vec![(zero, B::one())]);
        c.check().unwrap();
        for wire in [equal, zero] {
            let mut bad = c.clone();
            bad.witness[wire] += B::one();
            assert!(bad.check().is_err());
        }
        let mut impossible = Circuit::new();
        impossible.assert_zero(vec![(0, B::one())]);
        assert!(impossible.check().is_err());
    }

    #[test]
    fn direct_arithmetic_boolean_shortcut_and_reserved_constants_are_enforced() {
        for value in [0u64, 1] {
            let mut c = Circuit::new();
            let bit = c.alloc(B::from(value));
            c.assert_product(
                vec![(bit, B::one())],
                vec![(0, -B::one()), (bit, B::one())],
                vec![],
            );
            assert_eq!(
                c.program.mul.last(),
                Some(&MulGate {
                    left: bit,
                    right: bit,
                    out: bit
                })
            );
            c.check().unwrap();
            c.witness[bit] = B::from(2u64);
            assert!(c.check().is_err());
        }
        for (wire, wrong) in [(0, B::zero()), (1, B::one())] {
            let mut c = Circuit::new();
            c.witness[wire] = wrong;
            assert!(c.check().is_err());
        }
    }

    #[test]
    fn direct_arithmetic_child_remapping_preserves_every_gate_and_byte_query() {
        let (mut child, inputs, _, output) = expression([2, 3, 4, 5]);
        child.program.byte_queries.extend([inputs[0], output]);
        child.check().unwrap();
        let mut parent = Circuit::new();
        parent.alloc(B::from(99u64)); // deliberately offset every child input
        let mut mapping = vec![0, 1];
        mapping.extend(child.witness.iter().skip(2).map(|&v| parent.alloc(v)));
        let old_linear = parent.program.linear.len();
        let old_mul = parent.program.mul.len();
        parent.append_mapped(&child, &mapping);
        parent.check().unwrap();
        assert_eq!(
            parent.program.linear.len(),
            old_linear + child.program.linear.len()
        );
        assert_eq!(parent.program.mul.len(), old_mul + child.program.mul.len());
        for (actual, expected) in parent.program.linear[old_linear..]
            .iter()
            .zip(&child.program.linear)
        {
            assert_eq!(
                actual,
                &LinearGate {
                    left: mapping[expected.left],
                    right: mapping[expected.right],
                    out: mapping[expected.out],
                    ca: expected.ca,
                    cb: expected.cb,
                    constant: expected.constant
                }
            );
        }
        for (actual, expected) in parent.program.mul[old_mul..].iter().zip(&child.program.mul) {
            assert_eq!(
                actual,
                &MulGate {
                    left: mapping[expected.left],
                    right: mapping[expected.right],
                    out: mapping[expected.out]
                }
            );
        }
        assert_eq!(
            parent.program.byte_queries,
            child
                .program
                .byte_queries
                .iter()
                .map(|&w| mapping[w])
                .collect::<Vec<_>>()
        );
        assert_eq!(parent.program.wires, parent.witness.len());
        parent.witness[mapping[output]] += B::one();
        assert!(parent.check().is_err());
    }

    #[test]
    fn direct_arithmetic_child_constants_cannot_be_rebound_to_private_parent_inputs() {
        let child = Circuit::new();
        for wrong_constant in 0..2 {
            let mut parent = Circuit::new();
            let private = parent.alloc(B::from(7u64));
            let mut map = [0, 1];
            map[wrong_constant] = private;
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    parent.append_mapped(&child, &map);
                }))
                .is_err()
            );
        }
    }
}
