//! Exact binary32 AdamW as typed arithmetic SSA. No constraint-matrix frontend.
//! Private recipe, numerical conversion and proxy relations share these gates.
//! Retained arithmetic modes preserve their existing numerical/wire rules.

use crate::goldilocks::Goldilocks as B;
use ark_ff::{Field, One, PrimeField, Zero};
use std::collections::HashMap;

/// Frozen compiled-CPU optimizer with explicit FP32 input/output FTZ.
pub mod compiled_optimizer;
/// Standard E4M3FN/RNE conversion for the separately pinned compiled CPU profile.
pub mod fp8_conversion;
pub mod learning_rate_policy;
pub mod native_numeric;
pub mod native_optimizer;
pub mod native_optimizer_raw;
/// Provisional v2 relation with an explicitly committed, private FP32 recipe.
/// Both updates use the same committed private recipe.
pub mod private_recipe;
pub mod private_updated_shadow;
pub(crate) mod reference;
pub type Wire = usize;
pub type Linear = Vec<(Wire, B)>;
/// Arithmetic implementations of the same finite binary32 relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RangeMode {
    /// Small-byte membership is discharged by the composed private LogUp-GKR
    /// proof. Arithmetic gates alone do not discharge byte membership.
    ByteLookupGkr = 6,
}
impl RangeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::ByteLookupGkr => "exact-fp32-private-byte-logup-gkr",
        }
    }
}
/// SHA256 of the canonical numerical_relation, with the agreed profile domain
/// prefix. The coefficients below implement this profile, not a GPU profile.
pub const NUMERICAL_PROFILE_SHA256: [u8; 32] = [
    0x04, 0xcc, 0xf3, 0x0c, 0x97, 0x9e, 0x7d, 0xf8, 0x85, 0x28, 0x54, 0x2f, 0x82, 0x57, 0x6a, 0x18,
    0x60, 0x65, 0xce, 0xa2, 0xc2, 0x8a, 0xa4, 0x0b, 0xf5, 0xcd, 0x25, 0x3f, 0x69, 0x5e, 0x82, 0x18,
];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearGate {
    pub left: Wire,
    pub right: Wire,
    pub out: Wire,
    pub ca: B,
    pub cb: B,
    pub constant: B,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MulGate {
    pub left: Wire,
    pub right: Wire,
    pub out: Wire,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub wires: usize,
    pub linear: Vec<LinearGate>,
    pub mul: Vec<MulGate>,
    pub byte_queries: Vec<Wire>,
}
pub const MAX_PROGRAM_VARIABLES: usize = 22;
impl Program {
    pub fn empty(wires: usize) -> Self {
        Self {
            wires,
            linear: vec![],
            mul: vec![],
            byte_queries: vec![],
        }
    }
    pub fn shape_ok(&self) -> bool {
        self.wires >= 2
            && self.wires <= 1 << MAX_PROGRAM_VARIABLES
            && self.linear.len() <= 1 << MAX_PROGRAM_VARIABLES
            && self.mul.len() <= 1 << MAX_PROGRAM_VARIABLES
            && self.byte_queries.len() <= 1 << MAX_PROGRAM_VARIABLES
            && self
                .linear
                .iter()
                .all(|g| g.left < self.wires && g.right < self.wires && g.out < self.wires)
            && self
                .mul
                .iter()
                .all(|g| g.left < self.wires && g.right < self.wires && g.out < self.wires)
            && self.byte_queries.iter().all(|&w| w < self.wires)
            && self.linear.first()
                == Some(&LinearGate {
                    left: 0,
                    right: 0,
                    out: 1,
                    ca: B::zero(),
                    cb: B::zero(),
                    constant: B::zero(),
                })
    }
    pub fn check(&self, witness: &[B]) -> Result<(), CircuitError> {
        if !self.shape_ok() || witness.len() != self.wires {
            return Err(CircuitError::Shape);
        }
        if witness[0] != B::one() || !witness[1].is_zero() {
            return Err(CircuitError::Unsatisfied(usize::MAX));
        }
        for (i, g) in self.linear.iter().enumerate() {
            if witness[g.out] != g.ca * witness[g.left] + g.cb * witness[g.right] + g.constant {
                return Err(CircuitError::Unsatisfied(i));
            }
        }
        for (i, g) in self.mul.iter().enumerate() {
            if witness[g.out] != witness[g.left] * witness[g.right] {
                return Err(CircuitError::Unsatisfied(self.linear.len() + i));
            }
        }
        if self
            .byte_queries
            .iter()
            .any(|&w| witness[w].into_bigint().0[0] > 255)
        {
            return Err(CircuitError::Arithmetic("byte lookup membership"));
        }
        Ok(())
    }
    pub fn digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"ADAMW-TYPED-SSA-v1;wire0=1;wire1=0\0");
        for n in [
            self.wires,
            self.linear.len(),
            self.mul.len(),
            self.byte_queries.len(),
        ] {
            h.update((n as u64).to_le_bytes());
        }
        for g in &self.linear {
            for n in [g.left, g.right, g.out] {
                h.update((n as u64).to_le_bytes());
            }
            for c in [g.ca, g.cb, g.constant] {
                h.update(c.into_bigint().0[0].to_le_bytes());
            }
        }
        for g in &self.mul {
            for n in [g.left, g.right, g.out] {
                h.update((n as u64).to_le_bytes());
            }
        }
        for &w in &self.byte_queries {
            h.update((w as u64).to_le_bytes());
        }
        h.finalize().into()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordWires {
    pub raw: Wire,
    pub bits: [Wire; 32],
}
#[derive(Clone, Debug)]
pub struct Circuit {
    pub witness: Vec<B>,
    pub program: Program,
    pub inputs: Vec<WordWires>,
    pub outputs: Vec<WordWires>,
}
impl Circuit {
    pub fn check(&self) -> Result<(), CircuitError> {
        self.program.check(&self.witness)
    }
    pub(crate) fn allocate(&mut self, v: B) -> Wire {
        let w = self.witness.len();
        self.witness.push(v);
        self.program.wires = self.witness.len();
        w
    }
    pub(crate) fn linear_sum(&mut self, terms: Linear) -> Wire {
        let mut terms = terms.into_iter().filter(|(_, c)| !c.is_zero());
        let Some((first, ca)) = terms.next() else {
            return 1;
        };
        let Some((second, cb)) = terms.next() else {
            if ca == B::one() {
                return first;
            }
            let out = self.allocate(ca * self.witness[first]);
            self.program.linear.push(LinearGate {
                left: first,
                right: 1,
                out,
                ca,
                cb: B::zero(),
                constant: B::zero(),
            });
            return out;
        };
        let mut out = self.allocate(ca * self.witness[first] + cb * self.witness[second]);
        self.program.linear.push(LinearGate {
            left: first,
            right: second,
            out,
            ca,
            cb,
            constant: B::zero(),
        });
        for (right, cb) in terms {
            let left = out;
            out = self.allocate(self.witness[left] + cb * self.witness[right]);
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
    pub(crate) fn product(&mut self, left: Wire, right: Wire) -> Wire {
        let out = self.allocate(self.witness[left] * self.witness[right]);
        self.program.mul.push(MulGate { left, right, out });
        out
    }
    pub(crate) fn assert_equal(&mut self, left: Wire, right: Wire) {
        self.program.linear.push(LinearGate {
            left,
            right,
            out: 1,
            ca: B::one(),
            cb: -B::one(),
            constant: B::zero(),
        });
    }
    pub(crate) fn assert_boolean(&mut self, w: Wire) {
        self.program.mul.push(MulGate {
            left: w,
            right: w,
            out: w,
        });
    }
}
#[derive(Clone, Debug)]
pub struct AdamwInput {
    pub weights: Vec<u32>,
    pub gradients: [Vec<u32>; 2],
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CircuitError {
    Shape,
    Arithmetic(&'static str),
    Unsatisfied(usize),
}

pub fn evaluate(l: &Linear, w: &[B]) -> B {
    l.iter().map(|&(i, c)| w[i] * c).sum()
}

#[derive(Clone)]
struct UInt {
    limbs: Vec<Wire>,
}
#[derive(Clone)]
struct Decoded {
    sign: Wire,
    mag: UInt,
}
/// One trusted graph-compilation invocation's ordinary finite decode cache.
/// It is never serialized or supplied by the prover/verifier wire protocol.
/// Graph::compile_with_lowering creates a new cache locally and never shares it
/// across circuits. Only constrained parent raw-wire identity is a cache key;
/// virtual midpoint endpoints deliberately retain their uncached policy.
#[derive(Default)]
pub(crate) struct SharedDecodeCache {
    decoded: HashMap<Wire, Decoded>,
    poisoned: bool,
}

/// Append the existing exact operation constraints to an already constrained
/// graph circuit, retaining ordinary decode wires between arithmetic nodes.
/// Zero/one remain the parent circuit's pinned wires; other operation constants
/// are rebuilt, so this optimization does not depend on private-value equality.
pub(crate) fn append_operation_with_shared_decodes(
    parent: &mut crate::private_training::arithmetic::Circuit,
    cache: &mut SharedDecodeCache,
    op: Op,
    a: &WordWires,
    b: Option<&WordWires>,
    c: Option<&WordWires>,
    result: u32,
) -> Result<WordWires, CircuitError> {
    if cache.poisoned {
        return Err(CircuitError::Arithmetic("poisoned shared decode cache"));
    }
    // All words originate in the graph allocator or a previous exact operation.
    // Reject malformed indices before moving the parent vectors into Builder.
    if parent.witness.len() < 2
        || parent.program.wires != parent.witness.len()
        || parent.witness[0] != B::one()
        || !parent.witness[1].is_zero()
        || [Some(a), b, c].into_iter().flatten().any(|w| {
            std::iter::once(w.raw)
                .chain(w.bits)
                .any(|i| i >= parent.witness.len())
        })
    {
        cache.poisoned = true;
        return Err(CircuitError::Shape);
    }
    let mut builder = Builder {
        c: Circuit {
            witness: std::mem::take(&mut parent.witness),
            program: std::mem::replace(&mut parent.program, Program::empty(2)),
            inputs: vec![],
            outputs: vec![],
        },
        constants: HashMap::from([(0u64, 1usize), (1u64, 0usize)]),
        decoded: std::mem::take(&mut cache.decoded),
        range_mode: RangeMode::ByteLookupGkr,
    };
    let result = builder.constrain_op(op, a, b, c, result);
    // Restore even on error. A partially built graph must never become a valid
    // Compiled result or recover by retrying the cache after constructor refusal.
    parent.witness = builder.c.witness;
    parent.program = builder.c.program;
    cache.decoded = builder.decoded;
    let limit = 1usize << MAX_PROGRAM_VARIABLES;
    if parent.program.wires > limit
        || parent.program.linear.len() > limit
        || parent.program.mul.len() > limit
        || parent.program.byte_queries.len() > limit
    {
        cache.poisoned = true;
        return Err(CircuitError::Shape);
    }
    if result.is_err() {
        cache.poisoned = true;
    }
    result
}

struct Builder {
    c: Circuit,
    constants: HashMap<u64, Wire>,
    decoded: HashMap<Wire, Decoded>,
    range_mode: RangeMode,
}
impl Builder {
    fn new() -> Self {
        Self::new_with_range_mode(RangeMode::ByteLookupGkr)
    }
    fn new_with_range_mode(range_mode: RangeMode) -> Self {
        let mut b = Self {
            c: Circuit {
                witness: vec![B::one()],
                program: Program::empty(1),
                inputs: vec![],
                outputs: vec![],
            },
            constants: HashMap::new(),
            decoded: HashMap::new(),
            range_mode,
        };
        b.constants.insert(1, 0);
        b.constant(0);
        b
    }

    fn alloc(&mut self, v: B) -> Wire {
        self.c.allocate(v)
    }
    fn value(&self, w: Wire) -> u64 {
        self.c.witness[w].into_bigint().0[0]
    }

    fn linear(&mut self, l: Linear) -> Wire {
        self.c.linear_sum(l)
    }
    fn equal(&mut self, a: Wire, b: Wire) {
        self.c.assert_equal(a, b);
    }
    fn assert_zero(&mut self, w: Wire) {
        let z = self.constant(0);
        self.equal(w, z);
    }
    fn constant(&mut self, v: u64) -> Wire {
        if let Some(&w) = self.constants.get(&v) {
            return w;
        }
        let w = self.alloc(B::from(v));
        self.c.program.linear.push(LinearGate {
            left: 0,
            right: 0,
            out: w,
            ca: B::zero(),
            cb: B::zero(),
            constant: B::from(v),
        });
        self.constants.insert(v, w);
        w
    }
    fn boolean(&mut self, v: bool) -> Wire {
        let w = self.alloc(B::from(v as u64));
        self.c.assert_boolean(w);
        w
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        self.c.product(a, b)
    }
    fn not(&mut self, a: Wire) -> Wire {
        self.linear(vec![(0, B::one()), (a, -B::one())])
    }
    fn xor(&mut self, a: Wire, b: Wire) -> Wire {
        let ab = self.mul(a, b);
        self.linear(vec![(a, B::one()), (b, B::one()), (ab, -B::from(2u64))])
    }
    fn select(&mut self, s: Wire, a: Wire, b: Wire) -> Wire {
        let v = if self.value(s) == 1 {
            self.c.witness[a]
        } else {
            self.c.witness[b]
        };
        let o = self.alloc(v);
        {
            let left_value = self.c.linear_sum(vec![(s, B::one())]);
            let right_value = self.c.linear_sum(vec![(a, B::one()), (b, -B::one())]);
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(vec![(o, B::one()), (b, -B::one())]);
            self.c.assert_equal(product, expected);
        }
        o
    }
    fn bits(&mut self, value: u64, n: usize) -> (Wire, Vec<Wire>) {
        let w = self.alloc(B::from(value));
        let mut l = vec![(w, -B::one())];
        let mut bits = Vec::new();
        for k in 0..n {
            let bit = self.boolean((value >> k) & 1 == 1);
            l.push((bit, B::from(1u64 << k)));
            bits.push(bit);
        }
        {
            let left_value = self.c.linear_sum(l);
            let product = left_value;
            let expected = self.c.linear_sum(vec![]);
            self.c.assert_equal(product, expected);
        }
        (w, bits)
    }
    fn range(&mut self, value: u64, n: usize) -> Wire {
        if self.range_mode != RangeMode::ByteLookupGkr {
            return self.bits(value, n).0;
        }
        // All current integer limbs are at most 23 bits. Keep the general
        // integer reconstruction below p, rather than permitting field wrap.
        assert!(n <= 63, "byte range reconstruction must be below the field");
        let w = self.alloc(B::from(value));
        let mut reconstruction = vec![(w, -B::one())];
        for offset in (0..n).step_by(8) {
            let width = (n - offset).min(8);
            let limb = self.alloc(B::from((value >> offset) & ((1u64 << width) - 1)));
            self.c.program.byte_queries.push(limb);
            if width < 8 {
                // h in [0,255] AND 2^(8-width)*h in [0,255] implies
                // h < 2^width. A deterministic width tag would be unsafe:
                // an initially unbounded field value could alias another tag.
                let scaled = self.linear(vec![(limb, B::from(1u64 << (8 - width)))]);
                self.c.program.byte_queries.push(scaled);
            }
            reconstruction.push((limb, B::from(1u64 << offset)));
        }
        {
            let left_value = self.c.linear_sum(reconstruction);
            let product = left_value;
            let expected = self.c.linear_sum(vec![]);
            self.c.assert_equal(product, expected);
        }
        w
    }
    fn is_zero(&mut self, w: Wire) -> Wire {
        let x = self.c.witness[w];
        let z = self.boolean(x.is_zero());
        let inv = self.alloc(x.inverse().unwrap_or(B::zero()));
        // MUTATION: deleting either implication fails
        // `zero_indicator_cannot_lie` (executed Oct21). The forged nonzero
        // claim changes BOTH selector and inverse, isolating the second gate.
        {
            let left_value = self.c.linear_sum(vec![(w, B::one())]);
            let right_value = self.c.linear_sum(vec![(inv, B::one())]);
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(vec![(0, B::one()), (z, -B::one())]);
            self.c.assert_equal(product, expected);
        }
        {
            let left_value = self.c.linear_sum(vec![(w, B::one())]);
            let right_value = self.c.linear_sum(vec![(z, B::one())]);
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(vec![]);
            self.c.assert_equal(product, expected);
        }
        z
    }
    fn word(&mut self, raw: u32) -> WordWires {
        let (w, b) = self.bits(raw as u64, 32);
        WordWires {
            raw: w,
            bits: b.try_into().unwrap(),
        }
    }
    fn const_word(&mut self, raw: u32) -> WordWires {
        let w = self.word(raw);
        let c = self.constant(raw as u64);
        self.equal(w.raw, c);
        w
    }
    fn pad(&mut self, a: &UInt, n: usize) -> UInt {
        let mut x = a.clone();
        x.limbs.resize(n, self.constant(0));
        x
    }
    fn uint_select(&mut self, s: Wire, a: &UInt, b: &UInt) -> UInt {
        let n = a.limbs.len().max(b.limbs.len());
        let a = self.pad(a, n);
        let b = self.pad(b, n);
        UInt {
            limbs: (0..n)
                .map(|i| self.select(s, a.limbs[i], b.limbs[i]))
                .collect(),
        }
    }
    fn uint_zero(&mut self, a: &UInt) -> Wire {
        let mut out = 0;
        for &w in &a.limbs {
            let z = self.is_zero(w);
            out = self.mul(out, z);
        }
        out
    }
    fn uint_add(&mut self, a: &UInt, b: &UInt) -> UInt {
        let n = a.limbs.len().max(b.limbs.len());
        let a = self.pad(a, n);
        let b = self.pad(b, n);
        let mut carry = self.constant(0);
        let mut out = Vec::new();
        for i in 0..n {
            let v = self.value(a.limbs[i]) + self.value(b.limbs[i]) + self.value(carry);
            let lo = self.range(v & 65535, 16);
            let hi = self.boolean(v >> 16 != 0);
            {
                let left_value = self.c.linear_sum(vec![
                    (a.limbs[i], B::one()),
                    (b.limbs[i], B::one()),
                    (carry, B::one()),
                    (lo, -B::one()),
                    (hi, -B::from(65536u64)),
                ]);
                let product = left_value;
                let expected = self.c.linear_sum(vec![]);
                self.c.assert_equal(product, expected);
            }
            out.push(lo);
            carry = hi;
        }
        out.push(carry);
        UInt { limbs: out }
    }
    /// Unsigned subtraction modulo 2^(16n), with the final borrow returned.
    fn uint_sub(&mut self, a: &UInt, b: &UInt) -> (UInt, Wire) {
        let n = a.limbs.len().max(b.limbs.len());
        let a = self.pad(a, n);
        let b = self.pad(b, n);
        let mut borrow = self.constant(0);
        let mut out = Vec::new();
        for i in 0..n {
            let v = self.value(a.limbs[i]) as i64
                - self.value(b.limbs[i]) as i64
                - self.value(borrow) as i64;
            let lo = self.range((v & 65535) as u64, 16);
            let hi = self.boolean(v < 0);
            // All terms are integers of magnitude <2^18; no modular alias exists.
            {
                let left_value = self.c.linear_sum(vec![
                    (a.limbs[i], B::one()),
                    (b.limbs[i], -B::one()),
                    (borrow, -B::one()),
                    (lo, -B::one()),
                    (hi, B::from(65536u64)),
                ]);
                let product = left_value;
                let expected = self.c.linear_sum(vec![]);
                self.c.assert_equal(product, expected);
            }
            out.push(lo);
            borrow = hi;
        }
        (UInt { limbs: out }, borrow)
    }
    fn uint_mul(&mut self, a: &UInt, b: &UInt) -> UInt {
        let na = a.limbs.len();
        let nb = b.limbs.len();
        let n = na + nb;
        // <=72 summands below2^32 plus a <=23-bit carry: every side <2^40<p.
        assert!(na <= 72 && nb <= 72);
        let mut columns = vec![Vec::new(); n];
        for i in 0..na {
            for j in 0..nb {
                columns[i + j].push(self.mul(a.limbs[i], b.limbs[j]));
            }
        }
        let mut carry = self.constant(0);
        let mut out = Vec::new();
        for column in columns {
            let v = column.iter().map(|&w| self.value(w)).sum::<u64>() + self.value(carry);
            let lo = self.range(v & 65535, 16);
            let hi = self.range(v >> 16, 23);
            let mut l = column.iter().map(|&w| (w, B::one())).collect::<Vec<_>>();
            l.extend([(carry, B::one()), (lo, -B::one()), (hi, -B::from(65536u64))]);
            {
                let left_value = self.c.linear_sum(l);
                let product = left_value;
                let expected = self.c.linear_sum(vec![]);
                self.c.assert_equal(product, expected);
            }
            out.push(lo);
            carry = hi;
        }
        self.assert_zero(carry);
        UInt { limbs: out }
    }
    fn uint_shift(&mut self, a: &UInt, k: usize) -> UInt {
        let extra = k / 16;
        let rem = k % 16;
        let mut out = vec![self.constant(0); extra];
        if rem == 0 {
            out.extend(a.limbs.iter().copied());
            return UInt { limbs: out };
        }
        let mut carry = self.constant(0);
        for &w in &a.limbs {
            let v = (self.value(w) << rem) + self.value(carry);
            let lo = self.range(v & 65535, 16);
            let hi = self.range(v >> 16, rem);
            {
                let left_value = self.c.linear_sum(vec![
                    (w, B::from(1u64 << rem)),
                    (carry, B::one()),
                    (lo, -B::one()),
                    (hi, -B::from(65536u64)),
                ]);
                let product = left_value;
                let expected = self.c.linear_sum(vec![]);
                self.c.assert_equal(product, expected);
            }
            out.push(lo);
            carry = hi;
        }
        out.push(carry);
        UInt { limbs: out }
    }
    fn trim_public(&mut self, a: &UInt, n: usize) -> UInt {
        for &w in a.limbs.iter().skip(n) {
            self.assert_zero(w);
        }
        self.pad(
            &UInt {
                limbs: a.limbs.iter().take(n).copied().collect(),
            },
            n,
        )
    }
    fn uint_eq(&mut self, a: &UInt, b: &UInt) -> Wire {
        let n = a.limbs.len().max(b.limbs.len());
        let a = self.pad(a, n);
        let b = self.pad(b, n);
        let mut eq = 0;
        for i in 0..n {
            let d = self.linear(vec![(a.limbs[i], B::one()), (b.limbs[i], -B::one())]);
            let z = self.is_zero(d);
            eq = self.mul(eq, z);
        }
        eq
    }
    fn midpoint_bounds(&mut self, y: &WordWires) -> (UInt, UInt) {
        // Ordered positive raw words are adjacent representable magnitudes. The
        // successor of maxfinite is the virtual finite point2^128, used only as
        // an overflow rounding boundary, never admitted as an output.
        let magraw = self.linear((0..31).map(|i| (y.bits[i], B::from(1u64 << i))).collect());
        let zero = self.is_zero(magraw);
        let raw = self.value(magraw) as u32;
        let prev = self.word(raw.saturating_sub(1));
        let diff = self.linear(vec![(magraw, B::one()), (0, -B::one())]);
        let z = self.constant(0);
        let selected = self.select(zero, z, diff);
        self.equal(prev.raw, selected);
        let next = self.word(raw + 1);
        let plus = self.linear(vec![(magraw, B::one()), (0, B::one())]);
        self.equal(next.raw, plus);
        let p = self.decode(&prev, true).mag;
        let n = self.decode(&next, true).mag;
        let o = self.decode(y, false).mag;
        (self.uint_add(&p, &o), self.uint_add(&o, &n))
    }
    fn decode(&mut self, w: &WordWires, virtual_endpoint: bool) -> Decoded {
        if !virtual_endpoint {
            if let Some(d) = self.decoded.get(&w.raw) {
                return d.clone();
            }
        }
        let exp = self.linear(
            (23..31)
                .map(|i| (w.bits[i], B::from(1u64 << (i - 23))))
                .collect(),
        );
        if !virtual_endpoint {
            let mut all = 0;
            for i in 23..31 {
                all = self.mul(all, w.bits[i]);
            }
            // MUTATION: deletion fails the Inf*0 domain case (executed Oct21).
            self.assert_zero(all);
        }
        let sub = self.is_zero(exp);
        let normal = self.not(sub);
        let mant = self.linear(
            (0..23)
                .map(|i| (w.bits[i], B::from(1u64 << i)))
                .chain([(normal, B::from(1u64 << 23))])
                .collect(),
        );
        let mv = self.value(mant);
        let mlo = self.range(mv & 65535, 16);
        let mhi = self.range(mv >> 16, 8);
        let rec = self.linear(vec![(mlo, B::one()), (mhi, B::from(65536u64))]);
        self.equal(mant, rec);
        let shift = self.linear(vec![(exp, B::one()), (0, -B::one()), (sub, B::one())]);
        let (sw, sbits) = self.bits(self.value(shift), 8);
        self.equal(sw, shift);
        let mut mag = self.pad(
            &UInt {
                limbs: vec![mlo, mhi],
            },
            18,
        );
        for (k, &s) in sbits.iter().enumerate() {
            let shifted = self.uint_shift(&mag, 1usize << k);
            // 18limbs cover even the virtual2^128 endpoint (bit277).
            let shifted = self.pad(&shifted, shifted.limbs.len().max(18));
            let old = self.pad(&mag, shifted.limbs.len());
            let selected = self.uint_select(s, &shifted, &old);
            mag = self.trim_public(&selected, 18);
        }
        let d = Decoded {
            sign: w.bits[31],
            mag,
        };
        if !virtual_endpoint {
            self.decoded.insert(w.raw, d.clone());
        }
        d
    }
    fn signed_add(&mut self, a: &Decoded, b: &Decoded) -> Decoded {
        let (_, borrow) = self.uint_sub(&a.mag, &b.mag);
        let ge = self.not(borrow);
        let big = self.uint_select(ge, &a.mag, &b.mag);
        let small = self.uint_select(ge, &b.mag, &a.mag);
        let (diff, br) = self.uint_sub(&big, &small);
        self.assert_zero(br);
        let sum = self.uint_add(&a.mag, &b.mag);
        let xor = self.xor(a.sign, b.sign);
        let same = self.not(xor);
        let mag = self.uint_select(same, &sum, &diff);
        let diff_sign = self.select(ge, a.sign, b.sign);
        let sign = self.select(same, a.sign, diff_sign);
        let exact_zero = self.uint_zero(&mag);
        let both_negative = self.mul(a.sign, b.sign);
        let sign = self.select(exact_zero, both_negative, sign);
        Decoded { sign, mag }
    }
    fn round_interval(&mut self, x: &UInt, lower: &UInt, upper: &UInt, y: &WordWires) {
        // MUTATION: deleting lower/upper comparisons or either tie exclusion
        // fails `exact_midpoints_and_subnormals` or the domain/tie cases
        // (all four deletions executed Oct21).
        let (_, below) = self.uint_sub(x, lower);
        self.assert_zero(below);
        let (_, above) = self.uint_sub(upper, x);
        self.assert_zero(above);
        let eqlo = self.uint_eq(x, lower);
        let eqhi = self.uint_eq(x, upper);
        let badlo = self.mul(eqlo, y.bits[0]);
        self.assert_zero(badlo);
        let badhi = self.mul(eqhi, y.bits[0]);
        self.assert_zero(badhi);
    }
    /// Tininess is a constrained integer comparison, never a witness hint.
    /// On the tiny branch force the claimed magnitude to zero and substitute
    /// zero into the ordinary RNE interval. The sign remains independently
    /// bound to the exact signed result. On the normal branch nothing changes.
    fn native_interval_numerator(&mut self, exact: &UInt, tiny: Wire, y: &WordWires) -> UInt {
        let magnitude = self.linear((0..31).map(|i| (y.bits[i], B::from(1u64 << i))).collect());
        let forbidden = self.mul(tiny, magnitude);
        self.assert_zero(forbidden);
        let zero = UInt {
            limbs: vec![self.constant(0)],
        };
        self.uint_select(tiny, &zero, exact)
    }
    fn constrain_op(
        &mut self,
        op: Op,
        a: &WordWires,
        b: Option<&WordWires>,
        c: Option<&WordWires>,
        result: u32,
    ) -> Result<WordWires, CircuitError> {
        let y = self.word(result);
        if matches!(op, Op::Sqrt) && matches!(self.range_mode, RangeMode::ByteLookupGkr) {
            crate::adamw_ssa_sqrt::append_compact_sqrt(&mut self.c, a, &y)
                .map_err(|_| CircuitError::Arithmetic("compact sqrt"))?;
            return Ok(y);
        }
        let da = self.decode(a, false);
        let db = b.map(|b| self.decode(b, false));
        let dc = c.map(|c| self.decode(c, false));
        let dy = self.decode(&y, false);
        let (lower, upper) = self.midpoint_bounds(&y);
        match op {
            Op::Add | Op::Sub => {
                let mut db = db.unwrap();
                if matches!(op, Op::Sub) {
                    db.sign = self.not(db.sign);
                }
                let exact = self.signed_add(&da, &db);
                // MUTATION: deleting exact sign binding admits +0 for -0+-0
                // and fails the domain/signed-zero test (executed Oct21).
                self.equal(dy.sign, exact.sign);
                let twice = self.uint_shift(&exact.mag, 1);
                self.round_interval(&twice, &lower, &upper, &y);
            }
            Op::Mul | Op::Fma | Op::NativeMul | Op::NativeFma => {
                let db = db.unwrap();
                let p = self.uint_mul(&da.mag, &db.mag);
                let ps = self.xor(da.sign, db.sign);
                let exact = if matches!(op, Op::Fma | Op::NativeFma) {
                    let dc = dc.unwrap();
                    let cm = self.uint_shift(&dc.mag, 149);
                    self.signed_add(
                        &Decoded { sign: ps, mag: p },
                        &Decoded {
                            sign: dc.sign,
                            mag: cm,
                        },
                    )
                } else {
                    Decoded { sign: ps, mag: p }
                };
                self.equal(dy.sign, exact.sign);
                let twice = self.uint_shift(&exact.mag, 1);
                let twice = if matches!(op, Op::NativeMul | Op::NativeFma) {
                    // Exact product/FMA magnitude is measured in units2^-298;
                    // minimum normal2^-126 is therefore exactly integer2^172.
                    let one = UInt {
                        limbs: vec![self.constant(1)],
                    };
                    let threshold = self.uint_shift(&one, 172);
                    let (_, tiny) = self.uint_sub(&exact.mag, &threshold);
                    self.native_interval_numerator(&twice, tiny, &y)
                } else {
                    twice
                };
                let lo = self.uint_shift(&lower, 149);
                let hi = self.uint_shift(&upper, 149);
                self.round_interval(&twice, &lo, &hi, &y);
            }
            Op::Div | Op::NativeDiv => {
                let db = db.unwrap();
                let bz = self.uint_zero(&db.mag);
                // MUTATION: deletion admits 0/0 and fails the domain test.
                self.assert_zero(bz);
                let sign = self.xor(da.sign, db.sign);
                self.equal(dy.sign, sign);
                let numerator = self.uint_shift(&da.mag, 150);
                let numerator = if matches!(op, Op::NativeDiv) {
                    // |a/b|<2^-126 iff (|a|<<126)<|b|. Both magnitudes
                    // use the same2^-149 units; denominator is nonzero above.
                    let scaled = self.uint_shift(&da.mag, 126);
                    let (_, tiny) = self.uint_sub(&scaled, &db.mag);
                    self.native_interval_numerator(&numerator, tiny, &y)
                } else {
                    numerator
                };
                let lo = self.uint_mul(&lower, &db.mag);
                let hi = self.uint_mul(&upper, &db.mag);
                self.round_interval(&numerator, &lo, &hi, &y);
            }
            Op::Sqrt => {
                let az = self.uint_zero(&da.mag);
                let nonzero = self.not(az);
                let bad = self.mul(nonzero, da.sign);
                // MUTATION: deletion admits sqrt(-1)=-1 under unsigned
                // magnitude checks and fails the domain test (executed Oct21).
                self.assert_zero(bad);
                self.equal(dy.sign, da.sign);
                let radicand = self.uint_shift(&da.mag, 151);
                let lo = self.uint_mul(&lower, &lower);
                let hi = self.uint_mul(&upper, &upper);
                self.round_interval(&radicand, &lo, &hi, &y);
            }
        }
        Ok(y)
    }
    fn op(
        &mut self,
        op: Op,
        a: &WordWires,
        b: Option<&WordWires>,
        c: Option<&WordWires>,
    ) -> Result<WordWires, CircuitError> {
        let av = self.value(a.raw) as u32;
        let bv = b.map(|x| self.value(x.raw) as u32);
        let cv = c.map(|x| self.value(x.raw) as u32);
        let result = match op {
            Op::Add => reference::f32_add(av, bv.unwrap()),
            Op::Sub => reference::f32_sub(av, bv.unwrap()),
            Op::Mul => reference::f32_mul(av, bv.unwrap()),
            Op::Fma => reference::f32_fma(av, bv.unwrap(), cv.unwrap()),
            Op::Div => reference::f32_div(av, bv.unwrap()),
            Op::Sqrt => reference::f32_sqrt(av),
            Op::NativeMul => reference::f32_native_mul(av, bv.unwrap()),
            Op::NativeDiv => reference::f32_native_div(av, bv.unwrap()),
            Op::NativeFma => reference::f32_native_fma(av, bv.unwrap(), cv.unwrap()),
        }
        .map_err(|_| CircuitError::Arithmetic(op.name()))?;
        self.constrain_op(op, a, b, c, result)
    }
}
#[derive(Clone, Copy)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Fma,
    Div,
    Sqrt,
    /// Native-only before-rounding tininess; gradual Op variants are unchanged.
    NativeMul,
    NativeDiv,
    NativeFma,
}
impl Op {
    fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Fma => "fma",
            Self::Div => "div",
            Self::Sqrt => "sqrt",
            Self::NativeMul => "native-fz-mul",
            Self::NativeDiv => "native-fz-div",
            Self::NativeFma => "native-fz-fma",
        }
    }
}

/// An exact single-operation circuit, with a caller-supplied output claim. Useful
/// for independently testing rejection: changing result changes no constraints.
pub fn operation_circuit(op: Op, a: u32, b: Option<u32>, c: Option<u32>, result: u32) -> Circuit {
    operation_circuit_with_range_mode(op, a, b, c, result, RangeMode::ByteLookupGkr)
}
pub fn operation_circuit_with_range_mode(
    op: Op,
    a: u32,
    b: Option<u32>,
    c: Option<u32>,
    result: u32,
    range_mode: RangeMode,
) -> Circuit {
    let mut builder = Builder::new_with_range_mode(range_mode);
    let a = builder.word(a);
    let b = b.map(|x| builder.word(x));
    let c = c.map(|x| builder.word(x));
    builder.c.inputs.push(a.clone());
    if let Some(b) = &b {
        builder.c.inputs.push(b.clone());
    }
    if let Some(c) = &c {
        builder.c.inputs.push(c.clone());
    }
    let y = builder
        .constrain_op(op, &a, b.as_ref(), c.as_ref(), result)
        .expect("operation-level arithmetic circuit");
    builder.c.outputs.push(y);
    builder.c
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_optimizer::{UpdatedProxyKind, compile_native_optimizer};
    use private_recipe::{LogicalTensorChunk, Recipe, recipe_commitment};
    fn development_lr_policy() -> learning_rate_policy::LearningRatePolicy {
        learning_rate_policy::LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap()
    }
    fn recipe() -> Recipe {
        Recipe {
            beta1: 0x3f666666,
            beta2: 0x3f733333,
            epsilon: 0x322bcc77,
            weight_decay: 0x3c23d70a,
            learning_rates: [0x3a83126f, 0x3a03126f],
        }
    }
    fn compile(raw: u32, kind: UpdatedProxyKind) -> native_optimizer::NativeOptimizerCircuit {
        let r = recipe();
        let (nonce, run, profile) = ([7; 32], [2; 32], [3; 32]);
        compile_native_optimizer(
            &AdamwInput {
                weights: vec![raw],
                gradients: [vec![0], vec![0]],
            },
            &[vec![0], vec![0]],
            &r,
            nonce,
            run,
            profile,
            recipe_commitment(&r, nonce, run, profile),
            LogicalTensorChunk::full(1),
            kind,
            &development_lr_policy(),
        )
        .unwrap()
    }
    #[test]
    fn typed_program_constants_shape_and_gate_mutations() {
        let mut b = Builder::new();
        let a = b.boolean(true);
        let c = b.constant(7);
        let m = b.mul(a, c);
        b.equal(m, c);
        b.c.check().unwrap();
        assert!(b.c.program.shape_ok());
        let old = b.c.program.digest();
        b.c.program.linear.last_mut().unwrap().constant += B::one();
        assert_ne!(old, b.c.program.digest());
        assert!(b.c.check().is_err());
        let mut b = Builder::new();
        let w = b.range(255, 8);
        b.c.check().unwrap();
        b.c.witness[w] = B::from(256u64);
        assert!(b.c.check().is_err());
        let mut b = Builder::new();
        b.c.witness[0] = B::zero();
        assert!(b.c.check().is_err());
        b.c.program.byte_queries.push(usize::MAX);
        assert!(!b.c.program.shape_ok());
    }
    #[test]
    fn typed_program_exact_two_updates_raw_masters_and_all_boundaries() {
        for kind in [UpdatedProxyKind::RepoFp8, UpdatedProxyKind::GainF20Rne] {
            let mut c = compile(0x2b000000, kind);
            c.compiled.circuit.check().unwrap();
            let input = AdamwInput {
                weights: vec![0x2b000000],
                gradients: [vec![0], vec![0]],
            };
            let expected = private_recipe::native_recipe_oracle(
                &input,
                &recipe(),
                LogicalTensorChunk::full(1),
            );
            let actual = c
                .compiled
                .circuit
                .outputs
                .iter()
                .map(|w| c.compiled.circuit.witness[w.raw].into_bigint().0[0] as u32)
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            assert_eq!(c.groups.len(), 15);
            assert_eq!(
                c.compiled.circuit.witness[c.groups[4].wires[0]],
                B::from(0x2b000000u32)
            );
            for g in &c.groups {
                let w = g.wires[0];
                let old = c.compiled.circuit.witness[w];
                c.compiled.circuit.witness[w] += B::one();
                assert!(c.compiled.circuit.check().is_err(), "{}", g.role);
                c.compiled.circuit.witness[w] = old;
            }
            println!(
                "SSA_COMPILER kind={kind:?} linear={} mul={} wires={} bytes={} outputs={actual:08x?}",
                c.compiled.circuit.program.linear.len(),
                c.compiled.circuit.program.mul.len(),
                c.compiled.circuit.program.wires,
                c.compiled.circuit.program.byte_queries.len()
            );
        }
    }
    #[test]
    fn typed_program_topology_is_independent_of_private_fp32_values() {
        let mut digest = None;
        for raw in [0, 0x80000000, 1, 0x2b000000, 0x3dcccccd, 0x7f7fffff] {
            let c = compile(raw, UpdatedProxyKind::RepoFp8);
            c.compiled.circuit.check().unwrap();
            let hash = c.compiled.circuit.program.digest();
            if let Some(expected) = digest {
                assert_eq!(hash, expected);
            } else {
                digest = Some(hash);
            }
        }
    }
    #[test]
    fn typed_program_private_recipe_nonce_and_public_digest_are_enforced() {
        let mut c = compile(0x3f800000, UpdatedProxyKind::RepoFp8);
        let nonce = c.compiled.nonce_wires[0][0];
        c.compiled.circuit.witness[nonce] = B::one() - c.compiled.circuit.witness[nonce];
        assert!(c.compiled.circuit.check().is_err());
        let r = recipe();
        let (nonce, run, profile) = ([7; 32], [2; 32], [3; 32]);
        let mut digest = recipe_commitment(&r, nonce, run, profile);
        digest[0] ^= 1;
        let bad = compile_native_optimizer(
            &AdamwInput {
                weights: vec![0x3f800000],
                gradients: [vec![0], vec![0]],
            },
            &[vec![0], vec![0]],
            &r,
            nonce,
            run,
            profile,
            digest,
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::RepoFp8,
            &development_lr_policy(),
        )
        .unwrap();
        assert!(bad.compiled.circuit.check().is_err());
    }
    #[test]
    fn typed_program_scalar_float_rounding_and_rejections() {
        use std::hint::black_box as runtime;
        let cases = [
            (
                Op::Add,
                0x3dcccccdu32,
                Some(0x3e4ccccd),
                None,
                runtime(runtime(f32::from_bits(0x3dcccccd)) + runtime(f32::from_bits(0x3e4ccccd)))
                    .to_bits(),
            ),
            (
                Op::Mul,
                0x3eaaaaab,
                Some(0x3f4ccccd),
                None,
                runtime(runtime(f32::from_bits(0x3eaaaaab)) * runtime(f32::from_bits(0x3f4ccccd)))
                    .to_bits(),
            ),
            (
                Op::Div,
                0x3f800000,
                Some(0x40400000),
                None,
                runtime(runtime(f32::from_bits(0x3f800000)) / runtime(f32::from_bits(0x40400000)))
                    .to_bits(),
            ),
            (
                Op::Sqrt,
                0x40000000,
                None,
                None,
                runtime(runtime(f32::from_bits(0x40000000)).sqrt()).to_bits(),
            ),
            (
                Op::Sqrt,
                1,
                None,
                None,
                runtime(runtime(f32::from_bits(1)).sqrt()).to_bits(),
            ),
        ];
        for (op, a, b, c, result) in cases {
            operation_circuit(op, a, b, c, result).check().unwrap();
            assert!(operation_circuit(op, a, b, c, result ^ 1).check().is_err());
        }
    }
    #[test]
    fn typed_sha_matches_fips_digest_for_private_input_bits() {
        use sha2::{Digest, Sha256};
        for message in [
            b"".as_slice(),
            b"abc".as_slice(),
            b"private recipe".as_slice(),
        ] {
            let mut b = Builder::new();
            let bytes = message
                .iter()
                .map(|&byte| {
                    std::array::from_fn(|i| {
                        crate::adamw_ssa_sha256::ShaInputBit::Private(b.boolean(byte >> i & 1 != 0))
                    })
                })
                .collect::<Vec<_>>();
            let digest = crate::adamw_ssa_sha256::constrain_sha256_bits(&mut b.c, &bytes).unwrap();
            b.c.check().unwrap();
            let actual = digest.map(|bits| {
                bits.iter()
                    .enumerate()
                    .map(|(i, &w)| (b.c.witness[w].into_bigint().0[0] as u8) << i)
                    .sum::<u8>()
            });
            assert_eq!(actual.as_slice(), Sha256::digest(message).as_slice());
        }
    }

    #[test]
    fn typed_byte_membership_is_mandatory_even_when_arithmetic_relations_hold() {
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let value = b.range(3, 2);
        b.c.check().unwrap();
        let limb = b.c.program.byte_queries[0];
        let scaled = b.c.program.byte_queries[1];
        b.c.witness[value] = B::from(4u64);
        b.c.witness[limb] = B::from(4u64);
        b.c.witness[scaled] = B::from(256u64);
        let mut arithmetic_only = b.c.program.clone();
        arithmetic_only.byte_queries.clear();
        arithmetic_only.check(&b.c.witness).unwrap();
        assert!(
            b.c.check().is_err(),
            "the scaled byte256 must fail private membership"
        );
    }

    #[test]
    fn typed_zero_indicator_cannot_lie_with_a_changed_inverse_certificate() {
        let mut b = Builder::new();
        let x = b.constant(5);
        let z = b.is_zero(x);
        b.c.check().unwrap();
        let product =
            b.c.program
                .mul
                .iter()
                .find(|g| g.left == x && g.right != z)
                .unwrap()
                .clone();
        let expected =
            b.c.program
                .linear
                .iter()
                .find(|g| g.left == 0 && g.right == z && g.ca == B::one() && g.cb == -B::one())
                .unwrap()
                .out;
        // Forge x=0's indicator and repair the entire first inverse relation.
        // Only the separate implication x*z=0 now detects the false zero claim.
        b.c.witness[z] = B::one();
        b.c.witness[product.right] = B::zero();
        b.c.witness[product.out] = B::zero();
        b.c.witness[expected] = B::zero();
        assert!(b.c.program.linear.iter().all(|g| b.c.witness[g.out]
            == g.ca * b.c.witness[g.left] + g.cb * b.c.witness[g.right] + g.constant));
        assert!(
            b.c.program
                .mul
                .iter()
                .filter(|g| !(g.left == x && g.right == z))
                .all(|g| b.c.witness[g.out] == b.c.witness[g.left] * b.c.witness[g.right])
        );
        assert!(b.c.check().is_err());
        let mut b = Builder::new();
        let x = b.constant(0);
        let z = b.is_zero(x);
        b.c.witness[z] = B::zero();
        assert!(b.c.check().is_err());
    }

    #[test]
    fn typed_boolean_range_cannot_be_replaced_by_an_arbitrary_field_value() {
        let mut b = Builder::new();
        let bit = b.boolean(false);
        b.c.witness[bit] = B::from(2u64);
        assert!(b.c.check().is_err());
    }
}

pub mod native_optimizer_full;

#[cfg(test)]
mod shared_decode_tests {
    use super::*;
    fn parent() -> (
        crate::private_training::arithmetic::Circuit,
        WordWires,
        WordWires,
    ) {
        let mut b = Builder::new();
        let a = b.word(1f32.to_bits());
        let c = b.word(2f32.to_bits());
        (
            crate::private_training::arithmetic::Circuit {
                witness: b.c.witness,
                program: b.c.program,
            },
            a,
            c,
        )
    }
    #[test]
    fn shared_decode_fully_coherent_wrong_cached_operation_output_rejects() {
        let (mut p, a, b) = parent();
        let mut cache = SharedDecodeCache::default();
        let sum = append_operation_with_shared_decodes(
            &mut p,
            &mut cache,
            Op::Add,
            &a,
            Some(&b),
            None,
            3f32.to_bits(),
        )
        .unwrap();
        p.check().unwrap();
        // The caller supplies the entire wrong result hint; its word bits,
        // ordinary decoded magnitude and midpoint witnesses are all generated
        // coherently by the gadget. Rejection is the numerical relation itself.
        append_operation_with_shared_decodes(
            &mut p,
            &mut cache,
            Op::Mul,
            &sum,
            Some(&a),
            None,
            4f32.to_bits(),
        )
        .unwrap();
        assert!(p.check().is_err());
    }
    #[test]
    fn shared_decode_error_poison_prevents_cache_retry_and_retains_parent_vectors() {
        let (mut p, a, b) = parent();
        let original = p.witness.clone();
        let mut cache = SharedDecodeCache::default();
        let mut bad = a.clone();
        bad.raw = usize::MAX;
        assert!(
            append_operation_with_shared_decodes(
                &mut p,
                &mut cache,
                Op::Add,
                &bad,
                Some(&b),
                None,
                3f32.to_bits()
            )
            .is_err()
        );
        assert_eq!(p.witness, original);
        assert!(
            append_operation_with_shared_decodes(
                &mut p,
                &mut cache,
                Op::Add,
                &a,
                Some(&b),
                None,
                3f32.to_bits()
            )
            .is_err()
        );
        let mut fresh = SharedDecodeCache::default();
        append_operation_with_shared_decodes(
            &mut p,
            &mut fresh,
            Op::Add,
            &a,
            Some(&b),
            None,
            3f32.to_bits(),
        )
        .unwrap();
        p.check().unwrap();
    }
}

#[cfg(test)]
mod native_ftz_tests {
    use super::*;

    #[test]
    fn native_before_round_tininess_accepts_and_rejects_boundary_claims() {
        // The old gradual result rounds UP into minimum normal. Native FZ
        // instead detects tininess on the exact result and returns signed zero.
        let cases = [
            (Op::NativeMul, 0x3f7fffff, 0x00800000, None, 0, 0x00800000),
            (
                Op::NativeMul,
                0xbf7fffff,
                0x00800000,
                None,
                0x80000000,
                0x80800000,
            ),
            (Op::NativeDiv, 0x00ffffff, 0x40000000, None, 0, 0x00800000),
            (
                Op::NativeDiv,
                0x80ffffff,
                0x40000000,
                None,
                0x80000000,
                0x80800000,
            ),
            (
                Op::NativeFma,
                0x3f7fffff,
                0x00800000,
                Some(0),
                0,
                0x00800000,
            ),
            (
                Op::NativeFma,
                0xbf7fffff,
                0x00800000,
                Some(0x80000000),
                0x80000000,
                0x80800000,
            ),
        ];
        for (op, a, b, c, expected, wrong) in cases {
            let good = operation_circuit(op, a, Some(b), c, expected);
            good.check().unwrap();
            let bad = operation_circuit(op, a, Some(b), c, wrong);
            assert_eq!(
                good.program, bad.program,
                "claims cannot select a different verifier program"
            );
            assert!(bad.check().is_err(), "old minimum-normal claim must fail");
        }
    }

    #[test]
    fn native_controls_signed_zero_and_fused_cancellation_preserve_exact_rules() {
        let cases = [
            (Op::NativeMul, 0x3f800000, 0x00800000, None, 0x00800000),
            (Op::NativeMul, 0xbf800000, 0x00800000, None, 0x80800000),
            (Op::NativeMul, 0x80000000, 0x3f800000, None, 0x80000000),
            (Op::NativeDiv, 0x01000000, 0x40000000, None, 0x00800000),
            (Op::NativeDiv, 0x81000000, 0x40000000, None, 0x80800000),
            (Op::NativeFma, 0x00800000, 0x3fc00000, Some(0x80800000), 0),
            (
                Op::NativeFma,
                0x80800000,
                0x3fc00000,
                Some(0x00800000),
                0x80000000,
            ),
            // Tiny unrounded product is NOT separately flushed before addition.
            (
                Op::NativeFma,
                0x00800000,
                0x3f000000,
                Some(0x00800000),
                0x00c00000,
            ),
            (Op::NativeFma, 0x00800000, 0x3f800000, Some(0x80800000), 0),
            (
                Op::NativeFma,
                0x80000000,
                0x3f800000,
                Some(0x80000000),
                0x80000000,
            ),
            // An overflowing product may cancel before the sole final rounding.
            (
                Op::NativeFma,
                0x7f7fffff,
                0x40000000,
                Some(0xff7fffff),
                0x7f7fffff,
            ),
        ];
        for (op, a, b, c, expected) in cases {
            let hinted = match op {
                Op::NativeMul => reference::f32_native_mul(a, b),
                Op::NativeDiv => reference::f32_native_div(a, b),
                Op::NativeFma => reference::f32_native_fma(a, b, c.unwrap()),
                _ => unreachable!(),
            }
            .unwrap();
            assert_eq!(hinted, expected);
            operation_circuit(op, a, Some(b), c, expected)
                .check()
                .unwrap();
            let wrong = expected ^ 0x80000000;
            assert!(operation_circuit(op, a, Some(b), c, wrong).check().is_err());
        }
    }

    #[test]
    fn native_tininess_branch_and_domain_are_constrained_without_value_specialization() {
        for (op, a, b, c, control_a, control_b, control_c) in [
            (
                Op::NativeMul,
                0x3f7fffff,
                0x00800000,
                None,
                0x3f800000,
                0x00800000,
                None,
            ),
            (
                Op::NativeDiv,
                0x00ffffff,
                0x40000000,
                None,
                0x01000000,
                0x40000000,
                None,
            ),
            (
                Op::NativeFma,
                0x3f7fffff,
                0x00800000,
                Some(0),
                0x3f800000,
                0x00800000,
                Some(0),
            ),
        ] {
            let edge = operation_circuit(op, a, Some(b), c, 0);
            let normal = operation_circuit(op, control_a, Some(control_b), control_c, 0x00800000);
            assert_eq!(edge.program, normal.program);
            edge.check().unwrap();
            normal.check().unwrap();
            assert!(
                operation_circuit(op, control_a, Some(control_b), control_c, 0)
                    .check()
                    .is_err()
            );
        }
        assert!(
            operation_circuit(Op::NativeMul, 0x7f800000, Some(0), None, 0)
                .check()
                .is_err()
        );
        assert!(
            operation_circuit(Op::NativeDiv, 0, Some(0), None, 0)
                .check()
                .is_err()
        );
        assert!(reference::f32_native_fma(0, 0, 0x7fc00000).is_err());
    }
}
