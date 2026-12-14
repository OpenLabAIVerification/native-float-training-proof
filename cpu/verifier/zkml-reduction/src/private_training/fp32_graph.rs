//! Ordered, per-operation binary32 graphs for a declared CPU training recipe.
//!
//! Each arithmetic node is rounded separately, using the existing exact FP32
//! gadgets and private byte-range arguments. This is not an unrounded field VJP
//! with one final cast. A graph must be rebuilt from the verifier's approved
//! recipe; accepting a graph supplied by a prover would not approve its rules.
//! This module does not assert stock PyTorch or GPU correspondence.
use super::arithmetic::{Circuit, Wire};
pub use super::tiny_transformer_fp8::Fp8Format;
use crate::adamw_ssa::{self, CircuitError, RangeMode, WordWires};
use crate::goldilocks::Goldilocks as B;
use ark_ff::{Field, One, Zero};
use sha2::{Digest, Sha256};

pub type NodeId = usize;
/// Public compiler selection for the same numerical graph relation. The
/// compiled Program differs and must be rebuilt under this caller-approved mode;
/// the graph digest alone does not select an arithmetic lowering/proof Program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fp32Lowering {
    #[default]
    IndependentV1,
    SharedDecodeV1,
}
impl Fp32Lowering {
    pub fn label(self) -> &'static str {
        match self {
            Self::IndependentV1 => "independent-fp32-gadgets-v1",
            Self::SharedDecodeV1 => "shared-finite-fp32-decodes-v1",
        }
    }
}
/// Not a new numerical/rounding policy. This labels the opt-in compiled-program
/// construction; public wire identity only, finite decode cache, no virtual reuse.
pub const SHARED_DECODE_LOWERING_POLICY: &[u8] = b"shared-finite-fp32-decodes-v1;one-local-compiler-cache;raw-wire-identity;ordinary-finite-only;virtual-endpoints-uncached;all-rounding-boundaries-preserved;no-private-value-cse\0";

pub const MAX_GRAPH_NODES: usize = 1 << 20;
const NO_WIRE: usize = usize::MAX;
const BOOLEAN_ONE_BITS: u32 = 0x3f80_0000;
/// This policy is bound only by the new disjoint node tags. Historical graphs
/// containing Input/Const/Operation nodes retain their exact v1 digest bytes.
pub const RAW_WORD_NODE_POLICY: &[u8] = b"finite-raw-word-predicates-v1;numeric-less-zeroes-equal;bit-equality;select-positive-zero-or-one;assert-raw-equality\0";
pub const BF16_CAST_NODE_POLICY: &[u8] = b"ieee-binary32-to-bfloat16-expanded-word-v1;rne;subnormals-preserved;signed-zero-preserved;nonfinite-output-rejected\0";
pub const POW2_HALF_NODE_POLICY:&[u8]=b"normal-fp32-power-of-two-half-v1;canonical-integral-q-abs-at-most255;negative-zero-rejected;floor-or-ceil-euclidean-half;normal-output-only\0";
/// A disjoint node tag; historical graphs and their digests are unchanged.
pub const FLUSH_NODE_POLICY: &[u8] = b"finite-fp32-flush-subnormal-to-signed-zero-v1;exponent-zero-clears-magnitude;sign-preserved\0";
pub const NATIVE_UNARY_POLICY: &[u8] = b"native-word-unary-v1;floor-small-canonical-int-minus128-through128-negative-zero-input-excluded;mantissa-half-clears-sign;exponent-as-float-unbiased-integer\0";
/// Only NativeUnary tag3 uses this policy. Historical tags0..2 retain their
/// original policy bytes and graph digests without modification.
pub const FINITE_NEGATION_POLICY: &[u8] = b"finite-fp32-exact-sign-negation-v1;xor-sign-bit;finite-input-output;signed-zero-and-subnormals-preserved;no-rounding-or-flush\0";
/// Separate native ARM64 FZ arithmetic. Historical Operation tags0..5 remain
/// gradual IEEE RNE. These tags flush an exact tiny result before rounding;
/// callers still explicitly model DAZ input flushes and BF16/output flushes.
pub const NATIVE_ARITHMETIC_POLICY_ID: &str = "darwin-arm64-native-fp32-ftz-before-round-v1";
pub const NATIVE_ARITHMETIC_POLICY: &[u8] = b"native-arm64-fz-before-rounding-v1;exact-magnitude-less-than-2^-126-to-signed-zero;normal-results-rne;finite-domain;explicit-input-flush\0";
pub const TOKEN_ID3_BITS_POLICY: &[u8] = b"tiny792-raw-token-id-three-bits-v1;raw-u32-pattern-zero-through-seven;output-raw-equals-input;bits-three-through-thirty-one-zero;no-numeric-fp32-conversion-or-ftz\0";

/// Exact bit/integer helpers used by the pinned CPU's inline exp/log algorithms.
/// These are constrained transformations, not trusted host transcendental calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NativeUnary {
    FloorSmall = 0,
    MantissaHalf = 1,
    ExponentAsFloat = 2,
    /// Raw integer token encoding0..7, never the FP32 encoding of its number.
    TokenId3Bits = 3,
    /// Exact finite multiplication by negative one, including signed subnormals.
    Negate = 4,
}

/// Each operation names a distinct rounding point. `Fma` rounds once, whereas
/// a `Mul` followed by an `Add` rounds twice. Subtraction is also available as
/// an exact FP32 operation, including its IEEE signed-zero behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    Fma,
    /// Native-only exact-result tininess before RNE; input flush is explicit.
    NativeMul,
    NativeDiv,
    NativeFma,
}
impl Op {
    fn arity(self) -> usize {
        match self {
            Self::Sqrt => 1,
            Self::Fma | Self::NativeFma => 3,
            _ => 2,
        }
    }
    fn tag(self) -> u8 {
        match self {
            Self::Add => 0,
            Self::Sub => 1,
            Self::Mul => 2,
            Self::Div => 3,
            Self::Sqrt => 4,
            Self::Fma => 5,
            Self::NativeMul => 6,
            Self::NativeDiv => 7,
            Self::NativeFma => 8,
        }
    }
    fn native(self) -> Self {
        match self {
            Self::Mul => Self::NativeMul,
            Self::Div => Self::NativeDiv,
            Self::Fma => Self::NativeFma,
            other => other,
        }
    }
    fn is_native(self) -> bool {
        matches!(self, Self::NativeMul | Self::NativeDiv | Self::NativeFma)
    }
    fn gadget(self) -> adamw_ssa::Op {
        match self {
            Self::Add => adamw_ssa::Op::Add,
            Self::Sub => adamw_ssa::Op::Sub,
            Self::Mul => adamw_ssa::Op::Mul,
            Self::Div => adamw_ssa::Op::Div,
            Self::Sqrt => adamw_ssa::Op::Sqrt,
            Self::Fma => adamw_ssa::Op::Fma,
            Self::NativeMul => adamw_ssa::Op::NativeMul,
            Self::NativeDiv => adamw_ssa::Op::NativeDiv,
            Self::NativeFma => adamw_ssa::Op::NativeFma,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Node {
    Input {
        index: usize,
    },
    Const {
        bits: u32,
    },
    Operation {
        op: Op,
        a: NodeId,
        b: Option<NodeId>,
        c: Option<NodeId>,
    },
    /// Finite numerical comparison; both signed zeros compare equal. Returns
    /// the raw binary32 encoding of positive zero or positive one.
    Less {
        a: NodeId,
        b: NodeId,
    },
    /// Exact bit-pattern equality, including the sign of zero.
    EqBits {
        a: NodeId,
        b: NodeId,
    },
    /// Condition must be raw positive zero or raw positive one. The chosen
    /// branch is copied without numerical arithmetic or canonicalizing zero.
    Select {
        condition: NodeId,
        when_true: NodeId,
        when_false: NodeId,
    },
    /// Constrain exact raw-word equality and return a's identical word.
    AssertEqual {
        a: NodeId,
        b: NodeId,
    },
    /// IEEE round-to-nearest/ties-to-even binary32 -> BF16. The result remains
    /// an expanded binary32 word with its low16 bits zero. This is not the
    /// historical repository cast with different rounding/underflow rules.
    Bf16Cast {
        a: NodeId,
    },
    /// Canonical integral raw-FP32 q, |q|<=255: normal FP32 2^floor(q/2),
    /// or 2^ceil(q/2) when ceil=true. Negative zero is outside the domain.
    Pow2Half {
        a: NodeId,
        ceil: bool,
    },
    /// Explicit CPU denormal handling. This is not an arithmetic rounding point.
    Flush {
        a: NodeId,
    },
    NativeUnary {
        op: NativeUnary,
        a: NodeId,
    },
    /// Finite saturated RNE FP8 cast, returned as an exact expanded FP32 word.
    /// The preceding scale arithmetic and BF16 casts are separate nodes.
    Fp8Cast {
        a: NodeId,
        format: Fp8Format,
    },
}
impl Node {
    pub fn dependencies(&self) -> Vec<NodeId> {
        match *self {
            Self::Input { .. } | Self::Const { .. } => vec![],
            Self::Operation { a, b, c, .. } => std::iter::once(a).chain(b).chain(c).collect(),
            Self::Less { a, b } | Self::EqBits { a, b } | Self::AssertEqual { a, b } => vec![a, b],
            Self::Bf16Cast { a }
            | Self::Pow2Half { a, .. }
            | Self::Flush { a }
            | Self::NativeUnary { a, .. }
            | Self::Fp8Cast { a, .. } => vec![a],
            Self::Select {
                condition,
                when_true,
                when_false,
            } => vec![condition, when_true, when_false],
        }
    }
    /// Count all constrained numerical, Boolean, selection and assertion nodes.
    /// Constants are separately constrained but are not arithmetic operations.
    pub fn is_gate(&self) -> bool {
        !matches!(self, Self::Input { .. } | Self::Const { .. })
    }
    fn remapped(&self, map: &[NodeId]) -> Result<Self, Error> {
        let id = |old: NodeId| {
            map.get(old)
                .copied()
                .filter(|&n| n != NO_WIRE)
                .ok_or(Error::Graph("missing node remapping"))
        };
        Ok(match *self {
            Self::Input { .. } => return Err(Error::Graph("cannot append an input node")),
            Self::Const { bits } => Self::Const { bits },
            Self::Operation { op, a, b, c } => Self::Operation {
                op,
                a: id(a)?,
                b: b.map(id).transpose()?,
                c: c.map(id).transpose()?,
            },
            Self::Less { a, b } => Self::Less {
                a: id(a)?,
                b: id(b)?,
            },
            Self::EqBits { a, b } => Self::EqBits {
                a: id(a)?,
                b: id(b)?,
            },
            Self::Select {
                condition,
                when_true,
                when_false,
            } => Self::Select {
                condition: id(condition)?,
                when_true: id(when_true)?,
                when_false: id(when_false)?,
            },
            Self::AssertEqual { a, b } => Self::AssertEqual {
                a: id(a)?,
                b: id(b)?,
            },
            Self::Bf16Cast { a } => Self::Bf16Cast { a: id(a)? },
            Self::Pow2Half { a, ceil } => Self::Pow2Half { a: id(a)?, ceil },
            Self::Flush { a } => Self::Flush { a: id(a)? },
            Self::NativeUnary { op, a } => Self::NativeUnary { op, a: id(a)? },
            Self::Fp8Cast { a, format } => Self::Fp8Cast { a: id(a)?, format },
        })
    }
}

/// Inputs occupy the initial `input_len` nodes in index order. Every operand
/// refers to an earlier node, so the vector fixes the full scalar execution
/// order. Outputs may repeat a node but must be explicitly declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graph {
    pub input_len: usize,
    pub nodes: Vec<Node>,
    pub outputs: Vec<NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Graph(&'static str),
    InputLength {
        expected: usize,
        actual: usize,
    },
    NonFiniteInput {
        index: usize,
    },
    Arithmetic {
        node: NodeId,
        op: Op,
        reason: &'static str,
    },
    Budget,
    Circuit(CircuitError),
}
impl From<CircuitError> for Error {
    fn from(value: CircuitError) -> Self {
        Self::Circuit(value)
    }
}

#[derive(Clone, Debug)]
pub struct Compiled {
    pub circuit: Circuit,
    /// Words in original graph input-index order. These are raw FP32 encodings,
    /// not numerical field embeddings of their represented floating values.
    pub input_words: Vec<WordWires>,
    /// One word per graph node, including aliases for input/output endpoints.
    pub node_words: Vec<WordWires>,
    pub output_words: Vec<WordWires>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subgraph {
    pub graph: Graph,
    /// Compact input index -> original graph input index.
    pub input_indices: Vec<usize>,
    /// Compact node index -> original graph node index.
    pub node_indices: Vec<NodeId>,
    pub original_input_len: usize,
}
impl Subgraph {
    pub fn project_inputs(&self, original: &[u32]) -> Result<Vec<u32>, Error> {
        if original.len() != self.original_input_len {
            return Err(Error::InputLength {
                expected: self.original_input_len,
                actual: original.len(),
            });
        }
        Ok(self.input_indices.iter().map(|&i| original[i]).collect())
    }
}

fn finite(raw: u32) -> bool {
    raw & 0x7f80_0000 != 0x7f80_0000
}
fn numeric_less(a: u32, b: u32) -> bool {
    let key = |raw: u32| {
        let normalized = if raw & 0x7fff_ffff == 0 { 0 } else { raw };
        if normalized >> 31 != 0 {
            !normalized
        } else {
            normalized | 0x8000_0000
        }
    };
    key(a) < key(b)
}
fn bf16_rne(raw: u32) -> Result<u32, Error> {
    if !finite(raw) {
        return Err(Error::Graph("BF16 cast requires finite input"));
    }
    let upper = raw >> 16;
    let lower = raw & 0xffff;
    let up = u32::from(lower > 0x8000 || lower == 0x8000 && upper & 1 != 0);
    let rounded = (upper + up) << 16;
    if !finite(rounded) {
        return Err(Error::Graph("BF16 cast overflow to non-finite result"));
    }
    Ok(rounded)
}
fn small_integral(raw: u32) -> Result<i32, Error> {
    if !finite(raw) {
        return Err(Error::Graph("power-of-two exponent must be finite"));
    }
    let magnitude = raw & 0x7fff_ffff;
    if magnitude == 0 {
        return if raw == 0 {
            Ok(0)
        } else {
            Err(Error::Graph("power-of-two exponent rejects negative zero"))
        };
    }
    let e = ((raw >> 23) & 255) as i32 - 127;
    if !(0..=7).contains(&e) {
        return Err(Error::Graph("power-of-two exponent integral range"));
    }
    let significand = (raw & 0x7f_ffff) | 0x80_0000;
    let shift = (23 - e) as u32;
    if significand & ((1u32 << shift) - 1) != 0 {
        return Err(Error::Graph("power-of-two exponent is not integral"));
    }
    let integer = (significand >> shift) as i32;
    if integer > 255 {
        return Err(Error::Graph("power-of-two exponent integral range"));
    }
    Ok(if raw >> 31 != 0 { -integer } else { integer })
}
fn pow2_half_bits(raw: u32, ceil: bool) -> Result<u32, Error> {
    let q = small_integral(raw)?;
    let exponent = q.div_euclid(2) + if ceil { q.rem_euclid(2) } else { 0 };
    if !(-126..=127).contains(&exponent) {
        return Err(Error::Graph("power-of-two result must be normal finite"));
    }
    Ok(((127 + exponent) as u32) << 23)
}

impl Graph {
    pub fn new(input_len: usize) -> Self {
        assert!(input_len <= MAX_GRAPH_NODES, "FP32 graph input budget");
        Self {
            input_len,
            nodes: (0..input_len).map(|index| Node::Input { index }).collect(),
            outputs: Vec::new(),
        }
    }
    pub fn constant(&mut self, bits: u32) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Const { bits });
        id
    }
    pub fn operation(&mut self, op: Op, a: NodeId, b: Option<NodeId>, c: Option<NodeId>) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Operation { op, a, b, c });
        id
    }
    /// Native CPU arithmetic with a disjoint policy/digest. DAZ input handling
    /// remains an explicit Flush node at the approved native schedule boundary.
    pub fn native_operation(
        &mut self,
        op: Op,
        a: NodeId,
        b: Option<NodeId>,
        c: Option<NodeId>,
    ) -> NodeId {
        self.operation(op.native(), a, b, c)
    }
    pub fn native_operation_simplified(
        &mut self,
        op: Op,
        a: NodeId,
        b: Option<NodeId>,
        c: Option<NodeId>,
    ) -> NodeId {
        self.operation_simplified(op.native(), a, b, c)
    }
    /// Upgrade only newly appended native helper operations, retaining their
    /// NodeIds. Historical S4/general callers are unchanged unless opted in.
    pub fn native_arithmetic_since(&mut self, start: usize) -> Result<(), Error> {
        if start > self.nodes.len() {
            return Err(Error::Graph("native arithmetic start exceeds graph"));
        }
        for node in &mut self.nodes[start..] {
            if let Node::Operation { op, .. } = node {
                *op = op.native();
            }
        }
        Ok(())
    }
    /// Opt-in exact identities for the approved tiny-model builders. Historical
    /// callers of operation() retain their original nodes/digests. Every graph
    /// word is constrained finite by allocate_word; aliasing x*1 therefore keeps
    /// the original finite operand/result domain. Explicit Flush/BF16 nodes are
    /// retained by the caller. A literal unit behind either node is still exact.
    pub fn operation_simplified(
        &mut self,
        op: Op,
        a: NodeId,
        b: Option<NodeId>,
        c: Option<NodeId>,
    ) -> NodeId {
        if matches!(op, Op::Mul | Op::NativeMul) && c.is_none() {
            if let Some(b) = b {
                let unit = |mut id: NodeId| {
                    for _ in 0..=64 {
                        match self.nodes.get(id) {
                            Some(Node::Const { bits })
                                if *bits == 0x3f80_0000 || *bits == 0xbf80_0000 =>
                            {
                                return Some(*bits);
                            }
                            Some(Node::Flush { a } | Node::Bf16Cast { a }) => id = *a,
                            _ => return None,
                        }
                    }
                    None
                };
                if let Some((other, sign)) =
                    unit(a).map(|v| (b, v)).or_else(|| unit(b).map(|v| (a, v)))
                {
                    let already_flushed = matches!(self.nodes[other], Node::Flush { .. });
                    let result = if sign == 0x3f80_0000 {
                        other
                    } else {
                        self.native_unary(NativeUnary::Negate, other)
                    };
                    // Native x*(+/-1) still flushes a subnormal result. Elide
                    // only the redundant flush when the operand already has an
                    // explicit Flush producer. Generic gradual identities keep
                    // their historical exact nodes and digests.
                    return if op == Op::NativeMul && !already_flushed {
                        self.flush(result)
                    } else {
                        result
                    };
                }
            }
        }
        self.operation(op, a, b, c)
    }
    pub fn less(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Less { a, b });
        id
    }
    pub fn eq_bits(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::EqBits { a, b });
        id
    }
    pub fn select(&mut self, condition: NodeId, when_true: NodeId, when_false: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Select {
            condition,
            when_true,
            when_false,
        });
        id
    }
    pub fn assert_equal(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::AssertEqual { a, b });
        id
    }
    pub fn bf16_cast(&mut self, a: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Bf16Cast { a });
        id
    }
    pub fn pow2_half(&mut self, a: NodeId, ceil: bool) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Pow2Half { a, ceil });
        id
    }
    pub fn flush(&mut self, a: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Flush { a });
        id
    }
    pub fn native_unary(&mut self, op: NativeUnary, a: NodeId) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::NativeUnary { op, a });
        id
    }

    pub fn fp8_cast(&mut self, a: NodeId, format: Fp8Format) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::Fp8Cast { a, format });
        id
    }
    /// Copy one non-input node into another approved graph using an explicit
    /// dependency map. The helper never pulls hidden ancestor computations in.
    pub fn append_node_remapped(&mut self, node: Node, map: &[NodeId]) -> Result<NodeId, Error> {
        let node = node.remapped(map)?;
        if node.dependencies().iter().any(|&n| n >= self.nodes.len()) {
            return Err(Error::Graph("remapped operand must precede node"));
        }
        let id = self.nodes.len();
        self.nodes.push(node);
        Ok(id)
    }
    pub fn validate(&self) -> Result<(), Error> {
        if self.nodes.len() > MAX_GRAPH_NODES || self.input_len > self.nodes.len() {
            return Err(Error::Graph("node/input budget"));
        }
        if self.outputs.is_empty() || self.outputs.iter().any(|&o| o >= self.nodes.len()) {
            return Err(Error::Graph("missing or invalid output"));
        }
        for (id, node) in self.nodes.iter().enumerate() {
            if id < self.input_len {
                if node != &(Node::Input { index: id }) {
                    return Err(Error::Graph("inputs must be ordered prefix nodes"));
                }
                continue;
            }
            match node {
                Node::Input { .. } => return Err(Error::Graph("input after prefix")),
                Node::Const { bits } if !finite(*bits) => {
                    return Err(Error::Graph("non-finite constant"));
                }
                Node::Const { .. } => {}
                Node::Operation { op, a, b, c } => {
                    let correct_arity = match op.arity() {
                        1 => b.is_none() && c.is_none(),
                        2 => b.is_some() && c.is_none(),
                        3 => b.is_some() && c.is_some(),
                        _ => false,
                    };
                    if !correct_arity {
                        return Err(Error::Graph("operation arity"));
                    }
                    if *a >= id || b.is_some_and(|x| x >= id) || c.is_some_and(|x| x >= id) {
                        return Err(Error::Graph("operand must precede operation"));
                    }
                }
                Node::Less { .. }
                | Node::EqBits { .. }
                | Node::Select { .. }
                | Node::AssertEqual { .. }
                | Node::Bf16Cast { .. }
                | Node::Pow2Half { .. }
                | Node::Flush { .. }
                | Node::NativeUnary { .. }
                | Node::Fp8Cast { .. } => {
                    if node.dependencies().iter().any(|&operand| operand >= id) {
                        return Err(Error::Graph("operand must precede operation"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Integer-only hint generation. Verifier acceptance comes from the
    /// compiled operation constraints and byte lookups, not this executor.
    /// The returned vector contains every node, not only declared outputs.
    pub fn eval(&self, input: &[u32]) -> Result<Vec<u32>, Error> {
        self.validate()?;
        if input.len() != self.input_len {
            return Err(Error::InputLength {
                expected: self.input_len,
                actual: input.len(),
            });
        }
        if let Some(index) = input.iter().position(|&x| !finite(x)) {
            return Err(Error::NonFiniteInput { index });
        }
        let mut values: Vec<u32> = Vec::with_capacity(self.nodes.len());
        for (id, node) in self.nodes.iter().enumerate() {
            let raw = match *node {
                Node::Input { index } => input[index],
                Node::Const { bits } => bits,
                Node::Operation { op, a, b, c } => {
                    use adamw_ssa::reference as r;
                    let av = values[a];
                    let bv = b.map(|x| values[x]);
                    let cv = c.map(|x| values[x]);
                    let result = match op {
                        Op::Add => r::f32_add(av, bv.unwrap()),
                        Op::Sub => r::f32_sub(av, bv.unwrap()),
                        Op::Mul => r::f32_mul(av, bv.unwrap()),
                        Op::Div => r::f32_div(av, bv.unwrap()),
                        Op::Sqrt => r::f32_sqrt(av),
                        Op::Fma => r::f32_fma(av, bv.unwrap(), cv.unwrap()),
                        Op::NativeMul => r::f32_native_mul(av, bv.unwrap()),
                        Op::NativeDiv => r::f32_native_div(av, bv.unwrap()),
                        Op::NativeFma => r::f32_native_fma(av, bv.unwrap(), cv.unwrap()),
                    };
                    result.map_err(|error| Error::Arithmetic {
                        node: id,
                        op,
                        reason: match error {
                            r::ArithError::NonFiniteInput => "non-finite operand",
                            r::ArithError::Overflow => "non-finite rounded result",
                            r::ArithError::DivisionByZero => "division by zero",
                            r::ArithError::NegativeSquareRoot => "negative square root",
                        },
                    })?
                }
                Node::Less { a, b } => {
                    if numeric_less(values[a], values[b]) {
                        BOOLEAN_ONE_BITS
                    } else {
                        0
                    }
                }
                Node::EqBits { a, b } => {
                    if values[a] == values[b] {
                        BOOLEAN_ONE_BITS
                    } else {
                        0
                    }
                }
                Node::Select {
                    condition,
                    when_true,
                    when_false,
                } => match values[condition] {
                    0 => values[when_false],
                    BOOLEAN_ONE_BITS => values[when_true],
                    _ => {
                        return Err(Error::Graph(
                            "select condition must be positive zero or one",
                        ));
                    }
                },
                Node::AssertEqual { a, b } => {
                    if values[a] != values[b] {
                        return Err(Error::Graph("raw-word equality failed"));
                    }
                    values[a]
                }
                Node::Bf16Cast { a } => bf16_rne(values[a])?,
                Node::Pow2Half { a, ceil } => pow2_half_bits(values[a], ceil)?,
                Node::Flush { a } => crate::adamw_ssa::compiled_optimizer::flush_bits(values[a]),
                Node::NativeUnary { op, a } => native_unary_hint(op, values[a])?,
                Node::Fp8Cast { a, format } => {
                    super::tiny_transformer_fp8::cast_hint(format, values[a])?
                }
            };
            values.push(raw);
        }
        Ok(values)
    }

    /// Versioned public recipe digest. This binds graph shape, literal words,
    /// operand IDs, operation order and output order; it contains no input data.
    pub fn digest(&self) -> Result<[u8; 32], Error> {
        self.validate()?;
        let mut h = Sha256::new();
        h.update(b"private-training-ordered-fp32-graph-v1\0");
        h.update((self.input_len as u64).to_le_bytes());
        h.update((self.nodes.len() as u64).to_le_bytes());
        for node in &self.nodes {
            match node {
                Node::Input { index } => {
                    h.update([0]);
                    h.update((*index as u64).to_le_bytes());
                }
                Node::Const { bits } => {
                    h.update([1]);
                    h.update(bits.to_le_bytes());
                }
                Node::Operation { op, a, b, c } => {
                    h.update([2, op.tag()]);
                    if op.is_native() {
                        h.update(NATIVE_ARITHMETIC_POLICY);
                    }
                    for id in [Some(*a), *b, *c] {
                        h.update(id.map(|x| x as u64).unwrap_or(u64::MAX).to_le_bytes());
                    }
                }
                Node::Less { a, b } | Node::EqBits { a, b } | Node::AssertEqual { a, b } => {
                    h.update([match node {
                        Node::Less { .. } => 3,
                        Node::EqBits { .. } => 4,
                        _ => 6,
                    }]);
                    h.update(RAW_WORD_NODE_POLICY);
                    h.update((*a as u64).to_le_bytes());
                    h.update((*b as u64).to_le_bytes());
                }
                Node::Select {
                    condition,
                    when_true,
                    when_false,
                } => {
                    h.update([5]);
                    h.update(RAW_WORD_NODE_POLICY);
                    for id in [condition, when_true, when_false] {
                        h.update((*id as u64).to_le_bytes());
                    }
                }
                Node::Bf16Cast { a } => {
                    h.update([7]);
                    h.update(BF16_CAST_NODE_POLICY);
                    h.update((*a as u64).to_le_bytes());
                }
                Node::Pow2Half { a, ceil } => {
                    h.update([8, u8::from(*ceil)]);
                    h.update(POW2_HALF_NODE_POLICY);
                    h.update((*a as u64).to_le_bytes());
                }
                Node::Flush { a } => {
                    h.update([9]);
                    h.update(FLUSH_NODE_POLICY);
                    h.update((*a as u64).to_le_bytes());
                }
                Node::NativeUnary { op, a } => {
                    h.update([10, *op as u8]);
                    h.update(if *op == NativeUnary::TokenId3Bits {
                        TOKEN_ID3_BITS_POLICY
                    } else if *op == NativeUnary::Negate {
                        FINITE_NEGATION_POLICY
                    } else {
                        NATIVE_UNARY_POLICY
                    });
                    h.update((*a as u64).to_le_bytes());
                }
                Node::Fp8Cast { a, format } => {
                    h.update([11, *format as u8]);
                    h.update(super::tiny_transformer_fp8::CAST_POLICY);
                    h.update((*a as u64).to_le_bytes());
                }
            }
        }
        h.update((self.outputs.len() as u64).to_le_bytes());
        for &o in &self.outputs {
            h.update((o as u64).to_le_bytes());
        }
        Ok(h.finalize().into())
    }

    pub fn compile(&self, input: &[u32]) -> Result<Compiled, Error> {
        self.compile_with_lowering(input, Fp32Lowering::IndependentV1)
    }

    /// Explicit opt-in arithmetic lowering. The legacy entry point retains its
    /// historical exact Program. Each call owns a fresh local sharing cache.
    pub fn compile_with_lowering(
        &self,
        input: &[u32],
        lowering: Fp32Lowering,
    ) -> Result<Compiled, Error> {
        let values = self.eval(input)?;
        let mut shared_decodes = adamw_ssa::SharedDecodeCache::default();
        let mut circuit = Circuit::new();
        let input_words: Vec<_> = input
            .iter()
            .map(|&raw| allocate_word(&mut circuit, raw))
            .collect();
        let mut node_words: Vec<WordWires> = Vec::with_capacity(self.nodes.len());
        for (id, node) in self.nodes.iter().enumerate() {
            let word = match *node {
                Node::Input { index } => input_words[index].clone(),
                Node::Const { bits } => {
                    let word = allocate_word(&mut circuit, bits);
                    circuit.assert_zero(vec![(word.raw, B::one()), (0, -B::from(bits))]);
                    word
                }
                Node::Operation { op, a, b, c } => match lowering {
                    Fp32Lowering::IndependentV1 => {
                        let child = adamw_ssa::operation_circuit_with_range_mode(
                            op.gadget(),
                            values[a],
                            b.map(|x| values[x]),
                            c.map(|x| values[x]),
                            values[id],
                            RangeMode::ByteLookupGkr,
                        );
                        let mut actual = vec![&node_words[a]];
                        if let Some(b) = b {
                            actual.push(&node_words[b]);
                        }
                        if let Some(c) = c {
                            actual.push(&node_words[c]);
                        }
                        append_operation(&mut circuit, child, &actual)?
                    }
                    Fp32Lowering::SharedDecodeV1 => {
                        adamw_ssa::append_operation_with_shared_decodes(
                            &mut circuit,
                            &mut shared_decodes,
                            op.gadget(),
                            &node_words[a],
                            b.map(|x| &node_words[x]),
                            c.map(|x| &node_words[x]),
                            values[id],
                        )?
                    }
                },
                Node::Less { a, b } => {
                    let flag = append_less(
                        &mut circuit,
                        &node_words[a],
                        &node_words[b],
                        values[a],
                        values[b],
                    );
                    append_boolean_word(&mut circuit, flag, values[id])
                }
                Node::EqBits { a, b } => {
                    let flag = append_eq_bits(&mut circuit, &node_words[a], &node_words[b]);
                    append_boolean_word(&mut circuit, flag, values[id])
                }
                Node::Select {
                    condition,
                    when_true,
                    when_false,
                } => append_select(
                    &mut circuit,
                    &node_words[condition],
                    &node_words[when_true],
                    &node_words[when_false],
                    values[id],
                ),
                Node::AssertEqual { a, b } => {
                    circuit.assert_zero(vec![
                        (node_words[a].raw, B::one()),
                        (node_words[b].raw, -B::one()),
                    ]);
                    node_words[a].clone()
                }
                Node::Bf16Cast { a } => append_bf16_cast(&mut circuit, &node_words[a], values[id]),
                Node::Pow2Half { a, ceil } => {
                    append_pow2_half(&mut circuit, &node_words[a], ceil, values[a], values[id])
                }
                Node::Flush { a } => append_flush(&mut circuit, &node_words[a], values[id]),
                Node::NativeUnary { op, a } => {
                    append_native_unary(&mut circuit, op, &node_words[a], values[a], values[id])?
                }
                Node::Fp8Cast { a, format } => super::tiny_transformer_fp8::append_cast(
                    &mut circuit,
                    &node_words[a],
                    format,
                    values[a],
                    values[id],
                )?,
            };
            node_words.push(word);
        }
        check_budget(&circuit)?;
        let output_words = self
            .outputs
            .iter()
            .map(|&id| node_words[id].clone())
            .collect();
        Ok(Compiled {
            circuit,
            input_words,
            node_words,
            output_words,
        })
    }

    /// Preserve the relative execution order of the selected outputs' complete
    /// dependency closure. Inputs are compacted in original index order, with
    /// an explicit projection; no numerical relation is changed by pruning.
    pub fn subgraph(&self, outputs: &[NodeId]) -> Result<Subgraph, Error> {
        self.validate()?;
        if outputs.is_empty() || outputs.iter().any(|&id| id >= self.nodes.len()) {
            return Err(Error::Graph("subgraph output"));
        }
        let mut needed = vec![false; self.nodes.len()];
        let mut todo = outputs.to_vec();
        while let Some(id) = todo.pop() {
            if needed[id] {
                continue;
            }
            needed[id] = true;
            todo.extend(self.nodes[id].dependencies());
        }
        let input_indices = (0..self.input_len)
            .filter(|&i| needed[i])
            .collect::<Vec<_>>();
        let mut graph = Graph::new(input_indices.len());
        let mut node_indices = input_indices.clone();
        let mut mapping = vec![NO_WIRE; self.nodes.len()];
        for (new, &old) in input_indices.iter().enumerate() {
            mapping[old] = new;
        }
        for old in self.input_len..self.nodes.len() {
            if !needed[old] {
                continue;
            }
            mapping[old] = graph.append_node_remapped(self.nodes[old], &mapping)?;
            node_indices.push(old);
        }
        graph.outputs = outputs.iter().map(|&id| mapping[id]).collect();
        graph.validate()?;
        Ok(Subgraph {
            graph,
            input_indices,
            node_indices,
            original_input_len: self.input_len,
        })
    }
}

fn boolean(c: &mut Circuit, value: bool) -> Wire {
    let bit = c.alloc(B::from(u64::from(value)));
    c.assert_product(
        vec![(bit, B::one())],
        vec![(bit, B::one()), (0, -B::one())],
        vec![],
    );
    bit
}
fn product(c: &mut Circuit, a: Wire, b: Wire) -> Wire {
    let out = c.alloc(c.witness[a] * c.witness[b]);
    c.assert_product(
        vec![(a, B::one())],
        vec![(b, B::one())],
        vec![(out, B::one())],
    );
    out
}
fn complement(c: &mut Circuit, bit: Wire) -> Wire {
    c.linear(vec![(0, B::one()), (bit, -B::one())])
}
fn append_flush(c: &mut Circuit, input: &WordWires, raw: u32) -> WordWires {
    // The already-proved input bits determine whether its exponent is zero.
    // Clear all magnitude bits in that case, including a subnormal fraction;
    // preserve the sign for both original and flushed zeroes.
    let mut exponent_zero = 0; // canonical one wire
    for &bit in &input.bits[23..31] {
        let not_bit = complement(c, bit);
        exponent_zero = product(c, exponent_zero, not_bit);
    }
    let keep = complement(c, exponent_zero);
    let out = allocate_word(c, raw);
    for i in 0..31 {
        c.assert_product(
            vec![(input.bits[i], B::one())],
            vec![(keep, B::one())],
            vec![(out.bits[i], B::one())],
        );
    }
    c.assert_zero(vec![(out.bits[31], B::one()), (input.bits[31], -B::one())]);
    out
}

fn small_integer_bits(value: i32) -> u32 {
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return 0;
    }
    let leading = 31 - magnitude.leading_zeros();
    let significand = magnitude << (23 - leading);
    (u32::from(value < 0) << 31) | ((127 + leading) << 23) | (significand & 0x7f_ffff)
}

/// Integer-only witness generation. Proof constraints below independently check
/// each bit relation and the floor interval, even for malicious witness changes.
pub fn native_unary_hint(op: NativeUnary, raw: u32) -> Result<u32, Error> {
    if !finite(raw) {
        return Err(Error::Graph("native unary requires finite word"));
    }
    match op {
        NativeUnary::Negate => Ok(raw ^ 0x8000_0000),
        NativeUnary::TokenId3Bits => {
            if raw <= 7 {
                Ok(raw)
            } else {
                Err(Error::Graph("raw token ID requires three bits"))
            }
        }
        NativeUnary::MantissaHalf => Ok(0x3f00_0000 | (raw & 0x7f_ffff)),
        NativeUnary::ExponentAsFloat => Ok(small_integer_bits(((raw >> 23) & 255) as i32 - 127)),
        NativeUnary::FloorSmall => {
            if raw == 0x8000_0000 {
                return Err(Error::Graph("small floor excludes negative zero input"));
            }
            let negative = raw >> 31 != 0;
            let magnitude = raw & 0x7fff_ffff;
            let e = ((raw >> 23) & 255) as i32 - 127;
            let q = if magnitude == 0 {
                0
            } else if e < 0 {
                if negative { -1 } else { 0 }
            } else {
                if e > 7 {
                    return Err(Error::Graph("small floor domain"));
                }
                let mantissa = (1 << 23) | (raw & 0x7f_ffff);
                let shift = 23 - e as u32;
                let whole = (mantissa >> shift) as i32;
                let fractional = mantissa & ((1 << shift) - 1) != 0;
                if negative {
                    -whole - i32::from(fractional)
                } else {
                    whole
                }
            };
            if !(-128..=128).contains(&q) {
                return Err(Error::Graph("small floor domain"));
            }
            Ok(small_integer_bits(q))
        }
    }
}

fn constant_word(c: &mut Circuit, raw: u32) -> WordWires {
    let word = allocate_word(c, raw);
    c.assert_zero(vec![(word.raw, B::one()), (0, -B::from(raw))]);
    word
}
fn append_native_unary(
    c: &mut Circuit,
    op: NativeUnary,
    input: &WordWires,
    input_raw: u32,
    raw: u32,
) -> Result<WordWires, Error> {
    let out = allocate_word(c, raw);
    match op {
        NativeUnary::Negate => {
            // Each word has a unique Boolean/range-checked 32-bit encoding and
            // exponent !=255. The identity lies strictly inside the field:
            // out = input + 2^31 - sign(input)*2^32.
            c.assert_zero(vec![
                (out.raw, B::one()),
                (input.raw, -B::one()),
                (input.bits[31], B::from(1u64 << 32)),
                (0, -B::from(1u64 << 31)),
            ]);
        }
        NativeUnary::TokenId3Bits => {
            c.assert_zero(vec![(out.raw, B::one()), (input.raw, -B::one())]);
            for &wire in &input.bits[3..] {
                c.assert_zero(vec![(wire, B::one())]);
            }
        }
        NativeUnary::MantissaHalf => {
            let mut relation = vec![(out.raw, B::one()), (0, -B::from(0x3f00_0000u32))];
            relation.extend(
                input.bits[..23]
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (w, -B::from(1u64 << i))),
            );
            c.assert_zero(relation);
        }
        NativeUnary::ExponentAsFloat => {
            let mut relation = vec![(out.raw, -B::one())];
            for exponent in 0..255u32 {
                let mut selected = 0;
                for i in 0..8 {
                    let bit = if exponent & (1 << i) != 0 {
                        input.bits[23 + i]
                    } else {
                        complement(c, input.bits[23 + i])
                    };
                    selected = product(c, selected, bit);
                }
                relation.push((selected, B::from(small_integer_bits(exponent as i32 - 127))));
            }
            c.assert_zero(relation);
        }
        NativeUnary::FloorSmall => {
            // Reuse the exact bounded-integer encoding check. Its returned
            // power is only an internal helper; no host-selected table is trusted.
            let helper = pow2_half_bits(raw, false)?;
            let _ = append_pow2_half(c, &out, false, raw, helper);
            let one = constant_word(c, BOOLEAN_ONE_BITS);
            let next_raw = adamw_ssa::reference::f32_add(raw, BOOLEAN_ONE_BITS)
                .map_err(|_| Error::Graph("small floor upper endpoint"))?;
            let child = adamw_ssa::operation_circuit_with_range_mode(
                adamw_ssa::Op::Add,
                raw,
                Some(BOOLEAN_ONE_BITS),
                None,
                next_raw,
                RangeMode::ByteLookupGkr,
            );
            let next = append_operation(c, child, &[&out, &one])?;
            let too_high = append_less(c, input, &out, input_raw, raw);
            c.assert_zero(vec![(too_high, B::one())]);
            let below_upper = append_less(c, input, &next, input_raw, next_raw);
            c.assert_zero(vec![(below_upper, B::one()), (0, -B::one())]);
            let lo = constant_word(c, small_integer_bits(-128));
            let hi = constant_word(c, small_integer_bits(128));
            let below_lo = append_less(c, &out, &lo, raw, small_integer_bits(-128));
            let above_hi = append_less(c, &hi, &out, small_integer_bits(128), raw);
            c.assert_zero(vec![(below_lo, B::one())]);
            c.assert_zero(vec![(above_hi, B::one())]);
            let negative_zero = constant_word(c, 0x8000_0000);
            let bad_zero = append_eq_bits(c, input, &negative_zero);
            c.assert_zero(vec![(bad_zero, B::one())]);
        }
    }
    Ok(out)
}
fn zero_flag(c: &mut Circuit, value: Wire) -> Wire {
    let actual = c.witness[value];
    let flag = boolean(c, actual.is_zero());
    let inverse = c.alloc(actual.inverse().unwrap_or_else(B::zero));
    c.assert_product(vec![(value, B::one())], vec![(flag, B::one())], vec![]);
    c.assert_product(
        vec![(value, B::one())],
        vec![(inverse, B::one())],
        vec![(0, B::one()), (flag, -B::one())],
    );
    flag
}
fn append_eq_bits(c: &mut Circuit, a: &WordWires, b: &WordWires) -> Wire {
    let difference = c.linear(vec![(a.raw, B::one()), (b.raw, -B::one())]);
    zero_flag(c, difference)
}
fn absolute_pattern(c: &mut Circuit, word: &WordWires) -> Wire {
    c.linear(
        word.bits[..31]
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect(),
    )
}
/// Unsigned magnitude patterns are31-bit integers. The Boolean result and a
/// nonnegative31-bit gap enforce b-a = result*(2*gap+1)-gap. Every integer in
/// this equation has magnitude below2^33, so field wrap cannot fake the order.
fn magnitude_less(c: &mut Circuit, a: Wire, b: Wire, av: u32, bv: u32) -> Wire {
    let yes = av < bv;
    let flag = boolean(c, yes);
    let gap = if yes {
        (bv - av - 1) as u64
    } else {
        (av - bv) as u64
    };
    let bits = (0..31)
        .map(|i| boolean(c, ((gap >> i) & 1) != 0))
        .collect::<Vec<_>>();
    let gap = c.linear(
        bits.iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect(),
    );
    c.assert_product(
        vec![(flag, B::one())],
        vec![(gap, B::from(2u64)), (0, B::one())],
        vec![(b, B::one()), (a, -B::one()), (gap, B::one())],
    );
    flag
}
fn append_less(c: &mut Circuit, a: &WordWires, b: &WordWires, av: u32, bv: u32) -> Wire {
    let aa = absolute_pattern(c, a);
    let bb = absolute_pattern(c, b);
    let less = magnitude_less(c, aa, bb, av & 0x7fff_ffff, bv & 0x7fff_ffff);
    let difference = c.linear(vec![(aa, B::one()), (bb, -B::one())]);
    let equal = zero_flag(c, difference);
    let greater = c.linear(vec![(0, B::one()), (less, -B::one()), (equal, -B::one())]);
    let a_zero = zero_flag(c, aa);
    let b_zero = zero_flag(c, bb);
    let a_nonzero = complement(c, a_zero);
    let b_nonzero = complement(c, b_zero);
    let a_negative = product(c, a.bits[31], a_nonzero);
    let b_negative = product(c, b.bits[31], b_nonzero);
    let a_nonnegative = complement(c, a_negative);
    let b_nonnegative = complement(c, b_negative);
    let sign_less = product(c, a_negative, b_nonnegative);
    let both_negative = product(c, a_negative, b_negative);
    let both_nonnegative = product(c, a_nonnegative, b_nonnegative);
    let negative_case = product(c, both_negative, greater);
    let positive_case = product(c, both_nonnegative, less);
    let out = c.linear(vec![
        (sign_less, B::one()),
        (negative_case, B::one()),
        (positive_case, B::one()),
    ]);
    c.assert_product(
        vec![(out, B::one())],
        vec![(out, B::one()), (0, -B::one())],
        vec![],
    );
    out
}
fn append_boolean_word(c: &mut Circuit, flag: Wire, raw: u32) -> WordWires {
    let out = allocate_word(c, raw);
    c.assert_zero(vec![
        (out.raw, B::one()),
        (flag, -B::from(BOOLEAN_ONE_BITS)),
    ]);
    out
}
fn append_select(
    c: &mut Circuit,
    condition: &WordWires,
    when_true: &WordWires,
    when_false: &WordWires,
    raw: u32,
) -> WordWires {
    let yes = c.witness[condition.raw] == B::from(BOOLEAN_ONE_BITS);
    let flag = boolean(c, yes);
    // These two raw encodings are the ONLY permitted condition words. In
    // particular, raw integer1 and negative zero are not Boolean true/false.
    c.assert_zero(vec![
        (condition.raw, B::one()),
        (flag, -B::from(BOOLEAN_ONE_BITS)),
    ]);
    let out = allocate_word(c, raw);
    c.assert_product(
        vec![(flag, B::one())],
        vec![(when_true.raw, B::one()), (when_false.raw, -B::one())],
        vec![(out.raw, B::one()), (when_false.raw, -B::one())],
    );
    out
}
fn append_bf16_cast(c: &mut Circuit, input: &WordWires, raw: u32) -> WordWires {
    // A sum of15 Boolean bits is zero iff all discarded sticky bits are zero;
    // it cannot wrap in the field. No host rounded word is trusted here.
    let lower = c.linear(
        input.bits[..15]
            .iter()
            .map(|&wire| (wire, B::one()))
            .collect(),
    );
    let lower_zero = zero_flag(c, lower);
    let sticky = complement(c, lower_zero);
    let both = product(c, sticky, input.bits[16]);
    let sticky_or_odd = c.linear(vec![
        (sticky, B::one()),
        (input.bits[16], B::one()),
        (both, -B::one()),
    ]);
    let round_up = product(c, input.bits[15], sticky_or_odd);
    let upper = c.linear(
        input.bits[16..]
            .iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    let out = allocate_word(c, raw);
    // upper<=65535, round_up in{0,1}; the complete integer relation is below
    // 2^33<p. Expanded output low16 bits must therefore be exactly zero.
    // allocate_word independently rejects an overflowed Inf/NaN result.
    c.assert_zero(vec![
        (out.raw, B::one()),
        (upper, -B::from(1u64 << 16)),
        (round_up, -B::from(1u64 << 16)),
    ]);
    out
}
fn unsigned_bits(c: &mut Circuit, value: u32, width: usize) -> (Wire, Vec<Wire>) {
    let bits = (0..width)
        .map(|i| boolean(c, ((value >> i) & 1) != 0))
        .collect::<Vec<_>>();
    let word = c.linear(
        bits.iter()
            .enumerate()
            .map(|(i, &wire)| (wire, B::from(1u64 << i)))
            .collect(),
    );
    (word, bits)
}
/// A small integer is represented by its exact raw FP32 encoding, NOT a
/// numerical field gradient. The8-bit magnitude and highest-one masks enforce
/// that encoding without a table or host-trusted cast. Every integer relation
/// is below2^33 in magnitude, so no modular alias can satisfy a false relation.
fn append_pow2_half(
    c: &mut Circuit,
    input: &WordWires,
    ceil: bool,
    input_raw: u32,
    raw: u32,
) -> WordWires {
    // Invalid host hints deliberately produce an unsatisfied assignment rather
    // than bypassing the same constraints used for a valid hint.
    let q = small_integral(input_raw).unwrap_or(0);
    let (m, bits) = unsigned_bits(c, q.unsigned_abs(), 8);
    let mut higher_zero = 0; // canonical fieldONE wire
    let mut highest = vec![1; 8]; // canonical fieldZERO wire
    for e in (0..8).rev() {
        highest[e] = product(c, bits[e], higher_zero);
        let not_bit = complement(c, bits[e]);
        higher_zero = product(c, higher_zero, not_bit);
    }
    let sign = input.bits[31];
    c.assert_product(
        vec![(sign, B::one())],
        vec![(higher_zero, B::one())],
        vec![],
    );
    let mut raw_terms = vec![(sign, B::from(1u64 << 31)), (input.raw, -B::one())];
    for (e, &flag) in highest.iter().enumerate() {
        let base = ((127 + e) as u64) << 23;
        let encoded = c.linear(vec![
            (0, B::from(base - (1u64 << 23))),
            (m, B::from(1u64 << (23 - e))),
        ]);
        let selected = product(c, flag, encoded);
        raw_terms.push((selected, B::one()));
    }
    c.assert_zero(raw_terms);
    let sign_m = product(c, sign, m);
    let signed_q = c.linear(vec![(m, B::one()), (sign_m, -B::from(2u64))]);
    let biased = (512 + q) as u32;
    let h_hint = biased >> 1;
    let lo_hint = biased & 1;
    let (h, _) = unsigned_bits(c, h_hint, 9);
    let lo = boolean(c, lo_hint != 0);
    c.assert_zero(vec![
        (h, B::from(2u64)),
        (lo, B::one()),
        (0, -B::from(512u64)),
        (signed_q, -B::one()),
    ]);
    let exponent_hint = h_hint as i32 - 129 + if ceil { lo_hint as i32 } else { 0 };
    let (exponent, _) = unsigned_bits(c, (exponent_hint as u32) & 255, 8);
    let mut equation = vec![(exponent, B::one()), (h, -B::one()), (0, B::from(129u64))];
    if ceil {
        equation.push((lo, -B::one()));
    }
    c.assert_zero(equation);
    let inverse = c.alloc(c.witness[exponent].inverse().unwrap_or_else(B::zero));
    c.assert_product(
        vec![(exponent, B::one())],
        vec![(inverse, B::one())],
        vec![(0, B::one())],
    );
    let out = allocate_word(c, raw);
    c.assert_zero(vec![(out.raw, B::one()), (exponent, -B::from(1u64 << 23))]);
    out
}

/// Input words are constrained even when used directly as an output or left
/// unused. Their 32 bits reconstruct the raw integer below p; exponent 255 is
/// excluded in the circuit as well as by the hint executor.
fn allocate_word(c: &mut Circuit, raw: u32) -> WordWires {
    let value = c.alloc(B::from(raw));
    let bits: [Wire; 32] = std::array::from_fn(|i| {
        let w = c.alloc(B::from((raw >> i) & 1));
        c.assert_product(
            vec![(w, B::one())],
            vec![(w, B::one()), (0, -B::one())],
            vec![],
        );
        w
    });
    let mut reconstruction = vec![(value, -B::one())];
    reconstruction.extend(
        bits.iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i))),
    );
    c.assert_zero(reconstruction);
    let mut all_exponent_bits = bits[23];
    for &bit in &bits[24..31] {
        let out = c.alloc(c.witness[all_exponent_bits] * c.witness[bit]);
        c.assert_product(
            vec![(all_exponent_bits, B::one())],
            vec![(bit, B::one())],
            vec![(out, B::one())],
        );
        all_exponent_bits = out;
    }
    c.assert_zero(vec![(all_exponent_bits, B::one())]);
    WordWires { raw: value, bits }
}

fn map_word(word: &WordWires, mapping: &[Wire]) -> WordWires {
    WordWires {
        raw: mapping[word.raw],
        bits: word.bits.map(|w| mapping[w]),
    }
}

fn check_budget(c: &Circuit) -> Result<(), Error> {
    let limit = 1usize << adamw_ssa::MAX_PROGRAM_VARIABLES;
    if c.program.wires > limit
        || c.program.linear.len() > limit
        || c.program.mul.len() > limit
        || c.program.byte_queries.len() > limit
    {
        return Err(Error::Budget);
    }
    Ok(())
}

fn append_operation(
    parent: &mut Circuit,
    child: adamw_ssa::Circuit,
    operands: &[&WordWires],
) -> Result<WordWires, Error> {
    if child.inputs.len() != operands.len()
        || child.outputs.len() != 1
        || child.program.wires != child.witness.len()
        || !child.program.shape_ok()
    {
        return Err(Error::Graph("operation gadget shape"));
    }
    let limit = 1usize << adamw_ssa::MAX_PROGRAM_VARIABLES;
    if parent.witness.len().saturating_add(child.witness.len()) > limit
        || parent
            .program
            .linear
            .len()
            .saturating_add(child.program.linear.len())
            > limit
        || parent
            .program
            .mul
            .len()
            .saturating_add(child.program.mul.len())
            > limit
        || parent
            .program
            .byte_queries
            .len()
            .saturating_add(child.program.byte_queries.len())
            > limit
    {
        return Err(Error::Budget);
    }
    let mut mapping = vec![NO_WIRE; child.witness.len()];
    mapping[0] = 0;
    mapping[1] = 1;
    for (source, target) in child.inputs.iter().zip(operands) {
        for (source, target) in std::iter::once((source.raw, target.raw))
            .chain(source.bits.into_iter().zip(target.bits))
        {
            if mapping[source] != NO_WIRE && mapping[source] != target {
                return Err(Error::Graph("operation input alias"));
            }
            mapping[source] = target;
        }
    }
    for (wire, &value) in child.witness.iter().enumerate().skip(2) {
        if mapping[wire] == NO_WIRE {
            mapping[wire] = parent.alloc(value);
        }
    }
    let output = map_word(&child.outputs[0], &mapping);
    let child = Circuit {
        witness: child.witness,
        program: child.program,
    };
    // Includes all arithmetic gates AND byte-query IDs; the composed LogUp
    // proof must still authenticate membership for those queries.
    parent.append_mapped(&child, &mapping);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_id_three_bit_constraints_reject_coherent_out_of_range_assignments() {
        let make = |raw| {
            let mut circuit = Circuit::new();
            let input = allocate_word(&mut circuit, raw);
            append_native_unary(&mut circuit, NativeUnary::TokenId3Bits, &input, raw, raw).unwrap();
            circuit
        };
        let approved = make(0);
        for raw in 0..8 {
            let valid = make(raw);
            assert_eq!(valid.program, approved.program);
            valid.check().unwrap();
        }
        // Reconstruct both raw words, all32bits and all helper assignments
        // coherently. Only the approved three-bit domain prevents acceptance.
        for raw in [8, 255, 0x8000_0000, 0x3f80_0000] {
            let invalid = make(raw);
            assert_eq!(invalid.program, approved.program);
            assert!(invalid.check().is_err());
        }
    }

    fn unary(op: Op) -> Graph {
        let mut g = Graph::new(1);
        let y = g.operation(op, 0, None, None);
        g.outputs = vec![y];
        g
    }
    fn binary(op: Op) -> Graph {
        let mut g = Graph::new(2);
        let y = g.operation(op, 0, Some(1), None);
        g.outputs = vec![y];
        g
    }
    fn output(g: &Graph, input: &[u32]) -> u32 {
        g.eval(input).unwrap()[g.outputs[0]]
    }

    #[test]
    fn ordered_fp32_additions_round_at_each_node_not_only_the_final_output() {
        let mut g = Graph::new(3);
        let first = g.operation(Op::Add, 0, Some(1), None);
        let last = g.operation(Op::Add, first, Some(2), None);
        g.outputs = vec![last];
        let input = [
            1f32.to_bits(),
            (2f32.powi(-24)).to_bits(),
            (2f32.powi(-24)).to_bits(),
        ];
        let expected = ((f32::from_bits(input[0]) + f32::from_bits(input[1]))
            + f32::from_bits(input[2]))
        .to_bits();
        assert_eq!(output(&g, &input), expected);
        assert_eq!(expected, 1f32.to_bits());
        let rounded_only_once = (1f64 + 2f64.powi(-24) + 2f64.powi(-24)) as f32;
        assert_ne!(expected, rounded_only_once.to_bits());
        let c = g.compile(&input).unwrap();
        c.circuit.check().unwrap();
        assert!(!c.circuit.program.byte_queries.is_empty());
    }

    #[test]
    fn ordered_fp32_fma_is_distinct_from_separate_multiply_and_add() {
        let input = [0x3f80_0001, 0x3f7f_fffe, (-1f32).to_bits()];
        let mut g = Graph::new(3);
        let mul = g.operation(Op::Mul, 0, Some(1), None);
        let separate = g.operation(Op::Add, mul, Some(2), None);
        let fused = g.operation(Op::Fma, 0, Some(1), Some(2));
        g.outputs = vec![separate, fused];
        let v = g.eval(&input).unwrap();
        let [a, b, c] = input.map(f32::from_bits);
        assert_eq!(v[separate], (a * b + c).to_bits());
        assert_eq!(v[fused], a.mul_add(b, c).to_bits());
        assert_ne!(v[separate], v[fused]);
        g.compile(&input).unwrap().circuit.check().unwrap();
    }

    #[test]
    fn ordered_fp32_matches_scalar_division_sqrt_subnormals_and_signed_zero() {
        let cases = [
            (
                binary(Op::Div),
                vec![1f32.to_bits(), 3f32.to_bits()],
                (1f32 / 3f32).to_bits(),
            ),
            (
                binary(Op::Sub),
                vec![0x3f80_0001, 1f32.to_bits()],
                (f32::from_bits(0x3f80_0001) - 1f32).to_bits(),
            ),
            (binary(Op::Mul), vec![3, 0.5f32.to_bits()], 2),
            (binary(Op::Div), vec![1, 1f32.to_bits()], 1),
            (
                binary(Op::Mul),
                vec![0x8000_0000, 2f32.to_bits()],
                0x8000_0000,
            ),
            (unary(Op::Sqrt), vec![2f32.to_bits()], 2f32.sqrt().to_bits()),
            (unary(Op::Sqrt), vec![0x8000_0000], 0x8000_0000),
        ];
        for (g, input, expected) in cases {
            assert_eq!(output(&g, &input), expected);
            g.compile(&input).unwrap().circuit.check().unwrap();
        }
    }

    #[test]
    fn ordered_fp32_rejects_altered_raw_words_bits_constants_and_nonboolean_bits() {
        let mut g = Graph::new(1);
        let two = g.constant(2f32.to_bits());
        let y = g.operation(Op::Mul, 0, Some(two), None);
        g.outputs = vec![y];
        let compiled = g.compile(&[1.5f32.to_bits()]).unwrap();
        compiled.circuit.check().unwrap();
        for wire in [
            compiled.input_words[0].raw,
            compiled.input_words[0].bits[0],
            compiled.node_words[two].raw,
            compiled.output_words[0].raw,
            compiled.output_words[0].bits[0],
        ] {
            let mut bad = compiled.circuit.clone();
            bad.witness[wire] += B::one();
            assert!(bad.check().is_err(), "unbound word/bit wire {wire}");
        }
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.input_words[0].bits[0]] = B::from(2u64);
        assert!(bad.check().is_err());
    }

    #[test]
    fn ordered_fp32_topology_is_independent_of_private_values() {
        let mut g = Graph::new(3);
        let x = g.operation(Op::Mul, 0, Some(1), None);
        let y = g.operation(Op::Add, x, Some(2), None);
        g.outputs = vec![y];
        let a = g
            .compile(&[1.5f32.to_bits(), (-2f32).to_bits(), 0])
            .unwrap();
        let b = g
            .compile(&[0.125f32.to_bits(), 64f32.to_bits(), 1f32.to_bits()])
            .unwrap();
        a.circuit.check().unwrap();
        b.circuit.check().unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        assert_eq!(a.input_words, b.input_words);
        assert_eq!(a.output_words, b.output_words);
        assert_ne!(a.circuit.witness, b.circuit.witness);
        let digest = g.digest().unwrap();
        if let Node::Operation { op, .. } = &mut g.nodes[y] {
            *op = Op::Sub;
        }
        assert_ne!(digest, g.digest().unwrap());
    }

    #[test]
    fn ordered_fp32_subgraph_preserves_required_order_and_original_input_indices() {
        let mut g = Graph::new(4);
        let mul = g.operation(Op::Mul, 0, Some(2), None);
        let unused = g.operation(Op::Sqrt, 3, None, None);
        let out = g.operation(Op::Add, mul, Some(1), None);
        g.outputs = vec![out, unused];
        let pruned = g.subgraph(&[out]).unwrap();
        assert_eq!(pruned.input_indices, vec![0, 1, 2]);
        assert_eq!(pruned.node_indices, vec![0, 1, 2, mul, out]);
        let input = [
            2f32.to_bits(),
            5f32.to_bits(),
            3f32.to_bits(),
            (-1f32).to_bits(),
        ];
        assert!(g.eval(&input).is_err()); // discarded negative sqrt is not executed
        let projected = pruned.project_inputs(&input).unwrap();
        assert_eq!(output(&pruned.graph, &projected), 11f32.to_bits());
        assert!(pruned.project_inputs(&input[..3]).is_err());
        pruned
            .graph
            .compile(&projected)
            .unwrap()
            .circuit
            .check()
            .unwrap();
    }

    #[test]
    fn ordered_fp32_invalid_graphs_and_nonfinite_domain_fail_closed() {
        assert!(binary(Op::Div).eval(&[1f32.to_bits(), 0]).is_err());
        assert!(
            binary(Op::Mul)
                .eval(&[0x7f7f_ffff, 2f32.to_bits()])
                .is_err()
        );
        assert!(binary(Op::Add).eval(&[0x7f80_0000, 0]).is_err());
        assert!(binary(Op::Add).eval(&[0x7fc0_0000, 0]).is_err());
        assert!(unary(Op::Sqrt).eval(&[(-1f32).to_bits()]).is_err());
        let mut g = binary(Op::Mul);
        g.nodes[2] = Node::Operation {
            op: Op::Mul,
            a: 0,
            b: None,
            c: None,
        };
        assert!(g.validate().is_err());
        g.nodes[2] = Node::Operation {
            op: Op::Mul,
            a: 2,
            b: Some(1),
            c: None,
        };
        assert!(g.validate().is_err());
        g.nodes[2] = Node::Const { bits: 0x7f80_0000 };
        assert!(g.validate().is_err());
        let mut g = binary(Op::Add);
        g.nodes.swap(0, 1);
        assert!(g.validate().is_err());
    }

    #[test]
    fn numeric_less_is_constrained_across_signs_zeroes_subnormals_and_extremes() {
        let values = [
            0xff7f_ffff,
            (-1f32).to_bits(),
            0x8080_0000,
            0x8000_0001,
            0x8000_0000,
            0,
            1,
            0x0080_0000,
            1f32.to_bits(),
            0x7f7f_ffff,
        ];
        let mut graph = Graph::new(2);
        let lt = graph.less(0, 1);
        graph.outputs = vec![lt];
        for &a in &values {
            for &b in &values {
                let expected = if f32::from_bits(a) < f32::from_bits(b) {
                    BOOLEAN_ONE_BITS
                } else {
                    0
                };
                assert_eq!(output(&graph, &[a, b]), expected);
                let compiled = graph.compile(&[a, b]).unwrap();
                compiled.circuit.check().unwrap();
                assert_eq!(
                    compiled.circuit.witness[compiled.output_words[0].raw],
                    B::from(expected)
                );
            }
        }
        for pair in [[0, 0x8000_0000], [0x8000_0000, 0]] {
            assert_eq!(output(&graph, &pair), 0);
        }
    }

    #[test]
    fn bit_equality_and_select_preserve_raw_token_ids_signed_zero_and_subnormals() {
        let mut graph = Graph::new(4);
        let equal = graph.eq_bits(0, 1);
        let chosen = graph.select(equal, 2, 3);
        graph.outputs = vec![equal, chosen];
        for input in [
            [0, 0x8000_0000, 0x8000_0000, 1],
            [0x8000_0000, 0x8000_0000, 0x8000_0000, 1],
            [1, 1, 0x8000_0001, 0],
            [1, 2, 0x8000_0000, 1],
        ] {
            let actual = graph.eval(&input).unwrap();
            let yes = input[0] == input[1];
            assert_eq!(actual[equal], if yes { BOOLEAN_ONE_BITS } else { 0 });
            assert_eq!(actual[chosen], input[if yes { 2 } else { 3 }]);
            graph.compile(&input).unwrap().circuit.check().unwrap();
        }
    }

    #[test]
    fn select_rejects_noncanonical_conditions_in_gates_not_only_in_executor() {
        let mut graph = Graph::new(3);
        let selected = graph.select(0, 1, 2);
        graph.outputs = vec![selected];
        for raw in [0x8000_0000, 1, 0.5f32.to_bits(), 2f32.to_bits()] {
            assert!(graph.eval(&[raw, 0x8000_0000, 1]).is_err());
            // Bypass ONLY the host evaluator to test the actual canonical
            // selection constraints with entirely valid finite input words.
            let mut circuit = Circuit::new();
            let condition = allocate_word(&mut circuit, raw);
            let yes = allocate_word(&mut circuit, 0x8000_0000);
            let no = allocate_word(&mut circuit, 1);
            append_select(&mut circuit, &condition, &yes, &no, 1);
            assert!(
                circuit.check().is_err(),
                "unsupported condition accepted by gates: {raw:08x}"
            );
        }
        for condition in [0, BOOLEAN_ONE_BITS] {
            let compiled = graph.compile(&[condition, 0x8000_0000, 1]).unwrap();
            compiled.circuit.check().unwrap();
            let expected = if condition == 0 { 1 } else { 0x8000_0000 };
            assert_eq!(output(&graph, &[condition, 0x8000_0000, 1]), expected);
        }
    }

    #[test]
    fn raw_assertion_rejects_signed_zero_alias_and_coherent_wrong_input_word() {
        let mut graph = Graph::new(2);
        let checked = graph.assert_equal(0, 1);
        graph.outputs = vec![checked];
        assert!(graph.eval(&[0, 0x8000_0000]).is_err());
        let mut compiled = graph.compile(&[1f32.to_bits(); 2]).unwrap();
        compiled.circuit.check().unwrap();
        assert_eq!(compiled.output_words[0], compiled.input_words[0]);
        // Keep the changed input's raw word and all32 bits consistent. Only
        // the equality constraint can identify this otherwise valid new word.
        let changed = 0x3f80_0001u32;
        let word = &compiled.input_words[1];
        compiled.circuit.witness[word.raw] = B::from(changed);
        for (i, &wire) in word.bits.iter().enumerate() {
            compiled.circuit.witness[wire] = B::from((changed >> i) & 1);
        }
        assert!(compiled.circuit.check().is_err());
    }

    #[test]
    fn raw_predicate_outputs_bits_and_selection_cannot_be_altered() {
        let mut graph = Graph::new(3);
        let lt = graph.less(0, 1);
        let eq = graph.eq_bits(0, 1);
        let selected = graph.select(lt, 0, 2);
        graph.outputs = vec![lt, eq, selected];
        let compiled = graph.compile(&[(-1f32).to_bits(), 0, 0x8000_0000]).unwrap();
        compiled.circuit.check().unwrap();
        for word in &compiled.output_words {
            for wire in [word.raw, word.bits[0], word.bits[31]] {
                let mut witness = compiled.circuit.witness.clone();
                witness[wire] += B::one();
                assert!(compiled.circuit.program.check(&witness).is_err());
            }
        }
    }

    #[test]
    fn raw_node_topology_is_private_value_independent_and_subgraphs_keep_guards() {
        let mut graph = Graph::new(3);
        let lt = graph.less(0, 1);
        let eq = graph.eq_bits(0, 1);
        let selected = graph.select(lt, 0, 1);
        let checked = graph.assert_equal(selected, 2);
        graph.outputs = vec![checked, eq];
        let a = graph
            .compile(&[1f32.to_bits(), 2f32.to_bits(), 1f32.to_bits()])
            .unwrap();
        let b = graph
            .compile(&[4f32.to_bits(), (-3f32).to_bits(), (-3f32).to_bits()])
            .unwrap();
        a.circuit.check().unwrap();
        b.circuit.check().unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        assert_eq!(a.output_words, b.output_words);
        assert_eq!(a.input_words, b.input_words);
        let sub = graph.subgraph(&[checked]).unwrap();
        assert_eq!(sub.input_indices, vec![0, 1, 2]);
        assert!(
            sub.graph
                .nodes
                .iter()
                .any(|n| matches!(n, Node::AssertEqual { .. }))
        );
        assert!(
            sub.graph
                .nodes
                .iter()
                .all(|n| !matches!(n, Node::EqBits { .. })),
            "unused equality was not pruned"
        );
        let valid = [4f32.to_bits(), (-3f32).to_bits(), (-3f32).to_bits()];
        sub.graph
            .compile(&sub.project_inputs(&valid).unwrap())
            .unwrap()
            .circuit
            .check()
            .unwrap();
        assert!(
            sub.graph
                .eval(&[4f32.to_bits(), (-3f32).to_bits(), 4f32.to_bits()])
                .is_err()
        );
        let mut local = Graph::new(2);
        let less = local
            .append_node_remapped(
                Node::Less { a: 3, b: 8 },
                &[
                    usize::MAX,
                    usize::MAX,
                    usize::MAX,
                    1,
                    usize::MAX,
                    usize::MAX,
                    usize::MAX,
                    usize::MAX,
                    0,
                ],
            )
            .unwrap();
        local.outputs = vec![less];
        assert_eq!(
            output(&local, &[2f32.to_bits(), 1f32.to_bits()]),
            BOOLEAN_ONE_BITS
        );
        assert!(
            local
                .append_node_remapped(Node::EqBits { a: 3, b: 7 }, &[usize::MAX; 8])
                .is_err()
        );
        assert!(
            local
                .append_node_remapped(Node::Input { index: 0 }, &[0])
                .is_err()
        );
        assert_eq!(
            Node::Select {
                condition: 1,
                when_true: 2,
                when_false: 3
            }
            .dependencies(),
            vec![1, 2, 3]
        );
        assert!(Node::AssertEqual { a: 0, b: 1 }.is_gate());
        assert!(!Node::Const { bits: 0 }.is_gate());
    }

    #[test]
    fn old_graph_digest_bytes_stay_unchanged_and_new_node_policies_are_bound() {
        let graph = binary(Op::Add);
        let mut old = Sha256::new();
        old.update(b"private-training-ordered-fp32-graph-v1\0");
        old.update(2u64.to_le_bytes());
        old.update(3u64.to_le_bytes());
        for input in [0u64, 1] {
            old.update([0]);
            old.update(input.to_le_bytes());
        }
        old.update([2, 0]);
        old.update(0u64.to_le_bytes());
        old.update(1u64.to_le_bytes());
        old.update(u64::MAX.to_le_bytes());
        old.update(1u64.to_le_bytes());
        old.update(2u64.to_le_bytes());
        let expected: [u8; 32] = old.finalize().into();
        assert_eq!(graph.digest().unwrap(), expected);
        let mut graph = Graph::new(2);
        let out = graph.less(0, 1);
        graph.outputs = vec![out];
        let less = graph.digest().unwrap();
        graph.nodes[out] = Node::EqBits { a: 0, b: 1 };
        let eq = graph.digest().unwrap();
        assert_ne!(less, eq);
        graph.nodes[out] = Node::AssertEqual { a: 0, b: 1 };
        assert_ne!(eq, graph.digest().unwrap());
        graph.nodes[out] = Node::Less { a: out, b: 0 };
        assert!(graph.validate().is_err());
        let mut graph = Graph::new(3);
        let out = graph.select(0, 1, 2);
        graph.outputs = vec![out];
        assert!(graph.eval(&[0x7f80_0000, 0, 0]).is_err());
    }

    #[test]
    fn bf16_cast_rounds_half_ties_to_even_for_both_signs() {
        let mut graph = Graph::new(1);
        let cast = graph.bf16_cast(0);
        graph.outputs = vec![cast];
        for (raw, expected) in [
            (0x3f80_7fff, 0x3f80_0000),
            (0x3f80_8000, 0x3f80_0000),
            (0x3f80_8001, 0x3f81_0000),
            (0x3f81_8000, 0x3f82_0000),
            (0x3fff_8000, 0x4000_0000),
            (0xbf80_7fff, 0xbf80_0000),
            (0xbf80_8000, 0xbf80_0000),
            (0xbf80_8001, 0xbf81_0000),
            (0xbf81_8000, 0xbf82_0000),
            (0xbfff_8000, 0xc000_0000),
        ] {
            assert_eq!(output(&graph, &[raw]), expected);
            let compiled = graph.compile(&[raw]).unwrap();
            compiled.circuit.check().unwrap();
            assert_eq!(
                compiled.circuit.witness[compiled.output_words[0].raw],
                B::from(expected)
            );
        }
    }

    #[test]
    fn bf16_cast_preserves_signed_zero_and_bf16_subnormals_without_flush_to_zero() {
        let mut graph = Graph::new(1);
        let cast = graph.bf16_cast(0);
        graph.outputs = vec![cast];
        for (raw, expected) in [
            (0, 0),
            (0x8000_0000, 0x8000_0000),
            (1, 0),
            (0x8000_0001, 0x8000_0000),
            (0x0000_8000, 0),
            (0x8000_8000, 0x8000_0000),
            (0x0000_8001, 0x0001_0000),
            (0x8000_8001, 0x8001_0000),
            (0x0001_0000, 0x0001_0000),
            (0x0001_8000, 0x0002_0000),
            (0x007f_8000, 0x0080_0000),
            (0x807f_8000, 0x8080_0000),
        ] {
            assert_eq!(output(&graph, &[raw]), expected);
            graph.compile(&[raw]).unwrap().circuit.check().unwrap();
        }
    }

    #[test]
    fn bf16_cast_max_finite_and_overflow_are_enforced_by_actual_constraints() {
        let mut graph = Graph::new(1);
        let cast = graph.bf16_cast(0);
        graph.outputs = vec![cast];
        for raw in [0x7f7f_0000, 0x7f7f_7fff, 0xff7f_0000, 0xff7f_7fff] {
            let expected = raw & 0xffff_0000;
            assert_eq!(output(&graph, &[raw]), expected);
            graph.compile(&[raw]).unwrap().circuit.check().unwrap();
        }
        for raw in [0x7f7f_8000, 0x7f7f_ffff, 0xff7f_8000, 0xff7f_ffff] {
            assert!(graph.eval(&[raw]).is_err());
            for claim in [raw & 0xffff_0000, (raw & 0x8000_0000) | 0x7f80_0000] {
                let mut circuit = Circuit::new();
                let input = allocate_word(&mut circuit, raw);
                append_bf16_cast(&mut circuit, &input, claim);
                assert!(
                    circuit.check().is_err(),
                    "BF16 overflow accepted at{raw:08x} claim{claim:08x}"
                );
            }
        }
    }

    #[test]
    fn bf16_cast_rejects_wrong_rounding_and_nonzero_output_low_bits() {
        for (raw, claim) in [
            (0x3f80_8000, 0x3f81_0000),
            (0x3f81_8000, 0x3f81_0000),
            (0xbf80_8000, 0xbf81_0000),
            (0x3f80_0001, 0x3f80_0001),
            (0x0000_8001, 0),
        ] {
            let mut circuit = Circuit::new();
            let input = allocate_word(&mut circuit, raw);
            append_bf16_cast(&mut circuit, &input, claim);
            assert!(
                circuit.check().is_err(),
                "incorrect BF16 cast accepted at{raw:08x} claim{claim:08x}"
            );
        }
    }

    #[test]
    fn bf16_node_remaps_prunes_and_has_witness_independent_program() {
        let mut graph = Graph::new(2);
        let cast = graph.bf16_cast(1);
        graph.outputs = vec![cast];
        assert_eq!(graph.nodes[cast].dependencies(), vec![1]);
        assert!(graph.nodes[cast].is_gate());
        let sub = graph.subgraph(&[cast]).unwrap();
        assert_eq!(sub.input_indices, vec![1]);
        assert!(matches!(sub.graph.nodes[1], Node::Bf16Cast { a: 0 }));
        let a = sub.graph.compile(&[0x3f80_8000]).unwrap();
        let b = sub.graph.compile(&[0x8000_8001]).unwrap();
        a.circuit.check().unwrap();
        b.circuit.check().unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        assert_ne!(a.circuit.witness, b.circuit.witness);
        let digest = graph.digest().unwrap();
        graph.nodes[cast] = Node::AssertEqual { a: 1, b: 1 };
        assert_ne!(digest, graph.digest().unwrap());
        graph.nodes[cast] = Node::Bf16Cast { a: cast };
        assert!(graph.validate().is_err());
    }

    #[test]
    fn power_of_two_half_proves_all_required_integral_exponents_and_both_rounding_directions() {
        for ceil in [false, true] {
            let mut graph = Graph::new(1);
            let out = graph.pow2_half(0, ceil);
            graph.outputs = vec![out];
            for q in -150i32..=128 {
                let exponent = if ceil {
                    (q as f64 / 2.0).ceil() as i32
                } else {
                    (q as f64 / 2.0).floor() as i32
                };
                let expected = 2f32.powi(exponent).to_bits();
                let input = (q as f32).to_bits();
                assert_eq!(output(&graph, &[input]), expected, "q{q} ceil{ceil}");
                graph.compile(&[input]).unwrap().circuit.check().unwrap();
            }
        }
    }
    #[test]
    fn power_of_two_half_accepts_only_canonical_integer_inputs_and_normal_outputs() {
        for ceil in [false, true] {
            let mut graph = Graph::new(1);
            let out = graph.pow2_half(0, ceil);
            graph.outputs = vec![out];
            for raw in [
                0x8000_0000,
                0.5f32.to_bits(),
                (-0.5f32).to_bits(),
                1,
                256f32.to_bits(),
                (-256f32).to_bits(),
            ] {
                assert!(graph.eval(&[raw]).is_err());
                let mut circuit = Circuit::new();
                let input = allocate_word(&mut circuit, raw);
                append_pow2_half(&mut circuit, &input, ceil, raw, 1f32.to_bits());
                assert!(
                    circuit.check().is_err(),
                    "invalid exponent passed gates: {raw:08x}"
                );
            }
            for q in -255i32..=255 {
                let e = q.div_euclid(2) + if ceil { q.rem_euclid(2) } else { 0 };
                let input = (q as f32).to_bits();
                if (-126..=127).contains(&e) {
                    assert_eq!(output(&graph, &[input]), ((127 + e) as u32) << 23);
                } else {
                    assert!(graph.eval(&[input]).is_err());
                    let mut circuit = Circuit::new();
                    let word = allocate_word(&mut circuit, input);
                    append_pow2_half(&mut circuit, &word, ceil, input, 1f32.to_bits());
                    assert!(
                        circuit.check().is_err(),
                        "non-normal power passed gates at{q} ceil{ceil}"
                    );
                }
            }
        }
    }
    #[test]
    fn power_of_two_half_rejects_wrong_normal_power_mantissa_and_raw_integer_code() {
        for claim in [4f32.to_bits(), 8f32.to_bits() | 1, (-8f32).to_bits()] {
            let mut circuit = Circuit::new();
            let raw = 5f32.to_bits();
            let input = allocate_word(&mut circuit, raw);
            append_pow2_half(&mut circuit, &input, true, raw, claim);
            assert!(circuit.check().is_err());
        }
        let mut graph = Graph::new(1);
        let out = graph.pow2_half(0, false);
        graph.outputs = vec![out];
        let mut compiled = graph.compile(&[37f32.to_bits()]).unwrap();
        compiled.circuit.check().unwrap();
        let word = &compiled.input_words[0];
        let altered = 38f32.to_bits();
        compiled.circuit.witness[word.raw] = B::from(altered);
        for (i, &wire) in word.bits.iter().enumerate() {
            compiled.circuit.witness[wire] = B::from((altered >> i) & 1);
        }
        assert!(compiled.circuit.check().is_err());
    }
    #[test]
    fn power_of_two_half_program_is_witness_independent_and_policy_bound() {
        let mut graph = Graph::new(2);
        let out = graph.pow2_half(1, false);
        graph.outputs = vec![out];
        let sub = graph.subgraph(&[out]).unwrap();
        assert_eq!(sub.input_indices, vec![1]);
        assert!(matches!(
            sub.graph.nodes[1],
            Node::Pow2Half { a: 0, ceil: false }
        ));
        assert_eq!(sub.graph.nodes[1].dependencies(), vec![0]);
        assert!(sub.graph.nodes[1].is_gate());
        let a = sub.graph.compile(&[(-150f32).to_bits()]).unwrap();
        let b = sub.graph.compile(&[128f32.to_bits()]).unwrap();
        a.circuit.check().unwrap();
        b.circuit.check().unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        let digest = graph.digest().unwrap();
        graph.nodes[out] = Node::Pow2Half { a: 1, ceil: true };
        assert_ne!(digest, graph.digest().unwrap());
        graph.nodes[out] = Node::Pow2Half {
            a: out,
            ceil: false,
        };
        assert!(graph.validate().is_err());
        eprintln!(
            "POW2_HALF_SHAPE wires={} linear={} mul={} bytequeries={}",
            a.circuit.program.wires,
            a.circuit.program.linear.len(),
            a.circuit.program.mul.len(),
            a.circuit.program.byte_queries.len()
        );
    }
}

#[cfg(test)]
mod native_ftz_graph_tests {
    use super::*;

    fn graph(op: Op) -> Graph {
        let mut graph = Graph::new(if op == Op::Fma { 3 } else { 2 });
        let out =
            graph.native_operation(op, 0, Some(1), if op == Op::Fma { Some(2) } else { None });
        graph.outputs = vec![out];
        graph
    }

    #[test]
    fn native_ftz_nodes_have_disjoint_policy_and_both_lowerings_constrain_them() {
        for (op, edge, control) in [
            (
                Op::Mul,
                vec![0x3f7fffff, 0x00800000],
                vec![0x3f800000, 0x00800000],
            ),
            (
                Op::Div,
                vec![0x00ffffff, 0x40000000],
                vec![0x01000000, 0x40000000],
            ),
            (
                Op::Fma,
                vec![0x3f7fffff, 0x00800000, 0],
                vec![0x3f800000, 0x00800000, 0],
            ),
        ] {
            let native = graph(op);
            let mut gradual = native.clone();
            if let Node::Operation { op: old, .. } = gradual.nodes.last_mut().unwrap() {
                *old = op;
            }
            assert_ne!(native.digest().unwrap(), gradual.digest().unwrap());
            assert_eq!(*native.eval(&edge).unwrap().last().unwrap(), 0);
            assert_eq!(*gradual.eval(&edge).unwrap().last().unwrap(), 0x00800000);
            for lowering in [Fp32Lowering::IndependentV1, Fp32Lowering::SharedDecodeV1] {
                let mut compiled = native.compile_with_lowering(&edge, lowering).unwrap();
                let normal = native.compile_with_lowering(&control, lowering).unwrap();
                assert_eq!(compiled.circuit.program, normal.circuit.program);
                compiled.circuit.check().unwrap();
                normal.circuit.check().unwrap();
                let word = &compiled.output_words[0];
                compiled.circuit.witness[word.raw] = B::from(0x00800000u32);
                for (i, &wire) in word.bits.iter().enumerate() {
                    compiled.circuit.witness[wire] = B::from((0x00800000u32 >> i) & 1);
                }
                assert!(compiled.circuit.check().is_err());
            }
        }
    }

    #[test]
    fn native_upgrade_preserves_node_ids_and_does_not_change_historical_graphs() {
        let mut graph = Graph::new(3);
        let original = graph.operation(Op::Mul, 0, Some(1), None);
        graph.outputs = vec![original];
        let legacy_digest = graph.digest().unwrap();
        let start = graph.nodes.len();
        let next = graph.operation(Op::Fma, 0, Some(1), Some(2));
        graph.native_arithmetic_since(start).unwrap();
        assert!(matches!(
            graph.nodes[original],
            Node::Operation { op: Op::Mul, .. }
        ));
        assert!(matches!(
            graph.nodes[next],
            Node::Operation {
                op: Op::NativeFma,
                ..
            }
        ));
        graph.nodes.truncate(start);
        assert_eq!(graph.digest().unwrap(), legacy_digest);
        assert!(graph.native_arithmetic_since(start + 1).is_err());
    }
}

#[cfg(test)]
mod native_ftz_identity_tests {
    use super::*;
    #[test]
    fn native_unit_multiply_simplification_keeps_result_flush() {
        for unit in [0x3f800000, 0xbf800000] {
            let mut graph = Graph::new(1);
            let one = graph.constant(unit);
            let result = graph.native_operation_simplified(Op::Mul, 0, Some(one), None);
            graph.outputs = vec![result];
            let expected = unit & 0x80000000;
            assert_eq!(graph.eval(&[1]).unwrap()[result], expected);
            graph.compile(&[1]).unwrap().circuit.check().unwrap();
        }
    }
}
