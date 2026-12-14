//! Instruction-derived native CPU exp/log arithmetic for the tiny transformer.
//!
//! Constants and FMA boundaries come from the pinned arm64 objects, whose
//! floating arithmetic sections are byte-identical to diagnostic recompilation.
//! These builders constrain arithmetic; no native outputs or lookup samples are
//! embedded. Arithmetic uses the declared RNE-then-FTZ policy. This differs from
//! native CPU flushing in a narrow underflow window; see
//! python/marin_fp8_cpu/NUMERICAL_FIDELITY_NOTES.txt for the correspondence claim.
//! The positive logarithm accepts normal finite inputs. Exp retains the native
//! clamps and approximation, with finite arithmetic enforced at every node.

use super::fp32_graph::{Error, Graph, NativeUnary, NodeId, Op};
use std::collections::HashMap;

/// Native loss row zero separately rounds the final exponent * ln(2)-high.
/// Native rows one through three contract that multiply with the final add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogTail {
    Separate,
    Fused,
}

struct Native<'a> {
    graph: &'a mut Graph,
    constants: HashMap<u32, NodeId>,
    flushed: HashMap<NodeId, NodeId>,
}

impl<'a> Native<'a> {
    fn new(graph: &'a mut Graph) -> Self {
        Self {
            graph,
            constants: HashMap::new(),
            flushed: HashMap::new(),
        }
    }
    fn constant(&mut self, bits: u32) -> NodeId {
        if let Some(&id) = self.constants.get(&bits) {
            return id;
        }
        let id = self.graph.constant(bits);
        self.constants.insert(bits, id);
        id
    }
    fn flush(&mut self, a: NodeId) -> NodeId {
        if let Some(&id) = self.flushed.get(&a) {
            return id;
        }
        let id = self.graph.flush(a);
        self.flushed.insert(a, id);
        self.flushed.insert(id, id);
        id
    }
    fn op(&mut self, op: Op, a: NodeId, b: Option<NodeId>, c: Option<NodeId>) -> NodeId {
        let a = self.flush(a);
        let b = b.map(|v| self.flush(v));
        let c = c.map(|v| self.flush(v));
        let id = self.graph.operation_simplified(op, a, b, c);
        self.flush(id)
    }
    fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Add, a, Some(b), None)
    }
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Sub, a, Some(b), None)
    }
    fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.op(Op::Mul, a, Some(b), None)
    }
    fn fma(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.op(Op::Fma, a, Some(b), Some(c))
    }
    fn clamp(&mut self, x: NodeId, low: NodeId, high: NodeId) -> NodeId {
        let below = self.graph.less(x, low);
        let lo = self.graph.select(below, low, x);
        let above = self.graph.less(high, lo);
        self.graph.select(above, high, lo)
    }
}

/// Append the scalar exp instruction sequence shared by the native exp kernels.
/// Each returned value includes the exponent construction and every rounding
/// point. The graph admits finite operands only, as the approved training trace
/// does. Inputs above 16 are admitted whenever all eager intermediate results
/// remain finite; the native clamp is retained, not replaced by a new bound.
/// This function does not substitute the correctly-rounded mathematical
/// exponential for the CPU's polynomial approximation.
pub fn append_exp(graph: &mut Graph, x: NodeId) -> Result<NodeId, Error> {
    if x >= graph.nodes.len() {
        return Err(Error::Graph("native exp input node"));
    }
    let mut n = Native::new(graph);
    let low = n.constant(0xc2af_999a); // -87.80000305175781
    let high = n.constant(0x42b1_999a); // 88.80000305175781
    let log2e = n.constant(0x3fb8_aa3b);
    let half = n.constant(0x3f00_0000);
    let one = n.constant(0x3f80_0000);
    let zero = n.constant(0);
    let min_n = n.constant(0xc2fe_0000); // -127
    let max_n = n.constant(0x42fe_0000); // 127
    let min_normal_n = n.constant(0xc2fc_0000); // -126
    let two = n.constant(0x4000_0000);
    let neg_ln2_hi = n.constant(0xbf31_8000);
    let neg_ln2_lo = n.constant(0x395e_8083);
    let coefficients = [
        0x3950_6967,
        0x3ab7_43ce,
        0x3c08_8908,
        0x3d2a_a9c1,
        0x3e2a_aaaa,
    ]
    .map(|bits| n.constant(bits));
    let x = n.flush(x);
    let x = n.clamp(x, low, high);
    let scaled = n.fma(x, log2e, half);
    let exponent = n.graph.native_unary(NativeUnary::FloorSmall, scaled);
    let exponent = n.clamp(exponent, min_n, max_n);
    // FMLS computes x - exponent*C in one operation. Encoding the negative
    // constant preserves that boundary, including multiplication zero signs.
    let reduced0 = n.fma(exponent, neg_ln2_hi, x);
    let reduced = n.fma(exponent, neg_ln2_lo, reduced0);
    let p0 = n.fma(reduced, coefficients[0], coefficients[1]);
    let p1 = n.fma(p0, reduced, coefficients[2]);
    let p2 = n.fma(p1, reduced, coefficients[3]);
    let p3 = n.fma(p2, reduced, coefficients[4]);
    let p4 = n.fma(p3, reduced, half);
    let square = n.mul(reduced, reduced);
    let poly = n.fma(p4, square, reduced);
    let poly = n.add(poly, one);
    // The native exponent-bit construction yields +0 at n=-127. Keep the
    // inactive branch normal so Pow2Half's domain is proved for every node.
    let below_normal = n.graph.less(exponent, min_normal_n);
    let safe_exponent = n.graph.select(below_normal, min_normal_n, exponent);
    let twice_exponent = n.mul(safe_exponent, two);
    let power = n.graph.pow2_half(twice_exponent, false);
    let scaled = n.mul(poly, power);
    Ok(n.graph.select(below_normal, zero, scaled))
}

/// Append the native logarithm for a positive normal finite input.
/// A constrained domain check stays in the returned output's ancestry. Zero,
/// negative, subnormal and nonfinite operands are outside this specialization.
/// The tiny transformer's loss uses positive softmax sums in [1, 8].
pub fn append_log_positive(graph: &mut Graph, x: NodeId, tail: LogTail) -> Result<NodeId, Error> {
    if x >= graph.nodes.len() {
        return Err(Error::Graph("native log input node"));
    }
    let mut n = Native::new(graph);
    let zero = n.constant(0);
    let one = n.constant(0x3f80_0000);
    let min_normal = n.constant(0x0080_0000);
    let threshold = n.constant(0x3f35_04f3);
    let negative_half = n.constant(0xbf00_0000);
    let ln2_lo = n.constant(0xb95e_8083);
    let ln2_hi = n.constant(0x3f31_8000);
    let coefficients = [
        0x3d90_21bb,
        0xbdeb_d1b8,
        0xbdfe_5d4f,
        0x3e11_e9bf,
        0x3e4c_ceac,
        0xbe7f_fffc,
        0x3def_251a,
        0xbe2a_ae50,
        0x3eaa_aaaa,
    ]
    .map(|bits| n.constant(bits));
    let invalid = n.graph.less(x, min_normal);
    let checked = n.graph.assert_equal(invalid, zero);
    let x = n.graph.select(checked, min_normal, x);
    let exponent = n.graph.native_unary(NativeUnary::ExponentAsFloat, x);
    let exponent = n.add(exponent, one);
    let mantissa = n.graph.native_unary(NativeUnary::MantissaHalf, x);
    let low = n.graph.less(mantissa, threshold);
    let extra_mantissa = n.graph.select(low, mantissa, zero);
    let exponent_adjustment = n.graph.select(low, one, zero);
    let reduced0 = n.sub(mantissa, one);
    let reduced = n.add(reduced0, extra_mantissa);
    let exponent = n.sub(exponent, exponent_adjustment);
    let square = n.mul(reduced, reduced);
    let cube = n.mul(square, reduced);
    let p0 = n.fma(reduced, coefficients[0], coefficients[1]);
    let p1 = n.fma(reduced, coefficients[2], coefficients[3]);
    let p2 = n.fma(reduced, coefficients[4], coefficients[5]);
    let q0 = n.fma(p0, reduced, coefficients[6]);
    let q1 = n.fma(p1, reduced, coefficients[7]);
    let q2 = n.fma(p2, reduced, coefficients[8]);
    let q3 = n.fma(q0, cube, q1);
    let q4 = n.fma(q3, cube, q2);
    let exponent_low = n.mul(exponent, ln2_lo);
    let q5 = n.fma(q4, cube, exponent_low);
    let reduced = n.fma(square, negative_half, reduced);
    let result_low = n.add(reduced, q5);
    Ok(match tail {
        LogTail::Separate => {
            let exponent_high = n.mul(exponent, ln2_hi);
            n.add(result_low, exponent_high)
        }
        LogTail::Fused => n.fma(exponent, ln2_hi, result_low),
    })
}
