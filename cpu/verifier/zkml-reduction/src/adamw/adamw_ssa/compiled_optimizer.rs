//! Frozen compiled-CPU coordinate AdamW with exact FP32 RNE and explicit FTZ.
//!
//! This reuses the native SSA arithmetic, including genuine one-round FMA.
//! Every floating operand/result is flushed only when its exponent is zero;
//! the sign of zero survives. Original masters remain separate raw32 words,
//! including all finite tiny/subnormal values. No F40 or execution proxy replaces
//! them. The clipping branch preserves the original gradient word when norm<1.
//!
//! One global norm is proved outside this compiler and joined through retained
//! commitments. This module supplies approved coordinate equations and private
//! witnesses; it is not a proof system, whole-layer verifier or norm certificate.
use super::{B, Builder, Circuit, CircuitError, Decoded, Op, Program, UInt, Wire, WordWires};
use ark_ff::{One, PrimeField};
use std::collections::HashMap;

pub const TOTAL_COORDINATES: usize = 512;
pub const MAX_BATCH: usize = 16;
pub const PACKED_VECTORS: usize = 9;
pub const PACKED_SCALARS: usize = 3;
pub const PACKED_ROLE: &str = "compiled-cpu-optimizer-packed-batch";
pub const PACKED_ORDER: [&str; 12] = [
    "w", "g", "m0", "v0", "q", "m1", "v1", "u", "w1", "norm", "count0", "count1",
];
const ONE: u32 = 0x3f80_0000;
const BETA1: u32 = 0x3f66_6666;
const BETA2: u32 = 0x3f73_3333;
const MOMENT1: u32 = 0x3dcc_cccd;
const MOMENT2: u32 = 0x3d4c_cccd;
const EPSILON: u32 = 0x322b_cc77;
const NEGATIVE_LR: u32 = 0xba1d_4952;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSpec {
    pub first_coordinate: usize,
    pub count: usize,
}
impl BatchSpec {
    pub fn validate(&self) -> Result<(), CircuitError> {
        if !(1..=MAX_BATCH).contains(&self.count)
            || self
                .first_coordinate
                .checked_add(self.count)
                .is_none_or(|end| end > TOTAL_COORDINATES)
        {
            return Err(CircuitError::Shape);
        }
        Ok(())
    }
    pub fn packed_len(&self) -> usize {
        PACKED_VECTORS * self.count + PACKED_SCALARS
    }
}
#[derive(Clone, Debug)]
pub struct BatchInput {
    pub weights: Vec<u32>,
    pub gradients: Vec<u32>,
    pub m0: Vec<u32>,
    pub v0: Vec<u32>,
    pub norm: u32,
    pub count0: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchOutput {
    pub clipped: Vec<u32>,
    pub m1: Vec<u32>,
    pub v1: Vec<u32>,
    pub update: Vec<u32>,
    pub weights1: Vec<u32>,
    pub count1: u32,
}
pub struct BatchCircuit {
    pub specification: BatchSpec,
    pub circuit: Circuit,
    pub packed_wires: Vec<Wire>,
    pub output: BatchOutput,
}
impl BatchCircuit {
    pub fn argument_groups(&self) -> Vec<(String, Vec<Wire>)> {
        vec![(PACKED_ROLE.to_owned(), self.packed_wires.clone())]
    }
    pub fn packed_values(&self) -> Vec<u32> {
        self.packed_wires
            .iter()
            .map(|&wire| self.circuit.witness[wire].into_bigint().0[0] as u32)
            .collect()
    }
}

pub fn flush_bits(raw: u32) -> u32 {
    if raw & 0x7f80_0000 == 0 {
        raw & 0x8000_0000
    } else {
        raw
    }
}
fn arity(op: Op, b: Option<u32>, c: Option<u32>) -> Result<(), CircuitError> {
    let valid = match op {
        // Host callbacks/optimizer retain gradual RNE then explicit output
        // flush. Native-before-round operation tags are deliberately refused.
        Op::NativeMul | Op::NativeDiv | Op::NativeFma => false,
        Op::Sqrt => b.is_none() && c.is_none(),
        Op::Fma => b.is_some() && c.is_some(),
        _ => b.is_some() && c.is_none(),
    };
    if valid {
        Ok(())
    } else {
        Err(CircuitError::Shape)
    }
}
/// Integer-only execution helper, never a replacement for operation constraints.
pub fn execute_operation(
    op: Op,
    a: u32,
    b: Option<u32>,
    c: Option<u32>,
) -> Result<u32, CircuitError> {
    arity(op, b, c)?;
    let a = flush_bits(a);
    let b = b.map(flush_bits);
    let c = c.map(flush_bits);
    let result = match op {
        Op::Add => super::reference::f32_add(a, b.unwrap()),
        Op::Sub => super::reference::f32_sub(a, b.unwrap()),
        Op::Mul => super::reference::f32_mul(a, b.unwrap()),
        Op::Div => super::reference::f32_div(a, b.unwrap()),
        Op::Sqrt => super::reference::f32_sqrt(a),
        Op::Fma => super::reference::f32_fma(a, b.unwrap(), c.unwrap()),
        Op::NativeMul | Op::NativeDiv | Op::NativeFma => return Err(CircuitError::Shape),
    }
    .map_err(|_| CircuitError::Arithmetic("compiled CPU FP32/FTZ operation"))?;
    Ok(flush_bits(result))
}
/// These public scalar constants are derived by the verifier-owned exact IEEE
/// routines, not supplied as unproved private optimizer coefficients.
pub fn bias_reciprocals() -> Result<[u32; 2], CircuitError> {
    let den1 = execute_operation(Op::Sub, ONE, Some(BETA1), None)?;
    let den2 = execute_operation(Op::Sub, ONE, Some(BETA2), None)?;
    Ok([
        execute_operation(Op::Div, ONE, Some(den1), None)?,
        execute_operation(Op::Div, ONE, Some(den2), None)?,
    ])
}

struct Compiler {
    b: Builder,
    cleaned: HashMap<Wire, WordWires>,
}
impl Compiler {
    fn new() -> Self {
        Self {
            b: Builder::new(),
            cleaned: HashMap::new(),
        }
    }
    fn flush(&mut self, word: &WordWires) -> WordWires {
        if let Some(out) = self.cleaned.get(&word.raw) {
            return out.clone();
        }
        let exponent = self.b.linear(
            (23..31)
                .map(|i| (word.bits[i], B::from(1u64 << (i - 23))))
                .collect(),
        );
        let subnormal = self.b.is_zero(exponent);
        let normal = self.b.not(subnormal);
        let hint = flush_bits(self.b.value(word.raw) as u32);
        let out = self.b.word(hint);
        for i in 0..31 {
            let expected = self.b.mul(word.bits[i], normal);
            self.b.equal(out.bits[i], expected);
        }
        self.b.equal(out.bits[31], word.bits[31]);
        // Preserve the existing decoded-value cache through this proven exact
        // bit transformation. The decoded magnitude becomes zero iff exp0;
        // otherwise it is the identical already-constrained integer magnitude.
        if let Some(decoded) = self.b.decoded.get(&word.raw).cloned() {
            let zero = self.b.pad(&UInt { limbs: vec![] }, decoded.mag.limbs.len());
            let mag = self.b.uint_select(normal, &decoded.mag, &zero);
            self.b.decoded.insert(
                out.raw,
                Decoded {
                    sign: out.bits[31],
                    mag,
                },
            );
        }
        self.cleaned.insert(word.raw, out.clone());
        self.cleaned.insert(out.raw, out.clone());
        out
    }
    fn op(
        &mut self,
        op: Op,
        a: &WordWires,
        b: Option<&WordWires>,
        c: Option<&WordWires>,
    ) -> Result<WordWires, CircuitError> {
        let a = self.flush(a);
        let b = b.map(|word| self.flush(word));
        let c = c.map(|word| self.flush(word));
        let out = self.b.op(op, &a, b.as_ref(), c.as_ref())?;
        Ok(self.flush(&out))
    }
    fn select(&mut self, flag: Wire, a: &WordWires, b: &WordWires) -> WordWires {
        let hint = if self.b.value(flag) == 1 {
            self.b.value(a.raw)
        } else {
            self.b.value(b.raw)
        };
        let out = self.b.word(hint as u32);
        for i in 0..32 {
            let expected = self.b.select(flag, a.bits[i], b.bits[i]);
            self.b.equal(out.bits[i], expected);
        }
        out
    }
    fn bound(&mut self, word: &WordWires, bound: u32) {
        let magnitude = self.b.linear(
            (0..31)
                .map(|i| (word.bits[i], B::from(1u64 << i)))
                .collect(),
        );
        let raw = self.b.value(word.raw) as u32 & 0x7fff_ffff;
        let slack = self.b.range(bound.wrapping_sub(raw) as u64, 31);
        let sum = self
            .b
            .linear(vec![(magnitude, B::one()), (slack, B::one())]);
        let expected = self.b.constant(bound as u64);
        self.b.equal(sum, expected);
    }
    fn gradient(&mut self, word: &WordWires) {
        self.bound(word, 0x4100_0000);
        for &bit in &word.bits[..16] {
            self.b.assert_zero(bit);
        }
        let magnitude = self.b.linear(
            (0..31)
                .map(|i| (word.bits[i], B::from(1u64 << i)))
                .collect(),
        );
        let zero = self.b.is_zero(magnitude);
        let negative_zero = self.b.mul(zero, word.bits[31]);
        self.b.assert_zero(negative_zero);
    }
    fn norm_less_one(&mut self, norm: &WordWires) -> Wire {
        // Norm has independently constrained nonnegative finite encoding.
        // All unsigned terms are below2^33, far below the field modulus.
        let raw = self.b.value(norm.raw) as u32;
        let difference = self.b.range(raw.wrapping_sub(ONE) as u64, 32);
        let borrow = self.b.boolean(raw < ONE);
        let equation = self.b.linear(vec![
            (norm.raw, B::one()),
            (0, -B::from(ONE as u64)),
            (difference, -B::one()),
            (borrow, B::from(1u64 << 32)),
        ]);
        self.b.assert_zero(equation);
        borrow
    }
}

pub fn operation_circuit(
    op: Op,
    a: u32,
    b: Option<u32>,
    c: Option<u32>,
    claim: u32,
) -> Result<Circuit, CircuitError> {
    arity(op, b, c)?;
    let mut compiler = Compiler::new();
    let a = compiler.b.word(a);
    let b = b.map(|raw| compiler.b.word(raw));
    let c = c.map(|raw| compiler.b.word(raw));
    compiler.b.c.inputs = std::iter::once(a.clone())
        .chain(b.iter().cloned())
        .chain(c.iter().cloned())
        .collect();
    let actual = compiler.op(op, &a, b.as_ref(), c.as_ref())?;
    let claimed = compiler.b.word(claim);
    compiler.b.equal(actual.raw, claimed.raw);
    compiler.b.c.outputs.push(claimed);
    compiler.b.c.check()?;
    Ok(compiler.b.c)
}
fn shape(spec: BatchSpec, input: &BatchInput) -> Result<(), CircuitError> {
    spec.validate()?;
    if [
        input.weights.len(),
        input.gradients.len(),
        input.m0.len(),
        input.v0.len(),
    ]
    .iter()
    .any(|&n| n != spec.count)
    {
        return Err(CircuitError::Shape);
    }
    Ok(())
}
pub fn execute_batch(spec: BatchSpec, input: &BatchInput) -> Result<BatchOutput, CircuitError> {
    shape(spec, input)?;
    let [inv1, inv2] = bias_reciprocals()?;
    let mut output = BatchOutput {
        clipped: vec![],
        m1: vec![],
        v1: vec![],
        update: vec![],
        weights1: vec![],
        count1: 1,
    };
    for i in 0..spec.count {
        let q = if input.norm < ONE {
            input.gradients[i]
        } else {
            execute_operation(Op::Div, input.gradients[i], Some(input.norm), None)?
        };
        let m = execute_operation(Op::Fma, MOMENT1, Some(q), Some(input.m0[i]))?;
        let square = execute_operation(Op::Mul, q, Some(q), None)?;
        let v = execute_operation(Op::Fma, MOMENT2, Some(square), Some(input.v0[i]))?;
        let mh = execute_operation(Op::Mul, m, Some(inv1), None)?;
        let vh = execute_operation(Op::Mul, v, Some(inv2), None)?;
        let sqrt = execute_operation(Op::Sqrt, vh, None, None)?;
        let denominator = execute_operation(Op::Add, sqrt, Some(EPSILON), None)?;
        let ratio = execute_operation(Op::Div, mh, Some(denominator), None)?;
        let direction = execute_operation(Op::Fma, MOMENT1, Some(input.weights[i]), Some(ratio))?;
        let update = execute_operation(Op::Mul, NEGATIVE_LR, Some(direction), None)?;
        let next = execute_operation(
            Op::Fma,
            NEGATIVE_LR,
            Some(direction),
            Some(input.weights[i]),
        )?;
        output.clipped.push(q);
        output.m1.push(m);
        output.v1.push(v);
        output.update.push(update);
        output.weights1.push(next);
    }
    Ok(output)
}
pub fn compile_batch(spec: BatchSpec, input: &BatchInput) -> Result<BatchCircuit, CircuitError> {
    let output = execute_batch(spec, input)?;
    compile_batch_claim(spec, input, &output)
}
pub fn compile_batch_claim(
    spec: BatchSpec,
    input: &BatchInput,
    claim: &BatchOutput,
) -> Result<BatchCircuit, CircuitError> {
    shape(spec, input)?;
    if [
        &claim.clipped,
        &claim.m1,
        &claim.v1,
        &claim.update,
        &claim.weights1,
    ]
    .iter()
    .any(|words| words.len() != spec.count)
    {
        return Err(CircuitError::Shape);
    }
    let mut compiler = Compiler::new();
    // Public tags bind even an elementwise-identical circuit to its approved
    // logical slice. They are not private inputs or floating computations.
    for value in [spec.first_coordinate, spec.count] {
        let tag = compiler.b.word(value as u32);
        let expected = compiler.b.constant(value as u64);
        compiler.b.equal(tag.raw, expected);
    }
    let w = input
        .weights
        .iter()
        .map(|&raw| compiler.b.word(raw))
        .collect::<Vec<_>>();
    let g = input
        .gradients
        .iter()
        .map(|&raw| compiler.b.word(raw))
        .collect::<Vec<_>>();
    let m0 = input
        .m0
        .iter()
        .map(|&raw| compiler.b.word(raw))
        .collect::<Vec<_>>();
    let v0 = input
        .v0
        .iter()
        .map(|&raw| compiler.b.word(raw))
        .collect::<Vec<_>>();
    let norm = compiler.b.word(input.norm);
    let count0 = compiler.b.word(input.count0);
    compiler.b.c.inputs = w
        .iter()
        .chain(&g)
        .chain(&m0)
        .chain(&v0)
        .cloned()
        .chain([norm.clone(), count0.clone()])
        .collect();
    for word in &w {
        compiler.bound(word, 0x3f00_0000);
    }
    for word in &g {
        compiler.gradient(word);
    }
    for word in m0.iter().chain(&v0) {
        compiler.b.assert_zero(word.raw);
    }
    compiler.b.assert_zero(count0.raw);
    compiler.bound(&norm, 0x4380_0000);
    compiler.b.assert_zero(norm.bits[31]);
    compiler.b.c.check()?;
    let low = compiler.norm_less_one(&norm);
    let one = compiler.b.const_word(ONE);
    let first = compiler.b.const_word(MOMENT1);
    let second = compiler.b.const_word(MOMENT2);
    let epsilon = compiler.b.const_word(EPSILON);
    let negative_lr = compiler.b.const_word(NEGATIVE_LR);
    let [inv1, inv2] = bias_reciprocals()?;
    let inv1 = compiler.b.const_word(inv1);
    let inv2 = compiler.b.const_word(inv2);
    let denominator = compiler.select(low, &one, &norm);
    let mut clipped = Vec::new();
    let mut moments1 = Vec::new();
    let mut moments2 = Vec::new();
    let mut updates = Vec::new();
    let mut next = Vec::new();
    for i in 0..spec.count {
        let divided = compiler.op(Op::Div, &g[i], Some(&denominator), None)?;
        let q = compiler.select(low, &g[i], &divided);
        let m = compiler.op(Op::Fma, &first, Some(&q), Some(&m0[i]))?;
        let square = compiler.op(Op::Mul, &q, Some(&q), None)?;
        let v = compiler.op(Op::Fma, &second, Some(&square), Some(&v0[i]))?;
        let mh = compiler.op(Op::Mul, &m, Some(&inv1), None)?;
        let vh = compiler.op(Op::Mul, &v, Some(&inv2), None)?;
        let sqrt = compiler.op(Op::Sqrt, &vh, None, None)?;
        let denom = compiler.op(Op::Add, &sqrt, Some(&epsilon), None)?;
        let ratio = compiler.op(Op::Div, &mh, Some(&denom), None)?;
        let direction = compiler.op(Op::Fma, &first, Some(&w[i]), Some(&ratio))?;
        let u = compiler.op(Op::Mul, &negative_lr, Some(&direction), None)?;
        let w1 = compiler.op(Op::Fma, &negative_lr, Some(&direction), Some(&w[i]))?;
        let mut outputs = Vec::new();
        for (actual, raw) in [
            (&q, claim.clipped[i]),
            (&m, claim.m1[i]),
            (&v, claim.v1[i]),
            (&u, claim.update[i]),
            (&w1, claim.weights1[i]),
        ] {
            let word = compiler.b.word(raw);
            compiler.b.equal(actual.raw, word.raw);
            outputs.push(word);
        }
        clipped.push(outputs[0].clone());
        moments1.push(outputs[1].clone());
        moments2.push(outputs[2].clone());
        updates.push(outputs[3].clone());
        next.push(outputs[4].clone());
    }
    let count1 = compiler.b.word(claim.count1);
    let expected_count = compiler
        .b
        .linear(vec![(count0.raw, B::one()), (0, B::one())]);
    compiler.b.equal(count1.raw, expected_count);
    let mut packed_wires = Vec::with_capacity(spec.packed_len());
    for words in [
        &w, &g, &m0, &v0, &clipped, &moments1, &moments2, &updates, &next,
    ] {
        packed_wires.extend(words.iter().map(|word| word.raw));
    }
    packed_wires.extend([norm.raw, count0.raw, count1.raw]);
    compiler.b.c.outputs = clipped
        .into_iter()
        .chain(moments1)
        .chain(moments2)
        .chain(updates)
        .chain(next)
        .chain([count1])
        .collect();
    compiler.b.c.check()?;
    Ok(BatchCircuit {
        specification: spec,
        circuit: compiler.b.c,
        packed_wires,
        output: claim.clone(),
    })
}
pub fn approved(spec: BatchSpec) -> Result<(Program, Vec<(String, Vec<Wire>)>), CircuitError> {
    spec.validate()?;
    let input = BatchInput {
        weights: vec![0; spec.count],
        gradients: vec![0; spec.count],
        m0: vec![0; spec.count],
        v0: vec![0; spec.count],
        norm: ONE,
        count0: 0,
    };
    let c = compile_batch(spec, &input)?;
    let groups = c.argument_groups();
    Ok((c.circuit.program, groups))
}

#[cfg(test)]
mod native_ftz_isolation_tests {
    use super::*;
    #[test]
    fn native_ftz_tags_are_rejected_by_gradual_host_optimizer_executor() {
        for op in [Op::NativeMul, Op::NativeDiv, Op::NativeFma] {
            for (b, c) in [(None, None), (Some(ONE), None), (Some(ONE), Some(0))] {
                assert!(matches!(
                    execute_operation(op, ONE, b, c),
                    Err(CircuitError::Shape)
                ));
            }
        }
        // The guarded callback relation still rounds tiny exact results into
        // the minimum normal word before its declared output flush.
        assert_eq!(
            execute_operation(Op::Mul, 0x3f7fffff, Some(0x00800000), None).unwrap(),
            0x00800000
        );
        assert_eq!(
            execute_operation(Op::Div, 0x00ffffff, Some(0x40000000), None).unwrap(),
            0x00800000
        );
        assert_eq!(
            execute_operation(Op::Fma, 0x3f7fffff, Some(0x00800000), Some(0)).unwrap(),
            0x00800000
        );
    }
}
