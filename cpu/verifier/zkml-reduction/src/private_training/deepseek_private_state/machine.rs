//! Fixed raw-u32 relations. No private value appears in identity or Program.
use super::*;
use crate::{
    goldilocks::Goldilocks as B,
    private_training::{
        arithmetic::{Circuit, Wire},
        deepseek_trace_binding::{
            canonical,
            coordinator::machine::ApprovedMachine,
            planner::{Part, Plan},
            sha,
        },
        tiny_transformer_layout::Shape,
    },
};
use ark_ff::{Field, One, Zero};
use serde_json::{Value, json};

fn raw(c: &mut Circuit, value: u32) -> (Wire, [Wire; 32]) {
    let w = c.alloc(B::from(value));
    let bits = std::array::from_fn(|i| {
        let b = c.alloc(B::from((value >> i) & 1));
        c.assert_product(
            vec![(b, B::one())],
            vec![(b, B::one()), (0, -B::one())],
            vec![],
        );
        b
    });
    let mut t = vec![(w, -B::one())];
    t.extend(
        bits.iter()
            .enumerate()
            .map(|(i, &b)| (b, B::from(1u64 << i))),
    );
    c.assert_zero(t);
    (w, bits)
}
fn equals(c: &mut Circuit, a: Wire, b: Wire) {
    c.assert_zero(vec![(a, B::one()), (b, -B::one())]);
}
fn fixed(c: &mut Circuit, a: Wire, value: u32) {
    c.assert_zero(vec![(a, B::one()), (0, -B::from(value))]);
}
fn finite(c: &mut Circuit, bits: &[Wire; 32], value: u32) {
    let exp = c.linear(
        (23..31)
            .map(|i| (bits[i], B::from(1u32 << (i - 23))))
            .collect(),
    );
    // An inverse witness proves exponent !=255; even invalid host inputs produce
    // the same Program and a failing witness, never a witness-dependent topology.
    let d = B::from((value >> 23) & 255) - B::from(255u32);
    let inv = c.alloc(d.inverse().unwrap_or_else(B::zero));
    c.assert_product(
        vec![(exp, B::one()), (0, -B::from(255u32))],
        vec![(inv, B::one())],
        vec![(0, B::one())],
    );
}
fn learning_rate(c: &mut Circuit, value: u32) -> Wire {
    let (w, bits) = raw(c, value);
    fixed(c, bits[31], 0);
    // Require a nonzero exponent. Both zero and subnormals can be zero at
    // the optimizer's FTZ boundary. As in finite(), invalid inputs retain the
    // same constraint topology, but cannot supply an inverse.
    let exp = B::from((value >> 23) & 255);
    let inv = c.alloc(exp.inverse().unwrap_or_else(B::zero));
    c.assert_product(
        (23..31)
            .map(|i| (bits[i], B::from(1u32 << (i - 23))))
            .collect(),
        vec![(inv, B::one())],
        vec![(0, B::one())],
    );
    // Unsigned order on positive FP32 encodings gives the upper bound.
    // The u32 difference also excludes infinities and NaNs.
    let bound = 1f32.to_bits();
    let (delta, _) = raw(c, bound.wrapping_sub(value));
    c.assert_zero(vec![(w, B::one()), (delta, B::one()), (0, -B::from(bound))]);
    w
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageKind {
    Raw32,
    Finite32,
    Bf16Expanded,
    Byte,
    Boolean,
    PositiveZero,
}
#[derive(Clone)]
pub enum StateMachine {
    /// Inputs recipe64,RNG2,counters3,LR1; outputs are the same authenticated
    /// inputs plus a private scratch ONE. Enforces initialization, not W0 sampling.
    Initialization,
    CounterIncrement,
    LearningRateCopy,
    Storage(Vec<StorageKind>),
}
impl StateMachine {
    pub const CHUNK: usize = 256;
    pub fn storage(types: Vec<StorageKind>) -> Result<Self, String> {
        if types.is_empty() || types.len() > 1 << 20 {
            return Err("private storage shape".into());
        }
        Ok(Self::Storage(types))
    }
    pub fn computational_producer(&self) -> bool {
        !matches!(self, Self::Storage(_))
    }
    fn input_count(&self) -> usize {
        match self {
            Self::Initialization => 70,
            Self::CounterIncrement => 3,
            Self::LearningRateCopy => 1,
            Self::Storage(t) => t.len(),
        }
    }
    fn part_count(&self) -> usize {
        match self {
            Self::Storage(t) => t.len().div_ceil(Self::CHUNK),
            _ => 1,
        }
    }
    fn output_count(&self, part: usize) -> usize {
        match self {
            Self::CounterIncrement => 3,
            Self::LearningRateCopy => 1,
            _ => {
                let _ = part;
                1
            }
        }
    }
    fn sources(&self, part: usize) -> Vec<usize> {
        match self {
            Self::Storage(t) => {
                let start = part * Self::CHUNK;
                (start..(start + Self::CHUNK).min(t.len())).collect()
            }
            _ => (0..self.input_count()).collect(),
        }
    }
    fn outputs(&self) -> Vec<usize> {
        match self {
            Self::CounterIncrement => (3..6).collect(),
            Self::LearningRateCopy => vec![1],
            _ => (0..self.input_count()).collect(),
        }
    }
}
impl ApprovedMachine for StateMachine {
    fn identity(&self) -> Result<Value, String> {
        let kind = match self {
            Self::Initialization => {
                json!({"kind":"private-recipe-initialization","recipe_words":64,"seed_offset":0,"lr_offset":1})
            }
            Self::CounterIncrement => json!({"kind":"private-three-counter-increment"}),
            Self::LearningRateCopy => {
                json!({"kind":"private-finite-rate-copy","domain":"positive-normal-f32-through-one"})
            }
            Self::Storage(t) => {
                json!({"kind":"typed-storage-only","not_computational_producer":true,"types":t.iter().map(|k|match k{StorageKind::Raw32=>"u32",StorageKind::Finite32=>"finite-f32",StorageKind::Bf16Expanded=>"bf16-expanded",StorageKind::Byte=>"u8",StorageKind::Boolean=>"bool",StorageKind::PositiveZero=>"positive-zero"}).collect::<Vec<_>>()})
            }
        };
        Ok(
            json!({"schema":"tiny792-approved-private-state-machine-v1","policy":sha(POLICY),"rule":kind}),
        )
    }
    fn plan(&self) -> Result<Plan, String> {
        let input = self.public_control_inputs()?;
        let cells = self.evaluate(&input)?;
        let mut at = input.len();
        let mut parts = Vec::new();
        for i in 0..self.part_count() {
            let sources = self.sources(i);
            let end = at + self.output_count(i);
            let (c, _) = self.compile_packet(i, &cells)?;
            parts.push(Part {
                first: at,
                end,
                ports: sources.iter().copied().chain(at..end).collect(),
                sources,
                estimated: Shape::of(&c.program),
            });
            at = end;
        }
        let p = Plan {
            graph_sha256: sha(&canonical(&self.identity()?)?),
            policy_sha256: sha(POLICY),
            inputs: input.len(),
            nodes: at,
            outputs: self.outputs(),
            parts,
        };
        p.coverage()?;
        Ok(p)
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        let mut input = vec![0; self.input_count()];
        if matches!(self, Self::Initialization) {
            input[2..64].copy_from_slice(&fixed_recipe_tail());
            input[LR_OFFSET] = CONTROL_LR_BITS;
            input[69] = CONTROL_LR_BITS;
        } else if matches!(self, Self::LearningRateCopy) {
            input[0] = CONTROL_LR_BITS;
        }
        Ok(input)
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        if input.len() != self.input_count() {
            return Err("private state input shape".into());
        }
        let mut cells = input.to_vec();
        match self {
            Self::CounterIncrement => cells.extend(input.iter().map(|x| x.wrapping_add(1))),
            Self::LearningRateCopy => cells.push(input[0]),
            _ => cells.extend(std::iter::repeat_n(1, self.part_count())),
        };
        Ok(cells)
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if part >= self.part_count()
            || cells.len()
                != self.input_count()
                    + (0..self.part_count())
                        .map(|i| self.output_count(i))
                        .sum::<usize>()
        {
            return Err("private state packet shape".into());
        }
        let mut c = Circuit::new();
        let mut ports = Vec::new();
        match self {
            Self::Initialization => {
                for (i, &v) in cells[..70].iter().enumerate() {
                    let w = if i == 1 || i == 69 {
                        learning_rate(&mut c, v)
                    } else {
                        raw(&mut c, v).0
                    };
                    ports.push(w);
                }
                for (i, v) in fixed_recipe_tail().iter().enumerate() {
                    fixed(&mut c, ports[2 + i], *v);
                }
                fixed(&mut c, ports[64], 0);
                equals(&mut c, ports[65], ports[0]);
                for i in 66..69 {
                    fixed(&mut c, ports[i], 0);
                }
                equals(&mut c, ports[69], ports[1]);
                ports.push(0);
            }
            Self::CounterIncrement => {
                let mut before = Vec::new();
                for &v in &cells[..3] {
                    let (w, bits) = raw(&mut c, v);
                    fixed(&mut c, bits[31], 0);
                    before.push(w);
                    ports.push(w);
                }
                for i in 0..3 {
                    let (w, bits) = raw(&mut c, cells[3 + i]);
                    fixed(&mut c, bits[31], 0);
                    c.assert_zero(vec![(w, B::one()), (before[i], -B::one()), (0, -B::one())]);
                    ports.push(w);
                }
            }
            Self::LearningRateCopy => {
                let a = learning_rate(&mut c, cells[0]);
                let b = learning_rate(&mut c, cells[1]);
                equals(&mut c, a, b);
                ports.extend([a, b]);
            }
            Self::Storage(types) => {
                let start = part * Self::CHUNK;
                let end = (start + Self::CHUNK).min(types.len());
                for i in start..end {
                    let (w, bits) = raw(&mut c, cells[i]);
                    match types[i] {
                        StorageKind::Raw32 => {}
                        StorageKind::Finite32 => finite(&mut c, &bits, cells[i]),
                        StorageKind::PositiveZero => fixed(&mut c, w, 0),
                        StorageKind::Bf16Expanded => {
                            for b in &bits[..16] {
                                fixed(&mut c, *b, 0);
                            }
                        }
                        StorageKind::Byte => {
                            for b in &bits[8..] {
                                fixed(&mut c, *b, 0);
                            }
                        }
                        StorageKind::Boolean => {
                            for b in &bits[1..] {
                                fixed(&mut c, *b, 0);
                            }
                        }
                    };
                    ports.push(w);
                }
                ports.push(0);
            }
        }
        Ok((c, ports))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(m: &StateMachine, input: &[u32]) -> bool {
        let cells = m.evaluate(input).unwrap();
        (0..m.part_count()).all(|i| m.compile_packet(i, &cells).unwrap().0.check().is_ok())
    }
    #[test]
    fn private_init_seed_and_rate_are_not_public_constants() {
        let m = StateMachine::Initialization;
        let a = m.public_control_inputs().unwrap();
        let mut b = a.clone();
        b[0] = 0xdeadbeef;
        b[65] = b[0];
        b[1] = 0.001f32.to_bits();
        b[69] = b[1];
        assert!(check(&m, &a));
        assert!(check(&m, &b));
        let ca = m.compile_packet(0, &m.evaluate(&a).unwrap()).unwrap().0;
        let cb = m.compile_packet(0, &m.evaluate(&b).unwrap()).unwrap().0;
        assert_eq!(ca.program, cb.program);
        for i in [64, 65, 66, 67, 68, 69] {
            let mut bad = b.clone();
            bad[i] ^= 1;
            assert!(!check(&m, &bad));
        }
        let mut bad = b.clone();
        bad[2] ^= 1;
        assert!(!check(&m, &bad));
    }
    #[test]
    fn private_counters_are_constrained_not_hashed_as_expected() {
        let m = StateMachine::CounterIncrement;
        assert!(check(&m, &[0, 1, 2]));
        assert!(check(&m, &[0x7ffffffe; 3]));
        assert!(!check(&m, &[0x7fffffff; 3]));
        let mut cells = m.evaluate(&[1; 3]).unwrap();
        cells[4] ^= 1;
        assert!(m.compile_packet(0, &cells).unwrap().0.check().is_err());
    }
    #[test]
    fn finite_lr_domain_and_copy() {
        let m = StateMachine::LearningRateCopy;
        let init = StateMachine::Initialization;
        let mut input = init.public_control_inputs().unwrap();
        let minimum = f32::MIN_POSITIVE.to_bits();
        for v in [minimum, minimum + 1, 0.0006f32.to_bits(), 1f32.to_bits()] {
            assert!(check(&m, &[v]));
            input[LR_OFFSET] = v;
            input[69] = v;
            assert!(check(&init, &input));
        }
        for v in [
            0,
            1,
            minimum - 1,
            1f32.to_bits() + 1,
            0x80000000,
            0x7f800000,
            0x7fc00001,
            1.0001f32.to_bits(),
            (-1f32).to_bits(),
        ] {
            assert!(!check(&m, &[v]), "copy admitted {v:#010x}");
            input[LR_OFFSET] = v;
            input[69] = v;
            assert!(!check(&init, &input), "initialization admitted {v:#010x}");
        }
        // Both values are admissible individually. The copy still requires equality.
        let mut cells = m.evaluate(&[minimum]).unwrap();
        cells[1] = minimum + 1;
        assert!(m.compile_packet(0, &cells).unwrap().0.check().is_err());
    }
    #[test]
    fn storage_ranges_do_not_assert_computational_production() {
        let m = StateMachine::storage(vec![
            StorageKind::Finite32,
            StorageKind::Bf16Expanded,
            StorageKind::Byte,
            StorageKind::Boolean,
            StorageKind::PositiveZero,
        ])
        .unwrap();
        assert!(!m.computational_producer());
        let input = [0x80000001, 0x7fc10000, 255, 1, 0];
        assert!(check(&m, &input));
        for (i, v) in [(0, 0x7f800000), (1, 1), (2, 256), (3, 2), (4, 0x80000000)] {
            let mut bad = input;
            bad[i] = v;
            assert!(!check(&m, &bad));
        }
        let raw = StateMachine::storage(vec![StorageKind::Raw32; 257]).unwrap();
        let p = raw.plan().unwrap();
        assert_eq!(p.parts.len(), 2);
        assert!(check(&raw, &vec![u32::MAX; 257]));
    }
    #[test]
    fn all_plans_and_programs_are_witness_independent() {
        for m in [
            StateMachine::Initialization,
            StateMachine::CounterIncrement,
            StateMachine::LearningRateCopy,
            StateMachine::storage(vec![StorageKind::Finite32; 2]).unwrap(),
        ] {
            let input = m.public_control_inputs().unwrap();
            let mut other = input.clone();
            if matches!(m, StateMachine::Initialization) {
                other[0] = u32::MAX;
                other[65] = u32::MAX;
            } else {
                other[0] = 1;
            }
            let p = m.plan().unwrap();
            for i in 0..p.parts.len() {
                let (a, pa) = m.compile_packet(i, &m.evaluate(&input).unwrap()).unwrap();
                let (b, pb) = m.compile_packet(i, &m.evaluate(&other).unwrap()).unwrap();
                assert_eq!(a.program, b.program);
                assert_eq!(pa, pb);
                assert!(p.parts[i].estimated.bounds(Shape::of(&b.program)));
            }
        }
    }
}
