//! Fixed-profile raw integer state rules. No RNG word is interpreted as FP32.
//! JAX0.11.1 partitionable Threefry2x32 split((2,)): hi=[0,0],lo=[0,1].
use super::arithmetic::{Circuit, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::{One, Zero};
pub mod machine;
pub const POLICY:&[u8]=b"deepseek-state-rules-v1;raw-u32;threefry2x32;20rounds;partitionable-split2;counter-hi0-lo0and1;stack-last-axis;loss-key-first-next-key-second;three-public-i32-counters-increment-all;fresh-two-step-only\0";
const ROTATIONS: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];
const PARITY: u32 = 0x1bd11bda;

pub fn threefry(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
    let ks = [key[0], key[1], key[0] ^ key[1] ^ PARITY];
    let mut x = [
        counter[0].wrapping_add(ks[0]),
        counter[1].wrapping_add(ks[1]),
    ];
    for round in 0..20 {
        x[0] = x[0].wrapping_add(x[1]);
        x[1] = x[1].rotate_left(ROTATIONS[round % 8]) ^ x[0];
        if (round + 1) % 4 == 0 {
            let s = (round + 1) / 4;
            x[0] = x[0].wrapping_add(ks[s % 3]);
            x[1] = x[1].wrapping_add(ks[(s + 1) % 3]).wrapping_add(s as u32);
        }
    }
    x
}
pub fn split(key: [u32; 2]) -> [[u32; 2]; 2] {
    [threefry(key, [0, 0]), threefry(key, [0, 1])]
}
#[derive(Clone)]
struct Word {
    value: u32,
    raw: Wire,
    bits: [Wire; 32],
}
fn boolean(c: &mut Circuit, b: Wire) {
    c.assert_product(
        vec![(b, B::one())],
        vec![(b, B::one()), (0, -B::one())],
        vec![],
    );
}
fn raw(c: &mut Circuit, value: u32) -> Word {
    let raw = c.alloc(B::from(value));
    let bits = std::array::from_fn(|i| {
        let b = c.alloc(B::from((value >> i) & 1));
        boolean(c, b);
        b
    });
    let mut terms = vec![(raw, -B::one())];
    terms.extend(
        bits.iter()
            .enumerate()
            .map(|(i, &b)| (b, B::from(1u64 << i))),
    );
    c.assert_zero(terms);
    Word { value, raw, bits }
}
fn constant(c: &mut Circuit, value: u32) -> Word {
    let bits = std::array::from_fn(|i| if (value >> i) & 1 == 1 { 0 } else { 1 });
    let raw = c.linear(vec![(0, B::from(value))]);
    Word { value, raw, bits }
}
fn from_bits(c: &mut Circuit, value: u32, bits: [Wire; 32]) -> Word {
    let raw = c.linear(
        bits.iter()
            .enumerate()
            .map(|(i, &b)| (b, B::from(1u64 << i)))
            .collect(),
    );
    Word { value, raw, bits }
}
fn xor(c: &mut Circuit, a: &Word, b: &Word) -> Word {
    let bits = std::array::from_fn(|i| {
        let product = c.alloc(B::from(((a.value >> i) & 1) & ((b.value >> i) & 1)));
        c.assert_product(
            vec![(a.bits[i], B::one())],
            vec![(b.bits[i], B::one())],
            vec![(product, B::one())],
        );
        c.linear(vec![
            (a.bits[i], B::one()),
            (b.bits[i], B::one()),
            (product, -B::from(2u32)),
        ])
    });
    from_bits(c, a.value ^ b.value, bits)
}
fn rotate(c: &mut Circuit, a: &Word, amount: u32) -> Word {
    let bits = std::array::from_fn(|i| a.bits[(i + 32 - amount as usize) % 32]);
    from_bits(c, a.value.rotate_left(amount), bits)
}
fn add(c: &mut Circuit, a: &Word, b: &Word) -> Word {
    let out = raw(c, a.value.wrapping_add(b.value));
    let mut carry = 1;
    let mut cv = 0u32;
    for i in 0..32 {
        let next = (((a.value >> i) & 1) + ((b.value >> i) & 1) + cv) >> 1;
        let nw = c.alloc(B::from(next));
        boolean(c, nw);
        c.assert_zero(vec![
            (a.bits[i], B::one()),
            (b.bits[i], B::one()),
            (carry, B::one()),
            (out.bits[i], -B::one()),
            (nw, -B::from(2u32)),
        ]);
        carry = nw;
        cv = next;
    }
    out
}
fn append(c: &mut Circuit, key: &[Word; 2], counter: [u32; 2]) -> [Word; 2] {
    let parity = constant(c, PARITY);
    let kxor = xor(c, &key[0], &key[1]);
    let third = xor(c, &kxor, &parity);
    let ks = [key[0].clone(), key[1].clone(), third];
    let ca = constant(c, counter[0]);
    let cb = constant(c, counter[1]);
    let mut a = add(c, &ca, &ks[0]);
    let mut b = add(c, &cb, &ks[1]);
    for round in 0..20 {
        a = add(c, &a, &b);
        let rotated = rotate(c, &b, ROTATIONS[round % 8]);
        b = xor(c, &rotated, &a);
        if (round + 1) % 4 == 0 {
            let s = (round + 1) / 4;
            a = add(c, &a, &ks[s % 3]);
            b = add(c, &b, &ks[(s + 1) % 3]);
            let inject = constant(c, s as u32);
            b = add(c, &b, &inject);
        }
    }
    [a, b]
}
pub struct CompiledSplit {
    pub circuit: Circuit,
    pub inputs: [Wire; 2],
    pub outputs: [[Wire; 2]; 2],
    pub values: [[u32; 2]; 2],
}
impl CompiledSplit {
    pub fn ports(&self) -> Vec<Wire> {
        self.inputs
            .into_iter()
            .chain(self.outputs.into_iter().flatten())
            .collect()
    }
}
pub fn compile_rng_split(key: [u32; 2]) -> CompiledSplit {
    let mut circuit = Circuit::new();
    let input = [raw(&mut circuit, key[0]), raw(&mut circuit, key[1])];
    let loss = append(&mut circuit, &input, [0, 0]);
    let next = append(&mut circuit, &input, [0, 1]);
    let outputs = [[loss[0].raw, loss[1].raw], [next[0].raw, next[1].raw]];
    let values = [
        [loss[0].value, loss[1].value],
        [next[0].value, next[1].value],
    ];
    CompiledSplit {
        circuit,
        inputs: [input[0].raw, input[1].raw],
        outputs,
        values,
    }
}
pub fn check_public_counters(
    before: [u32; 3],
    after: [u32; 3],
    completed_step: u32,
) -> Result<(), &'static str> {
    if completed_step > 1 || before != [completed_step; 3] || after != [completed_step + 1; 3] {
        return Err("fresh two-step counter transition");
    }
    Ok(())
}

/// Storage-only claims. Arithmetic finite-domain checks remain with each kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Raw32,
    Byte,
    Boolean,
    Bf16Expanded,
}
pub struct StorageCircuit {
    pub circuit: Circuit,
    pub inputs: Vec<Wire>,
}
pub fn compile_storage_guards(
    values: &[u32],
    types: &[Storage],
) -> Result<StorageCircuit, &'static str> {
    if values.len() != types.len() || values.is_empty() || values.len() > 4096 {
        return Err("bounded typed storage batch");
    }
    let mut circuit = Circuit::new();
    let mut inputs = Vec::new();
    for (&v, kind) in values.iter().zip(types) {
        let wire = circuit.alloc(B::from(v));
        inputs.push(wire);
        match kind {
            Storage::Boolean => boolean(&mut circuit, wire),
            Storage::Byte => circuit.program.byte_queries.push(wire),
            Storage::Raw32 | Storage::Bf16Expanded => {
                let start = if *kind == Storage::Bf16Expanded { 2 } else { 0 };
                let mut terms = vec![(wire, -B::one())];
                for byte in start..4 {
                    let w = circuit.alloc(B::from((v >> (8 * byte)) & 255));
                    circuit.program.byte_queries.push(w);
                    terms.push((w, B::from(1u64 << (8 * byte))));
                }
                circuit.assert_zero(terms);
            }
        }
    }
    Ok(StorageCircuit { circuit, inputs })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_storage_proves_ranges_without_float_interpretation() {
        let values = [0xffffffff, 255, 1, 0xff800000, 0x7fc10000, 0x80000000];
        let types = [
            Storage::Raw32,
            Storage::Byte,
            Storage::Boolean,
            Storage::Bf16Expanded,
            Storage::Bf16Expanded,
            Storage::Bf16Expanded,
        ];
        compile_storage_guards(&values, &types)
            .unwrap()
            .circuit
            .check()
            .unwrap();
        for (v, t) in [
            (256, Storage::Byte),
            (2, Storage::Boolean),
            (0x3f800001, Storage::Bf16Expanded),
        ] {
            assert!(
                compile_storage_guards(&[v], &[t])
                    .unwrap()
                    .circuit
                    .check()
                    .is_err()
            );
        }
    }
    #[test]
    fn raw_storage_program_shape_is_private_value_independent() {
        let a = compile_storage_guards(
            &[0, 0, 0],
            &[Storage::Raw32, Storage::Byte, Storage::Bf16Expanded],
        )
        .unwrap();
        let b = compile_storage_guards(
            &[u32::MAX, 255, 0xffff0000],
            &[Storage::Raw32, Storage::Byte, Storage::Bf16Expanded],
        )
        .unwrap();
        assert_eq!(a.circuit.program, b.circuit.program);
        b.circuit.check().unwrap();
    }
    #[test]
    fn raw_integer_words_admit_all_float_bit_patterns() {
        for key in [
            [0, 0],
            [u32::MAX, u32::MAX],
            [0x7fc00000, 0xff800000],
            [0x80000000, 1],
            [123456789, 987654321],
        ] {
            let c = compile_rng_split(key);
            c.circuit.check().unwrap();
            assert_eq!(c.values, split(key));
        }
    }
    #[test]
    fn rng_program_is_value_independent_and_outputs_constrained() {
        let template = compile_rng_split([0, 0]);
        for key in [[0, 1], [u32::MAX, 0], [0x7f800000, 0x7fc00001]] {
            let c = compile_rng_split(key);
            assert_eq!(c.circuit.program, template.circuit.program);
            for output in c.outputs.into_iter().flatten() {
                let mut bad = c.circuit.clone();
                bad.witness[output] += B::one();
                assert!(bad.check().is_err());
            }
        }
    }
    #[test]
    fn threefry_zero_counter_golden() {
        assert_eq!(threefry([0, 0], [0, 0]), [0x6b200159, 0x99ba4efe]);
    }
    #[test]
    fn all_three_public_counters_are_checked() {
        assert!(check_public_counters([0; 3], [1; 3], 0).is_ok());
        assert!(check_public_counters([1; 3], [2; 3], 1).is_ok());
        assert!(check_public_counters([0; 3], [1, 0, 1], 0).is_err());
        assert!(check_public_counters([1; 3], [3; 3], 1).is_err());
        assert!(check_public_counters([2; 3], [3; 3], 2).is_err());
    }
}
