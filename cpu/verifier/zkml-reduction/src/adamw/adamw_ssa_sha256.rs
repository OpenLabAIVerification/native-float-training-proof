//! Boolean SHA-256 circuit for the private optimizer recipe commitment.
use crate::adamw_ssa::{Circuit, Linear, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaError {
    Shape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    Constant(bool),
    Variable(Wire, bool),
}
impl Bit {
    fn not(self) -> Self {
        match self {
            Self::Constant(x) => Self::Constant(!x),
            Self::Variable(w, n) => Self::Variable(w, !n),
        }
    }
    fn linear(self) -> Linear {
        match self {
            Self::Constant(false) => vec![],
            Self::Constant(true) => vec![(0, B::one())],
            Self::Variable(w, false) => vec![(w, B::one())],
            Self::Variable(w, true) => vec![(0, B::one()), (w, -B::one())],
        }
    }
}
type Word = [Bit; 32];
struct Gadget<'a> {
    c: &'a mut Circuit,
}
impl Gadget<'_> {
    fn value(&self, b: Bit) -> bool {
        match b {
            Bit::Constant(x) => x,
            Bit::Variable(w, n) => (self.c.witness[w] == B::one()) ^ n,
        }
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.c.allocate(v)
    }

    fn boolean(&mut self, value: bool) -> Bit {
        let w = self.alloc(B::from(value as u64));
        self.c.assert_boolean(w);
        Bit::Variable(w, false)
    }
    fn bits(&mut self, value: u64, n: usize) -> Vec<Bit> {
        (0..n)
            .map(|i| self.boolean((value >> i) & 1 != 0))
            .collect()
    }
    fn packed(bits: &[Bit]) -> Linear {
        let mut l = vec![];
        for (i, bit) in bits.iter().enumerate() {
            for (w, c) in bit.linear() {
                l.push((w, c * B::from(1u64 << i)));
            }
        }
        l
    }
    fn equal(&mut self, a: Linear, b: Linear) {
        let left = self.c.linear_sum(a);
        let right = self.c.linear_sum(b);
        self.c.assert_equal(left, right);
    }

    fn and(&mut self, a: Bit, b: Bit) -> Bit {
        if a == Bit::Constant(false) || b == Bit::Constant(false) || a == b.not() {
            return Bit::Constant(false);
        }
        if a == Bit::Constant(true) || a == b {
            return b;
        }
        if b == Bit::Constant(true) {
            return a;
        }
        let w = self.alloc(B::from((self.value(a) & self.value(b)) as u64));
        {
            let left_value = self.c.linear_sum(a.linear());
            let right_value = self.c.linear_sum(b.linear());
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(vec![(w, B::one())]);
            self.c.assert_equal(product, expected);
        }
        Bit::Variable(w, false)
    }
    fn xor(&mut self, a: Bit, b: Bit) -> Bit {
        if a == b {
            return Bit::Constant(false);
        }
        if a == b.not() {
            return Bit::Constant(true);
        }
        match (a, b) {
            (Bit::Constant(false), x) | (x, Bit::Constant(false)) => return x,
            (Bit::Constant(true), x) | (x, Bit::Constant(true)) => return x.not(),
            _ => {}
        }
        let w = self.alloc(B::from((self.value(a) ^ self.value(b)) as u64));
        let twoa = a
            .linear()
            .into_iter()
            .map(|(w, c)| (w, c * B::from(2u64)))
            .collect();
        let mut rhs = a.linear();
        rhs.extend(b.linear());
        rhs.push((w, -B::one()));
        {
            let left_value = self.c.linear_sum(twoa);
            let right_value = self.c.linear_sum(b.linear());
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(rhs);
            self.c.assert_equal(product, expected);
        }
        Bit::Variable(w, false)
    }
    fn select(&mut self, s: Bit, a: Bit, b: Bit) -> Bit {
        if a == b {
            return a;
        }
        match s {
            Bit::Constant(true) => return a,
            Bit::Constant(false) => return b,
            _ => {}
        }
        if a == Bit::Constant(true) && b == Bit::Constant(false) {
            return s;
        }
        if a == Bit::Constant(false) && b == Bit::Constant(true) {
            return s.not();
        }
        let w = self.alloc(B::from(
            (if self.value(s) {
                self.value(a)
            } else {
                self.value(b)
            }) as u64,
        ));
        let mut ab = a.linear();
        ab.extend(b.linear().into_iter().map(|(w, c)| (w, -c)));
        let mut rhs = vec![(w, B::one())];
        rhs.extend(b.linear().into_iter().map(|(w, c)| (w, -c)));
        {
            let left_value = self.c.linear_sum(s.linear());
            let right_value = self.c.linear_sum(ab);
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(rhs);
            self.c.assert_equal(product, expected);
        }
        Bit::Variable(w, false)
    }
    fn majority(&mut self, a: Bit, b: Bit, c: Bit) -> Bit {
        // These folds depend only on PUBLIC wiring/constants, never bit values.
        match (a, b, c) {
            (Bit::Constant(false), x, y)
            | (x, Bit::Constant(false), y)
            | (x, y, Bit::Constant(false)) => return self.and(x, y),
            (Bit::Constant(true), x, y)
            | (x, Bit::Constant(true), y)
            | (x, y, Bit::Constant(true)) => return self.and(x.not(), y.not()).not(),
            _ => {}
        }
        let ab = self.and(a, b);
        let w = self.alloc(B::from(
            ((self.value(a) as u8 + self.value(b) as u8 + self.value(c) as u8) >= 2) as u64,
        ));
        let mut xor = a.linear();
        xor.extend(b.linear());
        xor.extend(
            ab.linear()
                .into_iter()
                .map(|(w, c)| (w, -B::from(2u64) * c)),
        );
        let mut rhs = vec![(w, B::one())];
        rhs.extend(ab.linear().into_iter().map(|(w, c)| (w, -c)));
        {
            let left_value = self.c.linear_sum(xor);
            let right_value = self.c.linear_sum(c.linear());
            let product = self.c.product(left_value, right_value);
            let expected = self.c.linear_sum(rhs);
            self.c.assert_equal(product, expected);
        }
        Bit::Variable(w, false)
    }
    fn word_value(&self, w: &Word) -> u32 {
        w.iter()
            .enumerate()
            .map(|(i, &b)| (self.value(b) as u32) << i)
            .sum()
    }
    fn word_constant(value: u32) -> Word {
        std::array::from_fn(|i| Bit::Constant((value >> i) & 1 != 0))
    }
    fn add_words(&mut self, words: &[Word]) -> Word {
        let mut dynamic = Vec::new();
        let mut constant = 0u64;
        for word in words {
            if word.iter().all(|b| matches!(b, Bit::Constant(_))) {
                constant += self.word_value(word) as u64;
            } else {
                dynamic.push(*word)
            }
        }
        let constant = constant as u32; // Dropping known multiples of2^32 is exact.
        if constant != 0 {
            dynamic.push(Self::word_constant(constant))
        }
        if dynamic.is_empty() {
            return Self::word_constant(0);
        }
        if dynamic.len() == 1 {
            return dynamic[0];
        }
        let total: u64 = dynamic.iter().map(|w| self.word_value(w) as u64).sum();
        let out: Word = self.bits(total as u32 as u64, 32).try_into().unwrap();
        let carry_bits = (usize::BITS - (dynamic.len() - 1).leading_zeros()) as usize;
        let carry = self.bits(total >> 32, carry_bits);
        let mut lhs = vec![];
        for word in &dynamic {
            lhs.extend(Self::packed(word));
        }
        let mut rhs = Self::packed(&out);
        rhs.extend(
            Self::packed(&carry)
                .into_iter()
                .map(|(w, c)| (w, c * B::from(1u64 << 32))),
        );
        // dynamic.len()<=5: absolute integer sides below2^36<p. All terms
        // are Boolean-derived, so this field equality has no integer aliases.
        self.equal(lhs, rhs);
        out
    }
    fn xor3(&mut self, a: &Word, b: &Word, c: &Word) -> Word {
        std::array::from_fn(|i| {
            let ab = self.xor(a[i], b[i]);
            self.xor(ab, c[i])
        })
    }
    fn rotr(w: &Word, n: usize) -> Word {
        std::array::from_fn(|i| w[(i + n) % 32])
    }
    fn shr(w: &Word, n: usize) -> Word {
        std::array::from_fn(|i| {
            if i + n < 32 {
                w[i + n]
            } else {
                Bit::Constant(false)
            }
        })
    }
    fn sha256(&mut self, bytes: &[[Bit; 8]]) -> Vec<[Bit; 8]> {
        let original_len = bytes.len();
        let mut padded = bytes.to_vec();
        padded.push(std::array::from_fn(|i| Bit::Constant(i == 7)));
        while padded.len() % 64 != 56 {
            padded.push([Bit::Constant(false); 8]);
        }
        for byte in ((original_len as u64) * 8).to_be_bytes() {
            padded.push(std::array::from_fn(|i| Bit::Constant((byte >> i) & 1 != 0)));
        }
        let mut state = IV.map(Self::word_constant);
        for block in padded.chunks_exact(64) {
            let mut w: Vec<Word> = (0..16)
                .map(|j| std::array::from_fn(|bit| block[4 * j + 3 - bit / 8][bit % 8]))
                .collect();
            for j in 16..64 {
                let a = self.xor3(
                    &Self::rotr(&w[j - 15], 7),
                    &Self::rotr(&w[j - 15], 18),
                    &Self::shr(&w[j - 15], 3),
                );
                let b = self.xor3(
                    &Self::rotr(&w[j - 2], 17),
                    &Self::rotr(&w[j - 2], 19),
                    &Self::shr(&w[j - 2], 10),
                );
                w.push(self.add_words(&[w[j - 16], a, w[j - 7], b]));
            }
            let mut work = state;
            for j in 0..64 {
                let s1 = self.xor3(
                    &Self::rotr(&work[4], 6),
                    &Self::rotr(&work[4], 11),
                    &Self::rotr(&work[4], 25),
                );
                let ch: Word =
                    std::array::from_fn(|i| self.select(work[4][i], work[5][i], work[6][i]));
                let t1 = self.add_words(&[work[7], s1, ch, Self::word_constant(K[j]), w[j]]);
                let s0 = self.xor3(
                    &Self::rotr(&work[0], 2),
                    &Self::rotr(&work[0], 13),
                    &Self::rotr(&work[0], 22),
                );
                let maj: Word =
                    std::array::from_fn(|i| self.majority(work[0][i], work[1][i], work[2][i]));
                let t2 = self.add_words(&[s0, maj]);
                let a = self.add_words(&[t1, t2]);
                let e = self.add_words(&[work[3], t1]);
                work = [a, work[0], work[1], work[2], e, work[4], work[5], work[6]];
            }
            for j in 0..8 {
                state[j] = self.add_words(&[state[j], work[j]]);
            }
        }
        let mut out = Vec::with_capacity(32);
        for word in state {
            for j in (0..4).rev() {
                out.push(std::array::from_fn(|i| word[8 * j + i]));
            }
        }
        out
    }
}
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// A public constant bit or an ordinary private wire passed to the reusable
/// FIPS180-4 circuit. Private wires are constrained Boolean by the wrapper.
#[derive(Clone, Copy, Debug)]
pub enum ShaInputBit {
    Constant(bool),
    Private(Wire),
}

/// Reuse the existing SHA circuit without publishing its input words. Returned
/// digest bits remain private wires until the caller explicitly binds a public
/// digest. Reuses existing explicit Boolean guards where available.
pub fn constrain_sha256_bits(
    c: &mut Circuit,
    bytes: &[[ShaInputBit; 8]],
) -> Result<[[Wire; 8]; 32], ShaError> {
    if c.witness.is_empty() || bytes.len() > (1 << 20) {
        return Err(ShaError::Shape);
    }
    let mut guarded = std::collections::HashSet::new();
    for gate in &c.program.mul {
        if gate.left == gate.right && gate.left == gate.out {
            guarded.insert(gate.out);
        }
    }
    for byte in bytes {
        for bit in byte {
            if let ShaInputBit::Private(w) = bit {
                if *w >= c.witness.len() {
                    return Err(ShaError::Shape);
                }
            }
        }
    }
    let mut g = Gadget { c };
    let mut input = Vec::with_capacity(bytes.len());
    for byte in bytes {
        let mut converted = [Bit::Constant(false); 8];
        for (i, bit) in byte.iter().enumerate() {
            converted[i] = match *bit {
                ShaInputBit::Constant(x) => Bit::Constant(x),
                ShaInputBit::Private(w) => {
                    if guarded.insert(w) {
                        g.c.assert_boolean(w);
                    }
                    Bit::Variable(w, false)
                }
            };
        }
        input.push(converted);
    }
    let digest = g.sha256(&input);
    let mut output = Vec::with_capacity(32);
    let mut zero_wire = None;
    for byte in digest {
        let mut exported = [0; 8];
        for (i, bit) in byte.into_iter().enumerate() {
            exported[i] = match bit {
                Bit::Variable(w, false) => w,
                Bit::Constant(true) => 0,
                Bit::Constant(false) => {
                    if let Some(w) = zero_wire {
                        w
                    } else {
                        let w = g.alloc(B::from(0u64));
                        g.equal(vec![(w, B::one())], vec![]);
                        zero_wire = Some(w);
                        w
                    }
                }
                Bit::Variable(_, true) => {
                    let w = g.alloc(B::from(g.value(bit) as u64));
                    g.equal(vec![(w, B::one())], bit.linear());
                    w
                }
            };
        }
        output.push(exported);
    }
    output.try_into().map_err(|_| ShaError::Shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adamw_ssa::{LinearGate, Program};
    use ark_ff::{PrimeField, Zero};
    use sha2::{Digest, Sha256};
    #[test]
    fn fips_vectors_private_inputs_and_false_digest_rejection() {
        for input in [
            vec![],
            b"abc".to_vec(),
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".to_vec(),
            vec![13; 65],
        ] {
            let mut program = Program::empty(2);
            program.linear.push(LinearGate {
                left: 0,
                right: 0,
                out: 1,
                ca: B::zero(),
                cb: B::zero(),
                constant: B::zero(),
            });
            let mut c = Circuit {
                witness: vec![B::one(), B::zero()],
                program,
                inputs: vec![],
                outputs: vec![],
            };
            let bytes: Vec<[ShaInputBit; 8]> = input
                .iter()
                .map(|v| {
                    std::array::from_fn(|i| {
                        ShaInputBit::Private(c.allocate(B::from(((v >> i) & 1) as u64)))
                    })
                })
                .collect();
            let digest = constrain_sha256_bits(&mut c, &bytes).unwrap();
            let actual: Vec<u8> = digest
                .iter()
                .map(|bits| {
                    bits.iter()
                        .enumerate()
                        .map(|(i, &w)| ((c.witness[w].into_bigint().0[0] as u8) << i))
                        .sum()
                })
                .collect();
            assert_eq!(actual, Sha256::digest(&input).to_vec());
            c.check().unwrap();
            let wire = digest.iter().flatten().copied().find(|&w| w != 0).unwrap();
            c.witness[wire] += B::one();
            assert!(c.check().is_err());
        }
    }
}
