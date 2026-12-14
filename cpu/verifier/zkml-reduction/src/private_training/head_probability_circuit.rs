//! Private LM-head probabilities under an explicitly public bounded CPU profile.
//!
//! This preserves the original 8-bit wide-exp digit-factor/rescale chain and
//! nearest-integer softmax requantization with ties TOWARD ZERO. It proves an
//! exact field/fixed-point recipe, not stock GPU/IEEE softmax, a scalar log-loss,
//! or privacy of a surrounding training pipeline.
//!
//! The supplied profile is fixed public metadata. In particular, deriving its
//! fractional scale from secret logits and then publishing it is NOT hidden by
//! this component. Freezing a suitable non-data-dependent production profile is
//! a separate obligation. The current S*storage_V <= 256 gate is a deliberate
//! correctness-fixture resource bound, not a scalable full-vocabulary claim.
//!
//! Integer bounds are part of the relation. Each signed logit integer has
//! magnitude <2^55; deltas have at most 56 bits; factors and rescale outputs are
//! <=2^30. Thus each rescale product is <=2^60. D<=V*2^30<=2^40 and q<=2^20,
//! so qD<=2^60. The rounded quotient slacks use at most 42 bits. Every checked
//! signed difference is strictly smaller than the Goldilocks modulus, ruling
//! out modular aliases for these integer equalities.
use super::arithmetic::{Circuit, Linear, Wire};
use crate::goldilocks::Goldilocks as B;
use crate::stark::requant_ext::round_div_i128;
use crate::wide;
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::{Field, One, PrimeField, Zero};

pub const EXP_FRAC: u32 = 30;
pub const PROBABILITY_FRAC: u32 = 20;
pub const MAX_SEQUENCE: usize = 128;
pub const MAX_STORAGE_VOCAB: usize = 1024;
pub const MAX_ELEMENTS: usize = 256;
pub const MAX_LOGIT_BITS: usize = 55;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub sequence: usize,
    pub logical_vocab: usize,
    pub storage_vocab: usize,
    pub config: WideExpConfig,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Length,
    LogitDomain,
    DeltaDomain,
}
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.sequence.is_power_of_two()
            || self.sequence > MAX_SEQUENCE
            || !self.storage_vocab.is_power_of_two()
            || self.storage_vocab > MAX_STORAGE_VOCAB
            || self.logical_vocab == 0
            || self.logical_vocab > self.storage_vocab
            || self
                .sequence
                .checked_mul(self.storage_vocab)
                .is_none_or(|n| n > MAX_ELEMENTS)
            || !self.config.is_admissible()
            || self.config.digit_bits != 8
            || !(4..=7).contains(&self.config.num_digits)
            || self.config.frac_bits > 60
            || self.config.out_frac_bits != EXP_FRAC
        {
            return Err(Error::Profile);
        }
        Ok(())
    }
    pub fn elements(&self) -> Result<usize, Error> {
        self.validate()?;
        Ok(self.sequence * self.storage_vocab)
    }
    fn delta_bits(&self) -> usize {
        (self.config.num_digits * 8) as usize
    }
    fn denominator_bits(&self) -> usize {
        // Includes the top endpoint storage_V*2^30, even for exact powers of 2.
        EXP_FRAC as usize + self.storage_vocab.trailing_zeros() as usize + 1
    }
}

pub struct Compiled {
    pub circuit: Circuit,
    /// Canonical row-major [sequence,storage_vocabulary] tensor boundaries.
    /// No private maximum, denominator, table index or factor is public.
    pub groups: Vec<(String, Vec<Wire>)>,
}

fn signed_integer(value: B, fraction: u32) -> Result<i128, Error> {
    let (sign, magnitude) = wide::decompose_exact_dyadic(value, fraction, MAX_LOGIT_BITS as u32)
        .ok_or(Error::LogitDomain)?;
    Ok(if sign {
        -(magnitude as i128)
    } else {
        magnitude as i128
    })
}
fn signed_field(value: i128) -> B {
    if value < 0 {
        -B::from(value.unsigned_abs() as u64)
    } else {
        B::from(value as u64)
    }
}
fn decoded_logits(profile: &Profile, logits: &[B]) -> Result<Vec<i128>, Error> {
    if logits.len() != profile.elements()? {
        return Err(Error::Length);
    }
    logits
        .iter()
        .map(|&v| signed_integer(v, profile.config.frac_bits))
        .collect()
}
fn delta(maximum: i128, value: i128, bits: usize) -> Result<u64, Error> {
    let value = maximum - value;
    if value < 0 || value >= (1i128 << bits) {
        return Err(Error::DeltaDomain);
    }
    Ok(value as u64)
}

/// Independent host witness generation from the approved canonical digit tables.
/// Padding vocabulary columns are not classes: their probabilities are zero and
/// they never participate in the maximum or denominator.
pub fn probability_values(profile: &Profile, logits: &[B]) -> Result<Vec<B>, Error> {
    let integers = decoded_logits(profile, logits)?;
    let tables = WideExpTables::<B>::new(profile.config);
    let mut result = vec![B::zero(); logits.len()];
    let inverse = wide::pow2::<B>(-(PROBABILITY_FRAC as i32));
    for row in 0..profile.sequence {
        let base = row * profile.storage_vocab;
        let live = &integers[base..base + profile.logical_vocab];
        let maximum = *live.iter().max().ok_or(Error::Profile)?;
        let exponents: Vec<u64> = live
            .iter()
            .map(|&v| {
                delta(maximum, v, profile.delta_bits()).map(|d| tables.exp_fixed_from_delta(d))
            })
            .collect::<Result<_, _>>()?;
        // An attained maximum has all zero digits and exponential 2^30.
        let denominator: u64 = exponents.iter().sum();
        if denominator == 0 {
            return Err(Error::Profile);
        }
        for (column, &numerator) in exponents.iter().enumerate() {
            let q = round_div_i128((numerator as i128) << PROBABILITY_FRAC, denominator as i128);
            result[base + column] = B::from(q as u64) * inverse;
        }
    }
    Ok(result)
}

struct Builder {
    circuit: Circuit,
}
impl Builder {
    fn new() -> Self {
        let mut b = Self {
            circuit: Circuit::new(),
        };
        b.zero(vec![(1, B::one())]);
        b
    }
    fn alloc(&mut self, value: B) -> Wire {
        self.circuit.alloc(value)
    }
    fn value(&self, wire: Wire) -> B {
        self.circuit.witness[wire]
    }
    fn integer(&self, wire: Wire) -> u64 {
        self.value(wire).into_bigint().as_ref()[0]
    }
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.circuit.assert_product(a, b, c);
    }
    fn zero(&mut self, value: Linear) {
        self.circuit.assert_zero(value);
    }
    fn constant(&mut self, value: u64) -> Wire {
        let w = self.alloc(B::from(value));
        self.zero(vec![(w, B::one()), (0, -B::from(value))]);
        w
    }
    fn bit(&mut self, value: bool) -> Wire {
        let wire = self.alloc(B::from(u64::from(value)));
        self.gate(
            vec![(wire, B::one())],
            vec![(wire, B::one()), (0, -B::one())],
            Vec::new(),
        );
        wire
    }
    fn range(&mut self, value: u64, width: usize) -> (Wire, Vec<Wire>) {
        debug_assert!(width < 63);
        let wire = self.alloc(B::from(value));
        let mut bits = Vec::with_capacity(width);
        let mut sum = vec![(wire, -B::one())];
        for k in 0..width {
            let bit = self.bit(((value >> k) & 1) != 0);
            bits.push(bit);
            sum.push((bit, B::from(1u64 << k)));
        }
        self.zero(sum);
        (wire, bits)
    }
    /// Inclusive bound 0<=value<=2^exponent. The highest bit may be one only
    /// when all lower bits are zero. No witness-dependent gate coefficients.
    fn power_bound(&mut self, value: u64, exponent: usize) -> Wire {
        let (wire, bits) = self.range(value, exponent + 1);
        self.gate(
            vec![(bits[exponent], B::one())],
            bits[..exponent].iter().map(|&w| (w, B::one())).collect(),
            Vec::new(),
        );
        wire
    }
    fn multiply(&mut self, a: Wire, b: Wire) -> Wire {
        let output = self.alloc(self.value(a) * self.value(b));
        self.gate(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(output, B::one())],
        );
        output
    }
    fn zero_indicator(&mut self, value: Wire) -> Wire {
        let x = self.value(value);
        let is_zero = self.bit(x.is_zero());
        let inverse = self.alloc(x.inverse().unwrap_or(B::zero()));
        self.gate(
            vec![(value, B::one())],
            vec![(inverse, B::one())],
            vec![(0, B::one()), (is_zero, -B::one())],
        );
        self.gate(
            vec![(value, B::one())],
            vec![(is_zero, B::one())],
            Vec::new(),
        );
        is_zero
    }
    /// Both sign and magnitude remain witness values. Bounded integer equality
    /// connects the signed scaled value to the original field-valued logit.
    fn scaled_logit(&mut self, original: Wire, integer: i128, fraction: u32) -> Wire {
        let sign = self.bit(integer < 0);
        let magnitude = self.range(integer.unsigned_abs() as u64, MAX_LOGIT_BITS).0;
        let scaled = self.alloc(signed_field(integer));
        self.gate(
            vec![(0, B::one()), (sign, -B::from(2u64))],
            vec![(magnitude, B::one())],
            vec![(scaled, B::one())],
        );
        self.zero(vec![
            (original, wide::pow2::<B>(fraction as i32)),
            (scaled, -B::one()),
        ]);
        scaled
    }
    fn signed_bounded(&mut self, integer: i128) -> Wire {
        let original = self.alloc(signed_field(integer));
        self.scaled_logit(original, integer, 0)
    }
    /// Private exact 8-bit table selection. 255 multiplication gates implement
    /// a fixed binary mux tree. This bounded correctness construction has no
    /// public index or multiplicity vector; it is not a scalable lookup argument.
    fn select_table(&mut self, index: &[Wire], table: &[u64]) -> Wire {
        debug_assert_eq!(index.len(), 8);
        debug_assert_eq!(table.len(), 256);
        let mut level = Vec::with_capacity(128);
        let first = self.integer(index[0]);
        for pair in table.chunks_exact(2) {
            let value = if first == 0 { pair[0] } else { pair[1] };
            let output = self.alloc(B::from(value));
            self.gate(
                vec![(index[0], B::one())],
                vec![(0, B::from(pair[1]) - B::from(pair[0]))],
                vec![(output, B::one()), (0, -B::from(pair[0]))],
            );
            level.push(output);
        }
        for &bit in &index[1..] {
            let choose_right = self.integer(bit) != 0;
            let mut next = Vec::with_capacity(level.len() / 2);
            for pair in level.chunks_exact(2) {
                let output = self.alloc(self.value(pair[usize::from(choose_right)]));
                self.gate(
                    vec![(bit, B::one())],
                    vec![(pair[1], B::one()), (pair[0], -B::one())],
                    vec![(output, B::one()), (pair[0], -B::one())],
                );
                next.push(output);
            }
            level = next;
        }
        level[0]
    }
    fn exponential(&mut self, digits: &[Wire], tables: &WideExpTables<B>) -> Wire {
        let scale = 1u64 << EXP_FRAC;
        let mut accumulator = self.constant(scale);
        for (bits, table) in digits.chunks_exact(8).zip(&tables.int_tables) {
            let factor = self.select_table(bits, table);
            let product = self.integer(accumulator) as u128 * self.integer(factor) as u128;
            let quotient = self.power_bound((product >> EXP_FRAC) as u64, EXP_FRAC as usize);
            let remainder = self
                .range((product as u64) & (scale - 1), EXP_FRAC as usize)
                .0;
            self.gate(
                vec![(accumulator, B::one())],
                vec![(factor, B::one())],
                vec![(quotient, B::from(scale)), (remainder, B::one())],
            );
            accumulator = quotient;
        }
        accumulator
    }
    /// Exact nearest integer, ties toward zero, for nonnegative n/D.
    /// -D < 2(n-qD) <= D is equivalent to rounding to that unique integer q.
    fn probability(
        &mut self,
        numerator: Wire,
        denominator: Wire,
        claimed: B,
        dbits: usize,
    ) -> Wire {
        let raw = self.alloc(claimed);
        let scale = 1u64 << PROBABILITY_FRAC;
        let q_value = wide::decompose_exact_dyadic(claimed, PROBABILITY_FRAC, PROBABILITY_FRAC + 1)
            .and_then(|(negative, value)| (!negative && value <= scale).then_some(value))
            .unwrap_or(0);
        let q = self.power_bound(q_value, PROBABILITY_FRAC as usize);
        self.zero(vec![(raw, B::from(scale)), (q, -B::one())]);
        let qd = self.multiply(q, denominator);
        let n = (self.integer(numerator) as i128) * (scale as i128);
        let d = self.integer(denominator) as i128;
        let twice_residual = 2 * (n - (q_value as i128) * d);
        let lower_value = twice_residual + d - 1;
        let upper_value = d - twice_residual;
        // Invalid claims still construct an unsatisfied circuit, not a panic.
        let lower = self
            .range(u64::try_from(lower_value).unwrap_or(0), dbits + 1)
            .0;
        let upper = self
            .range(u64::try_from(upper_value).unwrap_or(0), dbits + 1)
            .0;
        self.zero(vec![
            (lower, B::one()),
            (numerator, -B::from(2 * scale)),
            (qd, B::from(2u64)),
            (denominator, -B::one()),
            (0, B::one()),
        ]);
        self.zero(vec![
            (upper, B::one()),
            (denominator, -B::one()),
            (numerator, B::from(2 * scale)),
            (qd, -B::from(2u64)),
        ]);
        raw
    }
}

/// Compile one private probability relation. Claim mismatches produce failing
/// constraints; invalid shapes or out-of-domain source logits return Error.
/// Arithmetic topology depends only on Profile, never on private values.
pub fn compile(profile: &Profile, logits: &[B], probabilities: &[B]) -> Result<Compiled, Error> {
    let integers = decoded_logits(profile, logits)?;
    if probabilities.len() != logits.len() {
        return Err(Error::Length);
    }
    let tables = WideExpTables::<B>::new(profile.config);
    let mut builder = Builder::new();
    let logit_wires: Vec<Wire> = logits.iter().map(|&v| builder.alloc(v)).collect();
    let scaled_wires: Vec<Wire> = integers
        .iter()
        .enumerate()
        .map(|(i, &v)| builder.scaled_logit(logit_wires[i], v, profile.config.frac_bits))
        .collect();
    let mut probability_wires = Vec::with_capacity(logits.len());
    for row in 0..profile.sequence {
        let base = row * profile.storage_vocab;
        let live = &integers[base..base + profile.logical_vocab];
        let max_value = *live.iter().max().ok_or(Error::Profile)?;
        let maximum = builder.signed_bounded(max_value);
        let mut exponents = Vec::with_capacity(profile.logical_vocab);
        let mut attained = Vec::with_capacity(profile.logical_vocab);
        for column in 0..profile.logical_vocab {
            let d = delta(max_value, live[column], profile.delta_bits())?;
            let (dw, bits) = builder.range(d, profile.delta_bits());
            builder.zero(vec![
                (dw, B::one()),
                (maximum, -B::one()),
                (scaled_wires[base + column], B::one()),
            ]);
            attained.push(builder.zero_indicator(dw));
            exponents.push(builder.exponential(&bits, &tables));
        }
        let count_value: B = attained.iter().map(|&w| builder.value(w)).sum();
        let count = builder.alloc(count_value);
        let mut count_relation = vec![(count, -B::one())];
        count_relation.extend(attained.iter().map(|&w| (w, B::one())));
        builder.zero(count_relation);
        let inverse = builder.alloc(count_value.inverse().unwrap_or(B::zero()));
        builder.gate(
            vec![(count, B::one())],
            vec![(inverse, B::one())],
            vec![(0, B::one())],
        );
        let denominator_value: u64 = exponents.iter().map(|&w| builder.integer(w)).sum();
        let denominator = builder
            .range(denominator_value, profile.denominator_bits())
            .0;
        let mut sum_relation = vec![(denominator, -B::one())];
        sum_relation.extend(exponents.iter().map(|&w| (w, B::one())));
        builder.zero(sum_relation);
        let inverse = builder.alloc(builder.value(denominator).inverse().unwrap_or(B::zero()));
        builder.gate(
            vec![(denominator, B::one())],
            vec![(inverse, B::one())],
            vec![(0, B::one())],
        );
        for column in 0..profile.logical_vocab {
            let w = builder.probability(
                exponents[column],
                denominator,
                probabilities[base + column],
                profile.denominator_bits(),
            );
            probability_wires.push(w);
        }
        for &claimed in &probabilities[base + profile.logical_vocab..base + profile.storage_vocab] {
            let w = builder.alloc(claimed);
            builder.zero(vec![(w, B::one())]);
            probability_wires.push(w);
        }
    }
    Ok(Compiled {
        circuit: builder.circuit,
        groups: vec![
            ("head-logits".to_owned(), logit_wires),
            ("head-probabilities".to_owned(), probability_wires),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(logical_vocab: usize) -> Profile {
        Profile {
            sequence: 2,
            logical_vocab,
            storage_vocab: 4,
            config: WideExpConfig {
                digit_bits: 8,
                num_digits: 4,
                frac_bits: 8,
                out_frac_bits: EXP_FRAC,
            },
        }
    }
    fn logits(values: &[i128], fraction: u32) -> Vec<B> {
        values
            .iter()
            .map(|&v| signed_field(v) * wide::pow2::<B>(-(fraction as i32)))
            .collect()
    }
    fn fixture() -> Vec<B> {
        logits(&[-128, 0, 256, 64, 1536, -768, 128, 512], 8)
    }
    #[test]
    fn head_probabilities_preserve_original_digit_chain_and_rounded_quotients() {
        let p = profile(4);
        let x = fixture();
        let values = probability_values(&p, &x).unwrap();
        let tables = WideExpTables::<B>::new(p.config);
        for row in 0..p.sequence {
            let slice = &x[row * 4..row * 4 + 4];
            let (_, digits) = crate::wide_exp::score_digits(slice, &p.config);
            let exp: Vec<u64> = digits
                .iter()
                .map(|d| tables.exp_fixed_from_digits(d))
                .collect();
            let d: u64 = exp.iter().sum();
            for column in 0..4 {
                let q = round_div_i128((exp[column] as i128) << 20, d as i128);
                assert_eq!(
                    values[row * 4 + column],
                    B::from(q as u64) * wide::pow2::<B>(-20)
                );
            }
        }
        let compiled = compile(&p, &x, &values).unwrap();
        compiled.circuit.check().unwrap();
        assert_eq!(compiled.groups[0].0, "head-logits");
        assert_eq!(compiled.groups[1].0, "head-probabilities");
        assert_eq!(compiled.groups[0].1.len(), 8);
        assert_eq!(compiled.groups[1].1.len(), 8);
    }
    #[test]
    fn head_probabilities_padding_is_not_a_class_or_maximum() {
        let p = profile(3);
        let mut x = fixture();
        x[3] = B::from(1_000_000u64);
        x[7] = B::from(2_000_000u64);
        let values = probability_values(&p, &x).unwrap();
        assert!(values[3].is_zero() && values[7].is_zero());
        compile(&p, &x, &values).unwrap().circuit.check().unwrap();
        x[3] = -B::from(1_000_000u64);
        x[7] = -B::from(2_000_000u64);
        assert_eq!(probability_values(&p, &x).unwrap(), values);
        let mut wrong = values;
        wrong[3] = wide::pow2::<B>(-20);
        assert!(compile(&p, &x, &wrong).unwrap().circuit.check().is_err());
    }
    #[test]
    fn head_probabilities_all_zero_rows_keep_original_requantization() {
        let p = profile(3);
        let x = vec![B::zero(); 8];
        let values = probability_values(&p, &x).unwrap();
        let expected = B::from(349_525u64) * wide::pow2::<B>(-20);
        assert_eq!(
            values,
            vec![
                expected,
                expected,
                expected,
                B::zero(),
                expected,
                expected,
                expected,
                B::zero()
            ]
        );
        // Do not silently replace separately rounded fixed-point probabilities
        // with field-normalized probabilities whose sum is exactly one.
        assert_ne!(values[..3].iter().copied().sum::<B>(), B::one());
        compile(&p, &x, &values).unwrap().circuit.check().unwrap();
    }
    #[test]
    fn head_probabilities_reject_changed_output_and_preserve_topology() {
        let p = profile(4);
        let x = fixture();
        let values = probability_values(&p, &x).unwrap();
        let honest = compile(&p, &x, &values).unwrap();
        let mut wrong = values.clone();
        wrong[0] += wide::pow2::<B>(-20);
        assert!(compile(&p, &x, &wrong).unwrap().circuit.check().is_err());
        wrong[0] = -B::one();
        assert!(compile(&p, &x, &wrong).unwrap().circuit.check().is_err());
        let other_x = vec![B::zero(); 8];
        let other_p = probability_values(&p, &other_x).unwrap();
        let other = compile(&p, &other_x, &other_p).unwrap();
        assert_eq!(honest.circuit.program, other.circuit.program);
        assert_eq!(honest.circuit.witness.len(), other.circuit.witness.len());
        assert_eq!(honest.groups, other.groups);
    }
    #[test]
    fn head_probability_rounding_ties_are_toward_zero() {
        for (e, expected) in [(1u64, 0u64), (3, 1), (5, 2)] {
            let mut b = Builder::new();
            let numerator = b.constant(e);
            let denominator = b.constant(1 << 21);
            b.probability(
                numerator,
                denominator,
                B::from(expected) * wide::pow2::<B>(-20),
                32,
            );
            b.circuit.check().unwrap();
            let mut wrong = Builder::new();
            let numerator = wrong.constant(e);
            let denominator = wrong.constant(1 << 21);
            wrong.probability(
                numerator,
                denominator,
                B::from(expected + 1) * wide::pow2::<B>(-20),
                32,
            );
            assert!(
                wrong.circuit.check().is_err(),
                "a midpoint may not round upward"
            );
        }
    }
    #[test]
    fn head_probability_mux_binds_private_digit_and_factor() {
        let tables = WideExpTables::<B>::new(profile(4).config);
        for index in [0u64, 1, 47, 128, 255] {
            let mut b = Builder::new();
            let (_, bits) = b.range(index, 8);
            let factor = b.select_table(&bits, &tables.int_tables[0]);
            assert_eq!(b.integer(factor), tables.int_tables[0][index as usize]);
            b.circuit.check().unwrap();
            b.circuit.witness[factor] += B::one();
            assert!(b.circuit.check().is_err());
        }
    }
    #[test]
    fn head_probabilities_reject_profile_and_source_domain_errors_without_panics() {
        let original = profile(4);
        let x = fixture();
        let mut bad = original;
        bad.config.digit_bits = 7;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.config.num_digits = 8;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.config.out_frac_bits = 29;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.config.frac_bits = 61;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.sequence = 3;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.sequence = 128;
        bad.storage_vocab = 4;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.logical_vocab = 0;
        assert_eq!(bad.validate(), Err(Error::Profile));
        bad = original;
        bad.storage_vocab = 2048;
        assert_eq!(bad.validate(), Err(Error::Profile));
        assert!(matches!(
            probability_values(&original, &x[..7]),
            Err(Error::Length)
        ));
        let mut large = vec![B::zero(); 8];
        large[0] = wide::pow2::<B>(55 - original.config.frac_bits as i32);
        assert!(matches!(
            probability_values(&original, &large),
            Err(Error::LogitDomain)
        ));
        large[0] = -large[0];
        assert!(matches!(
            probability_values(&original, &large),
            Err(Error::LogitDomain)
        ));
        large[0] = B::from(1u64 << 32) * wide::pow2::<B>(-(original.config.frac_bits as i32));
        assert!(matches!(
            probability_values(&original, &large),
            Err(Error::DeltaDomain)
        ));
        assert!(matches!(
            compile(&original, &x, &[B::zero(); 7]),
            Err(Error::Length)
        ));
    }
    #[test]
    fn head_probabilities_large_signed_delta_is_bounded_and_exact() {
        let mut p = profile(2);
        p.sequence = 1;
        p.storage_vocab = 2;
        p.config.num_digits = 7;
        let x = logits(&[-((1i128 << 55) - 1), (1i128 << 55) - 1], 8);
        let probabilities = probability_values(&p, &x).unwrap();
        assert_eq!(probabilities, vec![B::zero(), B::one()]);
        compile(&p, &x, &probabilities)
            .unwrap()
            .circuit
            .check()
            .unwrap();
    }
}
