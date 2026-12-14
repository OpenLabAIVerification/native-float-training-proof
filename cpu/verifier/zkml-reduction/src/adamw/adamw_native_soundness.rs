//! Conservative parameters for the independent-row affine interleaved test.
//! Probabilities refer to fresh SHA-RO answers; FS search/restoration, hashes,
//! arithmetic and the complete root-count union are charged separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeParameters {
    pub columns: usize,
    pub pad: usize,
    pub encoded: usize,
    pub dimension: usize,
    pub distance: usize,
    pub error_columns: usize,
    pub queries: usize,
}
impl CodeParameters {
    pub fn new(columns: usize, pad: usize, queries: usize) -> Option<Self> {
        if columns < 2
            || !columns.is_power_of_two()
            || columns > 1usize << 23
            || pad == 0
            || pad > columns / 2
            || queries == 0
            || queries > 1usize << 20
        {
            return None;
        }
        let encoded = columns.checked_mul(2)?;
        let dimension = columns.checked_add(pad)?;
        let distance = encoded.checked_sub(dimension)?.checked_add(1)?;
        let error_columns = (distance - 1) / 4;
        if error_columns == 0 || 4 * error_columns >= distance {
            return None;
        }
        Some(Self {
            columns,
            pad,
            encoded,
            dimension,
            distance,
            error_columns,
            queries,
        })
    }
    /// Each power-of-two index N<=2^24 has probability >=(1-2^-16)/N.
    /// Native SHA256->Goldilocks rounding loses <2^-192 per field draw;
    /// index reduction loses N/p<2^-39. Use -ln(1-x)>=x+x²/2, ln2<7/10.
    fn query_bits_for_weight(&self, weight: usize) -> usize {
        let a = weight as u128 * 65535;
        let b = self.encoded as u128 * 65536;
        (5 * self.queries as u128 * a * (2 * b + a) / (7 * b * b)) as usize
    }
    pub fn query_bits_lower_bound(&self) -> usize {
        self.query_bits_for_weight(self.error_columns)
    }
    pub fn conservative_bits(&self) -> usize {
        let field_bits = 127usize.saturating_sub(ceil_log2(self.error_columns + 1));
        // Five terms: proximity query miss, functional query miss, mixing
        // exception, one bad nonzero rho, SHA-to-E sampling variation.
        let exponents = [
            self.query_bits_lower_bound(),
            self.query_bits_for_weight(self.distance - self.error_columns),
            field_bits,
            126,
            166,
        ];
        let smallest = *exponents.iter().min().unwrap();
        let units: u128 = exponents
            .iter()
            .map(|&bits| {
                let shift = bits - smallest;
                if shift >= 32 {
                    1
                } else {
                    1u128 << (32 - shift)
                }
            })
            .sum();
        let rounded_log = 128usize - (units - 1).leading_zeros() as usize;
        smallest.saturating_sub(rounded_log.saturating_sub(32))
    }
    pub fn joint_bits(&self, root_occurrences: usize) -> Option<usize> {
        if root_occurrences == 0 {
            return None;
        }
        Some(
            self.conservative_bits()
                .saturating_sub(ceil_log2(root_occurrences)),
        )
    }
    pub fn query_bits_estimate(&self) -> f64 {
        -(self.queries as f64) * (1.0 - self.error_columns as f64 / self.encoded as f64).log2()
    }
}
fn ceil_log2(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        usize::BITS as usize - (n - 1).leading_zeros() as usize
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v4_independent_row_distance_is_not_the_old_half_distance_floor() {
        let old = CodeParameters::new(8192, 2052, 342).unwrap();
        assert_eq!((old.distance, old.error_columns), (6141, 1535));
        assert!(old.query_bits_estimate() > 48.5 && old.query_bits_estimate() < 48.6);
        assert!(old.conservative_bits() < 100);
        let new = CodeParameters::new(16384, 6 * 896, 896).unwrap();
        assert_eq!((new.distance, new.error_columns), (11009, 2752));
        assert_eq!(new.query_bits_lower_bound(), 112);
        assert_eq!(new.conservative_bits(), 111);
        assert_eq!(new.joint_bits(882), Some(101));
        assert!(new.query_bits_estimate() > 113.3 && new.query_bits_estimate() < 113.4);
    }
    #[test]
    fn malformed_code_parameters_are_refused() {
        for (m, p, t) in [(0, 1, 1), (3, 1, 1), (4, 0, 1), (4, 3, 1), (4, 1, 0)] {
            assert!(CodeParameters::new(m, p, t).is_none());
        }
    }
}
