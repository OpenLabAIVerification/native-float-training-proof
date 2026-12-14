//! Private canonical adaptive FP8 scale for one bounded original-CPU MLP block.
//!
//! The block maximum, its minimal saturation-free FP8 scale, scale selectors,
//! FP8 targets and BF16 output-descale branch are private circuit witnesses.
//! Public metadata contains only a fixed source grid/shape, never the realized
//! maximum, block frac or output shift. This correctness implementation supports
//! exactly one canonical operand block of at most16 elements, so f_max=f_block.
//! It does not claim general multi-block support or stock GPU/IEEE semantics.
use super::arithmetic::{Circuit, Linear, Wire};
use super::numeric_circuit::{self as numeric, CastProfile, Format};
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::resident::mlp::sound::out_cast_fracs;
use crate::wide;
use ark_ff::{Field, One, Zero};

pub const ROLES: [&str; 4] = ["h", "h_operand", "out", "out_cast"];
pub const SCALE_CHOICES: usize = 56;
const MAG_BITS: usize = 55;
const MAG_LIMIT: u64 = 1u64 << MAG_BITS;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub h_frac: u32,
    pub out_frac: u32,
    pub h_elements: usize,
    pub out_elements: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Length,
    Domain,
    Cast,
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
}
pub struct Evaluation {
    pub h_operand: Vec<B>,
    pub out_cast: Vec<B>,
}
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.h_elements.is_power_of_two()
            || self.h_elements > 16
            || !self.out_elements.is_power_of_two()
            || self.out_elements > 16
            || self.h_frac > 60
            || self.out_frac > 60
        {
            return Err(Error::Profile);
        }
        // A candidate with a zero masked input is nevertheless built from a
        // structurally valid public cast profile; no private branch changes it.
        for f in 0..SCALE_CHOICES {
            let (source, target) = out_cast_fracs(self.out_frac, self.h_frac as i64 - f as i64);
            CastProfile {
                format: Format::Bf16,
                source_frac: source,
                target_frac: target,
            }
            .validate()
            .map_err(|_| Error::Profile)?;
        }
        Ok(())
    }
}
fn magnitudes(profile: &Profile, h: &[B]) -> Result<Vec<(bool, u64)>, Error> {
    profile.validate()?;
    if h.len() != profile.h_elements {
        return Err(Error::Length);
    }
    h.iter()
        .map(|&v| {
            wide::decompose_exact_dyadic(v, profile.h_frac, MAG_BITS as u32).ok_or(Error::Domain)
        })
        .collect()
}
fn private_scale(profile: &Profile, h: &[B]) -> Result<u32, Error> {
    let m = magnitudes(profile, h)?
        .into_iter()
        .map(|(_, m)| m)
        .max()
        .unwrap_or(0);
    Ok(crate::scale::operand_frac::<Fp8>(m))
}
pub fn operand_values(profile: &Profile, h: &[B]) -> Result<Vec<B>, Error> {
    let f = private_scale(profile, h)?;
    numeric::cast_values(
        &CastProfile {
            format: Format::Fp8,
            source_frac: profile.h_frac,
            target_frac: f,
        },
        h,
    )
    .map_err(|_| Error::Cast)
}
pub fn evaluate(profile: &Profile, h: &[B], out: &[B]) -> Result<Evaluation, Error> {
    if out.len() != profile.out_elements {
        return Err(Error::Length);
    }
    let f = private_scale(profile, h)?;
    let (source, target) = out_cast_fracs(profile.out_frac, profile.h_frac as i64 - f as i64);
    Ok(Evaluation {
        h_operand: operand_values(profile, h)?,
        out_cast: numeric::cast_values(
            &CastProfile {
                format: Format::Bf16,
                source_frac: source,
                target_frac: target,
            },
            out,
        )
        .map_err(|_| Error::Cast)?,
    })
}
struct Builder {
    c: Circuit,
}
impl Builder {
    fn new() -> Self {
        Self { c: Circuit::new() }
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.c.alloc(v)
    }
    fn value(&self, w: Wire) -> B {
        self.c.witness[w]
    }
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.c.assert_product(a, b, c);
    }
    fn zero(&mut self, l: Linear) {
        self.c.assert_zero(l);
    }
    fn same(&mut self, a: Wire, b: Wire) {
        self.zero(vec![(a, B::one()), (b, -B::one())]);
    }
    fn bit(&mut self, v: bool) -> Wire {
        let w = self.alloc(B::from(v as u64));
        self.gate(
            vec![(w, B::one())],
            vec![(w, B::one()), (0, -B::one())],
            vec![],
        );
        w
    }
    fn range(&mut self, v: u64, n: usize) -> Wire {
        let w = self.alloc(B::from(v));
        let mut l = vec![(w, -B::one())];
        for k in 0..n {
            let bit = self.bit((v >> k) & 1 != 0);
            l.push((bit, B::from(1u64 << k)));
        }
        self.zero(l);
        w
    }
    fn linear(&mut self, l: Linear) -> Wire {
        let value = l.iter().map(|&(w, c)| self.value(w) * c).sum();
        let out = self.alloc(value);
        let mut l = l;
        l.push((out, -B::one()));
        self.zero(l);
        out
    }
    fn multiply(&mut self, a: Wire, b: Wire) -> Wire {
        let out = self.alloc(self.value(a) * self.value(b));
        self.gate(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(out, B::one())],
        );
        out
    }
    fn nonzero(&mut self, w: Wire) {
        let inverse = self.alloc(self.value(w).inverse().unwrap_or(B::zero()));
        self.gate(
            vec![(w, B::one())],
            vec![(inverse, B::one())],
            vec![(0, B::one())],
        );
    }
    fn is_zero(&mut self, w: Wire) -> Wire {
        let value = self.value(w);
        let z = self.bit(value.is_zero());
        let inverse = self.alloc(value.inverse().unwrap_or(B::zero()));
        self.gate(
            vec![(w, B::one())],
            vec![(inverse, B::one())],
            vec![(0, B::one()), (z, -B::one())],
        );
        self.gate(vec![(w, B::one())], vec![(z, B::one())], vec![]);
        z
    }
    fn append_cast(&mut self, p: CastProfile, inputs: &[Wire]) -> Result<Vec<Wire>, Error> {
        let values: Vec<_> = inputs.iter().map(|&w| self.value(w)).collect();
        let outputs = numeric::cast_values(&p, &values).map_err(|_| Error::Cast)?;
        let sub = numeric::compile_cast(&p, &values, &outputs).map_err(|_| Error::Cast)?;
        let mut mapping = vec![None; sub.circuit.witness.len()];
        mapping[0] = Some(0);
        mapping[1] = Some(1);
        for (&old, &new) in sub.groups[0].1.iter().zip(inputs) {
            if let Some(previous) = mapping[old] {
                self.same(previous, new);
            } else {
                mapping[old] = Some(new);
            }
        }
        for (old, &value) in sub.circuit.witness.iter().enumerate() {
            if mapping[old].is_none() {
                mapping[old] = Some(self.alloc(value));
            }
        }
        let out = sub.groups[1]
            .1
            .iter()
            .map(|&w| mapping[w].unwrap())
            .collect();
        let mapping = mapping.into_iter().map(Option::unwrap).collect::<Vec<_>>();
        self.c.append_mapped(&sub.circuit, &mapping);
        Ok(out)
    }
}
/// Candidate interval for the private integer maximum. Thresholds above the
/// signed-magnitude domain become an empty interval, not reduced modulo p.
fn interval(f: usize) -> (u64, u64) {
    let lower = if f == 0 {
        0
    } else {
        ((480u128 << (f - 1)) + 1).min(MAG_LIMIT as u128) as u64
    };
    let upper = (480u128 << f).min((MAG_LIMIT - 1) as u128) as u64;
    (lower, upper)
}
pub fn compile(profile: &Profile, values: &[&[B]]) -> Result<Compiled, Error> {
    compile_internal(profile, values, None)
}
fn compile_internal(
    profile: &Profile,
    values: &[&[B]],
    forced_scale: Option<usize>,
) -> Result<Compiled, Error> {
    profile.validate()?;
    if values.len() != 4
        || values[0].len() != profile.h_elements
        || values[1].len() != profile.h_elements
        || values[2].len() != profile.out_elements
        || values[3].len() != profile.out_elements
    {
        return Err(Error::Length);
    }
    let decoded = magnitudes(profile, values[0])?;
    let max_value = decoded.iter().map(|(_, m)| *m).max().unwrap_or(0);
    let scale =
        forced_scale.unwrap_or_else(|| crate::scale::operand_frac::<Fp8>(max_value) as usize);
    if scale >= SCALE_CHOICES {
        return Err(Error::Domain);
    }
    let mut b = Builder::new();
    let groups: Vec<(String, Vec<Wire>)> = ROLES
        .iter()
        .zip(values)
        .map(|(&role, values)| (role.into(), values.iter().map(|&v| b.alloc(v)).collect()))
        .collect();
    let mut magnitudes = vec![];
    for (i, &(negative, mag)) in decoded.iter().enumerate() {
        let sign = b.bit(negative);
        let magnitude = b.range(mag, MAG_BITS);
        b.gate(
            vec![(0, B::one()), (sign, -B::from(2u64))],
            vec![(magnitude, B::one())],
            vec![(groups[0].1[i], wide::pow2::<B>(profile.h_frac as i32))],
        );
        magnitudes.push(magnitude);
    }
    let maximum = b.range(max_value, MAG_BITS);
    let mut attained = vec![];
    for (&m, &(_, value)) in magnitudes.iter().zip(&decoded) {
        let difference = b.range(max_value - value, MAG_BITS);
        b.zero(vec![
            (maximum, B::one()),
            (m, -B::one()),
            (difference, -B::one()),
        ]);
        attained.push(b.is_zero(difference));
    }
    let count = b.linear(attained.into_iter().map(|w| (w, B::one())).collect());
    b.nonzero(count);
    let selectors: Vec<_> = (0..SCALE_CHOICES).map(|f| b.bit(f == scale)).collect();
    let mut sum: Linear = selectors.iter().map(|&w| (w, B::one())).collect();
    sum.push((0, -B::one()));
    b.zero(sum);
    let lower = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(f, &w)| (w, B::from(interval(f).0)))
            .collect(),
    );
    let upper = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(f, &w)| (w, B::from(interval(f).1)))
            .collect(),
    );
    let (lo, hi) = interval(scale);
    let lower_slack = b.range(max_value.saturating_sub(lo), MAG_BITS);
    let upper_slack = b.range(hi.saturating_sub(max_value), MAG_BITS);
    b.zero(vec![
        (maximum, B::one()),
        (lower, -B::one()),
        (lower_slack, -B::one()),
    ]);
    b.zero(vec![
        (upper, B::one()),
        (maximum, -B::one()),
        (upper_slack, -B::one()),
    ]);
    let mut h_outputs: Vec<Vec<Wire>> = vec![vec![]; profile.h_elements];
    let mut out_outputs: Vec<Vec<Wire>> = vec![vec![]; profile.out_elements];
    for (f, &selected) in selectors.iter().enumerate() {
        let h: Vec<_> = groups[0]
            .1
            .iter()
            .map(|&w| b.multiply(selected, w))
            .collect();
        let hq = b.append_cast(
            CastProfile {
                format: Format::Fp8,
                source_frac: profile.h_frac,
                target_frac: f as u32,
            },
            &h,
        )?;
        for (column, &w) in hq.iter().enumerate() {
            h_outputs[column].push(w);
        }
        let out: Vec<_> = groups[2]
            .1
            .iter()
            .map(|&w| b.multiply(selected, w))
            .collect();
        let (source, target) = out_cast_fracs(profile.out_frac, profile.h_frac as i64 - f as i64);
        let outq = b.append_cast(
            CastProfile {
                format: Format::Bf16,
                source_frac: source,
                target_frac: target,
            },
            &out,
        )?;
        for (column, &w) in outq.iter().enumerate() {
            out_outputs[column].push(w);
        }
    }
    for (i, terms) in h_outputs.into_iter().enumerate() {
        let sum = b.linear(terms.into_iter().map(|w| (w, B::one())).collect());
        b.same(sum, groups[1].1[i]);
    }
    for (i, terms) in out_outputs.into_iter().enumerate() {
        let sum = b.linear(terms.into_iter().map(|w| (w, B::one())).collect());
        b.same(sum, groups[3].1[i]);
    }
    Ok(Compiled {
        circuit: b.c,
        groups,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Profile {
        Profile {
            h_frac: 16,
            out_frac: 20,
            h_elements: 2,
            out_elements: 2,
        }
    }
    fn fields(values: &[i64], fraction: u32) -> Vec<B> {
        values
            .iter()
            .map(|&v| wide::fixed_point_to_field(v < 0, v.unsigned_abs(), fraction))
            .collect()
    }
    #[test]
    fn private_scale_values_and_out_descale_match_original_recipe() {
        let p = profile();
        let h = fields(&[65536, -131072], 16);
        let out = fields(&[8388608, -4194304], 20);
        let e = evaluate(&p, &h, &out).unwrap();
        let c = compile(&p, &[&h, &e.h_operand, &out, &e.out_cast]).unwrap();
        c.circuit.check().unwrap();
        assert_eq!(
            c.groups.iter().map(|g| g.0.as_str()).collect::<Vec<_>>(),
            ROLES
        );
        let mut altered = e.h_operand.clone();
        altered[0] += B::one();
        assert!(
            compile(&p, &[&h, &altered, &out, &e.out_cast])
                .unwrap()
                .circuit
                .check()
                .is_err()
        );
        let mut altered = e.out_cast.clone();
        altered[1] += B::one();
        assert!(
            compile(&p, &[&h, &e.h_operand, &out, &altered])
                .unwrap()
                .circuit
                .check()
                .is_err()
        );
    }
    #[test]
    fn private_scale_is_canonical_even_when_all_candidate_outputs_are_recomputed() {
        let p = profile();
        let h = fields(&[65536, 131072], 16);
        let out = fields(&[8388608, 4194304], 20);
        let f = private_scale(&p, &h).unwrap() as usize;
        let badf = f + 1;
        let hq = numeric::cast_values(
            &CastProfile {
                format: Format::Fp8,
                source_frac: p.h_frac,
                target_frac: badf as u32,
            },
            &h,
        )
        .unwrap();
        let (source, target) = out_cast_fracs(p.out_frac, p.h_frac as i64 - badf as i64);
        let outq = numeric::cast_values(
            &CastProfile {
                format: Format::Bf16,
                source_frac: source,
                target_frac: target,
            },
            &out,
        )
        .unwrap();
        let forged = compile_internal(&p, &[&h, &hq, &out, &outq], Some(badf)).unwrap();
        assert!(forged.circuit.check().is_err());
    }
    #[test]
    fn private_scale_topology_does_not_disclose_the_realized_scale() {
        let p = profile();
        let h = fields(&[65536, -131072], 16);
        let out = fields(&[8388608, -4194304], 20);
        let e = evaluate(&p, &h, &out).unwrap();
        let real = compile(&p, &[&h, &e.h_operand, &out, &e.out_cast]).unwrap();
        let zero = vec![B::zero(); 2];
        let dummy = compile(&p, &[&zero, &zero, &zero, &zero]).unwrap();
        dummy.circuit.check().unwrap();
        assert_eq!(real.circuit.program, dummy.circuit.program);
        assert_eq!(real.groups, dummy.groups);
    }
    #[test]
    fn private_scale_thresholds_have_no_field_wrapping_or_ambiguous_intervals() {
        assert_eq!(interval(0), (0, 480));
        assert_eq!(interval(1), (481, 960));
        assert_eq!(interval(47), (480 * (1u64 << 46) + 1, MAG_LIMIT - 1));
        for f in 48..SCALE_CHOICES {
            assert_eq!(interval(f), (MAG_LIMIT, MAG_LIMIT - 1));
        }
        let mut p = profile();
        p.h_elements = 32;
        assert!(p.validate().is_err());
    }
}
