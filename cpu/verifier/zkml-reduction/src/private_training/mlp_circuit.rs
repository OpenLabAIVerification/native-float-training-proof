//! Bounded private original-CPU MLP half, including its straight-through VJP.
//!
//! This is the current training recipe: BF16 residual input, wide normalized
//! gate/up operands (no inference-only normalized FP8 input edge), canonical
//! FP8-bin SiLU and derivative tables, blocked FP8 h operand, down contraction,
//! BF16 output/descale, residual add and BF16 output. The backward contracts
//! h_operand, not the wide h, for grad_Wdown. Casting VJPs are straight-through.
//!
//! RMSNorm itself is an EXTERNAL relation joining xc/normalized and
//! grad_normalized/grad_xc. All boundary groups must be joined by the enclosing
//! training proof; this component alone does not authenticate training provenance.
//! Numerical source grids are fixed public profile data. private_h_scales mode
//! hides the adaptive runtime block scale; the legacy fixed-scale mode remains
//! available only for historical component fixtures.
//! This proves the repository's field/fixed-point recipe, not stock GPU or IEEE
//! transformer agreement.
use super::arithmetic::{Circuit, Linear, Wire};
use super::numeric_circuit::{self as numeric, CastProfile, Format};
use super::private_mlp_scale_circuit as private_scale;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::resident::mlp::sound as silu;
use crate::wide;
use ark_ff::{Field, One, Zero};

pub const ROLES: [&str; 28] = [
    "input",
    "xc",
    "normalized",
    "wgate",
    "wup",
    "wdown",
    "gate",
    "up",
    "silu",
    "h",
    "h_operand",
    "out",
    "out_cast",
    "residual_wide",
    "output",
    "grad_output",
    "grad_h",
    "grad_silu",
    "grad_up",
    "silu_prime",
    "grad_gate",
    "grad_normalized_gate",
    "grad_normalized",
    "grad_xc",
    "grad_input",
    "grad_wgate",
    "grad_wup",
    "grad_wdown",
];
const MAX_MAG_BITS: usize = 55;
const MAG_LIMIT: u64 = 1u64 << MAX_MAG_BITS;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub sequence: usize,
    pub width: usize,
    pub ff: usize,
    pub gate_frac: u32,
    pub h_frac: u32,
    pub h_operand_frac: u32,
    pub h_block: usize,
    pub h_block_fracs: Vec<u32>,
    pub x2_frac: u32,
    pub out_frac: u32,
    pub out_shift: i64,
    pub x3_frac: u32,
    /// Private adaptive block scale; legacy scale fields must be canonical
    /// zero/empty placeholders in this mode, so profiles reveal no runtime scale.
    pub private_h_scales: bool,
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
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.sequence.is_power_of_two()
            || self.sequence > 128
            || !self.width.is_power_of_two()
            || self.width > 16
            || !self.ff.is_power_of_two()
            || self.ff > 32
            || self.sequence * (self.width + self.ff) > 256
            || self.sequence * self.width * self.ff > 2048
            || [
                self.gate_frac,
                self.h_frac,
                self.x2_frac,
                self.out_frac,
                self.x3_frac,
            ]
            .iter()
            .any(|&f| f > 60)
            || self.h_block != crate::scale::operand_block(self.sequence * self.ff)
        {
            return Err(Error::Profile);
        }
        if self.private_h_scales {
            if self.h_operand_frac != 0 || !self.h_block_fracs.is_empty() || self.out_shift != 0 {
                return Err(Error::Profile);
            }
            private_scale::Profile {
                h_frac: self.h_frac,
                out_frac: self.out_frac,
                h_elements: self.sequence * self.ff,
                out_elements: self.sequence * self.width,
            }
            .validate()
            .map_err(|_| Error::Profile)?;
        } else {
            if self.h_operand_frac > 55
                || self.h_block_fracs.len() != (self.sequence * self.ff).div_ceil(self.h_block)
                || self.h_block_fracs.iter().any(|&f| f > self.h_operand_frac)
                || self.h_block_fracs.iter().max().copied() != Some(self.h_operand_frac)
                || self.out_shift != self.h_frac as i64 - self.h_operand_frac as i64
            {
                return Err(Error::Profile);
            }
            let (source, target) = silu::out_cast_fracs(self.out_frac, self.out_shift);
            if source > 60 || target > 60 {
                return Err(Error::Profile);
            }
        }
        Ok(())
    }
    pub fn lengths(&self) -> Result<[usize; 28], Error> {
        self.validate()?;
        let a = self.sequence * self.width;
        let h = self.sequence * self.ff;
        let w = self.width * self.ff;
        Ok([
            a, a, a, w, w, w, h, h, h, h, h, a, a, a, a, a, h, h, h, h, h, a, a, a, a, w, w, w,
        ])
    }
}
/// Canonical current FP8-bin table contents in physical packed-FP8-code order.
/// The binning cast and this fixed table jointly prove SiLU, never a table
/// generated from secret observed activations.
pub fn silu_table(derivative: bool) -> Vec<B> {
    let ranked = if derivative {
        silu::silu_prime_public_table::<Fp8>()
    } else {
        silu::silu_public_table::<Fp8>()
    };
    (0..256)
        .map(|code| ranked[silu::fp8_rank(Fp8::from_bits(code))])
        .collect()
}
fn fp8_values() -> Vec<B> {
    (0..256)
        .map(|code| Fp8::from_bits(code).to_field::<B>())
        .collect()
}

struct Builder {
    c: Circuit,
}
impl Builder {
    fn new() -> Self {
        let mut b = Self { c: Circuit::new() };
        b.zero(vec![(1, B::one())]);
        b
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
    fn zero(&mut self, a: Linear) {
        self.c.assert_zero(a);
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
    fn range(&mut self, v: u64, n: usize) -> (Wire, Vec<Wire>) {
        let w = self.alloc(B::from(v));
        let mut linear = vec![(w, -B::one())];
        let mut bits = vec![];
        for k in 0..n {
            let bit = self.bit((v >> k) & 1 != 0);
            linear.push((bit, B::from(1u64 << k)));
            bits.push(bit);
        }
        self.zero(linear);
        (w, bits)
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        let w = self.alloc(self.value(a) * self.value(b));
        self.gate(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(w, B::one())],
        );
        w
    }
    fn sum(&mut self, out: Wire, values: impl IntoIterator<Item = Wire>) {
        let mut linear = vec![(out, -B::one())];
        linear.extend(values.into_iter().map(|w| (w, B::one())));
        self.zero(linear);
    }
    fn dot(&mut self, out: Wire, terms: impl IntoIterator<Item = (Wire, Wire)>) {
        let products: Vec<_> = terms.into_iter().map(|(a, b)| self.mul(a, b)).collect();
        self.sum(out, products);
    }
    fn lookup(&mut self, index: &[Wire], table: &[B]) -> Wire {
        let mut level: Vec<Wire> = table
            .iter()
            .map(|&v| {
                let w = self.alloc(v);
                self.zero(vec![(w, B::one()), (0, -v)]);
                w
            })
            .collect();
        for &bit in index {
            let mut next = Vec::with_capacity(level.len() / 2);
            let right = self.value(bit) == B::one();
            for pair in level.chunks_exact(2) {
                let w = self.alloc(self.value(pair[right as usize]));
                self.gate(
                    vec![(bit, B::one())],
                    vec![(pair[1], B::one()), (pair[0], -B::one())],
                    vec![(w, B::one()), (pair[0], -B::one())],
                );
                next.push(w);
            }
            level = next;
        }
        level[0]
    }
    fn member_fp8(&mut self, value: Wire, alphabet: &[B]) -> Vec<Wire> {
        let code = alphabet
            .iter()
            .position(|&v| v == self.value(value))
            .unwrap_or(0);
        let (_, bits) = self.range(code as u64, 8);
        let selected = self.lookup(&bits, alphabet);
        self.same(value, selected);
        bits
    }
    fn cast(&mut self, profile: CastProfile, input: &[Wire], output: &[Wire]) -> Result<(), Error> {
        let x: Vec<_> = input.iter().map(|&w| self.value(w)).collect();
        let y: Vec<_> = output.iter().map(|&w| self.value(w)).collect();
        let sub = numeric::compile_cast(&profile, &x, &y).map_err(|_| Error::Cast)?;
        let mut map = vec![None; sub.circuit.witness.len()];
        map[0] = Some(0);
        map[1] = Some(1);
        for (group, aliases) in sub.groups.iter().zip([input, output]) {
            if group.1.len() != aliases.len() {
                return Err(Error::Cast);
            }
            for (&old, &new) in group.1.iter().zip(aliases) {
                if let Some(previous) = map[old] {
                    self.same(previous, new);
                } else {
                    map[old] = Some(new);
                }
            }
        }
        for (old, &v) in sub.circuit.witness.iter().enumerate() {
            if map[old].is_none() {
                map[old] = Some(self.alloc(v));
            }
        }
        let mapping = map.into_iter().map(Option::unwrap).collect::<Vec<_>>();
        self.c.append_mapped(&sub.circuit, &mapping);
        Ok(())
    }
    fn private_scale(
        &mut self,
        profile: private_scale::Profile,
        aliases: [&[Wire]; 4],
    ) -> Result<(), Error> {
        let values: Vec<Vec<B>> = aliases
            .iter()
            .map(|group| group.iter().map(|&w| self.value(w)).collect())
            .collect();
        let slices: Vec<_> = values.iter().map(Vec::as_slice).collect();
        let sub = private_scale::compile(&profile, &slices).map_err(|_| Error::Cast)?;
        let mut mapping = vec![None; sub.circuit.witness.len()];
        mapping[0] = Some(0);
        mapping[1] = Some(1);
        for (group, aliases) in sub.groups.iter().zip(aliases) {
            for (&old, &new) in group.1.iter().zip(aliases) {
                if let Some(previous) = mapping[old] {
                    self.same(previous, new);
                } else {
                    mapping[old] = Some(new);
                }
            }
        }
        for (old, &value) in sub.circuit.witness.iter().enumerate() {
            if mapping[old].is_none() {
                mapping[old] = Some(self.alloc(value));
            }
        }
        let mapping = mapping.into_iter().map(Option::unwrap).collect::<Vec<_>>();
        self.c.append_mapped(&sub.circuit, &mapping);
        Ok(())
    }
    fn magnitude(&mut self, input: Wire, frac: u32) -> Result<(Wire, u64), Error> {
        let (negative, mag) =
            wide::decompose_exact_dyadic(self.value(input), frac, MAX_MAG_BITS as u32)
                .ok_or(Error::Domain)?;
        let sign = self.bit(negative);
        let m = self.range(mag, MAX_MAG_BITS).0;
        self.gate(
            vec![(0, B::one()), (sign, -B::from(2u64))],
            vec![(m, B::one())],
            vec![(input, wide::pow2::<B>(frac as i32))],
        );
        Ok((m, mag))
    }
    fn above_constant(&mut self, m: Wire, value: u64, threshold: u64) -> Wire {
        let above = self.bit(value > threshold);
        let lower = self
            .range(
                value.saturating_sub(threshold).saturating_sub(1),
                MAX_MAG_BITS,
            )
            .0;
        let upper = self.range(threshold.saturating_sub(value), MAX_MAG_BITS).0;
        self.gate(
            vec![(above, B::one())],
            vec![
                (m, B::one()),
                (0, -B::from(threshold + 1)),
                (lower, -B::one()),
            ],
            vec![],
        );
        self.gate(
            vec![(0, B::one()), (above, -B::one())],
            vec![(0, B::from(threshold)), (m, -B::one()), (upper, -B::one())],
            vec![],
        );
        above
    }
    fn block_scale(&mut self, magnitudes: &[(Wire, u64)], fraction: u32) {
        let upper = ((480u128) << fraction).min((MAG_LIMIT - 1) as u128) as u64;
        let mut above = vec![];
        for &(m, v) in magnitudes {
            let slack = self.range(upper.saturating_sub(v), MAX_MAG_BITS).0;
            self.zero(vec![(m, B::one()), (slack, B::one()), (0, -B::from(upper))]);
            if fraction > 0 {
                let lower = ((480u128) << (fraction - 1)).min((MAG_LIMIT - 1) as u128) as u64;
                above.push(self.above_constant(m, v, lower));
            }
        }
        if fraction > 0 {
            let count_value: B = above.iter().map(|&w| self.value(w)).sum();
            let count = self.alloc(count_value);
            self.sum(count, above);
            let inverse = self.alloc(count_value.inverse().unwrap_or(B::zero()));
            self.gate(
                vec![(count, B::one())],
                vec![(inverse, B::one())],
                vec![(0, B::one())],
            );
        }
    }
}

/// Fixed-table selection helper for other bounded native private components.
/// Public tables must be derived/authenticated by their caller. The private
/// index and output boundaries are exposed for commitment joins.
pub fn fixed_table_circuit(
    table: &[B],
    indices: &[usize],
    outputs: &[B],
) -> Result<Compiled, Error> {
    if !table.len().is_power_of_two()
        || table.len() < 2
        || table.len() > 256
        || indices.len() != outputs.len()
        || indices.len() > 256
    {
        return Err(Error::Length);
    }
    let bits = table.len().trailing_zeros() as usize;
    let mut b = Builder::new();
    let mut iw = vec![];
    let mut ow = vec![];
    for (&index, &output) in indices.iter().zip(outputs) {
        let (raw, idx) = b.range(index as u64, bits);
        let selected = b.lookup(&idx, table);
        let out = b.alloc(output);
        b.same(selected, out);
        iw.push(raw);
        ow.push(out);
    }
    Ok(Compiled {
        circuit: b.c,
        groups: vec![("indices".into(), iw), ("outputs".into(), ow)],
    })
}

/// All 28 values follow ROLES exactly. The two RMSNorm boundaries remain
/// external obligations: normalized from xc, and grad_xc from grad_normalized.
pub fn compile(profile: &Profile, values: &[&[B]]) -> Result<Compiled, Error> {
    let lengths = profile.lengths()?;
    if values.len() != ROLES.len() || values.iter().zip(lengths).any(|(v, n)| v.len() != n) {
        return Err(Error::Length);
    }
    let mut b = Builder::new();
    let groups: Vec<(String, Vec<Wire>)> = ROLES
        .iter()
        .zip(values)
        .map(|(&r, v)| (r.to_string(), v.iter().map(|&x| b.alloc(x)).collect()))
        .collect();
    let w: Vec<Vec<Wire>> = groups.iter().map(|(_, v)| v.clone()).collect();
    let (s, d, f) = (profile.sequence, profile.width, profile.ff);
    let alphabet = fp8_values();
    for &role in &[3, 4, 5] {
        for &weight in &w[role] {
            b.member_fp8(weight, &alphabet);
        }
    }
    b.cast(
        CastProfile {
            format: Format::Bf16,
            source_frac: profile.x2_frac,
            target_frac: profile.x2_frac,
        },
        &w[0],
        &w[1],
    )?;
    for i in 0..s {
        for j in 0..f {
            b.dot(
                w[6][i * f + j],
                (0..d).map(|k| (w[2][i * d + k], w[3][k * f + j])),
            );
            b.dot(
                w[7][i * f + j],
                (0..d).map(|k| (w[2][i * d + k], w[4][k * f + j])),
            );
        }
    }
    let gate_q = numeric::cast_values(
        &CastProfile {
            format: Format::Fp8,
            source_frac: profile.gate_frac,
            target_frac: profile.gate_frac,
        },
        values[6],
    )
    .map_err(|_| Error::Cast)?;
    let q_wires: Vec<_> = gate_q.iter().map(|&v| b.alloc(v)).collect();
    b.cast(
        CastProfile {
            format: Format::Fp8,
            source_frac: profile.gate_frac,
            target_frac: profile.gate_frac,
        },
        &w[6],
        &q_wires,
    )?;
    let table = silu_table(false);
    let derivative = silu_table(true);
    for i in 0..s * f {
        let idx = b.member_fp8(q_wires[i], &alphabet);
        let value = b.lookup(&idx, &table);
        b.same(value, w[8][i]);
        let prime = b.lookup(&idx, &derivative);
        b.same(prime, w[19][i]);
        let h = b.mul(w[8][i], w[7][i]);
        b.same(h, w[9][i]);
    }
    if profile.private_h_scales {
        b.private_scale(
            private_scale::Profile {
                h_frac: profile.h_frac,
                out_frac: profile.out_frac,
                h_elements: s * f,
                out_elements: s * d,
            },
            [&w[9], &w[10], &w[11], &w[12]],
        )?;
    } else {
        let magnitudes: Vec<_> = w[9]
            .iter()
            .map(|&v| b.magnitude(v, profile.h_frac))
            .collect::<Result<_, _>>()?;
        for (block, (source, mag)) in w[9]
            .chunks(profile.h_block)
            .zip(magnitudes.chunks(profile.h_block))
            .enumerate()
        {
            let fraction = profile.h_block_fracs[block];
            b.block_scale(mag, fraction);
            let cp = CastProfile {
                format: Format::Fp8,
                source_frac: profile.h_frac,
                target_frac: fraction,
            };
            let source_values: Vec<_> = source.iter().map(|&wire| b.value(wire)).collect();
            let targets = numeric::cast_values(&cp, &source_values).map_err(|_| Error::Cast)?;
            let qw: Vec<_> = targets.iter().map(|&v| b.alloc(v)).collect();
            b.cast(cp, source, &qw)?;
            let scale = wide::pow2::<B>(-(profile.h_operand_frac as i32 - fraction as i32));
            for (i, &q) in qw.iter().enumerate() {
                b.zero(vec![
                    (w[10][block * profile.h_block + i], B::one()),
                    (q, -scale),
                ]);
            }
        }
    }
    for i in 0..s {
        for j in 0..d {
            b.dot(
                w[11][i * d + j],
                (0..f).map(|k| (w[10][i * f + k], w[5][k * d + j])),
            );
        }
    }
    if !profile.private_h_scales {
        let (out_source, out_target) = silu::out_cast_fracs(profile.out_frac, profile.out_shift);
        b.cast(
            CastProfile {
                format: Format::Bf16,
                source_frac: out_source,
                target_frac: out_target,
            },
            &w[11],
            &w[12],
        )?;
    }
    for i in 0..s * d {
        b.sum(w[13][i], [w[0][i], w[12][i]]);
    }
    b.cast(
        CastProfile {
            format: Format::Bf16,
            source_frac: profile.x3_frac,
            target_frac: profile.x3_frac,
        },
        &w[13],
        &w[14],
    )?;
    for i in 0..s {
        for j in 0..f {
            let ij = i * f + j;
            b.dot(
                w[16][ij],
                (0..d).map(|k| (w[15][i * d + k], w[5][j * d + k])),
            );
            let gs = b.mul(w[16][ij], w[7][ij]);
            b.same(gs, w[17][ij]);
            let gu = b.mul(w[16][ij], w[8][ij]);
            b.same(gu, w[18][ij]);
            let gg = b.mul(w[17][ij], w[19][ij]);
            b.same(gg, w[20][ij]);
        }
    }
    for i in 0..s {
        for k in 0..d {
            b.dot(
                w[21][i * d + k],
                (0..f).map(|j| (w[20][i * f + j], w[3][k * f + j])),
            );
            let v: B = (0..f)
                .map(|j| b.value(w[18][i * f + j]) * b.value(w[4][k * f + j]))
                .sum();
            let u = b.alloc(v);
            b.dot(u, (0..f).map(|j| (w[18][i * f + j], w[4][k * f + j])));
            b.sum(w[22][i * d + k], [w[21][i * d + k], u]);
            b.sum(w[24][i * d + k], [w[15][i * d + k], w[23][i * d + k]]);
        }
    }
    for k in 0..d {
        for j in 0..f {
            b.dot(
                w[25][k * f + j],
                (0..s).map(|i| (w[2][i * d + k], w[20][i * f + j])),
            );
            b.dot(
                w[26][k * f + j],
                (0..s).map(|i| (w[2][i * d + k], w[18][i * f + j])),
            );
            b.dot(
                w[27][j * d + k],
                (0..s).map(|i| (w[10][i * f + j], w[15][i * d + k])),
            );
        }
    }
    Ok(Compiled {
        circuit: b.c,
        groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matmul(a: &[B], b: &[B], rows: usize, contract: usize, cols: usize) -> Vec<B> {
        (0..rows * cols)
            .map(|ij| {
                let (i, j) = (ij / cols, ij % cols);
                (0..contract)
                    .map(|k| a[i * contract + k] * b[k * cols + j])
                    .sum()
            })
            .collect()
    }
    fn transpose(a: &[B], rows: usize, cols: usize) -> Vec<B> {
        (0..rows * cols)
            .map(|i| a[(i % rows) * cols + i / rows])
            .collect()
    }
    fn fixture(zero_gradient: bool) -> (Profile, Vec<Vec<B>>) {
        let half = wide::pow2::<B>(-1);
        let mut profile = Profile {
            sequence: 2,
            width: 2,
            ff: 2,
            gate_frac: 1,
            h_frac: 16,
            h_operand_frac: 0,
            h_block: 4,
            h_block_fracs: vec![0],
            x2_frac: 0,
            out_frac: 20,
            out_shift: 16,
            x3_frac: 20,
            private_h_scales: false,
        };
        let mut v: Vec<Vec<B>> = profile
            .lengths()
            .unwrap()
            .into_iter()
            .map(|n| vec![B::zero(); n])
            .collect();
        v[0] = vec![B::one(), B::from(2u64), B::from(3u64), B::from(4u64)];
        v[1] = numeric::cast_values(
            &CastProfile {
                format: Format::Bf16,
                source_frac: 0,
                target_frac: 0,
            },
            &v[0],
        )
        .unwrap();
        // The external RMSNorm relation owns the normalized/xc connection.
        v[2] = v[1].clone();
        v[3] = vec![B::one(), half, -half, B::one()];
        v[4] = vec![half, B::one(), B::one(), -half];
        v[5] = vec![B::one(), -B::one(), half, B::one()];
        v[6] = matmul(&v[2], &v[3], 2, 2, 2);
        v[7] = matmul(&v[2], &v[4], 2, 2, 2);
        let forward = silu_table(false);
        let deriv = silu_table(true);
        for i in 0..4 {
            let index = silu::silu_index(v[6][i], profile.gate_frac, 0);
            let q = silu::fp8_of_rank(index);
            v[8][i] = forward[q.to_bits() as usize];
            v[19][i] = deriv[q.to_bits() as usize];
            v[9][i] = v[8][i] * v[7][i];
        }
        let mags: Vec<_> = v[9]
            .iter()
            .map(|&x| {
                wide::decompose_exact_dyadic(x, profile.h_frac, 55)
                    .unwrap()
                    .1
            })
            .collect();
        profile.h_block_fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, 4);
        profile.h_operand_frac = *profile.h_block_fracs.iter().max().unwrap();
        profile.out_shift = profile.h_frac as i64 - profile.h_operand_frac as i64;
        let q = numeric::cast_values(
            &CastProfile {
                format: Format::Fp8,
                source_frac: profile.h_frac,
                target_frac: profile.h_block_fracs[0],
            },
            &v[9],
        )
        .unwrap();
        v[10] = q;
        v[11] = matmul(&v[10], &v[5], 2, 2, 2);
        let (src, target) = silu::out_cast_fracs(profile.out_frac, profile.out_shift);
        v[12] = numeric::cast_values(
            &CastProfile {
                format: Format::Bf16,
                source_frac: src,
                target_frac: target,
            },
            &v[11],
        )
        .unwrap();
        v[13] = v[0].iter().zip(&v[12]).map(|(&a, &b)| a + b).collect();
        v[14] = numeric::cast_values(
            &CastProfile {
                format: Format::Bf16,
                source_frac: profile.x3_frac,
                target_frac: profile.x3_frac,
            },
            &v[13],
        )
        .unwrap();
        if !zero_gradient {
            v[15] = vec![B::one(), -half, half * half, B::one()];
        }
        v[16] = matmul(&v[15], &transpose(&v[5], 2, 2), 2, 2, 2);
        v[17] = v[16].iter().zip(&v[7]).map(|(&a, &b)| a * b).collect();
        v[18] = v[16].iter().zip(&v[8]).map(|(&a, &b)| a * b).collect();
        v[20] = v[17].iter().zip(&v[19]).map(|(&a, &b)| a * b).collect();
        v[21] = matmul(&v[20], &transpose(&v[3], 2, 2), 2, 2, 2);
        let gu = matmul(&v[18], &transpose(&v[4], 2, 2), 2, 2, 2);
        v[22] = v[21].iter().zip(gu).map(|(&a, b)| a + b).collect();
        v[23] = v[22].clone();
        v[24] = v[15].iter().zip(&v[23]).map(|(&a, &b)| a + b).collect();
        v[25] = matmul(&transpose(&v[2], 2, 2), &v[20], 2, 2, 2);
        v[26] = matmul(&transpose(&v[2], 2, 2), &v[18], 2, 2, 2);
        v[27] = matmul(&transpose(&v[10], 2, 2), &v[15], 2, 2, 2);
        (profile, v)
    }
    #[test]
    fn private_mlp_forward_backward_and_every_boundary_rejects_single_value_changes() {
        let (profile, values) = fixture(false);
        let slices: Vec<_> = values.iter().map(Vec::as_slice).collect();
        let compiled = compile(&profile, &slices).unwrap();
        compiled.circuit.check().unwrap();
        for role in 0..ROLES.len() {
            let mut changed = values.clone();
            changed[role][0] += B::one();
            let slices: Vec<_> = changed.iter().map(Vec::as_slice).collect();
            assert!(
                compile(&profile, &slices).map_or(true, |c| c.circuit.check().is_err()),
                "role {}",
                ROLES[role]
            );
        }
        let mut wrong_weight = values.clone();
        wrong_weight[3][0] = B::from(3u64).inverse().unwrap();
        let slices: Vec<_> = wrong_weight.iter().map(Vec::as_slice).collect();
        assert!(compile(&profile, &slices).unwrap().circuit.check().is_err());
    }
    #[test]
    fn private_mlp_uses_h_operand_for_down_weight_gradient_and_preserves_topology() {
        let (profile, values) = fixture(false);
        let slices: Vec<_> = values.iter().map(Vec::as_slice).collect();
        let good = compile(&profile, &slices).unwrap();
        let mut wrong = values.clone();
        wrong[27] = matmul(&transpose(&values[9], 2, 2), &values[15], 2, 2, 2);
        assert_ne!(wrong[27], values[27]);
        let slices: Vec<_> = wrong.iter().map(Vec::as_slice).collect();
        assert!(compile(&profile, &slices).unwrap().circuit.check().is_err());
        let (other_profile, other_values) = fixture(true);
        assert_eq!(profile, other_profile);
        let slices: Vec<_> = other_values.iter().map(Vec::as_slice).collect();
        let other = compile(&profile, &slices).unwrap();
        other.circuit.check().unwrap();
        assert_eq!(good.circuit.program, other.circuit.program);
        assert_eq!(good.groups, other.groups);
    }
    #[test]
    fn private_mlp_profile_and_lengths_fail_closed() {
        let (mut p, v) = fixture(false);
        let values: Vec<_> = v.iter().map(Vec::as_slice).collect();
        assert!(compile(&p, &values[..27]).is_err());
        p.h_block_fracs[0] += 1;
        assert_eq!(p.validate(), Err(Error::Profile));
        p.h_operand_frac += 1;
        p.out_shift -= 1;
        assert_eq!(p.validate(), Ok(()));
        assert!(compile(&p, &values).map_or(true, |c| c.circuit.check().is_err()));
    }
    #[test]
    fn private_mlp_verifier_zero_dummy_rebuilds_canonical_program() {
        let (profile, values) = fixture(false);
        let slices: Vec<_> = values.iter().map(Vec::as_slice).collect();
        let honest = compile(&profile, &slices).unwrap();
        let zeros: Vec<Vec<B>> = profile
            .lengths()
            .unwrap()
            .into_iter()
            .map(|n| vec![B::zero(); n])
            .collect();
        let slices: Vec<_> = zeros.iter().map(Vec::as_slice).collect();
        let dummy = compile(&profile, &slices).unwrap();
        assert!(dummy.circuit.check().is_err());
        assert_eq!(honest.circuit.program, dummy.circuit.program);
        assert_eq!(honest.groups, dummy.groups);
    }
    #[test]
    fn private_mlp_adaptive_scale_uses_only_zero_public_placeholders() {
        let (mut profile, values) = fixture(false);
        profile.private_h_scales = true;
        profile.h_operand_frac = 0;
        profile.h_block_fracs.clear();
        profile.out_shift = 0;
        profile.validate().unwrap();
        let slices: Vec<_> = values.iter().map(Vec::as_slice).collect();
        let full = compile(&profile, &slices).unwrap();
        full.circuit.check().unwrap();
        let zero: Vec<Vec<B>> = profile
            .lengths()
            .unwrap()
            .into_iter()
            .map(|n| vec![B::zero(); n])
            .collect();
        let slices: Vec<_> = zero.iter().map(Vec::as_slice).collect();
        let dummy = compile(&profile, &slices).unwrap();
        assert_eq!(full.circuit.program, dummy.circuit.program);
        assert_eq!(full.groups, dummy.groups);
        profile.h_operand_frac = 1;
        assert_eq!(profile.validate(), Err(Error::Profile));
    }
    #[test]
    fn private_fixed_table_lookup_binds_indices_outputs_and_topology() {
        let table: Vec<_> = (0..256u64).map(|v| B::from(v * v + 3)).collect();
        let indices = [0usize, 7, 7, 255];
        let outputs: Vec<_> = indices.iter().map(|&i| table[i]).collect();
        let good = fixed_table_circuit(&table, &indices, &outputs).unwrap();
        good.circuit.check().unwrap();
        let mut wrong = outputs.clone();
        wrong[2] += B::one();
        let bad = fixed_table_circuit(&table, &indices, &wrong).unwrap();
        assert!(bad.circuit.check().is_err());
        let other = fixed_table_circuit(
            &table,
            &[255, 0, 1, 5],
            &[table[255], table[0], table[1], table[5]],
        )
        .unwrap();
        assert_eq!(good.circuit.program, other.circuit.program);
        assert_eq!(good.groups, other.groups);
    }
    #[test]
    fn private_fixed_table_lookup_rejects_out_of_range_index() {
        let table: Vec<_> = (0..8u64).map(B::from).collect();
        let forged = fixed_table_circuit(&table, &[8], &[B::zero()]).unwrap();
        assert!(forged.circuit.check().is_err());
    }
    #[test]
    fn canonical_block_scale_needs_both_upper_bound_and_attained_lower_bound() {
        for (mag, f, accepted) in [
            (0u64, 0u32, true),
            (480, 0, true),
            (481, 0, false),
            (481, 1, true),
            (480, 1, false),
            (960, 1, true),
            (961, 1, false),
        ] {
            let mut b = Builder::new();
            let m = b.range(mag, MAX_MAG_BITS).0;
            b.block_scale(&[(m, mag)], f);
            assert_eq!(b.c.check().is_ok(), accepted, "mag={mag} frac={f}");
        }
    }
}
