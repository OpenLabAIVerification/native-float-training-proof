//! Nano's loss numerators. The numerical relation returns authenticated
//! openings and lookup claims for the caller's commitment scope.

use ark_ff::{Field, One, Zero};

use crate::cast_exact_ref::exp::{ExpCfg, TabExp};
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{Affine, Lookup, TableSpec};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::bwd::home_term;
use crate::tv::deg5_zc::{
    AtomSpec, Gate, MaskPlan, ZcOut, ZcProof, ZcStatement, eq_table, verify_deg5_zc,
};
use crate::wide::{decompose_exact_dyadic_at, pow2};

pub const CE_EXP_CFG: ExpCfg = ExpCfg {
    digit_bits: 8,
    num_digits: 2,
    frac_bits: 12,
    out_frac_bits: 16,
};

pub const NANO_ROW_LOG: usize = 8;
pub const NANO_VOCAB_LOG: usize = 12;
pub const MAX_LOGIT_FRAC: u32 = 60;
pub const MAX_LOGIT_MANTISSA: i64 = 1 << 61;
const CE_EXP_TAG: u64 = u64::from_le_bytes(*b"TVCEEXP1");

/// Shared by the witness extraction paths and the verifier's table layout.
pub fn exp_entry(tab: &TabExp, delta: u64, frac: u32) -> u64 {
    let frac_bits = tab.cfg.frac_bits;
    let index = if frac >= frac_bits {
        delta.checked_shr(frac - frac_bits).unwrap_or(0)
    } else {
        delta
            .checked_mul(1u64 << (frac_bits - frac))
            .unwrap_or(u64::MAX)
    };
    if index >> tab.lb == 0 {
        tab.t[index as usize]
    } else {
        0
    }
}

fn fe(x: i128) -> E {
    lift(embed_i128(x))
}

fn word(x: u64) -> E {
    lift(B::from(x))
}

fn power(bits: u32) -> u64 {
    1 << bits
}

fn term(atom: AtomSpec, point: &[E], coef: E) -> LinTerm<E> {
    LinTerm {
        oracle: atom.oracle,
        offset: atom.offset,
        log_size: atom.log_size,
        point: point.to_vec(),
        coef,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CeSources {
    /// Exact-field probability from B.2, in row-major vocabulary order.
    pub field_prob: AtomSpec,
    /// The denominator column already joined across B.2 and B.3.
    pub denominator: AtomSpec,
    /// The input numerator of B.3 H1's Q24 rounded division.
    pub head_numerator: AtomSpec,
}

/// The commitments are independently opened. A shared four-cell pad for each
/// equality is committed in both scopes before any of these points is drawn.
pub struct CeJoinContext {
    pub step: [u8; 32],
    pub br14: [u8; 32],
    pub head_roots: [[u8; 32]; 2],
    pub ce_roots: [[u8; 32]; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CeJoin {
    FieldProbability,
    Denominator,
    HeadNumerator,
}

impl CeJoin {
    pub const ALL: [Self; 3] = [
        Self::FieldProbability,
        Self::Denominator,
        Self::HeadNumerator,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::FieldProbability => 0,
            Self::Denominator => 1,
            Self::HeadNumerator => 2,
        }
    }
}

pub struct CeJoinClaims {
    pub auxiliary: LinClaim<E>,
    /// BR14 for probability and denominator, or O11 for head numerators.
    pub consumer: LinClaim<E>,
}

struct Columns {
    oracle: u32,
    next: u64,
    atoms: Vec<AtomSpec>,
}

impl Columns {
    fn push(&mut self, a: AtomSpec) -> usize {
        let index = self.atoms.len();
        self.atoms.push(a);
        index
    }

    fn alloc(&mut self, log: usize) -> Result<AtomSpec, String> {
        let len = 1 << log;
        let offset = self
            .next
            .checked_next_multiple_of(len)
            .ok_or("CE column alignment overflow")?;
        self.next = offset.checked_add(len).ok_or("CE column size overflow")?;
        Ok(AtomSpec::column(self.oracle, offset, log))
    }

    fn take(&mut self, log: usize) -> Result<usize, String> {
        let atom = self.alloc(log)?;
        Ok(self.push(atom))
    }
}

#[derive(Clone, Copy, Debug)]
struct Piece {
    atom: usize,
    start: u32,
    bits: u32,
}

impl Piece {
    fn new(cols: &mut Columns, k: usize, start: u32, bits: u32) -> Result<Self, String> {
        Ok(Self {
            atom: cols.take(k)?,
            start,
            bits,
        })
    }

    fn parts(cols: &mut Columns, k: usize, start: u32, bits: u32) -> Result<Vec<Self>, String> {
        (0..bits)
            .step_by(24)
            .map(|i| Self::new(cols, k, start + i, (bits - i).min(24)))
            .collect()
    }

    fn gate(self, gate: Gate, sign: E) -> Gate {
        gate.term(sign * word(power(self.start)), &[(self.atom, 1)])
    }

    fn write(self, out: &mut Witness, value: u64) {
        out.push(self.atom, (value >> self.start) & (power(self.bits) - 1));
    }

    fn range(self, atoms: &[AtomSpec], k: usize, lookups: &mut Vec<Lookup>) {
        let value = Affine::atom(atoms[self.atom]);
        lookups.extend(Lookup::narrow("CE limb", k, value, self.bits));
    }
}

#[derive(Clone, Copy, Debug)]
struct ExpSplit {
    left: u32,
    rem: u32,
    idx: u32,
}

impl ExpSplit {
    fn new(frac: u32, table_bits: u32) -> Result<Self, String> {
        let left = CE_EXP_CFG.frac_bits.saturating_sub(frac);
        let rem = frac.saturating_sub(CE_EXP_CFG.frac_bits);
        let idx = table_bits
            .checked_sub(left)
            .ok_or("CE exp index width")?
            .min(63 - rem);
        if idx == 0 {
            return Err("empty CE exp index".into());
        }
        Ok(Self { left, rem, idx })
    }

    fn index(self, delta: u64) -> usize {
        ((delta >> self.rem) & (power(self.idx) - 1)) as usize
    }

    fn high(self, delta: u64) -> u64 {
        delta >> (self.rem + self.idx)
    }
}

/// Prescribed openings for all authenticated words used by the CE argument.
/// The caller must verify the zero-check, discharge every lookup, and check
/// these closings against the same auxiliary and producer commitments.
pub struct CeLayout {
    pub statement: ZcStatement,
    pub lookups: Vec<Lookup>,
    /// Exp-table multiplicities belong to the auxiliary oracle.
    pub exp_table: TableSpec,
    /// Existing K3 range-table multiplicities may use a shared oracle.
    pub range_table: TableSpec,
    pub cells_end: u64,
    pub logit: AtomSpec,
    pub numerator: AtomSpec,
    sources: CeSources,
    join_homes: [u64; 3],
    frac: u32,
    row_log: usize,
    vocab_log: usize,
    split: ExpSplit,
    bins: Vec<Piece>,
    delta_digits: Vec<Piece>,
    fields: Fields,
}

struct Fields {
    logit: usize,
    max: usize,
    endpoint: usize,
    attained: usize,
    index: Piece,
    raw_exp: usize,
    high: Vec<Piece>,
    overflow: usize,
    inverse: usize,
    numerator: usize,
    field_prob: usize,
    denominator: usize,
}

impl CeLayout {
    pub fn nano(
        frac: u32,
        oracle: u32,
        base: u64,
        sources: CeSources,
        range_mult: AtomSpec,
    ) -> Result<Self, String> {
        Self::new(
            frac,
            oracle,
            base,
            sources,
            range_mult,
            NANO_ROW_LOG,
            NANO_VOCAB_LOG,
        )
    }

    fn new(
        frac: u32,
        oracle: u32,
        base: u64,
        sources: CeSources,
        range_mult: AtomSpec,
        row_log: usize,
        vocab_log: usize,
    ) -> Result<Self, String> {
        let k = row_log + vocab_log;
        if frac > MAX_LOGIT_FRAC
            || sources.field_prob.log_size as usize != k
            || sources.head_numerator.log_size as usize != k
            || sources.denominator.log_size as usize != row_log
            || range_mult.log_size < 24
        {
            return Err("unsupported CE grid or source layout".into());
        }
        let table = crate::skel::tab_exp(CE_EXP_CFG).ok_or("CE exp table unavailable")?;
        let split = ExpSplit::new(frac, table.lb)?;
        let mut cols = Columns {
            oracle,
            next: base,
            atoms: Vec::new(),
        };
        let logit = cols.take(k)?;
        let max = cols.take(row_log)?;
        let endpoint = cols.take(k)?;
        let attained = cols.take(k)?;
        let bins = Piece::parts(&mut cols, k, 0, 62)?;
        let delta_digits = Piece::parts(&mut cols, k, 0, split.rem)?;
        let index = Piece::new(&mut cols, k, split.rem, split.idx)?;
        let raw_exp = cols.take(k)?;
        let high = Piece::parts(
            &mut cols,
            k,
            split.rem + split.idx,
            63 - split.rem - split.idx,
        )?;
        let overflow = cols.take(k)?;
        let inverse = cols.take(k)?;
        let numerator = cols.take(k)?;
        let p = cols.take(k)?;
        let d = cols.take(row_log)?;

        // A 62-bit biased logit is in [-2^61, 2^61 - 1]. The upper
        // endpoint has its own bit and requires all biased limbs to be zero.
        let grid = word(power(frac));
        let mut z_decode = Gate::new()
            .term(grid, &[(logit, 1)])
            .term(fe(MAX_LOGIT_MANTISSA.into()), &[])
            .term(-word(power(62)), &[(endpoint, 1)]);
        let mut z_endpoint = Gate::new();
        for limb in &bins {
            z_decode = limb.gate(z_decode, -E::one());
            z_endpoint = z_endpoint.term(word(power(limb.start)), &[(endpoint, 1), (limb.atom, 1)]);
        }
        // Each logit and the attained maximum has magnitude at most 2^61.
        // A negative difference embeds at or above p - 2^62, above every
        // possible 63-bit reconstruction below. Thus this field equation
        // enforces a nonnegative integer residual without modular wrap.
        let mut delta = Gate::new()
            .term(E::one(), &[(max, 1)])
            .term(-grid, &[(logit, 1)]);
        for limb in delta_digits.iter().chain(&high).chain([&index]) {
            delta = limb.gate(delta, -E::one());
        }
        // Nonzero upper word implies the exact table cutoff. These two gates
        // also force overflow = 0 when the upper word is zero.
        let mut high_gate = Gate::new();
        let mut inv_gate = Gate::new().term(-E::one(), &[(overflow, 1)]);
        for limb in &high {
            let coef = word(power(limb.start - split.rem - split.idx));
            high_gate = high_gate
                .term(coef, &[(limb.atom, 1)])
                .term(-coef, &[(limb.atom, 1), (overflow, 1)]);
            inv_gate = inv_gate.term(coef, &[(limb.atom, 1), (inverse, 1)]);
        }
        if high.is_empty() {
            high_gate = Gate::new().term(E::one(), &[(inverse, 1)]);
        }
        let gates = vec![
            Gate::bit(endpoint),
            z_decode,
            z_endpoint,
            delta,
            Gate::bit(attained),
            Gate::new()
                .term(E::one(), &[(attained, 1), (max, 1)])
                .term(-grid, &[(attained, 1), (logit, 1)]),
            Gate::bit(overflow),
            high_gate,
            inv_gate,
            Gate::new()
                .term(E::one(), &[(numerator, 1)])
                .term(-E::one(), &[(raw_exp, 1)])
                .term(E::one(), &[(raw_exp, 1), (overflow, 1)]),
            Gate::new()
                .term(E::one(), &[(numerator, 1)])
                .term(-E::one(), &[(p, 1), (d, 1)]),
        ];

        let exp_mult = cols.alloc(split.idx as usize)?;
        let mut lookups = Vec::new();
        for limb in bins.iter().chain(&delta_digits).chain(&high) {
            limb.range(&cols.atoms, k, &mut lookups);
        }
        lookups.push(Lookup::tuple(
            "CE exp",
            k,
            CE_EXP_TAG,
            vec![
                Affine::atom(cols.atoms[index.atom]),
                Affine::atom(cols.atoms[raw_exp]),
            ],
        ));
        let mut table_rows = Vec::with_capacity(1 << split.idx);
        for i in 0..1usize << split.idx {
            table_rows.push(vec![i as i128, i128::from(table.t[i << split.left])]);
        }
        let exp_table = TableSpec::tuple("CE exp", CE_EXP_TAG, 2, table_rows, exp_mult);
        let logit_col = cols.atoms[logit];
        let numerator_col = cols.atoms[numerator];
        let statement =
            ZcStatement::with_atoms(oracle, cols.next, k, cols.atoms, gates, MaskPlan::Last)?;
        let mask_end = statement
            .layout
            .homes
            .last()
            .copied()
            .ok_or("CE mask homes")?
            + 4;
        let join_homes = [mask_end, mask_end + 4, mask_end + 8];
        let cells_end = mask_end + 12;
        Ok(Self {
            statement,
            lookups,
            exp_table,
            range_table: TableSpec::range24(range_mult),
            cells_end,
            logit: logit_col,
            numerator: numerator_col,
            sources,
            join_homes,
            frac,
            row_log,
            vocab_log,
            split,
            bins,
            delta_digits,
            fields: Fields {
                logit,
                max,
                endpoint,
                attained,
                index,
                raw_exp,
                high,
                overflow,
                inverse,
                numerator,
                field_prob: p,
                denominator: d,
            },
        })
    }

    /// Check the arithmetic point relations. The caller must check both the
    /// reference-logit opening and the attained-row-sum claim.
    pub fn verify_relation(
        &self,
        chain: &mut impl crate::fasr_next::fs::FsChain,
        proof: &ZcProof,
    ) -> Result<ZcOut, crate::skel::v4v::Refused> {
        verify_deg5_zc(chain, &self.statement, proof)
    }

    /// Open at the forward head reduction's logit point. The auxiliary root
    /// must precede the head point's first transcript challenge.
    pub fn forward_claim(&self, point: &[E], value: E) -> Result<LinClaim<E>, String> {
        if point.len() != self.row_log + self.vocab_log {
            return Err("CE forward logit point off its registered shape".into());
        }
        Ok(LinClaim {
            terms: vec![term(self.logit, point, E::one())],
            value,
        })
    }

    /// Check that every row's marked maximum occurs in the logit row, using
    /// the selector bit and equality-to-maximum gates of this same layout.
    /// Challenge this point after committing the auxiliary root.
    pub fn attained_claim(&self, rows: &[E]) -> Result<LinClaim<E>, String> {
        if rows.len() != self.row_log {
            return Err("CE maximum row point off its registered shape".into());
        }
        let vocab = 1u64 << self.vocab_log;
        let half = word(2).inverse().ok_or("CE inverse of two")?;
        let mut point = vec![half; self.vocab_log];
        point.extend_from_slice(rows);
        let a = self.statement.layout.atoms[self.fields.attained];
        Ok(LinClaim {
            terms: vec![term(a, &point, word(vocab))],
            value: E::one(),
        })
    }

    /// Check that the numerator row sums equal the CE denominator mirror.
    /// Authenticate the mirror against BR14 with the denominator join.
    pub fn denominator_claim(&self, rows: &[E]) -> Result<LinClaim<E>, String> {
        if rows.len() != self.row_log {
            return Err("CE denominator row point off its registered shape".into());
        }
        let vocab = 1u64 << self.vocab_log;
        let half = word(2).inverse().ok_or("CE inverse of two")?;
        let mut point = vec![half; self.vocab_log];
        point.extend_from_slice(rows);
        Ok(LinClaim {
            terms: vec![
                term(self.numerator, &point, word(vocab)),
                term(
                    self.statement.layout.atoms[self.fields.denominator],
                    rows,
                    -E::one(),
                ),
            ],
            value: E::zero(),
        })
    }

    pub fn join_home(&self, kind: CeJoin) -> u64 {
        self.join_homes[kind.index()]
    }

    fn join_atoms(&self, kind: CeJoin) -> (AtomSpec, AtomSpec) {
        let fields = &self.fields;
        let (aux, consumer) = match kind {
            CeJoin::FieldProbability => (fields.field_prob, self.sources.field_prob),
            CeJoin::Denominator => (fields.denominator, self.sources.denominator),
            CeJoin::HeadNumerator => (fields.numerator, self.sources.head_numerator),
        };
        (self.statement.layout.atoms[aux], consumer)
    }

    fn join_point(&self, context: &CeJoinContext, kind: CeJoin) -> Result<(Vec<E>, E), String> {
        let src = self.join_atoms(kind).0;
        let mut chain = Blake3Chain::new(
            b"tv/b3/ce-numerator-join",
            MODE_H1K3E,
            FIELD_GF3,
            &context.step,
        );
        chain.absorb(Tag::new(b"ce-join/br14"), &context.br14);
        for root in &context.head_roots {
            chain.absorb(Tag::new(b"ce-join/head"), root);
        }
        for root in &context.ce_roots {
            chain.absorb(Tag::new(b"ce-join/loss"), root);
        }
        chain.absorb(Tag::new(b"ce-join/column"), &[kind.index() as u8]);
        let point: Vec<E> = challenges(
            &mut chain,
            Tag::new(b"ce-join/point"),
            src.log_size as usize,
        );
        let lambda = E::challenge(&mut chain, Tag::new(b"ce-join/mask"));
        if lambda.is_zero() || point.iter().any(|x| x.is_zero() || x.is_one()) {
            return Err("degenerate CE opening challenge".into());
        }
        Ok((point, lambda))
    }

    pub fn join_value(
        &self,
        context: &CeJoinContext,
        kind: CeJoin,
        witness: &Witness,
        home: &[B; 4],
    ) -> Result<E, String> {
        let (point, lambda) = self.join_point(context, kind)?;
        let field = match kind {
            CeJoin::FieldProbability => self.fields.field_prob,
            CeJoin::Denominator => self.fields.denominator,
            CeJoin::HeadNumerator => self.fields.numerator,
        };
        let col = &witness.cols[field];
        let live = if kind == CeJoin::HeadNumerator {
            col.len() - (1 << self.vocab_log)
        } else {
            col.len()
        };
        let value = col[..live]
            .iter()
            .zip(eq_table(&point))
            .map(|(&value, weight)| lift(value) * weight)
            .sum::<E>();
        Ok(value + lambda * super::b3_gemm_ver::home_value(home))
    }

    pub fn join_claims(
        &self,
        context: &CeJoinContext,
        kind: CeJoin,
        source_home: u64,
        value: E,
    ) -> Result<CeJoinClaims, String> {
        let (point, lambda) = self.join_point(context, kind)?;
        let (auxiliary, consumer) = self.join_atoms(kind);
        let claim = |atom: AtomSpec, home| {
            let mut terms = vec![term(atom, &point, E::one())];
            if kind == CeJoin::HeadNumerator {
                // Evaluate the same column restricted to its final row,
                // then subtract just that row's contribution to the full MLE.
                let mut last = point.clone();
                last[self.vocab_log..].fill(E::one());
                let weight: E = point[self.vocab_log..].iter().copied().product();
                terms.push(term(atom, &last, -weight));
            }
            terms.push(home_term(atom.oracle, home, lambda).map_err(|r| r.why)?);
            Ok::<_, String>(LinClaim { terms, value }.canonical())
        };
        Ok(CeJoinClaims {
            auxiliary: claim(auxiliary, self.join_home(kind))?,
            consumer: claim(consumer, source_home)?,
        })
    }

    /// The no-argmax forward head opens the actual full logits matrix at its
    /// [vocabulary || row] challenge. Combine with the separately challenged
    /// maximum-count claim for a two-term private C2 opening.
    pub fn head_claim(
        &self,
        point: &[E],
        value: E,
        attained_rows: &[E],
        batching: E,
    ) -> Result<LinClaim<E>, String> {
        if batching.is_zero() {
            return Err("zero CE head batching coefficient".into());
        }
        let mut logits = self.forward_claim(point, value)?;
        let attainment = self.attained_claim(attained_rows)?;
        logits.value += batching * attainment.value;
        logits
            .terms
            .extend(attainment.terms.into_iter().map(|t| LinTerm {
                coef: t.coef * batching,
                ..t
            }));
        Ok(logits.canonical())
    }

    /// Committed auxiliary columns, in statement order. Derive B.2's field
    /// probabilities directly from the exact numerators. B.3 opens its own
    /// numerator source and applies its existing Q24 rounded division.
    pub fn witness(&self, logits: &[B]) -> Result<Witness, String> {
        let rows = 1 << self.row_log;
        let vocab = 1 << self.vocab_log;
        if logits.len() != vocab * rows {
            return Err("CE auxiliary witness received an incomplete logit matrix".into());
        }
        let tab = crate::skel::tab_exp(CE_EXP_CFG).ok_or("CE exp table unavailable")?;
        let p2 = pow2::<B>(self.frac as i32);
        let mut w = Witness {
            cols: self
                .statement
                .layout
                .atoms
                .iter()
                .map(|a| Vec::with_capacity(1 << a.log_size))
                .collect(),
            exp_multiplicities: crate::wipe::SecretVec::new(vec![0; 1 << self.exp_table.log_rows()]),
        };
        let mut z = Wiped::new(Vec::<i64>::with_capacity(vocab));
        let f = &self.fields;
        for row in logits.chunks_exact(vocab) {
            z.0.clear();
            for &value in row {
                let (negative, abs) = decompose_exact_dyadic_at(value, p2, 62)
                    .ok_or("CE logit outside the admitted mantissa range")?;
                if abs > MAX_LOGIT_MANTISSA as u64 {
                    return Err("CE logit outside the admitted mantissa range".into());
                }
                z.0.push(if negative { -(abs as i64) } else { abs as i64 });
            }
            let maximum = *z.0.iter().max().ok_or("CE empty logit row")?;
            w.cols[f.max].push(embed_i128(i128::from(maximum)));
            let mut found = false;
            for (&value, &scalar) in row.iter().zip(&z.0) {
                w.cols[f.logit].push(value);
                let bias = (scalar + MAX_LOGIT_MANTISSA) as u64;
                w.push(f.endpoint, u64::from(bias == power(62)));
                for limb in &self.bins {
                    limb.write(&mut w, bias);
                }
                let delta = (maximum - scalar) as u64;
                w.push(f.attained, u64::from(!found && delta == 0));
                found |= delta == 0;
                for limb in self.delta_digits.iter().chain(&f.high).chain([&f.index]) {
                    limb.write(&mut w, delta);
                }
                let high = self.split.high(delta);
                w.push(f.overflow, u64::from(high != 0));
                w.cols[f.inverse].push(B::from(high).inverse().unwrap_or_else(B::zero));
                let index = self.split.index(delta);
                w.push(f.raw_exp, tab.t[index << self.split.left]);
                w.exp_multiplicities[index] += 1;
                w.push(f.numerator, exp_entry(&tab, delta, self.frac));
            }
            let start = w.cols[f.numerator].len() - vocab;
            let e = &w.cols[f.numerator][start..];
            let denominator = e.iter().copied().sum::<B>();
            let inverse = denominator.inverse().ok_or("CE denominator is zero")?;
            let p = Wiped::new(e.iter().map(|&e| e * inverse).collect::<Vec<_>>());
            w.cols[f.denominator].push(denominator);
            w.cols[f.field_prob].extend_from_slice(&p.0);
        }
        Ok(w)
    }

    pub fn aux_atoms(&self) -> &[AtomSpec] {
        &self.statement.layout.atoms
    }
}

struct Wiped<T: Copy>(Vec<T>);
impl<T: Copy> Wiped<T> {
    fn new(data: Vec<T>) -> Self {
        Self(data)
    }
}
impl<T: Copy> Drop for Wiped<T> {
    fn drop(&mut self) {
        crate::wipe::scrub_vec(&mut self.0);
    }
}

pub struct Witness {
    pub cols: Vec<Vec<B>>,
    pub exp_multiplicities: crate::wipe::SecretVec<u64>,
}

impl Witness {
    fn push(&mut self, atom: usize, value: u64) {
        self.cols[atom].push(B::from(value));
    }
}

impl Drop for Witness {
    fn drop(&mut self) {
        for c in &mut self.cols {
            crate::wipe::scrub_vec(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::canon;
    use crate::fasr_next::msc::eval_term;
    use crate::fasr_next::nonneg_div::leaf::{TAG_RANGE24, base_word, check::SparseCells};
    use crate::tv::deg5_zc::prover::{ZcMasks, prove_deg5_zc};

    fn chain() -> Blake3Chain {
        Blake3Chain::new(b"nano-ce-test", MODE_H1K3E, FIELD_GF3, &[0x72; 32])
    }

    fn toy_sources() -> CeSources {
        CeSources {
            field_prob: AtomSpec::column(6, 0, 4),
            denominator: AtomSpec::column(6, 16, 2),
            head_numerator: AtomSpec::column(11, 0, 4),
        }
    }

    fn honest_fixture(frac: u32) {
        let sources = toy_sources();
        let layout =
            CeLayout::new(frac, 11, 32, sources, AtomSpec::column(16, 0, 24), 2, 2).unwrap();
        let p2 = pow2::<B>(-(frac as i32));
        let range_edge = (MAX_LOGIT_MANTISSA, -MAX_LOGIT_MANTISSA);
        let split_unit = 1i64 << frac.saturating_sub(CE_EXP_CFG.frac_bits);
        let signed_logits = [
            range_edge.0,
            range_edge.1,
            range_edge.0,
            range_edge.0 - 1,
            -2,
            -9,
            -5,
            -9,
            split_unit - 1,
            -split_unit,
            1,
            2 * split_unit,
            0,
            1,
            0,
            1,
        ];
        let logits: Vec<_> = signed_logits
            .into_iter()
            .map(|z| embed_i128(z.into()) * p2)
            .collect();
        let witness = layout.witness(&logits).unwrap();
        let mut counts = vec![0u64; 1 << layout.exp_table.log_rows()];
        for (&index, &value) in witness.cols[layout.fields.index.atom]
            .iter()
            .zip(&witness.cols[layout.fields.raw_exp])
        {
            let index = canon(index) as usize;
            assert_eq!(layout.exp_table.row(index), vec![index as u64, canon(value)]);
            counts[index] += 1;
        }
        assert_eq!(&counts[..], &witness.exp_multiplicities[..]);
        assert_eq!(counts.iter().sum::<u64>(), logits.len() as u64);
        let numerators = &witness.cols[layout.fields.numerator];
        let exp_table = crate::skel::tab_exp(CE_EXP_CFG).unwrap();
        for (z, e) in signed_logits
            .chunks_exact(4)
            .zip(numerators.chunks_exact(4))
        {
            let m = *z.iter().max().unwrap();
            for (&zi, &ei) in z.iter().zip(e) {
                assert_eq!(canon(ei), exp_entry(&exp_table, (m - zi) as u64, frac));
            }
        }
        let d: Vec<B> = numerators
            .chunks_exact(4)
            .map(|row| row.iter().copied().sum())
            .collect();
        let p: Vec<B> = numerators
            .iter()
            .enumerate()
            .map(|(i, &e)| e / d[i / 4])
            .collect();
        let mut h1 = numerators.clone();
        h1[12..].copy_from_slice(&[B::one(), B::zero(), B::zero(), B::zero()]);
        if frac == 12 {
            let b3_q24 = ((canon(h1[0]) << 24) + canon(d[0]) / 2) / canon(d[0]);
            let represented_q24 = B::from(b3_q24) * pow2::<B>(-24);
            assert_ne!(
                represented_q24, p[0],
                "field and rounded divisions intentionally differ"
            );
        }

        let mut cells = SparseCells::default();
        for (a, col) in layout.aux_atoms().iter().zip(&witness.cols) {
            cells.put_spec(a, col);
        }
        for (a, col) in [
            (sources.field_prob, &p),
            (sources.denominator, &d),
            (sources.head_numerator, &h1),
        ] {
            cells.put_spec(&a, col);
        }
        let plan = layout.statement.resolve().unwrap();
        let mut seed = 0u64;
        let masks = ZcMasks::from_fn(&plan, layout.statement.nf, || {
            seed += 1;
            B::from(seed)
        })
        .unwrap();
        for (&offset, block) in layout.statement.layout.blocks.iter().zip(&masks.blocks) {
            cells.put(11, offset, block);
        }
        for (&offset, home) in layout.statement.layout.homes.iter().zip(&masks.homes) {
            cells.put(11, offset, home);
        }
        let proof = prove_deg5_zc(&mut chain(), &layout.statement, &witness.cols, &masks).unwrap();
        let claims = layout.verify_relation(&mut chain(), &proof).unwrap();
        let row_point = [word(9), word(27)];
        let full_point = [word(33), word(71), row_point[0], row_point[1]];
        let logit_value = eq_table(&full_point)
            .into_iter()
            .zip(logits)
            .map(|(weight, value)| weight * lift(value))
            .sum::<E>();
        let forward = layout.forward_claim(&full_point, logit_value).unwrap();
        let attained = layout.attained_claim(&row_point).unwrap();
        let denominator = layout.denominator_claim(&row_point).unwrap();
        let context = CeJoinContext {
            step: [7; 32],
            br14: [11; 32],
            head_roots: [[13; 32], [17; 32]],
            ce_roots: [[19; 32], [23; 32]],
        };
        let mut joins = Vec::new();
        for kind in CeJoin::ALL {
            let home = [
                B::from(2u64),
                B::from(13u64),
                B::from(34u64),
                B::from(73u64),
            ];
            let source_home = 512 + 4 * kind.index() as u64;
            let value = layout.join_value(&context, kind, &witness, &home).unwrap();
            let join = layout
                .join_claims(&context, kind, source_home, value)
                .unwrap();
            cells.put(11, layout.join_home(kind), &home);
            cells.put(layout.join_atoms(kind).1.oracle, source_home, &home);
            joins.extend([join.auxiliary, join.consumer]);
        }
        for claim in claims
            .atom_claims
            .iter()
            .chain([&claims.sigma_claim, &forward, &attained, &denominator])
            .chain(&joins)
        {
            let value = claim
                .terms
                .iter()
                .map(|t| eval_term(&cells, t).unwrap())
                .sum::<E>();
            assert_eq!(value, claim.value);
        }
        for lookup in &layout.lookups {
            for i in 0..16 {
                let row = lookup.row_at(&cells, i);
                let key = base_word(row[0]).unwrap() as usize;
                if lookup.tag == TAG_RANGE24 {
                    assert!(key < 1 << 24);
                } else {
                    assert_eq!(layout.exp_table.row(key)[1], base_word(row[1]).unwrap());
                }
            }
        }
    }

    #[test]
    fn ce_relation_checks_tied_maxima_extreme_mantissas_and_both_consumers() {
        for frac in [0, 12, 24, 60] {
            honest_fixture(frac);
        }
    }

    #[test]
    fn ce_production_shape_has_all_255_supervised_rows() {
        let sources = CeSources {
            field_prob: AtomSpec::column(6, 0, NANO_ROW_LOG + NANO_VOCAB_LOG),
            denominator: AtomSpec::column(6, 1 << 20, NANO_ROW_LOG),
            head_numerator: AtomSpec::column(11, 0, NANO_ROW_LOG + NANO_VOCAB_LOG),
        };
        let layout =
            CeLayout::nano(48, 17, 0, sources, AtomSpec::column(17, 48 << 20, 24)).unwrap();
        assert_eq!(layout.logit.log_size, 20);
        assert_eq!(layout.numerator.log_size, 20);
        let context = CeJoinContext {
            step: [7; 32],
            br14: [11; 32],
            head_roots: [[13; 32], [17; 32]],
            ce_roots: [[19; 32], [23; 32]],
        };
        let open = layout
            .join_claims(&context, CeJoin::HeadNumerator, 1 << 22, E::zero())
            .unwrap();
        assert_eq!(
            open.consumer.terms.len(),
            3,
            "full opening minus the final row plus the mask"
        );
        assert!(layout.cells_end < 48 << 20);
        assert!(layout.witness(&[B::zero()]).is_err());
    }
}

pub mod scope;
