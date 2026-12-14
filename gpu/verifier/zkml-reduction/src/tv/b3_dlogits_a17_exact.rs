//! Exact dlogits A17 tile maxima and scales with masked proof-end bindings.
//!
//! Each input field word opens as a sign times a centered magnitude. For
//! each tile, the claimed maximum opens as that magnitude plus a nonnegative
//! gap. Magnitudes and gaps are both bounded by (p-1)/2, so that equality
//! cannot wrap in Goldilocks. A bit at a zero gap and a selector sum of one
//! per tile establish that the maximum is attained. Monotone FP32 RNE then
//! maps the integer maximum to the same magnitude as the original guard.
//!
//! Each slice reserves independent masks. Its input claim is opened against
//! the existing BR14 commitment. Its auxiliary columns and remaining masked
//! claims use a separate hiding commitment pair, with a transcript tied to
//! both roots, the step context and the slice number.

use crate::fasr_next::c2p_verify::v4::PeOptsEx;
use crate::fasr_next::c2p_verify::verify::{
    FIELD_GF3, MODE_H1K3E, SETTLED, verify_head_bwd_opening,
};
use crate::fasr_next::field::{B, P};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{Rd, encode_zc, read_zc};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::Refused;
use crate::skel::v4v::{V4Site, bwd::home_term};
use crate::tv::b3_gemm_ver::BR14_PAD_START;
use crate::tv::b3_interlayer_handoff::INTERLAYER_LIMIT;
use crate::tv::f8_contract::ORACLE_BR14;
use crate::tv::head_bwd_oracle::{HEAD_DATA_CEIL, ORACLE_HEAD_BWD, ORACLE_HEAD_MASK};
use crate::tv::m1_bwd_chain::head_b3::{head_b3_c2p, head_b3_gf};
use ark_ff::{Field, One};

use super::{
    CLAMP_BINADES_PER_OP, DLOGITS_LOG_LEN, DLOGITS_RAW_MAX, DLOGITS_RAW_MIN, DLOGITS_VOCAB,
    operand, upper_magnitude,
};
use crate::tv::deg5_zc::{
    AtomSpec, Gate, MaskPlan, ZcBind, ZcOut, ZcProof, ZcStatement, verify_deg5_zc,
};
use crate::tv::scale_a17_ref::TILE;

const TILE_BITS: u32 = TILE.ilog2();
const CENTER_MAX: u64 = (P - 1) / 2;
const RANGE_BITS: usize = 63;
const TRITS: usize = 40;
const TRIT_LIMIT: u128 = 3u128.pow(TRITS as u32) - 1;
const INPUT: usize = 0;
const SIGN: usize = 1;
const MAGNITUDE: usize = 2;
const GAP: usize = 3;
const SELECTOR: usize = 4;
const BITS_START: usize = 5;
const MAXIMUM: usize = BITS_START + 4 * TRITS;
const A17_TILE_SUM_POINT: Tag = Tag::new(b"tv/dlogits-a17/tile-max-selector");
const A17_ROW_SUM_POINT: Tag = Tag::new(b"tv/dlogits-a17/row-max-selector");

const _: () = {
    assert!(TILE.is_power_of_two() && CENTER_MAX < 1 << RANGE_BITS);
    assert!(TRIT_LIMIT >= CENTER_MAX as u128 && TRIT_LIMIT < P as u128);
    assert!(2 * TRIT_LIMIT < CENTER_MAX as u128 + P as u128);
    assert!((CENTER_MAX as u128 + P as u128) > 2 * ((1u128 << RANGE_BITS) - 1));
};

/// The verifier-fixed element range and maximum relation for a dlogits slice.
struct A17TileMaxLayout {
    statement: ZcStatement,
    maximum: AtomSpec,
    selector: AtomSpec,
}

fn bounded(gates: &mut Vec<Gate>, idx: usize, bits_start: usize) {
    let mut value = Gate::new().term(E::one(), &[(idx, 1)]);
    let mut complement = Gate::new()
        .term(lift(B::from(CENTER_MAX)), &[])
        .term(-E::one(), &[(idx, 1)]);
    for b in 0..RANGE_BITS {
        let weight = lift(B::from(1u64 << b));
        let low = bits_start + b;
        let high = bits_start + RANGE_BITS + b;
        gates.extend([Gate::bit(low), Gate::bit(high)]);
        value = value.term(-weight, &[(low, 1)]);
        complement = complement.term(-weight, &[(high, 1)]);
    }
    gates.extend([value, complement]);
}

fn bounded_trits(gates: &mut Vec<Gate>, idx: usize, start: usize) {
    let mut value = Gate::new().term(E::one(), &[(idx, 1)]);
    let mut complement = Gate::new()
        .term(lift(B::from(CENTER_MAX)), &[])
        .term(-E::one(), &[(idx, 1)]);
    for i in 0..TRITS {
        let weight = lift(B::from(3u64.pow(i as u32)));
        let low = start + i;
        let high = start + TRITS + i;
        for digit in [low, high] {
            // digit * (digit - 1) * (digit - 2).
            gates.push(
                Gate::new()
                    .term(E::one(), &[(digit, 3)])
                    .term(-scalar(3), &[(digit, 2)])
                    .term(scalar(2), &[(digit, 1)]),
            );
        }
        value = value.term(-weight, &[(low, 1)]);
        complement = complement.term(-weight, &[(high, 1)]);
    }
    gates.extend([value, complement]);
}

impl A17TileMaxLayout {
    /// Use the verifier's input location and the start of a dedicated
    /// auxiliary region for witness words and masks. The input's low seven
    /// coordinates index elements within the guard's 128-wide vocabulary tile.
    fn new(input: AtomSpec, auxiliary_oracle: u32, base: u64) -> Result<Self, String> {
        if !(TILE_BITS..=DLOGITS_LOG_LEN).contains(&input.log_size) {
            return Err("dlogits A17 tile maximum: unexpected input dimension".into());
        }
        let cells = 1u64 << input.log_size;
        let mut atoms = vec![input];
        for i in 0..MAXIMUM - 1 {
            let at = base
                .checked_add(i as u64 * cells)
                .ok_or("dlogits A17 columns overflow")?;
            atoms.push(AtomSpec::column(
                auxiliary_oracle,
                at,
                input.log_size as usize,
            ));
        }
        let at = base
            .checked_add((MAXIMUM - 1) as u64 * cells)
            .ok_or("dlogits A17 maximum offset overflow")?;
        let maximum = AtomSpec::top_slice(auxiliary_oracle, at, input.log_size - TILE_BITS);
        atoms.push(maximum);
        let selector = atoms[SELECTOR];

        let one = E::one();
        let mut gates = vec![
            Gate::bit(SIGN),
            Gate::bit(SELECTOR),
            Gate::new()
                .term(one, &[(INPUT, 1)])
                .term(-one, &[(MAGNITUDE, 1)])
                .term(one + one, &[(SIGN, 1), (MAGNITUDE, 1)]),
            Gate::new()
                .term(one, &[(MAXIMUM, 1)])
                .term(-one, &[(MAGNITUDE, 1)])
                .term(-one, &[(GAP, 1)]),
            Gate::new().term(one, &[(SELECTOR, 1), (GAP, 1)]),
        ];
        bounded_trits(&mut gates, MAGNITUDE, BITS_START);
        bounded_trits(&mut gates, GAP, BITS_START + 2 * TRITS);
        let mask_start = at
            .checked_add(1u64 << maximum.log_size)
            .ok_or("dlogits A17 mask offset overflow")?;
        // A round needs at most 32 mask cells and their alignment. Each
        // atom has one four-cell home after the round blocks.
        let mask_budget = 64 * u64::from(input.log_size) + 4 * (atoms.len() as u64 + 1);
        if mask_start.checked_add(mask_budget).is_none() {
            return Err("dlogits A17 mask region overflow".into());
        }
        let statement = ZcStatement::with_atoms(
            auxiliary_oracle,
            mask_start,
            input.log_size as usize,
            atoms,
            gates,
            MaskPlan::Last,
        )?;
        Ok(Self {
            statement,
            maximum,
            selector,
        })
    }

    fn statement(&self) -> &ZcStatement {
        &self.statement
    }

    /// This top-slice supplies one integer maximum per guard tile.
    fn maximum(&self) -> AtomSpec {
        self.maximum
    }

    /// Return the zero-check closings and the separate selector-sum claim.
    /// The verifier must authenticate both before relying on the maxima.
    fn verify<F: FsChain>(
        &self,
        chain: &mut F,
        proof: &ZcProof,
    ) -> Result<(ZcOut, LinClaim<E>), Refused> {
        let out = verify_deg5_zc(chain, &self.statement, proof)?;
        let sum = sum_one_per_block(
            chain,
            A17_TILE_SUM_POINT,
            self.selector,
            self.maximum.log_size,
        );
        Ok((out, sum))
    }
}

/// Exact scales for the same committed integer maxima used by the tile check.
/// The only additional public choice is the number of tiles in each token row.
struct A17ScaleLayout {
    statement: ZcStatement,
    row_log: u32,
}

const NZ: usize = 1;
const RAW: usize = 2;
const CLAMPED: usize = 3;
const LOWER_GAP: usize = 4;
const UPPER_GAP: usize = 5;
const ROW_SELECTOR: usize = 6;
const ROW_GAP: usize = 7;
const ABOVE_RAW: usize = 8;
const BELOW_PEAK: usize = 9;
const SCALE: usize = 10;
const EXP_START: usize = 11;
const EXP_COUNT: usize = (DLOGITS_RAW_MAX - DLOGITS_RAW_MIN + 1) as usize;
const LOWER_BITS: usize = EXP_START + EXP_COUNT;
const UPPER_BITS: usize = LOWER_BITS + 2 * RANGE_BITS;
const ROW_GAP_BITS: usize = UPPER_BITS + 2 * RANGE_BITS;
const ABOVE_BITS: usize = ROW_GAP_BITS + 6;
const BELOW_BITS: usize = ABOVE_BITS + 6;
const ROW_PEAK: usize = BELOW_BITS + 3;

fn scalar(n: i64) -> E {
    lift(crate::fasr_next::field::embed_i128(i128::from(n)))
}

fn small_range(gates: &mut Vec<Gate>, column: usize, start: usize, bits: usize) {
    let mut decompose = Gate::new().term(E::one(), &[(column, 1)]);
    for i in 0..bits {
        let bit = start + i;
        gates.push(Gate::bit(bit));
        decompose = decompose.term(-scalar(1 << i), &[(bit, 1)]);
    }
    gates.push(decompose);
}

impl A17ScaleLayout {
    fn new(maximum: AtomSpec, row_log: u32, base: u64) -> Result<Self, String> {
        if maximum.log_size < 2 || row_log >= maximum.log_size {
            return Err("exact A17 scale layout needs multiple tiles per row".into());
        }
        let oracle = maximum.oracle;
        let len = 1u64 << maximum.log_size;
        let mut place = base;
        let mut atoms = vec![maximum];
        for _ in 1..ROW_PEAK {
            atoms.push(AtomSpec::column(oracle, place, maximum.log_size as usize));
            place = place.checked_add(len).ok_or("exact A17 columns overflow")?;
        }
        atoms.push(AtomSpec::top_slice(oracle, place, row_log));
        place = place
            .checked_add(1u64 << row_log)
            .ok_or("exact A17 row peaks overflow")?;

        let mut choose = Gate::new().term(-E::one(), &[(NZ, 1)]);
        let mut raw = Gate::new().term(E::one(), &[(RAW, 1)]);
        let mut lower = Gate::new()
            .term(E::one(), &[(0, 1)])
            .term(-E::one(), &[(LOWER_GAP, 1)]);
        let mut upper = Gate::new()
            .term(E::one(), &[(0, 1)])
            .term(E::one(), &[(UPPER_GAP, 1)]);
        let mut gates = vec![Gate::bit(NZ), Gate::bit(ROW_SELECTOR)];
        for i in 0..EXP_COUNT {
            let col = EXP_START + i;
            let e = DLOGITS_RAW_MIN + i as i32;
            let lo = upper_magnitude(e - 1) + 1;
            let hi = upper_magnitude(e);
            choose = choose.term(E::one(), &[(col, 1)]);
            raw = raw.term(-scalar(i as i64), &[(col, 1)]);
            lower = lower.term(-lift(B::from(lo)), &[(col, 1)]);
            upper = upper.term(-lift(B::from(hi)), &[(col, 1)]);
            gates.push(Gate::bit(col));
        }
        gates.extend([choose, raw, lower, upper]);
        bounded(&mut gates, LOWER_GAP, LOWER_BITS);
        bounded(&mut gates, UPPER_GAP, UPPER_BITS);
        small_range(&mut gates, ROW_GAP, ROW_GAP_BITS, 6);
        small_range(&mut gates, ABOVE_RAW, ABOVE_BITS, 6);
        small_range(&mut gates, BELOW_PEAK, BELOW_BITS, 3);

        let one = E::one();
        // All raw indices are in [0, 63], with 0 for an inactive tile.
        // The Boolean selector's per-row cardinality fixes a tight maximum.
        gates.push(
            Gate::new()
                .term(one, &[(ROW_PEAK, 1)])
                .term(-one, &[(RAW, 1)])
                .term(-one, &[(ROW_GAP, 1)]),
        );
        gates.push(Gate::new().term(one, &[(ROW_SELECTOR, 1), (ROW_GAP, 1)]));

        // Both differences are nonnegative, and BELOW_PEAK cannot be 7.
        // One lower bound must be tight, pinning CLAMPED = max(raw, peak - 6).
        gates.push(
            Gate::new()
                .term(one, &[(CLAMPED, 1)])
                .term(-one, &[(RAW, 1)])
                .term(-one, &[(ABOVE_RAW, 1)]),
        );
        gates.push(
            Gate::new()
                .term(one, &[(ROW_PEAK, 1)])
                .term(-one, &[(CLAMPED, 1)])
                .term(-one, &[(BELOW_PEAK, 1)]),
        );
        gates.push(Gate::new().term(
            one,
            &[(BELOW_BITS, 1), (BELOW_BITS + 1, 1), (BELOW_BITS + 2, 1)],
        ));
        let spread = i64::from(CLAMP_BINADES_PER_OP);
        gates.push(
            Gate::new()
                .term(one, &[(ABOVE_RAW, 1), (BELOW_PEAK, 1)])
                .term(-scalar(spread), &[(ABOVE_RAW, 1)]),
        );
        gates.push(
            Gate::new()
                .term(one, &[(SCALE, 1)])
                .term(-one, &[(CLAMPED, 1), (NZ, 1)])
                .term(-scalar(i64::from(DLOGITS_RAW_MIN)), &[(NZ, 1)]),
        );
        let statement = ZcStatement::with_atoms(
            oracle,
            place,
            maximum.log_size as usize,
            atoms,
            gates,
            MaskPlan::Last,
        )?;
        Ok(Self { statement, row_log })
    }

    fn verify<F: FsChain>(
        &self,
        chain: &mut F,
        proof: &ZcProof,
    ) -> Result<(ZcOut, LinClaim<E>), Refused> {
        let out = verify_deg5_zc(chain, &self.statement, proof)?;
        let selector = self.statement.layout.atom_specs(self.statement.k)[ROW_SELECTOR];
        let sum = sum_one_per_block(chain, A17_ROW_SUM_POINT, selector, self.row_log);
        Ok((out, sum))
    }
}

/// Each Boolean-block sum is pinned to one. The two terms evaluate the
/// even and odd entries at the same point on the outer rows.
fn sum_one_per_block<F: FsChain>(
    chain: &mut F,
    tag: Tag,
    selector: AtomSpec,
    outer_log: u32,
) -> LinClaim<E> {
    let inner_log = selector.log_size - outer_log;
    let outer = challenges::<E, _>(chain, tag, outer_log as usize);
    let half = scalar(2).inverse().expect("the Goldilocks field is odd");
    let term = |first| {
        let mut point = vec![half; inner_log as usize];
        point[0] = first;
        point.extend_from_slice(&outer);
        LinTerm {
            oracle: selector.oracle,
            offset: selector.offset,
            log_size: selector.log_size,
            point,
            coef: scalar(1 << (inner_log - 1)),
        }
    };
    LinClaim {
        terms: vec![term(scalar(0)), term(E::one())],
        value: E::one(),
    }
    .canonical()
}

#[cfg(any(test, feature = "test-support"))]
fn pack_bits(rows: &mut [Vec<B>], r: usize, at: usize, bits: usize, word: u64) {
    for i in 0..bits {
        rows[at + i][r] = B::from((word >> i) & 1);
    }
}

#[cfg(any(test, feature = "test-support"))]
fn pack_bounded(rows: &mut [Vec<B>], r: usize, at: usize, word: u64) {
    pack_bits(rows, r, at, RANGE_BITS, word);
    pack_bits(rows, r, at + RANGE_BITS, RANGE_BITS, CENTER_MAX - word);
}

// Independent scale outputs from the reference on Rust FP32 conversion.
// The circuit gets its own exact-integer cutoff and row-max witnesses.
#[cfg(any(test, feature = "test-support"))]
fn scale_columns(layout: &A17ScaleLayout, maxima: &[u64], rounded_amax: &[u32]) -> Vec<Vec<B>> {
    use crate::fasr_next::field::embed_i128;
    use crate::tv::scale_a17_ref::compute_a17_row;

    let n = maxima.len();
    let tiles = 1 << (layout.statement.k - layout.row_log as usize);
    let mut cols = vec![vec![B::from(0u64); n]; layout.statement.nf];
    cols[0] = maxima.iter().copied().map(B::from).collect();
    let mut peaks = Vec::new();
    for (row, block) in rounded_amax.chunks_exact(tiles).enumerate() {
        let reference = compute_a17_row(block).unwrap();
        let peak = reference.e_max.unwrap_or(DLOGITS_RAW_MIN);
        peaks.push(B::from((peak - DLOGITS_RAW_MIN) as u64));
        let mut selected = false;
        for t in 0..tiles {
            let i = row * tiles + t;
            let mag = maxima[i];
            let nz = reference.nz[t] == 1;
            let e = if nz {
                reference.e_raw[t]
            } else {
                DLOGITS_RAW_MIN
            };
            let clamped = e.max(peak - CLAMP_BINADES_PER_OP);
            if nz {
                assert_eq!(reference.e_clamped[t], clamped);
                cols[EXP_START + (e - DLOGITS_RAW_MIN) as usize][i] = B::from(1u64);
            } else {
                assert_eq!(reference.e_clamped[t], 0);
            }
            let lo = if nz { upper_magnitude(e - 1) + 1 } else { 0 };
            let hi = if nz { upper_magnitude(e) } else { 0 };
            for (col, word) in [
                (NZ, u64::from(nz)),
                (RAW, (e - DLOGITS_RAW_MIN) as u64),
                (CLAMPED, (clamped - DLOGITS_RAW_MIN) as u64),
                (LOWER_GAP, mag - lo),
                (UPPER_GAP, hi - mag),
                (ROW_SELECTOR, u64::from(!selected && e == peak)),
                (ROW_GAP, (peak - e) as u64),
                (ABOVE_RAW, (clamped - e) as u64),
                (BELOW_PEAK, (peak - clamped) as u64),
            ] {
                cols[col][i] = B::from(word);
            }
            selected |= e == peak;
            cols[SCALE][i] = embed_i128(i128::from(reference.e_clamped[t]));
            pack_bounded(&mut cols, i, LOWER_BITS, mag - lo);
            pack_bounded(&mut cols, i, UPPER_BITS, hi - mag);
            pack_bits(&mut cols, i, ROW_GAP_BITS, 6, (peak - e) as u64);
            pack_bits(&mut cols, i, ABOVE_BITS, 6, (clamped - e) as u64);
            pack_bits(&mut cols, i, BELOW_BITS, 3, (peak - clamped) as u64);
        }
        assert!(selected);
    }
    cols[ROW_PEAK] = peaks;
    cols
}

#[cfg(any(test, feature = "test-support"))]
fn pack_trits(rows: &mut [Vec<B>], r: usize, start: usize, word: u64) {
    for (offset, mut value) in [(0, word), (TRITS, CENTER_MAX - word)] {
        for digit in &mut rows[start + offset..start + offset + TRITS] {
            digit[r] = B::from(value % 3);
            value /= 3;
        }
    }
}

pub const A17_SLICE_LOG: u32 = 18;
pub const A17_SLICES: usize = 1 << (DLOGITS_LOG_LEN - A17_SLICE_LOG);
pub const A17_END_HOME_BASE: u64 = INTERLAYER_LIMIT;
pub const A17_END_HOME_LIMIT: u64 = A17_END_HOME_BASE + 4 * A17_SLICES as u64;
pub const GNF_A17_LOG_LEN: u32 = 16;
pub const GNF_A17_SOURCE: u64 = crate::tv::b3_gradient_bridge::FLOOR_BR14_BASE + (1 << 19);
pub const GNF_A17_HOME: u64 = GNF_A17_SOURCE + (1 << GNF_A17_LOG_LEN);
pub const GNF_A17_END: u64 = GNF_A17_HOME + 4;
pub const GNF_B2_UNIT: &str = "head_batch_dnorm_final";

const _: () = {
    assert!((1 << A17_SLICE_LOG) % DLOGITS_VOCAB == 0);
    assert!(A17_END_HOME_BASE % 4 == 0 && A17_END_HOME_LIMIT <= BR14_PAD_START);
    assert!(GNF_A17_SOURCE % (1 << GNF_A17_LOG_LEN) == 0);
    assert!(crate::tv::b3_gradient_bridge::HEAD_GRADIENT_BR14_LIMIT <= GNF_A17_SOURCE);
    // Reserve space below the preceding interlayer activity cells as well.
    assert!(GNF_A17_END <= crate::tv::b3_interlayer_handoff::INTERLAYER_BASE - (1 << 16));
};

fn a17_refused(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano exact dlogits A17: {}", why.into()),
    }
}

/// Four verifier-sized slices, each containing complete 4096-token rows.
pub fn a17_layouts(
    shape: (u32, u32, u32),
    opts: PeOptsEx,
) -> Result<[A17SliceLayout; A17_SLICES], Refused> {
    let source = operand(shape, opts)?;
    let rows_log = A17_SLICE_LOG - DLOGITS_VOCAB.ilog2();
    (0..A17_SLICES)
        .map(|i| {
            let offset = source.offset + ((i as u64) << A17_SLICE_LOG);
            let source = AtomSpec::column(ORACLE_BR14, offset, A17_SLICE_LOG as usize);
            A17SliceLayout::new(source, rows_log, i).map_err(a17_refused)
        })
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| a17_refused("invalid slice count"))
}

/// The exact-field gradient of the final normalized hidden state, before the
/// RMSNorm backward pass. Rows are tokens, columns are hidden channels, and
/// each row has two consecutive 128-channel tiles. The B.3 HN1 tensor is a
/// distinct, normalized integer relation and cannot stand in for this source.
pub fn gnf_a17_layout(shape: (u32, u32, u32), opts: PeOptsEx) -> Result<A17SliceLayout, Refused> {
    operand(shape, opts)?;
    let source = AtomSpec::column(ORACLE_BR14, GNF_A17_SOURCE, GNF_A17_LOG_LEN as usize);
    A17SliceLayout::new_with_domain(source, 8, 0, GNF_A17_HOME, b"tv/gnf-a17-exact-v1")
        .map_err(|why| Refused {
            site: V4Site::Input,
            why: format!("Nano exact GNF A17: {why}"),
        })
}

/// Open the same masked value as the B.2 graph final that supplies the
/// transposed head GEMM. The proof reuses its existing mask and point.
pub fn gnf_source_claim(
    point: &[E],
    kappa: E,
    value: E,
    home: u64,
) -> Result<LinClaim<E>, Refused> {
    if point.len() != GNF_A17_LOG_LEN as usize {
        return Err(Refused {
            site: V4Site::Input,
            why: "Nano exact GNF A17: unexpected B.2 gradient point".into(),
        });
    }
    Ok(LinClaim {
        terms: vec![
            LinTerm {
                oracle: ORACLE_BR14,
                offset: GNF_A17_SOURCE,
                log_size: GNF_A17_LOG_LEN,
                point: point.to_vec(),
                coef: E::one(),
            },
            home_term(ORACLE_BR14, home, kappa)?,
        ],
        value,
    }
    .canonical())
}

pub struct A17SliceLayout {
    pub source: AtomSpec,
    pub end_home: u64,
    index: usize,
    domain: &'static [u8],
    maxima: A17TileMaxLayout,
    scales: A17ScaleLayout,
}

impl A17SliceLayout {
    fn new(source: AtomSpec, rows_log: u32, index: usize) -> Result<Self, String> {
        Self::new_with_domain(
            source,
            rows_log,
            index,
            A17_END_HOME_BASE + 4 * index as u64,
            b"tv/dlogits-a17-exact-v1",
        )
    }

    fn new_with_domain(
        source: AtomSpec,
        rows_log: u32,
        index: usize,
        end_home: u64,
        domain: &'static [u8],
    ) -> Result<Self, String> {
        let mut maxima = A17TileMaxLayout::new(source, ORACLE_HEAD_BWD, 0)?;
        let scales_base = (maxima
            .statement
            .layout
            .homes
            .last()
            .ok_or("missing tile mask")?
            + 4)
        .next_multiple_of(1 << maxima.maximum().log_size);
        let mut scales = A17ScaleLayout::new(maxima.maximum(), rows_log, scales_base)?;
        maxima.statement.bind = ZcBind::Kc2;
        scales.statement.bind = ZcBind::Kc2;
        if scales
            .statement
            .layout
            .homes
            .last()
            .ok_or("missing scale mask")?
            + 4
            > HEAD_DATA_CEIL
        {
            return Err("auxiliary columns overlap the C2 hiding pad".into());
        }
        Ok(Self {
            source,
            end_home,
            index,
            domain,
            maxima,
            scales,
        })
    }

    pub fn statements(&self) -> [&ZcStatement; 2] {
        [self.maxima.statement(), &self.scales.statement]
    }

    /// This application reuses the head C2 opening geometry with independently
    /// seeded commitments and a distinct Fiat-Shamir domain.
    pub fn chain(&self, context: &[u8; 32], br14: &[u8; 32], roots: &[[u8; 32]; 2]) -> Blake3Chain {
        let mut chain = Blake3Chain::new(self.domain, MODE_H1K3E, FIELD_GF3, context);
        chain.absorb(
            Tag::new(b"tv/dlogits-a17/slice"),
            &(self.index as u32).to_le_bytes(),
        );
        chain.absorb(Tag::new(b"tv/dlogits-a17/br14"), br14);
        for root in roots {
            chain.absorb(Tag::new(b"tv/dlogits-a17/aux-root"), root);
        }
        chain
    }

    /// The ZC proof's first final is the masked BR14 operand evaluation.
    /// Place that atom's mask home on BR14 along with the operand. The other
    /// atom homes and all round-mask blocks stay on the auxiliary commitment.
    pub fn check_maxima(
        &self,
        chain: &mut impl FsChain,
        proof: &ZcProof,
    ) -> Result<(LinClaim<E>, Vec<LinClaim<E>>), Refused> {
        let (mut out, sum) = self.maxima.verify(chain, proof)?;
        let masked = out.atom_claims.remove(INPUT);
        let source = masked
            .terms
            .into_iter()
            .find(|term| term.oracle == ORACLE_BR14)
            .ok_or_else(|| a17_refused("missing source closure"))?;
        let end = LinClaim {
            terms: vec![
                source,
                home_term(
                    ORACLE_BR14,
                    self.end_home,
                    out.kappas[out.plan.group_of[INPUT]],
                )?,
            ],
            value: masked.value,
        }
        .canonical();
        let mut aux = out.atom_claims;
        aux.extend([out.sigma_claim, sum]);
        Ok((end, aux))
    }

    pub fn check_scales(
        &self,
        chain: &mut impl FsChain,
        proof: &ZcProof,
    ) -> Result<Vec<LinClaim<E>>, Refused> {
        let (out, sum) = self.scales.verify(chain, proof)?;
        let mut aux = out.atom_claims;
        aux.extend([out.sigma_claim, sum]);
        Ok(aux)
    }
}

const A17_WIRE_MAGIC: &[u8; 8] = b"TVA17DL1";
const GNF_A17_WIRE_MAGIC: &[u8; 8] = b"TVA17GN1";

pub struct A17SliceProof {
    pub roots: [[u8; 32]; 2],
    pub maxima: ZcProof,
    pub scales: ZcProof,
    pub opening: Vec<u8>,
}

pub struct A17Proof(pub [A17SliceProof; A17_SLICES]);

impl A17SliceProof {
    fn append(&self, out: &mut Vec<u8>) -> Result<(), String> {
        for root in &self.roots {
            out.extend_from_slice(root);
        }
        out.extend_from_slice(&encode_zc(&self.maxima));
        out.extend_from_slice(&encode_zc(&self.scales));
        let n = u32::try_from(self.opening.len()).map_err(|_| "A17 opening is too large")?;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&self.opening);
        Ok(())
    }

    fn read(rd: &mut Rd<'_>) -> Option<Self> {
        let roots = [rd.take(32)?.try_into().ok()?, rd.take(32)?.try_into().ok()?];
        let maxima = read_zc(rd)?;
        let scales = read_zc(rd)?;
        let n = rd.u32()? as usize;
        let opening = rd.take(n)?.to_vec();
        Some(Self {
            roots,
            maxima,
            scales,
            opening,
        })
    }
}

impl A17Proof {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = A17_WIRE_MAGIC.to_vec();
        for slice in &self.0 {
            slice.append(&mut out)?;
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Refused> {
        let mut rd = Rd::new(bytes);
        if rd.take(8) != Some(&A17_WIRE_MAGIC[..]) {
            return Err(a17_refused("unexpected A17 version"));
        }
        let slices = (0..A17_SLICES)
            .map(|_| A17SliceProof::read(&mut rd).ok_or_else(|| a17_refused("invalid slice proof")))
            .collect::<Result<Vec<_>, _>>()?;
        if !rd.done() {
            return Err(a17_refused("trailing A17 bytes"));
        }
        Ok(Self(
            slices
                .try_into()
                .map_err(|_| a17_refused("invalid slice count"))?,
        ))
    }
}

pub struct GnfA17Proof(pub A17SliceProof);

impl GnfA17Proof {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = GNF_A17_WIRE_MAGIC.to_vec();
        self.0.append(&mut out)?;
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Refused> {
        let refused = |why: &str| Refused {
            site: V4Site::Input,
            why: format!("Nano exact GNF A17: {why}"),
        };
        let mut rd = Rd::new(bytes);
        if rd.take(8) != Some(&GNF_A17_WIRE_MAGIC[..]) {
            return Err(refused("unexpected A17 version"));
        }
        let proof = A17SliceProof::read(&mut rd).ok_or_else(|| refused("invalid slice proof"))?;
        if !rd.done() {
            return Err(refused("trailing A17 bytes"));
        }
        Ok(Self(proof))
    }
}

fn verify_slice(
    layout: &A17SliceLayout,
    context: &[u8; 32],
    br14: &[u8; 32],
    slice: &A17SliceProof,
) -> Result<LinClaim<E>, Refused> {
    let mut chain = layout.chain(context, br14, &slice.roots);
    let (end, mut aux) = layout.check_maxima(&mut chain, &slice.maxima)?;
    aux.extend(layout.check_scales(&mut chain, &slice.scales)?);
    let lin = aux.iter().map(head_b3_gf).collect::<Result<Vec<_>, _>>()?;
    let (statement, commitments) = head_b3_c2p(&slice.roots);
    let pins = [
        (ORACLE_HEAD_BWD, slice.roots[0]),
        (ORACLE_HEAD_MASK, slice.roots[1]),
    ];
    verify_head_bwd_opening(
        &mut chain,
        &statement,
        &SETTLED,
        &commitments,
        &[vec![], vec![]],
        &lin,
        &pins,
        &slice.opening,
    )
    .map_err(|e| Refused {
        site: V4Site::Input,
        why: format!(
            "{} slice {} auxiliary opening: {e:?}",
            String::from_utf8_lossy(layout.domain),
            layout.index
        ),
    })?;
    Ok(end)
}

/// This closure must be opened alongside the B.2 dnorm-final gradient
/// binding in the enclosing O_end. Checking these auxiliary roots alone
/// says nothing about which gradient the training recipe computed.
pub fn verify_exact_gnf_scales(
    shape: (u32, u32, u32),
    opts: PeOptsEx,
    context: &[u8; 32],
    br14: &[u8; 32],
    proof: &GnfA17Proof,
) -> Result<LinClaim<E>, Refused> {
    verify_slice(&gnf_a17_layout(shape, opts)?, context, br14, &proof.0)
}

/// Verify the independent auxiliary openings and return the four mandatory
/// BR14 closures. The caller must verify all four in the enclosing O_end
/// opening before reporting exact scale selection.
pub fn verify_exact_scales(
    shape: (u32, u32, u32),
    opts: PeOptsEx,
    context: &[u8; 32],
    br14: &[u8; 32],
    proof: &A17Proof,
) -> Result<[LinClaim<E>; A17_SLICES], Refused> {
    a17_layouts(shape, opts)?
        .iter()
        .zip(&proof.0)
        .map(|(layout, slice)| verify_slice(layout, context, br14, slice))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| a17_refused("invalid verified slice count"))
}

#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::*;
    use crate::fasr_next::field::canon;
    use crate::tv::deg5_zc::prover::ZcMasks;
    use crate::wipe::{SecretVec, scrub_vec};

    struct Columns(Vec<Vec<B>>);

    impl Drop for Columns {
        fn drop(&mut self) {
            for col in &mut self.0 {
                scrub_vec(col);
            }
        }
    }

    /// Build one slice from canonical BR14 cells and call the writer once
    /// per committed auxiliary region. The source and its home are on BR14.
    pub fn write_auxiliary_cells(
        layout: &A17SliceLayout,
        input: &[B],
        masks: &[ZcMasks; 2],
        mut write: impl FnMut(u64, &[B]) -> Result<(), String>,
    ) -> Result<(), String> {
        if input.len() != 1 << layout.source.log_size {
            return Err("A17 witness is missing BR14 operand words".into());
        }
        let len = input.len();
        let zero = B::from(0u64);
        let maximum = layout.maxima.maximum();
        let mut cols = Columns(
            (0..MAXIMUM)
                .map(|i| {
                    if i == INPUT {
                        Vec::new()
                    } else {
                        vec![zero; len]
                    }
                })
                .collect(),
        );
        let mut maxima = SecretVec::new(Vec::with_capacity(len / TILE));
        let mut rounded = SecretVec::new(Vec::with_capacity(len / TILE));
        for (tile, words) in input.chunks_exact(TILE).enumerate() {
            let center = |word| {
                let value = canon(word);
                if value <= CENTER_MAX {
                    (false, value)
                } else {
                    (true, P - value)
                }
            };
            let max = words
                .iter()
                .map(|&x| center(x).1)
                .max()
                .ok_or("empty A17 tile")?;
            let mut picked = false;
            for (i, &word) in words.iter().enumerate() {
                let r = tile * TILE + i;
                let (sign, magnitude) = center(word);
                let gap = max - magnitude;
                cols.0[SIGN][r] = B::from(u64::from(sign));
                cols.0[MAGNITUDE][r] = B::from(magnitude);
                cols.0[GAP][r] = B::from(gap);
                cols.0[SELECTOR][r] = B::from(u64::from(gap == 0 && !picked));
                picked |= gap == 0;
                pack_trits(&mut cols.0, r, BITS_START, magnitude);
                pack_trits(&mut cols.0, r, BITS_START + 2 * TRITS, gap);
            }
            maxima.push(max);
            rounded.push((max as f32).to_bits());
        }
        let statements = layout.statements();
        let specs = statements[0].layout.atom_specs(statements[0].k);
        for (col, spec) in cols.0.iter().zip(&specs).skip(1) {
            write(spec.offset, col)?;
        }
        drop(cols);
        let scales = Columns(scale_columns(&layout.scales, &maxima, &rounded));
        for (col, spec) in scales
            .0
            .iter()
            .zip(statements[1].layout.atom_specs(statements[1].k))
        {
            write(spec.offset, col)?;
        }
        debug_assert_eq!(maximum, specs[MAXIMUM]);
        for (i, (st, mask)) in statements.into_iter().zip(masks).enumerate() {
            for (&offset, words) in st.layout.blocks.iter().zip(&mask.blocks) {
                write(offset, words)?;
            }
            for (atom, (&offset, words)) in st.layout.homes.iter().zip(&mask.homes).enumerate() {
                if i != 0 || atom != INPUT {
                    write(offset, words)?;
                }
            }
        }
        Ok(())
    }

    /// The CUDA ZC layout reads all home groups from one scratch buffer.
    /// The first group's bytes are uploaded for proving only after committing
    /// the auxiliary columns. Its cryptographic opening remains on BR14.
    pub fn scratch_home(layout: &A17SliceLayout) -> u64 {
        layout.maxima.statement.layout.homes[INPUT]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
    use crate::fasr_next::field::{canon, embed_i128};
    use crate::fasr_next::msc::eval_term;
    use crate::tv::deg5_zc::prover::{
        OpenedAll, ZcMasks, check_closings, oracle_cell_map, prove_deg5_zc,
    };
    use crate::tv::scale_a17_ref::tile_amax_bits;

    // 0 <= every magnitude <= CENTER_MAX. Use ties at the end of nonzero
    // tiles and sign changes so the lookup must use centered field values.
    fn element_columns(max_layout: &A17TileMaxLayout, maxima: &[u64]) -> (Vec<Vec<B>>, Vec<u32>) {
        let n = maxima.len() * TILE;
        let mut cols = vec![vec![B::from(0u64); n]; max_layout.statement().nf];
        let mut words = Vec::with_capacity(n);
        for (t, &max) in maxima.iter().enumerate() {
            for i in 0..TILE {
                let r = t * TILE + i;
                let mag = if i >= TILE - 2 {
                    max
                } else {
                    max.min(i as u64)
                };
                let sign = i % 2 != 0;
                let signed = if sign {
                    -i128::from(mag)
                } else {
                    i128::from(mag)
                };
                let gap = max - mag;
                let first_max = max.min((TILE - 2) as u64) as usize;
                cols[INPUT][r] = embed_i128(signed);
                cols[SIGN][r] = B::from(u64::from(sign));
                cols[MAGNITUDE][r] = B::from(mag);
                cols[GAP][r] = B::from(gap);
                cols[SELECTOR][r] = B::from(u64::from(i == first_max));
                pack_trits(&mut cols, r, BITS_START, mag);
                pack_trits(&mut cols, r, BITS_START + 2 * TRITS, gap);
                words.push((signed as f32).to_bits());
            }
        }
        cols[MAXIMUM] = maxima.iter().copied().map(B::from).collect();
        (cols, words)
    }

    #[test]
    fn production_slices_cover_the_canonical_operand_and_use_distinct_br14_homes() {
        use crate::fasr_next::c2p_verify::v4::PeOpts;

        let shape = (1, 256, 8);
        let slot = operand(shape, PeOpts::M1_BWD_CHAIN).unwrap();
        let layouts = a17_layouts(shape, PeOpts::M1_BWD_CHAIN).unwrap();
        let cells = 1u64 << A17_SLICE_LOG;
        assert_eq!(A17_SLICES as u64 * cells, 1 << slot.log_size);
        for (i, layout) in layouts.iter().enumerate() {
            assert_eq!(
                layout.source,
                AtomSpec::column(
                    ORACLE_BR14,
                    slot.offset + i as u64 * cells,
                    A17_SLICE_LOG as usize
                )
            );
            assert_eq!(layout.end_home, A17_END_HOME_BASE + 4 * i as u64);
            assert_eq!(layout.scales.row_log, 6);
            for st in layout.statements() {
                assert_eq!(st.bind, ZcBind::Kc2);
                assert!(st.resolve().unwrap().max_degree() <= 7);
                assert!(st.layout.homes.last().unwrap() + 4 <= HEAD_DATA_CEIL);
            }
        }
    }

    #[test]
    fn gnf_layout_covers_two_hidden_channel_tiles_per_token() {
        use crate::fasr_next::c2p_verify::v4::PeOpts;

        let layout = gnf_a17_layout((1, 256, 8), PeOpts::M1_BWD_CHAIN).unwrap();
        assert_eq!(layout.source, AtomSpec::column(ORACLE_BR14, GNF_A17_SOURCE, 16));
        assert_eq!(layout.maxima.maximum.log_size, 9);
        assert_eq!(layout.scales.row_log, 8);
        assert_eq!(layout.end_home, GNF_A17_HOME);
        assert!(gnf_a17_layout((1, 512, 8), PeOpts::M1_BWD_CHAIN).is_err());
        let point = vec![E::from(5u64); GNF_A17_LOG_LEN as usize];
        let graph_home = 1 << 23;
        let value = E::from(7u64);
        let opening = gnf_source_claim(&point, E::one(), value, graph_home).unwrap();
        assert_eq!(opening.value, value);
        assert!(opening.terms.iter().any(|term| {
            term.oracle == layout.source.oracle && term.offset == layout.source.offset
                && term.log_size == layout.source.log_size && term.point == point
        }));
        assert!(opening.terms.iter().any(|term| term.offset == graph_home));
        assert!(gnf_source_claim(&point[..15], E::one(), value, graph_home).is_err());
        for statement in layout.statements() {
            assert_eq!(statement.bind, ZcBind::Kc2);
            assert!(statement.resolve().unwrap().max_degree() <= 7);
        }
    }

    #[test]
    fn production_slice_opens_hiding_auxiliary_and_br14_commitments() {
        let source = AtomSpec::column(ORACLE_BR14, 0, 9);
        let mut layout = A17SliceLayout::new(source, 0, 0).unwrap();
        layout.end_home = 1 << source.log_size;
        prove_slice_fixture(layout);
    }

    #[test]
    fn gnf_slice_opens_hiding_auxiliary_and_br14_commitments() {
        let source = AtomSpec::column(ORACLE_BR14, 0, 9);
        let layout = A17SliceLayout::new_with_domain(
            source, 1, 0, 1 << source.log_size, b"tv/gnf-a17-exact-v1",
        )
        .unwrap();
        prove_slice_fixture(layout);
    }

    fn prove_slice_fixture(layout: A17SliceLayout) {
        use crate::fasr_next::msc::check_rows;
        use crate::tv::b3_gemm_ver::CellRegions;

        let source = layout.source;
        let originals = [CENTER_MAX, 0, 133, upper_magnitude(18) + 1];
        let (elements, _) = element_columns(&layout.maxima, &originals);
        let input = &elements[0];
        let [max, scale] = layout.statements();
        let mut nonce = 17u64;
        let mut masks = |st: &ZcStatement| {
            ZcMasks::from_fn(&st.resolve().unwrap(), st.nf, || {
                nonce = nonce.wrapping_mul(0xd134_2543_de82_ef95).wrapping_add(1);
                B::from(nonce)
            })
            .unwrap()
        };
        let masks = [masks(max), masks(scale)];
        let mut cells = CellRegions(vec![
            (ORACLE_BR14, source.offset, input.to_vec()),
            (ORACLE_BR14, layout.end_home, masks[0].homes[0].to_vec()),
        ]);
        super::prover::write_auxiliary_cells(&layout, input, &masks, |at, data| {
            cells.0.push((ORACLE_HEAD_BWD, at, data.to_vec()));
            Ok(())
        })
        .unwrap();
        assert!(!cells.0.iter().any(|(oracle, at, _)| {
            *oracle == ORACLE_HEAD_BWD && *at == super::prover::scratch_home(&layout)
        }));
        let zc_cols = |st: &ZcStatement| {
            st.layout
                .atom_specs(st.k)
                .iter()
                .map(|spec| {
                    let col = cells
                        .0
                        .iter()
                        .find(|(o, at, _)| *o == spec.oracle && *at == spec.offset)
                        .unwrap();
                    col.2.clone()
                })
                .collect::<Vec<_>>()
        };
        use crate::fasr_next::c2p_verify::gf::{E as Gf, F};
        use crate::fasr_next::c2p_verify::prover::{
            self as c2, Cheat, ClaimIn, CommitIn, LinTermIn, Order,
        };
        use crate::fasr_next::c2p_verify::verify::{
            END_LAYER_FIELD, HEAD_LAYER_FIELD, Params, Regime, Shape, Statement,
            verify_end_ext_kat, verify_head_bwd_opening_kat,
        };
        const PARAMS: Params = Params {
            rate0: 1,
            rate_tail: 2,
            fold: 4,
            final_log: 8,
            sec_bits: 16,
            ood: 0,
        };
        let commit = |oracle, layer, log_n, log_m| {
            let mut words = vec![F::ZERO; 1usize << log_n];
            for (id, at, data) in &cells.0 {
                if *id == oracle {
                    for (i, &word) in data.iter().enumerate() {
                        words[*at as usize + i] = F::from_canonical(canon(word)).unwrap();
                    }
                }
            }
            [CommitIn {
                oracle,
                layer,
                log_n,
                log_m,
                mode: MODE_H1K3E,
                cells: words,
            }]
        };
        let auxiliary = commit(ORACLE_HEAD_BWD, HEAD_LAYER_FIELD, 17, 4);
        let boundary = commit(ORACLE_BR14, END_LAYER_FIELD, 14, 1);
        let pre = |input: &[CommitIn], seed| {
            // Root creation does not depend on these two placeholder terms.
            let bootstrap = [vec![0, 1]
                .into_iter()
                .map(|offset| LinTermIn {
                    x: 0,
                    coef: Gf::ONE,
                    slot: ClaimIn {
                        offset,
                        log_size: 0,
                        point: vec![],
                    },
                })
                .collect()];
            c2::prove_prefix(
                &mut Blake3Chain::new(b"a17/seed-commit", MODE_H1K3E, FIELD_GF3, &[3; 32]),
                &PARAMS,
                input,
                &[vec![]],
                &bootstrap,
                seed,
                &Cheat::None,
            )
            .cs
        };
        let (seed_aux, seed_end) = ([73; 32], [81; 32]);
        let aux_roots = pre(&auxiliary, &seed_aux);
        let br14 = pre(&boundary, &seed_end)[0].root;
        let roots = [aux_roots[0].root, aux_roots[1].root];
        let context = [23; 32];
        let mut proving = layout.chain(&context, &br14, &roots);
        let mut checking = layout.chain(&context, &br14, &roots);
        let maxima = prove_deg5_zc(&mut proving, max, &zc_cols(max), &masks[0]).unwrap();
        let (end, mut aux) = layout.check_maxima(&mut checking, &maxima).unwrap();
        sum_one_per_block(
            &mut proving,
            A17_TILE_SUM_POINT,
            layout.maxima.selector,
            layout.maxima.maximum.log_size,
        );
        let scales = prove_deg5_zc(&mut proving, scale, &zc_cols(scale), &masks[1]).unwrap();
        aux.extend(layout.check_scales(&mut checking, &scales).unwrap());
        assert!(end.terms.iter().all(|t| t.oracle == ORACLE_BR14));
        assert!(
            aux.iter()
                .flat_map(|claim| &claim.terms)
                .all(|t| t.oracle == ORACLE_HEAD_BWD)
        );
        assert!(check_rows(&cells, std::slice::from_ref(&end)).is_some());
        assert!(check_rows(&cells, &aux).is_some());

        let prove_opening =
            |chain: &Blake3Chain, input: &[CommitIn], claims: &[LinClaim<E>], seed| {
                let wire_claims = claims
                    .iter()
                    .map(head_b3_gf)
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                let terms = wire_claims
                    .iter()
                    .map(|claim| {
                        claim
                            .terms
                            .iter()
                            .map(|term| LinTermIn {
                                x: 0,
                                slot: ClaimIn {
                                    offset: term.offset,
                                    log_size: term.log_size,
                                    point: term.point.clone(),
                                },
                                coef: term.coef,
                            })
                            .collect()
                    })
                    .collect::<Vec<_>>();
                let proof = c2::prove_end(
                    &mut chain.clone(),
                    &PARAMS,
                    input,
                    &[vec![]],
                    &terms,
                    seed,
                    Order::Whir,
                    Cheat::None,
                );
                let statement = Statement {
                    field_id: FIELD_GF3,
                    regime: Regime::Unique,
                    params: PARAMS,
                    mode: MODE_H1K3E,
                    layer: input[0].layer,
                    shapes: proof
                        .cs
                        .iter()
                        .map(|c| Shape {
                            oracle: c.oracle,
                            log_n: c.log_n,
                            log_m: c.log_m,
                        })
                        .collect(),
                };
                (statement, proof, wire_claims)
            };
        let (aux_statement, aux_proof, aux_claims) =
            prove_opening(&checking, &auxiliary, &aux, &seed_aux);
        verify_head_bwd_opening_kat(
            &mut checking,
            &aux_statement,
            &PARAMS,
            &aux_proof.cs,
            &aux_proof.claims,
            &aux_claims,
            &[(ORACLE_HEAD_BWD, roots[0]), (ORACLE_HEAD_MASK, roots[1])],
            &aux_proof.proof,
        )
        .unwrap();
        let wire = GnfA17Proof(A17SliceProof {
            roots,
            maxima,
            scales,
            opening: aux_proof.proof,
        });
        let encoded = wire.encode().unwrap();
        assert!(A17Proof::decode(&encoded).is_err());
        assert_eq!(GnfA17Proof::decode(&encoded).unwrap().encode().unwrap(), encoded);
        let mut proof_end =
            Blake3Chain::new(b"a17/source-commitment", MODE_H1K3E, FIELD_GF3, &context);
        let (statement, proof, claims) = prove_opening(&proof_end, &boundary, &[end], &seed_end);
        verify_end_ext_kat(
            &mut proof_end,
            &statement,
            &PARAMS,
            &proof.cs,
            &proof.claims,
            &claims,
            &[(ORACLE_BR14, br14)],
            &proof.proof,
        )
        .unwrap();
    }

    #[test]
    fn authenticated_tile_maxima_feed_exact_exponents_and_row_clamps() {
        let edge = upper_magnitude(18);
        // Exercise a zero tile, a large range across one row, equal maxima
        // inside a tile, a row of all zeroes, and the FP32 RNE threshold.
        let maxima = [0u64, CENTER_MAX, edge, edge + 1, 0, 0, 0, 0];
        let max_layout = A17TileMaxLayout::new(AtomSpec::column(6, 0, 10), 11, 0).unwrap();
        let max_statement = max_layout.statement();
        let scales_base = (max_statement.layout.homes.last().unwrap() + 4)
            .next_multiple_of(1 << max_layout.maximum().log_size);
        let scale_layout = A17ScaleLayout::new(max_layout.maximum(), 1, scales_base).unwrap();

        let (element, words) = element_columns(&max_layout, &maxima);
        let rounded_amax = tile_amax_bits(&words, 2, 4 * TILE, 1).unwrap();
        let scales = scale_columns(&scale_layout, &maxima, &rounded_amax);
        assert_eq!(rounded_amax[2], rounded_amax[3] - 1);
        assert_eq!(canon(scales[RAW][3]), canon(scales[RAW][2]) + 1);
        assert_eq!(canon(scales[SCALE][1]), DLOGITS_RAW_MAX as u64);
        assert_eq!(
            canon(scales[SCALE][2]),
            (DLOGITS_RAW_MAX - CLAMP_BINADES_PER_OP) as u64
        );
        assert_eq!(canon(scales[SCALE][4]), 0);

        let mut counter = 1024u64;
        let mut make_masks = |s: &ZcStatement| {
            let plan = s.resolve().unwrap();
            ZcMasks::from_fn(&plan, s.nf, || {
                counter = counter.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                B::from(counter)
            })
            .unwrap()
        };
        let max_masks = make_masks(max_statement);
        let scale_masks = make_masks(&scale_layout.statement);
        let mut opened = oracle_cell_map(max_statement, &element, &max_masks).unwrap();
        for (id, cells) in oracle_cell_map(&scale_layout.statement, &scales, &scale_masks).unwrap()
        {
            let (_, aux) = opened.iter_mut().find(|(i, _)| *i == id).unwrap();
            aux.resize(aux.len().max(cells.len()), B::from(0u64));
            for (a, b) in aux.iter_mut().zip(cells) {
                if b != B::from(0u64) {
                    assert!(*a == B::from(0u64) || *a == b);
                    *a = b;
                }
            }
        }
        let cells = OpenedAll { oracles: &opened };

        let mut base = Blake3Chain::new(b"test/dlogits-scale-v1", MODE_H1K3E, FIELD_GF3, &[0; 32]);
        for (oracle, words) in &opened {
            let mut hash = blake3::Hasher::new();
            hash.update(&oracle.to_le_bytes());
            for &word in words {
                hash.update(&canon(word).to_le_bytes());
            }
            base.absorb(
                Tag::new(b"test/reference-cells"),
                hash.finalize().as_bytes(),
            );
        }
        let mut prover = base.clone();
        let max_proof = prove_deg5_zc(&mut prover, max_statement, &element, &max_masks).unwrap();
        let (max, per_tile) = max_layout.verify(&mut base, &max_proof).unwrap();
        sum_one_per_block(
            &mut prover,
            A17_TILE_SUM_POINT,
            max_layout.selector,
            max_layout.maximum().log_size,
        );
        let scale_proof =
            prove_deg5_zc(&mut prover, &scale_layout.statement, &scales, &scale_masks).unwrap();
        let (scale, per_row) = scale_layout.verify(&mut base, &scale_proof).unwrap();
        assert_eq!(check_closings(&cells, &max).unwrap(), max_statement.nf + 1);
        assert_eq!(
            check_closings(&cells, &scale).unwrap(),
            scale_layout.statement.nf + 1
        );
        for sum in [per_tile, per_row] {
            assert_eq!(
                sum.terms
                    .iter()
                    .map(|t| eval_term(&cells, t).unwrap())
                    .sum::<E>(),
                sum.value
            );
        }
    }
}
