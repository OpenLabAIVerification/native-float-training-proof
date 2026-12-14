//! Exact B.3 Nano HN2 RMSNorm backward relation and its authenticated inputs.

use ark_ff::{Field, One, Zero};

use crate::fasr_next::block_rne_norm::NormCol;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{Rd, encode_zc, put_e, read_zc};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_gradient_bridge::GRADIENT_BR14_LIMIT;
use super::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement, verify_deg5_zc};
use super::f8_contract::ORACLE_BR14;
use super::head_bwd_oracle::{
    HEAD_DATA_CEIL, HEAD_RF_BASE, HEAD_RS_BASE, HeadArm, HeadSlot, OHeadBwdLayout, ORACLE_HEAD_BWD,
};

pub const HN2_HEAD_START: u64 = 62 << 20;
pub const HN2_HEAD_HOME: u64 = HEAD_RS_BASE + 1024;
pub const HN2_BR14_HOME: u64 = GRADIENT_BR14_LIMIT + 4;
pub const HN2_MASK_SPACE: u32 = 0x4233_4832;
const HN2_MASK_START: u64 = HN2_HEAD_HOME + 32;
const HN2_MASK_STRIDE: u64 = 1024;
const ROW_LOG: usize = 8;
const WORD_LOG: usize = 2 * ROW_LOG;
const WIDTH: u64 = 1 << ROW_LOG;
const K_RF: u32 = 14;
const QCAP_A: u64 = (1 << 24) - 2;

#[cfg(test)]
const _: () = {
    assert!(K_RF == crate::tv::bwd_e4m3_ref::K_RF);
    assert!(QCAP_A == crate::tv::bwd_e4m3_ref::QCAP_A);
};

fn refused(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano HN2 bridge: {}", why.into()),
    }
}

fn fe(x: i128) -> E {
    lift(embed_i128(x))
}

fn term(a: AtomSpec, point: &[E], coef: E) -> LinTerm<E> {
    LinTerm {
        oracle: a.oracle,
        offset: a.offset,
        log_size: a.log_size,
        point: point.to_vec(),
        coef,
    }
}

struct Columns(u64);

impl Columns {
    fn take(&mut self, log: usize) -> AtomSpec {
        let n = 1 << log;
        self.0 = self.0.next_multiple_of(n);
        let out = AtomSpec::column(ORACLE_HEAD_BWD, self.0, log);
        self.0 += n;
        out
    }
}

/// Three masked checks over committed HN2 data. The order is elementwise
/// products, first RNE division (and the Q14 operand's range), second RNE.
pub struct Hn2Layout {
    pub statements: [ZcStatement; 3],
    q: AtomSpec,
    x_t: AtomSpec,
    n: AtomSpec,
    hn1_e: AtomSpec,
    hn1_nz: AtomSpec,
    hn2_e: AtomSpec,
    hn2_nz: AtomSpec,
    exponent_delta: i64,
    x: AtomSpec,
    m: AtomSpec,
    dot: AtomSpec,
    mean: AtomSpec,
    u: AtomSpec,
    coef: AtomSpec,
    rf: AtomSpec,
    rf_factor: E,
    frac: u32,
    steps: [Rnd; 2],
    u_range: Vec<AtomSpec>,
}

struct Rnd {
    odd: AtomSpec,
    r: Vec<AtomSpec>,
    s: Vec<AtomSpec>,
    qpos: Vec<AtomSpec>,
    qneg: Vec<AtomSpec>,
    sh: u32,
    cap: i128,
}

impl Rnd {
    fn new(cols: &mut Columns, sh: u32, cap: i128) -> Self {
        let odd = cols.take(ROW_LOG);
        let mut bits = |n| (0..n).map(|_| cols.take(ROW_LOG)).collect();
        let rem = sh + 1;
        let q = (cap as u128).ilog2() + 1;
        Self {
            odd,
            r: bits(rem),
            s: bits(rem),
            qpos: bits(q),
            qneg: bits(q),
            sh,
            cap,
        }
    }

    fn push_relation(
        &self,
        atoms: &mut Vec<AtomSpec>,
        gates: &mut Vec<Gate>,
        source: &[(usize, u32)],
        output: usize,
    ) {
        let odd = atoms.len();
        atoms.push(self.odd);
        gates.push(Gate::bit(odd));
        let r_start = atoms.len();
        let mut bits = |cols: &[AtomSpec], gate: Gate, sign: E| {
            cols.iter().enumerate().fold(gate, |g, (i, &spec)| {
                let a = atoms.len();
                atoms.push(spec);
                gates.push(Gate::bit(a));
                g.term(sign * fe(1i128 << i), &[(a, 1)])
            })
        };
        let half = 1i128 << (self.sh - 1);
        let div = 1i128 << self.sh;
        // source = 2^sh * quotient - 2^(sh-1) + parity + remainder.
        let r_eq = bits(
            &self.r,
            Gate::new()
                .term(E::one(), source)
                .term(-fe(div), &[(output, 1)])
                .term(fe(half), &[])
                .term(-E::one(), &[(odd, 1)]),
            -E::one(),
        );
        let bound = (0..self.r.len()).fold(
            Gate::new().term(fe(div), &[]).term(-fe(2), &[(odd, 1)]),
            |g, i| g.term(-fe(1i128 << i), &[(r_start + i, 1)]),
        );
        let s_eq = bits(&self.s, bound, -E::one());
        // Both halves bounded and nonnegative give the exact signed quotient
        // interval and authenticate its parity, including at either end.
        let q_lo = bits(
            &self.qpos,
            Gate::new()
                .term(fe(self.cap), &[])
                .term(E::one(), &[(output, 1)])
                .term(-E::one(), &[(odd, 1)]),
            -fe(2),
        );
        let q_hi = bits(
            &self.qneg,
            Gate::new()
                .term(fe(self.cap), &[])
                .term(-E::one(), &[(output, 1)])
                .term(-E::one(), &[(odd, 1)]),
            -fe(2),
        );
        gates.extend([r_eq, s_eq, q_lo, q_hi]);
    }
}

impl Hn2Layout {
    /// The caller derives the fraction exponents and the final row-scale
    /// slot from the verified forward statement/layout. BR14 stores integer
    /// mantissas at `final_rf_frac`, which HN2 reads on its Q14 grid.
    pub fn new(
        head: &OHeadBwdLayout,
        expected_f: u32,
        final_rf_frac: u32,
        forward_rf: AtomSpec,
    ) -> Result<Self, Refused> {
        if head.map.end() > HN2_HEAD_START
            || forward_rf.oracle != ORACLE_BR14
            || forward_rf.log_size != ROW_LOG as u32
            || final_rf_frac > expected_f
        {
            return Err(refused("invalid scratch slab or final row-scale source"));
        }
        let rf_factor = if final_rf_frac <= K_RF {
            E::from(2u64).pow([u64::from(K_RF - final_rf_frac)])
        } else {
            E::from(2u64)
                .pow([u64::from(final_rf_frac - K_RF)])
                .inverse()
                .ok_or_else(|| refused("invalid RF rescale power"))?
        };
        let frac = expected_f.min(12);
        if head.map.shapes.head_op_f != expected_f || frac < 5 {
            return Err(refused(
                "head F differs from the verified forward precision",
            ));
        }
        let norm = |arm, col, log| {
            head.map
                .spec(HeadSlot::Norm(arm, col))
                .filter(|a| a.oracle == ORACLE_HEAD_BWD && a.log_size == log)
                .ok_or_else(|| refused("missing canonical normalizer output"))
        };
        let q = norm(HeadArm::Hn1, NormCol::Q, WORD_LOG as u32)?;
        let x_t = norm(HeadArm::Hn0, NormCol::Q, WORD_LOG as u32)?;
        let hn1_e = norm(HeadArm::Hn1, NormCol::EBlk, 1)?;
        let hn1_nz = norm(HeadArm::Hn1, NormCol::BlkNz, 1)?;
        let n = head.inputs.norm_n[1];
        let (hn2_e, bias) =
            head.inputs.norm_e_in[1].ok_or_else(|| refused("missing HN2 exponents"))?;
        let hn2_nz = head.inputs.norm_rnz[1].ok_or_else(|| refused("missing HN2 active rows"))?;
        if n.oracle != ORACLE_HEAD_BWD
            || n.log_size != WORD_LOG as u32
            || [hn2_e, hn2_nz]
                .iter()
                .any(|a| a.oracle != ORACLE_HEAD_BWD || a.log_size != ROW_LOG as u32)
        {
            return Err(refused("invalid HN2 consumer shape"));
        }
        let mut next = Columns(HN2_HEAD_START);
        let x = next.take(WORD_LOG);
        let m = next.take(WORD_LOG);
        let dot = next.take(ROW_LOG);
        let mean = next.take(ROW_LOG);
        let u = next.take(ROW_LOG);
        let coef = next.take(ROW_LOG);
        let u_inv = next.take(ROW_LOG);
        let u_range: Vec<_> = (0..24)
            .map(|_| next.take(ROW_LOG))
            .chain(std::iter::once(u_inv))
            .collect();
        let steps = [
            Rnd::new(&mut next, 8 + frac, i128::from(QCAP_A)),
            Rnd::new(&mut next, frac, 1i128 << (48 - frac)),
        ];
        if next.0 > HEAD_DATA_CEIL {
            return Err(refused("HN2 scratch exceeds its committed slab"));
        }
        let build = |i: u64, k, atoms, gates| {
            let start = HN2_MASK_START + i * HN2_MASK_STRIDE;
            let statement =
                ZcStatement::with_atoms(ORACLE_HEAD_BWD, start, k, atoms, gates, MaskPlan::Last)
                    .map_err(refused)?;
            let end = start + HN2_MASK_STRIDE;
            if end > HEAD_RF_BASE
                || statement
                    .layout
                    .homes
                    .last()
                    .is_none_or(|&home| home + 4 > end)
            {
                return Err(refused("HN2 mask slot exceeds its reserved span"));
            }
            Ok(statement)
        };
        let prod = Gate::new()
            .term(E::one(), &[(0, 1), (1, 1)])
            .term(-E::one(), &[(2, 1)]);
        let vjp = Gate::new()
            .term(E::one(), &[(0, 1), (3, 1)])
            .term(-E::one(), &[(1, 1), (4, 1)])
            .term(-E::one(), &[(5, 1)]);
        let elem = build(0, WORD_LOG, vec![q, x, m, u, coef, n], vec![prod, vjp])?;
        let mut row1 = vec![dot, mean, u, u_inv];
        let mut gates1 = vec![
            Gate::new()
                .term(E::one(), &[(2, 1), (3, 1)])
                .term(-E::one(), &[]),
        ];
        let u_bits = u_range[..24].iter().enumerate().fold(
            Gate::new().term(-E::one(), &[(2, 1)]),
            |g, (i, &s)| {
                let at = row1.len();
                row1.push(s);
                gates1.push(Gate::bit(at));
                g.term(fe(1i128 << i), &[(at, 1)])
            },
        );
        gates1.push(u_bits);
        steps[0].push_relation(&mut row1, &mut gates1, &[(0, 1)], 1);
        let a = build(1, ROW_LOG, row1, gates1)?;
        let mut row2 = vec![u, mean, coef];
        let mut gates2 = Vec::new();
        steps[1].push_relation(&mut row2, &mut gates2, &[(0, 1), (1, 1)], 2);
        let b = build(2, ROW_LOG, row2, gates2)?;
        Ok(Self {
            statements: [elem, a, b],
            q,
            x_t,
            n,
            hn1_e,
            hn1_nz,
            hn2_e,
            hn2_nz,
            exponent_delta: -i64::from(K_RF) - bias,
            x,
            m,
            dot,
            mean,
            u,
            coef,
            rf: forward_rf,
            rf_factor,
            frac,
            steps,
            u_range,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hn2Proof {
    /// The masked RF mirror value. Neither root sees the raw evaluation.
    pub u: E,
    pub zero_checks: [ZcProof; 3],
}

impl Hn2Proof {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"TVB3HN2\x01".to_vec();
        put_e(&mut out, &self.u);
        for p in &self.zero_checks {
            out.extend(encode_zc(p));
        }
        out
    }

    pub fn decode(data: &[u8]) -> Option<Self> {
        let mut reader = Rd::new(data);
        if reader.take(8)? != b"TVB3HN2\x01" {
            return None;
        }
        let u = reader.e()?;
        let zero_checks = [
            read_zc(&mut reader)?,
            read_zc(&mut reader)?,
            read_zc(&mut reader)?,
        ];
        reader.done().then_some(Self { u, zero_checks })
    }
}

pub struct Hn2Claims {
    pub head: Vec<LinClaim<E>>,
    pub end: LinClaim<E>,
}

fn chain(context: &[u8; 32], roots: &[[u8; 32]; 2], br14: &[u8; 32]) -> Blake3Chain {
    let mut c = Blake3Chain::new(b"tv/b3/hn2-bridge", MODE_H1K3E, FIELD_GF3, context);
    for root in roots {
        c.absorb(Tag::new(b"hn2/head-root"), root);
    }
    c.absorb(Tag::new(b"hn2/br14"), br14);
    c
}

fn zc_chain(context: &[u8; 32], roots: &[[u8; 32]; 2], br14: &[u8; 32]) -> Blake3Chain {
    let mut c = chain(context, roots, br14);
    c.absorb(Tag::new(b"hn2/zero-checks"), b"element,A,B");
    c
}

fn rf_point(c: &mut Blake3Chain) -> Result<(Vec<E>, E), Refused> {
    let r = challenges(c, Tag::new(b"hn2/rf-point"), ROW_LOG);
    let lambda = E::challenge(c, Tag::new(b"hn2/rf-mask"));
    if lambda.is_zero() {
        return Err(refused("zero RF mask weight"));
    }
    Ok((r, lambda))
}

/// Derive all linear claims. Acceptance is owed only after these are
/// authenticated by the actual O11 and BR14 openings.
pub fn verify_hn2(
    layout: &Hn2Layout,
    context: &[u8; 32],
    roots: &[[u8; 32]; 2],
    br14: &[u8; 32],
    proof: &Hn2Proof,
) -> Result<Hn2Claims, Refused> {
    let mut c = chain(context, roots, br14);
    let (r, lambda) = rf_point(&mut c)?;
    let mut claims = vec![
        LinClaim {
            terms: vec![
                term(layout.u, &r, E::one()),
                home_term(ORACLE_HEAD_BWD, HN2_HEAD_HOME, lambda)?,
            ],
            value: proof.u,
        }
        .canonical(),
    ];
    let end = LinClaim {
        terms: vec![
            term(layout.rf, &r, layout.rf_factor),
            home_term(ORACLE_BR14, HN2_BR14_HOME, lambda)?,
        ],
        value: proof.u,
    }
    .canonical();
    let x = challenges(&mut c, Tag::new(b"hn2/transpose"), WORD_LOG);
    let xt = [&x[ROW_LOG..], &x[..ROW_LOG]].concat();
    claims.push(
        LinClaim {
            terms: vec![
                term(layout.x, &x, E::one()),
                term(layout.x_t, &xt, -E::one()),
            ],
            value: E::zero(),
        }
        .canonical(),
    );
    let d = challenges(&mut c, Tag::new(b"hn2/dot"), ROW_LOG);
    let half = E::from(2u64)
        .inverse()
        .ok_or_else(|| refused("invalid field characteristic"))?;
    let m = [&[half; ROW_LOG], d.as_slice()].concat();
    claims.push(
        LinClaim {
            terms: vec![
                term(layout.dot, &d, E::one()),
                term(layout.m, &m, -E::from(WIDTH)),
            ],
            value: E::zero(),
        }
        .canonical(),
    );
    for (tag, a, b, value) in [
        (
            b"hn2/exponent".as_slice(),
            layout.hn2_e,
            layout.hn1_e,
            fe(i128::from(layout.exponent_delta)),
        ),
        (
            b"hn2/active".as_slice(),
            layout.hn2_nz,
            layout.hn1_nz,
            E::zero(),
        ),
    ] {
        let p = challenges(&mut c, Tag::new(tag), ROW_LOG);
        claims.push(
            LinClaim {
                terms: vec![term(a, &p, E::one()), term(b, &p[ROW_LOG - 1..], -E::one())],
                value,
            }
            .canonical(),
        );
    }
    let mut c = zc_chain(context, roots, br14);
    for (s, p) in layout.statements.iter().zip(&proof.zero_checks) {
        let out = verify_deg5_zc(&mut c, s, p)?;
        claims.push(out.sigma_claim);
        claims.extend(out.atom_claims);
    }
    Ok(Hn2Claims { head: claims, end })
}

#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::*;
    use crate::fasr_next::field::B;
    use crate::tv::deg5_zc::eq_table;
    use crate::tv::deg5_zc::prover::{ZcMasks, home_value, prove_deg5_zc};
    use crate::wipe::{SecretVec, scrub_vec};
    use std::collections::BTreeMap;

    struct Masks(ZcMasks);

    impl Drop for Masks {
        fn drop(&mut self) {
            for block in &mut self.0.blocks {
                scrub_vec(block);
            }
            scrub_vec(&mut self.0.homes);
        }
    }

    /// Secret scratch, operand mirrors and masks, wiped on drop. Only scratch
    /// and mask cells are written by this component; the original committed
    /// head columns are owned by the existing prover.
    pub struct PreparedHn2 {
        columns: BTreeMap<u64, SecretVec<B>>,
        masks: [Masks; 3],
        home: SecretVec<B>,
    }

    fn rounded(n: i128, sh: u32) -> i128 {
        let divisor = 1i128 << sh;
        let q = n.div_euclid(divisor);
        let r = n.rem_euclid(divisor);
        q + i128::from(r > divisor / 2 || (r == divisor / 2 && q & 1 == 1))
    }

    fn insert_bits(
        columns: &mut BTreeMap<u64, SecretVec<B>>,
        atoms: &[AtomSpec],
        values: &[i128],
    ) -> Result<(), String> {
        let max = 1i128 << atoms.len();
        if values.iter().any(|&value| !(0..max).contains(&value)) {
            return Err("HN2 bit-column value is outside its encoded range".into());
        }
        for (bit, a) in atoms.iter().enumerate() {
            columns.insert(
                a.offset,
                SecretVec::new(
                    values
                        .iter()
                        .map(|&v| B::from(((v >> bit) & 1) as u64))
                        .collect(),
                ),
            );
        }
        Ok(())
    }

    fn insert(
        columns: &mut BTreeMap<u64, SecretVec<B>>,
        atom: AtomSpec,
        words: impl Iterator<Item = i128>,
    ) {
        columns.insert(atom.offset, SecretVec::new(words.map(embed_i128).collect()));
    }

    impl Rnd {
        fn witness(
            &self,
            columns: &mut BTreeMap<u64, SecretVec<B>>,
            source: &[i128],
            output: &[i128],
        ) -> Result<(), String> {
            let odd = SecretVec::new(output.iter().map(|&q| q.rem_euclid(2)).collect());
            let divisor = 1i128 << self.sh;
            let r = SecretVec::new(
                source
                    .iter()
                    .zip(output)
                    .zip(odd.iter())
                    .map(|((&i, &q), &b)| i - divisor * q + divisor / 2 - b)
                    .collect(),
            );
            let s = SecretVec::new(
                r.iter()
                    .zip(odd.iter())
                    .map(|(&r, &b)| divisor - 2 * b - r)
                    .collect(),
            );
            let lo = SecretVec::new(
                output
                    .iter()
                    .zip(odd.iter())
                    .map(|(&q, &b)| (self.cap + q - b) / 2)
                    .collect(),
            );
            let hi = SecretVec::new(
                output
                    .iter()
                    .zip(odd.iter())
                    .map(|(&q, &b)| (self.cap - q - b) / 2)
                    .collect(),
            );
            insert(columns, self.odd, odd.iter().copied());
            for (spec, values) in [
                (&self.r, &r),
                (&self.s, &s),
                (&self.qpos, &lo),
                (&self.qneg, &hi),
            ] {
                insert_bits(columns, spec, values)?;
            }
            Ok(())
        }
    }

    impl PreparedHn2 {
        /// The two existing head operands in their native commitment order:
        /// HN1.Q [token,channel], HN0.Q [channel,token]. RF is the forward
        /// scale represented exactly at Q14, as in the numerical reference.
        pub fn new(
            layout: &Hn2Layout,
            q: &[i64],
            x_t: &[i64],
            u: &[i64],
            home: &[B; 4],
            mut draw: impl FnMut() -> B,
        ) -> Result<Self, String> {
            let width = WIDTH as usize;
            if q.len() != width * width
                || x_t.len() != q.len()
                || u.len() != width
                || q.iter().any(|v| v.unsigned_abs() > 1 << 23)
                || x_t
                    .iter()
                    .any(|v| v.unsigned_abs() > 1 << (layout.frac + 5))
                || u.iter().any(|&v| !(1..(1 << 24)).contains(&v))
            {
                return Err("HN2 operand extent or integer range is invalid".into());
            }
            let x = SecretVec::new(
                (0..q.len())
                    .map(|i| i128::from(x_t[(i % width) * width + i / width]))
                    .collect(),
            );
            let m = SecretVec::new(
                q.iter()
                    .zip(x.iter())
                    .map(|(&q, &x)| i128::from(q) * x)
                    .collect(),
            );
            let dot = SecretVec::new(
                m.chunks_exact(width)
                    .map(|row| row.iter().sum::<i128>())
                    .collect(),
            );
            let mean = SecretVec::new(dot.iter().map(|&s| rounded(s, 8 + layout.frac)).collect());
            let mean_rf = SecretVec::new(
                mean.iter()
                    .zip(u)
                    .map(|(&d, &u)| d * i128::from(u))
                    .collect(),
            );
            let coef = SecretVec::new(mean_rf.iter().map(|&v| rounded(v, layout.frac)).collect());
            let mut columns = BTreeMap::new();
            insert(&mut columns, layout.q, q.iter().map(|&q| i128::from(q)));
            insert(&mut columns, layout.x_t, x_t.iter().map(|&x| i128::from(x)));
            insert(
                &mut columns,
                layout.n,
                q.iter().zip(x.iter()).enumerate().map(|(i, (q, x))| {
                    let token = i / width;
                    i128::from(u[token]) * i128::from(*q) - coef[token] * x
                }),
            );
            for (spec, values) in [
                (layout.x, &x),
                (layout.m, &m),
                (layout.dot, &dot),
                (layout.mean, &mean),
                (layout.coef, &coef),
            ] {
                insert(&mut columns, spec, values.iter().copied());
            }
            insert(&mut columns, layout.u, u.iter().map(|&v| i128::from(v)));
            let (u_inv, u_bits) = layout.u_range.split_last().ok_or("HN2 U range inventory")?;
            let ur = SecretVec::new(u.iter().map(|&v| i128::from(v)).collect());
            insert_bits(&mut columns, u_bits, &ur)?;
            let inverse = u
                .iter()
                .map(|&v| B::from(v as u64).inverse().ok_or("HN2 positive RF is zero"))
                .collect::<Result<Vec<_>, _>>()?;
            columns.insert(u_inv.offset, SecretVec::new(inverse));
            layout.steps[0].witness(&mut columns, &dot, &mean)?;
            layout.steps[1].witness(&mut columns, &mean_rf, &coef)?;
            let masks: [Masks; 3] = layout
                .statements
                .iter()
                .map(|s| {
                    let plan = s.resolve().map_err(|r| r.why)?;
                    Ok::<_, String>(Masks(ZcMasks::from_fn(&plan, s.nf, &mut draw)?))
                })
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| "HN2 mask schedule length")?;
            Ok(Self {
                columns,
                masks,
                home: SecretVec::new(home.to_vec()),
            })
        }

        /// Add exactly the reserved O11 data/mask runs before the head commit.
        pub fn write_cells(
            &self,
            layout: &Hn2Layout,
            mut put: impl FnMut(u64, &[B]) -> Result<(), String>,
        ) -> Result<(), String> {
            for (&offset, words) in self.columns.range(HN2_HEAD_START..) {
                put(offset, words)?;
            }
            put(HN2_HEAD_HOME, &self.home)?;
            for (s, m) in layout.statements.iter().zip(&self.masks) {
                for (&at, data) in s.layout.blocks.iter().zip(&m.0.blocks) {
                    put(at, data)?;
                }
                for (&at, data) in s.layout.homes.iter().zip(&m.0.homes) {
                    put(at, data)?;
                }
            }
            Ok(())
        }

        pub fn prove(
            &self,
            layout: &Hn2Layout,
            context: &[u8; 32],
            roots: &[[u8; 32]; 2],
            br14: &[u8; 32],
        ) -> Result<Hn2Proof, String> {
            let mut c = chain(context, roots, br14);
            let (p, lambda) = rf_point(&mut c).map_err(|e| e.why)?;
            let rf = self
                .columns
                .get(&layout.u.offset)
                .ok_or("HN2 missing RF mirror")?;
            let home: &[B; 4] = (&self.home[..])
                .try_into()
                .map_err(|_| "HN2 mask home shape")?;
            let u = rf
                .iter()
                .zip(eq_table(&p))
                .map(|(&value, weight)| lift(value) * weight)
                .sum::<E>()
                + lambda * home_value(home);
            let mut zc = zc_chain(context, roots, br14);
            let proofs = layout
                .statements
                .iter()
                .zip(&self.masks)
                .map(|(s, masks)| {
                    struct Scratch(Vec<Vec<B>>);
                    impl Drop for Scratch {
                        fn drop(&mut self) {
                            for col in &mut self.0 {
                                scrub_vec(col);
                            }
                        }
                    }
                    let mut cols = Scratch(Vec::with_capacity(s.nf));
                    for spec in s.layout.atom_specs(s.k) {
                        let col = self
                            .columns
                            .get(&spec.offset)
                            .ok_or("HN2 missing zero-check column")?;
                        cols.0.push(col.to_vec());
                    }
                    prove_deg5_zc(&mut zc, s, &cols.0, &masks.0)
                })
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| "HN2 zero-check schedule length")?;
            Ok(Hn2Proof {
                u,
                zero_checks: proofs,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::v4::{PeOpts, boundary_slot_table_opts};
    use crate::fasr_next::c2p_verify::verify::{SETTLED, schedule_head};
    use crate::fasr_next::field::B;
    use crate::fasr_next::msc::check_rows;
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::m1_bwd_chain::head_b3::{head_b3_c2p, head_b3_gf, head_b3_layout};

    /// An independent signed implementation (ties are rounded on magnitude).
    fn rne_ref(w: i128, k: u32) -> i128 {
        let n = w.abs();
        let div = 1i128 << k;
        let q = n / div;
        let r = n % div;
        w.signum() * (q + i128::from(2 * r > div || (2 * r == div && q % 2 == 1)))
    }

    #[test]
    fn hn2_masked_vjp_opens_both_nano_commitments() {
        let f = 28;
        let head = head_b3_layout(f, vec![1; 256]).unwrap();
        let forward = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD_CHAIN)
            .unwrap()
            .into_iter()
            .find(|s| s.name == "rowscale_vec_16")
            .unwrap();
        let rf = AtomSpec {
            oracle: ORACLE_BR14,
            offset: forward.offset,
            log_size: forward.log_size,
        };
        let rf_frac = 3;
        let layout = Hn2Layout::new(&head, f, rf_frac, rf).unwrap();
        let w = WIDTH as usize;
        let mut q: Vec<_> = (0..w * w)
            .map(|i| {
                if i / w < 3 || i / w >= 128 {
                    0
                } else {
                    613 + (i % 1597) as i64
                }
            })
            .collect();
        let x: Vec<_> = (0..w * w)
            .map(|i| {
                if i % w < 3 {
                    1
                } else {
                    (i % 2431) as i64 - 400
                }
            })
            .collect();
        q[0] = 1 << 19; // Step A ties at 0.5.
        q[w] = -(3 << 19); // Step A ties at -1.5.
        q[2 * w] = 1 << 20; // Step B ties at 3.5, using a Q14 u of 7 * 2^11.
        let u: Vec<_> = (0..w)
            .map(|r| (3 + 2 * r as i64) << (K_RF - rf_frac))
            .collect();
        let home = [11u64, 19, 31, 47].map(B::from);
        let mut nonce = 0u64;
        let prepared = prover::PreparedHn2::new(&layout, &q, &x, &u, &home, || {
            nonce += 1;
            B::from(nonce * 37 + 13)
        })
        .unwrap();
        let br = [85; 32];
        let head_roots = [[11; 32], [23; 32]];
        let ctx = [52; 32];
        let proof = prepared.prove(&layout, &ctx, &head_roots, &br).unwrap();
        let proof = Hn2Proof::decode(&proof.encode()).unwrap();
        let claims = verify_hn2(&layout, &ctx, &head_roots, &br, &proof).unwrap();
        let (_, commits) = head_b3_c2p(&head_roots);
        let head_opening = claims
            .head
            .iter()
            .map(head_b3_gf)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        schedule_head(&SETTLED, &commits, &[vec![], vec![]], &head_opening).unwrap();

        let e1 = [-29, 0];
        let nz1 = [1, 0];
        let mut cells = CellRegions(vec![
            (
                layout.q.oracle,
                layout.q.offset,
                q.iter().map(|&v| embed_i128(i128::from(v))).collect(),
            ),
            (
                ORACLE_HEAD_BWD,
                layout.x_t.offset,
                x.iter().map(|&v| embed_i128(i128::from(v))).collect(),
            ),
            (
                ORACLE_HEAD_BWD,
                layout.hn1_e.offset,
                e1.map(embed_i128).to_vec(),
            ),
            (
                ORACLE_HEAD_BWD,
                layout.hn1_nz.offset,
                nz1.map(embed_i128).to_vec(),
            ),
            (
                ORACLE_HEAD_BWD,
                layout.hn2_e.offset,
                (0..w).map(|r| embed_i128(e1[r / 128] - 11)).collect(),
            ),
            (
                ORACLE_HEAD_BWD,
                layout.hn2_nz.offset,
                (0..w).map(|r| embed_i128(nz1[r / 128])).collect(),
            ),
            (
                ORACLE_BR14,
                rf.offset,
                u.iter()
                    .map(|&u| B::from((u >> (K_RF - rf_frac)) as u64))
                    .collect(),
            ),
            (ORACLE_BR14, HN2_BR14_HOME, home.to_vec()),
        ]);
        let mut n = Vec::with_capacity(w * w);
        for r in 0..w {
            let d: i128 = (0..w)
                .map(|c| i128::from(q[r * w + c]) * i128::from(x[c * w + r]))
                .sum();
            let q1 = rne_ref(d, 20);
            let q2 = rne_ref(i128::from(u[r]) * q1, 12);
            n.extend((0..w).map(|c| {
                embed_i128(
                    i128::from(u[r]) * i128::from(q[r * w + c]) - q2 * i128::from(x[c * w + r]),
                )
            }));
        }
        cells.0.push((ORACLE_HEAD_BWD, layout.n.offset, n));
        prepared
            .write_cells(&layout, |at, data| {
                cells.0.push((ORACLE_HEAD_BWD, at, data.to_vec()));
                Ok(())
            })
            .unwrap();
        assert!(check_rows(&cells, &claims.head).is_some());
        assert!(check_rows(&cells, &[claims.end]).is_some());
    }
}
