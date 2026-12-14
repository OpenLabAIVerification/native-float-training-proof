//! Option (c) at `mlp.h`, statement version 3 (spec v1.3.5 10.18 (c0)-(c11),
//! 1.3 rows 11 and 14, 1.6.5 C-Q5a), verifier side.
//!
//! The cast runs over `h` itself (`w = h 2^h_an`) at each block's own frac:
//! row `256 j + c` of the `2^16`-row table is row `c` of the fp8 non-saturable
//! sub-table at `f = Fset[j]`; `SEG[i] = i >> 8` on every row. The verifier
//! derives `Fset` and `j_b` from the P2 `hfracs`, computes the table MLEs in
//! closed form and the `SEG` claim value `j~(rho_D)` itself.

use super::cast_table::{CodeTable, EMPTY, derive, r_bits};
use super::field::{B, ChallengeField, eq_eval, id_mle, table_mle};
use zkml_verifier::fasr_next::{
    CAST_FRAC_MAX, CAST_FRAC_MIN, CastQuantizer, GRID_OCP448, MLPH_TABLE_BITS, OPERAND_F,
    TIE_EVEN, TYPE_FP8, ZERO_Z1,
};

/// Rows per sub-table (fp8 codes).
const SUB: usize = 256;

/// The statement data of option (c) at 1 layer.
#[derive(Clone, Debug)]
pub struct MlpH {
    /// `lf.silu + 9 + lf.up`: the verifier's analytic frac (rule L6').
    pub h_an: u32,
    /// `log2(h_op_block)`: the in-block index is on the low `n_c` variables.
    pub n_c: u32,
    /// The P2 `global/hfracs` values, 1 per block, in block order.
    pub hfracs: Vec<u32>,
    /// The distinct `f_b`, ascending.
    pub fset: Vec<u32>,
    /// `j_b`: the position of `f_b` in `fset`.
    pub jb: Vec<u32>,
    /// Sub-table `j` at `fset[j]`; empty unless every `f_b` is in the domain.
    pub subs: Vec<CodeTable>,
}

/// The version-3 fp8 non-saturable quantizer at `f` (OCP448, EVEN, Z1).
pub fn ocp_nonsat(f: u32) -> CastQuantizer {
    CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_OCP448,
        tie: TIE_EVEN,
        zero: ZERO_Z1,
        f,
        saturable: 0,
    }
}

/// A column of the `mlp.h` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Col {
    Val,
    Lo,
    Hi,
}

impl MlpH {
    /// Derive `Fset`, `j_b` and the sub-tables. `None` only if `h_an`
    /// overflows; domain faults are left to the screen, which names them.
    pub fn new(lf_silu: u32, lf_up: u32, n_c: u32, hfracs: Vec<u32>) -> Option<Self> {
        Self::with_operand_f(lf_silu, lf_up, OPERAND_F, n_c, hfracs)
    }

    /// [`Self::new`] with the data-driven operand frac of the `mlp.normed`
    /// edge (spec 10.18 (c0), v1.4.4): `operand_f <= 9`, 9 on the
    /// committed arm. `None` above 9 or on overflow.
    pub fn with_operand_f(lf_silu: u32, lf_up: u32, operand_f: u32, n_c: u32, hfracs: Vec<u32>) -> Option<Self> {
        if operand_f > OPERAND_F {
            return None;
        }
        let h_an = lf_silu.checked_add(operand_f)?.checked_add(lf_up)?;
        let mut fset = hfracs.clone();
        fset.sort_unstable();
        fset.dedup();
        let jb = hfracs
            .iter()
            .map(|f| fset.binary_search(f).map(|j| j as u32))
            .collect::<Result<Vec<u32>, _>>()
            .ok()?;
        let dom = |f: &u32| (CAST_FRAC_MIN..=CAST_FRAC_MAX).contains(f);
        let subs = if !fset.is_empty() && fset.iter().all(dom) {
            fset.iter()
                .map(|&f| derive(&ocp_nonsat(f)))
                .collect::<Option<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Some(MlpH {
            h_an,
            n_c,
            hfracs,
            fset,
            jb,
            subs,
        })
    }

    /// Form B1 (spec 11.3 (e2)): the table of `[F_lo, F]`, no block fracs.
    /// `fset` is empty (the screen refuses first) unless `F_lo <= F` and
    /// every frac is in the domain.
    pub fn for_b1(h_an: u32, n_c: u32, f_lo: u32, f: u32) -> Option<Self> {
        let dom = |x: &u32| (CAST_FRAC_MIN..=CAST_FRAC_MAX).contains(x);
        let fset: Vec<u32> = if f_lo <= f { (f_lo..=f).collect() } else { Vec::new() };
        let subs = if !fset.is_empty() && fset.iter().all(dom) {
            fset.iter().map(|&x| derive(&ocp_nonsat(x))).collect::<Option<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Some(MlpH {
            h_an,
            n_c,
            hfracs: Vec::new(),
            fset,
            jb: Vec::new(),
            subs,
        })
    }

    /// `F = max_b f_b` (0 with no block).
    pub fn f_max(&self) -> u32 {
        self.fset.last().copied().unwrap_or(0)
    }

    /// Is every `f_b` (so `F`) in `[10, 53]` with its sub-table derived?
    pub fn in_domain(&self) -> bool {
        !self.subs.is_empty() && self.subs.len() == self.fset.len()
    }

    /// The `2^16`-row table (rows past `256 |Fset|` empty), `R = F + 6`.
    /// Outside the domain: all rows empty (the screen refuses first).
    pub fn table(&self) -> CodeTable {
        let f = self.f_max().clamp(CAST_FRAC_MIN, CAST_FRAC_MAX);
        let q = ocp_nonsat(f);
        let mut rows = vec![EMPTY; 1 << MLPH_TABLE_BITS];
        if self.in_domain() {
            for (j, t) in self.subs.iter().enumerate() {
                rows[j * SUB..(j + 1) * SUB].copy_from_slice(&t.rows);
            }
        }
        CodeTable {
            q,
            rows,
            r_bits: r_bits(&q),
            kcap: None,
        }
    }

    /// `X~(z) = sum_j eq(z_hi, j) X_j~(z_lo) + [X = LO] (1 - sum_j eq(z_hi,
    /// j))` over 16 variables (`z[0]` the LSB), in `O(256 |Fset|)`.
    pub fn mle<C: ChallengeField>(&self, col: Col, z: &[C]) -> Option<C> {
        if z.len() != MLPH_TABLE_BITS as usize || !self.in_domain() {
            return None;
        }
        let (lo, hi) = z.split_at(8);
        let (mut acc, mut sum_eq) = (C::zero(), C::zero());
        for (j, t) in self.subs.iter().enumerate() {
            let e = eq_eval(hi, &bits::<C>(j, 8))?;
            let colv = match col {
                Col::Val => t.col_val(),
                Col::Lo => t.col_lo(),
                Col::Hi => t.col_hi(),
            };
            acc += e * table_mle(&colv, lo)?;
            sum_eq += e;
        }
        if col == Col::Lo {
            // Empty rows hold LO = 1 (VAL = HI = 0).
            acc += C::one() - sum_eq;
        }
        Some(acc)
    }

    /// `SEG~(z) = sum_k 2^k z_(8+k)`: `SEG[i] = i >> 8` on every row.
    pub fn seg_mle<C: ChallengeField>(z: &[C]) -> Option<C> {
        if z.len() != MLPH_TABLE_BITS as usize {
            return None;
        }
        Some(id_mle(&z[8..]))
    }

    /// The `SEG` column, `i >> 8` (the prover's and the direct-MLE check's).
    pub fn seg_col() -> Vec<B> {
        (0..1u64 << MLPH_TABLE_BITS).map(|i| B::from(i >> 8)).collect()
    }

    /// `j~(rho) = sum_b eq(rho_high, b) j_b`: the `SEG` claim value at the
    /// cast's DS end point (cell `x`: in-block index on the low `n_c`
    /// variables, block on the high ones).
    pub fn j_tilde<C: ChallengeField>(&self, rho: &[C]) -> Option<C> {
        let n_c = self.n_c as usize;
        if n_c > rho.len() {
            return None;
        }
        let jb: Vec<B> = self.jb.iter().map(|&j| B::from(j as u64)).collect();
        table_mle(&jb, &rho[n_c..])
    }

    /// The `global/hfracs` payload (spec 9.4): `u16 layer`, then each `f_b`
    /// as u32 in block order.
    pub fn payload(&self, layer: u16) -> Vec<u8> {
        let mut b = layer.to_le_bytes().to_vec();
        for f in &self.hfracs {
            b.extend_from_slice(&f.to_le_bytes());
        }
        b
    }

    /// Block of cell `x`.
    pub fn block_of(&self, x: usize) -> usize {
        x >> self.n_c
    }

    /// The index `I = 256 j_b + c` of code `c` in the block of cell `x`.
    pub fn index(&self, x: usize, c: usize) -> usize {
        SUB * self.jb[self.block_of(x)] as usize + c
    }
}

/// The `n` low bits of `j` as field elements (`[0]` the LSB).
fn bits<C: ChallengeField>(j: usize, n: usize) -> Vec<C> {
    (0..n)
        .map(|k| if (j >> k) & 1 == 1 { C::one() } else { C::zero() })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::gl3::Gl3;
    use crate::goldilocks::Goldilocks2;

    fn pt<C: ChallengeField>(seed: u64, n: usize) -> Vec<C> {
        (0..n as u64)
            .map(|i| {
                let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xA24B_AED4_963E_E407);
                let c: Vec<B> = (0..C::DEGREE as u32).map(|k| B::from(a.rotate_left(13 * k) >> 2)).collect();
                C::from_coords(&c).unwrap()
            })
            .collect()
    }

    fn closed_form_equals_the_direct_mle<C: ChallengeField>() {
        for hf in [vec![10u32], vec![38, 14, 38, 25], vec![53, 10, 21, 11, 37]] {
            let m = MlpH::new(20, 8, 2, hf).unwrap();
            let t = m.table();
            for s in 0..3u64 {
                let z = pt::<C>(s + 11, 16);
                for (col, v) in [(Col::Val, t.col_val()), (Col::Lo, t.col_lo()), (Col::Hi, t.col_hi())] {
                    assert_eq!(m.mle(col, &z), table_mle(&v, &z), "{col:?}");
                }
                let seg = MlpH::seg_col();
                assert_eq!(MlpH::seg_mle(&z), table_mle(&seg, &z));
                // SEG = 0 on the padding rows (T-3's default) breaks it.
                let mut bad = seg.clone();
                bad.iter_mut().skip(SUB * m.fset.len()).for_each(|v| *v = B::from(0u64));
                assert_ne!(MlpH::seg_mle(&z), table_mle(&bad, &z), "padding SEG = 0");
            }
        }
    }

    #[test]
    fn the_closed_form_mles_equal_the_direct_mle_k2_and_k3() {
        closed_form_equals_the_direct_mle::<Goldilocks2>();
        closed_form_equals_the_direct_mle::<Gl3>();
    }

    #[test]
    fn fset_is_ascending_and_jb_is_the_position() {
        let m = MlpH::new(20, 8, 7, vec![38, 14, 38, 25]).unwrap();
        assert_eq!(m.h_an, 37);
        assert_eq!(m.fset, vec![14, 25, 38]);
        assert_eq!(m.jb, vec![2, 0, 2, 1]);
        assert_eq!(m.f_max(), 38);
        assert_eq!(m.index(128, 5), 5);
        assert_eq!(m.index(127, 0x7E), 2 * 256 + 0x7E);
        let t = m.table();
        assert_eq!(t.rows.len(), 1 << 16);
        assert_eq!(t.r_bits, 44, "R = F + 6");
        assert_eq!(t.rows[256 + 0x7E].hi, 448i64 << 25, "T-5 of sub-table 25");
        assert!(t.rows[0x7F].is_empty() && t.rows[256 + 0xFF].is_empty(), "NaN rows");
        assert!(t.rows[3 * 256].is_empty(), "padding");
        assert_eq!(m.payload(3), [3u8, 0, 38, 0, 0, 0, 14, 0, 0, 0, 38, 0, 0, 0, 25, 0, 0, 0]);
        // Outside the domain the sub-tables are not derived.
        for hf in [vec![9u32, 20], vec![54, 20], vec![]] {
            let m = MlpH::new(20, 8, 7, hf).unwrap();
            assert!(!m.in_domain());
            assert!(m.mle::<Goldilocks2>(Col::Val, &[Goldilocks2::from(0u64); 16]).is_none());
        }
        assert!(MlpH::new(u32::MAX, 8, 7, vec![20]).is_none(), "h_an overflow");
    }

    #[test]
    fn every_sub_table_tiles_minus_t_to_t_at_every_frac() {
        // T-1 tiling and T-5 per sub-table, f in [10, 53] (OCP448, EVEN).
        for f in 10..=53u32 {
            let t = derive(&ocp_nonsat(f)).unwrap();
            let cap = 448i128 << f;
            let mut live: Vec<(i128, i128)> = t
                .rows
                .iter()
                .filter(|r| !r.is_empty())
                .map(|r| (r.lo as i128, r.hi as i128))
                .collect();
            live.sort_unstable();
            assert_eq!(live.len(), 254, "f {f}: 254 live codes (0x7F, 0xFF empty)");
            assert_eq!((live[0].0, live[253].1), (-cap, cap), "f {f}: T-5 ends");
            for w in live.windows(2) {
                assert_eq!(w[0].1 + 1, w[1].0, "f {f}: HI + 1 = next LO");
            }
            assert!(live.iter().all(|&(lo, hi)| hi - lo < 1i128 << (f + 6)), "f {f}: HI - LO < 2^R");
            assert!(t.rows[0x7F].is_empty() && t.rows[0xFF].is_empty());
        }
    }

    #[test]
    fn j_tilde_reads_the_block_on_the_high_variables() {
        type E = Goldilocks2;
        let m = MlpH::new(20, 8, 2, vec![38, 14, 38, 25]).unwrap();
        // At a Boolean point, j~ is j_b of the block of that cell.
        for x in 0..16usize {
            let rho: Vec<E> = bits::<E>(x, 4);
            assert_eq!(m.j_tilde(&rho), Some(E::from(m.jb[x >> 2] as u64)), "cell {x}");
        }
        // Equal to the SEG pushforward of the honest index column.
        let rho = pt::<E>(5, 4);
        let seg = MlpH::seg_col();
        let e = crate::fasr_next::harness::eq_table(&rho);
        let direct = (0..16usize).fold(E::from(0u64), |a, x| a + e[x] * E::from_base(seg[m.index(x, 9)]));
        assert_eq!(m.j_tilde(&rho), Some(direct));
    }
}
