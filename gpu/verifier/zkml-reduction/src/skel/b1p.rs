//! Prover side of form B1 at `mlp.h` (spec 11.3 (e), statement version 4):
//! D1's witness (`cast_exact_ref::b1`), the committed columns of the layer
//! main root and the full `mlp.h` cast DS on the layer chain at GF(p^3).
//!
//! Host-staged: the DS is D1's reference prover (`mlph::ds_prove_full`) run
//! over `Gl3`; this module only orders the chain events. It is not the GPU
//! twin and not fast (about 7 x 0.8 GB at 2^25 cells, D1 `mlph s1`).

use crate::cast_exact_ref::b1::{self, B1Wit, Ext, N_TERMS};
use crate::cast_exact_ref::mlph::{self, CastCols, FullProof, FullPub};
use crate::cast_exact_ref::CastSpec;
use crate::fasr_next::field::{canon, ChallengeField, B};
use crate::fasr_next::fs::{absorb_ext, challenges, FsChain};
use crate::fasr_next::tags::{CAST_BATCH, CAST_HB1, SC_CH, SC_FINALS, SC_ROUND};
use crate::goldilocks::Goldilocks3 as Gl3;

impl Ext for Gl3 {
    const K: usize = 3;
    const FIELD_ID: u32 = <Gl3 as ChallengeField>::FIELD_ID;
    fn zero() -> Self {
        <Gl3 as ark_ff::Zero>::zero()
    }
    fn one() -> Self {
        <Gl3 as ark_ff::One>::one()
    }
    fn from_base(b: u64) -> Self {
        <Gl3 as ChallengeField>::from_base(B::from(b))
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
    fn sub(self, o: Self) -> Self {
        self - o
    }
    fn mul(self, o: Self) -> Self {
        self * o
    }
    fn scale(self, s: u64) -> Self {
        self * <Gl3 as ChallengeField>::from_base(B::from(s))
    }
    fn coords(self) -> Vec<u64> {
        ChallengeField::coords(&self).into_iter().map(canon).collect()
    }
    fn from_coords(c: &[u64]) -> Self {
        let v: Vec<B> = c.iter().map(|&x| B::from(x)).collect();
        <Gl3 as ChallengeField>::from_coords(&v).expect("3 coordinates")
    }
}

/// The names of the 9 columns of the layer main root, in commit order: `OH`
/// first (B1-O1), then the 8 block columns.
pub const COLUMN_NAMES: [&str; 9] = ["OH", "SIG", "V", "T", "L0", "L1", "L2", "PHI", "PLO"];

/// A staged `mlp.h` of form B1: the witness and the cast columns.
pub struct B1Layer {
    pub wit: B1Wit,
    pub cc: CastCols,
}

/// What the DS leaves for the claim flow.
#[derive(Clone, Debug)]
pub struct B1Ds {
    /// `s(0), s(2), s(3)` per round (round form (b)).
    pub rounds: Vec<[Gl3; 3]>,
    pub rho: Vec<Gl3>,
    /// `OH, w, L, H, g1 limbs, g2 limbs, sig, v, t, l0, l1, l2, P_hi, P_lo`
    /// (errata item 7); the 8 block atoms are MLEs at `rho_hi`.
    pub finals: Vec<Gl3>,
    pub delta: Vec<Gl3>,
    pub lam: [Gl3; N_TERMS],
    pub lam_t: Vec<Gl3>,
    pub claim: Gl3,
}

impl B1Layer {
    /// D1's witness and cast columns from the integer image `w` of `h` (blocks
    /// of `2^n_c` cells); `Err` is the refusal name (11.3 (e1)), raised before
    /// any commitment.
    pub fn build(spec: CastSpec, n_c: usize, w: &[i128]) -> Result<Self, &'static str> {
        if !w.len().is_power_of_two() || w.len() < 1usize << n_c {
            return Err("mlp.h shape");
        }
        let t0 = std::time::Instant::now();
        let wit = b1::build(spec, n_c, w).map_err(|e| e.name())?;
        let t1 = std::time::Instant::now();
        let cc = mlph::cast_cols(spec, &wit);
        eprintln!(
            "[V4STAGE] b1p_build b1_build {:.3} cast_cols {:.3}",
            t1.duration_since(t0).as_secs_f64(),
            t1.elapsed().as_secs_f64()
        );
        Ok(B1Layer { wit, cc })
    }

    /// [`B1Layer::build`] for the AK3 device prover, which rebuilds the cast
    /// columns on the device: `cc` keeps its shape (`k`, `r`) and no columns,
    /// and `wit.wi` is empty. The host DS reads both, so use only with
    /// `ZKML_C3_DEV` on.
    pub fn build_lean(spec: CastSpec, n_c: usize, w: &[i128]) -> Result<Self, &'static str> {
        if !w.len().is_power_of_two() || w.len() < 1usize << n_c {
            return Err("mlp.h shape");
        }
        let t0 = std::time::Instant::now();
        let wit = b1::build_fast(spec, n_c, w, false).map_err(|e| e.name())?;
        let c = &wit.cols;
        let cc = CastCols {
            n_h: c.n_c + c.n_b,
            r: c.f + 6,
            k: mlph::limbs_per_leg(c.f),
            lo: Vec::new(),
            hi: Vec::new(),
            g1: Vec::new(),
            g2: Vec::new(),
            ell: Vec::new(),
        };
        eprintln!("[V4STAGE] b1p_build_lean b1_build {:.3}", t0.elapsed().as_secs_f64());
        Ok(B1Layer { wit, cc })
    }

    /// `F`, the P1 ledger row `mlp.h_op`.
    pub fn f(&self) -> u32 {
        self.wit.cols.f
    }

    /// `F_lo`, the P1 ledger row `mlp.h_lo`.
    pub fn f_lo(&self) -> u32 {
        self.wit.cols.f_lo
    }

    pub fn n_h(&self) -> usize {
        self.wit.cols.n_c + self.wit.cols.n_b
    }

    pub fn n_b(&self) -> usize {
        self.wit.cols.n_b
    }

    /// Committed limbs plus top limbs per leg.
    pub fn k(&self) -> usize {
        self.cc.k
    }

    /// A layer of [`B1Layer::build_lean`]: no cast columns, no `wi`.
    pub fn is_lean(&self) -> bool {
        self.cc.ell.is_empty()
    }

    fn refuse_lean(&self, what: &str) {
        assert!(
            !self.is_lean(),
            "B1Layer::{what}: refused, a build_lean layer holds no cast columns (host DS needs B1Layer::build)"
        );
    }

    /// The columns of the layer main root in commit order with their variable
    /// counts: `OH` (`n_h`), then `SIG, V, T, L0, L1, L2, PHI, PLO` (`n_b`).
    pub fn main_columns(&self) -> Vec<(&'static str, usize, Vec<B>)> {
        let c = &self.wit.cols;
        let f = |v: &[u64]| v.iter().map(|&x| B::from(x)).collect::<Vec<B>>();
        vec![
            ("OH", self.n_h(), f(&c.oh)),
            ("SIG", c.n_b, f(&c.sig)),
            ("V", c.n_b, f(&c.v)),
            ("T", c.n_b, f(&c.t)),
            ("L0", c.n_b, f(&c.l0)),
            ("L1", c.n_b, f(&c.l1)),
            ("L2", c.n_b, f(&c.l2)),
            ("PHI", c.n_b, f(&c.p_hi)),
            ("PLO", c.n_b, f(&c.p_lo)),
        ]
    }

    /// `I(x) = 256 (f_b - F_lo) + c(x)` per cell: the `mlp.h` column of `C_(n_h)`.
    pub fn index_column(&self) -> &[u32] {
        &self.wit.idx
    }

    /// The layer prover's form B1 witness (the harness prover reads it).
    #[cfg(any(test, feature = "test-support"))]
    pub fn sim(&self) -> crate::fasr_next::harness::B1Sim {
        self.refuse_lean("sim");
        crate::fasr_next::harness::B1Sim { cols: self.wit.cols.clone(), cc: self.cc.clone() }
    }

    /// The witness of a [`B1Layer::build_lean`] layer, moved (no copy). The
    /// field image `w` is dropped: the host phase 1 commits `OH` and the block
    /// columns only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn into_sim_lean(self) -> crate::fasr_next::harness::B1Sim {
        let B1Layer { mut wit, cc } = self;
        let mut cols = std::mem::take(&mut wit.cols);
        crate::wipe::scrub_vec(&mut cols.w);
        cols.w = Vec::new();
        crate::fasr_next::harness::B1Sim { cols, cc }
    }

    /// The `mlp.h` cast DS on the layer chain, from the point `zeta` =
    /// `zeta_R(n_h)` (squeezed by the caller). Events in order: `cast/batch`
    /// x `2k`, `cast/hb1` x 11, per round `sc/round` then `sc/ch`, then
    /// `sc/finals` (11.3 (e5), D1 `mlph s1`).
    pub fn ds<F: FsChain>(&self, zeta: &[Gl3], ch: &mut F) -> B1Ds {
        self.refuse_lean("ds");
        assert_eq!(zeta.len(), self.n_h(), "zeta has n_h coordinates");
        let delta: Vec<Gl3> = challenges(ch, CAST_BATCH, self.cc.n_trees());
        let lam = crate::fasr_next::b1::squeeze_lambdas::<Gl3, F>(ch);
        let lam_t = mlph::honest_lambda_t(&self.cc, zeta);
        let c = &self.wit.cols;
        let p = FullPub {
            b1: b1::B1Pub { n_c: c.n_c, n_b: c.n_b, zeta: zeta.to_vec(), f: c.f, f_lo: c.f_lo },
            k: self.cc.k,
            delta: delta.clone(),
            lam_t: lam_t.clone(),
        };
        let pr: FullProof<Gl3> = mlph::ds_prove_full(&p, c, &self.cc, &lam, None, &mut |sent: &[Gl3; 3]| {
            absorb_ext(ch, SC_ROUND, sent);
            <Gl3 as ChallengeField>::challenge(ch, SC_CH)
        });
        absorb_ext(ch, SC_FINALS, &pr.finals);
        let rounds = (0..pr.evals.len()).map(|j| pr.sent(j)).collect();
        B1Ds { rounds, rho: pr.rho, finals: pr.finals, delta, lam, lam_t, claim: pr.claim }
    }
}

/// D1's verifier of the same DS, for tests and the host-staged self check.
pub fn verify_ds(layer: &B1Layer, zeta: &[Gl3], ds: &B1Ds) -> Result<(), b1::DsFail> {
    let c = &layer.wit.cols;
    let p = FullPub {
        b1: b1::B1Pub { n_c: c.n_c, n_b: c.n_b, zeta: zeta.to_vec(), f: c.f, f_lo: c.f_lo },
        k: layer.cc.k,
        delta: ds.delta.clone(),
        lam_t: ds.lam_t.clone(),
    };
    mlph::ds_verify_full(&p, &ds.lam, &ds.rounds, &ds.rho, &ds.finals)
}

#[cfg(test)]
mod tests;
