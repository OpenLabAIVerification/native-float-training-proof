//! Stage C.2 kc2 masked zero-check: the Rust bridge to the GPU prover of
//! `cuda/tv/deg5_zc.cu`. Author: Deepak Buddha.
//!
//! [`Kc2ZcPlanDev::from_opt_lean_csr`] turns an [`OptLeanCsr`] and its
//! statement (bound by [`ZcBind::Kc2`]) into a `ZkmlTvKc2Plan` over secret
//! device oracles. [`Kc2ZcPlanDev::prove_to_rust_proof`] runs
//! `zkml_tv_kc2_zc_prove_dev` from a host chain state and returns the
//! [`ZcProof`] and the chain state after `sc/finals`. The production
//! [`verify_deg5_zc`] reads that proof as it is ([`replay_on_host_chain`]).
//!
//! Invariants:
//! - Byte layout: the `#[repr(C)]` mirrors equal the C structs; the layout
//!   test pins every size, alignment and offset.
//! - Binding: before any launch the CSR must equal the statement gate for
//!   gate (coefficients, factors, selector ids), and the plan's round degrees
//!   and proof length must equal the Rust plan.
//! - Shape: a [`Kc2HostStatement`] comes only from
//!   [`Kc2HostStatement::from_opt_lean_csr`] (private fields), and
//!   [`Kc2ZcPlanDev::from_host`] checks every array length the C side reads
//!   before it allocates or calls `zkml_tv_kc2_zc_plan_create`.
//! - Secrecy (R-SC3): every oracle buffer and the work buffer are secret
//!   [`A17DevBuf`]s. The work is scrubbed after every launch, on success and
//!   on error, and again on drop. Only the public proof and the public chain
//!   state come back to the host.
//! - Device first: no host fallback; a refused plan or launch is an error.
#![cfg(feature = "field_k3")]

use std::ffi::c_void;
use std::marker::PhantomData;

use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
use zkml_reduction::fasr_next::fs::FsChain;
use zkml_reduction::goldilocks::{lift, Ext as E};
use zkml_reduction::tv::deg5_zc::{
    verify_deg5_zc, AtomSpec, Selector, ZcBind, ZcOut, ZcProof, ZcStatement, KC2_NO_SEL, ZC_MAX_VARS,
};
use zkml_reduction::tv::opt_lean_gates::{
    OptLeanCsr, KC2_FAC_PER_MONO, KC2_F_MAX, KC2_G_MAX, KC2_M_MAX, KC2_NF_MAX, KC2_NONE, KC2_S_MAX,
};

#[cfg(feature = "cuda_kernels")]
use crate::tv::scale_a17_gpu::{A17DevBuf, A17DevWord};
#[cfg(feature = "cuda_kernels")]
use std::os::raw::c_int;
#[cfg(feature = "cuda_kernels")]
use std::ptr::{null, null_mut};
#[cfg(feature = "cuda_kernels")]
use std::sync::atomic::{AtomicU64, Ordering};

pub const NAME_ZC_GPU: &str = "kc2 zero-check GPU bridge";

const _: () = assert!(<E as ChallengeField>::DEGREE == 3);

/// Return codes of `cuda/tv/deg5_zc.cu`.
pub const ZC_ERR_NULL: i32 = -1;
pub const ZC_ERR_FORM: i32 = -2;
pub const ZC_ERR_PLAN: i32 = -3;
pub const ZC_ERR_LAYOUT: i32 = -4;
pub const ZC_ERR_IO: i32 = -5;
pub const ZC_ERR_LONG: i32 = -6;
pub const ZC_ERR_LAUNCH: i32 = -7;
pub const ZC_ERR_ROUND: i32 = -8;

/// Selector kinds of `ZkmlTvKc2Sel`.
pub const KC2_SEL_TABLE: u32 = 2;
pub const KC2_SEL_INTERVAL: u32 = 3;

/// Round degrees the GPU block forms take (16 block cells up to 3, else 32).
pub const ZC_DEG_MIN: usize = 2;
pub const ZC_DEG_MAX: usize = 7;

/// The name of a `deg5_zc.cu` return code.
pub fn zc_err_name(rc: i32) -> &'static str {
    match rc {
        0 => "ok",
        ZC_ERR_NULL => "null pointer",
        ZC_ERR_FORM => "statement form",
        ZC_ERR_PLAN => "mask plan",
        ZC_ERR_LAYOUT => "layout",
        ZC_ERR_IO => "io or work size",
        ZC_ERR_LONG => "frame too long",
        ZC_ERR_LAUNCH => "launch or CUDA error",
        ZC_ERR_ROUND => "round index",
        _ => "unknown code",
    }
}

// ---- The C ABI of cuda/tv/deg5_zc.cu

/// The BLAKE3 chain state `(s, idx)`; `s[i]` holds bytes `4 i .. 4 i + 4`, LE.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZkmlTvZcTx {
    pub s: [u32; 8],
    pub idx: u64,
}

/// Atom `a`: `2^log_size` cells from cell `offset` of `base` (`ncells` cells).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvKc2Atom {
    pub base: *const u64,
    pub offset: u64,
    pub ncells: u64,
    pub oracle: u32,
    pub log_size: u8,
    pub pad: [u8; 3],
}

/// Kind 3: rows `[lo, hi)` (or the rest when `complement` is 1); kind 2: a
/// table of `2^k` rows, 3 canonical words each, at device memory `vals`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvKc2Sel {
    pub kind: u32,
    pub complement: u32,
    pub lo: u64,
    pub hi: u64,
    pub vals: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvKc2Statement {
    pub k: u32,
    pub nf: u32,
    pub ngates: u32,
    pub nmono: u32,
    pub nfac: u32,
    pub nsel: u32,
    pub plan: u32,
    pub pad: u32,
    pub gate_mono: *const u32,
    pub gate_sel: *const u32,
    pub mono_fac: *const u32,
    pub mono_coef: *const u64,
    pub fac_atom: *const u32,
    pub fac_exp: *const u32,
    pub atoms: *const ZkmlTvKc2Atom,
    pub sels: *const ZkmlTvKc2Sel,
    pub mask_round: *const u32,
    pub mask_cells: *const u64,
    pub nmask: u64,
    pub mask_oracle: u64,
    pub blocks: *const u64,
    pub homes: *const u64,
}

/// Opaque plan (a C++ object owned by `deg5_zc.cu`).
#[repr(C)]
pub struct ZkmlTvKc2Plan {
    _opaque: [u8; 0],
    _pin: PhantomData<(*mut u8, std::marker::PhantomPinned)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvKc2DevIO {
    pub tx: *mut ZkmlTvZcTx,
    pub proof: *mut u64,
    pub work: *mut c_void,
    pub work_bytes: usize,
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_kc2_zc_plan_create(st: *const ZkmlTvKc2Statement, out: *mut *mut ZkmlTvKc2Plan) -> c_int;
    fn zkml_tv_kc2_zc_plan_destroy(p: *mut ZkmlTvKc2Plan);
    fn zkml_tv_kc2_zc_work_bytes(p: *const ZkmlTvKc2Plan) -> usize;
    fn zkml_tv_kc2_zc_proof_words(p: *const ZkmlTvKc2Plan) -> c_int;
    fn zkml_tv_kc2_zc_round_degree(p: *const ZkmlTvKc2Plan, j: u32) -> c_int;
    fn zkml_tv_kc2_zc_prove_dev(p: *const ZkmlTvKc2Plan, io: *const ZkmlTvKc2DevIO, stream: *mut c_void) -> c_int;
    fn zkml_tv_deg5_zc_scrub_dev(work: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
}

// ---- Chain state and proof words (host side, public)

/// Squeezes of 1 zero-check: `k` of `tv/zc_tau`, `tv/zc_alpha`, `msc/eps`
/// and `k` round challenges; `None` past [`ZC_MAX_VARS`].
pub fn zc_squeezes(k: usize) -> Option<u64> {
    if k > ZC_MAX_VARS {
        return None;
    }
    u64::try_from(k).ok()?.checked_mul(2)?.checked_add(2)
}

/// A public chain state `(s, idx)`, as [`FsChain::tx_state`] gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZcTxState {
    pub s: [u8; 32],
    pub idx: u64,
}

impl ZcTxState {
    /// The state of `ch`; a chain that gives none is refused.
    pub fn of_chain<F: FsChain + ?Sized>(ch: &F) -> Result<Self, String> {
        ch.tx_state()
            .map(|(s, idx)| ZcTxState { s, idx })
            .ok_or_else(|| format!("{NAME_ZC_GPU}: the chain gives no state; a device proof on it is refused"))
    }

    pub fn to_ffi(&self) -> ZkmlTvZcTx {
        let mut s = [0u32; 8];
        for (i, w) in s.iter_mut().enumerate() {
            *w = u32::from_le_bytes(self.s[4 * i..4 * i + 4].try_into().expect("4 bytes"));
        }
        ZkmlTvZcTx { s, idx: self.idx }
    }

    pub fn from_ffi(t: &ZkmlTvZcTx) -> Self {
        let mut s = [0u8; 32];
        for (i, w) in t.s.iter().enumerate() {
            s[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        ZcTxState { s, idx: t.idx }
    }
}

/// Words of the wire: `mu_t`, the `degs[j]` values of each round, `nf` finals,
/// 3 canonical words per value; `None` on overflow.
pub fn proof_words_len(degs: &[usize], nf: usize) -> Option<usize> {
    let values = degs.iter().try_fold(1usize, |acc, &d| acc.checked_add(d))?.checked_add(nf)?;
    values.checked_mul(3)
}

/// The proof in the device word order of [`proof_words_len`].
pub fn proof_to_words(pf: &ZcProof) -> Vec<u64> {
    std::iter::once(&pf.mu_t)
        .chain(pf.rounds.iter().flatten())
        .chain(&pf.finals)
        .flat_map(|e| e.coords().into_iter().map(canon))
        .collect()
}

/// Device proof words to a [`ZcProof`]; a short wire or a word `>= p` is refused.
pub fn proof_from_words(words: &[u64], degs: &[usize], nf: usize) -> Result<ZcProof, String> {
    let want = proof_words_len(degs, nf).ok_or_else(|| format!("{NAME_ZC_GPU}: proof length overflows"))?;
    if words.len() != want {
        return Err(format!("{NAME_ZC_GPU}: {} proof words, owed {want}", words.len()));
    }
    let ext = |i: usize| -> Result<E, String> {
        let w = &words[3 * i..3 * i + 3];
        if let Some(bad) = w.iter().find(|&&x| x >= P) {
            return Err(format!("{NAME_ZC_GPU}: proof value {i} holds the non-canonical word {bad:#x}"));
        }
        E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])])
            .ok_or_else(|| format!("{NAME_ZC_GPU}: proof value {i}"))
    };
    let mu_t = ext(0)?;
    let mut at = 1;
    let mut rounds = Vec::with_capacity(degs.len());
    for &d in degs {
        rounds.push((at..at + d).map(ext).collect::<Result<Vec<_>, _>>()?);
        at += d;
    }
    let finals = (at..at + nf).map(ext).collect::<Result<Vec<_>, _>>()?;
    Ok(ZcProof { mu_t, rounds, finals })
}

/// [`verify_deg5_zc`] on `ch`, then the host chain must equal the device chain.
pub fn replay_on_host_chain<F: FsChain>(
    ch: &mut F,
    st: &ZcStatement,
    pf: &ZcProof,
    dev: &ZcTxState,
) -> Result<ZcOut, String> {
    let out = verify_deg5_zc(ch, st, pf).map_err(|r| format!("{NAME_ZC_GPU}: verifier: {}", r.why))?;
    match ch.tx_state() {
        Some((s, idx)) if s == dev.s && idx == dev.idx => Ok(out),
        _ => Err(format!("{NAME_ZC_GPU}: host chain after sc/finals differs from the device chain")),
    }
}

// ---- The host statement (CSR checked against the bound statement)

/// 1 `ZkmlTvKc2Sel` with its table values (3 canonical words per row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kc2SelDesc {
    kind: u32,
    complement: u32,
    lo: u64,
    hi: u64,
    table: Vec<u64>,
}

impl Kc2SelDesc {
    /// The descriptor `Selector::kc2_id` hashes: a prefix `n` is `[0, n)`.
    pub fn of_selector(s: &Selector, k: usize) -> Result<Self, String> {
        let rows = (k <= ZC_MAX_VARS)
            .then(|| 1usize.checked_shl(k as u32))
            .flatten()
            .ok_or_else(|| format!("{NAME_ZC_GPU}: selector for k = {k}, above {ZC_MAX_VARS}"))?;
        let iv = |lo: u64, hi: u64, complement: bool| Kc2SelDesc {
            kind: KC2_SEL_INTERVAL,
            complement: u32::from(complement),
            lo,
            hi,
            table: Vec::new(),
        };
        match s {
            Selector::Prefix(n) => Ok(iv(0, *n, false)),
            Selector::Interval { lo, hi, complement } => Ok(iv(*lo, *hi, *complement)),
            Selector::Table(v) if v.len() == rows => Ok(Kc2SelDesc {
                kind: KC2_SEL_TABLE,
                complement: 0,
                lo: 0,
                hi: 0,
                table: v.iter().flat_map(|e| e.coords().into_iter().map(canon)).collect(),
            }),
            Selector::Table(v) => Err(format!("{NAME_ZC_GPU}: table selector of {} rows for k = {k}", v.len())),
        }
    }

    pub fn kind(&self) -> u32 {
        self.kind
    }

    pub fn complement(&self) -> u32 {
        self.complement
    }

    pub fn lo(&self) -> u64 {
        self.lo
    }

    pub fn hi(&self) -> u64 {
        self.hi
    }

    pub fn table(&self) -> &[u64] {
        &self.table
    }
}

/// The host arrays of 1 `ZkmlTvKc2Statement` in CSR order, with the Rust
/// plan's round degrees and mask rounds. Built only by [`Self::from_opt_lean_csr`].
#[derive(Clone, Debug, PartialEq)]
pub struct Kc2HostStatement {
    k: usize,
    nf: usize,
    /// The requested plan: 0 Auto, 1 Last, 2 Staggered.
    plan_word: u32,
    gate_mono: Vec<u32>,
    gate_sel: Vec<u32>,
    mono_fac: Vec<u32>,
    mono_coef: Vec<u64>,
    fac_atom: Vec<u32>,
    fac_exp: Vec<u32>,
    sels: Vec<Kc2SelDesc>,
    atoms: Vec<AtomSpec>,
    mask_oracle: u32,
    blocks: Vec<u64>,
    homes: Vec<u64>,
    degs: Vec<usize>,
    t_of: Vec<usize>,
    proof_words: usize,
}

impl Kc2HostStatement {
    /// Build the CSR for a uniform zero-check. Validate it with the same
    /// shape and gate-for-gate checks as the optimizer CSR.
    pub fn from_uniform(st: &ZcStatement) -> Result<Self, String> {
        let mut csr = OptLeanCsr {
            nf: st.nf,
            k: st.k,
            g_ptr: vec![0],
            t_ptr: vec![0],
            a_idx: Vec::new(),
            a_exp: Vec::new(),
            coeff: Vec::new(),
            gate_sel: vec![KC2_NONE; st.gates.len()],
            sels: Vec::new(),
        };
        for gate in &st.gates {
            if gate.sel.is_some() {
                return Err(format!("{NAME_ZC_GPU}: uniform statement has a selector"));
            }
            for mono in &gate.terms {
                let [coef, x, x2]: [B; 3] = mono.coef.coords().try_into().map_err(|_| "uniform coefficient is outside GF(p^3)")?;
                if canon(x) != 0 || canon(x2) != 0 {
                    return Err(format!("{NAME_ZC_GPU}: uniform coefficient is outside GF(p)"));
                }
                csr.coeff.push(coef);
                for &(atom, exp) in &mono.pows {
                    csr.a_idx.push(u16::try_from(atom).map_err(|_| "uniform atom index")?);
                    csr.a_exp.push(u8::try_from(exp).map_err(|_| "uniform exponent")?);
                }
                csr.t_ptr.push(u32::try_from(csr.a_idx.len()).map_err(|_| "uniform factor count")?);
            }
            csr.g_ptr.push(u32::try_from(csr.coeff.len()).map_err(|_| "uniform monomial count")?);
        }
        Self::from_opt_lean_csr(&csr, st)
    }

    /// The CSR of `st`, refused unless it equals `st` gate for gate.
    pub fn from_opt_lean_csr(csr: &OptLeanCsr, st: &ZcStatement) -> Result<Self, String> {
        if st.bind != ZcBind::Kc2 {
            return Err(format!("{NAME_ZC_GPU}: statement bound by {:?}, the GPU frame needs Kc2", st.bind));
        }
        csr.check_gpu_limits()?;
        let plan = st.resolve().map_err(|r| format!("{NAME_ZC_GPU}: statement refused: {}", r.why))?;
        if !(2..=ZC_MAX_VARS).contains(&st.k) || csr.k != st.k || csr.nf != st.nf || csr.ngates() != st.gates.len() {
            return Err(format!(
                "{NAME_ZC_GPU}: CSR (k {}, nf {}, {} gates) differs from the statement (k {}, nf {}, {} gates)",
                csr.k,
                csr.nf,
                csr.ngates(),
                st.k,
                st.nf,
                st.gates.len()
            ));
        }
        for (g, gate) in st.gates.iter().enumerate() {
            let (m0, m1) = (csr.g_ptr[g] as usize, csr.g_ptr[g + 1] as usize);
            if gate.terms.len() != m1 - m0 {
                return Err(format!("{NAME_ZC_GPU}: gate {g}: {} CSR monomials, {} owed", m1 - m0, gate.terms.len()));
            }
            for (mono, m) in gate.terms.iter().zip(m0..m1) {
                let (f0, f1) = (csr.t_ptr[m] as usize, csr.t_ptr[m + 1] as usize);
                let pows: Vec<(usize, u32)> =
                    (f0..f1).map(|f| (usize::from(csr.a_idx[f]), u32::from(csr.a_exp[f]))).collect();
                if mono.coef != lift(csr.coeff[m]) || mono.pows != pows {
                    return Err(format!("{NAME_ZC_GPU}: gate {g} monomial {} differs from the statement", m - m0));
                }
            }
            let want = gate.sel.as_ref().map(Selector::kc2_id);
            let got = match csr.gate_sel[g] {
                KC2_NONE => None,
                q => Some(csr.sels[q as usize].id),
            };
            if want != got {
                return Err(format!("{NAME_ZC_GPU}: gate {g} selector differs from the statement"));
            }
        }
        if let Some(q) = csr.sels.iter().position(|s| s.sel.kc2_id() != s.id) {
            return Err(format!("{NAME_ZC_GPU}: CSR selector {q} id is not the id of its descriptor"));
        }
        let (gsel, ids) = st.kc2_selectors();
        let gsel_csr: Vec<u64> =
            csr.gate_sel.iter().map(|&q| if q == KC2_NONE { KC2_NO_SEL } else { u64::from(q) }).collect();
        if ids != csr.sel_ids() || gsel != gsel_csr {
            return Err(format!("{NAME_ZC_GPU}: CSR selector order differs from kc2_selectors"));
        }
        let sels = csr.sels.iter().map(|s| Kc2SelDesc::of_selector(&s.sel, st.k)).collect::<Result<_, _>>()?;
        let proof_words =
            proof_words_len(&plan.degs, st.nf).ok_or_else(|| format!("{NAME_ZC_GPU}: proof length overflows"))?;
        let h = Kc2HostStatement {
            k: st.k,
            nf: st.nf,
            plan_word: st.plan as u32,
            gate_mono: csr.g_ptr.clone(),
            gate_sel: csr.gate_sel.clone(),
            mono_fac: csr.t_ptr.clone(),
            mono_coef: csr.mono_coef_e3(),
            fac_atom: csr.fac_atom_u32(),
            fac_exp: csr.fac_exp_u32(),
            sels,
            t_of: (0..st.nf).map(|a| plan.t_of(a)).collect(),
            atoms: st.layout.atom_specs(st.k),
            mask_oracle: st.layout.oracle,
            blocks: st.layout.blocks.clone(),
            homes: st.layout.homes.clone(),
            degs: plan.degs,
            proof_words,
        };
        h.check_shape()?;
        Ok(h)
    }

    /// Every count, length, offset and value the C side reads, so no read
    /// runs past a host array or a selector table.
    fn check_shape(&self) -> Result<(), String> {
        let refuse = |why: String| Err(format!("{NAME_ZC_GPU}: host statement refused: {why}"));
        let (k, nf, ng) = (self.k, self.nf, self.ngates());
        if !(2..=ZC_MAX_VARS).contains(&k) {
            return refuse(format!("k = {k} off 2..={ZC_MAX_VARS}"));
        }
        if !(1..=KC2_NF_MAX).contains(&nf) || !(1..=KC2_G_MAX).contains(&ng) {
            return refuse(format!("nf {nf}, {ng} gates"));
        }
        if self.mono_coef.len() % 3 != 0 {
            return refuse(format!("{} coefficient words, not 3 per monomial", self.mono_coef.len()));
        }
        let (nm, nfa, ns) = (self.nmono(), self.nfac(), self.sels.len());
        if nm < ng || nm > KC2_M_MAX || nfa > KC2_F_MAX || ns > KC2_S_MAX {
            return refuse(format!("{nm} monomials, {nfa} factors, {ns} selectors"));
        }
        let lens = [
            ("gate_mono", self.gate_mono.len(), ng + 1),
            ("mono_fac", self.mono_fac.len(), nm + 1),
            ("fac_exp", self.fac_exp.len(), nfa),
            ("atoms", self.atoms.len(), nf),
            ("t_of", self.t_of.len(), nf),
            ("homes", self.homes.len(), nf),
            ("blocks", self.blocks.len(), k),
            ("degs", self.degs.len(), k),
        ];
        if let Some(&(what, got, want)) = lens.iter().find(|l| l.1 != l.2) {
            return refuse(format!("{what}: {got} entries, owed {want}"));
        }
        let offsets_ok = |p: &[u32], end: usize, strict: bool| {
            p[0] == 0 && p[p.len() - 1] as usize == end && p.windows(2).all(|w| w[0] < w[1] || (!strict && w[0] == w[1]))
        };
        if !offsets_ok(&self.gate_mono, nm, true) || !offsets_ok(&self.mono_fac, nfa, false) {
            return refuse("CSR offsets".into());
        }
        if self.mono_fac.windows(2).any(|w| (w[1] - w[0]) as usize > KC2_FAC_PER_MONO) {
            return refuse(format!("a monomial above {KC2_FAC_PER_MONO} factors"));
        }
        if self.mono_coef.iter().any(|&c| c >= P) {
            return refuse("a coefficient word >= p".into());
        }
        if self.fac_atom.iter().any(|&a| a as usize >= nf) || self.fac_exp.iter().any(|&e| !(1..=4).contains(&e)) {
            return refuse("a factor atom or exponent".into());
        }
        if self.gate_sel.iter().any(|&q| q != KC2_NONE && q as usize >= ns) {
            return refuse("a gate selector index".into());
        }
        if self.plan_word > 2 {
            return refuse(format!("plan word {}", self.plan_word));
        }
        if let Some(a) = self.atoms.iter().position(|s| s.log_size as usize > k) {
            return refuse(format!("atom {a} log size above k = {k}"));
        }
        if self.t_of.iter().any(|&t| t >= k) || self.degs.iter().any(|d| !(ZC_DEG_MIN..=ZC_DEG_MAX).contains(d)) {
            return refuse("a mask round or round degree".into());
        }
        let rows = 1u64 << k;
        for (q, d) in self.sels.iter().enumerate() {
            let ok = match d.kind {
                KC2_SEL_INTERVAL => {
                    d.table.is_empty()
                        && d.complement <= 1
                        && d.lo < d.hi
                        && d.hi <= rows
                        && !(d.complement == 1 && d.lo == 0 && d.hi == rows)
                }
                KC2_SEL_TABLE => {
                    d.complement == 0
                        && d.table.len() == 3usize << k
                        && d.table.iter().all(|&w| w < P)
                        && d.table.iter().any(|&w| w != 0)
                }
                _ => false,
            };
            if !ok {
                return refuse(format!("selector {q} (kind {}, {} table words)", d.kind, d.table.len()));
            }
        }
        if proof_words_len(&self.degs, nf) != Some(self.proof_words) {
            return refuse(format!("{} proof words", self.proof_words));
        }
        Ok(())
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn nf(&self) -> usize {
        self.nf
    }

    pub fn plan_word(&self) -> u32 {
        self.plan_word
    }

    pub fn ngates(&self) -> usize {
        self.gate_sel.len()
    }

    pub fn nmono(&self) -> usize {
        self.mono_coef.len() / 3
    }

    pub fn nfac(&self) -> usize {
        self.fac_atom.len()
    }

    pub fn gate_mono(&self) -> &[u32] {
        &self.gate_mono
    }

    pub fn gate_sel(&self) -> &[u32] {
        &self.gate_sel
    }

    pub fn mono_fac(&self) -> &[u32] {
        &self.mono_fac
    }

    pub fn mono_coef(&self) -> &[u64] {
        &self.mono_coef
    }

    pub fn fac_atom(&self) -> &[u32] {
        &self.fac_atom
    }

    pub fn fac_exp(&self) -> &[u32] {
        &self.fac_exp
    }

    pub fn sels(&self) -> &[Kc2SelDesc] {
        &self.sels
    }

    pub fn atoms(&self) -> &[AtomSpec] {
        &self.atoms
    }

    pub fn mask_oracle(&self) -> u32 {
        self.mask_oracle
    }

    pub fn blocks(&self) -> &[u64] {
        &self.blocks
    }

    pub fn homes(&self) -> &[u64] {
        &self.homes
    }

    pub fn degs(&self) -> &[usize] {
        &self.degs
    }

    pub fn t_of(&self) -> &[usize] {
        &self.t_of
    }

    pub fn proof_words(&self) -> usize {
        self.proof_words
    }

    /// Cells of the round block of a degree-`d` round.
    pub fn block_cells(d: usize) -> u64 {
        if d <= 3 { 16 } else { 32 }
    }
}

// ---- The device plan

#[cfg(feature = "cuda_kernels")]
impl A17DevWord for ZkmlTvZcTx {}

/// Work scrubs that failed (sticky, process-wide).
#[cfg(feature = "cuda_kernels")]
static ZC_SCRUB_FAILURES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "cuda_kernels")]
pub fn zc_scrub_failures() -> u64 {
    ZC_SCRUB_FAILURES.load(Ordering::Relaxed)
}

#[cfg(feature = "cuda_kernels")]
fn sync0(site: &str) -> Result<(), String> {
    // SAFETY: synchronizes stream 0; no pointer arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 {
        return Err(format!("{NAME_ZC_GPU}::{site}: stream sync failed (rc={rc})"));
    }
    Ok(())
}

/// 1 committed oracle on device: its cells in a secret buffer.
#[cfg(feature = "cuda_kernels")]
pub struct ZcDevOracle<'a> {
    pub oracle: u32,
    pub cells: &'a A17DevBuf<u64>,
}

/// Owns the C++ plan; destroyed after stream 0 drains.
#[cfg(feature = "cuda_kernels")]
struct PlanHandle(*mut ZkmlTvKc2Plan);

#[cfg(feature = "cuda_kernels")]
impl Drop for PlanHandle {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        if sync0("plan drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        // SAFETY: `self.0` came from `zkml_tv_kc2_zc_plan_create` and is freed once.
        unsafe { zkml_tv_kc2_zc_plan_destroy(self.0) };
        self.0 = null_mut();
    }
}

/// A ready kc2 plan with its secret work, public proof and chain buffers.
/// It borrows the oracle buffers the plan reads for its whole life.
#[cfg(feature = "cuda_kernels")]
pub struct Kc2ZcPlanDev<'a> {
    plan: PlanHandle,
    work: A17DevBuf<u64>,
    proof: A17DevBuf<u64>,
    tx: A17DevBuf<ZkmlTvZcTx>,
    work_bytes: usize,
    k: usize,
    nf: usize,
    degs: Vec<usize>,
    _oracles: PhantomData<&'a A17DevBuf<u64>>,
}

#[cfg(feature = "cuda_kernels")]
impl<'a> Kc2ZcPlanDev<'a> {
    /// The plan of `csr` (checked equal to `st`) over `oracles`: 1 secret
    /// buffer per oracle id, the mask oracle included.
    pub fn from_opt_lean_csr(csr: &OptLeanCsr, st: &ZcStatement, oracles: &[ZcDevOracle<'a>]) -> Result<Self, String> {
        Self::from_host(&Kc2HostStatement::from_opt_lean_csr(csr, st)?, oracles)
    }

    pub fn from_host(h: &Kc2HostStatement, oracles: &[ZcDevOracle<'a>]) -> Result<Self, String> {
        h.check_shape()?;
        for (i, o) in oracles.iter().enumerate() {
            if oracles[..i].iter().any(|p| p.oracle == o.oracle) {
                return Err(format!("{NAME_ZC_GPU}: oracle {} supplied twice", o.oracle));
            }
            if !o.cells.is_secret() {
                return Err(format!("{NAME_ZC_GPU}: oracle {} buffer is not secret (R-SC3)", o.oracle));
            }
            if o.cells.is_empty() {
                return Err(format!("{NAME_ZC_GPU}: oracle {} buffer is empty", o.oracle));
            }
        }
        let find = |id: u32| {
            oracles.iter().find(|o| o.oracle == id).ok_or_else(|| format!("{NAME_ZC_GPU}: oracle {id} not supplied"))
        };
        let inside = |what: String, at: u64, n: u64, cells: usize| {
            if n == 0 || at % n != 0 || at.checked_add(n).is_none_or(|e| e > cells as u64) {
                return Err(format!("{NAME_ZC_GPU}: {what} [{at}, +{n}) off a {cells}-cell oracle or unaligned"));
            }
            Ok(())
        };
        let mask = find(h.mask_oracle)?;
        let mut atoms = Vec::with_capacity(h.nf);
        for (a, s) in h.atoms.iter().enumerate() {
            let o = find(s.oracle)?;
            let n = 1u64.checked_shl(s.log_size).unwrap_or(0);
            inside(format!("atom {a}"), s.offset, n, o.cells.len())?;
            atoms.push(ZkmlTvKc2Atom {
                base: o.cells.as_ptr(),
                offset: s.offset,
                ncells: o.cells.len() as u64,
                oracle: s.oracle,
                log_size: s.log_size as u8,
                pad: [0; 3],
            });
        }
        for (j, (&b, &d)) in h.blocks.iter().zip(&h.degs).enumerate() {
            inside(format!("round block {j}"), b, Kc2HostStatement::block_cells(d), mask.cells.len())?;
        }
        for (a, &at) in h.homes.iter().enumerate() {
            inside(format!("home group {a}"), at, 4, mask.cells.len())?;
        }
        // plan_create copies the table values into plan memory
        let mut tabs: Vec<A17DevBuf<u64>> = Vec::new();
        let mut sels = Vec::with_capacity(h.sels.len());
        for d in &h.sels {
            let vals = if d.kind == KC2_SEL_TABLE {
                let mut b = A17DevBuf::<u64>::alloc(d.table.len(), false)?;
                b.upload_prefix(&d.table)?;
                let p = b.as_ptr();
                tabs.push(b);
                p
            } else {
                null()
            };
            sels.push(ZkmlTvKc2Sel { kind: d.kind, complement: d.complement, lo: d.lo, hi: d.hi, vals });
        }
        let u32_of = |n: usize, what: &str| u32::try_from(n).map_err(|_| format!("{NAME_ZC_GPU}: {what} {n} past u32"));
        let nfac = h.nfac();
        let stmt = ZkmlTvKc2Statement {
            k: u32_of(h.k, "k")?,
            nf: u32_of(h.nf, "nf")?,
            ngates: u32_of(h.ngates(), "ngates")?,
            nmono: u32_of(h.nmono(), "nmono")?,
            nfac: u32_of(nfac, "nfac")?,
            nsel: u32_of(sels.len(), "nsel")?,
            plan: h.plan_word,
            pad: 0,
            gate_mono: h.gate_mono.as_ptr(),
            gate_sel: h.gate_sel.as_ptr(),
            mono_fac: h.mono_fac.as_ptr(),
            mono_coef: h.mono_coef.as_ptr(),
            fac_atom: if nfac == 0 { null() } else { h.fac_atom.as_ptr() },
            fac_exp: if nfac == 0 { null() } else { h.fac_exp.as_ptr() },
            atoms: atoms.as_ptr(),
            sels: if sels.is_empty() { null() } else { sels.as_ptr() },
            mask_round: null(),
            mask_cells: mask.cells.as_ptr(),
            nmask: mask.cells.len() as u64,
            mask_oracle: u64::from(h.mask_oracle),
            blocks: h.blocks.as_ptr(),
            homes: h.homes.as_ptr(),
        };
        let mut raw: *mut ZkmlTvKc2Plan = null_mut();
        // SAFETY: `check_shape` holds, so every array in `stmt` has the length
        // its count says, and each pointer is live for the call.
        let rc = unsafe { zkml_tv_kc2_zc_plan_create(&stmt, &mut raw) };
        drop(tabs);
        if rc != 0 || raw.is_null() {
            return Err(format!("{NAME_ZC_GPU}: plan_create refused: {} (rc={rc})", zc_err_name(rc)));
        }
        let plan = PlanHandle(raw);
        // SAFETY: `plan.0` is a live plan.
        let words = unsafe { zkml_tv_kc2_zc_proof_words(plan.0) };
        if usize::try_from(words).ok() != Some(h.proof_words) {
            return Err(format!("{NAME_ZC_GPU}: plan proof words {words}, Rust plan owes {}", h.proof_words));
        }
        for (j, &d) in h.degs.iter().enumerate() {
            // SAFETY: `plan.0` is a live plan; `j < k`.
            let got = unsafe { zkml_tv_kc2_zc_round_degree(plan.0, j as u32) };
            if usize::try_from(got).ok() != Some(d) {
                return Err(format!("{NAME_ZC_GPU}: plan round {j} degree {got}, Rust plan owes {d}"));
            }
        }
        // SAFETY: `plan.0` is a live plan.
        let need = unsafe { zkml_tv_kc2_zc_work_bytes(plan.0) };
        let words8 = need.div_ceil(8);
        let work_bytes = words8.checked_mul(8).filter(|&b| b > 0);
        let work_bytes = work_bytes.ok_or_else(|| format!("{NAME_ZC_GPU}: plan reports {need} work bytes"))?;
        let work = A17DevBuf::<u64>::alloc(words8, true)?;
        if work.as_ptr() as usize & 255 != 0 {
            return Err(format!("{NAME_ZC_GPU}: work buffer not 256-byte aligned"));
        }
        let proof = A17DevBuf::<u64>::alloc(h.proof_words, false)?;
        let tx = A17DevBuf::<ZkmlTvZcTx>::alloc(1, false)?;
        Ok(Kc2ZcPlanDev {
            plan,
            work,
            proof,
            tx,
            work_bytes,
            k: h.k,
            nf: h.nf,
            degs: h.degs.clone(),
            _oracles: PhantomData,
        })
    }

    pub fn proof_words(&self) -> usize {
        self.proof.len()
    }

    pub fn work_bytes(&self) -> usize {
        self.work_bytes
    }

    pub fn degs(&self) -> &[usize] {
        &self.degs
    }

    /// 1 proof from the state of `ch` (which does not move): the proof and
    /// the device chain state after `sc/finals`. Only public words come back.
    pub fn prove_to_rust_proof<F: FsChain + ?Sized>(&mut self, ch: &F) -> Result<(ZcProof, ZcTxState), String> {
        if !self.work.is_secret() {
            return Err(format!("{NAME_ZC_GPU}: work buffer is not secret (R-SC3)"));
        }
        let tx0 = ZcTxState::of_chain(ch)?;
        let want = zc_squeezes(self.k)
            .and_then(|n| tx0.idx.checked_add(n))
            .ok_or_else(|| format!("{NAME_ZC_GPU}: chain index {} cannot take the proof's squeezes", tx0.idx))?;
        self.tx.upload_prefix(&[tx0.to_ffi()])?;
        // 0xFF.. is above p: a word the prover does not write is refused
        self.proof.memset_prefix(self.proof.len(), 0xFF)?;
        let io = ZkmlTvKc2DevIO {
            tx: self.tx.as_mut_ptr(),
            proof: self.proof.as_mut_ptr(),
            work: self.work.as_mut_ptr() as *mut c_void,
            work_bytes: self.work_bytes,
        };
        // SAFETY: the plan, the oracles it reads and the 3 io buffers are live.
        let rc = unsafe { zkml_tv_kc2_zc_prove_dev(self.plan.0, &io, null_mut()) };
        let ran = sync0("prove");
        let scrub = self.scrub_work();
        if rc != 0 || ran.is_err() || scrub.is_err() {
            let mut why = vec![format!("prove_dev {} (rc={rc})", zc_err_name(rc))];
            why.extend(ran.err());
            why.push(scrub.err().unwrap_or_else(|| "work scrubbed".into()));
            return Err(format!("{NAME_ZC_GPU}: proof refused: {}", why.join("; ")));
        }
        let mut words = vec![0u64; self.proof.len()];
        self.proof.download_prefix(&mut words)?;
        let mut t = [ZkmlTvZcTx::default()];
        self.tx.download_prefix(&mut t)?;
        let tx1 = ZcTxState::from_ffi(&t[0]);
        if tx1.idx != want {
            return Err(format!("{NAME_ZC_GPU}: device chain at squeeze {}, owed {want}", tx1.idx));
        }
        let pf = proof_from_words(&words, &self.degs, self.nf)?;
        Ok((pf, tx1))
    }

    /// R-SC3: zero the whole work buffer on stream 0, then drain the stream.
    fn scrub_work(&mut self) -> Result<(), String> {
        // A pending launch error must not read as a failed memset.
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        // SAFETY: `work` holds `work_bytes` of live device memory.
        let rc = unsafe { zkml_tv_deg5_zc_scrub_dev(self.work.as_mut_ptr() as *mut c_void, self.work_bytes, null_mut()) };
        let mut bad = Vec::new();
        if rc != 0 {
            bad.push(format!("scrub {} (rc={rc})", zc_err_name(rc)));
        }
        if let Err(e) = sync0("scrub") {
            bad.push(e);
        }
        if !bad.is_empty() {
            ZC_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return Err(format!("{NAME_ZC_GPU}: work scrub failed: {}", bad.join("; ")));
        }
        Ok(())
    }

    /// Fill the work with `byte` (gate tests: the scrub must zero it).
    #[cfg(any(test, feature = "test-support"))]
    pub fn poison_work_for_gate_test(&mut self, byte: u8) -> Result<(), String> {
        self.work.memset_prefix(self.work.len(), byte)
    }

    /// Whether every work byte is 0 (gate tests only; absent from record builds).
    #[cfg(any(test, feature = "test-support"))]
    pub fn work_is_zero_for_gate_test(&self) -> Result<bool, String> {
        let mut w = vec![1u64; self.work.len()];
        self.work.download_secret_for_gate_test(&mut w)?;
        Ok(w.iter().all(|&x| x == 0))
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for Kc2ZcPlanDev<'_> {
    fn drop(&mut self) {
        if sync0("drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        let _ = self.scrub_work();
    }
}

#[cfg(test)]
mod tests {
    // the fixture helpers serve the live tests of the CUDA build
    #![cfg_attr(not(feature = "cuda_kernels"), allow(dead_code, unused_imports))]
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use zkml_reduction::fasr_next::fs::{Blake3Chain, Tag};
    use zkml_reduction::tv::deg5_zc::prover::{oracle_cell_map, ZcMasks};
    use zkml_reduction::tv::deg5_zc::{MaskPlan, ZcPlan, KC2_MAGIC};
    use zkml_reduction::tv::fp32_rne_ref as r;
    use zkml_reduction::tv::opt_lean_gates::{
        bridge_atom, build_gain_dyadic_spec, build_opt_lean_circuit, eval_csr_gate_at_row, gain_cells, gain_field,
        otail_domain_ok, scalar_atom, DecayMode, OptLeanCircuit, OptLeanPlacement, RowSet, TvOptLeanPubs,
        BR_W8_FIELD, SC_CE, SC_CF, SC_ST,
    };
    use zkml_reduction::tv::opt_lean_ref::{self as lr, LeanParamRecord, ParamIn, StepIn};
    use zkml_reduction::tv::SplitMix;

    const K: usize = 6;
    const ROWS: usize = 1 << K;
    const DATA: u32 = 0x8FFF;
    const MASK: u32 = 15;
    const TOP_BITS: u32 = 2;
    /// K/V tiles at the ends of the A11 domain, then the gain and pad tiles.
    const TILE_ST: [i32; 4] = [-9, 126, 0, 0];
    const KV_ROWS: usize = 32;
    const GAIN_ROWS: usize = 8;
    const RECIPE: (f32, f32, f32, f32, f32) = (3e-4, 0.1, 0.9, 0.95, 1e-8);
    const GAINS: [f32; GAIN_ROWS] = [1.0, 0.875, -0.25, 0.0, 3.5, 1.5e-3, 2.0, 0.5];
    const ROOT: Tag = Tag::new(b"tv/zc_gpu_test_root");

    /// The decay rows and gain rows of 1 chunk-16 form.
    struct Spec {
        name: &'static str,
        mode: DecayMode,
        gain: RowSet,
    }

    /// Interval selectors: decay on `[0, 32)`, gains on `[32, 40)`.
    fn interval_spec() -> Spec {
        Spec {
            name: "interval",
            mode: DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: KV_ROWS as u64 }),
            gain: RowSet::Interval { lo: KV_ROWS as u64, hi: (KV_ROWS + GAIN_ROWS) as u64 },
        }
    }

    /// Table selectors: decay on the even rows of `[0, 32)`, gains on `[32, 40)`.
    fn table_spec() -> Spec {
        let dm = RowSet::Table((0..ROWS).map(|x| x < KV_ROWS && x % 2 == 0).collect());
        let gain = RowSet::Table((0..ROWS).map(|x| (KV_ROWS..KV_ROWS + GAIN_ROWS).contains(&x)).collect());
        Spec { name: "table", mode: DecayMode::MixedDecay(dm), gain }
    }

    fn decays(spec: &Spec, x: usize) -> bool {
        match &spec.mode {
            DecayMode::MixedDecay(t) => t.contains(x),
            DecayMode::UniformDecay(b) => *b,
        }
    }

    /// Chunk 16 at `k = 6`: K/V rows `[0, 32)` in tiles of `s_T` -9 and 126,
    /// gains on `[32, 40)`, zero padding on `[40, 64)`.
    struct Chunk16 {
        st: StepIn,
        ps: Vec<ParamIn>,
        recs: Vec<LeanParamRecord>,
    }

    fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
        let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
        let s = if signed { r.below(2) as u32 } else { 0 };
        (s << 31) | (e << 23) | r.below(1 << 23) as u32
    }

    fn chunk16(spec: &Spec) -> Chunk16 {
        let (lr_, wd, b1, b2, eps) = RECIPE;
        let hyper = r::adam_hyper(2, lr_.to_bits(), wd.to_bits(), b1.to_bits(), b2.to_bits(), eps.to_bits()).expect("hyper");
        let st = StepIn { hyper, c: 0.5f32.to_bits(), s_t: 0 };
        let mut c = Chunk16 { st, ps: Vec::new(), recs: Vec::new() };
        let mut rng = SplitMix(0x0E57_C216);
        let mut tries = 0;
        while c.ps.len() < ROWS {
            tries += 1;
            assert!(tries < 200_000, "{}: chunk 16 rows do not pack", spec.name);
            let x = c.ps.len();
            let s = TILE_ST[x >> (K - TOP_BITS as usize)];
            let mut p = ParamIn {
                w: rw(&mut rng, 105, 127, true),
                m: rw(&mut rng, 95, 118, true),
                v: rw(&mut rng, 70, 105, false),
                g: rw(&mut rng, 95, 118, true),
                dmask: decays(spec, x),
            };
            if x < KV_ROWS {
                p.w = rw(&mut rng, (121 - s).clamp(1, 254) as u32, (135 - s).clamp(1, 254) as u32, true);
            } else if spec.gain.contains(x) {
                p.w = GAINS[x - KV_ROWS].to_bits();
            } else {
                p = ParamIn { w: 0, m: 0, v: 0, g: 0, dmask: false };
            }
            match lr::pack_param_record(&p, &StepIn { s_t: s, ..st }) {
                Ok(rec) => {
                    c.ps.push(p);
                    c.recs.push(rec);
                }
                Err(_) => assert!(x < KV_ROWS + GAIN_ROWS, "{}: padding row {x} must pack", spec.name),
            }
        }
        c
    }

    fn circuit(spec: &Spec, c: &Chunk16) -> OptLeanCircuit {
        let place = OptLeanPlacement::stand_in_tiled(K, DATA, MASK, TOP_BITS);
        let pubs = TvOptLeanPubs::from_device_words(&c.st.hyper.words()).expect("8 words");
        let mut circ = build_opt_lean_circuit(&pubs, &spec.mode, K, &place).expect("build");
        let home = OptLeanPlacement::stand_in_gain_home(K, DATA);
        circ.attach_gain(build_gain_dyadic_spec(K, spec.gain.clone(), home).expect("gain")).expect("attach gain");
        circ
    }

    /// The atoms of every row; MR14 holds the gain value on gain rows.
    fn rows_of(spec: &Spec, c: &Chunk16) -> Vec<Vec<u64>> {
        (0..ROWS)
            .map(|x| {
                let a = &c.recs[x].atoms;
                let mut v = c.recs[x].cells.clone();
                v.extend([a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field, a.c, a.c_e, a.c_f, a.s_t]);
                if spec.gain.contains(x) {
                    v[bridge_atom(BR_W8_FIELD)] = gain_field(c.ps[x].w);
                }
                v.extend(gain_cells(c.ps[x].w));
                v
            })
            .collect()
    }

    /// Every gate and leaf of every row holds: the count checked.
    fn honest_checks(circ: &OptLeanCircuit, rows: &[Vec<u64>]) -> usize {
        rows.iter()
            .enumerate()
            .map(|(x, v)| {
                let s = |i: usize| v[scalar_atom(i)];
                assert!(otail_domain_ok(s(SC_CE), s(SC_CF), s(SC_ST)).is_ok(), "row {x}: O_tail domain");
                circ.check_row(x, &|a| B::from(v[a])).unwrap_or_else(|e| panic!("row {x} refused: {e:?}"))
            })
            .sum()
    }

    fn columns(circ: &OptLeanCircuit, rows: &[Vec<u64>]) -> Vec<Vec<B>> {
        (0..circ.nf())
            .map(|a| {
                let s = circ.atoms[a];
                let sh = K - s.log_size as usize;
                assert!((0..ROWS).all(|x| rows[x][a] == rows[(x >> sh) << sh][a]), "atom {a} differs inside a tile");
                (0..1usize << s.log_size).map(|c| B::from(rows[c << sh][a])).collect()
            })
            .collect()
    }

    fn masks(plan: &ZcPlan, nf: usize, seed: u64) -> ZcMasks {
        let mut rng = SplitMix(seed);
        ZcMasks::from_fn(plan, nf, || B::from(rng.below(P))).expect("masks")
    }

    /// The test chain with the committed cells absorbed in place of a root.
    fn chain_of(cells: &[(u32, Vec<B>)]) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"tv-deg5-zc-gpu-test", 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32]);
        for (o, c) in cells {
            let mut b = Vec::with_capacity(12 + 8 * c.len());
            b.extend_from_slice(&o.to_le_bytes());
            b.extend_from_slice(&(c.len() as u64).to_le_bytes());
            c.iter().for_each(|&x| b.extend_from_slice(&canon(x).to_le_bytes()));
            ch.absorb(ROOT, &b);
        }
        ch
    }

    struct Fixture {
        circ: OptLeanCircuit,
        st: ZcStatement,
        csr: OptLeanCsr,
        plan: ZcPlan,
        rows: Vec<Vec<u64>>,
        cols: Vec<Vec<B>>,
    }

    fn fixture(spec: &Spec) -> Fixture {
        let c = chunk16(spec);
        let circ = circuit(spec, &c);
        let st = circ.kc2_statement(MaskPlan::Last).expect("kc2 statement");
        let csr = circ.csr();
        let plan = st.resolve().expect("plan");
        let rows = rows_of(spec, &c);
        let cols = columns(&circ, &rows);
        Fixture { circ, st, csr, plan, rows, cols }
    }

    /// Gates of the CSR that row `x` breaks at the atom values `v`.
    fn broken_gates(f: &Fixture, x: usize, v: &[u64]) -> usize {
        let atom = |a: usize| B::from(v[a]);
        (0..f.csr.ngates())
            .filter(|&g| {
                let q = f.csr.gate_sel[g];
                (q == KC2_NONE || f.circ.sel_on(f.csr.sels[q as usize].kind, x))
                    && eval_csr_gate_at_row(&f.csr, g, &atom) != B::from(0u64)
            })
            .count()
    }

    fn selector_of(d: &Kc2SelDesc, k: usize) -> Selector {
        if d.kind == KC2_SEL_INTERVAL {
            return Selector::Interval { lo: d.lo, hi: d.hi, complement: d.complement == 1 };
        }
        assert_eq!(d.table.len(), 3usize << k);
        let row = |w: &[u64]| E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).expect("3 coords");
        Selector::Table(d.table.chunks_exact(3).map(row).collect())
    }

    /// `enc` as `kc2_resolve` builds it from the ABI arrays.
    fn abi_encode(h: &Kc2HostStatement, plan_word: u64) -> Vec<u8> {
        fn put(o: &mut Vec<u8>, x: u64) {
            o.extend_from_slice(&x.to_le_bytes());
        }
        let mut o = Vec::new();
        let qid: Vec<[u8; 32]> = h.sels.iter().map(|d| selector_of(d, h.k).kc2_id()).collect();
        let (mut wsrc, mut wof) = (Vec::<usize>::new(), Vec::with_capacity(h.ngates()));
        for &q in &h.gate_sel {
            if q == KC2_NONE {
                wof.push(KC2_NO_SEL);
                continue;
            }
            let w = match wsrc.iter().position(|&s| qid[s] == qid[q as usize]) {
                Some(w) => w,
                None => {
                    wsrc.push(q as usize);
                    wsrc.len() - 1
                }
            };
            wof.push(w as u64);
        }
        let head = [KC2_MAGIC, h.k as u64, h.nf as u64, plan_word, h.ngates() as u64, h.nmono() as u64];
        head.into_iter().chain([h.nfac() as u64, wsrc.len() as u64]).for_each(|x| put(&mut o, x));
        for g in 0..h.ngates() {
            put(&mut o, wof[g]);
            put(&mut o, u64::from(h.gate_mono[g + 1] - h.gate_mono[g]));
            for m in h.gate_mono[g] as usize..h.gate_mono[g + 1] as usize {
                h.mono_coef[3 * m..3 * m + 3].iter().for_each(|&c| put(&mut o, c));
                put(&mut o, u64::from(h.mono_fac[m + 1] - h.mono_fac[m]));
                for f in h.mono_fac[m] as usize..h.mono_fac[m + 1] as usize {
                    put(&mut o, u64::from(h.fac_atom[f]));
                    put(&mut o, u64::from(h.fac_exp[f]));
                }
            }
        }
        for (a, s) in h.atoms.iter().enumerate() {
            for x in [u64::from(s.oracle), s.offset, u64::from(s.log_size), h.t_of[a] as u64] {
                put(&mut o, x);
            }
        }
        wsrc.iter().for_each(|&q| o.extend_from_slice(&qid[q]));
        put(&mut o, u64::from(h.mask_oracle));
        h.blocks.iter().chain(&h.homes).for_each(|&c| put(&mut o, c));
        o
    }

    /// Host statements that break 1 shape rule each; `check_shape` must refuse all.
    fn malformed(good: &Kc2HostStatement) -> Vec<(&'static str, Kc2HostStatement)> {
        fn with(good: &Kc2HostStatement, f: impl FnOnce(&mut Kc2HostStatement)) -> Kc2HostStatement {
            let mut h = good.clone();
            f(&mut h);
            h
        }
        let iv = good.sels.iter().position(|d| d.kind == KC2_SEL_INTERVAL).expect("an interval selector");
        vec![
            ("k = 1", with(good, |h| h.k = 1)),
            ("k above ZC_MAX_VARS", with(good, |h| h.k = ZC_MAX_VARS + 1)),
            ("nf = 0", with(good, |h| h.nf = 0)),
            ("0 gates", with(good, |h| h.gate_sel.clear())),
            ("coefficient words not 3 per monomial", with(good, |h| h.mono_coef.truncate(h.mono_coef.len() - 1))),
            ("gate_mono length", with(good, |h| h.gate_mono.truncate(h.gate_mono.len() - 1))),
            ("mono_fac length", with(good, |h| h.mono_fac.truncate(h.mono_fac.len() - 1))),
            ("fac_exp length", with(good, |h| h.fac_exp.truncate(h.fac_exp.len() - 1))),
            ("atoms length", with(good, |h| h.atoms.truncate(h.atoms.len() - 1))),
            ("t_of length", with(good, |h| h.t_of.truncate(h.t_of.len() - 1))),
            ("blocks length", with(good, |h| h.blocks.truncate(h.blocks.len() - 1))),
            ("homes length", with(good, |h| h.homes.truncate(h.homes.len() - 1))),
            ("degs length", with(good, |h| h.degs.truncate(h.degs.len() - 1))),
            ("plan word 3", with(good, |h| h.plan_word = 3)),
            ("short table", with(good, |h| h.sels[iv].table = vec![1; (3usize << h.k) - 3])),
            ("short table as kind 2", with(good, |h| {
                h.sels[iv] = Kc2SelDesc { kind: KC2_SEL_TABLE, complement: 0, lo: 0, hi: 0, table: vec![1; (3usize << h.k) - 3] }
            })),
            ("table word >= p", with(good, |h| {
                h.sels[iv] = Kc2SelDesc { kind: KC2_SEL_TABLE, complement: 0, lo: 0, hi: 0, table: vec![P; 3usize << h.k] }
            })),
            ("log size above k", with(good, |h| h.atoms[0].log_size = h.k as u32 + 1)),
            ("gate selector index", with(good, |h| h.gate_sel[0] = h.sels.len() as u32)),
            ("factor atom", with(good, |h| h.fac_atom[0] = h.nf as u32)),
            ("factor exponent", with(good, |h| h.fac_exp[0] = 5)),
            ("coefficient word p", with(good, |h| h.mono_coef[0] = P)),
            ("proof words", with(good, |h| h.proof_words += 1)),
            ("empty gate", with(good, |h| h.gate_mono[1] = h.gate_mono[0])),
            ("interval lo = hi", with(good, |h| h.sels[iv].lo = h.sels[iv].hi)),
            ("round degree 8", with(good, |h| h.degs[0] = 8)),
            ("mask round k", with(good, |h| h.t_of[0] = h.k)),
            ("selector kind 1", with(good, |h| h.sels[iv].kind = 1)),
        ]
    }

    #[test]
    fn ffi_struct_layouts_match_deg5_zc_cu() {
        assert_eq!((size_of::<ZkmlTvZcTx>(), align_of::<ZkmlTvZcTx>()), (40, 8));
        assert_eq!((offset_of!(ZkmlTvZcTx, s), offset_of!(ZkmlTvZcTx, idx)), (0, 32));

        assert_eq!((size_of::<ZkmlTvKc2Atom>(), align_of::<ZkmlTvKc2Atom>()), (32, 8));
        let atom = [
            offset_of!(ZkmlTvKc2Atom, base),
            offset_of!(ZkmlTvKc2Atom, offset),
            offset_of!(ZkmlTvKc2Atom, ncells),
            offset_of!(ZkmlTvKc2Atom, oracle),
            offset_of!(ZkmlTvKc2Atom, log_size),
            offset_of!(ZkmlTvKc2Atom, pad),
        ];
        assert_eq!(atom, [0, 8, 16, 24, 28, 29]);

        assert_eq!((size_of::<ZkmlTvKc2Sel>(), align_of::<ZkmlTvKc2Sel>()), (32, 8));
        let sel = [
            offset_of!(ZkmlTvKc2Sel, kind),
            offset_of!(ZkmlTvKc2Sel, complement),
            offset_of!(ZkmlTvKc2Sel, lo),
            offset_of!(ZkmlTvKc2Sel, hi),
            offset_of!(ZkmlTvKc2Sel, vals),
        ];
        assert_eq!(sel, [0, 4, 8, 16, 24]);

        assert_eq!((size_of::<ZkmlTvKc2Statement>(), align_of::<ZkmlTvKc2Statement>()), (144, 8));
        let words = [
            offset_of!(ZkmlTvKc2Statement, k),
            offset_of!(ZkmlTvKc2Statement, nf),
            offset_of!(ZkmlTvKc2Statement, ngates),
            offset_of!(ZkmlTvKc2Statement, nmono),
            offset_of!(ZkmlTvKc2Statement, nfac),
            offset_of!(ZkmlTvKc2Statement, nsel),
            offset_of!(ZkmlTvKc2Statement, plan),
            offset_of!(ZkmlTvKc2Statement, pad),
        ];
        assert_eq!(words, [0, 4, 8, 12, 16, 20, 24, 28]);
        let ptrs = [
            offset_of!(ZkmlTvKc2Statement, gate_mono),
            offset_of!(ZkmlTvKc2Statement, gate_sel),
            offset_of!(ZkmlTvKc2Statement, mono_fac),
            offset_of!(ZkmlTvKc2Statement, mono_coef),
            offset_of!(ZkmlTvKc2Statement, fac_atom),
            offset_of!(ZkmlTvKc2Statement, fac_exp),
            offset_of!(ZkmlTvKc2Statement, atoms),
            offset_of!(ZkmlTvKc2Statement, sels),
            offset_of!(ZkmlTvKc2Statement, mask_round),
            offset_of!(ZkmlTvKc2Statement, mask_cells),
            offset_of!(ZkmlTvKc2Statement, nmask),
            offset_of!(ZkmlTvKc2Statement, mask_oracle),
            offset_of!(ZkmlTvKc2Statement, blocks),
            offset_of!(ZkmlTvKc2Statement, homes),
        ];
        assert_eq!(ptrs, [32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136]);

        assert_eq!((size_of::<ZkmlTvKc2DevIO>(), align_of::<ZkmlTvKc2DevIO>()), (32, 8));
        let io = [
            offset_of!(ZkmlTvKc2DevIO, tx),
            offset_of!(ZkmlTvKc2DevIO, proof),
            offset_of!(ZkmlTvKc2DevIO, work),
            offset_of!(ZkmlTvKc2DevIO, work_bytes),
        ];
        assert_eq!(io, [0, 8, 16, 24]);
        assert_eq!(size_of::<ZkmlTvKc2Plan>(), 0);
        assert_eq!(u64::from(KC2_NONE), KC2_NO_SEL);
    }

    #[test]
    fn host_statement_reproduces_the_rust_kc2_encoding() {
        for (spec, kind) in [(interval_spec(), KC2_SEL_INTERVAL), (table_spec(), KC2_SEL_TABLE)] {
            let f = fixture(&spec);
            let h = Kc2HostStatement::from_opt_lean_csr(&f.csr, &f.st).expect("host statement");
            assert_eq!(h.degs(), &f.plan.degs[..]);
            assert_eq!(Some(h.proof_words()), proof_words_len(&f.plan.degs, f.st.nf));
            let (scalars, tops) = (
                h.atoms().iter().filter(|s| s.log_size == 0).count(),
                h.atoms().iter().filter(|s| s.log_size > 0 && (s.log_size as usize) < K).count(),
            );
            assert!(scalars > 0 && tops > 0, "{}: scalar and top-slice atoms", spec.name);
            assert!(!h.sels().is_empty() && h.sels().iter().all(|d| d.kind() == kind), "{}: selector kinds", spec.name);
            let enc = abi_encode(&h, f.st.kc2_plan_word());
            assert_eq!(enc, f.st.kc2_encode(&f.plan), "{}: ABI arrays encode to the Rust kc2 encoding", spec.name);
            eprintln!(
                "TV_DEG5_ZC_GPU_HOST spec={} k={K} nf={} gates={} monos={} facs={} sels={} scalars={scalars} \
                 top_slices={tops} degs={:?} words={} enc_bytes={}",
                spec.name,
                h.nf(),
                h.ngates(),
                h.nmono(),
                h.nfac(),
                h.sels().len(),
                h.degs(),
                h.proof_words(),
                enc.len()
            );
        }
    }

    #[test]
    fn host_statement_refuses_a_csr_that_differs_from_the_statement() {
        let f = fixture(&interval_spec());
        assert!(Kc2HostStatement::from_opt_lean_csr(&f.csr, &f.st).is_ok(), "positive control");
        let selected = f.csr.gate_sel.iter().position(|&q| q != KC2_NONE).expect("a selected gate");
        let mut cases: Vec<(&str, OptLeanCsr, ZcStatement)> = Vec::new();
        let mut c = f.csr.clone();
        c.coeff[0] += B::from(1u64);
        cases.push(("coefficient", c, f.st.clone()));
        let mut c = f.csr.clone();
        let fi = (0..c.a_exp.len()).find(|&i| c.a_exp[i] == 1).expect("a linear factor");
        c.a_idx[fi] = (c.a_idx[fi] + 1) % f.st.nf as u16;
        cases.push(("factor atom", c, f.st.clone()));
        let mut c = f.csr.clone();
        c.gate_sel[selected] = KC2_NONE;
        cases.push(("dropped selector", c, f.st.clone()));
        let mut c = f.csr.clone();
        c.sels[0].id[0] ^= 1;
        cases.push(("selector id", c, f.st.clone()));
        let mut c = f.csr.clone();
        c.nf += 1;
        cases.push(("nf", c, f.st.clone()));
        let full = f.circ.statement(MaskPlan::Last).expect("full statement");
        cases.push(("Full bind", f.csr.clone(), full));
        let refused = cases.iter().filter(|(_, c, st)| Kc2HostStatement::from_opt_lean_csr(c, st).is_err()).count();
        assert_eq!(refused, cases.len());
        assert_eq!(refused, 6);
    }

    #[test]
    fn host_statement_shape_refuses_every_malformed_instance() {
        let f = fixture(&interval_spec());
        let good = Kc2HostStatement::from_opt_lean_csr(&f.csr, &f.st).expect("host statement");
        assert_eq!(good.check_shape(), Ok(()), "positive control");
        let bad = malformed(&good);
        for (name, h) in &bad {
            let e = h.check_shape().expect_err(name);
            assert!(e.contains("host statement refused"), "{name}: {e}");
        }
        assert_eq!(bad.len(), 28);
        eprintln!("TV_DEG5_ZC_GPU_SHAPE refused={}/{} positive=1", bad.len(), bad.len());
    }

    #[test]
    fn checked_sizes_refuse_overflow() {
        assert_eq!(zc_squeezes(K), Some(14));
        assert_eq!(zc_squeezes(ZC_MAX_VARS), Some(54));
        assert_eq!(zc_squeezes(ZC_MAX_VARS + 1), None);
        assert_eq!(proof_words_len(&[3, 5], 2), Some(3 * (1 + 8 + 2)));
        assert_eq!(proof_words_len(&[usize::MAX], 0), None);
        assert_eq!(proof_words_len(&[usize::MAX / 3], 0), None);
        assert!(proof_from_words(&[], &[usize::MAX], 0).is_err());
        let tab = Selector::Table(vec![E::from_coords(&[B::from(1u64), B::from(0u64), B::from(0u64)]).unwrap(); 4]);
        assert!(Kc2SelDesc::of_selector(&tab, 2).is_ok());
        assert!(Kc2SelDesc::of_selector(&tab, 3).is_err(), "row count");
        assert!(Kc2SelDesc::of_selector(&tab, ZC_MAX_VARS + 1).is_err(), "k above ZC_MAX_VARS");
        assert!(Kc2SelDesc::of_selector(&tab, usize::MAX).is_err(), "k past the shift");
    }

    #[test]
    fn proof_words_round_trip_and_refuse_bad_wires() {
        let (degs, nf) = (vec![3usize, 3, 5], 2usize);
        let mut rng = SplitMix(0xD5);
        let mut e = || E::from_coords(&[B::from(rng.below(P)), B::from(rng.below(P)), B::from(rng.below(P))]).unwrap();
        let pf = ZcProof { mu_t: e(), rounds: degs.iter().map(|&d| (0..d).map(|_| e()).collect()).collect(), finals: vec![e(), e()] };
        let w = proof_to_words(&pf);
        assert_eq!(Some(w.len()), proof_words_len(&degs, nf));
        assert_eq!(proof_from_words(&w, &degs, nf), Ok(pf));
        let mut bad = w.clone();
        bad[7] = P;
        assert!(proof_from_words(&bad, &degs, nf).is_err(), "word p refused");
        bad[7] = u64::MAX;
        assert!(proof_from_words(&bad, &degs, nf).is_err(), "poison word refused");
        assert!(proof_from_words(&w[1..], &degs, nf).is_err(), "short wire refused");
    }

    #[test]
    fn tx_state_maps_like_the_device_tx_hex() {
        let mut ch = Blake3Chain::new(b"tv-deg5-zc-gpu-tx", 7, <E as ChallengeField>::FIELD_ID, &[3u8; 32]);
        ch.absorb(ROOT, b"x");
        let _ = E::challenge(&mut ch, ROOT);
        let st = ZcTxState::of_chain(&ch).expect("state");
        let t = st.to_ffi();
        assert!((0..32).all(|i| (t.s[i >> 2] >> (8 * (i & 3))) as u8 == st.s[i]));
        assert_eq!((ZcTxState::from_ffi(&t), t.idx), (st, 1));
    }

    #[cfg(feature = "cuda_kernels")]
    mod dev {
        use super::*;
        use std::time::Instant;
        use zkml_reduction::fasr_next::fs::ext_bytes;
        use zkml_reduction::tv::deg5_zc::prover::{check_closings, prove_deg5_zc, OpenedAll, NAME_ZC_CLOSE};
        use zkml_reduction::tv::opt_lean_gates::{BR_W_NEXT, SC_C};

        trait AmbiguousIfDebug<A> {
            fn some_item() {}
        }
        impl<T: ?Sized> AmbiguousIfDebug<()> for T {}
        struct IsDebug;
        impl<T: ?Sized + std::fmt::Debug> AmbiguousIfDebug<IsDebug> for T {}
        trait AmbiguousIfClone<A> {
            fn some_item() {}
        }
        impl<T: ?Sized> AmbiguousIfClone<()> for T {}
        struct IsClone;
        impl<T: ?Sized + Clone> AmbiguousIfClone<IsClone> for T {}

        #[test]
        fn plan_is_neither_debug_nor_clone() {
            let _ = <Kc2ZcPlanDev<'static> as AmbiguousIfDebug<_>>::some_item;
            let _ = <Kc2ZcPlanDev<'static> as AmbiguousIfClone<_>>::some_item;
        }

        #[test]
        fn ffi_signatures_match_deg5_zc_cu() {
            let _create: unsafe extern "C" fn(*const ZkmlTvKc2Statement, *mut *mut ZkmlTvKc2Plan) -> c_int =
                zkml_tv_kc2_zc_plan_create;
            let _destroy: unsafe extern "C" fn(*mut ZkmlTvKc2Plan) = zkml_tv_kc2_zc_plan_destroy;
            let _work: unsafe extern "C" fn(*const ZkmlTvKc2Plan) -> usize = zkml_tv_kc2_zc_work_bytes;
            let _words: unsafe extern "C" fn(*const ZkmlTvKc2Plan) -> c_int = zkml_tv_kc2_zc_proof_words;
            let _deg: unsafe extern "C" fn(*const ZkmlTvKc2Plan, u32) -> c_int = zkml_tv_kc2_zc_round_degree;
            let _prove: unsafe extern "C" fn(*const ZkmlTvKc2Plan, *const ZkmlTvKc2DevIO, *mut c_void) -> c_int =
                zkml_tv_kc2_zc_prove_dev;
            let _scrub: unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> c_int = zkml_tv_deg5_zc_scrub_dev;
        }

        fn gpu_present() -> bool {
            // SAFETY: no arguments; reports whether a CUDA device answers.
            let has = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
            if !has {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
                assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set, no CUDA device");
                eprintln!("TV_DEG5_ZC_GPU SKIP no CUDA device");
            }
            has
        }

        fn upload(cells: &[(u32, Vec<B>)], secret: bool) -> Vec<(u32, A17DevBuf<u64>)> {
            cells
                .iter()
                .map(|(o, c)| {
                    let words: Vec<u64> = c.iter().map(|&x| canon(x)).collect();
                    let mut b = A17DevBuf::<u64>::alloc(words.len(), secret).expect("alloc");
                    b.upload_prefix(&words).expect("upload");
                    (*o, b)
                })
                .collect()
        }

        fn views(devs: &[(u32, A17DevBuf<u64>)]) -> Vec<ZcDevOracle<'_>> {
            devs.iter().map(|(o, b)| ZcDevOracle { oracle: *o, cells: b }).collect()
        }

        fn verdict(st: &ZcStatement, cells: &[(u32, Vec<B>)], pf: &ZcProof, tx: &ZcTxState) -> Result<usize, String> {
            let out = replay_on_host_chain(&mut chain_of(cells), st, pf, tx)?;
            check_closings(&OpenedAll { oracles: cells }, &out)
        }

        fn wire(p: &ZcProof) -> Vec<u8> {
            let mut v = vec![p.mu_t];
            p.rounds.iter().for_each(|r| v.extend_from_slice(r));
            v.extend_from_slice(&p.finals);
            ext_bytes(&v)
        }

        /// 1 GPU proof of `cols`, checked equal to the CPU proof.
        struct Twin {
            cells: Vec<(u32, Vec<B>)>,
            pf: ZcProof,
            tx: ZcTxState,
            words: usize,
            wire_bytes: usize,
            plan_ms: f64,
            prove_ms: f64,
        }

        /// GPU proof words, wire bytes and chain equal the CPU's; the work is
        /// 0 after the proof; a relaunch gives the same proof.
        fn gpu_twin(f: &Fixture, cols: &[Vec<B>], mk: &ZcMasks) -> Twin {
            let st = &f.st;
            let cells = oracle_cell_map(st, cols, mk).expect("cells");
            let ch0 = chain_of(&cells);
            let mut ch_cpu = ch0.clone();
            let pf_cpu = prove_deg5_zc(&mut ch_cpu, st, cols, mk).expect("CPU prove");
            let devs = upload(&cells, true);
            let oracles = views(&devs);
            let t = Instant::now();
            let mut dev = Kc2ZcPlanDev::from_opt_lean_csr(&f.csr, st, &oracles).expect("plan");
            let plan_ms = t.elapsed().as_secs_f64() * 1e3;
            dev.poison_work_for_gate_test(0xA5).expect("poison work");
            let t = Instant::now();
            let (pf, tx) = dev.prove_to_rust_proof(&ch0).expect("GPU prove");
            let prove_ms = t.elapsed().as_secs_f64() * 1e3;
            assert!(dev.work_is_zero_for_gate_test().expect("work read"), "R-SC3: work is 0 after the proof");
            let words = proof_to_words(&pf);
            assert_eq!(Some(words.len()), proof_words_len(&f.plan.degs, st.nf));
            assert_eq!(words, proof_to_words(&pf_cpu), "GPU proof words equal the CPU proof");
            assert_eq!(wire(&pf), wire(&pf_cpu), "GPU wire bytes equal the CPU wire bytes");
            assert_eq!(pf, pf_cpu);
            assert_eq!(ch_cpu.tx_state(), Some((tx.s, tx.idx)), "device chain equals the CPU chain");
            let (pf2, tx2) = dev.prove_to_rust_proof(&ch0).expect("GPU re-prove");
            assert_eq!((&pf2, tx2), (&pf, tx), "relaunch is deterministic");
            drop(dev);
            let wire_bytes = wire(&pf).len();
            Twin { cells, pf, tx, words: words.len(), wire_bytes, plan_ms, prove_ms }
        }

        /// Atom `a` cell `cell` set to `val`: the rows of `xs` that break a
        /// gate, and the verdict on the GPU proof of the forged witness.
        fn forged(f: &Fixture, mk: &ZcMasks, a: usize, cell: usize, val: u64, xs: std::ops::Range<usize>) -> (usize, Result<usize, String>) {
            let broken = xs
                .filter(|&x| {
                    let mut v = f.rows[x].clone();
                    v[a] = val;
                    broken_gates(f, x, &v) > 0
                })
                .count();
            let mut c2 = f.cols.clone();
            c2[a][cell] = B::from(val);
            let r = gpu_twin(f, &c2, mk);
            (broken, verdict(&f.st, &r.cells, &r.pf, &r.tx))
        }

        #[test]
        fn live_kc2_chunk16_honest_proof_equals_cpu_and_verifies() {
            if !gpu_present() {
                return;
            }
            let f = fixture(&interval_spec());
            let (st, nf) = (&f.st, f.st.nf);
            let checks = honest_checks(&f.circ, &f.rows);
            let mk = masks(&f.plan, nf, 0xC2_5EED);
            let r = gpu_twin(&f, &f.cols, &mk);
            assert_eq!(r.cells.iter().map(|e| e.0).collect::<Vec<_>>(), vec![MASK, DATA]);
            let closings = verdict(st, &r.cells, &r.pf, &r.tx);
            assert_eq!(closings, Ok(1 + nf), "production verifier and closings accept the GPU proof");

            let mut pf_t = r.pf.clone();
            pf_t.rounds[0][0] += E::from_coords(&[B::from(1u64), B::from(0u64), B::from(0u64)]).unwrap();
            assert!(verdict(st, &r.cells, &pf_t, &r.tx).is_err(), "tampered round value refused");

            // forged witnesses: a column bit, the scalar c, 1 tile of the s_T top slice
            let sig = Err(format!("{NAME_ZC_CLOSE}: sigma"));
            let wn = bridge_atom(BR_W_NEXT);
            let (b_wn, v_wn) = forged(&f, &mk, wn, 5, canon(f.cols[wn][5]) ^ 1, 5..6);
            assert_eq!((b_wn, &v_wn), (1, &sig), "w_next bit on row 5 refused at sigma");
            let sc = scalar_atom(SC_C);
            assert_eq!(f.circ.atoms[sc].log_size, 0, "c is a scalar atom");
            let (b_c, v_c) = forged(&f, &mk, sc, 0, canon(f.cols[sc][0]) ^ 1, 0..ROWS);
            assert!(b_c > 0, "the c flip breaks a gate");
            assert_eq!(v_c, sig, "scalar c bit refused at sigma");
            let sa = scalar_atom(SC_ST);
            assert_eq!(f.circ.atoms[sa].log_size, TOP_BITS, "s_T is a top slice");
            assert_eq!(f.cols[sa][1], B::from(126u64));
            let tile = 1usize << (K - TOP_BITS as usize);
            let (b_st, v_st) = forged(&f, &mk, sa, 1, 125, tile..2 * tile);
            assert_eq!((b_st, &v_st), (tile, &sig), "tile 1 s_T 126 -> 125 breaks all its rows, refused at sigma");

            // API refusals before any launch
            let devs = upload(&r.cells, true);
            let oracles = views(&devs);
            let pubs = upload(&r.cells, false);
            let mut api = 0usize;
            let r1 = Kc2ZcPlanDev::from_opt_lean_csr(&f.csr, st, &views(&pubs)).err().expect("public oracle refused");
            assert!(r1.contains("not secret"), "{r1}");
            api += 1;
            let full = f.circ.statement(MaskPlan::Last).expect("full statement");
            assert!(Kc2ZcPlanDev::from_opt_lean_csr(&f.csr, &full, &oracles).is_err(), "Full bind refused");
            api += 1;
            let data_only: Vec<ZcDevOracle<'_>> = views(&devs).into_iter().filter(|o| o.oracle == DATA).collect();
            assert!(Kc2ZcPlanDev::from_opt_lean_csr(&f.csr, st, &data_only).is_err(), "missing mask oracle refused");
            api += 1;
            let mut csr_bad = f.csr.clone();
            csr_bad.coeff[0] += B::from(1u64);
            assert!(Kc2ZcPlanDev::from_opt_lean_csr(&csr_bad, st, &oracles).is_err(), "CSR mismatch refused");
            api += 1;
            assert_eq!(zc_scrub_failures(), 0);

            eprintln!(
                "TV_DEG5_ZC_GPU_LIVE spec=interval k={K} nf={nf} gates={} rows={ROWS} honest_checks={checks} \
                 tiles_sT={TILE_ST:?} degs={:?} proof_words={} wire_bytes={} gpu_eq_cpu=1 chain_eq=1 closings={}/{} \
                 work_zero=1 relaunch_eq=1 tamper=REFUSED neg_w_next=REFUSED(sigma) neg_scalar_c=REFUSED(sigma,{b_c} rows) \
                 neg_top_slice_sT=REFUSED(sigma,{b_st} rows) api_refusals={api}/4 scrub_failures={} plan_ms={:.2} \
                 prove_ms={:.2}",
                f.csr.ngates(),
                f.plan.degs,
                r.words,
                r.wire_bytes,
                closings.unwrap(),
                1 + nf,
                zc_scrub_failures(),
                r.plan_ms,
                r.prove_ms,
            );
        }

        #[test]
        fn live_kc2_table_selectors_upload_drop_and_verify() {
            if !gpu_present() {
                return;
            }
            let f = fixture(&table_spec());
            let (st, nf) = (&f.st, f.st.nf);
            let h = Kc2HostStatement::from_opt_lean_csr(&f.csr, st).expect("host statement");
            let tables = h.sels().iter().filter(|d| d.kind() == KC2_SEL_TABLE).count();
            assert_eq!((tables, h.sels().len()), (4, 4), "4 table selectors");
            assert!(h.sels().iter().all(|d| d.table().len() == 3 * ROWS));
            let checks = honest_checks(&f.circ, &f.rows);
            let mk = masks(&f.plan, nf, 0x7AB1E);
            let r = gpu_twin(&f, &f.cols, &mk);
            let closings = verdict(st, &r.cells, &r.pf, &r.tx);
            assert_eq!(closings, Ok(1 + nf), "table selectors: production verifier and closings accept");
            let wn = bridge_atom(BR_W_NEXT);
            let (b_wn, v_wn) = forged(&f, &mk, wn, 4, canon(f.cols[wn][4]) ^ 1, 4..5);
            assert_eq!((b_wn, v_wn), (1, Err(format!("{NAME_ZC_CLOSE}: sigma"))), "w_next bit on decayed row 4");
            assert_eq!(zc_scrub_failures(), 0);
            eprintln!(
                "TV_DEG5_ZC_GPU_TABLE k={K} nf={nf} gates={} table_sels={tables} table_words={} honest_checks={checks} \
                 degs={:?} proof_words={} gpu_eq_cpu=1 chain_eq=1 closings={}/{} work_zero=1 relaunch_eq=1 \
                 neg_w_next=REFUSED(sigma) scrub_failures={} prove_ms={:.2}",
                f.csr.ngates(),
                tables * 3 * ROWS,
                f.plan.degs,
                r.words,
                closings.unwrap(),
                1 + nf,
                zc_scrub_failures(),
                r.prove_ms,
            );
        }

        #[test]
        fn live_from_host_refuses_malformed_statements_before_any_allocation() {
            if !gpu_present() {
                return;
            }
            let f = fixture(&interval_spec());
            let mk = masks(&f.plan, f.st.nf, 0xBAD5);
            let cells = oracle_cell_map(&f.st, &f.cols, &mk).expect("cells");
            let devs = upload(&cells, true);
            let oracles = views(&devs);
            let good = Kc2HostStatement::from_opt_lean_csr(&f.csr, &f.st).expect("host statement");
            assert!(Kc2ZcPlanDev::from_host(&good, &oracles).is_ok(), "positive control");
            let bad = malformed(&good);
            for (name, h) in &bad {
                let e = Kc2ZcPlanDev::from_host(h, &oracles).err().unwrap_or_else(|| panic!("{name}: accepted"));
                assert!(e.contains("host statement refused"), "{name}: refused late: {e}");
            }
            assert_eq!(zc_scrub_failures(), 0);
            eprintln!("TV_DEG5_ZC_GPU_FROM_HOST refused={}/{} positive=1 scrub_failures=0", bad.len(), bad.len());
        }
    }
}
