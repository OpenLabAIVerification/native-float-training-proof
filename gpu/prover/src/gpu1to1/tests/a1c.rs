#![cfg(test)]
//! A1C: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
#![allow(dead_code, unused_imports)]

use crate::gpu1to1::model::a1c::{
    fill_cols, fused_col_msg_model, fused_sm_msg_model, honest_block, params, round0_fold_model,
    round0_msg_model, zc_row_model, Fill, Xs, CFG, LIVE,
};

/// One axis point of the device test table; each test expands the inner axes.
#[derive(Clone, Copy, Debug)]
enum Case {
    /// Fused commit at `(nrv, ncv)`: privacy x hiding, 4 fills, mask none/some.
    Commit { nrv: usize, ncv: usize },
    /// Zero-check at `n = 2^log_n`: mm 0/1/causal, nu0 0/1/random, live_bits.
    Zc { log_n: usize },
    /// Zero-check on a real `build_witness` block.
    ZcReal { nrv: usize, ncv: usize, mask: Option<usize> },
}

/// The cases (`edges::a1c` adds its own).
const CASES: &[Case] = &[
    Case::Commit { nrv: 1, ncv: 1 },
    Case::Commit { nrv: 2, ncv: 3 },
    Case::Commit { nrv: 4, ncv: 4 },
    Case::Commit { nrv: 4, ncv: 5 },
    Case::Commit { nrv: 6, ncv: 7 },
    Case::Commit { nrv: 9, ncv: 10 },
    Case::Zc { log_n: 1 },
    Case::Zc { log_n: 2 },
    Case::Zc { log_n: 8 },
    Case::Zc { log_n: 13 },
    Case::Zc { log_n: 16 },
    Case::Zc { log_n: 20 },
    Case::ZcReal { nrv: 2, ncv: 3, mask: Some(0) },
    Case::ZcReal { nrv: 4, ncv: 5, mask: None },
    Case::ZcReal { nrv: 6, ncv: 7, mask: Some(64) },
];

#[cfg(feature = "cuda_kernels")]
mod dev {
    use super::*;
    use crate::committed_wide_exp::{
        fused_col_message, fused_col_n_vars_at, fused_sm_message, fused_sm_n_vars, sm_n_vars, zc_rows, TabExp,
        WexpParams, WexpWitness, N_COLS, N_SM_COLS, QUERIES,
    };
    use crate::gpu1to1::a1c::{self, fault};
    use crate::gpu1to1::a1c_ffi as ffi;
    use crate::gpu1to1::core::{B, E};
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState, MultilinearPcs};
    use crate::sumcheck_ext::Sumcheck3ExtProof;
    use crate::transcript::Transcript;
    use ark_ff::{One, Zero};
    use std::ffi::c_void;

    pub type Commit = (LigeroProverState<B>, LigeroCommitment);
    pub type Zc3 = (E, Sumcheck3ExtProof, Vec<E>, E, E, E);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Src {
        Fill(Fill),
        Real,
    }

    /// One commit input: params, witness and the hook arguments.
    pub struct CommitIn {
        pub tag: String,
        pub p: WexpParams,
        pub wit: WexpWitness,
        pub cnv: usize,
        pub hide_col: bool,
        pub sm_nv: usize,
        pub snv: usize,
        pub private: bool,
    }

    pub fn commit_inputs(nrv: usize, ncv: usize) -> Vec<CommitIn> {
        let mut rng = Xs::new(0xA1C3 ^ ((nrv as u64) << 8) ^ ncv as u64);
        let mut v = Vec::new();
        for (private, acts) in [(false, false), (true, false), (true, true)] {
            for mask in [None, Some(1usize << nrv)] {
                let p = params(nrv, ncv, mask);
                let n = p.rows() * p.cols();
                for src in [Src::Fill(Fill::Random), Src::Fill(Fill::Zero), Src::Fill(Fill::PMinus1), Src::Real] {
                    let wit = match src {
                        Src::Fill(f) => WexpWitness {
                            cols: fill_cols(N_COLS, n, f, &mut rng),
                            mm: vec![B::zero(); n],
                            sm: fill_cols(N_SM_COLS, p.rows(), f, &mut rng),
                            denom: vec![1; p.rows()],
                        },
                        Src::Real => match honest_block(&p, rng.next()) {
                            Some((_, w)) => w,
                            None => continue,
                        },
                    };
                    let hide_col = private && acts;
                    let sm_nv = sm_n_vars(nrv, private);
                    v.push(CommitIn {
                        tag: format!("{nrv}x{ncv} private={private} hide={hide_col} mask={mask:?} {src:?}"),
                        cnv: fused_col_n_vars_at(&p, hide_col),
                        snv: fused_sm_n_vars(nrv, private),
                        p,
                        wit,
                        hide_col,
                        sm_nv,
                        private,
                    });
                }
            }
        }
        v
    }

    /// The pin block of H20a (its `None` body), on the given pads if any.
    pub fn pin_fused(c: &CommitIn, pads: Option<&[Vec<B>]>) -> (Commit, Commit) {
        let pcs = LigeroPcs { queries: QUERIES };
        let mut msg = fused_col_message(&c.wit.cols, c.cnv);
        msg.resize(1usize << c.cnv, B::zero());
        let sm_msg = fused_sm_message(&c.wit.sm, c.sm_nv);
        let sm_pad = zkml_reduction::hash_pcs::pad_len(c.snv, QUERIES, c.private);
        match pads {
            None => (
                crate::hash_pcs::commit_owned_maybe_gpu(&pcs, msg, c.cnv, c.hide_col, false),
                MultilinearPcs::<B>::commit_owned_with_pad(&pcs, sm_msg, c.snv, Some(sm_pad)),
            ),
            Some(pads) => {
                let col_pad = zkml_reduction::hash_pcs::pad_len(c.cnv, QUERIES, c.hide_col);
                (
                    crate::hash_pcs::commit_owned_given_pad(&pcs, msg, c.cnv, pads[0].clone(), col_pad, false),
                    crate::hash_pcs::commit_owned_given_pad(&pcs, sm_msg, c.snv, pads[1].clone(), sm_pad, false),
                )
            }
        }
    }

    /// Root, hide, msg, sizes; for an open commitment also a base opening.
    pub fn same(tag: &str, a: &Commit, b: &Commit, nv: usize) {
        same_parts(tag, &a.0, &a.1, &b.0, &b.1, nv);
    }

    pub fn same_parts(
        tag: &str,
        ap: &LigeroProverState<B>,
        ac: &LigeroCommitment,
        bp: &LigeroProverState<B>,
        bc: &LigeroCommitment,
        nv: usize,
    ) {
        assert_eq!(ac.root, bc.root, "root, {tag}");
        assert_eq!(ac.hide, bc.hide, "hide, {tag}");
        assert!(ap.msg() == bp.msg(), "msg, {tag}");
        assert_eq!(ap.is_open(), bp.is_open(), "pad_cols, {tag}");
        assert_eq!(ap.host_bytes(), bp.host_bytes(), "sizes, {tag}");
        assert_eq!(ap.gpu_msg.is_some(), bp.gpu_msg.is_some(), "gpu_msg, {tag}");
        if ap.is_open() {
            let pcs = LigeroPcs { queries: QUERIES };
            let pt: Vec<B> = (0..nv).map(|k| B::from(7 * k as u64 + 3)).collect();
            let (mut t1, mut t2) = (Transcript::new(b"a1c-open"), Transcript::new(b"a1c-open"));
            let (v1, p1) = MultilinearPcs::<B>::open(&pcs, ap, &pt, &mut t1);
            let (v2, p2) = MultilinearPcs::<B>::open(&pcs, bp, &pt, &mut t2);
            assert!(v1 == v2 && p1.v() == p2.v(), "open v, {tag}");
            assert!(p1.cols() == p2.cols(), "open columns and paths, {tag}");
        }
    }

    pub fn take_pads() -> Vec<Vec<B>> {
        fault::PADS.with(|v| std::mem::take(&mut *v.borrow_mut()))
    }

    pub fn hook(c: &CommitIn) -> Option<(Commit, Commit)> {
        a1c::hook_data_commit_fused(&c.p, &c.wit, c.cnv, c.hide_col, c.sm_nv, c.snv, c.private)
            .map(|(a, b, x, y)| ((a, b), (x, y)))
    }

    /// Twin vs pin on one input; the twin's pads drive the pin on hiding.
    pub fn check_commit(c: &CommitIn) {
        take_pads();
        let got = hook(c);
        let pads = take_pads();
        let (col, sm) = match got {
            Some(r) => r,
            None => panic!("hook gave None, {}", c.tag),
        };
        assert_eq!(pads.len(), 2, "one draw per commit, {}", c.tag);
        let (pc, ps) = pin_fused(c, Some(&pads));
        same(&format!("col {}", c.tag), &col, &pc, c.cnv);
        same(&format!("sm {}", c.tag), &sm, &ps, c.snv);
        if !c.private {
            let (pc2, ps2) = pin_fused(c, None);
            same(&format!("col pin-draw {}", c.tag), &col, &pc2, c.cnv);
            same(&format!("sm pin-draw {}", c.tag), &sm, &ps2, c.snv);
        }
    }

    /// The as-built twin against the pin arm (one state per column).
    pub fn check_cols(c: &CommitIn) {
        let pcs = LigeroPcs { queries: QUERIES };
        let nv = c.p.n_vars();
        take_pads();
        let d0 = draw_pair();
        let got = a1c::hook_data_commit_cols(&c.p, &c.wit, c.sm_nv, c.private);
        let d1 = draw_pair();
        let pads = take_pads();
        let Some((pr, cm, spr, scm)) = got else { panic!("cols hook gave None, {}", c.tag) };
        assert!(pr.len() == N_COLS && cm.len() == N_COLS && spr.len() == N_SM_COLS && scm.len() == N_SM_COLS);
        let sm_pad = zkml_reduction::hash_pcs::pad_len(c.sm_nv, QUERIES, c.private);
        let want_draws = (if sm_pad > 0 { N_SM_COLS as u64 } else { 0 }, (N_COLS + N_SM_COLS) as u64);
        assert_eq!((d1.0 - d0.0, d1.1 - d0.1), want_draws, "as-built draws, {}", c.tag);
        assert_eq!(pads.len(), N_SM_COLS, "one recorded pad per limb, {}", c.tag);
        for (k, col) in c.wit.cols.iter().enumerate() {
            let w = MultilinearPcs::<B>::commit(&pcs, col, nv);
            same_parts(&format!("as-built col {k} {}", c.tag), &pr[k], &cm[k], &w.0, &w.1, nv);
        }
        for (k, limb) in c.wit.sm.iter().enumerate() {
            let mut msg = limb.clone();
            msg.resize(1usize << c.sm_nv, B::zero());
            let w = crate::hash_pcs::commit_owned_given_pad(&pcs, msg, c.sm_nv, pads[k].clone(), sm_pad, false);
            same_parts(&format!("as-built limb {k} {}", c.tag), &spr[k], &scm[k], &w.0, &w.1, c.sm_nv);
        }
    }

    /// The device fused message against the model and the pin.
    pub fn check_msg(c: &CommitIn) {
        let n = c.p.rows() * c.p.cols();
        let dev = match a1c::device_col_msg(&c.wit.cols, n, 1usize << c.cnv) {
            Ok(b) => b,
            Err(e) => panic!("device_col_msg {e:?}, {}", c.tag),
        };
        let got = dev.download().expect("download");
        let model = fused_col_msg_model(&c.wit.cols, c.cnv);
        let mut pin = fused_col_message(&c.wit.cols, c.cnv);
        pin.resize(1usize << c.cnv, B::zero());
        assert!(got == model, "device msg vs model, {}", c.tag);
        assert!(got == pin, "device msg vs pin, {}", c.tag);
        // Into a poisoned buffer: every element, filler slot included, is written.
        let mut out = DevBuf::upload(&vec![-B::one(); 1usize << c.cnv], Class::Work).expect("poison");
        a1c::fused_msg_into(&c.wit.cols, n, &mut out).expect("fused_msg_into");
        assert!(out.download().expect("download") == pin, "device msg over poison vs pin, {}", c.tag);
        assert!(fused_sm_msg_model(&c.wit.sm, c.sm_nv) == fused_sm_message(&c.wit.sm, c.sm_nv), "sm, {}", c.tag);
    }

    /// One zero-check input set.
    pub struct ZcIn {
        pub tag: String,
        pub tab: TabExp,
        pub cols: Vec<Vec<B>>,
        pub mm: Vec<B>,
        pub nu: [E; 8],
        pub tau: Vec<E>,
    }

    fn nu_from(nu0: E) -> [E; 8] {
        let mut nu = [E::one(); 8];
        for k in 1..8 {
            nu[k] = nu[k - 1] * nu0;
        }
        nu
    }

    pub fn zc_inputs(case: Case) -> Vec<ZcIn> {
        let mut rng = Xs::new(0xA1C4);
        let mut v = Vec::new();
        match case {
            Case::Zc { log_n } => {
                let n = 1usize << log_n;
                for (mi, nk) in [(0u8, 0u8), (1, 1), (2, 2), (2, 1)] {
                    let mm = match mi {
                        0 => vec![B::zero(); n],
                        1 => vec![B::one(); n],
                        _ => {
                            let ncv = log_n.div_ceil(2);
                            crate::committed_wide_exp::block_mask_column(&params(log_n - ncv, ncv, Some(0)))
                        }
                    };
                    let nu0 = match nk {
                        0 => E::zero(),
                        1 => E::one(),
                        _ => rng.e(),
                    };
                    let mut tau: Vec<E> = (0..log_n).map(|_| rng.e()).collect();
                    if nk == 1 {
                        tau[0] = E::zero();
                        tau[log_n - 1] = E::one();
                    }
                    let mut tab = TabExp::new(CFG).expect("CFG is tabulable");
                    if mi == 1 {
                        tab.live_bits = 0;
                    }
                    let cols = fill_cols(N_COLS, n, Fill::Random, &mut rng);
                    v.push(ZcIn { tag: format!("n=2^{log_n} mm={mi} nu={nk}"), tab, cols, mm, nu: nu_from(nu0), tau });
                }
            }
            Case::ZcReal { nrv, ncv, mask } => {
                let p = params(nrv, ncv, mask);
                let (tab, w) = honest_block(&p, 31 + nrv as u64).expect("an honest block builds");
                let tau = (0..p.n_vars()).map(|_| rng.e()).collect();
                let nu = nu_from(rng.e());
                v.push(ZcIn { tag: format!("real {nrv}x{ncv} mask={mask:?}"), tab, cols: w.cols, mm: w.mm, nu, tau });
            }
            Case::Commit { .. } => {}
        }
        v
    }

    fn e_of(w: &[u64]) -> E {
        E::new(crate::spec_gl::from_u64(w[0]), crate::spec_gl::from_u64(w[1]))
    }

    pub fn live_mask() -> u32 {
        (0..4).filter(|&j| LIVE[j]).fold(0u32, |m, j| m | (1 << j))
    }

    /// The two round-0 entries against `stacked_round0` and the model.
    pub fn check_round0(z: &ZcIn) {
        let n = z.mm.len();
        let inp = a1c::zc_inputs(&z.cols, &z.mm, &z.tau, n).expect("zc inputs");
        let ctx = a1c::zc_ctx(&inp, &z.nu, z.tab.live_bits);
        let cp = &ctx as *const ffi::ZcCtx as *const c_void;
        // SAFETY: a host query.
        let sw = unsafe { ffi::zkml_1to1_a1c_zc0_scratch_bytes(n) }.div_ceil(8).max(1);
        let mut scratch = DevBuf::<u64>::zeroed(sw, Class::Work).expect("scratch");
        let mut msg8 = DevBuf::<u64>::zeroed(8, Class::Work).expect("msg");
        // SAFETY: ctx views live in `inp`; buffers sized above.
        let rc = unsafe {
            ffi::zkml_1to1_a1c_zc0_msg(cp, n, live_mask(), scratch.ptr_mut(), msg8.ptr_mut(), Stream::main().raw())
        };
        assert_eq!(rc, 0, "msg rc, {}", z.tag);
        let w = msg8.download().expect("download msg");
        let rp_dev: [E; 4] = std::array::from_fn(|x| e_of(&w[2 * x..2 * x + 2]));

        let (live, at) = zc_rows(&z.tab, &z.cols, &z.mm, &z.nu, &z.tau);
        let mut t = Transcript::new(b"a1c-gk");
        t.absorb_bytes(z.tag.as_bytes());
        let (rp, r, folds) = crate::sumcheck_ext::stacked_round0(n, live, &at, &mut t);
        assert!(rp_dev == rp, "round-0 message vs pin, {}", z.tag);
        let row = |i: usize| zc_row_model(&z.cols, &z.mm, &z.nu, &z.tau, z.tab.live_bits, i);
        if n <= 1 << 16 {
            assert!(round0_msg_model(n, LIVE, &row) == rp, "model message, {}", z.tag);
        }

        let half = n / 2;
        let mut out = DevBuf::upload(&vec![-E::one(); 12 * half], Class::Work).expect("folds");
        let rl = [crate::spec_gl::to_u64(r.c0), crate::spec_gl::to_u64(r.c1)];
        // SAFETY: `out` holds 3 x 4 x n/2 elements.
        let rc = unsafe {
            ffi::zkml_1to1_a1c_zc0_fold(cp, n, live_mask(), rl.as_ptr(), out.ptr_mut(), Stream::main().raw())
        };
        assert_eq!(rc, 0, "fold rc, {}", z.tag);
        let got = out.download().expect("download folds");
        for x in 0..3 {
            for (k, (a, b)) in got[x * 4 * half..(x + 1) * 4 * half].iter().zip(&folds[x]).enumerate() {
                assert!(a == b, "fold column {x} slot {} pair {}, {}", k / half, k % half, z.tag);
            }
        }
        if n <= 1 << 16 {
            assert!(round0_fold_model(n, LIVE, &row, r) == folds, "model folds, {}", z.tag);
        }
    }

    /// An `edges::a1c` commit spec as a hook input; `None` if the pin refuses
    /// it.
    pub fn edge_commit(s: &crate::gpu1to1::edges::a1c::CommitSpec) -> Option<CommitIn> {
        Some(CommitIn {
            tag: s.name(),
            p: s.params(),
            wit: s.witness()?,
            cnv: s.cnv(),
            hide_col: s.hide_col(),
            sm_nv: s.sm_nv(),
            snv: s.snv(),
            private: s.private,
        })
    }

    pub fn edge_zc(s: &crate::gpu1to1::edges::a1c::ZcSpec) -> Option<ZcIn> {
        let (cols, mm) = s.witness()?;
        Some(ZcIn { tag: s.name(), tab: s.tab(), cols, mm, nu: s.nu(), tau: s.tau() })
    }

    /// Every case of `edges::a1c` (small and big): `(commit, cols, round0, zc, live)`.
    pub fn run_edge_set() -> [usize; 5] {
        use crate::gpu1to1::edges::a1c::{big_cases, cases, Kind};
        let mut n = [0usize; 5];
        for case in cases().into_iter().chain(big_cases()) {
            match &case.kind {
                Kind::Commit(s) => {
                    let Some(c) = edge_commit(s) else { panic!("edge case refused by the pin, {}", case.name) };
                    if s.fused {
                        check_msg(&c);
                        check_commit(&c);
                        n[0] += 1;
                    } else {
                        check_cols(&c);
                        n[1] += 1;
                    }
                }
                Kind::ZeroCheck(s) => {
                    let Some(z) = edge_zc(s) else { panic!("edge case refused by the pin, {}", case.name) };
                    if z.mm.len() >= 2 {
                        check_round0(&z);
                        n[2] += 1;
                    }
                    n[4] += check_zc_twin(&z) as usize;
                    n[3] += 1;
                }
            }
        }
        n
    }

    /// A seeded pad goes to K5 as `Seeded`, an os_rng pad as `Fresh`
    /// (gate mode reads the seen-sets); returns the number of pads checked.
    pub fn check_pad_origin() -> usize {
        use crate::gpu1to1::core::DevElem;
        use crate::gpu1to1::k2::{seen_uses, Origin};
        use crate::gpu1to1::edges::a1c::commit_cases;
        let spec = commit_cases().into_iter().find(|s| s.fused && s.hide_col() && !s.big()).expect("a hiding case");
        let c = edge_commit(&spec).expect("the pin takes the case");
        let dir = std::env::temp_dir().join(format!("zkml-a1c-origin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let seed = dir.join("a1c.seed");
        std::fs::write(&seed, b"a1c pad origin gate").expect("seed file");
        let mut n = 0;
        for registered in [true, false] {
            crate::hide_seed::tests::set_seeds(registered.then_some(seed.as_path()));
            take_pads();
            let got = hook(&c);
            let pads = take_pads();
            crate::hide_seed::tests::set_seeds(None);
            let (col, sm) = got.expect("hook answers");
            assert_eq!(pads.len(), 2, "one draw per commit, origin {}", c.tag);
            let (pc, ps) = pin_fused(&c, Some(&pads));
            same(&format!("col origin r{registered} {}", c.tag), &col, &pc, c.cnv);
            same(&format!("sm origin r{registered} {}", c.tag), &sm, &ps, c.snv);
            if !crate::gpu1to1::flags::gate_mode() {
                continue;
            }
            for pad in pads.iter().filter(|p| !p.is_empty()) {
                let mut b = vec![0u8; pad.len() * <B as DevElem>::BYTES];
                <B as DevElem>::pack(pad, &mut b);
                let (f, s) = (seen_uses(&b, Origin::Fresh), seen_uses(&b, Origin::Seeded));
                let want = if registered { (0, s.max(1)) } else { (1, 0) };
                assert_eq!((f, s), want, "pad origin seen-sets (Fresh, Seeded) registered={registered}");
                n += 1;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        n
    }

    pub fn pin_zc(z: &ZcIn, t: &mut Transcript) -> Zc3 {
        let (live, at) = zc_rows(&z.tab, &z.cols, &z.mm, &z.nu, &z.tau);
        crate::sumcheck_ext::prove3_ext_stacked(z.mm.len(), live, &at, t)
    }

    /// The twin tuple and digest equal the pin, or `None` with an
    /// unchanged digest. Returns whether the twin answered.
    pub fn check_zc_twin(z: &ZcIn) -> bool {
        let n = z.mm.len();
        let (mut t1, mut t2) = (Transcript::new(b"a1c-zc"), Transcript::new(b"a1c-zc"));
        t1.absorb_bytes(z.tag.as_bytes());
        t2.absorb_bytes(z.tag.as_bytes());
        let d0 = t1.digest();
        let got = a1c::hook_zerocheck(&z.tab, &z.cols, &z.mm, &z.nu, &z.tau, n, &mut t1);
        match got {
            Some(g) => {
                let w = pin_zc(z, &mut t2);
                assert!(g.0 == w.0 && g.2 == w.2 && g.3 == w.3 && g.4 == w.4 && g.5 == w.5, "zc tuple, {}", z.tag);
                assert!(g.1.round_polys == w.1.round_polys, "zc rounds, {}", z.tag);
                assert_eq!(t1.digest(), t2.digest(), "zc digest, {}", z.tag);
                true
            }
            None => {
                assert_eq!(t1.digest(), d0, "None after a transcript write, {}", z.tag);
                assert_eq!(ffi::clear_error(), 0, "stale CUDA error after None, {}", z.tag);
                false
            }
        }
    }

    pub fn counts(key: &str) -> crate::gpu_dispatch::Counts {
        crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
    }

    pub fn draws() -> [(crate::gpu1to1::trace::Draw, u64); 2] {
        crate::gpu1to1::trace::draw_counts()
    }

    pub fn draw_total() -> u64 {
        draws().iter().map(|d| d.1).sum()
    }

    /// `(os_rng, seeded_pad)` call counts.
    pub fn draw_pair() -> (u64, u64) {
        let d = draws();
        (d[0].1, d[1].1)
    }

    /// The draws the pin makes for one fused block: 1 `seeded_pad` per commit,
    /// 1 `os_rng` per commit with a pad.
    pub fn pin_draws(c: &CommitIn) -> (u64, u64) {
        let col = zkml_reduction::hash_pcs::pad_len(c.cnv, QUERIES, c.hide_col) > 0;
        let sm = zkml_reduction::hash_pcs::pad_len(c.snv, QUERIES, c.private) > 0;
        (col as u64 + sm as u64, 2)
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1c_gk_edges() {
    use dev::*;
    assert!(!CASES.is_empty(), "a1c: no G-K edge cases yet (day-0 stub)");
    let (mut n_commit, mut n_cols, mut n_r0, mut n_zc, mut zc_live) = (0, 0, 0, 0, 0);
    for &case in CASES {
        match case {
            Case::Commit { nrv, ncv } => {
                for c in commit_inputs(nrv, ncv) {
                    check_msg(&c);
                    check_commit(&c);
                    if nrv <= 6 && !c.hide_col {
                        check_cols(&c);
                        n_cols += 1;
                    }
                    n_commit += 1;
                }
            }
            _ => {
                for z in zc_inputs(case) {
                    if z.mm.len() >= 2 {
                        check_round0(&z);
                        n_r0 += 1;
                    }
                    zc_live += check_zc_twin(&z) as usize;
                    n_zc += 1;
                }
            }
        }
    }
    println!("a1c_gk_edges: commit={n_commit} cols={n_cols} round0={n_r0} zc={n_zc} zc_twin_live={zc_live}");
    assert!(n_commit > 0 && n_cols > 0 && n_r0 > 0 && n_zc > 0);
    let e = run_edge_set();
    println!("a1c_gk_edges L15 set: commit={} cols={} round0={} zc={} zc_twin_live={}", e[0], e[1], e[2], e[3], e[4]);
    assert!(e[0] > 0 && e[1] > 0 && e[2] > 0 && e[3] > 0, "a1c: the L15 edge set is empty");
    let o = check_pad_origin();
    println!("a1c_gk_edges pad origin: {o} pads checked (gate {})", crate::gpu1to1::flags::gate_mode());
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1c_gk_fallback() {
    use crate::gpu1to1::a1c::fault;
    use crate::gpu1to1::a1c_ffi as ffi;
    use dev::*;
    assert!(!CASES.is_empty(), "a1c: no G-K fallback cases yet (day-0 stub)");
    let set = |s: u8| fault::AT.with(|c| c.set(s));
    let mut cases = 0;
    for &case in CASES.iter().filter(|c| matches!(c, Case::Commit { nrv, .. } if *nrv <= 4)) {
        let Case::Commit { nrv, ncv } = case else { continue };
        for c in commit_inputs(nrv, ncv).into_iter().filter(|c| c.private || nrv == 1) {
            // Faults before the draw: None, no draw, no stale error.
            for site in [fault::MSG, fault::SM] {
                take_pads();
                let d0 = draw_total();
                set(site);
                let r = hook(&c);
                set(fault::NONE);
                assert!(r.is_none(), "fault {site} before the draw must give None, {}", c.tag);
                assert!(take_pads().is_empty() && draw_total() == d0, "a draw before None, {}", c.tag);
                assert_eq!(ffi::clear_error(), 0, "stale CUDA error after None (C3), {}", c.tag);
                cases += 1;
            }
            // Faults after the draw: the pin result on the same pads, 2 draws.
            for site in [fault::COMMIT, fault::SM_COMMIT] {
                take_pads();
                let d0 = draw_pair();
                set(site);
                let r = hook(&c);
                set(fault::NONE);
                let pads = take_pads();
                let d1 = draw_pair();
                assert_eq!((d1.0 - d0.0, d1.1 - d0.1), pin_draws(&c), "draws as the pin (D13), {}", c.tag);
                let ((col, sm), (pc, ps)) = match r {
                    Some(r) => (r, pin_fused(&c, Some(&pads))),
                    None => panic!("None after a draw, {}", c.tag),
                };
                same(&c.tag, &col, &pc, c.cnv);
                same(&c.tag, &sm, &ps, c.snv);
                assert_eq!(ffi::clear_error(), 0, "stale CUDA error after a step fallback, {}", c.tag);
                cases += 1;
            }
            // A4: the A1b message, live or not landed, gives the same bytes.
            for unimpl in [false, true] {
                fault::SM_UNIMPL.with(|u| u.set(unimpl));
                check_commit(&c);
                fault::SM_UNIMPL.with(|u| u.set(false));
                cases += 1;
            }
        }
    }
    // Zero-check: a fault at the message kernel (before fs) gives None.
    for &case in CASES.iter().filter(|c| matches!(c, Case::Zc { log_n } if *log_n == 8)) {
        for z in zc_inputs(case) {
            set(fault::ZC_MSG);
            let mut t = crate::transcript::Transcript::new(b"a1c-fb");
            let d0 = t.digest();
            let r = crate::gpu1to1::a1c::hook_zerocheck(&z.tab, &z.cols, &z.mm, &z.nu, &z.tau, z.mm.len(), &mut t);
            set(fault::NONE);
            assert!(r.is_none() && t.digest() == d0, "zc msg fault, {}", z.tag);
            assert_eq!(ffi::clear_error(), 0, "stale CUDA error after zc None, {}", z.tag);
            // A fault at the fold kernel (after fs) still gives the pin tuple.
            set(fault::ZC_FOLD);
            let live = check_zc_twin(&z);
            set(fault::NONE);
            println!("a1c_gk_fallback: zc fold fault {} twin_live={live}", z.tag);
            cases += 2;
        }
    }
    let c = counts("sub.1to1.a1c.commit");
    assert!(c.launch_failed > 0, "forced faults must show launch_failed: {c:?}");
    println!("a1c_gk_fallback: cases={cases}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1c_census_fires() {
    use dev::*;
    assert!(!CASES.is_empty(), "a1c: no census case yet (day-0 stub)");
    crate::gpu_dispatch::reset();
    for c in commit_inputs(4, 5).iter().take(2) {
        check_commit(c);
    }
    for z in zc_inputs(Case::Zc { log_n: 13 }) {
        check_zc_twin(&z);
    }
    for key in crate::gpu1to1::a1c::KEYS {
        let c = counts(key);
        println!("a1c_census_fires: {key} {c:?}");
        assert!(c.device > 0 && c.launch_failed == 0, "{key} must fire on the device: {c:?}");
    }
}
