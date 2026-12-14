#![cfg(test)]
//! K5: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to the tables, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts. Oracles: the pin functions of `src/hash_pcs.rs`
//! and `src/gpu_ntt.rs`; the model is `model::k5`.

use crate::gpu1to1::core::{B, Digest, E};
use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::k2::{Class, DevBuf, Origin, SecretBuf};
use crate::gpu1to1::k5;
use crate::gpu1to1::mirror;
use crate::gpu1to1::model::k5 as model;
use crate::hash_pcs::{self, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs};
use crate::hash_pcs::{MultilinearPcsProve, MultilinearPcsExt as _};
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_reduction::hash_pcs::eq_weights_gl2;

/// The case families each test runs (own cases; `edges::k5` adds its own).
const CASES: &[&str] = &[
    "hash", "tree", "ext", "transpose", "encode", "secret_encode", "commit", "commit_many", "commit_pad", "open_v",
    "open_v_host", "open_ext_host", "cast_opens", "open_unemb", "bench_open_v_host", "pad_origin", "pad_sites", "open_cutoff",
    "mirror_hits", "draws", "v4_edges",
];

const P: u64 = 0xFFFF_FFFF_0000_0001;
/// (m_rows, n_enc) for leaves: m_rows * 8 a multiple of 136 at 17 and 34.
const HASH: &[(usize, usize)] = &[
    (1, 2), (2, 4), (16, 8), (17, 64), (18, 1024), (34, 64), (35, 8), (512, 64), (1, 1 << 17), (2, 1 << 17),
];
const TREE: &[usize] = &[1, 2, 4, 1 << 10, 1 << 17];
const TRANSPOSE: &[(usize, usize)] = &[(1, 2), (2, 8), (3, 64), (17, 128), (64, 64), (32, 2), (2048, 32), (5, 4)];
/// (m_rows, m_cols, pad_cols), n_enc = 2 m_cols.
const ENCODE: &[(usize, usize, usize)] =
    &[(1, 1, 0), (2, 2, 1), (3, 4, 2), (16, 32, 0), (4, 512, 256), (2, 1024, 1), (8, 4096, 0), (1, 64, 32)];
const COMMIT_NV: &[usize] = &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21];
/// (b, n_vars) at queries 12, the `gpu_commit_many_matches_cpu_roots_and_opens` shapes.
const MANY: &[(usize, usize)] = &[(2, 9), (5, 9), (2, 12), (5, 12)];
/// (m_rows, m_cols) for the row combine; 1024 x 2048 has several row tiles.
const OPEN: &[(usize, usize)] = &[(1, 1), (2, 2), (3, 64), (16, 4096), (17, 64), (512, 2), (1, 4096), (1024, 2048)];
/// Cast-shaped states: n_vars at cast QUERIES = 40, columns per site.
const CAST: &[(usize, usize)] = &[(10, 8), (14, 15), (18, 8)];

/// Deterministic splitmix64 test values (no RNG).
struct Gen(u64);
impl Gen {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn fe(rng: &mut Gen) -> B {
    B::from(rng.next_u64())
}

fn vals(rng: &mut Gen, n: usize) -> Vec<B> {
    let edge = [0u64, 1, P - 1, 1 << 32, 1 << 63];
    (0..n).map(|k| if k < edge.len() { B::from(edge[k]) } else { fe(rng) }).collect()
}

fn ext_vals(rng: &mut Gen, n: usize) -> Vec<E> {
    let edge = [E::zero(), E::new(B::from(1u64), B::zero()), E::new(B::from(P - 1), B::zero()), E::new(B::zero(), B::from(5u64))];
    (0..n).map(|k| if k < edge.len() { edge[k] } else { E::new(fe(rng), fe(rng)) }).collect()
}

fn count(k: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(s, _)| *s == k).map(|(_, c)| c).unwrap_or_default()
}

fn shape(n_vars: usize, queries: usize) -> (usize, usize, usize) {
    let lc = zkml_reduction::hash_pcs::lc_split(n_vars, queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    (m_rows, m_cols, 2 * m_cols)
}

/// The pin's open-ready parts: `fill_padded`, the pin device commit, `build_tree`,
/// `colmajor_par`.
fn pin_parts(msg: &[B], m_rows: usize, m_cols: usize, n_enc: usize) -> (Vec<Vec<Digest>>, Vec<B>) {
    pin_parts_pad(msg, &[], 0, m_rows, m_cols, n_enc)
}

fn pin_parts_pad(
    msg: &[B],
    pad: &[B],
    pc: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
) -> (Vec<Vec<Digest>>, Vec<B>) {
    let mut padded = vec![0u64; m_rows * n_enc];
    hash_pcs::fill_padded(
        &mut padded,
        n_enc,
        m_cols,
        |i| &msg[i * m_cols..(i + 1) * m_cols],
        |i| &pad[i * pc..(i + 1) * pc],
    );
    let (enc, leaves) = crate::gpu_ntt::ligero_commit(&padded, m_rows, n_enc).expect("pin ligero_commit");
    let col = hash_pcs::colmajor_par(m_rows, n_enc, |i, j| B::from(enc[i * n_enc + j]));
    (hash_pcs::build_tree(leaves), col)
}

type Open = (E, LigeroProofExt, [u8; 32]);

fn open(pcs: &LigeroPcs, st: &LigeroProverState<B>, pt: &[E], k5_on: bool) -> Open {
    let mut out = None;
    flags::with(Wp::K5, k5_on, || {
        let mut t = Transcript::new(b"k5-gk-open");
        let (v, pr) = pcs.open_ext(st, pt, &mut t);
        out = Some((v, pr, t.digest()));
    });
    out.expect("open ran")
}

fn same_open(a: &Open, b: &Open) -> bool {
    a.0 == b.0 && a.1.wire_parts() == b.1.wire_parts() && a.1.mask_parts() == b.1.mask_parts() && a.2 == b.2
}

fn pin_commit(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    let mut out = None;
    flags::with(Wp::K5, false, || out = Some(pcs.commit_gpu(evals, n_vars, false)));
    out.expect("pin commit ran")
}

fn case_hash(rng: &mut Gen) {
    for &(m_rows, n_enc) in HASH {
        let enc_b = vals(rng, m_rows * n_enc);
        let enc: Vec<u64> = enc_b.iter().map(|&x| model::canon(x)).collect();
        let d = DevBuf::<B>::upload(&enc_b, Class::Work).expect("upload");
        let got = k5::leaves_cols(&d, m_rows, n_enc, k5::Hash::Keccak256).expect("leaves").download().expect("dl");
        let want = model::leaves_model(&enc, m_rows, n_enc);
        assert_eq!(got, want, "leaves vs model {m_rows}x{n_enc}");
        for j in [0, 1 % n_enc, n_enc - 1, n_enc / 3] {
            assert_eq!(got[j], hash_pcs::hash_col_strided_u64(&enc, j, m_rows, n_enc), "O3 {m_rows}x{n_enc} j {j}");
        }
    }
    println!("k5 hash: {} shapes pass", HASH.len());
}

fn case_tree(rng: &mut Gen) {
    for &n in TREE {
        let leaves: Vec<Digest> = (0..n).map(|_| model::leaf_model(&[model::canon(fe(rng))])).collect();
        let d = DevBuf::<Digest>::upload(&leaves, Class::Work).expect("upload");
        let lv = k5::levels(d, k5::Hash::Keccak256).expect("levels");
        let got = lv.download().expect("dl");
        let pin = hash_pcs::build_tree(leaves.clone());
        assert_eq!(got, pin, "levels vs build_tree n {n}");
        assert_eq!(Some(&got), model::levels_model(leaves).as_ref(), "levels vs model n {n}");
        assert_eq!(lv.root().expect("root"), pin[pin.len() - 1][0], "root n {n}");
        let mut idx = vec![0usize, n - 1, (rng.next_u64() as usize) % n];
        if n > 1 {
            idx.push(1);
        }
        let paths = lv.paths(&idx).expect("paths");
        for (q, &i) in idx.iter().enumerate() {
            assert_eq!(paths[q], hash_pcs::merkle_path(&pin, i), "O10 n {n} idx {i}");
            assert_eq!(paths[q], model::paths_model(&pin, i), "path model n {n} idx {i}");
        }
        assert!(lv.paths(&[n]).is_err(), "out-of-range index must be refused");
    }
    let d = DevBuf::<Digest>::upload(&[[0u8; 32]; 3], Class::Work).expect("upload");
    assert!(matches!(k5::levels(d, k5::Hash::Keccak256), Err(crate::gpu1to1::core::DevErr::Shape(_))));
    println!("k5 tree: {} sizes pass, non-power-of-two refused", TREE.len());
}

fn case_ext(rng: &mut Gen) {
    for n in [1usize, 2, 64, 1024] {
        let e = ext_vals(rng, n);
        let d = DevBuf::<E>::upload(&e, Class::Work).expect("upload");
        let got = k5::leaves_ext(&d, k5::Hash::Keccak256).expect("leaves_ext").download().expect("dl");
        let two: Vec<B> = e.iter().map(|x| x.c0).chain(e.iter().map(|x| x.c1)).collect();
        let dc = DevBuf::<B>::upload(&two, Class::Work).expect("upload");
        let cols = k5::leaves_cols(&dc, 2, n, k5::Hash::Keccak256).expect("leaves").download().expect("dl");
        for k in 0..n {
            assert_eq!(got[k], zkml_reduction::hash_pcs::hash_mask_leaf(&e[k]), "O12 n {n} k {k}");
            assert_eq!(got[k], model::leaf_ext_model(e[k]), "mask leaf model n {n} k {k}");
            assert_eq!(got[k], cols[k], "leaves_ext == leaves_cols m_rows 2, n {n} k {k}");
        }
    }
    println!("k5 ext: pass");
}

fn case_transpose(rng: &mut Gen) {
    for &(m_rows, n_enc) in TRANSPOSE {
        let e = vals(rng, m_rows * n_enc);
        let enc: Vec<u64> = e.iter().map(|&x| model::canon(x)).collect();
        let d = DevBuf::<B>::upload(&e, Class::Work).expect("upload");
        let got = k5::transpose_colmajor(&d, m_rows, n_enc).expect("transpose").download().expect("dl");
        let want: Vec<B> = model::transpose_model(&enc, m_rows, n_enc).into_iter().map(B::from).collect();
        assert_eq!(got, want, "transpose vs model {m_rows}x{n_enc}");
        let pin = hash_pcs::colmajor_par(m_rows, n_enc, |i, j| B::from(enc[i * n_enc + j]));
        assert_eq!(got, pin, "transpose vs colmajor_par {m_rows}x{n_enc}");
    }
    println!("k5 transpose: {} shapes pass", TRANSPOSE.len());
}

fn set_geom(on: bool) {
    // SAFETY: tests run with --test-threads=1; nothing else reads the env now.
    unsafe { std::env::set_var("ZKML_KERNEL_GEOM", if on { "1" } else { "0" }) };
}

fn case_encode(rng: &mut Gen) {
    for geom in [false, true] {
        set_geom(geom);
        for &(m_rows, m_cols, pad_cols) in ENCODE {
            let n_enc = 2 * m_cols;
            let msg = vals(rng, m_rows * m_cols);
            let pad = vals(rng, m_rows * pad_cols);
            let mv = DevBuf::<B>::upload(&msg, Class::Work).expect("upload").view();
            let sp = (pad_cols > 0).then(|| SecretBuf::upload_fresh(&pad, Origin::Fresh).expect("secret"));
            let out = k5::encode_rows(&mv, sp.as_ref(), m_rows, m_cols, pad_cols, n_enc).expect("encode");
            assert_eq!(out.class() == Class::Secret, pad_cols > 0, "class {m_rows}x{m_cols}+{pad_cols}");
            let got: Vec<u64> = out.download().expect("dl").into_iter().map(model::canon).collect();
            let lay = model::layout_model(&msg, &pad, m_rows, m_cols, pad_cols, n_enc);
            let mut padded = vec![0u64; m_rows * n_enc];
            hash_pcs::fill_padded(
                &mut padded,
                n_enc,
                m_cols,
                |i| &msg[i * m_cols..(i + 1) * m_cols],
                |i| &pad[i * pad_cols..(i + 1) * pad_cols],
            );
            assert_eq!(lay, padded, "O1 layout {m_rows}x{m_cols}+{pad_cols}");
            assert_eq!(got, model::encode_model(&lay, n_enc), "encode vs model geom {geom} {m_rows}x{m_cols}");
            let enc = hash_pcs::RsEncoder::<B>::new(m_cols);
            for r in 0..m_rows {
                let mut w = vec![B::zero(); n_enc];
                let mut s = vec![B::zero(); n_enc];
                enc.encode_into_padded(
                    &msg[r * m_cols..(r + 1) * m_cols],
                    &pad[r * pad_cols..(r + 1) * pad_cols],
                    &mut w,
                    &mut s,
                );
                let w: Vec<u64> = w.into_iter().map(model::canon).collect();
                assert_eq!(&got[r * n_enc..(r + 1) * n_enc], &w[..], "RsEncoder row {r} geom {geom}");
            }
            let (pin, _) = crate::gpu_ntt::ligero_commit(&padded, m_rows, n_enc).expect("pin ligero_commit");
            assert_eq!(got, pin, "vs gpu_ntt::ligero_commit geom {geom} {m_rows}x{m_cols}+{pad_cols}");
            drop(out);
            drop(sp);
        }
    }
    // SAFETY: as set_geom.
    unsafe { std::env::remove_var("ZKML_KERNEL_GEOM") };
    println!("k5 encode: {} shapes x geom 0/1 pass", ENCODE.len());
}

fn case_secret_encode(rng: &mut Gen) {
    // A5: the mask row of fresh_mask_row, 2 base rows c0, c1, m real + pad.
    for (m, pad) in [(4usize, 2usize), (64, 32), (1024, 1)] {
        let n_enc = 2 * m;
        let r = ext_vals(rng, m + pad);
        let mut rows: Vec<B> = Vec::new();
        for x in &r {
            rows.push(x.c0);
        }
        for x in &r {
            rows.push(x.c1);
        }
        // Each row is [r_real | r_pad]: m_cols = m + pad, n_enc = 2m.
        let sb = SecretBuf::upload_fresh(&rows, Origin::Fresh).expect("secret");
        let sv = sb.view();
        let out = k5::encode_rows_dev(&sv, None, 2, m + pad, 0, n_enc).expect("encode_rows_dev");
        assert_eq!(out.class(), Class::Secret, "a secret input gives a secret output");
        let got = out.download().expect("dl");
        drop(out);
        drop(sv);
        drop(sb);
        let enc = hash_pcs::RsEncoder::<B>::new(m);
        for (k, base) in [0usize, 1].iter().enumerate() {
            let row = &rows[base * (m + pad)..(base + 1) * (m + pad)];
            let mut w = vec![B::zero(); n_enc];
            let mut s = vec![B::zero(); n_enc];
            enc.encode_into_padded(&row[..m], &row[m..], &mut w, &mut s);
            assert_eq!(&got[k * n_enc..(k + 1) * n_enc], &w[..], "mask row {k} m {m}");
        }
    }
    println!("k5 secret encode: pass");
}

fn case_commit(rng: &mut Gen) {
    let pcs = LigeroPcs { queries: 40 };
    for &nv in COMMIT_NV {
        let (m_rows, m_cols, n_enc) = shape(nv, pcs.queries);
        let evals = vals(rng, 1 << nv);
        let parts = k5::commit(&evals, &[], 0, m_rows, m_cols, n_enc, true).expect("k5::commit");
        let (lv, col) = pin_parts(&evals, m_rows, m_cols, n_enc);
        assert_eq!(parts.levels, lv, "levels nv {nv}");
        assert_eq!(parts.encoded_col, col, "encoded_col (Montgomery) nv {nv}");
        let msg_u64: Vec<u64> = evals.iter().map(|&x| model::canon(x)).collect();
        let g = parts.gpu_msg.as_ref().expect("register = true gives gpu_msg");
        assert_eq!(g.download_u64().expect("dl"), msg_u64, "gpu_msg nv {nv}");
        if nv <= 12 {
            let m = model::commit_parts_model(&evals, &[], 0, m_rows, m_cols, n_enc).expect("model");
            assert_eq!(m.levels, lv, "model levels nv {nv}");
            assert_eq!(m.encoded_col, col, "model col nv {nv}");
        }
        let (st, c) = hash_pcs::state_from_parts(evals.clone(), vec![], 0, false, parts, m_rows, m_cols, n_enc);
        let (ps, pc) = pin_commit(&pcs, &evals, nv);
        assert_eq!((c.root, c.hide), (pc.root, pc.hide), "root nv {nv}");
        let pt: Vec<E> = ext_vals(rng, nv);
        assert!(same_open(&open(&pcs, &st, &pt, false), &open(&pcs, &ps, &pt, false)), "open bytes nv {nv}");
        let parts2 = k5::commit(&evals, &[], 0, m_rows, m_cols, n_enc, false).expect("k5::commit");
        assert!(parts2.gpu_msg.is_none(), "register = false gives no gpu_msg");
    }
    println!("k5 commit: {} n_vars pass", COMMIT_NV.len());
}

fn case_commit_many(rng: &mut Gen) {
    let pcs = LigeroPcs { queries: 12 };
    for &(b, nv) in MANY {
        let (m_rows, m_cols, n_enc) = shape(nv, pcs.queries);
        let polys: Vec<Vec<B>> = (0..b).map(|_| vals(rng, 1 << nv)).collect();
        let refs: Vec<&[B]> = polys.iter().map(|p| p.as_slice()).collect();
        let pads = vec![Vec::new(); b];
        let parts = k5::commit_many(&refs, &pads, 0, m_rows, m_cols, n_enc).expect("k5::commit_many");
        let mut pin = None;
        flags::with(Wp::K5, false, || pin = Some(pcs.commit_many_gpu(&refs, nv, false)));
        let pin = pin.expect("pin commit_many ran");
        assert_eq!(parts.len(), b);
        for (i, (pt_, (ps, pc))) in parts.into_iter().zip(pin.iter()).enumerate() {
            let (lv, col) = pin_parts(&polys[i], m_rows, m_cols, n_enc);
            assert_eq!(pt_.levels, lv, "levels b {b} nv {nv} poly {i}");
            assert_eq!(pt_.encoded_col, col, "col b {b} nv {nv} poly {i}");
            assert!(pt_.gpu_msg.is_some(), "every poly registers");
            let (st, c) = hash_pcs::state_from_parts(polys[i].clone(), vec![], 0, false, pt_, m_rows, m_cols, n_enc);
            assert_eq!(c.root, pc.root, "root b {b} nv {nv} poly {i}");
            let x = ext_vals(rng, nv);
            assert!(same_open(&open(&pcs, &st, &x, false), &open(&pcs, ps, &x, false)), "open b {b} poly {i}");
        }
    }
    // A batch that ZKML_COMMIT_BATCH_MB splits (chunks of 2 of 5), hook on vs off.
    let nv = 17;
    let polys: Vec<Vec<B>> = (0..5).map(|_| vals(rng, 1 << nv)).collect();
    let refs: Vec<&[B]> = polys.iter().map(|p| p.as_slice()).collect();
    // SAFETY: tests run with --test-threads=1.
    unsafe { std::env::set_var("ZKML_COMMIT_BATCH_MB", "4") };
    let (mut on, mut off) = (None, None);
    flags::with(Wp::K5, true, || on = Some(pcs.commit_many_gpu(&refs, nv, false)));
    flags::with(Wp::K5, false, || off = Some(pcs.commit_many_gpu(&refs, nv, false)));
    // SAFETY: as above.
    unsafe { std::env::remove_var("ZKML_COMMIT_BATCH_MB") };
    let (on, off) = (on.expect("on"), off.expect("off"));
    for (i, (a, b)) in on.iter().zip(&off).enumerate() {
        assert_eq!(a.1.root, b.1.root, "chunked root poly {i}");
        let x = ext_vals(rng, nv);
        assert!(same_open(&open(&pcs, &a.0, &x, false), &open(&pcs, &b.0, &x, false)), "chunked open {i}");
    }
    println!("k5 commit_many: {} shapes and a chunked batch pass", MANY.len());
}

/// The `gpu_hiding_commit_matches_cpu_with_a_seeded_pad` shapes
/// (n_vars 13 and 21), direct and through the hooks, plus `pad_cols` 1 and m/2.
fn case_commit_pad(rng: &mut Gen) {
    let q = zkml_reduction::committed_wide_exp::QUERIES;
    for nv in [13usize, 21] {
        let (m_rows, m_cols, n_enc) = shape(nv, q);
        let pc = zkml_reduction::hash_pcs::pad_len(nv, q, true);
        assert!(pc > 0, "nv {nv}: a real pad");
        let evals = vals(rng, 1 << nv);
        let pad = vals(rng, m_rows * pc);
        let parts = k5::commit(&evals, &pad, pc, m_rows, m_cols, n_enc, false).expect("k5::commit with pad");
        let (lv, col) = pin_parts_pad(&evals, &pad, pc, m_rows, m_cols, n_enc);
        assert_eq!(parts.levels, lv, "pad levels nv {nv}");
        assert_eq!(parts.encoded_col, col, "pad encoded_col nv {nv}");
        let m = model::commit_parts_model(&evals, &pad, pc, m_rows, m_cols, n_enc).expect("model");
        assert_eq!((m.levels == lv, m.encoded_col == col), (true, true), "pad model nv {nv}");
        let polys = [evals.as_slice(), evals.as_slice()];
        let pads = vec![pad.clone(), vals(rng, m_rows * pc)];
        let many = k5::commit_many(&polys, &pads, pc, m_rows, m_cols, n_enc).expect("commit_many with pads");
        for (i, p) in many.iter().enumerate() {
            let (l, c) = pin_parts_pad(&evals, &pads[i], pc, m_rows, m_cols, n_enc);
            assert!(p.levels == l && p.encoded_col == c, "pad commit_many nv {nv} poly {i}");
        }
        assert!(many[0].levels != many[1].levels, "2 pads give 2 roots");
        let h = k5::hook_commit(&evals, &pad, pc, m_rows, m_cols, n_enc, true, false).expect("hook_commit with pad");
        assert!(h.levels == lv && h.encoded_col == col && h.gpu_msg.is_some(), "hook pad nv {nv}");
        let (_, c) = hash_pcs::state_from_parts(evals.clone(), pad.clone(), pc, false, h, m_rows, m_cols, n_enc);
        let pin_h = k5::CommitParts { levels: lv, encoded_col: col.clone().into(), gpu_msg: None };
        let (_, pc_) = hash_pcs::state_from_parts(evals.clone(), pad.clone(), pc, false, pin_h, m_rows, m_cols, n_enc);
        assert_eq!((c.root, c.hide), (pc_.root, pc_.hide), "hook pad root nv {nv}");
        let hm = k5::hook_commit_many(&polys, &pads, pc, m_rows, m_cols, n_enc, false).expect("hook_commit_many pads");
        for (i, p) in hm.iter().enumerate() {
            let (l, c) = pin_parts_pad(&evals, &pads[i], pc, m_rows, m_cols, n_enc);
            assert!(p.levels == l && p.encoded_col == c, "hook pad commit_many nv {nv} poly {i}");
        }
    }
    for (m_rows, m_cols, pc) in [(4usize, 64usize, 1usize), (4, 64, 32), (2, 1024, 512)] {
        let n_enc = 2 * m_cols;
        let evals = vals(rng, m_rows * m_cols);
        let pad = vals(rng, m_rows * pc);
        let h = k5::hook_commit(&evals, &pad, pc, m_rows, m_cols, n_enc, false, false).expect("hook pad small");
        let (lv, col) = pin_parts_pad(&evals, &pad, pc, m_rows, m_cols, n_enc);
        assert!(h.levels == lv && h.encoded_col == col, "hook pad {m_rows}x{m_cols} pc {pc}");
    }
    println!("k5 commit with pads (direct and hooks): n_vars 13 and 21, pad_cols 1 and m/2 pass");
}

fn case_open_v(rng: &mut Gen) {
    for &(m_rows, m_cols) in OPEN {
        let msg = vals(rng, m_rows * m_cols);
        let u: Vec<u64> = msg.iter().map(|&x| model::canon(x)).collect();
        let h = crate::gpu_ntt::GpuMatrix::register(&u).expect("register");
        let eq = ext_vals(rng, m_rows);
        let got = k5::hook_open_v(&h, &msg, &eq, m_rows, m_cols).expect("hook_open_v answers");
        assert_eq!(got, h.restrict(&eq, m_rows, m_cols, true).expect("pin restrict"), "vs restrict");
        assert_eq!(got, model::rowcombine_model(&msg, &eq, m_rows, m_cols), "vs model {m_rows}x{m_cols}");
        assert!(k5::hook_open_v(&h, &msg, &eq[..m_rows - 1], m_rows, m_cols).is_none(), "bad eq_row");
    }
    println!("k5 open_v: {} shapes pass", OPEN.len());
}

fn case_open_v_host(rng: &mut Gen) {
    for &(m_rows, m_cols) in OPEN {
        let msg = vals(rng, m_rows * m_cols);
        let eq_row = ext_vals(rng, m_rows);
        let eq_col = ext_vals(rng, m_cols);
        let (v, val) = k5::hook_open_v_host(&msg, &eq_row, &eq_col, m_rows, m_cols).expect("answers");
        assert!(val.is_none(), "the value fusion is off (F4)");
        assert_eq!(v, model::rowcombine_model(&msg, &eq_row, m_rows, m_cols), "vs model {m_rows}x{m_cols}");
        // A mirror miss forced by forget, then the same call again.
        mirror::forget(&msg);
        let (v2, _) = k5::hook_open_v_host(&msg, &eq_row, &eq_col, m_rows, m_cols).expect("answers");
        assert_eq!(v2, v, "miss then hit {m_rows}x{m_cols}");
        let before = count("sub.1to1.k5.open_v_host");
        assert!(k5::hook_open_v_host(&msg, &eq_row[..m_rows - 1], &eq_col, m_rows, m_cols).is_none());
        assert!(k5::hook_open_v_host(&msg[1..], &eq_row, &eq_col, m_rows, m_cols).is_none());
        assert_eq!(count("sub.1to1.k5.open_v_host"), before, "a shape refusal makes no census record");
    }
    println!("k5 open_v_host: {} shapes pass", OPEN.len());
}

/// 2 CPU-committed states of one message have `gpu_msg = None`: H11b's arm.
fn host_states(pcs: &LigeroPcs, evals: &[B], nv: usize) -> (LigeroProverState<B>, LigeroProverState<B>) {
    let (a, _) = MultilinearPcs::<B>::commit(pcs, evals, nv);
    let (b, _) = MultilinearPcs::<B>::commit(pcs, evals, nv);
    a.exempt_from_k_rule();
    b.exempt_from_k_rule();
    (a, b)
}

fn case_open_ext_host(rng: &mut Gen) {
    let pcs = LigeroPcs { queries: 40 };
    for nv in [4usize, 9, 12, 16] {
        let evals = vals(rng, 1 << nv);
        let (a, b) = host_states(&pcs, &evals, nv);
        for _ in 0..2 {
            let x = ext_vals(rng, nv);
            let before = count("sub.1to1.k5.open_v_host").device;
            let on = open(&pcs, &a, &x, true);
            assert!(count("sub.1to1.k5.open_v_host").device > before, "H11b answered nv {nv}");
            assert!(same_open(&on, &open(&pcs, &b, &x, false)), "open_ext hook on/off nv {nv}");
            assert_eq!(on.0, crate::sumcheck_ext::eval_base_at_ext(&evals, &x), "value nv {nv}");
        }
    }
    println!("k5 open_ext host arm: pass");
}

fn case_cast_opens(rng: &mut Gen) {
    let pcs = LigeroPcs { queries: 40 };
    for &(nv, cols) in CAST {
        let cols: Vec<Vec<B>> = (0..cols).map(|_| vals(rng, 1 << nv)).collect();
        let states: Vec<_> = cols.iter().map(|c| host_states(&pcs, c, nv)).collect();
        let (x1, x2) = (ext_vals(rng, nv), ext_vals(rng, nv));
        for (k, (a, b)) in states.iter().enumerate() {
            let on1 = open(&pcs, a, &x1, true);
            let on2 = open(&pcs, a, &x2, true);
            assert!(on1.1.v() != on2.1.v(), "2 points give 2 different v, col {k}");
            assert!(same_open(&on1, &open(&pcs, b, &x1, false)), "cast open 1 nv {nv} col {k}");
            assert!(same_open(&on2, &open(&pcs, b, &x2, false)), "cast open 2 nv {nv} col {k}");
        }
    }
    println!("k5 cast-shaped opens: pass");
}

/// The unembedding-weight shape, m_rows * m_cols = 2^28 at 40 queries.
fn case_open_unemb(rng: &mut Gen) {
    use rayon::prelude::*;
    let nv = 28;
    let (m_rows, m_cols, _) = shape(nv, 40);
    let seed = rng.next_u64() | 1;
    let msg: Vec<B> = (0..1u64 << nv).into_par_iter().map(|k| B::from(k.wrapping_mul(seed) % P)).collect();
    let eq_row = ext_vals(rng, m_rows);
    let t = std::time::Instant::now();
    let (v, _) = k5::hook_open_v_host(&msg, &eq_row, &[], m_rows, m_cols).expect("answers at 2^28");
    let dev_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let want = cpu_v(&msg, &eq_row, m_rows, m_cols);
    let host_ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!(v, want, "open_unemb shape vs cpu_v");
    let probe: Vec<usize> = vec![0, 1, m_cols / 2, m_cols - 1];
    for j in probe {
        let mut s = E::zero();
        for i in 0..m_rows {
            s += eq_row[i] * zkml_reduction::hash_pcs::lift2(msg[i * m_cols + j]);
        }
        assert_eq!(v[j], s, "open_unemb column {j} vs a serial sum");
    }
    // A dimension of 2^31 or more is refused before any launch.
    let one = DevBuf::<B>::upload(&msg[..1], Class::Work).expect("upload 1");
    for (r, c) in [(1usize, 1usize << 32), (1 << 32, 1), (1, 1 << 31)] {
        let fake = mirror::DevView::<B>::from_raw(one.ptr() as usize, r * c, Class::Work);
        let got = k5::rowcombine_view(&fake, &eq_row[..1], r, c);
        assert!(matches!(got, Err(crate::gpu1to1::core::DevErr::Shape(_))), "{r}x{c} must be Shape");
    }
    assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "the Shape refusals launched nothing");
    println!("k5 open_unemb: {m_rows}x{m_cols} pass (dev_miss_ms={dev_ms:.1} host_ms={host_ms:.1}, not of record); 2^31+ dims refused");
}

/// The pin `cpu_v` body (`src/hash_pcs.rs`, `open_ext`), for the microbench.
fn cpu_v(msg: &[B], eq_row: &[E], m_rows: usize, m_cols: usize) -> Vec<E> {
    use rayon::prelude::*;
    (0..m_rows)
        .into_par_iter()
        .fold(
            || vec![E::zero(); m_cols],
            |mut acc, i| {
                let e = eq_row[i];
                for (a, &m) in acc.iter_mut().zip(&msg[i * m_cols..(i + 1) * m_cols]) {
                    *a += e * zkml_reduction::hash_pcs::lift2(m);
                }
                acc
            },
        )
        .reduce(
            || vec![E::zero(); m_cols],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        )
}

/// Microbench (`L3_BENCH=1` only): host `cpu_v` against the device row
/// combine, miss (upload) and hit (resident view), median of 5, at cast shapes.
fn bench_open_v_host(rng: &mut Gen) {
    if std::env::var_os("L3_BENCH").is_none() {
        println!("k5 bench: skipped (L3_BENCH unset)");
        return;
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let threads = rayon::current_num_threads();
    let pcs = LigeroPcs { queries: 40 };
    for nv in [16usize, 20, 24, 26] {
        let (m_rows, m_cols, n_enc) = shape(nv, 40);
        let evals = vals(rng, 1 << nv);
        let (mut k, mut p) = (vec![], vec![]);
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let parts = k5::commit(&evals, &[], 0, m_rows, m_cols, n_enc, true).expect("k5::commit");
            k.push(t.elapsed().as_secs_f64() * 1e3);
            drop(parts);
            let t = std::time::Instant::now();
            let st = pin_commit(&pcs, &evals, nv);
            p.push(t.elapsed().as_secs_f64() * 1e3);
            drop(st);
        }
        println!(
            "K5_BENCH commit nv={nv} m_rows={m_rows} n_enc={n_enc} threads={threads} k5_ms={:.1} pin_commit_gpu_ms={:.1}",
            med(k),
            med(p)
        );
    }
    for nv in [12usize, 16, 18, 19, 20, 21, 22, 23, 24, 25] {
        let (m_rows, m_cols, _) = shape(nv, 40);
        let msg = vals(rng, 1 << nv);
        let eq = ext_vals(rng, m_rows);
        let mv = DevBuf::<B>::upload(&msg, Class::Work).expect("upload").view();
        let want = cpu_v(&msg, &eq, m_rows, m_cols);
        let (mut h, mut miss, mut hit) = (vec![], vec![], vec![]);
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let a = cpu_v(&msg, &eq, m_rows, m_cols);
            h.push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            let b = k5::hook_open_v_host(&msg, &eq, &[], m_rows, m_cols).expect("answers").0;
            miss.push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            let c = k5::rowcombine_view(&mv, &eq, m_rows, m_cols).expect("hit");
            hit.push(t.elapsed().as_secs_f64() * 1e3);
            assert!(a == want && b == want && c == want, "bench nv {nv}: results differ");
        }
        println!(
            "K5_BENCH open_v_host nv={nv} m_rows={m_rows} m_cols={m_cols} threads={threads} host_ms={:.3} dev_miss_ms={:.3} dev_hit_ms={:.3}",
            med(h),
            med(miss),
            med(hit)
        );
    }
}

/// The packed host bytes `SecretBuf` hashes at upload (gate mode).
fn packed(x: &[B]) -> Vec<u8> {
    use crate::gpu1to1::core::DevElem;
    let mut b = vec![0u8; x.len() * <B as DevElem>::BYTES];
    <B as DevElem>::pack(x, &mut b);
    b
}

/// The commit pad's origin is its draw (seeded: `Seeded`, `os_rng`:
/// `Fresh`); gate mode also reads the per-origin seen-sets.
fn case_pad_origin(rng: &mut Gen) {
    assert_eq!(k5::pad_origin(true), Origin::Seeded, "a registered pad is Seeded");
    assert_eq!(k5::pad_origin(false), Origin::Fresh, "an OS-entropy pad is Fresh");
    let (m_rows, m_cols, pc) = (4usize, 64usize, 8usize);
    let n_enc = 2 * m_cols;
    let evals = vals(rng, m_rows * m_cols);
    let seen = |b: &[u8]| [Origin::Fresh, Origin::Seeded, Origin::Stored].map(|o| crate::gpu1to1::k2::seen_uses(b, o));
    for registered in [true, false] {
        let pad = vals(rng, m_rows * pc);
        let b = packed(&pad);
        let s0 = seen(&b);
        let h = k5::hook_commit(&evals, &pad, pc, m_rows, m_cols, n_enc, false, registered).expect("answers");
        let (lv, col) = pin_parts_pad(&evals, &pad, pc, m_rows, m_cols, n_enc);
        assert!(h.levels == lv && h.encoded_col == col, "pad origin commit registered={registered}");
        let pads = vec![vals(rng, m_rows * pc), vals(rng, m_rows * pc)];
        let bm: Vec<Vec<u8>> = pads.iter().map(|p| packed(p)).collect();
        let sm: Vec<_> = bm.iter().map(|b| seen(b)).collect();
        let polys = [evals.as_slice(), evals.as_slice()];
        let _ = k5::hook_commit_many(&polys, &pads, pc, m_rows, m_cols, n_enc, registered).expect("answers");
        if flags::gate_mode() {
            let s1 = seen(&b);
            let want = |s: [u32; 3]| if registered { [s[0], s[1] + 1, s[2]] } else { [s[0] + 1, s[1], s[2]] };
            assert_eq!(s1, want(s0), "hook_commit seen-sets registered={registered} (Fresh, Seeded, Stored)");
            for (b, s) in bm.iter().zip(&sm) {
                assert_eq!(seen(b), want(*s), "hook_commit_many seen-sets registered={registered}");
            }
        }
    }
    println!("k5 pad origin: Seeded/Fresh by draw pass (gate seen-sets {})", flags::gate_mode());
}

/// The same at the sites: H8, H9 and H10 commit a seeded pad as `Seeded` and an
/// `os_rng` pad as `Fresh`, inside and outside the registered scope.
fn case_pad_sites(rng: &mut Gen) {
    let pcs = LigeroPcs { queries: zkml_reduction::committed_wide_exp::QUERIES };
    let nv = 13;
    let dir = std::env::temp_dir().join(format!("zkml-k5-pad-sites-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let seed = dir.join("sites.seed");
    std::fs::write(&seed, b"k5 pad sites").expect("seed file");
    let seen = |b: &[u8]| [Origin::Fresh, Origin::Seeded, Origin::Stored].map(|o| crate::gpu1to1::k2::seen_uses(b, o));
    for registered in [true, false] {
        crate::hide_seed::tests::set_seeds(registered.then_some(seed.as_path()));
        let ev: Vec<Vec<B>> = (0..4).map(|_| vals(rng, 1 << nv)).collect();
        let (c0, m0) = (count("sub.1to1.k5.commit").device, count("sub.1to1.k5.commit_many").device);
        let mut st = vec![];
        flags::with(Wp::K5, true, || {
            st.push(("H8", pcs.commit_gpu(&ev[0], nv, true).0));
            st.push(("H10", hash_pcs::commit_owned_maybe_gpu(&pcs, ev[1].clone(), nv, true, true).0));
            for s in pcs.commit_many_gpu(&[ev[2].as_slice(), ev[3].as_slice()], nv, true) {
                st.push(("H9", s.0));
            }
        });
        assert_eq!(count("sub.1to1.k5.commit").device, c0 + 2, "H8 and H10 on the device registered={registered}");
        assert_eq!(count("sub.1to1.k5.commit_many").device, m0 + 1, "H9 on the device registered={registered}");
        let want = if registered { [0, 1, 0] } else { [1, 0, 0] };
        for (site, s) in &st {
            let (pad, reg) = s.pad_for_test();
            assert!(!pad.is_empty() && reg == registered, "{site}: hiding pad, registered={registered}");
            if flags::gate_mode() {
                assert_eq!(seen(&packed(pad)), want, "{site} seen-sets registered={registered} (Fresh, Seeded, Stored)");
            }
            mirror::forget(s.msg());
        }
    }
    crate::hide_seed::tests::set_seeds(None);
    let _ = std::fs::remove_dir_all(&dir);
    println!("k5 pad sites: H8 H9 H10 Seeded/Fresh by scope pass (gate seen-sets {})", flags::gate_mode());
}

/// The pin host body of `open_ext` up to the value: eq tables, `cpu_v`, fold.
fn pin_open_body(msg: &[B], pt: &[E], lc: usize, m_rows: usize, m_cols: usize) -> (Vec<E>, E) {
    let eq_col = zkml_reduction::hash_pcs::eq_weights_gl2(&pt[..lc]);
    let eq_row = zkml_reduction::hash_pcs::eq_weights_gl2(&pt[lc..]);
    let v = cpu_v(msg, &eq_row, m_rows, m_cols);
    let value = eq_col.iter().zip(&v).fold(E::zero(), |s, (a, b)| s + *a * *b);
    (v, value)
}

fn prof_count(k: &str) -> u64 {
    crate::profile::report().into_iter().find(|(s, _, _)| *s == k).map(|(_, _, n)| n).unwrap_or(0)
}

/// Set H11b's size cutoff off (small test shapes reach the twin) or back on.
fn no_cutoff(on: bool) {
    #[cfg(feature = "gk_test")]
    k5::fault::no_cutoff(on);
    let _ = on;
}

/// Below `OPEN_HOST_MIN` H11b declines with no census record and the pin
/// body runs; from it H11b answers. `open_ext` with K5 on equals K5 off and
/// records `open.eq`, `open.v` and `open.value` once per open on both sides.
fn case_open_cutoff(rng: &mut Gen) {
    no_cutoff(false);
    let was = crate::profile::enabled();
    crate::profile::set_enabled(true);
    let pcs = LigeroPcs { queries: 40 };
    let (mut below, mut above) = (0, 0);
    let h = k5::OPEN_HOST_MIN.trailing_zeros() as usize;
    for nv in [12usize, h - 1, h, h + 1] {
        let (m_rows, m_cols, _) = shape(nv, pcs.queries);
        let n = m_rows * m_cols;
        assert_eq!(n, 1 << nv, "shape nv {nv}");
        let msg = vals(rng, n);
        let eq_row = ext_vals(rng, m_rows);
        let before = count("sub.1to1.k5.open_v_host");
        let r = k5::hook_open_v_host(&msg, &eq_row, &[], m_rows, m_cols);
        let after = count("sub.1to1.k5.open_v_host");
        if n < k5::OPEN_HOST_MIN {
            below += 1;
            assert!(r.is_none(), "below the cutoff H11b declines nv {nv}");
            assert!(after == before, "a decline below the cutoff makes no census record nv {nv}");
        } else {
            above += 1;
            let (v, val) = r.expect("from the cutoff H11b answers");
            assert!(val.is_none(), "the value stays on the host nv {nv}");
            assert_eq!(v, cpu_v(&msg, &eq_row, m_rows, m_cols), "H11b from the cutoff nv {nv}");
            assert_eq!(after.device, before.device + 1, "one device record nv {nv}");
        }
        let (a, b) = host_states(&pcs, &msg, nv);
        let x = ext_vals(rng, nv);
        let leaves = || (prof_count("open.eq"), prof_count("open.v"), prof_count("open.value"));
        let (e0, v0, w0) = leaves();
        let d0 = count("sub.1to1.k5.open_v_host").device;
        let on = open(&pcs, &a, &x, true);
        assert_eq!(leaves(), (e0 + 1, v0 + 1, w0 + 1), "one record per open leaf nv {nv}");
        let dev = count("sub.1to1.k5.open_v_host").device - d0;
        assert_eq!(dev, u64::from(n >= k5::OPEN_HOST_MIN), "open_ext takes H11b only from the cutoff nv {nv}");
        assert!(same_open(&on, &open(&pcs, &b, &x, false)), "open_ext K5 on/off nv {nv}");
        assert_eq!(on.0, crate::sumcheck_ext::eval_base_at_ext(&msg, &x), "value nv {nv}");
        mirror::forget(a.msg());
    }
    assert!(below > 0 && above > 0, "both sides of the cutoff ran");
    crate::profile::set_enabled(was);
    no_cutoff(true);
    println!("k5 open cutoff (Z27, 2^{h}): {below} shapes below decline, {above} from it answer; open_ext on = off");
}

/// H11b path and the K2 mirror: with K2 on, a host-arm message that one open
/// published is a hit at the next open, and an H10 commit publishes it first.
fn case_mirror_hits(rng: &mut Gen) {
    let pcs = LigeroPcs { queries: 40 };
    let mut ran = false;
    flags::with(Wp::K2, true, || {
        ran = true;
        for nv in [9usize, 14, 18] {
            let (m_rows, m_cols, _) = shape(nv, pcs.queries);
            let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
            let evals = vals(rng, 1 << nv);
            let (a, b) = host_states(&pcs, &evals, nv);
            mirror::forget(a.msg());
            let (h0, m0) = k5::open_counts();
            let x1 = ext_vals(rng, nv);
            let on1 = open(&pcs, &a, &x1, true);
            let (h1, m1) = k5::open_counts();
            assert_eq!((h1, m1), (h0, m0 + 1), "first open of a host state misses nv {nv}");
            assert!(mirror::peek(a.msg()), "the miss published the message nv {nv}");
            let x2 = ext_vals(rng, nv);
            let on2 = open(&pcs, &a, &x2, true);
            let (h2, m2) = k5::open_counts();
            assert_eq!((h2, m2), (h1 + 1, m1), "second open hits the mirror nv {nv}");
            assert!(same_open(&on1, &open(&pcs, &b, &x1, false)), "hit/miss bytes 1 nv {nv}");
            assert!(same_open(&on2, &open(&pcs, &b, &x2, false)), "hit/miss bytes 2 nv {nv}");
            let (v, _) = k5::hook_open_v_host(a.msg(), &zkml_reduction::hash_pcs::eq_weights_gl2(&x2[lc..]), &[], m_rows, m_cols)
                .expect("H11b answers");
            let (h3, _) = k5::open_counts();
            assert_eq!(h3, h2 + 1, "H11b itself hits nv {nv}");
            assert_eq!(v, pin_open_body(&evals, &x2, lc, m_rows, m_cols).0, "H11b on a hit nv {nv}");
            let mut ow = None;
            flags::with(Wp::K5, true, || ow = Some(hash_pcs::commit_owned_maybe_gpu(&pcs, evals.clone(), nv, false, true)));
            let (ow, _) = ow.expect("H10 commit");
            assert!(mirror::peek(ow.msg()), "the H10 commit published its message nv {nv}");
            let (h4, m4) = k5::open_counts();
            let on3 = open(&pcs, &ow, &x1, true);
            assert_eq!(k5::open_counts(), (h4 + 1, m4), "an H10 state hits at its first open nv {nv}");
            assert!(same_open(&on3, &on1), "H10 state open bytes nv {nv}");
            mirror::forget(a.msg());
            mirror::forget(ow.msg());
        }
        // A reused address with equal mirror samples: the mirror key misses it.
        let nv = 12;
        let (m_rows, m_cols, n_enc) = shape(nv, pcs.queries);
        let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
        let mut msg = vals(rng, 1 << nv);
        let pt = ext_vals(rng, nv);
        let eqr = eq_weights_gl2(&pt[lc..]);
        let (v1, _) = k5::hook_open_v_host(&msg, &eqr, &[], m_rows, m_cols).expect("answers");
        assert_eq!(v1, pin_open_body(&msg, &pt, lc, m_rows, m_cols).0, "stale case first open");
        let fp = mirror::fingerprint(&msg);
        msg[1] += B::from(1u64);
        assert_eq!(mirror::fingerprint(&msg), fp, "index 1 is not a mirror sample");
        let (h0, m0) = k5::open_counts();
        let (v2, _) = k5::hook_open_v_host(&msg, &eqr, &[], m_rows, m_cols).expect("answers");
        assert_eq!(v2, pin_open_body(&msg, &pt, lc, m_rows, m_cols).0, "stale entry dropped, new bytes used");
        assert_eq!(k5::open_counts(), (h0, m0 + 1), "the changed message misses the mirror");
        let parts = k5::commit(&msg, &[], 0, m_rows, m_cols, n_enc, false).expect("k5::commit");
        msg[1] += B::from(1u64);
        let parts2 = k5::commit(&msg, &[], 0, m_rows, m_cols, n_enc, false).expect("k5::commit");
        let (lv, col) = pin_parts(&msg, m_rows, m_cols, n_enc);
        assert!(parts2.levels == lv && parts2.encoded_col == col && parts.levels != lv, "commit after an in-place change");
        mirror::forget(&msg);
    });
    assert!(ran, "the K2 case ran");
    println!("k5 mirror hits (K2 on): miss, publish, hit, H10 publish, stale entry pass");
}

/// K5 draws nothing. The hooks leave both draw counters alone, and a hiding
/// open draws the same (one mask row) with K5 on or off.
fn case_draws(rng: &mut Gen) {
    use crate::gpu1to1::trace::draw_counts;
    let c = || draw_counts().map(|(_, n)| n);
    let (m_rows, m_cols, pc) = (4usize, 64usize, 8usize);
    let n_enc = 2 * m_cols;
    let evals = vals(rng, m_rows * m_cols);
    let pad = vals(rng, m_rows * pc);
    let c0 = c();
    let _ = k5::hook_commit(&evals, &pad, pc, m_rows, m_cols, n_enc, true, false).expect("answers");
    let polys = [evals.as_slice(), evals.as_slice()];
    let _ = k5::hook_commit_many(&polys, &[pad.clone(), pad.clone()], pc, m_rows, m_cols, n_enc, true).expect("answers");
    let nv = 8;
    let (r, cc, _) = shape(nv, 40);
    let msg = vals(rng, 1 << nv);
    let _ = k5::hook_open_v_host(&msg, &ext_vals(rng, r), &[], r, cc).expect("answers");
    assert_eq!(c(), c0, "K5 hooks made a draw");
    let q = zkml_reduction::committed_wide_exp::QUERIES;
    let pcs = LigeroPcs { queries: q };
    let nv = 13;
    let ev = vals(rng, 1 << nv);
    let mut sc = None;
    flags::with(Wp::K5, false, || sc = Some(pcs.commit_gpu(&ev, nv, true)));
    let (st, _) = sc.expect("hiding commit");
    st.exempt_from_k_rule();
    let pt = ext_vals(rng, nv);
    let a = c();
    let _ = open(&pcs, &st, &pt, false);
    let b = c();
    let _ = open(&pcs, &st, &pt, true);
    let d = c();
    assert_eq!([b[0] - a[0], b[1] - a[1]], [d[0] - b[0], d[1] - b[1]], "hiding open draws, K5 off vs on");
    println!("k5 draws: hooks 0 draws, hiding open off {:?} = on", [b[0] - a[0], b[1] - a[1]]);
}

/// Cutoff at odd shapes, the production path, stale past chunk 0, cast.
fn case_v4_edges(rng: &mut Gen) {
    no_cutoff(false);
    let was = crate::profile::enabled();
    crate::profile::set_enabled(true);
    // The cutoff is on n = m_rows * m_cols, at non-square shapes too.
    let (h, cut) = (k5::OPEN_HOST_MIN.trailing_zeros() as usize, k5::OPEN_HOST_MIN);
    assert!(h % 2 == 0 && cut == 1 << h, "V1 shapes need an even power of two");
    let s = 1usize << (h / 2);
    for &(r, c) in &[(s - 1, s + 1), (3, (cut - 1) / 3), (s, s), (1, cut), (s + 1, s)] {
        let n = r * c;
        let msg = vals(rng, n);
        let eq_row = ext_vals(rng, r);
        let before = count("sub.1to1.k5.open_v_host");
        let got = k5::hook_open_v_host(&msg, &eq_row, &[], r, c);
        let after = count("sub.1to1.k5.open_v_host");
        if n < cut {
            assert!(got.is_none(), "V1 {r}x{c} below 2^{h} declines");
            assert!(after == before, "V1 {r}x{c} no census record");
        } else {
            let (v, val) = got.expect("V1 from the cutoff answers");
            assert!(val.is_none(), "V1 value stays on the host");
            assert_eq!(v, model::rowcombine_model(&msg, &eq_row, r, c), "V1 {r}x{c} vs model");
            assert_eq!(after.device, before.device + 1, "V1 {r}x{c} one device record");
            assert!(k5::hook_open_v_host(&msg, &eq_row[..r - 1], &[], r, c).is_none(), "V1 bad eq_row");
            assert!(k5::hook_open_v_host(&msg[1..], &eq_row, &[], r, c).is_none(), "V1 bad msg len");
            assert_eq!(count("sub.1to1.k5.open_v_host"), after, "V1 refusals make no record");
        }
        mirror::forget(&msg);
    }
    // The production path (cutoff on): a decline below the cutoff,
    // a device error and a device answer at it each give 1 open.v.
    let pcs = LigeroPcs { queries: 40 };
    for (nv, step) in [(h - 1, 0u32), (h, 1), (h, 8), (h, 0)] {
        let msg = vals(rng, 1 << nv);
        let (a, b) = host_states(&pcs, &msg, nv);
        let x = ext_vals(rng, nv);
        let (v0, e0, w0) = (prof_count("open.v"), prof_count("open.eq"), prof_count("open.value"));
        let c0 = count("sub.1to1.k5.open_v_host");
        #[cfg(feature = "gk_test")]
        k5::fault::set(step);
        let on = open(&pcs, &a, &x, true);
        #[cfg(feature = "gk_test")]
        k5::fault::set(0);
        assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "V2 nv {nv} step {step}: error left");
        let c1 = count("sub.1to1.k5.open_v_host");
        assert_eq!(
            (prof_count("open.v"), prof_count("open.eq"), prof_count("open.value")),
            (v0 + 1, e0 + 1, w0 + 1),
            "V2 nv {nv} step {step}: one record per open leaf"
        );
        let fired = nv >= h;
        let failed = fired && step != 0 && cfg!(feature = "gk_test");
        assert_eq!(c1.launch_failed - c0.launch_failed, u64::from(failed), "V2 nv {nv} step {step} launchX");
        assert_eq!(c1.device - c0.device, u64::from(fired && !failed), "V2 nv {nv} step {step} device");
        assert!(same_open(&on, &open(&pcs, &b, &x, false)), "V2 nv {nv} step {step}: on = off");
        assert_eq!(on.0, crate::sumcheck_ext::eval_base_at_ext(&msg, &x), "V2 value nv {nv}");
        mirror::forget(a.msg());
    }
    // K2 on, nv 20, cutoff on: miss, hit, then an in-place change at an
    // index that is neither a mirror sample nor in the first 2^14 hash chunk.
    let mut ran = false;
    flags::with(Wp::K2, true, || {
        ran = true;
        let (r, c, _) = shape(20, 40);
        let mut msg = vals(rng, r * c);
        let eq_row = ext_vals(rng, r);
        mirror::forget(&msg);
        let (h0, m0) = k5::open_counts();
        let (v1, _) = k5::hook_open_v_host(&msg, &eq_row, &[], r, c).expect("V3 answers");
        assert_eq!(k5::open_counts(), (h0, m0 + 1), "V3 first use misses");
        assert!(mirror::peek(&msg), "V3 the miss published");
        let (v2, _) = k5::hook_open_v_host(&msg, &eq_row, &[], r, c).expect("V3 answers");
        assert_eq!(k5::open_counts(), (h0 + 1, m0 + 1), "V3 second use hits");
        assert_eq!(v1, v2, "V3 hit = miss");
        assert_eq!(v1, cpu_v(&msg, &eq_row, r, c), "V3 vs cpu_v");
        let j = 3 * (1 << 14) + 5;
        let fp = mirror::fingerprint(&msg);
        msg[j] += B::from(7u64);
        assert_eq!(mirror::fingerprint(&msg), fp, "V3 index {j} is not a mirror sample");
        let (v3, _) = k5::hook_open_v_host(&msg, &eq_row, &[], r, c).expect("V3 answers");
        assert_eq!(v3, cpu_v(&msg, &eq_row, r, c), "V3 stale entry past chunk 0: new bytes used");
        assert!(v3 != v1, "V3 the change moved v");
        mirror::forget(&msg);
    });
    assert!(ran, "V3 ran");
    // Cast shape (queries 40) from the cutoff: 2 columns, 2 points each.
    let nv = 20;
    let cols: Vec<Vec<B>> = (0..2).map(|_| vals(rng, 1 << nv)).collect();
    for (k, col) in cols.iter().enumerate() {
        let (a, b) = host_states(&pcs, col, nv);
        for _ in 0..2 {
            let x = ext_vals(rng, nv);
            let d0 = count("sub.1to1.k5.open_v_host").device;
            let on = open(&pcs, &a, &x, true);
            assert_eq!(count("sub.1to1.k5.open_v_host").device, d0 + 1, "V4 col {k}: H11b fired");
            assert!(same_open(&on, &open(&pcs, &b, &x, false)), "V4 col {k}: on = off");
            assert_eq!(on.0, crate::sumcheck_ext::eval_base_at_ext(col, &x), "V4 col {k} value");
        }
        mirror::forget(a.msg());
    }
    crate::profile::set_enabled(was);
    no_cutoff(true);
    println!("k5 v4 edges: cutoff 5 shapes, RQ1 4 paths, stale past chunk 0, cast nv 20 pass");
}

fn run_family(name: &str, rng: &mut Gen) {
    match name {
        "hash" => case_hash(rng),
        "tree" => case_tree(rng),
        "ext" => case_ext(rng),
        "transpose" => case_transpose(rng),
        "encode" => case_encode(rng),
        "secret_encode" => case_secret_encode(rng),
        "commit" => case_commit(rng),
        "commit_many" => case_commit_many(rng),
        "commit_pad" => case_commit_pad(rng),
        "open_v" => case_open_v(rng),
        "open_v_host" => case_open_v_host(rng),
        "open_ext_host" => case_open_ext_host(rng),
        "cast_opens" => case_cast_opens(rng),
        "open_unemb" => case_open_unemb(rng),
        "bench_open_v_host" => bench_open_v_host(rng),
        "pad_origin" => case_pad_origin(rng),
        "pad_sites" => case_pad_sites(rng),
        "open_cutoff" => case_open_cutoff(rng),
        "mirror_hits" => case_mirror_hits(rng),
        "draws" => case_draws(rng),
        "v4_edges" => case_v4_edges(rng),
        other => panic!("k5: unknown case family {other}"),
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k5_gk_edges() {
    assert!(!CASES.is_empty(), "k5: no G-K edge cases");
    let mut rng = Gen(0x5EED_0005);
    no_cutoff(true);
    for name in CASES {
        run_family(name, &mut rng);
    }
    no_cutoff(false);
}

/// Forced `DevErr` at each step: the result equals the host result, the census
/// shows `launch_failed`, and no CUDA error is left pending.
#[cfg(feature = "gk_test")]
fn fallback_cases() {
    use crate::gpu1to1::k5::fault;
    fault::no_cutoff(true);
    let mut rng = Gen(0x5EED_0005);
    let pcs = LigeroPcs { queries: 40 };
    let nv = 10;
    let (m_rows, m_cols, n_enc) = shape(nv, pcs.queries);
    let evals = vals(&mut rng, 1 << nv);
    let (lv, col) = pin_parts(&evals, m_rows, m_cols, n_enc);
    for step in 1..=7u32 {
        let before = count("sub.1to1.k5.commit");
        fault::set(step);
        let r = k5::hook_commit(&evals, &[], 0, m_rows, m_cols, n_enc, true, false);
        fault::set(0);
        assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "commit step {step}: a CUDA error was left pending");
        let r = r.expect("the commit hook always answers after the probe");
        assert_eq!((r.levels == lv, r.encoded_col == col), (true, true), "commit fallback step {step}");
        let after = count("sub.1to1.k5.commit");
        assert_eq!(after.launch_failed, before.launch_failed + 1, "commit step {step} census");
    }
    let pc = 3;
    let pad = vals(&mut rng, m_rows * pc);
    let (lp, cp) = pin_parts_pad(&evals, &pad, pc, m_rows, m_cols, n_enc);
    for step in 1..=7u32 {
        fault::set(step);
        let r = k5::hook_commit(&evals, &pad, pc, m_rows, m_cols, n_enc, false, true);
        fault::set(0);
        assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "pad commit step {step}: error left pending");
        let r = r.expect("answers");
        assert!(r.levels == lp && r.encoded_col == cp, "pad commit fallback step {step}");
    }
    let polys: Vec<Vec<B>> = (0..3).map(|_| vals(&mut rng, 1 << nv)).collect();
    let refs: Vec<&[B]> = polys.iter().map(|p| p.as_slice()).collect();
    let pads = vec![Vec::new(); 3];
    for step in 1..=7u32 {
        let before = count("sub.1to1.k5.commit_many");
        fault::set(step);
        let r = k5::hook_commit_many(&refs, &pads, 0, m_rows, m_cols, n_enc, false);
        fault::set(0);
        assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "commit_many step {step}: error left pending");
        let r = r.expect("answers");
        for (i, p) in r.iter().enumerate() {
            let (l, c) = pin_parts(&polys[i], m_rows, m_cols, n_enc);
            assert!(p.levels == l && p.encoded_col == c, "commit_many fallback step {step} poly {i}");
        }
        assert_eq!(count("sub.1to1.k5.commit_many").launch_failed, before.launch_failed + 1, "step {step}");
    }
    let (m_rows, m_cols) = (16, 64);
    let msg = vals(&mut rng, m_rows * m_cols);
    let eq = ext_vals(&mut rng, m_rows);
    for step in [1u32, 8] {
        let before = count("sub.1to1.k5.open_v_host");
        fault::set(step);
        let r = k5::hook_open_v_host(&msg, &eq, &[], m_rows, m_cols);
        fault::set(0);
        assert!(r.is_none(), "open_v_host step {step}: None, the pin cpu_v runs");
        assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "open_v_host step {step}: error left pending");
        assert_eq!(count("sub.1to1.k5.open_v_host").launch_failed, before.launch_failed + 1);
    }
    let u: Vec<u64> = msg.iter().map(|&x| model::canon(x)).collect();
    let h = crate::gpu_ntt::GpuMatrix::register(&u).expect("register");
    let before = count("sub.1to1.k5.open_v");
    fault::set(9);
    let r = k5::hook_open_v(&h, &msg, &eq, m_rows, m_cols);
    fault::set(0);
    assert!(r.is_none(), "open_v: None after a device error (B3)");
    assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "open_v: error left pending");
    assert_eq!(count("sub.1to1.k5.open_v").launch_failed, before.launch_failed + 1);
    assert_eq!(h.restrict(&eq, m_rows, m_cols, true).ok(), Some(model::rowcombine_model(&msg, &eq, m_rows, m_cols)));
    let nv = 12;
    let msg = vals(&mut rng, 1 << nv);
    let pt = ext_vals(&mut rng, nv);
    // H11b fails inside `open_ext`: `open.v` is recorded once.
    let was = crate::profile::enabled();
    crate::profile::set_enabled(true);
    let (a, b) = host_states(&pcs, &msg, nv);
    let rep = |k: &str| crate::profile::report().into_iter().find(|(s, _, _)| *s == k).map(|(_, _, n)| n).unwrap_or(0);
    let (v0, e0) = (rep("open.v"), rep("open.eq"));
    let before = count("sub.1to1.k5.open_v_host");
    fault::set(8);
    let r1 = open(&pcs, &a, &pt, true);
    fault::set(0);
    assert_eq!(crate::gpu1to1::k5_ffi::clear_error(), 0, "RQ1 run: error left pending");
    assert_eq!(rep("open.v"), v0 + 1, "RQ1: one open.v record when H11b returns None");
    assert_eq!(rep("open.eq"), e0 + 1, "RQ1: the host eq ran once");
    assert_eq!(count("sub.1to1.k5.open_v_host").launch_failed, before.launch_failed + 1, "RQ1 census");
    assert!(same_open(&r1, &open(&pcs, &b, &pt, false)), "RQ1: host path bytes");
    crate::profile::set_enabled(was);
    fault::no_cutoff(false);
    println!("k5 fallback: commit 7 steps (pad 0 and 3), commit_many 7 steps, open_v_host 2, open_v 1, RQ1 pass");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k5_gk_fallback() {
    assert!(!CASES.is_empty(), "k5: no G-K fallback cases");
    #[cfg(feature = "gk_test")]
    fallback_cases();
    #[cfg(not(feature = "gk_test"))]
    panic!("k5_gk_fallback needs --features gk_test (the fault entries are test-only)");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k5_census_fires() {
    assert!(!CASES.is_empty(), "k5: no census case");
    let mut rng = Gen(0x5EED_0005);
    let pcs = LigeroPcs { queries: 40 };
    // From H11b's cutoff, so the host-arm open fires its key too.
    let nv = 20;
    assert!(1usize << nv >= k5::OPEN_HOST_MIN, "census nv below the H11b cutoff");
    let evals = vals(&mut rng, 1 << nv);
    let polys: Vec<Vec<B>> = (0..2).map(|_| vals(&mut rng, 1 << nv)).collect();
    let refs: Vec<&[B]> = polys.iter().map(|p| p.as_slice()).collect();
    let keys = k5::KEYS;
    let before: Vec<_> = keys.iter().map(|k| count(k)).collect();
    let x = ext_vals(&mut rng, nv);
    flags::with(Wp::K5, true, || {
        let (st, _) = pcs.commit_gpu(&evals, nv, false);
        let _ = pcs.commit_many_gpu(&refs, nv, false);
        let (ow, _) = hash_pcs::commit_owned_maybe_gpu(&pcs, evals.clone(), nv, false, true);
        let mut t = Transcript::new(b"k5-census");
        let _ = pcs.open_ext(&st, &x, &mut t);
        let mut t = Transcript::new(b"k5-census");
        let _ = pcs.open_ext(&ow, &x, &mut t);
    });
    for (k, b) in keys.iter().zip(&before) {
        let a = count(k);
        println!("k5 census {k}: device +{} launchX +{}", a.device - b.device, a.launch_failed - b.launch_failed);
        assert!(a.device > b.device, "{k}: DEVICE did not grow");
        assert_eq!(a.launch_failed, b.launch_failed, "{k}: a fallback was recorded");
    }
}
