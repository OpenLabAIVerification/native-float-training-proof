//! KAT files for the GPU kernel lane B1 (NTT, encode, leaves, trees) and for
//! the separate-author verifier (1 opening). Written by ignored tests:
//! `C2P_KAT_DIR=<dir> cargo test ... c2p::kat -- --ignored`.

use super::gl;
use crate::fasr_next::field::gl3::Gl3;
use super::merkle;
use super::params::Params;
use super::pcs::*;
use super::tests::{SEED, cells, splitmix};
use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use sha2::{Digest as _, Sha256};
use std::fmt::Write as _;

/// The NTT KAT keeps its v0 header: its bytes did not move.
pub const SPEC_V0: &str = "c2p-kat v0 (RPCS C2' reference v0; spec of record v1.2.5, v1.3 not frozen)";
pub const SPEC_V131: &str = "c2p-kat v1.3.1 (RPCS C2' reference; spec of record v1.3.1, INT/spec_v1.3.1_frozen.md 10.7)";
pub const SPEC_H1: &str =
    "c2p-kat h1 v1 (RPCS C2' reference, hiding-on mode H1; RPCS/hiding_pads_v1.txt on spec v1.3.2 10.7)";
pub const SPEC_H1K3: &str = "c2p-kat h1k3 v1 (RPCS C2' reference, hiding-on mode H1-K3: 3 mask claims; \
     RPCS/hiding_pads_v1.txt on spec v1.3.2 10.7, lemma RZK/h1_zk.txt)";
pub const SPEC_H1K3E: &str = "c2p-kat h1k3e v1 (RPCS C2' reference, hiding-on mode H1-K3E: GF(p^3) mask, 512 pads; \
     spec v1.3.3 10.7 and 10.21 mode 7, INT/spec_v1.3.3_frozen.md; lemma RZK/h1_zk.txt v4 section 12)";
/// Version line of the RPCS lever-B file c2p_kat_open_h1k3e_lb_v1.txt.
pub const SPEC_H1K3E_LB: &str = "c2p-kat h1k3e lb v1 (RPCS C2' reference, hiding-on mode H1-K3E, lever B: 2,048 pads per row in 8 blocks of 256; draft text ZL4L/zl4l_zeta_o_p3.txt r2 and ZF00/d0_definitions.txt v7 D15, D30; frozen base spec v1.4.6 + errata ecd287d9; not a frozen statement)";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha_u64(v: &[u64]) -> String {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_le_bytes());
    }
    hex(&h.finalize())
}

fn sha_bytes(v: &[u8]) -> String {
    hex(&Sha256::digest(v))
}

fn vals(v: &[u64]) -> String {
    v.iter().map(|x| format!("{x:016x}")).collect::<Vec<_>>().join(" ")
}

fn header(out: &mut String, title: &str, version: &str) {
    let lines = [
        format!("# {title}"),
        format!("# version: {version}"),
        "# field: Goldilocks p = 2^64 - 2^32 + 1. A value is a canonical u64 (< p), printed as 16 hex".into(),
        "#   digits (the number, most significant digit first). Bytes of a value: u64 little-endian.".into(),
        "# sha256 of a vector = sha256 over the LE bytes of its values in index order.".into(),
        "# root rule: omega_d = 7^((p - 1) / 2^d) (port rule; omega_4 = 2^156, NOT 2^12).".into(),
        "# domain rule: D_d = sigma_d * <omega_d>, sigma_d = 7^(2^(32 - d)), so D_d^2 = D_(d-1).".into(),
        "# leaf order: leaf q of D_d holds y_q = sigma_d * omega_d^(bitrev_d(q)).".into(),
        "# input rule: x[i] = canon(splitmix64 output i), state starts at S; splitmix64: state +=".into(),
        "#   0x9E3779B97F4A7C15; z = state; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27))".into(),
        "#   * 0x94D049BB133111EB; out = z ^ (z >> 31) (wrapping u64); canon(x) = x - p if x >= p.".into(),
    ];
    for l in lines {
        writeln!(out, "{l}").unwrap();
    }
}

fn input(d: u32, seed: u64) -> Vec<u64> {
    let mut s = seed;
    (0..1u64 << d).map(|_| gl::canon(splitmix(&mut s))).collect()
}

/// NTT outputs, natural order, plain and coset, and the leaf order.
fn ntt_kat(ds: &[u32], full: &[u32]) -> String {
    let mut o = String::new();
    header(&mut o, "C2' KAT: NTT outputs (radix-independent; a radix-16 kernel must match them)", SPEC_V0);
    writeln!(o, "# NTT d S: y[k] = sum_j x[j] omega_d^(j k), natural order, x from seed S.").unwrap();
    writeln!(o, "# COSET d S: y[k] = sum_j x[j] (sigma_d omega_d^k)^j, natural order.").unwrap();
    writeln!(o, "# LEAF d S: COSET in leaf order: out[q] = COSET[bitrev_d(q)].").unwrap();
    writeln!(o, "# Line: KIND d=<d> seed=<S> sha256=<hex> first4=<...> last4=<...>; FULL lines list every value.").unwrap();
    for &d in ds {
        let seed = 0x4E54_5400 + d as u64;
        let x = input(d, seed);
        let mut nat = x.clone();
        gl::ntt(&mut nat);
        let co = gl::coset_ntt(&x, d, gl::shift(d));
        let lf: Vec<u64> = (0..1u64 << d).map(|q| co[gl::bitrev(q, d) as usize]).collect();
        assert_eq!(lf, gl::encode_leaf_order(&x, d));
        writeln!(o, "PARAM d={d} omega_d={:016x} sigma_d={:016x}", gl::root(d), gl::shift(d)).unwrap();
        writeln!(o, "INPUT d={d} seed={seed:#x} sha256={}", sha_u64(&x)).unwrap();
        for (kind, v) in [("NTT", &nat), ("COSET", &co), ("LEAF", &lf)] {
            let n = v.len();
            let k = n.min(4);
            writeln!(
                o,
                "{kind} d={d} seed={seed:#x} sha256={} first4={} last4={}",
                sha_u64(v),
                vals(&v[..k]),
                vals(&v[n - k..])
            )
            .unwrap();
            if full.contains(&d) {
                writeln!(o, "FULL {kind} d={d}: {}", vals(v)).unwrap();
            }
        }
        if full.contains(&d) {
            writeln!(o, "FULL INPUT d={d}: {}", vals(&x)).unwrap();
        }
    }
    o
}

/// Encoded rows, leaf bytes, leaf digests, subtree roots and roots.
fn commit_kat(cases: &[(u32, u32)]) -> String {
    let mut o = String::new();
    header(&mut o, "C2' KAT: commit (encoded rows, salted leaves, leaf digests, trees)", SPEC_V131);
    let more = [
        "# commit: 2^log_n cells, m = 2^log_m rows, ell = log_n - log_m, rate 1/4: d = ell + 2.",
        "#   row j coefficients c_j[i] = cell[j + m i] (hypercube values used as coefficients).",
        "#   codeword[j][q] = R_j(y_q), y_q in D_d, leaf order. 4 coset NTTs: leaf block b (q in",
        "#   [b 2^ell, (b + 1) 2^ell)) = the size-2^ell coset NTT with shift sigma_d omega_d^(bitrev_2(b))",
        "#   in bit-reversed order (checked by the generator).",
        "# salt(q) = BLAKE3 keyed_hash(seed, \"fasr.c2p.salt.v1\" || u32 layer || u32 oracle || u64 q), LE;",
        "#   seed = bytes 0x00..0x1f (test seed only).",
        "# leaf bytes = u32 tree_domain || u64 len || salt[32] || m x u64 (row 0 first), len = 8 m;",
        "#   leaf digest = BLAKE3 derive_key(\"fasr-zkml 2026-11-06 spec-v1 merkle leaf\", leaf bytes).",
        "# node = derive_key(\"fasr-zkml 2026-11-06 spec-v1 merkle node\", left || right); tree depth = d.",
        "# tree_domain = 0xC2000000 | oracle (v1.3.1 10.7 ids). This unit KAT keeps the v0 data with",
        "#   oracle 0 (10.7: unit KATs may use other ids); a proof takes only oracle 1, 2, 3.",
        "# ROWMAJOR = sha256 of codeword[j][q] in (j, q) order; COLMAJOR = in (q, j) order (leaf bodies).",
        "# DIGESTS = sha256 over the 32-byte leaf digests in leaf order; L9 = same over the level-9 nodes",
        "#   (roots of 512-leaf subtrees, present when d >= 9).",
    ];
    for l in more {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED;
    for &(log_n, log_m) in cases {
        let ell = log_n - log_m;
        let d = ell + 2;
        let seed = 0xCE11_0000 + ((log_n as u64) << 8) + log_m as u64;
        let cl = cells(log_n, seed);
        let cfg = CommitCfg { layer: 0, oracle: 0, salted: true, zk: false, zk_e: false };
        let com = commit(&cl, Shape { log_n, log_m }, cfg, &SEED, &p).unwrap();
        let m = 1usize << log_m;
        // 4 coset NTTs of size 2^ell give the same leaves.
        for b in 0..4u64 {
            let s = gl::mul(gl::shift(d), gl::pow(gl::root(d), gl::bitrev(b, 2)));
            for j in [0usize, m - 1] {
                let row: Vec<u64> = cl.iter().skip(j).step_by(m).copied().collect();
                let co = gl::coset_ntt(&row, ell, s);
                for r in 0..1u64 << ell {
                    let q = (b << ell) + r;
                    assert_eq!(com.codeword()[j][q as usize], co[gl::bitrev(r, ell) as usize]);
                }
            }
        }
        let rowmajor: Vec<u64> = com.codeword().iter().flatten().copied().collect();
        let colmajor: Vec<u64> = (0..1u64 << d).flat_map(|q| com.leaf_body(q)).collect();
        let t = com.tree();
        let digests: Vec<u8> = t.levels[0].iter().flatten().copied().collect();
        writeln!(
            o,
            "CASE log_n={log_n} log_m={log_m} ell={ell} d={d} cells_seed={seed:#x} layer=0 oracle=0 salted=1 \
             tree_domain={:#010x}",
            base_tree_domain(0)
        )
        .unwrap();
        writeln!(o, "CELLS sha256={} first4={}", sha_u64(&cl), vals(&cl[..4])).unwrap();
        writeln!(o, "ROWMAJOR sha256={}", sha_u64(&rowmajor)).unwrap();
        writeln!(o, "COLMAJOR sha256={}", sha_u64(&colmajor)).unwrap();
        writeln!(o, "ROW0 first4={}", vals(&com.codeword()[0][..4])).unwrap();
        let last = (1u64 << d) - 1;
        for q in [0u64, 1, last] {
            writeln!(o, "SALT q={q} {}", hex(&com.salt(q).unwrap())).unwrap();
            writeln!(o, "LEAFBYTES q={q} len={} {}", com.leaf_bytes(q).len(), hex(&com.leaf_bytes(q))).unwrap();
            writeln!(o, "LEAFDIGEST q={q} {}", hex(&t.levels[0][q as usize])).unwrap();
        }
        writeln!(o, "DIGESTS sha256={}", sha_bytes(&digests)).unwrap();
        if d >= 9 {
            let l9: Vec<u8> = t.levels[9].iter().flatten().copied().collect();
            writeln!(o, "L9 count={} sha256={}", t.levels[9].len(), sha_bytes(&l9)).unwrap();
        }
        writeln!(o, "ROOT {}", hex(&com.root())).unwrap();
        if log_n == 10 && log_m == 4 {
            writeln!(o, "FULL ROW0 d={d}: {}", vals(&com.codeword()[0])).unwrap();
        }
    }
    o
}

/// H1-K3E commits at the production shapes that fit the CPU reference: cast
/// `Y` (21, 3) and exp `Y` (27, 3) with their 512 m pad slots, and the
/// GF(p^3) mask (26, 1) of `ell_max = 25` (2^27 leaves). For B1.
fn commit_big_e_kat() -> String {
    let mut o = String::new();
    let title = "C2' KAT: H1-K3E commits at production shapes (512 m pads, GF(p^3) mask (26, 1)), for B1";
    header(&mut o, title, SPEC_H1K3E);
    let more = [
        "# Rules as c2p_kat_open_h1k3e_v1.txt (pads, E mask cells, mask leaf) and c2p_kat_commit_big_v1.3.1.txt",
        "#   (leaf, node, LEVEL, LEAF lines). Seed bytes 0..31, layer 0, T1 mode 7.",
        "# Data cells: splitmix64 from cells_seed, the 512 m pad slot set to 0, then pads drawn into it.",
        "# CELLS = the committed cells (pads included; the mask: 3 coordinates per E cell, index 3 c + t).",
        "# ROWMAJOR = codeword rows in order (the mask: 6 F-rows, coordinate t of E row j is row 3 j + t).",
    ];
    for l in more {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED;
    let mut coms = Vec::new();
    for (log_n, log_m, oracle) in [(21u32, 3u32, ORACLE_CAST_Y), (27, 3, ORACLE_EXP_Y)] {
        let seed = 0xCE11_E000 + ((log_n as u64) << 8) + log_m as u64;
        let shape = Shape { log_n, log_m };
        let cfg = CommitCfg { layer: 0, oracle, salted: true, zk: true, zk_e: true };
        let mut cl = cells(log_n, seed);
        let ps = pad_slot_start(shape, cfg) as usize;
        cl[ps..].iter_mut().for_each(|v| *v = 0);
        coms.push((format!("cells_seed={seed:#x} pad_start={ps}"), commit(&cl, shape, cfg, &SEED, &p).unwrap()));
    }
    coms.push(("zk_mask_e".to_string(), commit_zk_mask_e(25, 0, &SEED, &p).unwrap()));
    for (what, com) in &coms {
        let (shape, cfg) = (com.shape, com.cfg);
        let d = shape.ell() + p.rate0();
        let n_leaf = 1u64 << d;
        let cl = com.cells();
        writeln!(
            o,
            "CASE log_n={} log_m={} ell={} d={d} layer=0 oracle={} mode={} {what} tree_domain={:#010x}",
            shape.log_n,
            shape.log_m,
            shape.ell(),
            cfg.oracle,
            cfg.mode(),
            base_tree_domain(cfg.oracle)
        )
        .unwrap();
        writeln!(o, "CELLS count={} sha256={} first4={} last4={}", cl.len(), sha_u64(cl), vals(&cl[..4]), vals(&cl[cl.len() - 4..]))
            .unwrap();
        if cfg.oracle != ORACLE_ZK_MASK {
            let ps = pad_slot_start(shape, cfg) as usize;
            writeln!(o, "PADS count={} sha256={} first4={}", cl.len() - ps, sha_u64(&cl[ps..]), vals(&cl[ps..ps + 4])).unwrap();
        }
        let rowmajor: Vec<u64> = com.codeword().iter().flatten().copied().collect();
        writeln!(o, "ROWMAJOR rows={} sha256={}", com.codeword().len(), sha_u64(&rowmajor)).unwrap();
        let mut rng = 0x5A3D_E000u64 + shape.log_n as u64;
        let mut qs = vec![0u64, 1, 511, 512, n_leaf / 2, n_leaf - 1];
        qs.extend((0..4).map(|_| splitmix(&mut rng) % n_leaf));
        qs.sort_unstable();
        qs.dedup();
        let t = com.tree();
        for &q in &qs {
            writeln!(
                o,
                "LEAF q={q} salt={} digest={} bytes={}",
                hex(&com.salt(q).unwrap()),
                hex(&t.levels[0][q as usize]),
                hex(&com.leaf_bytes(q))
            )
            .unwrap();
        }
        for l in 9..=d as usize {
            let lv = &t.levels[l];
            let bytes: Vec<u8> = lv.iter().flatten().copied().collect();
            writeln!(o, "LEVEL {l} count={} sha256={} first={} last={}", lv.len(), sha_bytes(&bytes), hex(&lv[0]), hex(&lv[lv.len() - 1]))
                .unwrap();
        }
        writeln!(o, "ROOT {}", hex(&com.root())).unwrap();
    }
    o
}

/// Production-size commits for the GPU paths that small cases miss: the
/// fused 512-leaf subtrees, an upper tree over many blocks, large twiddle
/// and shift indices. Roots, every level from 9 up, and sampled leaves.
fn commit_big_kat(cases: &[(u32, u32, u32, u32)]) -> String {
    let mut o = String::new();
    header(&mut o, "C2' KAT: production-size commits (m = 64, salted), for the GPU commit lane B1", SPEC_V131);
    let more = [
        "# Rules as c2p_kat_commit_v1.3.1.txt (commit, salt, leaf bytes, leaf digest, node, tree_domain).",
        "# CASE gives layer and oracle (salt label and tree_domain = 0xC2000000 | oracle).",
        "# LEVEL l = the 2^(d - l) nodes l levels above the leaves (l = 9: roots of 512-leaf subtrees;",
        "#   l = d: the root): count, sha256 over the 32-byte nodes in order, first and last node.",
        "# ROW0 = row 0 of the codeword in leaf order. LEAF q = a sampled leaf (salt, leaf bytes, digest);",
        "#   the samples cover the 4 coset blocks of 2^ell leaves, both ends of each block and 4 splitmix q.",
    ];
    for l in more {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED;
    for &(log_n, log_m, layer, oracle) in cases {
        let ell = log_n - log_m;
        let d = ell + 2;
        let seed = 0xCE11_0000 + ((log_n as u64) << 8) + log_m as u64;
        let cl = cells(log_n, seed);
        let cfg = CommitCfg { layer, oracle, salted: true, zk: false, zk_e: false };
        let com = commit(&cl, Shape { log_n, log_m }, cfg, &SEED, &p).unwrap();
        let m = 1usize << log_m;
        let row0: Vec<u64> = cl.iter().step_by(m).copied().collect();
        for b in 0..4u64 {
            let s = gl::mul(gl::shift(d), gl::pow(gl::root(d), gl::bitrev(b, 2)));
            let co = gl::coset_ntt(&row0, ell, s);
            for r in [0u64, 1, (1 << ell) - 1] {
                let q = (b << ell) + r;
                assert_eq!(com.codeword()[0][q as usize], co[gl::bitrev(r, ell) as usize]);
            }
        }
        let n_leaf = 1u64 << d;
        let block = 1u64 << ell;
        let mut qs = vec![0u64, 1, 255, 256, 511, 512, 513, n_leaf / 2 - 1, n_leaf / 2, n_leaf - 1];
        for b in 0..4u64 {
            qs.extend([b * block, b * block + block - 1]);
        }
        let mut rng = 0x5A3D_0000u64 + log_n as u64;
        qs.extend((0..4).map(|_| splitmix(&mut rng) % n_leaf));
        let qs = {
            let mut v = qs;
            v.sort_unstable();
            v.dedup();
            v
        };
        let t = com.tree();
        let rowmajor = {
            let mut h = Sha256::new();
            for row in com.codeword() {
                for x in row {
                    h.update(x.to_le_bytes());
                }
            }
            hex(&h.finalize())
        };
        let colmajor = {
            let mut h = Sha256::new();
            for q in 0..n_leaf {
                for x in com.leaf_body(q) {
                    h.update(x.to_le_bytes());
                }
            }
            hex(&h.finalize())
        };
        writeln!(
            o,
            "CASE log_n={log_n} log_m={log_m} ell={ell} d={d} cells_seed={seed:#x} layer={layer} oracle={oracle} \
             salted=1 tree_domain={:#010x}",
            base_tree_domain(oracle)
        )
        .unwrap();
        writeln!(o, "CELLS sha256={} first4={} last4={}", sha_u64(&cl), vals(&cl[..4]), vals(&cl[cl.len() - 4..])).unwrap();
        writeln!(o, "ROWMAJOR sha256={rowmajor}").unwrap();
        writeln!(o, "COLMAJOR sha256={colmajor}").unwrap();
        let r0 = &com.codeword()[0];
        writeln!(o, "ROW0 sha256={} first4={} last4={}", sha_u64(r0), vals(&r0[..4]), vals(&r0[r0.len() - 4..])).unwrap();
        for &q in &qs {
            writeln!(
                o,
                "LEAF q={q} salt={} digest={} bytes={}",
                hex(&com.salt(q).unwrap()),
                hex(&t.levels[0][q as usize]),
                hex(&com.leaf_bytes(q))
            )
            .unwrap();
        }
        let digests: Vec<u8> = t.levels[0].iter().flatten().copied().collect();
        writeln!(o, "LEVEL 0 count={} sha256={}", t.levels[0].len(), sha_bytes(&digests)).unwrap();
        for l in 9..=d as usize {
            let lv = &t.levels[l];
            let bytes: Vec<u8> = lv.iter().flatten().copied().collect();
            writeln!(
                o,
                "LEVEL {l} count={} sha256={} first={} last={}",
                lv.len(),
                sha_bytes(&bytes),
                hex(&lv[0]),
                hex(&lv[lv.len() - 1])
            )
            .unwrap();
        }
        writeln!(o, "ROOT {}", hex(&com.root())).unwrap();
    }
    o
}

/// 1 batched opening of 3 commitments, for the separate-author verifier.
/// With `queries`, QUERY0, U and QUERY lines follow (B1 Y-B1-8); every
/// other data line is the v1.3.1 file's.
fn open_kat(ood: u32, queries: bool) -> String {
    let mut o = String::new();
    let title = if queries {
        "C2' KAT: 1 batched opening (3 commitments), for the verifier author, with query indices"
    } else {
        "C2' KAT: 1 batched opening (3 commitments), for the verifier author"
    };
    header(&mut o, title, SPEC_V131);
    let lines = [
        "# Protocol and wire layout: spec v1.3.1 10.7 (T1-T11, wire) and RPCS/verifier_spec_v0.md (V0-V9).",
        "# Challenge field GF(p^3) = GF(p)[X]/(X^3 - 7), field_id 0x474C0307. Decoding regime Unique (not on the wire).",
        "# Transcript: Blake3Chain::new_versioned(spec_minor 3, label \"c2p-kat\", hiding 1, field_id 0x474C0307,",
        "#   param_digest 0^32), the spec 2.2 init of a v1.3 statement.",
        "# Oracle ids 1, 2, 3 (main, cast Y, exp Y) in commitment order; layer 3; salted.",
    ];
    for l in lines {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED.with_final_log(3).with_ood(ood);
    writeln!(o, "PARAMS rate0=2 rate_tail=3 fold=4 final_log=3 sec_bits=128 ood={ood} t0={} t_tail={}", p.t0(), p.t_tail())
        .unwrap();
    let shapes = [(15u32, 6u32, vec![(0u64, 15u32), (4096, 9), (32764, 2)]), (12, 3, vec![(0, 12), (512, 5)]), (10, 6, vec![(0, 10), (768, 8)])];
    let mut rng = 0x0BE1_0001u64;
    let mut coms = Vec::new();
    let mut claims: Vec<Vec<Claim<Gl3>>> = Vec::new();
    for (x, (log_n, log_m, slots)) in shapes.iter().enumerate() {
        let seed = 0x0BE2_0000 + x as u64;
        let cl = cells(*log_n, seed);
        let oracle = x as u32 + 1;
        let cfg = CommitCfg { layer: 3, oracle, salted: true, zk: false, zk_e: false };
        let com = commit(&cl, Shape { log_n: *log_n, log_m: *log_m }, cfg, &SEED, &p).unwrap();
        let mut cs = Vec::new();
        for &(offset, log_size) in slots {
            let point: Vec<Gl3> = (0..log_size)
                .map(|_| {
                    let c: Vec<B> = (0..3).map(|_| B::from(gl::canon(splitmix(&mut rng)))).collect();
                    Gl3::from_coords(&c).unwrap()
                })
                .collect();
            let eq = crate::goldilocks::eq_weights_serial(&point);
            let value: Gl3 = eq
                .iter()
                .enumerate()
                .map(|(i, e)| *e * Gl3::from_base(B::from(cl[offset as usize + i])))
                .sum();
            cs.push(Claim { slot: Subcube { offset, log_size }, point, value });
        }
        writeln!(
            o,
            "COMMIT x={x} log_n={log_n} log_m={log_m} layer=3 oracle={oracle} salted=1 cells_seed={seed:#x} root={}",
            hex(&com.root())
        )
        .unwrap();
        for c in &cs {
            let mut pb = vec![0u8; 24 * c.point.len()];
            for (i, e) in c.point.iter().enumerate() {
                e.write_le(&mut pb[24 * i..24 * i + 24]);
            }
            let mut vb = [0u8; 24];
            c.value.write_le(&mut vb);
            writeln!(o, "CLAIM x={x} offset={} log_size={} point={} value={}", c.slot.offset, c.slot.log_size, hex(&pb), hex(&vb))
                .unwrap();
        }
        coms.push(com);
        claims.push(cs);
    }
    let mut tr = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
    let refs: Vec<&Committed> = coms.iter().collect();
    let pf = open(&refs, &claims, &p, &mut tr).unwrap();
    assert!(pf.ood_ans.iter().all(|a| a.len() == ood as usize));
    let bytes = pf.to_bytes();
    let mut tv = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
    let pubs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    let mut log = QueryLog::default();
    verify_logged(&pubs, &claims, &p, &pf, &mut tv, &mut log).unwrap();
    assert_eq!(tr.digest(), tv.digest());
    writeln!(o, "PROOF len={} sha256={} pruned_len={}", bytes.len(), sha_bytes(&bytes), pf.pruned_bytes()).unwrap();
    writeln!(o, "TRANSCRIPT final_digest={}", hex(&tr.digest())).unwrap();
    if queries {
        query_lines(&mut o, &pubs, &pf, &log);
    }
    writeln!(o, "PROOF_HEX {}", hex(&bytes)).unwrap();
    o
}

fn ids(v: &[u64]) -> String {
    v.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(",")
}

/// QUERY0 (round-0 indices in draw order), U per commitment (its distinct
/// leaves `q >> s_X`, ascending = the wire order), QUERY per tail oracle.
fn query_lines(o: &mut String, pubs: &[CommitmentRef], pf: &Opening<Gl3>, log: &QueryLog) {
    let ell_max = pubs.iter().map(|r| r.shape.ell()).max().unwrap();
    writeln!(o, "# QUERY0: the t0 round-0 indices on D_(ell_max + rate0), draw order (T8), duplicates kept.").unwrap();
    writeln!(o, "# U x: the distinct leaves q >> s_X of commitment x, ascending (wire order of its base openings).").unwrap();
    writeln!(o, "# QUERY i: the t_tail indices on tail oracle g_i, draw order (T10), duplicates kept.").unwrap();
    writeln!(o, "QUERY0 t0={} domain_log={} idx={}", log.q0.len(), ell_max + 2, ids(&log.q0)).unwrap();
    for (x, r) in pubs.iter().enumerate() {
        let s = ell_max - r.shape.ell();
        let mut u: Vec<u64> = log.q0.iter().map(|q| q >> s).collect();
        u.sort_unstable();
        u.dedup();
        assert_eq!(u, pf.base_open[x].iter().map(|l| l.index).collect::<Vec<_>>());
        writeln!(o, "U x={x} oracle={} stretch={s} count={} idx={}", r.cfg.oracle, u.len(), ids(&u)).unwrap();
    }
    for (i, qs) in log.tail.iter().enumerate() {
        let n = pf.tail_open[i].len();
        writeln!(o, "QUERY tail={} t={} distinct={n} idx={}", i + 1, qs.len(), ids(qs)).unwrap();
    }
}

/// 1 H1 opening: 3 padded data commitments and the ZK mask (oracle 4), with
/// the current mask claim count [`zk_k`] (2: the old H1 file, byte-equal).
fn open_kat_h1() -> String {
    let mut o = String::new();
    let k3 = zk_k() == ZK_MASK_CLAIMS;
    let (title, spec, claims, points) = if k3 {
        let t = "C2' KAT: 1 hiding-on (H1-K3) opening, 3 data commitments + ZK mask, for the verifier author";
        (t, SPEC_H1K3, "the 3 mask claims", "X, X^2 resp. X + X^2")
    } else {
        let t = "C2' KAT: 1 hiding-on (H1) opening, 3 data commitments + ZK mask, for the verifier author";
        (t, SPEC_H1, "the 2 mask claims", "X resp. X^2")
    };
    header(&mut o, title, spec);
    let l2 = format!("#   T1 mode byte 3 (salted | H1); K = 4, oracle 4 = ZK mask (shape (ell_max + 2, 2)); {claims}");
    let l3 = format!("#   (slot (0, log_n), every point coordinate {points}) take their values from wire item 0 (ZKVAL).");
    let lines = [
        "# Protocol: spec v1.3.2 10.7 T1-T11 and wire, with the H1 changes of RPCS/hiding_pads_v1.txt:",
        l2.as_str(),
        l3.as_str(),
        "# Pads: data-row cells i >= 2^log_n - 256 m and every mask cell = pad_cell(seed, layer, oracle, i):",
        "#   keyed_hash(seed, \"fasr.c2p.pad.v1\\0\" || u32 layer || u32 oracle || u64 i), LE u256 mod p.",
        "# Seed: bytes 0..31 (a KAT only: a proof takes 32 fresh OS bytes). Transcript init as c2p_kat_open_v1.3.1.txt.",
        "# Cells of the data commitments: splitmix64 from cells_seed, then the pad slot set to 0 before commit.",
    ];
    for l in lines {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED.with_final_log(3);
    writeln!(o, "PARAMS rate0=2 rate_tail=3 fold=4 final_log=3 sec_bits=128 ood=0 t0={} t_tail={}", p.t0(), p.t_tail())
        .unwrap();
    let shapes = super::tests_h1::zk_shapes();
    let mut rng = 0x0BE1_0101u64;
    let (mut coms, mut claims): (Vec<Committed>, Vec<Vec<Claim<Gl3>>>) = (Vec::new(), Vec::new());
    for (x, (log_n, log_m, slots)) in shapes.iter().enumerate() {
        let seed = 0x0BE2_0100 + x as u64;
        let shape = Shape { log_n: *log_n, log_m: *log_m };
        let mut cl = cells(*log_n, seed);
        cl.iter_mut().skip(pad_start(shape) as usize).for_each(|v| *v = 0);
        let oracle = x as u32 + 1;
        let cfg = CommitCfg { layer: 3, oracle, salted: true, zk: true, zk_e: false };
        let com = commit(&cl, shape, cfg, &SEED, &p).unwrap();
        let mut cs = Vec::new();
        for &(offset, log_size) in slots {
            let point: Vec<Gl3> = (0..log_size)
                .map(|_| {
                    let c: Vec<B> = (0..3).map(|_| B::from(gl::canon(splitmix(&mut rng)))).collect();
                    Gl3::from_coords(&c).unwrap()
                })
                .collect();
            let eq = crate::goldilocks::eq_weights_serial(&point);
            let value: Gl3 = eq.iter().enumerate().map(|(i, e)| *e * Gl3::from_base(B::from(cl[offset as usize + i]))).sum();
            cs.push(Claim { slot: Subcube { offset, log_size }, point, value });
        }
        let ps = pad_start(shape);
        let pc = com.cells();
        writeln!(
            o,
            "COMMIT x={x} log_n={log_n} log_m={log_m} layer=3 oracle={oracle} mode=3 cells_seed={seed:#x} pad_start={ps} root={}",
            hex(&com.root())
        )
        .unwrap();
        writeln!(
            o,
            "PADS x={x} count={} sha256={} first4={} last4={}",
            pc.len() as u64 - ps,
            sha_u64(&pc[ps as usize..]),
            vals(&pc[ps as usize..ps as usize + 4]),
            vals(&pc[pc.len() - 4..])
        )
        .unwrap();
        for c in &cs {
            let mut pb = vec![0u8; 24 * c.point.len()];
            for (i, e) in c.point.iter().enumerate() {
                e.write_le(&mut pb[24 * i..24 * i + 24]);
            }
            let mut vb = [0u8; 24];
            c.value.write_le(&mut vb);
            writeln!(o, "CLAIM x={x} offset={} log_size={} point={} value={}", c.slot.offset, c.slot.log_size, hex(&pb), hex(&vb))
                .unwrap();
        }
        coms.push(com);
        claims.push(cs);
    }
    let ell_max = coms.iter().map(|c| c.shape.ell()).max().unwrap();
    let mask = commit_zk_mask(ell_max, 3, &SEED, &p).unwrap();
    let mc = mask.cells();
    writeln!(
        o,
        "COMMIT x=3 log_n={} log_m={} layer=3 oracle={ORACLE_ZK_MASK} mode=3 zk_mask cells sha256={} first4={} last4={} root={}",
        mask.shape.log_n,
        mask.shape.log_m,
        sha_u64(mc),
        vals(&mc[..4]),
        vals(&mc[mc.len() - 4..]),
        hex(&mask.root())
    )
    .unwrap();
    coms.push(mask);
    claims.push(vec![]);
    for k in 0..zk_k() {
        let mut b = [0u8; 24];
        zk_point::<Gl3>(k, 1)[0].write_le(&mut b);
        writeln!(o, "ZKPOINT k={k} coordinate={} (every coordinate of the point)", hex(&b)).unwrap();
    }
    let mut tr = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
    let refs: Vec<&Committed> = coms.iter().collect();
    let pf = open(&refs, &claims, &p, &mut tr).unwrap();
    for (k, v) in pf.zk_vals.iter().enumerate() {
        let mut b = [0u8; 24];
        v.write_le(&mut b);
        writeln!(o, "ZKVAL k={k} value={}", hex(&b)).unwrap();
    }
    let bytes = pf.to_bytes();
    let mut tv = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
    let pubs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    let mut log = QueryLog::default();
    verify_logged(&pubs, &claims, &p, &pf, &mut tv, &mut log).unwrap();
    assert_eq!(tr.digest(), tv.digest());
    writeln!(o, "PROOF len={} sha256={} pruned_len={}", bytes.len(), sha_bytes(&bytes), pf.pruned_bytes()).unwrap();
    writeln!(o, "TRANSCRIPT final_digest={}", hex(&tr.digest())).unwrap();
    query_lines(&mut o, &pubs, &pf, &log);
    writeln!(o, "PROOF_HEX {}", hex(&bytes)).unwrap();
    o
}

/// 1 H1-K3E opening: 3 data commitments with 512 m pad slots and the
/// GF(p^3) ZK mask, for the verifier author (RPCS-V) and the GPU lane (B1).
fn open_kat_h1k3e() -> String {
    let mut o = String::new();
    let title = "C2' KAT: 1 hiding-on (H1-K3E) opening, lever B pads (2,048 per row), 3 data commitments + GF(p^3) ZK mask, for RPCS-V and B1";
    header(&mut o, title, SPEC_H1K3E_LB);
    let lines = [
        "# Protocol: spec v1.3.3 10.7 T1-T11 and wire, 10.21 common part and mode 7 (lemma RZK/h1_zk.txt v4 12).",
        "# Mode 7 is the final edition; the hiding mode in force stays 3 until mode 7 gates (10.21 rule 2).",
        "# T1 mode byte 7 (MODE_H1K3E: salted | hiding | E mask) for all K = 4 commitments; oracle 4 = ZK mask.",
        "# Pads (lever B): in data commitment x (m rows) cells i >= pad_start = 2^log_n - 2048 m (the top aligned",
        "#   2048 m sub-cube: coefficients 2^ell - 2048 .. 2^ell - 1 of every row, 8 aligned 256-blocks, bits 8..10",
        "#   pick the block; the block label is not part of the byte rule) are pad_cell(seed, layer, oracle, i).",
        "#   Rows need 2^ell >= 4,096 (2^ell <= 2,048 is refused).",
        "# pad_cell(seed, layer, oracle, i) = keyed_hash(seed, \"fasr.c2p.pad.v1\\0\" || u32 layer || u32 oracle",
        "#   || u64 i) read as a LE u256, mod p.",
        "# ZK mask: 2 rows of 2^ell_max GF(p^3) cells; shape (log_n, log_m) = (ell_max + 1, 1) counted in E",
        "#   cells; E cell c = j + 2 i is coefficient i of row j; coordinate t of cell c (a_0 + a_1 X + a_2 X^2,",
        "#   t = 0, 1, 2) = pad_cell(seed, layer, 4, 3 c + t). E = GF(p)[X]/(X^3 - 7).",
        "# Mask commit: row j is RS-encoded coordinate by coordinate (3 F-codewords, as any E row over an F",
        "#   domain); leaf q body = mu_0(y_q), mu_1(y_q) as 2 x 24 B, a_0 first (6 u64 LE, 48 B); leaf bytes",
        "#   = u32 0xC2000004 || u64 48 || salt[32] || body: 92 B, 2 BLAKE3 blocks; a limb >= p is refused.",
        "# Mask claims: 3, at P_k = (c_k, ..., c_k) on all ell_max + 1 coordinates (bit 0 = the row bit),",
        "#   c = X, X^2, X + X^2 (ZKPOINT), slot (0, ell_max + 1); values v_k = wire item 0 (ZKVAL k = 0..2);",
        "#   T2 order X^2, X, X + X^2 (point bytes), so the mask claims take the last 3 gamma powers.",
        "# Row values (T5): 64 + 8 + 8 data rows, then the 2 E rows of the mask: 82 values.",
        "# Seed: bytes 0..31 (a KAT only: a proof takes 32 fresh OS bytes). Transcript init as c2p_kat_open_v1.3.1.txt.",
        "# Cells of the data commitments: splitmix64 from cells_seed, then the 2048 m pad slot set to 0 before commit.",
        "# Scope rules (10.21 rules 5, 6): the n >= 19 floor and the K = 1 fallback refusal hold at the settled",
        "#   Params, so in every production opening; this KAT runs at test Params (final_log 3), ell_max 13.",
    ];
    for l in lines {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED.with_final_log(3);
    writeln!(o, "PARAMS rate0=2 rate_tail=3 fold=4 final_log=3 sec_bits=128 ood=0 t0={} t_tail={}", p.t0(), p.t_tail())
        .unwrap();
    let shapes = super::tests_h1k3e::zk_e_shapes();
    let mut rng = 0x0BE1_0701u64;
    let (mut coms, mut claims): (Vec<Committed>, Vec<Vec<Claim<Gl3>>>) = (Vec::new(), Vec::new());
    for (x, (log_n, log_m, slots)) in shapes.iter().enumerate() {
        let seed = 0x0BE2_0700 + x as u64;
        let shape = Shape { log_n: *log_n, log_m: *log_m };
        let oracle = x as u32 + 1;
        let cfg = CommitCfg { layer: 3, oracle, salted: true, zk: true, zk_e: true };
        let ps = pad_slot_start(shape, cfg);
        let mut cl = cells(*log_n, seed);
        cl.iter_mut().skip(ps as usize).for_each(|v| *v = 0);
        let com = commit(&cl, shape, cfg, &SEED, &p).unwrap();
        let mut cs = Vec::new();
        for &(offset, log_size) in slots {
            let point: Vec<Gl3> = (0..log_size)
                .map(|_| {
                    let c: Vec<B> = (0..3).map(|_| B::from(gl::canon(splitmix(&mut rng)))).collect();
                    Gl3::from_coords(&c).unwrap()
                })
                .collect();
            let eq = crate::goldilocks::eq_weights_serial(&point);
            let value: Gl3 = eq.iter().enumerate().map(|(i, e)| *e * Gl3::from_base(B::from(cl[offset as usize + i]))).sum();
            cs.push(Claim { slot: Subcube { offset, log_size }, point, value });
        }
        let pc = com.cells();
        writeln!(
            o,
            "COMMIT x={x} log_n={log_n} log_m={log_m} layer=3 oracle={oracle} mode={} cells_seed={seed:#x} pad_start={ps} root={}",
            cfg.mode(),
            hex(&com.root())
        )
        .unwrap();
        writeln!(
            o,
            "PADS x={x} count={} sha256={} first4={} last4={}",
            pc.len() as u64 - ps,
            sha_u64(&pc[ps as usize..]),
            vals(&pc[ps as usize..ps as usize + 4]),
            vals(&pc[pc.len() - 4..])
        )
        .unwrap();
        let p512 = (1u64 << log_n) - 512 * (1u64 << log_m);
        writeln!(
            o,
            "PADBOUNDARY x={x} pad_start={ps} last_data_cell={} pad_start_512_form={p512} cell_in_2048_slot_below_512_start={}",
            ps - 1,
            p512 - 1
        )
        .unwrap();
        for c in &cs {
            let mut pb = vec![0u8; 24 * c.point.len()];
            for (i, e) in c.point.iter().enumerate() {
                e.write_le(&mut pb[24 * i..24 * i + 24]);
            }
            let mut vb = [0u8; 24];
            c.value.write_le(&mut vb);
            writeln!(o, "CLAIM x={x} offset={} log_size={} point={} value={}", c.slot.offset, c.slot.log_size, hex(&pb), hex(&vb))
                .unwrap();
        }
        coms.push(com);
        claims.push(cs);
    }
    let ell_max = coms.iter().map(|c| c.shape.ell()).max().unwrap();
    let mask = commit_zk_mask_e(ell_max, 3, &SEED, &p).unwrap();
    let mc = mask.cells();
    writeln!(
        o,
        "COMMIT x=3 log_n={} log_m={} layer=3 oracle={ORACLE_ZK_MASK} mode={} zk_mask_e coords={} sha256={} first4={} last4={} root={}",
        mask.shape.log_n,
        mask.shape.log_m,
        mask.cfg.mode(),
        mc.len(),
        sha_u64(mc),
        vals(&mc[..4]),
        vals(&mc[mc.len() - 4..]),
        hex(&mask.root())
    )
    .unwrap();
    writeln!(o, "# MASKCELL c: E cell c (row c mod 2, coefficient c >> 1), coordinates a_0 a_1 a_2 = labels 3c, 3c+1, 3c+2.")
        .unwrap();
    let ncell = 1u64 << mask.shape.log_n;
    for c in [0u64, 1, 2, ncell - 1] {
        let k = 3 * c as usize;
        writeln!(o, "MASKCELL c={c} row={} coeff={} coords={}", c & 1, c >> 1, vals(&mc[k..k + 3])).unwrap();
    }
    let d = mask.shape.ell() + p.rate0();
    for q in [0u64, 1, (1u64 << d) - 1] {
        writeln!(
            o,
            "MASKLEAF q={q} body={} bytes={} digest={}",
            vals(&mask.leaf_body(q)),
            hex(&mask.leaf_bytes(q)),
            hex(&mask.tree().levels[0][q as usize])
        )
        .unwrap();
    }
    coms.push(mask);
    claims.push(vec![]);
    for k in 0..zk_k() {
        let mut b = [0u8; 24];
        zk_point::<Gl3>(k, 1)[0].write_le(&mut b);
        writeln!(o, "ZKPOINT k={k} coordinate={} (every coordinate of the point)", hex(&b)).unwrap();
    }
    let mut tr = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
    let refs: Vec<&Committed> = coms.iter().collect();
    let pf = open(&refs, &claims, &p, &mut tr).unwrap();
    for (k, v) in pf.zk_vals.iter().enumerate() {
        let mut b = [0u8; 24];
        v.write_le(&mut b);
        writeln!(o, "ZKVAL k={k} value={}", hex(&b)).unwrap();
    }
    let bytes = pf.to_bytes();
    let mut tv = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
    let pubs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    let mut log = QueryLog::default();
    verify_logged(&pubs, &claims, &p, &pf, &mut tv, &mut log).unwrap();
    assert_eq!(tr.digest(), tv.digest());
    writeln!(o, "PROOF len={} sha256={} pruned_len={}", bytes.len(), sha_bytes(&bytes), pf.pruned_bytes()).unwrap();
    writeln!(o, "TRANSCRIPT final_digest={}", hex(&tr.digest())).unwrap();
    query_lines(&mut o, &pubs, &pf, &log);
    writeln!(o, "PROOF_HEX {}", hex(&bytes)).unwrap();
    o
}

/// The pad-cell KAT (seed bytes 0..31), for GPU twins of `pad_cell`.
fn pad_kat_lines() -> String {
    let mut o = String::new();
    for (layer, oracle, cell) in [(0u32, 1u32, 0u64), (0, 1, 1), (15, 4, (1 << 27) - 1), (3, 2, (1 << 21) - 2048)] {
        writeln!(
            o,
            "PADCELL layer={layer} oracle={oracle} cell={cell} label={} value={:016x}",
            hex(&merkle::pad_label(layer, oracle, cell)),
            merkle::pad_cell(&SEED, layer, oracle, cell)
        )
        .unwrap();
    }
    o
}

/// 1 tail leaf: 16 GF(p^3) values + salt, 428 B.
fn tail_leaf_line() -> String {
    let mut rng = 0x7A11u64;
    let body: Vec<u8> = (0..48).flat_map(|_| gl::canon(splitmix(&mut rng)).to_le_bytes()).collect();
    let salt = merkle::leaf_salt(&SEED, 3, TAIL_ORACLE_BASE + 1, 5);
    let lb = merkle::leaf_bytes(tail_tree_domain(1), Some(&salt), &body);
    format!(
        "TAILLEAF layer=3 oracle={:#x} q=5 tree_domain={:#010x} len={} bytes={} digest={}\n",
        TAIL_ORACLE_BASE + 1,
        tail_tree_domain(1),
        lb.len(),
        hex(&lb),
        hex(&merkle::leaf_digest(tail_tree_domain(1), Some(&salt), &body))
    )
}

fn kat_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("C2P_KAT_DIR").expect("set C2P_KAT_DIR to the output folder"))
}

/// The small KAT files of record (RPCS/kat/) and their sha256.
const PINNED: [(&str, &str); 9] = [
    ("c2p_kat_ntt_v0.txt", "527b6e12194697b28235de9ac5e702cefd911791e4ee68c86fab6bf16389f482"),
    ("c2p_kat_commit_v1.3.1.txt", "ca7cd6b1dd763c2c6002213b693cbc1736e28cefeac0b56cb6b6fcab313bf3dc"),
    ("c2p_kat_open_v1.3.1.txt", "f6859c04876f0f1aa1c76a586f8aa3b64835b10b30c1e1566bee79df6221f0da"),
    ("c2p_kat_open_ood1_v1.3.1.txt", "fb90cb0c20874fd1075ddeb24b25a812d0124f2fe060db1ea78d19518839c829"),
    ("c2p_kat_open_q_v1.3.1.txt", "19b64b33d4d7643ddae3fdec865a9a26b8dd02a8443aaee4c0b10e1a238dc084"),
    ("c2p_kat_open_ood1_q_v1.3.1.txt", "3fb86c2c03c60cc08c03c98bf362cfc966d66e6b87bb21605326418eb6cefd65"),
    ("c2p_kat_open_h1_v1.txt", "284096881a7b0c72a573dd4a4a2244c2816296789d9036921fd6be592a6b0565"),
    ("c2p_kat_open_h1k3_v1.txt", "04f6f7b9073d4e3e52125f440a6f20926d2a5aac786c0c6a7e46b2b7d6f5ed40"),
    ("c2p_kat_open_h1k3e_lb_v1.txt", "e7eded929fab4293e4ef6f04c69f605adc3f9f3839d76f8033d473ec9714c1f8"),
];

/// The text of 1 small KAT file (a name of [`PINNED`]).
fn small_kat(name: &str) -> String {
    match name {
        "c2p_kat_ntt_v0.txt" => ntt_kat(&[4, 5, 8, 10, 12, 14, 16, 17], &[4, 10]),
        "c2p_kat_commit_v1.3.1.txt" => {
            let cases: Vec<(u32, u32)> = [10u32, 12, 14, 16].iter().flat_map(|&n| [(n, 4u32), (n, 6)]).collect();
            commit_kat(&cases) + &tail_leaf_line()
        }
        "c2p_kat_open_v1.3.1.txt" => open_kat(0, false),
        "c2p_kat_open_ood1_v1.3.1.txt" => open_kat(1, false),
        "c2p_kat_open_q_v1.3.1.txt" => open_kat(0, true),
        "c2p_kat_open_ood1_q_v1.3.1.txt" => open_kat(1, true),
        "c2p_kat_open_h1_v1.txt" => {
            // The leaking 2-claim file of record, under the test-only switch.
            ZK_K.with(|k| k.set(2));
            let h1 = open_kat_h1();
            ZK_K.with(|k| k.set(ZK_MASK_CLAIMS));
            h1 + &pad_kat_lines()
        }
        "c2p_kat_open_h1k3_v1.txt" => open_kat_h1() + &pad_kat_lines(),
        "c2p_kat_open_h1k3e_lb_v1.txt" => open_kat_h1k3e() + &pad_kat_lines(),
        _ => panic!("no small KAT named {name}"),
    }
}

fn write_small(names: &[&str]) {
    let dir = kat_dir();
    std::fs::create_dir_all(&dir).unwrap();
    for name in names {
        std::fs::write(dir.join(name), small_kat(name)).unwrap();
    }
}

/// A change of bytes or binding (labels, gamma powers, T2) fails here.
#[test]
fn the_small_kat_files_regenerate_to_their_pinned_sha256() {
    let mut moved = Vec::new();
    for (name, want) in PINNED {
        let text = small_kat(name);
        let got = sha_bytes(text.as_bytes());
        if got != want {
            let proof = text.lines().find(|l| l.starts_with("PROOF ")).unwrap_or("no PROOF line").to_string();
            moved.push(format!("{name}: sha256 {got} (pinned {want}); {proof}"));
        }
        if name == "c2p_kat_open_h1k3e_lb_v1.txt" {
            let pr = "PROOF len=719576 sha256=78904132ec223009a435bb5e64fd3b1f50440fd4c3ed3599df687371bc6be9c8";
            let tr = "TRANSCRIPT final_digest=826bbf1a3ef55302732d52e6ead0cef09fce43d47461f70017125eb61d8c99c5";
            for line in [pr, tr] {
                if !text.lines().any(|l| l.starts_with(line)) {
                    moved.push(format!("{name}: no line {line}"));
                }
            }
        }
        if name == "c2p_kat_open_h1k3_v1.txt" {
            let pr = "PROOF len=542248 sha256=7b8d27c19e8642227f48a47bc0f2140f559c03072dd86bae414dcd75220ccc46";
            let tr = "TRANSCRIPT final_digest=d6bc24936e27ec245718d5d7498992ac8df97f52c89f0d70db63693055536ff6";
            for line in [pr, tr] {
                if !text.lines().any(|l| l.starts_with(line)) {
                    moved.push(format!("{name}: no line {line}"));
                }
            }
        }
    }
    assert!(moved.is_empty(), "KAT bytes moved:\n{}", moved.join("\n"));
}

#[test]
#[ignore = "writes KAT files to $C2P_KAT_DIR"]
fn write_kat_files() {
    write_small(&["c2p_kat_ntt_v0.txt", "c2p_kat_commit_v1.3.1.txt", "c2p_kat_open_v1.3.1.txt", "c2p_kat_open_ood1_v1.3.1.txt"]);
}

/// Session-3 files only: v1.3.1 openings with query lines, and the H1 KAT.
#[test]
#[ignore = "writes the session-3 KAT files to $C2P_KAT_DIR"]
fn write_kat_files_s3() {
    write_small(&["c2p_kat_open_q_v1.3.1.txt", "c2p_kat_open_ood1_q_v1.3.1.txt", "c2p_kat_open_h1_v1.txt"]);
}

/// Session-4 file: 1 H1-K3 opening (3 mask claims).
#[test]
#[ignore = "writes the H1-K3 KAT file to $C2P_KAT_DIR"]
fn write_kat_files_h1k3() {
    write_small(&["c2p_kat_open_h1k3_v1.txt"]);
}

/// Session-6 file: 1 H1-K3E opening (GF(p^3) mask, 512 pads).
#[test]
#[ignore = "writes the H1-K3E KAT file to $C2P_KAT_DIR"]
fn write_kat_files_h1k3e() {
    write_small(&["c2p_kat_open_h1k3e_lb_v1.txt"]);
}

#[test]
#[ignore = "writes the H1-K3E production-shape commit KAT (mask 2^26 E cells); release box"]
fn write_kat_commit_big_h1k3e() {
    let dir = kat_dir();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("c2p_kat_commit_big_h1k3e_v1.txt"), commit_big_e_kat()).unwrap();
}

/// `C2P_KAT_BIG_N` = comma list of log_n in {23, 27} (default both).
#[test]
#[ignore = "writes the production-size commit KAT (2^23, 2^27 cells, m 64); release box"]
fn write_kat_commit_big() {
    let dir = kat_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let want = std::env::var("C2P_KAT_BIG_N").unwrap_or_else(|_| "23,27".into());
    let all = [(23u32, 6u32, 2u32, 3u32), (27, 6, 5, 1)];
    let cases: Vec<_> = all.iter().copied().filter(|c| want.split(',').any(|w| w == c.0.to_string())).collect();
    let name = if cases.len() == all.len() {
        "c2p_kat_commit_big_v1.3.1.txt".to_string()
    } else {
        format!("c2p_kat_commit_big_n{want}_v1.3.1.txt")
    };
    std::fs::write(dir.join(name), commit_big_kat(&cases)).unwrap();
}

#[test]
#[ignore = "writes the production-size NTT KAT (2^25, 2^27) to $C2P_KAT_DIR; minutes in debug"]
fn write_kat_big() {
    let dir = kat_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let mut o = ntt_kat(&[25], &[]);
    // 1 production row: 2^25 coefficients on D_27 (rate 1/4), leaf order.
    let x = input(25, 0x524F_5700);
    let lf = gl::encode_leaf_order(&x, 27);
    writeln!(o, "ROW25 seed={:#x} d=27 LEAF sha256={} first4={} last4={}", 0x524F_5700u64, sha_u64(&lf), vals(&lf[..4]), vals(&lf[lf.len() - 4..]))
        .unwrap();
    std::fs::write(dir.join("c2p_kat_ntt_big_v0.txt"), o).unwrap();
}
