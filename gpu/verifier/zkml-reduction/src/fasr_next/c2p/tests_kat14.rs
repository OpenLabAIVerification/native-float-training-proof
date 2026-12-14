//! KAT files of the V14-E reference (spec v1.4.1 11.4 to 11.6, lemma
//! P-DEFER): the slot tables and labels, the linear claim, `O_end` at toy
//! shapes in modes 0 and 7 (ids 5, 6, 7), and the deferred openings at
//! `L = 16` (`n_g = 16` and `n_g = 2`, modes 0 and 7). Written by ignored
//! tests: `C2P_KAT_DIR=<dir> cargo test ... c2p::tests_kat14 -- --ignored`;
//! the fast test pins each file's sha256.

use super::defer::*;
use super::merkle;
use super::oend::*;
use super::pcs::*;
use super::tests::{SEED, chain, e3, eval_slot, small, splitmix};
use super::tests_defer::*;
use super::tests_oend::*;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::{ChallengeField, canon};
use crate::fasr_next::fs::{FsChain, RecordingChain};
use sha2::{Digest as _, Sha256};
use std::fmt::Write as _;

type E = Gl3;

pub(super) const SPEC_V14: &str = "spec v1.4.3 (INT/spec_v1.4.3_frozen.md sha 8ed22e66: 11.4, 11.5, 11.6 (b), 11.7 (d))";

pub(super) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
pub(super) fn sha_bytes(v: &[u8]) -> String {
    hex(&Sha256::digest(v))
}
pub(super) fn sha_u64(v: &[u64]) -> String {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_le_bytes());
    }
    hex(&h.finalize())
}
pub(super) fn ehex(x: E) -> String {
    let c = x.coords();
    format!("({:016x},{:016x},{:016x})", canon(c[0]), canon(c[1]), canon(c[2]))
}
pub(super) fn epts(v: &[E]) -> String {
    v.iter().map(|x| ehex(*x)).collect::<Vec<_>>().join(",")
}
pub(super) fn ebytes(v: &[E]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 24];
    for (i, x) in v.iter().enumerate() {
        x.write_le(&mut out[i * 24..(i + 1) * 24]);
    }
    out
}

pub(super) fn header(o: &mut String, title: &str) {
    writeln!(o, "# {title}").unwrap();
    writeln!(o, "# version: c2p-kat v14 v1 (RPCS C2' reference, V14-E; {SPEC_V14})").unwrap();
    writeln!(o, "# field: Goldilocks p = 2^64 - 2^32 + 1; E = GF(p)[X]/(X^3 - 7), (c0,c1,c2) as 16 hex digits each;").unwrap();
    writeln!(o, "#   bytes of an E value: 3 limbs, u64 little-endian, c0 first. sha256 over LE bytes unless stated.").unwrap();
    writeln!(o, "# NOTE: C2' PCS level only (no SB14 row 13, no format-6 header): an n_g = 1 run equals this reference's layer opening, not a whole").unwrap();
    writeln!(o, "#   version-4 proof made before v1.4.3. n_g = layers per group (11.7 (d) item 1); n_g = 1 is the per-layer opening.").unwrap();
    writeln!(o, "# input rule: cell i = canon(splitmix64 output i) from state S (kat.rs header); SEED = bytes 0..31.").unwrap();
}

/// Slot cell `i` of the slot KAT: splitmix64 output `i` of state `S`.
pub(super) fn slot_cell(i: u64) -> u64 {
    let mut s = 0x5107_0000u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    super::gl::canon(splitmix(&mut s))
}

pub(super) fn layout_kat() -> String {
    let mut o = String::new();
    header(&mut o, "C2' KAT: PE(1, 4096, 16) layout, mode 7 lever B pads, labels, 1 claim per slot size vs a direct MLE");
    let line = |s: &SlotDef| format!("SLOT oracle={} name={} offset={} log_size={} end={}", s.oracle, s.name, s.offset, s.log_size, s.offset + (1 << s.log_size));
    let m = model_slots(16);
    let b = boundary_slots(16);
    let mut table = String::new();
    for s in m.iter().chain(&b) {
        writeln!(table, "{}", line(s)).unwrap();
    }
    o.push_str(&table);
    writeln!(o, "CENSUS model_slots={} model_cells={} boundary_slots={} boundary_cells={}", m.len(), model_cells(16), b.len(), boundary_cells(16)).unwrap();
    writeln!(o, "TABLE sha256={}", sha_bytes(table.as_bytes())).unwrap();
    for (name, shape, cfg) in [
        ("model", Shape { log_n: 31, log_m: 6 }, end_cfg(5, true)),
        ("boundary", Shape { log_n: 24, log_m: 3 }, end_cfg(6, true)),
    ] {
        writeln!(o, "PADSLOT {name} log_n={} log_m={} pad_coeffs={} start={} end={}", shape.log_n, shape.log_m, cfg.pad_coeffs(), pad_slot_start(shape, cfg), 1u64 << shape.log_n).unwrap();
        let ps = pad_slot_start(shape, cfg);
        let top = 1u64 << shape.log_n;
        let p512 = top - (512u64 << shape.log_m);
        let hse = (if name == "model" { &m } else { &b }).iter().map(|s| s.offset + (1 << s.log_size)).max().unwrap();
        writeln!(o, "PADBOUNDARY {name} pad_start={ps} last_data_cell={} pad_start_512_form={p512} cell_below_512_start_is_pad_here={} highest_slot_end={hse} slots_below_pad_start={}", ps - 1, p512 - 1, hse <= ps).unwrap();
    }
    writeln!(o, "SHAPES model=(31,6) boundary=(24,3) mask=(26,1) ell=25,21,25 stretch=0,4,0 layer_field={:#010x}", END_LAYER).unwrap();
    for l in [0u32, 1, 15, 255] {
        writeln!(o, "C2PMAIN layer={l} id={:#010x}", c2p_main_frame_id(l).unwrap()).unwrap();
    }
    writeln!(o, "C2PMAIN layer=256 refused={:?}", c2p_main_frame_id(256).err()).unwrap();
    writeln!(o, "DOMAINS base5={:#010x} base6={:#010x} mask7={:#010x} tail1={:#010x} tail2={:#010x}", base_tree_domain(5), base_tree_domain(6), base_tree_domain(7), tail_tree_domain_o(1, 1), tail_tree_domain_o(1, 2)).unwrap();
    for (oracle, leaf) in [(5u32, 0u64), (6, 0), (7, 0), (5, 1234)] {
        writeln!(o, "SALT oracle={oracle} leaf={leaf} label={} salt={}", hex(&merkle::salt_label(END_LAYER, oracle, leaf)), hex(&merkle::leaf_salt(&SEED, END_LAYER, oracle, leaf))).unwrap();
    }
    for (oracle, cell) in [(5u32, 0u64), (6, 1), (7, 0), (7, 3), (7, 70_000)] {
        writeln!(o, "PADCELL oracle={oracle} cell={cell} label={} value={:016x}", hex(&merkle::pad_label(END_LAYER, oracle, cell)), merkle::pad_cell(&SEED, END_LAYER, oracle, cell)).unwrap();
    }
    writeln!(o, "# SLOTCLAIM: 1 claim per slot size <= 2^20 (point from the E rng seed 0xC1A1_4000 + n) against the direct MLE").unwrap();
    writeln!(o, "#   of slot cells cell(offset + x), x < 2^log_size; value = sum_x eq(point, x) cell.").unwrap();
    let mut rng = 0xC1A1_4000u64;
    for name in ["rowscale_vec_0", "rowscale_vec_32", "logit_limb_mult", "logit_col_0", "logit_col_4", "msc", "rowscale_mult", "wk_0", "wv_15"] {
        let s = m.iter().chain(&b).find(|s| s.name == name).unwrap();
        let cells: Vec<u64> = (0..1u64 << s.log_size).map(|x| slot_cell(s.offset + x)).collect();
        let point: Vec<E> = (0..s.log_size).map(|_| e3(&mut rng)).collect();
        let v = eval_slot(&cells, Subcube { offset: 0, log_size: s.log_size }, &point);
        writeln!(o, "SLOTCLAIM name={} offset={} log_size={} cells_sha256={} point=[{}] value={}", s.name, s.offset, s.log_size, sha_u64(&cells), epts(&point), ehex(v)).unwrap();
    }
    o
}

/// The linear claim: terms, canonical bytes, order, gamma power.
pub(super) fn lin_lines(o: &mut String, lin: &[LinClaim<E>]) {
    let ord = lin_canonical_order(lin);
    writeln!(o, "LIN count={} order={:?}", lin.len(), ord).unwrap();
    for (rank, &j) in ord.iter().enumerate() {
        let c = &lin[j];
        let by = lin_claim_encoding(c);
        writeln!(o, "LINCLAIM rank={rank} input_index={j} gamma_power_offset={rank} n_terms={} value={} bytes_len={} sha256={}", c.terms.len(), ehex(c.value), by.len(), sha_bytes(&by)).unwrap();
        writeln!(o, "LINBYTES rank={rank} hex={}", hex(&by)).unwrap();
        for t in &c.terms {
            writeln!(o, "LINTERM rank={rank} oracle={} offset={} log_size={} coef={} point=[{}]", t.oracle, t.slot.offset, t.slot.log_size, ehex(t.coef), epts(&t.point)).unwrap();
        }
    }
}

pub(super) fn lin_kat() -> String {
    let mut o = String::new();
    header(&mut o, "C2' KAT: the linear claim of O_end (11.6 (b)): encoding, sort order, gamma powers");
    writeln!(o, "# claim bytes: u32 n_terms ++ terms sorted by bytes ++ value; term: u32 oracle ++ u64 offset ++ u32 log_size ++ pt ++ coef.").unwrap();
    writeln!(o, "# claims sorted by their bytes, unsigned lexicographic, integers LE (offset 256 sorts before offset 1).").unwrap();
    writeln!(o, "# claim i of T2 takes gamma^i after the single claims of oracles 5 and 6 and before the mask claims.").unwrap();
    let c = end_case(false, true, &SEED);
    lin_lines(&mut o, &c.lin);
    // the byte-order example
    let mk = |off: u64| LinClaim::<E> {
        terms: vec![
            LinTerm { oracle: 5, slot: Subcube { offset: off, log_size: 0 }, point: vec![], coef: E::from_base(crate::fasr_next::field::B::from(3u64)) },
            LinTerm { oracle: 6, slot: Subcube { offset: 0, log_size: 0 }, point: vec![], coef: E::from_base(crate::fasr_next::field::B::from(4u64)) },
        ],
        value: E::from_base(crate::fasr_next::field::B::from(9u64)),
    };
    writeln!(o, "# BYTEORDER: 2 claims that differ only in the offset of the first term (1 and 256).").unwrap();
    lin_lines(&mut o, &[mk(1), mk(256)]);
    writeln!(o, "# REFUSALS (by name, before any event): fewer than 2 terms; repeated term (same oracle, slot, point); term on the mask;").unwrap();
    writeln!(o, "#   claim on the pad slot; weight claim in clear (single claim on oracle 5 in mode 7).").unwrap();
    o
}

pub(super) fn open_kat(hiding: bool) -> (String, Vec<u8>) {
    let mut o = String::new();
    let mode = if hiding { 7 } else { 0 };
    header(&mut o, &format!("C2' KAT: O_end opening at toy shapes, mode {mode} (ids 5, 6{}){}", if hiding { ", 7" } else { "" }, if hiding { ", lever B pads (2,048 per row; oracle 5: 2^19 per row)" } else { "" }));
    let toy = if hiding { "# toy shapes: model (23,3) ell 20 (rows hold 2^19 pads; pad start 2^22), boundary (21,2) ell 19 (stretch 1; 2,048 pads), mask (21,1) ell_max 20;" } else { "# toy shapes with the registered rules: model (14,3) ell 11, boundary (12,2) ell 10 (stretch 1), mask (12,1);" };
    writeln!(o, "{}", toy).unwrap();
    writeln!(o, "# Params: settled with final_log 3 (test point). Chain: Blake3Chain::new_versioned(3, 'c2p-test', 1, field_id, 0^32).").unwrap();
    let c = end_case(hiding, true, &SEED);
    if hiding {
        for com in c.coms.iter().take(2) {
            let ps = pad_slot_start(com.shape, com.cfg);
            let p2k = (1u64 << com.shape.log_n) - (2048u64 << com.shape.log_m);
            writeln!(o, "PADBOUNDARY oracle={} pad_start={ps} last_data_cell={} pad_start_if_2048_per_row={p2k} cell_below_2048_start_is_pad_here={}", com.cfg.oracle, ps - 1, p2k - 1).unwrap();
        }
    }
    let bin = if hiding { "c2p_kat_end_open_m7_lb_v1.bin".to_string() } else { format!("c2p_kat_end_open_m{mode}_v1.bin") };
    open_body(o, &c, hiding, &bin)
}

/// The common lines of an `O_end` opening KAT after its header.
pub(super) fn open_body(mut o: String, c: &EndCase, hiding: bool, binname: &str) -> (String, Vec<u8>) {
    for (x, com) in c.coms.iter().enumerate() {
        let cl = com.cells();
        writeln!(
            o,
            "COMMIT x={x} oracle={} layer_field={:#010x} log_n={} log_m={} mode={} cells_sha256={} first4={} root={}",
            com.cfg.oracle, com.cfg.layer, com.shape.log_n, com.shape.log_m, com.cfg.mode(), sha_u64(cl),
            cl[..4].iter().map(|v| format!("{v:016x}")).collect::<Vec<_>>().join(" "), hex(&com.root())
        )
        .unwrap();
        if hiding && com.cfg.oracle != 7 {
            let ps = pad_slot_start(com.shape, com.cfg) as usize;
            writeln!(o, "PADS x={x} start={ps} count={} sha256={}", cl.len() - ps, sha_u64(&cl[ps..])).unwrap();
        }
        if com.cfg.oracle == 7 {
            writeln!(o, "MASK x={x} e_cells={} coords_sha256={}", cl.len() / 3, sha_u64(cl)).unwrap();
        }
    }
    for (x, cs) in c.claims.iter().enumerate() {
        for cl in cs {
            writeln!(o, "SINGLE x={x} offset={} log_size={} point_sha256={} value={} point=[{}]", cl.slot.offset, cl.slot.log_size, sha_bytes(&ebytes(&cl.point)), ehex(cl.value), epts(&cl.point)).unwrap();
        }
    }
    lin_lines(&mut o, &c.lin);
    let mut rec = RecordingChain::new(chain());
    let cs: Vec<&Committed> = c.coms.iter().collect();
    let pf = open_lin(&cs, &c.claims, &c.lin, &c.p, &mut rec).unwrap();
    let t2 = rec.events.iter().find(|e| e.tag == b"c2p/claims").unwrap();
    writeln!(o, "T2 len={} sha256={}", t2.bytes.len(), sha_bytes(&t2.bytes)).unwrap();
    let t1 = &rec.events[0].bytes;
    writeln!(o, "T1 len={} sha256={}", t1.len(), sha_bytes(t1)).unwrap();
    let bytes = pf.to_bytes();
    writeln!(o, "PROOF len={} sha256={} pruned_len={}", bytes.len(), sha_bytes(&bytes), pf.pruned_bytes()).unwrap();
    writeln!(o, "BINFILE name={binname} content=PROOF wire=Opening::to_bytes (10.7 wire; items 0-8, full paths) len={} sha256={}", bytes.len(), sha_bytes(&bytes)).unwrap();
    writeln!(o, "ZKVALS count={} values={}", pf.zk_vals.len(), epts(&pf.zk_vals)).unwrap();
    let mut tr = chain();
    let mut log = QueryLog::default();
    verify_logged_lin(&c.refs(), &c.claims, &c.lin, &c.p, &pf, &mut tr, &mut log).unwrap();
    writeln!(o, "TRANSCRIPT final_digest={}", hex(&tr.digest())).unwrap();
    writeln!(o, "QUERIES q0 count={} first8={:?}", log.q0.len(), &log.q0[..8.min(log.q0.len())]).unwrap();
    for (i, t) in log.tail.iter().enumerate() {
        writeln!(o, "QUERIES tail{} count={} first8={:?}", i + 1, t.len(), &t[..8.min(t.len())]).unwrap();
    }
    (o, bytes)
}

pub(super) fn defer_kat(n_g: u32, hiding: bool) -> (String, Vec<u8>) {
    let mut o = String::new();
    let p = small();
    header(&mut o, &format!("C2' KAT: deferred layer openings, L = {L}, n_g = {n_g}, mode {}{}", if hiding { 7 } else { 0 }, if hiding { ", lever B pads (2,048 per row)" } else { "" }));
    if hiding {
        writeln!(o, "# toy layers (16,3) main, (14,2) cast Y, (15,3) exp Y + mask (14,1); pad starts 49152, 8192, 16384 (2,048 pads per row); layer l seed = 0x{:02x}+l repeated; chain of layer l:", 0x40).unwrap();
    } else {
        writeln!(o, "# toy layers (14,3) main, (12,2) cast Y, (13,3) exp Y (+ mask (12,1) in mode 7); layer l seed = 0x{:02x}+l repeated; chain of layer l:", 0x40).unwrap();
    }
    writeln!(o, "#   Blake3Chain::new_versioned(3, 'c2p-test', 1, field_id, [l; 32]); the group end runs on the chain of the last layer of the").unwrap();
    writeln!(o, "#   group in P4 order (its smallest l) after it absorbed tag 'test/sync' with the digest of each other chain of the group (ascending l).").unwrap();
    writeln!(o, "# group k holds layers L - 1 - k n_g down to L - (k + 1) n_g (listed ascending); the tail trees of a group end take the labels of l_b (the smallest layer of the group) at opening index 0: salt label (a = l_b, oracle = 0x100 + i, leaf), tree_domain 0xC2010000 | i (v1.4.3 DF-9, H1-ZK-D (D-f)). Modes 0 and 7 allowed for n_g >= 2.").unwrap();
    let data = all_layers(hiding, &p);
    for d in &data {
        writeln!(o, "LAYER l={} roots={}", d.layer, d.coms.iter().map(|c| hex(&c.root())).collect::<Vec<_>>().join(" ")).unwrap();
    }
    for d in &data {
        for (x, cs) in d.claims.iter().enumerate() {
            for c in cs {
                writeln!(o, "CLAIM l={} x={x} offset={} log_size={} value={} point=[{}]", d.layer, c.slot.offset, c.slot.log_size, ehex(c.value), epts(&c.point)).unwrap();
            }
        }
    }
    let mut bin: Vec<u8> = Vec::new();
    let run = prove_run(&data, n_g, &p).unwrap();
    let (dig, logs) = verify_run_logs(&data, n_g, &p, &run).unwrap();
    assert_eq!(dig, run.digests);
    let part = partition(L, n_g).unwrap();
    let mut prefix_total = 0usize;
    for (l, m) in run.pms.iter().enumerate() {
        let mut b = ebytes(&m.zk_vals);
        for s in &m.sc_reduce {
            b.extend(ebytes(s));
        }
        b.extend(ebytes(&m.row_vals));
        prefix_total += b.len();
        writeln!(o, "PREFIX l={l} len={} sha256={} bin_offset={}", b.len(), sha_bytes(&b), bin.len()).unwrap();
        bin.extend_from_slice(&b);
    }
    let mut end_total = 0usize;
    for (gi, (g, e)) in part.iter().zip(&run.ends).enumerate() {
        match e {
            End::Single(r) => {
                let op = Opening::<E> {
                    zk_vals: vec![], sc_reduce: vec![], row_vals: vec![], tail_roots: r.tail_roots.clone(), ood_ans: r.ood_ans.clone(),
                    final_msg: r.final_msg.clone(), sc_tail: r.sc_tail.clone(), base_open: r.base_open.clone(), tail_open: r.tail_open.clone(),
                };
                let by = op.to_bytes();
                end_total += op.pruned_bytes();
                writeln!(o, "END g={gi} layers={g:?} kind=single len={} sha256={} pruned_len={} bin_offset={}", by.len(), sha_bytes(&by), op.pruned_bytes(), bin.len()).unwrap();
                bin.extend_from_slice(&by);
            }
            End::Group(ge) => {
                let by = ge.to_bytes();
                end_total += ge.pruned_bytes();
                writeln!(o, "END g={gi} layers={g:?} kind=group tail_label_a={} (l_b, opening index 0) len={} sha256={} pruned_len={} bin_offset={}", g[0], by.len(), sha_bytes(&by), ge.pruned_bytes(), bin.len()).unwrap();
                bin.extend_from_slice(&by);
                writeln!(o, "DVALS g={gi} values={}", epts(&ge.dvals)).unwrap();
                writeln!(o, "DRED g={gi} rounds={} sha256={}", ge.red.len(), sha_bytes(&ge.red.iter().flat_map(|s| ebytes(s)).collect::<Vec<u8>>())).unwrap();
            }
        }
        {
            let lb = g[0];
            let rest = match e {
                End::Group(ge) => &ge.rest,
                End::Single(r) => r,
            };
            for i in 0..rest.tail_open.len() {
                let oracle = TAIL_ORACLE_BASE + i as u32 + 1;
                let label = merkle::salt_label(lb, oracle, 0);
                writeln!(o, "TAILLABEL g={gi} tail={} a={lb} oracle={oracle:#x} tree_domain={:#010x} leaf0_label={} leaf0_salt={}", i + 1, tail_tree_domain_o(0, i as u32 + 1), hex(&label), hex(&merkle::leaf_salt(&seed_l(lb), lb, oracle, 0))).unwrap();
            }
        }
        writeln!(o, "DIGEST g={gi} final_digest={}", hex(&run.digests[gi])).unwrap();
        writeln!(o, "QUERIES g={gi} q0 count={} first8={:?}", logs[gi].q0.len(), &logs[gi].q0[..8.min(logs[gi].q0.len())]).unwrap();
    }
    writeln!(o, "BINFILE name=c2p_kat_defer_n{n_g}_m{}{}_v1.bin content=PREFIX l=0..15 (zk_vals ++ sc_reduce ++ row_vals, wire items 0-2) in ascending l, then the END of each group in group order (group end wire: ell x (s0,s1,s2), n_g w values, then wire items 3-8; n_g = 1: items 3-8); segment offsets in the bin_offset fields len={} sha256={}", if hiding {7} else {0}, if hiding { "_lb" } else { "" }, bin.len(), sha_bytes(&bin)).unwrap();
    writeln!(o, "TOTAL prefix_bytes={prefix_total} end_pruned_bytes={end_total}").unwrap();
    (o, bin)
}

pub(super) const FILES: [(&str, &str); 8] = [
    ("c2p_kat_end_layout_m7_lb_v1.txt", "ff3b0cd82ce4440a06f0e4f09f87a62f709fb88f61f8fbfad482cb8e0dc36ee2"),
    ("c2p_kat_lin_v1.txt", "e77a507b534719e946834cfe6fb4525d567006af335be01b99b23e34219fdd50"),
    ("c2p_kat_end_open_m0_v1.txt", "9e542b18c8e33050cf68bc783a22e8cef5516b1cd419da6658eef032d5b585df"),
    ("c2p_kat_end_open_m7_lb_v1.txt", "bf9dc34c6524daa251395211d96288b8aa55507aa426e58a6f2a4f4667302ec7"),
    ("c2p_kat_defer_n16_m0_v1.txt", "b263a51955ac64b04013b5d6ffa802a844ad8682587c82ee1ba0aa9e53542cef"),
    ("c2p_kat_defer_n2_m0_v1.txt", "c5a21ce53240cae4e4789af86342eac6e001844393a6c018793b85e0dc357146"),
    ("c2p_kat_defer_n2_m7_lb_v1.txt", "fb0a745824b844dc70366a85fcb049fc6141997bbb7cde0a3a2416b636cf5571"),
    ("c2p_kat_defer_n16_m7_v1.txt", "7a8386b0ac4cce7336fcfd4bce7918e47bed54efc9bf1c8b74f6da4e5c9ad773"),
];

/// The text of a KAT file and its sidecar `.bin` (empty if none).
pub(super) fn kat_gen(name: &str) -> (String, Vec<u8>) {
    match name {
        "c2p_kat_end_layout_m7_lb_v1.txt" => (layout_kat(), vec![]),
        "c2p_kat_lin_v1.txt" => (lin_kat(), vec![]),
        "c2p_kat_end_open_m0_v1.txt" => open_kat(false),
        "c2p_kat_end_open_m7_lb_v1.txt" => open_kat(true),
        "c2p_kat_defer_n16_m0_v1.txt" => defer_kat(16, false),
        "c2p_kat_defer_n2_m0_v1.txt" => defer_kat(2, false),
        "c2p_kat_defer_n2_m7_lb_v1.txt" => defer_kat(2, true),
        "c2p_kat_defer_n16_m7_v1.txt" => defer_kat(16, true),
        _ => panic!("no KAT {name}"),
    }
}

const N16_M7: &str = "c2p_kat_defer_n16_m7_v1.txt";

#[test]
#[ignore = "n_g = 16 is V5 scope, parked by D-14H; RPCS writes the lever-B file when V5 unparks"]
fn the_n16_m7_defer_kat_regenerates_to_its_pin() {
    let want = FILES.iter().find(|f| f.0 == N16_M7).unwrap().1;
    assert_eq!(sha_bytes(kat_gen(N16_M7).0.as_bytes()), want);
}

#[test]
fn the_v14_kat_files_regenerate_to_their_pinned_sha256() {
    let mut moved = Vec::new();
    for (name, want) in FILES {
        if name == N16_M7 {
            continue;
        }
        let (text, bin) = kat_gen(name);
        let got = sha_bytes(text.as_bytes());
        if got != want {
            moved.push(format!("{name}: {got} (pinned {want})"));
        }
        // the sidecar's sha256 sits in the text (BINFILE line)
        if !bin.is_empty() && !text.contains(&format!("len={} sha256={}", bin.len(), sha_bytes(&bin))) {
            moved.push(format!("{name}: sidecar sha256 not in the text"));
        }
    }
    assert!(moved.is_empty(), "KAT bytes moved:\n{}", moved.join("\n"));
}

#[test]
#[ignore = "writes the V14-E KAT files and sidecars to $C2P_KAT_DIR"]
fn write_kat_files_v14() {
    let dir = std::path::PathBuf::from(std::env::var("C2P_KAT_DIR").expect("set C2P_KAT_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, _) in FILES {
        let (t, bin) = kat_gen(name);
        println!("PIN {name} {}", sha_bytes(t.as_bytes()));
        std::fs::write(dir.join(name), t).unwrap();
        if !bin.is_empty() {
            let bn = name.replace(".txt", ".bin");
            println!("BIN {bn} {}", sha_bytes(&bin));
            std::fs::write(dir.join(bn), bin).unwrap();
        }
    }
}
