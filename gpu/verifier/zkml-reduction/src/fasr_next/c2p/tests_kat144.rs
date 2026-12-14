//! KAT files of the v1.4.4 test layouts `PE(1, 128, 1)` and `PE(1, 128, 16)`
//! (spec 11.4 (l)): the slot tables and labels (fast, pinned) and `O_end` at
//! the layout's real shapes, modes 0 and 7 (heavy: ignored test, box only).
//! `C2P_KAT_DIR=<dir> C2P_PE=<1|16> cargo test --release ... c2p::tests_kat144
//! -- --ignored`.

use super::merkle;
use super::oend::*;
use super::params::Params;
use super::pcs::*;
use super::tests::{SEED, chain, e3, eval_slot};
use super::tests_defer::{L, build_layer_mode, layer_chain, seed_l};
use crate::fasr_next::field::{ChallengeField, canon};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use super::tests_kat14::*;
use super::tests_oend::{EndCase, end_cfg, lin_of, term};
use crate::fasr_next::field::gl3::Gl3;
use std::fmt::Write as _;

type E = Gl3;

pub(super) const SEQ: u32 = 128;

pub(super) fn layout_of(layers: u32) -> EndLayout {
    if layers == 1 { EndLayout::Pe1x128x1 } else { EndLayout::Pe1x128x16 }
}

pub(super) fn layout_kat_pe(layers: u32) -> String {
    let mut o = String::new();
    let st = EndStatement { layout: layout_of(layers), hiding: true };
    let sh = st.shapes();
    header(&mut o, &format!("C2' KAT: PE(1, {SEQ}, {layers}) layout, mode 7 lever B pads, labels, 1 claim per slot size vs a direct MLE"));
    writeln!(o, "# layout: spec v1.4.4 candidate 11.4 (l) (INT/spec_v1.4.4_candidate.md); every slot offset and size is cross-checked against that").unwrap();
    writeln!(o, "#   text by kat/check_pe_layout_kat.py. Boundary slots in decreasing size, listed order on ties (11.4 (c)).").unwrap();
    let m = model_slots(layers);
    let b = boundary_slots_pe(SEQ, layers);
    let line = |s: &SlotDef| format!("SLOT oracle={} name={} offset={} log_size={} end={}", s.oracle, s.name, s.offset, s.log_size, s.offset + (1 << s.log_size));
    let mut table = String::new();
    for s in m.iter().chain(&b) {
        writeln!(table, "{}", line(s)).unwrap();
    }
    o.push_str(&table);
    let bcells = b.iter().map(|s| s.offset + (1 << s.log_size)).max().unwrap();
    writeln!(o, "CENSUS model_slots={} model_cells={} boundary_slots={} boundary_cells={}", m.len(), model_cells(layers), b.len(), bcells).unwrap();
    writeln!(o, "TABLE sha256={}", sha_bytes(table.as_bytes())).unwrap();
    for (&(oracle, shape), name) in sh.iter().zip(["model", "boundary"]) {
        let cfg = end_cfg(oracle, true);
        writeln!(o, "PADSLOT {name} log_n={} log_m={} pad_coeffs={} start={} end={}", shape.log_n, shape.log_m, cfg.pad_coeffs(), pad_slot_start(shape, cfg), 1u64 << shape.log_n).unwrap();
        let ps = pad_slot_start(shape, cfg);
        let top = 1u64 << shape.log_n;
        let p512 = top - (512u64 << shape.log_m);
        let hse = (if name == "model" { &m } else { &b }).iter().map(|s| s.offset + (1 << s.log_size)).max().unwrap();
        writeln!(o, "PADBOUNDARY {name} pad_start={ps} last_data_cell={} pad_start_512_form={p512} cell_below_512_start_is_pad_here={} highest_slot_end={hse} slots_below_pad_start={}", ps - 1, p512 - 1, hse <= ps).unwrap();
    }
    let (ms, bs, ks) = (sh[0].1, sh[1].1, sh[2].1);
    let emax = ms.ell().max(bs.ell());
    writeln!(
        o,
        "SHAPES model=({},{}) boundary=({},{}) mask=({},{}) ell={},{},{} stretch={},{},{} layer_field={:#010x}",
        ms.log_n, ms.log_m, bs.log_n, bs.log_m, ks.log_n, ks.log_m, ms.ell(), bs.ell(), ks.ell(), emax - ms.ell(), emax - bs.ell(), emax - ks.ell(), END_LAYER
    )
    .unwrap();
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
    let last_rs = format!("rowscale_vec_{}", 2 * layers);
    let wv = format!("wv_{}", layers - 1);
    for name in ["rowscale_vec_0", last_rs.as_str(), "logit_limb_mult", "logit_col_0", "logit_col_4", "msc", "rowscale_mult", "x0", "wk_0", wv.as_str()] {
        let s = m.iter().chain(&b).find(|s| s.name == name).unwrap();
        let cells: Vec<u64> = (0..1u64 << s.log_size).map(|x| slot_cell(s.offset + x)).collect();
        let point: Vec<E> = (0..s.log_size).map(|_| e3(&mut rng)).collect();
        let v = eval_slot(&cells, Subcube { offset: 0, log_size: s.log_size }, &point);
        writeln!(o, "SLOTCLAIM name={} offset={} log_size={} cells_sha256={} point=[{}] value={}", s.name, s.offset, s.log_size, sha_u64(&cells), epts(&point), ehex(v)).unwrap();
    }
    o
}

/// Cell `i` of oracle `x` (0 model, 1 boundary): splitmix64 output `i` of
/// state `0xE4D01000 + x`, canonical; 0 outside the census (and, in the open
/// profile, outside `x0`).
fn cell_stream(log_n: u32, x: u64, keep: impl Fn(u64) -> bool) -> Vec<u64> {
    let mut s = 0xE4D0_1000u64 + x;
    (0..1u64 << log_n)
        .map(|i| {
            let v = super::gl::canon(super::tests::splitmix(&mut s));
            if keep(i) { v } else { 0 }
        })
        .collect()
}

pub(super) fn pe_case(layers: u32, hiding: bool) -> (EndCase, Vec<String>) {
    let layout = layout_of(layers);
    let st = EndStatement { layout, hiding };
    let shapes = st.shapes();
    let p = Params::SETTLED;
    let ms = model_slots(layers);
    let bs = boundary_slots_pe(SEQ, layers);
    let mcells = model_cells(layers);
    let bcells = bs.iter().map(|s| s.offset + (1 << s.log_size)).max().unwrap();
    let x0 = bs.iter().find(|s| s.name == "x0").unwrap().clone();
    let mut notes = Vec::new();
    let model = cell_stream(shapes[0].1.log_n, 0, |i| i < mcells);
    let bound = cell_stream(shapes[1].1.log_n, 1, |i| i < bcells && (hiding || (i >= x0.offset && i < x0.offset + (1 << x0.log_size))));
    let cl = [model, bound];
    let by = |name: &str| ms.iter().chain(&bs).find(|s| s.name == name).unwrap().clone();
    let mut rng = 0xE4D0_0001u64;
    let single = |s: &SlotDef, rng: &mut u64| {
        let point: Vec<E> = (0..s.log_size).map(|_| e3(rng)).collect();
        let v = eval_slot(&cl[(s.oracle - ORACLE_MODEL) as usize], s.subcube(), &point);
        s.claim(point, v)
    };
    let mut claims: Vec<Vec<Claim<E>>> = vec![vec![], vec![]];
    let names = |v: &mut Vec<String>, o: &str, s: &SlotDef| v.push(format!("{o} {} offset={} log_size={}", s.name, s.offset, s.log_size));
    if !hiding {
        for n in ["unembedding", "gate_0", "wq_0", "wk_0"] {
            let s = by(n);
            names(&mut notes, "single", &s);
            claims[0].push(single(&s, &mut rng));
        }
        claims[0].sort_by_key(|c| c.slot.offset);
        let s = by("x0");
        names(&mut notes, "single", &s);
        claims[1].push(single(&s, &mut rng));
    } else {
        for n in ["rowscale_mult", "x0", "msc", "logit_col_0", "logit_col_4", "logit_limb_mult", "rowscale_vec_0"] {
            let s = by(n);
            names(&mut notes, "single", &s);
            claims[1].push(single(&s, &mut rng));
        }
        claims[1].sort_by_key(|c| c.slot.offset);
    }
    let t = |n: &str, rng: &mut u64| {
        let s = by(n);
        term(s.oracle, s.offset, s.log_size, rng, &cl)
    };
    let lin = if hiding {
        vec![
            lin_of(vec![t("gate_0", &mut rng), t("wq_0", &mut rng), t("rowscale_vec_0", &mut rng)]),
            lin_of(vec![t("logit_col_0", &mut rng), t("wk_0", &mut rng)]),
        ]
    } else {
        vec![
            lin_of(vec![t("gate_0", &mut rng), t("wq_0", &mut rng), t("x0", &mut rng)]),
            lin_of(vec![t("x0", &mut rng), t("wk_0", &mut rng)]),
        ]
    };
    let seed = SEED;
    let mut coms = Vec::new();
    for (x, (oracle, shape)) in shapes.iter().enumerate().take(2) {
        let c = &cl[x];
        coms.push(commit(c, *shape, end_cfg(*oracle, hiding), &seed, &p).unwrap());
    }
    if hiding {
        let ell_max = shapes[0].1.ell().max(shapes[1].1.ell());
        coms.push(commit_end_mask(ell_max, &seed, &p).unwrap());
        claims.push(vec![]);
    }
    (EndCase { coms, claims, lin, p }, notes)
}

pub(super) fn open_kat_pe(layers: u32, hiding: bool) -> (String, Vec<u8>) {
    let mode = if hiding { 7 } else { 0 };
    let mut o = String::new();
    header(&mut o, &format!("C2' KAT: O_end opening at the real shapes of PE(1, {SEQ}, {layers}), mode {mode}"));
    let st = EndStatement { layout: layout_of(layers), hiding };
    let sh = st.shapes();
    writeln!(o, "# shapes: {}", sh.iter().map(|(id, s)| format!("oracle {id} ({},{})", s.log_n, s.log_m)).collect::<Vec<_>>().join(", ")).unwrap();
    writeln!(o, "# Params: SETTLED (m 64, k0 6, final_log 9, UD, 809 queries at n = 2^31). Chain: Blake3Chain::new_versioned(3, 'c2p-test', 1, field_id, 0^32).").unwrap();
    writeln!(o, "# cells: oracle 5 and 6 cell i = canon(splitmix64 output i) from state 0xE4D01000 + (0 | 1) (output i is taken after i + 1 increments),").unwrap();
    writeln!(o, "#   kept only inside the census (SLOT table of c2p_kat_end_layout_pe128x{layers}_v1.txt); 0 elsewhere; open profile: boundary keeps only x0.").unwrap();
    writeln!(o, "#   mode 7: pad slot cells replaced by pad_cell(SEED, 0x00010000, oracle, i); mask = commit_end_mask(ell_max). SEED = bytes 0..31.").unwrap();
    let (c, notes) = pe_case(layers, hiding);
    for n in notes {
        writeln!(o, "# claim slot: {n}").unwrap();
    }
    open_body(o, &c, hiding, &format!("c2p_kat_end_open_pe128x{layers}_m{mode}_v1.bin"))
}

pub(super) const LAYOUT_FILES: [(&str, &str); 2] = [
    ("c2p_kat_end_layout_pe128x1_m7_lb_v1.txt", "c35a078b2cc4008c6a94c61cb30d7ff3864984b66ce5583ce1de226d805ded5b"),
    ("c2p_kat_end_layout_pe128x16_m7_lb_v1.txt", "ff56995bfbcec1a28b9e1b91a995c36dea0570aaa0c4d862439899f223468146"),
];

#[test]
fn the_pe128_layout_kat_files_regenerate_to_their_pinned_sha256() {
    let mut moved = Vec::new();
    for (name, want) in LAYOUT_FILES {
        let layers = if name.contains("x16") { 16 } else { 1 };
        let got = sha_bytes(layout_kat_pe(layers).as_bytes());
        if got != want {
            moved.push(format!("{name}: {got} (pinned {want})"));
        }
    }
    assert!(moved.is_empty(), "KAT bytes moved:\n{}", moved.join("\n"));
}

#[test]
#[ignore = "writes the PE(1,128,L) layout KATs to $C2P_KAT_DIR"]
fn write_pe128_layout_kats() {
    let dir = std::path::PathBuf::from(std::env::var("C2P_KAT_DIR").expect("set C2P_KAT_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, _) in LAYOUT_FILES {
        let layers = if name.contains("x16") { 16 } else { 1 };
        let t = layout_kat_pe(layers);
        println!("PIN {name} {}", sha_bytes(t.as_bytes()));
        std::fs::write(dir.join(name), t).unwrap();
    }
}

#[test]
#[ignore = "heavy (tens of GB, minutes in release): writes the real-shape O_end KATs; $C2P_PE = 1 or 16"]
fn write_pe128_open_kats() {
    let dir = std::path::PathBuf::from(std::env::var("C2P_KAT_DIR").expect("set C2P_KAT_DIR"));
    let layers: u32 = std::env::var("C2P_PE").expect("set C2P_PE").parse().unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    for hiding in [false, true] {
        let mode = if hiding { 7 } else { 0 };
        let t0 = std::time::Instant::now();
        let (t, bin) = open_kat_pe(layers, hiding);
        let name = format!("c2p_kat_end_open_pe128x{layers}_m{mode}_v1.txt");
        println!("PIN {name} {} secs={:.1}", sha_bytes(t.as_bytes()), t0.elapsed().as_secs_f64());
        println!("BIN {} {}", name.replace(".txt", ".bin"), sha_bytes(&bin));
        std::fs::write(dir.join(&name), t).unwrap();
        std::fs::write(dir.join(name.replace(".txt", ".bin")), bin).unwrap();
    }
    let _ = chain();
}

/// Inputs of the deferred-opening KATs (B1 s13, RPCS-V s8): the cell rule, seed,
/// shape and mode of each commitment, the claims of each prefix, the
/// `Params`, the chain and the `test/sync` order. New file; the n_g KATs
/// keep their bytes.
pub(super) fn defer_inputs_kat(hiding: bool) -> String {
    let mut o = String::new();
    let mode = if hiding { 7 } else { 0 };
    let p = super::tests::small();
    header(&mut o, &format!("C2' KAT: inputs of the deferred-opening KATs (L = {L}, mode {mode}{}): cells, seeds, claims, Params, chains, sync order", if hiding { ", lever B pads (2,048 per row)" } else { "" }));
    writeln!(o, "# Valid for every n_g KAT of the same mode (c2p_kat_defer_n{{2,16}}_m{mode}{}_v1.txt): the layers, cells and claims do not depend on n_g.", if hiding { "_lb" } else { "" }).unwrap();
    writeln!(o, "# PARAMS (toy point of these KATs): log_inv_rate0={} log_inv_rate_tail={} fold={} final_log={} sec_bits={} ood={} regime=Unique", p.rate0(), p.rate_tail(), p.fold(), p.final_log(), p.sec_bits(), p.ood()).unwrap();
    writeln!(o, "PARAMS bytes={} (6 u32 LE: rate0, rate_tail, fold, final_log, sec_bits, ood; absorbed in c2p/open)", hex(&p.bytes())).unwrap();
    writeln!(o, "#   final_log 3 is the test point (production: 9); every DIGEST line of the n_g KATs is for these Params.").unwrap();
    let c0 = layer_chain(0);
    writeln!(o, "# CHAIN of layer l: Blake3Chain::new_versioned(3, 'c2p-test', 1, field_id, [l; 32]); field_id of E = {:#010x}.", E::FIELD_ID).unwrap();
    writeln!(o, "CHAIN0 l=0 init_digest={}", hex(&c0.digest())).unwrap();
    writeln!(o, "# SYNC (n_g >= 2, group listed ascending, l_b = smallest layer): all prefixes T1-T6 run first, each on its own chain l. Then, on the").unwrap();
    writeln!(o, "#   chain of l_b, 1 ABSORB with tag 'test/sync' per other layer of the group in ascending l, payload = the 32-byte digest of chain l after").unwrap();
    writeln!(o, "#   its prefix; then the group end (E1-E5, T7-T11) on the chain of l_b. n_g = 1: no sync, the end follows l_b's prefix.").unwrap();
    writeln!(o, "# LAYER l: seed = [0x40 + l; 32]; commitment x = 0 main (oracle 1, {}), 1 cast Y (oracle 2, {}), 2 exp Y (oracle 3, {});", if hiding { "(16,3)" } else { "(14,3)" }, if hiding { "(14,2)" } else { "(12,2)" }, if hiding { "(15,3)" } else { "(13,3)" }).unwrap();
    writeln!(o, "#   layer field = l; cell i of x = canon(splitmix64 output i) from state 0xDEF10000 + 100 l + x (output i after i + 1 increments);").unwrap();
    writeln!(o, "#   mode 7: salted, pad slot ({} coefficients per row) zero in the input and filled with pad_cell(seed, l, oracle, i); mask x = 3:", if hiding { "2,048" } else { "512" }).unwrap();
    writeln!(o, "#   oracle 4, commit_zk_mask_e(ell_max {}), cell coordinate t of cell c = pad_cell(seed, l, 4, 3 c + t). Claims below are in prefix order.", if hiding { 13 } else { 11 }).unwrap();
    for l in 0..L {
        let d = build_layer_mode(l, if hiding { MODE_H1K3E } else { MODE_OPEN }, &p);
        let seed = seed_l(l);
        for (x, com) in d.coms.iter().enumerate() {
            let cl = com.cells();
            let rule = if com.cfg.oracle == ORACLE_ZK_MASK { "mask".to_string() } else { format!("state={:#010x}", 0xDEF1_0000u64 + 100 * l as u64 + x as u64) };
            writeln!(
                o,
                "INPUT l={l} x={x} oracle={} log_n={} log_m={} mode={} layer_field={l} seed={} cells={rule} first4={} cells_sha256={} root={}",
                com.cfg.oracle, com.shape.log_n, com.shape.log_m, com.cfg.mode(), hex(&seed),
                cl[..4].iter().map(|v| format!("{v:016x}")).collect::<Vec<_>>().join(" "), sha_u64(cl), hex(&com.root())
            )
            .unwrap();
        }
        for (x, cs) in d.claims.iter().enumerate() {
            for c in cs {
                writeln!(o, "CLAIM l={l} x={x} offset={} log_size={} value={} point=[{}]", c.slot.offset, c.slot.log_size, ehex(c.value), epts(&c.point)).unwrap();
            }
        }
    }
    o
}

/// KAT-MSC2 (D2 s10): the transcript events of the masked sum-check,
/// spec v1.4.4 11.6 (d): `msc/root6`, then per instance `msc/mu_t`, `msc/eps`.
pub(super) fn msc2_kat() -> String {
    let mut o = String::new();
    header(&mut o, "C2' KAT-MSC2: transcript tags and order of the masked sum-check (msc/root6, msc/mu_t, msc/eps)");
    writeln!(o, "# Events (v1.4.4 candidate 11.6 (d)): ABSORB msc/root6 (32-byte oracle-6 root, 1 frame per proof, before the first msc/mu_t);").unwrap();
    writeln!(o, "#   per masked instance: ABSORB msc/mu_t (1 E element, 3 u64 LE limbs, 24 B), then SQUEEZE msc/eps (1 squeeze of 3 coordinates = 1 E challenge;").unwrap();
    writeln!(o, "#   coordinate i = F_p of the i-th digest, c0 first). Frame: kind 0xA5 (absorb) or 0x5A (squeeze), u8 len(tag), tag, u64 LE payload len.").unwrap();
    writeln!(o, "# Reading fixed by this KAT: msc/root6 is its own frame (not part of the BR14 global/root_trace frame); INT to confirm in the spec text.").unwrap();
    writeln!(o, "# Inputs: root6 = bytes 0..31; mu_t of instance j = e3(rng) with rng state 0x5C020000 + j (E value, coordinates c0 c1 c2).").unwrap();
    let root6 = SEED;
    for minor in [3u32, 4] {
        let mut ch = Blake3Chain::new_versioned(minor, b"c2p-test", 1, E::FIELD_ID, &[0u8; 32]);
        writeln!(o, "CHAIN minor={minor} label=c2p-test hiding=1 field_id={:#010x} param_digest=0^32 init_digest={}", E::FIELD_ID, hex(&ch.digest())).unwrap();
        ch.absorb(Tag::new(b"msc/root6"), &root6);
        writeln!(o, "EVENT minor={minor} n=0 ABSORB tag=msc/root6 payload_len=32 payload={} digest={}", hex(&root6), hex(&ch.digest())).unwrap();
        for j in 0..2u64 {
            let mut rng = 0x5C02_0000u64 + j;
            let mu = e3(&mut rng);
            let by = ebytes(&[mu]);
            ch.absorb(Tag::new(b"msc/mu_t"), &by);
            writeln!(o, "EVENT minor={minor} n={} ABSORB tag=msc/mu_t instance={j} payload_len=24 payload={} mu_t={} digest={}", 2 * j + 1, hex(&by), ehex(mu), hex(&ch.digest())).unwrap();
            let c = ch.squeeze_coords(Tag::new(b"msc/eps"), 3);
            let eps = format!("({:016x},{:016x},{:016x})", canon(c[0]), canon(c[1]), canon(c[2]));
            writeln!(o, "EVENT minor={minor} n={} SQUEEZE tag=msc/eps instance={j} coords=3 eps={eps} digest={}", 2 * j + 2, hex(&ch.digest())).unwrap();
        }
    }
    o
}

pub(super) const INPUT_FILES: [(&str, &str); 3] = [
    ("c2p_kat_defer_inputs_m0_v1.txt", "388ef5c8881d7e83d25c6ab0e6cb9e1985475fa0e56419bc8f9e973a2304a8b9"),
    ("c2p_kat_defer_inputs_m7_lb_v1.txt", "5c514f0c26da83ec31492c9eefa993eb3606704c8c2d0f3ab9e1ff67d1f36bc2"),
    ("c2p_kat_msc2_v1.txt", "af52fbf76431999ee8db94c8c0ea08c7808592708bb1fe4ae6fbd922a71155ae"),
];

pub(super) fn input_gen(name: &str) -> String {
    match name {
        "c2p_kat_defer_inputs_m0_v1.txt" => defer_inputs_kat(false),
        "c2p_kat_defer_inputs_m7_lb_v1.txt" => defer_inputs_kat(true),
        "c2p_kat_msc2_v1.txt" => msc2_kat(),
        _ => panic!("no KAT {name}"),
    }
}

#[test]
fn the_defer_input_and_msc2_kat_files_regenerate_to_their_pinned_sha256() {
    let mut moved = Vec::new();
    for (name, want) in INPUT_FILES {
        let got = sha_bytes(input_gen(name).as_bytes());
        if got != want {
            moved.push(format!("{name}: {got} (pinned {want})"));
        }
    }
    assert!(moved.is_empty(), "KAT bytes moved:\n{}", moved.join("\n"));
}

#[test]
#[ignore = "writes the defer input and MSC2 KATs to $C2P_KAT_DIR"]
fn write_defer_input_and_msc2_kats() {
    let dir = std::path::PathBuf::from(std::env::var("C2P_KAT_DIR").expect("set C2P_KAT_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, _) in INPUT_FILES {
        let t = input_gen(name);
        println!("PIN {name} {}", sha_bytes(t.as_bytes()));
        std::fs::write(dir.join(name), t).unwrap();
    }
}
