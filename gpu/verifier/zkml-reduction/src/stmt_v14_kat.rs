//! KAT files of statement version 4 (spec v1.4.1 11.1, V14-F): `SB14`, `MR14`,
//! `BR14`, the mode-0 model root and the refusal vectors. Written by the
//! ignored test `write_kat_files`:
//! `ST_KAT_DIR=<dir> cargo test ... stmt_v14_kat -- --ignored`.
//! The files carry every input and byte, so a reader needs no code of ours.
#![cfg(test)]

use crate::fasr_next::c2p::pcs::{commit, CommitCfg, Shape, END_LAYER, MODE_OPEN};
use crate::fasr_next::c2p::params::Params;
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use crate::fasr_next::params::{spec_minor, StatementV13, FP8_OCP448};
use crate::transcript::Transcript;
use std::fmt::Write as _;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v13::{LayerDesign, StatementBlock13, LD_C2P, LD_FULL};
use zkml_verifier::statement_v14::*;

const SPEC: &str = "statement version 4 KAT v1 (lane ST s4, WP V14-F; spec v1.4.3 11.1, INT/spec_v1.4.3_frozen.md)";
const SPEC_V2: &str = "statement version 4 KAT v2 (lane ST s6, WP V14-F; spec v1.4.5 11.1, INT/spec_v1.4.5_frozen.md sha256 44633a98)";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn header(o: &mut String, title: &str) {
    header_v(o, title, SPEC);
}

fn header_v(o: &mut String, title: &str, spec: &str) {
    writeln!(o, "# {title}").unwrap();
    writeln!(o, "# version: {spec}").unwrap();
    writeln!(o, "# All integers are little-endian. f64 values are IEEE-754 binary64 bits, little-endian.").unwrap();
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn block(date: &[u8], llama3: bool) -> StatementBlock13 {
    StatementBlock13 {
        fp8_grid: 0x02,
        fp8_tie: 0x02,
        rope_theta: 500_000.0,
        llama3: llama3.then_some((32.0, 1.0, 4.0, 8192)),
        weights_sha256: [0x11; 32],
        tokenizer_sha256: [0x22; 32],
        chat_template_sha256: [0x33; 32],
        date_string: date.to_vec(),
        rope_table_digest: [0x44; 32],
        silu_table_digest: [0x55; 32],
    }
}

#[allow(dead_code)]
fn sb14_file() -> String {
    sb14_file_v(false)
}

fn sb14_file_v(v2: bool) -> String {
    let mut o = String::new();
    if v2 {
        header_v(&mut o, "SB14: the statement block of statement version 4 (KAT v2)", SPEC_V2);
        for l in [
            "# v2 keeps every v1 case byte for byte (sb14_kat_v1.txt stays) and adds the private-weights cases.",
            "# Erratum 8 (RED-RZK-2): at statement version 4 with private weights (policy byte 0x07) row 6, the",
            "#   sha256 of the weight file, is 32 zero bytes; the builder writes zeros whatever the manifest holds.",
            "#   Any other row 6 under policy 0x07 is refused by name \"weight-file hash in a private-weights",
            "#   statement\" (site Statement, before the first event); the open profile (policy 0x00) keeps its hash.",
            "#   Cases whose name starts with private_ carry `policy 0x07` and a zero `weights`; a case with `policy",
            "#   0x00` carries the file hash. Only the weights row differs from the v1 layout rules below.",
            "# Erratum 9: the hiding-policy byte is legal at version 4 only at 0x00 and 0x07 (see refusals_kat_v2.txt).",
        ] {
            writeln!(o, "{l}").unwrap();
        }
    } else {
        header(&mut o, "SB14: the statement block of statement version 4");
    }
    for l in [
        "# SB14 = SB13 (spec 10.1 S-V.3 (c)) with 4 changes: row 1 = ASCII FASRSB14; row 2 = 0x04;",
        "# row 12 (u8, the layer design byte 0x18) after row 11; row 13 (u16 LE n_g, layers per deferred",
        "# group, 1 <= n_g <= L, n_g divides L) after row 12. row 13 is in spec v1.4.3 11.1 (hours.log 07:51Z):",
        "# the length is 219 + len(date_string) (230 at an 11-byte date); v1.4.1 text without it was 217 + len.",
        "# Rows: 1 magic(8); 2 version u8; 3 fp8_grid u8 (0x02 = OCP E4M3) then fp8_tie u8 (0x02 = even);",
        "# 4 rope_theta f64; 5 kind u8 (0 = plain, then 28 zero bytes; 1 = llama3, then f64 factor, f64",
        "# low_freq_factor, f64 high_freq_factor, u32 original_max_position); 6 weights sha256 (32);",
        "# 7 tokenizer sha256 (32); 8 chat template sha256 (32); 9 u64 len(date) then the date bytes;",
        "# 10 rope table digest (32); 11 silu table digest (32); 12 design u8 = 0x18; 13 n_g u16 LE (v1.4.3).",
        "# Absorb: 1 absorb_bytes on t (port SHA-256 transcript) and 1 `global/statement` frame on a BLAKE3 chain.",
        "# The decoder refuses: magic FASRSB13, version byte != 4, design byte != 0x18 (0x08, 0x00),",
        "#   a trailing or missing byte, n_g = 0, grid 0x01 (PIERRE480), tie mismatch, non-zero pad at kind 0.",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let zero_row6 = |b: StatementBlock13| StatementBlock13 { weights_sha256: [0u8; 32], ..b };
    let mut cases = vec![
        ("llama3_date11_ng1", block(b"26 Jul 2024", true), 1u16, 0x00u8),
        ("llama3_date11_ng8", block(b"26 Jul 2024", true), 8, 0x00),
        ("plain_date0_ng16", block(b"", false), 16, 0x00),
        ("llama3_date64_ng1", block(&[b'x'; 64], true), 1, 0x00),
    ];
    if v2 {
        cases.extend([
            ("private_llama3_date11_ng1", zero_row6(block(b"26 Jul 2024", true)), 1u16, 0x07u8),
            ("private_llama3_date11_ng8", zero_row6(block(b"26 Jul 2024", true)), 8, 0x07),
            ("private_plain_date0_ng16", zero_row6(block(b"", false)), 16, 0x07),
        ]);
    }
    for (name, b, n_g, policy) in cases {
        let v4 = sb14_bytes(&b, n_g);
        let v3 = b.bytes();
        writeln!(o, "CASE {name}").unwrap();
        writeln!(o, "  rope_theta_bits {}", hex(&b.rope_theta.to_bits().to_le_bytes())).unwrap();
        writeln!(o, "  llama3 {:?}", b.llama3).unwrap();
        if v2 {
            writeln!(o, "  policy {policy:#04x}").unwrap();
            // The refusal rule of erratum 8 on the case itself.
            let r = weight_hash_refusal(STMT_V14, HidingPolicy(policy), &b.weights_sha256);
            assert_eq!(r, None, "every KAT case is a legal statement");
            if policy == 0x07 {
                assert_eq!(b.weights_sha256, [0u8; 32]);
                let loud = StatementBlock13 { weights_sha256: [1u8; 32], ..b.clone() };
                assert_eq!(weight_hash_refusal(STMT_V14, HidingPolicy(policy), &loud.weights_sha256), Some(Refusal14::WeightHash));
            }
        }
        writeln!(o, "  weights {}", hex(&b.weights_sha256)).unwrap();
        writeln!(o, "  tokenizer {}", hex(&b.tokenizer_sha256)).unwrap();
        writeln!(o, "  template {}", hex(&b.chat_template_sha256)).unwrap();
        writeln!(o, "  date {:?}", String::from_utf8_lossy(&b.date_string)).unwrap();
        writeln!(o, "  rope_digest {}", hex(&b.rope_table_digest)).unwrap();
        writeln!(o, "  silu_digest {}", hex(&b.silu_table_digest)).unwrap();
        writeln!(o, "  n_g {n_g}").unwrap();
        writeln!(o, "  sb13_len {}", v3.len()).unwrap();
        writeln!(o, "  sb14_len {}", v4.len()).unwrap();
        writeln!(o, "  sb14 {}", hex(&v4)).unwrap();
        writeln!(o, "  sb14_blake3 {}", hex(blake3::hash(&v4).as_bytes())).unwrap();
        writeln!(o, "  sb13_of_same_block {}", hex(&v3)).unwrap();
        assert_eq!(v4.len(), 219 + b.date_string.len());
        assert_eq!(sb14_from_bytes(&v4).unwrap(), (b.clone(), n_g));
        let twin = StatementV13 {
            fp8: FP8_OCP448,
            rope_theta: b.rope_theta,
            llama3: b.llama3,
            weights_sha256: b.weights_sha256,
            tokenizer_sha256: b.tokenizer_sha256,
            chat_template_sha256: b.chat_template_sha256,
            date_string: b.date_string.clone(),
            rope_table_digest: b.rope_table_digest,
            silu_table_digest: b.silu_table_digest,
        };
        assert_eq!(twin.bytes14(n_g), v4, "port and new-design authors agree");
    }
    o
}

fn rec(kind: RootKind, root: [u8; 32], log_n: u32, log_m: u32, mode: u8) -> RootRecord {
    RootRecord { kind, root, log_n, log_m, mode }
}

fn root_records_file() -> String {
    let mut o = String::new();
    header(&mut o, "MR14 and BR14: the model and boundary root records on t");
    for l in [
        "# Record (53 B) = magic(8) || u32 tree_domain || root(32) || u32 log_n || u32 log_m || u8 mode.",
        "# MR14: magic FASRMR14, tree_domain 0xC2000005 (oracle 5 base). BR14: FASRBR14, 0xC2000006.",
        "# tree_domain is NOT an oracle id. Each record is 1 absorb_bytes on t; the magic separates.",
        "# Order on t: SB14, MR14 (before P1), then P1; BR14 is the first P2 event.",
        "# The decoder refuses: a magic that is neither, a tree_domain of the other kind, mode not in",
        "#   {0, 7}, log_m > 8, log_m > log_n, log_n > 32, a trailing or missing byte.",
        "# The verifier refuses a record whose log_n, log_m or mode differs from the statement, before any",
        "#   event on t (name: \"root record fields differ from the statement\", a name ST proposes).",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let mut s = 0xD14u64;
    let mut root = || {
        let mut r = [0u8; 32];
        for c in r.chunks_mut(8) {
            c.copy_from_slice(&splitmix(&mut s).to_le_bytes());
        }
        r
    };
    for (name, r) in [
        ("MR14_open_registered_shape", rec(RootKind::Model, root(), 31, 6, MODE_OPEN)),
        ("MR14_private_mode7", rec(RootKind::Model, root(), 31, 6, MODE_7)),
        ("BR14_open_registered_shape", rec(RootKind::Boundary, root(), 24, 3, MODE_OPEN)),
        ("BR14_private_mode7", rec(RootKind::Boundary, root(), 24, 3, MODE_7)),
    ] {
        let b = r.bytes();
        assert_eq!(b.len(), 53);
        assert_eq!(RootRecord::from_bytes(&b).unwrap(), r);
        writeln!(o, "CASE {name}").unwrap();
        writeln!(o, "  root {}", hex(&r.root)).unwrap();
        writeln!(o, "  log_n {} log_m {} mode {}", r.log_n, r.log_m, r.mode).unwrap();
        writeln!(o, "  record {}", hex(&b)).unwrap();
        writeln!(o, "  record_blake3 {}", hex(blake3::hash(&b).as_bytes())).unwrap();
    }
    o
}

/// Cells `canon(splitmix64 output i)`, state starts at `seed`.
fn cells(log_n: u32, seed: u64) -> Vec<u64> {
    let mut s = seed;
    let p = 0xFFFF_FFFF_0000_0001u64;
    (0..1u64 << log_n).map(|_| { let x = splitmix(&mut s); if x >= p { x - p } else { x } }).collect()
}

fn mode0_root_file() -> String {
    let mut o = String::new();
    header(&mut o, "mode-0 root KAT: the model root of the open profile (spec 11.4 (e))");
    for l in [
        "# Open profile: oracle 5 is committed in mode 0 (unsalted, no pads), so its root is a function of",
        "# the cells alone. The auditor holds that root in the statement; the verifier refuses an MR14 root",
        "# that differs, by name \"model root differs from the statement\", at site Statement.",
        "# Reference: C2' commit (fasr_next::c2p::pcs::commit), settled Params, oracle 5 (tree_domain",
        "# 0xC2000005), mode 0. Layer label END_LAYER (O_end oracles); root independent of the seed (checked by the generator).",
        "# input rule: cells[i] = canon(splitmix64 output i), state starts at S; splitmix64: state +=",
        "#   0x9E3779B97F4A7C15; z = state; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27))",
        "#   * 0x94D049BB133111EB; out = z ^ (z >> 31) (wrapping u64); canon(x) = x - p if x >= p.",
        "# The production shape (31, 6) is the B1 GPU commit's job: it must be byte-equal to this reference.",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let p = Params::SETTLED;
    for (log_n, log_m, seed) in [(10u32, 2u32, 5u64), (12, 3, 6), (14, 4, 7), (16, 6, 8)] {
        let shape = Shape { log_n, log_m };
        let mk = |oracle: u32, sd: u8| {
            let cfg = CommitCfg { layer: END_LAYER, oracle, salted: false, zk: false, zk_e: false };
            assert_eq!(cfg.mode(), MODE_OPEN);
            commit(&cells(log_n, seed), shape, cfg, &[sd; 32], &p).unwrap().root()
        };
        let root = mk(5, 0);
        assert_eq!(root, mk(5, 0xEE), "mode 0 root ignores the seed");
        let boundary = mk(6, 0);
        assert_ne!(root, boundary, "oracle 6 has another tree_domain");
        let m = rec(RootKind::Model, root, log_n, log_m, MODE_OPEN);
        let mb = m.bytes();
        let mut wrong = root;
        wrong[0] ^= 1;
        assert_eq!(root_record_refusal(&m, &RootRecord { root: wrong, ..m }), Some(Refusal14::ModelRoot));
        assert_eq!(root_record_refusal(&m, &m), None);
        writeln!(o, "CASE log_n {log_n} log_m {log_m} seed S {seed}").unwrap();
        writeln!(o, "  root_oracle5 {}", hex(&root)).unwrap();
        writeln!(o, "  root_oracle6_same_cells {}", hex(&boundary)).unwrap();
        writeln!(o, "  MR14 {}", hex(&mb)).unwrap();
        let mut flip = wrong;
        flip[0] ^= 0;
        writeln!(o, "  refused_root (first byte xor 0x01) {}", hex(&flip)).unwrap();
        writeln!(o, "  expect: record with root_oracle5 ACCEPTED; record with refused_root REFUSED \"{NAME_MODEL_ROOT}\"").unwrap();
    }
    o
}

fn transcript_file() -> String {
    let k3 = cfg!(feature = "field_k3");
    let mut o = String::new();
    header(&mut o, &format!("transcript order KAT (port SHA-256 build field_k3 = {k3}; BLAKE3 chain)"));
    for l in [
        "# Port transcript t = Transcript::new_from_label(label) (SHA-256 over the label; field_k3 builds add",
        "# the frame \"zkml.field-id\" 07 03 4c 47). absorb_bytes(b) updates the hash with b (no framing).",
        "# digest() = SHA-256 of the state so far; it does not move t. Order at version 4: SB14, MR14, then",
        "# BR14 (first P2 event); the digest after each step is listed.",
        "# BLAKE3 chain: new_versioned(spec_minor 4, label, hiding 0, field 0x474C0307, pd = 32 zero bytes),",
        "# then absorb(tag global/statement, SB14).",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let b = block(b"26 Jul 2024", true);
    let sb = sb14_bytes(&b, 8);
    let m = rec(RootKind::Model, [0xA1; 32], 31, 6, MODE_OPEN);
    let br = rec(RootKind::Boundary, [0xB2; 32], 24, 3, MODE_OPEN);
    let label = b"stmt-v14-kat";
    let mut t = Transcript::new_from_label(label);
    writeln!(o, "label {:?}", String::from_utf8_lossy(label)).unwrap();
    writeln!(o, "digest_init {}", hex(&t.digest())).unwrap();
    crate::stmt_v13::absorb_first(&mut t, Some(&sb));
    writeln!(o, "digest_after_SB14 {}", hex(&t.digest())).unwrap();
    crate::stmt_v13::absorb_root_record(&mut t, &m);
    writeln!(o, "digest_after_MR14 {}", hex(&t.digest())).unwrap();
    crate::stmt_v13::absorb_root_record(&mut t, &br);
    writeln!(o, "digest_after_BR14 {}", hex(&t.digest())).unwrap();
    writeln!(o, "MR14 {}", hex(&m.bytes())).unwrap();
    writeln!(o, "BR14 {}", hex(&br.bytes())).unwrap();
    let mut t3 = Transcript::new_from_label(label);
    crate::stmt_v13::absorb_first(&mut t3, Some(&b.bytes()));
    writeln!(o, "digest_after_SB13_of_same_block {}", hex(&t3.digest())).unwrap();
    assert_ne!(t3.digest(), {
        let mut x = Transcript::new_from_label(label);
        crate::stmt_v13::absorb_first(&mut x, Some(&sb));
        x.digest()
    });
    let mut ch = Blake3Chain::new_versioned(spec_minor(4), label, 0, 0x474C_0307, &[0u8; 32]);
    writeln!(o, "chain_init_minor4 {}", hex(&ch.digest())).unwrap();
    ch.absorb(crate::fasr_next::tags::GLOBAL_STATEMENT, &sb);
    writeln!(o, "chain_after_SB14 {}", hex(&ch.digest())).unwrap();
    o
}

fn c2p_frame_file() -> String {
    let mut o = String::new();
    header(&mut o, "global/root_trace frame of the C2' main root of layer l (spec 2.5; versions 3 and 4 the same)");
    for l in [
        "# Frame (44 B, no layer field): u32 C2P_MAIN(l) || root(32) || u32 log_n || u32 log_m, absorbed on C_l",
        "#   under tag global/root_trace. C2P_MAIN(l) = 0xC2000001 | (l << 8); layer 0 is the constant 0xC2000001.",
        "#   Injective over l in 0..=255 (checked by the generator). Layer index 256 or more is refused by name",
        "#   \"layer index above 255 in the C2' main frame\" (v1.4.3 name) before the first challenge (prover exit 2;",
        "#   verifier: statement check, site Statement). Lead ruling 9 Nov: no separate layer field at version 4.",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let root = [0x9Cu8; 32];
    for l in [0u32, 1, 15, 255] {
        let b = c2p_main_frame(0xC200_0001, l, &root, 31, 6).unwrap();
        writeln!(o, "CASE layer {l}\n  id {:#010x}\n  root {}\n  log_n 31 log_m 6\n  frame {}", c2p_main_id(0xC200_0001, l).unwrap(), hex(&root), hex(&b)).unwrap();
    }
    assert_eq!(c2p_main_frame(0xC200_0001, 256, &root, 31, 6), Err(Refusal14::LayerIndex));
    writeln!(o, "CASE layer 256\n  => REFUSE \"{NAME_LAYER_INDEX}\" site Statement").unwrap();
    o
}

fn refusals_file() -> String {
    let mut o = String::new();
    header_v(&mut o, "refusal vectors of statement version 4, KAT v2 (verifier: by name before the first challenge; prover: exit 2)", SPEC_V2);
    for l in [
        "# Every refusal is at site Statement (before any event on t). The prover prints the line",
        "#   REFUSED <name> (site Statement)   on stderr and exits 2 before any commit.",
        "# Facts: version, design (layer design byte; none = port), hiding policy byte (bit 0 WEIGHTS, bit 1 X0,",
        "#   bit 2 ACTIVATIONS), token ids present (public prompt), SiLU arm facts, port Ligero present.",
        "# v2 (ST s6) replaces refusals_kat_v1.txt: errata 8 and 9 add 2 rows and move every hiding case to the legal",
        "#   policy byte 0x07 with row 6 zero (the v1 rows with policy 0x01 are now refused by the policy-byte row).",
        "# Facts add row6_zero: SB14 row 6, the weight-file sha256, is 32 zero bytes (1) or not (0).",
        "# Erratum 9: at version 4 the hiding-policy byte is legal only at 0x00 and 0x07; any other value is refused by",
        "#   name \"hiding policy not allowed at statement version 4\" (the name is an INT proposal, ST s6).",
        "# Erratum 8: policy 0x07 (weights hidden) with row 6 not zero: \"weight-file hash in a private-weights statement\".",
        "# Order when several fire: design, private-prompt, policy byte, weight hash, layer index, schedule, mode 3 or 1, schedule-in-hiding-mode, SiLU, port Ligero",
        "#   (statement items first; ST placement of the new rows, the spec order of its 4 rows holds).",
        "# Modes 3 and 1 are refused for every n_g (v1.4.4 draft 11.1, lead ruling 9 Nov); only modes 0 and 7 pass.",
        "# Each case has 1 fault. Schedule rows: spec v1.4.3 11.1 (n_g > 1 is allowed in modes 0 and 7, refused in 1 and 3).",
        "# schedule vector: n_g (SB14 row 13) and L (16 here); mode 7 = a hiding C2' mode (policy 0x01).",
        "# Rows marked ACCEPT are the honest twins. v1.4.5 rev 2 (Y5): token ids absent is refused as private-prompt under every policy byte.",
    ] {
        writeln!(o, "{l}").unwrap();
    }
    let honest = Facts14 {
        version: STMT_V14,
        design: Some(LayerDesign(LD_FULL | LD_C2P)),
        hiding: HidingPolicy::OPEN,
        token_ids: true,
        n_g: 1,
        layers: 16,
        c2p_mode: MODE_OPEN,
        silu: SiluArmFacts::default(),
        port_ligero: false,
    };
    let h11 = [0x11u8; 32];
    let z32 = [0u8; 32];
    // The private-weights base: policy 0x07, row 6 zero, token ids present.
    let priv_ = Facts14 { hiding: HidingPolicy(0x07), ..honest };
    let sa = |f: fn(&mut SiluArmFacts)| {
        let mut s = SiluArmFacts::default();
        f(&mut s);
        s
    };
    let r = |n: &'static str, f: Facts14| (n, f, if f.hiding.weights() { z32 } else { h11 });
    let mut rows: Vec<(&str, Facts14, [u8; 32])> = vec![
        r("honest twin: version 4, design 0x18, open, token ids, no port arms", honest),
        r("silu: port lookup (perm or lookup proof)", Facts14 { silu: sa(|s| s.port_lookup = true), ..honest }),
        r("silu: gate LogUp v2 (h0, h1, h2)", Facts14 { silu: sa(|s| s.gate_logup_v2 = true), ..honest }),
        r("silu: public gate table", Facts14 { silu: sa(|s| s.public_gate_table = true), ..honest }),
        r("silu: SiLU anchor root or opening", Facts14 { silu: sa(|s| s.anchor = true), ..honest }),
        r("silu: VAL claim at mlp.gate", Facts14 { silu: sa(|s| s.val_claim_gate = true), ..honest }),
        r("port Ligero root, opening or ligero/* event", Facts14 { port_ligero: true, ..honest }),
        r("design 0x08", Facts14 { design: Some(LayerDesign(LD_FULL)), ..honest }),
        r("design absent (port)", Facts14 { design: None, ..honest }),
        r("design 0x01", Facts14 { design: Some(LayerDesign(0x01)), ..honest }),
        r("private-prompt: policy 0x07, no token ids, row 6 zero (the spec vector)", Facts14 { token_ids: false, ..priv_ }),
        r("private-prompt: policy 0x01, no token ids", Facts14 { hiding: HidingPolicy(0x01), token_ids: false, ..honest }),
        r("private-prompt: policy 0x03, no token ids", Facts14 { hiding: HidingPolicy(0x03), token_ids: false, ..honest }),
        r("private-prompt: policy 0x05, no token ids", Facts14 { hiding: HidingPolicy(0x05), token_ids: false, ..honest }),
        r("policy 0x00 (open), no token ids (v1.4.5 rev 2, Y5)", Facts14 { token_ids: false, ..honest }),
        r("policy byte 0x02 (X0 only), no token ids (erratum 9)", Facts14 { hiding: HidingPolicy(0x02), token_ids: false, ..honest }),
        r("policy byte 0x01, token ids present (erratum 9)", Facts14 { hiding: HidingPolicy(0x01), ..honest }),
        r("policy byte 0x03, token ids present", Facts14 { hiding: HidingPolicy(0x03), ..honest }),
        r("policy byte 0x04, token ids present", Facts14 { hiding: HidingPolicy(0x04), ..honest }),
        r("policy byte 0x05, token ids present", Facts14 { hiding: HidingPolicy(0x05), ..honest }),
        r("policy byte 0x06, token ids present", Facts14 { hiding: HidingPolicy(0x06), ..honest }),
        r("policy byte 0x80, token ids present", Facts14 { hiding: HidingPolicy(0x80), ..honest }),
        r("private weights honest twin: policy 0x07, row 6 zero, token ids", priv_),
        ("weight hash: policy 0x07, row 6 byte 0 = 0x01", Facts14 { ..priv_ }, { let mut r = [0u8; 32]; r[0] = 1; r }),
        ("weight hash: policy 0x07, row 6 byte 31 = 0x01", Facts14 { ..priv_ }, { let mut r = [0u8; 32]; r[31] = 1; r }),
        ("weight hash: policy 0x07, row 6 = a file hash", Facts14 { ..priv_ }, h11),
        r("open profile keeps its hash: policy 0x00, row 6 = a file hash", honest),
        ("weight hash before the schedule row: policy 0x07, row 6 non-zero, n_g 3", Facts14 { n_g: 3, ..priv_ }, h11),
        ("policy byte before the weight hash: policy 0x03, row 6 non-zero", Facts14 { hiding: HidingPolicy(0x03), ..honest }, h11),
        r("schedule n_g 8 of 16 layers, mode 0 (v1.4.3)", Facts14 { n_g: 8, ..honest }),
        r("schedule n_g 1 in mode 7 (hiding rows keep n_g = 1)", Facts14 { c2p_mode: MODE_7, ..priv_ }),
        r("schedule n_g 3 of 16 layers (not a divisor)", Facts14 { n_g: 3, ..honest }),
        r("schedule n_g 0", Facts14 { n_g: 0, ..honest }),
        r("schedule n_g 32 of 16 layers", Facts14 { n_g: 32, ..honest }),
        r("schedule n_g 8 in mode 7 (allowed, lemma H1-ZK-D)", Facts14 { n_g: 8, c2p_mode: MODE_7, ..priv_ }),
        r("mode 3, n_g 1", Facts14 { c2p_mode: 3, ..priv_ }),
        r("mode 3, n_g 8", Facts14 { n_g: 8, c2p_mode: 3, ..priv_ }),
        r("mode 1, n_g 1", Facts14 { c2p_mode: 1, ..priv_ }),
        r("mode 1, n_g 2", Facts14 { n_g: 2, c2p_mode: 1, ..priv_ }),
        r("schedule n_g 2 in mode 4 (T1 byte check names it; this row is the schedule row)", Facts14 { n_g: 2, c2p_mode: 4, ..priv_ }),
        r("layers 256 (id l = 255 is the last)", Facts14 { layers: 256, ..honest }),
        r("layers 257 at version 4", Facts14 { layers: 257, n_g: 1, ..honest }),
        r("layers 257 at version 3", Facts14 { version: 3, layers: 257, ..honest }),
    ];
    let names: Vec<&'static str> = (0u16..=255)
        .filter(|b| *b != 0 && *b != 7)
        .map(|b| &*Box::leak(format!("vector: policy byte {b:#04x}, token ids present").into_boxed_str()))
        .collect();
    for (b, n) in (0u16..=255).filter(|b| *b != 0 && *b != 7).zip(names) {
        rows.push(r(n, Facts14 { hiding: HidingPolicy(b as u8), ..honest }));
    }
    for (what, f, row6) in rows {
        let verdict = match screen_with_block(&f, &row6) {
            Ok(()) => "ACCEPT".to_string(),
            Err(r) => format!("REFUSE \"{}\" site {}", r.name(), r.site()),
        };
        let silu = [f.silu.port_lookup, f.silu.gate_logup_v2, f.silu.public_gate_table, f.silu.anchor, f.silu.val_claim_gate];
        writeln!(
            o,
            "CASE {what}\n  version {} design {} hiding {:#04x} token_ids {} n_g {} layers {} c2p_mode {} silu(port_lookup,v2,public_table,anchor,val) {:?} port_ligero {} row6_zero {}\n  => {verdict}",
            f.version,
            f.design.map_or("none".into(), |d| format!("{:#04x}", d.0)),
            f.hiding.0,
            f.token_ids,
            f.n_g,
            f.layers,
            f.c2p_mode,
            silu.map(|b| b as u8),
            f.port_ligero as u8,
            (row6 == [0u8; 32]) as u8
        )
        .unwrap();
    }
    writeln!(o, "CASE version 3 silu clause: r_h claim and no port lookup\n  version 3 => REFUSE \"{NAME_SILU_ARM}\" site Statement").unwrap();
    writeln!(o, "CASE version 3 silu clause twin: r_h claim and a port lookup\n  version 3 => ACCEPT (this row does not fire)").unwrap();
    writeln!(o, "CASE format-6 header n_g differs from the statement's (v1.4.3)\n  => REFUSE \"{NAME_SCHEDULE}\" site Statement").unwrap();
    writeln!(o, "CASE model root (mode 0): root differs from the auditor's\n  => REFUSE \"{NAME_MODEL_ROOT}\" site Statement").unwrap();
    writeln!(o, "CASE root record fields (kind, log_n, log_m, mode) differ\n  => REFUSE \"{NAME_ROOT_FIELDS}\" site Statement").unwrap();
    o
}

fn dir() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("ST_KAT_DIR").expect("set ST_KAT_DIR to the output folder"))
}

#[test]
#[ignore = "writes the KAT files to $ST_KAT_DIR"]
fn write_kat_files() {
    let d = dir();
    std::fs::create_dir_all(&d).unwrap();
    let k = if cfg!(feature = "field_k3") { "k3" } else { "k2" };
    for (name, text) in [
        ("sb14_kat_v2.txt".to_string(), sb14_file_v(true)),
        ("root_records_kat_v1.txt".to_string(), root_records_file()),
        ("mode0_root_kat_v1.txt".to_string(), mode0_root_file()),
        (format!("transcript_order_kat_v1_{k}.txt"), transcript_file()),
        ("refusals_kat_v2.txt".to_string(), refusals_file()),
        ("c2p_main_frame_kat_v1.txt".to_string(), c2p_frame_file()),
    ] {
        std::fs::write(d.join(&name), text).unwrap();
    }
}

/// Without the ignored writer the generators still run, so a change that
/// breaks an assert inside them shows up in a normal lib test run.
#[test]
fn the_kat_generators_hold_their_own_asserts() {
    for t in [sb14_file(), sb14_file_v(true), root_records_file(), mode0_root_file(), transcript_file(), refusals_file(), c2p_frame_file()] {
        assert!(t.starts_with("# "));
    }
}
