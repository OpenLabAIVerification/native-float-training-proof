#![cfg(test)]
//! Second-author tests of the refusal and scrub path of the cast witness twin (item LIFTP2-P2A; credit: Deepak Buddha).
//! Written from the page `experiments/wp/S2/LIFTP2/brief_second_author.txt` (the spec S1 to S5 and the interface), before reading
//! `src/gpu1to1/p2dev.rs`, its test hooks or the code author's tests. Device tests: they need a GPU, `cuda_kernels` and `field_k3`.
//!
//! What is tested, through `p2dev::build_casts` (the layer entry) under the profile switch of the test thread:
//!   S5  an honest input is never refused, under any of the 4 profiles;
//!   S2  under OPEN a refused cast falls back to the host columns (`held` false for it, the others held), the build returns Ok;
//!   S3  under each of the 3 other profiles a refused cast aborts the build: Err, with a text that is the same for every refused
//!       input (2 refusal-word kinds, a cast at index 0 and a later one, a saturable and a non-saturable cast, 2 layer numbers) and
//!       holds the profile name; the texts of the 3 profiles differ only by that name;
//!   S4  on the abort path every engine block of the call is zeroed before it is freed (the `scrub_test` probe: blocks, bytes, nonzero
//!       blocks), with a canary run that skips the zeroing and must read nonzero blocks (the check can fail).
//! Not covered (said so): the twin witness columns of s2a1 (`DevWitness`) are not engine blocks and the probe does not see them.

use crate::gpu1to1::ak3::scrub_test;
use crate::gpu1to1::p2dev::build_casts;
use zkml_reduction::fasr_next::cast_exact::*;
use zkml_reduction::fasr_next::cast_table::fp8_t;
use zkml_reduction::fasr_next::field::embed_i128;
use zkml_reduction::fasr_next::harness::CastWitness;
use zkml_reduction::privacy_profile::ProfileOverride;
use zkml_verifier::fasr_next::*;
use zkml_verifier::profile::Profile;

const RT: u32 = 24;
const PRIVATE: [Profile; 3] = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];
const ALL: [Profile; 4] = [Profile::Open, Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];

fn q(f: u32, sat: u8) -> CastQuantizer {
    CastQuantizer { ty: TYPE_FP8, grid: GRID_OCP448, tie: TIE_EVEN, zero: ZERO_Z1, f, saturable: sat }
}

fn inst(kind: u8, qz: CastQuantizer, w_mode: u8, n: u32) -> CastInst {
    CastInst::new(CastParams { kind, instance: 0, q: qz, wide_frac: qz.f + 2, w_mode, n_vars: n }).expect("statement")
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

/// A witness from integers; the codes are the table's own (the twin reads only `w`; `codes` is read for a cast that is not held).
fn wit(i: &CastInst, ws: &[i128]) -> CastWitness {
    let n = 1usize << i.n();
    assert_eq!(ws.len(), n);
    let codes: Vec<usize> = ws.iter().map(|&w| i.table.codes_of(w).first().copied().unwrap_or(0x7F)).collect();
    CastWitness { w: ws.iter().map(|&w| embed_i128(w)).collect(), codes, leg_codes: None }
}

/// 3 casts of 2^10 elements: [0] fp8 saturable committed (N1_WIDE), [1] fp8 non-saturable virtual (X2), [2] bf16 virtual (X3).
fn casts() -> Vec<CastInst> {
    vec![
        inst(cast_kind::N1_WIDE, q(22, 1), WMODE_COMMITTED, 10),
        inst(cast_kind::X2, q(22, 0), WMODE_VIRTUAL, 10),
        inst(
            cast_kind::X3,
            CastQuantizer { ty: TYPE_BF16, grid: GRID_PIERRE_BF16, tie: TIE_AWAY, zero: ZERO_Z1, f: 26, saturable: 0 },
            WMODE_VIRTUAL,
            10,
        ),
    ]
}

/// A value outside every fiber of the cast: past 2^62 above the top for a saturable code, above the top otherwise.
fn out_of_fiber(i: &CastInst, high: bool) -> i128 {
    let top = fp8_t(&i.p.q) as i128;
    let v = if i.sat() { top + (1i128 << 62) + 7 } else { top + 1 };
    if high { v } else { -v }
}

/// An honest witness per cast; `bad` = (cast index, element index, high side) plants an out-of-fiber value.
fn witnesses(cs: &[CastInst], seed: u64, bad: &[(usize, usize, bool)]) -> Vec<CastWitness> {
    let mut g = Lcg(seed);
    cs.iter()
        .enumerate()
        .map(|(k, i)| {
            let n = 1usize << i.n();
            let mut ws: Vec<i128> = (0..n).map(|_| (g.next() % (1 << 20)) as i128 - (1 << 19)).collect();
            for &(c, x, high) in bad {
                if c == k {
                    ws[x] = out_of_fiber(i, high);
                }
            }
            wit(i, &ws)
        })
        .collect()
}

fn layer_of(cs: &[CastInst], layer: u16) -> LayerStmt {
    LayerStmt { layer, rt: RT, policy: 0, casts: cs.to_vec(), reqs: Vec::new(), exp: None, c2p: true, version: 4 }
}

/// 1 call of the layer entry under profile `p`.
fn call(p: Profile, cs: &[CastInst], layer: u16, wits: &[CastWitness]) -> Result<Option<crate::gpu1to1::p2dev::DevCasts>, String> {
    let _g = ProfileOverride::on(p);
    let st = layer_of(cs, layer);
    let (map, log_n, _) = zkml_reduction::skel::full::c2p_main(&st);
    build_casts(&st, wits, &map, log_n, 4, true)
}

#[test]
fn sa_s5_an_honest_input_is_never_refused_under_any_profile() {
    let cs = casts();
    let wits = witnesses(&cs, 0x5A_0001, &[]);
    for p in ALL {
        let dc = call(p, &cs, 3, &wits).unwrap_or_else(|e| panic!("SA_FAIL s5: an honest input was refused under {}: {e}", p.name()));
        let dc = dc.unwrap_or_else(|| panic!("SA_FAIL s5: no holder for an honest input under {}", p.name()));
        assert_eq!(dc.held, vec![true; cs.len()], "SA_FAIL s5: under {} an honest cast was not held", p.name());
        println!("SA_S5 profile={} casts={} all_held=1", p.name(), cs.len());
    }
}

#[test]
fn sa_s2_open_profile_falls_back_to_the_host_columns_for_a_refused_cast() {
    let cs = casts();
    // The refused cast is index 0 (saturable) or 1 (non-saturable), on the high side, or on the low side.
    for (bad_cast, high) in [(0usize, true), (0, false), (1, true), (1, false)] {
        let wits = witnesses(&cs, 0x5A_0002 + bad_cast as u64, &[(bad_cast, 17, high)]);
        let dc = call(Profile::Open, &cs, 3, &wits)
            .unwrap_or_else(|e| panic!("SA_FAIL s2: under OPEN the build aborted for cast {bad_cast} high={high}: {e}"))
            .unwrap_or_else(|| panic!("SA_FAIL s2: under OPEN the build gave no holder for cast {bad_cast}"));
        let want: Vec<bool> = (0..cs.len()).map(|k| k != bad_cast).collect();
        assert_eq!(dc.held, want, "SA_FAIL s2: held flags for a refused cast {bad_cast} high={high}");
        println!("SA_S2 cast={bad_cast} high={high} held={:?}", dc.held);
    }
}

/// A text that holds no hex or decimal or binary rendering of a refusal word, no `bit`, and no digit but the `2` of `p2dev`/`P2GPU`
/// (written after reading p2dev.rs: the fixed text has no other digit).
fn no_word_in_text(t: &str, profile: &str) {
    assert!(!t.contains("0x") && !t.to_lowercase().contains("bit"), "SA_FAIL s3: the text holds a bit or a hex word: {t:?}");
    let d: Vec<char> = t.replace(profile, "").chars().filter(|c| c.is_ascii_digit()).collect();
    assert!(d.iter().all(|&c| c == '2'), "SA_FAIL s3: the text holds a digit that is not the 2 of p2dev: {t:?}");
}

/// The texts of every refused input under profile `p`: 2 refusal-word kinds (above the top, below the bottom, and both at once), a cast at
/// index 0 and a later one, saturable and non-saturable, 2 layer numbers, 2 element positions.
fn refusal_texts(p: Profile) -> Vec<(String, String)> {
    let cs = casts();
    let mut out = Vec::new();
    let plans: Vec<(&str, Vec<(usize, usize, bool)>)> = vec![
        ("c0_high_x3", vec![(0, 3, true)]),
        ("c0_low_x900", vec![(0, 900, false)]),
        ("c0_both", vec![(0, 5, true), (0, 6, false)]),
        ("c1_high_x0", vec![(1, 0, true)]),
        ("c1_low_x1023", vec![(1, 1023, false)]),
        ("c1_both", vec![(1, 11, true), (1, 12, false)]),
        ("c0_and_c1", vec![(0, 9, true), (1, 9, false)]),
    ];
    for (name, bad) in plans {
        for layer in [3u16, 11] {
            let wits = witnesses(&cs, 0x5A_0003 + layer as u64, &bad);
            match call(p, &cs, layer, &wits) {
                Err(e) => out.push((format!("{name}@layer{layer}"), e)),
                Ok(_) => panic!("SA_FAIL s3: under {} the refused input {name} at layer {layer} did not abort the build", p.name()),
            }
        }
    }
    out
}

#[test]
fn sa_s3_every_other_profile_aborts_a_refused_cast_with_one_fixed_text() {
    let mut per_profile: Vec<(Profile, String)> = Vec::new();
    for p in PRIVATE {
        let texts = refusal_texts(p);
        assert!(texts.len() >= 14, "SA_FAIL s3: only {} refused inputs ran", texts.len());
        let first = texts[0].1.clone();
        for (name, t) in &texts {
            assert_eq!(*t, first, "SA_FAIL s3: under {} the text of {name} differs from the text of {}: {t:?} against {first:?}", p.name(), texts[0].0);
        }
        assert!(first.contains(p.name()), "SA_FAIL s3: the text under {} does not hold the profile name: {first:?}", p.name());
        no_word_in_text(&first, p.name());
        println!("SA_S3 profile={} inputs={} text_bytes={} byte_equal=1", p.name(), texts.len(), first.len());
        per_profile.push((p, first));
    }
    // The 3 texts differ only by the profile name (longest name first: private-prompt-open holds private-prompt).
    let generic: Vec<String> = per_profile
        .iter()
        .map(|(p, t)| t.replace(p.name(), "<PROFILE>"))
        .collect();
    assert!(generic.iter().all(|g| *g == generic[0]), "SA_FAIL s3: the texts differ by more than the profile name: {generic:?}");
    assert!(generic[0].contains("<PROFILE>"));
    println!("SA_S3 fixed_text_plus_profile_name=1");
}

#[test]
fn sa_s4_the_abort_path_zeroes_every_engine_block_before_it_is_freed_and_the_canary_fails() {
    let cs = casts();
    let wits = witnesses(&cs, 0x5A_0004, &[(1, 21, true)]);
    for p in PRIVATE {
        // The honest run of the check: zeroing on.
        scrub_test::start(false);
        let r = call(p, &cs, 3, &wits);
        let (blocks, bytes, dirty) = scrub_test::stop();
        assert!(r.is_err(), "SA_FAIL s4: the refused input did not abort under {}", p.name());
        assert!(blocks > 0 && bytes > 0, "SA_FAIL s4 under {}: the probe saw {blocks} blocks and {bytes} bytes (a probe that sees nothing proves nothing)", p.name());
        assert_eq!(dirty, 0, "SA_FAIL s4 under {}: {dirty} of {blocks} engine blocks held a nonzero word when freed on the abort path", p.name());
        // Every block of the call must have been freed (a leaked block is never zeroed and never seen by the probe): the cells arena
        // (2^log_n words) and the `M_R` counts (2^(RT+1) words) are made by every call (written after reading p2dev.rs).
        let st = layer_of(&cs, 3);
        let (_, log_n, _) = zkml_reduction::skel::full::c2p_main(&st);
        let least = (8u64 << log_n) + (8u64 << (RT + 1));
        assert!(bytes >= least, "SA_FAIL s4 under {}: only {bytes} bytes were freed on the abort path, the arena and the M_R counts alone are {least}", p.name());
        // The canary: the zeroing skipped. The same check must now read nonzero blocks.
        scrub_test::start(true);
        let r2 = call(p, &cs, 3, &wits);
        let (blocks2, _bytes2, dirty2) = scrub_test::stop();
        assert!(r2.is_err(), "SA_FAIL s4: the canary run did not abort under {}", p.name());
        assert!(blocks2 > 0 && dirty2 > 0, "SA_FAIL s4 canary under {}: with the zeroing skipped the check read {dirty2} nonzero of {blocks2} blocks (it must fail)", p.name());
        println!("SA_S4 profile={} blocks={blocks} bytes={bytes} nonzero={dirty} canary_blocks={blocks2} canary_nonzero={dirty2}", p.name());
    }
}

#[test]
fn sa_s4_the_open_fallback_and_the_honest_path_keep_a_working_probe() {
    // A control that the probe is on the path: an honest build under a private profile frees blocks too (no abort), and the open
    // fallback frees what the refused cast made. Both only count; the abort path's zeroing is judged in the S4 test above.
    let cs = casts();
    scrub_test::start(false);
    let ok = call(Profile::PrivateWeights, &cs, 3, &witnesses(&cs, 0x5A_0005, &[]));
    let (b_ok, _, _) = scrub_test::stop();
    assert!(ok.is_ok());
    scrub_test::start(false);
    let open = call(Profile::Open, &cs, 3, &witnesses(&cs, 0x5A_0006, &[(0, 4, true)]));
    let (b_open, _, _) = scrub_test::stop();
    assert!(open.is_ok());
    println!("SA_S4_CONTROL honest_private_blocks={b_ok} open_fallback_blocks={b_open}");
}

// ---- written AFTER reading p2dev.rs (tests 6 and 7): the decision functions, with the refusal words the kernel can set ----

#[test]
fn sa_s3_the_refusal_decision_gives_one_text_for_every_refusal_word() {
    use crate::gpu1to1::p2dev::{fallback_ok_at, on_refusal, stashed_refusal_at};
    // The kernel's words: 0x8 (a limb >= p, unreachable through field elements), 0x10 (in no fiber), their sum, and others.
    let words: [u32; 7] = [0x8, 0x10, 0x18, 0x1, 0x4, 0x1f, 0xffff_ffff];
    assert!(fallback_ok_at(Profile::Open).is_ok());
    {
        let _g = ProfileOverride::on(Profile::Open);
        for w in words {
            assert!(on_refusal(w).is_ok(), "SA_FAIL s3: under OPEN the refusal word {w:#x} did not fall back");
        }
    }
    let mut texts = Vec::new();
    for p in PRIVATE {
        let t = fallback_ok_at(p).expect_err("a private profile must refuse a fallback");
        no_word_in_text(&t, p.name());
        let _g = ProfileOverride::on(p);
        for w in words {
            let e = on_refusal(w).expect_err("a private profile must abort a refusal");
            assert_eq!(e, t, "SA_FAIL s3: under {} the text of word {w:#x} differs from the fixed text: {e:?} against {t:?}", p.name());
            for (layer, i) in [(0u16, 0usize), (3, 1), (255, 17)] {
                let s = stashed_refusal_at(p, layer, i, w);
                assert_eq!(s, t, "SA_FAIL s3: under {} the stashed refusal text carries the layer, the cast or the word: {s:?}", p.name());
            }
        }
        texts.push((p, t));
    }
    // Under OPEN the stashed refusal is still an Err (no host columns exist): it may name the layer and cast (public), never a value.
    let o = stashed_refusal_at(Profile::Open, 3, 1, 0x10);
    assert!(!o.contains("private"), "SA_FAIL s3: the open stashed text names a private profile: {o:?}");
    println!("SA_S3_UNIT words={} profiles={} texts_equal=1 open_ok=1", words.len(), texts.len());
}
