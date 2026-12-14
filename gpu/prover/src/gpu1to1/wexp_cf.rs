//! CPU model of a8_wexp_cf_kernel: public prefix lengths and the select scans.
#![allow(dead_code)]

/// Most digits and table entries the kernel takes.
pub(crate) const MAX_DIGITS: usize = 16;
pub(crate) const MAX_TAB: usize = 2048;
/// Entries per group of the grouped scan.
pub(crate) const G: usize = 16;

/// Per digit: 1 + the last nonzero index (0 for a zero row). None: no fit.
pub(crate) fn prefix_lens(flat: &[u64], nd: u32, db: u32) -> Option<[u32; MAX_DIGITS]> {
    let nd = nd as usize;
    if nd == 0 || nd > MAX_DIGITS || db == 0 || db > 11 {
        return None;
    }
    let w = 1usize << db;
    if flat.len() != nd * w || flat.len() > MAX_TAB {
        return None;
    }
    let mut l = [0u32; MAX_DIGITS];
    for j in 0..nd {
        let t = &flat[j * w..(j + 1) * w];
        l[j] = t.iter().rposition(|&e| e != 0).map_or(0, |i| i as u32 + 1);
    }
    Some(l)
}

/// The public host check of every entry: it fits in 32 bits.
pub(crate) fn entries_fit_u32(flat: &[u64]) -> bool {
    flat.iter().all(|&e| e >> 32 == 0)
}

/// The first reason the kernel cannot take this table; None when it can.
pub(crate) fn cf_refusal(flat: &[u64], nd: u32, db: u32) -> Option<&'static str> {
    if nd != 4 && nd != 8 {
        Some("a8: wide-exp cf digit count")
    } else if !(4..=11).contains(&db) {
        Some("a8: wide-exp cf digit width")
    } else if flat.len() != (nd as usize) << db || flat.len() > MAX_TAB {
        Some("a8: wide-exp cf table size")
    } else if !entries_fit_u32(flat) {
        Some("a8: wide-exp cf entry width")
    } else {
        None
    }
}

/// The entry of 1 digit row at `d`, by a mask select over the public prefix.
pub(crate) fn scan_entry(t: &[u64], len: u32, d: u64) -> u64 {
    let mut e = 0u64;
    for k in 0..len as u64 {
        let x = k ^ d;
        let ne = 0u64.wrapping_sub((x | 0u64.wrapping_sub(x)) >> 63);
        e |= t[k as usize] & !ne;
    }
    e
}

/// The grouped scan; `skip` (a control) drops the last group.
pub(crate) fn grouped_entry(t: &[u64], len: u32, d: u64, skip: bool) -> u64 {
    let dg = (d >> 4) as u32;
    let dl = (d & 15) as u32;
    let mut ng = (len as usize).div_ceil(G);
    if skip && ng > 0 {
        ng -= 1;
    }
    let mut acc = [0u64; G];
    for g in 0..ng {
        let x = dg ^ g as u32;
        let ne = ((x | 0u32.wrapping_sub(x)) as i32 >> 31) as u32;
        let eq = !ne;
        let m = ((eq as u64) << 32) | eq as u64;
        for l in 0..G {
            acc[l] |= t[g * G + l] & m;
        }
    }
    for b in (0..4).rev() {
        let mk = 0u64.wrapping_sub(((dl >> b) & 1) as u64);
        for l in 0..(1usize << b) {
            acc[l] ^= (acc[l] ^ acc[l + (1 << b)]) & mk;
        }
    }
    acc[0]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sel {
    Gather,
    Scan,
    Grouped,
    GroupedSkip,
}

/// The digit chain: the table read (host form), the scan, or the grouped scan.
pub(crate) fn chain(flat: &[u64], lens: &[u32; MAX_DIGITS], db: u32, nd: u32, shift: u32, delta: u64, sel: Sel) -> u64 {
    let w = 1usize << db;
    let mask = (1u64 << db) - 1;
    let mut acc = 1u128 << shift;
    for j in 0..nd as usize {
        let sh = j as u32 * db;
        let d = if sh >= 64 { 0 } else { (delta >> sh) & mask };
        let t = &flat[j * w..(j + 1) * w];
        let e = match sel {
            Sel::Gather => t[d as usize],
            Sel::Scan => scan_entry(t, lens[j], d),
            Sel::Grouped | Sel::GroupedSkip if lens[j] <= 4 => scan_entry(t, lens[j], d),
            Sel::Grouped => grouped_entry(t, lens[j], d, false),
            Sel::GroupedSkip => grouped_entry(t, lens[j], d, true),
        };
        acc = acc.wrapping_mul(e as u128) >> shift;
    }
    acc as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_verifier::profile::Profile;

    const DB: u32 = 8;
    const ND: u32 = 8;
    const SHIFT: u32 = 20;
    const NAME: &str = "ZKML_1TO1_A8_WEXP_CF";

    /// A table of the public shape: 3 dense rows, 2 entries, then 1 entry.
    fn table() -> Vec<u64> {
        let mut t = vec![0u64; 8 * 256];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for j in 0..3 {
            for d in 0..256 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                t[j * 256 + d] = (1 << 20) - (s >> 48);
            }
        }
        t[3 * 256] = 1 << 20;
        t[3 * 256 + 1] = (1 << 20) - 77;
        for j in 4..8 {
            t[j * 256] = 1 << 20;
        }
        t
    }

    fn deltas() -> Vec<u64> {
        let mut v = vec![0, 1, 255, 256, 1 << 24, (1 << 24) + 5, 2 << 24, 255 << 24, 1 << 32, u64::MAX];
        let mut s = 7u64;
        for i in 0..4096u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v.push(if i % 2 == 0 { s >> 39 } else { s });
        }
        v
    }

    #[test]
    fn wexp_cf_scan_equals_gather_with_control() {
        let t = table();
        let l = prefix_lens(&t, ND, DB).expect("fit");
        assert_eq!(&l[..8], &[256, 256, 256, 2, 1, 1, 1, 1]);
        let ds = deltas();
        let mut n = 0usize;
        let mut nonzero = 0usize;
        for &d in &ds {
            let g = chain(&t, &l, DB, ND, SHIFT, d, Sel::Gather);
            assert_eq!(chain(&t, &l, DB, ND, SHIFT, d, Sel::Scan), g, "scan delta {d:#x}");
            assert_eq!(chain(&t, &l, DB, ND, SHIFT, d, Sel::Grouped), g, "grouped delta {d:#x}");
            n += 1;
            nonzero += usize::from(g != 0);
        }
        assert!(n > 4000 && nonzero > 1000, "the case set ran: {n} {nonzero}");
        // Control 1: a short prefix must change an output.
        let mut bad = l;
        bad[3] = 1;
        for sel in [Sel::Scan, Sel::Grouped] {
            let miss = ds.iter().filter(|&&d| chain(&t, &bad, DB, ND, SHIFT, d, sel) != chain(&t, &l, DB, ND, SHIFT, d, Sel::Gather));
            assert!(miss.count() > 0, "the short-prefix mutant must differ ({sel:?})");
        }
        // Control 2: a dropped last group must change an output.
        let skip = ds.iter().filter(|&&d| chain(&t, &l, DB, ND, SHIFT, d, Sel::GroupedSkip) != chain(&t, &l, DB, ND, SHIFT, d, Sel::Gather));
        assert!(skip.count() > 0, "the dropped-group mutant must differ");
    }

    #[test]
    fn wexp_cf_grouped_entry_reads_every_lane_of_every_group() {
        let t: Vec<u64> = (0..256u64).map(|k| 0x8000_0000 + k * 7919 + 1).collect();
        for d in 0..256u64 {
            assert_eq!(grouped_entry(&t, 256, d, false), t[d as usize], "d {d}");
            assert_eq!(scan_entry(&t, 256, d), t[d as usize], "d {d}");
        }
        // A prefix of 40 entries is 3 groups; entries 40 to 47 are 0.
        let mut u = t.clone();
        u[40..].iter_mut().for_each(|e| *e = 0);
        for d in 0..256u64 {
            let want = if d < 40 { u[d as usize] } else { 0 };
            assert_eq!(grouped_entry(&u, 40, d, false), want, "len 40, d {d}");
        }
        assert_ne!(grouped_entry(&t, 256, 255, true), t[255], "the dropped-group control");
    }

    #[test]
    fn wexp_cf_prefix_refuses_a_table_that_does_not_fit() {
        assert!(prefix_lens(&[1u64; 4096], 16, 8).is_none());
        assert!(prefix_lens(&[1u64; 256], 2, 8).is_none());
        assert!(prefix_lens(&[1u64; 512], 0, 8).is_none());
        assert_eq!(prefix_lens(&[0u64; 512], 2, 8).expect("fit")[..2], [0, 0]);
    }

    #[test]
    fn wexp_cf_refusal_names_each_reason_and_passes_the_real_shape() {
        let t = table();
        assert_eq!(cf_refusal(&t, 8, 8), None);
        let mut wide = t.clone();
        wide[5] = 1 << 32;
        assert_eq!(cf_refusal(&wide, 8, 8), Some("a8: wide-exp cf entry width"));
        assert_eq!(cf_refusal(&t[..5 * 256], 5, 8), Some("a8: wide-exp cf digit count"));
        assert_eq!(cf_refusal(&t[..8 * 8], 8, 3), Some("a8: wide-exp cf digit width"));
        assert_eq!(cf_refusal(&t[..7 * 256], 8, 8), Some("a8: wide-exp cf table size"));
        assert_eq!(cf_refusal(&vec![1u64; 16 * 256], 16, 8), Some("a8: wide-exp cf digit count"));
    }

    /// Open runs the flag; a private profile runs it only through its LIFTED row, else it refuses by name.
    #[test]
    fn wexp_cf_flag_is_refused_by_name_under_private_profiles_unless_lifted() {
        use crate::v4_route::{flag_open_only_at, private_lift_ok_at, LIFTED};
        assert_eq!(flag_open_only_at(NAME, true, Profile::Open), Ok(true));
        let rest: Vec<_> = LIFTED.iter().copied().filter(|r| r.0 != NAME).collect();
        for p in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            let lifted = LIFTED.iter().any(|r| r.0 == NAME);
            if lifted {
                assert_eq!(flag_open_only_at(NAME, true, p), Ok(true), "lifted under {}", p.name());
            }
            let e = private_lift_ok_at(NAME, p, &rest).expect_err("a set flag is refused without its row");
            assert!(e.contains(p.name()), "{e}");
            assert_eq!(flag_open_only_at(NAME, false, p), Ok(false));
        }
    }

    /// The flag is read at 2 sites (the call, and the private gate), through `flag_open_only`, never raw.
    #[test]
    fn wexp_cf_flag_has_two_guarded_read_sites() {
        let src = include_str!("a8.rs");
        let guarded = format!("flag_open_only(\"{NAME}\")");
        assert_eq!(src.matches(&guarded).count(), 2, "2 guarded reads in a8.rs");
        assert_eq!(src.matches(NAME).count(), 2, "the name appears only at the guarded reads");
    }

    /// Call sites of the named abort in a source text: not comments, not its definition.
    fn abort_calls(text: &str) -> usize {
        let def = "fn hiding_abort(";
        text.lines().filter(|l| !l.trim_start().starts_with("//") && !l.contains(def)).map(|l| l.matches("hiding_abort(").count()).sum()
    }

    /// The k0 panic scan exempts mod.rs, where the named abort lives: its call sites stay at 1 (a8.rs).
    #[test]
    fn hiding_abort_has_one_call_site() {
        let planted = "    super::hiding_abort(\"a\", \"b\");\n    // hiding_abort(\"c\", \"d\");\n    pub(crate) fn hiding_abort(site: &str) -> ! {\n";
        assert_eq!(abort_calls(planted), 1, "the control counts a call, not a comment or the definition");
        assert_eq!(abort_calls(&format!("{planted}{planted}")), 2, "a second call raises the count");
        fn walk(d: &std::path::Path, n: &mut usize) {
            for e in std::fs::read_dir(d).expect("read dir").flatten() {
                let p = e.path();
                if p.is_dir() {
                    if p.file_name().is_some_and(|f| f != "tests") {
                        walk(&p, n);
                    }
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("wexp_cf.rs") {
                    *n += abort_calls(&std::fs::read_to_string(&p).unwrap_or_default());
                }
            }
        }
        let mut n = 0;
        walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1"), &mut n);
        assert_eq!(n, 1, "call sites of gpu1to1::hiding_abort outside tests");
    }
}
