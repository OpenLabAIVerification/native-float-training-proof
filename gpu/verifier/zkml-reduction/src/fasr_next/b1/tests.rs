//! v1.4.4 tests of form B1 (statement version 4; RSND/p_b1_hpay.txt
//! rev 2 section 7). The toy prover is written here, in the same lane as
//! the verifier glue: a separate-author twin is owed. Slice only: the cast's
//! own `delta_t` terms are not in this DS.

use super::*;
use crate::fasr_next::field::{embed, gl3::Gl3};
use crate::fasr_next::fs::Blake3Chain;
use crate::fasr_next::site::{clear_reject, last_reject, mutate, set_b1_term_off};

type C = Gl3;
const N_C: usize = 2;
const N_B: usize = 3;
const N_H: usize = N_C + N_B;
/// Honest block fracs: F = 12 (blocks 2, 3, 6), F_lo = 10 (0, 1, 7).
const FB: [u32; 8] = [10, 10, 12, 12, 11, 11, 12, 10];

fn rnd(tag: u64, i: u64) -> C {
    let m = (tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xD1B5_4A32_D192_ED03)).rotate_left(17);
    embed::<C>((m % 1_000_003) as i128 + 2)
}

fn chain() -> Blake3Chain {
    Blake3Chain::new(b"b1-test", 0, C::FIELD_ID, &[0u8; 32])
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_b1_term_off(0);
    }
}

#[derive(Clone)]
struct Cols {
    oh: Vec<C>,
    w: Vec<C>,
    /// sig, v, t, l0, l1, l2, P_hi, P_lo, each 2^n_b values.
    blk: [Vec<C>; 8],
    f: u32,
    f_lo: u32,
}
const SIG: usize = 0;
const V: usize = 1;
const T: usize = 2;
const L0: usize = 3;
const PHI: usize = 6;
const PLO: usize = 7;

fn k224() -> C {
    embed::<C>(224)
}

/// Re-satisfy Z5 for block `b` with limbs `(l0, 0, 0)`.
fn fix_z5(c: &mut Cols, b: usize) {
    let (s, v, t) = (c.blk[SIG][b], c.blk[V][b], c.blk[T][b]);
    c.blk[L0][b] = (C::one() - s - s) * v - k224() * t - C::one();
    c.blk[L0 + 1][b] = C::zero();
    c.blk[L0 + 2][b] = C::zero();
}

fn honest() -> Cols {
    let nb = 1usize << N_B;
    let mut c = Cols {
        oh: vec![C::zero(); nb << N_C],
        w: vec![C::zero(); nb << N_C],
        blk: std::array::from_fn(|_| vec![C::zero(); nb]),
        f: 12,
        f_lo: 10,
    };
    for b in 0..nb {
        let star = b % 4;
        let neg = b % 2 == 1;
        let leg = 3 + 101 * b as i128;
        let top = 224 * (1i128 << FB[b]) + 1 + leg;
        for i in 0..4 {
            let m = if i == star { top } else { (3 * b + 5 * i + 1) as i128 };
            c.w[(b << N_C) + i] = embed::<C>(if neg { -m } else { m });
        }
        c.oh[(b << N_C) + star] = C::one();
        c.blk[SIG][b] = if neg { C::one() } else { C::zero() };
        c.blk[V][b] = c.w[(b << N_C) + star];
        c.blk[T][b] = pow2::<C>(FB[b]);
        fix_z5(&mut c, b);
        c.blk[L0][b] = embed::<C>(leg);
    }
    c.blk[PHI][2] = C::one();
    c.blk[PLO][0] = C::one();
    c
}

/// Which of the 11 terms the columns violate (plain checks, no challenge).
fn violated(c: &Cols) -> [bool; N_TERMS] {
    let nb = 1usize << N_B;
    let mut z = [false; N_TERMS];
    let (one, two) = (C::one(), embed::<C>(2));
    z[0] = c.oh.iter().any(|&x| x * (x - one) != C::zero());
    for b in 0..nb {
        let cells = (b << N_C)..((b + 1) << N_C);
        let s: C = c.oh[cells.clone()].iter().fold(C::zero(), |a, &x| a + x);
        let sw: C = cells.fold(C::zero(), |a, x| a + c.oh[x] * c.w[x]);
        z[1] |= s != one;
        z[2] |= sw != c.blk[V][b];
        let (sg, v, t) = (c.blk[SIG][b], c.blk[V][b], c.blk[T][b]);
        z[3] |= sg * (sg - one) != C::zero();
        let lim = c.blk[L0][b] + pow2::<C>(24) * c.blk[L0 + 1][b] + pow2::<C>(48) * c.blk[L0 + 2][b];
        z[4] |= (one - two * sg) * v - k224() * t - one != lim;
        z[5] |= c.blk[PHI][b] * (c.blk[PHI][b] - one) != C::zero();
        z[6] |= c.blk[PLO][b] * (c.blk[PLO][b] - one) != C::zero();
    }
    let sum = |col: &Vec<C>| col.iter().fold(C::zero(), |a, &x| a + x);
    let sumt = |col: &Vec<C>| (0..nb).fold(C::zero(), |a, b| a + col[b] * c.blk[T][b]);
    z[7] = sum(&c.blk[PHI]) != one;
    z[8] = sumt(&c.blk[PHI]) != pow2::<C>(c.f);
    z[9] = sum(&c.blk[PLO]) != one;
    z[10] = sumt(&c.blk[PLO]) != pow2::<C>(c.f_lo);
    z
}

fn set_blocks(col: &mut Vec<C>, ones: &[(usize, i128)]) {
    col.iter_mut().for_each(|x| *x = C::zero());
    for &(b, v) in ones {
        col[b] = embed::<C>(v);
    }
}

/// The cheat of term `i` (1 to 11): it violates that term and no other.
fn cheat(i: usize) -> Cols {
    let mut c = honest();
    let cell = |b: usize, k: usize| (b << N_C) + k;
    match i {
        1 => {
            // block 1: OH = 2 at its pointer, -1 at another cell, v follows
            let star = 1 % 4;
            let other = (star + 1) % 4;
            c.oh[cell(1, star)] = embed::<C>(2);
            c.oh[cell(1, other)] = embed::<C>(-1);
            c.blk[V][1] = embed::<C>(2) * c.w[cell(1, star)] - c.w[cell(1, other)];
            fix_z5(&mut c, 1);
        }
        2 => {
            // block 3: 2 ones, v is their sum
            let star = 3 % 4;
            let other = (star + 1) % 4;
            c.oh[cell(3, other)] = C::one();
            c.blk[V][3] = c.w[cell(3, star)] + c.w[cell(3, other)];
            fix_z5(&mut c, 3);
        }
        3 => {
            c.blk[V][4] += embed::<C>(7);
            fix_z5(&mut c, 4);
        }
        4 => {
            c.blk[SIG][5] = embed::<C>(2);
            fix_z5(&mut c, 5);
        }
        5 => c.blk[L0][6] += C::one(),
        6 => set_blocks(&mut c.blk[PHI], &[(2, 2), (3, -1)]),
        7 => set_blocks(&mut c.blk[PLO], &[(0, 2), (1, -1)]),
        8 => set_blocks(&mut c.blk[PHI], &[(4, 1), (5, 1)]),
        9 => set_blocks(&mut c.blk[PHI], &[(0, 1)]),
        10 => {
            c.f_lo = 11;
            set_blocks(&mut c.blk[PLO], &[(0, 1), (1, 1)]);
        }
        11 => set_blocks(&mut c.blk[PLO], &[(4, 1)]),
        _ => unreachable!(),
    }
    c
}

fn stmt(c: &Cols) -> B1Stmt<C> {
    B1Stmt { n_c: N_C, zeta: (0..N_H as u64).map(|j| rnd(7, j)).collect(), f: c.f, f_lo: c.f_lo }
}

fn eq_table(z: &[C]) -> Vec<C> {
    let mut t = vec![C::one()];
    for &zk in z {
        let mut n = Vec::with_capacity(t.len() * 2);
        n.extend(t.iter().map(|&x| x * (C::one() - zk)));
        n.extend(t.iter().map(|&x| x * zk));
        t = n;
    }
    t
}

/// Honest continuation: the true round values of the masked summand, the
/// claim of the statement (so a false term is sent on a false claim).
fn prove(c: &Cols, st: &B1Stmt<C>, ch: &mut Blake3Chain) -> B1DsProof<C> {
    let lam = squeeze_lambdas::<C, _>(ch);
    let cc = c_of::<C>(st.n_c).unwrap();
    let nb = 1usize << N_B;
    let ext = |col: &Vec<C>| -> Vec<C> { (0..nb << N_C).map(|x| col[x >> N_C]).collect() };
    let hi = eq_table(&st.zeta[N_C..]);
    let mut tabs: Vec<Vec<C>> = vec![eq_table(&st.zeta), (0..nb << N_C).map(|x| hi[x >> N_C]).collect()];
    tabs.push(c.oh.clone());
    tabs.push(c.w.clone());
    for col in &c.blk {
        tabs.push(ext(col));
    }
    let mut rounds = Vec::new();
    for _ in 0..N_H {
        let half = tabs[0].len() / 2;
        let mut msg = Vec::new();
        for x in [0u64, 2, 3] {
            let xe = embed::<C>(x as i128);
            let mut s = C::zero();
            for m in 0..half {
                let v: Vec<C> = tabs.iter().map(|t| t[2 * m] + xe * (t[2 * m + 1] - t[2 * m])).collect();
                s += summand(&lam, cc, v[0], v[1], &v[2..]);
            }
            msg.push(s);
        }
        absorb_ext(ch, SC_ROUND, &msg);
        let r = C::challenge(ch, SC_CH);
        for t in tabs.iter_mut() {
            *t = (0..half).map(|m| t[2 * m] + r * (t[2 * m + 1] - t[2 * m])).collect();
        }
        rounds.push(msg);
    }
    let finals: Vec<C> = tabs[2..].iter().map(|t| t[0]).collect();
    absorb_ext(ch, SC_FINALS, &finals);
    B1DsProof { rounds, finals }
}

fn verdict(c: &Cols) -> Result<(), Option<Site>> {
    let st = stmt(c);
    let pr = prove(c, &st, &mut chain());
    clear_reject();
    // the prover's last absorb is the verifier's: same transcript
    match verify_b1_ds(&st, &pr, &mut chain()) {
        Some(()) => Ok(()),
        None => Err(last_reject()),
    }
}

const NAMES: [&str; N_TERMS] = [
    "Z1 OH(OH - 1)",
    "Z2 sum of OH per block",
    "Z3 OH w = v",
    "Z4 sig boolean",
    "Z5 limbs",
    "Z6 P_hi boolean",
    "Z6 P_lo boolean",
    "S1 sum P_hi",
    "S2 sum P_hi t",
    "S3 sum P_lo",
    "S4 sum P_lo t",
];

#[test]
fn honest_twin_b1_ds_accepts_v144() {
    let c = honest();
    assert_eq!(violated(&c), [false; N_TERMS]);
    assert_eq!(verdict(&c), Ok(()));
}

#[test]
fn each_cheat_violates_exactly_its_term_v144() {
    for i in 1..=N_TERMS {
        let mut want = [false; N_TERMS];
        want[i - 1] = true;
        assert_eq!(violated(&cheat(i)), want, "cheat {i}: {}", NAMES[i - 1]);
    }
}

#[test]
fn each_b1_term_is_refused_at_cast_final_and_its_term_kill_accepts_v144() {
    let _r = Reset;
    for i in 1..=N_TERMS {
        let c = cheat(i);
        let name = NAMES[i - 1];
        let got = verdict(&c);
        println!(
            "FORGERY b1 term T{i} {name} v1.4.4 (k = 3): {} (expected: CastFinal)",
            match got {
                Err(Some(s)) => format!("REJECTED at Some({s:?})"),
                other => format!("NOT AT {other:?}"),
            }
        );
        assert_eq!(got, Err(Some(Site::CastFinal)), "term {i} {name}");
        // the whole site off would hide the 10 other terms: switch 1 term off
        set_b1_term_off(i as u8);
        let k = verdict(&c);
        set_b1_term_off(0);
        println!(
            "KILL b1 term T{i} {name} v1.4.4 (k = 3), CastFinal off (term T{i} only): {}",
            if k == Ok(()) { "ACCEPT" } else { "UNEXPECTED refusal" }
        );
        assert_eq!(k, Ok(()), "kill of term {i}");
        // another term off does not hide this cheat
        set_b1_term_off((i % N_TERMS + 1) as u8);
        assert_eq!(verdict(&c), Err(Some(Site::CastFinal)), "term {i} with term {} off", i % N_TERMS + 1);
        set_b1_term_off(0);
    }
}

#[test]
fn the_whole_cast_final_off_accepts_every_cheat_v144() {
    let _k = mutate(Site::CastFinal);
    for i in 1..=N_TERMS {
        assert_eq!(verdict(&cheat(i)), Ok(()), "term {i}");
    }
}

#[test]
fn hfrac_range_screens_name_each_refusal_and_the_honest_edges_accept_v144() {
    let cases = [
        (10, 10, Ok(())),
        (10, 10 + 18, Ok(())),
        (10, 10 + 19, Err(Some(Site::MlpHSpread))),
        (10, 53, Err(Some(Site::MlpHSpread))),
        (9, 12, Err(Some(Site::MlpHBlockFrac))),
        (10, 54, Err(Some(Site::MlpHFracF))),
        (10, 9, Err(Some(Site::MlpHFracF))),
        (20, 15, Err(Some(Site::MlpHFracOrder))),
        (53, 10, Err(Some(Site::MlpHFracOrder))),
    ];
    for (f_lo, f, want) in cases {
        clear_reject();
        let got = match screen_hfrac_range(f_lo, f) {
            Some(()) => Ok(()),
            None => Err(last_reject()),
        };
        println!(
            "FORGERY b1 screen F_lo {f_lo} F {f} v1.4.4 (k = 3): {}",
            match got {
                Err(Some(s)) => format!("REJECTED at Some({s:?}) (screen)"),
                _ => "accepted".to_string(),
            }
        );
        assert_eq!(got, want, "F_lo {f_lo} F {f}");
    }
    // order site off: the spread screen refuses the inverted range (2nd defence)
    let _k = mutate(Site::MlpHFracOrder);
    clear_reject();
    assert_eq!(screen_hfrac_range(20, 15), None);
    assert_eq!(last_reject(), Some(Site::MlpHSpread));
    // both sites off: the inverted range passes the screen (kill)
    let _s = mutate(Site::MlpHSpread);
    assert_eq!(screen_hfrac_range(20, 15), Some(()));
}

#[test]
fn an_inverted_range_is_refused_before_any_ds_event_v144() {
    let mut c = honest();
    c.f_lo = 13; // above F = 12, in [10, 53]
    let st = stmt(&c);
    let pr = prove(&c, &st, &mut chain());
    clear_reject();
    assert!(verify_b1_ds(&st, &pr, &mut chain()).is_none());
    assert_eq!(last_reject(), Some(Site::MlpHFracOrder));
}

#[test]
fn mlp_out_wrap_line_boundary_is_exact_m_fs3() {
    // 448 * 2^(9 + d) * a < p - (2^62 - 1): equal refused, one less accepted.
    assert_eq!(WRAP_LINE, 0xFFFF_FFFF_0000_0001u128 - (1u128 << 62) + 1);
    let d = 16u32;
    let unit = 448u128 << (9 + d);
    let a_ok = ((WRAP_LINE - 1) / unit) as u64;
    assert!(unit * (a_ok as u128) < WRAP_LINE);
    assert!(mlp_out_sum_below_wrap(d, a_ok));
    // a_ok is the largest accepted: unit * (a_ok + 1) is at or above the line
    assert!(unit * (a_ok as u128 + 1) >= WRAP_LINE);
    assert!(!mlp_out_sum_below_wrap(d, a_ok + 1));
    // the product equal to the line is refused (the strict `<`)
    assert!(!below_wrap_line(WRAP_LINE) && below_wrap_line(WRAP_LINE - 1));
    // refusal lines of M-FS4: A_cap 2^27: 18 accepted, 19 refused; 2^28: 17 / 18
    assert!(mlp_out_sum_below_wrap(18, 1 << 27) && !mlp_out_sum_below_wrap(19, 1 << 27));
    assert!(mlp_out_sum_below_wrap(17, 1 << 28) && !mlp_out_sum_below_wrap(18, 1 << 28));
    // overflow reads as refused
    assert!(!mlp_out_sum_below_wrap(120, u64::MAX));
    assert!(!mlp_out_sum_below_wrap(0, u64::MAX));
    // 9 + delta past u32 reads as refused, never as a small shift
    assert!(!mlp_out_sum_below_wrap(u32::MAX, 1));
}

#[test]
fn hostile_a_cap_at_delta_16_is_refused_by_name_and_honest_accepted() {
    clear_reject();
    assert_eq!(screen_hfrac_range_cap(10, 26, A_CAP_B1), Some(()));
    assert_eq!(screen_hfrac_range_cap(10, 26, 1 << 40), None);
    assert_eq!(last_reject(), Some(Site::MlpHSpread));
    // site off: the hostile registration passes (kill)
    let _k = mutate(Site::MlpHSpread);
    assert_eq!(screen_hfrac_range_cap(10, 26, 1 << 40), Some(()));
}
