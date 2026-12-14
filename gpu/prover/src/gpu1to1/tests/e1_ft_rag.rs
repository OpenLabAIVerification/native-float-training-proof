//! Ragged top levels A and B of 1 FT stack (P-FTB R-T2, R-T3) on the device: `cuda/e1ft/ft_ragged.cu`
//! against the separate-author reference of experiments/wp/S2/RPCS/kat_ragged (RRAG). The sent
//! values (form (a): t(0), t(2), .., t(1) derived) and the 3 masked children per level are compared
//! word for word. `RRAG_KAT_DIR` names the KAT directory (a missing one fails the test).

use crate::gpu1to1::ak3::Eng;
use std::collections::BTreeMap;
use std::ffi::c_void;

type E3 = [u64; 3];
const P: u64 = 0xFFFF_FFFF_0000_0001;

unsafe extern "C" {
    fn zkml_e1ft_rag_init(lv: u32, k: u32, t: u32, roots: *const u64, cd: *const u64, st: *mut u64, s: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn zkml_e1ft_rag_round(
        lv: u32,
        k: u32,
        i: u32,
        mask: *const u64,
        mask_a: *const u64,
        st: *mut u64,
        z: *const u64,
        lam: *const u64,
        r: *const u64,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    fn zkml_e1ft_rag_scrub(st: *mut u64, s: *mut c_void) -> i32;
    fn zkml_e1ft_rag_state_words() -> u64;
    fn zkml_e1ft_rag_out_words() -> u64;
}

fn e3(s: &str) -> E3 {
    assert_eq!(s.len(), 48, "E value {s}");
    let w = |i: usize| u64::from_str_radix(&s[16 * i..16 * i + 16], 16).unwrap();
    [w(0), w(1), w(2)]
}
fn list(s: &str) -> Vec<E3> {
    if s.is_empty() { vec![] } else { s.split(',').map(e3).collect() }
}

#[derive(Default, Clone)]
struct Level {
    rnd: BTreeMap<usize, Vec<E3>>,
    child: BTreeMap<usize, E3>,
    u: BTreeMap<usize, E3>,
}
#[derive(Default, Clone)]
struct Case {
    name: String,
    stack: String,
    t: usize,
    k: usize,
    zeta: Vec<E3>,
    rho_a: Vec<E3>,
    rho_b: Vec<E3>,
    lam_a: E3,
    lam_b: E3,
    clear: BTreeMap<usize, (E3, E3)>,
    c: Vec<E3>,
    d: Vec<E3>,
    lv: [Level; 2],
}

fn parse(text: &str) -> Vec<Case> {
    let mut v: Vec<Case> = vec![];
    for ln in text.lines() {
        if ln.is_empty() || ln.starts_with('#') {
            continue;
        }
        let (tag, rest) = ln.split_once(' ').unwrap_or((ln, ""));
        let kv: BTreeMap<&str, &str> = rest.split(' ').filter_map(|x| x.split_once('=')).collect();
        if tag == "CASE" {
            v.push(Case {
                name: kv["name"].into(),
                stack: kv["stack"].into(),
                t: kv["T"].parse().unwrap(),
                k: kv["k"].parse().unwrap(),
                ..Default::default()
            });
            continue;
        }
        let Some(c) = v.last_mut() else { continue };
        let li = |kv: &BTreeMap<&str, &str>| if kv["lvl"] == "A" { 0 } else { 1 };
        match tag {
            "WIRE" => {
                c.zeta = list(kv["zeta"]);
                c.rho_a = list(kv["rhoA"]);
                c.rho_b = list(kv["rhoB"]);
                c.lam_a = e3(kv["lamA"]);
                c.lam_b = e3(kv["lamB"]);
            }
            "CLEARROOT" => {
                c.clear.insert(kv["t"].parse().unwrap(), (e3(kv["num"]), e3(kv["den"])));
            }
            "COL" => {
                if kv["name"] == "c" { c.c = list(kv["v"]) } else { c.d = list(kv["v"]) }
            }
            "RND" => {
                c.lv[li(&kv)].rnd.insert(kv["j"].parse().unwrap(), list(kv["vals"]));
            }
            "CHILD" => {
                c.lv[li(&kv)].child.insert(kv["h"].parse().unwrap(), e3(kv["val"]));
            }
            "UCELL" => {
                let w: Vec<u64> = kv["cells"].split(',').map(|x| u64::from_str_radix(x, 16).unwrap()).collect();
                assert_eq!(w[3], 0, "cell 3 of a u group is 0");
                c.lv[li(&kv)].u.insert(kv["h"].parse().unwrap(), [w[0], w[1], w[2]]);
            }
            _ => {}
        }
    }
    v
}

fn kat(name: &str) -> String {
    let dir = std::env::var("RRAG_KAT_DIR").expect("RRAG_KAT_DIR names experiments/wp/S2/RPCS/kat_ragged");
    std::fs::read_to_string(format!("{dir}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn flat(v: &[E3]) -> Vec<u64> {
    v.iter().flatten().copied().collect()
}

/// (rounds compared, children compared, mismatches). `tamper`: flip 1 expected word (the control).
fn run_case(eng: &Eng, c: &Case, clear: &BTreeMap<usize, (E3, E3)>, tamper: bool) -> (usize, usize, usize) {
    let (k, t) = (c.k, c.t);
    let n = 1usize << k;
    assert!(clear.len() == t, "{}: clear roots {} for T = {t}", c.stack, clear.len());
    let mut roots = vec![];
    for u in 0..t {
        roots.extend_from_slice(&clear[&u].0);
        roots.extend_from_slice(&clear[&u].1);
    }
    assert!(c.c.len() == n && c.d.len() == n, "{}: c, d columns of {n}", c.stack);
    let mut cd = vec![0u64; 6 * n];
    for u in 0..n {
        for q in 0..3 {
            cd[u + n * (2 * q)] = c.c[u][q];
            cd[u + n * (1 + 2 * q)] = c.d[u][q];
        }
    }
    let mut mask = vec![0u64; 32];
    for (l, lv) in c.lv.iter().enumerate() {
        for h in 0..3 {
            mask[16 * l + 4 * h..16 * l + 4 * h + 3].copy_from_slice(&lv.u[&h]);
        }
    }
    let roots_d = eng.upload(&roots).unwrap();
    let cd_d = eng.upload(&cd).unwrap();
    let mask_d = eng.upload(&mask).unwrap();
    let st = eng.zeroed(unsafe { zkml_e1ft_rag_state_words() } as usize).unwrap();
    let out = eng.zeroed(unsafe { zkml_e1ft_rag_out_words() } as usize).unwrap();
    let s = eng.stream().raw();
    let (mut nr, mut nc, mut bad) = (0, 0, 0);
    for l in 0..2u32 {
        let (zs, lam, rho) = if l == 0 { (&c.zeta, c.lam_a, &c.rho_a) } else { (&c.rho_a, c.lam_b, &c.rho_b) };
        let (zw, rho_w) = (flat(zs), flat(rho));
        let rc = unsafe { zkml_e1ft_rag_init(l, k as u32, t as u32, roots_d.ptr(), cd_d.ptr(), st.ptr() as *mut u64, s) };
        assert_eq!(rc, 0, "init");
        let lv = &c.lv[l as usize];
        for i in 0..=k {
            let r: E3 = if i == 0 { [0; 3] } else { rho[i - 1] };
            let mp = unsafe { mask_d.ptr().add(16 * l as usize) };
            let ma = if l == 1 { mask_d.ptr() } else { std::ptr::null() };
            let rc = unsafe {
                zkml_e1ft_rag_round(l, k as u32, i as u32, mp, ma, st.ptr() as *mut u64, zw.as_ptr(), lam.as_ptr(), r.as_ptr(), out.ptr() as *mut u64, s)
            };
            assert_eq!(rc, 0, "round {i}");
            let w = out.download_on(eng.stream()).unwrap();
            let g = |x: usize| -> E3 { [w[3 * x], w[3 * x + 1], w[3 * x + 2]] };
            if i < k {
                let mut got = vec![g(0), g(2)];
                if i + 1 == k {
                    got.push(g(3));
                    got.push(g(4));
                }
                let mut exp = lv.rnd[&i].clone();
                if tamper && l == 0 && i == 0 {
                    exp[0][0] = (exp[0][0] + 1) % P;
                }
                nr += 1;
                bad += (got != exp) as usize;
            } else {
                for h in 0..3 {
                    nc += 1;
                    let mut exp = lv.child[&h];
                    if tamper && l == 0 && h == 0 {
                        exp[1] = (exp[1] + 1) % P;
                    }
                    bad += (g(5 + h) != exp) as usize;
                }
            }
        }
    }
    assert_eq!(unsafe { zkml_e1ft_rag_scrub(st.ptr() as *mut u64, s) }, 0);
    (nr, nc, bad)
}

fn gate(honest: &str, blindoff: &str, expect_cases: usize) {
    let eng = Eng::new().expect("engine");
    let h = parse(&kat(honest));
    let b = parse(&kat(blindoff));
    assert_eq!(h.len(), expect_cases, "honest cases");
    let (mut nr, mut nc, mut bad, mut exp_rounds) = (0, 0, 0, 0);
    for c in &h {
        // honest clear roots = the blind-off file's CLEARROOT lines of the same stack (same seed)
        let bc = b.iter().find(|x| x.stack == c.stack).unwrap_or_else(|| panic!("no blind-off {}", c.stack));
        let (r, ch, bd) = run_case(&eng, c, &bc.clear, false);
        eprintln!("RRAG {} {} T={} k={} rounds={r} children={ch} mismatches={bd}", honest, c.stack, c.t, c.k);
        nr += r;
        nc += ch;
        bad += bd;
        exp_rounds += 2 * c.k;
        // the blind-off control (c = 0, d = 1) is its own case, clear roots in the file
        let (r, ch, bd) = run_case(&eng, bc, &bc.clear, false);
        eprintln!("RRAG {} {} blindoff rounds={r} children={ch} mismatches={bd}", blindoff, bc.stack);
        nr += r;
        nc += ch;
        bad += bd;
        exp_rounds += 2 * bc.k;
    }
    assert!(nr > 0 && nr == exp_rounds, "rounds compared {nr}, expected {exp_rounds}");
    assert_eq!(nc, 12 * expect_cases, "children compared");
    assert_eq!(bad, 0, "mismatching round or child values");
}

#[test]
fn rag_kat_toy_honest_byte_equal() {
    gate("c2p_kat_ragged_honest_v1.txt", "c2p_kat_ragged_ctl_blindoff_v1.txt", 4);
}

#[test]
fn rag_kat_real128_honest_byte_equal() {
    gate("c2p_kat_ragged_real128_honest_v1.txt", "c2p_kat_ragged_real128_ctl_blindoff_v1.txt", 9);
}

#[test]
fn rag_control_tampered_expectation_dies() {
    let eng = Eng::new().expect("engine");
    let h = parse(&kat("c2p_kat_ragged_honest_v1.txt"));
    let b = parse(&kat("c2p_kat_ragged_ctl_blindoff_v1.txt"));
    let c = h.iter().find(|c| c.k == 2).expect("a k = 2 case");
    let bc = b.iter().find(|x| x.stack == c.stack).unwrap();
    let (nr, _, ok) = run_case(&eng, c, &bc.clear, false);
    assert!(nr > 0 && ok == 0, "the untampered case passes");
    let (_, _, bad) = run_case(&eng, c, &bc.clear, true);
    assert_eq!(bad, 2, "a flipped round word and a flipped child word are each caught");
}

#[test]
fn rag_scrub_and_refusals_by_name() {
    let eng = Eng::new().expect("engine");
    let h = parse(&kat("c2p_kat_ragged_honest_v1.txt"));
    let c = h.iter().find(|c| c.k == 2).expect("a k = 2 case");
    let b = parse(&kat("c2p_kat_ragged_ctl_blindoff_v1.txt"));
    let bc = b.iter().find(|x| x.stack == c.stack).unwrap();
    let words = unsafe { zkml_e1ft_rag_state_words() } as usize;
    let roots: Vec<u64> = (0..c.t).flat_map(|u| bc.clear[&u].0.into_iter().chain(bc.clear[&u].1)).collect();
    let cd = vec![1u64; 6 * 4];
    let (roots_d, cd_d) = (eng.upload(&roots).unwrap(), eng.upload(&cd).unwrap());
    let st = eng.zeroed(words).unwrap();
    let s = eng.stream().raw();
    let sp = st.ptr() as *mut u64;
    assert_eq!(unsafe { zkml_e1ft_rag_init(0, c.k as u32, c.t as u32, roots_d.ptr(), cd_d.ptr(), sp, s) }, 0);
    let live = st.download_on(eng.stream()).unwrap();
    assert!(live.iter().any(|&x| x != 0), "positive control: the state holds nonzero words before the scrub");
    assert_eq!(unsafe { zkml_e1ft_rag_scrub(sp, s) }, 0);
    let dead = st.download_on(eng.stream()).unwrap();
    assert!(dead.len() == words && dead.iter().all(|&x| x == 0), "the state is zero after the scrub");
    let init = |lv, k, t| unsafe { zkml_e1ft_rag_init(lv, k, t, roots_d.ptr(), cd_d.ptr(), sp, s) };
    assert_eq!(init(0, 0, 1), 1, "k = 0 refused");
    assert_eq!(init(0, 11, 1), 1, "k = 11 refused");
    assert_eq!(init(2, 2, 1), 2, "level 2 refused");
    assert_eq!(init(0, 2, 0), 3, "T = 0 refused");
    assert_eq!(init(0, 2, 5), 3, "T over 2^k refused");
    assert_eq!(unsafe { zkml_e1ft_rag_init(0, 2, 1, std::ptr::null(), cd_d.ptr(), sp, s) }, 5, "null refused");
}
