//! **The instrument behind `committed_cast_logup::HIST_MAX_ENTRIES`.**
//!
//! Five bodies on the identical witness+table, alternating in ONE process (this
//! laptop runs several agents at once and a cross-process comparison is worth
//! nothing here — see the loadavg column). `v0` is the `HashMap` body production
//! used until 2026-08-26; `v2`/`v3` are the two shapes production picks between;
//! `prod` is the shipped function, asserted bit-identical to `v0` so this probe
//! cannot drift away from what it claims to measure.
//!
//! ```text
//! CARGO_TARGET_DIR=... cargo run --release --bin mult_probe -- <n_vars> <log_table> <reps>
//! for lt in 10 12 14 16 18 20; do ... -- 22 $lt 3; done   # the threshold sweep
//! ```
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use zkml_proto::goldilocks::Goldilocks as B;

fn table(log_n: usize) -> Vec<B> {
    (0..1u64 << log_n).map(B::from).collect()
}
fn witness(log_n: usize, table: &[B]) -> Vec<B> {
    let mut st = 0x243F_6A88_85A3_08D3u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    (0..1usize << log_n)
        .map(|_| {
            let r = next();
            let i = if r & 3 == 0 {
                (r >> 8) as usize % table.len()
            } else {
                (r >> 8) as usize % (table.len() / 8).max(1)
            };
            table[i]
        })
        .collect()
}

// v0 — production today.
fn v0(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    let idx: HashMap<B, usize> = table.iter().enumerate().map(|(j, &t)| (t, j)).collect();
    let mut m = vec![0u64; table.len()];
    for &wi in w {
        let j = *idx.get(&wi)?;
        m[j] += 1;
    }
    Some(m)
}

// Open-addressed limb map.
struct Idx {
    mask: usize,
    slots: Vec<(u64, u32)>,
}
const EMPTY: u32 = u32::MAX;
#[inline]
fn limb(x: B) -> u64 {
    x.0 .0[0]
}
#[inline]
fn h(k: u64, mask: usize) -> usize {
    (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
}
impl Idx {
    fn build(table: &[B]) -> Self {
        let cap = (2 * table.len().max(1)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![(0u64, EMPTY); cap];
        for (j, &t) in table.iter().enumerate() {
            let k = limb(t);
            let mut p = h(k, mask);
            loop {
                if slots[p].1 == EMPTY || slots[p].0 == k {
                    slots[p] = (k, j as u32);
                    break;
                }
                p = (p + 1) & mask;
            }
        }
        Idx { mask, slots }
    }
    #[inline]
    fn get(&self, v: B) -> Option<u32> {
        let k = limb(v);
        let mut p = h(k, self.mask);
        loop {
            let s = self.slots[p];
            if s.1 == EMPTY {
                return None;
            }
            if s.0 == k {
                return Some(s.1);
            }
            p = (p + 1) & self.mask;
        }
    }
}

// v1 — fast hash, serial count.
fn v1(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    let idx = Idx::build(table);
    let mut m = vec![0u64; table.len()];
    for &wi in w {
        m[idx.get(wi)? as usize] += 1;
    }
    Some(m)
}

// v2 — fast hash, parallel index vec, serial count.
fn v2(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    let idx = Idx::build(table);
    let js: Option<Vec<u32>> = w.par_iter().map(|&wi| idx.get(wi)).collect();
    let js = js?;
    let mut m = vec![0u64; table.len()];
    for &j in &js {
        m[j as usize] += 1;
    }
    Some(m)
}

// v3 — fast hash, per-chunk histograms, merged.
fn v3(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    let idx = Idx::build(table);
    let chunk = w.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let parts: Option<Vec<Vec<u64>>> = w
        .par_chunks(chunk)
        .map(|c| {
            let mut m = vec![0u64; table.len()];
            for &wi in c {
                m[idx.get(wi)? as usize] += 1;
            }
            Some(m)
        })
        .collect();
    let mut it = parts?.into_iter();
    let mut m = it.next().unwrap_or_else(|| vec![0u64; table.len()]);
    for p in it {
        for (a, b) in m.iter_mut().zip(&p) {
            *a += b;
        }
    }
    Some(m)
}

// v4 — HashMap build (unchanged) but parallel chunk histograms: isolates how much
// of the win is the hash vs the parallelism.
fn v4(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    let idx: HashMap<B, usize> = table.iter().enumerate().map(|(j, &t)| (t, j)).collect();
    let chunk = w.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let parts: Option<Vec<Vec<u64>>> = w
        .par_chunks(chunk)
        .map(|c| {
            let mut m = vec![0u64; table.len()];
            for &wi in c {
                m[*idx.get(&wi)?] += 1;
            }
            Some(m)
        })
        .collect();
    let mut it = parts?.into_iter();
    let mut m = it.next().unwrap_or_else(|| vec![0u64; table.len()]);
    for p in it {
        for (a, b) in m.iter_mut().zip(&p) {
            *a += b;
        }
    }
    Some(m)
}

fn loadavg() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(f64::NAN)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (nv, lt, reps) = (g(0, 22), g(1, 12), g(2, 3));
    let t = table(lt);
    let w = witness(nv, &t);
    let n = w.len();
    let gold = v0(&w, &t).unwrap();
    let fns: [(&str, fn(&[B], &[B]) -> Option<Vec<u64>>); 6] = [
        ("v0_hashmap_serial", v0),
        ("v1_fast_serial", v1),
        ("v2_fast_paridx", v2),
        ("v3_fast_parhist", v3),
        ("v4_hashmap_parhist", v4),
        ("prod", |w, t| zkml_proto::logup::multiplicities(w, t)),
    ];
    for (name, f) in fns {
        assert_eq!(f(&w, &t).unwrap(), gold, "{name} must be bit-identical");
    }
    println!("# mult probe n_vars={nv} log_table={lt} N={n} threads={}", rayon::current_num_threads());
    println!("rep,load,variant,ms,ns_per_elem");
    let mut best = [Duration::MAX; 6];
    for rep in 0..reps {
        for (i, (name, f)) in fns.iter().enumerate() {
            let load = loadavg();
            let t0 = Instant::now();
            let r = f(&w, &t);
            let d = t0.elapsed();
            std::hint::black_box(r);
            best[i] = best[i].min(d);
            println!("{rep},{load:.2},{name},{:.2},{:.2}", d.as_secs_f64() * 1e3, d.as_secs_f64() * 1e9 / n as f64);
        }
    }
    for (i, (name, _)) in fns.iter().enumerate() {
        println!("# MIN {name} {:.2} ns/elem", best[i].as_secs_f64() * 1e9 / n as f64);
    }
}
