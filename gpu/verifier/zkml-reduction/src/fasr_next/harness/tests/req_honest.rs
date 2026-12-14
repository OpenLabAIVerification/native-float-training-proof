//! `req_witness_honest` (parallel, in place) equals `req_witness` with the
//! honest rule `honest_sigma_m`: random and edge inputs, every column and `D`.

use super::*;
use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

fn inst(n_vars: u32, row_vars: u32, d: Vec<u64>) -> ReqInst {
    ReqInst {
        p: ReqParams {
            head: 0,
            out_frac: 22,
            num_frac: 22,
            dmb: REQ_DMB,
            qb: REQ_QB,
            n_vars,
            order: REQ_ORDER_AVN,
            form: REQ_FORM_H,
        },
        row_vars,
        d,
    }
}

fn same(name: &str, ri: &ReqInst, z: &[i128]) {
    let a = req_witness(ri, 24, z, &ri.d, &|_, z, dd| honest_sigma_m(z, dd));
    let b = req_witness_honest(ri, 24, z, &ri.d);
    assert_eq!(a.d, b.d, "{name}: D");
    for k in 0..requant::N_ATOMS {
        assert_eq!(a.cols[k].len(), b.cols[k].len(), "{name}: column {k} length");
        let bad = a.cols[k].iter().zip(&b.cols[k]).position(|(x, y)| x != y);
        assert!(bad.is_none(), "{name}: column {k} differs at {:?}", bad);
    }
}

#[test]
fn honest_parallel_equals_reference_random() {
    let mut g = Lcg(0x5EED_1C0D);
    // 2^15 cells cross the 2^14 chunk size of the in-place writer.
    for (nv, rv) in [(4u32, 2u32), (10, 4), (15, 5), (15, 15)] {
        let d: Vec<u64> = (0..1usize << rv).map(|_| g.next() % (1u64 << REQ_DMB) + 1).collect();
        let z: Vec<i128> = (0..1usize << nv).map(|_| (g.next() as i128 % (1i128 << 40)) - (1i128 << 39)).collect();
        same(&format!("random 2^{nv} rows 2^{rv}"), &inst(nv, rv, d), &z);
    }
}

#[test]
fn honest_parallel_equals_reference_edges() {
    let n = 1usize << 6;
    // D = 1, D = 2^dmb, odd and even D; z = 0, +-1, +-D/2 (ties), +-D, large.
    let ds = vec![1u64, 2, 3, 1 << REQ_DMB, (1 << REQ_DMB) - 1, 7, 1000, 1 << 20];
    let rv = 3u32;
    let mut z: Vec<i128> = Vec::new();
    for (r, &d) in ds.iter().enumerate() {
        let d = d as i128;
        let row = [0, 1, -1, d / 2, -(d / 2), d / 2 + 1, -(d / 2 + 1), d, -d];
        for k in 0..(n / ds.len()) {
            z.push(row[(k + r) % row.len()] + if k % 5 == 0 { 3 * d } else { 0 });
        }
    }
    assert_eq!(z.len(), n);
    same("edges", &inst(6, rv, ds), &z);
}
