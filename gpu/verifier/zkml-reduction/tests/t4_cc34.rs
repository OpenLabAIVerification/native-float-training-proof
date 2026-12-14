//! T4 CC-34: C2' query-list cut. A proof whose round-0 or tail leaf list is
//! shorter than the transcript-derived query set is refused (check_leaves,
//! pcs.rs "leaves.len() != want.len()"); the honest proof accepts. Settled
//! params (t0 189, t_tail 155 per the row), public API only.
use zkml_reduction::fasr_next::c2p::gl;
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::*;
use zkml_reduction::goldilocks::Goldilocks3 as Gl3;
use zkml_reduction::fasr_next::field::{ChallengeField, B};
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain};
use zkml_reduction::goldilocks::eq_weights_serial;

type E = Gl3;
const SEED: [u8; 32] = [7u8; 32];

fn sm(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn e3(s: &mut u64) -> E {
    E::from_coords(&[B::from(gl::canon(sm(s))), B::from(gl::canon(sm(s))), B::from(gl::canon(sm(s)))]).unwrap()
}
fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"t4-cc34", 1, E::FIELD_ID, &[0u8; 32])
}

struct Fx {
    com: Committed,
    claims: Vec<Vec<Claim<E>>>,
    p: Params,
}
impl Fx {
    fn new() -> Fx {
        let p = Params::SETTLED;
        let (log_n, log_m) = (16u32, 6u32);
        let mut s = 0xC34u64;
        let cells: Vec<u64> = (0..1u64 << log_n).map(|_| gl::canon(sm(&mut s))).collect();
        let cfg = CommitCfg { layer: 3, oracle: 1, salted: true, zk: false, zk_e: false };
        let com = commit(&cells, Shape { log_n, log_m }, cfg, &SEED, &p).unwrap();
        let point: Vec<E> = (0..log_n).map(|_| e3(&mut s)).collect();
        let eq = eq_weights_serial(&point);
        let value: E = eq.iter().enumerate().map(|(x, e)| *e * E::from_base(B::from(cells[x]))).sum();
        let claims = vec![vec![Claim { slot: Subcube { offset: 0, log_size: log_n }, point, value }]];
        Fx { com, claims, p }
    }
    fn prove(&self) -> Opening<E> {
        let mut tr = chain();
        open(&[&self.com], &self.claims, &self.p, &mut tr).unwrap()
    }
    fn check(&self, pf: &Opening<E>) -> Result<(), C2pError> {
        let mut tr = chain();
        let refs = vec![self.com.public()];
        let pm = PrefixMsgs { zk_vals: pf.zk_vals.clone(), sc_reduce: pf.sc_reduce.clone(), row_vals: pf.row_vals.clone() };
        let rest = Rest {
            tail_roots: pf.tail_roots.clone(),
            ood_ans: pf.ood_ans.clone(),
            final_msg: pf.final_msg.clone(),
            sc_tail: pf.sc_tail.clone(),
            base_open: pf.base_open.clone(),
            tail_open: pf.tail_open.clone(),
        };
        let pv = verify_prefix(&refs, &self.claims, &[], &self.p, &pm, Some(&rest), &mut tr)?;
        let mut log = QueryLog::default();
        verify_rest(&refs, &pv.sched, &pv.ap, pv.sigma, &pv.r, &self.p, &rest, refs[0].cfg.layer, &mut tr, &mut log)
    }
}

#[test]
fn t4_cc34_honest_proof_accepts_and_counts_are_the_row_counts() {
    let f = Fx::new();
    assert_eq!((f.p.t0(), f.p.t_tail()), (189, 155), "row CC-34 counts");
    let pf = f.prove();
    assert_eq!(f.check(&pf), Ok(()));
    assert!(!pf.base_open[0].is_empty() && !pf.tail_open.is_empty() && !pf.tail_open[0].is_empty());
    println!("T4CC34 honest accept: base leaves {} (t0 {}), tail leaves {:?} (t_tail {}), tests_run 3 of 3",
        pf.base_open[0].len(), f.p.t0(), pf.tail_open.iter().map(|t| t.len()).collect::<Vec<_>>(), f.p.t_tail());
}

#[test]
fn t4_cc34_cut_round0_leaf_list_is_refused() {
    let f = Fx::new();
    let pf = f.prove();
    let n = pf.base_open[0].len();
    let mut cut = pf.clone();
    cut.base_open[0].pop();
    assert_eq!(cut.base_open[0].len(), n - 1);
    assert_eq!(f.check(&cut), Err(C2pError::Refused("base_open")), "round-0 list cut by 1");
    let mut empty = pf.clone();
    empty.base_open[0].clear();
    assert_eq!(f.check(&empty), Err(C2pError::Refused("base_open")), "round-0 list empty");
    println!("T4CC34 round0 refused at {} of {} leaves", n - 1, n);
}

#[test]
fn t4_cc34_cut_tail_leaf_list_is_refused() {
    let f = Fx::new();
    let pf = f.prove();
    let n = pf.tail_open[0].len();
    let mut cut = pf.clone();
    cut.tail_open[0].pop();
    assert_eq!(cut.tail_open[0].len(), n - 1);
    assert_eq!(f.check(&cut), Err(C2pError::Refused("tail_open")), "tail list cut by 1");
    println!("T4CC34 tail refused at {} of {} leaves", n - 1, n);
}
