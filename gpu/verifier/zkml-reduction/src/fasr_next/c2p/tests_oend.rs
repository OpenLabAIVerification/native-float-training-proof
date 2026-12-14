//! Self-checks of `O_end` (spec v1.4.1 11.4, 11.5, 11.6 (b)): layout
//! tables, labels, the linear claim, T2 order, refusals by name, honest
//! openings in modes 0 and 7 at toy shapes with the same rules.

use super::merkle;
use super::oend::*;
use super::params::Params;
use super::pcs::*;
use super::tests::{SEED, cells, chain, e3, eval_slot, small};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::fs::{FsChain, RecordingChain};
use ark_ff::One;

type E = Gl3;

/// Toy shapes: model `(23, 3)` (ell 20, P_R = 2^19 pads), boundary `(21, 2)` (ell 19, 2,048 pads).
pub(super) const END_SHAPES: [(u32, u32); 2] = [(23, 3), (21, 2)];
/// Shapes of the open modes (no pads): model `(14, 3)`, boundary `(12, 2)`.
pub(super) const END_SHAPES_OPEN: [(u32, u32); 2] = [(14, 3), (12, 2)];

pub(super) struct EndCase {
    pub coms: Vec<Committed>,
    pub claims: Vec<Vec<Claim<E>>>,
    pub lin: Vec<LinClaim<E>>,
    pub p: Params,
}

pub(super) fn end_cfg(oracle: u32, hiding: bool) -> CommitCfg {
    CommitCfg { layer: END_LAYER, oracle, salted: hiding, zk: hiding, zk_e: hiding }
}

pub(super) fn term(oracle: u32, offset: u64, log_size: u32, rng: &mut u64, cells: &[Vec<u64>]) -> (LinTerm<E>, E) {
    let slot = Subcube { offset, log_size };
    let point: Vec<E> = (0..log_size).map(|_| e3(rng)).collect();
    let coef = e3(rng);
    let v = eval_slot(&cells[(oracle - ORACLE_MODEL) as usize], slot, &point);
    (LinTerm { oracle, slot, point, coef }, coef * v)
}

pub(super) fn lin_of(ts: Vec<(LinTerm<E>, E)>) -> LinClaim<E> {
    let value = ts.iter().map(|t| t.1).sum();
    LinClaim { terms: ts.into_iter().map(|t| t.0).collect(), value }
}

pub(super) fn end_case(hiding: bool, with_lin: bool, seed: &[u8; 32]) -> EndCase {
    let p = small();
    let mut rng = 0xE4D0_0001u64;
    let (mut coms, mut claims, mut cl) = (Vec::new(), Vec::new(), Vec::new());
    for (x, (log_n, log_m)) in (if hiding { END_SHAPES } else { END_SHAPES_OPEN }).iter().enumerate() {
        let oracle = ORACLE_MODEL + x as u32;
        let shape = Shape { log_n: *log_n, log_m: *log_m };
        let cfg = end_cfg(oracle, hiding);
        let mut c = cells(*log_n, 0xE4D0_1000 + x as u64);
        if hiding {
            let s = pad_slot_start(shape, cfg) as usize;
            c.iter_mut().skip(s).for_each(|v| *v = 0);
        }
        let slots: Vec<(u64, u32)> = if x == 0 { vec![(0, 13), (8192, 12)] } else { vec![(0, 10), (1024, 10)] };
        let singles = if hiding && x == 0 { vec![] } else { super::tests::claims_for(&c, *log_n, &slots, &mut rng, e3) };
        claims.push(singles);
        coms.push(commit(&c, shape, cfg, seed, &p).unwrap());
        cl.push(c);
    }
    if hiding {
        coms.push(commit_end_mask(20, seed, &p).unwrap());
        claims.push(vec![]);
    }
    let mut lin = Vec::new();
    if with_lin {
        let t = |o, off, ls, rng: &mut u64| term(o, off, ls, rng, &cl);
        lin.push(lin_of(vec![t(5, 0, 13, &mut rng), t(5, 8192, 12, &mut rng), t(6, 1024, 10, &mut rng)]));
        lin.push(lin_of(vec![t(6, 0, 10, &mut rng), t(5, 0, 13, &mut rng)]));
        // 3rd masked instance closing at O_end (D20/D21 n_lin; E-25 items 7, 8):
        // its terms read the model and boundary pad regions of lever B
        if hiding {
            lin.push(lin_of(vec![t(5, 2_097_152, 21, &mut rng), t(6, 2048, 11, &mut rng)]));
        }
    }
    EndCase { coms, claims, lin, p }
}

impl EndCase {
    pub fn refs(&self) -> Vec<CommitmentRef> {
        self.coms.iter().map(|c| c.public()).collect()
    }
    pub fn prove(&self) -> (Opening<E>, [u8; 32]) {
        let mut tr = chain();
        let cs: Vec<&Committed> = self.coms.iter().collect();
        let pf = open_lin(&cs, &self.claims, &self.lin, &self.p, &mut tr).unwrap();
        (pf, tr.digest())
    }
    pub fn check_with(&self, lin: &[LinClaim<E>], claims: &[Vec<Claim<E>>], pf: &Opening<E>) -> Result<[u8; 32], C2pError> {
        let mut tr = chain();
        verify_end_lin(&self.refs(), claims, lin, &self.p, pf, &mut tr).map(|_| tr.digest())
    }
    pub fn check(&self, pf: &Opening<E>) -> Result<[u8; 32], C2pError> {
        self.check_with(&self.lin, &self.claims, pf)
    }
}

fn rec_events(c: &EndCase, lin: &[LinClaim<E>], claims: &[Vec<Claim<E>>]) -> (Result<(), C2pError>, usize) {
    let mut rec = RecordingChain::new(chain());
    let cs: Vec<&Committed> = c.coms.iter().collect();
    let r = open_lin(&cs, claims, lin, &c.p, &mut rec).map(|_| ());
    (r, rec.events.len())
}

#[test]
fn the_registered_slot_tables_match_the_spec_census() {
    let m = model_slots(16);
    assert_eq!(m.len(), 2 + 48 + 32 + 32);
    assert_eq!(model_cells(16), 1_509_949_440);
    let mut end = 0u64;
    for s in &m {
        assert_eq!(s.offset % (1 << s.log_size), 0, "{} aligned", s.name);
        assert_eq!(s.offset, end, "{} follows without a gap", s.name);
        end = s.offset + (1 << s.log_size);
    }
    assert_eq!(end, 1_509_949_440);
    assert!(end <= (1u64 << 31) - (1 << 15), "below the model pad slot [2^31 - 2^15, 2^31)");
    let at = |n: &str| m.iter().find(|s| s.name == n).unwrap().offset;
    assert_eq!(at("embedding"), 0);
    assert_eq!(at("unembedding"), 1 << 28);
    assert_eq!(at("gate_0"), 536_870_912);
    assert_eq!(at("up_0"), 536_870_912 + (1 << 24));
    assert_eq!(at("down_15"), 536_870_912 + 47 * (1 << 24));
    assert_eq!(at("wq_0"), 1_342_177_280);
    assert_eq!(at("wo_0"), 1_342_177_280 + (1 << 22));
    assert_eq!(at("wo_15"), 1_342_177_280 + 31 * (1 << 22));
    assert_eq!(at("wk_0"), 1_476_395_008);
    assert_eq!(at("wv_15"), 1_476_395_008 + 31 * (1 << 20));
    let b = boundary_slots(16);
    assert_eq!(b.len(), 3 + 5 + 1 + 33);
    assert_eq!(boundary_cells(16), 9_998_336);
    let at = |n: &str| b.iter().find(|s| s.name == n).unwrap().offset;
    assert_eq!(at("rowscale_mult"), 8_388_608);
    assert_eq!(at("msc"), 8_912_896);
    assert_eq!(at("logit_col_0"), 9_175_040);
    assert_eq!(at("logit_col_4"), 9_175_040 + 4 * 131_072);
    assert_eq!(at("logit_limb_mult"), 9_830_400);
    assert_eq!(at("rowscale_vec_0"), 9_863_168);
    assert_eq!(at("rowscale_vec_32"), 9_863_168 + 32 * 4096);
    let mut end = 0u64;
    for s in &b {
        assert_eq!(s.offset % (1 << s.log_size), 0, "{} aligned", s.name);
        assert!(s.offset >= end, "{} no overlap", s.name);
        end = s.offset + (1 << s.log_size);
    }
    assert_eq!(end, 9_998_336);
    assert!(end <= (1u64 << 24) - (1 << 12), "below the boundary pad slot");
    // The statement shapes of PE(1, 4096, 16).
    let st = EndStatement { layout: EndLayout::Pe1x4096x16, hiding: true };
    assert_eq!(
        st.shapes(),
        vec![
            (5, Shape { log_n: 31, log_m: 6 }),
            (6, Shape { log_n: 24, log_m: 3 }),
            (7, Shape { log_n: 26, log_m: 1 })
        ]
    );
    let open = EndStatement { layout: EndLayout::Pe1x4096x16, hiding: false };
    assert_eq!(open.shapes().len(), 2);
    let m_pad = pad_slot_start(Shape { log_n: 31, log_m: 6 }, end_cfg(5, true));
    assert_eq!(m_pad, (1u64 << 31) - (1 << 25), "model oracle: P_R = 2^19 per row");
    let b_pad = pad_slot_start(Shape { log_n: 24, log_m: 3 }, end_cfg(6, true));
    assert_eq!(b_pad, (1u64 << 24) - (1 << 15));
}

#[test]
fn labels_and_domains_of_o_end_carry_the_opening_index_1() {
    assert_eq!(END_LAYER, 0x0001_0000);
    assert_eq!(base_tree_domain(5), 0xC200_0005);
    assert_eq!(base_tree_domain(6), 0xC200_0006);
    assert_eq!(base_tree_domain(7), 0xC200_0107);
    assert_eq!(base_tree_domain(4), 0xC200_0004, "the layer mask domain is unchanged");
    assert_eq!(tail_tree_domain_o(1, 1), 0xC201_0101);
    assert_eq!(tail_tree_domain_o(1, 3), 0xC201_0103);
    assert_eq!(tail_tree_domain_o(0, 3), tail_tree_domain(3), "o = 0 is today's");
    // salt and pad labels: bits 16-31 of field a are o = 1
    let l = merkle::salt_label(END_LAYER, 5, 9);
    assert_eq!(&l[16..20], &[0, 0, 1, 0]);
    let l = merkle::pad_label(END_LAYER, 7, 4);
    assert_eq!(&l[16..20], &[0, 0, 1, 0]);
    // a layer-0 label differs from the O_end label of the same oracle id
    assert_ne!(merkle::pad_cell(&SEED, 0, 5, 3), merkle::pad_cell(&SEED, END_LAYER, 5, 3));
    // mask cell coordinate t of cell c is pad_cell(seed, 0x00010000, 7, 3 c + t)
    let m = commit_end_mask(11, &SEED, &small()).unwrap();
    assert_eq!(m.shape, Shape { log_n: 12, log_m: 1 });
    for c in [0usize, 1, 17, 4095] {
        for t in 0..3 {
            assert_eq!(m.cells()[3 * c + t], merkle::pad_cell(&SEED, END_LAYER, 7, (3 * c + t) as u64));
        }
    }
    // a leaf of the mask hashes under tree_domain 0xC2000107
    let lb = m.leaf_bytes(0);
    assert_eq!(&lb[..4], &0xC200_0107u32.to_le_bytes());
    assert_eq!(m.salt(0), Some(merkle::leaf_salt(&SEED, END_LAYER, 7, 0)));
}

#[test]
fn honest_o_end_in_mode_0_and_mode_7_passes_with_linear_claims() {
    for hiding in [false, true] {
        let c = end_case(hiding, true, &[7u8; 32]);
        let (pf, d) = c.prove();
        assert_eq!(c.check(&pf), Ok(d), "hiding {hiding}");
        assert_eq!(pf.zk_vals.len(), if hiding { 3 } else { 0 });
        let want_t1 = if hiding { [5u32, 6, 7] } else { [5, 6, 0] };
        for (r, w) in c.refs().iter().zip(want_t1) {
            assert_eq!(r.cfg.layer, END_LAYER);
            assert_eq!(r.cfg.mode(), if hiding { 7 } else { 0 });
            assert!(w == 0 || r.cfg.oracle == w);
        }
        // T1 carries the layer field 0x00010000 for each commitment.
        let mut rec = RecordingChain::new(chain());
        let cs: Vec<&Committed> = c.coms.iter().collect();
        open_lin(&cs, &c.claims, &c.lin, &c.p, &mut rec).unwrap();
        let t1 = &rec.events[0].bytes;
        let n = c.coms.len();
        for k in 0..n {
            let o = 28 + 49 * k;
            assert_eq!(u32::from_le_bytes(t1[o + 40..o + 44].try_into().unwrap()), END_LAYER, "layer field {k}");
            assert_eq!(u32::from_le_bytes(t1[o + 44..o + 48].try_into().unwrap()), ORACLE_MODEL + k as u32, "oracle {k}");
        }
        let tags: Vec<&str> = rec.events.iter().map(|e| std::str::from_utf8(e.tag).unwrap()).collect();
        assert_eq!(&tags[..3], &["c2p/open", "c2p/claims", "c2p/gamma"], "no new event");
    }
}

#[test]
fn n_lin_is_in_t2_in_every_o_end_mode_and_sits_before_the_mask_section() {
    for hiding in [false, true] {
        // mode 7 has no single claim on the model, so it needs linear claims
        let c = end_case(hiding, hiding, &[7u8; 32]);
        let mut rec = RecordingChain::new(chain());
        let cs: Vec<&Committed> = c.coms.iter().collect();
        open_lin(&cs, &c.claims, &c.lin, &c.p, &mut rec).unwrap();
        let t2 = &rec.events[1].bytes;
        let mut o = 0usize;
        let rd = |o: &mut usize| {
            let n = u32::from_le_bytes(t2[*o..*o + 4].try_into().unwrap()) as usize;
            *o += 4;
            n
        };
        let skip_single = |o: &mut usize, nv: usize| *o += 8 + 4 + 24 * nv + 24;
        let n5 = rd(&mut o);
        assert_eq!(n5, if hiding { 0 } else { 2 });
        if !hiding {
            skip_single(&mut o, 13);
            skip_single(&mut o, 12);
        }
        let n6 = rd(&mut o);
        assert_eq!(n6, 2);
        skip_single(&mut o, 10);
        skip_single(&mut o, 10);
        let nlin = rd(&mut o);
        assert_eq!(nlin, if hiding { 3 } else { 0 }, "n_lin present in every mode");
        for _ in 0..nlin {
            let nt = rd(&mut o);
            for _ in 0..nt {
                let ls = u32::from_le_bytes(t2[o + 12..o + 16].try_into().unwrap()) as usize;
                o += 4 + 8 + 4 + 24 * ls + 24;
            }
            o += 24;
        }
        if hiding {
            assert_eq!(rd(&mut o), 3, "mask section last");
            for _ in 0..3 {
                skip_single(&mut o, 21);
            }
        }
        assert_eq!(o, t2.len(), "hiding {hiding}");
    }
}

#[test]
fn linear_claims_sort_by_their_encoded_bytes_not_by_number() {
    let c = end_case(false, true, &[7u8; 32]);
    let (_, d) = c.prove();
    // permuting the claims, and the terms inside each, changes nothing
    let mut lin = c.lin.clone();
    lin.reverse();
    for l in lin.iter_mut() {
        l.terms.reverse();
    }
    let mut tr = chain();
    let cs: Vec<&Committed> = c.coms.iter().collect();
    let _ = open_lin(&cs, &c.claims, &lin, &c.p, &mut tr).unwrap();
    assert_eq!(tr.digest(), d, "canonical order");
    // little-endian bytes: offset 256 (00 01 ..) sorts before offset 1 (01 00 ..)
    let mk = |off: u64| LinClaim::<E> {
        terms: vec![
            LinTerm { oracle: 5, slot: Subcube { offset: off, log_size: 0 }, point: vec![], coef: E::one() },
            LinTerm { oracle: 6, slot: Subcube { offset: 0, log_size: 0 }, point: vec![], coef: E::one() },
        ],
        value: E::one(),
    };
    let ord = lin_canonical_order(&[mk(1), mk(256)]);
    assert_eq!(ord, vec![1, 0], "byte order, not numeric order");
    // the value bytes break a tie only after the terms
    let mut a = mk(1);
    let mut b = mk(1);
    a.value = E::one() + E::one();
    b.value = E::one();
    assert_eq!(lin_canonical_order(&[a, b]), vec![1, 0]);
}

#[test]
fn a_wrong_linear_value_or_a_dropped_or_extra_claim_is_refused() {
    for hiding in [false, true] {
        let c = end_case(hiding, true, &[7u8; 32]);
        let (pf, _) = c.prove();
        let mut bad = c.lin.clone();
        bad[0].value += E::one();
        assert!(c.check_with(&bad, &c.claims, &pf).is_err(), "wrong value");
        assert!(c.check_with(&c.lin[..1], &c.claims, &pf).is_err(), "dropped claim");
        let mut extra = c.lin.clone();
        extra.push(c.lin[0].clone());
        assert!(c.check_with(&extra, &c.claims, &pf).is_err(), "extra claim");
        let mut coef = c.lin.clone();
        coef[1].terms[0].coef += E::one();
        assert!(c.check_with(&coef, &c.claims, &pf).is_err(), "wrong coefficient");
    }
}

#[test]
fn the_refusals_of_11_6_b_fire_by_name_before_any_event() {
    let c = end_case(true, true, &[7u8; 32]);
    let r = |s| Err(C2pError::Refused(s));
    let b = |s| Err(C2pError::BadInput(s));
    // fewer than 2 terms
    let mut lin = c.lin.clone();
    lin[0].terms.truncate(1);
    assert_eq!(rec_events(&c, &lin, &c.claims), (r("linear claim with fewer than 2 terms"), 0));
    // repeated term (same oracle, slot and point)
    let mut lin = c.lin.clone();
    let t = lin[0].terms[0].clone();
    lin[0].terms[1] = t;
    assert_eq!(rec_events(&c, &lin, &c.claims), (r("linear claim with a repeated term"), 0));
    // term on the mask
    let mut lin = c.lin.clone();
    lin[0].terms[1].oracle = ORACLE_END_MASK;
    assert_eq!(rec_events(&c, &lin, &c.claims), (r("linear claim term on the mask"), 0));
    // term on a pad slot (model (23, 3) pad slot starts at 2^23 - 2^19 * 8)
    let mut lin = c.lin.clone();
    lin[0].terms[0].slot = Subcube { offset: 4_194_304, log_size: 12 };
    lin[0].terms[0].point = vec![E::one(); 12];
    assert_eq!(rec_events(&c, &lin, &c.claims), (b("claim on the pad slot"), 0));
    // weight claim in clear: a single claim on a weight slot, private profile
    let mut claims = c.claims.clone();
    claims[0].push(Claim { slot: Subcube { offset: 0, log_size: 13 }, point: vec![E::one(); 13], value: E::one() });
    assert_eq!(rec_events(&c, &c.lin, &claims), (r("weight claim in clear"), 0));
    // the open profile takes the same single claim
    let o = end_case(false, true, &[7u8; 32]);
    assert!(rec_events(&o, &o.lin, &o.claims).0.is_ok());
    // a term on an oracle the opening does not hold
    let mut lin = c.lin.clone();
    lin[0].terms[0].oracle = 3;
    assert_eq!(rec_events(&c, &lin, &c.claims), (b("linear claim term oracle"), 0));
    // linear claims in a layer opening
    let layer = super::tests::three();
    let cs: Vec<&Committed> = layer.coms.iter().collect();
    let mut rec = RecordingChain::new(chain());
    let e = open_lin(&cs, &layer.claims, &c.lin, &layer.p, &mut rec).err();
    assert_eq!((e, rec.events.len()), (Some(C2pError::BadInput("linear claim outside the proof-end opening")), 0));
}

#[test]
fn oracle_ids_refuse_in_the_wrong_opening_before_any_event() {
    let b = |s| C2pError::BadInput(s);
    // oracle 5 in a layer opening: the verifier side (a commit with oracle 5
    // and a layer field below 0x10000 is refused at commit as "layer")
    let c = super::tests::three();
    let p = c.p;
    let (pf, _) = c.prove();
    let mut refs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
    refs[0].cfg.oracle = 5;
    let mut rec = RecordingChain::new(chain());
    assert_eq!(verify(&refs, &c.claims, &p, &pf, &mut rec).err(), Some(b("oracle id")));
    assert_eq!(rec.events.len(), 0);
    let cell = cells(15, 1);
    let cfg = CommitCfg { layer: 3, oracle: 5, salted: true, zk: false, zk_e: false };
    assert_eq!(commit(&cell, Shape { log_n: 15, log_m: 6 }, cfg, &SEED, &p).err(), Some(b("layer")));
    // oracle 1 in O_end (refs only: a commit with oracle 1 cannot carry the O_end label field)
    let e = end_case(false, false, &[7u8; 32]);
    let (epf, _) = e.prove();
    let mut refs = e.refs();
    refs[0].cfg.oracle = 1;
    let mut rec = RecordingChain::new(chain());
    assert_eq!(verify_end_lin(&refs, &e.claims, &[], &e.p, &epf, &mut rec).err(), Some(b("oracle id")));
    assert_eq!(rec.events.len(), 0);
    // the statement screens: oracle ids 1-4 in an end statement, 5-7 in a layer statement
    let st = EndStatement { layout: EndLayout::Pe1x4096x16, hiding: false };
    assert_eq!(check_end_statement(&st, &refs, &Params::SETTLED), Err(b("oracle id")));
    let lst = C2pStatement { layout: Layout::Base, layer: 0, hiding: false };
    let er = e.refs();
    assert_eq!(check_statement(&lst, &er, &Params::SETTLED), Err(b("oracle id")));
    // a wrong label field in O_end
    let mut cfg5 = end_cfg(5, false);
    cfg5.layer = 0;
    assert_eq!(commit(&cells(14, 3), Shape { log_n: 14, log_m: 3 }, cfg5, &SEED, &e.p).err(), Some(b("layer")));
}

#[test]
fn the_end_statement_accepts_its_own_shapes_and_refuses_others() {
    for hiding in [false, true] {
        let st = EndStatement {
            layout: EndLayout::Test { model: Shape { log_n: 14, log_m: 3 }, boundary: Shape { log_n: 12, log_m: 2 } },
            hiding,
        };
        let refs: Vec<CommitmentRef> = st
            .shapes()
            .iter()
            .map(|&(o, s)| CommitmentRef { root: [0; 32], shape: s, cfg: st.cfg(o) })
            .collect();
        assert_eq!(check_end_statement(&st, &refs, &Params::SETTLED), Ok(()));
        let mut bad = refs.clone();
        bad[0].shape.log_m = 4;
        assert!(check_end_statement(&st, &bad, &Params::SETTLED).is_err());
        let mut bad = refs.clone();
        bad[1].cfg.salted = !bad[1].cfg.salted;
        assert!(check_end_statement(&st, &bad, &Params::SETTLED).is_err());
        assert!(check_end_statement(&st, &refs[..1], &Params::SETTLED).is_err());
        assert!(check_end_statement(&st, &refs, &small()).is_err(), "params differ");
    }
}

#[test]
fn r4_counts_the_linear_claims_before_the_mask_claims() {
    let c = end_case(true, true, &[7u8; 32]);
    let (pf, _) = c.prove();
    assert!(c.check(&pf).is_ok());
    // the mask claims are the last 3 of T2: gamma^(N_d + n_lin) onward
    let mut rec = RecordingChain::new(chain());
    let cs: Vec<&Committed> = c.coms.iter().collect();
    open_lin(&cs, &c.claims, &c.lin, &c.p, &mut rec).unwrap();
    let t2 = rec.events.iter().find(|e| e.tag == b"c2p/claims").unwrap();
    assert_eq!(&t2.bytes[t2.bytes.len() - (4 + 3 * (8 + 4 + 24 * 21 + 24))..][..4], &3u32.to_le_bytes());
}

#[test]
fn the_c2p_main_frame_id_is_c2000001_or_layer_shifted_8_and_refuses_256() {
    assert_eq!(c2p_main_frame_id(0), Ok(0xC200_0001));
    assert_eq!(c2p_main_frame_id(1), Ok(0xC200_0101));
    assert_eq!(c2p_main_frame_id(15), Ok(0xC200_0F01));
    assert_eq!(c2p_main_frame_id(255), Ok(0xC200_FF01));
    assert_eq!(c2p_main_frame_id(256), Err(C2pError::BadInput("layer index above 255 in the C2' main frame")));
}

#[test]
fn the_v144_test_layouts_match_the_candidate_table() {
    // (seq, layers, layout, model cells, model shape, boundary cells, boundary shape, ell_max)
    let cases = [
        (128u32, 1u32, EndLayout::Pe1x128x1, 597_688_320u64, (30u32, 6u32), 1_737_088u64, 21u32, 24u32),
        (128, 16, EndLayout::Pe1x128x16, 1_509_949_440, (31, 6), 1_740_928, 21, 25),
    ];
    for (seq, l, layout, mcells, (mn, mm), bcells, bn, emax) in cases {
        assert_eq!(model_cells(l), mcells);
        let m = model_slots(l);
        assert_eq!(m.len() as u32, 2 + 7 * l);
        assert_eq!(m.last().map(|s| s.offset + (1 << s.log_size)), Some(mcells));
        let b = boundary_slots_pe(seq, l);
        let end = b.iter().map(|s| s.offset + (1 << s.log_size)).max().unwrap();
        assert_eq!(end, bcells);
        assert_eq!(b.len() as u32, 3 + 5 + 1 + 2 * l + 1);
        let at = |n: &str| b.iter().find(|s| s.name == n).unwrap().offset;
        assert_eq!(at("rowscale_mult"), 0);
        assert_eq!(at("x0"), 524_288);
        assert_eq!(at("msc"), 786_432);
        assert_eq!(at("logit_col_0"), 1_048_576);
        assert_eq!(at("logit_col_4"), 1_048_576 + 4 * 131_072);
        assert_eq!(at("logit_limb_mult"), 1_703_936);
        assert_eq!(at("rowscale_vec_0"), 1_736_704);
        assert_eq!(at("rowscale_vec_1"), 1_736_704 + 128);
        assert!(b.iter().all(|s| s.offset % (1 << s.log_size) == 0));
        let st = EndStatement { layout, hiding: true };
        assert_eq!(
            st.shapes(),
            vec![
                (5, Shape { log_n: mn, log_m: mm }),
                (6, Shape { log_n: bn, log_m: 3 }),
                (7, Shape { log_n: emax + 1, log_m: 1 })
            ]
        );
        assert_eq!(model_cells(l) + (1 << 15) <= 1u64 << mn, true);
        assert!(bcells + (1 << 12) <= 1u64 << bn);
        assert_eq!(Shape { log_n: mn, log_m: mm }.ell().max(bn - 3), emax);
    }
    // the S = 4096 table is the same rule
    assert_eq!(boundary_slots_pe(4096, 16), boundary_slots(16));
}

#[test]
fn a_tree_domain_id_of_0x100_or_more_is_refused_by_name() {
    let want = Err(C2pError::BadInput("tree_domain id out of range"));
    assert_eq!(check_base_domain_id(0xFF), Ok(()));
    assert_eq!(check_base_domain_id(0x100), want);
    assert_eq!(check_tail_domain_ids(0, 0xFFFF), Ok(()));
    assert_eq!(check_tail_domain_ids(1 << 16, 0xFF), Ok(()));
    assert_eq!(check_tail_domain_ids(1 << 16, 0x100), want, "round 256 aliases o");
    assert_eq!(check_tail_domain_ids(0x100 << 16, 1), want, "o = 256 aliases");
    // commit and verify refuse it at their own call sites
    let c = end_case(false, false, &[7u8; 32]);
    let cl = cells(14, 1);
    let cfg = CommitCfg { layer: 0, oracle: 0x100, salted: true, zk: false, zk_e: false };
    assert_eq!(commit(&cl, Shape { log_n: 14, log_m: 3 }, cfg, &[7u8; 32], &c.p).err(), want.clone().err());
    let (pf, _) = c.prove();
    let mut refs = c.refs();
    assert!(!refs.is_empty());
    refs[0].cfg.oracle = 0x100;
    let mut tr = chain();
    assert_eq!(verify_end_lin(&refs, &c.claims, &c.lin, &c.p, &pf, &mut tr).err(), Some(C2pError::BadInput("oracle id")), "the oracle id screen fires first");
}
