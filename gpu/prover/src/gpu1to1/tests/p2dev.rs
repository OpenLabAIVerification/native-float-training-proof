#![cfg(test)]
//! P2GPU: the exact-cast witness twin (s2a1) against today's phase-1 columns
//! (`harness::phase1`, the reference for the device phase 1), at the production
//! limb width RT = 24. `cfg(all(test, feature = "cuda_kernels"))`.

use super::ak3::{layer, wit};
use crate::gpu1to1::s2a1::{self, CastType, DevCodeTable, DevWitness, Params, TwinStream};
use zkml_reduction::fasr_next::cast_exact::*;
use zkml_reduction::fasr_next::field::canon;
use zkml_reduction::fasr_next::harness::phase1;
use zkml_verifier::fasr_next::*;

const RT: u32 = 24;

fn q(ty: u8, grid: u8, tie: u8, f: u32, sat: u8) -> CastQuantizer {
    CastQuantizer { ty, grid, tie, zero: ZERO_Z1, f, saturable: sat }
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

fn first_diff<T: PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("{what}: len {} vs {}", a.len(), b.len()));
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Err(format!("{what}: first diff at {i}: {:?} vs {:?}", a[i], b[i])),
        None => Ok(()),
    }
}

/// One instance: the twin's columns equal the host phase 1 (atoms, codes, every limb of every leg).
fn compare(name: &str, i: CastInst, params: Params, seed: u64) -> Result<usize, String> {
    let n = 1usize << i.n();
    let mut g = Lcg(seed);
    let ws: Vec<i128> = (0..n).map(|_| (g.next() % (1 << 22)) as i128 - (1 << 21)).collect();
    let wt = wit(&i, &ws, &[]);
    let st = layer(vec![i.clone()], RT);
    let mut ph = phase1(&st, std::slice::from_ref(&wt), &[]);
    let hc = ph.host_cols();
    // device
    let s = TwinStream::compute().map_err(|e| format!("stream {e:?}"))?;
    let mut t = DevCodeTable::alloc(params).map_err(|e| format!("alloc {e:?}"))?;
    t.build(s).map_err(|e| format!("table {e:?}"))?;
    let wf: Vec<u64> = wt.w.iter().map(|&b| canon(b)).collect();
    let mut dw = DevWitness::alloc(params, n).map_err(|e| format!("alloc w {e:?}"))?;
    dw.begin_batch(s).map_err(|e| format!("begin {e:?}"))?;
    dw.load(&wf, s).map_err(|e| format!("load {e:?}"))?;
    dw.build(&t, s).map_err(|e| format!("build {e:?}"))?;
    let e = dw.err_word(s).map_err(|e| format!("err {e:?}"))?;
    if e != 0 {
        return Err(format!("{name}: device refused {e:#x}"));
    }
    let h = dw.download(s).map_err(|e| format!("download {e:?}"))?;
    let mut k = 0;
    let codes_h: Vec<u32> = wt.codes.iter().map(|&c| c as u32).collect();
    first_diff(&format!("{name} codes"), &h.codes, &codes_h)?;
    let atoms: Vec<Vec<u64>> = hc.atoms[0].iter().map(|c| c.iter().map(|&b| canon(b)).collect()).collect();
    first_diff(&format!("{name} atom w"), &atoms[0], &wf)?;
    for j in 0..4 {
        if j >= 2 && !i.sat() {
            break;
        }
        first_diff(&format!("{name} atom ls[{j}]"), &h.ls[j], &atoms[1 + j])?;
        k += 1;
    }
    let spec = params.trees();
    let want: usize = hc.limbs[0].iter().map(|l| l.len()).sum();
    if want != spec.len() {
        return Err(format!("{name}: phase 1 has {want} limb columns, the twin {} trees", spec.len()));
    }
    for (ti, ts) in spec.iter().enumerate() {
        let leg = ts.leg as usize - 1;
        let col: Vec<u64> = hc.limbs[0][leg][ts.limb as usize].iter().map(|&b| canon(b)).collect();
        first_diff(&format!("{name} tree {ti} (leg {} limb {})", ts.leg, ts.limb), &h.trees[ti], &col)?;
        k += 1;
    }
    Ok(k)
}

#[test]
fn p2dev_twin_equals_phase1_columns() {
    let mut tot = 0;
    // (kind, quantizer, w_mode, grid version for the twin key)
    let cases: Vec<(&str, CastInst, u8)> = vec![
        ("v3 fp8 OCP448 sat f22 committed", inst(cast_kind::N1_WIDE, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 1), WMODE_COMMITTED, 10), 3),
        ("v3 fp8 OCP448 nonsat f22 virtual", inst(cast_kind::H, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 0), WMODE_VIRTUAL, 10), 3),
        ("v2 fp8 PIERRE480 sat f22", inst(cast_kind::N1_WIDE, q(TYPE_FP8, GRID_PIERRE480, TIE_AWAY, 22, 1), WMODE_COMMITTED, 10), 2),
        ("bf16 nonsat f26", inst(cast_kind::X3, q(TYPE_BF16, GRID_PIERRE_BF16, TIE_AWAY, 26, 0), WMODE_VIRTUAL, 10), 3),
    ];
    for (k, (name, i, ver)) in cases.into_iter().enumerate() {
        let ty = if i.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
        let p = Params::at_version(ty, i.p.q.f, i.sat(), ver).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        match compare(name, i, p, 0xA11C_E000 + k as u64) {
            Ok(c) => {
                eprintln!("P2DEV_TWIN {name}: {c} columns equal");
                tot += c;
            }
            Err(e) => panic!("P2DEV_TWIN_FAIL {name}: {e}"),
        }
    }
    eprintln!("P2DEV_TWIN_PASS columns={tot}");
}

/// The requant twin (s2a2) against today's host form-H witness and phase-1 legs at the production key
/// (dmb 32, qb 31, split 24).
#[test]
fn p2dev_requant_twin_equals_phase1() {
    use super::ak3::layer_r;
    use crate::gpu1to1::s2a2::{self, DevReq, Shape, TwinStream as RTs};
    use zkml_reduction::fasr_next::field::embed_i128;
    use zkml_reduction::fasr_next::harness::req_witness_honest;
    use zkml_reduction::fasr_next::requant::ReqInst;
    let (nv, rv) = (10u32, 4u32);
    let n = 1usize << nv;
    let mut g = Lcg(0xB16_B00B5);
    let d: Vec<u64> = (0..1usize << rv).map(|_| g.next() % (1 << 20) + 1).collect();
    let z: Vec<i128> = (0..n).map(|_| (g.next() % (1 << 31)) as i128 - (1 << 30)).collect();
    let ri = ReqInst {
        p: ReqParams {
            head: 0,
            out_frac: 22,
            num_frac: 22,
            dmb: REQ_DMB,
            qb: REQ_QB,
            n_vars: nv,
            order: REQ_ORDER_AVN,
            form: REQ_FORM_H,
        },
        row_vars: rv,
        d: d.clone(),
    };
    let rw = req_witness_honest(&ri, RT, &z, &ri.d);
    let st = layer_r(Vec::new(), vec![ri]);
    let mut ph = phase1(&st, &[], std::slice::from_ref(&rw));
    let hc = ph.host_cols();
    let p = s2a2::Params::new(REQ_DMB, REQ_QB).expect("v1 key");
    let sh = Shape::new(nv, rv).expect("shape");
    let s = RTs::compute().expect("stream");
    let mut dv = DevReq::alloc(p, sh).expect("alloc");
    let zc: Vec<u64> = z.iter().map(|&x| canon(embed_i128(x))).collect();
    dv.load(&d, &zc, s).expect("load");
    dv.enqueue(s).expect("enqueue");
    assert_eq!(dv.err_word(s).expect("err"), 0, "device refused");
    let h = dv.download(s).expect("download");
    let cw = |c: &Vec<zkml_reduction::fasr_next::field::B>| -> Vec<u64> { c.iter().map(|&b| canon(b)).collect() };
    for (k, name) in ["sigma", "m_lo", "m_hi", "a_lo", "b_lo"].iter().enumerate() {
        first_diff(&format!("committed column {name}"), h.col(k), &cw(&rw.cols[k])).unwrap_or_else(|e| panic!("P2DEV_REQ_FAIL {e}"));
    }
    let legs = [s2a2::C_MLO, s2a2::C_MHI, s2a2::C_ALO, s2a2::C_AHI, s2a2::C_BLO, s2a2::C_BHI];
    for (t, &c) in legs.iter().enumerate() {
        first_diff(&format!("leg {t}"), h.col(c), &cw(&hc.req_legs[0][t])).unwrap_or_else(|e| panic!("P2DEV_REQ_FAIL {e}"));
    }
    eprintln!("P2DEV_REQ_PASS n={n} 5 committed columns and 6 legs equal");
}

/// The device `M_R` histogram over the twin's limb columns equals the host `phase1_c` `M_R` of the same layer
/// (several casts, a requant head is covered by the requant test's legs).
#[test]
fn p2dev_mr_hist_equals_phase1() {
    use crate::gpu1to1::ak3::Eng;
    use crate::gpu1to1::p2dev::{MrCol, mr_hist};
    let cases: Vec<(CastInst, u8)> = vec![
        (inst(cast_kind::N1_WIDE, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 1), WMODE_COMMITTED, 12), 3),
        (inst(cast_kind::H, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 0), WMODE_VIRTUAL, 12), 3),
        (inst(cast_kind::X3, q(TYPE_BF16, GRID_PIERRE_BF16, TIE_AWAY, 26, 0), WMODE_VIRTUAL, 12), 3),
    ];
    let mut g = Lcg(0x31_7AB);
    let insts: Vec<CastInst> = cases.iter().map(|c| c.0.clone()).collect();
    let wits: Vec<_> = insts
        .iter()
        .map(|i| {
            let ws: Vec<i128> = (0..1usize << i.n()).map(|_| (g.next() % (1 << 22)) as i128 - (1 << 21)).collect();
            wit(i, &ws, &[])
        })
        .collect();
    let st = layer(insts.clone(), RT);
    let mut ph = phase1(&st, &wits, &[]);
    let host_mr: Vec<u64> = ph.host_cols().mr.to_vec();
    let eng = Eng::new().expect("engine");
    let s = TwinStream::compute().expect("stream");
    let mut keep: Vec<DevWitness> = Vec::new();
    let mut cols: Vec<MrCol> = Vec::new();
    for ((i, ver), wt) in cases.iter().zip(&wits) {
        let ty = if i.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
        let p = Params::at_version(ty, i.p.q.f, i.sat(), *ver).expect("key");
        let n = 1usize << i.n();
        let mut t = DevCodeTable::alloc(p).expect("table alloc");
        t.build(s).expect("table");
        let wf: Vec<u64> = wt.w.iter().map(|&b| canon(b)).collect();
        let mut dw = DevWitness::alloc(p, n).expect("alloc");
        dw.begin_batch(s).expect("begin");
        dw.load(&wf, s).expect("load");
        dw.build(&t, s).expect("build");
        assert_eq!(dw.err_word(s).expect("err"), 0, "device refused");
        let legs = i.legs(RT);
        for (ti, ts) in p.trees().iter().enumerate() {
            cols.push(MrCol { ptr: dw.tree_ptr(ti), n, b: legs[ts.leg as usize - 1][ts.limb as usize] });
        }
        keep.push(dw);
    }
    let dev_mr = mr_hist(&eng, &cols, RT, &st.widths()).unwrap_or_else(|e| panic!("P2DEV_MR_FAIL {e}"));
    first_diff("M_R", &dev_mr, &host_mr).unwrap_or_else(|e| panic!("P2DEV_MR_FAIL {e}"));
    eprintln!("P2DEV_MR_PASS columns={} words={} total={}", cols.len(), dev_mr.len(), dev_mr.iter().sum::<u64>());
}

/// The device holder at version 4: the arena slots of every held cast stack and the code stacks equal the
/// host phase-1 stacks (edge `w`: both ends of every live table row, so the saturation and boundary codes
/// are hit), and `col_evals` of those columns at a random point equals the host MLE.
#[test]
fn p2dev_arena_slots_code_slots_and_col_evals_equal_host() {
    use crate::gpu1to1::p2dev::build_casts;
    use zkml_reduction::fasr_next::field::gl3::Gl3;
    use zkml_reduction::fasr_next::field::{ChallengeField, B, embed_i128, table_mle};
    let mk = |kind: u8, qz: CastQuantizer, mode: u8, n: u32| inst(kind, qz, mode, n);
    let casts: Vec<CastInst> = vec![
        mk(cast_kind::N1_WIDE, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 1), WMODE_COMMITTED, 10),
        mk(cast_kind::X2, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 0), WMODE_VIRTUAL, 10),
        mk(cast_kind::X3, q(TYPE_BF16, GRID_PIERRE_BF16, TIE_AWAY, 26, 0), WMODE_VIRTUAL, 9),
    ];
    let mut g = Lcg(0xED6E);
    let wits: Vec<_> = casts
        .iter()
        .map(|i| {
            let n = 1usize << i.n();
            let mut ws: Vec<i128> = Vec::new();
            for r in i.table.rows.iter().filter(|r| r.sp == 1 || r.sn == 1 || r.lo <= r.hi) {
                if r.lo <= r.hi {
                    ws.push(r.lo as i128);
                    ws.push(r.hi as i128);
                }
            }
            ws.truncate(n);
            while ws.len() < n {
                ws.push((g.next() % (1 << 20)) as i128 - (1 << 19));
            }
            wit(i, &ws, &[])
        })
        .collect();
    let st = LayerStmt { layer: 3, rt: RT, policy: 0, casts: casts.clone(), reqs: Vec::new(), exp: None, c2p: true, version: 4 };
    let (map, log_n, _) = zkml_reduction::skel::full::c2p_main(&st);
    let mut ph = phase1(&st, &wits, &[]);
    let mut dc = build_casts(&st, &wits, &map, log_n, 4, true).expect("build").expect("held");
    assert!(dc.held.iter().all(|&h| h), "every cast is held");
    // values at a random point, before the arena is taken
    let mut pt = |n: usize| -> Vec<Gl3> {
        (0..n).map(|_| Gl3::from_coords(&[B::from(g.next() % P_T), B::from(g.next() % P_T), B::from(g.next() % P_T)]).unwrap()).collect()
    };
    let mut checks: Vec<(CommitId, Vec<usize>, usize, Vec<B>)> = Vec::new();
    let mut ids: Vec<CommitId> = (0..casts.len()).map(CommitId::CastStack).collect();
    ids.extend(st.cast_depths().into_iter().map(CommitId::Code));
    for id in ids {
        let mut cols: Vec<_> = map.main.slots.iter().filter(|x| x.id == id).collect();
        cols.sort_by_key(|x| x.slot);
        if cols.is_empty() {
            continue;
        }
        let n = cols[0].log_size as usize;
        let slots: Vec<usize> = cols.iter().map(|c| c.slot).collect();
        let z = pt(n);
        let got = dc.col_evals::<Gl3>(&map, id, &slots, &z).expect("held id").unwrap_or_else(|e| panic!("P2DEV_ARENA_FAIL {e}"));
        let (msg, _) = ph.oracle.msgs.get(&id).expect("host stack");
        for (j, &sl) in slots.iter().enumerate() {
            let col = &msg[sl << n..(sl + 1) << n];
            let want = table_mle::<Gl3>(col, &z).expect("mle");
            assert_eq!(got[j], want, "P2DEV_ARENA_FAIL col_evals {id:?} slot {sl}");
        }
        checks.push((id, slots, n, Vec::new()));
    }
    let arena = dc.take_arena().expect("arena");
    let cells = arena.download_on(dc.eng().stream()).expect("download");
    for (id, slots, n, _) in &checks {
        let (msg, _) = ph.oracle.msgs.get(id).expect("host stack");
        for &sl in slots {
            let off = map.main.find(*id, sl).expect("slot").offset as usize;
            let want: Vec<u64> = msg[sl << n..(sl + 1) << n].iter().map(|&b| canon(b)).collect();
            first_diff(&format!("arena {id:?} slot {sl}"), &cells[off..off + (1usize << n)], &want)
                .unwrap_or_else(|e| panic!("P2DEV_ARENA_FAIL {e}"));
        }
    }
    let _ = embed_i128(0);
    eprintln!("P2DEV_ARENA_PASS stacks={} slots={}", checks.len(), checks.iter().map(|c| c.1.len()).sum::<usize>());
}

const P_T: u64 = 0xFFFF_FFFF_0000_0001;
