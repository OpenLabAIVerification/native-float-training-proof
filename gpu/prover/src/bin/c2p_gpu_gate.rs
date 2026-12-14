//! B1 byte gate of the GPU C2' prover (`zkml_proto::c2p_gpu`, `cuda/c2p`).
//! For the same cells, claims, seed and transcript init, the GPU opening bytes
//! must equal the RPCS reference bytes (`fasr_next::c2p::pcs`, separate
//! author), the 2 transcripts must end equal, RPCS-V (`fasr_next::c2p_verify`,
//! separate author) must accept the GPU bytes and refuse 1-byte tampers.
//! Optionally writes a replay tape for the nvcc harness (`c2p_harness
//! opentape`), which runs the planted mutants without a cargo build.
//!
//! Usage (needs `--features c2p_test_seed,skel`; c2p_test_seed implies cuda_kernels):
//!   c2p_gpu_gate gate <name> <salted 0|1> <zk 0|1|e> <log_n:log_m> ... [--tape <path>]
//!       (zk e: mode 7, H1-K3E) [--reftape <tape>: reference bytes when the
//!       reference refuses a hiding opening below its floor, spec 10.21 rule 5;
//!       RPCS-V must then refuse by the floor name]
//!   c2p_gpu_gate kat7 <c2p_kat_open_h1k3e_v1.txt>   GPU bytes vs the reference KAT
//!   c2p_gpu_gate defer <name> <salted> <zk 0|e> <n_g> <L> <log_n:log_m> ...   deferred openings
//!   c2p_gpu_gate layout <c2p_kat_end_layout_v1.txt>   PE(1, 4096, 16) slot table vs the KAT
//!   c2p_gpu_gate negend                           O_end refusals by name
//!   c2p_gpu_gate pecommit <0|e>                   model (31, 6) from resident slots = host slots
//!   c2p_gpu_gate katend <c2p_kat_end_open_m*_v1.txt> <kin>   O_end (oracles 5, 6, 7) vs the KAT
//!   c2p_gpu_gate big <name> <log_n:log_m> ...     GPU only (no reference)
//!   c2p_gpu_gate bigz <name> <salted> <zk 0|1|e> <log_n:log_m> ... [--tabfree N]   GPU only, any
//!       mode, C2P_PHASE / C2P_MEM lines and the own device peak
//!   c2p_gpu_gate neg                              1 negative test per refusal path
//!   c2p_gpu_gate gaps <name> <log_n> <log_m>      slots entry vs host entry with gaps in 3+ chunks
//!   c2p_gpu_gate tabfree <name> <salted> <zk> <log_n:log_m> ...   reduction levels released
//!       after each fold give the same bytes; released f levels scrubbed (read back)
//!   c2p_gpu_gate bench <iters> <log_n:log_m> ...  GPU only: commit (host and
//!       device entry of the main) and opening times per iteration (bench box
//!       rows only), then 1 RPCS-V verify
//! Last line: C2P_GPU_GATE PASS|FAIL.

#[cfg(all(feature = "c2p_test_seed", feature = "skel"))]
mod gate {
    use sha2::{Digest as _, Sha256};
    use std::fmt::Write as _;
    use zkml_proto::c2p_gpu::{self, DevSlot, GpuCommitment, GpuError, GpuSeed, Slot, TestDeviceCells};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{self, Claim, CommitCfg, Committed, Shape, Subcube};
    use zkml_reduction::fasr_next::c2p_verify::{gf, verify as v};
    use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
    use zkml_reduction::fasr_next::fs::{ext_bytes, Blake3Chain, FsChain, RecordingChain, Tag, KIND_ABSORB};
    use zkml_reduction::goldilocks::{eq_weights_serial, Goldilocks3 as Gl3};

    const LAYER: u32 = 5;
    const LABEL: &[u8] = b"b1-c2p-gpu-gate";

    struct Mix(u64);
    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn canon(&mut self) -> u64 {
            let x = self.next();
            if x >= P { x - P } else { x }
        }
        fn e(&mut self) -> Gl3 {
            let c = [B::from(self.canon()), B::from(self.canon()), B::from(self.canon())];
            Gl3::from_coords(&c).expect("3 coords")
        }
    }

    fn hex(b: &[u8]) -> String {
        b.iter().fold(String::new(), |mut s, x| {
            let _ = write!(s, "{x:02x}");
            s
        })
    }

    fn sha(b: &[u8]) -> String {
        hex(&Sha256::digest(b))
    }

    fn cells_of(seed: u64, log_n: u32) -> Vec<u64> {
        let mut m = Mix(seed);
        (0..1u64 << log_n).map(|_| m.canon()).collect()
    }

    fn claim_value(cells: &[u64], off: u64, point: &[Gl3]) -> Gl3 {
        let eq = eq_weights_serial(point);
        eq.iter().zip(&cells[off as usize..]).map(|(e, &c)| *e * Gl3::from_base(B::from(c))).sum()
    }

    /// The claim set of 1 commitment: a half slot (unless `small`), 2 small
    /// slots (one under `m` cells), a duplicate and a nested slot.
    fn claims_of(x: usize, cells: &[u64], log_n: u32, small: bool) -> Vec<Claim<Gl3>> {
        let mut m = Mix(0xC1A1_0000 + x as u64);
        let n = 1u64 << log_n;
        let mut slots: Vec<(u64, u32)> = Vec::new();
        if !small {
            slots.push((0, log_n - 1));
        }
        slots.push((n / 2 + 64, 6));
        slots.push((n / 2 + 1024, 3));
        slots.push((4096, 9));
        slots.push((n / 4, (log_n - 4).min(20)));
        let mut out = Vec::new();
        for (off, ls) in slots {
            let point: Vec<Gl3> = (0..ls).map(|_| m.e()).collect();
            let value = claim_value(cells, off, &point);
            out.push(Claim { slot: Subcube { offset: off, log_size: ls }, point, value });
        }
        let dup = out[1].clone();
        out.push(dup);
        out
    }

    fn rpcsv_claims(cs: &[Claim<Gl3>]) -> Vec<v::Claim> {
        let e = |x: Gl3| gf::E::from_bytes(&ext_bytes(&[x])).expect("canonical");
        cs.iter()
            .map(|c| v::Claim {
                offset: c.slot.offset,
                log_size: c.slot.log_size,
                point: c.point.iter().map(|&x| e(x)).collect(),
                value: e(c.value),
            })
            .collect()
    }

    fn chain(hiding: u8) -> Blake3Chain {
        Blake3Chain::new_versioned(3, LABEL, hiding, Gl3::FIELD_ID, &[0u8; 32])
    }

    struct Setup {
        shapes: Vec<Shape>,
        cfgs: Vec<CommitCfg>,
        cells: Vec<Vec<u64>>,
        cell_seeds: Vec<u64>,
        claims: Vec<Vec<Claim<Gl3>>>,
        ell_max: u32,
    }

    fn setup(dims: &[(u32, u32)], salted: bool, zk: bool, small: bool) -> Setup {
        setup_e(dims, salted, zk, false, small)
    }

    fn setup_e(dims: &[(u32, u32)], salted: bool, zk: bool, zk_e: bool, small: bool) -> Setup {
        let mut s = Setup { shapes: vec![], cfgs: vec![], cells: vec![], cell_seeds: vec![], claims: vec![], ell_max: 0 };
        for (x, &(log_n, log_m)) in dims.iter().enumerate() {
            let shape = Shape { log_n, log_m };
            let cfg = CommitCfg { layer: LAYER, oracle: x as u32 + 1, salted, zk, zk_e };
            let seed = 0xB100_0000 + x as u64;
            let mut cells = cells_of(seed, log_n);
            if zk {
                let start = pcs::pad_slot_start(shape, cfg) as usize;
                cells[start..].iter_mut().for_each(|c| *c = 0);
            }
            s.claims.push(claims_of(x, &cells, log_n, small));
            s.ell_max = s.ell_max.max(log_n - log_m);
            s.shapes.push(shape);
            s.cfgs.push(cfg);
            s.cells.push(cells);
            s.cell_seeds.push(seed);
        }
        if zk {
            s.claims.push(Vec::new());
        }
        s
    }

    fn statement(s: &Setup, roots: &[[u8; 32]]) -> (v::Statement, Vec<v::Commitment>) {
        statement_l(s, roots, LAYER)
    }

    fn statement_l(s: &Setup, roots: &[[u8; 32]], layer: u32) -> (v::Statement, Vec<v::Commitment>) {
        let mode = s.cfgs[0].mode();
        let mut shapes: Vec<v::Shape> =
            s.shapes.iter().zip(&s.cfgs).map(|(sh, c)| v::Shape { log_n: sh.log_n, log_m: sh.log_m, oracle: c.oracle }).collect();
        if s.cfgs[0].zk_e {
            shapes.push(v::Shape { log_n: s.ell_max + 1, log_m: 1, oracle: 4 });
        } else if s.cfgs[0].zk {
            shapes.push(v::Shape { log_n: s.ell_max + 2, log_m: 2, oracle: 4 });
        }
        let st = v::Statement {
            field_id: v::FIELD_GF3,
            regime: v::Regime::Unique,
            params: v::SETTLED,
            layer,
            mode,
            shapes: shapes.clone(),
        };
        let cs = shapes
            .iter()
            .zip(roots)
            .map(|(sh, r)| v::Commitment { root: *r, log_n: sh.log_n, log_m: sh.log_m, layer, oracle: sh.oracle, mode })
            .collect();
        (st, cs)
    }

    fn rpcsv(s: &Setup, roots: &[[u8; 32]], proof: &[u8], hiding: u8) -> Result<(), String> {
        let (st, cs) = statement(s, roots);
        let cl: Vec<Vec<v::Claim>> = s.claims.iter().map(|c| rpcsv_claims(c)).collect();
        let mut tv = chain(hiding);
        let r = if v::check_settled(&st).is_ok() {
            v::verify(&mut tv, &st, &st.params, &cs, &cl, proof)
        } else {
            v::verify_test(&mut tv, &st, &st.params, &cs, &cl, proof)
        };
        r.map_err(|e| format!("{:?}: {}", e.site, e.why))
    }

    fn gpu_open(s: &Setup, seed: &mut [u8; 32], p: &Params, hiding: u8) -> Result<(Vec<[u8; 32]>, Vec<u8>, [u8; 32]), String> {
        let gs = GpuSeed::from_bytes_for_test(seed).map_err(|e| format!("{e:?}"))?;
        let mut gc = Vec::new();
        for x in 0..s.shapes.len() {
            gc.push(GpuCommitment::commit(&gs, &s.cells[x], s.shapes[x], s.cfgs[x], p).map_err(|e| format!("commit {x}: {e:?}"))?);
        }
        if s.cfgs[0].zk_e {
            gc.push(GpuCommitment::commit_zk_mask_e(&gs, s.ell_max, LAYER, p).map_err(|e| format!("mask: {e:?}"))?);
        } else if s.cfgs[0].zk {
            gc.push(GpuCommitment::commit_zk_mask(&gs, s.ell_max, LAYER, p).map_err(|e| format!("mask: {e:?}"))?);
        }
        let roots: Vec<[u8; 32]> = gc.iter().map(|c| c.root()).collect();
        let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
        let mut tg = chain(hiding);
        let b = c2p_gpu::open(&refs, &s.claims, p, &mut tg).map_err(|e| format!("open: {e:?}"))?;
        Ok((roots, b, tg.digest()))
    }

    fn check(ok: &mut bool, name: &str, pass: bool, detail: String) {
        println!("{} {name} {detail}", if pass { "CHECK OK" } else { "CHECK FAIL" });
        *ok &= pass;
    }

    /// Digit runs of a refusal text become '#': the site stays, round and leaf go.
    fn norm(m: &str) -> String {
        let mut o = String::new();
        let mut d = false;
        for c in m.chars() {
            if c.is_ascii_digit() {
                if !d {
                    o.push('#');
                }
                d = true;
            } else {
                d = false;
                o.push(c);
            }
        }
        o
    }

    const SC0: &str = "ScReduce: round #";
    const BASE: &str = "BaseOpen: X# leaf #: path";
    const TAIL: &str = "TailOpen: g# leaf #: path";
    const ROWV: &str = "RowVals: sum kappa u w != sigma";
    const DRED: &str = "DeferReduce: round #";

    /// Flip 1 bit at 5 positions: byte 0 must refuse at the first sum-check
    /// round, the others at a Merkle path of the base or tail openings.
    fn tamper(ok: &mut bool, s: &Setup, roots: &[[u8; 32]], b: &[u8], hiding: u8) {
        for (i, pos) in [0, b.len() / 7, b.len() / 3, b.len() / 2, b.len() - 1].into_iter().enumerate() {
            let mut t = b.to_vec();
            t[pos] ^= 0x01;
            let r = rpcsv(s, roots, &t, hiding);
            let pass = match &r {
                Err(m) if i == 0 => norm(m) == SC0,
                Err(m) => norm(m) == BASE || norm(m) == TAIL,
                Ok(()) => false,
            };
            check(ok, "TAMPER", pass, format!("byte {pos}: {}", r.err().unwrap_or_else(|| "ACCEPTED".into())));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tape(path: &str, s: &Setup, seed: &[u8; 32], p: &Params, roots: &[[u8; 32]], ev: &[zkml_reduction::fasr_next::fs::Event], proof: &[u8], vr: i32) {
        let mut t = String::new();
        let _ = writeln!(t, "TAPE v1");
        let _ = writeln!(t, "VR {vr}");
        let _ = writeln!(
            t,
            "PARAMS {} {} {} {} {} {} {} {}",
            p.rate0(), p.rate_tail(), p.fold(), p.final_log(), p.sec_bits(), p.ood(), p.t0(), p.t_tail()
        );
        let _ = writeln!(t, "SEED {}", hex(seed));
        for x in 0..s.shapes.len() {
            let (sh, c) = (s.shapes[x], s.cfgs[x]);
            let _ = writeln!(
                t,
                "COMMIT {} {} {} {} {} {} {} {:#x} {}",
                x, sh.log_n, sh.log_m, c.layer, c.oracle, c.salted as u8, c.zk as u8, s.cell_seeds[x], hex(&roots[x])
            );
        }
        if s.cfgs[0].zk_e {
            let _ = writeln!(t, "ZKE 1");
        }
        if s.cfgs[0].zk {
            let _ = writeln!(t, "MASK {} {} {}", s.ell_max, LAYER, hex(&roots[s.shapes.len()]));
        }
        for (x, cs) in s.claims.iter().enumerate() {
            for c in cs {
                let _ = writeln!(t, "CLAIM {} {} {} {} {}", x, c.slot.offset, c.slot.log_size, hex(&ext_bytes(&c.point)), hex(&ext_bytes(&[c.value])));
            }
        }
        for e in ev {
            let k = if e.kind == KIND_ABSORB { 'A' } else { 'S' };
            let _ = writeln!(t, "EV {k} {} {}", String::from_utf8_lossy(e.tag), hex(&e.bytes));
        }
        let _ = writeln!(t, "PROOF {} {} {}", proof.len(), sha(proof), hex(proof));
        std::fs::write(path, t).expect("tape write");
        println!("TAPE {path} events={} proof_sha256={}", ev.len(), sha(proof));
    }

    /// Montgomery words of the canonical `cells`, and the slots that cover the
    /// non-zero runs of it in odd-sized pieces (gaps stay 0).
    fn slot_layout(cells: &[u64]) -> (Vec<B>, Vec<(u64, usize, usize)>) {
        let base: Vec<B> = cells.iter().map(|&c| B::from(c)).collect();
        let (mut runs, mut i) = (Vec::new(), 0usize);
        while i < cells.len() {
            if cells[i] == 0 {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < cells.len() && j - i < 4099 && cells[j] != 0 {
                j += 1;
            }
            runs.push((i as u64, i, j - i));
            i = j;
        }
        (base, runs)
    }

    /// Canonical words to arkworks Montgomery words (`to`), or back.
    fn mont_in_place(cells: &mut [u64], to: bool) {
        use rayon::prelude::*;
        cells.par_iter_mut().for_each(|c| {
            // SAFETY: B is one u64 word (checked by the API at its first use).
            *c = if to { unsafe { std::mem::transmute::<B, u64>(B::from(*c)) } } else { canon(unsafe { std::mem::transmute::<u64, B>(*c) }) };
        });
    }

    fn commit_by_slots<'s>(
        gs: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        let (base, runs) = slot_layout(cells);
        let slots: Vec<Slot<'_>> = runs.iter().map(|&(o, a, l)| Slot { offset: o, cells: &base[a..a + l] }).collect();
        GpuCommitment::commit_slots(gs, &slots, shape, cfg, p)
    }

    /// The same runs as `commit_by_slots`, from a device copy of the cells
    /// (Montgomery words if `mont`): the resident-weights entry.
    fn commit_by_dev_slots<'s>(
        gs: &'s GpuSeed,
        cells: &[u64],
        shape: Shape,
        cfg: CommitCfg,
        p: &Params,
        mont: bool,
    ) -> Result<GpuCommitment<'s>, GpuError> {
        let (_, runs) = slot_layout(cells);
        let mut words = cells.to_vec();
        if mont {
            mont_in_place(&mut words, true);
        }
        let d = TestDeviceCells::new(&words)?;
        // SAFETY: each run lies inside the uploaded buffer; d outlives the call.
        let slots: Vec<DevSlot> =
            runs.iter().map(|&(o, a, l)| DevSlot { offset: o, ptr: unsafe { d.ptr().add(a) }, len: l as u64 }).collect();
        unsafe { GpuCommitment::commit_dev_slots(gs, &slots, mont, shape, cfg, p) }
    }

    fn refused(ok: &mut bool, name: &str, r: Result<(), GpuError>, want: &str) {
        let pass = matches!(&r, Err(GpuError::Refused(m)) if m.contains(want));
        check(ok, name, pass, format!("want Refused(..{want}..) got {r:?}"));
    }

    /// 1 negative test per refusal path of the API (fresh check Y1, Y2, Y5, N3, N4),
    /// then 1 honest opening that RPCS-V accepts (no sticky fault, no exit).
    fn neg(ok: &mut bool, p: &Params) {
        let dims = [(20, 6), (14, 3), (17, 3)];
        let s = setup(&dims, false, false, false);
        let seed: [u8; 32] = std::array::from_fn(|i| i as u8 ^ 0x3C);
        let gs = GpuSeed::from_bytes_for_test(&mut seed.clone()).expect("seed");
        let com = |x: usize, cells: &[u64], cfg: CommitCfg| GpuCommitment::commit(&gs, cells, s.shapes[x], cfg, p);
        let all: Vec<GpuCommitment<'_>> = (0..3).map(|x| com(x, &s.cells[x], s.cfgs[x]).expect("commit")).collect();
        let refs: Vec<&GpuCommitment<'_>> = all.iter().collect();
        let open = |cs: &[&GpuCommitment<'_>], cl: &[Vec<Claim<Gl3>>]| c2p_gpu::open(cs, cl, p, &mut chain(0)).map(|_| ());
        // Y1: point shorter and longer than log_size.
        let mut cl = s.claims.clone();
        cl[0][1].point.pop();
        refused(ok, "NEG_POINT_SHORT", open(&refs, &cl), "slot size or point length");
        let mut cl = s.claims.clone();
        cl[2][0].point.push(Gl3::from_base(B::from(1u64)));
        refused(ok, "NEG_POINT_LONG", open(&refs, &cl), "slot size or point length");
        // Y5: a host pointer and a misaligned device pointer on the device entry.
        let r = unsafe { GpuCommitment::commit_device(&gs, s.cells[1].as_ptr(), s.shapes[1], s.cfgs[1], p) }.map(|_| ());
        refused(ok, "NEG_DEV_HOST_PTR", r, "not device memory");
        let d = TestDeviceCells::new(&s.cells[1]).expect("upload");
        let mis = unsafe { (d.ptr() as *const u8).add(4) } as *const u64;
        let r = unsafe { GpuCommitment::commit_device(&gs, mis, s.shapes[1], s.cfgs[1], p) }.map(|_| ());
        refused(ok, "NEG_DEV_MISALIGNED", r, "8-byte aligned");
        // Non-canonical cell, both entries.
        let mut bad = s.cells[1].clone();
        bad[5] = P;
        refused(ok, "NEG_NONCANON_HOST", com(1, &bad, s.cfgs[1]).map(|_| ()), "non-canonical cell");
        let r = GpuCommitment::commit_via_device_for_test(&gs, &bad, s.shapes[1], s.cfgs[1], p).map(|_| ());
        refused(ok, "NEG_NONCANON_DEV", r, "non-canonical cell");
        // H1: a non-zero pad slot (both entries) and a claim on the pad slot.
        let zcfg = CommitCfg { layer: LAYER, oracle: 2, salted: true, zk: true, zk_e: false };
        let mut padded = s.cells[1].clone();
        let start = pcs::pad_start(s.shapes[1]) as usize;
        padded[start..].iter_mut().for_each(|c| *c = 0);
        padded[start + 3] = 7;
        refused(ok, "NEG_PAD_NONZERO_HOST", com(1, &padded, zcfg).map(|_| ()), "pad slot not zero");
        let r = GpuCommitment::commit_via_device_for_test(&gs, &padded, s.shapes[1], zcfg, p).map(|_| ());
        refused(ok, "NEG_PAD_NONZERO_DEV", r, "pad slot not zero");
        // Slot entry: the same refusals, by name (overlap, range, a raw word >= p).
        let words = |c: &[u64]| -> Vec<B> { c.iter().map(|&x| B::from(x)).collect() };
        let w1 = words(&s.cells[1]);
        let sc = |sl: &[Slot<'_>], cfg: CommitCfg| GpuCommitment::commit_slots(&gs, sl, s.shapes[1], cfg, p).map(|_| ());
        let r = sc(&[Slot { offset: 0, cells: &w1[..10] }, Slot { offset: 9, cells: &w1[9..20] }], s.cfgs[1]);
        refused(ok, "NEG_SLOT_OVERLAP", r, "slot layout");
        let r = sc(&[Slot { offset: 10, cells: &w1[10..20] }, Slot { offset: 0, cells: &w1[..5] }], s.cfgs[1]);
        refused(ok, "NEG_SLOT_ORDER", r, "slot layout");
        let n1 = 1u64 << s.shapes[1].log_n;
        refused(ok, "NEG_SLOT_RANGE", sc(&[Slot { offset: n1 - 4, cells: &w1[..8] }], s.cfgs[1]), "slot layout");
        refused(ok, "NEG_SLOT_RANGE_OFF", sc(&[Slot { offset: n1 + 1, cells: &w1[..0] }], s.cfgs[1]), "slot layout");
        let mut raw = w1.clone();
        // SAFETY: B is one u64 word (Montgomery form); P is a word that is no field element.
        raw[5] = unsafe { std::mem::transmute::<u64, B>(P) };
        refused(ok, "NEG_SLOT_NONCANON", sc(&[Slot { offset: 0, cells: &raw }], s.cfgs[1]), "non-canonical cell");
        let mut padz = s.cells[1].clone();
        padz[start..].iter_mut().for_each(|c| *c = 0);
        padz[start + 3] = 7;
        let r = commit_by_slots(&gs, &padz, s.shapes[1], zcfg, p).map(|_| ());
        refused(ok, "NEG_SLOT_PAD_NONZERO", r, "pad slot not zero");
        let hs = setup(&dims, true, true, false);
        let hc: Vec<GpuCommitment<'_>> = (0..3).map(|x| com(x, &hs.cells[x], hs.cfgs[x]).expect("h1 commit")).collect();
        let mask = GpuCommitment::commit_zk_mask(&gs, hs.ell_max, LAYER, p).expect("mask");
        let mut href: Vec<&GpuCommitment<'_>> = hc.iter().collect();
        href.push(&mask);
        let mut hcl = hs.claims.clone();
        let n1 = 1u64 << hs.shapes[1].log_n;
        let pt: Vec<Gl3> = (0..3).map(|i| Gl3::from_base(B::from(i as u64 + 2))).collect();
        hcl[1].push(Claim { slot: Subcube { offset: n1 - 8, log_size: 3 }, point: pt, value: Gl3::from_base(B::from(0u64)) });
        refused(ok, "NEG_CLAIM_ON_PAD", open(&href, &hcl), "claim on the pad slot");
        // 2 seeds in 1 opening.
        let gs2 = GpuSeed::fresh().expect("fresh seed");
        let other = GpuCommitment::commit(&gs2, &s.cells[2], s.shapes[2], s.cfgs[2], p).expect("commit");
        refused(ok, "NEG_MIXED_SEEDS", open(&[&all[0], &all[1], &other], &s.claims), "1 seed per proof");
        // A commitment with 0 claims; a non-ascending oracle order (N3).
        let mut cl = s.claims.clone();
        cl[1].clear();
        refused(ok, "NEG_ZERO_CLAIMS", open(&refs, &cl), "commitment with 0 claims");
        let swapped = [s.claims[1].clone(), s.claims[0].clone(), s.claims[2].clone()];
        refused(ok, "NEG_ORACLE_ORDER", open(&[&all[1], &all[0], &all[2]], &swapped), "oracle order");
        // Mode 7: zk_e without zk; a row of 2^9 (too short for 512 pads, fine
        // for 256); a claim in the 512 m slot but outside the 256 m slot.
        let ecfg = CommitCfg { layer: LAYER, oracle: 2, salted: true, zk: true, zk_e: true };
        let bad_mode = CommitCfg { zk: false, ..ecfg };
        refused(ok, "NEG_E_MODE", com(1, &s.cells[1], bad_mode).map(|_| ()), "mode");
        let sh9 = Shape { log_n: 12, log_m: 3 };
        let mut c9 = cells_of(0xE9, 12);
        let st9 = pcs::pad_slot_start(sh9, CommitCfg { zk_e: false, ..ecfg }) as usize;
        c9[st9..].iter_mut().for_each(|c| *c = 0);
        let r = GpuCommitment::commit(&gs, &c9, sh9, ecfg, p).map(|_| ());
        refused(ok, "NEG_E_ROW_SHORT", r, "row too short for the zk pads");
        let es = setup_e(&dims, true, true, true, false);
        let ec: Vec<GpuCommitment<'_>> = (0..3).map(|x| com(x, &es.cells[x], es.cfgs[x]).expect("e commit")).collect();
        let emask = GpuCommitment::commit_zk_mask_e(&gs, es.ell_max, LAYER, p).expect("e mask");
        let mut eref: Vec<&GpuCommitment<'_>> = ec.iter().collect();
        eref.push(&emask);
        let mut ecl = es.claims.clone();
        let m1 = 1u64 << es.shapes[1].log_m;
        let off = (1u64 << es.shapes[1].log_n) - 300 * m1;
        let off = off & !7;
        let pt: Vec<Gl3> = (0..3).map(|i| Gl3::from_base(B::from(i as u64 + 2))).collect();
        ecl[1].push(Claim { slot: Subcube { offset: off, log_size: 3 }, point: pt, value: Gl3::from_base(B::from(0u64)) });
        refused(ok, "NEG_E_CLAIM_ON_PAD", open(&eref, &ecl), "claim on the pad slot");
        // The library still works: an honest opening verifies.
        let mut tg = chain(0);
        let gb = c2p_gpu::open(&refs, &s.claims, p, &mut tg).expect("honest open");
        let roots: Vec<[u8; 32]> = all.iter().map(|c| c.root()).collect();
        let r = rpcsv(&s, &roots, &gb, 0);
        check(ok, "NEG_THEN_HONEST_VERIFY", r.is_ok(), r.err().unwrap_or_default());
        println!("C2P_GPU_GATE {} neg", if *ok { "PASS" } else { "FAIL" });
    }

    /// The reference KAT of mode 7 (RPCS kat/c2p_kat_open_h1k3e_v1.txt): same
    /// cells, claims, seed (bytes 0..31), transcript init and test Params
    /// (final_log 3); roots, mask values, proof bytes and the final digest.
    fn kat7(ok: &mut bool, p: &Params, path: &str) {
        let txt = std::fs::read_to_string(path).expect("kat file");
        let kv = |l: &str, k: &str| -> Option<String> {
            l.split_whitespace().find_map(|w| w.strip_prefix(&format!("{k}=")).map(|s| s.to_string()))
        };
        let unhex = |h: &str| -> Vec<u8> { (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).expect("hex")).collect() };
        let e_of = |b: &[u8]| -> Gl3 {
            let c: Vec<B> = (0..3).map(|i| B::from(u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()))).collect();
            Gl3::from_coords(&c).expect("3 coords")
        };
        let (mut final_log, mut dims, mut roots, mut seeds) = (0u32, Vec::new(), Vec::new(), Vec::new());
        let (mut mask_root, mut zkval, mut claims) = (String::new(), Vec::new(), Vec::<Vec<Claim<Gl3>>>::new());
        let (mut proof_hex, mut proof_sha, mut digest) = (String::new(), String::new(), String::new());
        for l in txt.lines() {
            let k = l.split_whitespace().next().unwrap_or("");
            match k {
                "PARAMS" => {
                    final_log = kv(l, "final_log").unwrap().parse().unwrap();
                    let want = format!(
                        "PARAMS rate0={} rate_tail={} fold={} final_log={final_log} sec_bits={} ood={} t0={} t_tail={}",
                        p.rate0(), p.rate_tail(), p.fold(), p.sec_bits(), p.ood(), p.t0(), p.t_tail()
                    );
                    check(ok, "KAT7_PARAMS", l.trim() == want, format!("final_log {final_log}"));
                }
                "COMMIT" if l.contains("zk_mask_e") => mask_root = kv(l, "root").unwrap(),
                "COMMIT" => {
                    dims.push((kv(l, "log_n").unwrap().parse::<u32>().unwrap(), kv(l, "log_m").unwrap().parse::<u32>().unwrap()));
                    roots.push(kv(l, "root").unwrap());
                    seeds.push(u64::from_str_radix(kv(l, "cells_seed").unwrap().trim_start_matches("0x"), 16).unwrap());
                    check(ok, "KAT7_MODE", kv(l, "mode").as_deref() == Some("7"), l[..40.min(l.len())].to_string());
                    claims.push(Vec::new());
                }
                "CLAIM" => {
                    let x: usize = kv(l, "x").unwrap().parse().unwrap();
                    let (off, ls): (u64, u32) = (kv(l, "offset").unwrap().parse().unwrap(), kv(l, "log_size").unwrap().parse().unwrap());
                    let pb = unhex(&kv(l, "point").unwrap_or_default());
                    let point: Vec<Gl3> = (0..ls as usize).map(|i| e_of(&pb[24 * i..24 * i + 24])).collect();
                    let value = e_of(&unhex(&kv(l, "value").unwrap()));
                    claims[x].push(Claim { slot: Subcube { offset: off, log_size: ls }, point, value });
                }
                "ZKVAL" => zkval.push(kv(l, "value").unwrap()),
                "PROOF" => proof_sha = kv(l, "sha256").unwrap(),
                "TRANSCRIPT" => digest = kv(l, "final_digest").unwrap(),
                "PROOF_HEX" => proof_hex = l.split_whitespace().nth(1).unwrap().to_string(),
                _ => {}
            }
        }
        let want_proof = unhex(&proof_hex);
        check(ok, "KAT7_PARSED", dims.len() == 3 && zkval.len() == 3 && sha(&want_proof) == proof_sha, format!("{dims:?}"));
        let mut sd: [u8; 32] = std::array::from_fn(|i| i as u8);
        let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
        let mut gc = Vec::new();
        let mut ell_max = 0;
        for (x, &(log_n, log_m)) in dims.iter().enumerate() {
            let shape = Shape { log_n, log_m };
            let cfg = CommitCfg { layer: 3, oracle: x as u32 + 1, salted: true, zk: true, zk_e: true };
            let mut cells = cells_of(seeds[x], log_n);
            let ps = pcs::pad_slot_start(shape, cfg) as usize;
            cells[ps..].iter_mut().for_each(|c| *c = 0);
            let c = GpuCommitment::commit(&gs, &cells, shape, cfg, p).expect("kat commit");
            check(ok, "KAT7_ROOT", hex(&c.root()) == roots[x], format!("x={x}"));
            ell_max = ell_max.max(log_n - log_m);
            gc.push(c);
        }
        let mk = GpuCommitment::commit_zk_mask_e(&gs, ell_max, 3, p).expect("kat mask");
        check(ok, "KAT7_ROOT", hex(&mk.root()) == mask_root, format!("mask ell_max={ell_max}"));
        gc.push(mk);
        claims.push(Vec::new());
        let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
        let mut tg = Blake3Chain::new_versioned(3, b"c2p-kat", 1, Gl3::FIELD_ID, &[0u8; 32]);
        match c2p_gpu::open_final_log_for_test(&refs, &claims, p, final_log, &mut tg) {
            Err(e) => check(ok, "KAT7_OPEN", false, format!("{e:?}")),
            Ok(gb) => {
                let zv: Vec<String> = (0..3).map(|k| hex(&gb[24 * k..24 * k + 24])).collect();
                check(ok, "KAT7_ZKVAL", zv == zkval, String::new());
                let first = gb.iter().zip(&want_proof).position(|(a, b)| a != b);
                check(ok, "KAT7_PROOF_BYTES", gb == want_proof, format!("len {} sha256 {} first_diff {first:?}", gb.len(), sha(&gb)));
                check(ok, "KAT7_TRANSCRIPT", hex(&tg.digest()) == digest, hex(&tg.digest()));
            }
        }
        println!("C2P_GPU_GATE {} kat7", if *ok { "PASS" } else { "FAIL" });
    }

    // O_end (spec v1.4.3 11.4, 11.6 (b)) against an RPCS KAT file: the inputs
    // come from `kin` (B1/tools/kat_end_kin.py, rebuilt from the KAT file
    // only), the expected roots, T1, T2, proof, mask values and digest from
    // the KAT. Commitments at label field 0x00010000 (oracles 5, 6, 7).
    fn katend(ok: &mut bool, p: &Params, kat: &str, kin: &str) {
        let txt = std::fs::read_to_string(kat).expect("kat file");
        let inp = std::fs::read_to_string(kin).expect("kin file");
        let kv = |l: &str, k: &str| -> Option<String> {
            l.split_whitespace().find_map(|w| w.strip_prefix(&format!("{k}=")).map(|s| s.to_string()))
        };
        let h64 = |s: &str| u64::from_str_radix(s, 16).expect("hex word");
        let e3 = |w: &[u64]| -> Gl3 { Gl3::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).expect("3 coords") };
        let pts = |w: &[u64]| -> Vec<Gl3> { w.chunks(3).map(|c| e3(c)).collect() };
        let (mut roots, mut kzk, mut t1, mut t2, mut proof, mut digest) =
            (Vec::new(), String::new(), String::new(), String::new(), String::new(), String::new());
        for l in txt.lines() {
            match l.split_whitespace().next().unwrap_or("") {
                "COMMIT" => roots.push(kv(l, "root").expect("root")),
                "ZKVALS" => kzk = kv(l, "values").unwrap_or_default(),
                "T1" => t1 = kv(l, "sha256").unwrap(),
                "T2" => t2 = kv(l, "sha256").unwrap(),
                "PROOF" => proof = format!("{} {}", kv(l, "len").unwrap(), kv(l, "sha256").unwrap()),
                "TRANSCRIPT" => digest = kv(l, "final_digest").unwrap(),
                _ => {}
            }
        }
        let mut sd: [u8; 32] = std::array::from_fn(|i| i as u8);
        let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
        let (mut gc, mut cells, mut claims, mut lin) = (Vec::new(), Vec::new(), Vec::<Vec<Claim<Gl3>>>::new(), Vec::new());
        let (mut ell_max, mut mode7) = (0u32, false);
        for l in inp.lines() {
            let w: Vec<&str> = l.split_whitespace().collect();
            match w.first().copied() {
                Some("COM") => {
                    let (oracle, log_n, log_m): (u32, u32, u32) = (w[2].parse().unwrap(), w[3].parse().unwrap(), w[4].parse().unwrap());
                    mode7 = w[5] == "7";
                    claims.push(Vec::new());
                    if oracle == 7 {
                        let mk = GpuCommitment::commit_zk_mask_e(&gs, ell_max, c2p_gpu::END_LAYER, p).expect("end mask");
                        check(ok, "KATEND_ROOT", hex(&mk.root()) == roots[gc.len()], format!("mask (oracle 7) ell_max={ell_max}"));
                        check(ok, "KATEND_MASK_SHAPE", log_n == ell_max + 1 && log_m == 1, format!("({log_n}, {log_m})"));
                        gc.push(mk);
                        cells.push(Vec::new());
                        continue;
                    }
                    let shape = Shape { log_n, log_m };
                    let cfg = CommitCfg { layer: c2p_gpu::END_LAYER, oracle, salted: mode7, zk: mode7, zk_e: mode7 };
                    let mut m = Mix(h64(w[6]));
                    let mut c: Vec<u64> = (0..1u64 << log_n).map(|_| m.canon()).collect();
                    if mode7 {
                        let ps = (1usize << log_n) - (zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(oracle) << log_m);
                        c[ps..].iter_mut().for_each(|v| *v = 0);
                    }
                    let g = GpuCommitment::commit(&gs, &c, shape, cfg, p).expect("end commit");
                    check(ok, "KATEND_ROOT", hex(&g.root()) == roots[gc.len()], format!("oracle {oracle} ({log_n}, {log_m}) mode7={mode7}"));
                    ell_max = ell_max.max(log_n - log_m);
                    gc.push(g);
                    cells.push(c);
                }
                Some("SINGLE") => {
                    let (x, off, ls): (usize, u64, u32) = (w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap());
                    let v = w.iter().position(|t| *t == "VALUE").unwrap();
                    let point = pts(&w[4..v].iter().map(|t| h64(t)).collect::<Vec<_>>());
                    let value = e3(&w[v + 1..v + 4].iter().map(|t| h64(t)).collect::<Vec<_>>());
                    check(ok, "KIN_SINGLE_VALUE", claim_value(&cells[x], off, &point) == value, format!("x={x} off={off}"));
                    claims[x].push(Claim { slot: Subcube { offset: off, log_size: ls }, point, value });
                }
                Some("LIN") => {
                    let v = w.iter().position(|t| *t == "VALUE").unwrap();
                    lin.push(c2p_gpu::LinClaim { terms: Vec::new(), value: e3(&w[v + 1..v + 4].iter().map(|t| h64(t)).collect::<Vec<_>>()) });
                }
                Some("TERM") => {
                    let (x, off, ls): (usize, u64, u32) = (w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap());
                    let v = w.iter().position(|t| *t == "COEF").unwrap();
                    let point = pts(&w[4..v].iter().map(|t| h64(t)).collect::<Vec<_>>());
                    let coef = e3(&w[v + 1..v + 4].iter().map(|t| h64(t)).collect::<Vec<_>>());
                    lin.last_mut().expect("TERM before LIN").terms.push(c2p_gpu::LinTerm { x, offset: off, log_size: ls, point, coef });
                }
                _ => {}
            }
        }
        // The rebuilt linear claims hold on the rebuilt cells.
        for (i, l) in lin.iter().enumerate() {
            let s = l.terms.iter().fold(Gl3::from_base(B::from(0u64)), |a, t| a + t.coef * claim_value(&cells[t.x], t.offset, &t.point));
            check(ok, "KIN_LIN_VALUE", s == l.value, format!("rank {i}"));
        }
        let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
        let mut tr = RecordingChain::new(Blake3Chain::new_versioned(3, b"c2p-test", 1, Gl3::FIELD_ID, &[0u8; 32]));
        match c2p_gpu::open_end_final_log_for_test(&refs, &claims, &lin, p, 3, &mut tr) {
            Err(e) => check(ok, "KATEND_OPEN", false, format!("{e:?}")),
            Ok(gb) => {
                let ab: Vec<&Vec<u8>> = tr.events.iter().filter(|e| e.kind == KIND_ABSORB).map(|e| &e.bytes).collect();
                check(ok, "KATEND_T1", ab.first().is_some_and(|b| sha(b) == t1), format!("len {}", ab.first().map_or(0, |b| b.len())));
                check(ok, "KATEND_T2", ab.get(1).is_some_and(|b| sha(b) == t2), format!("len {}", ab.get(1).map_or(0, |b| b.len())));
                if mode7 {
                    let zv: Vec<String> = (0..3)
                        .map(|k| {
                            let c: Vec<u64> = (0..3).map(|i| u64::from_le_bytes(gb[24 * k + 8 * i..24 * k + 8 * i + 8].try_into().unwrap())).collect();
                            format!("({:016x},{:016x},{:016x})", c[0], c[1], c[2])
                        })
                        .collect();
                    check(ok, "KATEND_ZKVALS", zv.join(",") == kzk, String::new());
                }
                check(ok, "KATEND_PROOF", format!("{} {}", gb.len(), sha(&gb)) == proof, format!("len {} sha256 {}", gb.len(), sha(&gb)));
                check(ok, "KATEND_TRANSCRIPT", hex(&tr.digest()) == digest, hex(&tr.digest()));
            }
        }
    }

    // Defer KAT v2 (RPCS s11): the device prefixes and group ends of every layer
    // from the cell state S, byte-compared with the separate-author sidecar:
    // each PREFIX and END segment, the PREFIXCHAIN and final digests.
    fn defkat(ok: &mut bool, p: &Params, kat: &str, binf: &str) {
        let txt = std::fs::read_to_string(kat).expect("kat file");
        let bin = std::fs::read(binf).expect("kat bin");
        let kv = |l: &str, k: &str| -> Option<String> {
            l.split_whitespace().find_map(|w| w.strip_prefix(&format!("{k}=")).map(|s| s.to_string()))
        };
        let num = |l: &str, k: &str| -> usize { kv(l, k).unwrap_or_else(|| panic!("{k} in {l}")).parse().expect("number") };
        let h64 = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex word");
        let tuples = |s: &str| -> Vec<Gl3> {
            s.split('(').skip(1).map(|g| {
                let w: Vec<u64> = g.split(')').next().unwrap().split(',').map(h64).collect();
                Gl3::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).expect("3 coords")
            }).collect()
        };
        let mut sh = std::collections::BTreeMap::<usize, Vec<String>>::new();
        let (mut inputs, mut claims_l, mut chain_d, mut pre_d, mut pre_seg, mut ends, mut dig, mut lroots) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut pbytes = String::new();
        for l in txt.lines() {
            match l.split_whitespace().next().unwrap_or("") {
                "PARAMS" => pbytes = kv(l, "bytes").unwrap(),
                "INPUT" => inputs.push(l.to_string()),
                "CLAIM" => claims_l.push(l.to_string()),
                "CHAIN" => chain_d.push((num(l, "l"), kv(l, "init_digest").unwrap())),
                "PREFIXCHAIN" => pre_d.push((num(l, "l"), kv(l, "digest_after_prefix").unwrap())),
                "PREFIX" => pre_seg.push((num(l, "l"), num(l, "len"), kv(l, "sha256").unwrap(), num(l, "bin_offset"))),
                "END" => {
                    let lay = l.split("layers=[").nth(1).unwrap().split(']').next().unwrap();
                    let lv: Vec<usize> = lay.split(',').map(|x| x.trim().parse().unwrap()).collect();
                    ends.push((num(l, "g"), lv, num(l, "len"), kv(l, "sha256").unwrap(), num(l, "bin_offset")));
                }
                "DIGEST" => dig.push((num(l, "g"), kv(l, "final_digest").unwrap())),
                "LAYER" => lroots.push((num(l, "l"), l.split("roots=").nth(1).unwrap().split_whitespace().map(|x| x.to_string()).collect::<Vec<_>>())),
                _ => {}
            }
        }
        let _ = &mut sh;
        let l_n = chain_d.len();
        let n_g = ends[0].1.len();
        let fl = 3u32;
        let want_pb: String = [p.rate0(), p.rate_tail(), p.fold(), fl, p.sec_bits(), p.ood()].iter().map(|v| hex(&v.to_le_bytes())).collect();
        check(ok, "DEFKAT_PARAMS", want_pb == pbytes, pbytes.clone());
        check(ok, "DEFKAT_SIDECAR_SHA", true, format!("L {l_n} n_g {n_g} bin {} B sha256 {}", bin.len(), sha(&bin)));
        // Per layer: cells from S, commit config, claims.
        let mode7 = num(&inputs[0], "mode") == 7;
        let mut seeds: Vec<GpuSeed> = (0..l_n).map(|l| { let mut sd = [0x40u8 + l as u8; 32]; GpuSeed::from_bytes_for_test(&mut sd).expect("seed") }).collect();
        let _ = &mut seeds;
        struct Lay { shapes: Vec<Shape>, cfgs: Vec<CommitCfg>, cells: Vec<Vec<u64>>, claims: Vec<Vec<Claim<Gl3>>>, ell_max: u32 }
        let mut lay: Vec<Lay> = (0..l_n).map(|_| Lay { shapes: vec![], cfgs: vec![], cells: vec![], claims: vec![], ell_max: 0 }).collect();
        for l in inputs.iter().filter(|l| kv(l, "S").as_deref() != Some("none")) {
            let (ly, x, oracle, log_n, log_m) = (num(l, "l"), num(l, "x"), num(l, "oracle") as u32, num(l, "log_n") as u32, num(l, "log_m") as u32);
            let shape = Shape { log_n, log_m };
            let cfg = CommitCfg { layer: num(l, "layer_field") as u32, oracle, salted: mode7, zk: mode7, zk_e: mode7 };
            let mut m = Mix(h64(&kv(l, "S").unwrap()));
            let mut c: Vec<u64> = (0..1u64 << log_n).map(|_| m.canon()).collect();
            if mode7 {
                let ps = pcs::pad_slot_start(shape, cfg) as usize;
                c[ps..].iter_mut().for_each(|v| *v = 0);
            }
            let le: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            check(ok, "DEFKAT_INPUT_SHA", sha(&le) == kv(l, "input_sha256").unwrap(), format!("l {ly} x {x}"));
            let ll = &mut lay[ly];
            assert_eq!(x, ll.shapes.len());
            ll.ell_max = ll.ell_max.max(log_n - log_m);
            ll.shapes.push(shape);
            ll.cfgs.push(cfg);
            ll.cells.push(c);
            ll.claims.push(Vec::new());
        }
        if mode7 {
            for ll in lay.iter_mut() {
                ll.claims.push(Vec::new());
            }
        }
        let mut nclaims = 0;
        for l in &claims_l {
            let (ly, x, off, ls) = (num(l, "l"), num(l, "x"), num(l, "offset") as u64, num(l, "log_size") as u32);
            let value = tuples(l.split("value=").nth(1).unwrap().split(" point=").next().unwrap())[0];
            let point = tuples(l.split("point=").nth(1).unwrap());
            check(ok, "DEFKAT_CLAIM_VALUE", claim_value(&lay[ly].cells[x], off, &point) == value, format!("l {ly} x {x} off {off}"));
            lay[ly].claims[x].push(Claim { slot: Subcube { offset: off, log_size: ls }, point, value });
            nclaims += 1;
        }
        println!("DEFKAT layers={l_n} n_g={n_g} mode7={mode7} claims={nclaims}");
        let lchain = |l: usize| Blake3Chain::new_versioned(3, b"c2p-test", 1, Gl3::FIELD_ID, &[l as u8; 32]);
        for (l, d) in &chain_d {
            check(ok, "DEFKAT_CHAIN_INIT", hex(&lchain(*l).digest()) == *d, format!("l {l}"));
        }
        let commit_layer = |l: usize| -> Vec<GpuCommitment<'_>> {
            let ll = &lay[l];
            let mut gc: Vec<GpuCommitment<'_>> = (0..ll.shapes.len())
                .map(|x| GpuCommitment::commit(&seeds[l], &ll.cells[x], ll.shapes[x], ll.cfgs[x], p).expect("layer commit"))
                .collect();
            if mode7 {
                gc.push(GpuCommitment::commit_zk_mask_e(&seeds[l], ll.ell_max, l as u32, p).expect("layer mask"));
            }
            gc
        };
        let seg = |off: usize, len: usize| -> &[u8] { &bin[off..off + len] };
        let cmp = |ok: &mut bool, name: &str, what: String, got: &[u8], off: usize, len: usize, want_sha: &str| {
            let want = seg(off, len);
            let first = got.iter().zip(want).position(|(a, b)| a != b).or(if got.len() != want.len() { Some(got.len().min(want.len())) } else { None });
            let pass = got == want && sha(got) == want_sha;
            check(ok, name, pass, format!("{what} len {} want {} first_diff {first:?} sha256 {}", got.len(), want.len(), sha(got)));
        };
        let mut chains: Vec<Blake3Chain> = (0..l_n).map(lchain).collect();
        let mut pfs: Vec<Option<c2p_gpu::GpuPrefix<'_>>> = (0..l_n).map(|_| None).collect();
        let mut g = 0;
        for l in (0..l_n).rev() {
            let mut gc = Some(commit_layer(l));
            let refs: Vec<&GpuCommitment<'_>> = gc.as_ref().unwrap().iter().collect();
            let roots: Vec<String> = refs.iter().map(|c| hex(&c.root())).collect();
            check(ok, "DEFKAT_ROOTS", roots == lroots.iter().find(|r| r.0 == l).unwrap().1, format!("l {l}"));
            let p2 = refs[0].root();
            let (pf, w) = match c2p_gpu::open_prefix_final_log_for_test(&refs, &lay[l].claims, p, fl, &mut chains[l], true, Some(&p2)) {
                Ok(x) => x,
                Err(e) => {
                    check(ok, "DEFKAT_PREFIX", false, format!("l {l}: {e:?}"));
                    return;
                }
            };
            drop(refs);
            let ps = pre_seg.iter().find(|x| x.0 == l).unwrap();
            cmp(ok, "DEFKAT_PREFIX", format!("l {l}"), &w, ps.3, ps.1, &ps.2);
            let pd = &pre_d.iter().find(|x| x.0 == l).unwrap().1;
            check(ok, "DEFKAT_PREFIXCHAIN", hex(&chains[l].digest()) == *pd, format!("l {l}"));
            pfs[l] = Some(pf);
            if l % n_g != 0 {
                continue;
            }
            let grp: Vec<usize> = (l..l + n_g).collect();
            for &o in &grp[1..] {
                let d = chains[o].digest();
                chains[l].absorb(Tag::new(b"test/sync"), &d);
            }
            let prefs: Vec<&c2p_gpu::GpuPrefix<'_>> = grp.iter().map(|&o| pfs[o].as_ref().unwrap()).collect();
            let mut ge = match c2p_gpu::group_end_begin::<Gl3, _>(&prefs, &mut chains[l]) {
                Ok(x) => x,
                Err(e) => {
                    check(ok, "DEFKAT_END", false, format!("g {g} begin: {e:?}"));
                    return;
                }
            };
            for (s_i, &o) in grp.iter().enumerate() {
                let rb = match (s_i, gc.take()) {
                    (0, Some(live)) => live,
                    _ => commit_layer(o),
                };
                let rr: Vec<&GpuCommitment<'_>> = rb.iter().collect();
                if let Err(e) = ge.base(s_i, &rr) {
                    check(ok, "DEFKAT_END", false, format!("g {g} base {o}: {e:?}"));
                    return;
                }
            }
            let ew = match ge.finish::<Gl3, _>(&mut chains[l]) {
                Ok(x) => x,
                Err(e) => {
                    check(ok, "DEFKAT_END", false, format!("g {g} finish: {e:?}"));
                    return;
                }
            };
            let en = ends.iter().find(|x| x.0 == g).expect("END g");
            check(ok, "DEFKAT_END_LAYERS", en.1 == grp.iter().rev().copied().collect::<Vec<_>>() || en.1 == grp, format!("g {g} {:?} vs l_b {l}", en.1));
            cmp(ok, "DEFKAT_END", format!("g {g} l_b {l}"), &ew, en.4, en.2, &en.3);
            let fd = &dig.iter().find(|x| x.0 == g).unwrap().1;
            check(ok, "DEFKAT_DIGEST", hex(&chains[l].digest()) == *fd, format!("g {g}"));
            g += 1;
        }
        check(ok, "DEFKAT_GROUPS", g == ends.len(), format!("{g} of {}", ends.len()));
        println!("C2P_GPU_GATE {} defkat", if *ok { "PASS" } else { "FAIL" });
    }

    // O_end refusals by name (spec 11.4 (d), (e), 11.6 (b)) at toy shapes.
    fn negend(ok: &mut bool, p: &Params) {
        use c2p_gpu::{LinClaim, LinTerm, END_LAYER};
        let mut sd = [0x6Bu8; 32];
        let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
        let mut m = Mix(0xE4D0_2000);
        let pt = |m: &mut Mix, n: u32| -> Vec<Gl3> { (0..n).map(|_| m.e()).collect() };
        let shapes = [Shape { log_n: 23, log_m: 3 }, Shape { log_n: 12, log_m: 2 }];
        let cfg = |o: u32, z: bool| CommitCfg { layer: END_LAYER, oracle: o, salted: z, zk: z, zk_e: z };
        let unit = |r: Result<GpuCommitment<'_>, GpuError>| r.map(|_| ());
        let cells: Vec<Vec<u64>> = shapes
            .iter()
            .enumerate()
            .map(|(x, sh)| {
                let mut c = cells_of(0xE4D0_3000 + x as u64, sh.log_n);
                let ps = (1usize << sh.log_n) - (zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(5 + x as u32) << sh.log_m);
                c[ps..].iter_mut().for_each(|v| *v = 0);
                c
            })
            .collect();
        let e1 = m.e();
        refused(ok, "NEGEND_ORACLE_IN_LAYER", unit(GpuCommitment::commit(&gs, &cells[0], shapes[0], CommitCfg { layer: 5, ..cfg(5, false) }, p)), "oracle id");
        refused(ok, "NEGEND_ORACLE_1", unit(GpuCommitment::commit(&gs, &cells[0], shapes[0], cfg(1, false), p)), "oracle id");
        refused(ok, "NEGEND_MODE_1", unit(GpuCommitment::commit(&gs, &cells[0], shapes[0], CommitCfg { zk: false, zk_e: false, ..cfg(5, true) }, p)), "mode");
        refused(ok, "NEGEND_MODE_3", unit(GpuCommitment::commit(&gs, &cells[0], shapes[0], CommitCfg { zk_e: false, ..cfg(5, true) }, p)), "mode");
        refused(ok, "NEGEND_LAYER_FIELD", unit(GpuCommitment::commit(&gs, &cells[0], shapes[0], CommitCfg { layer: END_LAYER + 1, ..cfg(5, false) }, p)), "layer");
        for z in [false, true] {
            let mut gc: Vec<GpuCommitment<'_>> =
                (0..2).map(|x| GpuCommitment::commit(&gs, &cells[x], shapes[x], cfg(5 + x as u32, z), p).expect("end commit")).collect();
            if z {
                gc.push(GpuCommitment::commit_zk_mask_e(&gs, 20, END_LAYER, p).expect("end mask"));
            }
            let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
            let single = |x: usize, off: u64, ls: u32, m: &mut Mix| {
                let point = pt(m, ls);
                let value = claim_value(&cells[x], off, &point);
                Claim { slot: Subcube { offset: off, log_size: ls }, point, value }
            };
            let term = |x: usize, off: u64, ls: u32, m: &mut Mix| LinTerm { x, offset: off, log_size: ls, point: pt(m, ls), coef: m.e() };
            let mut cl: Vec<Vec<Claim<Gl3>>> = vec![Vec::new(); refs.len()];
            cl[1].push(single(1, 0, 10, &mut m));
            let good = LinClaim { terms: vec![term(0, 0, 13, &mut m), term(1, 1024, 10, &mut m)], value: e1 };
            let run = |cl: &Vec<Vec<Claim<Gl3>>>, lin: &[LinClaim<Gl3>]| -> Result<(), GpuError> {
                let mut tg = chain(z as u8);
                c2p_gpu::open_end(&refs, cl, lin, p, &mut tg).map(|_| ())
            };
            let tag = if z { "M7" } else { "M0" };
            let r = run(&cl, std::slice::from_ref(&good));
            check(ok, &format!("NEGEND_{tag}_HONEST_RUNS"), r.is_ok(), format!("{r:?}"));
            let one = LinClaim { terms: vec![term(0, 0, 13, &mut m)], value: e1 };
            refused(ok, &format!("NEGEND_{tag}_LIN_1_TERM"), run(&cl, &[one]), "linear claim with fewer than 2 terms");
            let t0 = term(0, 0, 13, &mut m);
            let rep = LinClaim { terms: vec![t0.clone(), LinTerm { coef: m.e(), ..t0 }], value: e1 };
            refused(ok, &format!("NEGEND_{tag}_LIN_REPEAT"), run(&cl, &[rep]), "linear claim with a repeated term");
            if z {
                let mut c5 = cl.clone();
                c5[0].push(single(0, 0, 13, &mut m));
                refused(ok, "NEGEND_M7_WEIGHT_IN_CLEAR", run(&c5, &[]), "weight claim in clear");
                let onmask = LinClaim { terms: vec![term(0, 0, 13, &mut m), term(2, 0, 12, &mut m)], value: e1 };
                refused(ok, "NEGEND_M7_LIN_ON_MASK", run(&cl, &[onmask]), "linear claim term on the mask");
                let pad = LinClaim { terms: vec![term(0, 0, 13, &mut m), term(1, 2048, 10, &mut m)], value: e1 };
                refused(ok, "NEGEND_M7_LIN_PAD_SLOT", run(&cl, &[pad]), "claim on the pad slot");
            }
        }
        // A linear claim in a layer opening.
        let lc = CommitCfg { layer: 5, oracle: 1, salted: false, zk: false, zk_e: false };
        let g1 = GpuCommitment::commit(&gs, &cells[0], shapes[0], lc, p).expect("layer commit");
        let mut cl: Vec<Vec<Claim<Gl3>>> = vec![Vec::new()];
        let point = pt(&mut m, 10);
        let value = claim_value(&cells[0], 0, &point);
        cl[0].push(Claim { slot: Subcube { offset: 0, log_size: 10 }, point, value });
        let l2 = LinClaim {
            terms: vec![
                LinTerm { x: 0, offset: 0, log_size: 4, point: pt(&mut m, 4), coef: m.e() },
                LinTerm { x: 0, offset: 16, log_size: 4, point: pt(&mut m, 4), coef: m.e() },
            ],
            value: e1,
        };
        let mut tg = chain(0);
        refused(ok, "NEGEND_LIN_IN_LAYER_OPENING", c2p_gpu::open_end(&[&g1], &cl, &[l2], p, &mut tg).map(|_| ()), "linear claim in a layer opening");
        println!("C2P_GPU_GATE {} negend", if *ok { "PASS" } else { "FAIL" });
    }

    // Deferred layer openings (spec v1.4.3 11.7 (d)) on L toy layers: each
    // layer's prefix on its own chain (h spilled to the host, commitments
    // dropped), then per group the group end on the chain of l_b with the
    // commitments rebuilt per layer (roots asserted). Checks: the prefix
    // split equals the 10.7 opening (n_g = 1), the group end runs (prover
    // self-checks), is deterministic, and refuses a wrong rebuilt layer.
    fn defer(ok: &mut bool, p: &Params, name: &str, salted: bool, zk_e: bool, n_g: usize, l_n: usize, dims: &[(u32, u32)]) {
        let zk = zk_e;
        let mut sd: [u8; 32] = std::array::from_fn(|i| (i as u8) ^ 0x5C);
        let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
        let hiding = zk as u8;
        let lchain = |l: usize| Blake3Chain::new_versioned(3, b"c2p-test", hiding, Gl3::FIELD_ID, &[l as u8; 32]);
        // Per layer: cells, claims, shapes (cells regenerated from seeds at rebuild).
        let mut lay: Vec<Setup> = Vec::new();
        for l in 0..l_n {
            let mut st = setup_e(dims, salted, zk, zk_e, true);
            for c in st.cfgs.iter_mut() {
                c.layer = l as u32;
            }
            lay.push(st);
        }
        fn layer_coms<'s>(gs: &'s GpuSeed, st: &Setup, l: usize, zk_e: bool, p: &Params) -> Vec<GpuCommitment<'s>> {
            let mut gc: Vec<GpuCommitment<'s>> = (0..st.shapes.len())
                .map(|x| GpuCommitment::commit(gs, &st.cells[x], st.shapes[x], st.cfgs[x], p).expect("layer commit"))
                .collect();
            if zk_e {
                gc.push(GpuCommitment::commit_zk_mask_e(gs, st.ell_max, l as u32, p).expect("layer mask"));
            }
            gc
        }
        let commit_layer = |l: usize| layer_coms(&gs, &lay[l], l, zk_e, p);
        // DEFER_ONCE=1: 1 run only (the device peak at large shapes).
        let once = std::env::var("DEFER_ONCE").is_ok();
        let t0 = std::time::Instant::now();
        let _ = c2p_gpu::mem_stats(true);
        // n_g = 1: the prefix split equals open().
        for l in [0usize, l_n - 1].into_iter().filter(|_| !once) {
            let gc = commit_layer(l);
            let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
            let mut ta = lchain(l);
            let whole = c2p_gpu::open(&refs, &lay[l].claims, p, &mut ta);
            let mut tb = lchain(l);
            let split = c2p_gpu::open_prefix(&refs, &lay[l].claims, p, &mut tb, true, Some(&gc[0].root()))
                .and_then(|(pf, mut w)| c2p_gpu::prefix_rest::<Gl3, _>(&pf, &refs, &mut tb).map(|r| { w.extend(r); w }));
            let same = matches!((&whole, &split), (Ok(a), Ok(b)) if a == b) && ta.digest() == tb.digest();
            check(ok, "DEFER_SPLIT_EQ_OPEN", same, format!("layer {l} {:?}", whole.as_ref().map(|b| sha(b))));
        }
        // Prefixes of every layer (P4 order: L - 1 down to 0), then group ends.
        let run = |tag: &str| -> Result<(Vec<Vec<u8>>, Vec<Vec<[u8; 32]>>), String> {
            let mut chains: Vec<Blake3Chain> = (0..l_n).map(|l| lchain(l)).collect();
            let mut pfs: Vec<Option<c2p_gpu::GpuPrefix<'_>>> = (0..l_n).map(|_| None).collect();
            let mut wires = Vec::new();
            let mut roots: Vec<Vec<[u8; 32]>> = vec![Vec::new(); l_n];
            for l in (0..l_n).rev() {
                let mut gc = Some(commit_layer(l));
                let refs: Vec<&GpuCommitment<'_>> = gc.as_ref().unwrap().iter().collect();
                roots[l] = refs.iter().map(|c| c.root()).collect();
                let p2 = refs[0].root();
                let (pf, w) = c2p_gpu::open_prefix(&refs, &lay[l].claims, p, &mut chains[l], true, Some(&p2)).map_err(|e| format!("prefix {l}: {e:?}"))?;
                drop(refs);
                pfs[l] = Some(pf);
                wires.push(w);
                if l % n_g != 0 {
                    continue;
                }
                // l is l_b (smallest l of its group): the group end on its chain.
                let grp: Vec<usize> = (l..l + n_g).collect();
                for &o in &grp[1..] {
                    let d = chains[o].digest();
                    chains[l].absorb(Tag::new(b"test/sync"), &d);
                }
                let prefs: Vec<&c2p_gpu::GpuPrefix<'_>> = grp.iter().map(|&o| pfs[o].as_ref().unwrap()).collect();
                let mut ge = c2p_gpu::group_end_begin::<Gl3, _>(&prefs, &mut chains[l]).map_err(|e| format!("group {l}: {e:?}"))?;
                // l_b (s = 0) opens with its live commitments, then drops them; every
                // other layer is rebuilt 1 at a time (1 layer's commitments on the device).
                for (s_i, &o) in grp.iter().enumerate() {
                    let rb = match (s_i, gc.take()) {
                        (0, Some(live)) => live,
                        _ if tag == "wrong" && s_i == 1 => commit_layer(grp[0]),
                        _ => commit_layer(o),
                    };
                    let rr: Vec<&GpuCommitment<'_>> = rb.iter().collect();
                    ge.base(s_i, &rr).map_err(|e| format!("base {o}: {e:?}"))?;
                }
                wires.push(ge.finish::<Gl3, _>(&mut chains[l]).map_err(|e| format!("finish {l}: {e:?}"))?);
            }
            Ok((wires, roots))
        };
        if !once {
            // C1: a main whose root is not the P2 root is refused before any event.
            let gc = commit_layer(0);
            let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
            let mut bad = refs[0].root();
            bad[0] ^= 1;
            let mut tc = lchain(0);
            let r = c2p_gpu::open_prefix(&refs, &lay[0].claims, p, &mut tc, true, Some(&bad)).map(|_| ());
            refused(ok, "DEFER_P2_ROOT_REFUSAL", r, "P4 main cells differ from the P2 root");
            check(ok, "DEFER_P2_ROOT_NO_EVENT", tc.digest() == lchain(0).digest(), String::new());
        }
        let a = run("a");
        let st = c2p_gpu::mem_stats(false);
        match &a {
            Ok((w, _)) => {
                let tot: usize = w.iter().map(|x| x.len()).sum();
                let h = Sha256::digest(w.concat());
                println!("DEFER {name} n_g={n_g} L={l_n} dims={dims:?} wires={} bytes={tot} sha256={} wall_ms={:.1} own_dbuf_peak_MiB={:.1}",
                         w.len(), hex(&h), t0.elapsed().as_secs_f64() * 1e3, st.dbuf_peak as f64 / 1048576.0);
                check(ok, "DEFER_RUN", true, String::new());
            }
            Err(e) => check(ok, "DEFER_RUN", false, e.clone()),
        }
        if once {
            return;
        }
        let b = run("b");
        check(ok, "DEFER_DETERMINISTIC", matches!((&a, &b), (Ok(x), Ok(y)) if x == y), String::new());
        if let Ok((w, roots)) = &a {
            let vr = defer_verify(&lay, roots, w, n_g, l_n, hiding, None);
            check(ok, "DEFER_RPCSV_VERIFY", vr.is_ok(), vr.err().unwrap_or_default());
            // Each wire, 5 flipped bytes (1 each): RPCS-V must refuse at the named
            // site of that wire (prefix l or group end l); the honest twin accepted above.
            let mut kinds: Vec<(bool, usize)> = Vec::new();
            for l in (0..l_n).rev() {
                kinds.push((false, l));
                if l % n_g == 0 {
                    kinds.push((true, l));
                }
            }
            check(ok, "DEFER_WIRE_KINDS", kinds.len() == w.len(), format!("{} wires", w.len()));
            // Site by position index; the hiding opening reaches the tail at the last byte.
            let pre: [&str; 5] = if hiding == 0 { [SC0, SC0, ROWV, ROWV, ROWV] } else { [SC0, SC0, SC0, ROWV, ROWV] };
            let grp: [&str; 5] = if hiding == 0 { [DRED, BASE, BASE, BASE, BASE] } else { [DRED, BASE, BASE, BASE, TAIL] };
            for wi in 0..w.len().min(kinds.len()) {
                let (is_g, lw) = kinds[wi];
                let (lead, want) = if is_g { (format!("group end {lw}: "), grp) } else { (format!("prefix {lw}: "), pre) };
                let n = w[wi].len();
                for (i, pos) in [0, n / 7, n / 3, n / 2, n - 1].into_iter().enumerate() {
                    let mut t = w.clone();
                    t[wi][pos] ^= 1;
                    let r = defer_verify(&lay, roots, &t, n_g, l_n, hiding, None);
                    let pass = matches!(&r, Err(m) if m.starts_with(&lead) && norm(&m[lead.len()..]) == want[i]);
                    check(ok, "DEFER_RPCSV_TAMPER", pass, format!("wire {wi} byte {pos}: {}", r.err().unwrap_or_else(|| "ACCEPTED".into())));
                }
            }
        }
        let w = run("wrong");
        check(ok, "DEFER_REBUILT_ROOT_REFUSAL", matches!(&w, Err(m) if m.contains("regenerated commitment differs from its root")), format!("{:?}", w.err()));
    }

    // The deferred openings through RPCS-V: prefixes (P4 order) then each group end.
    fn defer_verify(lay: &[Setup], roots: &[Vec<[u8; 32]>], wires: &[Vec<u8>], n_g: usize, l_n: usize, hiding: u8, _x: Option<()>) -> Result<(), String> {
        use zkml_reduction::fasr_next::c2p_verify::v4;
        let lchain = |l: usize| Blake3Chain::new_versioned(3, b"c2p-test", hiding, Gl3::FIELD_ID, &[l as u8; 32]);
        let e = |r: v::Refusal| format!("{:?}: {}", r.site, r.why);
        let mode = lay[0].cfgs[0].mode();
        let sch = v4::C2pSchedule { layers: l_n as u32, n_g: n_g as u32, mode };
        let mut chains: Vec<Blake3Chain> = (0..l_n).map(&lchain).collect();
        let mut recs: Vec<Option<v4::DeferRecord>> = (0..l_n).map(|_| None).collect();
        let mut wi = 0;
        for l in (0..l_n).rev() {
            let (st, cs) = statement_l(&lay[l], &roots[l], l as u32);
            let cl: Vec<Vec<v::Claim>> = lay[l].claims.iter().map(|c| rpcsv_claims(c)).collect();
            let w = wires.get(wi).ok_or("missing wire")?;
            wi += 1;
            let r = v4::verify_prefix_test(&mut chains[l], &st, &st.params, &cs, &cl, w).map_err(|x| format!("prefix {l}: {}", e(x)))?;
            recs[l] = Some(r);
            if l % n_g != 0 {
                continue;
            }
            for o in l + 1..l + n_g {
                let d = chains[o].digest();
                chains[l].absorb(Tag::new(b"test/sync"), &d);
            }
            let grp: Vec<v4::DeferRecord> = (l..l + n_g).map(|o| recs[o].clone().expect("record")).collect();
            let gw = wires.get(wi).ok_or("missing group wire")?;
            wi += 1;
            v4::verify_group_end(&mut chains[l], &sch, l as u32, &grp, gw).map_err(|x| format!("group end {l}: {}", e(x)))?;
        }
        if wi != wires.len() {
            return Err(format!("{} wires left", wires.len() - wi));
        }
        Ok(())
    }

    fn parse_dims(a: &[String]) -> Vec<(u32, u32)> {
        a.iter()
            .map(|d| {
                let (n, m) = d.split_once(':').expect("log_n:log_m");
                (n.parse().expect("log_n"), m.parse().expect("log_m"))
            })
            .collect()
    }

    /// F-O4 layer opening with linear claims: GPU bytes verified by MLIN
    /// `lin_tie_open`; wrong values refused by name; no lin = version-4 bytes.
    fn layerlin(ok: &mut bool, p: &Params) {
        use zkml_reduction::fasr_next::c2p_verify::v4::lin_tie_open;
        use zkml_reduction::fasr_next::msc::{TieItem, TieKind};
        let dims = [(21, 2), (21, 2), (21, 2)];
        let s = setup_e(&dims, true, true, true, true);
        let (log_n, off) = (21u32, 1u64 << 19);
        let sl = (1u64 << 21) - (1 << 20);
        let mut m = Mix(0x1A7E_4C11);
        // (slot offset, log_size) of the 2 terms of each of the 4 claims; 3 slot reads, 1 block.
        let shape: [[(u64, u32); 2]; 4] =
            [[(off + 8, 3), (sl, 2)], [(off + 16, 3), (sl + 4, 2)], [(off + 24, 3), (sl + 4, 2)], [(off + 32, 3), (sl + 16, 4)]];
        let mut lin: Vec<c2p_gpu::LinClaim<Gl3>> = Vec::new();
        for cl in shape {
            let mut terms = Vec::new();
            let mut value = Gl3::from_base(B::from(0u64));
            for (o, ls) in cl {
                let point: Vec<Gl3> = (0..ls).map(|_| m.e()).collect();
                let coef = m.e();
                value = value + coef * claim_value(&s.cells[0], o, &point);
                terms.push(c2p_gpu::LinTerm { x: 0, offset: o, log_size: ls, point, coef });
            }
            lin.push(c2p_gpu::LinClaim { terms, value });
        }
        let e = |x: Gl3| gf::E::from_bytes(&ext_bytes(&[x])).expect("canonical");
        let vl = |l: &[c2p_gpu::LinClaim<Gl3>]| -> Vec<v::LinClaim> {
            l.iter()
                .map(|c| v::LinClaim {
                    terms: c.terms.iter().map(|t| v::LinTerm { oracle: 1, offset: t.offset, log_size: t.log_size, point: t.point.iter().map(|&x| e(x)).collect(), coef: e(t.coef) }).collect(),
                    value: e(c.value),
                })
                .collect()
        };
        let items = [TieItem { kind: TieKind::Scalar, cell: 0 }, TieItem { kind: TieKind::SplitPad, cell: 4 }, TieItem { kind: TieKind::Block, cell: 16 }];
        let mut seed = [7u8; 32];
        let gs = GpuSeed::from_bytes_for_test(&mut seed).expect("seed");
        let mut gc: Vec<GpuCommitment<'_>> =
            (0..3).map(|x| GpuCommitment::commit(&gs, &s.cells[x], s.shapes[x], s.cfgs[x], p).expect("commit")).collect();
        gc.push(GpuCommitment::commit_zk_mask_e(&gs, s.ell_max, LAYER, p).expect("mask"));
        let roots: Vec<[u8; 32]> = gc.iter().map(|c| c.root()).collect();
        let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
        let ch4 = || Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, v::FIELD_GF3, &[0u8; 32]);
        let (st, cs) = statement(&s, &roots);
        let singles: Vec<Vec<v::Claim>> = s.claims.iter().map(|c| rpcsv_claims(c)).collect();
        let (mut t1, mut t2) = (ch4(), ch4());
        let bytes = c2p_gpu::open_layer_lin(&refs, &s.claims, &lin, p, &mut t1);
        let Ok(bytes) = bytes else {
            check(ok, "LAYERLIN_OPEN", false, format!("{:?}", bytes.err()));
            return;
        };
        let plain = c2p_gpu::open_layer_lin(&refs, &s.claims, &[], p, &mut t2).expect("open no lin");
        let vlin = v::canonical_lin(&vl(&lin));
        // schedule's lin count: the honest claim count, fixed before any mutant
        let n_lin_sched = vlin.len();
        let run = |wire: &[v::LinClaim], derived: &[v::LinClaim], b: &[u8]| {
            lin_tie_open(&mut ch4(), &st, &v::SETTLED, &cs, &singles, wire, derived, &items, n_lin_sched, b).map_err(|e| format!("{:?}: {}", e.site, e.why))
        };
        let r = run(&vlin, &vlin, &bytes);
        check(ok, "LAYERLIN_VERIFY_HONEST", r.is_ok(), format!("claims {} bytes {} {r:?}", vlin.len(), bytes.len()));
        for k in 0..vlin.len() {
            let mut w = vlin.clone();
            w[k].value = w[k].value + gf::E::ONE;
            let w = v::canonical_lin(&w);
            let r = run(&w, &vlin, &bytes);
            let named = r.as_ref().err().is_some_and(|m| m.contains("copy tie") || m.contains("lin match"));
            check(ok, "LAYERLIN_WRONG_VALUE", named, format!("claim {k}: {r:?}"));
        }
        // The same wrong value in the claim given to the prover: the opening itself refuses.
        let mut bad = lin.clone();
        bad[0].value = bad[0].value + Gl3::from_base(B::from(1u64));
        let mut t3 = ch4();
        let b3 = c2p_gpu::open_layer_lin(&refs, &s.claims, &bad, p, &mut t3);
        let r = b3.map(|b| run(&vlin, &vlin, &b));
        check(ok, "LAYERLIN_WRONG_VALUE_PROVER", matches!(r, Err(_) | Ok(Err(_))), format!("{:?}", r.as_ref().map(|x| x.is_ok())));
        for pos in [0, bytes.len() / 3, bytes.len() - 1] {
            let mut b = bytes.clone();
            b[pos] ^= 1;
            let r = run(&vlin, &vlin, &b);
            check(ok, "LAYERLIN_TAMPER", r.is_err(), format!("byte {pos}"));
        }
        // No linear claim: the bytes equal the version-4 open, and differ from the lin bytes.
        let mut t4 = ch4();
        let v4 = c2p_gpu::open(&refs, &s.claims, p, &mut t4).expect("open v4");
        check(ok, "LAYERLIN_EMPTY_IS_V4", v4 == plain && v4 != bytes && !v4.is_empty(), format!("{} {}", sha(&v4), sha(&bytes)));
        let _ = log_n;
    }

    pub fn run(args: Vec<String>) -> bool {
        let p = Params::SETTLED;
        let mut ok = true;
        // Build identity set by the build script (cargo env), read back from this binary.
        let bid = format!(
            "GATE_BUILD commit={} dirty={} nvcc={}",
            option_env!("C2P_BUILD_COMMIT").unwrap_or("none"),
            option_env!("C2P_BUILD_DIRTY").unwrap_or("none"),
            option_env!("C2P_BUILD_NVCC").unwrap_or("none")
        );
        println!("{bid}");
        if args.get(1).map(|s| s.as_str()) == Some("version") {
            return true;
        }
        // C2P_OROWS=<rows>: rows per chunk of the opening re-encode (0: legacy buffer).
        if let Some(r) = std::env::var("C2P_OROWS").ok().and_then(|v| v.parse::<i32>().ok()) {
            c2p_gpu::set_open_rows_for_test(r, 0);
        }
        match args.get(1).map(|s| s.as_str()) {
            Some("gate") => {
                let name = &args[2];
                let salted = args[3] == "1";
                let zk_e = args[4] == "e";
                let zk = args[4] == "1" || zk_e;
                let mut rest: Vec<String> = args[5..].to_vec();
                let mut tape_path = None;
                let mut reftape = None;
                let mut vr = -1i32;
                if let Some(i) = rest.iter().position(|a| a == "--reftape") {
                    reftape = rest.get(i + 1).cloned();
                    rest.drain(i..i + 2);
                }
                if let Some(i) = rest.iter().position(|a| a == "--vr") {
                    vr = rest[i + 1].parse().expect("--vr N");
                    rest.drain(i..i + 2);
                }
                if let Some(i) = rest.iter().position(|a| a == "--tape") {
                    tape_path = rest.get(i + 1).cloned();
                    rest.truncate(i);
                }
                c2p_gpu::set_virtual_rounds_for_test(vr);
                let dims = parse_dims(&rest);
                let hiding = zk as u8;
                let s = setup_e(&dims, salted, zk, zk_e, false);
                let seed: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
                // Reference (RPCS, CPU).
                let mut rc: Vec<Committed> = (0..dims.len())
                    .map(|x| pcs::commit(&s.cells[x], s.shapes[x], s.cfgs[x], &seed, &p).expect("ref commit"))
                    .collect();
                if zk_e {
                    rc.push(pcs::commit_zk_mask_e(s.ell_max, LAYER, &seed, &p).expect("ref mask e"));
                } else if zk {
                    rc.push(pcs::commit_zk_mask(s.ell_max, LAYER, &seed, &p).expect("ref mask"));
                }
                let rroots: Vec<[u8; 32]> = rc.iter().map(|c| c.root()).collect();
                let refs: Vec<&Committed> = rc.iter().collect();
                let mut tr = RecordingChain::new(chain(hiding));
                // Spec 10.21 rule 5: a hiding opening below its floor is
                // refused at settled Params in a non-test build (reference
                // and RPCS-V); its reference bytes then come from --reftape
                // (a tape the reference wrote before the floor existed).
                let floor = if zk_e && s.ell_max < 19 {
                    Some("below the H1-K3E floor")
                } else if zk && !zk_e && s.ell_max < 25 {
                    Some("below the H1-K3 floor")
                } else {
                    None
                };
                let (rb, live) = match pcs::open(&refs, &s.claims, &p, &mut tr) {
                    Ok(op) => (op.to_bytes(), true),
                    Err(e) => {
                        let msg = format!("{e:?}");
                        check(&mut ok, "REF_FLOOR_REFUSAL", floor.is_some_and(|f| msg.contains(f)), msg);
                        let tp = reftape.clone().expect("reference refused and no --reftape");
                        let txt = std::fs::read_to_string(&tp).expect("reftape");
                        let l = txt.lines().find(|l| l.starts_with("PROOF ")).expect("PROOF line");
                        let h = l.split_whitespace().nth(3).expect("proof hex");
                        let b: Vec<u8> = (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect();
                        println!("REF bytes from {tp}");
                        (b, false)
                    }
                };
                println!("REF {name} dims={dims:?} salted={salted} zk={zk} zk_e={zk_e} proof_len={} sha256={} events={}", rb.len(), sha(&rb), tr.events.len());
                // GPU.
                let mut sd = seed;
                match gpu_open(&s, &mut sd, &p, hiding) {
                    Err(e) => check(&mut ok, "GPU_RUN", false, e),
                    Ok((groots, gb, gdig)) => {
                        check(&mut ok, "ROOTS", groots == rroots, format!("{} roots", groots.len()));
                        let mut sd2 = seed;
                        let gs2 = GpuSeed::from_bytes_for_test(&mut sd2).expect("seed");
                        let dr: Vec<[u8; 32]> = (0..dims.len())
                            .map(|x| GpuCommitment::commit_via_device_for_test(&gs2, &s.cells[x], s.shapes[x], s.cfgs[x], &p).map(|c| c.root()).unwrap_or([0; 32]))
                            .collect();
                        check(&mut ok, "DEVICE_ENTRY", dr[..] == rroots[..dims.len()], format!("{} roots", dr.len()));
                        let sr: Vec<[u8; 32]> = (0..dims.len())
                            .map(|x| commit_by_slots(&gs2, &s.cells[x], s.shapes[x], s.cfgs[x], &p).map(|c| c.root()).unwrap_or([0; 32]))
                            .collect();
                        check(&mut ok, "SLOTS_ENTRY", sr[..] == rroots[..dims.len()], format!("{} roots", sr.len()));
                        // Gaps: zeroed ranges become cells no slot covers; the host entry is the twin.
                        let mut gc = s.cells[0].clone();
                        let n0 = gc.len();
                        for (a, l) in [(n0 / 7, 5000), (n0 / 2 + 3, 70_001)] {
                            gc[a.min(n0)..(a + l).min(n0)].iter_mut().for_each(|c| *c = 0);
                        }
                        let want = GpuCommitment::commit(&gs2, &gc, s.shapes[0], s.cfgs[0], &p).map(|c| c.root());
                        let got = commit_by_slots(&gs2, &gc, s.shapes[0], s.cfgs[0], &p).map(|c| c.root());
                        check(&mut ok, "SLOTS_GAPS", want.is_ok() && want == got, format!("{want:?} {got:?}"));
                        for mont in [false, true] {
                            let dv = commit_by_dev_slots(&gs2, &gc, s.shapes[0], s.cfgs[0], &p, mont).map(|c| c.root());
                            check(&mut ok, "DEV_SLOTS_GAPS", want.is_ok() && want == dv, format!("mont={mont} {dv:?}"));
                        }
                        check(&mut ok, "PROOF_LEN", gb.len() == rb.len(), format!("gpu {} ref {}", gb.len(), rb.len()));
                        let first = gb.iter().zip(&rb).position(|(a, b)| a != b);
                        check(&mut ok, "PROOF_BYTES", gb == rb, format!("gpu sha256 {} first_diff {first:?}", sha(&gb)));
                        if live {
                            check(&mut ok, "TRANSCRIPT", gdig == tr.digest(), format!("digest {}", hex(&gdig)));
                        }
                        let r = rpcsv(&s, &groots, &gb, hiding);
                        if let Some(f) = floor {
                            let pass = matches!(&r, Err(m) if m.contains(f));
                            check(&mut ok, "RPCSV_FLOOR_REFUSAL", pass, format!("{r:?}"));
                        } else {
                            check(&mut ok, "RPCSV_VERIFY", r.is_ok(), r.err().unwrap_or_default());
                            tamper(&mut ok, &s, &groots, &gb, hiding);
                        }
                        if let (Some(tp), true) = (tape_path, live) {
                            tape(&tp, &s, &seed, &p, &rroots, &tr.events, &rb, vr);
                        }
                    }
                }
                println!("C2P_GPU_GATE {} {name}", if ok { "PASS" } else { "FAIL" });
            }
            Some("neg") => neg(&mut ok, &p),
            Some("layerlin") => {
                layerlin(&mut ok, &p);
                println!("C2P_GPU_GATE {} layerlin", if ok { "PASS" } else { "FAIL" });
            }
            Some("gaps") => {
                // Gaps in the staged chunks that reuse a device buffer (3 or more chunks).
                let name = &args[2];
                let (log_n, log_m): (u32, u32) = (args[3].parse().expect("log_n"), args[4].parse().expect("log_m"));
                let shape = Shape { log_n, log_m };
                let cfg = CommitCfg { layer: LAYER, oracle: 1, salted: false, zk: false, zk_e: false };
                let mut cells = cells_of(0xB100_0000, log_n);
                let n0 = cells.len();
                for (a, l) in [(5000usize, 5000usize), (n0 / 2 + 12_345, 70_001), (3 * n0 / 4 + 777, 5000)] {
                    cells[a.min(n0)..(a + l).min(n0)].iter_mut().for_each(|c| *c = 0);
                }
                let mut sd = [0x5Au8; 32];
                let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
                let want = GpuCommitment::commit(&gs, &cells, shape, cfg, &p).map(|c| c.root());
                let got = commit_by_slots(&gs, &cells, shape, cfg, &p).map(|c| c.root());
                check(&mut ok, "SLOTS_GAPS_BIG", want.is_ok() && want == got, format!("{want:?} {got:?}"));
                let dv = commit_by_dev_slots(&gs, &cells, shape, cfg, &p, true).map(|c| c.root());
                check(&mut ok, "DEV_SLOTS_GAPS_BIG", want.is_ok() && want == dv, format!("{dv:?}"));
                println!("C2P_GPU_GATE {} {name}", if ok { "PASS" } else { "FAIL" });
            }
            Some("tabfree") => {
                // All levels released (scrub audit on) = no release; f levels read back 0.
                let name = &args[2];
                let salted = args[3] == "1";
                let zk_e = args[4] == "e";
                let zk = args[4] == "1" || zk_e;
                let dims = parse_dims(&args[5..]);
                let hiding = zk as u8;
                let s = setup_e(&dims, salted, zk, zk_e, false);
                let seed: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
                let run = |min: u64, audit: bool| {
                    c2p_gpu::set_tab_free_min_for_test(min);
                    c2p_gpu::set_scrub_audit_for_test(audit);
                    let _ = c2p_gpu::mem_stats(true);
                    let mut sd = seed;
                    let r = gpu_open(&s, &mut sd, &p, hiding);
                    let st = c2p_gpu::mem_stats(true);
                    c2p_gpu::set_tab_free_min_for_test(0);
                    c2p_gpu::set_scrub_audit_for_test(false);
                    (r, st)
                };
                let (ra, sa) = run(u64::MAX, false);
                let (rb, sb) = run(1, true);
                println!("TABFREE {name} none {sa:?}");
                println!("TABFREE {name} all {sb:?}");
                match (ra, rb) {
                    (Ok((ga, ba, da)), Ok((gb_, bb, db))) => {
                        let same = ba == bb && ga == gb_ && da == db;
                        check(&mut ok, "TABFREE_BYTES", same, format!("sha256 {} {}", sha(&ba), sha(&bb)));
                        check(&mut ok, "TABFREE_NONE", sa.tab_rel == 0, format!("{}", sa.tab_rel));
                        check(&mut ok, "TABFREE_RELEASED", sb.tab_rel > 0 && sb.tab_rel_f_bytes > 0, format!("{} levels", sb.tab_rel));
                        check(&mut ok, "TABFREE_SCRUB", sb.tab_scrub_miss == 0, format!("miss {}", sb.tab_scrub_miss));
                        let audit = sb.scrub_checked > 0 && sb.scrub_bad == 0;
                        check(&mut ok, "SCRUB_AUDIT", audit, format!("{} checked {} bad", sb.scrub_checked, sb.scrub_bad));
                        check(&mut ok, "DBUF_REUSE_ZERO", sb.dcache_hits > 0 && sb.dcache_zero_checked > 0, format!("{} hits {} reused secret blocks read back zero", sb.dcache_hits, sb.dcache_zero_checked));
                        check(&mut ok, "TABFREE_PEAK", sb.dbuf_peak <= sa.dbuf_peak, format!("{} <= {}", sb.dbuf_peak, sa.dbuf_peak));
                        let r = rpcsv(&s, &gb_, &bb, hiding);
                        check(&mut ok, "RPCSV_VERIFY", r.is_ok(), r.err().unwrap_or_default());
                    }
                    (a, b) => check(&mut ok, "GPU_RUN", false, format!("{:?} {:?}", a.err(), b.err())),
                }
                println!("C2P_GPU_GATE {} {name}", if ok { "PASS" } else { "FAIL" });
            }
            Some("kat7") => kat7(&mut ok, &p, &args[2]),
            Some("layout") => {
                // PE(1, 4096, 16) slot table (spec 11.4 (b), (c)) vs the RPCS layout KAT.
                let txt = std::fs::read_to_string(&args[2]).expect("kat file");
                let kv = |l: &str, k: &str| -> String {
                    l.split_whitespace().find_map(|w| w.strip_prefix(&format!("{k}="))).unwrap_or("").to_string()
                };
                let want: Vec<c2p_gpu::pe::PeSlot> = txt
                    .lines()
                    .filter(|l| l.starts_with("SLOT "))
                    .map(|l| c2p_gpu::pe::PeSlot {
                        oracle: kv(l, "oracle").parse().unwrap(),
                        name: kv(l, "name"),
                        offset: kv(l, "offset").parse().unwrap(),
                        log_size: kv(l, "log_size").parse().unwrap(),
                    })
                    .collect();
                let got = c2p_gpu::pe::slots();
                check(&mut ok, "LAYOUT_SLOTS", got == want, format!("{} slots (KAT {})", got.len(), want.len()));
                let cells = |o: u32| got.iter().filter(|s| s.oracle == o).map(|s| 1u64 << s.log_size).sum::<u64>();
                let census = format!(
                    "CENSUS model_slots={} model_cells={} boundary_slots={} boundary_cells={}",
                    got.iter().filter(|s| s.oracle == 5).count(), cells(5), got.iter().filter(|s| s.oracle == 6).count(), cells(6)
                );
                check(&mut ok, "LAYOUT_CENSUS", txt.lines().any(|l| l == census), census.clone());
                for (n, o, sh) in [("model", 5u32, c2p_gpu::pe::MODEL), ("boundary", 6, c2p_gpu::pe::BOUNDARY)] {
                    let ps = c2p_gpu::pe::pad_start(o, sh);
                    let line = format!("PADSLOT {n} log_n={} log_m={} pad_coeffs={pc} start={ps} end={}", sh.0, sh.1, 1u64 << sh.0, pc = zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(o));
                    check(&mut ok, "LAYOUT_PADSLOT", txt.lines().any(|l| l == line), line.clone());
                    let below = got.iter().filter(|s| s.oracle == if n == "model" { 5 } else { 6 }).all(|s| s.offset + (1 << s.log_size) <= ps);
                    check(&mut ok, "LAYOUT_BELOW_PAD", below, n.to_string());
                }
                println!("C2P_GPU_GATE {} layout", if ok { "PASS" } else { "FAIL" });
            }
            Some("pecommit") => {
                // The model commitment of PE(1, 4096, 16) at (31, 6), label field 0x00010000: the 114 slots
                // from device memory (resident words) vs the same words as host slots: equal roots.
                let zk = args[2] == "e";
                let shape = Shape { log_n: c2p_gpu::pe::MODEL.0, log_m: c2p_gpu::pe::MODEL.1 };
                let cfg = CommitCfg { layer: c2p_gpu::END_LAYER, oracle: 5, salted: zk, zk, zk_e: zk };
                let slots: Vec<c2p_gpu::pe::PeSlot> = c2p_gpu::pe::slots().into_iter().filter(|s| s.oracle == 5).collect();
                // Slot j holds len_j <= 2^log_size words (shorter slots end in zeros, as the padded vocabulary).
                let lens: Vec<u64> = slots.iter().enumerate().map(|(j, s)| (1u64 << s.log_size) - if j % 3 == 0 { 4099 } else { 0 }).collect();
                let tot: u64 = lens.iter().sum();
                let mut m = Mix(0x5E5_0001);
                let words: Vec<B> = (0..tot).map(|_| B::from(m.canon())).collect();
                let mut at = 0usize;
                let mut host = Vec::new();
                for (s, &l) in slots.iter().zip(&lens) {
                    host.push(Slot { offset: s.offset, cells: &words[at..at + l as usize] });
                    at += l as usize;
                }
                let mut sd = [0x77u8; 32];
                let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
                let t = std::time::Instant::now();
                let hr = GpuCommitment::commit_slots(&gs, &host, shape, cfg, &p).map(|c| c.root());
                let th = t.elapsed().as_secs_f64();
                // SAFETY: B is 1 u64 word (Montgomery form), as commit_slots reads it.
                let raw: &[u64] = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u64, words.len()) };
                let d = TestDeviceCells::new(raw).expect("upload");
                let mut off = 0u64;
                let mut idx = std::collections::HashMap::new();
                for (s, &l) in slots.iter().zip(&lens) {
                    idx.insert(s.name.clone(), (off, l));
                    off += l;
                }
                let ds = c2p_gpu::pe::dev_slots(5, |n| idx.get(n).map(|&(o, l)| (unsafe { d.ptr().add(o as usize) }, l))).expect("dev slots");
                let t = std::time::Instant::now();
                let dr = unsafe { GpuCommitment::commit_dev_slots(&gs, &ds, true, shape, cfg, &p) }.map(|c| c.root());
                let td = t.elapsed().as_secs_f64();
                println!("PECOMMIT mode={} slots={} words={tot} host_s={th:.3} dev_s={td:.3}", if zk { 7 } else { 0 }, ds.len());
                check(&mut ok, "PECOMMIT_ROOTS", hr.is_ok() && hr == dr, format!("{:?} {:?}", hr.as_ref().map(|r| hex(r)), dr.as_ref().map(|r| hex(r))));
                println!("C2P_GPU_GATE {} pecommit", if ok { "PASS" } else { "FAIL" });
            }
            Some("orows") => {
                // orows <name> <salted> <zk 0|1|e> <dims>: the row-chunked opening re-encode
                // (Y-B1-35) gives the same bytes and transcript as the legacy buffer, at a lower peak.
                let name = &args[2];
                let salted = args[3] == "1";
                let zk_e = args[4] == "e";
                let zk = args[4] == "1" || zk_e;
                let dims = parse_dims(&args[5..]);
                let hiding = zk as u8;
                let s = setup_e(&dims, salted, zk, zk_e, false);
                let seed: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
                let mut base: Option<(Vec<[u8; 32]>, Vec<u8>, [u8; 32])> = None;
                for (rows, cap) in [(0i32, 0u64), (8, 0), (16, 0), (8, 1 << 20), (32, 0)] {
                    c2p_gpu::set_open_rows_for_test(rows, cap);
                    let _ = c2p_gpu::mem_stats(true);
                    let mut sd = seed;
                    let r = gpu_open(&s, &mut sd, &p, hiding);
                    let st = c2p_gpu::mem_stats(true);
                    println!("OROWS {name} rows={rows} cap={cap} own_dbuf_peak_MiB={:.1}", st.dbuf_peak as f64 / 1048576.0);
                    match (r, &base) {
                        (Ok(x), None) => base = Some(x),
                        (Ok(x), Some(b)) => check(&mut ok, "OROWS_SAME_BYTES", &x == b, format!("rows {rows} cap {cap} sha {}", sha(&x.1))),
                        (Err(e), _) => check(&mut ok, "OROWS_RUN", false, format!("rows {rows} cap {cap}: {e}")),
                    }
                }
                c2p_gpu::set_open_rows_for_test(8, 0);
                check(&mut ok, "OROWS_BASE", base.is_some(), String::new());
                println!("C2P_GPU_GATE {} {name}", if ok { "PASS" } else { "FAIL" });
            }
            Some("scrubfail") => {
                // A cudaMemset failure at a scrub is refused by name (Y3); the next call recovers.
                let dims = parse_dims(&args[2..]);
                let s = setup(&dims, false, false, false);
                let seed: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
                let run = || {
                    let mut sd = seed;
                    gpu_open(&s, &mut sd, &p, 0)
                };
                let base = run();
                check(&mut ok, "SCRUBFAIL_BASE", base.is_ok(), format!("{:?}", base.as_ref().err()));
                c2p_gpu::set_scrub_inject_for_test(true);
                let bad = run();
                c2p_gpu::set_scrub_inject_for_test(false);
                let named = matches!(&bad, Err(m) if m.contains("scrub failed: cudaMemset error"));
                check(&mut ok, "SCRUBFAIL_REFUSED", named, format!("{:?}", bad.as_ref().err()));
                // Drops after the refusal also failed their scrub: reported once, at the next call.
                let mut after = run();
                let mut tries = 1;
                while after.is_err() && tries < 3 {
                    after = run();
                    tries += 1;
                }
                check(&mut ok, "SCRUBFAIL_RECOVERS", after.is_ok(), format!("tries {tries} {:?}", after.as_ref().err()));
                let same = matches!((&base, &after), (Ok(a), Ok(b)) if a.1 == b.1);
                check(&mut ok, "SCRUBFAIL_SAME_BYTES", same, String::new());
                println!("C2P_GPU_GATE {} scrubfail", if ok { "PASS" } else { "FAIL" });
            }
            Some("negend") => negend(&mut ok, &p),
            Some("defer") => {
                // defer <name> <salted> <zk 0|e> <n_g> <L> <log_n:log_m> ...
                let (salted, zk_e) = (args[3] == "1", args[4] == "e");
                let (n_g, l_n): (usize, usize) = (args[5].parse().expect("n_g"), args[6].parse().expect("L"));
                let dims = parse_dims(&args[7..]);
                c2p_gpu::set_phase_log(std::env::var("C2P_PHASE").is_ok());
                defer(&mut ok, &p, &args[2], salted, zk_e, n_g, l_n, &dims);
                println!("C2P_GPU_GATE {} {}", if ok { "PASS" } else { "FAIL" }, args[2]);
            }
            Some("defkat") => {
                defkat(&mut ok, &p, &args[2], &args[3]);
            }
            Some("katend") => {
                katend(&mut ok, &p, &args[2], &args[3]);
                println!("C2P_GPU_GATE {} katend", if ok { "PASS" } else { "FAIL" });
            }
            Some("big") => {
                let name = &args[2];
                let dims = parse_dims(&args[3..]);
                let mut s = setup(&dims, false, false, true);
                // 1 large slot on the main (2^26 cells): the virtual rounds on a big claim.
                let mut m = Mix(0xB16_5107);
                let point: Vec<Gl3> = (0..26).map(|_| m.e()).collect();
                let value = claim_value(&s.cells[0], 0, &point);
                s.claims[0].push(Claim { slot: Subcube { offset: 0, log_size: 26 }, point, value });
                let mut sd = [0x5Au8; 32];
                match gpu_open(&s, &mut sd, &p, 0) {
                    Err(e) => check(&mut ok, "GPU_RUN", false, e),
                    Ok((groots, gb, _)) => {
                        println!("GPU {name} dims={dims:?} proof_len={} sha256={} root0={}", gb.len(), sha(&gb), hex(&groots[0]));
                        let r = rpcsv(&s, &groots, &gb, 0);
                        check(&mut ok, "RPCSV_VERIFY", r.is_ok(), r.err().unwrap_or_default());
                        tamper(&mut ok, &s, &groots, &gb, 0);
                    }
                }
                println!("C2P_GPU_GATE {} {name}", if ok { "PASS" } else { "FAIL" });
            }
            Some("bigz") => {
                // GPU only at large shapes in any mode, phase and memory lines (own DBuf peak).
                let (name, salted, zk_e) = (&args[2], args[3] == "1", args[4] == "e");
                let zk = args[4] == "1" || zk_e;
                let mut rest: Vec<String> = args[5..].to_vec();
                // --tabfree N: the level-release threshold in ext3 cells (0: default 2^22).
                if let Some(i) = rest.iter().position(|a| a == "--tabfree") {
                    c2p_gpu::set_tab_free_min_for_test(rest[i + 1].parse().expect("--tabfree N"));
                    rest.drain(i..i + 2);
                }
                let dims = parse_dims(&rest);
                let mut s = setup_e(&dims, salted, zk, zk_e, true);
                let mut m = Mix(0xB16_5107);
                let point: Vec<Gl3> = (0..26).map(|_| m.e()).collect();
                let value = claim_value(&s.cells[0], 0, &point);
                s.claims[0].push(Claim { slot: Subcube { offset: 0, log_size: 26 }, point, value });
                c2p_gpu::set_phase_log(true);
                let _ = c2p_gpu::mem_stats(true);
                let mut sd = [0x5Au8; 32];
                let t = std::time::Instant::now();
                match gpu_open(&s, &mut sd, &p, zk as u8) {
                    Err(e) => check(&mut ok, "GPU_RUN", false, e),
                    Ok((groots, gb, _)) => {
                        let st = c2p_gpu::mem_stats(false);
                        println!(
                            "GPU {name} mode={} dims={dims:?} ell_max={} proof_len={} sha256={} wall_ms={:.1}",
                            s.cfgs[0].mode(), s.ell_max, gb.len(), sha(&gb), t.elapsed().as_secs_f64() * 1e3
                        );
                        println!("MEM {name} own_dbuf_peak_MiB={:.1} {st:?}", st.dbuf_peak as f64 / 1048576.0);
                        let r = rpcsv(&s, &groots, &gb, zk as u8);
                        check(&mut ok, "RPCSV_VERIFY", r.is_ok(), r.err().unwrap_or_default());
                        tamper(&mut ok, &s, &groots, &gb, zk as u8);
                    }
                }
                println!("C2P_GPU_GATE {} {name}", if ok { "PASS" } else { "FAIL" });
            }
            Some("bench") => {
                let iters: usize = args[2].parse().expect("iters");
                let dims = parse_dims(&args[3..]);
                let mut s = setup(&dims, false, false, true);
                c2p_gpu::set_phase_log(true);
                for it in 0..iters {
                    let mut sd = [0x5Au8; 32];
                    let t0 = std::time::Instant::now();
                    let gs = GpuSeed::from_bytes_for_test(&mut sd).expect("seed");
                    let mut gc = Vec::new();
                    for x in 0..s.shapes.len() {
                        let t = std::time::Instant::now();
                        let c = GpuCommitment::commit(&gs, &s.cells[x], s.shapes[x], s.cfgs[x], &p).expect("commit");
                        println!("BENCH it={it} commit x={x} ms={:.3}", t.elapsed().as_secs_f64() * 1e3);
                        if x > 0 {
                            gc.push(c);
                            continue;
                        }
                        // The main again through the device entry (cells uploaded before the timer).
                        let hroot = c.root();
                        drop(c);
                        // The main from 1 dense host slot of Montgomery words (as the prover holds
                        // them); the words are converted in place and back, outside the timer.
                        mont_in_place(&mut s.cells[0], true);
                        let base: &[B] = unsafe { std::slice::from_raw_parts(s.cells[0].as_ptr() as *const B, s.cells[0].len()) };
                        let t = std::time::Instant::now();
                        let cs = GpuCommitment::commit_slots(&gs, &[Slot { offset: 0, cells: base }], s.shapes[0], s.cfgs[0], &p)
                            .expect("commit_slots");
                        println!(
                            "BENCH it={it} commit_slots x=0 ms={:.3} root_eq={}",
                            t.elapsed().as_secs_f64() * 1e3,
                            cs.root() == hroot
                        );
                        check(&mut ok, "SLOTS_ROOT", cs.root() == hroot, format!("it {it}"));
                        drop(cs);
                        mont_in_place(&mut s.cells[0], false);
                        let d = TestDeviceCells::new(&s.cells[0]).expect("upload");
                        let t = std::time::Instant::now();
                        let cd = unsafe { GpuCommitment::commit_device(&gs, d.ptr(), s.shapes[0], s.cfgs[0], &p) }.expect("commit_device");
                        println!(
                            "BENCH it={it} commit_device x=0 ms={:.3} root_eq={}",
                            t.elapsed().as_secs_f64() * 1e3,
                            cd.root() == hroot
                        );
                        check(&mut ok, "DEVICE_ROOT", cd.root() == hroot, format!("it {it}"));
                        drop(d);
                        gc.push(cd);
                    }
                    let refs: Vec<&GpuCommitment<'_>> = gc.iter().collect();
                    let mut tg = chain(0);
                    let t = std::time::Instant::now();
                    let gb = c2p_gpu::open(&refs, &s.claims, &p, &mut tg).expect("open");
                    println!("BENCH it={it} open ms={:.3} bytes={} sha256={}", t.elapsed().as_secs_f64() * 1e3, gb.len(), sha(&gb));
                    println!("BENCH it={it} total ms={:.3}", t0.elapsed().as_secs_f64() * 1e3);
                    if it + 1 == iters {
                        let roots: Vec<[u8; 32]> = gc.iter().map(|c| c.root()).collect();
                        let r = rpcsv(&s, &roots, &gb, 0);
                        check(&mut ok, "RPCSV_VERIFY", r.is_ok(), r.err().unwrap_or_default());
                    }
                }
                println!("C2P_GPU_GATE {} bench", if ok { "PASS" } else { "FAIL" });
            }
            _ => {
                eprintln!("usage: c2p_gpu_gate gate|big|bench ...");
                return false;
            }
        }
        let _ = canon;
        ok
    }
}

fn main() {
    if let Some(m) = zkml_proto::resident::model::sound::test_seed_private_refusal() { eprintln!("{m}"); std::process::exit(2); }
    #[cfg(all(feature = "c2p_test_seed", feature = "skel"))]
    {
        let ok = gate::run(std::env::args().collect());
        std::process::exit(if ok { 0 } else { 1 });
    }
    #[cfg(not(all(feature = "c2p_test_seed", feature = "skel")))]
    {
        eprintln!("c2p_gpu_gate needs --features c2p_test_seed,skel");
        std::process::exit(2);
    }
}
