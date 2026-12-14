//! Gate of the version-4 proof-end driver (`zkml_proto::skel::v4`): the
//! registered layout `PE(1, S, L)` against the RPCS layout KAT, the model
//! (oracle 5) and boundary (oracle 6) commitments through the GPU API, the
//! claim sink, `O_end`, and RPCS-V `verify_end_test` (separate author) on
//! the wire bytes, with 1-byte tampers and a wrong claim refused.
//!
//! Usage (needs `--features skel,cuda_kernels`):
//!   v4_end_gate <batch> <seq> <layers> <open|private> [<layout kat file>]
//! Seq 128 and 4096 run the 1B layouts, seq 256 the Llama Nano 8M layout
//! (`V4_END_GATE_BWD=1`: with the backward slots of oracle 6).
//! Last line: V4_END_GATE PASS|FAIL.

#[cfg(all(feature = "skel", feature = "cuda_kernels"))]
mod gate {
    use zkml_proto::c2p_gpu::{GpuSeed, Slot, END_LAYER};
    use zkml_proto::skel::v4::{dims_nano, pd_dims, root_record, EndLayout, EndMode, EndProver, ORACLE_BOUNDARY, ORACLE_MODEL};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{Claim, Subcube};
    use zkml_reduction::fasr_next::c2p_verify::v4::{verify_end_test, EndStatement};
    use zkml_reduction::fasr_next::c2p_verify::verify::{Commitment, Shape, Statement};
    use zkml_reduction::fasr_next::c2p_verify::{gf, verify as v};
    use zkml_reduction::fasr_next::field::{ChallengeField, P};
    use zkml_reduction::fasr_next::fs::{ext_bytes, Blake3Chain, FsChain};
    use zkml_reduction::goldilocks::{eq_weights_serial, Goldilocks as B, Goldilocks3 as Gl3};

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

    fn check(ok: &mut bool, name: &str, pass: bool, detail: String) {
        println!("{} {name} {detail}", if pass { "CHECK OK" } else { "CHECK FAIL" });
        *ok &= pass;
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn chain() -> Blake3Chain {
        Blake3Chain::new_versioned(3, b"v4-end-gate", 0, Gl3::FIELD_ID, &[0u8; 32])
    }

    fn layout_kat(ok: &mut bool, lay: &EndLayout, path: &str) {
        let txt = std::fs::read_to_string(path).expect("kat file");
        let kv = |l: &str, k: &str| -> String {
            l.split_whitespace().find_map(|w| w.strip_prefix(&format!("{k}="))).unwrap_or("").to_string()
        };
        let want: Vec<(u32, String, u64, u32)> = txt
            .lines()
            .filter(|l| l.starts_with("SLOT "))
            .map(|l| (kv(l, "oracle").parse().unwrap(), kv(l, "name"), kv(l, "offset").parse().unwrap(), kv(l, "log_size").parse().unwrap()))
            .collect();
        let got: Vec<(u32, String, u64, u32)> = lay.slots.iter().map(|s| (s.oracle, s.name.clone(), s.offset, s.log_size)).collect();
        check(ok, "LAYOUT_SLOTS", got == want, format!("{} slots (KAT {})", got.len(), want.len()));
        let census = format!(
            "CENSUS model_slots={} model_cells={} boundary_slots={} boundary_cells={}",
            lay.slots.iter().filter(|s| s.oracle == 5).count(),
            lay.cells(5),
            lay.slots.iter().filter(|s| s.oracle == 6).count(),
            lay.cells(6)
        );
        check(ok, "LAYOUT_CENSUS", txt.lines().any(|l| l == census), census);
        for (n, o) in [("model", 5u32), ("boundary", 6)] {
            let (ln, lm) = lay.shape(o);
            let line = format!("PADSLOT {n} log_n={ln} log_m={lm} pad_coeffs={pc} start={} end={}", lay.pad_start(o), 1u64 << ln, pc = zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(o));
            check(ok, "LAYOUT_PADSLOT", txt.lines().any(|l| l == line), line);
        }
        let line = format!("SHAPES model=({},{}) boundary=({},{}) mask=({},1)", lay.model.0, lay.model.1, lay.boundary.0, lay.boundary.1, lay.ell_max() + 1);
        check(ok, "LAYOUT_SHAPES", txt.lines().any(|l| l.starts_with(&line)), line);
    }

    fn vclaim(c: &Claim<Gl3>) -> v::Claim {
        let e = |x: Gl3| gf::E::from_bytes(&ext_bytes(&[x])).expect("canonical");
        v::Claim { offset: c.slot.offset, log_size: c.slot.log_size, point: c.point.iter().map(|&x| e(x)).collect(), value: e(c.value) }
    }

    /// The layout of the arguments: the 1B registry at seq 128 and 4096, Nano at seq 256.
    fn layout_of(batch: u32, seq: u32, layers: u32, bwd: bool) -> Result<EndLayout, String> {
        if batch != 1 {
            return Err(format!("proof-end layout PE({batch}, {seq}, {layers}) is not registered"));
        }
        match seq {
            256 => EndLayout::pe_dims(&dims_nano(seq, layers), bwd),
            _ if bwd => Err("the backward layout is defined for the Nano shape only".into()),
            _ => EndLayout::pe(batch, seq, layers),
        }
    }

    pub fn run(args: Vec<String>) -> bool {
        let mut ok = true;
        let n = |i: usize| args[i].parse::<u32>().expect("number");
        let bwd = std::env::var("V4_END_GATE_BWD").as_deref() == Ok("1");
        let lay = layout_of(n(1), n(2), n(3), bwd).expect("registered layout");
        check(&mut ok, "LAYOUT_DERIVED", lay.validate_for_dims().is_ok(), format!("PE({}, {}, {}) bwd={bwd}", n(1), n(2), n(3)));
        // The verifier registry holds the same shapes at the same options.
        {
            use zkml_reduction::fasr_next::c2p_verify::v4::{pe_shapes_opts, PeOpts};
            let reg = pe_shapes_opts((n(1), n(2), n(3)), PeOpts { bwd: lay.bwd, gains: lay.gains });
            check(&mut ok, "LAYOUT_REGISTRY", reg == Some((lay.model, lay.boundary)), format!("{reg:?}"));
        }
        if let Some(d) = lay.dims {
            let pd = pd_dims(&d);
            check(&mut ok, "PD_DIMS", lay.check_pd_dims(pd).is_ok(), format!("{pd:?}"));
            let mut other = pd;
            other[2] ^= 1 << 8;
            let r = lay.check_pd_dims(other);
            check(&mut ok, "PD_DIMS_MISMATCH", r.as_ref().is_err_and(|e| e.starts_with(zkml_proto::skel::v4::NAME_PE_DIMS)), format!("{r:?}"));
        }
        let mode = if args[4] == "private" { EndMode::Private } else { EndMode::Open };
        if let Some(k) = args.get(5) {
            layout_kat(&mut ok, &lay, k);
        }
        let p = Params::SETTLED;
        let mut sd_rng = Mix(0x04E4_D000 + n(3) as u64);
        // Slot data: every slot of log_size <= 24 holds that many cells; the
        // 2 vocabulary slots stay 0 (unused, no claim).
        let mut data: Vec<(u32, u64, u32, Vec<B>)> = Vec::new();
        for s in &lay.slots {
            if s.log_size <= 24 {
                let mut m = Mix(sd_rng.next());
                data.push((s.oracle, s.offset, s.log_size, (0..1u64 << s.log_size).map(|_| B::from(m.canon())).collect()));
            }
        }
        let gs = GpuSeed::fresh().expect("seed");
        let mut pr = EndProver::new(&gs, p, lay.clone(), mode);
        let slots_of = |o: u32| -> Vec<Slot<'_>> {
            data.iter().filter(|d| d.0 == o).map(|d| Slot { offset: d.1, cells: &d.3 }).collect()
        };
        let t = std::time::Instant::now();
        let mr = pr.commit_host(ORACLE_MODEL, &slots_of(ORACLE_MODEL));
        let br = pr.commit_host(ORACLE_BOUNDARY, &slots_of(ORACLE_BOUNDARY));
        println!("COMMIT model+boundary_s {:.3}", t.elapsed().as_secs_f64());
        let (Ok(mr), Ok(br)) = (mr, br) else {
            check(&mut ok, "COMMIT", false, "commit refused".into());
            return false;
        };
        check(&mut ok, "ROOT_RECORDS", mr == root_record(&lay, mode, ORACLE_MODEL, mr.root) && br.bytes().len() == 53, format!("MR14 root {} BR14 root {}", hex(&mr.root), hex(&br.root)));
        // 1 claim per slot with data (model slots only in the open profile).
        let mut claims: Vec<Vec<Claim<Gl3>>> = vec![Vec::new(), Vec::new()];
        for (o, off, ls, cells) in &data {
            if *o == ORACLE_MODEL && mode == EndMode::Private {
                continue;
            }
            let mut m = Mix(0xC1A1_4000 + *off + *o as u64);
            let point: Vec<Gl3> = (0..*ls).map(|_| m.e()).collect();
            let eq = eq_weights_serial(&point);
            let value: Gl3 = eq.iter().zip(cells).map(|(e, &c)| *e * Gl3::from_base(c)).sum();
            let name = lay.slots.iter().find(|s| s.oracle == *o && s.offset == *off).map(|s| s.name.clone()).unwrap_or_default();
            let r = pr.claims.add(*o, &name, point.clone(), value);
            check(&mut ok, "SINK_ADD", r.is_ok(), format!("{name} {r:?}"));
            claims[(*o - 5) as usize].push(Claim { slot: Subcube { offset: *off, log_size: *ls }, point, value });
        }
        if mode == EndMode::Private {
            let gl = lay.slot("gate_0", ORACLE_MODEL).expect("gate_0").log_size as usize;
            let r = pr.claims.add(ORACLE_MODEL, "gate_0", vec![Gl3::from_base(B::from(0u64)); gl], Gl3::from_base(B::from(0u64)));
            check(&mut ok, "SINK_WEIGHT_IN_CLEAR", r.as_ref().is_err_and(|e| e == "weight claim in clear"), format!("{r:?}"));
        }
        let mut vlin: Vec<v::LinClaim> = Vec::new();
        if mode == EndMode::Private {
            // 1 linear claim, 2 terms: 3 coef * gate_0(p) + 5 coef * x0(q), values by direct MLE.
            let mut m = Mix(0x11AE_0001);
            let mut terms = Vec::new();
            let mut total = Gl3::from_base(B::from(0u64));
            for (x, o, name) in [(0usize, ORACLE_MODEL, "gate_0"), (1, ORACLE_BOUNDARY, "x0")] {
                let s = lay.slot(name, o).expect("slot");
                let cells = &data.iter().find(|d| d.0 == o && d.1 == s.offset).expect("data").3;
                let point: Vec<Gl3> = (0..s.log_size).map(|_| m.e()).collect();
                let coef = m.e();
                let val: Gl3 = eq_weights_serial(&point).iter().zip(cells).map(|(e, &c)| *e * Gl3::from_base(c)).sum();
                total = total + coef * val;
                terms.push(zkml_proto::c2p_gpu::LinTerm { x, offset: s.offset, log_size: s.log_size, point, coef });
            }
            vlin.push(v::LinClaim {
                terms: terms.iter().map(|t| v::LinTerm {
                    oracle: 5 + t.x as u32, offset: t.offset, log_size: t.log_size,
                    point: t.point.iter().map(|&x| gf::E::from_bytes(&ext_bytes(&[x])).expect("canonical")).collect(),
                    coef: gf::E::from_bytes(&ext_bytes(&[t.coef])).expect("canonical"),
                }).collect(),
                value: gf::E::from_bytes(&ext_bytes(&[total])).expect("canonical"),
            });
            pr.lin.push(zkml_proto::c2p_gpu::LinClaim { terms, value: total });
        }
        println!("CLAIMS model {} boundary {}", claims[0].len(), claims[1].len());
        let mut tr = chain();
        let t = std::time::Instant::now();
        let end = pr.finish(&mut tr);
        println!("O_END open_s {:.3}", t.elapsed().as_secs_f64());
        let end = match end {
            Ok(e) => e,
            Err(e) => {
                check(&mut ok, "O_END", false, e);
                return false;
            }
        };
        println!("O_END wire_len {} mask_root {:?}", end.wire.len(), end.mask_root.map(|r| hex(&r)));
        let h1 = mode == EndMode::Private;
        let vmode = mode.byte();
        let mut shapes = vec![
            Shape { log_n: lay.model.0, log_m: lay.model.1, oracle: 5 },
            Shape { log_n: lay.boundary.0, log_m: lay.boundary.1, oracle: 6 },
        ];
        let mut cs = vec![
            Commitment { root: end.model_root, log_n: lay.model.0, log_m: lay.model.1, layer: END_LAYER, oracle: 5, mode: vmode },
            Commitment { root: end.boundary_root, log_n: lay.boundary.0, log_m: lay.boundary.1, layer: END_LAYER, oracle: 6, mode: vmode },
        ];
        if h1 {
            let (ln, lm) = (lay.ell_max() + 1, 1);
            shapes.push(Shape { log_n: ln, log_m: lm, oracle: 7 });
            cs.push(Commitment { root: end.mask_root.expect("mask root"), log_n: ln, log_m: lm, layer: END_LAYER, oracle: 7, mode: vmode });
        }
        let st = Statement {
            field_id: v::FIELD_GF3,
            regime: v::Regime::Unique,
            params: v::SETTLED,
            layer: v::END_LAYER_FIELD,
            mode: vmode,
            shapes,
        };
        let mut singles: Vec<Vec<v::Claim>> = claims.iter().map(|c| c.iter().map(vclaim).collect()).collect();
        if h1 {
            singles.push(Vec::new());
        }
        let est = EndStatement { st, model_root: end.model_root, boundary_root: end.boundary_root, weights_hidden: h1 };
        let run_v = |est: &EndStatement, singles: &[Vec<v::Claim>], proof: &[u8]| {
            let mut tv = chain();
            verify_end_test(&mut tv, est, &v::SETTLED, &cs, singles, &vlin, proof).map(|_| tv.digest()).map_err(|e| format!("{:?}: {}", e.site, e.why))
        };
        let r = run_v(&est, &singles, &end.wire);
        check(&mut ok, "RPCSV_VERIFY_END", r.is_ok(), format!("{:?}", r.as_ref().map(|d| hex(d))));
        check(&mut ok, "TRANSCRIPT_EQUAL", r.as_ref().is_ok_and(|d| *d == tr.digest()), hex(&tr.digest()));
        for pos in [0, end.wire.len() / 7, end.wire.len() / 3, end.wire.len() / 2, end.wire.len() - 1] {
            let mut b = end.wire.clone();
            b[pos] ^= 1;
            let r = run_v(&est, &singles, &b);
            check(&mut ok, "TAMPER", r.is_err(), format!("byte {pos}: {}", r.err().unwrap_or_else(|| "ACCEPTED".into())));
        }
        let mut bad = singles.clone();
        if let Some(c) = bad[1].first_mut() {
            c.value = c.point[0];
        }
        let r = run_v(&est, &bad, &end.wire);
        check(&mut ok, "WRONG_CLAIM_VALUE", r.is_err(), format!("{:?}", r.err()));
        let mut e2 = est.clone();
        e2.model_root[0] ^= 1;
        let r = run_v(&e2, &singles, &end.wire);
        check(&mut ok, "MODEL_ROOT_DIFFERS", r.is_err(), format!("{:?}", r.err()));
        ok
    }
}

fn main() {
    if let Some(m) = zkml_proto::resident::model::sound::test_seed_private_refusal() { eprintln!("{m}"); std::process::exit(2); }
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    {
        let ok = gate::run(std::env::args().collect());
        println!("V4_END_GATE {}", if ok { "PASS" } else { "FAIL" });
        std::process::exit(if ok { 0 } else { 1 });
    }
    #[cfg(not(all(feature = "skel", feature = "cuda_kernels")))]
    {
        eprintln!("v4_end_gate needs --features skel,cuda_kernels");
        std::process::exit(2);
    }
}
