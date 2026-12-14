//! Gate of the version-4 claim routing at the real shape `PE(1, 128, 1)`:
//! the RPCS `O_end` KAT inputs (mode 0) go through the port prover's routing
//! calls (`route::claim`, the same calls the prover's former opening sites
//! make), then the `EndProver`, and the wire must equal the KAT bytes.
//!
//! Usage (needs `--features field_k3,skel,cuda_kernels`):
//!   p4a_route_gate <c2p_kat_end_open_pe128x1_m0_v1.txt>
//! Last line: P4A_ROUTE_GATE PASS|FAIL.

#[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
mod gate {
    use sha2::{Digest, Sha256};
    use zkml_proto::c2p_gpu::{GpuSeed, LinClaim, LinTerm, Slot, END_LAYER};
    use zkml_proto::skel::v4::{route, EndLayout, EndMode, EndProver, ORACLE_BOUNDARY, ORACLE_MODEL};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::field::{ChallengeField, P};
    use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain};
    use zkml_reduction::goldilocks::{Goldilocks as B, Goldilocks3 as Gl3};

    struct Mix(u64);
    impl Mix {
        fn canon(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let x = z ^ (z >> 31);
            if x >= P { x - P } else { x }
        }
    }

    fn check(ok: &mut bool, name: &str, pass: bool, detail: String) {
        println!("{} {name} {detail}", if pass { "CHECK OK" } else { "CHECK FAIL" });
        *ok &= pass;
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn kv(l: &str, k: &str) -> String {
        l.split_whitespace().find_map(|w| w.strip_prefix(&format!("{k}="))).unwrap_or("").to_string()
    }

    /// `(c0,c1,c2)` of 16 hex digits each.
    fn e3(s: &str) -> Gl3 {
        let v: Vec<B> = s
            .trim_matches(|c| c == '(' || c == ')')
            .split(',')
            .map(|h| B::from(u64::from_str_radix(h, 16).expect("hex limb")))
            .collect();
        Gl3::from_coords(&v).expect("3 coords")
    }

    /// The `point=[...]` list of a KAT line.
    fn point(l: &str) -> Vec<Gl3> {
        let a = l.split("point=[").nth(1).expect("point");
        let a = a.split(']').next().expect("end");
        a.split("),(").map(|x| e3(&format!("({}", x.trim_start_matches('(')).trim_end_matches(')').to_string())).collect()
    }

    fn val(l: &str) -> Gl3 {
        let a = l.split("value=").nth(1).expect("value");
        e3(a.split(')').next().expect("end").trim_start_matches('(').trim())
    }

    fn val_coef(l: &str) -> Gl3 {
        let a = l.split("coef=").nth(1).expect("coef");
        e3(a.split(')').next().expect("end").trim_start_matches('(').trim())
    }

    /// The kind a slot name routes under (`gate_0` is `gate` of layer 0).
    fn kind_of(name: &str) -> (&str, Option<u32>) {
        match name.rsplit_once('_') {
            Some((k, l)) if l.parse::<u32>().is_ok() => (k, l.parse().ok()),
            _ => (name, None),
        }
    }

    pub fn run(args: Vec<String>) -> bool {
        let mut ok = true;
        let txt = std::fs::read_to_string(&args[1]).expect("kat file");
        let lay = EndLayout::pe(1, 128, 1).expect("registered layout");
        let by_off = |o: u32, off: u64| lay.slots.iter().find(|s| s.oracle == o && s.offset == off).cloned();

        // The KAT singles through the routing calls, in KAT order.
        route::begin(lay.clone(), EndMode::Open);
        let mut covered = Vec::new();
        for l in txt.lines().filter(|l| l.starts_with("SINGLE ")) {
            let o = 5 + kv(l, "x").parse::<u32>().unwrap();
            let (off, ls) = (kv(l, "offset").parse::<u64>().unwrap(), kv(l, "log_size").parse::<u32>().unwrap());
            let s = by_off(o, off).expect("a slot at the KAT offset");
            check(&mut ok, "SLOT_OF_KAT_CLAIM", s.log_size == ls, format!("{} offset {off} log_size {ls}", s.name));
            let (kind, layer) = kind_of(&s.name);
            if let Some(l0) = layer {
                route::set_layer(l0);
            }
            route::claim(kind, &point(l), val(l));
            covered.push(s.name.clone());
        }
        let mut lam = route::take().expect("sink");
        check(&mut ok, "ROUTED_COUNT", lam.counts() == (4, 1), format!("{:?}", lam.counts()));
        println!("COVERED {covered:?}");
        let not: Vec<&str> = lay
            .slots
            .iter()
            .filter(|s| s.oracle == 5 && !covered.contains(&s.name) && !s.name.ends_with("_0") && s.name != "embedding")
            .map(|s| s.name.as_str())
            .collect();
        println!("NOT_COVERED_BY_KAT (L>1 slots, not in PE(1,128,1)): {}", not.len());
        println!("NOT_COVERED_BY_KAT layer-0 slots: up_0 down_0 wo_0 wv_0 embedding; boundary: row scales, logit row, msc (private)");

        // Cells: oracle 5 all census, oracle 6 only x0 (open profile).
        let t = std::time::Instant::now();
        let cells_o5: Vec<B> = {
            let mut m = Mix(0xE4D0_1000);
            (0..lay.cells(ORACLE_MODEL)).map(|_| B::from(m.canon())).collect()
        };
        let x0 = lay.slot("x0", ORACLE_BOUNDARY).expect("x0");
        let cells_o6: Vec<B> = {
            let mut m = Mix(0xE4D0_1001);
            let mut v = Vec::with_capacity(1 << x0.log_size);
            for i in 0..x0.offset + (1u64 << x0.log_size) {
                let c = m.canon();
                if i >= x0.offset {
                    v.push(B::from(c));
                }
            }
            v
        };
        println!("CELLS gen_s {:.3}", t.elapsed().as_secs_f64());

        let gs = GpuSeed::fresh().expect("seed");
        let mut pr = EndProver::new(&gs, Params::SETTLED, lay.clone(), EndMode::Open);
        let m5: Vec<Slot<'_>> = lay
            .slots
            .iter()
            .filter(|s| s.oracle == 5)
            .map(|s| Slot { offset: s.offset, cells: &cells_o5[s.offset as usize..(s.offset + (1u64 << s.log_size)) as usize] })
            .collect();
        let m6 = vec![Slot { offset: x0.offset, cells: &cells_o6 }];
        let mr = pr.commit_host(ORACLE_MODEL, &m5).expect("commit 5");
        let br = pr.commit_host(ORACLE_BOUNDARY, &m6).expect("commit 6");
        for (name, root, line) in [("MODEL_ROOT", mr.root, "COMMIT x=0"), ("BOUNDARY_ROOT", br.root, "COMMIT x=1")] {
            let l = txt.lines().find(|l| l.starts_with(line)).expect("commit line");
            check(&mut ok, name, hex(&root) == kv(l, "root"), hex(&root));
        }

        // The sink moves into the prover; the 2 linear claims come from the KAT.
        pr.claims = lam;
        let lines: Vec<&str> = txt.lines().collect();
        let mut lin: Vec<(usize, LinClaim<Gl3>)> = Vec::new();
        for (i, l) in lines.iter().enumerate().filter(|(_, l)| l.starts_with("LINCLAIM ")) {
            let mut terms = Vec::new();
            for t in lines[i + 1..].iter().take_while(|t| !t.starts_with("LINCLAIM") && t.starts_with("LINTERM") || t.starts_with("LINBYTES")) {
                if !t.starts_with("LINTERM") {
                    continue;
                }
                terms.push(LinTerm {
                    x: kv(t, "oracle").parse::<usize>().unwrap() - 5,
                    offset: kv(t, "offset").parse().unwrap(),
                    log_size: kv(t, "log_size").parse().unwrap(),
                    point: point(t),
                    coef: val_coef(t),
                });
            }
            lin.push((kv(l, "input_index").parse().unwrap(), LinClaim { terms, value: val(l) }));
        }
        lin.sort_by_key(|x| x.0);
        pr.lin = lin.into_iter().map(|x| x.1).collect();
        println!("LIN claims {}", pr.lin.len());

        let mut tr = Blake3Chain::new_versioned(3, b"c2p-test", 1, Gl3::FIELD_ID, &[0u8; 32]);
        let t = std::time::Instant::now();
        let end = pr.finish(&mut tr).expect("O_end");
        println!("O_END open_s {:.3} wire_len {}", t.elapsed().as_secs_f64(), end.wire.len());
        let proof = txt.lines().find(|l| l.starts_with("PROOF ")).expect("PROOF line");
        let d: [u8; 32] = Sha256::digest(&end.wire).into();
        let sha = hex(&d);
        check(&mut ok, "WIRE_LEN", end.wire.len().to_string() == kv(proof, "len"), end.wire.len().to_string());
        check(&mut ok, "WIRE_SHA256", sha == kv(proof, "sha256"), sha);
        let _ = END_LAYER;
        ok
    }
}

fn main() {
    if let Some(m) = zkml_proto::resident::model::sound::test_seed_private_refusal() { eprintln!("{m}"); std::process::exit(2); }
    #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
    {
        let ok = gate::run(std::env::args().collect());
        println!("P4A_ROUTE_GATE {}", if ok { "PASS" } else { "FAIL" });
        std::process::exit(if ok { 0 } else { 1 });
    }
    #[cfg(not(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3")))]
    {
        eprintln!("p4a_route_gate needs --features field_k3,skel,cuda_kernels");
        std::process::exit(2);
    }
}
