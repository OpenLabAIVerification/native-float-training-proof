//! c2-only forgeries on the composed verifier (field_k3 only).
//!
//! Reads an honest proof file and the auditor's expectation, changes ONLY
//! coordinate 2 of one challenge-dependent message of layer 0, and runs the
//! same composed verifier `zkml_verify_file` runs (`verify_sound_inference_streamed`),
//! in process. A range hook records the scope path and the count of transcript
//! ops at the last event before the verdict, so each refusal names its site.
//! The honest twin must ACCEPT first. A refusal counts only at its pinned site
//! (scope leaf and op, pinned for the 1x128x1 L1 private-weights k = 3 shape).
//! Prints `C2_FORGE_PASS refused=<n>` or exits 1.
//!
//! Run: cargo run --release -p zkml-reduction --features field_k3 \
//!        --example gen_k3_c2_forge -- <proof.zkp> <model.zkexp>

#[cfg(not(feature = "field_k3"))]
fn main() {
    println!("C2_FORGE_SKIP: needs --features field_k3");
}

#[cfg(feature = "field_k3")]
fn main() {
    imp::main()
}

#[cfg(feature = "field_k3")]
mod imp {
    use std::sync::Mutex;
    use zkml_reduction::goldilocks::{ext_basis, Ext as E};
    use zkml_reduction::profile::{set_range_hooks, RangeHooks};
    use zkml_reduction::proof_wire;
    use zkml_reduction::resident::model::sound::{LayerSource, ModelSoundProof};
    use zkml_reduction::verifier_boundary::verify_sound_inference_streamed;
    use zkml_verifier::expectation::ModelExpectation;

    struct Trace {
        stack: Vec<String>,
        events: usize,
        fs_ops: usize,
        last: (usize, usize, String),
    }
    static TR: Mutex<Trace> =
        Mutex::new(Trace { stack: Vec::new(), events: 0, fs_ops: 0, last: (0, 0, String::new()) });

    fn push(name: &str) {
        let mut t = TR.lock().unwrap();
        t.events += 1;
        if name.starts_with("fs.") || name.starts_with("nfs.") {
            t.fs_ops += 1;
        }
        t.stack.push(name.to_string());
        let path: Vec<&str> = t.stack.iter().map(|s| s.as_str()).filter(|s| !s.starts_with("fs.")).collect();
        t.last = (t.events, t.fs_ops, path.join("/"));
    }
    fn pop() {
        TR.lock().unwrap().stack.pop();
    }
    fn mark(_: &str) {}

    fn reset() {
        let mut t = TR.lock().unwrap();
        *t = Trace { stack: Vec::new(), events: 0, fs_ops: 0, last: (0, 0, String::new()) };
    }

    /// `x + X^2`: coordinate 2 only.
    fn c2(x: &mut E) {
        *x += ext_basis(2);
    }

    type Edit = fn(&mut ModelSoundProof) -> bool;

    /// Transcript ops of the honest pinned run (shape check before the sites).
    const PIN_FS_OPS: usize = 352_884;

    pub fn main() {
        let args: Vec<String> = std::env::args().collect();
        if args.len() != 3 {
            eprintln!("usage: gen_k3_c2_forge <proof.zkp> <model.zkexp>");
            std::process::exit(2);
        }
        let exp = ModelExpectation::from_bytes(&std::fs::read(&args[2]).expect("read expectation"))
            .expect("expectation");
        zkml_reduction::privacy_profile::adopt(exp.profile).expect("profile");
        let (stmt, honest) = proof_wire::read_proof_file(&args[1]).expect("read proof");
        exp.check(&stmt).expect("expectation binds the statement");
        assert!(set_range_hooks(RangeHooks { push, pop, mark }), "range hooks already set");

        let run = |p: &ModelSoundProof| -> (bool, (usize, usize, String), usize) {
            reset();
            let ok = verify_sound_inference_streamed(&stmt, p, &LayerSource::Resident(&p.layers));
            let t = TR.lock().unwrap();
            (ok, t.last.clone(), t.fs_ops)
        };
        let (ok, _, honest_fs) = run(&honest);
        println!("honest: {} fs_ops={honest_fs}", if ok { "ACCEPT" } else { "REFUSE" });
        if !ok {
            println!("C2_FORGE_FAIL honest twin refused");
            std::process::exit(1);
        }

        let cases: Vec<(&str, Edit)> = vec![
            ("mlp.down.sumcheck.round_polys[1][2]", |p| {
                c2(&mut p.layers[0].mlp.mlp.down.sumcheck.round_polys[1][2]);
                true
            }),
            ("mlp.down.a_final", |p| {
                c2(&mut p.layers[0].mlp.mlp.down.a_final);
                true
            }),
            ("mlp.up_mm.sumcheck.round_polys[2][0]", |p| {
                c2(&mut p.layers[0].mlp.mlp.up_mm.sumcheck.round_polys[2][0]);
                true
            }),
            ("mlp.gate_mm.b_final", |p| {
                c2(&mut p.layers[0].mlp.mlp.gate_mm.b_final);
                true
            }),
            ("mlp.m_at", |p| {
                c2(&mut p.layers[0].mlp.m_at);
                true
            }),
            ("mlp.gate_logup.silu_at_b", |p| match p.layers[0].mlp.mlp.gate_logup.as_mut() {
                Some(g) => {
                    c2(&mut g.silu_at_b);
                    true
                }
                None => false,
            }),
            ("mlp.gate_logup.logup.h1_b", |p| match p.layers[0].mlp.mlp.gate_logup.as_mut() {
                Some(g) => {
                    c2(&mut g.logup.h1_b);
                    true
                }
                None => false,
            }),
            ("mlp.gate_logup.logup.h2.a", |p| match p.layers[0].mlp.mlp.gate_logup.as_mut() {
                Some(g) => {
                    c2(&mut g.logup.h2.a);
                    true
                }
                None => false,
            }),
            ("mlp.gate_logup.logup.h2.b", |p| match p.layers[0].mlp.mlp.gate_logup.as_mut() {
                Some(g) => {
                    c2(&mut g.logup.h2.b);
                    true
                }
                None => false,
            }),
            ("mlp.gate_logup.logup.sc_b.round_polys[1][3]", |p| match p.layers[0].mlp.mlp.gate_logup.as_mut() {
                Some(g) => {
                    c2(&mut g.logup.sc_b.round_polys[1][3]);
                    true
                }
                None => false,
            }),
            ("attn.attn_at", |p| {
                c2(&mut p.layers[0].attn.attn_at);
                true
            }),
            ("attn.head_ats[0]", |p| match p.layers[0].attn.head_ats.first_mut() {
                Some(v) => {
                    c2(v);
                    true
                }
                None => false,
            }),
        ];
        // Pinned sites of the 1x128x1 L1 private-weights k = 3 run (fs_ops 352,884):
        // the check right after each message (scope leaf, transcript op).
        let sites: [(&str, &str, usize); 12] = [
            ("mlp.down.sumcheck.round_polys[1][2]", "vfy.matmul", 7547),
            ("mlp.down.a_final", "vfy.matmul", 7569),
            ("mlp.up_mm.sumcheck.round_polys[2][0]", "vfy.matmul", 31961),
            ("mlp.gate_mm.b_final", "vfy.matmul", 31612),
            ("mlp.m_at", "vfy.cast", 5267),
            ("mlp.gate_logup.silu_at_b", "vfy.mlp_logup", 29104),
            ("mlp.gate_logup.logup.h1_b", "vfy.mlp_logup", 28414),
            ("mlp.gate_logup.logup.h2.a", "vfy.mlp_logup", 27724),
            ("mlp.gate_logup.logup.h2.b", "vfy.mlp_logup", 28759),
            ("mlp.gate_logup.logup.sc_b.round_polys[1][3]", "vfy.mlp_logup", 26996),
            ("attn.attn_at", "vfy.split", 36579),
            ("attn.head_ats[0]", "vfy.split", 36579),
        ];
        if honest_fs != PIN_FS_OPS {
            println!("C2_FORGE_FAIL honest fs_ops {honest_fs} != pinned {PIN_FS_OPS}: other shape, re-pin the sites");
            std::process::exit(1);
        }
        let (mut refused, mut fails, mut absent) = (0usize, Vec::new(), Vec::new());
        for (name, edit) in cases {
            let (_, honest_proof) = proof_wire::read_proof_file(&args[1]).expect("re-read proof");
            let mut p = honest_proof;
            if !edit(&mut p) {
                println!("absent {name}");
                absent.push(name);
                continue;
            }
            let (ok, (ev, fs, path), _) = run(&p);
            let pin = sites.iter().find(|s| s.0 == name).map(|s| (s.1, s.2));
            let at_site = pin.is_some_and(|(leaf, op)| path.rsplit('/').next() == Some(leaf) && fs == op);
            println!(
                "{} {name} c2+1: {} at event {ev}, fs_op {fs} of {honest_fs}, scope {path}; pinned {pin:?}",
                if ok || !at_site { "FAIL" } else { "ok  " },
                if ok { "ACCEPT" } else { "REFUSE" }
            );
            if ok || !at_site {
                fails.push(name);
            } else {
                refused += 1;
            }
        }
        if fails.is_empty() {
            println!("C2_FORGE_PASS refused={refused} absent={}", absent.len());
        } else {
            println!("C2_FORGE_FAIL accepted_or_wrong_site={fails:?}");
            std::process::exit(1);
        }
    }
}
